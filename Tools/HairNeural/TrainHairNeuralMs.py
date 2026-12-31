#!/usr/bin/env python3
"""TrainHairNeuralMs.py — Full-Gamut FP16-QAT Trainer & .nmmlp.bin Verifier for Metallic Neural Hair MS.

Features:
- Pure-Python stdlib `--verify <path.nmmlp.bin>` (zero PyTorch/NumPy dependency required).
- Loads unbiased 64-bounce CUDA Monte Carlo dataset ("NHMS" v1) from Tools/HairNeural/GenerateHairDataset.cu.
- Trains unified 16 -> (H x L) -> 8 ReLU MLPs across Metallic's 3 Pareto quality profiles:
    * Perf     : 2x16 (680 params)    -> Asset/Strands/HairNeural/HairMs_Perf.nmmlp.bin
    * Balanced : 2x32 (1,864 params)  -> Asset/Strands/HairNeural/HairMs_Balanced.nmmlp.bin
    * Quality  : 4x64 (14,088 params) -> Asset/Strands/HairNeural/HairMs_Quality.nmmlp.bin
- Full-Gamut Dyed & White-Furnace Retraining (--gamut full, sets metadata flags |= 1 kHairNeuralFlagFullGamut):
    * Exact S3 Channel-Equivariant Block-Tied architecture (--arch equivariant, default for --gamut full):
      partitions hidden width H = 3K + S into 3 identical per-channel sub-blocks (K = H/4) plus a shared
      pure-geometry backbone (S = H/4), exporting directly to standard dense .nmmlp.bin weights with ZERO
      shader or ABI changes. Guarantees exact Chiang wavelength independence (zero cross-channel bleed),
      exact S3 RGB permutation equivariance, and bit-exact achromatic neutrality across all of R^16.
    * Global white-furnace energy conservation hinge (Psi_env <= 1.05 across the full 16D hypercube)
    * Deep-occlusion / collider-mismatch boundary consistency regularizer (prevents OOD ReLU exp() spikes
      when high LUT tauAvg=12 pairs with low DSM tauLight)
    * 75% FP32 + 25% Straight-Through Estimator (STE) FP16 QAT matching NeuralMlp16x8.slang (CoopVec & Portable HFMA2)
- Evaluates held-out unseen hair scenes across all 10 material categories, reports Achromatic Channel Spread,
  S3 Permutation Symmetry Error, and Collider-Corner OOD Stress bounds, and verifies .nmmlp.bin byte-for-byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from typing import Any

# ---------------------------------------------------------------------------
# Binary Format Constants (mirrors Source/Runtime/Render/HairNeuralResources.h)
# ---------------------------------------------------------------------------

DATASET_MAGIC = 0x534D484E  # "NHMS"
DATASET_VERSION = 1
DATASET_HEADER_FMT = "<8I"
DATASET_HEADER_BYTES = 32

NMMLP_MAGIC = 0x4C4D4D4E  # "NMML"
NMMLP_VERSION = 1
NMMLP_HEADER_FMT = "<8I"
NMMLP_META_FMT = "<4I4f32s"
NMMLP_LAYER_FMT = "<4I"
NMMLP_HEADER_BYTES = 32
NMMLP_META_BYTES = 64
NMMLP_LAYER_HEADER_BYTES = 16

INPUT_DIM = 16
OUTPUT_DIM = 8
SUPPORTED_FEATURE_SCHEMAS = (2, 3, 4)
DEFAULT_FEATURE_SCHEMA_VERSION = 4
OUTPUT_MODE_HAIR_MS_EXP3 = 2
ACTIVATION_RELU = 0
FLAG_FULL_GAMUT = 1
LIGHT_FEATURE_INDICES = (1, 2, 5, 6, 7)

EXP_SHIFT = 3.0
LOGIT_MIN = -10.0
LOGIT_MAX = 6.0
WHITE_FURNACE_CAP = 1.05
PHI_MS_CAP = 4.0
FP16_MAX_FINITE = 65504.0

PRESET_NAMES = [
    "Blonde",
    "Auburn",
    "Brown",
    "Black",
    "Silver",
    "Continuous",
    "WhiteFurnace",
    "AchromaticNeutral",
    "MetallicDyed",
    "IndependentRGB",
]

S3_PERMS = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)

PROFILES: dict[str, dict[str, Any]] = {
    "perf": {
        "hidden_dim": 16,
        "hidden_layers": 2,
        "tag": "HairMs_Perf_2x16",
        "filename": "HairMs_Perf.nmmlp.bin",
    },
    "balanced": {
        "hidden_dim": 32,
        "hidden_layers": 2,
        "tag": "HairMs_Balanced_2x32",
        "filename": "HairMs_Balanced.nmmlp.bin",
    },
    "quality": {
        "hidden_dim": 64,
        "hidden_layers": 4,
        "tag": "HairMs_Quality_4x64",
        "filename": "HairMs_Quality.nmmlp.bin",
    },
}

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def expected_layer_dims(hidden_dim: int, hidden_layers: int) -> list[tuple[int, int]]:
    dims: list[tuple[int, int]] = [(hidden_dim, INPUT_DIM)]
    for _ in range(hidden_layers - 1):
        dims.append((hidden_dim, hidden_dim))
    dims.append((OUTPUT_DIM, hidden_dim))
    return dims


# ---------------------------------------------------------------------------
# Pure-Stdlib .nmmlp.bin v1 Verifier (Zero PyTorch / NumPy Required)
# ---------------------------------------------------------------------------

def verify_nmmlp_bin_stdlib(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < NMMLP_HEADER_BYTES + NMMLP_META_BYTES:
        raise ValueError(f"File too small: {path}")

    magic, ver, in_d, hid_d, hid_l, out_d, l_cnt, meta_bytes = struct.unpack_from(NMMLP_HEADER_FMT, raw, 0)
    if magic != NMMLP_MAGIC or ver != NMMLP_VERSION:
        raise ValueError(f"Invalid magic/version in {path}: 0x{magic:08X} v{ver}")
    if in_d != INPUT_DIM or out_d != OUTPUT_DIM or l_cnt != hid_l + 1 or meta_bytes != NMMLP_META_BYTES:
        raise ValueError(f"Header mismatch in {path}")
    if hid_d not in (16, 32, 48, 64) or hid_l not in (2, 3, 4):
        raise ValueError(f"Unsupported topology {hid_l}x{hid_d} in {path}")

    schema, out_mode, act, flags, out_scale, out_bias, lmin, lmax, tag_raw = struct.unpack_from(
        NMMLP_META_FMT, raw, NMMLP_HEADER_BYTES
    )
    if schema not in SUPPORTED_FEATURE_SCHEMAS or out_mode != OUTPUT_MODE_HAIR_MS_EXP3 or act != ACTIVATION_RELU:
        raise ValueError(f"Metadata mismatch in {path}: schema={schema}, outMode={out_mode}, act={act}")
    if (flags & ~FLAG_FULL_GAMUT) != 0:
        raise ValueError(f"Unsupported metadata flags 0x{flags:X} in {path}")
    if not (math.isfinite(out_scale) and 0.5 <= out_scale <= 2.0 and math.isfinite(out_bias)
            and math.isfinite(lmin) and math.isfinite(lmax) and lmin < lmax):
        raise ValueError(f"Invalid decode scalars in {path}")
    tag = tag_raw.split(b"\x00", 1)[0].decode("ascii")

    offset = NMMLP_HEADER_BYTES + meta_bytes
    total_params = 0
    max_abs_w = 0.0
    max_abs_b = 0.0

    for i, (exp_out, exp_in) in enumerate(expected_layer_dims(hid_d, hid_l)):
        od, id_, wc, bc = struct.unpack_from(NMMLP_LAYER_FMT, raw, offset)
        offset += NMMLP_LAYER_HEADER_BYTES
        if (od, id_, wc, bc) != (exp_out, exp_in, exp_out * exp_in, exp_out):
            raise ValueError(f"Layer {i} shape mismatch in {path}")
        weights = struct.unpack_from(f"<{wc}f", raw, offset)
        offset += wc * 4
        biases = struct.unpack_from(f"<{bc}f", raw, offset)
        offset += bc * 4
        for v in weights:
            if not math.isfinite(v) or abs(v) > FP16_MAX_FINITE:
                raise ValueError(f"Layer {i} weight non-finite/FP16-overflow in {path}")
            if abs(v) > max_abs_w:
                max_abs_w = abs(v)
        for v in biases:
            if not math.isfinite(v) or abs(v) > FP16_MAX_FINITE:
                raise ValueError(f"Layer {i} bias non-finite/FP16-overflow in {path}")
            if abs(v) > max_abs_b:
                max_abs_b = abs(v)
        total_params += wc + bc

    if offset != len(raw):
        raise ValueError(f"Trailing bytes in {path}: {len(raw) - offset}")

    return {
        "path": str(path),
        "file_bytes": len(raw),
        "hidden_dim": int(hid_d),
        "hidden_layers": int(hid_l),
        "param_count": int(total_params),
        "feature_schema_version": int(schema),
        "output_mode": int(out_mode),
        "flags": int(flags),
        "full_gamut": bool(flags & FLAG_FULL_GAMUT),
        "output_scale": float(out_scale),
        "output_bias": float(out_bias),
        "logit_min": float(lmin),
        "logit_max": float(lmax),
        "material_tag": tag,
        "max_abs_weight": max_abs_w,
        "max_abs_bias": max_abs_b,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


# ---------------------------------------------------------------------------
# PyTorch / NumPy Training & Full-Gamut Evaluation Pipeline (Lazy Imported)
# ---------------------------------------------------------------------------

def run_training(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def load_hair_dataset(path: Path) -> dict[str, Any]:
        raw = path.read_bytes()
        if len(raw) < DATASET_HEADER_BYTES:
            raise ValueError(f"Dataset file too small: {path} ({len(raw)} bytes)")

        magic, ver, num_samples, feat_dim, tgt_dim, paths_per_query, scene_count, reserved = (
            struct.unpack_from(DATASET_HEADER_FMT, raw, 0)
        )
        if magic != DATASET_MAGIC or ver != DATASET_VERSION:
            raise ValueError(f"Unexpected NHMS magic/version: 0x{magic:08X} v{ver}")
        if feat_dim != INPUT_DIM or tgt_dim != OUTPUT_DIM:
            raise ValueError(f"Unexpected NHMS dims: feat={feat_dim}, tgt={tgt_dim}")

        rec_dtype = np.dtype([
            ("features", "<f4", (INPUT_DIM,)),
            ("targets", "<f4", (OUTPUT_DIM,)),
            ("phi_ss", "<f4", (3,)),
            ("scene_id", "<u4"),
            ("preset_id", "<u4"),
        ])
        expected_bytes = DATASET_HEADER_BYTES + num_samples * rec_dtype.itemsize
        if len(raw) != expected_bytes:
            raise ValueError(f"Dataset size mismatch: got {len(raw)}, expected {expected_bytes}")

        recs = np.frombuffer(raw, dtype=rec_dtype, offset=DATASET_HEADER_BYTES, count=num_samples)
        features = np.ascontiguousarray(recs["features"], dtype=np.float32)
        targets = np.ascontiguousarray(recs["targets"], dtype=np.float32)
        phi_ss = np.ascontiguousarray(recs["phi_ss"], dtype=np.float32)
        scene_ids = np.ascontiguousarray(recs["scene_id"], dtype=np.uint32)
        preset_ids = np.ascontiguousarray(recs["preset_id"], dtype=np.uint32)

        if not np.all(np.isfinite(features)) or not np.all(np.isfinite(targets)):
            raise ValueError("Dataset contains NaN/Inf values!")
        if np.any(targets < 0.0):
            raise ValueError("Dataset contains negative targets!")

        raw_schema = int(reserved) & 0xFF
        if raw_schema in SUPPORTED_FEATURE_SCHEMAS:
            feature_schema_version = raw_schema
            gamut_flag = (int(reserved) >> 8) & 1
        elif int(reserved) in (0, 1):
            feature_schema_version = 2
            gamut_flag = int(reserved)
        else:
            raise ValueError(f"Unsupported NHMS reserved/schema word: {reserved}")

        return {
            "features": features,
            "targets": targets,
            "phi_ss": phi_ss,
            "scene_ids": scene_ids,
            "preset_ids": preset_ids,
            "num_samples": int(num_samples),
            "paths_per_query": int(paths_per_query),
            "scene_count": int(scene_count),
            "feature_schema_version": feature_schema_version,
            "gamut_flag": gamut_flag,
        }

    class HairNeuralMsMlp(nn.Module):
        def __init__(self, hidden_dim: int, hidden_layers: int, arch: str = "equivariant") -> None:
            super().__init__()
            self.hidden_dim = hidden_dim
            self.hidden_layers = hidden_layers
            self.layer_count = hidden_layers + 1
            self.arch = arch

            if arch == "dense":
                self.layers = nn.ModuleList(
                    [nn.Linear(in_d, out_d) for out_d, in_d in expected_layer_dims(hidden_dim, hidden_layers)]
                )
                self._init_dense_weights()
            elif arch == "equivariant":
                if hidden_dim % 4 != 0:
                    raise ValueError(f"Equivariant block-tied MLP requires hidden_dim % 4 == 0, got {hidden_dim}")
                self.k_ch = hidden_dim // 4
                self.s_sh = hidden_dim - 3 * self.k_ch
                k, s = self.k_ch, self.s_sh

                # Layer 0: 13 geometry features [0..10, 14..15] + per-channel transmittance [11+c]
                self.register_buffer(
                    "geom_idx",
                    torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15], dtype=torch.long),
                    persistent=False,
                )
                self.w0_cg = nn.Parameter(torch.empty(k, 13))
                self.w0_ct = nn.Parameter(torch.empty(k, 1))
                self.b0_c = nn.Parameter(torch.zeros(k))
                self.w0_sg = nn.Parameter(torch.empty(s, 13))
                self.b0_s = nn.Parameter(torch.zeros(s))

                # Hidden layers 1..L-1: h_c <- (h_c, h_S), h_S <- h_S (zero cross-channel paths)
                self.w_cc = nn.ParameterList([nn.Parameter(torch.empty(k, k)) for _ in range(hidden_layers - 1)])
                self.w_cs = nn.ParameterList([nn.Parameter(torch.empty(k, s)) for _ in range(hidden_layers - 1)])
                self.b_c = nn.ParameterList([nn.Parameter(torch.zeros(k)) for _ in range(hidden_layers - 1)])
                self.w_ss = nn.ParameterList([nn.Parameter(torch.empty(s, s)) for _ in range(hidden_layers - 1)])
                self.b_s = nn.ParameterList([nn.Parameter(torch.zeros(s)) for _ in range(hidden_layers - 1)])

                # Output layer: phi/psi read only (h_c, h_S); rUp/rEnvSs pool symmetrically over (h_R+h_G+h_B)/3 & h_S
                self.w_phi_c = nn.Parameter(torch.empty(1, k))
                self.w_phi_s = nn.Parameter(torch.empty(1, s))
                self.b_phi = nn.Parameter(torch.tensor([0.3], dtype=torch.float32))
                self.w_psi_c = nn.Parameter(torch.empty(1, k))
                self.w_psi_s = nn.Parameter(torch.empty(1, s))
                self.b_psi = nn.Parameter(torch.tensor([1.8], dtype=torch.float32))
                self.w_rup_c = nn.Parameter(torch.empty(1, k))
                self.w_rup_s = nn.Parameter(torch.empty(1, s))
                self.b_rup = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
                self.w_renv_c = nn.Parameter(torch.empty(1, k))
                self.w_renv_s = nn.Parameter(torch.empty(1, s))
                self.b_renv = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
                self._init_equivariant_weights()
            else:
                raise ValueError(f"Unsupported arch: {arch!r}")

        def _init_dense_weights(self) -> None:
            for idx, layer in enumerate(self.layers):
                if idx < self.hidden_layers:
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                    nn.init.zeros_(layer.bias)
                else:
                    nn.init.normal_(layer.weight, mean=0.0, std=0.02)
                    with torch.no_grad():
                        layer.bias.copy_(
                            torch.tensor([0.3, 0.3, 0.3, 1.8, 1.8, 1.8, 0.5, 0.0], dtype=torch.float32)
                        )

        def _init_equivariant_weights(self) -> None:
            k, s = self.k_ch, self.s_sh
            nn.init.normal_(self.w0_cg, mean=0.0, std=math.sqrt(2.0 / 14.0))
            nn.init.normal_(self.w0_ct, mean=0.0, std=math.sqrt(2.0 / 14.0))
            nn.init.normal_(self.w0_sg, mean=0.0, std=math.sqrt(2.0 / 13.0))
            for i in range(self.hidden_layers - 1):
                nn.init.normal_(self.w_cc[i], mean=0.0, std=math.sqrt(2.0 / float(k + s)))
                nn.init.normal_(self.w_cs[i], mean=0.0, std=math.sqrt(2.0 / float(k + s)))
                nn.init.normal_(self.w_ss[i], mean=0.0, std=math.sqrt(2.0 / float(s)))
            for p in (
                self.w_phi_c, self.w_phi_s, self.w_psi_c, self.w_psi_s,
                self.w_rup_c, self.w_rup_s, self.w_renv_c, self.w_renv_s,
            ):
                nn.init.normal_(p, mean=0.0, std=0.02)

        def dense_layers(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
            """Materialize exact dense (W, b) matrices matching NeuralMlp16x8.slang & .nmmlp.bin."""
            if self.arch == "dense":
                return [(layer.weight, layer.bias) for layer in self.layers]

            k, s = self.k_ch, self.s_sh
            dev = self.w0_cg.device
            dt = self.w0_cg.dtype
            out: list[tuple[torch.Tensor, torch.Tensor]] = []

            # Layer 0: [H, 16]
            z_k1 = torch.zeros((k, 1), device=dev, dtype=dt)
            z_s3 = torch.zeros((s, 3), device=dev, dtype=dt)
            cg_a, cg_b = self.w0_cg[:, :11], self.w0_cg[:, 11:]
            sg_a, sg_b = self.w0_sg[:, :11], self.w0_sg[:, 11:]
            w0_r = torch.cat([cg_a, self.w0_ct, z_k1, z_k1, cg_b], dim=1)
            w0_g = torch.cat([cg_a, z_k1, self.w0_ct, z_k1, cg_b], dim=1)
            w0_b = torch.cat([cg_a, z_k1, z_k1, self.w0_ct, cg_b], dim=1)
            w0_s = torch.cat([sg_a, z_s3, sg_b], dim=1)
            out.append((
                torch.cat([w0_r, w0_g, w0_b, w0_s], dim=0),
                torch.cat([self.b0_c, self.b0_c, self.b0_c, self.b0_s], dim=0),
            ))

            # Hidden layers 1..L-1: [H, H]
            z_kk = torch.zeros((k, k), device=dev, dtype=dt)
            z_s3k = torch.zeros((s, 3 * k), device=dev, dtype=dt)
            for i in range(self.hidden_layers - 1):
                wcc, wcs, wss = self.w_cc[i], self.w_cs[i], self.w_ss[i]
                bc, bs = self.b_c[i], self.b_s[i]
                wl_r = torch.cat([wcc, z_kk, z_kk, wcs], dim=1)
                wl_g = torch.cat([z_kk, wcc, z_kk, wcs], dim=1)
                wl_b = torch.cat([z_kk, z_kk, wcc, wcs], dim=1)
                wl_s = torch.cat([z_s3k, wss], dim=1)
                out.append((
                    torch.cat([wl_r, wl_g, wl_b, wl_s], dim=0),
                    torch.cat([bc, bc, bc, bs], dim=0),
                ))

            # Output layer: [8, H]
            z_1k = torch.zeros((1, k), device=dev, dtype=dt)
            w_rup_ch = self.w_rup_c * (1.0 / 3.0)
            w_renv_ch = self.w_renv_c * (1.0 / 3.0)
            w_out = torch.cat([
                torch.cat([self.w_phi_c, z_1k, z_1k, self.w_phi_s], dim=1),
                torch.cat([z_1k, self.w_phi_c, z_1k, self.w_phi_s], dim=1),
                torch.cat([z_1k, z_1k, self.w_phi_c, self.w_phi_s], dim=1),
                torch.cat([self.w_psi_c, z_1k, z_1k, self.w_psi_s], dim=1),
                torch.cat([z_1k, self.w_psi_c, z_1k, self.w_psi_s], dim=1),
                torch.cat([z_1k, z_1k, self.w_psi_c, self.w_psi_s], dim=1),
                torch.cat([w_rup_ch, w_rup_ch, w_rup_ch, self.w_rup_s], dim=1),
                torch.cat([w_renv_ch, w_renv_ch, w_renv_ch, self.w_renv_s], dim=1),
            ], dim=0)
            b_out = torch.cat([
                self.b_phi, self.b_phi, self.b_phi,
                self.b_psi, self.b_psi, self.b_psi,
                self.b_rup, self.b_renv,
            ], dim=0)
            out.append((w_out, b_out))
            return out

        def forward(self, x: torch.Tensor, quantize_ste: bool = False) -> torch.Tensor:
            def ste_fp16(t: torch.Tensor) -> torch.Tensor:
                t_q = torch.clamp(t, -65000.0, 65000.0).to(torch.float16).to(torch.float32)
                return t + (t_q - t).detach()

            if self.arch == "dense":
                if not quantize_ste:
                    h = x
                    for i in range(self.hidden_layers):
                        h = F.relu(self.layers[i](h))
                    return self.layers[self.hidden_layers](h)
                h = ste_fp16(x)
                for i, layer in enumerate(self.layers):
                    h = ste_fp16(F.linear(h, ste_fp16(layer.weight), ste_fp16(layer.bias)))
                    if i < self.hidden_layers:
                        h = F.relu(h)
                return h

            # Compact mathematically exact forward pass for block-tied S3-equivariant MLP
            # (zero dense-matrix assembly overhead, bit-equivalent to dense_layers() export).
            q = ste_fp16 if quantize_ste else (lambda t: t)
            xq = q(x)
            g = xq.index_select(1, self.geom_idx)  # [N, 13]
            t = xq[:, 11:14]  # [N, 3]
            k = self.k_ch

            h_s = F.relu(q(F.linear(g, q(self.w0_sg), q(self.b0_s))))  # [N, S]
            base_c = F.linear(g, q(self.w0_cg), q(self.b0_c)).unsqueeze(1)  # [N, 1, K]
            h_c = F.relu(q(base_c + t.unsqueeze(2) * q(self.w0_ct).view(1, 1, k)))  # [N, 3, K]

            for i in range(self.hidden_layers - 1):
                hs_to_c = F.linear(h_s, q(self.w_cs[i]), q(self.b_c[i])).unsqueeze(1)
                h_c_next = F.relu(q(F.linear(h_c, q(self.w_cc[i])) + hs_to_c))
                h_s_next = F.relu(q(F.linear(h_s, q(self.w_ss[i]), q(self.b_s[i]))))
                h_c, h_s = h_c_next, h_s_next

            phi = q(F.linear(h_c, q(self.w_phi_c)).squeeze(-1) + F.linear(h_s, q(self.w_phi_s), q(self.b_phi)))
            psi = q(F.linear(h_c, q(self.w_psi_c)).squeeze(-1) + F.linear(h_s, q(self.w_psi_s), q(self.b_psi)))
            hc_mean = h_c.mean(dim=1)
            rup = q(F.linear(hc_mean, q(self.w_rup_c)) + F.linear(h_s, q(self.w_rup_s), q(self.b_rup)))
            renv = q(F.linear(hc_mean, q(self.w_renv_c)) + F.linear(h_s, q(self.w_renv_s), q(self.b_renv)))
            return torch.cat([phi, psi, rup, renv], dim=1)

        @torch.no_grad()
        def forward_quantized(self, x: torch.Tensor, mode: str) -> tuple[torch.Tensor, float]:
            """Simulate exact GPU shader precision from Shaders/Modules/NeuralMlp16x8.slang."""
            layers = self.dense_layers()
            max_act = float(x.abs().max().item())
            if mode == "portable_fp16":
                h = x.to(torch.float16)
                for i, (w_f, b_f) in enumerate(layers):
                    w = w_f.to(torch.float16)
                    b = b_f.to(torch.float16)
                    if i < self.hidden_layers:
                        h = F.linear(h.to(torch.float32), w.to(torch.float32), b.to(torch.float32)).to(torch.float16)
                        h = F.relu(h)
                        max_act = max(max_act, float(h.abs().max().item()))
                    else:
                        h = F.linear(h.to(torch.float32), w.to(torch.float32), b.to(torch.float32))
                return h, max_act
            if mode == "coopvec_fp16":
                h = x.to(torch.float16)
                for i, (w_f, b_f) in enumerate(layers):
                    w = w_f.to(torch.float16)
                    b = b_f.to(torch.float16)
                    h = F.linear(h.to(torch.float32), w.to(torch.float32), b.to(torch.float32)).to(torch.float16)
                    if i < self.hidden_layers:
                        h = F.relu(h)
                        max_act = max(max_act, float(h.abs().max().item()))
                return h.to(torch.float32), max_act
            raise ValueError(f"Unknown quantized evaluation mode: {mode}")

    def decode_hair_outputs(logits: torch.Tensor, apply_caps: bool = True) -> dict[str, torch.Tensor]:
        l_exp = torch.clamp(logits[:, 0:6], LOGIT_MIN, LOGIT_MAX)
        exp_vals = torch.exp(l_exp - EXP_SHIFT)
        phi_ms = exp_vals[:, 0:3]
        psi_env = exp_vals[:, 3:6]
        if apply_caps:
            phi_ms = torch.clamp(phi_ms, max=PHI_MS_CAP)
            psi_env = torch.clamp(psi_env, max=WHITE_FURNACE_CAP)
        r_up = torch.sigmoid(torch.clamp(logits[:, 6], -8.0, 8.0))
        r_env_ss = torch.sigmoid(torch.clamp(logits[:, 7], -8.0, 8.0))
        return {
            "phi_ms": phi_ms,
            "psi_env": psi_env,
            "r_up": r_up,
            "r_env_ss": r_env_ss,
        }

    s3_table_cache: dict[torch.device, torch.Tensor] = {}

    def get_s3_table(dev: torch.device) -> torch.Tensor:
        if dev not in s3_table_cache:
            s3_table_cache[dev] = torch.tensor(S3_PERMS, dtype=torch.long, device=dev)
        return s3_table_cache[dev]

    def apply_random_s3_permutation(
        xb: torch.Tensor,
        yb: torch.Tensor,
        non_identity_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = xb.shape[0]
        table = get_s3_table(xb.device)
        lo = 1 if non_identity_only else 0
        pid = torch.randint(lo, 6, (n,), device=xb.device)
        p = table[pid]  # [N, 3]
        xp = xb.clone()
        xp[:, 11:14] = torch.gather(xb[:, 11:14], 1, p)
        yp = yb.clone()
        yp[:, 0:3] = torch.gather(yb[:, 0:3], 1, p)
        yp[:, 3:6] = torch.gather(yb[:, 3:6], 1, p)
        return xp, yp, p

    def apply_lss_poisson_aug_v4(
        xb: torch.Tensor,
        preset_b: torch.Tensor,
        aug_prob: float = 0.50,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Schema v4.2 Matched Pure-LSS Poisson augmentation on (f5, f6, f7). Skips White-Furnace (presetId==6)."""
        if aug_prob <= 0.0:
            return xb
        n = xb.shape[0]
        if aug_prob >= 1.0:
            mask = preset_b != 6
        else:
            mask = (torch.rand(n, device=xb.device, generator=generator) < aug_prob) & (preset_b != 6)
        if not bool(mask.any()):
            return xb

        out = xb.clone()
        sub = out[mask]
        hit_head = sub[:, 6] < -0.25
        tau_total = torch.expm1(torch.clamp(sub[:, 5], 0.0, 1.5) * 4.0)
        tau_hair = torch.clamp(tau_total - torch.where(hit_head, 12.0, 0.0), min=0.0)
        tau_near = -torch.log(torch.clamp(1.0 - sub[:, 7], min=1e-6))
        tau_near = torch.minimum(tau_near, tau_hair)
        tau_far = torch.clamp(tau_hair - tau_near, min=0.0)

        k_near = torch.poisson(torch.clamp(tau_near, min=0.0, max=12.0), generator=generator)
        k_far = torch.poisson(torch.clamp(tau_far, min=0.0, max=24.0), generator=generator)
        k_sum = k_near + k_far

        tau_eff = torch.clamp(k_sum, max=8.0) + torch.where(
            k_sum >= 8.0, torch.clamp(tau_hair - 8.0, min=0.0), torch.zeros_like(tau_hair)
        )
        tau_near_eff = torch.minimum(torch.clamp(k_near, max=12.0), tau_eff)
        tau_total_eff = torch.clamp(tau_eff + torch.where(hit_head, 12.0, 0.0), max=24.0)

        t_exp = torch.exp(-torch.clamp(tau_eff, max=12.0))
        sub[:, 5] = torch.clamp(torch.log1p(tau_total_eff) * 0.25, max=1.5)
        sub[:, 6] = torch.where(hit_head, -(0.5 + 0.5 * t_exp), t_exp)
        sub[:, 7] = 1.0 - torch.exp(-tau_near_eff)
        out[mask] = sub
        return out

    def permute_light_features_v4(
        xb: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Permute ONLY the 5 key-light features [1, 2, 5, 6, 7] within matched (f3 < 0) head-presence class."""
        out = xb.clone()
        head_mask = xb[:, 3] < 0.0
        for grp_mask in (head_mask, ~head_mask):
            idx = torch.nonzero(grp_mask, as_tuple=False).squeeze(1)
            m = int(idx.numel())
            if m > 1:
                p = idx[torch.randperm(m, device=xb.device, generator=generator)]
                src = xb[p]
                for c in LIGHT_FEATURE_INDICES:
                    out[idx, c] = src[:, c]
        return out

    def sample_ood_boundary_probes(
        device: torch.device,
        schema_ver: int = 4,
        n_glob: int = 128,
        n_col: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate synthetic probes spanning the full 16D optical-depth box for energy & collider stability."""
        def enc_tau(t: torch.Tensor) -> torch.Tensor:
            return torch.clamp(torch.log1p(torch.clamp(t, min=0.0)) * 0.25, max=1.5)

        def rand_angles_and_mat(n: int, hi_albedo_bias: bool) -> torch.Tensor:
            x = torch.empty((n, INPUT_DIM), device=device, dtype=torch.float32)
            x[:, 0:5] = torch.rand((n, 5), device=device) * 2.0 - 1.0
            if hi_albedo_bias:
                u = torch.rand((n, 3), device=device)
                x[:, 11:14] = torch.clamp(1.0 - 0.98 * (u * u * u), 0.02, 1.0)
            else:
                u = torch.rand((n, 3), device=device)
                x[:, 11:14] = torch.clamp(1.0 - 0.98 * (u * u), 0.02, 1.0)
            x[:, 14] = 0.08 + 0.68 * torch.rand((n,), device=device)
            x[:, 15] = 0.10 + 0.68 * torch.rand((n,), device=device)
            return x

        # 1. Global full-domain energy-conservation probes (tau in [0..12], high-albedo enriched)
        x_glob = rand_angles_and_mat(n_glob, hi_albedo_bias=True)
        tau_l_g = torch.rand((n_glob,), device=device) * 24.0
        tau_n_g = torch.minimum(tau_l_g, torch.rand((n_glob,), device=device) * 12.0)
        tau_u_g = torch.rand((n_glob,), device=device) * 12.0
        tau_d_g = torch.rand((n_glob,), device=device) * 12.0
        tau_a_g = torch.rand((n_glob,), device=device) * 12.0
        if schema_ver >= 4:
            hit_g = torch.rand((n_glob,), device=device) < 0.35
            tau_h_g = torch.rand((n_glob,), device=device) * 12.0
            tau_tot_g = torch.clamp(tau_h_g + torch.where(hit_g, 12.0, 0.0), max=24.0)
            t_exp_g = torch.exp(-tau_h_g)
            x_glob[:, 5] = enc_tau(tau_tot_g)
            x_glob[:, 6] = torch.where(hit_g, -(0.5 + 0.5 * t_exp_g), t_exp_g)
            x_glob[:, 7] = 1.0 - torch.exp(-torch.minimum(tau_n_g, tau_h_g))
        else:
            x_glob[:, 5] = enc_tau(tau_l_g)
            x_glob[:, 6] = 1.0 - torch.exp(-tau_l_g)
            x_glob[:, 7] = 1.0 - torch.exp(-tau_n_g)
        x_glob[:, 8] = enc_tau(tau_u_g)
        x_glob[:, 9] = enc_tau(tau_d_g)
        x_glob[:, 10] = enc_tau(tau_a_g)

        # 2. Deep-occlusion / collider-mismatch probes (tauA in [6..12], tauU/D in [tauA..12], mismatched low tauL)
        x_ood = rand_angles_and_mat(n_col, hi_albedo_bias=False)
        tau_a_c = 6.0 + 6.0 * torch.rand((n_col,), device=device)
        tau_u_c = tau_a_c + (12.0 - tau_a_c) * torch.rand((n_col,), device=device)
        tau_d_c = tau_a_c + (12.0 - tau_a_c) * torch.rand((n_col,), device=device)
        tau_l_low = torch.rand((n_col,), device=device) * 4.0
        tau_n_low = torch.minimum(tau_l_low, torch.rand((n_col,), device=device) * 4.0)
        x_ood[:, 8] = enc_tau(tau_u_c)
        x_ood[:, 9] = enc_tau(tau_d_c)
        x_ood[:, 10] = enc_tau(tau_a_c)

        x_cons = x_ood.clone()
        tau_l_cons = torch.maximum(tau_l_low, tau_a_c)
        tau_n_cons = torch.minimum(tau_l_cons, torch.maximum(tau_n_low, 0.5 * tau_a_c))
        if schema_ver >= 4:
            x_ood[:, 5] = enc_tau(tau_l_low)
            x_ood[:, 6] = torch.exp(-tau_l_low)
            x_ood[:, 7] = 1.0 - torch.exp(-tau_n_low)
            t_exp_c = torch.exp(-torch.clamp(tau_l_cons, max=12.0))
            x_cons[:, 5] = enc_tau(tau_l_cons)
            x_cons[:, 6] = t_exp_c
            x_cons[:, 7] = 1.0 - torch.exp(-tau_n_cons)
        else:
            x_ood[:, 5] = enc_tau(tau_l_low)
            x_ood[:, 6] = 1.0 - torch.exp(-tau_l_low)
            x_ood[:, 7] = 1.0 - torch.exp(-tau_n_low)
            x_cons[:, 5] = enc_tau(tau_l_cons)
            x_cons[:, 6] = 1.0 - torch.exp(-tau_l_cons)
            x_cons[:, 7] = 1.0 - torch.exp(-tau_n_cons)

        return x_glob, x_ood, x_cons

    def compute_hair_loss(
        model: HairNeuralMsMlp,
        xb: torch.Tensor,
        targets: torch.Tensor,
        use_qat: bool,
        schema_ver: int,
        sym_weight: float,
        achrom_weight: float,
        ood_weight: float,
        xb_perm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        n_b = xb.shape[0]
        chunks: list[torch.Tensor] = [xb]
        n_perm = 0
        if xb_perm is not None:
            chunks.append(xb_perm)
            n_perm = xb_perm.shape[0]
        n_g = 0
        x_cons = None
        if ood_weight > 0.0:
            x_glob, x_ood, x_cons = sample_ood_boundary_probes(xb.device, schema_ver=schema_ver)
            chunks.extend([x_glob, x_ood])
            n_g = x_glob.shape[0]

        z_all = model(torch.cat(chunks, dim=0), quantize_ste=use_qat) if len(chunks) > 1 else model(xb, quantize_ste=use_qat)
        cur = 0
        logits = z_all[cur : cur + n_b]
        cur += n_b
        logits_perm = None
        if n_perm > 0:
            logits_perm = z_all[cur : cur + n_perm]
            cur += n_perm
        z_glob = None
        z_ood = None
        if ood_weight > 0.0:
            z_glob = z_all[cur : cur + n_g]
            cur += n_g
            z_ood = z_all[cur:]

        gt_phi = targets[:, 0:3]
        gt_psi = targets[:, 3:6]
        gt_rup = targets[:, 6]
        gt_renv = targets[:, 7]

        pred = decode_hair_outputs(logits, apply_caps=False)
        pred_phi = torch.clamp(pred["phi_ms"], max=PHI_MS_CAP)
        pred_psi = pred["psi_env"]

        # Schema v4.2 outlier-robust skull-blocked Phi_ms supervision (f6 < -0.25):
        # heavy-tailed grazing-edge outliers must never lift deep umbra!
        if schema_ver >= 4:
            is_skull = xb[:, 6] < -0.25
            skull_log_w = torch.where(is_skull, 1.5, 1.0).unsqueeze(1)
            phi_lin_w = torch.where(is_skull, 0.20, 1.0).unsqueeze(1)
            phi_mse_w = torch.where(is_skull, 0.0, 1.0).unsqueeze(1)
        else:
            skull_log_w = 1.0
            phi_lin_w = 1.0
            phi_mse_w = 1.0

        # 1. Log-space relative loss
        tgt_log_phi = torch.log(torch.clamp(gt_phi, min=1e-4)) + EXP_SHIFT
        tgt_log_psi = torch.log(torch.clamp(gt_psi, min=1e-3)) + EXP_SHIFT
        l_log_phi = torch.mean(skull_log_w * F.smooth_l1_loss(logits[:, 0:3], tgt_log_phi, beta=0.25, reduction="none"))
        l_log_psi = F.smooth_l1_loss(logits[:, 3:6], tgt_log_psi, beta=0.25)
        l_log = (0.80 if schema_ver >= 4 else 0.50) * l_log_phi + 0.75 * l_log_psi

        # 2. Linear radiance-space L1 + MSE loss
        l_lin = (
            2.5 * torch.mean(phi_lin_w * torch.abs(pred_phi - gt_phi))
            + 3.5 * F.l1_loss(pred_psi, gt_psi)
            + (4.5 if schema_ver >= 4 else 4.0) * torch.mean(phi_mse_w * (pred_phi - gt_phi) ** 2)
            + (6.5 if schema_ver >= 4 else 6.0) * F.mse_loss(pred_psi, gt_psi)
        )

        # 3. Environment ratio loss (strictly S3-symmetric mean(Psi_env) with non-vanishing low-albedo floor)
        psi_mean = gt_psi.mean(dim=1)
        if schema_ver >= 4:
            w_rup = 0.25 + 0.75 * psi_mean
            w_renv = 1.50 * (0.40 + 0.60 * psi_mean)
            l_ratio = torch.mean(
                w_rup * torch.abs(pred["r_up"] - gt_rup)
                + w_renv * torch.abs(pred["r_env_ss"] - gt_renv)
            )
        else:
            l_ratio = torch.mean(
                psi_mean * (torch.abs(pred["r_up"] - gt_rup) + torch.abs(pred["r_env_ss"] - gt_renv))
            )

        # 4. White-furnace energy conservation penalty (tight peak <= 1.05 across all profiles)
        wf_excess = F.relu(pred_psi - 1.005)
        wf_peak_excess = F.relu(pred_psi - 1.018)
        l_wf = 12.0 * torch.mean(torch.sum(wf_excess ** 2, dim=1)) + 8.0 * torch.max(wf_peak_excess ** 2)

        # 4b. Schema v4.2 Light-Invariance Regularizer on (Psi_env, r_up, r_env_ss)
        l_inv = torch.zeros((), device=xb.device)
        if logits_perm is not None:
            pred_perm = decode_hair_outputs(logits_perm, apply_caps=False)
            perm_psi = pred_perm["psi_env"]
            l_inv = (
                1.0 * F.mse_loss(perm_psi, gt_psi)
                + 0.3 * F.l1_loss(pred_perm["r_up"], gt_rup)
                + 0.3 * F.l1_loss(pred_perm["r_env_ss"], gt_renv)
                + 0.15 * F.smooth_l1_loss(logits_perm[:, 3:6], tgt_log_psi, beta=0.25)
            )
            l_wf = (
                l_wf
                + 4.0 * torch.mean(torch.sum(F.relu(perm_psi - 1.005) ** 2, dim=1))
                + 4.0 * torch.max(F.relu(perm_psi - 1.018) ** 2)
            )

        # 5. Achromatic neutrality regularizer (only needed for unconstrained dense arch)
        l_achrom = torch.zeros((), device=xb.device)
        if achrom_weight > 0.0 and model.arch != "equivariant":
            t_in = xb[:, 11:14]
            t_spread = t_in.max(dim=1).values - t_in.min(dim=1).values
            achrom_mask = t_spread < 1e-4
            if torch.any(achrom_mask):
                phi_a = pred_phi[achrom_mask]
                psi_a = pred_psi[achrom_mask]
                log_phi_a = logits[achrom_mask, 0:3]
                log_psi_a = logits[achrom_mask, 3:6]
                lin_var = phi_a.var(dim=1, unbiased=False).mean() + psi_a.var(dim=1, unbiased=False).mean()
                log_var = log_phi_a.var(dim=1, unbiased=False).mean() + log_psi_a.var(dim=1, unbiased=False).mean()
                l_achrom = achrom_weight * (2.0 * lin_var + 0.5 * log_var)

        # 6. Explicit S3 permutation consistency regularizer (only needed for unconstrained dense arch)
        l_sym = torch.zeros((), device=xb.device)
        if sym_weight > 0.0 and model.arch != "equivariant":
            sub_n = max(1, xb.shape[0] // 4)
            xb_sub = xb[:sub_n]
            logits_sub = logits[:sub_n]
            xp_sub, _, perm = apply_random_s3_permutation(xb_sub, targets[:sub_n], non_identity_only=True)
            logits_perm_s3 = model(xp_sub, quantize_ste=use_qat)
            expected_phi_l = torch.gather(logits_sub[:, 0:3], 1, perm)
            expected_psi_l = torch.gather(logits_sub[:, 3:6], 1, perm)
            l_sym = sym_weight * (
                F.mse_loss(logits_perm_s3[:, 0:3], expected_phi_l)
                + F.mse_loss(logits_perm_s3[:, 3:6], expected_psi_l)
                + 0.5 * F.mse_loss(logits_perm_s3[:, 6:8], logits_sub[:, 6:8])
            )

        # 7. Global energy cap & deep-occlusion / collider-mismatch OOD consistency regularizer
        l_ood = torch.zeros((), device=xb.device)
        if ood_weight > 0.0 and z_glob is not None and z_ood is not None and x_cons is not None:
            p_glob = decode_hair_outputs(z_glob, apply_caps=False)
            l_glob_wf = (
                8.0 * torch.mean(F.relu(p_glob["psi_env"] - 1.008) ** 2)
                + 4.0 * torch.max(F.relu(p_glob["psi_env"] - 1.022) ** 2)
                + 2.0 * torch.mean(F.relu(torch.clamp(p_glob["phi_ms"], max=PHI_MS_CAP) - 1.80) ** 2)
            )
            with torch.no_grad():
                z_cons = model(x_cons, quantize_ste=use_qat)
                p_cons = decode_hair_outputs(z_cons, apply_caps=True)
            p_ood = decode_hair_outputs(z_ood, apply_caps=False)
            l_col_phi = 6.0 * torch.mean(
                F.relu(torch.clamp(p_ood["phi_ms"], max=PHI_MS_CAP) - p_cons["phi_ms"] * 1.08) ** 2
            )
            l_col_psi = 6.0 * torch.mean(
                F.relu(p_ood["psi_env"] - p_cons["psi_env"] * 1.04) ** 2
            )
            l_ood = ood_weight * (l_glob_wf + l_col_phi + l_col_psi)

        total = l_log + l_lin + l_ratio + l_wf + l_inv + l_achrom + l_sym + l_ood
        return total, {
            "total": float(total.item()),
            "log": float(l_log.item()),
            "lin": float(l_lin.item()),
            "ratio": float(l_ratio.item()),
            "wf": float(l_wf.item()),
            "inv": float(l_inv.item()),
            "achrom": float(l_achrom.item()),
            "sym": float(l_sym.item()),
            "ood": float(l_ood.item()),
        }

    @torch.no_grad()
    def evaluate_hair_model(
        model: HairNeuralMsMlp,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
        phi_ss_val: torch.Tensor,
        mode: str = "fp32",
        schema_ver: int = 4,
        batch_size: int = 32768,
    ) -> dict[str, float]:
        model.eval()
        n = x_val.shape[0]
        zs: list[torch.Tensor] = []
        max_act = 0.0
        for start in range(0, n, batch_size):
            xb = x_val[start : start + batch_size]
            if mode == "fp32":
                zb = model(xb)
            else:
                zb, bmax = model.forward_quantized(xb, mode)
                max_act = max(max_act, bmax)
            zs.append(zb)
        z = torch.cat(zs, dim=0)

        pred_raw = decode_hair_outputs(z, apply_caps=False)
        pred = decode_hair_outputs(z, apply_caps=True)

        gt_phi = y_val[:, 0:3]
        gt_psi = y_val[:, 3:6]
        gt_rup = y_val[:, 6]
        gt_renv = y_val[:, 7]

        phi_mse = float(F.mse_loss(pred["phi_ms"], gt_phi).item())
        psi_mse = float(F.mse_loss(pred["psi_env"], gt_psi).item())
        joint_mse = 0.5 * (phi_mse + psi_mse)

        phi_mae = float(F.l1_loss(pred["phi_ms"], gt_phi).item())
        psi_mae = float(F.l1_loss(pred["psi_env"], gt_psi).item())
        rup_mae = float(F.l1_loss(pred["r_up"], gt_rup).item())
        renv_mae = float(F.l1_loss(pred["r_env_ss"], gt_renv).item())

        phi_psnr_1 = 10.0 * math.log10(1.0 / max(phi_mse, 1e-12))
        psi_psnr_1 = 10.0 * math.log10(1.0 / max(psi_mse, 1e-12))
        joint_psnr_1 = 10.0 * math.log10(1.0 / max(joint_mse, 1e-12))

        phi_log_rmse = float(torch.sqrt(F.mse_loss(torch.log1p(pred["phi_ms"]), torch.log1p(gt_phi))).item())
        psi_log_rmse = float(torch.sqrt(F.mse_loss(torch.log1p(pred["psi_env"]), torch.log1p(gt_psi))).item())

        gen = torch.Generator(device=x_val.device)
        gen.manual_seed(2026)
        e_key = 1.5 + 3.5 * torch.rand((n, 1), device=x_val.device, generator=gen)
        e_up = 0.35 + 0.45 * torch.rand((n, 1), device=x_val.device, generator=gen)
        e_lo = 0.10 + 0.25 * torch.rand((n, 1), device=x_val.device, generator=gen)
        e_sp = 0.50 + 0.60 * torch.rand((n, 1), device=x_val.device, generator=gen)
        e_bk = 0.30 + 0.70 * torch.rand((n, 1), device=x_val.device, generator=gen)

        e_diff_pred = pred["r_up"].unsqueeze(1) * e_up + (1.0 - pred["r_up"].unsqueeze(1)) * e_lo
        e_diff_gt = gt_rup.unsqueeze(1) * e_up + (1.0 - gt_rup.unsqueeze(1)) * e_lo
        if schema_ver >= 3:
            s_back_pos = torch.clamp(x_val[:, 3], min=0.0)
            w_back = (0.25 * s_back_pos * s_back_pos).unsqueeze(1)
            e_trans_pred = e_diff_pred * (1.0 - w_back) + e_bk * w_back
            e_trans_gt = e_diff_gt * (1.0 - w_back) + e_bk * w_back
        else:
            e_trans_pred = e_diff_pred
            e_trans_gt = e_diff_gt

        env_pred = pred["psi_env"] * (
            pred["r_env_ss"].unsqueeze(1) * e_sp + (1.0 - pred["r_env_ss"].unsqueeze(1)) * e_trans_pred
        )
        env_gt = gt_psi * (
            gt_renv.unsqueeze(1) * e_sp + (1.0 - gt_renv.unsqueeze(1)) * e_trans_gt
        )
        l_pred = e_key * (phi_ss_val + pred["phi_ms"]) + env_pred
        l_gt = e_key * (phi_ss_val + gt_phi) + env_gt
        hdr_log_mse = float(F.mse_loss(torch.log1p(l_pred), torch.log1p(l_gt)).item())
        hdr_peak = max(float(torch.quantile(torch.log1p(l_gt), 0.999).item()), 1.0)
        hdr_psnr_db = 10.0 * math.log10((hdr_peak * hdr_peak) / max(hdr_log_mse, 1e-12))

        raw_psi_max_ch = pred_raw["psi_env"].max(dim=1).values
        cap_psi_max_ch = pred["psi_env"].max(dim=1).values
        psi_spread = pred["psi_env"].max(dim=1).values - pred["psi_env"].min(dim=1).values

        return {
            "phi_psnr_db": phi_psnr_1,
            "psi_psnr_db": psi_psnr_1,
            "joint_psnr_db": joint_psnr_1,
            "hdr_psnr_db": hdr_psnr_db,
            "phi_rmse": math.sqrt(phi_mse),
            "psi_rmse": math.sqrt(psi_mse),
            "phi_mae": phi_mae,
            "psi_mae": psi_mae,
            "phi_log_rmse": phi_log_rmse,
            "psi_log_rmse": psi_log_rmse,
            "r_up_mae": rup_mae,
            "r_env_ss_mae": renv_mae,
            "wf_raw_mean": float(raw_psi_max_ch.mean().item()),
            "wf_raw_p99": float(torch.quantile(raw_psi_max_ch, 0.99).item()),
            "wf_raw_max": float(raw_psi_max_ch.max().item()),
            "wf_cap_max": float(cap_psi_max_ch.max().item()),
            "psi_channel_spread_mean": float(psi_spread.mean().item()),
            "psi_channel_spread_p99": float(torch.quantile(psi_spread, 0.99).item()),
            "psi_channel_spread_max": float(psi_spread.max().item()),
            "max_hidden_act": max_act,
        }

    @torch.no_grad()
    def evaluate_s3_symmetry(model: HairNeuralMsMlp, x_val: torch.Tensor) -> dict[str, float]:
        """Measure RGB channel-permutation equivariance error across cyclic shift (B, R, G)."""
        model.eval()
        sub = x_val[: min(16384, x_val.shape[0])]
        z0, _ = model.forward_quantized(sub, "coopvec_fp16")
        p0 = decode_hair_outputs(z0, apply_caps=True)

        perm = torch.tensor([2, 0, 1], dtype=torch.long, device=sub.device)
        xp = sub.clone()
        xp[:, 11:14] = sub[:, 11:14][:, perm]
        zp, _ = model.forward_quantized(xp, "coopvec_fp16")
        pp = decode_hair_outputs(zp, apply_caps=True)

        phi_diff = (pp["phi_ms"] - p0["phi_ms"][:, perm]).abs()
        psi_diff = (pp["psi_env"] - p0["psi_env"][:, perm]).abs()
        return {
            "phi_sym_mae": float(phi_diff.mean().item()),
            "psi_sym_mae": float(psi_diff.mean().item()),
            "psi_sym_p99": float(torch.quantile(psi_diff.reshape(-1), 0.99).item()),
        }

    @torch.no_grad()
    def evaluate_collider_corner(model: HairNeuralMsMlp, device: torch.device, schema_ver: int = 4) -> dict[str, float]:
        """Stress-test the collider-interior mismatch corner (tauU=tauD=tauA=12, tauL in [0..4])."""
        model.eval()
        gen = torch.Generator(device=device)
        gen.manual_seed(9001)
        n = 4096
        x = torch.empty((n, INPUT_DIM), device=device, dtype=torch.float32)
        x[:, 0:5] = torch.rand((n, 5), device=device, generator=gen) * 2.0 - 1.0
        tau_l = torch.rand((n,), device=device, generator=gen) * 4.0
        tau_n = torch.minimum(tau_l, torch.rand((n,), device=device, generator=gen) * 4.0)
        e12 = math.log1p(12.0) * 0.25
        x[:, 5] = torch.clamp(torch.log1p(tau_l) * 0.25, max=1.5)
        x[:, 6] = torch.exp(-tau_l) if schema_ver >= 4 else (1.0 - torch.exp(-tau_l))
        x[:, 7] = 1.0 - torch.exp(-tau_n)
        x[:, 8] = e12
        x[:, 9] = e12
        x[:, 10] = e12
        # Half exact silver/white, half random full-RGB
        x[: n // 2, 11:14] = torch.tensor([0.992, 0.993, 0.996], device=device)
        x[n // 2 :, 11:14] = 0.05 + 0.95 * torch.rand((n - n // 2, 3), device=device, generator=gen)
        x[:, 14] = 0.26
        x[:, 15] = 0.32
        z, _ = model.forward_quantized(x, "coopvec_fp16")
        p = decode_hair_outputs(z, apply_caps=False)
        phi_sil = p["phi_ms"][: n // 2]
        psi_sil = p["psi_env"][: n // 2]
        return {
            "collider_max_phi": float(p["phi_ms"].max().item()),
            "collider_p99_phi": float(torch.quantile(p["phi_ms"].reshape(-1), 0.99).item()),
            "collider_max_psi": float(p["psi_env"].max().item()),
            "collider_silver_phi_spread_max": float((phi_sil.max(dim=1).values - phi_sil.min(dim=1).values).max().item()),
            "collider_silver_psi_spread_max": float((psi_sil.max(dim=1).values - psi_sil.min(dim=1).values).max().item()),
        }

    def export_nmmlp_bin(
        model: HairNeuralMsMlp,
        out_path: Path,
        material_tag: str,
        metadata_flags: int,
        feature_schema_version: int = DEFAULT_FEATURE_SCHEMA_VERSION,
    ) -> dict[str, Any]:
        if feature_schema_version not in SUPPORTED_FEATURE_SCHEMAS:
            raise ValueError(f"Unsupported feature_schema_version={feature_schema_version}")
        tag_bytes = material_tag.encode("ascii", errors="strict")
        if len(tag_bytes) >= 32:
            raise ValueError(f"materialTag too long: {material_tag!r}")
        tag_padded = tag_bytes.ljust(32, b"\x00")

        buf = bytearray()
        buf.extend(
            struct.pack(
                NMMLP_HEADER_FMT,
                NMMLP_MAGIC,
                NMMLP_VERSION,
                INPUT_DIM,
                model.hidden_dim,
                model.hidden_layers,
                OUTPUT_DIM,
                model.layer_count,
                NMMLP_META_BYTES,
            )
        )
        buf.extend(
            struct.pack(
                NMMLP_META_FMT,
                feature_schema_version,
                OUTPUT_MODE_HAIR_MS_EXP3,
                ACTIVATION_RELU,
                metadata_flags,
                WHITE_FURNACE_CAP,
                EXP_SHIFT,
                LOGIT_MIN,
                LOGIT_MAX,
                tag_padded,
            )
        )

        for idx, (w_t, b_t) in enumerate(model.dense_layers()):
            w = w_t.detach().cpu().numpy().astype("<f4", copy=False)
            b = b_t.detach().cpu().numpy().astype("<f4", copy=False)
            if not np.all(np.isfinite(w)) or not np.all(np.isfinite(b)):
                raise ValueError(f"Non-finite weights in layer {idx}")
            if not np.all(np.isfinite(w.astype(np.float16))) or not np.all(np.isfinite(b.astype(np.float16))):
                raise ValueError(f"FP16 overflow in layer {idx}")
            out_d, in_d = w.shape
            buf.extend(struct.pack(NMMLP_LAYER_FMT, out_d, in_d, out_d * in_d, out_d))
            buf.extend(np.ascontiguousarray(w, dtype="<f4").tobytes())
            buf.extend(np.ascontiguousarray(b, dtype="<f4").tobytes())

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(bytes(buf))

        info = verify_nmmlp_bin_stdlib(out_path)
        # Roundtrip forward check against live PyTorch model
        rng = np.random.default_rng(1234)
        probe_x = rng.uniform(-1.0, 1.0, size=(256, INPUT_DIM)).astype(np.float32)
        raw = out_path.read_bytes()
        offset = NMMLP_HEADER_BYTES + NMMLP_META_BYTES
        h = probe_x.copy()
        for i in range(model.layer_count):
            od, id_, wc, bc = struct.unpack_from(NMMLP_LAYER_FMT, raw, offset)
            offset += NMMLP_LAYER_HEADER_BYTES
            w = np.frombuffer(raw, dtype="<f4", count=wc, offset=offset).reshape(od, id_)
            offset += wc * 4
            b = np.frombuffer(raw, dtype="<f4", count=bc, offset=offset).reshape(od)
            offset += bc * 4
            h = h @ w.T + b
            if i < model.hidden_layers:
                h = np.maximum(h, 0.0)
        model_cpu = model.to("cpu").eval()
        with torch.no_grad():
            z_pt = model_cpu(torch.from_numpy(probe_x)).numpy()
        roundtrip_diff = float(np.max(np.abs(h - z_pt)))
        if roundtrip_diff > 1e-4:
            raise ValueError(f"Roundtrip forward diff too high: {roundtrip_diff}")
        info["roundtrip_max_diff"] = roundtrip_diff
        return info

    def train_profile(
        profile_name: str,
        hidden_dim: int,
        hidden_layers: int,
        material_tag: str,
        out_path: Path,
        ds: dict[str, Any],
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        device: torch.device,
        epochs: int,
        batch_size: int,
        lr: float,
        min_lr: float,
        seed: int,
        arch_mode: str,
        use_s3_augment: bool,
        sym_weight: float,
        achrom_weight: float,
        ood_weight: float,
        metadata_flags: int,
    ) -> dict[str, Any]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        x_train = torch.from_numpy(ds["features"][train_idx]).to(device)
        y_train = torch.from_numpy(ds["targets"][train_idx]).to(device)
        p_train = torch.from_numpy(ds["preset_ids"][train_idx].astype(np.int64)).to(device)
        x_val = torch.from_numpy(ds["features"][val_idx]).to(device)
        y_val = torch.from_numpy(ds["targets"][val_idx]).to(device)
        p_val = torch.from_numpy(ds["preset_ids"][val_idx].astype(np.int64)).to(device)
        phi_ss_val = torch.from_numpy(ds["phi_ss"][val_idx]).to(device)
        val_presets = ds["preset_ids"][val_idx]
        schema_ver = int(ds["feature_schema_version"])
        lss_aug_prob = 0.50 if schema_ver >= 4 else 0.0

        model = HairNeuralMsMlp(hidden_dim=hidden_dim, hidden_layers=hidden_layers, arch=arch_mode).to(device)
        unique_params = sum(p.numel() for p in model.parameters())
        exported_params = sum(w.numel() + b.numel() for w, b in model.dense_layers())
        arch = "->".join(["16"] + [str(hidden_dim)] * hidden_layers + ["8"])

        print(
            f"\n================ Training {profile_name} ({material_tag}: {arch} [{arch_mode}, schema=v{schema_ver}], "
            f"unique={unique_params:,}, exported={exported_params:,} params, "
            f"oodW={ood_weight}, flags={metadata_flags}) ================",
            flush=True,
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
        warmup_epochs = min(3, max(1, epochs // 20))
        qat_start = int(round(epochs * 0.75)) + 1

        def lr_lambda(ep: int) -> float:
            if ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs)
            prog = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
            cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
            min_ratio = min_lr / lr
            return min_ratio + (1.0 - min_ratio) * cos_v

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        n_train = x_train.shape[0]
        best_qat_psnr = -1e9
        best_state: dict[str, torch.Tensor] | None = None
        best_any_psnr = -1e9
        best_any_state: dict[str, torch.Tensor] | None = None
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            use_qat = epoch >= qat_start
            ep_ood_weight = ood_weight if epoch >= 5 else 0.0
            order = torch.randperm(n_train, device=device)
            acc_loss = 0.0
            steps = 0

            for start in range(0, n_train, batch_size):
                idx = order[start : start + batch_size]
                xb = x_train[idx]
                yb = y_train[idx]
                if lss_aug_prob > 0.0:
                    xb = apply_lss_poisson_aug_v4(xb, p_train[idx], aug_prob=lss_aug_prob)
                if use_s3_augment and arch_mode != "equivariant":
                    xb, yb, _ = apply_random_s3_permutation(xb, yb, non_identity_only=False)
                xb_perm = permute_light_features_v4(xb) if (schema_ver >= 4 and (steps % 2 == 0)) else None

                optimizer.zero_grad(set_to_none=True)
                loss, parts = compute_hair_loss(
                    model, xb, yb, use_qat,
                    schema_ver=schema_ver,
                    sym_weight=sym_weight, achrom_weight=achrom_weight, ood_weight=ep_ood_weight,
                    xb_perm=xb_perm,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                acc_loss += parts["total"]
                steps += 1

            scheduler.step()

            is_log_ep = (epoch == 1 or epoch % 10 == 0 or epoch == qat_start or epoch == epochs)
            if is_log_ep or (use_qat and epoch % 2 == 0):
                eval_mode = "coopvec_fp16" if use_qat else "fp32"
                vm = evaluate_hair_model(model, x_val, y_val, phi_ss_val, mode=eval_mode, schema_ver=schema_ver)
                if use_qat:
                    if vm["joint_psnr_db"] > best_any_psnr:
                        best_any_psnr = vm["joint_psnr_db"]
                        best_any_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if vm["joint_psnr_db"] > best_qat_psnr and vm["wf_raw_max"] <= WHITE_FURNACE_CAP:
                        best_qat_psnr = vm["joint_psnr_db"]
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if is_log_ep:
                    tag = "QAT16" if use_qat else "FP32 "
                    print(
                        f"  Epoch {epoch:3d}/{epochs} [{tag}] | lr={scheduler.get_last_lr()[0]:.2e} | "
                        f"loss={acc_loss / steps:.5f} | "
                        f"JointPSNR={vm['joint_psnr_db']:.2f} dB "
                        f"(Phi={vm['phi_psnr_db']:.2f}, Psi={vm['psi_psnr_db']:.2f}, HDR={vm['hdr_psnr_db']:.2f}) | "
                        f"wfRawMax={vm['wf_raw_max']:.4f}",
                        flush=True,
                    )

        train_secs = time.perf_counter() - t0
        chosen_state = best_state if best_state is not None else best_any_state
        if chosen_state is not None:
            model.load_state_dict(chosen_state)
        model.to(device).eval()

        m_fp32 = evaluate_hair_model(model, x_val, y_val, phi_ss_val, mode="fp32", schema_ver=schema_ver)
        m_port16 = evaluate_hair_model(model, x_val, y_val, phi_ss_val, mode="portable_fp16", schema_ver=schema_ver)
        m_coop16 = evaluate_hair_model(model, x_val, y_val, phi_ss_val, mode="coopvec_fp16", schema_ver=schema_ver)
        sym_metrics = evaluate_s3_symmetry(model, x_val)
        col_metrics = evaluate_collider_corner(model, device, schema_ver=schema_ver)

        m_lss_pure: dict[str, float] = {}
        skull_vs_bulk: dict[str, float] = {}
        light_invariance: dict[str, float] = {}
        if schema_ver >= 4:
            lss_gen = torch.Generator(device=device)
            lss_gen.manual_seed(9001)
            x_val_lss = apply_lss_poisson_aug_v4(x_val, p_val, aug_prob=1.0, generator=lss_gen)
            m_lss_pure = evaluate_hair_model(model, x_val_lss, y_val, phi_ss_val, mode="coopvec_fp16", schema_ver=schema_ver)
            with torch.no_grad():
                z_c, _ = model.forward_quantized(x_val, "coopvec_fp16")
                pr_c = decode_hair_outputs(z_c, apply_caps=True)
                m_skull = x_val[:, 6] < -0.25
                tau_tot = torch.expm1(torch.clamp(x_val[:, 5], 0.0, 1.5) * 4.0)
                tau_h = torch.clamp(tau_tot - torch.where(m_skull, 12.0, 0.0), min=0.0)
                m_bulk = (x_val[:, 6] > 0.0) & (tau_h >= 8.0)
                if bool(m_skull.any()):
                    skull_vs_bulk["skull_blocked_phi_ratio"] = float(
                        pr_c["phi_ms"][m_skull].mean().item() / max(y_val[m_skull, 0:3].mean().item(), 1e-8)
                    )
                if bool(m_bulk.any()):
                    skull_vs_bulk["thick_hair_bulk_phi_ratio"] = float(
                        pr_c["phi_ms"][m_bulk].mean().item() / max(y_val[m_bulk, 0:3].mean().item(), 1e-8)
                    )
                inv_gen = torch.Generator(device=device)
                inv_gen.manual_seed(4242)
                x_val_perm = permute_light_features_v4(x_val, generator=inv_gen)
                z_p, _ = model.forward_quantized(x_val_perm, "coopvec_fp16")
                pr_p = decode_hair_outputs(z_p, apply_caps=True)
                psi_abs_diff = torch.abs(pr_p["psi_env"] - pr_c["psi_env"])
                psi_rel_diff = psi_abs_diff / torch.clamp(pr_c["psi_env"], min=0.02)
                light_invariance = {
                    "psi_perm_mae": float(psi_abs_diff.mean().item()),
                    "psi_perm_p99_abs": float(torch.quantile(psi_abs_diff, 0.99).item()),
                    "psi_perm_mean_rel": float(psi_rel_diff.mean().item()),
                    "psi_perm_p99_rel": float(torch.quantile(psi_rel_diff, 0.99).item()),
                    "rup_perm_mae": float(torch.abs(pr_p["r_up"] - pr_c["r_up"]).mean().item()),
                    "renv_perm_mae": float(torch.abs(pr_p["r_env_ss"] - pr_c["r_env_ss"]).mean().item()),
                }

        with torch.no_grad():
            z_port, _ = model.forward_quantized(x_val, "portable_fp16")
            z_coop, _ = model.forward_quantized(x_val, "coopvec_fp16")
            p_port = decode_hair_outputs(z_port, apply_caps=True)
            p_coop = decode_hair_outputs(z_coop, apply_caps=True)
            parity_mse = 0.5 * (
                float(F.mse_loss(p_port["phi_ms"], p_coop["phi_ms"]).item())
                + float(F.mse_loss(p_port["psi_env"], p_coop["psi_env"]).item())
            )
            parity_psnr_db = 10.0 * math.log10(1.0 / max(parity_mse, 1e-12))

        per_preset: dict[str, dict[str, float]] = {}
        for pid, pname in enumerate(PRESET_NAMES):
            mask = torch.from_numpy(val_presets == pid).to(device)
            cnt = int(mask.sum().item())
            if cnt > 0:
                pm = evaluate_hair_model(model, x_val[mask], y_val[mask], phi_ss_val[mask], mode="coopvec_fp16", schema_ver=schema_ver)
                pm["count"] = float(cnt)
                per_preset[pname] = pm

        bin_info = export_nmmlp_bin(model, out_path, material_tag, metadata_flags, feature_schema_version=schema_ver)

        print(f"\n--- {material_tag} Final Held-Out Summary ({train_secs:.1f}s) ---", flush=True)
        print(
            f"  FP32         : Joint={m_fp32['joint_psnr_db']:.2f} dB "
            f"(Phi={m_fp32['phi_psnr_db']:.2f}, Psi={m_fp32['psi_psnr_db']:.2f}, HDR={m_fp32['hdr_psnr_db']:.2f}) | "
            f"MAE(Phi/Psi)={m_fp32['phi_mae']:.5f}/{m_fp32['psi_mae']:.5f}",
            flush=True,
        )
        print(
            f"  PortableFP16 : Joint={m_port16['joint_psnr_db']:.2f} dB "
            f"(delta={m_port16['joint_psnr_db'] - m_fp32['joint_psnr_db']:+.4f} dB)",
            flush=True,
        )
        print(
            f"  CoopVec FP16 : Joint={m_coop16['joint_psnr_db']:.2f} dB "
            f"(delta={m_coop16['joint_psnr_db'] - m_fp32['joint_psnr_db']:+.4f} dB) | "
            f"CoopVec-vs-Portable={parity_psnr_db:.2f} dB | maxAct={m_coop16['max_hidden_act']:.2f}",
            flush=True,
        )
        if m_lss_pure:
            print(
                f"  Pure LSS Val : Joint={m_lss_pure['joint_psnr_db']:.2f} dB "
                f"(Phi={m_lss_pure['phi_psnr_db']:.2f} dB [{m_lss_pure['phi_psnr_db'] - m_coop16['phi_psnr_db']:+.2f} dB], "
                f"Psi={m_lss_pure['psi_psnr_db']:.2f}, HDR={m_lss_pure['hdr_psnr_db']:.2f}) | "
                f"skullRatio={skull_vs_bulk.get('skull_blocked_phi_ratio', 0.0):.3f}x, "
                f"bulkRatio={skull_vs_bulk.get('thick_hair_bulk_phi_ratio', 0.0):.3f}x",
                flush=True,
            )
        if light_invariance:
            print(
                f"  LightInvVal  : Psi perm MAE={light_invariance['psi_perm_mae']:.5f} "
                f"(meanRel={100.0 * light_invariance['psi_perm_mean_rel']:.2f}%, "
                f"p99Rel={100.0 * light_invariance['psi_perm_p99_rel']:.2f}%), "
                f"rUp MAE={light_invariance['rup_perm_mae']:.4f}, rEnvSs MAE={light_invariance['renv_perm_mae']:.4f}",
                flush=True,
            )
        print(
            f"  S3 Equivar   : phiSymMAE={sym_metrics['phi_sym_mae']:.5f}, "
            f"psiSymMAE={sym_metrics['psi_sym_mae']:.5f}, psiSymP99={sym_metrics['psi_sym_p99']:.5f}",
            flush=True,
        )
        print(
            f"  Collider OOD : maxPhi={col_metrics['collider_max_phi']:.4f} (p99={col_metrics['collider_p99_phi']:.4f}), "
            f"maxPsi={col_metrics['collider_max_psi']:.4f} | "
            f"silverSpreadMax(Phi/Psi)={col_metrics['collider_silver_phi_spread_max']:.4f}/"
            f"{col_metrics['collider_silver_psi_spread_max']:.4f}",
            flush=True,
        )
        print(
            f"  WhiteFurnace : allRawMax={m_coop16['wf_raw_max']:.4f}, allCapMax={m_coop16['wf_cap_max']:.4f}"
            + (
                f" | WF spread(mean/p99/max)="
                f"{per_preset['WhiteFurnace']['psi_channel_spread_mean']:.4f}/"
                f"{per_preset['WhiteFurnace']['psi_channel_spread_p99']:.4f}/"
                f"{per_preset['WhiteFurnace']['psi_channel_spread_max']:.4f}"
                if "WhiteFurnace" in per_preset
                else ""
            ),
            flush=True,
        )
        if "AchromaticNeutral" in per_preset:
            am = per_preset["AchromaticNeutral"]
            print(
                f"  Achromatic   : Joint={am['joint_psnr_db']:.2f} dB | "
                f"psiSpread(mean/p99/max)="
                f"{am['psi_channel_spread_mean']:.4f}/{am['psi_channel_spread_p99']:.4f}/{am['psi_channel_spread_max']:.4f}",
                flush=True,
            )
        print("  Per-Preset Held-Out (CoopVec FP16):", flush=True)
        for pname, pm in per_preset.items():
            print(
                f"    {pname:18s} (n={int(pm['count']):5d}): Joint={pm['joint_psnr_db']:5.2f} dB "
                f"(Phi={pm['phi_psnr_db']:5.2f}, Psi={pm['psi_psnr_db']:5.2f}, HDR={pm['hdr_psnr_db']:5.2f}) | "
                f"MAE(Phi/Psi)={pm['phi_mae']:.4f}/{pm['psi_mae']:.4f} | wfRawMax={pm['wf_raw_max']:.4f}",
                flush=True,
            )
        print(
            f"  Exported     : {out_path} (schema=v{bin_info['feature_schema_version']}, {bin_info['file_bytes']:,} B, {bin_info['param_count']:,} params, "
            f"flags={bin_info['flags']}, max|W|={bin_info['max_abs_weight']:.3f}, max|b|={bin_info['max_abs_bias']:.3f}, "
            f"roundtripDiff={bin_info['roundtrip_max_diff']:.2e})",
            flush=True,
        )

        return {
            "profile": profile_name,
            "material_tag": material_tag,
            "architecture": arch,
            "arch_mode": arch_mode,
            "feature_schema_version": schema_ver,
            "hidden_dim": hidden_dim,
            "hidden_layers": hidden_layers,
            "unique_param_count": unique_params,
            "param_count": exported_params,
            "train_seconds": train_secs,
            "epochs": epochs,
            "metadata_flags": metadata_flags,
            "fp32": m_fp32,
            "portable_fp16": m_port16,
            "coopvec_fp16": m_coop16,
            "lss_pure_coopvec_fp16": m_lss_pure,
            "skull_vs_bulk": skull_vs_bulk,
            "light_invariance": light_invariance,
            "s3_symmetry": sym_metrics,
            "collider_ood": col_metrics,
            "coopvec_vs_portable_psnr_db": parity_psnr_db,
            "per_preset_coopvec_fp16": per_preset,
            "binary_verify": bin_info,
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[HairTrain] Device: {device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else f'CPU {torch.get_num_threads()}T'})",
        flush=True,
    )

    ds = load_hair_dataset(args.dataset)
    scene_count = ds["scene_count"]
    val_scenes = min(max(1, args.val_scenes), max(1, scene_count // 4))
    first_val_scene = scene_count - val_scenes
    is_val = ds["scene_ids"] >= first_val_scene
    val_idx = np.flatnonzero(is_val)
    train_idx = np.flatnonzero(~is_val)

    is_full_gamut = args.gamut == "full"
    arch_mode = args.arch if args.arch != "auto" else ("equivariant" if is_full_gamut else "dense")
    use_s3_augment = is_full_gamut and (not args.no_s3_augment) and (arch_mode != "equivariant")
    sym_weight = args.sym_weight if (is_full_gamut and arch_mode != "equivariant") else 0.0
    achrom_weight = args.achrom_weight if (is_full_gamut and arch_mode != "equivariant") else 0.0
    ood_weight = args.ood_weight
    metadata_flags = FLAG_FULL_GAMUT if is_full_gamut else 0

    print(
        f"[HairTrain] Loaded {ds['num_samples']:,} samples (schema=v{ds['feature_schema_version']}, {scene_count} scenes, {ds['paths_per_query']} paths/query, "
        f"gamut={args.gamut}, arch={arch_mode}) | Unseen-scene split: train={len(train_idx):,} (scenes 0..{first_val_scene - 1}), "
        f"val={len(val_idx):,} (scenes {first_val_scene}..{scene_count - 1})",
        flush=True,
    )

    selected = ["perf", "balanced", "quality"] if args.profile == "all" else [args.profile]
    results: dict[str, Any] = {
        "dataset": str(args.dataset),
        "feature_schema_version": int(ds["feature_schema_version"]),
        "gamut": args.gamut,
        "arch_mode": arch_mode,
        "s3_augment": use_s3_augment,
        "sym_weight": sym_weight,
        "achrom_weight": achrom_weight,
        "ood_weight": ood_weight,
        "metadata_flags": metadata_flags,
        "num_samples": ds["num_samples"],
        "scene_count": scene_count,
        "paths_per_query": ds["paths_per_query"],
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "val_scenes_range": [int(first_val_scene), int(scene_count - 1)],
        "profiles": {},
    }

    for idx, prof in enumerate(selected):
        cfg = PROFILES[prof]
        res = train_profile(
            profile_name=prof,
            hidden_dim=cfg["hidden_dim"],
            hidden_layers=cfg["hidden_layers"],
            material_tag=cfg["tag"],
            out_path=args.out_dir / cfg["filename"],
            ds=ds,
            train_idx=train_idx,
            val_idx=val_idx,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            min_lr=args.min_lr,
            seed=args.seed + idx * 17,
            arch_mode=arch_mode,
            use_s3_augment=use_s3_augment,
            sym_weight=sym_weight,
            achrom_weight=achrom_weight,
            ood_weight=ood_weight,
            metadata_flags=metadata_flags,
        )
        results["profiles"][prof] = res

    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\n[HairTrain] Saved metrics summary -> {args.metrics_out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train & verify Metallic Neural Hair Multiple Scattering MLPs (.nmmlp.bin)"
    )
    ap.add_argument("--verify", type=Path, default=None, help="Verify a .nmmlp.bin asset (no PyTorch required)")
    ap.add_argument("--dataset", type=Path, default=None, help="Path to NHMS v1 dataset from GenerateHairDataset.cu")
    ap.add_argument("--profile", choices=("perf", "balanced", "quality", "all"), default="all")
    ap.add_argument("--gamut", choices=("full", "melanin"), default="full", help="Training gamut & metadata flag mode")
    ap.add_argument(
        "--arch",
        choices=("auto", "equivariant", "dense"),
        default="auto",
        help="MLP parameterization: equivariant (exact S3 block-tied, default for --gamut full) or dense",
    )
    ap.add_argument("--no-s3-augment", action="store_true", help="Disable S3 RGB channel-permutation augmentation (dense arch)")
    ap.add_argument("--sym-weight", type=float, default=0.25, help="S3 permutation consistency weight (dense arch)")
    ap.add_argument("--achrom-weight", type=float, default=2.0, help="Achromatic neutrality variance weight (dense arch)")
    ap.add_argument("--ood-weight", type=float, default=1.5, help="Global energy & deep-occlusion OOD consistency weight")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "Asset" / "Strands" / "HairNeural")
    ap.add_argument("--metrics-out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=120, help="Total epochs (75%% FP32 + 25%% FP16-QAT)")
    ap.add_argument("--batch-size", type=int, default=4096, help="Mini-batch size")
    ap.add_argument("--lr", type=float, default=4.0e-3, help="Peak AdamW learning rate")
    ap.add_argument("--min-lr", type=float, default=1.0e-5, help="Final cosine LR")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--val-scenes", type=int, default=12, help="Trailing unseen scenes held out for validation")
    args = ap.parse_args()

    if args.verify is not None:
        info = verify_nmmlp_bin_stdlib(args.verify)
        print(json.dumps(info, indent=2))
        return

    if args.dataset is None:
        ap.error("--dataset is required when not using --verify")

    run_training(args)


if __name__ == "__main__":
    main()
