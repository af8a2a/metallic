#!/usr/bin/env python3
"""
TrainLearnedMotionMatching.py — M6.3 RTX PyTorch CUDA Trainer & MCNN v1 Exporter.

Trains Metallic's style- and gait-conditioned Learned Motion Matching (LMM) 3-network suite
directly from the M6.2 AnnieMotionDB (.mcmdb.bin + .mcanim.bin) on AnnieFullBody's exact
24-bone canonical XPMSSE core skeleton with differentiable Forward Kinematics loss:

  1. Decompressor (68 -> 512 -> 512 -> 158, ELU):
       Input:  [feature_27, latent_32, style_5, gait_4]
       Output: [24 core bone 6D rest-relative rotations (144),
                Root/COM/Pelvis local pos deltas (9),
                rootVelLocalX, rootVelLocalZ, rootYawRateRad (3),
                footContactL, footContactR (2)]
  2. Stepper (68 -> 384 -> 384 -> 59, ELU):
       Input:  [feature_27, latent_32, style_5, gait_4]
       Output: [deltaFeature_27, deltaLatent_32] per 1/60s step
       Trained with K=8 multi-step autoregressive rollout loss + manifold noise injection
       for drift-free infinite 60 Hz stepping.
  3. Projector (36 -> 384 -> 384 -> 59, ELU):
       Input:  [queryFeature_27, style_5, gait_4]
       Output: [nearestValidFeature_27, nearestValidLatent_32]
       Trained on clean + perturbed GPU exact nearest-neighbor pairs for O(1) ~15 us query projection.

Exports 32-byte AVX2-aligned MCNN v1 weight packages (.mcnnet.bin) + AnnieLearnedMM.mclmm.json
consumed by C++ SimdMlpRuntime (INeuralModelRuntime) & LearnedMotionMatchingBackend.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Canonical Constants (must match CharacterMotionSynthesis.h / CharacterNeuralRuntime.h!)
# ---------------------------------------------------------------------------

CORE_BONE_NAMES: list[str] = [
    "NPC Root [Root]",
    "NPC COM [COM ]",
    "NPC Pelvis [Pelv]",
    "NPC Spine [Spn0]",
    "NPC Spine1 [Spn1]",
    "NPC Spine2 [Spn2]",
    "NPC Neck [Neck]",
    "NPC Head [Head]",
    "NPC L Clavicle [LClv]",
    "NPC L UpperArm [LUar]",
    "NPC L Forearm [LLar]",
    "NPC L Hand [LHnd]",
    "NPC R Clavicle [RClv]",
    "NPC R UpperArm [RUar]",
    "NPC R Forearm [RLar]",
    "NPC R Hand [RHnd]",
    "NPC L Thigh [LThg]",
    "NPC L Calf [LClf]",
    "NPC L Foot [Lft ]",
    "NPC L Toe0 [LToe]",
    "NPC R Thigh [RThg]",
    "NPC R Calf [RClf]",
    "NPC R Foot [Rft ]",
    "NPC R Toe0 [RToe]",
]

FEATURE_DIM = 27
PADDED_DB_DIM = 28
LATENT_DIM = 32
STYLE_DIM = 5
GAIT_DIM = 4
POSE_DIM = 24 * 6 + 3 * 3 + 3 + 2  # 158
STATE_DIM = FEATURE_DIM + LATENT_DIM  # 59

MCNN_MAGIC = b"MCNN"
MCNN_VERSION = 1
MCNN_PAD_WIDTH = 8  # 8 floats = 32 bytes for aligned AVX2
MCLB_MAGIC = b"MCLB"
MCLB_VERSION = 1
MCLB_HDR_FLAG_HAS_CLIP_META = 1
MCLB_ANC_FLAG_FORWARD = 1 << 0       # |moveAngleDeg| <= 15 deg
MCLB_ANC_FLAG_CURVE = 1 << 1         # clip.curveMode
MCLB_ANC_FLAG_MIRRORED = 1 << 2      # clip.mirrored
MCLB_ANC_FLAG_TRUE_STRAFE = 1 << 3   # styleId == 0 (authentic 8-way strafe) or forward clip
MCLB_ANC_FLAG_LOW_SWING = 1 << 4     # near double-support / low foot clearance launch frame
MCLB_ANC_FLAG_LOOPING = 1 << 5       # closed looping clip ring for piecewise-linear projection
ACT_LINEAR = 0
ACT_RELU = 1
ACT_ELU = 2
ACT_TANH = 3

STYLE_NAMES = ["SQ_8Way", "Runway", "Goetia", "Vanargand", "Leviathan"]
GAIT_NAMES = ["Idle", "Walk", "Run", "Sprint"]

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_CHAR = DEFAULT_REPO_ROOT / "Asset" / "LookDev" / "GroomShowcase" / "LocalCharacters" / "AnnieFullBody"
DEFAULT_MOTION_DB = DEFAULT_LOCAL_CHAR / "Animations" / "MotionDB" / "AnnieMotionDB.mcmdb.bin"
DEFAULT_MCCHAR_JSON = DEFAULT_LOCAL_CHAR / "AnnieFullBody.mcchar.json"
DEFAULT_OUT_DIR = DEFAULT_LOCAL_CHAR / "Animations" / "MotionDB" / "NeuralLMM"


# ---------------------------------------------------------------------------
# Binary Readers: MCDB v1 & MCAN v1
# ---------------------------------------------------------------------------

def align_up(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) & ~(alignment - 1)


def load_mcdb_v1(db_path: Path) -> dict[str, Any]:
    raw = db_path.read_bytes()
    hdr = struct.unpack_from("<IIIIIIIIIIIffffIIIIIIIII", raw, 0)
    (
        magic, version, flags, raw_dim, padded_dim, clip_count, frame_count,
        small_cnt, large_cnt, small_sz, large_sz, sample_hz, h0, h1, h2,
        name_blob_bytes, norm_off, clip_off, name_off, meta_off, feat_off,
        small_off, large_off, _res,
    ) = hdr
    assert magic == 0x4244434D and version == 1, f"Invalid MCDB header: {hex(magic)} v{version}"
    assert raw_dim == FEATURE_DIM and padded_dim == PADDED_DB_DIM

    mean = np.frombuffer(raw, dtype="<f4", count=padded_dim, offset=norm_off).copy()
    std = np.frombuffer(raw, dtype="<f4", count=padded_dim, offset=norm_off + padded_dim * 4).copy()
    std = np.where(std > 1e-5, std, 1.0).astype(np.float32)
    inv_std = (1.0 / std).astype(np.float32)

    clips = []
    for i in range(clip_count):
        rec = struct.unpack_from("<IIIIBBBBffffIII", raw, clip_off + i * 48)
        n_off, n_len, f_start, f_cnt, style_id, gait_tag, cflags, _r0, dur, nom_spd, mv_ang, turn_yaw, _, _, _ = rec
        stem = raw[name_off + n_off : name_off + n_off + n_len].decode("utf-8", errors="replace")
        clips.append({
            "index": i,
            "stem": stem,
            "frameStart": f_start,
            "frameCount": f_cnt,
            "styleId": style_id,
            "gaitTag": gait_tag,
            "looping": bool(cflags & 1),
            "mirrored": bool(cflags & 2),
            "curveMode": bool(cflags & 4),
            "durationSec": dur,
            "nominalSpeedMps": nom_spd,
            "moveAngleDeg": mv_ang,
            "turnYawDeg": turn_yaw,
        })

    # Frame metadata (32B each)
    meta_dt = np.dtype([
        ("clipIndex", "<u2"),
        ("styleId", "<u1"),
        ("gaitTag", "<u1"),
        ("searchable", "<u1"),
        ("flags", "<u1"),
        ("reserved", "<u2"),
        ("clipTimeSec", "<f4"),
        ("rootVelLocalX", "<f4"),
        ("rootVelLocalZ", "<f4"),
        ("rootYawRateRad", "<f4"),
        ("footContactL", "<f4"),
        ("footContactR", "<f4"),
    ])
    meta = np.frombuffer(raw, dtype=meta_dt, count=frame_count, offset=meta_off).copy()
    feats_norm = np.frombuffer(raw, dtype="<f4", count=frame_count * padded_dim, offset=feat_off).reshape(frame_count, padded_dim).copy()
    feats_raw = feats_norm[:, :FEATURE_DIM] * std[:FEATURE_DIM] + mean[:FEATURE_DIM]

    return {
        "sampleHz": sample_hz,
        "mean": mean[:FEATURE_DIM],
        "invStd": inv_std[:FEATURE_DIM],
        "std": std[:FEATURE_DIM],
        "clips": clips,
        "meta": meta,
        "featsNorm": feats_norm[:, :FEATURE_DIM].astype(np.float32),
        "featsRaw": feats_raw.astype(np.float32),
    }


def load_mcan_clip(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    (
        magic, ver, flags, n_frames, n_tracks, dur, fps, ankle_y,
        nb_bytes, td_off, nb_off, rot_off, pos_off, scl_off, rm_off, _res,
    ) = struct.unpack_from("<4sIIIIfffIIIIIIII", raw, 0)
    assert magic == b"MCAN" and ver == 1, f"Invalid MCAN: {path}"
    tracks: dict[str, dict[str, Any]] = {}
    for i in range(n_tracks):
        n_off, n_len, tflags, r0, p0, s0, _, _ = struct.unpack_from("<IIIIIIII", raw, td_off + i * 32)
        name = raw[nb_off + n_off : nb_off + n_off + n_len].decode("utf-8", errors="replace")
        tr: dict[str, Any] = {"flags": tflags}
        if tflags & 1:
            cnt = n_frames if (tflags & 2) else 1
            q = np.frombuffer(raw, dtype="<f4", count=cnt * 4, offset=rot_off + r0 * 16).reshape(cnt, 4).copy()
            # Normalize quaternions (xyzw)
            nrm = np.linalg.norm(q, axis=1, keepdims=True)
            q = np.where(nrm > 1e-6, q / np.maximum(nrm, 1e-6), np.array([[0, 0, 0, 1]], dtype=np.float32))
            tr["rot"] = q
        if tflags & 4:
            cnt = n_frames if (tflags & 8) else 1
            tr["pos"] = np.frombuffer(raw, dtype="<f4", count=cnt * 3, offset=pos_off + p0 * 12).reshape(cnt, 3).copy()
        tracks[name] = tr
    return {
        "frameCount": n_frames,
        "durationSec": dur,
        "sampleHz": fps,
        "looping": bool(flags & 1),
        "tracks": tracks,
    }


def quat_slerp_np(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vectorized SLERP on (N, 4) xyzw quaternions with t in (N, 1)."""
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), -1.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    near = sin_t < 1e-4
    s0 = np.where(near, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(near, 1.0, sin_t))
    s1 = np.where(near, t, np.sin(t * theta) / np.where(near, 1.0, sin_t))
    out = s0 * q0 + s1 * q1
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-8)
    return out.astype(np.float32)


def quat_to_rot6d_np(q: np.ndarray) -> np.ndarray:
    """Matches CharacterMotionSynthesis.h::animQuatToRot6D bit-for-bit! q=(..., 4) xyzw -> (..., 6)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack([
        1.0 - 2.0 * (yy + zz),
        2.0 * (xy + wz),
        2.0 * (xz - wy),
        2.0 * (xy - wz),
        1.0 - 2.0 * (xx + zz),
        2.0 * (yz + wx),
    ], axis=-1).astype(np.float32)


def sample_clip_core_poses(clip: dict[str, Any], times_sec: np.ndarray, looping: bool) -> tuple[np.ndarray, np.ndarray]:
    """Sample all 24 core bone rest-relative rot6D (T, 24, 6) and Root/COM/Pelvis posDelta (T, 3, 3)."""
    n_t = len(times_sec)
    nf = clip["frameCount"]
    dur = max(clip["durationSec"], 1e-5)
    if nf <= 1:
        f_idx0 = np.zeros(n_t, dtype=np.int32)
        f_idx1 = np.zeros(n_t, dtype=np.int32)
        frac = np.zeros((n_t, 1), dtype=np.float32)
    else:
        if looping:
            wt = np.mod(times_sec, dur)
            u = np.clip(wt / dur, 0.0, 1.0) * (nf - 1)
        else:
            wt = np.clip(times_sec, 0.0, dur)
            u = np.clip(wt / dur, 0.0, 1.0) * (nf - 1)
        f_idx0 = np.floor(u).astype(np.int32)
        f_idx0 = np.clip(f_idx0, 0, nf - 1)
        f_idx1 = np.minimum(f_idx0 + 1, nf - 1)
        frac = (u - f_idx0).reshape(n_t, 1).astype(np.float32)

    rot6d = np.zeros((n_t, 24, 6), dtype=np.float32)
    rot6d[:, :, 0] = 1.0
    rot6d[:, :, 4] = 1.0
    pos_delta = np.zeros((n_t, 3, 3), dtype=np.float32)

    tracks = clip["tracks"]
    for bi, bname in enumerate(CORE_BONE_NAMES):
        tr = tracks.get(bname)
        if tr is None:
            continue
        if "rot" in tr:
            q_arr = tr["rot"]
            if len(q_arr) == 1:
                q_s = np.repeat(q_arr, n_t, axis=0)
            else:
                q_s = quat_slerp_np(q_arr[f_idx0], q_arr[f_idx1], frac)
            rot6d[:, bi, :] = quat_to_rot6d_np(q_s)
        if bi < 3 and "pos" in tr:
            p_arr = tr["pos"]
            if len(p_arr) == 1:
                pos_delta[:, bi, :] = p_arr[0]
            else:
                pos_delta[:, bi, :] = p_arr[f_idx0] * (1.0 - frac) + p_arr[f_idx1] * frac
    return rot6d, pos_delta


# ---------------------------------------------------------------------------
# Differentiable 24-Core-Bone XPMSSE Forward Kinematics (Exact AnnieFullBody!)
# ---------------------------------------------------------------------------

def build_core_fk_tables(mcchar_path: Path) -> tuple[list[int], np.ndarray, np.ndarray]:
    """
    For each core bone i in [0..23], finds its nearest core ancestor p_core[i] (-1 for Root)
    and computes:
      - bridge_mat[i]: 4x4 static rest transform from p_core[i] to core bone i's parent * restLocal(i)
        WAIT: since rest-relative rotation multiplies on the RIGHT of restLocal(i), and posDelta adds
        to restLocal(i)'s translation, we separate:
          parent_bridge[i] = product of intermediate static CME restLocal matrices from p_core[i] to parent(i)
          rest_local[i]    = 4x4 restLocalMatrix of bone i
        So local_mat(i) has translation = rest_pos[i] + posDelta[i], rotation = rest_rot[i] @ R_delta[i],
        and world_mat[i] = world_mat[p_core[i]] @ parent_bridge[i] @ local_mat(i)!
    """
    d = json.loads(mcchar_path.read_text(encoding="utf-8"))
    bones = d["skeleton"]["bones"]
    by_name = {b["name"]: b for b in bones}
    core_rig_to_idx = {by_name[name]["index"]: i for i, name in enumerate(CORE_BONE_NAMES)}

    def mat4(b: dict[str, Any]) -> np.ndarray:
        return np.array(b["restLocalMatrix"], dtype=np.float32).reshape(4, 4)

    p_core: list[int] = []
    parent_bridge = np.zeros((24, 4, 4), dtype=np.float32)
    rest_local = np.zeros((24, 4, 4), dtype=np.float32)

    for i, name in enumerate(CORE_BONE_NAMES):
        b = by_name[name]
        rest_local[i] = mat4(b)
        cur = b["parent"]
        chain: list[np.ndarray] = []
        found_p = -1
        while cur >= 0:
            if cur in core_rig_to_idx:
                found_p = core_rig_to_idx[cur]
                break
            chain.append(mat4(bones[cur]))
            cur = bones[cur]["parent"]
        p_core.append(found_p)
        m = np.eye(4, dtype=np.float32)
        for cm in reversed(chain):
            m = m @ cm
        parent_bridge[i] = m
    return p_core, parent_bridge, rest_local


def rot6d_to_mat3_torch(r6: torch.Tensor) -> torch.Tensor:
    """Differentiable Gram-Schmidt 6D -> 3x3 rotation matrix (column vectors c0, c1, c2). r6: (..., 6) -> (..., 3, 3)."""
    c0 = F.normalize(r6[..., 0:3], dim=-1, eps=1e-6)
    c1 = r6[..., 3:6] - (c0 * r6[..., 3:6]).sum(dim=-1, keepdim=True) * c0
    c1 = F.normalize(c1, dim=-1, eps=1e-6)
    c2 = torch.cross(c0, c1, dim=-1)
    return torch.stack([c0, c1, c2], dim=-1)


class DifferentiableCoreFK(nn.Module):
    def __init__(self, p_core: list[int], parent_bridge: np.ndarray, rest_local: np.ndarray):
        super().__init__()
        self.p_core = p_core
        self.register_buffer("bridge_R", torch.from_numpy(parent_bridge[:, :3, :3].copy()))
        self.register_buffer("bridge_t", torch.from_numpy(parent_bridge[:, :3, 3].copy()))
        self.register_buffer("rest_R", torch.from_numpy(rest_local[:, :3, :3].copy()))
        self.register_buffer("rest_t", torch.from_numpy(rest_local[:, :3, 3].copy()))

    def forward(self, rot6d: torch.Tensor, pos_delta: torch.Tensor) -> torch.Tensor:
        """
        rot6d:     (B, 24, 6) rest-relative 6D rotations
        pos_delta: (B, 3, 3)  local translation deltas for [Root, COM, Pelvis]
        Returns:   world_pos (B, 24, 3) in meters
        """
        R_delta = rot6d_to_mat3_torch(rot6d)  # (B, 24, 3, 3)
        world_R: list[torch.Tensor] = []
        world_t: list[torch.Tensor] = []
        for i in range(24):
            R_loc = torch.matmul(self.rest_R[i], R_delta[:, i])  # (B, 3, 3)
            t_loc = self.rest_t[i].unsqueeze(0) + (pos_delta[:, i] if i < 3 else 0.0)  # (B, 3)
            # Multiply through static CME bridge: bridge @ local
            R_eff = torch.matmul(self.bridge_R[i], R_loc)
            t_eff = torch.matmul(t_loc, self.bridge_R[i].transpose(0, 1)) + self.bridge_t[i].unsqueeze(0)
            p = self.p_core[i]
            if p < 0:
                world_R.append(R_eff)
                world_t.append(t_eff)
            else:
                wp_R = world_R[p]
                wp_t = world_t[p]
                world_R.append(torch.matmul(wp_R, R_eff))
                world_t.append(torch.matmul(wp_R, t_eff.unsqueeze(-1)).squeeze(-1) + wp_t)
        return torch.stack(world_t, dim=1)  # (B, 24, 3)


# ---------------------------------------------------------------------------
# Neural Modules (ELU MLPs matching C++ SimdMlpRuntime MCNN v1!)
# ---------------------------------------------------------------------------

class LmmMlp(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ELU(alpha=1.0))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def export_mcnn_v1(
    path: Path,
    mlp: LmmMlp,
    in_mean: np.ndarray,
    in_std: np.ndarray,
    out_mean: np.ndarray,
    out_std: np.ndarray,
) -> int:
    """Export PyTorch LmmMlp to 32-byte AVX2-aligned MCNN v1 binary (.mcnnet.bin)."""
    linears: list[tuple[nn.Linear, int]] = []
    seq = list(mlp.net)
    idx = 0
    while idx < len(seq):
        m = seq[idx]
        assert isinstance(m, nn.Linear)
        act = ACT_LINEAR
        if idx + 1 < len(seq):
            nxt = seq[idx + 1]
            if isinstance(nxt, nn.ReLU):
                act = ACT_RELU
                idx += 1
            elif isinstance(nxt, nn.ELU):
                act = ACT_ELU
                idx += 1
            elif isinstance(nxt, nn.Tanh):
                act = ACT_TANH
                idx += 1
        linears.append((m, act))
        idx += 1

    in_dim = int(in_mean.shape[0])
    out_dim = int(out_mean.shape[0])
    in_inv_std = np.where(in_std > 1e-6, 1.0 / in_std, 1.0).astype(np.float32)
    in_mean_f = in_mean.astype(np.float32)
    out_mean_f = out_mean.astype(np.float32)
    out_std_f = out_std.astype(np.float32)

    max_hidden = max([in_dim, out_dim] + [lin.out_features for lin, _ in linears])
    layer_count = len(linears)

    # Layout offsets (32-byte aligned sections)
    header_sz = 64
    in_norm_off = align_up(header_sz, 32)
    out_norm_off = align_up(in_norm_off + in_dim * 2 * 4, 32)
    layer_table_off = align_up(out_norm_off + out_dim * 2 * 4, 32)
    weights_off = align_up(layer_table_off + layer_count * 32, 32)

    weight_blobs = bytearray()
    layer_descs: list[bytes] = []
    cur_w_off = weights_off
    for lin, act in linears:
        w = lin.weight.detach().cpu().numpy().astype(np.float32)  # (out, in)
        b = lin.bias.detach().cpu().numpy().astype(np.float32)    # (out,)
        l_out, l_in = w.shape
        padded_in = align_up(l_in, MCNN_PAD_WIDTH)
        w_pad = np.zeros((l_out, padded_in), dtype=np.float32)
        w_pad[:, :l_in] = w

        # Align weight block to 32 bytes
        pad_pre = align_up(cur_w_off, 32) - cur_w_off
        if pad_pre:
            weight_blobs.extend(b"\x00" * pad_pre)
            cur_w_off += pad_pre
        w_file_off = cur_w_off
        wb = w_pad.tobytes()
        weight_blobs.extend(wb)
        cur_w_off += len(wb)

        pad_b = align_up(cur_w_off, 32) - cur_w_off
        if pad_b:
            weight_blobs.extend(b"\x00" * pad_b)
            cur_w_off += pad_b
        b_file_off = cur_w_off
        bb = b.tobytes()
        weight_blobs.extend(bb)
        cur_w_off += len(bb)

        layer_descs.append(struct.pack(
            "<IIIIIIII",
            l_in, l_out, padded_in, act, w_file_off, b_file_off, 0, 0
        ))

    total_bytes = align_up(cur_w_off, 32)
    out_buf = bytearray(total_bytes)

    struct.pack_into(
        "<4sIIIIIIIIIIIIIII",
        out_buf, 0,
        MCNN_MAGIC, MCNN_VERSION, 0,
        layer_count, in_dim, out_dim, max_hidden, MCNN_PAD_WIDTH,
        in_norm_off, out_norm_off, layer_table_off, weights_off,
        total_bytes, 0, 0, 0,
    )
    in_norm_bytes = in_mean_f.tobytes() + in_inv_std.tobytes()
    out_buf[in_norm_off : in_norm_off + len(in_norm_bytes)] = in_norm_bytes
    out_norm_bytes = out_mean_f.tobytes() + out_std_f.tobytes()
    out_buf[out_norm_off : out_norm_off + len(out_norm_bytes)] = out_norm_bytes
    for i, ld in enumerate(layer_descs):
        out_buf[layer_table_off + i * 32 : layer_table_off + (i + 1) * 32] = ld
    out_buf[weights_off : weights_off + len(weight_blobs)] = weight_blobs

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out_buf)
    return total_bytes


def export_mclmb_v1(
    path: Path,
    states: np.ndarray,
    style_ids: np.ndarray,
    gait_ids: np.ndarray,
    anchor_flags: np.ndarray | None = None,
    clip_ids: np.ndarray | None = None,
) -> int:
    """Export compact on-manifold latent anchor bank (MCLB v1, 32-byte aligned)."""
    assert states.ndim == 2 and states.shape[1] == STATE_DIM
    n = int(states.shape[0])
    header_sz = 32
    meta_off = align_up(header_sz, 32)
    meta_bytes = n * 4  # uint8 styleId, uint8 gaitId, uint8 flags, uint8 clipId
    states_off = align_up(meta_off + meta_bytes, 32)
    states_f = np.ascontiguousarray(states, dtype=np.float32)
    states_bytes = states_f.nbytes
    total_bytes = align_up(states_off + states_bytes, 32)

    has_clip_meta = (anchor_flags is not None and clip_ids is not None)
    hdr_flags = MCLB_HDR_FLAG_HAS_CLIP_META if has_clip_meta else 0
    out_buf = bytearray(total_bytes)
    struct.pack_into(
        "<4sIIIIIII",
        out_buf, 0,
        MCLB_MAGIC, MCLB_VERSION, n, STATE_DIM,
        meta_off, states_off, total_bytes, hdr_flags,
    )
    meta_arr = np.zeros((n, 4), dtype=np.uint8)
    meta_arr[:, 0] = style_ids.astype(np.uint8)
    meta_arr[:, 1] = gait_ids.astype(np.uint8)
    if has_clip_meta:
        meta_arr[:, 2] = anchor_flags.astype(np.uint8)
        meta_arr[:, 3] = clip_ids.astype(np.uint8)
    out_buf[meta_off : meta_off + meta_bytes] = meta_arr.tobytes()
    out_buf[states_off : states_off + states_bytes] = states_f.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out_buf)
    return total_bytes


def compute_clip_anchor_flags_and_ids(
    feats_raw_slice: np.ndarray,
    idxs_local: np.ndarray,
    style_id: int,
    clip_index: int,
    move_angle_deg: float,
    curve_mode: bool,
    mirrored: bool,
    looping: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-anchor semantic flags & clipId for clean mode filtering & phase-locked projection."""
    is_forward = abs(float(move_angle_deg)) <= 15.0
    base_flag = 0
    if is_forward:
        base_flag |= MCLB_ANC_FLAG_FORWARD
    if curve_mode:
        base_flag |= MCLB_ANC_FLAG_CURVE
    if mirrored:
        base_flag |= MCLB_ANC_FLAG_MIRRORED
    if style_id == 0 or is_forward:
        base_flag |= MCLB_ANC_FLAG_TRUE_STRAFE
    if looping:
        base_flag |= MCLB_ANC_FLAG_LOOPING

    # Identify near-double-support / low-swing launch anchors (both feet near lowest clearance in clip)
    foot_max_y = np.maximum(feats_raw_slice[:, 13], feats_raw_slice[:, 16])
    min_foot_max_y = float(np.min(foot_max_y))
    low_thresh = min_foot_max_y + 0.035

    flags = np.full(idxs_local.size, base_flag, dtype=np.uint8)
    for k, li in enumerate(idxs_local):
        if float(foot_max_y[li]) <= low_thresh:
            flags[k] |= MCLB_ANC_FLAG_LOW_SWING
    cids = np.full(idxs_local.size, clip_index & 0xFF, dtype=np.uint8)
    return flags, cids


def enrich_existing_manifold_bank(db_path: Path, out_dir: Path) -> None:
    """Attach exact clipId & semantic flags onto existing trained manifold.mclmb.bin without altering latents."""
    bank_path = out_dir / "manifold.mclmb.bin"
    raw = bank_path.read_bytes()
    magic, ver, n_anc, s_dim, meta_off, states_off, _total, _hdr_flags = struct.unpack_from("<4sIIIIIII", raw, 0)
    assert magic == MCLB_MAGIC and ver == MCLB_VERSION and s_dim == STATE_DIM
    old_meta = np.frombuffer(raw, dtype=np.uint8, count=n_anc * 4, offset=meta_off).reshape(n_anc, 4).copy()
    anc_states = np.frombuffer(raw, dtype="<f4", count=n_anc * s_dim, offset=states_off).reshape(n_anc, s_dim).copy()

    db = load_mcdb_v1(db_path)
    clips_dir = db_path.parent
    feats_norm = db["featsNorm"]
    feats_raw = db["featsRaw"]

    sids_list: list[np.ndarray] = []
    gids_list: list[np.ndarray] = []
    flags_list: list[np.ndarray] = []
    cids_list: list[np.ndarray] = []
    expected_f_indices: list[int] = []

    for cl in db["clips"]:
        gait_tag = cl["gaitTag"]
        if gait_tag not in (0, 1, 2, 3):
            continue
        if not (clips_dir / f"{cl['stem']}.mcanim.bin").is_file():
            continue
        fc = cl["frameCount"]
        use_cnt = (fc - 1) if (cl["looping"] and fc > 2) else fc
        if use_cnt < 4:
            continue
        f0 = cl["frameStart"]
        idxs_local = np.arange(0, use_cnt, 6, dtype=np.int64)
        if idxs_local.size == 0:
            continue
        c_flags, c_ids = compute_clip_anchor_flags_and_ids(
            feats_raw[f0 : f0 + use_cnt],
            idxs_local,
            cl["styleId"],
            cl["index"],
            cl["moveAngleDeg"],
            cl["curveMode"],
            cl["mirrored"],
            cl["looping"],
        )
        sids_list.append(np.full(idxs_local.size, min(cl["styleId"], STYLE_DIM - 1), dtype=np.uint8))
        gids_list.append(np.full(idxs_local.size, gait_tag, dtype=np.uint8))
        flags_list.append(c_flags)
        cids_list.append(c_ids)
        expected_f_indices.extend((f0 + idxs_local).tolist())

    assert len(expected_f_indices) == n_anc, f"Anchor count mismatch: expected {len(expected_f_indices)} vs {n_anc}"
    max_diff = float(np.max(np.abs(anc_states[:, :FEATURE_DIM] - feats_norm[expected_f_indices])))
    assert max_diff < 1e-4, f"Feature mismatch during manifold enrichment: max_diff={max_diff}"

    sids_arr = np.concatenate(sids_list, axis=0)
    gids_arr = np.concatenate(gids_list, axis=0)
    flags_arr = np.concatenate(flags_list, axis=0)
    cids_arr = np.concatenate(cids_list, axis=0)
    assert np.array_equal(old_meta[:, 0], sids_arr) and np.array_equal(old_meta[:, 1], gids_arr)

    b_bank = export_mclmb_v1(bank_path, anc_states, sids_arr, gids_arr, flags_arr, cids_arr)
    fwd_walk = int(np.sum((gids_arr == 1) & ((flags_arr & MCLB_ANC_FLAG_FORWARD) != 0) & ((flags_arr & MCLB_ANC_FLAG_CURVE) == 0)))
    low_walk = int(np.sum((gids_arr == 1) & ((flags_arr & MCLB_ANC_FLAG_FORWARD) != 0) & ((flags_arr & MCLB_ANC_FLAG_LOW_SWING) != 0)))
    print(
        f"[MCLB ENRICHED] {bank_path} ({b_bank/1024:.1f} KiB, anchors={n_anc}, maxFeatDiff={max_diff:.7f})\n"
        f"  Walk forward non-curve anchors={fwd_walk} (low-swing launch={low_walk}) | unique clips={len(np.unique(cids_arr))}"
    )


# ---------------------------------------------------------------------------
# Dataset Assembly from M6.2 AnnieMotionDB
# ---------------------------------------------------------------------------

def assemble_training_dataset(db_path: Path, mcchar_path: Path) -> dict[str, Any]:
    db = load_mcdb_v1(db_path)
    clips_dir = db_path.parent
    meta = db["meta"]
    feats_raw = db["featsRaw"]

    mcan_cache: dict[str, dict[str, Any]] = {}
    all_feats: list[np.ndarray] = []
    all_poses: list[np.ndarray] = []
    all_styles: list[np.ndarray] = []
    all_gaits: list[np.ndarray] = []
    clip_ranges: list[tuple[int, int, bool, int, int, int, float, bool, bool]] = []  # (start, count, looping, styleId, gaitId, clipIdx, moveAng, curve, mir)

    kept_clips = 0
    cursor = 0
    for cl in db["clips"]:
        gait_tag = cl["gaitTag"]
        # Train continuous LMM manifold on Idle(0), Walk(1), Run(2), Sprint(3) across all 5 styles & 8 directions!
        if gait_tag not in (0, 1, 2, 3):
            continue
        stem = cl["stem"]
        if stem not in mcan_cache:
            cpath = clips_dir / f"{stem}.mcanim.bin"
            if not cpath.is_file():
                continue
            mcan_cache[stem] = load_mcan_clip(cpath)
        mcan = mcan_cache[stem]

        f0 = cl["frameStart"]
        fc = cl["frameCount"]
        # Strip duplicate loop wrap final frame so frame (fc-1) smoothly wraps to frame 0!
        use_cnt = (fc - 1) if (cl["looping"] and fc > 2) else fc
        if use_cnt < 4:
            continue

        c_meta = meta[f0 : f0 + use_cnt]
        c_feats = feats_raw[f0 : f0 + use_cnt]
        times = c_meta["clipTimeSec"].astype(np.float32)

        rot6d, pos_delta = sample_clip_core_poses(mcan, times, cl["looping"])
        pose_vec = np.zeros((use_cnt, POSE_DIM), dtype=np.float32)
        pose_vec[:, 0:144] = rot6d.reshape(use_cnt, 144)
        pose_vec[:, 144:153] = pos_delta.reshape(use_cnt, 9)
        pose_vec[:, 153] = c_meta["rootVelLocalX"]
        pose_vec[:, 154] = c_meta["rootVelLocalZ"]
        pose_vec[:, 155] = c_meta["rootYawRateRad"]
        pose_vec[:, 156] = c_meta["footContactL"]
        pose_vec[:, 157] = c_meta["footContactR"]

        style_oh = np.zeros((use_cnt, STYLE_DIM), dtype=np.float32)
        style_oh[:, min(cl["styleId"], STYLE_DIM - 1)] = 1.0
        gait_oh = np.zeros((use_cnt, GAIT_DIM), dtype=np.float32)
        gait_oh[:, gait_tag] = 1.0

        all_feats.append(c_feats)
        all_poses.append(pose_vec)
        all_styles.append(style_oh)
        all_gaits.append(gait_oh)
        clip_ranges.append((
            cursor, use_cnt, cl["looping"], cl["styleId"], gait_tag,
            cl["index"], float(cl["moveAngleDeg"]), bool(cl["curveMode"]), bool(cl["mirrored"]),
        ))
        cursor += use_cnt
        kept_clips += 1

    feats = np.concatenate(all_feats, axis=0)
    poses = np.concatenate(all_poses, axis=0)
    styles = np.concatenate(all_styles, axis=0)
    gaits = np.concatenate(all_gaits, axis=0)

    # Precompute next-frame index map for every frame (wrapping seamlessly on loops!)
    n_total = feats.shape[0]
    next_idx = np.arange(n_total, dtype=np.int64)
    for start, cnt, looping, *_ in clip_ranges:
        for k in range(cnt):
            if k + 1 < cnt:
                next_idx[start + k] = start + k + 1
            elif looping:
                next_idx[start + k] = start
            else:
                next_idx[start + k] = start + k

    p_core, parent_bridge, rest_local = build_core_fk_tables(mcchar_path)

    print(
        f"[Dataset] Loaded {kept_clips} locomotion/idle clip segments, {n_total} frames @ {db['sampleHz']:.0f}Hz "
        f"| Styles={STYLE_DIM} Gaits={GAIT_DIM} PoseDim={POSE_DIM}"
    )
    return {
        "featsRaw": feats,
        "posesRaw": poses,
        "styles": styles,
        "gaits": gaits,
        "nextIdx": next_idx,
        "clipRanges": clip_ranges,
        "dbMean": db["mean"],
        "dbStd": db["std"],
        "pCore": p_core,
        "parentBridge": parent_bridge,
        "restLocal": rest_local,
        "sampleHz": db["sampleHz"],
    }


# ---------------------------------------------------------------------------
# Training Stages (RTX 5070 Ti CUDA)
# ---------------------------------------------------------------------------

def train_lmm_suite(
    ds: dict[str, Any],
    out_dir: Path,
    epochs_decomp: int,
    epochs_step: int,
    epochs_proj: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TrainLMM] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    feats_np = ds["featsRaw"]
    poses_np = ds["posesRaw"]
    styles_np = ds["styles"]
    gaits_np = ds["gaits"]
    next_idx_np = ds["nextIdx"]
    n_total = feats_np.shape[0]

    # Standardization stats (use exact DB feature mean/std so query features match Classic MM 1:1!)
    feat_mean = ds["dbMean"].astype(np.float32)
    feat_std = np.maximum(ds["dbStd"].astype(np.float32), 1e-3)
    pose_mean = poses_np.mean(axis=0).astype(np.float32)
    pose_std = np.maximum(poses_np.std(axis=0).astype(np.float32), 0.02)

    feats_n_t = torch.from_numpy((feats_np - feat_mean) / feat_std).to(device)
    poses_raw_t = torch.from_numpy(poses_np).to(device)
    poses_n_t = torch.from_numpy((poses_np - pose_mean) / pose_std).to(device)
    styles_t = torch.from_numpy(styles_np).to(device)
    gaits_t = torch.from_numpy(gaits_np).to(device)
    next_idx_t = torch.from_numpy(next_idx_np).to(device)
    pose_mean_t = torch.from_numpy(pose_mean).to(device)
    pose_std_t = torch.from_numpy(pose_std).to(device)

    fk = DifferentiableCoreFK(ds["pCore"], ds["parentBridge"], ds["restLocal"]).to(device)
    with torch.no_grad():
        gt_fk_pos_t = fk(poses_raw_t[:, 0:144].view(-1, 24, 6), poses_raw_t[:, 144:153].view(-1, 3, 3))

    # Per-bone FK position weights (higher weight on feet, toes, knees, pelvis, hands & head!)
    fk_weights = torch.ones((1, 24, 1), device=device)
    for bi in (1, 2, 7, 11, 15, 17, 18, 19, 21, 22, 23):
        fk_weights[0, bi, 0] = 2.5

    # -----------------------------------------------------------------------
    # Stage 1: Joint Encoder + Decompressor (68 -> 512 -> 512 -> 158)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    enc_in_dim = POSE_DIM + FEATURE_DIM + STYLE_DIM + GAIT_DIM
    encoder = LmmMlp(enc_in_dim, [384, 256], LATENT_DIM).to(device)
    decompressor = LmmMlp(FEATURE_DIM + LATENT_DIM + STYLE_DIM + GAIT_DIM, [512, 512], POSE_DIM).to(device)

    opt_d = torch.optim.AdamW(
        list(encoder.parameters()) + list(decompressor.parameters()),
        lr=1.5e-3,
        weight_decay=1e-5,
    )
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=epochs_decomp, eta_min=1e-4)

    for ep in range(epochs_decomp):
        perm = torch.randperm(n_total, device=device)
        loss_acc = 0.0
        steps = 0
        for s in range(0, n_total, batch_size):
            idx = perm[s : s + batch_size]
            idx_n = next_idx_t[idx]

            e_in = torch.cat([poses_n_t[idx], feats_n_t[idx], styles_t[idx], gaits_t[idx]], dim=-1)
            e_in_n = torch.cat([poses_n_t[idx_n], feats_n_t[idx_n], styles_t[idx_n], gaits_t[idx_n]], dim=-1)
            z = encoder(e_in)
            z_n = encoder(e_in_n)

            # Mild latent jitter during training makes continuous style morphing & rollout rock-solid!
            z_noisy = z + 0.015 * torch.randn_like(z)
            d_in = torch.cat([feats_n_t[idx], z_noisy, styles_t[idx], gaits_t[idx]], dim=-1)
            pred_n = decompressor(d_in)
            pred_raw = pred_n * pose_std_t + pose_mean_t
            gt_raw = poses_raw_t[idx]

            loss_rot = F.l1_loss(pred_raw[:, 0:144], gt_raw[:, 0:144]) + 0.5 * F.mse_loss(pred_raw[:, 0:144], gt_raw[:, 0:144])
            loss_pos = 12.0 * F.l1_loss(pred_raw[:, 144:153], gt_raw[:, 144:153])
            loss_vel = 1.5 * F.mse_loss(pred_raw[:, 153:156], gt_raw[:, 153:156])
            loss_cnt = 1.0 * F.mse_loss(pred_raw[:, 156:158], gt_raw[:, 156:158])

            pred_fk = fk(pred_raw[:, 0:144].view(-1, 24, 6), pred_raw[:, 144:153].view(-1, 3, 3))
            loss_fk = 18.0 * torch.mean(torch.abs(pred_fk - gt_fk_pos_t[idx]) * fk_weights)

            loss_z_reg = 0.008 * torch.mean(z * z)
            loss_z_smooth = 0.06 * F.mse_loss(z_n, z)

            loss = loss_rot + loss_pos + loss_vel + loss_cnt + loss_fk + loss_z_reg + loss_z_smooth
            opt_d.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decompressor.parameters()), 2.0)
            opt_d.step()
            loss_acc += float(loss.item())
            steps += 1
        sched_d.step()
        if (ep + 1) % max(1, epochs_decomp // 5) == 0 or ep == 0:
            print(f"  [Decompressor] ep {ep+1:3d}/{epochs_decomp} | loss={loss_acc/max(steps,1):.5f}")

    # Extract frozen normalized latents z_all for all frames + measure exact Decompressor reconstruction accuracy
    encoder.eval()
    decompressor.eval()
    with torch.no_grad():
        z_chunks = []
        pred_chunks = []
        for s in range(0, n_total, 2048):
            e_in = torch.cat([poses_n_t[s:s+2048], feats_n_t[s:s+2048], styles_t[s:s+2048], gaits_t[s:s+2048]], dim=-1)
            z_c = encoder(e_in)
            z_chunks.append(z_c)
            d_in = torch.cat([feats_n_t[s:s+2048], z_c, styles_t[s:s+2048], gaits_t[s:s+2048]], dim=-1)
            pred_chunks.append(decompressor(d_in) * pose_std_t + pose_mean_t)
        z_all_t = torch.cat(z_chunks, dim=0)
        pred_all_t = torch.cat(pred_chunks, dim=0)

        # Measure angular geodesic error (deg) across all 24 core bones & FK ankle error (mm)
        R_gt = rot6d_to_mat3_torch(poses_raw_t[:, 0:144].view(-1, 24, 6))
        R_pr = rot6d_to_mat3_torch(pred_all_t[:, 0:144].view(-1, 24, 6))
        R_rel = torch.matmul(R_gt.transpose(-1, -2), R_pr)
        tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
        ang_deg = torch.rad2deg(torch.acos(torch.clamp((tr - 1.0) * 0.5, -1.0, 1.0)))
        mean_rot_err_deg = float(ang_deg.mean().item())
        p95_rot_err_deg = float(torch.quantile(ang_deg.reshape(-1), 0.95).item())

        fk_pr = fk(pred_all_t[:, 0:144].view(-1, 24, 6), pred_all_t[:, 144:153].view(-1, 3, 3))
        fk_err_mm = torch.linalg.norm(fk_pr - gt_fk_pos_t, dim=-1) * 1000.0
        mean_fk_mm = float(fk_err_mm.mean().item())
        mean_foot_mm = float(fk_err_mm[:, [18, 22]].mean().item())
        mean_com_mm = float((torch.linalg.norm(pred_all_t[:, 147:150] - poses_raw_t[:, 147:150], dim=-1) * 1000.0).mean().item())

    t_decomp = time.perf_counter() - t0
    print(
        f"[Decompressor DONE in {t_decomp:.1f}s] MeanRotErr={mean_rot_err_deg:.2f} deg (P95={p95_rot_err_deg:.2f} deg) "
        f"| MeanFK={mean_fk_mm:.2f} mm | Feet={mean_foot_mm:.2f} mm | COM={mean_com_mm:.2f} mm"
    )

    # Latent standardization stats for Stepper / Projector
    z_all_np = z_all_t.detach().cpu().numpy().astype(np.float32)
    z_mean = z_all_np.mean(axis=0).astype(np.float32)
    z_std = np.maximum(z_all_np.std(axis=0).astype(np.float32), 0.05)

    # Note: Decompressor expects z in raw encoder units! Keep Decompressor input norm matching raw (feat, z_raw, style, gait)!
    # For Stepper & Projector we work cleanly in normalized feature_n + raw latent z space:
    # state = [feats_n (27), z (32)] = 59-D!
    state_t = torch.cat([feats_n_t, z_all_t], dim=-1).detach()  # (N, 59)
    delta_state_t = (state_t[next_idx_t] - state_t).detach()    # (N, 59)
    delta_mean = delta_state_t.mean(dim=0).cpu().numpy().astype(np.float32)
    delta_std = np.maximum(delta_state_t.std(dim=0).cpu().numpy().astype(np.float32), 0.01)
    delta_mean_t = torch.from_numpy(delta_mean).to(device)
    delta_std_t = torch.from_numpy(delta_std).to(device)

    # -----------------------------------------------------------------------
    # Stage 2: Autoregressive Stepper (68 -> 384 -> 384 -> 59, K=8 rollout!)
    # -----------------------------------------------------------------------
    t1 = time.perf_counter()
    stepper = LmmMlp(FEATURE_DIM + LATENT_DIM + STYLE_DIM + GAIT_DIM, [384, 384], FEATURE_DIM + LATENT_DIM).to(device)
    opt_s = torch.optim.AdamW(stepper.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=epochs_step, eta_min=1e-4)

    # Build K-step index table (N, K+1) following next_idx_t seamlessly!
    rollout_k = 8
    idx_chain = [torch.arange(n_total, device=device)]
    for _ in range(rollout_k):
        idx_chain.append(next_idx_t[idx_chain[-1]])
    idx_chain_t = torch.stack(idx_chain, dim=1)  # (N, K+1)

    for ep in range(epochs_step):
        perm = torch.randperm(n_total, device=device)
        loss_acc = 0.0
        steps = 0
        # Ramp rollout horizon 2 -> 8 over first 30% epochs for rock-solid convergence
        cur_k = min(rollout_k, 2 + int((rollout_k - 2) * min(1.0, (ep + 1) / max(1, epochs_step * 0.35))))
        for s in range(0, n_total, batch_size):
            b_idx = perm[s : s + batch_size]
            seq_idx = idx_chain_t[b_idx]  # (B, K+1)
            cur_state = state_t[seq_idx[:, 0]] + 0.025 * torch.randn_like(state_t[seq_idx[:, 0]])
            st_vec = styles_t[seq_idx[:, 0]]
            gt_vec = gaits_t[seq_idx[:, 0]]

            roll_loss = torch.zeros((), device=device)
            for k in range(cur_k):
                s_in = torch.cat([cur_state, st_vec, gt_vec], dim=-1)
                d_pred_n = stepper(s_in)
                d_pred = d_pred_n * delta_std_t + delta_mean_t
                cur_state = cur_state + d_pred
                gt_next = state_t[seq_idx[:, k + 1]]
                roll_loss = roll_loss + F.l1_loss(cur_state, gt_next) + 0.5 * F.mse_loss(cur_state, gt_next)
            loss = roll_loss / float(cur_k)
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(stepper.parameters(), 2.0)
            opt_s.step()
            loss_acc += float(loss.item())
            steps += 1
        sched_s.step()
        if (ep + 1) % max(1, epochs_step // 5) == 0 or ep == 0:
            print(f"  [Stepper]      ep {ep+1:3d}/{epochs_step} (K={cur_k}) | loss={loss_acc/max(steps,1):.5f}")

    # Measure 30-step (0.5s) & 60-step (1.0s) autoregressive rollout drift
    stepper.eval()
    with torch.no_grad():
        sample_starts = torch.arange(0, n_total, max(1, n_total // 256), device=device)
        cur_s = state_t[sample_starts]
        gt_i = sample_starts.clone()
        drift30, drift60 = 0.0, 0.0
        for step_i in range(1, 61):
            gt_i = next_idx_t[gt_i]
            d_p = stepper(torch.cat([cur_s, styles_t[sample_starts], gaits_t[sample_starts]], dim=-1)) * delta_std_t + delta_mean_t
            cur_s = cur_s + d_p
            if step_i == 30:
                drift30 = float(torch.mean(torch.abs(cur_s - state_t[gt_i])).item())
            if step_i == 60:
                drift60 = float(torch.mean(torch.abs(cur_s - state_t[gt_i])).item())
    t_step = time.perf_counter() - t1
    print(f"[Stepper DONE in {t_step:.1f}s] 30-step(0.5s) MAE={drift30:.4f} | 60-step(1.0s) MAE={drift60:.4f}")

    # -----------------------------------------------------------------------
    # Stage 3: Manifold Projector (36 -> 384 -> 384 -> 59) with GPU Exact NN!
    # -----------------------------------------------------------------------
    t2 = time.perf_counter()
    projector = LmmMlp(FEATURE_DIM + STYLE_DIM + GAIT_DIM, [384, 384], FEATURE_DIM + LATENT_DIM).to(device)
    opt_p = torch.optim.AdamW(projector.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=epochs_proj, eta_min=1e-4)

    # Pre-group frame indices by (style, gait) bucket for fast GPU exact nearest-neighbor lookup!
    buckets: dict[tuple[int, int], torch.Tensor] = {}
    style_ids = styles_t.argmax(dim=-1)
    gait_ids = gaits_t.argmax(dim=-1)
    for si in range(STYLE_DIM):
        for gi in range(GAIT_DIM):
            mask = (style_ids == si) & (gait_ids == gi)
            idxs = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if idxs.numel() > 0:
                buckets[(si, gi)] = idxs

    state_mean = state_t.mean(dim=0).cpu().numpy().astype(np.float32)
    state_std = np.maximum(state_t.std(dim=0).cpu().numpy().astype(np.float32), 0.05)
    state_mean_t = torch.from_numpy(state_mean).to(device)
    state_std_t = torch.from_numpy(state_std).to(device)

    for ep in range(epochs_proj):
        perm = torch.randperm(n_total, device=device)
        loss_acc = 0.0
        steps = 0
        for s in range(0, n_total, batch_size):
            b_idx = perm[s : s + batch_size]
            q_clean = feats_n_t[b_idx]
            st_b = styles_t[b_idx]
            gt_b = gaits_t[b_idx]

            # 50% clean exact identity queries, 50% noisy off-manifold queries mapped to exact GPU NN in same (style,gait)!
            half = b_idx.shape[0] // 2
            q_noisy = q_clean[half:] + 0.35 * torch.randn_like(q_clean[half:])
            nn_targets = state_t[b_idx].clone()
            if q_noisy.shape[0] > 0:
                s_sub = style_ids[b_idx[half:]]
                g_sub = gait_ids[b_idx[half:]]
                for (si, gi), pool in buckets.items():
                    m = (s_sub == si) & (g_sub == gi)
                    if not m.any():
                        continue
                    q_m = q_noisy[m]  # (M, 27)
                    pool_f = feats_n_t[pool]  # (P, 27)
                    # Exact L2 distance on RTX 5070 Ti GPU
                    dists = torch.cdist(q_m, pool_f, p=2.0)
                    best_local = dists.argmin(dim=-1)
                    nn_targets[half:][m] = state_t[pool[best_local]]

            q_in = torch.cat([q_clean[:half], q_noisy], dim=0)
            p_in = torch.cat([q_in, st_b, gt_b], dim=-1)
            pred_state = projector(p_in) * state_std_t + state_mean_t
            loss = F.l1_loss(pred_state, nn_targets) + 0.5 * F.mse_loss(pred_state, nn_targets)
            opt_p.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(projector.parameters(), 2.0)
            opt_p.step()
            loss_acc += float(loss.item())
            steps += 1
        sched_p.step()
        if (ep + 1) % max(1, epochs_proj // 5) == 0 or ep == 0:
            print(f"  [Projector]    ep {ep+1:3d}/{epochs_proj} | loss={loss_acc/max(steps,1):.5f}")

    projector.eval()
    with torch.no_grad():
        p_all = projector(torch.cat([feats_n_t, styles_t, gaits_t], dim=-1)) * state_std_t + state_mean_t
        proj_feat_mae = float(torch.mean(torch.abs(p_all[:, :FEATURE_DIM] - feats_n_t)).item())
        proj_lat_mae = float(torch.mean(torch.abs(p_all[:, FEATURE_DIM:] - z_all_t)).item())
        # Full round-trip Query -> Projector -> Decompressor -> FK error!
        rt_pose = decompressor(torch.cat([p_all, styles_t, gaits_t], dim=-1)) * pose_std_t + pose_mean_t
        R_rt = rot6d_to_mat3_torch(rt_pose[:, 0:144].view(-1, 24, 6))
        R_rt_rel = torch.matmul(R_gt.transpose(-1, -2), R_rt)
        tr_rt = R_rt_rel[..., 0, 0] + R_rt_rel[..., 1, 1] + R_rt_rel[..., 2, 2]
        rt_rot_deg = float(torch.rad2deg(torch.acos(torch.clamp((tr_rt - 1.0) * 0.5, -1.0, 1.0))).mean().item())
        fk_rt = fk(rt_pose[:, 0:144].view(-1, 24, 6), rt_pose[:, 144:153].view(-1, 3, 3))
        rt_foot_mm = float((torch.linalg.norm(fk_rt[:, [18, 22]] - gt_fk_pos_t[:, [18, 22]], dim=-1) * 1000.0).mean().item())
    t_proj = time.perf_counter() - t2
    print(
        f"[Projector DONE in {t_proj:.1f}s] FeatMAE={proj_feat_mae:.4f} | LatMAE={proj_lat_mae:.4f} "
        f"| RoundTrip RotErr={rt_rot_deg:.2f} deg | RoundTrip Feet={rt_foot_mm:.2f} mm"
    )

    # -----------------------------------------------------------------------
    # Export 32-byte AVX2-Aligned MCNN v1 Models + Manifest JSON
    # -----------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)

    # Input norms: networks already operate on normalized features + raw z + one-hot style/gait!
    # So we bake feat_mean/feat_std into the FIRST 27 input channels of Projector (taking raw 27-D query features!),
    # while Decompressor & Stepper take already-standardized [feat_n(27), z(32), style(5), gait(4)] with identity norm!
    id68_mean = np.zeros(FEATURE_DIM + LATENT_DIM + STYLE_DIM + GAIT_DIM, dtype=np.float32)
    id68_std = np.ones(FEATURE_DIM + LATENT_DIM + STYLE_DIM + GAIT_DIM, dtype=np.float32)

    proj_in_mean = np.zeros(FEATURE_DIM + STYLE_DIM + GAIT_DIM, dtype=np.float32)
    proj_in_std = np.ones(FEATURE_DIM + STYLE_DIM + GAIT_DIM, dtype=np.float32)
    proj_in_mean[:FEATURE_DIM] = feat_mean
    proj_in_std[:FEATURE_DIM] = feat_std

    b_decomp = export_mcnn_v1(
        out_dir / "decompressor.mcnnet.bin",
        decompressor, id68_mean, id68_std, pose_mean, pose_std,
    )
    b_step = export_mcnn_v1(
        out_dir / "stepper.mcnnet.bin",
        stepper, id68_mean, id68_std, delta_mean, delta_std,
    )
    b_proj = export_mcnn_v1(
        out_dir / "projector.mcnnet.bin",
        projector, proj_in_mean, proj_in_std, state_mean, state_std,
    )
    # Export 10Hz on-manifold latent anchor bank (stride=6) with clipId & mode flags for symmetry-safe, drift-free projection
    bank_states_list: list[np.ndarray] = []
    bank_sids: list[np.ndarray] = []
    bank_gids: list[np.ndarray] = []
    bank_flags: list[np.ndarray] = []
    bank_cids: list[np.ndarray] = []
    state_np_all = state_t.cpu().numpy().astype(np.float32)
    feats_raw_all = ds["feats"]
    for start, cnt, looping, sid, gid, clip_idx, move_ang, curve_mode, mirrored in ds["clipRanges"]:
        idxs_local = np.arange(0, cnt, 6, dtype=np.int64)
        if idxs_local.size == 0:
            continue
        idxs = start + idxs_local
        c_flags, c_ids = compute_clip_anchor_flags_and_ids(
            feats_raw_all[start : start + cnt],
            idxs_local,
            sid,
            clip_idx,
            move_ang,
            curve_mode,
            mirrored,
            looping,
        )
        bank_states_list.append(state_np_all[idxs])
        bank_sids.append(np.full(idxs_local.size, min(sid, STYLE_DIM - 1), dtype=np.uint8))
        bank_gids.append(np.full(idxs_local.size, gid, dtype=np.uint8))
        bank_flags.append(c_flags)
        bank_cids.append(c_ids)
    bank_states = np.concatenate(bank_states_list, axis=0)
    bank_sid_arr = np.concatenate(bank_sids, axis=0)
    bank_gid_arr = np.concatenate(bank_gids, axis=0)
    bank_flags_arr = np.concatenate(bank_flags, axis=0)
    bank_cids_arr = np.concatenate(bank_cids, axis=0)
    b_bank = export_mclmb_v1(
        out_dir / "manifold.mclmb.bin",
        bank_states, bank_sid_arr, bank_gid_arr, bank_flags_arr, bank_cids_arr,
    )
    total_bytes = b_decomp + b_step + b_proj + b_bank

    # Compute per-(style, gait) canonical seed state (mean idle/walk/run state for clean instant resets!)
    seed_states: dict[str, list[float]] = {}
    for si in range(STYLE_DIM):
        for gi in range(GAIT_DIM):
            pool = buckets.get((si, gi))
            if pool is not None and pool.numel() > 0:
                seed_states[f"{si}_{gi}"] = [round(float(v), 6) for v in state_t[pool[0]].cpu().numpy()]

    manifest = {
        "schema": "metallic.character.learned_mm",
        "version": 1,
        "sampleRateHz": float(ds["sampleHz"]),
        "featureDim": FEATURE_DIM,
        "latentDim": LATENT_DIM,
        "styleDim": STYLE_DIM,
        "gaitDim": GAIT_DIM,
        "poseDim": POSE_DIM,
        "coreBoneNames": CORE_BONE_NAMES,
        "styleNames": STYLE_NAMES,
        "gaitNames": GAIT_NAMES,
        "models": {
            "decompressor": "decompressor.mcnnet.bin",
            "stepper": "stepper.mcnnet.bin",
            "projector": "projector.mcnnet.bin",
            "manifoldBank": "manifold.mclmb.bin",
        },
        "modelBytes": {
            "decompressor": b_decomp,
            "stepper": b_step,
            "projector": b_proj,
            "manifoldBank": b_bank,
            "total": total_bytes,
        },
        "featureMean": [float(v) for v in feat_mean],
        "featureInvStd": [float(1.0 / v) for v in feat_std],
        "latentBound": float(np.percentile(np.abs(z_all_np), 99.5) * 1.15),
        "metrics": {
            "trainingFrames": int(n_total),
            "decompressorMeanRotErrDeg": round(mean_rot_err_deg, 3),
            "decompressorP95RotErrDeg": round(p95_rot_err_deg, 3),
            "decompressorMeanFkErrMm": round(mean_fk_mm, 3),
            "decompressorMeanFootErrMm": round(mean_foot_mm, 3),
            "decompressorMeanComErrMm": round(mean_com_mm, 3),
            "stepper30StepMae": round(drift30, 5),
            "stepper60StepMae": round(drift60, 5),
            "projectorFeatMae": round(proj_feat_mae, 5),
            "projectorLatentMae": round(proj_lat_mae, 5),
            "roundTripRotErrDeg": round(rt_rot_deg, 3),
            "roundTripFootErrMm": round(rt_foot_mm, 3),
            "trainSecondsTotal": round(t_decomp + t_step + t_proj, 2),
        },
        "seedStates": seed_states,
    }
    manifest_path = out_dir / "AnnieLearnedMM.mclmm.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n[EXPORT COMPLETE] -> {manifest_path}\n"
        f"  Total Neural Weights: {total_bytes / (1024*1024):.2f} MiB "
        f"(Decomp={b_decomp/1024:.0f} KiB, Step={b_step/1024:.0f} KiB, Proj={b_proj/1024:.0f} KiB)\n"
        f"  Metrics: RotErr={mean_rot_err_deg:.2f} deg (RT={rt_rot_deg:.2f} deg) | "
        f"Feet={mean_foot_mm:.2f} mm (RT={rt_foot_mm:.2f} mm) | Rollout60={drift60:.4f}"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="M6.3 Learned Motion Matching PyTorch CUDA Trainer")
    ap.add_argument("--db", type=Path, default=DEFAULT_MOTION_DB)
    ap.add_argument("--mcchar", type=Path, default=DEFAULT_MCCHAR_JSON)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--epochs-decomp", type=int, default=110)
    ap.add_argument("--epochs-step", type=int, default=90)
    ap.add_argument("--epochs-proj", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--enrich-manifold-meta", action="store_true",
                    help="Attach exact clipId & mode flags to existing manifold.mclmb.bin without retraining")
    args = ap.parse_args()

    if args.enrich_manifold_meta:
        enrich_existing_manifold_bank(args.db, args.out)
        return

    ds = assemble_training_dataset(args.db, args.mcchar)
    train_lmm_suite(
        ds,
        args.out,
        epochs_decomp=args.epochs_decomp,
        epochs_step=args.epochs_step,
        epochs_proj=args.epochs_proj,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
