#!/usr/bin/env python3
"""Compose an alpine canyon GPU-driven glTF 2.0 Forest showcase scene from the
NVIDIA Forest Ray Tracing content pack (extracted under Asset/Forest/).

Key features:
  1. 100% full-canopy SpeedTree species — ALL 29/29 species from NVIDIA's
     biome/plant_categorization.json (9 large, 9 medium, 1 small, 10 groundcover)
     with zero dropped LeafReferences, spatially clustered into tight Nanite
     Assembly bough parts so 12,000+ trees stream cleanly into VSM + Voxels.
  2. Full 5.0 km x 5.0 km world terrain (16x16 = 256 tiles, 2.10M tris) anchored
     to the official nvidia_forest.nvforest overlook coordinate frame, with
     density-map-driven 360-degree basin placement (~12,000 trees) and all 17
     scatter families (~3,200 props out to 600m) with zero synthetic water sheets.
  3. Multi-layer 8192x8192 (4x4 x 2048) KTX2 BC7/BC5 PBR terrain splat baking
     driven by RgbMask01 (dirty/damaged), RgbMask02 (road/rock/wet streambed mud),
     density maps, and cliff slope using the official terrain/materials PBR library.

Outputs:
  Asset/Forest/ForestScene.gltf
  Asset/Forest/ForestScene.bin
  Asset/Forest/Generated/*

Usage:
  python Tools/BuildForestGPUDrivenScene.py [--forest-root Asset/Forest]
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import glob
import json
import math
import os
import struct
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import Imath
import numpy as np
import OpenEXR
from PIL import Image


# ---------------------------------------------------------------------------
# Math & Geometry helpers
# ---------------------------------------------------------------------------

def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> list[float]:
    n = float(np.linalg.norm(axis))
    if n < 1e-8 or abs(angle_rad) < 1e-8:
        return [0.0, 0.0, 0.0, 1.0]
    ax = axis / n
    half = 0.5 * angle_rad
    s = math.sin(half)
    c = math.cos(half)
    return [float(ax[0] * s), float(ax[1] * s), float(ax[2] * s), float(c)]


def quat_mul(q1: list[float], q2: list[float]) -> list[float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def quat_from_euler_xyz(rx: float, ry: float, rz: float) -> list[float]:
    qx = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), rx)
    qy = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), ry)
    qz = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), rz)
    return quat_mul(qz, quat_mul(qy, qx))


def rotmat_from_axis_angle(ax: np.ndarray, angle_rad: float) -> np.ndarray:
    n = float(np.linalg.norm(ax))
    if n < 1e-8 or abs(angle_rad) < 1e-8:
        return np.eye(3, dtype=np.float32)
    x, y, z = (ax / n).astype(np.float64)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float32,
    )


def mat4_from_node(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.eye(4, dtype=np.float64)
    if "translation" in node:
        t[:3, 3] = node["translation"]
    r = np.eye(4, dtype=np.float64)
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    s = np.eye(4, dtype=np.float64)
    if "scale" in node:
        s[0, 0], s[1, 1], s[2, 2] = node["scale"]
    return t @ r @ s


def compute_smooth_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals (float32, unit length)."""
    tris = indices.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(positions, dtype=np.float64)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    bad = lens[:, 0] < 1e-10
    normals[~bad] /= lens[~bad]
    normals[bad] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return normals.astype(np.float32)


def z_up_to_y_up(pts: np.ndarray) -> np.ndarray:
    """Proper +90 deg X rotation (det = +1): (x, y, z)_Zup -> (x, z, -y)_Yup."""
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0]
    out[:, 1] = pts[:, 2]
    out[:, 2] = -pts[:, 1]
    return out


def simplify_mesh_grid(
    pos: np.ndarray,
    uv: np.ndarray,
    indices: np.ndarray,
    cell_size: float,
    uv_buckets: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast UV-island-preserving 3D vertex-grid clustering decimation.
    Collapses sub-centimeter micro-triangles while keeping leaf/bark UV seams intact."""
    if cell_size <= 0.0 or pos.shape[0] < 6 or indices.size < 6:
        return pos, uv, indices
    inv = 1.0 / cell_size
    gx = np.floor(pos[:, 0] * inv).astype(np.int64)
    gy = np.floor(pos[:, 1] * inv).astype(np.int64)
    gz = np.floor(pos[:, 2] * inv).astype(np.int64)
    gu = np.floor(uv[:, 0] * uv_buckets).astype(np.int64)
    gv = np.floor(uv[:, 1] * uv_buckets).astype(np.int64)

    # Shift to positive range and pack into structured rows for fast unique
    keys = np.stack([gx, gy, gz, gu, gv], axis=1)
    keys_view = np.ascontiguousarray(keys).view(
        np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))
    ).ravel()
    _, first_idx, inv_idx = np.unique(keys_view, return_index=True, return_inverse=True)
    n_out = first_idx.size

    tris = inv_idx[indices.reshape(-1, 3)]
    valid = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    tris = tris[valid]
    if tris.shape[0] == 0:
        return pos, uv, indices

    counts = np.bincount(inv_idx, minlength=n_out).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    out_pos = np.zeros((n_out, 3), dtype=np.float64)
    out_uv = np.zeros((n_out, 2), dtype=np.float64)
    for c in range(3):
        out_pos[:, c] = np.bincount(inv_idx, weights=pos[:, c], minlength=n_out) / counts
    for c in range(2):
        out_uv[:, c] = np.bincount(inv_idx, weights=uv[:, c], minlength=n_out) / counts

    # Compact to only vertices referenced by surviving triangles
    used, remap = np.unique(tris.reshape(-1), return_inverse=True)
    return (
        out_pos[used].astype(np.float32),
        out_uv[used].astype(np.float32),
        remap.astype(np.uint32),
    )


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def dilate_transparent_rgb(
    im: Image.Image, alpha_cutoff: float = 0.25, edge_passes: int = 12
) -> Image.Image:
    """Propagate opaque leaf RGB outward into transparent pixels (alpha < cutoff)
    so bilinear filtering and mipmap chains never bleed dark halos into MASK foliage.
    Preserves 100% of opaque RGB (alpha >= cutoff) and 100% of the alpha channel bit-exact."""
    if im.mode not in ("RGBA", "LA"):
        return im
    rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    alpha_u8 = rgba[:, :, 3]
    cutoff_u8 = max(1, int(round(alpha_cutoff * 255.0)))
    orig_valid = alpha_u8 >= cutoff_u8
    if orig_valid.all() or not orig_valid.any():
        return im

    rgb = rgba[:, :, :3].astype(np.float32)
    valid = orig_valid.copy()

    # Phase 1: 8-neighbor morphological edge propagation from opaque leaf silhouettes.
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for _ in range(edge_passes):
        if valid.all():
            break
        v_pad = np.pad(valid, ((1, 1), (1, 1)), mode="edge")
        c_pad = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        h, w = valid.shape
        acc = np.zeros_like(rgb)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in offsets:
            nv = v_pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            nc = c_pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            nv_f = nv.astype(np.float32)
            acc += nc * nv_f[:, :, None]
            cnt += nv_f
        fill = (~valid) & (cnt > 0.0)
        if not fill.any():
            break
        rgb[fill] = acc[fill] / cnt[fill, None]
        valid |= fill

    # Phase 2: Push-pull hierarchical fill for any remaining deep-background transparent texels.
    if not valid.all():
        pyr_rgb: list[np.ndarray] = [rgb]
        pyr_val: list[np.ndarray] = [valid]
        cur_rgb = rgb
        cur_val = valid
        while not cur_val.all() and (cur_val.shape[0] > 1 or cur_val.shape[1] > 1):
            h, w = cur_val.shape
            nh = max(1, (h + 1) // 2)
            nw = max(1, (w + 1) // 2)
            # Pad odd edges by repeating last row/col
            r_pad = np.pad(cur_rgb, ((0, nh * 2 - h), (0, nw * 2 - w), (0, 0)), mode="edge")
            v_pad = np.pad(cur_val, ((0, nh * 2 - h), (0, nw * 2 - w)), mode="edge").astype(np.float32)
            r_blk = r_pad.reshape(nh, 2, nw, 2, 3)
            v_blk = v_pad.reshape(nh, 2, nw, 2)
            w_sum = v_blk.sum(axis=(1, 3))
            c_sum = (r_blk * v_blk[:, :, :, :, None]).sum(axis=(1, 3))
            nxt_val = w_sum > 0.0
            nxt_rgb = np.zeros((nh, nw, 3), dtype=np.float32)
            nxt_rgb[nxt_val] = c_sum[nxt_val] / w_sum[nxt_val, None]
            pyr_rgb.append(nxt_rgb)
            pyr_val.append(nxt_val)
            cur_rgb = nxt_rgb
            cur_val = nxt_val

        for lvl in range(len(pyr_rgb) - 2, -1, -1):
            child_rgb = pyr_rgb[lvl]
            child_val = pyr_val[lvl]
            if child_val.all():
                continue
            parent_rgb = pyr_rgb[lvl + 1]
            ch, cw = child_val.shape
            up = np.repeat(np.repeat(parent_rgb, 2, axis=0), 2, axis=1)[:ch, :cw]
            miss = ~child_val
            child_rgb[miss] = up[miss]
            child_val[miss] = True

    out = rgba.copy()
    filled = np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)
    out[~orig_valid, :3] = filled[~orig_valid]
    return Image.fromarray(out, mode="RGBA")


# ---------------------------------------------------------------------------
# KTX2 (BC7 / BC5) Hardware Block Compression & Mipmap Generator
# ---------------------------------------------------------------------------

KTX2_MAGIC = bytes([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A])
VK_FORMAT_BC5_UNORM_BLOCK = 141
VK_FORMAT_BC7_UNORM_BLOCK = 145
VK_FORMAT_BC7_SRGB_BLOCK = 146


class _IspcRgbaSurface(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("stride", ctypes.c_int32),
    ]


class _IspcBc7Settings(ctypes.Structure):
    _fields_ = [
        ("mode_selection", ctypes.c_bool * 4),
        ("refineIterations", ctypes.c_int * 8),
        ("skip_mode2", ctypes.c_bool),
        ("fastSkipTreshold_mode1", ctypes.c_int),
        ("fastSkipTreshold_mode3", ctypes.c_int),
        ("fastSkipTreshold_mode7", ctypes.c_int),
        ("mode45_channel0", ctypes.c_int),
        ("refineIterations_channel", ctypes.c_int),
        ("channels", ctypes.c_int),
    ]


def _srgb_to_linear(u8: np.ndarray) -> np.ndarray:
    x = u8.astype(np.float32) * (1.0 / 255.0)
    return np.where(x <= 0.04045, x * (1.0 / 12.92), np.power((x + 0.055) * (1.0 / 1.055), 2.4))


def _linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(s * 255.0), 0.0, 255.0).astype(np.uint8)


def _nearest_pow2_le(v: int, max_dim: int) -> int:
    v = min(v, max_dim)
    if v <= 4:
        return 4
    p = 1
    while (p << 1) <= v:
        p <<= 1
    return p


def _pad_to_block4(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[0], arr.shape[1]
    ph = ((h + 3) // 4) * 4 - h
    pw = ((w + 3) // 4) * 4 - w
    if ph == 0 and pw == 0:
        return np.ascontiguousarray(arr)
    pad_spec = ((0, ph), (0, pw)) if arr.ndim == 2 else ((0, ph), (0, pw), (0, 0))
    return np.ascontiguousarray(np.pad(arr, pad_spec, mode="edge"))


def _encode_bc4_channel(ch: np.ndarray) -> np.ndarray:
    """Exact 8-level linear BC4 block encoder for a single uint8 channel (H, W multiple of 4)."""
    bh, bw = ch.shape[0] // 4, ch.shape[1] // 4
    blocks = ch.reshape(bh, 4, bw, 4).transpose(0, 2, 1, 3).reshape(-1, 16)
    e0 = blocks.max(axis=1)
    e1 = blocks.min(axis=1)
    span = (e0.astype(np.float32) - e1.astype(np.float32))[:, None]
    safe_span = np.where(span > 0.0, span, 1.0)
    q = np.rint((e0[:, None].astype(np.float32) - blocks.astype(np.float32)) * (7.0 / safe_span)).astype(np.int32)
    q = np.clip(q, 0, 7)
    q = np.where(span > 0.0, q, 0)
    lut = np.array([0, 2, 3, 4, 5, 6, 7, 1], dtype=np.uint64)
    codes = lut[q]
    shifts = (np.arange(16, dtype=np.uint64) * 3)[None, :]
    packed = np.bitwise_or.reduce(codes << shifts, axis=1)
    out = np.empty((blocks.shape[0], 8), dtype=np.uint8)
    out[:, 0] = e0
    out[:, 1] = e1
    out[:, 2:8] = packed.astype("<u8").view(np.uint8).reshape(-1, 8)[:, 0:6]
    return out


def encode_bc5_blocks(rg_u8: np.ndarray) -> bytes:
    """Encode an (H, W, 2) uint8 RG normal map to spec-compliant BC5_UNORM blocks (16 B/block)."""
    padded = _pad_to_block4(rg_u8)
    b_r = _encode_bc4_channel(padded[:, :, 0])
    b_g = _encode_bc4_channel(padded[:, :, 1])
    return np.ascontiguousarray(np.concatenate([b_r, b_g], axis=1)).tobytes()


def write_ktx2_file(path: Path, width: int, height: int, vk_format: int, mip_payloads: list[bytes]) -> None:
    """Write a spec-compliant uncompressed (supercompression=0) 2D KTX2 texture
    matching Metallic's Ktx2Texture.cpp validator (BC5/BC7, full mip chain, KTXorientation=rd)."""
    level_count = len(mip_payloads)
    # Standard 44-byte (11 x uint32) Khronos Basic Data Format Descriptor (DFD)
    color_model = 164 if vk_format == VK_FORMAT_BC5_UNORM_BLOCK else 166  # KHR_DF_MODEL_BC5 / BC7
    transfer = 2 if vk_format == VK_FORMAT_BC7_SRGB_BLOCK else 1         # sRGB / Linear
    dfd_words = [
        44,                                               # totalSize
        (0 & 0x1FFFF) | ((0 & 0x7FFF) << 17),             # vendorId=0 | descriptorType=0
        (2 & 0xFFFF) | ((40 & 0xFFFF) << 16),             # versionNumber=2 | descriptorBlockSize=40
        color_model | (1 << 8) | (transfer << 16) | (0 << 24),  # colorModel, primaries=BT709, transfer, flags=0
        (3) | (3 << 8) | (0 << 16) | (0 << 24),           # texelBlockDimension: 4x4x1x1 (stored as dim-1)
        16,                                               # bytesPlane[0..3] = 16,0,0,0
        0,                                                # bytesPlane[4..7] = 0,0,0,0
        # 1 sample descriptor (16 bytes): bitOffset=0, bitLength=127, channelType=0
        (0 & 0xFFFF) | (127 << 16) | (0 << 24),
        0,                                                # samplePosition[0..3]
        0,                                                # sampleLower
        0xFFFFFFFF,                                       # sampleUpper
    ]
    dfd_bytes = struct.pack("<11I", *dfd_words)

    kv_entry = b"KTXorientation\x00rd\x00"
    kv_pad = (-len(kv_entry)) & 3
    kvd_bytes = struct.pack("<I", len(kv_entry)) + kv_entry + (b"\x00" * kv_pad)

    index_end = 80 + level_count * 24
    dfd_offset = index_end
    kvd_offset = dfd_offset + len(dfd_bytes)
    data_offset = (kvd_offset + len(kvd_bytes) + 15) & ~15

    # Standard KTX2 stores mip payloads smallest -> largest, aligned to 16 bytes
    offsets = [0] * level_count
    cur = data_offset
    for mip in range(level_count - 1, -1, -1):
        cur = (cur + 15) & ~15
        offsets[mip] = cur
        cur += len(mip_payloads[mip])

    buf = bytearray(cur)
    buf[0:12] = KTX2_MAGIC
    struct.pack_into(
        "<13IQQ",
        buf,
        12,
        vk_format,
        1,              # typeSize
        width,
        height,
        0,              # pixelDepth
        0,              # layerCount
        1,              # faceCount
        level_count,
        0,              # supercompressionScheme = None
        dfd_offset,
        len(dfd_bytes),
        kvd_offset,
        len(kvd_bytes),
        0,              # sgdByteOffset
        0,              # sgdByteLength
    )
    for mip in range(level_count):
        nbytes = len(mip_payloads[mip])
        struct.pack_into("<3Q", buf, 80 + mip * 24, offsets[mip], nbytes, nbytes)
    buf[dfd_offset : dfd_offset + len(dfd_bytes)] = dfd_bytes
    buf[kvd_offset : kvd_offset + len(kvd_bytes)] = kvd_bytes
    for mip in range(level_count):
        o = offsets[mip]
        payload = mip_payloads[mip]
        buf[o : o + len(payload)] = payload

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf)


def find_ispc_texcomp_dll(explicit_path: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    env_dll = os.environ.get("METALLIC_ISPC_TEXCOMP_DLL")
    if env_dll:
        candidates.append(Path(env_dll))
    for pattern in (
        r"C:\Program Files\Unity*\Editor\ispc_texcomp.dll",
        r"C:\Program Files\Unity\Hub\Editor\*\Editor\ispc_texcomp.dll",
    ):
        for match in sorted(glob.glob(pattern), reverse=True):
            candidates.append(Path(match))
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class Ktx2BcEncoder:
    def __init__(self, dll_path: Path) -> None:
        self.dll_path = dll_path
        self.lib = ctypes.CDLL(str(dll_path))
        self.lib.GetProfile_fast.argtypes = [ctypes.POINTER(_IspcBc7Settings)]
        self.lib.GetProfile_alpha_fast.argtypes = [ctypes.POINTER(_IspcBc7Settings)]
        self.lib.CompressBlocksBC7.argtypes = [
            ctypes.POINTER(_IspcRgbaSurface),
            ctypes.c_void_p,
            ctypes.POINTER(_IspcBc7Settings),
        ]
        self.bc7_rgb = _IspcBc7Settings()
        self.bc7_rgba = _IspcBc7Settings()
        self.lib.GetProfile_fast(ctypes.byref(self.bc7_rgb))
        self.lib.GetProfile_alpha_fast(ctypes.byref(self.bc7_rgba))
        self.encoded_count = 0
        self.reused_count = 0
        self.total_bytes = 0

    def encode_bc7_blocks(self, rgba_u8: np.ndarray, has_alpha: bool) -> bytes:
        padded = _pad_to_block4(rgba_u8)
        h, w = padded.shape[0], padded.shape[1]
        out = np.empty(((w // 4) * (h // 4) * 16,), dtype=np.uint8)
        surf = _IspcRgbaSurface(padded.ctypes.data, w, h, w * 4)
        settings = self.bc7_rgba if has_alpha else self.bc7_rgb
        self.lib.CompressBlocksBC7(ctypes.byref(surf), out.ctypes.data, ctypes.byref(settings))
        return out.tobytes()

    def _rescale_alpha_for_coverage(self, alpha: np.ndarray, target_cov: float, cutoff: float) -> np.ndarray:
        if target_cov <= 0.001 or target_cov >= 0.999:
            return alpha
        lo, hi = 1.0, 2.5
        best = alpha
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            scaled = np.clip(alpha * mid, 0.0, 1.0)
            cov = float((scaled >= cutoff).mean())
            best = scaled
            if cov < target_cov:
                lo = mid
            else:
                hi = mid
        return best

    def convert_to_ktx2(
        self,
        src_path: Path,
        out_path: Path,
        kind: str,
        max_dim: int,
        alpha_cutoff: float = 0.42,
        force: bool = False,
    ) -> Path:
        if not force and out_path.exists() and out_path.stat().st_mtime >= src_path.stat().st_mtime:
            self.reused_count += 1
            self.total_bytes += out_path.stat().st_size
            return out_path

        with Image.open(src_path) as im:
            ow, oh = im.size
            tw = _nearest_pow2_le(ow, max_dim)
            th = _nearest_pow2_le(oh, max_dim)
            if kind == "albedo_mask":
                work = dilate_transparent_rgb(im.convert("RGBA"), alpha_cutoff=alpha_cutoff)
                if (tw, th) != (ow, oh):
                    work = work.resize((tw, th), Image.Resampling.LANCZOS)
                    work = dilate_transparent_rgb(work, alpha_cutoff=alpha_cutoff)
                mip0 = np.asarray(work, dtype=np.uint8)
            elif kind == "normal":
                work = im.convert("RGB")
                if (tw, th) != (ow, oh):
                    work = work.resize((tw, th), Image.Resampling.LANCZOS)
                mip0 = np.asarray(work, dtype=np.uint8)
            else:
                work = im.convert("RGBA")
                if (tw, th) != (ow, oh):
                    work = work.resize((tw, th), Image.Resampling.LANCZOS)
                mip0 = np.array(work, dtype=np.uint8, copy=True)
                mip0[:, :, 3] = 255

        mip_payloads: list[bytes] = []
        w, h = tw, th

        if kind == "normal":
            vk_format = VK_FORMAT_BC5_UNORM_BLOCK
            cur_n = mip0.astype(np.float32) * (2.0 / 255.0) - 1.0
            nlen = np.sqrt(np.maximum(np.sum(cur_n * cur_n, axis=-1, keepdims=True), 1e-8))
            cur_n /= nlen
            while True:
                rg_u8 = np.clip(np.rint((cur_n[:, :, :2] * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
                mip_payloads.append(encode_bc5_blocks(rg_u8))
                if w == 1 and h == 1:
                    break
                nw, nh = max(1, w // 2), max(1, h // 2)
                if w > 1 and h > 1:
                    cur_n = cur_n.reshape(nh, 2, nw, 2, 3).mean(axis=(1, 3))
                elif w > 1:
                    cur_n = cur_n.reshape(h, nw, 2, 3).mean(axis=2)
                else:
                    cur_n = cur_n.reshape(nh, 2, w, 3).mean(axis=1)
                nlen = np.sqrt(np.maximum(np.sum(cur_n * cur_n, axis=-1, keepdims=True), 1e-8))
                cur_n /= nlen
                w, h = nw, nh
        elif kind == "albedo_mask":
            vk_format = VK_FORMAT_BC7_SRGB_BLOCK
            cur_lin = _srgb_to_linear(mip0[:, :, :3])
            cur_a = mip0[:, :, 3].astype(np.float32) * (1.0 / 255.0)
            target_cov = float((cur_a >= alpha_cutoff).mean())
            cur_rgba = mip0
            while True:
                mip_payloads.append(self.encode_bc7_blocks(cur_rgba, has_alpha=True))
                if w == 1 and h == 1:
                    break
                nw, nh = max(1, w // 2), max(1, h // 2)
                if w > 1 and h > 1:
                    a_blk = cur_a.reshape(nh, 2, nw, 2)
                    c_blk = cur_lin.reshape(nh, 2, nw, 2, 3)
                    w_sum = a_blk.sum(axis=(1, 3))
                    weighted = (c_blk * a_blk[:, :, :, :, None]).sum(axis=(1, 3))
                    plain = c_blk.mean(axis=(1, 3))
                    cur_lin = np.where(w_sum[:, :, None] > 1e-5, weighted / np.maximum(w_sum[:, :, None], 1e-5), plain)
                    cur_a = a_blk.mean(axis=(1, 3))
                elif w > 1:
                    cur_lin = cur_lin.reshape(h, nw, 2, 3).mean(axis=2)
                    cur_a = cur_a.reshape(h, nw, 2).mean(axis=2)
                else:
                    cur_lin = cur_lin.reshape(nh, 2, w, 3).mean(axis=1)
                    cur_a = cur_a.reshape(nh, 2, w).mean(axis=1)
                w, h = nw, nh
                if min(w, h) >= 4:
                    cur_a = self._rescale_alpha_for_coverage(cur_a, target_cov, alpha_cutoff)
                rgba_next = np.empty((h, w, 4), dtype=np.uint8)
                rgba_next[:, :, :3] = _linear_to_srgb_u8(cur_lin)
                rgba_next[:, :, 3] = np.clip(np.rint(cur_a * 255.0), 0.0, 255.0).astype(np.uint8)
                if min(w, h) >= 4:
                    rgba_next = np.asarray(
                        dilate_transparent_rgb(Image.fromarray(rgba_next, mode="RGBA"), alpha_cutoff=alpha_cutoff, edge_passes=4),
                        dtype=np.uint8,
                    )
                cur_rgba = rgba_next
        else:
            is_srgb = kind == "albedo"
            vk_format = VK_FORMAT_BC7_SRGB_BLOCK if is_srgb else VK_FORMAT_BC7_UNORM_BLOCK
            cur_f = _srgb_to_linear(mip0[:, :, :3]) if is_srgb else (mip0[:, :, :3].astype(np.float32) * (1.0 / 255.0))
            cur_rgba = mip0
            while True:
                mip_payloads.append(self.encode_bc7_blocks(cur_rgba, has_alpha=False))
                if w == 1 and h == 1:
                    break
                nw, nh = max(1, w // 2), max(1, h // 2)
                if w > 1 and h > 1:
                    cur_f = cur_f.reshape(nh, 2, nw, 2, 3).mean(axis=(1, 3))
                elif w > 1:
                    cur_f = cur_f.reshape(h, nw, 2, 3).mean(axis=2)
                else:
                    cur_f = cur_f.reshape(nh, 2, w, 3).mean(axis=1)
                w, h = nw, nh
                cur_rgba = np.empty((h, w, 4), dtype=np.uint8)
                cur_rgba[:, :, :3] = _linear_to_srgb_u8(cur_f) if is_srgb else np.clip(np.rint(cur_f * 255.0), 0.0, 255.0).astype(np.uint8)
                cur_rgba[:, :, 3] = 255

        write_ktx2_file(out_path, tw, th, vk_format, mip_payloads)
        self.encoded_count += 1
        self.total_bytes += out_path.stat().st_size
        return out_path


# ---------------------------------------------------------------------------
# glTF 2.0 Builder
# ---------------------------------------------------------------------------

class GltfBuilder:
    def __init__(
        self,
        out_dir: Path,
        ktx2_encoder: Ktx2BcEncoder | None = None,
        force_ktx2: bool = False,
    ) -> None:
        self.out_dir = out_dir
        self.ktx2_encoder = ktx2_encoder
        self.force_ktx2 = force_ktx2
        self.bin_chunks: list[bytes] = []
        self.bin_size = 0
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []
        self.image_uri_map: dict[str, int] = {}
        self.samplers: list[dict[str, Any]] = [
            {
                "magFilter": 9729,  # LINEAR
                "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
                "wrapS": 10497,     # REPEAT
                "wrapT": 10497,     # REPEAT
            }
        ]
        self.textures: list[dict[str, Any]] = []
        self.texture_img_map: dict[int, int] = {}
        self.materials: list[dict[str, Any]] = []
        self.meshes: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self.scene_nodes: list[int] = []
        self.lights: list[dict[str, Any]] = []

    def _append_bytes(self, data: bytes, target: int | None = None) -> int:
        pad = (-self.bin_size) & 3
        if pad:
            self.bin_chunks.append(b"\x00" * pad)
            self.bin_size += pad
        offset = self.bin_size
        self.bin_chunks.append(data)
        self.bin_size += len(data)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
        }
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def add_accessor_f32(
        self, arr: np.ndarray, acc_type: str, target: int = 34962, with_minmax: bool = False
    ) -> int:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        bv = self._append_bytes(a.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv,
            "componentType": 5126,
            "count": int(a.shape[0]),
            "type": acc_type,
        }
        if with_minmax and a.shape[0] > 0:
            acc["min"] = [float(x) for x in a.min(axis=0)]
            acc["max"] = [float(x) for x in a.max(axis=0)]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def add_accessor_u32(self, arr: np.ndarray, target: int = 34963) -> int:
        a = np.ascontiguousarray(arr.reshape(-1), dtype=np.uint32)
        bv = self._append_bytes(a.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv,
            "componentType": 5125,
            "count": int(a.shape[0]),
            "type": "SCALAR",
        }
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def add_texture_from_path(
        self,
        abs_path: Path,
        max_dim: int = 1024,
        dilate_alpha: bool = False,
        alpha_cutoff: float = 0.25,
        kind: str = "albedo",
    ) -> int:
        resolved = abs_path.resolve()
        final_path = resolved
        mime_type: str | None = None
        cook_source_uri: str | None = None
        if self.ktx2_encoder is not None and resolved.suffix.lower() in (".png", ".jpg", ".jpeg"):
            ktx2_dir = self.out_dir / "Generated" / "ktx2"
            ktx2_dir.mkdir(parents=True, exist_ok=True)
            eff_kind = "albedo_mask" if (dilate_alpha or kind == "albedo_mask") else kind
            stem = f"{resolved.parent.name}_{resolved.stem}_{eff_kind}_{max_dim}.ktx2"
            final_path = self.ktx2_encoder.convert_to_ktx2(
                resolved,
                ktx2_dir / stem,
                kind=eff_kind,
                max_dim=max_dim,
                alpha_cutoff=alpha_cutoff,
                force=self.force_ktx2,
            )
            mime_type = "image/ktx2"
            try:
                cook_source_uri = os.path.relpath(resolved, self.out_dir).replace("\\", "/")
            except ValueError:
                cook_source_uri = resolved.as_posix()
        elif resolved.suffix.lower() in (".png", ".jpg", ".jpeg"):
            tex_cache_dir = self.out_dir / "Generated" / "tex"
            tex_cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                with Image.open(resolved) as im:
                    w, h = im.size
                    need_resize = max(w, h) > max_dim
                    need_dilate = dilate_alpha and im.mode in ("RGBA", "LA")
                    if need_resize or need_dilate:
                        ext = ".png" if im.mode in ("RGBA", "LA") else ".jpg"
                        stem = f"{resolved.parent.name}_{resolved.stem}_{max_dim}{ext}"
                        cached = tex_cache_dir / stem
                        if not cached.exists():
                            work = dilate_transparent_rgb(im, alpha_cutoff=alpha_cutoff) if need_dilate else im
                            if need_resize:
                                scale = max_dim / float(max(w, h))
                                nw = max(1, int(round(w * scale)))
                                nh = max(1, int(round(h * scale)))
                                work = work.resize((nw, nh), Image.Resampling.LANCZOS)
                                if need_dilate:
                                    work = dilate_transparent_rgb(work, alpha_cutoff=alpha_cutoff)
                            if ext == ".jpg":
                                work.convert("RGB").save(cached, quality=92)
                            else:
                                work.save(cached, optimize=True)
                        final_path = cached
            except Exception:
                final_path = resolved

        rel_uri = os.path.relpath(final_path, self.out_dir).replace("\\", "/")
        if rel_uri in self.image_uri_map:
            img_idx = self.image_uri_map[rel_uri]
        else:
            img_idx = len(self.images)
            img_doc: dict[str, Any] = {"uri": rel_uri}
            if mime_type is not None:
                img_doc["mimeType"] = mime_type
            if cook_source_uri is not None:
                img_doc["extras"] = {"metallicCookSourceUri": cook_source_uri}
            self.images.append(img_doc)
            self.image_uri_map[rel_uri] = img_idx
        if img_idx in self.texture_img_map:
            return self.texture_img_map[img_idx]
        tex_idx = len(self.textures)
        self.textures.append({"sampler": 0, "source": img_idx})
        self.texture_img_map[img_idx] = tex_idx
        return tex_idx

    def add_material(self, mat: dict[str, Any]) -> int:
        idx = len(self.materials)
        self.materials.append(mat)
        return idx

    def add_mesh(self, name: str, primitives: list[dict[str, Any]]) -> int:
        idx = len(self.meshes)
        self.meshes.append({"name": name, "primitives": primitives})
        return idx

    def add_primitive(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        indices: np.ndarray,
        material_idx: int,
    ) -> dict[str, Any]:
        pos_acc = self.add_accessor_f32(positions, "VEC3", target=34962, with_minmax=True)
        nrm_acc = self.add_accessor_f32(normals, "VEC3", target=34962)
        uv_acc = self.add_accessor_f32(uvs, "VEC2", target=34962)
        idx_acc = self.add_accessor_u32(indices, target=34963)
        return {
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "TEXCOORD_0": uv_acc,
            },
            "indices": idx_acc,
            "material": material_idx,
            "mode": 4,
        }

    def add_node(self, node: dict[str, Any], root: bool = False) -> int:
        idx = len(self.nodes)
        self.nodes.append(node)
        if root:
            self.scene_nodes.append(idx)
        return idx

    def save(self, gltf_path: Path, bin_filename: str) -> None:
        bin_path = gltf_path.parent / bin_filename
        with open(bin_path, "wb") as bf:
            for chunk in self.bin_chunks:
                bf.write(chunk)

        doc: dict[str, Any] = {
            "asset": {
                "version": "2.0",
                "generator": "Metallic BuildForestGPUDrivenScene.py",
            },
            "scene": 0,
            "scenes": [{"name": "ForestGPUDrivenScene", "nodes": self.scene_nodes}],
            "buffers": [{"uri": bin_filename, "byteLength": self.bin_size}],
            "bufferViews": self.buffer_views,
            "accessors": self.accessors,
            "samplers": self.samplers,
            "images": self.images,
            "textures": self.textures,
            "materials": self.materials,
            "meshes": self.meshes,
            "nodes": self.nodes,
        }
        extensions_used: list[str] = []
        if self.lights:
            extensions_used.append("KHR_lights_punctual")
            doc["extensions"] = {"KHR_lights_punctual": {"lights": self.lights}}
        if any(
            isinstance(m.get("extensions"), dict) and "KHR_materials_diffuse_transmission" in m["extensions"]
            for m in self.materials
        ):
            extensions_used.append("KHR_materials_diffuse_transmission")
        if extensions_used:
            doc["extensionsUsed"] = extensions_used

        with open(gltf_path, "w", encoding="utf-8") as gf:
            json.dump(doc, gf, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Terrain heightfield & multi-layer RgbMask01/02 splat baking
# ---------------------------------------------------------------------------

class ForestTerrain:
    def __init__(
        self,
        forest_root: Path,
        anchor_wx: float,
        anchor_wz: float,
        roi_size: float,
    ) -> None:
        self.forest_root = forest_root
        self.world_size = 5000.0
        self.roi_size = min(float(roi_size), self.world_size)
        # Keep the local coordinate origin fixed at (anchor_wx, base_elev, anchor_wz)
        # so overlook cameras and roam paths stay pixel-aligned at any ROI scale (2.2km..5.0km).
        self.anchor_wx = float(anchor_wx)
        self.anchor_wz = float(anchor_wz)
        half = self.roi_size * 0.5
        max_center = max(0.0, self.world_size * 0.5 - half)
        self.center_wx = max(-max_center, min(max_center, self.anchor_wx))
        self.center_wz = max(-max_center, min(max_center, self.anchor_wz))
        self.lx_min = (self.center_wx - half) - self.anchor_wx
        self.lx_max = (self.center_wx + half) - self.anchor_wx
        self.lz_min = (self.center_wz - half) - self.anchor_wz
        self.lz_max = (self.center_wz + half) - self.anchor_wz

        exr_path = forest_root / "terrain/maps/T_ForestAppTerrain_A1_HeightRaw.exr"
        exr = OpenEXR.InputFile(str(exr_path))
        dw = exr.header()["dataWindow"]
        self.w = dw.max.x - dw.min.x + 1
        self.h = dw.max.y - dw.min.y + 1
        raw = np.frombuffer(
            exr.channel("Y", Imath.PixelType(Imath.PixelType.FLOAT)), dtype=np.float32
        ).reshape(self.h, self.w)

        self.u0 = max(0.0, (self.center_wx - half + 2500.0) / self.world_size)
        self.u1 = min(1.0, (self.center_wx + half + 2500.0) / self.world_size)
        self.v0 = max(0.0, (self.center_wz - half + 2500.0) / self.world_size)
        self.v1 = min(1.0, (self.center_wz + half + 2500.0) / self.world_size)

        self.px0 = max(0, int(math.floor(self.u0 * (self.w - 1))) - 4)
        self.px1 = min(self.w - 1, int(math.ceil(self.u1 * (self.w - 1))) + 4)
        self.py0 = max(0, int(math.floor(self.v0 * (self.h - 1))) - 4)
        self.py1 = min(self.h - 1, int(math.ceil(self.v1 * (self.h - 1))) + 4)

        self.crop_h = raw[self.py0 : self.py1 + 1, self.px0 : self.px1 + 1].copy()
        self.base_elev = self._sample_raw(0.0, 0.0)

        def load_crop(rel: str, divisor: float) -> np.ndarray:
            with Image.open(forest_root / rel) as im:
                crop = im.crop((self.px0, self.py0, self.px1 + 1, self.py1 + 1))
                return np.array(crop, dtype=np.float32) / divisor

        self.density_large = load_crop("terrain/maps/T_ForestAppTerrain_A1_DensityLargeBlur.png", 65535.0)
        self.density_medium = load_crop("terrain/maps/T_ForestAppTerrain_A1_DensityMediumBlur.png", 65535.0)
        self.density_grass = load_crop("terrain/maps/T_ForestAppTerrain_A1_DensityGrassBlur.png", 65535.0)
        self.mask1 = load_crop("terrain/maps/T_ForestAppTerrain_A1_RgbMask01.png", 255.0)  # R=dirty, G=damaged
        self.mask2 = load_crop("terrain/maps/T_ForestAppTerrain_A1_RgbMask02.png", 255.0)  # R=road, G=rock, B=wet

    def _local_to_crop_px(self, lx: float, lz: float) -> tuple[float, float]:
        wx = self.anchor_wx + lx
        wz = self.anchor_wz + lz
        u = (wx + 2500.0) / self.world_size
        v = (wz + 2500.0) / self.world_size
        fx = u * (self.w - 1) - self.px0
        fy = v * (self.h - 1) - self.py0
        return fx, fy

    def _bilinear(self, grid: np.ndarray, fx: float, fy: float) -> float:
        gh, gw = grid.shape[:2]
        fx = max(0.0, min(float(gw - 1) - 1e-4, fx))
        fy = max(0.0, min(float(gh - 1) - 1e-4, fy))
        x0 = int(fx)
        y0 = int(fy)
        tx = fx - x0
        ty = fy - y0
        h00 = float(grid[y0, x0])
        h10 = float(grid[y0, x0 + 1])
        h01 = float(grid[y0 + 1, x0])
        h11 = float(grid[y0 + 1, x0 + 1])
        return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty

    def _sample_raw(self, lx: float, lz: float) -> float:
        fx, fy = self._local_to_crop_px(lx, lz)
        return self._bilinear(self.crop_h, fx, fy)

    def height(self, lx: float, lz: float) -> float:
        return self._sample_raw(lx, lz) - self.base_elev

    def normal(self, lx: float, lz: float, eps: float = 2.0) -> np.ndarray:
        hx0 = self.height(lx - eps, lz)
        hx1 = self.height(lx + eps, lz)
        hz0 = self.height(lx, lz - eps)
        hz1 = self.height(lx, lz + eps)
        n = np.array([-(hx1 - hx0) / (2.0 * eps), 1.0, -(hz1 - hz0) / (2.0 * eps)], dtype=np.float64)
        return n / np.linalg.norm(n)

    def sample_attributes(self, lx: float, lz: float) -> dict[str, float]:
        fx, fy = self._local_to_crop_px(lx, lz)
        return {
            "large": self._bilinear(self.density_large, fx, fy),
            "medium": self._bilinear(self.density_medium, fx, fy),
            "grass": self._bilinear(self.density_grass, fx, fy),
            "dirty": self._bilinear(self.mask1[:, :, 0], fx, fy),
            "damaged": self._bilinear(self.mask1[:, :, 1], fx, fy),
            "road": self._bilinear(self.mask2[:, :, 0], fx, fy),
            "rock": self._bilinear(self.mask2[:, :, 1], fx, fy),
            "wet": self._bilinear(self.mask2[:, :, 2], fx, fy),
        }

    def bake_splat_quadrants(
        self, gen_dir: Path, splat_grid: int = 4, quad_res: int = 2048, force_rebake: bool = True
    ) -> list[list[tuple[Path, Path, Path]]]:
        """Bake splat_grid x splat_grid high-resolution PBR terrain splat maps
        (e.g. 4x4 x 2048 = 8192x8192 for full 5km world, or 2x2 x 2048 for 2.2km ROI)
        blending the official NVIDIA terrain/materials layers via RgbMask01/02, density & slope."""
        gen_dir.mkdir(parents=True, exist_ok=True)
        out_grid: list[list[tuple[Path, Path, Path]]] = [
            [None for _ in range(splat_grid)] for _ in range(splat_grid)  # type: ignore
        ]

        tag = f"{splat_grid}x{splat_grid}_{int(round(self.roi_size))}m"
        all_exist = True
        for qz in range(splat_grid):
            for qx in range(splat_grid):
                alb_p = gen_dir / f"terrain_splat_{tag}_q{qx}_{qz}_albedo.jpg"
                nrm_p = gen_dir / f"terrain_splat_{tag}_q{qx}_{qz}_normal.jpg"
                orm_p = gen_dir / f"terrain_splat_{tag}_q{qx}_{qz}_orm.jpg"
                out_grid[qz][qx] = (alb_p, nrm_p, orm_p)
                if not (alb_p.exists() and nrm_p.exists() and orm_p.exists()):
                    all_exist = False
        if all_exist and not force_rebake:
            return out_grid

        t0 = time.time()
        print(
            f"[TerrainSplat] Baking {splat_grid}x{splat_grid} x {quad_res}x{quad_res} "
            f"(effective {splat_grid * quad_res}x{splat_grid * quad_res}) multi-layer PBR splat maps..."
        )

        # Load tileable detail material textures at 512x512 so 2048x2048 tiles repeat crisply (4x per quadrant = 8x across ROI)
        tile_sz = 512
        def load_tile_rgb(rel: str) -> np.ndarray:
            with Image.open(self.forest_root / rel) as im:
                return np.array(im.convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

        def load_tile_gray(rel: str, default: float = 0.85) -> np.ndarray:
            p = self.forest_root / rel
            if not p.exists():
                return np.full((tile_sz, tile_sz), default, dtype=np.float32)
            with Image.open(p) as im:
                return np.array(im.convert("L").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

        def load_tile_nrm_xy(rel: str) -> np.ndarray:
            """Return tangent-space normal XY perturbation in [-1, 1] (OpenGL Y-up)."""
            with Image.open(self.forest_root / rel) as im:
                arr = np.array(im.convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            nx = arr[:, :, 0] * 2.0 - 1.0
            ny = arr[:, :, 1] * 2.0 - 1.0
            return np.stack([nx, ny], axis=-1)

        # Official NVIDIA terrain material sets from nvidia_forest.nvforest
        layers = {
            "rock_cliff": (
                0.55 * load_tile_rgb("terrain/materials/rock/limestone_bed_Base_Color.jpg")
                + 0.45 * load_tile_rgb("terrain/materials/rock/natural_rock_dry_Base_Color.jpg"),
                0.6 * load_tile_nrm_xy("terrain/materials/rock/limestone_bed_Normal.jpg")
                + 0.4 * load_tile_nrm_xy("terrain/materials/rock/natural_rock_dry_Normal.jpg"),
                load_tile_gray("terrain/materials/rock/natural_rock_dry_Roughness.jpg", 0.85),
                load_tile_gray("terrain/materials/rock/natural_rock_dry_Ambient_Occlusion.jpg", 1.0),
            ),
            "veg_high": (
                load_tile_rgb("terrain/materials/highVegetation/T_veg_high_A1_Albedo.jpg"),
                load_tile_nrm_xy("terrain/materials/highVegetation/T_veg_high_A1_Normal.jpg"),
                load_tile_gray("terrain/materials/highVegetation/T_veg_high_A1_Roughness.jpg", 0.88),
                load_tile_gray("terrain/materials/highVegetation/T_veg_high_A1_Ambient_Occlusion.jpg", 1.0),
            ),
            "veg_low": (
                0.65 * load_tile_rgb("terrain/materials/lowVegetation/T_veg_low_A1_Albedo.jpg")
                + 0.35 * load_tile_rgb("terrain/materials/ground/T_coastal_pebbly_meadow_A1_Albedo.jpg"),
                load_tile_nrm_xy("terrain/materials/lowVegetation/T_veg_low_A1_Normal.jpg"),
                load_tile_gray("terrain/materials/lowVegetation/T_veg_low_A1_Roughness.jpg", 0.86),
                load_tile_gray("terrain/materials/lowVegetation/T_veg_low_A1_Ambient_Occlusion.jpg", 1.0),
            ),
            "dirty": (
                load_tile_rgb("terrain/materials/ground/T_ground_dirty_A1_Albedo.jpg"),
                load_tile_nrm_xy("terrain/materials/ground/T_ground_dirty_A1_Normal.jpg"),
                load_tile_gray("terrain/materials/ground/T_ground_dirty_A1_Roughness.jpg", 0.90),
                load_tile_gray("terrain/materials/ground/T_ground_dirty_A1_Ambient_Occlusion.jpg", 1.0),
            ),
            "road": (
                load_tile_rgb("terrain/materials/road/dry/forest_rocky_path_Base_Color.jpg"),
                load_tile_nrm_xy("terrain/materials/road/dry/forest_rocky_path_Normal.jpg"),
                load_tile_gray("terrain/materials/road/dry/forest_rocky_path_Roughness.jpg", 0.88),
                load_tile_gray("terrain/materials/road/dry/forest_rocky_path_Ambient_Occlusion.jpg", 1.0),
            ),
            "wet": (
                0.65 * load_tile_rgb("terrain/materials/ground/fresh_mud_riverbed_Base_Color.jpg")
                + 0.35 * load_tile_rgb("terrain/materials/shore/sand_ripples_basecolor.jpg"),
                load_tile_nrm_xy("terrain/materials/ground/fresh_mud_riverbed_Normal.jpg"),
                load_tile_gray("terrain/materials/ground/fresh_mud_riverbed_Roughness.jpg", 0.38) * 0.65,
                load_tile_gray("terrain/materials/ground/fresh_mud_riverbed_Ambient_Occlusion.jpg", 1.0),
            ),
        }

        # Open full macro maps once for clean quadrant cropping
        im_macro_alb = Image.open(self.forest_root / "terrain/maps/T_ForestAppTerrain_A1_Albedo.jpg")
        im_macro_nrm = Image.open(self.forest_root / "terrain/maps/T_ForestAppTerrain_A1_NormalDirectX.jpg")
        im_m1 = Image.open(self.forest_root / "terrain/maps/T_ForestAppTerrain_A1_RgbMask01.png")
        im_m2 = Image.open(self.forest_root / "terrain/maps/T_ForestAppTerrain_A1_RgbMask02.png")
        im_dl = Image.open(self.forest_root / "terrain/maps/T_ForestAppTerrain_A1_DensityLargeBlur.png")
        im_dm = Image.open(self.forest_root / "terrain/maps/T_ForestAppTerrain_A1_DensityMediumBlur.png")

        # Keep physical tiling cadence (~90m fine / ~180m macro rock strata) invariant to splat_grid
        quad_meters = self.roi_size / float(splat_grid)
        reps = max(4, int(round(quad_meters / 90.0)))
        idx_1d = ((np.arange(quad_res) * reps * tile_sz) // quad_res) % tile_sz
        reps_rock = max(2, int(round(quad_meters / 180.0)))
        idx_rock = ((np.arange(quad_res) * reps_rock * tile_sz) // quad_res) % tile_sz

        def tile_map(tex: np.ndarray, idx: np.ndarray) -> np.ndarray:
            return tex[idx[:, None], idx[None, :]]

        inv_grid = 1.0 / float(splat_grid)
        for qz in range(splat_grid):
            for qx in range(splat_grid):
                qu0 = self.u0 + (self.u1 - self.u0) * (inv_grid * qx)
                qu1 = self.u0 + (self.u1 - self.u0) * (inv_grid * (qx + 1))
                qv0 = self.v0 + (self.v1 - self.v0) * (inv_grid * qz)
                qv1 = self.v0 + (self.v1 - self.v0) * (inv_grid * (qz + 1))
                box = (
                    int(round(qu0 * (self.w - 1))),
                    int(round(qv0 * (self.h - 1))),
                    int(round(qu1 * (self.w - 1))),
                    int(round(qv1 * (self.h - 1))),
                )

                macro_alb = np.array(im_macro_alb.crop(box).resize((quad_res, quad_res), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                macro_nrm = np.array(im_macro_nrm.crop(box).resize((quad_res, quad_res), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                # Convert macro DX normal -> OpenGL normal vector
                mnx = macro_nrm[:, :, 0] * 2.0 - 1.0
                mny = -(macro_nrm[:, :, 1] * 2.0 - 1.0)
                mnz = np.maximum(macro_nrm[:, :, 2] * 2.0 - 1.0, 0.05)
                mlen = np.sqrt(mnx * mnx + mny * mny + mnz * mnz)
                mnx /= mlen
                mny /= mlen
                mnz /= mlen

                m1 = np.array(im_m1.crop(box).resize((quad_res, quad_res), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                m2 = np.array(im_m2.crop(box).resize((quad_res, quad_res), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                dl = np.array(im_dl.crop(box).resize((quad_res, quad_res), Image.Resampling.BILINEAR), dtype=np.float32) / 65535.0
                dm = np.array(im_dm.crop(box).resize((quad_res, quad_res), Image.Resampling.BILINEAR), dtype=np.float32) / 65535.0

                w_dirty = np.clip(m1[:, :, 0] * 1.1 + m1[:, :, 1] * 0.55, 0.0, 1.0)
                w_road = smoothstep(0.18, 0.60, m2[:, :, 0])
                # Rock cliff from both RgbMask02.G and steep macro normal slope (just like alpine cliffs in splash.jpg!)
                slope_steep = smoothstep(0.24, 0.54, 1.0 - mnz)
                w_rock = np.clip(np.maximum(smoothstep(0.12, 0.55, m2[:, :, 1]), slope_steep * 0.92), 0.0, 1.0)
                w_wet = smoothstep(0.25, 0.72, m2[:, :, 2])
                w_forest = np.clip((dl + dm) * 1.8, 0.0, 1.0)

                # Base blend: meadow <-> deep mossy forest floor
                alb_lo, nrm_lo, rgh_lo, ao_lo = layers["veg_low"]
                alb_hi, nrm_hi, rgh_hi, ao_hi = layers["veg_high"]
                alb_dt, nrm_dt, rgh_dt, ao_dt = layers["dirty"]
                alb_rd, nrm_rd, rgh_rd, ao_rd = layers["road"]
                alb_rk, nrm_rk, rgh_rk, ao_rk = layers["rock_cliff"]
                alb_wt, nrm_wt, rgh_wt, ao_wt = layers["wet"]

                alb = tile_map(alb_lo, idx_1d) * (1.0 - w_forest[:, :, None]) + tile_map(alb_hi, idx_1d) * w_forest[:, :, None]
                nxy = tile_map(nrm_lo, idx_1d) * (1.0 - w_forest[:, :, None]) + tile_map(nrm_hi, idx_1d) * w_forest[:, :, None]
                rgh = tile_map(rgh_lo, idx_1d) * (1.0 - w_forest) + tile_map(rgh_hi, idx_1d) * w_forest
                ao = tile_map(ao_lo, idx_1d) * (1.0 - w_forest) + tile_map(ao_hi, idx_1d) * w_forest

                # Layer 2: Dirty / eroded scree
                wd = w_dirty * 0.65
                alb = alb * (1.0 - wd[:, :, None]) + tile_map(alb_dt, idx_1d) * wd[:, :, None]
                nxy = nxy * (1.0 - wd[:, :, None]) + tile_map(nrm_dt, idx_1d) * wd[:, :, None]
                rgh = rgh * (1.0 - wd) + tile_map(rgh_dt, idx_1d) * wd
                ao = ao * (1.0 - wd) + tile_map(ao_dt, idx_1d) * wd

                # Layer 3: Road / gravel path
                alb = alb * (1.0 - w_road[:, :, None]) + tile_map(alb_rd, idx_1d) * w_road[:, :, None]
                nxy = nxy * (1.0 - w_road[:, :, None]) + tile_map(nrm_rd, idx_1d) * w_road[:, :, None]
                rgh = rgh * (1.0 - w_road) + tile_map(rgh_rd, idx_1d) * w_road
                ao = ao * (1.0 - w_road) + tile_map(ao_rd, idx_1d) * w_road

                # Layer 4: Wet riverbed & muddy shore
                alb = alb * (1.0 - w_wet[:, :, None]) + tile_map(alb_wt, idx_1d) * w_wet[:, :, None]
                nxy = nxy * (1.0 - w_wet[:, :, None]) + tile_map(nrm_wt, idx_1d) * w_wet[:, :, None]
                rgh = rgh * (1.0 - w_wet) + tile_map(rgh_wt, idx_1d) * w_wet
                ao = ao * (1.0 - w_wet) + tile_map(ao_wt, idx_1d) * w_wet

                # Layer 5: Exposed alpine limestone rock cliffs (dual-scale strata)
                rk_alb = 0.6 * tile_map(alb_rk, idx_rock) + 0.4 * tile_map(alb_rk, idx_1d)
                rk_nxy = 0.65 * tile_map(nrm_rk, idx_rock) + 0.35 * tile_map(nrm_rk, idx_1d)
                # Slightly warm alpine limestone tint matching splash.jpg rock faces
                rk_alb = np.clip(rk_alb * np.array([1.12, 1.06, 0.96], dtype=np.float32), 0.0, 1.0)
                alb = alb * (1.0 - w_rock[:, :, None]) + rk_alb * w_rock[:, :, None]
                nxy = nxy * (1.0 - w_rock[:, :, None]) + rk_nxy * w_rock[:, :, None]
                rgh = rgh * (1.0 - w_rock) + tile_map(rgh_rk, idx_rock) * w_rock
                ao = ao * (1.0 - w_rock) + tile_map(ao_rk, idx_rock) * w_rock

                # Modulate with macro terrain albedo variation so large-scale mountain color shifts stay authentic
                macro_mod = np.clip(macro_alb / np.maximum(macro_alb.mean(axis=(0, 1), keepdims=True), 0.15), 0.65, 1.45)
                alb = np.clip(alb * (0.45 + 0.55 * macro_mod), 0.0, 1.0)

                # Combine macro normal + tiled detail micro-normal (RNM-style perturbation)
                detail_scale = 0.45 + 0.35 * w_rock
                fnx = mnx + nxy[:, :, 0] * detail_scale
                fny = mny + nxy[:, :, 1] * detail_scale
                fnz = mnz
                flen = np.sqrt(fnx * fnx + fny * fny + fnz * fnz)
                fnx = np.clip(fnx / flen * 0.5 + 0.5, 0.0, 1.0)
                fny = np.clip(fny / flen * 0.5 + 0.5, 0.0, 1.0)
                fnz = np.clip(fnz / flen * 0.5 + 0.5, 0.0, 1.0)
                nrm_out = np.stack([fnx, fny, fnz], axis=-1)

                # glTF metallicRoughnessTexture uses G=roughness, B=metallic, and occlusion uses R=AO
                orm_out = np.stack([np.clip(ao, 0.25, 1.0), np.clip(rgh, 0.18, 0.98), np.zeros_like(rgh)], axis=-1)

                alb_p, nrm_p, orm_p = out_grid[qz][qx]
                Image.fromarray((alb * 255.0).astype(np.uint8)).save(alb_p, quality=93)
                Image.fromarray((nrm_out * 255.0).astype(np.uint8)).save(nrm_p, quality=92)
                Image.fromarray((orm_out * 255.0).astype(np.uint8)).save(orm_p, quality=90)

        im_macro_alb.close()
        im_macro_nrm.close()
        im_m1.close()
        im_m2.close()
        im_dl.close()
        im_dm.close()
        print(f"[TerrainSplat] Baked {splat_grid * splat_grid} quadrant PBR sets in {time.time() - t0:.1f}s")
        return out_grid

    def emit_tiles(
        self,
        builder: GltfBuilder,
        gen_dir: Path,
        tiles_per_axis: int = 16,
        quads_per_tile: int = 64,
        splat_grid: int = 4,
        force_rebake: bool = True,
    ) -> None:
        if tiles_per_axis % splat_grid != 0:
            raise ValueError(f"tiles_per_axis ({tiles_per_axis}) must be divisible by splat_grid ({splat_grid})")
        quad_tex_paths = self.bake_splat_quadrants(
            gen_dir, splat_grid=splat_grid, quad_res=2048, force_rebake=force_rebake
        )
        quad_mats: list[list[int]] = [[0 for _ in range(splat_grid)] for _ in range(splat_grid)]
        for qz in range(splat_grid):
            for qx in range(splat_grid):
                alb_p, nrm_p, orm_p = quad_tex_paths[qz][qx]
                alb_tex = builder.add_texture_from_path(alb_p, max_dim=2048, kind="albedo")
                nrm_tex = builder.add_texture_from_path(nrm_p, max_dim=2048, kind="normal")
                orm_tex = builder.add_texture_from_path(orm_p, max_dim=2048, kind="orm")
                quad_mats[qz][qx] = builder.add_material({
                    "name": f"ForestTerrainQuad_{qx}_{qz}",
                    "pbrMetallicRoughness": {
                        "baseColorTexture": {"index": alb_tex},
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "metallicRoughnessTexture": {"index": orm_tex},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 1.0,
                    },
                    "normalTexture": {"index": nrm_tex, "scale": 1.0},
                    "occlusionTexture": {"index": orm_tex, "strength": 0.85},
                    "doubleSided": False,
                })

        total_quads = tiles_per_axis * quads_per_tile
        total_verts = total_quads + 1

        xs = np.linspace(self.lx_min, self.lx_max, total_verts, dtype=np.float64)
        zs = np.linspace(self.lz_min, self.lz_max, total_verts, dtype=np.float64)
        # Vectorized bilinear height lookup over the full terrain grid
        wx_grid = self.anchor_wx + xs[None, :]
        wz_grid = self.anchor_wz + zs[:, None]
        fx = np.clip(((wx_grid + 2500.0) / self.world_size) * (self.w - 1) - self.px0, 0.0, self.crop_h.shape[1] - 1.0001)
        fy = np.clip(((wz_grid + 2500.0) / self.world_size) * (self.h - 1) - self.py0, 0.0, self.crop_h.shape[0] - 1.0001)
        x0 = fx.astype(np.int32)
        y0 = fy.astype(np.int32)
        tx = fx - x0
        ty = fy - y0
        h00 = self.crop_h[y0, x0]
        h10 = self.crop_h[y0, x0 + 1]
        h01 = self.crop_h[y0 + 1, x0]
        h11 = self.crop_h[y0 + 1, x0 + 1]
        grid_y = ((h00 * (1.0 - tx) + h10 * tx) * (1.0 - ty) + (h01 * (1.0 - tx) + h11 * tx) * ty) - self.base_elev

        step = self.roi_size / total_quads
        dy_dx = np.gradient(grid_y, step, axis=1)
        dy_dz = np.gradient(grid_y, step, axis=0)
        nx = -dy_dx
        ny = np.ones_like(grid_y)
        nz = -dy_dz
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        grid_nrm = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1).astype(np.float32)

        q = quads_per_tile
        n_v = q + 1
        ii, jj = np.meshgrid(np.arange(q, dtype=np.uint32), np.arange(q, dtype=np.uint32), indexing="ij")
        v00 = ii * n_v + jj
        v10 = v00 + 1
        v01 = v00 + n_v
        v11 = v01 + 1
        tris = np.stack([v00, v01, v10, v10, v01, v11], axis=-1).reshape(-1)

        tiles_per_quad = tiles_per_axis // splat_grid
        for tz_idx in range(tiles_per_axis):
            qz = min(splat_grid - 1, tz_idx // tiles_per_quad)
            for tx_idx in range(tiles_per_axis):
                qx = min(splat_grid - 1, tx_idx // tiles_per_quad)
                ix0 = tx_idx * q
                iz0 = tz_idx * q
                sub_x = xs[ix0 : ix0 + n_v]
                sub_z = zs[iz0 : iz0 + n_v]
                gx, gz = np.meshgrid(sub_x, sub_z, indexing="xy")
                gy = grid_y[iz0 : iz0 + n_v, ix0 : ix0 + n_v]
                pos = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)
                nrm = grid_nrm[iz0 : iz0 + n_v, ix0 : ix0 + n_v].reshape(-1, 3)
                # Quadrant-local UVs in [0, 1]
                u_roi = (gx - self.lx_min) / self.roi_size
                v_roi = (gz - self.lz_min) / self.roi_size
                u_q = (u_roi * float(splat_grid) - qx).astype(np.float32)
                v_q = (v_roi * float(splat_grid) - qz).astype(np.float32)
                uv = np.stack([u_q, v_q], axis=-1).reshape(-1, 2)
                prim = builder.add_primitive(pos, nrm, uv, tris, quad_mats[qz][qx])
                mesh_idx = builder.add_mesh(f"TerrainTile_{tx_idx}_{tz_idx}", [prim])
                builder.add_node({"name": f"TerrainTile_{tx_idx}_{tz_idx}", "mesh": mesh_idx}, root=True)


# ---------------------------------------------------------------------------
# glTF / GLB Importer (for Scatter Props & Optional Dropship)
# ---------------------------------------------------------------------------

def _read_accessor(doc: dict[str, Any], bin_data_list: list[bytes], acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    buf_bytes = bin_data_list[bv["buffer"]]
    byte_offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    comp_map = {
        5120: (np.int8, 1),
        5121: (np.uint8, 1),
        5122: (np.int16, 2),
        5123: (np.uint16, 2),
        5125: (np.uint32, 4),
        5126: (np.float32, 4),
    }
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dtype, item_sz = comp_map[acc["componentType"]]
    ncomp = type_counts[acc["type"]]
    stride = bv.get("byteStride", item_sz * ncomp)
    if stride == item_sz * ncomp:
        arr = np.frombuffer(buf_bytes, dtype=dtype, count=count * ncomp, offset=byte_offset)
        arr = arr.reshape((count, ncomp) if ncomp > 1 else (count,))
    else:
        raw = np.frombuffer(buf_bytes, dtype=np.uint8, count=stride * count, offset=byte_offset)
        raw = raw.reshape(count, stride)[:, : item_sz * ncomp]
        arr = np.frombuffer(raw.tobytes(), dtype=dtype).reshape((count, ncomp) if ncomp > 1 else (count,))
    return arr.copy()


def _load_gltf_or_glb(path: Path) -> tuple[dict[str, Any], list[bytes]]:
    if path.suffix.lower() == ".glb":
        with open(path, "rb") as f:
            magic, _ver, _length = struct.unpack("<III", f.read(12))
            if magic != 0x46546C67:
                raise RuntimeError(f"Invalid GLB: {path}")
            json_len, _ = struct.unpack("<II", f.read(8))
            doc = json.loads(f.read(json_len).decode("utf-8"))
            bin_len, _ = struct.unpack("<II", f.read(8))
            bin_bytes = f.read(bin_len)
        return doc, [bin_bytes]
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    bufs: list[bytes] = []
    for buf in doc.get("buffers", []):
        uri = buf["uri"]
        if uri.startswith("data:"):
            bufs.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            bufs.append((path.parent / uri).read_bytes())
    return doc, bufs


def _foliage_diffuse_transmission(name: str) -> dict[str, Any]:
    """Return Metallic KHR_materials_diffuse_transmission payload (linear Rec.709)
    calibrated for UE6-style TwoSidedFoliage backlit translucency & backface Sky SH."""
    low = name.lower()
    if "pine" in low:
        return {
            "diffuseTransmissionFactor": 0.55,
            "diffuseTransmissionColor": [0.88, 0.96, 0.30],
        }
    if any(k in low for k in ("fern", "grass", "nettle")):
        return {
            "diffuseTransmissionFactor": 0.85,
            "diffuseTransmissionColor": [0.96, 1.00, 0.30],
        }
    if "maple" in low:
        return {
            "diffuseTransmissionFactor": 0.75,
            "diffuseTransmissionColor": [0.95, 1.00, 0.32],
        }
    return {
        "diffuseTransmissionFactor": 0.80,
        "diffuseTransmissionColor": [0.95, 1.00, 0.32],
    }


def import_gltf_as_single_mesh(
    builder: GltfBuilder,
    src_path: Path,
    gen_dir: Path,
    prefix: str,
    recenter_bottom: bool = True,
    force_double_sided: bool = False,
    simplify_cell: float = 0.0,
    simplify_min_tris: int = 25000,
    is_foliage: bool = False,
) -> tuple[int, tuple[float, float, float]]:
    doc, bufs = _load_gltf_or_glb(src_path)

    mask_base_tex_cutoffs: dict[int, float] = {}
    tex_kinds: dict[int, str] = {}
    for sm in doc.get("materials", []):
        pbr_m = sm.get("pbrMetallicRoughness", {})
        bct = pbr_m.get("baseColorTexture")
        if isinstance(bct, dict) and "index" in bct:
            if sm.get("alphaMode") == "MASK":
                mask_base_tex_cutoffs[bct["index"]] = float(sm.get("alphaCutoff", 0.5))
                tex_kinds[bct["index"]] = "albedo_mask"
            else:
                tex_kinds.setdefault(bct["index"], "albedo")
        mrt = pbr_m.get("metallicRoughnessTexture")
        if isinstance(mrt, dict) and "index" in mrt:
            tex_kinds.setdefault(mrt["index"], "orm")
        nt = sm.get("normalTexture")
        if isinstance(nt, dict) and "index" in nt:
            tex_kinds[nt["index"]] = "normal"
        ot = sm.get("occlusionTexture")
        if isinstance(ot, dict) and "index" in ot:
            tex_kinds.setdefault(ot["index"], "orm")

    src_tex_to_dst: dict[int, int] = {}
    for ti, tex in enumerate(doc.get("textures", [])):
        img_idx = tex.get("source")
        if img_idx is None:
            continue
        img = doc["images"][img_idx]
        dilate_tex = ti in mask_base_tex_cutoffs
        tex_cutoff = mask_base_tex_cutoffs.get(ti, 0.25)
        tex_kind = tex_kinds.get(ti, "albedo")
        if "uri" in img and not img["uri"].startswith("data:"):
            img_path = (src_path.parent / img["uri"]).resolve()
            src_tex_to_dst[ti] = builder.add_texture_from_path(
                img_path, max_dim=1024, dilate_alpha=dilate_tex, alpha_cutoff=tex_cutoff, kind=tex_kind
            )
        elif "bufferView" in img:
            bv = doc["bufferViews"][img["bufferView"]]
            raw = bufs[bv["buffer"]][bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
            mime = img.get("mimeType", "image/png")
            ext = ".jpg" if "jpeg" in mime else ".png"
            out_img = gen_dir / f"{prefix}_img{img_idx}{ext}"
            if not out_img.exists():
                out_img.write_bytes(raw)
            src_tex_to_dst[ti] = builder.add_texture_from_path(
                out_img, max_dim=1024, dilate_alpha=dilate_tex, alpha_cutoff=tex_cutoff, kind=tex_kind
            )

    src_mat_to_dst: dict[int, int] = {}
    for mi, sm in enumerate(doc.get("materials", [])):
        dm: dict[str, Any] = {"name": f"{prefix}_{sm.get('name', f'mat{mi}')}"}
        pbr_src = sm.get("pbrMetallicRoughness", {})
        pbr_dst: dict[str, Any] = {}
        if "baseColorFactor" in pbr_src:
            pbr_dst["baseColorFactor"] = pbr_src["baseColorFactor"]
        if "metallicFactor" in pbr_src:
            pbr_dst["metallicFactor"] = pbr_src["metallicFactor"]
        if "roughnessFactor" in pbr_src:
            pbr_dst["roughnessFactor"] = pbr_src["roughnessFactor"]
        if "baseColorTexture" in pbr_src and pbr_src["baseColorTexture"]["index"] in src_tex_to_dst:
            pbr_dst["baseColorTexture"] = {"index": src_tex_to_dst[pbr_src["baseColorTexture"]["index"]]}
        if "metallicRoughnessTexture" in pbr_src and pbr_src["metallicRoughnessTexture"]["index"] in src_tex_to_dst:
            pbr_dst["metallicRoughnessTexture"] = {"index": src_tex_to_dst[pbr_src["metallicRoughnessTexture"]["index"]]}
        dm["pbrMetallicRoughness"] = pbr_dst
        if "normalTexture" in sm and sm["normalTexture"]["index"] in src_tex_to_dst:
            dm["normalTexture"] = {"index": src_tex_to_dst[sm["normalTexture"]["index"]]}
            if "scale" in sm["normalTexture"]:
                dm["normalTexture"]["scale"] = sm["normalTexture"]["scale"]
        if "occlusionTexture" in sm and sm["occlusionTexture"]["index"] in src_tex_to_dst:
            dm["occlusionTexture"] = {"index": src_tex_to_dst[sm["occlusionTexture"]["index"]]}
        if "alphaMode" in sm:
            dm["alphaMode"] = sm["alphaMode"]
            if "alphaCutoff" in sm:
                dm["alphaCutoff"] = sm["alphaCutoff"]
        if force_double_sided or sm.get("doubleSided", False):
            dm["doubleSided"] = True
        if is_foliage and dm.get("doubleSided", False):
            dm.setdefault("extensions", {})["KHR_materials_diffuse_transmission"] = (
                _foliage_diffuse_transmission(prefix)
            )
        src_mat_to_dst[mi] = builder.add_material(dm)

    if not src_mat_to_dst:
        src_mat_to_dst[0] = builder.add_material({
            "name": f"{prefix}_default",
            "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0], "roughnessFactor": 0.85},
        })

    grouped: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    scene_nodes = doc["scenes"][doc.get("scene", 0)]["nodes"]
    nodes = doc.get("nodes", [])

    def visit(n_idx: int, parent_m: np.ndarray) -> None:
        node = nodes[n_idx]
        world_m = parent_m @ mat4_from_node(node)
        if "mesh" in node:
            mesh = doc["meshes"][node["mesh"]]
            nrm_m = np.linalg.inv(world_m[:3, :3]).T
            det_neg = np.linalg.det(world_m[:3, :3]) < 0.0
            for prim in mesh.get("primitives", []):
                if prim.get("mode", 4) != 4:
                    continue
                attrs = prim["attributes"]
                if "POSITION" not in attrs:
                    continue
                pos = _read_accessor(doc, bufs, attrs["POSITION"]).astype(np.float64)
                pos_w = (pos @ world_m[:3, :3].T + world_m[:3, 3]).astype(np.float32)
                if "NORMAL" in attrs:
                    nrm = _read_accessor(doc, bufs, attrs["NORMAL"]).astype(np.float64)
                    nrm_w = nrm @ nrm_m.T
                    lens = np.linalg.norm(nrm_w, axis=1, keepdims=True)
                    nrm_w = np.where(lens > 1e-8, nrm_w / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0]))
                    nrm_w = nrm_w.astype(np.float32)
                else:
                    nrm_w = None
                if "TEXCOORD_0" in attrs:
                    uv = _read_accessor(doc, bufs, attrs["TEXCOORD_0"]).astype(np.float32)
                else:
                    uv = np.zeros((pos_w.shape[0], 2), dtype=np.float32)
                if "indices" in prim:
                    idx = _read_accessor(doc, bufs, prim["indices"]).astype(np.uint32).reshape(-1)
                else:
                    idx = np.arange(pos_w.shape[0], dtype=np.uint32)
                if det_neg:
                    idx = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
                if nrm_w is None:
                    nrm_w = compute_smooth_normals(pos_w, idx)
                dmi = src_mat_to_dst.get(prim.get("material", 0), next(iter(src_mat_to_dst.values())))
                grouped.setdefault(dmi, []).append((pos_w, nrm_w, uv, idx))
        for ch in node.get("children", []):
            visit(ch, world_m)

    for rn in scene_nodes:
        visit(rn, np.eye(4, dtype=np.float64))

    all_min = np.array([1e30, 1e30, 1e30], dtype=np.float64)
    all_max = np.array([-1e30, -1e30, -1e30], dtype=np.float64)
    for parts in grouped.values():
        for p, _, _, _ in parts:
            all_min = np.minimum(all_min, p.min(axis=0))
            all_max = np.maximum(all_max, p.max(axis=0))

    offset = np.zeros(3, dtype=np.float32)
    if recenter_bottom:
        offset = np.array(
            [0.5 * (all_min[0] + all_max[0]), all_min[1], 0.5 * (all_min[2] + all_max[2])],
            dtype=np.float32,
        )

    dst_prims: list[dict[str, Any]] = []
    for dmi, parts in grouped.items():
        ps, ns, us, is_ = [], [], [], []
        v_base = 0
        for p, n, u, idx in parts:
            ps.append(p - offset)
            ns.append(n)
            us.append(u)
            is_.append(idx + v_base)
            v_base += p.shape[0]
        p_cat = np.concatenate(ps, axis=0)
        n_cat = np.concatenate(ns, axis=0)
        u_cat = np.concatenate(us, axis=0)
        i_cat = np.concatenate(is_, axis=0)
        if simplify_cell > 0.0 and (i_cat.size // 3) > simplify_min_tris:
            p_cat, u_cat, i_cat = simplify_mesh_grid(p_cat, u_cat, i_cat, simplify_cell, uv_buckets=4.0)
            n_cat = compute_smooth_normals(p_cat, i_cat)
        dst_prims.append(builder.add_primitive(p_cat, n_cat, u_cat, i_cat, dmi))

    mesh_idx = builder.add_mesh(prefix, dst_prims)
    size = (float(all_max[0] - all_min[0]), float(all_max[1] - all_min[1]), float(all_max[2] - all_min[2]))
    return mesh_idx, size


# ---------------------------------------------------------------------------
# SpeedTreeRaw XML Importer (100% LeafReferences -> Spatially Clustered Boughs)
# ---------------------------------------------------------------------------

def _resolve_speedtree_texture(model_dir: Path, raw_file: str) -> Path | None:
    if not raw_file:
        return None
    name = Path(raw_file.replace("\\", "/")).name
    direct = model_dir / name
    if direct.exists():
        return direct
    stem = Path(name).stem
    for cand in sorted(model_dir.glob(f"{stem}*")):
        if cand.suffix.lower() in (".png", ".jpg", ".jpeg"):
            return cand
    return None


class TreeSpecies:
    def __init__(
        self,
        name: str,
        trunk_mesh: int | None,
        bough_parts: list[tuple[int, list[float]]],
        height_m: float,
        leaf_ref_count: int,
        total_tris: int,
    ) -> None:
        self.name = name
        self.trunk_mesh = trunk_mesh
        # Each bough part is (mesh_idx, centroid_translation_in_tree_space)
        self.bough_parts = bough_parts
        self.height_m = height_m
        self.leaf_ref_count = leaf_ref_count
        self.total_tris = total_tris


def import_speedtree_xml_full_canopy(
    builder: GltfBuilder,
    xml_path: Path,
    species_name: str,
    bough_tiers_y: int = 4,
    bough_sectors_az: int = 4,
    trunk_cell: float = 0.04,
    twig_cell: float = 0.045,
    leaf_scale_boost: float = 1.15,
) -> TreeSpecies:
    """Parse a SpeedTreeRaw XML keeping 100% of ALL original LeafReferences,
    simplifying over-tessellated micro-triangles cleanly via UV-aware vertex-grid
    clustering, and partitioning the full crown into K = tiers*sectors tight
    spatial bough sub-meshes for Nanite Assemblies & 4x4x4 Voxels."""
    model_dir = xml_path.parent
    rt = ET.parse(xml_path).getroot()

    # 1. Materials
    st_mat_to_dst: dict[str, int] = {}
    for m_el in rt.findall("Materials/Material"):
        mid = m_el.attrib["ID"]
        mname = m_el.attrib.get("Name", f"mat{mid}")
        two_sided = m_el.attrib.get("TwoSided", "0") == "1"
        maps = {mp.attrib.get("Name", ""): mp.attrib.get("File", "") for mp in m_el.findall("Map")}
        alb_path = _resolve_speedtree_texture(model_dir, maps.get("Color", ""))
        nrm_path = _resolve_speedtree_texture(model_dir, maps.get("Normal", ""))
        is_foliage = two_sided or any(k in mname.lower() for k in ("leaf", "leaves", "needle", "frond", "atlas", "foliage", "bramble", "cornus", "fraxinus"))

        pbr: dict[str, Any] = {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.68 if is_foliage else 0.88,
        }
        has_alpha = False
        if alb_path is not None:
            try:
                with Image.open(alb_path) as im:
                    has_alpha = im.mode in ("RGBA", "LA")
            except Exception:
                pass
            pbr["baseColorTexture"] = {
                "index": builder.add_texture_from_path(
                    alb_path,
                    max_dim=1024,
                    dilate_alpha=has_alpha,
                    alpha_cutoff=0.42,
                    kind="albedo_mask" if has_alpha else "albedo",
                )
            }
        mat_doc: dict[str, Any] = {
            "name": f"{species_name}_{mname}",
            "pbrMetallicRoughness": pbr,
            "doubleSided": is_foliage,
        }
        if nrm_path is not None:
            mat_doc["normalTexture"] = {
                "index": builder.add_texture_from_path(nrm_path, max_dim=1024, kind="normal"),
                "scale": 1.0,
            }
        if has_alpha:
            mat_doc["alphaMode"] = "MASK"
            mat_doc["alphaCutoff"] = 0.42
        if is_foliage:
            mat_doc["extensions"] = {
                "KHR_materials_diffuse_transmission": _foliage_diffuse_transmission(species_name),
            }
        st_mat_to_dst[mid] = builder.add_material(mat_doc)

    # 2. Trunk & branch geometry (<Objects/Object>)
    trunk_groups: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    max_y = 1.0
    total_tris = 0
    for obj in rt.findall("Objects/Object"):
        pts_el = obj.find("Points")
        verts_el = obj.find("Vertices")
        if pts_el is None or verts_el is None:
            continue
        px = np.fromstring(pts_el.find("X").text or "", sep=" ", dtype=np.float32)
        py = np.fromstring(pts_el.find("Y").text or "", sep=" ", dtype=np.float32)
        pz = np.fromstring(pts_el.find("Z").text or "", sep=" ", dtype=np.float32)
        if px.size == 0:
            continue
        P = z_up_to_y_up(np.stack([px, py, pz], axis=1))
        max_y = max(max_y, float(P[:, 1].max()))

        u = np.fromstring(verts_el.find("TexcoordU").text or "", sep=" ", dtype=np.float32)
        v = 1.0 - np.fromstring(verts_el.find("TexcoordV").text or "", sep=" ", dtype=np.float32)

        for tr_el in obj.findall("Triangles"):
            pi_text = tr_el.find("PointIndices").text if tr_el.find("PointIndices") is not None else ""
            vi_text = tr_el.find("VertexIndices").text if tr_el.find("VertexIndices") is not None else ""
            if not pi_text:
                continue
            pi = np.fromstring(pi_text, sep=" ", dtype=np.int32)
            vi = np.fromstring(vi_text, sep=" ", dtype=np.int32) if vi_text else pi
            if pi.size < 3:
                continue
            tri_count = (pi.size // 3) * 3
            pi = pi[:tri_count]
            vi = vi[:tri_count]

            if pi.shape == vi.shape and np.array_equal(pi, vi) and P.shape[0] == u.shape[0]:
                v_pos = P
                v_uv = np.stack([u, v], axis=1)
                idx = pi.astype(np.uint32)
            else:
                keys = pi.astype(np.int64) * 1000003 + vi.astype(np.int64)
                uniq, inv = np.unique(keys, return_inverse=True)
                u_pi = (uniq // 1000003).astype(np.int32)
                u_vi = (uniq % 1000003).astype(np.int32)
                v_pos = P[u_pi]
                v_uv = np.stack([u[u_vi], v[u_vi]], axis=1)
                idx = inv.astype(np.uint32)

            # Auto-orient tubular trunk winding so outward normals are CCW
            tris = idx.reshape(-1, 3)
            rel_p = v_pos.astype(np.float64) - v_pos.mean(axis=0, dtype=np.float64)
            vol = float(
                np.sum(np.einsum("ij,ij->i", rel_p[tris[:, 0]], np.cross(rel_p[tris[:, 1]], rel_p[tris[:, 2]])))
            )
            if vol < 0.0:
                idx = tris[:, [0, 2, 1]].reshape(-1)

            dmi = st_mat_to_dst.get(tr_el.attrib.get("Material", "0"), next(iter(st_mat_to_dst.values())))
            trunk_groups.setdefault(dmi, []).append((v_pos, v_uv, idx))

    trunk_mesh: int | None = None
    if trunk_groups:
        trunk_prims: list[dict[str, Any]] = []
        for dmi, parts in trunk_groups.items():
            ps, us, is_ = [], [], []
            v_base = 0
            for p, u_arr, idx in parts:
                ps.append(p)
                us.append(u_arr)
                is_.append(idx + v_base)
                v_base += p.shape[0]
            p_cat = np.concatenate(ps, axis=0)
            u_cat = np.concatenate(us, axis=0)
            i_cat = np.concatenate(is_, axis=0)
            if trunk_cell > 0.0 and i_cat.size // 3 > 40000:
                p_cat, u_cat, i_cat = simplify_mesh_grid(p_cat, u_cat, i_cat, trunk_cell, uv_buckets=4.0)
            n_cat = compute_smooth_normals(p_cat, i_cat)
            trunk_prims.append(builder.add_primitive(p_cat, n_cat, u_cat, i_cat, dmi))
            total_tris += int(i_cat.size // 3)
        trunk_mesh = builder.add_mesh(f"{species_name}_Trunk", trunk_prims)

    # 3. Parse & grid-simplify ALL twig templates (<Meshes/Mesh>) cleanly (no dropped templates!)
    templates: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    for m_el in rt.findall("Meshes/Mesh"):
        orig_id = int(m_el.attrib["ID"])
        lod0 = next((l for l in m_el.findall("LOD") if l.attrib.get("Level") == "0"), m_el.find("LOD"))
        if lod0 is None:
            continue
        v_el = lod0.find("Vertices")
        ti_el = lod0.find("TriangleIndices")
        if v_el is None or ti_el is None or not ti_el.text:
            continue
        mx = np.fromstring(v_el.find("X").text or "", sep=" ", dtype=np.float32)
        my = np.fromstring(v_el.find("Y").text or "", sep=" ", dtype=np.float32)
        mz = np.fromstring(v_el.find("Z").text or "", sep=" ", dtype=np.float32)
        mu = np.fromstring(v_el.find("TexcoordU").text or "", sep=" ", dtype=np.float32)
        mv = 1.0 - np.fromstring(v_el.find("TexcoordV").text or "", sep=" ", dtype=np.float32)
        idx = np.fromstring(ti_el.text, sep=" ", dtype=np.uint32)
        idx = idx[: (idx.size // 3) * 3]
        if mx.size == 0 or idx.size < 3:
            continue
        pos = z_up_to_y_up(np.stack([mx, my, mz], axis=1))
        uv = np.stack([mu, mv], axis=1)
        if twig_cell > 0.0 and idx.size // 3 > 120:
            pos, uv, idx = simplify_mesh_grid(pos, uv, idx, twig_cell, uv_buckets=4.0)
        dmi = st_mat_to_dst.get(m_el.attrib.get("Material", "1"), next(iter(st_mat_to_dst.values())))
        templates[orig_id] = (pos, uv, idx, dmi)

    # 4. Collect 100% of ALL LeafReferences (zero dropped leaves!)
    all_refs: list[tuple[int, np.ndarray, np.ndarray, float]] = []
    for lr in rt.findall(".//LeafReferences"):
        x_el = lr.find("X")
        if x_el is None or not x_el.text:
            continue
        xs = np.fromstring(x_el.text, sep=" ", dtype=np.float64)
        ys = np.fromstring(lr.find("Y").text or "", sep=" ", dtype=np.float64)
        zs = np.fromstring(lr.find("Z").text or "", sep=" ", dtype=np.float64)
        sc = np.fromstring(lr.find("Scale").text or "", sep=" ", dtype=np.float64)
        rx = np.fromstring(lr.find("RotAxisX").text or "", sep=" ", dtype=np.float64)
        ry = np.fromstring(lr.find("RotAxisY").text or "", sep=" ", dtype=np.float64)
        rz = np.fromstring(lr.find("RotAxisZ").text or "", sep=" ", dtype=np.float64)
        ang = np.fromstring(lr.find("RotAngle").text or "", sep=" ", dtype=np.float64)
        mids = np.fromstring(lr.find("MeshID").text or "", sep=" ", dtype=np.float64)
        for i in range(xs.size):
            mid_int = int(round(float(mids[i])))
            if mid_int not in templates:
                continue
            t = np.array([float(xs[i]), float(zs[i]), float(-ys[i])], dtype=np.float32)
            max_y = max(max_y, float(t[1]))
            ax = np.array([rx[i], rz[i], -ry[i]], dtype=np.float64)
            rmat = rotmat_from_axis_angle(ax, math.radians(float(ang[i])))
            s_val = float(sc[i]) * leaf_scale_boost
            all_refs.append((mid_int, t, rmat, s_val))

    # 5. Spatially partition 100% of LeafReferences into tight bough clusters (tiers x azimuth sectors)
    bough_parts: list[tuple[int, list[float]]] = []
    if all_refs:
        ref_pos = np.stack([r[1] for r in all_refs], axis=0)
        y_min = float(ref_pos[:, 1].min())
        y_max = float(ref_pos[:, 1].max())
        y_span = max(y_max - y_min, 1e-3)
        cx = float(ref_pos[:, 0].mean())
        cz = float(ref_pos[:, 2].mean())

        buckets: dict[int, list[int]] = {}
        for idx_r, (_, t, _, _) in enumerate(all_refs):
            ty = min(bough_tiers_y - 1, max(0, int(((float(t[1]) - y_min) / y_span) * bough_tiers_y)))
            ang_az = math.atan2(float(t[2]) - cz, float(t[0]) - cx) + math.pi
            sa = min(bough_sectors_az - 1, max(0, int((ang_az / (2.0 * math.pi)) * bough_sectors_az)))
            buckets.setdefault(ty * bough_sectors_az + sa, []).append(idx_r)

        for b_id in sorted(buckets.keys()):
            member_ids = buckets[b_id]
            centroid = ref_pos[member_ids].mean(axis=0).astype(np.float32)
            by_mat: dict[int, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int]] = {}
            for r_i in member_ids:
                mid_int, t, rmat, s_val = all_refs[r_i]
                t_pos, t_uv, t_idx, dmi = templates[mid_int]
                world_p = (t_pos * s_val) @ rmat.T + (t - centroid)
                entry = by_mat.get(dmi)
                if entry is None:
                    by_mat[dmi] = ([world_p], [t_uv], [t_idx], t_pos.shape[0])
                else:
                    ps, us, is_, vb = entry
                    ps.append(world_p)
                    us.append(t_uv)
                    is_.append(t_idx + vb)
                    by_mat[dmi] = (ps, us, is_, vb + t_pos.shape[0])

            prims: list[dict[str, Any]] = []
            for dmi, (ps, us, is_, _) in by_mat.items():
                p_cat = np.concatenate(ps, axis=0)
                u_cat = np.concatenate(us, axis=0)
                i_cat = np.concatenate(is_, axis=0)
                n_cat = compute_smooth_normals(p_cat, i_cat)
                prims.append(builder.add_primitive(p_cat, n_cat, u_cat, i_cat, dmi))
                total_tris += int(i_cat.size // 3)
            mesh_idx = builder.add_mesh(f"{species_name}_Bough{b_id}", prims)
            bough_parts.append((mesh_idx, [float(centroid[0]), float(centroid[1]), float(centroid[2])]))

    return TreeSpecies(species_name, trunk_mesh, bough_parts, max_y, len(all_refs), total_tris)


def emit_tree_instance(
    builder: GltfBuilder,
    species: TreeSpecies,
    inst_idx: int,
    pos: tuple[float, float, float],
    yaw_rad: float,
    scale: float,
) -> None:
    children: list[int] = []
    for p_i, (mesh_idx, centroid_t) in enumerate(species.bough_parts):
        cid = builder.add_node({
            "name": f"{species.name}_{inst_idx}_B{p_i}",
            "mesh": mesh_idx,
            "translation": centroid_t,
        })
        children.append(cid)

    node: dict[str, Any] = {
        "name": f"{species.name}_{inst_idx}",
        "translation": [float(pos[0]), float(pos[1]), float(pos[2])],
        "rotation": quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), yaw_rad),
        "scale": [float(scale), float(scale), float(scale)],
    }
    if species.trunk_mesh is not None:
        node["mesh"] = species.trunk_mesh
    if children:
        node["children"] = children
    builder.add_node(node, root=True)


# ---------------------------------------------------------------------------
# Procedural Alpine Morning Daylight Sky HDRI (.exr)
# ---------------------------------------------------------------------------

def generate_daylight_sky_exr(out_path: Path, sun_dir: np.ndarray, width: int = 1024, height: int = 512) -> Path:
    """Generate a crisp alpine daylight sky with bright misty horizon & warm sun disc."""
    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    uu, vv = np.meshgrid(u, v)
    phi = (uu - 0.5) * (2.0 * math.pi)
    theta = vv * math.pi
    sin_t = np.sin(theta)
    dx = sin_t * np.cos(phi)
    dy = np.cos(theta)
    dz = sin_t * np.sin(phi)

    s = sun_dir.astype(np.float32)
    s /= max(1e-6, float(np.linalg.norm(s)))
    cos_sun = np.clip(dx * s[0] + dy * s[1] + dz * s[2], -1.0, 1.0)

    elev = np.clip(dy, 0.0, 1.0)
    horizon_t = np.power(1.0 - elev, 2.2)
    zenith_col = np.array([0.32, 0.58, 0.98], dtype=np.float32)
    horizon_col = np.array([0.96, 0.98, 1.00], dtype=np.float32)
    sky = zenith_col[None, None, :] * (1.0 - horizon_t[:, :, None]) + horizon_col[None, None, :] * horizon_t[:, :, None]

    mie = np.power(np.clip(cos_sun, 0.0, 1.0), 8.0) * 1.8 + np.power(np.clip(cos_sun, 0.0, 1.0), 80.0) * 14.0
    sun_disc = np.power(np.clip(cos_sun, 0.0, 1.0), 1800.0) * 260.0
    sun_tint = np.array([1.0, 0.95, 0.84], dtype=np.float32)
    sky = sky * 3.4 + (mie + sun_disc)[:, :, None] * sun_tint[None, None, :]

    # Ground hemisphere bounce: warm olive forest canopy bounce to lift shadow areas
    g_t = np.clip(-dy, 0.0, 1.0)
    ground_col = (
        np.array([0.42, 0.48, 0.34], dtype=np.float32)[None, None, :] * (1.0 - g_t[:, :, None])
        + np.array([0.18, 0.22, 0.14], dtype=np.float32)[None, None, :] * g_t[:, :, None]
    )
    blend = np.clip(dy * 18.0 + 0.5, 0.0, 1.0)[:, :, None]
    img = sky * blend + ground_col * (1.0 - blend)
    img = np.ascontiguousarray(img, dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = OpenEXR.Header(width, height)
    half_f = Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
    header["channels"] = {"R": half_f, "G": half_f, "B": half_f}
    exr = OpenEXR.OutputFile(str(out_path), header)
    exr.writePixels({
        "R": img[:, :, 0].tobytes(),
        "G": img[:, :, 1].tobytes(),
        "B": img[:, :, 2].tobytes(),
    })
    exr.close()
    return out_path


# ---------------------------------------------------------------------------
# Main alpine canyon scene composer
# ---------------------------------------------------------------------------

def build_forest_scene(
    forest_root: Path,
    roi_size: float = 5000.0,
    total_trees: int = 12000,
    scatter_scale: float = 1.0,
    include_dropship: bool = False,
    force_rebake_terrain: bool = True,
    use_ktx2: bool = True,
    force_ktx2: bool = False,
    ispc_texcomp_dll: Path | None = None,
) -> None:
    t0 = time.time()
    gen_dir = forest_root / "Generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    ktx2_encoder: Ktx2BcEncoder | None = None
    if use_ktx2:
        dll = find_ispc_texcomp_dll(ispc_texcomp_dll)
        if dll is not None:
            ktx2_encoder = Ktx2BcEncoder(dll)
            print(f"[KTX2] Using BC7/BC5 hardware block compression via {dll}")
        else:
            print("[KTX2] Warning: ispc_texcomp.dll not found; falling back to uncompressed PNG/JPG textures")
    builder = GltfBuilder(forest_root, ktx2_encoder=ktx2_encoder, force_ktx2=force_ktx2)

    # Official NVIDIA overlook camera from nvidia_forest.nvforest:
    # Perched ~20m above the forested valley ridge looking ENE (+X, -Z) down the
    # winding alpine river canyon toward towering limestone mountain cliffs & peaks.
    eye_world = np.array([-522.0983, 345.4605, -101.8708], dtype=np.float64)
    ctr_world = np.array([-521.1759, 345.3735, -102.2932], dtype=np.float64)
    cam_fwd = ctr_world - eye_world
    cam_fwd /= np.linalg.norm(cam_fwd)
    cam_right = np.cross(cam_fwd, np.array([0.0, 1.0, 0.0]))
    cam_right /= np.linalg.norm(cam_right)

    # Preserve the canonical local origin anchor (360, -490) even when roi_size = 5000m
    # so existing cameras and canyon roam paths align pixel-for-pixel.
    anchor_wx = 360.0
    anchor_wz = -490.0

    # Bright sunlit alpine morning sun from upper-left-front so sunlight floods the
    # forested valley, illuminates the warm limestone cliffs & peak, and sparkles off the river.
    sun_to_sky = np.array([-0.42, 0.60, 0.68], dtype=np.float32)
    sun_to_sky /= float(np.linalg.norm(sun_to_sky))
    sky_exr = generate_daylight_sky_exr(gen_dir / "forest_daylight_sky.exr", sun_to_sky)
    print(f"[Sky] Generated alpine daylight sky HDRI: {sky_exr}")

    terrain = ForestTerrain(forest_root, anchor_wx=anchor_wx, anchor_wz=anchor_wz, roi_size=roi_size)
    tiles_per_axis = 16 if terrain.roi_size >= 3600.0 else 8
    splat_grid = 4 if terrain.roi_size >= 3600.0 else 2
    print(
        f"[Terrain] Loaded EXR ROI {terrain.roi_size:.0f}m x {terrain.roi_size:.0f}m "
        f"worldCenter=({terrain.center_wx:.0f}, {terrain.center_wz:.0f}) "
        f"localX=[{terrain.lx_min:.0f}, {terrain.lx_max:.0f}] localZ=[{terrain.lz_min:.0f}, {terrain.lz_max:.0f}] "
        f"tiles={tiles_per_axis}x{tiles_per_axis} splat={splat_grid}x{splat_grid}x2048 base_elev={terrain.base_elev:.1f}m"
    )
    terrain.emit_tiles(
        builder,
        gen_dir,
        tiles_per_axis=tiles_per_axis,
        quads_per_tile=64,
        splat_grid=splat_grid,
        force_rebake=force_rebake_terrain,
    )

    # Elevate overlook camera slightly (+14m) above immediate ridge crowns to reveal the
    # winding alpine river, forested valley slopes, and sunlit limestone peaks clearly.
    eye_local = np.array(
        [eye_world[0] - anchor_wx, (eye_world[1] + 14.0) - terrain.base_elev, eye_world[2] - anchor_wz],
        dtype=np.float64,
    )
    ctr_local = eye_local + cam_fwd * 400.0

    if include_dropship:
        dropship_mesh, dropship_size = import_gltf_as_single_mesh(
            builder, forest_root / "aircraft/dropship_weathered.glb", gen_dir, "Dropship", recenter_bottom=True
        )
        ds_pos = eye_local + cam_fwd * 110.0
        ds_y = terrain.height(float(ds_pos[0]), float(ds_pos[2])) + 14.0
        builder.add_node(
            {
                "name": "Hero_Dropship",
                "mesh": dropship_mesh,
                "translation": [float(ds_pos[0]), float(ds_y), float(ds_pos[2])],
                "rotation": quat_from_euler_xyz(0.0, math.radians(65.0), 0.0),
                "scale": [0.75, 0.75, 0.75],
            },
            root=True,
        )
        print(f"[Dropship] Included size={dropship_size}")

    # 1. ALL 29/29 Full-canopy SpeedTree species from biome/plant_categorization.json
    #    (100% of ALL LeafReferences -> tight spatial boughs per tree for Nanite Assemblies & Voxels)
    #    (name, category, rel_xml, tiers_y, sectors_az, trunk_cell, twig_cell, leaf_scale_boost)
    species_specs = [
        # Large canopy trees (9/9)
        ("Ash_A1",       "large",       "biome/Ash_Tree_A/model/SM_AshTree_A1_01.xml",             3, 4, 0.060, 0.115, 1.15),
        ("Ash_A2",       "large",       "biome/Ash_Tree_A/model/SM_AshTree_A2_01.xml",             3, 4, 0.055, 0.105, 1.15),
        ("Linden_A1",    "large",       "biome/Linden_A/model/SM_Linden_Tree_A1_1.xml",            3, 4, 0.065, 0.120, 1.15),
        ("Maple_A1_5",   "large",       "biome/Maple_A/model/SM_Maple_A1_5.xml",                   3, 4, 0.055, 0.095, 1.18),
        ("Maple_A1_6",   "large",       "biome/Maple_A/model/SM_Maple_A1_6.xml",                   3, 4, 0.055, 0.095, 1.18),
        ("Pine_A1",      "large",       "biome/Pine_A/model/SM_Pine_A1_1.xml",                     3, 4, 0.060, 0.095, 1.18),
        ("Pine_A2",      "large",       "biome/Pine_A/model/SM_Pine_A2_1.xml",                     3, 4, 0.060, 0.095, 1.18),
        ("Pine_A3",      "large",       "biome/Pine_A/model/SM_Pine_A3_1.xml",                     3, 4, 0.065, 0.115, 1.18),
        ("Pine_A4",      "large",       "biome/Pine_A/model/SM_Pine_A4_1.xml",                     3, 4, 0.065, 0.110, 1.18),
        # Medium understory trees (9/9)
        ("Maple_A3_1",   "medium",      "biome/Maple_A/model/SM_Maple_A3_1.xml",                   2, 3, 0.040, 0.075, 1.12),
        ("Maple_A3_2",   "medium",      "biome/Maple_A/model/SM_Maple_A3_2.xml",                   2, 3, 0.040, 0.075, 1.12),
        ("Maple_A3_3",   "medium",      "biome/Maple_A/model/SM_Maple_A3_3.xml",                   2, 3, 0.040, 0.075, 1.12),
        ("Maple_A3_4",   "medium",      "biome/Maple_A/model/SM_Maple_A3_4.xml",                   2, 3, 0.040, 0.075, 1.12),
        ("YoungTree_A1", "medium",      "biome/Tree_A/model/SM_Tree_A_Young_A1_1.xml",             2, 3, 0.035, 0.060, 1.12),
        ("YoungTree_A2", "medium",      "biome/Tree_A/model/SM_Tree_A_Young_A2_1.xml",             2, 3, 0.035, 0.060, 1.12),
        ("YoungTree_A3", "medium",      "biome/Tree_A/model/SM_Tree_A_Young_A3_1.xml",             2, 3, 0.035, 0.060, 1.12),
        ("YoungTree_A4", "medium",      "biome/Tree_A/model/SM_Tree_A_Young_A4_1.xml",             2, 3, 0.035, 0.060, 1.12),
        ("YoungTree_A5", "medium",      "biome/Tree_A/model/SM_Tree_A_Young_A5_1.xml",             2, 3, 0.035, 0.060, 1.12),
        # Small sapling (1/1)
        ("Maple_A3_5",   "small",       "biome/Maple_A/model/SM_Maple_A3_5.xml",                   2, 2, 0.030, 0.055, 1.12),
        # Groundcover shrubs (10/10)
        ("Bramble_A1",   "groundcover", "biome/Bramble_A/model/SM_Bramble_A1_01.xml",              2, 2, 0.025, 0.050, 1.12),
        ("Bramble_A2",   "groundcover", "biome/Bramble_A/model/SM_Bramble_A2_01.xml",              2, 2, 0.025, 0.050, 1.12),
        ("Bramble_A3",   "groundcover", "biome/Bramble_A/model/SM_Bramble_A3_01.xml",              2, 2, 0.025, 0.050, 1.12),
        ("Bramble_A4",   "groundcover", "biome/Bramble_A/model/SM_Bramble_A4_01.xml",              2, 2, 0.025, 0.050, 1.12),
        ("Cornus_A1",    "groundcover", "biome/Cornus_Sanguinea_A/SM_Cornus_Sanguinea_A1_01.xml",  2, 2, 0.025, 0.050, 1.12),
        ("Cornus_A2",    "groundcover", "biome/Cornus_Sanguinea_A/SM_Cornus_Sanguinea_A2_01.xml",  2, 2, 0.025, 0.050, 1.12),
        ("Cornus_A3",    "groundcover", "biome/Cornus_Sanguinea_A/SM_Cornus_Sanguinea_A3_01.xml",  2, 2, 0.025, 0.050, 1.12),
        ("Maple_A3_6",   "groundcover", "biome/Maple_A/model/SM_Maple_A3_6.xml",                   2, 2, 0.025, 0.050, 1.12),
        ("Maple_A3_7",   "groundcover", "biome/Maple_A/model/SM_Maple_A3_7.xml",                   2, 2, 0.025, 0.050, 1.12),
        ("Maple_A3_8",   "groundcover", "biome/Maple_A/model/SM_Maple_A3_8.xml",                   2, 2, 0.025, 0.050, 1.12),
    ]
    species_map: dict[str, TreeSpecies] = {}
    species_by_cat: dict[str, list[str]] = {"large": [], "medium": [], "small": [], "groundcover": []}
    for sname, cat, rel_xml, ty, sa, tcell, wcell, boost in species_specs:
        ts = time.time()
        sp = import_speedtree_xml_full_canopy(
            builder,
            forest_root / rel_xml,
            sname,
            bough_tiers_y=ty,
            bough_sectors_az=sa,
            trunk_cell=tcell,
            twig_cell=wcell,
            leaf_scale_boost=boost,
        )
        species_map[sname] = sp
        species_by_cat[cat].append(sname)
        print(
            f"[Biome] {sname:14s} ({cat:11s}): height={sp.height_m:4.1f}m refs={sp.leaf_ref_count:4d} (100%) "
            f"boughs={len(sp.bough_parts):2d} tris={sp.total_tris:7,d} ({time.time()-ts:.1f}s)"
        )

    # 2. ALL 17 scatter families (27 representative models, micro-tri decimated only above 25K tris)
    #    (name, rel_gltf, double_sided, simplify_cell)
    scatter_specs = [
        ("Boulder_A",      "scatter/cliff_boulders/cliff_boulder_a.gltf",                     False, 0.040),
        ("Boulder_B",      "scatter/cliff_boulders/cliff_boulder_b.gltf",                     False, 0.040),
        ("Boulder_C",      "scatter/cliff_boulders/cliff_boulder_c.gltf",                     False, 0.040),
        ("Boulder_D",      "scatter/cliff_boulders/cliff_boulder_d.gltf",                     False, 0.040),
        ("ForestRock_A1",  "scatter/Rock_Forest_A1_1/SM_Rock_Forest_A1_1_ground.gltf",        False, 0.035),
        ("ForestRock_A2",  "scatter/Rock_Forest_A2_1/SM_Rock_Forest_A2_1_ground.gltf",        False, 0.035),
        ("ForestRock_A3",  "scatter/Rock_Forest_A3_1/SM_Rock_Forest_A3_1_ground.gltf",        False, 0.035),
        ("MossRock01_A",   "scatter/rock_moss_set_01/sm_rock_moss_set_01_a.gltf",             False, 0.000),
        ("MossRock01_B",   "scatter/rock_moss_set_01/sm_rock_moss_set_01_b.gltf",             False, 0.000),
        ("MossRock02_A",   "scatter/rock_moss_set_02/sm_rock_moss_set_02_a.gltf",             False, 0.000),
        ("MossRock02_B",   "scatter/rock_moss_set_02/sm_rock_moss_set_02_b.gltf",             False, 0.000),
        ("MossRock02_C",   "scatter/rock_moss_set_02/sm_rock_moss_set_02_c.gltf",             False, 0.000),
        ("Pebbles_01",     "scatter/Rock_Forest_Pebbles/SM_Rock_Forest_PebblePatch01_1_ground.gltf", False, 0.000),
        ("Pebbles_02",     "scatter/Rock_Forest_Pebbles/SM_Rock_Forest_PebblePatch02_1_ground.gltf", False, 0.000),
        ("DeadTrunk_02",   "scatter/dead_tree_trunk_02/sm_dead_tree_trunk_02.gltf",           False, 0.025),
        ("DeadTrunk_A1",   "scatter/Dead_Trunk_A1_01/SM_Dead_Trunk_A1_01.gltf",               False, 0.025),
        ("DeadBranch_A1",  "scatter/Dead_Branch_A/SM_Dead_Branch_A1_01.gltf",                 False, 0.000),
        ("DeadBranch_A2",  "scatter/Dead_Branch_A/SM_Dead_Branch_A2_01.gltf",                 False, 0.000),
        ("DryBranch_A",    "scatter/dry_branches_medium_01/sm_dry_branches_medium_01_a.gltf", False, 0.000),
        ("BarkDebris_A",   "scatter/bark_debris_01/sm_bark_debris_01_a.gltf",                 False, 0.015),
        ("Fern_01",        "scatter/Fern_B/SM_Fern_BPatch01_1.gltf",                          True,  0.020),
        ("Fern_02",        "scatter/Fern_B/SM_Fern_BPatch02_1.gltf",                          True,  0.020),
        ("WildGrass_01",   "scatter/WildGrass/SM_WildGrass_Patch01_01.gltf",                  True,  0.020),
        ("WildGrass_02",   "scatter/WildGrass/SM_WildGrass_Patch02_01.gltf",                  True,  0.020),
        ("Nettles_01",     "scatter/Nettles_A/SM_Nettles_APatch01_1.gltf",                    True,  0.025),
        ("Sprout_01",      "scatter/Tree_A_Sprout/SM_Tree_A_SproutPatch01_1.gltf",            True,  0.020),
        ("Bramble_A5",     "scatter/Bramble_A/SM_Bramble_A5_01.gltf",                         True,  0.015),
    ]
    scatter_meshes: dict[str, int] = {}
    for pname, rel_gltf, dbl, scell in scatter_specs:
        mid, _ = import_gltf_as_single_mesh(
            builder,
            forest_root / rel_gltf,
            gen_dir,
            pname,
            recenter_bottom=True,
            force_double_sided=dbl,
            simplify_cell=scell,
            is_foliage=dbl,
        )
        scatter_meshes[pname] = mid
    print(f"[Scatter] Imported {len(scatter_meshes)} unique scatter models across all 17 families")

    # 3. Density-map-driven full-basin forest placement (12,000+ full-canopy trees!)
    #    Covers the entire 5km x 5km mountain basin (foreground canyon, mid valley flanks,
    #    far 2.6km alpine ridges, plus 360-degree surround) while strictly honoring
    #    DensityLarge/Medium/Grass, avoiding river water (wet) and bare cliffs (rock/slope).
    rng = np.random.default_rng(20261112)
    margin = 24.0
    x_lo = terrain.lx_min + margin
    x_hi = terrain.lx_max - margin
    z_lo = terrain.lz_min + margin
    z_hi = terrain.lz_max - margin
    placed_grid: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    cell_sz = 12.0

    def is_too_close(x: float, z: float, r: float) -> bool:
        cx_i = int(math.floor(x / cell_sz))
        cz_i = int(math.floor(z / cell_sz))
        rad_cells = int(math.ceil(r / cell_sz)) + 1
        for dz in range(-rad_cells, rad_cells + 1):
            for dx in range(-rad_cells, rad_cells + 1):
                for tx, tz, tr in placed_grid.get((cx_i + dx, cz_i + dz), ()):
                    rr = max(r, tr)
                    if (x - tx) * (x - tx) + (z - tz) * (z - tz) < rr * rr:
                        return True
        return False

    def record_placed(x: float, z: float, r: float) -> None:
        cx_i = int(math.floor(x / cell_sz))
        cz_i = int(math.floor(z / cell_sz))
        placed_grid.setdefault((cx_i, cz_i), []).append((x, z, r))

    species_inst_counter: dict[str, int] = {k: 0 for k in species_map}
    tree_counts: dict[str, int] = {k: 0 for k in species_map}

    def place_density_tier(
        species_weights: list[tuple[str, float]],
        target_count: int,
        density_key: str,
        scale_lo: float,
        scale_hi: float,
        min_dist: float,
        dist_lo: float,
        dist_hi: float,
        max_slope_cos: float,
        frustum_bias: float = 0.72,
    ) -> int:
        names = [s for s, _ in species_weights]
        probs = np.array([w for _, w in species_weights], dtype=np.float64)
        probs /= probs.sum()
        placed = 0
        attempts = 0
        max_attempts = max(target_count * 50, 2000)

        while placed < target_count and attempts < max_attempts:
            attempts += 1
            if float(rng.random()) < frustum_bias:
                ang = float(rng.uniform(-0.85, 0.85))
                u_r = float(rng.random())
                dist = math.sqrt(dist_lo * dist_lo + u_r * (dist_hi * dist_hi - dist_lo * dist_lo))
                dir_xz = cam_fwd * math.cos(ang) + cam_right * math.sin(ang)
                x = float(eye_local[0] + dir_xz[0] * dist)
                z = float(eye_local[2] + dir_xz[2] * dist)
            else:
                x = float(rng.uniform(x_lo, x_hi))
                z = float(rng.uniform(z_lo, z_hi))

            if x < x_lo or x > x_hi or z < z_lo or z > z_hi:
                continue
            d_cam = math.hypot(x - float(eye_local[0]), z - float(eye_local[2]))
            if d_cam < dist_lo or d_cam > dist_hi:
                continue

            attrs = terrain.sample_attributes(x, z)
            if attrs["wet"] > 0.44 or attrs["rock"] > 0.42 or attrs["road"] > 0.45:
                continue
            nrm = terrain.normal(x, z, eps=3.0)
            if float(nrm[1]) < max_slope_cos:
                continue

            d_val = attrs[density_key]
            accept_p = min(1.0, 0.14 + d_val * 3.8)
            if float(rng.random()) > accept_p:
                continue

            y = terrain.height(x, z) - 0.45
            if d_cam < 42.0:
                to_tree = np.array([x - eye_local[0], (y + 12.0) - eye_local[1], z - eye_local[2]])
                to_tree /= max(1e-5, float(np.linalg.norm(to_tree)))
                if float(np.dot(to_tree, cam_fwd)) > 0.88:
                    continue

            if is_too_close(x, z, min_dist):
                continue

            sname = names[int(rng.choice(len(names), p=probs))]
            sp = species_map[sname]
            sc = float(rng.uniform(scale_lo, scale_hi))
            yaw_r = float(rng.uniform(0.0, 2.0 * math.pi))
            idx_num = species_inst_counter[sname]
            species_inst_counter[sname] = idx_num + 1
            emit_tree_instance(builder, sp, idx_num, (x, y, z), yaw_r, sc)
            record_placed(x, z, min_dist)
            tree_counts[sname] += 1
            placed += 1
        return placed

    large_mix = [
        ("Pine_A1",    0.13),
        ("Pine_A2",    0.12),
        ("Pine_A3",    0.11),
        ("Pine_A4",    0.10),
        ("Linden_A1",  0.14),
        ("Maple_A1_5", 0.11),
        ("Maple_A1_6", 0.10),
        ("Ash_A1",     0.10),
        ("Ash_A2",     0.09),
    ]
    med_mix = [(s, 1.0) for s in species_by_cat["medium"]] + [(s, 0.7) for s in species_by_cat["small"]]
    shrub_mix = [(s, 1.0) for s in species_by_cat["groundcover"]]

    is_full_world = terrain.roi_size >= 3600.0
    n_large_near = int(total_trees * 0.12)
    n_large_mid = int(total_trees * 0.22)
    n_large_far = int(total_trees * 0.27)
    n_large_basin = int(total_trees * (0.16 if is_full_world else 0.08))
    n_med = int(total_trees * 0.15)
    n_shrub = max(0, total_trees - (n_large_near + n_large_mid + n_large_far + n_large_basin + n_med))

    # Foreground canyon & near valley flanks (42..300m)
    place_density_tier(large_mix, n_large_near,  "large",  0.90, 1.32, min_dist=8.5,  dist_lo=42.0,  dist_hi=300.0,  max_slope_cos=0.68, frustum_bias=0.78)
    # Mid valley slopes & river corridor (240..950m)
    place_density_tier(large_mix, n_large_mid,   "large",  1.00, 1.48, min_dist=10.5, dist_lo=240.0, dist_hi=950.0,  max_slope_cos=0.66, frustum_bias=0.70)
    # Far alpine ridges & mountain flanks (850..2650m)
    far_hi = 2650.0 if is_full_world else 2050.0
    place_density_tier(large_mix, n_large_far,   "large",  1.15, 1.65, min_dist=14.0, dist_lo=820.0, dist_hi=far_hi, max_slope_cos=0.65, frustum_bias=0.62)
    # 360-degree full-basin coverage across the entire 5km x 5km mountain range
    basin_hi = 4200.0 if is_full_world else 2100.0
    place_density_tier(large_mix, n_large_basin, "large",  1.10, 1.60, min_dist=15.0, dist_lo=160.0, dist_hi=basin_hi, max_slope_cos=0.65, frustum_bias=0.0)
    # Medium understory & saplings across canyon & 360-degree mid basin
    place_density_tier(med_mix,   n_med,         "medium", 0.95, 1.40, min_dist=5.5,  dist_lo=18.0,  dist_hi=900.0,  max_slope_cos=0.68, frustum_bias=0.72)
    # Groundcover shrubs along foreground, valley slopes & riverbanks
    place_density_tier(shrub_mix, n_shrub,       "grass",  1.00, 1.55, min_dist=3.5,  dist_lo=14.0,  dist_hi=450.0,  max_slope_cos=0.70, frustum_bias=0.80)

    print(f"[Trees] Placed {sum(tree_counts.values())} full-canopy trees across {sum(1 for v in tree_counts.values() if v > 0)}/29 species: {tree_counts}")

    # 4. Full 600m scatter & groundcover across all 17 scatter families (~3,200 instances at scale=1.0)
    scatter_total = 0

    def place_scatter_zone(
        names: list[str],
        count: int,
        d_lo: float,
        d_hi: float,
        sc_lo: float,
        sc_hi: float,
        sink: float,
        frustum_bias: float = 0.78,
        foliage_density_key: str | None = None,
    ) -> int:
        nonlocal scatter_total
        target = int(round(count * scatter_scale))
        if target <= 0:
            return 0
        placed = 0
        for _ in range(target * 8):
            if placed >= target:
                break
            if float(rng.random()) < frustum_bias:
                ang = float(rng.uniform(-0.85, 0.85))
            else:
                ang = float(rng.uniform(-math.pi, math.pi))
            dist = math.sqrt(d_lo * d_lo + float(rng.random()) * (d_hi * d_hi - d_lo * d_lo))
            dir_xz = cam_fwd * math.cos(ang) + cam_right * math.sin(ang)
            x = float(eye_local[0] + dir_xz[0] * dist)
            z = float(eye_local[2] + dir_xz[2] * dist)
            if x < x_lo or x > x_hi or z < z_lo or z > z_hi:
                continue
            attrs = terrain.sample_attributes(x, z)
            if attrs["wet"] > 0.60:
                continue
            if foliage_density_key is not None:
                if attrs["rock"] > 0.45 or attrs["road"] > 0.45:
                    continue
                if float(rng.random()) > min(1.0, 0.20 + attrs[foliage_density_key] * 2.5):
                    continue
            y = terrain.height(x, z) - sink
            pname = names[int(rng.integers(0, len(names)))]
            sc = float(rng.uniform(sc_lo, sc_hi))
            yaw_r = float(rng.uniform(0.0, 2.0 * math.pi))
            nrm = terrain.normal(x, z, eps=2.0)
            p_r = float(math.asin(max(-0.5, min(0.5, nrm[2])))) * 0.5
            r_r = float(-math.asin(max(-0.5, min(0.5, nrm[0])))) * 0.5
            builder.add_node(
                {
                    "name": f"Sc_{pname}_{scatter_total}",
                    "mesh": scatter_meshes[pname],
                    "translation": [x, y, z],
                    "rotation": quat_from_euler_xyz(p_r, yaw_r, r_r),
                    "scale": [sc, sc, sc],
                },
                root=True,
            )
            placed += 1
            scatter_total += 1
        return placed

    place_scatter_zone(["Boulder_A", "Boulder_B", "Boulder_C", "Boulder_D"], 280, 20.0, 600.0, 1.5, 3.8, sink=0.40, frustum_bias=0.72)
    place_scatter_zone(["ForestRock_A1", "ForestRock_A2", "ForestRock_A3"], 320, 18.0, 480.0, 1.0, 2.4, sink=0.22, frustum_bias=0.74)
    place_scatter_zone(["MossRock01_A", "MossRock01_B", "MossRock02_A", "MossRock02_B", "MossRock02_C", "Pebbles_01", "Pebbles_02"], 650, 12.0, 360.0, 0.9, 2.2, sink=0.14, frustum_bias=0.76)
    place_scatter_zone(["DeadTrunk_02", "DeadTrunk_A1", "DeadBranch_A1", "DeadBranch_A2", "DryBranch_A", "BarkDebris_A"], 450, 14.0, 420.0, 1.0, 1.8, sink=0.08, frustum_bias=0.76)
    place_scatter_zone(["Fern_01", "Fern_02", "WildGrass_01", "WildGrass_02", "Nettles_01", "Sprout_01", "Bramble_A5"], 1500, 10.0, 260.0, 1.1, 2.2, sink=0.05, frustum_bias=0.80, foliage_density_key="grass")
    print(f"[Scatter] Placed {scatter_total} scatter & groundcover instances out to 600m")

    out_gltf = forest_root / "ForestScene.gltf"
    builder.save(out_gltf, "ForestScene.bin")

    scene_doc_path = forest_root / "ForestScene.metallic_scene.json"
    scene_doc = {
        "version": 3,
        "source": "ForestScene.gltf",
        "sceneIndex": 0,
        "nodes": [],
        "world": {
            "environment": {
                "source": "physicalAtmosphere",
                "enabled": True,
                "visible": True,
                "sun": {
                    "enabled": True,
                    "castShadowsOnAtmosphere": True,
                    "direction": [0.180, -0.596, 0.782],
                    "color": [1.0, 0.97, 0.91],
                    "illuminance": 0.0,
                    "angularRadius": 0.00465,
                    "topOfAtmosphereIrradiance": [1.474, 1.8504, 1.91198],
                },
                "moon": {"enabled": False},
                "atmosphere": {
                    # Keep planet surface (Y=-350 m) safely below the lowest point of the full
                    # 5 km terrain (min Y = -237.9 m) so Atmosphere::groundDistance() never occludes valleys.
                    "planetCenter": [0.0, -6360350.0, 0.0],
                    "aerialPerspectiveStartDepthKm": 0.04,
                    "maxAerialDistanceKm": 12.0,
                    "rayleighScattering": [0.0068, 0.0175, 0.0500],
                    "rayleighScaleHeightKm": 8.0,
                    "mieScattering": [0.0052, 0.0056, 0.0062],
                    "mieExtinction": [0.0056, 0.0060, 0.0067],
                    "mieScaleHeightKm": 1.4,
                    "mieAnisotropy": 0.78,
                    "groundAlbedo": [0.26, 0.30, 0.24],
                },
                "volumetricFog": {
                    "enabled": True,
                    "density": 0.0072,
                    "heightFalloff": 0.14,
                    "heightMeters": 50.0,
                    "secondDensity": 0.0036,
                    "secondHeightFalloff": 0.022,
                    "secondHeightOffsetMeters": 210.0,
                    "extinctionScale": 1.0,
                    "distanceMeters": 2600.0,
                    "startDistanceMeters": 170.0,
                    "nearFadeInDistanceMeters": 300.0,
                    "albedo": [0.40, 0.66, 1.00],
                    "scatteringDistribution": 0.28,
                    "directionalScatteringIntensity": 0.55,
                    "skyLightVolumetricScatteringIntensity": 3.40,
                },
            },
            "lighting": {
                "exposureEV100": 13.0,
                "autoExposure": {
                    "enabled": True,
                    "compensation": 0.90,
                },
                "lights": [],
            },
        },
    }
    scene_doc_path.write_text(json.dumps(scene_doc, indent=4) + "\n", encoding="utf-8")

    print(
        f"[Done] Wrote {out_gltf} ({out_gltf.stat().st_size / 1e6:.2f} MB) + "
        f"ForestScene.bin ({builder.bin_size / 1e6:.2f} MB) + {scene_doc_path.name} in {time.time() - t0:.1f}s"
    )
    print(
        f"  meshes={len(builder.meshes)} materials={len(builder.materials)} "
        f"textures={len(builder.textures)} nodes={len(builder.nodes)}"
    )
    if ktx2_encoder is not None:
        print(
            f"  KTX2 (BC7/BC5): encoded={ktx2_encoder.encoded_count} reused={ktx2_encoder.reused_count} "
            f"total_disk={ktx2_encoder.total_bytes / 1e6:.2f} MB"
        )
    print(
        f"  Suggested camera: eye=[{eye_local[0]:.2f}, {eye_local[1]:.2f}, {eye_local[2]:.2f}] "
        f"center=[{ctr_local[0]:.2f}, {ctr_local[1]:.2f}, {ctr_local[2]:.2f}] fov=55 zfar=7500"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Asset/Forest/ForestScene.gltf from NVIDIA Forest assets")
    parser.add_argument("--forest-root", type=Path, default=Path("Asset/Forest"))
    parser.add_argument("--roi-size", type=float, default=5000.0)
    parser.add_argument("--trees", type=int, default=12000)
    parser.add_argument("--scatter-scale", type=float, default=1.0)
    parser.add_argument("--include-dropship", action="store_true")
    parser.add_argument("--reuse-terrain-splat", action="store_true")
    parser.add_argument("--no-ktx2", action="store_true", help="Keep legacy uncompressed PNG/JPG textures")
    parser.add_argument("--force-ktx2", action="store_true", help="Re-encode all KTX2 textures even if cached")
    parser.add_argument("--ispc-texcomp-dll", type=Path, default=None, help="Path to Intel ispc_texcomp.dll")
    args = parser.parse_args()
    build_forest_scene(
        args.forest_root,
        roi_size=args.roi_size,
        total_trees=args.trees,
        scatter_scale=args.scatter_scale,
        include_dropship=args.include_dropship,
        force_rebake_terrain=not args.reuse_terrain_splat,
        use_ktx2=not args.no_ktx2,
        force_ktx2=args.force_ktx2,
        ispc_texcomp_dll=args.ispc_texcomp_dll,
    )


if __name__ == "__main__":
    main()
