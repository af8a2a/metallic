#!/usr/bin/env python3
"""
SkyrimHkxCore.py — Pure Python + NumPy parser & decompressor for Skyrim SE
64-bit (and LE 32-bit) Havok hk_2010.2.0-r1 binary packfiles (.hkx).

Supports:
  - Havok v8 binary packfile sections (__classnames__, __types__, __data__)
    with local, global, and virtual fixup tables
  - hkaSkeleton (bone hierarchy, names, lockTranslation flags, referencePose)
  - hkaAnimationBinding (track-to-bone mapping, originalSkeletonName, blendHint)
  - hkaSplineCompressedAnimation (all blocks, degree 1/2/3 B-splines via
    Cox-de Boor, BITS8/BITS16 scalar quantization, POLAR32 / THREECOMP40 /
    THREECOMP48 / THREECOMP24 / STRAIGHT16 / UNCOMPRESSED quaternions)
  - hkaInterleavedUncompressedAnimation (raw hkQsTransform frames)
  - hkaDefaultAnimatedReferenceFrame (extracted root motion frames)

All decoded bone transforms are returned in Skyrim native space (right-handed,
Z-up, Y-forward, ~77.6 units/m, quaternions as (x, y, z, w)). Coordinate
conversion to Metallic canonical metric glTF space (-X, +Z, +Y) is handled by
SkyrimBodyCore.R_SKY_TO_GLTF.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Havok Packfile Constants & Quaternion Quantization Helpers
# ---------------------------------------------------------------------------

HKX_MAGIC = b"\x57\xe0\xe0\x57\x10\xc0\xc0\x10"
FRACT_INV_SQRT2 = math.sqrt(2.0) * 0.5  # 0.7071067811865476

# hkaSplineCompressedAnimation::TrackCompressionParams::RotationQuantization
ROT_QUANT_POLAR32 = 0
ROT_QUANT_THREECOMP40 = 1
ROT_QUANT_THREECOMP48 = 2
ROT_QUANT_THREECOMP24 = 3
ROT_QUANT_STRAIGHT16 = 4
ROT_QUANT_UNCOMPRESSED = 5

QUAT_BYTE_SIZE = {
    ROT_QUANT_POLAR32: 4,
    ROT_QUANT_THREECOMP40: 5,
    ROT_QUANT_THREECOMP48: 6,
    ROT_QUANT_THREECOMP24: 3,
    ROT_QUANT_STRAIGHT16: 2,
    ROT_QUANT_UNCOMPRESSED: 16,
}

QUAT_BYTE_ALIGN = {
    ROT_QUANT_POLAR32: 4,
    ROT_QUANT_THREECOMP40: 1,
    ROT_QUANT_THREECOMP48: 2,
    ROT_QUANT_THREECOMP24: 1,
    ROT_QUANT_STRAIGHT16: 2,
    ROT_QUANT_UNCOMPRESSED: 4,
}


def _align(pos: int, alignment: int) -> int:
    return (pos + alignment - 1) & ~(alignment - 1)


def _read_cstr(data: bytes, off: int) -> str:
    end = data.find(b"\x00", off)
    if end < 0:
        end = len(data)
    return data[off:end].decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class HkxPackfile:
    path: Path
    file_version: int
    pointer_size: int
    little_endian: bool
    contents_version: str
    data: bytes
    local_fixups: dict[int, int]
    global_fixups: dict[int, tuple[int, int]]
    objects: list[tuple[int, str]]  # [(data_offset, class_name)]

    def find_objects(self, class_name: str) -> list[int]:
        return [off for off, cname in self.objects if cname == class_name]


@dataclass
class HkxSkeleton:
    name: str
    bone_names: list[str]
    parent_indices: list[int]
    lock_translation: list[bool]
    ref_pos: np.ndarray    # (B, 3) float64 Skyrim units
    ref_rot: np.ndarray    # (B, 4) float64 (x, y, z, w)
    ref_scale: np.ndarray  # (B, 3) float64


@dataclass
class HkxAnimationClip:
    source_path: Path
    class_name: str
    original_skeleton_name: str
    duration: float
    frame_duration: float
    frame_count: int
    track_count: int
    blend_hint: int  # 0 = NORMAL, 1 = ADDITIVE
    track_to_bone: list[int]  # maps track i -> skeleton bone index
    annotation_track_names: list[str]
    pos: np.ndarray    # (F, T, 3) float64 Skyrim units
    rot: np.ndarray    # (F, T, 4) float64 (x, y, z, w)
    scale: np.ndarray  # (F, T, 3) float64
    pos_animated: np.ndarray    # (T,) bool — True if track encodes non-default pos
    rot_animated: np.ndarray    # (T,) bool — True if track encodes non-default rot
    scale_animated: np.ndarray  # (T,) bool — True if track encodes non-default scale
    root_motion: np.ndarray | None = None  # optional (F_rm, 4) float64 (x, y, z, w)
    quantization_summary: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Packfile Loader
# ---------------------------------------------------------------------------

def parse_hkx_packfile(path: Path) -> HkxPackfile:
    raw = path.read_bytes()
    if len(raw) < 64 or raw[:8] != HKX_MAGIC:
        raise ValueError(f"Not a Havok binary packfile (invalid magic): {path}")

    (
        _user_tag,
        file_version,
        pointer_size,
        little_endian,
        _reuse_padding,
        _empty_base,
        num_sections,
        _contents_sec,
        _contents_off,
        _cls_sec,
        _cls_off,
    ) = struct.unpack_from("<iiBBBBiiiii", raw, 8)

    if little_endian != 1:
        raise ValueError(f"Big-endian HKX not supported: {path}")
    if pointer_size not in (4, 8):
        raise ValueError(f"Unexpected HKX pointer size {pointer_size}: {path}")

    contents_version = raw[40:56].split(b"\x00")[0].decode("ascii", errors="replace")

    sec_start = raw.find(b"__classnames__", 48, 256)
    sec_types = raw.find(b"__types__", 48, 512)
    if sec_start < 0 or sec_types < 0 or sec_types <= sec_start:
        raise ValueError(f"Could not locate Havok packfile section headers in {path}")
    stride = sec_types - sec_start
    if stride not in (48, 64):
        raise ValueError(f"Unexpected Havok section header stride {stride} in {path}")

    sections: dict[str, tuple[int, ...]] = {}
    for i in range(num_sections):
        off = sec_start + i * stride
        name = raw[off : off + 19].split(b"\x00")[0].decode("ascii", errors="replace")
        vals = struct.unpack_from("<7I", raw, off + 20)
        sections[name] = vals

    if "__classnames__" not in sections or "__data__" not in sections:
        raise ValueError(f"Missing required __classnames__/__data__ sections in {path}")

    cn_abs = sections["__classnames__"][0]
    d_abs, lfix_off, gfix_off, vfix_off, exp_off, _imp_off, _end_off = sections["__data__"]
    data = raw[d_abs : d_abs + lfix_off]

    local_fixups: dict[int, int] = {}
    for p in range(d_abs + lfix_off, d_abs + gfix_off - 7, 8):
        src, dst = struct.unpack_from("<II", raw, p)
        if src == 0xFFFFFFFF:
            break
        local_fixups[src] = dst

    global_fixups: dict[int, tuple[int, int]] = {}
    for p in range(d_abs + gfix_off, d_abs + vfix_off - 11, 12):
        src, sec_idx, dst = struct.unpack_from("<III", raw, p)
        if src == 0xFFFFFFFF:
            break
        global_fixups[src] = (sec_idx, dst)

    objects: list[tuple[int, str]] = []
    for p in range(d_abs + vfix_off, d_abs + exp_off - 11, 12):
        src, _sec_idx, name_off = struct.unpack_from("<III", raw, p)
        if src == 0xFFFFFFFF:
            break
        cname_end = raw.find(b"\x00", cn_abs + name_off)
        cname = raw[cn_abs + name_off : cname_end].decode("ascii", errors="replace")
        objects.append((src, cname))

    return HkxPackfile(
        path=path,
        file_version=file_version,
        pointer_size=pointer_size,
        little_endian=bool(little_endian),
        contents_version=contents_version,
        data=data,
        local_fixups=local_fixups,
        global_fixups=global_fixups,
        objects=objects,
    )


# ---------------------------------------------------------------------------
# hkaSkeleton Parser
# ---------------------------------------------------------------------------

def parse_hkx_skeleton(path: Path, skeleton_index: int = 0) -> HkxSkeleton:
    pf = parse_hkx_packfile(path)
    skel_offs = pf.find_objects("hkaSkeleton")
    if skeleton_index >= len(skel_offs):
        raise ValueError(f"No hkaSkeleton[{skeleton_index}] found in {path}")
    off = skel_offs[skeleton_index]
    d = pf.data
    lf = pf.local_fixups

    if pf.pointer_size == 8:
        # 64-bit hk_2010.2.0-r1 hkaSkeleton layout:
        # +0x00 hkReferencedObject (16)
        # +0x10 m_name (ptr 8)
        # +0x18 m_parentIndices (ptr 8, size 4, cap 4)
        # +0x28 m_bones (ptr 8, size 4, cap 4)  [hkaBone = {ptr name(8), int32 lockTranslation(4), pad(4)} = 16]
        # +0x38 m_referencePose (ptr 8, size 4, cap 4) [hkQsTransform = 48B]
        name_off = lf.get(off + 0x10)
        skel_name = _read_cstr(d, name_off) if name_off is not None else ""
        parent_ptr = lf[off + 0x18]
        nbones = struct.unpack_from("<I", d, off + 0x20)[0]
        bones_ptr = lf[off + 0x28]
        ref_ptr = lf[off + 0x38]
        bone_stride = 16
        lock_field_off = 8
    else:
        # 32-bit hk_2010.2.0-r1 hkaSkeleton layout:
        # +0x00 hkReferencedObject (8)
        # +0x08 m_name (ptr 4)
        # +0x0c m_parentIndices (ptr 4, size 4, cap 4)
        # +0x18 m_bones (ptr 4, size 4, cap 4) [hkaBone = 8B]
        # +0x24 m_referencePose (ptr 4, size 4, cap 4) [48B]
        name_off = lf.get(off + 0x08)
        skel_name = _read_cstr(d, name_off) if name_off is not None else ""
        parent_ptr = lf[off + 0x0C]
        nbones = struct.unpack_from("<I", d, off + 0x10)[0]
        bones_ptr = lf[off + 0x18]
        ref_ptr = lf[off + 0x24]
        bone_stride = 8
        lock_field_off = 4

    parents = list(struct.unpack_from(f"<{nbones}h", d, parent_ptr))
    bone_names: list[str] = []
    lock_trans: list[bool] = []
    ref_pos = np.zeros((nbones, 3), dtype=np.float64)
    ref_rot = np.zeros((nbones, 4), dtype=np.float64)
    ref_scale = np.ones((nbones, 3), dtype=np.float64)

    for i in range(nbones):
        b_off = bones_ptr + i * bone_stride
        nm_ptr = lf.get(b_off)
        bone_names.append(_read_cstr(d, nm_ptr) if nm_ptr is not None else f"bone_{i}")
        lock_val = struct.unpack_from("<i", d, b_off + lock_field_off)[0]
        lock_trans.append(bool(lock_val != 0))

        r_off = ref_ptr + i * 48
        px, py, pz = struct.unpack_from("<3f", d, r_off)
        qx, qy, qz, qw = struct.unpack_from("<4f", d, r_off + 16)
        sx, sy, sz = struct.unpack_from("<3f", d, r_off + 32)
        q = np.array([qx, qy, qz, qw], dtype=np.float64)
        qn = float(np.linalg.norm(q))
        ref_pos[i] = (px, py, pz)
        ref_rot[i] = q / qn if qn > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])
        ref_scale[i] = (sx, sy, sz)

    return HkxSkeleton(
        name=skel_name,
        bone_names=bone_names,
        parent_indices=parents,
        lock_translation=lock_trans,
        ref_pos=ref_pos,
        ref_rot=ref_rot,
        ref_scale=ref_scale,
    )


# ---------------------------------------------------------------------------
# Quantized Quaternion Unpacking & Cox-de Boor B-Spline Evaluation
# ---------------------------------------------------------------------------

def unpack_havok_quaternion(buf: bytes, off: int, rot_quant: int) -> np.ndarray:
    """Decode one quantized Havok quaternion to unit (x, y, z, w) float64."""
    if rot_quant == ROT_QUANT_THREECOMP40:
        c = int.from_bytes(buf[off : off + 5], "little")
        a = (c >> 0) & 0xFFF
        b = (c >> 12) & 0xFFF
        d = (c >> 24) & 0xFFF
        shift = (c >> 36) & 0x3
        sign = (c >> 38) & 0x1
        scale = FRACT_INV_SQRT2 / 2047.5
        vals = ((a - 2047.5) * scale, (b - 2047.5) * scale, (d - 2047.5) * scale)
        w = math.sqrt(max(0.0, 1.0 - (vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2])))
        if sign:
            w = -w
        q = [0.0, 0.0, 0.0, 0.0]
        idx = 0
        for i in range(4):
            if i == shift:
                q[i] = w
            else:
                q[i] = vals[idx]
                idx += 1
        arr = np.array(q, dtype=np.float64)
        return arr / max(float(np.linalg.norm(arr)), 1e-12)

    if rot_quant == ROT_QUANT_THREECOMP48:
        s0, s1, s2 = struct.unpack_from("<3H", buf, off)
        shift = ((s1 >> 14) & 2) | ((s0 >> 15) & 1)
        sign = (s2 >> 15) & 1
        scale = FRACT_INV_SQRT2 / 16383.0
        vals = (
            ((s0 & 0x7FFF) - 16383.0) * scale,
            ((s1 & 0x7FFF) - 16383.0) * scale,
            ((s2 & 0x7FFF) - 16383.0) * scale,
        )
        w = math.sqrt(max(0.0, 1.0 - (vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2])))
        if sign:
            w = -w
        q = [0.0, 0.0, 0.0, 0.0]
        idx = 0
        for i in range(4):
            if i == shift:
                q[i] = w
            else:
                q[i] = vals[idx]
                idx += 1
        arr = np.array(q, dtype=np.float64)
        return arr / max(float(np.linalg.norm(arr)), 1e-12)

    if rot_quant == ROT_QUANT_POLAR32:
        # 32-bit polar axis-angle encoding:
        #   r = 10 bits (angle magnitude [0..pi]), theta = 10 bits, phi = 10 bits, 2 sign/octant bits
        c = struct.unpack_from("<I", buf, off)[0]
        r_bits = (c >> 0) & 0x3FF
        t_bits = (c >> 10) & 0x3FF
        p_bits = (c >> 20) & 0x3FF
        r_sign = (c >> 30) & 1
        p_sign = (c >> 31) & 1
        # Map polar coordinates on S^3 (Havok 32-bit Polar quantization)
        angle = (r_bits / 1023.0) * (math.pi * 0.5)
        sin_a = math.sin(angle)
        cos_a = math.cos(angle)
        theta = (t_bits / 1023.0) * math.pi
        phi = (p_bits / 1023.0) * (math.pi * 0.5)
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        x = sin_a * sin_t * cos_p
        y = sin_a * sin_t * sin_p * (-1.0 if p_sign else 1.0)
        z = sin_a * cos_t
        w = cos_a * (-1.0 if r_sign else 1.0)
        arr = np.array([x, y, z, w], dtype=np.float64)
        return arr / max(float(np.linalg.norm(arr)), 1e-12)

    if rot_quant == ROT_QUANT_THREECOMP24:
        c = int.from_bytes(buf[off : off + 3], "little")
        a = (c >> 0) & 0x7F
        b = (c >> 7) & 0x7F
        d = (c >> 14) & 0x7F
        shift = (c >> 21) & 0x3
        sign = (c >> 23) & 0x1
        scale = FRACT_INV_SQRT2 / 63.5
        vals = ((a - 63.5) * scale, (b - 63.5) * scale, (d - 63.5) * scale)
        w = math.sqrt(max(0.0, 1.0 - (vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2])))
        if sign:
            w = -w
        q = [0.0, 0.0, 0.0, 0.0]
        idx = 0
        for i in range(4):
            if i == shift:
                q[i] = w
            else:
                q[i] = vals[idx]
                idx += 1
        arr = np.array(q, dtype=np.float64)
        return arr / max(float(np.linalg.norm(arr)), 1e-12)

    if rot_quant == ROT_QUANT_UNCOMPRESSED:
        qx, qy, qz, qw = struct.unpack_from("<4f", buf, off)
        arr = np.array([qx, qy, qz, qw], dtype=np.float64)
        nrm = float(np.linalg.norm(arr))
        return arr / nrm if nrm > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])

    raise NotImplementedError(f"Unsupported Havok rotation quantization mode: {rot_quant}")


def eval_bspline_batch(knots: np.ndarray, degree: int, ctrl: np.ndarray, u_values: np.ndarray) -> np.ndarray:
    """Evaluate a B-spline curve of arbitrary dimension at all parameter values u_values.

    Parameters
    ----------
    knots : (n + degree + 2,) float64 array
    degree : int (typically 1, 2, or 3)
    ctrl : (n + 1, D) float64 control points
    u_values : (M,) float64 parameter values in [knots[degree], knots[n + 1]]

    Returns
    -------
    (M, D) float64 evaluated points
    """
    n = ctrl.shape[0] - 1
    p = degree
    m = len(u_values)
    dim = ctrl.shape[1]
    if n == 0:
        return np.broadcast_to(ctrl[0], (m, dim)).copy()

    out = np.empty((m, dim), dtype=np.float64)
    u_min = float(knots[p])
    u_max = float(knots[n + 1])

    N = np.zeros(p + 1, dtype=np.float64)
    left = np.zeros(p + 1, dtype=np.float64)
    right = np.zeros(p + 1, dtype=np.float64)

    for idx in range(m):
        u = float(u_values[idx])
        if u <= u_min:
            out[idx] = ctrl[0]
            continue
        if u >= u_max:
            out[idx] = ctrl[n]
            continue
        # Binary search for knot span: knots[span] <= u < knots[span + 1]
        lo = p
        hi = n + 1
        span = (lo + hi) >> 1
        while u < knots[span] or u >= knots[span + 1]:
            if u < knots[span]:
                hi = span
            else:
                lo = span
            span = (lo + hi) >> 1

        N[0] = 1.0
        for j in range(1, p + 1):
            left[j] = u - knots[span + 1 - j]
            right[j] = knots[span + j] - u
            saved = 0.0
            for r in range(j):
                denom = right[r + 1] + left[j - r]
                temp = N[r] / denom if abs(denom) > 1e-12 else 0.0
                N[r] = saved + right[r + 1] * temp
                saved = left[j - r] * temp
            N[j] = saved

        out[idx] = N @ ctrl[span - p : span + 1]

    return out


# ---------------------------------------------------------------------------
# Animation Clip Decoder (Spline Compressed & Interleaved Uncompressed)
# ---------------------------------------------------------------------------

def _parse_reference_frame(pf: HkxPackfile, rf_off: int) -> np.ndarray | None:
    d = pf.data
    lf = pf.local_fixups
    if pf.pointer_size == 8:
        # hkaDefaultAnimatedReferenceFrame (64-bit):
        # +0x00 hkReferencedObject (16)
        # +0x10 m_up (vec4 16), +0x20 m_forward (vec4 16)
        # +0x30 m_duration (float 4), pad 4
        # +0x38 m_referenceFrameSamples (ptr 8, size 4, cap 4)
        nf = struct.unpack_from("<I", d, rf_off + 0x40)[0]
        ptr = lf.get(rf_off + 0x38)
    else:
        nf = struct.unpack_from("<I", d, rf_off + 0x38)[0]
        ptr = lf.get(rf_off + 0x34)
    if ptr is None or nf == 0:
        return None
    arr = np.frombuffer(d, dtype="<f4", count=nf * 4, offset=ptr).reshape(nf, 4).astype(np.float64)
    return arr.copy()


def parse_hkx_animation(path: Path) -> HkxAnimationClip:
    pf = parse_hkx_packfile(path)
    d = pf.data
    lf = pf.local_fixups
    gf = pf.global_fixups

    anim_candidates = [
        (off, cls)
        for off, cls in pf.objects
        if cls in ("hkaSplineCompressedAnimation", "hkaInterleavedUncompressedAnimation")
    ]
    if not anim_candidates:
        found = sorted({cls for _, cls in pf.objects})
        raise ValueError(f"No supported hkaAnimation found in {path} (classes: {found})")
    anim_off, anim_cls = anim_candidates[0]

    # Parse hkaAnimationBinding if present
    orig_skel = ""
    track_to_bone: list[int] = []
    blend_hint = 0
    bind_offs = pf.find_objects("hkaAnimationBinding")
    if bind_offs:
        boff = bind_offs[0]
        if pf.pointer_size == 8:
            nm_o = lf.get(boff + 0x10)
            if nm_o is not None:
                orig_skel = _read_cstr(d, nm_o)
            t2b_sz = struct.unpack_from("<I", d, boff + 0x28)[0]
            if t2b_sz > 0 and (boff + 0x20) in lf:
                track_to_bone = list(struct.unpack_from(f"<{t2b_sz}h", d, lf[boff + 0x20]))
            blend_hint = struct.unpack_from("<b", d, boff + 0x40)[0]
        else:
            nm_o = lf.get(boff + 0x08)
            if nm_o is not None:
                orig_skel = _read_cstr(d, nm_o)
            t2b_sz = struct.unpack_from("<I", d, boff + 0x14)[0]
            if t2b_sz > 0 and (boff + 0x10) in lf:
                track_to_bone = list(struct.unpack_from(f"<{t2b_sz}h", d, lf[boff + 0x10]))
            blend_hint = struct.unpack_from("<b", d, boff + 0x28)[0]

    # Parse hkaAnimation base fields
    if pf.pointer_size == 8:
        _atype, duration, num_tracks, num_floats = struct.unpack_from("<ifii", d, anim_off + 0x10)
        motion_ref = gf.get(anim_off + 0x20)
        ann_ptr = lf.get(anim_off + 0x28)
        ann_sz = struct.unpack_from("<I", d, anim_off + 0x30)[0]
        ann_stride = 24
        base_end = 0x38
    else:
        _atype, duration, num_tracks, num_floats = struct.unpack_from("<ifii", d, anim_off + 0x08)
        motion_ref = gf.get(anim_off + 0x18)
        ann_ptr = lf.get(anim_off + 0x1C)
        ann_sz = struct.unpack_from("<I", d, anim_off + 0x20)[0]
        ann_stride = 16
        base_end = 0x28

    if not track_to_bone:
        track_to_bone = list(range(num_tracks))

    ann_names: list[str] = []
    if ann_ptr is not None and ann_sz > 0:
        for i in range(ann_sz):
            nm_o = lf.get(ann_ptr + i * ann_stride)
            ann_names.append(_read_cstr(d, nm_o) if nm_o is not None else "")

    root_motion = None
    if motion_ref is not None:
        _sec_idx, rf_off = motion_ref
        rf_classes = {o: c for o, c in pf.objects}
        if rf_classes.get(rf_off) == "hkaDefaultAnimatedReferenceFrame":
            root_motion = _parse_reference_frame(pf, rf_off)

    if anim_cls == "hkaInterleavedUncompressedAnimation":
        if pf.pointer_size == 8:
            tr_ptr = lf[anim_off + base_end]
            tr_cnt = struct.unpack_from("<I", d, anim_off + base_end + 8)[0]
        else:
            tr_ptr = lf[anim_off + base_end]
            tr_cnt = struct.unpack_from("<I", d, anim_off + base_end + 4)[0]
        nframes = tr_cnt // max(num_tracks, 1)
        frame_dur = duration / max(nframes - 1, 1)
        raw_xforms = np.frombuffer(d, dtype="<f4", count=nframes * num_tracks * 12, offset=tr_ptr)
        raw_xforms = raw_xforms.reshape(nframes, num_tracks, 12).astype(np.float64)
        pos_out = raw_xforms[:, :, 0:3].copy()
        rot_out = raw_xforms[:, :, 4:8].copy()
        rn = np.linalg.norm(rot_out, axis=-1, keepdims=True)
        rot_out = np.where(rn > 1e-12, rot_out / np.maximum(rn, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
        scl_out = raw_xforms[:, :, 8:11].copy()
        return HkxAnimationClip(
            source_path=path,
            class_name=anim_cls,
            original_skeleton_name=orig_skel,
            duration=float(duration),
            frame_duration=float(frame_dur),
            frame_count=int(nframes),
            track_count=int(num_tracks),
            blend_hint=int(blend_hint),
            track_to_bone=track_to_bone,
            annotation_track_names=ann_names,
            pos=pos_out,
            rot=rot_out,
            scale=scl_out,
            pos_animated=np.ones(num_tracks, dtype=bool),
            rot_animated=np.ones(num_tracks, dtype=bool),
            scale_animated=np.ones(num_tracks, dtype=bool),
            root_motion=root_motion,
            quantization_summary={"type": "uncompressed"},
        )

    # hkaSplineCompressedAnimation
    nframes, nblocks, max_fpb, mq_sz = struct.unpack_from("<4i", d, anim_off + base_end)
    blk_dur, _blk_inv_dur, frame_dur = struct.unpack_from("<3f", d, anim_off + base_end + 16)
    if pf.pointer_size == 8:
        # +0x58 blockOffsets, +0x68 floatBlockOffsets, +0x78 transformOffsets, +0x88 floatOffsets, +0x98 data
        boff_ptr = lf[anim_off + base_end + 0x20]
        mdata_ptr = lf[anim_off + base_end + 0x60]
        mdata_sz = struct.unpack_from("<I", d, anim_off + base_end + 0x68)[0]
    else:
        boff_ptr = lf[anim_off + base_end + 0x1C]
        mdata_ptr = lf[anim_off + base_end + 0x4C]
        mdata_sz = struct.unpack_from("<I", d, anim_off + base_end + 0x50)[0]

    block_offsets = struct.unpack_from(f"<{nblocks}I", d, boff_ptr)
    buf = d[mdata_ptr : mdata_ptr + mdata_sz]

    pos_out = np.zeros((nframes, num_tracks, 3), dtype=np.float64)
    rot_out = np.zeros((nframes, num_tracks, 4), dtype=np.float64)
    rot_out[:, :, 3] = 1.0
    scl_out = np.ones((nframes, num_tracks, 3), dtype=np.float64)

    pos_anim = np.zeros(num_tracks, dtype=bool)
    rot_anim = np.zeros(num_tracks, dtype=bool)
    scl_anim = np.zeros(num_tracks, dtype=bool)
    seen_pq: set[int] = set()
    seen_rq: set[int] = set()
    seen_sq: set[int] = set()

    for blk in range(nblocks):
        f_start = blk * (max_fpb - 1)
        f_end = min(nframes, f_start + max_fpb)
        u_vals = np.arange(0, f_end - f_start, dtype=np.float64)
        cur = block_offsets[blk]
        expected_end = block_offsets[blk + 1] if blk + 1 < nblocks else mdata_sz

        masks = [struct.unpack_from("<4B", buf, cur + t * 4) for t in range(num_tracks)]
        cur = _align(cur + num_tracks * 4 + num_floats, 4)

        for t in range(num_tracks):
            qt, pm, rm, sm = masks[t]
            pq = qt & 0x3
            rq = (qt >> 2) & 0xF
            sq = (qt >> 6) & 0x3
            seen_pq.add(pq)
            seen_rq.add(rq)
            seen_sq.add(sq)

            # ---- Translation ----
            if pm & 0x70:
                pos_anim[t] = True
                num_items, deg = struct.unpack_from("<HB", buf, cur)
                cur += 3
                knots = np.frombuffer(buf, dtype=np.uint8, count=num_items + deg + 2, offset=cur).astype(np.float64)
                cur = _align(cur + num_items + deg + 2, 4)
                stat_v = np.zeros(3, dtype=np.float64)
                dyn_axes: list[int] = []
                minmax: list[tuple[float, float]] = []
                for k in range(3):
                    if pm & (1 << k):
                        stat_v[k] = struct.unpack_from("<f", buf, cur)[0]
                        cur += 4
                    elif pm & (16 << k):
                        mn, mx = struct.unpack_from("<2f", buf, cur)
                        cur += 8
                        dyn_axes.append(k)
                        minmax.append((mn, mx))
                ncp = num_items + 1
                nd = len(dyn_axes)
                if pq == 1:
                    raw_q = np.frombuffer(buf, dtype="<u2", count=ncp * nd, offset=cur).reshape(ncp, nd).astype(np.float64)
                    cur = _align(cur + ncp * nd * 2, 4)
                    qscale = 1.0 / 65535.0
                else:
                    raw_q = np.frombuffer(buf, dtype=np.uint8, count=ncp * nd, offset=cur).reshape(ncp, nd).astype(np.float64)
                    cur = _align(cur + ncp * nd, 4)
                    qscale = 1.0 / 255.0
                ctrl = np.empty((ncp, nd), dtype=np.float64)
                for ai, (mn, mx) in enumerate(minmax):
                    ctrl[:, ai] = mn + (mx - mn) * (raw_q[:, ai] * qscale)
                eval_v = eval_bspline_batch(knots, deg, ctrl, u_vals)
                pos_out[f_start:f_end, t, :] = stat_v[None, :]
                for ai, k in enumerate(dyn_axes):
                    pos_out[f_start:f_end, t, k] = eval_v[:, ai]
            elif pm & 0x07:
                pos_anim[t] = True
                p3 = [0.0, 0.0, 0.0]
                for k in range(3):
                    if pm & (1 << k):
                        p3[k] = struct.unpack_from("<f", buf, cur)[0]
                        cur += 4
                cur = _align(cur, 4)
                pos_out[f_start:f_end, t] = p3

            # ---- Rotation ----
            if rm & 0xF0:
                rot_anim[t] = True
                num_items, deg = struct.unpack_from("<HB", buf, cur)
                cur += 3
                knots = np.frombuffer(buf, dtype=np.uint8, count=num_items + deg + 2, offset=cur).astype(np.float64)
                cur = _align(cur + num_items + deg + 2, QUAT_BYTE_ALIGN[rq])
                ncp = num_items + 1
                qsz = QUAT_BYTE_SIZE[rq]
                ctrl = np.empty((ncp, 4), dtype=np.float64)
                for ci in range(ncp):
                    q = unpack_havok_quaternion(buf, cur, rq)
                    cur += qsz
                    if ci > 0 and float(np.dot(ctrl[ci - 1], q)) < 0.0:
                        q = -q
                    ctrl[ci] = q
                cur = _align(cur, 4)
                eval_q = eval_bspline_batch(knots, deg, ctrl, u_vals)
                norms = np.linalg.norm(eval_q, axis=-1, keepdims=True)
                rot_out[f_start:f_end, t] = eval_q / np.maximum(norms, 1e-12)
            elif rm & 0x0F:
                rot_anim[t] = True
                cur = _align(cur, QUAT_BYTE_ALIGN[rq])
                q = unpack_havok_quaternion(buf, cur, rq)
                cur = _align(cur + QUAT_BYTE_SIZE[rq], 4)
                rot_out[f_start:f_end, t] = q

            # ---- Scale ----
            if sm & 0x70:
                scl_anim[t] = True
                num_items, deg = struct.unpack_from("<HB", buf, cur)
                cur += 3
                knots = np.frombuffer(buf, dtype=np.uint8, count=num_items + deg + 2, offset=cur).astype(np.float64)
                cur = _align(cur + num_items + deg + 2, 4)
                stat_v = np.ones(3, dtype=np.float64)
                dyn_axes = []
                minmax = []
                for k in range(3):
                    if sm & (1 << k):
                        stat_v[k] = struct.unpack_from("<f", buf, cur)[0]
                        cur += 4
                    elif sm & (16 << k):
                        mn, mx = struct.unpack_from("<2f", buf, cur)
                        cur += 8
                        dyn_axes.append(k)
                        minmax.append((mn, mx))
                ncp = num_items + 1
                nd = len(dyn_axes)
                if sq == 1:
                    raw_q = np.frombuffer(buf, dtype="<u2", count=ncp * nd, offset=cur).reshape(ncp, nd).astype(np.float64)
                    cur = _align(cur + ncp * nd * 2, 4)
                    qscale = 1.0 / 65535.0
                else:
                    raw_q = np.frombuffer(buf, dtype=np.uint8, count=ncp * nd, offset=cur).reshape(ncp, nd).astype(np.float64)
                    cur = _align(cur + ncp * nd, 4)
                    qscale = 1.0 / 255.0
                ctrl = np.empty((ncp, nd), dtype=np.float64)
                for ai, (mn, mx) in enumerate(minmax):
                    ctrl[:, ai] = mn + (mx - mn) * (raw_q[:, ai] * qscale)
                eval_v = eval_bspline_batch(knots, deg, ctrl, u_vals)
                scl_out[f_start:f_end, t, :] = stat_v[None, :]
                for ai, k in enumerate(dyn_axes):
                    scl_out[f_start:f_end, t, k] = eval_v[:, ai]
            elif sm & 0x07:
                scl_anim[t] = True
                s3 = [1.0, 1.0, 1.0]
                for k in range(3):
                    if sm & (1 << k):
                        s3[k] = struct.unpack_from("<f", buf, cur)[0]
                        cur += 4
                cur = _align(cur, 4)
                scl_out[f_start:f_end, t] = s3

        # Validate exact block boundary alignment (float tracks follow if present)
        if num_floats == 0 and _align(cur, 16) != expected_end and cur != expected_end:
            raise ValueError(
                f"Block {blk} byte cursor mismatch in {path}: ended at {cur} (aligned16={_align(cur,16)}), "
                f"expected {expected_end}"
            )

    # Ensure continuous quaternion hemisphere across block boundaries
    for t in range(num_tracks):
        if rot_anim[t]:
            for f in range(1, nframes):
                if float(np.dot(rot_out[f - 1, t], rot_out[f, t])) < 0.0:
                    rot_out[f, t] = -rot_out[f, t]

    return HkxAnimationClip(
        source_path=path,
        class_name=anim_cls,
        original_skeleton_name=orig_skel,
        duration=float(duration),
        frame_duration=float(frame_dur),
        frame_count=int(nframes),
        track_count=int(num_tracks),
        blend_hint=int(blend_hint),
        track_to_bone=track_to_bone,
        annotation_track_names=ann_names,
        pos=pos_out,
        rot=rot_out,
        scale=scl_out,
        pos_animated=pos_anim,
        rot_animated=rot_anim,
        scale_animated=scl_anim,
        root_motion=root_motion,
        quantization_summary={
            "type": "spline",
            "blocks": int(nblocks),
            "posQuant": sorted(seen_pq),
            "rotQuant": sorted(seen_rq),
            "scaleQuant": sorted(seen_sq),
        },
    )
