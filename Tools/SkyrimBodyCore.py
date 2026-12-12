#!/usr/bin/env python3
"""
SkyrimBodyCore.py — Canonical Skyrim SE body, skeleton, skinning, BodySlide
(.osp/.osd/.xml), RaceMenu TRIP (.tri), and BSA archive parsing library for
Metallic's character & wardrobe fitting pipeline.

Coordinate System Contract (Canonical Metric Space):
  Skyrim SE space : (X = right/left, Y = forward, Z = up), ~77.6 units/m
  Metallic glTF   : (-X, +Z, +Y), proper right-handed rotation (det = +1)
  Ground plane    : Y = 0.0 m at foot soles (ground_z_sky)
  Facing          : +Z forward, +Y up, +X character-left (viewer-right)
"""

from __future__ import annotations

import json
import struct
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Default realistic female metric scale: 131.95 Skyrim units / 77.6 ~= 1.700 m
DEFAULT_SKYRIM_UNITS_PER_METER = 77.6
DEFAULT_SKYRIM_TO_METERS = 1.0 / DEFAULT_SKYRIM_UNITS_PER_METER

# Proper right-handed rotation matrix: Skyrim (X, Y, Z) -> glTF (-X, Z, Y), det = +1
R_SKY_TO_GLTF = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Canonical Metric Coordinate Space
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CanonicalMetricSpace:
    """Shared deterministic transform between Skyrim SE units and Metallic meters."""

    skyrim_to_meters: float = DEFAULT_SKYRIM_TO_METERS
    ground_z_sky: float = -0.33
    root_xy_sky: tuple[float, float] = (0.0, 0.0)

    def pos_to_gltf(self, v_sky: np.ndarray) -> np.ndarray:
        """Transform Skyrim (N, 3) positions into Metallic metric glTF space."""
        v = np.asarray(v_sky, dtype=np.float64)
        s = float(self.skyrim_to_meters)
        out = np.empty_like(v, dtype=np.float32)
        out[..., 0] = -(v[..., 0] - self.root_xy_sky[0]) * s
        out[..., 1] = (v[..., 2] - self.ground_z_sky) * s
        out[..., 2] = (v[..., 1] - self.root_xy_sky[1]) * s
        return out

    def delta_to_gltf(self, dv_sky: np.ndarray) -> np.ndarray:
        """Transform Skyrim (N, 3) position deltas (morphs) into Metallic meters."""
        dv = np.asarray(dv_sky, dtype=np.float64)
        s = float(self.skyrim_to_meters)
        out = np.empty_like(dv, dtype=np.float32)
        out[..., 0] = -dv[..., 0] * s
        out[..., 1] = dv[..., 2] * s
        out[..., 2] = dv[..., 1] * s
        return out

    def dir_to_gltf(self, n_sky: np.ndarray) -> np.ndarray:
        """Transform Skyrim (N, 3) unit directions/normals into Metallic glTF space."""
        n = np.asarray(n_sky, dtype=np.float64)
        out = np.empty_like(n, dtype=np.float32)
        out[..., 0] = -n[..., 0]
        out[..., 1] = n[..., 2]
        out[..., 2] = n[..., 1]
        lens = np.linalg.norm(out, axis=-1, keepdims=True)
        return (out / np.maximum(lens, 1e-8)).astype(np.float32)

    def mat_sky_to_gltf(self, rot_sky: np.ndarray, trans_sky: np.ndarray, scale: float = 1.0, is_world: bool = False) -> np.ndarray:
        """Convert a Skyrim (R(3,3), t(3,), s) transform to a 4x4 row-major glTF metric matrix."""
        r_g = R_SKY_TO_GLTF @ np.asarray(rot_sky, dtype=np.float64) @ R_SKY_TO_GLTF.T
        t = np.asarray(trans_sky, dtype=np.float64)
        if is_world:
            t_g = np.array(
                [
                    -(t[0] - self.root_xy_sky[0]) * self.skyrim_to_meters,
                    (t[2] - self.ground_z_sky) * self.skyrim_to_meters,
                    (t[1] - self.root_xy_sky[1]) * self.skyrim_to_meters,
                ],
                dtype=np.float64,
            )
        else:
            t_g = (R_SKY_TO_GLTF @ t) * self.skyrim_to_meters
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = r_g * float(scale)
        m[:3, 3] = t_g
        return m

    def to_dict(self) -> dict[str, Any]:
        return {
            "skyrimToMeters": float(self.skyrim_to_meters),
            "skyrimUnitsPerMeter": float(1.0 / self.skyrim_to_meters),
            "groundZSky": float(self.ground_z_sky),
            "rootXYSky": [float(self.root_xy_sky[0]), float(self.root_xy_sky[1])],
            "axisMap": "gltf = (-sky.x, sky.z - groundZ, sky.y) * skyrimToMeters",
            "upAxis": "+Y",
            "forwardAxis": "+Z",
            "handedness": "right-handed",
        }


# ---------------------------------------------------------------------------
# Skyrim SE NIF Binary Parser (Geometry + Full Skinning + Partitions + Extras)
# ---------------------------------------------------------------------------

# Standard Skyrim BSDismemberSkinInstance body part IDs
SBP_BODY_PART_NAMES: dict[int, str] = {
    30: "SBP_30_HEAD",
    31: "SBP_31_HAIR",
    32: "SBP_32_BODY",
    33: "SBP_33_HANDS",
    34: "SBP_34_FOREARMS",
    35: "SBP_35_AMULET",
    36: "SBP_36_RING",
    37: "SBP_37_FEET",
    38: "SBP_38_CALVES",
    39: "SBP_39_SHIELD",
    40: "SBP_40_TAIL",
    41: "SBP_41_LONGHAIR",
    42: "SBP_42_CIRCLET",
    43: "SBP_43_EARS",
    44: "SBP_44_DRAGON_BLOODHEAD_OR_MOD_MOUTH",
    45: "SBP_45_MOD_NECK",
    46: "SBP_46_MOD_CHEST_PRIMARY",
    47: "SBP_47_MOD_BACK",
    48: "SBP_48_MOD_MISC1",
    49: "SBP_49_MOD_PELVIS_PRIMARY",
    52: "SBP_52_MOD_PELVIS_SECONDARY",
    53: "SBP_53_MOD_LEG_RIGHT",
    54: "SBP_54_MOD_LEG_LEFT",
    55: "SBP_55_MOD_FACE_JEWELRY",
    56: "SBP_56_MOD_CHEST_SECONDARY",
    57: "SBP_57_MOD_SHOULDER",
    58: "SBP_58_MOD_ARM_LEFT",
    59: "SBP_59_MOD_ARM_RIGHT",
    60: "SBP_60_MOD_MISC2",
    130: "SBP_130_HEAD",
    131: "SBP_131_HAIR",
    141: "SBP_141_LONGHAIR",
    142: "SBP_142_CIRCLET",
    143: "SBP_143_EARS",
}


@dataclass
class NifShaderInfo:
    shader_type: int = 0
    flags1: int = 0
    flags2: int = 0
    uv_offset: tuple[float, float] = (0.0, 0.0)
    uv_scale: tuple[float, float] = (1.0, 1.0)
    emissive_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    emissive_mult: float = 0.0
    alpha: float = 1.0
    glossiness: float = 32.0
    specular_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    specular_strength: float = 1.0
    textures: list[str] = field(default_factory=list)
    double_sided: bool = False
    has_env_map: bool = False
    has_alpha_prop: bool = False
    alpha_flags: int = 0
    alpha_threshold: int = 128


@dataclass
class NifRichShape:
    name: str
    block_index: int
    verts: np.ndarray              # (V, 3) float32 Skyrim space
    uvs: np.ndarray                # (V, 2) float32
    normals: np.ndarray            # (V, 3) float32
    tris: np.ndarray               # (T, 3) uint32
    shader: NifShaderInfo
    # Full skinning
    bone_names: list[str] = field(default_factory=list)
    bone_inv_bind: list[tuple[np.ndarray, np.ndarray, float]] = field(default_factory=list)
    overall_skin_transform: tuple[np.ndarray, np.ndarray, float] = field(
        default_factory=lambda: (np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), 1.0)
    )
    skin_joints: np.ndarray | None = None    # (V, 4) uint16 local index into bone_names
    skin_weights: np.ndarray | None = None   # (V, 4) float32 normalized weights
    dismember_partitions: list[tuple[int, int]] = field(default_factory=list)  # [(flags, body_part_id)]
    tri_body_parts: np.ndarray | None = None  # (T,) uint16 body part ID per triangle
    # Shape-level and file-level extra data (e.g. HH_Offset, HDT XML paths)
    extra_floats: dict[str, float] = field(default_factory=dict)
    extra_strings: dict[str, str] = field(default_factory=dict)

    @property
    def textures(self) -> list[str]:
        return self.shader.textures

    @property
    def has_alpha(self) -> bool:
        return self.shader.has_alpha_prop


def parse_nif_header(path: Path):
    b = path.read_bytes()
    nl = b.find(b"\n")
    if nl < 0:
        raise ValueError(f"Not a valid NIF file: {path}")
    pos = nl + 1
    ver, _endian, user_ver, num_blocks, user_ver2 = struct.unpack_from("<IBIII", b, pos)
    pos += 17
    for _ in range(3):
        pos += 1 + b[pos]
    num_types = struct.unpack_from("<H", b, pos)[0]
    pos += 2
    types: list[str] = []
    for _ in range(num_types):
        slen = struct.unpack_from("<I", b, pos)[0]
        pos += 4
        types.append(b[pos : pos + slen].decode("ascii", errors="replace"))
        pos += slen
    block_type_idx = struct.unpack_from(f"<{num_blocks}H", b, pos)
    pos += 2 * num_blocks
    block_sizes = struct.unpack_from(f"<{num_blocks}I", b, pos)
    pos += 4 * num_blocks
    num_strings, _max_str = struct.unpack_from("<II", b, pos)
    pos += 8
    strings: list[str] = []
    for _ in range(num_strings):
        slen = struct.unpack_from("<I", b, pos)[0]
        pos += 4
        strings.append(b[pos : pos + slen].decode("ascii", errors="replace"))
        pos += slen
    num_groups = struct.unpack_from("<I", b, pos)[0]
    pos += 4 + 4 * num_groups

    blocks: list[tuple[int, str, int, int]] = []
    cur = pos
    for i in range(num_blocks):
        blocks.append((i, types[block_type_idx[i]], cur, block_sizes[i]))
        cur += block_sizes[i]
    return b, ver, user_ver, user_ver2, strings, blocks


def _get_str(strings: list[str], idx: int, fallback: str = "") -> str:
    return strings[idx] if 0 <= idx < len(strings) else fallback


def decode_bs_vertex_buffer_full(buf: bytes, nverts: int, vf: int):
    """Decode BSTriShape / NiSkinPartition vertex buffer including optional skin weights."""
    vsize = (vf & 0xF) * 4
    uv_off = ((vf >> 8) & 0xF) * 4
    nrm_off = ((vf >> 16) & 0xF) * 4
    skin_off = ((vf >> 28) & 0xF) * 4
    flags = (vf >> 44) & 0x3FF

    has_vertex = bool(flags & 0x01)
    has_uvs = bool(flags & 0x02)
    has_normals = bool(flags & 0x08)
    has_skinned = bool(flags & 0x40)
    full_prec = bool(flags & 0x200) or (has_vertex and has_uvs and uv_off == 16)

    verts = np.zeros((nverts, 3), dtype=np.float32)
    uvs = np.zeros((nverts, 2), dtype=np.float32)
    normals = np.zeros((nverts, 3), dtype=np.float32)
    skin_weights = None
    skin_indices = None

    if nverts == 0 or vsize == 0:
        return verts, uvs, normals, skin_weights, skin_indices

    raw = np.frombuffer(buf[: nverts * vsize], dtype=np.uint8).reshape(nverts, vsize)
    if has_vertex:
        if full_prec:
            verts = raw[:, 0:12].copy().view(np.float32).reshape(nverts, 3)
        else:
            verts = raw[:, 0:6].copy().view(np.float16).astype(np.float32).reshape(nverts, 3)
    if has_uvs and uv_off + 4 <= vsize:
        uvs = raw[:, uv_off : uv_off + 4].copy().view(np.float16).astype(np.float32).reshape(nverts, 2)
    if has_normals and nrm_off + 3 <= vsize:
        normals = raw[:, nrm_off : nrm_off + 3].astype(np.float32) / 255.0 * 2.0 - 1.0
    if has_skinned and skin_off > 0 and skin_off + 12 <= vsize:
        skin_weights = raw[:, skin_off : skin_off + 8].copy().view(np.float16).astype(np.float32).reshape(nverts, 4)
        skin_indices = raw[:, skin_off + 8 : skin_off + 12].copy().astype(np.uint16)
    return verts, uvs, normals, skin_weights, skin_indices


def _parse_extra_data_blocks(b: bytes, strings: list[str], blocks, refs: tuple[int, ...]) -> tuple[dict[str, float], dict[str, str]]:
    floats: dict[str, float] = {}
    strs: dict[str, str] = {}
    for ref in refs:
        if ref < 0 or ref >= len(blocks):
            continue
        _, t, cur, sz = blocks[ref]
        if t == "NiFloatExtraData" and sz >= 8:
            nidx, val = struct.unpack_from("<if", b, cur)
            floats[_get_str(strings, nidx, f"float_{ref}")] = float(val)
        elif t == "NiStringExtraData" and sz >= 8:
            nidx, sidx = struct.unpack_from("<ii", b, cur)
            strs[_get_str(strings, nidx, f"str_{ref}")] = _get_str(strings, sidx, "")
    return floats, strs


def _parse_shader_info(b: bytes, blocks, shader_ref: int, alpha_ref: int) -> NifShaderInfo:
    info = NifShaderInfo()
    if 0 <= alpha_ref < len(blocks):
        _, at, acur, asz = blocks[alpha_ref]
        if at == "NiAlphaProperty" and asz >= 15:
            p = acur + 4  # name_idx
            nextra = struct.unpack_from("<I", b, p)[0]
            p += 4 + 4 * nextra
            p += 4  # controller
            if p + 3 <= acur + asz:
                aflags, athresh = struct.unpack_from("<HB", b, p)
                info.has_alpha_prop = True
                info.alpha_flags = int(aflags)
                info.alpha_threshold = int(athresh)

    if shader_ref < 0 or shader_ref >= len(blocks):
        return info
    _, stype, scur, ssz = blocks[shader_ref]
    if stype != "BSLightingShaderProperty":
        return info

    p = scur
    shader_type, _name_idx, num_extra = struct.unpack_from("<IiI", b, p)
    p += 12 + 4 * num_extra
    _ctrl, flags1, flags2 = struct.unpack_from("<iII", b, p)
    p += 12
    uv_ox, uv_oy, uv_sx, uv_sy, texset_ref = struct.unpack_from("<4fi", b, p)
    p += 20

    info.shader_type = int(shader_type)
    info.flags1 = int(flags1)
    info.flags2 = int(flags2)
    info.uv_offset = (float(uv_ox), float(uv_oy))
    info.uv_scale = (float(uv_sx), float(uv_sy))
    info.double_sided = bool(flags2 & (1 << 4))       # SLSF2_Double_Sided
    info.has_env_map = bool(flags1 & (1 << 7))        # SLSF1_Environment_Mapping

    if p + 40 <= scur + ssz:
        er, eg, eb, emult = struct.unpack_from("<4f", b, p)
        p += 16
        _clamp, alpha, _refract, gloss = struct.unpack_from("<I3f", b, p)
        p += 16
        sr, sg, sb, sstr = struct.unpack_from("<4f", b, p)
        info.emissive_color = (float(er), float(eg), float(eb))
        info.emissive_mult = float(emult)
        info.alpha = float(alpha)
        info.glossiness = float(gloss)
        info.specular_color = (float(sr), float(sg), float(sb))
        info.specular_strength = float(sstr)

    if 0 <= texset_ref < len(blocks):
        _, ttype, tcur, _tsz = blocks[texset_ref]
        if ttype == "BSShaderTextureSet":
            nt = struct.unpack_from("<I", b, tcur)[0]
            tp = tcur + 4
            out: list[str] = []
            for _ in range(nt):
                sl = struct.unpack_from("<I", b, tp)[0]
                tp += 4
                s = b[tp : tp + sl].decode("ascii", errors="replace").strip("\x00 ")
                tp += sl
                out.append(s)
            info.textures = out
    return info


def _parse_skin_instance(b: bytes, strings: list[str], blocks, skin_ref: int):
    """Parse NiSkinInstance / BSDismemberSkinInstance."""
    if skin_ref < 0 or skin_ref >= len(blocks):
        return None
    _, stype, scur, _ssz = blocks[skin_ref]
    if stype not in ("NiSkinInstance", "BSDismemberSkinInstance"):
        return None
    data_ref, part_ref, skel_ref, nb = struct.unpack_from("<iiiI", b, scur)
    p = scur + 16
    bone_refs = struct.unpack_from(f"<{nb}i", b, p)
    p += 4 * nb
    bone_names: list[str] = []
    for br in bone_refs:
        if 0 <= br < len(blocks):
            bcur = blocks[br][2]
            nidx = struct.unpack_from("<i", b, bcur)[0]
            bone_names.append(_get_str(strings, nidx, f"Bone_{br}"))
        else:
            bone_names.append(f"Bone_{br}")

    dismember_parts: list[tuple[int, int]] = []
    if stype == "BSDismemberSkinInstance":
        nparts = struct.unpack_from("<I", b, p)[0]
        p += 4
        for _ in range(nparts):
            pflags, bpart = struct.unpack_from("<HH", b, p)
            p += 4
            dismember_parts.append((int(pflags), int(bpart)))
    return data_ref, part_ref, skel_ref, bone_names, dismember_parts


def _parse_skin_data_full(b: bytes, cur: int, nverts: int):
    """Parse NiSkinData overall transform, per-bone inverse binds, and top-4 vertex weights."""
    p = cur
    o_rot = np.array(struct.unpack_from("<9f", b, p), dtype=np.float32).reshape(3, 3)
    p += 36
    o_tr = np.array(struct.unpack_from("<3f", b, p), dtype=np.float32)
    p += 12
    o_sc = float(struct.unpack_from("<f", b, p)[0])
    p += 4
    nb, has_vw = struct.unpack_from("<IB", b, p)
    p += 5

    inv_binds: list[tuple[np.ndarray, np.ndarray, float]] = []
    # Collect up to 8 influences per vertex then keep normalized top-4
    joints_out = np.zeros((nverts, 4), dtype=np.uint16)
    weights_out = np.zeros((nverts, 4), dtype=np.float32)
    per_vert_lists: list[list[tuple[int, float]]] | None = [[] for _ in range(nverts)] if (has_vw and nverts > 0) else None

    for bi in range(nb):
        rot = np.array(struct.unpack_from("<9f", b, p), dtype=np.float32).reshape(3, 3)
        p += 36
        t = np.array(struct.unpack_from("<3f", b, p), dtype=np.float32)
        p += 12
        s = float(struct.unpack_from("<f", b, p)[0])
        p += 4
        p += 16  # bounding sphere
        nv = struct.unpack_from("<H", b, p)[0]
        p += 2
        if has_vw:
            if nv > 0 and per_vert_lists is not None:
                vw_dtype = np.dtype([("idx", "<u2"), ("w", "<f4")])
                arr = np.frombuffer(b[p : p + nv * 6], dtype=vw_dtype)
                idxs = arr["idx"]
                ws = arr["w"]
                for vi, wv in zip(idxs.tolist(), ws.tolist()):
                    if 0 <= vi < nverts and wv > 1e-6:
                        per_vert_lists[vi].append((bi, wv))
            p += nv * 6
        inv_binds.append((rot, t, s))

    has_populated_weights = False
    if per_vert_lists is not None:
        for vi, lst in enumerate(per_vert_lists):
            if not lst:
                continue
            has_populated_weights = True
            if len(lst) > 4:
                lst.sort(key=lambda item: item[1], reverse=True)
                lst = lst[:4]
            wsum = sum(w for _, w in lst)
            inv_sum = 1.0 / wsum if wsum > 1e-8 else 0.0
            for slot, (bi, wv) in enumerate(lst):
                joints_out[vi, slot] = bi
                weights_out[vi, slot] = wv * inv_sum

    return (o_rot, o_tr, o_sc), inv_binds, (joints_out if has_populated_weights else None), (weights_out if has_populated_weights else None)


def _parse_skin_partition_full(b: bytes, cur: int, sz: int, dismember_parts: list[tuple[int, int]]):
    """Parse NiSkinPartition geometry, per-triangle body part IDs, and fallback partition weights."""
    sp = cur
    num_parts, p_dsize, p_vsize, p_vf = struct.unpack_from("<IIIQ", b, sp)
    sp += 20
    pv_count = p_dsize // p_vsize if p_vsize > 0 else 0
    verts, uvs, normals, vbuf_w, vbuf_bi = decode_bs_vertex_buffer_full(b[sp : sp + p_dsize], pv_count, p_vf)
    sp += p_dsize

    all_tris: list[np.ndarray] = []
    all_tri_bp: list[np.ndarray] = []
    fallback_joints = np.zeros((pv_count, 4), dtype=np.uint16)
    fallback_weights = np.zeros((pv_count, 4), dtype=np.float32)
    have_fallback = False

    for pk in range(num_parts):
        p_nv, p_nt, p_nb, p_ns, p_nbpv = struct.unpack_from("<5H", b, sp)
        sp += 10
        part_bones = np.frombuffer(b[sp : sp + 2 * p_nb], dtype=np.uint16).copy()
        sp += 2 * p_nb
        has_vmap = b[sp]
        sp += 1
        vmap = None
        if has_vmap:
            vmap = np.frombuffer(b[sp : sp + 2 * p_nv], dtype=np.uint16).copy()
            sp += 2 * p_nv
        has_vw = b[sp]
        sp += 1
        p_vw = None
        if has_vw:
            p_vw = np.frombuffer(b[sp : sp + 4 * p_nv * p_nbpv], dtype=np.float32).reshape(p_nv, p_nbpv).copy()
            sp += 4 * p_nv * p_nbpv
        strip_lens = struct.unpack_from(f"<{p_ns}H", b, sp)
        sp += 2 * p_ns
        has_faces = b[sp]
        sp += 1
        if has_faces:
            if p_ns == 0:
                sp += 6 * p_nt
            else:
                for sl in strip_lens:
                    sp += 2 * sl
        has_bi = b[sp]
        sp += 1
        p_bi = None
        if has_bi:
            p_bi = np.frombuffer(b[sp : sp + p_nv * p_nbpv], dtype=np.uint8).reshape(p_nv, p_nbpv).copy()
            sp += p_nv * p_nbpv
        _unk_short, _part_vf = struct.unpack_from("<HQ", b, sp)
        sp += 10
        true_tris = np.frombuffer(b[sp : sp + 6 * p_nt], dtype=np.uint16).reshape(p_nt, 3).astype(np.uint32)
        sp += 6 * p_nt

        bp_id = dismember_parts[pk][1] if pk < len(dismember_parts) else 32
        all_tris.append(true_tris)
        all_tri_bp.append(np.full(p_nt, bp_id, dtype=np.uint16))

        if vmap is not None and p_vw is not None and p_bi is not None and len(part_bones) > 0:
            k_slots = min(4, p_nbpv)
            mapped_bi = part_bones[np.clip(p_bi[:, :k_slots], 0, len(part_bones) - 1)]
            w = p_vw[:, :k_slots]
            wsum = np.sum(w, axis=1, keepdims=True)
            w = np.where(wsum > 1e-8, w / np.maximum(wsum, 1e-8), 0.0)
            fallback_joints[vmap, :k_slots] = mapped_bi
            fallback_weights[vmap, :k_slots] = w
            have_fallback = True
        elif vbuf_w is not None and vbuf_bi is not None and vmap is not None and len(part_bones) > 0:
            mapped_bi = part_bones[np.clip(vbuf_bi[vmap], 0, len(part_bones) - 1)]
            w = vbuf_w[vmap]
            wsum = np.sum(w, axis=1, keepdims=True)
            w = np.where(wsum > 1e-8, w / np.maximum(wsum, 1e-8), 0.0)
            fallback_joints[vmap] = mapped_bi
            fallback_weights[vmap] = w
            have_fallback = True

    if sp != cur + sz:
        raise ValueError(f"NiSkinPartition size mismatch: parsed {sp - cur} vs {sz}")

    tris = np.concatenate(all_tris, axis=0) if all_tris else np.zeros((0, 3), dtype=np.uint32)
    tri_bp = np.concatenate(all_tri_bp, axis=0) if all_tri_bp else np.zeros(0, dtype=np.uint16)
    return verts, uvs, normals, tris, tri_bp, (fallback_joints if have_fallback else None), (fallback_weights if have_fallback else None)


def parse_nif_full(path: Path) -> tuple[list[NifRichShape], dict[str, float], dict[str, str]]:
    """
    Parse all BSTriShape / BSDynamicTriShape geometries from a Skyrim SE NIF,
    preserving full vertex skinning (bones, inverse binds, top-4 weights),
    BSDismemberSkinInstance body-part partitions, shader metadata, and ExtraData.
    """
    b, _ver, _uv, _uv2, strings, blocks = parse_nif_header(path)

    # Collect file-level ExtraData (e.g. HH_Offset on root NiNode or any extra block)
    file_floats: dict[str, float] = {}
    file_strings: dict[str, str] = {}
    for bi, bt, cur, sz in blocks:
        if bt == "NiFloatExtraData" and sz >= 8:
            nidx, val = struct.unpack_from("<if", b, cur)
            file_floats[_get_str(strings, nidx, f"float_{bi}")] = float(val)
        elif bt == "NiStringExtraData" and sz >= 8:
            nidx, sidx = struct.unpack_from("<ii", b, cur)
            file_strings[_get_str(strings, nidx, f"str_{bi}")] = _get_str(strings, sidx, "")

    shapes: list[NifRichShape] = []
    for i, t, cur, sz in blocks:
        if t not in ("BSDynamicTriShape", "BSTriShape"):
            continue
        p = cur
        name_idx = struct.unpack_from("<i", b, p)[0]
        p += 4
        name = _get_str(strings, name_idx, f"Shape_{i}")
        num_extra = struct.unpack_from("<I", b, p)[0]
        p += 4
        extra_refs = struct.unpack_from(f"<{num_extra}i", b, p) if num_extra > 0 else ()
        p += 4 * num_extra
        shape_floats, shape_strings = _parse_extra_data_blocks(b, strings, blocks, extra_refs)
        p += 8  # ctrl + flags
        trans = np.array(struct.unpack_from("<3f", b, p), dtype=np.float32)
        p += 12
        rot = np.array(struct.unpack_from("<9f", b, p), dtype=np.float32).reshape(3, 3)
        p += 36
        scale = float(struct.unpack_from("<f", b, p)[0])
        p += 4
        p += 4 + 16  # collision + bounding sphere
        skin_ref, shader_ref, alpha_ref = struct.unpack_from("<3i", b, p)
        p += 12
        vf = struct.unpack_from("<Q", b, p)[0]
        p += 8
        ntris, nverts, dsize = struct.unpack_from("<HHI", b, p)
        p += 8

        dyn_verts = None
        if t == "BSDynamicTriShape":
            dyn_off = cur + sz - nverts * 16 - 4
            dyn_sz = struct.unpack_from("<I", b, dyn_off)[0]
            if dyn_sz == nverts * 16:
                dyn_verts = np.frombuffer(
                    b[dyn_off + 4 : dyn_off + 4 + dyn_sz], dtype=np.float32
                ).reshape(nverts, 4)[:, :3].copy()

        bone_names: list[str] = []
        bone_inv_bind: list[tuple[np.ndarray, np.ndarray, float]] = []
        overall_skin = (np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), 1.0)
        dismember_parts: list[tuple[int, int]] = []
        skin_joints: np.ndarray | None = None
        skin_weights: np.ndarray | None = None
        tri_body_parts: np.ndarray | None = None

        skin_inst = _parse_skin_instance(b, strings, blocks, skin_ref)
        if skin_inst is not None:
            data_ref, part_ref, _skel_ref, bone_names, dismember_parts = skin_inst
        else:
            data_ref = part_ref = -1

        if dsize > 0:
            verts, uvs, normals, _vw, _vbi = decode_bs_vertex_buffer_full(b[p : p + dsize], nverts, vf)
            p += dsize
            tris = np.frombuffer(b[p : p + 6 * ntris], dtype=np.uint16).reshape(ntris, 3).astype(np.uint32)
            tri_body_parts = np.full(len(tris), 32, dtype=np.uint16)
            if 0 <= data_ref < len(blocks) and blocks[data_ref][1] == "NiSkinData":
                overall_skin, bone_inv_bind, skin_joints, skin_weights = _parse_skin_data_full(
                    b, blocks[data_ref][2], len(verts)
                )
        elif 0 <= part_ref < len(blocks) and blocks[part_ref][1] == "NiSkinPartition":
            _, _, pcur, psz = blocks[part_ref]
            verts, uvs, normals, tris, tri_body_parts, fb_j, fb_w = _parse_skin_partition_full(
                b, pcur, psz, dismember_parts
            )
            if 0 <= data_ref < len(blocks) and blocks[data_ref][1] == "NiSkinData":
                overall_skin, bone_inv_bind, skin_joints, skin_weights = _parse_skin_data_full(
                    b, blocks[data_ref][2], len(verts)
                )
            if skin_joints is None and fb_j is not None:
                skin_joints, skin_weights = fb_j, fb_w
        else:
            continue

        if dyn_verts is not None and len(dyn_verts) == len(verts):
            final_v = dyn_verts
        else:
            final_v = (verts @ rot.T) * scale + trans

        shader_info = _parse_shader_info(b, blocks, shader_ref, alpha_ref)
        shapes.append(
            NifRichShape(
                name=name,
                block_index=i,
                verts=final_v.astype(np.float32),
                uvs=uvs.astype(np.float32),
                normals=normals.astype(np.float32),
                tris=tris,
                shader=shader_info,
                bone_names=bone_names,
                bone_inv_bind=bone_inv_bind,
                overall_skin_transform=overall_skin,
                skin_joints=skin_joints,
                skin_weights=skin_weights,
                dismember_partitions=dismember_parts,
                tri_body_parts=tri_body_parts,
                extra_floats=shape_floats,
                extra_strings=shape_strings,
            )
        )
    return shapes, file_floats, file_strings


# ---------------------------------------------------------------------------
# XPMSSE Skeleton Parser (skeleton_female.nif -> Canonical Metric Skeleton)
# ---------------------------------------------------------------------------

@dataclass
class SkeletonBone:
    index: int
    name: str
    parent_index: int
    category: str
    local_matrix: np.ndarray     # (4, 4) float64 metric glTF space
    world_matrix: np.ndarray     # (4, 4) float64 metric glTF space
    inv_bind_matrix: np.ndarray  # (4, 4) float64 metric glTF space
    skyrim_world_pos: np.ndarray # (3,) float64 Skyrim units


def classify_xpmsse_bone(name: str) -> str:
    nl = name.lower()
    if nl.startswith("cme "):
        return "AuxPivot"
    if any(k in nl for k in ("weapon", "quiver", "shield", "bow", "dagger", "axe", "mace", "sword", "staff", "magic", "bolt")):
        return "WeaponAndAux"
    if any(k in nl for k in ("breast", "butt", "belly", "vagina", "anus", "clit", "labia", "genital")):
        return "SoftBody3BA"
    if any(k in nl for k in ("finger", "thumb", "hand", "wrist")):
        return "HandsFingers"
    if any(k in nl for k in ("head", "neck", "eye", "jaw", "tongue", "brow", "cheek", "lip", "nose", "ear")):
        return "FaceAndHead"
    if any(k in nl for k in ("npc", "pelvis", "spine", "clavicle", "upperarm", "forearm", "thigh", "calf", "foot", "toe", "com", "root")):
        return "CoreHumanoid"
    return "Other"


def parse_xpmsse_skeleton(
    skeleton_nif: Path,
    metric_space: CanonicalMetricSpace,
    keep_bone_names: set[str] | None = None,
    include_3ba_softbody: bool = True,
) -> list[SkeletonBone]:
    """
    Parse XPMSSE skeleton_female.nif NiNode hierarchy into canonical metric glTF space.
    If keep_bone_names is provided, prunes the 647-node XPMSSE skeleton down to the
    exact ancestor-closed subgraph containing all referenced mesh bones (+ optional 3BA
    soft-body physics bones) so weapon/dummy nodes don't bloat the rig.
    """
    b, _ver, _uv, _uv2, strings, blocks = parse_nif_header(skeleton_nif)

    raw_nodes: dict[int, dict[str, Any]] = {}
    child_to_parent: dict[int, int] = {}

    for bi, bt, cur, sz in blocks:
        if bt not in ("NiNode", "BSFadeNode", "BSFlattenedBoneTree"):
            continue
        p = cur
        if p + 68 > cur + sz:
            continue
        nidx = struct.unpack_from("<i", b, p)[0]
        p += 4
        nextra = struct.unpack_from("<I", b, p)[0]
        p += 4 + 4 * nextra
        _ctrl, _flags = struct.unpack_from("<iI", b, p)
        p += 8
        trans = np.array(struct.unpack_from("<3f", b, p), dtype=np.float64)
        p += 12
        rot = np.array(struct.unpack_from("<9f", b, p), dtype=np.float64).reshape(3, 3)
        p += 36
        scale = float(struct.unpack_from("<f", b, p)[0])
        p += 4
        _coll = struct.unpack_from("<i", b, p)[0]
        p += 4
        nchild = struct.unpack_from("<I", b, p)[0]
        p += 4
        children = [c for c in struct.unpack_from(f"<{nchild}i", b, p) if c >= 0] if nchild > 0 else []
        name = _get_str(strings, nidx, f"Node_{bi}")
        raw_nodes[bi] = {
            "block": bi,
            "name": name,
            "rot": rot,
            "trans": trans,
            "scale": scale,
            "children": children,
        }
        for c in children:
            child_to_parent[c] = bi

    # Compute world transforms in Skyrim space via DFS from roots
    roots = [bi for bi in raw_nodes if bi not in child_to_parent]
    world_sky: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    def dfs_world(bi: int, pr: np.ndarray, pt: np.ndarray, ps: float):
        nd = raw_nodes[bi]
        wr = pr @ nd["rot"]
        wt = pt + (pr @ nd["trans"]) * ps
        ws = ps * nd["scale"]
        world_sky[bi] = (wr, wt, ws)
        for c in nd["children"]:
            if c in raw_nodes:
                dfs_world(c, wr, wt, ws)

    for r in roots:
        dfs_world(r, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 1.0)

    # Determine which blocks to keep (ancestor closure of keep_bone_names + core/3BA)
    kept_blocks: set[int] = set()
    if keep_bone_names is None:
        kept_blocks = set(world_sky.keys())
    else:
        wanted = set(keep_bone_names)
        for bi, nd in raw_nodes.items():
            if bi not in world_sky:
                continue
            cat = classify_xpmsse_bone(nd["name"])
            if nd["name"] in wanted or (include_3ba_softbody and cat == "SoftBody3BA"):
                cur_b = bi
                while cur_b is not None and cur_b in raw_nodes:
                    kept_blocks.add(cur_b)
                    cur_b = child_to_parent.get(cur_b)

    # Emit in topological parent-before-child order
    ordered_blocks: list[int] = []
    visited: set[int] = set()

    def emit_topo(bi: int):
        if bi in visited or bi not in kept_blocks:
            return
        visited.add(bi)
        ordered_blocks.append(bi)
        for c in raw_nodes[bi]["children"]:
            emit_topo(c)

    for r in roots:
        emit_topo(r)

    block_to_idx = {bi: idx for idx, bi in enumerate(ordered_blocks)}
    bones: list[SkeletonBone] = []
    for idx, bi in enumerate(ordered_blocks):
        nd = raw_nodes[bi]
        p_bi = child_to_parent.get(bi)
        p_idx = block_to_idx.get(p_bi, -1) if p_bi is not None else -1
        wr, wt, ws = world_sky[bi]
        w_mat = metric_space.mat_sky_to_gltf(wr, wt, ws, is_world=True)
        if p_idx >= 0:
            l_mat = np.linalg.inv(bones[p_idx].world_matrix) @ w_mat
        else:
            l_mat = w_mat.copy()
        inv_bind = np.linalg.inv(w_mat)
        bones.append(
            SkeletonBone(
                index=idx,
                name=nd["name"],
                parent_index=p_idx,
                category=classify_xpmsse_bone(nd["name"]),
                local_matrix=l_mat,
                world_matrix=w_mat,
                inv_bind_matrix=inv_bind,
                skyrim_world_pos=wt.copy(),
            )
        )
    return bones


# ---------------------------------------------------------------------------
# Dual-Source Morph Engine: RaceMenu TRIP (.tri) + BodySlide (.osp / .osd / .xml)
# ---------------------------------------------------------------------------

@dataclass
class SparseMorph:
    name: str
    indices: np.ndarray   # (K,) uint32
    deltas: np.ndarray    # (K, 3) float32 (Skyrim space)


def parse_frtri_morphs(
    path: Path,
    expected_vertex_count: int | None = None,
    min_delta: float = 1.0e-4,
    zero_indices: np.ndarray | None = None,
) -> dict[str, SparseMorph]:
    """
    Parse Skyrim FaceGen FRTRI003 (.tri) facial expression/phoneme morph file into
    sparse Skyrim-space deltas: {morph_name: SparseMorph}.
    Optional `zero_indices` clears deltas on seam boundary rings (e.g. neck ring)
    so facial expressions never open gaps at the head-body weld.
    """
    b = path.read_bytes()
    if len(b) < 64 or b[:8] != b"FRTRI003":
        raise ValueError(f"Not a valid FRTRI003 .tri file: {path}")
    nv, nf, nq, _u1, _u2, nuv, _flg, nmorph, _nstat, nstatv = struct.unpack_from("<IIIIIIIIII", b, 8)
    if expected_vertex_count is not None and nv != int(expected_vertex_count):
        raise ValueError(f"FRTRI003 vertex count mismatch for {path}: got {nv}, expected {expected_vertex_count}")
    pos = 64 + nv * 12 + nstatv * 12 + nf * 12 + nq * 16
    if nuv > 0:
        pos += nuv * 8 + nf * 12 + nq * 16

    zero_mask = None
    if zero_indices is not None and len(zero_indices) > 0:
        zero_mask = np.zeros(nv, dtype=bool)
        valid_z = zero_indices[(zero_indices >= 0) & (zero_indices < nv)]
        zero_mask[valid_z] = True

    out: dict[str, SparseMorph] = {}
    for _ in range(nmorph):
        if pos + 4 > len(b):
            break
        slen = struct.unpack_from("<I", b, pos)[0]
        pos += 4
        mname = b[pos : pos + slen].rstrip(b"\x00").decode("latin1", errors="replace").strip()
        pos += slen
        if pos + 4 + nv * 6 > len(b):
            break
        scale = float(struct.unpack_from("<f", b, pos)[0])
        pos += 4
        dv = np.frombuffer(b, dtype="<i2", count=nv * 3, offset=pos).reshape(nv, 3).astype(np.float32) * scale
        pos += nv * 6
        if zero_mask is not None:
            dv = dv.copy()
            dv[zero_mask] = 0.0
        mag = np.linalg.norm(dv, axis=1)
        keep = np.nonzero(mag > float(min_delta))[0].astype(np.uint32)
        if len(keep) > 0 and mname:
            out[mname] = SparseMorph(name=mname, indices=keep, deltas=dv[keep].astype(np.float32))
    return out


def discover_skyrim_facial_tri(mo2_mods_dir: Path, expected_vertex_count: int, kind: str = "head") -> Path | None:
    """
    Auto-discover a Skyrim FRTRI003 expression .tri file matching `expected_vertex_count`
    under MO2 mods (prioritizing High Poly Head SE & Expressive Facial Animation Female Edition).
    """
    if not mo2_mods_dir.is_dir():
        return None
    kind_low = kind.lower()
    if kind_low == "head":
        preferred_subpaths = [
            "meshes/KL/High Poly Head/femalehead.tri",
            "meshes/actors/character/character assets/femalehead.tri",
            "meshes/actors/character/facegenmorphs/morphs/KL/femalehead_expr.tri",
        ]
    else:
        preferred_subpaths = [
            "meshes/actors/character/character assets/mouth/MouthHumanF.tri",
            "meshes/actors/character/facegenmorphs/morphs/expressions/mouth/expr_mouthhumanf.tri",
            "meshes/actors/character/character assets/mouth/mouthhumanf.tri",
        ]

    candidates: list[tuple[int, Path]] = []
    for mod_dir in sorted(mo2_mods_dir.iterdir()):
        if not mod_dir.is_dir():
            continue
        mod_low = mod_dir.name.lower()
        prio = 50
        if kind_low == "head" and ("high poly head" in mod_low or "高模头" in mod_low):
            prio = 0
        elif "expressive facial animation female" in mod_low or "女性表情" in mod_low:
            prio = 5
        elif "high poly head" in mod_low:
            prio = 10
        for sp_idx, rel in enumerate(preferred_subpaths):
            cand = mod_dir / rel
            if not cand.is_file():
                continue
            try:
                with cand.open("rb") as f:
                    hdr = f.read(48)
                if len(hdr) >= 48 and hdr[:8] == b"FRTRI003":
                    nv, _, _, _, _, _, _, nm, _, _ = struct.unpack_from("<IIIIIIIIII", hdr, 8)
                    if nv == int(expected_vertex_count) and nm >= 10:
                        candidates.append((prio * 10 + sp_idx, cand))
            except OSError:
                continue
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], str(item[1])))
    return candidates[0][1]


def parse_trip_tri(path: Path) -> dict[str, dict[str, SparseMorph]]:
    """
    Parse BodySlide / RaceMenu TRIP (.tri, magic 'PIRT') sparse morph file.
    Returns {shape_name: {morph_name: SparseMorph}}.
    """
    b = path.read_bytes()
    if len(b) < 6 or b[:4] != b"PIRT":
        raise ValueError(f"Not a valid TRIP .tri file: {path}")
    pos = 4
    shape_count = struct.unpack_from("<H", b, pos)[0]
    pos += 2
    rec_dtype = np.dtype([("idx", "<u2"), ("dx", "<i2"), ("dy", "<i2"), ("dz", "<i2")])
    out: dict[str, dict[str, SparseMorph]] = {}

    for _ in range(shape_count):
        nlen = b[pos]
        pos += 1
        sname = b[pos : pos + nlen].decode("ascii", errors="replace")
        pos += nlen
        mcount = struct.unpack_from("<H", b, pos)[0]
        pos += 2
        morphs: dict[str, SparseMorph] = {}
        for _ in range(mcount):
            mlen = b[pos]
            pos += 1
            mname = b[pos : pos + mlen].decode("ascii", errors="replace")
            pos += mlen
            mult, vcnt = struct.unpack_from("<fH", b, pos)
            pos += 6
            arr = np.frombuffer(b[pos : pos + vcnt * 8], dtype=rec_dtype)
            pos += vcnt * 8
            idxs = arr["idx"].astype(np.uint32)
            deltas = np.stack([arr["dx"], arr["dy"], arr["dz"]], axis=1).astype(np.float32) * float(mult)
            morphs[mname] = SparseMorph(name=mname, indices=idxs, deltas=deltas)
        out[sname] = morphs
    return out


def parse_osd(path: Path) -> dict[str, SparseMorph]:
    """
    Parse BodySlide .osd binary morph file (magic b'\\x00DSO').
    Returns {data_block_name: SparseMorph}.
    """
    b = path.read_bytes()
    if len(b) < 12 or b[:4] != b"\x00DSO":
        raise ValueError(f"Not a valid BodySlide .osd file: {path}")
    _ver, count = struct.unpack_from("<II", b, 4)
    pos = 12
    rec_dtype = np.dtype([("idx", "<u2"), ("dx", "<f4"), ("dy", "<f4"), ("dz", "<f4")])
    out: dict[str, SparseMorph] = {}
    for _ in range(count):
        nlen = b[pos]
        pos += 1
        bname = b[pos : pos + nlen].decode("ascii", errors="replace")
        pos += nlen
        ndiff = struct.unpack_from("<H", b, pos)[0]
        pos += 2
        arr = np.frombuffer(b[pos : pos + ndiff * 14], dtype=rec_dtype)
        pos += ndiff * 14
        idxs = arr["idx"].astype(np.uint32)
        deltas = np.stack([arr["dx"], arr["dy"], arr["dz"]], axis=1).astype(np.float32)
        out[bname] = SparseMorph(name=bname, indices=idxs, deltas=deltas)
    return out


@dataclass
class OspSliderDataRef:
    name: str
    target: str
    local: bool
    file_rel: str   # e.g. "CBBE 3BA Ref.osd\\3BA RefBreasts"


@dataclass
class OspSliderDef:
    name: str
    invert: bool
    small: float
    big: float
    default_val: float
    zap: bool
    is_uv: bool
    data_refs: list[OspSliderDataRef]


@dataclass
class OspSliderSet:
    name: str
    data_folder: str
    source_file: str
    output_path: str
    output_file: str
    shapes: list[tuple[str, str, str | None]]  # (shape_name, target, override_data_folder)
    sliders: list[OspSliderDef]


def parse_osp(path: Path) -> list[OspSliderSet]:
    """Parse BodySlide .osp XML SliderSet definitions."""
    root = ET.parse(path).getroot()
    sets: list[OspSliderSet] = []
    for ss in root.findall("SliderSet"):
        ss_name = ss.attrib.get("name", "")
        data_folder = (ss.findtext("DataFolder") or "").strip()
        src_file = (ss.findtext("SourceFile") or "").strip()
        out_path = (ss.findtext("OutputPath") or "").strip()
        out_file = (ss.findtext("OutputFile") or "").strip()
        shapes = [
            ((sh.text or "").strip(), sh.attrib.get("target", (sh.text or "").strip()), sh.attrib.get("DataFolder"))
            for sh in ss.findall("Shape")
        ]
        sliders: list[OspSliderDef] = []
        for sl in ss.findall("Slider"):
            refs: list[OspSliderDataRef] = []
            for d in sl.findall("Data"):
                refs.append(
                    OspSliderDataRef(
                        name=d.attrib.get("name", ""),
                        target=d.attrib.get("target", ""),
                        local=d.attrib.get("local", "false").lower() == "true",
                        file_rel=(d.text or "").strip(),
                    )
                )
            sliders.append(
                OspSliderDef(
                    name=sl.attrib.get("name", ""),
                    invert=sl.attrib.get("invert", "false").lower() == "true",
                    small=float(sl.attrib.get("small", "0")),
                    big=float(sl.attrib.get("big", "100")),
                    default_val=float(sl.attrib.get("default", "0")),
                    zap=sl.attrib.get("zap", "false").lower() == "true",
                    is_uv=sl.attrib.get("uv", "false").lower() == "true",
                    data_refs=refs,
                )
            )
        sets.append(
            OspSliderSet(
                name=ss_name,
                data_folder=data_folder,
                source_file=src_file,
                output_path=out_path,
                output_file=out_file,
                shapes=shapes,
                sliders=sliders,
            )
        )
    return sets


@dataclass
class BodySlidePreset:
    name: str
    slider_set: str
    small: dict[str, float]  # slider_name -> normalized value (1.0 == 100%)
    big: dict[str, float]    # slider_name -> normalized value (1.0 == 100%)


def parse_bodyslide_preset(path: Path) -> list[BodySlidePreset]:
    """Parse BodySlide SliderPresets XML file into normalized small/big slider maps."""
    root = ET.parse(path).getroot()
    presets: list[BodySlidePreset] = []
    for pr in root.findall("Preset"):
        small: dict[str, float] = {}
        big: dict[str, float] = {}
        for s in pr.findall("SetSlider"):
            sname = s.attrib.get("name", "")
            sz = s.attrib.get("size", "big").lower()
            val = float(s.attrib.get("value", "0")) / 100.0
            if sz == "small":
                small[sname] = val
            else:
                big[sname] = val
        presets.append(
            BodySlidePreset(
                name=pr.attrib.get("name", path.stem),
                slider_set=pr.attrib.get("set", ""),
                small=small,
                big=big,
            )
        )
    return presets


def apply_weight_and_trip(
    verts_0: np.ndarray,
    verts_1: np.ndarray,
    weight_0_100: float,
    trip_morphs: dict[str, SparseMorph] | None = None,
    preset: BodySlidePreset | None = None,
    slider_overrides: dict[str, float] | None = None,
    apply_preset_on_zeroed: bool = False,
) -> np.ndarray:
    """
    Interpolate _0/_1 NIF vertices by actor weight [0..100] and apply optional
    BodySlide Preset XML (for Zeroed-Slider / OBody TRIP builds like ZARD_BS_Output)
    plus explicit slider_overrides via TRIP sparse morphs.
    """
    w = float(np.clip(weight_0_100, 0.0, 100.0)) / 100.0
    out = (verts_0.astype(np.float32) * (1.0 - w) + verts_1.astype(np.float32) * w).copy()
    if not trip_morphs:
        return out
    nverts = len(out)
    combined: dict[str, float] = {}
    if apply_preset_on_zeroed and preset is not None:
        all_names = set(preset.small.keys()) | set(preset.big.keys())
        for nm in all_names:
            sv = preset.small.get(nm, 0.0)
            bv = preset.big.get(nm, 0.0)
            val = sv * (1.0 - w) + bv * w
            if abs(val) >= 1e-6:
                combined[nm] = val
    if slider_overrides:
        for nm, val in slider_overrides.items():
            combined[nm] = combined.get(nm, 0.0) + float(val)
    for name, val in combined.items():
        if abs(val) < 1e-6 or name not in trip_morphs:
            continue
        m = trip_morphs[name]
        valid = m.indices < nverts
        out[m.indices[valid]] += m.deltas[valid] * float(val)
    return out


def evaluate_osp_preset_on_shape(
    base_verts: np.ndarray,
    slider_set: OspSliderSet,
    shape_target: str,
    shapedata_roots: list[Path],
    preset: BodySlidePreset | None,
    weight_0_100: float,
    slider_overrides: dict[str, float] | None = None,
    active_zaps: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate BodySlide SliderSet (.osp + .osd) directly from source using a Preset XML
    and actor weight [0..100]. Returns (morphed_verts, zap_vertex_mask_bool).
    """
    w = float(np.clip(weight_0_100, 0.0, 100.0)) / 100.0
    out = base_verts.astype(np.float32).copy()
    nverts = len(out)
    zap_mask = np.zeros(nverts, dtype=bool)
    osd_cache: dict[Path, dict[str, SparseMorph]] = {}

    def resolve_osd_block(file_rel: str, fallback_name: str) -> SparseMorph | None:
        # Format in .osp is typically "SomeFile.osd\\BlockName" or "Folder\\SomeFile.osd\\BlockName"
        norm = file_rel.replace("/", "\\")
        if ".osd\\" in norm.lower():
            idx = norm.lower().index(".osd\\")
            osd_rel = norm[: idx + 4]
            block_name = norm[idx + 5 :]
        else:
            return None
        for root in shapedata_roots:
            candidates = [root / slider_set.data_folder / osd_rel, root / osd_rel]
            for c in candidates:
                if c.exists():
                    if c not in osd_cache:
                        osd_cache[c] = parse_osd(c)
                    blocks = osd_cache[c]
                    return blocks.get(block_name) or blocks.get(fallback_name)
        return None

    overrides = slider_overrides or {}
    zaps = active_zaps or set()

    for sl in slider_set.sliders:
        if sl.is_uv:
            continue
        if sl.zap:
            is_zapped = (sl.name in zaps) or (sl.default_val >= 50.0 and sl.name not in overrides)
            if not is_zapped:
                continue
            for ref in sl.data_refs:
                if ref.target != shape_target:
                    continue
                m = resolve_osd_block(ref.file_rel, ref.name)
                if m is not None:
                    valid = m.indices < nverts
                    zap_mask[m.indices[valid]] = True
            continue

        # Compute effective slider value in [small..big] interpolated by actor weight
        if preset is not None:
            s_val = preset.small.get(sl.name, sl.small / 100.0)
            b_val = preset.big.get(sl.name, sl.big / 100.0)
            val = s_val * (1.0 - w) + b_val * w
        else:
            val = (sl.small * (1.0 - w) + sl.big * w) / 100.0

        if sl.name in overrides:
            val += float(overrides[sl.name])

        if sl.invert:
            val = 1.0 - val
        if abs(val) < 1e-6:
            continue

        for ref in sl.data_refs:
            if ref.target != shape_target:
                continue
            m = resolve_osd_block(ref.file_rel, ref.name)
            if m is not None:
                valid = m.indices < nverts
                out[m.indices[valid]] += m.deltas[valid] * float(val)

    return out, zap_mask


# ---------------------------------------------------------------------------
# Skyrim SE BSA v105 Archive Reader (for packed outfit textures)
# ---------------------------------------------------------------------------

class BsaArchive:
    """Minimal read-only reader for Skyrim SE BSA v105 archives (uncompressed & zlib; lz4 if installed)."""

    def __init__(self, path: Path):
        self.path = path
        self._entries: dict[str, tuple[int, int, bool]] = {}  # lower_rel -> (offset, size, compressed)
        self._version = 0
        self._default_compressed = False
        self._embed_names = False
        self._index()

    def _index(self) -> None:
        with self.path.open("rb") as f:
            hdr = f.read(36)
            if len(hdr) < 36 or hdr[:4] != b"BSA\x00":
                raise ValueError(f"Not a valid BSA archive: {self.path}")
            ver, off, aflags, folder_cnt, file_cnt, _tot_fn, _tot_filen, _fflags = struct.unpack("<8I", hdr[4:])
            self._version = ver
            self._default_compressed = bool(aflags & 0x004)
            self._embed_names = bool(aflags & 0x100)
            f.seek(off)

            # Folder records (v105 SSE uses 24-byte records: hash(Q), count(I), pad(I), offset(Q))
            rec_sz = 24 if ver >= 105 else 16
            folders: list[tuple[int, int]] = []
            for _ in range(folder_cnt):
                raw = f.read(rec_sz)
                if ver >= 105:
                    _h, cnt, _pad, foff = struct.unpack("<QIIQ", raw)
                else:
                    _h, cnt, foff = struct.unpack("<QII", raw)
                folders.append((cnt, foff))

            file_records: list[tuple[str, int, int, bool]] = []
            for cnt, _foff in folders:
                flen = struct.unpack("<B", f.read(1))[0]
                fname = f.read(flen).rstrip(b"\x00").decode("ascii", errors="replace").lower()
                for _ in range(cnt):
                    _fh, fsize, data_off = struct.unpack("<QII", f.read(16))
                    toggle = bool(fsize & 0x40000000)
                    actual_sz = fsize & 0x3FFFFFFF
                    is_comp = (not self._default_compressed) if toggle else self._default_compressed
                    file_records.append((fname, data_off, actual_sz, is_comp))

            # File name block (null-terminated ASCII strings)
            names_raw = f.read(_tot_filen).split(b"\x00")
            for idx, (folder, data_off, actual_sz, is_comp) in enumerate(file_records):
                if idx >= len(names_raw):
                    break
                name = names_raw[idx].decode("ascii", errors="replace").lower()
                rel = f"{folder}\\{name}" if folder else name
                self._entries[rel] = (data_off, actual_sz, is_comp)

    def has(self, rel_path: str) -> bool:
        return rel_path.strip().replace("/", "\\").lstrip("\\").lower() in self._entries

    def list_files(self) -> list[str]:
        return sorted(self._entries.keys())

    def read_bytes(self, rel_path: str) -> bytes:
        key = rel_path.strip().replace("/", "\\").lstrip("\\").lower()
        if key not in self._entries:
            raise FileNotFoundError(f"{rel_path} not in {self.path}")
        off, sz, is_comp = self._entries[key]
        with self.path.open("rb") as f:
            f.seek(off)
            raw = f.read(sz)
        pos = 0
        if self._embed_names and len(raw) > 0:
            nlen = raw[0]
            pos = 1 + nlen
        payload = raw[pos:]
        if not is_comp:
            return payload
        orig_size = struct.unpack_from("<I", payload, 0)[0]
        comp = payload[4:]
        if self._version >= 105:
            try:
                import lz4.frame  # type: ignore

                return lz4.frame.decompress(comp)
            except Exception:
                try:
                    import lz4.block  # type: ignore

                    return lz4.block.decompress(comp, uncompressed_size=orig_size)
                except Exception as exc:
                    raise RuntimeError(
                        f"BSA v105 LZ4 entry '{rel_path}' requires Python 'lz4' package"
                    ) from exc
        return zlib.decompress(comp)


# ---------------------------------------------------------------------------
# Canonical Character Sidecar Serialization (.mcchar.json + .mcskin.bin + .mcmorph.bin)
# ---------------------------------------------------------------------------

def write_mcchar_package(
    out_dir: Path,
    name: str,
    body_family: str,
    metric_space: CanonicalMetricSpace,
    source_spec: dict[str, Any],
    bones: list[SkeletonBone],
    part_skins: list[dict[str, Any]],
    part_morphs: dict[str, dict[str, SparseMorph]],
    seam_records: dict[str, dict[str, Any]],
    height_meters: float,
    eye_center_gltf: list[float],
    glb_filename: str,
) -> tuple[Path, Path, Path]:
    """
    Write the Canonical Character Rig + Skin + Morph sidecar package alongside <Name>.glb:
      - <Name>.mcchar.json : Human-readable manifest (coords, skeleton, seams, parts, slots)
      - <Name>.mcskin.bin  : Binary inverseBindMatrices, per-part JOINTS_0/WEIGHTS_0, triBodyParts
      - <Name>.mcmorph.bin : Binary sparse metric morph deltas (body/hands/feet)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    skin_bin_path = out_dir / f"{name}.mcskin.bin"
    morph_bin_path = out_dir / f"{name}.mcmorph.bin"
    char_json_path = out_dir / f"{name}.mcchar.json"

    bone_name_to_skel_idx = {bn.name: bn.index for bn in bones}

    # --- 1. Pack .mcskin.bin ---
    skin_buf = bytearray()

    def append_aligned(arr: np.ndarray) -> dict[str, Any]:
        pad = (16 - (len(skin_buf) % 16)) % 16
        if pad:
            skin_buf.extend(b"\x00" * pad)
        off = len(skin_buf)
        raw = np.ascontiguousarray(arr).tobytes()
        skin_buf.extend(raw)
        return {"byteOffset": off, "byteLength": len(raw), "shape": list(arr.shape), "dtype": str(arr.dtype)}

    inv_binds_arr = np.stack([bn.inv_bind_matrix.astype(np.float32) for bn in bones], axis=0) if bones else np.zeros((0, 4, 4), dtype=np.float32)
    inv_binds_desc = append_aligned(inv_binds_arr)

    parts_meta: list[dict[str, Any]] = []
    for ps in part_skins:
        nverts = int(ps["vertexCount"])
        ntris = int(ps["triangleCount"])
        local_bone_names: list[str] = ps.get("boneNames", [])
        local_joints: np.ndarray | None = ps.get("skinJoints")
        local_weights: np.ndarray | None = ps.get("skinWeights")
        tri_bp: np.ndarray | None = ps.get("triBodyParts")

        # Remap local NIF bone indices -> canonical skeleton bone indices!
        skel_joints = np.zeros((nverts, 4), dtype=np.uint16)
        skel_weights = np.zeros((nverts, 4), dtype=np.float32)
        unmapped_bones: list[str] = []
        if local_joints is not None and local_weights is not None and local_bone_names:
            remap = np.zeros(len(local_bone_names), dtype=np.uint16)
            for li, bname in enumerate(local_bone_names):
                if bname in bone_name_to_skel_idx:
                    remap[li] = bone_name_to_skel_idx[bname]
                else:
                    unmapped_bones.append(bname)
                    remap[li] = 0
            skel_joints = remap[np.clip(local_joints, 0, len(remap) - 1)]
            skel_weights = local_weights.astype(np.float32)

        tri_bp_arr = tri_bp.astype(np.uint16) if tri_bp is not None else np.full(ntris, int(ps.get("defaultBodyPart", 32)), dtype=np.uint16)

        bp_hist: dict[str, int] = {}
        if len(tri_bp_arr) > 0:
            ubp, ucnt = np.unique(tri_bp_arr, return_counts=True)
            for bid, cnt in zip(ubp.tolist(), ucnt.tolist()):
                bp_hist[SBP_BODY_PART_NAMES.get(bid, f"SBP_{bid}")] = int(cnt)

        parts_meta.append(
            {
                "partId": ps["partId"],
                "nodeName": ps["nodeName"],
                "materialName": ps["materialName"],
                "vertexCount": nverts,
                "triangleCount": ntris,
                "canonicalSourceVertexCount": int(ps.get("canonicalSourceVertexCount", nverts)),
                "bodyPartTriangles": bp_hist,
                "unmappedBones": unmapped_bones,
                "joints": append_aligned(skel_joints),
                "weights": append_aligned(skel_weights),
                "triBodyParts": append_aligned(tri_bp_arr),
            }
        )

    skin_bin_path.write_bytes(skin_buf)

    # --- 2. Pack .mcmorph.bin (metric glTF sparse deltas!) ---
    morph_buf = bytearray()
    morph_catalog: dict[str, list[dict[str, Any]]] = {}

    for part_id, mdict in part_morphs.items():
        entries: list[dict[str, Any]] = []
        for mname in sorted(mdict.keys()):
            sm = mdict[mname]
            if len(sm.indices) == 0:
                continue
            pad = (4 - (len(morph_buf) % 4)) % 4
            if pad:
                morph_buf.extend(b"\x00" * pad)
            idx_off = len(morph_buf)
            idx_arr = np.ascontiguousarray(sm.indices.astype(np.uint32))
            morph_buf.extend(idx_arr.tobytes())
            delta_off = len(morph_buf)
            # Store deltas already converted into canonical metric glTF space!
            delta_arr = np.ascontiguousarray(metric_space.delta_to_gltf(sm.deltas).astype(np.float32))
            morph_buf.extend(delta_arr.tobytes())
            entries.append(
                {
                    "name": mname,
                    "count": int(len(idx_arr)),
                    "indicesByteOffset": idx_off,
                    "deltasByteOffset": delta_off,
                }
            )
        morph_catalog[part_id] = entries

    morph_bin_path.write_bytes(morph_buf)

    # --- 3. Write .mcchar.json ---
    skel_json = {
        "boneCount": len(bones),
        "inverseBindMatrices": inv_binds_desc,
        "bones": [
            {
                "index": bn.index,
                "name": bn.name,
                "parent": bn.parent_index,
                "category": bn.category,
                "restWorldPosMeters": [round(float(x), 6) for x in bn.world_matrix[:3, 3]],
                "restLocalMatrix": [round(float(x), 6) for x in bn.local_matrix.reshape(-1)],
            }
            for bn in bones
        ],
    }

    manifest = {
        "schema": "Metallic.CharacterPackage",
        "version": 1,
        "name": name,
        "bodyFamily": body_family,
        "glbFile": glb_filename,
        "skinBinaryFile": skin_bin_path.name,
        "morphBinaryFile": morph_bin_path.name,
        "coordinateSystem": metric_space.to_dict(),
        "metrics": {
            "heightMeters": round(float(height_meters), 4),
            "eyeCenterMeters": [round(float(x), 5) for x in eye_center_gltf],
            "groundY": 0.0,
            "highHeelOffsetMeters": 0.0,
        },
        "sourceSpec": source_spec,
        "parts": parts_meta,
        "seams": seam_records,
        "skeleton": skel_json,
        "morphCatalog": morph_catalog,
        "outfitAttachmentSlots": {
            "body": {"bipedSlot": 32, "defaultBodyMask": "SBP_32_BODY"},
            "hands": {"bipedSlot": 33, "defaultBodyMask": "SBP_33_HANDS"},
            "forearms": {"bipedSlot": 34, "defaultBodyMask": "SBP_34_FOREARMS"},
            "feet": {"bipedSlot": 37, "defaultBodyMask": "SBP_37_FEET"},
            "calves": {"bipedSlot": 38, "defaultBodyMask": "SBP_38_CALVES"},
        },
    }
    char_json_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return char_json_path, skin_bin_path, morph_bin_path
