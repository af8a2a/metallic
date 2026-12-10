#!/usr/bin/env python3
"""
Convert a Skyrim SE RaceMenu sculpted head preset (.nif + .dds + .jslot) and
optional weight-matched CBBE neck/shoulder bust from an MO2 mods directory into
a self-contained glTF 2.0 (.glb) portrait head asset + Metallic OpenPBR textures
and material definitions.

Usage:
  python Tools/ConvertSkyrimPresetToHeadGlb.py ^
    --preset-dir "E:\\Crimson Sin\\MO2\\mods\\[3BA捏脸预设] - Annie - a High Poly Female Preset" ^
    --mods-root "E:\\Crimson Sin\\MO2\\mods" ^
    --output-dir "Asset/LookDev/GroomShowcase/Candidates/SkyrimAnnie" ^
    --name AnniePortrait
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "Tools"))
from BuildBisquePortraitSkinTextures import (  # noqa: E402
    build_tileable_pore_detail,
    compute_vertex_curvature_and_ao,
    dilate_uv_seams,
    rasterize_uv_attributes,
    smoothstep,
)


# ---------------------------------------------------------------------------
# Skyrim SE NIF (v20.2.0.7, user_ver=12, user_ver2=100) Binary Parser
# ---------------------------------------------------------------------------

@dataclass
class NifShape:
    name: str
    block_index: int
    verts: np.ndarray        # (V, 3) float32
    uvs: np.ndarray          # (V, 2) float32
    normals: np.ndarray      # (V, 3) float32
    tris: np.ndarray         # (T, 3) uint32
    textures: list[str]
    has_alpha: bool
    skin_bones: list[tuple[np.ndarray, np.ndarray, float]]  # [(R(3,3), t(3,), s)]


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

    blocks = []
    cur = pos
    for i in range(num_blocks):
        blocks.append((i, types[block_type_idx[i]], cur, block_sizes[i]))
        cur += block_sizes[i]
    return b, ver, user_ver, user_ver2, strings, blocks


def decode_bs_vertex_buffer(buf: bytes, nverts: int, vf: int):
    vsize = (vf & 0xF) * 4
    uv_off = ((vf >> 8) & 0xF) * 4
    nrm_off = ((vf >> 16) & 0xF) * 4
    flags = (vf >> 44) & 0x3FF
    has_vertex = bool(flags & 0x01)
    has_uvs = bool(flags & 0x02)
    has_normals = bool(flags & 0x08)
    full_prec = bool(flags & 0x200) or (has_vertex and has_uvs and uv_off == 16)

    verts = np.zeros((nverts, 3), dtype=np.float32)
    uvs = np.zeros((nverts, 2), dtype=np.float32)
    normals = np.zeros((nverts, 3), dtype=np.float32)

    raw = np.frombuffer(buf[: nverts * vsize], dtype=np.uint8).reshape(nverts, vsize)
    if has_vertex:
        if full_prec:
            verts = raw[:, 0:12].copy().view(np.float32).reshape(nverts, 3)
        else:
            verts = raw[:, 0:6].copy().view(np.float16).astype(np.float32).reshape(nverts, 3)
    if has_uvs:
        uvs = raw[:, uv_off : uv_off + 4].copy().view(np.float16).astype(np.float32).reshape(nverts, 2)
    if has_normals:
        normals = raw[:, nrm_off : nrm_off + 3].astype(np.float32) / 255.0 * 2.0 - 1.0
    return verts, uvs, normals


def parse_skin_partition(b: bytes, cur: int, sz: int):
    sp = cur
    num_parts, p_dsize, p_vsize, p_vf = struct.unpack_from("<IIIQ", b, sp)
    sp += 20
    pv_count = p_dsize // p_vsize if p_vsize > 0 else 0
    verts, uvs, normals = decode_bs_vertex_buffer(b[sp : sp + p_dsize], pv_count, p_vf)
    sp += p_dsize
    all_tris = []
    for _ in range(num_parts):
        p_nv, p_nt, p_nb, p_ns, p_nbpv = struct.unpack_from("<5H", b, sp)
        sp += 10
        sp += 2 * p_nb
        has_vmap = b[sp]
        sp += 1 + (2 * p_nv if has_vmap else 0)
        has_vw = b[sp]
        sp += 1 + (4 * p_nv * p_nbpv if has_vw else 0)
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
        sp += 1 + (p_nv * p_nbpv if has_bi else 0)
        _unk_short, _part_vf = struct.unpack_from("<HQ", b, sp)
        sp += 10
        true_tris = np.frombuffer(b[sp : sp + 6 * p_nt], dtype=np.uint16).reshape(p_nt, 3).astype(np.uint32)
        sp += 6 * p_nt
        all_tris.append(true_tris)
    if sp != cur + sz:
        raise ValueError(f"NiSkinPartition size mismatch: parsed {sp - cur} vs {sz}")
    tris = np.concatenate(all_tris, axis=0) if all_tris else np.zeros((0, 3), dtype=np.uint32)
    return verts, uvs, normals, tris


def parse_skindata_bones(b: bytes, cur: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
    p = cur + 52  # skip overall skinTransform (rot 36 + trans 12 + scale 4)
    nbones, has_vw = struct.unpack_from("<IB", b, p)
    p += 5
    bones = []
    for _ in range(nbones):
        rot = np.array(struct.unpack_from("<9f", b, p), dtype=np.float32).reshape(3, 3)
        p += 36
        t = np.array(struct.unpack_from("<3f", b, p), dtype=np.float32)
        p += 12
        s = struct.unpack_from("<f", b, p)[0]
        p += 4
        p += 16  # bounding sphere
        nv = struct.unpack_from("<H", b, p)[0]
        p += 2
        if has_vw:
            p += nv * 6
        bones.append((rot, t, s))
    return bones


def parse_shader_textures(b: bytes, blocks, shader_ref: int) -> list[str]:
    if shader_ref < 0 or shader_ref >= len(blocks):
        return []
    _, stype, scur, ssz = blocks[shader_ref]
    if stype != "BSLightingShaderProperty":
        return []
    # Find BSShaderTextureSet ref inside BSLightingShaderProperty:
    # Header: shaderType(I), nameIdx(i), numExtra(I) + 4*numExtra, ctrl(i), flags1(I), flags2(I),
    # uvOffset(2f), uvScale(2f), textureSetRef(i)
    p = scur + 4
    _name_idx = struct.unpack_from("<i", b, p)[0]
    p += 4
    num_extra = struct.unpack_from("<I", b, p)[0]
    p += 4 + 4 * num_extra
    p += 4 + 8 + 16  # ctrl + flags1/2 + uvOff/Scale
    texset_ref = struct.unpack_from("<i", b, p)[0]
    if texset_ref < 0 or texset_ref >= len(blocks):
        return []
    _, ttype, tcur, _tsz = blocks[texset_ref]
    if ttype != "BSShaderTextureSet":
        return []
    nt = struct.unpack_from("<I", b, tcur)[0]
    tp = tcur + 4
    out: list[str] = []
    for _ in range(nt):
        sl = struct.unpack_from("<I", b, tp)[0]
        tp += 4
        s = b[tp : tp + sl].decode("ascii", errors="replace").strip("\x00 ")
        tp += sl
        out.append(s)
    return out


def parse_nif_shapes(path: Path) -> list[NifShape]:
    b, _ver, _uv, _uv2, strings, blocks = parse_nif_header(path)
    shapes: list[NifShape] = []
    for i, t, cur, sz in blocks:
        if t not in ("BSDynamicTriShape", "BSTriShape"):
            continue
        p = cur
        name_idx = struct.unpack_from("<i", b, p)[0]
        p += 4
        name = strings[name_idx] if 0 <= name_idx < len(strings) else f"Shape_{i}"
        num_extra = struct.unpack_from("<I", b, p)[0]
        p += 4 + 4 * num_extra
        p += 8  # ctrl + flags
        trans = np.array(struct.unpack_from("<3f", b, p), dtype=np.float32)
        p += 12
        rot = np.array(struct.unpack_from("<9f", b, p), dtype=np.float32).reshape(3, 3)
        p += 36
        scale = struct.unpack_from("<f", b, p)[0]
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

        skin_bones: list[tuple[np.ndarray, np.ndarray, float]] = []
        if dsize > 0:
            vsize = (vf & 0xF) * 4
            verts, uvs, normals = decode_bs_vertex_buffer(b[p : p + nverts * vsize], nverts, vf)
            p += nverts * vsize
            tris = np.frombuffer(b[p : p + ntris * 6], dtype=np.uint16).reshape(ntris, 3).astype(np.uint32)
        elif skin_ref >= 0:
            _, _, scur, _ = blocks[skin_ref]
            sd_ref, sp_ref = struct.unpack_from("<ii", b, scur)
            _, _, pcur, psz = blocks[sp_ref]
            verts, uvs, normals, tris = parse_skin_partition(b, pcur, psz)
            if sd_ref >= 0:
                skin_bones = parse_skindata_bones(b, blocks[sd_ref][2])
        else:
            continue

        final_v = dyn_verts if dyn_verts is not None else verts
        # Apply node local transform if non-identity
        if not np.allclose(rot, np.eye(3)) or not np.allclose(trans, 0.0) or abs(scale - 1.0) > 1e-5:
            final_v = (final_v * scale) @ rot.T + trans

        textures = parse_shader_textures(b, blocks, shader_ref)
        shapes.append(
            NifShape(
                name=name,
                block_index=i,
                verts=final_v.astype(np.float32),
                uvs=uvs.astype(np.float32),
                normals=normals.astype(np.float32),
                tris=tris,
                textures=textures,
                has_alpha=(alpha_ref >= 0),
                skin_bones=skin_bones,
            )
        )
    return shapes


# ---------------------------------------------------------------------------
# Geometry Processing (Normals, Tangents, Sculptural Bust Clip, Seam Weld)
# ---------------------------------------------------------------------------

def compute_smooth_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute welded area-weighted smooth vertex normals (no UV-seam creases)."""
    quant = np.round(verts * 1e4).astype(np.int64)
    _, inv = np.unique(quant, axis=0, return_inverse=True)
    nw = int(inv.max()) + 1

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    wn = np.zeros((nw, 3), dtype=np.float64)
    np.add.at(wn, inv[tris[:, 0]], fn)
    np.add.at(wn, inv[tris[:, 1]], fn)
    np.add.at(wn, inv[tris[:, 2]], fn)
    wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-12)
    return wn[inv].astype(np.float32)


def compute_mikkt_tangents(verts: np.ndarray, normals: np.ndarray, uvs: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute glTF VEC4 tangents (tx, ty, tz, handedness w in {-1, +1})."""
    nverts = len(verts)
    tan1 = np.zeros((nverts, 3), dtype=np.float64)
    tan2 = np.zeros((nverts, 3), dtype=np.float64)

    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    p0, p1, p2 = verts[i0], verts[i1], verts[i2]
    u0, u1, u2 = uvs[i0], uvs[i1], uvs[i2]

    e1 = p1 - p0
    e2 = p2 - p0
    du1 = u1[:, 0] - u0[:, 0]
    dv1 = u1[:, 1] - u0[:, 1]
    du2 = u2[:, 0] - u0[:, 0]
    dv2 = u2[:, 1] - u0[:, 1]

    det = du1 * dv2 - du2 * dv1
    inv_det = np.where(np.abs(det) > 1e-10, 1.0 / np.where(np.abs(det) > 1e-10, det, 1.0), 0.0)

    sdir = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    tdir = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_det[:, None]

    for idx in (i0, i1, i2):
        np.add.at(tan1, idx, sdir)
        np.add.at(tan2, idx, tdir)

    # Gram-Schmidt orthogonalize against vertex normal
    n = normals.astype(np.float64)
    dot_nt = np.sum(n * tan1, axis=1, keepdims=True)
    t = tan1 - n * dot_nt
    t_len = np.linalg.norm(t, axis=1, keepdims=True)
    # Fallback for degenerate UVs
    fallback = np.where(np.abs(n[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    t_fb = np.cross(fallback, n)
    t_fb /= np.maximum(np.linalg.norm(t_fb, axis=1, keepdims=True), 1e-12)
    t = np.where(t_len > 1e-8, t / np.maximum(t_len, 1e-8), t_fb)

    # glTF bitangent = cross(N, T) * w; check sign against tan2 (+V direction)
    # Note: glTF UV v increases downward (OpenGL normal map +Y is -V or +V depending on engine;
    # Metallic uses standard glTF tangent basis where B = cross(N, T) * w matches +V).
    w = np.where(np.sum(np.cross(n, t) * tan2, axis=1) < 0.0, -1.0, 1.0)
    out = np.zeros((nverts, 4), dtype=np.float32)
    out[:, :3] = t.astype(np.float32)
    out[:, 3] = w.astype(np.float32)
    return out


def clip_mesh_by_sdf(
    verts: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
    sdf_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact triangle clipping keeping the region where sdf_fn(verts) >= 0.
    Splits straddling triangles cleanly along the SDF=0 contour so bust cuts
    are razor-smooth with zero sawtooth stair-stepping.
    Returns (new_verts, new_uvs, new_tris, boundary_edges_array).
    """
    d = sdf_fn(verts).astype(np.float64)
    out_v = verts.tolist()
    out_u = uvs.tolist()
    out_t: list[tuple[int, int, int]] = []
    edge_cache: dict[tuple[int, int], int] = {}
    boundary_edges: list[tuple[int, int]] = []

    def get_split_vert(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key in edge_cache:
            return edge_cache[key]
        da, db = d[a], d[b]
        t = da / (da - db) if abs(da - db) > 1e-12 else 0.5
        t = float(np.clip(t, 0.0, 1.0))
        nv = (1.0 - t) * verts[a] + t * verts[b]
        nu = (1.0 - t) * uvs[a] + t * uvs[b]
        idx = len(out_v)
        out_v.append(nv.tolist())
        out_u.append(nu.tolist())
        edge_cache[key] = idx
        return idx

    for i0, i1, i2 in tris:
        ia, ib, ic = int(i0), int(i1), int(i2)
        ins = [bool(d[ia] >= 0.0), bool(d[ib] >= 0.0), bool(d[ic] >= 0.0)]
        cnt = int(ins[0]) + int(ins[1]) + int(ins[2])
        if cnt == 0:
            continue
        if cnt == 3:
            out_t.append((ia, ib, ic))
            continue
        # Rotate triangle so inside vertices come first
        v_tri = [ia, ib, ic]
        if cnt == 1:
            while not (d[v_tri[0]] >= 0.0):
                v_tri = v_tri[1:] + v_tri[:1]
            a, b, c = v_tri
            ab = get_split_vert(a, b)
            ac = get_split_vert(a, c)
            out_t.append((a, ab, ac))
            boundary_edges.append((ab, ac))
        else:  # cnt == 2
            while d[v_tri[2]] >= 0.0:
                v_tri = v_tri[1:] + v_tri[:1]
            a, b, c = v_tri  # a,b inside; c outside
            bc = get_split_vert(b, c)
            ca = get_split_vert(c, a)
            out_t.append((a, b, bc))
            out_t.append((a, bc, ca))
            boundary_edges.append((bc, ca))

    # Compact unused vertices
    nv_arr = np.asarray(out_v, dtype=np.float32)
    nu_arr = np.asarray(out_u, dtype=np.float32)
    nt_arr = np.asarray(out_t, dtype=np.uint32)
    used, inv = np.unique(nt_arr, return_inverse=True)
    remap = np.full(len(nv_arr), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    be_arr = np.asarray(
        [(remap[a], remap[b]) for a, b in boundary_edges if remap[a] >= 0 and remap[b] >= 0],
        dtype=np.uint32,
    )
    return nv_arr[used], nu_arr[used], inv.reshape(-1, 3).astype(np.uint32), be_arr


def build_bust_cap(verts: np.ndarray, boundary_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a clean dark-pedestal watertight cap closing the clipped bust edge."""
    if len(boundary_edges) < 3:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
        )
    uniq_idx = np.unique(boundary_edges)
    ring_pts = verts[uniq_idx]
    center = ring_pts.mean(axis=0)
    # Slightly recess cap center inward/downward in Skyrim Z for clean sculptural finish
    center[2] = float(ring_pts[:, 2].min()) - 0.15

    # Build vertex array: ring verts + center
    cap_v = np.vstack([ring_pts, center[None, :]]).astype(np.float32)
    idx_map = {int(orig): i for i, orig in enumerate(uniq_idx)}
    c_idx = len(ring_pts)
    cap_tris = []
    for a, b in boundary_edges:
        ia, ib = idx_map[int(a)], idx_map[int(b)]
        # Boundary edge runs (ab -> ac) in CCW order of kept mesh -> reverse (b, a, center) so cap faces outward/downward
        cap_tris.append((ib, ia, c_idx))
    cap_t = np.asarray(cap_tris, dtype=np.uint32)
    # Verify cap normal points downward (-Z in Skyrim space)
    v0, v1, v2 = cap_v[cap_t[:, 0]], cap_v[cap_t[:, 1]], cap_v[cap_t[:, 2]]
    avg_n = np.cross(v1 - v0, v2 - v0).sum(axis=0)
    if avg_n[2] > 0.0:
        cap_t = cap_t[:, [0, 2, 1]]
    cap_n = compute_smooth_normals(cap_v, cap_t)
    # Simple planar UV
    u = (cap_v[:, 0] - cap_v[:, 0].min()) / max(float(np.ptp(cap_v[:, 0])), 1e-4)
    v = (cap_v[:, 1] - cap_v[:, 1].min()) / max(float(np.ptp(cap_v[:, 1])), 1e-4)
    cap_u = np.stack([u, v], axis=-1).astype(np.float32)
    return cap_v, cap_u, cap_n, cap_t


def skyrim_to_gltf_pos(v: np.ndarray, eye_center_sky: np.ndarray, scale: float) -> np.ndarray:
    """
    Proper right-handed rotation (det = +1, preserves triangle winding):
      Skyrim (X=right/left, Y=forward, Z=up) -> glTF (-X, +Z, +Y)
    Aligned so eyes sit at BisquePortrait eye landmark (0, 0.1762, 0.3180).
    """
    rel = v - eye_center_sky[None, :]
    gltf = np.empty_like(rel, dtype=np.float32)
    gltf[:, 0] = -rel[:, 0] * scale
    gltf[:, 1] = rel[:, 2] * scale + 0.1762
    gltf[:, 2] = rel[:, 1] * scale + 0.3180
    return gltf


def skyrim_to_gltf_dir(n: np.ndarray) -> np.ndarray:
    out = np.empty_like(n, dtype=np.float32)
    out[:, 0] = -n[:, 0]
    out[:, 1] = n[:, 2]
    out[:, 2] = n[:, 1]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)
    return out


# ---------------------------------------------------------------------------
# MO2 Loose Texture Resolver & Skyrim -> Metallic PBR Texture Baking
# ---------------------------------------------------------------------------

def resolve_mo2_texture(mods_root: Path, rel_path: str, prefer_keywords: tuple[str, ...] = ()) -> Path | None:
    """Search MO2 mods for a loose texture file, preferring active high-res character mods."""
    norm = rel_path.strip().replace("/", "\\").lstrip("\\")
    if not norm.lower().startswith("textures\\"):
        norm = "textures\\" + norm
    candidates: list[tuple[int, int, Path]] = []
    if not mods_root.exists():
        return None
    for mod_dir in mods_root.iterdir():
        if not mod_dir.is_dir():
            continue
        p = mod_dir / norm
        if p.exists():
            score = 0
            nm = mod_dir.name.lower()
            for kw in prefer_keywords:
                if kw.lower() in nm:
                    score += 100
            if "[角色皮肤]" in mod_dir.name or "viper" in nm or "diamond" in nm:
                score += 50
            if "[美化眼睛]" in mod_dir.name or "eyes of beauty" in nm:
                score += 40
            if "[美化毛发]" in mod_dir.name or "pretty face" in nm:
                score += 40
            if "4k" in nm:
                score += 20
            elif "2k" in nm:
                score += 10
            if "[美化前置]" in mod_dir.name and "cbbe" in nm:
                score -= 10  # prefer dedicated 4K skin mods over base CBBE skin
            candidates.append((score, p.stat().st_size, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def bake_msn_to_tangent_normal(
    msn_path: Path | None,
    verts_gltf: np.ndarray,
    normals_gltf: np.ndarray,
    tangents_gltf: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
    size: int = 2048,
    detail_strength: float = 1.0,
    macro_weight: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a Skyrim Object-Space Normal map (_msn.dds, where N_gltf = (-R, +G, +B))
    into a clean glTF OpenGL Tangent-Space Normal map (2048x2048) aligned to the
    exact sculpted mesh TBN. Uses hybrid low/high frequency projection so RaceMenu
    sculpted silhouettes stay 100% faithful while retaining crisp 4K skin folds & pores.
    Returns (tangent_normal_rgb [0..1], uv_mask).
    """
    bitangents_gltf = np.cross(normals_gltf, tangents_gltf[:, :3]) * tangents_gltf[:, 3:4]
    # Pack T(3), B(3), N(3) = 9 channels and rasterize in UV space
    tbn_attrs = np.concatenate([tangents_gltf[:, :3], bitangents_gltf, normals_gltf], axis=1).astype(np.float32)
    uv_tbn, uv_mask = rasterize_uv_attributes(uvs, tris, tbn_attrs, size)
    uv_tbn = dilate_uv_seams(uv_tbn, uv_mask, iterations=20)

    T = uv_tbn[..., 0:3]
    B = uv_tbn[..., 3:6]
    N = uv_tbn[..., 6:9]
    T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-8)
    B /= np.maximum(np.linalg.norm(B, axis=-1, keepdims=True), 1e-8)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-8)

    if msn_path is None or not msn_path.exists():
        flat = np.zeros((size, size, 3), dtype=np.float32)
        flat[..., 0] = 0.5
        flat[..., 1] = 0.5
        flat[..., 2] = 1.0
        return flat, uv_mask

    msn_im = Image.open(msn_path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    msn_raw = np.asarray(msn_im, dtype=np.float32) / 255.0 * 2.0 - 1.0

    # Calibrated Skyrim MSN -> glTF world normal: N_gltf = (-R, +G, +B)
    n_obj = np.stack([-msn_raw[..., 0], msn_raw[..., 1], msn_raw[..., 2]], axis=-1)
    n_obj /= np.maximum(np.linalg.norm(n_obj, axis=-1, keepdims=True), 1e-8)

    # Project object-space normal into mesh tangent space (T, B, N)
    nx = np.sum(n_obj * T, axis=-1)
    ny = np.sum(n_obj * B, axis=-1)
    nz = np.sum(n_obj * N, axis=-1)

    # Separate low-frequency macro deviation (from RaceMenu sculpt vs base head difference)
    # from high/mid-frequency skin folds, eyelid creases, nasolabial & pore details!
    # Fix Pillow 13 deprecation warning (omit mode kwarg)
    nx_blur = np.asarray(
        Image.fromarray((np.clip(nx * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=18)),
        dtype=np.float32,
    ) / 255.0 * 2.0 - 1.0
    ny_blur = np.asarray(
        Image.fromarray((np.clip(ny * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=18)),
        dtype=np.float32,
    ) / 255.0 * 2.0 - 1.0

    nx_hi = nx - nx_blur
    ny_hi = ny - ny_blur
    # Keep 100% crisp mid/high-freq sculpted detail + controlled macro blend (clamp steep lip/eyelid UV-seam jumps!)
    tx = np.clip((nx_blur * macro_weight + nx_hi * detail_strength), -0.52, 0.52)
    ty = np.clip((ny_blur * macro_weight + ny_hi * detail_strength), -0.52, 0.52)
    tz = np.sqrt(np.maximum(1.0 - tx * tx - ty * ty, 0.25))

    # Metallic OpenPBRSurface.slang / SlabClosure.slang reconstructs:
    #   n = T * normalTS.x + B * normalTS.y + N * normalTS.z
    # Since (T, B, N) is already the exact glTF tangent basis (B along +V),
    # the exact orthonormal projection is (+tx, +ty, +tz) with NO sign flip!
    ts_n = np.stack([tx, ty, tz], axis=-1)
    ts_n /= np.maximum(np.linalg.norm(ts_n, axis=-1, keepdims=True), 1e-8)
    ts_rgb = ts_n * 0.5 + 0.5
    ts_rgb[~uv_mask] = np.array([0.5, 0.5, 1.0], dtype=np.float32)
    ts_rgb = dilate_uv_seams(ts_rgb, uv_mask, iterations=20)
    return np.clip(ts_rgb, 0.0, 1.0), uv_mask


def bake_skin_orm(
    spec_path: Path | None,
    verts_gltf: np.ndarray,
    normals_gltf: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
    size: int = 2048,
    base_roughness_range: tuple[float, float] = (0.34, 0.56),
    is_head: bool = False,
) -> np.ndarray:
    """
    Bake 2048x2048 Linear ORM map:
      R = 3D Geometric Multi-Scale Cavity AO
      G = Physically Grounded Regional Roughness (from Skyrim _s.dds specular map)
      B = 3D Convexity / SSS Curvature Wrap Mask
    """
    v_ao, v_convex = compute_vertex_curvature_and_ao(verts_gltf, normals_gltf, tris.reshape(-1))
    attrs = np.stack([v_ao, v_convex], axis=1).astype(np.float32)
    uv_attr, uv_mask = rasterize_uv_attributes(uvs, tris.reshape(-1), attrs, size)
    uv_attr[~uv_mask, 0] = 1.0
    uv_attr[~uv_mask, 1] = 0.45
    uv_attr = dilate_uv_seams(uv_attr, uv_mask, iterations=20)

    cavity_ao = np.clip(uv_attr[..., 0], 0.30, 1.0)
    sss_mask = np.clip(0.46 + 0.42 * uv_attr[..., 1], 0.28, 1.0)

    r_lo, r_hi = base_roughness_range
    if spec_path is not None and spec_path.exists():
        spec_im = Image.open(spec_path).convert("L").resize((size, size), Image.Resampling.LANCZOS)
        spec = np.asarray(spec_im, dtype=np.float32) / 255.0
        # Normalize valid island specular range [p5..p98] to realistic human satin roughness
        valid_spec = spec[uv_mask]
        if len(valid_spec) > 100:
            p05 = float(np.percentile(valid_spec, 5))
            p98 = float(np.percentile(valid_spec, 98))
            span = max(p98 - p05, 0.08)
            spec_norm = np.clip((spec - p05) / span, 0.0, 1.0)
        else:
            spec_norm = spec
        roughness = r_hi - (r_hi - r_lo) * spec_norm
    else:
        roughness = np.full((size, size), 0.48, dtype=np.float32)

    # Keep cavities matte so deep creases never get fake plastic sheen
    roughness = np.clip(roughness + (1.0 - cavity_ao) * 0.10, 0.26, 0.68)
    orm = np.stack([cavity_ao, roughness, sss_mask], axis=-1)
    orm = dilate_uv_seams(orm, uv_mask, iterations=20)
    return np.clip(orm, 0.0, 1.0)


def composite_head_albedo(
    base_head_path: Path,
    facetint_path: Path | None,
    size: int = 2048,
) -> np.ndarray:
    """
    Composite 4K Skyrim femalehead.dds with RaceMenu baked FaceTint (.dds makeup:
    lipstick, blush, eyeshadow, contour) preserving crisp skin pores & exact tint colors.
    Returns linear-ready sRGB float32 [0..1].
    """
    base_im = Image.open(base_head_path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    base_srgb = np.asarray(base_im, dtype=np.float32) / 255.0
    if facetint_path is None or not facetint_path.exists():
        return base_srgb

    tint_im = Image.open(facetint_path).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    tint_srgb = np.asarray(tint_im, dtype=np.float32) / 255.0

    # Bethesda Creation Engine FaceGen shader formula:
    # Skyrim head textures (femalehead.dds) are authored at ~0.44 sRGB neutral value and
    # multiplied by (2.0 * FaceTint) so neutral tint=0.5 is 1.0x and fair skin tint=0.867
    # brightens to realistic fair skin (~0.76 sRGB) while preserving blush/eyeshadow/lips!
    out_srgb = np.clip(2.0 * base_srgb * tint_srgb, 0.0, 1.0)
    return out_srgb


def match_body_albedo_to_head_neck(
    head_albedo_srgb: np.ndarray,
    body_albedo_srgb: np.ndarray,
    head_uvs: np.ndarray,
    body_uvs: np.ndarray,
    head_neck_idx: np.ndarray,
    body_neck_idx: np.ndarray,
) -> np.ndarray:
    """Color-match body albedo smoothly to head albedo along the exact welded neck ring."""
    if len(head_neck_idx) < 4 or len(body_neck_idx) < 4:
        return body_albedo_srgb
    H, W, _ = head_albedo_srgb.shape
    h_u = head_uvs[head_neck_idx]
    b_u = body_uvs[body_neck_idx]
    hx = np.clip((h_u[:, 0] * (W - 1)).astype(np.int32), 0, W - 1)
    hy = np.clip((h_u[:, 1] * (H - 1)).astype(np.int32), 0, H - 1)
    bx = np.clip((b_u[:, 0] * (W - 1)).astype(np.int32), 0, W - 1)
    by = np.clip((b_u[:, 1] * (H - 1)).astype(np.int32), 0, H - 1)

    h_col = np.median(np.power(np.clip(head_albedo_srgb[hy, hx], 1e-4, 1.0), 2.2), axis=0)
    b_col = np.median(np.power(np.clip(body_albedo_srgb[by, bx], 1e-4, 1.0), 2.2), axis=0)
    # Allow full linear-space skin-tint gain (Skyrim 2*0.867 sRGB = ~3.4x linear!)
    gain = np.clip(h_col / np.maximum(b_col, 1e-3), 0.35, 6.0)
    print(f"  [ColorMatch] Neck seam head->body RGB linear gain: {gain.round(3)}")
    body_lin = np.power(np.clip(body_albedo_srgb, 1e-4, 1.0), 2.2) * gain[None, None, :]
    return np.power(np.clip(body_lin, 0.0, 1.0), 1.0 / 2.2)


# ---------------------------------------------------------------------------
# glTF 2.0 (.glb) Writer (Self-contained with Embedded PNGs & VEC4 Tangents)
# ---------------------------------------------------------------------------

@dataclass
class GlbMeshPart:
    node_name: str
    material_name: str
    verts: np.ndarray       # (V, 3) float32
    normals: np.ndarray     # (V, 3) float32
    tangents: np.ndarray    # (V, 4) float32
    uvs: np.ndarray         # (V, 2) float32
    tris: np.ndarray        # (T, 3) uint32
    base_color_png: bytes | None = None
    normal_png: bytes | None = None
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    roughness_factor: float = 0.5


def png_bytes_from_array(arr: np.ndarray, mode: str = "RGB") -> bytes:
    im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def write_glb(path: Path, parts: list[GlbMeshPart]) -> None:
    bin_chunks = bytearray()
    buffer_views = []
    accessors = []
    images = []
    textures = []
    materials = []
    meshes = []
    nodes = []

    def append_bytes(data: bytes, target: int | None = None) -> int:
        # 4-byte align
        pad = (4 - (len(bin_chunks) % 4)) % 4
        if pad:
            bin_chunks.extend(b"\x00" * pad)
        offset = len(bin_chunks)
        bin_chunks.extend(data)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def append_accessor(arr: np.ndarray, comp_type: int, acc_type: str, target: int, with_minmax: bool = False) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        bv_idx = append_bytes(raw, target=target)
        acc = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(len(arr)),
            "type": acc_type,
        }
        if with_minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def append_texture(png_data: bytes) -> int:
        bv_idx = append_bytes(png_data, target=None)
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        tex_idx = len(textures)
        textures.append({"source": img_idx, "sampler": 0})
        return tex_idx

    mat_name_to_idx: dict[str, int] = {}

    for part in parts:
        if part.material_name not in mat_name_to_idx:
            mat = {
                "name": part.material_name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": list(part.base_color_factor),
                    "metallicFactor": 0.0,
                    "roughnessFactor": float(part.roughness_factor),
                },
                "doubleSided": bool(part.double_sided),
            }
            if part.alpha_mode != "OPAQUE":
                mat["alphaMode"] = part.alpha_mode
                if part.alpha_mode == "MASK":
                    mat["alphaCutoff"] = float(part.alpha_cutoff)
            if part.base_color_png is not None:
                mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": append_texture(part.base_color_png)}
            if part.normal_png is not None:
                mat["normalTexture"] = {"index": append_texture(part.normal_png)}
            mat_name_to_idx[part.material_name] = len(materials)
            materials.append(mat)
        mat_idx = mat_name_to_idx[part.material_name]

        pos_acc = append_accessor(part.verts.astype(np.float32), 5126, "VEC3", 34962, with_minmax=True)
        nrm_acc = append_accessor(part.normals.astype(np.float32), 5126, "VEC3", 34962)
        tan_acc = append_accessor(part.tangents.astype(np.float32), 5126, "VEC4", 34962)
        uv_acc = append_accessor(part.uvs.astype(np.float32), 5126, "VEC2", 34962)
        idx_flat = part.tris.reshape(-1).astype(np.uint32)
        idx_acc = append_accessor(idx_flat, 5125, "SCALAR", 34963)

        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": part.node_name,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": nrm_acc,
                            "TANGENT": tan_acc,
                            "TEXCOORD_0": uv_acc,
                        },
                        "indices": idx_acc,
                        "material": mat_idx,
                    }
                ],
            }
        )
        nodes.append({"name": part.node_name, "mesh": mesh_idx})

    # Pad final binary buffer to 4 bytes
    pad = (4 - (len(bin_chunks) % 4)) % 4
    if pad:
        bin_chunks.extend(b"\x00" * pad)

    gltf = {
        "asset": {"version": "2.0", "generator": "Metallic ConvertSkyrimPresetToHeadGlb.py"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "textures": textures,
        "images": images,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (4 - (len(json_bytes) % 4)) % 4
    if jpad:
        json_bytes += b" " * jpad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)


# ---------------------------------------------------------------------------
# Metallic OpenPBR Material & Scene Generators
# ---------------------------------------------------------------------------

def write_metallic_materials_and_scene(
    out_dir: Path,
    name: str,
    mat_names: list[str],
    has_bust: bool,
    has_brow: bool,
    has_mouth: bool,
    has_lashes: bool = False,
) -> None:
    mat_dir = out_dir / "Materials"
    mat_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reuse BisquePortraitSkin.materialdef as our OpenPBR Skin definition (dual-lobe specular + pores + fuzz + SSS!)
    src_skin_def = REPO_ROOT / "Asset" / "LookDev" / "GroomShowcase" / "Candidates" / "ChestnutLob" / "Materials" / "BisquePortraitSkin.materialdef"
    skin_def = json.loads(src_skin_def.read_text(encoding="utf-8"))
    # Tune defaults cleanly for 4K real human skin texture (preserve full 4K Viper Diamond skin detail + Burley SkinSSS!)
    skin_def["defaults"]["valueParameters"]["0"] = [0.85, 0.85, 0.85, 0.85]  # SSS Weight
    # Disable OpenPBR white Peach Fuzz by default to avoid chalky/whitish grazing halo on fair cheeks.
    skin_def["defaults"]["valueParameters"]["4"] = [0.0, 0.0, 0.0, 0.0]  # Peach Fuzz
    skin_def["defaults"]["valueParameters"]["5"] = [0.22, 0.22, 0.22, 0.22]  # Micro Pore Detail Strength
    skin_def["defaults"]["valueParameters"]["6"] = [1.02, 1.02, 1.02, 1.02]  # Roughness Scale
    (mat_dir / f"{name}Skin.materialdef").write_text(json.dumps(skin_def, indent=4), encoding="utf-8")

    # 2. Wet Glossy Cornea Eye MaterialDef (uses Skyrim 2K eyeinfinity texture + wet coat IOR 1.376!)
    eye_def = {
        "defaults": {
            "featurePolicies": {"metalness": "Auto", "transmission": "Auto"},
            "features": {"alphaMode": "opaque", "doubleSided": False, "unlit": False},
            "parameters": {
                "alphaCutoff": 0.5,
                "baseColor": [1, 1, 1],
                "ior": 1.376,
                "metalness": 0.0,
                "normalScale": 0.85,
                "occlusionStrength": 1.0,
                "opacity": 1.0,
                "roughness": 0.12,
                "specularColor": [1, 1, 1],
                "specularWeight": 1.0,
            },
            "resources": {
                "baseColorTexture": None,
                "normalTexture": None,
            },
            "valueParameters": {},
        },
        "definitionVersion": 1,
        "implementation": "OpenPBR.Value",
        "surfaceProgram": {
            "nodes": {
                "uv": {"op": "uv"},
                "alb": {"op": "textureSampleLinear", "texture": "baseColor", "footprint": "RayCone", "args": [{"ref": "uv"}, 0.0]},
                "eyeN": {
                    "op": "normalMap",
                    "args": [{"op": "textureSampleLinear", "texture": "normal", "footprint": "RayCone", "args": [{"ref": "uv"}, 0.0]}],
                },
                "gn": {"op": "geometryNormal"},
                "gnY": {"op": "swizzle", "components": "yyyy", "args": [{"ref": "gn"}]},
                # Subtle natural upper eyelid cast shadow across top of eyeball
                "lidShadow": {
                    "op": "mix",
                    "args": [
                        [1.0, 1.0, 1.0, 1.0],
                        [0.42, 0.37, 0.36, 1.0],
                        {"op": "smoothstep", "args": [0.18, 0.62, {"ref": "gnY"}]},
                    ],
                },
                "finalAlb": {"op": "mul", "args": [{"ref": "alb"}, {"ref": "lidShadow"}]},
            },
            "outputs": {
                "baseDiffuseRoughness": 0.14,
                "coatIOR": 1.376,
                "coatNormalTS": [0.0, 0.0, 1.0, 0.0],
                "coatRoughness": 0.008,
                "coatWeight": 1.0,
                "normalTS": {"ref": "eyeN"},
                "subsurfaceColor": [0.95, 0.72, 0.64, 1.0],
                "subsurfaceRadius": 0.25,
                "subsurfaceWeight": 0.25,
                "surfaceBaseColor": {"ref": "finalAlb"},
                "surfaceEmission": 0.0,
                "surfaceMetallic": 0.0,
                "surfaceRoughness": 0.10,
            },
            "version": 2,
        },
        "type": "Metallic.MaterialDefinition",
        "version": 1,
    }
    (mat_dir / f"{name}Eye.materialdef").write_text(json.dumps(eye_def, indent=4), encoding="utf-8")

    # 3. Alpha-Masked Eyebrow MaterialDef
    brow_def = {
        "defaults": {
            "featurePolicies": {"metalness": "Auto", "transmission": "Auto"},
            "features": {"alphaMode": "mask", "doubleSided": True, "unlit": False},
            "parameters": {
                "alphaCutoff": 0.28,
                "baseColor": [1, 1, 1],
                "ior": 1.55,
                "metalness": 0.0,
                "normalScale": 0.9,
                "occlusionStrength": 1.0,
                "opacity": 1.0,
                "roughness": 0.58,
                "specularColor": [1, 1, 1],
                "specularWeight": 0.5,
            },
            "resources": {
                "baseColorTexture": None,
                "normalTexture": None,
            },
            "valueParameters": {},
        },
        "definitionVersion": 1,
        "implementation": "OpenPBR.Value",
        "surfaceProgram": {
            "nodes": {
                "uv": {"op": "uv"},
                "alb": {"op": "textureSampleLinear", "texture": "baseColor", "footprint": "RayCone", "args": [{"ref": "uv"}, 0.0]},
                "alpha": {"op": "swizzle", "components": "wwww", "args": [{"ref": "alb"}]},
                "browN": {
                    "op": "normalMap",
                    "args": [{"op": "textureSampleLinear", "texture": "normal", "footprint": "RayCone", "args": [{"ref": "uv"}, 0.0]}],
                },
            },
            "outputs": {
                "normalTS": {"ref": "browN"},
                "surfaceBaseColor": {"ref": "alb"},
                "surfaceEmission": 0.0,
                "surfaceMetallic": 0.0,
                "surfaceRoughness": 0.54,
            },
            "version": 2,
        },
        "type": "Metallic.MaterialDefinition",
        "version": 1,
    }
    (mat_dir / f"{name}Brow.materialdef").write_text(json.dumps(brow_def, indent=4), encoding="utf-8")

    # 3b. Alpha-Masked Eyelash MaterialDef (crisp 2K individual lash strands, zero grey card border!)
    lash_def = {
        "defaults": {
            "featurePolicies": {"metalness": "Auto", "transmission": "Auto"},
            "features": {"alphaMode": "mask", "doubleSided": True, "unlit": False},
            "parameters": {
                "alphaCutoff": 0.26,
                "baseColor": [1, 1, 1],
                "ior": 1.55,
                "metalness": 0.0,
                "normalScale": 1.0,
                "occlusionStrength": 1.0,
                "opacity": 1.0,
                "roughness": 0.42,
                "specularColor": [1, 1, 1],
                "specularWeight": 0.35,
            },
            "resources": {
                "baseColorTexture": None,
            },
            "valueParameters": {},
        },
        "definitionVersion": 1,
        "implementation": "OpenPBR.Value",
        "surfaceProgram": {
            "nodes": {
                "uv": {"op": "uv"},
                "alb": {"op": "textureSampleLinear", "texture": "baseColor", "footprint": "RayCone", "args": [{"ref": "uv"}, 0.0]},
                "alpha": {"op": "swizzle", "components": "wwww", "args": [{"ref": "alb"}]},
            },
            "outputs": {
                "surfaceBaseColor": [0.032, 0.025, 0.022, 1.0],
                "surfaceEmission": 0.0,
                "surfaceMetallic": 0.0,
                "surfaceRoughness": 0.42,
            },
            "version": 2,
        },
        "type": "Metallic.MaterialDefinition",
        "version": 1,
    }
    (mat_dir / f"{name}Lash.materialdef").write_text(json.dumps(lash_def, indent=4), encoding="utf-8")

    def write_mat_inst(fname: str, def_name: str, resources: dict, double_sided: bool = False, alpha_mode: str = "opaque", extra_params: dict | None = None):
        params = {"occlusionStrength": 0.88, "normalScale": 1.0, "ior": 1.4}
        if extra_params:
            params.update(extra_params)
        inst = {
            "definition": f"asset://Materials/{def_name}",
            "definitionVersion": 1,
            "featurePolicies": {},
            "features": {"doubleSided": double_sided, "alphaMode": alpha_mode},
            "parameters": params,
            "parent": None,
            "resources": resources,
            "type": "Metallic.MaterialInstance",
            "valueParameters": {},
            "version": 1,
        }
        (mat_dir / fname).write_text(json.dumps(inst, indent=4), encoding="utf-8")

    write_mat_inst(
        f"{name}HeadSkin.material",
        f"{name}Skin.materialdef",
        {
            "baseColorTexture": f"asset://Textures/{name}_Head_Albedo.png",
            "metallicRoughnessTexture": f"asset://Textures/{name}_Head_ORM.png",
            "normalTexture": f"asset://Textures/{name}_Head_Normal.png",
            "occlusionTexture": f"asset://Textures/{name}_Head_ORM.png",
            "customTexture0": f"asset://Textures/{name}_PoreDetail_Normal.png",
        },
        double_sided=False,
    )
    if has_bust:
        write_mat_inst(
            f"{name}BodySkin.material",
            f"{name}Skin.materialdef",
            {
                "baseColorTexture": f"asset://Textures/{name}_Body_Albedo.png",
                "metallicRoughnessTexture": f"asset://Textures/{name}_Body_ORM.png",
                "normalTexture": f"asset://Textures/{name}_Body_Normal.png",
                "occlusionTexture": f"asset://Textures/{name}_Body_ORM.png",
                "customTexture0": f"asset://Textures/{name}_PoreDetail_Normal.png",
            },
            double_sided=False,
        )
    write_mat_inst(
        f"{name}Eye.material",
        f"{name}Eye.materialdef",
        {
            "baseColorTexture": f"asset://Textures/{name}_Eye_Albedo.png",
            "normalTexture": f"asset://Textures/{name}_Eye_Normal.png",
        },
        double_sided=False,
        extra_params={"ior": 1.376, "normalScale": 0.75},
    )
    if has_lashes:
        write_mat_inst(
            f"{name}Lash.material",
            f"{name}Lash.materialdef",
            {
                "baseColorTexture": f"asset://Textures/{name}_Lash_Albedo.png",
            },
            double_sided=True,
            alpha_mode="mask",
            extra_params={"alphaCutoff": 0.26, "ior": 1.55},
        )
    if has_brow:
        write_mat_inst(
            f"{name}Brow.material",
            f"{name}Brow.materialdef",
            {
                "baseColorTexture": f"asset://Textures/{name}_Brow_Albedo.png",
                "normalTexture": f"asset://Textures/{name}_Brow_Normal.png",
            },
            double_sided=True,
            alpha_mode="mask",
            extra_params={"alphaCutoff": 0.28, "ior": 1.55},
        )

    # 4. Write LookDev SceneDocument referencing the new GLB + OpenPBR material overrides
    # Copy lighting & HDRI setup from GroomLookDev.metallic_scene.json
    ref_scene_path = REPO_ROOT / "Asset" / "LookDev" / "GroomShowcase" / "GroomLookDev.metallic_scene.json"
    ref_scene = json.loads(ref_scene_path.read_text(encoding="utf-8"))
    rel_root = out_dir.relative_to(REPO_ROOT / "Asset" / "LookDev" / "GroomShowcase").as_posix()

    mat_override_map = {
        "HeadSkin": f"asset://Materials/{name}HeadSkin.material",
        "BodySkin": f"asset://Materials/{name}BodySkin.material",
        "Eyes": f"asset://Materials/{name}Eye.material",
        "Lashes": f"asset://Materials/{name}Lash.material",
        "Brows": f"asset://Materials/{name}Brow.material",
    }
    scene_mats = []
    for idx, mname in enumerate(mat_names):
        if mname in mat_override_map:
            scene_mats.append(
                {
                    "sourceId": "main",
                    "materialIndex": idx,
                    "sourceName": mname,
                    "materialAsset": {"uri": mat_override_map[mname], "root": rel_root},
                    "properties": {},
                }
            )

    new_scene = {
        "version": 3,
        "source": f"{rel_root}/{name}.glb",
        "sceneIndex": 0,
        "nodes": [],
        "materials": scene_mats,
        "world": {
            "environment": ref_scene["world"]["environment"],
            "lighting": ref_scene["world"]["lighting"],
            "grooms": [],
        },
    }
    scene_out = REPO_ROOT / "Asset" / "LookDev" / "GroomShowcase" / f"GroomLookDev_{name}.metallic_scene.json"
    scene_out.write_text(json.dumps(new_scene, indent=4), encoding="utf-8")
    print(f"[Scene] Wrote LookDev scene: {scene_out}")


# ---------------------------------------------------------------------------
# Main Conversion Pipeline
# ---------------------------------------------------------------------------

def classify_shape(shape: NifShape) -> str:
    nm = shape.name.lower()
    tx = " ".join(shape.textures).lower()
    if any(k in nm or k in tx for k in ("hair", "coven", "ks hair", "sg hair", "hairline")):
        return "hair"
    if "eye" in nm or "eyes\\" in tx:
        return "eyes"
    if "brow" in nm or "pfb" in nm or "femalebrow" in tx:
        return "brows"
    if "mouth" in nm or "mouthhuman" in tx or "teeth" in nm:
        return "mouth"
    if "head" in nm or "femalehead" in tx or "malehead" in tx:
        return "head"
    return "other"


def find_preset_files(preset_dir: Path, nif_override: Path | None = None):
    if nif_override is not None:
        nif_path = nif_override
    else:
        nifs = sorted(preset_dir.rglob("*.nif"))
        if not nifs:
            raise FileNotFoundError(f"No .nif found under {preset_dir}")
        # Prefer non-blank sculpt .nif if multiple exist
        non_blank = [p for p in nifs if "blank" not in p.stem.lower()]
        nif_path = non_blank[0] if non_blank else nifs[0]

    # Match companion .dds (same stem or any Chargen .dds) and .jslot
    dds_same = nif_path.with_suffix(".dds")
    dds_candidates = sorted(preset_dir.rglob("*.dds"))
    dds_path = dds_same if dds_same.exists() else (dds_candidates[0] if dds_candidates else None)

    jslot_candidates = sorted(preset_dir.rglob("*.jslot"))
    jslot_path = jslot_candidates[0] if jslot_candidates else None
    return nif_path, dds_path, jslot_path


def find_cbbe_body_nifs(mods_root: Path) -> tuple[Path | None, Path | None]:
    for mod_dir in sorted(mods_root.iterdir()):
        if not mod_dir.is_dir():
            continue
        if "cbbe" in mod_dir.name.lower() and "美化前置" in mod_dir.name:
            b0 = mod_dir / "meshes" / "actors" / "character" / "character assets" / "femalebody_0.nif"
            b1 = mod_dir / "meshes" / "actors" / "character" / "character assets" / "femalebody_1.nif"
            if b0.exists() and b1.exists():
                return b0, b1
    # Fallback: search any femalebody_0.nif
    for p in mods_root.rglob("femalebody_0.nif"):
        p1 = p.with_name("femalebody_1.nif")
        if p1.exists():
            return p, p1
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Skyrim SE RaceMenu preset (.nif/.dds/.jslot) to Metallic GLB + OpenPBR assets.")
    parser.add_argument("--preset-dir", type=Path, required=True, help="Path to the MO2 preset mod folder")
    parser.add_argument("--nif", type=Path, default=None, help="Optional explicit .nif path inside preset-dir")
    parser.add_argument("--mods-root", type=Path, default=Path(r"E:\Crimson Sin\MO2\mods"), help="MO2 mods root for resolving loose skin/eye/brow/CBBE assets")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output candidate folder (e.g. Asset/LookDev/GroomShowcase/Candidates/SkyrimAnnie)")
    parser.add_argument("--name", type=str, default="SkyrimPortrait", help="Output asset base name")
    parser.add_argument("--weight", type=float, default=None, help="Override body weight [0..100] (auto-read from .jslot if omitted)")
    parser.add_argument("--tex-size", type=int, default=2048, help="Output skin texture resolution (default 2048)")
    parser.add_argument("--no-cbbe-bust", action="store_true", help="Export head-only without attaching CBBE neck/shoulder bust")
    parser.add_argument("--keep-hair", action="store_true", help="Keep original NIF hair/hairline card meshes")
    parser.add_argument("--groom-lashes", action="store_true", help="Omit flat alpha-cutout eyelash cards from GLB and attach 3D Groom eyelashes instead")
    parser.add_argument("--groom-brows", action="store_true", help="Omit flat alpha-cutout eyebrow cards from GLB and attach 3D Groom eyebrows instead")
    parser.add_argument("--bust-z-cut", type=float, default=103.5, help="Skyrim Z height for horizontal bust cut (default 103.5 = upper chest)")
    parser.add_argument("--bust-x-radius", type=float, default=9.1, help="Skyrim half-width for sculptural shoulder clip (default 9.1)")
    args = parser.parse_args()

    out_dir = args.output_dir if args.output_dir.is_absolute() else (REPO_ROOT / args.output_dir)
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    nif_path, dds_path, jslot_path = find_preset_files(args.preset_dir, args.nif)
    weight = 50.0
    if args.weight is not None:
        weight = float(np.clip(args.weight, 0.0, 100.0))
    elif jslot_path is not None:
        try:
            js = json.loads(jslot_path.read_text(encoding="utf-8", errors="replace"))
            weight = float(np.clip(js.get("actor", {}).get("weight", 50.0), 0.0, 100.0))
        except Exception:
            pass
    w_norm = weight / 100.0

    print(f"[Convert] Preset NIF : {nif_path}")
    print(f"[Convert] FaceTint   : {dds_path}")
    print(f"[Convert] JSlot      : {jslot_path} (weight={weight:.1f})")

    shapes = parse_nif_shapes(nif_path)
    by_kind: dict[str, list[NifShape]] = {"head": [], "eyes": [], "brows": [], "mouth": [], "hair": [], "other": []}
    for s in shapes:
        kind = classify_shape(s)
        by_kind[kind].append(s)
        print(f"  [NIF] {kind:6s} | {s.name:34s} V={len(s.verts):5d} T={len(s.tris):5d} alpha={s.has_alpha}")

    if not by_kind["head"]:
        raise RuntimeError(f"No head shape found in {nif_path}")
    head = by_kind["head"][0]

    # Extract Head bone world transform (NPC Head = bone with inv_origin.z > 100)
    r_head, t_head = np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    for r_b, t_b, _s_b in head.skin_bones:
        inv_orig = -r_b.T @ t_b
        if inv_orig[2] > 100.0:
            r_head, t_head = r_b, t_b
            break

    # Transform bone-local sub-parts (eyes, brows, mouth) into character world space
    for kind in ("eyes", "brows", "mouth"):
        for s in by_kind[kind]:
            if float(s.verts[:, 2].max()) < 40.0 and s.skin_bones:
                r_p, t_p, _ = s.skin_bones[0]
                v_bone = s.verts @ r_p.T + t_p
                s.verts = ((v_bone - t_head) @ r_head).astype(np.float32)

    # Determine canonical eye center & scale to align cleanly with BisquePortrait.glb
    if by_kind["eyes"]:
        eye_v = by_kind["eyes"][0].verts
        eye_center_sky = np.array(
            [0.0, float(eye_v[:, 1].mean()), float(eye_v[:, 2].mean())],
            dtype=np.float32,
        )
    else:
        eye_center_sky = np.array([0.0, 6.8, float(head.verts[:, 2].max()) - 8.3], dtype=np.float32)

    # Scale so skull height (eye_to_top) matches BisquePortrait (~0.437) -> ~0.051
    eye_to_top = max(float(head.verts[:, 2].max() - eye_center_sky[2]), 6.0)
    scale = float(np.clip(0.430 / eye_to_top, 0.044, 0.058))
    print(f"[Align] Eye center (Skyrim) = {eye_center_sky.round(3)}, scale = {scale:.5f}")

    # Optional CBBE neck/shoulder sculptural bust
    bust_data = None
    cap_data = None
    head_neck_idx = np.zeros(0, dtype=np.int32)
    body_neck_idx = np.zeros(0, dtype=np.int32)

    if not args.no_cbbe_bust:
        b0_path, b1_path = find_cbbe_body_nifs(args.mods_root)
        if b0_path and b1_path:
            print(f"[Bust] Loading CBBE weight={weight:.1f} from {b0_path.parent.name}")
            s0 = parse_nif_shapes(b0_path)[0]
            s1 = parse_nif_shapes(b1_path)[0]
            body_v = s0.verts * (1.0 - w_norm) + s1.verts * w_norm
            body_u = s0.uvs.copy()
            body_t = s0.tris.copy()

            # Smooth sculptural bust SDF:
            # 1) Above horizontal chest plane z >= bust_z_cut
            # 2) Within smooth curved shoulder boundary (clips arms cleanly at deltoid/clavicle)
            z_cut = float(args.bust_z_cut)
            x_rad = float(args.bust_x_radius)

            def bust_sdf(pts: np.ndarray) -> np.ndarray:
                # Smooth intersection of bottom plane and rounded shoulder-arm cylinder
                d_z = pts[:, 2] - z_cut
                # Taper shoulder width slightly from upper shoulder (z=111) to lower chest (z=102.8)
                t_z = np.clip((pts[:, 2] - z_cut) / max(112.0 - z_cut, 1.0), 0.0, 1.0)
                max_x = x_rad * (0.86 + 0.14 * np.sin(t_z * math.pi * 0.65))
                d_x = max_x - np.abs(pts[:, 0])
                # Smooth corner rounding near bottom-outer shoulder edge
                k = 1.6
                h = np.clip(0.5 + 0.5 * (d_x - d_z) / k, 0.0, 1.0)
                return d_x * (1.0 - h) + d_z * h - k * h * (1.0 - h)

            bv_clip, bu_clip, bt_clip, b_edges = clip_mesh_by_sdf(body_v, body_u, body_t, bust_sdf)
            print(f"  [Bust] Clipped CBBE bust: V={len(bv_clip)}, T={len(bt_clip)}, boundary_edges={len(b_edges)}")

            # Snap-weld CBBE top neck boundary onto Head bottom neck ring (eliminates micro-gap!)
            head_tree = cKDTree(head.verts)
            dists, nn_idx = head_tree.query(bv_clip)
            seam_mask = (bv_clip[:, 2] > 109.5) & (dists < 0.28)
            seam_body_indices = np.nonzero(seam_mask)[0]
            seam_head_indices = nn_idx[seam_body_indices]
            bv_clip[seam_body_indices] = head.verts[seam_head_indices]
            head_neck_idx = seam_head_indices.astype(np.int32)
            body_neck_idx = seam_body_indices.astype(np.int32)
            print(f"  [Bust] Welded {len(seam_body_indices)} neck-seam vertices (max pre-weld gap={dists[seam_mask].max():.4f})")

            # Build watertight bottom pedestal cap
            cap_v, cap_u, cap_n, cap_t = build_bust_cap(bv_clip, b_edges)
            bust_data = (bv_clip, bu_clip, bt_clip, s0.textures)
            if len(cap_t) > 0:
                cap_data = (cap_v, cap_u, cap_n, cap_t)
        else:
            print("[Bust] Warning: CBBE femalebody_0/1.nif not found; exporting head-only.")

    # Transform Head & Bust to glTF space and compute shared cross-seam smooth normals!
    head_v_gltf = skyrim_to_gltf_pos(head.verts, eye_center_sky, scale)
    if bust_data is not None:
        bv_clip, bu_clip, bt_clip, body_tex_refs = bust_data
        body_v_gltf = skyrim_to_gltf_pos(bv_clip, eye_center_sky, scale)
        # Compute combined welded smooth normals across Head + Bust so neck seam is 100% invisible!
        comb_v = np.vstack([head_v_gltf, body_v_gltf])
        comb_t = np.vstack([head.tris, bt_clip + len(head_v_gltf)])
        comb_n = compute_smooth_normals(comb_v, comb_t)
        head_n_gltf = comb_n[: len(head_v_gltf)]
        body_n_gltf = comb_n[len(head_v_gltf) :]
        body_tan_gltf = compute_mikkt_tangents(body_v_gltf, body_n_gltf, bu_clip, bt_clip)
    else:
        head_n_gltf = compute_smooth_normals(head_v_gltf, head.tris)
        body_v_gltf = body_n_gltf = body_tan_gltf = bu_clip = bt_clip = None
    head_tan_gltf = compute_mikkt_tangents(head_v_gltf, head_n_gltf, head.uvs, head.tris)

    # -----------------------------------------------------------------------
    # Resolve & Bake Textures (2K Albedo, Tangent Normal, ORM, Eye, Brow, Mouth)
    # -----------------------------------------------------------------------
    tsize = args.tex_size

    head_alb_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehead.dds", ("viper", "diamond", "角色皮肤"))
    head_msn_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehead_msn.dds", ("viper", "diamond", "角色皮肤"))
    head_s_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehead_s.dds", ("viper", "diamond", "角色皮肤"))
    print(f"[Tex] Head Albedo : {head_alb_dds}")
    print(f"[Tex] Head MSN    : {head_msn_dds}")
    print(f"[Tex] Head Spec   : {head_s_dds}")

    if head_alb_dds is None:
        raise FileNotFoundError("Could not locate femalehead.dds in MO2 mods root!")

    head_albedo = composite_head_albedo(head_alb_dds, dds_path, size=tsize)
    head_normal, _ = bake_msn_to_tangent_normal(head_msn_dds, head_v_gltf, head_n_gltf, head_tan_gltf, head.uvs, head.tris, size=tsize)
    head_orm = bake_skin_orm(head_s_dds, head_v_gltf, head_n_gltf, head.uvs, head.tris, size=tsize, base_roughness_range=(0.34, 0.54), is_head=True)

    head_alb_png = png_bytes_from_array(head_albedo, "RGB")
    head_nrm_png = png_bytes_from_array(head_normal, "RGB")
    head_orm_png = png_bytes_from_array(head_orm, "RGB")
    (tex_dir / f"{args.name}_Head_Albedo.png").write_bytes(head_alb_png)
    (tex_dir / f"{args.name}_Head_Normal.png").write_bytes(head_nrm_png)
    (tex_dir / f"{args.name}_Head_ORM.png").write_bytes(head_orm_png)

    # Tileable micro-pore detail normal (reuse existing if present or bake)
    pore_src = REPO_ROOT / "Asset" / "LookDev" / "GroomShowcase" / "Candidates" / "ChestnutLob" / "Textures" / "BisquePortrait_PoreDetail_Normal.png"
    pore_dst = tex_dir / f"{args.name}_PoreDetail_Normal.png"
    if pore_src.exists():
        shutil.copy2(pore_src, pore_dst)
    else:
        build_tileable_pore_detail(512).save(pore_dst)

    parts: list[GlbMeshPart] = [
        GlbMeshPart(
            node_name=f"{args.name}_Head",
            material_name="HeadSkin",
            verts=head_v_gltf,
            normals=head_n_gltf,
            tangents=head_tan_gltf,
            uvs=head.uvs,
            tris=head.tris,
            base_color_png=head_alb_png,
            normal_png=head_nrm_png,
            double_sided=False,
            roughness_factor=0.46,
        )
    ]

    if bust_data is not None and body_v_gltf is not None:
        body_alb_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalebody_1.dds", ("viper", "diamond", "角色皮肤"))
        body_msn_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalebody_1_msn.dds", ("viper", "diamond", "角色皮肤"))
        body_s_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalebody_1_s.dds", ("viper", "diamond", "角色皮肤"))
        print(f"[Tex] Body Albedo : {body_alb_dds}")

        body_albedo = np.asarray(
            Image.open(body_alb_dds).convert("RGB").resize((tsize, tsize), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ) / 255.0
        body_albedo = match_body_albedo_to_head_neck(head_albedo, body_albedo, head.uvs, bu_clip, head_neck_idx, body_neck_idx)
        body_normal, _ = bake_msn_to_tangent_normal(body_msn_dds, body_v_gltf, body_n_gltf, body_tan_gltf, bu_clip, bt_clip, size=tsize, detail_strength=0.9, macro_weight=0.25)
        body_orm = bake_skin_orm(body_s_dds, body_v_gltf, body_n_gltf, bu_clip, bt_clip, size=tsize, base_roughness_range=(0.40, 0.58))

        body_alb_png = png_bytes_from_array(body_albedo, "RGB")
        body_nrm_png = png_bytes_from_array(body_normal, "RGB")
        body_orm_png = png_bytes_from_array(body_orm, "RGB")
        (tex_dir / f"{args.name}_Body_Albedo.png").write_bytes(body_alb_png)
        (tex_dir / f"{args.name}_Body_Normal.png").write_bytes(body_nrm_png)
        (tex_dir / f"{args.name}_Body_ORM.png").write_bytes(body_orm_png)

        parts.append(
            GlbMeshPart(
                node_name=f"{args.name}_Bust",
                material_name="BodySkin",
                verts=body_v_gltf,
                normals=body_n_gltf,
                tangents=body_tan_gltf,
                uvs=bu_clip,
                tris=bt_clip,
                base_color_png=body_alb_png,
                normal_png=body_nrm_png,
                double_sided=False,
                roughness_factor=0.50,
            )
        )

    if cap_data is not None:
        cap_v, cap_u, cap_n, cap_t = cap_data
        cap_v_gltf = skyrim_to_gltf_pos(cap_v, eye_center_sky, scale)
        cap_n_gltf = skyrim_to_gltf_dir(cap_n)
        cap_tan_gltf = compute_mikkt_tangents(cap_v_gltf, cap_n_gltf, cap_u, cap_t)
        parts.append(
            GlbMeshPart(
                node_name=f"{args.name}_BustCap",
                material_name="BustCap",
                verts=cap_v_gltf,
                normals=cap_n_gltf,
                tangents=cap_tan_gltf,
                uvs=cap_u,
                tris=cap_t,
                double_sided=True,
                base_color_factor=(0.14, 0.14, 0.15, 1.0),
                roughness_factor=0.72,
            )
        )

    # Eyes + Lashes (split Skyrim eye mesh into opaque eyeball+caruncle vs alpha-masked 2K eyelashes,
    # and drop old DX9 translucent eyelid-shadow hack cards so there are ZERO grey lash frames!)
    has_lashes = False
    if by_kind["eyes"]:
        eye = by_kind["eyes"][0]
        eye_alb_ref = eye.textures[0] if len(eye.textures) > 0 and eye.textures[0] else r"textures\actors\character\eyes\eyeinfinity.dds"
        eye_nrm_ref = eye.textures[1] if len(eye.textures) > 1 and eye.textures[1] else r"textures\actors\character\eyes\eyebrown_n.dds"
        eye_alb_dds = resolve_mo2_texture(args.mods_root, eye_alb_ref, ("eyes of beauty", "美化眼睛"))
        eye_nrm_dds = resolve_mo2_texture(args.mods_root, eye_nrm_ref, ("美化眼睛", "cveo"))
        print(f"[Tex] Eye Albedo  : {eye_alb_dds}")
        print(f"[Tex] Eye Normal  : {eye_nrm_dds}")

        if eye_alb_dds:
            eye_rgba_im = Image.open(eye_alb_dds).convert("RGBA")
            eye_rgb_im = eye_rgba_im.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
            eye_alb_png = png_bytes_from_array(np.asarray(eye_rgb_im, dtype=np.float32) / 255.0, "RGB")
            # Keep full crisp 2K alpha for individual eyelash cutout (with dark natural RGB so mip edges stay dark)
            lash_arr = np.asarray(eye_rgba_im.resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            lash_arr[..., 0] = 0.04
            lash_arr[..., 1] = 0.032
            lash_arr[..., 2] = 0.028
            lash_alb_png = png_bytes_from_array(lash_arr, "RGBA")
        else:
            eye_alb_png = png_bytes_from_array(np.full((64, 64, 3), 0.7, dtype=np.float32), "RGB")
            lash_alb_png = None
        if eye_nrm_dds:
            en_im = Image.open(eye_nrm_dds).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
            eye_nrm_png = png_bytes_from_array(np.asarray(en_im, dtype=np.float32) / 255.0, "RGB")
        else:
            flat = np.zeros((64, 64, 3), dtype=np.float32); flat[..., 0] = 0.5; flat[..., 1] = 0.5; flat[..., 2] = 1.0
            eye_nrm_png = png_bytes_from_array(flat, "RGB")

        (tex_dir / f"{args.name}_Eye_Albedo.png").write_bytes(eye_alb_png)
        (tex_dir / f"{args.name}_Eye_Normal.png").write_bytes(eye_nrm_png)
        if lash_alb_png is not None:
            (tex_dir / f"{args.name}_Lash_Albedo.png").write_bytes(lash_alb_png)

        # Split eye connected components into eyeballs+caruncle vs eyelash cards vs DX9 shadow cards
        n_e = len(eye.verts)
        e0 = np.concatenate([eye.tris[:, 0], eye.tris[:, 1], eye.tris[:, 2]])
        e1 = np.concatenate([eye.tris[:, 1], eye.tris[:, 2], eye.tris[:, 0]])
        adj = csr_matrix((np.ones(len(e0), dtype=np.uint8), (e0, e1)), shape=(n_e, n_e))
        nc, lab = connected_components(adj, directed=False)

        eye_comp_ids: set[int] = set()
        lash_comp_ids: set[int] = set()
        dropped_shadow_comps = 0
        for ci in range(nc):
            m = lab == ci
            up = eye.uvs[m]
            u_min, u_max = float(up[:, 0].min()), float(up[:, 0].max())
            v_min, v_max = float(up[:, 1].min()), float(up[:, 1].max())
            if v_max > 0.68:
                eye_comp_ids.add(ci)  # main eyeball sphere
            elif u_min > 0.80 and v_min > 0.42 and v_max < 0.68:
                eye_comp_ids.add(ci)  # moist rosy caruncle / inner eye corner
            elif u_min > 0.80 and v_max <= 0.52:
                dropped_shadow_comps += 1  # DX9 translucent eyelid-shadow hack card -> drop!
            else:
                lash_comp_ids.add(ci)  # upper/lower individual eyelash alpha-cutout card

        print(f"[EyeSplit] components={nc}: eyeball/caruncle={len(eye_comp_ids)}, lashes={len(lash_comp_ids)}, dropped_shadow_cards={dropped_shadow_comps}")

        def extract_submesh(comp_set: set[int]):
            tri_mask = np.isin(lab[eye.tris[:, 0]], list(comp_set))
            if not np.any(tri_mask):
                return None
            sub_t = eye.tris[tri_mask]
            used, inv = np.unique(sub_t, return_inverse=True)
            sv = skyrim_to_gltf_pos(eye.verts[used], eye_center_sky, scale)
            su = eye.uvs[used]
            st = inv.reshape(-1, 3).astype(np.uint32)
            sn = compute_smooth_normals(sv, st)
            stg = compute_mikkt_tangents(sv, sn, su, st)
            return sv, sn, stg, su, st

        eye_sub = extract_submesh(eye_comp_ids)
        if eye_sub is not None:
            sv, sn, stg, su, st = eye_sub
            parts.append(
                GlbMeshPart(
                    node_name=f"{args.name}_Eyes",
                    material_name="Eyes",
                    verts=sv,
                    normals=sn,
                    tangents=stg,
                    uvs=su,
                    tris=st,
                    base_color_png=eye_alb_png,
                    normal_png=eye_nrm_png,
                    roughness_factor=0.06,
                )
            )
        lash_sub = extract_submesh(lash_comp_ids)
        if lash_sub is not None and lash_alb_png is not None and not args.groom_lashes:
            lv, ln, ltg, lu, lt = lash_sub
            parts.append(
                GlbMeshPart(
                    node_name=f"{args.name}_Lashes",
                    material_name="Lashes",
                    verts=lv,
                    normals=ln,
                    tangents=ltg,
                    uvs=lu,
                    tris=lt,
                    base_color_png=lash_alb_png,
                    alpha_mode="MASK",
                    alpha_cutoff=0.26,
                    double_sided=True,
                    base_color_factor=(0.04, 0.032, 0.028, 1.0),
                    roughness_factor=0.42,
                )
            )
            has_lashes = True

    # Brows
    has_brow = False
    if by_kind["brows"]:
        brow = by_kind["brows"][0]
        brow_alb_ref = brow.textures[0] if len(brow.textures) > 0 and brow.textures[0] else r"textures\actors\character\femalebrows\PDB\PFB\femalebrow_01.dds"
        brow_nrm_ref = brow.textures[1] if len(brow.textures) > 1 and brow.textures[1] else r"textures\actors\character\femalebrows\PDB\PFB\femalebrow_n.dds"
        brow_alb_dds = resolve_mo2_texture(args.mods_root, brow_alb_ref, ("pretty face", "美化毛发"))
        brow_nrm_dds = resolve_mo2_texture(args.mods_root, brow_nrm_ref, ("pretty face", "美化毛发"))
        print(f"[Tex] Brow Albedo : {brow_alb_dds}")

        if brow_alb_dds:
            bm = Image.open(brow_alb_dds).convert("RGBA")
            b_arr = np.asarray(bm, dtype=np.float32) / 255.0
            # Tint brow color gently toward natural dark chestnut/brown (Skyrim tints white/grey brow textures via hairColor!)
            if jslot_path and jslot_path.exists():
                try:
                    hc = int(json.loads(jslot_path.read_text(encoding="utf-8", errors="replace")).get("actor", {}).get("hairColor", 0x3A281E))
                    # Skyrim hairColor is 0xRRGGBB (or 0xAARRGGBB)
                    r_h = ((hc >> 16) & 0xFF) / 255.0
                    g_h = ((hc >> 8) & 0xFF) / 255.0
                    b_h = (hc & 0xFF) / 255.0
                    if max(r_h, g_h, b_h) > 0.04:
                        # Warm natural chestnut-brown tint matching portrait hair (avoid washed-out grey brows)
                        tint = np.clip(np.array([r_h, g_h, b_h], dtype=np.float32) * 0.95 + np.array([0.05, 0.03, 0.02], dtype=np.float32), 0.05, 0.32)
                        b_arr[..., :3] = np.clip(b_arr[..., :3] * tint[None, None, :] * 1.45, 0.0, 1.0)
                except Exception:
                    pass
            brow_alb_png = png_bytes_from_array(b_arr, "RGBA")
            (tex_dir / f"{args.name}_Brow_Albedo.png").write_bytes(brow_alb_png)
            if brow_nrm_dds:
                bn = Image.open(brow_nrm_dds).convert("RGB")
                brow_nrm_png = png_bytes_from_array(np.asarray(bn, dtype=np.float32) / 255.0, "RGB")
            else:
                flat = np.zeros((64, 64, 3), dtype=np.float32); flat[..., 0] = 0.5; flat[..., 1] = 0.5; flat[..., 2] = 1.0
                brow_nrm_png = png_bytes_from_array(flat, "RGB")
            (tex_dir / f"{args.name}_Brow_Normal.png").write_bytes(brow_nrm_png)

            if not args.groom_brows:
                bv = skyrim_to_gltf_pos(brow.verts, eye_center_sky, scale)
                bn_v = compute_smooth_normals(bv, brow.tris)
                bt_v = compute_mikkt_tangents(bv, bn_v, brow.uvs, brow.tris)
                parts.append(
                    GlbMeshPart(
                        node_name=f"{args.name}_Brows",
                        material_name="Brows",
                        verts=bv,
                        normals=bn_v,
                        tangents=bt_v,
                        uvs=brow.uvs,
                        tris=brow.tris,
                        base_color_png=brow_alb_png,
                        normal_png=brow_nrm_png,
                        alpha_mode="MASK",
                        alpha_cutoff=0.28,
                        double_sided=True,
                        roughness_factor=0.58,
                    )
                )
                has_brow = True

    # Mouth (recess gently inside oral cavity and darken so teeth never peek through closed-lip micro-gap!)
    has_mouth = False
    if by_kind["mouth"]:
        mouth = by_kind["mouth"][0]
        m_alb_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\mouth\mouthhuman.dds", ("expressive", "botox"))
        if m_alb_dds:
            mm = Image.open(m_alb_dds).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            m_arr = (np.asarray(mm, dtype=np.float32) / 255.0) * 0.22
            mouth_alb_png = png_bytes_from_array(m_arr, "RGB")
            (tex_dir / f"{args.name}_Mouth_Albedo.png").write_bytes(mouth_alb_png)
        else:
            mouth_alb_png = None
        mouth_v_rec = mouth.verts.copy()
        mouth_v_rec[:, 1] -= 0.26  # recess slightly inward (-Y_sky) behind lip closure
        mv = skyrim_to_gltf_pos(mouth_v_rec, eye_center_sky, scale)
        mn = compute_smooth_normals(mv, mouth.tris)
        mt = compute_mikkt_tangents(mv, mn, mouth.uvs, mouth.tris)
        parts.append(
            GlbMeshPart(
                node_name=f"{args.name}_Mouth",
                material_name="Mouth",
                verts=mv,
                normals=mn,
                tangents=mt,
                uvs=mouth.uvs,
                tris=mouth.tris,
                base_color_png=mouth_alb_png,
                double_sided=True,
                base_color_factor=(0.18, 0.10, 0.10, 1.0),
                roughness_factor=0.82,
            )
        )
        has_mouth = True

    # Optional original NIF hair cards if --keep-hair is set
    if args.keep_hair:
        for h in by_kind["hair"]:
            hv = skyrim_to_gltf_pos(h.verts, eye_center_sky, scale)
            hn = compute_smooth_normals(hv, h.tris)
            ht = compute_mikkt_tangents(hv, hn, h.uvs, h.tris)
            parts.append(
                GlbMeshPart(
                    node_name=f"{args.name}_{h.name}",
                    material_name=f"Hair_{h.name}",
                    verts=hv,
                    normals=hn,
                    tangents=ht,
                    uvs=h.uvs,
                    tris=h.tris,
                    double_sided=True,
                    base_color_factor=(0.24, 0.16, 0.12, 1.0),
                    roughness_factor=0.55,
                )
            )

    glb_path = out_dir / f"{args.name}.glb"
    write_glb(glb_path, parts)
    mat_names = []
    for p in parts:
        if p.material_name not in mat_names:
            mat_names.append(p.material_name)

    write_metallic_materials_and_scene(
        out_dir=out_dir,
        name=args.name,
        mat_names=mat_names,
        has_bust=(bust_data is not None),
        has_brow=has_brow,
        has_mouth=has_mouth,
        has_lashes=has_lashes,
    )

    scene_out = REPO_ROOT / "Asset" / "LookDev" / "GroomShowcase" / f"GroomLookDev_{args.name}.metallic_scene.json"
    companion_grooms: list[dict] = []

    if args.groom_lashes:
        from GenerateSkyrimEyelashGroom import (
            extract_lash_curves_from_nif,
            synthesize_eyelashes,
            write_eyelash_materials_and_json,
            write_eyelash_mgrm_v2,
        )

        lash_name = f"{args.name}Eyelashes"
        lash_dir = out_dir / "Grooms" / lash_name
        lash_dir.mkdir(parents=True, exist_ok=True)
        lash_curves = extract_lash_curves_from_nif(nif_path, eye_center_sky, scale, head_glb=glb_path)
        lash_recs, lash_pts = synthesize_eyelashes(lash_curves, glb_path)
        write_eyelash_mgrm_v2(lash_dir / f"{lash_name}.mgrm", lash_recs, lash_pts, glb_path, scalp_mesh_index=0)
        lash_json = write_eyelash_materials_and_json(lash_dir, lash_name)
        companion_grooms.append(
            {
                "id": 2,
                "name": lash_name,
                "assetPath": lash_json.relative_to(scene_out.parent).as_posix(),
                "visible": True,
            }
        )

    if args.groom_brows and (tex_dir / f"{args.name}_Brow_Albedo.png").exists():
        from GenerateSkyrimEyebrowGroom import (
            extract_brow_mesh_from_nif,
            synthesize_eyebrows,
            write_eyebrow_materials_and_json,
            write_eyebrow_mgrm_v2,
        )

        brow_name = f"{args.name}Eyebrows"
        brow_dir = out_dir / "Grooms" / brow_name
        brow_dir.mkdir(parents=True, exist_ok=True)
        bv_g, bu_g, bt_g = extract_brow_mesh_from_nif(nif_path, eye_center_sky, scale)
        brow_recs, brow_pts = synthesize_eyebrows(
            brow_v=bv_g,
            brow_uv=bu_g,
            brow_tris=bt_g,
            brow_alpha_tex=(tex_dir / f"{args.name}_Brow_Albedo.png"),
            head_glb=glb_path,
        )
        write_eyebrow_mgrm_v2(brow_dir / f"{brow_name}.mgrm", brow_recs, brow_pts, glb_path, scalp_mesh_index=0)
        brow_json = write_eyebrow_materials_and_json(brow_dir, brow_name)
        companion_grooms.append(
            {
                "id": 3,
                "name": brow_name,
                "assetPath": brow_json.relative_to(scene_out.parent).as_posix(),
                "visible": True,
            }
        )

    if companion_grooms:
        sc = json.loads(scene_out.read_text(encoding="utf-8"))
        sc["world"]["grooms"] = companion_grooms
        scene_out.write_text(json.dumps(sc, indent=4), encoding="utf-8")
        print(f"[Scene] Attached 3D facial grooms {[g['name'] for g in companion_grooms]} -> {scene_out}")

    all_v = np.vstack([p.verts for p in parts])
    print(f"\n[Done] Exported {glb_path} ({glb_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  Parts     : {[(p.node_name, len(p.verts), len(p.tris)) for p in parts]}")
    print(f"  Materials : {mat_names}")
    print(f"  glTF BBox : min={all_v.min(axis=0).round(4)} max={all_v.max(axis=0).round(4)}")


if __name__ == "__main__":
    main()
