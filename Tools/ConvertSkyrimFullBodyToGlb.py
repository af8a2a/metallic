#!/usr/bin/env python3
"""
ConvertSkyrimFullBodyToGlb.py — M0 Canonical Metric Full-Body Skyrim Character Exporter.

Assembles a complete, watertight, seam-welded Skyrim SE character in true metric
scale (feet soles at Y = 0.0 m, standing ~1.70 m tall, facing +Z, right-handed):
  - Head + Eyes + Mouth (from RaceMenu sculpted preset .nif + FaceTint .dds + .jslot)
  - CBBE 3BA Body (dual-source: ZARD_BS_Output _0/_1.nif + TRIP .tri, OR BodySlide .osp/.osd/.xml)
  - Hands Redone 3BA / CBBE Hands
  - CBBE Feet
  - 3-Seam precision boundary-ring welding (Neck, L/R Wrists, L/R Ankles) + shared smooth normals
  - Color-matched OpenPBR skin textures across Head -> Body -> Hands -> Feet + _sk.dds SSS modulation
  - Canonical Character Sidecar Package (.mcchar.json + .mcskin.bin + .mcmorph.bin)
    preserving XPMSSE skeleton hierarchy, normalized 4-bone vertex weights, BSDismemberSkinInstance
    body-part triangle tags, seam rings, and metric sparse morphs for M1 clothing fitting & M3 skinning.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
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
from ConvertSkyrimPresetToHeadGlb import (  # noqa: E402
    GlbMeshPart,
    classify_shape,
    composite_head_albedo,
    compute_mikkt_tangents,
    compute_smooth_normals,
    find_preset_files,
    png_bytes_from_array,
    resolve_mo2_texture,
    write_glb,
)
from SkyrimBodyCore import (  # noqa: E402
    DEFAULT_SKYRIM_UNITS_PER_METER,
    BodySlidePreset,
    CanonicalMetricSpace,
    NifRichShape,
    SparseMorph,
    apply_weight_and_trip,
    discover_skyrim_facial_tri,
    evaluate_osp_preset_on_shape,
    parse_bodyslide_preset,
    parse_frtri_morphs,
    parse_nif_full,
    parse_osp,
    parse_trip_tri,
    parse_xpmsse_skeleton,
    write_mcchar_package,
)


# ---------------------------------------------------------------------------
# Topological Open Boundary Detection & Precision Seam Welding
# ---------------------------------------------------------------------------

def find_position_welded_boundary_loops(verts: np.ndarray, tris: np.ndarray) -> list[np.ndarray]:
    """
    Find true topological open boundary loops after welding UV-split duplicate positions.
    Returns a list of original-vertex index arrays (one per open boundary loop),
    including all UV-duplicate vertices sitting on each open loop.
    """
    quant = np.round(verts.astype(np.float64) * 500.0).astype(np.int64)
    _, inv = np.unique(quant, axis=0, return_inverse=True)
    nu = int(inv.max()) + 1
    wt = inv[tris]
    edges = np.vstack([wt[:, [0, 1]], wt[:, [1, 2]], wt[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    # Remove degenerate edges
    edges = edges[edges[:, 0] != edges[:, 1]]
    ue, uc = np.unique(edges, axis=0, return_counts=True)
    open_e = ue[uc == 1]
    if len(open_e) == 0:
        return []

    adj = csr_matrix(
        (
            np.ones(len(open_e) * 2, dtype=np.uint8),
            (
                np.concatenate([open_e[:, 0], open_e[:, 1]]),
                np.concatenate([open_e[:, 1], open_e[:, 0]]),
            ),
        ),
        shape=(nu, nu),
    )
    nc, lab = connected_components(adj, directed=False)
    open_u = np.unique(open_e)
    loops: list[np.ndarray] = []
    for ci in range(nc):
        u_loop = open_u[lab[open_u] == ci]
        if len(u_loop) < 3:
            continue
        orig_mask = np.isin(inv, u_loop)
        loops.append(np.nonzero(orig_mask)[0].astype(np.int32))
    return loops


def weld_boundary_loop_to_target(
    src_verts: np.ndarray,
    src_loop_idx: np.ndarray,
    dst_verts: np.ndarray,
    dst_loop_idx: np.ndarray,
    max_dist: float = 1.2,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Snap src boundary loop vertices onto nearest dst boundary loop vertices.
    Modifies src_verts in place and returns (matched_src_idx, matched_dst_idx, median_gap, max_gap).
    """
    if len(src_loop_idx) == 0 or len(dst_loop_idx) == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 0.0, 0.0
    tree = cKDTree(dst_verts[dst_loop_idx])
    dists, nn = tree.query(src_verts[src_loop_idx])
    valid = dists <= max_dist
    if not np.any(valid):
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 0.0, 0.0
    matched_src = src_loop_idx[valid]
    matched_dst = dst_loop_idx[nn[valid]]
    src_verts[matched_src] = dst_verts[matched_dst]
    return (
        matched_src.astype(np.int32),
        matched_dst.astype(np.int32),
        float(np.median(dists[valid])),
        float(np.max(dists[valid])),
    )


def cap_small_pelvic_loops(
    verts: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
    skin_joints: np.ndarray | None,
    skin_weights: np.ndarray | None,
    tri_body_parts: np.ndarray | None,
    bone_names: list[str],
    loops: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """
    Close the two small anatomical perineal loops (z in [60..72], |x| < 4) on 3BA
    by appending cap-center vertices at the END of the vertex array so indices
    0..N-1 preserve exact 1:1 correspondence with TRIP/OSD morph tables!
    """
    pelvis_bi = 0
    for bi, bn in enumerate(bone_names):
        if "pelvis" in bn.lower():
            pelvis_bi = bi
            break

    # Build oriented boundary edge map on original vertex indices
    quant = np.round(verts.astype(np.float64) * 500.0).astype(np.int64)
    _, inv = np.unique(quant, axis=0, return_inverse=True)

    # Directed half-edges from triangles: (u_a, u_b) -> original (v_a, v_b)
    edge_counts: dict[tuple[int, int], int] = {}
    dir_edges: list[tuple[int, int, int, int]] = []
    for t in tris:
        for a, b in ((int(t[0]), int(t[1])), (int(t[1]), int(t[2])), (int(t[2]), int(t[0]))):
            ua, ub = int(inv[a]), int(inv[b])
            if ua == ub:
                continue
            key = (ua, ub) if ua < ub else (ub, ua)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            dir_edges.append((ua, ub, a, b))

    extra_v = []
    extra_u = []
    extra_t = []
    extra_j = []
    extra_w = []
    extra_bp = []
    v_cursor = len(verts)
    capped_loops = 0

    for loop_idx in loops:
        pts = verts[loop_idx]
        c = pts.mean(axis=0)
        # Identify pelvic interior openings (near midline x~=0, z in [60..73])
        if not (abs(float(c[0])) < 2.5 and 60.0 <= float(c[2]) <= 73.0 and (pts[:, 0].max() - pts[:, 0].min()) < 4.0):
            continue
        u_set = set(int(inv[i]) for i in loop_idx)
        cap_idx = v_cursor
        v_cursor += 1
        extra_v.append(c.astype(np.float32))
        # Pick an actual boundary UV coordinate (never average across split UV islands!)
        extra_u.append(uvs[loop_idx[0]].astype(np.float32))
        extra_j.append(np.array([pelvis_bi, 0, 0, 0], dtype=np.uint16))
        extra_w.append(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        for ua, ub, a, b in dir_edges:
            key = (ua, ub) if ua < ub else (ub, ua)
            if edge_counts.get(key, 0) == 1 and ua in u_set and ub in u_set:
                # Reverse half-edge orientation to stitch consistently outward
                extra_t.append([b, a, cap_idx])
                extra_bp.append(32)
        capped_loops += 1

    if not extra_v:
        return verts, uvs, tris, skin_joints, skin_weights, tri_body_parts, 0

    v_out = np.vstack([verts, np.asarray(extra_v, dtype=np.float32)])
    u_out = np.vstack([uvs, np.asarray(extra_u, dtype=np.float32)])
    t_out = np.vstack([tris, np.asarray(extra_t, dtype=np.uint32)])
    j_out = np.vstack([skin_joints, np.asarray(extra_j, dtype=np.uint16)]) if skin_joints is not None else None
    w_out = np.vstack([skin_weights, np.asarray(extra_w, dtype=np.float32)]) if skin_weights is not None else None
    bp_out = np.concatenate([tri_body_parts, np.asarray(extra_bp, dtype=np.uint16)]) if tri_body_parts is not None else None
    return v_out, u_out, t_out, j_out, w_out, bp_out, capped_loops


# ---------------------------------------------------------------------------
# Metric-Space MSN -> Tangent Normal & Skin ORM (+ _sk.dds SSS Modulation)
# ---------------------------------------------------------------------------

def bake_metric_msn_to_tangent_normal(
    msn_path: Path | None,
    verts_gltf: np.ndarray,
    normals_gltf: np.ndarray,
    tangents_gltf: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
    size: int = 2048,
    detail_strength: float = 0.85,
    macro_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a Skyrim object-space _msn.dds normal map into a glTF tangent-space
    normal map using the canonical metric glTF mesh basis (N, T, B).
    """
    attrs = np.concatenate([normals_gltf, tangents_gltf], axis=1).astype(np.float32)
    uv_basis, uv_mask = rasterize_uv_attributes(uvs, tris.reshape(-1), attrs, size)
    N = uv_basis[..., 0:3]
    T = uv_basis[..., 3:6]
    tw = np.where(uv_basis[..., 6:7] < 0.0, -1.0, 1.0)
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-6)
    T = T - N * np.sum(T * N, axis=-1, keepdims=True)
    T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-6)
    B = np.cross(N, T) * tw

    if msn_path is None or not msn_path.exists():
        flat = np.zeros((size, size, 3), dtype=np.float32)
        flat[..., 0] = 0.5
        flat[..., 1] = 0.5
        flat[..., 2] = 1.0
        return flat, uv_mask

    im = Image.open(msn_path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    raw = np.asarray(im, dtype=np.float32) / 255.0 * 2.0 - 1.0
    # Skyrim MSN (X, Y=front, Z=up) -> glTF (-X, +Z, +Y)
    n_obj = np.empty_like(raw)
    n_obj[..., 0] = -raw[..., 0]
    n_obj[..., 1] = raw[..., 2]
    n_obj[..., 2] = raw[..., 1]
    n_obj /= np.maximum(np.linalg.norm(n_obj, axis=-1, keepdims=True), 1e-6)

    tx = np.sum(n_obj * T, axis=-1)
    ty = np.sum(n_obj * B, axis=-1)
    tz = np.sum(n_obj * N, axis=-1)

    # Verify sign & orient toward +Z
    valid_tz = tz[uv_mask]
    if len(valid_tz) > 100 and float(np.median(valid_tz)) < 0.0:
        tx, ty, tz = -tx, -ty, -tz
    tz = np.maximum(tz, 0.15)
    ts = np.stack([tx, ty, tz], axis=-1)
    ts /= np.maximum(np.linalg.norm(ts, axis=-1, keepdims=True), 1e-6)

    # Separate high-frequency pores/creases from macro MSN deviation so re-sculpted
    # smooth mesh normals never fight macro MSN offsets across seams.
    blur_im = Image.fromarray((np.clip(ts * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius=max(3, size // 180))
    )
    ts_low = np.asarray(blur_im, dtype=np.float32) / 255.0 * 2.0 - 1.0
    ts_hi = ts - ts_low
    out_xy = ts_low[..., :2] * macro_weight + ts_hi[..., :2] * detail_strength
    out_xy = np.clip(out_xy, -0.82, 0.82)
    out_z = np.sqrt(np.maximum(1.0 - np.sum(out_xy * out_xy, axis=-1), 0.08))
    ts_final = np.stack([out_xy[..., 0], out_xy[..., 1], out_z], axis=-1)
    ts_final /= np.maximum(np.linalg.norm(ts_final, axis=-1, keepdims=True), 1e-6)

    ts_rgb = ts_final * 0.5 + 0.5
    ts_rgb[~uv_mask] = np.array([0.5, 0.5, 1.0], dtype=np.float32)
    ts_rgb = dilate_uv_seams(ts_rgb, uv_mask, iterations=20)
    return np.clip(ts_rgb, 0.0, 1.0), uv_mask


def bake_metric_skin_orm(
    spec_path: Path | None,
    sk_path: Path | None,
    verts_gltf: np.ndarray,
    normals_gltf: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
    size: int = 2048,
    base_roughness_range: tuple[float, float] = (0.36, 0.56),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bake Linear ORM map:
      R = Multi-Scale Geometric Cavity AO
      G = Regional Specular Roughness (from _s.dds)
      B = Subsurface Scatter Weight / Thickness (from 3D convexity + Skyrim _sk.dds!)
    """
    v_ao, v_convex = compute_vertex_curvature_and_ao(verts_gltf, normals_gltf, tris.reshape(-1))
    attrs = np.stack([v_ao, v_convex], axis=1).astype(np.float32)
    uv_attr, uv_mask = rasterize_uv_attributes(uvs, tris.reshape(-1), attrs, size)
    uv_attr[~uv_mask, 0] = 1.0
    uv_attr[~uv_mask, 1] = 0.45
    uv_attr = dilate_uv_seams(uv_attr, uv_mask, iterations=20)

    cavity_ao = np.clip(uv_attr[..., 0], 0.30, 1.0)
    sss_mask = np.clip(0.46 + 0.42 * uv_attr[..., 1], 0.28, 1.0)

    # Modulate SSS mask by Skyrim _sk.dds subsurface map if present
    if sk_path is not None and sk_path.exists():
        sk_im = Image.open(sk_path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        sk_arr = np.asarray(sk_im, dtype=np.float32) / 255.0
        # Red channel / luminance encodes warm dermal subsurface intensity in Skyrim _sk maps
        sk_luma = 0.55 * sk_arr[..., 0] + 0.35 * sk_arr[..., 1] + 0.10 * sk_arr[..., 2]
        valid_sk = sk_luma[uv_mask]
        if len(valid_sk) > 100:
            sk_med = max(float(np.median(valid_sk)), 0.1)
            sk_rel = np.clip(sk_luma / sk_med, 0.65, 1.35)
            sss_mask = np.clip(sss_mask * (0.70 + 0.30 * sk_rel), 0.25, 1.0)

    r_lo, r_hi = base_roughness_range
    if spec_path is not None and spec_path.exists():
        spec_im = Image.open(spec_path).convert("L").resize((size, size), Image.Resampling.LANCZOS)
        spec = np.asarray(spec_im, dtype=np.float32) / 255.0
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

    roughness = np.clip(roughness + (1.0 - cavity_ao) * 0.10, 0.26, 0.68)
    orm = np.stack([cavity_ao, roughness, sss_mask], axis=-1)
    orm = dilate_uv_seams(orm, uv_mask, iterations=20)
    return np.clip(orm, 0.0, 1.0), uv_mask


def color_match_texture_across_seam(
    ref_albedo_srgb: np.ndarray,
    dst_albedo_srgb: np.ndarray,
    ref_uvs: np.ndarray,
    dst_uvs: np.ndarray,
    ref_seam_idx: np.ndarray,
    dst_seam_idx: np.ndarray,
    label: str = "Seam",
) -> tuple[np.ndarray, np.ndarray]:
    """Match linear RGB median across an exact welded seam ring."""
    if len(ref_seam_idx) < 4 or len(dst_seam_idx) < 4:
        return dst_albedo_srgb, np.ones(3, dtype=np.float32)
    Hr, Wr, _ = ref_albedo_srgb.shape
    Hd, Wd, _ = dst_albedo_srgb.shape
    ru = ref_uvs[ref_seam_idx]
    du = dst_uvs[dst_seam_idx]
    rx = np.clip((ru[:, 0] * (Wr - 1)).astype(np.int32), 0, Wr - 1)
    ry = np.clip((ru[:, 1] * (Hr - 1)).astype(np.int32), 0, Hr - 1)
    dx = np.clip((du[:, 0] * (Wd - 1)).astype(np.int32), 0, Wd - 1)
    dy = np.clip((du[:, 1] * (Hd - 1)).astype(np.int32), 0, Hd - 1)

    r_col = np.median(np.power(np.clip(ref_albedo_srgb[ry, rx], 1e-4, 1.0), 2.2), axis=0)
    d_col = np.median(np.power(np.clip(dst_albedo_srgb[dy, dx], 1e-4, 1.0), 2.2), axis=0)
    gain = np.clip(r_col / np.maximum(d_col, 1e-3), 0.35, 6.0)
    print(f"  [ColorMatch:{label}] linear RGB gain = {gain.round(3)}")
    dst_lin = np.power(np.clip(dst_albedo_srgb, 1e-4, 1.0), 2.2) * gain[None, None, :]
    return np.power(np.clip(dst_lin, 0.0, 1.0), 1.0 / 2.2), gain.astype(np.float32)


def _v_smoothstep(e0, e1, x):
    """Vectorized Hermite smoothstep supporting both ascending (e0 < e1) and descending (e0 > e1) edges."""
    denom = np.where(np.abs(e1 - e0) > 1e-6, e1 - e0, 1.0)
    t = np.clip((x - e0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def composite_studio_athletic_base(
    body_albedo_srgb: np.ndarray,
    body_normal_rgb: np.ndarray,
    body_orm: np.ndarray,
    body_verts_sky: np.ndarray,
    body_uvs: np.ndarray,
    body_tris_orig: np.ndarray,
    size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Composite a clean, matte charcoal studio athletic mannequin two-piece onto the
    preview Body texture using exact 3D Skyrim body coordinates rasterized to UV
    (using ONLY canonical body triangles so pelvic cap triangles never pollute UVs).
    Leaves neck, shoulders, clavicles, arms, wrists, waist, thighs, calves, ankles,
    and feet 100% pure skin for seam & SSS LookDev verification!
    """
    x = body_verts_sky[:, 0]
    y = body_verts_sky[:, 1]
    z = body_verts_sky[:, 2]
    ax = np.abs(x)

    # 1. Fitted athletic crop top (smooth scoop neck front, clean straight back, excluding arms)
    scoop = 1.6 * np.exp(-((ax / 4.2) ** 2))
    top_upper = np.where(y > 0.0, 99.6 - scoop - 0.14 * np.minimum(ax, 10.0), 97.6)
    top_lower = 86.2
    in_torso_x = _v_smoothstep(12.2, 10.4, ax)
    top_mask_v = _v_smoothstep(top_lower - 0.8, top_lower + 0.5, z) * _v_smoothstep(top_upper + 0.8, top_upper - 0.5, z) * in_torso_x

    # Sleek tapered athletic tank straps (|x| in [5.5..7.2], curving cleanly over trapezius)
    strap_center = 6.25 + 0.04 * np.clip(z - 98.0, 0.0, 12.0)
    strap_half_w = 0.82
    strap_x = _v_smoothstep(strap_half_w + 0.35, strap_half_w - 0.15, np.abs(ax - strap_center))
    strap_z = _v_smoothstep(95.5, 97.0, z) * _v_smoothstep(108.4, 106.8, z)
    strap_mask_v = strap_x * strap_z

    # 2. High-waisted fitted athletic studio shorts (smooth curved waistband & clean leg hem)
    shorts_top = 77.4 - 0.06 * np.minimum(ax, 10.0)
    shorts_bot = 59.6
    shorts_mask_v = _v_smoothstep(shorts_bot - 0.8, shorts_bot + 0.5, z) * _v_smoothstep(shorts_top + 0.8, shorts_top - 0.5, z) * _v_smoothstep(16.2, 14.2, ax)

    v_garment = np.clip(np.maximum.reduce([top_mask_v, strap_mask_v, shorts_mask_v]), 0.0, 1.0).astype(np.float32)
    uv_g, uv_mask = rasterize_uv_attributes(body_uvs, body_tris_orig.reshape(-1), v_garment[:, None], size)
    g = uv_g[..., 0]
    g[~uv_mask] = 0.0
    g = dilate_uv_seams(g[..., None], uv_mask, iterations=14)[..., 0]
    # Smooth in UV space before crisp hem anti-aliasing so waist/hem edges have zero triangle jaggies
    g_blur = np.asarray(
        Image.fromarray((np.clip(g, 0.0, 1.0) * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=max(3, size // 512))),
        dtype=np.float32,
    ) / 255.0
    g = np.clip((g_blur - 0.48) / 0.08 + 0.5, 0.0, 1.0)

    # Soft matte charcoal athletic knit (sRGB ~0.16-0.19, high roughness 0.88, zero SSS & zero coat!)
    yy, xx = np.mgrid[0:size, 0:size]
    weave = 0.006 * np.sin(xx * 0.9) * np.sin(yy * 0.9)
    fabric_col = np.stack(
        [
            np.full((size, size), 0.165, dtype=np.float32) + weave,
            np.full((size, size), 0.172, dtype=np.float32) + weave,
            np.full((size, size), 0.188, dtype=np.float32) + weave,
        ],
        axis=-1,
    )
    out_alb = body_albedo_srgb * (1.0 - g[..., None]) + np.clip(fabric_col, 0.08, 0.28) * g[..., None]
    # Damp skin micro-relief under fabric so athletic knit looks smoothly tailored
    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)
    out_nrm = body_normal_rgb * (1.0 - 0.85 * g[..., None]) + flat_n[None, None, :] * (0.85 * g[..., None])
    out_orm = body_orm.copy()
    out_orm[..., 1] = body_orm[..., 1] * (1.0 - g) + 0.88 * g   # soft matte athletic knit
    out_orm[..., 2] = body_orm[..., 2] * (1.0 - g)              # 0.0 SSS & 0.0 coat on fabric!
    return np.clip(out_alb, 0.0, 1.0), np.clip(out_nrm, 0.0, 1.0), np.clip(out_orm, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Material & Metric Scene Writers (Zero Impact on Existing Portrait Scenes)
# ---------------------------------------------------------------------------

def build_valid_skin_materialdef() -> dict[str, Any]:
    """
    Build an engine-validated OpenPBR.Value MaterialDefinition (surfaceProgram v2)
    derived from the tracked BisquePortraitSkin.materialdef template, tuned for
    Skyrim Annie skin (fuzz=0 to prevent white cheek glow, SSS=0.85, pore=0.22)
    with a skinGate = smoothstep(0.05, 0.20, ormB) so studio fabric (ormB=0) stays
    matte with zero SSS/coat while all skin (ormB>=0.41) gets full OpenPBR Skin!
    """
    tpl_path = REPO_ROOT / "Asset/LookDev/GroomShowcase/Candidates/ChestnutLob/Materials/BisquePortraitSkin.materialdef"
    skin_def = json.loads(tpl_path.read_text(encoding="utf-8"))
    vp = skin_def["defaults"]["valueParameters"]
    vp["0"] = [0.85, 0.85, 0.85, 0.85]  # SSS Weight
    vp["4"] = [0.0, 0.0, 0.0, 0.0]      # Peach Fuzz Weight (0 avoids cheek edge glow)
    vp["5"] = [0.22, 0.22, 0.22, 0.22]  # Pore Detail Strength
    vp["6"] = [1.02, 1.02, 1.02, 1.02]  # Roughness Scale

    nodes = skin_def["surfaceProgram"]["nodes"]
    nodes["skinGate"] = {
        "op": "smoothstep",
        "args": [0.05, 0.20, {"ref": "ormB"}],
    }
    nodes["gatedCoatW"] = {
        "op": "mul",
        "args": [{"ref": "finalCoatW"}, {"ref": "skinGate"}],
    }
    nodes["gatedSssW"] = {
        "op": "mul",
        "args": [{"ref": "pSssW"}, {"ref": "skinGate"}],
    }
    nodes["poreAmp"] = {
        "op": "mul",
        "args": [nodes["poreAmp"], {"ref": "skinGate"}],
    }
    outputs = skin_def["surfaceProgram"]["outputs"]
    outputs["coatWeight"] = {"ref": "gatedCoatW"}
    outputs["subsurfaceWeight"] = {"ref": "gatedSssW"}
    return skin_def


def build_valid_eye_materialdef() -> dict[str, Any]:
    """Build an engine-validated OpenPBR.Value wet-cornea eye MaterialDefinition (surfaceProgram v2)."""
    return {
        "type": "Metallic.MaterialDefinition",
        "version": 1,
        "definitionVersion": 1,
        "implementation": "OpenPBR.Value",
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
            "resources": {"baseColorTexture": None, "normalTexture": None},
            "valueParameters": {},
        },
        "surfaceProgram": {
            "version": 2,
            "nodes": {
                "uv": {"op": "uv"},
                "alb": {
                    "op": "textureSampleLinear",
                    "texture": "baseColor",
                    "footprint": "RayCone",
                    "args": [{"ref": "uv"}, 0.0],
                },
                "eyeN": {
                    "op": "normalMap",
                    "args": [
                        {
                            "op": "textureSampleLinear",
                            "texture": "normal",
                            "footprint": "RayCone",
                            "args": [{"ref": "uv"}, 0.0],
                        }
                    ],
                },
                "gn": {"op": "geometryNormal"},
                "gnY": {"op": "swizzle", "components": "yyyy", "args": [{"ref": "gn"}]},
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
                "subsurfaceRadius": 0.004,
                "subsurfaceWeight": 0.12,
                "surfaceBaseColor": {"ref": "finalAlb"},
                "surfaceEmission": 0.0,
                "surfaceMetallic": 0.0,
                "surfaceRoughness": 0.1,
            },
        },
    }


def write_fullbody_materials_and_scene(
    out_dir: Path,
    scene_path: Path,
    name: str,
    mat_names: list[str],
    height_meters: float,
) -> None:
    mat_dir = out_dir / "Materials"
    mat_dir.mkdir(parents=True, exist_ok=True)
    rel_out_from_scene = out_dir.relative_to(scene_path.parent).as_posix()

    (mat_dir / f"{name}Skin.materialdef").write_text(
        json.dumps(build_valid_skin_materialdef(), indent=4) + "\n", encoding="utf-8"
    )
    (mat_dir / f"{name}Eye.materialdef").write_text(
        json.dumps(build_valid_eye_materialdef(), indent=4) + "\n", encoding="utf-8"
    )

    # Material Instances (HeadSkin, BodySkin, HandsSkin, Eyes)
    def write_skin_inst(inst_name: str, tex_prefix: str):
        inst = {
            "type": "Metallic.MaterialInstance",
            "version": 1,
            "definitionVersion": 1,
            "definition": f"asset://Materials/{name}Skin.materialdef",
            "parent": None,
            "featurePolicies": {},
            "features": {"doubleSided": False, "alphaMode": "opaque"},
            "parameters": {"occlusionStrength": 0.88, "normalScale": 1.0, "ior": 1.4},
            "resources": {
                "baseColorTexture": f"asset://Textures/{name}_{tex_prefix}_Albedo.png",
                "metallicRoughnessTexture": f"asset://Textures/{name}_{tex_prefix}_ORM.png",
                "normalTexture": f"asset://Textures/{name}_{tex_prefix}_Normal.png",
                "occlusionTexture": f"asset://Textures/{name}_{tex_prefix}_ORM.png",
                "customTexture0": f"asset://Textures/{name}_PoreDetail_Normal.png",
            },
            "valueParameters": {},
        }
        (mat_dir / f"{name}{inst_name}.material").write_text(json.dumps(inst, indent=4) + "\n", encoding="utf-8")

    write_skin_inst("HeadSkin", "Head")
    write_skin_inst("BodySkin", "Body")
    write_skin_inst("HandsSkin", "Hands")

    eye_inst = {
        "type": "Metallic.MaterialInstance",
        "version": 1,
        "definitionVersion": 1,
        "definition": f"asset://Materials/{name}Eye.materialdef",
        "parent": None,
        "featurePolicies": {},
        "features": {"doubleSided": False, "alphaMode": "opaque"},
        "parameters": {"normalScale": 0.55},
        "resources": {
            "baseColorTexture": f"asset://Textures/{name}_Eye_Albedo.png",
            "normalTexture": f"asset://Textures/{name}_Eye_Normal.png",
        },
        "valueParameters": {},
    }
    (mat_dir / f"{name}Eye.material").write_text(json.dumps(eye_inst, indent=4) + "\n", encoding="utf-8")

    mat_bindings = []
    mat_map = {
        "HeadSkin": f"asset://Materials/{name}HeadSkin.material",
        "BodySkin": f"asset://Materials/{name}BodySkin.material",
        "HandsSkin": f"asset://Materials/{name}HandsSkin.material",
        "Eyes": f"asset://Materials/{name}Eye.material",
    }
    for idx, mname in enumerate(mat_names):
        if mname in mat_map:
            mat_bindings.append(
                {
                    "sourceId": "main",
                    "materialIndex": idx,
                    "sourceName": mname,
                    "materialAsset": {
                        "uri": mat_map[mname],
                        "root": rel_out_from_scene,
                    },
                    "properties": {},
                }
            )

    # Full-body metric studio lighting (centered around Y ~= 0.95 m, head at Y ~= 1.59 m)
    hdri_rel = Path(
        *[".."] * len(scene_path.parent.relative_to(REPO_ROOT / "Asset").parts),
        "LookDev/WhiteStudio02/white_studio_02_4k.exr",
    ).as_posix()
    # Simplify relative path from scene_path.parent to WhiteStudio02
    try:
        hdri_rel = (REPO_ROOT / "Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr").relative_to(scene_path.parent).as_posix()
    except ValueError:
        import os

        hdri_rel = Path(os.path.relpath(REPO_ROOT / "Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr", scene_path.parent)).as_posix()

    scene_doc = {
        "version": 3,
        "source": f"{rel_out_from_scene}/{name}.glb",
        "sceneIndex": 0,
        "nodes": [],
        "materials": mat_bindings,
        "world": {
            "environment": {
                "enabled": True,
                "path": hdri_rel,
                "colorSpace": "lin_rec709",
                "intensity": 0.62,
                "rotationDegrees": 270.0,
                "visible": True,
            },
            "lighting": {
                "exposureEV100": 0.0,
                "autoExposure": {
                    "enabled": False,
                    "minEV100": -10.0,
                    "maxEV100": 20.0,
                    "compensation": 0.0,
                    "lowPercent": 70.0,
                    "highPercent": 90.0,
                    "histogramMinEV100": -10.0,
                    "histogramMaxEV100": 20.0,
                    "speedUp": 3.0,
                    "speedDown": 1.0,
                    "transitionDistance": 1.5,
                },
                "lights": [
                    {
                        "type": "spot",
                        "name": "Warm Hair & Shoulder Rim Spot",
                        "position": [1.25, 2.20, -1.75],
                        "direction": [-0.464, -0.445, 0.766],
                        "color": [1.0, 0.89, 0.74],
                        "intensity": 5.5,
                        "intensityUnit": "candela",
                        "range": 10.0,
                        "innerConeAngle": 0.42,
                        "outerConeAngle": 0.85,
                        "enabled": True,
                    }
                ],
                "rectLights": [
                    {
                        "name": "Studio Full-Body Key Softbox",
                        "position": [1.65, 2.15, 2.25],
                        "direction": [-0.517, -0.376, -0.769],
                        "color": [1.0, 0.96, 0.90],
                        "width": 1.55,
                        "height": 2.10,
                        "luminance": 6.2,
                        "range": 12.0,
                        "enabled": True,
                    },
                    {
                        "name": "Studio Cool Rim Softbox",
                        "position": [-1.60, 1.55, -1.85],
                        "direction": [0.606, -0.228, 0.762],
                        "color": [0.82, 0.91, 1.0],
                        "width": 1.35,
                        "height": 1.80,
                        "luminance": 3.4,
                        "range": 12.0,
                        "enabled": True,
                    },
                ],
            },
            "grooms": [],
        },
    }
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    scene_path.write_text(json.dumps(scene_doc, indent=4) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Asset Discovery Helpers
# ---------------------------------------------------------------------------

def resolve_body_assets(mods_root: Path, body_source: str, preset_xml_override: Path | None):
    zard_ca = mods_root / "ZARD_BS_Output" / "meshes" / "actors" / "character" / "character assets"
    cbbe_ca = mods_root / "[美化前置] - CBBE身形 - Caliente's Beautiful Bodies Enhancer -CBBE-" / "meshes" / "actors" / "character" / "character assets"
    cba_3ba = mods_root / "[美化前置] - CBBE 3BA"
    xpmsse_skel = mods_root / "[前置] - XP32 Maximum Skeleton Special Extended" / "meshes" / "actors" / "character" / "character assets female" / "skeleton_female.nif"
    ow_preset = mods_root.parent / "overwrite" / "CalienteTools" / "BodySlide" / "SliderPresets" / "!3BA_ZARD_New.xml"

    preset_xml = preset_xml_override if preset_xml_override is not None else (ow_preset if ow_preset.exists() else None)
    ca_dir = zard_ca if (body_source == "trip" and (zard_ca / "femalebody_0.nif").exists()) else cbbe_ca
    return ca_dir, cba_3ba, xpmsse_skel, preset_xml


def patch_existing_mcchar_facial_morphs(
    out_dir: Path,
    name: str,
    mods_root: Path,
    head_tri_override: Path | None,
    mouth_tri_override: Path | None,
) -> None:
    """
    Append/refresh FRTRI003 facial expression morphs ('head' and 'mouth') directly inside an
    existing <Name>.mcchar.json + <Name>.mcmorph.bin without regenerating GLB or materials.
    """
    char_json_path = out_dir / f"{name}.mcchar.json"
    if not char_json_path.is_file():
        raise FileNotFoundError(f"Character manifest not found: {char_json_path}")
    mc = json.loads(char_json_path.read_text(encoding="utf-8"))
    morph_bin_path = out_dir / mc.get("morphBinaryFile", f"{name}.mcmorph.bin")
    old_bytes = morph_bin_path.read_bytes() if morph_bin_path.is_file() else b""
    cs = mc["coordinateSystem"]
    metric_space = CanonicalMetricSpace(
        skyrim_to_meters=float(cs["skyrimToMeters"]),
        ground_z_sky=float(cs["groundZSky"]),
        root_xy_sky=(float(cs["rootXYSky"][0]), float(cs["rootXYSky"][1])),
    )

    part_vcounts = {p["partId"]: int(p["vertexCount"]) for p in mc.get("parts", [])}
    head_nv = part_vcounts.get("head", 0)
    mouth_nv = part_vcounts.get("mouth", 0)
    neck_head_idx = np.array(mc.get("seams", {}).get("neck", {}).get("headIndices", []), dtype=np.int32)

    head_tri = head_tri_override or (discover_skyrim_facial_tri(mods_root, head_nv, "head") if head_nv > 0 else None)
    mouth_tri = mouth_tri_override or (discover_skyrim_facial_tri(mods_root, mouth_nv, "mouth") if mouth_nv > 0 else None)

    new_facial: dict[str, dict[str, SparseMorph]] = {}
    if head_tri is not None and head_nv > 0:
        new_facial["head"] = parse_frtri_morphs(head_tri, expected_vertex_count=head_nv, zero_indices=neck_head_idx)
        print(f"[FacialTRI] Head  : {head_tri} ({len(new_facial['head'])} morphs, nv={head_nv}, neckPinned={len(neck_head_idx)})")
    else:
        print(f"[FacialTRI] Head  : no matching FRTRI003 found for nv={head_nv}")
    if mouth_tri is not None and mouth_nv > 0:
        new_facial["mouth"] = parse_frtri_morphs(mouth_tri, expected_vertex_count=mouth_nv)
        print(f"[FacialTRI] Mouth : {mouth_tri} ({len(new_facial['mouth'])} morphs, nv={mouth_nv})")
    else:
        print(f"[FacialTRI] Mouth : no matching FRTRI003 found for nv={mouth_nv}")

    # Rebuild morph binary cleanly preserving existing non-facial parts (body/hands/feet)
    new_buf = bytearray()
    new_catalog: dict[str, list[dict]] = {}
    old_catalog = mc.get("morphCatalog", {})
    for part_id, entries in old_catalog.items():
        if part_id in ("head", "mouth"):
            continue
        kept: list[dict] = []
        for ent in entries:
            cnt = int(ent["count"])
            ioff = int(ent["indicesByteOffset"])
            doff = int(ent["deltasByteOffset"])
            if cnt <= 0 or ioff + cnt * 4 > len(old_bytes) or doff + cnt * 12 > len(old_bytes):
                continue
            pad = (4 - (len(new_buf) % 4)) % 4
            if pad:
                new_buf.extend(b"\x00" * pad)
            new_ioff = len(new_buf)
            new_buf.extend(old_bytes[ioff : ioff + cnt * 4])
            new_doff = len(new_buf)
            new_buf.extend(old_bytes[doff : doff + cnt * 12])
            kept.append({
                "name": ent["name"],
                "count": cnt,
                "indicesByteOffset": new_ioff,
                "deltasByteOffset": new_doff,
            })
        new_catalog[part_id] = kept

    for part_id, mdict in new_facial.items():
        packed: list[dict] = []
        for mname in sorted(mdict.keys()):
            sm = mdict[mname]
            if len(sm.indices) == 0:
                continue
            pad = (4 - (len(new_buf) % 4)) % 4
            if pad:
                new_buf.extend(b"\x00" * pad)
            idx_off = len(new_buf)
            new_buf.extend(np.ascontiguousarray(sm.indices.astype(np.uint32)).tobytes())
            delta_off = len(new_buf)
            new_buf.extend(np.ascontiguousarray(metric_space.delta_to_gltf(sm.deltas).astype(np.float32)).tobytes())
            packed.append({
                "name": mname,
                "count": int(len(sm.indices)),
                "indicesByteOffset": idx_off,
                "deltasByteOffset": delta_off,
            })
        new_catalog[part_id] = packed

    morph_bin_path.write_bytes(new_buf)
    mc["morphCatalog"] = new_catalog
    mc.setdefault("sourceSpec", {})
    mc["sourceSpec"]["headExpressionTri"] = str(head_tri) if head_tri else None
    mc["sourceSpec"]["mouthExpressionTri"] = str(mouth_tri) if mouth_tri else None
    char_json_path.write_text(json.dumps(mc, indent=2) + "\n", encoding="utf-8")
    print(f"[FacialTRI] Updated {char_json_path.name} & {morph_bin_path.name} ({len(new_buf) / 1e6:.2f} MB)")


# ---------------------------------------------------------------------------
# Main Full-Body Conversion Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Skyrim SE RaceMenu preset + CBBE 3BA full body into canonical metric Metallic GLB + Character Package.")
    parser.add_argument(
        "--preset-dir",
        type=Path,
        default=Path(r"E:\Crimson Sin\MO2\mods\[3BA捏脸预设] - Annie - a High Poly Female Preset"),
        help="RaceMenu head preset mod folder",
    )
    parser.add_argument("--nif", type=Path, default=None, help="Optional explicit head .nif path")
    parser.add_argument("--mods-root", type=Path, default=Path(r"E:\Crimson Sin\MO2\mods"), help="MO2 mods root")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody",
        help="Output folder for .glb, .mcchar/.mcskin/.mcmorph, Textures/, Materials/",
    )
    parser.add_argument(
        "--scene-path",
        type=Path,
        default=None,
        help="Output .metallic_scene.json path (defaults to Asset/LookDev/GroomShowcase/LocalCharacters/<Name>.metallic_scene.json)",
    )
    parser.add_argument("--name", type=str, default="AnnieFullBody", help="Canonical character base name")
    parser.add_argument("--body-source", choices=("trip", "osp"), default="trip", help="Body morph source: 'trip' (ZARD_BS_Output + TRIP .tri) or 'osp' (raw BodySlide .osp/.osd)")
    parser.add_argument("--bodyslide-preset", type=Path, default=None, help="BodySlide Preset XML (defaults to MO2 overwrite !3BA_ZARD_New.xml if present)")
    parser.add_argument("--no-apply-preset", action="store_true", help="Keep Zeroed-Slider base body without applying BodySlide Preset XML on TRIP")
    parser.add_argument("--weight", type=float, default=None, help="Override actor weight [0..100] (auto-read from .jslot if omitted)")
    parser.add_argument("--slider", action="append", default=[], help="Extra slider override in name=value form (repeatable, e.g. --slider Waist=0.15)")
    parser.add_argument("--units-per-meter", type=float, default=DEFAULT_SKYRIM_UNITS_PER_METER, help="Skyrim units per meter (default 77.6 -> ~1.70m female)")
    parser.add_argument("--tex-size", type=int, default=2048, help="Skin texture output resolution (default 2048)")
    parser.add_argument("--modesty-mode", choices=("studio", "none"), default="studio", help="Preview body texture style: 'studio' (matte athletic two-piece + pure _Skin.png backup) or 'none' (pure skin)")
    parser.add_argument("--keep-lash-cards", action="store_true", help="Keep alpha-cutout eyelash cards instead of using 3D Groom eyelashes")
    parser.add_argument("--keep-brow-cards", action="store_true", help="Keep alpha-cutout eyebrow cards instead of using 3D Groom eyebrows")
    parser.add_argument("--head-expr-tri", type=Path, default=None, help="Explicit Skyrim FRTRI003 head expression .tri path (auto-discovered from MO2 if omitted)")
    parser.add_argument("--mouth-expr-tri", type=Path, default=None, help="Explicit Skyrim FRTRI003 mouth expression .tri path (auto-discovered from MO2 if omitted)")
    parser.add_argument("--patch-facial-morphs", action="store_true", help="Only append/refresh head & mouth FRTRI003 facial morphs into existing .mcchar.json + .mcmorph.bin")
    args = parser.parse_args()

    out_dir = args.output_dir if args.output_dir.is_absolute() else (REPO_ROOT / args.output_dir)
    if args.patch_facial_morphs:
        patch_existing_mcchar_facial_morphs(
            out_dir=out_dir,
            name=args.name,
            mods_root=args.mods_root,
            head_tri_override=args.head_expr_tri,
            mouth_tri_override=args.mouth_expr_tri,
        )
        return
    tex_dir = out_dir / "Textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    scene_path = args.scene_path if args.scene_path is not None else (REPO_ROOT / "Asset/LookDev/GroomShowcase/LocalCharacters" / f"{args.name}.metallic_scene.json")
    if not scene_path.is_absolute():
        scene_path = REPO_ROOT / scene_path

    # Parse extra slider overrides
    slider_overrides: dict[str, float] = {}
    for item in args.slider:
        if "=" not in item:
            raise ValueError(f"Invalid --slider '{item}', expected name=value")
        k, v = item.split("=", 1)
        slider_overrides[k.strip()] = float(v.strip())

    # 1. Load RaceMenu Head Preset (.nif / FaceTint .dds / .jslot)
    head_nif, facetint_dds, jslot_path = find_preset_files(args.preset_dir, args.nif)
    weight = 50.0
    if args.weight is not None:
        weight = float(np.clip(args.weight, 0.0, 100.0))
    elif jslot_path is not None:
        try:
            js = json.loads(jslot_path.read_text(encoding="utf-8", errors="replace"))
            weight = float(np.clip(js.get("actor", {}).get("weight", 50.0), 0.0, 100.0))
        except Exception:
            pass

    print(f"[FullBody] Head NIF   : {head_nif}")
    print(f"[FullBody] FaceTint   : {facetint_dds}")
    print(f"[FullBody] JSlot      : {jslot_path} (weight={weight:.2f})")

    head_shapes, _, _ = parse_nif_full(head_nif)
    by_kind: dict[str, list[NifRichShape]] = {"head": [], "eyes": [], "brows": [], "mouth": [], "hair": [], "other": []}
    for s in head_shapes:
        by_kind[classify_shape(s)].append(s)
    if not by_kind["head"]:
        raise RuntimeError(f"No head shape found in {head_nif}")
    head = by_kind["head"][0]

    # Align bone-local head sub-parts (eyes, brows, mouth) to Skyrim world space
    r_head, t_head = np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    for r_b, t_b, _s_b in head.bone_inv_bind:
        inv_orig = -r_b.T @ t_b
        if inv_orig[2] > 100.0:
            r_head, t_head = r_b, t_b
            break

    for kind in ("eyes", "brows", "mouth"):
        for s in by_kind[kind]:
            if float(s.verts[:, 2].max()) < 40.0 and s.bone_inv_bind:
                r_p, t_p, _ = s.bone_inv_bind[0]
                v_bone = s.verts @ r_p.T + t_p
                s.verts = ((v_bone - t_head) @ r_head).astype(np.float32)

    # 2. Load CBBE 3BA Body + Hands Redone + CBBE Feet (Dual-Source: TRIP or OSP/OSD)
    ca_dir, cba_3ba_dir, xpmsse_skel, preset_xml = resolve_body_assets(args.mods_root, args.body_source, args.bodyslide_preset)
    bs_preset: BodySlidePreset | None = None
    if preset_xml is not None and preset_xml.exists():
        loaded_presets = parse_bodyslide_preset(preset_xml)
        if loaded_presets:
            bs_preset = loaded_presets[0]
            print(f"[FullBody] Preset XML : {preset_xml.name} ('{bs_preset.name}', small={len(bs_preset.small)}, big={len(bs_preset.big)})")

    print(f"[FullBody] Body Source: mode={args.body_source}, assets={ca_dir}")

    # Load TRIP morphs (for evaluation AND/OR sidecar export)
    body_trip: dict[str, SparseMorph] = {}
    hands_trip: dict[str, SparseMorph] = {}
    feet_trip: dict[str, SparseMorph] = {}
    if (ca_dir / "femalebody.tri").exists():
        tmap = parse_trip_tri(ca_dir / "femalebody.tri")
        body_trip = tmap.get("3BA") or next(iter(tmap.values()), {})
    if (ca_dir / "femalehands.tri").exists():
        tmap = parse_trip_tri(ca_dir / "femalehands.tri")
        hands_trip = tmap.get("artHands") or next(iter(tmap.values()), {})
    if (ca_dir / "femalefeet.tri").exists():
        tmap = parse_trip_tri(ca_dir / "femalefeet.tri")
        feet_trip = tmap.get("Feet") or next(iter(tmap.values()), {})

    # Always parse base shapes from ca_dir (preserves exact skinning + Hands Redone 3BA + Feet)
    b0_shape = parse_nif_full(ca_dir / "femalebody_0.nif")[0][0]
    b1_shape = parse_nif_full(ca_dir / "femalebody_1.nif")[0][0]
    h0_shape = parse_nif_full(ca_dir / "femalehands_0.nif")[0][0]
    h1_shape = parse_nif_full(ca_dir / "femalehands_1.nif")[0][0]
    f0_shape = parse_nif_full(ca_dir / "femalefeet_0.nif")[0][0]
    f1_shape = parse_nif_full(ca_dir / "femalefeet_1.nif")[0][0]

    if args.body_source == "osp":
        osp_path = cba_3ba_dir / "CalienteTools" / "BodySlide" / "SliderSets" / "SE 3BBB Amazing.osp"
        osp_sets = parse_osp(osp_path)
        body_ss = osp_sets[0]
        sd_roots = [
            cba_3ba_dir / "CalienteTools" / "BodySlide" / "ShapeData",
            args.mods_root / "[美化前置] - CBBE身形 - Caliente's Beautiful Bodies Enhancer -CBBE-" / "CalienteTools" / "BodySlide" / "ShapeData",
        ]
        src_nif = sd_roots[0] / body_ss.data_folder / body_ss.source_file
        src_body_shape = [s for s in parse_nif_full(src_nif)[0] if s.name == "3BA"][0]
        body_v_sky, _zmask = evaluate_osp_preset_on_shape(
            src_body_shape.verts, body_ss, "3BA", sd_roots, bs_preset, weight, slider_overrides
        )
        body_shape = src_body_shape
        # Hands & feet still weight-matched + preset sliders via TRIP
        hands_v_sky = apply_weight_and_trip(h0_shape.verts, h1_shape.verts, weight, hands_trip, bs_preset, slider_overrides, apply_preset_on_zeroed=not args.no_apply_preset)
        feet_v_sky = apply_weight_and_trip(f0_shape.verts, f1_shape.verts, weight, feet_trip, bs_preset, slider_overrides, apply_preset_on_zeroed=not args.no_apply_preset)
    else:
        apply_pr = (bs_preset is not None) and (not args.no_apply_preset)
        body_v_sky = apply_weight_and_trip(b0_shape.verts, b1_shape.verts, weight, body_trip, bs_preset, slider_overrides, apply_preset_on_zeroed=apply_pr)
        hands_v_sky = apply_weight_and_trip(h0_shape.verts, h1_shape.verts, weight, hands_trip, bs_preset, slider_overrides, apply_preset_on_zeroed=apply_pr)
        feet_v_sky = apply_weight_and_trip(f0_shape.verts, f1_shape.verts, weight, feet_trip, bs_preset, slider_overrides, apply_preset_on_zeroed=apply_pr)
        body_shape = b0_shape

    canonical_body_vcount = len(body_v_sky)
    canonical_body_tcount = len(body_shape.tris)

    # 3. Extract Open Boundary Loops & Cap Small Pelvic Loops (Preserving 0..N-1 Vertex Indices!)
    body_loops = find_position_welded_boundary_loops(body_v_sky, body_shape.tris)
    body_v_sky, body_uvs, body_tris, body_joints, body_weights, body_tri_bp, n_capped = cap_small_pelvic_loops(
        body_v_sky,
        body_shape.uvs.copy(),
        body_shape.tris.copy(),
        body_shape.skin_joints.copy() if body_shape.skin_joints is not None else None,
        body_shape.skin_weights.copy() if body_shape.skin_weights is not None else None,
        body_shape.tri_body_parts.copy() if body_shape.tri_body_parts is not None else None,
        body_shape.bone_names,
        body_loops,
    )
    print(f"[Topology] 3BA Body: V={canonical_body_vcount} (+{len(body_v_sky)-canonical_body_vcount} cap verts from {n_capped} loops), T={len(body_tris)}")

    # Recompute remaining open boundary loops (should be strictly Neck, Wrist L/R, Ankle L/R!)
    head_loops = find_position_welded_boundary_loops(head.verts, head.tris)
    body_loops = find_position_welded_boundary_loops(body_v_sky, body_tris)
    hands_loops = find_position_welded_boundary_loops(hands_v_sky, h0_shape.tris)
    feet_loops = find_position_welded_boundary_loops(feet_v_sky, f0_shape.tris)

    def pick_loop(loops: list[np.ndarray], verts: np.ndarray, predicate) -> np.ndarray:
        best = np.zeros(0, dtype=np.int32)
        for lp in loops:
            c = verts[lp].mean(axis=0)
            if predicate(c, verts[lp]):
                if len(lp) > len(best):
                    best = lp
        return best

    head_neck_lp = pick_loop(head_loops, head.verts, lambda c, p: c[2] < 116.0 and abs(c[0]) < 3.0)
    body_neck_lp = pick_loop(body_loops, body_v_sky, lambda c, p: c[2] > 108.0 and abs(c[0]) < 3.0)
    body_wrist_l = pick_loop(body_loops, body_v_sky, lambda c, p: c[0] < -20.0 and 65.0 < c[2] < 90.0)
    body_wrist_r = pick_loop(body_loops, body_v_sky, lambda c, p: c[0] > 20.0 and 65.0 < c[2] < 90.0)
    hands_wrist_l = pick_loop(hands_loops, hands_v_sky, lambda c, p: c[0] < -20.0)
    hands_wrist_r = pick_loop(hands_loops, hands_v_sky, lambda c, p: c[0] > 20.0)
    body_ankle_l = pick_loop(body_loops, body_v_sky, lambda c, p: c[0] < -4.0 and c[2] < 20.0)
    body_ankle_r = pick_loop(body_loops, body_v_sky, lambda c, p: c[0] > 4.0 and c[2] < 20.0)
    feet_ankle_l = pick_loop(feet_loops, feet_v_sky, lambda c, p: c[0] < -4.0 and c[2] > 8.0)
    feet_ankle_r = pick_loop(feet_loops, feet_v_sky, lambda c, p: c[0] > 4.0 and c[2] > 8.0)

    # 4. Three-Seam Precision Snap-Welding (Body->Head at Neck; Hands->Body at Wrists; Feet->Body at Ankles)
    b_neck_idx, h_neck_idx, med_n, max_n = weld_boundary_loop_to_target(body_v_sky, body_neck_lp, head.verts, head_neck_lp, max_dist=1.2)
    hl_idx, bwl_idx, med_wl, max_wl = weld_boundary_loop_to_target(hands_v_sky, hands_wrist_l, body_v_sky, body_wrist_l, max_dist=1.0)
    hr_idx, bwr_idx, med_wr, max_wr = weld_boundary_loop_to_target(hands_v_sky, hands_wrist_r, body_v_sky, body_wrist_r, max_dist=1.0)
    fl_idx, bal_idx, med_al, max_al = weld_boundary_loop_to_target(feet_v_sky, feet_ankle_l, body_v_sky, body_ankle_l, max_dist=1.0)
    fr_idx, bar_idx, med_ar, max_ar = weld_boundary_loop_to_target(feet_v_sky, feet_ankle_r, body_v_sky, body_ankle_r, max_dist=1.0)

    print(f"[Seam:Neck  ] welded {len(b_neck_idx):2d} verts | pre-weld med={med_n:.4f}, max={max_n:.4f} sky")
    print(f"[Seam:WristL] welded {len(hl_idx):2d} verts | pre-weld med={med_wl:.4f}, max={max_wl:.4f} sky")
    print(f"[Seam:WristR] welded {len(hr_idx):2d} verts | pre-weld med={med_wr:.4f}, max={max_wr:.4f} sky")
    print(f"[Seam:AnkleL] welded {len(fl_idx):2d} verts | pre-weld med={med_al:.4f}, max={max_al:.4f} sky")
    print(f"[Seam:AnkleR] welded {len(fr_idx):2d} verts | pre-weld med={med_ar:.4f}, max={max_ar:.4f} sky")

    # 5. Establish Canonical Metric Space (Foot soles at exact Y = 0.0000 m!)
    ground_z_sky = float(feet_v_sky[:, 2].min())
    metric_space = CanonicalMetricSpace(
        skyrim_to_meters=1.0 / float(args.units_per_meter),
        ground_z_sky=ground_z_sky,
        root_xy_sky=(0.0, 0.0),
    )

    head_v = metric_space.pos_to_gltf(head.verts)
    body_v = metric_space.pos_to_gltf(body_v_sky)
    hands_v = metric_space.pos_to_gltf(hands_v_sky)
    feet_v = metric_space.pos_to_gltf(feet_v_sky)

    height_meters = float(head_v[:, 1].max() - feet_v[:, 1].min())
    if by_kind["eyes"]:
        eye_center_sky = np.array(
            [0.0, float(by_kind["eyes"][0].verts[:, 1].mean()), float(by_kind["eyes"][0].verts[:, 2].mean())],
            dtype=np.float32,
        )
    else:
        eye_center_sky = np.array([0.0, 6.8, float(head.verts[:, 2].max()) - 8.3], dtype=np.float32)
    eye_center_gltf = metric_space.pos_to_gltf(eye_center_sky[None, :])[0]
    print(f"[Metric] Height={height_meters:.4f} m, groundZ_sky={ground_z_sky:.4f}, eye_m={eye_center_gltf.round(4)}")

    # 6. Compute Unified Welded Cross-Seam Smooth Normals Across Head + Body + Hands + Feet!
    off_h = 0
    off_b = len(head_v)
    off_ha = off_b + len(body_v)
    off_f = off_ha + len(hands_v)
    comb_v = np.vstack([head_v, body_v, hands_v, feet_v])
    comb_t = np.vstack(
        [
            head.tris + off_h,
            body_tris + off_b,
            h0_shape.tris + off_ha,
            f0_shape.tris + off_f,
        ]
    )
    comb_n = compute_smooth_normals(comb_v, comb_t)
    head_n = comb_n[off_h:off_b]
    body_n = comb_n[off_b:off_ha]
    hands_n = comb_n[off_ha:off_f]
    feet_n = comb_n[off_f:]

    head_tan = compute_mikkt_tangents(head_v, head_n, head.uvs, head.tris)
    body_tan = compute_mikkt_tangents(body_v, body_n, body_uvs, body_tris)
    hands_tan = compute_mikkt_tangents(hands_v, hands_n, h0_shape.uvs, h0_shape.tris)
    feet_tan = compute_mikkt_tangents(feet_v, feet_n, f0_shape.uvs, f0_shape.tris)

    # 7. Bake Matched 2K OpenPBR Skin Textures (Head, Body+Feet, Hands) + _sk.dds SSS!
    tsize = int(args.tex_size)
    skin_pref = ("viper", "diamond", "角色皮肤")

    head_alb_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehead.dds", skin_pref)
    head_msn_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehead_msn.dds", skin_pref)
    head_s_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehead_s.dds", skin_pref)
    head_sk_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehead_sk.dds", skin_pref)

    body_alb_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalebody_1.dds", skin_pref)
    body_msn_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalebody_1_msn.dds", skin_pref)
    body_s_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalebody_1_s.dds", skin_pref)
    body_sk_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalebody_1_sk.dds", skin_pref)

    hands_alb_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehands_1.dds", skin_pref)
    hands_msn_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehands_1_msn.dds", skin_pref)
    hands_s_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehands_1_s.dds", skin_pref)
    hands_sk_dds = resolve_mo2_texture(args.mods_root, r"textures\actors\character\female\femalehands_1_sk.dds", skin_pref)

    print(f"[Tex] Head  : {head_alb_dds} | sk={head_sk_dds is not None}")
    print(f"[Tex] Body  : {body_alb_dds} | sk={body_sk_dds is not None}")
    print(f"[Tex] Hands : {hands_alb_dds} | sk={hands_sk_dds is not None}")

    if head_alb_dds is None or body_alb_dds is None or hands_alb_dds is None:
        raise FileNotFoundError("Missing femalehead / femalebody_1 / femalehands_1 DDS textures in MO2 mods root!")

    # Head textures
    head_albedo = composite_head_albedo(head_alb_dds, facetint_dds, size=tsize)
    head_normal, _ = bake_metric_msn_to_tangent_normal(head_msn_dds, head_v, head_n, head_tan, head.uvs, head.tris, size=tsize)
    head_orm, _ = bake_metric_skin_orm(head_s_dds, head_sk_dds, head_v, head_n, head.uvs, head.tris, size=tsize, base_roughness_range=(0.34, 0.54))

    # Body + Feet share femalebody_1 UV atlas! Use ONLY canonical body tris (exclude synthetic pelvic caps from UV bake!)
    body_tris_orig = body_tris[:canonical_body_tcount]
    bf_v = np.vstack([body_v, feet_v])
    bf_n = np.vstack([body_n, feet_n])
    bf_tan = np.vstack([body_tan, feet_tan])
    bf_uv = np.vstack([body_uvs, f0_shape.uvs])
    bf_tris = np.vstack([body_tris_orig, f0_shape.tris + len(body_v)])

    body_raw_alb = np.asarray(Image.open(body_alb_dds).convert("RGB").resize((tsize, tsize), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    body_skin_alb, neck_gain = color_match_texture_across_seam(head_albedo, body_raw_alb, head.uvs, body_uvs, h_neck_idx, b_neck_idx, label="Neck")
    body_skin_nrm, _ = bake_metric_msn_to_tangent_normal(body_msn_dds, bf_v, bf_n, bf_tan, bf_uv, bf_tris, size=tsize, detail_strength=0.85, macro_weight=0.22)
    body_skin_orm, _ = bake_metric_skin_orm(body_s_dds, body_sk_dds, bf_v, bf_n, bf_uv, bf_tris, size=tsize, base_roughness_range=(0.38, 0.56))

    # Hands textures (color-matched to pure skin Body across BOTH wrists!)
    hands_raw_alb = np.asarray(Image.open(hands_alb_dds).convert("RGB").resize((tsize, tsize), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    all_bw_idx = np.concatenate([bwl_idx, bwr_idx])
    all_hw_idx = np.concatenate([hl_idx, hr_idx])
    hands_albedo, wrist_gain = color_match_texture_across_seam(body_skin_alb, hands_raw_alb, body_uvs, h0_shape.uvs, all_bw_idx, all_hw_idx, label="Wrists")
    hands_normal, _ = bake_metric_msn_to_tangent_normal(hands_msn_dds, hands_v, hands_n, hands_tan, h0_shape.uvs, h0_shape.tris, size=tsize, detail_strength=0.85, macro_weight=0.22)
    hands_orm, _ = bake_metric_skin_orm(hands_s_dds, hands_sk_dds, hands_v, hands_n, h0_shape.uvs, h0_shape.tris, size=tsize, base_roughness_range=(0.38, 0.56))

    # Save pure skin backup (for M1 clothing overlays) and apply studio athletic preview wrap if requested
    body_skin_alb_png = png_bytes_from_array(body_skin_alb, "RGB")
    (tex_dir / f"{args.name}_Body_Albedo_Skin.png").write_bytes(body_skin_alb_png)
    (tex_dir / f"{args.name}_Body_Normal_Skin.png").write_bytes(png_bytes_from_array(body_skin_nrm, "RGB"))
    (tex_dir / f"{args.name}_Body_ORM_Skin.png").write_bytes(png_bytes_from_array(body_skin_orm, "RGB"))

    if args.modesty_mode == "studio":
        body_final_alb, body_normal, body_final_orm = composite_studio_athletic_base(
            body_skin_alb, body_skin_nrm, body_skin_orm, body_v_sky, body_uvs, body_tris_orig, size=tsize
        )
    else:
        body_final_alb, body_normal, body_final_orm = body_skin_alb, body_skin_nrm, body_skin_orm

    head_alb_png = png_bytes_from_array(head_albedo, "RGB")
    head_nrm_png = png_bytes_from_array(head_normal, "RGB")
    head_orm_png = png_bytes_from_array(head_orm, "RGB")
    body_alb_png = png_bytes_from_array(body_final_alb, "RGB")
    body_nrm_png = png_bytes_from_array(body_normal, "RGB")
    body_orm_png = png_bytes_from_array(body_final_orm, "RGB")
    hands_alb_png = png_bytes_from_array(hands_albedo, "RGB")
    hands_nrm_png = png_bytes_from_array(hands_normal, "RGB")
    hands_orm_png = png_bytes_from_array(hands_orm, "RGB")

    (tex_dir / f"{args.name}_Head_Albedo.png").write_bytes(head_alb_png)
    (tex_dir / f"{args.name}_Head_Normal.png").write_bytes(head_nrm_png)
    (tex_dir / f"{args.name}_Head_ORM.png").write_bytes(head_orm_png)
    (tex_dir / f"{args.name}_Body_Albedo.png").write_bytes(body_alb_png)
    (tex_dir / f"{args.name}_Body_Normal.png").write_bytes(body_nrm_png)
    (tex_dir / f"{args.name}_Body_ORM.png").write_bytes(body_orm_png)
    (tex_dir / f"{args.name}_Hands_Albedo.png").write_bytes(hands_alb_png)
    (tex_dir / f"{args.name}_Hands_Normal.png").write_bytes(hands_nrm_png)
    (tex_dir / f"{args.name}_Hands_ORM.png").write_bytes(hands_orm_png)

    pore_src = REPO_ROOT / "Asset/LookDev/GroomShowcase/Candidates/ChestnutLob/Textures/BisquePortrait_PoreDetail_Normal.png"
    pore_dst = tex_dir / f"{args.name}_PoreDetail_Normal.png"
    if pore_src.exists():
        shutil.copy2(pore_src, pore_dst)
    else:
        build_tileable_pore_detail(512).save(pore_dst)

    # 8. Assemble GLB Parts (Head MUST be Mesh 0 so Groom scalpBindings & autoHeadColliders attach to Head!)
    parts: list[GlbMeshPart] = [
        GlbMeshPart(
            node_name=f"{args.name}_Head",
            material_name="HeadSkin",
            verts=head_v,
            normals=head_n,
            tangents=head_tan,
            uvs=head.uvs,
            tris=head.tris,
            base_color_png=head_alb_png,
            normal_png=head_nrm_png,
            double_sided=False,
            roughness_factor=0.46,
        ),
        GlbMeshPart(
            node_name=f"{args.name}_Body",
            material_name="BodySkin",
            verts=body_v,
            normals=body_n,
            tangents=body_tan,
            uvs=body_uvs,
            tris=body_tris,
            base_color_png=body_alb_png,
            normal_png=body_nrm_png,
            double_sided=False,
            roughness_factor=0.48,
        ),
        GlbMeshPart(
            node_name=f"{args.name}_Hands",
            material_name="HandsSkin",
            verts=hands_v,
            normals=hands_n,
            tangents=hands_tan,
            uvs=h0_shape.uvs,
            tris=h0_shape.tris,
            base_color_png=hands_alb_png,
            normal_png=hands_nrm_png,
            double_sided=False,
            roughness_factor=0.48,
        ),
        GlbMeshPart(
            node_name=f"{args.name}_Feet",
            material_name="BodySkin",
            verts=feet_v,
            normals=feet_n,
            tangents=feet_tan,
            uvs=f0_shape.uvs,
            tris=f0_shape.tris,
            base_color_png=body_alb_png,
            normal_png=body_nrm_png,
            double_sided=False,
            roughness_factor=0.48,
        ),
    ]

    part_skins: list[dict] = [
        {
            "partId": "head",
            "nodeName": f"{args.name}_Head",
            "materialName": "HeadSkin",
            "vertexCount": len(head_v),
            "triangleCount": len(head.tris),
            "canonicalSourceVertexCount": len(head_v),
            "boneNames": head.bone_names,
            "skinJoints": head.skin_joints,
            "skinWeights": head.skin_weights,
            "triBodyParts": head.tri_body_parts,
            "defaultBodyPart": 30,
        },
        {
            "partId": "body",
            "nodeName": f"{args.name}_Body",
            "materialName": "BodySkin",
            "vertexCount": len(body_v),
            "triangleCount": len(body_tris),
            "canonicalSourceVertexCount": canonical_body_vcount,
            "boneNames": body_shape.bone_names,
            "skinJoints": body_joints,
            "skinWeights": body_weights,
            "triBodyParts": body_tri_bp,
            "defaultBodyPart": 32,
        },
        {
            "partId": "hands",
            "nodeName": f"{args.name}_Hands",
            "materialName": "HandsSkin",
            "vertexCount": len(hands_v),
            "triangleCount": len(h0_shape.tris),
            "canonicalSourceVertexCount": len(hands_v),
            "boneNames": h0_shape.bone_names,
            "skinJoints": h0_shape.skin_joints,
            "skinWeights": h0_shape.skin_weights,
            "triBodyParts": h0_shape.tri_body_parts,
            "defaultBodyPart": 33,
        },
        {
            "partId": "feet",
            "nodeName": f"{args.name}_Feet",
            "materialName": "BodySkin",
            "vertexCount": len(feet_v),
            "triangleCount": len(f0_shape.tris),
            "canonicalSourceVertexCount": len(feet_v),
            "boneNames": f0_shape.bone_names,
            "skinJoints": f0_shape.skin_joints,
            "skinWeights": f0_shape.skin_weights,
            "triBodyParts": f0_shape.tri_body_parts,
            "defaultBodyPart": 37,
        },
    ]

    # 9. Eyes & Mouth (cleanly split eyeball vs lash cards, drop DX9 shadow cards)
    if by_kind["eyes"]:
        eye = by_kind["eyes"][0]
        eye_alb_ref = eye.textures[0] if len(eye.textures) > 0 and eye.textures[0] else r"textures\actors\character\eyes\eyeinfinity.dds"
        eye_nrm_ref = eye.textures[1] if len(eye.textures) > 1 and eye.textures[1] else r"textures\actors\character\eyes\eyebrown_n.dds"
        eye_alb_dds = resolve_mo2_texture(args.mods_root, eye_alb_ref, ("eyes of beauty", "美化眼睛"))
        eye_nrm_dds = resolve_mo2_texture(args.mods_root, eye_nrm_ref, ("美化眼睛", "cveo"))

        if eye_alb_dds:
            eye_rgba = Image.open(eye_alb_dds).convert("RGBA")
            eye_alb_png = png_bytes_from_array(np.asarray(eye_rgba.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0, "RGB")
            lash_arr = np.asarray(eye_rgba.resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
            lash_arr[..., :3] = np.array([0.04, 0.032, 0.028], dtype=np.float32)
            lash_alb_png = png_bytes_from_array(lash_arr, "RGBA")
        else:
            eye_alb_png = png_bytes_from_array(np.full((64, 64, 3), 0.7, dtype=np.float32), "RGB")
            lash_alb_png = None

        if eye_nrm_dds:
            eye_nrm_png = png_bytes_from_array(np.asarray(Image.open(eye_nrm_dds).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0, "RGB")
        else:
            flat = np.zeros((64, 64, 3), dtype=np.float32)
            flat[..., 0] = 0.5
            flat[..., 1] = 0.5
            flat[..., 2] = 1.0
            eye_nrm_png = png_bytes_from_array(flat, "RGB")

        (tex_dir / f"{args.name}_Eye_Albedo.png").write_bytes(eye_alb_png)
        (tex_dir / f"{args.name}_Eye_Normal.png").write_bytes(eye_nrm_png)

        n_e = len(eye.verts)
        e0 = np.concatenate([eye.tris[:, 0], eye.tris[:, 1], eye.tris[:, 2]])
        e1 = np.concatenate([eye.tris[:, 1], eye.tris[:, 2], eye.tris[:, 0]])
        adj = csr_matrix((np.ones(len(e0), dtype=np.uint8), (e0, e1)), shape=(n_e, n_e))
        nc, lab = connected_components(adj, directed=False)
        eye_cids, lash_cids = set(), set()
        for ci in range(nc):
            up = eye.uvs[lab == ci]
            u_min, v_min, v_max = float(up[:, 0].min()), float(up[:, 1].min()), float(up[:, 1].max())
            if v_max > 0.68 or (u_min > 0.80 and v_min > 0.42 and v_max < 0.68):
                eye_cids.add(ci)
            elif not (u_min > 0.80 and v_max <= 0.52):
                lash_cids.add(ci)

        def extract_eye_sub(cset: set[int]):
            tm = np.isin(lab[eye.tris[:, 0]], list(cset))
            if not np.any(tm):
                return None
            st_raw = eye.tris[tm]
            used, inv = np.unique(st_raw, return_inverse=True)
            sv = metric_space.pos_to_gltf(eye.verts[used])
            su = eye.uvs[used]
            st = inv.reshape(-1, 3).astype(np.uint32)
            sn = compute_smooth_normals(sv, st)
            stg = compute_mikkt_tangents(sv, sn, su, st)
            return sv, sn, stg, su, st, used

        eye_sub = extract_eye_sub(eye_cids)
        if eye_sub is not None:
            sv, sn, stg, su, st, used = eye_sub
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
                    double_sided=False,
                    roughness_factor=0.06,
                )
            )
            part_skins.append(
                {
                    "partId": "eyes",
                    "nodeName": f"{args.name}_Eyes",
                    "materialName": "Eyes",
                    "vertexCount": len(sv),
                    "triangleCount": len(st),
                    "boneNames": eye.bone_names,
                    "skinJoints": eye.skin_joints[used] if eye.skin_joints is not None else None,
                    "skinWeights": eye.skin_weights[used] if eye.skin_weights is not None else None,
                    "defaultBodyPart": 30,
                }
            )
        if args.keep_lash_cards and lash_alb_png is not None:
            lash_sub = extract_eye_sub(lash_cids)
            if lash_sub is not None:
                sv, sn, stg, su, st, _ = lash_sub
                parts.append(
                    GlbMeshPart(
                        node_name=f"{args.name}_Lashes",
                        material_name="Lashes",
                        verts=sv,
                        normals=sn,
                        tangents=stg,
                        uvs=su,
                        tris=st,
                        base_color_png=lash_alb_png,
                        alpha_mode="MASK",
                        alpha_cutoff=0.42,
                        double_sided=True,
                        roughness_factor=0.55,
                    )
                )

    if by_kind["mouth"]:
        mouth = by_kind["mouth"][0]
        mv = metric_space.pos_to_gltf(mouth.verts)
        mn = compute_smooth_normals(mv, mouth.tris)
        mtan = compute_mikkt_tangents(mv, mn, mouth.uvs, mouth.tris)
        parts.append(
            GlbMeshPart(
                node_name=f"{args.name}_Mouth",
                material_name="Mouth",
                verts=mv,
                normals=mn,
                tangents=mtan,
                uvs=mouth.uvs,
                tris=mouth.tris,
                double_sided=False,
                base_color_factor=(0.12, 0.04, 0.04, 1.0),
                roughness_factor=0.65,
            )
        )
        part_skins.append(
            {
                "partId": "mouth",
                "nodeName": f"{args.name}_Mouth",
                "materialName": "Mouth",
                "vertexCount": len(mv),
                "triangleCount": len(mouth.tris),
                "boneNames": mouth.bone_names,
                "skinJoints": mouth.skin_joints,
                "skinWeights": mouth.skin_weights,
                "defaultBodyPart": 44,
            }
        )

    # 10. Write Canonical GLB
    glb_path = out_dir / f"{args.name}.glb"
    write_glb(glb_path, parts)
    mat_order = list(dict.fromkeys(p.material_name for p in parts))
    print(f"[GLB] Wrote {glb_path} ({glb_path.stat().st_size / 1e6:.2f} MB), parts={len(parts)}, mats={mat_order}")

    # 11. Parse XPMSSE Skeleton & Write Canonical Sidecar Package (.mcchar.json + .mcskin.bin + .mcmorph.bin)
    referenced_bones: set[str] = set()
    for ps in part_skins:
        referenced_bones.update(ps.get("boneNames", []))
    bones = parse_xpmsse_skeleton(xpmsse_skel, metric_space, keep_bone_names=referenced_bones, include_3ba_softbody=True)
    print(f"[Skeleton] Exported {len(bones)} canonical XPMSSE bones (referenced={len(referenced_bones)})")

    seam_records = {
        "neck": {
            "bodyIndices": b_neck_idx.tolist(),
            "headIndices": h_neck_idx.tolist(),
            "preWeldMedianSky": round(med_n, 5),
            "preWeldMaxSky": round(max_n, 5),
        },
        "wristL": {
            "handsIndices": hl_idx.tolist(),
            "bodyIndices": bwl_idx.tolist(),
            "preWeldMedianSky": round(med_wl, 5),
            "preWeldMaxSky": round(max_wl, 5),
        },
        "wristR": {
            "handsIndices": hr_idx.tolist(),
            "bodyIndices": bwr_idx.tolist(),
            "preWeldMedianSky": round(med_wr, 5),
            "preWeldMaxSky": round(max_wr, 5),
        },
        "ankleL": {
            "feetIndices": fl_idx.tolist(),
            "bodyIndices": bal_idx.tolist(),
            "preWeldMedianSky": round(med_al, 5),
            "preWeldMaxSky": round(max_al, 5),
        },
        "ankleR": {
            "feetIndices": fr_idx.tolist(),
            "bodyIndices": bar_idx.tolist(),
            "preWeldMedianSky": round(med_ar, 5),
            "preWeldMaxSky": round(max_ar, 5),
        },
    }

    head_expr_tri = args.head_expr_tri or discover_skyrim_facial_tri(args.mods_root, len(head.verts), "head")
    mouth_nv = len(by_kind["mouth"][0].verts) if by_kind["mouth"] else 0
    mouth_expr_tri = args.mouth_expr_tri or (discover_skyrim_facial_tri(args.mods_root, mouth_nv, "mouth") if mouth_nv > 0 else None)
    head_expr_morphs = (
        parse_frtri_morphs(head_expr_tri, expected_vertex_count=len(head.verts), zero_indices=h_neck_idx)
        if head_expr_tri is not None else {}
    )
    mouth_expr_morphs = (
        parse_frtri_morphs(mouth_expr_tri, expected_vertex_count=mouth_nv)
        if mouth_expr_tri is not None and mouth_nv > 0 else {}
    )
    if head_expr_tri is not None:
        print(f"[FacialTRI] Head  : {head_expr_tri} ({len(head_expr_morphs)} morphs)")
    if mouth_expr_tri is not None:
        print(f"[FacialTRI] Mouth : {mouth_expr_tri} ({len(mouth_expr_morphs)} morphs)")

    source_spec = {
        "headPresetDir": str(args.preset_dir),
        "headNif": str(head_nif),
        "headExpressionTri": str(head_expr_tri) if head_expr_tri else None,
        "mouthExpressionTri": str(mouth_expr_tri) if mouth_expr_tri else None,
        "bodySourceMode": args.body_source,
        "bodyAssetsDir": str(ca_dir),
        "bodyslidePresetXml": str(preset_xml) if preset_xml else None,
        "bodyslidePresetName": bs_preset.name if bs_preset else None,
        "presetAppliedOnZeroed": (bs_preset is not None) and (not args.no_apply_preset),
        "actorWeight": weight,
        "sliderOverrides": slider_overrides,
        "skeletonNif": str(xpmsse_skel),
        "modestyMode": args.modesty_mode,
        "colorMatchNeckGain": [round(float(x), 4) for x in neck_gain],
        "colorMatchWristGain": [round(float(x), 4) for x in wrist_gain],
    }

    part_morphs_all = {"body": body_trip, "hands": hands_trip, "feet": feet_trip}
    if head_expr_morphs:
        part_morphs_all["head"] = head_expr_morphs
    if mouth_expr_morphs:
        part_morphs_all["mouth"] = mouth_expr_morphs

    char_json, skin_bin, morph_bin = write_mcchar_package(
        out_dir=out_dir,
        name=args.name,
        body_family="CBBE_3BA",
        metric_space=metric_space,
        source_spec=source_spec,
        bones=bones,
        part_skins=part_skins,
        part_morphs=part_morphs_all,
        seam_records=seam_records,
        height_meters=height_meters,
        eye_center_gltf=eye_center_gltf.tolist(),
        glb_filename=glb_path.name,
    )
    print(f"[Sidecar] Wrote {char_json.name}, {skin_bin.name} ({skin_bin.stat().st_size / 1e6:.2f} MB), {morph_bin.name} ({morph_bin.stat().st_size / 1e6:.2f} MB)")

    # 12. Write Materials & Local Scene Document
    write_fullbody_materials_and_scene(out_dir, scene_path, args.name, mat_order, height_meters)
    print(f"[Scene] Wrote {scene_path}")


if __name__ == "__main__":
    main()
