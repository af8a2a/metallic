#!/usr/bin/env python3
"""
Generate anatomically realistic 3D herringbone-flow Groom eyebrows (.mgrm v2,
guideCount=0 rigid brow-ridge scalpBindings + soft matte-satin Chiang Fiber
materials) sampled directly from a Skyrim SE preset brow mesh & alpha mask
aligned to a target Metallic head GLB (e.g. AnniePortrait.glb).

Replaces low-res alpha-cutout eyebrow cards (which look like razor-edged black
ink stickers in macro closeups) with ~1,360 individually flowed, forehead-hugging,
nonlinearly needle-tapered 3D keratin brow hairs:
  - Exact silhouette fidelity: importance-samples follicle roots directly from
    the 3D Skyrim brow mesh weighted by its RGBA alpha texture, preserving the
    exact sculpted arch, length, and delicate tail taper.
  - Anatomical herringbone flow field:
      * Brow head (s in [0.00, 0.22]): sparser, lighter, sweeping upward & out
        (+55 deg -> +30 deg) for an airy feathered transition into forehead skin.
      * Brow body (s in [0.22, 0.72]): lower margin hairs lift up (+22 deg) and
        upper margin hairs comb down (-16 deg) to converge along the central spine.
      * Brow tail (s in [0.72, 1.00]): converges gracefully along the tapering
        tail arch with shorter, finer wispy fibers.
  - Surface-hugging 3D curve (4 CVs / 3 segments per brow hair): every CV tracks
    the exact curved brow-ridge surface of head_glb (0.6-2.0 mm lift), so hairs
    never float or poke outward like stiff bristles even from low oblique angles.
  - Packed as MGRM v2 with HasScalpBindings ONLY (guideCount = 0): zero wind
    flutter, exact real-time facial tracking, ~4,080 segments total.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "Tools"))
from BuildBisquePortraitSkinTextures import load_glb, read_accessor  # noqa: E402
from ConvertSkyrimPresetToHeadGlb import (  # noqa: E402
    classify_shape,
    compute_smooth_normals,
    parse_nif_shapes,
    skyrim_to_gltf_pos,
)
from CookGroomV2 import (  # noqa: E402
    MGRM_MAGIC,
    MGRM_V2,
    bind_roots_to_scalp,
    read_glb_mesh,
)

FLAG_HAS_SCALP_BINDINGS = 0x2


def extract_brow_mesh_from_nif(
    nif_path: Path,
    eye_center_sky: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract world-aligned glTF (verts, uvs, tris) for the preset's brow shape from .nif."""
    shapes = parse_nif_shapes(nif_path)
    head = None
    brow = None
    for s in shapes:
        k = classify_shape(s)
        if k == "head" and head is None:
            head = s
        elif k == "brows" and brow is None:
            brow = s
    if head is None or brow is None:
        raise RuntimeError(f"Could not find head+brows shapes in {nif_path}")

    r_head, t_head = np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    for r_b, t_b, _s_b in head.skin_bones:
        inv_orig = -r_b.T @ t_b
        if inv_orig[2] > 100.0:
            r_head, t_head = r_b, t_b
            break

    if float(brow.verts[:, 2].max()) < 40.0 and brow.skin_bones:
        r_p, t_p, _ = brow.skin_bones[0]
        v_bone = brow.verts @ r_p.T + t_p
        b_verts = ((v_bone - t_head) @ r_head).astype(np.float32)
    else:
        b_verts = brow.verts

    bv = skyrim_to_gltf_pos(b_verts, eye_center_sky, scale).astype(np.float64)
    return bv, brow.uvs.astype(np.float64), brow.tris.astype(np.int32)


def extract_brow_mesh_from_glb(glb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (verts, uvs, tris) from an existing GLB containing a *_Brows node."""
    gltf, bin_data = load_glb(glb_path)
    brow_nodes = [n for n in gltf["nodes"] if "Brow" in n.get("name", "")]
    if not brow_nodes:
        raise RuntimeError(f"No *_Brows node found in {glb_path}")
    prim = gltf["meshes"][brow_nodes[0]["mesh"]]["primitives"][0]
    bv = read_accessor(gltf, bin_data, prim["attributes"]["POSITION"]).astype(np.float64)
    bu = read_accessor(gltf, bin_data, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
    bt = read_accessor(gltf, bin_data, prim["indices"]).reshape(-1, 3).astype(np.int32)
    return bv, bu, bt


def _sample_bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = img.shape
    fx = np.clip(u, 0.0, 1.0) * (w - 1)
    fy = np.clip(v, 0.0, 1.0) * (h - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = fx - x0
    ty = fy - y0
    return (
        img[y0, x0] * (1.0 - tx) * (1.0 - ty)
        + img[y0, x1] * tx * (1.0 - ty)
        + img[y1, x0] * (1.0 - tx) * ty
        + img[y1, x1] * tx * ty
    )


def _fit_brow_spine(pts_3d: np.ndarray, weights: np.ndarray, sign_x: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit smooth 1D polynomial brow arch centerline y_mid(ax) and local half-height h(ax)
    as a function of lateral coordinate ax = |X| along the brow.
    """
    ax = pts_3d[:, 0] * sign_x
    ay = pts_3d[:, 1]
    ax_min = float(np.percentile(ax, 1))
    ax_max = float(np.percentile(ax, 99))

    # Bin along ax into 12 stations to measure arch centerline & half-width cleanly
    bins = np.linspace(ax_min, ax_max, 13)
    cx_list, cy_list, ch_list = [], [], []
    for k in range(len(bins) - 1):
        m = (ax >= bins[k]) & (ax <= bins[k + 1])
        if np.sum(m) < 8:
            continue
        w = weights[m]
        y_m = ay[m]
        cy = float(np.sum(y_m * w) / max(float(np.sum(w)), 1e-8))
        # Weighted RMS spread -> half-height of the brow silhouette at station k
        spread = math.sqrt(float(np.sum(((y_m - cy) ** 2) * w) / max(float(np.sum(w)), 1e-8)))
        cx_list.append(0.5 * (bins[k] + bins[k + 1]))
        cy_list.append(cy)
        ch_list.append(max(spread * 1.75, 0.0028))

    cx = np.asarray(cx_list, dtype=np.float64)
    cy = np.asarray(cy_list, dtype=np.float64)
    ch = np.asarray(ch_list, dtype=np.float64)

    # Smooth degree-3 arch curve y(s) and degree-2 half-height h(s) over normalized s in [0, 1]
    s_bins = (cx - ax_min) / max(ax_max - ax_min, 1e-6)
    deg_y = min(3, max(1, len(s_bins) - 1))
    deg_h = min(2, max(1, len(s_bins) - 1))
    poly_y = np.polyfit(s_bins, cy, deg=deg_y)
    poly_h = np.polyfit(s_bins, ch, deg=deg_h)
    return np.array([ax_min, ax_max], dtype=np.float64), poly_y, poly_h


def synthesize_eyebrows(
    brow_v: np.ndarray,
    brow_uv: np.ndarray,
    brow_tris: np.ndarray,
    brow_alpha_tex: Path,
    head_glb: Path,
    hairs_per_brow: int = 920,
    points_per_hair: int = 4,
    seed: int = 20261211,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesize 3D anatomically flowed, forehead-hugging, needle-tapered eyebrows
    directly inside the exact painted alpha silhouette of brow_alpha_tex.
    """
    rng = np.random.default_rng(seed)

    # Load target head mesh (index 0) for exact brow-ridge conforming & surface normals
    head_v, head_idx = read_glb_mesh(head_glb, 0)
    head_tris = head_idx.reshape(-1, 3)
    head_n = compute_smooth_normals(head_v.astype(np.float32), head_tris).astype(np.float64)
    head_tree = cKDTree(head_v)

    # Load brow alpha mask (smoothly normalize so soft feathered brow edges sample naturally)
    im = np.asarray(Image.open(brow_alpha_tex).convert("RGBA"), dtype=np.float32) / 255.0
    alpha = im[..., 3].astype(np.float64)
    p99 = float(np.percentile(alpha[alpha > 0.05], 99)) if np.any(alpha > 0.05) else 1.0
    alpha_norm = np.clip(alpha / max(p99, 0.25), 0.0, 1.0)

    # Precompute triangle areas and split triangles by side (Right X>0, Left X<0)
    v0 = brow_v[brow_tris[:, 0]]
    v1 = brow_v[brow_tris[:, 1]]
    v2 = brow_v[brow_tris[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tri_centers = (v0 + v1 + v2) / 3.0

    # Fast conservative filter: keep triangles that have non-zero alpha anywhere on 7 sample points
    u0 = brow_uv[brow_tris[:, 0]]
    u1 = brow_uv[brow_tris[:, 1]]
    u2 = brow_uv[brow_tris[:, 2]]
    tri_max_a = np.zeros(len(brow_tris), dtype=np.float64)
    for b0, b1 in ((1, 0), (0, 1), (0, 0), (0.5, 0.5), (0.5, 0), (0, 0.5), (1 / 3, 1 / 3)):
        b2 = 1.0 - b0 - b1
        us = b0 * u0 + b1 * u1 + b2 * u2
        tri_max_a = np.maximum(tri_max_a, _sample_bilinear(alpha_norm, us[:, 0], us[:, 1]))

    t_vals = np.linspace(0.0, 1.0, points_per_hair, dtype=np.float64)
    strand_pts_list: list[np.ndarray] = []
    strand_nrm_list: list[np.ndarray] = []
    strand_mat_list: list[int] = []
    strand_opa_list: list[float] = []

    for side_name, sign_x in (("right", 1.0), ("left", -1.0)):
        side_mask = (tri_max_a > 0.04) & ((tri_centers[:, 0] * sign_x) > 0.0)
        side_tidx = np.nonzero(side_mask)[0]
        if len(side_tidx) == 0:
            continue

        # Area-weighted oversampling on active triangles, then importance-accept by alpha**1.20
        areas_s = tri_areas[side_tidx] * np.maximum(tri_max_a[side_tidx], 0.08)
        probs = areas_s / areas_s.sum()

        n_cand = hairs_per_brow * 32
        chosen_local = rng.choice(len(side_tidx), size=n_cand, p=probs)
        chosen_t = side_tidx[chosen_local]

        # Uniform random barycentrics inside triangles
        r1 = np.sqrt(rng.random(n_cand))
        r2 = rng.random(n_cand)
        w0 = 1.0 - r1
        w1 = r1 * (1.0 - r2)
        w2 = r1 * r2

        cand_p = w0[:, None] * v0[chosen_t] + w1[:, None] * v1[chosen_t] + w2[:, None] * v2[chosen_t]
        cand_uv = w0[:, None] * u0[chosen_t] + w1[:, None] * u1[chosen_t] + w2[:, None] * u2[chosen_t]
        cand_a = _sample_bilinear(alpha_norm, cand_uv[:, 0], cand_uv[:, 1])

        # Fit exact brow arch centerline & local half-height on all valid alpha > 0.14 points
        fit_mask = cand_a > 0.14
        ax_bounds, poly_y, poly_h = _fit_brow_spine(cand_p[fit_mask], cand_a[fit_mask], sign_x)
        ax_min, ax_max = float(ax_bounds[0]), float(ax_bounds[1])
        ax_span = max(ax_max - ax_min, 1e-6)
        poly_dy = np.polyder(poly_y)

        # Compute normalized brow coordinates (s along brow, v_norm across brow height)
        cand_s = np.clip((cand_p[:, 0] * sign_x - ax_min) / ax_span, 0.0, 1.0)
        cand_yc = np.polyval(poly_y, cand_s)
        cand_hc = np.maximum(np.polyval(poly_h, cand_s), 0.0025)
        cand_vn = np.clip((cand_p[:, 1] - cand_yc) / cand_hc, -1.6, 1.6)

        # Natural anatomical density modulation:
        #   - Soft airy brow head (s < 0.22): sparser so brow head fades naturally into skin!
        #   - Rich defined central spine & arch (s in [0.22, 0.84], |v_norm| < 0.55)
        #   - Soft feathered upper/lower perimeter & graceful tapering tail
        head_fade = 0.44 + 0.56 * np.clip(cand_s / 0.24, 0.0, 1.0) ** 0.85
        tail_fade = 1.0 - 0.18 * np.clip((cand_s - 0.84) / 0.16, 0.0, 1.0) ** 1.3
        accept_prob = np.clip((cand_a ** 1.25) * head_fade * tail_fade, 0.0, 1.0)
        keep = (cand_a > 0.08) & (rng.random(n_cand) < accept_prob)
        kept_idx = np.nonzero(keep)[0]
        if len(kept_idx) > hairs_per_brow:
            # Stratified pick preserving natural density
            kept_idx = rng.choice(kept_idx, size=hairs_per_brow, replace=False)

        pts_r = cand_p[kept_idx]
        s_arr = cand_s[kept_idx]
        vn_arr = cand_vn[kept_idx]
        a_arr = cand_a[kept_idx]

        # Snap every root cleanly onto the curved brow-ridge surface of head_glb
        _, h_nn = head_tree.query(pts_r)
        skin_p = head_v[h_nn]
        skin_n = head_n[h_nn]
        skin_n /= np.maximum(np.linalg.norm(skin_n, axis=1, keepdims=True), 1e-8)

        # Helper: project any 3D point onto exact forehead surface + desired normal lift
        def conform_to_forehead(p_in: np.ndarray, lift: float) -> np.ndarray:
            _, idx = head_tree.query(p_in)
            sp = head_v[idx]
            sn = head_n[idx]
            sn_len = max(float(np.linalg.norm(sn)), 1e-8)
            sn = sn / sn_len
            # Keep tangential displacement along surface, replace normal distance with exact target lift
            delta = p_in - sp
            d_n = float(np.dot(delta, sn))
            return p_in + (lift - d_n) * sn

        lat_vec = np.array([sign_x, 0.0, 0.0], dtype=np.float64)
        up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        for i in range(len(pts_r)):
            s = float(s_arr[i])
            vn = float(vn_arr[i])
            aval = float(a_arr[i])
            n0 = skin_n[i]

            # Local tangent plane basis on curved forehead skin
            # Project lateral +X (or -X) and +Y onto local skin tangent plane
            t_lat = lat_vec - n0 * float(np.dot(lat_vec, n0))
            t_lat /= max(float(np.linalg.norm(t_lat)), 1e-8)
            t_up = up_vec - n0 * float(np.dot(up_vec, n0))
            t_up /= max(float(np.linalg.norm(t_up)), 1e-8)

            # Local brow arch slope dy/dx along the sculpted brow curve
            dy_ds = float(np.polyval(poly_dy, s))
            dy_dx = dy_ds / ax_span
            t_arch = t_lat + dy_dx * t_up
            t_arch /= max(float(np.linalg.norm(t_arch)), 1e-8)
            # In-surface perpendicular pointing upward across brow width
            t_across = np.cross(n0, t_arch) * sign_x
            if float(np.dot(t_across, t_up)) < 0.0:
                t_across = -t_across
            t_across /= max(float(np.linalg.norm(t_across)), 1e-8)

            # --- Anatomical Eyebrow Herringbone Flow Angle (radians relative to brow arch tangent) ---
            # 1) Brow head (s < 0.24): sweeps UPWARD & gently outward (+62 deg -> +18 deg)
            head_w = max(0.0, 1.0 - s / 0.26) ** 1.45
            ang_head = math.radians(58.0) * head_w

            # 2) Herringbone convergence along brow body (s in [0.15, 0.78]):
            #    lower brow hairs (vn < 0) sweep UP toward spine; upper hairs (vn > 0) comb DOWN toward spine!
            body_w = (1.0 - head_w) * max(0.0, 1.0 - max(0.0, (s - 0.72) / 0.28))
            if vn < 0.0:
                ang_conv = math.radians(28.0) * min(1.0, abs(vn)) * body_w
            else:
                ang_conv = -math.radians(22.0) * min(1.0, abs(vn)) * body_w

            # 3) Brow tail (s > 0.72): smoothly aligns along the graceful downward-tapering tail arch
            ang_jitter = math.radians(rng.uniform(-9.5, 9.5))
            flow_ang = ang_head + ang_conv + ang_jitter

            d0 = math.cos(flow_ang) * t_arch + math.sin(flow_ang) * t_across
            d0 /= max(float(np.linalg.norm(d0)), 1e-8)

            # Gentle tip relaxation toward arch tangent (natural eyebrow hairs curve smoothly toward the ridge!)
            tip_ang = flow_ang * 0.52 + math.radians(rng.uniform(-4.5, 4.5))
            d1 = math.cos(tip_ang) * t_arch + math.sin(tip_ang) * t_across
            d1 /= max(float(np.linalg.norm(d1)), 1e-8)

            # Anatomical hair length (short & delicate at head/tail/edges, lush 6.5-9.5mm along body)
            edge_fac = max(0.45, 1.0 - 0.38 * min(1.0, abs(vn)))
            head_len_fac = 0.68 + 0.32 * min(1.0, s / 0.22)
            tail_len_fac = 1.0 - 0.36 * max(0.0, (s - 0.70) / 0.30)
            # Subtle natural growth-phase variation (primary + short filling under-hairs)
            phase_mul = rng.uniform(0.55, 0.80) if rng.random() < 0.28 else rng.uniform(0.84, 1.16)
            hair_len = 0.0245 * edge_fac * head_len_fac * tail_len_fac * phase_mul

            # Shift root slightly backward along -d0 so the hair's *visual center* lies squarely inside
            # the sculpted brow silhouette (prevents hairs from overflowing past the upper/outer border!)
            root_anchor = conform_to_forehead(pts_r[i] - 0.32 * hair_len * d0, lift=-0.00055)

            # Build 4 forehead-hugging CVs along curved brow ridge (lift 0.7 -> 1.6 -> 1.1 mm)
            lift_scale = rng.uniform(0.82, 1.18)
            lifts = (-0.00055, 0.00095 * lift_scale, 0.00155 * lift_scale, 0.00110 * lift_scale)
            pts_3d = np.empty((points_per_hair, 3), dtype=np.float64)
            pts_3d[0] = root_anchor
            curr = root_anchor.copy()
            step_len = hair_len / (points_per_hair - 1)
            for k in range(1, points_per_hair):
                frac = k / float(points_per_hair - 1)
                dk = (1.0 - frac) * d0 + frac * d1
                dk /= max(float(np.linalg.norm(dk)), 1e-8)
                curr = conform_to_forehead(curr + dk * step_len, lift=lifts[k])
                pts_3d[k] = curr

            # Fine organic radius & soft perimeter/head/tail feathering (enriched central spine
            # for crisp portrait readability while keeping head/borders/tail softly feathered)
            is_soft = (s < 0.20) or (s > 0.86) or (abs(vn) > 0.72) or (aval < 0.34) or (rng.random() < 0.24)
            if is_soft:
                r_root = rng.uniform(0.00014, 0.00020)
                mat_id = 1
                opa_base = rng.uniform(0.50, 0.76)
                if s < 0.15:
                    opa_base *= 0.65 + 0.35 * (s / 0.15)
                opa = float(np.clip(opa_base, 0.34, 0.82))
            else:
                r_root = rng.uniform(0.00020, 0.00029)
                mat_id = 0
                opa = float(rng.uniform(0.76, 0.92))

            # Nonlinear gossamer needle-tapered brow hair tip (root firm -> razor-fine feathered tip)
            taper = (1.0 - 0.24 * (t_vals ** 1.1)) * (1.0 - 0.88 * (t_vals ** 2.0))
            rads = (r_root * taper).astype(np.float32)

            packed = np.empty((points_per_hair, 4), dtype=np.float32)
            packed[:, :3] = pts_3d.astype(np.float32)
            packed[:, 3] = rads

            strand_pts_list.append(packed)
            strand_nrm_list.append(n0.astype(np.float32))
            strand_mat_list.append(mat_id)
            strand_opa_list.append(opa)

    n_strands = len(strand_pts_list)
    flat_pts = np.concatenate(strand_pts_list, axis=0)
    records = np.zeros(
        n_strands,
        dtype=np.dtype(
            [
                ("id", "<u4"),
                ("material", "<u4"),
                ("opacity", "<f4"),
                ("nx", "<f4"),
                ("ny", "<f4"),
                ("nz", "<f4"),
                ("pointOffset", "<u4"),
                ("pointCount", "<u4"),
            ]
        ),
    )
    records["id"] = np.arange(95000, 95000 + n_strands, dtype=np.uint32)
    records["material"] = np.asarray(strand_mat_list, dtype=np.uint32)
    records["opacity"] = np.asarray(strand_opa_list, dtype=np.float32)
    nrms = np.vstack(strand_nrm_list)
    records["nx"] = nrms[:, 0]
    records["ny"] = nrms[:, 1]
    records["nz"] = nrms[:, 2]
    records["pointOffset"] = np.arange(0, n_strands * points_per_hair, points_per_hair, dtype=np.uint32)
    records["pointCount"] = points_per_hair

    return records, flat_pts


def write_eyebrow_mgrm_v2(
    mgrm_path: Path,
    records: np.ndarray,
    flat_pts: np.ndarray,
    head_glb: Path,
    scalp_mesh_index: int = 0,
) -> None:
    """Write MGRM v2 with HasScalpBindings ONLY (flags=0x2, guideCount=0) for rigid brow-ridge tracking."""
    n_strands = len(records)
    n_pts = len(flat_pts)
    roots = flat_pts[records["pointOffset"], :3].astype(np.float64)
    verts, indices = read_glb_mesh(head_glb, scalp_mesh_index)
    render_scalp, render_dists = bind_roots_to_scalp(roots, verts, indices)

    header = struct.pack(
        "<12I",
        MGRM_MAGIC,
        MGRM_V2,
        n_strands,
        n_pts,
        0,  # guideCount = 0 (rigid brow-ridge bound, zero wind!)
        0,  # guidePointCount = 0
        FLAG_HAS_SCALP_BINDINGS,
        0,
        0,
        0,
        0,
        0,
    )
    payload = header + records.tobytes() + flat_pts.astype(np.float32).tobytes() + render_scalp.tobytes()
    mgrm_path.write_bytes(payload)
    print(
        f"[EyebrowGroom] Wrote {mgrm_path} (.mgrm v2, {mgrm_path.stat().st_size / 1e3:.1f} KB): "
        f"strands={n_strands}, points={n_pts}, segments={n_pts - n_strands}, guides=0 (rigid scalp-bound), "
        f"browDist med={float(np.median(render_dists)):.5f} max={float(render_dists.max()):.5f}"
    )


def write_eyebrow_materials_and_json(out_dir: Path, name: str) -> Path:
    """Write soft natural espresso-taupe Chiang Fiber materials and .strands.json for 3D eyebrows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_out = out_dir.relative_to(REPO_ROOT / "Asset").as_posix()

    # Soft natural warm-espresso brow fibers (harmonizes with dark, chestnut, and honey-blonde hair;
    # deliberately avoids harsh jet-black ink look!)
    mat_specs = [
        (
            f"{name}_CoreFiber.material",
            {
                "melanin": 0.84,
                "melaninRedness": 0.09,
                "longitudinalRoughness": 0.42,
                "azimuthalRoughness": 0.40,
                "hairIor": 1.55,
                "cuticleAngle": 2.5,
            },
        ),
        (
            f"{name}_SoftFiber.material",
            {
                "melanin": 0.68,
                "melaninRedness": 0.13,
                "longitudinalRoughness": 0.46,
                "azimuthalRoughness": 0.44,
                "hairIor": 1.55,
                "cuticleAngle": 2.6,
            },
        ),
    ]
    mat_uris = []
    for fname, params in mat_specs:
        doc = {
            "type": "Metallic.MaterialInstance",
            "version": 1,
            "definitionVersion": 1,
            "definition": "asset://Materials/RTXCRChiang.materialdef",
            "parameters": params,
        }
        (out_dir / fname).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        mat_uris.append(f"asset://{rel_out}/{fname}")

    depth = len(out_dir.relative_to(REPO_ROOT / "Asset").parts)
    mat_root = "/".join([".."] * depth)

    strands_json = out_dir / f"{name}.strands.json"
    strands_json.write_text(
        json.dumps(
            {
                "version": 1,
                "materialRoot": mat_root,
                "materials": mat_uris,
                "binaryData": f"{name}.mgrm",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return strands_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate realistic 3D herringbone-flow Groom eyebrows (.mgrm v2).")
    parser.add_argument("--preset-nif", type=Path, default=None, help="Path to Skyrim RaceMenu preset .nif")
    parser.add_argument("--head-glb", type=Path, required=True, help="Target Metallic head GLB (e.g. AnniePortrait.glb)")
    parser.add_argument("--brow-alpha-tex", type=Path, required=True, help="RGBA brow albedo/alpha texture (e.g. AnniePortrait_Brow_Albedo.png)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder for Eyebrows .mgrm, .strands.json, and Fiber materials")
    parser.add_argument("--name", type=str, default="AnniePortraitEyebrows", help="Output groom asset base name")
    parser.add_argument("--eye-center", type=float, nargs=3, default=[0.0, 6.778, 123.277], help="Skyrim eye center matching head GLB")
    parser.add_argument("--scale", type=float, default=0.05155, help="Skyrim->glTF scale matching head GLB")
    parser.add_argument("--hairs-per-brow", type=int, default=920, help="3D brow hairs per eyebrow (default 920 = 1,840 total)")
    parser.add_argument("--points", type=int, default=4, help="Control vertices per brow hair (default 4 = 3 segments)")
    args = parser.parse_args()

    head_glb = args.head_glb if args.head_glb.is_absolute() else (REPO_ROOT / args.head_glb)
    brow_tex = args.brow_alpha_tex if args.brow_alpha_tex.is_absolute() else (REPO_ROOT / args.brow_alpha_tex)
    out_dir = args.output_dir if args.output_dir.is_absolute() else (REPO_ROOT / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eye_center_sky = np.asarray(args.eye_center, dtype=np.float32)
    if args.preset_nif is not None:
        bv, bu, bt = extract_brow_mesh_from_nif(args.preset_nif, eye_center_sky, float(args.scale))
    else:
        bv, bu, bt = extract_brow_mesh_from_glb(head_glb)

    records, flat_pts = synthesize_eyebrows(
        brow_v=bv,
        brow_uv=bu,
        brow_tris=bt,
        brow_alpha_tex=brow_tex,
        head_glb=head_glb,
        hairs_per_brow=args.hairs_per_brow,
        points_per_hair=args.points,
    )

    mgrm_path = out_dir / f"{args.name}.mgrm"
    write_eyebrow_mgrm_v2(mgrm_path, records, flat_pts, head_glb, scalp_mesh_index=0)
    strands_json = write_eyebrow_materials_and_json(out_dir, args.name)
    print(f"[Done] 3D Eyebrow Groom ready: {strands_json}")


if __name__ == "__main__":
    main()
