#!/usr/bin/env python3
"""
Convert a Skyrim SE hair card mesh (.nif from KS Hairdos, Koralina, Tullius SMP,
SG Hair, or a RaceMenu preset .nif) into a high-density 3D Volumetric Metallic
Groom asset (.mgrm v2 + .strands.json + Chiang Fiber materials + LookDev scene),
aligned and scalp-bound directly to a target head GLB (e.g. AnniePortrait.glb).

Algorithm:
  1. Parse hair BSDynamicTriShape / BSTriShape geometry from Skyrim SE .nif.
  2. Partition mesh into connected hair ribbon strips via triangle adjacency.
  3. Per ribbon strip: auto-detect longitudinal root->tip parametric axis (U vs V),
     orient root at scalp end, fit smooth quadratic curved cross-sections P(s, u)
     at K longitudinal stations + outward card normals, and resample via Catmull-Rom.
  4. Synthesize 15,000-18,000 lush 3D volumetric strands distributed proportionally
     to ribbon surface area, turning flat cards into plump cylindrical locks with
     sub-clumping, feathered tip tapering, micro-frizz, and 4% delicate flyaways.
  5. Transform into Metallic/glTF head space, ground roots cleanly onto the scalp,
     and enforce head/neck/shoulder collision clearance against the target head GLB.
  6. Write MGRM v1 binary, then invoke Tools/CookGroomV2.py to produce full .mgrm v2
     with farthest-point guides, 3-nearest guide weights, and exact scalpBindings.

Usage:
  python Tools/ConvertSkyrimHairToGroom.py ^
    --hair-nif "E:\\Crimson Sin\\MO2\\mods\\[发型] - Koralina's Aesthetics - Hair Collection smp头发\\meshes\\Koralina\\Hair\\CK_WolfCut.nif" ^
    --head-glb "Asset/LookDev/GroomShowcase/Candidates/SkyrimAnnie/AnniePortrait.glb" ^
    --output-dir "Asset/LookDev/GroomShowcase/Candidates/SkyrimAnnie/Grooms/KoralinaWolfCut" ^
    --name KoralinaWolfCut --color-preset obsidian
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "Tools"))
from ConvertSkyrimPresetToHeadGlb import (  # noqa: E402
    compute_smooth_normals,
    parse_nif_shapes,
    skyrim_to_gltf_pos,
)
from CookGroomV2 import cook_v2  # noqa: E402
from BuildBisquePortraitSkinTextures import load_glb, read_accessor  # noqa: E402

MGRM_MAGIC = 0x4D52474D
MGRM_V1 = 1

# Curated physically grounded Chiang hair color presets: (base, deep, warm_highlight)
# Each entry: (melanin, melaninRedness, longitudinalRoughness, azimuthalRoughness, cuticleAngle)
COLOR_PRESETS: dict[str, list[tuple[float, float, float, float, float]]] = {
    "chestnut": [
        (0.52, 0.24, 0.28, 0.27, 3.0),
        (0.64, 0.18, 0.31, 0.29, 3.0),
        (0.42, 0.30, 0.26, 0.25, 2.8),
    ],
    "obsidian": [
        (0.78, 0.10, 0.22, 0.23, 2.7),
        (0.86, 0.07, 0.25, 0.25, 2.8),
        (0.66, 0.16, 0.20, 0.22, 2.5),
    ],
    "honey_blonde": [
        (0.28, 0.22, 0.27, 0.26, 2.9),
        (0.38, 0.18, 0.30, 0.28, 3.0),
        (0.20, 0.25, 0.25, 0.24, 2.7),
    ],
    "copper_auburn": [
        (0.42, 0.62, 0.27, 0.26, 3.0),
        (0.54, 0.50, 0.30, 0.28, 3.0),
        (0.34, 0.70, 0.25, 0.24, 2.8),
    ],
    "silver_ash": [
        (0.08, 0.04, 0.25, 0.25, 2.6),
        (0.16, 0.05, 0.28, 0.27, 2.7),
        (0.04, 0.03, 0.23, 0.23, 2.5),
    ],
}


def load_head_glb_surface(glb_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Head (mesh 0) + Bust (mesh 1 if present) verts & outward normals from GLB."""
    gltf, blob = load_glb(glb_path)

    def read_mesh(mesh_idx: int):
        prim = gltf["meshes"][mesh_idx]["primitives"][0]
        v = read_accessor(gltf, blob, prim["attributes"]["POSITION"]).astype(np.float32)
        idx = read_accessor(gltf, blob, prim["indices"]).astype(np.uint32).reshape(-1, 3)
        if "NORMAL" in prim["attributes"]:
            n = read_accessor(gltf, blob, prim["attributes"]["NORMAL"]).astype(np.float32)
        else:
            n = compute_smooth_normals(v, idx)
        return v, n

    head_v, head_n = read_mesh(0)
    all_v = [head_v]
    all_n = [head_n]
    for mi in range(1, len(gltf["meshes"])):
        mname = gltf["meshes"][mi].get("name", "").lower()
        if ("bust" in mname or "body" in mname) and "cap" not in mname:
            bv, bn = read_mesh(mi)
            all_v.append(bv)
            all_n.append(bn)
    return head_v, head_n, np.vstack(all_v), np.vstack(all_n)


def catmull_rom_eval(ctrl: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Evaluate open uniform Catmull-Rom spline through ctrl (K, D) at ts in [0, 1]."""
    K = len(ctrl)
    if K == 1:
        return np.repeat(ctrl, len(ts), axis=0)
    # Pad endpoints linearly so tangent is natural at root & tip
    p = np.vstack([2.0 * ctrl[0:1] - ctrl[1:2], ctrl, 2.0 * ctrl[-1:] - ctrl[-2:-1]])
    u = np.clip(ts, 0.0, 1.0) * (K - 1)
    seg = np.minimum(np.floor(u).astype(np.int32), K - 2)
    f = (u - seg)[:, None]
    f2 = f * f
    f3 = f2 * f

    p0 = p[seg]
    p1 = p[seg + 1]
    p2 = p[seg + 2]
    p3 = p[seg + 3]

    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * f
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3
    )


def extract_ribbon_surfaces(
    verts: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    tris: np.ndarray,
    scalp_center_sky: np.ndarray,
    num_stations: int = 12,
) -> list[dict]:
    """
    Partition a Skyrim hair card mesh into connected ribbon strips and fit a smooth
    2D parametric quadratic cross-section P(s, u) = a0(s) + a1(s)*u + a2(s)*u^2
    with outward card normal N(s) for each valid hair strip.
    """
    n = len(verts)
    e0 = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    e1 = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    adj = csr_matrix((np.ones(len(e0), dtype=np.uint8), (e0, e1)), shape=(n, n))
    ncomp, labels = connected_components(adj, directed=False)

    # Precompute clean face normals if NIF normals are zero/noisy
    if np.linalg.norm(normals, axis=1).mean() < 0.25:
        normals = compute_smooth_normals(verts, tris)

    ribbons: list[dict] = []
    s_grid = np.linspace(0.0, 1.0, num_stations, dtype=np.float64)

    for ci in range(ncomp):
        idx = np.nonzero(labels == ci)[0]
        if len(idx) < 6:
            continue
        vp = verts[idx].astype(np.float64)
        up = uvs[idx].astype(np.float64)
        np_v = normals[idx].astype(np.float64)

        du = float(np.ptp(up[:, 0]))
        dv = float(np.ptp(up[:, 1]))
        if du < 1e-5 and dv < 1e-5:
            continue

        # Determine longitudinal axis (s) vs lateral width axis (u_lat) by measuring 5-bin centerline span
        def axis_metrics(a_long: np.ndarray, a_lat: np.ndarray):
            lo, hi = float(a_long.min()), float(a_long.max())
            if hi - lo < 1e-5:
                return 0.0, 1e9
            sn = (a_long - lo) / (hi - lo)
            bins = np.linspace(0.0, 1.0, 6)
            centers = []
            widths = []
            for bi in range(5):
                m = (sn >= bins[bi] - 0.05) & (sn <= bins[bi + 1] + 0.05)
                if np.sum(m) >= 2:
                    centers.append(vp[m].mean(axis=0))
                    # Lateral width: distance between min and max a_lat vertices in this slice
                    la = a_lat[m]
                    p_lo = vp[m][np.argmin(la)]
                    p_hi = vp[m][np.argmax(la)]
                    widths.append(float(np.linalg.norm(p_hi - p_lo)))
            if len(centers) < 2:
                return 0.0, 1e9
            centers = np.asarray(centers)
            arc = float(np.sum(np.linalg.norm(np.diff(centers, axis=0), axis=1)))
            w_mean = float(np.mean(widths)) if widths else 1.0
            return arc, max(w_mean, 0.05)

        arc_v, wid_u = axis_metrics(up[:, 1], up[:, 0])
        arc_u, wid_v = axis_metrics(up[:, 0], up[:, 1])

        if arc_v / wid_u >= arc_u / wid_v:
            s_raw, u_raw = up[:, 1], up[:, 0]
        else:
            s_raw, u_raw = up[:, 0], up[:, 1]

        s_min, s_max = float(s_raw.min()), float(s_raw.max())
        u_min, u_max = float(u_raw.min()), float(u_raw.max())
        if s_max - s_min < 1e-5:
            continue

        s_norm = (s_raw - s_min) / (s_max - s_min)
        u_norm = (2.0 * (u_raw - u_min) / max(u_max - u_min, 1e-5) - 1.0) if (u_max - u_min) > 1e-5 else np.zeros_like(s_norm)

        # Orient s=0 at the scalp root end!
        end0 = vp[s_norm <= 0.15]
        end1 = vp[s_norm >= 0.85]
        if len(end0) == 0 or len(end1) == 0:
            end0 = vp[np.argsort(s_norm)[: max(2, len(vp) // 6)]]
            end1 = vp[np.argsort(s_norm)[-max(2, len(vp) // 6) :]]
        p0 = end0.mean(axis=0)
        p1 = end1.mean(axis=0)
        d0 = float(np.linalg.norm(p0 - scalp_center_sky))
        d1 = float(np.linalg.norm(p1 - scalp_center_sky))
        # Root is closer to scalp center AND generally higher in Z
        root_score = (d1 - d0) + 0.55 * (p0[2] - p1[2])
        if root_score < 0.0:
            s_norm = 1.0 - s_norm

        # Fit smooth quadratic cross-section P(s_k, u) = a0 + a1*u + a2*u^2 at K longitudinal stations
        a0 = np.zeros((num_stations, 3), dtype=np.float64)
        a1 = np.zeros((num_stations, 3), dtype=np.float64)
        a2 = np.zeros((num_stations, 3), dtype=np.float64)
        n_stat = np.zeros((num_stations, 3), dtype=np.float64)
        widths_k = np.zeros(num_stations, dtype=np.float64)

        sigma_s = 0.075
        for k, sk in enumerate(s_grid):
            w = np.exp(-0.5 * ((s_norm - sk) / sigma_s) ** 2)
            # Ensure enough support near endpoints
            if w.sum() < 0.5:
                w = np.exp(-0.5 * ((s_norm - sk) / 0.14) ** 2)
            w_sum = max(float(w.sum()), 1e-8)

            # Determine effective distinct lateral samples
            u_w_mean = float(np.sum(w * u_norm) / w_sum)
            u_var = float(np.sum(w * (u_norm - u_w_mean) ** 2) / w_sum)

            if u_var > 0.04 and len(idx) >= 9:
                # Try damped quadratic fit [1, u, u^2]
                X = np.stack([np.ones_like(u_norm), u_norm, u_norm * u_norm], axis=1)
                WX = X * w[:, None]
                XtWX = X.T @ WX + np.diag([1e-6, 1e-4, 2e-2])
                XtWY = WX.T @ vp
                coeff = np.linalg.solve(XtWX, XtWY)
                a0[k], a1[k], a2[k] = coeff[0], coeff[1], coeff[2]
                # Clamp curvature term so edge points never explode on narrow/noisy strips
                a1_len = float(np.linalg.norm(a1[k]))
                a2_len = float(np.linalg.norm(a2[k]))
                if a2_len > 0.45 * max(a1_len, 0.15):
                    a2[k] *= (0.45 * max(a1_len, 0.15)) / max(a2_len, 1e-8)
            elif u_var > 0.01:
                X = np.stack([np.ones_like(u_norm), u_norm], axis=1)
                WX = X * w[:, None]
                XtWX = X.T @ WX + np.diag([1e-6, 1e-3])
                coeff = np.linalg.solve(XtWX, WX.T @ vp)
                a0[k], a1[k] = coeff[0], coeff[1]
            else:
                a0[k] = (w[:, None] * vp).sum(axis=0) / w_sum

            widths_k[k] = 2.0 * float(np.linalg.norm(a1[k]))
            # Card normal at station k
            nk = (w[:, None] * np_v).sum(axis=0)
            nlen = float(np.linalg.norm(nk))
            if nlen < 1e-4:
                nk = a0[k] - scalp_center_sky
                nlen = max(float(np.linalg.norm(nk)), 1e-6)
            n_stat[k] = nk / nlen

        # Lightly smooth interior stations (preserve exact root k=0 & tip k=-1)
        for arr in (a0, a1, a2):
            if num_stations >= 4:
                sm = arr.copy()
                sm[1:-1] = 0.20 * arr[:-2] + 0.60 * arr[1:-1] + 0.20 * arr[2:]
                arr[:] = sm

        # Orient card normals consistently outward relative to scalp center
        avg_out = (a0.mean(axis=0) - scalp_center_sky)
        if float(np.dot(n_stat.mean(axis=0), avg_out)) < 0.0:
            n_stat = -n_stat
        # Also make normals orthogonal to ribbon tangent and width for clean thickness offset
        tangents = np.gradient(a0, axis=0)
        for k in range(num_stations):
            t_k = tangents[k]
            t_k /= max(float(np.linalg.norm(t_k)), 1e-8)
            if float(np.linalg.norm(a1[k])) > 1e-4:
                cr = np.cross(a1[k], t_k)
                cl = float(np.linalg.norm(cr))
                if cl > 1e-5:
                    cr /= cl
                    if float(np.dot(cr, n_stat[k])) < 0.0:
                        cr = -cr
                    n_stat[k] = cr

        arc_len = float(np.sum(np.linalg.norm(np.diff(a0, axis=0), axis=1)))
        mean_w = float(np.mean(widths_k))
        if arc_len < 1.2:
            continue

        # Effective surface area for strand density allocation
        area = max(mean_w, 0.35) * arc_len
        ribbons.append(
            {
                "a0": a0,
                "a1": a1,
                "a2": a2,
                "n": n_stat,
                "arc_len": arc_len,
                "mean_w": mean_w,
                "area": area,
            }
        )

    return ribbons


def synthesize_groom_strands(
    ribbons: list[dict],
    eye_center_sky: np.ndarray,
    scale: float,
    head_v: np.ndarray,
    head_n: np.ndarray,
    body_v: np.ndarray,
    body_n: np.ndarray,
    target_strands: int = 26000,
    points_per_strand: int = 0,
    max_segments: int = 258000,
    seed: int = 20261209,
    thickness_scale: float = 0.14,
    clump_strength: float = 0.24,
    root_radius_range: tuple[float, float] = (0.00056, 0.00080),
    flyaway_ratio: float = 0.012,
    cheek_flyaway_ratio: float = 0.0,
    flyaway_opacity_range: tuple[float, float] = (0.64, 0.82),
    regular_opacity_range: tuple[float, float] = (0.80, 0.94),
    cheek_tuck: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize dense, silky, lock-coherent 3D volumetric hair strands across all extracted
    ribbons, transformed into glTF head space with scalp root grounding, smooth anti-penetration,
    and post-collision Laplacian relaxation.
    Returns (records_bytes_array, points_array, strand_ribbon_ids).
    """
    rng = np.random.default_rng(seed)

    def _dir_vec(v_sky: np.ndarray) -> np.ndarray:
        out = np.empty_like(v_sky, dtype=np.float64)
        out[:, 0] = -v_sky[:, 0] * scale
        out[:, 1] = v_sky[:, 2] * scale
        out[:, 2] = v_sky[:, 1] * scale
        return out

    def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
        s = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
        return s * s * (3.0 - 2.0 * s)

    # Precompute glTF ribbon curves and length-adaptive point counts so short bangs/layers
    # spend segment budget on higher strand density while long locks remain silky-smooth.
    ribbon_a0_g: list[np.ndarray] = []
    ribbon_pcnts = np.zeros(len(ribbons), dtype=np.int32)
    for ri, r in enumerate(ribbons):
        a0_g = skyrim_to_gltf_pos(r["a0"].astype(np.float32), eye_center_sky, scale).astype(np.float64)
        ribbon_a0_g.append(a0_g)
        if points_per_strand > 0:
            ribbon_pcnts[ri] = int(points_per_strand)
        else:
            arc_len = float(np.sum(np.linalg.norm(np.diff(a0_g, axis=0), axis=1)))
            if arc_len < 0.34:
                ribbon_pcnts[ri] = 8
            elif arc_len < 0.62:
                ribbon_pcnts[ri] = 10
            elif arc_len < 0.95:
                ribbon_pcnts[ri] = 12
            else:
                ribbon_pcnts[ri] = 14

    # Allocate strand count per ribbon proportionally to ribbon area^0.85
    areas = np.array([r["area"] ** 0.85 for r in ribbons], dtype=np.float64)
    raw_counts = areas / max(areas.sum(), 1e-8) * target_strands
    counts = np.maximum(6, np.round(raw_counts).astype(np.int32))
    max_per = max(360, int(target_strands * 0.045))
    counts = np.minimum(counts, max_per)

    # Fit cleanly inside max_segments (default 258,000 <= 262,144 fast-path budget)
    est_segs = int(np.sum(counts * (ribbon_pcnts - 1)))
    if max_segments > 0 and est_segs > max_segments:
        ratio = (max_segments * 0.995) / float(est_segs)
        counts = np.maximum(5, np.floor(counts * ratio).astype(np.int32))
        est_segs = int(np.sum(counts * (ribbon_pcnts - 1)))

    total_strands = int(counts.sum())
    total_points = int(np.sum(counts * ribbon_pcnts))
    avg_pts = total_points / max(total_strands, 1)

    print(
        f"[Synth] {len(ribbons)} valid hair ribbons -> {total_strands:,} strands "
        f"({total_points - total_strands:,} segments, avg {avg_pts:.1f} pts/strand), "
        f"strands/ribbon min={counts.min()} med={int(np.median(counts))} max={counts.max()}"
    )

    # Build fast spatial lookup trees on anatomical true-scalp (strictly excluding protruding ear
    # pinnae, cheeks, face below brows, and jawline so floating side-curtain cards never snap their
    # roots onto the cheek or ear cartilage) and full head+bust surface for collision clearance.
    is_ear_v = (
        (np.abs(head_v[:, 0]) > 0.250)
        & (head_v[:, 1] < 0.31)
        & (head_v[:, 2] > -0.18)
        & (head_v[:, 2] < 0.08)
    )
    is_scalp_v = ((head_v[:, 1] >= 0.295) | ((head_v[:, 2] <= -0.15) & (head_v[:, 1] >= -0.05))) & (~is_ear_v)
    scalp_v = head_v[is_scalp_v] if np.any(is_scalp_v) else head_v
    scalp_n = head_n[is_scalp_v] if np.any(is_scalp_v) else head_n
    scalp_tree = cKDTree(scalp_v)
    body_tree = cKDTree(body_v)
    scalp_center_gltf = np.array([0.0, 0.24, -0.02], dtype=np.float32)

    all_nrm = np.zeros((total_strands, 3), dtype=np.float32)
    all_mat = np.zeros(total_strands, dtype=np.uint32)
    all_opa = np.zeros(total_strands, dtype=np.float32)
    all_ribbon_ids = np.zeros(total_strands, dtype=np.int32)
    all_offsets = np.zeros(total_strands, dtype=np.uint32)
    all_pcnts = np.zeros(total_strands, dtype=np.uint32)
    flat_pts = np.zeros((total_points, 4), dtype=np.float32)

    grounded_total = 0
    tucked_total = 0
    collided_total = 0
    cursor = 0
    pt_cursor = 0

    for ri, r in enumerate(ribbons):
        n_s = int(counts[ri])
        p_cnt = int(ribbon_pcnts[ri])
        t_base = np.linspace(0.0, 1.0, p_cnt, dtype=np.float64)

        a0_g = ribbon_a0_g[ri]
        a1_g = _dir_vec(r["a1"])
        a2_g = _dir_vec(r["a2"])
        n_g = _dir_vec(r["n"])
        n_g /= np.maximum(np.linalg.norm(n_g, axis=1, keepdims=True), 1e-8)

        c0 = catmull_rom_eval(a0_g, t_base)  # (P, 3)
        c1 = catmull_rom_eval(a1_g, t_base)
        c2 = catmull_rom_eval(a2_g, t_base)
        cn = catmull_rom_eval(n_g, t_base)
        cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-8)

        # Detect ribbons whose lower portion grazes the facial cheek/temple corridor
        # (strictly outside center forehead bangs |X| < 0.18).
        lower_c0 = c0[p_cnt // 3 :]
        is_cheek_ribbon = bool(
            np.any(
                (np.abs(lower_c0[:, 0]) >= 0.175)
                & (np.abs(lower_c0[:, 0]) <= 0.315)
                & (lower_c0[:, 1] >= -0.05)
                & (lower_c0[:, 1] <= 0.26)
                & (lower_c0[:, 2] >= 0.14)
            )
        )
        tuck = float(np.clip(cheek_tuck, 0.0, 1.0)) if is_cheek_ribbon else 0.0

        # Sleek volumetric lock thickness proportional to ribbon width (avoids puffy tangled tubes)
        mean_w_gltf = r["mean_w"] * scale
        lock_thick = float(np.clip(mean_w_gltf * thickness_scale, 0.0024, 0.0085))
        if tuck > 0.0:
            lock_thick *= 1.0 - 0.25 * tuck

        # Sub-clump centers across ribbon width (wide ribbons split into coherent parallel sub-locks)
        n_subclumps = max(1, min(5, int(round(mean_w_gltf / 0.036))))
        sub_centers = np.linspace(-0.70, 0.70, n_subclumps) if n_subclumps > 1 else np.array([0.0])

        # Stratified lateral coordinates u0 across ribbon width (tighter on cheek-adjacent ribbons)
        u_span = 0.90 * (1.0 - 0.14 * tuck)
        u_strat = (np.arange(n_s, dtype=np.float64) + rng.random(n_s)) / n_s
        u0 = (u_strat * 2.0 - 1.0) * u_span

        # Volumetric depth offset (sleek sheet-like cross-section along card normal)
        env = np.sqrt(np.maximum(0.10, 1.0 - u0 * u0))
        d_vol = rng.uniform(-1.0, 1.0, size=n_s) * env * lock_thick

        # Controlled flyaway ratio (suppressed in facial cheek corridor)
        eff_fly_ratio = cheek_flyaway_ratio if is_cheek_ribbon else flyaway_ratio
        is_fly = rng.random(n_s) < float(np.clip(eff_fly_ratio, 0.0, 1.0))
        fly_mul = np.where(is_fly, rng.uniform(1.30, 1.80, size=n_s), 1.0)

        # Smooth natural strand length layering (feathered ends without isolated overshooting sticks)
        len_hi = 1.01 - 0.05 * tuck
        len_lo = 0.88 - 0.02 * tuck
        len_scale = rng.uniform(len_lo, len_hi, size=n_s)

        # Assign each strand to its nearest sub-clump center (monotonic non-crossing order)
        sc_idx = np.argmin(np.abs(u0[:, None] - sub_centers[None, :]), axis=1)
        nearest_sc = sub_centers[sc_idx]

        # Lock-coherent silk wave: strands inside the same sub-clump share 85% of wave phase/frequency
        # so neighboring strands flow smoothly in parallel instead of crisscrossing into tangled knots.
        sc_freq = rng.uniform(3.6, 6.2, size=n_subclumps)
        sc_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_subclumps)
        sc_amp = rng.uniform(0.0005, 0.0012, size=n_subclumps) * (1.0 - 0.45 * tuck)

        f_freq = sc_freq[sc_idx] + rng.uniform(-0.25, 0.25, size=n_s)
        f_phase = sc_phase[sc_idx] + rng.uniform(-0.18, 0.18, size=n_s)
        f_amp = sc_amp[sc_idx] * fly_mul
        micro_freq = rng.uniform(6.0, 10.0, size=n_s)
        micro_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_s)
        micro_amp = rng.uniform(0.00010, 0.00030, size=n_s) * fly_mul * (1.0 - 0.55 * tuck)

        # Gentle monotonic tip convergence into sleek feathered lock tips
        local_clump = min(0.50, clump_strength + 0.14 * tuck)
        clump_curve = local_clump * (t_base ** 1.55)
        u_t = u0[:, None] * (1.0 - clump_curve[None, :]) + nearest_sc[:, None] * clump_curve[None, :]
        thick_env = 0.35 + 0.65 * np.sin(np.clip(t_base * 1.1, 0.0, 1.0) * math.pi * 0.85)

        t_eval = np.clip(t_base[None, :] * len_scale[:, None], 0.0, 1.0) * (p_cnt - 1)
        idx0 = np.minimum(np.floor(t_eval).astype(np.int32), p_cnt - 2)
        frac = (t_eval - idx0)[..., None]

        def interp_curve(c: np.ndarray) -> np.ndarray:
            return c[idx0] * (1.0 - frac) + c[idx0 + 1] * frac

        p_c0 = interp_curve(c0)
        p_c1 = interp_curve(c1)
        p_c2 = interp_curve(c2)
        p_cn = interp_curve(cn)

        pts = p_c0 + u_t[..., None] * p_c1 + (u_t * u_t)[..., None] * p_c2
        pts += (d_vol[:, None] * thick_env[None, :] * fly_mul[:, None])[..., None] * p_cn

        # Coherent silk wave + subtle micro-variation along card width & normal directions
        w_dir = p_c1 / np.maximum(np.linalg.norm(p_c1, axis=-1, keepdims=True), 1e-6)
        env_w = t_base[None, :] ** 1.1
        wave_lat = (
            np.sin(t_base[None, :] * f_freq[:, None] + f_phase[:, None]) * f_amp[:, None]
            + np.sin(t_base[None, :] * micro_freq[:, None] + micro_phase[:, None]) * micro_amp[:, None]
        ) * env_w
        wave_nrm = (
            np.cos(t_base[None, :] * f_freq[:, None] * 1.08 + f_phase[:, None]) * f_amp[:, None] * 0.65
            + np.cos(t_base[None, :] * micro_freq[:, None] + micro_phase[:, None]) * micro_amp[:, None] * 0.65
        ) * env_w
        pts += wave_lat[..., None] * w_dir + wave_nrm[..., None] * p_cn
        pts_f = pts.astype(np.float32)

        # 1. Anatomical Scalp-Only Root Grounding (smooth exponential falloff from root; never snaps
        #    floating mid-height curtain cards onto ears, cheeks, or jawline)
        roots_r = pts_f[:, 0, :]
        r_dists, r_nn = scalp_tree.query(roots_r)
        ground_mask = r_dists < 0.036
        if np.any(ground_mask):
            target_root = scalp_v[r_nn[ground_mask]] - 0.0025 * scalp_n[r_nn[ground_mask]]
            delta_root = target_root - roots_r[ground_mask]
            falloff = np.exp(-((t_base / 0.16) ** 2)).astype(np.float32)
            pts_f[ground_mask] += delta_root[:, None, :] * falloff[None, :, None]
            grounded_total += int(ground_mask.sum())

        # 2. Smooth cheekbone bare-skin corridor tuck (preserves center forehead bangs |X| < 0.202
        #    and covers the full cheekbone-to-earlobe Y/Z corridor so no lower tips hook back inward)
        if cheek_tuck > 0.0:
            ax = np.abs(pts_f[:, :, 0])
            py_c = pts_f[:, :, 1]
            pz_c = pts_f[:, :, 2]
            target_ax = 0.296
            w_x = _smoothstep(0.202, 0.222, ax) * (1.0 - _smoothstep(0.286, 0.302, ax))
            w_y = _smoothstep(-0.10, -0.03, py_c) * (1.0 - _smoothstep(0.215, 0.248, py_c))
            w_z = _smoothstep(0.005, 0.050, pz_c)
            w_t = _smoothstep(0.0, 0.22, t_base.astype(np.float32))[None, :]
            tuck_w = np.clip(cheek_tuck, 0.0, 1.0) * w_x * w_y * w_z * w_t
            need_push = np.maximum(0.0, target_ax - ax) * tuck_w
            if np.any(need_push > 1e-4):
                sx = np.where(pts_f[:, :, 0] >= 0.0, 1.0, -1.0).astype(np.float32)
                pts_f[:, :, 0] += sx * need_push
                pts_f[:, :, 2] -= 0.35 * need_push
                tucked_total += int(np.any(need_push > 1e-3, axis=1).sum())

        # 3. Head/Neck/Bust Anti-Penetration (including pt[1] so long crown chords never sink
        #    through the scalp) + curvature-preserving delta-only Laplacian relaxation (smooths
        #    collision pushes into C2 silk curves without shrinking convex crown arcs inward).
        pts_pre_collide = pts_f.copy()
        min_clear = 0.0055
        for relax_it in range(6):
            if p_cnt > 1:
                mid_flat = pts_f[:, 1:, :].reshape(-1, 3)
                b_dists, b_nn = body_tree.query(mid_flat)
                near = b_dists < 0.055
                if np.any(near):
                    near_idx = np.nonzero(near)[0]
                    p_near = mid_flat[near_idx]
                    s_p = body_v[b_nn[near_idx]]
                    s_n = body_n[b_nn[near_idx]]
                    sd = np.sum((p_near - s_p) * s_n, axis=1)
                    pen = sd < min_clear
                    if np.any(pen):
                        mid_flat[near_idx[pen]] += (min_clear - sd[pen])[:, None] * s_n[pen]
                        pts_f[:, 1:, :] = mid_flat.reshape(n_s, p_cnt - 1, 3)
                        if relax_it == 0:
                            collided_total += int(pen.sum())
            if relax_it < 5 and p_cnt >= 4:
                # Smooth ONLY the collision push delta so non-colliding convex crown curves never shrink
                delta = pts_f - pts_pre_collide
                d_sm = delta.copy()
                d_sm[:, 1:-1, :] = 0.25 * delta[:, :-2, :] + 0.50 * delta[:, 1:-1, :] + 0.25 * delta[:, 2:, :]
                d_sm[:, -1, :] = 0.70 * delta[:, -1, :] + 0.30 * d_sm[:, -2, :]
                pts_f = pts_pre_collide + d_sm

        # Silky fine hair radius + body-preserving nonlinear needle-feathered tip taper
        r_root = rng.uniform(root_radius_range[0], root_radius_range[1], size=n_s) * np.where(is_fly, 0.82, 1.0)
        taper = (1.0 - 0.28 * (t_base ** 1.15)) * (1.0 - 0.86 * (t_base ** 3.0))
        rads = (r_root[:, None] * taper[None, :]).astype(np.float32)

        # Outward strand normal for stable Marschner/Chiang shading
        out_n = pts_f[:, 0, :] - scalp_center_gltf[None, :]
        out_n /= np.maximum(np.linalg.norm(out_n, axis=-1, keepdims=True), 1e-6)

        # Rich 3-tone multi-material assignment (deep underlayer, base, sunlit outer highlight)
        mat_roll = rng.random(n_s)
        mats = np.zeros(n_s, dtype=np.uint32)
        mats = np.where((d_vol < -0.15 * lock_thick) | (mat_roll < 0.28), 1, mats)
        mats = np.where((d_vol > 0.18 * lock_thick) & (mat_roll > 0.60), 2, mats)

        fly_o0, fly_o1 = float(flyaway_opacity_range[0]), float(flyaway_opacity_range[1])
        reg_o0, reg_o1 = float(regular_opacity_range[0]), float(regular_opacity_range[1])
        opas = np.where(
            is_fly,
            rng.uniform(fly_o0, fly_o1, size=n_s),
            rng.uniform(reg_o0, reg_o1, size=n_s),
        ).astype(np.float32)

        # Pack variable-length strand points cleanly into flat buffer
        n_pts_ri = n_s * p_cnt
        packed_ri = np.empty((n_s, p_cnt, 4), dtype=np.float32)
        packed_ri[:, :, :3] = pts_f
        packed_ri[:, :, 3] = rads
        flat_pts[pt_cursor : pt_cursor + n_pts_ri] = packed_ri.reshape(n_pts_ri, 4)

        all_nrm[cursor : cursor + n_s] = out_n.astype(np.float32)
        all_mat[cursor : cursor + n_s] = mats
        all_opa[cursor : cursor + n_s] = opas
        if mean_w_gltf > 0.12 and n_subclumps > 1:
            n_g_cols = max(2, min(n_subclumps, int(round(mean_w_gltf / 0.07))))
            g_col = np.clip((sc_idx * n_g_cols) // n_subclumps, 0, n_g_cols - 1)
            all_ribbon_ids[cursor : cursor + n_s] = ri * 8 + g_col
        else:
            all_ribbon_ids[cursor : cursor + n_s] = ri * 8
        all_offsets[cursor : cursor + n_s] = np.arange(pt_cursor, pt_cursor + n_pts_ri, p_cnt, dtype=np.uint32)
        all_pcnts[cursor : cursor + n_s] = p_cnt
        cursor += n_s
        pt_cursor += n_pts_ri

    print(f"[Ground] Grounded {grounded_total:,}/{total_strands:,} strand roots cleanly onto scalp")
    if tucked_total > 0:
        print(f"[CheekTuck] Gently tucked {tucked_total:,} cheekbone-skimming strands cleanly into side curtain")
    if collided_total > 0:
        print(f"[Collide] Pushed & Laplacian-smoothed {collided_total:,} penetrating strand CVs outside head/bust")

    # 4. Automatic Crown Parting-Seam Coverage Fill:
    #    Some Skyrim hair NIFs rely on a painted scalp hairline under an ~8-10 mm center parting
    #    seam. Detect any uncovered top-crown scalp vertices (nearest hair > 0.015 in portrait
    #    units) and weave short, scalp-bound, flow-matched parting strands seamlessly into the
    #    adjacent hair ribbons so bare forehead/scalp never pokes through the crown.
    crown_mask = (
        (head_v[:, 1] >= 0.42)
        & (np.abs(head_v[:, 0]) <= 0.14)
        & (head_v[:, 2] >= -0.22)
        & ((head_v[:, 2] <= 0.24) | ((head_v[:, 2] <= 0.30) & (head_v[:, 1] >= 0.47)))
    )
    if np.any(crown_mask) and total_strands > 0:
        crown_v = head_v[crown_mask]
        crown_n = head_n[crown_mask]
        hair_pt_tree = cKDTree(flat_pts[:, :3])
        c_dists, _ = hair_pt_tree.query(crown_v)
        bare_mask = c_dists > 0.015
        if np.any(bare_mask):
            bare_v = crown_v[bare_mask]
            bare_n = crown_n[bare_mask]
            root_pts = flat_pts[all_offsets, :3]
            root_tree = cKDTree(root_pts)
            _, nearest_strand = root_tree.query(bare_v)

            fill_p_cnt = 10
            strands_per_vert = max(48, min(80, 1800 // max(1, len(bare_v))))
            n_fill = len(bare_v) * strands_per_vert
            t_fill = np.linspace(0.0, 1.0, fill_p_cnt, dtype=np.float32)

            fill_pts = np.zeros((n_fill, fill_p_cnt, 4), dtype=np.float32)
            fill_nrm = np.zeros((n_fill, 3), dtype=np.float32)
            fill_mat = np.zeros(n_fill, dtype=np.uint32)
            fill_opa = np.zeros(n_fill, dtype=np.float32)
            fill_rid = np.zeros(n_fill, dtype=np.int32)
            # Dedicated short crown-only ribbon IDs so parting fill never inherits long curtain gravity sag
            crown_rid_base = int(all_ribbon_ids.max()) + 16

            f_cur = 0
            for bi in range(len(bare_v)):
                v0 = bare_v[bi].astype(np.float64)
                n0 = bare_n[bi].astype(np.float64)
                n0 /= max(float(np.linalg.norm(n0)), 1e-8)

                # Local orthonormal basis on crown scalp
                ref_ax = np.array([0.0, 0.0, 1.0]) if abs(n0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                t1 = np.cross(n0, ref_ax)
                t1 /= max(float(np.linalg.norm(t1)), 1e-8)
                t2 = np.cross(n0, t1)

                for si in range(strands_per_vert):
                    ang = rng.uniform(0.0, 2.0 * math.pi)
                    rad_j = math.sqrt(rng.uniform(0.0, 1.0)) * 0.024
                    # Part cleanly left/right OR comb straight forward into the bangs,
                    # and place root slightly UPSTREAM (-0.028 * f_dir) so the strand crosses
                    # directly over the bare crown vertex at u=0.20..0.35 (full opacity, zero seam gap!).
                    side = (1.0 if (si % 2 == 0) else -1.0) if abs(v0[0]) < 0.020 else (1.0 if v0[0] >= 0.0 else -1.0)
                    if si % 3 == 0:
                        # Forward-sweeping bangs-root bridge straight along the crown midline
                        f_dir = np.array([side * 0.22, -0.10, 0.96]) + rng.uniform(-0.14, 0.14, size=3)
                    else:
                        fwd_bias = 0.55 if v0[2] > 0.06 else (0.20 if v0[2] > -0.04 else -0.35)
                        f_dir = np.array([side * 0.88, -0.14, fwd_bias]) + rng.uniform(-0.16, 0.16, size=3)
                    f_dir -= np.dot(f_dir, n0) * n0
                    f_dir /= max(float(np.linalg.norm(f_dir)), 1e-6)

                    upstream = rng.uniform(0.020, 0.042)
                    seed_p = v0 - f_dir * upstream + (math.cos(ang) * t1 + math.sin(ang) * t2) * rad_j
                    _, snn = scalp_tree.query(seed_p.astype(np.float32))
                    sp = scalp_v[snn].astype(np.float64)
                    sn = scalp_n[snn].astype(np.float64)
                    sn /= max(float(np.linalg.norm(sn)), 1e-8)

                    seg_len = rng.uniform(0.13, 0.20)
                    lift_h = rng.uniform(0.011, 0.017)
                    root_p = sp + 0.0050 * sn

                    # Smooth scalp-hugging trajectory emerging cleanly across the parting seam
                    curve = np.zeros((fill_p_cnt, 3), dtype=np.float32)
                    for k in range(fill_p_cnt):
                        tk = float(t_fill[k])
                        arch = math.sin(min(1.0, tk * 1.15) * math.pi * 0.85) * lift_h
                        pk = root_p + f_dir * (seg_len * tk) + sn * arch
                        # Project smoothly onto local scalp shell + clearance so strands hug the cranium tightly
                        _, knn = scalp_tree.query(pk.astype(np.float32))
                        ksp = scalp_v[knn].astype(np.float64)
                        ksn = scalp_n[knn].astype(np.float64)
                        ksn /= max(float(np.linalg.norm(ksn)), 1e-8)
                        sd_k = float(np.dot(pk - ksp, ksn))
                        target_clear = 0.0045 + arch * 0.65
                        if sd_k < target_clear:
                            pk = pk + (target_clear - sd_k) * ksn
                        elif sd_k > target_clear + 0.010:
                            pk = pk - (sd_k - (target_clear + 0.010)) * 0.65 * ksn
                        curve[k] = pk.astype(np.float32)

                    r_root_f = rng.uniform(root_radius_range[0] * 1.15, root_radius_range[1] * 1.25)
                    taper_f = (1.0 - 0.20 * (t_fill ** 1.15)) * (1.0 - 0.78 * (t_fill ** 3.0))
                    fill_pts[f_cur, :, :3] = curve
                    fill_pts[f_cur, :, 3] = (r_root_f * taper_f).astype(np.float32)
                    fill_nrm[f_cur] = sn.astype(np.float32)
                    mr = rng.random()
                    fill_mat[f_cur] = 1 if mr < 0.35 else (2 if mr > 0.88 else 0)
                    fill_opa[f_cur] = 1.0
                    fill_rid[f_cur] = crown_rid_base + (0 if side > 0 else 1) + (2 if sp[2] > 0.08 else 0)
                    f_cur += 1

            # Ensure all fill strand non-root points stay strictly clear of the scalp mesh
            fill_mid = fill_pts[:, 1:, :3].reshape(-1, 3)
            fb_d, fb_nn = body_tree.query(fill_mid)
            f_near = fb_d < 0.045
            if np.any(f_near):
                f_idx = np.nonzero(f_near)[0]
                fp = fill_mid[f_idx]
                fsp = body_v[fb_nn[f_idx]]
                fsn = body_n[fb_nn[f_idx]]
                fsd = np.sum((fp - fsp) * fsn, axis=1)
                fpen = fsd < min_clear
                if np.any(fpen):
                    fill_mid[f_idx[fpen]] += (min_clear - fsd[fpen])[:, None] * fsn[fpen]
                    fill_pts[:, 1:, :3] = fill_mid.reshape(n_fill, fill_p_cnt - 1, 3)

            fill_offsets = np.arange(
                len(flat_pts),
                len(flat_pts) + n_fill * fill_p_cnt,
                fill_p_cnt,
                dtype=np.uint32,
            )
            fill_pcnts = np.full(n_fill, fill_p_cnt, dtype=np.uint32)

            flat_pts = np.concatenate([flat_pts, fill_pts.reshape(-1, 4)], axis=0)
            all_nrm = np.concatenate([all_nrm, fill_nrm], axis=0)
            all_mat = np.concatenate([all_mat, fill_mat], axis=0)
            all_opa = np.concatenate([all_opa, fill_opa], axis=0)
            all_ribbon_ids = np.concatenate([all_ribbon_ids, fill_rid], axis=0)
            all_offsets = np.concatenate([all_offsets, fill_offsets], axis=0)
            all_pcnts = np.concatenate([all_pcnts, fill_pcnts], axis=0)
            total_strands += n_fill
            print(
                f"[CrownFill] Added {n_fill:,} parting-seam strands across {len(bare_v)} bare crown scalp verts "
                f"(max bare dist was {c_dists.max():.4f})"
            )

    # Pack MGRM v1 records & points
    records = np.zeros(
        total_strands,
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
    records["id"] = np.arange(10000, 10000 + total_strands, dtype=np.uint32)
    records["material"] = all_mat
    records["opacity"] = all_opa
    records["nx"] = all_nrm[:, 0]
    records["ny"] = all_nrm[:, 1]
    records["nz"] = all_nrm[:, 2]
    records["pointOffset"] = all_offsets
    records["pointCount"] = all_pcnts

    return records, flat_pts, all_ribbon_ids


def write_hair_materials_and_scene(
    out_dir: Path,
    name: str,
    color_preset: str,
    head_scene_path: Path | None,
) -> tuple[Path, Path | None]:
    shades = COLOR_PRESETS[color_preset]
    shade_names = [f"{name}_BaseFiber.material", f"{name}_DeepFiber.material", f"{name}_HighlightFiber.material"]
    rel_out_from_asset = out_dir.relative_to(REPO_ROOT / "Asset").as_posix()

    mat_uris = []
    for sname, (mel, red, lr, ar, cut) in zip(shade_names, shades):
        mat = {
            "type": "Metallic.MaterialInstance",
            "version": 1,
            "definitionVersion": 1,
            "definition": "asset://Materials/RTXCRChiang.materialdef",
            "parameters": {
                "melanin": mel,
                "melaninRedness": red,
                "longitudinalRoughness": lr,
                "azimuthalRoughness": ar,
                "hairIor": 1.55,
                "cuticleAngle": cut,
            },
        }
        (out_dir / sname).write_text(json.dumps(mat, indent=2) + "\n", encoding="utf-8")
        mat_uris.append(f"asset://{rel_out_from_asset}/{sname}")

    # Depth from out_dir back to Asset/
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

    scene_out = None
    if head_scene_path is not None and head_scene_path.exists():
        sc = json.loads(head_scene_path.read_text(encoding="utf-8"))
        rel_groom = strands_json.relative_to(head_scene_path.parent).as_posix()
        # Preserve any companion grooms (e.g. 3D eyelashes id=2) attached to the head scene
        companions = [g for g in sc.get("world", {}).get("grooms", []) if int(g.get("id", 1)) != 1]
        sc["world"]["grooms"] = [
            {
                "id": 1,
                "name": name,
                "assetPath": rel_groom,
                "visible": True,
            },
            *companions,
        ]
        scene_out = head_scene_path.parent / f"GroomLookDev_Annie_{name}.metallic_scene.json"
        scene_out.write_text(json.dumps(sc, indent=4), encoding="utf-8")
        print(f"[Scene] Wrote Groom LookDev scene: {scene_out}")

    return strands_json, scene_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a Skyrim SE hair .nif into a 3D Metallic Groom (.mgrm v2) asset.")
    parser.add_argument("--hair-nif", type=Path, required=True, help="Path to Skyrim SE hair .nif (or preset .nif)")
    parser.add_argument("--shape-name", type=str, default=None, help="Optional specific NIF shape name (e.g. '0Coven')")
    parser.add_argument("--head-glb", type=Path, default=REPO_ROOT / "Asset/LookDev/GroomShowcase/Candidates/SkyrimAnnie/AnniePortrait.glb")
    parser.add_argument("--head-scene", type=Path, default=REPO_ROOT / "Asset/LookDev/GroomShowcase/GroomLookDev_AnniePortrait.metallic_scene.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder for .mgrm, .strands.json, and Fiber materials")
    parser.add_argument("--name", type=str, required=True, help="Groom asset base name")
    parser.add_argument("--color-preset", choices=sorted(COLOR_PRESETS.keys()), default="chestnut")
    parser.add_argument("--strands", type=int, default=26000, help="Target total 3D strand count (default 26000)")
    parser.add_argument("--points", type=int, default=0, help="Control vertices per strand (0 = length-adaptive 8..14, default 0)")
    parser.add_argument("--max-segments", type=int, default=253500, help="Segment cap leaving headroom for 3D eyelashes + eyebrows within 262K fast path (default 253500)")
    parser.add_argument("--guide-ratio", type=float, default=0.03, help="Fallback guide ratio when ribbon guides are disabled")
    parser.add_argument("--eye-center", type=float, nargs=3, default=[0.0, 6.778, 123.277], help="Skyrim eye center matching AnniePortrait.glb")
    parser.add_argument("--scale", type=float, default=0.05155, help="Skyrim->glTF scale matching AnniePortrait.glb")
    parser.add_argument("--thickness", type=float, default=0.14, help="Volumetric 3D lock thickness ratio relative to ribbon width (default 0.14)")
    parser.add_argument("--clump", type=float, default=0.24, help="Tip sub-clump attraction strength [0..1] (default 0.24)")
    parser.add_argument("--root-radius-min", type=float, default=0.00056, help="Minimum strand root radius in glTF units (default 0.00056)")
    parser.add_argument("--root-radius-max", type=float, default=0.00080, help="Maximum strand root radius in glTF units (default 0.00080)")
    parser.add_argument("--flyaway-ratio", type=float, default=0.012, help="Global flyaway strand ratio outside facial cheek corridor (default 0.012)")
    parser.add_argument("--cheek-flyaway-ratio", type=float, default=0.0, help="Flyaway strand ratio in facial cheek/temple corridor (default 0.0)")
    parser.add_argument("--flyaway-opacity-min", type=float, default=0.64, help="Minimum opacity for flyaway strands (default 0.64)")
    parser.add_argument("--flyaway-opacity-max", type=float, default=0.82, help="Maximum opacity for flyaway strands (default 0.82)")
    parser.add_argument("--cheek-tuck", type=float, default=1.0, help="Cheekbone side-lock clumping & bare-cheek sweep strength [0..1] (default 1.0)")
    parser.add_argument("--mcchar", type=Path, default=None, help="Optional canonical metric .mcchar.json; synthesizes at calibrated portrait scale against full-body surface then maps exactly to metric meters")
    parser.add_argument("--scene-out", type=Path, default=None, help="Optional explicit output .metallic_scene.json path")
    args = parser.parse_args()

    out_dir = args.output_dir if args.output_dir.is_absolute() else (REPO_ROOT / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    head_glb = args.head_glb if args.head_glb.is_absolute() else (REPO_ROOT / args.head_glb)
    head_scene = args.head_scene if args.head_scene.is_absolute() else (REPO_ROOT / args.head_scene)

    print(f"[HairGroom] Parsing {args.hair_nif} ...")
    shapes = parse_nif_shapes(args.hair_nif)
    if args.shape_name:
        picked = [s for s in shapes if s.name.lower() == args.shape_name.lower()]
        if not picked:
            raise RuntimeError(f"Shape {args.shape_name!r} not found in {args.hair_nif}; available={[s.name for s in shapes]}")
    else:
        # Pick primary hair shapes (exclude tiny hairlines/accessories/duplicate HL layers)
        picked = []
        for s in shapes:
            nm = s.name.lower()
            if any(k in nm for k in ("hairline", "collision", "femcol", "cap", "head", "eye", "brow", "mouth")):
                continue
            if nm.endswith("hl") and any(o.name.lower() == nm[:-2] for o in shapes):
                continue
            if len(s.verts) >= 40:
                picked.append(s)
        if not picked:
            picked = [max(shapes, key=lambda x: len(x.verts))]

    # Merge picked hair shapes
    v_list, u_list, n_list, t_list = [], [], [], []
    v_off = 0
    for s in picked:
        print(f"  Using shape {s.name!r}: V={len(s.verts):,}, T={len(s.tris):,}")
        v_list.append(s.verts)
        u_list.append(s.uvs)
        n_list.append(s.normals)
        t_list.append(s.tris + v_off)
        v_off += len(s.verts)

    verts = np.vstack(v_list)
    uvs = np.vstack(u_list)
    normals = np.vstack(n_list)
    tris = np.vstack(t_list)

    eye_center_sky = np.asarray(args.eye_center, dtype=np.float32)
    scalp_center_sky = np.array([0.0, 0.2, eye_center_sky[2] + 1.8], dtype=np.float64)

    ribbons = extract_ribbon_surfaces(verts, uvs, normals, tris, scalp_center_sky)
    if not ribbons:
        raise RuntimeError(f"No valid hair ribbons extracted from {args.hair_nif}")

    head_v, head_n, body_v, body_n = load_head_glb_surface(head_glb)

    # If targeting a canonical metric character (.mcchar.json), map the full-body
    # collision surface into calibrated portrait-normalized units for synthesis,
    # then apply the exact inverse similarity transform to points & radii so
    # full-body shoulder/back collision and metric scale are both exact.
    metric_ratio = 1.0
    portrait_eye_ref = np.array([0.0, 0.1762, 0.3180], dtype=np.float64)
    metric_eye_ref = None
    if args.mcchar is not None:
        mc_path = args.mcchar if args.mcchar.is_absolute() else (REPO_ROOT / args.mcchar)
        mc = json.loads(mc_path.read_text(encoding="utf-8"))
        s_m = float(mc["coordinateSystem"]["skyrimToMeters"])
        g_z = float(mc["coordinateSystem"]["groundZSky"])
        s_p = float(args.scale)
        metric_ratio = s_m / s_p
        # Exact image of eye_center_sky in metric space: (-ex*s_m, (ez - g_z)*s_m, ey*s_m)
        metric_eye_ref = np.array(
            [-float(eye_center_sky[0]) * s_m, (float(eye_center_sky[2]) - g_z) * s_m, float(eye_center_sky[1]) * s_m],
            dtype=np.float64,
        )
        head_v = ((head_v.astype(np.float64) - metric_eye_ref) / metric_ratio + portrait_eye_ref).astype(np.float32)
        body_v = ((body_v.astype(np.float64) - metric_eye_ref) / metric_ratio + portrait_eye_ref).astype(np.float32)
        print(f"[MetricMode] mcchar={mc_path.name} s_m={s_m:.6f} ratio={metric_ratio:.5f} eye_m={metric_eye_ref.round(4)}")

    records, pts, ribbon_ids = synthesize_groom_strands(
        ribbons=ribbons,
        eye_center_sky=eye_center_sky,
        scale=float(args.scale),
        head_v=head_v,
        head_n=head_n,
        body_v=body_v,
        body_n=body_n,
        target_strands=args.strands,
        points_per_strand=args.points,
        max_segments=args.max_segments,
        thickness_scale=args.thickness,
        clump_strength=args.clump,
        root_radius_range=(args.root_radius_min, args.root_radius_max),
        flyaway_ratio=args.flyaway_ratio,
        cheek_flyaway_ratio=args.cheek_flyaway_ratio,
        flyaway_opacity_range=(args.flyaway_opacity_min, args.flyaway_opacity_max),
        cheek_tuck=args.cheek_tuck,
    )

    if metric_eye_ref is not None:
        pts = pts.astype(np.float64)
        pts[:, :3] = (pts[:, :3] - portrait_eye_ref[None, :]) * metric_ratio + metric_eye_ref[None, :]
        pts[:, 3] *= metric_ratio
        pts = pts.astype(np.float32)

    mgrm_path = out_dir / f"{args.name}.mgrm"
    header = struct.pack("<IIII", MGRM_MAGIC, MGRM_V1, len(records), len(pts))
    mgrm_path.write_bytes(header + records.tobytes() + pts.astype(np.float32).tobytes())
    print(f"[Write] Wrote MGRM v1 -> {mgrm_path} ({mgrm_path.stat().st_size / 1e6:.2f} MB)")

    # Upgrade to MGRM v2 with Ribbon-Coherent Guides + ScalpBindings via CookGroomV2
    cook_v2(
        mgrm_path=mgrm_path,
        scalp_glb=head_glb,
        scalp_mesh_index=0,
        guide_ratio=args.guide_ratio,
        eyelash_material=3,
        eyelash_guides=0,
        strand_group_ids=ribbon_ids,
    )

    strands_json, scene_out = write_hair_materials_and_scene(
        out_dir=out_dir,
        name=args.name,
        color_preset=args.color_preset,
        head_scene_path=head_scene if args.scene_out is None else None,
    )
    if args.scene_out is not None and head_scene.exists():
        sc_dst = args.scene_out if args.scene_out.is_absolute() else (REPO_ROOT / args.scene_out)
        sc = json.loads(head_scene.read_text(encoding="utf-8"))
        import os

        rel_groom = Path(os.path.relpath(strands_json, sc_dst.parent)).as_posix()
        companions = [g for g in sc.get("world", {}).get("grooms", []) if int(g.get("id", 1)) != 1]
        sc["world"]["grooms"] = [
            {"id": 1, "name": args.name, "assetPath": rel_groom, "visible": True},
            *companions,
        ]
        sc_dst.write_text(json.dumps(sc, indent=4) + "\n", encoding="utf-8")
        print(f"[Scene] Wrote Groom LookDev scene: {sc_dst}")
    print(f"[Done] Groom ready: {strands_json}")


if __name__ == "__main__":
    main()
