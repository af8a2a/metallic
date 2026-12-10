#!/usr/bin/env python3
"""
Generate anatomically realistic 3D curved Groom eyelashes (.mgrm v2, 0 guides +
rigid eyelid scalpBindings + matte-satin Chiang Fiber materials) directly from a
Skyrim SE preset .nif (or extracted lash-card anchor strips) aligned to a target
Metallic head GLB (e.g. AnniePortrait.glb).

Replaces flat alpha-cutout Skyrim eyelash cards (which look like stiff plastic
tubes / sawtooth triangles in macro closeups) with 640+ individually curved,
nonlinearly needle-tapered 3D keratin fibers across staggered upper/lower lash
follicle rows:
  - Upper lid (3 staggered follicle rows, ~235 lashes/eye):
      * Inner baby-lash row (42-62% length, 22-30 um) for velvety lashline depth
      * Primary C-curl row (3.3-9.3 mm, 28-40 um root -> ~2.5 um needle tip)
      * Upper flutter row (slight CC-curl lift & natural organic micro-clumping)
      * Emerges slightly forward-downward from the eyelid margin before sweeping
        gracefully upward and fanning laterally toward the outer canthus.
  - Lower lid (2 staggered micro-rows, ~85 lashes/eye):
      * Ultra-fine (18-25 um root -> ~1.6 um needle tip), delicate reverse-J
        downward curve with sparse inner tear-duct taper and airy outer clustering.
  - Packed as MGRM v2 with HasScalpBindings ONLY (guideCount = 0):
      * Zero XPBD wind flutter / gravity droop / head-ellipsoid collider push.
      * Real-time eyelid triangle tracking when head animation is active.
      * Total ~3,200 segments fits cleanly alongside 257K hair grooms within the
        262,144 real-time strand fast-path budget.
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
    SCALP_BIND_DTYPE,
    bind_roots_to_scalp,
    read_glb_mesh,
)

FLAG_HAS_SCALP_BINDINGS = 0x2


def catmull_rom_chain(pts: np.ndarray, s_eval: np.ndarray) -> np.ndarray:
    """Evaluate a smooth centripetal-like Catmull-Rom spline through ordered 3D points."""
    n = len(pts)
    if n == 1:
        return np.repeat(pts, len(s_eval), axis=0)
    if n == 2:
        t = s_eval[:, None]
        return pts[0] * (1.0 - t) + pts[1] * t

    # Arc-length parameterization along the control polyline
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = max(float(cum[-1]), 1e-8)
    u_ctrl = cum / total

    # Pad phantom endpoints linearly
    p_ext = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    out = np.empty((len(s_eval), 3), dtype=np.float64)
    for k, sv in enumerate(np.clip(s_eval, 0.0, 1.0)):
        idx = int(np.searchsorted(u_ctrl, sv, side="right")) - 1
        idx = max(0, min(n - 2, idx))
        u0, u1 = u_ctrl[idx], u_ctrl[idx + 1]
        lt = (sv - u0) / max(u1 - u0, 1e-8)
        lt2 = lt * lt
        lt3 = lt2 * lt
        p0, p1, p2, p3 = p_ext[idx], p_ext[idx + 1], p_ext[idx + 2], p_ext[idx + 3]
        out[k] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * lt
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * lt2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * lt3
        )
    return out


def extract_lash_curves_from_nif(
    nif_path: Path,
    eye_center_sky: np.ndarray,
    scale: float,
    head_glb: Path | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Extract exact 3D upper & lower eyelid root/tip guide polylines for both eyes
    directly from the Skyrim RaceMenu preset .nif eye sub-mesh lash components.
    """
    shapes = parse_nif_shapes(nif_path)
    head = None
    eye = None
    for s in shapes:
        k = classify_shape(s)
        if k == "head" and head is None:
            head = s
        elif k == "eyes" and eye is None:
            eye = s
    if head is None or eye is None:
        raise RuntimeError(f"Could not find head+eyes shapes in {nif_path}")

    r_head, t_head = np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    for r_b, t_b, _s_b in head.skin_bones:
        inv_orig = -r_b.T @ t_b
        if inv_orig[2] > 100.0:
            r_head, t_head = r_b, t_b
            break

    if float(eye.verts[:, 2].max()) < 40.0 and eye.skin_bones:
        r_p, t_p, _ = eye.skin_bones[0]
        v_bone = eye.verts @ r_p.T + t_p
        eye_verts = ((v_bone - t_head) @ r_head).astype(np.float32)
    else:
        eye_verts = eye.verts

    # Connected components on eye mesh (same UV split as ConvertSkyrimPresetToHeadGlb.py)
    n_e = len(eye_verts)
    e0 = np.concatenate([eye.tris[:, 0], eye.tris[:, 1], eye.tris[:, 2]])
    e1 = np.concatenate([eye.tris[:, 1], eye.tris[:, 2], eye.tris[:, 0]])
    adj = csr_matrix((np.ones(len(e0), dtype=np.uint8), (e0, e1)), shape=(n_e, n_e))
    nc, lab = connected_components(adj, directed=False)

    lash_comps = []
    for ci in range(nc):
        m = lab == ci
        up = eye.uvs[m]
        u_min = float(up[:, 0].min())
        v_min, v_max = float(up[:, 1].min()), float(up[:, 1].max())
        if v_max > 0.68:
            continue  # eyeball sphere
        if u_min > 0.80:
            continue  # caruncle or DX9 shadow hack card
        vg = skyrim_to_gltf_pos(eye_verts[m], eye_center_sky, scale).astype(np.float64)
        lash_comps.append((vg, up.astype(np.float64)))

    if not lash_comps:
        raise RuntimeError(f"No eyelash card components found in {nif_path}")

    return _build_eyelid_polylines(lash_comps, head_glb=head_glb)


def extract_lash_curves_from_glb(glb_path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Extract upper/lower eyelid root/tip polylines from an existing GLB that still contains *_Lashes."""
    gltf, bin_data = load_glb(glb_path)
    lash_nodes = [n for n in gltf["nodes"] if "Lash" in n.get("name", "")]
    if not lash_nodes:
        raise RuntimeError(f"No *_Lashes node found in {glb_path}")
    prim = gltf["meshes"][lash_nodes[0]["mesh"]]["primitives"][0]
    lv = read_accessor(gltf, bin_data, prim["attributes"]["POSITION"]).astype(np.float64)
    lu = read_accessor(gltf, bin_data, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
    lt = read_accessor(gltf, bin_data, prim["indices"]).reshape(-1, 3)

    e0 = np.concatenate([lt[:, 0], lt[:, 1], lt[:, 2]])
    e1 = np.concatenate([lt[:, 1], lt[:, 2], lt[:, 0]])
    adj = csr_matrix((np.ones(len(e0), dtype=np.uint8), (e0, e1)), shape=(len(lv), len(lv)))
    nc, lab = connected_components(adj, directed=False)
    lash_comps = [(lv[lab == ci], lu[lab == ci]) for ci in range(nc)]
    return _build_eyelid_polylines(lash_comps, head_glb=glb_path)


def _dedup_ordered_pts(pts: np.ndarray, tol: float = 0.0025) -> np.ndarray:
    kept = [pts[0]]
    for p in pts[1:]:
        if float(np.linalg.norm(p - kept[-1])) > tol:
            kept.append(p)
    return np.asarray(kept, dtype=np.float64)


def _build_eyelid_polylines(
    lash_comps: list[tuple[np.ndarray, np.ndarray]],
    head_glb: Path | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Group raw Skyrim lash card components into Left/Right x Upper/Lower smooth
    inner->outer eyelid root & tip polylines. Uses distance to the head eyelid
    margin when available so forward mid-arc vertices never pollute the root curve.
    """
    head_tree = None
    if head_glb is not None and head_glb.exists():
        hv, _ = read_glb_mesh(head_glb, 0)
        head_tree = cKDTree(hv)

    out: dict[str, dict[str, np.ndarray]] = {}
    for side_name, sign_x in (("right", 1.0), ("left", -1.0)):
        side_comps = [c for c in lash_comps if (float(c[0][:, 0].mean()) * sign_x) > 0.0]
        if not side_comps:
            continue

        # Lower lid sits clearly below upper lid in mean Y
        y_means = [float(c[0][:, 1].mean()) for c in side_comps]
        y_split = 0.5 * (min(y_means) + max(y_means))
        upper_comps = [c for c, ym in zip(side_comps, y_means) if ym >= y_split]
        lower_comps = [c for c, ym in zip(side_comps, y_means) if ym < y_split]

        def extract_root_and_tip(comps: list[tuple[np.ndarray, np.ndarray]], root_v_thresh: float, tip_v_thresh: float):
            r_pts, t_pts = [], []
            for vg, uv in comps:
                # True eyelid-margin root vertices sit directly on the head skin (d_head < 0.0035)
                # AND have high V; this strictly rejects mid-arc floating card vertices like v=9!
                if head_tree is not None:
                    dh, _ = head_tree.query(vg)
                    r_mask = (dh < 0.0035) & (uv[:, 1] >= root_v_thresh * 0.90)
                    if not np.any(r_mask):
                        r_mask = uv[:, 1] >= root_v_thresh
                else:
                    r_mask = uv[:, 1] >= root_v_thresh
                t_mask = uv[:, 1] <= tip_v_thresh
                if np.any(r_mask):
                    r_pts.append(vg[r_mask])
                if np.any(t_mask):
                    t_pts.append(vg[t_mask])
            r_all = np.vstack(r_pts)
            t_all = np.vstack(t_pts)
            # Sort strictly from inner canthus (smaller |X|) -> outer canthus (larger |X|)
            eye_c = np.array([sign_x * 0.125, float(r_all[:, 1].mean()), 0.285], dtype=np.float64)
            r_ang = np.arctan2((r_all[:, 0] - eye_c[0]) * sign_x, np.maximum(r_all[:, 2] - eye_c[2], 1e-4))
            t_ang = np.arctan2((t_all[:, 0] - eye_c[0]) * sign_x, np.maximum(t_all[:, 2] - eye_c[2], 1e-4))
            r_ord = _dedup_ordered_pts(r_all[np.argsort(r_ang)])
            t_ord = _dedup_ordered_pts(t_all[np.argsort(t_ang)])
            return r_ord, t_ord

        up_root, up_tip = extract_root_and_tip(upper_comps, root_v_thresh=0.295, tip_v_thresh=0.14)
        lo_root, lo_tip = extract_root_and_tip(lower_comps, root_v_thresh=0.145, tip_v_thresh=0.14)
        out[f"{side_name}_upper"] = {"root": up_root, "tip": up_tip, "sign_x": np.array([sign_x])}
        out[f"{side_name}_lower"] = {"root": lo_root, "tip": lo_tip, "sign_x": np.array([sign_x])}

    return out


def synthesize_eyelashes(
    curves: dict[str, dict[str, np.ndarray]],
    head_glb: Path,
    upper_per_eye: int = 235,
    lower_per_eye: int = 85,
    points_per_lash: int = 6,
    seed: int = 20261210,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesize 3D anatomically curved, staggered-row, nonlinearly needle-tapered
    upper & lower eyelashes anchored seamlessly into the eyelid margins of head_glb.
    """
    rng = np.random.default_rng(seed)

    # Load head eyelid mesh (index 0) for micro-accurate root embedding & eyeball clearance
    head_v, head_idx = read_glb_mesh(head_glb, 0)
    head_tris = head_idx.reshape(-1, 3)
    head_n = compute_smooth_normals(head_v.astype(np.float32), head_tris).astype(np.float64)
    head_tree = cKDTree(head_v)

    # Also load eyeballs (if present) to guarantee zero lash penetration into cornea/sclera
    gltf, bin_data = load_glb(head_glb)
    eye_nodes = [n for n in gltf["nodes"] if "Eyes" in n.get("name", "")]
    eye_tree = None
    eye_v = None
    eye_n = None
    if eye_nodes:
        ep = gltf["meshes"][eye_nodes[0]["mesh"]]["primitives"][0]
        eye_v = read_accessor(gltf, bin_data, ep["attributes"]["POSITION"]).astype(np.float64)
        et = read_accessor(gltf, bin_data, ep["indices"]).reshape(-1, 3)
        eye_n = compute_smooth_normals(eye_v.astype(np.float32), et).astype(np.float64)
        eye_tree = cKDTree(eye_v)

    t_vals = np.linspace(0.0, 1.0, points_per_lash, dtype=np.float64)
    # Cubic Bezier basis matrix evaluated at t_vals (P, 4)
    omt = 1.0 - t_vals
    B0 = omt ** 3
    B1 = 3.0 * (omt ** 2) * t_vals
    B2 = 3.0 * omt * (t_vals ** 2)
    B3 = t_vals ** 3

    strand_pts_list: list[np.ndarray] = []
    strand_nrm_list: list[np.ndarray] = []
    strand_mat_list: list[int] = []
    strand_opa_list: list[float] = []

    def generate_lid(
        key: str,
        is_upper: bool,
        count: int,
    ) -> None:
        if key not in curves:
            return
        data = curves[key]
        sign_x = float(data["sign_x"][0])
        root_ctrl = data["root"]
        tip_ctrl = data["tip"]

        # Dense reference tangent / outward frame along the eyelid margin
        # Stratified s positions with organic jitter; upper starts smoothly past caruncle,
        # lower skips inner tear duct cleanly.
        s_lo = 0.045 if is_upper else 0.14
        s_hi = 0.990 if is_upper else 0.945
        s_base = np.linspace(s_lo, s_hi, count) + rng.uniform(-0.004, 0.004, size=count)
        s_base = np.clip(s_base, s_lo, s_hi)

        # Evaluate eyelid root curve & tangent
        p_root = catmull_rom_chain(root_ctrl, s_base)
        p_root_eps = catmull_rom_chain(root_ctrl, np.clip(s_base + 0.012, 0.0, 1.0))
        tang = p_root_eps - p_root
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)

        # Reference lash direction from raw card root -> tip curve (captures exact eyelid slope)
        p_tip_ref = catmull_rom_chain(tip_ctrl, s_base)
        ref_vec = p_tip_ref - p_root
        ref_len = np.linalg.norm(ref_vec, axis=1)
        ref_dir = ref_vec / np.maximum(ref_len[:, None], 1e-8)

        # Organic micro-cluster attractors along the lashline (gentle feathery whisper tufts,
        # NOT heavy cartoon triangles and NOT ruler-parallel toothbrush bristles!)
        n_clumps = 24 if is_upper else 12
        clump_s = np.sort(rng.uniform(s_lo + 0.02, s_hi - 0.02, size=n_clumps))
        clump_yaw = rng.uniform(-0.075, 0.075, size=n_clumps)
        clump_curl = rng.uniform(-0.08, 0.10, size=n_clumps)

        # Closest head vertex on eyelid margin to seat roots seamlessly inside skin
        _, h_nn = head_tree.query(p_root)
        lid_skin_p = head_v[h_nn]
        lid_skin_n = head_n[h_nn]

        up_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        fwd_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        lat_axis = np.array([sign_x, 0.0, 0.0], dtype=np.float64)

        for i in range(count):
            s = float(s_base[i])
            ci = int(np.argmin(np.abs(clump_s - s)))
            ds_clump = float(clump_s[ci] - s)

            # Anatomical follicle row assignment & growth phase layering (silky natural lashes,
            # refined fineness so closeups look genuinely organic instead of heavy false lashes)
            roll = rng.random()
            if is_upper:
                if roll < 0.24:
                    # Row 0: inner waterline baby lash (velvety lashline depth)
                    row_y_off = -0.00040
                    row_z_off = -0.00055
                    len_tier = rng.uniform(0.42, 0.64)
                    r_root = rng.uniform(0.00015, 0.00021)
                    curl_tier = rng.uniform(0.68, 0.88)
                    mat_id = 1
                    opa = rng.uniform(0.68, 0.84)
                elif roll < 0.72:
                    # Row 1: primary graceful natural C-curl lashes
                    row_y_off = rng.uniform(-0.00018, 0.00038)
                    row_z_off = rng.uniform(-0.00018, 0.00028)
                    len_tier = rng.uniform(0.84, 1.08)
                    r_root = rng.uniform(0.00020, 0.00030)
                    curl_tier = rng.uniform(0.88, 1.10)
                    mat_id = 0
                    opa = rng.uniform(0.78, 0.92)
                else:
                    # Row 2: upper outer-margin flutter lashes (soft airy depth)
                    row_y_off = rng.uniform(0.00045, 0.00105)
                    row_z_off = rng.uniform(0.00005, 0.00045)
                    len_tier = rng.uniform(0.74, 1.00)
                    r_root = rng.uniform(0.00017, 0.00025)
                    curl_tier = rng.uniform(0.98, 1.18)
                    mat_id = 0 if rng.random() < 0.55 else 1
                    opa = rng.uniform(0.66, 0.84)
            else:
                # Lower lid: 2 ultra-delicate gossamer rows seated directly on lower lash margin
                if roll < 0.38:
                    row_y_off = rng.uniform(0.00070, 0.00110)
                    row_z_off = rng.uniform(-0.00060, -0.00015)
                    len_tier = rng.uniform(0.50, 0.76)
                    r_root = rng.uniform(0.00012, 0.00017)
                    curl_tier = rng.uniform(0.78, 1.00)
                else:
                    row_y_off = rng.uniform(0.00020, 0.00075)
                    row_z_off = rng.uniform(-0.00035, 0.00010)
                    len_tier = rng.uniform(0.78, 1.12)
                    r_root = rng.uniform(0.00014, 0.00020)
                    curl_tier = rng.uniform(0.90, 1.14)
                mat_id = 1
                opa = rng.uniform(0.48, 0.72)

            # Anatomical length bell curve along inner -> outer lid (natural portrait proportions)
            if is_upper:
                # Delicate short inner corner (~3mm), natural silky peak at s=0.72 (~7.8mm), soft outer taper
                bell = (
                    0.30
                    + 0.70 * (math.sin(min(1.0, max(0.0, (s + 0.04) / 1.08)) * math.pi * 0.78) ** 0.85)
                    + 0.14 * math.exp(-(((s - 0.78) / 0.19) ** 2))
                )
                outer_taper = 1.0 - 0.24 * max(0.0, (s - 0.86) / 0.14) ** 1.5
                base_len = 0.0248 * bell * outer_taper
                r_root *= 0.72 + 0.28 * min(1.0, s / 0.28)
            else:
                # Ultra-delicate lower lashes (~1.5mm inner -> ~3.3mm outer-center)
                bell = 0.32 + 0.68 * (math.sin(min(1.0, max(0.0, (s - 0.08) / 0.92)) * math.pi * 0.88) ** 0.80)
                base_len = 0.0108 * bell
                r_root *= 0.78 + 0.22 * min(1.0, (s - 0.12) / 0.30)

            L = base_len * len_tier

            # Anchor root tightly into eyelid margin skin (zero gap at macro zoom)
            root_pos = 0.82 * p_root[i] + 0.18 * lid_skin_p[i]
            root_pos = root_pos + np.array([0.0, row_y_off, row_z_off - 0.0016], dtype=np.float64)

            # Natural lateral fanning angle along eyelid arch (lower lashes sweep gently laterally too
            # so they never read as stiff vertical comb-ticks!)
            if is_upper:
                fan_lateral = -0.24 * (1.0 - s) ** 1.6 + 0.56 * (s ** 1.40)
            else:
                fan_lateral = -0.15 * (1.0 - s) ** 1.4 + 0.68 * (s ** 1.15)
            clump_pull = np.clip(ds_clump * (5.5 if is_upper else 7.0), -0.18, 0.18)
            is_cross = rng.random() < 0.10
            jitter_yaw = rng.uniform(-0.18, 0.18) if is_cross else rng.uniform(-0.085, 0.085)
            jitter_pitch = rng.uniform(-0.075, 0.075)

            # Forward emergence direction (blend card reference direction with clean anatomical forward+fan)
            ref_d = ref_dir[i]
            if is_upper:
                # Natural upper lashes emerge forward & gently downward off lid margin, then sweep forward-up in graceful J/C-curl
                d_emerge = (
                    0.86 * fwd_axis
                    + (fan_lateral * 0.60 + float(clump_yaw[ci]) * 0.4 + jitter_yaw * 0.45) * lat_axis
                    + (-0.18 + 0.08 * s + jitter_pitch * 0.4) * up_axis
                )
                d_emerge = 0.68 * d_emerge + 0.32 * np.array([ref_d[0], min(ref_d[1], 0.02), max(ref_d[2], 0.55)])
                d_emerge /= max(float(np.linalg.norm(d_emerge)), 1e-8)

                # Refined natural curl lift (graceful forward-upward sweep, avoiding over-curled false-lash look)
                curl_lift = (0.56 + 0.18 * math.sin(s * math.pi) + float(clump_curl[ci])) * curl_tier
                d_curl = (
                    0.70 * fwd_axis
                    + (fan_lateral * 0.98 + clump_pull + float(clump_yaw[ci]) + jitter_yaw) * lat_axis
                    + (curl_lift + jitter_pitch) * up_axis
                )
                d_curl /= max(float(np.linalg.norm(d_curl)), 1e-8)

                c0 = root_pos
                c1 = root_pos + d_emerge * (0.38 * L)
                c2 = c1 + (0.46 * d_emerge + 0.54 * d_curl) * (0.38 * L)
                c3 = c2 + (0.14 * d_emerge + 0.86 * d_curl + 0.16 * curl_tier * up_axis) * (0.32 * L)
            else:
                # Delicate lower lashes sweep forward, gently downward, and noticeably outward laterally
                d_emerge = (
                    0.80 * fwd_axis
                    + (fan_lateral * 0.62 + jitter_yaw * 0.5) * lat_axis
                    + (-0.36 + jitter_pitch * 0.4) * up_axis
                )
                d_emerge = 0.68 * d_emerge + 0.32 * np.array([ref_d[0], min(ref_d[1], -0.12), max(ref_d[2], 0.48)])
                d_emerge /= max(float(np.linalg.norm(d_emerge)), 1e-8)

                drop_strength = (0.64 + 0.14 * (1.0 - s) + float(clump_curl[ci]) * 0.5) * curl_tier
                d_curl = (
                    0.56 * fwd_axis
                    + (fan_lateral * 0.96 + clump_pull * 1.25 + float(clump_yaw[ci]) + jitter_yaw) * lat_axis
                    + (-drop_strength + jitter_pitch) * up_axis
                )
                d_curl /= max(float(np.linalg.norm(d_curl)), 1e-8)

                c0 = root_pos
                c1 = root_pos + d_emerge * (0.36 * L)
                c2 = c1 + (0.48 * d_emerge + 0.52 * d_curl) * (0.36 * L)
                c3 = c2 + (0.18 * d_emerge + 0.82 * d_curl - 0.08 * curl_tier * up_axis) * (0.32 * L)

            pts_3d = B0[:, None] * c0 + B1[:, None] * c1 + B2[:, None] * c2 + B3[:, None] * c3

            # Safety push against eyeball cornea so no inner-row baby lash ever pokes into the sclera
            if eye_tree is not None and eye_v is not None and eye_n is not None:
                ed, enn = eye_tree.query(pts_3d[1:])
                near_e = ed < 0.012
                if np.any(near_e):
                    e_sd = np.sum((pts_3d[1:][near_e] - eye_v[enn[near_e]]) * eye_n[enn[near_e]], axis=1)
                    pen_e = e_sd < 0.0018
                    if np.any(pen_e):
                        idx_e = np.nonzero(near_e)[0][pen_e]
                        pts_3d[1 + idx_e] += (0.0018 - e_sd[pen_e])[:, None] * eye_n[enn[near_e][pen_e]]

            # Nonlinear gossamer needle-feathered tip taper (eliminates blunt plastic pipe ends!)
            # Root stays firm for lashline definition; mid-to-tip tapers rapidly down to ~7.5% needle point
            taper = (1.0 - 0.26 * (t_vals ** 1.10)) * (1.0 - 0.90 * (t_vals ** 2.10))
            rads = (r_root * taper).astype(np.float32)

            packed = np.empty((points_per_lash, 4), dtype=np.float32)
            packed[:, :3] = pts_3d.astype(np.float32)
            packed[:, 3] = rads

            # Outward shading normal for smooth Chiang hair sheen without harsh edge flips
            n_out = d_emerge + (0.35 * up_axis if is_upper else -0.35 * up_axis)
            n_out /= max(float(np.linalg.norm(n_out)), 1e-8)

            strand_pts_list.append(packed)
            strand_nrm_list.append(n_out.astype(np.float32))
            strand_mat_list.append(mat_id)
            strand_opa_list.append(float(opa))

    generate_lid("right_upper", is_upper=True, count=upper_per_eye)
    generate_lid("left_upper", is_upper=True, count=upper_per_eye)
    generate_lid("right_lower", is_upper=False, count=lower_per_eye)
    generate_lid("left_lower", is_upper=False, count=lower_per_eye)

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
    records["id"] = np.arange(90000, 90000 + n_strands, dtype=np.uint32)
    records["material"] = np.asarray(strand_mat_list, dtype=np.uint32)
    records["opacity"] = np.asarray(strand_opa_list, dtype=np.float32)
    nrms = np.vstack(strand_nrm_list)
    records["nx"] = nrms[:, 0]
    records["ny"] = nrms[:, 1]
    records["nz"] = nrms[:, 2]
    records["pointOffset"] = np.arange(0, n_strands * points_per_lash, points_per_lash, dtype=np.uint32)
    records["pointCount"] = points_per_lash

    return records, flat_pts


def write_eyelash_mgrm_v2(
    mgrm_path: Path,
    records: np.ndarray,
    flat_pts: np.ndarray,
    head_glb: Path,
    scalp_mesh_index: int = 0,
) -> None:
    """
    Write MGRM v2 with HasScalpBindings ONLY (flags=0x2, guideCount=0):
      - Zero XPBD wind/gravity/collider simulation on eyelashes
      - Exact rigid eyelid triangle tracking during head/facial motion
    """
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
        0,  # guideCount = 0 (rigid scalp-bound eyelashes, zero wind!)
        0,  # guidePointCount = 0
        FLAG_HAS_SCALP_BINDINGS,
        0,  # reserved0
        0,
        0,
        0,
        0,
    )
    payload = header + records.tobytes() + flat_pts.astype(np.float32).tobytes() + render_scalp.tobytes()
    mgrm_path.write_bytes(payload)
    print(
        f"[EyelashGroom] Wrote {mgrm_path} (.mgrm v2, {mgrm_path.stat().st_size / 1e3:.1f} KB): "
        f"strands={n_strands}, points={n_pts}, segments={n_pts - n_strands}, guides=0 (rigid scalp-bound), "
        f"eyelidDist med={float(np.median(render_dists)):.5f} max={float(render_dists.max()):.5f}"
    )


def write_eyelash_materials_and_json(out_dir: Path, name: str) -> Path:
    """Write organic matte-satin Chiang Fiber materials and .strands.json for 3D eyelashes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_out = out_dir.relative_to(REPO_ROOT / "Asset").as_posix()

    # Two subtly varied matte-satin organic keratin lash fibers (never harsh grey plastic specular!)
    mat_specs = [
        (
            f"{name}_PrimaryFiber.material",
            {
                "melanin": 0.90,
                "melaninRedness": 0.05,
                "longitudinalRoughness": 0.40,
                "azimuthalRoughness": 0.38,
                "hairIor": 1.55,
                "cuticleAngle": 2.4,
            },
        ),
        (
            f"{name}_FineFiber.material",
            {
                "melanin": 0.84,
                "melaninRedness": 0.08,
                "longitudinalRoughness": 0.44,
                "azimuthalRoughness": 0.42,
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
    parser = argparse.ArgumentParser(description="Generate realistic 3D curved Groom eyelashes (.mgrm v2) for a Skyrim preset head.")
    parser.add_argument("--preset-nif", type=Path, default=None, help="Path to Skyrim RaceMenu preset .nif (preferred source for exact lash card geometry)")
    parser.add_argument("--head-glb", type=Path, required=True, help="Target Metallic head GLB (e.g. AnniePortrait.glb)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder for AnnieEyelashes.mgrm, .strands.json, and Fiber materials")
    parser.add_argument("--name", type=str, default="AnnieEyelashes", help="Output groom asset base name")
    parser.add_argument("--eye-center", type=float, nargs=3, default=[0.0, 6.778, 123.277], help="Skyrim eye center matching head GLB")
    parser.add_argument("--scale", type=float, default=0.05155, help="Skyrim->glTF scale matching head GLB")
    parser.add_argument("--upper-per-eye", type=int, default=235, help="Upper eyelash strands per eye (default 235)")
    parser.add_argument("--lower-per-eye", type=int, default=85, help="Lower eyelash strands per eye (default 85)")
    parser.add_argument("--points", type=int, default=6, help="Control vertices per eyelash curve (default 6 = 5 segments)")
    args = parser.parse_args()

    head_glb = args.head_glb if args.head_glb.is_absolute() else (REPO_ROOT / args.head_glb)
    out_dir = args.output_dir if args.output_dir.is_absolute() else (REPO_ROOT / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eye_center_sky = np.asarray(args.eye_center, dtype=np.float32)
    if args.preset_nif is not None:
        curves = extract_lash_curves_from_nif(args.preset_nif, eye_center_sky, float(args.scale), head_glb=head_glb)
    else:
        curves = extract_lash_curves_from_glb(head_glb)

    records, flat_pts = synthesize_eyelashes(
        curves=curves,
        head_glb=head_glb,
        upper_per_eye=args.upper_per_eye,
        lower_per_eye=args.lower_per_eye,
        points_per_lash=args.points,
    )

    mgrm_path = out_dir / f"{args.name}.mgrm"
    write_eyelash_mgrm_v2(mgrm_path, records, flat_pts, head_glb, scalp_mesh_index=0)
    strands_json = write_eyelash_materials_and_json(out_dir, args.name)
    print(f"[Done] 3D Eyelash Groom ready: {strands_json}")


if __name__ == "__main__":
    main()
