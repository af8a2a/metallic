#!/usr/bin/env python3
"""Cook a Metallic .mgrm v1/v2 groom binary into .mgrm v2 with Guides and Scalp bindings.

Matches Source/Runtime/Scene/StrandAsset.cpp (saveStrandAssetBinaryV2) and
Source/Runtime/Scene/GroomBuilder.cpp (farthest-point guide sampling, 3-nearest
guide weights, and exact Ericson closest-point-on-triangle scalp projection).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Sequence

import numpy as np

MGRM_MAGIC = 0x4D52474D
MGRM_V1 = 1
MGRM_V2 = 2
FLAG_HAS_GUIDES = 1 << 0
FLAG_HAS_SCALP = 1 << 1

STRAND_REC_DTYPE = np.dtype(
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
)
POINT_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "<f4")])
GUIDE_REC_DTYPE = np.dtype(
    [
        ("id", "<u4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("pointOffset", "<u4"),
        ("pointCount", "<u4"),
    ]
)
GUIDE_BIND_DTYPE = np.dtype(
    [
        ("g0", "<u4"),
        ("g1", "<u4"),
        ("g2", "<u4"),
        ("w0", "<f4"),
        ("w1", "<f4"),
        ("w2", "<f4"),
        ("clump", "<f4"),
        ("frizz", "<f4"),
        ("curlAmp", "<f4"),
        ("curlFreq", "<f4"),
    ]
)
SCALP_BIND_DTYPE = np.dtype(
    [
        ("tri", "<u4"),
        ("u", "<f4"),
        ("v", "<f4"),
        ("rootOffset", "<f4"),
        ("px", "<f4"),
        ("py", "<f4"),
        ("pz", "<f4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("tx", "<f4"),
        ("ty", "<f4"),
        ("tz", "<f4"),
    ]
)


def read_mgrm_base(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    magic, version, strand_count, point_count = struct.unpack_from("<4I", data, 0)
    if magic != MGRM_MAGIC or version not in (MGRM_V1, MGRM_V2):
        raise ValueError(f"Unsupported .mgrm header in {path}: magic=0x{magic:08x} ver={version}")
    header_bytes = 16 if version == MGRM_V1 else 48
    recs = np.frombuffer(data, dtype=STRAND_REC_DTYPE, count=strand_count, offset=header_bytes).copy()
    pts_off = header_bytes + strand_count * STRAND_REC_DTYPE.itemsize
    pts = np.frombuffer(data, dtype=POINT_DTYPE, count=point_count, offset=pts_off).copy()
    return recs, pts


def read_glb_mesh(glb_path: Path, mesh_index: int) -> tuple[np.ndarray, np.ndarray]:
    data = glb_path.read_bytes()
    magic, _, _ = struct.unpack_from("<3I", data, 0)
    if magic != 0x46546C67:
        raise ValueError(f"{glb_path} is not a valid GLB file")
    json_len, _ = struct.unpack_from("<2I", data, 12)
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, _ = struct.unpack_from("<2I", data, bin_off)
    blob = data[bin_off + 8 : bin_off + 8 + bin_len]

    def read_accessor(acc_idx: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ctype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[acc["componentType"]]
        cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(blob, dtype=ctype, count=acc["count"] * cnt, offset=off)
        return arr.reshape(-1, cnt) if cnt > 1 else arr

    mesh = gltf["meshes"][mesh_index]
    all_pos = []
    all_idx = []
    vert_base = 0
    for prim in mesh["primitives"]:
        pos = read_accessor(prim["attributes"]["POSITION"]).astype(np.float64)
        idx = read_accessor(prim["indices"]).astype(np.uint32) + vert_base
        all_pos.append(pos)
        all_idx.append(idx)
        vert_base += len(pos)
    return np.vstack(all_pos), np.concatenate(all_idx)


def farthest_point_sample(roots: np.ndarray, count: int) -> list[int]:
    n = len(roots)
    count = max(1, min(count, n))
    min_d2 = np.full(n, np.inf, dtype=np.float64)
    chosen = np.zeros(n, dtype=bool)
    picked: list[int] = []
    next_idx = 0
    for _ in range(count):
        chosen[next_idx] = True
        picked.append(int(next_idx))
        diff = roots - roots[next_idx]
        d2 = np.einsum("ij,ij->i", diff, diff)
        np.minimum(min_d2, d2, out=min_d2)
        min_d2[chosen] = -1.0
        next_idx = int(np.argmax(min_d2))
    return picked


def compute_guide_bindings_for_group(
    strand_roots: np.ndarray,
    strand_mids: np.ndarray,
    guide_roots: np.ndarray,
    guide_mids: np.ndarray,
    global_guide_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(strand_roots)
    g = len(guide_roots)
    k = min(3, g)
    out_idx = np.zeros((n, 3), dtype=np.uint32)
    out_w = np.zeros((n, 3), dtype=np.float32)

    chunk = 1024
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sr = strand_roots[start:end, None, :]
        sm = strand_mids[start:end, None, :]
        dr = sr - guide_roots[None, :, :]
        dm = sm - guide_mids[None, :, :]
        dist = np.sqrt(4.0 * np.einsum("ijk,ijk->ij", dr, dr) + np.einsum("ijk,ijk->ij", dm, dm))

        if g > k:
            part = np.argpartition(dist, kth=k - 1, axis=1)[:, :k]
            rows = np.arange(end - start)[:, None]
            part_d = dist[rows, part]
            order = np.argsort(part_d, axis=1)
            best_local = part[rows, order]
            best_d = part_d[rows, order]
        else:
            order = np.argsort(dist, axis=1)[:, :k]
            rows = np.arange(end - start)[:, None]
            best_local = order
            best_d = dist[rows, order]

        for row in range(end - start):
            gi = global_guide_indices[best_local[row]]
            bd = best_d[row]
            if bd[0] <= 1e-6 or k == 1:
                out_idx[start + row] = (gi[0], gi[0], gi[0])
                out_w[start + row] = (1.0, 0.0, 0.0)
            else:
                eps = max(float(bd[0]) * 0.1, 1e-5)
                rw = np.zeros(3, dtype=np.float64)
                for j in range(k):
                    out_idx[start + row, j] = gi[j]
                    rw[j] = 1.0 / (float(bd[j]) + eps)
                for j in range(k, 3):
                    out_idx[start + row, j] = gi[0]
                    rw[j] = 0.0
                rw /= rw.sum()
                out_w[start + row] = rw.astype(np.float32)

    return out_idx, out_w


def closest_point_on_triangles_batch(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact Ericson closest point from single point p (3,) to M triangles (M,3)."""
    ab = b - a
    ac = c - a
    ap = p[None, :] - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p[None, :] - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p[None, :] - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    m = len(a)
    u = np.zeros(m, dtype=np.float64)
    v = np.zeros(m, dtype=np.float64)
    q = np.empty((m, 3), dtype=np.float64)
    done = np.zeros(m, dtype=bool)

    # Region A
    mask = (d1 <= 0.0) & (d2 <= 0.0)
    q[mask] = a[mask]
    done |= mask

    # Region B
    mask = (~done) & (d3 >= 0.0) & (d4 <= d3)
    q[mask] = b[mask]
    u[mask] = 1.0
    done |= mask

    # Edge AB
    mask = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask):
        denom = d1[mask] - d3[mask]
        um = np.where(denom > 1e-12, d1[mask] / np.where(denom > 1e-12, denom, 1.0), 0.0)
        u[mask] = um
        q[mask] = a[mask] + ab[mask] * um[:, None]
        done |= mask

    # Region C
    mask = (~done) & (d6 >= 0.0) & (d5 <= d6)
    q[mask] = c[mask]
    v[mask] = 1.0
    done |= mask

    # Edge AC
    mask = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask):
        denom = d2[mask] - d6[mask]
        vm = np.where(denom > 1e-12, d2[mask] / np.where(denom > 1e-12, denom, 1.0), 0.0)
        v[mask] = vm
        q[mask] = a[mask] + ac[mask] * vm[:, None]
        done |= mask

    # Edge BC
    mask = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(mask):
        t0 = d4[mask] - d3[mask]
        t1 = d5[mask] - d6[mask]
        denom = t0 + t1
        wm = np.where(denom > 1e-12, t0 / np.where(denom > 1e-12, denom, 1.0), 0.0)
        u[mask] = 1.0 - wm
        v[mask] = wm
        q[mask] = b[mask] + (c[mask] - b[mask]) * wm[:, None]
        done |= mask

    # Face interior
    mask = ~done
    if np.any(mask):
        denom = 1.0 / np.maximum(va[mask] + vb[mask] + vc[mask], 1e-12)
        um = vb[mask] * denom
        vm = vc[mask] * denom
        u[mask] = um
        v[mask] = vm
        q[mask] = a[mask] + ab[mask] * um[:, None] + ac[mask] * vm[:, None]

    diff = p[None, :] - q
    d2_out = np.einsum("ij,ij->i", diff, diff)
    return q, u, v, d2_out


def compute_triangle_frame(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, u: float, v: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    ab = b - a
    ac = c - a
    n_raw = np.cross(ab, ac)
    n_len2 = float(np.dot(n_raw, n_raw))
    if n_len2 <= 1e-14:
        return None
    normal = n_raw / math.sqrt(n_len2)
    t_raw = ab - normal * float(np.dot(ab, normal))
    if float(np.dot(t_raw, t_raw)) <= 1e-14:
        t_raw = ac - normal * float(np.dot(ac, normal))
    if float(np.dot(t_raw, t_raw)) <= 1e-14:
        axis = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t_raw = np.cross(axis, normal)
    t_len = math.sqrt(max(float(np.dot(t_raw, t_raw)), 1e-14))
    tangent = t_raw / t_len
    w0 = 1.0 - u - v
    pos = a * w0 + b * u + c * v
    return pos, normal, tangent


def bind_roots_to_scalp(
    roots: np.ndarray, verts: np.ndarray, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    tris = indices.reshape(-1, 3)
    a_all = verts[tris[:, 0]]
    b_all = verts[tris[:, 1]]
    c_all = verts[tris[:, 2]]

    ab_all = b_all - a_all
    ac_all = c_all - a_all
    n_all = np.cross(ab_all, ac_all)
    valid_tri = np.einsum("ij,ij->i", n_all, n_all) > 1e-14
    valid_ids = np.nonzero(valid_tri)[0]

    a_v = a_all[valid_ids]
    b_v = b_all[valid_ids]
    c_v = c_all[valid_ids]
    tri_min = np.minimum(np.minimum(a_v, b_v), c_v)
    tri_max = np.maximum(np.maximum(a_v, b_v), c_v)
    tri_cent = (a_v + b_v + c_v) / 3.0

    # Pre-sort triangle circumradii for fast exact lower-bound pruning.
    r_a = np.linalg.norm(a_v - tri_cent, axis=1)
    r_b = np.linalg.norm(b_v - tri_cent, axis=1)
    r_c = np.linalg.norm(c_v - tri_cent, axis=1)
    tri_rad = np.maximum(np.maximum(r_a, r_b), r_c)

    from scipy.spatial import cKDTree

    # Split triangles into normal-sized (indexed by cKDTree) and rare oversized outliers
    # so a single large shoulder/base triangle never inflates query_ball_point radius.
    rad_cap = float(np.percentile(tri_rad, 99.0))
    small_mask = tri_rad <= rad_cap
    small_ids = np.nonzero(small_mask)[0]
    large_ids = np.nonzero(~small_mask)[0]

    tri_tree = cKDTree(tri_cent[small_ids])
    _, seed_small = tri_tree.query(roots, k=1, workers=-1)

    out = np.zeros(len(roots), dtype=SCALP_BIND_DTYPE)
    dists = np.zeros(len(roots), dtype=np.float64)

    for i, p in enumerate(roots):
        seed_idx = int(small_ids[int(seed_small[i])])
        _, _, _, d2_0 = closest_point_on_triangles_batch(
            p, a_v[seed_idx : seed_idx + 1], b_v[seed_idx : seed_idx + 1], c_v[seed_idx : seed_idx + 1]
        )
        ub = math.sqrt(float(d2_0[0])) + 1e-7
        cand_small = tri_tree.query_ball_point(p, ub + rad_cap)
        if cand_small:
            cand = small_ids[np.asarray(cand_small, dtype=np.int64)]
            if len(large_ids) > 0:
                cand = np.concatenate([cand, large_ids])
        else:
            cand = np.concatenate([np.array([seed_idx], dtype=np.int64), large_ids])

        q, u, v, d2 = closest_point_on_triangles_batch(p, a_v[cand], b_v[cand], c_v[cand])
        best_local = int(np.argmin(d2))
        best_vidx = int(cand[best_local])
        best_tri = int(valid_ids[best_vidx])
        bu = float(np.clip(u[best_local], 0.0, 1.0))
        bv = float(np.clip(v[best_local], 0.0, 1.0))
        if bu + bv > 1.0:
            s = bu + bv
            bu /= s
            bv /= s
        frame = compute_triangle_frame(a_v[best_vidx], b_v[best_vidx], c_v[best_vidx], bu, bv)
        assert frame is not None
        fpos, fnorm, ftan = frame
        best_q = q[best_local]
        root_offset = float(np.dot(p - best_q, fnorm))

        out[i] = (
            best_tri,
            np.float32(bu),
            np.float32(bv),
            np.float32(root_offset),
            np.float32(best_q[0]),
            np.float32(best_q[1]),
            np.float32(best_q[2]),
            np.float32(fnorm[0]),
            np.float32(fnorm[1]),
            np.float32(fnorm[2]),
            np.float32(ftan[0]),
            np.float32(ftan[1]),
            np.float32(ftan[2]),
        )
        dists[i] = math.sqrt(float(d2[best_local]))

    return out, dists


def cook_v2(
    mgrm_path: Path,
    scalp_glb: Path,
    scalp_mesh_index: int,
    guide_ratio: float,
    eyelash_material: int | None,
    eyelash_guides: int,
    strand_group_ids: np.ndarray | None = None,
    max_guide_points: int = 15800,
) -> None:
    recs, pts = read_mgrm_base(mgrm_path)
    # Sort strands by id ascending (matches sortStrandsPreservingBindings in StrandAsset.cpp)
    order = np.argsort(recs["id"])
    recs = recs[order]
    if strand_group_ids is not None:
        strand_group_ids = np.asarray(strand_group_ids, dtype=np.int32)[order]

    # Repack points cleanly in sorted strand order
    new_pts_list = []
    offset = 0
    for i in range(len(recs)):
        poff = int(recs["pointOffset"][i])
        pcnt = int(recs["pointCount"][i])
        new_pts_list.append(pts[poff : poff + pcnt])
        recs["pointOffset"][i] = offset
        offset += pcnt
    pts = np.concatenate(new_pts_list)

    n_strands = len(recs)
    roots = np.stack(
        [pts["x"][recs["pointOffset"]], pts["y"][recs["pointOffset"]], pts["z"][recs["pointOffset"]]],
        axis=-1,
    ).astype(np.float64)
    mid_idx = recs["pointOffset"] + (recs["pointCount"] // 2)
    mids = np.stack([pts["x"][mid_idx], pts["y"][mid_idx], pts["z"][mid_idx]], axis=-1).astype(np.float64)

    tips = np.stack(
        [
            pts["x"][recs["pointOffset"] + recs["pointCount"] - 1],
            pts["y"][recs["pointOffset"] + recs["pointCount"] - 1],
            pts["z"][recs["pointOffset"] + recs["pointCount"] - 1],
        ],
        axis=-1,
    ).astype(np.float64)
    chord_lens = np.linalg.norm(tips - roots, axis=-1)

    if strand_group_ids is not None:
        # Ribbon-coherent guide extraction: one canonical centerline guide per hair ribbon so
        # overlapping Skyrim card layers move in parallel unison without cross-ribbon shearing.
        unique_groups = np.unique(strand_group_ids)
        picked_per_group: list[int] = []
        group_to_picked: dict[int, int] = {}
        group_dirs: list[np.ndarray] = []
        group_centers: list[np.ndarray] = []
        group_sizes: list[int] = []
        group_pcnts: list[int] = []

        for gid in unique_groups:
            members = np.nonzero(strand_group_ids == gid)[0]
            if len(members) == 0:
                continue
            c_root = roots[members].mean(axis=0)
            c_mid = mids[members].mean(axis=0)
            c_tip = tips[members].mean(axis=0)
            d2 = (
                2.0 * np.sum((roots[members] - c_root) ** 2, axis=1)
                + np.sum((mids[members] - c_mid) ** 2, axis=1)
                + np.sum((tips[members] - c_tip) ** 2, axis=1)
            )
            best_si = int(members[int(np.argmin(d2))])
            picked_per_group.append(best_si)
            group_to_picked[int(gid)] = len(picked_per_group) - 1
            v = tips[best_si] - roots[best_si]
            v /= max(float(np.linalg.norm(v)), 1e-6)
            group_dirs.append(v)
            group_centers.append(0.5 * (roots[best_si] + mids[best_si]))
            group_sizes.append(len(members))
            group_pcnts.append(int(recs["pointCount"][best_si]))

        # Enforce max_guide_points budget cleanly (keep largest/longest ribbons as guides;
        # bind any dropped tiny ribbons to the closest same-direction kept guide).
        n_g = len(picked_per_group)
        keep_mask = np.ones(n_g, dtype=bool)
        total_gpts = sum(group_pcnts)
        if total_gpts > max_guide_points:
            drop_order = np.argsort(group_sizes)
            for idx in drop_order:
                if total_gpts <= max_guide_points:
                    break
                keep_mask[idx] = False
                total_gpts -= group_pcnts[idx]

        kept_slots = np.nonzero(keep_mask)[0]
        guide_src = np.array([picked_per_group[k] for k in kept_slots], dtype=np.int64)
        kept_centers = np.asarray([group_centers[k] for k in kept_slots], dtype=np.float64)
        kept_dirs = np.asarray([group_dirs[k] for k in kept_slots], dtype=np.float64)
        slot_to_guide = np.full(n_g, -1, dtype=np.int32)
        for new_gi, slot in enumerate(kept_slots):
            slot_to_guide[slot] = new_gi
        for slot in range(n_g):
            if slot_to_guide[slot] >= 0:
                continue
            d_pos = np.linalg.norm(kept_centers - group_centers[slot], axis=1)
            cos_dir = np.clip(kept_dirs @ group_dirs[slot], -1.0, 1.0)
            score = d_pos + 0.5 * (1.0 - cos_dir)
            slot_to_guide[slot] = int(np.argmin(score))

        guide_recs = np.zeros(len(guide_src), dtype=GUIDE_REC_DTYPE)
        guide_pts_list = []
        g_off = 0
        for gi, si in enumerate(guide_src):
            r = recs[si]
            poff = int(r["pointOffset"])
            pcnt = int(r["pointCount"])
            guide_recs[gi] = (gi, r["nx"], r["ny"], r["nz"], g_off, pcnt)
            guide_pts_list.append(pts[poff : poff + pcnt])
            g_off += pcnt
        guide_pts = np.concatenate(guide_pts_list)
        guide_roots = roots[guide_src]

        bind_idx = np.zeros((n_strands, 3), dtype=np.uint32)
        bind_w = np.zeros((n_strands, 3), dtype=np.float32)
        for i in range(n_strands):
            gi = int(slot_to_guide[group_to_picked[int(strand_group_ids[i])]])
            bind_idx[i] = (gi, gi, gi)
            bind_w[i] = (1.0, 0.0, 0.0)
        hair_guide_gids = np.arange(len(guide_src), dtype=np.uint32)
        lash_guide_gids = np.array([], dtype=np.uint32)
    else:
        # Stratified guide extraction: keep scalp hair, short facial/eyebrow hair, and eyelashes isolated.
        target_total = max(1, int(round(n_strands * guide_ratio)))
        groups: list[tuple[np.ndarray, int]] = []
        lash_mask = (recs["material"] == eyelash_material) if eyelash_material is not None else np.zeros(n_strands, dtype=bool)
        brow_mask = (~lash_mask) & (chord_lens < 0.08)
        hair_mask = (~lash_mask) & (~brow_mask)

        lash_indices = np.nonzero(lash_mask)[0]
        brow_indices = np.nonzero(brow_mask)[0]
        hair_indices = np.nonzero(hair_mask)[0]

        n_lash_g = max(2, min(eyelash_guides, len(lash_indices))) if len(lash_indices) > 0 else 0
        n_brow_g = max(4, min(16, len(brow_indices))) if len(brow_indices) > 0 else 0
        n_hair_g = max(1, min(target_total - n_lash_g - n_brow_g, len(hair_indices))) if len(hair_indices) > 0 else 0

        if len(hair_indices) > 0:
            groups.append((hair_indices, n_hair_g))
        if len(brow_indices) > 0:
            groups.append((brow_indices, n_brow_g))
        if len(lash_indices) > 0:
            groups.append((lash_indices, n_lash_g))

        guide_src_parts: list[np.ndarray] = []
        group_guide_gids: list[tuple[np.ndarray, np.ndarray]] = []
        gid_cursor = 0
        for grp_indices, grp_n_guides in groups:
            picked_local = farthest_point_sample(roots[grp_indices], grp_n_guides)
            picked_global = grp_indices[picked_local]
            gids = np.arange(gid_cursor, gid_cursor + len(picked_global), dtype=np.uint32)
            gid_cursor += len(picked_global)
            guide_src_parts.append(picked_global)
            group_guide_gids.append((grp_indices, gids))

        guide_src = np.concatenate(guide_src_parts)
        guide_recs = np.zeros(len(guide_src), dtype=GUIDE_REC_DTYPE)
        guide_pts_list = []
        g_off = 0
        for gi, si in enumerate(guide_src):
            r = recs[si]
            poff = int(r["pointOffset"])
            pcnt = int(r["pointCount"])
            guide_recs[gi] = (gi, r["nx"], r["ny"], r["nz"], g_off, pcnt)
            guide_pts_list.append(pts[poff : poff + pcnt])
            g_off += pcnt
        guide_pts = np.concatenate(guide_pts_list)

        guide_roots = roots[guide_src]
        guide_mids = mids[guide_src]

        bind_idx = np.zeros((n_strands, 3), dtype=np.uint32)
        bind_w = np.zeros((n_strands, 3), dtype=np.float32)
        for grp_indices, gids in group_guide_gids:
            g_idx, g_w = compute_guide_bindings_for_group(
                roots[grp_indices],
                mids[grp_indices],
                guide_roots[gids],
                guide_mids[gids],
                gids,
            )
            bind_idx[grp_indices] = g_idx
            bind_w[grp_indices] = g_w
        hair_guide_gids = group_guide_gids[0][1] if len(group_guide_gids) > 0 else np.array([], dtype=np.uint32)
        lash_guide_gids = group_guide_gids[-1][1] if len(lash_indices) > 0 else np.array([], dtype=np.uint32)

    guide_binds = np.zeros(n_strands, dtype=GUIDE_BIND_DTYPE)
    guide_binds["g0"] = bind_idx[:, 0]
    guide_binds["g1"] = bind_idx[:, 1]
    guide_binds["g2"] = bind_idx[:, 2]
    guide_binds["w0"] = bind_w[:, 0]
    guide_binds["w1"] = bind_w[:, 1]
    guide_binds["w2"] = bind_w[:, 2]
    guide_binds["clump"] = 0.0
    guide_binds["frizz"] = 0.0
    guide_binds["curlAmp"] = 0.0
    guide_binds["curlFreq"] = 0.0

    verts, indices = read_glb_mesh(scalp_glb, scalp_mesh_index)
    render_scalp, render_dists = bind_roots_to_scalp(roots, verts, indices)
    guide_scalp, guide_dists = bind_roots_to_scalp(guide_roots, verts, indices)

    header = struct.pack(
        "<12I",
        MGRM_MAGIC,
        MGRM_V2,
        len(recs),
        len(pts),
        len(guide_recs),
        len(guide_pts),
        FLAG_HAS_GUIDES | FLAG_HAS_SCALP,
        0,
        0,
        0,
        0,
        0,
    )
    tmp_path = mgrm_path.with_suffix(".mgrm.tmp")
    with tmp_path.open("wb") as f:
        f.write(header)
        f.write(recs.tobytes())
        f.write(pts.tobytes())
        f.write(guide_recs.tobytes())
        f.write(guide_pts.tobytes())
        f.write(guide_binds.tobytes())
        f.write(render_scalp.tobytes())
        f.write(guide_scalp.tobytes())
    tmp_path.replace(mgrm_path)

    print(
        f"Cooked {mgrm_path} -> .mgrm v2 ({mgrm_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  strands={len(recs)}, points={len(pts)}, segments={len(pts) - len(recs)}\n"
        f"  guides={len(guide_recs)} (hair={len(hair_guide_gids)}, lash={len(lash_guide_gids)}), "
        f"guidePoints={len(guide_pts)}, guideSegments={len(guide_pts) - len(guide_recs)}\n"
        f"  scalpMesh={scalp_glb.name}[{scalp_mesh_index}] ({len(verts)} verts, {len(indices)//3} tris)\n"
        f"  renderScalpDist: median={np.median(render_dists):.5f}, p95={np.percentile(render_dists, 95):.5f}, max={render_dists.max():.5f}\n"
        f"  guideScalpDist:  median={np.median(guide_dists):.5f}, max={guide_dists.max():.5f}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upgrade .mgrm groom asset to v2 with guides and scalp bindings.")
    parser.add_argument("--mgrm", type=Path, required=True)
    parser.add_argument("--scalp-glb", type=Path, required=True)
    parser.add_argument("--scalp-mesh-index", type=int, default=0)
    parser.add_argument("--guide-ratio", type=float, default=0.03)
    parser.add_argument("--eyelash-material", type=int, default=3)
    parser.add_argument("--eyelash-guides", type=int, default=8)
    args = parser.parse_args(argv)
    cook_v2(
        args.mgrm,
        args.scalp_glb,
        args.scalp_mesh_index,
        args.guide_ratio,
        args.eyelash_material,
        args.eyelash_guides,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
