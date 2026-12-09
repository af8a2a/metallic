#!/usr/bin/env python3
"""
Surgically apply eyebrow-bed, eyelash-root, and scalp/hairline root-blending
upgrades on top of the committed BisquePortrait skin textures (2a23e2a5 lips +
30286c81 periocular + 771625bc facial skin remain 100% preserved outside the
real projected groom root regions).

All masks are derived directly from the exact 15,442 strand scalpBindings and
3D curve points inside ChestnutLob.mgrm projected onto BisquePortrait.glb UVs:
  1. Eyebrow arched follicle bed & velvety warm-taupe under-shadow (920 strands)
  2. Upper & lower eyelash root-line micro-contact darkening (228 + 82 strands)
  3. Scalp crown/parting under-shadow & soft forehead/temple hairline vellus
     feather transition (14,212 strands)
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from ApplyPeriocularSkinUpgrade import blur_2d
from BuildBisquePortraitSkinTextures import (
    GLB_PATH,
    OUT_DIR,
    dilate_uv_seams,
    load_glb,
    rasterize_uv_attributes,
    read_accessor,
)

MGRM_PATH = GLB_PATH.parent / "ChestnutLob.mgrm"


def load_mgrm_strands_and_bindings(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read strand records, control points, and exact scalp bindings from .mgrm v2."""
    raw = path.read_bytes()
    magic, ver, strand_count, point_count, guide_count, guide_point_count, flags = struct.unpack_from("<7I", raw, 0)
    if magic != 0x4D52474D or ver != 2:
        raise ValueError(f"Expected .mgrm v2 file at {path}, got magic=0x{magic:08x} ver={ver}")
    if (flags & 2) == 0:
        raise ValueError(f".mgrm file {path} has no scalpBindings (flags=0x{flags:x})")

    off = 48
    rec_dt = np.dtype(
        [("id", "<u4"), ("mat", "<u4"), ("opacity", "<f4"), ("nrm", "<f4", (3,)), ("ptOff", "<u4"), ("ptCnt", "<u4")]
    )
    pt_dt = np.dtype([("pos", "<f4", (3,)), ("r", "<f4")])
    recs = np.frombuffer(raw, dtype=rec_dt, count=strand_count, offset=off)
    off += strand_count * 32
    pts = np.frombuffer(raw, dtype=pt_dt, count=point_count, offset=off)
    off += point_count * 16
    if flags & 4:  # HasPreviousPositions
        off += point_count * 16
    if flags & 1:  # HasGuides
        off += guide_count * 24 + guide_point_count * 16 + strand_count * 40
    scalp_dt = np.dtype(
        [
            ("tri", "<u4"),
            ("bary", "<f4", (2,)),
            ("rootOff", "<f4"),
            ("restPos", "<f4", (3,)),
            ("restNrm", "<f4", (3,)),
            ("restTan", "<f4", (3,)),
        ]
    )
    scalp_recs = np.frombuffer(raw, dtype=scalp_dt, count=strand_count, offset=off)
    return recs, pts, scalp_recs


def splat_uv_points(uvs: np.ndarray, weights: np.ndarray, size: int) -> np.ndarray:
    """Bilinearly splat (N, 2) UV points into a (size, size) float32 accumulation buffer."""
    grid = np.zeros((size, size), dtype=np.float32)
    if len(uvs) == 0:
        return grid
    fx = np.clip(uvs[:, 0], 0.0, 1.0) * (size - 1)
    fy = np.clip(uvs[:, 1], 0.0, 1.0) * (size - 1)
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, size - 1)
    y1 = np.minimum(y0 + 1, size - 1)
    dx = fx - x0
    dy = fy - y0
    w = weights.astype(np.float32)

    np.add.at(grid, (y0, x0), w * (1.0 - dx) * (1.0 - dy))
    np.add.at(grid, (y0, x1), w * dx * (1.0 - dy))
    np.add.at(grid, (y1, x0), w * (1.0 - dx) * dy)
    np.add.at(grid, (y1, x1), w * dx * dy)
    return grid


def project_brow_sweep_uvs(
    brow_indices: np.ndarray,
    recs: np.ndarray,
    pts: np.ndarray,
    scalp_recs: np.ndarray,
    mesh_pos: np.ndarray,
    mesh_uv: np.ndarray,
    mesh_tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project eyebrow root + mid-shaft positions (t = 0.0, 0.25, 0.50, 0.72) into UV space
    using each bound triangle's exact local 3D-to-UV Jacobian so the brow-bed shadow
    follows the real arched sweep of the eyebrow strands.
    """
    tri_ids = scalp_recs["tri"][brow_indices]
    b0 = scalp_recs["bary"][brow_indices, 0:1]
    b1 = scalp_recs["bary"][brow_indices, 1:2]
    b2 = 1.0 - b0 - b1
    t = mesh_tris[tri_ids]

    p0, p1, p2 = mesh_pos[t[:, 0]], mesh_pos[t[:, 1]], mesh_pos[t[:, 2]]
    u0, u1, u2 = mesh_uv[t[:, 0]], mesh_uv[t[:, 1]], mesh_uv[t[:, 2]]
    root_uv = u0 * b2 + u1 * b0 + u2 * b1
    root_p = p0 * b2 + p1 * b0 + p2 * b1

    # Local affine tangent basis per bound triangle: dp = alpha * e1 + beta * e2
    e1 = p1 - p0
    e2 = p2 - p0
    du1 = u1 - u0
    du2 = u2 - u0
    g11 = np.sum(e1 * e1, axis=1)
    g12 = np.sum(e1 * e2, axis=1)
    g22 = np.sum(e2 * e2, axis=1)
    det = np.maximum(g11 * g22 - g12 * g12, 1e-12)

    all_uvs = [root_uv]
    all_w = [np.full(len(brow_indices), 1.0, dtype=np.float32)]

    pt_off = recs["ptOff"][brow_indices]
    pt_cnt = recs["ptCnt"][brow_indices]
    for frac, weight in [(0.25, 0.85), (0.50, 0.65), (0.72, 0.40)]:
        idx = pt_off + np.minimum(np.round((pt_cnt - 1) * frac).astype(np.int64), pt_cnt - 1)
        dp = pts["pos"][idx] - root_p
        d1 = np.sum(dp * e1, axis=1)
        d2 = np.sum(dp * e2, axis=1)
        alpha = (g22 * d1 - g12 * d2) / det
        beta = (g11 * d2 - g12 * d1) / det
        # Clamp tangent extrusion defensively to ~3 triangle widths
        alpha = np.clip(alpha, -4.0, 4.0)
        beta = np.clip(beta, -4.0, 4.0)
        sample_uv = root_uv + alpha[:, None] * du1 + beta[:, None] * du2
        all_uvs.append(sample_uv)
        all_w.append(np.full(len(brow_indices), weight, dtype=np.float32))

    return np.concatenate(all_uvs, axis=0), np.concatenate(all_w, axis=0)


def density_to_mask(splat: np.ndarray, sigma: float, gain: float) -> np.ndarray:
    """Convolve splatted root impulse map and softly saturate via 1 - exp(-gain * density)."""
    blurred = blur_2d(splat, sigma)
    return np.clip(1.0 - np.exp(-gain * blurred), 0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply surgical eyebrow, eyelash, and hairline root-blending upgrade.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=OUT_DIR,
        help="Directory containing baseline BisquePortrait_Skin_{Albedo,ORM}.png",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Output directory for upgraded textures",
    )
    parser.add_argument(
        "--uv-cache",
        type=Path,
        default=None,
        help="Optional .npz cache path containing uv_mask (from periocular/lip scripts)",
    )
    args = parser.parse_args()

    src_albedo_path = args.source_dir / "BisquePortrait_Skin_Albedo.png"
    src_orm_path = args.source_dir / "BisquePortrait_Skin_ORM.png"

    albedo_srgb = np.asarray(Image.open(src_albedo_path).convert("RGB"), dtype=np.float32) / 255.0
    orm = np.asarray(Image.open(src_orm_path).convert("RGB"), dtype=np.float32) / 255.0
    size = albedo_srgb.shape[0]
    assert albedo_srgb.shape == (size, size, 3) and orm.shape == (size, size, 3)

    print(f"[RootBlend] Loading {GLB_PATH.name} and {MGRM_PATH.name}...")
    gltf, blob = load_glb(GLB_PATH)
    prim = gltf["meshes"][0]["primitives"][0]
    mesh_pos = read_accessor(gltf, blob, prim["attributes"]["POSITION"])
    mesh_uv = read_accessor(gltf, blob, prim["attributes"]["TEXCOORD_0"])
    mesh_indices = read_accessor(gltf, blob, prim["indices"])
    mesh_tris = mesh_indices.reshape(-1, 3)

    if args.uv_cache is not None and args.uv_cache.exists():
        uv_mask = np.load(args.uv_cache)["uv_mask"]
    else:
        _, uv_mask = rasterize_uv_attributes(mesh_uv, mesh_indices, mesh_pos, size)

    recs, pts, scalp_recs = load_mgrm_strands_and_bindings(MGRM_PATH)
    roots_pos = pts["pos"][recs["ptOff"]]
    tips_pos = pts["pos"][recs["ptOff"] + recs["ptCnt"] - 1]
    strand_len = np.linalg.norm(tips_pos - roots_pos, axis=1)

    # Exact root UV from scalpBindings: (1 - u - v) * uv0 + u * uv1 + v * uv2
    valid = scalp_recs["tri"] < len(mesh_tris)
    t_all = mesh_tris[scalp_recs["tri"][valid]]
    b0 = scalp_recs["bary"][valid, 0:1]
    b1 = scalp_recs["bary"][valid, 1:2]
    b2 = 1.0 - b0 - b1
    root_uvs = np.zeros((len(recs), 2), dtype=np.float32)
    root_uvs[valid] = mesh_uv[t_all[:, 0]] * b2 + mesh_uv[t_all[:, 1]] * b0 + mesh_uv[t_all[:, 2]] * b1

    # Classify exact strand groups from ChestnutLob.mgrm
    is_brow = valid & (recs["mat"] != 3) & (roots_pos[:, 1] > 0.20) & (roots_pos[:, 1] < 0.33) & (roots_pos[:, 2] > 0.28) & (strand_len < 0.10)
    is_ulash = valid & (recs["mat"] == 3) & (roots_pos[:, 1] >= 0.172)
    is_llash = valid & (recs["mat"] == 3) & (roots_pos[:, 1] < 0.172)
    is_scalp = valid & (recs["mat"] != 3) & (~is_brow)

    print(
        f"[RootBlend] Projected roots: brows={int(np.sum(is_brow))}, "
        f"upper_lashes={int(np.sum(is_ulash))}, lower_lashes={int(np.sum(is_llash))}, "
        f"scalp_hair={int(np.sum(is_scalp))}"
    )

    # -------------------------------------------------------------------------
    # 1. Eyebrow Follicle Bed & Velvety Arched Brow Shadow
    # -------------------------------------------------------------------------
    brow_root_splat = splat_uv_points(root_uvs[is_brow], np.ones(np.sum(is_brow), dtype=np.float32), size)
    brow_sweep_uvs, brow_sweep_w = project_brow_sweep_uvs(
        np.nonzero(is_brow)[0], recs, pts, scalp_recs, mesh_pos, mesh_uv, mesh_tris
    )
    brow_sweep_splat = splat_uv_points(brow_sweep_uvs, brow_sweep_w, size)

    brow_follicle = density_to_mask(brow_root_splat, sigma=2.4, gain=28.0)
    brow_bed_core = density_to_mask(brow_sweep_splat, sigma=5.8, gain=40.0)
    brow_bed_soft = density_to_mask(brow_sweep_splat, sigma=9.5, gain=32.0)
    brow_bed = np.clip(0.75 * brow_bed_core + 0.28 * brow_bed_soft, 0.0, 1.0)

    # -------------------------------------------------------------------------
    # 2. Upper & Lower Eyelash Root-Line Follicle Contact
    # -------------------------------------------------------------------------
    ulash_splat = splat_uv_points(root_uvs[is_ulash], np.ones(np.sum(is_ulash), dtype=np.float32), size)
    llash_splat = splat_uv_points(root_uvs[is_llash], np.ones(np.sum(is_llash), dtype=np.float32), size)

    ulash_root = np.clip(
        0.65 * density_to_mask(ulash_splat, sigma=2.2, gain=28.0)
        + 0.45 * density_to_mask(ulash_splat, sigma=4.8, gain=36.0),
        0.0,
        1.0,
    )
    llash_root = np.clip(
        0.60 * density_to_mask(llash_splat, sigma=2.4, gain=30.0)
        + 0.45 * density_to_mask(llash_splat, sigma=5.2, gain=42.0),
        0.0,
        1.0,
    )

    # -------------------------------------------------------------------------
    # 3. Scalp Crown/Parting Under-Shadow & Forehead/Temple Hairline Feather
    # -------------------------------------------------------------------------
    scalp_splat = splat_uv_points(root_uvs[is_scalp], np.ones(np.sum(is_scalp), dtype=np.float32), size)
    scalp_bed = density_to_mask(scalp_splat, sigma=13.0, gain=110.0)
    # Broad soft hairline & temple baby-hair vellus halo extending gently past root boundary
    scalp_halo_broad = blur_2d(scalp_bed, 20.0)
    hairline_feather = np.clip(scalp_halo_broad * (1.0 - 0.80 * scalp_bed) * 1.45, 0.0, 1.0)

    # Locality mask (outside this mask, committed lips/eyes/cheeks stay untouched!)
    edit_region = np.maximum.reduce(
        [brow_follicle, brow_bed, ulash_root, llash_root, scalp_bed, hairline_feather]
    )

    # -------------------------------------------------------------------------
    # 4. Apply Surgical Edits to ORM (R=Cavity AO, G=Roughness, B=SSS Wrap)
    # -------------------------------------------------------------------------
    ao = orm[..., 0].copy()
    rough = orm[..., 1].copy()
    sss = orm[..., 2].copy()

    ao *= 1.0 - 0.32 * brow_bed - 0.14 * brow_follicle
    ao *= 1.0 - 0.26 * ulash_root
    ao *= 1.0 - 0.18 * llash_root
    ao *= 1.0 - 0.44 * scalp_bed
    ao *= 1.0 - 0.15 * hairline_feather
    ao = np.clip(ao, 0.16, 1.0)

    # Follicle beds & hair-bearing scalp are slightly more matte so gaps don't glint like bald plastic
    rough = rough * (1.0 - 0.65 * brow_bed) + 0.58 * (0.65 * brow_bed)
    rough = rough * (1.0 - 0.70 * scalp_bed) + 0.63 * (0.70 * scalp_bed)
    rough += 0.04 * hairline_feather + 0.04 * llash_root
    rough = np.clip(rough, 0.17, 0.80)

    # Slightly reduce SSS wrap directly inside dense hair-covered scalp bed
    sss = np.clip(sss * (1.0 - 0.22 * scalp_bed) * (1.0 - 0.10 * brow_bed), 0.20, 1.0)

    orm_out = np.stack([ao, rough, sss], axis=-1)
    orm_dilated = dilate_uv_seams(orm_out, uv_mask, iterations=12)
    seam_edit = (~uv_mask) & (blur_2d((edit_region > 0.02).astype(np.float32), 6.0) > 0.02)
    orm_final = np.where(uv_mask[..., None], orm_out, np.where(seam_edit[..., None], orm_dilated, orm))

    # -------------------------------------------------------------------------
    # 5. Apply Surgical Edits to Linear Albedo
    # -------------------------------------------------------------------------
    albedo_lin = np.power(np.clip(albedo_srgb, 0.0, 1.0), 2.2)

    # Eyebrow arched warm-taupe/umber follicle bed (melts bare skin gaps between brow hairs)
    albedo_lin[..., 0] *= (1.0 - 0.20 * brow_bed) * (1.0 - 0.14 * brow_follicle)
    albedo_lin[..., 1] *= (1.0 - 0.25 * brow_bed) * (1.0 - 0.17 * brow_follicle)
    albedo_lin[..., 2] *= (1.0 - 0.29 * brow_bed) * (1.0 - 0.19 * brow_follicle)

    # Eyelash root contact grounding (tight warm-umber lash follicle base)
    albedo_lin[..., 0] *= (1.0 - 0.18 * ulash_root) * (1.0 - 0.12 * llash_root)
    albedo_lin[..., 1] *= (1.0 - 0.23 * ulash_root) * (1.0 - 0.15 * llash_root)
    albedo_lin[..., 2] *= (1.0 - 0.25 * ulash_root) * (1.0 - 0.16 * llash_root)

    # Scalp bed under-shadow + forehead/temple hairline soft vellus feather
    albedo_lin[..., 0] *= (1.0 - 0.36 * scalp_bed) * (1.0 - 0.13 * hairline_feather)
    albedo_lin[..., 1] *= (1.0 - 0.43 * scalp_bed) * (1.0 - 0.16 * hairline_feather)
    albedo_lin[..., 2] *= (1.0 - 0.47 * scalp_bed) * (1.0 - 0.18 * hairline_feather)

    albedo_out_srgb = np.power(np.clip(albedo_lin, 0.0, 1.0), 1.0 / 2.2)
    albedo_dilated = dilate_uv_seams(albedo_out_srgb, uv_mask, iterations=12)
    albedo_final = np.where(uv_mask[..., None], albedo_out_srgb, np.where(seam_edit[..., None], albedo_dilated, albedo_srgb))

    # Save outputs (Normal map untouched!)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(albedo_final, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(
        args.out_dir / "BisquePortrait_Skin_Albedo.png"
    )
    Image.fromarray((np.clip(orm_final, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(
        args.out_dir / "BisquePortrait_Skin_ORM.png"
    )

    total_uv = int(np.sum(uv_mask))
    edited_px = int(np.sum((edit_region > 0.02) & uv_mask))
    print(f"[RootBlend] Saved root-blended skin maps to {args.out_dir}")
    print(f"  Edited UV coverage:  {edited_px} / {total_uv} ({100.0 * edited_px / max(total_uv, 1):.2f}%)")
    for name, m in [
        ("brow_follicle", brow_follicle),
        ("brow_bed", brow_bed),
        ("ulash_root", ulash_root),
        ("llash_root", llash_root),
        ("scalp_bed", scalp_bed),
        ("hairline_feather", hairline_feather),
    ]:
        cnt = int(np.sum((m > 0.05) & uv_mask))
        print(f"  Mask {name:18s}: pixels(>0.05)={cnt:6d}, max={float(m[uv_mask].max()):.3f}")
    outside = uv_mask & (edit_region < 1e-4)
    alb_drift = float(np.max(np.abs(albedo_final[outside] - albedo_srgb[outside])))
    orm_drift = float(np.max(np.abs(orm_final[outside] - orm[outside])))
    print(f"  Max drift outside root masks: albedo={alb_drift:.6f}, orm={orm_drift:.6f}")


if __name__ == "__main__":
    main()
