#!/usr/bin/env python3
"""
Upgrade facial dermal micro-structure for BisquePortrait:
  1. Rebuild seamlessly tileable 512x512 BisquePortrait_PoreDetail_Normal.png
     with biologically authentic multi-scale sebaceous pore pits (soft rolled rims,
     zero Voronoi grid artifacts) + delicate criss-cross Langer's epidermal
     micro-lines (rhomboid skin micro-facets) for organic specular breakup.
  2. Surgically refine T-zone (nose tip/bridge/wings, central forehead, chin) and
     inner malar cheek sebum roughness, micro-variation, and pore/oil amplitude
     (ORM.G & ORM.B) plus subtle nasal alar crease AO (ORM.R), strictly preserving
     committed periocular (30286c81), lip (2a23e2a5), and brow/lash/hairline
     root-blending (8961cc87) regions untouched.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ApplyPeriocularSkinUpgrade import blur_2d
from BuildBisquePortraitSkinTextures import (
    GLB_PATH,
    OUT_DIR,
    dilate_uv_seams,
    gauss_3d,
    height_to_normal,
    load_glb,
    periodic_value_noise,
    periodic_worley_pores,
    rasterize_uv_attributes,
    read_accessor,
    smoothstep,
)


def periodic_langer_lines(size: int, freq_a: int, freq_b: int, rng: np.random.Generator) -> np.ndarray:
    """
    Seamlessly tileable criss-cross epidermal micro-lines (Langer's dermal tension
    rhomboids). Uses integer-periodic tilted coordinates warped by low-frequency
    periodic noise so tiling is 100% seamless with zero boundary jump.
    """
    u = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]

    warp1 = (periodic_value_noise(size, 8, rng) - 0.5) * 0.14 + (periodic_value_noise(size, 16, rng) - 0.5) * 0.05
    warp2 = (periodic_value_noise(size, 8, rng) - 0.5) * 0.14 + (periodic_value_noise(size, 16, rng) - 0.5) * 0.05

    # Two intersecting diagonal families at integer periodic frequencies (~+-34 deg)
    # Periodic on [0,1)^2 because coefficients are integers!
    p1 = 2.0 * math.pi * (freq_a * u + freq_b * v) + warp1 * (2.0 * math.pi * 2.2)
    p2 = 2.0 * math.pi * (freq_a * u - freq_b * v) + warp2 * (2.0 * math.pi * 2.2)
    p3 = 2.0 * math.pi * (freq_b * u + freq_a * v) + (warp1 - warp2) * (2.0 * math.pi * 1.5)

    # Narrow soft micro-furrows separating gently convex epidermal cells
    furrow1 = -np.exp(-((np.sin(0.5 * p1) ** 2) / 0.14))
    furrow2 = -np.exp(-((np.sin(0.5 * p2) ** 2) / 0.14))
    furrow3 = -np.exp(-((np.sin(0.5 * p3) ** 2) / 0.18))

    # Modulate furrow strength organically so lines never look mechanical/grid-like
    amp1 = 0.55 + 0.45 * periodic_value_noise(size, 12, rng)
    amp2 = 0.55 + 0.45 * periodic_value_noise(size, 12, rng)
    return (0.44 * furrow1 * amp1 + 0.40 * furrow2 * amp2 + 0.16 * furrow3).astype(np.float32)


def build_upgraded_pore_detail(size: int = 512) -> tuple[Image.Image, np.ndarray]:
    """Build multi-scale biological epidermal pore + Langer's micro-line normal map."""
    rng = np.random.default_rng(202612095)

    # Two natural sebaceous pore scales: primary facial pores + finer secondary pores
    pores_primary = periodic_worley_pores(size, 26, rng)
    pores_secondary = periodic_worley_pores(size, 44, rng)

    # Organic Langer's rhomboid dermal mesh connecting pores
    langer_mid = periodic_langer_lines(size, 18, 12, rng)
    langer_fine = periodic_langer_lines(size, 32, 22, rng)

    # Gentle organic epidermal undulation
    cell_lo = periodic_value_noise(size, 20, rng) - 0.5
    cell_hi = periodic_value_noise(size, 64, rng) - 0.5

    height = (
        0.46 * pores_primary
        + 0.24 * pores_secondary
        + 0.18 * langer_mid
        + 0.08 * langer_fine
        + 0.12 * cell_lo
        + 0.06 * cell_hi
    ).astype(np.float32)

    # Light periodic 0.6px smoothing so 1080p grazing highlights stay silky with zero shimmer
    h_smooth = (
        0.60 * height
        + 0.10 * (np.roll(height, 1, 0) + np.roll(height, -1, 0) + np.roll(height, 1, 1) + np.roll(height, -1, 1))
    )
    normal_rgb = height_to_normal(h_smooth, strength=4.60, periodic=True)
    return Image.fromarray((normal_rgb * 255.0 + 0.5).astype(np.uint8)), normal_rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="Upgrade dermal micro-pores and T-zone/cheek sebum ORM.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=OUT_DIR,
        help="Directory containing committed 8961cc87 BisquePortrait_Skin_ORM.png",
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
        help="Optional .npz cache path for rasterized 3D position/normal UV attributes",
    )
    args = parser.parse_args()

    # 1. Build upgraded 512x512 seamlessly tileable dermal pore + Langer's line normal map
    pore_img, pore_rgb = build_upgraded_pore_detail(512)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pore_img.save(args.out_dir / "BisquePortrait_PoreDetail_Normal.png")
    pn = pore_rgb * 2.0 - 1.0
    print(
        f"[DermalPores] Saved BisquePortrait_PoreDetail_Normal.png "
        f"(nx_std={pn[...,0].std():.4f}, ny_std={pn[...,1].std():.4f}, nz_p05={np.percentile(pn[...,2], 5):.4f})"
    )

    # 2. Surgically refine T-zone & inner malar cheek sebum ORM (preserving eyes, lips, brows, hairline)
    src_orm_path = args.source_dir / "BisquePortrait_Skin_ORM.png"
    orm = np.asarray(Image.open(src_orm_path).convert("RGB"), dtype=np.float32) / 255.0
    size = orm.shape[0]

    if args.uv_cache is not None and args.uv_cache.exists():
        cached = np.load(args.uv_cache)
        uv_attrs = cached["uv_attrs"]
        uv_mask = cached["uv_mask"]
    else:
        gltf, blob = load_glb(GLB_PATH)
        prim = gltf["meshes"][0]["primitives"][0]
        pos = read_accessor(gltf, blob, prim["attributes"]["POSITION"])
        nrm = read_accessor(gltf, blob, prim["attributes"]["NORMAL"])
        uv = read_accessor(gltf, blob, prim["attributes"]["TEXCOORD_0"])
        indices = read_accessor(gltf, blob, prim["indices"])
        v_attrs = np.concatenate([pos, nrm], axis=1).astype(np.float32)
        uv_attrs, uv_mask = rasterize_uv_attributes(uv, indices, v_attrs, size)
        uv_attrs = dilate_uv_seams(uv_attrs, uv_mask, iterations=20)

    px = uv_attrs[..., 0]
    py = uv_attrs[..., 1]
    pz = uv_attrs[..., 2]
    nx = uv_attrs[..., 3]
    ny = uv_attrs[..., 4]
    nz = uv_attrs[..., 5]
    ax = np.abs(px)

    # Protection masks: keep committed periocular, lip, brow, and scalp/hairline zones 100% untouched!
    protect_eye = gauss_3d(ax, 0.124, 0.056) * gauss_3d(py, 0.176, 0.042) * smoothstep(0.28, 0.34, pz)
    protect_brow = gauss_3d(ax, 0.125, 0.072) * gauss_3d(py, 0.232, 0.022) * smoothstep(0.30, 0.36, pz)
    protect_lip = (1.0 - smoothstep(0.095, 0.120, ax)) * smoothstep(-0.155, -0.140, py) * (1.0 - smoothstep(-0.070, -0.052, py)) * smoothstep(0.34, 0.38, pz)
    protect_scalp = smoothstep(0.37, 0.43, py) + smoothstep(0.24, 0.30, ax) * smoothstep(0.20, 0.30, py)
    # Also respect already-darkened cavity AO / wet mucosal roughness from earlier upgrades
    protect_existing = np.clip(
        np.maximum.reduce([protect_eye, protect_brow, protect_lip, protect_scalp]),
        0.0,
        1.0,
    )
    safe_face = np.clip(1.0 - smoothstep(0.15, 0.60, protect_existing), 0.0, 1.0) * smoothstep(0.24, 0.34, pz)

    # Target anatomical dermal zones (aligned to BisquePortrait.glb landmarks):
    # Nose tip (0, 0.046, 0.488), Nose bridge (0, 0.115, 0.43), Nose wings (|x|~0.055, y~0.036)
    nose_tip = gauss_3d(ax, 0.0, 0.048) * gauss_3d(py, 0.046, 0.040) * smoothstep(0.41, 0.46, pz) * safe_face
    nose_bridge = gauss_3d(ax, 0.0, 0.034) * gauss_3d(py, 0.115, 0.060) * smoothstep(0.37, 0.43, pz) * safe_face
    nose_wings = gauss_3d(ax, 0.056, 0.030) * gauss_3d(py, 0.038, 0.030) * smoothstep(0.36, 0.43, pz) * safe_face
    inner_cheeks = gauss_3d(ax, 0.135, 0.062) * gauss_3d(py, 0.055, 0.065) * smoothstep(0.30, 0.38, pz) * safe_face
    glabella_forehead = gauss_3d(ax, 0.0, 0.125) * gauss_3d(py, 0.305, 0.058) * smoothstep(0.30, 0.38, pz) * safe_face
    chin_center = gauss_3d(ax, 0.0, 0.065) * gauss_3d(py, -0.185, 0.040) * smoothstep(0.35, 0.42, pz) * safe_face

    # Subtle nasal alar crease (groove where rounded nose wing tucks into inner cheek: |x|~0.072, y~0.032)
    alar_crease = (
        gauss_3d(ax, 0.072, 0.011)
        * gauss_3d(py, 0.032, 0.022)
        * smoothstep(0.365, 0.405, pz)
        * smoothstep(0.25, 0.85, np.abs(nx))
        * safe_face
    )
    alar_crease = np.clip(blur_2d(alar_crease, 1.8), 0.0, 1.0)

    t_sebum = np.clip(1.0 * nose_tip + 0.80 * nose_bridge + 0.85 * nose_wings + 0.55 * glabella_forehead + 0.50 * chin_center, 0.0, 1.0)
    pore_zone = np.clip(0.95 * nose_wings + 0.85 * nose_tip + 0.78 * inner_cheeks + 0.55 * chin_center + 0.45 * glabella_forehead, 0.0, 1.0)

    # Multi-scale organic sebum blotch & macro-pore roughness variation (breaks up uniform specular blobs!)
    rng = np.random.default_rng(70705079)
    sebum_lo = periodic_value_noise(size, 48, rng) - 0.5
    sebum_mid = periodic_value_noise(size, 144, rng) - 0.5
    sebum_pores = periodic_worley_pores(size, 220, rng)  # negative inside pores

    ao = orm[..., 0].copy()
    rough = orm[..., 1].copy()
    sss_oil = orm[..., 2].copy()

    # 1) Delicate nasal alar crease AO grounding (matches 64 spp PT nasal wing fold)
    ao *= 1.0 - 0.18 * alar_crease
    ao = np.clip(ao, 0.16, 1.0)

    # 2) Living T-zone & inner-cheek micro-roughness (natural hydrated satin-dewy sebum, never greasy plastic)
    # Lower average roughness subtly on nose tip/bridge/wings & inner cheeks while adding rich micro-variation
    rough -= 0.068 * nose_tip
    rough -= 0.052 * nose_bridge
    rough -= 0.055 * nose_wings
    rough -= 0.042 * inner_cheeks
    rough -= 0.038 * glabella_forehead
    rough -= 0.035 * chin_center
    # Organic sebum blotchiness + crisp pore-pit matte contrast (negative sebum_pores -> rougher inside pits!)
    rough += (0.048 * sebum_lo + 0.036 * sebum_mid - 0.042 * sebum_pores) * np.clip(np.maximum(t_sebum, pore_zone), 0.0, 1.0)
    rough += 0.05 * alar_crease
    rough = np.clip(rough, 0.34 * safe_face + 0.17 * (1.0 - safe_face), 0.80)

    # 3) Elevate ORM.B (drives pore normal amplitude + T-zone sebum clearcoat in BisquePortraitSkin.materialdef)
    sss_oil += 0.14 * nose_tip + 0.16 * nose_wings + 0.22 * inner_cheeks + 0.18 * glabella_forehead + 0.12 * chin_center
    sss_oil += (0.08 * sebum_lo + 0.05 * sebum_mid) * pore_zone
    sss_oil = np.clip(sss_oil, 0.20, 0.96)

    edit_region = np.maximum.reduce([t_sebum, pore_zone, alar_crease])
    orm_out = np.stack([ao, rough, sss_oil], axis=-1)
    # Keep pixels outside safe dermal zones bit-for-bit identical to committed 8961cc87 ORM
    orm_final = np.where((uv_mask & (edit_region > 1e-3))[..., None], orm_out, orm)

    Image.fromarray((np.clip(orm_final, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(
        args.out_dir / "BisquePortrait_Skin_ORM.png"
    )

    edited_px = int(np.sum((edit_region > 0.05) & uv_mask))
    total_uv = int(np.sum(uv_mask))
    print(f"[DermalPores] Saved updated BisquePortrait_Skin_ORM.png ({edited_px}/{total_uv} = {100.0*edited_px/max(total_uv,1):.2f}% UV)")
    for name, m in [
        ("nose_tip",    uv_mask & (ax < 0.04) & (py > 0.02) & (py < 0.08) & (pz > 0.43)),
        ("nose_wing",   uv_mask & (ax > 0.03) & (ax < 0.09) & (py > 0.01) & (py < 0.07) & (pz > 0.36)),
        ("inner_cheek", uv_mask & (ax > 0.09) & (ax < 0.19) & (py > 0.02) & (py < 0.12) & (pz > 0.32)),
        ("forehead",    uv_mask & (ax < 0.15) & (py > 0.26) & (py < 0.36) & (pz > 0.32)),
        ("chin",        uv_mask & (ax < 0.08) & (py > -0.22) & (py < -0.15) & (pz > 0.36)),
    ]:
        if np.any(m):
            print(f"  {name:12s}: AO={orm_final[...,0][m].mean():.3f} Rough={orm_final[...,1][m].mean():.3f} (std {orm_final[...,1][m].std():.3f}) Oil/Pore={orm_final[...,2][m].mean():.3f}")
    outside = uv_mask & (edit_region <= 1e-3)
    print(f"  Max ORM drift outside dermal zones: {float(np.max(np.abs(orm_final[outside] - orm[outside]))):.6f}")


if __name__ == "__main__":
    main()
