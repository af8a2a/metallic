#!/usr/bin/env python3
"""
Surgically apply lip micro-structure & moist specular upgrades on top of the
committed BisquePortrait skin textures (30286c81 periocular + 771625bc 3-zone
physiological skin & mid-frequency normals remain 100% preserved outside the
mouth region).

Upgrades baked directly from BisquePortrait.glb's 3D lip & parting geometry:
  1. Anatomically fanned vertical lip micro-grooves (pillow-and-valley normal micro-sculpting)
  2. Vermilion border transition & subtle upper-lip Cupid's bow white roll ridge
  3. Deep lip parting crease (mouth slit) & oral commissure (mouth corner) AO/shadow grounding
  4. Inner-to-outer lip moisture gradient (wet inner crown ORM.G -> 0.18..0.22 driving
     BisquePortraitSkin.materialdef clearcoat gloss, satin outer vermilion -> 0.32..0.36)
  5. Elevated vascular lip SSS wrap (ORM.B) & subtle natural rose-berry inner mucosal tint
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ApplyPeriocularSkinUpgrade import blur_2d, whiteout_blend_normal
from BuildBisquePortraitSkinTextures import (
    GLB_PATH,
    OUT_DIR,
    dilate_uv_seams,
    gauss_3d,
    height_to_normal,
    load_glb,
    periodic_value_noise,
    rasterize_uv_attributes,
    read_accessor,
    smoothstep,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply surgical lip microstructure & moist gloss upgrade.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=OUT_DIR,
        help="Directory containing baseline BisquePortrait_Skin_{Albedo,ORM,Normal}.png",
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

    src_albedo_path = args.source_dir / "BisquePortrait_Skin_Albedo.png"
    src_orm_path = args.source_dir / "BisquePortrait_Skin_ORM.png"
    src_normal_path = args.source_dir / "BisquePortrait_Skin_Normal.png"

    albedo_srgb = np.asarray(Image.open(src_albedo_path).convert("RGB"), dtype=np.float32) / 255.0
    orm = np.asarray(Image.open(src_orm_path).convert("RGB"), dtype=np.float32) / 255.0
    normal_rgb = np.asarray(Image.open(src_normal_path).convert("RGB"), dtype=np.float32) / 255.0

    size = albedo_srgb.shape[0]
    assert albedo_srgb.shape == (size, size, 3) and orm.shape == (size, size, 3) and normal_rgb.shape == (size, size, 3)

    if args.uv_cache is not None and args.uv_cache.exists():
        print(f"[LipUpgrade] Loading cached {size}x{size} UV attributes from {args.uv_cache}...")
        cached = np.load(args.uv_cache)
        uv_attrs = cached["uv_attrs"]
        uv_mask = cached["uv_mask"]
    else:
        print(f"[LipUpgrade] Loading {GLB_PATH.name} and rasterizing {size}x{size} 3D position/normal UV attributes...")
        gltf, blob = load_glb(GLB_PATH)
        prim = gltf["meshes"][0]["primitives"][0]
        pos = read_accessor(gltf, blob, prim["attributes"]["POSITION"])
        nrm = read_accessor(gltf, blob, prim["attributes"]["NORMAL"])
        uv = read_accessor(gltf, blob, prim["attributes"]["TEXCOORD_0"])
        indices = read_accessor(gltf, blob, prim["indices"])

        v_attrs = np.concatenate([pos, nrm], axis=1).astype(np.float32)
        uv_attrs, uv_mask = rasterize_uv_attributes(uv, indices, v_attrs, size)
        uv_attrs = dilate_uv_seams(uv_attrs, uv_mask, iterations=20)
        if args.uv_cache is not None:
            args.uv_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.uv_cache, uv_attrs=uv_attrs, uv_mask=uv_mask)

    px = uv_attrs[..., 0]
    py = uv_attrs[..., 1]
    pz = uv_attrs[..., 2]
    nx = uv_attrs[..., 3]
    ny = uv_attrs[..., 4]
    nz = uv_attrs[..., 5]
    ax = np.abs(px)

    albedo_lin = np.power(np.clip(albedo_srgb, 0.0, 1.0), 2.2)

    # -------------------------------------------------------------------------
    # 1. Exact 3D Mouth Gate, Vermilion Mask, and Measured Parting Line Curve
    # -------------------------------------------------------------------------
    # Measured BisquePortrait.glb mouth bounds:
    #   Vermilion X in [-0.095, +0.095], Y in [-0.138, -0.075], Z > 0.34
    #   Parting slit: y_slit(ax) = -0.1024 + 0.0038*gauss(ax,0.044,0.022) - 0.0052*smoothstep(0.055,0.102,ax)
    mouth_3d = (
        (1.0 - smoothstep(0.098, 0.122, ax))
        * smoothstep(-0.158, -0.140, py)
        * (1.0 - smoothstep(-0.068, -0.052, py))
        * smoothstep(0.335, 0.360, pz)
        * smoothstep(-0.45, 0.15, nz)
    )

    y_slit = (
        -0.1024
        + 0.0038 * gauss_3d(ax, 0.044, 0.022)
        - 0.0052 * smoothstep(0.055, 0.102, ax)
    )
    dy_slit = py - y_slit  # >0 = upper lip, <0 = lower lip

    # Linear redness matching BisquePortraitSkin.materialdef's lipMask driver
    drv = albedo_lin[..., 0] - 1.55 * albedo_lin[..., 1]
    vermilion_raw = smoothstep(0.050, 0.130, drv) * mouth_3d
    vermilion = np.clip(blur_2d(vermilion_raw, 1.4), 0.0, 1.0)
    vermilion_core = np.clip(smoothstep(0.28, 0.82, vermilion), 0.0, 1.0)

    # Smooth outer vermilion border band (transitions mucosa into perioral skin)
    border_ring = np.clip(
        smoothstep(0.06, 0.42, vermilion) * (1.0 - smoothstep(0.55, 0.92, vermilion)),
        0.0,
        1.0,
    )
    # Upper-lip Cupid's bow "white roll" ridge right outside upper vermilion border
    upper_white_roll = (
        border_ring
        * smoothstep(0.010, 0.020, dy_slit)
        * (1.0 - smoothstep(0.055, 0.088, ax))
        * smoothstep(0.40, 0.85, nz)
    )
    upper_white_roll = np.clip(blur_2d(upper_white_roll, 1.6), 0.0, 1.0)

    # -------------------------------------------------------------------------
    # 2. Lip Parting Crease (Mouth Slit) & Oral Commissures (Mouth Corners)
    # -------------------------------------------------------------------------
    slit_x_span = 1.0 - smoothstep(0.088, 0.104, ax)
    # Tight core of the mouth parting slit (strongest where upper/lower lips meet & turn inward)
    slit_turn = smoothstep(0.25, 0.85, np.abs(ny)) * (1.0 - smoothstep(0.88, 0.99, nz))
    lip_slit_tight = (
        mouth_3d
        * slit_x_span
        * gauss_3d(dy_slit, 0.0, 0.0028)
        * (0.55 + 0.45 * slit_turn)
    )
    lip_slit_soft = mouth_3d * slit_x_span * gauss_3d(dy_slit, 0.0, 0.0062) * (0.35 + 0.65 * slit_turn)
    lip_slit = np.clip(blur_2d(np.maximum(lip_slit_tight, 0.72 * lip_slit_soft), 1.2), 0.0, 1.0)

    # Oral commissures (left/right recessed mouth corner pockets at |X|~0.094, Y~-0.104)
    mouth_corners = (
        gauss_3d(ax, 0.094, 0.0115)
        * gauss_3d(py, -0.104, 0.0090)
        * smoothstep(0.350, 0.375, pz)
        * smoothstep(-0.10, 0.40, nz)
    )
    mouth_corners = np.clip(blur_2d(mouth_corners, 1.8), 0.0, 1.0)

    # Subtle labiomental shadow directly under plump lower lip overhang
    under_lip_shadow = (
        gauss_3d(ax, 0.0, 0.048)
        * gauss_3d(py, -0.141, 0.0075)
        * smoothstep(0.405, 0.425, pz)
        * smoothstep(0.10, 0.70, -ny)
        * (1.0 - vermilion_core)
    )
    under_lip_shadow = np.clip(blur_2d(under_lip_shadow, 2.5), 0.0, 1.0)

    # -------------------------------------------------------------------------
    # 3. Anatomically Fanned Vertical Lip Micro-Grooves (Pillow & Valley Sculpt)
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(20261209)
    n_warp_lo = periodic_value_noise(size, 24, rng) - 0.5
    n_warp_mid = periodic_value_noise(size, 96, rng) - 0.5
    n_micro = periodic_value_noise(size, 320, rng) - 0.5

    # Fan coordinate: lip lines radiate slightly outward away from mouth center as |X| grows,
    # curving gracefully with the upper/lower vermilion arch
    fan_x = px * (1.0 + 4.2 * np.abs(dy_slit)) + 0.0028 * n_warp_lo + 0.0009 * n_warp_mid

    # Primary anatomical lip folds (~20-24 folds across 0.19m mouth width -> freq ~ 120 cyc/m)
    # Use asymmetric pillow-and-valley waveform: wide plump convex pillows, crisp narrow concave valleys
    p1 = fan_x * (2.0 * math.pi * 118.0) + dy_slit * 14.0 * np.sign(px)
    p2 = fan_x * (2.0 * math.pi * 195.0) - dy_slit * 10.0 * np.sign(px) + 1.3 + n_warp_mid * 2.2
    p3 = fan_x * (2.0 * math.pi * 310.0) + n_warp_mid * 3.1

    # Sharp concave valleys: -exp(-((sin)^2)/w) gives narrow crease dimples between smooth plump pillows
    valley_primary = -np.exp(-((np.sin(0.5 * p1) ** 2) / 0.16))
    valley_secondary = -np.exp(-((np.sin(0.5 * p2) ** 2) / 0.22))
    pillow_undulation = np.cos(p1) * 0.35 + np.cos(p2) * 0.20 + np.cos(p3) * 0.12

    # Modulate groove depth: deepest on plump lower-lip body & mid-upper lip;
    # softer at outer vermilion border and inside deep mouth slit
    lower_lip_weight = smoothstep(-0.002, 0.012, -dy_slit)
    groove_envelope = (
        vermilion_core
        * (0.68 + 0.32 * lower_lip_weight)
        * (1.0 - 0.65 * lip_slit_tight)
        * (1.0 - 0.45 * mouth_corners)
        * (0.80 + 0.20 * n_warp_lo)
    )
    groove_envelope = np.clip(blur_2d(groove_envelope, 1.2), 0.0, 1.0)

    # Combine micro-grooves + subtle Cupid's bow white roll convex ridge + corner pocket dimple
    lip_groove_field = (
        0.52 * valley_primary
        + 0.28 * valley_secondary
        + 0.20 * pillow_undulation
        + 0.12 * n_micro
    )
    lip_height = (
        0.72 * lip_groove_field * groove_envelope
        + 0.22 * upper_white_roll
        - 0.35 * lip_slit_tight
        - 0.22 * mouth_corners
    )
    # Very light anti-alias smoothing so 2048px gradients stay silky without shimmer
    lip_height = blur_2d(lip_height, 0.75)

    lip_normal = height_to_normal(lip_height, strength=1.75, periodic=False)
    normal_blend_weight = np.clip(
        blur_2d(
            np.maximum.reduce([groove_envelope, upper_white_roll, lip_slit, mouth_corners]),
            2.2,
        ),
        0.0,
        1.0,
    )

    # Groove valley mask in [0, 1] for subtle crevice shading & roughness contrast
    valley_mask = np.clip((-0.65 * valley_primary - 0.35 * valley_secondary - 0.30) * 1.45, 0.0, 1.0) * groove_envelope

    # -------------------------------------------------------------------------
    # 4. Inner-to-Outer Lip Moisture Gradient (Drives Skin Material Clearcoat)
    # -------------------------------------------------------------------------
    # Moist inner lip crown: strongest along wet mucosal line & plump central lower lip,
    # softly tapering to drier satin finish at outer vermilion edge
    center_crown = 1.0 - smoothstep(0.052, 0.088, ax)
    lower_crown = smoothstep(-0.002, 0.006, -dy_slit) * (1.0 - smoothstep(0.024, 0.036, -dy_slit))
    upper_inner = smoothstep(-0.002, 0.005, dy_slit) * (1.0 - smoothstep(0.011, 0.022, dy_slit))
    inner_moist = (
        vermilion_core
        * center_crown
        * np.clip(0.95 * lower_crown + 0.72 * upper_inner, 0.0, 1.0)
        * (1.0 - 0.75 * lip_slit_tight)
    )
    inner_moist = np.clip(blur_2d(inner_moist, 2.0), 0.0, 1.0)

    # Locality mask (outside this mask, committed 30286c81 / 771625bc maps stay untouched!)
    edit_region = np.maximum.reduce(
        [
            vermilion,
            border_ring,
            upper_white_roll,
            lip_slit,
            mouth_corners,
            under_lip_shadow,
            normal_blend_weight,
        ]
    )

    # -------------------------------------------------------------------------
    # 5. Apply Surgical Edits to ORM (R=Cavity AO, G=Roughness, B=SSS Wrap)
    # -------------------------------------------------------------------------
    ao = orm[..., 0].copy()
    rough = orm[..., 1].copy()
    sss = orm[..., 2].copy()

    ao *= 1.0 - 0.68 * lip_slit
    ao *= 1.0 - 0.48 * mouth_corners
    ao *= 1.0 - 0.24 * under_lip_shadow
    ao *= 1.0 - 0.14 * valley_mask
    ao = np.clip(ao, 0.16, 1.0)

    # Lip roughness: satin outer vermilion (~0.33) -> moist inner crown (~0.18),
    # slightly rougher inside micro-groove valleys (+0.05) and deep mouth slit (+0.12)
    lip_target_rough = 0.34 - 0.16 * inner_moist + 0.055 * valley_mask + 0.12 * lip_slit_tight
    rough = rough * (1.0 - vermilion) + lip_target_rough * vermilion
    # Subtle satin sheen along Cupid's bow white roll; matte corners & under-lip shadow
    rough = rough * (1.0 - 0.35 * upper_white_roll) + 0.39 * (0.35 * upper_white_roll)
    rough += 0.06 * mouth_corners * (1.0 - vermilion) + 0.03 * under_lip_shadow
    rough = np.clip(rough, 0.17, 0.78)

    # Elevated thin vascular mucosa SSS wrap on plump lip body
    sss = sss * (1.0 - vermilion) + np.clip(0.84 + 0.10 * inner_moist - 0.15 * lip_slit, 0.65, 0.96) * vermilion

    orm_out = np.stack([ao, rough, sss], axis=-1)
    orm_dilated = dilate_uv_seams(orm_out, uv_mask, iterations=12)
    seam_edit = (~uv_mask) & (blur_2d((edit_region > 0.02).astype(np.float32), 6.0) > 0.02)
    orm_final = np.where(uv_mask[..., None], orm_out, np.where(seam_edit[..., None], orm_dilated, orm))

    # -------------------------------------------------------------------------
    # 6. Apply Surgical Edits to Linear Albedo
    # -------------------------------------------------------------------------
    # Natural rose-berry hemoglobin richness on inner vermilion (reduces flat orange-salmon cast)
    albedo_lin[..., 0] *= 1.0 + 0.02 * vermilion_core - 0.04 * inner_moist
    albedo_lin[..., 1] *= 1.0 - 0.08 * vermilion_core - 0.09 * inner_moist
    albedo_lin[..., 2] *= 1.0 - 0.03 * vermilion_core - 0.05 * inner_moist

    # Subtle micro-groove crevice shading (warm rosy depth inside vertical folds)
    albedo_lin[..., 0] *= 1.0 - 0.09 * valley_mask
    albedo_lin[..., 1] *= 1.0 - 0.14 * valley_mask
    albedo_lin[..., 2] *= 1.0 - 0.13 * valley_mask

    # Crisp recessed lip parting line & oral commissures grounding
    albedo_lin[..., 0] *= (1.0 - 0.46 * lip_slit) * (1.0 - 0.22 * mouth_corners) * (1.0 - 0.10 * under_lip_shadow)
    albedo_lin[..., 1] *= (1.0 - 0.56 * lip_slit) * (1.0 - 0.26 * mouth_corners) * (1.0 - 0.11 * under_lip_shadow)
    albedo_lin[..., 2] *= (1.0 - 0.54 * lip_slit) * (1.0 - 0.25 * mouth_corners) * (1.0 - 0.10 * under_lip_shadow)

    # Delicate luminous Cupid's bow white roll edge highlight
    albedo_lin *= (1.0 + 0.035 * upper_white_roll)[..., None]

    albedo_out_srgb = np.power(np.clip(albedo_lin, 0.0, 1.0), 1.0 / 2.2)
    albedo_dilated = dilate_uv_seams(albedo_out_srgb, uv_mask, iterations=12)
    albedo_final = np.where(uv_mask[..., None], albedo_out_srgb, np.where(seam_edit[..., None], albedo_dilated, albedo_srgb))

    # -------------------------------------------------------------------------
    # 7. Apply Surgical Lip Normal Blend onto Existing Skin Normal
    # -------------------------------------------------------------------------
    normal_blended = whiteout_blend_normal(normal_rgb, lip_normal, normal_blend_weight)
    normal_final = np.where((uv_mask & (normal_blend_weight > 1e-4))[..., None], normal_blended, normal_rgb)

    # Save outputs
    args.out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(albedo_final, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(
        args.out_dir / "BisquePortrait_Skin_Albedo.png"
    )
    Image.fromarray((np.clip(orm_final, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(
        args.out_dir / "BisquePortrait_Skin_ORM.png"
    )
    Image.fromarray((np.clip(normal_final, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(
        args.out_dir / "BisquePortrait_Skin_Normal.png"
    )

    # Diagnostics
    total_uv = int(np.sum(uv_mask))
    edited_px = int(np.sum((edit_region > 0.02) & uv_mask))
    print(f"[LipUpgrade] Saved upgraded skin maps to {args.out_dir}")
    print(f"  Edited UV coverage:  {edited_px} / {total_uv} ({100.0 * edited_px / max(total_uv, 1):.2f}%)")
    for name, m in [
        ("vermilion", vermilion),
        ("upper_white_roll", upper_white_roll),
        ("lip_slit", lip_slit),
        ("mouth_corners", mouth_corners),
        ("inner_moist", inner_moist),
        ("valley_mask", valley_mask),
        ("under_lip_shadow", under_lip_shadow),
    ]:
        cnt = int(np.sum((m > 0.05) & uv_mask))
        print(f"  Mask {name:18s}: pixels(>0.05)={cnt:6d}, max={float(m[uv_mask].max()):.3f}")
    outside = uv_mask & (edit_region < 1e-4)
    albedo_drift = float(np.max(np.abs(albedo_final[outside] - albedo_srgb[outside])))
    orm_drift = float(np.max(np.abs(orm_final[outside] - orm[outside])))
    nrm_drift = float(np.max(np.abs(normal_final[outside] - normal_rgb[outside])))
    print(f"  Max drift outside lip masks: albedo={albedo_drift:.6f}, orm={orm_drift:.6f}, normal={nrm_drift:.6f}")


if __name__ == "__main__":
    main()
