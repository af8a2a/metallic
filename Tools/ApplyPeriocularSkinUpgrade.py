#!/usr/bin/env python3
"""
Surgically apply periocular micro-anatomy upgrades on top of the existing
BisquePortrait skin textures (771625bc 3-zone physiological skin & mid-frequency
anatomical normals remain 100% preserved outside the periocular masks).

Upgrades baked directly from BisquePortrait.glb's 3D eyelid & eyeball geometry:
  1. Upper eyelid lash-root grounding & wet inner margin
  2. Sculpted upper supratarsal eyelid crease normal indentation & orbital AO
  3. Moist rosy inner eye corner (medial canthus / caruncle) & tear duct gloss
  4. Lower eyelid upward-facing wet waterline shelf & subtle under-lash grounding
  5. Outer eye corner (lateral canthus) recess grounding
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from BuildBisquePortraitSkinTextures import (
    GLB_PATH,
    OUT_DIR,
    dilate_uv_seams,
    gauss_3d,
    height_to_normal,
    load_glb,
    rasterize_uv_attributes,
    read_accessor,
    smoothstep,
)

EYE_CENTER_X = 0.1243
EYE_CENTER_Y = 0.1762
EYE_CENTER_Z = 0.3180
EYE_RADIUS = 0.0462


def blur_2d(arr: np.ndarray, radius: float) -> np.ndarray:
    """Separable float32 Gaussian blur in NumPy (exact precision, no PIL mode limits)."""
    if radius <= 0.0:
        return arr
    sigma = float(radius)
    half = max(1, int(np.ceil(3.0 * sigma)))
    xs = np.arange(-half, half + 1, dtype=np.float32)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= np.sum(k)
    # Horizontal pass with edge-clamp padding
    padded = np.pad(arr.astype(np.float32), ((0, 0), (half, half)), mode="edge")
    tmp = np.zeros_like(arr, dtype=np.float32)
    for i, w in enumerate(k):
        tmp += w * padded[:, i : i + arr.shape[1]]
    # Vertical pass with edge-clamp padding
    padded_v = np.pad(tmp, ((half, half), (0, 0)), mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    for i, w in enumerate(k):
        out += w * padded_v[i : i + arr.shape[0], :]
    return out


def whiteout_blend_normal(base_rgb: np.ndarray, add_rgb: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Blend tangent-space normal maps (OpenGL [0,1] RGB) using Whiteout blending."""
    b = base_rgb * 2.0 - 1.0
    a = add_rgb * 2.0 - 1.0
    w = weight[..., None]
    nx = b[..., 0] + a[..., 0] * w[..., 0]
    ny = b[..., 1] + a[..., 1] * w[..., 0]
    nz = b[..., 2] * (1.0 - w[..., 0] + a[..., 2] * w[..., 0])
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    out = np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=-1) * 0.5 + 0.5
    return np.clip(out, 0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply surgical periocular skin texture upgrade.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=OUT_DIR,
        help="Directory containing baseline 771625bc BisquePortrait_Skin_{Albedo,ORM,Normal}.png",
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
        print(f"[Periocular] Loading cached {size}x{size} UV attributes from {args.uv_cache}...")
        cached = np.load(args.uv_cache)
        uv_attrs = cached["uv_attrs"]
        uv_mask = cached["uv_mask"]
    else:
        print(f"[Periocular] Loading {GLB_PATH.name} and rasterizing {size}x{size} 3D position/normal UV attributes...")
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

    # Exact signed 3D distance to symmetric eyeball spheres
    d_eye = np.sqrt((ax - EYE_CENTER_X) ** 2 + (py - EYE_CENTER_Y) ** 2 + (pz - EYE_CENTER_Z) ** 2) - EYE_RADIUS
    front_eye_z = smoothstep(0.312, 0.336, pz)

    # Measured sculpted curves along X for BisquePortrait.glb:
    #   Upper lash margin: y_lash_up(ax) = 0.1890 - 7.8 * (ax - 0.129)^2
    #   Supratarsal crease: y_crease(ax) = 0.1990 - 4.8 * (ax - 0.129)^2
    dx_arch = ax - 0.129
    y_lash_up = 0.1890 - 7.8 * (dx_arch ** 2)
    y_crease = 0.1990 - 4.8 * (dx_arch ** 2)

    # -------------------------------------------------------------------------
    # 1. Upper Eyelid Lash-Root Grounding & Inner Rim
    # -------------------------------------------------------------------------
    x_lash_span = smoothstep(0.074, 0.092, ax) * (1.0 - smoothstep(0.160, 0.178, ax))
    # Distance to eyeball aperture margin + vertical proximity to upper lash line
    lash_dist_gate = (1.0 - smoothstep(0.003, 0.013, d_eye)) * smoothstep(-0.008, -0.001, d_eye)
    lash_y_gate = smoothstep(0.172, 0.180, py) * (1.0 - smoothstep(0.0025, 0.0085, py - y_lash_up))
    # Bottom-facing rim of upper eyelid (directly overhanging eyeball)
    upper_rim_under = smoothstep(0.15, -0.65, ny) * smoothstep(-0.45, 0.25, nz)
    upper_lash_front = smoothstep(-0.05, 0.65, nz) * gauss_3d(py - y_lash_up, 0.0012, 0.0032) * (1.0 - smoothstep(0.006, 0.015, d_eye))
    upper_lash = np.clip(
        front_eye_z * x_lash_span * (0.95 * lash_dist_gate * lash_y_gate * (0.45 + 0.55 * upper_rim_under) + 0.68 * upper_lash_front),
        0.0,
        1.0,
    )
    upper_lash = blur_2d(upper_lash, 1.5)
    upper_wet_underside = np.clip(front_eye_z * x_lash_span * lash_dist_gate * smoothstep(-0.45, -0.82, ny), 0.0, 1.0)

    # -------------------------------------------------------------------------
    # 2. Sculpted Upper Supratarsal Eyelid Crease & Orbital Sulcus
    # -------------------------------------------------------------------------
    x_crease_span = smoothstep(0.086, 0.104, ax) * (1.0 - smoothstep(0.154, 0.174, ax))
    front_lid = smoothstep(0.328, 0.348, pz) * smoothstep(0.30, 0.70, nz)
    crease_band_tight = gauss_3d(py - y_crease, 0.0, 0.0026) * x_crease_span * front_lid
    crease_band_ao = gauss_3d(py - y_crease, 0.0005, 0.0044) * x_crease_span * front_lid
    crease_band_ao = blur_2d(crease_band_ao, 2.0)

    # Smooth heightfield for the eyelid crease indentation (zero everywhere else!)
    crease_height = -blur_2d(crease_band_tight, 1.8)
    crease_normal = height_to_normal(crease_height, strength=1.45, periodic=False)
    crease_normal_weight = np.clip(blur_2d((crease_band_tight > 0.01).astype(np.float32), 4.0), 0.0, 1.0)

    # Subtle orbital sulcus depth above crease (toward inner-mid brow arch)
    orbital_sulcus = (
        gauss_3d(ax, 0.116, 0.028)
        * gauss_3d(py - (y_crease + 0.011), 0.0, 0.009)
        * smoothstep(0.330, 0.355, pz)
        * smoothstep(0.35, 0.75, nz)
    )
    orbital_sulcus = blur_2d(orbital_sulcus, 3.0)

    # -------------------------------------------------------------------------
    # 3. Inner Eye Corner (Medial Canthus / Caruncle) & Tear Duct
    # -------------------------------------------------------------------------
    caruncle_core = (
        gauss_3d(ax, 0.081, 0.0095)
        * gauss_3d(py, 0.168, 0.0085)
        * (1.0 - smoothstep(0.006, 0.017, d_eye))
        * smoothstep(0.322, 0.344, pz)
        * smoothstep(-0.05, 0.35, nz)
    )
    caruncle = np.clip(blur_2d(caruncle_core, 1.5), 0.0, 1.0)

    # -------------------------------------------------------------------------
    # 4. Lower Eyelid Wet Waterline Shelf, Under-Lash & Subtle Tear Trough
    # -------------------------------------------------------------------------
    x_lower_span = smoothstep(0.076, 0.094, ax) * (1.0 - smoothstep(0.156, 0.172, ax))
    lower_waterline = (
        front_eye_z
        * x_lower_span
        * (1.0 - smoothstep(0.002, 0.009, d_eye))
        * smoothstep(-0.007, -0.002, d_eye)
        * smoothstep(0.142, 0.150, py)
        * (1.0 - smoothstep(0.162, 0.174, py))
        * smoothstep(0.32, 0.78, ny)
        * smoothstep(-0.15, 0.50, nz)
    )
    lower_waterline = np.clip(blur_2d(lower_waterline, 1.2), 0.0, 1.0)

    lower_underlash = (
        smoothstep(0.335, 0.355, pz)
        * x_lower_span
        * (1.0 - smoothstep(0.007, 0.014, d_eye))
        * smoothstep(0.001, 0.005, d_eye)
        * smoothstep(0.132, 0.146, py)
        * (1.0 - smoothstep(0.152, 0.164, py))
        * smoothstep(0.50, 0.85, nz)
    )
    lower_underlash = np.clip(blur_2d(lower_underlash, 1.8), 0.0, 1.0)

    tear_trough = (
        gauss_3d(ax, 0.104, 0.026)
        * gauss_3d(py, 0.134, 0.011)
        * smoothstep(0.340, 0.358, pz)
        * smoothstep(0.65, 0.90, nz)
        * (1.0 - lower_waterline)
    )
    tear_trough = np.clip(blur_2d(tear_trough, 3.0), 0.0, 1.0)

    # -------------------------------------------------------------------------
    # 5. Outer Eye Corner (Lateral Canthus) Grounding
    # -------------------------------------------------------------------------
    lateral_canthus = (
        gauss_3d(ax, 0.168, 0.010)
        * gauss_3d(py, 0.172, 0.009)
        * (1.0 - smoothstep(0.004, 0.016, d_eye))
        * smoothstep(0.312, 0.334, pz)
        * smoothstep(-0.05, 0.35, nz)
    )
    lateral_canthus = np.clip(blur_2d(lateral_canthus, 1.5), 0.0, 1.0)

    # Combined locality mask (outside this mask, source 771625bc maps stay untouched!)
    edit_region = np.maximum.reduce(
        [
            upper_lash,
            upper_wet_underside,
            crease_band_ao,
            crease_normal_weight,
            orbital_sulcus,
            caruncle,
            lower_waterline,
            lower_underlash,
            tear_trough,
            lateral_canthus,
        ]
    )

    # -------------------------------------------------------------------------
    # Apply Surgical Edits to ORM (R=Cavity AO, G=Roughness, B=SSS Wrap)
    # -------------------------------------------------------------------------
    ao = orm[..., 0].copy()
    rough = orm[..., 1].copy()
    sss = orm[..., 2].copy()

    ao *= 1.0 - 0.42 * upper_lash
    ao *= 1.0 - 0.32 * crease_band_ao
    ao *= 1.0 - 0.11 * orbital_sulcus
    ao *= 1.0 - 0.28 * caruncle
    ao *= 1.0 - 0.16 * lower_underlash
    ao *= 1.0 - 0.07 * tear_trough
    ao *= 1.0 - 0.24 * lateral_canthus
    ao = np.clip(ao, 0.20, 1.0)

    # Roughness: wet mucosal gloss on caruncle & lower waterline; matte lash root
    rough = rough * (1.0 - 0.85 * caruncle) + 0.22 * (0.85 * caruncle)
    rough = rough * (1.0 - 0.82 * lower_waterline) + 0.24 * (0.82 * lower_waterline)
    rough = rough * (1.0 - 0.65 * upper_wet_underside) + 0.26 * (0.65 * upper_wet_underside)
    rough = rough * (1.0 - 0.45 * lateral_canthus) + 0.34 * (0.45 * lateral_canthus)
    rough += 0.04 * upper_lash * (1.0 - upper_wet_underside)
    rough += 0.03 * crease_band_ao
    rough = np.clip(rough, 0.20, 0.78)

    # Thin translucent eyelid & caruncle SSS boost
    sss = np.clip(sss + 0.12 * caruncle + 0.08 * lower_waterline + 0.05 * crease_band_ao, 0.25, 1.0)

    orm_out = np.stack([ao, rough, sss], axis=-1)
    # Dilate UV seams only on uncovered pixels near edited regions
    orm_dilated = dilate_uv_seams(orm_out, uv_mask, iterations=12)
    seam_edit = (~uv_mask) & (blur_2d((edit_region > 0.02).astype(np.float32), 6.0) > 0.02)
    orm_final = np.where(uv_mask[..., None], orm_out, np.where(seam_edit[..., None], orm_dilated, orm))

    # -------------------------------------------------------------------------
    # Apply Surgical Edits to Linear Albedo
    # -------------------------------------------------------------------------
    albedo_lin = np.power(np.clip(albedo_srgb, 0.0, 1.0), 2.2)

    # Upper lash-root warm-umber grounding
    albedo_lin[..., 0] *= 1.0 - 0.22 * upper_lash
    albedo_lin[..., 1] *= 1.0 - 0.27 * upper_lash
    albedo_lin[..., 2] *= 1.0 - 0.30 * upper_lash

    # Upper crease & orbital sulcus delicate taupe warmth
    albedo_lin[..., 0] *= 1.0 - 0.12 * crease_band_ao - 0.05 * orbital_sulcus
    albedo_lin[..., 1] *= 1.0 - 0.16 * crease_band_ao - 0.06 * orbital_sulcus
    albedo_lin[..., 2] *= 1.0 - 0.17 * crease_band_ao - 0.06 * orbital_sulcus

    # Caruncle rosy-pink vascular mucosa
    albedo_lin[..., 0] *= 1.0 + 0.12 * caruncle
    albedo_lin[..., 1] *= 1.0 - 0.24 * caruncle
    albedo_lin[..., 2] *= 1.0 - 0.25 * caruncle

    # Lower waterline soft pink mucosa
    albedo_lin[..., 0] *= 1.0 + 0.06 * lower_waterline
    albedo_lin[..., 1] *= 1.0 - 0.11 * lower_waterline
    albedo_lin[..., 2] *= 1.0 - 0.12 * lower_waterline

    # Lower under-lash & lateral canthus soft grounding + delicate tear trough tone
    albedo_lin[..., 0] *= (1.0 - 0.08 * lower_underlash) * (1.0 - 0.10 * lateral_canthus) * (1.0 - 0.025 * tear_trough)
    albedo_lin[..., 1] *= (1.0 - 0.10 * lower_underlash) * (1.0 - 0.12 * lateral_canthus) * (1.0 - 0.035 * tear_trough)
    albedo_lin[..., 2] *= (1.0 - 0.10 * lower_underlash) * (1.0 - 0.12 * lateral_canthus) * (1.0 - 0.018 * tear_trough)

    albedo_out_srgb = np.power(np.clip(albedo_lin, 0.0, 1.0), 1.0 / 2.2)
    albedo_dilated = dilate_uv_seams(albedo_out_srgb, uv_mask, iterations=12)
    albedo_final = np.where(uv_mask[..., None], albedo_out_srgb, np.where(seam_edit[..., None], albedo_dilated, albedo_srgb))

    # -------------------------------------------------------------------------
    # Apply Surgical Crease Normal Blend to Existing 771625bc Skin Normal
    # -------------------------------------------------------------------------
    normal_blended = whiteout_blend_normal(normal_rgb, crease_normal, crease_normal_weight)
    normal_final = np.where(uv_mask[..., None], normal_blended, normal_rgb)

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
    print(f"[Periocular] Saved upgraded skin maps to {args.out_dir}")
    print(f"  Edited UV coverage:  {edited_px} / {total_uv} ({100.0 * edited_px / max(total_uv, 1):.2f}%)")
    for name, m in [
        ("upper_lash", upper_lash),
        ("crease_band_ao", crease_band_ao),
        ("orbital_sulcus", orbital_sulcus),
        ("caruncle", caruncle),
        ("lower_waterline", lower_waterline),
        ("lower_underlash", lower_underlash),
        ("tear_trough", tear_trough),
        ("lateral_canthus", lateral_canthus),
    ]:
        cnt = int(np.sum((m > 0.05) & uv_mask))
        print(f"  Mask {name:16s}: pixels(>0.05)={cnt:6d}, max={float(m[uv_mask].max()):.3f}")
    albedo_diff_outside = float(np.max(np.abs(albedo_final[uv_mask & (edit_region < 1e-4)] - albedo_srgb[uv_mask & (edit_region < 1e-4)])))
    print(f"  Max albedo drift outside periocular masks: {albedo_diff_outside:.6f}")


if __name__ == "__main__":
    main()
