#!/usr/bin/env python3
"""
BakeMetricCharacterGrooms.py — Bake metric-scale 3D Groom Eyelashes, Eyebrows,
and Hair aligned and scalp-bound to a Canonical Metric Character (.mcchar.json + .glb),
and attach them to the full-body .metallic_scene.json.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "Tools"))

from CookGroomV2 import MGRM_MAGIC, MGRM_V2, bind_roots_to_scalp, read_glb_mesh  # noqa: E402
from GenerateSkyrimEyebrowGroom import write_eyebrow_materials_and_json  # noqa: E402
from GenerateSkyrimEyelashGroom import write_eyelash_materials_and_json  # noqa: E402

FLAG_HAS_SCALP_BINDINGS = 0x2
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


def retarget_rigid_mgrm_v2_to_metric(
    src_mgrm: Path,
    dst_mgrm: Path,
    target_glb: Path,
    portrait_eye_sky: np.ndarray,
    portrait_scale: float,
    metric_scale: float,
    ground_z_sky: float,
    label: str,
) -> None:
    """
    Transform a guideCount=0 rigid scalp-bound MGRM v2 (eyelashes or eyebrows)
    from portrait-normalized coordinates into canonical metric space via exact
    similarity transform and recompute scalpBindings against target_glb mesh 0.
    """
    raw = src_mgrm.read_bytes()
    hdr = struct.unpack_from("<12I", raw, 0)
    magic, ver, n_strands, n_pts, guide_cnt, guide_pt_cnt, _flags = hdr[:7]
    if magic != MGRM_MAGIC or ver != MGRM_V2 or guide_cnt != 0:
        raise ValueError(f"Expected rigid MGRM v2 (guideCount=0) in {src_mgrm}, got ver={ver}, guides={guide_cnt}")

    pos = 48
    rec_bytes = n_strands * STRAND_REC_DTYPE.itemsize
    records = np.frombuffer(raw[pos : pos + rec_bytes], dtype=STRAND_REC_DTYPE).copy()
    pos += rec_bytes
    pt_bytes = n_pts * 16
    pts = np.frombuffer(raw[pos : pos + pt_bytes], dtype=np.float32).reshape(n_pts, 4).copy()

    # Exact similarity map: portrait -> metric
    ratio = float(metric_scale) / float(portrait_scale)
    portrait_eye_ref = np.array([0.0, 0.1762, 0.3180], dtype=np.float64)
    metric_eye_ref = np.array(
        [
            -float(portrait_eye_sky[0]) * metric_scale,
            (float(portrait_eye_sky[2]) - float(ground_z_sky)) * metric_scale,
            float(portrait_eye_sky[1]) * metric_scale,
        ],
        dtype=np.float64,
    )
    pts64 = pts.astype(np.float64)
    pts64[:, :3] = (pts64[:, :3] - portrait_eye_ref[None, :]) * ratio + metric_eye_ref[None, :]
    pts64[:, 3] *= ratio
    pts_metric = pts64.astype(np.float32)

    roots = pts_metric[records["pointOffset"], :3].astype(np.float64)
    verts, indices = read_glb_mesh(target_glb, 0)
    render_scalp, render_dists = bind_roots_to_scalp(roots, verts, indices)

    out_hdr = struct.pack(
        "<12I",
        MGRM_MAGIC,
        MGRM_V2,
        n_strands,
        n_pts,
        0,
        0,
        FLAG_HAS_SCALP_BINDINGS,
        0,
        0,
        0,
        0,
        0,
    )
    dst_mgrm.parent.mkdir(parents=True, exist_ok=True)
    dst_mgrm.write_bytes(out_hdr + records.tobytes() + pts_metric.tobytes() + render_scalp.tobytes())
    print(
        f"[{label}] Retargeted -> {dst_mgrm.name} ({dst_mgrm.stat().st_size / 1e3:.1f} KB): "
        f"strands={n_strands}, segs={n_pts - n_strands}, "
        f"scalpDist med={float(np.median(render_dists))*1e3:.4f}mm max={float(render_dists.max())*1e3:.4f}mm"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake metric-scale Hair + Eyelashes + Eyebrows for a Canonical Metric Character.")
    parser.add_argument("--mcchar", type=Path, required=True, help="Path to <Name>.mcchar.json")
    parser.add_argument("--base-scene", type=Path, required=True, help="Path to base <Name>.metallic_scene.json")
    parser.add_argument(
        "--hair-nif",
        type=Path,
        default=Path(r"E:\Crimson Sin\MO2\mods\[发型] - Koralina's Aesthetics - Hair Collection smp头发\meshes\CK_Hair\WolfCut\CK_WolfCut.nif"),
        help="Skyrim SE hair .nif",
    )
    parser.add_argument("--hair-name", type=str, default="KoralinaWolfCut", help="Hair groom name")
    parser.add_argument("--color-preset", type=str, default="obsidian", help="Hair Chiang color preset")
    parser.add_argument(
        "--portrait-lash-mgrm",
        type=Path,
        default=REPO_ROOT / "Asset/LookDev/GroomShowcase/Candidates/SkyrimAnnie/Grooms/AnniePortraitEyelashes/AnniePortraitEyelashes.mgrm",
        help="Source perfected portrait eyelash .mgrm v2",
    )
    parser.add_argument(
        "--portrait-brow-mgrm",
        type=Path,
        default=REPO_ROOT / "Asset/LookDev/GroomShowcase/Candidates/SkyrimAnnie/Grooms/AnniePortraitEyebrows/AnniePortraitEyebrows.mgrm",
        help="Source perfected portrait eyebrow .mgrm v2",
    )
    parser.add_argument("--portrait-eye-center", type=float, nargs=3, default=[0.0, 6.778, 123.277])
    parser.add_argument("--portrait-scale", type=float, default=0.05155)
    parser.add_argument("--scene-out", type=Path, default=None, help="Output scene with Hair + Lashes + Brows attached")
    args = parser.parse_args()

    mc_path = args.mcchar if args.mcchar.is_absolute() else (REPO_ROOT / args.mcchar)
    base_scene = args.base_scene if args.base_scene.is_absolute() else (REPO_ROOT / args.base_scene)
    mc = json.loads(mc_path.read_text(encoding="utf-8"))
    char_dir = mc_path.parent
    char_name = mc["name"]
    target_glb = char_dir / mc["glbFile"]
    s_m = float(mc["coordinateSystem"]["skyrimToMeters"])
    g_z = float(mc["coordinateSystem"]["groundZSky"])
    eye_sky = np.asarray(args.portrait_eye_center, dtype=np.float64)

    grooms_root = char_dir / "Grooms"
    grooms_list = []

    # 1. Bake Metric 3D Hair with full-body 3BA Head+Shoulder+Back collision!
    hair_dir = grooms_root / args.hair_name
    sc_out = args.scene_out if args.scene_out is not None else (base_scene.parent / f"{char_name}_{args.hair_name}.metallic_scene.json")
    if not sc_out.is_absolute():
        sc_out = REPO_ROOT / sc_out
    cmd = [
        sys.executable,
        str(REPO_ROOT / "Tools" / "ConvertSkyrimHairToGroom.py"),
        "--hair-nif",
        str(args.hair_nif),
        "--head-glb",
        str(target_glb),
        "--head-scene",
        str(base_scene),
        "--scene-out",
        str(sc_out),
        "--output-dir",
        str(hair_dir),
        "--name",
        args.hair_name,
        "--color-preset",
        args.color_preset,
        "--root-radius-min",
        "0.00100",
        "--root-radius-max",
        "0.00142",
        "--mcchar",
        str(mc_path),
    ]
    print("[BakeGrooms] Running metric hair bake...")
    subprocess.run(cmd, check=True)
    hair_json = hair_dir / f"{args.hair_name}.strands.json"
    grooms_list.append({"id": 1, "name": args.hair_name, "path": hair_json})

    # 2. Metric 3D Eyelashes (exact similarity retarget + fresh scalpBindings to metric Head)
    if args.portrait_lash_mgrm.exists():
        lash_name = f"{char_name}Eyelashes"
        lash_dir = grooms_root / lash_name
        retarget_rigid_mgrm_v2_to_metric(
            args.portrait_lash_mgrm,
            lash_dir / f"{lash_name}.mgrm",
            target_glb,
            eye_sky,
            args.portrait_scale,
            s_m,
            g_z,
            label="MetricLashes",
        )
        lash_json = write_eyelash_materials_and_json(lash_dir, lash_name)
        grooms_list.append({"id": 2, "name": lash_name, "path": lash_json})

    # 3. Metric 3D Eyebrows (exact similarity retarget + fresh scalpBindings to metric Head)
    if args.portrait_brow_mgrm.exists():
        brow_name = f"{char_name}Eyebrows"
        brow_dir = grooms_root / brow_name
        retarget_rigid_mgrm_v2_to_metric(
            args.portrait_brow_mgrm,
            brow_dir / f"{brow_name}.mgrm",
            target_glb,
            eye_sky,
            args.portrait_scale,
            s_m,
            g_z,
            label="MetricBrows",
        )
        brow_json = write_eyebrow_materials_and_json(brow_dir, brow_name)
        grooms_list.append({"id": 3, "name": brow_name, "path": brow_json})

    # 4. Write combined metric scene JSON (with Hair + Lashes + Brows)
    sc = json.loads(base_scene.read_text(encoding="utf-8"))
    sc["world"]["grooms"] = [
        {
            "id": g["id"],
            "name": g["name"],
            "assetPath": Path(os.path.relpath(g["path"], sc_out.parent)).as_posix(),
            "visible": True,
        }
        for g in grooms_list
    ]
    sc_out.write_text(json.dumps(sc, indent=4) + "\n", encoding="utf-8")
    print(f"[BakeGrooms] Wrote full-body character scene: {sc_out}")


if __name__ == "__main__":
    main()
