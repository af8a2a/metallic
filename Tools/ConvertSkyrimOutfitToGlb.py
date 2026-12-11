#!/usr/bin/env python3
"""
ConvertSkyrimOutfitToGlb.py — M1 Modular Skyrim 3BA Wardrobe & Anti-Clipping Assembler.

Consumes a canonical M0 character package (<Name>.mcchar.json + <Name>.glb + base scene)
and one or more Skyrim 3BA outfit pieces (via either BodySlide .osp/.osd OR ZARD_BS_Output
_0/_1.nif + .tri TRIP), then:
  1. Synchronizes every outfit piece to the character's exact BodyShapeSpec (weight + Preset XML + sliders).
  2. Strips embedded reference body meshes (3BA/CBBE/Hands/genitals) and invisible HDT-SMP collision proxies.
  3. Detects high-heel footwear (HH_Offset & posed replacement feet), welds replacement high-heel feet onto
     the Body ankle rings with pure skin shading, and computes exact metric vertical ground lift (Y = 0.0 m).
  4. Computes per-triangle Body Mask on canonical Body/Hands/Feet (with 2-ring interior safety erosion so
     necklines/cuffs/hems never show gaps) and exports a pure-skin masked character GLB.
  5. Runs multi-layer SDF anti-clipping (Layer 1 -> Layer 2 -> Layer 3) with rigid-accessory preservation.
  6. Converts materials via dual-track CS PBR (_rmaos.dds + PBRNifPatcher JSON) or classic Legacy Skyrim
     (_d/_n/_m/_g loose or .bsa) into modular per-slot glTF 2.0 .glb files.
  7. Emits a Metallic SceneDocument v4 multi-source composition (.metallic_scene.json) with independent
     per-slot toggleable sources, HH_Offset mountMatrix lift, and attachedRenderNode=0 metric Grooms.

Usage:
  python Tools/ConvertSkyrimOutfitToGlb.py --config <outfit_recipe.json>
  (or pass --mcchar, --outfit-name, --mod-dir, --pbr-dir, --osp-piece / --trip-piece directly on CLI)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "Tools"))

from BuildBisquePortraitSkinTextures import load_glb, read_accessor  # noqa: E402
from ConvertSkyrimFullBodyToGlb import (  # noqa: E402
    build_valid_eye_materialdef,
    build_valid_skin_materialdef,
    find_position_welded_boundary_loops,
    weld_boundary_loop_to_target,
)
from ConvertSkyrimPresetToHeadGlb import (  # noqa: E402
    compute_mikkt_tangents,
    compute_smooth_normals,
)
from SkyrimBodyCore import (  # noqa: E402
    BodySlidePreset,
    CanonicalMetricSpace,
    SparseMorph,
    parse_bodyslide_preset,
)
from SkyrimOutfitCore import (  # noqa: E402
    CURATED_MORPH_SLIDERS,
    LoadedOutfitShape,
    PbrGlbPart,
    SkyrimOutfitMaterialResolver,
    compute_body_visibility_mask,
    extract_nif_node_hierarchy,
    fit_garment_layer_to_surface,
    load_outfit_piece_osp,
    load_outfit_piece_trip,
    remap_shape_skin_with_custom_bones,
    write_pbr_glb,
)


def make_translation_col_major(tx: float, ty: float, tz: float) -> list[float]:
    """Column-major 4x4 translation matrix matching MathLib ml::float4x4::SetupByTranslation."""
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        float(tx), float(ty), float(tz), 1.0,
    ]


def ensure_pure_body_skin_material(char_dir: Path, char_name: str) -> str:
    """
    Create <char_name>BodySkinPure.material referencing the pure untouched skin
    backup textures (*_Body_Albedo_Skin.png / _Normal_Skin.png / _ORM_Skin.png)
    so clothed characters show authentic skin at exposed regions without the
    painted studio athletic mannequin overlay!
    """
    mat_dir = char_dir / "Materials"
    mat_dir.mkdir(parents=True, exist_ok=True)
    # Ensure character's Skin & Eye .materialdef use the engine-validated OpenPBR.Value schema
    (mat_dir / f"{char_name}Skin.materialdef").write_text(
        json.dumps(build_valid_skin_materialdef(), indent=4) + "\n", encoding="utf-8"
    )
    (mat_dir / f"{char_name}Eye.materialdef").write_text(
        json.dumps(build_valid_eye_materialdef(), indent=4) + "\n", encoding="utf-8"
    )
    pure_mat_path = mat_dir / f"{char_name}BodySkinPure.material"
    tex_dir = char_dir / "Textures"
    use_pure_alb = (tex_dir / f"{char_name}_Body_Albedo_Skin.png").exists()
    use_pure_nrm = (tex_dir / f"{char_name}_Body_Normal_Skin.png").exists()
    use_pure_orm = (tex_dir / f"{char_name}_Body_ORM_Skin.png").exists()

    inst = {
        "type": "Metallic.MaterialInstance",
        "version": 1,
        "definitionVersion": 1,
        "definition": f"asset://Materials/{char_name}Skin.materialdef",
        "parent": None,
        "featurePolicies": {},
        "features": {"doubleSided": False, "alphaMode": "opaque"},
        "parameters": {"occlusionStrength": 0.88, "normalScale": 1.0, "ior": 1.4},
        "resources": {
            "baseColorTexture": f"asset://Textures/{char_name}_Body_Albedo{'_Skin' if use_pure_alb else ''}.png",
            "metallicRoughnessTexture": f"asset://Textures/{char_name}_Body_ORM{'_Skin' if use_pure_orm else ''}.png",
            "normalTexture": f"asset://Textures/{char_name}_Body_Normal{'_Skin' if use_pure_nrm else ''}.png",
            "occlusionTexture": f"asset://Textures/{char_name}_Body_ORM{'_Skin' if use_pure_orm else ''}.png",
            "customTexture0": f"asset://Textures/{char_name}_PoreDetail_Normal.png",
        },
        "valueParameters": {},
    }
    pure_mat_path.write_text(json.dumps(inst, indent=4) + "\n", encoding="utf-8")
    return f"asset://Materials/{pure_mat_path.name}"


def load_character_glb_meshes(glb_path: Path) -> list[dict[str, Any]]:
    """Load all mesh primitives from the canonical character GLB preserving material & PNG data."""
    gltf, blob = load_glb(glb_path)
    out: list[dict[str, Any]] = []
    images = gltf.get("images", [])
    textures = gltf.get("textures", [])
    bviews = gltf.get("bufferViews", [])
    materials = gltf.get("materials", [])

    def extract_tex_png(tex_ref: dict[str, Any] | None) -> bytes | None:
        if not tex_ref or "index" not in tex_ref:
            return None
        ti = tex_ref["index"]
        if ti < 0 or ti >= len(textures):
            return None
        img = images[textures[ti]["source"]]
        if "bufferView" not in img:
            return None
        bv = bviews[img["bufferView"]]
        off = bv.get("byteOffset", 0)
        return bytes(blob[off : off + bv["byteLength"]])

    for mi, mesh in enumerate(gltf["meshes"]):
        prim = mesh["primitives"][0]
        attrs = prim["attributes"]
        v = read_accessor(gltf, blob, attrs["POSITION"]).astype(np.float32)
        n = read_accessor(gltf, blob, attrs["NORMAL"]).astype(np.float32)
        tan = read_accessor(gltf, blob, attrs["TANGENT"]).astype(np.float32)
        uv = read_accessor(gltf, blob, attrs["TEXCOORD_0"]).astype(np.float32)
        tris = read_accessor(gltf, blob, prim["indices"]).astype(np.uint32).reshape(-1, 3)
        mat_idx = prim.get("material", 0)
        mat = materials[mat_idx] if 0 <= mat_idx < len(materials) else {}
        pbr = mat.get("pbrMetallicRoughness", {})
        out.append(
            {
                "mesh_index": mi,
                "name": mesh.get("name", f"Mesh_{mi}"),
                "material_name": mat.get("name", f"Mat_{mat_idx}"),
                "verts": v,
                "normals": n,
                "tangents": tan,
                "uvs": uv,
                "tris": tris,
                "base_color_png": extract_tex_png(pbr.get("baseColorTexture")),
                "normal_png": extract_tex_png(mat.get("normalTexture")),
                "base_color_factor": tuple(pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])),
                "metallic_factor": float(pbr.get("metallicFactor", 0.0)),
                "roughness_factor": float(pbr.get("roughnessFactor", 0.5)),
                "alpha_mode": mat.get("alphaMode", "OPAQUE"),
                "alpha_cutoff": float(mat.get("alphaCutoff", 0.5)),
                "double_sided": bool(mat.get("doubleSided", False)),
            }
        )
    return out


def parse_piece_spec(spec_str: str, default_kind: str) -> dict[str, Any]:
    """
    Parse CLI piece spec:
      OSP mode : "slot:layer:SliderSetName"
      TRIP mode: "slot:layer:path_to_0_nif"
    """
    parts = spec_str.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid piece spec '{spec_str}'; expected 'slot:layer:target'")
    slot_id, layer_str, target = parts[0].strip(), parts[1].strip(), parts[2].strip()
    return {"kind": default_kind, "slot": slot_id, "layer": int(layer_str), "target": target}


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert and fit a modular Skyrim 3BA outfit onto a canonical M0 metric character.")
    parser.add_argument("--mcchar", type=Path, default=REPO_ROOT / "Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody/AnnieFullBody.mcchar.json")
    parser.add_argument("--base-scene", type=Path, default=REPO_ROOT / "Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody_KoralinaWolfCut.metallic_scene.json")
    parser.add_argument("--mods-root", type=Path, default=Path(r"E:\Crimson Sin\MO2\mods"))
    parser.add_argument("--outfit-name", type=str, required=True, help="Outfit identifier (e.g. FawniaPBR, SherwoodHuntress)")
    parser.add_argument("--mod-dir", type=Path, action="append", default=[], help="Outfit mod dir(s) in priority order (put PBR / 4K Xtudo patches FIRST!)")
    parser.add_argument("--osp", type=Path, default=None, help="BodySlide .osp SliderSet file (for --osp-piece)")
    parser.add_argument("--osp-piece", action="append", default=[], help="OSP piece spec 'slot:layer:SliderSetName' (repeatable)")
    parser.add_argument("--trip-piece", action="append", default=[], help="ZARD TRIP piece spec 'slot:layer:PathTo_0.nif' (repeatable)")
    parser.add_argument("--shapedata-dir", type=Path, action="append", default=[], help="Extra BodySlide ShapeData root(s)")
    parser.add_argument("--tex-size", type=int, default=2048, help="Max outfit texture dimension (default 2048)")
    parser.add_argument("--no-sdf-fit", action="store_true", help="Disable SDF anti-clipping (for A/B debugging)")
    parser.add_argument("--no-body-mask", action="store_true", help="Disable automatic Body Mask triangle culling")
    parser.add_argument("--erode-rings", type=int, default=2, help="Body Mask interior safety erosion rings (default 2)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to LocalCharacters/Outfits/<Char>_<Outfit>)")
    parser.add_argument("--scene-out", type=Path, default=None, help="Output v4 multi-source .metallic_scene.json path")
    args = parser.parse_args()

    mc_path = args.mcchar if args.mcchar.is_absolute() else (REPO_ROOT / args.mcchar)
    base_scene_path = args.base_scene if args.base_scene.is_absolute() else (REPO_ROOT / args.base_scene)
    mc = json.loads(mc_path.read_text(encoding="utf-8"))
    char_dir = mc_path.parent
    char_name = mc["name"]
    char_glb_path = char_dir / mc["glbFile"]

    out_dir = (
        args.output_dir
        if args.output_dir is not None
        else (REPO_ROOT / "Asset/LookDev/GroomShowcase/LocalCharacters/Outfits" / f"{char_name}_{args.outfit_name}")
    )
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    slots_dir = out_dir / "Slots"
    slots_dir.mkdir(parents=True, exist_ok=True)

    scene_out = (
        args.scene_out
        if args.scene_out is not None
        else (REPO_ROOT / "Asset/LookDev/GroomShowcase/LocalCharacters" / f"{char_name}_{args.outfit_name}.metallic_scene.json")
    )
    if not scene_out.is_absolute():
        scene_out = REPO_ROOT / scene_out

    # 1. Reconstruct exact CanonicalMetricSpace & BodyShapeSpec from .mcchar.json
    cs = mc["coordinateSystem"]
    metric_space = CanonicalMetricSpace(
        skyrim_to_meters=float(cs["skyrimToMeters"]),
        ground_z_sky=float(cs["groundZSky"]),
        root_xy_sky=(float(cs["rootXYSky"][0]), float(cs["rootXYSky"][1])),
    )
    src_spec = mc["sourceSpec"]
    actor_weight = float(src_spec.get("actorWeight", 54.0))
    slider_overrides = {k: float(v) for k, v in src_spec.get("sliderOverrides", {}).items()}
    preset_xml = Path(src_spec["bodyslidePresetXml"]) if src_spec.get("bodyslidePresetXml") else None
    bs_preset: BodySlidePreset | None = None
    if preset_xml is not None and preset_xml.exists():
        loaded_pr = parse_bodyslide_preset(preset_xml)
        bs_preset = loaded_pr[0] if loaded_pr else None
    apply_preset_on_zeroed = bool(src_spec.get("presetAppliedOnZeroed", True))

    print(f"[Outfit] Target Character : {char_name} (weight={actor_weight:.2f}, preset={bs_preset.name if bs_preset else None})")
    print(f"[Outfit] Outfit Name      : {args.outfit_name}")

    # 2. Load canonical character GLB meshes (Head, Body, Hands, Feet, Eyes, Mouth)
    char_meshes = load_character_glb_meshes(char_glb_path)
    by_suffix = {}
    for cm in char_meshes:
        nm_low = cm["name"].lower()
        if nm_low.endswith("_head"):
            by_suffix["head"] = cm
        elif nm_low.endswith("_body"):
            by_suffix["body"] = cm
        elif nm_low.endswith("_hands"):
            by_suffix["hands"] = cm
        elif nm_low.endswith("_feet"):
            by_suffix["feet"] = cm

    body_cm = by_suffix["body"]
    hands_cm = by_suffix["hands"]
    feet_cm = by_suffix["feet"]

    # 3. Collect piece specifications and load all pieces (syncing exact BodyShapeSpec!)
    piece_specs: list[dict[str, Any]] = []
    for sp in args.osp_piece:
        piece_specs.append(parse_piece_spec(sp, "osp"))
    for sp in args.trip_piece:
        piece_specs.append(parse_piece_spec(sp, "trip"))
    if not piece_specs:
        raise ValueError("Provide at least one --osp-piece or --trip-piece!")

    # Build ShapeData search roots
    shapedata_roots: list[Path] = list(args.shapedata_dir)
    for md in args.mod_dir:
        sd = md / "CalienteTools" / "BodySlide" / "ShapeData"
        if sd.exists() and sd not in shapedata_roots:
            shapedata_roots.append(sd)
    for extra in (
        args.mods_root / "[美化前置] - CBBE 3BA" / "CalienteTools" / "BodySlide" / "ShapeData",
        args.mods_root / "[美化前置] - CBBE身形 - Caliente's Beautiful Bodies Enhancer -CBBE-" / "CalienteTools" / "BodySlide" / "ShapeData",
    ):
        if extra.exists() and extra not in shapedata_roots:
            shapedata_roots.append(extra)

    loaded_shapes: list[LoadedOutfitShape] = []
    max_hh_offset_sky = 0.0
    dedup_totals = {"kept_garment": 0, "kept_hh_feet": 0, "dropped_body": 0, "dropped_proxy": 0}

    for ps in piece_specs:
        if ps["kind"] == "osp":
            if args.osp is None:
                raise ValueError("--osp must be provided when using --osp-piece")
            shapes_p, hh, st = load_outfit_piece_osp(
                args.osp,
                ps["target"],
                shapedata_roots,
                bs_preset,
                actor_weight,
                slider_overrides,
                metric_space,
                ps["slot"],
                ps["layer"],
            )
        else:
            p0 = Path(ps["target"])
            if not p0.is_absolute():
                p0 = args.mods_root / p0
            stem_base = p0.stem[:-2] if p0.stem.endswith("_0") else p0.stem
            p1 = p0.with_name(stem_base + "_1.nif")
            ptri = p0.with_name(stem_base + ".tri")
            shapes_p, hh, st = load_outfit_piece_trip(
                p0,
                p1,
                ptri if ptri.exists() else None,
                bs_preset,
                actor_weight,
                slider_overrides,
                metric_space,
                ps["slot"],
                ps["layer"],
                apply_preset_on_zeroed=apply_preset_on_zeroed,
            )

        max_hh_offset_sky = max(max_hh_offset_sky, hh)
        for k in dedup_totals:
            dedup_totals[k] += st[k]
        loaded_shapes.extend(shapes_p)
        print(
            f"  [Load:{ps['slot']:12s} L{ps['layer']}] '{ps['target']}' -> "
            f"garments={st['kept_garment']}, hh_feet={st['kept_hh_feet']}, "
            f"dedup_body={st['dropped_body']}, dropped_proxy={st['dropped_proxy']}, HH={hh:.3f}"
        )

    # 4. High-Heel Replacement Feet & Ground Lift Calculation!
    hh_feet_shapes = [ls for ls in loaded_shapes if ls.role == "highheel_feet"]
    garment_shapes = [ls for ls in loaded_shapes if ls.role == "garment"]

    # Detect if enclosed boots cover canonical bare feet (hide flat feet before SDF fitting!)
    hide_canonical_feet = len(hh_feet_shapes) > 0
    if not hide_canonical_feet:
        foot_min_y = float(feet_cm["verts"][:, 1].min())
        foot_max_y = float(feet_cm["verts"][:, 1].max())
        for gs in garment_shapes:
            if gs.hh_offset_sky > 0.5 or any(k in gs.slot_id.lower() for k in ("boot", "shoe", "feet")):
                # Enclosed boot/shoe if it spans vertically past ankle (~0.15m) down below 0.04m
                if float(gs.verts_m[:, 1].min()) < 0.04 and float(gs.verts_m[:, 1].max()) > (foot_max_y - 0.02):
                    hide_canonical_feet = True
                    break

    # Weld posed high-heel feet onto canonical Body ankle loops & recompute cross-seam smooth normals!
    body_v_work = body_cm["verts"].copy()
    body_n_work = body_cm["normals"].copy()
    hh_feet_part: PbrGlbPart | None = None
    active_feet_v = feet_cm["verts"]
    active_feet_n = feet_cm["normals"]

    if hh_feet_shapes:
        hhf = hh_feet_shapes[0]
        hhf_v = hhf.verts_m.copy()
        body_loops = find_position_welded_boundary_loops(body_v_work, body_cm["tris"])
        hhf_loops = find_position_welded_boundary_loops(hhf_v, hhf.tris)

        def pick_m(loops, v, pred):
            best = np.zeros(0, dtype=np.int32)
            for lp in loops:
                c = v[lp].mean(axis=0)
                if pred(c):
                    if len(lp) > len(best):
                        best = lp
            return best

        b_ank_l = pick_m(body_loops, body_v_work, lambda c: c[0] > 0.05 and c[1] < 0.25)
        b_ank_r = pick_m(body_loops, body_v_work, lambda c: c[0] < -0.05 and c[1] < 0.25)
        f_ank_l = pick_m(hhf_loops, hhf_v, lambda c: c[0] > 0.05 and c[1] > 0.10)
        f_ank_r = pick_m(hhf_loops, hhf_v, lambda c: c[0] < -0.05 and c[1] > 0.10)
        wl_s, _, wl_med, wl_max = weld_boundary_loop_to_target(hhf_v, f_ank_l, body_v_work, b_ank_l, max_dist=0.025)
        wr_s, _, wr_med, wr_max = weld_boundary_loop_to_target(hhf_v, f_ank_r, body_v_work, b_ank_r, max_dist=0.025)
        print(
            f"  [HighHeelFeet] Welded ankle L={len(wl_s)} (med={wl_med*1e3:.2f}mm max={wl_max*1e3:.2f}mm), "
            f"R={len(wr_s)} (med={wr_med*1e3:.2f}mm max={wr_max*1e3:.2f}mm)"
        )
        comb_v = np.vstack([body_v_work, hhf_v])
        comb_t = np.vstack([body_cm["tris"], hhf.tris + len(body_v_work)])
        comb_n = compute_smooth_normals(comb_v, comb_t)
        body_n_work = comb_n[: len(body_v_work)]
        hhf_n = comb_n[len(body_v_work) :]
        hhf_tan = compute_mikkt_tangents(hhf_v, hhf_n, hhf.shape.uvs, hhf.tris)
        hh_feet_part = PbrGlbPart(
            node_name=f"{char_name}_HighHeelFeet",
            material_name="BodySkin",
            verts=hhf_v,
            normals=hhf_n,
            tangents=hhf_tan,
            uvs=hhf.shape.uvs,
            tris=hhf.tris,
            base_color_png=body_cm["base_color_png"],
            normal_png=body_cm["normal_png"],
            double_sided=False,
            metallic_factor=0.0,
            roughness_factor=0.48,
        )
        active_feet_v = hhf_v
        active_feet_n = hhf_n

    # Compute exact vertical ground lift so lowest shoe/heel sole stands cleanly on Y = 0.0000 m!
    lowest_y_m = 0.0 if not hide_canonical_feet else float(active_feet_v[:, 1].min())
    for gs in garment_shapes:
        lowest_y_m = min(lowest_y_m, float(gs.verts_m[:, 1].min()))
    lift_y_m = max(0.0, -lowest_y_m)
    hh_lift_from_tag_m = max_hh_offset_sky * metric_space.skyrim_to_meters
    print(
        f"[Ground] HH_Offset={max_hh_offset_sky:.3f} sky ({hh_lift_from_tag_m*100:.2f} cm), "
        f"lowest_shoe_Y={lowest_y_m*100:.2f} cm -> exact mountMatrix lift_Y = +{lift_y_m*100:.2f} cm"
    )

    # 5. Material Resolution (Dual-Track CS PBR _rmaos + Legacy _d/_n/_m/_g)
    mat_resolver = SkyrimOutfitMaterialResolver(args.mods_root, list(args.mod_dir), tex_size=args.tex_size)
    resolved_mats: dict[int, Any] = {}
    for idx, gs in enumerate(garment_shapes):
        rm = mat_resolver.resolve(gs.shape.shader, fallback_name=f"{gs.slot_id}_{gs.shape.name}")
        resolved_mats[idx] = rm

    # 6. Multi-Layer SDF Anti-Clipping (Layer 1 -> Layer 2 -> Layer 3)
    # Build initial obstacle surface from active visible body/hands/(highheel or bare feet)
    obs_v_list = [body_v_work, hands_cm["verts"]]
    obs_n_list = [body_n_work, hands_cm["normals"]]
    if not hide_canonical_feet or hh_feet_part is not None:
        obs_v_list.append(active_feet_v)
        obs_n_list.append(active_feet_n)

    # Layer clearance targets in meters
    layer_clearances = {1: 0.0007, 2: 0.0015, 3: 0.0024, 4: 0.0032}

    order_indices = sorted(range(len(garment_shapes)), key=lambda i: (garment_shapes[i].layer, garment_shapes[i].slot_id))
    fit_reports: list[dict[str, Any]] = []

    current_layer = None
    pending_layer_v: list[np.ndarray] = []
    pending_layer_n: list[np.ndarray] = []

    for idx in order_indices:
        gs = garment_shapes[idx]
        rm = resolved_mats[idx]
        if current_layer is not None and gs.layer > current_layer and pending_layer_v:
            # Add completed inner layer into obstacle surface before fitting outer layer!
            obs_v_list.extend(pending_layer_v)
            obs_n_list.extend(pending_layer_n)
            pending_layer_v.clear()
            pending_layer_n.clear()
        current_layer = gs.layer

        is_footwear = gs.hh_offset_sky > 0.5 or any(k in gs.slot_id.lower() for k in ("boot", "shoe"))
        if not args.no_sdf_fit:
            obs_v = np.vstack(obs_v_list)
            obs_n = np.vstack(obs_n_list)
            # For enclosed high-heel boots where canonical flat feet were hidden, only collide against leg/body above ankle!
            if is_footwear and hide_canonical_feet and hh_feet_part is None:
                leg_m = obs_v[:, 1] > 0.14
                obs_v = obs_v[leg_m]
                obs_n = obs_n[leg_m]
            clearance = layer_clearances.get(gs.layer, 0.0020)
            fitted_v, fstats = fit_garment_layer_to_surface(
                gs.verts_m,
                gs.tris,
                obs_v,
                obs_n,
                min_clearance_m=clearance,
                max_capture_dist_m=0.018 if gs.layer == 1 else 0.022,
            )
            gs.verts_m = fitted_v
            gs.normals_m = compute_smooth_normals(gs.verts_m, gs.tris)
        else:
            fstats = {"prePenetrating": 0, "postPenetrating": 0, "maxPushMm": 0.0, "rigidComponents": 0}

        # Only add solid inner garments (not foliage/small accessories) as obstacle surfaces for outer layers
        if not rm.is_sheer_or_cutout and len(gs.verts_m) > 800 and not is_footwear:
            pending_layer_v.append(gs.verts_m)
            pending_layer_n.append(gs.normals_m)

        fit_reports.append(
            {
                "slot": gs.slot_id,
                "layer": gs.layer,
                "shape": gs.shape.name,
                "verts": int(len(gs.verts_m)),
                "tris": int(len(gs.tris)),
                "material": rm.name,
                "materialTrack": rm.track,
                "alphaMode": rm.alpha_mode,
                "doubleSided": rm.double_sided,
                "sdfFit": fstats,
            }
        )
        print(
            f"  [Fit :{gs.slot_id:12s} L{gs.layer}] '{gs.shape.name:20s}' mat={rm.track:6s}({rm.alpha_mode:6s}) | "
            f"pen {fstats['prePenetrating']:4d}->{fstats['postPenetrating']:3d} maxPush={fstats['maxPushMm']:.2f}mm rigid={fstats['rigidComponents']}"
        )

    # 7. Automatic Body Mask on Canonical Body / Hands / Feet (ONLY under opaque non-cutout garments!)
    opaque_g_v = [garment_shapes[i].verts_m for i in range(len(garment_shapes)) if not resolved_mats[i].is_sheer_or_cutout]
    opaque_g_n = [garment_shapes[i].normals_m for i in range(len(garment_shapes)) if not resolved_mats[i].is_sheer_or_cutout]
    all_og_v = np.vstack(opaque_g_v) if opaque_g_v else np.zeros((0, 3), dtype=np.float32)
    all_og_n = np.vstack(opaque_g_n) if opaque_g_n else np.zeros((0, 3), dtype=np.float32)

    if args.no_body_mask:
        body_keep = np.ones(len(body_cm["tris"]), dtype=bool)
        hands_keep = np.ones(len(hands_cm["tris"]), dtype=bool)
        feet_keep = np.zeros(len(feet_cm["tris"]), dtype=bool) if hide_canonical_feet else np.ones(len(feet_cm["tris"]), dtype=bool)
    else:
        body_keep = compute_body_visibility_mask(
            body_v_work, body_n_work, body_cm["tris"], all_og_v, all_og_n, erode_rings=args.erode_rings, hide_all=False
        )
        hands_keep = compute_body_visibility_mask(
            hands_cm["verts"], hands_cm["normals"], hands_cm["tris"], all_og_v, all_og_n, erode_rings=args.erode_rings, hide_all=False
        )
        feet_keep = compute_body_visibility_mask(
            feet_cm["verts"], feet_cm["normals"], feet_cm["tris"], all_og_v, all_og_n, erode_rings=args.erode_rings, hide_all=hide_canonical_feet
        )

    print(
        f"[BodyMask] Body kept {body_keep.sum()}/{len(body_keep)} tris ({100*(1-body_keep.mean()):.1f}% culled), "
        f"Hands kept {hands_keep.sum()}/{len(hands_keep)}, Feet kept {feet_keep.sum()}/{len(feet_keep)} (hideFlatFeet={hide_canonical_feet})"
    )

    # 8. Export Masked Pure-Skin Character GLB (Mesh 0 MUST remain Head for Groom scalpBindings!)
    tex_dir = char_dir / "Textures"
    pure_body_alb_p = tex_dir / f"{char_name}_Body_Albedo_Skin.png"
    pure_body_nrm_p = tex_dir / f"{char_name}_Body_Normal_Skin.png"
    pure_body_orm_p = tex_dir / f"{char_name}_Body_ORM_Skin.png"
    pure_body_alb = pure_body_alb_p.read_bytes() if pure_body_alb_p.exists() else None
    pure_body_nrm = pure_body_nrm_p.read_bytes() if pure_body_nrm_p.exists() else None
    pure_body_orm = pure_body_orm_p.read_bytes() if pure_body_orm_p.exists() else None

    masked_char_parts: list[PbrGlbPart] = []
    for cm in char_meshes:
        nm_low = cm["name"].lower()
        verts_u = cm["verts"]
        norms_u = cm["normals"]
        tans_u = cm["tangents"]
        tris_u = cm["tris"]
        alb_u = cm["base_color_png"]
        nrm_u = cm["normal_png"]
        orm_u = None
        if nm_low.endswith("_body"):
            verts_u = body_v_work
            norms_u = body_n_work
            tris_u = tris_u[body_keep]
            if pure_body_alb is not None:
                alb_u = pure_body_alb
            if pure_body_nrm is not None:
                nrm_u = pure_body_nrm
            if pure_body_orm is not None:
                orm_u = pure_body_orm
        elif nm_low.endswith("_hands"):
            tris_u = tris_u[hands_keep]
        elif nm_low.endswith("_feet"):
            tris_u = tris_u[feet_keep]

        if len(tris_u) == 0:
            continue
        masked_char_parts.append(
            PbrGlbPart(
                node_name=cm["name"],
                material_name=cm["material_name"],
                verts=verts_u,
                normals=norms_u,
                tangents=tans_u,
                uvs=cm["uvs"],
                tris=tris_u,
                base_color_png=alb_u,
                normal_png=nrm_u,
                orm_png=orm_u,
                base_color_factor=cm["base_color_factor"],
                metallic_factor=cm["metallic_factor"],
                roughness_factor=cm["roughness_factor"],
                alpha_mode=cm["alpha_mode"],
                alpha_cutoff=cm["alpha_cutoff"],
                double_sided=cm["double_sided"],
            )
        )
    if hh_feet_part is not None:
        if pure_body_alb is not None:
            hh_feet_part.base_color_png = pure_body_alb
        if pure_body_nrm is not None:
            hh_feet_part.normal_png = pure_body_nrm
        if pure_body_orm is not None:
            hh_feet_part.orm_png = pure_body_orm
        masked_char_parts.append(hh_feet_part)

    masked_char_glb = out_dir / f"{char_name}_MaskedSkin.glb"
    char_mat_order = write_pbr_glb(masked_char_glb, masked_char_parts)
    print(f"[GLB] Wrote masked character: {masked_char_glb.name} ({masked_char_glb.stat().st_size / 1e6:.2f} MB), mats={char_mat_order}")

    # 9. Export Modular Per-Slot Outfit GLBs!
    slot_groups: dict[str, list[int]] = {}
    for idx in order_indices:
        slot_groups.setdefault(garment_shapes[idx].slot_id, []).append(idx)

    lift_matrix = make_translation_col_major(0.0, lift_y_m, 0.0)
    scene_sources: list[dict[str, Any]] = [
        {
            "id": "character",
            "path": Path(os.path.relpath(masked_char_glb, scene_out.parent)).as_posix(),
            "mountMatrix": lift_matrix,
            "enabled": True,
        }
    ]

    for slot_id, idxs in slot_groups.items():
        slot_parts: list[PbrGlbPart] = []
        for idx in idxs:
            gs = garment_shapes[idx]
            rm = resolved_mats[idx]
            tan = compute_mikkt_tangents(gs.verts_m, gs.normals_m, gs.shape.uvs, gs.tris)
            slot_parts.append(
                PbrGlbPart(
                    node_name=f"{args.outfit_name}_{slot_id}_{gs.shape.name}",
                    material_name=rm.name,
                    verts=gs.verts_m,
                    normals=gs.normals_m,
                    tangents=tan,
                    uvs=gs.shape.uvs,
                    tris=gs.tris,
                    base_color_png=rm.base_color_png,
                    normal_png=rm.normal_png,
                    orm_png=rm.orm_png,
                    emissive_png=rm.emissive_png,
                    metallic_factor=1.0,
                    roughness_factor=1.0,
                    emissive_factor=rm.emissive_factor,
                    occlusion_strength=0.92,
                    alpha_mode=rm.alpha_mode,
                    alpha_cutoff=rm.alpha_cutoff,
                    double_sided=rm.double_sided,
                )
            )
        slot_glb = slots_dir / f"{args.outfit_name}_{slot_id}.glb"
        write_pbr_glb(slot_glb, slot_parts)
        scene_sources.append(
            {
                "id": f"outfit_{slot_id}",
                "path": Path(os.path.relpath(slot_glb, scene_out.parent)).as_posix(),
                "mountMatrix": lift_matrix,
                "enabled": True,
            }
        )
        print(f"  [SlotGLB] Wrote {slot_glb.name} ({slot_glb.stat().st_size / 1e6:.2f} MB), shapes={len(slot_parts)}")

    # 10. Write Metallic SceneDocument v4 Multi-Source Composition!
    pure_body_uri = ensure_pure_body_skin_material(char_dir, char_name)
    rel_char_root = Path(os.path.relpath(char_dir, scene_out.parent)).as_posix()

    base_scene = json.loads(base_scene_path.read_text(encoding="utf-8"))
    mat_map = {
        "HeadSkin": f"asset://Materials/{char_name}HeadSkin.material",
        "BodySkin": pure_body_uri,
        "HandsSkin": f"asset://Materials/{char_name}HandsSkin.material",
        "Eyes": f"asset://Materials/{char_name}Eye.material",
    }
    mat_bindings = []
    for mi, mname in enumerate(char_mat_order):
        if mname in mat_map:
            mat_bindings.append(
                {
                    "sourceId": "character",
                    "materialIndex": mi,
                    "sourceName": mname,
                    "materialAsset": {
                        "uri": mat_map[mname],
                        "root": rel_char_root,
                    },
                    "properties": {},
                }
            )

    # Rebase Groom assetPaths and attach to renderNode 0 (Head) so HH_Offset mountMatrix lifts Grooms automatically!
    world = json.loads(json.dumps(base_scene.get("world", {})))
    # Rebase environment HDRI relative to scene_out.parent
    if "environment" in world and "path" in world["environment"]:
        env_abs = (base_scene_path.parent / world["environment"]["path"]).resolve()
        world["environment"]["path"] = Path(os.path.relpath(env_abs, scene_out.parent)).as_posix()
    for g in world.get("grooms", []):
        g_abs = (base_scene_path.parent / g["assetPath"]).resolve()
        g["assetPath"] = Path(os.path.relpath(g_abs, scene_out.parent)).as_posix()
        g["attachedRenderNode"] = 0

    comp_doc = {
        "version": 4,
        "sources": scene_sources,
        "nodes": [],
        "materials": mat_bindings,
        "world": world,
    }
    scene_out.parent.mkdir(parents=True, exist_ok=True)
    scene_out.write_text(json.dumps(comp_doc, indent=4) + "\n", encoding="utf-8")
    print(f"[Scene v4] Wrote multi-source scene: {scene_out} ({len(scene_sources)} sources)")

    # 10b. Export M2 Shared-Skeleton + Custom HDT-SMP Skin Sidecars (.mcskin.bin + .mcrig.json)
    xp_bones = mc["skeleton"]["bones"]
    xp_name_to_idx = {b["name"]: int(b["index"]) for b in xp_bones}
    char_skin_bin_bytes = (char_dir / mc["skinBinaryFile"]).read_bytes()
    ib_desc = mc["skeleton"]["inverseBindMatrices"]
    xp_ibms = np.frombuffer(
        char_skin_bin_bytes, dtype=np.float32, count=len(xp_bones) * 16, offset=int(ib_desc["byteOffset"])
    ).reshape(len(xp_bones), 4, 4)
    xp_world_mats = [np.linalg.inv(ibm.astype(np.float64)) for ibm in xp_ibms]

    # Load canonical character part skin weights (used both for MaskedSkin.mcskin.bin & nearest-body fallback)
    char_part_by_node = {p["nodeName"]: p for p in mc["parts"]}
    body_ref_verts_list: list[np.ndarray] = []
    body_ref_joints_list: list[np.ndarray] = []
    body_ref_weights_list: list[np.ndarray] = []

    def read_char_part_skin(node_name: str) -> tuple[np.ndarray, np.ndarray]:
        pm = char_part_by_node[node_name]
        nv = int(pm["vertexCount"])
        j = np.frombuffer(
            char_skin_bin_bytes, dtype=np.uint16, count=nv * 4, offset=int(pm["joints"]["byteOffset"])
        ).reshape(nv, 4).copy()
        w = np.frombuffer(
            char_skin_bin_bytes, dtype=np.float32, count=nv * 4, offset=int(pm["weights"]["byteOffset"])
        ).reshape(nv, 4).copy()
        return j, w

    for cm in char_meshes:
        if cm["name"] in char_part_by_node:
            j, w = read_char_part_skin(cm["name"])
            if cm["name"].lower().endswith(("_body", "_hands", "_feet")):
                body_ref_verts_list.append(cm["verts"].astype(np.float64))
                body_ref_joints_list.append(j)
                body_ref_weights_list.append(w)

    body_ref_tree = cKDTree(np.vstack(body_ref_verts_list))
    body_ref_joints = np.vstack(body_ref_joints_list)
    body_ref_weights = np.vstack(body_ref_weights_list)

    custom_bone_registry: dict[str, dict[str, Any]] = {}
    custom_bone_list: list[dict[str, Any]] = []
    nif_hier_cache: dict[Path, dict[str, dict[str, Any]]] = {}

    def get_nif_hier(nif_p: Path | None) -> dict[str, dict[str, Any]]:
        if nif_p is None or not nif_p.exists():
            return {}
        if nif_p not in nif_hier_cache:
            nif_hier_cache[nif_p] = extract_nif_node_hierarchy(nif_p, metric_space)
        return nif_hier_cache[nif_p]

    def write_skin_bin_for_source(
        skin_bin_path: Path,
        mesh_entries: list[tuple[str, np.ndarray, np.ndarray]],
    ) -> list[dict[str, Any]]:
        buf = bytearray()
        meta: list[dict[str, Any]] = []
        for mesh_name, j_arr, w_arr in mesh_entries:
            pad = (16 - (len(buf) % 16)) % 16
            if pad:
                buf.extend(b"\x00" * pad)
            j_off = len(buf)
            j_raw = np.ascontiguousarray(j_arr.astype(np.uint16)).tobytes()
            buf.extend(j_raw)
            pad = (16 - (len(buf) % 16)) % 16
            if pad:
                buf.extend(b"\x00" * pad)
            w_off = len(buf)
            w_raw = np.ascontiguousarray(w_arr.astype(np.float32)).tobytes()
            buf.extend(w_raw)
            meta.append(
                {
                    "meshName": mesh_name,
                    "vertexCount": int(len(j_arr)),
                    "jointsByteOffset": j_off,
                    "jointsByteLength": len(j_raw),
                    "weightsByteOffset": w_off,
                    "weightsByteLength": len(w_raw),
                }
            )
        skin_bin_path.write_bytes(buf)
        return meta

    # Pack MaskedSkin.mcskin.bin (matching exact mesh order in AnnieFullBody_MaskedSkin.glb)
    char_skin_entries: list[tuple[str, np.ndarray, np.ndarray]] = []
    for part in masked_char_parts:
        if part.node_name in char_part_by_node:
            j, w = read_char_part_skin(part.node_name)
            char_skin_entries.append((part.node_name, j, w))
        elif part.node_name == f"{char_name}_HighHeelFeet" and hh_feet_shapes:
            hhf = hh_feet_shapes[0]
            j, w, _ = remap_shape_skin_with_custom_bones(
                hhf.shape,
                part.verts,
                get_nif_hier(hhf.source_nif),
                xp_name_to_idx,
                xp_world_mats,
                custom_bone_registry,
                custom_bone_list,
                body_ref_tree,
                body_ref_joints,
                body_ref_weights,
                "hh_feet",
            )
            char_skin_entries.append((part.node_name, j, w))
        else:
            _, nn = body_ref_tree.query(part.verts.astype(np.float64))
            char_skin_entries.append((part.node_name, body_ref_joints[nn].copy(), body_ref_weights[nn].copy()))

    # 10c. M2.2 Lock-Step Morph Sidecar Export (.mcmorph.bin per source + morphSliders catalog)
    slider_name_to_idx = {name: i for i, (_, name) in enumerate(CURATED_MORPH_SLIDERS)}
    morph_sliders_json = [
        {"index": i, "name": name, "group": grp}
        for i, (grp, name) in enumerate(CURATED_MORPH_SLIDERS)
    ]

    char_morph_bin_path = char_dir / mc.get("morphBinaryFile", "")
    char_morph_bytes = char_morph_bin_path.read_bytes() if char_morph_bin_path.is_file() else b""
    mc_morph_catalog = mc.get("morphCatalog", {})

    def load_char_part_morphs(part_key: str) -> dict[str, SparseMorph]:
        out_m: dict[str, SparseMorph] = {}
        if not char_morph_bytes or part_key not in mc_morph_catalog:
            return out_m
        for entry in mc_morph_catalog[part_key]:
            mname = entry["name"]
            if mname not in slider_name_to_idx:
                continue
            cnt = int(entry["count"])
            if cnt <= 0:
                continue
            idx_off = int(entry["indicesByteOffset"])
            del_off = int(entry["deltasByteOffset"])
            indices = np.frombuffer(char_morph_bytes, dtype=np.uint32, count=cnt, offset=idx_off).copy()
            deltas = np.frombuffer(char_morph_bytes, dtype=np.float32, count=cnt * 3, offset=del_off).reshape(cnt, 3).copy()
            out_m[mname] = SparseMorph(name=mname, indices=indices, deltas=deltas)
        return out_m

    def write_morph_bin_for_source(
        morph_bin_path: Path,
        mesh_metas: list[dict[str, Any]],
        mesh_morph_dicts: list[dict[str, SparseMorph]],
    ) -> int:
        buf = bytearray()
        total_entries = 0
        for meta, mdict in zip(mesh_metas, mesh_morph_dicts):
            m_list: list[dict[str, Any]] = []
            for _, sname in CURATED_MORPH_SLIDERS:
                sm = mdict.get(sname)
                if sm is None or len(sm.indices) == 0:
                    continue
                pad = (4 - (len(buf) % 4)) % 4
                if pad:
                    buf.extend(b"\x00" * pad)
                idx_off = len(buf)
                idx_raw = np.ascontiguousarray(sm.indices.astype(np.uint32)).tobytes()
                buf.extend(idx_raw)
                del_off = len(buf)
                del_raw = np.ascontiguousarray(sm.deltas.astype(np.float32)).tobytes()
                buf.extend(del_raw)
                m_list.append(
                    {
                        "sliderIndex": slider_name_to_idx[sname],
                        "count": int(len(sm.indices)),
                        "indicesByteOffset": idx_off,
                        "deltasByteOffset": del_off,
                    }
                )
                total_entries += int(len(sm.indices))
            if m_list:
                meta["morphs"] = m_list
        if buf:
            morph_bin_path.write_bytes(buf)
        return total_entries

    # Pack MaskedSkin.mcmorph.bin (Body + Hands + Feet from canonical mcchar + HighHeelFeet from outfit)
    char_mesh_morphs: list[dict[str, SparseMorph]] = []
    for part in masked_char_parts:
        nm_low = part.node_name.lower()
        if nm_low.endswith("_body"):
            char_mesh_morphs.append(load_char_part_morphs("body"))
        elif nm_low.endswith("_hands"):
            char_mesh_morphs.append(load_char_part_morphs("hands"))
        elif nm_low.endswith("_feet"):
            char_mesh_morphs.append(load_char_part_morphs("feet"))
        elif part.node_name == f"{char_name}_HighHeelFeet" and hh_feet_shapes:
            char_mesh_morphs.append(hh_feet_shapes[0].morphs_m)
        else:
            char_mesh_morphs.append({})

    masked_skin_bin = out_dir / f"{char_name}_MaskedSkin.mcskin.bin"
    masked_skin_meta = write_skin_bin_for_source(masked_skin_bin, char_skin_entries)
    masked_morph_bin = out_dir / f"{char_name}_MaskedSkin.mcmorph.bin"
    total_morph_entries = write_morph_bin_for_source(masked_morph_bin, masked_skin_meta, char_mesh_morphs)

    char_rig_src: dict[str, Any] = {
        "sourceId": "character",
        "skinBinary": Path(os.path.relpath(masked_skin_bin, scene_out.parent)).as_posix(),
        "meshes": masked_skin_meta,
    }
    if masked_morph_bin.is_file():
        char_rig_src["morphBinary"] = Path(os.path.relpath(masked_morph_bin, scene_out.parent)).as_posix()
    rig_sources: list[dict[str, Any]] = [char_rig_src]

    total_fallback_verts = 0
    for slot_id, idxs in slot_groups.items():
        slot_entries: list[tuple[str, np.ndarray, np.ndarray]] = []
        slot_morph_dicts: list[dict[str, SparseMorph]] = []
        for idx in idxs:
            gs = garment_shapes[idx]
            node_name = f"{args.outfit_name}_{slot_id}_{gs.shape.name}"
            j, w, sstats = remap_shape_skin_with_custom_bones(
                gs.shape,
                gs.verts_m,
                get_nif_hier(gs.source_nif),
                xp_name_to_idx,
                xp_world_mats,
                custom_bone_registry,
                custom_bone_list,
                body_ref_tree,
                body_ref_joints,
                body_ref_weights,
                slot_id,
            )
            total_fallback_verts += sstats["nearestFallbackVerts"]
            slot_entries.append((node_name, j, w))
            slot_morph_dicts.append(gs.morphs_m)
        slot_skin_bin = slots_dir / f"{args.outfit_name}_{slot_id}.mcskin.bin"
        slot_skin_meta = write_skin_bin_for_source(slot_skin_bin, slot_entries)
        slot_morph_bin = slots_dir / f"{args.outfit_name}_{slot_id}.mcmorph.bin"
        slot_m_cnt = write_morph_bin_for_source(slot_morph_bin, slot_skin_meta, slot_morph_dicts)
        total_morph_entries += slot_m_cnt
        slot_rig_src: dict[str, Any] = {
            "sourceId": f"outfit_{slot_id}",
            "skinBinary": Path(os.path.relpath(slot_skin_bin, scene_out.parent)).as_posix(),
            "meshes": slot_skin_meta,
        }
        if slot_m_cnt > 0 and slot_morph_bin.is_file():
            slot_rig_src["morphBinary"] = Path(os.path.relpath(slot_morph_bin, scene_out.parent)).as_posix()
        rig_sources.append(slot_rig_src)

    # Strip temporary _worldMatrix before JSON serialization
    custom_bones_json = [
        {k: v for k, v in rec.items() if not k.startswith("_")}
        for rec in custom_bone_list
    ]
    hh_mode = "PrePosedBaked" if (max_hh_offset_sky > 0.5 or lift_y_m > 0.015) else "Flat"
    rig_manifest = {
        "schema": "Metallic.CharacterRig",
        "version": 2,
        "character": char_name,
        "outfitName": args.outfit_name,
        "mcchar": Path(os.path.relpath(mc_path, scene_out.parent)).as_posix(),
        "highHeelMode": hh_mode,
        "highHeelOffsetSky": round(max_hh_offset_sky, 4),
        "highHeelLiftMeters": round(lift_y_m, 5),
        "defaultPose": "RelaxedStudio",
        "xpmsseBoneCount": len(xp_bones),
        "customBoneCount": len(custom_bones_json),
        "customBones": custom_bones_json,
        "morphSliders": morph_sliders_json,
        "sources": rig_sources,
    }
    rig_out = scene_out.with_name(scene_out.name.removesuffix(".metallic_scene.json") + ".mcrig.json")
    rig_out.write_text(json.dumps(rig_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Rig M2] Wrote {rig_out.name}: xpmsse={len(xp_bones)}, customSMP={len(custom_bones_json)}, "
        f"sources={len(rig_sources)}, fallbackVerts={total_fallback_verts}, morphEntries={total_morph_entries}, hhMode={hh_mode}"
    )

    # 11. Save Fit Audit Report
    report = {
        "outfitName": args.outfit_name,
        "character": char_name,
        "actorWeight": actor_weight,
        "bodyslidePreset": bs_preset.name if bs_preset else None,
        "dedupStats": dedup_totals,
        "highHeelOffsetSky": round(max_hh_offset_sky, 4),
        "groundLiftMeters": round(lift_y_m, 5),
        "hideCanonicalFlatFeet": hide_canonical_feet,
        "hasHighHeelReplacementFeet": hh_feet_part is not None,
        "bodyMask": {
            "bodyKeptTris": int(body_keep.sum()),
            "bodyTotalTris": int(len(body_keep)),
            "handsKeptTris": int(hands_keep.sum()),
            "handsTotalTris": int(len(hands_keep)),
            "feetKeptTris": int(feet_keep.sum()),
            "feetTotalTris": int(len(feet_keep)),
        },
        "garments": fit_reports,
        "scenePath": str(scene_out),
    }
    (out_dir / f"{args.outfit_name}_FitReport.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
