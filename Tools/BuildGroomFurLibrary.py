#!/usr/bin/env python3
"""
Generate Metallic's Groom Animal Fur Material Library (6 physically distinct native-strand fur
archetypes + patterned Snow Leopard rosettes and Red Fox cream undercoat) as a self-contained
3x2 LookDev showcase gallery with zero external downloads:
  0. Arctic Fox White     (Lofty snow-white winter plush — white-furnace neutral high-albedo MS)
  1. Red Fox Copper       (Sweeping russet fox coat + warm ivory lower chest blend)
  2. Golden Retriever     (Long wavy honey-gold feathery locks)
  3. Sable Mink Black     (Sleek glossy jet-obsidian pelt — crisp specular melanin control)
  4. Snow Leopard Rosette (Mottled silver-cream feline pelt with charcoal-smoke rosette rings)
  5. Sakura Plush Pink    (Fluffy cherry-blossom dyed plush — S3-equivariant full-gamut MS)

Outputs:
  - Asset/Materials/FurLibrary/*.material (8 RTXCRFarField fiber material instances)
  - Asset/LookDev/GroomFurLibrary/GroomFurLibrary.glb (6 tinted core spheres + matte studio plinths)
  - Asset/LookDev/GroomFurLibrary/GroomFurLibrary.metallic_scene.json
  - Asset/Strands/GroomFurLibrary.mgrm + GroomFurLibrary.strands.json (84,000 strands / 252,000 segs)
"""

from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAT_DIR = REPO / "Asset" / "Materials" / "FurLibrary"
SCENE_DIR = REPO / "Asset" / "LookDev" / "GroomFurLibrary"
STRAND_DIR = REPO / "Asset" / "Strands"

MAGIC = 0x4D52474D  # "MGRM"
VERSION = 1
SPHERE_RADIUS = 0.34
STRANDS_PER_SPHERE = 14000
POINTS_PER_STRAND = 4  # 3 segments/strand -> 84,000 strands, 252,000 segments (< 262,144)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = clamp((x - e0) / max(e1 - e0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def norm3(x: float, y: float, z: float) -> tuple[float, float, float]:
    l = math.sqrt(x * x + y * y + z * z)
    if l <= 1e-12:
        return (0.0, 1.0, 0.0)
    return (x / l, y / l, z / l)


def cross3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def add3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def mul3(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


FUR_MATERIALS = [
    # 0: Arctic Fox White
    {
        "filename": "ArcticFoxWhiteFur.material",
        "params": {
            "hairBaseColor": [0.94, 0.95, 0.97],
            "diffuseReflectionTint": [0.94, 0.95, 0.97],
            "diffuseReflectionWeight": 0.14,
            "longitudinalRoughness": 0.30,
            "azimuthalRoughness": 0.38,
            "hairIor": 1.54,
            "cuticleAngle": 2.6,
        },
        "features": {"absorptionModel": "color"},
    },
    # 1: Red Fox Copper
    {
        "filename": "RedFoxCopperFur.material",
        "params": {
            "hairBaseColor": [0.76, 0.23, 0.045],
            "diffuseReflectionTint": [0.76, 0.23, 0.045],
            "diffuseReflectionWeight": 0.14,
            "longitudinalRoughness": 0.28,
            "azimuthalRoughness": 0.35,
            "hairIor": 1.54,
            "cuticleAngle": 2.8,
        },
        "features": {"absorptionModel": "color"},
    },
    # 2: Golden Retriever
    {
        "filename": "GoldenRetrieverFur.material",
        "params": {
            "hairBaseColor": [0.82, 0.48, 0.13],
            "diffuseReflectionTint": [0.82, 0.48, 0.13],
            "diffuseReflectionWeight": 0.12,
            "longitudinalRoughness": 0.26,
            "azimuthalRoughness": 0.32,
            "hairIor": 1.54,
            "cuticleAngle": 2.4,
        },
        "features": {"absorptionModel": "color"},
    },
    # 3: Sable Mink Black (natural dark melanin)
    {
        "filename": "SableMinkBlackFur.material",
        "params": {
            "melanin": 0.72,
            "melaninRedness": 0.18,
            "diffuseReflectionTint": [0.09, 0.065, 0.052],
            "diffuseReflectionWeight": 0.07,
            "longitudinalRoughness": 0.19,
            "azimuthalRoughness": 0.26,
            "hairIor": 1.55,
            "cuticleAngle": 2.2,
        },
        "features": {"absorptionModel": "normalizedMelanin"},
    },
    # 4: Snow Leopard Cream Base
    {
        "filename": "SnowLeopardCreamFur.material",
        "params": {
            "hairBaseColor": [0.84, 0.80, 0.73],
            "diffuseReflectionTint": [0.84, 0.80, 0.73],
            "diffuseReflectionWeight": 0.15,
            "longitudinalRoughness": 0.32,
            "azimuthalRoughness": 0.40,
            "hairIor": 1.53,
            "cuticleAngle": 2.7,
        },
        "features": {"absorptionModel": "color"},
    },
    # 5: Sakura Plush Pink
    {
        "filename": "SakuraPlushPinkFur.material",
        "params": {
            "hairBaseColor": [0.90, 0.35, 0.52],
            "diffuseReflectionTint": [0.90, 0.35, 0.52],
            "diffuseReflectionWeight": 0.13,
            "longitudinalRoughness": 0.31,
            "azimuthalRoughness": 0.38,
            "hairIor": 1.53,
            "cuticleAngle": 2.6,
        },
        "features": {"absorptionModel": "color"},
    },
    # 6: Snow Leopard Charcoal Rosette Spots
    {
        "filename": "SnowLeopardSpotFur.material",
        "params": {
            "hairBaseColor": [0.16, 0.145, 0.138],
            "diffuseReflectionTint": [0.16, 0.145, 0.138],
            "diffuseReflectionWeight": 0.10,
            "longitudinalRoughness": 0.28,
            "azimuthalRoughness": 0.36,
            "hairIor": 1.54,
            "cuticleAngle": 2.6,
        },
        "features": {"absorptionModel": "color"},
    },
    # 7: Red Fox Warm Ivory Undercoat / Lower Chest Accent
    {
        "filename": "RedFoxIvoryFur.material",
        "params": {
            "hairBaseColor": [0.93, 0.86, 0.76],
            "diffuseReflectionTint": [0.93, 0.86, 0.76],
            "diffuseReflectionWeight": 0.15,
            "longitudinalRoughness": 0.30,
            "azimuthalRoughness": 0.38,
            "hairIor": 1.54,
            "cuticleAngle": 2.6,
        },
        "features": {"absorptionModel": "color"},
    },
]

FUR_SPHERES = [
    {
        "label": "ArcticFoxWhite",
        "offset": (-1.22, 0.64, 0.0),
        "core_rgb": (0.36, 0.38, 0.41),
        "mat_idx": 0,
        "len_min": 0.068,
        "len_max": 0.088,
        "rad_root": 0.00225,
        "rad_tip": 0.00042,
        "loft": 0.62,      # Loftier outward plush stand
        "droop": 0.45,
        "swirl": 0.18,
        "wave_amp": 0.008,
        "clumps": 220,
        "clump_pull": 0.42,
        "pattern": "none",
    },
    {
        "label": "RedFoxCopper",
        "offset": (0.0, 0.64, 0.0),
        "core_rgb": (0.16, 0.055, 0.02),
        "mat_idx": 1,
        "len_min": 0.065,
        "len_max": 0.086,
        "rad_root": 0.00215,
        "rad_tip": 0.00038,
        "loft": 0.46,
        "droop": 0.68,
        "swirl": 0.24,
        "wave_amp": 0.009,
        "clumps": 200,
        "clump_pull": 0.48,
        "pattern": "fox_chest",
    },
    {
        "label": "GoldenRetriever",
        "offset": (1.22, 0.64, 0.0),
        "core_rgb": (0.22, 0.12, 0.04),
        "mat_idx": 2,
        "len_min": 0.074,
        "len_max": 0.098,
        "rad_root": 0.00210,
        "rad_tip": 0.00036,
        "loft": 0.36,
        "droop": 0.85,
        "swirl": 0.16,
        "wave_amp": 0.015,
        "clumps": 165,
        "clump_pull": 0.56,
        "pattern": "none",
    },
    {
        "label": "SableMinkBlack",
        "offset": (-1.22, -0.64, 0.0),
        "core_rgb": (0.025, 0.022, 0.022),
        "mat_idx": 3,
        "len_min": 0.048,
        "len_max": 0.062,
        "rad_root": 0.00195,
        "rad_tip": 0.00034,
        "loft": 0.34,      # Tight sleek combed pelt
        "droop": 0.72,
        "swirl": 0.28,
        "wave_amp": 0.004,
        "clumps": 260,
        "clump_pull": 0.36,
        "pattern": "none",
    },
    {
        "label": "SnowLeopardRosette",
        "offset": (0.0, -0.64, 0.0),
        "core_rgb": (0.22, 0.20, 0.18),
        "mat_idx": 4,
        "len_min": 0.052,
        "len_max": 0.070,
        "rad_root": 0.00215,
        "rad_tip": 0.00040,
        "loft": 0.52,
        "droop": 0.56,
        "swirl": 0.15,
        "wave_amp": 0.006,
        "clumps": 240,
        "clump_pull": 0.40,
        "pattern": "leopard_rosette",
    },
    {
        "label": "SakuraPlushPink",
        "offset": (1.22, -0.64, 0.0),
        "core_rgb": (0.30, 0.095, 0.155),
        "mat_idx": 5,
        "len_min": 0.064,
        "len_max": 0.084,
        "rad_root": 0.00225,
        "rad_tip": 0.00042,
        "loft": 0.64,      # Extra-fluffy plush fur
        "droop": 0.42,
        "swirl": -0.20,
        "wave_amp": 0.011,
        "clumps": 210,
        "clump_pull": 0.44,
        "pattern": "none",
    },
]


def write_fur_materials() -> list[str]:
    MAT_DIR.mkdir(parents=True, exist_ok=True)
    uris = []
    for entry in FUR_MATERIALS:
        doc = {
            "type": "Metallic.MaterialInstance",
            "version": 1,
            "definitionVersion": 1,
            "definition": "asset://Materials/RTXCRFarField.materialdef",
            "parameters": entry["params"],
            "features": entry["features"],
        }
        (MAT_DIR / entry["filename"]).write_text(json.dumps(doc, indent=4) + "\n", encoding="utf-8")
        uris.append(f"asset://Materials/FurLibrary/{entry['filename']}")
    print(f"Wrote {len(FUR_MATERIALS)} RTXCRFarField fur material presets -> {MAT_DIR}")
    return uris


def build_uv_sphere(radius: float, rings: int = 36, slices: int = 64) -> tuple[list, list, list, list]:
    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    indices: list[int] = []

    for r in range(rings + 1):
        v = r / rings
        phi = v * math.pi  # 0 (+Y north pole) -> pi (-Y south pole)
        sp = math.sin(phi)
        cp = math.cos(phi)
        for s in range(slices + 1):
            u = s / slices
            theta = u * 2.0 * math.pi
            nx = sp * math.cos(theta)
            ny = cp
            nz = sp * math.sin(theta)
            positions.append((nx * radius, ny * radius, nz * radius))
            normals.append((nx, ny, nz))
            uvs.append((u, v))

    stride = slices + 1
    for r in range(rings):
        for s in range(slices):
            a = r * stride + s
            b = a + 1
            c = (r + 1) * stride + s
            d = c + 1
            # Outward CCW winding
            if r > 0:
                indices.extend([a, b, c])
            if r < rings - 1:
                indices.extend([b, d, c])

    return positions, normals, uvs, indices


def build_pedestal(y_top: float, y_bot: float, r_top: float, r_bot: float, slices: int = 48) -> tuple[list, list, list, list]:
    """Smoothly beveled circular studio display plinth."""
    profile = [
        (0.0, y_top, 0.0, 1.0),
        (r_top * 0.94, y_top, 0.0, 1.0),
        (r_top, y_top - 0.012, 0.7071, 0.7071),
        (r_top * 1.03, y_top - 0.032, 0.96, 0.28),
        (r_bot, y_bot + 0.012, 0.98, 0.20),
        (r_bot * 0.97, y_bot, 0.30, -0.95),
        (0.0, y_bot, 0.0, -1.0),
    ]
    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    indices: list[int] = []

    for ri, (rad, y, nr, ny) in enumerate(profile):
        v = ri / (len(profile) - 1)
        for s in range(slices + 1):
            u = s / slices
            th = u * 2.0 * math.pi
            ct = math.cos(th)
            st = math.sin(th)
            positions.append((rad * ct, y, rad * st))
            normals.append(norm3(nr * ct, ny, nr * st))
            uvs.append((u, v))

    stride = slices + 1
    for ri in range(len(profile) - 1):
        for s in range(slices):
            a = ri * stride + s
            b = a + 1
            c = (ri + 1) * stride + s
            d = c + 1
            indices.extend([a, b, c, b, d, c])

    return positions, normals, uvs, indices


def build_gallery_glb_and_scene() -> None:
    """
    Create GroomFurLibrary.glb with 6 tinted matte undercoat core spheres seated on satin dark
    stoneware plinths (sharing 2 mesh primitives across 6 translated parent nodes for compact size)
    and write GroomFurLibrary.metallic_scene.json.
    """
    SCENE_DIR.mkdir(parents=True, exist_ok=True)

    # Inset core sphere by 5mm so fur roots embed cleanly with zero Z-fighting or gap
    sph_pos, sph_nrm, sph_uv, sph_idx = build_uv_sphere(SPHERE_RADIUS - 0.005, rings=36, slices=64)
    ped_pos, ped_nrm, ped_uv, ped_idx = build_pedestal(
        y_top=-SPHERE_RADIUS + 0.032,
        y_bot=-SPHERE_RADIUS - 0.075,
        r_top=0.195,
        r_bot=0.245,
        slices=48,
    )

    bin_buf = bytearray()
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    def append_bytes(data: bytes, target: int) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        offset = len(bin_buf)
        bin_buf.extend(data)
        bv_idx = len(buffer_views)
        buffer_views.append({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
            "target": target,
        })
        return bv_idx

    def add_vec3(arr: list[tuple[float, float, float]], with_minmax: bool = False) -> int:
        data = b"".join(struct.pack("<fff", x, y, z) for x, y, z in arr)
        bv = append_bytes(data, 34962)
        acc = {
            "bufferView": bv,
            "componentType": 5126,
            "count": len(arr),
            "type": "VEC3",
        }
        if with_minmax:
            xs = [p[0] for p in arr]
            ys = [p[1] for p in arr]
            zs = [p[2] for p in arr]
            acc["min"] = [min(xs), min(ys), min(zs)]
            acc["max"] = [max(xs), max(ys), max(zs)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def add_vec2(arr: list[tuple[float, float]]) -> int:
        data = b"".join(struct.pack("<ff", u, v) for u, v in arr)
        bv = append_bytes(data, 34962)
        idx = len(accessors)
        accessors.append({
            "bufferView": bv,
            "componentType": 5126,
            "count": len(arr),
            "type": "VEC2",
        })
        return idx

    def add_indices(arr: list[int]) -> int:
        data = b"".join(struct.pack("<I", i) for i in arr)
        bv = append_bytes(data, 34963)
        idx = len(accessors)
        accessors.append({
            "bufferView": bv,
            "componentType": 5125,
            "count": len(arr),
            "type": "SCALAR",
        })
        return idx

    sph_p_acc = add_vec3(sph_pos, with_minmax=True)
    sph_n_acc = add_vec3(sph_nrm)
    sph_u_acc = add_vec2(sph_uv)
    sph_i_acc = add_indices(sph_idx)

    ped_p_acc = add_vec3(ped_pos, with_minmax=True)
    ped_n_acc = add_vec3(ped_nrm)
    ped_u_acc = add_vec2(ped_uv)
    ped_i_acc = add_indices(ped_idx)

    # Materials: 0..5 = per-sphere matte undercoat cores, 6 = satin charcoal studio plinth
    materials = []
    for sp in FUR_SPHERES:
        r, g, b = sp["core_rgb"]
        materials.append({
            "name": f"Undercoat_{sp['label']}",
            "pbrMetallicRoughness": {
                "baseColorFactor": [r, g, b, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.94,
            },
        })
    materials.append({
        "name": "StudioPlinthStoneware",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.10, 0.105, 0.115, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.80,
        },
    })

    # Meshes: 0..5 = 6 sphere meshes referencing shared sphere geometry with distinct undercoat mats,
    #         6 = shared plinth mesh
    meshes = []
    for idx, sp in enumerate(FUR_SPHERES):
        meshes.append({
            "name": f"FurCore_{sp['label']}",
            "primitives": [{
                "attributes": {
                    "POSITION": sph_p_acc,
                    "NORMAL": sph_n_acc,
                    "TEXCOORD_0": sph_u_acc,
                },
                "indices": sph_i_acc,
                "material": idx,
            }],
        })
    meshes.append({
        "name": "StudioPlinth",
        "primitives": [{
            "attributes": {
                "POSITION": ped_p_acc,
                "NORMAL": ped_n_acc,
                "TEXCOORD_0": ped_u_acc,
            },
            "indices": ped_i_acc,
            "material": len(FUR_SPHERES),
        }],
    })

    nodes = []
    root_indices = []
    for idx, sp in enumerate(FUR_SPHERES):
        ox, oy, oz = sp["offset"]
        core_node = len(nodes)
        nodes.append({"name": f"Core_{sp['label']}", "mesh": idx})
        plinth_node = len(nodes)
        nodes.append({"name": f"Plinth_{sp['label']}", "mesh": len(FUR_SPHERES)})
        parent_node = len(nodes)
        nodes.append({
            "name": f"FurDisplay_{idx}_{sp['label']}",
            "translation": [ox, oy, oz],
            "children": [core_node, plinth_node],
        })
        root_indices.append(parent_node)

    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    gltf_doc = {
        "asset": {"version": "2.0", "generator": "Metallic BuildGroomFurLibrary.py"},
        "scene": 0,
        "scenes": [{"name": "GroomFurLibraryGallery", "nodes": root_indices}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    glb = bytearray()
    glb.extend(struct.pack("<III", 0x46546C67, 2, total_len))
    glb.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))
    glb.extend(json_bytes)
    glb.extend(struct.pack("<II", len(bin_buf), 0x004E4942))
    glb.extend(bin_buf)

    glb_path = SCENE_DIR / "GroomFurLibrary.glb"
    glb_path.write_bytes(bytes(glb))

    def unit3_list(x: float, y: float, z: float) -> list[float]:
        nx, ny, nz = norm3(x, y, z)
        return [round(nx, 5), round(ny, 5), round(nz, 5)]

    scene_doc = {
        "version": 3,
        "source": "GroomFurLibrary.glb",
        "sceneIndex": 0,
        "nodes": [],
        "materials": [],
        "world": {
            "environment": {
                "enabled": True,
                "path": "../WhiteStudio02/white_studio_02_4k.exr",
                "colorSpace": "lin_rec709",
                "intensity": 0.72,
                "rotationDegrees": 270.0,
                "visible": True,
            },
            "lighting": {
                "exposureEV100": 0.0,
                "autoExposure": {
                    "enabled": False,
                    "minEV100": -10.0,
                    "maxEV100": 20.0,
                    "compensation": 0.0,
                    "lowPercent": 70.0,
                    "highPercent": 90.0,
                    "histogramMinEV100": -10.0,
                    "histogramMaxEV100": 20.0,
                    "speedUp": 3.0,
                    "speedDown": 1.0,
                    "transitionDistance": 1.5,
                },
                "lights": [
                    {
                        "type": "spot",
                        "name": "Warm Fur Back-Rim Spot",
                        "position": [2.0, 2.3, -2.9],
                        "direction": unit3_list(-2.0, -2.2, 2.9),
                        "color": [1.0, 0.90, 0.76],
                        "intensity": 11.5,
                        "intensityUnit": "candela",
                        "range": 14.0,
                        "innerConeAngle": 0.55,
                        "outerConeAngle": 1.05,
                        "enabled": True,
                    }
                ],
                "rectLights": [
                    {
                        "name": "Studio Wide Key Softbox",
                        "position": [2.3, 2.4, 3.2],
                        "direction": unit3_list(-2.3, -2.2, -3.2),
                        "color": [1.0, 0.96, 0.91],
                        "width": 3.0,
                        "height": 1.8,
                        "luminance": 2.4,
                        "range": 16.0,
                        "enabled": True,
                    },
                    {
                        "name": "Studio Cool Rim Softbox",
                        "position": [-2.4, 1.9, -3.0],
                        "direction": unit3_list(2.4, -1.8, 3.0),
                        "color": [0.82, 0.92, 1.0],
                        "width": 2.8,
                        "height": 1.6,
                        "luminance": 2.0,
                        "range": 16.0,
                        "enabled": True,
                    },
                ],
            },
        },
    }
    (SCENE_DIR / "GroomFurLibrary.metallic_scene.json").write_text(
        json.dumps(scene_doc, indent=4) + "\n", encoding="utf-8"
    )
    print(f"Generated 6-sphere GroomFurLibrary.glb ({len(glb) / 1024:.1f} KiB) -> {SCENE_DIR}")


def generate_fibonacci_directions(count: int, rng: random.Random, min_y: float = -0.86) -> list[tuple[float, float, float]]:
    """Uniform stratified directions over the upper/side sphere (excluding the small plinth contact cap)."""
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    dirs: list[tuple[float, float, float]] = []
    span_y = 1.0 - min_y
    for i in range(count):
        t = (i + 0.15 + 0.70 * rng.random()) / count
        y = 1.0 - t * span_y
        r_xz = math.sqrt(max(1.0 - y * y, 0.0))
        theta = i * golden_angle + (rng.random() - 0.5) * 0.18
        dirs.append((r_xz * math.cos(theta), y, r_xz * math.sin(theta)))
    return dirs


def build_rosette_centers(rng: random.Random, count: int = 38) -> list[tuple[float, float, float, float]]:
    """Generate Snow Leopard rosette centers (nx, ny, nz, angular_radius) over the sphere."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    centers = []
    for i in range(count):
        y = 1.0 - ((i + 0.5) / count) * 1.82
        r_xz = math.sqrt(max(1.0 - y * y, 0.0))
        th = i * golden + rng.uniform(-0.22, 0.22)
        d = norm3(r_xz * math.cos(th), y, r_xz * math.sin(th))
        rad = rng.uniform(0.18, 0.27)  # radians on unit sphere
        centers.append((d[0], d[1], d[2], rad))
    return centers


def eval_leopard_spot(n: tuple[float, float, float], rosettes: list[tuple[float, float, float, float]], rng: random.Random) -> bool:
    """Return True if strand lies on a Snow Leopard charcoal rosette ring or smaller solid spot."""
    # Organic directional warping so rosettes aren't rigid geometric circles
    warp = 0.025 * math.sin(n[0] * 14.0 + n[2] * 9.0) + 0.020 * math.cos(n[1] * 16.0 - n[0] * 11.0)
    for cx, cy, cz, rad in rosettes:
        c = clamp(n[0] * cx + n[1] * cy + n[2] * cz, -1.0, 1.0)
        ang = math.acos(c) + warp
        # Hollow rosette ring: outer dark rim around a smoky cream center
        ring_outer = rad
        ring_inner = rad * 0.44
        if ring_inner <= ang <= ring_outer:
            # Break the ring slightly into natural feline blotches
            az = math.atan2(n[2] - cz, n[0] - cx)
            if math.sin(az * 3.0 + cx * 11.0) > -0.78:
                return True
        elif ang < ring_inner * 0.35 and rad < 0.21:
            # Occasional small solid charcoal spot
            return True
    return rng.random() < 0.03


def build_gallery_fur_strands(material_uris: list[str]) -> None:
    STRAND_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260417)

    records_bytes = bytearray()
    points_bytes = bytearray()
    strand_id = 60000
    point_cursor = 0
    total_strands = 0

    for sp_idx, sp in enumerate(FUR_SPHERES):
        ox, oy, oz = sp["offset"]
        n_clumps = sp["clumps"]
        clump_dirs = generate_fibonacci_directions(n_clumps, rng, min_y=-0.88)
        # Pre-assign a subtle per-clump length & azimuth jitter so tufts feel organic
        clump_meta = [
            (rng.uniform(0.88, 1.14), rng.uniform(-0.35, 0.35), rng.uniform(0.0, 6.283))
            for _ in range(n_clumps)
        ]
        rosettes = build_rosette_centers(rng, 40) if sp["pattern"] == "leopard_rosette" else []

        # Spatial hash acceleration: bucket clump directions into 8 latitude bands
        bands: list[list[int]] = [[] for _ in range(8)]
        for ci, cd in enumerate(clump_dirs):
            bi = int(clamp((cd[1] + 1.0) * 0.5 * 8.0, 0.0, 7.0))
            for b in range(max(0, bi - 1), min(8, bi + 2)):
                bands[b].append(ci)

        root_dirs = generate_fibonacci_directions(STRANDS_PER_SPHERE, rng, min_y=-0.86)

        for n0 in root_dirs:
            # Find nearest clump guide in neighboring latitude bands
            bi = int(clamp((n0[1] + 1.0) * 0.5 * 8.0, 0.0, 7.0))
            best_dot = -2.0
            best_ci = 0
            for ci in bands[bi]:
                d = dot3(n0, clump_dirs[ci])
                if d > best_dot:
                    best_dot = d
                    best_ci = ci

            clump_n = clump_dirs[best_ci]
            clump_len_mul, clump_swirl_off, clump_phase = clump_meta[best_ci]

            # Build smooth combed tangent frame on sphere: downward gravity sweep + gentle crown swirl
            down = (0.0, -1.0, 0.0)
            proj_down = add3(down, mul3(n0, -dot3(down, n0)))
            if dot3(proj_down, proj_down) < 1e-6:
                proj_down = (1.0, 0.0, 0.0)
            tan_down = norm3(*proj_down)
            tan_side = norm3(*cross3(n0, tan_down))

            swirl = sp["swirl"] + clump_swirl_off * 0.35
            comb_dir = norm3(*add3(tan_down, mul3(tan_side, swirl)))
            side_dir = norm3(*cross3(n0, comb_dir))

            # Two-layer coat: 65% denser soft undercoat + 35% slightly longer outer guard hairs
            is_guard = rng.random() < 0.35
            base_len = rng.uniform(sp["len_min"], sp["len_max"]) * clump_len_mul
            length = base_len * (1.12 if is_guard else 0.82)

            # Root sits 3mm inside the core radius so zero skin seam is ever exposed
            root_r = SPHERE_RADIUS - 0.003
            p0 = (ox + n0[0] * root_r, oy + n0[1] * root_r, oz + n0[2] * root_r)

            # Clump tip target pulls strand tips subtly together into natural plush fur locks
            clump_tip_offset = add3(
                mul3(clump_n, SPHERE_RADIUS + length * sp["loft"] * 0.75),
                mul3(comb_dir, length * sp["droop"] * 0.85),
            )
            clump_tip_world = (ox + clump_tip_offset[0], oy + clump_tip_offset[1], oz + clump_tip_offset[2])

            # Per-strand organic frizz & wave
            frizz_x = rng.gauss(0.0, 0.14)
            frizz_y = rng.gauss(0.0, 0.14)
            wave_amp = sp["wave_amp"] * (1.15 if is_guard else 0.70)
            wave_phase = clump_phase + rng.uniform(-0.5, 0.5)

            rad0 = sp["rad_root"] * (0.92 if is_guard else 1.08) * rng.uniform(0.88, 1.12)
            rad1 = sp["rad_tip"] * (0.85 if is_guard else 1.05)

            # Material assignment (with patterned animal coat support!)
            mat_id = sp["mat_idx"]
            if sp["pattern"] == "leopard_rosette":
                if eval_leopard_spot(n0, rosettes, rng):
                    mat_id = 6  # SnowLeopardSpotFur
            elif sp["pattern"] == "fox_chest":
                # Soft feathered warm ivory underside / lower ruff accent on Red Fox
                chest_score = (-n0[1]) * 0.78 + n0[2] * 0.30 + rng.uniform(-0.12, 0.12)
                if chest_score > 0.48:
                    mat_id = 7  # RedFoxIvoryFur

            # Write 4 control points (u = 0, 1/3, 2/3, 1) with natural arch + droop + clump pull
            pts: list[tuple[float, float, float, float]] = []
            for k in range(POINTS_PER_STRAND):
                u = k / (POINTS_PER_STRAND - 1)
                # Arch outward smoothly near root, then bend along comb_dir with droop
                out_dist = length * (sp["loft"] * u * (1.0 - 0.32 * u))
                tang_dist = length * (sp["droop"] * (u * u * 0.85 + 0.15 * u))
                lateral = wave_amp * math.sin(u * 4.5 + wave_phase) * u + length * 0.12 * u * frizz_x
                loft_jit = length * 0.08 * u * frizz_y

                px = p0[0] + n0[0] * (out_dist + loft_jit) + comb_dir[0] * tang_dist + side_dir[0] * lateral
                py = p0[1] + n0[1] * (out_dist + loft_jit) + comb_dir[1] * tang_dist + side_dir[1] * lateral
                pz = p0[2] + n0[2] * (out_dist + loft_jit) + comb_dir[2] * tang_dist + side_dir[2] * lateral

                # Progressive tip clumping pull (stronger near tip, zero at root)
                pull = sp["clump_pull"] * (u * u) * (0.65 if is_guard else 1.0)
                if pull > 1e-4:
                    # Interpolate smoothly toward clump tip direction while keeping outside core sphere
                    tx = p0[0] + (clump_tip_world[0] - p0[0]) * u
                    ty = p0[1] + (clump_tip_world[1] - p0[1]) * u
                    tz = p0[2] + (clump_tip_world[2] - p0[2]) * u
                    px = px * (1.0 - pull) + tx * pull
                    py = py * (1.0 - pull) + ty * pull
                    pz = pz * (1.0 - pull) + tz * pull

                # Enforce strict non-penetration outside core sphere for k >= 1
                if k >= 1:
                    dx, dy, dz = px - ox, py - oy, pz - oz
                    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                    min_r = SPHERE_RADIUS + 0.002 * u
                    if dist < min_r and dist > 1e-6:
                        scale = min_r / dist
                        px = ox + dx * scale
                        py = oy + dy * scale
                        pz = oz + dz * scale

                # Smooth convex root-to-tip taper
                rad = rad0 * ((1.0 - u) ** 0.72) + rad1 * (u ** 0.72)
                pts.append((px, py, pz, rad))

            opacity = 0.96 if is_guard else 0.92
            records_bytes.extend(
                struct.pack("<IIffffII", strand_id, mat_id, opacity, n0[0], n0[1], n0[2], point_cursor, POINTS_PER_STRAND)
            )
            for px, py, pz, pr in pts:
                points_bytes.extend(struct.pack("<ffff", px, py, pz, pr))

            strand_id += 1
            point_cursor += POINTS_PER_STRAND
            total_strands += 1

    total_segments = point_cursor - total_strands
    assert total_segments <= 262144, f"Exceeded 262,144 default segment budget: {total_segments}"

    header = struct.pack("<IIII", MAGIC, VERSION, total_strands, point_cursor)
    mgrm_path = STRAND_DIR / "GroomFurLibrary.mgrm"
    mgrm_path.write_bytes(header + bytes(records_bytes) + bytes(points_bytes))

    manifest = {
        "version": 1,
        "materialRoot": "..",
        "materials": material_uris,
        "binaryData": "GroomFurLibrary.mgrm",
    }
    (STRAND_DIR / "GroomFurLibrary.strands.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {total_strands:,} fur strands ({total_segments:,} segments across 6 animal fur spheres) -> "
        f"{mgrm_path} ({mgrm_path.stat().st_size / (1024 * 1024):.2f} MiB)"
    )


if __name__ == "__main__":
    uris = write_fur_materials()
    build_gallery_glb_and_scene()
    build_gallery_fur_strands(uris)
