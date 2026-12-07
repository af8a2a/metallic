#!/usr/bin/env python3
"""
Generate Metallic's Groom Hair Material Library (6 physically distinct Chiang 2016 hair presets)
and a 3x2 LookDev showcase gallery instancing the sculpted BisquePortrait bust (with porcelain eyes,
hazel irises, and stoneware foot) and ChestnutLob groom (with real eyelashes) across 6 archetypes:
  0. Jet Black
  1. Chestnut Brown
  2. Golden Blonde
  3. Copper Auburn Red
  4. Silver White
  5. Wet Dark Hair
"""

from __future__ import annotations

import copy
import json
import math
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CANDIDATE_DIR = REPO / "Asset" / "LookDev" / "GroomShowcase" / "Candidates" / "ChestnutLob"
MAT_DIR = REPO / "Asset" / "Materials" / "HairLibrary"
SCENE_DIR = REPO / "Asset" / "LookDev" / "GroomHairLibrary"
STRAND_DIR = REPO / "Asset" / "Strands"

MAGIC = 0x4D52474D  # "MGRM"
VERSION = 1

HAIR_ARCHETYPES = [
    {
        "filename": "JetBlackHair.material",
        "label": "JetBlack",
        "offset": (-1.50, 0.78, 0.0),
        "params": {
            "melanin": 0.90,
            "melaninRedness": 0.08,
            "longitudinalRoughness": 0.15,
            "azimuthalRoughness": 0.24,
            "hairIor": 1.55,
            "cuticleAngle": 2.0,
        },
        "radius_scale": 1.24,
    },
    {
        "filename": "ChestnutBrownHair.material",
        "label": "ChestnutBrown",
        "offset": (0.0, 0.78, 0.0),
        "params": {
            "melanin": 0.52,
            "melaninRedness": 0.34,
            "longitudinalRoughness": 0.24,
            "azimuthalRoughness": 0.32,
            "hairIor": 1.55,
            "cuticleAngle": 2.5,
        },
        "radius_scale": 1.24,
    },
    {
        "filename": "GoldenBlondeHair.material",
        "label": "GoldenBlonde",
        "offset": (1.50, 0.78, 0.0),
        "params": {
            "melanin": 0.16,
            "melaninRedness": 0.22,
            "longitudinalRoughness": 0.22,
            "azimuthalRoughness": 0.32,
            "hairIor": 1.55,
            "cuticleAngle": 2.2,
        },
        "radius_scale": 1.24,
    },
    {
        "filename": "CopperAuburnRedHair.material",
        "label": "CopperAuburnRed",
        "offset": (-1.50, -0.82, 0.0),
        "params": {
            "melanin": 0.34,
            "melaninRedness": 0.95,
            "longitudinalRoughness": 0.22,
            "azimuthalRoughness": 0.32,
            "hairIor": 1.55,
            "cuticleAngle": 2.5,
        },
        "radius_scale": 1.26,
    },
    {
        "filename": "SilverWhiteHair.material",
        "label": "SilverWhite",
        "offset": (0.0, -0.82, 0.0),
        "params": {
            "melanin": 0.004,
            "melaninRedness": 0.0,
            "longitudinalRoughness": 0.26,
            "azimuthalRoughness": 0.36,
            "hairIor": 1.54,
            "cuticleAngle": 2.8,
        },
        "radius_scale": 1.26,
    },
    {
        "filename": "WetDarkHair.material",
        "label": "WetDark",
        "offset": (1.50, -0.82, 0.0),
        "params": {
            "melanin": 0.78,
            "melaninRedness": 0.25,
            "longitudinalRoughness": 0.07,
            "azimuthalRoughness": 0.16,
            "hairIor": 1.45,
            "cuticleAngle": 0.8,
        },
        "radius_scale": 1.32,
    },
]


def write_hair_materials() -> list[str]:
    MAT_DIR.mkdir(parents=True, exist_ok=True)
    uris = []
    for entry in HAIR_ARCHETYPES:
        doc = {
            "type": "Metallic.MaterialInstance",
            "version": 1,
            "definitionVersion": 1,
            "definition": "asset://Materials/RTXCRChiang.materialdef",
            "parameters": entry["params"],
        }
        (MAT_DIR / entry["filename"]).write_text(json.dumps(doc, indent=4) + "\n", encoding="utf-8")
        uris.append(f"asset://Materials/HairLibrary/{entry['filename']}")
    # Material index 6: real dark eyelashes shared across all 6 BisquePortrait busts
    uris.append("asset://LookDev/GroomShowcase/Candidates/ChestnutLob/LashFiber.material")
    print(f"Wrote {len(HAIR_ARCHETYPES)} Chiang hair material presets -> {MAT_DIR}")
    return uris


def build_gallery_glb_and_scene() -> None:
    """
    Create GroomHairLibrary.glb by instancing BisquePortrait.glb's 6 scene nodes under 6
    translated parent nodes (zero mesh or texture duplication!), and author the matching
    GroomHairLibrary.metallic_scene.json.
    """
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    src_glb = (CANDIDATE_DIR / "BisquePortrait.glb").read_bytes()
    magic, version, total_len = struct.unpack_from("<III", src_glb, 0)
    assert magic == 0x46546C67 and version == 2, "Expected valid glTF 2.0 GLB"

    json_len, json_type = struct.unpack_from("<II", src_glb, 12)
    assert json_type == 0x4E4F534A
    json_start = 20
    json_end = json_start + json_len
    doc = json.loads(src_glb[json_start:json_end].decode("utf-8"))

    bin_header_off = json_end
    bin_len, bin_type = struct.unpack_from("<II", src_glb, bin_header_off)
    assert bin_type == 0x004E4942
    bin_chunk = src_glb[bin_header_off + 8 : bin_header_off + 8 + bin_len]

    template_nodes = doc["nodes"]
    template_roots = doc["scenes"][doc.get("scene", 0)]["nodes"]

    new_nodes: list[dict] = []
    new_roots: list[int] = []
    for idx, entry in enumerate(HAIR_ARCHETYPES):
        label = entry["label"]
        ox, oy, oz = entry["offset"]
        base_idx = len(new_nodes)
        for node in template_nodes:
            cloned = copy.deepcopy(node)
            if "children" in cloned:
                cloned["children"] = [c + base_idx for c in cloned["children"]]
            new_nodes.append(cloned)
        parent_idx = len(new_nodes)
        new_nodes.append({
            "name": f"Portrait_{idx}_{label}",
            "translation": [ox, oy, oz],
            "children": [r + base_idx for r in template_roots],
        })
        new_roots.append(parent_idx)

    doc["nodes"] = new_nodes
    doc["scenes"] = [{"name": "GroomHairLibraryGallery", "nodes": new_roots}]
    doc["scene"] = 0

    new_json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(new_json_bytes) % 4 != 0:
        new_json_bytes += b" "

    padded_bin = bytearray(bin_chunk)
    while len(padded_bin) % 4 != 0:
        padded_bin.append(0)

    out_total_len = 12 + 8 + len(new_json_bytes) + 8 + len(padded_bin)
    out_glb = bytearray()
    out_glb.extend(struct.pack("<III", 0x46546C67, 2, out_total_len))
    out_glb.extend(struct.pack("<II", len(new_json_bytes), 0x4E4F534A))
    out_glb.extend(new_json_bytes)
    out_glb.extend(struct.pack("<II", len(padded_bin), 0x004E4942))
    out_glb.extend(padded_bin)

    out_glb_path = SCENE_DIR / "GroomHairLibrary.glb"
    out_glb_path.write_bytes(bytes(out_glb))

    def norm3(x: float, y: float, z: float) -> list[float]:
        l = math.sqrt(x * x + y * y + z * z)
        return [round(x / l, 5), round(y / l, 5), round(z / l, 5)]

    scene_doc = {
        "version": 3,
        "source": "GroomHairLibrary.glb",
        "sceneIndex": 0,
        "nodes": [],
        "materials": [],
        "world": {
            "environment": {
                "enabled": True,
                "path": "../WhiteStudio02/white_studio_02_4k.exr",
                "colorSpace": "lin_rec709",
                "intensity": 0.924192,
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
                        "name": "Warm Gallery Rim Spot",
                        "position": [2.2, 2.4, -3.2],
                        "direction": norm3(-2.2, -2.3, 3.2),
                        "color": [1.0, 0.88, 0.72],
                        "intensity": 12.0,
                        "intensityUnit": "candela",
                        "range": 16.0,
                        "innerConeAngle": 0.55,
                        "outerConeAngle": 1.05,
                        "enabled": True,
                    }
                ],
                "rectLights": [
                    {
                        "name": "Studio Wide Key Softbox",
                        "position": [2.4, 2.5, 3.6],
                        "direction": norm3(-2.4, -2.3, -3.6),
                        "color": [1.0, 0.97, 0.93],
                        "width": 3.4,
                        "height": 1.9,
                        "luminance": 2.1,
                        "range": 18.0,
                        "enabled": True,
                    },
                    {
                        "name": "Studio Wide Cool Rim Softbox",
                        "position": [-2.6, 2.0, -3.4],
                        "direction": norm3(2.6, -1.9, 3.4),
                        "color": [0.84, 0.93, 1.0],
                        "width": 3.2,
                        "height": 1.7,
                        "luminance": 1.9,
                        "range": 18.0,
                        "enabled": True,
                    },
                ],
            },
        },
    }
    (SCENE_DIR / "GroomHairLibrary.metallic_scene.json").write_text(
        json.dumps(scene_doc, indent=4) + "\n", encoding="utf-8"
    )
    print(f"Generated 6-portrait GroomHairLibrary.glb ({len(out_glb) / (1024 * 1024):.2f} MiB) -> {SCENE_DIR}")


def resample_polyline(pts: list[tuple[float, float, float, float]], target_count: int) -> list[tuple[float, float, float, float]]:
    if len(pts) <= target_count:
        return pts
    out = []
    last = len(pts) - 1
    for i in range(target_count):
        f = (i * last) / (target_count - 1)
        i0 = int(math.floor(f))
        i1 = min(i0 + 1, last)
        a = f - i0
        p0, p1 = pts[i0], pts[i1]
        out.append((
            p0[0] + (p1[0] - p0[0]) * a,
            p0[1] + (p1[1] - p0[1]) * a,
            p0[2] + (p1[2] - p0[2]) * a,
            p0[3] + (p1[3] - p0[3]) * a,
        ))
    return out


def build_gallery_strands(material_uris: list[str]) -> None:
    """
    Build GroomHairLibrary.strands.bin by instancing ChestnutLob.mgrm across all 6 BisquePortrait
    busts: keeping 100% of eyelashes (material 6) and evenly subsampling + resampling hair strands
    to ~4,800 full-length strands per portrait (~239K total segments < 262,144 kMaxStrandSegments).
    """
    STRAND_DIR.mkdir(parents=True, exist_ok=True)
    raw = (CANDIDATE_DIR / "ChestnutLob.mgrm").read_bytes()
    magic, ver, nstrands, npts = struct.unpack_from("<IIII", raw, 0)
    assert magic == MAGIC and ver == VERSION

    rec_off = 16
    pts_off = 16 + nstrands * 32

    lash_strands = []
    hair_strands = []
    for i in range(nstrands):
        sid, mat, op, nx, ny, nz, first, cnt = struct.unpack_from("<IIffffII", raw, rec_off + i * 32)
        pts = [struct.unpack_from("<ffff", raw, pts_off + (first + k) * 16) for k in range(cnt)]
        if mat == 3:
            lash_strands.append((op, nx, ny, nz, pts))
        else:
            hair_strands.append((op, nx, ny, nz, pts))

    # Evenly keep ~4,750 hair strands per portrait resampled to 9 points (8 segments/strand)
    target_hair_per_bust = 4750
    target_hair_pts = 9
    step = len(hair_strands) / target_hair_per_bust
    selected_hair = []
    for k in range(target_hair_per_bust):
        idx = min(int(k * step), len(hair_strands) - 1)
        op, nx, ny, nz, pts = hair_strands[idx]
        selected_hair.append((op, nx, ny, nz, resample_polyline(pts, target_hair_pts)))

    records_bytes = bytearray()
    points_bytes = bytearray()
    strand_id = 30000
    point_cursor = 0
    total_strands = 0

    for bust_idx, entry in enumerate(HAIR_ARCHETYPES):
        ox, oy, oz = entry["offset"]
        rscale = entry["radius_scale"]

        # 1. Hair strands mapped to bust archetype material (0..5)
        for op, nx, ny, nz, pts in selected_hair:
            records_bytes.extend(
                struct.pack("<IIffffII", strand_id, bust_idx, op, nx, ny, nz, point_cursor, len(pts))
            )
            for x, y, z, r in pts:
                points_bytes.extend(struct.pack("<ffff", ox + x, oy + y, oz + z, r * rscale))
            strand_id += 1
            point_cursor += len(pts)
            total_strands += 1

        # 2. All real eyelashes mapped to LashFiber (material 6)
        for op, nx, ny, nz, pts in lash_strands:
            records_bytes.extend(
                struct.pack("<IIffffII", strand_id, 6, op, nx, ny, nz, point_cursor, len(pts))
            )
            for x, y, z, r in pts:
                points_bytes.extend(struct.pack("<ffff", ox + x, oy + y, oz + z, r))
            strand_id += 1
            point_cursor += len(pts)
            total_strands += 1

    total_segments = point_cursor - total_strands
    assert total_segments <= 262144, f"Exceeded kMaxStrandSegments: {total_segments}"

    header = struct.pack("<IIII", MAGIC, VERSION, total_strands, point_cursor)
    bin_path = STRAND_DIR / "GroomHairLibrary.strands.bin"
    bin_path.write_bytes(header + bytes(records_bytes) + bytes(points_bytes))

    manifest = {
        "version": 1,
        "materialRoot": "..",
        "materials": material_uris,
        "binaryData": "GroomHairLibrary.strands.bin",
    }
    (STRAND_DIR / "GroomHairLibrary.strands.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {total_strands:,} strands ({total_segments:,} segments across 6 BisquePortrait busts + eyelashes) -> "
        f"{bin_path} ({bin_path.stat().st_size / (1024 * 1024):.2f} MiB)"
    )


if __name__ == "__main__":
    uris = write_hair_materials()
    build_gallery_glb_and_scene()
    build_gallery_strands(uris)
