#!/usr/bin/env python3
"""
Generate Metallic's Groom Hair Material Library (6 physically distinct Chiang 2016 hair presets)
and a 3x2 LookDev showcase gallery (6 sculpted GroomHeadMannequin busts + 23,040 multi-material
real-time strands = 253,440 segments) under calibrated WhiteStudio02 HDRI + shared studio lights:
  0. Jet Black (Straight Silky)
  1. Chestnut Brown (Natural Wave)
  2. Golden Blonde (Airy Feathered Wave)
  3. Copper Auburn Red (Lush Curl)
  4. Silver White (Pearlescent Wave)
  5. Wet Dark Hair (Water-Weighted Slick Clumps)
"""

from __future__ import annotations

import json
import math
import random
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Tools"))
from BuildGroomLookDevScene import build_mannequin_bust, build_studio_plinth  # noqa: E402

MAT_DIR = REPO / "Asset" / "Materials" / "HairLibrary"
SCENE_DIR = REPO / "Asset" / "LookDev" / "GroomHairLibrary"
STRAND_DIR = REPO / "Asset" / "Strands"

MAGIC = 0x4D52474D  # "MGRM"
VERSION = 1

HAIR_ARCHETYPES = [
    {
        "filename": "JetBlackHair.material",
        "label": "JetBlack",
        "offset": (-1.65, 0.88, 0.0),
        "params": {
            "melanin": 0.90,
            "melaninRedness": 0.08,
            "longitudinalRoughness": 0.15,
            "azimuthalRoughness": 0.24,
            "hairIor": 1.55,
            "cuticleAngle": 2.0,
        },
        # Sleek straight curtain locks
        "style": {
            "wave_amp": (0.012, 0.024),
            "wave_freq": (1.4, 2.0),
            "clump_pull": 0.68,
            "flyaway_prob": 0.03,
            "frizz_amp": (0.0015, 0.004),
            "length": (0.98, 1.18),
            "radius": (0.0014, 0.0020),
            "opacity": (0.84, 0.96),
            "lateral": 0.22,
            "arch_lift": 0.055,
        },
    },
    {
        "filename": "ChestnutBrownHair.material",
        "label": "ChestnutBrown",
        "offset": (0.0, 0.88, 0.0),
        "params": {
            "melanin": 0.56,
            "melaninRedness": 0.34,
            "longitudinalRoughness": 0.24,
            "azimuthalRoughness": 0.34,
            "hairIor": 1.55,
            "cuticleAngle": 2.5,
        },
        # Classic medium S-wave
        "style": {
            "wave_amp": (0.038, 0.064),
            "wave_freq": (2.2, 3.0),
            "clump_pull": 0.62,
            "flyaway_prob": 0.05,
            "frizz_amp": (0.003, 0.009),
            "length": (0.96, 1.18),
            "radius": (0.0014, 0.0020),
            "opacity": (0.80, 0.95),
            "lateral": 0.27,
            "arch_lift": 0.065,
        },
    },
    {
        "filename": "GoldenBlondeHair.material",
        "label": "GoldenBlonde",
        "offset": (1.65, 0.88, 0.0),
        "params": {
            "melanin": 0.16,
            "melaninRedness": 0.22,
            "longitudinalRoughness": 0.22,
            "azimuthalRoughness": 0.32,
            "hairIor": 1.55,
            "cuticleAngle": 2.2,
        },
        # Airy, soft feathered blonde waves with delicate backlit halo
        "style": {
            "wave_amp": (0.044, 0.072),
            "wave_freq": (2.0, 2.8),
            "clump_pull": 0.52,
            "flyaway_prob": 0.07,
            "frizz_amp": (0.004, 0.011),
            "length": (0.98, 1.22),
            "radius": (0.0013, 0.0019),
            "opacity": (0.76, 0.92),
            "lateral": 0.30,
            "arch_lift": 0.072,
        },
    },
    {
        "filename": "CopperAuburnRedHair.material",
        "label": "CopperAuburnRed",
        "offset": (-1.65, -0.92, 0.0),
        "params": {
            "melanin": 0.34,
            "melaninRedness": 0.95,
            "longitudinalRoughness": 0.22,
            "azimuthalRoughness": 0.32,
            "hairIor": 1.55,
            "cuticleAngle": 2.5,
        },
        # Lush high-frequency auburn curls showcasing fiery TRT internal glint
        "style": {
            "wave_amp": (0.058, 0.090),
            "wave_freq": (3.2, 4.4),
            "clump_pull": 0.66,
            "flyaway_prob": 0.06,
            "frizz_amp": (0.004, 0.012),
            "length": (0.94, 1.16),
            "radius": (0.0015, 0.0021),
            "opacity": (0.82, 0.95),
            "lateral": 0.31,
            "arch_lift": 0.075,
        },
    },
    {
        "filename": "SilverWhiteHair.material",
        "label": "SilverWhite",
        "offset": (0.0, -0.92, 0.0),
        "params": {
            "melanin": 0.004,
            "melaninRedness": 0.0,
            "longitudinalRoughness": 0.26,
            "azimuthalRoughness": 0.36,
            "hairIor": 1.54,
            "cuticleAngle": 2.8,
        },
        # Refined smooth silver-white waves
        "style": {
            "wave_amp": (0.032, 0.054),
            "wave_freq": (1.8, 2.6),
            "clump_pull": 0.58,
            "flyaway_prob": 0.05,
            "frizz_amp": (0.003, 0.008),
            "length": (0.92, 1.12),
            "radius": (0.0015, 0.0021),
            "opacity": (0.82, 0.94),
            "lateral": 0.26,
            "arch_lift": 0.064,
        },
    },
    {
        "filename": "WetDarkHair.material",
        "label": "WetDark",
        "offset": (1.65, -0.92, 0.0),
        "params": {
            "melanin": 0.78,
            "melaninRedness": 0.25,
            "longitudinalRoughness": 0.07,
            "azimuthalRoughness": 0.16,
            "hairIor": 1.45,
            "cuticleAngle": 0.8,
        },
        # Heavy water-weighted tightly clumped slick wet locks (high clump pull, zero flyaways!)
        "style": {
            "wave_amp": (0.018, 0.032),
            "wave_freq": (1.8, 2.4),
            "clump_pull": 0.88,
            "flyaway_prob": 0.0,
            "frizz_amp": (0.0005, 0.0018),
            "length": (1.02, 1.22),
            "radius": (0.0016, 0.0023),
            "opacity": (0.90, 0.98),
            "lateral": 0.18,
            "arch_lift": 0.025,
        },
    },
]


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-8)))
    return t * t * (3.0 - 2.0 * t)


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
    print(f"Wrote {len(uris)} Chiang hair material presets -> {MAT_DIR}")
    return uris


def build_gallery_scene() -> None:
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    bust = build_mannequin_bust()
    plinth = build_studio_plinth()

    bin_data = bytearray()
    buffer_views = []
    accessors = []

    def append_bytes(raw: bytes, target: int | None = None) -> int:
        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        offset = len(bin_data)
        bin_data.extend(raw)
        bv: dict = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    def add_mesh(data, mat_index: int) -> dict:
        pos, nrm, uv, idx = data
        pos_raw = b"".join(struct.pack("<fff", *p) for p in pos)
        nrm_raw = b"".join(struct.pack("<fff", *n) for n in nrm)
        uv_raw = b"".join(struct.pack("<ff", *t) for t in uv)
        idx_raw = b"".join(struct.pack("<I", i) for i in idx)

        bv_pos = append_bytes(pos_raw, 34962)
        bv_nrm = append_bytes(nrm_raw, 34962)
        bv_uv = append_bytes(uv_raw, 34962)
        bv_idx = append_bytes(idx_raw, 34963)

        pmin = [min(p[c] for p in pos) for c in range(3)]
        pmax = [max(p[c] for p in pos) for c in range(3)]

        acc_pos = len(accessors)
        accessors.append({
            "bufferView": bv_pos, "componentType": 5126, "count": len(pos),
            "type": "VEC3", "min": pmin, "max": pmax,
        })
        acc_nrm = len(accessors)
        accessors.append({"bufferView": bv_nrm, "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        acc_uv = len(accessors)
        accessors.append({"bufferView": bv_uv, "componentType": 5126, "count": len(uv), "type": "VEC2"})
        acc_idx = len(accessors)
        accessors.append({"bufferView": bv_idx, "componentType": 5125, "count": len(idx), "type": "SCALAR"})
        return {
            "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv},
            "indices": acc_idx,
            "material": mat_index,
        }

    prim_bust = add_mesh(bust, 0)
    prim_plinth = add_mesh(plinth, 1)

    bin_name = "GroomHairLibrary.bin"
    (SCENE_DIR / bin_name).write_bytes(bytes(bin_data))

    nodes = []
    root_indices = []
    for idx, entry in enumerate(HAIR_ARCHETYPES):
        ox, oy, oz = entry["offset"]
        label = entry["label"]
        bust_node_idx = len(nodes)
        nodes.append({"name": f"Bust_{idx}_{label}", "mesh": 0, "translation": [ox, oy, oz]})
        root_indices.append(bust_node_idx)
        plinth_node_idx = len(nodes)
        nodes.append({"name": f"Plinth_{idx}_{label}", "mesh": 1, "translation": [ox, oy, oz]})
        root_indices.append(plinth_node_idx)

    gltf = {
        "asset": {"version": "2.0", "generator": "Metallic BuildGroomHairLibrary.py"},
        "scene": 0,
        "scenes": [{"name": "GroomHairLibraryGallery", "nodes": root_indices}],
        "nodes": nodes,
        "meshes": [
            {"name": "MannequinHeadBust", "primitives": [prim_bust]},
            {"name": "MannequinPlinth", "primitives": [prim_plinth]},
        ],
        "materials": [
            {
                "name": "LookDevStudioClay",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.58, 0.44, 0.36, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.46,
                },
            },
            {
                "name": "LookDevPlinthDark",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.065, 0.068, 0.074, 1.0],
                    "metallicFactor": 0.25,
                    "roughnessFactor": 0.34,
                },
            },
        ],
        "buffers": [{"uri": bin_name, "byteLength": len(bin_data)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    (SCENE_DIR / "GroomHairLibrary.gltf").write_text(json.dumps(gltf, indent=2) + "\n", encoding="utf-8")

    def norm3(x: float, y: float, z: float) -> list[float]:
        l = math.sqrt(x * x + y * y + z * z)
        return [round(x / l, 5), round(y / l, 5), round(z / l, 5)]

    scene_doc = {
        "version": 3,
        "source": "GroomHairLibrary.gltf",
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
                        "intensity": 14.0,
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
                        "position": [2.4, 2.6, 3.6],
                        "direction": norm3(-2.4, -2.4, -3.6),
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
    print(f"Generated 6-bust gallery scene -> {SCENE_DIR}")


def build_gallery_strands(material_uris: list[str]) -> None:
    STRAND_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261207)

    # 6 busts x 48 clumps x 80 strands x 12 points (11 segments) = 23,040 strands / 253,440 segments (< 262,144 cap!)
    num_clumps = 48
    strands_per_clump = 80
    points_per_strand = 12

    head_cy = 0.24
    head_rx, head_ry, head_rz = 0.34, 0.38, 0.36

    records_bytes = bytearray()
    points_bytes = bytearray()
    strand_id = 20000
    point_cursor = 0

    for mat_idx, entry in enumerate(HAIR_ARCHETYPES):
        ox, oy, oz = entry["offset"]
        st_cfg = entry["style"]

        clumps = []
        for ci in range(num_clumps):
            frac = (ci + 0.5) / num_clumps
            theta = ci * 2.399963229728653 + mat_idx * 0.41
            sin_t = math.sin(theta)
            front_factor = max(0.0, sin_t)
            back_factor = max(0.0, -sin_t)
            phi_max = 1.14 - 0.30 * (front_factor ** 1.4) + 0.32 * (back_factor ** 1.2)
            phi = 0.04 + (phi_max - 0.04) * math.sqrt(frac)

            sin_p, cos_p = math.sin(phi), math.cos(phi)
            rx = head_rx * sin_p * math.cos(theta)
            ry = head_cy + head_ry * cos_p
            rz = head_rz * sin_p * math.sin(theta)

            side = 1.0 if rx >= 0.0 else -1.0
            part_push = 0.036 * side * math.exp(-(rx / 0.14) ** 2) * (front_factor * smoothstep(0.28, 0.80, phi))
            rx += part_push

            wfreq = rng.uniform(*st_cfg["wave_freq"])
            wphase = theta * 1.4 + phi * 2.1 + rng.uniform(-0.35, 0.35)
            wamp = rng.uniform(*st_cfg["wave_amp"])
            clen = rng.uniform(*st_cfg["length"]) - 0.10 * front_factor
            clumps.append((rx, ry, rz, side, theta, phi, wfreq, wphase, wamp, clen))

        for cx, cy, cz, side, theta, phi, wfreq, wphase, wamp, clen in clumps:
            radial_x = cx / head_rx
            radial_y = (cy - head_cy) / head_ry
            radial_z = cz / head_rz
            rlen = math.sqrt(radial_x * radial_x + radial_y * radial_y + radial_z * radial_z)
            snx, sny, snz = radial_x / rlen, radial_y / rlen, radial_z / rlen

            out_x = math.cos(theta) * 0.72 + side * 0.45
            out_z = math.sin(theta) * 0.85
            olen = math.hypot(out_x, out_z)
            out_x, out_z = (out_x / olen, out_z / olen) if olen > 1e-6 else (side, 0.0)

            for _ in range(strands_per_clump):
                r_disc = math.sqrt(rng.random()) * 0.052
                a_disc = rng.uniform(0.0, 2.0 * math.pi)
                dx_disc = math.cos(a_disc) * r_disc
                dz_disc = math.sin(a_disc) * r_disc

                is_flyaway = rng.random() < st_cfg["flyaway_prob"]
                fly_scale = rng.uniform(1.6, 2.6) if is_flyaway else 1.0
                frizz_freq = rng.uniform(8.0, 14.0)
                frizz_phase = rng.uniform(0.0, 6.283185)
                frizz_amp = rng.uniform(*st_cfg["frizz_amp"]) * fly_scale
                strand_len = clen * rng.uniform(0.88, 1.06)

                root_r = rng.uniform(*st_cfg["radius"])
                tip_r = root_r * 0.28
                opacity = rng.uniform(*st_cfg["opacity"]) if not is_flyaway else rng.uniform(0.45, 0.70)

                nx, ny, nz = snx, max(sny * 0.35, 0.1), snz + 0.35
                nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
                nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

                records_bytes.extend(
                    struct.pack(
                        "<IIffffII",
                        strand_id,
                        mat_idx,
                        opacity,
                        nx,
                        ny,
                        nz,
                        point_cursor,
                        points_per_strand,
                    )
                )
                strand_id += 1
                point_cursor += points_per_strand

                start_x = cx + dx_disc * 0.85
                start_z = cz + dz_disc * 0.85
                h_rad_sq = (start_x / head_rx) ** 2 + (start_z / head_rz) ** 2
                start_y = head_cy + head_ry * math.sqrt(max(0.02, 1.0 - min(h_rad_sq, 0.98)))

                for pi in range(points_per_strand):
                    t = pi / (points_per_strand - 1)
                    arch_lift = st_cfg["arch_lift"] * math.sin(min(t * 2.6, 1.0) * math.pi) * (1.0 - t)
                    lateral_flow = st_cfg["lateral"] * (1.0 - math.exp(-3.2 * t)) + 0.14 * (t ** 1.4)
                    wave = wamp * math.sin(t * wfreq * math.pi + wphase) * (t ** 1.15)
                    wave_z = wamp * 0.72 * math.cos(t * wfreq * math.pi * 0.9 + wphase) * (t ** 1.15)

                    gx = start_x + out_x * lateral_flow + wave * side
                    gy = start_y + arch_lift - strand_len * (t ** 1.12)
                    gz = start_z + out_z * lateral_flow + wave_z

                    # Head collision
                    dx_h = gx / (head_rx + 0.025)
                    dy_h = (gy - head_cy) / (head_ry + 0.025)
                    dz_h = gz / (head_rz + 0.025)
                    d_ell = math.sqrt(dx_h * dx_h + dy_h * dy_h + dz_h * dz_h)
                    if d_ell < 1.0 and gy > head_cy - 0.36:
                        push = 1.0 / max(d_ell, 1e-4)
                        gx = dx_h * push * (head_rx + 0.025)
                        gy = head_cy + dy_h * push * (head_ry + 0.025)
                        gz = dz_h * push * (head_rz + 0.025)

                    # Front face corridor
                    if gz > 0.12 and -0.22 < gy < 0.36:
                        face_r = 0.215 if gy > 0.02 else 0.175
                        if abs(gx) < face_r:
                            gx = side * (face_r + (face_r - abs(gx)) * 0.20)

                    # Neck & shoulder drape collision
                    if gy < -0.14:
                        dnx = gx / 0.175
                        dnz = (gz + 0.04) / 0.185
                        d_neck = math.hypot(dnx, dnz)
                        if gy > -0.44 and d_neck < 1.0:
                            np_val = 1.0 / max(d_neck, 1e-4)
                            gx = dnx * np_val * 0.175
                            gz = -0.04 + dnz * np_val * 0.185
                        dsx = gx / 0.625
                        dsy = (gy + 0.60) / 0.245
                        dsz = (gz + 0.02) / 0.295
                        d_sh = math.sqrt(dsx * dsx + dsy * dsy + dsz * dsz)
                        if d_sh < 1.0:
                            sp_val = 1.0 / max(d_sh, 1e-4)
                            gx = dsx * sp_val * 0.625
                            gy = -0.60 + dsy * sp_val * 0.245
                            gz = -0.02 + dsz * sp_val * 0.295

                    clump_pull = 1.0 - st_cfg["clump_pull"] * math.sin(min(t * 1.15, 1.0) * math.pi * 0.80)
                    twist_ang = a_disc + t * 2.2
                    tx_off = (math.cos(twist_ang) * r_disc * clump_pull - dx_disc * 0.85) * min(t * 3.0, 1.0) * fly_scale
                    tz_off = (math.sin(twist_ang) * r_disc * clump_pull - dz_disc * 0.85) * min(t * 3.0, 1.0) * fly_scale
                    fx = math.sin(t * frizz_freq + frizz_phase) * frizz_amp * t
                    fz = math.cos(t * frizz_freq * 1.13 + frizz_phase) * frizz_amp * t

                    px = ox + gx + tx_off + fx
                    py = oy + gy
                    pz = oz + gz + tz_off + fz
                    rad = root_r * (1.0 - t) + tip_r * t
                    points_bytes.extend(struct.pack("<ffff", px, py, pz, rad))

    total_strands = len(HAIR_ARCHETYPES) * num_clumps * strands_per_clump
    total_points = total_strands * points_per_strand
    total_segments = total_strands * (points_per_strand - 1)
    assert total_segments <= 262144, f"Exceeded kMaxStrandSegments: {total_segments}"

    header = struct.pack("<IIII", MAGIC, VERSION, total_strands, total_points)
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
        f"Wrote {total_strands:,} strands ({total_segments:,} segments across 6 Chiang archetypes) -> "
        f"{bin_path} ({bin_path.stat().st_size / (1024 * 1024):.2f} MiB)"
    )


if __name__ == "__main__":
    uris = write_hair_materials()
    build_gallery_scene()
    build_gallery_strands(uris)
