#!/usr/bin/env python3
"""
Generate a sculpted LookDev Head, Neck & Shoulders Mannequin bust (GroomHeadMannequin.gltf + .bin)
and matching Metallic LookDev scene (GroomLookDev.metallic_scene.json) aligned to sub-millimeter
precision with Asset/Strands/RealtimeGroom.strands.bin for opaque depth occlusion and shared
real-time studio lighting (HDRI + Rect softboxes + Spot accent).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "Asset" / "LookDev" / "GroomShowcase"


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-8)))
    return t * t * (3.0 - 2.0 * t)


def gauss(x: float, mu: float, sigma: float) -> float:
    d = (x - mu) / max(sigma, 1e-6)
    return math.exp(-0.5 * d * d)


def eval_bust_point(v: float, u: float) -> tuple[float, float, float]:
    """
    Evaluate sculpted LookDev mannequin bust surface.
    v in [0, 1]: 0 = crown top (y = +0.614), 1 = lower torso hem (y = -0.78).
    u in [0, 1]: azimuth angle theta = u * 2*pi, where theta = pi/2 is +Z (front face).
    Cranium matches RealtimeGroom scalp center (0, 0.24, 0) inset by ~6mm so hair roots
    seat cleanly into the scalp without gap or Z-fighting.
    """
    theta = u * 2.0 * math.pi
    ct = math.cos(theta)
    st = math.sin(theta)  # +1 = front (+Z), -1 = back (-Z), 0 = left/right (+/-X)

    # Piecewise vertical parameterization with dense rings over face/jaw/neck
    # v in [0.00, 0.36]: upper cranium dome -> brow/temples (y: +0.614 -> +0.24)
    # v in [0.36, 0.64]: face / cheekbones / jaw / chin (y: +0.24 -> -0.18)
    # v in [0.64, 0.78]: neck column & trapezius transition (y: -0.18 -> -0.42)
    # v in [0.78, 1.00]: shoulders & museum bust torso (y: -0.42 -> -0.78)
    head_cy = 0.24
    cranium_rx, cranium_ry, cranium_rz = 0.333, 0.373, 0.353

    if v <= 0.36:
        phi = (v / 0.36) * (0.5 * math.pi)
        sp = math.sin(phi)
        cp = math.cos(phi)
        y = head_cy + cranium_ry * cp
        rx = cranium_rx * sp
        rz = cranium_rz * sp
        z_center = 0.0
    elif v <= 0.64:
        t = (v - 0.36) / 0.28  # 0 at equator (y=0.24), 1 at chin/under-jaw (y=-0.18)
        y = head_cy - 0.42 * t
        # Oval egg-shaped lower head tapering smoothly into jaw and chin
        taper_x = math.cos(t * 0.5 * math.pi * 0.84) ** 0.72
        rx = cranium_rx * (0.26 + 0.74 * taper_x)
        # Back of skull curves inward earlier toward occipital nape, front extends to jaw/chin
        back_taper = math.cos(t * 0.5 * math.pi * 0.96) ** 0.85
        front_taper = math.cos(t * 0.5 * math.pi * 0.74) ** 0.62
        front_blend = smoothstep(-0.25, 0.35, st)
        rz = cranium_rz * (0.24 + 0.76 * (back_taper * (1.0 - front_blend) + front_blend * front_taper))
        # Subtle chin forward shift & under-jaw tuck at bottom
        chin_tuck = smoothstep(0.76, 1.0, t)
        rx = rx * (1.0 - chin_tuck) + 0.134 * chin_tuck
        rz = rz * (1.0 - chin_tuck) + 0.142 * chin_tuck
        z_center = -0.045 * chin_tuck
    elif v <= 0.78:
        t = (v - 0.64) / 0.14  # y: -0.18 -> -0.42
        y = -0.18 - 0.24 * t
        # Sleek anatomical neck flaring into trapezius at base
        flare = smoothstep(0.50, 1.0, t)
        rx = 0.134 + 0.155 * (flare ** 1.55)
        rz = 0.142 + 0.056 * (flare ** 1.45)
        z_center = -0.045 + 0.015 * t
    else:
        t = (v - 0.78) / 0.22  # y: -0.42 -> -0.78
        y = -0.42 - 0.36 * t
        # Broad sculpted shoulders tapering smoothly into a classic museum LookDev bust
        shoulder_arc = smoothstep(0.0, 0.38, t)
        hem_taper = smoothstep(0.52, 1.0, t)
        rx = (0.289 + 0.310 * shoulder_arc) * (1.0 - 0.38 * hem_taper)
        rz = (0.198 + 0.072 * shoulder_arc) * (1.0 - 0.24 * hem_taper)
        z_center = -0.030 + 0.020 * shoulder_arc

    x = rx * ct
    z = z_center + rz * st

    # Sculpted classical studio-mannequin facial & anatomical reliefs (smooth C^inf Gaussians)
    if v > 0.22 and v < 0.70:
        front_mask = smoothstep(0.08, 0.68, st)

        # 1. Subtle brow ridge (sits strictly around y = 0.235)
        brow = 0.013 * gauss(y, 0.235, 0.026) * gauss(abs(x), 0.088, 0.085) * front_mask
        # 2. Soft classical eye-socket recesses
        eye_socket = -0.020 * gauss(y, 0.175, 0.030) * gauss(abs(x), 0.104, 0.040) * front_mask
        # 3. Sculpted nose bridge & tip (strictly bounded between y = 0.055 and y = 0.230!)
        nose_band = smoothstep(0.050, 0.105, y) * (1.0 - smoothstep(0.185, 0.240, y))
        nose_bridge = 0.058 * gauss(x, 0.0, 0.027) * nose_band * front_mask
        nose_tip = 0.034 * gauss(x, 0.0, 0.025) * gauss(y, 0.088, 0.022) * front_mask
        # 4. Soft cheekbones (zygomatic arch)
        cheek = 0.016 * gauss(y, 0.105, 0.045) * gauss(abs(x), 0.158, 0.054) * smoothstep(-0.1, 0.5, st)
        # 5. Subtle upper/lower lip plane & chin prominence
        lips = 0.014 * gauss(x, 0.0, 0.054) * gauss(y, -0.018, 0.020) * front_mask
        chin = 0.020 * gauss(x, 0.0, 0.048) * gauss(y, -0.118, 0.032) * front_mask

        z += brow + eye_socket + nose_bridge + nose_tip + cheek * 0.65 + lips + chin
        x += (1.0 if x >= 0.0 else -1.0) * cheek * 0.50

        # 6. Subtle sculpted ear contours on left/right sides (y ~ 0.14, z ~ -0.02)
        side_mask = smoothstep(0.84, 0.98, abs(ct))
        ear = 0.022 * gauss(y, 0.135, 0.046) * gauss(z, -0.025, 0.034) * side_mask
        x += (1.0 if ct >= 0.0 else -1.0) * ear

    # Clavicle & shoulder contour relief
    if v >= 0.72:
        clav = 0.014 * gauss(y, -0.455, 0.030) * gauss(abs(x), 0.22, 0.12) * smoothstep(0.1, 0.7, st)
        z += clav

    return x, y, z


def build_mesh_arrays(
    positions: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    indices: list[int],
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], list[int]]:
    """Compute smooth area-weighted vertex normals."""
    nverts = len(positions)
    nx = [0.0] * nverts
    ny = [0.0] * nverts
    nz = [0.0] * nverts

    for i in range(0, len(indices), 3):
        i0, i1, i2 = indices[i], indices[i + 1], indices[i + 2]
        p0, p1, p2 = positions[i0], positions[i1], positions[i2]
        e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        for idx in (i0, i1, i2):
            nx[idx] += cx
            ny[idx] += cy
            nz[idx] += cz

    normals = []
    for i in range(nverts):
        l = math.sqrt(nx[i] * nx[i] + ny[i] * ny[i] + nz[i] * nz[i])
        if l > 1e-12:
            normals.append((nx[i] / l, ny[i] / l, nz[i] / l))
        else:
            normals.append((0.0, 1.0, 0.0))
    return positions, normals, uvs, indices


def build_mannequin_bust() -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], list[int]]:
    rings = 96
    slices = 128
    positions: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    indices: list[int] = []

    # Top crown cap pole
    top_p = eval_bust_point(0.0, 0.0)
    positions.append(top_p)
    uvs.append((0.5, 0.0))

    # Intermediate rings (v from 1/rings to 1.0)
    for r in range(1, rings + 1):
        v = r / rings
        for s in range(slices + 1):
            u = s / slices
            positions.append(eval_bust_point(v, u))
            uvs.append((u, v))

    # Bottom flat closing cap center at y = -0.78
    bottom_idx = len(positions)
    positions.append((0.0, -0.78, -0.01))
    uvs.append((0.5, 1.0))

    stride = slices + 1
    # Crown fan (outward CCW from above: top -> ring1[s+1] -> ring1[s])
    for s in range(slices):
        v1 = 1 + s
        v2 = 1 + s + 1
        indices.extend([0, v2, v1])

    # Side quads (CCW outward)
    for r in range(1, rings):
        row0 = 1 + (r - 1) * stride
        row1 = 1 + r * stride
        for s in range(slices):
            a = row0 + s
            b = row0 + s + 1
            c = row1 + s
            d = row1 + s + 1
            indices.extend([a, b, d, a, d, c])

    # Bottom cap fan (outward normal -Y)
    last_row = 1 + (rings - 1) * stride
    for s in range(slices):
        a = last_row + s
        b = last_row + s + 1
        indices.extend([bottom_idx, a, b])

    positions, normals, uvs, indices = build_mesh_arrays(positions, uvs, indices)

    # Seam-weld normals along u=0 and u=1 so there is zero vertical shading seam
    for r in range(1, rings + 1):
        row = 1 + (r - 1) * stride
        n0 = normals[row]
        n1 = normals[row + slices]
        mx, my, mz = n0[0] + n1[0], n0[1] + n1[1], n0[2] + n1[2]
        ml = math.sqrt(mx * mx + my * my + mz * mz)
        if ml > 1e-12:
            avg = (mx / ml, my / ml, mz / ml)
            normals[row] = avg
            normals[row + slices] = avg
    normals[0] = (0.0, 1.0, 0.0)
    normals[bottom_idx] = (0.0, -1.0, 0.0)
    return positions, normals, uvs, indices


def build_studio_plinth() -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], list[int]]:
    """Sleek beveled cylindrical studio bust pedestal grounding the mannequin."""
    profile = [
        (-0.77, 0.25),
        (-0.785, 0.27),
        (-0.82, 0.275),
        (-0.85, 0.34),
        (-0.865, 0.365),
        (-0.92, 0.37),
        (-0.93, 0.355),
    ]
    slices = 72
    positions: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    indices: list[int] = []

    top_center = len(positions)
    positions.append((0.0, profile[0][0], -0.01))
    uvs.append((0.5, 0.0))

    ring_starts = []
    for ri, (py, rad) in enumerate(profile):
        ring_starts.append(len(positions))
        v = ri / max(len(profile) - 1, 1)
        for s in range(slices + 1):
            u = s / slices
            ang = u * 2.0 * math.pi
            positions.append((rad * math.cos(ang), py, -0.01 + rad * math.sin(ang)))
            uvs.append((u, v))

    bot_center = len(positions)
    positions.append((0.0, profile[-1][0], -0.01))
    uvs.append((0.5, 1.0))

    # Top cap
    r0 = ring_starts[0]
    for s in range(slices):
        indices.extend([top_center, r0 + s + 1, r0 + s])

    # Rings
    for ri in range(len(profile) - 1):
        a0 = ring_starts[ri]
        b0 = ring_starts[ri + 1]
        for s in range(slices):
            a, b = a0 + s, a0 + s + 1
            c, d = b0 + s, b0 + s + 1
            indices.extend([a, b, d, a, d, c])

    # Bottom cap
    rl = ring_starts[-1]
    for s in range(slices):
        indices.extend([bot_center, rl + s, rl + s + 1])

    positions, normals, uvs, indices = build_mesh_arrays(positions, uvs, indices)
    for start in ring_starts:
        n0, n1 = normals[start], normals[start + slices]
        mx, my, mz = n0[0] + n1[0], n0[1] + n1[1], n0[2] + n1[2]
        ml = math.sqrt(mx * mx + my * my + mz * mz)
        if ml > 1e-12:
            avg = (mx / ml, my / ml, mz / ml)
            normals[start] = avg
            normals[start + slices] = avg
    return positions, normals, uvs, indices


def pack_gltf_and_scene() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
        accessors.append({
            "bufferView": bv_nrm, "componentType": 5126, "count": len(nrm),
            "type": "VEC3",
        })
        acc_uv = len(accessors)
        accessors.append({
            "bufferView": bv_uv, "componentType": 5126, "count": len(uv),
            "type": "VEC2",
        })
        acc_idx = len(accessors)
        accessors.append({
            "bufferView": bv_idx, "componentType": 5125, "count": len(idx),
            "type": "SCALAR",
        })
        return {
            "attributes": {
                "POSITION": acc_pos,
                "NORMAL": acc_nrm,
                "TEXCOORD_0": acc_uv,
            },
            "indices": acc_idx,
            "material": mat_index,
        }

    prim_bust = add_mesh(bust, 0)
    prim_plinth = add_mesh(plinth, 1)

    bin_name = "GroomHeadMannequin.bin"
    (OUT_DIR / bin_name).write_bytes(bytes(bin_data))

    gltf = {
        "asset": {"version": "2.0", "generator": "Metallic BuildGroomLookDevScene.py"},
        "scene": 0,
        "scenes": [{"name": "GroomHeadLookDev", "nodes": [0, 1]}],
        "nodes": [
            {"name": "MannequinHeadBust", "mesh": 0},
            {"name": "MannequinPlinth", "mesh": 1},
        ],
        "meshes": [
            {"name": "MannequinHeadBust", "primitives": [prim_bust]},
            {"name": "MannequinPlinth", "primitives": [prim_plinth]},
        ],
        "materials": [
            {
                "name": "LookDevStudioClay",
                "pbrMetallicRoughness": {
                    # Warm neutral LookDev studio porcelain/bisque clay (linear RGB)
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
    (OUT_DIR / "GroomHeadMannequin.gltf").write_text(json.dumps(gltf, indent=2) + "\n", encoding="utf-8")

    # Author LookDev Scene with WhiteStudio02 HDRI + shared real-time studio 3-point lights
    def norm3(x: float, y: float, z: float) -> list[float]:
        l = math.sqrt(x * x + y * y + z * z)
        return [round(x / l, 5), round(y / l, 5), round(z / l, 5)]

    scene_doc = {
        "version": 3,
        "source": "GroomHeadMannequin.gltf",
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
                        "name": "Warm Hair Rim Spot",
                        "position": [1.05, 1.35, -1.55],
                        "direction": norm3(-1.05, -1.15, 1.55),
                        "color": [1.0, 0.88, 0.72],
                        "intensity": 4.5,
                        "intensityUnit": "candela",
                        "range": 8.0,
                        "innerConeAngle": 0.35,
                        "outerConeAngle": 0.72,
                        "enabled": True,
                    }
                ],
                "rectLights": [
                    {
                        "name": "Studio Key Softbox",
                        "position": [1.55, 1.65, 1.95],
                        "direction": norm3(-1.55, -1.45, -1.95),
                        "color": [1.0, 0.97, 0.92],
                        "width": 1.25,
                        "height": 0.95,
                        "luminance": 3.8,
                        "range": 10.0,
                        "enabled": True,
                    },
                    {
                        "name": "Studio Cool Rim Softbox",
                        "position": [-1.45, 1.15, -1.65],
                        "direction": norm3(1.45, -0.95, 1.65),
                        "color": [0.84, 0.93, 1.0],
                        "width": 1.10,
                        "height": 0.85,
                        "luminance": 2.8,
                        "range": 10.0,
                        "enabled": True,
                    },
                ],
            },
        },
    }
    (OUT_DIR / "GroomLookDev.metallic_scene.json").write_text(
        json.dumps(scene_doc, indent=4) + "\n", encoding="utf-8"
    )
    print(
        f"Generated GroomHeadMannequin.gltf (bust={len(bust[3])//3} tris, plinth={len(plinth[3])//3} tris) "
        f"and GroomLookDev.metallic_scene.json in {OUT_DIR}"
    )


if __name__ == "__main__":
    pack_gltf_and_scene()
