#!/usr/bin/env python3
"""
GenerateCharacterPropsGlb.py — M5.4C Procedural PBR Handrail & Interactive Handheld Props Generator.

Generates local-only glTF 2.0 (.glb) assets engineered for M5.4C skeletal interaction:
  1. Stages/RunwayStageHandrail.glb:
     Continuous brushed champagne-brass tubular handrail (r=2.0cm) + balusters + architectural
     smoked-glass balustrade along X = -0.42 m, matching the exact RunwayStage elevation profile:
       - Rear deck return:  Z in [-2.25, -1.85], Y = 1.44 m
       - 5-step stairs:     Z in [-1.85, -0.35], Y = 1.44 -> 1.04 m (14.93 deg pitchline)
       - Center plaza:      Z in [-0.35, +0.35], Y = 1.04 m
       - Front 14.04 ramp:  Z in [+0.35, +1.95], Y = 1.04 -> 1.44 m (14.04 deg pitchline)
       - Front deck return: Z in [+1.95, +2.35], Y = 1.44 m
  2. Props/Prop_FiligreeBrassLantern.glb:
     Hexagonal filigree brass & warm amber-emissive glass lantern. Origin (0,0,0) is the exact
     top grip handle center (axis along local X), hanging down along -Y so 2-DOF pendulum physics
     pivots directly inside the character's curled fingers while illuminating the scene via Lumen GI.
  3. Props/Prop_CeremonialGoldStaff.glb:
     Carved dark ebony & brushed-gold ceremonial staff with warm amber crystal finial (1.72 m tall).
     Origin (0,0,0) is the primary right-hand grip; shaft runs along local +Y/-Y with a secondary
     grip collar at local Y = +0.26 m for two-handed secondary-arm ozz::IKTwoBoneJob verification.

Also composes local-only AnnieFullBody_FawniaPBR_RunwayHandrailProps.metallic_scene.json
without modifying any existing flat or M5.4B stage scene.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np


# Synchronized with Tools/GenerateRunwayStageGlb.py & CharacterRigSubsystem M5.4C defaults
HANDRAIL_X = -0.42
HANDRAIL_BASE_H = 1.04
HANDRAIL_RADIUS = 0.020
DECK_Y = 0.40
RAMP_Z0 = 0.35
RAMP_Z1 = 1.95
STAIR_Z0 = -0.35
STAIR_Z_END = -1.85
RAIL_FRONT_Z = 2.35
RAIL_REAR_Z = -2.25

# M5.5B Architectural Interactive Pedestals (synchronized with CharacterRigSubsystem M5.5B pedestal anchors)
# Each pedestal has height 0.72 m above its supporting deck/plaza floor, with a recessed brass cup at topSurfaceY
# so the Filigree Brass Lantern's hex base (local Y = -0.285 m) sits flush at topSurfaceY (grip center = topSurfaceY + 0.285 m).
PEDESTAL_HEIGHT = 0.72
PEDESTAL_ANCHORS = [
    ("PedestalA_Plaza",     +0.58, 0.00, +0.02),
    ("PedestalB_FrontDeck", +0.56, 0.40, +2.15),
    ("PedestalC_RearDeck",  +0.56, 0.40, -2.10),
]


class PropMeshBuilder:
    """Clean indexed triangle mesh builder with analytical normals, tangents, and UVs."""

    def __init__(self) -> None:
        self.positions: List[Tuple[float, float, float]] = []
        self.normals: List[Tuple[float, float, float]] = []
        self.tangents: List[Tuple[float, float, float, float]] = []
        self.uvs: List[Tuple[float, float]] = []
        self.indices: List[int] = []

    def add_quad(
        self,
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        p2: Tuple[float, float, float],
        p3: Tuple[float, float, float],
        uv0: Tuple[float, float] = (0.0, 0.0),
        uv1: Tuple[float, float] = (1.0, 0.0),
        uv2: Tuple[float, float] = (1.0, 1.0),
        uv3: Tuple[float, float] = (0.0, 1.0),
        normal: Tuple[float, float, float] | None = None,
    ) -> None:
        a = np.array(p0, dtype=np.float64)
        b = np.array(p1, dtype=np.float64)
        c = np.array(p2, dtype=np.float64)
        e1 = b - a
        e2 = c - a
        cr = np.cross(e1, e2)
        if normal is None:
            nl = float(np.linalg.norm(cr))
            n = cr / nl if nl > 1e-12 else np.array([0.0, 1.0, 0.0])
        else:
            n = np.array(normal, dtype=np.float64)
            nl = float(np.linalg.norm(n))
            n = n / nl if nl > 1e-12 else np.array([0.0, 1.0, 0.0])
            if float(np.dot(cr, n)) < 0.0:
                p1, p3 = p3, p1
                uv1, uv3 = uv3, uv1
        t = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        t = t - n * float(np.dot(t, n))
        t = t / max(float(np.linalg.norm(t)), 1e-8)

        base = len(self.positions)
        nt = (float(n[0]), float(n[1]), float(n[2]))
        tt = (float(t[0]), float(t[1]), float(t[2]), 1.0)
        for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2), (p3, uv3)):
            self.positions.append((float(p[0]), float(p[1]), float(p[2])))
            self.normals.append(nt)
            self.tangents.append(tt)
            self.uvs.append((float(uv[0]), float(uv[1])))
        self.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    def add_cylinder_segment(
        self,
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        r0: float,
        r1: float | None = None,
        sides: int = 16,
        cap0: bool = True,
        cap1: bool = True,
    ) -> None:
        if r1 is None:
            r1 = r0
        a = np.array(p0, dtype=np.float64)
        b = np.array(p1, dtype=np.float64)
        axis = b - a
        seg_len = float(np.linalg.norm(axis))
        if seg_len < 1e-7:
            return
        d = axis / seg_len
        ref = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(ref, d)
        u /= max(float(np.linalg.norm(u)), 1e-8)
        v = np.cross(d, u)
        v /= max(float(np.linalg.norm(v)), 1e-8)

        slope = (r0 - r1) / seg_len
        ring0_start = len(self.positions)
        for i in range(sides + 1):
            ang = 2.0 * math.pi * (i / sides)
            ca, sa = math.cos(ang), math.sin(ang)
            rad_dir = u * ca + v * sa
            n = rad_dir + d * slope
            n /= max(float(np.linalg.norm(n)), 1e-8)
            tan = -u * sa + v * ca
            tan /= max(float(np.linalg.norm(tan)), 1e-8)
            pt0 = a + rad_dir * r0
            pt1 = b + rad_dir * r1
            self.positions.append((float(pt0[0]), float(pt0[1]), float(pt0[2])))
            self.normals.append((float(n[0]), float(n[1]), float(n[2])))
            self.tangents.append((float(tan[0]), float(tan[1]), float(tan[2]), 1.0))
            self.uvs.append((i / sides, 0.0))

            self.positions.append((float(pt1[0]), float(pt1[1]), float(pt1[2])))
            self.normals.append((float(n[0]), float(n[1]), float(n[2])))
            self.tangents.append((float(tan[0]), float(tan[1]), float(tan[2]), 1.0))
            self.uvs.append((i / sides, seg_len))

        for i in range(sides):
            i00 = ring0_start + 2 * i
            i01 = i00 + 1
            i10 = i00 + 2
            i11 = i00 + 3
            self.indices.extend([i00, i10, i11, i00, i11, i01])

        if cap0 and r0 > 1e-6:
            c_idx = len(self.positions)
            n0 = -d
            self.positions.append((float(a[0]), float(a[1]), float(a[2])))
            self.normals.append((float(n0[0]), float(n0[1]), float(n0[2])))
            self.tangents.append((float(u[0]), float(u[1]), float(u[2]), 1.0))
            self.uvs.append((0.5, 0.5))
            rim = len(self.positions)
            for i in range(sides):
                ang = 2.0 * math.pi * (i / sides)
                rad_dir = u * math.cos(ang) + v * math.sin(ang)
                pt = a + rad_dir * r0
                self.positions.append((float(pt[0]), float(pt[1]), float(pt[2])))
                self.normals.append((float(n0[0]), float(n0[1]), float(n0[2])))
                self.tangents.append((float(u[0]), float(u[1]), float(u[2]), 1.0))
                self.uvs.append((0.5 + 0.5 * math.cos(ang), 0.5 + 0.5 * math.sin(ang)))
            for i in range(sides):
                self.indices.extend([c_idx, rim + (i + 1) % sides, rim + i])

        if cap1 and r1 > 1e-6:
            c_idx = len(self.positions)
            n1 = d
            self.positions.append((float(b[0]), float(b[1]), float(b[2])))
            self.normals.append((float(n1[0]), float(n1[1]), float(n1[2])))
            self.tangents.append((float(u[0]), float(u[1]), float(u[2]), 1.0))
            self.uvs.append((0.5, 0.5))
            rim = len(self.positions)
            for i in range(sides):
                ang = 2.0 * math.pi * (i / sides)
                rad_dir = u * math.cos(ang) + v * math.sin(ang)
                pt = b + rad_dir * r1
                self.positions.append((float(pt[0]), float(pt[1]), float(pt[2])))
                self.normals.append((float(n1[0]), float(n1[1]), float(n1[2])))
                self.tangents.append((float(u[0]), float(u[1]), float(u[2]), 1.0))
                self.uvs.append((0.5 + 0.5 * math.cos(ang), 0.5 + 0.5 * math.sin(ang)))
            for i in range(sides):
                self.indices.extend([c_idx, rim + i, rim + (i + 1) % sides])

    def add_sphere(
        self,
        center: Tuple[float, float, float],
        radius: float,
        lat_steps: int = 10,
        lon_steps: int = 16,
        scale_y: float = 1.0,
    ) -> None:
        cx, cy, cz = center
        base = len(self.positions)
        for iy in range(lat_steps + 1):
            v = iy / lat_steps
            phi = math.pi * v
            sp, cp = math.sin(phi), math.cos(phi)
            for ix in range(lon_steps + 1):
                u = ix / lon_steps
                theta = 2.0 * math.pi * u
                ct, st = math.cos(theta), math.sin(theta)
                nx, ny, nz = sp * ct, cp / max(scale_y, 1e-4), sp * st
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                nx, ny, nz = nx / nl, ny / nl, nz / nl
                px = cx + radius * sp * ct
                py = cy + radius * scale_y * cp
                pz = cz + radius * sp * st
                self.positions.append((px, py, pz))
                self.normals.append((nx, ny, nz))
                self.tangents.append((-st, 0.0, ct, 1.0))
                self.uvs.append((u, v))
        stride = lon_steps + 1
        for iy in range(lat_steps):
            for ix in range(lon_steps):
                a = base + iy * stride + ix
                b = a + 1
                c = a + stride
                d = c + 1
                self.indices.extend([a, c, b, b, c, d])

    def add_torus(
        self,
        center: Tuple[float, float, float],
        axis_dir: Tuple[float, float, float],
        major_r: float,
        minor_r: float,
        major_steps: int = 20,
        minor_steps: int = 10,
        arc_start: float = 0.0,
        arc_end: float = 2.0 * math.pi,
    ) -> None:
        c = np.array(center, dtype=np.float64)
        ax = np.array(axis_dir, dtype=np.float64)
        ax /= max(float(np.linalg.norm(ax)), 1e-8)
        ref = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(ref, ax)
        u /= max(float(np.linalg.norm(u)), 1e-8)
        v = np.cross(ax, u)
        v /= max(float(np.linalg.norm(v)), 1e-8)

        base = len(self.positions)
        for i in range(major_steps + 1):
            fu = i / major_steps
            ang = arc_start + (arc_end - arc_start) * fu
            ca, sa = math.cos(ang), math.sin(ang)
            rdir = u * ca + v * sa
            ring_center = c + rdir * major_r
            tan_dir = -u * sa + v * ca
            for j in range(minor_steps + 1):
                fv = j / minor_steps
                beta = 2.0 * math.pi * fv
                cb, sb = math.cos(beta), math.sin(beta)
                n = rdir * cb + ax * sb
                n /= max(float(np.linalg.norm(n)), 1e-8)
                pt = ring_center + n * minor_r
                self.positions.append((float(pt[0]), float(pt[1]), float(pt[2])))
                self.normals.append((float(n[0]), float(n[1]), float(n[2])))
                self.tangents.append((float(tan_dir[0]), float(tan_dir[1]), float(tan_dir[2]), 1.0))
                self.uvs.append((fu, fv))
        stride = minor_steps + 1
        for i in range(major_steps):
            for j in range(minor_steps):
                a = base + i * stride + j
                b = a + 1
                c_i = a + stride
                d_i = c_i + 1
                self.indices.extend([a, c_i, d_i, a, d_i, b])

    def add_box(
        self,
        x0: float, x1: float,
        y0: float, y1: float,
        z0: float, z1: float,
    ) -> None:
        self.add_quad((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), normal=(0.0, 1.0, 0.0))
        self.add_quad((x0, y0, z1), (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), normal=(0.0, -1.0, 0.0))
        self.add_quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), normal=(0.0, 0.0, 1.0))
        self.add_quad((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), normal=(0.0, 0.0, -1.0))
        self.add_quad((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), normal=(1.0, 0.0, 0.0))
        self.add_quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), normal=(-1.0, 0.0, 0.0))


def write_multi_node_glb(
    out_path: Path,
    nodes_spec: List[Tuple[str, PropMeshBuilder, int]],
    materials: List[dict],
    scene_name: str,
) -> dict:
    bin_chunks: List[bytes] = []
    buffer_views: List[dict] = []
    accessors: List[dict] = []

    def append_bytes(raw: bytes, target: int | None = None) -> int:
        offset = sum(len(c) for c in bin_chunks)
        pad = (4 - (offset % 4)) % 4
        if pad:
            bin_chunks.append(b"\x00" * pad)
            offset += pad
        bin_chunks.append(raw)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    gltf_nodes = []
    gltf_meshes = []
    total_tris = 0
    for node_idx, (name, builder, mat_idx) in enumerate(nodes_spec):
        pos = np.asarray(builder.positions, dtype=np.float32)
        nrm = np.asarray(builder.normals, dtype=np.float32)
        tan = np.asarray(builder.tangents, dtype=np.float32)
        uv = np.asarray(builder.uvs, dtype=np.float32)
        idx_arr = np.asarray(builder.indices, dtype=np.uint32)
        total_tris += len(idx_arr) // 3

        bv_pos = append_bytes(pos.tobytes(), 34962)
        bv_nrm = append_bytes(nrm.tobytes(), 34962)
        bv_tan = append_bytes(tan.tobytes(), 34962)
        bv_uv = append_bytes(uv.tobytes(), 34962)
        bv_idx = append_bytes(idx_arr.tobytes(), 34963)

        def add_acc(bv: int, comp_type: int, count: int, acc_type: str, mn=None, mx=None) -> int:
            acc = {"bufferView": bv, "componentType": comp_type, "count": int(count), "type": acc_type}
            if mn is not None and mx is not None:
                acc["min"] = [float(v) for v in mn]
                acc["max"] = [float(v) for v in mx]
            i = len(accessors)
            accessors.append(acc)
            return i

        a_pos = add_acc(bv_pos, 5126, len(pos), "VEC3", pos.min(axis=0), pos.max(axis=0))
        a_nrm = add_acc(bv_nrm, 5126, len(nrm), "VEC3")
        a_tan = add_acc(bv_tan, 5126, len(tan), "VEC4")
        a_uv = add_acc(bv_uv, 5126, len(uv), "VEC2")
        a_idx = add_acc(bv_idx, 5125, len(idx_arr), "SCALAR")

        gltf_nodes.append({"name": name, "mesh": node_idx})
        gltf_meshes.append({
            "name": name,
            "primitives": [{
                "attributes": {
                    "POSITION": a_pos,
                    "NORMAL": a_nrm,
                    "TANGENT": a_tan,
                    "TEXCOORD_0": a_uv,
                },
                "indices": a_idx,
                "material": mat_idx,
                "mode": 4,
            }],
        })

    bin_blob = b"".join(bin_chunks)
    bin_pad = (4 - (len(bin_blob) % 4)) % 4
    bin_blob += b"\x00" * bin_pad

    gltf = {
        "asset": {"version": "2.0", "generator": "Metallic GenerateCharacterPropsGlb.py (M5.4C)"},
        "scene": 0,
        "scenes": [{"name": scene_name, "nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)

    return {"path": str(out_path), "bytes": total_len, "tris": total_tris}


def stage_ground_y(z: float) -> float:
    if z >= RAMP_Z1:
        return DECK_Y
    if z > RAMP_Z0:
        return DECK_Y * (z - RAMP_Z0) / (RAMP_Z1 - RAMP_Z0)
    if z >= STAIR_Z0:
        return 0.0
    if z > STAIR_Z_END:
        # Smooth architectural pitchline along stairs
        return DECK_Y * (STAIR_Z0 - z) / (STAIR_Z0 - STAIR_Z_END)
    return DECK_Y


def stage_step_surface_y(z: float) -> float:
    if z >= RAMP_Z1:
        return DECK_Y
    if z > RAMP_Z0:
        return DECK_Y * (z - RAMP_Z0) / (RAMP_Z1 - RAMP_Z0)
    if z >= STAIR_Z0:
        return 0.0
    if z > STAIR_Z_END:
        step = min(5, max(1, int(math.floor((STAIR_Z0 - z) / 0.30)) + 1))
        return step * 0.08
    return DECK_Y


def build_handrail_glb(out_path: Path) -> dict:
    brass = PropMeshBuilder()
    dark_metal = PropMeshBuilder()
    glass = PropMeshBuilder()

    x = HANDRAIL_X
    r = HANDRAIL_RADIUS
    # Continuous handrail polyline matching exact M5.4C HandrailSegment coordinates
    knots = [
        (x, HANDRAIL_BASE_H + DECK_Y, RAIL_REAR_Z),
        (x, HANDRAIL_BASE_H + DECK_Y, STAIR_Z_END),
        (x, HANDRAIL_BASE_H, STAIR_Z0),
        (x, HANDRAIL_BASE_H, RAMP_Z0),
        (x, HANDRAIL_BASE_H + DECK_Y, RAMP_Z1),
        (x, HANDRAIL_BASE_H + DECK_Y, RAIL_FRONT_Z),
    ]
    for i in range(len(knots) - 1):
        brass.add_cylinder_segment(knots[i], knots[i + 1], r, r, sides=20, cap0=True, cap1=True)
        # Smooth spherical elbows at every bend & endcap
        brass.add_sphere(knots[i], r * 1.03, lat_steps=8, lon_steps=14)
    brass.add_sphere(knots[-1], r * 1.03, lat_steps=8, lon_steps=14)

    # Lower brushed-brass tension rail (parallel at -0.78 m below top rail)
    lower_knots = [(px, py - 0.78, pz) for (px, py, pz) in knots]
    for i in range(len(lower_knots) - 1):
        brass.add_cylinder_segment(lower_knots[i], lower_knots[i + 1], 0.0085, 0.0085, sides=12)

    # Architectural dark-bronze stanchions + brass collars + floor escutcheon plates
    post_zs = [RAIL_REAR_Z, STAIR_Z_END, -1.10, STAIR_Z0, RAMP_Z0, 1.15, RAMP_Z1, RAIL_FRONT_Z]
    for pz in post_zs:
        gy = stage_step_surface_y(pz)
        top_y = stage_ground_y(pz) + HANDRAIL_BASE_H - r * 0.65
        dark_metal.add_cylinder_segment((x, gy, pz), (x, top_y, pz), 0.0135, 0.012, sides=14)
        # Base flange plate resting flush on stone surface
        brass.add_cylinder_segment((x, gy, pz), (x, gy + 0.016, pz), 0.036, 0.030, sides=16)
        # Top neck saddle collar supporting the brass handrail
        brass.add_cylinder_segment((x, top_y - 0.025, pz), (x, top_y + 0.010, pz), 0.016, 0.014, sides=14)

    # Translucent dark-bronze tinted architectural glass balustrade panels between posts
    half_thick = 0.0045
    for i in range(len(knots) - 1):
        _, ya, za = knots[i]
        _, yb, zb = knots[i + 1]
        y_top_a, y_bot_a = ya - 0.09, ya - 0.77
        y_top_b, y_bot_b = yb - 0.09, yb - 0.77
        # Slightly inset Z from posts
        dz = zb - za
        margin = 0.022 * (1.0 if dz >= 0 else -1.0)
        z0 = za + margin
        z1 = zb - margin
        t0 = (z0 - za) / dz
        t1 = (z1 - za) / dz
        yt0 = y_top_a + (y_top_b - y_top_a) * t0
        yb0 = y_bot_a + (y_bot_b - y_bot_a) * t0
        yt1 = y_top_a + (y_top_b - y_top_a) * t1
        yb1 = y_bot_a + (y_bot_b - y_bot_a) * t1
        # +X face & -X face of glass sheet
        glass.add_quad((x + half_thick, yb0, z0), (x + half_thick, yb1, z1),
                       (x + half_thick, yt1, z1), (x + half_thick, yt0, z0), normal=(1.0, 0.0, 0.0))
        glass.add_quad((x - half_thick, yb1, z1), (x - half_thick, yb0, z0),
                       (x - half_thick, yt0, z0), (x - half_thick, yt1, z1), normal=(-1.0, 0.0, 0.0))
        # Top edge
        glass.add_quad((x - half_thick, yt0, z0), (x - half_thick, yt1, z1),
                       (x + half_thick, yt1, z1), (x + half_thick, yt0, z0), normal=(0.0, 1.0, 0.0))

    materials = [
        {
            "name": "Handrail_ChampagneBrass",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.88, 0.73, 0.44, 1.0],
                "metallicFactor": 0.94,
                "roughnessFactor": 0.20,
            },
        },
        {
            "name": "Handrail_DarkBronzePost",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.16, 0.14, 0.13, 1.0],
                "metallicFactor": 0.85,
                "roughnessFactor": 0.34,
            },
        },
        {
            "name": "Handrail_SmokedGlass",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.09, 0.11, 0.14, 0.28],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.08,
            },
            "alphaMode": "BLEND",
            "doubleSided": True,
        },
    ]

    return write_multi_node_glb(
        out_path,
        [
            ("Stage_Handrail_BrassRail", brass, 0),
            ("Stage_Handrail_DarkBronzePosts", dark_metal, 1),
            ("Stage_Handrail_SmokedGlass", glass, 2),
        ],
        materials,
        "RunwayStageHandrail",
    )


def build_lantern_glb(out_path: Path) -> dict:
    """
    Filigree Brass & Warm-Emissive Amber Glass Lantern.
    Origin (0, 0, 0) = exact center of top grip bail bar (along local X) so fingers wrap directly
    around (0,0,0) and 2-DOF gravity pendulum pivots cleanly without handle slip!
    """
    brass = PropMeshBuilder()
    emissive_core = PropMeshBuilder()

    # 1. Ergonomic horizontal grip bar (centered at (0,0,0), axis along X, radius 1.1cm)
    brass.add_cylinder_segment((-0.044, 0.0, 0.0), (0.044, 0.0, 0.0), 0.0105, 0.0105, sides=16)
    brass.add_sphere((-0.044, 0.0, 0.0), 0.012, lat_steps=6, lon_steps=10)
    brass.add_sphere((0.044, 0.0, 0.0), 0.012, lat_steps=6, lon_steps=10)
    # Bail side arms descending from grip bar to suspension ring at Y = -0.058
    brass.add_cylinder_segment((-0.044, 0.0, 0.0), (-0.022, -0.058, 0.0), 0.0042, 0.0042, sides=10)
    brass.add_cylinder_segment((0.044, 0.0, 0.0), (0.022, -0.058, 0.0), 0.0042, 0.0042, sides=10)
    brass.add_torus((0.0, -0.062, 0.0), (0.0, 0.0, 1.0), 0.015, 0.0038, major_steps=16, minor_steps=8)

    # 2. Tiered dome cap & ventilator chimney (Y = -0.072 down to -0.125)
    brass.add_cylinder_segment((0.0, -0.072, 0.0), (0.0, -0.090, 0.0), 0.014, 0.026, sides=12)
    brass.add_cylinder_segment((0.0, -0.090, 0.0), (0.0, -0.122, 0.0), 0.028, 0.074, sides=6)
    brass.add_cylinder_segment((0.0, -0.122, 0.0), (0.0, -0.132, 0.0), 0.078, 0.070, sides=6)

    # 3. Hexagonal filigree brass cage pillars (Y = -0.130 down to -0.258)
    y_top, y_bot = -0.130, -0.258
    r_top, r_bot = 0.066, 0.052
    for i in range(6):
        ang = math.radians(i * 60.0 + 30.0)
        ca, sa = math.cos(ang), math.sin(ang)
        p_t = (r_top * ca, y_top, r_top * sa)
        p_b = (r_bot * ca, y_bot, r_bot * sa)
        brass.add_cylinder_segment(p_t, p_b, 0.0048, 0.0045, sides=8)
        # Decorative diagonal filigree cross-brace per hex face
        ang2 = math.radians((i + 1) * 60.0 + 30.0)
        p_t2 = (r_top * math.cos(ang2), y_top, r_top * math.sin(ang2))
        p_mid = (
            0.5 * (r_top + r_bot) * math.cos(0.5 * (ang + ang2)) * 0.94,
            0.5 * (y_top + y_bot),
            0.5 * (r_top + r_bot) * math.sin(0.5 * (ang + ang2)) * 0.94,
        )
        brass.add_cylinder_segment(p_t, p_mid, 0.0024, 0.0024, sides=6)
        brass.add_cylinder_segment(p_t2, p_mid, 0.0024, 0.0024, sides=6)

    # 4. Ornate flat-footed brass base pedestal (Y = -0.256 down to flat bottom at exactly -0.288 m)
    # Allows both graceful pendulum hanging AND rock-solid 0.0 mm flush seating on flat marble pedestals!
    brass.add_cylinder_segment((0.0, -0.256, 0.0), (0.0, -0.270, 0.0), 0.058, 0.066, sides=6)
    brass.add_cylinder_segment((0.0, -0.270, 0.0), (0.0, -0.282, 0.0), 0.066, 0.054, sides=6)
    brass.add_cylinder_segment((0.0, -0.282, 0.0), (0.0, -0.288, 0.0), 0.056, 0.058, sides=12)

    # 5. Warm glowing amber-gold emissive lantern core (triggers real Lumen GI!)
    emissive_core.add_cylinder_segment((0.0, -0.142, 0.0), (0.0, -0.246, 0.0), 0.044, 0.036, sides=16)
    emissive_core.add_sphere((0.0, -0.194, 0.0), 0.032, lat_steps=10, lon_steps=16, scale_y=1.35)

    materials = [
        {
            "name": "Prop_Lantern_FiligreeBrass",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.85, 0.66, 0.34, 1.0],
                "metallicFactor": 0.95,
                "roughnessFactor": 0.24,
            },
        },
        {
            "name": "Prop_Lantern_WarmEmissiveCore",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 0.82, 0.48, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.18,
            },
            "emissiveFactor": [1.0, 0.62, 0.20],
            "extensions": {
                "KHR_materials_emissive_strength": {"emissiveStrength": 7.5},
            },
        },
    ]

    # Single combined mesh node with 2 primitives? Wait: our runtime handles 1 RenderNode per primitive cleanly
    # and we bind ALL RenderNodes belonging to the prop's sourceId/prefix! Keeping 2 nodes with shared "Prop_Lantern_"
    # prefix makes both brass frame and emissive core transform together in lock-step!
    return write_multi_node_glb(
        out_path,
        [
            ("Prop_Lantern_BrassFrame", brass, 0),
            ("Prop_Lantern_EmissiveCore", emissive_core, 1),
        ],
        materials,
        "Prop_FiligreeBrassLantern",
    )


def build_staff_glb(out_path: Path) -> dict:
    """
    Carved Ebony & Brushed-Gold Ceremonial Staff with glowing amber crystal finial (1.72 m).
    Origin (0, 0, 0) = Primary Right-Hand grip center; shaft runs along local +Y/-Y.
    Secondary Left-Hand grip collar sits at local Y = +0.28 m for two-handed IK!
    """
    ebony = PropMeshBuilder()
    gold = PropMeshBuilder()
    crystal = PropMeshBuilder()

    # Main carved dark ebony shaft (Y = -0.82 to +0.66)
    ebony.add_cylinder_segment((0.0, -0.82, 0.0), (0.0, 0.66, 0.0), 0.0115, 0.0145, sides=16)

    # Primary grip leather/gold accent rings around Y = 0.0
    gold.add_cylinder_segment((0.0, -0.068, 0.0), (0.0, -0.056, 0.0), 0.0165, 0.0165, sides=16)
    gold.add_cylinder_segment((0.0,  0.056, 0.0), (0.0,  0.068, 0.0), 0.0165, 0.0165, sides=16)

    # Secondary grip gold accent rings around Y = +0.28 m (visual anchor for left-hand two-handed IK!)
    gold.add_cylinder_segment((0.0, 0.215, 0.0), (0.0, 0.228, 0.0), 0.0170, 0.0170, sides=16)
    gold.add_cylinder_segment((0.0, 0.332, 0.0), (0.0, 0.345, 0.0), 0.0170, 0.0170, sides=16)

    # Tapered bottom gold ferrule (Y = -0.82 down to -0.92)
    gold.add_cylinder_segment((0.0, -0.80, 0.0), (0.0, -0.92, 0.0), 0.0145, 0.0045, sides=14)

    # Ornate top crown collar & dual crescent finial (Y = +0.64 to +0.86)
    gold.add_cylinder_segment((0.0, 0.63, 0.0), (0.0, 0.69, 0.0), 0.018, 0.032, sides=16)
    gold.add_torus((0.0, 0.77, 0.0), (0.0, 0.0, 1.0), 0.072, 0.0095, major_steps=22, minor_steps=10,
                   arc_start=math.radians(-145.0), arc_end=math.radians(145.0))
    gold.add_torus((0.0, 0.77, 0.0), (1.0, 0.0, 0.0), 0.054, 0.0065, major_steps=18, minor_steps=8,
                   arc_start=math.radians(-120.0), arc_end=math.radians(120.0))

    # Floating glowing amber-gold crystal orb inside the crescent finial
    crystal.add_sphere((0.0, 0.77, 0.0), 0.034, lat_steps=12, lon_steps=18, scale_y=1.28)

    materials = [
        {
            "name": "Prop_Staff_CarvedEbony",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.11, 0.075, 0.055, 1.0],
                "metallicFactor": 0.08,
                "roughnessFactor": 0.36,
            },
        },
        {
            "name": "Prop_Staff_BrushedGold",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.91, 0.74, 0.38, 1.0],
                "metallicFactor": 0.96,
                "roughnessFactor": 0.20,
            },
        },
        {
            "name": "Prop_Staff_AmberCrystal",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 0.78, 0.36, 1.0],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.10,
            },
            "emissiveFactor": [1.0, 0.56, 0.16],
            "extensions": {
                "KHR_materials_emissive_strength": {"emissiveStrength": 5.5},
            },
        },
    ]

    return write_multi_node_glb(
        out_path,
        [
            ("Prop_Staff_EbonyShaft", ebony, 0),
            ("Prop_Staff_GoldFinial", gold, 1),
            ("Prop_Staff_AmberCrystal", crystal, 2),
        ],
        materials,
        "Prop_CeremonialGoldStaff",
    )


def build_pedestals_glb(out_path: Path) -> dict:
    """
    M5.5B Architectural Marble & Champagne-Brass Interactive Prop Pedestals (A: Plaza, B: Front Deck, C: Rear Deck).
    Each pedestal rises exactly PEDESTAL_HEIGHT (0.72 m) from its supporting floor to its flat seating crown,
    with an outer chamfered brass bezel ring and dark honed marble octagonal column.
    """
    marble = PropMeshBuilder()
    brass = PropMeshBuilder()
    dark_bronze = PropMeshBuilder()

    h = PEDESTAL_HEIGHT
    for _name, px, py0, pz in PEDESTAL_ANCHORS:
        # 1. Stepped bronze floor plinth (Y = 0 .. 0.055 m)
        dark_bronze.add_cylinder_segment((px, py0, pz), (px, py0 + 0.032, pz), 0.165, 0.158, sides=8)
        brass.add_cylinder_segment((px, py0 + 0.032, pz), (px, py0 + 0.052, pz), 0.148, 0.136, sides=8)

        # 2. Fluted dark honed-marble column shaft (Y = 0.052 .. 0.655 m)
        marble.add_cylinder_segment((px, py0 + 0.052, pz), (px, py0 + 0.140, pz), 0.128, 0.106, sides=8)
        marble.add_cylinder_segment((px, py0 + 0.140, pz), (px, py0 + h - 0.105, pz), 0.104, 0.100, sides=8)
        marble.add_cylinder_segment((px, py0 + h - 0.105, pz), (px, py0 + h - 0.050, pz), 0.102, 0.132, sides=8)

        # 3. Four vertical champagne-brass inlay flutes around shaft
        for fi in range(4):
            ang = math.radians(fi * 90.0 + 45.0)
            fx = px + math.cos(ang) * 0.101
            fz = pz + math.sin(ang) * 0.101
            brass.add_cylinder_segment((fx, py0 + 0.145, fz), (fx, py0 + h - 0.110, fz), 0.0055, 0.0055, sides=8)

        # 4. Capital collar & flat top table crown (top surface EXACTLY at py0 + h!)
        dark_bronze.add_cylinder_segment((px, py0 + h - 0.050, pz), (px, py0 + h - 0.022, pz), 0.140, 0.156, sides=8)
        # Flat stone seating tabletop (radius 0.148 m, top at py0 + h)
        marble.add_cylinder_segment((px, py0 + h - 0.022, pz), (px, py0 + h, pz), 0.154, 0.148, sides=16)
        # Champagne-brass perimeter trim torus framing the seating dish + central target medallion
        brass.add_torus((px, py0 + h - 0.002, pz), (0.0, 1.0, 0.0), 0.144, 0.0065, major_steps=28, minor_steps=10)
        brass.add_torus((px, py0 + h + 0.001, pz), (0.0, 1.0, 0.0), 0.068, 0.0032, major_steps=24, minor_steps=8)

    materials = [
        {
            "name": "Stage_Pedestal_HonedMarble",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.22, 0.23, 0.26, 1.0],
                "metallicFactor": 0.04,
                "roughnessFactor": 0.28,
            },
        },
        {
            "name": "Stage_Pedestal_ChampagneBrass",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.84, 0.69, 0.42, 1.0],
                "metallicFactor": 0.94,
                "roughnessFactor": 0.22,
            },
        },
        {
            "name": "Stage_Pedestal_DarkBronze",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.16, 0.14, 0.12, 1.0],
                "metallicFactor": 0.88,
                "roughnessFactor": 0.34,
            },
        },
    ]

    return write_multi_node_glb(
        out_path,
        [
            ("Stage_Pedestal_MarbleColumn", marble, 0),
            ("Stage_Pedestal_BrassTrim", brass, 1),
            ("Stage_Pedestal_BronzePlinth", dark_bronze, 2),
        ],
        materials,
        "RunwayStagePedestals",
    )


def compose_interactive_scene(
    base_stage_scene: Path,
    handrail_rel: str,
    pedestals_rel: str,
    lantern_rel: str,
    staff_rel: str,
    out_scene: Path,
) -> None:
    doc = json.loads(base_stage_scene.read_text(encoding="utf-8"))
    sources = doc.get("sources", [])
    drop_ids = {"stage_handrail", "stage_pedestals", "prop_brass_lantern", "prop_ceremonial_staff"}
    sources = [s for s in sources if s.get("id") not in drop_ids]

    ident = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    # Place unattached rest positions neatly off to the far stage side (runtime overrides transform when attached!)
    def translate_m(tx: float, ty: float, tz: float) -> List[float]:
        return [
            1.0, 0.0, 0.0, tx,
            0.0, 1.0, 0.0, ty,
            0.0, 0.0, 1.0, tz,
            0.0, 0.0, 0.0, 1.0,
        ]

    sources.append({
        "id": "stage_handrail",
        "path": handrail_rel,
        "mountMatrix": ident,
        "enabled": True,
    })
    sources.append({
        "id": "stage_pedestals",
        "path": pedestals_rel,
        "mountMatrix": ident,
        "enabled": True,
    })
    # Default resting pose sits cleanly atop Pedestal A (+0.58, 0.72 + 0.288 = 1.008, +0.02)
    sources.append({
        "id": "prop_brass_lantern",
        "path": lantern_rel,
        "mountMatrix": translate_m(0.58, PEDESTAL_HEIGHT + 0.288, 0.02),
        "enabled": True,
    })
    sources.append({
        "id": "prop_ceremonial_staff",
        "path": staff_rel,
        "mountMatrix": translate_m(1.95, 0.92, -0.30),
        "enabled": True,
    })

    doc["sources"] = sources
    out_scene.write_text(json.dumps(doc, indent=4) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate M5.4C/M5.5B PBR Handrail, Pedestals & Interactive Props GLBs and scene")
    parser.add_argument(
        "--out-handrail",
        type=Path,
        default=Path("Asset/LookDev/GroomShowcase/LocalCharacters/Stages/RunwayStageHandrail.glb"),
    )
    parser.add_argument(
        "--out-pedestals",
        type=Path,
        default=Path("Asset/LookDev/GroomShowcase/LocalCharacters/Stages/RunwayStagePedestals.glb"),
    )
    parser.add_argument(
        "--out-lantern",
        type=Path,
        default=Path("Asset/LookDev/GroomShowcase/LocalCharacters/Props/Prop_FiligreeBrassLantern.glb"),
    )
    parser.add_argument(
        "--out-staff",
        type=Path,
        default=Path("Asset/LookDev/GroomShowcase/LocalCharacters/Props/Prop_CeremonialGoldStaff.glb"),
    )
    parser.add_argument(
        "--base-stage-scene",
        type=Path,
        default=Path("Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody_FawniaPBR_RunwayStage.metallic_scene.json"),
    )
    parser.add_argument(
        "--out-scene",
        type=Path,
        default=Path("Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody_FawniaPBR_RunwayHandrailProps.metallic_scene.json"),
    )
    args = parser.parse_args()

    s_rail = build_handrail_glb(args.out_handrail)
    print(f"[GenerateCharacterPropsGlb] Handrail  -> {s_rail['path']} ({s_rail['bytes']:,} B, {s_rail['tris']} tris)")

    s_ped = build_pedestals_glb(args.out_pedestals)
    print(f"[GenerateCharacterPropsGlb] Pedestals -> {s_ped['path']} ({s_ped['bytes']:,} B, {s_ped['tris']} tris)")

    s_lan = build_lantern_glb(args.out_lantern)
    print(f"[GenerateCharacterPropsGlb] Lantern   -> {s_lan['path']} ({s_lan['bytes']:,} B, {s_lan['tris']} tris)")

    s_stf = build_staff_glb(args.out_staff)
    print(f"[GenerateCharacterPropsGlb] Staff     -> {s_stf['path']} ({s_stf['bytes']:,} B, {s_stf['tris']} tris)")

    if args.base_stage_scene.is_file():
        parent = args.out_scene.parent
        compose_interactive_scene(
            args.base_stage_scene,
            args.out_handrail.relative_to(parent).as_posix(),
            args.out_pedestals.relative_to(parent).as_posix(),
            args.out_lantern.relative_to(parent).as_posix(),
            args.out_staff.relative_to(parent).as_posix(),
            args.out_scene,
        )
        print(f"[GenerateCharacterPropsGlb] Composed interactive scene -> {args.out_scene}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
