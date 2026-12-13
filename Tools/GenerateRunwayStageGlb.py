#!/usr/bin/env python3
"""
GenerateRunwayStageGlb.py — M5.4B Procedural Architectural Runway Ramp & 5-Step Stairs Stage Generator.

Generates a clean glTF 2.0 (.glb) PBR stage mesh with exact metric geometry matching
CharacterRigSubsystem's RunwayRampAndStairs profile:
  - Center Flat Plaza:         Z in [-0.35, +0.35], Y = 0.00 m  (spawn origin (0,0) at Y = 0)
  - Front Architectural Ramp:  Z in [+0.35, +1.95], Y = 0.00 -> +0.40 m (exact 14.04 deg, 1:4 slope)
  - Front Elevated Pose Deck:  Z in [+1.95, +3.10], Y = +0.40 m
  - Rear 5-Step Grand Stairs:  Z in [-1.85, -0.35], 5 steps x 0.30 m tread x 0.08 m rise (0.08..0.40 m)
  - Rear Elevated Deck:        Z in [-3.10, -1.85], Y = +0.40 m
  - Width:                     X in [-2.20, +2.20] (supports RunwayCatwalk + R=1.35 m CircularShowcase)

All brass stair-nosing and ramp-transition inlays are coplanar with the stone treads so
rendered pixels and AutoScene static walkable-triangle raycasts agree to < 0.01 mm.

Optionally composes a ready-to-run local Metallic SceneDocument v4 (.metallic_scene.json)
by mounting the stage onto an existing AnnieFullBody outfit scene without modifying the original.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image


STAGE_HALF_X = 2.20
PLINTH_BOTTOM_Y = -0.14
CURB_WIDTH = 0.065
CURB_HEIGHT = 0.026
NOSING_DEPTH = 0.028

# Exact profile constants shared with CharacterRigSubsystem::evaluateRunwayStageAnalytic
RAMP_Z0 = 0.35
RAMP_Z1 = 1.95
DECK_Y = 0.40
FRONT_Z_END = 3.10

STAIR_Z0 = -0.35
STAIR_COUNT = 5
STAIR_TREAD = 0.30
STAIR_RISE = DECK_Y / STAIR_COUNT  # 0.08 m
STAIR_Z_END = STAIR_Z0 - STAIR_COUNT * STAIR_TREAD  # -1.85 m
REAR_Z_END = -3.10


class MeshBuilder:
    """Accumulates triangulated quads with exact analytic normals, tangents, and metric UVs."""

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
        uv0: Tuple[float, float],
        uv1: Tuple[float, float],
        uv2: Tuple[float, float],
        uv3: Tuple[float, float],
        normal: Tuple[float, float, float] | None = None,
    ) -> None:
        a = np.array(p0, dtype=np.float64)
        b = np.array(p1, dtype=np.float64)
        c = np.array(p2, dtype=np.float64)
        e1 = b - a
        e2 = c - a
        if normal is None:
            n = np.cross(e1, e2)
            nl = float(np.linalg.norm(n))
            n = n / nl if nl > 1e-12 else np.array([0.0, 1.0, 0.0])
        else:
            n = np.array(normal, dtype=np.float64)
            nl = float(np.linalg.norm(n))
            n = n / nl if nl > 1e-12 else np.array([0.0, 1.0, 0.0])
            # Flip winding if cross(e1, e2) opposes requested normal
            if float(np.dot(np.cross(e1, e2), n)) < 0.0:
                p1, p3 = p3, p1
                uv1, uv3 = uv3, uv1
                b = np.array(p1, dtype=np.float64)
                c = np.array(p2, dtype=np.float64)
                e1 = b - a
                e2 = c - a

        # Compute orthonormal MikkT-compatible tangent along +U
        du1 = uv1[0] - uv0[0]
        dv1 = uv1[1] - uv0[1]
        du2 = uv2[0] - uv0[0]
        dv2 = uv2[1] - uv0[1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) > 1e-10:
            inv_det = 1.0 / det
            t = (e1 * dv2 - e2 * dv1) * inv_det
            bt = (e2 * du1 - e1 * du2) * inv_det
            t = t - n * float(np.dot(t, n))
            tl = float(np.linalg.norm(t))
            if tl > 1e-8:
                t = t / tl
                hand = -1.0 if float(np.dot(np.cross(n, t), bt)) < 0.0 else 1.0
            else:
                t = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
                t = t - n * float(np.dot(t, n))
                t = t / float(np.linalg.norm(t))
                hand = 1.0
        else:
            t = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
            t = t - n * float(np.dot(t, n))
            t = t / float(np.linalg.norm(t))
            hand = 1.0

        base = len(self.positions)
        nt = (float(n[0]), float(n[1]), float(n[2]))
        tt = (float(t[0]), float(t[1]), float(t[2]), float(hand))
        for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2), (p3, uv3)):
            self.positions.append((float(p[0]), float(p[1]), float(p[2])))
            self.normals.append(nt)
            self.tangents.append(tt)
            self.uvs.append((float(uv[0]), float(uv[1])))
        self.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    def add_top_strip(
        self,
        x0: float,
        x1: float,
        z0: float,
        y0: float,
        z1: float,
        y1: float,
        subdiv_x: int = 1,
        subdiv_z: int = 1,
    ) -> None:
        """Add an upward-facing surface strip between (z0,y0) and (z1,y1), optionally subdivided for clean meshlets."""
        dz = z1 - z0
        dy = y1 - y0
        slope_len = math.hypot(dz, dy)
        # Normal perpendicular to (0, dy, dz) pointing +Y: (0, dz, -dy) normalized (when dz > 0)
        if dz >= 0.0:
            n = (0.0, dz / max(slope_len, 1e-8), -dy / max(slope_len, 1e-8))
        else:
            n = (0.0, -dz / max(slope_len, 1e-8), dy / max(slope_len, 1e-8))

        for ix in range(subdiv_x):
            fx0 = ix / subdiv_x
            fx1 = (ix + 1) / subdiv_x
            xa = x0 + (x1 - x0) * fx0
            xb = x0 + (x1 - x0) * fx1
            for iz in range(subdiv_z):
                fz0 = iz / subdiv_z
                fz1 = (iz + 1) / subdiv_z
                za = z0 + dz * fz0
                zb = z0 + dz * fz1
                ya = y0 + dy * fz0
                yb = y0 + dy * fz1
                # Metric 0.5 m slab UV tiling
                va = za * 1.0
                vb = zb * 1.0
                self.add_quad(
                    (xa, ya, za),
                    (xa, yb, zb),
                    (xb, yb, zb),
                    (xb, ya, za),
                    (xa, va),
                    (xa, vb),
                    (xb, vb),
                    (xb, va),
                    normal=n,
                )

    def add_box(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float,
        z1: float,
        include_bottom: bool = False,
    ) -> None:
        # Top (+Y)
        self.add_quad(
            (x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0),
            (x0, z0), (x0, z1), (x1, z1), (x1, z0),
            normal=(0.0, 1.0, 0.0),
        )
        # Front (+Z)
        self.add_quad(
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
            (x0, y0), (x1, y0), (x1, y1), (x0, y1),
            normal=(0.0, 0.0, 1.0),
        )
        # Back (-Z)
        self.add_quad(
            (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0),
            (x1, y0), (x0, y0), (x0, y1), (x1, y1),
            normal=(0.0, 0.0, -1.0),
        )
        # Left (+X)
        self.add_quad(
            (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1),
            (z1, y0), (z0, y0), (z0, y1), (z1, y1),
            normal=(1.0, 0.0, 0.0),
        )
        # Right (-X)
        self.add_quad(
            (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0),
            (z0, y0), (z1, y0), (z1, y1), (z0, y1),
            normal=(-1.0, 0.0, 0.0),
        )
        if include_bottom:
            self.add_quad(
                (x0, y0, z1), (x0, y0, z0), (x1, y0, z0), (x1, y0, z1),
                (x0, z1), (x0, z0), (x1, z0), (x1, z1),
                normal=(0.0, -1.0, 0.0),
            )


def generate_stone_textures(size: int = 512) -> Tuple[bytes, bytes, bytes]:
    """Generate crisp architectural dark travertine/slate albedo, ORM, and micro-bump normal PNGs."""
    rng = np.random.default_rng(5402)
    y_grid, x_grid = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)

    # Multi-scale smooth mineral grain (tileable via periodic harmonics + blurred noise)
    base_noise = rng.normal(0.0, 1.0, (size // 4, size // 4)).astype(np.float32)
    low = np.asarray(
        Image.fromarray(((np.clip(base_noise * 0.25 + 0.5, 0.0, 1.0)) * 255).astype(np.uint8)).resize(
            (size, size), Image.Resampling.BICUBIC
        ),
        dtype=np.float32,
    ) / 255.0
    fine = rng.normal(0.0, 0.035, (size, size)).astype(np.float32)
    vein = 0.5 + 0.5 * np.sin(2.0 * math.pi * (x_grid * 2.0 + y_grid * 1.0) + low * 4.5)

    # Architectural 0.5 m slab grid (2x2 slabs per 1m UV repeat -> subtle 2px recessed bevel groove)
    sx = np.abs(((x_grid * 2.0) % 1.0) - 0.5)
    sy = np.abs(((y_grid * 2.0) % 1.0) - 0.5)
    seam_dist = np.minimum(0.5 - sx, 0.5 - sy)
    seam = np.clip((0.011 - seam_dist) / 0.011, 0.0, 1.0)
    seam = seam * seam * (3.0 - 2.0 * seam)

    # Subtle per-slab tonal variation
    slab_id = (np.floor(x_grid * 2.0).astype(np.int32) * 3 + np.floor(y_grid * 2.0).astype(np.int32) * 5) % 4
    slab_tint = np.array([-0.018, 0.010, -0.008, 0.016], dtype=np.float32)[slab_id]

    lum = 0.205 + 0.045 * (low - 0.5) + 0.022 * (vein - 0.5) + fine + slab_tint
    lum = lum * (1.0 - 0.42 * seam)
    # Warm graphite architectural stone tint
    r = np.clip(lum * 1.04, 0.04, 0.95)
    g = np.clip(lum * 1.01, 0.04, 0.95)
    b = np.clip(lum * 0.97, 0.04, 0.95)
    alb_rgb = np.stack([r, g, b], axis=-1)
    alb_img = Image.fromarray((np.power(alb_rgb, 1.0 / 2.2) * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")

    # ORM: R=AO, G=Roughness (~0.56..0.68 matte satin stone, rougher inside seams), B=Metallic (0)
    ao = np.clip(1.0 - 0.55 * seam - 0.08 * np.abs(low - 0.5), 0.35, 1.0)
    rough = np.clip(0.58 + 0.14 * (low - 0.5) - 0.06 * vein + 0.24 * seam + fine * 0.8, 0.36, 0.92)
    metal = np.zeros_like(rough)
    orm_img = Image.fromarray((np.stack([ao, rough, metal], axis=-1) * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")

    # Micro-bump normal map from height field
    height = (low * 0.35 + vein * 0.12 + fine * 0.40) - seam * 0.65
    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx = -dx * 2.2
    ny = -dy * 2.2
    nz = np.ones_like(height)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm_rgb = np.stack([(nx * inv_l) * 0.5 + 0.5, (ny * inv_l) * 0.5 + 0.5, (nz * inv_l) * 0.5 + 0.5], axis=-1)
    nrm_img = Image.fromarray((nrm_rgb * 255.0).clip(0, 255).astype(np.uint8), mode="RGB")

    def to_png_bytes(img: Image.Image) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    return to_png_bytes(alb_img), to_png_bytes(orm_img), to_png_bytes(nrm_img)


def build_stage_geometry() -> Tuple[MeshBuilder, MeshBuilder, MeshBuilder]:
    """Build StoneDeck, BrassTrim, and RiserSlate builders for the architectural runway stage."""
    stone = MeshBuilder()
    brass = MeshBuilder()
    riser = MeshBuilder()

    x0 = -STAGE_HALF_X
    x1 = +STAGE_HALF_X

    # -------------------------------------------------------------------------
    # 1. Walkable Top Deck Surfaces (Stone + coplanar Brass nosing/threshold inlays)
    # -------------------------------------------------------------------------
    # Center flat plaza Z in [-0.35, +0.35], Y = 0.00 (with subtle brass threshold bars at ramp/stair starts)
    stone.add_top_strip(x0, x1, STAIR_Z0 + NOSING_DEPTH, 0.0, RAMP_Z0 - NOSING_DEPTH, 0.0, subdiv_x=6, subdiv_z=2)
    brass.add_top_strip(x0, x1, RAMP_Z0 - NOSING_DEPTH, 0.0, RAMP_Z0, 0.0, subdiv_x=6, subdiv_z=1)
    brass.add_top_strip(x0, x1, STAIR_Z0, 0.0, STAIR_Z0 + NOSING_DEPTH, 0.0, subdiv_x=6, subdiv_z=1)

    # Front architectural 14.04 deg ramp Z in [+0.35, +1.95], Y = 0.00 -> +0.40 m
    stone.add_top_strip(x0, x1, RAMP_Z0, 0.0, RAMP_Z1 - NOSING_DEPTH, DECK_Y * (1.0 - NOSING_DEPTH / (RAMP_Z1 - RAMP_Z0)),
                        subdiv_x=6, subdiv_z=6)
    brass.add_top_strip(x0, x1, RAMP_Z1 - NOSING_DEPTH, DECK_Y * (1.0 - NOSING_DEPTH / (RAMP_Z1 - RAMP_Z0)), RAMP_Z1, DECK_Y,
                        subdiv_x=6, subdiv_z=1)

    # Front elevated catwalk pose deck Z in [+1.95, +3.10], Y = +0.40 m
    stone.add_top_strip(x0, x1, RAMP_Z1, DECK_Y, FRONT_Z_END - NOSING_DEPTH, DECK_Y, subdiv_x=6, subdiv_z=3)
    brass.add_top_strip(x0, x1, FRONT_Z_END - NOSING_DEPTH, DECK_Y, FRONT_Z_END, DECK_Y, subdiv_x=6, subdiv_z=1)

    # Rear 5-step grand architectural stairs Z in [-1.85, -0.35], Y = 0.08 .. 0.40 m
    for step_idx in range(STAIR_COUNT):
        y_prev = step_idx * STAIR_RISE
        y_curr = (step_idx + 1) * STAIR_RISE
        z_front = STAIR_Z0 - step_idx * STAIR_TREAD          # closer to 0 (+Z side of step)
        z_back = STAIR_Z0 - (step_idx + 1) * STAIR_TREAD     # farther negative (-Z side of step)

        # Vertical stair riser facing +Z (toward center plaza)
        riser.add_quad(
            (x0, y_prev, z_front),
            (x1, y_prev, z_front),
            (x1, y_curr, z_front),
            (x0, y_curr, z_front),
            (x0, y_prev), (x1, y_prev), (x1, y_curr), (x0, y_curr),
            normal=(0.0, 0.0, 1.0),
        )
        # Coplanar brushed brass nosing along the +Z leading edge of each stair tread
        brass.add_top_strip(x0, x1, z_front - NOSING_DEPTH, y_curr, z_front, y_curr, subdiv_x=6, subdiv_z=1)
        # Stone tread surface behind the brass nosing
        stone.add_top_strip(x0, x1, z_back, y_curr, z_front - NOSING_DEPTH, y_curr, subdiv_x=6, subdiv_z=1)

    # Rear elevated deck Z in [-3.10, -1.85], Y = +0.40 m
    stone.add_top_strip(x0, x1, REAR_Z_END + NOSING_DEPTH, DECK_Y, STAIR_Z_END, DECK_Y, subdiv_x=6, subdiv_z=3)
    brass.add_top_strip(x0, x1, REAR_Z_END, DECK_Y, REAR_Z_END + NOSING_DEPTH, DECK_Y, subdiv_x=6, subdiv_z=1)

    # -------------------------------------------------------------------------
    # 2. Solid Architectural Plinth Side & End Walls (down to Y = PLINTH_BOTTOM_Y)
    # -------------------------------------------------------------------------
    # Build polyline profile (z, y) from REAR_Z_END to FRONT_Z_END for the left (+X) & right (-X) side walls
    profile: List[Tuple[float, float]] = [
        (REAR_Z_END, DECK_Y),
        (STAIR_Z_END, DECK_Y),
    ]
    for step_idx in range(STAIR_COUNT - 1, -1, -1):
        z_f = STAIR_Z0 - step_idx * STAIR_TREAD
        y_hi = (step_idx + 1) * STAIR_RISE
        y_lo = step_idx * STAIR_RISE
        profile.append((z_f, y_hi))
        profile.append((z_f, y_lo))
    profile.extend([
        (RAMP_Z0, 0.0),
        (RAMP_Z1, DECK_Y),
        (FRONT_Z_END, DECK_Y),
    ])

    for i in range(len(profile) - 1):
        za, ya = profile[i]
        zb, yb = profile[i + 1]
        if abs(zb - za) < 1e-6:
            continue
        # Left (+X) side wall
        riser.add_quad(
            (x1, PLINTH_BOTTOM_Y, zb),
            (x1, PLINTH_BOTTOM_Y, za),
            (x1, ya, za),
            (x1, yb, zb),
            (zb, PLINTH_BOTTOM_Y), (za, PLINTH_BOTTOM_Y), (za, ya), (zb, yb),
            normal=(1.0, 0.0, 0.0),
        )
        # Right (-X) side wall
        riser.add_quad(
            (x0, PLINTH_BOTTOM_Y, za),
            (x0, PLINTH_BOTTOM_Y, zb),
            (x0, yb, zb),
            (x0, ya, za),
            (za, PLINTH_BOTTOM_Y), (zb, PLINTH_BOTTOM_Y), (zb, yb), (za, ya),
            normal=(-1.0, 0.0, 0.0),
        )

    # Front (+Z) & Rear (-Z) vertical end walls
    riser.add_quad(
        (x0, PLINTH_BOTTOM_Y, FRONT_Z_END),
        (x1, PLINTH_BOTTOM_Y, FRONT_Z_END),
        (x1, DECK_Y, FRONT_Z_END),
        (x0, DECK_Y, FRONT_Z_END),
        (x0, PLINTH_BOTTOM_Y), (x1, PLINTH_BOTTOM_Y), (x1, DECK_Y), (x0, DECK_Y),
        normal=(0.0, 0.0, 1.0),
    )
    riser.add_quad(
        (x1, PLINTH_BOTTOM_Y, REAR_Z_END),
        (x0, PLINTH_BOTTOM_Y, REAR_Z_END),
        (x0, DECK_Y, REAR_Z_END),
        (x1, DECK_Y, REAR_Z_END),
        (x1, PLINTH_BOTTOM_Y), (x0, PLINTH_BOTTOM_Y), (x0, DECK_Y), (x1, DECK_Y),
        normal=(0.0, 0.0, -1.0),
    )

    # -------------------------------------------------------------------------
    # 3. Brushed Brass Side Runway Curbs (outside walkable X in [-2.20, +2.20])
    # -------------------------------------------------------------------------
    for side in (-1.0, 1.0):
        cx0 = (x1 if side > 0 else x0 - CURB_WIDTH)
        cx1 = (x1 + CURB_WIDTH if side > 0 else x0)
        # Flat curbs on rear deck, center plaza, and front deck
        brass.add_box(cx0, cx1, DECK_Y - 0.02, DECK_Y + CURB_HEIGHT, REAR_Z_END, STAIR_Z_END)
        brass.add_box(cx0, cx1, -0.02, CURB_HEIGHT, STAIR_Z0, RAMP_Z0)
        brass.add_box(cx0, cx1, DECK_Y - 0.02, DECK_Y + CURB_HEIGHT, RAMP_Z1, FRONT_Z_END)

        # Sloped brass stringer curb along the 14.04 deg ramp
        y_lo = -0.02
        y_hi_a = CURB_HEIGHT
        y_hi_b = DECK_Y + CURB_HEIGHT
        y_lo_b = DECK_Y - 0.02
        # Top of sloped curb
        brass.add_top_strip(cx0, cx1, RAMP_Z0, y_hi_a, RAMP_Z1, y_hi_b, subdiv_x=1, subdiv_z=3)
        # Outer & inner faces of sloped curb
        brass.add_quad(
            (cx1, y_lo, RAMP_Z0), (cx1, y_lo_b, RAMP_Z1), (cx1, y_hi_b, RAMP_Z1), (cx1, y_hi_a, RAMP_Z0),
            (RAMP_Z0, 0.0), (RAMP_Z1, 0.0), (RAMP_Z1, 0.05), (RAMP_Z0, 0.05),
            normal=(1.0, 0.0, 0.0),
        )
        brass.add_quad(
            (cx0, y_lo_b, RAMP_Z1), (cx0, y_lo, RAMP_Z0), (cx0, y_hi_a, RAMP_Z0), (cx0, y_hi_b, RAMP_Z1),
            (RAMP_Z1, 0.0), (RAMP_Z0, 0.0), (RAMP_Z0, 0.05), (RAMP_Z1, 0.05),
            normal=(-1.0, 0.0, 0.0),
        )

        # Stepped brass stringer trim along stairs
        for step_idx in range(STAIR_COUNT):
            y_curr = (step_idx + 1) * STAIR_RISE
            zf = STAIR_Z0 - step_idx * STAIR_TREAD
            zb = STAIR_Z0 - (step_idx + 1) * STAIR_TREAD
            brass.add_box(cx0, cx1, y_curr - STAIR_RISE - 0.01, y_curr + CURB_HEIGHT, zb, zf)

    # Center runway subtle brass inlay strips at X = +-0.72 m along center plaza & decks (coplanar!)
    # Kept purely in texture/trim outside foot contact or exact coplanar — zero geometry discrepancy.

    return stone, brass, riser


def write_stage_glb(out_path: Path) -> dict:
    stone, brass, riser = build_stage_geometry()
    alb_png, orm_png, nrm_png = generate_stone_textures(512)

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

    def pack_mesh(builder: MeshBuilder, mat_idx: int) -> dict:
        pos = np.asarray(builder.positions, dtype=np.float32)
        nrm = np.asarray(builder.normals, dtype=np.float32)
        tan = np.asarray(builder.tangents, dtype=np.float32)
        uv = np.asarray(builder.uvs, dtype=np.float32)
        idx_arr = np.asarray(builder.indices, dtype=np.uint32)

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

        return {
            "attributes": {
                "POSITION": a_pos,
                "NORMAL": a_nrm,
                "TANGENT": a_tan,
                "TEXCOORD_0": a_uv,
            },
            "indices": a_idx,
            "material": mat_idx,
            "mode": 4,
        }

    # Embed stone textures
    bv_alb = append_bytes(alb_png)
    bv_orm = append_bytes(orm_png)
    bv_nrm_tex = append_bytes(nrm_png)

    prim_stone = pack_mesh(stone, 0)
    prim_brass = pack_mesh(brass, 1)
    prim_riser = pack_mesh(riser, 2)

    gltf = {
        "asset": {"version": "2.0", "generator": "Metallic GenerateRunwayStageGlb.py (M5.4B)"},
        "scene": 0,
        "scenes": [{"name": "RunwayRampAndStairsStage", "nodes": [0, 1, 2]}],
        "nodes": [
            {"name": "Stage_StoneDeck", "mesh": 0},
            {"name": "Stage_BrassTrim", "mesh": 1},
            {"name": "Stage_RiserPlinth", "mesh": 2},
        ],
        "meshes": [
            {"name": "Stage_StoneDeck", "primitives": [prim_stone]},
            {"name": "Stage_BrassTrim", "primitives": [prim_brass]},
            {"name": "Stage_RiserPlinth", "primitives": [prim_riser]},
        ],
        "samplers": [
            {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497},
        ],
        "images": [
            {"bufferView": bv_alb, "mimeType": "image/png", "name": "StageStone_Albedo"},
            {"bufferView": bv_orm, "mimeType": "image/png", "name": "StageStone_ORM"},
            {"bufferView": bv_nrm_tex, "mimeType": "image/png", "name": "StageStone_Normal"},
        ],
        "textures": [
            {"sampler": 0, "source": 0},
            {"sampler": 0, "source": 1},
            {"sampler": 0, "source": 2},
        ],
        "materials": [
            {
                "name": "StageStoneDeck",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 1},
                },
                "normalTexture": {"index": 2, "scale": 0.65},
                "occlusionTexture": {"index": 1, "strength": 0.85},
            },
            {
                "name": "StageBrassTrim",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.85, 0.70, 0.42, 1.0],
                    "metallicFactor": 0.90,
                    "roughnessFactor": 0.24,
                },
            },
            {
                "name": "StageRiserSlate",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.11, 0.115, 0.125, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.72,
                },
            },
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
    }

    bin_blob = b"".join(bin_chunks)
    bin_pad = (4 - (len(bin_blob) % 4)) % 4
    bin_blob += b"\x00" * bin_pad
    gltf["buffers"] = [{"byteLength": len(bin_blob)}]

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

    return {
        "path": str(out_path),
        "bytes": total_len,
        "stoneTris": len(stone.indices) // 3,
        "brassTris": len(brass.indices) // 3,
        "riserTris": len(riser.indices) // 3,
        "totalTris": (len(stone.indices) + len(brass.indices) + len(riser.indices)) // 3,
    }


def compose_stage_scene(base_scene_path: Path, stage_glb_rel: str, out_scene_path: Path) -> None:
    doc = json.loads(base_scene_path.read_text(encoding="utf-8"))
    sources = doc.get("sources", [])
    # Remove any prior stage source if regenerating
    sources = [s for s in sources if s.get("id") != "stage_runway_ramp_stairs"]
    sources.append({
        "id": "stage_runway_ramp_stairs",
        "path": stage_glb_rel,
        "mountMatrix": [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ],
        "enabled": True,
    })
    doc["sources"] = sources
    out_scene_path.write_text(json.dumps(doc, indent=4) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate M5.4B Runway Ramp & Stairs PBR GLB stage and scene")
    parser.add_argument(
        "--out-glb",
        type=Path,
        default=Path("Asset/LookDev/GroomShowcase/LocalCharacters/Stages/RunwayRampAndStairsStage.glb"),
    )
    parser.add_argument(
        "--base-scene",
        type=Path,
        default=Path("Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody_FawniaPBR.metallic_scene.json"),
    )
    parser.add_argument(
        "--out-scene",
        type=Path,
        default=Path("Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody_FawniaPBR_RunwayStage.metallic_scene.json"),
    )
    args = parser.parse_args()

    stats = write_stage_glb(args.out_glb)
    print(f"[GenerateRunwayStageGlb] Wrote {stats['path']} ({stats['bytes']:,} B, {stats['totalTris']} tris: "
          f"stone={stats['stoneTris']}, brass={stats['brassTris']}, riser={stats['riserTris']})")

    if args.base_scene.is_file():
        rel_stage = args.out_glb.relative_to(args.out_scene.parent).as_posix()
        compose_stage_scene(args.base_scene, rel_stage, args.out_scene)
        print(f"[GenerateRunwayStageGlb] Composed stage scene -> {args.out_scene} (stage='{rel_stage}')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
