#!/usr/bin/env python3
"""
Generate Metallic's dedicated Clearcoat Showcase (8 physically distinct clearcoat materials
inspired by Adobe Substance 3D Painter's pbr-car-paint.glsl, pbr-coated.glsl, and coated
industrial/automotive archetypes), along with a sculpted procedural Automotive Speedform
mesh (ClearcoatSpeedform.bin) and a 4x2 LookDev gallery.

All materials are authored as native Metallic MaterialGraph JSONs (exercising DualSlab Layer,
Beer-Lambert opticalDepth absorption, dual independent normal bases firstNormalTS/secondNormalTS,
high-IOR dielectric coats, satin frosted coats, micro-flake bases, and 3-Slab bounded trees)
and compiled via MetallicMaterialCompile.exe. No proprietary Adobe binaries or textures are copied.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMPILER = REPO / "build-relwithdebinfo" / "Source" / "MetallicMaterialCompile.exe"
MATERIAL_OUT_DIR = REPO / "Asset" / "Materials" / "ClearcoatLibrary"
SHOWCASE_OUT_DIR = REPO / "Asset" / "LookDev" / "ClearcoatShowcase"


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb_lin(r: float, g: float, b: float, a: float = 1.0) -> list[float]:
    return [round(srgb_to_linear(r), 4), round(srgb_to_linear(g), 4), round(srgb_to_linear(b), 4), a]


class GraphBuilder:
    def __init__(self) -> None:
        self._next_id = 1
        self.nodes: list[dict] = []

    def _alloc_id(self) -> int:
        nid = self._next_id
        self._next_id += 1
        return nid

    def _add(self, node: dict) -> dict:
        self.nodes.append(node)
        return {"node": node["id"]}

    def param_color(self, slot: int, name: str, rgba: list[float], x: float = 20, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Parameter",
            "slot": slot,
            "name": name,
            "paramType": "color",
            "default": rgba,
            "position": [x, y],
            "inputs": {},
        })

    def param_vector(self, slot: int, name: str, xyzw: list[float], x: float = 20, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Parameter",
            "slot": slot,
            "name": name,
            "paramType": "vector",
            "default": xyzw,
            "position": [x, y],
            "inputs": {},
        })

    def param_scalar(
        self,
        slot: int,
        name: str,
        val: float,
        min_v: float = 0.0,
        max_v: float = 1.0,
        x: float = 20,
        y: float = 0,
    ) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Parameter",
            "slot": slot,
            "name": name,
            "paramType": "scalar",
            "min": min_v,
            "max": max_v,
            "default": [val, val, val, val],
            "position": [x, y],
            "inputs": {},
        })

    def uv(self, x: float = 20, y: float = 480) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "UV",
            "position": [x, y],
            "inputs": {},
        })

    def swizzle(self, val, comps: str, x: float = 220, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Swizzle",
            "components": comps,
            "position": [x, y],
            "inputs": {"value": val},
        })

    def math(self, op: str, a, b=0.0, t=0.0, x: float = 360, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Math",
            "operation": op,
            "position": [x, y],
            "inputs": {"a": a, "b": b, "t": t},
        })

    def noise2d(self, uv_in, scale=8.0, x: float = 360, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Noise2D",
            "position": [x, y],
            "inputs": {"uv": uv_in, "scale": scale},
        })

    def slab(
        self,
        diffuse,
        f0=None,
        f90=None,
        roughness=0.5,
        anisotropy=0.0,
        optical_depth=None,
        fuzz_weight=0.0,
        fuzz_color=None,
        fuzz_roughness=0.5,
        normal_ts=None,
        x: float = 760,
        y: float = 0,
    ) -> dict:
        inputs = {
            "diffuseAlbedo": diffuse,
            "f0": f0 if f0 is not None else [0.04, 0.04, 0.04, 0.0],
            "f90": f90 if f90 is not None else [1.0, 1.0, 1.0, 0.0],
            "roughness": roughness,
            "anisotropy": anisotropy,
            "opticalDepth": optical_depth if optical_depth is not None else [0.0, 0.0, 0.0, 0.0],
            "fuzzWeight": fuzz_weight,
            "fuzzColor": fuzz_color if fuzz_color is not None else [1.0, 1.0, 1.0, 0.0],
            "fuzzRoughness": fuzz_roughness,
        }
        if normal_ts is not None:
            inputs["normalTS"] = normal_ts
        return self._add({
            "id": self._alloc_id(),
            "kind": "Slab",
            "position": [x, y],
            "inputs": inputs,
        })

    def mix_slab(self, a, b, weight, x: float = 980, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Mix",
            "position": [x, y],
            "inputs": {"a": a, "b": b, "weight": weight},
        })

    def layer_slab(self, top, bottom, x: float = 980, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Layer",
            "position": [x, y],
            "inputs": {"a": top, "b": bottom},
        })

    def finish(self, surface, emissive=0.0, coverage=1.0, x: float = 1240, y: float = 0) -> dict:
        out_id = self._alloc_id()
        self.nodes.append({
            "id": out_id,
            "kind": "Output",
            "position": [x, y],
            "inputs": {"surface": surface, "emissive": emissive, "coverage": coverage},
        })
        return {
            "type": "Metallic.MaterialGraph",
            "version": 1,
            "nodes": self.nodes,
            "output": out_id,
        }


# ---------------------------------------------------------------------------
# 8 High-Order Clearcoat Materials
# ---------------------------------------------------------------------------

def build_clearcoat_candy_red_flake() -> dict:
    # Ref: Substance Painter pbr-car-paint.glsl + Aluminium Anodized Red.spsm
    # DualSlab Layer: Orange-peel crimson-absorbing clearcoat over tilted metallic aluminum flakes!
    g = GraphBuilder()
    flake_f0 = g.param_color(0, "Metallic Flake F0", [0.92, 0.22, 0.16, 1.0], 20, 0)
    coat_depth = g.param_vector(1, "Coat Optical Depth", [0.03, 0.34, 0.40, 0.0], 20, 100)
    coat_rough = g.param_scalar(2, "Coat Roughness", 0.02, 0.005, 0.25, 20, 200)
    flake_rough = g.param_scalar(3, "Flake Roughness", 0.24, 0.06, 0.60, 20, 300)
    orange_peel = g.param_scalar(4, "Orange Peel Strength", 0.025, 0.0, 0.15, 20, 400)
    uv = g.uv(20, 520)
    # Top clearcoat subtle automotive orange-peel normal
    op_x = g.noise2d(uv, 26.0, 220, 460)
    op_y = g.noise2d(uv, 31.0, 220, 540)
    coat_normal = g.math(
        "vec3",
        g.math("multiply", g.math("subtract", op_x, 0.5, 0.0, 380, 460), orange_peel, 0.0, 540, 460),
        g.math("multiply", g.math("subtract", op_y, 0.5, 0.0, 380, 540), orange_peel, 0.0, 540, 540),
        1.0,
        720,
        500,
    )
    # Underlying sparkling metallic micro-flakes normal (distinct secondNormalTS!)
    fl_x = g.noise2d(uv, 160.0, 220, 640)
    fl_y = g.noise2d(uv, 173.0, 220, 720)
    flake_normal = g.math(
        "vec3",
        g.math("multiply", g.math("subtract", fl_x, 0.5, 0.0, 380, 640), 0.24, 0.0, 540, 640),
        g.math("multiply", g.math("subtract", fl_y, 0.5, 0.0, 380, 720), 0.24, 0.0, 540, 720),
        1.0,
        720,
        680,
    )
    flake_glint = g.math("lerp", 0.84, 1.12, fl_x, 540, 220)
    base_f0 = g.math("saturate", g.math("multiply", flake_f0, flake_glint, 0.0, 720, 120), 0.0, 0.0, 880, 120)
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.046, 0.046, 0.046, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=coat_rough,
        optical_depth=coat_depth,
        normal_ts=coat_normal,
        x=1060,
        y=60,
    )
    base_slab = g.slab(
        diffuse=[0.14, 0.005, 0.005, 0.0],
        f0=base_f0,
        f90=[1.0, 0.45, 0.35, 0.0],
        roughness=flake_rough,
        normal_ts=flake_normal,
        x=1060,
        y=340,
    )
    return g.finish(g.layer_slab(coat_slab, base_slab, x=1340, y=180), x=1600, y=180)


def build_clearcoat_emerald_pearl() -> dict:
    # Ref: Substance Painter pbr-car-paint.glsl (Aston-style iridescent Emerald-Gold Pearl Clearcoat)
    g = GraphBuilder()
    base_f0 = g.param_color(0, "Emerald Base F0", [0.16, 0.68, 0.38, 1.0], 20, 0)
    pearl_f90 = g.param_color(1, "Gold Pearl Flop F90", [0.96, 0.86, 0.32, 1.0], 20, 100)
    coat_depth = g.param_vector(2, "Emerald Coat Depth", [0.32, 0.04, 0.14, 0.0], 20, 200)
    coat_rough = g.param_scalar(3, "Coat Roughness", 0.018, 0.005, 0.25, 20, 300)
    flake_rough = g.param_scalar(4, "Pearl Roughness", 0.28, 0.08, 0.60, 20, 400)
    uv = g.uv(20, 520)
    fl1 = g.noise2d(uv, 145.0, 220, 500)
    fl2 = g.noise2d(uv, 159.0, 220, 580)
    flake_normal = g.math(
        "vec3",
        g.math("multiply", g.math("subtract", fl1, 0.5, 0.0, 380, 500), 0.20, 0.0, 540, 500),
        g.math("multiply", g.math("subtract", fl2, 0.5, 0.0, 380, 580), 0.20, 0.0, 540, 580),
        1.0,
        720,
        540,
    )
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.048, 0.048, 0.048, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=coat_rough,
        optical_depth=coat_depth,
        x=980,
        y=60,
    )
    base_slab = g.slab(
        diffuse=[0.006, 0.08, 0.045, 0.0],
        f0=base_f0,
        f90=pearl_f90,
        roughness=flake_rough,
        normal_ts=flake_normal,
        x=980,
        y=340,
    )
    return g.finish(g.layer_slab(coat_slab, base_slab, x=1260, y=180), x=1520, y=180)


def build_clearcoat_midnight_sapphire_swirl() -> dict:
    # Ref: Substance Painter pbr-coated.glsl + Paint Subtle Scratched.spmsk
    # Deep metallic sapphire base under micro-scratched / car-wash swirl-marked clearcoat!
    g = GraphBuilder()
    sapphire_f0 = g.param_color(0, "Sapphire Metallic F0", [0.14, 0.32, 0.88, 1.0], 20, 0)
    coat_base_r = g.param_scalar(1, "Clean Coat Roughness", 0.02, 0.005, 0.25, 20, 100)
    swirl_r = g.param_scalar(2, "Swirl Scratch Roughness", 0.22, 0.05, 0.65, 20, 200)
    swirl_amt = g.param_scalar(3, "Swirl Density", 0.72, 0.0, 1.0, 20, 300)
    base_rough = g.param_scalar(4, "Base Metallic Roughness", 0.26, 0.08, 0.60, 20, 400)
    uv = g.uv(20, 520)
    # Fine multi-directional wash-swirl hairline scratches strictly in the top clearcoat!
    s1 = g.noise2d(uv, [95.0, 10.0, 1.0, 1.0], 220, 460)
    s2 = g.noise2d(uv, [12.0, 88.0, 1.0, 1.0], 220, 540)
    s3 = g.noise2d(uv, [42.0, 42.0, 1.0, 1.0], 220, 620)
    scratch = g.math("smoothstep", 0.68, 0.90, g.math("max", s1, s2, 0.0, 400, 500), 560, 500)
    swirl_mask = g.math("multiply", scratch, g.math("multiply", swirl_amt, g.math("smoothstep", 0.30, 0.75, s3, 400, 620), 0.0, 560, 620), 0.0, 720, 540)
    coat_rough_final = g.math("lerp", coat_base_r, swirl_r, swirl_mask, 880, 220)
    coat_normal = g.math(
        "vec3",
        g.math("multiply", g.math("subtract", s1, 0.5, 0.0, 540, 380), g.math("multiply", swirl_mask, 0.26, 0.0, 720, 380), 0.0, 880, 380),
        g.math("multiply", g.math("subtract", s2, 0.5, 0.0, 540, 440), g.math("multiply", swirl_mask, 0.26, 0.0, 720, 440), 0.0, 880, 440),
        1.0,
        1040,
        420,
    )
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.044, 0.044, 0.044, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=coat_rough_final,
        optical_depth=[0.24, 0.14, 0.02, 0.0],
        normal_ts=coat_normal,
        x=1220,
        y=60,
    )
    base_slab = g.slab(
        diffuse=[0.004, 0.015, 0.09, 0.0],
        f0=sapphire_f0,
        f90=[0.78, 0.88, 1.0, 0.0],
        roughness=base_rough,
        x=1220,
        y=340,
    )
    return g.finish(g.layer_slab(coat_slab, base_slab, x=1500, y=180), x=1760, y=180)


def build_clearcoat_matte_satin_stealth() -> dict:
    # Ref: Substance Painter pbr-coated.glsl (Frosted Satin "Frozen" Titanium Automotive Clearcoat)
    g = GraphBuilder()
    ti_f0 = g.param_color(0, "Gunmetal Titanium F0", [0.46, 0.49, 0.54, 1.0], 20, 0)
    coat_rough = g.param_scalar(1, "Satin Coat Roughness", 0.23, 0.08, 0.55, 20, 100)
    base_rough = g.param_scalar(2, "Metallic Base Roughness", 0.34, 0.10, 0.70, 20, 200)
    aniso = g.param_scalar(3, "Base Brushing Anisotropy", 0.55, -0.9, 0.9, 20, 300)
    frost_amp = g.param_scalar(4, "Micro-Frost Normal", 0.05, 0.0, 0.25, 20, 400)
    uv = g.uv(20, 520)
    # Fine frosted satin clearcoat micro-grain vs longitudinal brushed titanium underneath
    fr1 = g.noise2d(uv, 110.0, 220, 460)
    fr2 = g.noise2d(uv, 121.0, 220, 540)
    coat_normal = g.math(
        "vec3",
        g.math("multiply", g.math("subtract", fr1, 0.5, 0.0, 380, 460), frost_amp, 0.0, 540, 460),
        g.math("multiply", g.math("subtract", fr2, 0.5, 0.0, 380, 540), frost_amp, 0.0, 540, 540),
        1.0,
        720,
        500,
    )
    brush = g.noise2d(uv, [10.0, 96.0, 1.0, 1.0], 220, 640)
    base_normal = g.math(
        "vec3",
        0.0,
        g.math("multiply", g.math("subtract", brush, 0.5, 0.0, 420, 640), 0.18, 0.0, 580, 640),
        1.0,
        740,
        640,
    )
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.048, 0.048, 0.048, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=coat_rough,
        optical_depth=[0.04, 0.04, 0.045, 0.0],
        normal_ts=coat_normal,
        x=980,
        y=60,
    )
    base_slab = g.slab(
        diffuse=[0.015, 0.016, 0.019, 0.0],
        f0=ti_f0,
        f90=[0.95, 0.96, 1.0, 0.0],
        roughness=base_rough,
        anisotropy=aniso,
        normal_ts=base_normal,
        x=980,
        y=340,
    )
    return g.finish(g.layer_slab(coat_slab, base_slab, x=1260, y=180), x=1520, y=180)


def build_clearcoat_carbon_twill_gloss() -> dict:
    # Ref: Substance Painter carbon_fiber.sbsar + High-Gloss Automotive Clear Epoxy Resin
    # Textbook Dual Normal Basis: Glass-smooth coat over crisp 2x2 twill carbon weave + orthogonal anisotropy!
    g = GraphBuilder()
    carbon_f0 = g.param_color(0, "Carbon Fiber F0", [0.34, 0.35, 0.38, 1.0], 20, 0)
    weave_scale = g.param_scalar(1, "Twill Weave Scale", 160.0, 40.0, 320.0, 20, 100)
    coat_rough = g.param_scalar(2, "Epoxy Coat Roughness", 0.018, 0.005, 0.25, 20, 200)
    fiber_rough = g.param_scalar(3, "Fiber Roughness", 0.24, 0.06, 0.55, 20, 300)
    aniso_amp = g.param_scalar(4, "Fiber Anisotropy", 0.82, 0.0, 0.96, 20, 400)
    uv = g.uv(20, 520)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 560)
    us = g.math("multiply", u, weave_scale, 0.0, 320, 460)
    vs = g.math("multiply", v, weave_scale, 0.0, 320, 560)
    # 2x2 diagonal twill weave parity + embossed fiber normal underneath smooth resin
    sum_uv = g.math("add", us, vs, 0.0, 460, 460)
    diff_uv = g.math("multiply", g.math("subtract", us, vs, 0.0, 460, 560), 0.5, 0.0, 580, 560)
    twill_wave = g.math("multiply", g.math("sin", sum_uv, 0.0, 0.0, 620, 460), g.math("cos", diff_uv, 0.0, 0.0, 720, 560), 0.0, 860, 500)
    twill = g.math("smoothstep", -0.25, 0.25, twill_wave, 1000, 500)
    weave_f0 = g.math("lerp", g.math("multiply", carbon_f0, 0.20, 0.0, 480, 40), carbon_f0, twill, 1140, 100)
    weave_diff = g.math("lerp", [0.006, 0.006, 0.007, 0.0], [0.075, 0.078, 0.085, 0.0], twill, 1140, 200)
    weave_aniso = g.math("lerp", g.math("multiply", aniso_amp, -1.0, 0.0, 480, 360), aniso_amp, twill, 1140, 320)
    weave_normal = g.math(
        "vec3",
        g.math("multiply", g.math("cos", sum_uv, 0.0, 0.0, 620, 660), 0.34, 0.0, 800, 660),
        g.math("multiply", g.math("sin", diff_uv, 0.0, 0.0, 720, 740), 0.28, 0.0, 880, 740),
        1.0,
        1060,
        700,
    )
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.048, 0.048, 0.048, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=coat_rough,
        optical_depth=[0.02, 0.02, 0.025, 0.0],
        x=1340,
        y=60,
    )
    weave_slab = g.slab(
        diffuse=weave_diff,
        f0=weave_f0,
        f90=[0.95, 0.95, 0.98, 0.0],
        roughness=fiber_rough,
        anisotropy=weave_aniso,
        normal_ts=weave_normal,
        x=1340,
        y=340,
    )
    return g.finish(g.layer_slab(coat_slab, weave_slab, x=1620, y=180), x=1880, y=180)


def build_clearcoat_piano_wood_burl() -> dict:
    # Ref: Substance Painter wood_plain.sbsar + High-IOR Amber Piano Lacquer (Rolls-Royce / Steinway trim)
    g = GraphBuilder()
    wood_light = g.param_color(0, "Burl Light Wood", rgb_lin(0.68, 0.42, 0.18), 20, 0)
    wood_dark = g.param_color(1, "Burl Dark Grain", rgb_lin(0.18, 0.08, 0.03), 20, 100)
    amber_depth = g.param_vector(2, "Amber Lacquer Depth", [0.02, 0.14, 0.36, 0.0], 20, 200)
    lacquer_rough = g.param_scalar(3, "Lacquer Roughness", 0.014, 0.005, 0.25, 20, 300)
    burl_scale = g.param_scalar(4, "Burl Swirl Scale", 16.0, 4.0, 40.0, 20, 400)
    uv = g.uv(20, 520)
    u = g.swizzle(uv, "xxxx", 180, 460)
    # Domain-warped organic walnut burl rings + subtle wood pore normal beneath glass-smooth lacquer
    w1 = g.noise2d(uv, 4.2, 220, 540)
    w2 = g.noise2d(uv, 12.5, 220, 620)
    warp = g.math("add", g.math("multiply", w1, 6.0, 0.0, 380, 540), g.math("multiply", w2, 2.4, 0.0, 380, 620), 0.0, 540, 560)
    phase = g.math("add", g.math("multiply", u, burl_scale, 0.0, 400, 440), warp, 0.0, 700, 480)
    ring = g.math("add", g.math("multiply", g.math("sin", phase, 0.0, 0.0, 840, 480), 0.5, 0.0, 960, 480), 0.5, 0.0, 1080, 480)
    vein = g.math("pow", ring, 1.8, 0.0, 1200, 480)
    albedo = g.math("lerp", wood_dark, wood_light, vein, 1340, 100)
    pore_n = g.math("vec3", g.math("multiply", g.math("cos", phase, 0.0, 0.0, 840, 600), 0.16, 0.0, 1000, 600), 0.0, 1.0, 1180, 600)
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.060, 0.060, 0.060, 0.0],  # High-IOR (1.65) French-polish piano lacquer
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=lacquer_rough,
        optical_depth=amber_depth,
        x=1480,
        y=60,
    )
    wood_slab = g.slab(
        diffuse=albedo,
        f0=[0.030, 0.030, 0.030, 0.0],
        roughness=0.38,
        anisotropy=0.35,
        normal_ts=pore_n,
        x=1480,
        y=340,
    )
    return g.finish(g.layer_slab(coat_slab, wood_slab, x=1760, y=180), x=2020, y=180)


def build_clearcoat_ceramic_celadon_glaze() -> dict:
    # Ref: Substance Painter Ceramic + High-IOR Song-dynasty Jade Celadon Porcelain Glaze
    g = GraphBuilder()
    clay_col = g.param_color(0, "Porcelain Body Color", rgb_lin(0.72, 0.84, 0.78), 20, 0)
    glaze_depth = g.param_vector(1, "Jade Glaze Depth", [0.20, 0.04, 0.09, 0.0], 20, 100)
    glaze_rough = g.param_scalar(2, "Glaze Roughness", 0.022, 0.005, 0.25, 20, 200)
    craze_scale = g.param_scalar(3, "Crackle Craze Scale", 14.0, 4.0, 32.0, 20, 300)
    craze_strength = g.param_scalar(4, "Glaze Ripple Strength", 0.08, 0.0, 0.30, 20, 400)
    uv = g.uv(20, 520)
    # Subtle kiln-fired glaze ripple + delicate porcelain crackle craze lines in the glaze
    n1 = g.noise2d(uv, craze_scale, 220, 460)
    n2 = g.noise2d(uv, g.math("multiply", craze_scale, 2.3, 0.0, 220, 560), 380, 560)
    craze_ridge = g.math("oneMinus", g.math("abs", g.math("sin", g.math("add", g.math("multiply", n1, 9.5, 0.0, 440, 460), g.math("multiply", n2, 4.5, 0.0, 540, 560), 0.0, 680, 500), 0.0, 0.0, 800, 500), 0.0, 0.0, 920, 500), 0.0, 0.0, 1040, 500)
    craze_line = g.math("pow", craze_ridge, 14.0, 0.0, 1160, 500)
    albedo = g.math("lerp", clay_col, rgb_lin(0.26, 0.36, 0.32), g.math("multiply", craze_line, 0.55, 0.0, 1300, 500), 1440, 100)
    glaze_normal = g.math(
        "vec3",
        g.math("multiply", g.math("subtract", n1, 0.5, 0.0, 440, 640), craze_strength, 0.0, 620, 640),
        g.math("multiply", g.math("subtract", n2, 0.5, 0.0, 540, 720), craze_strength, 0.0, 700, 720),
        1.0,
        880,
        680,
    )
    glaze_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.070, 0.070, 0.070, 0.0],  # High-IOR (1.72) lead-free glass ceramic glaze
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=g.math("lerp", glaze_rough, 0.28, craze_line, 1300, 240),
        optical_depth=glaze_depth,
        normal_ts=glaze_normal,
        x=1580,
        y=60,
    )
    stoneware_slab = g.slab(
        diffuse=albedo,
        f0=[0.032, 0.032, 0.032, 0.0],
        roughness=0.58,
        x=1580,
        y=340,
    )
    return g.finish(g.layer_slab(glaze_slab, stoneware_slab, x=1860, y=180), x=2120, y=180)


def build_clearcoat_anodized_gold_chipped() -> dict:
    # Ref: Substance Painter Steel Painted Clearcoat.spsm + Steel Painted Chipped Dirty.spsm
    # 3-Slab Bounded Tree: Mix(Layer(GlossCoat, AnodizedBronzeGold), RawBrushedAluminum, ChipMask)
    g = GraphBuilder()
    gold_f0 = g.param_color(0, "Anodized Copper-Gold F0", [0.92, 0.52, 0.22, 1.0], 20, 0)
    raw_f0 = g.param_color(1, "Exposed Aluminum F0", [0.80, 0.82, 0.85, 1.0], 20, 100)
    chip_amt = g.param_scalar(2, "Coat Peel Amount", 0.34, 0.0, 1.0, 20, 200)
    coat_rough = g.param_scalar(3, "Lacquer Roughness", 0.025, 0.005, 0.25, 20, 300)
    chip_scale = g.param_scalar(4, "Peel Pattern Scale", 6.5, 2.0, 20.0, 20, 400)
    uv = g.uv(20, 520)
    n1 = g.noise2d(uv, chip_scale, 220, 460)
    n2 = g.noise2d(uv, g.math("multiply", chip_scale, 3.0, 0.0, 220, 560), 380, 560)
    fbm = g.math("add", g.math("multiply", n1, 0.65, 0.0, 520, 460), g.math("multiply", n2, 0.35, 0.0, 520, 560), 0.0, 680, 500)
    e0 = g.math("subtract", 0.86, g.math("multiply", chip_amt, 0.68, 0.0, 420, 220), 0.0, 640, 220)
    e1 = g.math("add", e0, 0.06, 0.0, 780, 220)
    chip_mask = g.math("smoothstep", e0, e1, fbm, 920, 460)
    # Slab 1 + Slab 2: High-gloss clearcoat over warm anodized bronze-gold
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.050, 0.050, 0.050, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=coat_rough,
        optical_depth=[0.03, 0.14, 0.28, 0.0],
        x=1080,
        y=20,
    )
    anodized_slab = g.slab(
        diffuse=[0.04, 0.012, 0.004, 0.0],
        f0=gold_f0,
        f90=[1.0, 0.80, 0.56, 0.0],
        roughness=0.22,
        anisotropy=0.45,
        x=1080,
        y=240,
    )
    coated_gold = g.layer_slab(coat_slab, anodized_slab, x=1340, y=120)
    # Slab 3: Exposed raw satin brushed aluminum where lacquer has peeled
    raw_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=raw_f0,
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=0.34,
        anisotropy=0.68,
        x=1340,
        y=380,
    )
    mixed = g.mix_slab(coated_gold, raw_slab, chip_mask, x=1620, y=240)
    return g.finish(mixed, x=1880, y=240)


CLEARCOAT_MATERIALS = [
    ("ClearcoatCandyRedFlake", "Automotive / Candy Red Metallic Flake + Orange Peel (ref: pbr-car-paint.glsl)", build_clearcoat_candy_red_flake),
    ("ClearcoatEmeraldPearl", "Automotive / Iridescent Emerald-Gold Pearl Clearcoat (ref: pbr-car-paint.glsl)", build_clearcoat_emerald_pearl),
    ("ClearcoatMidnightSapphireSwirl", "Automotive / Midnight Sapphire + Swirl-Scratched Coat (ref: pbr-coated.glsl)", build_clearcoat_midnight_sapphire_swirl),
    ("ClearcoatMatteSatinStealth", "Automotive / Frosted Satin Titanium Stealth Coat (ref: pbr-coated.glsl)", build_clearcoat_matte_satin_stealth),
    ("ClearcoatCarbonTwillGloss", "Composite / Glass Epoxy over 2x2 Twill Carbon Fiber (Dual Normal Basis)", build_clearcoat_carbon_twill_gloss),
    ("ClearcoatPianoWoodBurl", "Trim / High-IOR Amber Piano Lacquer over Walnut Burl (IOR 1.65)", build_clearcoat_piano_wood_burl),
    ("ClearcoatCeramicCeladonGlaze", "Ceramic / High-IOR Jade Celadon Crackle Porcelain Glaze (IOR 1.72)", build_clearcoat_ceramic_celadon_glaze),
    ("ClearcoatAnodizedGoldChipped", "3-Slab / Clearcoated Anodized Copper-Gold vs Exposed Aluminum", build_clearcoat_anodized_gold_chipped),
]


# ---------------------------------------------------------------------------
# Procedural Sculpted Automotive Speedform + Matte Studio Plinth (glTF 2.0)
# ---------------------------------------------------------------------------

def _eval_speedform_point(s: float, phi: float) -> tuple[float, float, float]:
    """
    Sleek automotive LookDev speedform ("car-paint frog"):
      s in [0, 1]: crown (0) -> sculpted beltline -> base hem (1)
      phi in [0, 2*pi]: azimuth around the speedform (0 = nose +X, pi = fastback tail -X)
    Double-curved hood cove, muscular wheel-arch haunches, sharp beltline character crease,
    and streamlined teardrop canopy to showcase dual-lobe Clearcoat specular separation.
    """
    ca = math.cos(phi)
    sa = math.sin(phi)

    # Planform silhouette: elongated nose-to-tail oval with pinched waist & flared wheel arches
    # Base length half-axis ~ 0.90, width half-axis ~ 0.50
    waist_flare = (
        1.0
        + 0.14 * math.exp(-((ca - 0.56) / 0.34) ** 2)  # front fender arch
        + 0.19 * math.exp(-((ca + 0.54) / 0.36) ** 2)  # muscular rear haunch
        - 0.06 * math.exp(-(ca / 0.28) ** 2)            # sleek mid-body waist
    )
    # Subtle fastback taper at tail and aerodynamic nose rounding
    rx_max = 0.92
    rz_max = 0.48 * waist_flare

    # Radial profile from crown (s = 0) down to flush plinth hem (s = 1)
    theta = s * (math.pi * 0.5)
    # Crisp automotive tumblehome: wider base with subtle shoulder shelf around s ~ 0.62
    r_frac = math.sin(theta) ** 0.86
    x = rx_max * r_frac * ca
    z = rz_max * r_frac * sa

    # Base aerodynamic canopy dome height (taller toward center-rear greenhouse, lower sleek nose)
    dome = (math.cos(theta) ** 0.78) * (0.58 + 0.11 * math.exp(-((x + 0.12) / 0.48) ** 2))

    # Muscular raised fender shoulders creating a concave central hood valley & rear deck cove
    abs_z = abs(z)
    fender_front = 0.115 * math.exp(-((x - 0.44) / 0.30) ** 2) * math.exp(-((abs_z - 0.30) / 0.16) ** 2)
    fender_rear = 0.145 * math.exp(-((x + 0.46) / 0.32) ** 2) * math.exp(-((abs_z - 0.32) / 0.17) ** 2)
    hood_valley = -0.055 * math.exp(-((x - 0.46) / 0.32) ** 2) * math.exp(-(z / 0.16) ** 2)

    # Sculpted automotive character crease running nose-to-tail along the upper flank (s ~ 0.58)
    crease_env = math.sin(theta) * (1.0 - s * s)
    flank_crease = 0.038 * math.exp(-((s - 0.58) / 0.09) ** 2) * (sa * sa) * (0.65 + 0.35 * math.cos(2.0 * phi))

    # Smoothly clamp bottom edge onto y = 0.085 plinth deck
    edge_fade = 1.0 - (s ** 6)
    y = 0.085 + max(0.0, (dome + (fender_front + fender_rear + hood_valley) * crease_env + flank_crease) * edge_fade)
    return (x, y, z)


def _normalize3(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
    n = math.sqrt(vx * vx + vy * vy + vz * vz)
    if n < 1e-12:
        return (0.0, 1.0, 0.0)
    return (vx / n, vy / n, vz / n)


def _cross3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def generate_speedform_mesh(rings: int = 56, segs: int = 96) -> tuple[list[float], list[float], list[float], list[float], list[int]]:
    """
    Generate the sculpted Automotive Speedform rotated to a 3/4 hero presentation angle (-30 deg Y),
    with seamless top-down planar UVs (zero UV seam anywhere!) and smooth analytical tangents.
    """
    rot_y = math.radians(-30.0)
    cy, sy = math.cos(rot_y), math.sin(rot_y)

    def eval_rot(s: float, phi: float) -> tuple[float, float, float]:
        x, y, z = _eval_speedform_point(s, phi)
        return (x * cy + z * sy, y, -x * sy + z * cy)

    positions: list[float] = []
    normals: list[float] = []
    tangents: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []

    eps_s = 1.0 / (rings * 6.0)
    eps_p = (2.0 * math.pi) / (segs * 6.0)

    # Start from small non-zero s_min to keep crown normal clean, plus exact crown apex vertex
    s_min = 0.008
    for ri in range(rings + 1):
        s = s_min + (1.0 - s_min) * (ri / rings)
        for si in range(segs + 1):
            phi = (si / segs) * 2.0 * math.pi
            px, py, pz = eval_rot(s, phi)
            # Arc-length radial planar UV (s*cos, s*sin): zero UV seam AND zero vertical stretch on steep flanks!
            u = 0.5 + 0.5 * s * math.cos(phi)
            v = 0.5 + 0.34 * s * math.sin(phi)

            s_lo, s_hi = max(1e-4, s - eps_s), min(1.0, s + eps_s)
            p_sl = eval_rot(s_lo, phi)
            p_sh = eval_rot(s_hi, phi)
            p_pl = eval_rot(s, phi - eps_p)
            p_ph = eval_rot(s, phi + eps_p)

            ds = (p_sh[0] - p_sl[0], p_sh[1] - p_sl[1], p_sh[2] - p_sl[2])
            dp = (p_ph[0] - p_pl[0], p_ph[1] - p_pl[1], p_ph[2] - p_pl[2])
            # With s increasing outward and phi CCW in (x, z), cross(dp, ds) points outward (+Y on crown!)
            nx, ny, nz = _normalize3(*_cross3(dp, ds))
            # Longitudinal nose-to-tail tangent axis projected onto tangent plane
            long_axis = (cy, 0.0, -sy)
            dot_nl = nx * long_axis[0] + ny * long_axis[1] + nz * long_axis[2]
            tx, ty, tz = _normalize3(
                long_axis[0] - nx * dot_nl,
                long_axis[1] - ny * dot_nl,
                long_axis[2] - nz * dot_nl,
            )

            positions.extend((px, py, pz))
            normals.extend((nx, ny, nz))
            tangents.extend((tx, ty, tz, 1.0))
            uvs.extend((u, v))

    stride = segs + 1
    for ri in range(rings):
        for si in range(segs):
            a = ri * stride + si
            b = a + 1
            c = a + stride
            d = c + 1
            # CCW winding matching outward normal cross(dp, ds)
            indices.extend((a, b, c, b, d, c))

    # Close crown cap cleanly with apex vertex
    apex_idx = len(positions) // 3
    ax, ay, az = eval_rot(0.0, 0.0)
    positions.extend((ax, ay, az))
    normals.extend((0.0, 1.0, 0.0))
    tangents.extend((cy, 0.0, -sy, 1.0))
    uvs.extend((0.5, 0.5))
    for si in range(segs):
        indices.extend((apex_idx, si + 1, si))

    return positions, normals, tangents, uvs, indices


def generate_speedform_plinth_mesh(segs: int = 72) -> tuple[list[float], list[float], list[float], list[int]]:
    """Sleek dark matte beveled studio plinth matching the Speedform footprint."""
    rot_y = math.radians(-30.0)
    cy, sy = math.cos(rot_y), math.sin(rot_y)

    positions: list[float] = []
    normals: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []

    # Elliptical beveled studio base (y = 0.0 .. 0.088)
    profile = [
        (0.001, 0.000),
        (1.06, 0.000),
        (1.06, 0.058),
        (1.01, 0.088),
        (0.001, 0.088),
    ]
    rings = len(profile)
    for ri, (scale, y) in enumerate(profile):
        s_prev, y_prev = profile[max(0, ri - 1)]
        s_next, y_next = profile[min(rings - 1, ri + 1)]
        ds_p, dy_p = s_next - s_prev, y_next - y_prev
        nr_raw, ny_raw = dy_p, -ds_p
        nlen = math.hypot(nr_raw, ny_raw)
        nr, ny = (nr_raw / nlen, ny_raw / nlen) if nlen > 1e-9 else (0.0, 1.0)
        v = ri / max(rings - 1, 1)
        for si in range(segs + 1):
            u = si / segs
            phi = u * 2.0 * math.pi
            ca, sa = math.cos(phi), math.sin(phi)
            lx = 0.96 * scale * ca
            lz = 0.58 * scale * sa
            px = lx * cy + lz * sy
            pz = -lx * sy + lz * cy
            # Elliptical outward normal rotated by rot_y
            lnx, lnz = nr * ca / 0.96, nr * sa / 0.58
            nx, ny_n, nz = _normalize3(lnx * cy + lnz * sy, ny, -lnx * sy + lnz * cy)
            positions.extend((px, y, pz))
            normals.extend((nx, ny_n, nz))
            uvs.extend((u, v))

    stride = segs + 1
    for ri in range(rings - 1):
        for si in range(segs):
            a = ri * stride + si
            b = a + 1
            c = a + stride
            d = c + 1
            indices.extend((a, b, c, b, d, c))

    return positions, normals, uvs, indices


def _pad4(buf: bytearray) -> None:
    while len(buf) % 4 != 0:
        buf.append(0)


def _append_accessor(
    blob: bytearray,
    buffer_views: list[dict],
    accessors: list[dict],
    fmt: str,
    values: list,
    acc_type: str,
    comp_type: int,
    target: int | None = None,
    with_bounds: bool = False,
) -> int:
    _pad4(blob)
    offset = len(blob)
    raw = struct.pack(f"<{len(values)}{fmt}", *values)
    blob.extend(raw)
    bv: dict = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
    if target is not None:
        bv["target"] = target
    bv_idx = len(buffer_views)
    buffer_views.append(bv)

    comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc_type]
    count = len(values) // comps
    acc: dict = {
        "bufferView": bv_idx,
        "componentType": comp_type,
        "count": count,
        "type": acc_type,
    }
    if with_bounds and comps == 3:
        xs = values[0::3]
        ys = values[1::3]
        zs = values[2::3]
        acc["min"] = [round(min(xs), 6), round(min(ys), 6), round(min(zs), 6)]
        acc["max"] = [round(max(xs), 6), round(max(ys), 6), round(max(zs), 6)]
    acc_idx = len(accessors)
    accessors.append(acc)
    return acc_idx


def build_clearcoat_showcase_scene(showcase_dir: Path, entries: list[tuple[str, str]]) -> None:
    showcase_dir.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    s_pos, s_nrm, s_tan, s_uv, s_idx = generate_speedform_mesh(rings=56, segs=96)
    acc_s_pos = _append_accessor(blob, buffer_views, accessors, "f", s_pos, "VEC3", 5126, 34962, with_bounds=True)
    acc_s_nrm = _append_accessor(blob, buffer_views, accessors, "f", s_nrm, "VEC3", 5126, 34962)
    acc_s_tan = _append_accessor(blob, buffer_views, accessors, "f", s_tan, "VEC4", 5126, 34962)
    acc_s_uv = _append_accessor(blob, buffer_views, accessors, "f", s_uv, "VEC2", 5126, 34962)
    acc_s_idx = _append_accessor(blob, buffer_views, accessors, "I", s_idx, "SCALAR", 5125, 34963)

    p_pos, p_nrm, p_uv, p_idx = generate_speedform_plinth_mesh(segs=72)
    acc_p_pos = _append_accessor(blob, buffer_views, accessors, "f", p_pos, "VEC3", 5126, 34962, with_bounds=True)
    acc_p_nrm = _append_accessor(blob, buffer_views, accessors, "f", p_nrm, "VEC3", 5126, 34962)
    acc_p_uv = _append_accessor(blob, buffer_views, accessors, "f", p_uv, "VEC2", 5126, 34962)
    acc_p_idx = _append_accessor(blob, buffer_views, accessors, "I", p_idx, "SCALAR", 5125, 34963)

    (showcase_dir / "ClearcoatSpeedform.bin").write_bytes(bytes(blob))

    gltf: dict = {
        "asset": {
            "version": "2.0",
            "generator": "Metallic Tools/BuildClearcoatShowcase.py",
            "copyright": "Metallic Procedural Automotive Speedform Geometry & ClearcoatLibrary Materials",
        },
        "extensionsUsed": ["KHR_materials_ior"],
        "buffers": [{"byteLength": len(blob), "uri": "ClearcoatSpeedform.bin"}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "materials": [],
        "meshes": [],
        "nodes": [],
        "scenes": [{"nodes": []}],
        "scene": 0,
        "cameras": [
            {
                "name": "Clearcoat Showcase Camera",
                "type": "perspective",
                "perspective": {
                    "yfov": 0.54,
                    "znear": 0.05,
                    "zfar": 100.0,
                },
            }
        ],
    }

    scene_overrides = []
    cols = 4
    rows = 2
    spacing_x = 2.35
    spacing_y = 1.65

    for idx, (name, label) in enumerate(entries):
        gltf["materials"].append({
            "name": name,
            "doubleSided": False,
            "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.2},
            "extensions": {"KHR_materials_ior": {"ior": 1.5}},
        })
        scene_overrides.append({
            "sourceId": "main",
            "materialIndex": idx,
            "sourceName": name,
            "materialAsset": {
                "uri": f"asset://{name}.material",
                "root": "../../Materials/ClearcoatLibrary",
            },
            "properties": {},
        })

    plinth_mat_idx = len(gltf["materials"])
    gltf["materials"].append({
        "name": "StudioPlinthMatte",
        "doubleSided": False,
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.06, 0.062, 0.068, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.78,
        },
        "extensions": {"KHR_materials_ior": {"ior": 1.48}},
    })

    for idx, (name, label) in enumerate(entries):
        col = idx % cols
        row = rows - 1 - (idx // cols)
        tx = (col - (cols - 1) * 0.5) * spacing_x
        ty = row * spacing_y

        # Tilt each speedform gently (+14 deg X) so studio overhead softboxes sweep dramatically across the hood & roof
        tilt_x = math.radians(14.0)
        mesh_idx = len(gltf["meshes"])
        gltf["meshes"].append({
            "name": f"Speedform_{name}",
            "primitives": [
                {
                    "mode": 4,
                    "material": idx,
                    "indices": acc_s_idx,
                    "attributes": {
                        "POSITION": acc_s_pos,
                        "NORMAL": acc_s_nrm,
                        "TANGENT": acc_s_tan,
                        "TEXCOORD_0": acc_s_uv,
                    },
                },
                {
                    "mode": 4,
                    "material": plinth_mat_idx,
                    "indices": acc_p_idx,
                    "attributes": {
                        "POSITION": acc_p_pos,
                        "NORMAL": acc_p_nrm,
                        "TEXCOORD_0": acc_p_uv,
                    },
                },
            ],
        })
        node_idx = len(gltf["nodes"])
        gltf["nodes"].append({
            "name": f"{idx + 1:02d}_{name}",
            "mesh": mesh_idx,
            "translation": [round(tx, 4), round(ty, 4), 0.0],
            "rotation": [round(math.sin(tilt_x * 0.5), 6), 0.0, 0.0, round(math.cos(tilt_x * 0.5), 6)],
        })
        gltf["scenes"][0]["nodes"].append(node_idx)

    # Elevated camera looking gently down onto the 4x2 Speedform gallery
    cam_pitch = math.radians(-11.0)
    cam_node_idx = len(gltf["nodes"])
    gltf["nodes"].append({
        "name": "Clearcoat Showcase Camera",
        "camera": 0,
        "translation": [0.0, 2.95, 9.6],
        "rotation": [round(math.sin(cam_pitch * 0.5), 6), 0.0, 0.0, round(math.cos(cam_pitch * 0.5), 6)],
    })
    gltf["scenes"][0]["nodes"].append(cam_node_idx)

    (showcase_dir / "ClearcoatShowcase.gltf").write_text(json.dumps(gltf, indent=2) + "\n", encoding="utf-8")

    metallic_scene = {
        "version": 3,
        "source": "ClearcoatShowcase.gltf",
        "sceneIndex": 0,
        "nodes": [],
        "materials": scene_overrides,
        "world": {
            "environment": {
                "enabled": True,
                "path": "../WhiteStudio02/white_studio_02_4k.exr",
                "colorSpace": "lin_rec709",
                "intensity": 0.924192,
                "rotationDegrees": 260.0,
                "visible": True,
            },
            "lighting": {
                "exposureEV100": 0.0,
                "autoExposure": {"enabled": False, "compensation": 0.0},
                "lights": [],
            },
        },
    }
    (showcase_dir / "ClearcoatShowcase.metallic_scene.json").write_text(
        json.dumps(metallic_scene, indent=4) + "\n", encoding="utf-8"
    )


def main() -> int:
    if not COMPILER.exists():
        print(f"ERROR: Compiler not found at {COMPILER}. Build MetallicMaterialCompile first.", file=sys.stderr)
        return 1

    MATERIAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = []

    for name, description, builder in CLEARCOAT_MATERIALS:
        graph = builder()
        graph_path = MATERIAL_OUT_DIR / f"{name}.materialgraph"
        def_path = MATERIAL_OUT_DIR / f"{name}.materialdef"
        graph_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")

        proc = subprocess.run(
            [str(COMPILER), str(graph_path), str(def_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"ERROR compiling {name}:\n{proc.stderr}\n{proc.stdout}", file=sys.stderr)
            return proc.returncode

        refl = json.loads(proc.stdout)
        catalog.append({
            "name": name,
            "description": description,
            "material": f"asset://{name}.material",
            "definition": f"asset://{name}.materialdef",
            "graph": f"{name}.materialgraph",
            "reflection": refl,
        })
        print(
            f"Compiled {name:30s} | family={refl.get('closureFamily')} slabs={refl.get('closureRecords')} "
            f"reduced={refl.get('reduced', False)} nodes={refl.get('valueNodes')} "
            f"params={len(refl.get('parameters', []))}"
        )

    (MATERIAL_OUT_DIR / "LibraryIndex.json").write_text(
        json.dumps(
            {
                "library": "Metallic Clearcoat & Lacquer LookDev Library (8 Clearcoat Archetypes)",
                "count": len(catalog),
                "materials": catalog,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    build_clearcoat_showcase_scene(
        SHOWCASE_OUT_DIR,
        [(name, desc) for name, desc, _ in CLEARCOAT_MATERIALS],
    )
    print(f"Wrote {len(catalog)} clearcoat materials to {MATERIAL_OUT_DIR} and 4x2 Speedform showcase to {SHOWCASE_OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
