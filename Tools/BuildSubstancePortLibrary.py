"""Generate and compile 12 representative PBR materials inspired by local Adobe Substance 3D Painter starter assets.

All generated assets are 100% native Metallic Substrate-like MaterialGraphs (.materialgraph,
.materialdef, .material, .reflection.json) using Metallic P0-P3 physical Slab closures,
named typed parameters, and procedural Value IR ops (no proprietary Adobe binaries or bitmaps).
Also generates a 12-Shaderball LookDev gallery scene under Asset/LookDev/SubstanceShowcase/.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb_lin(r: float, g: float, b: float, a: float = 1.0) -> list[float]:
    return [round(srgb_to_linear(r), 5), round(srgb_to_linear(g), 5), round(srgb_to_linear(b), 5), a]


class GraphBuilder:
    def __init__(self) -> None:
        self.nodes: list[dict] = []
        self._next_id = 1

    def _add(self, node: dict) -> dict:
        self.nodes.append(node)
        return {"node": node["id"]}

    def _alloc_id(self) -> int:
        nid = self._next_id
        self._next_id += 1
        return nid

    def param_color(self, slot: int, name: str, rgba: list[float], x: float = 0, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Parameter",
            "position": [x, y],
            "inputs": {},
            "slot": slot,
            "name": name,
            "paramType": "color",
            "min": 0.0,
            "max": 1.0,
            "default": rgba,
        })

    def param_scalar(self, slot: int, name: str, val: float, mn: float = 0.0, mx: float = 1.0, x: float = 0, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Parameter",
            "position": [x, y],
            "inputs": {},
            "slot": slot,
            "name": name,
            "paramType": "scalar",
            "min": mn,
            "max": mx,
            "default": [val, val, val, val],
        })

    def param_vector(self, slot: int, name: str, xyzw: list[float], x: float = 0, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Parameter",
            "position": [x, y],
            "inputs": {},
            "slot": slot,
            "name": name,
            "paramType": "vector",
            "min": 0.0,
            "max": 1.0,
            "default": xyzw,
        })

    def uv(self, x: float = 0, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "UV",
            "position": [x, y],
            "inputs": {},
        })

    def noise2d(self, uv_in, scale_in, x: float = 200, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Noise2D",
            "position": [x, y],
            "inputs": {"uv": uv_in, "scale": scale_in},
        })

    def swizzle(self, val_in, components: str, x: float = 240, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Swizzle",
            "position": [x, y],
            "components": components,
            "inputs": {"value": val_in},
        })

    def math(self, op: str, a, b=0.0, t=0.0, x: float = 360, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Math",
            "position": [x, y],
            "operation": op,
            "inputs": {"a": a, "b": b, "t": t},
        })

    def slab(
        self,
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.04, 0.04, 0.04, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=0.35,
        anisotropy=0.0,
        optical_depth=[0.0, 0.0, 0.0, 0.0],
        fuzz_weight=0.0,
        fuzz_color=[1.0, 1.0, 1.0, 0.0],
        fuzz_roughness=0.5,
        normal_ts=[0.0, 0.0, 1.0, 0.0],
        x: float = 640,
        y: float = 0,
    ) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Slab",
            "position": [x, y],
            "inputs": {
                "diffuseAlbedo": diffuse,
                "f0": f0,
                "f90": f90,
                "roughness": roughness,
                "anisotropy": anisotropy,
                "opticalDepth": optical_depth,
                "fuzzWeight": fuzz_weight,
                "fuzzColor": fuzz_color,
                "fuzzRoughness": fuzz_roughness,
                "normalTS": normal_ts,
            },
        })

    def mix_slab(self, a, b, weight, x: float = 880, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Mix",
            "position": [x, y],
            "inputs": {"a": a, "b": b, "weight": weight},
        })

    def layer_slab(self, top, bottom, x: float = 880, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Layer",
            "position": [x, y],
            "inputs": {"a": top, "b": bottom},
        })

    def finish(self, surface, emissive=0.0, coverage=1.0, x: float = 1120, y: float = 0) -> dict:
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

    def seamless_uv(self, uv_node, x: float = 160, y: float = 500):
        """Fold U across [0, 1] -> sin(u * pi) so spherical UV meridian seams vanish smoothly in 3 ops."""
        u = self.swizzle(uv_node, "xxxx", x, y - 40)
        v = self.swizzle(uv_node, "yyyy", x, y + 40)
        u_fold = self.math("sin", self.math("multiply", u, 3.14159265, 0.0, x + 120, y - 40), 0.0, 0.0, x + 240, y - 40)
        return self.math("vec3", u_fold, v, 0.0, x + 360, y)


def build_metal_brushed() -> dict:
    # Ref: Substance Painter Metal/metal_brushed.sbsar
    g = GraphBuilder()
    metal_color = g.param_color(0, "Metal Color", [0.82, 0.84, 0.86, 1.0], 20, 0)
    roughness = g.param_scalar(1, "Metal Roughness", 0.24, 0.04, 0.9, 20, 120)
    aniso = g.param_scalar(2, "Anisotropy", 0.72, -1.0, 1.0, 20, 220)
    variation = g.param_scalar(3, "Brushing Variation", 0.14, 0.0, 0.5, 20, 320)
    density = g.param_scalar(4, "Hairline Density", 64.0, 8.0, 128.0, 20, 420)
    uv = g.uv(20, 520)
    scale = g.math("vec3", 6.0, density, 1.0, 220, 460)
    streak = g.noise2d(uv, scale, 400, 460)
    # Modulate roughness and F0 subtly along hairline streaks
    centered = g.math("subtract", streak, 0.5, 0.0, 540, 380)
    rough_delta = g.math("multiply", centered, variation, 0.0, 680, 340)
    rough_final = g.math("clamp", g.math("add", roughness, rough_delta, 0.0, 820, 280), 0.04, 0.95, 960, 260)
    tint = g.math("lerp", [0.88, 0.88, 0.88, 1.0], [1.0, 1.0, 1.0, 1.0], streak, 560, 120)
    f0 = g.math("multiply", metal_color, tint, 0.0, 740, 80)
    slab = g.slab(diffuse=[0.0, 0.0, 0.0, 0.0], f0=f0, f90=[1.0, 1.0, 1.0, 0.0], roughness=rough_final, anisotropy=aniso, x=1120, y=140)
    return g.finish(slab, x=1380, y=140)


def build_metal_gold_polished() -> dict:
    # Ref: Substance Painter Metal/metal_polished.sbsar (Gold preset + micro-scratches)
    g = GraphBuilder()
    metal_f0 = g.param_color(0, "Metal F0", [0.98, 0.77, 0.34, 1.0], 20, 0)
    base_rough = g.param_scalar(1, "Metal Roughness", 0.12, 0.02, 0.6, 20, 120)
    scratch_rough = g.param_scalar(2, "Scratch Roughness", 0.30, 0.05, 0.8, 20, 220)
    scratch_density = g.param_scalar(3, "Scratch Density", 28.0, 4.0, 64.0, 20, 320)
    uv = g.uv(20, 420)
    s1 = g.noise2d(uv, g.math("vec3", scratch_density, 5.0, 1.0, 220, 380), 380, 380)
    s2 = g.noise2d(uv, g.math("vec3", 5.0, scratch_density, 1.0, 220, 480), 380, 480)
    scratch_raw = g.math("max", s1, s2, 0.0, 540, 420)
    scratch_mask = g.math("smoothstep", 0.78, 0.94, scratch_raw, 700, 420)
    rough_final = g.math("lerp", base_rough, scratch_rough, scratch_mask, 880, 220)
    slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=metal_f0,
        f90=[1.0, 0.94, 0.82, 0.0],
        roughness=rough_final,
        anisotropy=0.15,
        x=1080,
        y=140,
    )
    return g.finish(slab, x=1340, y=140)


def build_metal_rust_layered() -> dict:
    # Ref: Substance Painter Metal/metal_rust.sbsar + Steel Rust Surface.spsm
    g = GraphBuilder()
    steel_f0 = g.param_color(0, "Steel Color", [0.64, 0.66, 0.69, 1.0], 20, 0)
    rust_col = g.param_color(1, "Rust Color", rgb_lin(0.56, 0.24, 0.10), 20, 100)
    rust_spread = g.param_scalar(2, "Rust Spread", 0.54, 0.0, 1.0, 20, 200)
    rust_rough = g.param_scalar(3, "Rust Roughness", 0.76, 0.2, 1.0, 20, 300)
    scale = g.param_scalar(4, "Pattern Scale", 7.0, 2.0, 24.0, 20, 400)
    uv = g.seamless_uv(g.uv(20, 500), 140, 500)
    n1 = g.noise2d(uv, scale, 720, 440)
    n2 = g.noise2d(uv, g.math("multiply", scale, 3.0, 0.0, 720, 540), 880, 540)
    fbm = g.math("add", g.math("multiply", n1, 0.68, 0.0, 920, 440), g.math("multiply", n2, 0.32, 0.0, 1040, 540), 0.0, 1120, 480)
    # Threshold controlled by Rust Spread: higher spread -> lower edge
    edge0 = g.math("subtract", 0.88, g.math("multiply", rust_spread, 0.70, 0.0, 420, 240), 0.0, 620, 240)
    edge1 = g.math("add", edge0, 0.18, 0.0, 760, 240)
    mask = g.math("smoothstep", edge0, edge1, fbm, 1240, 380)
    rust_var = g.math("lerp", [0.55, 0.45, 0.38, 1.0], [1.15, 0.95, 0.75, 1.0], n2, 1080, 100)
    rust_albedo = g.math("saturate", g.math("multiply", rust_col, rust_var, 0.0, 1240, 100), 0.0, 0.0, 1380, 100)
    steel_slab = g.slab(diffuse=[0.0, 0.0, 0.0, 0.0], f0=steel_f0, f90=[1.0, 1.0, 1.0, 0.0], roughness=0.26, anisotropy=0.25, x=1520, y=40)
    rust_slab = g.slab(
        diffuse=rust_albedo,
        f0=[0.03, 0.03, 0.03, 0.0],
        roughness=rust_rough,
        fuzz_weight=0.18,
        fuzz_color=[0.42, 0.20, 0.10, 0.0],
        fuzz_roughness=0.7,
        x=1520,
        y=340,
    )
    mixed = g.mix_slab(steel_slab, rust_slab, mask, x=1780, y=180)
    return g.finish(mixed, x=2020, y=180)


def build_car_paint_metallic_coat() -> dict:
    # Ref: Substance Painter Aluminium Anodized Red.spsm + Steel Painted Clearcoat.spsm
    g = GraphBuilder()
    flake_f0 = g.param_color(0, "Base Flake Color", [0.80, 0.09, 0.07, 1.0], 20, 0)
    flake_rough = g.param_scalar(1, "Flake Roughness", 0.26, 0.08, 0.65, 20, 100)
    coat_rough = g.param_scalar(2, "Coat Roughness", 0.03, 0.01, 0.25, 20, 200)
    coat_depth = g.param_vector(3, "Coat Absorption", [0.02, 0.14, 0.16, 0.0], 20, 300)
    flake_scale = g.param_scalar(4, "Flake Scale", 48.0, 12.0, 96.0, 20, 400)
    uv = g.uv(20, 500)
    flake = g.noise2d(uv, flake_scale, 240, 440)
    rough_var = g.math("clamp", g.math("add", flake_rough, g.math("multiply", g.math("subtract", flake, 0.5, 0.0, 400, 440), 0.14, 0.0, 540, 440), 0.0, 680, 360), 0.06, 0.75, 820, 360)
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.042, 0.042, 0.042, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=coat_rough,
        optical_depth=coat_depth,
        x=980,
        y=60,
    )
    base_slab = g.slab(
        diffuse=[0.14, 0.008, 0.008, 0.0],
        f0=flake_f0,
        f90=[1.0, 0.48, 0.36, 0.0],
        roughness=rough_var,
        x=980,
        y=340,
    )
    layered = g.layer_slab(coat_slab, base_slab, x=1240, y=180)
    return g.finish(layered, x=1480, y=180)


def build_carbon_fiber_clearcoat() -> dict:
    # Ref: Substance Painter Plastic - Rubber/carbon_fiber.sbsar + Clearcoat resin
    g = GraphBuilder()
    carbon_col = g.param_color(0, "Carbon Color", [0.30, 0.31, 0.34, 1.0], 20, 0)
    weave_scale = g.param_scalar(1, "Weave Scale", 56.0, 12.0, 128.0, 20, 100)
    carbon_rough = g.param_scalar(2, "Carbon Roughness", 0.24, 0.05, 0.6, 20, 200)
    coat_rough = g.param_scalar(3, "Coat Roughness", 0.04, 0.01, 0.3, 20, 300)
    aniso_amp = g.param_scalar(4, "Fiber Anisotropy", 0.78, 0.0, 0.95, 20, 400)
    uv = g.uv(20, 500)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 540)
    # True 2x2 diagonal twill checkerboard: sin((u+v)*S) * cos((u-v)*S*0.5)
    us = g.math("multiply", u, weave_scale, 0.0, 320, 440)
    vs = g.math("multiply", v, weave_scale, 0.0, 320, 540)
    diag_sum = g.math("sin", g.math("add", us, vs, 0.0, 480, 440), 0.0, 0.0, 620, 440)
    diag_diff = g.math("cos", g.math("multiply", g.math("subtract", us, vs, 0.0, 480, 540), 0.5, 0.0, 620, 540), 0.0, 0.0, 760, 540)
    wave = g.math("add", g.math("multiply", g.math("multiply", diag_sum, diag_diff, 0.0, 880, 480), 0.5, 0.0, 1000, 480), 0.5, 0.0, 1120, 480)
    twill = g.math("smoothstep", 0.35, 0.65, wave, 1240, 480)
    # Alternate F0 brightness and orthogonal anisotropy (+aniso vs -aniso) across warp/weft
    dark_f0 = g.math("multiply", carbon_col, 0.22, 0.0, 500, 60)
    weave_f0 = g.math("lerp", dark_f0, carbon_col, twill, 1380, 120)
    weave_diff = g.math("lerp", [0.008, 0.008, 0.009, 0.0], [0.075, 0.078, 0.085, 0.0], twill, 1380, 220)
    neg_aniso = g.math("multiply", aniso_amp, -1.0, 0.0, 500, 360)
    weave_aniso = g.math("lerp", neg_aniso, aniso_amp, twill, 1380, 340)
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.045, 0.045, 0.045, 0.0],
        roughness=coat_rough,
        optical_depth=[0.025, 0.025, 0.025, 0.0],
        x=1560,
        y=40,
    )
    weave_slab = g.slab(
        diffuse=weave_diff,
        f0=weave_f0,
        f90=[0.95, 0.95, 0.98, 0.0],
        roughness=carbon_rough,
        anisotropy=weave_aniso,
        x=1560,
        y=320,
    )
    layered = g.layer_slab(coat_slab, weave_slab, x=1820, y=180)
    return g.finish(layered, x=2060, y=180)


def build_fabric_wool_herringbone() -> dict:
    # Ref: Substance Painter Fabric/fabric_wool_herringbone.sbsar
    g = GraphBuilder()
    warp_col = g.param_color(0, "Warp Color", rgb_lin(0.72, 0.67, 0.62), 20, 0)
    weft_col = g.param_color(1, "Weft Color", rgb_lin(0.28, 0.23, 0.19), 20, 100)
    rough = g.param_scalar(2, "Fabric Roughness", 0.86, 0.4, 1.0, 20, 200)
    fuzz_w = g.param_scalar(3, "Fuzz Weight", 0.72, 0.0, 1.0, 20, 300)
    scale = g.param_scalar(4, "Weave Scale", 96.0, 16.0, 160.0, 20, 400)
    uv = g.uv(20, 500)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 540)
    # Chevron zig-zag: |fract(u * scale * 0.25) - 0.5| * 4 + v * scale
    zig = g.math("multiply", g.math("abs", g.math("subtract", g.math("fract", g.math("multiply", u, g.math("multiply", scale, 0.25, 0.0, 320, 380), 0.0, 440, 420), 0.0, 0.0, 560, 420), 0.5, 0.0, 680, 420), 0.0, 0.0, 800, 420), 4.0, 0.0, 920, 420)
    chev = g.math("add", zig, g.math("multiply", v, scale, 0.0, 440, 540), 0.0, 1040, 480)
    stripe = g.math("smoothstep", 0.30, 0.70, g.math("fract", chev, 0.0, 0.0, 1160, 480), 1280, 480)
    albedo = g.math("lerp", weft_col, warp_col, stripe, 1420, 120)
    slab = g.slab(
        diffuse=albedo,
        f0=[0.02, 0.02, 0.02, 0.0],
        roughness=rough,
        fuzz_weight=fuzz_w,
        fuzz_color=[0.66, 0.61, 0.56, 0.0],
        fuzz_roughness=0.55,
        x=1600,
        y=180,
    )
    return g.finish(slab, x=1840, y=180)


def build_leather_suede() -> dict:
    # Ref: Substance Painter Leather/leather_suede.sbsar (Rose-burgundy suede + shimmering sheen)
    g = GraphBuilder()
    suede_col = g.param_color(0, "Leather Color", rgb_lin(0.639, 0.384, 0.400), 20, 0)
    sheen_col = g.param_color(1, "Sheen Color", rgb_lin(0.84, 0.62, 0.64), 20, 100)
    rough = g.param_scalar(2, "Leather Roughness", 0.80, 0.4, 1.0, 20, 200)
    sheen_w = g.param_scalar(3, "Shimmering Sheen", 0.88, 0.0, 1.0, 20, 300)
    grain_scale = g.param_scalar(4, "Grain Scale", 20.0, 4.0, 64.0, 20, 400)
    uv = g.uv(20, 500)
    n1 = g.noise2d(uv, grain_scale, 220, 440)
    n2 = g.noise2d(uv, g.math("multiply", grain_scale, 0.25, 0.0, 220, 540), 380, 540)
    nap = g.math("lerp", 0.78, 1.08, g.math("add", g.math("multiply", n1, 0.45, 0.0, 500, 440), g.math("multiply", n2, 0.55, 0.0, 500, 540), 0.0, 640, 480), 800, 320)
    albedo = g.math("saturate", g.math("multiply", suede_col, nap, 0.0, 960, 120), 0.0, 0.0, 1100, 120)
    slab = g.slab(
        diffuse=albedo,
        f0=[0.022, 0.022, 0.022, 0.0],
        roughness=rough,
        fuzz_weight=sheen_w,
        fuzz_color=sheen_col,
        fuzz_roughness=0.42,
        x=1280,
        y=180,
    )
    return g.finish(slab, x=1520, y=180)


def build_leather_grain() -> dict:
    # Ref: Substance Painter Leather/leather_grain.sbsar (Hand-tipped saddle leather + wax polish)
    g = GraphBuilder()
    leather_col = g.param_color(0, "Leather Color", rgb_lin(0.50, 0.36, 0.25), 20, 0)
    crevice_col = g.param_color(1, "Crevice Color", rgb_lin(0.24, 0.15, 0.095), 20, 100)
    base_rough = g.param_scalar(2, "Base Roughness", 0.54, 0.2, 0.95, 20, 200)
    wax_rough = g.param_scalar(3, "Wax Polish Roughness", 0.28, 0.08, 0.65, 20, 300)
    grain_scale = g.param_scalar(4, "Grain Scale", 30.0, 8.0, 80.0, 20, 400)
    uv = g.seamless_uv(g.uv(20, 500), 140, 500)
    n1 = g.noise2d(uv, grain_scale, 720, 440)
    n2 = g.noise2d(uv, g.math("multiply", grain_scale, 2.2, 0.0, 720, 540), 880, 540)
    pebble = g.math("pow", g.math("add", g.math("multiply", n1, 0.7, 0.0, 960, 440), g.math("multiply", n2, 0.3, 0.0, 960, 540), 0.0, 1100, 480), 1.4, 0.0, 1240, 480)
    albedo = g.math("lerp", crevice_col, leather_col, pebble, 1380, 100)
    rough_var = g.math("lerp", 0.85, base_rough, pebble, 1380, 260)
    wax_slab = g.slab(diffuse=[0.0, 0.0, 0.0, 0.0], f0=[0.032, 0.032, 0.032, 0.0], roughness=wax_rough, x=1560, y=60)
    leather_slab = g.slab(diffuse=albedo, f0=[0.025, 0.025, 0.025, 0.0], roughness=rough_var, x=1560, y=320)
    layered = g.layer_slab(wax_slab, leather_slab, x=1820, y=180)
    return g.finish(layered, x=2060, y=180)


def build_marble_veined() -> dict:
    # Ref: Substance Painter Marble - Granite/marble_veined.sbsar
    g = GraphBuilder()
    marble_col = g.param_color(0, "Marble Color", rgb_lin(0.82, 0.81, 0.79), 20, 0)
    vein_col = g.param_color(1, "Vein Color", rgb_lin(0.36, 0.35, 0.33), 20, 100)
    polish_rough = g.param_scalar(2, "Polish Roughness", 0.055, 0.01, 0.4, 20, 200)
    vein_density = g.param_scalar(3, "Vein Density", 10.0, 2.0, 32.0, 20, 300)
    vein_sharp = g.param_scalar(4, "Vein Sharpness", 6.0, 1.0, 16.0, 20, 400)
    raw_uv = g.uv(20, 500)
    u_raw = g.swizzle(raw_uv, "xxxx", 160, 440)
    v_raw = g.swizzle(raw_uv, "yyyy", 160, 540)
    u = g.math("sin", g.math("multiply", u_raw, 3.14159265, 0.0, 280, 440), 0.0, 0.0, 400, 440)
    uv = g.math("vec3", u, v_raw, 0.0, 520, 520)
    warp1 = g.noise2d(uv, 4.5, 660, 540)
    warp2 = g.noise2d(uv, 13.0, 660, 620)
    warp = g.math("add", g.math("multiply", warp1, 5.5, 0.0, 820, 540), g.math("multiply", warp2, 1.8, 0.0, 820, 620), 0.0, 960, 560)
    phase = g.math("add", g.math("multiply", u, vein_density, 0.0, 820, 440), warp, 0.0, 1100, 480)
    ridge = g.math("oneMinus", g.math("abs", g.math("sin", phase, 0.0, 0.0, 1220, 480), 0.0, 0.0, 1340, 480), 0.0, 0.0, 1460, 480)
    vein_mask = g.math("pow", ridge, vein_sharp, 0.0, 1580, 480)
    albedo = g.math("lerp", marble_col, vein_col, vein_mask, 1420, 100)
    rough_final = g.math("lerp", polish_rough, 0.24, vein_mask, 1420, 260)
    slab = g.slab(
        diffuse=albedo,
        f0=[0.046, 0.046, 0.046, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=rough_final,
        x=1600,
        y=160,
    )
    return g.finish(slab, x=1840, y=160)


def build_wood_plain_varnished() -> dict:
    # Ref: Substance Painter Wood/wood_plain.sbsar + Wood Walnut.spsm
    g = GraphBuilder()
    wood_col = g.param_color(0, "Wood Color", rgb_lin(0.56, 0.39, 0.23), 20, 0)
    grain_col = g.param_color(1, "Grain Dark Color", rgb_lin(0.24, 0.14, 0.075), 20, 100)
    wood_rough = g.param_scalar(2, "Wood Roughness", 0.42, 0.15, 0.85, 20, 200)
    varnish_rough = g.param_scalar(3, "Varnish Roughness", 0.14, 0.02, 0.45, 20, 300)
    grain_scale = g.param_scalar(4, "Grain Scale", 26.0, 6.0, 64.0, 20, 400)
    raw_uv = g.uv(20, 500)
    u_raw = g.swizzle(raw_uv, "xxxx", 160, 440)
    v_raw = g.swizzle(raw_uv, "yyyy", 160, 540)
    u = g.math("sin", g.math("multiply", u_raw, 3.14159265, 0.0, 280, 440), 0.0, 0.0, 400, 440)
    uv = g.math("vec3", u, v_raw, 0.0, 520, 520)
    warp = g.noise2d(uv, [3.0, 16.0, 1.0, 1.0], 660, 540)
    phase = g.math("add", g.math("multiply", u, grain_scale, 0.0, 660, 440), g.math("multiply", warp, 4.5, 0.0, 820, 540), 0.0, 960, 480)
    ring = g.math("add", g.math("multiply", g.math("sin", phase, 0.0, 0.0, 1080, 480), 0.5, 0.0, 1200, 480), 0.5, 0.0, 1320, 480)
    vein = g.math("pow", ring, 2.2, 0.0, 1440, 480)
    albedo = g.math("lerp", grain_col, wood_col, vein, 1280, 100)
    varnish_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.04, 0.04, 0.04, 0.0],
        roughness=varnish_rough,
        optical_depth=[0.015, 0.045, 0.10, 0.0],
        x=1460,
        y=40,
    )
    wood_slab = g.slab(
        diffuse=albedo,
        f0=[0.028, 0.028, 0.028, 0.0],
        roughness=wood_rough,
        anisotropy=0.32,
        x=1460,
        y=320,
    )
    layered = g.layer_slab(varnish_slab, wood_slab, x=1720, y=180)
    return g.finish(layered, x=1960, y=180)


def build_clay_terracotta() -> dict:
    # Ref: Substance Painter Ceramic/clay_terracotta.sbsar
    g = GraphBuilder()
    terra1 = g.param_color(0, "Terracotta Color 1", rgb_lin(0.592, 0.349, 0.259), 20, 0)
    terra2 = g.param_color(1, "Terracotta Color 2", rgb_lin(0.875, 0.788, 0.710), 20, 100)
    spread = g.param_scalar(2, "Color 2 Spread", 0.38, 0.0, 1.0, 20, 200)
    rough = g.param_scalar(3, "Clay Roughness", 0.64, 0.25, 1.0, 20, 300)
    scale = g.param_scalar(4, "Mottle Scale", 8.0, 2.0, 32.0, 20, 400)
    uv = g.seamless_uv(g.uv(20, 500), 140, 500)
    n1 = g.noise2d(uv, scale, 720, 440)
    n2 = g.noise2d(uv, g.math("multiply", scale, 3.5, 0.0, 720, 540), 880, 540)
    mottle = g.math("multiply", g.math("smoothstep", 0.35, 0.78, g.math("add", g.math("multiply", n1, 0.65, 0.0, 500, 440), g.math("multiply", n2, 0.35, 0.0, 500, 540), 0.0, 640, 480), 780, 480), spread, 0.0, 940, 360)
    albedo = g.math("lerp", terra1, terra2, mottle, 1100, 100)
    rough_var = g.math("clamp", g.math("add", rough, g.math("multiply", g.math("subtract", n2, 0.5, 0.0, 780, 560), 0.14, 0.0, 940, 560), 0.0, 1100, 320), 0.3, 0.98, 1240, 320)
    slab = g.slab(
        diffuse=albedo,
        f0=[0.032, 0.032, 0.032, 0.0],
        roughness=rough_var,
        fuzz_weight=0.14,
        fuzz_color=[0.74, 0.58, 0.48, 0.0],
        fuzz_roughness=0.65,
        x=1400,
        y=180,
    )
    return g.finish(slab, x=1640, y=180)


def build_painted_metal_worn() -> dict:
    # Ref: Substance Painter Paint/paint_cracked.sbsar + Metal/Steel Painted Chipped Dirty.spsm (3-Slab bounded tree!)
    g = GraphBuilder()
    paint_col = g.param_color(0, "Paint Color", rgb_lin(0.32, 0.44, 0.36), 20, 0)
    steel_f0 = g.param_color(1, "Exposed Steel Color", [0.68, 0.70, 0.72, 1.0], 20, 100)
    wear = g.param_scalar(2, "Wear Amount", 0.42, 0.0, 1.0, 20, 200)
    paint_rough = g.param_scalar(3, "Paint Roughness", 0.46, 0.15, 0.9, 20, 300)
    chip_scale = g.param_scalar(4, "Chip Scale", 9.0, 2.0, 32.0, 20, 400)
    uv = g.seamless_uv(g.uv(20, 500), 140, 500)
    n1 = g.noise2d(uv, chip_scale, 720, 440)
    n2 = g.noise2d(uv, g.math("multiply", chip_scale, 2.8, 0.0, 720, 540), 880, 540)
    fbm = g.math("add", g.math("multiply", n1, 0.62, 0.0, 500, 440), g.math("multiply", n2, 0.38, 0.0, 500, 540), 0.0, 640, 480)
    edge0 = g.math("subtract", 0.85, g.math("multiply", wear, 0.65, 0.0, 420, 220), 0.0, 640, 220)
    edge1 = g.math("add", edge0, 0.10, 0.0, 780, 220)
    chip_mask = g.math("smoothstep", edge0, edge1, fbm, 920, 380)
    coat_slab = g.slab(diffuse=[0.0, 0.0, 0.0, 0.0], f0=[0.04, 0.04, 0.04, 0.0], roughness=0.09, x=1080, y=20)
    paint_slab = g.slab(diffuse=paint_col, f0=[0.03, 0.03, 0.03, 0.0], roughness=paint_rough, x=1080, y=240)
    coated_paint = g.layer_slab(coat_slab, paint_slab, x=1320, y=120)
    steel_slab = g.slab(diffuse=[0.0, 0.0, 0.0, 0.0], f0=steel_f0, f90=[1.0, 1.0, 1.0, 0.0], roughness=0.26, anisotropy=0.3, x=1320, y=380)
    worn = g.mix_slab(coated_paint, steel_slab, chip_mask, x=1580, y=240)
    return g.finish(worn, x=1820, y=240)


MATERIALS = [
    ("MetalBrushed", "Metal / Brushed Aluminum (ref: metal_brushed.sbsar)", build_metal_brushed),
    ("MetalGoldPolished", "Metal / Polished Gold Scratched (ref: metal_polished.sbsar)", build_metal_gold_polished),
    ("MetalRustLayered", "Metal / Steel & Rust DualSlab (ref: metal_rust.sbsar)", build_metal_rust_layered),
    ("CarPaintMetallicCoat", "Paint / Candy Red Metallic Clearcoat (ref: Aluminium Anodized Red.spsm)", build_car_paint_metallic_coat),
    ("CarbonFiberClearcoat", "Composite / Carbon Fiber Twill Clearcoat (ref: carbon_fiber.sbsar)", build_carbon_fiber_clearcoat),
    ("FabricWoolHerringbone", "Fabric / Wool Herringbone Charlie Fuzz (ref: fabric_wool_herringbone.sbsar)", build_fabric_wool_herringbone),
    ("LeatherSuede", "Leather / Burgundy Suede Sheen (ref: leather_suede.sbsar)", build_leather_suede),
    ("LeatherGrain", "Leather / Hand-Tipped Saddle Grain (ref: leather_grain.sbsar)", build_leather_grain),
    ("MarbleVeined", "Stone / Polished Veined Carrara Marble (ref: marble_veined.sbsar)", build_marble_veined),
    ("WoodPlainVarnished", "Wood / Satin Varnished Walnut (ref: wood_plain.sbsar)", build_wood_plain_varnished),
    ("ClayTerracotta", "Ceramic / Mottled Clay Terracotta (ref: clay_terracotta.sbsar)", build_clay_terracotta),
    ("PaintedMetalWorn", "3-Slab / Chipped Coated Paint Over Steel (ref: paint_cracked.sbsar)", build_painted_metal_worn),
]


def build_showcase_scene(showcase_dir: Path, material_names: list[tuple[str, str]]) -> None:
    base_gltf = json.loads((REPO / "Asset/LookDev/OpenPbrDefault/OpenPbrDefault.gltf").read_text(encoding="utf-8"))
    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "Metallic Tools/BuildSubstancePortLibrary.py",
            "copyright": "Shaderball geometry: MaterialX Project (Apache-2.0); Materials: Metallic SubstancePort",
        },
        "extensionsUsed": ["KHR_materials_ior"],
        "accessors": copy.deepcopy(base_gltf["accessors"]),
        "buffers": [{"byteLength": base_gltf["buffers"][0]["byteLength"], "uri": "../OpenPbrDefault/Shaderball.bin"}],
        "bufferViews": copy.deepcopy(base_gltf["bufferViews"]),
        "materials": [],
        "meshes": [],
        "nodes": [],
        "scenes": [{"nodes": []}],
        "scene": 0,
        "cameras": [
            {
                "name": "Substance Showcase Camera",
                "type": "perspective",
                "perspective": {
                    "yfov": 0.64,
                    "znear": 0.05,
                    "zfar": 100.0,
                },
            }
        ],
    }

    cols = 4
    rows = 3
    spacing_x = 2.45
    spacing_y = 2.35
    scene_overrides = []

    for idx, (name, label) in enumerate(material_names):
        col = idx % cols
        row = rows - 1 - (idx // cols)
        tx = (col - (cols - 1) * 0.5) * spacing_x
        ty = row * spacing_y

        gltf["materials"].append({
            "name": name,
            "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.5},
            "extensions": {"KHR_materials_ior": {"ior": 1.5}},
        })
        mesh_idx = len(gltf["meshes"])
        gltf["meshes"].append({
            "name": f"Shaderball_{name}",
            "primitives": [
                {"mode": 4, "material": idx, "indices": 3, "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}},
                {"mode": 4, "material": idx, "indices": 7, "attributes": {"POSITION": 4, "NORMAL": 5, "TEXCOORD_0": 6}},
            ],
        })
        node_idx = len(gltf["nodes"])
        gltf["nodes"].append({
            "name": f"{idx + 1:02d}_{name}",
            "mesh": mesh_idx,
            "translation": [round(tx, 4), round(ty, 4), 0.0],
        })
        gltf["scenes"][0]["nodes"].append(node_idx)
        scene_overrides.append({
            "sourceId": "main",
            "materialIndex": idx,
            "sourceName": name,
            "materialAsset": {
                "uri": f"asset://{name}.material",
                "root": "../../Materials/SubstancePort",
            },
            "properties": {},
        })

    # Center camera facing the 4x3 Shaderball gallery (ball centers span Y = 1.05 .. 5.75, center Y = 3.40)
    cam_node_idx = len(gltf["nodes"])
    gltf["nodes"].append({
        "name": "Substance Showcase Camera",
        "camera": 0,
        "translation": [0.0, 3.40, 12.6],
        "rotation": [0.0, 0.0, 0.0, 1.0],
    })
    gltf["scenes"][0]["nodes"].append(cam_node_idx)

    showcase_dir.mkdir(parents=True, exist_ok=True)
    (showcase_dir / "SubstanceShowcase.gltf").write_text(json.dumps(gltf, indent=2) + "\n", encoding="utf-8")

    scene_doc = {
        "version": 3,
        "source": "SubstanceShowcase.gltf",
        "sceneIndex": 0,
        "nodes": [],
        "materials": scene_overrides,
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
                "autoExposure": {"enabled": False, "compensation": 0.0},
                "lights": [],
            },
        },
    }
    (showcase_dir / "SubstanceShowcase.metallic_scene.json").write_text(
        json.dumps(scene_doc, indent=4) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compiler",
        type=Path,
        default=REPO / "build-relwithdebinfo/Source/MetallicMaterialCompile.exe",
        help="Path to MetallicMaterialCompile executable",
    )
    parser.add_argument(
        "--materials-dir",
        type=Path,
        default=REPO / "Asset/Materials/SubstancePort",
    )
    parser.add_argument(
        "--showcase-dir",
        type=Path,
        default=REPO / "Asset/LookDev/SubstanceShowcase",
    )
    args = parser.parse_args()

    if not args.compiler.is_file():
        print(f"ERROR: compiler not found: {args.compiler}", file=sys.stderr)
        return 1

    args.materials_dir.mkdir(parents=True, exist_ok=True)
    index_entries = []

    for name, description, builder in MATERIALS:
        graph = builder()
        graph_path = args.materials_dir / f"{name}.materialgraph"
        def_path = args.materials_dir / f"{name}.materialdef"
        graph_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(args.compiler), str(graph_path), str(def_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"ERROR compiling {name}:\n{proc.stderr}\n{proc.stdout}", file=sys.stderr)
            return 1
        reflection = json.loads(proc.stdout)
        print(
            f"Compiled {name:24s} | family={reflection.get('closureFamily')} "
            f"slabs={reflection.get('closureRecords')} reduced={reflection.get('reduced', False)} "
            f"nodes={reflection.get('valueNodes')} params={len(reflection.get('parameters', []))}"
        )
        index_entries.append({
            "name": name,
            "description": description,
            "graph": f"{name}.materialgraph",
            "definition": f"{name}.materialdef",
            "instance": f"{name}.material",
            "reflection": reflection,
        })

    (args.materials_dir / "LibraryIndex.json").write_text(
        json.dumps({"version": 1, "sourceReference": "Adobe Substance 3D Painter 12.1.4 starter_assets", "materials": index_entries}, indent=2) + "\n",
        encoding="utf-8",
    )
    build_showcase_scene(args.showcase_dir, [(n, d) for n, d, _ in MATERIALS])
    print(f"Wrote {len(MATERIALS)} materials to {args.materials_dir} and 12-Shaderball showcase to {args.showcase_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
