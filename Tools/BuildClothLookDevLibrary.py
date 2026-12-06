#!/usr/bin/env python3
"""
Generate Metallic's high-order Cloth & Fabric LookDev library (8 representative fabrics
inspired by local Adobe Substance 3D Painter 12.1.4 fabric archetypes and pbr-velvet.glsl),
along with a procedural draped-cloth swatch mesh (ClothDrape.bin) and 4x2 LookDev gallery.

All materials are authored as native Metallic MaterialGraph JSONs (using physical Slab
closures, Estevez-Kulla Charlie microfiber sheen, orthogonal warp/weft anisotropy, procedural
tangent-space micro-normals, alpha-mask coverage cutout, DualSlab Layer with dual normal bases,
and 3-Slab bounded trees) and compiled via MetallicMaterialCompile.exe. No proprietary Adobe
binaries or textures are copied.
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
MATERIAL_OUT_DIR = REPO / "Asset" / "Materials" / "ClothLibrary"
SHOWCASE_OUT_DIR = REPO / "Asset" / "LookDev" / "ClothShowcase"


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
# 8 High-Order Reference Cloth Materials (inspired by Adobe Substance Painter)
# ---------------------------------------------------------------------------

def build_fabric_velvet_royal() -> dict:
    # Ref: Substance Painter shaders/pbr-velvet.glsl + crushed nap microfiber sheen
    g = GraphBuilder()
    velvet_col = g.param_color(0, "Velvet Color", rgb_lin(0.36, 0.045, 0.095), 20, 0)
    sheen_col = g.param_color(1, "Sheen Color", rgb_lin(0.95, 0.56, 0.62), 20, 100)
    sheen_w = g.param_scalar(2, "Sheen Weight", 0.96, 0.0, 1.0, 20, 200)
    sheen_rough = g.param_scalar(3, "Sheen Roughness", 0.34, 0.1, 0.9, 20, 300)
    nap_scale = g.param_scalar(4, "Crushed Nap Scale", 9.0, 2.0, 32.0, 20, 400)
    uv = g.uv(20, 520)
    # Multi-scale crushed-velvet nap variation + fine fiber normal perturbation
    nap_macro = g.noise2d(uv, nap_scale, 220, 440)
    nap_fine = g.noise2d(uv, 64.0, 220, 540)
    # Crushed patches modulate base depth & sheen intensity
    nap_mod = g.math("lerp", 0.65, 1.25, nap_macro, 420, 400)
    albedo = g.math("saturate", g.math("multiply", velvet_col, nap_mod, 0.0, 600, 60), 0.0, 0.0, 760, 60)
    fuzz_mod = g.math("clamp", g.math("multiply", sheen_w, g.math("lerp", 0.72, 1.0, nap_macro, 420, 240), 0.0, 600, 220), 0.0, 1.0, 760, 220)
    # Tangent-space nap tilt normal: subtle crushed-pile tilt + micro-fiber sparkle
    nx = g.math("multiply", g.math("subtract", nap_macro, 0.5, 0.0, 420, 520), 0.36, 0.0, 580, 520)
    ny = g.math("multiply", g.math("subtract", nap_fine, 0.5, 0.0, 420, 600), 0.24, 0.0, 580, 600)
    normal_ts = g.math("vec3", nx, ny, 1.0, 760, 560)
    slab = g.slab(
        diffuse=albedo,
        f0=[0.015, 0.015, 0.015, 0.0],
        f90=[0.4, 0.3, 0.32, 0.0],
        roughness=0.86,
        fuzz_weight=fuzz_mod,
        fuzz_color=sheen_col,
        fuzz_roughness=sheen_rough,
        normal_ts=normal_ts,
        x=980,
        y=180,
    )
    return g.finish(slab, x=1260, y=180)


def build_fabric_silk_charmeuse() -> dict:
    # Ref: Substance Painter fabric_nylon.sbsar (orthogonal warp/weft anisotropy) + Shot-Silk Satin
    g = GraphBuilder()
    warp_col = g.param_color(0, "Warp Silk Color", rgb_lin(0.11, 0.35, 0.46), 20, 0)
    weft_col = g.param_color(1, "Weft Shot Specular", rgb_lin(0.88, 0.72, 0.48), 20, 100)
    silk_rough = g.param_scalar(2, "Silk Roughness", 0.22, 0.08, 0.55, 20, 200)
    aniso_amp = g.param_scalar(3, "Thread Anisotropy", 0.86, 0.0, 0.96, 20, 300)
    weave_scale = g.param_scalar(4, "Satin Weave Scale", 520.0, 64.0, 800.0, 20, 400)
    uv = g.uv(20, 520)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 560)
    us = g.math("multiply", u, weave_scale, 0.0, 320, 460)
    vs = g.math("multiply", v, weave_scale, 0.0, 320, 560)
    # 4-harness satin twill phase: smooth directional threads with subtle weave sheen
    satin = g.math("add", g.math("multiply", g.math("sin", g.math("add", us, g.math("multiply", vs, 0.25, 0.0, 460, 560), 0.0, 580, 500), 0.0, 0.0, 700, 500), 0.5, 0.0, 820, 500), 0.5, 0.0, 940, 500)
    # Micro-thread normal along warp/weft
    nx = g.math("multiply", g.math("cos", us, 0.0, 0.0, 460, 420), 0.14, 0.0, 620, 420)
    ny = g.math("multiply", g.math("cos", vs, 0.0, 0.0, 460, 620), 0.08, 0.0, 620, 620)
    normal_ts = g.math("vec3", nx, ny, 1.0, 820, 600)
    # DualSlab Mix: Warp satin threads (+aniso, cool teal-blue) & Weft iridescent sheen (-aniso, warm gold)
    warp_slab = g.slab(
        diffuse=warp_col,
        f0=[0.085, 0.11, 0.13, 0.0],
        f90=[0.96, 0.88, 0.72, 0.0],
        roughness=silk_rough,
        anisotropy=aniso_amp,
        fuzz_weight=0.22,
        fuzz_color=weft_col,
        fuzz_roughness=0.38,
        normal_ts=normal_ts,
        x=1120,
        y=60,
    )
    neg_aniso = g.math("multiply", aniso_amp, -1.0, 0.0, 500, 320)
    weft_f0 = g.math("multiply", weft_col, 0.22, 0.0, 500, 140)
    weft_slab = g.slab(
        diffuse=g.math("multiply", weft_col, 0.42, 0.0, 500, 220),
        f0=weft_f0,
        f90=[1.0, 0.94, 0.82, 0.0],
        roughness=g.math("clamp", g.math("add", silk_rough, 0.06, 0.0, 720, 260), 0.1, 0.65, 860, 260),
        anisotropy=neg_aniso,
        normal_ts=normal_ts,
        x=1120,
        y=340,
    )
    mixed = g.mix_slab(warp_slab, weft_slab, g.math("lerp", 0.14, 0.34, satin, 1000, 480), x=1380, y=180)
    return g.finish(mixed, x=1620, y=180)


def build_fabric_denim_twill() -> dict:
    # Ref: Substance Painter materials/Fabric/fabric_denim.sbsar (3x1 indigo warp / ecru weft twill)
    g = GraphBuilder()
    warp_col = g.param_color(0, "Warp Indigo Color", rgb_lin(0.24, 0.34, 0.52), 20, 0)
    weft_col = g.param_color(1, "Weft Ecru Color", rgb_lin(0.76, 0.74, 0.70), 20, 100)
    rough = g.param_scalar(2, "Fabric Roughness", 0.80, 0.4, 1.0, 20, 200)
    fuzz_w = g.param_scalar(3, "Cotton Fuzz", 0.48, 0.0, 1.0, 20, 300)
    twill_scale = g.param_scalar(4, "Twill Scale", 460.0, 64.0, 720.0, 20, 400)
    uv = g.uv(20, 520)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 560)
    # 3x1 diagonal denim twill wave: sin((u + v) * scale) biased 75% warp / 25% weft
    diag = g.math("multiply", g.math("add", u, v, 0.0, 320, 480), twill_scale, 0.0, 460, 480)
    twill_sin = g.math("sin", diag, 0.0, 0.0, 600, 480)
    twill_cos = g.math("cos", diag, 0.0, 0.0, 600, 580)
    # Slub yarn color variation along warp & weft
    slub = g.noise2d(uv, [18.0, 6.0, 1.0, 1.0], 320, 640)
    weft_show = g.math("smoothstep", 0.45, 0.88, twill_sin, 760, 480)
    base_mix = g.math("lerp", warp_col, weft_col, g.math("multiply", weft_show, 0.52, 0.0, 900, 420), 1040, 80)
    albedo = g.math("saturate", g.math("multiply", base_mix, g.math("lerp", 0.78, 1.14, slub, 520, 640), 0.0, 1180, 120), 0.0, 0.0, 1320, 120)
    # Diagonal twill micro-normal ridge
    ridge = g.math("multiply", twill_cos, 0.36, 0.0, 760, 580)
    normal_ts = g.math("vec3", ridge, ridge, 1.0, 940, 580)
    slab = g.slab(
        diffuse=albedo,
        f0=[0.025, 0.025, 0.025, 0.0],
        roughness=rough,
        fuzz_weight=fuzz_w,
        fuzz_color=[0.58, 0.62, 0.70, 0.0],
        fuzz_roughness=0.66,
        normal_ts=normal_ts,
        x=1480,
        y=180,
    )
    return g.finish(slab, x=1740, y=180)


def build_fabric_linen_natural() -> dict:
    # Ref: Substance Painter materials/Fabric/fabric_linen.sbsar (1x1 plain basketweave + slub tension)
    g = GraphBuilder()
    warp_col = g.param_color(0, "Warp Linen Color", rgb_lin(0.80, 0.766, 0.763), 20, 0)
    weft_col = g.param_color(1, "Weft Flax Color", rgb_lin(0.66, 0.601, 0.545), 20, 100)
    rough = g.param_scalar(2, "Linen Roughness", 0.84, 0.45, 1.0, 20, 200)
    fuzz_w = g.param_scalar(3, "Flax Fuzz", 0.38, 0.0, 1.0, 20, 300)
    weave_scale = g.param_scalar(4, "Weave Scale", 520.0, 64.0, 800.0, 20, 400)
    uv = g.uv(20, 520)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 560)
    us = g.math("multiply", u, weave_scale, 0.0, 320, 460)
    vs = g.math("multiply", v, weave_scale, 0.0, 320, 560)
    su = g.math("sin", us, 0.0, 0.0, 460, 460)
    sv = g.math("sin", vs, 0.0, 0.0, 460, 560)
    # 1x1 plain weave parity + inter-thread cavity darkening
    parity = g.math("smoothstep", -0.3, 0.3, g.math("multiply", su, sv, 0.0, 620, 480), 760, 480)
    thread_crest = g.math("max", g.math("abs", su, 0.0, 0.0, 620, 380), g.math("abs", sv, 0.0, 0.0, 620, 580), 0.0, 760, 380)
    # Slub tension variation along warp & weft yarns
    slub_u = g.noise2d(uv, [4.0, 28.0, 1.0, 1.0], 320, 660)
    slub_v = g.noise2d(uv, [28.0, 4.0, 1.0, 1.0], 320, 740)
    slub = g.math("lerp", 0.78, 1.12, g.math("multiply", g.math("add", slub_u, slub_v, 0.0, 500, 700), 0.5, 0.0, 640, 700), 800, 700)
    ao = g.math("lerp", 0.62, 1.0, thread_crest, 920, 380)
    albedo = g.math("saturate", g.math("multiply", g.math("lerp", weft_col, warp_col, parity, 920, 80), g.math("multiply", ao, slub, 0.0, 1080, 480), 0.0, 1220, 140), 0.0, 0.0, 1360, 140)
    # Crisp basketweave tangent-space micro-normals
    nx = g.math("multiply", g.math("cos", us, 0.0, 0.0, 460, 360), 0.38, 0.0, 640, 280)
    ny = g.math("multiply", g.math("cos", vs, 0.0, 0.0, 460, 640), 0.38, 0.0, 640, 640)
    normal_ts = g.math("vec3", nx, ny, 1.0, 920, 620)
    slab = g.slab(
        diffuse=albedo,
        f0=[0.022, 0.022, 0.022, 0.0],
        roughness=rough,
        fuzz_weight=fuzz_w,
        fuzz_color=[0.74, 0.70, 0.65, 0.0],
        fuzz_roughness=0.68,
        normal_ts=normal_ts,
        x=1520,
        y=180,
    )
    return g.finish(slab, x=1780, y=180)


def build_fabric_wool_knit_jersey() -> dict:
    # Ref: Substance Painter materials/Fabric/fabric_wool_jersey.sbsar (warm mustard-ochre V-stitch knit)
    g = GraphBuilder()
    wool_col = g.param_color(0, "Wool Color", rgb_lin(0.86, 0.64, 0.17), 20, 0)
    cavity_col = g.param_color(1, "Stitch Cavity Color", rgb_lin(0.36, 0.24, 0.05), 20, 100)
    rough = g.param_scalar(2, "Wool Roughness", 0.88, 0.5, 1.0, 20, 200)
    fuzz_w = g.param_scalar(3, "Wool Fuzz Weight", 0.88, 0.0, 1.0, 20, 300)
    knit_scale = g.param_scalar(4, "Knit Stitch Scale", 42.0, 14.0, 96.0, 20, 400)
    uv = g.uv(20, 520)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 560)
    # Interlocking V-stitch jersey knit: each column has a chevron V loop
    uc = g.math("multiply", u, knit_scale, 0.0, 320, 440)
    vc_rad = g.math("multiply", v, g.math("multiply", knit_scale, 8.4823, 0.0, 320, 580), 0.0, 460, 560)
    col_local = g.math("subtract", g.math("fract", uc, 0.0, 0.0, 460, 440), 0.5, 0.0, 580, 440)
    v_offset = g.math("abs", col_local, 0.0, 0.0, 700, 440)
    loop_phase = g.math("add", vc_rad, g.math("multiply", v_offset, 13.823, 0.0, 820, 440), 0.0, 960, 500)
    rib = g.math("add", g.math("multiply", g.math("sin", loop_phase, 0.0, 0.0, 1100, 500), 0.325, 0.0, 1220, 500), 0.675, 0.0, 1340, 500)
    # Column groove separating neighboring knit wales
    wale = g.math("smoothstep", 0.50, 0.34, v_offset, 960, 340)
    height = g.math("multiply", rib, wale, 0.0, 1480, 420)
    albedo = g.math("lerp", cavity_col, wool_col, height, 1620, 100)
    # Strong tactile yarn micro-normal
    nx = g.math("multiply", col_local, 1.15, 0.0, 720, 660)
    ny = g.math("multiply", g.math("cos", loop_phase, 0.0, 0.0, 1100, 620), 0.52, 0.0, 1260, 620)
    normal_ts = g.math("vec3", nx, ny, 1.0, 1440, 640)
    slab = g.slab(
        diffuse=albedo,
        f0=[0.018, 0.018, 0.018, 0.0],
        roughness=rough,
        fuzz_weight=fuzz_w,
        fuzz_color=rgb_lin(0.96, 0.80, 0.36, 0.0),
        fuzz_roughness=0.60,
        normal_ts=normal_ts,
        x=1980,
        y=180,
    )
    return g.finish(slab, x=2240, y=180)


def build_fabric_lace_cutout() -> dict:
    # Ref: Substance Painter materials/Fabric/fabric_lace.sbsar (dusty rose filigree lace + alpha cutout coverage!)
    g = GraphBuilder()
    lace_col = g.param_color(0, "Lace Color", rgb_lin(0.875, 0.643, 0.643), 20, 0)
    lace_rough = g.param_scalar(1, "Lace Roughness", 0.56, 0.2, 0.95, 20, 100)
    sheen_w = g.param_scalar(2, "Silk Thread Sheen", 0.45, 0.0, 1.0, 20, 200)
    mesh_scale = g.param_scalar(3, "Filigree Scale", 24.0, 6.0, 48.0, 20, 300)
    openness = g.param_scalar(4, "Cutout Threshold", 0.46, 0.15, 0.80, 20, 400)
    uv = g.uv(20, 520)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 560)
    # Diamond filigree + circular eyelet lace lattice
    us = g.math("multiply", u, mesh_scale, 0.0, 320, 440)
    vs = g.math("multiply", v, mesh_scale, 0.0, 320, 560)
    # Primary diamond lattice strands
    d1 = g.math("abs", g.math("sin", g.math("multiply", g.math("add", us, vs, 0.0, 460, 440), 3.14159265, 0.0, 580, 440), 0.0, 0.0, 700, 440), 0.0, 0.0, 820, 440)
    d2 = g.math("abs", g.math("sin", g.math("multiply", g.math("subtract", us, vs, 0.0, 460, 560), 3.14159265, 0.0, 580, 560), 0.0, 0.0, 700, 560), 0.0, 0.0, 820, 560)
    # Fine hexagonal-like floral sub-ring inside each diamond
    sub = g.math("abs", g.math("multiply", g.math("sin", g.math("multiply", us, 6.283185, 0.0, 460, 660), 0.0, 0.0, 580, 660), g.math("sin", g.math("multiply", vs, 6.283185, 0.0, 460, 740), 0.0, 0.0, 580, 740), 0.0, 700, 700), 0.0, 0.0, 820, 700)
    # Thin strands exist where d1 is near 0 OR d2 is near 0 OR sub is near 1 (floral medallion center)
    strand = g.math("oneMinus", g.math("min", d1, d2, 0.0, 960, 500), 0.0, 0.0, 1080, 500)
    pattern = g.math("max", strand, g.math("multiply", sub, 0.92, 0.0, 960, 700), 0.0, 1220, 560)
    # Coverage drives alpha-mask cutout cleanly!
    coverage = g.math("step", openness, pattern, 0.0, 1380, 560)
    # Delicate embossed embroidery normal along threads
    nx = g.math("multiply", g.math("subtract", d1, d2, 0.0, 960, 360), 0.45, 0.0, 1120, 360)
    ny = g.math("multiply", g.math("subtract", sub, 0.5, 0.0, 960, 620), 0.35, 0.0, 1120, 620)
    normal_ts = g.math("vec3", nx, ny, 1.0, 1320, 420)
    albedo = g.math("multiply", lace_col, g.math("lerp", 0.80, 1.08, strand, 1220, 120), 0.0, 1380, 120)
    slab = g.slab(
        diffuse=g.math("saturate", albedo, 0.0, 0.0, 1520, 120),
        f0=[0.036, 0.036, 0.036, 0.0],
        roughness=lace_rough,
        fuzz_weight=sheen_w,
        fuzz_color=rgb_lin(0.96, 0.80, 0.80, 0.0),
        fuzz_roughness=0.45,
        normal_ts=normal_ts,
        x=1680,
        y=180,
    )
    return g.finish(slab, coverage=coverage, x=1940, y=180)


def build_fabric_tarpaulin_coated() -> dict:
    # Ref: Substance Painter materials/Fabric/fabric_tarpaulin.sbsar (cobalt waterproof PVC coat over woven grid)
    # Exercises DualSlab Layer with TWO DISTINCT NORMAL BASES (smooth wrinkled PVC vs tight woven grid!)
    g = GraphBuilder()
    tarp_col = g.param_color(0, "Tarpaulin Color", rgb_lin(0.103, 0.217, 0.519), 20, 0)
    coat_rough = g.param_scalar(1, "PVC Coat Roughness", 0.14, 0.03, 0.45, 20, 100)
    weave_rough = g.param_scalar(2, "Base Weave Roughness", 0.46, 0.15, 0.85, 20, 200)
    grid_scale = g.param_scalar(3, "Woven Grid Scale", 340.0, 64.0, 600.0, 20, 300)
    wrinkle_amp = g.param_scalar(4, "PVC Wrinkle Strength", 0.22, 0.0, 0.6, 20, 400)
    uv = g.uv(20, 520)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 560)
    # Top PVC coat macro-wrinkle normal (firstNormalTS)
    w1 = g.noise2d(uv, 6.5, 220, 660)
    w2 = g.noise2d(uv, 11.0, 220, 740)
    coat_nx = g.math("multiply", g.math("subtract", w1, 0.5, 0.0, 400, 660), wrinkle_amp, 0.0, 560, 660)
    coat_ny = g.math("multiply", g.math("subtract", w2, 0.5, 0.0, 400, 740), wrinkle_amp, 0.0, 560, 740)
    coat_normal = g.math("vec3", coat_nx, coat_ny, 1.0, 740, 700)
    # Underlying woven nylon reinforcement grid (secondNormalTS + albedo modulation)
    us = g.math("multiply", u, grid_scale, 0.0, 320, 460)
    vs = g.math("multiply", v, grid_scale, 0.0, 320, 560)
    grid_wave = g.math("max", g.math("abs", g.math("sin", us, 0.0, 0.0, 460, 460), 0.0, 0.0, 580, 460), g.math("abs", g.math("sin", vs, 0.0, 0.0, 460, 560), 0.0, 0.0, 580, 560), 0.0, 720, 500)
    base_albedo = g.math("multiply", tarp_col, g.math("lerp", 0.72, 1.12, grid_wave, 880, 500), 0.0, 1040, 120)
    weave_nx = g.math("multiply", g.math("cos", us, 0.0, 0.0, 460, 380), 0.36, 0.0, 620, 380)
    weave_ny = g.math("multiply", g.math("cos", vs, 0.0, 0.0, 460, 620), 0.36, 0.0, 620, 620)
    weave_normal = g.math("vec3", weave_nx, weave_ny, 1.0, 880, 600)
    coat_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.046, 0.046, 0.046, 0.0],
        f90=[1.0, 1.0, 1.0, 0.0],
        roughness=coat_rough,
        optical_depth=[0.04, 0.03, 0.015, 0.0],
        normal_ts=coat_normal,
        x=1180,
        y=60,
    )
    base_slab = g.slab(
        diffuse=g.math("saturate", base_albedo, 0.0, 0.0, 1040, 260),
        f0=[0.032, 0.032, 0.032, 0.0],
        roughness=weave_rough,
        anisotropy=0.35,
        normal_ts=weave_normal,
        x=1180,
        y=340,
    )
    layered = g.layer_slab(coat_slab, base_slab, x=1440, y=180)
    return g.finish(layered, x=1700, y=180)


def build_fabric_brocade_embroidered() -> dict:
    # Ref: Substance Painter Fabric Dobby Aged.spsm + fabric_ripstop.sbsar -> Luxury 3-Slab Gold Brocade!
    # 3-Slab bounded tree: Mix(Layer(SilkSheen, EmeraldDamask), MetallicGoldEmbroidery, DamaskMask)
    g = GraphBuilder()
    silk_col = g.param_color(0, "Emerald Silk Color", rgb_lin(0.06, 0.28, 0.22), 20, 0)
    gold_f0 = g.param_color(1, "Gold Thread F0", [0.96, 0.74, 0.30, 1.0], 20, 100)
    pattern_scale = g.param_scalar(2, "Damask Pattern Scale", 13.0, 4.0, 24.0, 20, 200)
    gold_rough = g.param_scalar(3, "Gold Thread Roughness", 0.24, 0.08, 0.55, 20, 300)
    silk_fuzz = g.param_scalar(4, "Damask Sheen", 0.55, 0.0, 1.0, 20, 400)
    uv = g.uv(20, 520)
    u = g.swizzle(uv, "xxxx", 180, 460)
    v = g.swizzle(uv, "yyyy", 180, 560)
    # Ornate Baroque damask diamond-rosette embroidery mask
    us = g.math("multiply", u, pattern_scale, 0.0, 320, 440)
    vs = g.math("multiply", v, pattern_scale, 0.0, 320, 560)
    motif1 = g.math("multiply", g.math("cos", g.math("multiply", us, 6.283185, 0.0, 460, 440), 0.0, 0.0, 580, 440), g.math("cos", g.math("multiply", vs, 6.283185, 0.0, 460, 560), 0.0, 0.0, 580, 560), 0.0, 720, 500)
    motif2 = g.math("cos", g.math("multiply", g.math("add", us, vs, 0.0, 460, 660), 6.283185, 0.0, 580, 660), 0.0, 0.0, 720, 660)
    brocade_raw = g.math("add", g.math("multiply", motif1, 0.70, 0.0, 860, 500), g.math("multiply", motif2, 0.30, 0.0, 860, 660), 0.0, 1000, 560)
    gold_mask = g.math("smoothstep", 0.38, 0.46, brocade_raw, 1140, 560)
    # Raised stitch normal for gold embroidery vs subtle satin weave for emerald damask
    stitch_wave = g.math("sin", g.math("multiply", u, 180.0, 0.0, 320, 740), 0.0, 0.0, 480, 740)
    gold_normal = g.math("vec3", g.math("multiply", stitch_wave, 0.42, 0.0, 640, 740), 0.16, 1.0, 820, 740)
    silk_normal = g.math("vec3", 0.0, g.math("multiply", stitch_wave, 0.14, 0.0, 640, 820), 1.0, 820, 820)
    # Slab 1 + Slab 2: Layered emerald silk damask
    sheen_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=[0.042, 0.042, 0.042, 0.0],
        roughness=0.28,
        anisotropy=0.68,
        normal_ts=silk_normal,
        x=1260,
        y=20,
    )
    damask_slab = g.slab(
        diffuse=silk_col,
        f0=[0.025, 0.032, 0.028, 0.0],
        roughness=0.62,
        fuzz_weight=silk_fuzz,
        fuzz_color=rgb_lin(0.24, 0.68, 0.54, 0.0),
        fuzz_roughness=0.44,
        normal_ts=silk_normal,
        x=1260,
        y=240,
    )
    emerald_silk = g.layer_slab(sheen_slab, damask_slab, x=1520, y=120)
    # Slab 3: Anisotropic metallic gold embroidery thread
    gold_slab = g.slab(
        diffuse=[0.0, 0.0, 0.0, 0.0],
        f0=gold_f0,
        f90=[1.0, 0.94, 0.80, 0.0],
        roughness=gold_rough,
        anisotropy=-0.72,
        normal_ts=gold_normal,
        x=1520,
        y=380,
    )
    brocade = g.mix_slab(emerald_silk, gold_slab, gold_mask, x=1780, y=240)
    return g.finish(brocade, x=2040, y=240)


CLOTH_MATERIALS = [
    ("FabricVelvetRoyal", "Velvet / Royal Crimson Charlie Sheen (ref: pbr-velvet.glsl)", build_fabric_velvet_royal, False),
    ("FabricSilkCharmeuse", "Silk / Dual-Tone Shot Charmeuse Satin (ref: fabric_nylon.sbsar)", build_fabric_silk_charmeuse, False),
    ("FabricDenimTwill", "Denim / 3x1 Indigo Twill + Cotton Fuzz (ref: fabric_denim.sbsar)", build_fabric_denim_twill, False),
    ("FabricLinenNatural", "Linen / Natural Slub Basketweave (ref: fabric_linen.sbsar)", build_fabric_linen_natural, False),
    ("FabricWoolKnitJersey", "Wool / Mustard V-Stitch Knit Jersey (ref: fabric_wool_jersey.sbsar)", build_fabric_wool_knit_jersey, False),
    ("FabricLaceCutout", "Lace / Rose Filigree Alpha-Cutout (ref: fabric_lace.sbsar)", build_fabric_lace_cutout, True),
    ("FabricTarpaulinCoated", "Coated / Cobalt PVC Dual-Normal Tarpaulin (ref: fabric_tarpaulin.sbsar)", build_fabric_tarpaulin_coated, False),
    ("FabricBrocadeEmbroidered", "3-Slab / Emerald & Gold Silk Brocade (ref: Fabric Dobby Aged.spsm)", build_fabric_brocade_embroidered, False),
]


# ---------------------------------------------------------------------------
# Procedural Draped Cloth Swatch + Studio Pedestal Mesh Builder (glTF 2.0)
# ---------------------------------------------------------------------------

def _eval_drape_point(u: float, v: float) -> tuple[float, float, float]:
    """
    Arc-length-preserving square cloth sheet (u, v) in [0, 1]^2 draped over a studio orb
    and hanging into organic multi-harmonic pleats. Zero UV seams, exact weft/warp alignment.
    """
    # Map (u, v) -> square sheet [-1.08, 1.08]^2 rotated slightly (18 deg) for sculptural front corner
    sx = (u - 0.5) * 2.16
    sz = (v - 0.5) * 2.16
    rot = math.radians(20.0)
    x0 = sx * math.cos(rot) - sz * math.sin(rot)
    z0 = sx * math.sin(rot) + sz * math.cos(rot)

    r0 = math.hypot(x0, z0)
    theta = math.atan2(z0, x0)

    radius = 0.54
    y_center = 1.24
    s_sep = 0.56  # Arc length over sphere crown before transitioning smoothly into skirt

    if r0 <= s_sep:
        phi = r0 / radius
        r = radius * math.sin(phi)
        y = y_center + radius * math.cos(phi)
    else:
        t = r0 - s_sep
        phi_sep = s_sep / radius
        r = radius * math.sin(phi_sep)
        y = y_center + radius * math.cos(phi_sep)
        # Integrate tangent-matched slope smoothly from phi_sep toward hanging angle (~80 deg)
        steps = 24
        dt = t / steps
        alpha_end = math.radians(81.5)
        for i in range(steps):
            tm = (i + 0.5) * dt
            alpha = phi_sep + (alpha_end - phi_sep) * (1.0 - math.exp(-3.0 * tm))
            r += math.cos(alpha) * dt
            y -= math.sin(alpha) * dt
        # Multi-harmonic drapery pleats smoothly emerging below the orb equator
        pleat_env = (min(t / 0.52, 1.0) ** 1.45) * (1.0 + 0.30 * t)
        pleat = (
            0.125 * math.cos(4.0 * theta - 0.35)
            + 0.052 * math.cos(8.0 * theta + 0.65)
            + 0.022 * math.cos(12.0 * theta - 0.25)
        ) * pleat_env
        r = max(r + pleat, 0.18)
        y += 0.032 * math.cos(4.0 * theta - 0.35) * (t * t)

    return (r * math.cos(theta), y, r * math.sin(theta))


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


def generate_draped_cloth_mesh(grid_n: int = 88) -> tuple[list[float], list[float], list[float], list[float], list[int]]:
    positions: list[float] = []
    normals: list[float] = []
    tangents: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []

    eps = 1.0 / (grid_n * 4.0)
    for j in range(grid_n + 1):
        v = j / grid_n
        for i in range(grid_n + 1):
            u = i / grid_n
            px, py, pz = _eval_drape_point(u, v)

            u_lo, u_hi = max(0.0, u - eps), min(1.0, u + eps)
            v_lo, v_hi = max(0.0, v - eps), min(1.0, v + eps)
            p_ul = _eval_drape_point(u_lo, v)
            p_uh = _eval_drape_point(u_hi, v)
            p_vl = _eval_drape_point(u, v_lo)
            p_vh = _eval_drape_point(u, v_hi)

            du = (p_uh[0] - p_ul[0], p_uh[1] - p_ul[1], p_uh[2] - p_ul[2])
            dv = (p_vh[0] - p_vl[0], p_vh[1] - p_vl[1], p_vh[2] - p_vl[2])
            # With +u -> +X, +v -> +Z on top crown, dv x du points +Y (outward!)
            nx, ny, nz = _normalize3(*_cross3(dv, du))
            # Orthonormal tangent along +u (weft) with handedness w
            dot_nt = nx * du[0] + ny * du[1] + nz * du[2]
            tx, ty, tz = _normalize3(du[0] - nx * dot_nt, du[1] - ny * dot_nt, du[2] - nz * dot_nt)
            # Check handedness: cross(N, T) dot dv
            b_ref = _cross3((nx, ny, nz), (tx, ty, tz))
            tw = 1.0 if (b_ref[0] * dv[0] + b_ref[1] * dv[1] + b_ref[2] * dv[2]) >= 0.0 else -1.0

            positions.extend((px, py, pz))
            normals.extend((nx, ny, nz))
            tangents.extend((tx, ty, tz, tw))
            uvs.extend((u, v))

    stride = grid_n + 1
    for j in range(grid_n):
        for i in range(grid_n):
            a = j * stride + i
            b = a + 1
            c = a + stride
            d = c + 1
            # CCW winding matching dv x du = outward normal
            indices.extend((a, c, b, b, c, d))

    return positions, normals, tangents, uvs, indices


def generate_pedestal_mesh() -> tuple[list[float], list[float], list[float], list[int]]:
    """Minimalist dark matte inner orb + slender studio stand so draped cloth rests physically."""
    positions: list[float] = []
    normals: list[float] = []
    uvs: list[float] = []
    indices: list[int] = []

    def add_lathe(profile: list[tuple[float, float]], segs: int = 40) -> None:
        base_vert = len(positions) // 3
        rings = len(profile)
        for ri, (rad, y) in enumerate(profile):
            # Profile normal in (r, y)
            r_prev, y_prev = profile[max(0, ri - 1)]
            r_next, y_next = profile[min(rings - 1, ri + 1)]
            dr, dy = r_next - r_prev, y_next - y_prev
            # Outward normal for ascending profile (dr, dy) -> (dy, -dr)
            nr_raw, ny_raw = dy, -dr
            nlen = math.hypot(nr_raw, ny_raw)
            nr, ny = (nr_raw / nlen, ny_raw / nlen) if nlen > 1e-9 else (0.0, 1.0)
            v = ri / max(rings - 1, 1)
            for si in range(segs + 1):
                u = si / segs
                ang = u * 2.0 * math.pi
                ca, sa = math.cos(ang), math.sin(ang)
                positions.extend((rad * ca, y, rad * sa))
                normals.extend((nr * ca, ny, nr * sa))
                uvs.extend((u, v))
        stride = segs + 1
        for ri in range(rings - 1):
            for si in range(segs):
                a = base_vert + ri * stride + si
                b = a + 1
                c = a + stride
                d = c + 1
                indices.extend((a, b, c, b, d, c))

    # Inner mannequin orb (r = 0.505 centered at y = 1.24, safely inside r = 0.54 cloth)
    orb_profile = []
    for k in range(25):
        phi = math.pi * (1.0 - k / 24.0)  # bottom -> top
        orb_profile.append((0.505 * math.sin(phi), 1.24 + 0.505 * math.cos(phi)))
    add_lathe(orb_profile, segs=40)

    # Studio pedestal base + slender stem (y = 0.0 .. 0.78)
    stand_profile = [
        (0.0001, 0.0),
        (0.40, 0.0),
        (0.40, 0.055),
        (0.36, 0.075),
        (0.085, 0.085),
        (0.068, 0.78),
        (0.0001, 0.78),
    ]
    add_lathe(stand_profile, segs=36)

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


def build_cloth_showcase_scene(showcase_dir: Path, entries: list[tuple[str, str, bool]]) -> None:
    showcase_dir.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    c_pos, c_nrm, c_tan, c_uv, c_idx = generate_draped_cloth_mesh(grid_n=88)
    acc_c_pos = _append_accessor(blob, buffer_views, accessors, "f", c_pos, "VEC3", 5126, 34962, with_bounds=True)
    acc_c_nrm = _append_accessor(blob, buffer_views, accessors, "f", c_nrm, "VEC3", 5126, 34962)
    acc_c_tan = _append_accessor(blob, buffer_views, accessors, "f", c_tan, "VEC4", 5126, 34962)
    acc_c_uv = _append_accessor(blob, buffer_views, accessors, "f", c_uv, "VEC2", 5126, 34962)
    acc_c_idx = _append_accessor(blob, buffer_views, accessors, "I", c_idx, "SCALAR", 5125, 34963)

    p_pos, p_nrm, p_uv, p_idx = generate_pedestal_mesh()
    acc_p_pos = _append_accessor(blob, buffer_views, accessors, "f", p_pos, "VEC3", 5126, 34962, with_bounds=True)
    acc_p_nrm = _append_accessor(blob, buffer_views, accessors, "f", p_nrm, "VEC3", 5126, 34962)
    acc_p_uv = _append_accessor(blob, buffer_views, accessors, "f", p_uv, "VEC2", 5126, 34962)
    acc_p_idx = _append_accessor(blob, buffer_views, accessors, "I", p_idx, "SCALAR", 5125, 34963)

    bin_path = showcase_dir / "ClothDrape.bin"
    bin_path.write_bytes(bytes(blob))

    gltf: dict = {
        "asset": {
            "version": "2.0",
            "generator": "Metallic Tools/BuildClothLookDevLibrary.py",
            "copyright": "Metallic Procedural Draped Cloth LookDev Geometry & ClothLibrary Materials",
        },
        "extensionsUsed": ["KHR_materials_ior"],
        "buffers": [{"byteLength": len(blob), "uri": "ClothDrape.bin"}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "materials": [],
        "meshes": [],
        "nodes": [],
        "scenes": [{"nodes": []}],
        "scene": 0,
        "cameras": [
            {
                "name": "Cloth Showcase Camera",
                "type": "perspective",
                "perspective": {
                    "yfov": 0.56,
                    "znear": 0.05,
                    "zfar": 100.0,
                },
            }
        ],
    }

    # Material 0..7: 8 cloth materials; Material 8: shared dark graphite matte studio pedestal
    scene_overrides = []
    cols = 4
    rows = 2
    spacing_x = 2.15
    spacing_y = 2.35

    for idx, (name, label, is_cutout) in enumerate(entries):
        mat_def: dict = {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.7},
            "extensions": {"KHR_materials_ior": {"ior": 1.5}},
        }
        if is_cutout:
            mat_def["alphaMode"] = "MASK"
            mat_def["alphaCutoff"] = 0.5
        gltf["materials"].append(mat_def)
        scene_overrides.append({
            "sourceId": "main",
            "materialIndex": idx,
            "sourceName": name,
            "materialAsset": {
                "uri": f"asset://{name}.material",
                "root": "../../Materials/ClothLibrary",
            },
            "properties": {},
        })

    stand_mat_idx = len(gltf["materials"])
    gltf["materials"].append({
        "name": "StudioPedestalMatte",
        "doubleSided": False,
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.075, 0.078, 0.085, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.72,
        },
        "extensions": {"KHR_materials_ior": {"ior": 1.48}},
    })

    for idx, (name, label, is_cutout) in enumerate(entries):
        col = idx % cols
        row = rows - 1 - (idx // cols)
        tx = (col - (cols - 1) * 0.5) * spacing_x
        ty = row * spacing_y

        mesh_idx = len(gltf["meshes"])
        gltf["meshes"].append({
            "name": f"ClothDrape_{name}",
            "primitives": [
                {
                    "mode": 4,
                    "material": idx,
                    "indices": acc_c_idx,
                    "attributes": {
                        "POSITION": acc_c_pos,
                        "NORMAL": acc_c_nrm,
                        "TANGENT": acc_c_tan,
                        "TEXCOORD_0": acc_c_uv,
                    },
                },
                {
                    "mode": 4,
                    "material": stand_mat_idx,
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
        })
        gltf["scenes"][0]["nodes"].append(node_idx)

    # Center camera slightly elevated (looking gently down onto the draped orb tops & hanging pleats)
    cam_pitch = math.radians(-8.0)
    cam_node_idx = len(gltf["nodes"])
    gltf["nodes"].append({
        "name": "Cloth Showcase Camera",
        "camera": 0,
        "translation": [0.0, 3.35, 9.8],
        "rotation": [round(math.sin(cam_pitch * 0.5), 6), 0.0, 0.0, round(math.cos(cam_pitch * 0.5), 6)],
    })
    gltf["scenes"][0]["nodes"].append(cam_node_idx)

    (showcase_dir / "ClothShowcase.gltf").write_text(json.dumps(gltf, indent=2) + "\n", encoding="utf-8")

    metallic_scene = {
        "version": 3,
        "source": "ClothShowcase.gltf",
        "sceneIndex": 0,
        "nodes": [],
        "materials": scene_overrides,
        "world": {
            "environment": {
                "enabled": True,
                "path": "../WhiteStudio02/white_studio_02_4k.exr",
                "colorSpace": "lin_rec709",
                "intensity": 0.924192,
                "rotationDegrees": 295.0,
                "visible": True,
            },
            "lighting": {
                "exposureEV100": 0.0,
                "autoExposure": {"enabled": False, "compensation": 0.0},
                "lights": [],
            },
        },
    }
    (showcase_dir / "ClothShowcase.metallic_scene.json").write_text(
        json.dumps(metallic_scene, indent=4) + "\n", encoding="utf-8"
    )


def main() -> int:
    if not COMPILER.exists():
        print(f"ERROR: Compiler not found at {COMPILER}. Build MetallicMaterialCompile first.", file=sys.stderr)
        return 1

    MATERIAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = []

    for name, description, builder, is_cutout in CLOTH_MATERIALS:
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

        # Enable doubleSided feature on every cloth material instance for thin hanging drapery folds
        inst_path = MATERIAL_OUT_DIR / f"{name}.material"
        inst_doc = json.loads(inst_path.read_text(encoding="utf-8"))
        features = inst_doc.get("features")
        if not isinstance(features, dict):
            features = {}
        features["doubleSided"] = True
        if is_cutout:
            features["alphaMode"] = "mask"
        inst_doc["features"] = features
        inst_path.write_text(json.dumps(inst_doc, indent=2) + "\n", encoding="utf-8")

        refl = json.loads(proc.stdout)
        catalog.append({
            "name": name,
            "description": description,
            "doubleSided": True,
            "alphaCutout": is_cutout,
            "material": f"asset://{name}.material",
            "definition": f"asset://{name}.materialdef",
            "graph": f"{name}.materialgraph",
            "reflection": refl,
        })
        print(
            f"Compiled {name:26s} | family={refl.get('closureFamily')} slabs={refl.get('closureRecords')} "
            f"reduced={refl.get('reduced', False)} cutout={is_cutout} nodes={refl.get('valueNodes')} "
            f"params={len(refl.get('parameters', []))}"
        )

    index_path = MATERIAL_OUT_DIR / "LibraryIndex.json"
    index_path.write_text(
        json.dumps(
            {
                "library": "Metallic Cloth & Fabric LookDev Library (Adobe Substance 3D Painter Reference Port)",
                "count": len(catalog),
                "materials": catalog,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    build_cloth_showcase_scene(
        SHOWCASE_OUT_DIR,
        [(name, desc, cutout) for name, desc, _, cutout in CLOTH_MATERIALS],
    )
    print(f"Wrote {len(catalog)} cloth materials to {MATERIAL_OUT_DIR} and 4x2 draped cloth showcase to {SHOWCASE_OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
