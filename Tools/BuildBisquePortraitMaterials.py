#!/usr/bin/env python3
"""
Author and compile Metallic OpenPBR MaterialGraph definitions (.materialgraph -> .materialdef + .material)
for BisquePortrait's skin, sclera, and hazel iris slots using MetallicMaterialCompile.exe.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMPILER = REPO / "build-relwithdebinfo" / "Source" / "MetallicMaterialCompile.exe"
ASSET_ROOT = REPO / "Asset" / "LookDev" / "GroomShowcase" / "Candidates" / "ChestnutLob"
MAT_DIR = ASSET_ROOT / "Materials"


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

    def uv(self, x: float = 20, y: float = 400) -> dict:
        return self._add({"id": self._alloc_id(), "kind": "UV", "position": [x, y], "inputs": {}})

    def texture(self, slot_name: str, uv_in, lod=0.0, x: float = 180, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Texture",
            "texture": slot_name,
            "footprint": "RayCone",
            "position": [x, y],
            "inputs": {"uv": uv_in, "lod": lod},
        })

    def normal_map(self, val, x: float = 340, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "NormalMap",
            "position": [x, y],
            "inputs": {"value": val},
        })

    def swizzle(self, val, comps: str, x: float = 340, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Swizzle",
            "components": comps,
            "position": [x, y],
            "inputs": {"value": val},
        })

    def math(self, op: str, a, b=0.0, t=0.0, x: float = 480, y: float = 0) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "Math",
            "operation": op,
            "position": [x, y],
            "inputs": {"a": a, "b": b, "t": t},
        })

    def openpbr(self, inputs: dict, x: float = 760, y: float = 120) -> dict:
        return self._add({
            "id": self._alloc_id(),
            "kind": "OpenPBR",
            "position": [x, y],
            "inputs": inputs,
        })

    def output(self, surface, x: float = 1020, y: float = 120) -> dict:
        node = {
            "id": self._alloc_id(),
            "kind": "Output",
            "position": [x, y],
            "inputs": {"surface": surface, "emissive": 0.0, "coverage": 1.0},
        }
        self.nodes.append(node)
        return {"type": "Metallic.MaterialGraph", "version": 1, "nodes": self.nodes, "output": node["id"]}


def build_skin_graph() -> dict:
    g = GraphBuilder()
    uv = g.uv(20, 320)

    # Artist-tunable real-time portrait skin parameters
    p_sss_weight = g.param_scalar(0, "SSS Weight", 0.88, 0.0, 1.0, 20, 0)
    p_sss_radius = g.param_scalar(1, "SSS Radius Scale", 1.0, 0.0, 2.0, 20, 60)
    p_sss_color = g.param_color(2, "SSS Scatter Color", [0.96, 0.28, 0.15, 1.0], 20, 120)
    p_coat_scale = g.param_scalar(3, "Oil Coat Scale", 1.0, 0.0, 2.0, 20, 180)
    p_fuzz_weight = g.param_scalar(4, "Peach Fuzz Weight", 0.18, 0.0, 1.0, 20, 240)
    p_pore_strength = g.param_scalar(5, "Pore Detail Strength", 0.22, 0.0, 1.0, 20, 380)
    p_rough_scale = g.param_scalar(6, "Roughness Scale", 1.0, 0.5, 1.5, 20, 440)

    # Sample baked portrait textures
    albedo = g.texture("baseColor", uv, 0.0, 200, 0)
    orm = g.texture("metallicRoughness", uv, 0.0, 200, 100)
    rough_tex = g.swizzle(orm, "yyyy", 340, 100)
    sss_curv = g.swizzle(orm, "zzzz", 340, 160)

    roughness = g.math("clamp", g.math("multiply", rough_tex, p_rough_scale, 0.0, 480, 100), 0.18, 0.85, 600, 100)

    # Anatomical dual-lobe sebum coat weight: velvety satin on cheeks/neck (0.08), healthy sheen on T-zone/lips (0.19)
    coat_base = g.math("lerp", 0.08, 0.19, sss_curv, 480, 180)
    coat_weight = g.math("saturate", g.math("multiply", coat_base, p_coat_scale, 0.0, 600, 180), 0.0, 0.0, 680, 180)

    # Anatomical SSS wrap radius driven by baked 3D positive curvature + thin-feature mask (ears/nose/lips)
    sss_rad_base = g.math("lerp", 0.45, 1.30, sss_curv, 480, 250)
    sss_radius = g.math("multiply", sss_rad_base, p_sss_radius, 0.0, 600, 250)

    # Combine 2048x2048 anatomical normal + high-frequency tiled 512x512 epidermal micro-pore detail normal
    macro_n = g.normal_map(g.texture("normal", uv, 0.0, 200, 300), 340, 300)
    detail_uv = g.math("multiply", uv, [26.0, 26.0, 1.0, 1.0], 0.0, 200, 380)
    detail_n = g.normal_map(g.texture("custom0", detail_uv, 0.0, 340, 380), 460, 380)

    # Whiteout tangent-space normal blend: normalize(vec3(macro.x + detail.x * s, macro.y + detail.y * s, macro.z))
    nx = g.math("add", g.swizzle(macro_n, "xxxx", 540, 300),
                g.math("multiply", g.swizzle(detail_n, "xxxx", 540, 360), p_pore_strength, 0.0, 600, 360), 0.0, 660, 310)
    ny = g.math("add", g.swizzle(macro_n, "yyyy", 540, 330),
                g.math("multiply", g.swizzle(detail_n, "yyyy", 540, 410), p_pore_strength, 0.0, 600, 410), 0.0, 660, 360)
    nz = g.swizzle(macro_n, "zzzz", 540, 460)
    blended_n = g.math("normalize", g.math("vec3", nx, ny, nz, 720, 360), 0.0, 0.0, 780, 360)

    surface = g.openpbr({
        "baseColor": albedo,
        "metallic": 0.0,
        "roughness": roughness,
        "normalTS": blended_n,
        "coatWeight": coat_weight,
        "coatRoughness": 0.28,
        "coatIOR": 1.40,
        "fuzzWeight": p_fuzz_weight,
        "fuzzColor": [0.98, 0.90, 0.84, 1.0],
        "fuzzRoughness": 0.70,
        "subsurfaceWeight": p_sss_weight,
        "subsurfaceColor": p_sss_color,
        "subsurfaceRadius": sss_radius,
        "baseDiffuseRoughness": 0.24,
    }, 860, 160)
    return g.output(surface, 1080, 160)


def build_sclera_graph() -> dict:
    g = GraphBuilder()
    p_base = g.param_color(0, "Sclera Albedo", [0.70, 0.65, 0.60, 1.0], 20, 40)
    p_coat_w = g.param_scalar(1, "Cornea Wetness", 1.0, 0.0, 1.0, 20, 120)
    p_coat_r = g.param_scalar(2, "Cornea Roughness", 0.02, 0.005, 0.2, 20, 180)
    p_sss_w = g.param_scalar(3, "Sclera SSS Weight", 0.35, 0.0, 1.0, 20, 240)

    surface = g.openpbr({
        "baseColor": p_base,
        "metallic": 0.0,
        "roughness": 0.26,
        "normalTS": [0.0, 0.0, 1.0, 0.0],
        "coatWeight": p_coat_w,
        "coatRoughness": p_coat_r,
        "coatIOR": 1.376,
        "subsurfaceWeight": p_sss_w,
        "subsurfaceColor": [0.96, 0.44, 0.34, 1.0],
        "subsurfaceRadius": 0.45,
        "baseDiffuseRoughness": 0.10,
    }, 400, 120)
    return g.output(surface, 660, 120)


def build_iris_graph() -> dict:
    g = GraphBuilder()
    uv = g.uv(20, 60)
    albedo = g.texture("baseColor", uv, 0.0, 180, 60)
    p_coat_w = g.param_scalar(0, "Cornea Wetness", 1.0, 0.0, 1.0, 20, 140)
    p_coat_r = g.param_scalar(1, "Cornea Roughness", 0.018, 0.005, 0.2, 20, 200)

    surface = g.openpbr({
        "baseColor": albedo,
        "metallic": 0.0,
        "roughness": 0.24,
        "normalTS": [0.0, 0.0, 1.0, 0.0],
        "coatWeight": p_coat_w,
        "coatRoughness": p_coat_r,
        "coatIOR": 1.376,
        "subsurfaceWeight": 0.10,
        "subsurfaceColor": [0.82, 0.52, 0.26, 1.0],
        "subsurfaceRadius": 0.25,
        "baseDiffuseRoughness": 0.05,
    }, 420, 120)
    return g.output(surface, 680, 120)


def main() -> int:
    if not COMPILER.exists():
        print(f"ERROR: Compiler not found at {COMPILER}", file=sys.stderr)
        return 1

    MAT_DIR.mkdir(parents=True, exist_ok=True)

    specs = [
        (
            "BisquePortraitSkin",
            build_skin_graph(),
            {
                "baseColorTexture": "asset://Textures/BisquePortrait_Skin_Albedo.png",
                "metallicRoughnessTexture": "asset://Textures/BisquePortrait_Skin_ORM.png",
                "normalTexture": "asset://Textures/BisquePortrait_Skin_Normal.png",
                "occlusionTexture": "asset://Textures/BisquePortrait_Skin_ORM.png",
                "customTexture0": "asset://Textures/BisquePortrait_PoreDetail_Normal.png",
            },
            {
                "occlusionStrength": 0.88,
                "normalScale": 1.0,
                "ior": 1.40,
            },
            {"doubleSided": True},
        ),
        (
            "BisquePortraitSclera",
            build_sclera_graph(),
            {},
            {"ior": 1.376},
            {"doubleSided": True},
        ),
        (
            "BisquePortraitIris",
            build_iris_graph(),
            {
                "baseColorTexture": "asset://Textures/BisquePortrait_Iris_Albedo.png",
            },
            {"ior": 1.376},
            {"doubleSided": True},
        ),
    ]

    for name, graph, resources, params, features in specs:
        graph_path = MAT_DIR / f"{name}.materialgraph"
        def_path = MAT_DIR / f"{name}.materialdef"
        mat_path = MAT_DIR / f"{name}.material"

        graph_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
        proc = subprocess.run([str(COMPILER), str(graph_path), str(def_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"ERROR compiling {name}:\n{proc.stderr}\n{proc.stdout}", file=sys.stderr)
            return proc.returncode

        refl = json.loads(proc.stdout)
        print(
            f"Compiled {name:24s} | family={refl.get('closureFamily')} "
            f"nodes={refl.get('valueNodes')} params={len(refl.get('parameters', []))}"
        )

        # Write clean .material instance referencing compiled definition + texture resources
        instance = {
            "definition": f"asset://Materials/{name}.materialdef",
            "definitionVersion": 1,
            "featurePolicies": {},
            "features": features,
            "parameters": params,
            "parent": None,
            "resources": resources,
            "type": "Metallic.MaterialInstance",
            "valueParameters": {},
            "version": 1,
        }
        mat_path.write_text(json.dumps(instance, indent=4) + "\n", encoding="utf-8")

    print(f"Wrote 3 BisquePortrait OpenPBR materials to {MAT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
