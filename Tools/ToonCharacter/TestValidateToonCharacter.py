#!/usr/bin/env python3
"""Positive and counterexample unit tests for Metallic ValidateToonCharacter.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]


SCRIPT_PATH = Path(__file__).resolve().parent / "ValidateToonCharacter.py"
SPEC = importlib.util.spec_from_file_location("metallic_validate_toon_character", SCRIPT_PATH)
assert SPEC and SPEC.loader
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


def _pad4(b: bytes) -> bytes:
    rem = len(b) % 4
    return b if rem == 0 else b + b"\x00" * (4 - rem)


def _make_grid_mesh(
    nx: int,
    ny: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_val: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(x_range[0], x_range[1], nx, dtype=np.float32)
    ys = np.linspace(y_range[0], y_range[1], ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.full_like(gx, z_val)
    pos = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float32)
    u = np.linspace(0.05, 0.95, nx, dtype=np.float32)
    v = np.linspace(0.05, 0.95, ny, dtype=np.float32)
    gu, gv = np.meshgrid(u, v)
    uv = np.stack([gu.ravel(), gv.ravel()], axis=1).astype(np.float32)
    tris: list[tuple[int, int, int]] = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = j * nx + i
            tris.append((v00, v00 + 1, v00 + nx + 1))
            tris.append((v00, v00 + nx + 1, v00 + nx))
    tri_arr = np.array(tris, dtype=np.uint32)
    nor = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pos), 1))
    tan = np.tile(np.array([[1.0, 0.0, 0.0, 1.0]], dtype=np.float32), (len(pos), 1))
    return pos, nor, tan, uv, tri_arr


def _write_glb(path: Path, parts_spec: list[dict]) -> None:
    bin_buf = bytearray()
    buffer_views: list[dict] = []
    accessors: list[dict] = []
    meshes: list[dict] = []
    nodes: list[dict] = []
    materials: list[dict] = []

    def add_accessor(arr: np.ndarray, comp_type: int, acc_type: str) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc: dict = {"bufferView": bv_idx, "componentType": comp_type, "count": int(arr.shape[0]), "type": acc_type}
        if acc_type == "VEC3" and arr.dtype == np.float32 and len(arr) > 0:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    for spec in parts_spec:
        mat_idx = len(materials)
        materials.append(
            {
                "name": spec.get("material", spec["name"]),
                "doubleSided": bool(spec.get("doubleSided", False)),
                "alphaMode": spec.get("alphaMode", "OPAQUE"),
            }
        )
        attrs: dict[str, int] = {}
        attrs["POSITION"] = add_accessor(spec["pos"].astype(np.float32), 5126, "VEC3")
        if spec.get("nor") is not None:
            attrs["NORMAL"] = add_accessor(spec["nor"].astype(np.float32), 5126, "VEC3")
        if spec.get("tan") is not None:
            attrs["TANGENT"] = add_accessor(spec["tan"].astype(np.float32), 5126, "VEC4")
        if spec.get("uv0") is not None:
            attrs["TEXCOORD_0"] = add_accessor(spec["uv0"].astype(np.float32), 5126, "VEC2")
        if spec.get("uv1") is not None:
            attrs["TEXCOORD_1"] = add_accessor(spec["uv1"].astype(np.float32), 5126, "VEC2")
        if spec.get("uv7") is not None:
            attrs["TEXCOORD_7"] = add_accessor(spec["uv7"].astype(np.float32), 5126, "VEC3")
        if spec.get("col") is not None:
            attrs["COLOR_0"] = add_accessor(spec["col"].astype(np.float32), 5126, "VEC4")
        if spec.get("weights") is not None and spec.get("joints") is not None:
            attrs["WEIGHTS_0"] = add_accessor(spec["weights"].astype(np.float32), 5126, "VEC4")
            attrs["JOINTS_0"] = add_accessor(spec["joints"].astype(np.uint16), 5123, "VEC4")
        if spec.get("weights1") is not None and spec.get("joints1") is not None:
            attrs["WEIGHTS_1"] = add_accessor(spec["weights1"].astype(np.float32), 5126, "VEC4")
            attrs["JOINTS_1"] = add_accessor(spec["joints1"].astype(np.uint16), 5123, "VEC4")
        idx_acc = add_accessor(spec["tris"].astype(np.uint32).reshape(-1), 5125, "SCALAR")
        m_idx = len(meshes)
        meshes.append({"name": spec["name"], "primitives": [{"attributes": attrs, "indices": idx_acc, "material": mat_idx}]})
        nd: dict = {"name": spec["name"], "mesh": m_idx}
        if "scale" in spec:
            nd["scale"] = list(spec["scale"])
        nodes.append(nd)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    bin_padded = _pad4(bytes(bin_buf))
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_padded)
    header = struct.pack("<3I", 0x46546C67, 2, total_len)
    c0 = struct.pack("<2I", len(json_bytes), 0x4E4F534A) + json_bytes
    c1 = struct.pack("<2I", len(bin_padded), 0x004E4942) + bin_padded
    path.write_bytes(header + c0 + c1)


class ValidateMetallicToonCharacterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="metallic-toon-val-")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_compliant_metallic_scene(self, bang_z: float = 0.075, bad_mask: bool = False) -> Path:
        asset_dir = self.root / "Asset" / "Characters" / "Hero"
        mat_dir = asset_dir / "Materials"
        tex_dir = asset_dir / "Textures"
        scene_dir = self.root / "Asset" / "LookDev" / "Hero"
        for d in (mat_dir, tex_dir, scene_dir):
            d.mkdir(parents=True, exist_ok=True)

        if Image is not None:
            Image.fromarray(np.full((512, 512, 4), [235, 200, 190, 255], dtype=np.uint8)).save(tex_dir / "HeadSkin_Albedo.png")
            Image.fromarray(np.full((512, 512, 4), [128, 128, 128, 255], dtype=np.uint8)).save(tex_dir / "HeadSkin_FaceSDF.png")
            orm = np.full((512, 512, 4), [255, 160, 0, 255], dtype=np.uint8)
            orm[:256, :, 1] = 120
            orm[:, :128, 0] = 220
            Image.fromarray(orm).save(tex_dir / "BodySkin_ORM.png")

        (mat_dir / "ToonHeadSkin.material").write_text(
            json.dumps(
                {
                    "type": "Metallic.MaterialInstance",
                    "version": 1,
                    "definition": "asset://Materials/StylizedToon.materialdef",
                    "features": {"doubleSided": False, "alphaMode": "opaque"},
                    "resources": {
                        "baseColorTexture": "asset://Characters/Hero/Textures/HeadSkin_Albedo.png",
                        "customTexture0": "asset://Characters/Hero/Textures/HeadSkin_FaceSDF.png",
                    },
                }
            ),
            encoding="utf-8",
        )
        (mat_dir / "ToonBodySkin.material").write_text(
            json.dumps(
                {
                    "type": "Metallic.MaterialInstance",
                    "version": 1,
                    "definition": "asset://Materials/StylizedToon.materialdef",
                    "features": {"doubleSided": False, "alphaMode": "opaque"},
                    "resources": {"metallicRoughnessTexture": "asset://Characters/Hero/Textures/BodySkin_ORM.png"},
                }
            ),
            encoding="utf-8",
        )

        def mk(name: str, nx: int, ny: int, xr, yr, z: float, ds: bool = False, uv1: bool = False, vary_r: bool = False):
            pos, nor, tan, uv0, tris = _make_grid_mesh(nx, ny, xr, yr, z)
            col = np.ones((len(pos), 4), dtype=np.float32)
            if vary_r:
                col[:, 0] = np.linspace(0.0, 1.0, len(pos), dtype=np.float32)
            w = np.zeros((len(pos), 4), dtype=np.float32)
            w[:, 0] = 1.0
            j = np.zeros((len(pos), 4), dtype=np.uint16)
            return {
                "name": name,
                "material": name,
                "pos": pos,
                "nor": nor,
                "tan": tan,
                "uv0": uv0,
                "uv1": uv0.copy() if uv1 else None,
                "col": col,
                "weights": w,
                "joints": j,
                "tris": tris,
                "doubleSided": ds,
            }

        parts = [
            mk("Hero_Face", 32, 32, (-0.075, 0.075), (1.40, 1.55), 0.050, uv1=True, vary_r=True),
            mk("Hero_EyeLiner", 8, 6, (-0.045, 0.045), (1.45, 1.48), 0.052),
            mk("Hero_Eyebrow", 8, 5, (-0.048, 0.048), (1.49, 1.50), 0.056),
            mk("Hero_Eyelash", 8, 5, (-0.048, 0.048), (1.47, 1.485), 0.055),
            mk("Hero_HairBangs", 30, 30, (-0.08, 0.08), (1.44, 1.59), bang_z, uv1=True, vary_r=True),
            mk("Hero_HairMain", 48, 48, (-0.18, 0.18), (0.95, 1.62), -0.060, ds=True, uv1=True, vary_r=True),
            mk("Hero_BodySkin", 50, 50, (-0.25, 0.25), (0.65, 1.40), 0.000),
            mk("Hero_ClothTop", 65, 65, (-0.26, 0.26), (0.80, 1.38), 0.020),
            mk("Hero_ClothSkirt", 65, 65, (-0.28, 0.28), (0.50, 0.85), 0.030, ds=True),
            mk("Hero_ClothBoots", 55, 55, (-0.15, 0.15), (0.00, 0.65), 0.010),
        ]
        _write_glb(asset_dir / "Hero.glb", parts)
        (asset_dir / "Hero.mcchar.json").write_text(
            json.dumps({"schema": "Metallic.Character", "version": 1, "skeleton": {"boneCount": 2, "bones": [{"name": "Root"}, {"name": "NPC Head [Head]"}]}}),
            encoding="utf-8",
        )

        # Masks: Face=25(g1,sty,1), EyeLiner=11(g0,sty,3), Eyebrow=12(g0,sty,4), Eyelash=13(g0,sty,5),
        # Bangs=30(g1,sty,6), HairMain=31(g1,sty,7), Body=26(g1,sty,2), Cloth=56(g3,sty,0)
        eye_mask = 27 if bad_mask else 11  # group=1 on EyeLiner when bad_mask=True
        cloth_mask = 0 if bad_mask else 56  # missing stylized bit when bad_mask=True
        scene_doc = {
            "version": 4,
            "sources": [{"id": "hero", "path": "../../Characters/Hero/Hero.glb"}],
            "materials": [
                {"sourceId": "hero", "materialIndex": 0, "sourceName": "Hero_Face", "materialAsset": {"root": "../..", "uri": "asset://Characters/Hero/Materials/ToonHeadSkin.material"}, "properties": {"toonSurfaceMask": 25}},
                {"sourceId": "hero", "materialIndex": 1, "sourceName": "Hero_EyeLiner", "properties": {"toonSurfaceMask": eye_mask}},
                {"sourceId": "hero", "materialIndex": 2, "sourceName": "Hero_Eyebrow", "properties": {"toonSurfaceMask": 12}},
                {"sourceId": "hero", "materialIndex": 3, "sourceName": "Hero_Eyelash", "properties": {"toonSurfaceMask": 13}},
                {"sourceId": "hero", "materialIndex": 4, "sourceName": "Hero_HairBangs", "properties": {"toonSurfaceMask": 30}},
                {"sourceId": "hero", "materialIndex": 5, "sourceName": "Hero_HairMain", "properties": {"toonSurfaceMask": 31}},
                {"sourceId": "hero", "materialIndex": 6, "sourceName": "Hero_BodySkin", "materialAsset": {"root": "../..", "uri": "asset://Characters/Hero/Materials/ToonBodySkin.material"}, "properties": {"toonSurfaceMask": 26}},
                {"sourceId": "hero", "materialIndex": 7, "sourceName": "Hero_ClothTop", "properties": {"toonSurfaceMask": cloth_mask}},
                {"sourceId": "hero", "materialIndex": 8, "sourceName": "Hero_ClothSkirt", "properties": {"toonSurfaceMask": 56}},
                {"sourceId": "hero", "materialIndex": 9, "sourceName": "Hero_ClothBoots", "properties": {"toonSurfaceMask": 56}},
            ],
        }
        sp = scene_dir / "HeroToon.metallic_scene.json"
        sp.write_text(json.dumps(scene_doc, indent=2), encoding="utf-8")
        return sp

    def test_compliant_metallic_scene_passes_with_score_100(self) -> None:
        sp = self._build_compliant_metallic_scene(bang_z=0.075, bad_mask=False)
        asset = MOD.load_metallic_scene(sp)
        rep = MOD.validate_character(asset, profile="gf2-hero")
        self.assertEqual(rep["status"], "PASS", msg=MOD.format_human_report(rep))
        self.assertEqual(rep["summary"]["errors"], 0)
        self.assertEqual(rep["summary"]["warnings"], 0)
        self.assertEqual(rep["score"], 100)

    def test_metallic_scene_catches_40mm_bangs_gap_and_bad_toon_mask(self) -> None:
        # bang_z=0.120 -> gap to eye (0.052) is 68mm > 40mm Metallic VisibilityBufferToonOverlayShade limit!
        sp = self._build_compliant_metallic_scene(bang_z=0.120, bad_mask=True)
        asset = MOD.load_metallic_scene(sp)
        rep = MOD.validate_character(asset, profile="metallic-toon")
        rules = {f["rule"] for f in rep["findings"]}
        self.assertIn("eye-layer-stack", rules)
        self.assertIn("metallic-toon-surface-mask", rules)

    def test_bad_ai_blob_glb_triggers_hard_boundaries(self) -> None:
        pos, nor, tan, uv0, tris = _make_grid_mesh(12, 12, (-0.002, 0.002), (0.0, 0.001), 0.0)
        nor = -nor
        tris[:30, 1] = tris[:30, 0]
        uv7 = np.zeros_like(pos)
        w0 = np.full((len(pos), 4), 0.3, dtype=np.float32)
        w1 = np.zeros((len(pos), 4), dtype=np.float32)
        w1[:, 0] = 0.3
        j0 = np.tile(np.array([[0, 1, 2, 3]], dtype=np.uint16), (len(pos), 1))
        j1 = np.tile(np.array([[4, 0, 0, 0]], dtype=np.uint16), (len(pos), 1))
        glb = self.root / "bad_blob.glb"
        _write_glb(
            glb,
            [
                {
                    "name": "Face_Blob",
                    "material": "Default",
                    "pos": pos,
                    "nor": nor,
                    "tan": tan,
                    "uv0": None,
                    "uv7": uv7,
                    "weights": w0,
                    "joints": j0,
                    "weights1": w1,
                    "joints1": j1,
                    "tris": tris,
                    "scale": [100.0, 100.0, 100.0],
                }
            ],
        )
        asset = MOD.load_glb_or_gltf(glb)
        rep = MOD.validate_character(asset, profile="gf2-hero")
        rules = {(f["rule"], f["severity"]) for f in rep["findings"]}
        self.assertEqual(rep["status"], "FAIL")
        self.assertIn(("scale-meters-height", "error"), rules)
        self.assertIn(("transform-scale-clean", "error"), rules)
        self.assertIn(("mesh-integrity", "error"), rules)
        self.assertIn(("role-partitioning", "error"), rules)
        self.assertIn(("uv0-quality-and-xatlas", "error"), rules)
        self.assertIn(("uv7-smooth-normals", "error"), rules)
        self.assertIn(("skinning-max4-weights", "error"), rules)

    def test_part_profile_passes_single_weapon_glb(self) -> None:
        pos, nor, tan, uv0, tris = _make_grid_mesh(16, 10, (-0.5, 0.5), (-0.05, 0.1), 0.0)
        glb = self.root / "weapon.glb"
        _write_glb(glb, [{"name": "Weapon_Kar98k", "material": "M_Weapon", "pos": pos, "nor": nor, "tan": tan, "uv0": uv0, "tris": tris}])
        asset = MOD.load_glb_or_gltf(glb)
        rep = MOD.validate_character(asset, profile="part")
        self.assertEqual(rep["status"], "PASS", msg=MOD.format_human_report(rep))


if __name__ == "__main__":
    unittest.main()
