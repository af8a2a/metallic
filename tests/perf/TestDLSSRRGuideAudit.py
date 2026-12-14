"""Unit tests for Tools/Perf/CheckDLSSRRGuideAudit.py (Issue #43 Slice 1)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Tools" / "Perf"))

import CheckDLSSRRGuideAudit as audit  # noqa: E402


class TestDLSSRRGuideAudit(unittest.TestCase):
    def test_live_repository_contracts_pass(self) -> None:
        errors = audit.verify_codebase_contracts(REPO_ROOT)
        self.assertEqual(errors, [], f"Unexpected contract drift: {errors}")

    def test_synthetic_gltf_mirror_audit_detects_exact_and_relaxed_texels(self) -> None:
        from PIL import Image
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 4x1 ORM PNG: G=roughness, B=metallic (no sRGB conversion)
            # px0: metal=255 (1.0), rough=5 (0.0196 <= 0.03165) -> ref + relaxed
            # px1: metal=251 (0.984), rough=12 (0.0471 <= 0.05) -> relaxed only
            # px2: metal=255 (1.0), rough=30 (0.1176) -> neither
            # px3: metal=0 (0.0), rough=0 (0.0) -> dielectric, neither
            arr = np.array(
                [[[255, 5, 255], [255, 12, 251], [255, 30, 255], [255, 0, 0]]],
                dtype=np.uint8,
            )
            Image.fromarray(arr, mode="RGB").save(root / "orm.png")
            gltf = {
                "asset": {"version": "2.0"},
                "images": [{"uri": "orm.png"}],
                "textures": [{"source": 0}],
                "materials": [
                    {
                        "name": "MirrorSample",
                        "pbrMetallicRoughness": {
                            "metallicFactor": 1.0,
                            "roughnessFactor": 1.0,
                            "metallicRoughnessTexture": {"index": 0},
                        },
                    },
                    {
                        "name": "ConstMirror",
                        "pbrMetallicRoughness": {"metallicFactor": 1.0, "roughnessFactor": 0.01},
                    },
                ],
            }
            gltf_path = root / "scene.gltf"
            gltf_path.write_text(json.dumps(gltf), encoding="utf-8")

            res = audit.audit_gltf_mirror_materials(gltf_path)
            self.assertEqual(res["material_count"], 2)
            self.assertEqual(res["total_ref_mirror_texels"], 1)
            self.assertEqual(res["total_relaxed_mirror_texels"], 2)
            self.assertTrue(res["materials"][1]["const_ref_mirror"])
            self.assertTrue(res["materials"][1]["const_relaxed_mirror"])

    def test_shipped_abeautifulgame_has_zero_reference_mirror_texels(self) -> None:
        abg = REPO_ROOT / "Asset" / "ABeautifulGame" / "glTF" / "ABeautifulGame.gltf"
        if not abg.is_file():
            self.skipTest("ABeautifulGame asset absent")
        res = audit.audit_gltf_mirror_materials(abg)
        self.assertEqual(res["material_count"], 15)
        self.assertEqual(res["total_ref_mirror_texels"], 0)
        self.assertEqual(res["total_relaxed_mirror_texels"], 10)


if __name__ == "__main__":
    unittest.main()
