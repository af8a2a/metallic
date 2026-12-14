"""CPU-only unit tests for Tools/Perf/VirtualShadowMapShadowLODStudy.py."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS_PERF = ROOT / "Tools/Perf"
if str(TOOLS_PERF) not in sys.path:
    sys.path.insert(0, str(TOOLS_PERF))

import VirtualShadowMapShadowLODStudy as study


class TestVirtualShadowMapShadowLODStudy(unittest.TestCase):
    def test_schedule_diagnostic_and_abcddcba_blocks(self) -> None:
        diag = study.build_schedule("diagnostic", ("Redraw", "Warm"))
        self.assertEqual(len(diag), 8)
        self.assertEqual([r["arm"] for r in diag[:4]], list(study.ARMS))
        self.assertTrue(all(r["block"] is None for r in diag))

        timing = study.build_schedule("timing", ("Redraw", "Warm"), blocks=3)
        self.assertEqual(len(timing), 48)
        for offset in range(0, 48, 8):
            self.assertEqual(tuple(r["arm"] for r in timing[offset:offset + 8]), study.ABCDDCBA_BLOCK)

        with self.assertRaises(ValueError):
            study.build_schedule("timing", ("Warm",), blocks=2)

    def test_graph_wiring_and_live_properties(self) -> None:
        camera, _ = study.scenario_settings("CloseView")
        self.assertEqual(camera["orthoHeight"], 5.0)
        for arm in study.ARMS:
            graph = study.build_study_graph(Path("C:/tmp/scene.gltf"), Path("C:/tmp/Bunny.meshstream.bin"),
                                            camera, "Warm", arm, "timing")
            edges = {(e["src"], e["dst"]) for e in graph["edges"]}
            self.assertIn(("VBuffer.visibility", "Shadows.visibility"), edges)
            self.assertNotIn("DLSSSR", {n["name"] for n in graph["nodes"]})
            self.assertNotIn("GlobalDistanceFieldPages", {n["name"] for n in graph["nodes"]})
            deferred = next(n["properties"] for n in graph["nodes"] if n["name"] == "Deferred")
            # RenderGraphRealtimeGI checks key presence (not truthiness); omit sceneRealtimeGI completely.
            self.assertNotIn("sceneRealtimeGI", deferred)
            shadows = next(n["properties"] for n in graph["nodes"] if n["name"] == "Shadows")
            self.assertTrue(shadows["cacheEnabled"])
            self.assertFalse(shadows["benchmarkGPUWork"])
            # Retired switches must never appear in live graphs.
            for retired in ("shadowLODHierarchy", "shadowLODDepthGuard", "shadowLODSmartBiasRefine"):
                self.assertNotIn(retired, shadows)
            if arm == "Off":
                self.assertFalse(shadows["shadowLOD"])
            else:
                self.assertTrue(shadows["shadowLOD"])
                self.assertEqual(shadows["shadowLODFineWorldErrorTexels"], study.WORLD_ERROR_TEXELS_SIMPLIFIED)
            if arm == "RefinedZeroLen":
                self.assertTrue(shadows["shadowLODSmartBias"])
                self.assertEqual(shadows["shadowLODScreenRayLength"], 0.0)

    def test_case_spec_schema_and_exact_cook_filter(self) -> None:
        camera, sun_dir = study.scenario_settings("Baseline")
        spec_diag = study.build_case_spec(
            "Baseline", "Warm", "Refined", "diagnostic",
            Path("C:/tmp/scene.gltf"), Path("C:/tmp/graph.json"), camera, sun_dir,
        )
        self.assertEqual(spec_diag["version"], 1)
        self.assertEqual(spec_diag["mode"], "diagnostic")
        self.assertTrue(spec_diag["validation"])
        self.assertEqual(len(spec_diag["cases"]), 1)
        self.assertFalse(spec_diag["cases"][0]["metadataOnly"])
        self.assertEqual(spec_diag["cases"][0]["comparisonFrames"], [47])

        spec_timing = study.build_case_spec(
            "Baseline", "Redraw", "Off", "timing",
            Path("C:/tmp/scene.gltf"), Path("C:/tmp/graph.json"), camera, sun_dir,
        )
        self.assertEqual(spec_timing["version"], 1)
        self.assertEqual(spec_timing["mode"], "timing")
        self.assertFalse(spec_timing["validation"])
        self.assertNotIn("captureFrames", spec_timing["cases"][0])
        self.assertNotIn("comparisonFrames", spec_timing["cases"][0])

        cmd = study.bunny_cook_command(Path("C:/tmp/MetallicRHITestsVSM.exe"), Path("C:/tmp/out"))
        self.assertIn("--gtest_filter=RHIRendering.virtual_shadow_map_shadow_lod_diagnostics", cmd)
        self.assertNotIn("--filter", cmd)

    def test_inspect_bunny_fixture_rejects_missing_plane_material(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene.gltf"
            stream = root / "Bunny.meshstream.bin"
            scene.write_text(
                '{"buffers":[],"accessors":[{"count":3}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}',
                encoding="utf-8",
            )
            stream.write_bytes(b"\x00" * 216)
            with self.assertRaises(ValueError):
                study.inspect_bunny_fixture(scene, stream)

    def test_seal_ignores_meshlets_cache_sidecars_but_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "BunnyFixture/Fixture"
            fixture.mkdir(parents=True)
            scene = fixture / "scene.gltf"
            scene.write_text('{"asset":{"version":"2.0"}}', encoding="utf-8")
            study.seal_directory(root)
            study.verify_seal(root)
            # Auto-generated resident meshlet cache sidecar must not invalidate seal.
            (fixture / "scene.gltf.meshlets.bin").write_bytes(b"cache")
            study.verify_seal(root)
            # Modifying a sealed file must still fail verification.
            scene.write_text('{"asset":{"version":"2.1"}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                study.verify_seal(root)

    def test_block_statistics_and_warm_cache_gate(self) -> None:
        records = []
        # Synthesize 3 ABCDDCBA blocks where Refined warm Shadows is +20% (pass) and +470% (fail).
        def make_records(warm_refined_shadows: float) -> list[dict]:
            rows = []
            for b in range(3):
                scale = 1.0 + 0.01 * (b - 1)
                for arm in study.ABCDDCBA_BLOCK:
                    shadows_ms = 0.11 * scale
                    proj_ms = 0.043 * scale
                    if arm == "RefinedZeroLen":
                        shadows_ms = 0.115 * scale
                        proj_ms = 0.048 * scale
                    elif arm == "Refined":
                        shadows_ms = warm_refined_shadows * scale
                        proj_ms = (warm_refined_shadows - 0.067) * scale
                    meds = {m: 0.01 * scale for m in study.METRICS}
                    meds["graphMs"] = 0.65 * scale
                    meds["shadowsMs"] = shadows_ms
                    meds["projectionMs"] = proj_ms
                    rows.append({"workload": "Warm", "arm": arm, "block": b, "medians": meds})
            return rows

        pass_stats = study.compute_block_statistics(make_records(0.132), ["Warm"], blocks=3)
        pass_gate = study.evaluate_warm_cache_gate(pass_stats)
        self.assertTrue(pass_gate["available"])
        self.assertTrue(pass_gate["passed"])
        self.assertAlmostEqual(pass_gate["changePercent"], 20.0, places=3)

        fail_stats = study.compute_block_statistics(make_records(0.633), ["Warm"], blocks=3)
        fail_gate = study.evaluate_warm_cache_gate(fail_stats)
        self.assertTrue(fail_gate["available"])
        self.assertFalse(fail_gate["passed"])
        self.assertGreater(fail_gate["changePercent"], 400.0)

    def test_oracle_pixel_sets_enforces_zero_new_leaks_and_zero_len_parity(self) -> None:
        truth = np.array([[255, 255, 0, 0]], dtype=np.uint8)
        qualified = np.array([[True, True, True, True]], dtype=bool)
        off = np.array([[255, 255, 0, 0]], dtype=np.uint8)
        legacy = np.array([[0, 255, 0, 0]], dtype=np.uint8)  # 1 false shadow (acne)
        zero_len = legacy.copy()
        refined_good = np.array([[255, 255, 0, 0]], dtype=np.uint8)  # fixes acne, 0 leaks
        good = study.evaluate_oracle_pixel_sets(truth, qualified, off, legacy, zero_len, refined_good)
        self.assertTrue(good["passed"])
        self.assertEqual(good["acneRepairedVsLegacy"], 1)
        self.assertEqual(good["addedTrueLeaksVsLegacy"], 0)

        refined_leak = np.array([[255, 255, 255, 0]], dtype=np.uint8)  # introduces 1 true leak
        bad = study.evaluate_oracle_pixel_sets(truth, qualified, off, legacy, zero_len, refined_leak)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["addedTrueLeaksVsLegacy"], 1)

        bad_zero_len = np.array([[255, 255, 0, 0]], dtype=np.uint8)
        bad_zl = study.evaluate_oracle_pixel_sets(truth, qualified, off, legacy, bad_zero_len, refined_good)
        self.assertFalse(bad_zl["passed"])
        self.assertFalse(bad_zl["gates"]["zeroLenMatchesLegacy"])

    def test_default_exe_avoids_hardcoded_build_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "build-ci/tests/RelWithDebInfo/MetallicRHITestsVSM.exe"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"stub")
            resolved = study.default_exe(root)
            self.assertEqual(resolved, target.resolve())
            self.assertNotIn("build-release", str(resolved).lower())

    def test_numpy_bvh_matches_brute_force_ray_tracer(self) -> None:
        rng = np.random.default_rng(42)
        base = rng.uniform(-2.0, 2.0, size=(64, 3))
        tris = np.stack([
            base,
            base + rng.uniform(-0.4, 0.4, size=(64, 3)),
            base + rng.uniform(-0.4, 0.4, size=(64, 3)),
        ], axis=1)
        bvh, depth = study.build_bvh(tris)
        self.assertGreaterEqual(depth, 1)
        origins = rng.uniform(-2.5, 2.5, size=(48, 3))
        origins[:, 2] = 5.0
        direction = np.array([0.1, -0.05, -1.0], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        dists, hits = study.trace_parallel_rays(origins, direction, 0.01, 20.0, bvh, any_hit=False)
        _, any_hits = study.trace_parallel_rays(origins, direction, 0.01, 20.0, bvh, any_hit=True)
        for i in range(len(origins)):
            bd, bt = study.brute_ray_hit(origins[i], direction, 0.01, 20.0, bvh)
            self.assertEqual(bt >= 0, hits[i] >= 0)
            self.assertEqual(bt >= 0, any_hits[i] >= 0)
            if bt >= 0:
                self.assertAlmostEqual(bd, dists[i], places=9)
                self.assertEqual(bt, hits[i])


if __name__ == "__main__":
    unittest.main()
