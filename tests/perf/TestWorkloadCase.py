"""Synthetic negative evidence tests; GPU integration results live in build/."""
import copy
import importlib.util
import json
import os
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("workload", ROOT / "Tools/Perf/WorkloadCase.py")
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
asset_spec = importlib.util.spec_from_file_location("workload_assets", ROOT / "Tools/Perf/WorkloadAssets.py")
assets = importlib.util.module_from_spec(asset_spec)
asset_spec.loader.exec_module(assets)


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        # Match the resolved ROOT contract when tests replace a tool's repository.
        self.path = Path(self.temp.name).resolve()
        self.case = w.load(ROOT / "Tools/Perf/WorkloadCase.ZorahWorkControl.json")
        self.case.update(rounds=1, sampleFrames=8, width=64, height=64, renderWidth=64, renderHeight=64)
        self.shader = {"mode": 5, "module": "Features/GPUDriven/GPUDrivenStreamWorkRaster",
                       "entryPoint": "streamClusterRasterWorkControlMain", "spirvFnv1a64": "123456",
                       "forceHardware": False, "asyncRequested": False, "workloadEnabled": False,
                       "snapshotFrozen": True, "paramsHzbValid": True}
        snapshot = {"activeGroups": 1, "cutHash": "123", "pageMappingsHash": "456",
                    "productionDispatches": [{**self.shader, "phase": phase, "queue": "graphics",
                                              "dispatch": "indirect", "argumentOffsetBytes": 48,
                                              "scope": "production-dispatch"} for phase in ("early", "late")]}
        for phase in w.PHASES:
            snapshot[phase] = {"softwareClusters": 2, "hardwareClusters": 1, "capacity": 16, "candidates": 3,
                               "softwareListHash": "789", "softwareDispatch": [2, 1, 1]}
            snapshot[phase.replace("Bins", "ClusterCull")] = {"candidateOverflow": 0}
        for resource in w.OUTPUTS:
            data = b"\1\0\0\0" * 4096
            (self.path / (resource + ".bin")).write_bytes(data)
            snapshot[resource] = {"file": resource + ".bin", "hash": w.fnv(data), "pixels": 4096}
        self.capture = {"status": "capture_complete", "protocol": self.case["protocol"],
                        "config": w.engine_config(self.case), "workloadCase": w.engine_config(self.case)["workloadCase"],
                        "outputExtent": [64, 64], "renderExtent": [64, 64], "hidden": True,
                        "validationRequested": False, "measurementKind": "normal-timing", "graphicsCaptureInjected": False,
                        "camera": {"temporalJitter": False}, "historyInvalidationPolicy": "reprojection-v1", "graph": [],
                        "cases": [{"round": 1, "variant": "swWorkControl", "fullHardware": False,
                                   "before": snapshot, "after": copy.deepcopy(snapshot), "frames": 8, "framesFile": "frames.json"}]}
        self.frames = [{"frame": i, "streaming": [{"softwareRaster": self.shader, "residentPages": 1,
                                                   "textureUpgrades": 0, "textureDowngrades": 0}],
                        "scopes": [{"path": path, "gpuMs": ms} for path, ms in
                                   (("root/RenderGraph GPU envelope", 4), ("root/Stream early/Software raster", .5),
                                    ("root/Stream late/Software raster", .1))]} for i in range(8)]

    def analyze(self):
        w.save(self.path / "Capture.json", self.capture)
        # Allow negative NaN input to exercise fail-closed parsing.
        (self.path / "frames.json").write_text(json.dumps(self.frames), encoding="utf-8")
        return w.analyze_run(self.path, self.case)

    def test_valid_repeatability_and_independent_unit(self):
        result = self.analyze()
        aa = w.compare_runs([result, copy.deepcopy(result), copy.deepcopy(result)], self.case)
        self.assertEqual(aa["status"], "stable")
        self.assertFalse(aa["candidateAccepted"])
        with self.assertRaises(ValueError):
            w.compare_runs([result], self.case)

    def test_offline_cli_keeps_validation_schema_and_aligned_totals(self):
        # The software total is the median of per-frame sums. Odd and even
        # windows exercise both median paths. The two phase medians can be zero.
        for count in (8, 9):
            self.case["sampleFrames"] = count
            self.capture["cases"][0]["frames"] = count
            self.capture["config"] = w.engine_config(self.case)
            if len(self.frames) < count:
                self.frames.append({**copy.deepcopy(self.frames[0]), "frame": count - 1})
            for i, frame in enumerate(self.frames):
                for scope, ms in zip(frame["scopes"], (4 + i / 8, .8 if i < 4 else 0., 1. if 4 <= i < 8 else 0.)):
                    scope["gpuMs"] = ms
            reference = self.analyze()
            self.assertGreater(reference["timings"]["softwareTotalMs"]["median"], 0)
            wire = copy.deepcopy(reference["timings"])
            for metric in wire.values():
                metric["samples"] = {"$type": "u64", "value": str(count)}

            def call(args, **kwargs):
                self.assertEqual(args[1:-1], ["--json", "perf", "analyze", "--spec"])
                self.assertEqual(kwargs["timeout"], 10)
                spec = w.load(args[-1])
                self.assertEqual(set(spec), {"protocol", "sampleFrames", "rounds",
                                             "graphGpuMs", "softwareEarlyMs", "softwareLateMs"})
                self.assertEqual(spec["softwareEarlyMs"], [row["scopes"][1]["gpuMs"] for row in self.frames])
                return subprocess.CompletedProcess(args, 0, json.dumps({"status": "ok", "result": wire}))

            with patch.object(w.subprocess, "run", side_effect=call):
                self.assertEqual(w.analyze_run(self.path, self.case, perf_ctl=Path(__file__)), reference)
                wire["graphGpuMs"]["samples"]["value"] = "0"
                with self.assertRaisesRegex(ValueError, "sample count"):
                    w.analyze_run(self.path, self.case, perf_ctl=Path(__file__))
            with patch.object(w.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "failed")):
                with self.assertRaisesRegex(ValueError, "metallicctl perf analyze failed"):
                    w.analyze_run(self.path, self.case, perf_ctl=Path(__file__))
            if ctl := os.environ.get("METALLIC_TEST_PERF_CTL"):
                self.assertEqual(w.analyze_run(self.path, self.case, perf_ctl=Path(ctl)), reference)

    def test_unknown_case_fields_and_invalid_variant(self):
        for patch in ({"variant": "guess"}, {"scope": "dispatch"}, {"width": True},
                      {"warmupSeconds": float("nan")}, {"sampleFrame": 64}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                w.validate_case({**self.case, **patch})

    def test_wrong_shader_or_queue(self):
        for key, value in (("entryPoint", "streamClusterRasterLegacyMain"), ("queue", "compute"),
                           ("spirvFnv1a64", ""), ("paramsHzbValid", False)):
            before = self.capture["cases"][0]["before"]["productionDispatches"][0]
            original = before[key]
            before[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.analyze()
            before[key] = original

    def test_zero_work(self):
        for phase in w.PHASES:
            self.capture["cases"][0]["before"][phase]["softwareClusters"] = 0
        with self.assertRaisesRegex(ValueError, "Zero software"):
            self.analyze()

    def test_frozen_input_drift(self):
        self.capture["cases"][0]["after"][w.PHASES[0]]["softwareListHash"] = "changed"
        with self.assertRaisesRegex(ValueError, "changed within run"):
            self.analyze()

    def test_output_tampering(self):
        (self.path / "VBuffer.depth.bin").write_bytes(b"\0" * 16384)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.analyze()

    def test_missing_phase_and_nan_timestamp(self):
        removed = self.frames[0]["scopes"].pop(1)
        with self.assertRaisesRegex(ValueError, "nonfinite timing"):
            self.analyze()
        self.frames[0]["scopes"].insert(1, removed)
        self.frames[0]["scopes"][1]["gpuMs"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-standard JSON constant"):
            self.analyze()

    def test_instrumented_cannot_qualify_aa(self):
        for key in ("graphicsCaptureInjected", "gpuTraceInjected", "renderDocInjected", "pipelineStatisticsRequested", "nvPerfRequested", "shaderTraceRequested"):
            self.capture[key] = True
            result = self.analyze()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "instrumented"):
                w.compare_runs([result] * 3, self.case)
            self.capture[key] = False

    def test_diagnostic_scope_in_measurement(self):
        self.frames[0]["scopes"].append({"path": "root/SW workload replay (diagnostic)", "gpuMs": 0.1})
        with self.assertRaisesRegex(ValueError, "Diagnostic work"):
            self.analyze()

    def test_cross_run_mismatch_and_noisy_timing(self):
        first = self.analyze()
        second = copy.deepcopy(first)
        second["identity"]["snapshot"]["cutHash"] = "different"
        with self.assertRaisesRegex(ValueError, "Cross-run"):
            w.compare_runs([first, first, second], self.case)
        second = copy.deepcopy(first)
        second["timings"]["graphGpuMs"]["median"] *= 2
        self.assertEqual(w.compare_runs([first, first, second], self.case)["status"], "inconclusive")

    def test_evidence_path_escape(self):
        self.capture["cases"][0]["before"]["VBuffer.depth"]["file"] = "../outside.bin"
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.analyze()

    def test_failed_manifest_cannot_be_requalified(self):
        w.save(self.path / "Manifest.json", {"protocol": "metallic-workload-evidence-v1", "status": "failed"})
        with self.assertRaisesRegex(ValueError, "did not finish"):
            w.verify(self.path)

    def test_frozen_texture_counters_are_cumulative(self):
        for frame in self.frames:
            frame["streaming"][0]["textureUpgrades"] = 403
            frame["streaming"][0]["textureDowngrades"] = 8
        self.assertTrue(self.analyze()["valid"])
        self.frames[-1]["streaming"][0]["textureUpgrades"] += 1
        with self.assertRaisesRegex(ValueError, "Residency changed"):
            self.analyze()

    def test_history_case_requires_nonzero_late(self):
        self.case["primeCameraOffset"] = [0, 0, 3]
        self.capture["config"] = w.engine_config(self.case)
        self.assertTrue(self.analyze()["valid"])
        self.capture["cases"][0]["before"][w.PHASES[1]]["softwareClusters"] = 0
        with self.assertRaisesRegex(ValueError, "zero late"):
            self.analyze()
        for offset in ([0, 0, 0], [1], [float("nan"), 0, 1], [True, 0, 1]):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                w.validate_case({**self.case, "primeCameraOffset": offset})

    def test_competition_uses_overlapping_intervals(self):
        self.capture["cases"][0].update(measurementBeginUnixMs=1500, measurementEndUnixMs=2000)
        w.save(self.path / "Capture.json", self.capture)
        (self.path / "GpuProcesses.csv").write_text(
            'timestamp,pid,process,engine,utilization\n'
            '1970-01-01T00:00:01+00:00,12,irrelevant,3d,99\n'
            '1970-01-01T00:00:02.100+00:00,42,Metallic,3d,90\n'
            '1970-01-01T00:00:02.100+00:00,13,browser,3d,2\n', encoding='utf-8')
        result = w.competition_summary(self.path, 42)
        self.assertTrue(result['covered'])
        self.assertEqual([p['process'] for p in result['otherProcesses']], ['browser'])

    def test_declared_asset_closure_and_missing_dependency(self):
        graph, scene, stream = (self.path / n for n in ('graph.json', 'scene.gltf', 'stream.bin'))
        graph.write_text('{}')
        scene.write_text(json.dumps({'images': [{'uri': 'texture%20a.bin'}, {'uri': 'data:embedded'}]}))
        stream.write_bytes(b'stream')
        texture = self.path / 'texture a.bin'
        texture.write_bytes(b'texture')
        with patch.object(assets, 'ROOT', self.path):
            self.assertEqual(set(assets.dependencies(graph, scene, stream)), {graph, scene, stream, texture})
            texture.unlink()
            with self.assertRaisesRegex(ValueError, 'Missing glTF'):
                assets.dependencies(graph, scene, stream)

    def test_declared_asset_closure_rejects_repository_escape(self):
        repository = self.path / 'repository'
        repository.mkdir()
        graph, scene, stream = (repository / n for n in ('graph.json', 'scene.gltf', 'stream.bin'))
        stream.write_bytes(b'stream')
        outside = self.path / 'outside.bin'
        outside.write_bytes(b'outside')
        with patch.object(assets, 'ROOT', repository):
            for source in ('graph', 'scene', 'stream'):
                with self.subTest(source=source):
                    graph.write_text(json.dumps({'asset': 'Asset/../../outside.bin'} if source == 'graph' else {}))
                    scene.write_text(json.dumps({'buffers': [{'uri': '../outside.bin'}]} if source == 'scene' else {}))
                    with self.assertRaisesRegex(ValueError, 'Asset closure leaves repository'):
                        assets.dependencies(graph, scene, outside if source == 'stream' else stream)

    def test_load_and_file_in_reject_nan_and_absolute_paths(self):
        bad_json = self.path / 'bad.json'
        bad_json.write_text('{"x": NaN}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Non-standard JSON constant'):
            w.load(bad_json)
        valid_file = self.path / 'sub.bin'
        valid_file.write_bytes(b'ok')
        self.assertEqual(w.file_in(self.path, 'sub.bin'), valid_file.resolve())
        with self.assertRaisesRegex(ValueError, 'Evidence path must be relative'):
            w.file_in(self.path, str(valid_file.resolve()))


if __name__ == "__main__":
    unittest.main()
