import importlib.util
import contextlib
import io
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/Perf"))
import MaterialBaseline as baseline


class MaterialBaselineIdentityTests(unittest.TestCase):
    def test_cache_policy_uses_actual_warmup_window(self):
        self.assertIn("frames 0-31 excluded", baseline.capture_cache_policy(32))
        self.assertIn("frames 0-127 excluded", baseline.capture_cache_policy(128))
        self.assertIn("no warmup frames excluded", baseline.capture_cache_policy(0))

    def test_explicit_node_queue_contract(self):
        expected = {"PathTrace": 0, "AutoExposure": 0, "ColorGrading": 1, "FinalBlit": 1}
        nodes = [dict(name=name, queue=queue) for name, queue in expected.items()]
        baseline.validate_node_queues(nodes, expected)
        for changed in (nodes[:-1], nodes + [nodes[0]], nodes + [dict(name="Extra", queue=0)],
                        nodes[:-1] + [dict(name="FinalBlit", queue=0)],
                        nodes[:-1] + [dict(name="FinalBlit", queue=True)]):
            with self.subTest(nodes=changed), self.assertRaisesRegex(ValueError, "node timing queue"):
                baseline.validate_node_queues(changed, expected)
        with self.assertRaisesRegex(ValueError, "asynchronous timing scope"):
            baseline.validate_node_queues(nodes)
        for malformed in ({}, [], {"Unknown": 3}, {"Boolean": True}, {"Float": 1.0}, {"": 0}):
            with self.subTest(expected=malformed), self.assertRaisesRegex(ValueError, "expectedNodeQueues"):
                baseline.validate_node_queues(nodes, malformed)

    def test_run_count_cli_default_and_valid_range(self):
        for count in (None, 1, 2, 3, 10):
            with self.subTest(count=count):
                argv = ["MaterialBaseline.py", "run", "--exe", "test.exe", "--output", "capture"]
                if count is not None:
                    argv += ["--runs", str(count)]
                with patch.object(sys, "argv", argv), patch.object(baseline, "run") as capture:
                    baseline.main()
                self.assertEqual(capture.call_args.args[0].runs, 3 if count is None else count)

    def test_run_count_cli_rejects_invalid_values(self):
        for count in ("0", "11", "1.5"):
            with self.subTest(count=count), contextlib.redirect_stderr(io.StringIO()), \
                    patch.object(sys, "argv", ["MaterialBaseline.py", "run", "--exe", "test.exe",
                                              "--output", "capture", "--runs", count]), \
                    patch.object(baseline, "run") as capture:
                with self.assertRaises(SystemExit) as raised:
                    baseline.main()
                self.assertEqual(raised.exception.code, 2)
                capture.assert_not_called()

    def test_identity_does_not_require_access_to_optional_submodule_worktrees(self):
        def git(command, **kwargs):
            if command[1] == "status" and "--ignore-submodules=all" not in command:
                raise baseline.subprocess.CalledProcessError(128, command, stderr="External/ImGuizmo: Permission denied")
            return {"rev-parse": "commit", "status": " M Shaders/Glass.slang", "ls-files": "160000 gitlink 0\tExternal/ImGuizmo"}[command[1]]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("Shaders", "Source", "tests/rhi"):
                (root / name).mkdir(parents=True)
            with patch.object(baseline, "ROOT", root), patch.object(baseline, "__file__", str(root / "Tools/Perf/MaterialBaseline.py")), \
                    patch.object(baseline, "asset_paths", return_value=[]), \
                    patch.object(baseline, "digest", return_value="hash"), \
                    patch.object(baseline.platform, "platform", return_value="test-platform"), \
                    patch.object(baseline.subprocess, "check_output", side_effect=git):
                result = baseline.identity(root / "tests/MetallicRHITests.exe")
        self.assertEqual(result["status"], "M Shaders/Glass.slang")
        self.assertIn("External/ImGuizmo", result["submodules"])
        self.assertIn("not inspected", result["statusScope"])
        self.assertTrue(result["binaries"])
        self.assertTrue(result["sources"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Optional baseline tooling requires numpy")
class MaterialBaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "fixtures").mkdir()
        cases = []
        for name, node, scope in [("OpenPBRPathTrace", "Reference", "Path trace shading"),
                                  ("OpenPBRDeferred", "Deferred", "Material classification"),
                                  ("RTXCRChiang", "PathTrace", "Path trace shading")]:
            cases.append({"id": name, "width": 1, "height": 1, "format": "RGBA32F", "image": name + ".rgba32f",
                          "frames": [{"frame": f, "executionId": f + 1, "graphMs": 1.0,
                                      "nodes": [{"name": node, "gpuMs": 0.8,
                                                 "sections": [{"name": scope, "gpuMs": 0.7}]}]} for f in range(32, 96)]})
        baseline.save(self.root / "fixtures/Cases.json", {"cases": [{"id": c["id"], "width": 1, "height": 1} for c in cases]})
        baseline.save(self.root / "Process.json", {"exitCodes": [0, 0, 0]})
        for index in range(3):
            run = self.root / f"run-{index}"
            run.mkdir()
            baseline.save(run / "MaterialBaseline.json", {"validation": False, "cases": cases})
            for case in cases:
                (run / case["image"]).write_bytes(struct.pack("<4f", 0.2, 0.4, 0.6, 1))
        baseline.seal(self.root)

    def mutate(self, action):
        path = self.root / "run-0/MaterialBaseline.json"
        report = baseline.read(path)
        action(report)
        baseline.save(path, report)
        baseline.seal(self.root)

    def set_run_count(self, count):
        for index in range(1, 10):
            path = self.root / f"run-{index}"
            if path.exists():
                shutil.rmtree(path)
            if index < count:
                shutil.copytree(self.root / "run-0", path)
        baseline.save(self.root / "Process.json", {"runCount": count, "exitCodes": [0] * count})
        baseline.seal(self.root)

    def test_explicit_run_counts(self):
        for count in (1, 2, 3, 10):
            with self.subTest(count=count):
                self.set_run_count(count)
                result = baseline.verify(self.root)
                self.assertTrue(result["verified"])
                self.assertEqual(result["runCount"], count)
                for aa in result["imageAA"].values():
                    if count == 1:
                        self.assertFalse(aa["qualified"])
                        self.assertIsNone(aa["exact"])
                        self.assertIsNone(aa["maxAbsoluteDifference"])
                        self.assertEqual(aa["rgbRMSE"], [])
                        self.assertIn("untested", aa["meaning"])
                    else:
                        self.assertTrue(aa["exact"])
                        self.assertEqual(len(aa["rgbRMSE"]), count - 1)

    def test_exact_requires_same_bits_and_format(self):
        name = "OpenPBRPathTrace"
        for i in range(3):
            (self.root / f"run-{i}/{name}.rgba32f").write_bytes(struct.pack("<4f", 0.0, 0.5, 1, 1))
        baseline.save(self.root / "Identity.json", {"workload": "synthetic"})
        (self.root / "GPU.csv").write_text("name,uuid,driver\ngpu,id,1\n")
        baseline.seal(self.root)
        copy = tempfile.TemporaryDirectory()
        self.addCleanup(copy.cleanup)
        candidate = Path(copy.name) / "candidate"
        shutil.copytree(self.root, candidate)
        self.assertTrue(baseline.compare(self.root, candidate)["cases"][name]["exact"])
        for fmt, payload in (("RGBA32F", struct.pack("<4f", -0.0, 0.5, 1, 1)),
                             ("RGBA16F", struct.pack("<4e", 0.0, 0.5, 1, 1))):
            with self.subTest(format=fmt):
                (self.root / f"run-0/{name}.rgba32f").write_bytes(payload)
                self.mutate(lambda report: report["cases"][0].update(format=fmt))
                result = baseline.compare(self.root, candidate)
                self.assertFalse(result["baselineAA"][name]["exact"])
                self.assertFalse(result["cases"][name]["exact"])
                self.assertEqual(result["cases"][name]["rmse"], 0)

    def test_execution_evidence_is_checked_and_reported(self):
        self.set_run_count(1)
        self.assertEqual(baseline.verify(self.root)["executionContexts"], [None])

        def add_context(report):
            report["executionContext"] = dict(processId=420, selectedTests=1, baselineOrdinal=1)
            for case in report["cases"]:
                case["frameCount"] = 256
                case["frameSequence"] = dict(captureFrame=255, executionIds=list(range(256)), firstEnvironmentReadyFrame=0)
                case["environmentTransitions"] = [dict(frame=0, status=2, mapAvailable=True)]
                for frame in case["frames"]:
                    frame["executionId"] = frame["frame"]

        self.mutate(add_context)
        context, = baseline.verify(self.root)["executionContexts"]
        self.assertEqual(context["processId"], 420)
        self.assertEqual(context["firstEnvironmentReadyFrame"]["OpenPBRPathTrace"], 0)
        for message, change in (
                ("Isolated", lambda r: r["executionContext"].update(selectedTests=2)),
                ("sequence", lambda r: r["cases"][0]["frameSequence"]["executionIds"].pop()),
                ("sequence", lambda r: r["cases"][0]["frames"][0].update(executionId=99)),
                ("Environment", lambda r: r["cases"][0]["frameSequence"].update(firstEnvironmentReadyFrame=1)),
                ("Environment", lambda r: r["cases"][0]["environmentTransitions"][0].update(status=1))):
            with self.subTest(message=message):
                self.mutate(add_context)
                self.mutate(change)
                with self.assertRaisesRegex(ValueError, message):
                    baseline.verify(self.root)

    def test_streaming_priming_is_excluded_from_the_gpu_sample_budget(self):
        spec = dict(id="Fiber", samplesPerFrame=4, accumulatedSpp=1024, streamingPrimeFrames=8)
        config = dict(frames=256, cases=[spec])
        sequence = dict(captureFrame=255, firstEnvironmentReadyFrame=0,
                        streamingPrime=[dict(executionId=i, mapAvailable=True) for i in range(8)],
                        executionIds=list(range(8, 264)), accumulatedFrames=256)
        case = dict(**spec, frameSequence=sequence, environmentTransitions=[dict(frame=0, status=2, mapAvailable=True)],
                    warmup=[dict(frame=0, executionId=8)], frames=[dict(frame=32, executionId=40)])
        report = dict(cases=[case])
        with self.assertRaisesRegex(ValueError, "context"):
            baseline.capture_context(report, config)
        report["executionContext"] = dict(selectedTests=1, baselineOrdinal=1)
        context = baseline.capture_context(report, config)
        self.assertEqual(context["executionRanges"]["Fiber"],
                         dict(first=8, last=263, streamingPrimeFrames=8, accumulatedFrames=256))
        for field, invalid, message in (("accumulatedFrames", 254, "accumulation"),
                                        ("streamingPrime", [], "priming"),
                                        ("executionIds", list(range(256)), "sequence")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                baseline.capture_context(dict(report, cases=[dict(case, frameSequence=dict(sequence, **{field: invalid}))]),
                                         config)

    def test_legacy_requires_three_processes(self):
        self.assertEqual(baseline.verify(self.root)["runCount"], 3)
        self.set_run_count(1)
        baseline.save(self.root / "Process.json", {"exitCodes": [0]})
        baseline.seal(self.root)
        with self.assertRaisesRegex(ValueError, "Exactly 3"):
            baseline.verify(self.root)

    def test_declared_count_report_and_exit_code_mismatches_rejected(self):
        for count, codes in [(1, [0]), (3, [0]), (3, [0, 0, 1]), (3, [0, 0, 0, 0])]:
            with self.subTest(count=count, codes=codes):
                baseline.save(self.root / "Process.json", {"runCount": count, "exitCodes": codes})
                baseline.seal(self.root)
                with self.assertRaisesRegex(ValueError, "successful independent processes"):
                    baseline.verify(self.root)

    def test_invalid_recorded_counts_rejected(self):
        for count in (0, 11, 1.5, True, "3", None):
            with self.subTest(count=count):
                baseline.save(self.root / "Process.json", {"runCount": count, "exitCodes": [0, 0, 0]})
                baseline.seal(self.root)
                with self.assertRaisesRegex(ValueError, "runCount must"):
                    baseline.verify(self.root)

    def test_harness_archive_copies_are_not_additional_processes(self):
        target = self.root / "run-0/reports/cases/0"
        target.mkdir(parents=True)
        baseline.save(target / "MaterialBaseline.json", {})
        baseline.seal(self.root)
        self.assertTrue(baseline.verify(self.root)["verified"])

    def test_changed_file_rejected(self):
        (self.root / "run-0/OpenPBRDeferred.rgba32f").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "hash changed"):
            baseline.verify(self.root)

    def test_missing_frames_rejected_even_with_valid_hashes(self):
        self.mutate(lambda r: r["cases"][0]["frames"].pop())
        with self.assertRaisesRegex(ValueError, "timing frames"):
            baseline.verify(self.root)

    def test_diagnostic_timings_rejected(self):
        self.mutate(lambda r: r.update(validation=True))
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            baseline.verify(self.root)

    def test_absent_scope_not_zero(self):
        self.mutate(lambda r: r["cases"][1]["frames"][0]["nodes"][0].update(sections=[]))
        with self.assertRaisesRegex(ValueError, "GPU scope"):
            baseline.verify(self.root)

    def test_case_configuration_drift_rejected(self):
        self.mutate(lambda r: r["cases"][0].update(width=2))
        with self.assertRaisesRegex(ValueError, "fixed fixture"):
            baseline.verify(self.root)

    def test_nonfinite_hdr_rejected(self):
        (self.root / "run-0/OpenPBRDeferred.rgba32f").write_bytes(struct.pack("<4f", float("nan"), 0, 0, 1))
        baseline.seal(self.root)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            baseline.verify(self.root)

    def test_custom_case_count_and_window(self):
        config = baseline.read(self.root / "fixtures/Cases.json")
        config.update(warmupFrames=3, timingFrames=4)
        config["cases"] = [dict(id="Custom", width=1, height=1, requiredTiming=["Reference", None])]
        baseline.save(self.root / "fixtures/Cases.json", config)
        for index in range(3):
            path = self.root / f"run-{index}/MaterialBaseline.json"
            report = baseline.read(path)
            case = report["cases"][0]
            case.update(id="Custom", requiredTiming=["Reference", None])
            case["frames"] = case["frames"][:4]
            for frame, data in enumerate(case["frames"], 3):
                data["frame"] = frame
            report["cases"] = [case]
            baseline.save(path, report)
        baseline.seal(self.root)
        self.assertTrue(baseline.verify(self.root)["verified"])
        self.mutate(lambda r: r["cases"][0]["frames"][0]["nodes"][0].update(gpuMs=-1))
        with self.assertRaisesRegex(ValueError, "Invalid material pass time"):
            baseline.verify(self.root)

    def test_invalid_catalog_hdr_is_preserved_and_excluded(self):
        config = baseline.read(self.root / "fixtures/Cases.json")
        config["version"] = 2
        for spec in config["cases"]:
            spec["backend"] = "Deferred" if spec["id"] == "OpenPBRDeferred" else "PT"
            if spec["id"] == "OpenPBRPathTrace":
                spec["expectedNodeQueues"] = {"Reference": 0, "FinalBlit": 1}
        baseline.save(self.root / "fixtures/Cases.json", config)
        for index in range(3):
            path = self.root / f"run-{index}/MaterialBaseline.json"
            report = baseline.read(path)
            for case in report["cases"]:
                case.update(validHDR=True, nonfiniteComponents=0, resolvedGraph={},
                            environmentTransitions=[dict(frame=0, mapAvailable=True)],
                            backend="Deferred" if case["id"] == "OpenPBRDeferred" else "PT")
                for frame in case["frames"]:
                    frame["asyncComputeBranches"] = 2 if case["backend"] == "Deferred" else 0
                    for node in frame["nodes"]:
                        node["queue"] = 0
                    if case["id"] == "OpenPBRPathTrace":
                        frame["nodes"].append(dict(name="FinalBlit", queue=1, gpuMs=0.1, sections=[]))
                if case["id"] == "OpenPBRPathTrace":
                    case["expectedNodeQueues"] = {"Reference": 0, "FinalBlit": 1}
            if index == 0:
                report["cases"][0].update(validHDR=False, nonfiniteComponents=1)
                (path.parent / report["cases"][0]["image"]).write_bytes(struct.pack("<4f", float("nan"), 0, 0, 1))
            baseline.save(path, report)
        baseline.seal(self.root)
        result = baseline.verify(self.root)
        self.assertEqual(result["invalidHDR"], {"OpenPBRPathTrace": {"run-0": 1}})
        self.assertNotIn("OpenPBRPathTrace", result["imageAA"])
        baseline.save(self.root / "Identity.json", {"workload": {}})
        (self.root / "GPU.csv").write_text("name,uuid,driver\nGPU,42,1\n")
        baseline.seal(self.root)
        comparison = baseline.compare(self.root, self.root)
        self.assertEqual(comparison["excludedInvalidHDR"], ["OpenPBRPathTrace"])
        self.assertEqual(set(comparison["cases"]), {"OpenPBRDeferred", "RTXCRChiang"})
        self.mutate(lambda r: r["cases"][0].update(validHDR=True))
        with self.assertRaisesRegex(ValueError, "HDR quality metadata mismatch"):
            baseline.verify(self.root)
        self.mutate(lambda r: r["cases"][0].update(validHDR=False))
        self.mutate(lambda r: r["cases"][1]["frames"][0].update(asyncComputeBranches=1))
        with self.assertRaisesRegex(ValueError, "asynchronous timing scope"):
            baseline.verify(self.root)


if __name__ == "__main__":
    unittest.main()
