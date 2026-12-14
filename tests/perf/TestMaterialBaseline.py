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


class MaterialBaselineIssue48Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_detect_build_type_accepts_release_and_relwithdebinfo_rejects_debug(self):
        for build_type in ("Release", "RelWithDebInfo"):
            cache = self.root / f"CMakeCache-{build_type}.txt"
            cache.write_text(f"CMAKE_BUILD_TYPE:STRING={build_type}\n", encoding="utf-8")
            self.assertEqual(baseline.detect_build_type(cache), build_type)
        debug_cache = self.root / "CMakeCache-Debug.txt"
        debug_cache.write_text("CMAKE_BUILD_TYPE:STRING=Debug\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Release or RelWithDebInfo"):
            baseline.detect_build_type(debug_cache)

    def test_prepare_rerun_from_source_cases_extracts_exact_subset_and_tags_roles(self):
        src_dir = self.root / "source-config"
        src_dir.mkdir()
        scene_file = self.root / "dummy.gltf"
        scene_file.write_text("{}", encoding="utf-8")
        cases = []
        for cid in (*baseline.UNSTABLE_RERUN_CASE_IDS, *baseline.NAN_RETEST_CASE_IDS, "M01_NeutralDielectric-uniform-Deferred"):
            graph_name = f"{cid}.json"
            baseline.save(src_dir / graph_name, {"name": cid})
            backend = "Deferred" if cid.endswith("-Deferred") else "PT"
            node = "Deferred" if backend == "Deferred" else "Reference"
            cases.append({
                "id": cid, "graph": graph_name, "scene": str(scene_file),
                "output": f"{node}.color", "width": 512, "height": 512,
                "requiredTiming": [node, None], "group": "Surface", "backend": backend,
            })
        baseline.save(src_dir / "Cases.json", {
            "version": 2, "frames": 97, "warmupFrames": 32, "timingFrames": 64,
            "aaRelativeRangeLimit": 0.10, "cases": cases, "assetFiles": [str(scene_file)],
        })
        out_dir = self.root / "subset-config"
        prepared = baseline.prepare_rerun(out_dir, source_cases=src_dir / "Cases.json", include_nan_retest=True)
        self.assertEqual(prepared["assetProvenance"], "original-cases-json")
        self.assertEqual(len(prepared["cases"]), 8)
        roles = {c["id"]: c["caseRole"] for c in prepared["cases"]}
        for cid in baseline.UNSTABLE_RERUN_CASE_IDS:
            self.assertEqual(roles[cid], "unstable-rerun")
        for cid in baseline.NAN_RETEST_CASE_IDS:
            self.assertEqual(roles[cid], "nan-retest")
        self.assertNotIn("M01_NeutralDielectric-uniform-Deferred", roles)

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("PIL"),
                         "Reconstruction test requires numpy and Pillow")
    def test_prepare_rerun_reconstruct_from_repo_generates_valid_cases(self):
        out_dir = self.root / "reconstructed"
        fake_env = {
            "enabled": True, "path": "Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr",
            "colorSpace": "lin_rec709", "intensity": 100.0, "rotationDegrees": 270.0, "visible": True,
        }
        with patch.object(baseline, "_calibrate_white_studio_hdri", return_value=fake_env):
            prepared = baseline.prepare_rerun(
                out_dir, reconstruct_from_repo=True, include_nan_retest=True, texture_size=256
            )
        self.assertEqual(prepared["assetProvenance"], "reconstructed-from-PreparePainter-and-WhiteStudio02-exr")
        self.assertEqual(len(prepared["cases"]), 8)
        self.assertTrue((out_dir / "Cases.json").is_file())
        self.assertTrue((out_dir / "M08_MaskedCard/textured/Front_Coverage.png").is_file())
        self.assertTrue((out_dir / "M06_SolidGlass/textured/T10mm_R00_Absorption.png").is_file())
        for spec in prepared["cases"]:
            self.assertTrue((out_dir / spec["graph"]).is_file())
            self.assertTrue(Path(spec["scene"]).is_file())
            self.assertTrue(Path(spec["scene"]).with_suffix(".metallic_scene.json").is_file())
            self.assertEqual(
                spec["expectedAsyncComputeBranches"],
                1 if spec["backend"] == "Deferred" else 0,
            )

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Stability analysis requires numpy")
    def test_analyze_stability_separates_tables_and_locates_spike_intervals(self):
        ev = self.root / "evidence"
        (ev / "fixtures").mkdir(parents=True)
        specs = [
            {"id": "M04_BrushedMetal-uniform-Deferred", "width": 1, "height": 1, "group": "Surface",
             "backend": "Deferred", "requiredTiming": ["Deferred", None],
             "expectedAsyncComputeBranches": 1, "caseRole": "unstable-rerun"},
            {"id": "S03_Coat-uniform-PT", "width": 1, "height": 1, "group": "Surface",
             "backend": "PT", "requiredTiming": ["Reference", None],
             "expectedAsyncComputeBranches": 0, "caseRole": "unstable-rerun"},
            {"id": "M06_SolidGlass-uniform-PT", "width": 1, "height": 1, "group": "Surface",
             "backend": "PT", "requiredTiming": ["Reference", None],
             "expectedAsyncComputeBranches": 0, "caseRole": "nan-retest"},
            {"id": "S05_Transmission-uniform-PT", "width": 1, "height": 1, "group": "Surface",
             "backend": "PT", "requiredTiming": ["Reference", None],
             "expectedAsyncComputeBranches": 0, "caseRole": "nan-retest"},
        ]
        baseline.save(ev / "fixtures/Cases.json", {
            "version": 2, "frames": 97, "warmupFrames": 32, "timingFrames": 64,
            "aaRelativeRangeLimit": 0.10, "assetProvenance": "synthetic-test", "cases": specs,
        })
        baseline.save(ev / "Process.json", {"runCount": 3, "exitCodes": [0, 0, 0]})

        for proc in range(3):
            run_dir = ev / f"run-{proc}"
            run_dir.mkdir()
            (run_dir / "Telemetry.csv").write_text(
                "timestamp, pstate, temperature.gpu, utilization.gpu [%], memory.used [MiB], clocks.current.sm [MHz], clocks.current.memory [MHz], power.draw [W]\n"
                f"2026/12/14 10:00:00, P0, {60 + proc}, 95 %, 2048 MiB, {2600 - proc * 50} MHz, 12000 MHz, 120.5 W\n",
                encoding="utf-8",
            )
            report_cases = []
            for spec in specs:
                cid = spec["id"]
                node_name = spec["requiredTiming"][0]
                branches = spec["expectedAsyncComputeBranches"]
                base_ms = 2.0
                if cid == "S03_Coat-uniform-PT":
                    base_ms = [3.0, 3.1, 3.9][proc]
                frames = []
                for f in range(32, 96):
                    ms = base_ms
                    if cid == "S03_Coat-uniform-PT" and proc == 2 and 48 <= f <= 52:
                        ms = 6.5
                    frames.append({
                        "frame": f, "executionId": f, "graphMs": ms + 0.05,
                        "asyncComputeBranches": branches,
                        "nodes": [{"name": node_name, "queue": 0, "gpuMs": ms, "sections": []}],
                    })
                invalid = (cid == "S05_Transmission-uniform-PT" and proc == 1)
                img_name = cid + ".rgba32f"
                (run_dir / img_name).write_bytes(
                    struct.pack("<4f", float("nan") if invalid else 0.5, 0.25, 0.1, 1.0)
                )
                report_cases.append({
                    **spec, "format": "RGBA32F", "image": img_name,
                    "validHDR": not invalid, "nonfiniteComponents": 1 if invalid else 0,
                    "resolvedGraph": {}, "environmentTransitions": [{"frame": 0, "mapAvailable": True}],
                    "frames": frames,
                })
            baseline.save(run_dir / "MaterialBaseline.json", {"validation": False, "cases": report_cases})
        baseline.seal(ev)

        analysis = baseline.analyze_stability(ev)
        self.assertEqual([r["id"] for r in analysis["stableBaselineTable"]], ["M04_BrushedMetal-uniform-Deferred"])
        self.assertEqual([r["id"] for r in analysis["unstableObservationTable"]], ["S03_Coat-uniform-PT"])
        self.assertEqual([r["id"] for r in analysis["nanRetestTable"]], ["M06_SolidGlass-uniform-PT"])
        self.assertEqual([r["id"] for r in analysis["invalidHdrTable"]], ["S05_Transmission-uniform-PT"])
        unstable = analysis["unstableObservationTable"][0]
        self.assertFalse(unstable["stable"])
        self.assertGreater(unstable["passAaRelativeRange"], 0.10)
        proc3_spikes = unstable["perProcess"][2]["materialPass"]["spikeIntervals"]
        self.assertEqual(len(proc3_spikes), 1)
        self.assertEqual((proc3_spikes[0]["startFrame"], proc3_spikes[0]["endFrame"]), (48, 52))
        self.assertEqual(proc3_spikes[0]["frameCount"], 5)
        self.assertEqual(unstable["perProcess"][0]["telemetry"]["smClockMHz"]["median"], 2600.0)

    def test_scale_sweep_pipeline_executables_and_summary_verification(self):
        sweep = self.root / "scale-sweep"
        (sweep / "diagnostics/executables/pso-1").mkdir(parents=True)
        (sweep / "diagnostics/executables/pso-16").mkdir(parents=True)
        (sweep / "diagnostics/executables/pso-64").mkdir(parents=True)

        spirv_hashes = {1: 111001, 16: 111016, 64: 111064}
        pt_hashes = {1: 222001, 16: 222016, 64: 222064}
        for p in (1, 16, 64):
            baseline.save(sweep / f"diagnostics/executables/pso-{p}/manifest.json", {
                "status": "queried",
                "shader": "ScenePathTracePass.Base",
                "entry_point": "visibilityBufferDeferredBinnedMain",
                "input_spirv_fnv1a64": spirv_hashes[p],
                "device_spirv_fnv1a64": spirv_hashes[p] + 1,
                "executables": [{
                    "name": "compute", "subgroup_size": 32,
                    "statistics": [
                        {"name": "Register Count", "value": 48 + p},
                        {"name": "Binary Size", "value": 10000 + p * 200},
                        {"name": "Shared Memory Size", "value": 4096},
                        {"name": "Local Memory Size", "value": 0},
                    ],
                }],
            })
        diag_log_lines = []
        for p in (1, 16, 64):
            ck = f"{p:016x}"
            diag_log_lines.append(
                f"[PipelineStatisticsBinding] cacheKey={ck} inputSpirvFnv1a64={pt_hashes[p]} "
                f"deviceSpirvFnv1a64={pt_hashes[p] + 1} shader=ScenePathTracePass.Base entry=openPbrRayQueryPathTraceMain"
            )
            diag_log_lines.append(
                f"[PipelineStatistics] entry=openPbrRayQueryPathTraceMain spirv={ck} executable=compute subgroup=32 "
                f"Register Count={80 + p} (Temporary registers)"
            )
        (sweep / "diagnostics/stdout.log").write_text("\n".join(diag_log_lines) + "\n", encoding="utf-8")

        def build_report(pipeline_stats, jitter=0.0):
            cells = []
            for p in (1, 16, 64, 256):
                for inst in (1, 100, 1000):
                    cid = f"P{p}_I{inst}"
                    if p > 64:
                        cells.append({
                            "id": cid, "requestedPrograms": p, "requestedInstances": inst,
                            "compiledPrograms": 0, "materialInstanceCount": max(p, inst),
                            "renderedMeshInstanceCount": inst, "activeScreenPrograms": 0,
                            "budgetLimit": 64, "status": "rejected_over_budget",
                            "diagnostic": "Material Value program: Scene exceeds 64 custom Value programs",
                            "renderRejected": True, "renderResult": "InvalidArgument",
                            "frontendBuildMs": 1.25, "compiler": None, "deferred": None, "pathTrace": None,
                        })
                    else:
                        cells.append({
                            "id": cid, "requestedPrograms": p, "requestedInstances": inst,
                            "compiledPrograms": p, "materialInstanceCount": max(p, inst),
                            "materialValueBufferBytes": max(p, inst) * 336,
                            "renderedMeshInstanceCount": inst, "activeScreenPrograms": min(p, inst),
                            "budgetLimit": 64, "status": "measured", "diagnostic": None,
                            "frontendBuildMs": 0.5 + 0.02 * p,
                            "compiler": {
                                "programSetKey": 900 + p, "generatedSlangBytes": 2000 + p * 400,
                                "deferredClass3": {
                                    "module": "Features/VisibilityBuffer/VisibilityBufferDeferred",
                                    "entry": "visibilityBufferDeferredBinnedMain",
                                    "compileWallMs": 100.0 + p * 5.0, "compilerTotalMs": 95.0 + p * 5.0,
                                    "codeGenerationMs": 40.0 + p * 2.0, "linkMs": 10.0,
                                    "spirvBytes": 30000 + p * 1200, "inputSpirvFnv1a64": spirv_hashes[p],
                                    "cacheHit": False, "compilerExecuted": True,
                                },
                                "deferredClass4": {
                                    "module": "Features/VisibilityBuffer/VisibilityBufferDeferred",
                                    "entry": "visibilityBufferDeferredBinnedMain",
                                    "compileWallMs": 110.0 + p * 5.0, "compilerTotalMs": 105.0 + p * 5.0,
                                    "codeGenerationMs": 45.0 + p * 2.0, "linkMs": 11.0,
                                    "spirvBytes": 32000 + p * 1200, "inputSpirvFnv1a64": spirv_hashes[p],
                                    "cacheHit": False, "compilerExecuted": True,
                                },
                                "pathTrace": {
                                    "module": "Features/PathTracing/OpenPBRRayQueryPathTrace",
                                    "entry": "openPbrRayQueryPathTraceMain",
                                    "compileWallMs": 200.0 + p * 8.0, "compilerTotalMs": 195.0 + p * 8.0,
                                    "codeGenerationMs": 90.0 + p * 4.0, "linkMs": 20.0,
                                    "spirvBytes": 60000 + p * 1800, "inputSpirvFnv1a64": pt_hashes[p],
                                    "cacheHit": False, "compilerExecuted": True,
                                },
                            },
                            "deferred": {
                                "firstFrameWallMs": 50.0, "graphMedianMs": 0.6 + 0.005 * p + jitter,
                                "materialPassMedianMs": 0.4 + 0.004 * p + jitter,
                                "sectionMediansMs": {"Material classification": 0.05, "Deferred shading": 0.35 + 0.004 * p},
                                "validHDR": True, "nonfiniteComponents": 0, "frames": [],
                            },
                            "pathTrace": {
                                "firstFrameWallMs": 80.0, "graphMedianMs": 1.0 + 0.01 * p + jitter,
                                "materialPassMedianMs": 0.95 + 0.01 * p + jitter,
                                "sectionMediansMs": {"Path trace shading": 0.90 + 0.01 * p},
                                "validHDR": True, "nonfiniteComponents": 0, "frames": [],
                            },
                        })
            return {
                "protocol": "metallic-material-program-scale-v1", "status": "passed",
                "validation": False, "pipelineStatisticsRequested": pipeline_stats,
                "budgetLimit": 64, "cells": cells,
            }

        for idx in range(3):
            run_dir = sweep / f"run-{idx}"
            run_dir.mkdir()
            baseline.save(run_dir / "MaterialProgramScaleSweep.json", build_report(False, jitter=idx * 0.002))
        baseline.save(sweep / "diagnostics/MaterialProgramScaleSweep.json", build_report(True))
        baseline.save(sweep / "Process.json", {"runCount": 3, "exitCodes": [0, 0, 0], "diagnosticExitCode": 0})
        baseline.seal(sweep)

        summary = baseline.summarize_scale_sweep(sweep)
        self.assertTrue(summary["verified"])
        self.assertEqual(len(summary["measuredCells"]), 9)
        self.assertEqual(len(summary["rejectedOverBudgetCells"]), 3)
        p64_i1000 = next(c for c in summary["measuredCells"] if c["id"] == "P64_I1000")
        self.assertEqual(p64_i1000["compiler"]["deferredClass3"]["registerCount"], 112)
        self.assertEqual(p64_i1000["compiler"]["pathTrace"]["registerCount"], 144)
        self.assertTrue(p64_i1000["deferred"]["stable"])
        self.assertTrue(all("64" in c["diagnostic"] for c in summary["rejectedOverBudgetCells"]))

        # Verify tampering with 256-program rejection is caught fail-closed.
        broken = baseline.read(sweep / "run-0/MaterialProgramScaleSweep.json")
        p256 = next(c for c in broken["cells"] if c["id"] == "P256_I1")
        p256["renderRejected"] = False
        baseline.save(sweep / "run-0/MaterialProgramScaleSweep.json", broken)
        baseline.seal(sweep)
        with self.assertRaisesRegex(ValueError, "not strictly rejected"):
            baseline.summarize_scale_sweep(sweep)

    def test_parse_nsight_gputrace_export_hierarchy_and_metric_categorization(self):
        export_dir = self.root / "nsight-export"
        export_dir.mkdir()
        (export_dir / "REPRO_INFO.xls").write_text(
            "GPU\tNVIDIA GeForce RTX 5060\nGPU Clocks\tUnaltered\nMetric Set\tTop-Level Triage\n",
            encoding="utf-8",
        )
        (export_dir / "D3DPERF_EVENTS.xls").write_text(
            "event_text\ttime_ms\ttime_ms\n"
            "Frame\t4.10\t4.05\n"
            "        RenderGraphPass: Deferred (VisibilityBufferDeferredPass)\t3.40\t3.38\n"
            "                Material classification\t0.14\t0.14\n"
            "                Deferred shading\t3.20\t3.19\n",
            encoding="utf-8",
        )
        (export_dir / "GPUTRACE_REGIMES.xls").write_text(
            "flattened_event_name\tGPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed\t"
            "GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed\t"
            "sm__warps_active.avg.pct_of_peak_sustained_active\t"
            "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct\t"
            "GPUTrace.l1tex__throughput.avg.pct_of_peak_sustained_elapsed\n"
            "Frame\t20.0\t21.0\t30.0\t45.0\t25.0\n"
            "Frame/RenderGraphPass: Deferred (VisibilityBufferDeferredPass)\t32.5\t33.0\t41.2\t51.8\t38.4\n"
            "Frame/RenderGraphPass: Deferred (VisibilityBufferDeferredPass)/Material classification\t18.0\t18.2\t22.0\t12.0\t15.5\n"
            "Frame/RenderGraphPass: Deferred (VisibilityBufferDeferredPass)/Deferred shading\t34.1\t34.5\t42.0\t54.2\t40.1\n",
            encoding="utf-8",
        )
        parsed = baseline.parse_nsight_gputrace_export(export_dir)
        self.assertEqual(parsed["measurementKind"], "diagnostic")
        self.assertFalse(parsed["performanceEligible"])
        self.assertEqual(parsed["reproInfo"]["GPU Clocks"], "Unaltered")
        self.assertEqual(parsed["matchedRangeCount"], 3)
        shading = next(r for r in parsed["passBreakdown"] if r["leafName"] == "Deferred shading")
        self.assertEqual(shading["durationMsColumns"], [3.20, 3.19])
        self.assertEqual(len(shading["stallMetrics"]), 1)
        self.assertEqual(shading["stallMetrics"][0]["value"], 54.2)
        self.assertEqual(len(shading["occupancyMetrics"]), 1)
        self.assertEqual(shading["occupancyMetrics"][0]["value"], 42.0)
        # Duplicate SM throughput columns remain preserved with distinct 1-based column indices.
        sm_cols = [m for m in shading["throughputMetrics"] if "sm__throughput" in m["name"]]
        self.assertEqual([(m["column"], m["value"]) for m in sm_cols], [(2, 34.1), (3, 34.5)])

        # Row misalignment must fail closed.
        (export_dir / "D3DPERF_EVENTS.xls").write_text(
            "event_text\ttime_ms\ttime_ms\nFrame\t4.10\t4.05\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "row alignment mismatch"):
            baseline.parse_nsight_gputrace_export(export_dir)

    def test_run_nsight_trace_wires_staging_and_validates_sdk_receipt(self):
        build_dir = self.root / "build-ci"
        exe = build_dir / "tests/MetallicRHITestsMaterial.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"fake-exe")
        (build_dir / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=RelWithDebInfo\n", encoding="utf-8")

        cfg_dir = self.root / "cases"
        cfg_dir.mkdir()
        baseline.save(cfg_dir / "Deferred.json", {"name": "Deferred"})
        baseline.save(cfg_dir / "Cases.json", {
            "version": 2, "frames": 97, "warmupFrames": 32, "timingFrames": 64,
            "cases": [{
                "id": "M04_BrushedMetal-uniform-Deferred", "graph": "Deferred.json",
                "scene": "dummy.gltf", "output": "Deferred.color", "width": 512, "height": 512,
                "requiredTiming": ["Deferred", None], "group": "Surface", "backend": "Deferred",
            }],
        })

        captured_kwargs = {}

        def fake_execute_capture(**kwargs):
            captured_kwargs.update(kwargs)
            out_ns = Path(kwargs["output_dir"])
            exp_dir = out_ns / "capture/export-0"
            exp_dir.mkdir(parents=True, exist_ok=True)
            (exp_dir / "REPRO_INFO.xls").write_text("GPU\tRTX 5060\nGPU Clocks\tUnaltered\n", encoding="utf-8")
            (exp_dir / "D3DPERF_EVENTS.xls").write_text(
                "event_text\ttime_ms\ttime_ms\nRenderGraphPass: Deferred\t1.50\t1.50\n", encoding="utf-8"
            )
            (exp_dir / "GPUTRACE_REGIMES.xls").write_text(
                "flattened_event_name\tsm__warps_active.avg.pct_of_peak_sustained_active\tsmsp__warp_issue_stalled_long_scoreboard.pct\n"
                "RenderGraphPass: Deferred\t39.0\t48.5\n", encoding="utf-8"
            )
            app_dir = out_ns.parent / "app"
            baseline.save(app_dir / "MaterialBaseline.json", {
                "status": "passed", "validation": False, "diagnostic": True, "performanceEligible": False,
                "shaderDebugMode": "capture", "shaderOptimization": "O1",
                "cases": [{"id": "M04_BrushedMetal-uniform-Deferred",
                           "sdkTrace": {"frame": 16, "frames": 1, "complete": True, "artifactVerified": False}}],
            })
            return {
                "manifestPath": str(out_ns / "CaptureManifest.json"),
                "manifest": {"artifacts": {"tracePath": str(out_ns / "capture/a.ngfx-gputrace"), "traceSha256": "a" * 64}},
            }

        import types
        fake_staging = types.SimpleNamespace(execute_capture=fake_execute_capture)
        ns_out = self.root / "nsight-out"
        args = baseline.argparse.Namespace(
            exe=exe, output=ns_out, case_id="M04_BrushedMetal-uniform-Deferred",
            cases=cfg_dir / "Cases.json", trace_frame=16, architecture="Blackwell GB20x",
            metric_set_name="Top-Level Triage", clocks="unaltered", shader_profiler=True,
            max_duration_ms=5000, trace_timeout=180, timeout=360, ngfx=None, nsight_root=None,
            no_stage=False, ngfx_arg=[],
        )
        with patch.object(baseline.importlib.util, "module_from_spec", return_value=fake_staging), \
                patch.object(baseline.importlib.util, "spec_from_file_location",
                             return_value=types.SimpleNamespace(loader=types.SimpleNamespace(exec_module=lambda _m: None))):
            with contextlib.redirect_stdout(io.StringIO()):
                result = baseline.run_nsight_trace(args)
        self.assertEqual(captured_kwargs["activity"], "GPU Trace Profiler")
        self.assertTrue(captured_kwargs["start_with_ngfx_sdk"])
        self.assertTrue(captured_kwargs["stop_with_ngfx_sdk"])
        self.assertTrue(captured_kwargs["auto_export"])
        self.assertIn("--real-time-shader-profiler", captured_kwargs["extra_ngfx_args"])
        self.assertTrue((ns_out / "NsightHardwareCounters.json").is_file())
        self.assertEqual(result["counters"]["passBreakdown"][0]["stallMetrics"][0]["value"], 48.5)


if __name__ == "__main__":
    unittest.main()
