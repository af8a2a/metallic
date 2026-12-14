"""Offline unit tests for Tools/Perf/MaterialSchedulingObservation.py (CI-safe, no GPU required)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Tools/Perf"))

import MaterialSchedulingObservation as obs


def write_fake_gtest_xml(path: Path, test_name: str = "material_phase0_baseline") -> None:
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites tests="1" failures="0" disabled="0" errors="0">\n'
        '  <testsuite name="RHIRendering" tests="1" failures="0" disabled="0" errors="0">\n'
        f'    <testcase name="{test_name}" status="run" result="completed" time="0.5" classname="RHIRendering" />\n'
        "  </testsuite>\n"
        "</testsuites>\n",
        encoding="utf-8",
    )


def write_fake_recipe(directory: Path, name: str, module: str, entry: str, spirv_bytes: bytes, pso_hash_hex: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    spv_name = f"{name}.spv"
    (directory / spv_name).write_bytes(spirv_bytes)
    recipe = {
        "schema_version": 2,
        "pipeline_type": "compute",
        "expected_pso_hash": pso_hash_hex,
        "shaders": {
            "compute": {
                "module_name": module,
                "source_entry_point": entry,
                "spirv_file": spv_name,
                "spirv_bytes": len(spirv_bytes),
                "input_spirv_hash": obs.fnv1a64(spirv_bytes),
            }
        },
    }
    recipe_path = directory / f"{name}.recipe.json"
    obs.save_json(recipe_path, recipe)
    return recipe_path


def write_hdr_raw(path: Path, width: int, height: int, fill: tuple[float, float, float, float]) -> None:
    arr = np.tile(np.array(fill, dtype="<f4"), (height, width, 1))
    path.write_bytes(arr.tobytes())


class MaterialSchedulingObservationTests(unittest.TestCase):
    def test_prepare_and_verify_real_production_scenes_and_wavefront_graphs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mat-sched-prep-") as tmp:
            out = Path(tmp) / "prepared"
            meta = obs.prepare(out, width=256, height=256, warmup_frames=8, timing_frames=16)
            self.assertEqual(meta["protocol"], obs.PROTOCOL)
            self.assertGreaterEqual(len(meta["observationScenes"]), 3)
            self.assertEqual(
                [s["id"] for s in meta["observationScenes"]],
                ["OpenPBRDefault", "ClothShowcase", "ClearcoatShowcase", "SubstanceShowcase"],
            )
            self.assertEqual(
                meta["wavefrontCases"],
                ["Opaque1", "Mixed1", "ABeautifulGame", "SubstanceShowcasePT"],
            )
            verified = obs.verify(out)
            self.assertEqual(verified["observationScenes"], meta["observationScenes"])

            # Tampering with a sealed prepared file must fail verification.
            tampered = out / "observation/OpenPBRDefault/OpenPBRDefault.json"
            tampered.write_text(tampered.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(ValueError):
                obs.verify(out)

    def test_classification_log_parser(self) -> None:
        sample_log = (
            "[2026-12-14 19:00:00] [info] loading scene\n"
            "[2026-12-14 19:00:01] [info] [MaterialClosureClassification] generation=3 programs=13 families=3 backgroundPrograms=1 mode=fused\n"
            "[2026-12-14 19:00:02] [info] [MaterialClosureClassification] generation=4 programs=1 families=1 backgroundPrograms=1 mode=fused\n"
        )
        parsed = obs.parse_classification_logs(sample_log)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["generation"], 3)
        self.assertEqual(parsed[0]["programs"], 13)
        self.assertEqual(parsed[0]["families"], 3)
        self.assertAlmostEqual(parsed[0]["programToFamilyRatio"], 13.0 / 3.0)
        self.assertEqual(parsed[0]["mode"], "fused")
        self.assertEqual(parsed[1]["programs"], 1)
        # PipelineRecipe emits input_spirv_hash as a 16-char lowercase hex string.
        h = obs.fnv1a64(b"metallic")
        self.assertIsInstance(h, str)
        self.assertEqual(len(h), 16)
        self.assertEqual(h, h.lower())
        int(h, 16)

    def test_observe_two_consecutive_processes_and_drift_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mat-sched-obs-") as tmp:
            tmp_path = Path(tmp)
            prepared_dir = tmp_path / "prepared"
            obs.prepare(prepared_dir, width=64, height=64, warmup_frames=4, timing_frames=8)

            fake_rhi = tmp_path / "MetallicRHITestsMaterial.exe"
            fake_bench = tmp_path / "MetallicShaderPipelineBench.exe"
            fake_rhi.write_bytes(b"fake-rhi")
            fake_bench.write_bytes(b"fake-bench")

            scene_programs = {
                "OpenPBRDefault": (1, 1, 2, 1.10, 0.08),
                "ClothShowcase": (9, 2, 10, 1.45, 0.14),
                "ClearcoatShowcase": (9, 2, 10, 1.50, 0.15),
                "SubstanceShowcase": (13, 3, 14, 1.80, 0.19),
            }
            clock = [1000.0]

            def fake_run(cmd: list[str], env: dict[str, str], destination: Path, timeout: float) -> dict:
                destination.mkdir(parents=True, exist_ok=False)
                start = clock[0]
                clock[0] += 1.0
                end = clock[0]
                clock[0] += 0.1
                proc = {"command": cmd, "startedUnix": start, "endedUnix": end, "exitCode": 0, "timedOut": False, "pid": 4242}
                obs.save_json(destination / "Process.json", proc)
                if Path(cmd[0]).name == fake_rhi.name:
                    cases_cfg = obs.read_json(Path(env["METALLIC_MATERIAL_BASELINE_CASES"]))
                    case_id = cases_cfg["cases"][0]["id"]
                    progs, fams, pso_cnt, gpu_ms, cpu_ms = scene_programs[case_id]
                    (destination / "stdout.log").write_text(
                        f"[info] [MaterialClosureClassification] generation=1 programs={progs} families={fams} backgroundPrograms=1 mode=fused\n",
                        encoding="utf-8",
                    )
                    (destination / "stderr.log").write_text("", encoding="utf-8")
                    write_fake_gtest_xml(destination / "Tests.xml")
                    write_hdr_raw(destination / f"{case_id}.rgba32f", 64, 64, (0.25, 0.5, 0.75, 1.0))
                    frames = [
                        {
                            "frame": 4 + i,
                            "executionId": 4 + i,
                            "graphMs": gpu_ms + 0.4,
                            "warmup": False,
                            "nodes": [
                                {
                                    "name": "Deferred",
                                    "gpuMs": gpu_ms,
                                    "sections": [
                                        {"name": "Material classification", "gpuMs": 0.15, "cpuMs": cpu_ms * 0.3},
                                        {"name": "Deferred shading", "gpuMs": gpu_ms - 0.15, "cpuMs": cpu_ms * 0.7},
                                    ],
                                }
                            ],
                        }
                        for i in range(8)
                    ]
                    obs.save_json(
                        destination / "MaterialBaseline.json",
                        {
                            "validation": False,
                            "cases": [
                                {
                                    "id": case_id,
                                    "width": 64,
                                    "height": 64,
                                    "format": "RGBA32F",
                                    "image": f"{case_id}.rgba32f",
                                    "validHDR": True,
                                    "nonfiniteComponents": 0,
                                    "frames": frames,
                                }
                            ],
                        },
                    )
                    recipe_dir = Path(env["METALLIC_PIPELINE_RECIPE_DIRECTORY"]) / case_id
                    for idx in range(pso_cnt):
                        payload = struct.pack("<I", 0x07230203) + bytes([idx % 251]) * (1024 + idx * 64)
                        write_fake_recipe(
                            recipe_dir,
                            f"def-{idx:02d}",
                            "Features/VisibilityBuffer/VisibilityBufferDeferred",
                            "visibilityBufferDeferredBinnedMain",
                            payload,
                            f"{idx + 1:016x}",
                        )
                    # Add a non-material recipe to verify filtering excludes unrelated passes.
                    write_fake_recipe(
                        recipe_dir,
                        "vbuf-cull",
                        "Features/VisibilityBuffer/VisibilityBuffer",
                        "cullMeshletsMain",
                        struct.pack("<I", 0x07230203) + b"\x00" * 512,
                        f"{999:016x}",
                    )
                else:
                    # Fake MetallicShaderPipelineBench replay matching real report.json schema.
                    recipe_path = Path(cmd[cmd.index("--recipe-file") + 1])
                    recipe = obs.read_json(recipe_path)
                    expected_hash = int(recipe["expected_pso_hash"], 16)
                    (destination / "stdout.log").write_text("", encoding="utf-8")
                    (destination / "stderr.log").write_text("", encoding="utf-8")
                    obs.save_json(
                        destination / "report.json",
                        {
                            "status": "passed",
                            "validation_errors": 0,
                            "samples": [
                                {
                                    "status": "passed",
                                    "pipeline_status": "created",
                                    "pipeline": {
                                        "native_create_ms": 42.5,
                                        "pso_hash": expected_hash,
                                        "native_cache_hit": False,
                                        "metadata_hit": False,
                                        "native_object_reused": False,
                                        "native_binary_cache_hit": False,
                                    },
                                }
                            ],
                        },
                    )
                return proc

            obs_out = tmp_path / "obs-out"
            args = mock.MagicMock(
                prepared=prepared_dir,
                rhi_exe=fake_rhi,
                bench_exe=fake_bench,
                output=obs_out,
                runs=2,
                descriptor_mode="mapped",
                driver_cache="disabled",
                timeout=60.0,
            )
            with mock.patch.object(obs, "run_subprocess", side_effect=fake_run):
                verified = obs.observe(args)

            self.assertTrue(verified["verified"])
            self.assertEqual(verified["kind"], "observation")
            self.assertEqual(verified["runCount"], 2)
            self.assertEqual(len(verified["scenes"]), 4)
            self.assertEqual(verified["repeatability"]["SubstanceShowcase"]["programs"], 13)
            self.assertEqual(verified["repeatability"]["SubstanceShowcase"]["families"], 3)
            self.assertAlmostEqual(verified["repeatability"]["SubstanceShowcase"]["psoCreateTotalMedianMs"], 14 * 42.5)
            self.assertTrue(verified["repeatability"]["SubstanceShowcase"]["exactMetadataAndHdrMatch"])

            with (obs_out / "MaterialSchedulingObservation.csv").open(encoding="utf-8") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 8)
            self.assertEqual(csv_rows[0]["mode"], "fused")

            # Drifting program count between consecutive processes must fail repeatability check.
            report = obs.read_json(obs_out / "MaterialSchedulingObservation.json")
            mutated_rows = [dict(r) for r in report["rows"]]
            mutated_rows[4]["programs"] = 99
            with self.assertRaises(ValueError):
                obs.summarize_observation_runs(mutated_rows)

    def test_wavefront_ab_bit_exact_and_noise_verdicts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mat-sched-wf-") as tmp:
            tmp_path = Path(tmp)
            prepared_dir = tmp_path / "prepared"
            obs.prepare(prepared_dir, width=64, height=64, warmup_frames=4, timing_frames=8)
            fake_rhi = tmp_path / "MetallicRHITestsMaterial.exe"
            fake_rhi.write_bytes(b"fake-rhi")

            clock = [2000.0]

            def make_fake_wf_runner(inject_hdr_error: bool = False):
                def fake_run(cmd: list[str], env: dict[str, str], destination: Path, timeout: float) -> dict:
                    destination.mkdir(parents=True, exist_ok=False)
                    start = clock[0]
                    clock[0] += 1.0
                    end = clock[0]
                    clock[0] += 0.1
                    proc = {"command": cmd, "startedUnix": start, "endedUnix": end, "exitCode": 0, "timedOut": False, "pid": 5151}
                    obs.save_json(destination / "Process.json", proc)
                    (destination / "stdout.log").write_text("", encoding="utf-8")
                    (destination / "stderr.log").write_text("", encoding="utf-8")
                    write_fake_gtest_xml(destination / "Tests.xml")

                    cases_path = Path(env["METALLIC_MATERIAL_BASELINE_CASES"])
                    cfg = obs.read_json(cases_path)
                    is_validation = "--rhi-validation" in cmd
                    is_wf = "wavefront" in cases_path.parent.name
                    out_cases = []
                    for spec in cfg["cases"]:
                        cid = spec["id"]
                        w, h = spec["width"], spec["height"]
                        graph = obs.read_json(cases_path.parent / spec["graph"])
                        fill = (0.4, 0.3, 0.2, 1.0)
                        if inject_hdr_error and is_validation and is_wf and cid == "Mixed1":
                            fill = (0.45, 0.3, 0.2, 1.0)
                        img_name = f"{cid}.rgba32f"
                        write_hdr_raw(destination / img_name, w, h, fill)
                        captures = []
                        if is_validation:
                            # One temporal HDR capture (Format::RGBA32Sfloat = 42) + one depth guide (Format::R32Sfloat = 33).
                            t_file = f"{cid}-8-PathTrace.color.bin"
                            write_hdr_raw(destination / t_file, w, h, fill)
                            captures.append({"output": "PathTrace.color", "frame": 8, "file": t_file, "bytes": w * h * 16, "format": 42})
                            g_file = f"{cid}-16-PathTrace.depth.bin"
                            (destination / g_file).write_bytes(np.full((h, w), 0.5, dtype="<f4").tobytes())
                            captures.append({"output": "PathTrace.depth", "frame": 16, "file": g_file, "bytes": w * h * 4, "format": 33})

                        # Opaque1: clear speedup (-15% GPU, +25% CPU); Mixed1: clear regression (+18% GPU);
                        # ABeautifulGame: within noise; SubstanceShowcasePT: clear speedup (-12% GPU).
                        base_gpu = {"Opaque1": 10.0, "Mixed1": 20.0, "ABeautifulGame": 5.0, "SubstanceShowcasePT": 12.0}[cid]
                        if is_wf:
                            scale = {"Opaque1": 0.85, "Mixed1": 1.18, "ABeautifulGame": 1.005, "SubstanceShowcasePT": 0.88}[cid]
                        else:
                            scale = 1.0
                        gpu_ms = base_gpu * scale
                        if is_wf:
                            sections = [
                                {"name": "Wavefront reset init", "gpuMs": 0.02, "cpuMs": 0.03},
                                {"name": "Wavefront primary guides", "gpuMs": gpu_ms * 0.25, "cpuMs": 0.05},
                                {"name": "Wavefront intersect", "gpuMs": gpu_ms * 0.25, "cpuMs": 0.04},
                                {"name": "Wavefront shade", "gpuMs": gpu_ms * 0.50 - 0.02, "cpuMs": 0.08},
                            ]
                        else:
                            sections = [{"name": "Path trace shading", "gpuMs": gpu_ms, "cpuMs": 0.09}]
                        frames = [
                            {
                                "frame": cfg["warmupFrames"] + i,
                                "executionId": cfg["warmupFrames"] + i,
                                "graphMs": gpu_ms + 0.1,
                                "warmup": False,
                                "nodes": [{"name": "PathTrace", "gpuMs": gpu_ms, "sections": sections}],
                            }
                            for i in range(cfg["timingFrames"])
                        ]
                        out_cases.append({
                            "id": cid,
                            "width": w,
                            "height": h,
                            "format": "RGBA32F",
                            "image": img_name,
                            "validHDR": True,
                            "nonfiniteComponents": 0,
                            "resolvedGraph": graph,
                            "captures": captures,
                            "frames": frames,
                        })
                    obs.save_json(destination / "MaterialBaseline.json", {"validation": is_validation, "cases": out_cases})
                    return proc

                return fake_run

            wf_out = tmp_path / "wf-pass"
            args = mock.MagicMock(
                prepared=prepared_dir,
                rhi_exe=fake_rhi,
                output=wf_out,
                blocks=3,
                descriptor_mode="mapped",
                timeout=60.0,
            )
            with mock.patch.object(obs, "run_subprocess", side_effect=make_fake_wf_runner(inject_hdr_error=False)):
                res = obs.wavefront_ab(args)

            self.assertTrue(res["verified"])
            self.assertEqual(res["status"], "passed")
            self.assertTrue(res["allCasesBitExact"])
            verdicts = {r["case"]: r["verdict"] for r in res["summaryRows"]}
            self.assertEqual(verdicts["Opaque1"], "adopt_candidate")
            self.assertEqual(verdicts["Mixed1"], "regression_exceeds_noise")
            self.assertEqual(verdicts["SubstanceShowcasePT"], "adopt_candidate")
            self.assertTrue((wf_out / "WavefrontAB.csv").is_file())

            # Injecting a numeric HDR mismatch must fail closed with numeric_failure & unqualified verdict.
            wf_fail = tmp_path / "wf-fail"
            args_fail = mock.MagicMock(
                prepared=prepared_dir,
                rhi_exe=fake_rhi,
                output=wf_fail,
                blocks=3,
                descriptor_mode="mapped",
                timeout=60.0,
            )
            with mock.patch.object(obs, "run_subprocess", side_effect=make_fake_wf_runner(inject_hdr_error=True)):
                res_fail = obs.wavefront_ab(args_fail)
            self.assertEqual(res_fail["status"], "numeric_failure")
            self.assertFalse(res_fail["allCasesStrictCorrectnessQualified"])
            fail_verdicts = {r["case"]: r["verdict"] for r in res_fail["summaryRows"]}
            self.assertEqual(fail_verdicts["Mixed1"], "unqualified_correctness_failure")
            with self.assertRaises(ValueError):
                obs.verify(wf_fail, allow_numeric_failure=False)


if __name__ == "__main__":
    unittest.main()
