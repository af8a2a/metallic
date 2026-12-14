"""Offline unit and real-Win32 staging tests for Tools/Perf/MeasureCLASShadowCounters.py.

Validates fixture preparation, Nsight GPU Trace TSV parsing (D3DPERF_EVENTS.xls,
GPUTRACE_REGIMES.xls, REPRO_INFO.xls), metric categorization, Medium-integrity staging,
cross-arm exact HDR/depth/shadow checks, sealed manifest verification, tamper detection,
and Markdown report generation without requiring Nsight Graphics hardware.

Run standalone: python -B -m unittest tests/perf/TestCLASShadowCounters.py -v
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/Perf"))
import MeasureCLASShadowCounters as runner
import NsightCaptureStaging as staging


def _fake_base_prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        "version": 2,
        "frames": args.warmup + args.frames + 1,
        "warmupFrames": args.warmup,
        "timingFrames": args.frames,
        "assetFiles": [],
        "cases": [
            {
                "id": "CLASTessellation",
                "graph": "Graph.json",
                "scene": None,
                "output": "Deferred.color",
                "width": args.width,
                "height": args.height,
                "requiredTiming": ["VBuffer", "Tessellation CLAS build"],
                "expectedAsyncComputeBranches": 0,
                "expectedNodeQueues": {"VBuffer": 0, "Shadows": 0, "Deferred": 0},
                "freezeResidencyFrame": args.warmup // 2,
                "freezeStreamingNode": "VBuffer",
                "captureOutputs": ["Shadows.shadow", "VBuffer.depth"],
                "tessellationReceipt": True,
            }
        ],
    }
    for mode in ("triangles", "templates"):
        arm_dir = args.output / mode
        arm_dir.mkdir()
        graph = {
            "view": {"renderResolution": {"width": args.width, "height": args.height, "adaptive": False}},
            "nodes": [
                {
                    "name": "VBuffer",
                    "properties": {
                        "rtTessellation": True,
                        "rtTessellationBuildMode": mode,
                        "rtTessellationMaxFactor": 8,
                        "rtTessellationMaxPatches": 16384,
                    },
                },
                {"name": "Shadows", "properties": {"sigmaDenoise": False, "diagnosticSampleFrame": 0}},
                {"name": "Deferred", "properties": {}},
            ],
        }
        runner.save(arm_dir / "Graph.json", graph)
        runner.save(arm_dir / "Cases.json", config)
    runner.save(args.output / "Fixture.json", {"protocol": runner.base.PROTOCOL, "scope": "synthetic-test"})


def _write_tsv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join("\t".join(row) for row in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def _write_synthetic_export(
    export_dir: Path,
    *,
    clocks_label: str = "Unaltered",
    shadow_ms: float = 0.080,
    rt_pipe_pct: float = 42.5,
    l2_hit_pct: float = 78.0,
    l1_sectors: float = 12000.0,
    stall_long_sb: float = 35.0,
    nested_shadow_trace: bool = True,
) -> None:
    shadow_prefix = runner.SHADOWS_PASS_PREFIX
    vbuf_prefix = runner.VBUFFER_PASS_PREFIX
    if nested_shadow_trace:
        event_rows = [
            ["event_text", "time_ms", "time_ms"],
            ["Frame 24", "5.300", "5.300"],
            ["        " + vbuf_prefix, "3.800", "3.800"],
            ["                CLAS tessellation", "1.100", "1.100"],
            ["                        Tessellation CLAS build", "0.170", "0.170"],
            ["        " + shadow_prefix, f"{shadow_ms + 0.015:.6f}", f"{shadow_ms + 0.015:.6f}"],
            ["                Shadow trace", f"{shadow_ms + 0.002:.6f}", f"{shadow_ms + 0.002:.6f}"],
            ["                        Ray-traced shadows", f"{shadow_ms:.6f}", f"{shadow_ms:.6f}"],
            ["                Publish shadow", "0.011000", "0.011000"],
        ]
        flattened = [
            "Frame 24",
            f"Frame 24/{vbuf_prefix}",
            f"Frame 24/{vbuf_prefix}/CLAS tessellation",
            f"Frame 24/{vbuf_prefix}/CLAS tessellation/Tessellation CLAS build",
            f"Frame 24/{shadow_prefix}",
            f"Frame 24/{shadow_prefix}/Shadow trace",
            f"Frame 24/{shadow_prefix}/Shadow trace/Ray-traced shadows",
            f"Frame 24/{shadow_prefix}/Publish shadow",
        ]
    else:
        event_rows = [
            ["event_text", "time_ms", "time_ms"],
            [vbuf_prefix, "3.800", "3.800"],
            [shadow_prefix, f"{shadow_ms + 0.015:.6f}", f"{shadow_ms + 0.015:.6f}"],
            ["        Ray-traced shadows", f"{shadow_ms:.6f}", f"{shadow_ms:.6f}"],
        ]
        flattened = [
            vbuf_prefix,
            shadow_prefix,
            f"{shadow_prefix}/Ray-traced shadows",
        ]

    _write_tsv(export_dir / "D3DPERF_EVENTS.xls", event_rows)

    headers = [
        "flattened_event_name",
        "GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "sm__pipe_rtcore_cycles_active.avg.pct_of_peak_sustained_elapsed",
        "rtcore__bvh_box_test_ops.sum",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
        "lts__t_sector_hit_rate.pct",
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "gpu__time_duration.sum",
        "rop__zero_metric.sum",
        "crop__not_applicable.pct",
    ]
    regime_rows = [headers]
    for name in flattened:
        is_shadow = name.endswith("Ray-traced shadows")
        regime_rows.append([
            name,
            f"{61.0 if is_shadow else 50.0:.3f}",
            f"{61.5 if is_shadow else 50.5:.3f}",
            f"{rt_pipe_pct if is_shadow else 0.0:.3f}",
            f"{rt_pipe_pct * 1000.0 if is_shadow else 0.0:.1f}",
            f"{l1_sectors if is_shadow else 4000.0:.1f}",
            f"{l2_hit_pct if is_shadow else 85.0:.3f}",
            f"{stall_long_sb if is_shadow else 20.0:.3f}",
            f"{shadow_ms * 1e6 if is_shadow else 500000.0:.1f}",
            "0.0",
            "N/A" if is_shadow else "12.5",
        ])
    _write_tsv(export_dir / "GPUTRACE_REGIMES.xls", regime_rows)

    _write_tsv(export_dir / "REPRO_INFO.xls", [
        ["Property", "Value"],
        ["GPU", "NVIDIA GeForce RTX 5060"],
        ["Driver Version", "621.01"],
        ["GPU Clocks", clocks_label],
    ])
    (export_dir / "GPUTRACE_FRAME.xls").write_text("metric\tvalue\nframe_ms\t5.3\n", encoding="utf-8")


def _write_synthetic_material_baseline(
    app_dir: Path,
    arm: str,
    config: dict,
    graph: dict,
    *,
    width: int = 4,
    height: int = 4,
    hdr_fill: float = 0.5,
    shadow_byte: int = 255,
    sdk_complete: bool = True,
    counts: list[int] | None = None,
    fallback_observed: bool = False,
) -> None:
    app_dir.mkdir(parents=True, exist_ok=True)
    spec = runner.ARM_CATALOG[arm]
    (app_dir / "Tests.xml").write_text(
        '<testsuites tests="1" failures="0"><testsuite name="RHIRendering">'
        '<testcase name="material_phase0_baseline" status="run"/></testsuite></testsuites>\n',
        encoding="utf-8",
    )

    hdr_path = app_dir / "CLASTessellation.rgba32f"
    hdr_path.write_bytes(struct.pack("<f", hdr_fill) * (width * height * 4))
    shadow_path = app_dir / "CLASTessellation-31-Shadows.shadow.bin"
    shadow_path.write_bytes(bytes([shadow_byte]) * (width * height))
    depth_path = app_dir / "CLASTessellation-32-VBuffer.depth.bin"
    depth_path.write_bytes(struct.pack("<f", 0.25) * (width * height))

    identity = {
        "mode": spec["expectedMode"],
        "templateShape": spec["expectedTemplateShape"],
        "instantiationFlags": spec["expectedInstantiationFlags"],
        "templateBoundsMode": spec["expectedTemplateBounds"],
        "templateBounds": [-1.0, -1.0, -0.2, 1.0, 1.0, 0.2] if spec["expectedTemplateBounds"] == "geometry" else None,
        "boundedTemplatesReady": spec["expectedTemplateBounds"] == "geometry",
        "nativeTemplateCount": spec["expectedNativeTemplateCount"],
        "templateVariantCount": spec["expectedVariantCount"],
        "templatePoolGeneration": 0 if arm == "triangles" else 1,
        "enabled": True,
        "diagnosticBuildSizes": False,
        "module": "Features/GPUDriven/StreamCLASTessellation",
        "entry": "tessellationMain",
        "spirvSha256": "a" * 64,
        "maxPatches": 16384,
        "patternCount": spec["expectedPatternCount"],
        "templatesReady": spec["expectedMode"] == "templates",
        "templateBytes": 0 if arm == "triangles" else 917535,
        "templateAuxiliaryBytes": 0 if arm == "triangles" else 1077696,
        "clasBytes": 71303168,
        "scratchBytes": 1704704 if arm == "triangles" else 384,
        "buildInfoStride": 64 if arm == "triangles" else 48,
    }

    def make_frame(frame_idx: int, is_warmup: bool) -> dict:
        return {
            "frame": frame_idx,
            "executionId": frame_idx,
            "graphMs": 5.30 if arm == "triangles" else 5.15,
            "warmup": is_warmup,
            "asyncComputeBranches": 0,
            "nodes": [
                {
                    "name": "VBuffer",
                    "gpuMs": 3.80,
                    "queue": 0,
                    "sections": [
                        {"name": "CLAS tessellation", "parent": 0xFFFFFFFF, "gpuMs": 1.10},
                        {"name": "Tessellation CLAS build", "parent": 0, "gpuMs": 0.17 if arm == "triangles" else 0.032},
                        {"name": "Tessellation publish", "parent": 0xFFFFFFFF, "gpuMs": 0.05},
                    ],
                },
                {
                    "name": "Shadows",
                    "gpuMs": 0.080 if arm == "triangles" else 0.086,
                    "queue": 0,
                    "sections": [
                        {"name": "Shadow trace", "parent": 0xFFFFFFFF, "gpuMs": 0.068 if arm == "triangles" else 0.073},
                        {"name": "Publish shadow", "parent": 0xFFFFFFFF, "gpuMs": 0.011},
                    ],
                },
                {"name": "Deferred", "gpuMs": 1.20, "queue": 0, "sections": []},
            ],
            "streaming": [
                {
                    "passName": "VBuffer",
                    "assetPath": "Asset/MeshletCache/Tessellation/DisplacedPlane.meshstream.bin",
                    "diagnosticSourceIdentity": "source-id-v9",
                    "tessellationIdentity": json.dumps(identity),
                    "originalTopologyHash": "topo-hash-1",
                    "primitiveMetadataHash": "prim-hash-1",
                    "residentPages": 1,
                    "textureResidentBytes": 1024,
                }
            ],
        }

    warmup = config["warmupFrames"]
    timing = config["timingFrames"]
    case_out = copy.deepcopy(config["cases"][0])
    case_out.update({
        "resolvedGraph": graph,
        "streamingFreeze": {
            "node": "VBuffer",
            "appliedFrame": config["cases"][0]["freezeResidencyFrame"],
            "property": "benchmarkFreezeResidency",
        },
        "sdkTrace": {
            "frame": config["nsightTraceFrame"],
            "frames": 1,
            "complete": sdk_complete,
            "artifactVerified": False,
        },
        "warmup": [make_frame(i, True) for i in range(warmup)],
        "frames": [make_frame(i, False) for i in range(warmup, warmup + timing)],
        "tessellationCounts": counts if counts is not None else [2048, 1, 0, 0],
        "templateBoundFallbacks": 0,
        "templateBoundFallbackObserved": fallback_observed,
        "templatePoolGeneration": identity["templatePoolGeneration"],
        "image": hdr_path.name,
        "format": "RGBA32F",
        "nonfiniteComponents": 0,
        "validHDR": True,
        "captures": [
            {"output": "Shadows.shadow", "frame": warmup + timing + 1, "file": shadow_path.name,
             "bytes": shadow_path.stat().st_size, "format": 1},
            {"output": "VBuffer.depth", "frame": warmup + timing + 2, "file": depth_path.name,
             "bytes": depth_path.stat().st_size, "format": 2},
        ],
    })

    report = {
        "status": "passed",
        "validation": False,
        "synchronizationValidation": False,
        "diagnostic": True,
        "performanceEligible": False,
        "shaderDebugMode": "capture",
        "shaderOptimization": "O1",
        "cases": [case_out],
    }
    runner.save(app_dir / "MaterialBaseline.json", report)


def _write_synthetic_capture_manifest(
    nsight_dir: Path,
    staged_exe: Path,
    *,
    host_rid: int = staging.SECURITY_MANDATORY_MEDIUM_RID,
    target_rid: int = staging.SECURITY_MANDATORY_MEDIUM_RID,
    export_log_text: str = "Succeeded to export data: capture/export\n",
) -> Path:
    nsight_dir.mkdir(parents=True, exist_ok=True)
    capture_dir = nsight_dir / "capture"
    capture_dir.mkdir(parents=True, exist_ok=True)
    trace_file = capture_dir / "trace_001.ngfx-gputrace"
    trace_file.write_bytes(b"NGFX-GPUTRACE-SYNTHETIC-PAYLOAD")
    stdout_log = nsight_dir / "stdout.log"
    stderr_log = nsight_dir / "stderr.log"
    stdout_log.write_text(export_log_text, encoding="utf-8")
    stderr_log.write_text("", encoding="utf-8")

    exe_sha = staging.sha256_file(staged_exe)
    exe_size = staged_exe.stat().st_size
    file_entry = {
        "path": str(staged_exe),
        "sizeBytes": exe_size,
        "sha256": exe_sha,
        "fileIntegrityLabel": {"explicit": False, "belowMedium": False, "effectiveRid": 8192},
    }
    manifest = {
        "protocol": staging.PROTOCOL,
        "status": "passed",
        "timestampUtc": "2026-12-14T12:00:00Z",
        "host": {"pid": os.getpid(), "imagePath": sys.executable, "tokenIntegrity": staging.make_integrity_record(host_rid)},
        "targetProcesses": [
            {"pid": 4242, "imagePath": str(staged_exe), "tokenIntegrity": staging.make_integrity_record(target_rid)}
        ],
        "sourceRuntime": {"directory": str(staged_exe.parent), "executable": str(staged_exe), "files": {staged_exe.name: file_entry}},
        "stagedRuntime": {"directory": str(staged_exe.parent), "executable": str(staged_exe), "files": {staged_exe.name: file_entry}},
        "nsight": {"ngfxVersion": "2026.4.0.0", "activity": "GPU Trace Profiler"},
        "gpu": {"driverVersion": "621.01", "name": "NVIDIA GeForce RTX 5060"},
        "workload": {"exitCode": 0, "nonUiOnlyVerified": True},
        "artifacts": {
            "tracePath": str(trace_file),
            "traceSha256": staging.sha256_file(trace_file),
            "traceSizeBytes": trace_file.stat().st_size,
            "stdoutLog": str(stdout_log),
            "stderrLog": str(stderr_log),
        },
    }
    manifest_path = nsight_dir / "CaptureManifest.json"
    staging.save_json(manifest_path, manifest)
    return manifest_path


class CLASShadowCountersTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="metallic-clas-counters-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()

    def _prepare_fixture(self, arms: str = "triangles,templates,c4_rightDyadic,c5_rightCorner", width: int = 4, height: int = 4) -> Path:
        fixture_dir = self.root / "fixtures"
        args = SimpleNamespace(
            sample=ROOT / "Pipelines/Samples/gpu_driven_tessellation.metallic_graph.json",
            output=fixture_dir,
            arms=arms,
            width=width,
            height=height,
            freeze_frame=16,
            trace_frame=24,
            warmup=26,
            timing_frames=4,
        )
        with mock.patch.object(runner.base, "prepare", _fake_base_prepare):
            runner.prepare(args)
        return fixture_dir

    def test_prepare_creates_strictly_normalized_per_arm_fixtures(self) -> None:
        fixture_dir = self._prepare_fixture("triangles,templates,c4_rightDyadic,c5_rightCorner,c5_rightCorner_none")
        fixture, configs, graphs = runner.validate_fixtures(fixture_dir)
        self.assertEqual(fixture["protocol"], runner.PROTOCOL)
        self.assertEqual(fixture["nsightTraceFrame"], 24)
        self.assertEqual(fixture["freezeResidencyFrame"], 16)
        self.assertEqual(fixture["frames"], 31)
        self.assertEqual(len(graphs), 5)
        self.assertEqual(runner.vbuffer_properties(graphs["c5_rightCorner_none"])["rtTessellationTemplateShape"], "rightCorner")
        self.assertEqual(runner.vbuffer_properties(graphs["c5_rightCorner_none"])["rtTessellationInstantiationFlags"], "none")
        for arm in fixture["arms"]:
            self.assertFalse(runner.vbuffer_properties(graphs[arm])["benchmarkCLASBuildSizes"])
            self.assertEqual(configs[arm]["nsightTraceFrame"], 24)

        # Mutating an unrelated setting must fail validation.
        bad = copy.deepcopy(graphs["c5_rightCorner"])
        runner.vbuffer_properties(bad)["rtTessellationMaxFactor"] = 4
        runner.save(fixture_dir / "c5_rightCorner/Graph.json", bad)
        with self.assertRaisesRegex(ValueError, "differs beyond CLAS template strategy"):
            runner.validate_fixtures(fixture_dir)

    def test_prepare_rejects_invalid_arms_and_frame_schedules(self) -> None:
        with self.assertRaisesRegex(ValueError, "include 'triangles'"):
            runner.parse_arms_argument("templates,c5_rightCorner")
        with self.assertRaisesRegex(ValueError, "Unknown arm"):
            runner.parse_arms_argument("triangles,bogusArm")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            runner.parse_arms_argument("triangles,templates,templates")

        bad_args = SimpleNamespace(
            sample=ROOT / "Pipelines/Samples/gpu_driven_tessellation.metallic_graph.json",
            output=self.root / "bad-sched",
            arms="triangles,templates",
            width=4,
            height=4,
            freeze_frame=24,
            trace_frame=16,
            warmup=26,
            timing_frames=4,
        )
        with self.assertRaisesRegex(ValueError, "freeze_frame < trace_frame < warmup"):
            runner.prepare(bad_args)

    def test_parse_nsight_export_preserves_duplicates_na_and_categories(self) -> None:
        export_dir = self.root / "export-nested"
        _write_synthetic_export(export_dir, clocks_label="Unaltered", shadow_ms=0.082, rt_pipe_pct=48.0, nested_shadow_trace=True)
        parsed = runner.parse_nsight_export_dir(export_dir, expected_clocks="unaltered")
        shadow = parsed["selections"]["shadowDispatch"]
        self.assertIsNotNone(shadow)
        self.assertEqual(shadow["marker"], f"Frame 24/{runner.SHADOWS_PASS_PREFIX}/Shadow trace/Ray-traced shadows")
        self.assertEqual(shadow["durationMsColumns"], [0.082, 0.082])

        by_key = {m["key"]: m for m in shadow["metrics"]}
        # Duplicate SM throughput columns must remain separate.
        self.assertIn("GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed#1", by_key)
        self.assertIn("GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed#2", by_key)
        self.assertAlmostEqual(by_key["GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed#1"]["value"], 61.0)
        self.assertAlmostEqual(by_key["GPUTrace.sm__throughput.avg.pct_of_peak_sustained_elapsed#2"]["value"], 61.5)
        # N/A cell must remain None, never silently zero.
        self.assertIsNone(by_key["crop__not_applicable.pct"]["value"])
        self.assertEqual(by_key["crop__not_applicable.pct"]["rawValue"], "N/A")
        # Categories.
        self.assertEqual(by_key["sm__pipe_rtcore_cycles_active.avg.pct_of_peak_sustained_elapsed"]["category"], "rt_core")
        self.assertEqual(by_key["rtcore__bvh_box_test_ops.sum"]["category"], "rt_core")
        self.assertEqual(by_key["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]["category"], "l1tex_cache")
        self.assertEqual(by_key["lts__t_sector_hit_rate.pct"]["category"], "l2_dram_memory")
        self.assertEqual(by_key["smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"]["category"], "sm_warps_stalls")
        self.assertEqual(by_key["gpu__time_duration.sum"]["category"], "gpu_timing")
        self.assertEqual(by_key["rop__zero_metric.sum"]["category"], "other")

        # Direct (non-nested Shadow trace) marker path also resolves cleanly.
        direct_dir = self.root / "export-direct"
        _write_synthetic_export(direct_dir, clocks_label="Locked to Base", nested_shadow_trace=False)
        parsed_direct = runner.parse_nsight_export_dir(direct_dir, expected_clocks="base")
        self.assertEqual(parsed_direct["selections"]["shadowDispatch"]["marker"], f"{runner.SHADOWS_PASS_PREFIX}/Ray-traced shadows")
        self.assertIsNone(parsed_direct["selections"]["clasBuild"])

        # Clock policy mismatch must fail explicitly.
        with self.assertRaisesRegex(ValueError, "GPU Clocks"):
            runner.parse_nsight_export_dir(direct_dir, expected_clocks="unaltered")

    def test_parse_nsight_export_rejects_misaligned_missing_or_negative_tables(self) -> None:
        bad_dir = self.root / "export-bad"
        _write_synthetic_export(bad_dir)
        # Corrupt event name alignment.
        text = (bad_dir / "GPUTRACE_REGIMES.xls").read_text(encoding="utf-8")
        (bad_dir / "GPUTRACE_REGIMES.xls").write_text(text.replace("Publish shadow", "Other marker"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "do not align"):
            runner.parse_nsight_export_dir(bad_dir, expected_clocks="unaltered")

        # Negative counter value must fail.
        neg_dir = self.root / "export-neg"
        _write_synthetic_export(neg_dir)
        reg = (neg_dir / "GPUTRACE_REGIMES.xls").read_text(encoding="utf-8").replace("42.500", "-1.000")
        (neg_dir / "GPUTRACE_REGIMES.xls").write_text(reg, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Nonfinite or negative"):
            runner.parse_nsight_export_dir(neg_dir, expected_clocks="unaltered")

        # Missing required Ray-traced shadows event must fail.
        missing_dir = self.root / "export-missing"
        _write_synthetic_export(missing_dir, nested_shadow_trace=False)
        for fname in ("D3DPERF_EVENTS.xls", "GPUTRACE_REGIMES.xls"):
            lines = (missing_dir / fname).read_text(encoding="utf-8").splitlines()
            (missing_dir / fname).write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Required Nsight marker range 'shadowDispatch'"):
            runner.parse_nsight_export_dir(missing_dir, expected_clocks="unaltered")

    def test_end_to_end_run_verify_report_and_tamper_detection(self) -> None:
        fixture_dir = self._prepare_fixture("triangles,templates,c4_rightDyadic,c5_rightCorner", width=4, height=4)
        _, configs, graphs = runner.validate_fixtures(fixture_dir)

        build_dir = self.root / "build-ci"
        tests_dir = build_dir / "tests"
        tests_dir.mkdir(parents=True)
        (build_dir / "CMakeCache.txt").write_text(
            "CMAKE_BUILD_TYPE:STRING=RelWithDebInfo\nMETALLIC_HAS_NSIGHT_GRAPHICS_CAPTURE:INTERNAL=1\n",
            encoding="utf-8",
        )
        fake_exe = tests_dir / "MetallicRHITestsMaterial.exe"
        fake_exe.write_bytes(b"MZ-SYNTHETIC-RHI-EXE")
        (tests_dir / "Sibling.dll").write_bytes(b"MZ-SYNTHETIC-DLL")
        fake_ngfx = self.root / "ngfx.exe"
        fake_ngfx.write_bytes(b"NGFX")

        arm_profiles = {
            "triangles": dict(shadow_ms=0.078, rt_pipe_pct=38.0, l2_hit_pct=84.0, l1_sectors=10000.0, stall_long_sb=30.0),
            "templates": dict(shadow_ms=0.084, rt_pipe_pct=45.0, l2_hit_pct=76.0, l1_sectors=12500.0, stall_long_sb=38.0),
            "c4_rightDyadic": dict(shadow_ms=0.089, rt_pipe_pct=51.0, l2_hit_pct=72.0, l1_sectors=13800.0, stall_long_sb=43.0),
            "c5_rightCorner": dict(shadow_ms=0.079, rt_pipe_pct=39.5, l2_hit_pct=82.0, l1_sectors=10600.0, stall_long_sb=31.5),
        }

        def fake_execute_capture(**kwargs):
            nsight_dir = Path(kwargs["output_dir"])
            arm_dir = nsight_dir.parent
            arm = arm_dir.name.split("-", 1)[1]
            app_dir = arm_dir / "app"
            staged_exe = Path(kwargs["source_exe"])
            _write_synthetic_capture_manifest(nsight_dir, staged_exe)
            _write_synthetic_export(nsight_dir / "capture" / "export_0", **arm_profiles[arm])
            _write_synthetic_material_baseline(app_dir, arm, configs[arm], graphs[arm], width=4, height=4)
            return {"manifestPath": str(nsight_dir / "CaptureManifest.json")}

        out_dir = self.root / "evidence"
        report_dir = self.root / "report"
        run_args = SimpleNamespace(
            exe=fake_exe,
            fixtures=fixture_dir,
            output=out_dir,
            report_output=report_dir,
            ngfx=fake_ngfx,
            nsight_root=None,
            architecture="Blackwell GB20x",
            metric_set="Top-Level Triage",
            clocks="unaltered",
            repeats=1,
            max_duration_ms=1000,
            trace_timeout=180,
            timeout=300,
            extra_ngfx_arg=[],
            allow_counter_warnings=False,
            keep_staged_runtime=False,
        )

        # Keep lock file inside temp root so we never touch repo build/.
        with (
            mock.patch.object(runner, "ROOT", self.root),
            mock.patch.object(runner.staging, "discover_nsight_tools", return_value={"ngfx": fake_ngfx, "ngfxReplay": None}),
            mock.patch.object(runner.staging, "execute_capture", side_effect=fake_execute_capture),
            mock.patch.object(runner.staging, "query_git_commit", return_value="deadbeef"),
        ):
            verified = runner.run(run_args)

        self.assertTrue(verified["verified"])
        self.assertTrue(verified["exactOutputsMatch"])
        self.assertEqual(verified["totalProcesses"], 4)
        self.assertFalse((out_dir / "staged-runtime").exists(), "Staged copy should be cleaned after sealing")

        # Verify generated report contains RT core, L1, L2, SM stalls, and Top Movers.
        report_text = (report_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("RT Core / Ray Tracing & BVH Counters", report_text)
        self.assertIn("rtcore__bvh_box_test_ops.sum", report_text)
        self.assertIn("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", report_text)
        self.assertIn("lts__t_sector_hit_rate.pct", report_text)
        self.assertIn("Top 30 Movers", report_text)
        self.assertNotIn("rop__zero_metric.sum", report_text, "Identically-zero non-RT rows should be omitted from tables")
        # Full JSON must retain identically-zero and N/A rows.
        shadow_json = runner.read(report_dir / "ShadowDispatchCounters.json")
        self.assertIn("rop__zero_metric.sum", shadow_json["arms"]["triangles"]["metrics"])
        self.assertIn("crop__not_applicable.pct", shadow_json["arms"]["triangles"]["metrics"])

        # Standalone offline verify succeeds.
        self.assertTrue(runner.verify(out_dir)["verified"])

        # Tampering with raw counter export must be caught by verify.
        tsv_path = out_dir / "02-templates/nsight/capture/export_0/GPUTRACE_REGIMES.xls"
        tsv_path.write_text(tsv_path.read_text(encoding="utf-8").replace("45.000", "44.000"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "files or hashes changed"):
            runner.verify(out_dir)

    def test_inspect_and_summarize_reject_low_integrity_warnings_and_output_drift(self) -> None:
        fixture_dir = self._prepare_fixture("triangles,templates", width=4, height=4)
        _, configs, graphs = runner.validate_fixtures(fixture_dir)
        staged_exe = self.root / "App.exe"
        staged_exe.write_bytes(b"MZ-APP")

        # 1. Counter warning in log must fail by default.
        warn_dir = self.root / "warn-run"
        _write_synthetic_capture_manifest(
            warn_dir / "nsight",
            staged_exe,
            export_log_text="WARNING: Counter buffer overflow detected\nSucceeded to export data: capture/export\n",
        )
        _write_synthetic_export(warn_dir / "nsight/capture/export")
        _write_synthetic_material_baseline(warn_dir / "app", "triangles", configs["triangles"], graphs["triangles"])
        with self.assertRaisesRegex(ValueError, "counter collection warning"):
            runner.inspect_arm_run(warn_dir, "triangles", configs["triangles"], graphs["triangles"], expected_clocks="unaltered")
        # Allowed explicitly when fail_on_counter_warning=False, and preserved in record.
        allowed = runner.inspect_arm_run(
            warn_dir, "triangles", configs["triangles"], graphs["triangles"],
            expected_clocks="unaltered", fail_on_counter_warning=False,
        )
        self.assertEqual(len(allowed["counterWarnings"]), 1)

        # 2. Low-integrity target child in CaptureManifest.json must fail explicitly.
        low_dir = self.root / "low-run"
        _write_synthetic_capture_manifest(
            low_dir / "nsight", staged_exe, target_rid=staging.SECURITY_MANDATORY_LOW_RID
        )
        _write_synthetic_export(low_dir / "nsight/capture/export")
        _write_synthetic_material_baseline(low_dir / "app", "triangles", configs["triangles"], graphs["triangles"])
        with self.assertRaises(staging.LowIntegrityError):
            runner.inspect_arm_run(low_dir, "triangles", configs["triangles"], graphs["triangles"], expected_clocks="unaltered")

        # 3. Cross-arm shadow output mismatch must fail summarize_runs.
        run_a = self.root / "arm-a"
        run_b = self.root / "arm-b"
        _write_synthetic_capture_manifest(run_a / "nsight", staged_exe)
        _write_synthetic_export(run_a / "nsight/capture/export")
        _write_synthetic_material_baseline(run_a / "app", "triangles", configs["triangles"], graphs["triangles"], shadow_byte=255)

        _write_synthetic_capture_manifest(run_b / "nsight", staged_exe)
        _write_synthetic_export(run_b / "nsight/capture/export")
        _write_synthetic_material_baseline(run_b / "app", "templates", configs["templates"], graphs["templates"], shadow_byte=0)

        row_a = runner.inspect_arm_run(run_a, "triangles", configs["triangles"], graphs["triangles"], expected_clocks="unaltered")
        row_b = runner.inspect_arm_run(run_b, "templates", configs["templates"], graphs["templates"], expected_clocks="unaltered")
        with self.assertRaisesRegex(ValueError, "Exact HDR/depth/shadow output mismatch"):
            runner.summarize_runs([row_a, row_b], ["triangles", "templates"])

    def test_auto_export_parent_result_receipt_accepted_when_tests_xml_unflushed(self) -> None:
        fixture_dir = self._prepare_fixture("triangles,templates", width=4, height=4)
        _, configs, graphs = runner.validate_fixtures(fixture_dir)
        staged_exe = self.root / "App.exe"
        staged_exe.write_bytes(b"MZ-APP")

        run_dir = self.root / "auto-export-run"
        _write_synthetic_capture_manifest(run_dir / "nsight", staged_exe)
        _write_synthetic_export(run_dir / "nsight/capture/export")
        _write_synthetic_material_baseline(run_dir / "app", "triangles", configs["triangles"], graphs["triangles"])
        (run_dir / "app" / "Tests.xml").unlink()

        # Without either Tests.xml or parent-result.json, inspection must fail explicitly.
        with self.assertRaisesRegex(ValueError, "missing Tests.xml"):
            runner.inspect_arm_run(run_dir, "triangles", configs["triangles"], graphs["triangles"], expected_clocks="unaltered")

        parent_path = run_dir / "app" / "reports" / "20261214-230000" / "cases" / "0" / "parent-result.json"
        parent_path.parent.mkdir(parents=True, exist_ok=True)
        runner.save(
            parent_path,
            {
                "id": "RHIRendering.material_phase0_baseline",
                "status": "Pass",
                "executed": True,
                "failed": False,
                "skipped": False,
            },
        )
        row = runner.inspect_arm_run(run_dir, "triangles", configs["triangles"], graphs["triangles"], expected_clocks="unaltered")
        self.assertEqual(row["baseline"]["gtestReceiptSource"], "reports/20261214-230000/cases/0/parent-result.json")

        # Failed or skipped parent-result.json must still be rejected.
        for bad_patch in ({"status": "Fail"}, {"failed": True}, {"executed": False}, {"skipped": True}, {"id": "Other.test"}):
            bad_doc = {
                "id": "RHIRendering.material_phase0_baseline",
                "status": "Pass",
                "executed": True,
                "failed": False,
                "skipped": False,
                **bad_patch,
            }
            runner.save(parent_path, bad_doc)
            with self.subTest(bad_patch=bad_patch), self.assertRaisesRegex(ValueError, "parent-result.json"):
                runner.inspect_arm_run(run_dir, "triangles", configs["triangles"], graphs["triangles"], expected_clocks="unaltered")

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control staging test requires Windows")
    def test_real_win32_low_label_binary_is_staged_to_medium_without_inheriting_low(self) -> None:
        build_dir = self.root / "win32-low-build"
        build_dir.mkdir()
        src_exe = build_dir / "MetallicRHITestsMaterial.exe"
        src_dll = build_dir / "Runtime.dll"
        src_exe.write_bytes(b"MZ-WIN32-EXE-PAYLOAD")
        src_dll.write_bytes(b"MZ-WIN32-DLL-PAYLOAD")
        for binary in (src_exe, src_dll):
            completed = subprocess.run(
                ["icacls", str(binary), "/setintegritylevel", "Low"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

        staged = staging.stage_runtime(src_exe, self.root / "win32-staged-medium")
        self.assertTrue(staged["sourceRuntime"]["exeFileIntegrityLabel"]["belowMedium"])
        self.assertFalse(staged["stagedRuntime"]["exeFileIntegrityLabel"]["belowMedium"])
        self.assertTrue(staged["stagedRuntime"]["sha256Verified"])
        for name in ("MetallicRHITestsMaterial.exe", "Runtime.dll"):
            self.assertEqual(
                staged["sourceRuntime"]["files"][name]["sha256"],
                staged["stagedRuntime"]["files"][name]["sha256"],
            )
            self.assertFalse(staged["stagedRuntime"]["files"][name]["fileIntegrityLabel"]["belowMedium"])


if __name__ == "__main__":
    unittest.main()
