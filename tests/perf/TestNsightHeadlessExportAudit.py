"""CPU-only unit tests for Tools/Perf/NsightHeadlessExportAudit.py (Issue #67).

Validates installation CLI/SDK probing, export classification (metrics-only vs real
native Source/IL CSV vs candidate unknown format), 3-property headless separation
(noManualClick / noNsightGuiProcess / noInteractiveDesktop), 3x offline re-export
consistency + negative error exit, external output directory containment guard, and
metallicctl perf capabilities contract validation.

Run standalone: python -B tests/perf/TestNsightHeadlessExportAudit.py -v
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/Perf"))
import NsightHeadlessExportAudit as audit

REAL_FIXTURE = ROOT / "tests/perf/fixtures/NsightSourceReal.csv"


def _write_metrics_only_export(export_dir: Path) -> None:
    """Create a realistic Nsight --auto-export metrics-only directory."""
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "trace_0001.ngfx-gputrace").write_bytes(b"NGFX_GPUTRACE_MOCK_PAYLOAD_V1")
    (export_dir / "REPRO_INFO.xls").write_text(
        "GPU\tNVIDIA GeForce RTX 5060\nDriver\t621.01\nNsight\t2026.4.0\n",
        encoding="utf-8",
    )
    (export_dir / "D3DPERF_EVENTS.xls").write_text(
        "event_text\tDuration (ms)\tDuration (ms)\n"
        "Frame\t1.20\t1.20\n"
        "        Deferred shading\t0.45\t0.45\n",
        encoding="utf-8",
    )
    (export_dir / "GPUTRACE_REGIMES.xls").write_text(
        "flattened_event_name\tsm__warps_active.avg.pct_of_peak_sustained_active\t"
        "smsp__warps_issue_stalled_barrier_per_issue_active.pct\n"
        "Frame\t42.5\t11.2\n"
        "Frame/Deferred shading\t51.0\t18.4\n",
        encoding="utf-8",
    )
    (export_dir / "GPUTRACE_FRAME.xls").write_text(
        "metric\tvalue\n"
        "gpu__time_duration.sum\t1200000\n",
        encoding="utf-8",
    )


class NsightHeadlessExportAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="metallic-nsight-audit-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()

    def test_external_output_dir_guard_rejects_paths_inside_repo(self) -> None:
        inside = ROOT / "build" / "should-be-rejected"
        with self.assertRaisesRegex(ValueError, "outside the repository"):
            audit.ensure_external_output_dir(inside, repo_root=ROOT)
        self.assertEqual(
            audit.ensure_external_output_dir(inside, repo_root=ROOT, allow_inside_repo=True),
            inside.resolve(),
        )
        self.assertEqual(
            audit.ensure_external_output_dir(self.root / "evidence", repo_root=ROOT),
            (self.root / "evidence").resolve(),
        )

    def test_classify_metrics_only_export_reports_blocked_and_vendor_checklist(self) -> None:
        capture_dir = self.root / "metrics-only"
        _write_metrics_only_export(capture_dir)

        result = audit.classify_exports_directory(
            capture_dir,
            nsight_version="Version 2026.4.0.0 (build 39000000)",
            driver_version="621.01",
            gpu_name="NVIDIA GeForce RTX 5060",
            sdk_versions=["0.9.2"],
            ngfx_command=[
                "ngfx.exe", "--activity", "GPU Trace Profiler",
                "--auto-export", "--real-time-shader-profiler",
            ],
            offline_cli_candidate_found=False,
        )
        self.assertEqual(result["verdict"], "metrics-only")
        self.assertEqual(result["sourceIlHeadlessExportStatus"], "blocked")
        self.assertEqual(result["traceArchiveCount"], 1)
        self.assertEqual(result["exportedFileCount"], 4)
        self.assertEqual(result["metricsTableCount"], 4)
        self.assertEqual(result["nativeSourceIlCsvCount"], 0)
        self.assertEqual(result["candidateShaderProfilerExportCount"], 0)

        ac2 = result["ac2Aggregate"]
        self.assertFalse(ac2["moduleIdentityPresent"])
        self.assertFalse(ac2["sourceOrIlLinesPresent"])
        self.assertFalse(ac2["selfSamplesPresent"])
        self.assertFalse(ac2["perLineStallCategoriesPresent"])
        # Range-level stall counters exist in GPUTRACE_REGIMES.xls, kept separate from per-line stalls.
        self.assertTrue(ac2["rangeLevelStallCountersPresent"])

        self.assertIsNotNone(result["configurationGap"])
        self.assertTrue(result["configurationGap"]["configuration"]["autoExport"])
        self.assertTrue(result["configurationGap"]["configuration"]["realTimeShaderProfiler"])
        self.assertFalse(result["configurationGap"]["configuration"]["shaderPipelinesOrDebugDisabled"])
        self.assertIsNotNone(result["vendorIssueChecklist"])
        self.assertEqual(result["vendorIssueChecklist"]["status"], "vendor-gap-confirmed")
        self.assertGreaterEqual(len(result["vendorIssueChecklist"]["questions"]), 4)

    def test_classify_real_native_source_il_csv_matches_dialect_without_auto_verifying(self) -> None:
        capture_dir = self.root / "with-native-source"
        _write_metrics_only_export(capture_dir)
        shutil.copy2(REAL_FIXTURE, capture_dir / "profiledata.csv")

        result = audit.classify_exports_directory(capture_dir)
        self.assertEqual(result["verdict"], "native-source-il-exported")
        # Single export must stay supported-unverified until 3x offline re-export passes.
        self.assertEqual(result["sourceIlHeadlessExportStatus"], "supported-unverified")
        self.assertEqual(result["nativeSourceIlCsvCount"], 1)
        self.assertIsNone(result["vendorIssueChecklist"])

        ac2 = result["ac2Aggregate"]
        self.assertTrue(ac2["moduleIdentityPresent"])
        self.assertTrue(ac2["sourceOrIlLinesPresent"])
        self.assertTrue(ac2["selfSamplesPresent"])
        self.assertTrue(ac2["perLineStallCategoriesPresent"])

        csv_entry = next(e for e in result["exportedFiles"] if e["name"] == "profiledata.csv")
        self.assertEqual(csv_entry["classification"], "nsight-source-il-csv")
        self.assertTrue(csv_entry["nativeSourceIlCsvValid"])
        self.assertEqual(csv_entry["nativeSourceIlSummary"]["totalIlSelfSamples"], 614)

    def test_classify_candidate_unparsed_shader_export_does_not_misreport_metrics_only(self) -> None:
        capture_dir = self.root / "candidate-format"
        capture_dir.mkdir()
        (capture_dir / "shader_profiler_new.csv").write_text(
            "Shader Module,Line,Code,Self Samples,Stall Category\n"
            "deferred.spv (1234abcd),42,OpLoad %4 %5,19,Barrier\n",
            encoding="utf-8",
        )
        result = audit.classify_exports_directory(capture_dir)
        self.assertEqual(result["verdict"], "candidate-unparsed-source-il-exported")
        self.assertEqual(result["sourceIlHeadlessExportStatus"], "supported-unverified")
        self.assertEqual(result["candidateShaderProfilerExportCount"], 1)
        self.assertEqual(result["nativeSourceIlCsvCount"], 0)
        self.assertIsNone(result["vendorIssueChecklist"])

    def test_probe_install_handles_ngfx_help_exit_1_and_scans_sdk_headers(self) -> None:
        fake_root = self.root / "Nsight Graphics 2026.4.0"
        host_dir = fake_root / "host" / "windows-desktop-nomad-x64"
        sdk_inc = fake_root / "SDKs" / "NsightGraphicsSDK" / "0.9.2" / "include"
        host_dir.mkdir(parents=True)
        sdk_inc.mkdir(parents=True)

        ngfx = host_dir / "ngfx.exe"
        ngfx_replay = host_dir / "ngfx-replay.exe"
        ngfx_capture = host_dir / "ngfx-capture.exe"
        ngfx_rpc = host_dir / "ngfx-rpc.exe"
        ngfx_ui = host_dir / "ngfx-ui.exe"
        for p in (ngfx, ngfx_replay, ngfx_capture, ngfx_rpc, ngfx_ui):
            p.write_bytes(b"stub-exe-" + p.name.encode("ascii"))

        (sdk_inc / "NGFX_GPUTrace_Common.h").write_text(
            "#define NGFX_EXPORT __declspec(dllexport)\n"
            "NGFX_EXPORT NGFX_Result NGFX_GPUTrace_GetTraceFileCount(int* count);\n"
            "NGFX_EXPORT NGFX_Result NGFX_GPUTrace_GetTraceFilePath(int idx, char* path);\n",
            encoding="utf-8",
        )
        (sdk_inc / "NGFX_GPUTrace_Common_Types.h").write_text(
            "typedef struct NGFX_GPUTrace_Settings {\n"
            "    bool collectShaderInfo;\n"
            "    bool collectExternalShaderDebugInfo;\n"
            "    bool traceShaderBindings;\n"
            "} NGFX_GPUTrace_Settings;\n",
            encoding="utf-8",
        )

        def fake_runner(cmd, **_kwargs):
            exe_name = Path(cmd[0]).name.casefold()
            if exe_name == "ngfx.exe":
                return subprocess.CompletedProcess(
                    cmd, 1,
                    stdout="GPU Trace Profiler options:\n  --auto-export  Export metrics tables\n  --real-time-shader-profiler  Collect shader samples\n",
                    stderr="",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout=f"Help for {exe_name}\n  --output-dir\n", stderr="")

        with mock.patch.object(
            audit._STAGING,
            "query_nsight_metadata",
            return_value={
                "ngfxPath": str(ngfx),
                "ngfxVersion": "Version 2026.4.0.0 (build 39000000)",
                "ngfxSha256": audit.sha256_file(ngfx),
                "ngfxReplayPath": str(ngfx_replay),
                "ngfxReplayVersion": "Version 2026.4.0.0",
                "ngfxReplaySha256": audit.sha256_file(ngfx_replay),
                "activity": "GPU Trace Profiler",
            },
        ):
            probe_out = self.root / "probe-out"
            report = audit.probe_nsight_installation(
                output_dir=probe_out,
                ngfx_path=ngfx,
                runner=fake_runner,
            )

        self.assertFalse(report["offlineSourceIlCliCandidateFound"])
        self.assertEqual(report["unknownNgfxCliExecutables"], [])
        probed_names = [p["executable"] for p in report["cliProbes"]]
        self.assertNotIn("ngfx-ui.exe", probed_names)
        ngfx_probe = next(p for p in report["cliProbes"] if p["executable"] == "ngfx.exe")
        self.assertEqual(ngfx_probe["exitCode"], 1)
        self.assertTrue(ngfx_probe["helpOutputReceived"])
        self.assertTrue(ngfx_probe["parsed"]["hasAutoExport"])
        self.assertTrue(ngfx_probe["parsed"]["hasRealTimeShaderProfiler"])
        self.assertTrue(Path(ngfx_probe["helpLogPath"]).is_file())

        sdk = report["sdkScan"]
        self.assertTrue(sdk["found"])
        self.assertFalse(sdk["offlineSourceIlApiFound"])
        self.assertEqual(
            sdk["versions"][0]["collectionControlSymbols"],
            ["collectExternalShaderDebugInfo", "collectShaderInfo", "traceShaderBindings"],
        )
        self.assertEqual(
            sdk["versions"][0]["tracePathSymbols"],
            ["NGFX_GPUTrace_GetTraceFileCount", "NGFX_GPUTrace_GetTraceFilePath"],
        )
        self.assertTrue((probe_out / "InstallProbe.json").is_file())

    def test_three_headless_properties_stay_independent(self) -> None:
        nsight_root = self.root / "Nsight Graphics 2026.4.0"
        target_exe = self.root / "staged" / "MetallicRHITestsMaterial.exe"

        # Case A: Clean CLI run inside interactive desktop session -> noManualClick=True, noNsightGuiProcess=True,
        #         but noInteractiveDesktop MUST remain False!
        inv_clean = audit.summarize_process_and_window_inventory(
            before_nsight_gui=[],
            after_nsight_gui=[],
            snapshot_new_processes=[
                {"pid": 1001, "exeName": "ngfx.exe", "imagePath": str(nsight_root / "host/windows-desktop-nomad-x64/ngfx.exe")},
            ],
            job_observed_processes=[
                {"pid": 1002, "imagePath": str(target_exe), "matchedTarget": True, "tokenIntegrity": {"level": "Medium"}},
            ],
            new_windows=[
                {"hwnd": "0x100", "pid": 1002, "exeName": "MetallicRHITestsMaterial.exe", "imagePath": str(target_exe),
                 "className": "SDL_app", "title": "", "isVisible": False},
            ],
            nsight_install_root=nsight_root,
            target_exe=target_exe,
            poll_samples=5,
        )
        props_interactive = audit.evaluate_headless_properties(
            capture_succeeded=True,
            inventory=inv_clean,
            session_info={"platform": "Windows", "sessionId": 1, "windowStation": "WinSta0", "desktopName": "Default",
                          "windowStationVisible": True, "interactiveDesktopSession": True},
        )
        self.assertTrue(props_interactive["noManualClick"]["verified"])
        self.assertTrue(props_interactive["noNsightGuiProcess"]["verified"])
        self.assertEqual(props_interactive["noNsightGuiProcess"]["targetAppWindowCount"], 1)
        self.assertFalse(props_interactive["noInteractiveDesktop"]["verified"])

        # Case B: Nsight GUI process spawns -> noNsightGuiProcess MUST be False even if noManualClick=True.
        inv_with_gui = audit.summarize_process_and_window_inventory(
            before_nsight_gui=[],
            after_nsight_gui=[],
            snapshot_new_processes=[
                {"pid": 2001, "exeName": "ngfx-ui.exe", "imagePath": str(nsight_root / "host/windows-desktop-nomad-x64/ngfx-ui.exe")},
            ],
            job_observed_processes=[],
            new_windows=[
                {"hwnd": "0x200", "pid": 2001, "exeName": "ngfx-ui.exe", "imagePath": str(nsight_root / "host/windows-desktop-nomad-x64/ngfx-ui.exe"),
                 "className": "Qt6QWindowIcon", "title": "NVIDIA Nsight Graphics", "isVisible": True},
            ],
            nsight_install_root=nsight_root,
            target_exe=target_exe,
        )
        props_gui = audit.evaluate_headless_properties(
            capture_succeeded=True,
            inventory=inv_with_gui,
            session_info={"platform": "Windows", "sessionId": 1, "windowStation": "WinSta0", "desktopName": "Default",
                          "windowStationVisible": True, "interactiveDesktopSession": True},
        )
        self.assertTrue(props_gui["noManualClick"]["verified"])
        self.assertFalse(props_gui["noNsightGuiProcess"]["verified"])
        self.assertEqual(props_gui["noNsightGuiProcess"]["nsightGuiProcessCount"], 1)
        self.assertEqual(props_gui["noNsightGuiProcess"]["nsightVisibleWindowCount"], 1)

    def test_verify_offline_reexport_3x_and_negative_exit_code(self) -> None:
        trace_file = self.root / "archived.ngfx-gputrace"
        trace_file.write_bytes(b"ARCHIVED_TRACE_CONTENT")
        reexport_out = self.root / "reexport-check"

        def fake_exporter(cmd, **_kwargs):
            in_trace = Path(cmd[2])
            out_dir = Path(cmd[4])
            if not in_trace.is_file():
                return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="Trace file not found")
            shutil.copy2(REAL_FIXTURE, out_dir / "source_export.csv")
            return subprocess.CompletedProcess(cmd, 0, stdout="Exported OK", stderr="")

        report = audit.verify_offline_reexport(
            trace_path=trace_file,
            command_template=["mock-export", "--trace", "{trace}", "--out", "{out_dir}"],
            output_dir=reexport_out,
            nsight_version="2026.4.0",
            selection={"id": "range-1", "requested_scope": "shader-in-window", "achieved_scope": "shader-in-window"},
            repeats=3,
            runner=fake_exporter,
            process_snapshot_fn=lambda: {},
            window_snapshot_fn=lambda _procs=None: {},
        )
        self.assertTrue(report["verified"])
        self.assertEqual(len(report["repeats"]), 3)
        self.assertTrue(report["comparison"]["structured_results_equal"])
        self.assertTrue(report["negativeErrorExitCheck"]["nonZeroVerified"])
        self.assertEqual(report["negativeErrorExitCheck"]["exitCode"], 2)
        self.assertTrue((reexport_out / "OfflineReexportReport.json").is_file())

    def test_verify_offline_reexport_refuses_active_nsight_gui(self) -> None:
        trace_file = self.root / "archived.ngfx-gputrace"
        trace_file.write_bytes(b"ARCHIVED_TRACE_CONTENT")
        with self.assertRaisesRegex(RuntimeError, "close Nsight UI first"):
            audit.verify_offline_reexport(
                trace_path=trace_file,
                command_template=["mock-export", "{trace}", "{out_dir}"],
                output_dir=self.root / "reexport-gui-running",
                nsight_version="2026.4.0",
                selection={"id": "r1", "requested_scope": "shader-in-window", "achieved_scope": "shader-in-window"},
                process_snapshot_fn=lambda: {
                    999: {"pid": 999, "parentPid": 1, "exeName": "ngfx-ui.exe", "imagePath": r"C:\Nsight\ngfx-ui.exe"}
                },
                window_snapshot_fn=lambda _procs=None: {},
            )

    def test_validate_perf_capabilities_payload(self) -> None:
        good = {
            "status": "ok",
            "result": {
                "schemaVersion": 1,
                "scope": "target-debug-service",
                "capabilities": {
                    "graphics_capture": {"status": "blocked", "provider": "external", "tool": "NVIDIA Nsight Graphics", "reason": "unverified"},
                    "gpu_trace_metrics_export": {"status": "blocked", "provider": "external", "tool": "NVIDIA Nsight Graphics", "reason": "unverified"},
                    "shader_summary_export": {"status": "blocked", "provider": "external", "tool": "NVIDIA Nsight Graphics", "reason": "unverified"},
                    "source_hotspots": {"status": "blocked", "provider": "external", "tool": "NVIDIA Nsight Graphics", "reason": "no headless backend"},
                    "dependencies": {"status": "blocked", "provider": "external", "tool": "NVIDIA Nsight Graphics", "reason": "unverified"},
                    "full_disassembly": {"status": "blocked", "provider": "external", "tool": "NVIDIA Nsight Graphics", "reason": "unverified"},
                    "native_source_csv_parse": {
                        "status": "supported-unverified",
                        "provider": "repository-script",
                        "repositoryScript": "Tools/Perf/NsightSource.py",
                        "reason": "offline parser only",
                    },
                },
            },
        }
        verified = audit.validate_perf_capabilities_payload(good)
        self.assertTrue(verified["verified"])

        bad = json.loads(json.dumps(good))
        bad["result"]["capabilities"]["source_hotspots"]["status"] = "verified"
        with self.assertRaisesRegex(ValueError, "source_hotspots expected status='blocked'"):
            audit.validate_perf_capabilities_payload(bad)

    @unittest.skipUnless(os.name == "nt", "Win32 session & snapshot smoke test requires Windows")
    def test_win32_session_and_snapshot_smoke(self) -> None:
        session = audit.query_desktop_session_info()
        self.assertEqual(session["platform"], "Windows")
        self.assertIsNotNone(session["sessionId"])
        procs = audit.snapshot_running_processes()
        self.assertIn(os.getpid(), procs)
        wins = audit.snapshot_top_level_windows(procs)
        self.assertIsInstance(wins, dict)


if __name__ == "__main__":
    unittest.main()
