"""Unit and real-Win32 Mandatory Integrity Control tests for NsightCaptureStaging.

Exercises real Windows TokenIntegrityLevel, file SACL mandatory labels,
Job Object + IOCP child process monitoring, pure byte-copy staging without ACL
inheritance, SHA-256 manifest verification, non-UI-only workload checks, and
ngfx-replay manifest verification without requiring Nsight Graphics hardware.

Run standalone: python -B tests/perf/TestNsightCaptureStaging.py -v
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/Perf"))
import NsightCaptureStaging as staging


def _cmd_exe_path() -> Path:
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    path = Path(system_root) / "System32" / "cmd.exe"
    if not path.is_file():
        raise FileNotFoundError(f"Expected Windows cmd.exe at {path}")
    return path


def _set_low_integrity(path: Path, *, inherit: bool = False) -> None:
    level = "(OI)(CI)Low" if inherit else "Low"
    completed = subprocess.run(
        ["icacls", str(path), "/setintegritylevel", level],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"icacls /setintegritylevel {level} failed for {path}: "
            f"{completed.stdout} {completed.stderr}"
        )


def _copy_cmd_bytes(destination: Path) -> Path:
    staging.byte_copy_file(_cmd_exe_path(), destination)
    return destination


class NsightCaptureStagingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="metallic-nsight-mic-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_host_process_integrity_is_medium_or_higher(self) -> None:
        info = staging.query_process_integrity()
        self.assertEqual(info["pid"], os.getpid())
        self.assertTrue(info["imagePath"])
        tok = info["tokenIntegrity"]
        self.assertGreaterEqual(tok["rid"], staging.SECURITY_MANDATORY_MEDIUM_RID)
        self.assertTrue(tok["mediumOrHigher"])
        self.assertEqual(tok["sid"], f"S-1-16-{tok['rid']}")

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_file_mandatory_label_detects_low_and_byte_copy_strips_it(self) -> None:
        src = self.root / "labeled.bin"
        src.write_bytes(b"metallic-integrity-test-payload")

        fresh_label = staging.query_file_integrity_label(src)
        self.assertFalse(fresh_label["belowMedium"])
        self.assertFalse(fresh_label["explicit"])
        self.assertEqual(fresh_label["effectiveRid"], staging.SECURITY_MANDATORY_MEDIUM_RID)

        _set_low_integrity(src)
        low_label = staging.query_file_integrity_label(src)
        self.assertTrue(low_label["explicit"])
        self.assertTrue(low_label["belowMedium"])
        self.assertEqual(low_label["rid"], staging.SECURITY_MANDATORY_LOW_RID)
        self.assertEqual(low_label["level"], "Low")
        self.assertEqual(low_label["sid"], "S-1-16-4096")

        dst = self.root / "byte_copied.bin"
        src_sha, byte_count = staging.byte_copy_file(src, dst)
        self.assertEqual(byte_count, src.stat().st_size)
        self.assertEqual(staging.sha256_file(dst), src_sha)

        copied_label = staging.query_file_integrity_label(dst)
        self.assertFalse(copied_label["belowMedium"])

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_monitored_child_process_detects_and_aborts_low_integrity_target(self) -> None:
        low_dir = self.root / "low-build"
        low_dir.mkdir()
        low_exe = _copy_cmd_bytes(low_dir / "LowTarget.exe")
        _set_low_integrity(low_exe)

        capture_dir = self.root / "capture-out"
        capture_dir.mkdir()
        partial_capture = capture_dir / "deceptive.ngfx-capture"

        # Simulate a Medium/High launcher (like ngfx.exe) spawning a Low target child.
        # The Low child attempts to touch a partial capture file and linger briefly.
        cmd = [
            sys.executable,
            "-B",
            "-c",
            "import subprocess, sys; sys.exit(subprocess.call(sys.argv[1:]))",
            str(low_exe),
            "/c",
            f"echo partial > \"{partial_capture}\" & ping -n 2 127.0.0.1 >nul",
        ]
        with self.assertRaises(staging.LowIntegrityError) as ctx:
            staging.run_monitored_process(
                cmd,
                cwd=self.root,
                env=dict(os.environ),
                stdout_path=self.root / "low-stdout.log",
                stderr_path=self.root / "low-stderr.log",
                expected_target_exe=low_exe,
                timeout_seconds=20.0,
                require_target_observation=True,
                capture_output_dir=capture_dir,
            )

        message = str(ctx.exception)
        self.assertIn("Low", message)
        self.assertIn("4096", message)
        details = ctx.exception.details
        self.assertTrue(details["launcher"]["tokenIntegrity"]["mediumOrHigher"])
        self.assertEqual(len(details["lowViolations"]), 1)
        self.assertEqual(details["lowViolations"][0]["tokenIntegrity"]["rid"], staging.SECURITY_MANDATORY_LOW_RID)
        self.assertFalse(partial_capture.exists(), "Partial deceptive capture must be cleaned up on Low abort")

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_stage_runtime_repairs_low_exe_and_dlls_into_medium_child(self) -> None:
        build_dir = self.root / "build-low"
        build_dir.mkdir()
        src_exe = _copy_cmd_bytes(build_dir / "TargetApp.exe")
        dll_a = build_dir / "Alpha.dll"
        dll_b = build_dir / "Beta.dll"
        pdb_ignored = build_dir / "TargetApp.pdb"
        dll_a.write_bytes(b"DLL-A-BYTES" * 128)
        dll_b.write_bytes(b"DLL-B-BYTES" * 256)
        pdb_ignored.write_bytes(b"PDB-NOT-STAGED")

        for binary in (src_exe, dll_a, dll_b):
            _set_low_integrity(binary)

        stage_dir = self.root / "staged-medium"
        staged = staging.stage_runtime(src_exe, stage_dir)

        self.assertTrue(staged["sourceRuntime"]["exeFileIntegrityLabel"]["belowMedium"])
        self.assertFalse(staged["stagedRuntime"]["exeFileIntegrityLabel"]["belowMedium"])
        self.assertTrue(staged["stagedRuntime"]["sha256Verified"])
        self.assertEqual(
            set(staged["stagedRuntime"]["files"]),
            {"TargetApp.exe", "Alpha.dll", "Beta.dll"},
        )
        self.assertFalse((stage_dir / "TargetApp.pdb").exists())

        for name in ("TargetApp.exe", "Alpha.dll", "Beta.dll"):
            src_rec = staged["sourceRuntime"]["files"][name]
            dst_rec = staged["stagedRuntime"]["files"][name]
            self.assertEqual(src_rec["sha256"], dst_rec["sha256"])
            self.assertEqual(src_rec["sizeBytes"], dst_rec["sizeBytes"])
            self.assertFalse(dst_rec["fileIntegrityLabel"]["belowMedium"])

        staged_exe = Path(staged["stagedRuntime"]["executable"])
        cmd = [
            sys.executable,
            "-B",
            "-c",
            "import subprocess, sys; sys.exit(subprocess.call(sys.argv[1:]))",
            str(staged_exe),
            "/c",
            "echo staged-ok & ping -n 2 127.0.0.1 >nul",
        ]
        run = staging.run_monitored_process(
            cmd,
            cwd=self.root,
            env=dict(os.environ),
            stdout_path=self.root / "med-stdout.log",
            stderr_path=self.root / "med-stderr.log",
            expected_target_exe=staged_exe,
            timeout_seconds=20.0,
            require_target_observation=True,
        )
        self.assertEqual(run["exitCode"], 0)
        self.assertGreaterEqual(len(run["targetProcesses"]), 1)
        for proc in run["targetProcesses"]:
            self.assertTrue(proc["tokenIntegrity"]["mediumOrHigher"])
            self.assertGreaterEqual(proc["tokenIntegrity"]["rid"], staging.SECURITY_MANDATORY_MEDIUM_RID)

        # Re-verification passes when unmodified.
        check = staging.verify_staged_runtime_against_source(staged["sourceRuntime"], staged["stagedRuntime"])
        self.assertTrue(check["verified"])
        self.assertEqual(check["fileCount"], 3)

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_stage_runtime_rejects_low_inherited_destination_directory(self) -> None:
        build_dir = self.root / "build-src"
        build_dir.mkdir()
        src_exe = _copy_cmd_bytes(build_dir / "App.exe")

        low_parent = self.root / "low-parent"
        low_parent.mkdir()
        _set_low_integrity(low_parent, inherit=True)

        with self.assertRaises(staging.LowIntegrityError):
            staging.stage_runtime(src_exe, low_parent / "fresh-child")

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_stage_runtime_and_hash_drift_rejections(self) -> None:
        build_dir = self.root / "build-drift"
        build_dir.mkdir()
        src_exe = build_dir / "App.exe"
        src_dll = build_dir / "Runtime.dll"
        src_exe.write_bytes(b"MZ-EXE-CONTENT")
        src_dll.write_bytes(b"MZ-DLL-CONTENT")

        # Cannot stage in-place over build output.
        with self.assertRaises(ValueError):
            staging.stage_runtime(src_exe, build_dir)

        # Cannot stage from a Low host process.
        low_host = lambda: {"pid": 1, "imagePath": "python.exe", "tokenIntegrity": staging.make_integrity_record(4096)}
        with self.assertRaises(staging.LowIntegrityError):
            staging.stage_runtime(src_exe, self.root / "stage-low-host", host_integrity_query=low_host)

        stage_dir = self.root / "stage-clean"
        staged = staging.stage_runtime(src_exe, stage_dir)

        # Mutating a staged DLL triggers SHA-256 mismatch.
        (stage_dir / "Runtime.dll").write_bytes(b"TAMPERED-DLL")
        with self.assertRaises(staging.StagingHashMismatchError):
            staging.verify_staged_runtime_against_source(staged["sourceRuntime"], staged["stagedRuntime"])

        # Restore staged DLL, then mutate source DLL (simulates concurrent rebuild drift).
        staging.byte_copy_file(src_dll, stage_dir / "Runtime.dll")
        src_dll.write_bytes(b"REBUILT-SOURCE-DLL")
        with self.assertRaises(staging.StagingHashMismatchError):
            staging.verify_staged_runtime_against_source(staged["sourceRuntime"], staged["stagedRuntime"])

        # Restore source DLL, then add an extra DLL in build_dir (DLL inventory drift).
        src_dll.write_bytes(b"MZ-DLL-CONTENT")
        (build_dir / "Extra.dll").write_bytes(b"NEW-DLL")
        with self.assertRaises(staging.StagingHashMismatchError):
            staging.verify_staged_runtime_against_source(staged["sourceRuntime"], staged["stagedRuntime"])

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_unobserved_target_child_fails_explicitly(self) -> None:
        missing_target = self.root / "NeverSpawned.exe"
        with self.assertRaises(staging.IntegrityError):
            staging.run_monitored_process(
                [str(_cmd_exe_path()), "/c", "exit", "0"],
                cwd=self.root,
                env=dict(os.environ),
                stdout_path=self.root / "unobs-out.log",
                stderr_path=self.root / "unobs-err.log",
                expected_target_exe=missing_target,
                timeout_seconds=15.0,
                require_target_observation=True,
            )

    def test_workload_validation_rejects_ui_only_and_write_failures(self) -> None:
        capture_file = self.root / "frame.ngfx-capture"
        capture_file.write_bytes(b"NGFX-CAPTURE-BYTES")

        report_dir = self.root / "rhi-out" / "reports" / "12345"
        report_dir.mkdir(parents=True)
        html_file = report_dir / "report.html"
        html_file.write_text("<!doctype html><html><body>OK</body></html>", encoding="utf-8")
        html_info = staging.find_html_report(self.root / "rhi-out")
        self.assertIsNotNone(html_info)
        self.assertTrue(html_info["valid"])

        cache_dir = self.root / "repo" / ".cache" / "scene-streams"
        cache_dir.mkdir(parents=True)
        before = staging.snapshot_scene_stream_sources(self.root / "repo")
        source_marker = cache_dir / "100-200-0.source"
        source_marker.write_text("E:/metallic/Asset/Sponza/SponzaVSM.metallic_scene.json\n100-200-0\n", encoding="utf-8")
        written_sources = staging.diff_scene_stream_sources(self.root / "repo", before)
        self.assertEqual(len(written_sources), 1)
        self.assertTrue(written_sources[0]["valid"])

        ok_log = "[Smoke] Recorded RenderGraph preview\n[Smoke] Presented editor frame\n"
        res = staging.validate_workload_evidence(
            profile="editor-smoke",
            exit_code=0,
            combined_log=ok_log,
            html_report=html_info,
            require_html_report=True,
            scene_stream_files=written_sources,
            require_scene_stream_write=True,
            capture_artifact=capture_file,
            activity="Graphics Capture",
        )
        self.assertTrue(res["nonUiOnlyVerified"])

        # UI-only capture (no RenderGraph preview recorded) must be rejected.
        with self.assertRaises(staging.CaptureValidationError):
            staging.validate_workload_evidence(
                profile="editor-smoke",
                exit_code=0,
                combined_log="[Smoke] Presented editor frame\n",
                capture_artifact=capture_file,
                activity="Graphics Capture",
            )

        # Scene streaming write failure in log must be rejected even if exit code is 0.
        with self.assertRaises(staging.CaptureValidationError):
            staging.validate_workload_evidence(
                profile="editor-smoke",
                exit_code=0,
                combined_log=ok_log + "ERROR: Cannot write scene streaming source identity\n",
                capture_artifact=capture_file,
                activity="Graphics Capture",
            )

        # Missing required .cache/scene-streams source file must be rejected.
        with self.assertRaises(staging.CaptureValidationError):
            staging.validate_workload_evidence(
                profile="editor-smoke",
                exit_code=0,
                combined_log=ok_log,
                scene_stream_files=[],
                require_scene_stream_write=True,
                capture_artifact=capture_file,
                activity="Graphics Capture",
            )

        # Missing required HTML report must be rejected.
        with self.assertRaises(staging.CaptureValidationError):
            staging.validate_workload_evidence(
                profile="editor-smoke",
                exit_code=0,
                combined_log=ok_log,
                html_report=None,
                require_html_report=True,
                capture_artifact=capture_file,
                activity="Graphics Capture",
            )

    def test_rhi_vsm_acceptance_and_gtest_workload_validation(self) -> None:
        rhi_out = self.root / "vsm-out"
        (rhi_out / "reports" / "1").mkdir(parents=True)
        (rhi_out / "reports" / "1" / "report.html").write_text("<html>report</html>", encoding="utf-8")
        trace_file = self.root / "vsm.ngfx-gputrace"
        trace_file.write_bytes(b"TRACE")
        vsm_json = rhi_out / "VirtualShadowMapAcceptance.json"
        vsm_json.write_text(
            json.dumps({
                "status": "passed",
                "cases": [{"id": "Sponza", "status": "passed", "frames": [{"frame": 0}], "sdkTrace": {"complete": True}}],
            }),
            encoding="utf-8",
        )
        html_info = staging.find_html_report(rhi_out)
        result = staging.validate_workload_evidence(
            profile="rhi-vsm-acceptance",
            exit_code=0,
            combined_log="[  PASSED  ] 1 test.\n",
            rhi_output_dir=rhi_out,
            html_report=html_info,
            require_html_report=True,
            trace_artifact=trace_file,
            activity="GPU Trace Profiler",
        )
        self.assertTrue(result["nonUiOnlyVerified"])
        self.assertTrue(result["checks"]["sdkTraceComplete"])

        # Incomplete sdkTrace must fail.
        vsm_json.write_text(
            json.dumps({
                "status": "passed",
                "cases": [{"id": "Sponza", "status": "passed", "frames": [{"frame": 0}], "sdkTrace": {"complete": False}}],
            }),
            encoding="utf-8",
        )
        with self.assertRaises(staging.CaptureValidationError):
            staging.validate_workload_evidence(
                profile="rhi-vsm-acceptance",
                exit_code=0,
                combined_log="[  PASSED  ] 1 test.\n",
                rhi_output_dir=rhi_out,
                html_report=html_info,
                require_html_report=True,
                trace_artifact=trace_file,
                activity="GPU Trace Profiler",
            )

        # Skipped GTest in rhi-test profile must fail.
        with self.assertRaises(staging.CaptureValidationError):
            staging.validate_workload_evidence(
                profile="rhi-test",
                exit_code=0,
                combined_log="[  PASSED  ] 0 tests.\n[  SKIPPED ] 1 test.\n",
                html_report=html_info,
                require_html_report=True,
            )

    def _build_valid_manifest(self) -> tuple[Path, Path, Path]:
        build_dir = self.root / "manifest-build"
        build_dir.mkdir()
        src_exe = build_dir / "Metallic.exe"
        src_dll = build_dir / "SDL3.dll"
        src_exe.write_bytes(b"EXE-BYTES-1")
        src_dll.write_bytes(b"DLL-BYTES-1")

        stage_dir = self.root / "manifest-stage"
        staged = staging.stage_runtime(src_exe, stage_dir)

        capture_path = self.root / "run" / "capture" / "Sponza.ngfx-capture"
        capture_path.parent.mkdir(parents=True)
        capture_path.write_bytes(b"VALID-NGFX-CAPTURE")

        html_path = self.root / "run" / "reports" / "1" / "report.html"
        html_path.parent.mkdir(parents=True)
        html_path.write_text("<html><body>HTML Report</body></html>", encoding="utf-8")

        fake_replay = self.root / "nsight" / "ngfx-replay.exe"
        fake_replay.parent.mkdir(parents=True)
        fake_replay.write_bytes(b"FAKE-REPLAY")

        manifest_path = self.root / "run" / "CaptureManifest.json"
        manifest = {
            "protocol": staging.PROTOCOL,
            "status": "passed",
            "timestampUtc": staging.utc_now_iso(),
            "repositoryRoot": str(self.root),
            "gitCommit": "0123456789abcdef",
            "host": staged["host"],
            "sourceRuntime": staged["sourceRuntime"],
            "stagedRuntime": staged["stagedRuntime"],
            "targetProcesses": [{
                "pid": 4242,
                "imagePath": staged["stagedRuntime"]["executable"],
                "matchedTarget": True,
                "tokenIntegrity": staging.make_integrity_record(staging.SECURITY_MANDATORY_MEDIUM_RID),
                "observedUtc": staging.utc_now_iso(),
            }],
            "nsight": {
                "ngfxPath": str(fake_replay.with_name("ngfx.exe")),
                "ngfxVersion": "Version 2026.4.0.0 (test)",
                "ngfxReplayPath": str(fake_replay),
                "ngfxReplayVersion": "Version: 2026.4.0.0 (test)",
                "activity": "Graphics Capture",
            },
            "gpu": {
                "available": True,
                "driverVersion": "621.01",
                "devices": [{"name": "Test GPU", "uuid": "GPU-0", "driverVersion": "621.01"}],
            },
            "artifacts": {
                "capturePath": str(capture_path),
                "captureSha256": staging.sha256_file(capture_path),
                "captureSizeBytes": capture_path.stat().st_size,
                "tracePath": None,
                "traceSha256": None,
                "traceSizeBytes": None,
                "htmlReportPath": str(html_path),
                "htmlReportSha256": staging.sha256_file(html_path),
                "htmlReportSizeBytes": html_path.stat().st_size,
                "sceneStreamSourceFiles": [{
                    "path": str(self.root / ".cache/scene-streams/1-2-0.source"),
                    "name": "1-2-0.source",
                    "sizeBytes": 64,
                    "sha256": "a" * 64,
                    "sceneSource": "Asset/Sponza/SponzaVSM.metallic_scene.json",
                    "streamKey": "1-2-0",
                    "valid": True,
                }],
            },
            "workload": {
                "profile": "editor-smoke",
                "exitCode": 0,
                "nonUiOnlyVerified": True,
                "checks": {"recordedRenderGraphPreview": True, "presentedEditorFrame": True},
            },
        }
        staging.save_json(manifest_path, manifest)
        return manifest_path, capture_path, fake_replay

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_replay_and_verify_manifest_contracts(self) -> None:
        manifest_path, capture_path, fake_replay = self._build_valid_manifest()

        summary = staging.verify_manifest(
            manifest_path,
            check_on_disk_binaries=True,
            require_replay=False,
            require_html_report=True,
            require_scene_stream_write=True,
        )
        self.assertTrue(summary["verified"])
        self.assertEqual(summary["driverVersion"], "621.01")

        # Require replay fails before replay has run.
        with self.assertRaises(staging.CaptureValidationError):
            staging.verify_manifest(manifest_path, require_replay=True)

        # Replay executes exact --present-hidden --loop-count 3 command and updates manifest.
        recorded_commands: list[list[str]] = []

        def fake_run(command, **kwargs):
            recorded_commands.append(list(command))
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(staging.subprocess, "run", side_effect=fake_run):
            replay = staging.replay_from_manifest(manifest_path, loop_count=3)

        self.assertTrue(replay["verified"])
        self.assertEqual(replay["exitCode"], 0)
        self.assertEqual(
            recorded_commands,
            [[str(fake_replay), "--present-hidden", "--loop-count", "3", str(capture_path)]],
        )

        full_summary = staging.verify_manifest(
            manifest_path,
            check_on_disk_binaries=True,
            require_replay=True,
            require_html_report=True,
            require_scene_stream_write=True,
        )
        self.assertTrue(full_summary["replayVerified"])

        # Non-zero replay exit fails explicitly and persists verified=False.
        with mock.patch.object(
            staging.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 7),
        ):
            with self.assertRaises(staging.CaptureValidationError):
                staging.replay_from_manifest(manifest_path, loop_count=3)
        failed_manifest = staging.load_json(manifest_path)
        self.assertFalse(failed_manifest["replay"]["verified"])
        self.assertEqual(failed_manifest["replay"]["exitCode"], 7)

        # Tampering with .ngfx-capture fails SHA-256 verification before replay.
        capture_path.write_bytes(b"CORRUPTED-CAPTURE")
        with self.assertRaises(staging.StagingHashMismatchError):
            staging.replay_from_manifest(manifest_path, loop_count=3)

        # Recording a Low target token in the manifest is rejected by verify_manifest.
        tampered = staging.load_json(manifest_path)
        tampered["targetProcesses"][0]["tokenIntegrity"] = staging.make_integrity_record(
            staging.SECURITY_MANDATORY_LOW_RID
        )
        staging.save_json(manifest_path, tampered)
        with self.assertRaises(staging.LowIntegrityError):
            staging.verify_manifest(manifest_path, check_on_disk_binaries=False)

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_cli_stage_and_probe_low_vs_staged_medium(self) -> None:
        script = ROOT / "Tools/Perf/NsightCaptureStaging.py"
        low_dir = self.root / "cli-low"
        low_dir.mkdir()
        low_exe = _copy_cmd_bytes(low_dir / "ProbeTarget.exe")
        (low_dir / "Dep.dll").write_bytes(b"DEP-BYTES")
        _set_low_integrity(low_exe)
        _set_low_integrity(low_dir / "Dep.dll")

        # Direct probe on unstaged Low EXE exits with EXIT_LOW_INTEGRITY (2).
        low_probe = subprocess.run(
            [
                sys.executable,
                "-B",
                str(script),
                "probe",
                "--direct",
                "--exe",
                str(low_exe),
                "--output-dir",
                str(self.root / "cli-probe-low"),
                "--target-arg",
                "/c",
                "--target-arg",
                "ping -n 2 127.0.0.1 >nul",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(low_probe.returncode, staging.EXIT_LOW_INTEGRITY, low_probe.stderr)
        self.assertIn("LowIntegrity", low_probe.stderr)

        # CLI stage creates Medium copy + manifest.
        stage_dir = self.root / "cli-staged"
        stage_manifest = self.root / "cli-stage-manifest.json"
        staged_proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(script),
                "stage",
                "--exe",
                str(low_exe),
                "--stage-dir",
                str(stage_dir),
                "--manifest",
                str(stage_manifest),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(staged_proc.returncode, 0, staged_proc.stderr)
        self.assertTrue(stage_manifest.is_file())

        # Direct probe on staged Medium EXE exits 0 and records Medium+ target token.
        staged_exe = stage_dir / "ProbeTarget.exe"
        med_probe = subprocess.run(
            [
                sys.executable,
                "-B",
                str(script),
                "probe",
                "--direct",
                "--exe",
                str(staged_exe),
                "--output-dir",
                str(self.root / "cli-probe-med"),
                "--target-arg",
                "/c",
                "--target-arg",
                "echo ok & ping -n 2 127.0.0.1 >nul",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(med_probe.returncode, 0, med_probe.stderr)
        probe_data = json.loads(med_probe.stdout)
        self.assertEqual(probe_data["status"], "passed")
        self.assertTrue(probe_data["targetProcesses"][0]["tokenIntegrity"]["mediumOrHigher"])

    def test_build_ngfx_command_shapes(self) -> None:
        cmd_gc = staging.build_ngfx_command(
            ngfx_exe=self.root / "ngfx.exe",
            activity="Graphics Capture",
            target_exe=self.root / "Metallic.exe",
            working_dir=self.root,
            capture_output_dir=self.root / "cap",
            target_args="--smoke-test --sample virtual-shadow-map-sponza",
            target_env={"METALLIC_SMOKE_TEST_HIDDEN": "1", "METALLIC_SMOKE_TEST_FRAMES": "8"},
            frame_index=4,
            frame_count=1,
        )
        self.assertIn("--activity", cmd_gc)
        self.assertIn("Graphics Capture", cmd_gc)
        self.assertIn("--frame-index", cmd_gc)
        self.assertIn("4", cmd_gc)
        self.assertIn("--frame-count", cmd_gc)
        self.assertIn("--env", cmd_gc)
        env_val = cmd_gc[cmd_gc.index("--env") + 1]
        self.assertIn("METALLIC_SMOKE_TEST_HIDDEN=1", env_val)

        cmd_gt = staging.build_ngfx_command(
            ngfx_exe=self.root / "ngfx.exe",
            activity="GPU Trace Profiler",
            target_exe=self.root / "MetallicRHITestsVSM.exe",
            working_dir=self.root,
            capture_output_dir=self.root / "trace",
            architecture="Blackwell GB20x",
            metric_set_name="Top-Level Triage",
            start_with_ngfx_sdk=True,
            stop_with_ngfx_sdk=True,
            set_gpu_clocks="unaltered",
            auto_export=True,
            trace_timeout=120,
        )
        self.assertIn("GPU Trace Profiler", cmd_gt)
        self.assertIn("--start-with-ngfx-sdk", cmd_gt)
        self.assertIn("--stop-with-ngfx-sdk", cmd_gt)
        self.assertIn("--auto-export", cmd_gt)
        self.assertIn("--set-gpu-clocks", cmd_gt)

        with self.assertRaises(ValueError):
            staging.build_ngfx_command(
                ngfx_exe=self.root / "ngfx.exe",
                activity="Graphics Capture",
                target_exe=self.root / "Metallic.exe",
                working_dir=self.root,
                capture_output_dir=self.root / "cap",
                frame_index=1,
            )

    @unittest.skipUnless(os.name == "nt", "Windows Mandatory Integrity Control tests require Windows")
    def test_execute_capture_end_to_end_low_rejected_and_staged_medium_succeeds(self) -> None:
        fake_repo = self.root / "fake-repo"
        (fake_repo / ".cache" / "scene-streams").mkdir(parents=True)
        build_dir = self.root / "fake-build"
        build_dir.mkdir()
        low_exe = _copy_cmd_bytes(build_dir / "Metallic.exe")
        (build_dir / "SDL3.dll").write_bytes(b"SDL3-BYTES")
        _set_low_integrity(low_exe)
        _set_low_integrity(build_dir / "SDL3.dll")

        fake_ngfx = self.root / "fake-ngfx" / "ngfx.exe"
        fake_replay = self.root / "fake-ngfx" / "ngfx-replay.exe"
        fake_ngfx.parent.mkdir(parents=True)
        fake_ngfx.write_bytes(b"FAKE-NGFX")
        fake_replay.write_bytes(b"FAKE-REPLAY")

        # Driver script that simulates ngfx.exe spawning the real target executable
        # and writing capture + scene-stream + HTML report outputs on success.
        launcher_script = self.root / "fake_ngfx_launcher.py"
        launcher_script.write_text(
            "import pathlib, subprocess, sys\n"
            "target = sys.argv[1]\n"
            "cap_dir = pathlib.Path(sys.argv[2])\n"
            "repo_dir = pathlib.Path(sys.argv[3])\n"
            "rhi_dir = pathlib.Path(sys.argv[4])\n"
            "mode = sys.argv[5]\n"
            "external_dir = pathlib.Path(sys.argv[6])\n"
            "if mode == 'low':\n"
            "    (cap_dir / 'partial.ngfx-capture').write_bytes(b'PARTIAL')\n"
            "    rc = subprocess.call([target, '/c', 'ping -n 2 127.0.0.1 >nul'])\n"
            "    sys.exit(rc)\n"
            "rc = subprocess.call([target, '/c', 'echo [Smoke] Recorded RenderGraph preview & echo [Smoke] Presented editor frame & ping -n 2 127.0.0.1 >nul'])\n"
            "if rc == 0:\n"
            "    external_dir.mkdir(parents=True, exist_ok=True)\n"
            "    saved = external_dir / 'Metallic_2026_12_14_15_37_30.ngfx-capture'\n"
            "    saved.write_bytes(b'MEDIUM-CAPTURE-PAYLOAD')\n"
            "    print('Capture saved to:')\n"
            "    print(f'    {saved.as_posix()}')\n"
            "    src = repo_dir / '.cache' / 'scene-streams' / '999-1-0.source'\n"
            "    src.write_text('Asset/Sponza/SponzaVSM.metallic_scene.json\\n999-1-0\\n', encoding='utf-8')\n"
            "    rep = rhi_dir / 'reports' / '1' / 'report.html'\n"
            "    rep.parent.mkdir(parents=True, exist_ok=True)\n"
            "    rep.write_text('<!doctype html><html><body>OK</body></html>', encoding='utf-8')\n"
            "sys.exit(rc)\n",
            encoding="utf-8",
        )

        fake_nsight_meta = {
            "ngfxPath": str(fake_ngfx),
            "ngfxVersion": "Version 2026.4.0.0 (test)",
            "ngfxSha256": staging.sha256_file(fake_ngfx),
            "ngfxReplayPath": str(fake_replay),
            "ngfxReplayVersion": "Version: 2026.4.0.0 (test)",
            "ngfxReplaySha256": staging.sha256_file(fake_replay),
            "activity": "Graphics Capture",
        }
        fake_gpu_meta = {
            "available": True,
            "driverVersion": "621.01",
            "devices": [{"name": "Test RTX", "uuid": "GPU-TEST", "driverVersion": "621.01"}],
        }

        external_nsight_dir = self.root / "Documents-GraphicsCaptures"
        rhi_out_low = self.root / "rhi-low"
        rhi_out_low.mkdir()
        low_out = self.root / "capture-low-run"

        def build_low_cmd(**kwargs):
            return [
                sys.executable,
                "-B",
                str(launcher_script),
                str(kwargs["target_exe"]),
                str(kwargs["capture_output_dir"]),
                str(fake_repo),
                str(rhi_out_low),
                "low",
                str(external_nsight_dir),
            ]

        with (
            mock.patch.object(staging, "query_nsight_metadata", return_value=fake_nsight_meta),
            mock.patch.object(staging, "query_gpu_driver_info", return_value=fake_gpu_meta),
            mock.patch.object(staging, "build_ngfx_command", side_effect=build_low_cmd),
        ):
            with self.assertRaises(staging.LowIntegrityError):
                staging.execute_capture(
                    source_exe=low_exe,
                    output_dir=low_out,
                    activity="Graphics Capture",
                    workload_profile="editor-smoke",
                    ngfx_path=fake_ngfx,
                    ngfx_replay_path=fake_replay,
                    stage=False,
                    working_dir=fake_repo,
                    repo_root=fake_repo,
                    rhi_output_dir=rhi_out_low,
                    timeout_seconds=20.0,
                )

        failed_manifest = staging.load_json(low_out / "CaptureManifest.json")
        self.assertEqual(failed_manifest["status"], "failed")
        self.assertEqual(failed_manifest["errorType"], "LowIntegrityError")
        self.assertEqual(list((low_out / "capture").glob("*.ngfx-capture")), [])

        rhi_out_med = self.root / "rhi-med"
        rhi_out_med.mkdir()
        med_out = self.root / "capture-med-run"

        def build_med_cmd(**kwargs):
            return [
                sys.executable,
                "-B",
                str(launcher_script),
                str(kwargs["target_exe"]),
                str(kwargs["capture_output_dir"]),
                str(fake_repo),
                str(rhi_out_med),
                "medium",
                str(external_nsight_dir),
            ]

        replay_calls: list[list[str]] = []

        def fake_subprocess_run(command, **kwargs):
            cmd_list = list(command)
            if cmd_list and Path(cmd_list[0]).name.lower() == "ngfx-replay.exe":
                replay_calls.append(cmd_list)
                return subprocess.CompletedProcess(cmd_list, 0)
            return subprocess.CompletedProcess(cmd_list, 0, stdout="0123456789abcdef\n")

        with (
            mock.patch.object(staging, "query_nsight_metadata", return_value=fake_nsight_meta),
            mock.patch.object(staging, "query_gpu_driver_info", return_value=fake_gpu_meta),
            mock.patch.object(staging, "build_ngfx_command", side_effect=build_med_cmd),
            mock.patch.object(staging.subprocess, "run", side_effect=fake_subprocess_run),
        ):
            res = staging.execute_capture(
                source_exe=low_exe,
                output_dir=med_out,
                activity="Graphics Capture",
                workload_profile="editor-smoke",
                ngfx_path=fake_ngfx,
                ngfx_replay_path=fake_replay,
                stage=True,
                working_dir=fake_repo,
                repo_root=fake_repo,
                rhi_output_dir=rhi_out_med,
                require_html_report=True,
                require_scene_stream_write=True,
                verify_replay=True,
                replay_loop_count=3,
                timeout_seconds=20.0,
            )

        self.assertEqual(len(replay_calls), 1)
        self.assertEqual(replay_calls[0][:4], [str(fake_replay), "--present-hidden", "--loop-count", "3"])

        manifest_path = Path(res["manifestPath"])
        verified = staging.verify_manifest(
            manifest_path,
            check_on_disk_binaries=True,
            require_replay=True,
            require_html_report=True,
            require_scene_stream_write=True,
        )
        self.assertTrue(verified["verified"])
        self.assertTrue(verified["replayVerified"])
        self.assertEqual(verified["stagedFileCount"], 2)
        relocated = Path(res["manifest"]["artifacts"]["capturePath"])
        self.assertEqual(relocated.parent, (med_out / "capture").resolve())
        self.assertTrue(relocated.is_file())
        self.assertIn("Documents-GraphicsCaptures", res["manifest"]["artifacts"]["originalNsightSavedPath"])
        self.assertFalse((external_nsight_dir / "Metallic_2026_12_14_15_37_30.ngfx-capture").exists())

    def test_query_tool_version_handles_ngfx_exit_code_1_and_rejects_errors(self) -> None:
        fake_ngfx = self.root / "ngfx.exe"
        ngfx_out = (
            "NVIDIA (R) Nsight Graphics CLI\n"
            "Copyright(c) 2018-2026 NVIDIA Corporation\n"
            "Version 2026.4.0.0 (build 39228586) (public-release)\n"
        )
        with mock.patch.object(
            staging.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([str(fake_ngfx), "--version"], 1, stdout=ngfx_out, stderr=""),
        ):
            self.assertEqual(
                staging.query_tool_version(fake_ngfx),
                "Version 2026.4.0.0 (build 39228586) (public-release)",
            )

        replay_out = "\nVersion: 2026.4.0.0 (build 39228586) (public-release)\n"
        with mock.patch.object(
            staging.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([str(fake_ngfx), "--version"], 0, stdout=replay_out, stderr=""),
        ):
            self.assertEqual(
                staging.query_tool_version(fake_ngfx),
                "Version: 2026.4.0.0 (build 39228586) (public-release)",
            )

        # Exit code 1 WITHOUT an explicit Version <major>.<minor> line must still fail.
        with mock.patch.object(
            staging.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([str(fake_ngfx), "--version"], 1, stdout="ERROR: unknown option", stderr=""),
        ):
            with self.assertRaises(RuntimeError):
                staging.query_tool_version(fake_ngfx)

        # Exit code 2 must fail even if stdout looks like a version.
        with mock.patch.object(
            staging.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([str(fake_ngfx), "--version"], 2, stdout=ngfx_out, stderr=""),
        ):
            with self.assertRaises(RuntimeError):
                staging.query_tool_version(fake_ngfx)

    def test_parse_capture_saved_paths_handles_multiline_and_single_line(self) -> None:
        multiline = (
            "Frame captured.\n"
            "Capture saved to:\n"
            "    C:/Users/example/Documents/NVIDIA Nsight Graphics/GraphicsCaptures/Metallic_2026_12_14_15_37_30.ngfx-capture\n"
            "Running result: 0\n"
        )
        parsed = staging.parse_capture_saved_paths(multiline)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].name, "Metallic_2026_12_14_15_37_30.ngfx-capture")

        single_line = "Capture saved to: E:\\Captures\\Frame.ngfx-capture\n"
        parsed_single = staging.parse_capture_saved_paths(single_line)
        self.assertEqual(len(parsed_single), 1)
        self.assertEqual(parsed_single[0].name, "Frame.ngfx-capture")


if __name__ == "__main__":
    unittest.main()
