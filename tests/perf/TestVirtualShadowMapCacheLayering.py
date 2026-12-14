from __future__ import annotations

import copy
import datetime
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[2] / "Tools/Perf"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapCacheLayering as cl


def _make_memory(live_mib: int, frame_mib: int, peak_extra_mib: int = 0):
    live = live_mib * 1048576
    frame = frame_mib * 1048576
    peak_extra = peak_extra_mib * 1048576
    other = max(live - frame, 0)
    return {
        "driverBudget": True,
        "reservedBytes": 0,
        "deniedAllocations": 0,
        "liveAllocationBytes": live,
        "liveAllocationCount": 42,
        "rayTracingAllocationBytes": 0,
        "clasAllocationBytes": 0,
        "domains": {
            "Other": {"allocationBytes": other, "allocationCount": 10, "deviceLocalBytes": other, "peakAllocationBytes": other + peak_extra},
            "Geometry": {"allocationBytes": 0, "allocationCount": 0, "deviceLocalBytes": 0, "peakAllocationBytes": 0},
            "CLAS": {"allocationBytes": 0, "allocationCount": 0, "deviceLocalBytes": 0, "peakAllocationBytes": 0},
            "CLASScratch": {"allocationBytes": 0, "allocationCount": 0, "deviceLocalBytes": 0, "peakAllocationBytes": 0},
            "RayTracing": {"allocationBytes": 0, "allocationCount": 0, "deviceLocalBytes": 0, "peakAllocationBytes": 0},
            "MaterialTextures": {"allocationBytes": 0, "allocationCount": 0, "deviceLocalBytes": 0, "peakAllocationBytes": 0},
            "FrameResources": {"allocationBytes": frame, "allocationCount": 20, "deviceLocalBytes": frame, "peakAllocationBytes": frame + peak_extra},
            "Upload": {"allocationBytes": 0, "allocationCount": 0, "deviceLocalBytes": 0, "peakAllocationBytes": 0},
        },
        "heaps": [
            {
                "deviceLocal": True,
                "sizeBytes": 8 * 1024**3,
                "budgetBytes": 7 * 1024**3,
                "usageBytes": live + 64 * 1048576,
                "blockBytes": live + 32 * 1048576,
                "allocationBytes": live,
                "allocationCount": 42,
                "blockCount": 4,
            }
        ],
    }


def _seal_process(pkg: Path, spec: dict, graph: dict, *, arm: str, phase: str,
                  warm_shadows_ms: float, warm_graph_ms: float,
                  cold_shadows_ms: float, cold_graph_ms: float,
                  hdr_hash: str = "h" * 64, static_dirty_warm: int = 0,
                  validation_messages: dict | list | None = None):
    pkg.mkdir(parents=True)
    run_dir = pkg / "run-1"
    run_dir.mkdir()
    case_spec = spec["cases"][0]
    frames_count = case_spec["frames"]
    warmup = case_spec["warmupFrames"]
    is_layered = arm == "B"
    atlas_bytes = 256 * 1048576 if is_layered else 128 * 1048576
    static_bytes = 128 * 1048576 if is_layered else 0
    live_mib = 520 if is_layered else 390
    frame_mib = 300 if is_layered else 172

    frames = []
    for f in range(frames_count):
        is_cold = f == 0
        s_ms = cold_shadows_ms if is_cold else warm_shadows_ms
        g_ms = cold_graph_ms if is_cold else warm_graph_ms
        row = {
            "frame": f,
            "warmup": f < warmup,
            "graphMs": g_ms,
            "cpuMs": 1.0,
            "timingEligible": f >= warmup,
            "memory": _make_memory(live_mib, frame_mib, peak_extra_mib=4 if is_cold else 0),
            "nodes": [
                {"name": "VBuffer", "type": "VisibilityBufferPass", "gpuMs": 1.2, "cpuMs": 0.2, "sections": []},
                {"name": "Shadows", "type": "VirtualShadowMapLightsPass", "gpuMs": s_ms, "cpuMs": 0.4, "sections": []},
                {"name": "Deferred", "type": "VisibilityBufferDeferredPass", "gpuMs": 1.8, "cpuMs": 0.3, "sections": []},
            ],
            "streaming": [],
        }
        if phase == "diagnostic":
            row["shadow"] = {
                "header": {"version": 1, "count": 4, "capacity": 8, "totalFaces": 9, "admittedCount": 4, "budgetDroppedCount": 0, "disabledCount": 0, "physicalPageBudget": 2048, "sceneIdentity": 1},
                "totals": [0] * 32,
                "resourceMemory": [atlas_bytes, 0, 16 * 1048576, 8 * 1048576, 9, 4096 if is_layered else 2048, 0, static_bytes],
                "cacheDiagnostics": {
                    "faces": [
                        {
                            "lightIndex": 0,
                            "face": 0,
                            "counters": {
                                "layered": 1 if is_layered else 0,
                                "reused": 0 if is_cold else 1,
                                "staticCasters": 1,
                                "dynamicCasters": 0 if is_cold else 1,
                                "staticDirtyFinePages": 64 if is_cold else (static_dirty_warm if is_layered else 0),
                                "staticDirtyCoarsePages": 1 if is_cold else 0,
                                "compositeDirtyFinePages": 64 if is_cold else 18,
                                "compositeDirtyCoarsePages": 1 if is_cold else 1,
                                "staticDecodedTriangles": 70808 if is_cold else 0,
                                "dynamicDecodedTriangles": 88264 if is_cold else (17456 if is_layered else 88264),
                                "staticOutputPrimitives": 70808 if is_cold else 0,
                                "dynamicOutputPrimitives": 88264 if is_cold else (17456 if is_layered else 88264),
                                "restoredPages": 0 if is_cold else (18 if is_layered else 0),
                                "staticReusedFinePages": 0 if is_cold else (46 if is_layered else 0),
                                "rasterWorkAvailable": 1 if is_layered else 0,
                            },
                        }
                    ]
                },
            }
        frames.append(row)

    captures = []
    if phase == "diagnostic":
        for cf in case_spec["captureFrames"]:
            captures.append({
                "frame": cf,
                "file": f"cap-{cf}.png",
                "rawSha256": "p" * 64,
                "depthSha256": "d" * 64,
                "shadowSha256": "s" * 64,
                "rawImages": {"Deferred.color": {"rawSha256": hdr_hash}},
            })

    report_json = {
        "protocol": "virtual-shadow-map-acceptance-v2",
        "status": "passed",
        "mode": spec["mode"],
        "validation": spec["validation"],
        "performanceEligible": phase != "diagnostic",
        "validationMessages": (
            validation_messages
            if validation_messages is not None
            else {"encoding": "metallic-validation-v1", "captureFailed": False, "count": 0, "messages": []}
        ),
        "cases": [
            {
                "id": case_spec["id"],
                "status": "passed",
                "noRayTracingAllocations": True,
                "noRayQueryOrRTAS": True,
                "gpuProfileDiagnostics": False,
                "cpuProfileDiagnostics": False,
                "resolvedGraph": graph,
                "frames": frames,
                "comparisons": [],
                "captures": captures,
            }
        ],
    }
    acceptance.save(run_dir / "VirtualShadowMapAcceptance.json", report_json)
    (run_dir / "Process.log").write_text("ok\n", encoding="utf-8")
    acceptance.save(pkg / "Cases.json", spec)
    acceptance.save(pkg / "Identity.json", {
        "commit": "0" * 40,
        "sources": {"src.cpp": "1" * 64},
        "binaries": {"MetallicRHITestsVSM.exe": "2" * 64},
    })
    acceptance.save(pkg / "Integrity.json", {
        "sourceAndInputsUnchanged": True,
        "binariesUnchanged": True,
        "requestedRuns": 1,
        "completedRuns": 1,
    })
    acceptance.save(pkg / "Manifest.json", {
        str(p.relative_to(pkg).as_posix()): acceptance.digest(p)
        for p in sorted(pkg.rglob("*")) if p.is_file()
    })


class CacheLayeringTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _build_package(self, name: str, phase: str, cases_root: Path, budget_path: Path,
                       *, warm_a=(8.0, 14.0), warm_b=(8.2, 14.3),
                       cold_a=(12.0, 18.0), cold_b=(15.0, 21.0),
                       diag_dir: Path | None = None, ref_dir: Path | None = None,
                       hdr_hash_b: str = "h" * 64, static_dirty_warm_b: int = 0,
                       start_offset_s: int = 10,
                       validation_messages_b: dict | list | None = None):
        subdir = "Diagnostic" if phase == "diagnostic" else "Timing"
        args = SimpleNamespace(
            phase=phase,
            cases_dir=cases_root / subdir,
            exe=self.root / "MetallicRHITestsVSM.exe",
            budget=budget_path,
            diagnostic=diag_dir,
            reference=ref_dir,
        )
        args.exe.write_bytes(b"exe")
        plan = cl.prepare_plan(args)
        pkg_root = self.root / name
        pkg_root.mkdir()
        acceptance.save(pkg_root / "Plan.json", plan)
        budget = acceptance.read(budget_path)
        base_time = datetime.datetime.fromisoformat(budget["created"]) + datetime.timedelta(seconds=start_offset_s)
        receipts = []
        for idx, entry in enumerate(plan["processes"]):
            arm = entry["arm"]
            spec = acceptance.read(Path(plan["inputs"][arm]["cases"]))
            graph = acceptance.read(Path(plan["inputs"][arm]["graph"]))
            w_s, w_g = warm_b if arm == "B" else warm_a
            c_s, c_g = cold_b if arm == "B" else cold_a
            jitter = 1.0 + 0.002 * ((idx % 4) - 1.5)
            _seal_process(
                pkg_root / entry["package"], spec, graph,
                arm=arm, phase=phase,
                warm_shadows_ms=w_s * jitter, warm_graph_ms=w_g * jitter,
                cold_shadows_ms=c_s * jitter, cold_graph_ms=c_g * jitter,
                hdr_hash=hdr_hash_b if arm == "B" else "h" * 64,
                static_dirty_warm=static_dirty_warm_b if arm == "B" else 0,
                validation_messages=validation_messages_b if arm == "B" else None,
            )
            started = base_time + datetime.timedelta(seconds=idx * 5)
            ended = started + datetime.timedelta(seconds=3)
            receipts.append({
                "index": entry["index"],
                "block": entry["block"],
                "arm": arm,
                "package": entry["package"],
                "started": started.isoformat(),
                "ended": ended.isoformat(),
                "status": "passed",
                "manifestSHA256": acceptance.digest(pkg_root / entry["package"] / "Manifest.json"),
            })
        acceptance.save(pkg_root / "Processes.json", receipts)
        return pkg_root

    def test_prepare_cases_generates_budget_and_p4_dynamic_workload(self):
        cases_dir = cl.prepare_cases(self.root / "Cases")
        budget = cl.verify_budget(acceptance.read(cases_dir / "Budget.json"))
        self.assertEqual(budget["discovery"]["blocks"], 3)
        self.assertEqual(budget["discovery"]["processes"], 12)
        self.assertEqual(budget["discovery"]["framesPerProcess"], 96)
        self.assertEqual(budget["discovery"]["warmupFrames"], 32)
        self.assertEqual(budget["sceneGeometry"]["moverNode"], "Calibration_Mesh")
        self.assertGreater(budget["sceneGeometry"]["staticTriangleShare"], 0.75)

        with self.assertRaisesRegex(ValueError, "Expected exactly one mesh node"):
            cl.prepare_cases(self.root / "BadMover", mover_name="NonExistentNode")
        with self.assertRaisesRegex(ValueError, ">=3 ABBA blocks"):
            cl.build_budget(discovery_blocks=2)
        with self.assertRaisesRegex(ValueError, ">=96 timing frames"):
            cl.build_budget(timing_frames=64)

    def test_diagnostic_verify_and_boundary_rejections(self):
        cases_dir = cl.prepare_cases(self.root / "Cases")
        budget_path = cases_dir / "Budget.json"
        diag = self._build_package("DiagOK", "diagnostic", cases_dir, budget_path)
        res = cl.verify(diag, budget_path=budget_path)
        self.assertEqual(res["status"], "diagnostic_passed")
        self.assertEqual(res["vsmResourceMemory"]["atlasMultiplier"], 2.0)
        self.assertEqual(res["vsmResourceMemory"]["atlasDeltaMiB"], 128.0)
        self.assertEqual(res["vsmResourceMemory"]["staticSubsetMiB"], 128.0)
        self.assertEqual(res["cacheDiagnosticsWarm"]["armB"]["staticDirtyFinePages"]["median"], 0.0)

        diag_hdr = self._build_package("DiagBadHDR", "diagnostic", cases_dir, budget_path, hdr_hash_b="x" * 64)
        with self.assertRaisesRegex(ValueError, "HDR mismatch"):
            cl.verify(diag_hdr, budget_path=budget_path)

        diag_dirty = self._build_package("DiagDirtyStatic", "diagnostic", cases_dir, budget_path, static_dirty_warm_b=5)
        with self.assertRaisesRegex(ValueError, "static dirty fine pages"):
            cl.verify(diag_dirty, budget_path=budget_path)

    def test_budget_timestamp_must_precede_first_process(self):
        cases_dir = cl.prepare_cases(self.root / "Cases")
        budget_path = cases_dir / "Budget.json"
        diag = self._build_package("DiagLateBudget", "diagnostic", cases_dir, budget_path, start_offset_s=-60)
        with self.assertRaisesRegex(ValueError, "BEFORE the first GPU process"):
            cl.verify(diag, budget_path=budget_path)

    def test_discovery_stopping_rule_and_memory_pairing_report(self):
        cases_dir = cl.prepare_cases(self.root / "Cases")
        budget_path = cases_dir / "Budget.json"
        diag = self._build_package("Diag", "diagnostic", cases_dir, budget_path)

        # Case 1: Non-promising discovery -> MUST stop strictly and forbid confirmation!
        disc_bad = self._build_package(
            "DiscBad", "discovery", cases_dir, budget_path,
            warm_a=(8.0, 14.0), warm_b=(8.2, 14.3),
            cold_a=(12.0, 18.0), cold_b=(15.0, 21.0),
            diag_dir=diag, start_offset_s=30,
        )
        res_bad = cl.verify(disc_bad, budget_path=budget_path, diagnostic=diag)
        self.assertEqual(res_bad["decision"]["nextAction"], "stop_archive_not_promising")
        self.assertLess(res_bad["warmGains"]["shadowsMs"]["estimate"], 0.0)
        self.assertLess(res_bad["coldGains"]["shadowsMs"]["estimate"], -0.15)
        self.assertEqual(res_bad["memoryPairing"]["diagnosticVsmResourceMemory"]["atlasDeltaMiB"], 128.0)
        self.assertEqual(res_bad["memoryPairing"]["deviceMemoryBudgetTiming"]["liveAllocationBytes"]["warmDeltaMiB"], 130.0)

        with self.assertRaisesRegex(ValueError, "Stopping rule forbids confirmation"):
            cl.prepare_plan(SimpleNamespace(
                phase="confirmation",
                cases_dir=cases_dir / "Timing",
                exe=self.root / "MetallicRHITestsVSM.exe",
                budget=budget_path,
                diagnostic=diag,
                reference=disc_bad,
            ))

        # Case 2: Promising discovery -> permits confirmation -> adopt when confirmed!
        disc_good = self._build_package(
            "DiscGood", "discovery", cases_dir, budget_path,
            warm_a=(10.0, 16.0), warm_b=(8.0, 14.0),
            cold_a=(12.0, 18.0), cold_b=(13.0, 19.0),
            diag_dir=diag, start_offset_s=120,
        )
        res_good = cl.verify(disc_good, budget_path=budget_path, diagnostic=diag)
        self.assertEqual(res_good["decision"]["nextAction"], "run_confirmation")

        conf_good = self._build_package(
            "ConfGood", "confirmation", cases_dir, budget_path,
            warm_a=(10.0, 16.0), warm_b=(8.0, 14.0),
            cold_a=(12.0, 18.0), cold_b=(13.0, 19.0),
            diag_dir=diag, ref_dir=disc_good, start_offset_s=240,
        )
        res_conf = cl.verify(conf_good, budget_path=budget_path, diagnostic=diag, reference=disc_good)
        self.assertEqual(res_conf["decision"]["nextAction"], "adopt_with_memory_amortization")

        # Report protects source and emits all artifacts outside source.
        with self.assertRaisesRegex(ValueError, "outside SOURCE"):
            cl.report(disc_bad, disc_bad / "Report", budget_path=budget_path, diagnostic=diag)
        before = acceptance.digest(disc_bad / "Processes.json")
        rep_dir = self.root / "ReportOut"
        cl.report(disc_bad, rep_dir, budget_path=budget_path, diagnostic=diag)
        for name in ("Summary.json", "MemoryPairing.json", "ProcessMedians.csv", "Report.md"):
            self.assertTrue((rep_dir / name).is_file(), name)
        self.assertEqual(before, acceptance.digest(disc_bad / "Processes.json"))

    def test_rejects_overlapping_processes_and_identity_drift(self):
        cases_dir = cl.prepare_cases(self.root / "Cases")
        budget_path = cases_dir / "Budget.json"
        diag = self._build_package("DiagOverlap", "diagnostic", cases_dir, budget_path)
        receipts = acceptance.read(diag / "Processes.json")
        receipts[1]["started"] = receipts[0]["started"]
        acceptance.save(diag / "Processes.json", receipts)
        with self.assertRaisesRegex(ValueError, "overlapped"):
            cl.verify(diag, budget_path=budget_path)

    def test_validation_messages_metallic_validation_v1_contract(self):
        cases_dir = cl.prepare_cases(self.root / "Cases")
        budget_path = cases_dir / "Budget.json"

        bad_cases = [
            ("CaptureFailed", {"encoding": "metallic-validation-v1", "captureFailed": True, "count": 0, "messages": []}, "validation receipt failed"),
            ("NonzeroCount", {"encoding": "metallic-validation-v1", "captureFailed": False, "count": 1, "messages": []}, "validation receipt failed"),
            ("NonemptyMessages", {"encoding": "metallic-validation-v1", "captureFailed": False, "count": 1, "messages": ["VUID-test"]}, "validation receipt failed"),
            ("WrongEncoding", {"encoding": "unknown-v0", "captureFailed": False, "count": 0, "messages": []}, "Unsupported validationMessages encoding"),
            ("LegacyList", [], "Expected metallic-validation-v1 dict"),
        ]
        for suffix, receipt, pattern in bad_cases:
            with self.subTest(case=suffix):
                pkg = self._build_package(
                    f"DiagVal{suffix}", "diagnostic", cases_dir, budget_path,
                    validation_messages_b=receipt,
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    cl.verify(pkg, budget_path=budget_path)


if __name__ == "__main__":
    unittest.main()
