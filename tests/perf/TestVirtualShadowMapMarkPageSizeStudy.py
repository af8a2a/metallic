"""Offline unit tests for Tools/Perf/VirtualShadowMapMarkPageSizeStudy.py (Issue #15)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/Perf"))

import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapBitset as bitset
import VirtualShadowMapMarkPageSizeStudy as study


def make_shader_log(arm: str, mode: str, *, page_shift: int = 7, break_proj: bool = False, same_mark: bool = False) -> str:
    work = "true" if mode == "diagnostic" else "false"
    mark_sha = ("a" if arm == "A" or same_mark else "b") * 64
    proj_sha = ("e" if (break_proj and arm == "B") else "5") * 64
    mark_shift = page_shift if arm == "B" else -1
    entries = [
        ("vsmMarkMain", mark_sha, mark_shift, -1, True, False, True, False, False, 6),
        ("vsmBuildMain", "3" * 64, -1, -1, False, True, False, False, True, 12),
        ("vsmProjectMain", proj_sha, -1, page_shift, False, False, False, True, False, 12),
        ("vsmRasterMeshMain", "6" * 64, -1, -1, False, False, False, False, False, 12),
        ("vsmDepthFragmentMain", "7" * 64, -1, -1, False, False, False, False, False, 12),
    ]
    lines = []
    for name, sha, mshift, pshift, dmark, dbuild, mrays, dproj, dglod, levels in entries:
        lines.append(
            f"[info] [VSMShader] entry={name} spirvSHA256={sha} optimizeMark=true clusterCull=true "
            f"clusterPageBitset=true work={work} markSamples=false lightType=0 trianglePageBitset=true "
            f"projectionStatistics=false directionalBuild={str(dbuild).lower()} compactBuild=false "
            f"directionalMark={str(dmark).lower()} refinedReceiver=false markCacheLevels={levels} "
            f"markRayPages={str(mrays).lower()} directionalProjection={str(dproj).lower()} "
            f"markPageShift={mshift} projectionPageShift={pshift} "
            f"adaptiveRayCount={str(name == 'vsmProjectMain').lower()} dirtyPageHierarchy=false "
            f"receiverMask=false aggregateReceiverMask=false directBuildGroupLOD={str(dglod).lower()} "
            f"streamCandidateCache=false"
        )
    lines.append(f"[info] [VSMMappingShader] entry=vsmProjectMain propagatedMapping=true spirvSHA256={proj_sha}")
    lines.append(f"[info] [VSMMappingShader] entry=vsmPropagateMappingMain propagatedMapping=true spirvSHA256={'f' * 64}")
    return "\n".join(lines) + "\n"


def make_frame(frame_id: int, warmup: bool, *, mode: str, mark_ms: float,
               proj_prepare: float, proj_dispatch: float, proj_publish: float,
               mark_page_requests: int = 100) -> dict:
    mark_dispatch = mark_ms * 0.90
    mark_publish = mark_ms * 0.10
    proj_ms = proj_prepare + proj_dispatch + proj_publish + 0.001
    reset_ms = 0.02
    alloc_ms = 0.06
    build_ms = 0.14
    raster_ms = 0.05
    shadows_ms = reset_ms + mark_ms + alloc_ms + build_ms + raster_ms + proj_ms + 0.01
    graph_ms = shadows_ms + 2.50
    sections = [
        {"name": "VSM reset", "parent": 0xffffffff, "gpuMs": reset_ms},
        {"name": "VSM mark", "parent": 0xffffffff, "gpuMs": mark_ms},
        {"name": "VSM mark dispatch", "parent": 1, "gpuMs": mark_dispatch},
        {"name": "VSM mark publish", "parent": 1, "gpuMs": mark_publish},
        {"name": "VSM allocator", "parent": 0xffffffff, "gpuMs": alloc_ms},
        {"name": "VSM build", "parent": 0xffffffff, "gpuMs": build_ms},
        {"name": "VSM raster", "parent": 0xffffffff, "gpuMs": raster_ms},
        {"name": "VSM projection", "parent": 0xffffffff, "gpuMs": proj_ms},
        {"name": "VSM projection prepare", "parent": 7, "gpuMs": proj_prepare},
        {"name": "VSM projection dispatch", "parent": 7, "gpuMs": proj_dispatch},
        {"name": "VSM projection publish", "parent": 7, "gpuMs": proj_publish},
    ]
    frame = {
        "frame": frame_id,
        "warmup": warmup,
        "graphMs": graph_ms,
        "profilingOverflow": False,
        "nodes": [{"name": "Shadows", "type": "VirtualShadowMapLightsPass", "gpuMs": shadows_ms, "sections": sections}],
        "memory": {
            "liveAllocationBytes": 1024,
            "rayTracingAllocationBytes": 0,
            "clasAllocationBytes": 0,
            "domains": {
                "RayTracing": {"peakAllocationBytes": 0},
                "CLAS": {"peakAllocationBytes": 0},
            },
        },
    }
    if mode == "diagnostic":
        frame["shadow"] = {
            "totals": [10] * 32,
            "gpuBuildDiagnostics": {"version": 7, "enabled": True, "totals": {"clusterGroups": 50}},
            "gpuWork": {
                "version": 7,
                "enabled": True,
                "totals": {
                    "markReceiverDispatches": 1000,
                    "markSamplePositions": 2000,
                    "markLevelTests": 4000,
                    "markPageRequests": mark_page_requests,
                    "markReceiverMaskAtomicOrs": 0,
                    "projectionReceivers": 1000,
                    "projectionRays": 2000,
                    "projectionAtlasLoads": 8000,
                    "projectionPageTableLoads": 0,
                    "projectionMappingLoads": 8000,
                    "projectionMappedAncestors": 0,
                    "projectionMappingSlowPaths": 0,
                },
            },
        }
    return frame


def seal_dir(directory: Path, *, posix: bool = True) -> None:
    manifest = {
        (str(p.relative_to(directory)).replace("\\", "/") if posix else str(p.relative_to(directory))): acceptance.digest(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "Manifest.json"
    }
    acceptance.save(directory / "Manifest.json", manifest)


class VirtualShadowMapMarkPageSizeStudyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _build_synthetic_study(self, phase: str, workload: str, *, proj_prepare_b: float = 0.05,
                               proj_dispatch_b: float = 1.00, proj_publish_b: float = 0.02,
                               break_proj_sha: bool = False, same_mark_sha: bool = False,
                               bad_diag_shadow: bool = False) -> Path:
        cases_dir = self.root / f"cases-{phase}-{workload}"
        if not cases_dir.exists():
            study.prepare_cases(cases_dir, workloads=(workload,), blocks=3)
        mode = "diagnostic" if phase == "diagnostic" else "timing"
        prefix = "Diagnostic" if phase == "diagnostic" else "Timing"
        cases_path = cases_dir / f"{prefix}-{workload}Cases.json"
        spec = acceptance.read(cases_path)
        graph = acceptance.read(cases_dir / spec["cases"][0]["graph"])

        pkg_root = self.root / f"study-{phase}-{workload}-{proj_prepare_b}-{proj_dispatch_b}-{break_proj_sha}-{same_mark_sha}"
        pkg_root.mkdir(parents=True)
        exe_a = self.root / "ref.exe"
        exe_b = self.root / "prod.exe"
        exe_a.write_bytes(b"ref-binary-v1")
        exe_b.write_bytes(b"prod-binary-v1")
        sha_a = acceptance.digest(exe_a)
        sha_b = acceptance.digest(exe_b)

        entries = study.schedule(phase, blocks=3)
        plan = {
            "protocol": study.PROTOCOL,
            "phase": phase,
            "mode": mode,
            "workload": workload,
            "createdUtc": "2026-12-15T00:00:00+00:00",
            "blocks": 0 if phase == "diagnostic" else 3,
            "timeoutSeconds": 600,
            "casesPath": str(cases_path),
            "casesSHA256": acceptance.digest(cases_path),
            "graphPath": str(cases_dir / spec["cases"][0]["graph"]),
            "graphSHA256": acceptance.digest(cases_dir / spec["cases"][0]["graph"]),
            "exeA": str(exe_a),
            "exeASHA256": sha_a,
            "exeB": str(exe_b),
            "exeBSHA256": sha_b,
            "processes": entries,
        }
        acceptance.save(pkg_root / "Plan.json", plan)

        completed = []
        block_noise = (-0.003, 0.003, 0.0)
        for entry in entries:
            arm = entry["arm"]
            blk = entry["block"] or 0
            jitter = block_noise[blk % len(block_noise)] * (1.0 if arm == "B" else -0.5)
            child = pkg_root / entry["package"]
            run_dir = child / "run-1"
            run_dir.mkdir(parents=True)
            acceptance.save(child / "Cases.json", spec)
            acceptance.save(child / "Integrity.json", {
                "sourceAndInputsUnchanged": True,
                "binariesUnchanged": True,
                "requestedRuns": 1,
                "completedRuns": 1,
            })
            acceptance.save(child / "Processes.json", [{"exitCode": 0, "timedOut": False, "captureValid": True}])
            (run_dir / "Process.log").write_text(
                make_shader_log(arm, mode, break_proj=break_proj_sha, same_mark=same_mark_sha),
                encoding="utf-8",
            )
            frame_count = spec["frames"]
            warmup = spec["warmupFrames"]
            frames = []
            for fid in range(frame_count):
                mark_ms = (1.30 if arm == "A" else 1.05) + jitter
                p_prep = (0.05 if arm == "A" else proj_prepare_b) + jitter * 0.1
                p_disp = (1.00 if arm == "A" else proj_dispatch_b) + jitter
                p_pub = (0.02 if arm == "A" else proj_publish_b) + jitter * 0.05
                frames.append(make_frame(
                    fid, fid < warmup, mode=mode, mark_ms=mark_ms,
                    proj_prepare=p_prep, proj_dispatch=p_disp, proj_publish=p_pub,
                    mark_page_requests=100 if arm == "A" else 102,
                ))
            captures = []
            if mode == "diagnostic":
                for fid in (16, 32, 63):
                    sh_sha = ("9" if (bad_diag_shadow and arm == "B" and fid == 63) else "4") * 64
                    captures.append({
                        "frame": fid,
                        "file": f"{workload}-{fid}.png",
                        "rawSha256": "1" * 64,
                        "depthSha256": "2" * 64,
                        "shadowSha256": sh_sha,
                        "linearHDR": {"rawSha256": "3" * 64, "nonfiniteComponents": 0, "format": "RGBA16Sfloat",
                                      "width": 16, "height": 16, "components": 1024},
                        "rawImages": {"Shadows.shadows": {"rawSha256": sh_sha}},
                    })
            report_json = {
                "protocol": "virtual-shadow-map-acceptance-v2",
                "status": "passed",
                "mode": mode,
                "validation": mode == "diagnostic",
                "performanceEligible": mode == "timing",
                "cases": [{
                    "id": workload,
                    "status": "passed",
                    "noRayTracingAllocations": True,
                    "noRayQueryOrRTAS": True,
                    "resolvedGraph": copy.deepcopy(graph),
                    "comparisons": [],
                    "captures": captures,
                    "frames": frames,
                }],
            }
            acceptance.save(run_dir / "VirtualShadowMapAcceptance.json", report_json)
            seal_dir(child, posix=False)
            completed.append({
                **entry,
                "exe": str(exe_a if arm == "A" else exe_b),
                "exeSHA256": sha_a if arm == "A" else sha_b,
                "manifestSHA256": acceptance.digest(child / "Manifest.json"),
            })
        acceptance.save(pkg_root / "Processes.json", completed)
        seal_dir(pkg_root)
        return pkg_root

    def test_prepare_cases_builds_clean_sponza_and_low_mark_manifests(self):
        out = self.root / "prepared"
        budget = study.prepare_cases(out, workloads=("Sponza", "SponzaLowMark"), blocks=3)
        self.assertEqual(budget["protocol"], study.PROTOCOL)
        self.assertEqual(budget["blocks"], 3)
        self.assertEqual(set(budget["workloads"]), {"Sponza", "SponzaLowMark"})
        self.assertEqual(budget["workloads"]["Sponza"]["width"], 1920)
        self.assertEqual(budget["workloads"]["Sponza"]["height"], 1080)
        self.assertEqual(budget["workloads"]["SponzaLowMark"]["width"], 768)
        self.assertEqual(budget["workloads"]["SponzaLowMark"]["height"], 512)
        self.assertEqual(budget["workloads"]["SponzaLowMark"]["smrtRayCount"], 1)
        self.assertEqual(budget["workloads"]["SponzaLowMark"]["smrtSamplesPerRay"], 4)

        for name in ("Sponza", "SponzaLowMark"):
            graph = acceptance.read(out / f"{name}.json")
            bitset.reject_retired_properties(graph)
            self.assertTrue(all("properties" in node for node in graph["nodes"]))
            timing = acceptance.read(out / f"Timing-{name}Cases.json")
            diag = acceptance.read(out / f"Diagnostic-{name}Cases.json")
            self.assertEqual(timing["mode"], "timing")
            self.assertEqual(timing["frames"], 96)
            self.assertEqual(timing["warmupFrames"], 32)
            self.assertFalse(timing["validation"])
            self.assertEqual(timing["cases"][0]["shadowProperties"], {"benchmarkGPUProfile": True})
            self.assertEqual(timing["cases"][0]["freezeStreamingFrame"], 16)
            self.assertEqual(timing["cases"][0]["events"][0], {"frame": 16, "cameraCut": True, "forceShadowRedraw": True})
            self.assertEqual(diag["mode"], "diagnostic")
            self.assertEqual(diag["frames"], 64)
            self.assertTrue(diag["validation"])
            self.assertTrue(diag["cases"][0]["shadowWorkDiagnostics"])
            self.assertEqual(diag["cases"][0]["captureFrames"], [16, 32, 63])

    def test_report_extracts_projection_substages_and_classifies_no_regression(self):
        diag_pkg = self._build_synthetic_study("diagnostic", "Sponza")
        timing_pkg = self._build_synthetic_study("timing", "Sponza")
        report_dir = self.root / "report-clean"
        summary = study.generate_report(timing_pkg, report_dir, diagnostic=diag_pkg)

        self.assertEqual(summary["attribution"]["verdict"], "no_projection_regression_within_noise")
        self.assertFalse(summary["attribution"]["projectionRegressed"])
        self.assertTrue(summary["attribution"]["netGraphMeetsMinus2PctFloor"])
        self.assertTrue(summary["shaderAudit"]["markChanged"])
        self.assertTrue(summary["shaderAudit"]["projectionIdentical"])
        self.assertEqual(summary["shaderAudit"]["armAMarkPageShift"], -1)
        self.assertEqual(summary["shaderAudit"]["armBMarkPageShift"], 7)
        self.assertEqual(summary["shaderAudit"]["projectionPageShift"], 7)
        self.assertEqual(summary["defaultSwitches"]["demandBudget"]["state"], "on")
        self.assertEqual(summary["defaultSwitches"]["adaptiveRayCount"]["state"], "on")
        self.assertEqual(summary["defaultSwitches"]["propagatedMapping"]["state"], "on")
        self.assertEqual(summary["defaultSwitches"]["hashCoverage"]["markPageDedupLdsHash"], "on")
        self.assertEqual(summary["defaultSwitches"]["hashCoverage"]["layeredReceiverMaskHash"], "off")
        self.assertTrue(summary["diagnostic"]["equivalence"]["verified"])
        self.assertEqual(summary["diagnostic"]["equivalence"]["schedulingDependentCounterDeltas"]["markPageRequests"]["maxAbsDelta"], 2)
        self.assertGreater(summary["metrics"]["markMs"]["logRatioGain"]["estimate"], 0.15)
        for key in ("projectionMs", "projectionPrepareMs", "projectionDispatchMs", "projectionPublishMs"):
            self.assertIn(key, summary["metrics"])
            self.assertIsNotNone(summary["metrics"][key]["logRatioGain"])
        self.assertTrue((report_dir / "Summary.json").is_file())
        self.assertTrue((report_dir / "Report.md").is_file())
        self.assertTrue((report_dir / "ProcessMedians.csv").is_file())

    def test_report_detects_projection_prepare_sync_regression(self):
        timing_pkg = self._build_synthetic_study(
            "timing", "Sponza", proj_prepare_b=0.45, proj_dispatch_b=1.00, proj_publish_b=0.02,
        )
        summary = study.generate_report(timing_pkg, self.root / "report-regressed")
        self.assertEqual(summary["attribution"]["verdict"], "projection_regression_present")
        self.assertTrue(summary["attribution"]["projectionRegressed"])
        self.assertEqual(summary["attribution"]["dominantProjectionSubstage"], "prepare")
        self.assertAlmostEqual(summary["attribution"]["projectionSubstageMeanBlockDeltaMs"]["prepare"], 0.40, places=3)
        self.assertAlmostEqual(summary["attribution"]["projectionSubstageMeanBlockDeltaMs"]["dispatch"], 0.0, places=3)

    def test_shader_invariance_rejects_projection_change_or_unchanged_mark(self):
        bad_proj = self._build_synthetic_study("timing", "Sponza", break_proj_sha=True)
        with self.assertRaisesRegex(ValueError, "Non-Mark shader vsmProjectMain SPIR-V SHA-256 changed"):
            study.generate_report(bad_proj, self.root / "rep-bad-proj")

        same_mark = self._build_synthetic_study("timing", "Sponza", same_mark_sha=True)
        with self.assertRaisesRegex(ValueError, "vsmMarkMain SPIR-V SHA-256 did NOT change"):
            study.generate_report(same_mark, self.root / "rep-same-mark")

    def test_diagnostic_equivalence_rejects_shadow_mismatch(self):
        bad_diag = self._build_synthetic_study("diagnostic", "Sponza", bad_diag_shadow=True)
        with self.assertRaisesRegex(ValueError, "shadowSha256 mismatch"):
            study.generate_report(bad_diag, self.root / "rep-bad-diag")

    def test_extract_frame_metrics_rejects_missing_or_exceeding_projection_substages(self):
        frame = make_frame(32, False, mode="timing", mark_ms=1.1, proj_prepare=0.05, proj_dispatch=1.0, proj_publish=0.02)
        extracted = study.extract_frame_metrics(frame)
        self.assertAlmostEqual(extracted["projectionPrepareMs"], 0.05)
        self.assertAlmostEqual(extracted["projectionDispatchMs"], 1.00)
        self.assertAlmostEqual(extracted["projectionPublishMs"], 0.02)

        bad_missing = copy.deepcopy(frame)
        bad_missing["nodes"][0]["sections"].pop()  # drop VSM projection publish
        with self.assertRaisesRegex(ValueError, "missing detailed children"):
            study.extract_frame_metrics(bad_missing)

        bad_sum = copy.deepcopy(frame)
        bad_sum["nodes"][0]["sections"][8]["gpuMs"] = 5.0  # prepare > parent
        with self.assertRaisesRegex(ValueError, "exceed parent"):
            study.extract_frame_metrics(bad_sum)

    def test_run_phase_rejects_identical_binaries_and_fewer_than_three_blocks(self):
        cases_dir = self.root / "cases-guard"
        study.prepare_cases(cases_dir, workloads=("Sponza",), blocks=3)
        exe = self.root / "same.exe"
        exe.write_bytes(b"identical")
        args = study.argparse.Namespace(
            phase="timing", workload="Sponza", cases_dir=cases_dir,
            exe_a=exe, exe_b=exe, output=self.root / "out-dup", blocks=3, timeout=600,
        )
        with self.assertRaisesRegex(ValueError, "identical SHA-256"):
            study.run_phase(args)

        with self.assertRaisesRegex(ValueError, ">=3 ABBA blocks"):
            study.schedule("timing", blocks=2)


if __name__ == "__main__":
    unittest.main()
