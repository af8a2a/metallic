"""Synthetic unit tests for VirtualShadowMapPropagatedMapping.py (no GPU or renderer launched)."""
from __future__ import annotations

import copy
import datetime
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/Perf"))

import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapBitset as bitset
import VirtualShadowMapGPUProfile as profile
import VirtualShadowMapPropagatedMapping as pm


SHA_A_EXE = "1" * 64
SHA_B_EXE = "2" * 64
SHA_SRC = "3" * 64
SHA_SHADER_A = "a" * 64
SHA_SHADER_B = "b" * 64


def _seal(directory: Path) -> None:
    acceptance.save(
        directory / "Manifest.json",
        {
            str(p.relative_to(directory)): acceptance.digest(p)
            for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name != "Manifest.json"
        },
    )


def _sample_graph(phase: str = "timing", retired_key: str | None = None) -> dict:
    is_diag = phase == "diagnostic"
    is_attr = phase == "attribution"
    props = {
        "enabled": True,
        "pageSize": 128,
        "virtualPagesPerAxis": 128,
        "clipmapCount": 6,
        "physicalPageBudget": 2048,
        "filter": "smrt",
        "compactOutputs": True,
        "debugOutput": False,
        "benchmarkGPUProfile": True,
        "benchmarkCPUProfile": False,
        "benchmarkGPUWork": is_diag,
        "benchmarkBuildSubstages": is_diag or is_attr,
    }
    if retired_key is not None:
        props[retired_key] = True
    return {
        "name": "SyntheticVSM",
        "version": 1,
        "nodes": [
            {"id": 1, "name": "VBuffer", "type": "VisibilityBufferPass", "properties": {"path": "Asset/Sponza/glTF/Sponza.gltf"}},
            {"id": 2, "name": "Shadows", "type": "VirtualShadowMapLightsPass", "properties": props},
            {"id": 3, "name": "Deferred", "type": "VisibilityBufferDeferredPass", "properties": {"outputLinear": True}},
            {"id": 4, "name": "FinalBlit", "type": "FinalBlitPass", "properties": {}},
        ],
        "edges": [],
        "outputs": ["FinalBlit.color"],
    }


def _sample_spec(phase: str, scene: str = "Sponza", graph_name: str = "graph.json") -> dict:
    is_diag = phase == "diagnostic"
    is_attr = phase == "attribution"
    case = {
        "id": scene,
        "graph": graph_name,
        "scene": "Asset/Sponza/glTF/Sponza.gltf",
        "comparisonStartFrame": pm.COMPARISON_START_FRAME,
        "freezeStreamingFrame": pm.COMPARISON_START_FRAME,
        "events": [{"frame": pm.COMPARISON_START_FRAME, "cameraCut": True}],
        "temporalJitter": False,
        "synchronizationValidation": is_diag,
        "shadowWorkDiagnostics": is_diag,
    }
    if is_diag:
        case["captureFrames"] = list(pm.CAPTURE_FRAMES)
    return {
        "version": 1,
        "mode": "diagnostic" if is_diag else "timing",
        "validation": is_diag,
        "frames": pm.DIAGNOSTIC_FRAMES if is_diag else pm.TIMING_FRAMES,
        "warmupFrames": pm.WARMUP_FRAMES,
        "cases": [case],
    }


def _make_frame(index: int, phase: str, arm: str, scene: str, scale: float = 1.0) -> dict:
    is_mixed = scene == "Mixed"
    faces = 9 if is_mixed else 1
    proj_ms = (0.85 if arm == "B" else 1.00) * scale
    build_base = 0.20 * scale
    prop_ms = 0.03 * scale if arm == "B" else 0.0
    build_ms = build_base + prop_ms
    shadows_ms = 0.40 * scale + build_ms + proj_ms
    graph_ms = 2.00 * scale + shadows_ms

    sections = [{"name": "VSM page demand, cache and raster", "parent": profile.ROOT_PARENT, "cpuOnly": False, "gpuMs": shadows_ms}]
    for _ in range(faces):
        for stage, val in (("reset", 0.02 * scale), ("mark", 0.15 * scale), ("allocator", 0.03 * scale)):
            sections.append({"name": f"VSM {stage}", "parent": 0, "cpuOnly": False, "gpuMs": val / faces})
    build_idx = len(sections)
    sections.append({"name": "VSM build", "parent": 0, "cpuOnly": False, "gpuMs": build_ms})
    if phase in ("diagnostic", "attribution"):
        sections.append({"name": "VSM build direct", "parent": build_idx, "cpuOnly": False, "gpuMs": 0.08 * scale})
        sections.append({"name": "VSM build finalize sync", "parent": build_idx, "cpuOnly": False, "gpuMs": 0.02 * scale})
        fin_idx = len(sections)
        fin_ms = 0.07 * scale + prop_ms
        sections.append({"name": "VSM build finalize", "parent": build_idx, "cpuOnly": False, "gpuMs": fin_ms})
        if arm == "B":
            sections.append({"name": "VSM propagate mappings", "parent": fin_idx, "cpuOnly": False, "gpuMs": prop_ms})
        sections.append({"name": "VSM build finalize publish", "parent": build_idx, "cpuOnly": False, "gpuMs": 0.03 * scale})
    elif arm == "B":
        sections.append({"name": "VSM propagate mappings", "parent": build_idx, "cpuOnly": False, "gpuMs": prop_ms})
    sections.append({"name": "VSM raster", "parent": 0, "cpuOnly": False, "gpuMs": 0.10 * scale})
    if not is_mixed:
        sections.append({"name": "VSM projection", "parent": 0, "cpuOnly": False, "gpuMs": proj_ms})
    else:
        sections.append({"name": "VSM one-pass projection", "parent": 0, "cpuOnly": False, "gpuMs": proj_ms})

    frame = {
        "frame": index,
        "warmup": index < pm.WARMUP_FRAMES,
        "graphMs": graph_ms,
        "profilingOverflow": False,
        "nodes": [{"name": "Shadows", "type": "VirtualShadowMapLightsPass", "gpuMs": shadows_ms, "sections": sections}],
        "memory": {
            "rayTracingAllocationBytes": 0,
            "clasAllocationBytes": 0,
            "domains": {
                "RayTracing": {"peakAllocationBytes": 0},
                "CLAS": {"peakAllocationBytes": 0},
            },
        },
        "streaming": [],
    }
    if phase == "diagnostic":
        lights = (
            [
                {"kind": 0, "faceCount": 1},
                {"kind": 0, "faceCount": 1},
                {"kind": 1, "faceCount": 1},
                {"kind": 2, "faceCount": 6},
            ]
            if is_mixed
            else [{"kind": 0, "faceCount": 1}]
        )
        face_entries = []
        build_entries = []
        stats_rows = []
        for l_idx, l_meta in enumerate(lights):
            for f in range(l_meta["faceCount"]):
                slot = l_idx * 6 + f
                while len(stats_rows) <= slot:
                    stats_rows.append([0] * 32)
                stats_rows[slot][6] = 1000
                stats_rows[slot][11] = 6
        work_names = profile.WORK_COUNTERS_BY_VERSION[7]
        build_names = profile.BUILD_COUNTERS_BY_VERSION[7]
        for slot in range(len(stats_rows)):
            l_idx, f = divmod(slot, 6)
            active = stats_rows[slot][11] != 0
            w = {name: (10 if active else 0) for name in work_names}
            if arm == "A":
                w["projectionPageTableLoads"] = 500 if active else 0
                w["projectionMappingLoads"] = 0
                w["projectionMappedAncestors"] = 0
                w["projectionMappingSlowPaths"] = 0
            else:
                w["projectionPageTableLoads"] = 40 if active else 0
                w["projectionMappingLoads"] = 500 if active else 0
                w["projectionMappedAncestors"] = 120 if active else 0
                w["projectionMappingSlowPaths"] = 5 if active else 0
            face_entries.append({"lightIndex": l_idx, "face": f, "counters": w})
            b = {name: (4 if active else 0) for name in build_names}
            build_entries.append({"lightIndex": l_idx, "face": f, "counters": b})
        totals = [sum(row[i] for row in stats_rows) for i in range(32)]
        frame["shadow"] = {
            "lights": lights,
            "statistics": stats_rows,
            "totals": totals,
            "gpuWork": {
                "version": 7,
                "enabled": True,
                "faces": face_entries,
                "totals": {name: sum(e["counters"][name] for e in face_entries) for name in work_names},
            },
            "gpuBuildDiagnostics": {
                "version": 7,
                "enabled": True,
                "faces": build_entries,
                "totals": {name: sum(e["counters"][name] for e in build_entries) for name in build_names},
            },
        }
    return frame


def _build_batch(root: Path, phase: str, scene: str = "Sponza", blocks: int = 2,
                 mutate_case=None, mutate_log=None) -> Path:
    batch = root / f"batch-{scene}-{phase}"
    batch.mkdir(parents=True)
    graph = _sample_graph(phase)
    spec = _sample_spec(phase, scene=scene)
    inputs_dir = root / f"inputs-{scene}-{phase}"
    inputs_dir.mkdir(exist_ok=True)
    graph_path = inputs_dir / "graph.json"
    cases_path = inputs_dir / f"{scene}-{phase}.json"
    acceptance.save(graph_path, graph)
    acceptance.save(cases_path, spec)

    ref_exe = root / "ref.exe"
    prod_exe = root / "prod.exe"
    ref_exe.write_bytes(b"REF-BIN")
    prod_exe.write_bytes(b"PROD-BIN")
    ref_sha = acceptance.digest(ref_exe)
    prod_sha = acceptance.digest(prod_exe)

    sched = pm.schedule(phase, 0 if phase == "diagnostic" else blocks)
    workload = pm.validate_no_override_case(spec, graph, phase)
    plan = {
        "protocol": pm.PROTOCOL,
        "phase": phase,
        "scene": scene,
        "mode": "diagnostic" if phase == "diagnostic" else "timing",
        "created": "2026-12-14T12:00:00+00:00",
        "policy": copy.deepcopy(pm.POLICY),
        "blocks": 0 if phase == "diagnostic" else blocks,
        "timeoutSeconds": 600,
        "runsPerPackage": 1,
        "comparisonStartFrame": pm.COMPARISON_START_FRAME,
        "binaries": {
            "A": {"role": "reference", "exe": str(ref_exe), "sha256": ref_sha},
            "B": {"role": "production", "exe": str(prod_exe), "sha256": prod_sha},
        },
        "input": {
            "cases": str(cases_path),
            "casesSHA256": acceptance.digest(cases_path),
            "graph": str(graph_path),
            "graphSHA256": acceptance.digest(graph_path),
        },
        "processes": sched,
        "toolHashes": {},
        "workload": workload,
    }
    acceptance.save(batch / "Plan.json", plan)

    receipts = []
    t0 = datetime.datetime(2026, 12, 14, 12, 0, 0, tzinfo=datetime.timezone.utc)
    frame_count = pm.DIAGNOSTIC_FRAMES if phase == "diagnostic" else pm.TIMING_FRAMES
    for idx, item in enumerate(sched):
        arm = item["arm"]
        pkg = batch / item["package"]
        run_dir = pkg / "run-1"
        run_dir.mkdir(parents=True)
        scale = 1.0 + 0.01 * (item["block"] or 0)
        frames = [_make_frame(f, phase, arm, scene, scale=scale) for f in range(frame_count)]
        captures = []
        if phase == "diagnostic":
            for f in pm.CAPTURE_FRAMES:
                captures.append(
                    {
                        "frame": f,
                        "file": f"{scene}-{f}.png",
                        "rawSha256": f"{f:064x}",
                        "depthSha256": f"{(f + 100):064x}",
                        "shadowSha256": f"{(f + 200):064x}",
                        "linearHDR": {
                            "output": "Deferred.color",
                            "format": "RGBA16Sfloat",
                            "width": 768,
                            "height": 512,
                            "components": 768 * 512 * 4,
                            "nonfiniteComponents": 0,
                            "rawSha256": f"{(f + 300):064x}",
                        },
                    }
                )
        case_data = {
            "id": scene,
            "status": "passed",
            "noRayTracingAllocations": True,
            "noRayQueryOrRTAS": True,
            "resolvedGraph": copy.deepcopy(graph),
            "frames": frames,
            "captures": captures,
            "comparisons": [],
            "gpuWorkDiagnostics": phase == "diagnostic",
        }
        if mutate_case is not None:
            mutate_case(item, case_data)
        acc = {
            "protocol": "virtual-shadow-map-acceptance-v2",
            "status": "passed",
            "mode": plan["mode"],
            "validation": phase == "diagnostic",
            "performanceEligible": phase != "diagnostic",
            "gpuWorkDiagnostics": phase == "diagnostic",
            "cases": [case_data],
        }
        acceptance.save(run_dir / "VirtualShadowMapAcceptance.json", acc)
        if scene == "Mixed":
            flag_str = "true" if arm == "B" else "false"
            sha_dir = ("c" if arm == "B" else "d") * 64
            sha_loc = ("e" if arm == "B" else "f") * 64
            sha_op = SHA_SHADER_B if arm == "B" else SHA_SHADER_A
            log_text = (
                f"[info] [VSMMappingShader] entry=vsmProjectMain propagatedMapping={flag_str} spirvSHA256={sha_dir}\n"
                f"[info] [VSMMappingShader] entry=vsmProjectMain propagatedMapping={flag_str} spirvSHA256={sha_loc}\n"
                f"[info] [VSMMappingShader] entry=vsmProjectOnePassMain propagatedMapping={flag_str} spirvSHA256={sha_op}\n"
            )
        else:
            log_text = (
                f"[info] [VSMMappingShader] entry=vsmProjectMain "
                f"propagatedMapping={'true' if arm == 'B' else 'false'} "
                f"spirvSHA256={SHA_SHADER_B if arm == 'B' else SHA_SHADER_A}\n"
            )
        if mutate_log is not None:
            log_text = mutate_log(item, log_text)
        (run_dir / "Process.log").write_text(log_text, encoding="utf-8")
        acceptance.save(pkg / "Cases.json", spec)
        acceptance.save(
            pkg / "Identity.json",
            {
                "inputs": {str(cases_path): acceptance.digest(cases_path), str(graph_path): acceptance.digest(graph_path)},
                "sources": {"Source/VSM.cpp": SHA_SRC},
                "binaries": {str(ref_exe if arm == "A" else prod_exe): ref_sha if arm == "A" else prod_sha},
            },
        )
        acceptance.save(pkg / "Integrity.json", {"sourceAndInputsUnchanged": True, "binariesUnchanged": True, "requestedRuns": 1, "completedRuns": 1})
        acceptance.save(pkg / "Processes.json", [{"exitCode": 0, "timedOut": False, "captureValid": True}])
        _seal(pkg)
        receipts.append(
            {
                **item,
                "started": (t0 + datetime.timedelta(seconds=idx * 10)).isoformat(),
                "ended": (t0 + datetime.timedelta(seconds=idx * 10 + 5)).isoformat(),
                "status": "passed",
                "manifestSHA256": acceptance.digest(pkg / "Manifest.json"),
            }
        )
    acceptance.save(batch / "Processes.json", receipts)
    _seal(batch)
    return batch


class PropagatedMappingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_retired_graph_and_override_properties_rejected(self):
        spec = _sample_spec("timing")
        for key in ("propagatedMapping", "benchmarkPropagatedMapping", "directionalProjection", "benchmarkDirectionalProjection"):
            with self.assertRaises(ValueError):
                pm.validate_no_override_case(spec, _sample_graph("timing", retired_key=key), "timing")
            bad_spec = copy.deepcopy(spec)
            bad_spec["cases"][0]["shadowProperties"] = {key: False}
            with self.assertRaises(ValueError):
                pm.validate_no_override_case(bad_spec, _sample_graph("timing"), "timing")

    def test_schedule_requires_at_least_two_abba_blocks(self):
        with self.assertRaises(ValueError):
            pm.schedule("timing", 1)
        with self.assertRaises(ValueError):
            pm.schedule("attribution", 1)
        self.assertEqual(len(pm.schedule("timing", 2)), 8)
        self.assertEqual(len(pm.schedule("timing", 3)), 12)
        self.assertEqual([x["arm"] for x in pm.schedule("diagnostic", 0)], ["A", "B"])

    def test_prepare_plan_rejects_identical_reference_and_production_binaries(self):
        cases_dir = self.root / "cases"
        (cases_dir / "inputs").mkdir(parents=True)
        acceptance.save(cases_dir / "inputs" / "graph.json", _sample_graph())
        acceptance.save(cases_dir / "inputs" / "Sponza-timing.json", _sample_spec("timing"))
        bin1 = self.root / "bin1.exe"
        bin2 = self.root / "bin2.exe"
        bin1.write_bytes(b"SAME")
        bin2.write_bytes(b"SAME")
        with self.assertRaises(ValueError):
            pm.prepare_plan(SimpleNamespace(cases_dir=cases_dir, scene="Sponza", phase="timing", reference_exe=bin1, production_exe=bin2, blocks=2, timeout=600))

    def test_mixed_diagnostic_and_three_block_abba_with_build_attribution_pass(self):
        diag = _build_batch(self.root, "diagnostic", scene="Mixed")
        timing = _build_batch(self.root, "timing", scene="Mixed", blocks=3)
        attr = _build_batch(self.root, "attribution", scene="Mixed", blocks=2)
        out = self.root / "report"
        pm.report(SimpleNamespace(source=timing, output=out, diagnostic=diag, attribution=attr))
        summary = acceptance.read(out / "Summary.json")
        self.assertTrue(summary["diagnostic"]["exactPNGLinearHDRDepthShadowAndStats32"])
        self.assertEqual(len(summary["diagnostic"]["captureFrames"]), 12)
        per_mode = summary["diagnostic"]["productionPerModeTotals"]
        self.assertGreater(per_mode["directionalMode2Ancestors"], 0)
        self.assertGreater(per_mode["spotMode3Ancestors"], 0)
        self.assertGreater(per_mode["pointMode3Ancestors"], 0)
        proj = summary["abba"]["metrics"]["projectionMs"]
        self.assertAlmostEqual(proj["gainEstimate"], 0.15, places=4)
        self.assertTrue(summary["abba"]["metrics"]["graphMs"]["passesGraphRegressionFloor"])
        prop_attr = summary["attribution"]["metrics"]["propagateMappingsMs"]
        self.assertEqual(prop_attr["referenceMedianMs"], 0.0)
        self.assertGreater(prop_attr["productionMedianMs"], 0.0)
        self.assertTrue((out / "Report.md").is_file())

    def test_diagnostic_rejects_shadow_mismatch(self):
        def break_shadow(item, case_data):
            if item["arm"] == "B":
                case_data["captures"][0]["shadowSha256"] = "f" * 64
        batch = _build_batch(self.root, "diagnostic", scene="Sponza", mutate_case=break_shadow)
        with self.assertRaises(ValueError):
            pm.verify_source(batch)

    def test_diagnostic_rejects_non_mapping_work_counter_mismatch(self):
        def break_rays(item, case_data):
            if item["arm"] == "B":
                case_data["frames"][16]["shadow"]["gpuWork"]["faces"][0]["counters"]["projectionRays"] += 1
                case_data["frames"][16]["shadow"]["gpuWork"]["totals"]["projectionRays"] += 1
        batch = _build_batch(self.root, "diagnostic", scene="Sponza", mutate_case=break_rays)
        with self.assertRaises(ValueError):
            pm.verify_source(batch)

    def test_wrong_mapping_shader_flag_or_identical_spirv_rejected(self):
        def wrong_flag(item, text):
            if item["arm"] == "A":
                return text.replace("propagatedMapping=false", "propagatedMapping=true")
            return text
        batch = _build_batch(self.root, "timing", scene="Sponza", blocks=2, mutate_log=wrong_flag)
        with self.assertRaises(ValueError):
            pm.verify_source(batch)

        def same_spirv(item, text):
            return text.replace(SHA_SHADER_B, SHA_SHADER_A)
        batch2 = _build_batch(self.root / "sub", "timing", scene="Sponza", blocks=2, mutate_log=same_spirv)
        with self.assertRaises(ValueError):
            pm.verify_source(batch2)

    def test_prepare_cases_builds_clean_sponza_and_mixed_manifests(self):
        out = self.root / "prepared"
        pm.prepare_cases(SimpleNamespace(output=out, scenes=["Sponza", "Mixed"], blocks=3, attribution_blocks=2))
        budget = acceptance.read(out / "Budget.json")
        self.assertEqual(budget["protocol"], pm.BUDGET_PROTOCOL)
        self.assertEqual(budget["scenes"], ["Sponza", "Mixed"])
        expected_events = [
            {"frame": pm.COMPARISON_START_FRAME, "cameraCut": True, "forceShadowRedraw": True},
            {"frame": pm.COMPARISON_START_FRAME + 1, "forceShadowRedraw": False},
        ]
        for scene in ("Sponza", "Mixed"):
            for phase in ("diagnostic", "timing", "attribution"):
                spec = acceptance.read(out / "inputs" / f"{scene}-{phase}.json")
                graph = acceptance.read(out / "inputs" / spec["cases"][0]["graph"])
                self.assertEqual(spec["cases"][0]["events"], expected_events)
                bitset.reject_retired_properties(graph)
                planned = pm.validate_no_override_case(spec, graph, phase)
                # Resolved C++ graphs emit explicit empty properties dicts on nodes that omitted them.
                resolved_graph = copy.deepcopy(graph)
                for node in resolved_graph["nodes"]:
                    node.setdefault("properties", {})
                self.assertEqual(planned, pm.validate_no_override_case(spec, resolved_graph, phase))

    def test_full_budget_own_page_diagnostic_passes_and_non_reducing_fails(self):
        def make_full_budget_own_page(item, case_data):
            if item["arm"] == "B":
                for frame in case_data["frames"]:
                    if frame["frame"] < pm.COMPARISON_START_FRAME:
                        continue
                    for face in frame["shadow"]["gpuWork"]["faces"]:
                        face["counters"]["projectionPageTableLoads"] = 0
                        face["counters"]["projectionMappedAncestors"] = 0
                        face["counters"]["projectionMappingSlowPaths"] = 0
                    totals = frame["shadow"]["gpuWork"]["totals"]
                    totals["projectionPageTableLoads"] = 0
                    totals["projectionMappedAncestors"] = 0
                    totals["projectionMappingSlowPaths"] = 0

        batch = _build_batch(self.root, "diagnostic", scene="Sponza", mutate_case=make_full_budget_own_page)
        verified = pm.verify_source(batch)
        self.assertEqual(verified["diagnostic"]["productionMappingTotals"]["projectionPageTableLoads"], 0)
        self.assertEqual(verified["diagnostic"]["productionMappingTotals"]["projectionMappedAncestors"], 0)
        self.assertGreater(verified["diagnostic"]["productionMappingTotals"]["projectionMappingLoads"], 0)

        def fail_no_reduction(item, case_data):
            if item["arm"] == "B":
                for frame in case_data["frames"]:
                    if frame["frame"] < pm.COMPARISON_START_FRAME:
                        continue
                    for face in frame["shadow"]["gpuWork"]["faces"]:
                        face["counters"]["projectionPageTableLoads"] = 500
                    frame["shadow"]["gpuWork"]["totals"]["projectionPageTableLoads"] = 500

        bad_batch = _build_batch(self.root / "bad", "diagnostic", scene="Sponza", mutate_case=fail_no_reduction)
        with self.assertRaisesRegex(ValueError, "did not reduce raw page-table loads"):
            pm.verify_source(bad_batch)


if __name__ == "__main__":
    unittest.main()
