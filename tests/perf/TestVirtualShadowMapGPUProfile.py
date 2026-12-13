"""Synthetic acceptance packages; no renderer or GPU is launched."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/Perf"))
import VirtualShadowMapGPUProfile as profile
import VirtualShadowMapLightCosts as costs
import VirtualShadowMapMarkerProfile as marker_profile


def frame(index, faces=2, scale=1.):
    sections = [{"name": "VSM page demand, cache and raster", "parent": profile.ROOT_PARENT,
                 "cpuOnly": False, "gpuMs": 50. * scale}]
    for face in range(faces):
        for stage in profile.STAGES:
            sections.append({"name": f"VSM {stage}", "parent": 0, "cpuOnly": False, "gpuMs": scale})
    return {"frame": index, "warmup": index == 0, "graphMs": 100. * scale,
            "nodes": [{"name": "Shadows", "type": "VirtualShadowMapLightsPass", "gpuMs": 60. * scale,
                       "sections": sections}],
            "memory": {"rayTracingAllocationBytes": 0, "clasAllocationBytes": 0,
                       "domains": {"RayTracing": {"peakAllocationBytes": 0}, "CLAS": {"peakAllocationBytes": 0}}}}


def add_work(row, version=1):
    counters = {name: index + 1 for index, name in enumerate(profile.WORK_COUNTERS_BY_VERSION[version])}
    row["shadow"] = {"gpuWork": {"version": version, "enabled": True,
                      "faces": [{"lightIndex": 0, "face": face, "counters": counters.copy()} for face in range(2)],
                      "totals": {name: value * 2 for name, value in counters.items()}},
                     "totals": [1000 + index for index in range(32)]}
    return row


def add_substages(row, compact=False):
    sections = row["nodes"][0]["sections"]
    pattern = profile.BUILD_SUBSTAGE_PATTERNS["compact" if compact else "direct"]
    names = {value: key for key, value in profile.BUILD_SUBSTAGES.items()}
    for index, section in list(enumerate(sections)):
        if section["name"] == "VSM build":
            for key in pattern:
                sections.append({"name": names[key], "parent": index, "cpuOnly": False,
                                 "gpuMs": section["gpuMs"] / (len(pattern) + 1)})
    return row


def add_detailed_markers(row, one_pass=False):
    sections = row["nodes"][0]["sections"]
    if one_pass:
        sections[:] = [part for part in sections if part["name"] != "VSM projection"]
        sections.append({"name": "VSM one-pass projection", "parent": 0, "cpuOnly": False, "gpuMs": 2.})
    projection = ("VSM projection prepare", "VSM projection dispatch", "VSM projection publish")
    required = {**marker_profile.REQUIRED_CHILDREN, "VSM projection": projection, "VSM one-pass projection": projection,
                "VSM raster": ("VSM raster prepare", "VSM raster publish", "VSM raster diagnostics publish")}
    for index, section in list(enumerate(sections)):
        names = required.get(section["name"], ())
        for name in names:
            sections.append({"name": name, "parent": index, "cpuOnly": False,
                             "gpuMs": section["gpuMs"] / (len(names) + 1)})


def batched_frame(index, faces=8):
    row = frame(index, faces)
    sections = row["nodes"][0]["sections"]
    sections[:] = [part for part in sections if part["name"] not in ("VSM build", "VSM raster")]
    sections.extend({"name": name, "parent": 0, "cpuOnly": False, "gpuMs": 2.}
                    for name in ("VSM build", "VSM raster"))
    return row


def add_build(row):
    counters = dict.fromkeys(profile.BUILD_COUNTERS, 0)
    counters.update(clusterGroups=3, clusterBoundsValidGroups=2, clusterSurvivingGroups=1,
        clusterLevelTests=6, clusterPageTests=15, clusterPageHits=1, clusterNearPlaneKeeps=1,
        clusterOutsideLevels=1, clusterEmptyLevels=3,
        clusterPageScan0=2, clusterPageScan1=1, clusterPageScan2To3=1, clusterPageScan4To7=1, clusterPageScan8To15=1)
    stats = [0] * 32
    stats[10], stats[11], stats[16] = 192, 3, 1
    shadow = row.setdefault("shadow", {})
    shadow.update(statistics=[stats.copy(), stats.copy()], totals=[value * 2 for value in stats])
    shadow["gpuBuildDiagnostics"] = {"version": 1, "enabled": True,
        "faces": [{"lightIndex": 0, "face": side, "counters": counters.copy()} for side in range(2)],
        "totals": {name: value * 2 for name, value in counters.items()}}
    return row


def retotal_build(row):
    diagnostic = row["shadow"]["gpuBuildDiagnostics"]
    diagnostic["totals"] = {name: sum(face["counters"][name] for face in diagnostic["faces"]) for name in profile.BUILD_COUNTERS}
    return row


class LightCostTests(unittest.TestCase):
    def test_fixed_scene_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp) / "inputs"
            costs.prepare_inputs(inputs)
            scenes, graphs = [], []
            for arm in ("Sun", "Spot"):
                case = costs.read(inputs / f"{arm}-timing.json")["cases"][0]
                self.assertNotIn("lighting", case)
                self.assertNotIn("environment", case)
                self.assertFalse(case["shadowWorkDiagnostics"])
                self.assertFalse(case["temporalJitter"])
                scene = costs.read(case["scene"])
                world = scene["world"]
                self.assertEqual(world["environment"]["sun"].pop("enabled"), arm == "Sun")
                lights = world["lighting"].pop("lights")
                self.assertEqual([light["type"] for light in lights], ["spot"] if arm == "Spot" else [])
                graph = costs.read(inputs / case["graph"])
                for node in graph["nodes"]:
                    if node["name"] in ("VBuffer", "Deferred"):
                        self.assertEqual(node["properties"].pop("path"), case["scene"])
                scenes.append(scene)
                graphs.append(graph)
            self.assertEqual(scenes[0], scenes[1])
            self.assertEqual(graphs[0], graphs[1])

    def test_reject_disabled_or_additional_lights(self):
        row = add_work(frame(1), version=7)
        row["shadow"]["entries"] = [{"kind": 0, "faceCount": 1, "status": 0},
                                    {"kind": 1, "faceCount": 1, "status": 1}]
        self.assertGreater(costs.check_light(row, "Spot")["projectionRays"], 0)
        with self.assertRaisesRegex(ValueError, "one admitted"):
            costs.check_light(row, "Sun")
        row["shadow"]["entries"][0]["status"] = 1
        with self.assertRaisesRegex(ValueError, "one admitted"):
            costs.check_light(row, "Spot")

    def test_stage_share_uses_owning_frame(self):
        rows = [profile.profile_frame(frame(1, faces=1, scale=scale)) for scale in (1, 2, 3)]
        for row, duration in zip(rows, (10, 100, 30)):
            row["shadowsMs"] = duration
        self.assertAlmostEqual(costs.summarize(rows)["markPercent"], 10.)
        rows[0]["shadowsMs"] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            costs.summarize(rows)


class GPUProfileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def seal(self, package):
        profile.acceptance.save(package / "Manifest.json", {
            str(path.relative_to(package)): profile.acceptance.digest(path)
            for path in sorted(package.rglob("*")) if path.is_file() and path.name != "Manifest.json"})

    def package(self, mode="timing", scales=(1., 2.)):
        package = self.root / mode
        package.mkdir()
        spec = {"mode": mode, "frames": 4, "warmupFrames": 1, "cases": [{"id": "Sponza"}]}
        profile.acceptance.save(package / "Cases.json", spec)
        profile.acceptance.save(package / "Integrity.json", {"sourceAndInputsUnchanged": True,
            "binariesUnchanged": True, "requestedRuns": len(scales), "completedRuns": len(scales)})
        profile.acceptance.save(package / "Processes.json", [
            {"exitCode": 0, "timedOut": False, "captureValid": True} for _ in scales])
        for process, scale in enumerate(scales, 1):
            run = package / f"run-{process}"
            run.mkdir()
            (run / "Process.log").write_text("Passed\n", encoding="utf-8")
            data = {"protocol": "virtual-shadow-map-acceptance-v2", "status": "passed", "mode": mode,
                    "validation": mode == "diagnostic", "performanceEligible": mode == "timing",
                    "cases": [{"id": "Sponza", "status": "passed", "noRayTracingAllocations": True,
                               "noRayQueryOrRTAS": True, "frames": [frame(index, scale=scale) for index in range(4)]}]}
            profile.acceptance.save(run / "VirtualShadowMapAcceptance.json", data)
        self.seal(package)
        return package

    def mutate_capture(self, package, mutate):
        path = package / "run-1/VirtualShadowMapAcceptance.json"
        data = profile.acceptance.read(path)
        mutate(data)
        profile.acceptance.save(path, data)
        self.seal(package)

    def test_leaf_stages_sum_faces_without_inclusive_parent(self):
        result = profile.profile_frame(frame(1))
        self.assertEqual(result["markMs"], 2.)
        self.assertEqual(result["stageSumMs"], 12.)
        self.assertEqual(result["otherShadowsMs"], 48.)
        self.assertEqual(result["faceCount"], 2)

    def test_batched_build_and_raster_keep_real_face_count(self):
        result = profile.profile_frame(batched_frame(1))
        self.assertEqual(result["faceCount"], 8)
        self.assertEqual(result["buildRasterMode"], "batched")
        self.assertEqual(result["buildCount"], 1)
        self.assertEqual(result["rasterCount"], 1)
        self.assertEqual(result["buildMs"], 2.)
        self.assertEqual(result["rasterMs"], 2.)
        self.assertEqual(result["stageSumMs"], 36.)

    def test_batched_build_substages_count_one_aggregate(self):
        for compact in (False, True):
            split = profile.build_substage_frame(add_substages(batched_frame(1), compact), required=True)
            self.assertEqual(split["faceCount"], 8)
            self.assertEqual(split["buildRasterMode"], "batched")
            self.assertEqual(split["buildCount"], 1)
            self.assertEqual(len(split["faces"]), 1)
            self.assertEqual(split["faces"][0]["branch"], "compact" if compact else "direct")

    def test_incomplete_or_partially_batched_work_is_rejected(self):
        for name in ("VSM reset", "VSM mark", "VSM allocator", "VSM build", "VSM raster"):
            row = batched_frame(1)
            sections = row["nodes"][0]["sections"]
            sections.pop(next(index for index, part in enumerate(sections) if part["name"] == name))
            with self.subTest(stage=name), self.assertRaises(ValueError):
                profile.profile_frame(row)
        row = batched_frame(1)
        row["nodes"][0]["sections"].append({"name": "VSM build", "parent": 0, "gpuMs": 1.})
        with self.assertRaises(ValueError):
            profile.profile_frame(row)

    def test_batched_instance_cull_build_substages(self):
        row = add_substages(batched_frame(1), compact=True)
        sections = row["nodes"][0]["sections"]
        next(part for part in sections if part["name"] == "VSM build compact")["name"] = "VSM build instance cull"
        split = profile.build_substage_frame(row, required=True)
        self.assertEqual(split["faces"][0]["branch"], "instance")
        self.assertEqual(split["faceCount"], 8)
        self.assertEqual(split["buildCount"], 1)
        self.assertGreater(split["instanceCullMs"], 0.)

    def test_optional_build_substages_do_not_change_inclusive_totals(self):
        for compact in (False, True):
            row = frame(1)
            before = profile.profile_frame(row)
            add_substages(row, compact)
            self.assertEqual(before, profile.profile_frame(row))
            split = profile.build_substage_frame(row, required=True)
            self.assertEqual(split["buildMs"], 2.)
            self.assertEqual(split["faceCount"], 2)
            self.assertEqual(len(split["faces"]), 2)
            self.assertGreater(split["buildUnattributedMs"], 0.)
            self.assertEqual("compactMs" in split, compact)
            self.assertEqual("directMs" in split, not compact)
            self.assertAlmostEqual(sum(value for key, value in split.items()
                                       if key.endswith("Ms") and key != "buildMs"), 2.)

    def test_missing_build_substages_are_unavailable_not_zero(self):
        split = profile.build_substage_frame(frame(1))
        self.assertFalse(split["buildSubstagesAvailable"])
        self.assertNotIn("compactMs", split)
        with self.assertRaisesRegex(ValueError, "Required.*missing"):
            profile.build_substage_frame(frame(1), required=True)

    def test_build_substages_require_immediate_parent_and_complete_each_face(self):
        row = add_substages(frame(1), True)
        row["nodes"][0]["sections"][-1]["parent"] = 0
        with self.assertRaisesRegex(ValueError, "immediate"):
            profile.build_substage_frame(row)
        for mutation in (lambda sections: sections.pop(),
                         lambda sections: sections.append(sections[-1].copy()),
                         lambda sections: sections.__setitem__(-1, sections[-2].copy())):
            row = add_substages(frame(1), True)
            mutation(row["nodes"][0]["sections"])
            with self.assertRaisesRegex(ValueError, "per-face"):
                profile.build_substage_frame(row)

    def test_build_substage_invalid_timestamps_and_parent_overlap_rejected(self):
        for value in (None, float("nan"), -1., True, 10.):
            row = add_substages(frame(1), True)
            row["nodes"][0]["sections"][-1]["gpuMs"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                profile.build_substage_frame(row)
        row = add_substages(frame(1), True)
        row["nodes"][0]["sections"][-1]["cpuOnly"] = True
        with self.assertRaisesRegex(ValueError, "CPU-only"):
            profile.build_substage_frame(row)

    def test_unknown_build_substage_is_not_silently_unattributed(self):
        row = add_substages(frame(1), True)
        row["nodes"][0]["sections"][-1]["name"] = "VSM build mystery"
        with self.assertRaisesRegex(ValueError, "Unknown"):
            profile.build_substage_frame(row)

    def test_missing_nonfinite_or_cpu_timestamps_are_not_zero(self):
        for value in (None, float("nan"), -1., True):
            row = frame(1)
            row["nodes"][0]["sections"][1]["gpuMs"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "timestamp"):
                profile.profile_frame(row)
        row = frame(1)
        row["nodes"][0]["sections"][1]["cpuOnly"] = True
        with self.assertRaisesRegex(ValueError, "CPU-only"):
            profile.profile_frame(row)

    def test_missing_stage_and_nested_stage_are_rejected(self):
        row = frame(1)
        row["nodes"][0]["sections"].pop()
        with self.assertRaisesRegex(ValueError, "per-face"):
            profile.profile_frame(row)
        row = frame(1)
        row["nodes"][0]["sections"][2]["parent"] = 1
        with self.assertRaisesRegex(ValueError, "double count"):
            profile.profile_frame(row)

    def test_one_pass_projection_counts_real_scope_once(self):
        row = frame(1, faces=9)
        sections = row["nodes"][0]["sections"]
        row["nodes"][0]["sections"] = [part for part in sections if part["name"] != "VSM projection"]
        row["nodes"][0]["sections"].append({"name": "VSM one-pass projection", "parent": 0,
            "cpuOnly": False, "gpuMs": 4.})
        result = profile.profile_frame(row)
        self.assertEqual(result["projectionMode"], "one-pass")
        self.assertEqual(result["projectionCount"], 1)
        self.assertEqual(result["faceCount"], 9)
        self.assertEqual(result["projectionMs"], 4.)
        self.assertEqual(result["stageSumMs"], 49.)
        self.assertEqual(profile.profile_frame(frame(1, faces=1))["projectionMode"], "per-face")

    def test_one_pass_projection_rejects_mixed_duplicate_and_single_face_scopes(self):
        for faces, old_count, one_pass_count in ((2, 1, 1), (2, 0, 2), (1, 0, 1), (0, 0, 1)):
            row = frame(1, faces=faces)
            row["nodes"][0]["sections"] = [part for part in row["nodes"][0]["sections"] if part["name"] != "VSM projection"]
            for name, count in (("VSM projection", old_count), ("VSM one-pass projection", one_pass_count)):
                row["nodes"][0]["sections"].extend({"name": name, "parent": 0, "cpuOnly": False, "gpuMs": 1.} for _ in range(count))
            with self.assertRaisesRegex(ValueError, "one-pass"):
                profile.profile_frame(row)

    def test_disabled_projection_requires_explicit_empty_work_contract(self):
        row = frame(1, faces=0)
        with self.assertRaisesRegex(ValueError, "per-face"):
            profile.profile_frame(row)
        result = profile.profile_frame(row, allow_disabled=True)
        self.assertEqual(result["projectionCount"], 0)
        self.assertEqual(result["projectionMode"], "disabled")
        self.assertEqual(result["projectionMs"], 0.)

    def test_stage_sum_cannot_exceed_parent(self):
        row = frame(1)
        row["nodes"][0]["gpuMs"] = 5.
        with self.assertRaisesRegex(ValueError, "exceed"):
            profile.profile_frame(row)

    def test_reports_reject_explicit_profiling_overflow(self):
        package = self.package(scales=(1.,))

        def mutate(data):
            data["gpuProfileDiagnostics"] = True
            data["cases"][0]["frames"][0]["profilingOverflow"] = True

        self.mutate_capture(package, mutate)
        for summarize in (profile.summarize_package, lambda source: marker_profile.report(source, self.root / "report")):
            with self.assertRaisesRegex(ValueError, "frame 0.*profilingOverflow"):
                summarize(package)

    def test_reports_require_projection_children_for_every_detailed_scope(self):
        for one_pass, parent in ((False, "VSM projection"), (True, "VSM one-pass projection")):
            with self.subTest(one_pass=one_pass):
                mode = "diagnostic" if one_pass else "timing"
                package = self.package(mode=mode, scales=(1.,))

                def mutate(data):
                    case = data["cases"][0]
                    if one_pass:
                        case["gpuProfileDiagnostics"] = True
                    else:
                        data["gpuProfileDiagnostics"] = True
                    for row in case["frames"]:
                        add_detailed_markers(row, one_pass)
                    sections = case["frames"][1]["nodes"][0]["sections"]
                    sections.pop(next(i for i, part in enumerate(sections) if part["name"] == "VSM projection dispatch"))

                self.mutate_capture(package, mutate)
                for summarize in (profile.summarize_package, lambda source: marker_profile.report(source, self.root / "report")):
                    with self.assertRaisesRegex(ValueError, f"frame 1.*{parent}.*VSM projection dispatch"):
                        summarize(package)

    def test_summary_accepts_complete_projection_details_and_case_opt_out(self):
        package = self.package(scales=(1., 1.))

        def mutate(data):
            data["gpuProfileDiagnostics"] = True
            case = data["cases"][0]
            for row in case["frames"]:
                add_detailed_markers(row)
                row["profilingOverflow"] = False
                self.assertEqual(marker_profile.marker_frame(row)[0]["projectionCount"], 2)

        self.mutate_capture(package, mutate)
        result = profile.summarize_package(package)
        self.assertEqual(len(result["processes"]), 2)
        self.assertEqual(result["frames"][1]["projectionMs"], 2.)

        def opt_out(data):
            case = data["cases"][0]
            case["gpuProfileDiagnostics"] = False
            case["frames"] = [frame(index) for index in range(4)]

        self.mutate_capture(package, opt_out)
        self.assertEqual(profile.summarize_package(package)["frames"], result["frames"])

    def test_verified_process_medians_are_independent_units(self):
        package = self.package(scales=(1., 3.))
        with mock.patch.object(profile.acceptance, "validate_capture", wraps=profile.acceptance.validate_capture) as verifier:
            result = profile.summarize_package(package)
        self.assertEqual(verifier.call_count, 2)
        self.assertEqual(result["cases"][0]["independentProcesses"], 2)
        values = result["cases"][0]["processMedianSummary"]["markMs"]
        self.assertEqual(values["count"], 2)
        self.assertEqual(values["median"], 4.)
        self.assertEqual(result["processes"][0]["metrics"]["markMs"]["count"], 3)

    def test_tampered_package_and_runtime_error_rejected(self):
        package = self.package()
        (package / "run-1/Process.log").write_text("[error] SDK failure\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash/file"):
            profile.summarize_package(package)
        self.seal(package)
        with self.assertRaisesRegex(ValueError, "Runtime/SDK"):
            profile.summarize_package(package)

    def test_base_verifier_rejects_skipped_frames_even_if_package_resealed(self):
        package = self.package()
        self.mutate_capture(package, lambda data: data["cases"][0]["frames"].pop())
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            profile.summarize_package(package)

    def test_base_verifier_rejects_diagnostics_disguised_as_timing(self):
        package = self.package()
        self.mutate_capture(package, lambda data: data.update(validation=True, performanceEligible=False))
        with self.assertRaisesRegex(ValueError, "Diagnostic"):
            profile.summarize_package(package)

    def test_no_post_warmup_samples_rejected(self):
        with self.assertRaisesRegex(ValueError, "No post-warmup"):
            profile.describe([])

    def test_counters_are_measured_and_page_state_is_separate(self):
        result = profile.work_frame(add_work(frame(1)), "diagnostic")
        self.assertTrue(result["gpuWorkAvailable"])
        self.assertEqual(result["markReceiverDispatches"], 2)
        self.assertEqual(result["requestedFinePages"], 1000)
        self.assertEqual(result["validMappedFinePages"], 1024)
        self.assertNotIn("triangleCapacity", result)

    def test_disabled_or_missing_counters_are_unavailable(self):
        row = frame(1)
        result = profile.work_frame(row, "timing")
        self.assertFalse(result["gpuWorkAvailable"])
        self.assertNotIn("projectionRays", result)
        row["shadow"] = {"gpuWork": {"version": 1, "enabled": False}}
        self.assertEqual(result, profile.work_frame(row, "diagnostic"))

    def test_adaptive_counters_preserve_historical_schema(self):
        historical = profile.work_frame(add_work(frame(1)), "diagnostic")
        current = profile.work_frame(add_work(frame(1), version=2), "diagnostic")
        for name in profile.WORK_COUNTERS:
            self.assertEqual(historical[name], current[name])
        for name in profile.ADAPTIVE_WORK_COUNTERS:
            self.assertNotIn(name, historical)
            self.assertGreater(current[name], 0)
        self.assertEqual(current["projectionAdaptiveSavedRays"], 38)

    def test_work_schema_rejects_wrong_counter_layout_and_version(self):
        for source, wrong in ((1, 2), (2, 1), (2, 3), (3, 2), (1, 3), (3, 1), (3, 4), (4, 3), (4, 5), (5, 4), (5, 6), (6, 5), (6, 7), (7, 6)):
            row = add_work(frame(1), version=source)
            row["shadow"]["gpuWork"]["version"] = wrong
            with self.assertRaisesRegex(ValueError, "Missing GPU work"):
                profile.work_frame(row, "diagnostic")
        for invalid in (None, {"version": True, "enabled": True}, {"version": 8, "enabled": True}):
            row = frame(1)
            row["shadow"] = {"gpuWork": invalid} if invalid is not None else {"gpuWork": []}
            with self.assertRaisesRegex(ValueError, "schema"):
                profile.work_frame(row, "diagnostic")
        row = add_work(frame(1), version=2)
        row["shadow"]["gpuWork"]["totals"]["projectionAdaptiveSavedRays"] += 1
        with self.assertRaisesRegex(ValueError, "totals disagree"):
            profile.work_frame(row, "diagnostic")

    def test_mapping_counters_preserve_v1_and_v2_schemas(self):
        current = profile.work_frame(add_work(frame(1), version=3), "diagnostic")
        for version in (1, 2):
            historical = profile.work_frame(add_work(frame(1), version=version), "diagnostic")
            for name in profile.WORK_COUNTERS_BY_VERSION[version]:
                self.assertEqual(current[name], historical[name])
            for name in profile.MAPPING_WORK_COUNTERS:
                self.assertNotIn(name, historical)
                self.assertGreater(current[name], 0)
        self.assertEqual(current["projectionPageTableLoads"], 40)
        self.assertEqual(current["projectionMappingSlowPaths"], 46)
        self.assertNotIn("markReceiverMaskAtomicOrs", current)
        latest = profile.work_frame(add_work(frame(1), version=4), "diagnostic")
        self.assertEqual(latest["markReceiverMaskAtomicOrs"], 48)

    def test_static_merge_and_lru_counters(self):
        previous = profile.work_frame(add_work(frame(1), version=5), "diagnostic")
        current = profile.work_frame(add_work(frame(1), version=6), "diagnostic")
        for name in profile.V5_WORK_COUNTERS:
            self.assertEqual(previous[name], current[name])
        self.assertNotIn("rasterStaticMergedPages", previous)
        self.assertEqual(current["rasterStaticMergedPages"], 56)
        self.assertEqual(current["rasterStaticMergedTriangles"], 58)
        self.assertEqual(current["allocatorLRUEvictions"], 60)
        self.assertEqual(current["allocatorLRUEvictionAgeFrames"], 62)

    def test_packed_coarse_clip_counters(self):
        old = profile.work_frame(add_work(frame(1), version=6), "diagnostic")
        current = profile.work_frame(add_work(frame(1), version=7), "diagnostic")
        self.assertNotIn("rasterCoarseInteriorTriangles", old)
        self.assertNotIn("rasterCoarseClipFallbackTriangles", old)
        self.assertEqual(current["rasterCoarseInteriorTriangles"], 64)
        self.assertEqual(current["rasterCoarseClipFallbackTriangles"], 66)

    def test_mapping_counters_validate_totals_and_timing_mode(self):
        row = add_work(frame(1), version=3)
        with self.assertRaisesRegex(ValueError, "ordinary timing"):
            profile.work_frame(row, "timing")
        row["shadow"]["gpuWork"]["totals"]["projectionMappingLoads"] += 1
        with self.assertRaisesRegex(ValueError, "totals disagree"):
            profile.work_frame(row, "diagnostic")

    def test_work_counters_cannot_be_timing(self):
        with self.assertRaisesRegex(ValueError, "ordinary timing"):
            profile.work_frame(add_work(frame(1)), "timing")

    def test_duplicate_or_inconsistent_counter_faces_rejected(self):
        row = add_work(frame(1))
        row["shadow"]["gpuWork"]["faces"][1]["face"] = 0
        with self.assertRaisesRegex(ValueError, "Duplicated"):
            profile.work_frame(row, "diagnostic")
        row = add_work(frame(1))
        row["shadow"]["gpuWork"]["totals"]["projectionRays"] += 1
        with self.assertRaisesRegex(ValueError, "totals disagree"):
            profile.work_frame(row, "diagnostic")

    def test_versioned_counter_layouts_are_append_only(self):
        for tables, lengths in ((profile.WORK_COUNTERS_BY_VERSION, (16, 19, 23, 24, 27, 31, 33)),
                                (profile.BUILD_COUNTERS_BY_VERSION, (25, 43, 45, 50, 52, 55, 60))):
            prefix = ()
            for version, count in enumerate(lengths, 1):
                counters = tables[version]
                self.assertEqual(len(counters), count)
                self.assertEqual(len(set(counters)), count)
                self.assertEqual(counters[:len(prefix)], prefix)
                prefix = counters
        for version, size in ((3, 672), (7, 872)):
            work = profile.WORK_COUNTERS_BY_VERSION[version]
            build = profile.BUILD_COUNTERS_BY_VERSION[version]
            self.assertEqual(32 * 4 + (len(work) + len(build)) * 8, size)

    def test_work_faces_cover_the_allocated_layers_even_when_totals_match(self):
        row = add_build(add_work(frame(1), version=7))
        work = row["shadow"]["gpuWork"]
        work["faces"].reverse()
        self.assertTrue(profile.work_frame(row, "diagnostic")["gpuWorkAvailable"])
        work["faces"][0]["lightIndex"] = 1
        with self.assertRaisesRegex(ValueError, "face"):
            profile.work_frame(row, "diagnostic")
        work["faces"].pop(0)
        work["totals"] = work["faces"][0]["counters"].copy()
        with self.assertRaisesRegex(ValueError, "face"):
            profile.work_frame(row, "diagnostic")

    def test_work_faces_use_light_capacity_instead_of_active_face_count(self):
        row = add_work(frame(1), version=7)
        shadow = row["shadow"]
        shadow["header"] = {"capacity": 2, "totalFaces": 1}
        work = shadow["gpuWork"]
        zero = dict.fromkeys(work["totals"], 0)
        work["faces"].extend({"lightIndex": i // 6, "face": i % 6, "counters": zero} for i in range(2, 12))
        self.assertTrue(profile.work_frame(row, "diagnostic")["gpuWorkAvailable"])
        work["faces"].pop()
        with self.assertRaisesRegex(ValueError, "face"):
            profile.work_frame(row, "diagnostic")

    def test_malformed_work_tables_are_schema_errors(self):
        for field, invalid in (("header", None), ("header", {"capacity": True}), ("statistics", None), ("totals", {})):
            row = add_work(frame(1), version=7)
            row["shadow"][field] = invalid
            with self.subTest(field=field, value=invalid), self.assertRaises(ValueError):
                profile.work_frame(row, "diagnostic")
        for field in ("faces", "totals", "lightIndex", "face", "counters"):
            for missing in (True, False):
                row = add_work(frame(1), version=7)
                work = row["shadow"]["gpuWork"]
                table = work if field in work else work["faces"][0]
                if missing:
                    del table[field]
                else:
                    table[field] = None
                with self.subTest(field=field, missing=missing), self.assertRaises(ValueError):
                    profile.work_frame(row, "diagnostic")

    def test_report_cannot_modify_its_sealed_source(self):
        package = self.package()
        with self.assertRaisesRegex(ValueError, "outside the sealed"):
            profile.report(SimpleNamespace(source=package, output=package / "report", diagnostic=None))
        self.assertFalse((package / "report").exists())

    def test_declared_work_readback_cannot_be_missing(self):
        package = self.package(mode="diagnostic")
        self.mutate_capture(package, lambda data: data["cases"][0].update(gpuWorkDiagnostics=True))
        with self.assertRaisesRegex(ValueError, "missing frame readback"):
            profile.summarize_package(package)

    def test_capture_declared_work_readback_cannot_be_missing(self):
        package = self.package(mode="diagnostic")
        self.mutate_capture(package, lambda data: data.update(gpuWorkDiagnostics=True))
        with self.assertRaisesRegex(ValueError, "missing frame readback"):
            profile.summarize_package(package)

    def test_capture_declared_work_readback_must_cover_every_frame(self):
        package = self.package(mode="diagnostic")
        for missing in (0, 1):  # Warmup and measured frames both require readback.
            def mutate(data):
                data["gpuWorkDiagnostics"] = True
                data["cases"][0]["frames"] = [add_work(frame(index)) for index in range(4)]
                del data["cases"][0]["frames"][missing]["shadow"]
            self.mutate_capture(package, mutate)
            with self.subTest(missing_frame=missing), self.assertRaisesRegex(ValueError, "missing frame readback"):
                profile.summarize_package(package)

    def test_capture_declared_work_readback_accepts_complete_frames(self):
        package = self.package(mode="diagnostic")
        def mutate(data):
            data["gpuWorkDiagnostics"] = True
            data["cases"][0]["frames"] = [add_work(row, version=6) for row in data["cases"][0]["frames"]]
        self.mutate_capture(package, mutate)
        result = profile.summarize_package(package)
        self.assertEqual(result["processes"][0]["workCounterFrames"], 3)
        self.assertEqual(sum(row["gpuWorkAvailable"] for row in result["workFrames"]), 4)
        self.assertTrue(all(row["gpuWorkAvailable"] for row in result["workFrames"] if row["process"] == 1))

    def test_case_work_declaration_overrides_capture(self):
        package = self.package(mode="diagnostic")
        for capture_enabled in (False, True):
            def mutate(data):
                data["gpuWorkDiagnostics"] = capture_enabled
                data["cases"][0]["gpuWorkDiagnostics"] = not capture_enabled
            self.mutate_capture(package, mutate)
            with self.subTest(capture_enabled=capture_enabled):
                if capture_enabled:
                    result = profile.summarize_package(package)
                    self.assertEqual(result["processes"][0]["workCounterFrames"], 0)
                else:
                    with self.assertRaisesRegex(ValueError, "missing frame readback"):
                        profile.summarize_package(package)

    def test_disabled_or_malformed_work_declaration_rejects_enabled_frames(self):
        package = self.package(mode="diagnostic")
        for level in ("case", "capture"):
            for value in (False, 0, 1, "false", None):
                def mutate(data):
                    case = data["cases"][0]
                    data.pop("gpuWorkDiagnostics", None)
                    case.pop("gpuWorkDiagnostics", None)
                    (case if level == "case" else data)["gpuWorkDiagnostics"] = value
                    case["frames"] = [add_work(frame(index), version=7) for index in range(4)]
                self.mutate_capture(package, mutate)
                with self.subTest(level=level, value=value), self.assertRaisesRegex(ValueError, "declaration"):
                    profile.summarize_package(package)

    def test_undeclared_work_cannot_silently_drop_samples_or_mix_versions(self):
        package = self.package(mode="diagnostic")
        for index in (0, 2):
            for replacement in (None, {"version": 7, "enabled": False}, add_work(frame(index), 6)["shadow"]["gpuWork"]):
                def mutate(data):
                    rows = [add_work(frame(i), version=7) for i in range(4)]
                    rows[index]["shadow"]["gpuWork"] = replacement
                    data["cases"][0]["frames"] = rows
                self.mutate_capture(package, mutate)
                with self.subTest(index=index, replacement=replacement), self.assertRaises(ValueError):
                    profile.summarize_package(package)

    def test_undeclared_historical_work_readback_remains_unavailable(self):
        result = profile.summarize_package(self.package(mode="diagnostic"))
        self.assertTrue(all(row["workCounterFrames"] == 0 for row in result["processes"]))
        self.assertTrue(all(not row["gpuWorkAvailable"] for row in result["workFrames"]))
        self.assertTrue(all("projectionRays" not in row for row in result["workFrames"]))

    def test_build_sidecar_is_independent_and_optional(self):
        row = add_build(add_work(frame(1)))
        before = profile.work_frame(row, "diagnostic")
        result = profile.build_frame(row, "diagnostic")
        self.assertTrue(result["gpuBuildDiagnosticsAvailable"])
        self.assertEqual(result["clusterPageTests"], 30)
        del row["shadow"]["gpuBuildDiagnostics"]
        self.assertEqual(before, profile.work_frame(row, "diagnostic"))
        result = profile.build_frame(row, "diagnostic")
        self.assertFalse(result["gpuBuildDiagnosticsAvailable"])
        self.assertEqual(result["gpuBuildDiagnosticsState"], "missing")
        self.assertNotIn("clusterGroups", result)
        row["shadow"]["gpuBuildDiagnostics"] = {"version": 1, "enabled": False}
        result = profile.build_frame(row, "timing")
        self.assertFalse(result["gpuBuildDiagnosticsAvailable"])
        self.assertEqual(result["gpuBuildDiagnosticsState"], "disabled")
        self.assertNotIn("clusterGroups", result)

    def test_bitset_v2_keeps_page_reads_separate(self):
        row = add_build(frame(1))
        data = row["shadow"]["gpuBuildDiagnostics"]
        data["version"] = 2
        for face in data["faces"]:
            counters = face["counters"]
            counters.update(dict.fromkeys(profile.BITSET_COUNTERS, 0))
            counters["clusterBitsetLevelTests"] = counters["clusterLevelTests"]
            counters["clusterBitsetWordTests"] = counters["clusterPageTests"]
            counters["clusterPageTests"] = 0
            for old, new in zip(profile.BUILD_HISTOGRAM_COUNTERS, profile.BITSET_HISTOGRAM_COUNTERS):
                counters[new], counters[old] = counters[old], 0
        data["totals"] = {name: sum(face["counters"][name] for face in data["faces"]) for name in profile.V2_BUILD_COUNTERS}
        parsed = profile.build_frame(row, "diagnostic")
        self.assertEqual(parsed["clusterPageTests"], 0)
        self.assertGreater(parsed["clusterBitsetWordTests"], 0)
        data["faces"][0]["counters"]["clusterBitsetWordTests"] = 100000
        with self.assertRaisesRegex(ValueError, "Bitset word tests"):
            profile.build_frame(row, "diagnostic")

    def test_triangle_bitset_v3_preserves_older_missing_counters(self):
        row = add_build(frame(1))
        self.assertNotIn("triangleBitsetWordTests", profile.build_frame(row, "diagnostic"))
        data = row["shadow"]["gpuBuildDiagnostics"]
        data["version"] = 2
        for face in data["faces"]:
            face["counters"].update(dict.fromkeys(profile.BITSET_COUNTERS, 0))
        data["totals"] = {name: sum(face["counters"][name] for face in data["faces"]) for name in profile.V2_BUILD_COUNTERS}
        self.assertNotIn("triangleBitsetPageHits", profile.build_frame(row, "diagnostic"))
        data["version"] = 3
        for face in data["faces"]:
            face["counters"].update(triangleBitsetWordTests=3, triangleBitsetPageHits=5)
        data["totals"] = {name: sum(face["counters"][name] for face in data["faces"]) for name in profile.V3_BUILD_COUNTERS}
        parsed = profile.build_frame(row, "diagnostic")
        self.assertEqual(parsed["triangleBitsetWordTests"], 3 * len(data["faces"]))
        self.assertEqual(parsed["triangleBitsetPageHits"], 5 * len(data["faces"]))
        del data["faces"][0]["counters"]["triangleBitsetPageHits"]
        with self.assertRaisesRegex(ValueError, "malformed"):
            profile.build_frame(row, "diagnostic")

    def test_hierarchy_v4_counters_and_bounds(self):
        row = add_build(frame(1))
        data = row["shadow"]["gpuBuildDiagnostics"]
        data["version"] = 4
        for face in data["faces"]:
            face["counters"] = dict.fromkeys(profile.V4_BUILD_COUNTERS, 0)
            face["counters"].update(clusterGroups=3, clusterBoundsValidGroups=2,
                clusterSurvivingGroups=1, clusterLevelTests=6, clusterPageHits=1,
                clusterNearPlaneKeeps=1, clusterOutsideLevels=1, clusterEmptyLevels=3,
                clusterHierarchyLevelTests=6, clusterHierarchyNodeTests=8,
                clusterHierarchyBoundsRejects=2, receiverMaskPageTests=7, receiverMaskPageRejects=3)
        def totals():
            data["totals"] = {name: sum(f["counters"][name] for f in data["faces"]) for name in profile.V4_BUILD_COUNTERS}
        totals()
        parsed = profile.build_frame(row, "diagnostic")
        self.assertEqual(parsed["clusterHierarchyNodeTests"], 16)
        self.assertEqual(parsed["receiverMaskPageRejects"], 6)
        data["faces"][0]["counters"]["clusterHierarchyNodeTests"] = 25
        totals()
        with self.assertRaisesRegex(ValueError, "Hierarchy"):
            profile.build_frame(row, "diagnostic")
        data["faces"][0]["counters"]["clusterHierarchyNodeTests"] = 8
        data["faces"][0]["counters"]["receiverMaskPageRejects"] = 8
        totals()
        with self.assertRaisesRegex(ValueError, "Receiver mask"):
            profile.build_frame(row, "diagnostic")

    def test_instance_reject_requires_a_tested_instance(self):
        row = add_build(frame(1))
        data = row["shadow"]["gpuBuildDiagnostics"]
        data["version"] = 6
        for face in data["faces"]:
            face["counters"] = dict.fromkeys(profile.V6_BUILD_COUNTERS, 0)
        data["faces"][0]["counters"]["instanceRejects"] = 1
        data["totals"] = dict(data["faces"][0]["counters"])
        with self.assertRaisesRegex(ValueError, "Instance rejection"):
            profile.build_frame(row, "diagnostic")

    def test_layered_static_build_categories_partition_decodes(self):
        row = add_build(frame(1))
        data = row["shadow"]["gpuBuildDiagnostics"]
        data["version"] = 7
        for face in data["faces"]:
            counters = dict.fromkeys(profile.ALL_BUILD_COUNTERS, 0)
            counters.update(face["counters"])
            counters.update(layeredStaticDecodedTriangles=9, layeredDynamicDecodedTriangles=2,
                staticRequiredFineTriangles=3, staticCompositeOnlyTriangles=4, staticNoFinePageTriangles=2)
            face["counters"] = counters
        def totals():
            data["totals"] = {name: sum(face["counters"][name] for face in data["faces"]) for name in profile.ALL_BUILD_COUNTERS}
        totals()
        self.assertEqual(profile.build_frame(row, "diagnostic")["staticCompositeOnlyTriangles"], 8)
        data["faces"][0]["counters"]["staticRequiredFineTriangles"] += 1
        totals()
        with self.assertRaisesRegex(ValueError, "Static Build decode categories"):
            profile.build_frame(row, "diagnostic")

    def test_static_hzb_reject_requires_a_tested_page(self):
        row = add_build(frame(1))
        data = row["shadow"]["gpuBuildDiagnostics"]
        data["version"] = 5
        for face in data["faces"]:
            counters = dict.fromkeys(profile.V5_BUILD_COUNTERS, 0)
            counters.update(face["counters"])
            counters["hzbPageTests"] = counters["hzbLevelRejects"] = counters["clusterPageHits"]
            face["counters"] = counters
        data["totals"] = {k: sum(face["counters"][k] for face in data["faces"]) for k in profile.V5_BUILD_COUNTERS}
        self.assertGreater(profile.build_frame(row, "diagnostic")["hzbLevelRejects"], 0)
        data["faces"][0]["counters"]["hzbPageTests"] = 0
        with self.assertRaisesRegex(ValueError, "Static HZB"):
            profile.build_frame(row, "diagnostic")

    def test_hierarchy_substage_is_inclusive_and_optional(self):
        row = frame(1)
        for index, section in list(enumerate(row["nodes"][0]["sections"])):
            if section["name"] == "VSM build":
                row["nodes"][0]["sections"].append({"name": "VSM build page hierarchy",
                    "parent": index, "cpuOnly": False, "gpuMs": .1})
        result = profile.build_substage_frame(row)
        self.assertAlmostEqual(result["hierarchyMs"], .2)
        self.assertEqual(result["buildMs"], 2.)
        add_substages(row)
        self.assertAlmostEqual(profile.build_substage_frame(row)["hierarchyMs"], .2)

    def test_old_packages_do_not_claim_zero_build_work(self):
        result = profile.summarize_package(self.package("diagnostic", scales=(1.,)))
        self.assertEqual(result["cases"][0]["buildDiagnosticProcessMedianSummary"], {})
        self.assertTrue(all(not row["gpuBuildDiagnosticsAvailable"] for row in result["buildDiagnosticFrames"]))
        self.assertTrue(all("clusterGroups" not in row for row in result["buildDiagnosticFrames"]))

    def test_enabled_build_requires_faces_statistics_and_all_counter_names(self):
        for missing in ("faces", "totals"):
            row = add_build(frame(1))
            del row["shadow"]["gpuBuildDiagnostics"][missing]
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, "Missing"):
                profile.build_frame(row, "diagnostic")
        row = add_build(frame(1))
        del row["shadow"]["statistics"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            profile.build_frame(row, "diagnostic")
        row = add_build(frame(1))
        del row["shadow"]["gpuBuildDiagnostics"]["faces"][0]["counters"][profile.BUILD_COUNTERS[-1]]
        with self.assertRaisesRegex(ValueError, "malformed"):
            profile.build_frame(row, "diagnostic")

    def test_build_diagnostics_reject_timing_and_stale_disabled_data(self):
        row = add_build(frame(1))
        with self.assertRaisesRegex(ValueError, "ordinary timing"):
            profile.build_frame(row, "timing")
        row["shadow"]["gpuBuildDiagnostics"]["enabled"] = False
        with self.assertRaisesRegex(ValueError, "stale"):
            profile.build_frame(row, "diagnostic")
        for invalid in (None, {"version": True, "enabled": True}, {"version": 8, "enabled": True}):
            row["shadow"]["gpuBuildDiagnostics"] = invalid
            with self.subTest(schema=invalid), self.assertRaisesRegex(ValueError, "schema"):
                profile.build_frame(row, "diagnostic")

    def test_build_diagnostic_face_identity_and_totals(self):
        for key, value in (("face", 0), ("face", 6), ("lightIndex", 1)):
            row = add_build(frame(1))
            row["shadow"]["gpuBuildDiagnostics"]["faces"][1][key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "malformed"):
                profile.build_frame(row, "diagnostic")
        row = add_build(frame(1))
        row["shadow"]["gpuBuildDiagnostics"]["totals"]["clusterGroups"] += 1
        with self.assertRaisesRegex(ValueError, "totals disagree"):
            profile.build_frame(row, "diagnostic")

    def test_build_unsigned_u64_and_total_overflow(self):
        for value in (-1, True, 1.5, 1 << 64):
            row = add_build(frame(1))
            row["shadow"]["gpuBuildDiagnostics"]["faces"][0]["counters"]["clusterGroups"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "unsigned GPU counter"):
                profile.build_frame(row, "diagnostic")
        row = add_build(frame(1))
        for face in row["shadow"]["gpuBuildDiagnostics"]["faces"]:
            face["counters"]["clusterGroups"] = (1 << 32) + 7
        self.assertEqual(profile.build_frame(retotal_build(row), "diagnostic")["clusterGroups"], (1 << 33) + 14)
        for face in row["shadow"]["gpuBuildDiagnostics"]["faces"]:
            face["counters"]["clusterGroups"] = 1 << 63
        with self.assertRaisesRegex(ValueError, "overflow uint64"):
            profile.build_frame(retotal_build(row), "diagnostic")

    def test_build_group_level_and_outcome_relations(self):
        for field, value, error in (("clusterBoundsValidGroups", 4, "surviving <= valid"),
                ("clusterSurvivingGroups", 3, "surviving <= valid"),
                ("clusterLevelTests", 7, "clipmap count"), ("clusterPageHits", 2, "partition"),
                ("clusterPageScan1", 2, "partition")):
            row = add_build(frame(1))
            row["shadow"]["gpuBuildDiagnostics"]["faces"][0]["counters"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                profile.build_frame(retotal_build(row), "diagnostic")
        row = add_build(frame(1))
        counters = row["shadow"]["gpuBuildDiagnostics"]["faces"][0]["counters"]
        counters["clusterPageScan0"] -= 1
        counters["clusterPageScan1"] += 1
        with self.assertRaisesRegex(ValueError, "zero-scan"):
            profile.build_frame(retotal_build(row), "diagnostic")

    def test_build_histogram_weighted_bounds_and_last_bin_cap(self):
        for value in (14, 27):
            row = add_build(frame(1))
            row["shadow"]["gpuBuildDiagnostics"]["faces"][0]["counters"]["clusterPageTests"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "scan-length bounds"):
                profile.build_frame(retotal_build(row), "diagnostic")
        row = add_build(frame(1))
        for stats, face in zip(row["shadow"]["statistics"], row["shadow"]["gpuBuildDiagnostics"]["faces"]):
            stats[11] = 1
            face["counters"] = dict.fromkeys(profile.BUILD_COUNTERS, 0)
            face["counters"].update(clusterGroups=1, clusterBoundsValidGroups=1, clusterSurvivingGroups=1,
                clusterLevelTests=1, clusterPageHits=1, clusterPageTests=16384, clusterPageScan16384Plus=1)
        self.assertEqual(profile.build_frame(retotal_build(row), "diagnostic")["clusterPageTests"], 32768)
        row["shadow"]["gpuBuildDiagnostics"]["faces"][0]["counters"]["clusterPageTests"] = 16385
        with self.assertRaisesRegex(ValueError, "maximum 16384"):
            profile.build_frame(retotal_build(row), "diagnostic")

    def test_build_inactive_or_zero_dirty_faces_are_zero_but_disabled_culling_is_available(self):
        for index, value in ((10, 0), (14, 1), (16, 0)):
            row = add_build(frame(1))
            row["shadow"]["statistics"][0][index] = value
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "Inactive or zero-dirty"):
                profile.build_frame(row, "diagnostic")
        row = add_build(frame(1))
        for face in row["shadow"]["gpuBuildDiagnostics"]["faces"]:
            face["counters"] = dict.fromkeys(profile.BUILD_COUNTERS, 0)
        result = profile.build_frame(retotal_build(row), "diagnostic")
        self.assertTrue(result["gpuBuildDiagnosticsAvailable"])
        self.assertEqual(result["clusterGroups"], 0)

    def test_partially_missing_build_readback_is_rejected(self):
        package = self.package("diagnostic", scales=(1.,))
        self.mutate_capture(package, lambda data: add_build(data["cases"][0]["frames"][0]))
        with self.assertRaisesRegex(ValueError, "missing declared frame readback"):
            profile.summarize_package(package)

    def test_static_transition_can_visit_clusters_without_composite_fine_work(self):
        row = add_build(frame(1))
        shadow = row["shadow"]
        shadow["statistics"][0][16] = 0
        face = shadow["gpuBuildDiagnostics"]["faces"][0]
        cache_face = {"lightIndex": face["lightIndex"], "face": face["face"],
                      "counters": {"staticDirtyFinePages": 0, "staticDirtyCoarsePages": 0}}
        shadow["cacheDiagnostics"] = {"faces": [cache_face]}
        for key in cache_face["counters"]:
            with self.subTest(key=key):
                cache_face["counters"][key] = 1
                self.assertTrue(profile.build_frame(row, "diagnostic")["gpuBuildDiagnosticsAvailable"])
                cache_face["counters"][key] = 0
        cache_face["face"] = face["face"] + 1
        cache_face["counters"]["staticDirtyFinePages"] = 2
        with self.assertRaisesRegex(ValueError, "Inactive or zero-dirty"):
            profile.build_frame(row, "diagnostic")

    def test_declared_build_readback_cannot_be_entirely_missing(self):
        package = self.package("diagnostic", scales=(1.,))
        self.mutate_capture(package, lambda data: data["cases"][0].update(gpuBuildDiagnostics=True))
        with self.assertRaisesRegex(ValueError, "Declared GPU build diagnostics are missing"):
            profile.summarize_package(package)

    def test_build_report_exports_separate_diagnostic_rows_and_histogram(self):
        package = self.package("diagnostic", scales=(1.,))
        self.mutate_capture(package, lambda data: [add_build(row) for row in data["cases"][0]["frames"]])
        timing = self.package("timing", scales=(1.,))
        result = profile.summarize_package(package)
        self.assertEqual(result["processes"][0]["buildDiagnosticFrames"], 3)
        self.assertEqual(result["cases"][0]["buildDiagnosticProcessMedianSummary"]["clusterPageTests"]["median"], 30)
        self.assertEqual(len(result["buildDiagnosticFaces"]), 8)
        before = profile.acceptance.digest(package / "Manifest.json")
        output = self.root / "report"
        profile.report(SimpleNamespace(source=timing, output=output, diagnostic=package))
        rows = profile.acceptance.read(output / "BuildDiagnosticFrames.json")
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["mode"] == "diagnostic" and row["package"] == "Diagnostic" for row in rows))
        self.assertTrue((output / "BuildDiagnosticFrames.csv").exists())
        self.assertTrue((output / "BuildDiagnosticFaces.csv").exists())
        self.assertTrue((output / "Diagnostic-1-build-histogram.png").exists())
        self.assertFalse((output / "Primary-1-build-histogram.png").exists())
        self.assertEqual(before, profile.acceptance.digest(package / "Manifest.json"))


if __name__ == "__main__":
    unittest.main()
