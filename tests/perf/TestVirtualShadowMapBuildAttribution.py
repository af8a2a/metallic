"""CPU-only sealed fixtures for optional build attribution; no GPU is launched."""
import datetime
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/Perf"))
import VirtualShadowMapBitset as bitset
import VirtualShadowMapBuildAttribution as attribution
import TestVirtualShadowMapBitset as fixtures
from TestVirtualShadowMapGPUProfile import add_substages

a = attribution.acceptance


def add_legacy_substages(row, compact=False):
    sections = row["nodes"][0]["sections"]
    pattern = attribution.profile.LEGACY_BUILD_SUBSTAGE_PATTERNS["compact" if compact else "direct"]
    names = {value: key for key, value in attribution.profile.BUILD_SUBSTAGES.items()}
    for index, section in list(enumerate(sections)):
        if section["name"] == "VSM build":
            for key in pattern:
                sections.append({"name": names[key], "parent": index, "cpuOnly": False,
                                 "gpuMs": section["gpuMs"] / (len(pattern) + 1)})
    return row


def add_propagate_mappings(row, fraction=0.25):
    sections = row["nodes"][0]["sections"]
    for index, section in list(enumerate(sections)):
        if section["name"] == "VSM build finalize":
            sections.append({"name": "VSM propagate mappings", "parent": index, "cpuOnly": False,
                             "gpuMs": section["gpuMs"] * fraction})
    return row


class AttributionTests(unittest.TestCase):
    setUp = fixtures.BitsetTests.setUp
    tearDown = fixtures.BitsetTests.tearDown
    seal = fixtures.BitsetTests.seal
    experiment = fixtures.BitsetTests.experiment

    def mutate(self, source, index, change):
        fixtures.BitsetTests.mutate(self, source, index, "run-1/VirtualShadowMapAcceptance.json", change)

    def source(self, *, protocol=attribution.PROTOCOL, legacy_substages=False, with_propagate=False,
               with_budget=True, name="discovery"):
        source = self.experiment("discovery", frames=96, compact=True, name=name)
        plan = a.read(source / "Plan.json")
        plan.update(protocol=protocol, frames=96, warmupFrames=32)
        a.save(source / "Plan.json", plan)
        if with_budget:
            budget = attribution.build_budget(
                "32-thread-compact",
                created=datetime.datetime(2025, 12, 31, 23, 59, 0, tzinfo=datetime.timezone.utc).isoformat(),
            )
            a.save(source / "Budget.json", budget)
        for item in plan["processes"]:
            def change(data):
                case = data["cases"][0]
                case["buildSubstageDiagnostics"] = True
                case["resolvedGraph"]["nodes"][0]["properties"]["benchmarkBuildSubstages"] = True
                for row in case["frames"]:
                    if legacy_substages:
                        add_legacy_substages(row, item["arm"] == "B")
                    else:
                        add_substages(row, item["arm"] == "B")
                    if with_propagate:
                        add_propagate_mappings(row)
            self.mutate(source, item["index"], change)
        return source

    def diagnostic_source(self, name="diagnostic"):
        source = self.experiment("diagnostic", frames=64, compact=True, name=name)
        for index in range(2):
            def change(data):
                for row in data["cases"][0]["frames"]:
                    shadow = row["shadow"]
                    for stats in shadow["statistics"]:
                        stats[24] = 320
                    shadow["totals"][24] = 320 * len(shadow["statistics"])
                    shadow["cacheDiagnostics"] = {"faces": [
                        {"lightIndex": 0, "face": face, "counters": {
                            "compositeDirtyFinePages": 12,
                            "compositeDirtyCoarsePages": 1,
                            "staticDirtyFinePages": 4,
                            "staticDirtyCoarsePages": 0,
                            "staticReusedFinePages": 300,
                        }} for face in range(len(shadow["statistics"]))
                    ]}
            self.mutate(source, index, change)
        return source

    def test_complete_sealed_attribution_preserves_aggregate_and_split_finalize(self):
        result = attribution.verify(self.source())
        self.assertEqual(result["protocol"], attribution.PROTOCOL)
        self.assertEqual(len(result["processes"]), 8)
        self.assertEqual(len(result["frames"]), 768)
        self.assertEqual(result["processes"][0]["metrics"]["buildMs"], 2.)
        self.assertIn("finalizeMs", result["processes"][0]["metrics"])
        self.assertIn("finalizePublishMs", result["processes"][0]["metrics"])
        self.assertIn("finalizeMs", result["processes"][1]["metrics"])
        self.assertIn("finalizePublishMs", result["processes"][1]["metrics"])
        self.assertNotIn("compactMs", result["processes"][0]["metrics"])
        self.assertNotIn("directMs", result["processes"][1]["metrics"])
        self.assertIn("unavailable", result["performanceAcceptance"])
        self.assertIsNotNone(result["budget"])

    def test_v2_rejects_missing_finalize_publish_substage(self):
        source = self.source(protocol=attribution.PROTOCOL, legacy_substages=True)
        with self.assertRaisesRegex(ValueError, "per-face|finalize publish"):
            attribution.verify(source)

    def test_legacy_v1_package_remains_readable_with_unavailable_publish(self):
        source = self.source(protocol=attribution.LEGACY_PROTOCOL, legacy_substages=True, with_budget=False, name="legacy-v1")
        result = attribution.verify(source)
        self.assertEqual(result["protocol"], attribution.LEGACY_PROTOCOL)
        self.assertIn("finalizeMs", result["processes"][0]["metrics"])
        self.assertNotIn("finalizePublishMs", result["processes"][0]["metrics"])
        self.assertIsNone(result["readyPageAtomics"]["armBFinalizePublishMsMedian"])
        output = self.root / "LegacyReport"
        attribution.report(source, output)
        text = (output / "report.md").read_text(encoding="utf-8")
        self.assertIn("| finalizePublishMs | unavailable | unavailable |", text)

    def test_propagate_mappings_nested_child_validated_and_reported(self):
        source = self.source(with_propagate=True, name="with-propagate")
        result = attribution.verify(source)
        self.assertIn("propagateMappingsMs", result["processes"][0]["metrics"])
        self.assertIn("propagateMappingsMs", result["processes"][1]["metrics"])
        rpa = result["readyPageAtomics"]
        self.assertIsNotNone(rpa["armBPropagateMappingsMsMedian"])
        self.assertIsNotNone(rpa["armBFinalizeKernelAndInternalSyncUpperBoundMs"])
        self.assertGreater(rpa["armBFinalizeKernelUpperBoundShareOfBuild"], 0.0)
        self.assertLess(rpa["armBFinalizeKernelUpperBoundShareOfBuild"], rpa["armBFinalizeShareOfBuild"])
        output = self.root / "PropReport"
        attribution.report(source, output)
        text = (output / "report.md").read_text(encoding="utf-8")
        self.assertIn("propagateMappingsMs *(child of finalizeMs)*", text)

        bad = self.source(with_propagate=True, name="bad-propagate")
        def inflate(data):
            sections = data["cases"][0]["frames"][32]["nodes"][0]["sections"]
            for section in sections:
                if section["name"] == "VSM propagate mappings":
                    section["gpuMs"] = 99.0
        self.mutate(bad, 0, inflate)
        with self.assertRaisesRegex(ValueError, "exceeds its owning VSM build finalize"):
            attribution.verify(bad)

    def test_ready_page_atomics_linked_diagnostic_and_reproduce(self):
        source = self.source(with_propagate=True, name="attr-linked")
        diag = self.diagnostic_source(name="diag-linked")
        result = attribution.verify(source, diagnostic=diag)
        rpa = result["readyPageAtomics"]
        self.assertTrue(rpa["diagnosticCountsAvailable"])
        self.assertEqual(rpa["diagnosticByArm"]["B"]["validMappedFinePagesMedian"], 640)
        self.assertEqual(rpa["diagnosticByArm"]["B"]["wave32ReadyPageAtomicLowerBound"], 20)
        self.assertEqual(rpa["diagnosticByArm"]["B"]["vsmCacheAddAtomicsTotalMedian"], 634)
        self.assertIn("WaveActiveSum", rpa["shaderImplementation"])
        self.assertIn("BottomOfPipe", rpa["measurementBoundary"])
        output = self.root / "LinkedReport"
        attribution.report(source, output, diagnostic=diag)
        text = (output / "report.md").read_text(encoding="utf-8")
        self.assertIn("Ready-page counting atomics and measurement boundary", text)
        self.assertIn("640.0", text)
        self.assertIn("20.0", text)
        self.assertIn("634.0", text)
        repro_out = self.root / "LinkedReportRepro"
        subprocess.run([sys.executable, "-B", str(output / "Reproduce.py"), str(repro_out)], check=True)
        self.assertTrue((repro_out / "report.md").is_file())

        bad_diag = self.diagnostic_source(name="diag-drift")
        fixtures.BitsetTests.mutate(self, bad_diag, 0, "Identity.json", lambda value: value["sources"].update(source="9" * 64))
        fixtures.BitsetTests.mutate(self, bad_diag, 1, "Identity.json", lambda value: value["sources"].update(source="9" * 64))
        with self.assertRaisesRegex(ValueError, "source, binary, protocol or scene workload"):
            attribution.verify(source, diagnostic=bad_diag)

    def test_budget_json_pre_declaration_contract_and_run_ordering(self):
        late = self.source(with_budget=False, name="late-budget")
        bad_budget = attribution.build_budget(
            "32-thread-compact",
            created=datetime.datetime(2026, 1, 2, 0, 0, 0, tzinfo=datetime.timezone.utc).isoformat(),
        )
        a.save(late / "Budget.json", bad_budget)
        with self.assertRaisesRegex(ValueError, "before the first GPU process"):
            attribution.verify(late)

        tampered = self.source(with_budget=True, name="tampered-budget")
        budget = a.read(tampered / "Budget.json")
        budget["stoppingRule"] = "add_samples_until_significant"
        a.save(tampered / "Budget.json", budget)
        with self.assertRaisesRegex(ValueError, "stopping rule"):
            attribution.verify(tampered)

        # Verify attribution.run writes Budget.json and Plan.json BEFORE invoking acceptance.run.
        prepared = attribution.prepare_cases(self.root / "PreparedCases", candidate="32-thread-compact")
        run_out = self.root / "AttributionRun"
        seen_before_first_launch = {}

        def fake_acceptance_run(args):
            if not seen_before_first_launch:
                seen_before_first_launch["budgetExists"] = (run_out / "Budget.json").is_file()
                seen_before_first_launch["planExists"] = (run_out / "Plan.json").is_file()
                seen_before_first_launch["budgetCreated"] = a.read(run_out / "Budget.json")["created"]
                seen_before_first_launch["firstStarted"] = a.read(run_out / "Processes.json")[0]["started"]
            raise RuntimeError("stop-after-check")

        with mock.patch.object(attribution.acceptance, "run", side_effect=fake_acceptance_run):
            with self.assertRaisesRegex(RuntimeError, "stop-after-check"):
                attribution.run(SimpleNamespace(
                    cases_dir=prepared / "Attribution",
                    exe=self.root / "fake.exe",
                    output=run_out,
                    budget=prepared / "Budget.json",
                    candidate="32-thread-compact",
                ))
        self.assertTrue(seen_before_first_launch["budgetExists"])
        self.assertTrue(seen_before_first_launch["planExists"])
        self.assertLessEqual(
            datetime.datetime.fromisoformat(seen_before_first_launch["budgetCreated"]),
            datetime.datetime.fromisoformat(seen_before_first_launch["firstStarted"]),
        )

    def test_prepare_cases_sponza_compatible_with_bitset_and_attribution(self):
        prepared = attribution.prepare_cases(self.root / "SponzaCases", candidate="32-thread-compact")
        budget = attribution.verify_budget(a.read(prepared / "Budget.json"))
        self.assertEqual(budget["candidate"], "32-thread-compact")
        fake_exe = self.root / "MetallicRHITestsVSM.exe"
        for phase, subdir in (("diagnostic", "Diagnostic"), ("discovery", "Timing")):
            with self.assertRaisesRegex(ValueError, "Retired VSM experiment compact-build"):
                bitset.prepare_plan(SimpleNamespace(
                    phase=phase, experiment="compact-build", cases_dir=prepared / subdir, exe=fake_exe))
        diag_spec = a.read(prepared / "Diagnostic/Diagnostic-ACases.json")
        diag_graph = a.read(prepared / "Diagnostic" / diag_spec["cases"][0]["graph"])
        diag_workload = bitset.declared_output_workload(bitset.normalized_workload(diag_spec, diag_graph, "A", compact=True))
        timing_spec = a.read(prepared / "Timing/Timing-BCases.json")
        timing_graph = a.read(prepared / "Timing" / timing_spec["cases"][0]["graph"])
        timing_workload = bitset.normalized_workload(timing_spec, timing_graph, "B", compact=True)
        self.assertEqual(timing_workload["mode"], "timing")
        attr_plan = attribution.prepare_plan(prepared / "Attribution", fake_exe)
        self.assertEqual(attr_plan["protocol"], attribution.PROTOCOL)
        self.assertEqual(
            attribution._attribution_scene_workload(attr_plan["workload"]),
            attribution._attribution_scene_workload(diag_workload),
        )

    def test_v7_diagnostic_work_excludes_receiver_mask_atomic_ors_only(self):
        diag = self.diagnostic_source(name="diag-v7-work")
        for index in range(2):
            def upgrade_v7(data, proc_index=index):
                for row in data["cases"][0]["frames"]:
                    work = row["shadow"]["gpuWork"]
                    work["version"] = 7
                    for face in work["faces"]:
                        for counter in attribution.profile.WORK_COUNTERS_BY_VERSION[7]:
                            face["counters"].setdefault(counter, 10)
                        if proc_index == 1:
                            face["counters"]["markReceiverMaskAtomicOrs"] += 219
                    work["totals"] = {
                        counter: sum(face["counters"][counter] for face in work["faces"])
                        for counter in attribution.profile.WORK_COUNTERS_BY_VERSION[7]
                    }
            self.mutate(diag, index, upgrade_v7)
        result = bitset.verify_experiment(diag)
        counters = result["diagnosticReceipts"]["stableWorkCounters"][0]["faces"][0]["counters"]
        self.assertNotIn("markPageRequests", counters)
        self.assertNotIn("markReceiverMaskAtomicOrs", counters)
        self.assertEqual(len(counters), len(attribution.profile.WORK_COUNTERS_BY_VERSION[7]) - 2)

        def break_deterministic(data):
            work = data["cases"][0]["frames"][16]["shadow"]["gpuWork"]
            work["faces"][0]["counters"]["buildDecodedTriangles"] += 1
            work["totals"]["buildDecodedTriangles"] += 1
        self.mutate(diag, 1, break_deterministic)
        with self.assertRaisesRegex(ValueError, "mismatch after input verification"):
            bitset.verify_experiment(diag)

    def test_requires_declared_split_and_exact_budget(self):
        value = fixtures.graph("A", "timing", compact=True)
        with self.assertRaisesRegex(ValueError, "benchmarkBuildSubstages"):
            attribution.normalized_workload(fixtures.spec("timing", frames=96), value, "A")
        value["nodes"][0]["properties"]["benchmarkBuildSubstages"] = True
        with self.assertRaisesRegex(ValueError, "96 frames"):
            attribution.normalized_workload(fixtures.spec("timing"), value, "A")
        attribution.normalized_workload(fixtures.spec("timing", frames=96), value, "A")

    def test_missing_measured_or_declared_substages_rejected(self):
        source = self.source()
        self.mutate(source, 1, lambda data: data["cases"][0].update(buildSubstageDiagnostics=False))
        with self.assertRaisesRegex(ValueError, "declaration"):
            attribution.verify(source)

    def test_canonical_input_drift_rejected(self):
        source = self.source()
        self.mutate(source, 1, lambda data: data["cases"][0]["frames"][32]["streaming"][0].update(residentPages=6))
        with self.assertRaisesRegex(ValueError, "streaming inputs drift"):
            attribution.verify(source)

    def test_work_counters_rejected(self):
        source = self.source()
        self.mutate(source, 1, lambda data: data["cases"][0].update(gpuWorkDiagnostics=True))
        with self.assertRaisesRegex(ValueError, "workload counter"):
            attribution.verify(source)

    def test_source_identity_drift_rejected(self):
        source = self.source()
        fixtures.BitsetTests.mutate(self, source, 1, "Identity.json", lambda value: value["sources"].update(source="3" * 64))
        with self.assertRaisesRegex(ValueError, "source/binary identity"):
            attribution.verify(source)

    def test_measured_branch_mismatch_rejected(self):
        source = self.source()
        def change(data):
            for row in data["cases"][0]["frames"]:
                sections = row["nodes"][0]["sections"]
                sections[:] = [section for section in sections if section["name"] not in attribution.profile.BUILD_SUBSTAGES]
                add_substages(row, compact=False)
        self.mutate(source, 1, change)
        with self.assertRaisesRegex(ValueError, "Measured build branch"):
            attribution.verify(source)

    def test_report_protects_source_and_emits_reproducible_plot(self):
        source = self.source()
        with self.assertRaisesRegex(ValueError, "outside"):
            attribution.report(source, source / "Report")
        before = a.digest(source / "process-01-A/Manifest.json")
        output = self.root / "Report"
        attribution.report(source, output)
        for name in ("BuildAttribution.png", "Frames.csv", "ProcessMedians.csv", "Summary.json", "ReportTools.json", "Reproduce.py"):
            self.assertTrue((output / name).exists(), name)
        self.assertEqual(before, a.digest(source / "process-01-A/Manifest.json"))


if __name__ == "__main__":
    unittest.main()
