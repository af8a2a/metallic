"""Small metadata and evidence regressions for VerifyZorahFullCook.py."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from VerifyZorahFullCook import geometry_key, source_coverage, verify, reference_size_comparison


class VerifyZorahFullCookTests(unittest.TestCase):
    def test_reference_cache_size_boundaries(self):
        for actual, accepted in ((94, False), (95, True), (100, True), (105, True), (106, False)):
            self.assertEqual(reference_size_comparison(actual, 100)["withinFivePercent"], accepted)
        self.assertFalse(reference_size_comparison(95, 101)["withinFivePercent"])
        self.assertTrue(reference_size_comparison(96, 101)["withinFivePercent"])
        self.assertTrue(reference_size_comparison(106, 101)["withinFivePercent"])
        self.assertFalse(reference_size_comparison(107, 101)["withinFivePercent"])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="MetallicFullCookVerify-")
        self.addCleanup(self.directory.cleanup)
        base = Path(self.directory.name)
        self.source = base / "source.gltf"
        self.manifest = base / "cook.json"
        self.asset = base / "cook.bin"
        self.asset.write_bytes(b"cook")
        primitive = {"attributes": {"POSITION": 0, "NORMAL": 2}, "indices": 1, "material": 0}
        material_variant = {**deepcopy(primitive), "material": 1}
        index_variant = {**deepcopy(primitive), "indices": 5}
        self.root = {
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 5]}],
            "accessors": [{"count": 4, "type": "VEC3"}, {"count": 6, "type": "SCALAR"},
                          {"count": 4, "type": "VEC3"}, {"count": 3, "type": "VEC3"},
                          {"count": 2, "type": "VEC3"}, {"count": 3, "type": "SCALAR"}],
            "meshes": [{"primitives": [primitive]}, {"primitives": [deepcopy(primitive)]},
                       {"primitives": [material_variant]}, {"primitives": [index_variant]}],
            "nodes": [
                {"mesh": 0, "children": [1], "extensions": {"EXT_mesh_gpu_instancing": {"attributes": {"TRANSLATION": 3}}}},
                {"mesh": 2, "children": [2], "extras": {"visible": False}},
                {"mesh": 1, "children": [3], "extensions": {"EXT_mesh_gpu_instancing": {"attributes": {"SCALE": 4}}}},
                {"mesh": 3}, {"mesh": 3},  # Node 4 is outside the selected scene.
                {"mesh": 0}],
        }
        self.report = {
            "status": "complete", "source": str(self.source), "asset": str(self.asset),
            "fileBytes": 4, "cookRevision": 3, "payloadValidation": "all-pages",
            "primitives": 3, "instances": 8, "groups": 3, "pages": 3,
            "levels": {"0": {"triangles": 5}}, "terminalPages": [0, 1, 2],
            "terminalPageCount": 3, "terminalInstanceGroups": 8, "terminalInstanceClusters": 8,
            "geometries": [
                {"primitive": 0, "sourcePrimitive": 0, "instances": 6, "groups": 1, "levels": 1, "terminalGroups": 1},
                {"primitive": 1, "sourcePrimitive": 2, "instances": 1, "groups": 1, "levels": 1, "terminalGroups": 1},
                {"primitive": 2, "sourcePrimitive": 3, "instances": 1, "groups": 1, "levels": 1, "terminalGroups": 1}],
            "rootCutAudit": {"rootPages": 3, "rootClusters": 3, "rootTriangles": 5, "rootBytes": 768,
                             "rootInstanceGroups": 8, "rootInstanceClusters": 8,
                             "primitivesByRootBytes": [
                {"primitive": 0, "sourcePrimitive": 0, "instances": 6, "material": 0, "lod0Triangles": 2,
                 "rootPages": 1, "rootClusters": 1, "rootTriangles": 2, "rootBytes": 256},
                {"primitive": 1, "sourcePrimitive": 2, "instances": 1, "material": 1, "lod0Triangles": 2,
                 "rootPages": 1, "rootClusters": 1, "rootTriangles": 2, "rootBytes": 256},
                {"primitive": 2, "sourcePrimitive": 3, "instances": 1, "material": 0, "lod0Triangles": 1,
                 "rootPages": 1, "rootClusters": 1, "rootTriangles": 1, "rootBytes": 256}]}}

    def run_verify(self, *, expected_geometries=3, cook_revision=3, lod_events=None):
        self.source.write_text(json.dumps(self.root), encoding="utf-8")
        self.manifest.write_text(json.dumps(self.report), encoding="utf-8")
        return verify(self.source, self.manifest, expected_geometries=expected_geometries,
                      expected_instances=8, cook_revision=cook_revision, lod_events=lod_events)

    def test_material_independent_geometry_keeps_instance_materials(self):
        coverage = source_coverage(self.root, share_materials=True)
        self.assertEqual(coverage["geometryCount"], 2)
        self.assertEqual(coverage["sourceTriangles"], 3)
        self.assertEqual(coverage["instanceCount"], 8)
        shared = coverage["geometryMappings"][0]
        self.assertEqual(shared["sourceAliases"], [0, 1, 2])
        self.assertEqual(shared["instanceMaterials"], {"0": 6, "1": 1})

    def use_shared_geometry(self):
        self.report.update(cookRevision=4, groups=2, pages=2, primitives=2, terminalPages=[0, 1],
                           terminalPageCount=2, compactShadingAttributes=True, terminalPageBytesAligned256=768)
        self.report["levels"]["0"]["triangles"] = 3
        geometries = self.report["geometries"]
        del geometries[1]
        geometries[0].update(instances=7, instanceMaterials={"1": 1, "0": 6})
        geometries[1].update(primitive=1, instanceMaterials={"0": 1})
        audit = self.report["rootCutAudit"]
        audit.update(rootPages=2, rootClusters=2, rootTriangles=3)
        rows = audit["primitivesByRootBytes"]
        del rows[1]
        rows[0].update(instances=7, rootBytes=512)
        rows[1].update(primitive=1)

    def test_shared_roots_are_charged_once_to_the_actual_material_set(self):
        self.use_shared_geometry()
        result = self.run_verify(expected_geometries=2, cook_revision=4)
        self.assertEqual(result["status"], "verified", result)
        cost = result["rootFootprint"]
        self.assertIs(cost["compactShadingAttributes"], True)
        self.assertEqual((cost["sharedPrimitives"], cost["sharedBytes"], cost["exclusiveBytes"]), (1, 512, 256))
        self.assertEqual([(g["materials"], g["rootBytes"], g["instances"], g["primitives"])
                          for g in cost["materialSetsByRootBytes"]], [([0, 1], 512, 7, [0]), ([0], 256, 1, [1])])

    def lod_events(self):
        events = []
        for index, row in enumerate(self.report["rootCutAudit"]["primitivesByRootBytes"]):
            triangles = row["rootTriangles"]
            row["rootLevels"] = {"0": {"pages": 1, "clusters": 1, "triangles": triangles}}
            depth = {"depth": 0, "inputGroups": 1, "simplificationAttempts": int(index != 2),
                     "emptyResultGroups": int(index == 0), "noReductionGroups": int(index == 1),
                     "terminalGroups": 1, "terminalClusters": 1, "terminalTriangles": triangles}
            events.append({"phase": "complete", "completedGeometries": index + 1,
                           "sourcePrimitive": row["sourcePrimitive"], "mesh": row["sourcePrimitive"], "primitive": 0,
                           "groups": 1, "triangles": triangles,
                           "lodDiagnostics": {"sourceTriangles": triangles, "depths": [depth]}})
        return events

    def verify_lod(self, events):
        path = self.manifest.with_suffix(".events.jsonl")
        path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        return self.run_verify(lod_events=path)

    def test_lod_stops_require_all_completed_geometries_across_resumes(self):
        events = self.lod_events()
        result = self.verify_lod([events[0], {"phase": "decode"}, *events[1:]])
        self.assertEqual(result["status"], "verified", result)
        audit = result["lodStopAudit"]
        self.assertEqual(audit["terminalGroupsByReason"], {"singleCluster": 1, "emptyResult": 1, "noReduction": 1})
        self.assertEqual(audit["primitivesByRootBytes"][1]["terminalGroupsByReason"]["noReduction"], 1)
        self.assertEqual(result["rootFootprint"]["materialSetsByRootBytes"][0]["terminalGroupsByReason"],
                         {"singleCluster": 1, "emptyResult": 1, "noReduction": 0})
        del events[-1]["lodDiagnostics"]
        for partial in (events, events[:-1], []):
            with self.subTest(length=len(partial)):
                result = self.verify_lod(partial)
                self.assertEqual(result["status"], "incomplete", result)
                self.assertNotIn("lodStopAudit", result)

    def test_checkpoint_replay_must_match_and_advance(self):
        events = self.lod_events()
        prefix = self.manifest.with_suffix(".original.jsonl")
        resumed = self.manifest.with_suffix(".resumed.jsonl")

        def check(first, second):
            for path, rows in ((prefix, first), (resumed, second)):
                path.write_text("".join(json.dumps(event) + "\n" for event in rows), encoding="utf-8")
            return self.run_verify(lod_events=[prefix, resumed])

        first = events[:2]
        second = [dict(deepcopy(events[1]), elapsedSeconds=1.5, peakPrivateBytes=1000), events[2]]
        result = check(first, second)
        self.assertEqual(result["status"], "verified", result)
        audit = result["lodStopAudit"]
        self.assertEqual([(r["replayed"], r["added"]) for r in audit["eventFiles"]], [(0, 2), (1, 1)])
        self.assertEqual(sum(audit["terminalGroupsByReason"].values()), 3)
        self.assertEqual(check(first, events[2:])["status"], "verified")
        self.assertEqual(check(events[:1], events[2:])["status"], "failed")
        self.assertEqual(check(events, events)["status"], "failed")
        self.assertEqual(check(first, [dict(second[0], payloadBytes=123), events[2]])["status"], "failed")
        second[0]["lodDiagnostics"]["depths"][0]["noReductionGroups"] = 0
        self.assertEqual(check(first, second)["status"], "failed")

    def test_lod_stops_reject_duplicate_identity_and_inconsistent_depths(self):
        events = self.lod_events()
        self.assertEqual(self.verify_lod(events + events)["status"], "failed")
        for field, value in (("completedGeometries", True), ("mesh", 1), ("sourcePrimitive", 1),
                             ("groups", 2), ("inputGroups", 2), ("terminalTriangles", 1), ("depth", 1),
                             ("terminalClusters", True), ("noReductionGroups", 1),
                             ("simplificationAttempts", 0), ("emptyResultGroups", 0)):
            with self.subTest(field=field):
                changed = deepcopy(events)
                record = changed[0]
                if field not in record:
                    record = record["lodDiagnostics"]["depths"][0]
                record[field] = value
                result = self.verify_lod(changed)
                self.assertEqual(result["checks"]["lodStopCoverage"], "failed", result)
                self.assertNotIn("lodStopAudit", result)

    def test_mismatched_root_cost_or_bindings_are_rejected(self):
        self.use_shared_geometry()
        original = self.report
        for field, value in (("instanceMaterials", {"0": 6, "1": True}), ("instanceMaterials", {"0": 7}),
                             ("terminalPageBytesAligned256", 512), ("compactShadingAttributes", 1),
                             ("rootBytes", 513), ("rootBytes", 512.0), ("rootClusters", True)):
            with self.subTest(field=field, value=value):
                self.report = deepcopy(original)
                if field == "instanceMaterials":
                    self.report["geometries"][0][field] = value
                elif field in self.report:
                    self.report[field] = value
                else:
                    audit = self.report["rootCutAudit"]
                    audit["primitivesByRootBytes"][0][field] = value
                    if field == "rootBytes":
                        audit[field] = self.report["terminalPageBytesAligned256"] = value + 256
                result = self.run_verify(expected_geometries=2, cook_revision=4)
                self.assertEqual(result["checks"]["geometryAndInstanceCoverage"], "failed", result)
                self.assertNotIn("rootFootprint", result)

    def test_hierarchical_instancing_dedup_and_noninstanced_children(self):
        result = self.run_verify()
        self.assertEqual(result["status"], "verified", result)
        self.assertEqual(result["sourcePrimitiveCount"], 4)
        self.assertEqual(result["sourceTriangles"], 5)
        self.assertEqual(result["instancedSourceTriangles"], 15)
        self.assertEqual(result["selectedSceneNodes"], 5)
        self.assertEqual(result["gpuInstancingNodeVisits"], 2)
        self.assertEqual([g["instances"] for g in result["geometryMappings"]], [6, 1, 1])
        self.assertEqual(result["geometryMappings"][0]["sourceAliases"], [0, 1])
        cost = result["rootFootprint"]
        self.assertIsNone(cost["compactShadingAttributes"])
        self.assertEqual((cost["sharedBytes"], cost["exclusiveBytes"]), (0, 768))
        self.assertEqual([(g["materials"], g["rootBytes"]) for g in cost["materialSetsByRootBytes"]],
                         [([0], 512), ([1], 256)])

    def test_geometry_identity_uses_all_five_fields_and_defaults(self):
        primitive = self.root["meshes"][0]["primitives"][0]
        equivalent = {**primitive, "mode": 4, "targets": []}
        self.assertEqual(geometry_key(primitive), geometry_key(equivalent))
        for field, value in (("mode", 5), ("indices", 5), ("material", 1),
                             ("attributes", {"POSITION": 0, "NORMAL": 2, "COLOR_0": 2}),
                             ("targets", [{"POSITION": 0}])):
            with self.subTest(field=field):
                self.assertNotEqual(geometry_key(primitive), geometry_key({**primitive, field: value}))

    def test_per_geometry_triangle_swap_fails_even_when_total_matches(self):
        rows = self.report["rootCutAudit"]["primitivesByRootBytes"]
        rows[0]["lod0Triangles"], rows[2]["lod0Triangles"] = 1, 2
        result = self.run_verify()
        self.assertEqual(result["status"], "failed")
        self.assertIn("lod0Triangles mismatch", " ".join(result["failures"]))

    def test_per_geometry_instance_swap_fails_even_when_total_matches(self):
        rows = self.report["geometries"]
        rows[0]["instances"], rows[1]["instances"] = 1, 6
        result = self.run_verify()
        self.assertEqual(result["status"], "failed")
        self.assertIn("instances mismatch", " ".join(result["failures"]))

    def test_duplicate_geometry_mapping_fails(self):
        self.report["geometries"][1]["primitive"] = 0
        self.assertEqual(self.run_verify()["status"], "failed")

    def test_missing_lod0_evidence_is_not_a_pass(self):
        del self.report["rootCutAudit"]["primitivesByRootBytes"][1]["lod0Triangles"]
        result = self.run_verify()
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("lod0Triangles", " ".join(result["missingEvidence"]))

    def test_old_audit_can_pass_metadata_but_not_complete_verification(self):
        self.report["source"] = ""
        self.report["payloadValidation"] = "not-requested"
        result = self.run_verify()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["checks"]["geometryAndInstanceCoverage"], "passed")
        self.assertEqual(len(result["missingEvidence"]), 2)

    def test_checkpoint_and_wrong_file_size_fail(self):
        Path(str(self.asset) + ".partial").write_bytes(b"pending")
        self.assertEqual(self.run_verify()["checks"]["completedFile"], "failed")
        Path(str(self.asset) + ".partial").unlink()
        self.report["fileBytes"] = 5
        self.assertEqual(self.run_verify()["checks"]["completedFile"], "failed")

    def test_old_revision_and_empty_roots_fail(self):
        self.report["cookRevision"] = 2
        self.report["geometries"][1]["terminalGroups"] = 0
        result = self.run_verify()
        self.assertEqual(result["checks"]["cookRevision"], "failed")
        self.assertEqual(result["checks"]["geometryAndInstanceCoverage"], "failed")

    def test_cycle_and_mismatched_instance_attributes_are_rejected(self):
        self.root["nodes"][3]["children"] = [0]
        with self.assertRaisesRegex(ValueError, "Cycle"):
            source_coverage(self.root)
        del self.root["nodes"][3]["children"]
        self.root["nodes"][0]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]["SCALE"] = 4
        with self.assertRaisesRegex(ValueError, "inconsistent instance"):
            source_coverage(self.root)


if __name__ == "__main__":
    unittest.main()
