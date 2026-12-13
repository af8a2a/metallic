"""CPU regressions for the fixed VSM Mark tile experiment."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/Perf"))
import VirtualShadowMapMarkTiles as tiles
from TestVirtualShadowMapGPUProfile import add_detailed_markers, frame


def mixed_frame():
    row = frame(32, faces=9)
    add_detailed_markers(row)
    row.update(extentObservedThisFrame=True, actualRenderWidth=768, actualRenderHeight=512)
    entries = [dict(index=i, kind=kind, status=1, faceCount=6 if kind == 2 else 1)
               for i, kind in enumerate((0, 0, 2, 1))]
    counters = dict.fromkeys(tiles.profile.WORK_COUNTERS_BY_VERSION[7], 0)
    faces = []
    for entry in entries:
        for side in range(6):
            count = int(side < entry["faceCount"])
            faces.append(dict(lightIndex=entry["index"], face=side, counters=dict(counters, markReceiverDispatches=count)))
    row["shadow"] = dict(header=dict(count=4, capacity=4, admittedCount=4, budgetDroppedCount=0), entries=entries,
                         gpuWork=dict(version=7, enabled=True, faces=faces, totals=dict(counters, markReceiverDispatches=9)))
    return row


class MarkTilesTests(unittest.TestCase):
    def test_reject_renderer_ignoring_shadow_start(self):
        frames = [dict(frame=i, shadow=dict(header=dict(admittedCount=int(i >= 16)))) for i in range(32)]
        case = dict(id="Sponza", spec=dict(shadowStartFrame=16), frames=frames)
        tiles.verify_shadow_start(case, 16)
        with self.assertRaisesRegex(ValueError, "Mixed shadow admission"):
            tiles.verify_shadow_start(dict(case, id="Mixed"), 16)
        frames[0]["shadow"]["header"]["admittedCount"] = 1
        with self.assertRaisesRegex(ValueError, "shadow admission"):
            tiles.verify_shadow_start(case, 16)

    def test_reference_compares_raw_images_and_per_face_counts(self):
        row = mixed_frame()
        row["shadow"].update(statistics=[], budgetDiagnostics={}, resolutionDiagnostics=[])
        a = dict(frames=[row], captures=[dict(frame=0, rawImages={"Shadows.shadows": dict(rawSha256="first")})])
        b = deepcopy(a)
        faces = b["frames"][0]["shadow"]["gpuWork"]["faces"]
        faces[0]["counters"]["markPageRequests"] += 1
        tiles.verify_reference(a, b)
        faces[0]["counters"]["markLevelTests"] += 1
        with self.assertRaisesRegex(ValueError, "markLevelTests"):
            tiles.verify_reference(a, b)
        b["captures"][0]["rawImages"]["Shadows.shadows"]["rawSha256"] = "second"
        with self.assertRaisesRegex(ValueError, "Shadows.shadows"):
            tiles.verify_reference(a, b)

    def test_reference_gate_precedes_timing_and_keeps_original_reports_readable(self):
        self.assertEqual(len(list(tiles.schedule(tiles.ORIGINAL_POLICY))), 8)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "experiment"
            with mock.patch.object(tiles.acceptance, "run") as run, \
                    mock.patch.object(tiles, "report", side_effect=ValueError("different reference")):
                with self.assertRaisesRegex(ValueError, "different reference"):
                    tiles.replay(None, output)
            self.assertEqual([c.args[0].output.name for c in run.call_args_list],
                             ["check-Sponza", "repeat-Sponza", "check-Mixed", "repeat-Mixed"])
            for name in tiles.SCENES:
                for mode in ("diagnostic", "timing"):
                    case = tiles.acceptance.read(output / "inputs" / f"{name}-{mode}.json")["cases"][0]
                    self.assertEqual(case["shadowStartFrame"], 16)

    def test_same_receiver_count_different_distribution(self):
        depth = np.zeros((8, 16), dtype=np.float32)
        depth[0, 6:8] = 1
        left = tiles.count_tiles(depth, 1, 1)
        depth[0, 6], depth[0, 8] = 0, 1
        both = tiles.count_tiles(depth, 1, 1)
        self.assertEqual(left["receivers"], both["receivers"])
        self.assertEqual((left["empty"], both["empty"]), (1, 0))
        self.assertEqual(left["netPercent"], -50)

    def test_tail_pixels_and_zero_clear(self):
        depth = np.zeros((9, 17), dtype=np.float32)
        depth[8, 16] = np.finfo(np.float32).tiny
        counts = tiles.count_tiles(depth, 1, 1)
        self.assertEqual((counts["tiles"], counts["empty"], counts["receivers"]), (6, 5, 1))
        for bad in (np.nan, np.inf, -0.1, 1.01):
            depth[8, 16] = bad
            with self.assertRaises(ValueError):
                tiles.count_tiles(depth, 1, 1)

    def test_cross_light_and_extra_point_faces_are_disjoint(self):
        depth = np.zeros((512, 768), dtype=np.float32)
        depth[0, 0] = 1
        result = tiles.diagnostic_frame(mixed_frame(), depth, "Mixed")
        n = 96 * 64
        self.assertEqual(result["groups"], n * 9)
        self.assertEqual(result["crossLightRepeats"], n * 3)
        self.assertEqual(result["sameLightExtraFaces"], n * 5)
        self.assertEqual(result["netGroups"], (n - 1) * 9 - n)

    def test_multi_light_model_counts_admitted_lights_instead_of_point_faces(self):
        depth = np.zeros((8, 16), dtype=np.float32)
        depth[0, 0] = 1
        point = tiles.count_tiles(depth, 1, 6)
        self.assertEqual(point["netGroups"], 4)
        self.assertEqual((point["multiLightNetGroups"], point["multiLightNetPercent"]), (0, 0))
        pair = tiles.count_tiles(depth, 2, 7)
        self.assertEqual(pair["multiLightNetGroups"], 5)
        self.assertEqual(pair["multiLightNetPercent"], pair["netPercent"])
        self.assertEqual(tiles.count_tiles(np.ones_like(depth), 2, 2)["multiLightNetPercent"], -50)

    def test_baseline_rejects_list_even_with_all_dispatches_present(self):
        row = mixed_frame()
        sections = row["nodes"][0]["sections"]
        first = next(i for i, s in enumerate(sections) if s["name"] == "VSM mark")
        sections.append(dict(name="VSM list generation", parent=first, gpuMs=0.1, cpuOnly=False))
        with self.assertRaisesRegex(ValueError, "tile list generation"):
            tiles.mark_frame(row, 9)

    def test_check_each_directional_even_when_total_matches(self):
        row = mixed_frame()
        faces = row["shadow"]["gpuWork"]["faces"]
        faces[0]["counters"]["markReceiverDispatches"] = 2
        faces[6]["counters"]["markReceiverDispatches"] = 0
        depth = np.zeros((512, 768), dtype=np.float32)
        depth[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "receiver mismatch"):
            tiles.diagnostic_frame(row, depth, "Mixed")

    def test_missing_dispatch_cannot_be_inferred_from_light_table(self):
        row = mixed_frame()
        sections = row["nodes"][0]["sections"]
        sections.remove(next(s for s in sections if s["name"] == "VSM mark dispatch"))
        with self.assertRaisesRegex(ValueError, "per-face Mark dispatch"):
            tiles.mark_frame(row, 9)

    def test_incomplete_or_repeated_capture_window(self):
        for indices in (range(32, 63), [32] * 32):
            with self.assertRaisesRegex(ValueError, "final 32"):
                tiles.analyze_view(dict(captures=[dict(frame=i) for i in indices]), Path("."))

    def test_diagnostic_requires_clean_validation_log(self):
        for failed, messages in ((True, []), (False, ["validation warning"])):
            log = dict(captureFailed=failed, count=len(messages), messages=messages)
            data = dict(cases=[{}], validationMessages=log)
            with mock.patch.object(tiles.profile, "load_package", return_value=(None, [(1, None, data)])):
                with self.assertRaisesRegex(ValueError, "validation log"):
                    tiles.load_case(Path("check-Mixed"), "Mixed", "diagnostic")

    def test_gate_uses_median_net_groups_and_leaves_time_unknown(self):
        samples = [dict(frame=i, netPercent=24 if i < 48 else 26) for i in range(32, 64)]
        case = dict(id="Mixed", frames=[dict(actualRenderWidth=1, actualRenderHeight=1)] * 64,
                    captures=[dict(frame=i) for i in range(32, 64)])
        with tempfile.TemporaryDirectory() as tmp:
            np.ones((1, 1), dtype="<f4").tofile(Path(tmp) / "depth")
            image = {"VBuffer.depth": dict(file="depth", height=1, width=1)}
            with mock.patch.object(tiles, "raw_images", return_value=image), \
                    mock.patch.object(tiles, "diagnostic_frame", side_effect=samples):
                result = tiles.analyze_view(case, Path(tmp))
        self.assertEqual(result["medians"]["netPercent"], 25)
        self.assertTrue(result["proposeAB"])
        self.assertIsNone(result["emptySetupTimePercent"])

    def test_budget_precedes_capture_and_cannot_be_rewritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "experiment"
            with mock.patch.object(tiles.acceptance, "run", side_effect=RuntimeError("stop before launch")):
                with self.assertRaisesRegex(RuntimeError, "stop before launch"):
                    tiles.replay(None, out)
            budget = out / "Budget.json"
            self.assertEqual(tiles.acceptance.read(budget), tiles.POLICY)
            tiles.acceptance.save(budget, dict(tiles.POLICY, Y=0))
            with self.assertRaisesRegex(ValueError, "thresholds"):
                tiles.report(out)
            with self.assertRaises(FileExistsError):
                tiles.prepare_cases(out)


if __name__ == "__main__":
    unittest.main()
