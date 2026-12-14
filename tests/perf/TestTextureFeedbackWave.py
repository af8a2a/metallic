"""Unit tests for Tools/Perf/MeasureTextureFeedbackWave.py."""
from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/Perf"))

import MeasureTextureFeedbackWave as mtfw


class TestTextureFeedbackWaveHarness(unittest.TestCase):
    def test_ktx2_writer_satisfies_engine_parser_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.ktx2"
            mtfw.write_ktx2_file(path, 64, 32, mtfw.VK_FORMAT_BC7_SRGB, (200, 100, 50, 255), (80, 120, 160, 255))
            blob = path.read_bytes()
            self.assertGreaterEqual(len(blob), 80)
            self.assertEqual(blob[:12], mtfw.KTX2_MAGIC)
            vk_fmt, type_size, w, h, depth, layers, faces, mips, supercomp = struct.unpack_from("<9I", blob, 12)
            self.assertEqual((vk_fmt, type_size, w, h, depth, layers, faces, mips, supercomp),
                             (146, 1, 64, 32, 0, 0, 1, 7, 0))
            dfd_off, dfd_len, kv_off, kv_len = struct.unpack_from("<4I", blob, 48)
            sgd_off, sgd_len = struct.unpack_from("<2Q", blob, 64)
            self.assertEqual((sgd_off, sgd_len), (0, 0))
            self.assertEqual(dfd_off, 80 + mips * 24)
            self.assertEqual(dfd_len, 28)
            self.assertEqual(struct.unpack_from("<I", blob, dfd_off)[0], 28)
            self.assertEqual(kv_off, dfd_off + dfd_len)
            ranges = [(0, 80 + mips * 24), (dfd_off, dfd_off + dfd_len), (kv_off, kv_off + kv_len)]
            for mip in range(mips):
                off, stored, decoded = struct.unpack_from("<3Q", blob, 80 + mip * 24)
                expected = mtfw.bc_mip_bytes(146, max(64 >> mip, 1), max(32 >> mip, 1))
                self.assertEqual(stored, expected)
                self.assertEqual(decoded, expected)
                self.assertLessEqual(off + stored, len(blob))
                ranges.append((off, off + stored))
            ranges.sort()
            for i in range(1, len(ranges)):
                self.assertGreaterEqual(ranges[i][0], ranges[i - 1][1], "Overlapping KTX2 ranges")

    def test_prepare_workload_creates_all_five_ktx2_cases_and_three_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "prep"
            canonical, workloads = mtfw.prepare_workload(out, width=256, warmup_frames=8, timing_frames=16, tex_size=32)
            self.assertEqual([c["id"] for c in canonical["cases"]], list(mtfw.CASES))
            self.assertEqual(set(workloads.keys()), {mtfw.ARMS[0], mtfw.ARMS[1], mtfw.DIAGNOSTIC_ARM})
            for arm, expect_wave, expect_hist in (
                (mtfw.ARMS[0], False, False),
                (mtfw.ARMS[1], True, False),
                (mtfw.DIAGNOSTIC_ARM, True, True),
            ):
                cfg = workloads[arm]["configuration"]
                for case in cfg["cases"]:
                    self.assertEqual(case.get("captureTextureFeedbackWaveHistogram", False), expect_hist)
                    graph = mtfw.experiment.read(Path(case["graph"]))
                    props = mtfw.path_trace_node(graph)["properties"]
                    self.assertIs(props["textureFeedbackWave"], expect_wave)
                    self.assertIs(props.get("diagnosticTextureFeedbackWaveHistogram", False), expect_hist)
                    scene_path = Path(props["path"])
                    self.assertTrue(scene_path.is_file())
                    gltf = mtfw.experiment.read(scene_path)
                    self.assertGreater(len(gltf["images"]), 0)
                    for img in gltf["images"]:
                        self.assertEqual(img["mimeType"], "image/ktx2")
                        self.assertTrue((scene_path.parent / img["uri"]).is_file())

    def test_spirv_execution_mode_detection(self):
        # Minimal SPIR-V: header (5 words) + OpExecutionMode(16, wc=3, entry=1, mode=6023)
        without_mode = struct.pack("<5I", mtfw.SPIRV_MAGIC, 0x00010600, 0, 10, 0)
        with_mode = without_mode + struct.pack("<3I", (3 << 16) | mtfw.SPIRV_OP_EXECUTION_MODE, 1,
                                               mtfw.SPIRV_EXECUTION_MODE_MAXIMALLY_RECONVERGES_KHR)
        self.assertFalse(mtfw.spirv_has_execution_mode(without_mode, mtfw.SPIRV_EXECUTION_MODE_MAXIMALLY_RECONVERGES_KHR))
        self.assertTrue(mtfw.spirv_has_execution_mode(with_mode, mtfw.SPIRV_EXECUTION_MODE_MAXIMALLY_RECONVERGES_KHR))

    def test_schedule_enforces_at_least_three_abba_rounds(self):
        with self.assertRaises(ValueError):
            mtfw.schedule(2)
        rows = mtfw.schedule(3)
        self.assertEqual(len(rows), 2 + 1 + 12)
        timing = [r for r in rows if r["phase"] == "timing"]
        for r in range(3):
            arms = [row["arm"] for row in timing if row["round"] == r]
            self.assertEqual(arms, [mtfw.ARMS[0], mtfw.ARMS[1], mtfw.ARMS[1], mtfw.ARMS[0]])

    def test_abba_cancels_linear_drift_and_reports_drift_separately(self):
        # Inject +10% linear drift across the 4 slots within each round and +5% per round,
        # with true treatment effect = exactly +2.0% (ratio = 1.02) plus tiny noise across rounds.
        rounds = 3
        round_effects = [1.018, 1.020, 1.022]
        timing_runs = []
        for r in range(rounds):
            base = 10.0 * (1.0 + 0.05 * r)
            drift_step = 0.20  # +0.20 ms per slot -> A1=base, B1=(base+0.2)*eff, B2=(base+0.4)*eff, A2=base+0.6
            # Notice 0.5*(A1+A2) = base+0.3 and 0.5*(B1+B2) = (base+0.3)*eff -> exact drift cancellation!
            vals = [
                (0, mtfw.ARMS[0], base),
                (1, mtfw.ARMS[1], (base + drift_step) * round_effects[r]),
                (2, mtfw.ARMS[1], (base + 2 * drift_step) * round_effects[r]),
                (3, mtfw.ARMS[0], base + 3 * drift_step),
            ]
            for slot, arm, ms in vals:
                timings = {
                    cid: {scope: dict(median=ms) for scope in mtfw.SCOPES}
                    for cid in mtfw.CASES
                }
                timing_runs.append(dict(phase="timing", round=r, slot=slot, arm=arm, timings=timings))

        summary = mtfw.summarize_abba(timing_runs, rounds)
        s = summary["cases"]["CoherentOpaque-KTX2"]["dispatch_scope_ms"]
        self.assertAlmostEqual(s["pct_change"], 2.0, delta=0.02)
        self.assertGreater(s["ci95_pct_change"][0], 1.4)
        self.assertLess(s["ci95_pct_change"][1], 2.6)
        drift = s["baseline_drift"]
        # Within-round baseline drift A2/A1 is ~6%, cleanly separated from the +2% treatment delta!
        self.assertGreater(drift["within_round_a_mean_abs_pct"], 5.0)
        self.assertGreater(drift["end_to_end_a_drift_pct"], 14.0)

    def test_wave_histogram_summary_and_invariants(self):
        cases = []
        for cid in mtfw.CASES:
            key_buckets = [0] * mtfw.HISTOGRAM_BUCKETS
            lane_buckets = [0] * mtfw.HISTOGRAM_BUCKETS
            if cid in mtfw.TEXTURED_CASES:
                # 60 waves with K=1, 30 waves with K=2, 10 waves with K=8 -> 100 waves, 200 iters, 3200 lanes
                key_buckets[0] = 60
                key_buckets[1] = 30
                key_buckets[7] = 10
                lane_buckets[31] = 100
                hist = dict(enabled=True, subgroupSize=32, capturedFrames=56,
                            waveCalls=100, laneCalls=3200, waveIterations=200,
                            distinctKeyWaves=key_buckets, activeLaneWaves=lane_buckets)
                hits = 3200
            else:
                hist = dict(enabled=True, subgroupSize=0, capturedFrames=56,
                            waveCalls=0, laneCalls=0, waveIterations=0,
                            distinctKeyWaves=key_buckets, activeLaneWaves=lane_buckets)
                hits = 0
            cases.append(dict(
                id=cid,
                textureStreaming=dict(streamingEnabled=True, ktxImageCount=6, feedbackFrames=56, feedbackTotalHits=hits),
                textureFeedbackWaveHistogram=hist,
            ))
        report = dict(diagnostic=True, performanceEligible=False, cases=cases)
        out = mtfw.summarize_wave_histogram(report)
        c = out["CoherentOpaque-KTX2"]
        self.assertEqual(c["wave_calls"], 100)
        self.assertAlmostEqual(c["mean_distinct_keys"], 2.0)
        self.assertAlmostEqual(c["atomic_reduction_ratio"], 16.0)
        self.assertEqual(c["p50_distinct_keys"], 1)
        self.assertEqual(c["p90_distinct_keys"], 2)
        self.assertEqual(c["p99_distinct_keys"], 8)
        self.assertAlmostEqual(c["share_k_eq_1"], 0.60)
        self.assertAlmostEqual(c["share_k_le_2"], 0.90)
        self.assertAlmostEqual(c["share_k_ge_8"], 0.10)
        self.assertTrue(c["lane_calls_equals_feedback_hits"])
        self.assertEqual(out["Sky-Control"]["wave_calls"], 0)

    def test_compare_readbacks_exact_detects_single_byte_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            d0, d1 = Path(tmp) / "a", Path(tmp) / "b"
            d0.mkdir(); d1.mkdir()
            cases_a, cases_b = [], []
            for cid in mtfw.CASES:
                (d0 / f"{cid}.rgba32f").write_bytes(b"\x00\x01\x02\x03")
                (d1 / f"{cid}.rgba32f").write_bytes(b"\x00\x01\x02\x03")
                row = dict(id=cid, validHDR=True, nonfiniteComponents=0, image=f"{cid}.rgba32f", captures=[])
                cases_a.append(row)
                cases_b.append(row)
            rep_a, rep_b = dict(cases=cases_a), dict(cases=cases_b)
            rows = mtfw.compare_readbacks_exact(d0, d1, rep_a, rep_b)
            self.assertTrue(all(r["byte_identical"] for r in rows))
            # Flip 1 byte in Sponza-KTX2 -> must reject immediately.
            (d1 / "Sponza-KTX2.rgba32f").write_bytes(b"\x00\x01\x02\x04")
            with self.assertRaises(ValueError):
                mtfw.compare_readbacks_exact(d0, d1, rep_a, rep_b)


if __name__ == "__main__":
    unittest.main()
