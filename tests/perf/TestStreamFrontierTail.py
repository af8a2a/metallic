"""Unit tests for Tools/Perf/AnalyzeStreamFrontierTail.py."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools" / "Perf"))

import AnalyzeStreamFrontierTail as asft


def write_synthetic_meshstream(path: Path, prim_groups: list[int], inst_prims: list[int]) -> None:
    prim_off = asft.HEADER_SIZE
    inst_off = prim_off + len(prim_groups) * asft.PRIMITIVE_SIZE
    file_size = inst_off + len(inst_prims) * asft.INSTANCE_SIZE
    hdr = struct.pack(
        asft.HEADER_FMT,
        asft.MAGIC,
        9,
        0x01020304,
        file_size,
        128,
        0,
        0,
        0,
        0,
        len(prim_groups),
        len(inst_prims),
        len(prim_groups),
        0,
        3,
        sum(prim_groups),
        0,
        0,
        sum(prim_groups),
        4096,
        256,
        128,
        32,
        128,
        32,
        0,
        prim_off,
        inst_off,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0.5,
        1.5,
        0.0,
        0,
    )
    with path.open("wb") as fh:
        fh.write(hdr)
        g_off = 0
        for g_cnt in prim_groups:
            fh.write(
                struct.pack(
                    asft.PRIMITIVE_FMT,
                    0, 0, 0, 1, g_off, g_cnt, g_off, 1, g_off, g_cnt, g_off, 1, 0, 0,
                    -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1,
                )
            )
            g_off += g_cnt
        for pidx in inst_prims:
            mat = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            fh.write(struct.pack(asft.INSTANCE_FMT, 0, pidx, 0, 1, *mat))


class TestStreamFrontierTailAnalyzer(unittest.TestCase):
    def test_meshstream_asset_skew_and_lod_state_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            asset_path = Path(tmp) / "Skewed.meshstream.bin"
            # 98 tiny 8-group instances + 2 giant 4096-group hero instances
            inst_prims = [0] * 98 + [1] * 2
            write_synthetic_meshstream(asset_path, [8, 4096], inst_prims)
            summary = asft.analyze_meshstream_asset(asset_path)
            self.assertEqual(summary["instances"], 100)
            self.assertEqual(summary["total_instance_groups"], 98 * 8 + 2 * 4096)
            expected_words = 100 * 4 + 98 * (4 + 3 * 8) + 2 * (4 + 3 * 4096)
            self.assertEqual(summary["allocated_lod_state_bytes"], expected_words * 4)
            self.assertEqual(summary["heavy_instances_gt_256_groups"], 2)
            self.assertEqual(summary["lds_overflow_instances_gt_4096_groups"], 0)
            dist = summary["per_instance_groups"]
            self.assertEqual(dist["nonzero_p50"], 8)
            self.assertEqual(dist["max"], 4096)
            self.assertAlmostEqual(dist["max_to_nonzero_p50"], 512.0, places=3)
            self.assertGreater(dist["top1_pct_share"], 0.45)
            self.assertGreater(dist["gini"], 0.85)

    def test_go_no_go_distinguishes_skewed_win_from_uniform_or_regression(self) -> None:
        skewed_win = {
            "distributions": {
                "tested_groups": {"top1_pct_share": 0.72, "max_to_nonzero_p50": 341.0, "max": 4096},
                "wave_batches": {"max": 128},
            },
            "abba_gpu_timing": {
                "baseline_median": {"frontier_total_ms": 0.40, "total_traversal_ms": 1.20},
                "persistent_median": {"frontier_total_ms": 0.22, "total_traversal_ms": 1.00},
                "delta_pct": {"clear_seed_pct": 1.5, "frontier_total_pct": -45.0, "emit_pct": -10.0, "total_traversal_pct": -16.7},
            },
        }
        v_win = asft.evaluate_go_no_go(skewed_win)
        self.assertTrue(v_win["minority_dominated_long_tail"])
        self.assertEqual(v_win["decision"], "go_adopt_candidate")

        uniform_ctrl = {
            "distributions": {
                "tested_groups": {"top1_pct_share": 0.01, "max_to_nonzero_p50": 1.0, "max": 24},
                "wave_batches": {"max": 1},
            },
            "abba_gpu_timing": {
                "baseline_median": {"frontier_total_ms": 0.12, "total_traversal_ms": 0.80},
                "persistent_median": {"frontier_total_ms": 0.14, "total_traversal_ms": 0.84},
                "delta_pct": {"clear_seed_pct": 2.0, "frontier_total_pct": 16.7, "emit_pct": 4.0, "total_traversal_pct": 5.0},
            },
        }
        v_uni = asft.evaluate_go_no_go(uniform_ctrl)
        self.assertFalse(v_uni["minority_dominated_long_tail"])
        self.assertEqual(v_uni["decision"], "no_go_keep_per_instance_default")

        # Even if Frontier shrinks locally, a net total-traversal regression must fail AC5/AC2!
        local_only_trap = {
            "distributions": {
                "tested_groups": {"top1_pct_share": 0.72, "max_to_nonzero_p50": 341.0, "max": 4096},
                "wave_batches": {"max": 128},
            },
            "abba_gpu_timing": {
                "baseline_median": {"frontier_total_ms": 0.40, "total_traversal_ms": 1.20},
                "persistent_median": {"frontier_total_ms": 0.25, "total_traversal_ms": 1.25},
                "delta_pct": {"clear_seed_pct": 25.0, "frontier_total_pct": -37.5, "emit_pct": 5.0, "total_traversal_pct": 4.2},
            },
        }
        v_trap = asft.evaluate_go_no_go(local_only_trap)
        self.assertEqual(v_trap["decision"], "no_go_keep_per_instance_default")

    def test_report_cli_reads_synthetic_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rpt = Path(tmp) / "StreamFrontierTailSyntheticAB.json"
            out_json = Path(tmp) / "Verdict.json"
            rpt.write_text(
                json.dumps({
                    "cases": {
                        "TinyLocal": {
                            "memory": {"allocated_lod_state_bytes": 9318, "actual_active_state_bytes": 4000},
                            "distributions": {
                                "tested_groups": {"top1_pct_share": 0.07, "max_to_nonzero_p50": 8.75, "max": 35},
                                "wave_batches": {"max": 2},
                            },
                        }
                    }
                }),
                encoding="utf-8",
            )
            rc = asft.main(["report", str(rpt), "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(
                parsed["reports"][0]["cases"]["TinyLocal"]["verdict"]["decision"],
                "no_go_not_minority_dominated",
            )


if __name__ == "__main__":
    unittest.main()
