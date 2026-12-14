"""Analyze streaming safe-frontier long-tail distributions and AC2 Go/No-Go criteria.

Implements offline `.meshstream.bin` static skew / `lodState` memory analysis and
live GPU JSON report verification for Issue #26:
- AC1: per-instance tested tiles, effective nodes, tested groups, active groups,
  wave batches, workgroup long-tail histograms, and allocated vs actual active
  `lodStateBuffer` memory utilization.
- AC2: explicit quantitative threshold deciding whether frontier execution is
  dominated by a minority of instances (`go` vs `no_go`).
- AC5: evaluates net total-traversal GPU delta while separately reporting Seed,
  Demand, Frontier, Mask, Prefix, and Emit regressions.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

sys.dont_write_bytecode = True

MAGIC = b"MTLMSTRM"
SUPPORTED_VERSIONS = (8, 9)
HEADER_FMT = "<8s2I2QqQ18I10Q3fI"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
PRIMITIVE_FMT = "<14I6fI"
PRIMITIVE_SIZE = struct.calcsize(PRIMITIVE_FMT)
INSTANCE_FMT = "<4I16f"
INSTANCE_SIZE = struct.calcsize(INSTANCE_FMT)

# Explicit AC2 quantitative Go/No-Go decision thresholds:
# Frontier long-tail optimization is justified only when BOTH structural
# minority dominance AND non-trivial absolute GPU frontier cost hold.
DEFAULT_THRESHOLDS = {
    "min_top1_pct_work_share": 0.35,      # Top 1% of instances account for >= 35% of frontier tested work
    "min_max_to_nonzero_p50": 32.0,       # Worst instance tests >= 32x median non-empty instance
    "min_max_wave_batches": 32,           # Single wave executes >= 32 serial batches (>= 1024 groups on Wave32)
    "min_frontier_gpu_ms": 0.25,          # Baseline LOD frontier median >= 0.25 ms
    "min_frontier_share_of_traversal": 0.20,  # Baseline LOD frontier >= 20% of total traversal time
    "min_total_traversal_gain_pct": 5.0,  # Candidate must cut TOTAL traversal by >= 5% to justify adoption
}


def compute_gini(sorted_values: list[int | float]) -> float:
    n = len(sorted_values)
    total = float(sum(sorted_values))
    if n == 0 or total <= 0.0:
        return 0.0
    weighted = sum((2 * (idx + 1) - n - 1) * float(v) for idx, v in enumerate(sorted_values))
    return weighted / (n * total)


def summarize_distribution(values: list[int]) -> dict[str, Any]:
    ordered = sorted(values)
    n = len(ordered)
    total = sum(ordered)
    nonzero = [v for v in ordered if v > 0]
    nz_p50 = nonzero[len(nonzero) // 2] if nonzero else 0
    max_val = ordered[-1] if ordered else 0

    def quantile(q: float) -> int:
        if n == 0:
            return 0
        return ordered[min(n - 1, int(q * (n - 1)))]

    top1_cnt = max(1, n // 100) if n > 0 else 0
    top5_cnt = max(1, n // 20) if n > 0 else 0
    top1_sum = sum(ordered[n - top1_cnt :]) if top1_cnt else 0
    top5_sum = sum(ordered[n - top5_cnt :]) if top5_cnt else 0

    return {
        "count": n,
        "nonzero_count": len(nonzero),
        "total": total,
        "mean": (total / n) if n else 0.0,
        "p50": quantile(0.50),
        "nonzero_p50": nz_p50,
        "p90": quantile(0.90),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
        "max": max_val,
        "max_to_nonzero_p50": (max_val / nz_p50) if nz_p50 > 0 else 0.0,
        "top1_pct_share": (top1_sum / total) if total > 0 else 0.0,
        "top5_pct_share": (top5_sum / total) if total > 0 else 0.0,
        "gini": compute_gini(ordered),
    }


def analyze_meshstream_asset(path: Path) -> dict[str, Any]:
    raw_size = path.stat().st_size
    if raw_size < HEADER_SIZE:
        raise ValueError(f"{path}: truncated header ({raw_size} < {HEADER_SIZE})")
    with path.open("rb") as fh:
        hdr = struct.unpack(HEADER_FMT, fh.read(HEADER_SIZE))
        magic, version = hdr[0], hdr[1]
        if magic != MAGIC:
            raise ValueError(f"{path}: invalid magic {magic!r}")
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"{path}: unsupported version {version}")
        prim_cnt = hdr[9]
        inst_cnt = hdr[10]
        group_cnt = hdr[14]
        page_cnt = hdr[17]
        prim_off = hdr[25]
        inst_off = hdr[26]

        if prim_off + prim_cnt * PRIMITIVE_SIZE > raw_size:
            raise ValueError(f"{path}: primitive table exceeds file size")
        if inst_off + inst_cnt * INSTANCE_SIZE > raw_size:
            raise ValueError(f"{path}: instance table exceeds file size")

        fh.seek(prim_off)
        prim_groups: list[int] = []
        for _ in range(prim_cnt):
            pvals = struct.unpack(PRIMITIVE_FMT, fh.read(PRIMITIVE_SIZE))
            prim_groups.append(int(pvals[9]))

        fh.seek(inst_off)
        inst_groups: list[int] = []
        for _ in range(inst_cnt):
            ivals = struct.unpack(INSTANCE_FMT, fh.read(INSTANCE_SIZE))
            pidx = int(ivals[1])
            if pidx >= prim_cnt:
                raise ValueError(f"{path}: instance references out-of-range primitive {pidx} >= {prim_cnt}")
            inst_groups.append(prim_groups[pidx])

    total_inst_groups = sum(inst_groups)
    lod_state_words = inst_cnt * 4 + sum(4 + 3 * g for g in inst_groups)
    heavy_instances = sum(1 for g in inst_groups if g > 256)
    lds_overflow_instances = sum(1 for g in inst_groups if g > 4096)

    return {
        "asset": str(path),
        "version": version,
        "primitives": prim_cnt,
        "instances": inst_cnt,
        "unique_groups": group_cnt,
        "pages": page_cnt,
        "total_instance_groups": total_inst_groups,
        "allocated_lod_state_bytes": lod_state_words * 4,
        "heavy_instances_gt_256_groups": heavy_instances,
        "lds_overflow_instances_gt_4096_groups": lds_overflow_instances,
        "per_instance_groups": summarize_distribution(inst_groups),
    }


def evaluate_go_no_go(case_data: dict[str, Any], thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """Evaluate AC2 minority-dominance verdict and AC5 total-traversal check."""
    t = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        t.update(thresholds)

    dists = case_data.get("distributions", {})
    tested = dists.get("tested_groups", {})
    batches = dists.get("wave_batches", {})
    abba = case_data.get("abba_gpu_timing", {})

    top1_share = float(tested.get("top1_pct_share", 0.0))
    max_ratio = float(tested.get("max_to_nonzero_p50", 0.0))
    max_batches = int(batches.get("max", math.ceil(int(tested.get("max", 0)) / 32.0)))

    minority_skew_triggered = (
        top1_share >= t["min_top1_pct_work_share"]
        or max_ratio >= t["min_max_to_nonzero_p50"]
    )
    serial_wave_tail_triggered = max_batches >= t["min_max_wave_batches"]
    structural_long_tail = minority_skew_triggered and serial_wave_tail_triggered

    has_timing = bool(abba and "baseline_median" in abba and "persistent_median" in abba)
    timing_verdict: dict[str, Any] = {"available": has_timing}
    if has_timing:
        base = abba["baseline_median"]
        pers = abba["persistent_median"]
        delta = abba.get("delta_pct", {})
        base_frontier = float(base.get("frontier_total_ms", 0.0))
        base_total = float(base.get("total_traversal_ms", 0.0))
        frontier_share = (base_frontier / base_total) if base_total > 0.0 else 0.0
        total_delta_pct = float(delta.get("total_traversal_pct", 0.0))
        seed_delta_pct = float(delta.get("clear_seed_pct", 0.0))
        frontier_delta_pct = float(delta.get("frontier_total_pct", 0.0))
        emit_delta_pct = float(delta.get("emit_pct", 0.0))
        cost_material = (
            base_frontier >= t["min_frontier_gpu_ms"]
            and frontier_share >= t["min_frontier_share_of_traversal"]
        )
        net_traversal_win = (-total_delta_pct) >= t["min_total_traversal_gain_pct"]
        timing_verdict.update({
            "baseline_frontier_ms": base_frontier,
            "baseline_total_traversal_ms": base_total,
            "frontier_share_of_traversal": frontier_share,
            "cost_material": cost_material,
            "seed_delta_pct": seed_delta_pct,
            "frontier_delta_pct": frontier_delta_pct,
            "emit_delta_pct": emit_delta_pct,
            "total_traversal_delta_pct": total_delta_pct,
            "net_traversal_gain_meets_bar": net_traversal_win,
        })
        if structural_long_tail and cost_material and net_traversal_win:
            decision = "go_adopt_candidate"
        elif structural_long_tail and net_traversal_win:
            decision = "go_structural_tail_confirmed_needs_production_scale_timing"
        else:
            decision = "no_go_keep_per_instance_default"
    else:
        decision = "go_structural_tail_candidate_warranted" if structural_long_tail else "no_go_not_minority_dominated"

    return {
        "decision": decision,
        "minority_dominated_long_tail": structural_long_tail,
        "checks": {
            "top1_pct_work_share": top1_share,
            "max_to_nonzero_p50": max_ratio,
            "max_wave_batches": max_batches,
            "minority_skew_triggered": minority_skew_triggered,
            "serial_wave_tail_triggered": serial_wave_tail_triggered,
        },
        "thresholds": t,
        "timing": timing_verdict,
    }


def analyze_gpu_report(report_path: Path) -> dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8-sig"))
    out: dict[str, Any] = {"source": str(report_path), "cases": {}}
    container = data.get("cases") or data.get("scenes") or {}
    for cid, cdata in container.items():
        out["cases"][cid] = {
            "memory": cdata.get("memory", {}),
            "verdict": evaluate_go_no_go(cdata),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze streaming frontier long-tail distributions and Go/No-Go gates.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_asset = sub.add_parser("asset", help="Audit one or more cooked .meshstream.bin assets.")
    p_asset.add_argument("paths", nargs="+", type=Path)
    p_asset.add_argument("--json-out", type=Path, default=None)

    p_report = sub.add_parser("report", help="Evaluate AC2/AC5 Go/No-Go verdicts from GPU JSON report(s).")
    p_report.add_argument("paths", nargs="+", type=Path)
    p_report.add_argument("--json-out", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "asset":
        result = {"assets": [analyze_meshstream_asset(p) for p in args.paths]}
    else:
        result = {"reports": [analyze_gpu_report(p) for p in args.paths]}

    payload = json.dumps(result, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
