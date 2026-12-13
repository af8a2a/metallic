"""GPU/host timing evidence and process-level ABBA estimates."""
from __future__ import annotations

from collections import defaultdict
from statistics import median
import math

import numpy as np
from scipy.stats import t

from .Common import available, finite, integer, require


def distribution(raw):
    values = [finite(x, "timing") for x in raw if x is not None]
    if not values:
        return None
    require(min(values) >= 0, "Negative timing")
    p50, p90, p95, p99 = np.percentile(values, [50, 90, 95, 99])
    return {"n": len(values), "min": min(values), "median": float(p50), "p90": float(p90),
            "p95": float(p95), "p99": float(p99), "max": max(values),
            "mad": median(abs(x - float(p50)) for x in values)}


def summarize(bundle, top=10, pass_name=None, section=False):
    """Diagnostic timings are contextual only and cannot enter benchmark gates."""
    integer(top, "top", 1, 256)
    groups = defaultdict(list)
    valid, missing = [], []
    for row in bundle.rows:
        timing = row["timing"]
        if not row["timingResolved"] or timing["overflow"] or timing["gpuMs"] is None:
            missing.append(row["frame"])
            continue
        valid.append(row)
        for node in timing["nodes"]:
            if pass_name and node["name"] != pass_name:
                continue
            if not section:
                groups[(node["name"], node["type"], node["queue"])].append(node)
                continue
            paths = []
            for entry in node.get("sections", []):
                parent = entry["parent"]
                base = node["name"] if parent is None else paths[integer(parent, "parent index", 0, len(paths) - 1)]
                paths.append(base + "/" + entry["name"])
                groups[(paths[-1], node["type"], entry["queue"])].append(entry)
    hotspots = []
    for (name, kind, queue), rows in groups.items():
        hotspots.append({"name": name, "type": kind, "queue": queue,
                         "gpuMs": distribution(r["gpuMs"] for r in rows), "cpuMs": distribution(r["cpuMs"] for r in rows)})
    hotspots.sort(key=lambda r: ((r["gpuMs"] or {}).get("median", -1), r["cpuMs"]["median"]), reverse=True)
    timing = {"graphGpuMs": distribution(r["timing"]["gpuMs"] for r in valid),
              "graphCpuMs": distribution(r["timing"]["cpuMs"] for r in valid),
              "renderWallMs": distribution(r.get("renderWallMs") for r in valid)}
    reasons = []
    if not bundle.benchmark:
        reasons.append("Diagnostic observers, readback or recording may affect timings")
    if missing:
        reasons.append("Missing, unresolved, or overflowed GPU timings")
    if not hotspots and (pass_name or section):
        reasons.append("No matching profiling scope")
    heaviest = sorted(valid, key=lambda r: r["timing"]["gpuMs"], reverse=True)[:top]
    return {"status": "inconclusive" if reasons else "ok", "eligible": not reasons, "reasons": reasons,
            "sample": bundle.case["sample"], "warmupExcluded": bundle.warmup, "mode": bundle.manifest["mode"],
            "frames": bundle.count, "missing": missing[:top], "missingCount": len(missing), "timings": timing,
            "peakBytes": {k: max((r["timing"][k] for r in valid if k in r["timing"]), default=None)
                          for k in ("graphBytes", "historyBytes", "providerBytes", "deviceBytes", "peakDeviceBytes")},
            "crossFrameWaits": sum(r["timing"]["crossFrameWaits"] for r in valid),
            "slowFrames": [{"frame": r["frame"], "gpuMs": r["timing"]["gpuMs"],
                            "executionId": r["timing"]["executionId"]} for r in heaviest],
            "hotspots": hotspots[:top], "scopes": len(hotspots), "grouping": "section" if section else "pass",
            "scope": "GPU graph interval, graph CPU and synchronous offscreen render wall time are separate. "
                     "Pass and nested section intervals can overlap. No presentation or application FPS."}


def selected(bundle, metric="graphGpuMs", pass_name=None):
    require(metric in ("graphGpuMs", "graphCpuMs", "renderWallMs", "passGpuMs", "passCpuMs"), "Unsupported timing metric")
    report = summarize(bundle, top=1, pass_name=pass_name)
    available(report["eligible"], "; ".join(report["reasons"]), "IneligibleMeasurement")
    if metric.startswith("pass"):
        require(pass_name, "Pass timing requires pass_name")
        available(report["scopes"] == 1, "Expected exactly one matching pass", "AmbiguousScope")
        item = report["hotspots"][0]["gpuMs" if metric == "passGpuMs" else "cpuMs"]
    else:
        item = report["timings"][metric]
    available(item and item["n"] == bundle.count and item["median"] > 0, "Incomplete or zero timing samples", "MissingTiming")
    return item


def compare_timings(a, b, top=10):
    from .Compare import frame_match

    integer(top, "top", 1, 256)
    available(a.count == b.count, "Mismatched timing sample counts", "UnmatchedCase")
    for index in range(a.count):
        frame_match(a, b, index)
    first, second = (summarize(run, 256) for run in (a, b))
    available(first["eligible"] and second["eligible"], "Use two complete benchmark runs", "IneligibleMeasurement")

    def change(x, y):
        return {"baseline": x, "candidate": y, "deltaMs": y - x, "relative": y / x - 1 if x else None}

    tables = [{(row["name"], row["type"], row["queue"]): row for row in run["hotspots"]} for run in (first, second)]
    nodes = []
    for name, kind, queue in sorted(tables[0].keys() | tables[1].keys()):
        key = (name, kind, queue)
        x, y = (table.get(key, {}).get("gpuMs") for table in tables)
        if x and y and x["n"] == y["n"] == a.count:
            delta = change(x["median"], y["median"])
        else:
            delta = {"deltaMs": None, "reason": "Added, removed, or incompletely measured pass"}
        nodes.append({"pass": name, "queue": queue, **delta})
    nodes.sort(key=lambda p: abs(p["deltaMs"] or 0.0), reverse=True)
    return {"status": "ok", "graphGpuMs": change(*(r["timings"]["graphGpuMs"]["median"] for r in (first, second))),
            "passGpuMs": nodes[:top], "scope": "Single-run median deltas. Use experiment for independent repetitions."}


def estimate(values):
    """Use the same independent-process ABBA log-ratio statistic as Tools/Perf/ExperimentRunner."""
    require(len(values) >= 8 and len(values) % 4 == 0, "At least two complete ABBA blocks are required")
    require(all(finite(x, "process median") > 0 for x in values), "Expected positive process medians")
    ratios, aa, bb = [], [], []
    for offset in range(0, len(values), 4):
        a1, b1, b2, a2 = values[offset:offset+4]
        ratios.append((math.log(b1 / a1) + math.log(b2 / a2)) * 0.5)
        aa.append(abs(a1 - a2) / ((a1 + a2) / 2))
        bb.append(abs(b1 - b2) / ((b1 + b2) / 2))
    center = float(np.mean(ratios))
    margin = float(t.ppf(.975, len(ratios) - 1) * np.std(ratios, ddof=1) / math.sqrt(len(ratios)))
    return {"gain": -math.expm1(center), "lower95": -math.expm1(center + margin),
            "upper95": -math.expm1(center - margin), "blocks": len(ratios), "logRatios": ratios,
            "medianSpreadA": median(aa), "medianSpreadB": median(bb),
            "blockGains": [-math.expm1(r) for r in ratios]}


def verdict(primary, graph, minimum_gain, maximum_graph_regression, noise_floor):
    threshold = max(noise_floor, primary["medianSpreadA"], primary["medianSpreadB"], minimum_gain)
    if graph["upper95"] < -maximum_graph_regression:
        return "failed", "Whole-graph regression exceeds budget"
    if primary["upper95"] < -max(noise_floor, primary["medianSpreadA"], primary["medianSpreadB"]):
        return "failed", "Primary timing regressed"
    if primary["lower95"] > threshold and graph["lower95"] >= -maximum_graph_regression:
        return "passed", "Lower confidence bounds clear the gain, spread and whole-graph thresholds"
    return "inconclusive", "Gain or whole-graph budget not established beyond within-arm spread and uncertainty"
