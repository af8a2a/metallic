"""Staged Medium-integrity Nsight GPU Trace RT hardware counter harness for CLAS Shadows.

Runs controlled single-frame GPU Trace Profiler captures via Tools/Perf/NsightCaptureStaging.py
on the fixed Asset/Tessellation DisplacedPlane production workload (1444x694, residency frozen
at frame 16, exact HDR/depth/shadow checks) across triangles and template arms, then parses
auto-exported Nsight TSV tables (D3DPERF_EVENTS.xls, GPUTRACE_REGIMES.xls, REPRO_INFO.xls) to
isolate RT core, BVH traversal, L1TEX/L2/DRAM cache, and SM warp-stall mechanisms behind
"CLAS build faster, Shadow consumer slower".

This script produces diagnostic hardware-counter attribution, never timing acceptance.
Timing acceptance remains governed by Tools/Perf/MeasureCLASTemplateShadow.py.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import MeasureCLASTessellation as base
import NsightCaptureStaging as staging

ROOT = base.ROOT
PROTOCOL = "metallic-clas-shadow-counters-v1"
DEFAULT_WIDTH = 1444
DEFAULT_HEIGHT = 694
DEFAULT_FREEZE_FRAME = 16
DEFAULT_TRACE_FRAME = 24
DEFAULT_WARMUP = 26
DEFAULT_TIMING_FRAMES = 4
DEFAULT_ARCHITECTURE = "Blackwell GB20x"
DEFAULT_METRIC_SET = "Top-Level Triage"
DEFAULT_CLOCKS = "unaltered"
DEFAULT_ARMS = ("triangles", "templates", "c4_rightDyadic", "c5_rightCorner")

STRATEGY_KEYS = (
    "rtTessellationBuildMode",
    "rtTessellationTemplateShape",
    "rtTessellationInstantiationFlags",
    "rtTessellationTemplateBounds",
)

ARM_CATALOG: dict[str, dict[str, Any]] = {
    "triangles": {
        "label": "A: triangles (baseline)",
        "properties": {
            "rtTessellationBuildMode": "triangles",
            "rtTessellationTemplateShape": "right",
            "rtTessellationInstantiationFlags": "fastTrace",
            "rtTessellationTemplateBounds": "none",
        },
        "expectedMode": "triangles",
        "expectedTemplateShape": "right",
        "expectedInstantiationFlags": "fastTrace",
        "expectedTemplateBounds": "none",
        "expectedPatternCount": 0,
        "expectedVariantCount": 0,
        "expectedNativeTemplateCount": 0,
    },
    "templates": {
        "label": "B: templates C0 (right / fastTrace / none)",
        "properties": {
            "rtTessellationBuildMode": "templates",
            "rtTessellationTemplateShape": "right",
            "rtTessellationInstantiationFlags": "fastTrace",
            "rtTessellationTemplateBounds": "none",
        },
        "expectedMode": "templates",
        "expectedTemplateShape": "right",
        "expectedInstantiationFlags": "fastTrace",
        "expectedTemplateBounds": "none",
        "expectedPatternCount": 512,
        "expectedVariantCount": 1,
        "expectedNativeTemplateCount": 512,
    },
    "c1_right_none": {
        "label": "C1: right / none / none",
        "properties": {
            "rtTessellationBuildMode": "templates",
            "rtTessellationTemplateShape": "right",
            "rtTessellationInstantiationFlags": "none",
            "rtTessellationTemplateBounds": "none",
        },
        "expectedMode": "templates",
        "expectedTemplateShape": "right",
        "expectedInstantiationFlags": "none",
        "expectedTemplateBounds": "none",
        "expectedPatternCount": 512,
        "expectedVariantCount": 1,
        "expectedNativeTemplateCount": 512,
    },
    "c2_equilateral": {
        "label": "C2: equilateral / fastTrace / none",
        "properties": {
            "rtTessellationBuildMode": "templates",
            "rtTessellationTemplateShape": "equilateral",
            "rtTessellationInstantiationFlags": "fastTrace",
            "rtTessellationTemplateBounds": "none",
        },
        "expectedMode": "templates",
        "expectedTemplateShape": "equilateral",
        "expectedInstantiationFlags": "fastTrace",
        "expectedTemplateBounds": "none",
        "expectedPatternCount": 512,
        "expectedVariantCount": 1,
        "expectedNativeTemplateCount": 512,
    },
    "c3_geometryBounds": {
        "label": "C3: right / fastTrace / geometry",
        "properties": {
            "rtTessellationBuildMode": "templates",
            "rtTessellationTemplateShape": "right",
            "rtTessellationInstantiationFlags": "fastTrace",
            "rtTessellationTemplateBounds": "geometry",
        },
        "expectedMode": "templates",
        "expectedTemplateShape": "right",
        "expectedInstantiationFlags": "fastTrace",
        "expectedTemplateBounds": "geometry",
        "expectedPatternCount": 512,
        "expectedVariantCount": 1,
        "expectedNativeTemplateCount": 1024,
    },
    "c4_rightDyadic": {
        "label": "C4: rightDyadic / fastTrace / none",
        "properties": {
            "rtTessellationBuildMode": "templates",
            "rtTessellationTemplateShape": "rightDyadic",
            "rtTessellationInstantiationFlags": "fastTrace",
            "rtTessellationTemplateBounds": "none",
        },
        "expectedMode": "templates",
        "expectedTemplateShape": "rightDyadic",
        "expectedInstantiationFlags": "fastTrace",
        "expectedTemplateBounds": "none",
        "expectedPatternCount": 512,
        "expectedVariantCount": 1,
        "expectedNativeTemplateCount": 512,
    },
    "c5_rightCorner": {
        "label": "C5: rightCorner / fastTrace / none",
        "properties": {
            "rtTessellationBuildMode": "templates",
            "rtTessellationTemplateShape": "rightCorner",
            "rtTessellationInstantiationFlags": "fastTrace",
            "rtTessellationTemplateBounds": "none",
        },
        "expectedMode": "templates",
        "expectedTemplateShape": "rightCorner",
        "expectedInstantiationFlags": "fastTrace",
        "expectedTemplateBounds": "none",
        "expectedPatternCount": 512,
        "expectedVariantCount": 3,
        "expectedNativeTemplateCount": 1536,
    },
    "c5_rightCorner_none": {
        "label": "C5+C1: rightCorner / none / none",
        "properties": {
            "rtTessellationBuildMode": "templates",
            "rtTessellationTemplateShape": "rightCorner",
            "rtTessellationInstantiationFlags": "none",
            "rtTessellationTemplateBounds": "none",
        },
        "expectedMode": "templates",
        "expectedTemplateShape": "rightCorner",
        "expectedInstantiationFlags": "none",
        "expectedTemplateBounds": "none",
        "expectedPatternCount": 512,
        "expectedVariantCount": 3,
        "expectedNativeTemplateCount": 1536,
    },
}

CLOCK_POLICY_LABELS = {
    "unaltered": "Unaltered",
    "base": "Locked to Base",
    "boost": "Locked to Boost",
}

SHADOWS_PASS_PREFIX = "RenderGraphPass: Shadows (RayTracedShadowPass)"
VBUFFER_PASS_PREFIX = "RenderGraphPass: VBuffer (VisibilityBufferPass)"

# Ordered candidate exact marker paths per logical range. We match exact flattened
# event names (or exact suffix after an enclosing frame/queue marker) without fuzzy
# regex matching so unrelated ranges can never be misattributed.
RANGE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "shadowDispatch": (
        f"{SHADOWS_PASS_PREFIX}/Shadow trace/Ray-traced shadows",
        f"{SHADOWS_PASS_PREFIX}/Ray-traced shadows",
    ),
    "shadowTraceScope": (
        f"{SHADOWS_PASS_PREFIX}/Shadow trace",
    ),
    "shadowsPass": (
        SHADOWS_PASS_PREFIX,
    ),
    "publishShadow": (
        f"{SHADOWS_PASS_PREFIX}/Publish shadow",
    ),
    "vbufferPass": (
        VBUFFER_PASS_PREFIX,
    ),
    "clasBuild": (
        f"{VBUFFER_PASS_PREFIX}/CLAS tessellation/Tessellation CLAS build",
        "CLAS tessellation/Tessellation CLAS build",
    ),
}
REQUIRED_RANGES = ("shadowDispatch", "shadowsPass")

COUNTER_WARNING_PATTERNS = (
    re.compile(r"buffer (?:overflow|exhaust)", re.IGNORECASE),
    re.compile(r"counters? (?:unavailable|not available)", re.IGNORECASE),
    re.compile(r"ERR_NVGPU", re.IGNORECASE),
    re.compile(r"dropped\s+samples?", re.IGNORECASE),
)

METRIC_CATEGORY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "rt_core",
        re.compile(
            r"(?:^|[._])(?:rtcore|raytracing|rtc__|rtu__|ttu__|tt__|tpc_rt|ray|bvh|clas|cluster_as|"
            r"pipe_rt|rt_pipe|rt_core|box_test|tri_test|triangle_test|ray_query|"
            r"rt_|_rt_|_rt\b|traversal)",
            re.IGNORECASE,
        ),
    ),
    (
        "gpu_timing",
        re.compile(
            r"(?:gpu__time_duration|gpc__cycles_elapsed|sys__cycles_elapsed|"
            r"gpcclk|sysclk|time_ms|elapsed_cycles)",
            re.IGNORECASE,
        ),
    ),
    (
        "l1tex_cache",
        re.compile(r"(?:^|[._])(?:l1tex__|tex__|l1_cache|lsu__)", re.IGNORECASE),
    ),
    (
        "l2_dram_memory",
        re.compile(r"(?:^|[._])(?:lts__|ltc__|dram__|fbpa__|xbar__|vram__)", re.IGNORECASE),
    ),
    (
        "sm_warps_stalls",
        re.compile(r"(?:^|[._])(?:sm__|smsp__|idc__|warp|stall|issue|inst_executed|occupancy)", re.IGNORECASE),
    ),
)

UNAVAILABLE_TOKENS = frozenset({"", "-", "n/a", "na", "nan", "null", "none", "unavailable"})

read, save, digest, require = base.read, base.save, base.digest, base.require


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def vbuffer_properties(graph: dict[str, Any]) -> dict[str, Any]:
    nodes = [node for node in graph.get("nodes", []) if node.get("name") == "VBuffer"]
    require(len(nodes) == 1, "Expected exactly one VBuffer producer node")
    return nodes[0]["properties"]


def normalize_graph(graph: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(graph)
    props = vbuffer_properties(normalized)
    for key in STRATEGY_KEYS:
        props.pop(key, None)
    return normalized


def parse_arms_argument(text: str) -> list[str]:
    arms = [part.strip() for part in text.split(",") if part.strip()]
    require(len(arms) >= 2, "At least two distinct arms are required (must include 'triangles')")
    require(len(set(arms)) == len(arms), "Duplicate arms are not allowed")
    unknown = [arm for arm in arms if arm not in ARM_CATALOG]
    require(not unknown, f"Unknown arm(s): {', '.join(unknown)}. Valid: {', '.join(ARM_CATALOG)}")
    require("triangles" in arms, "Arm list must include 'triangles' as the baseline arm")
    return arms


def classify_metric(name: str) -> str:
    for category, pattern in METRIC_CATEGORY_RULES:
        if pattern.search(name):
            return category
    return "other"


def parse_tsv_table(path: Path) -> list[list[str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    require(len(rows) > 1 and len(rows[0]) > 1, f"Empty Nsight TSV export: {path}")
    width = len(rows[0])
    require(all(len(row) == width for row in rows), f"Ragged Nsight TSV export: {path}")
    return rows


def parse_optional_metric_number(text: str, label: str) -> float | None:
    stripped = text.strip()
    if stripped.lower() in UNAVAILABLE_TOKENS:
        return None
    try:
        value = float(stripped)
    except ValueError as exc:
        raise ValueError(f"Non-numeric Nsight counter cell for {label}: {text!r}") from exc
    require(math.isfinite(value) and value >= 0.0, f"Nonfinite or negative Nsight counter for {label}: {value}")
    return value


def parse_required_positive_number(text: str, label: str) -> float:
    value = parse_optional_metric_number(text, label)
    require(value is not None and value > 0.0, f"Expected positive finite number for {label}: {text!r}")
    return value


def reconstruct_event_names(raw_event_names: list[str]) -> list[str]:
    if not any(name.startswith(" ") for name in raw_event_names):
        return list(raw_event_names)
    stack: list[str] = []
    flattened: list[str] = []
    for raw_name in raw_event_names:
        spaces = len(raw_name) - len(raw_name.lstrip(" "))
        require(spaces % 8 == 0, f"Invalid 8-space event indentation in D3DPERF_EVENTS.xls: {raw_name!r}")
        depth = spaces // 8
        require(depth <= len(stack), f"Skipped indentation depth in D3DPERF_EVENTS.xls: {raw_name!r}")
        stack = stack[:depth] + [raw_name[spaces:]]
        flattened.append("/".join(stack))
    return flattened


def parse_repro_info(path: Path, expected_clocks: str | None = None) -> dict[str, Any]:
    rows = parse_tsv_table(path)
    entries: dict[str, list[str]] = {}
    for row in rows:
        key = row[0].strip()
        if not key:
            continue
        entries.setdefault(key, []).append(row[1].strip())
    clock_values = entries.get("GPU Clocks", [])
    if expected_clocks is not None:
        require(expected_clocks in CLOCK_POLICY_LABELS, f"Unknown clock policy: {expected_clocks}")
        expected_label = CLOCK_POLICY_LABELS[expected_clocks]
        require(
            clock_values == [expected_label],
            f"Nsight REPRO_INFO.xls reported GPU Clocks={clock_values!r}, expected [{expected_label!r}]",
        )
    return {
        "file": path.name,
        "sha256": digest(path),
        "gpuClocks": clock_values[0] if len(clock_values) == 1 else clock_values,
        "entries": {k: (v[0] if len(v) == 1 else v) for k, v in entries.items()},
    }


def match_event_row(event_names: list[str], candidates: tuple[str, ...], range_key: str) -> tuple[int, str] | None:
    for target in candidates:
        exact = [idx for idx, name in enumerate(event_names) if name == target]
        if len(exact) == 1:
            return exact[0], event_names[exact[0]]
        require(len(exact) <= 1, f"Ambiguous exact Nsight marker for {range_key}: {target}")
        suffix = "/" + target
        nested = [idx for idx, name in enumerate(event_names) if name.endswith(suffix)]
        if len(nested) == 1:
            return nested[0], event_names[nested[0]]
        require(len(nested) <= 1, f"Ambiguous nested Nsight marker for {range_key}: *{suffix}")
    return None


def parse_nsight_export_dir(
    export_dir: Path,
    *,
    expected_clocks: str | None = None,
) -> dict[str, Any]:
    export_dir = Path(export_dir).resolve()
    regimes_path = export_dir / "GPUTRACE_REGIMES.xls"
    events_path = export_dir / "D3DPERF_EVENTS.xls"
    repro_path = export_dir / "REPRO_INFO.xls"
    for path in (regimes_path, events_path, repro_path):
        require(path.is_file() and path.stat().st_size > 0, f"Missing or empty Nsight export table: {path}")

    regimes = parse_tsv_table(regimes_path)
    events = parse_tsv_table(events_path)
    repro = parse_repro_info(repro_path, expected_clocks=expected_clocks)

    require(regimes[0][0] == "flattened_event_name", f"Unexpected GPUTRACE_REGIMES.xls header: {regimes[0][0]!r}")
    require(events[0][0] == "event_text" and len(events[0]) >= 2, f"Unexpected D3DPERF_EVENTS.xls header: {events[0]!r}")
    require(
        all("time" in header.lower() or "duration" in header.lower() for header in events[0][1:]),
        f"Unexpected D3DPERF_EVENTS.xls time columns: {events[0]!r}",
    )

    event_names = reconstruct_event_names([row[0] for row in events[1:]])
    regime_names = [row[0] for row in regimes[1:]]
    require(regime_names == event_names, "D3DPERF_EVENTS.xls and GPUTRACE_REGIMES.xls event rows do not align")

    # Preserve exact duplicate column occurrences separately (never silently fold).
    headers = regimes[0]
    column_meta: list[dict[str, Any]] = []
    seen_counts: dict[str, int] = {}
    for col_idx in range(1, len(headers)):
        col_name = headers[col_idx]
        occ = seen_counts.get(col_name, 0) + 1
        seen_counts[col_name] = occ
        column_meta.append({
            "column": col_idx + 1,
            "name": col_name,
            "occurrence": occ,
            "key": f"{col_name}#{occ}" if headers.count(col_name) > 1 else col_name,
            "category": classify_metric(col_name),
        })

    selections: dict[str, Any] = {}
    for range_key, candidates in RANGE_CANDIDATES.items():
        matched = match_event_row(event_names, candidates, range_key)
        if matched is None:
            require(
                range_key not in REQUIRED_RANGES,
                f"Required Nsight marker range '{range_key}' not found in D3DPERF_EVENTS.xls; "
                f"tried {list(candidates)}; available events={event_names[:25]}",
            )
            selections[range_key] = None
            continue

        row_idx, marker = matched
        event_row = events[row_idx + 1]
        regime_row = regimes[row_idx + 1]
        durations = [
            parse_required_positive_number(cell, f"{range_key}.duration[{i}]")
            for i, cell in enumerate(event_row[1:])
        ]

        metrics: list[dict[str, Any]] = []
        numeric_count = 0
        category_counts: dict[str, int] = {}
        for meta in column_meta:
            raw_cell = regime_row[meta["column"] - 1]
            parsed = parse_optional_metric_number(raw_cell, f"{range_key}.{meta['key']}")
            if parsed is not None:
                numeric_count += 1
                category_counts[meta["category"]] = category_counts.get(meta["category"], 0) + 1
            metrics.append({
                "key": meta["key"],
                "name": meta["name"],
                "column": meta["column"],
                "occurrence": meta["occurrence"],
                "category": meta["category"],
                "value": parsed,
                "rawValue": raw_cell,
            })

        require(numeric_count > 0, f"Nsight marker range '{range_key}' ({marker}) exported zero numeric metrics")
        selections[range_key] = {
            "marker": marker,
            "row": row_idx + 2,
            "durationMsColumns": durations,
            "durationHeaders": events[0][1:],
            "numericMetricCount": numeric_count,
            "categoryCounts": category_counts,
            "metrics": metrics,
        }

    frame_tables: dict[str, Any] = {}
    for optional_name in ("FRAME.xls", "GPUTRACE_FRAME.xls"):
        opt_path = export_dir / optional_name
        if opt_path.is_file() and opt_path.stat().st_size > 0:
            frame_tables[optional_name] = {"file": optional_name, "sha256": digest(opt_path), "bytes": opt_path.stat().st_size}

    return {
        "exportDirectory": export_dir.name,
        "regimesSha256": digest(regimes_path),
        "eventsSha256": digest(events_path),
        "reproInfo": repro,
        "frameTables": frame_tables,
        "totalEventCount": len(event_names),
        "totalMetricColumnCount": len(column_meta),
        "eventNames": event_names,
        "selections": selections,
    }


def detect_counter_warnings(combined_log: str) -> list[str]:
    warnings: list[str] = []
    for line in combined_log.splitlines():
        for pattern in COUNTER_WARNING_PATTERNS:
            if pattern.search(line):
                warnings.append(line.strip())
                break
    return warnings


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    arms = parse_arms_argument(args.arms)
    require(1 <= args.freeze_frame < args.trace_frame < args.warmup,
            "Require 1 <= freeze_frame < trace_frame < warmup")
    require(args.timing_frames >= 1, "timing_frames must be >= 1")
    output = args.output.resolve()
    require(not output.exists(), f"Prepare requires a new output directory: {output}")

    # Build exact production DisplacedPlane graph/cases via MeasureCLASTessellation.prepare
    # into a temporary staging dir inside output, then emit clean per-arm fixtures.
    temp_base = output / "_base"
    base_args = argparse.Namespace(
        sample=args.sample,
        output=temp_base,
        width=args.width,
        height=args.height,
        warmup=args.warmup,
        frames=args.timing_frames,
    )
    base.prepare(base_args)
    try:
        base_fixture = read(temp_base / "Fixture.json")
        base_graph = read(temp_base / "triangles" / "Graph.json")
        base_cases = read(temp_base / "triangles" / "Cases.json")
        base_cases["synchronizationValidation"] = False
        base_cases["frames"] = args.warmup + args.timing_frames + 1
        base_cases["warmupFrames"] = args.warmup
        base_cases["timingFrames"] = args.timing_frames
        base_cases["nsightTraceFrame"] = args.trace_frame
        base_cases["cases"][0]["freezeResidencyFrame"] = args.freeze_frame
        base_cases["cases"][0].pop("captureTessellationNativeSizes", None)

        for arm in arms:
            spec = ARM_CATALOG[arm]
            arm_dir = output / arm
            arm_dir.mkdir(parents=True, exist_ok=False)
            graph = copy.deepcopy(base_graph)
            props = vbuffer_properties(graph)
            props.update(spec["properties"])
            props["benchmarkCLASBuildSizes"] = False
            save(arm_dir / "Graph.json", graph)
            save(arm_dir / "Cases.json", copy.deepcopy(base_cases))
    finally:
        shutil.rmtree(temp_base, ignore_errors=True)

    fixture = {
        "protocol": PROTOCOL,
        "baseProtocol": base_fixture["protocol"],
        "scope": (
            "Diagnostic single-frame Nsight GPU Trace Profiler hardware-counter comparison "
            "on fixed 1444x694 DisplacedPlane CLAS tessellation workload (residency frozen "
            "at frame 16, exact HDR/depth/shadow equality, Medium-integrity staged runtime). "
            "Hardware attribution only; not timing acceptance."
        ),
        "sample": str(args.sample.resolve()),
        "width": args.width,
        "height": args.height,
        "freezeResidencyFrame": args.freeze_frame,
        "nsightTraceFrame": args.trace_frame,
        "warmupFrames": args.warmup,
        "timingFrames": args.timing_frames,
        "frames": args.warmup + args.timing_frames + 1,
        "arms": arms,
        "armDefinitions": {arm: ARM_CATALOG[arm] for arm in arms},
    }
    save(output / "Fixture.json", fixture)
    validate_fixtures(output)
    return fixture


def validate_fixtures(fixtures_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    fixtures_dir = Path(fixtures_dir).resolve()
    fixture = read(fixtures_dir / "Fixture.json")
    require(fixture.get("protocol") == PROTOCOL, f"Unsupported fixture protocol: {fixture.get('protocol')}")
    arms = fixture.get("arms", [])
    require(isinstance(arms, list) and len(arms) >= 2 and len(set(arms)) == len(arms), "Invalid fixture arm list")
    require("triangles" in arms and all(arm in ARM_CATALOG for arm in arms), "Fixture arms must be registered and include triangles")
    require(
        1 <= fixture["freezeResidencyFrame"] < fixture["nsightTraceFrame"] < fixture["warmupFrames"]
        and fixture["timingFrames"] >= 1
        and fixture["frames"] == fixture["warmupFrames"] + fixture["timingFrames"] + 1,
        "Invalid fixture frame schedule",
    )

    configs: dict[str, dict[str, Any]] = {}
    graphs: dict[str, dict[str, Any]] = {}
    baseline_normalized: dict[str, Any] | None = None
    baseline_config: dict[str, Any] | None = None

    for arm in arms:
        spec = ARM_CATALOG[arm]
        cfg = read(fixtures_dir / arm / "Cases.json")
        graph = read(fixtures_dir / arm / "Graph.json")
        require(cfg.get("version") == 2 and cfg.get("synchronizationValidation", False) is False,
                "Invalid counter Cases.json policy")
        require(cfg.get("nsightTraceFrame") == fixture["nsightTraceFrame"], "Cases.json nsightTraceFrame mismatch")
        require(cfg.get("frames") == fixture["frames"] and cfg.get("warmupFrames") == fixture["warmupFrames"]
                and cfg.get("timingFrames") == fixture["timingFrames"], "Cases.json frame schedule mismatch")
        require(len(cfg.get("cases", [])) == 1, "Counter Cases.json must have exactly one case")
        case = cfg["cases"][0]
        require(case.get("freezeResidencyFrame") == fixture["freezeResidencyFrame"], "Cases.json freezeResidencyFrame mismatch")
        require(not case.get("captureTessellationNativeSizes", False), "Counter run must not enable native size readbacks")
        require(case.get("tessellationReceipt") is True, "Counter run requires tessellationReceipt")
        require(case.get("width") == fixture["width"] and case.get("height") == fixture["height"], "Resolution mismatch")

        props = vbuffer_properties(graph)
        require(props.get("benchmarkCLASBuildSizes") is False, "Counter graph must keep benchmarkCLASBuildSizes=false")
        for key, expected_val in spec["properties"].items():
            require(props.get(key) == expected_val, f"Arm {arm} graph property {key} mismatch")

        normalized = normalize_graph(graph)
        if baseline_normalized is None:
            baseline_normalized = normalized
            baseline_config = cfg
        else:
            require(normalized == baseline_normalized, f"Arm {arm} graph differs beyond CLAS template strategy keys")
            require(cfg == baseline_config, f"Arm {arm} Cases.json differs from baseline")

        configs[arm] = cfg
        graphs[arm] = graph

    return fixture, configs, graphs


def inspect_cmake_build_type(exe: Path) -> dict[str, Any]:
    cache_path = exe.resolve().parent.parent / "CMakeCache.txt"
    require(cache_path.is_file(), f"Missing CMakeCache.txt alongside build output: {cache_path}")
    text = cache_path.read_text(encoding="utf-8", errors="replace")
    build_type = "Unknown"
    has_nsight = False
    for line in text.splitlines():
        if line.startswith("CMAKE_BUILD_TYPE:STRING="):
            build_type = line.split("=", 1)[1].strip()
        elif line.startswith("METALLIC_HAS_NSIGHT_GRAPHICS_CAPTURE:INTERNAL="):
            has_nsight = line.split("=", 1)[1].strip() in ("1", "ON", "TRUE")
    require(build_type in ("Release", "RelWithDebInfo"),
            f"Diagnostic counter capture requires an optimized Release or RelWithDebInfo build, got {build_type!r}")
    require(has_nsight, f"Build tree {cache_path.parent} does not have METALLIC_HAS_NSIGHT_GRAPHICS_CAPTURE=1")
    return {
        "buildDirectory": str(cache_path.parent),
        "cmakeCacheSha256": digest(cache_path),
        "buildType": build_type,
        "hasNsightGraphicsCapture": has_nsight,
    }


def verify_gtest_material_baseline_pass(app_dir: Path, arm: str) -> str:
    tests_xml = app_dir / "Tests.xml"
    if tests_xml.is_file():
        xml_root = ET.parse(tests_xml).getroot()
        require(
            len(list(xml_root.iter("testcase"))) == 1
            and not list(xml_root.iter("failure"))
            and not list(xml_root.iter("skipped")),
            f"Arm {arm}: failed or skipped MaterialBaseline GTest execution",
        )
        return "Tests.xml"

    # Under Nsight GPU Trace `--auto-export`, ngfx terminates the target right
    # after GTest teardown completes, before GoogleTest flushes Tests.xml.
    # Fall back strictly to the test harness's own parent-result.json receipt
    # (paired with MaterialBaseline.json status == "passed" verified next).
    parent_results = sorted(app_dir.glob("reports/*/cases/0/parent-result.json"))
    require(
        len(parent_results) == 1,
        f"Arm {arm}: missing Tests.xml and expected exactly 1 reports/*/cases/0/parent-result.json under {app_dir}, found {len(parent_results)}",
    )
    parent = read(parent_results[0])
    require(
        parent.get("id") == "RHIRendering.material_phase0_baseline"
        and parent.get("status") == "Pass"
        and parent.get("executed") is True
        and parent.get("failed") is False
        and parent.get("skipped") is not True,
        f"Arm {arm}: failed or unexpected parent-result.json receipt: {parent}",
    )
    return parent_results[0].relative_to(app_dir).as_posix()


def analyze_material_baseline(
    app_dir: Path,
    config: dict[str, Any],
    expected_graph: dict[str, Any],
    arm: str,
) -> dict[str, Any]:
    import numpy as np

    spec = ARM_CATALOG[arm]
    gtest_receipt_source = verify_gtest_material_baseline_pass(app_dir, arm)

    report = read(app_dir / "MaterialBaseline.json")
    require(report.get("status") == "passed", f"Arm {arm}: MaterialBaseline.json status is {report.get('status')!r}")
    require(report.get("validation") is False and report.get("synchronizationValidation") is False,
            f"Arm {arm}: validation must be disabled during GPU Trace")
    require(report.get("diagnostic") is True and report.get("performanceEligible") is False,
            f"Arm {arm}: GPU Trace run must be marked diagnostic and performanceEligible=false")
    require(report.get("shaderOptimization") == "O1", f"Arm {arm}: unexpected shaderOptimization={report.get('shaderOptimization')!r}")
    require(len(report.get("cases", [])) == 1, f"Arm {arm}: expected 1 MaterialBaseline case")

    case = report["cases"][0]
    expected_case = config["cases"][0]
    require(all(case.get(k) == v for k, v in expected_case.items()), f"Arm {arm}: case spec mismatch")
    require(case.get("resolvedGraph") == expected_graph, f"Arm {arm}: resolved graph mismatch")
    require(
        case.get("streamingFreeze") == {
            "node": expected_case["freezeStreamingNode"],
            "appliedFrame": expected_case["freezeResidencyFrame"],
            "property": "benchmarkFreezeResidency",
        },
        f"Arm {arm}: residency freeze was not applied at frame {expected_case['freezeResidencyFrame']}",
    )

    sdk_trace = case.get("sdkTrace", {})
    require(
        sdk_trace.get("complete") is True
        and sdk_trace.get("frame") == config["nsightTraceFrame"]
        and sdk_trace.get("frames") == 1,
        f"Arm {arm}: incomplete or mismatched sdkTrace receipt: {sdk_trace}",
    )

    frames = case.get("frames", [])
    warmup_frames = case.get("warmup", [])
    require(len(warmup_frames) == config["warmupFrames"] and len(frames) == config["timingFrames"],
            f"Arm {arm}: unexpected warmup/timing frame count")

    # Verify backend identity & frozen stream provenance across all post-warmup frames.
    backend_identity: dict[str, Any] | None = None
    source_identity: str | None = None
    input_identity: dict[str, Any] | None = None
    timings: dict[str, list[float]] = {
        "clasMs": [],
        "tessellationMs": [],
        "shadowsMs": [],
        "shadowTraceMs": [],
        "shadowCopyMs": [],
        "graphMs": [],
    }
    for frame in frames:
        vbuffer = next(n for n in frame["nodes"] if n["name"] == "VBuffer")
        shadows = next(n for n in frame["nodes"] if n["name"] == "Shadows")
        def section_ms(node: dict[str, Any], name: str) -> float:
            matches = [s["gpuMs"] for s in node["sections"] if s["name"] == name]
            require(len(matches) == 1, f"Arm {arm}: missing unique GPU section {name}")
            return base.finite_time(matches[0], name)

        timings["clasMs"].append(section_ms(vbuffer, "Tessellation CLAS build"))
        timings["tessellationMs"].append(section_ms(vbuffer, "CLAS tessellation") + section_ms(vbuffer, "Tessellation publish"))
        timings["shadowsMs"].append(base.finite_time(shadows["gpuMs"], "Shadows"))
        timings["shadowTraceMs"].append(section_ms(shadows, "Shadow trace"))
        timings["shadowCopyMs"].append(section_ms(shadows, "Publish shadow"))
        timings["graphMs"].append(base.finite_time(frame["graphMs"], "graphMs"))

        profiles = [p for p in frame["streaming"] if p["passName"] == "VBuffer"]
        require(len(profiles) == 1, f"Arm {arm}: missing unique VBuffer streaming identity")
        profile = profiles[0]
        raw_id = profile["tessellationIdentity"]
        identity = json.loads(raw_id) if isinstance(raw_id, str) else raw_id
        require(identity["mode"] == spec["expectedMode"] and identity["enabled"] is True,
                f"Arm {arm}: unexpected tessellation mode in identity")
        require(identity["templateShape"] == spec["expectedTemplateShape"], f"Arm {arm}: templateShape mismatch")
        require(identity["instantiationFlags"] == spec["expectedInstantiationFlags"], f"Arm {arm}: instantiationFlags mismatch")
        require(identity["templateBoundsMode"] == spec["expectedTemplateBounds"], f"Arm {arm}: templateBoundsMode mismatch")
        require(identity["patternCount"] == spec["expectedPatternCount"], f"Arm {arm}: patternCount mismatch")
        require(identity["templateVariantCount"] == spec["expectedVariantCount"], f"Arm {arm}: templateVariantCount mismatch")
        require(identity["nativeTemplateCount"] == spec["expectedNativeTemplateCount"], f"Arm {arm}: nativeTemplateCount mismatch")
        require(identity["diagnosticBuildSizes"] is False, f"Arm {arm}: diagnosticBuildSizes must be false during trace")
        if spec["expectedMode"] == "templates":
            require(identity["templatesReady"] is True, f"Arm {arm}: templatesReady is false")
        if spec["expectedTemplateBounds"] == "geometry":
            require(identity["boundedTemplatesReady"] is True, f"Arm {arm}: boundedTemplatesReady is false")
        else:
            require(identity["boundedTemplatesReady"] is False and identity["templateBounds"] is None,
                    f"Arm {arm}: unexpected bounded template state")

        cur_input = {k: profile[k] for k in ("originalTopologyHash", "primitiveMetadataHash", "residentPages", "textureResidentBytes")}
        if backend_identity is None:
            backend_identity = identity
            source_identity = profile["diagnosticSourceIdentity"]
            input_identity = cur_input
        else:
            require(identity == backend_identity, f"Arm {arm}: tessellation identity drifted within run")
            require(profile["diagnosticSourceIdentity"] == source_identity, f"Arm {arm}: source identity drifted")
            require(cur_input == input_identity, f"Arm {arm}: frozen input identity drifted")

    counts = case.get("tessellationCounts")
    require(isinstance(counts, list) and len(counts) == 4 and counts[0] > 0 and counts[1] > 0 and counts[2:] == [0, 0],
            f"Arm {arm}: invalid tessellationCounts={counts}")
    require(case.get("templateBoundFallbacks") == 0 and case.get("templateBoundFallbackObserved") is False,
            f"Arm {arm}: template bound fallback observed")
    assert backend_identity is not None and input_identity is not None
    require(case.get("templatePoolGeneration") == backend_identity.get("templatePoolGeneration"),
            f"Arm {arm}: templatePoolGeneration drifted before proof frame")
    input_identity["tessellationCounts"] = counts

    # Verify exact HDR, depth, and shadow output readbacks.
    hdr_format = case.get("format")
    require(hdr_format in ("RGBA16F", "RGBA32F"), f"Arm {arm}: invalid HDR format {hdr_format!r}")
    hdr_path = app_dir / case["image"]
    require(hdr_path.parent == app_dir and hdr_path.is_file(), f"Arm {arm}: missing HDR readback {hdr_path}")
    pixels = np.fromfile(hdr_path, dtype="<f2" if hdr_format == "RGBA16F" else "<f4")
    require(pixels.size == expected_case["width"] * expected_case["height"] * 4 and np.isfinite(pixels).all()
            and case.get("validHDR") is True and case.get("nonfiniteComponents") == 0,
            f"Arm {arm}: invalid or nonfinite HDR readback")
    outputs: dict[str, Any] = {
        "HDR": {"sha256": digest(hdr_path), "bytes": hdr_path.stat().st_size, "format": hdr_format},
    }
    captures = case.get("captures", [])
    require([c["output"] for c in captures] == expected_case["captureOutputs"],
            f"Arm {arm}: missing depth/shadow correctness captures")
    for cap in captures:
        cap_path = app_dir / cap["file"]
        require(cap_path.parent == app_dir and cap_path.is_file() and cap_path.stat().st_size == cap["bytes"] > 0,
                f"Arm {arm}: invalid capture file {cap_path}")
        expected_bytes = expected_case["width"] * expected_case["height"] * (4 if cap["output"] == "VBuffer.depth" else 1)
        require(cap["bytes"] == expected_bytes, f"Arm {arm}: truncated capture {cap['output']}")
        if cap["output"] == "VBuffer.depth":
            require(np.isfinite(np.fromfile(cap_path, dtype="<f4")).all(), f"Arm {arm}: nonfinite depth capture")
        outputs[cap["output"]] = {"sha256": digest(cap_path), "bytes": cap["bytes"], "format": cap["format"]}

    return {
        "gtestReceiptSource": gtest_receipt_source,
        "sdkTrace": sdk_trace,
        "identity": backend_identity,
        "sourceIdentity": source_identity,
        "inputs": input_identity,
        "outputs": outputs,
        "shaderDebugMode": report.get("shaderDebugMode"),
        "shaderOptimization": report.get("shaderOptimization"),
        "postWarmupTimestampsMs": {k: {"median": statistics.median(v), "frames": v} for k, v in timings.items()},
    }


def find_export_dir(capture_dir: Path) -> Path:
    matches = sorted(capture_dir.glob("*/GPUTRACE_REGIMES.xls"))
    if not matches:
        matches = sorted(capture_dir.rglob("GPUTRACE_REGIMES.xls"))
    require(len(matches) == 1, f"Expected exactly 1 GPUTRACE_REGIMES.xls under {capture_dir}, found {len(matches)}")
    return matches[0].parent


def inspect_arm_run(
    run_dir: Path,
    arm: str,
    config: dict[str, Any],
    expected_graph: dict[str, Any],
    *,
    expected_clocks: str,
    fail_on_counter_warning: bool = True,
    check_on_disk_binaries: bool = False,
) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    staging_dir = run_dir / "nsight"
    app_dir = run_dir / "app"
    manifest_path = staging_dir / "CaptureManifest.json"
    require(manifest_path.is_file(), f"Missing NsightCaptureStaging manifest: {manifest_path}")

    manifest_check = staging.verify_manifest(
        manifest_path,
        check_on_disk_binaries=check_on_disk_binaries,
        require_replay=False,
        require_html_report=False,
        require_scene_stream_write=False,
    )
    capture_manifest = staging.load_json(manifest_path)

    stdout_path = staging_dir / "stdout.log"
    stderr_path = staging_dir / "stderr.log"
    stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
    combined_log = stdout_text + "\n" + stderr_text
    require("Succeeded to export data:" in combined_log,
            f"Arm {arm}: Nsight GPU Trace auto-export did not report completion in {stdout_path}")
    warnings = detect_counter_warnings(combined_log)
    if fail_on_counter_warning and warnings:
        raise ValueError(f"Arm {arm}: Nsight counter collection warning(s) require review: {warnings[0]}")

    export_dir = find_export_dir(staging_dir / "capture")
    trace_counters = parse_nsight_export_dir(export_dir, expected_clocks=expected_clocks)
    baseline_result = analyze_material_baseline(app_dir, config, expected_graph, arm)

    target_procs = capture_manifest.get("targetProcesses", [])
    return {
        "arm": arm,
        "directory": run_dir.name,
        "captureManifestSha256": digest(manifest_path),
        "integrity": {
            "host": capture_manifest["host"]["tokenIntegrity"],
            "targets": [
                {
                    "pid": proc.get("pid"),
                    "imagePath": proc.get("imagePath"),
                    "tokenIntegrity": proc.get("tokenIntegrity"),
                }
                for proc in target_procs
            ],
            "manifestVerified": manifest_check["verified"],
        },
        "nsight": capture_manifest["nsight"],
        "gpu": capture_manifest["gpu"],
        "traceArtifact": {
            "path": capture_manifest["artifacts"]["tracePath"],
            "sha256": capture_manifest["artifacts"]["traceSha256"],
            "sizeBytes": capture_manifest["artifacts"]["traceSizeBytes"],
        },
        "counterWarnings": warnings,
        "baseline": baseline_result,
        "traceCounters": trace_counters,
    }


def _relative_delta(candidate: float, baseline: float) -> float | None:
    if baseline == 0.0:
        return None
    return (candidate - baseline) / baseline


def _summarize_series(values: list[float]) -> dict[str, Any]:
    med = statistics.median(values)
    lo, hi = min(values), max(values)
    spread = (hi - lo) / med if med > 0.0 else (0.0 if hi == 0.0 else None)
    return {
        "values": values,
        "n": len(values),
        "median": med,
        "minimum": lo,
        "maximum": hi,
        "relativeSpread": spread,
    }


def summarize_runs(runs: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    require(runs, "No counter runs to summarize")
    ref = runs[0]
    ref_inputs = ref["baseline"]["inputs"]
    ref_outputs = ref["baseline"]["outputs"]
    ref_clocks = ref["traceCounters"]["reproInfo"]["gpuClocks"]
    ref_gpu = ref["gpu"]["driverVersion"]
    ref_nsight = ref["nsight"]["ngfxVersion"]

    for row in runs:
        require(row["baseline"]["inputs"] == ref_inputs,
                f"Published input/patch/BLAS identity drifted in {row['directory']}")
        require(row["baseline"]["outputs"] == ref_outputs,
                f"Exact HDR/depth/shadow output mismatch in {row['directory']}")
        require(row["traceCounters"]["reproInfo"]["gpuClocks"] == ref_clocks,
                f"GPU clock policy drifted in {row['directory']}")
        require(row["gpu"]["driverVersion"] == ref_gpu and row["nsight"]["ngfxVersion"] == ref_nsight,
                f"GPU driver or Nsight version drifted in {row['directory']}")
        require(row["integrity"]["host"]["mediumOrHigher"] is True,
                f"Host integrity below Medium in {row['directory']}")
        require(
            bool(row["integrity"]["targets"])
            and all(t["tokenIntegrity"]["mediumOrHigher"] is True for t in row["integrity"]["targets"]),
            f"Target process integrity below Medium in {row['directory']}",
        )

    # Check within-arm identity stability (ignoring templatePoolGeneration across processes).
    by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    for row in runs:
        require(row["arm"] in by_arm, f"Unexpected arm in runs: {row['arm']}")
        by_arm[row["arm"]].append(row)
    for arm, arm_runs in by_arm.items():
        require(arm_runs, f"Missing runs for arm {arm}")
        def stable_id(r: dict[str, Any]) -> dict[str, Any]:
            d = dict(r["baseline"]["identity"])
            d.pop("templatePoolGeneration", None)
            return d
        first_id = stable_id(arm_runs[0])
        for other in arm_runs[1:]:
            require(stable_id(other) == first_id, f"Within-arm tessellation identity drifted for {arm}")

    # Aggregate every selected range across repeats per arm.
    range_summaries: dict[str, Any] = {}
    for range_key in RANGE_CANDIDATES:
        present_arms = [arm for arm in arms if all(r["traceCounters"]["selections"].get(range_key) is not None for r in by_arm[arm])]
        if len(present_arms) != len(arms):
            require(range_key not in REQUIRED_RANGES, f"Required range '{range_key}' missing in one or more arms")
            range_summaries[range_key] = None
            continue

        arm_data: dict[str, Any] = {}
        first_selection = by_arm[arms[0]][0]["traceCounters"]["selections"][range_key]
        metric_schema = [(m["key"], m["name"], m["column"], m["occurrence"], m["category"]) for m in first_selection["metrics"]]

        for arm in arms:
            arm_runs = by_arm[arm]
            markers = {r["traceCounters"]["selections"][range_key]["marker"] for r in arm_runs}
            require(len(markers) == 1, f"Marker path drifted within arm {arm} for range {range_key}")
            dur_cols_count = len(arm_runs[0]["traceCounters"]["selections"][range_key]["durationMsColumns"])
            duration_summaries = [
                _summarize_series([r["traceCounters"]["selections"][range_key]["durationMsColumns"][col] for r in arm_runs])
                for col in range(dur_cols_count)
            ]

            metric_rows: dict[str, Any] = {}
            for idx, (mkey, mname, mcol, mocc, mcat) in enumerate(metric_schema):
                vals: list[float] = []
                raw_vals: list[str] = []
                for r in arm_runs:
                    entry = r["traceCounters"]["selections"][range_key]["metrics"][idx]
                    require(entry["key"] == mkey and entry["name"] == mname and entry["column"] == mcol,
                            f"GPUTRACE_REGIMES.xls column schema drifted in {r['directory']}")
                    raw_vals.append(entry["rawValue"])
                    if entry["value"] is not None:
                        vals.append(entry["value"])
                metric_rows[mkey] = {
                    "key": mkey,
                    "name": mname,
                    "column": mcol,
                    "occurrence": mocc,
                    "category": mcat,
                    "availableCount": len(vals),
                    "totalCount": len(arm_runs),
                    "summary": _summarize_series(vals) if len(vals) == len(arm_runs) else None,
                    "rawValues": raw_vals,
                }
            arm_data[arm] = {
                "marker": next(iter(markers)),
                "durationMsColumns": duration_summaries,
                "metrics": metric_rows,
            }

        # Compute arm-to-arm deltas against triangles (and templates when present).
        comparisons: dict[str, Any] = {}
        base_metrics = arm_data["triangles"]["metrics"]
        c0_metrics = arm_data["templates"]["metrics"] if "templates" in arm_data else None
        for arm in arms:
            if arm == "triangles":
                continue
            cand_metrics = arm_data[arm]["metrics"]
            metric_deltas: dict[str, Any] = {}
            for mkey, _, _, _, mcat in metric_schema:
                c_sum = cand_metrics[mkey]["summary"]
                b_sum = base_metrics[mkey]["summary"]
                vs_tri = _relative_delta(c_sum["median"], b_sum["median"]) if (c_sum and b_sum) else None
                vs_c0 = None
                if c0_metrics is not None and arm != "templates":
                    c0_sum = c0_metrics[mkey]["summary"]
                    if c_sum and c0_sum:
                        vs_c0 = _relative_delta(c_sum["median"], c0_sum["median"])
                metric_deltas[mkey] = {
                    "category": mcat,
                    "candidateMedian": c_sum["median"] if c_sum else None,
                    "trianglesMedian": b_sum["median"] if b_sum else None,
                    "deltaVsTriangles": vs_tri,
                    "deltaVsTemplates": vs_c0,
                }
            dur_vs_tri = [
                _relative_delta(c_d["median"], b_d["median"])
                for c_d, b_d in zip(arm_data[arm]["durationMsColumns"], arm_data["triangles"]["durationMsColumns"])
            ]
            comparisons[arm] = {
                "durationDeltaVsTriangles": dur_vs_tri,
                "metrics": metric_deltas,
            }

        range_summaries[range_key] = {
            "metricSchema": [
                {"key": k, "name": n, "column": c, "occurrence": o, "category": cat}
                for k, n, c, o, cat in metric_schema
            ],
            "arms": arm_data,
            "comparisons": comparisons,
        }

    # Summarize post-warmup timestamp context (strictly informational / diagnostic).
    timestamp_context: dict[str, Any] = {}
    for arm in arms:
        arm_runs = by_arm[arm]
        timestamp_context[arm] = {
            metric: _summarize_series([r["baseline"]["postWarmupTimestampsMs"][metric]["median"] for r in arm_runs])
            for metric in ("clasMs", "tessellationMs", "shadowsMs", "shadowTraceMs", "shadowCopyMs", "graphMs")
        }

    return {
        "protocol": PROTOCOL,
        "measurementKind": "diagnostic-hardware-counters",
        "performanceAcceptance": False,
        "arms": arms,
        "repeatsPerArm": len(by_arm["triangles"]),
        "totalProcesses": len(runs),
        "exactOutputsMatch": True,
        "outputs": ref_outputs,
        "inputs": ref_inputs,
        "gpuClocks": ref_clocks,
        "gpuDriverVersion": ref_gpu,
        "nsightVersion": ref_nsight,
        "postWarmupTimestampContextMs": timestamp_context,
        "ranges": range_summaries,
    }


def file_manifest(directory: Path) -> dict[str, str]:
    directory = Path(directory).resolve()
    return {
        path.relative_to(directory).as_posix(): digest(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
        and path.name != "Manifest.json"
        and "staged-runtime" not in path.relative_to(directory).parts
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    exe = args.exe.resolve()
    fixtures = args.fixtures.resolve()
    output = args.output.resolve()
    require(exe.is_file(), f"Executable does not exist: {exe}")
    require(not output.exists(), f"Output directory must not already exist: {output}")
    require(1 <= args.repeats <= 5, "repeats must be in [1, 5]")
    require(30 <= args.timeout <= 1800, "timeout must be in [30, 1800]")
    require(not os.environ.get("VK_INSTANCE_LAYERS"),
            "VK_INSTANCE_LAYERS is set; unset validation/external layers before GPU Trace counter collection")

    fixture, configs, graphs = validate_fixtures(fixtures)
    arms: list[str] = list(fixture["arms"])
    build_info = inspect_cmake_build_type(exe)

    tools = staging.discover_nsight_tools(
        ngfx_path=args.ngfx,
        ngfx_replay_path=None,
        nsight_root=args.nsight_root,
    )
    require(tools["ngfx"] is not None, "Nsight Graphics ngfx.exe not found; pass --ngfx or --nsight-root")

    locks = [ROOT / "build/shader-experiment.lock", ROOT / "build/material-phase0.lock"]
    require(not any(lock.exists() for lock in locks), "Another cooperative GPU experiment owns the lock")
    locks[0].parent.mkdir(parents=True, exist_ok=True)
    with locks[0].open("x", encoding="utf-8") as lock_stream:
        json.dump({"pid": os.getpid(), "output": str(output), "protocol": PROTOCOL}, lock_stream)

    output.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "protocol": PROTOCOL,
        "status": "running",
        "createdUtc": utc_now_iso(),
        "repositoryRoot": str(ROOT),
        "gitCommit": staging.query_git_commit(ROOT),
        "build": build_info,
        "architecture": args.architecture,
        "metricSet": args.metric_set,
        "clocks": args.clocks,
        "repeats": args.repeats,
        "arms": arms,
        "schedule": arms * args.repeats,
        "extraNgfxArgs": list(args.extra_ngfx_arg),
        "failOnCounterWarning": not args.allow_counter_warnings,
        "runs": [],
    }
    try:
        shutil.copytree(fixtures, output / "fixtures")
        staged_runtime = staging.stage_runtime(exe, output / "staged-runtime")
        staged_exe = Path(staged_runtime["stagedRuntime"]["executable"]).resolve()
        manifest["sourceRuntime"] = staged_runtime["sourceRuntime"]
        manifest["stagedRuntime"] = staged_runtime["stagedRuntime"]
        manifest["fixtureFiles"] = {
            p.relative_to(output / "fixtures").as_posix(): digest(p)
            for p in sorted((output / "fixtures").rglob("*.json"))
        }
        save(output / "CounterExperiment.json", manifest)

        analyzed_runs: list[dict[str, Any]] = []
        extra_ngfx = ["--disable-collect-shader-pipelines", *args.extra_ngfx_arg]

        for run_index, arm in enumerate(manifest["schedule"], 1):
            staging.verify_staged_runtime_against_source(
                manifest["sourceRuntime"],
                manifest["stagedRuntime"],
            )
            run_dir = output / f"{run_index:02d}-{arm}"
            app_dir = run_dir / "app"
            app_dir.mkdir(parents=True, exist_ok=False)
            nsight_dir = run_dir / "nsight"

            arm_cases_path = (output / "fixtures" / arm / "Cases.json").resolve()
            target_args = subprocess.list2cmdline([
                "--gtest_filter=*material_phase0_baseline*",
                "--rhi-no-validation",
                "--output-dir",
                str(app_dir),
                "--gtest_output=xml:" + str(app_dir / "Tests.xml"),
            ])
            env_overrides = {
                "METALLIC_MATERIAL_BASELINE_CASES": str(arm_cases_path),
                "METALLIC_NSIGHT_GRAPHICS_CAPTURE": "0",
                "METALLIC_SHADER_CAPTURE_SYMBOLS": "0",
                "METALLIC_SLANG_OPTIMIZATION": "O1",
                "METALLIC_PIPELINE_RECIPE_DIRECTORY": "",
            }

            started = time.time()
            staging.execute_capture(
                source_exe=staged_exe,
                output_dir=nsight_dir,
                activity="GPU Trace Profiler",
                workload_profile="custom",
                expect_log_patterns=("Succeeded to export data:",),
                ngfx_path=tools["ngfx"],
                nsight_root=args.nsight_root,
                stage=False,
                working_dir=ROOT,
                repo_root=ROOT,
                target_args=target_args,
                env_overrides=env_overrides,
                architecture=args.architecture,
                metric_set_name=args.metric_set,
                start_with_ngfx_sdk=True,
                stop_with_ngfx_sdk=True,
                max_duration_ms=args.max_duration_ms,
                set_gpu_clocks=args.clocks,
                auto_export=True,
                trace_timeout=args.trace_timeout,
                extra_ngfx_args=extra_ngfx,
                timeout_seconds=float(args.timeout),
                verify_replay=False,
                require_driver=True,
            )
            ended = time.time()

            staging.verify_staged_runtime_against_source(
                manifest["sourceRuntime"],
                manifest["stagedRuntime"],
            )

            row = inspect_arm_run(
                run_dir,
                arm,
                configs[arm],
                graphs[arm],
                expected_clocks=args.clocks,
                fail_on_counter_warning=not args.allow_counter_warnings,
                check_on_disk_binaries=False,
            )
            row["startedUnix"] = started
            row["endedUnix"] = ended
            save(run_dir / "Analysis.json", row)
            analyzed_runs.append(row)
            manifest["runs"].append({
                "index": run_index,
                "arm": arm,
                "directory": run_dir.name,
                "startedUnix": started,
                "endedUnix": ended,
            })
            save(output / "CounterExperiment.json", manifest)
            print(json.dumps({"completed": run_index, "total": len(manifest["schedule"]), "arm": arm}), flush=True)

        summary = summarize_runs(analyzed_runs, arms)
        save(output / "Summary.json", summary)
        manifest["status"] = "complete"
        manifest["completedUtc"] = utc_now_iso()
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save(output / "CounterExperiment.json", manifest)
        # Remove the large staged binary copy before sealing so evidence stays compact;
        # full source+staged SHA-256 and file mandatory labels remain recorded in CounterExperiment.json.
        staged_dir = output / "staged-runtime"
        if staged_dir.is_dir() and not args.keep_staged_runtime:
            shutil.rmtree(staged_dir, ignore_errors=True)
        save(output / "Manifest.json", file_manifest(output))
        if locks[0].exists():
            locks[0].unlink()

    verified = verify(output)
    if args.report_output:
        generate_report(output, args.report_output)
    return verified


def verify(directory: Path) -> dict[str, Any]:
    directory = Path(directory).resolve()
    manifest_hashes = read(directory / "Manifest.json")
    require(manifest_hashes == file_manifest(directory), f"Counter evidence files or hashes changed: {directory}")

    experiment = read(directory / "CounterExperiment.json")
    require(experiment.get("protocol") == PROTOCOL and experiment.get("status") == "complete",
            f"Incomplete or unsupported counter experiment: {experiment.get('status')}")

    fixtures_dir = directory / "fixtures"
    fixture, configs, graphs = validate_fixtures(fixtures_dir)
    archived_fixtures = {
        p.relative_to(fixtures_dir).as_posix(): digest(p)
        for p in sorted(fixtures_dir.rglob("*.json"))
    }
    require(experiment.get("fixtureFiles") == archived_fixtures, "Archived fixtures differ from recorded hashes")

    # Verify source-to-staged binary hashes recorded at launch time.
    src_files = experiment.get("sourceRuntime", {}).get("files", {})
    dst_files = experiment.get("stagedRuntime", {}).get("files", {})
    require(bool(src_files) and set(src_files) == set(dst_files), "Source/staged runtime inventory mismatch")
    for name, src_rec in src_files.items():
        dst_rec = dst_files[name]
        require(src_rec.get("sha256") and src_rec["sha256"] == dst_rec.get("sha256"),
                f"Recorded staged SHA-256 mismatch for {name}")
        require(not dst_rec.get("fileIntegrityLabel", {}).get("belowMedium"),
                f"Recorded staged file has below-Medium mandatory label: {name}")

    arms: list[str] = list(experiment["arms"])
    expected_schedule = arms * experiment["repeats"]
    run_records = experiment.get("runs", [])
    require([r["arm"] for r in run_records] == expected_schedule, "Run schedule mismatch")
    require(len({r["directory"] for r in run_records}) == len(run_records), "Duplicate run directories")

    last_end = -1.0
    analyzed: list[dict[str, Any]] = []
    for record in run_records:
        require(record["startedUnix"] >= last_end and record["endedUnix"] > record["startedUnix"],
                f"Overlapping or invalid process lifetimes at {record['directory']}")
        last_end = record["endedUnix"]
        run_dir = (directory / record["directory"]).resolve()
        require(run_dir.parent == directory, f"Unsafe run directory path: {record['directory']}")
        recomputed = inspect_arm_run(
            run_dir,
            record["arm"],
            configs[record["arm"]],
            graphs[record["arm"]],
            expected_clocks=experiment["clocks"],
            fail_on_counter_warning=experiment.get("failOnCounterWarning", True),
            check_on_disk_binaries=False,
        )
        recomputed["startedUnix"] = record["startedUnix"]
        recomputed["endedUnix"] = record["endedUnix"]
        saved = read(run_dir / "Analysis.json")
        require(recomputed == saved, f"Saved Analysis.json differs from raw evidence in {record['directory']}")
        analyzed.append(recomputed)

    summary = summarize_runs(analyzed, arms)
    require(summary == read(directory / "Summary.json"), "Saved Summary.json differs from recomputed counter summary")
    return {
        "verified": True,
        "protocol": PROTOCOL,
        "arms": arms,
        "repeats": experiment["repeats"],
        "totalProcesses": len(analyzed),
        "exactOutputsMatch": summary["exactOutputsMatch"],
        "gpuClocks": summary["gpuClocks"],
        "shadowDispatchMarker": summary["ranges"]["shadowDispatch"]["arms"]["triangles"]["marker"],
        "shadowDispatchMetricCount": len(summary["ranges"]["shadowDispatch"]["metricSchema"]),
    }


def _fmt_num(value: float | None) -> str:
    if value is None:
        return "N/A"
    if abs(value) >= 1000.0:
        return f"{value:,.2f}"
    if abs(value) >= 10.0:
        return f"{value:.3f}"
    return f"{value:.6f}"


def _fmt_pct(delta: float | None) -> str:
    if delta is None:
        return "N/A"
    return f"{delta * 100.0:+.2f}%"


def generate_report(source_dir: Path, report_dir: Path) -> Path:
    source_dir = Path(source_dir).resolve()
    report_dir = Path(report_dir).resolve()
    require(not report_dir.exists() and not report_dir.is_relative_to(source_dir),
            "Report output must be a fresh directory outside the sealed evidence directory")
    verified = verify(source_dir)
    experiment = read(source_dir / "CounterExperiment.json")
    summary = read(source_dir / "Summary.json")
    arms: list[str] = summary["arms"]
    compare_arms = [arm for arm in arms if arm != "triangles"]

    report_dir.mkdir(parents=True, exist_ok=False)
    shadow = summary["ranges"]["shadowDispatch"]
    schema = shadow["metricSchema"]

    lines: list[str] = [
        "# CLAS Tessellation Shadow Dispatch RT Hardware Counter Attribution",
        "",
        f"- **Protocol**: `{PROTOCOL}` (diagnostic hardware counters; **not** timing acceptance)",
        f"- **Evidence**: `{source_dir}` (`Manifest.json` SHA-256: `{digest(source_dir / 'Manifest.json')}`)",
        f"- **Build**: `{experiment['build']['buildType']}` (`{experiment['build']['buildDirectory']}`), git `{experiment.get('gitCommit')}`",
        f"- **GPU / Driver / Nsight**: driver `{summary['gpuDriverVersion']}`, Nsight `{summary['nsightVersion']}`, arch `{experiment['architecture']}`, metric set `{experiment['metricSet']}`, GPU clocks `{summary['gpuClocks']}`",
        f"- **Medium-Integrity Staging**: verified via `Tools/Perf/NsightCaptureStaging.py` (`{len(experiment['stagedRuntime']['files'])}` staged runtime binaries, all host/target `TokenIntegrityLevel >= Medium`)",
        f"- **Workload & Exactness**: `DisplacedPlane.gltf`, `1444x694`, `freezeResidencyFrame={read(source_dir / 'fixtures/Fixture.json')['freezeResidencyFrame']}`, `nsightTraceFrame={read(source_dir / 'fixtures/Fixture.json')['nsightTraceFrame']}`, `tessellationCounts={summary['inputs']['tessellationCounts']}`, byte-identical `HDR`/`VBuffer.depth`/`Shadows.shadow` across all `{summary['totalProcesses']}` processes",
        "",
        "## Exact Outputs & Marker Ranges",
        "",
        f"- `HDR` (`{summary['outputs']['HDR']['format']}`, `{summary['outputs']['HDR']['bytes']:,}` B): `{summary['outputs']['HDR']['sha256']}`",
        f"- `VBuffer.depth` (`{summary['outputs']['VBuffer.depth']['bytes']:,}` B): `{summary['outputs']['VBuffer.depth']['sha256']}`",
        f"- `Shadows.shadow` (`{summary['outputs']['Shadows.shadow']['bytes']:,}` B): `{summary['outputs']['Shadows.shadow']['sha256']}`",
        f"- Shadow dispatch marker: `{shadow['arms']['triangles']['marker']}`",
        f"- Shadows pass marker: `{summary['ranges']['shadowsPass']['arms']['triangles']['marker']}`",
        "",
        "## Post-Warmup GPU Timestamp Context (Diagnostic Run Only)",
        "",
        "| GPU Scope (ms) | " + " | ".join(arms) + " |",
        "|---|" + "|".join("---:" for _ in arms) + "|",
    ]
    for metric in ("clasMs", "tessellationMs", "shadowsMs", "shadowTraceMs", "shadowCopyMs", "graphMs"):
        vals = [f"{summary['postWarmupTimestampContextMs'][arm][metric]['median']:.6f}" for arm in arms]
        lines.append(f"| `{metric}` | " + " | ".join(vals) + " |")

    # Exported D3DPERF_EVENTS durations for every available range.
    lines += [
        "",
        "## Nsight Range Durations (`D3DPERF_EVENTS.xls`)",
        "",
        "| Range | Marker | " + " | ".join(f"{arm} ms" for arm in arms) + " | " + " | ".join(f"{arm} vs triangles" for arm in compare_arms) + " |",
        "|---|---|" + "|".join("---:" for _ in arms) + "|" + "|".join("---:" for _ in compare_arms) + "|",
    ]
    for range_key in RANGE_CANDIDATES:
        rdata = summary["ranges"].get(range_key)
        if rdata is None:
            continue
        marker = rdata["arms"]["triangles"]["marker"]
        arm_durs = [f"{rdata['arms'][arm]['durationMsColumns'][0]['median']:.6f}" for arm in arms]
        deltas = [_fmt_pct(rdata["comparisons"][arm]["durationDeltaVsTriangles"][0]) for arm in compare_arms]
        lines.append(f"| `{range_key}` | `{marker}` | " + " | ".join(arm_durs) + " | " + " | ".join(deltas) + " |")

    def emit_category_table(title: str, categories: tuple[str, ...], *, keep_all_zero: bool = False) -> None:
        populated = [
            m for m in schema
            if m["category"] in categories
            and any(shadow["arms"][arm]["metrics"][m["key"]]["summary"] is not None for arm in arms)
        ]
        if not populated:
            lines.extend(["", f"## Shadow Dispatch: {title}", "", "_No populated columns in this category were exported by this metric set._"])
            return
        if keep_all_zero:
            selected = populated
            omitted_zero = 0
        else:
            selected = [
                m for m in populated
                if any(
                    shadow["arms"][arm]["metrics"][m["key"]]["summary"] is not None
                    and shadow["arms"][arm]["metrics"][m["key"]]["summary"]["median"] > 0.0
                    for arm in arms
                )
            ]
            omitted_zero = len(populated) - len(selected)
        if not selected:
            lines.extend([
                "",
                f"## Shadow Dispatch: {title}",
                "",
                f"_All {omitted_zero} populated column(s) in this category were identically 0 across all arms (preserved in `ShadowDispatchCounters.json`)._",
            ])
            return
        lines.extend([
            "",
            f"## Shadow Dispatch: {title}",
            "",
            "| Metric | " + " | ".join(arms) + " | " + " | ".join(f"{arm}/tri" for arm in compare_arms) + " |",
            "|---|" + "|".join("---:" for _ in arms) + "|" + "|".join("---:" for _ in compare_arms) + "|",
        ])
        for m in selected:
            mkey = m["key"]
            vals = [
                _fmt_num(
                    shadow["arms"][arm]["metrics"][mkey]["summary"]["median"]
                    if shadow["arms"][arm]["metrics"][mkey]["summary"] is not None
                    else None
                )
                for arm in arms
            ]
            deltas = [_fmt_pct(shadow["comparisons"][arm]["metrics"][mkey]["deltaVsTriangles"]) for arm in compare_arms]
            lines.append(f"| `{mkey}` | " + " | ".join(vals) + " | " + " | ".join(deltas) + " |")
        if omitted_zero:
            lines.extend(["", f"_{omitted_zero} identically-zero column(s) omitted from this table; full data is in `ShadowDispatchCounters.json`._"])

    emit_category_table("RT Core / Ray Tracing & BVH Counters", ("rt_core",), keep_all_zero=True)
    emit_category_table("L1TEX Cache Counters", ("l1tex_cache",))
    emit_category_table("L2 (LTS) & DRAM Memory Counters", ("l2_dram_memory",))
    emit_category_table("SM Throughput, Occupancy & Warp Stalls", ("sm_warps_stalls",))
    emit_category_table("GPU Timing & Clocks", ("gpu_timing",))

    # Top movers ranked by largest absolute delta vs triangles across all populated columns.
    scored: list[tuple[float, dict[str, Any]]] = []
    for m in schema:
        mkey = m["key"]
        deltas = [
            abs(shadow["comparisons"][arm]["metrics"][mkey]["deltaVsTriangles"])
            for arm in compare_arms
            if shadow["comparisons"][arm]["metrics"][mkey]["deltaVsTriangles"] is not None
        ]
        if deltas:
            scored.append((max(deltas), m))
    scored.sort(key=lambda item: item[0], reverse=True)
    if scored:
        lines.extend([
            "",
            "## Shadow Dispatch: Top 30 Movers by Max |Delta vs Triangles|",
            "",
            "| Category | Metric | " + " | ".join(arms) + " | " + " | ".join(f"{arm}/tri" for arm in compare_arms) + " |",
            "|---|---|" + "|".join("---:" for _ in arms) + "|" + "|".join("---:" for _ in compare_arms) + "|",
        ])
        for _, m in scored[:30]:
            mkey = m["key"]
            vals = [
                _fmt_num(
                    shadow["arms"][arm]["metrics"][mkey]["summary"]["median"]
                    if shadow["arms"][arm]["metrics"][mkey]["summary"] is not None
                    else None
                )
                for arm in arms
            ]
            deltas = [_fmt_pct(shadow["comparisons"][arm]["metrics"][mkey]["deltaVsTriangles"]) for arm in compare_arms]
            lines.append(f"| `{m['category']}` | `{mkey}` | " + " | ".join(vals) + " | " + " | ".join(deltas) + " |")

    # Save full machine-readable comparison table + report metadata.
    save(report_dir / "Verification.json", verified)
    save(report_dir / "ShadowDispatchCounters.json", shadow)
    save(report_dir / "Versions.json", {
        "python": sys.version,
        "platform": platform.platform(),
        "evidence": str(source_dir),
        "manifestSha256": digest(source_dir / "Manifest.json"),
        "runnerSha256": digest(Path(__file__)),
    })
    report_path = report_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p_prep = commands.add_parser("prepare", help="Create matched per-arm GPU Trace counter fixtures")
    p_prep.add_argument("--sample", type=Path, default=ROOT / "Pipelines/Samples/gpu_driven_tessellation.metallic_graph.json")
    p_prep.add_argument("--output", type=Path, required=True)
    p_prep.add_argument("--arms", default=",".join(DEFAULT_ARMS),
                        help="Comma-separated arms to prepare (must include 'triangles')")
    p_prep.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p_prep.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p_prep.add_argument("--freeze-frame", type=int, default=DEFAULT_FREEZE_FRAME)
    p_prep.add_argument("--trace-frame", type=int, default=DEFAULT_TRACE_FRAME)
    p_prep.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    p_prep.add_argument("--timing-frames", type=int, default=DEFAULT_TIMING_FRAMES)

    p_run = commands.add_parser("run", help="Stage runtime at Medium integrity and capture Nsight GPU Trace counters")
    p_run.add_argument("--exe", type=Path, required=True, help="Path to MetallicRHITestsMaterial.exe")
    p_run.add_argument("--fixtures", type=Path, required=True)
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--report-output", type=Path, help="Optional fresh directory to write report.md after verification")
    p_run.add_argument("--ngfx", type=Path, help="Optional explicit path to ngfx.exe")
    p_run.add_argument("--nsight-root", type=Path, help="Optional Nsight Graphics installation root")
    p_run.add_argument("--architecture", default=DEFAULT_ARCHITECTURE)
    p_run.add_argument("--metric-set", default=DEFAULT_METRIC_SET)
    p_run.add_argument("--clocks", choices=tuple(CLOCK_POLICY_LABELS), default=DEFAULT_CLOCKS)
    p_run.add_argument("--repeats", type=int, default=1)
    p_run.add_argument("--max-duration-ms", type=int, default=1000)
    p_run.add_argument("--trace-timeout", type=int, default=180)
    p_run.add_argument("--timeout", type=int, default=300)
    p_run.add_argument("--extra-ngfx-arg", action="append", default=[])
    p_run.add_argument("--allow-counter-warnings", action="store_true")
    p_run.add_argument("--keep-staged-runtime", action="store_true")

    p_verify = commands.add_parser("verify", help="Verify sealed counter evidence offline")
    p_verify.add_argument("--input", type=Path, required=True)

    p_report = commands.add_parser("report", help="Generate Markdown and JSON counter comparison report")
    p_report.add_argument("--input", type=Path, required=True)
    p_report.add_argument("--output", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(json.dumps(prepare(args), indent=2))
    elif args.command == "run":
        print(json.dumps(run(args), indent=2))
    elif args.command == "verify":
        print(json.dumps(verify(args.input), indent=2))
    elif args.command == "report":
        print(str(generate_report(args.input, args.output)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
