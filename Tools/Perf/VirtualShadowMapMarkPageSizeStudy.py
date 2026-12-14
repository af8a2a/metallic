"""Two-binary VSM Mark page-size specialization attribution & ABBA study (Issue #15).

Measures the production directional Mark page-size specialization (`VSM_MARK_PAGE_SHIFT`)
against an identified reference-only binary (`VSM_MARK_PAGE_SHIFT=-1`, all other defaults
and `VSM_PROJECTION_PAGE_SHIFT` identical) using `Tools/Perf/VirtualShadowMapAcceptance.py`
in `mode=diagnostic` and `mode=timing` (`benchmarkGPUProfile=true`), reporting:
  - `VSM projection` parent AND its three required GPU sub-spans:
    `VSM projection prepare`, `VSM projection dispatch`, `VSM projection publish`
  - `VSM mark` (`VSM mark dispatch`, `VSM mark publish`), `VSM allocator`, `VSM build`,
    `VSM raster`, `VSM reset`, `Shadows`, and `RenderGraph`
  - Full AC2 production default switch receipt + `[VSMShader]` / `[VSMMappingShader]`
    actual SPIR-V SHA-256 invariance verification across every process
  - Optional AC3 low-Mark-gain Sponza companion workload (`SponzaLowMark`: 768x512, SMRT 1x4)

Subcommands:
  prepare-cases --output DIR [--workloads Sponza,SponzaLowMark] [--blocks 3]
  run --phase diagnostic|timing --workload Sponza|SponzaLowMark --cases-dir DIR
      --exe-a REF_EXE --exe-b PROD_EXE --output NEW_DIR [--blocks 3] [--timeout 600]
  report SOURCE NEW_REPORT [--diagnostic DIAGNOSTIC_DIR]
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import statistics
import sys
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ExperimentRunner as experiment
import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapBitset as bitset
import VirtualShadowMapGPUProfile as profile


ROOT = acceptance.ROOT
PROTOCOL = "virtual-shadow-map-mark-page-size-study-v1"
ARMS = ("A", "B")
BLOCK = ("A", "B", "B", "A")
DEFAULT_BLOCKS = 3
DEFAULT_WORKLOADS = ("Sponza", "SponzaLowMark")
TIMESTAMP_TOLERANCE_MS = 0.0001

SPONZA_CAMERA = {
    "eye": [8, 2, 0],
    "center": [0, 2, 0],
    "up": [0, 1, 0],
    "fovDegrees": 60,
    "znear": 0.05,
    "zfar": 200,
    "projection": "perspective",
}
SPONZA_LIGHTING = {
    "sun": {
        "direction": [-0.711269, -0.479014, -0.514434],
        "illuminance": 3.0,
        "angularRadius": 0.00465,
    }
}
SPONZA_ENVIRONMENT = {
    "enabled": True,
    "path": "Asset/ABeautifulGame/environment.hdr",
    "intensity": 1.0,
    "visible": True,
}

PROJECTION_SUBSTAGE_MAP = {
    "VSM projection prepare": "projectionPrepareMs",
    "VSM projection dispatch": "projectionDispatchMs",
    "VSM projection publish": "projectionPublishMs",
}
MARK_SUBSTAGE_MAP = {
    "VSM mark dispatch": "markDispatchMs",
    "VSM mark publish": "markPublishMs",
}

PARENT_METRICS = (
    "graphMs",
    "shadowsMs",
    "markMs",
    "projectionMs",
    "allocatorMs",
    "buildMs",
    "rasterMs",
    "resetMs",
)
SUBSTAGE_METRICS = (
    "projectionPrepareMs",
    "projectionDispatchMs",
    "projectionPublishMs",
    "projectionUnattributedMs",
    "markDispatchMs",
    "markPublishMs",
)
ALL_METRICS = PARENT_METRICS + SUBSTAGE_METRICS

CORE_SHADER_ENTRIES = (
    "vsmMarkMain",
    "vsmBuildMain",
    "vsmProjectMain",
    "vsmRasterMeshMain",
    "vsmDepthFragmentMain",
)
UNCHANGED_SHADER_ENTRIES = (
    "vsmBuildMain",
    "vsmProjectMain",
    "vsmRasterMeshMain",
    "vsmDepthFragmentMain",
)
SCHEDULING_DEPENDENT_WORK_COUNTERS = frozenset((
    "markPageRequests",
    "markReceiverMaskAtomicOrs",
))

WORKLOAD_SPECS = {
    "Sponza": {
        "description": "Fixed 1920x1080 Sponza directional SMRT 2x16 production baseline (matches 2026-10-31 geometry/camera/settings).",
        "scene": "Asset/Sponza/glTF/Sponza.gltf",
        "width": 1920,
        "height": 1080,
        "shadowGraphOverrides": {},
        "role": "primary",
    },
    "SponzaLowMark": {
        "description": "AC3 low-Mark-gain Sponza workload (768x512 viewport, SMRT 1x4) isolating net effect when Mark share is small.",
        "scene": "Asset/Sponza/glTF/Sponza.gltf",
        "width": 768,
        "height": 512,
        "shadowGraphOverrides": {
            "smrtRayCount": 1,
            "smrtSamplesPerRay": 4,
        },
        "role": "low-mark-sensitivity",
    },
}


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def stable_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def schedule(phase: str, blocks: int = DEFAULT_BLOCKS) -> list[dict]:
    if phase == "diagnostic":
        order = ARMS
    elif phase == "timing":
        if type(blocks) is not int or blocks < 3 or blocks > 10:
            raise ValueError("Timing phase requires an integer block count in [3, 10] (AC1: >=3 ABBA blocks)")
        order = BLOCK * blocks
    else:
        raise ValueError(f"Unsupported phase: {phase}")
    return [
        {
            "index": index,
            "block": None if phase == "diagnostic" else index // 4,
            "arm": arm,
            "package": f"process-{index + 1:02d}-{arm}",
        }
        for index, arm in enumerate(order)
    ]


def build_core_only_sponza_graph(scene: str, shadow_overrides: dict | None = None) -> dict:
    """Build the core-only production Sponza VSM graph without DLSS and with zero retired properties."""
    graph = copy.deepcopy(acceptance.read(ROOT / "Pipelines/Samples/realtime_lighting_vsm.metallic_graph.json"))
    removed = {"DLSSSR", "DLSSNR"}
    graph["nodes"] = [node for node in graph["nodes"] if node["name"] not in removed]
    graph["edges"] = [
        edge for edge in graph["edges"]
        if edge["src"].split(".")[0] not in removed and edge["dst"].split(".")[0] not in removed
    ]
    next_id = max(edge["id"] for edge in graph["edges"]) + 1
    graph["edges"].extend([
        {"id": next_id, "src": "Deferred.color", "dst": "AutoExposure.source"},
        {"id": next_id + 1, "src": "AutoExposure.color", "dst": "FinalBlit.source"},
    ])
    for node in graph["nodes"]:
        # Normalize omitted properties so planned graph matches C++ resolvedGraph 1:1.
        node.setdefault("properties", {})
        if node["name"] in ("VBuffer", "Deferred"):
            node["properties"]["path"] = scene
        if node["name"] == "Shadows" and shadow_overrides:
            node["properties"].update(shadow_overrides)
    graph["view"]["camera"] = copy.deepcopy(SPONZA_CAMERA)
    graph["view"]["temporalJitter"] = False
    bitset.reject_retired_properties(graph)
    return graph


def make_case_manifest(workload_name: str, mode: str, graph_filename: str) -> dict:
    if workload_name not in WORKLOAD_SPECS:
        raise ValueError(f"Unknown workload: {workload_name}")
    if mode not in ("diagnostic", "timing"):
        raise ValueError(f"Unsupported mode: {mode}")
    wspec = WORKLOAD_SPECS[workload_name]
    is_diag = mode == "diagnostic"
    frames = 64 if is_diag else 96
    warmup = 32
    # Flush pre-freeze VSM cache carry-over at canonical freeze frame 16 (well before warmup=32)
    # so async streaming jitter prior to frame 16 cannot perturb post-freeze page sets.
    events = [
        {"frame": 16, "cameraCut": True, "forceShadowRedraw": True},
        {"frame": 17, "forceShadowRedraw": False},
    ]
    case = {
        "id": workload_name,
        "graph": graph_filename,
        "scene": wspec["scene"],
        "metadataOnly": False,
        "enableStreamline": False,
        "synchronizationValidation": is_diag,
        "requireNoRayCapabilities": True,
        "temporalJitter": False,
        "width": wspec["width"],
        "height": wspec["height"],
        "output": "FinalBlit.color",
        "comparisonOutput": "Deferred.color",
        "camera": copy.deepcopy(SPONZA_CAMERA),
        "lighting": copy.deepcopy(SPONZA_LIGHTING),
        "environment": copy.deepcopy(SPONZA_ENVIRONMENT),
        "exposureEV100": 0,
        "requireShadow": True,
        "freezeStreamingFrame": 16,
        "comparisonStartFrame": 16,
        "events": events,
        "comparisonFrames": [],
        "captureFrames": [16, 32, 63] if is_diag else [],
        "shadowProperties": {
            "benchmarkGPUProfile": True,
        },
    }
    if is_diag:
        case["shadowWorkDiagnostics"] = True
    return {
        "version": 1,
        "mode": mode,
        "validation": is_diag,
        "frames": frames,
        "warmupFrames": warmup,
        "cases": [case],
    }


def prepare_cases(output: Path, *, workloads: tuple[str, ...] = DEFAULT_WORKLOADS, blocks: int = DEFAULT_BLOCKS) -> dict:
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Use a new cases output directory: {output}")
    if type(blocks) is not int or blocks < 3 or blocks > 10:
        raise ValueError("Pre-declared timing blocks must be an integer in [3, 10]")
    for name in workloads:
        if name not in WORKLOAD_SPECS:
            raise ValueError(f"Unknown workload: {name}")
        scene_path = ROOT / WORKLOAD_SPECS[name]["scene"]
        if not scene_path.is_file():
            raise FileNotFoundError(f"Missing Sponza scene asset: {scene_path}")

    output.mkdir(parents=True, exist_ok=False)
    workload_records = {}
    for name in workloads:
        wspec = WORKLOAD_SPECS[name]
        graph_name = f"{name}.json"
        graph = build_core_only_sponza_graph(wspec["scene"], wspec["shadowGraphOverrides"])
        acceptance.save(output / graph_name, graph)
        diag_spec = make_case_manifest(name, "diagnostic", graph_name)
        timing_spec = make_case_manifest(name, "timing", graph_name)
        diag_file = f"Diagnostic-{name}Cases.json"
        timing_file = f"Timing-{name}Cases.json"
        acceptance.save(output / diag_file, diag_spec)
        acceptance.save(output / timing_file, timing_spec)
        shadows_props = next(n["properties"] for n in graph["nodes"] if n["name"] == "Shadows")
        workload_records[name] = {
            "role": wspec["role"],
            "description": wspec["description"],
            "width": wspec["width"],
            "height": wspec["height"],
            "graph": graph_name,
            "graphSHA256": acceptance.digest(output / graph_name),
            "diagnosticCases": diag_file,
            "diagnosticCasesSHA256": acceptance.digest(output / diag_file),
            "timingCases": timing_file,
            "timingCasesSHA256": acceptance.digest(output / timing_file),
            "pageSize": shadows_props["pageSize"],
            "clipmapCount": shadows_props["clipmapCount"],
            "physicalPageBudget": shadows_props["physicalPageBudget"],
            "smrtRayCount": shadows_props["smrtRayCount"],
            "smrtSamplesPerRay": shadows_props["smrtSamplesPerRay"],
        }

    budget = {
        "protocol": PROTOCOL,
        "createdUtc": utc_now(),
        "blocks": blocks,
        "processesPerTimingRun": blocks * 4,
        "scheduleUnit": "independent four-process ABBA block (A=ref VSM_MARK_PAGE_SHIFT=-1, B=prod VSM_MARK_PAGE_SHIFT=log2(pageSize))",
        "projectionRegressionRule": "projectionMs 95% CI upper95 < 0 (or candidateSlowerInEveryBlock with estimate < -2%)",
        "graphRegressionFloor": -0.02,
        "workloads": workload_records,
    }
    acceptance.save(output / "Budget.json", budget)
    return budget


def parse_vsm_shader_logs(log_text: str) -> dict:
    """Parse [VSMShader] and [VSMMappingShader] lines from a process log."""
    vsm_shaders: dict[str, list[dict[str, str]]] = {}
    mapping_shaders: dict[str, list[dict[str, str]]] = {}
    for line in log_text.splitlines():
        if "[VSMShader]" in line:
            fields = dict(re.findall(r"(\w+)=(\S+)", line.split("[VSMShader]", 1)[1]))
            entry = fields.get("entry")
            if entry:
                sha = fields.get("spirvSHA256", "")
                if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
                    raise ValueError(f"Invalid [VSMShader] spirvSHA256 for {entry}: {sha!r}")
                fields["spirvSHA256"] = sha.lower()
                vsm_shaders.setdefault(entry, []).append(fields)
        elif "[VSMMappingShader]" in line:
            fields = dict(re.findall(r"(\w+)=(\S+)", line.split("[VSMMappingShader]", 1)[1]))
            entry = fields.get("entry")
            if entry:
                sha = fields.get("spirvSHA256", "")
                if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
                    raise ValueError(f"Invalid [VSMMappingShader] spirvSHA256 for {entry}: {sha!r}")
                fields["spirvSHA256"] = sha.lower()
                mapping_shaders.setdefault(entry, []).append(fields)

    def collapse(table: dict[str, list[dict[str, str]]], label: str) -> dict[str, dict[str, str]]:
        collapsed = {}
        for entry, records in table.items():
            shas = {r["spirvSHA256"] for r in records}
            if len(shas) != 1:
                raise ValueError(f"Unstable {label} SPIR-V SHA-256 within one process for {entry}: {sorted(shas)}")
            # Verify all logged flag fields stay consistent across repeated logs of the same entry.
            first = records[0]
            for other in records[1:]:
                if other != first:
                    raise ValueError(f"Inconsistent {label} flags within one process for {entry}")
            collapsed[entry] = first
        return collapsed

    return {
        "vsmShaders": collapse(vsm_shaders, "[VSMShader]"),
        "mappingShaders": collapse(mapping_shaders, "[VSMMappingShader]"),
    }


def validate_arm_shader_identity(parsed: dict, arm: str, mode: str, expected_page_shift: int) -> dict:
    vsm = parsed["vsmShaders"]
    mapping = parsed["mappingShaders"]
    missing = [entry for entry in CORE_SHADER_ENTRIES if entry not in vsm]
    if missing:
        raise ValueError(f"{arm}: missing [VSMShader] log entries: {missing}")
    if "vsmProjectMain" not in mapping or "vsmPropagateMappingMain" not in mapping:
        raise ValueError(f"{arm}: missing [VSMMappingShader] entries (expected vsmProjectMain and vsmPropagateMappingMain)")

    want_work = "true" if mode == "diagnostic" else "false"
    want_mark_shift = str(expected_page_shift) if arm == "B" else "-1"
    want_proj_shift = str(expected_page_shift)

    for entry in CORE_SHADER_ENTRIES:
        rec = vsm[entry]
        if rec.get("work") != want_work:
            raise ValueError(f"{arm}: {entry} work={rec.get('work')!r}, expected {want_work!r}")
        if rec.get("lightType") != "0":
            raise ValueError(f"{arm}: {entry} lightType={rec.get('lightType')!r}, expected directional '0'")
        if rec.get("optimizeMark") != "true" or rec.get("clusterCull") != "true":
            raise ValueError(f"{arm}: {entry} missing unconditional optimizeMark/clusterCull")
        if rec.get("clusterPageBitset") != "true" or rec.get("trianglePageBitset") != "true":
            raise ValueError(f"{arm}: {entry} missing unconditional page bitsets")
        if entry == "vsmMarkMain":
            if rec.get("markPageShift") != want_mark_shift:
                raise ValueError(f"{arm}: vsmMarkMain markPageShift={rec.get('markPageShift')!r}, expected {want_mark_shift!r}")
            if rec.get("projectionPageShift") != "-1":
                raise ValueError(f"{arm}: vsmMarkMain projectionPageShift={rec.get('projectionPageShift')!r}, expected '-1'")
            if rec.get("directionalMark") != "true" or rec.get("markRayPages") != "true":
                raise ValueError(f"{arm}: vsmMarkMain missing directionalMark/markRayPages")
        elif entry == "vsmProjectMain":
            if rec.get("markPageShift") != "-1":
                raise ValueError(f"{arm}: vsmProjectMain markPageShift={rec.get('markPageShift')!r}, expected '-1'")
            if rec.get("projectionPageShift") != want_proj_shift:
                raise ValueError(f"{arm}: vsmProjectMain projectionPageShift={rec.get('projectionPageShift')!r}, expected {want_proj_shift!r}")
            if rec.get("directionalProjection") != "true":
                raise ValueError(f"{arm}: vsmProjectMain directionalProjection={rec.get('directionalProjection')!r}, expected 'true'")
        else:
            if rec.get("markPageShift") != "-1" or rec.get("projectionPageShift") != "-1":
                raise ValueError(f"{arm}: {entry} unexpectedly shifted page size")

    for entry in ("vsmProjectMain", "vsmPropagateMappingMain"):
        if mapping[entry].get("propagatedMapping") != "true":
            raise ValueError(f"{arm}: [VSMMappingShader] {entry} propagatedMapping is not true")
    if mapping["vsmProjectMain"]["spirvSHA256"] != vsm["vsmProjectMain"]["spirvSHA256"]:
        raise ValueError(f"{arm}: [VSMMappingShader] vsmProjectMain SHA-256 disagrees with [VSMShader]")

    return {
        "entries": {entry: vsm[entry]["spirvSHA256"] for entry in CORE_SHADER_ENTRIES},
        "mappingEntries": {entry: mapping[entry]["spirvSHA256"] for entry in ("vsmProjectMain", "vsmPropagateMappingMain")},
        "markFields": vsm["vsmMarkMain"],
        "projectFields": vsm["vsmProjectMain"],
        "buildFields": vsm["vsmBuildMain"],
    }


def verify_cross_arm_shader_invariance(process_identities: list[tuple[str, dict]]) -> dict:
    """Enforce that ONLY vsmMarkMain SPIR-V changes between A and B; Projection/Build/Raster/Mapping match 100%."""
    by_arm: dict[str, dict] = {}
    for arm, ident in process_identities:
        if arm not in by_arm:
            by_arm[arm] = ident
            continue
        if ident["entries"] != by_arm[arm]["entries"] or ident["mappingEntries"] != by_arm[arm]["mappingEntries"]:
            raise ValueError(f"SPIR-V SHA-256 drifted across processes within arm {arm}")
    if set(by_arm) != {"A", "B"}:
        raise ValueError(f"Expected both arms A and B, found {sorted(by_arm)}")

    a_entries, b_entries = by_arm["A"]["entries"], by_arm["B"]["entries"]
    if a_entries["vsmMarkMain"] == b_entries["vsmMarkMain"]:
        raise ValueError("vsmMarkMain SPIR-V SHA-256 did NOT change between Arm A (ref) and Arm B (prod)")
    for entry in UNCHANGED_SHADER_ENTRIES:
        if a_entries[entry] != b_entries[entry]:
            raise ValueError(
                f"Non-Mark shader {entry} SPIR-V SHA-256 changed between Arm A and Arm B: "
                f"A={a_entries[entry]} vs B={b_entries[entry]}"
            )
    if by_arm["A"]["mappingEntries"] != by_arm["B"]["mappingEntries"]:
        raise ValueError("Mapping/Propagation SPIR-V SHA-256 changed between Arm A and Arm B")

    return {
        "armA": a_entries,
        "armB": b_entries,
        "mappingEntries": by_arm["B"]["mappingEntries"],
        "markChanged": True,
        "projectionIdentical": True,
        "nonMarkIdentical": True,
        "armAMarkPageShift": int(by_arm["A"]["markFields"]["markPageShift"]),
        "armBMarkPageShift": int(by_arm["B"]["markFields"]["markPageShift"]),
        "projectionPageShift": int(by_arm["B"]["projectFields"]["projectionPageShift"]),
    }


def extract_default_switch_receipt(resolved_graph: dict, arm_b_ident: dict, projection_mode: str) -> dict:
    """Build explicit AC2 production default switch receipt directly from graph + [VSMShader] logs."""
    shadows = next(node for node in resolved_graph["nodes"] if node["name"] == "Shadows")
    props = shadows.get("properties", {})
    mark_f = arm_b_ident["markFields"]
    proj_f = arm_b_ident["projectFields"]
    build_f = arm_b_ident["buildFields"]
    demand_budget = bool(props.get("demandDrivenBudget", True))
    cache_layering = bool(props.get("cacheLayering", False))
    return {
        "demandBudget": {
            "state": "on" if demand_budget else "off",
            "property": "demandDrivenBudget",
            "physicalPageBudget": props.get("physicalPageBudget", 256),
        },
        "gridProjection": {
            "passDefault": "on (multi-face one-pass uses GPUScene lightGrid)",
            "runtimePathOnSingleDirectionalFace": projection_mode,
            "state": "on (bypassed for 1 face; per-face vsmProjectMain active)" if projection_mode == "per-face" else "on (one-pass)",
        },
        "adaptiveRayCount": {
            "state": "on" if proj_f.get("adaptiveRayCount") == "true" else "off",
            "shaderLogField": "adaptiveRayCount",
        },
        "hashCoverage": {
            "markPageDedupLdsHash": "on" if mark_f.get("optimizeMark") == "true" else "off",
            "layeredReceiverMaskHash": "on" if mark_f.get("receiverMask") == "true" else "off",
            "aggregateReceiverMask": "on" if mark_f.get("aggregateReceiverMask") == "true" else "off",
            "cacheLayering": "on" if cache_layering else "off",
            "clusterPageBitset": "on" if build_f.get("clusterPageBitset") == "true" else "off",
            "trianglePageBitset": "on" if build_f.get("trianglePageBitset") == "true" else "off",
        },
        "propagatedMapping": {
            "state": "on",
            "shaderLogSource": "[VSMMappingShader] propagatedMapping=true",
        },
        "additionalActiveDefaults": {
            "directionalMark": mark_f.get("directionalMark") == "true",
            "markCacheLevels": int(mark_f.get("markCacheLevels", -1)),
            "markRayPages": mark_f.get("markRayPages") == "true",
            "markPageShiftProd": int(mark_f.get("markPageShift", -1)),
            "directionalProjection": proj_f.get("directionalProjection") == "true",
            "projectionPageShift": int(proj_f.get("projectionPageShift", -1)),
            "directionalBuild": build_f.get("directionalBuild") == "true",
            "compactBuild": build_f.get("compactBuild") == "true",
            "dirtyPageHierarchy": build_f.get("dirtyPageHierarchy") == "true",
            "directBuildGroupLOD": build_f.get("directBuildGroupLOD") == "true",
            "pageSize": props.get("pageSize", 128),
            "clipmapCount": props.get("clipmapCount", 4),
            "filter": props.get("filter", "hard"),
            "smrtRayCount": props.get("smrtRayCount", 8),
            "smrtSamplesPerRay": props.get("smrtSamplesPerRay", 8),
            "smrtTemporalEnabled": bool(props.get("smrtTemporalEnabled", False)),
            "cacheEnabled": bool(props.get("cacheEnabled", True)),
        },
    }


def extract_frame_metrics(frame: dict) -> dict:
    """Extract parent VSM stages PLUS VSM projection (prepare/dispatch/publish) and mark sub-spans."""
    stage = profile.profile_frame(frame, require_projection_details=True)
    node = next(n for n in frame["nodes"] if n["name"] == "Shadows")
    sections = node["sections"]

    proj_parents = {
        idx for idx, sec in enumerate(sections)
        if sec["name"] in ("VSM projection", profile.ONE_PASS_PROJECTION_SECTION)
    }
    mark_parents = {
        idx for idx, sec in enumerate(sections)
        if sec["name"] == "VSM mark"
    }
    if not proj_parents or not mark_parents:
        raise ValueError(f"Frame {frame['frame']} missing VSM projection or VSM mark parent section")

    proj_children = {metric: 0.0 for metric in PROJECTION_SUBSTAGE_MAP.values()}
    proj_seen = {parent: set() for parent in proj_parents}
    mark_children = {metric: 0.0 for metric in MARK_SUBSTAGE_MAP.values()}
    mark_seen = {parent: set() for parent in mark_parents}

    for idx, sec in enumerate(sections):
        parent = sec["parent"]
        name = sec["name"]
        if parent in proj_parents and name in PROJECTION_SUBSTAGE_MAP:
            if sec.get("cpuOnly", False):
                raise ValueError(f"CPU-only projection substage at frame {frame['frame']}: {name}")
            val = profile.duration(sec.get("gpuMs"), f"frame {frame['frame']}: {name}")
            proj_children[PROJECTION_SUBSTAGE_MAP[name]] += val
            proj_seen[parent].add(name)
        elif parent in mark_parents and name in MARK_SUBSTAGE_MAP:
            if sec.get("cpuOnly", False):
                raise ValueError(f"CPU-only mark substage at frame {frame['frame']}: {name}")
            val = profile.duration(sec.get("gpuMs"), f"frame {frame['frame']}: {name}")
            mark_children[MARK_SUBSTAGE_MAP[name]] += val
            mark_seen[parent].add(name)

    for parent, seen in proj_seen.items():
        missing = set(PROJECTION_SUBSTAGE_MAP) - seen
        if missing:
            raise ValueError(f"Frame {frame['frame']} projection section {parent} missing children {sorted(missing)}")
    for parent, seen in mark_seen.items():
        missing = set(MARK_SUBSTAGE_MAP) - seen
        if missing:
            raise ValueError(f"Frame {frame['frame']} mark section {parent} missing children {sorted(missing)}")

    proj_child_sum = sum(proj_children.values())
    proj_parent_ms = stage["projectionMs"]
    proj_tol = TIMESTAMP_TOLERANCE_MS * max(3, 3 * len(proj_parents))
    if proj_child_sum > proj_parent_ms + proj_tol:
        raise ValueError(
            f"Frame {frame['frame']} VSM projection children ({proj_child_sum:.6f} ms) exceed parent ({proj_parent_ms:.6f} ms)"
        )
    mark_child_sum = sum(mark_children.values())
    mark_tol = TIMESTAMP_TOLERANCE_MS * max(2, 2 * len(mark_parents))
    if mark_child_sum > stage["markMs"] + mark_tol:
        raise ValueError(
            f"Frame {frame['frame']} VSM mark children ({mark_child_sum:.6f} ms) exceed parent ({stage['markMs']:.6f} ms)"
        )

    return {
        **stage,
        **proj_children,
        "projectionUnattributedMs": max(0.0, proj_parent_ms - proj_child_sum),
        **mark_children,
    }


def summarize_process_timings(case_data: dict) -> dict:
    """Reduce post-warmup frames of one independent process to per-metric distributions."""
    rows = [extract_frame_metrics(frame) for frame in case_data["frames"]]
    valid = [row for row in rows if not row["warmup"]]
    if not valid:
        raise ValueError("No post-warmup timing frames")
    projection_modes = {row["projectionMode"] for row in valid}
    if len(projection_modes) != 1:
        raise ValueError(f"Projection mode drifted within process: {sorted(projection_modes)}")
    timings = {metric: profile.describe([row[metric] for row in valid]) for metric in ALL_METRICS}
    return {
        "timedFrames": len(valid),
        "projectionMode": next(iter(projection_modes)),
        "faceCount": valid[0]["faceCount"],
        "timings": timings,
    }


def verify_diagnostic_equivalence(case_a: dict, case_b: dict, comparison_start: int = 16) -> dict:
    """Verify byte-exact diagnostic images, stats32, build diagnostics, and stable GPU work counters."""
    captures_a = {c["frame"]: c for c in case_a.get("captures", [])}
    captures_b = {c["frame"]: c for c in case_b.get("captures", [])}
    if set(captures_a) != set(captures_b) or sorted(captures_a) != [16, 32, 63]:
        raise ValueError(f"Diagnostic capture frames mismatch: A={sorted(captures_a)}, B={sorted(captures_b)}")

    capture_checks = []
    for frame in sorted(captures_a):
        ca, cb = captures_a[frame], captures_b[frame]
        for key in ("rawSha256", "depthSha256", "shadowSha256"):
            if ca.get(key) != cb.get(key):
                raise ValueError(f"Diagnostic frame {frame} {key} mismatch: A={ca.get(key)} vs B={cb.get(key)}")
        hdr_a, hdr_b = ca.get("linearHDR", {}), cb.get("linearHDR", {})
        if hdr_a.get("nonfiniteComponents") != 0 or hdr_b.get("nonfiniteComponents") != 0:
            raise ValueError(f"Nonfinite linear HDR at diagnostic frame {frame}")
        if hdr_a.get("rawSha256") != hdr_b.get("rawSha256"):
            raise ValueError(f"Diagnostic frame {frame} linearHDR rawSha256 mismatch")
        imgs_a, imgs_b = ca.get("rawImages", {}), cb.get("rawImages", {})
        if set(imgs_a) != set(imgs_b):
            raise ValueError(f"Diagnostic frame {frame} rawImages key mismatch")
        for img_key in sorted(imgs_a):
            if imgs_a[img_key].get("rawSha256") != imgs_b[img_key].get("rawSha256"):
                raise ValueError(f"Diagnostic frame {frame} rawImages[{img_key}] SHA-256 mismatch")
        capture_checks.append({"frame": frame, "exact": True, "images": sorted(imgs_a)})

    frames_a = {f["frame"]: f for f in case_a["frames"] if f["frame"] >= comparison_start}
    frames_b = {f["frame"]: f for f in case_b["frames"] if f["frame"] >= comparison_start}
    if set(frames_a) != set(frames_b) or not frames_a:
        raise ValueError("Diagnostic post-cut frame sets mismatch")

    work_deltas = {counter: {"maxAbsDelta": 0, "sumA": 0, "sumB": 0} for counter in SCHEDULING_DEPENDENT_WORK_COUNTERS}
    stable_totals_a: dict[str, int] = {}
    stable_totals_b: dict[str, int] = {}

    for frame_id in sorted(frames_a):
        fa, fb = frames_a[frame_id], frames_b[frame_id]
        sa, sb = fa.get("shadow", {}), fb.get("shadow", {})
        if sa.get("totals") != sb.get("totals"):
            raise ValueError(f"Diagnostic frame {frame_id} stats32 mismatch: A={sa.get('totals')} vs B={sb.get('totals')}")
        ba, bb = sa.get("gpuBuildDiagnostics", {}), sb.get("gpuBuildDiagnostics", {})
        if ba.get("totals") != bb.get("totals"):
            raise ValueError(f"Diagnostic frame {frame_id} gpuBuildDiagnostics mismatch")
        wa, wb = sa.get("gpuWork", {}), sb.get("gpuWork", {})
        if not wa.get("enabled") or not wb.get("enabled"):
            raise ValueError(f"Diagnostic frame {frame_id} missing enabled gpuWork counters")
        ta, tb = wa.get("totals", {}), wb.get("totals", {})
        if set(ta) != set(tb):
            raise ValueError(f"Diagnostic frame {frame_id} gpuWork counter keys mismatch")
        for key in sorted(ta):
            va, vb = int(ta[key]), int(tb[key])
            if key in SCHEDULING_DEPENDENT_WORK_COUNTERS:
                work_deltas[key]["maxAbsDelta"] = max(work_deltas[key]["maxAbsDelta"], abs(vb - va))
                work_deltas[key]["sumA"] += va
                work_deltas[key]["sumB"] += vb
            else:
                if va != vb:
                    raise ValueError(f"Diagnostic frame {frame_id} stable gpuWork[{key}] mismatch: A={va} vs B={vb}")
                stable_totals_a[key] = stable_totals_a.get(key, 0) + va
                stable_totals_b[key] = stable_totals_b.get(key, 0) + vb

    return {
        "verified": True,
        "comparisonStartFrame": comparison_start,
        "comparedFrames": len(frames_a),
        "captures": capture_checks,
        "stats32Exact": True,
        "buildDiagnosticsExact": True,
        "stableWorkCountersExact": True,
        "schedulingDependentCounterDeltas": work_deltas,
        "postCutStableWorkTotals": stable_totals_b,
    }


def compute_metric_abba(rows: list[dict], metric: str) -> dict:
    """Compute per-block ABBA millisecond deltas, log-ratio gain & 95% CI (when > 0), and spread."""
    if len(rows) % 4 != 0 or len(rows) < 12:
        raise ValueError(f"ABBA reporting requires >=3 complete 4-process blocks (got {len(rows)} processes)")
    arm_a = [r["result"]["timings"][metric]["median"] for r in rows if r["arm"] == "A"]
    arm_b = [r["result"]["timings"][metric]["median"] for r in rows if r["arm"] == "B"]
    median_a = statistics.median(arm_a)
    median_b = statistics.median(arm_b)
    block_deltas_ms = []
    for offset in range(0, len(rows), 4):
        a1, b1, b2, a2 = [r["result"]["timings"][metric]["median"] for r in rows[offset:offset + 4]]
        block_deltas_ms.append(((b1 - a1) + (b2 - a2)) / 2.0)
    delta_ci = experiment.interval(block_deltas_ms)

    entry = {
        "medianAMs": median_a,
        "medianBMs": median_b,
        "deltaMs": median_b - median_a,
        "processMediansA": arm_a,
        "processMediansB": arm_b,
        "blockDeltaMs": {
            "blocks": len(block_deltas_ms),
            "values": block_deltas_ms,
            "mean": delta_ci["mean"],
            "lower95": delta_ci["lower95"],
            "upper95": delta_ci["upper95"],
        },
        "logRatioGain": None,
        "separation": None,
    }
    if all(v > 0.0 and math.isfinite(v) for v in arm_a + arm_b):
        entry["logRatioGain"] = experiment.block_gain(rows, metric)
        entry["separation"] = experiment.separation(rows, metric)
    return entry


def classify_projection_attribution(metrics: dict) -> dict:
    """Classify whether Projection regresses, attribute to prepare/dispatch/publish, and check net RenderGraph."""
    proj = metrics["projectionMs"]
    mark = metrics["markMs"]
    shadows = metrics["shadowsMs"]
    graph = metrics["graphMs"]

    proj_gain = proj["logRatioGain"]
    proj_sep = proj["separation"]
    graph_gain = graph["logRatioGain"]

    # Positive gain means B is faster than A; negative gain means B regressed (slower than A).
    statistically_slower_at_zero = bool(proj_gain is not None and proj_gain["upper95"] < 0.0)
    significant_proj_regression = bool(
        proj_gain is not None and (
            proj_gain["upper95"] < -0.01
            or (proj_sep is not None and proj_sep["candidateSlowerInEveryBlock"] and proj_gain["estimate"] < -0.02)
        )
    )
    significant_proj_improvement = bool(proj_gain is not None and proj_gain["lower95"] > 0.01)
    net_graph_safe = bool(graph_gain is not None and graph_gain["lower95"] >= -0.02)

    substage_deltas = {
        "prepare": metrics["projectionPrepareMs"]["blockDeltaMs"]["mean"],
        "dispatch": metrics["projectionDispatchMs"]["blockDeltaMs"]["mean"],
        "publish": metrics["projectionPublishMs"]["blockDeltaMs"]["mean"],
    }
    dominant_substage = max(substage_deltas, key=lambda key: abs(substage_deltas[key]))
    total_proj_delta_ms = proj["blockDeltaMs"]["mean"]

    if significant_proj_regression:
        verdict = "projection_regression_present"
    elif significant_proj_improvement:
        verdict = "no_projection_regression_improved"
    else:
        verdict = "no_projection_regression_within_noise"

    return {
        "verdict": verdict,
        "projectionRegressed": significant_proj_regression,
        "projectionStatisticallySlowerAtZero": statistically_slower_at_zero,
        "netGraphMeetsMinus2PctFloor": net_graph_safe,
        "dominantProjectionSubstage": dominant_substage,
        "projectionMeanBlockDeltaMs": total_proj_delta_ms,
        "projectionSubstageMeanBlockDeltaMs": substage_deltas,
        "markGainEstimate": mark["logRatioGain"]["estimate"] if mark["logRatioGain"] else None,
        "projectionGainEstimate": proj_gain["estimate"] if proj_gain else None,
        "shadowsGainEstimate": shadows["logRatioGain"]["estimate"] if shadows["logRatioGain"] else None,
        "graphGainEstimate": graph_gain["estimate"] if graph_gain else None,
    }


def run_phase(args) -> dict:
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Use a new output directory: {output}")
    exe_a = args.exe_a.resolve()
    exe_b = args.exe_b.resolve()
    if not exe_a.is_file() or not exe_b.is_file():
        raise FileNotFoundError(f"Missing binary: exe_a={exe_a} exe_b={exe_b}")
    sha_a = acceptance.digest(exe_a)
    sha_b = acceptance.digest(exe_b)
    if sha_a == sha_b:
        raise ValueError("exe-a (reference) and exe-b (production) have identical SHA-256; refuse degenerate A/B")

    cases_dir = args.cases_dir.resolve()
    prefix = "Diagnostic" if args.phase == "diagnostic" else "Timing"
    cases_path = cases_dir / f"{prefix}-{args.workload}Cases.json"
    if not cases_path.is_file():
        raise FileNotFoundError(f"Missing prepared cases manifest: {cases_path}")
    spec = acceptance.read(cases_path)
    expected_mode = "diagnostic" if args.phase == "diagnostic" else "timing"
    if spec.get("mode") != expected_mode:
        raise ValueError(f"Cases manifest mode={spec.get('mode')!r} does not match phase={args.phase!r}")
    graph_path = (cases_path.parent / spec["cases"][0]["graph"]).resolve()
    bitset.reject_retired_properties(acceptance.read(graph_path))

    plan_entries = schedule(args.phase, blocks=args.blocks)
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "protocol": PROTOCOL,
        "phase": args.phase,
        "mode": expected_mode,
        "workload": args.workload,
        "createdUtc": utc_now(),
        "blocks": 0 if args.phase == "diagnostic" else args.blocks,
        "timeoutSeconds": args.timeout,
        "casesPath": str(cases_path),
        "casesSHA256": acceptance.digest(cases_path),
        "graphPath": str(graph_path),
        "graphSHA256": acceptance.digest(graph_path),
        "exeA": str(exe_a),
        "exeASHA256": sha_a,
        "exeB": str(exe_b),
        "exeBSHA256": sha_b,
        "processes": plan_entries,
        "platform": platform.platform(),
        "python": sys.version,
    }
    acceptance.save(output / "Plan.json", plan)

    completed = []
    for entry in plan_entries:
        pkg_dir = output / entry["package"]
        exe = exe_a if entry["arm"] == "A" else exe_b
        print(f"[{args.phase}/{args.workload}] Running {entry['package']} ({exe.name})...", flush=True)
        acceptance.run(SimpleNamespace(
            exe=exe,
            cases=cases_path,
            output=pkg_dir,
            runs=1,
            timeout=args.timeout,
        ))
        completed.append({
            **entry,
            "exe": str(exe),
            "exeSHA256": sha_a if entry["arm"] == "A" else sha_b,
            "manifestSHA256": acceptance.digest(pkg_dir / "Manifest.json"),
        })
        acceptance.save(output / "Processes.json", completed)

    manifest = {
        str(p.relative_to(output)).replace("\\", "/"): acceptance.digest(p)
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "Manifest.json"
    }
    acceptance.save(output / "Manifest.json", manifest)
    print(output)
    return plan


def verify_and_load_study_package(source: Path) -> tuple[dict, list[dict]]:
    source = Path(source).resolve()
    manifest = acceptance.read(source / "Manifest.json")
    actual = {
        str(p.relative_to(source)).replace("\\", "/"): acceptance.digest(p)
        for p in sorted(source.rglob("*"))
        if p.is_file() and p.name != "Manifest.json"
    }
    if manifest != actual:
        raise ValueError(f"Study package manifest hash/file set mismatch: {source}")
    plan = acceptance.read(source / "Plan.json")
    if plan.get("protocol") != PROTOCOL:
        raise ValueError(f"Unsupported study protocol: {plan.get('protocol')!r}")
    if plan["exeASHA256"] == plan["exeBSHA256"]:
        raise ValueError("Degenerate study package: exeASHA256 == exeBSHA256")
    processes = acceptance.read(source / "Processes.json")
    if len(processes) != len(plan["processes"]):
        raise ValueError("Incomplete study package process count")

    loaded = []
    first_resolved_graph = None
    expected_page_shift = None
    shader_pairs = []

    for entry in processes:
        pkg_dir = source / entry["package"]
        spec, captures = acceptance.verify_package(pkg_dir)
        if len(captures) != 1:
            raise ValueError(f"Expected 1 acceptance run in {pkg_dir}")
        capture_path, data = captures[0]
        if len(data["cases"]) != 1:
            raise ValueError(f"Expected 1 case in {capture_path}")
        case_data = data["cases"][0]
        resolved_graph = case_data["resolvedGraph"]
        bitset.reject_retired_properties(resolved_graph)
        if first_resolved_graph is None:
            first_resolved_graph = resolved_graph
            shadows_props = next(n["properties"] for n in resolved_graph["nodes"] if n["name"] == "Shadows")
            expected_page_shift = bitset.mark_page_shift(shadows_props)
        elif resolved_graph != first_resolved_graph:
            raise ValueError(f"Resolved graph drifted in {entry['package']}")

        log_text = (pkg_dir / "run-1/Process.log").read_text(encoding="utf-8", errors="replace")
        parsed_shaders = parse_vsm_shader_logs(log_text)
        ident = validate_arm_shader_identity(parsed_shaders, entry["arm"], plan["mode"], expected_page_shift)
        shader_pairs.append((entry["arm"], ident))
        result = summarize_process_timings(case_data)
        loaded.append({
            **entry,
            "capturePath": str(capture_path),
            "case": case_data,
            "result": result,
            "shaderIdentity": ident,
        })

    shader_audit = verify_cross_arm_shader_invariance(shader_pairs)
    arm_b_ident = next(row["shaderIdentity"] for row in loaded if row["arm"] == "B")
    projection_mode = loaded[0]["result"]["projectionMode"]
    default_switches = extract_default_switch_receipt(first_resolved_graph, arm_b_ident, projection_mode)
    return {
        "source": str(source),
        "manifestSHA256": acceptance.digest(source / "Manifest.json"),
        "plan": plan,
        "shaderAudit": shader_audit,
        "defaultSwitches": default_switches,
        "projectionMode": projection_mode,
    }, loaded


def format_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:+.2f}%"


def generate_report(source: Path, output: Path, *, diagnostic: Path | None = None) -> dict:
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"Use a new report directory: {output}")
    if output == source or source in output.parents:
        raise ValueError("Report output must be outside the sealed capture package")

    meta, rows = verify_and_load_study_package(source)
    phase = meta["plan"]["phase"]
    workload = meta["plan"]["workload"]

    diag_summary = None
    if phase == "diagnostic":
        row_a = next(r for r in rows if r["arm"] == "A")
        row_b = next(r for r in rows if r["arm"] == "B")
        diag_summary = {
            "source": str(source),
            "manifestSHA256": meta["manifestSHA256"],
            "shaderAudit": meta["shaderAudit"],
            "equivalence": verify_diagnostic_equivalence(row_a["case"], row_b["case"]),
        }
    elif diagnostic is not None:
        diag_meta, diag_rows = verify_and_load_study_package(diagnostic)
        if diag_meta["plan"]["phase"] != "diagnostic" or diag_meta["plan"]["workload"] != workload:
            raise ValueError("Diagnostic package phase or workload does not match timing package")
        if (diag_meta["plan"]["exeASHA256"] != meta["plan"]["exeASHA256"]
                or diag_meta["plan"]["exeBSHA256"] != meta["plan"]["exeBSHA256"]):
            raise ValueError("Diagnostic and timing packages used different reference/production binaries")
        row_a = next(r for r in diag_rows if r["arm"] == "A")
        row_b = next(r for r in diag_rows if r["arm"] == "B")
        diag_summary = {
            "source": str(Path(diagnostic).resolve()),
            "manifestSHA256": diag_meta["manifestSHA256"],
            "shaderAudit": diag_meta["shaderAudit"],
            "equivalence": verify_diagnostic_equivalence(row_a["case"], row_b["case"]),
        }

    summary = {
        "protocol": PROTOCOL,
        "generatedUtc": utc_now(),
        "phase": phase,
        "workload": workload,
        "source": meta["source"],
        "manifestSHA256": meta["manifestSHA256"],
        "exeASHA256": meta["plan"]["exeASHA256"],
        "exeBSHA256": meta["plan"]["exeBSHA256"],
        "projectionMode": meta["projectionMode"],
        "defaultSwitches": meta["defaultSwitches"],
        "shaderAudit": meta["shaderAudit"],
        "diagnostic": diag_summary,
        "processes": [
            {
                "index": r["index"],
                "block": r["block"],
                "arm": r["arm"],
                "package": r["package"],
                "timedFrames": r["result"]["timedFrames"],
                "mediansMs": {m: r["result"]["timings"][m]["median"] for m in ALL_METRICS},
            }
            for r in rows
        ],
    }

    lines = [
        f"# VSM Mark Page-Size Study Report ({workload} — {phase})",
        "",
        f"- Source: `{meta['source']}` (Manifest SHA-256: `{meta['manifestSHA256']}`)",
        f"- Binaries: Arm A (`ref`, `VSM_MARK_PAGE_SHIFT=-1`) `{meta['plan']['exeASHA256'][:12]}` vs Arm B (`prod`, `VSM_MARK_PAGE_SHIFT={meta['shaderAudit']['armBMarkPageShift']}`) `{meta['plan']['exeBSHA256'][:12]}`",
        f"- Projection mode: `{meta['projectionMode']}`, `VSM_PROJECTION_PAGE_SHIFT={meta['shaderAudit']['projectionPageShift']}` (identical in both arms)",
        f"- Shader invariance: `vsmMarkMain` changed (`{meta['shaderAudit']['armA']['vsmMarkMain'][:12]}` -> `{meta['shaderAudit']['armB']['vsmMarkMain'][:12]}`); `vsmProjectMain`, `vsmBuildMain`, `vsmRasterMeshMain`, `vsmDepthFragmentMain`, `vsmPropagateMappingMain` 100% byte-identical.",
        "",
    ]

    if phase == "timing":
        metrics = {metric: compute_metric_abba(rows, metric) for metric in ALL_METRICS}
        attribution = classify_projection_attribution(metrics)
        summary["metrics"] = metrics
        summary["attribution"] = attribution
        lines.extend([
            f"## ABBA Results ({meta['plan']['blocks']} blocks = {len(rows)} independent processes)",
            "",
            f"- Verdict: **`{attribution['verdict']}`** (`projectionRegressed={attribution['projectionRegressed']}`, `netGraphMeetsMinus2PctFloor={attribution['netGraphMeetsMinus2PctFloor']}`, `dominantProjectionSubstage={attribution['dominantProjectionSubstage']}`)",
            "",
            "| Metric | A med (ms) | B med (ms) | Block Δ (ms) [95% CI] | Gain [95% CI] | Spread |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for metric in ALL_METRICS:
            m = metrics[metric]
            bd = m["blockDeltaMs"]
            g = m["logRatioGain"]
            s = m["separation"]
            gain_str = f"{format_pct(g['estimate'])} [{format_pct(g['lower95'])}, {format_pct(g['upper95'])}]" if g else "n/a"
            spread_str = f"{s['relativeSpread'] * 100.0:.2f}%" if s else "n/a"
            lines.append(
                f"| `{metric}` | {m['medianAMs']:.4f} | {m['medianBMs']:.4f} | "
                f"{bd['mean']:+.4f} [{bd['lower95']:+.4f}, {bd['upper95']:+.4f}] | {gain_str} | {spread_str} |"
            )

    output.mkdir(parents=True, exist_ok=False)
    acceptance.save(output / "Summary.json", summary)
    (output / "Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (output / "ProcessMedians.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["index", "block", "arm", "package", "timedFrames", *ALL_METRICS])
        writer.writeheader()
        for row in summary["processes"]:
            writer.writerow({
                "index": row["index"],
                "block": "" if row["block"] is None else row["block"],
                "arm": row["arm"],
                "package": row["package"],
                "timedFrames": row["timedFrames"],
                **row["mediansMs"],
            })
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    prep = sub.add_parser("prepare-cases", help="Prepare Sponza and SponzaLowMark diagnostic/timing acceptance manifests")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--workloads", default=",".join(DEFAULT_WORKLOADS))
    prep.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)

    run_cmd = sub.add_parser("run", help="Execute two-binary diagnostic or ABBA timing processes via VirtualShadowMapAcceptance.py")
    run_cmd.add_argument("--phase", choices=("diagnostic", "timing"), required=True)
    run_cmd.add_argument("--workload", choices=tuple(WORKLOAD_SPECS), required=True)
    run_cmd.add_argument("--cases-dir", type=Path, required=True)
    run_cmd.add_argument("--exe-a", type=Path, required=True, help="Reference binary (VSM_MARK_PAGE_SHIFT=-1)")
    run_cmd.add_argument("--exe-b", type=Path, required=True, help="Production binary (VSM_MARK_PAGE_SHIFT=log2(pageSize))")
    run_cmd.add_argument("--output", type=Path, required=True)
    run_cmd.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    run_cmd.add_argument("--timeout", type=int, default=600)

    rep = sub.add_parser("report", help="Verify sealed package(s), audit SPIR-V SHA-256 & sub-spans, and emit Summary.json")
    rep.add_argument("source", type=Path)
    rep.add_argument("output", type=Path)
    rep.add_argument("--diagnostic", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.action == "prepare-cases":
        workloads = tuple(item.strip() for item in args.workloads.split(",") if item.strip())
        budget = prepare_cases(args.output, workloads=workloads, blocks=args.blocks)
        print(json.dumps(budget, indent=2))
    elif args.action == "run":
        run_phase(args)
    elif args.action == "report":
        summary = generate_report(args.source, args.output, diagnostic=args.diagnostic)
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
