"""Two-binary confirmation harness for VSM directionalProjection (Issue #12).

Because production directionalProjection and its benchmark switch were retired
and made unconditionally active in PR #106, live re-confirmation compares two
binaries built from the same toolchain/configuration against identical zero-switch
production graphs:
  - Arm A (Reference): directional projection specialization disabled
    (VSM_DIRECTIONAL_PROJECTION=0 for per-face / split directional kernels, and
    VSM_ONE_PASS_DIRECTIONAL_SPECIALIZATION=0 for combined one-pass celestial jobs).
  - Arm B (Production): unmodified origin/modernization binary with standard
    production directional projection enabled.

Three fixed workloads are evaluated independently without pooling:
  - Sponza:        Single directional Sun (per-face vsmProjectMain).
  - MixedCombined: Sun + Moon + filtered Point/Spot (combined vsmProjectOnePassMain).
  - MixedSplit:    Sun + Moon (SMRT) + Hard Point/Spot (split vsmProjectDirectionalSplitMain
                   overlapped with local-only hard vsmProjectOnePassMain).

Usage:
  python -B Tools/Perf/VirtualShadowMapDirectionalProjection.py prepare-cases --output NEW_DIR
      [--blocks 3]
  python -B Tools/Perf/VirtualShadowMapDirectionalProjection.py run
      --phase diagnostic|confirmation --workload Sponza|MixedCombined|MixedSplit
      --cases-dir CASES_DIR --exe-a REF_EXE --exe-b PROD_EXE --budget BUDGET_JSON
      --output NEW_DIR [--diagnostic DIAG_DIR] [--build-dir BUILD_DIR]
  python -B Tools/Perf/VirtualShadowMapDirectionalProjection.py verify SOURCE
      [--budget BUDGET_JSON] [--diagnostic DIAG_DIR]
  python -B Tools/Perf/VirtualShadowMapDirectionalProjection.py report SOURCE NEW_REPORT
      [--budget BUDGET_JSON] [--diagnostic DIAG_DIR]
  python -B Tools/Perf/VirtualShadowMapDirectionalProjection.py summarize
      --sponza SPONZA_REPORT --mixed-combined COMBINED_REPORT --mixed-split SPLIT_REPORT
      --output NEW_SUMMARY

All performance metrics are strictly pass-interval GPU spans (Projection, Shadows,
Mark, Allocator, Build, Raster, Reset) and RenderGraph GPU duration -- never
whole-frame presentation FPS. No GPU clock locking or system-level GPU exclusivity
is performed or claimed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import math
from pathlib import Path
import re
import statistics
import struct
import sys
from types import SimpleNamespace

import ExperimentRunner as experiment
import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapBitset as bitset
import VirtualShadowMapGPUProfile as profile
import VirtualShadowMapOptimization as optimization


ROOT = acceptance.ROOT
PROTOCOL = "virtual-shadow-map-directional-projection-confirmation-v1"
BUDGET_PROTOCOL = "virtual-shadow-map-directional-projection-confirmation-budget-v1"
STOPPING_RULE = "fixed_confirmation_budget_no_pooling_no_sample_extension"
ARMS = ("A", "B")
BLOCK = ("A", "B", "B", "A")
MIN_BLOCKS = 3
MAX_BLOCKS = 10
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DIAGNOSTIC_FRAMES = 80
TIMING_FRAMES = 96
WARMUP_FRAMES = 48
COMPARISON_START_FRAME = 16
DIAGNOSTIC_CAPTURE_FRAMES = (16, 47, 79)
TIMEOUT_SECONDS = 600
MAX_GRAPH_REGRESSION = 0.02
BUILD_MAX_INTERPRETABLE_CI_WIDTH = 0.25
BUILD_MIN_INTERPRETABLE_LOWER = -0.50
SPREAD_WARNING_LIMIT = 0.10
MAX_DIAGNOSTIC_SHADOW_MISMATCH_FRACTION = 0.005
ALLOWED_BUILD_TYPES = frozenset(("Release", "RelWithDebInfo"))
METRICS = (
    "projectionMs",
    "shadowsMs",
    "graphMs",
    "markMs",
    "allocatorMs",
    "buildMs",
    "rasterMs",
    "resetMs",
)
# Legacy 32-word statistics slots belonging to Mark / Allocator / Build / Raster
# (everything outside projection receiver/filter counters 6..9, 13..15, 29..31).
NON_PROJECTION_STAT_INDICES = (
    0, 1, 2, 3, 4, 5, 10, 11, 12,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
)
UNSTABLE_ATOMIC_WORK_COUNTERS = frozenset(("markPageRequests", "markReceiverMaskAtomicOrs"))
PROJECTION_WORK_COUNTERS = frozenset((
    "projectionReceivers",
    "projectionRays",
    "projectionAtlasLoads",
    "projectionAdaptiveLitReceivers",
    "projectionAdaptiveUmbraReceivers",
    "projectionAdaptiveSavedRays",
    "projectionPageTableLoads",
    "projectionMappingLoads",
    "projectionMappedAncestors",
    "projectionMappingSlowPaths",
))
WORKLOADS = ("Sponza", "MixedCombined", "MixedSplit")

WORKLOAD_SPECS = {
    "Sponza": {
        "templateGraph": "Pipelines/Samples/virtual_shadow_map_sponza.metallic_graph.json",
        "scene": "Asset/Sponza/SponzaVSM.metallic_scene.json",
        "projectionMode": "per-face",
        "onePassMode": "single-face",
        "expectedFaceCount": 1,
        "diagnosticGpuWork": True,
        "shadowOverrides": {
            "enabled": True,
            "benchmarkGPUProfile": True,
            "benchmarkCPUProfile": False,
            "benchmarkBuildSubstages": False,
            "pageSize": 128,
            "virtualPagesPerAxis": 128,
            "clipmapCount": 6,
            "maxWorkItems": 1048576,
            "firstClipmapExtent": 1.0,
            "shadowBias": 0.002,
            "cacheEnabled": True,
            "cacheLayering": True,
            "lightCapacity": 2,
            "physicalPageBudget": 2048,
            "nearPlane": 0.001,
            "filter": "smrt",
            "pcfRadius": 1.0,
            "smrtRayCount": 2,
            "smrtSamplesPerRay": 16,
            "smrtMaxRayLength": 10.0,
            "smrtRayLengthScale": 0.0,
            "smrtMaxRayAngle": 0.03,
            "smrtTemporalEnabled": True,
            "smrtTemporalMaxFrames": 32,
            "receiverFootprint": True,
            "compactOutputs": True,
            "debugOutput": False,
            "forceRedraw": False,
        },
    },
    "MixedCombined": {
        "templateGraph": "Pipelines/Samples/virtual_shadow_map_p4.metallic_graph.json",
        "scene": "Asset/LookDev/OpenPbrDefault/OpenPbrVSMQuality.metallic_scene.json",
        "projectionMode": "one-pass",
        "onePassMode": "combined",
        "expectedFaceCount": 9,
        "diagnosticGpuWork": True,
        "shadowOverrides": {
            "enabled": True,
            "benchmarkGPUProfile": True,
            "benchmarkCPUProfile": False,
            "benchmarkBuildSubstages": False,
            "pageSize": 128,
            "virtualPagesPerAxis": 16,
            "clipmapCount": 4,
            "maxWorkItems": 1048576,
            "firstClipmapExtent": 4.0,
            "shadowBias": 0.002,
            "cacheEnabled": True,
            "cacheLayering": False,
            "lightCapacity": 8,
            "physicalPageBudget": 2048,
            "nearPlane": 0.001,
            "filter": "smrt",
            "pcfRadius": 1.0,
            "smrtRayCount": 2,
            "smrtSamplesPerRay": 16,
            "smrtMaxRayLength": 10.0,
            "smrtRayLengthScale": 0.0,
            "smrtMaxRayAngle": 0.03,
            "smrtTemporalEnabled": False,
            "receiverFootprint": True,
            "compactOutputs": True,
            "debugOutput": False,
            "shadowLOD": False,
            "shadowLODSmartBias": False,
            "forceRedraw": False,
        },
    },
    "MixedSplit": {
        "templateGraph": "Pipelines/Samples/virtual_shadow_map_p4.metallic_graph.json",
        "scene": "Asset/LookDev/OpenPbrDefault/OpenPbrVSMLights.metallic_scene.json",
        "projectionMode": "one-pass",
        "onePassMode": "split",
        # Keep benchmarkGPUWork=false in MixedSplit diagnostic so !programs.collectGPUWork
        # holds and splitCelestialLocal actually executes during VVL + image diagnostic!
        "diagnosticGpuWork": False,
        "expectedFaceCount": 9,
        "shadowOverrides": {
            "enabled": True,
            "benchmarkGPUProfile": True,
            "benchmarkCPUProfile": False,
            "benchmarkBuildSubstages": False,
            "pageSize": 128,
            "virtualPagesPerAxis": 16,
            "clipmapCount": 4,
            "maxWorkItems": 1048576,
            "firstClipmapExtent": 4.0,
            "shadowBias": 0.002,
            "cacheEnabled": True,
            "cacheLayering": False,
            "lightCapacity": 8,
            "physicalPageBudget": 2048,
            "nearPlane": 0.001,
            "filter": "smrt",
            "pcfRadius": 1.0,
            "smrtRayCount": 2,
            "smrtSamplesPerRay": 16,
            "smrtMaxRayLength": 10.0,
            "smrtRayLengthScale": 0.0,
            "smrtMaxRayAngle": 0.03,
            "smrtTemporalEnabled": False,
            "receiverFootprint": True,
            "compactOutputs": True,
            "debugOutput": False,
            "shadowLOD": False,
            "shadowLODSmartBias": False,
            "forceRedraw": False,
        },
    },
}


def schedule(phase: str, blocks: int = MIN_BLOCKS):
    if phase == "diagnostic":
        return [
            {"index": index, "block": None, "arm": arm, "package": f"process-{index + 1:02d}-{arm}"}
            for index, arm in enumerate(ARMS)
        ]
    if phase != "confirmation":
        raise ValueError(f"Unsupported phase: {phase}")
    if type(blocks) is not int or not MIN_BLOCKS <= blocks <= MAX_BLOCKS:
        raise ValueError(f"Confirmation requires integer blocks in [{MIN_BLOCKS}, {MAX_BLOCKS}]")
    order = BLOCK * blocks
    return [
        {"index": index, "block": index // 4, "arm": arm, "package": f"process-{index + 1:02d}-{arm}"}
        for index, arm in enumerate(order)
    ]


def tool_hashes():
    return {
        str(Path(module.__file__).resolve()): acceptance.digest(module.__file__)
        for module in (sys.modules[__name__], acceptance, bitset, profile, optimization, experiment)
    }


def scene_asset_manifest(scene_rel: str):
    scene_path = (ROOT / scene_rel).resolve()
    scene_doc = acceptance.read(scene_path)
    files = {scene_path}
    env_path = scene_doc.get("world", {}).get("environment", {}).get("path", "")
    if env_path:
        files.add((scene_path.parent / env_path).resolve())
    gltf_paths = []
    if isinstance(scene_doc.get("source"), str) and scene_doc["source"]:
        gltf_paths.append((scene_path.parent / scene_doc["source"]).resolve())
    for source in scene_doc.get("sources", []):
        rel = source.get("path", "")
        if rel:
            gltf_paths.append((scene_path.parent / rel).resolve())
    for gltf_path in gltf_paths:
        files.add(gltf_path)
        if gltf_path.is_file() and gltf_path.suffix.lower() == ".gltf":
            gltf = acceptance.read(gltf_path)
            for group in ("buffers", "images"):
                for entry in gltf.get(group, []):
                    uri = entry.get("uri", "")
                    if uri and not uri.startswith("data:"):
                        files.add((gltf_path.parent / uri).resolve())
    manifest = {}
    for path in sorted(files):
        if path.is_file():
            try:
                rel = path.relative_to(ROOT).as_posix()
            except ValueError:
                rel = str(path)
            manifest[rel] = acceptance.digest(path)
    return manifest


def validate_build_directory(build_dir: Path | None, exe_paths: tuple[Path, ...]):
    resolved_dir = Path(build_dir).resolve() if build_dir is not None else None
    if resolved_dir is None:
        for exe in exe_paths:
            for candidate in (exe.parent, *exe.parents):
                if (candidate / "CMakeCache.txt").is_file():
                    resolved_dir = candidate
                    break
            if resolved_dir is not None:
                break
    if resolved_dir is None:
        return None
    cache_path = resolved_dir / "CMakeCache.txt"
    if not cache_path.is_file():
        raise ValueError(f"Missing CMakeCache.txt in build directory: {resolved_dir}")
    entries = {}
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line and not line.startswith(("#", "//")):
            key, value = line.split("=", 1)
            entries[key.strip()] = value.strip()
    build_type = entries.get("CMAKE_BUILD_TYPE:STRING", "")
    if build_type not in ALLOWED_BUILD_TYPES:
        raise ValueError(
            f"Unsupported CMAKE_BUILD_TYPE '{build_type}' in {resolved_dir}; "
            f"expected one of {sorted(ALLOWED_BUILD_TYPES)} (Debug builds are rejected)"
        )
    return {
        "buildDir": str(resolved_dir),
        "buildType": build_type,
        "cacheSHA256": acceptance.digest(cache_path),
    }


def _binary_identity(exe_path: Path):
    exe_path = Path(exe_path).resolve()
    if not exe_path.is_file():
        raise ValueError(f"Executable not found: {exe_path}")
    dlls = {
        dll.name: acceptance.digest(dll)
        for dll in sorted(exe_path.parent.glob("*.dll"))
    }
    return {
        "exe": str(exe_path),
        "exeName": exe_path.name,
        "exeSHA256": acceptance.digest(exe_path),
        "dlls": dlls,
    }


def validate_two_binaries(exe_a: Path, exe_b: Path):
    info_a = _binary_identity(exe_a)
    info_b = _binary_identity(exe_b)
    if info_a["exeSHA256"] == info_b["exeSHA256"]:
        raise ValueError(
            "Reference Arm A (--exe-a) and Production Arm B (--exe-b) have identical SHA-256; "
            "two-binary A/B requires distinct Reference vs Production executables"
        )
    if info_a["dlls"] != info_b["dlls"]:
        raise ValueError(
            "Reference Arm A and Production Arm B sibling DLL sets differ; "
            "both binaries must run with identical runtime DLLs"
        )
    return {"A": info_a, "B": info_b}


def build_budget(
    *,
    blocks: int = MIN_BLOCKS,
    workloads: tuple[str, ...] = WORKLOADS,
    diagnostic_frames: int = DIAGNOSTIC_FRAMES,
    timing_frames: int = TIMING_FRAMES,
    warmup_frames: int = WARMUP_FRAMES,
    created: str | None = None,
    cases_dir: Path | str | None = None,
    inputs: dict | None = None,
    asset_manifests: dict | None = None,
):
    if type(blocks) is not int or not MIN_BLOCKS <= blocks <= MAX_BLOCKS:
        raise ValueError(f"Fixed confirmation budget requires integer blocks in [{MIN_BLOCKS}, {MAX_BLOCKS}]")
    if (
        type(diagnostic_frames) is not int
        or diagnostic_frames < 64
        or type(timing_frames) is not int
        or timing_frames < 80
        or type(warmup_frames) is not int
        or warmup_frames < 32
        or warmup_frames >= diagnostic_frames
        or warmup_frames >= timing_frames
        or COMPARISON_START_FRAME >= warmup_frames
    ):
        raise ValueError("Invalid fixed frame/warmup/comparisonStartFrame budget")
    unknown = [w for w in workloads if w not in WORKLOAD_SPECS]
    if not workloads or unknown:
        raise ValueError(f"Unknown workloads: {unknown}")
    budget = {
        "protocol": BUDGET_PROTOCOL,
        "created": created or optimization.utc(),
        "experiment": "directional-projection-confirmation",
        "stoppingRule": STOPPING_RULE,
        "workloads": list(workloads),
        "comparisonModel": {
            "armA": "Reference binary (VSM_DIRECTIONAL_PROJECTION=0 and VSM_ONE_PASS_DIRECTIONAL_SPECIALIZATION=0)",
            "armB": "Production binary (unmodified origin/modernization with unconditional directional projection)",
            "retiredGraphSwitches": sorted(bitset.RETIRED_PROPERTIES),
            "graphDifferenceBetweenArms": "None (identical zero-retired-key Cases.json and graph JSON)",
        },
        "scopeContract": (
            "Pass-interval GPU spans (Projection, Shadows, Mark, Allocator, Build, Raster, Reset) "
            "and RenderGraph GPU duration only; never whole-frame presentation FPS. "
            "No GPU clock locking and no system-level GPU exclusivity claim."
        ),
        "diagnostic": {
            "protocol": PROTOCOL,
            "processesPerWorkload": 2,
            "framesPerProcess": diagnostic_frames,
            "warmupFrames": warmup_frames,
            "comparisonStartFrame": COMPARISON_START_FRAME,
            "captureFrames": list(DIAGNOSTIC_CAPTURE_FRAMES),
            "validation": True,
            "synchronizationValidation": True,
        },
        "confirmation": {
            "protocol": PROTOCOL,
            "blocksPerWorkload": blocks,
            "processesPerWorkload": blocks * 4,
            "framesPerProcess": timing_frames,
            "warmupFrames": warmup_frames,
            "postWarmupFramesPerProcess": timing_frames - warmup_frames,
            "comparisonStartFrame": COMPARISON_START_FRAME,
            "validation": False,
            "statisticalUnit": "independent four-process ABBA block",
            "statistic": "ABBA paired log ratios via ExperimentRunner.block_gain (Student-t 95% CI)",
            "allowedBuildTypes": sorted(ALLOWED_BUILD_TYPES),
        },
        "gates": {
            "primaryMetric": "projectionMs",
            "minimumPrimaryGain": 0.0,
            "maximumGraphRegression": MAX_GRAPH_REGRESSION,
            "confidence": 0.95,
            "buildMaxInterpretableCIWidth": BUILD_MAX_INTERPRETABLE_CI_WIDTH,
            "buildMinInterpretableLower95": BUILD_MIN_INTERPRETABLE_LOWER,
            "maxDiagnosticShadowMismatchFraction": MAX_DIAGNOSTIC_SHADOW_MISMATCH_FRACTION,
            "spreadWarningLimit": SPREAD_WARNING_LIMIT,
        },
    }
    if cases_dir is not None:
        budget["casesDir"] = str(Path(cases_dir).resolve())
    if inputs is not None:
        budget["inputs"] = inputs
    if asset_manifests is not None:
        budget["assetManifests"] = asset_manifests
    return budget


def verify_budget(budget: dict, *, receipts: list[dict] | None = None, plan: dict | None = None):
    if not isinstance(budget, dict) or budget.get("protocol") != BUDGET_PROTOCOL:
        raise ValueError("Missing or unknown pre-declared directionalProjection Budget.json protocol")
    if budget.get("stoppingRule") != STOPPING_RULE:
        raise ValueError("Budget.json must declare the fixed confirmation stopping rule")
    created_raw = budget.get("created")
    if not isinstance(created_raw, str):
        raise ValueError("Budget.json missing UTC creation timestamp")
    created = datetime.datetime.fromisoformat(created_raw)
    if created.tzinfo is None:
        raise ValueError("Budget.json creation timestamp must include timezone")
    diag = budget.get("diagnostic", {})
    conf = budget.get("confirmation", {})
    expected = build_budget(
        blocks=conf.get("blocksPerWorkload", 0),
        workloads=tuple(budget.get("workloads", ())),
        diagnostic_frames=diag.get("framesPerProcess", 0),
        timing_frames=conf.get("framesPerProcess", 0),
        warmup_frames=conf.get("warmupFrames", 0),
        created=created_raw,
    )
    for key in ("protocol", "experiment", "stoppingRule", "workloads", "diagnostic", "confirmation", "gates"):
        if budget.get(key) != expected[key]:
            raise ValueError(f"Budget.json field '{key}' violates the fixed confirmation contract")
    if receipts:
        earliest = min(datetime.datetime.fromisoformat(r["started"]) for r in receipts)
        if created > earliest:
            raise ValueError("Budget.json must be written BEFORE the first GPU process starts")
    if plan is not None:
        phase = plan.get("phase")
        workload = plan.get("workload")
        if workload not in budget["workloads"]:
            raise ValueError(f"Plan workload '{workload}' is not declared in Budget.json")
        if phase == "diagnostic":
            if len(plan.get("processes", [])) != budget["diagnostic"]["processesPerWorkload"]:
                raise ValueError("Diagnostic plan process count disagrees with Budget.json")
        elif phase == "confirmation":
            if plan.get("blocks") != budget["confirmation"]["blocksPerWorkload"]:
                raise ValueError("Confirmation block count disagrees with Budget.json")
            if len(plan.get("processes", [])) != budget["confirmation"]["processesPerWorkload"]:
                raise ValueError("Confirmation process count disagrees with Budget.json")
    return budget


def _validate_workload_spec(spec: dict, graph: dict, workload: str, phase: str):
    if workload not in WORKLOAD_SPECS:
        raise ValueError(f"Unknown workload: {workload}")
    cfg = WORKLOAD_SPECS[workload]
    bitset.reject_retired_properties(graph)
    expected_mode = "diagnostic" if phase == "diagnostic" else "timing"
    if spec.get("mode") != expected_mode or len(spec.get("cases", [])) != 1:
        raise ValueError(f"Expected one {expected_mode} case for workload '{workload}'")
    case = spec["cases"][0]
    frames = case.get("frames", spec.get("frames"))
    warmup = case.get("warmupFrames", spec.get("warmupFrames"))
    if case.get("scene") != cfg["scene"]:
        raise ValueError(f"Workload '{workload}' scene mismatch: expected {cfg['scene']}")
    if case.get("width") != DEFAULT_WIDTH or case.get("height") != DEFAULT_HEIGHT:
        raise ValueError(f"Workload '{workload}' must use fixed {DEFAULT_WIDTH}x{DEFAULT_HEIGHT} resolution")
    if case.get("temporalJitter", False) is not False or graph.get("view", {}).get("temporalJitter", False) is not False:
        raise ValueError(f"Workload '{workload}' requires temporalJitter=false")
    if case.get("comparisonStartFrame") != COMPARISON_START_FRAME or case.get("freezeStreamingFrame") != COMPARISON_START_FRAME:
        raise ValueError(f"Workload '{workload}' requires comparisonStartFrame=freezeStreamingFrame={COMPARISON_START_FRAME}")
    if case.get("events") != [{"frame": COMPARISON_START_FRAME, "cameraCut": True}]:
        raise ValueError(f"Workload '{workload}' requires canonical cameraCut event at frame {COMPARISON_START_FRAME}")
    if case.get("comparisonFrames"):
        raise ValueError("comparisonFrames must be empty so temporal/cache history is not perturbed")
    if phase == "diagnostic":
        if type(frames) is not int or frames < 64 or type(warmup) is not int or warmup < 32 or warmup >= frames:
            raise ValueError("Diagnostic requires >=64 frames and >=32 warmup frames")
        if not spec.get("validation", False) or not case.get("synchronizationValidation", False):
            raise ValueError("Diagnostic phase requires Vulkan validation and synchronization validation")
        if case.get("captureFrames") != list(DIAGNOSTIC_CAPTURE_FRAMES):
            raise ValueError(f"Diagnostic captureFrames must be {list(DIAGNOSTIC_CAPTURE_FRAMES)}")
        want_work = bool(cfg["diagnosticGpuWork"])
        if bool(case.get("shadowWorkDiagnostics", False)) != want_work:
            raise ValueError(f"Workload '{workload}' diagnostic requires shadowWorkDiagnostics={want_work}")
    else:
        if type(frames) is not int or frames < 80 or type(warmup) is not int or warmup < 32 or warmup >= frames:
            raise ValueError("Confirmation timing requires >=80 frames and >=32 warmup frames")
        if spec.get("validation", False) or case.get("synchronizationValidation", False):
            raise ValueError("Ordinary confirmation timing must disable Vulkan validation")
        if case.get("captureFrames") or case.get("shadowWorkDiagnostics", False):
            raise ValueError("Ordinary confirmation timing forbids captures and GPU work counters")

    shadows = [node for node in graph.get("nodes", []) if node.get("name") == "Shadows"]
    if len(shadows) != 1 or shadows[0].get("type") != "VirtualShadowMapLightsPass":
        raise ValueError("Graph must contain exactly one VirtualShadowMapLightsPass named Shadows")
    props = shadows[0].get("properties", {})
    if props.get("benchmarkGPUProfile") is not True:
        raise ValueError("Shadows node must enable benchmarkGPUProfile=true for stage breakdown")
    if props.get("benchmarkCPUProfile", False) is not False or props.get("benchmarkBuildSubstages", False) is not False:
        raise ValueError("Shadows node must disable benchmarkCPUProfile and benchmarkBuildSubstages")
    expected_gpu_work = bool(cfg["diagnosticGpuWork"]) if phase == "diagnostic" else False
    if props.get("benchmarkGPUWork", False) is not expected_gpu_work:
        raise ValueError(f"Shadows benchmarkGPUWork must be {expected_gpu_work} for {workload}/{phase}")
    if props.get("forceRedraw", False) is not False:
        raise ValueError("forceRedraw must be false")

    normalized_spec = copy.deepcopy(spec)
    normalized_graph = copy.deepcopy(graph)
    for node in normalized_graph.get("nodes", []):
        if node.get("name") == "VBuffer":
            node.get("properties", {}).pop("benchmarkCaptureSemanticSource", None)
    normalized_graph["outputs"] = sorted(set(normalized_graph.get("outputs", [])))
    normalized_spec["cases"][0]["graph"] = normalized_graph
    return normalized_spec


def prepare_cases(
    output: Path,
    *,
    blocks: int = MIN_BLOCKS,
    workloads: tuple[str, ...] = WORKLOADS,
    diagnostic_frames: int = DIAGNOSTIC_FRAMES,
    timing_frames: int = TIMING_FRAMES,
    warmup_frames: int = WARMUP_FRAMES,
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = {}
    manifests = {}

    for workload in workloads:
        if workload not in WORKLOAD_SPECS:
            raise ValueError(f"Unknown workload: {workload}")
        cfg = WORKLOAD_SPECS[workload]
        template = acceptance.read(ROOT / cfg["templateGraph"])
        camera = copy.deepcopy(template["view"]["camera"])
        manifests[workload] = scene_asset_manifest(cfg["scene"])
        workload_inputs = {}
        for phase, subdir, frames in (
            ("diagnostic", "Diagnostic", diagnostic_frames),
            ("confirmation", "Timing", timing_frames),
        ):
            folder = output / subdir
            folder.mkdir(exist_ok=True)
            graph = copy.deepcopy(template)
            graph["name"] = f"VSM DirectionalProjection Confirmation - {workload} ({subdir})"
            graph["view"]["temporalJitter"] = False
            graph["view"]["renderResolution"] = {
                "width": DEFAULT_WIDTH,
                "height": DEFAULT_HEIGHT,
                "adaptive": False,
            }
            for node in graph["nodes"]:
                if node.get("name") in ("VBuffer", "Deferred"):
                    node.setdefault("properties", {})["path"] = cfg["scene"]
                if node.get("name") == "Shadows":
                    props = node.setdefault("properties", {})
                    for key in bitset.RETIRED_PROPERTIES:
                        props.pop(key, None)
                    props.update(cfg["shadowOverrides"])
                    props["benchmarkGPUWork"] = bool(cfg["diagnosticGpuWork"]) if phase == "diagnostic" else False
            bitset.reject_retired_properties(graph)
            graph_name = f"{workload}-{subdir}.json"
            graph_path = folder / graph_name
            acceptance.save(graph_path, graph)

            case = {
                "id": f"DirectionalProjection-{workload}-{subdir}",
                "graph": graph_name,
                "scene": cfg["scene"],
                "width": DEFAULT_WIDTH,
                "height": DEFAULT_HEIGHT,
                "frames": frames,
                "warmupFrames": warmup_frames,
                "comparisonStartFrame": COMPARISON_START_FRAME,
                "freezeStreamingFrame": COMPARISON_START_FRAME,
                "temporalJitter": False,
                "camera": copy.deepcopy(camera),
                "events": [{"frame": COMPARISON_START_FRAME, "cameraCut": True}],
                "output": "FinalBlit.color",
                "comparisonOutput": "Deferred.color",
                "captureFrames": list(DIAGNOSTIC_CAPTURE_FRAMES) if phase == "diagnostic" else [],
                "comparisonFrames": [],
                "synchronizationValidation": phase == "diagnostic",
                "shadowWorkDiagnostics": bool(cfg["diagnosticGpuWork"]) if phase == "diagnostic" else False,
            }
            spec = {
                "version": 1,
                "mode": "diagnostic" if phase == "diagnostic" else "timing",
                "validation": phase == "diagnostic",
                "frames": frames,
                "warmupFrames": warmup_frames,
                "cases": [case],
            }
            case_name = f"{workload}-{subdir}Cases.json"
            case_path = folder / case_name
            acceptance.save(case_path, spec)
            _validate_workload_spec(spec, graph, workload, phase)
            workload_inputs[subdir] = {
                "cases": str(case_path),
                "casesSHA256": acceptance.digest(case_path),
                "graph": str(graph_path),
                "graphSHA256": acceptance.digest(graph_path),
            }
        inputs[workload] = workload_inputs

    budget = build_budget(
        blocks=blocks,
        workloads=workloads,
        diagnostic_frames=diagnostic_frames,
        timing_frames=timing_frames,
        warmup_frames=warmup_frames,
        cases_dir=output,
        inputs=inputs,
        asset_manifests=manifests,
    )
    acceptance.save(output / "Budget.json", budget)
    return output


def _validate_vulkan_validation_receipt(data: dict, package_name: str, mode: str) -> None:
    receipt = data.get("validationMessages")
    if mode == "diagnostic" and not data.get("validation"):
        raise ValueError(f"Diagnostic process {package_name} did not run with Vulkan validation enabled")
    if not isinstance(receipt, dict):
        raise ValueError(
            f"Expected metallic-validation-v1 dict for validationMessages in {package_name}, "
            f"got {type(receipt).__name__}"
        )
    if receipt.get("encoding") != "metallic-validation-v1":
        raise ValueError(
            f"Unsupported validationMessages encoding in {package_name}: {receipt.get('encoding')!r}"
        )
    messages = receipt.get("messages")
    if (
        receipt.get("captureFailed") is not False
        or receipt.get("count") != 0
        or not isinstance(messages, list)
        or len(messages) != 0
    ):
        raise ValueError(
            f"Vulkan validation receipt failed in {package_name}: "
            f"captureFailed={receipt.get('captureFailed')!r}, count={receipt.get('count')!r}, "
            f"messages={len(messages) if isinstance(messages, list) else type(messages).__name__}"
        )


def parse_shader_identity(log_text: str, workload: str, arm: str, phase: str):
    cfg = WORKLOAD_SPECS[workload]
    want_work = bool(cfg["diagnosticGpuWork"]) if phase == "diagnostic" else False
    face_entries = ("vsmMarkMain", "vsmBuildMain", "vsmProjectMain", "vsmRasterMeshMain", "vsmDepthFragmentMain")
    face_shaders = {entry: {} for entry in face_entries}
    dir_proj_flags = set()
    one_pass_shaders = set()
    one_pass_light_grid = set()

    for line in log_text.splitlines():
        if "[VSMOnePassShader]" in line:
            fields = dict(re.findall(r"(\w+)=(\S+)", line.split("[VSMOnePassShader]", 1)[1]))
            if cfg["onePassMode"] == "single-face":
                raise ValueError(f"{workload} must use single-face projection, found [VSMOnePassShader]")
            if fields.get("entry") != "vsmProjectOnePassMain":
                raise ValueError(f"Unexpected one-pass shader entry: {fields.get('entry')}")
            if fields.get("work") != str(want_work).lower():
                raise ValueError(f"{workload} arm {arm}: one-pass work flag mismatch (got {fields.get('work')})")
            if fields.get("projectionStatistics") != "false":
                raise ValueError(f"{workload} arm {arm}: projectionStatistics must be false")
            sha = fields.get("spirvSHA256", "")
            if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
                raise ValueError(f"{workload} arm {arm}: invalid one-pass SPIR-V SHA256")
            one_pass_shaders.add(sha.lower())
            one_pass_light_grid.add(fields.get("lightGrid", ""))
            continue
        if "[VSMShader]" not in line:
            continue
        fields = dict(re.findall(r"(\w+)=(\S+)", line.split("[VSMShader]", 1)[1]))
        entry = fields.get("entry")
        if entry == "vsmCompactMain":
            raise ValueError(f"{workload} arm {arm}: compactBuild must remain disabled")
        if entry not in face_shaders:
            continue
        sha = fields.get("spirvSHA256", "")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
            raise ValueError(f"{workload} arm {arm}: missing or invalid SPIR-V SHA256 for {entry}")
        if fields.get("work") != str(want_work).lower():
            raise ValueError(f"{workload} arm {arm}: {entry} work flag mismatch (got {fields.get('work')})")
        if fields.get("projectionStatistics") != "false":
            raise ValueError(f"{workload} arm {arm}: {entry} projectionStatistics must be false")
        light_type = fields.get("lightType")
        if light_type not in ("0", "1", "2"):
            raise ValueError(f"{workload} arm {arm}: invalid lightType {light_type!r} for {entry}")
        if entry == "vsmProjectMain" and light_type == "0":
            dir_proj_flags.add(fields.get("directionalProjection", ""))
        face_shaders[entry].setdefault(light_type, set()).add(sha.lower())

    for entry in face_entries:
        if not face_shaders[entry]:
            raise ValueError(f"{workload} arm {arm}: missing [VSMShader] identity for {entry}")
        for light_type, values in face_shaders[entry].items():
            if len(values) != 1:
                raise ValueError(f"{workload} arm {arm}: unstable SPIR-V for {entry} lightType={light_type}")

    expected_dir_flag = "true" if arm == "B" else "false"
    if dir_proj_flags != {expected_dir_flag}:
        raise ValueError(
            f"{workload} arm {arm}: expected vsmProjectMain(lightType=0) directionalProjection={expected_dir_flag}, "
            f"got {sorted(dir_proj_flags)}"
        )

    if cfg["onePassMode"] == "single-face":
        if set(face_shaders["vsmProjectMain"]) != {"0"}:
            raise ValueError(f"{workload} arm {arm}: expected directional lightType=0 only")
        one_pass_hash = None
    else:
        if len(one_pass_shaders) != 1:
            raise ValueError(f"{workload} arm {arm}: expected exactly one vsmProjectOnePassMain SPIR-V identity")
        if one_pass_light_grid != {"true"}:
            raise ValueError(
                f"{workload} arm {arm}: expected lightGrid=true on vsmProjectOnePassMain, "
                f"got {sorted(one_pass_light_grid)}"
            )
        if "0" not in face_shaders["vsmMarkMain"] or len(face_shaders["vsmMarkMain"]) < 2:
            raise ValueError(f"{workload} arm {arm}: mixed workload requires directional and local lightTypes")
        one_pass_hash = next(iter(one_pass_shaders))

    return {
        "facePrograms": {
            entry: {lt: next(iter(hashes)) for lt, hashes in sorted(variants.items())}
            for entry, variants in face_shaders.items()
        },
        "onePass": one_pass_hash,
        "directionalProjectionFlag": expected_dir_flag,
    }


def check_shader_separation(processes: list[dict], workload: str):
    cfg = WORKLOAD_SPECS[workload]
    by_arm = {}
    for row in processes:
        arm = row["arm"]
        if arm in by_arm and by_arm[arm] != row["shaders"]:
            raise ValueError(f"{workload} arm {arm}: shader identity drifted between processes")
        by_arm[arm] = row["shaders"]
    if set(by_arm) != set(ARMS):
        raise ValueError(f"{workload}: missing arm shader identities")
    left, right = by_arm["A"], by_arm["B"]
    for entry in ("vsmMarkMain", "vsmBuildMain", "vsmRasterMeshMain", "vsmDepthFragmentMain"):
        if left["facePrograms"][entry] != right["facePrograms"][entry]:
            raise ValueError(f"{workload}: unrelated {entry} SPIR-V changed between Arm A and Arm B")
    # Directional vsmProjectMain (lightType=0) must always differ between A (0) and B (1).
    if left["facePrograms"]["vsmProjectMain"]["0"] == right["facePrograms"]["vsmProjectMain"]["0"]:
        raise ValueError(f"{workload}: directional vsmProjectMain SPIR-V did not change between Arm A and Arm B")
    # Local vsmProjectMain (lightType 1/2), if present, must stay identical!
    for lt in ("1", "2"):
        if lt in left["facePrograms"]["vsmProjectMain"] or lt in right["facePrograms"]["vsmProjectMain"]:
            if left["facePrograms"]["vsmProjectMain"].get(lt) != right["facePrograms"]["vsmProjectMain"].get(lt):
                raise ValueError(f"{workload}: local vsmProjectMain (lightType={lt}) changed unexpectedly")
    if cfg["onePassMode"] == "combined":
        if left["onePass"] == right["onePass"]:
            raise ValueError(
                f"{workload}: combined vsmProjectOnePassMain SPIR-V did not change between Arm A and Arm B"
            )
    elif cfg["onePassMode"] == "split":
        if left["onePass"] != right["onePass"]:
            raise ValueError(
                f"{workload}: split local-only vsmProjectOnePassMain SPIR-V changed unexpectedly between Arm A and Arm B"
            )


def _compare_raw_shadow_bytes(bytes_a: bytes, bytes_b: bytes, width: int, height: int, layers: int):
    expected_len = width * height * layers
    if len(bytes_a) != expected_len or len(bytes_b) != expected_len:
        raise ValueError(f"Shadow raw byte size mismatch: got {len(bytes_a)} vs {len(bytes_b)}, expected {expected_len}")
    if bytes_a == bytes_b:
        return {
            "byteExact": True,
            "totalPixels": expected_len,
            "differingPixels": 0,
            "exactPixelRatio": 1.0,
            "mismatchFraction": 0.0,
            "mae": 0.0,
            "maxAbsDiff": 0.0,
        }
    try:
        import numpy as np
        arr_a = np.frombuffer(bytes_a, dtype=np.uint8).astype(np.int16)
        arr_b = np.frombuffer(bytes_b, dtype=np.uint8).astype(np.int16)
        diff = np.abs(arr_a - arr_b)
        differing = int(np.count_nonzero(diff))
        mae = float(diff.mean() / 255.0)
        max_abs = float(diff.max() / 255.0)
    except ImportError:
        differing = 0
        total_diff = 0
        max_diff_int = 0
        for a, b in zip(bytes_a, bytes_b):
            if a != b:
                differing += 1
                d = abs(a - b)
                total_diff += d
                if d > max_diff_int:
                    max_diff_int = d
        mae = total_diff / (255.0 * expected_len)
        max_abs = max_diff_int / 255.0
    mismatch_fraction = differing / float(expected_len)
    return {
        "byteExact": False,
        "totalPixels": expected_len,
        "differingPixels": differing,
        "exactPixelRatio": 1.0 - mismatch_fraction,
        "mismatchFraction": mismatch_fraction,
        "mae": mae,
        "maxAbsDiff": max_abs,
    }


def _compare_raw_hdr_bytes(bytes_a: bytes, bytes_b: bytes, fmt: str, width: int, height: int):
    if fmt not in ("RGBA16Sfloat", "RGBA32Sfloat"):
        raise ValueError(f"Unsupported linear HDR format: {fmt}")
    comp_bytes = 2 if fmt == "RGBA16Sfloat" else 4
    components = width * height * 4
    expected_len = components * comp_bytes
    if len(bytes_a) != expected_len or len(bytes_b) != expected_len:
        raise ValueError(f"HDR raw byte size mismatch: got {len(bytes_a)} vs {len(bytes_b)}, expected {expected_len}")
    if bytes_a == bytes_b:
        return {
            "byteExact": True,
            "components": components,
            "differingComponents": 0,
            "mae": 0.0,
            "maxAbsDiff": 0.0,
        }
    try:
        import numpy as np
        dtype = np.float16 if fmt == "RGBA16Sfloat" else np.float32
        arr_a = np.frombuffer(bytes_a, dtype=dtype).astype(np.float64)
        arr_b = np.frombuffer(bytes_b, dtype=dtype).astype(np.float64)
        if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all()):
            raise ValueError("Nonfinite value found in linear HDR binary readback")
        diff = np.abs(arr_a - arr_b)
        differing = int(np.count_nonzero(diff))
        mae = float(diff.mean())
        max_abs = float(diff.max())
    except ImportError:
        unpack_fmt = f"<{components}{'e' if fmt == 'RGBA16Sfloat' else 'f'}"
        vals_a = struct.unpack(unpack_fmt, bytes_a)
        vals_b = struct.unpack(unpack_fmt, bytes_b)
        differing = 0
        total_diff = 0.0
        max_abs = 0.0
        for a, b in zip(vals_a, vals_b):
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError("Nonfinite value found in linear HDR binary readback")
            d = abs(a - b)
            if d > 0.0:
                differing += 1
                total_diff += d
                if d > max_abs:
                    max_abs = d
        mae = total_diff / float(components)
    return {
        "byteExact": False,
        "components": components,
        "differingComponents": differing,
        "mae": mae,
        "maxAbsDiff": max_abs,
    }


def compare_diagnostic_pair(
    run_a_dir: Path,
    case_a: dict,
    run_b_dir: Path,
    case_b: dict,
    workload: str,
    max_shadow_mismatch: float = MAX_DIAGNOSTIC_SHADOW_MISMATCH_FRACTION,
):
    cfg = WORKLOAD_SPECS[workload]
    caps_a = {c["frame"]: c for c in case_a.get("captures", []) if c["frame"] >= COMPARISON_START_FRAME}
    caps_b = {c["frame"]: c for c in case_b.get("captures", []) if c["frame"] >= COMPARISON_START_FRAME}
    expected_frames = list(DIAGNOSTIC_CAPTURE_FRAMES)
    if sorted(caps_a) != expected_frames or sorted(caps_b) != expected_frames:
        raise ValueError(f"Diagnostic captures missing canonical frames {expected_frames}")

    checkpoint_results = []
    worst_shadow_mismatch = 0.0
    all_shadow_byte_exact = True
    all_hdr_byte_exact = True
    all_png_byte_exact = True

    for frame in expected_frames:
        ca, cb = caps_a[frame], caps_b[frame]
        if ca.get("depthSha256") != cb.get("depthSha256") or not re.fullmatch(r"[0-9a-f]{64}", ca.get("depthSha256", "")):
            raise ValueError(f"{workload} frame {frame}: VBuffer.depth SHA256 differs between Reference A and Production B")
        raw_a, raw_b = ca.get("rawImages", {}), cb.get("rawImages", {})
        vis_a = raw_a.get("VBuffer.visibility", {})
        vis_b = raw_b.get("VBuffer.visibility", {})
        if not vis_a or vis_a.get("rawSha256") != vis_b.get("rawSha256"):
            raise ValueError(f"{workload} frame {frame}: VBuffer.visibility SHA256 differs between Reference A and Production B")
        hdr_a, hdr_b = ca["linearHDR"], cb["linearHDR"]
        if hdr_a.get("nonfiniteComponents") != 0 or hdr_b.get("nonfiniteComponents") != 0:
            raise ValueError(f"{workload} frame {frame}: nonfinite linear HDR components detected")
        if (
            hdr_a.get("format") != hdr_b.get("format")
            or hdr_a.get("width") != hdr_b.get("width")
            or hdr_a.get("height") != hdr_b.get("height")
        ):
            raise ValueError(f"{workload} frame {frame}: linear HDR format or dimensions differ")

        sh_meta_a = raw_a.get("Shadows.shadows")
        sh_meta_b = raw_b.get("Shadows.shadows")
        if not sh_meta_a or not sh_meta_b:
            raise ValueError(f"{workload} frame {frame}: missing Shadows.shadows rawImages metadata")
        if (
            sh_meta_a["width"] != sh_meta_b["width"]
            or sh_meta_a["height"] != sh_meta_b["height"]
            or sh_meta_a["layerCount"] != sh_meta_b["layerCount"]
        ):
            raise ValueError(f"{workload} frame {frame}: Shadows.shadows dimensions/layerCount differ")
        sh_bytes_a = (run_a_dir / sh_meta_a["file"]).read_bytes()
        sh_bytes_b = (run_b_dir / sh_meta_b["file"]).read_bytes()
        shadow_cmp = _compare_raw_shadow_bytes(
            sh_bytes_a, sh_bytes_b, sh_meta_a["width"], sh_meta_a["height"], sh_meta_a["layerCount"]
        )
        if shadow_cmp["mismatchFraction"] > max_shadow_mismatch:
            raise ValueError(
                f"{workload} frame {frame}: Shadows.shadows mismatch fraction "
                f"{shadow_cmp['mismatchFraction']:.6f} exceeds limit {max_shadow_mismatch:.6f}"
            )
        worst_shadow_mismatch = max(worst_shadow_mismatch, shadow_cmp["mismatchFraction"])
        all_shadow_byte_exact &= shadow_cmp["byteExact"]

        comp_out = hdr_a.get("output", "Deferred.color")
        hdr_meta_a = raw_a.get(comp_out)
        hdr_meta_b = raw_b.get(comp_out)
        if not hdr_meta_a or not hdr_meta_b:
            raise ValueError(f"{workload} frame {frame}: missing {comp_out} rawImages metadata")
        hdr_bytes_a = (run_a_dir / hdr_meta_a["file"]).read_bytes()
        hdr_bytes_b = (run_b_dir / hdr_meta_b["file"]).read_bytes()
        hdr_cmp = _compare_raw_hdr_bytes(
            hdr_bytes_a, hdr_bytes_b, hdr_a["format"], hdr_a["width"], hdr_a["height"]
        )
        all_hdr_byte_exact &= hdr_cmp["byteExact"]

        png_exact = ca.get("rawSha256") == cb.get("rawSha256")
        all_png_byte_exact &= png_exact

        checkpoint_results.append({
            "frame": frame,
            "depthByteExact": True,
            "visibilityByteExact": True,
            "pngByteExact": png_exact,
            "shadow": shadow_cmp,
            "linearHDR": hdr_cmp,
        })

    # Verify per-frame non-projection legacy statistics (Mark/Allocator/Build/Raster) are 100% exact.
    frames_a = {f["frame"]: f for f in case_a["frames"] if f["frame"] >= COMPARISON_START_FRAME}
    frames_b = {f["frame"]: f for f in case_b["frames"] if f["frame"] >= COMPARISON_START_FRAME}
    if set(frames_a) != set(frames_b) or not frames_a:
        raise ValueError(f"{workload}: canonical frame sets differ between Reference A and Production B")

    projection_stat_exact = True
    for frame_idx in sorted(frames_a):
        stats_a = frames_a[frame_idx]["shadow"]["statistics"]
        stats_b = frames_b[frame_idx]["shadow"]["statistics"]
        if len(stats_a) != len(stats_b) or not stats_a:
            raise ValueError(f"{workload} frame {frame_idx}: face statistics count differs")
        for face_idx, (fa, fb) in enumerate(zip(stats_a, stats_b)):
            if len(fa) != 32 or len(fb) != 32:
                raise ValueError(f"{workload} frame {frame_idx} face {face_idx}: expected 32 legacy stats")
            for slot in NON_PROJECTION_STAT_INDICES:
                if fa[slot] != fb[slot]:
                    raise ValueError(
                        f"{workload} frame {frame_idx} face {face_idx}: non-projection stat[{slot}] "
                        f"differs ({fa[slot]} vs {fb[slot]})"
                    )
            if fa != fb:
                projection_stat_exact = False

        if cfg["diagnosticGpuWork"]:
            build_a = frames_a[frame_idx]["shadow"].get("gpuBuildDiagnostics")
            build_b = frames_b[frame_idx]["shadow"].get("gpuBuildDiagnostics")
            if not build_a or not build_b or build_a != build_b:
                raise ValueError(f"{workload} frame {frame_idx}: gpuBuildDiagnostics differs between A and B")
            work_a = frames_a[frame_idx]["shadow"].get("gpuWork", {})
            work_b = frames_b[frame_idx]["shadow"].get("gpuWork", {})
            faces_wa = sorted(work_a.get("faces", []), key=lambda x: (x["lightIndex"], x["face"]))
            faces_wb = sorted(work_b.get("faces", []), key=lambda x: (x["lightIndex"], x["face"]))
            if len(faces_wa) != len(faces_wb) or not faces_wa:
                raise ValueError(f"{workload} frame {frame_idx}: gpuWork face count differs")
            for fwa, fwb in zip(faces_wa, faces_wb):
                for name, val_a in fwa["counters"].items():
                    if name in UNSTABLE_ATOMIC_WORK_COUNTERS or name in PROJECTION_WORK_COUNTERS:
                        continue
                    if fwb["counters"].get(name) != val_a:
                        raise ValueError(
                            f"{workload} frame {frame_idx}: non-projection gpuWork counter '{name}' "
                            f"differs ({val_a} vs {fwb['counters'].get(name)})"
                        )

    return {
        "workload": workload,
        "canonicalFramesChecked": len(frames_a),
        "checkpoints": checkpoint_results,
        "allDepthAndVisibilityByteExact": True,
        "allShadowByteExact": all_shadow_byte_exact,
        "allLinearHDRByteExact": all_hdr_byte_exact,
        "allPngByteExact": all_png_byte_exact,
        "worstShadowMismatchFraction": worst_shadow_mismatch,
        "worstShadowExactPixelRatio": 1.0 - worst_shadow_mismatch,
        "nonProjectionLegacyStatsExact": True,
        "allLegacyStats32Exact": projection_stat_exact,
        "buildDiagnosticsExact": bool(cfg["diagnosticGpuWork"]),
    }


def _check_streaming_inputs(frames: list[dict]):
    canonical = []
    for frame in frames:
        if frame["frame"] < COMPARISON_START_FRAME:
            continue
        streams = frame.get("streaming", [])
        clean = []
        for s in streams:
            for err_key in ("pendingPages", "allocationFailures", "loadFailures", "requestOverflows"):
                if s.get(err_key, 0) != 0:
                    raise ValueError(
                        f"Frame {frame['frame']} streaming error: {err_key}={s.get(err_key)}"
                    )
            clean.append({
                "passName": s.get("passName"),
                "residentPages": s.get("residentPages"),
                "geometryUsedBytes": s.get("geometryUsedBytes"),
                "originalTopologyHash": s.get("originalTopologyHash"),
                "primitiveMetadataHash": s.get("primitiveMetadataHash"),
            })
        canonical.append({"frame": frame["frame"], "streams": clean})
    return canonical


def prepare_plan(args):
    phase = args.phase
    workload = args.workload
    if workload not in WORKLOAD_SPECS:
        raise ValueError(f"Unknown workload: {workload}")
    budget_path = Path(args.budget).resolve()
    budget = verify_budget(acceptance.read(budget_path))
    if workload not in budget["workloads"]:
        raise ValueError(f"Workload '{workload}' is not in Budget.json workloads {budget['workloads']}")

    binaries = validate_two_binaries(args.exe_a, args.exe_b)
    build_info = validate_build_directory(getattr(args, "build_dir", None), (Path(args.exe_a), Path(args.exe_b)))

    subdir = "Diagnostic" if phase == "diagnostic" else "Timing"
    cases_path = (Path(args.cases_dir).resolve() / f"{workload}-{subdir}Cases.json").resolve()
    if not cases_path.is_file():
        cases_path = (Path(args.cases_dir).resolve() / subdir / f"{workload}-{subdir}Cases.json").resolve()
    if not cases_path.is_file():
        raise ValueError(f"Missing cases file for {workload}/{phase} under {args.cases_dir}")
    spec = acceptance.read(cases_path)
    graph_path = (cases_path.parent / spec["cases"][0]["graph"]).resolve()
    graph = acceptance.read(graph_path)
    normalized = _validate_workload_spec(spec, graph, workload, phase)

    links = {}
    if phase == "confirmation":
        if not getattr(args, "diagnostic", None):
            raise ValueError("Confirmation phase requires --diagnostic pointing to a verified diagnostic package")
        diag_dir = Path(args.diagnostic).resolve()
        diag_result = verify(diag_dir, budget_path=budget_path)
        if diag_result["phase"] != "diagnostic" or diag_result["workload"] != workload:
            raise ValueError("Linked diagnostic package does not match workload or phase")
        if diag_result["binaries"] != binaries:
            raise ValueError("Linked diagnostic binaries differ from confirmation --exe-a / --exe-b")
        links["diagnostic"] = {
            "source": str(diag_dir),
            "planSHA256": acceptance.digest(diag_dir / "Plan.json"),
            "processesSHA256": acceptance.digest(diag_dir / "Processes.json"),
        }

    blocks = 0 if phase == "diagnostic" else budget["confirmation"]["blocksPerWorkload"]
    plan = {
        "protocol": PROTOCOL,
        "phase": phase,
        "mode": "diagnostic" if phase == "diagnostic" else "timing",
        "workload": workload,
        "onePassMode": WORKLOAD_SPECS[workload]["onePassMode"],
        "created": optimization.utc(),
        "blocks": blocks,
        "timeoutSeconds": TIMEOUT_SECONDS,
        "runsPerPackage": 1,
        "budget": str(budget_path),
        "budgetSHA256": acceptance.digest(budget_path),
        "binaries": binaries,
        "buildInfo": build_info,
        "inputs": {
            "cases": str(cases_path),
            "casesSHA256": acceptance.digest(cases_path),
            "graph": str(graph_path),
            "graphSHA256": acceptance.digest(graph_path),
        },
        "links": links,
        "processes": schedule(phase, blocks if blocks else MIN_BLOCKS),
        "toolHashes": tool_hashes(),
        "cache": "Existing disk caches retained; fresh process per sample",
        "gpuExclusivity": "Not enforced; no applications are stopped; GPU clocks unchanged",
        "workloadSpec": normalized,
    }
    verify_budget(budget, plan=plan)
    return plan


def run(args):
    plan = prepare_plan(args)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    acceptance.save(output / "Plan.json", plan)
    receipts = []
    try:
        for entry in plan["processes"]:
            arm = entry["arm"]
            exe_path = Path(plan["binaries"][arm]["exe"])
            package_dir = output / entry["package"]
            receipt = {
                "index": entry["index"],
                "block": entry["block"],
                "arm": arm,
                "package": entry["package"],
                "exeSHA256": plan["binaries"][arm]["exeSHA256"],
                "started": optimization.utc(),
                "status": "running",
            }
            receipts.append(receipt)
            acceptance.save(output / "Processes.json", receipts)
            try:
                for key in ("cases", "graph"):
                    if acceptance.digest(plan["inputs"][key]) != plan["inputs"][key + "SHA256"]:
                        raise ValueError(f"Declared input '{key}' changed after planning")
                acceptance.run(SimpleNamespace(
                    cases=Path(plan["inputs"]["cases"]),
                    exe=exe_path,
                    output=package_dir,
                    runs=1,
                    timeout=plan["timeoutSeconds"],
                ))
                acceptance.verify_package(package_dir)
                receipt["status"] = "passed"
                receipt["manifestSHA256"] = acceptance.digest(package_dir / "Manifest.json")
            except BaseException as error:
                receipt["status"] = "failed"
                receipt["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                receipt["ended"] = optimization.utc()
                acceptance.save(output / "Processes.json", receipts)

        diag_arg = Path(args.diagnostic).resolve() if getattr(args, "diagnostic", None) else None
        verify(output, budget_path=Path(args.budget).resolve(), diagnostic=diag_arg)
        acceptance.save(output / "Completion.json", {
            "status": "passed",
            "ended": optimization.utc(),
            "processes": len(receipts),
        })
        acceptance.save(output / "Manifest.json", {
            str(p.relative_to(output).as_posix()): acceptance.digest(p)
            for p in sorted(output.rglob("*")) if p.is_file() and p.name != "Manifest.json"
        })
    except BaseException as error:
        acceptance.save(output / "Failure.json", {
            "status": "failed",
            "ended": optimization.utc(),
            "error": f"{type(error).__name__}: {error}",
            "recordedProcesses": len(receipts),
        })
        raise
    print(output)
    return output


def verify(source: Path, *, budget_path: Path | None = None, diagnostic: Path | None = None):
    source = Path(source).resolve()
    manifest_file = source / "Manifest.json"
    if manifest_file.is_file():
        manifest = acceptance.read(manifest_file)
        for rel, expected_sha in manifest.items():
            target = source / rel
            if not target.is_file() or acceptance.digest(target) != expected_sha:
                raise ValueError(f"Sealed file missing or modified: {rel}")

    plan = acceptance.read(source / "Plan.json")
    receipts = acceptance.read(source / "Processes.json")
    if plan.get("protocol") != PROTOCOL:
        raise ValueError(f"Unsupported plan protocol: {plan.get('protocol')!r}")
    phase = plan["phase"]
    workload = plan["workload"]
    if workload not in WORKLOAD_SPECS:
        raise ValueError(f"Unknown workload in plan: {workload!r}")
    cfg = WORKLOAD_SPECS[workload]

    bpath = Path(budget_path).resolve() if budget_path is not None else Path(plan["budget"]).resolve()
    if acceptance.digest(bpath) != plan["budgetSHA256"]:
        raise ValueError("Budget.json SHA-256 differs from Plan.json")
    budget = verify_budget(acceptance.read(bpath), receipts=receipts, plan=plan)

    expected_schedule = schedule(phase, plan["blocks"] if plan["blocks"] else MIN_BLOCKS)
    if plan.get("processes") != expected_schedule or len(receipts) != len(expected_schedule):
        raise ValueError("Incomplete or altered process schedule")

    planned_bins = plan["binaries"]
    if planned_bins["A"]["exeSHA256"] == planned_bins["B"]["exeSHA256"]:
        raise ValueError("Plan Arm A and Arm B executables have identical SHA-256")
    if planned_bins["A"]["dlls"] != planned_bins["B"]["dlls"]:
        raise ValueError("Plan Arm A and Arm B DLL sets differ")

    build_info = plan.get("buildInfo")
    if build_info is not None and build_info.get("buildType") not in ALLOWED_BUILD_TYPES:
        raise ValueError(f"Unsupported build type in Plan.json: {build_info.get('buildType')!r}")

    rows = []
    all_frames = []
    shared_sources = None
    canonical_stream_sig = None
    previous_end = None
    diagnostic_runs = {}

    for item, receipt in zip(expected_schedule, receipts):
        if any(receipt.get(k) != v for k, v in item.items()) or receipt.get("status") != "passed":
            raise ValueError(f"Process {item['package']} failed or was reordered")
        started = datetime.datetime.fromisoformat(receipt["started"])
        ended = datetime.datetime.fromisoformat(receipt["ended"])
        if started.tzinfo is None or ended.tzinfo is None or ended < started:
            raise ValueError(f"Invalid process timestamps for {item['package']}")
        if previous_end is not None and started < previous_end:
            raise ValueError(f"Overlapping serialized process timestamps at {item['package']}")
        previous_end = ended

        package = source / item["package"]
        if acceptance.digest(package / "Manifest.json") != receipt["manifestSHA256"]:
            raise ValueError(f"Child package manifest changed after receipt: {item['package']}")
        spec, captures = acceptance.verify_package(package)
        integrity = acceptance.read(package / "Integrity.json")
        sub_procs = acceptance.read(package / "Processes.json")
        if (
            len(captures) != 1
            or integrity.get("requestedRuns") != 1
            or integrity.get("completedRuns") != 1
            or len(sub_procs) != 1
            or sub_procs[0].get("timedOut")
        ):
            raise ValueError(f"Expected one complete independent process in {item['package']}")

        capture_path, data = captures[0]
        _validate_vulkan_validation_receipt(data, item["package"], plan["mode"])
        if plan["mode"] == "timing" and (data.get("validation") or not data.get("performanceEligible")):
            raise ValueError(f"Process {item['package']} is not performance-eligible ordinary timing")

        ident = acceptance.read(package / "Identity.json")
        if (
            ident["inputs"].get(plan["inputs"]["cases"]) != plan["inputs"]["casesSHA256"]
            or ident["inputs"].get(plan["inputs"]["graph"]) != plan["inputs"]["graphSHA256"]
        ):
            raise ValueError(f"Package {item['package']} inputs differ from declared plan")
        sources_map = ident.get("sources", {})
        if not sources_map or any(not re.fullmatch(r"[0-9a-f]{64}", v) for v in sources_map.values()):
            raise ValueError(f"Empty or invalid source identity in {item['package']}")
        if shared_sources is not None and sources_map != shared_sources:
            raise ValueError(f"Source tree identity changed at {item['package']}")
        shared_sources = sources_map

        arm = item["arm"]
        expected_arm_bin = planned_bins[arm]
        pkg_bins = ident.get("binaries", {})
        if pkg_bins.get(expected_arm_bin["exe"]) != expected_arm_bin["exeSHA256"]:
            raise ValueError(f"Process {item['package']} executable hash differs from declared Arm {arm} binary")
        pkg_dlls = {Path(k).name: v for k, v in pkg_bins.items() if Path(k).suffix.lower() == ".dll"}
        if pkg_dlls != expected_arm_bin["dlls"]:
            raise ValueError(f"Process {item['package']} sibling DLL hashes differ from declared plan")

        case = data["cases"][0]
        _validate_workload_spec(spec, case["resolvedGraph"], workload, phase)

        stream_sig = _check_streaming_inputs(case["frames"])
        if canonical_stream_sig is not None and stream_sig != canonical_stream_sig:
            raise ValueError(f"Canonical streaming input drift at {item['package']}")
        canonical_stream_sig = stream_sig

        timings = [profile.profile_frame(frame) for frame in case["frames"]]
        for t in timings:
            if t["projectionMode"] != cfg["projectionMode"]:
                raise ValueError(
                    f"{item['package']} frame {t['frame']}: expected projectionMode={cfg['projectionMode']}, "
                    f"got {t['projectionMode']}"
                )
            if t["faceCount"] != cfg["expectedFaceCount"]:
                raise ValueError(
                    f"{item['package']} frame {t['frame']}: expected faceCount={cfg['expectedFaceCount']}, "
                    f"got {t['faceCount']}"
                )

        valid = [t for t in timings if not t["warmup"]]
        medians = {m: profile.describe([t[m] for t in valid])["median"] for m in METRICS}
        log_text = (capture_path.parent / "Process.log").read_text(encoding="utf-8", errors="replace")
        shaders = parse_shader_identity(log_text, workload, arm, phase)

        rows.append({
            **item,
            "started": receipt["started"],
            "ended": receipt["ended"],
            "capture": str(capture_path),
            "manifestSHA256": receipt["manifestSHA256"],
            "postWarmupFrames": len(valid),
            "faceCount": valid[0]["faceCount"],
            "projectionMode": valid[0]["projectionMode"],
            "metrics": medians,
            "shaders": shaders,
        })
        for t in timings:
            all_frames.append({"process": item["index"], "arm": arm, "block": item["block"], **t})
        if phase == "diagnostic":
            diagnostic_runs[arm] = (capture_path.parent, case)

    check_shader_separation(rows, workload)

    diagnostic_summary = None
    if phase == "diagnostic":
        run_a_dir, case_a = diagnostic_runs["A"]
        run_b_dir, case_b = diagnostic_runs["B"]
        diagnostic_summary = compare_diagnostic_pair(
            run_a_dir,
            case_a,
            run_b_dir,
            case_b,
            workload,
            max_shadow_mismatch=budget["gates"]["maxDiagnosticShadowMismatchFraction"],
        )

    linked_diagnostic = None
    if phase == "confirmation":
        diag_path = diagnostic or (
            Path(plan["links"]["diagnostic"]["source"]) if plan.get("links", {}).get("diagnostic") else None
        )
        if diag_path is None:
            raise ValueError("Confirmation verification requires --diagnostic or a pinned diagnostic link")
        diag_path = Path(diag_path).resolve()
        pinned = plan.get("links", {}).get("diagnostic")
        if pinned:
            if (
                acceptance.digest(diag_path / "Plan.json") != pinned["planSHA256"]
                or acceptance.digest(diag_path / "Processes.json") != pinned["processesSHA256"]
            ):
                raise ValueError("Linked diagnostic package changed after confirmation planning")
        linked_diagnostic = verify(diag_path, budget_path=bpath)
        if linked_diagnostic["workload"] != workload or linked_diagnostic["binaries"] != planned_bins:
            raise ValueError("Linked diagnostic package differs in workload or binaries")
        if linked_diagnostic["sources"] != shared_sources:
            raise ValueError("Source identity differs between diagnostic and confirmation")

    return {
        "source": str(source),
        "phase": phase,
        "mode": plan["mode"],
        "workload": workload,
        "onePassMode": cfg["onePassMode"],
        "plan": plan,
        "budget": budget,
        "planSHA256": acceptance.digest(source / "Plan.json"),
        "processesSHA256": acceptance.digest(source / "Processes.json"),
        "binaries": planned_bins,
        "sources": shared_sources,
        "processes": rows,
        "frames": all_frames,
        "diagnosticComparison": diagnostic_summary,
        "linkedDiagnostic": linked_diagnostic["diagnosticComparison"] if linked_diagnostic else None,
        "status": "diagnostic_passed" if phase == "diagnostic" else "confirmation_verified",
    }


def classify_build_interval(build_gain: dict, gates: dict):
    ci_width = build_gain["upper95"] - build_gain["lower95"]
    max_width = gates["buildMaxInterpretableCIWidth"]
    min_lower = gates["buildMinInterpretableLower95"]
    if ci_width <= max_width and build_gain["lower95"] >= min_lower:
        return {
            "status": "interpretable",
            "includedInInference": True,
            "ciWidth": ci_width,
            "reason": (
                f"Build 95% CI width {ci_width:.2%} <= {max_width:.0%} and lower bound "
                f"{build_gain['lower95']:.2%} >= {min_lower:.0%}."
            ),
        }
    return {
        "status": "unusable_noisy_excluded",
        "includedInInference": False,
        "ciWidth": ci_width,
        "reason": (
            f"Build 95% CI [{build_gain['lower95']:.2%}, {build_gain['upper95']:.2%}] "
            f"(width {ci_width:.2%}) exceeds the interpretable threshold ({max_width:.0%}); "
            "marked unusable and excluded from inference (Build SPIR-V is verified identical between arms; "
            "sub-millisecond cached-frame scheduling jitter magnifies relative log ratios)."
        ),
    }


def compute_confirmation_comparison(rows: list[dict], blocks: int, gates: dict):
    for block in range(blocks):
        arms_in_block = tuple(row["arm"] for row in rows if row["block"] == block)
        if arms_in_block != BLOCK:
            raise ValueError(f"Incomplete or malformed ABBA block {block}: {arms_in_block}")
    values = [
        {"result": {"timings": {m: {"median": row["metrics"][m]} for m in METRICS}}}
        for row in rows
    ]
    gains = {metric: experiment.block_gain(values, metric) for metric in METRICS}
    arm_medians = {
        arm: {
            metric: statistics.median(row["metrics"][metric] for row in rows if row["arm"] == arm)
            for metric in METRICS
        }
        for arm in ARMS
    }

    proj = gains["projectionMs"]
    shadows = gains["shadowsMs"]
    graph = gains["graphMs"]
    build_status = classify_build_interval(gains["buildMs"], gates)

    graph_limit = -gates["maximumGraphRegression"]
    min_gain = gates["minimumPrimaryGain"]
    graph_guard_passed = graph["lower95"] >= graph_limit

    if proj["upper95"] < 0.0 or graph["upper95"] < graph_limit:
        decision = "reject"
        assessment = "confirmed_regression"
        action = "investigate_or_revert_default"
    elif proj["lower95"] > min_gain and graph_guard_passed:
        decision = "accept"
        assessment = "confirmed_gain_keep_production_default"
        action = "confirm_production_default"
    elif proj["lower95"] <= min_gain <= proj["upper95"] and graph_guard_passed:
        decision = "neutral"
        assessment = "confirmed_no_regression_keep_production_default"
        action = "keep_production_default_no_graph_regression"
    elif not graph_guard_passed and graph["upper95"] >= graph_limit:
        decision = "inconclusive"
        assessment = "graph_guard_interval_crossed"
        action = "retain_candidate_graph_guard_unmet"
    else:
        decision = "inconclusive"
        assessment = "uncertain"
        action = "retain_candidate"

    warnings = []
    for arm in ARMS:
        for metric in ("projectionMs", "shadowsMs", "graphMs"):
            vals = [row["metrics"][metric] for row in rows if row["arm"] == arm]
            med = statistics.median(vals)
            spread = (max(vals) - min(vals)) / med if med > 0 else float("inf")
            if spread > gates["spreadWarningLimit"]:
                warnings.append({"arm": arm, "metric": metric, "relativeRange": spread})

    return {
        "stage": "confirmation",
        "blocks": blocks,
        "processes": len(rows),
        "decision": decision,
        "effectAssessment": assessment,
        "nextAction": action,
        "graphGuardPassed": graph_guard_passed,
        "graphGuardThreshold": graph_limit,
        "primaryMetric": "projectionMs",
        "armMediansMs": arm_medians,
        "gains": gains,
        "buildIntervalAssessment": build_status,
        "spreadWarnings": warnings,
        "scopeContract": (
            "Pass-interval GPU spans and RenderGraph GPU duration only (never presented FPS). "
            "No GPU clock locking or system-level GPU exclusivity claimed."
        ),
    }


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def report(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    bpath = Path(args.budget).resolve() if getattr(args, "budget", None) else None
    dpath = Path(args.diagnostic).resolve() if getattr(args, "diagnostic", None) else None
    try:
        result = verify(args.source, budget_path=bpath, diagnostic=dpath)
        comparison = None
        if result["phase"] == "confirmation":
            comparison = compute_confirmation_comparison(
                result["processes"],
                result["plan"]["blocks"],
                result["budget"]["gates"],
            )
            result["comparison"] = comparison

        _write_csv(output / "Frames.csv", result["frames"])
        proc_rows = [
            {
                "index": row["index"],
                "block": row["block"],
                "arm": row["arm"],
                "postWarmupFrames": row["postWarmupFrames"],
                "faceCount": row["faceCount"],
                "projectionMode": row["projectionMode"],
                **row["metrics"],
            }
            for row in result["processes"]
        ]
        _write_csv(output / "ProcessMedians.csv", proc_rows)
        acceptance.save(output / "ProcessMedians.json", result["processes"])

        summary_payload = {k: v for k, v in result.items() if k not in ("frames", "sources")}
        summary_payload["sourceCount"] = len(result["sources"])
        summary_payload["sourcesFingerprint"] = optimization.fingerprint(result["sources"])
        acceptance.save(output / "Summary.json", summary_payload)

        if comparison is not None:
            acceptance.save(output / "Decision.json", comparison)
            acceptance.save(output / "BlockGains.json", comparison["gains"])
            block_rows = [
                {
                    "metric": metric,
                    "block": idx,
                    "gain": gain,
                    "logRatio": info["logRatios"][idx],
                }
                for metric, info in comparison["gains"].items()
                for idx, gain in enumerate(info["values"])
            ]
            _write_csv(output / "BlockGains.csv", block_rows)

        lines = [
            f"# VSM directionalProjection {result['phase']} — {result['workload']} ({result['onePassMode']})",
            "",
            f"- **Arm A (Reference)**: `{result['binaries']['A']['exeName']}` (`{result['binaries']['A']['exeSHA256'][:12]}`)",
            f"- **Arm B (Production)**: `{result['binaries']['B']['exeName']}` (`{result['binaries']['B']['exeSHA256'][:12]}`)",
            f"- **One-pass mode**: `{result['onePassMode']}` (`projectionMode={result['processes'][0]['projectionMode']}`, `faceCount={result['processes'][0]['faceCount']}`)",
            "- **Scope**: GPU pass-interval and RenderGraph spans only (never presented FPS). No GPU clock locking and no system-level GPU exclusivity claimed.",
            "",
        ]
        if result["phase"] == "diagnostic":
            diag = result["diagnosticComparison"]
            lines.extend([
                "## Diagnostic Equivalence & Validation",
                "",
                "- Vulkan core + synchronization validation (`metallic-validation-v1`): **0 messages, captureFailed=false**.",
                f"- Canonical depth & visibility SHA-256 exact match: **{diag['allDepthAndVisibilityByteExact']}**.",
                f"- Non-projection legacy statistics (Mark/Allocator/Build/Raster) exact match: **{diag['nonProjectionLegacyStatsExact']}**.",
                f"- Shadows.shadows worst exact pixel ratio: **{diag['worstShadowExactPixelRatio']:.6%}** (byte-exact: `{diag['allShadowByteExact']}`).",
                f"- Linear HDR byte-exact: `{diag['allLinearHDRByteExact']}` (0 nonfinite components); PNG byte-exact: `{diag['allPngByteExact']}`.",
                "",
                "Diagnostic timings include validation/readback overhead and are NOT performance evidence.",
            ])
        else:
            lines.extend([
                "## Independent Confirmation Results",
                "",
                f"- **Blocks**: `n = {comparison['blocks']}` independent ABBA blocks (`{comparison['processes']}` fresh processes; no pooled discovery, no dropped blocks, no sample extension).",
                f"- **Decision**: **{comparison['decision']} / {comparison['effectAssessment']}** (`graphGuardPassed={comparison['graphGuardPassed']}`, threshold `>= {comparison['graphGuardThreshold']:.1%}`).",
                f"- **Build interval status**: `{comparison['buildIntervalAssessment']['status']}` — {comparison['buildIntervalAssessment']['reason']}",
                "",
                "| GPU Span | Arm A (Ref) ms | Arm B (Prod) ms | ABBA Gain | 95% Student-t CI | Block Gains |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ])
            for metric in METRICS:
                g = comparison["gains"][metric]
                a_ms = comparison["armMediansMs"]["A"][metric]
                b_ms = comparison["armMediansMs"]["B"][metric]
                blk = ", ".join(f"{v:+.2%}" for v in g["values"])
                suffix = " *(excluded/noisy)*" if metric == "buildMs" and not comparison["buildIntervalAssessment"]["includedInInference"] else ""
                lines.append(
                    f"| `{metric}`{suffix} | {a_ms:.4f} | {b_ms:.4f} | {g['estimate']:+.2%} | "
                    f"[{g['lower95']:+.2%}, {g['upper95']:+.2%}] | {blk} |"
                )
        (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(json.dumps(comparison if comparison is not None else result["diagnosticComparison"], indent=2))
    except BaseException as error:
        acceptance.save(output / "Failure.json", {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        (output / "report.md").write_text(
            f"# VSM directionalProjection verification failed\n\n{type(error).__name__}: {error}\n",
            encoding="utf-8",
        )
        raise
    return output


def summarize(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    reports = {
        "Sponza": acceptance.read(Path(args.sponza).resolve() / "Summary.json"),
        "MixedCombined": acceptance.read(Path(args.mixed_combined).resolve() / "Summary.json"),
        "MixedSplit": acceptance.read(Path(args.mixed_split).resolve() / "Summary.json"),
    }
    for expected_workload, data in reports.items():
        if data.get("workload") != expected_workload or data.get("phase") != "confirmation":
            raise ValueError(f"Expected confirmation report for '{expected_workload}'")
        if "comparison" not in data:
            raise ValueError(f"Missing confirmation comparison in '{expected_workload}' report")

    ref_bins = reports["Sponza"]["binaries"]
    ref_sources_fp = reports["Sponza"]["sourcesFingerprint"]
    for wl, data in reports.items():
        if data["binaries"] != ref_bins:
            raise ValueError(f"Binary identity mismatch between Sponza and {wl}")
        if data["sourcesFingerprint"] != ref_sources_fp:
            raise ValueError(f"Source fingerprint mismatch between Sponza and {wl}")

    # Verify MixedCombined and MixedSplit executed distinct one-pass kernels (combined vs local-only split).
    comb_prod_onepass = next(r["shaders"]["onePass"] for r in reports["MixedCombined"]["processes"] if r["arm"] == "B")
    split_prod_onepass = next(r["shaders"]["onePass"] for r in reports["MixedSplit"]["processes"] if r["arm"] == "B")
    if comb_prod_onepass == split_prod_onepass:
        raise ValueError(
            "MixedCombined and MixedSplit reported identical vsmProjectOnePassMain SPIR-V SHA-256; "
            "splitCelestialLocal did not separate from combined one-pass"
        )

    all_graph_guards_pass = all(data["comparison"]["graphGuardPassed"] for data in reports.values())
    any_regression = any(data["comparison"]["decision"] == "reject" for data in reports.values())
    sponza_confirmed_gain = reports["Sponza"]["comparison"]["decision"] == "accept"
    if any_regression:
        overall = "regression_detected"
    elif sponza_confirmed_gain and all_graph_guards_pass:
        overall = "confirm_keep_production_default"
    else:
        overall = "inconclusive_review_required"

    combined = {
        "protocol": PROTOCOL,
        "overallDecision": overall,
        "allGraphGuardsPassed": all_graph_guards_pass,
        "combinedVsSplitOnePassSeparated": True,
        "combinedOnePassSpirvB": comb_prod_onepass,
        "splitLocalOnlyOnePassSpirvB": split_prod_onepass,
        "binaries": ref_bins,
        "sourcesFingerprint": ref_sources_fp,
        "workloads": {
            wl: {
                "onePassMode": data["onePassMode"],
                "comparison": data["comparison"],
                "linkedDiagnostic": data.get("linkedDiagnostic"),
            }
            for wl, data in reports.items()
        },
        "scopeContract": (
            "Independent per-workload confirmation (no cross-workload pooling). "
            "Pass-interval and RenderGraph GPU spans only; never presented FPS. "
            "No GPU clock locking or system-level GPU exclusivity claimed."
        ),
    }
    acceptance.save(output / "CombinedSummary.json", combined)

    lines = [
        "# VSM directionalProjection Independent Confirmation Summary (Issue #12)",
        "",
        f"- **Overall decision**: **{overall}**",
        f"- **All RenderGraph >= -2% guards passed**: **{all_graph_guards_pass}**",
        f"- **Combined vs Split one-pass separation verified**: `MixedCombined` one-pass SHA `{comb_prod_onepass[:12]}` != `MixedSplit` local-only one-pass SHA `{split_prod_onepass[:12]}`.",
        "- **Scope**: Pass-interval and RenderGraph GPU spans only (never presented FPS). No GPU clock locking; no system-level GPU exclusivity claimed.",
        "",
        "| Workload | Mode | Projection Gain (95% CI) | Shadows Gain (95% CI) | RenderGraph Gain (95% CI) | Build Status | Decision |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for wl in WORKLOADS:
        comp = reports[wl]["comparison"]
        p, s, g = comp["gains"]["projectionMs"], comp["gains"]["shadowsMs"], comp["gains"]["graphMs"]
        lines.append(
            f"| {wl} | `{reports[wl]['onePassMode']}` | "
            f"{p['estimate']:+.2%} [{p['lower95']:+.2%}, {p['upper95']:+.2%}] | "
            f"{s['estimate']:+.2%} [{s['lower95']:+.2%}, {s['upper95']:+.2%}] | "
            f"{g['estimate']:+.2%} [{g['lower95']:+.2%}, {g['upper95']:+.2%}] | "
            f"`{comp['buildIntervalAssessment']['status']}` | `{comp['decision']}` |"
        )
    (output / "CombinedReport.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"overallDecision": overall, "allGraphGuardsPassed": all_graph_guards_pass}, indent=2))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-cases")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--blocks", type=int, default=MIN_BLOCKS)
    prep.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))

    execute = sub.add_parser("run")
    execute.add_argument("--phase", choices=("diagnostic", "confirmation"), required=True)
    execute.add_argument("--workload", choices=WORKLOADS, required=True)
    execute.add_argument("--cases-dir", type=Path, required=True)
    execute.add_argument("--exe-a", type=Path, required=True, help="Reference binary (directional projection disabled)")
    execute.add_argument("--exe-b", type=Path, required=True, help="Production binary (unmodified origin/modernization)")
    execute.add_argument("--budget", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--diagnostic", type=Path)
    execute.add_argument("--build-dir", type=Path)

    ver = sub.add_parser("verify")
    ver.add_argument("source", type=Path)
    ver.add_argument("--budget", type=Path)
    ver.add_argument("--diagnostic", type=Path)

    rep = sub.add_parser("report")
    rep.add_argument("source", type=Path)
    rep.add_argument("output", type=Path)
    rep.add_argument("--budget", type=Path)
    rep.add_argument("--diagnostic", type=Path)

    summ = sub.add_parser("summarize")
    summ.add_argument("--sponza", type=Path, required=True)
    summ.add_argument("--mixed-combined", type=Path, required=True)
    summ.add_argument("--mixed-split", type=Path, required=True)
    summ.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare-cases":
            prepare_cases(args.output, blocks=args.blocks, workloads=tuple(args.workloads))
            print(args.output.resolve())
        elif args.command == "run":
            run(args)
        elif args.command == "verify":
            res = verify(args.source, budget_path=args.budget, diagnostic=args.diagnostic)
            print(json.dumps({"status": res["status"], "workload": res["workload"], "phase": res["phase"]}, indent=2))
        elif args.command == "report":
            report(args)
        elif args.command == "summarize":
            summarize(args)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
