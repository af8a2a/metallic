"""Two-binary VSM SMRT adaptive ray count (ARC) verification, image-diff, and ABBA runner.

Usage:
  python -B Tools/Perf/VirtualShadowMapAdaptiveRayCount.py prepare-cases --output DIR
      [--workloads Sponza8x8 Sponza2x16 Mixed8x8] [--blocks 3]
  python -B Tools/Perf/VirtualShadowMapAdaptiveRayCount.py run
      --phase diagnostic|timing --workload Sponza8x8|Sponza2x16|Mixed8x8 --cases-dir DIR
      --reference-exe REF_EXE --production-exe PROD_EXE --output NEW_DIR [--blocks 3]
  python -B Tools/Perf/VirtualShadowMapAdaptiveRayCount.py report SOURCE NEW_REPORT
      [--diagnostic DIAGNOSTIC_SOURCE]

Neither arm sets retired VSM graph properties (`propagatedMapping`,
`benchmarkPropagatedMapping`, `directionalProjection`, `benchmarkDirectionalProjection`).
Arm A is an identified reference binary with `adaptiveRayCount=false`
(`VSM_ADAPTIVE_RAY_COUNT=0`, propagated mapping still active);
Arm B is the identified production binary with default capability-gated
`adaptiveRayCount=true` (`VSM_ADAPTIVE_RAY_COUNT=1`, propagated mapping active).
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
from pathlib import Path
import re
import statistics
import sys
from types import SimpleNamespace

import ExperimentRunner as experiment
import PrepareVirtualShadowMapAcceptance as prepare_acceptance
import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapBitset as bitset
import VirtualShadowMapGPUProfile as profile
import VirtualShadowMapOptimization as optimization


PROTOCOL = "virtual-shadow-map-adaptive-ray-count-v1"
BUDGET_PROTOCOL = "virtual-shadow-map-adaptive-ray-count-budget-v1"
ARMS = ("A", "B")
BLOCK = ("A", "B", "B", "A")
SPONZA_TEMPLATE_GRAPH = acceptance.ROOT / "Pipelines/Samples/virtual_shadow_map_sponza.metallic_graph.json"
SPONZA_SCENE = "Asset/Sponza/SponzaVSM.metallic_scene.json"

WORKLOADS: dict[str, dict[str, object]] = {
    "Sponza8x8": {
        "kind": "sponza",
        "smrtRayCount": 8,
        "smrtSamplesPerRay": 8,
        "description": "Sponza 1920x1080 directional SMRT at VirtualShadowMaps.h default (8 rays x 8 samples)",
    },
    "Sponza2x16": {
        "kind": "sponza",
        "smrtRayCount": 2,
        "smrtSamplesPerRay": 16,
        "description": "Sponza 1920x1080 directional SMRT at authored sample setting (2 rays x 16 samples)",
    },
    "Mixed8x8": {
        "kind": "mixed",
        "smrtRayCount": 8,
        "smrtSamplesPerRay": 8,
        "description": "OpenPbrVSMQuality 768x512 9-face mixed one-pass SMRT at default (8 rays x 8 samples)",
    },
}

CAPTURE_FRAMES = (16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 63)
DIAGNOSTIC_FRAMES = 64
TIMING_FRAMES = 96
WARMUP_FRAMES = 32
COMPARISON_START_FRAME = 16
MIN_ABBA_BLOCKS = 3
DEFAULT_TIMING_BLOCKS = 3
TOP_DIFF_LOCATIONS = 10

STAGE_METRICS = (
    "markMs",
    "allocatorMs",
    "buildMs",
    "rasterMs",
    "projectionMs",
    "otherShadowsMs",
    "shadowsMs",
    "graphMs",
)
ARC_WORK_COUNTERS = (
    "projectionAdaptiveLitReceivers",
    "projectionAdaptiveUmbraReceivers",
    "projectionAdaptiveSavedRays",
)
MAPPING_WORK_COUNTERS = (
    "projectionPageTableLoads",
    "projectionMappingLoads",
    "projectionMappedAncestors",
    "projectionMappingSlowPaths",
)
RAY_DEPENDENT_WORK_COUNTERS = frozenset((
    "projectionRays",
    "projectionAtlasLoads",
    *ARC_WORK_COUNTERS,
    *MAPPING_WORK_COUNTERS,
))
UNSTABLE_WORK_COUNTERS = frozenset(("markPageRequests", "markReceiverMaskAtomicOrs"))

VSM_SHADER_RE = re.compile(
    r"\[VSMShader\]\s+entry=(\S+)\s+spirvSHA256=([0-9a-f]{64})\b[^\r\n]*?\badaptiveRayCount=(true|false)\b"
)
ONE_PASS_SHADER_RE = re.compile(
    r"\[VSMOnePassShader\]\s+entry=(\S+)\s+spirvSHA256=([0-9a-f]{64})\b[^\r\n]*?\badaptiveRayCount=(true|false)\b"
)
MAPPING_SHADER_RE = re.compile(
    r"\[VSMMappingShader\]\s+entry=(\S+)\s+propagatedMapping=(true|false)\s+spirvSHA256=([0-9a-f]{64})"
)
PROJECTION_ENTRIES = frozenset(("vsmProjectMain", "vsmProjectOnePassMain"))

POLICY = {
    "primaryMetric": "projectionMs",
    "minimumProjectionGainForUnconditional": 0.01,
    "maximumGraphRegression": 0.02,
    "confidence": 0.95,
    "statisticalUnit": "independent four-process ABBA block",
    "statistic": "ABBA log ratios via ExperimentRunner.block_gain",
    "minimumBlocks": MIN_ABBA_BLOCKS,
    "captureFrameCount": len(CAPTURE_FRAMES),
    "scopeContract": (
        "Pass-interval Projection, Shadows, and RenderGraph GPU spans on fixed Sponza/Mixed "
        "workloads only; never whole-frame presentation FPS."
    ),
}


def schedule(phase: str, blocks: int) -> list[dict]:
    if phase == "diagnostic":
        order = ARMS
    elif phase == "timing":
        if type(blocks) is not int or blocks < MIN_ABBA_BLOCKS:
            raise ValueError(f"timing requires at least {MIN_ABBA_BLOCKS} independent ABBA blocks")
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


def tool_hashes() -> dict[str, str]:
    files = (
        Path(__file__).resolve(),
        Path(acceptance.__file__).resolve(),
        Path(bitset.__file__).resolve(),
        Path(profile.__file__).resolve(),
        Path(optimization.__file__).resolve(),
        Path(experiment.__file__).resolve(),
    )
    return {str(path.relative_to(acceptance.ROOT)): acceptance.digest(path) for path in files}


def parse_arc_shaders(log_text: str, arm: str) -> dict[str, dict[str, object]]:
    expected_arc = arm == "B"
    projection: dict[str, set[str]] = {}
    non_projection: dict[str, set[str]] = {}
    mapping_entries: dict[str, set[str]] = {}

    for pattern in (VSM_SHADER_RE, ONE_PASS_SHADER_RE):
        for entry, sha, arc_text in pattern.findall(log_text):
            arc_flag = arc_text == "true"
            if entry in PROJECTION_ENTRIES:
                if arc_flag is not expected_arc:
                    raise ValueError(
                        f"Arm {arm} logged {entry} with adaptiveRayCount={arc_flag}, expected {expected_arc}"
                    )
                projection.setdefault(entry, set()).add(sha)
            else:
                non_projection.setdefault(entry, set()).add(sha)

    for entry, prop_text, sha in MAPPING_SHADER_RE.findall(log_text):
        if prop_text != "true":
            raise ValueError(f"Arm {arm} logged {entry} with propagatedMapping={prop_text}, expected true")
        mapping_entries.setdefault(entry, set()).add(sha)
        if entry == "vsmPropagateMappingMain":
            non_projection.setdefault(entry, set()).add(sha)

    if not projection:
        raise ValueError(f"Arm {arm} log contains no projection [VSMShader]/[VSMOnePassShader] entries")
    if not mapping_entries:
        raise ValueError(f"Arm {arm} log contains no [VSMMappingShader] entries confirming propagatedMapping=true")

    return {
        "projection": {
            entry: {"adaptiveRayCount": expected_arc, "spirvSHA256": sorted(hashes)}
            for entry, hashes in sorted(projection.items())
        },
        "nonProjection": {
            entry: {"spirvSHA256": sorted(hashes)}
            for entry, hashes in sorted(non_projection.items())
        },
        "mapping": {
            entry: {"propagatedMapping": True, "spirvSHA256": sorted(hashes)}
            for entry, hashes in sorted(mapping_entries.items())
        },
    }


def verify_arm_shader_audit(arm_a: dict, arm_b: dict) -> dict:
    a_proj = {entry: info["spirvSHA256"] for entry, info in arm_a["projection"].items()}
    b_proj = {entry: info["spirvSHA256"] for entry, info in arm_b["projection"].items()}
    if set(a_proj) != set(b_proj):
        raise ValueError(f"Projection shader entry sets differ between arms: A={sorted(a_proj)}, B={sorted(b_proj)}")
    changed_projection = [entry for entry in sorted(a_proj) if a_proj[entry] != b_proj[entry]]
    if len(changed_projection) != len(a_proj):
        unchanged = [entry for entry in sorted(a_proj) if a_proj[entry] == b_proj[entry]]
        raise ValueError(f"Expected ARC-off vs ARC-on projection SPIR-V to differ; identical for {unchanged}")

    a_non = {entry: info["spirvSHA256"] for entry, info in arm_a["nonProjection"].items()}
    b_non = {entry: info["spirvSHA256"] for entry, info in arm_b["nonProjection"].items()}
    if set(a_non) != set(b_non):
        raise ValueError(f"Non-projection shader entry sets differ between arms: A={sorted(a_non)}, B={sorted(b_non)}")
    mismatched_non = [entry for entry in sorted(a_non) if a_non[entry] != b_non[entry]]
    if mismatched_non:
        raise ValueError(f"Non-projection SPIR-V unexpectedly changed between ARC arms: {mismatched_non}")

    return {
        "projectionEntriesDiffer": True,
        "changedProjectionEntries": changed_projection,
        "nonProjectionEntriesIdentical": True,
        "identicalNonProjectionEntries": sorted(a_non),
        "propagatedMappingActiveInBothArms": True,
        "A": arm_a,
        "B": arm_b,
    }


def validate_case(spec: dict, graph: dict, phase: str, workload_name: str) -> dict:
    if workload_name not in WORKLOADS:
        raise ValueError(f"Unsupported workload: {workload_name}")
    cfg = WORKLOADS[workload_name]
    bitset.reject_retired_properties(graph)
    if len(spec.get("cases", [])) != 1:
        raise ValueError("Expected single-case manifest")
    case = spec["cases"][0]
    overrides = case.get("shadowProperties")
    if overrides:
        raise ValueError(f"Case must not set shadowProperties overrides; found {sorted(overrides)}")

    shadows = [node for node in graph.get("nodes", []) if node.get("name") == "Shadows"]
    if len(shadows) != 1:
        raise ValueError("Expected exactly one Shadows node")
    props = shadows[0].get("properties", {})
    if props.get("filter") != "smrt":
        raise ValueError(f"{workload_name}: Shadows.filter must be 'smrt'")
    if props.get("smrtRayCount") != cfg["smrtRayCount"]:
        raise ValueError(f"{workload_name}: smrtRayCount={props.get('smrtRayCount')}, expected {cfg['smrtRayCount']}")
    if props.get("smrtSamplesPerRay") != cfg["smrtSamplesPerRay"]:
        raise ValueError(
            f"{workload_name}: smrtSamplesPerRay={props.get('smrtSamplesPerRay')}, expected {cfg['smrtSamplesPerRay']}"
        )
    if props.get("benchmarkGPUProfile") is not True:
        raise ValueError("Shadows.benchmarkGPUProfile must be true")
    if props.get("benchmarkCPUProfile", False) is not False:
        raise ValueError("Shadows.benchmarkCPUProfile must be false")
    if props.get("benchmarkProjectionStatistics", False) is not False:
        raise ValueError("Shadows.benchmarkProjectionStatistics must be false")

    gpu_work = props.get("benchmarkGPUWork", False)
    if phase == "diagnostic":
        if spec.get("mode") != "diagnostic" or spec.get("validation") is not True:
            raise ValueError("Diagnostic case requires mode='diagnostic' and validation=true")
        if gpu_work is not True or case.get("shadowWorkDiagnostics") is not True:
            raise ValueError("Diagnostic case requires benchmarkGPUWork=true and shadowWorkDiagnostics=true")
        if tuple(case.get("captureFrames", ())) != CAPTURE_FRAMES:
            raise ValueError(f"Diagnostic case must capture frames {list(CAPTURE_FRAMES)}")
    elif phase == "timing":
        if spec.get("mode") != "timing" or spec.get("validation", False) is not False:
            raise ValueError("Timing case requires mode='timing' and validation=false")
        if gpu_work is not False or case.get("shadowWorkDiagnostics", False) is not False:
            raise ValueError("Timing case requires benchmarkGPUWork=false and shadowWorkDiagnostics=false")
    else:
        raise ValueError(f"Unsupported phase: {phase}")

    merged_graph = copy.deepcopy(graph)
    for node in merged_graph.get("nodes", []):
        node.setdefault("properties", {})
    normalized = optimization.normalized_workload(spec, merged_graph, "Both")
    return bitset.declared_output_workload(normalized)


def build_budget(workloads: tuple[str, ...], timing_blocks: int = DEFAULT_TIMING_BLOCKS,
                 created: str | None = None) -> dict:
    if not workloads or any(w not in WORKLOADS for w in workloads):
        raise ValueError(f"Unsupported workloads: {workloads}; expected subset of {tuple(WORKLOADS)}")
    if timing_blocks < MIN_ABBA_BLOCKS:
        raise ValueError(f"ABBA timing requires >= {MIN_ABBA_BLOCKS} independent blocks")
    return {
        "protocol": BUDGET_PROTOCOL,
        "created": created or optimization.utc(),
        "workloads": {name: dict(WORKLOADS[name]) for name in workloads},
        "policy": copy.deepcopy(POLICY),
        "diagnostic": {
            "frames": DIAGNOSTIC_FRAMES,
            "warmupFrames": WARMUP_FRAMES,
            "comparisonStartFrame": COMPARISON_START_FRAME,
            "captureFrames": list(CAPTURE_FRAMES),
            "processesPerWorkload": 2,
        },
        "timing": {
            "blocks": timing_blocks,
            "processesPerWorkload": timing_blocks * 4,
            "frames": TIMING_FRAMES,
            "warmupFrames": WARMUP_FRAMES,
            "comparisonStartFrame": COMPARISON_START_FRAME,
        },
    }


def _build_sponza_template(ray_count: int, samples_per_ray: int) -> tuple[dict, dict]:
    base_graph = acceptance.read(SPONZA_TEMPLATE_GRAPH)
    bitset.reject_retired_properties(base_graph)
    view = base_graph["view"]
    camera = copy.deepcopy(view["camera"])
    res = view["renderResolution"]
    width, height = int(res["width"]), int(res["height"])
    shadows = next(node for node in base_graph["nodes"] if node.get("name") == "Shadows")
    shadows["properties"].update({
        "filter": "smrt",
        "smrtRayCount": ray_count,
        "smrtSamplesPerRay": samples_per_ray,
        "benchmarkBuildSubstages": False,
        "benchmarkProjectionStatistics": False,
    })
    base_case = {
        "id": "Sponza",
        "scene": SPONZA_SCENE,
        "metadataOnly": False,
        "enableStreamline": False,
        "requireNoRayCapabilities": True,
        "temporalJitter": False,
        "width": width,
        "height": height,
        "output": "FinalBlit.color",
        "comparisonOutput": "Deferred.color",
        "camera": camera,
        "lighting": {
            "sun": {
                "direction": [-0.3, -0.94, -0.16],
                "color": [1.0, 0.93, 0.82],
                "illuminance": 6.0,
                "angularRadius": 0.00465,
            }
        },
        "environment": {
            "enabled": True,
            "path": "Asset/ABeautifulGame/environment.hdr",
            "intensity": 0.25,
            "visible": True,
        },
        "exposureEV100": 0.0,
        "comparisonStartFrame": COMPARISON_START_FRAME,
        "freezeStreamingFrame": COMPARISON_START_FRAME,
        "events": [
            {"frame": COMPARISON_START_FRAME, "cameraCut": True, "forceShadowRedraw": True},
            {"frame": COMPARISON_START_FRAME + 1, "forceShadowRedraw": False},
        ],
        "requireShadow": True,
    }
    return base_graph, base_case


def _build_mixed_template(inputs_dir: Path, ray_count: int, samples_per_ray: int) -> tuple[dict, dict]:
    lookdev_dir = inputs_dir / "_lookdev_template"
    prepare_acceptance.prepare(
        SimpleNamespace(
            output=lookdev_dir,
            frames=TIMING_FRAMES,
            mode="timing",
            case=["LookDev"],
            motion=0,
            core_only=True,
        )
    )
    base_case = acceptance.read(lookdev_dir / "LookDevCases.json")["cases"][0]
    base_graph = acceptance.read(lookdev_dir / base_case["graph"])
    bitset.reject_retired_properties(base_graph)
    shadows = next(node for node in base_graph["nodes"] if node.get("name") == "Shadows")
    shadows["properties"].update({
        "filter": "smrt",
        "smrtRayCount": ray_count,
        "smrtSamplesPerRay": samples_per_ray,
        "benchmarkBuildSubstages": False,
        "benchmarkProjectionStatistics": False,
    })
    # Retain OpenPbrVSMQuality authored Sun, Moon, Warm Point, and Cool Spot (9 faces).
    base_case.pop("lighting", None)
    base_case.pop("environment", None)
    base_case.update({
        "id": "Mixed8x8",
        "temporalJitter": False,
        "comparisonStartFrame": COMPARISON_START_FRAME,
        "freezeStreamingFrame": COMPARISON_START_FRAME,
        "events": [
            {"frame": COMPARISON_START_FRAME, "cameraCut": True, "forceShadowRedraw": True},
            {"frame": COMPARISON_START_FRAME + 1, "forceShadowRedraw": False},
        ],
    })
    return base_graph, base_case


def prepare_cases(args: argparse.Namespace) -> Path:
    workloads = tuple(args.workloads or tuple(WORKLOADS))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    budget = build_budget(workloads, timing_blocks=args.blocks)
    acceptance.save(output / "Budget.json", budget)

    inputs = output / "inputs"
    inputs.mkdir()
    manifests: dict[str, dict[str, str]] = {}
    mixed_template: tuple[dict, dict] | None = None

    for name in workloads:
        cfg = WORKLOADS[name]
        ray_count = int(cfg["smrtRayCount"])
        samples_per_ray = int(cfg["smrtSamplesPerRay"])
        if cfg["kind"] == "sponza":
            base_graph, base_case = _build_sponza_template(ray_count, samples_per_ray)
        else:
            if mixed_template is None:
                mixed_template = _build_mixed_template(inputs, ray_count, samples_per_ray)
            base_graph = copy.deepcopy(mixed_template[0])
            base_case = copy.deepcopy(mixed_template[1])
            shadows = next(node for node in base_graph["nodes"] if node.get("name") == "Shadows")
            shadows["properties"]["smrtRayCount"] = ray_count
            shadows["properties"]["smrtSamplesPerRay"] = samples_per_ray

        base_case["id"] = name
        manifests[name] = {}
        for phase in ("diagnostic", "timing"):
            is_diag = phase == "diagnostic"
            phase_graph = copy.deepcopy(base_graph)
            shadows = next(node for node in phase_graph["nodes"] if node.get("name") == "Shadows")
            shadows["properties"].update({
                "benchmarkGPUProfile": True,
                "benchmarkCPUProfile": False,
                "benchmarkGPUWork": is_diag,
                "benchmarkBuildSubstages": False,
                "benchmarkProjectionStatistics": False,
            })
            bitset.reject_retired_properties(phase_graph)
            graph_name = f"{name}-{phase}-graph.json"
            acceptance.save(inputs / graph_name, phase_graph)

            case = copy.deepcopy(base_case)
            case["graph"] = graph_name
            case.pop("shadowProperties", None)
            case["synchronizationValidation"] = is_diag
            case["shadowWorkDiagnostics"] = is_diag
            if is_diag:
                case["captureFrames"] = list(CAPTURE_FRAMES)
            else:
                case.pop("captureFrames", None)
            case.pop("comparisonFrames", None)
            spec = {
                "version": 1,
                "mode": "diagnostic" if is_diag else "timing",
                "validation": is_diag,
                "frames": DIAGNOSTIC_FRAMES if is_diag else TIMING_FRAMES,
                "warmupFrames": WARMUP_FRAMES,
                "cases": [case],
            }
            validate_case(spec, phase_graph, phase, name)
            manifest_path = inputs / f"{name}-{phase}.json"
            acceptance.save(manifest_path, spec)
            manifests[name][phase] = str(manifest_path.relative_to(output))

    acceptance.save(output / "Catalog.json", {"protocol": PROTOCOL, "manifests": manifests})
    print(output)
    return output


def prepare_plan(args: argparse.Namespace) -> dict:
    cases_dir = args.cases_dir.resolve()
    manifest = cases_dir / "inputs" / f"{args.workload}-{args.phase}.json"
    if not manifest.is_file():
        manifest = cases_dir / f"{args.workload}-{args.phase}.json"
    spec = acceptance.read(manifest)
    graph_path = (manifest.parent / spec["cases"][0]["graph"]).resolve()
    graph = acceptance.read(graph_path)
    workload = validate_case(spec, graph, args.phase, args.workload)

    ref_exe = args.reference_exe.resolve()
    prod_exe = args.production_exe.resolve()
    if not ref_exe.is_file() or not prod_exe.is_file():
        raise FileNotFoundError("Both --reference-exe and --production-exe must exist")
    if ref_exe == prod_exe:
        raise ValueError("Reference and production executables must be distinct identified binaries")
    ref_sha = acceptance.digest(ref_exe)
    prod_sha = acceptance.digest(prod_exe)
    if ref_sha == prod_sha:
        raise ValueError("Reference and production executables have identical SHA-256 digests")

    blocks = 0 if args.phase == "diagnostic" else args.blocks
    processes = schedule(args.phase, blocks)
    return {
        "protocol": PROTOCOL,
        "phase": args.phase,
        "workloadName": args.workload,
        "smrtRayCount": WORKLOADS[args.workload]["smrtRayCount"],
        "smrtSamplesPerRay": WORKLOADS[args.workload]["smrtSamplesPerRay"],
        "mode": "diagnostic" if args.phase == "diagnostic" else "timing",
        "created": optimization.utc(),
        "policy": copy.deepcopy(POLICY),
        "blocks": blocks,
        "timeoutSeconds": args.timeout,
        "runsPerPackage": 1,
        "comparisonStartFrame": COMPARISON_START_FRAME,
        "binaries": {
            "A": {"role": "reference_arc_off", "exe": str(ref_exe), "sha256": ref_sha},
            "B": {"role": "production_arc_on", "exe": str(prod_exe), "sha256": prod_sha},
        },
        "input": {
            "cases": str(manifest),
            "casesSHA256": acceptance.digest(manifest),
            "graph": str(graph_path),
            "graphSHA256": acceptance.digest(graph_path),
        },
        "processes": processes,
        "toolHashes": tool_hashes(),
        "cache": "Existing disk caches retained; fresh process per sample",
        "gpuExclusivity": "Not enforced; no applications are stopped",
        "workload": workload,
    }


def _collect_frame_metrics(frame: dict) -> dict:
    return profile.profile_frame(frame)


def _face_kind_map(frame: dict) -> dict[tuple[int, int], int]:
    entries = frame.get("shadow", {}).get("lights") or frame.get("shadow", {}).get("entries") or []
    result: dict[tuple[int, int], int] = {}
    for index, entry in enumerate(entries):
        face_count = entry.get("faceCount", 0)
        kind = entry.get("kind", 0)
        for face in range(face_count):
            result[(index, face)] = kind
    return result


def summarize_diagnostic_work(case: dict, start_frame: int) -> dict:
    """Summarize joint ARC + propagated-mapping counters and deterministic invariants."""
    kind_names = {0: "directional", 1: "spot", 2: "point"}
    joint_counter_names = (
        "projectionReceivers",
        "projectionRays",
        "projectionAtlasLoads",
        *ARC_WORK_COUNTERS,
        *MAPPING_WORK_COUNTERS,
    )
    totals = {name: 0 for name in joint_counter_names}
    by_light_type = {k: {name: 0 for name in joint_counter_names} for k in kind_names.values()}
    per_frame_joint: dict[int, dict[str, int]] = {}
    stable_work_frames: list[dict] = []
    build_frames: list[dict] = []
    stats_prefix_frames: list[dict] = []
    stats_filter_frames: dict[int, dict[str, int]] = {}

    for raw in case["frames"]:
        frame_idx = raw["frame"]
        if frame_idx < start_frame:
            continue
        shadow = raw.get("shadow", {})
        stats_totals = shadow.get("totals")
        if not isinstance(stats_totals, list) or len(stats_totals) < 32:
            raise ValueError(f"Frame {frame_idx}: missing 32-word shadow statistics totals")
        # Slots 0..29 cover Mark/Allocator/Build/Raster/Receiver counts and must match across ARC arms;
        # slots 30 (filterSamples) and 31 (filterCoarseSamples) depend on traced ray count.
        stats_prefix_frames.append({"frame": frame_idx, "stats0to29": list(stats_totals[:30])})
        stats_filter_frames[frame_idx] = {
            "filterSamples": int(stats_totals[30]),
            "filterCoarseSamples": int(stats_totals[31]),
        }

        gpu_work = shadow.get("gpuWork", {})
        if not gpu_work.get("enabled"):
            raise ValueError(f"Frame {frame_idx}: missing enabled gpuWork diagnostics")
        version = gpu_work["version"]
        work_counters = profile.WORK_COUNTERS_BY_VERSION[version]
        faces = gpu_work["faces"]
        kinds = _face_kind_map(raw)
        frame_joint = {name: 0 for name in joint_counter_names}
        frame_stable = {}
        for face_entry in faces:
            key = (face_entry["lightIndex"], face_entry["face"])
            light_kind = kind_names.get(kinds.get(key, 0), "directional")
            values = face_entry["counters"]
            if isinstance(values, dict):
                if set(values) != set(work_counters):
                    raise ValueError(f"Frame {frame_idx}: gpuWork counter keys mismatch")
                cmap = {k: int(v) for k, v in values.items()}
            elif isinstance(values, list):
                if len(values) != len(work_counters):
                    raise ValueError(f"Frame {frame_idx}: gpuWork counter length mismatch")
                cmap = {k: int(v) for k, v in zip(work_counters, values)}
            else:
                raise ValueError(f"Frame {frame_idx}: unsupported gpuWork counters type {type(values).__name__}")
            for name in joint_counter_names:
                val = int(cmap.get(name, 0))
                totals[name] += val
                by_light_type[light_kind][name] += val
                frame_joint[name] += val
            stable = {
                name: int(val)
                for name, val in cmap.items()
                if name not in RAY_DEPENDENT_WORK_COUNTERS and name not in UNSTABLE_WORK_COUNTERS
            }
            frame_stable[f"{key[0]}:{key[1]}"] = stable
        per_frame_joint[frame_idx] = frame_joint
        stable_work_frames.append({"frame": frame_idx, "faces": frame_stable})

        build_diag = shadow.get("gpuBuildDiagnostics") or shadow.get("exactBuildDiagnostics") or {}
        if not build_diag.get("enabled"):
            raise ValueError(f"Frame {frame_idx}: missing enabled gpuBuildDiagnostics")
        build_faces = []
        for f in build_diag["faces"]:
            bc = f["counters"]
            if isinstance(bc, dict):
                counters_norm = {k: int(v) for k, v in bc.items()}
            elif isinstance(bc, list):
                counters_norm = [int(v) for v in bc]
            else:
                raise ValueError(f"Frame {frame_idx}: unsupported gpuBuildDiagnostics counters type {type(bc).__name__}")
            build_faces.append({"lightIndex": f["lightIndex"], "face": f["face"], "counters": counters_norm})
        build_frames.append({
            "frame": frame_idx,
            "version": build_diag["version"],
            "faces": build_faces,
        })

    post_warmup_frames = [per_frame_joint[f] for f in sorted(per_frame_joint) if f >= WARMUP_FRAMES]
    post_warmup_medians = {
        name: float(statistics.median(row[name] for row in post_warmup_frames))
        for name in joint_counter_names
    } if post_warmup_frames else {}

    return {
        "frameCount": len(per_frame_joint),
        "totals": totals,
        "byLightType": by_light_type,
        "postWarmupMedians": post_warmup_medians,
        "perFrame": per_frame_joint,
        "statsPrefixFrames": stats_prefix_frames,
        "statsFilterFrames": stats_filter_frames,
        "stableWorkFrames": stable_work_frames,
        "buildFrames": build_frames,
    }


def _top_k_indices(flat_diff, k: int = TOP_DIFF_LOCATIONS):
    import numpy as np
    nz = np.flatnonzero(flat_diff > 0)
    if nz.size == 0:
        return np.empty(0, dtype=np.int64)
    vals = flat_diff[nz]
    if nz.size > k:
        part = np.argpartition(-vals, k - 1)[:k]
        candidates = nz[part]
    else:
        candidates = nz
    # Deterministic tie-breaking by ascending flat index after descending abs diff.
    order = sorted(candidates.tolist(), key=lambda idx: (-float(flat_diff[idx]), idx))
    return np.array(order[:k], dtype=np.int64)


def compare_u8_layers(arr_a, arr_b) -> dict:
    import numpy as np
    if arr_a.shape != arr_b.shape or arr_a.dtype != np.uint8 or arr_b.dtype != np.uint8:
        raise ValueError(f"U8 array mismatch: A={arr_a.shape}/{arr_a.dtype}, B={arr_b.shape}/{arr_b.dtype}")
    layers, height, width = arr_a.shape
    diff = np.abs(arr_a.astype(np.int16) - arr_b.astype(np.int16))
    nonzero_mask = diff > 0
    diff_pixels = int(nonzero_mask.sum())
    total_pixels = int(arr_a.size)
    max_diff = int(diff.max()) if total_pixels else 0
    mean_changed = float(diff[nonzero_mask].mean()) if diff_pixels else 0.0
    rms_norm = float(math.sqrt(float(np.mean((diff.astype(np.float64) / 255.0) ** 2)))) if total_pixels else 0.0

    per_layer = []
    for layer in range(layers):
        ldiff = diff[layer]
        lnz = int((ldiff > 0).sum())
        per_layer.append({
            "layer": layer,
            "diffPixels": lnz,
            "diffFraction": float(lnz / (height * width)) if height * width else 0.0,
            "maxAbsDiffU8": int(ldiff.max()) if ldiff.size else 0,
        })

    if diff_pixels:
        any_layer_mask = nonzero_mask.any(axis=0)
        ys, xs = np.nonzero(any_layer_mask)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    else:
        bbox = None

    top_locs = []
    flat = diff.ravel()
    for idx in _top_k_indices(flat, TOP_DIFF_LOCATIONS):
        layer = int(idx // (height * width))
        rem = int(idx % (height * width))
        y = int(rem // width)
        x = int(rem % width)
        top_locs.append({
            "layer": layer,
            "x": x,
            "y": y,
            "ref": int(arr_a[layer, y, x]),
            "prod": int(arr_b[layer, y, x]),
            "absDiffU8": int(diff[layer, y, x]),
        })

    return {
        "layers": layers,
        "width": width,
        "height": height,
        "totalPixels": total_pixels,
        "diffPixels": diff_pixels,
        "diffFraction": float(diff_pixels / total_pixels) if total_pixels else 0.0,
        "maxAbsDiffU8": max_diff,
        "maxAbsDiffNorm": float(max_diff / 255.0),
        "meanAbsDiffOverChangedU8": mean_changed,
        "rmsDiffNorm": rms_norm,
        "bbox": bbox,
        "perLayer": per_layer,
        "topLocations": top_locs,
    }


def compare_hdr_rgba(arr_a, arr_b) -> dict:
    import numpy as np
    if arr_a.shape != arr_b.shape or arr_a.ndim != 3 or arr_a.shape[2] != 4:
        raise ValueError(f"HDR array mismatch: A={arr_a.shape}, B={arr_b.shape}")
    a32 = arr_a.astype(np.float32, copy=False)
    b32 = arr_b.astype(np.float32, copy=False)
    if not (np.isfinite(a32).all() and np.isfinite(b32).all()):
        raise ValueError("Nonfinite component found in linear HDR capture")
    height, width, _ = a32.shape
    rgb_diff = np.abs(a32[:, :, :3] - b32[:, :, :3])
    pix_max = rgb_diff.max(axis=2)
    luma_a = 0.2126 * a32[:, :, 0] + 0.7152 * a32[:, :, 1] + 0.0722 * a32[:, :, 2]
    luma_b = 0.2126 * b32[:, :, 0] + 0.7152 * b32[:, :, 1] + 0.0722 * b32[:, :, 2]
    luma_diff = np.abs(luma_a - luma_b)

    nonzero_mask = pix_max > 0.0
    diff_pixels = int(nonzero_mask.sum())
    total_pixels = int(height * width)
    max_abs = float(pix_max.max()) if total_pixels else 0.0
    max_luma = float(luma_diff.max()) if total_pixels else 0.0
    mean_changed = float(pix_max[nonzero_mask].mean()) if diff_pixels else 0.0
    rms = float(math.sqrt(float(np.mean(rgb_diff.astype(np.float64) ** 2)))) if total_pixels else 0.0

    if diff_pixels:
        ys, xs = np.nonzero(nonzero_mask)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    else:
        bbox = None

    top_locs = []
    flat = pix_max.ravel()
    for idx in _top_k_indices(flat, TOP_DIFF_LOCATIONS):
        y = int(idx // width)
        x = int(idx % width)
        top_locs.append({
            "x": x,
            "y": y,
            "maxAbsDiff": float(pix_max[y, x]),
            "lumaAbsDiff": float(luma_diff[y, x]),
            "refRGB": [float(a32[y, x, c]) for c in range(3)],
            "prodRGB": [float(b32[y, x, c]) for c in range(3)],
        })

    return {
        "width": width,
        "height": height,
        "totalPixels": total_pixels,
        "diffPixels": diff_pixels,
        "diffFraction": float(diff_pixels / total_pixels) if total_pixels else 0.0,
        "maxAbsDiff": max_abs,
        "maxLumaDiff": max_luma,
        "meanAbsDiffOverChanged": mean_changed,
        "rmsDiff": rms,
        "bbox": bbox,
        "topLocations": top_locs,
    }


def compare_png_rgba(arr_a, arr_b) -> dict:
    import numpy as np
    if arr_a.shape != arr_b.shape or arr_a.ndim != 3 or arr_a.shape[2] < 3:
        raise ValueError(f"PNG array mismatch: A={arr_a.shape}, B={arr_b.shape}")
    height, width, _ = arr_a.shape
    rgb_diff = np.abs(arr_a[:, :, :3].astype(np.int16) - arr_b[:, :, :3].astype(np.int16))
    pix_max = rgb_diff.max(axis=2)
    nonzero_mask = pix_max > 0
    diff_pixels = int(nonzero_mask.sum())
    total_pixels = int(height * width)
    max_diff = int(pix_max.max()) if total_pixels else 0
    mean_changed = float(pix_max[nonzero_mask].mean()) if diff_pixels else 0.0
    rms_norm = float(math.sqrt(float(np.mean((rgb_diff.astype(np.float64) / 255.0) ** 2)))) if total_pixels else 0.0

    if diff_pixels:
        ys, xs = np.nonzero(nonzero_mask)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    else:
        bbox = None

    top_locs = []
    flat = pix_max.ravel()
    for idx in _top_k_indices(flat, TOP_DIFF_LOCATIONS):
        y = int(idx // width)
        x = int(idx % width)
        top_locs.append({
            "x": x,
            "y": y,
            "maxAbsDiffU8": int(pix_max[y, x]),
            "refRGB": [int(arr_a[y, x, c]) for c in range(3)],
            "prodRGB": [int(arr_b[y, x, c]) for c in range(3)],
        })

    return {
        "width": width,
        "height": height,
        "totalPixels": total_pixels,
        "diffPixels": diff_pixels,
        "diffFraction": float(diff_pixels / total_pixels) if total_pixels else 0.0,
        "maxAbsDiffU8": max_diff,
        "meanAbsDiffOverChangedU8": mean_changed,
        "rmsDiffNorm": rms_norm,
        "bbox": bbox,
        "topLocations": top_locs,
    }


def _load_raw_image(run_dir: Path, meta: dict):
    import numpy as np
    raw_path = run_dir / meta["file"]
    data = raw_path.read_bytes()
    if len(data) != meta["byteLength"]:
        raise ValueError(f"Raw image byte length mismatch for {raw_path}")
    fmt = meta["format"]
    layers = int(meta["layerCount"])
    height = int(meta["height"])
    width = int(meta["width"])
    if fmt == "R8Unorm":
        return np.frombuffer(data, dtype=np.uint8).reshape((layers, height, width))
    if fmt == "RGBA16Sfloat":
        return np.frombuffer(data, dtype="<f2").reshape((layers, height, width, 4))[0]
    if fmt == "RGBA32Sfloat":
        return np.frombuffer(data, dtype="<f4").reshape((layers, height, width, 4))[0]
    if fmt == "D32Sfloat":
        return np.frombuffer(data, dtype="<f4").reshape((layers, height, width))
    raise ValueError(f"Unsupported raw image format: {fmt}")


def _load_png_rgba(png_path: Path):
    import numpy as np
    from PIL import Image
    with Image.open(png_path) as img:
        return np.asarray(img.convert("RGBA"), dtype=np.uint8)


def compare_capture_inventory(run_dir_a: Path, case_a: dict, run_dir_b: Path, case_b: dict) -> dict:
    captures_a = {c["frame"]: c for c in case_a.get("captures", [])}
    captures_b = {c["frame"]: c for c in case_b.get("captures", [])}
    if tuple(sorted(captures_a)) != CAPTURE_FRAMES or tuple(sorted(captures_b)) != CAPTURE_FRAMES:
        raise ValueError(f"Expected captures at {list(CAPTURE_FRAMES)}")

    per_frame = []
    for frame in CAPTURE_FRAMES:
        ca, cb = captures_a[frame], captures_b[frame]
        if ca["depthSha256"] != cb["depthSha256"]:
            raise ValueError(f"Frame {frame}: VBuffer.depth differs between ARC-off and ARC-on!")
        raw_a, raw_b = ca.get("rawImages", {}), cb.get("rawImages", {})
        if raw_a.get("VBuffer.visibility", {}).get("rawSha256") != raw_b.get("VBuffer.visibility", {}).get("rawSha256"):
            raise ValueError(f"Frame {frame}: VBuffer.visibility differs between ARC-off and ARC-on!")

        shadow_a = _load_raw_image(run_dir_a, raw_a["Shadows.shadows"])
        shadow_b = _load_raw_image(run_dir_b, raw_b["Shadows.shadows"])
        shadow_diff = compare_u8_layers(shadow_a, shadow_b)

        hdr_key = ca["linearHDR"]["output"]
        hdr_a = _load_raw_image(run_dir_a, raw_a[hdr_key])
        hdr_b = _load_raw_image(run_dir_b, raw_b[hdr_key])
        hdr_diff = compare_hdr_rgba(hdr_a, hdr_b)

        png_a = _load_png_rgba(run_dir_a / ca["file"])
        png_b = _load_png_rgba(run_dir_b / cb["file"])
        png_diff = compare_png_rgba(png_a, png_b)

        per_frame.append({
            "frame": frame,
            "depthExactMatch": True,
            "visibilityExactMatch": True,
            "shadow": shadow_diff,
            "linearHDR": hdr_diff,
            "png": png_diff,
        })

    worst_shadow = max(per_frame, key=lambda row: (row["shadow"]["maxAbsDiffU8"], row["shadow"]["diffPixels"]))
    worst_hdr = max(per_frame, key=lambda row: (row["linearHDR"]["maxAbsDiff"], row["linearHDR"]["diffPixels"]))
    worst_png = max(per_frame, key=lambda row: (row["png"]["maxAbsDiffU8"], row["png"]["diffPixels"]))

    return {
        "captureFrames": list(CAPTURE_FRAMES),
        "allDepthExactMatch": True,
        "allVisibilityExactMatch": True,
        "frame16": per_frame[0],
        "frame63": per_frame[-1],
        "worst": {
            "shadow": {
                "frame": worst_shadow["frame"],
                "diffPixels": worst_shadow["shadow"]["diffPixels"],
                "diffFraction": worst_shadow["shadow"]["diffFraction"],
                "maxAbsDiffU8": worst_shadow["shadow"]["maxAbsDiffU8"],
                "maxAbsDiffNorm": worst_shadow["shadow"]["maxAbsDiffNorm"],
                "bbox": worst_shadow["shadow"]["bbox"],
                "topLocations": worst_shadow["shadow"]["topLocations"][:5],
            },
            "linearHDR": {
                "frame": worst_hdr["frame"],
                "diffPixels": worst_hdr["linearHDR"]["diffPixels"],
                "diffFraction": worst_hdr["linearHDR"]["diffFraction"],
                "maxAbsDiff": worst_hdr["linearHDR"]["maxAbsDiff"],
                "maxLumaDiff": worst_hdr["linearHDR"]["maxLumaDiff"],
                "bbox": worst_hdr["linearHDR"]["bbox"],
                "topLocations": worst_hdr["linearHDR"]["topLocations"][:5],
            },
            "png": {
                "frame": worst_png["frame"],
                "diffPixels": worst_png["png"]["diffPixels"],
                "diffFraction": worst_png["png"]["diffFraction"],
                "maxAbsDiffU8": worst_png["png"]["maxAbsDiffU8"],
                "bbox": worst_png["png"]["bbox"],
                "topLocations": worst_png["png"]["topLocations"][:5],
            },
        },
        "perFrame": per_frame,
    }


def _safe_reduction(ref_val: float, prod_val: float) -> float | None:
    if ref_val <= 0:
        return None
    return float((ref_val - prod_val) / ref_val)


def verify_diagnostic_pair(payload_a: dict, payload_b: dict, ray_count: int) -> dict:
    wa, wb = payload_a["work"], payload_b["work"]
    if wa["statsPrefixFrames"] != wb["statsPrefixFrames"]:
        raise ValueError("Shadow statistics slots 0..29 differ between ARC-off and ARC-on!")
    if wa["buildFrames"] != wb["buildFrames"]:
        raise ValueError("Exact build diagnostics differ between ARC-off and ARC-on!")
    if wa["stableWorkFrames"] != wb["stableWorkFrames"]:
        raise ValueError("Non-ray GPU work counters or projectionReceivers differ between ARC-off and ARC-on!")

    ta, tb = wa["totals"], wb["totals"]
    for counter in ARC_WORK_COUNTERS:
        if ta[counter] != 0:
            raise ValueError(f"Arm A (ARC-off) unexpectedly recorded nonzero {counter}={ta[counter]}")

    # Mathematical conservation law: every receiver traces either push.rayCount rays (Arm A)
    # or tracedRays + savedRays == push.rayCount (Arm B).
    for frame in sorted(wa["perFrame"]):
        fa, fb = wa["perFrame"][frame], wb["perFrame"][frame]
        if fb["projectionRays"] + fb["projectionAdaptiveSavedRays"] != fa["projectionRays"]:
            raise ValueError(
                f"Frame {frame}: ray conservation violated: "
                f"B.rays({fb['projectionRays']}) + B.saved({fb['projectionAdaptiveSavedRays']}) "
                f"!= A.rays({fa['projectionRays']})"
            )

    if tb["projectionAdaptiveLitReceivers"] <= 0:
        raise ValueError("Arm B (ARC-on) recorded zero projectionAdaptiveLitReceivers")
    if ray_count == 2:
        if tb["projectionAdaptiveUmbraReceivers"] != 0:
            raise ValueError(f"2-ray ARC must record 0 umbra exits; got {tb['projectionAdaptiveUmbraReceivers']}")
        if tb["projectionAdaptiveSavedRays"] != tb["projectionAdaptiveLitReceivers"]:
            raise ValueError("2-ray ARC must satisfy savedRays == litReceivers")
    elif ray_count > 2:
        if tb["projectionAdaptiveUmbraReceivers"] <= 0:
            raise ValueError(f"{ray_count}-ray ARC recorded zero projectionAdaptiveUmbraReceivers")
        if tb["projectionAdaptiveSavedRays"] <= tb["projectionAdaptiveLitReceivers"]:
            raise ValueError(f"{ray_count}-ray ARC savedRays did not exceed litReceivers")

    if ta["projectionMappingLoads"] <= 0 or tb["projectionMappingLoads"] <= 0:
        raise ValueError("Joint ARC + propagated-mapping diagnostic expected projectionMappingLoads > 0 in both arms")
    if ta["projectionMappingSlowPaths"] < 0 or tb["projectionMappingSlowPaths"] < 0:
        raise ValueError("Invalid negative projectionMappingSlowPaths count")

    images = compare_capture_inventory(payload_a["runDir"], payload_a["case"], payload_b["runDir"], payload_b["case"])
    frame16_a, frame16_b = wa["perFrame"][16], wb["perFrame"][16]
    frame63_a, frame63_b = wa["perFrame"][63], wb["perFrame"][63]
    filter_samples_a = sum(row["filterSamples"] for row in wa["statsFilterFrames"].values())
    filter_samples_b = sum(row["filterSamples"] for row in wb["statsFilterFrames"].values())

    return {
        "rayCount": ray_count,
        "framesEvaluated": wa["frameCount"],
        "stats0to29ExactMatch": True,
        "buildDiagnosticsExactMatch": True,
        "nonRayWorkCountersExactMatch": True,
        "rayConservationExact": True,
        "jointCounters": {
            "referenceArcOff": {
                "totals": ta,
                "postWarmupMedians": wa["postWarmupMedians"],
                "byLightType": wa["byLightType"],
                "frame16": frame16_a,
                "frame63": frame63_a,
                "filterSamplesTotal": filter_samples_a,
            },
            "productionArcOn": {
                "totals": tb,
                "postWarmupMedians": wb["postWarmupMedians"],
                "byLightType": wb["byLightType"],
                "frame16": frame16_b,
                "frame63": frame63_b,
                "filterSamplesTotal": filter_samples_b,
            },
            "derivedReductions": {
                "rayReductionFraction": _safe_reduction(ta["projectionRays"], tb["projectionRays"]),
                "savedRaysOverReferenceRays": _safe_reduction(
                    ta["projectionRays"], ta["projectionRays"] - tb["projectionAdaptiveSavedRays"]
                ),
                "mappingLoadReductionFraction": _safe_reduction(
                    ta["projectionMappingLoads"], tb["projectionMappingLoads"]
                ),
                "atlasLoadReductionFraction": _safe_reduction(
                    ta["projectionAtlasLoads"], tb["projectionAtlasLoads"]
                ),
                "filterSamplesReductionFraction": _safe_reduction(filter_samples_a, filter_samples_b),
                "litEarlyExitRate": float(tb["projectionAdaptiveLitReceivers"] / tb["projectionReceivers"])
                if tb["projectionReceivers"] else 0.0,
                "umbraEarlyExitRate": float(tb["projectionAdaptiveUmbraReceivers"] / tb["projectionReceivers"])
                if tb["projectionReceivers"] else 0.0,
            },
        },
        "imageDiffs": images,
    }


def run(args: argparse.Namespace) -> Path:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan = prepare_plan(args)
    acceptance.save(output / "Plan.json", plan)

    receipts = []
    manifest = Path(plan["input"]["cases"])
    for item in plan["processes"]:
        arm = item["arm"]
        exe = Path(plan["binaries"][arm]["exe"])
        pkg_dir = output / item["package"]
        started = optimization.utc()
        receipt = {**item, "started": started, "exeSHA256": plan["binaries"][arm]["sha256"]}
        try:
            acceptance.run(
                SimpleNamespace(
                    cases=manifest,
                    exe=exe,
                    output=pkg_dir,
                    runs=1,
                    timeout=args.timeout,
                )
            )
            receipt["ended"] = optimization.utc()
            receipt["status"] = "passed"
            receipt["manifestSHA256"] = acceptance.digest(pkg_dir / "Manifest.json")
        except Exception as error:
            receipt["ended"] = optimization.utc()
            receipt["status"] = "failed"
            receipt["error"] = str(error)
            receipts.append(receipt)
            acceptance.save(output / "Processes.json", receipts)
            raise
        receipts.append(receipt)
        acceptance.save(output / "Processes.json", receipts)

    acceptance.save(
        output / "Manifest.json",
        {
            str(p.relative_to(output)): acceptance.digest(p)
            for p in sorted(output.rglob("*"))
            if p.is_file() and p.name != "Manifest.json"
        },
    )
    print(output)
    return output


def verify_source(source: Path, *, expected_phase: str | None = None) -> dict:
    source = source.resolve()
    manifest = acceptance.read(source / "Manifest.json")
    actual = {
        str(p.relative_to(source)): acceptance.digest(p)
        for p in sorted(source.rglob("*"))
        if p.is_file() and p.name != "Manifest.json"
    }
    if manifest != actual:
        raise ValueError(f"Package manifest mismatch in {source}")

    plan = acceptance.read(source / "Plan.json")
    receipts = acceptance.read(source / "Processes.json")
    if plan.get("protocol") != PROTOCOL:
        raise ValueError(f"Unexpected protocol: {plan.get('protocol')}")
    phase = plan["phase"]
    if expected_phase is not None and phase != expected_phase:
        raise ValueError(f"Expected phase {expected_phase}, got {phase}")
    workload_name = plan["workloadName"]
    mode = "diagnostic" if phase == "diagnostic" else "timing"

    expected = schedule(phase, plan["blocks"])
    if plan["processes"] != expected or len(receipts) != len(expected):
        raise ValueError("Incomplete or altered process schedule")
    ref_sha = plan["binaries"]["A"]["sha256"]
    prod_sha = plan["binaries"]["B"]["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", ref_sha) or not re.fullmatch(r"[0-9a-f]{64}", prod_sha) or ref_sha == prod_sha:
        raise ValueError("Reference and production binaries must carry distinct valid SHA-256 hashes")

    rows = []
    arm_sources = None
    arm_binaries: dict[str, dict[str, str]] = {}
    arm_shaders: dict[str, dict] = {}
    planned_workload = plan["workload"]
    workload_seen = None
    canonical_streams = None
    previous_end = None
    diagnostic_payloads: dict[str, dict] = {}

    for item, receipt in zip(expected, receipts):
        if any(receipt.get(k) != v for k, v in item.items()) or receipt.get("status") != "passed":
            raise ValueError("Failed, reordered, or replaced process receipt")
        started = datetime.datetime.fromisoformat(receipt["started"])
        ended = datetime.datetime.fromisoformat(receipt["ended"])
        if started.tzinfo is None or ended.tzinfo is None or ended < started or (previous_end and started < previous_end):
            raise ValueError("Invalid or overlapping serialized process timestamps")
        previous_end = ended

        pkg = source / item["package"]
        if acceptance.digest(pkg / "Manifest.json") != receipt["manifestSHA256"]:
            raise ValueError("Child package changed after process receipt")
        spec, captures = acceptance.verify_package(pkg)
        integrity = acceptance.read(pkg / "Integrity.json")
        children = acceptance.read(pkg / "Processes.json")
        if len(captures) != 1 or integrity["requestedRuns"] != 1 or integrity["completedRuns"] != 1 or len(children) != 1:
            raise ValueError("Expected exactly one completed process per child package")
        if children[0].get("timedOut"):
            raise ValueError("Timed-out child package cannot be verified")

        path, data = captures[0]
        if data["mode"] != mode:
            raise ValueError("Child capture mode disagrees with plan")
        case = data["cases"][0]
        ident = acceptance.read(pkg / "Identity.json")
        planned_input = plan["input"]
        if ident["inputs"].get(planned_input["cases"]) != planned_input["casesSHA256"]:
            raise ValueError("Child package cases manifest differs from plan")
        if ident["inputs"].get(planned_input["graph"]) != planned_input["graphSHA256"]:
            raise ValueError("Child package graph differs from plan")
        if not ident["sources"] or any(not re.fullmatch(r"[0-9a-f]{64}", v) for v in ident["sources"].values()):
            raise ValueError("Missing or malformed source hashes")
        if arm_sources is not None and ident["sources"] != arm_sources:
            raise ValueError("Source hashes drifted across processes in batch")
        arm_sources = ident["sources"]

        arm = item["arm"]
        expected_exe_sha = plan["binaries"][arm]["sha256"]
        if expected_exe_sha not in ident["binaries"].values():
            raise ValueError(f"Arm {arm} child package did not execute planned binary {expected_exe_sha[:12]}")
        if arm in arm_binaries and ident["binaries"] != arm_binaries[arm]:
            raise ValueError(f"Arm {arm} binary set drifted across processes")
        arm_binaries[arm] = ident["binaries"]

        current_workload = validate_case(spec, case["resolvedGraph"], phase, workload_name)
        if current_workload != planned_workload or (workload_seen is not None and current_workload != workload_seen):
            raise ValueError("Resolved workload differs from planned workload")
        workload_seen = current_workload

        streams = [
            optimization.stream_signature(f, mode, bool(f.get("streaming")) and f["frame"] >= COMPARISON_START_FRAME)
            for f in case["frames"]
        ]
        post_cut_streams = [s for s in streams if s["frame"] >= COMPARISON_START_FRAME]
        if canonical_streams is not None and post_cut_streams != canonical_streams:
            raise ValueError("Canonical streaming input drift between processes/arms")
        canonical_streams = post_cut_streams

        log_text = (path.parent / "Process.log").read_text(encoding="utf-8", errors="replace")
        shaders = parse_arc_shaders(log_text, arm)
        if arm in arm_shaders and shaders != arm_shaders[arm]:
            raise ValueError(f"Arm {arm} shader identity drifted across processes")
        arm_shaders[arm] = shaders

        frame_metrics = [_collect_frame_metrics(f) for f in case["frames"]]
        valid = [m for m in frame_metrics if not m["warmup"]]
        medians = {
            metric: float(statistics.median(m[metric] for m in valid))
            for metric in STAGE_METRICS
        }
        rows.append({
            "index": item["index"],
            "block": item["block"],
            "arm": arm,
            "package": item["package"],
            "faceCount": valid[0]["faceCount"],
            "projectionMode": valid[0]["projectionMode"],
            "metrics": medians,
        })

        if phase == "diagnostic":
            diagnostic_payloads[arm] = {
                "runDir": path.parent,
                "case": case,
                "work": summarize_diagnostic_work(case, COMPARISON_START_FRAME),
            }

    shader_audit = verify_arm_shader_audit(arm_shaders["A"], arm_shaders["B"])
    face_counts = {r["faceCount"] for r in rows}
    if len(face_counts) != 1:
        raise ValueError(f"Admitted face count drifted across processes: {sorted(face_counts)}")

    diagnostic_summary = None
    if phase == "diagnostic":
        diagnostic_summary = verify_diagnostic_pair(
            diagnostic_payloads["A"],
            diagnostic_payloads["B"],
            int(plan["smrtRayCount"]),
        )

    return {
        "protocol": PROTOCOL,
        "source": str(source),
        "phase": phase,
        "workloadName": workload_name,
        "smrtRayCount": int(plan["smrtRayCount"]),
        "smrtSamplesPerRay": int(plan["smrtSamplesPerRay"]),
        "blocks": plan["blocks"],
        "plan": plan,
        "shaderAudit": shader_audit,
        "processes": rows,
        "diagnostic": diagnostic_summary,
    }


def compute_abba_summary(verified: dict) -> dict:
    blocks = verified["blocks"]
    if blocks < MIN_ABBA_BLOCKS:
        return {"blocks": blocks, "metrics": {}, "ac5Gate": {}}

    ordered = sorted(verified["processes"], key=lambda r: r["index"])
    wrapped = [
        {
            "arm": r["arm"],
            "result": {
                "timings": {metric: {"median": r["metrics"][metric]} for metric in STAGE_METRICS}
            },
        }
        for r in ordered
    ]

    metrics_out = {}
    for metric in STAGE_METRICS:
        bg = experiment.block_gain(wrapped, metric)
        a_medians = [r["metrics"][metric] for r in ordered if r["arm"] == "A"]
        b_medians = [r["metrics"][metric] for r in ordered if r["arm"] == "B"]
        ref_med = float(statistics.median(a_medians))
        prod_med = float(statistics.median(b_medians))
        metrics_out[metric] = {
            "referenceMedianMs": ref_med,
            "productionMedianMs": prod_med,
            "deltaMs": prod_med - ref_med,
            "blockGains": [float(v) for v in bg["values"]],
            "logRatios": [float(v) for v in bg["logRatios"]],
            "gainEstimate": float(bg["estimate"]),
            "ci95Low": float(bg["lower95"]),
            "ci95High": float(bg["upper95"]),
        }

    proj = metrics_out["projectionMs"]
    graph = metrics_out["graphMs"]
    ac5_gate = {
        "projectionGainEstimate": proj["gainEstimate"],
        "projectionLower95": proj["ci95Low"],
        "projectionGainMeets1Pct": bool(proj["gainEstimate"] >= POLICY["minimumProjectionGainForUnconditional"]),
        "projectionLower95Meets1Pct": bool(proj["ci95Low"] >= POLICY["minimumProjectionGainForUnconditional"]),
        "graphLower95": graph["ci95Low"],
        "passesGraphRegressionFloor": bool(graph["ci95Low"] >= -POLICY["maximumGraphRegression"]),
    }
    return {"blocks": blocks, "metrics": metrics_out, "ac5Gate": ac5_gate}


def _fmt_us(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms * 1000.0:.2f}"


def _fmt_pct(frac: float | None) -> str:
    return "n/a" if frac is None else f"{frac * 100.0:+.2f}%"


def report(args: argparse.Namespace) -> Path:
    source = args.source.resolve()
    output = args.output.resolve()
    if output == source or source in output.parents:
        raise ValueError("Report output must be outside the sealed source directory")
    main = verify_source(source)
    diag = verify_source(args.diagnostic.resolve(), expected_phase="diagnostic") if args.diagnostic else (
        main if main["phase"] == "diagnostic" else None
    )
    if diag and diag is not main:
        if diag["workloadName"] != main["workloadName"]:
            raise ValueError("Diagnostic and timing packages have different workloads")
        if diag["plan"]["binaries"]["A"]["sha256"] != main["plan"]["binaries"]["A"]["sha256"]:
            raise ValueError("Diagnostic and timing Arm A binary SHA-256 mismatch")
        if diag["plan"]["binaries"]["B"]["sha256"] != main["plan"]["binaries"]["B"]["sha256"]:
            raise ValueError("Diagnostic and timing Arm B binary SHA-256 mismatch")

    abba = compute_abba_summary(main)
    output.mkdir(parents=True, exist_ok=False)

    summary = {
        "protocol": PROTOCOL,
        "workloadName": main["workloadName"],
        "smrtRayCount": main["smrtRayCount"],
        "smrtSamplesPerRay": main["smrtSamplesPerRay"],
        "phase": main["phase"],
        "faceCount": main["processes"][0]["faceCount"],
        "projectionMode": main["processes"][0]["projectionMode"],
        "binaries": main["plan"]["binaries"],
        "shaderAudit": main["shaderAudit"],
        "diagnostic": diag["diagnostic"] if diag else None,
        "abba": abba,
    }
    acceptance.save(output / "Summary.json", summary)

    lines = [
        f"# VSM Adaptive Ray Count (ARC) Verification — {main['workloadName']} ({main['smrtRayCount']}x{main['smrtSamplesPerRay']})",
        "",
        f"- **Protocol**: `{PROTOCOL}` (zero retired properties; propagated mapping active in both arms)",
        f"- **Arm A (Ref, ARC-off)**: `{main['plan']['binaries']['A']['sha256'][:16]}...` (`adaptiveRayCount=false`)",
        f"- **Arm B (Prod, ARC-on)**: `{main['plan']['binaries']['B']['sha256'][:16]}...` (`adaptiveRayCount=true`)",
        f"- **Admitted faces**: `{main['processes'][0]['faceCount']}` (`{main['processes'][0]['projectionMode']}`)",
        f"- **Shader audit**: projection SPIR-V differs (`{', '.join(main['shaderAudit']['changedProjectionEntries'])}`); "
        f"non-projection SPIR-V 100% identical (`{', '.join(main['shaderAudit']['identicalNonProjectionEntries'])}`).",
        "",
    ]

    if diag and diag["diagnostic"]:
        d = diag["diagnostic"]
        jc = d["jointCounters"]
        ref_t = jc["referenceArcOff"]["totals"]
        prod_t = jc["productionArcOn"]["totals"]
        red = jc["derivedReductions"]
        img = d["imageDiffs"]
        lines.extend([
            "## Joint ARC + Propagated Mapping Counters (48 Canonical Frames `16..63`)",
            "",
            "- Exact ray conservation (`B.projectionRays + B.projectionAdaptiveSavedRays == A.projectionRays`): **PASS**",
            "- `stats32[0..29]`, 60 `exactBuildDiagnostics`, non-ray GPU work counters, and `projectionReceivers`: **100% exact match**",
            "",
            "| Counter | Unit | Arm A (ARC-off) | Arm B (ARC-on) | Reduction / Rate |",
            "| --- | --- | ---: | ---: | ---: |",
            f"| `projectionReceivers` | receiver evals | `{ref_t['projectionReceivers']}` | `{prod_t['projectionReceivers']}` | `0.00%` |",
            f"| `projectionAdaptiveLitReceivers` | receiver evals | `{ref_t['projectionAdaptiveLitReceivers']}` | `{prod_t['projectionAdaptiveLitReceivers']}` | `{red['litEarlyExitRate'] * 100.0:.2f}%` of evals |",
            f"| `projectionAdaptiveUmbraReceivers` | receiver evals | `{ref_t['projectionAdaptiveUmbraReceivers']}` | `{prod_t['projectionAdaptiveUmbraReceivers']}` | `{red['umbraEarlyExitRate'] * 100.0:.2f}%` of evals |",
            f"| `projectionRays` | traced rays | `{ref_t['projectionRays']}` | `{prod_t['projectionRays']}` | `{_fmt_pct(red['rayReductionFraction'])}` |",
            f"| `projectionAdaptiveSavedRays` | saved rays | `{ref_t['projectionAdaptiveSavedRays']}` | `{prod_t['projectionAdaptiveSavedRays']}` | exact conservation |",
            f"| `projectionMappingLoads` | lookup queries | `{ref_t['projectionMappingLoads']}` | `{prod_t['projectionMappingLoads']}` | `{_fmt_pct(red['mappingLoadReductionFraction'])}` |",
            f"| `projectionPageTableLoads` | lookup queries | `{ref_t['projectionPageTableLoads']}` | `{prod_t['projectionPageTableLoads']}` | — |",
            f"| `projectionMappedAncestors` | fine ancestor hits | `{ref_t['projectionMappedAncestors']}` | `{prod_t['projectionMappedAncestors']}` | — |",
            f"| `projectionMappingSlowPaths` | fallback queries | `{ref_t['projectionMappingSlowPaths']}` | `{prod_t['projectionMappingSlowPaths']}` | — |",
            f"| `projectionAtlasLoads` | atlas depth loads | `{ref_t['projectionAtlasLoads']}` | `{prod_t['projectionAtlasLoads']}` | `{_fmt_pct(red['atlasLoadReductionFraction'])}` |",
            "",
            "## Image Diff Inventory (ARC-on vs ARC-off across 12 Captured Frames)",
            "",
            "- `VBuffer.depth` (`D32Sfloat`) and `VBuffer.visibility` (`R32Uint`): **100% byte-identical (`0` diff pixels)**.",
            "",
            "| Output | Slice | Diff Pixels | % Pixels | Max Abs Diff | BBox `[x0,y0,x1,y1]` |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ])
        for label, row in (("Frame 16 (raw single-frame)", img["frame16"]), ("Frame 63 (temporal converged)", img["frame63"])):
            sh = row["shadow"]
            hd = row["linearHDR"]
            pn = row["png"]
            lines.append(
                f"| `Shadows.shadows` (R8) | {label} | `{sh['diffPixels']}` / `{sh['totalPixels']}` | "
                f"`{sh['diffFraction'] * 100.0:.4f}%` | `{sh['maxAbsDiffU8']}` / 255 (`{sh['maxAbsDiffNorm']:.4f}`) | `{sh['bbox']}` |"
            )
            lines.append(
                f"| `Deferred.color` (HDR) | {label} | `{hd['diffPixels']}` / `{hd['totalPixels']}` | "
                f"`{hd['diffFraction'] * 100.0:.4f}%` | `{hd['maxAbsDiff']:.6f}` (luma `{hd['maxLumaDiff']:.6f}`) | `{hd['bbox']}` |"
            )
            lines.append(
                f"| `FinalBlit.color` (PNG) | {label} | `{pn['diffPixels']}` / `{pn['totalPixels']}` | "
                f"`{pn['diffFraction'] * 100.0:.4f}%` | `{pn['maxAbsDiffU8']}` / 255 | `{pn['bbox']}` |"
            )
        wsh = img["worst"]["shadow"]
        whd = img["worst"]["linearHDR"]
        wpn = img["worst"]["png"]
        lines.extend([
            f"| `Shadows.shadows` (R8) | Worst (`f{wsh['frame']}`) | `{wsh['diffPixels']}` | `{wsh['diffFraction'] * 100.0:.4f}%` | `{wsh['maxAbsDiffU8']}` / 255 (`{wsh['maxAbsDiffNorm']:.4f}`) | `{wsh['bbox']}` |",
            f"| `Deferred.color` (HDR) | Worst (`f{whd['frame']}`) | `{whd['diffPixels']}` | `{whd['diffFraction'] * 100.0:.4f}%` | `{whd['maxAbsDiff']:.6f}` (luma `{whd['maxLumaDiff']:.6f}`) | `{whd['bbox']}` |",
            f"| `FinalBlit.color` (PNG) | Worst (`f{wpn['frame']}`) | `{wpn['diffPixels']}` | `{wpn['diffFraction'] * 100.0:.4f}%` | `{wpn['maxAbsDiffU8']}` / 255 | `{wpn['bbox']}` |",
            "",
        ])

    if abba["metrics"]:
        lines.extend([
            f"## Ordinary ABBA Timing ({abba['blocks']} independent blocks, {abba['blocks'] * 4} processes)",
            "",
            "| Metric | Arm A ARC-off (µs) | Arm B ARC-on (µs) | Delta (µs) | Gain (B vs A) | 95% CI |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for metric, m in abba["metrics"].items():
            ci = f"[{_fmt_pct(m.get('ci95Low'))}, {_fmt_pct(m.get('ci95High'))}]" if "ci95Low" in m else "n/a"
            lines.append(
                f"| `{metric}` | {_fmt_us(m['referenceMedianMs'])} | {_fmt_us(m['productionMedianMs'])} | "
                f"{_fmt_us(m['deltaMs'])} | {_fmt_pct(m.get('gainEstimate'))} | {ci} |"
            )
        gate = abba["ac5Gate"]
        lines.extend([
            "",
            f"- **AC 5 Projection >= +1% check**: estimate `{_fmt_pct(gate['projectionGainEstimate'])}` "
            f"(95% CI lower `{_fmt_pct(gate['projectionLower95'])}`, meets 1% estimate: `{gate['projectionGainMeets1Pct']}`, "
            f"graph floor >= -2%: `{gate['passesGraphRegressionFloor']}`).",
            "",
        ])

    (output / "Report.md").write_text("\n".join(lines), encoding="utf-8")
    print(output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-cases")
    p_prep.add_argument("--output", type=Path, required=True)
    p_prep.add_argument("--workloads", nargs="+", choices=list(WORKLOADS), default=list(WORKLOADS))
    p_prep.add_argument("--blocks", type=int, default=DEFAULT_TIMING_BLOCKS)
    p_prep.set_defaults(func=prepare_cases)

    p_run = sub.add_parser("run")
    p_run.add_argument("--phase", choices=["diagnostic", "timing"], required=True)
    p_run.add_argument("--workload", choices=list(WORKLOADS), required=True)
    p_run.add_argument("--cases-dir", type=Path, required=True)
    p_run.add_argument("--reference-exe", type=Path, required=True)
    p_run.add_argument("--production-exe", type=Path, required=True)
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--blocks", type=int, default=DEFAULT_TIMING_BLOCKS)
    p_run.add_argument("--timeout", type=int, default=600)
    p_run.set_defaults(func=run)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("source", type=Path)
    p_rep.add_argument("output", type=Path)
    p_rep.add_argument("--diagnostic", type=Path)
    p_rep.set_defaults(func=report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
