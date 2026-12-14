"""No-override two-binary reference-vs-production VSM propagated-mapping verification and ABBA runner.

Usage:
  python -B Tools/Perf/VirtualShadowMapPropagatedMapping.py prepare-cases --output DIR
      [--scenes Sponza Mixed] [--blocks 3]
  python -B Tools/Perf/VirtualShadowMapPropagatedMapping.py run
      --phase diagnostic|timing|attribution --scene Sponza|Mixed --cases-dir DIR
      --reference-exe REF_EXE --production-exe PROD_EXE --output NEW_DIR [--blocks 3]
  python -B Tools/Perf/VirtualShadowMapPropagatedMapping.py report SOURCE NEW_REPORT
      [--diagnostic DIAGNOSTIC_SOURCE] [--attribution ATTRIBUTION_SOURCE]

Neither arm sets retired VSM graph properties (`propagatedMapping`,
`benchmarkPropagatedMapping`, `directionalProjection`, `benchmarkDirectionalProjection`).
Arm A is an identified reference binary with propagated mapping disabled;
Arm B is the identified production binary with unconditional propagated mapping.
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
import VirtualShadowMapBuildAttribution as build_attribution
import VirtualShadowMapGPUProfile as profile
import VirtualShadowMapOptimization as optimization


PROTOCOL = "virtual-shadow-map-propagated-mapping-v1"
BUDGET_PROTOCOL = "virtual-shadow-map-propagated-mapping-budget-v1"
ARMS = ("A", "B")
BLOCK = ("A", "B", "B", "A")
SCENES = {"Sponza": "Sponza", "Mixed": "LookDev"}
CAPTURE_FRAMES = (16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 63)
DIAGNOSTIC_FRAMES = 64
TIMING_FRAMES = 96
WARMUP_FRAMES = 32
COMPARISON_START_FRAME = 16
MIN_ABBA_BLOCKS = 2
DEFAULT_TIMING_BLOCKS = 3
DEFAULT_ATTRIBUTION_BLOCKS = 2
PRIMARY_METRICS = ("projectionMs", "buildMs", "shadowsMs", "graphMs")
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
ATTRIBUTION_METRICS = (
    "directMs",
    "finalizeSyncMs",
    "finalizeMs",
    "finalizePublishMs",
    "propagateMappingsMs",
    "buildMs",
    "projectionMs",
    "shadowsMs",
    "graphMs",
)
MAPPING_WORK_COUNTERS = (
    "projectionPageTableLoads",
    "projectionMappingLoads",
    "projectionMappedAncestors",
    "projectionMappingSlowPaths",
)
UNSTABLE_WORK_COUNTERS = frozenset(("markPageRequests", "markReceiverMaskAtomicOrs"))
MAPPING_SHADER_RE = re.compile(
    r"\[VSMMappingShader\]\s+entry=(\S+)\s+propagatedMapping=(true|false)\s+spirvSHA256=([0-9a-f]{64})"
)
POLICY = {
    "primaryMetric": "projectionMs",
    "maximumGraphRegression": 0.02,
    "confidence": 0.95,
    "statisticalUnit": "independent four-process ABBA block",
    "statistic": "ABBA log ratios via ExperimentRunner.block_gain",
    "minimumBlocks": MIN_ABBA_BLOCKS,
    "captureFrameCount": len(CAPTURE_FRAMES),
    "scopeContract": (
        "Pass-interval Projection, Build (including nested VSM propagate mappings), "
        "Shadows, and RenderGraph GPU spans only; never whole-frame presentation FPS."
    ),
}


def schedule(phase: str, blocks: int) -> list[dict]:
    if phase == "diagnostic":
        order = ARMS
    elif phase in ("timing", "attribution"):
        if type(blocks) is not int or blocks < MIN_ABBA_BLOCKS:
            raise ValueError(f"{phase} requires at least {MIN_ABBA_BLOCKS} independent ABBA blocks")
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
        Path(build_attribution.__file__).resolve(),
        Path(profile.__file__).resolve(),
        Path(optimization.__file__).resolve(),
        Path(experiment.__file__).resolve(),
    )
    return {str(path.relative_to(acceptance.ROOT)): acceptance.digest(path) for path in files}


PROJECTION_MAPPING_ENTRIES = frozenset(("vsmProjectMain", "vsmProjectOnePassMain"))


def parse_mapping_shaders(log_text: str, arm: str) -> dict[str, dict[str, object]]:
    expected = arm == "B"
    found: dict[str, set[str]] = {}
    for entry, flag_text, sha in MAPPING_SHADER_RE.findall(log_text):
        flag = flag_text == "true"
        if flag is not expected:
            raise ValueError(
                f"Arm {arm}: [VSMMappingShader] entry={entry} reported propagatedMapping={flag_text}, expected {str(expected).lower()}"
            )
        found.setdefault(entry, set()).add(sha)
    if not found:
        raise ValueError(f"Arm {arm}: missing [VSMMappingShader] runtime identity log entry")
    if not PROJECTION_MAPPING_ENTRIES.intersection(found):
        raise ValueError(f"Arm {arm}: missing projection [VSMMappingShader] entry ({sorted(PROJECTION_MAPPING_ENTRIES)})")
    return {
        entry: {"propagatedMapping": expected, "spirvSHA256s": sorted(shas)}
        for entry, shas in sorted(found.items())
    }


def validate_no_override_case(spec: dict, graph: dict, phase: str) -> dict:
    mode = "diagnostic" if phase == "diagnostic" else "timing"
    if spec.get("mode") != mode or len(spec.get("cases", [])) != 1:
        raise ValueError(f"{phase}: expected single-case {mode} manifest")
    bitset.reject_retired_properties(graph)
    case = spec["cases"][0]
    overrides = case.get("shadowProperties", {})
    if not isinstance(overrides, dict):
        raise ValueError("shadowProperties must be an object")
    retired_overrides = bitset.RETIRED_PROPERTIES.intersection(overrides)
    if retired_overrides:
        raise ValueError(f"Retired VSM properties in shadowProperties: {', '.join(sorted(retired_overrides))}")
    if overrides.get("benchmarkProjectionStatistics", False) is not False:
        raise ValueError("benchmarkProjectionStatistics must be false for propagated-mapping verification")

    frames = case.get("frames", spec.get("frames"))
    warmup = case.get("warmupFrames", spec.get("warmupFrames"))
    expected_frames = DIAGNOSTIC_FRAMES if phase == "diagnostic" else TIMING_FRAMES
    if frames != expected_frames or warmup != WARMUP_FRAMES:
        raise ValueError(
            f"{phase}: expected frames={expected_frames}, warmupFrames={WARMUP_FRAMES}, got {frames}/{warmup}"
        )
    if optimization.comparison_start(spec) != COMPARISON_START_FRAME:
        raise ValueError(f"{phase}: expected canonical comparison/start frame {COMPARISON_START_FRAME}")
    if case.get("comparisonFrames"):
        raise ValueError("comparisonFrames must be empty so extra renders do not alter temporal history")

    shadows = [node for node in graph.get("nodes", []) if node.get("name") == "Shadows"]
    if len(shadows) != 1 or shadows[0].get("type") != "VirtualShadowMapLightsPass":
        raise ValueError("Expected exactly one Shadows VirtualShadowMapLightsPass node")
    graph_props = shadows[0].get("properties", {})
    if graph_props.get("benchmarkProjectionStatistics", False) is not False:
        raise ValueError("benchmarkProjectionStatistics must be false on Shadows node")
    gpu_profile = overrides.get("benchmarkGPUProfile", graph_props.get("benchmarkGPUProfile", False))
    build_substages = overrides.get("benchmarkBuildSubstages", graph_props.get("benchmarkBuildSubstages", False))
    gpu_work = overrides.get("benchmarkGPUWork", graph_props.get("benchmarkGPUWork", False))
    if gpu_profile is not True:
        raise ValueError(f"{phase}: benchmarkGPUProfile must be true")
    if graph_props.get("benchmarkCPUProfile", False) is not False:
        raise ValueError(f"{phase}: benchmarkCPUProfile must be false")

    if phase == "diagnostic":
        captures = tuple(case.get("captureFrames", ()))
        if len(captures) < len(CAPTURE_FRAMES) or captures != CAPTURE_FRAMES:
            raise ValueError(f"diagnostic: captureFrames must be exactly {list(CAPTURE_FRAMES)}")
        if not spec.get("validation", True) or not case.get("synchronizationValidation", False):
            raise ValueError("diagnostic: validation and synchronizationValidation must be true")
        if gpu_work is not True and not case.get("shadowWorkDiagnostics", False):
            raise ValueError("diagnostic: benchmarkGPUWork/shadowWorkDiagnostics must be true")
        if build_substages is not True:
            raise ValueError("diagnostic: benchmarkBuildSubstages must be true for Build propagation attribution")
    else:
        if case.get("captureFrames"):
            raise ValueError(f"{phase}: ordinary timing/attribution must disable captureFrames")
        if spec.get("validation", False) or case.get("validation", False) or case.get("synchronizationValidation", False):
            raise ValueError(f"{phase}: validation and synchronizationValidation must be false")
        if gpu_work is not False or case.get("shadowWorkDiagnostics", False):
            raise ValueError(f"{phase}: benchmarkGPUWork/shadowWorkDiagnostics must be false")
        expected_substages = phase == "attribution"
        if build_substages is not expected_substages:
            raise ValueError(f"{phase}: benchmarkBuildSubstages must be {expected_substages}")

    merged_graph = copy.deepcopy(graph)
    for node in merged_graph.get("nodes", []):
        node.setdefault("properties", {})
    if overrides:
        merged_shadows = next(node for node in merged_graph["nodes"] if node.get("name") == "Shadows")
        merged_shadows["properties"].update(overrides)
    normalized = optimization.normalized_workload(spec, merged_graph, "Both")
    return bitset.declared_output_workload(normalized)


def build_budget(scenes: tuple[str, ...], timing_blocks: int = DEFAULT_TIMING_BLOCKS,
                 attribution_blocks: int = DEFAULT_ATTRIBUTION_BLOCKS, created: str | None = None) -> dict:
    if not scenes or any(scene not in SCENES for scene in scenes):
        raise ValueError(f"Unsupported scene list: {scenes}; expected subset of {tuple(SCENES)}")
    if timing_blocks < MIN_ABBA_BLOCKS or attribution_blocks < MIN_ABBA_BLOCKS:
        raise ValueError(f"ABBA timing and attribution each require >= {MIN_ABBA_BLOCKS} independent blocks")
    return {
        "protocol": BUDGET_PROTOCOL,
        "created": created or optimization.utc(),
        "scenes": list(scenes),
        "policy": copy.deepcopy(POLICY),
        "diagnostic": {
            "frames": DIAGNOSTIC_FRAMES,
            "warmupFrames": WARMUP_FRAMES,
            "comparisonStartFrame": COMPARISON_START_FRAME,
            "captureFrames": list(CAPTURE_FRAMES),
            "processesPerScene": 2,
        },
        "timing": {
            "blocks": timing_blocks,
            "processesPerScene": timing_blocks * 4,
            "frames": TIMING_FRAMES,
            "warmupFrames": WARMUP_FRAMES,
            "comparisonStartFrame": COMPARISON_START_FRAME,
        },
        "attribution": {
            "blocks": attribution_blocks,
            "processesPerScene": attribution_blocks * 4,
            "frames": TIMING_FRAMES,
            "warmupFrames": WARMUP_FRAMES,
            "comparisonStartFrame": COMPARISON_START_FRAME,
            "benchmarkBuildSubstages": True,
        },
    }


def prepare_cases(args: argparse.Namespace) -> Path:
    scenes = tuple(args.scenes or tuple(SCENES))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    timing_blocks = args.blocks
    attribution_blocks = args.attribution_blocks
    budget = build_budget(scenes, timing_blocks=timing_blocks, attribution_blocks=attribution_blocks)
    acceptance.save(output / "Budget.json", budget)

    inputs = output / "inputs"
    prepare_acceptance.prepare(
        SimpleNamespace(
            output=inputs,
            frames=TIMING_FRAMES,
            mode="timing",
            case=[SCENES[s] for s in scenes],
            motion=0,
            core_only=True,
        )
    )
    manifests: dict[str, dict[str, str]] = {}
    for scene in scenes:
        source_name = SCENES[scene]
        base_case = acceptance.read(inputs / f"{source_name}Cases.json")["cases"][0]
        graph_path = inputs / base_case["graph"]
        graph = acceptance.read(graph_path)
        bitset.reject_retired_properties(graph)
        base_case["comparisonStartFrame"] = COMPARISON_START_FRAME
        base_case["freezeStreamingFrame"] = COMPARISON_START_FRAME
        base_case["events"] = [
            {"frame": COMPARISON_START_FRAME, "cameraCut": True, "forceShadowRedraw": True},
            {"frame": COMPARISON_START_FRAME + 1, "forceShadowRedraw": False},
        ]
        if scene == "Mixed":
            # Retain the authored Sun, Moon, point, and spot lights from OpenPbrVSMQuality.
            base_case.pop("lighting", None)
            base_case.pop("environment", None)
        base_case.update(id=scene, temporalJitter=False)
        manifests[scene] = {}
        for phase in ("diagnostic", "timing", "attribution"):
            is_diag = phase == "diagnostic"
            is_attr = phase == "attribution"
            phase_graph = copy.deepcopy(graph)
            shadows_node = next(node for node in phase_graph["nodes"] if node.get("name") == "Shadows")
            shadows_node["properties"].update(
                {
                    "benchmarkGPUProfile": True,
                    "benchmarkCPUProfile": False,
                    "benchmarkGPUWork": is_diag,
                    "benchmarkBuildSubstages": is_diag or is_attr,
                    "unifiedMark": False,
                    "distantLightSinglePage": False,
                }
            )
            bitset.reject_retired_properties(phase_graph)
            phase_graph_name = f"{scene}-{phase}-graph.json"
            acceptance.save(inputs / phase_graph_name, phase_graph)

            case = copy.deepcopy(base_case)
            case["graph"] = phase_graph_name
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
            validate_no_override_case(spec, phase_graph, phase)
            manifest_path = inputs / f"{scene}-{phase}.json"
            acceptance.save(manifest_path, spec)
            manifests[scene][phase] = str(manifest_path.relative_to(output))
    acceptance.save(output / "Catalog.json", {"protocol": PROTOCOL, "manifests": manifests})
    print(output)
    return output


def prepare_plan(args: argparse.Namespace) -> dict:
    cases_dir = args.cases_dir.resolve()
    manifest = cases_dir / "inputs" / f"{args.scene}-{args.phase}.json"
    if not manifest.is_file():
        manifest = cases_dir / f"{args.scene}-{args.phase}.json"
    spec = acceptance.read(manifest)
    graph_path = (manifest.parent / spec["cases"][0]["graph"]).resolve()
    graph = acceptance.read(graph_path)
    workload = validate_no_override_case(spec, graph, args.phase)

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
        "scene": args.scene,
        "mode": "diagnostic" if args.phase == "diagnostic" else "timing",
        "created": optimization.utc(),
        "policy": copy.deepcopy(POLICY),
        "blocks": blocks,
        "timeoutSeconds": args.timeout,
        "runsPerPackage": 1,
        "comparisonStartFrame": COMPARISON_START_FRAME,
        "binaries": {
            "A": {"role": "reference", "exe": str(ref_exe), "sha256": ref_sha},
            "B": {"role": "production", "exe": str(prod_exe), "sha256": prod_sha},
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


def _face_kind_map(frame: dict) -> dict[tuple[int, int], int]:
    """Map (lightIndex, face) -> light kind (0=directional, 1=spot, 2=point)."""
    entries = frame.get("shadow", {}).get("lights") or frame.get("shadow", {}).get("entries") or []
    result: dict[tuple[int, int], int] = {}
    for index, entry in enumerate(entries):
        face_count = entry.get("faceCount", 0)
        kind = entry.get("kind", 0)
        for face in range(face_count):
            result[(index, face)] = kind
    return result


def summarize_diagnostic_work(case: dict, start_frame: int) -> dict:
    stable_frames = []
    mapping_totals = {name: 0 for name in MAPPING_WORK_COUNTERS}
    mode_totals = {
        "directionalMappingLoads": 0,
        "directionalMode2Ancestors": 0,
        "spotMappingLoads": 0,
        "spotMode3Ancestors": 0,
        "pointMappingLoads": 0,
        "pointMode3Ancestors": 0,
        "localMappingLoads": 0,
        "localMode3Ancestors": 0,
    }
    build_frames = []
    for raw in case["frames"]:
        if raw["frame"] < start_frame:
            continue
        gpu_work = raw.get("shadow", {}).get("gpuWork", {})
        if not gpu_work.get("enabled"):
            raise ValueError(f"Frame {raw['frame']}: missing enabled gpuWork diagnostics")
        version = gpu_work["version"]
        work_counters = profile.WORK_COUNTERS_BY_VERSION[version]
        faces = gpu_work["faces"]
        if {f["lightIndex"] * 6 + f["face"] for f in faces} != set(range(len(raw["shadow"]["statistics"]))):
            raise ValueError(f"Frame {raw['frame']}: gpuWork faces do not match legacy statistics slots")
        kinds = _face_kind_map(raw)
        frame_faces = []
        for face in sorted(faces, key=lambda item: (item["lightIndex"], item["face"])):
            counters = face["counters"]
            for name in MAPPING_WORK_COUNTERS:
                mapping_totals[name] += counters[name]
            key = (face["lightIndex"], face["face"])
            kind = kinds.get(key)
            if kind is None:
                # Fallback when lights list is omitted: celestial slots 0/1 are directional, 2+ are local.
                kind = 0 if face["lightIndex"] < 2 else 1
            loads = counters["projectionMappingLoads"]
            ancestors = counters["projectionMappedAncestors"]
            if kind == 0:
                mode_totals["directionalMappingLoads"] += loads
                mode_totals["directionalMode2Ancestors"] += ancestors
            elif kind == 1:
                mode_totals["spotMappingLoads"] += loads
                mode_totals["spotMode3Ancestors"] += ancestors
                mode_totals["localMappingLoads"] += loads
                mode_totals["localMode3Ancestors"] += ancestors
            elif kind == 2:
                mode_totals["pointMappingLoads"] += loads
                mode_totals["pointMode3Ancestors"] += ancestors
                mode_totals["localMappingLoads"] += loads
                mode_totals["localMode3Ancestors"] += ancestors
            frame_faces.append(
                {
                    "lightIndex": face["lightIndex"],
                    "face": face["face"],
                    "counters": {
                        name: counters[name]
                        for name in work_counters
                        if name not in UNSTABLE_WORK_COUNTERS and name not in MAPPING_WORK_COUNTERS
                    },
                }
            )
        stable_frames.append({"frame": raw["frame"], "faces": frame_faces})
        gpu_build = raw.get("shadow", {}).get("gpuBuildDiagnostics", {})
        if not gpu_build.get("enabled") or gpu_build.get("version", 0) < 3:
            raise ValueError(f"Frame {raw['frame']}: missing v3+ gpuBuildDiagnostics")
        build_frames.append({"frame": raw["frame"], "diagnostics": gpu_build})
    if mode_totals["directionalMode2Ancestors"] + mode_totals["localMode3Ancestors"] != mapping_totals["projectionMappedAncestors"]:
        raise ValueError("Per-mode ancestor breakdown failed to sum to projectionMappedAncestors")
    return {
        "stableWorkCounters": stable_frames,
        "exactBuildDiagnostics": build_frames,
        "mappingTotals": mapping_totals,
        "perModeTotals": mode_totals,
    }


def extract_propagate_mappings_ms(frame: dict) -> float | None:
    """Extract nested `VSM propagate mappings` span (child of `VSM build finalize` or `VSM build`)."""
    sections = next(node for node in frame["nodes"] if node["name"] == "Shadows")["sections"]
    if any(section["name"] == "VSM build finalize" for section in sections):
        return build_attribution.propagate_mappings_ms(frame)
    builds = {
        index: profile.duration(section.get("gpuMs"), "VSM build")
        for index, section in enumerate(sections)
        if section["name"] == "VSM build"
    }
    if not builds:
        return None
    per_parent: dict[int, float] = {}
    for section in sections:
        if section["name"] != "VSM propagate mappings":
            continue
        parent = section["parent"]
        if parent not in builds:
            continue
        if section.get("cpuOnly", False):
            raise ValueError("CPU-only VSM propagate mappings section cannot supply GPU timing")
        value = profile.duration(section.get("gpuMs"), "VSM propagate mappings")
        per_parent[parent] = per_parent.get(parent, 0.0) + value
    if not per_parent:
        return None
    for parent, total in per_parent.items():
        parent_ms = builds[parent]
        if total > parent_ms + max(1e-5, parent_ms * 1e-5):
            raise ValueError("VSM propagate mappings child exceeds its owning VSM build span")
    return sum(per_parent.values())


def _collect_frame_metrics(frame: dict, phase: str, arm: str) -> dict:
    base = profile.profile_frame(frame)
    propagate_ms = extract_propagate_mappings_ms(frame)
    if arm == "A" and propagate_ms is not None:
        raise ValueError(f"Arm A (reference) frame {frame['frame']} unexpectedly emitted VSM propagate mappings")
    if arm == "B" and (propagate_ms is None or propagate_ms < 0.0):
        raise ValueError(f"Arm B (production) frame {frame['frame']} missing VSM propagate mappings GPU scope")
    row = {**base, "propagateMappingsMs": propagate_ms}
    if phase in ("diagnostic", "attribution"):
        sub = profile.build_substage_frame(frame, required=True, allow_legacy=False)
        for key in ("directMs", "finalizeSyncMs", "finalizeMs", "finalizePublishMs"):
            row[key] = sub.get(key)
    return row


def verify_source(source: Path) -> dict:
    source = Path(source).resolve()
    manifest = acceptance.read(source / "Manifest.json")
    actual = {
        str(path.relative_to(source)): acceptance.digest(path)
        for path in sorted(source.rglob("*"))
        if path.is_file() and path.name != "Manifest.json"
    }
    if manifest != actual:
        raise ValueError("Propagated-mapping batch manifest mismatch")
    plan = acceptance.read(source / "Plan.json")
    receipts = acceptance.read(source / "Processes.json")
    if plan.get("protocol") != PROTOCOL:
        raise ValueError(f"Unexpected protocol: {plan.get('protocol')}")
    phase = plan["phase"]
    mode = "diagnostic" if phase == "diagnostic" else "timing"
    if plan.get("mode") != mode:
        raise ValueError("Plan mode disagrees with phase")
    expected = schedule(phase, plan["blocks"])
    if plan.get("processes") != expected or len(receipts) != len(expected):
        raise ValueError("Incomplete or altered process schedule")
    ref_sha = plan["binaries"]["A"]["sha256"]
    prod_sha = plan["binaries"]["B"]["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", ref_sha) or not re.fullmatch(r"[0-9a-f]{64}", prod_sha) or ref_sha == prod_sha:
        raise ValueError("Reference and production binaries must carry distinct valid SHA-256 hashes")

    rows = []
    arm_sources = None
    arm_binaries: dict[str, dict[str, str]] = {}
    arm_shaders: dict[str, dict[str, dict[str, str | bool]]] = {}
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

        current_workload = validate_no_override_case(spec, case["resolvedGraph"], phase)
        if current_workload != planned_workload or (workload_seen is not None and current_workload != workload_seen):
            raise ValueError("Resolved workload differs from planned no-override workload")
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
        shaders = parse_mapping_shaders(log_text, arm)
        if arm in arm_shaders and shaders != arm_shaders[arm]:
            raise ValueError(f"Arm {arm} mapping shader identity drifted across processes")
        arm_shaders[arm] = shaders

        frame_metrics = [_collect_frame_metrics(f, phase, arm) for f in case["frames"]]
        valid = [m for m in frame_metrics if not m["warmup"]]
        metric_keys = list(STAGE_METRICS)
        if arm == "B":
            metric_keys.append("propagateMappingsMs")
        if phase in ("diagnostic", "attribution"):
            metric_keys.extend(["directMs", "finalizeSyncMs", "finalizeMs", "finalizePublishMs"])
        medians = {
            key: profile.describe([m[key] for m in valid if m.get(key) is not None])["median"]
            for key in metric_keys
            if any(m.get(key) is not None for m in valid)
        }
        if arm == "A":
            medians["propagateMappingsMs"] = 0.0

        if phase == "diagnostic":
            base_sig = optimization.diagnostic_signature(case, spec["cases"][0], COMPARISON_START_FRAME)
            work_summary = summarize_diagnostic_work(case, COMPARISON_START_FRAME)
            diagnostic_payloads[arm] = {
                "signature": base_sig,
                "stableWorkCounters": work_summary["stableWorkCounters"],
                "exactBuildDiagnostics": work_summary["exactBuildDiagnostics"],
                "mappingTotals": work_summary["mappingTotals"],
                "perModeTotals": work_summary["perModeTotals"],
                "captureCount": len(case.get("captures", [])),
                "propagateMappingsMedianMs": medians.get("propagateMappingsMs"),
            }
        elif data.get("gpuWorkDiagnostics", False) or case.get("gpuWorkDiagnostics", False):
            raise ValueError(f"{phase}: gpuWorkDiagnostics must not be enabled in timing/attribution")

        rows.append(
            {
                **item,
                "started": receipt["started"],
                "ended": receipt["ended"],
                "capture": str(path),
                "manifestSHA256": receipt["manifestSHA256"],
                "postWarmupFrames": len(valid),
                "faceCount": valid[0]["faceCount"],
                "projectionMode": valid[0]["projectionMode"],
                "metrics": medians,
                "shaders": shaders,
            }
        )

    if set(arm_shaders) != set(ARMS):
        raise ValueError("Missing reference or production shader identity")
    common_proj = PROJECTION_MAPPING_ENTRIES.intersection(arm_shaders["A"]).intersection(arm_shaders["B"])
    if not common_proj:
        raise ValueError("Reference and production arms did not share any projection [VSMMappingShader] entry")
    for entry in sorted(common_proj):
        shas_a = set(arm_shaders["A"][entry]["spirvSHA256s"])
        shas_b = set(arm_shaders["B"][entry]["spirvSHA256s"])
        if shas_a & shas_b:
            raise ValueError(f"[VSMMappingShader] entry={entry} shares identical SPIR-V between A and B")
    if len({r["faceCount"] for r in rows}) != 1:
        raise ValueError("Admitted face count drifted across processes")

    diagnostic_summary = None
    if phase == "diagnostic":
        a_diag, b_diag = diagnostic_payloads["A"], diagnostic_payloads["B"]
        if a_diag["captureCount"] < len(CAPTURE_FRAMES) or b_diag["captureCount"] < len(CAPTURE_FRAMES):
            raise ValueError(f"Expected >= {len(CAPTURE_FRAMES)} diagnostic capture frames per arm")
        if a_diag["signature"] != b_diag["signature"]:
            raise ValueError("Reference vs Production mismatch in 12-frame PNG/HDR/depth/shadow or 32-word statistics")
        if a_diag["exactBuildDiagnostics"] != b_diag["exactBuildDiagnostics"]:
            raise ValueError("Reference vs Production mismatch in 60-counter Build diagnostics")
        if a_diag["stableWorkCounters"] != b_diag["stableWorkCounters"]:
            raise ValueError("Reference vs Production mismatch in non-mapping deterministic GPU work counters")
        if (
            a_diag["mappingTotals"]["projectionMappingLoads"] != 0
            or a_diag["mappingTotals"]["projectionMappedAncestors"] != 0
            or a_diag["mappingTotals"]["projectionMappingSlowPaths"] != 0
            or a_diag["mappingTotals"]["projectionPageTableLoads"] <= 0
        ):
            raise ValueError(f"Reference arm A did not execute raw page-table lookup: {a_diag['mappingTotals']}")
        if b_diag["mappingTotals"]["projectionMappingLoads"] <= 0:
            raise ValueError(f"Production arm B executed zero propagated mapping loads: {b_diag['mappingTotals']}")
        if b_diag["mappingTotals"]["projectionPageTableLoads"] >= a_diag["mappingTotals"]["projectionPageTableLoads"]:
            raise ValueError(
                "Production arm B did not reduce raw page-table loads relative to reference arm A: "
                f"A={a_diag['mappingTotals']} B={b_diag['mappingTotals']}"
            )
        if b_diag["mappingTotals"]["projectionMappedAncestors"] < 0 or b_diag["mappingTotals"]["projectionMappingSlowPaths"] < 0:
            raise ValueError(f"Production arm B recorded invalid propagated mapping totals: {b_diag['mappingTotals']}")
        diagnostic_summary = {
            "captureFrames": list(CAPTURE_FRAMES),
            "exactPNGLinearHDRDepthShadowAndStats32": True,
            "exactBuildDiagnostics": True,
            "exactNonMappingWorkCounters": True,
            "referenceMappingTotals": a_diag["mappingTotals"],
            "productionMappingTotals": b_diag["mappingTotals"],
            "productionPerModeTotals": b_diag["perModeTotals"],
            "productionPropagateMappingsMedianMs": b_diag["propagateMappingsMedianMs"],
        }

    return {
        "source": str(source),
        "protocol": PROTOCOL,
        "phase": phase,
        "scene": plan["scene"],
        "mode": mode,
        "plan": plan,
        "planSHA256": acceptance.digest(source / "Plan.json"),
        "processesSHA256": acceptance.digest(source / "Processes.json"),
        "processes": rows,
        "shaders": arm_shaders,
        "diagnostic": diagnostic_summary,
    }


def summarize_abba(verified: dict) -> dict:
    phase = verified["phase"]
    if phase == "diagnostic":
        return {"phase": "diagnostic", "metrics": {}}
    rows = verified["processes"]
    metrics = ATTRIBUTION_METRICS if phase == "attribution" else STAGE_METRICS
    result = {}
    for metric in metrics:
        a_vals = [r["metrics"][metric] for r in rows if r["arm"] == "A" and metric in r["metrics"]]
        b_vals = [r["metrics"][metric] for r in rows if r["arm"] == "B" and metric in r["metrics"]]
        if not a_vals or not b_vals:
            continue
        entry = {
            "referenceMedianMs": statistics.median(a_vals),
            "referenceMinMs": min(a_vals),
            "referenceMaxMs": max(a_vals),
            "productionMedianMs": statistics.median(b_vals),
            "productionMinMs": min(b_vals),
            "productionMaxMs": max(b_vals),
            "deltaMs": statistics.median(b_vals) - statistics.median(a_vals),
        }
        if all(v > 0.0 and math.isfinite(v) for v in a_vals + b_vals):
            exp_rows = [
                {"arm": r["arm"], "result": {"timings": {metric: {"median": r["metrics"][metric]}}}}
                for r in rows
            ]
            gain = experiment.block_gain(exp_rows, metric)
            entry.update(
                blocks=gain["blocks"],
                blockLogRatios=gain["logRatios"],
                blockGains=gain["values"],
                gainEstimate=gain["estimate"],
                ci95Low=gain["lower95"],
                ci95High=gain["upper95"],
            )
            if metric == "graphMs":
                entry["passesGraphRegressionFloor"] = gain["lower95"] >= -POLICY["maximumGraphRegression"]
        result[metric] = entry
    return {"phase": phase, "blocks": verified["plan"]["blocks"], "metrics": result}


def run(args: argparse.Namespace) -> Path:
    plan = prepare_plan(args)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    acceptance.save(output / "Plan.json", plan)
    manifest = Path(plan["input"]["cases"])
    receipts = []
    for item in plan["processes"]:
        arm = item["arm"]
        exe = Path(plan["binaries"][arm]["exe"])
        pkg_dir = output / item["package"]
        started = optimization.utc()
        status = "passed"
        error_text = None
        try:
            acceptance.run(
                SimpleNamespace(
                    exe=exe,
                    cases=manifest,
                    output=pkg_dir,
                    runs=1,
                    timeout=plan["timeoutSeconds"],
                )
            )
        except Exception as exc:  # pragma: no cover - runtime launch failure receipt
            status = "failed"
            error_text = str(exc)
        ended = optimization.utc()
        receipt = {
            **item,
            "started": started,
            "ended": ended,
            "status": status,
            "manifestSHA256": acceptance.digest(pkg_dir / "Manifest.json") if (pkg_dir / "Manifest.json").is_file() else None,
        }
        if error_text is not None:
            receipt["error"] = error_text
        receipts.append(receipt)
        acceptance.save(output / "Processes.json", receipts)
        if status != "passed":
            break
    acceptance.save(
        output / "Manifest.json",
        {
            str(path.relative_to(output)): acceptance.digest(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "Manifest.json"
        },
    )
    verify_source(output)
    print(output)
    return output


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:+.2f}%"


def _fmt_us(value_ms: float | None) -> str:
    return "n/a" if value_ms is None else f"{value_ms * 1000.0:.2f}"


def report(args: argparse.Namespace) -> Path:
    main = verify_source(args.source)
    diag = verify_source(args.diagnostic) if args.diagnostic else (main if main["phase"] == "diagnostic" else None)
    attr = verify_source(args.attribution) if args.attribution else (main if main["phase"] == "attribution" else None)
    if diag and diag["scene"] != main["scene"]:
        raise ValueError("Diagnostic package scene differs from main package")
    if attr and attr["scene"] != main["scene"]:
        raise ValueError("Attribution package scene differs from main package")

    abba = summarize_abba(main)
    attr_abba = summarize_abba(attr) if attr and attr["phase"] == "attribution" else None

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "protocol": PROTOCOL,
        "scene": main["scene"],
        "phase": main["phase"],
        "source": main["source"],
        "binaries": main["plan"]["binaries"],
        "shaders": main["shaders"],
        "diagnostic": diag["diagnostic"] if diag else None,
        "abba": abba,
        "attribution": attr_abba,
    }
    acceptance.save(output / "Summary.json", summary)

    lines = [
        f"# VSM Propagated Mapping Verification — {main['scene']} ({main['phase']})",
        "",
        f"- **Protocol**: `{PROTOCOL}` (no retired graph properties; `reject_retired_properties` verified)",
        f"- **Reference binary (Arm A)**: `{main['plan']['binaries']['A']['sha256'][:16]}...` (`propagatedMapping=false`)",
        f"- **Production binary (Arm B)**: `{main['plan']['binaries']['B']['sha256'][:16]}...` (`propagatedMapping=true`)",
        f"- **Admitted faces**: `{main['processes'][0]['faceCount']}` (`{main['processes'][0]['projectionMode']}`)",
        "",
    ]
    if diag and diag["diagnostic"]:
        d = diag["diagnostic"]
        pm = d["productionPerModeTotals"]
        lines.extend([
            "## Diagnostic Equivalence (12 Captured Frames)",
            "",
            f"- Capture frames: `{d['captureFrames']}`",
            "- PNG, linear HDR (`nonfiniteComponents=0`), depth, shadow, 32-word stats, 60 Build diagnostics, and non-mapping GPU work counters: **exact byte/count match**.",
            f"- Arm A raw page-table loads: `{d['referenceMappingTotals']['projectionPageTableLoads']}` (mapping loads `0`, mapped ancestors `0`)",
            f"- Arm B mapping loads: `{d['productionMappingTotals']['projectionMappingLoads']}`, raw page-table loads: `{d['productionMappingTotals']['projectionPageTableLoads']}`, slow paths: `{d['productionMappingTotals']['projectionMappingSlowPaths']}`",
            f"- Arm B per-mode fine-ancestor hits: directional mode-2 `{pm['directionalMode2Ancestors']}`, spot mode-3 `{pm['spotMode3Ancestors']}`, point mode-3 `{pm['pointMode3Ancestors']}` (total `{d['productionMappingTotals']['projectionMappedAncestors']}`)",
            f"- Arm B nested `VSM propagate mappings` median: `{_fmt_us(d['productionPropagateMappingsMedianMs'])} µs`",
            "",
        ])
    if abba["metrics"]:
        lines.extend([
            f"## ABBA Timing ({abba['blocks']} independent blocks, {abba['blocks'] * 4} processes)",
            "",
            "| Metric | Ref A (µs) | Prod B (µs) | Delta (µs) | Gain (B vs A) | 95% CI |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for metric, m in abba["metrics"].items():
            ci = f"[{_fmt_pct(m.get('ci95Low'))}, {_fmt_pct(m.get('ci95High'))}]" if "ci95Low" in m else "n/a"
            lines.append(
                f"| `{metric}` | {_fmt_us(m['referenceMedianMs'])} | {_fmt_us(m['productionMedianMs'])} | "
                f"{_fmt_us(m['deltaMs'])} | {_fmt_pct(m.get('gainEstimate'))} | {ci} |"
            )
        lines.append("")
    if attr_abba and attr_abba["metrics"]:
        lines.extend([
            f"## Build Cost Attribution ({attr_abba['blocks']} independent blocks, `benchmarkBuildSubstages=true`)",
            "",
            "| Substage | Ref A (µs) | Prod B (µs) | Delta (µs) |",
            "| --- | ---: | ---: | ---: |",
        ])
        for metric in ("directMs", "finalizeSyncMs", "finalizeMs", "finalizePublishMs", "propagateMappingsMs", "buildMs"):
            m = attr_abba["metrics"].get(metric)
            if m is None:
                continue
            lines.append(
                f"| `{metric}` | {_fmt_us(m['referenceMedianMs'])} | {_fmt_us(m['productionMedianMs'])} | {_fmt_us(m['deltaMs'])} |"
            )
        lines.append("")
    (output / "Report.md").write_text("\n".join(lines), encoding="utf-8")
    print(output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-cases")
    p_prep.add_argument("--output", type=Path, required=True)
    p_prep.add_argument("--scenes", nargs="+", choices=list(SCENES), default=list(SCENES))
    p_prep.add_argument("--blocks", type=int, default=DEFAULT_TIMING_BLOCKS)
    p_prep.add_argument("--attribution-blocks", type=int, default=DEFAULT_ATTRIBUTION_BLOCKS)
    p_prep.set_defaults(func=prepare_cases)

    p_run = sub.add_parser("run")
    p_run.add_argument("--phase", choices=["diagnostic", "timing", "attribution"], required=True)
    p_run.add_argument("--scene", choices=list(SCENES), required=True)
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
    p_rep.add_argument("--attribution", type=Path)
    p_rep.set_defaults(func=report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
