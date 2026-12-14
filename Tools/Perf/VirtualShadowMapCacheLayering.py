"""Controlled dynamic-caster VSM cacheLayering A/B harness with Cold/Warm and memory pairing.

Usage:
  python -B Tools/Perf/VirtualShadowMapCacheLayering.py prepare-cases --output NEW_DIR
      [--mover Calibration_Mesh] [--amplitude 0.25] [--period 64.0]
  python -B Tools/Perf/VirtualShadowMapCacheLayering.py run
      --phase diagnostic|discovery|confirmation --cases-dir DIR --exe EXE --output NEW_DIR
      --budget BUDGET_JSON [--diagnostic DIAG_DIR] [--reference DISC_DIR]
  python -B Tools/Perf/VirtualShadowMapCacheLayering.py verify SOURCE
      [--budget BUDGET_JSON] [--diagnostic DIAG_DIR] [--reference DISC_DIR]
  python -B Tools/Perf/VirtualShadowMapCacheLayering.py report SOURCE NEW_REPORT
      [--budget BUDGET_JSON] [--diagnostic DIAG_DIR] [--reference DISC_DIR]

Arm A runs cacheEnabled=true, cacheLayering=false (single-layer cache baseline).
Arm B runs cacheEnabled=true, cacheLayering=true (static base + dynamic composite layers).
All performance metrics are strictly pass-interval (shadowsMs, vbufferMs, deferredMs) and
RenderGraph (graphMs) GPU spans — never whole-frame presentation FPS.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import math
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

import ExperimentRunner as experiment
import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapOptimization as optimization


ROOT = acceptance.ROOT
PROTOCOL = "virtual-shadow-map-cache-layering-v1"
BUDGET_PROTOCOL = "virtual-shadow-map-cache-layering-budget-v1"
STOPPING_RULE = "stop_after_discovery_if_not_promising_no_extra_samples"
SWITCH = "cacheLayering"
ARMS = ("A", "B")
BLOCK = ("A", "B", "B", "A")
DEFAULT_TEMPLATE_GRAPH = ROOT / "Pipelines/Samples/virtual_shadow_map_p4.metallic_graph.json"
DEFAULT_SCENE = "Asset/LookDev/OpenPbrDefault/OpenPbrVSMQuality.metallic_scene.json"
DEFAULT_MOVER = "Calibration_Mesh"
DEFAULT_AMPLITUDE = 0.25
DEFAULT_PERIOD = 32.0
DEFAULT_PHASE_OFFSET = 0.13
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DIAGNOSTIC_FRAMES = 64
TIMING_FRAMES = 96
WARMUP_FRAMES = 32
DIAGNOSTIC_CAPTURE_FRAMES = [0, 1, 32, 63]
MIN_TIMING_BLOCKS = 3
WARM_SHADOWS_MIN_GAIN = 0.05
MAX_GRAPH_REGRESSION = 0.02
MAX_COLD_REGRESSION = 0.25
METRICS = ("shadowsMs", "graphMs", "vbufferMs", "deferredMs")
CACHE_DIAG_KEYS = (
    "layered",
    "reused",
    "staticCasters",
    "dynamicCasters",
    "staticDirtyFinePages",
    "staticDirtyCoarsePages",
    "compositeDirtyFinePages",
    "compositeDirtyCoarsePages",
    "staticDecodedTriangles",
    "dynamicDecodedTriangles",
    "staticOutputPrimitives",
    "dynamicOutputPrimitives",
    "restoredPages",
    "staticReusedFinePages",
    "rasterWorkAvailable",
)


def schedule(phase: str, blocks: int = MIN_TIMING_BLOCKS):
    if phase == "diagnostic":
        return [
            {"index": index, "block": None, "arm": arm, "package": f"process-{index + 1:02d}-{arm}"}
            for index, arm in enumerate(ARMS)
        ]
    if phase not in ("discovery", "confirmation"):
        raise ValueError(f"Unsupported phase: {phase}")
    if type(blocks) is not int or blocks < MIN_TIMING_BLOCKS or blocks > 10:
        raise ValueError(f"Timing phase requires integer blocks in [{MIN_TIMING_BLOCKS}, 10]")
    order = BLOCK * blocks
    return [
        {"index": index, "block": index // 4, "arm": arm, "package": f"process-{index + 1:02d}-{arm}"}
        for index, arm in enumerate(order)
    ]


def tool_hashes():
    return {
        str(Path(module.__file__).resolve()): acceptance.digest(module.__file__)
        for module in (sys.modules[__name__], acceptance, optimization, experiment)
    }


def _scene_mesh_triangle_counts(scene_rel: str, mover_name: str):
    scene_path = (ROOT / scene_rel).resolve()
    scene_doc = acceptance.read(scene_path)
    gltf_path = (scene_path.parent / scene_doc["source"]).resolve()
    gltf = acceptance.read(gltf_path)
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    accessors = gltf.get("accessors", [])
    mover_matches = [n for n in nodes if n.get("mesh") is not None and n.get("name") == mover_name]
    if len(mover_matches) != 1:
        raise ValueError(f"Expected exactly one mesh node named '{mover_name}' in {gltf_path}")
    mesh_tris = {}
    for idx, mesh in enumerate(meshes):
        total = 0
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                total += int(accessors[prim["indices"]]["count"]) // 3
            elif "POSITION" in prim.get("attributes", {}):
                total += int(accessors[prim["attributes"]["POSITION"]]["count"]) // 3
        mesh_tris[idx] = total
    dynamic_tris = 0
    static_tris = 0
    for node in nodes:
        if node.get("mesh") is None:
            continue
        tris = mesh_tris.get(node["mesh"], 0)
        if node.get("name") == mover_name:
            dynamic_tris += tris
        else:
            static_tris += tris
    if dynamic_tris <= 0 or static_tris <= 0:
        raise ValueError("Controlled dynamic workload requires both nonzero static and dynamic caster triangles")
    files = {scene_path, gltf_path}
    env_path = scene_doc.get("world", {}).get("environment", {}).get("path", "")
    if env_path:
        files.add((scene_path.parent / env_path).resolve())
    for group in ("buffers", "images"):
        for entry in gltf.get(group, []):
            uri = entry.get("uri", "")
            if uri and not uri.startswith("data:"):
                files.add((gltf_path.parent / uri).resolve())
    manifest = {str(p.relative_to(ROOT).as_posix()): acceptance.digest(p) for p in sorted(files) if p.is_file()}
    return {
        "scene": scene_rel,
        "moverNode": mover_name,
        "staticTriangles": static_tris,
        "dynamicTriangles": dynamic_tris,
        "staticTriangleShare": round(static_tris / (static_tris + dynamic_tris), 6),
        "assetHashes": manifest,
    }


def build_caster_motion_events(
    frames: int,
    mover_name: str = DEFAULT_MOVER,
    amplitude: float = DEFAULT_AMPLITUDE,
    period: float = DEFAULT_PERIOD,
):
    if type(frames) is not int or frames < 2:
        raise ValueError("frames must be an integer >= 2")
    if not isinstance(mover_name, str) or not mover_name.strip():
        raise ValueError("mover_name must be nonempty")
    if not math.isfinite(amplitude) or amplitude <= 0.0 or not math.isfinite(period) or period <= 0.0:
        raise ValueError("amplitude and period must be finite positive numbers")
    events = []
    prev_x = 0.0
    for frame in range(1, frames):
        x = round(amplitude * math.sin(2.0 * math.pi * frame / period + DEFAULT_PHASE_OFFSET), 6)
        if abs(x - prev_x) < 1e-4:
            raise ValueError(
                f"Motion trajectory stalled between frames {frame - 1} and {frame} (dx={x - prev_x}); "
                "adjust period/amplitude so every warm frame moves the dynamic caster"
            )
        prev_x = x
        events.append({
            "frame": frame,
            "casterTranslations": [{"name": mover_name, "translation": [x, 0.0, 0.0]}],
        })
    return events


def build_budget(
    *,
    mover_name: str = DEFAULT_MOVER,
    amplitude: float = DEFAULT_AMPLITUDE,
    period: float = DEFAULT_PERIOD,
    discovery_blocks: int = MIN_TIMING_BLOCKS,
    confirmation_blocks: int = MIN_TIMING_BLOCKS,
    diagnostic_frames: int = DIAGNOSTIC_FRAMES,
    timing_frames: int = TIMING_FRAMES,
    warmup_frames: int = WARMUP_FRAMES,
    created: str | None = None,
    scene_info: dict | None = None,
    cases_dir: Path | str | None = None,
    inputs: dict | None = None,
):
    if (type(discovery_blocks) is not int or discovery_blocks < MIN_TIMING_BLOCKS
            or type(confirmation_blocks) is not int or confirmation_blocks < MIN_TIMING_BLOCKS
            or type(diagnostic_frames) is not int or diagnostic_frames < 64
            or type(timing_frames) is not int or timing_frames < TIMING_FRAMES
            or type(warmup_frames) is not int or warmup_frames < WARMUP_FRAMES
            or warmup_frames >= diagnostic_frames or warmup_frames >= timing_frames):
        raise ValueError(
            "Fixed cacheLayering budget requires >=3 ABBA blocks, >=96 timing frames, "
            ">=64 diagnostic frames, and >=32 warmup frames"
        )
    budget = {
        "protocol": BUDGET_PROTOCOL,
        "created": created or optimization.utc(),
        "experiment": "cache-layering",
        "switch": SWITCH,
        "stoppingRule": STOPPING_RULE,
        "scopeContract": "Pass-interval Shadows/VBuffer/Deferred and RenderGraph GPU spans only; never whole-frame presentation FPS.",
        "memoryContract": (
            "Pairs steady-state and peak VSM atlas bytes (memory[0]=total, memory[7]=static subset) "
            "with Device::memoryBudget() live/peak allocations. VirtualShadowMapPhysicalPool::memoryUsage() "
            "sums all frame slots held by impl_->frames; under steady-state fixed budget no old-generation "
            "atlas exists, whereas under budget/mode transitions in-flight previous-generation atlases remain "
            "counted in both memory[0]/[7] and Device::memoryBudget().peakAllocationBytes until submission retirement."
        ),
        "workload": {
            "scene": DEFAULT_SCENE,
            "templateGraph": str(DEFAULT_TEMPLATE_GRAPH.relative_to(ROOT).as_posix()),
            "width": DEFAULT_WIDTH,
            "height": DEFAULT_HEIGHT,
            "moverNode": mover_name,
            "amplitude": amplitude,
            "period": period,
            "phaseOffset": DEFAULT_PHASE_OFFSET,
            "coldFrame": 0,
            "warmFrameRange": [warmup_frames, timing_frames - 1],
        },
        "diagnostic": {
            "protocol": PROTOCOL,
            "processes": 2,
            "framesPerProcess": diagnostic_frames,
            "warmupFrames": warmup_frames,
            "postWarmupFramesPerProcess": diagnostic_frames - warmup_frames,
            "captureFrames": list(DIAGNOSTIC_CAPTURE_FRAMES),
            "validation": True,
            "synchronizationValidation": True,
            "captureCacheDiagnostics": True,
            "shadowWorkDiagnostics": True,
        },
        "discovery": {
            "protocol": PROTOCOL,
            "blocks": discovery_blocks,
            "processes": discovery_blocks * 4,
            "framesPerProcess": timing_frames,
            "warmupFrames": warmup_frames,
            "postWarmupFramesPerProcess": timing_frames - warmup_frames,
            "validation": False,
        },
        "confirmation": {
            "protocol": PROTOCOL,
            "conditional": True,
            "blocks": confirmation_blocks,
            "processes": confirmation_blocks * 4,
            "framesPerProcess": timing_frames,
            "warmupFrames": warmup_frames,
            "postWarmupFramesPerProcess": timing_frames - warmup_frames,
            "validation": False,
            "entryGate": (
                f"Run confirmation ONLY if discovery warm shadowsMs estimate >= +{WARM_SHADOWS_MIN_GAIN * 100:.1f}% "
                f"and warm graphMs lower95 >= -{MAX_GRAPH_REGRESSION * 100:.1f}%. Otherwise stop strictly with no extra samples."
            ),
            "adoptionGate": (
                f"Adoption requires independent confirmation warm shadowsMs lower95 >= +{WARM_SHADOWS_MIN_GAIN * 100:.1f}%, "
                f"warm graphMs lower95 >= -{MAX_GRAPH_REGRESSION * 100:.1f}%, cold shadowsMs regression within "
                f"-{MAX_COLD_REGRESSION * 100:.0f}%, and documented VRAM amortization for static atlas doubling."
            ),
        },
        "gates": {
            "warmShadowsMinimumGain": WARM_SHADOWS_MIN_GAIN,
            "maximumGraphRegression": MAX_GRAPH_REGRESSION,
            "maximumColdShadowsRegression": MAX_COLD_REGRESSION,
            "confidence": 0.95,
        },
    }
    if scene_info is not None:
        budget["sceneGeometry"] = scene_info
    if cases_dir is not None:
        budget["casesDir"] = str(Path(cases_dir).resolve())
    if inputs is not None:
        budget["inputs"] = inputs
    return budget


def verify_budget(budget: dict, *, receipts: list[dict] | None = None, plan: dict | None = None):
    if not isinstance(budget, dict) or budget.get("protocol") != BUDGET_PROTOCOL:
        raise ValueError("Missing or unknown pre-declared cache-layering Budget.json protocol")
    if budget.get("stoppingRule") != STOPPING_RULE:
        raise ValueError("Budget.json must declare the fixed stopping rule without extra samples")
    created_raw = budget.get("created")
    if not isinstance(created_raw, str):
        raise ValueError("Budget.json missing UTC creation timestamp")
    created = datetime.datetime.fromisoformat(created_raw)
    if created.tzinfo is None:
        raise ValueError("Budget.json creation timestamp must include timezone")
    disc = budget.get("discovery", {})
    conf = budget.get("confirmation", {})
    diag = budget.get("diagnostic", {})
    wl = budget.get("workload", {})
    expected = build_budget(
        mover_name=wl.get("moverNode", ""),
        amplitude=wl.get("amplitude", -1.0),
        period=wl.get("period", -1.0),
        discovery_blocks=disc.get("blocks", 0),
        confirmation_blocks=conf.get("blocks", 0),
        diagnostic_frames=diag.get("framesPerProcess", 0),
        timing_frames=disc.get("framesPerProcess", 0),
        warmup_frames=disc.get("warmupFrames", 0),
        created=created_raw,
    )
    for key in ("protocol", "experiment", "switch", "stoppingRule", "diagnostic", "discovery", "confirmation", "gates"):
        if budget.get(key) != expected[key]:
            raise ValueError(f"Budget.json field '{key}' violates the fixed cache-layering contract")
    if receipts:
        earliest = min(datetime.datetime.fromisoformat(r["started"]) for r in receipts)
        if created > earliest:
            raise ValueError("Budget.json must be written BEFORE the first GPU process starts")
    if plan is not None:
        phase = plan.get("phase")
        if phase in ("diagnostic", "discovery", "confirmation"):
            phase_budget = budget[phase]
            if len(plan.get("processes", [])) != phase_budget["processes"]:
                raise ValueError(f"Plan process count disagrees with Budget.json {phase} budget")
            if phase != "diagnostic" and plan.get("blocks") != phase_budget["blocks"]:
                raise ValueError(f"Plan block count disagrees with Budget.json {phase} budget")
    return budget


def _declared_workload(spec: dict, graph: dict, arm: str, phase: str):
    mode = spec.get("mode")
    expected_mode = "diagnostic" if phase == "diagnostic" else "timing"
    if mode != expected_mode or len(spec.get("cases", [])) != 1:
        raise ValueError(f"Expected one {expected_mode} case for phase '{phase}'")
    case = spec["cases"][0]
    frames = case.get("frames", spec.get("frames"))
    warmup = case.get("warmupFrames", spec.get("warmupFrames"))
    if phase == "diagnostic":
        if type(frames) is not int or frames < 64 or type(warmup) is not int or warmup < WARMUP_FRAMES or warmup >= frames:
            raise ValueError("Diagnostic budget requires >=64 frames and >=32 warmup frames")
        if not spec.get("validation", True) or not case.get("synchronizationValidation", True):
            raise ValueError("Diagnostic phase requires Vulkan validation and synchronization validation")
        if not case.get("captureCacheDiagnostics", False) or not case.get("shadowWorkDiagnostics", False):
            raise ValueError("Diagnostic phase requires captureCacheDiagnostics=true and shadowWorkDiagnostics=true")
        if not case.get("captureFrames") or 0 not in case["captureFrames"]:
            raise ValueError("Diagnostic phase must capture frame 0 (cold) and warm frames")
    else:
        if type(frames) is not int or frames < TIMING_FRAMES or type(warmup) is not int or warmup < WARMUP_FRAMES or warmup >= frames:
            raise ValueError("Timing budget requires >=96 frames and >=32 warmup frames")
        if spec.get("validation", False) or case.get("synchronizationValidation", False):
            raise ValueError("Ordinary timing must disable Vulkan validation")
        if case.get("captureFrames") or case.get("comparisonFrames") or case.get("captureCacheDiagnostics", False) or case.get("shadowWorkDiagnostics", False):
            raise ValueError("Ordinary timing forbids diagnostic captures and work counters")
    if case.get("temporalJitter", False) is not False or graph.get("view", {}).get("temporalJitter", False) is not False:
        raise ValueError("Controlled cacheLayering A/B requires temporalJitter=false")
    events = case.get("events", [])
    if len(events) < frames - 1:
        raise ValueError("Controlled dynamic workload requires continuous per-frame casterTranslations events")
    for idx, ev in enumerate(events, start=1):
        if ev.get("frame") != idx or not ev.get("casterTranslations"):
            raise ValueError(f"Expected continuous casterTranslations at frame {idx}")

    normalized_graph = copy.deepcopy(graph)
    shadows = [node for node in normalized_graph.get("nodes", []) if node.get("name") == "Shadows"]
    if len(shadows) != 1 or shadows[0].get("type") != "VirtualShadowMapLightsPass":
        raise ValueError("Graph must contain exactly one VirtualShadowMapLightsPass named Shadows")
    props = shadows[0].setdefault("properties", {})
    if props.get("cacheEnabled") is not True:
        raise ValueError("cacheLayering A/B requires explicit cacheEnabled=true on both arms")
    if props.get("smrtTemporalEnabled", False) is not False:
        raise ValueError("cacheLayering A/B requires smrtTemporalEnabled=false for deterministic diagnostic equivalence")
    if phase != "diagnostic" and any(
        props.get(flag, False) is not False
        for flag in ("benchmarkGPUProfile", "benchmarkCPUProfile", "benchmarkGPUWork", "benchmarkBuildSubstages")
    ):
        raise ValueError("Ordinary timing forbids diagnostic profiler/work flags on Shadows")
    actual_switch = props.pop(SWITCH, None)
    expected_switch = arm == "B"
    if type(actual_switch) is not bool or actual_switch != expected_switch:
        raise ValueError(f"Arm {arm} must explicitly declare {SWITCH}={str(expected_switch).lower()}")

    normalized_spec = copy.deepcopy(spec)
    normalized_spec["cases"][0]["graph"] = normalized_graph
    return normalized_spec


def prepare_cases(
    output: Path,
    *,
    mover_name: str = DEFAULT_MOVER,
    amplitude: float = DEFAULT_AMPLITUDE,
    period: float = DEFAULT_PERIOD,
    discovery_blocks: int = MIN_TIMING_BLOCKS,
    confirmation_blocks: int = MIN_TIMING_BLOCKS,
    diagnostic_frames: int = DIAGNOSTIC_FRAMES,
    timing_frames: int = TIMING_FRAMES,
    warmup_frames: int = WARMUP_FRAMES,
):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    scene_info = _scene_mesh_triangle_counts(DEFAULT_SCENE, mover_name)
    template = acceptance.read(DEFAULT_TEMPLATE_GRAPH)
    camera = copy.deepcopy(template["view"]["camera"])
    inputs = {}

    for phase, subdir, frames in (
        ("diagnostic", "Diagnostic", diagnostic_frames),
        ("timing", "Timing", timing_frames),
    ):
        folder = output / subdir
        folder.mkdir()
        events = build_caster_motion_events(frames, mover_name, amplitude, period)
        phase_inputs = {}
        for arm in ARMS:
            graph = copy.deepcopy(template)
            graph["view"]["temporalJitter"] = False
            graph["view"]["renderResolution"] = {
                "width": DEFAULT_WIDTH,
                "height": DEFAULT_HEIGHT,
                "adaptive": False,
            }
            for node in graph["nodes"]:
                if node.get("name") in ("VBuffer", "Deferred"):
                    node.setdefault("properties", {})["path"] = DEFAULT_SCENE
                if node.get("name") == "Shadows":
                    props = node.setdefault("properties", {})
                    props["cacheEnabled"] = True
                    props[SWITCH] = arm == "B"
                    props["smrtTemporalEnabled"] = False
                    props["benchmarkGPUProfile"] = False
                    props["benchmarkCPUProfile"] = False
                    props["benchmarkGPUWork"] = False
            graph_name = f"{subdir}-{arm}.json"
            graph_path = folder / graph_name
            acceptance.save(graph_path, graph)

            case = {
                "id": f"OpenPBR-P4-Dynamic-{subdir}",
                "graph": graph_name,
                "scene": DEFAULT_SCENE,
                "width": DEFAULT_WIDTH,
                "height": DEFAULT_HEIGHT,
                "frames": frames,
                "warmupFrames": warmup_frames,
                "temporalJitter": False,
                "camera": copy.deepcopy(camera),
                "events": copy.deepcopy(events),
                "captureFrames": list(DIAGNOSTIC_CAPTURE_FRAMES) if phase == "diagnostic" else [],
                "comparisonFrames": [],
                "synchronizationValidation": phase == "diagnostic",
                "captureCacheDiagnostics": phase == "diagnostic",
                "shadowWorkDiagnostics": phase == "diagnostic",
            }
            spec = {
                "version": 1,
                "mode": phase,
                "validation": phase == "diagnostic",
                "frames": frames,
                "warmupFrames": warmup_frames,
                "cases": [case],
            }
            case_name = f"{subdir}-{arm}Cases.json"
            case_path = folder / case_name
            acceptance.save(case_path, spec)
            # Self-validate generated pair immediately.
            _declared_workload(spec, graph, arm, "diagnostic" if phase == "diagnostic" else "discovery")
            phase_inputs[arm] = {
                "cases": str(case_path),
                "casesSHA256": acceptance.digest(case_path),
                "graph": str(graph_path),
                "graphSHA256": acceptance.digest(graph_path),
            }
        inputs[subdir] = phase_inputs

    budget = build_budget(
        mover_name=mover_name,
        amplitude=amplitude,
        period=period,
        discovery_blocks=discovery_blocks,
        confirmation_blocks=confirmation_blocks,
        diagnostic_frames=diagnostic_frames,
        timing_frames=timing_frames,
        warmup_frames=warmup_frames,
        scene_info=scene_info,
        cases_dir=output,
        inputs=inputs,
    )
    acceptance.save(output / "Budget.json", budget)
    return output


def prepare_plan(args):
    phase = args.phase
    budget_path = Path(args.budget).resolve()
    budget = verify_budget(acceptance.read(budget_path))
    blocks = 0 if phase == "diagnostic" else budget[phase]["blocks"]
    mode = "diagnostic" if phase == "diagnostic" else "timing"
    subdir_prefix = "Diagnostic" if phase == "diagnostic" else "Timing"
    inputs = {}
    previous = None
    for arm in ARMS:
        cases = Path(args.cases_dir).resolve() / f"{subdir_prefix}-{arm}Cases.json"
        spec = acceptance.read(cases)
        graph_path = (cases.parent / spec["cases"][0]["graph"]).resolve()
        graph_data = acceptance.read(graph_path)
        workload = _declared_workload(spec, graph_data, arm, phase)
        if previous is not None and workload != previous:
            raise ValueError("Arm A and Arm B differ beyond the declared cacheLayering switch")
        previous = workload
        inputs[arm] = {
            "cases": str(cases),
            "casesSHA256": acceptance.digest(cases),
            "graph": str(graph_path),
            "graphSHA256": acceptance.digest(graph_path),
        }

    links = {}
    if phase in ("discovery", "confirmation"):
        if not getattr(args, "diagnostic", None):
            raise ValueError(f"Phase '{phase}' requires --diagnostic pointing to a verified diagnostic package")
        diag_dir = Path(args.diagnostic).resolve()
        diag_result = verify(diag_dir, budget_path=budget_path)
        if diag_result.get("status") != "diagnostic_passed":
            raise ValueError("Linked diagnostic package did not pass equivalence and layered cache checks")
        links["diagnostic"] = {
            "source": str(diag_dir),
            "planSHA256": acceptance.digest(diag_dir / "Plan.json"),
            "processesSHA256": acceptance.digest(diag_dir / "Processes.json"),
        }
    if phase == "confirmation":
        if not getattr(args, "reference", None):
            raise ValueError("Confirmation phase requires --reference pointing to a promising discovery package")
        ref_dir = Path(args.reference).resolve()
        ref_result = verify(ref_dir, budget_path=budget_path, diagnostic=Path(args.diagnostic).resolve())
        if ref_result.get("decision", {}).get("nextAction") != "run_confirmation":
            raise ValueError(
                "Stopping rule forbids confirmation: discovery did not meet the pre-declared promising gate"
            )
        links["reference"] = {
            "source": str(ref_dir),
            "planSHA256": acceptance.digest(ref_dir / "Plan.json"),
            "processesSHA256": acceptance.digest(ref_dir / "Processes.json"),
        }

    plan = {
        "protocol": PROTOCOL,
        "phase": phase,
        "mode": mode,
        "created": optimization.utc(),
        "blocks": blocks,
        "timeoutSeconds": 600,
        "runsPerPackage": 1,
        "exe": str(Path(args.exe).resolve()),
        "budget": str(budget_path),
        "budgetSHA256": acceptance.digest(budget_path),
        "inputs": inputs,
        "links": links,
        "processes": schedule(phase, blocks if blocks else MIN_TIMING_BLOCKS),
        "toolHashes": tool_hashes(),
        "workload": previous,
    }
    verify_budget(budget, plan=plan)
    return plan


def run(args):
    plan = prepare_plan(args)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    acceptance.save(output / "Plan.json", plan)
    receipts = []
    for entry in plan["processes"]:
        arm = entry["arm"]
        package_dir = output / entry["package"]
        receipt = {
            "index": entry["index"],
            "block": entry["block"],
            "arm": arm,
            "package": entry["package"],
            "started": optimization.utc(),
            "status": "running",
        }
        try:
            acceptance.run(SimpleNamespace(
                cases=Path(plan["inputs"][arm]["cases"]),
                exe=Path(plan["exe"]),
                output=package_dir,
                runs=1,
                timeout=plan["timeoutSeconds"],
            ))
            receipt["ended"] = optimization.utc()
            receipt["status"] = "passed"
            receipt["manifestSHA256"] = acceptance.digest(package_dir / "Manifest.json")
            receipts.append(receipt)
            acceptance.save(output / "Processes.json", receipts)
        except Exception as error:
            receipt["ended"] = optimization.utc()
            receipt["status"] = "failed"
            receipt["error"] = str(error)
            receipts.append(receipt)
            acceptance.save(output / "Processes.json", receipts)
            acceptance.save(output / "Failure.json", {"process": receipt, "error": str(error)})
            raise
    acceptance.save(output / "Manifest.json", {
        str(p.relative_to(output).as_posix()): acceptance.digest(p)
        for p in sorted(output.rglob("*")) if p.is_file()
    })
    return output


def _node_gpu_ms(frame: dict, name: str):
    for node in frame.get("nodes", []):
        if node.get("name") == name:
            value = node.get("gpuMs")
            if value is None or not math.isfinite(value) or value < 0.0:
                raise ValueError(f"Invalid GPU duration for node '{name}' on frame {frame.get('frame')}")
            return float(value)
    raise ValueError(f"Missing required node '{name}' on frame {frame.get('frame')}")


def _frame_metrics(frame: dict):
    graph_ms = frame.get("graphMs")
    if graph_ms is None or not math.isfinite(graph_ms) or graph_ms <= 0.0:
        raise ValueError(f"Invalid graphMs on frame {frame.get('frame')}")
    return {
        "shadowsMs": _node_gpu_ms(frame, "Shadows"),
        "graphMs": float(graph_ms),
        "vbufferMs": _node_gpu_ms(frame, "VBuffer"),
        "deferredMs": _node_gpu_ms(frame, "Deferred"),
    }


def _extract_device_memory_summary(frames: list[dict], warmup: int):
    warm = [f for f in frames if f["frame"] >= warmup]
    if not warm:
        raise ValueError("No post-warmup frames for memory summary")

    def dev_local_sum(mem: dict, field: str):
        return sum(int(h[field]) for h in mem.get("heaps", []) if h.get("deviceLocal"))

    def domain_val(mem: dict, domain: str, field: str):
        return int(mem.get("domains", {}).get(domain, {}).get(field, 0))

    return {
        "liveAllocationBytes": {
            "cold": int(frames[0]["memory"]["liveAllocationBytes"]),
            "warmMedian": int(statistics.median(int(f["memory"]["liveAllocationBytes"]) for f in warm)),
            "peak": max(int(f["memory"]["liveAllocationBytes"]) for f in frames),
        },
        "frameResourcesBytes": {
            "cold": domain_val(frames[0]["memory"], "FrameResources", "allocationBytes"),
            "warmMedian": int(statistics.median(domain_val(f["memory"], "FrameResources", "allocationBytes") for f in warm)),
            "peak": max(domain_val(f["memory"], "FrameResources", "peakAllocationBytes") for f in frames),
        },
        "otherDomainBytes": {
            "cold": domain_val(frames[0]["memory"], "Other", "allocationBytes"),
            "warmMedian": int(statistics.median(domain_val(f["memory"], "Other", "allocationBytes") for f in warm)),
            "peak": max(domain_val(f["memory"], "Other", "peakAllocationBytes") for f in frames),
        },
        "deviceLocalAllocationBytes": {
            "cold": dev_local_sum(frames[0]["memory"], "allocationBytes"),
            "warmMedian": int(statistics.median(dev_local_sum(f["memory"], "allocationBytes") for f in warm)),
            "peak": max(dev_local_sum(f["memory"], "allocationBytes") for f in frames),
        },
        "deviceLocalBlockBytes": {
            "cold": dev_local_sum(frames[0]["memory"], "blockBytes"),
            "warmMedian": int(statistics.median(dev_local_sum(f["memory"], "blockBytes") for f in warm)),
            "peak": max(dev_local_sum(f["memory"], "blockBytes") for f in frames),
        },
        "deviceLocalUsageBytes": {
            "cold": dev_local_sum(frames[0]["memory"], "usageBytes"),
            "warmMedian": int(statistics.median(dev_local_sum(f["memory"], "usageBytes") for f in warm)),
            "peak": max(dev_local_sum(f["memory"], "usageBytes") for f in frames),
        },
    }


def _extract_vsm_resource_memory(frames: list[dict], warmup: int):
    warm = [f for f in frames if f["frame"] >= warmup]
    for f in frames:
        rm = f.get("shadow", {}).get("resourceMemory")
        if not isinstance(rm, list) or len(rm) != 8:
            raise ValueError(f"Missing 8-word shadow.resourceMemory on frame {f.get('frame')}")
    def stats_for(idx: int):
        vals = [int(f["shadow"]["resourceMemory"][idx]) for f in frames]
        warm_vals = [int(f["shadow"]["resourceMemory"][idx]) for f in warm]
        return {
            "cold": vals[0],
            "warmMedian": int(statistics.median(warm_vals)),
            "peak": max(vals),
            "min": min(vals),
        }
    return {
        "atlasBytes": stats_for(0),           # memory[0]: composite + static atlas bytes
        "privateOutputBytes": stats_for(1),   # memory[1]
        "bufferBytes": stats_for(2),          # memory[2]
        "publicOutputBytes": stats_for(3),    # memory[3]
        "cachedFaces": stats_for(4),          # memory[4]
        "allocatedAtlasPages": stats_for(5),  # memory[5]
        "temporalHistoryBytes": stats_for(6), # memory[6]
        "staticAtlasBytes": stats_for(7),     # memory[7]: static subset of memory[0]
    }


WORK_COUNTER_KEYS = (
    "buildDecodedTriangles",
    "rasterCoarseGroups",
    "rasterFineGroups",
    "rasterDecodedTriangles",
    "rasterOutputPrimitives",
    "rasterClearedPages",
)


def _extract_gpu_work_warm(frames: list[dict], warmup: int):
    warm = [f for f in frames if f["frame"] >= warmup]
    totals_list = [f.get("shadow", {}).get("gpuWork", {}).get("totals") for f in warm]
    if not all(isinstance(t, dict) for t in totals_list) or not totals_list:
        return None
    return {
        k: {
            "median": float(statistics.median(int(t.get(k, 0)) for t in totals_list)),
            "cold": int(frames[0].get("shadow", {}).get("gpuWork", {}).get("totals", {}).get(k, 0)),
        }
        for k in WORK_COUNTER_KEYS
    }


def _extract_cache_diagnostics_warm(frames: list[dict], warmup: int):
    warm = [f for f in frames if f["frame"] >= warmup]
    per_key = {k: [] for k in CACHE_DIAG_KEYS}
    for f in warm:
        faces = f.get("shadow", {}).get("cacheDiagnostics", {}).get("faces", [])
        if not faces:
            raise ValueError(f"Missing cacheDiagnostics on diagnostic frame {f.get('frame')}")
        admitted = [fc["counters"] for fc in faces if fc["counters"].get("layered", 0) or fc["counters"].get("reused", 0) or fc["counters"].get("staticCasters", 0) or fc["counters"].get("dynamicCasters", 0)]
        for k in CACHE_DIAG_KEYS:
            if k in ("layered", "reused", "rasterWorkAvailable"):
                per_key[k].append(max((int(c.get(k, 0)) for c in admitted), default=0))
            else:
                per_key[k].append(sum(int(c.get(k, 0)) for c in admitted))
    return {
        k: {
            "median": float(statistics.median(vals)),
            "min": min(vals),
            "max": max(vals),
        }
        for k, vals in per_key.items()
    }


def _validate_vulkan_validation_receipt(data: dict, package_name: str, mode: str) -> None:
    receipt = data.get("validationMessages")
    if mode == "diagnostic" and not data.get("validation"):
        raise ValueError(f"Diagnostic process {package_name} did not run with Vulkan validation enabled")
    if isinstance(receipt, dict):
        if receipt.get("encoding") != "metallic-validation-v1":
            raise ValueError(f"Unsupported validationMessages encoding in {package_name}: {receipt.get('encoding')!r}")
        messages = receipt.get("messages")
        if (receipt.get("captureFailed") is not False or receipt.get("count") != 0
                or not isinstance(messages, list) or len(messages) != 0):
            raise ValueError(
                f"Vulkan validation receipt failed in {package_name}: "
                f"captureFailed={receipt.get('captureFailed')!r}, count={receipt.get('count')!r}, "
                f"messages={len(messages) if isinstance(messages, list) else type(messages).__name__}"
            )
        return
    raise ValueError(
        f"Expected metallic-validation-v1 dict for validationMessages in {package_name}, "
        f"got {type(receipt).__name__}"
    )


def _verify_process_package(source: Path, entry: dict, receipt: dict, plan: dict):
    pkg = source / entry["package"]
    if receipt.get("status") != "passed":
        raise ValueError(f"Process {entry['package']} did not pass")
    manifest_path = pkg / "Manifest.json"
    if receipt.get("manifestSHA256") != acceptance.digest(manifest_path):
        raise ValueError(f"Manifest digest mismatch for {entry['package']}")
    manifest = acceptance.read(manifest_path)
    for rel, expected_sha in manifest.items():
        file_path = pkg / rel
        if not file_path.is_file() or acceptance.digest(file_path) != expected_sha:
            raise ValueError(f"Sealed file modified or missing: {entry['package']}/{rel}")
    integrity = acceptance.read(pkg / "Integrity.json")
    if (not integrity.get("sourceAndInputsUnchanged") or not integrity.get("binariesUnchanged")
            or integrity.get("completedRuns") != 1):
        raise ValueError(f"Integrity verification failed for {entry['package']}")
    spec = acceptance.read(pkg / "Cases.json")
    data_path, data = acceptance.validate_capture(pkg / "run-1", spec)
    case = data["cases"][0]
    _validate_vulkan_validation_receipt(data, entry["package"], plan["mode"])
    if plan["mode"] == "timing" and (data.get("validation") or not data.get("performanceEligible")):
        raise ValueError(f"Process {entry['package']} is not performance-eligible ordinary timing")
    if case.get("gpuProfileDiagnostics") or case.get("cpuProfileDiagnostics"):
        raise ValueError(f"Process {entry['package']} enabled forbidden profile diagnostics")
    graph_data = case["resolvedGraph"]
    _declared_workload(spec, graph_data, entry["arm"], plan["phase"])
    identity = acceptance.read(pkg / "Identity.json")
    return {
        "index": entry["index"],
        "block": entry["block"],
        "arm": entry["arm"],
        "package": entry["package"],
        "identity": identity,
        "spec": spec,
        "data": data,
        "case": case,
    }


def _abba_rows(processes: list[dict], extractor):
    rows = []
    for proc in processes:
        rows.append({
            "arm": proc["arm"],
            "result": {"timings": {m: {"median": extractor(proc, m)} for m in METRICS}},
        })
    return rows


def _evaluate_abba_gains(processes: list[dict], extractor):
    rows = _abba_rows(processes, extractor)
    gains = {}
    for metric in METRICS:
        result = experiment.block_gain(rows, metric)
        a_vals = [extractor(p, metric) for p in processes if p["arm"] == "A"]
        b_vals = [extractor(p, metric) for p in processes if p["arm"] == "B"]
        a_med = statistics.median(a_vals)
        b_med = statistics.median(b_vals)
        a_spread = (max(a_vals) - min(a_vals)) / a_med if a_med > 0 else 0.0
        b_spread = (max(b_vals) - min(b_vals)) / b_med if b_med > 0 else 0.0
        gains[metric] = {
            **result,
            "blockGains": list(result["values"]),
            "armAMedianMs": a_med,
            "armBMedianMs": b_med,
            "armAValuesMs": a_vals,
            "armBValuesMs": b_vals,
            "armARelativeRange": a_spread,
            "armBRelativeRange": b_spread,
            "spreadWarning": max(a_spread, b_spread) > 0.10,
        }
    return gains


def _decide(phase: str, warm_gains: dict, cold_gains: dict):
    warm_shadows = warm_gains["shadowsMs"]
    warm_graph = warm_gains["graphMs"]
    cold_shadows = cold_gains["shadowsMs"]
    graph_ok = warm_graph["lower95"] >= -MAX_GRAPH_REGRESSION
    cold_ok = cold_shadows["estimate"] >= -MAX_COLD_REGRESSION
    if phase == "discovery":
        promising = warm_shadows["estimate"] >= WARM_SHADOWS_MIN_GAIN and graph_ok
        return {
            "phase": phase,
            "promising": promising,
            "warmShadowsMeetsMinimumEstimate": warm_shadows["estimate"] >= WARM_SHADOWS_MIN_GAIN,
            "warmGraphWithinRegressionGuard": graph_ok,
            "coldShadowsWithinRegressionGuard": cold_ok,
            "nextAction": "run_confirmation" if promising else "stop_archive_not_promising",
            "stoppingRule": STOPPING_RULE,
        }
    confirmed = (
        warm_shadows["lower95"] >= WARM_SHADOWS_MIN_GAIN
        and graph_ok
        and cold_ok
    )
    return {
        "phase": phase,
        "confirmed": confirmed,
        "warmShadowsPassesLower95": warm_shadows["lower95"] >= WARM_SHADOWS_MIN_GAIN,
        "warmGraphWithinRegressionGuard": graph_ok,
        "coldShadowsWithinRegressionGuard": cold_ok,
        "nextAction": "adopt_with_memory_amortization" if confirmed else "archive_failed_confirmation",
        "stoppingRule": STOPPING_RULE,
    }


def _aggregate_timing_memory(processes: list[dict], diagnostic_result: dict | None):
    def med(arm: str, group: str, stat: str):
        vals = [p["deviceMemory"][group][stat] for p in processes if p["arm"] == arm]
        return int(statistics.median(vals))

    def peak_max(arm: str, group: str, stat: str):
        vals = [p["deviceMemory"][group][stat] for p in processes if p["arm"] == arm]
        return max(vals)

    pairing = {
        "memoryContract": build_budget()["memoryContract"],
        "deviceMemoryBudgetTiming": {},
    }
    for group in (
        "liveAllocationBytes",
        "frameResourcesBytes",
        "otherDomainBytes",
        "deviceLocalAllocationBytes",
        "deviceLocalBlockBytes",
        "deviceLocalUsageBytes",
    ):
        a_warm = med("A", group, "warmMedian")
        b_warm = med("B", group, "warmMedian")
        a_peak = peak_max("A", group, "peak")
        b_peak = peak_max("B", group, "peak")
        a_cold = med("A", group, "cold")
        b_cold = med("B", group, "cold")
        pairing["deviceMemoryBudgetTiming"][group] = {
            "armAColdBytes": a_cold,
            "armBColdBytes": b_cold,
            "armAWarmMedianBytes": a_warm,
            "armBWarmMedianBytes": b_warm,
            "warmDeltaBytes": b_warm - a_warm,
            "warmDeltaMiB": round((b_warm - a_warm) / 1048576.0, 3),
            "armAPeakBytes": a_peak,
            "armBPeakBytes": b_peak,
            "peakDeltaBytes": b_peak - a_peak,
            "peakDeltaMiB": round((b_peak - a_peak) / 1048576.0, 3),
        }
    if diagnostic_result is not None and "vsmResourceMemory" in diagnostic_result:
        pairing["diagnosticVsmResourceMemory"] = diagnostic_result["vsmResourceMemory"]
    return pairing


def verify(source: Path, *, budget_path: Path | None = None, diagnostic: Path | None = None, reference: Path | None = None):
    source = Path(source).resolve()
    plan = acceptance.read(source / "Plan.json")
    if plan.get("protocol") != PROTOCOL:
        raise ValueError(f"Unsupported cache-layering protocol: {plan.get('protocol')}")
    receipts = acceptance.read(source / "Processes.json")
    if len(receipts) != len(plan["processes"]):
        raise ValueError("Incomplete process receipts")

    # Verify strict serial non-overlapping process execution.
    prev_end = None
    for r in receipts:
        started = datetime.datetime.fromisoformat(r["started"])
        ended = datetime.datetime.fromisoformat(r["ended"])
        if ended < started or (prev_end is not None and started < prev_end):
            raise ValueError("Processes overlapped or recorded non-monotonic timestamps")
        prev_end = ended

    resolved_budget_path = Path(budget_path).resolve() if budget_path else Path(plan["budget"]).resolve()
    if acceptance.digest(resolved_budget_path) != plan.get("budgetSHA256"):
        raise ValueError("Budget.json changed after planning")
    budget = verify_budget(acceptance.read(resolved_budget_path), receipts=receipts, plan=plan)

    processes = []
    ref_sources = None
    ref_binaries = None
    for entry, receipt in zip(plan["processes"], receipts):
        if receipt.get("package") != entry["package"] or receipt.get("arm") != entry["arm"]:
            raise ValueError("Process receipt ordering disagrees with Plan.json")
        proc = _verify_process_package(source, entry, receipt, plan)
        sources = proc["identity"]["sources"]
        binaries = proc["identity"]["binaries"]
        if ref_sources is None:
            ref_sources, ref_binaries = sources, binaries
        elif sources != ref_sources or binaries != ref_binaries:
            raise ValueError("Source or binary identity drifted across processes")
        warmup = proc["spec"]["warmupFrames"]
        frames = proc["case"]["frames"]
        warm_metrics = [_frame_metrics(f) for f in frames if f["frame"] >= warmup]
        cold_metrics = _frame_metrics(frames[0])
        proc["warmMedians"] = {m: float(statistics.median(row[m] for row in warm_metrics)) for m in METRICS}
        proc["coldMetrics"] = cold_metrics
        proc["deviceMemory"] = _extract_device_memory_summary(frames, warmup)
        processes.append(proc)

    phase = plan["phase"]
    if phase == "diagnostic":
        if len(processes) != 2:
            raise ValueError("Diagnostic requires exactly 2 processes (A and B)")
        proc_a, proc_b = processes[0], processes[1]
        captures_a = proc_a["case"].get("captures", [])
        captures_b = proc_b["case"].get("captures", [])
        if [c["frame"] for c in captures_a] != [c["frame"] for c in captures_b] or not captures_a:
            raise ValueError("Diagnostic capture frame lists differ between A and B")
        capture_checks = []
        for ca, cb in zip(captures_a, captures_b):
            for field in ("rawSha256", "depthSha256", "shadowSha256"):
                va, vb = ca.get(field), cb.get(field)
                if not isinstance(va, str) or not va or va != vb:
                    raise ValueError(f"Diagnostic mismatch on frame {ca['frame']} field '{field}'")
            hdr_a = ca.get("rawImages", {}).get("Deferred.color", {}).get("rawSha256")
            hdr_b = cb.get("rawImages", {}).get("Deferred.color", {}).get("rawSha256")
            if not isinstance(hdr_a, str) or not hdr_a or hdr_a != hdr_b:
                raise ValueError(f"Diagnostic linear HDR mismatch on frame {ca['frame']}")
            capture_checks.append({
                "frame": ca["frame"],
                "pngExact": True,
                "hdrExact": True,
                "depthExact": True,
                "shadowExact": True,
            })

        warmup = proc_a["spec"]["warmupFrames"]
        rm_a = _extract_vsm_resource_memory(proc_a["case"]["frames"], warmup)
        rm_b = _extract_vsm_resource_memory(proc_b["case"]["frames"], warmup)
        if rm_a["staticAtlasBytes"]["peak"] != 0:
            raise ValueError("Arm A (cacheLayering=false) unexpectedly allocated static atlas bytes")
        if rm_b["staticAtlasBytes"]["warmMedian"] <= 0:
            raise ValueError("Arm B (cacheLayering=true) did not allocate a static atlas")
        if rm_b["atlasBytes"]["warmMedian"] != rm_a["atlasBytes"]["warmMedian"] + rm_b["staticAtlasBytes"]["warmMedian"]:
            raise ValueError("Arm B total atlasBytes (memory[0]) must equal single-layer + staticAtlasBytes (memory[7])")
        diag_a = _extract_cache_diagnostics_warm(proc_a["case"]["frames"], warmup)
        diag_b = _extract_cache_diagnostics_warm(proc_b["case"]["frames"], warmup)
        work_a = _extract_gpu_work_warm(proc_a["case"]["frames"], warmup)
        work_b = _extract_gpu_work_warm(proc_b["case"]["frames"], warmup)
        if diag_b["layered"]["min"] != 1:
            raise ValueError("Arm B did not keep cacheLayering active across all warm frames")
        if diag_b["staticDirtyFinePages"]["median"] != 0:
            raise ValueError("Arm B recorded nonzero median static dirty fine pages during warm dynamic caster motion")
        if diag_b["compositeDirtyFinePages"]["median"] <= 0:
            raise ValueError("Arm B recorded zero composite dirty fine pages; dynamic caster motion did not dirty shadow pages")
        if diag_b["staticReusedFinePages"]["median"] <= 0:
            raise ValueError("Arm B recorded zero static reused fine pages during warm motion")
        if diag_b["dynamicCasters"]["min"] < 1 or diag_b["staticCasters"]["min"] < 1:
            raise ValueError("Warm dynamic workload requires both >=1 static caster and >=1 dynamic caster")

        atlas_ratio = rm_b["atlasBytes"]["warmMedian"] / rm_a["atlasBytes"]["warmMedian"]
        return {
            "protocol": PROTOCOL,
            "phase": "diagnostic",
            "status": "diagnostic_passed",
            "budget": budget,
            "captures": capture_checks,
            "vsmResourceMemory": {
                "armA": rm_a,
                "armB": rm_b,
                "atlasMultiplier": round(atlas_ratio, 4),
                "atlasDeltaBytes": rm_b["atlasBytes"]["warmMedian"] - rm_a["atlasBytes"]["warmMedian"],
                "atlasDeltaMiB": round((rm_b["atlasBytes"]["warmMedian"] - rm_a["atlasBytes"]["warmMedian"]) / 1048576.0, 3),
                "staticSubsetBytes": rm_b["staticAtlasBytes"]["warmMedian"],
                "staticSubsetMiB": round(rm_b["staticAtlasBytes"]["warmMedian"] / 1048576.0, 3),
            },
            "cacheDiagnosticsWarm": {"armA": diag_a, "armB": diag_b},
            "gpuWorkWarm": {"armA": work_a, "armB": work_b} if (work_a and work_b) else None,
            "deviceMemoryDiagnostic": {"armA": proc_a["deviceMemory"], "armB": proc_b["deviceMemory"]},
        }

    # Verify links for discovery / confirmation.
    diag_result = None
    if diagnostic is not None or "diagnostic" in plan.get("links", {}):
        diag_dir = Path(diagnostic).resolve() if diagnostic else Path(plan["links"]["diagnostic"]["source"]).resolve()
        if "diagnostic" in plan.get("links", {}):
            link = plan["links"]["diagnostic"]
            if (acceptance.digest(diag_dir / "Plan.json") != link["planSHA256"]
                    or acceptance.digest(diag_dir / "Processes.json") != link["processesSHA256"]):
                raise ValueError("Linked diagnostic package changed after planning")
        diag_result = verify(diag_dir, budget_path=resolved_budget_path)
    if phase == "confirmation":
        ref_dir = Path(reference).resolve() if reference else Path(plan["links"]["reference"]["source"]).resolve()
        link = plan["links"].get("reference", {})
        if (acceptance.digest(ref_dir / "Plan.json") != link.get("planSHA256")
                or acceptance.digest(ref_dir / "Processes.json") != link.get("processesSHA256")):
            raise ValueError("Linked discovery reference changed after planning")
        ref_result = verify(ref_dir, budget_path=resolved_budget_path, diagnostic=diagnostic)
        if ref_result.get("decision", {}).get("nextAction") != "run_confirmation":
            raise ValueError("Linked discovery reference did not satisfy confirmation entry gate")

    warm_gains = _evaluate_abba_gains(processes, lambda p, m: p["warmMedians"][m])
    cold_gains = _evaluate_abba_gains(processes, lambda p, m: p["coldMetrics"][m])
    decision = _decide(phase, warm_gains, cold_gains)
    memory_pairing = _aggregate_timing_memory(processes, diag_result)

    return {
        "protocol": PROTOCOL,
        "phase": phase,
        "status": "verified",
        "budget": budget,
        "processCount": len(processes),
        "blocks": plan["blocks"],
        "warmGains": warm_gains,
        "coldGains": cold_gains,
        "decision": decision,
        "memoryPairing": memory_pairing,
        "processes": [
            {
                "index": p["index"],
                "block": p["block"],
                "arm": p["arm"],
                "package": p["package"],
                "warmMedians": p["warmMedians"],
                "coldMetrics": p["coldMetrics"],
                "deviceMemory": p["deviceMemory"],
            }
            for p in processes
        ],
    }


def report(source: Path, output: Path, *, budget_path: Path | None = None, diagnostic: Path | None = None, reference: Path | None = None):
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("Report output directory must be outside SOURCE")
    summary = verify(source, budget_path=budget_path, diagnostic=diagnostic, reference=reference)
    output.mkdir(parents=True, exist_ok=False)
    acceptance.save(output / "Summary.json", summary)
    if "memoryPairing" in summary:
        acceptance.save(output / "MemoryPairing.json", summary["memoryPairing"])
    if "processes" in summary:
        with (output / "ProcessMedians.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["index", "block", "arm", "package", *[f"warm_{m}" for m in METRICS], *[f"cold_{m}" for m in METRICS]])
            for p in summary["processes"]:
                writer.writerow([
                    p["index"], p["block"], p["arm"], p["package"],
                    *[f"{p['warmMedians'][m]:.6f}" for m in METRICS],
                    *[f"{p['coldMetrics'][m]:.6f}" for m in METRICS],
                ])
    lines = [
        f"# VSM Cache Layering Report ({summary['phase']})",
        "",
        f"- Protocol: `{summary['protocol']}`",
        f"- Scope: {summary['budget']['scopeContract']}",
    ]
    if "warmGains" in summary:
        lines.extend(["", "## Warm (Continuous Dynamic Motion, Post-Warmup)", "", "| Metric | Arm A (ms) | Arm B (ms) | Gain (B vs A) | 95% CI |", "| --- | ---: | ---: | ---: | --- |"])
        for m in METRICS:
            g = summary["warmGains"][m]
            lines.append(f"| `{m}` | {g['armAMedianMs']:.6f} | {g['armBMedianMs']:.6f} | {g['estimate']*100:+.2f}% | [{g['lower95']*100:+.2f}%, {g['upper95']*100:+.2f}%] |")
        lines.extend(["", "## Cold (Frame 0 Full Build)", "", "| Metric | Arm A (ms) | Arm B (ms) | Gain (B vs A) | 95% CI |", "| --- | ---: | ---: | ---: | --- |"])
        for m in ("shadowsMs", "graphMs"):
            g = summary["coldGains"][m]
            lines.append(f"| `{m}` | {g['armAMedianMs']:.6f} | {g['armBMedianMs']:.6f} | {g['estimate']*100:+.2f}% | [{g['lower95']*100:+.2f}%, {g['upper95']*100:+.2f}%] |")
        lines.extend(["", f"- Decision: `{summary['decision']['nextAction']}`"])
    (output / "Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="VSM cacheLayering Cold/Warm A/B and memory pairing harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-cases")
    p_prep.add_argument("--output", type=Path, required=True)
    p_prep.add_argument("--mover", default=DEFAULT_MOVER)
    p_prep.add_argument("--amplitude", type=float, default=DEFAULT_AMPLITUDE)
    p_prep.add_argument("--period", type=float, default=DEFAULT_PERIOD)
    p_prep.add_argument("--blocks", type=int, default=MIN_TIMING_BLOCKS)

    p_run = sub.add_parser("run")
    p_run.add_argument("--phase", choices=("diagnostic", "discovery", "confirmation"), required=True)
    p_run.add_argument("--cases-dir", type=Path, required=True)
    p_run.add_argument("--exe", type=Path, required=True)
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--budget", type=Path, required=True)
    p_run.add_argument("--diagnostic", type=Path, default=None)
    p_run.add_argument("--reference", type=Path, default=None)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("source", type=Path)
    p_ver.add_argument("--budget", type=Path, default=None)
    p_ver.add_argument("--diagnostic", type=Path, default=None)
    p_ver.add_argument("--reference", type=Path, default=None)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("source", type=Path)
    p_rep.add_argument("output", type=Path)
    p_rep.add_argument("--budget", type=Path, default=None)
    p_rep.add_argument("--diagnostic", type=Path, default=None)
    p_rep.add_argument("--reference", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "prepare-cases":
        out = prepare_cases(
            args.output,
            mover_name=args.mover,
            amplitude=args.amplitude,
            period=args.period,
            discovery_blocks=args.blocks,
            confirmation_blocks=args.blocks,
        )
        print(out / "Budget.json")
    elif args.command == "run":
        out = run(args)
        print(out / "Processes.json")
    elif args.command == "verify":
        res = verify(args.source, budget_path=args.budget, diagnostic=args.diagnostic, reference=args.reference)
        print(res.get("decision", {}).get("nextAction", res.get("status")))
    elif args.command == "report":
        res = report(args.source, args.output, budget_path=args.budget, diagnostic=args.diagnostic, reference=args.reference)
        print(args.output / "Report.md")


if __name__ == "__main__":
    main()
