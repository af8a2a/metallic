"""Same-cycle shadow-SER vs full-SER paired ABBA and public HitObject compile/PSO/GPU harness.

Implements Issue #53 Slice 2 (AC3 & AC4):
  - Self-contained fixtures built solely from tracked repo assets (Opaque1, Mixed4, ABeautifulGame).
  - Three arms on vkGltf or SimpleBSDF rayPipeline (cacheMode=off, debugView=final):
      * Off      : shaderExecutionReorder=False, shaderExecutionReorderShadow=True
      * Full     : shaderExecutionReorder=True,  shaderExecutionReorderShadow=True
      * MainOnly : shaderExecutionReorder=True,  shaderExecutionReorderShadow=False
  - Correctness (--rhi-bindless --rhi-validation, synchronizationValidation=True):
      * 2 mirrored blocks (6 independent processes/workload), Tier B HDR tolerance
        (2e-5 + 2e-5 * |ref|), raw-byte-exact 7 denoiser guides, same-arm A/A repeatability,
        shared byte-identical hit stages, and SPIR-V opcode verification confirming public
        HitObject API (OpHitObjectTraceReorderExecuteEXT == 0) and exact main/shadow SER split.
  - Timing (--rhi-bindless --rhi-no-validation):
      * Single uninterrupted cycle of 4 mirrored ABBA blocks (12 independent processes/workload,
        4 per arm >= 3 required by AC3), reporting paired within-block medians/ranges/spreads
        and explicit AC3 shadow-SER & overall-SER verdicts.
  - Compile & Native (AC4):
      * 3 independent 4-stage slangc compiles (verifying exact SHA-256 match against runtime
        captured SPIR-V) and 3 independent native vkCreateRayTracingPipelinesKHR replays via
        MetallicShaderPipelineBench (empty app cache, controllable driver cache disabled) for
        both single (Opaque1) and general (Mixed4) raygen roles across Off / Full / MainOnly.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import statistics
import struct
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import MaterialBaseline as baseline
import PathTraceTraversal as traversal
import PathTraceTraversalPSO as native
import PreparePathTraceQueries as query_fixtures
import RunComputePipelineExperiments as experiment
import RunShaderPipelineDriver as driver
import VkGltfSER as vkgltf_ser
import VkGltfSERCompile as ser_compile

ROOT = traversal.ROOT
ABSOLUTE, RELATIVE = traversal.ABSOLUTE, traversal.RELATIVE
GUIDES = ["PathTrace." + name for name in query_fixtures.GUIDES]
ARM_NAMES = ("Off", "Full", "MainOnly")
VALID_BSDFS = ("vkGltf", "simple")
CASES = ("Opaque1", "Mixed4", "ABeautifulGame")
ROLE_CASES = {"single": "Opaque1", "general": "Mixed4"}
CORRECTNESS_ORDER = (("Off", "Full", "MainOnly"), ("MainOnly", "Full", "Off"))
# 4 mirrored blocks (4 independent processes per arm >= 3 required by AC3).
# For Full vs MainOnly, the order across blocks 0..3 is exact ABBA:
#   Block 0: Full -> MainOnly (A -> B)
#   Block 1: MainOnly -> Full (B -> A)
#   Block 2: MainOnly -> Full (B -> A)
#   Block 3: Full -> MainOnly (A -> B)
TIMING_ORDER = (
    ("Off", "Full", "MainOnly"),
    ("MainOnly", "Full", "Off"),
    ("Off", "MainOnly", "Full"),
    ("Full", "MainOnly", "Off"),
)
COMPILE_NATIVE_ORDER = (
    ("Off", "Full", "MainOnly"),
    ("Full", "MainOnly", "Off"),
    ("MainOnly", "Off", "Full"),
)
METRICS = ("pass_ms", "dispatch_scope_ms", "graph_ms")

# Official Khronos SPIR-V opcodes (Vulkan SDK unified1/spirv.h).
SPV_OP_EXTENSION = 10
SPV_OP_TRACE_RAY_KHR = 4445
SPV_OP_HIT_OBJECT_TRACE_REORDER_EXECUTE_EXT = 5311
SPV_OP_REORDER_THREAD_WITH_HIT_OBJECT_EXT = 5315
SPV_OP_HIT_OBJECT_TRACE_RAY_EXT = 5316
SPV_OP_HIT_OBJECT_EXECUTE_SHADER_EXT = 5319

ENV_RELATIVE_PATH = "Asset/ABeautifulGame/environment.hdr"
ABEAUTIFUL_GAME_GRAPH = "Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json"
RUNTIME_STREAM_CACHE_SUFFIXES = (".meshlets.bin", ".meshstream.bin")

read, save, digest, require = traversal.read, traversal.save, traversal.digest, traversal.require
seal, verify_seal = traversal.seal, traversal.verify_seal


def prepared_file_manifest(directory: Path) -> dict[str, str]:
    """Hash sealed prepared inputs while ignoring auto-cooked meshlet/stream sidecars."""
    result: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path == directory / "Manifest.json":
            continue
        if path.name.endswith(RUNTIME_STREAM_CACHE_SUFFIXES):
            continue
        result[str(path.relative_to(directory)).replace("\\", "/")] = digest(path)
    return result


def seal_prepared(directory: Path) -> None:
    save(directory / "Manifest.json", prepared_file_manifest(directory))


def verify_prepared_seal(directory: Path) -> None:
    require(read(directory / "Manifest.json") == prepared_file_manifest(directory), f"Prepared evidence changed: {directory}")


def arms_for_bsdf(bsdf: str) -> dict[str, dict[str, object]]:
    require(bsdf in VALID_BSDFS, f"Unsupported experimental BSDF: {bsdf}")
    return {
        "Off": {"bsdf": bsdf, "shaderExecutionReorder": False, "shaderExecutionReorderShadow": True},
        "Full": {"bsdf": bsdf, "shaderExecutionReorder": True, "shaderExecutionReorderShadow": True},
        "MainOnly": {"bsdf": bsdf, "shaderExecutionReorder": True, "shaderExecutionReorderShadow": False},
    }


def spirv_ray_opcodes(raw: bytes) -> dict[str, object]:
    """Decode SPV_EXT_shader_invocation_reorder extension and RT/SER opcode counts."""
    require(len(raw) >= 20 and len(raw) % 4 == 0 and raw[:4] == b"\x03\x02\x23\x07", "Invalid SPIR-V binary")
    words = struct.unpack("<" + "I" * (len(raw) // 4), raw)
    extensions: list[str] = []
    counts = {
        "opTraceRayKHR": 0,
        "opHitObjectTraceRayEXT": 0,
        "opReorderThreadWithHitObjectEXT": 0,
        "opHitObjectExecuteShaderEXT": 0,
        "opHitObjectTraceReorderExecuteEXT": 0,
    }
    offset = 5
    while offset < len(words):
        size = words[offset] >> 16
        opcode = words[offset] & 0xFFFF
        require(size > 0 and offset + size <= len(words), "Malformed SPIR-V instruction stream")
        if opcode == SPV_OP_EXTENSION:
            extensions.append(raw[(offset + 1) * 4 : (offset + size) * 4].split(b"\0", 1)[0].decode("ascii"))
        elif opcode == SPV_OP_TRACE_RAY_KHR:
            counts["opTraceRayKHR"] += 1
        elif opcode == SPV_OP_HIT_OBJECT_TRACE_RAY_EXT:
            counts["opHitObjectTraceRayEXT"] += 1
        elif opcode == SPV_OP_REORDER_THREAD_WITH_HIT_OBJECT_EXT:
            counts["opReorderThreadWithHitObjectEXT"] += 1
        elif opcode == SPV_OP_HIT_OBJECT_EXECUTE_SHADER_EXT:
            counts["opHitObjectExecuteShaderEXT"] += 1
        elif opcode == SPV_OP_HIT_OBJECT_TRACE_REORDER_EXECUTE_EXT:
            counts["opHitObjectTraceReorderExecuteEXT"] += 1
        offset += size
    return {"extensions": extensions, "opcodes": counts, "bytes": len(raw)}


def validate_raygen_ser_opcodes(arm: str, decoded: dict[str, object]) -> None:
    """Enforce exact public HitObject API + main/shadow SER policy identity on captured raygen SPIR-V."""
    extensions = decoded["extensions"]
    counts = decoded["opcodes"]
    has_ser_ext = "SPV_EXT_shader_invocation_reorder" in extensions
    require(
        counts["opHitObjectTraceReorderExecuteEXT"] == 0,
        f"Arm {arm}: legacy fused OpHitObjectTraceReorderExecuteEXT is forbidden (public HitObject API required)",
    )
    if arm == "Off":
        require(not has_ser_ext, "Arm Off: SPV_EXT_shader_invocation_reorder must not be declared")
        require(counts["opTraceRayKHR"] >= 1, "Arm Off: expected OpTraceRayKHR calls")
        require(
            counts["opHitObjectTraceRayEXT"] == 0
            and counts["opReorderThreadWithHitObjectEXT"] == 0
            and counts["opHitObjectExecuteShaderEXT"] == 0,
            "Arm Off: unexpected HitObject SER opcodes",
        )
    elif arm == "Full":
        require(has_ser_ext, "Arm Full: missing SPV_EXT_shader_invocation_reorder extension")
        require(counts["opTraceRayKHR"] == 0, f"Arm Full: expected 0 plain OpTraceRayKHR, got {counts['opTraceRayKHR']}")
        require(
            counts["opHitObjectTraceRayEXT"] >= 1
            and counts["opReorderThreadWithHitObjectEXT"] >= 1
            and counts["opHitObjectExecuteShaderEXT"] >= 1,
            f"Arm Full: expected public HitObject SER opcodes, got {counts}",
        )
    elif arm == "MainOnly":
        require(has_ser_ext, "Arm MainOnly: missing SPV_EXT_shader_invocation_reorder extension")
        require(
            counts["opTraceRayKHR"] >= 1,
            f"Arm MainOnly: expected >=1 plain OpTraceRayKHR for shadow queries, got {counts['opTraceRayKHR']}",
        )
        require(
            counts["opHitObjectTraceRayEXT"] >= 1
            and counts["opReorderThreadWithHitObjectEXT"] >= 1
            and counts["opHitObjectExecuteShaderEXT"] >= 1,
            f"Arm MainOnly: expected >=1 public HitObject SER sequence for main path, got {counts}",
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")


def expected_stage_request(bsdf: str, role: str, arm: str, stage: str) -> dict[str, object]:
    require(role in ROLE_CASES, f"Unknown shader role: {role}")
    arms = arms_for_bsdf(bsdf)
    arm_props = arms[arm]
    raygen = stage == "ray_generation"
    ser = bool(arm_props["shaderExecutionReorder"]) and raygen
    shadow_ser = bool(arm_props["shaderExecutionReorderShadow"])
    defines = [
        ["METALLIC_CUSTOM_MATERIALS", "0"],
        ["METALLIC_HAS_RTXCR", "0"],
        ["METALLIC_VKGLTF_GUIDES", "1" if raygen else "0"],
        ["METALLIC_PT_SINGLE_SAMPLE", "1" if (raygen and role == "single") else "0"],
        ["METALLIC_VKGLTF_SER", "1" if ser else "0"],
    ]
    if ser and not shadow_ser:
        defines.append(["METALLIC_VKGLTF_SER_NO_SHADOW", "1"])
    if raygen and bsdf == "simple":
        defines.append(["METALLIC_SIMPLE_BSDF", "1"])
    suffix = {
        "ray_generation": "PathTraceMain",
        "miss": "Miss",
        "closest_hit": "ClosestHit",
        "any_hit": "AnyHit",
    }[stage]
    return {
        "module": vkgltf_ser.VK_MODULE if raygen else vkgltf_ser.VK_HIT_MODULE,
        "entry": "vkGltfRayPipeline" + suffix,
        "profile": "spirv_1_6",
        "capabilities": ["spvRayTracingKHR"] + (["spvShaderInvocationReorderEXT"] if ser else []),
        "defines": defines,
        "search_paths": [],
    }


def normalized_graph(graph: dict, bsdf: str, arm: str) -> dict:
    result = copy.deepcopy(graph)
    props = traversal.path_node(result)["properties"]
    require(
        props.get("traversalBackend") == "rayPipeline"
        and props.get("cacheMode") == "off"
        and props.get("debugView", "final") == "final",
        "Only rayPipeline / cacheMode=off / debugView=final workloads are supported",
    )
    expected = arms_for_bsdf(bsdf)[arm]
    for key, value in expected.items():
        require(props.pop(key, None) == value, f"Arm {arm} property mismatch for {key}")
    return result


def schedule_for(stage: str, cases: list[dict]) -> list[tuple[str, int, str]]:
    require(stage in ("correctness", "timing"), f"Unknown stage: {stage}")
    orders = CORRECTNESS_ORDER if stage == "correctness" else TIMING_ORDER
    return [(case["id"], block, arm) for case in cases for block, order in enumerate(orders) for arm in order]


def detect_build_type(executable: Path) -> str:
    cache_path = executable.parent.parent / "CMakeCache.txt"
    if not cache_path.is_file():
        return "unknown"
    text = cache_path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith("CMAKE_BUILD_TYPE:"):
            return line.split("=", 1)[1].strip()
    return "unknown"


def _build_case_graph(
    case_id: str,
    scene_path: str,
    camera: dict,
    samples: int,
    arm_props: dict,
    guides: bool = True,
) -> dict:
    props = {
        "path": scene_path,
        "camera": copy.deepcopy(camera),
        "samples": samples,
        "maxDepth": 12,
        "accumulate": False,
        "outputLinear": True,
        "exportDenoiserGuides": guides,
        "cacheMode": "off",
        "traversalBackend": "rayPipeline",
        "debugView": "final",
        **arm_props,
    }
    return {
        "version": 1,
        "name": case_id,
        "nodes": [{"id": 1, "name": "PathTrace", "type": "ScenePathTracePass", "properties": props}],
        "edges": [],
        "outputs": ["PathTrace.color"] + (list(GUIDES) if guides else []),
    }


def prepare(output_dir: Path, bsdf: str = "vkGltf", root: Path = ROOT) -> dict:
    root = root.resolve()
    output = output_dir.resolve()
    require(not output.exists(), f"Prepare requires a fresh directory: {output}")
    arms = arms_for_bsdf(bsdf)

    env_path = (root / ENV_RELATIVE_PATH).resolve(strict=True)
    game_graph_path = (root / ABEAUTIFUL_GAME_GRAPH).resolve(strict=True)
    game_graph_doc = read(game_graph_path)
    game_node = next(n for n in game_graph_doc["nodes"] if n["name"] == "PathTrace")
    game_scene_rel = game_node["properties"]["path"]
    game_scene_path = (root / game_scene_rel).resolve(strict=True)
    game_camera = copy.deepcopy(game_node["properties"]["camera"])

    output.mkdir(parents=True)
    scenes_dir = output / "Scenes"
    scenes_dir.mkdir()
    opaque_scene = query_fixtures.room(scenes_dir / "Opaque", mixed=False)
    mixed_scene = query_fixtures.room(scenes_dir / "Mixed", mixed=True)

    room_camera = {
        "eye": [0.0, 0.3, 4.5],
        "center": [0.0, 0.3, 0.0],
        "up": [0.0, 1.0, 0.0],
        "fovDegrees": 55.0,
        "projection": "perspective",
        "znear": 0.001,
        "zfar": 100.0,
    }
    moved_room_camera = copy.deepcopy(room_camera)
    moved_room_camera["eye"][0] += 0.18
    moved_game_camera = copy.deepcopy(game_camera)
    moved_game_camera["eye"][0] += 0.04

    env_spec = {"path": ENV_RELATIVE_PATH, "intensity": 1.0, "rotationDegrees": 25.0}

    case_defs = [
        ("Opaque1", str(opaque_scene.resolve()), room_camera, moved_room_camera, 1, 128, 0.02),
        ("Mixed4", str(mixed_scene.resolve()), room_camera, moved_room_camera, 4, 128, 0.02),
        ("ABeautifulGame", game_scene_rel, game_camera, moved_game_camera, 2, 256, 0.005),
    ]

    assets = sorted(
        {
            str(p.resolve())
            for p in scenes_dir.rglob("*")
            if p.is_file()
        }
        | {str(env_path), str(game_scene_path)}
    )
    game_gltf = read(game_scene_path)
    for item in game_gltf.get("buffers", []) + game_gltf.get("images", []):
        uri = item.get("uri")
        if uri and not uri.startswith("data:"):
            assets.append(str((game_scene_path.parent / uri).resolve()))
    sidecar = game_scene_path.with_suffix(".metallic_scene.json")
    if sidecar.is_file():
        assets.append(str(sidecar.resolve()))
    assets = sorted(set(assets))

    for arm_name, arm_props in arms.items():
        (output / arm_name).mkdir()
        correctness_cases = []
        timing_cases = []
        for case_id, scene_path, cam, moved_cam, samples, corr_size, cam_step in case_defs:
            graph_rel = f"{arm_name}/{case_id}.json"
            graph = _build_case_graph(case_id, scene_path, cam, samples, arm_props, guides=True)
            save(output / graph_rel, graph)

            corr_spec = {
                "id": case_id,
                "graph": graph_rel,
                "scene": None,
                "output": "PathTrace.color",
                "width": corr_size,
                "height": corr_size,
                "environment": env_spec,
                "requiredTiming": ["PathTrace", "Path trace shading"],
                "useRenderView": True,
                "captureFrames": [8, 9, 10, 11, 12, 13, 14, 15],
                "captureOutputs": list(GUIDES),
                "guideCameraStep": {"node": "PathTrace", "delta": [cam_step, 0.0, 0.0]},
                "cameraFrames": [{"frame": 11, "node": "PathTrace", "camera": moved_cam}],
            }
            correctness_cases.append(corr_spec)

            timing_spec = {
                "id": case_id,
                "graph": graph_rel,
                "scene": None,
                "output": "PathTrace.color",
                "width": 512,
                "height": 512,
                "frameCount": 97,
                "captureOutputs": list(GUIDES),
                "environment": env_spec,
                "requiredTiming": ["PathTrace", "Path trace shading"],
            }
            timing_cases.append(timing_spec)

        save(
            output / f"correctness-{arm_name}.json",
            {
                "version": 2,
                "frames": 16,
                "warmupFrames": 4,
                "timingFrames": 4,
                "synchronizationValidation": True,
                "cases": correctness_cases,
                "assetFiles": assets,
            },
        )
        save(
            output / f"timing-{arm_name}.json",
            {
                "version": 2,
                "frames": 97,
                "warmupFrames": 32,
                "timingFrames": 64,
                "synchronizationValidation": False,
                "cases": timing_cases,
                "assetFiles": assets,
            },
        )

    prepared_meta = {
        "schema_version": 1,
        "experiment": "ser_shadow_policy_ab",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "bsdf": bsdf,
        "arms": arms,
        "cases": list(CASES),
        "role_cases": ROLE_CASES,
        "correctness_order": [list(row) for row in CORRECTNESS_ORDER],
        "timing_order": [list(row) for row in TIMING_ORDER],
        "compile_native_order": [list(row) for row in COMPILE_NATIVE_ORDER],
        "absolute_tolerance": ABSOLUTE,
        "relative_tolerance": RELATIVE,
        "guide_requirement": "raw-byte-exact",
        "source_runner_sha256": digest(__file__),
    }
    save(output / "Prepared.json", prepared_meta)
    seal_prepared(output)
    return verify_prepared(output)


def verify_prepared(directory: Path) -> dict:
    directory = Path(directory).resolve(strict=True)
    verify_prepared_seal(directory)
    metadata = read(directory / "Prepared.json")
    bsdf = metadata.get("bsdf")
    require(metadata.get("schema_version") == 1 and metadata.get("experiment") == "ser_shadow_policy_ab", "Wrong prepared schema")
    require(bsdf in VALID_BSDFS and metadata.get("arms") == arms_for_bsdf(bsdf), "Arm definition mismatch")
    require(metadata.get("cases") == list(CASES), "Declared workload set changed")
    require(
        metadata.get("correctness_order") == [list(r) for r in CORRECTNESS_ORDER]
        and metadata.get("timing_order") == [list(r) for r in TIMING_ORDER],
        "Schedule contract changed",
    )
    require(
        metadata.get("absolute_tolerance") == ABSOLUTE
        and metadata.get("relative_tolerance") == RELATIVE
        and metadata.get("guide_requirement") == "raw-byte-exact",
        "Numeric tolerance contract changed",
    )
    for stage in ("correctness", "timing"):
        reference = None
        for arm in ARM_NAMES:
            config = read(directory / f"{stage}-{arm}.json")
            require(
                config["synchronizationValidation"] is (stage == "correctness"),
                f"{stage}/{arm}: synchronizationValidation mismatch",
            )
            require([c["id"] for c in config["cases"]] == list(CASES), f"{stage}/{arm}: case list mismatch")
            normalized = copy.deepcopy(config)
            for spec in normalized["cases"]:
                spec["graph"] = normalized_graph(read(directory / spec["graph"]), bsdf, arm)
                if stage == "correctness":
                    require(spec.get("captureFrames") and len(spec.get("captureOutputs", [])) == 7, "Missing 7-guide correctness spec")
            if reference is None:
                reference = normalized
            require(normalized == reference, f"{stage}/{arm}: config differs beyond declared SER properties")
    return metadata


def recipe_evidence(directory: Path, bsdf: str, arm: str, validation: bool, graph: dict) -> dict:
    arms = arms_for_bsdf(bsdf)
    ser_enabled = bool(arms[arm]["shaderExecutionReorder"])
    entries, targets, devices = [], [], []
    for path in sorted(directory.rglob("*.recipe.json")):
        recipe = read(path)
        require(recipe["schema"] == "metallic_pipeline_recipe" and recipe["version"] in (1, 2, 3, 4), "Unsupported pipeline recipe")
        device = recipe["source_device"]
        require(
            device["validation_enabled"] is validation
            and device["synchronization_validation_enabled"] is validation,
            "Recipe validation state mismatch",
        )
        if device not in devices:
            devices.append(device)
        shaders, payloads = {}, {}
        for stage_name, stage in recipe["shaders"].items():
            if stage["spirv_file"] is None:
                continue
            require(Path(stage["spirv_file"]).name == stage["spirv_file"], "Recipe SPIR-V path escaped directory")
            payload_path = path.parent / stage["spirv_file"]
            raw = payload_path.read_bytes()
            decoded = spirv_ray_opcodes(raw)
            require(len(raw) == stage["spirv_bytes"] and traversal.fnv1a(raw) == stage["input_spirv_hash"], "Recipe SPIR-V hash mismatch")
            require(
                stage["slang_optimization"] == "O1"
                and stage["debug_mode"] == "release"
                and stage["descriptor_heap_mode"] == "mapped"
                and stage["spirv_postprocess"] == "none"
                and stage["source_identity_ambiguous"] is False,
                "Unqualified shader compile policy in captured recipe",
            )
            identity = copy.deepcopy(stage)
            identity.pop("spirv_file")
            identity["specialization_constants"] = traversal.specialization(stage, recipe["version"])
            identity["sha256"] = digest(payload_path)
            identity["extensions"] = decoded["extensions"]
            identity["opcodes"] = decoded["opcodes"]
            shaders[stage_name] = identity
            payloads[stage_name] = {"file": str(payload_path), "bytes": len(raw), "sha256": identity["sha256"]}
        identity = {
            "pipeline_type": recipe["pipeline_type"],
            "state": recipe["state"],
            "shaders": shaders,
            "expected_pso_hash": recipe["expected_pso_hash"],
            "cache_group": recipe["cache_group"],
        }
        is_target = any(s["module_name"] == vkgltf_ser.VK_MODULE for s in shaders.values())
        record = {
            "manifest": str(path),
            "manifest_sha256": digest(path),
            "payloads": payloads,
            "identity": identity,
            "target": is_target,
        }
        entries.append(record)
        if is_target:
            targets.append(identity)
    require(len(devices) == 1 and len(targets) == 1, f"Expected 1 device & 1 target RT PSO, got {len(devices)}/{len(targets)}")
    target = targets[0]
    shaders, state = target["shaders"], target["state"]
    require(
        target["pipeline_type"] == "ray_tracing"
        and set(shaders) == set(traversal.RT_STAGES)
        and state["uses_bindless_heap"]
        and not state["disable_optimization"]
        and state["max_recursion_depth"] == 1
        and state["cluster_acceleration_structure"],
        "Incomplete or altered target RT PSO state",
    )
    require(devices[0]["enabled_features"]["ray_tracing_pipeline"], "RT pipeline feature not enabled")
    require(
        state.get("enable_invocation_reorder", False) is ser_enabled,
        f"Arm {arm}: enable_invocation_reorder={state.get('enable_invocation_reorder')} != {ser_enabled}",
    )
    if ser_enabled:
        require(
            devices[0]["enabled_features"].get("ray_tracing_invocation_reorder") is True,
            "VK_EXT_ray_tracing_invocation_reorder device feature not enabled",
        )
    main = shaders["ray_generation"]
    require(
        main["module_name"] == vkgltf_ser.VK_MODULE
        and main["source_entry_point"] == "vkGltfRayPipelinePathTraceMain"
        and not main["specialization_constants"],
        "Unexpected target raygen shader identity",
    )
    validate_raygen_ser_opcodes(arm, {"extensions": main["extensions"], "opcodes": main["opcodes"]})
    for stage_name, suffix in (("miss", "Miss"), ("closest_hit", "ClosestHit"), ("any_hit", "AnyHit")):
        require(
            shaders[stage_name]["module_name"] == vkgltf_ser.VK_HIT_MODULE
            and shaders[stage_name]["source_entry_point"] == "vkGltfRayPipeline" + suffix
            and not shaders[stage_name]["specialization_constants"]
            and "SPV_EXT_shader_invocation_reorder" not in shaders[stage_name]["extensions"],
            f"Shared hit stage policy violated: {stage_name}",
        )
    normalized_graph(graph, bsdf, arm)
    return {
        "records": entries,
        "target": target,
        "device": devices[0],
        "unrelated": sorted((r["identity"] for r in entries if not r["target"]), key=traversal.canonical),
        "stable": sorted((r["identity"] for r in entries), key=traversal.canonical),
    }


def inspect_run(destination: Path, configuration: dict, bsdf: str, arm: str, validation: bool, prepared: Path) -> dict:
    process = read(destination / "process.json")
    require(process["exit_code"] == 0 and not process["timed_out"], f"Failed/timed-out process: {destination}")
    traversal.validate_xml(destination / "Tests.xml")
    report_path = destination / "MaterialBaseline.json"
    report = read(report_path)
    require(
        report["validation"] is validation
        and report.get("synchronizationValidation", False) is validation
        and len(report["cases"]) == 1,
        f"Validation or case-count mismatch in {destination}",
    )
    spec, case = configuration["cases"][0], report["cases"][0]
    require(case["id"] == spec["id"], "Case ID mismatch")
    experiment.validate_requested_case(case, spec, configuration)
    require(case.get("validHDR") is True and case.get("nonfiniteComponents") == 0, "Invalid or non-finite HDR readback")
    graph = read(prepared / spec["graph"])
    require(
        normalized_graph(case["resolvedGraph"], bsdf, arm)
        == normalized_graph(traversal.expected_resolved_graph(graph, spec), bsdf, arm),
        "Resolved graph differs from prepared workload",
    )
    if spec.get("requireEnvironment", True):
        require(
            case.get("environmentTransitions") and all(t["mapAvailable"] for t in case["environmentTransitions"]),
            "Environment map was not resident",
        )
    require(Path(case["image"]).name == case["image"], "HDR image escaped sibling directory")
    experiment.readback(report_path, case)
    for capture in case.get("captures", []):
        require(Path(capture["file"]).name == capture["file"], "Guide capture escaped sibling directory")
        experiment.readback(report_path, case, capture["file"], capture["bytes"], capture["format"])
    log = "\n".join((destination / name).read_text(errors="replace").lower() for name in ("stdout.log", "stderr.log"))
    for marker in (
        "initial material compilation failed",
        "displaying the error material",
        "validation error:",
        "validation error [",
        "validation error (",
        "validation error count: 1",
        "vuid-",
    ):
        require(marker not in log, f"Runtime validation/error marker found ({marker}) in {destination}")
    recipe_dir = destination / "recipes" / spec["id"]
    if not recipe_dir.is_dir():
        recipe_dir = destination / "recipes"
    return {
        "report": str(report_path),
        "report_sha256": digest(report_path),
        "xml_sha256": digest(destination / "Tests.xml"),
        "process": process,
        "recipes": recipe_evidence(recipe_dir, bsdf, arm, validation, graph),
        "timings": experiment.gpu_timings(report, configuration),
    }


def compare_runs(left: dict, right: dict, bsdf: str) -> dict:
    import numpy as np

    lp, rp = Path(left["report"]), Path(right["report"])
    a, b = read(lp)["cases"][0], read(rp)["cases"][0]
    require(
        normalized_graph(a["resolvedGraph"], bsdf, left["arm"])
        == normalized_graph(b["resolvedGraph"], bsdf, right["arm"]),
        "Compared graphs differ beyond SER policy",
    )
    for field in ("id", "width", "height", "format", "environment", "scene", "output", "captures"):
        require(a.get(field) == b.get(field), f"Compared workload mismatch on field {field}")
    require(left["recipes"]["device"] == right["recipes"]["device"], "Device/driver/validation mismatch")
    require(left["recipes"]["unrelated"] == right["recipes"]["unrelated"], "Non-target PSO changed across SER arms")
    vkgltf_ser.require_shared_hit_stages(left["recipes"]["target"]["shaders"], right["recipes"]["target"]["shaders"])

    comparisons = []
    for capture in [None, *a.get("captures", [])]:
        args = (capture["file"], capture["bytes"], capture["format"]) if capture else ()
        av, bv = experiment.readback(lp, a, *args), experiment.readback(rp, b, *args)
        require(av.shape == bv.shape, "Readback shape mismatch")
        error = np.abs(av - bv)
        guide = capture is not None and capture["output"] != a["output"]
        filename = capture["file"] if capture else a["image"]
        lbytes = (lp.parent / filename).read_bytes()
        rbytes = (rp.parent / filename).read_bytes()
        exact = lbytes == rbytes
        max_ulp = 0
        if not exact and len(lbytes) == len(rbytes):
            if len(lbytes) == av.size * 4:
                ai = np.frombuffer(lbytes, dtype="<u4")
                bi = np.frombuffer(rbytes, dtype="<u4")
                ao = np.where((ai & 0x80000000) != 0, (~ai & 0xFFFFFFFF), ai | 0x80000000).astype(np.int64)
                bo = np.where((bi & 0x80000000) != 0, (~bi & 0xFFFFFFFF), bi | 0x80000000).astype(np.int64)
                max_ulp = int(np.abs(ao - bo).max(initial=0))
            elif len(lbytes) == av.size * 2:
                ai = np.frombuffer(lbytes, dtype="<u2")
                bi = np.frombuffer(rbytes, dtype="<u2")
                ao = np.where((ai & 0x8000) != 0, (~ai & 0xFFFF), ai | 0x8000).astype(np.int64)
                bo = np.where((bi & 0x8000) != 0, (~bi & 0xFFFF), bi | 0x8000).astype(np.int64)
                max_ulp = int(np.abs(ao - bo).max(initial=0))
        bound = 0.0 if guide else ABSOLUTE + RELATIVE * np.abs(av)
        strict = exact if guide else bool(np.all(error <= bound))
        comparisons.append(
            {
                "output": f"{capture['output']}@{capture['frame']}" if capture else "final HDR",
                "guide": guide,
                "byte_exact": exact,
                "strict_equivalent": strict,
                "max_absolute_error": float(error.max(initial=0.0)),
                "max_ulp": max_ulp,
                "rmse": float(np.sqrt(np.mean(error * error))),
                "differing_components": int(np.count_nonzero(error)),
                "failed_components": int(np.count_nonzero(error > bound)),
            }
        )
    return {
        "qualified": all(c["strict_equivalent"] for c in comparisons),
        "all_guides_byte_exact": all(c["byte_exact"] for c in comparisons if c["guide"]),
        "hdr_byte_exact": all(c["byte_exact"] for c in comparisons if not c["guide"]),
        "max_hdr_abs_error": max((c["max_absolute_error"] for c in comparisons if not c["guide"]), default=0.0),
        "readbacks": comparisons,
    }


def _relative_spread_percent(values: list[float]) -> float:
    med = statistics.median(values)
    require(math.isfinite(med) and med > 0.0, "Positive finite median required")
    return 100.0 * (max(values) - min(values)) / med


def summarize_timing_verdicts(case_summaries: dict[str, dict]) -> dict[str, object]:
    """Derive explicit machine-checkable AC3 decisions from same-cycle ABBA timing summaries."""
    shadow_results = {}
    main_vs_off_results = {}
    full_vs_off_results = {}
    for case_id, data in case_summaries.items():
        pass_data = data["metrics"]["pass_ms"]
        shadow_results[case_id] = pass_data["contrasts"]["main_only_vs_full"]
        main_vs_off_results[case_id] = pass_data["contrasts"]["main_only_vs_off"]
        full_vs_off_results[case_id] = pass_data["contrasts"]["full_vs_off"]

    # AC3 primary question: should shadow SER be cancelled (MainOnly vs Full)?
    mixed_shadow = shadow_results.get("Mixed4")
    all_shadow_non_regressing = all(
        c["paired_median_percent"] <= 2.0 for c in shadow_results.values()
    )
    any_shadow_clear_win = any(
        c["exceeds_noise"] and c["paired_median_percent"] < -2.0 for c in shadow_results.values()
    )
    any_shadow_clear_loss = any(
        c["exceeds_noise"] and c["paired_median_percent"] > 2.0 for c in shadow_results.values()
    )
    if (
        mixed_shadow is not None
        and mixed_shadow["exceeds_noise"]
        and mixed_shadow["paired_median_percent"] < -2.0
        and all_shadow_non_regressing
    ) or (any_shadow_clear_win and all_shadow_non_regressing):
        shadow_verdict = "cancel_shadow_ser"
    elif any_shadow_clear_loss and all(c["paired_median_percent"] >= -2.0 for c in shadow_results.values()):
        shadow_verdict = "keep_shadow_ser"
    else:
        shadow_verdict = "no_clear_shadow_ser_win"

    # Secondary question: does either SER policy beat SER-off in the same cycle?
    main_slower_all = all(c["paired_median_percent"] > 2.0 for c in main_vs_off_results.values())
    full_slower_all = all(c["paired_median_percent"] > 2.0 for c in full_vs_off_results.values())
    main_beats_any = any(c["exceeds_noise"] and c["paired_median_percent"] < -2.0 for c in main_vs_off_results.values())
    main_regresses_any = any(c["paired_median_percent"] > 2.0 for c in main_vs_off_results.values())
    if main_slower_all and full_slower_all:
        overall_verdict = "retire_ser_slower_than_off"
    elif main_beats_any and not main_regresses_any:
        overall_verdict = "retain_main_only_ser_diagnostic"
    elif main_beats_any and main_regresses_any:
        overall_verdict = "workload_dependent_diagnostic_only"
    else:
        overall_verdict = "no_clear_ser_win_over_off"

    return {
        "shadow_ser_verdict": shadow_verdict,
        "overall_ser_verdict": overall_verdict,
        "pass_ms_main_only_vs_full_percent": {
            cid: round(c["paired_median_percent"], 4) for cid, c in shadow_results.items()
        },
        "pass_ms_main_only_vs_off_percent": {
            cid: round(c["paired_median_percent"], 4) for cid, c in main_vs_off_results.items()
        },
        "pass_ms_full_vs_off_percent": {
            cid: round(c["paired_median_percent"], 4) for cid, c in full_vs_off_results.items()
        },
    }


def analyze_gpu_stage(output: Path, prepared: Path, bsdf: str, stage: str, selected: list[str]) -> dict:
    configs = {arm: read(prepared / f"{stage}-{arm}.json") for arm in ARM_NAMES}
    cases = [c for c in configs["Off"]["cases"] if c["id"] in selected]
    runs, same_arm, comparisons = [], [], []
    stable = {}
    for case_id, block, arm in schedule_for(stage, cases):
        destination = output / case_id / f"block-{block:02}-{arm}"
        expected = copy.deepcopy(configs[arm])
        expected["cases"] = [c for c in expected["cases"] if c["id"] == case_id]
        expected["cases"][0]["graph"] = str((prepared / expected["cases"][0]["graph"]).resolve())
        require(read(destination / "Cases.json") == expected, f"Captured Cases.json drifted: {destination}")
        run = {"case": case_id, "block": block, "arm": arm, **inspect_run(destination, expected, bsdf, arm, stage == "correctness", prepared)}
        if (case_id, arm) in stable:
            traversal.require_stable_recipes(stable[case_id, arm], run)
            same_arm.append({"case": case_id, "block": block, "arm": arm, **compare_runs(stable[case_id, arm], run, bsdf)})
        else:
            stable[case_id, arm] = run
        runs.append(run)

    blocks = len(CORRECTNESS_ORDER if stage == "correctness" else TIMING_ORDER)
    contrast_pairs = (
        ("full_vs_off", "Off", "Full"),
        ("main_only_vs_off", "Off", "MainOnly"),
        ("main_only_vs_full", "Full", "MainOnly"),
    )
    for case_id in [c["id"] for c in cases]:
        for block in range(blocks):
            for label, left_arm, right_arm in contrast_pairs:
                left = next(r for r in runs if (r["case"], r["block"], r["arm"]) == (case_id, block, left_arm))
                right = next(r for r in runs if (r["case"], r["block"], r["arm"]) == (case_id, block, right_arm))
                metrics = {}
                if stage == "timing":
                    for metric in METRICS:
                        av = left["timings"][case_id][metric]["median"]
                        bv = right["timings"][case_id][metric]["median"]
                        metrics[metric] = {"left_ms": av, "right_ms": bv, "percent": 100.0 * (bv / av - 1.0)}
                comparisons.append(
                    {
                        "case": case_id,
                        "block": block,
                        "contrast": label,
                        "left": left_arm,
                        "right": right_arm,
                        **compare_runs(left, right, bsdf),
                        "metrics": metrics,
                    }
                )

    qualified = all(c["qualified"] for c in same_arm + comparisons)
    result: dict[str, object] = {
        "runs": runs,
        "same_arm_readbacks": same_arm,
        "comparisons": comparisons,
        "correctness_qualified": qualified,
    }
    if stage == "timing":
        case_summaries = {}
        for case_id in [c["id"] for c in cases]:
            metrics_summary = {}
            for metric in METRICS:
                arm_stats = {}
                for arm in ARM_NAMES:
                    vals = [
                        r["timings"][case_id][metric]["median"]
                        for r in runs
                        if r["case"] == case_id and r["arm"] == arm
                    ]
                    arm_stats[arm] = {
                        "process_medians_ms": vals,
                        "median_ms": statistics.median(vals),
                        "min_ms": min(vals),
                        "max_ms": max(vals),
                        "relative_range_percent": _relative_spread_percent(vals),
                    }
                contrasts_summary = {}
                for label, left_arm, right_arm in contrast_pairs:
                    paired = [
                        c["metrics"][metric]["percent"]
                        for c in comparisons
                        if c["case"] == case_id and c["contrast"] == label
                    ]
                    med_pct = statistics.median(paired)
                    same_sign = all(v > 0.0 for v in paired) or all(v < 0.0 for v in paired)
                    noise_floor = max(
                        arm_stats[left_arm]["relative_range_percent"],
                        arm_stats[right_arm]["relative_range_percent"],
                    )
                    contrasts_summary[label] = {
                        "left": left_arm,
                        "right": right_arm,
                        "block_paired_percent": paired,
                        "paired_median_percent": med_pct,
                        "paired_min_percent": min(paired),
                        "paired_max_percent": max(paired),
                        "all_blocks_same_sign": same_sign,
                        "max_arm_spread_percent": noise_floor,
                        "exceeds_noise": bool(same_sign and abs(med_pct) > noise_floor),
                    }
                metrics_summary[metric] = {"arms": arm_stats, "contrasts": contrasts_summary}
            case_summaries[case_id] = {"metrics": metrics_summary}
        result["case_summaries"] = case_summaries
        result["verdict"] = summarize_timing_verdicts(case_summaries)
    return result


def export_recipes_plan(correctness_dir: Path, analysis: dict, bsdf: str) -> dict:
    """Build RecipesPlan.json from captured block-0 correctness RT pipeline recipes."""
    roles = {}
    for role, case_id in ROLE_CASES.items():
        role_arms = {}
        for arm in ARM_NAMES:
            run = next(
                (r for r in analysis["runs"] if (r["case"], r["block"], r["arm"]) == (case_id, 0, arm)),
                None,
            )
            if run is None:
                continue
            target_rec = next(rec for rec in run["recipes"]["records"] if rec["target"])
            stages = {
                stage_name: expected_stage_request(bsdf, role, arm, stage_name)
                for stage_name in traversal.RT_STAGES
            }
            role_arms[arm] = {
                "recipe": target_rec["manifest"],
                "recipe_sha256": target_rec["manifest_sha256"],
                "expected_pso_hash": target_rec["identity"]["expected_pso_hash"],
                "raygen_spirv_bytes": target_rec["identity"]["shaders"]["ray_generation"]["spirv_bytes"],
                "raygen_opcodes": target_rec["identity"]["shaders"]["ray_generation"]["opcodes"],
                "stages": stages,
            }
        if set(role_arms) == set(ARM_NAMES):
            roles[role] = role_arms
    plan = {
        "schema_version": 1,
        "experiment": "ser_shadow_policy_ab",
        "bsdf": bsdf,
        "correctness_dir": str(correctness_dir.resolve()),
        "roles": roles,
    }
    save(correctness_dir / "RecipesPlan.json", plan)
    return plan


def run_gpu_stage(args: argparse.Namespace, stage: str) -> dict:
    prepared = args.prepared.resolve(strict=True)
    executable = args.executable.resolve(strict=True)
    output = args.output_dir.resolve()
    require(not output.exists(), f"Output directory must not exist: {output}")
    require(math.isfinite(args.timeout) and 0 < args.timeout <= 7200, "Timeout must be in (0, 7200]")
    meta = verify_prepared(prepared)
    bsdf = meta["bsdf"]
    build_type = detect_build_type(executable)
    if stage == "timing":
        require(build_type.lower() != "debug", "GPU timing forbids Debug builds (use Release or RelWithDebInfo)")

    configs = {arm: read(prepared / f"{stage}-{arm}.json") for arm in ARM_NAMES}
    all_cases = [c["id"] for c in configs["Off"]["cases"]]
    selected = args.case or all_cases
    require(selected and len(set(selected)) == len(selected) and set(selected) <= set(all_cases), "Invalid --case filter")
    cases = [c for c in configs["Off"]["cases"] if c["id"] in selected]
    selected = [c["id"] for c in cases]

    environment, removed = traversal.clean_environment()
    with traversal.experiment_lock(output):
        output.mkdir(parents=True)
        shutil.copy2(__file__, output / "SERShadowPolicyAB.py")
        summary: dict[str, object] = {
            "schema_version": 1,
            "experiment": "ser_shadow_policy_ab",
            "status": "running",
            "stage": stage,
            "bsdf": bsdf,
            "build_type": build_type,
            "executable": str(executable),
            "prepared": str(prepared),
            "prepared_manifest_sha256": digest(prepared / "Manifest.json"),
            "arms": meta["arms"],
            "selected_cases": selected,
            "schedule": [list(item) for item in schedule_for(stage, cases)],
            "process_records": [],
            "absolute_tolerance": ABSOLUTE,
            "relative_tolerance": RELATIVE,
            "guide_comparison": "raw-byte-exact",
            "environment": {k: v for k, v in environment.items() if k.startswith(("METALLIC_", "VK_"))},
            "removed_environment": removed,
        }
        save(output / "Summary.json", summary)
        try:
            for case_id, block, arm in schedule_for(stage, cases):
                destination = output / case_id / f"block-{block:02}-{arm}"
                destination.mkdir(parents=True)
                config = copy.deepcopy(configs[arm])
                config["cases"] = [c for c in config["cases"] if c["id"] == case_id]
                config["cases"][0]["graph"] = str((prepared / config["cases"][0]["graph"]).resolve())
                save(destination / "Cases.json", config)
                env = dict(
                    environment,
                    METALLIC_MATERIAL_BASELINE_CASES=str(destination / "Cases.json"),
                    METALLIC_PIPELINE_RECIPE_DIRECTORY=str(destination / "recipes"),
                    METALLIC_PSO_CACHE_DIRECTORY=str(output / "application-pso-cache" / arm),
                )
                command = [
                    str(executable),
                    "--gtest_filter=RHIRendering.material_phase0_baseline",
                    "--rhi-bindless",
                    "--rhi-validation" if stage == "correctness" else "--rhi-no-validation",
                    "--output-dir",
                    str(destination),
                    f"--gtest_output=xml:{destination / 'Tests.xml'}",
                ]
                print(f"[SERShadowPolicyAB] {bsdf}/{stage}/{case_id}/block-{block:02}-{arm}", flush=True)
                process = traversal.child(command, env, destination, args.timeout)
                summary["process_records"].append({"case": case_id, "block": block, "arm": arm, "process": process})
                save(output / "Summary.json", summary)
                inspect_run(destination, config, bsdf, arm, stage == "correctness", prepared)
            analysis = analyze_gpu_stage(output, prepared, bsdf, stage, selected)
            summary["analysis"] = analysis
            summary["status"] = "passed" if analysis["correctness_qualified"] else "numeric_failure"
            if stage == "correctness":
                summary["recipes_plan"] = export_recipes_plan(output, analysis, bsdf)
        except BaseException as err:
            summary["status"] = "failed"
            summary["error"] = f"{type(err).__name__}: {err}"
            raise
        finally:
            save(output / "Summary.json", summary)
            seal(output)
    return verify_stage(output, allow_numeric_failure=True)


def summarize_compile_or_native(rows: list[dict], roles: list[str]) -> dict:
    result = {}
    for role in roles:
        values = {}
        for arm in ARM_NAMES:
            selected = [r["value_ms"] for r in rows if r["role"] == role and r["arm"] == arm]
            require(
                len(selected) == len(COMPILE_NATIVE_ORDER)
                and all(math.isfinite(v) and v > 0.0 for v in selected),
                f"Expected {len(COMPILE_NATIVE_ORDER)} positive finite samples for {role}/{arm}",
            )
            values[arm] = selected
        contrasts = {}
        for label, left_arm, right_arm in (
            ("full_vs_off", "Off", "Full"),
            ("main_only_vs_off", "Off", "MainOnly"),
            ("main_only_vs_full", "Full", "MainOnly"),
        ):
            paired = [100.0 * (b / a - 1.0) for a, b in zip(values[left_arm], values[right_arm])]
            contrasts[label] = {
                "left": left_arm,
                "right": right_arm,
                "block_paired_percent": paired,
                "paired_median_percent": statistics.median(paired),
                "paired_min_percent": min(paired),
                "paired_max_percent": max(paired),
            }
        result[role] = {
            "values_ms": values,
            "medians_ms": {arm: statistics.median(vals) for arm, vals in values.items()},
            "min_ms": {arm: min(vals) for arm, vals in values.items()},
            "max_ms": {arm: max(vals) for arm, vals in values.items()},
            "contrasts": contrasts,
        }
    return result


def run_compile_or_native(args: argparse.Namespace, mode: str) -> dict:
    require(mode in ("compile", "native"), f"Unknown mode: {mode}")
    plan_path = args.plan.resolve(strict=True)
    executable = args.executable.resolve(strict=True)
    output = args.output_dir.resolve()
    require(not output.exists(), f"Output directory must not exist: {output}")
    require(math.isfinite(args.timeout) and 0 < args.timeout <= 7200, "Timeout must be in (0, 7200]")

    plan = read(plan_path)
    require(
        plan.get("schema_version") == 1
        and plan.get("experiment") == "ser_shadow_policy_ab"
        and plan.get("bsdf") in VALID_BSDFS
        and isinstance(plan.get("roles"), dict)
        and plan["roles"],
        "Invalid RecipesPlan.json",
    )
    bsdf = plan["bsdf"]
    roles = sorted(plan["roles"].keys())
    identities = {}
    for role in roles:
        require(set(plan["roles"][role]) == set(ARM_NAMES), f"Role {role} must have Off/Full/MainOnly")
        identities[role] = {}
        for arm in ARM_NAMES:
            item = plan["roles"][role][arm]
            rec_path = Path(item["recipe"]).resolve(strict=True)
            require(digest(rec_path) == item["recipe_sha256"], f"Recipe SHA-256 changed: {role}/{arm}")
            ident = native.recipe_identity(rec_path, "ray_tracing")
            require(ident["recipe"]["expected_pso_hash"] == item["expected_pso_hash"], f"PSO hash changed: {role}/{arm}")
            identities[role][arm] = ident

    environment, removed = traversal.clean_environment()
    environment["METALLIC_VK_INTERNAL_PIPELINE_CACHE"] = "disabled"
    with traversal.experiment_lock(output):
        output.mkdir(parents=True)
        shutil.copy2(__file__, output / "SERShadowPolicyAB.py")
        save(output / "RecipesPlan.json", plan)
        summary: dict[str, object] = {
            "schema_version": 1,
            "experiment": "ser_shadow_policy_ab",
            "status": "running",
            "stage": mode,
            "bsdf": bsdf,
            "executable": str(executable),
            "plan_path": str(plan_path),
            "roles": roles,
            "orders": [list(row) for row in COMPILE_NATIVE_ORDER],
            "rows": [],
            "scope": (
                "Pure native vkCreateRayTracingPipelinesKHR (empty VkPipelineCache, controllable driver cache disabled)."
                if mode == "native"
                else "Sum of 4 sequential fresh slangc process wall times (ray_generation + miss + closest_hit + any_hit)."
            ),
            "environment": {k: v for k, v in environment.items() if k.startswith(("METALLIC_", "VK_"))},
            "removed_environment": removed,
        }
        save(output / "Summary.json", summary)
        try:
            for block, order in enumerate(COMPILE_NATIVE_ORDER):
                for role in roles:
                    for arm in order:
                        destination = output / f"{block:02}-{role}-{arm}"
                        ident = identities[role][arm]
                        print(f"[SERShadowPolicyAB] {bsdf}/{mode}/{block:02}/{role}/{arm}", flush=True)
                        if mode == "native":
                            command = [
                                str(executable),
                                "--recipe-file",
                                ident["path"],
                                "--iterations",
                                "1",
                                "--pipeline-cache",
                                "empty",
                                "--debug-mode",
                                "disabled",
                                "--output-dir",
                                str(destination),
                            ]
                            process, report = native.run_process(command, environment, destination, args.timeout)
                            sample = driver.single_sample(report, native=True)
                            summary.setdefault("device", report["device"])
                            driver.verify_measurement(
                                report, driver.shader_identity(report, sample), summary["device"], disabled=True
                            )
                            pipeline = sample["pipeline"]
                            require(
                                pipeline["pso_hash"] == native.expected_pso_hash(ident["recipe"]),
                                f"Replayed PSO hash mismatch for {role}/{arm}",
                            )
                            require(
                                not any(
                                    pipeline.get(k, False)
                                    for k in (
                                        "native_cache_hit",
                                        "metadata_hit",
                                        "native_object_reused",
                                        "native_binary_cache_hit",
                                        "native_binary_driver_rejected",
                                    )
                                ),
                                f"Native pipeline cache contamination for {role}/{arm}",
                            )
                            row = {
                                "block": block,
                                "role": role,
                                "arm": arm,
                                "directory": destination.name,
                                "process": process,
                                "pso_hash": pipeline["pso_hash"],
                                "value_ms": pipeline["native_create_ms"],
                            }
                        else:
                            stages = {}
                            for stage_name in traversal.RT_STAGES:
                                stage = ident["recipe"]["shaders"][stage_name]
                                stage_dir = destination / stage_name
                                req_cfg = copy.deepcopy(plan["roles"][role][arm]["stages"][stage_name])
                                req_cfg.pop("module", None)
                                req_cfg.pop("entry", None)
                                cmd = ser_compile.compile_command(executable, stage, req_cfg, stage_dir / "shader.spv")
                                stages[stage_name] = ser_compile.compile_stage(
                                    cmd,
                                    stage_dir,
                                    args.timeout,
                                    Path(ident["path"]).parent / stage["spirv_file"],
                                    environment,
                                )
                            row = {
                                "block": block,
                                "role": role,
                                "arm": arm,
                                "directory": destination.name,
                                "stages": stages,
                                "value_ms": sum(s["wall_ms"] for s in stages.values()),
                                "all_stages_match_runtime_spirv": all(
                                    s["matches_runtime_spirv"] for s in stages.values()
                                ),
                            }
                        summary["rows"].append(row)
                        save(output / "Summary.json", summary)
            summary["statistics"] = summarize_compile_or_native(summary["rows"], roles)
            if mode == "compile":
                matching = all(r["all_stages_match_runtime_spirv"] for r in summary["rows"])
                summary["production_attribution_qualified"] = matching
                summary["status"] = "passed" if matching else "bytecode_mismatch"
            else:
                summary["status"] = "passed"
        except BaseException as err:
            summary["status"] = "failed"
            summary["error"] = f"{type(err).__name__}: {err}"
            raise
        finally:
            save(output / "Summary.json", summary)
            seal(output)
    return verify_stage(output, allow_bytecode_mismatch=True)


def verify_stage(directory: Path, *, allow_numeric_failure: bool = False, allow_bytecode_mismatch: bool = False) -> dict:
    directory = Path(directory).resolve(strict=True)
    if (directory / "Prepared.json").is_file():
        return verify_prepared(directory)
    verify_seal(directory)
    summary = read(directory / "Summary.json")
    require(summary.get("experiment") == "ser_shadow_policy_ab", "Unknown experiment summary")
    status = summary.get("status")
    ok_statuses = {"passed"}
    if allow_numeric_failure:
        ok_statuses.add("numeric_failure")
    if allow_bytecode_mismatch:
        ok_statuses.add("bytecode_mismatch")
    require(status in ok_statuses, f"Unverified or failed stage status: {status}")
    stage = summary.get("stage")
    if stage in ("correctness", "timing"):
        prepared = Path(summary["prepared"])
        verify_prepared(prepared)
        require(digest(prepared / "Manifest.json") == summary["prepared_manifest_sha256"], "Prepared manifest changed")
        recomputed = analyze_gpu_stage(directory, prepared, summary["bsdf"], stage, summary["selected_cases"])
        require(recomputed == summary["analysis"], "Recomputed GPU analysis differs from recorded summary")
    elif stage in ("compile", "native"):
        recomputed = summarize_compile_or_native(summary["rows"], summary["roles"])
        require(recomputed == summary["statistics"], "Recomputed compile/native statistics differ from summary")
    else:
        raise ValueError(f"Unknown stage in Summary.json: {stage}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Create sealed self-contained SER shadow-policy fixtures")
    p_prep.add_argument("--output-dir", type=Path, required=True)
    p_prep.add_argument("--bsdf", choices=VALID_BSDFS, default="vkGltf")

    for name in ("correctness", "timing"):
        p_gpu = sub.add_parser(name, help=f"Run GPU {name} stage")
        p_gpu.add_argument("--prepared", type=Path, required=True)
        p_gpu.add_argument("--executable", type=Path, required=True)
        p_gpu.add_argument("--output-dir", type=Path, required=True)
        p_gpu.add_argument("--case", action="append", choices=CASES)
        p_gpu.add_argument("--timeout", type=float, default=900.0)

    for name in ("compile", "native"):
        p_cn = sub.add_parser(name, help=f"Run AC4 {name} measurement from correctness RecipesPlan.json")
        p_cn.add_argument("--plan", type=Path, required=True)
        p_cn.add_argument("--executable", type=Path, required=True)
        p_cn.add_argument("--output-dir", type=Path, required=True)
        p_cn.add_argument("--timeout", type=float, default=600.0)

    p_ver = sub.add_parser("verify", help="Verify a sealed prepare/correctness/timing/compile/native directory")
    p_ver.add_argument("directory", type=Path)
    p_ver.add_argument("--allow-numeric-failure", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.output_dir, bsdf=args.bsdf)
        print(json.dumps({"status": "prepared", "bsdf": result["bsdf"], "cases": result["cases"]}, indent=2))
    elif args.command in ("correctness", "timing"):
        result = run_gpu_stage(args, args.command)
        payload = {"status": result["status"], "stage": result["stage"], "bsdf": result["bsdf"]}
        if "verdict" in result.get("analysis", {}):
            payload["verdict"] = result["analysis"]["verdict"]
        print(json.dumps(payload, indent=2))
    elif args.command in ("compile", "native"):
        result = run_compile_or_native(args, args.command)
        print(json.dumps({"status": result["status"], "stage": result["stage"], "statistics": result["statistics"]}, indent=2))
    elif args.command == "verify":
        result = verify_stage(args.directory, allow_numeric_failure=args.allow_numeric_failure)
        print(json.dumps({"status": result.get("status", "prepared"), "stage": result.get("stage", "prepare")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
