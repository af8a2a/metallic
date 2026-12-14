"""Read-only M5 material scheduling observation (AC1/AC2) and equal-workload Wavefront vs Fused A/B (AC3).

Reuses the existing MaterialBaseline RenderGraph harness and MetallicShaderPipelineBench
recipe replay without modifying production rendering defaults or adding synthetic shader stubs.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

TOOLS_PERF_DIR = Path(__file__).resolve().parent
if str(TOOLS_PERF_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_PERF_DIR))

import PreparePathTraceQueries as pt_queries
import RunShaderPipelineDriver as driver


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "metallic-material-scheduling-observation-v1"
ABSOLUTE_HDR_TOLERANCE = 2e-5
RELATIVE_HDR_TOLERANCE = 2e-5

CLASSIFICATION_LOG_RE = re.compile(
    r"\[MaterialClosureClassification\]\s+"
    r"generation=(\d+)\s+programs=(\d+)\s+families=(\d+)\s+"
    r"backgroundPrograms=(\d+)\s+mode=([^\s]+)"
)

DEFERRED_MATERIAL_MODULES = frozenset({
    "Features/VisibilityBuffer/VisibilityBufferDeferred",
})
DEFERRED_MATERIAL_ENTRIES = frozenset({
    "visibilityBufferDeferredBinnedMain",
    "visibilityBufferDeferredMain",
})
DEFERRED_CPU_SECTIONS = ("Material classification", "Deferred shading")
FUSED_PT_CPU_SECTIONS = ("Path trace shading",)
WAVEFRONT_PT_CPU_SECTIONS = (
    "Wavefront reset init",
    "Wavefront primary guides",
    "Wavefront reset",
    "Wavefront intersect",
    "Wavefront shade",
)

# Machine-checkable M5 re-evaluation thresholds (documented alongside Phase 11 payload budget).
M5_TRIGGER_THRESHOLDS = {
    "packedClosureMaxPayloadBytes": 96,
    "phase11MeasuredPayloadMiBAt1024x512": 48.0,
    "phase11MeasuredTotalExtraMiBAt1024x512": 50.125,
    "minProgramsForSplitReview": 16,
    "minProgramToFamilyRatio": 4.0,
    "minMaterialSpirvBytes": 16 * 1024 * 1024,
    "minPsoCreateTotalMs": 5000.0,
    "minMaterialPassGpuMs": 2.0,
    "minMaterialPassGraphShare": 0.50,
}

# Four shipped production scenes spanning builtin 1:1 OpenPBR, multi-program Cloth with MASK
# coverage, 8-program DualSlab Clearcoat, and 12-program multi-family Substance Slab graphs.
OBSERVATION_SCENES = (
    {
        "id": "OpenPBRDefault",
        "scene": "Asset/LookDev/OpenPbrDefault/OpenPbrDefault.gltf",
        "camera": {
            "eye": [0.0, 1.0478609688580036, 3.6447348222404337],
            "center": [-0.05485051870346069, 1.0478609688580036, -0.06448951363563538],
            "up": [0.0, 1.0, 0.0],
            "fovDegrees": 60.0,
            "projection": "perspective",
            "znear": 0.05,
            "zfar": 100.0,
        },
        "description": "1 builtin OpenPBR material (1:1 baseline)",
    },
    {
        "id": "ClothShowcase",
        "scene": "Asset/LookDev/ClothShowcase/ClothShowcase.metallic_scene.json",
        "camera": {
            "eye": [0.0, 3.35, 9.8],
            "center": [0.0, 1.97, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fovDegrees": 32.09,
            "projection": "perspective",
            "znear": 0.05,
            "zfar": 100.0,
        },
        "description": "8 procedural Cloth MaterialGraph programs including MASK coverage",
    },
    {
        "id": "ClearcoatShowcase",
        "scene": "Asset/LookDev/ClearcoatShowcase/ClearcoatShowcase.metallic_scene.json",
        "camera": {
            "eye": [0.0, 2.95, 9.6],
            "center": [0.0, 1.08, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fovDegrees": 30.94,
            "projection": "perspective",
            "znear": 0.05,
            "zfar": 100.0,
        },
        "description": "8 procedural DualSlab Clearcoat MaterialGraph programs",
    },
    {
        "id": "SubstanceShowcase",
        "scene": "Asset/LookDev/SubstanceShowcase/SubstanceShowcase.metallic_scene.json",
        "camera": {
            "eye": [0.0, 3.4, 12.6],
            "center": [0.0, 3.4, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fovDegrees": 36.67,
            "projection": "perspective",
            "znear": 0.05,
            "zfar": 100.0,
        },
        "description": "12 procedural Substance Slab MaterialGraph programs (SingleSlab + DualSlab)",
    },
)

OBSERVATION_CSV_FIELDS = (
    "scene",
    "process",
    "generation",
    "programs",
    "families",
    "programToFamilyRatio",
    "backgroundPrograms",
    "mode",
    "materialPsoCount",
    "uniqueSpirvCount",
    "uniqueSpirvBytes",
    "totalPsoSpirvBytes",
    "maxProgramSpirvBytes",
    "psoCreateTotalMs",
    "psoCreateMaxMs",
    "materialPassGpuMedianMs",
    "materialClassificationGpuMedianMs",
    "deferredShadingGpuMedianMs",
    "materialPassCpuMedianMs",
    "graphGpuMedianMs",
    "materialPassGraphShare",
    "hdrSha256",
    "anyM5TriggerFired",
)

WAVEFRONT_CSV_FIELDS = (
    "case",
    "bitExactAllOutputs",
    "hdrByteIdentical",
    "guidesByteIdentical",
    "strictCorrectnessQualified",
    "maxHdrAbsoluteError",
    "blocks",
    "fusedGpuPassMedianMs",
    "wavefrontGpuPassMedianMs",
    "gpuPassPairedMedianDeltaPct",
    "gpuPassPairedMinPct",
    "gpuPassPairedMaxPct",
    "gpuPassArmASpreadPct",
    "gpuPassArmBSpreadPct",
    "fusedGraphGpuMedianMs",
    "wavefrontGraphGpuMedianMs",
    "graphGpuPairedMedianDeltaPct",
    "fusedCpuSubmitMedianMs",
    "wavefrontCpuSubmitMedianMs",
    "cpuSubmitPairedMedianDeltaPct",
    "cpuSubmitPairedMinPct",
    "cpuSubmitPairedMaxPct",
    "gpuExceedsNoise",
    "cpuExceedsNoise",
    "verdict",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fnv1a64(data: bytes) -> str:
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def seal_directory(directory: Path) -> dict[str, str]:
    manifest = {
        path.relative_to(directory).as_posix(): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "Manifest.json"
    }
    save_json(directory / "Manifest.json", manifest)
    return manifest


def verify_seal(directory: Path) -> dict[str, str]:
    manifest = read_json(directory / "Manifest.json")
    actual = {
        path.relative_to(directory).as_posix(): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "Manifest.json"
    }
    require(manifest == actual, f"Sealed manifest mismatch in {directory}")
    return manifest


def clean_environment(descriptor_mode: str = "mapped") -> dict[str, str]:
    require(descriptor_mode in ("mapped", "native"), f"Unsupported descriptor mode: {descriptor_mode}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("METALLIC_")}
    require(not env.get("VK_INSTANCE_LAYERS"), "Remove injected VK_INSTANCE_LAYERS before timing")
    env["METALLIC_SLANG_DESCRIPTOR_MODE"] = descriptor_mode
    env["METALLIC_SHADER_DEBUG_MODE"] = "disabled"
    env["METALLIC_NSIGHT_GRAPHICS_CAPTURE"] = "0"
    env["METALLIC_SHADER_CAPTURE_SYMBOLS"] = "0"
    return env


def run_subprocess(command: list[str], env: dict[str, str], destination: Path, timeout: float) -> dict:
    destination.mkdir(parents=True, exist_ok=False)
    record = {
        "command": command,
        "startedUnix": time.time(),
        "exitCode": None,
        "timedOut": False,
    }
    process = None
    with (destination / "stdout.log").open("wb") as stdout, (destination / "stderr.log").open("wb") as stderr:
        try:
            with driver.suppress_windows_error_dialogs():
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
            record["pid"] = process.pid
            save_json(destination / "Process.json", record)
            try:
                record["exitCode"] = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                record["timedOut"] = True
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                    record["terminatedByRunner"] = True
                record["exitCode"] = process.wait(timeout=15)
            record["endedUnix"] = time.time()
            save_json(destination / "Process.json", record)
    require(record["exitCode"] == 0 and not record["timedOut"], f"Process failed or timed out: {destination}")
    return record


def validate_gtest_xml(path: Path, expected_test: str = "material_phase0_baseline") -> None:
    cases = ET.parse(path).findall(".//testcase")
    require(
        len(cases) == 1
        and cases[0].get("name") == expected_test
        and cases[0].get("status") == "run"
        and cases[0].get("result") == "completed"
        and cases[0].find("failure") is None
        and cases[0].find("skipped") is None,
        f"Missing, failed, or skipped GTest case in {path}",
    )


def check_runtime_logs_clean(directory: Path) -> None:
    combined = "\n".join(
        (directory / name).read_text(encoding="utf-8", errors="replace").lower()
        for name in ("stdout.log", "stderr.log")
        if (directory / name).is_file()
    )
    for marker in (
        "initial material compilation failed",
        "displaying the error material",
        "validation error:",
        "validation error [",
        "validation error (",
        "validation error count: 1",
        "vuid-",
    ):
        require(marker not in combined, f"Runtime or Vulkan validation error ({marker}) in {directory}")


def parse_classification_logs(log_text: str) -> list[dict]:
    entries = []
    for match in CLASSIFICATION_LOG_RE.finditer(log_text):
        programs = int(match.group(2))
        families = int(match.group(3))
        entries.append({
            "generation": int(match.group(1)),
            "programs": programs,
            "families": families,
            "backgroundPrograms": int(match.group(4)),
            "mode": match.group(5),
            "programToFamilyRatio": (programs / families) if families > 0 else 0.0,
            "rawLine": match.group(0),
        })
    return entries


def make_deferred_graph(scene_rel_path: str, camera: dict, name: str) -> dict:
    return {
        "version": 1,
        "name": name,
        "nodes": [
            {
                "id": 2,
                "name": "VBuffer",
                "type": "VisibilityBufferPass",
                "position": {"x": 80.0, "y": 440.0},
                "properties": {
                    "path": scene_rel_path,
                    "camera": copy.deepcopy(camera),
                    "cameraSyncGroup": "LookDevComparison",
                    "visualization": "none",
                    "autoLod": False,
                    "lodLevel": 0,
                },
            },
            {
                "id": 3,
                "name": "Deferred",
                "type": "VisibilityBufferDeferredPass",
                "position": {"x": 440.0, "y": 440.0},
                "properties": {
                    "path": scene_rel_path,
                    "bsdf": "openpbr",
                    "outputLinear": True,
                    "materialBinning": True,
                    "programBinning": True,
                    "halfPrecision": True,
                    "exportUpscalerGuides": False,
                    "stochasticTextureFiltering": False,
                    "debugDisableShadows": False,
                    "debugDisableTransmission": False,
                    "debugView": "final",
                },
            },
        ],
        "edges": [
            {"id": 1, "src": "VBuffer.visibility", "dst": "Deferred.visibility"},
            {"id": 2, "src": "VBuffer.depth", "dst": "Deferred.depth"},
            {"id": 3, "src": "VBuffer.rasterInfo", "dst": "Deferred.rasterInfo"},
            {"id": 8, "src": "VBuffer.domain", "dst": "Deferred.domain"},
        ],
        "outputs": ["Deferred.color"],
    }


def make_pathtrace_graph(name: str, scene_path: str, camera: dict, max_depth: int, wavefront: bool) -> dict:
    props = {
        "path": scene_path,
        "camera": copy.deepcopy(camera),
        "samples": 1,
        "maxDepth": max_depth,
        "bsdf": "openpbr",
        "traversalBackend": "rayQuery",
        "accumulate": False,
        "outputLinear": True,
        "exportDenoiserGuides": True,
        "cacheMode": "off",
        "splitPrimaryGuides": False,
        "wavefrontPathTrace": bool(wavefront),
        "rayMaterialQueue": False,
    }
    outputs = ["PathTrace.color", *(f"PathTrace.{g}" for g in pt_queries.GUIDES)]
    return {
        "version": 1,
        "name": name,
        "nodes": [{"id": 1, "name": "PathTrace", "type": "ScenePathTracePass", "properties": props}],
        "edges": [],
        "outputs": outputs,
    }


def normalize_wavefront_graph(graph: dict, *, wavefront: bool) -> dict:
    cloned = copy.deepcopy(graph)
    nodes = [n for n in cloned["nodes"] if n["type"] == "ScenePathTracePass"]
    require(len(nodes) == 1, "Expected exactly one ScenePathTracePass node")
    props = nodes[0]["properties"]
    require(
        props.get("bsdf") == "openpbr"
        and props.get("traversalBackend", "rayQuery") == "rayQuery"
        and props.get("samples") == 1
        and props.get("exportDenoiserGuides") is True
        and props.get("cacheMode") == "off"
        and props.get("splitPrimaryGuides") is False
        and props.get("rayMaterialQueue", False) is False,
        "Unsupported wavefront A/B settings",
    )
    require(
        type(props.get("wavefrontPathTrace")) is bool and props["wavefrontPathTrace"] is wavefront,
        f"Expected wavefrontPathTrace={wavefront}",
    )
    del props["wavefrontPathTrace"]
    return cloned


def prepare(output: Path, *, width: int = 512, height: int = 512, warmup_frames: int = 16, timing_frames: int = 32) -> dict:
    output = Path(output).resolve()
    require(width >= 64 and height >= 64 and warmup_frames >= 4 and timing_frames >= 8, "Invalid dimensions or frame counts")
    output.mkdir(parents=True, exist_ok=False)

    # 1. Production Deferred Scheduling Observation fixtures (AC1 + AC2).
    obs_dir = output / "observation"
    obs_dir.mkdir()
    obs_scenes_meta = []
    frames = warmup_frames + timing_frames + 1
    for scene_spec in OBSERVATION_SCENES:
        scene_path = ROOT / scene_spec["scene"]
        require(scene_path.is_file(), f"Required production scene is missing: {scene_spec['scene']}")
        case_id = scene_spec["id"]
        scene_dir = obs_dir / case_id
        scene_dir.mkdir()
        graph_name = f"{case_id}.json"
        save_json(scene_dir / graph_name, make_deferred_graph(scene_spec["scene"], scene_spec["camera"], f"{case_id}Deferred"))
        case_config = {
            "version": 2,
            "frames": frames,
            "warmupFrames": warmup_frames,
            "timingFrames": timing_frames,
            "cases": [
                {
                    "id": case_id,
                    "graph": graph_name,
                    "scene": scene_spec["scene"],
                    "output": "Deferred.color",
                    "width": width,
                    "height": height,
                    "samplesPerFrame": 1,
                    "requireEnvironment": True,
                    "requiredTiming": ["Deferred", "Deferred shading"],
                    "cpuTimingSections": list(DEFERRED_CPU_SECTIONS),
                }
            ],
        }
        save_json(scene_dir / "Cases.json", case_config)
        obs_scenes_meta.append({
            "id": case_id,
            "scene": scene_spec["scene"],
            "description": scene_spec["description"],
            "casesFile": f"observation/{case_id}/Cases.json",
        })

    # 2. Equal-workload Wavefront vs Fused PathTrace A/B fixtures (AC3).
    wf_dir = output / "wavefront"
    wf_dir.mkdir()
    generated_dir = wf_dir / "generated"
    generated_dir.mkdir()
    opaque_scene = pt_queries.room(generated_dir / "Opaque", False)
    mixed_scene = pt_queries.room(generated_dir / "Mixed", True)

    env_room = "Asset/LookDev/OpenPbrDefault/san_giuseppe_bridge_split.hdr"
    env_game = "Asset/ABeautifulGame/environment.hdr"
    game_scene = "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"
    substance_scene = "Asset/LookDev/SubstanceShowcase/SubstanceShowcase.metallic_scene.json"
    for required_rel in (env_room, env_game, game_scene, substance_scene):
        require((ROOT / required_rel).is_file(), f"Required tracked asset missing: {required_rel}")

    room_cam = {
        "eye": [0.0, 0.3, 4.5],
        "center": [0.0, 0.3, 0.0],
        "up": [0.0, 1.0, 0.0],
        "fovDegrees": 55.0,
        "projection": "perspective",
        "znear": 0.001,
        "zfar": 100.0,
    }
    game_cam = {
        "eye": [0.0, 0.41999998688697815, 1.149999976158142],
        "center": [0.0, 0.07500000298023224, 0.0],
        "up": [0.0, 1.0, 0.0],
        "fovDegrees": 45.0,
        "projection": "perspective",
        "znear": 0.001,
        "zfar": 100.0,
    }
    substance_cam = copy.deepcopy(OBSERVATION_SCENES[3]["camera"])

    wf_workloads = (
        {
            "id": "Opaque1",
            "sceneProp": str(opaque_scene),
            "runtimeScene": None,
            "environment": {"path": env_room, "intensity": 1.0, "rotationDegrees": 25.0},
            "camera": room_cam,
            "maxDepth": 12,
            "correctnessSize": 128,
            "perfSize": width,
        },
        {
            "id": "Mixed1",
            "sceneProp": str(mixed_scene),
            "runtimeScene": None,
            "environment": {"path": env_room, "intensity": 1.0, "rotationDegrees": 25.0},
            "camera": room_cam,
            "maxDepth": 12,
            "correctnessSize": 128,
            "perfSize": width,
        },
        {
            "id": "ABeautifulGame",
            "sceneProp": game_scene,
            "runtimeScene": None,
            "environment": {"path": env_game, "intensity": 1.0, "rotationDegrees": 25.0},
            "camera": game_cam,
            "maxDepth": 12,
            "correctnessSize": 256,
            "perfSize": width,
        },
        {
            "id": "SubstanceShowcasePT",
            "sceneProp": substance_scene,
            "runtimeScene": substance_scene,
            "environment": None,
            "camera": substance_cam,
            "maxDepth": 6,
            "correctnessSize": 128,
            "perfSize": width,
        },
    )

    wf_cases_files: dict[str, dict[str, str]] = {"correctness": {}, "performance": {}}
    for stage in ("correctness", "performance"):
        for arm_name, wf_flag in (("fused", False), ("wavefront", True)):
            arm_dir = wf_dir / stage / arm_name
            arm_dir.mkdir(parents=True)
            cases = []
            for spec in wf_workloads:
                graph_name = f"{spec['id']}.json"
                graph = make_pathtrace_graph(spec["id"], spec["sceneProp"], spec["camera"], spec["maxDepth"], wf_flag)
                save_json(arm_dir / graph_name, graph)
                size = spec["correctnessSize"] if stage == "correctness" else spec["perfSize"]
                entry = {
                    "id": spec["id"],
                    "graph": graph_name,
                    "scene": spec["runtimeScene"],
                    "output": "PathTrace.color",
                    "width": size,
                    "height": size,
                    "requireEnvironment": True,
                    "requiredTiming": ["PathTrace", "Wavefront shade" if wf_flag else "Path trace shading"],
                    "cpuTimingSections": list(WAVEFRONT_PT_CPU_SECTIONS if wf_flag else FUSED_PT_CPU_SECTIONS),
                }
                if spec["environment"] is not None:
                    entry["environment"] = copy.deepcopy(spec["environment"])
                if stage == "correctness":
                    moved = copy.deepcopy(spec["camera"])
                    moved["eye"][0] += 0.18
                    entry["useRenderView"] = True
                    entry["captureFrames"] = [8, 9, 10, 11, 12, 13, 14, 15]
                    entry["captureOutputs"] = [f"PathTrace.{g}" for g in pt_queries.GUIDES]
                    entry["guideCameraStep"] = {"node": "PathTrace", "delta": [0.02, 0.0, 0.0]}
                    entry["cameraFrames"] = [{"frame": 11, "node": "PathTrace", "camera": moved}]
                cases.append(entry)
            config = {
                "version": 2,
                "frames": 16 if stage == "correctness" else frames,
                "warmupFrames": 4 if stage == "correctness" else warmup_frames,
                "timingFrames": 4 if stage == "correctness" else timing_frames,
                "cases": cases,
            }
            save_json(arm_dir / "Cases.json", config)
            wf_cases_files[stage][arm_name] = f"wavefront/{stage}/{arm_name}/Cases.json"

    metadata = {
        "protocol": PROTOCOL,
        "schemaVersion": 1,
        "observationWidth": width,
        "observationHeight": height,
        "warmupFrames": warmup_frames,
        "timingFrames": timing_frames,
        "observationScenes": obs_scenes_meta,
        "wavefrontCases": [spec["id"] for spec in wf_workloads],
        "wavefrontFiles": wf_cases_files,
        "thresholds": {
            "hdrAbsolute": ABSOLUTE_HDR_TOLERANCE,
            "hdrRelative": RELATIVE_HDR_TOLERANCE,
            "guides": "raw-byte-exact",
            "m5Triggers": M5_TRIGGER_THRESHOLDS,
        },
    }
    save_json(output / "Prepared.json", metadata)
    seal_directory(output)
    return metadata


def verify_prepared(directory: Path) -> dict:
    directory = Path(directory).resolve()
    verify_seal(directory)
    metadata = read_json(directory / "Prepared.json")
    require(metadata.get("protocol") == PROTOCOL and metadata.get("schemaVersion") == 1, "Invalid Prepared.json protocol")
    require(len(metadata.get("observationScenes", [])) >= 3, "At least 3 production scenes are required for AC1")
    for scene_meta in metadata["observationScenes"]:
        cases_path = directory / scene_meta["casesFile"]
        cfg = read_json(cases_path)
        require(len(cfg["cases"]) == 1 and cfg["cases"][0]["id"] == scene_meta["id"], "Invalid observation Cases.json")
    for stage in ("correctness", "performance"):
        fused_cfg = read_json(directory / metadata["wavefrontFiles"][stage]["fused"])
        wf_cfg = read_json(directory / metadata["wavefrontFiles"][stage]["wavefront"])
        fused_ids = [c["id"] for c in fused_cfg["cases"]]
        wf_ids = [c["id"] for c in wf_cfg["cases"]]
        require(fused_ids == wf_ids == metadata["wavefrontCases"], f"Mismatched wavefront case list in {stage}")
        for left, right in zip(fused_cfg["cases"], wf_cfg["cases"]):
            lg = read_json((directory / metadata["wavefrontFiles"][stage]["fused"]).parent / left["graph"])
            rg = read_json((directory / metadata["wavefrontFiles"][stage]["wavefront"]).parent / right["graph"])
            require(
                normalize_wavefront_graph(lg, wavefront=False) == normalize_wavefront_graph(rg, wavefront=True),
                f"Wavefront graph differs beyond wavefrontPathTrace for {left['id']}",
            )
    return metadata


def inspect_deferred_recipes(recipe_dir: Path) -> dict:
    require(recipe_dir.is_dir(), f"Missing recipe directory: {recipe_dir}")
    recipe_paths = sorted(recipe_dir.glob("*.recipe.json"))
    require(bool(recipe_paths), f"No exported recipes in {recipe_dir}")
    material_recipes = []
    all_recipes = []
    seen_pso = set()
    for path in recipe_paths:
        recipe = read_json(path)
        if recipe.get("pipeline_type") != "compute":
            continue
        stage = recipe.get("shaders", {}).get("compute")
        if not isinstance(stage, dict) or not stage.get("spirv_file"):
            continue
        blob = (path.parent / stage["spirv_file"]).resolve()
        require(blob.is_file() and blob.parent == path.parent.resolve(), f"Missing/escaped SPIR-V blob: {stage['spirv_file']}")
        raw = blob.read_bytes()
        require(len(raw) == stage["spirv_bytes"], f"SPIR-V byte size mismatch in {path.name}")
        require(fnv1a64(raw) == str(stage["input_spirv_hash"]).lower(), f"SPIR-V FNV-1a64 mismatch in {path.name}")
        entry = {
            "recipeFile": path.name,
            "recipePath": str(path),
            "moduleName": stage.get("module_name", ""),
            "entryPoint": stage.get("source_entry_point", ""),
            "spirvBytes": int(stage["spirv_bytes"]),
            "inputSpirvHash": str(stage["input_spirv_hash"]).lower(),
            "spirvSha256": hashlib.sha256(raw).hexdigest(),
            "expectedPsoHash": str(recipe.get("expected_pso_hash", "")),
        }
        all_recipes.append(entry)
        if entry["moduleName"] in DEFERRED_MATERIAL_MODULES and entry["entryPoint"] in DEFERRED_MATERIAL_ENTRIES:
            pso_key = entry["expectedPsoHash"] or path.name
            if pso_key not in seen_pso:
                seen_pso.add(pso_key)
                material_recipes.append(entry)
    require(bool(material_recipes), f"No VisibilityBufferDeferred material recipes found in {recipe_dir}")
    unique_spirv: dict[str, int] = {}
    for item in material_recipes:
        unique_spirv[item["inputSpirvHash"]] = item["spirvBytes"]
    return {
        "materialPsoCount": len(material_recipes),
        "uniqueSpirvCount": len(unique_spirv),
        "uniqueSpirvBytes": sum(unique_spirv.values()),
        "totalPsoSpirvBytes": sum(item["spirvBytes"] for item in material_recipes),
        "maxProgramSpirvBytes": max(item["spirvBytes"] for item in material_recipes),
        "materialRecipes": material_recipes,
        "allComputeRecipeCount": len(all_recipes),
    }


def extract_node_timings(case_report: dict, node_name: str, cpu_sections: tuple[str, ...]) -> dict:
    frames = case_report.get("frames", [])
    require(bool(frames), f"No measured timing frames for {case_report.get('id')}")
    node_gpu = []
    graph_gpu = []
    cpu_sum = []
    section_gpu: dict[str, list[float]] = {}
    for frame in frames:
        g_ms = frame.get("graphMs")
        require(isinstance(g_ms, (int, float)) and math.isfinite(g_ms) and g_ms > 0.0, "Invalid graphMs")
        graph_gpu.append(float(g_ms))
        nodes = [n for n in frame.get("nodes", []) if n.get("name") == node_name]
        require(len(nodes) == 1, f"Expected exactly one {node_name} timing node per frame")
        node = nodes[0]
        n_ms = node.get("gpuMs")
        require(isinstance(n_ms, (int, float)) and math.isfinite(n_ms) and n_ms > 0.0, f"Invalid {node_name} gpuMs")
        node_gpu.append(float(n_ms))
        frame_cpu = 0.0
        saw_cpu = False
        per_frame_sec: dict[str, float] = {}
        for section in node.get("sections", []):
            s_name = section.get("name", "")
            s_gpu = section.get("gpuMs")
            if isinstance(s_gpu, (int, float)) and math.isfinite(s_gpu) and s_gpu >= 0.0:
                per_frame_sec[s_name] = per_frame_sec.get(s_name, 0.0) + float(s_gpu)
            if s_name in cpu_sections and section.get("cpuMs") is not None:
                c_ms = section["cpuMs"]
                require(isinstance(c_ms, (int, float)) and math.isfinite(c_ms) and c_ms >= 0.0, f"Invalid cpuMs on {s_name}")
                frame_cpu += float(c_ms)
                saw_cpu = True
        require(saw_cpu, f"Missing cpuMs on sections {cpu_sections} for {node_name}")
        cpu_sum.append(frame_cpu)
        for s_name, val in per_frame_sec.items():
            section_gpu.setdefault(s_name, []).append(val)
    return {
        "frameCount": len(frames),
        "nodeGpuMedianMs": statistics.median(node_gpu),
        "nodeGpuMinMs": min(node_gpu),
        "nodeGpuMaxMs": max(node_gpu),
        "graphGpuMedianMs": statistics.median(graph_gpu),
        "cpuSubmitMedianMs": statistics.median(cpu_sum),
        "cpuSubmitMinMs": min(cpu_sum),
        "cpuSubmitMaxMs": max(cpu_sum),
        "sectionGpuMedianMs": {k: statistics.median(v) for k, v in sorted(section_gpu.items())},
    }


def evaluate_m5_triggers(row: dict) -> dict:
    t = M5_TRIGGER_THRESHOLDS
    flags = {
        "programCountExceeded": row["programs"] >= t["minProgramsForSplitReview"],
        "programToFamilyRatioExceeded": row["programToFamilyRatio"] >= t["minProgramToFamilyRatio"],
        "materialSpirvBytesExceeded": row["uniqueSpirvBytes"] >= t["minMaterialSpirvBytes"],
        "psoCreateTotalMsExceeded": row["psoCreateTotalMs"] >= t["minPsoCreateTotalMs"],
        "materialPassGpuAndShareExceeded": (
            row["materialPassGpuMedianMs"] >= t["minMaterialPassGpuMs"]
            and row["materialPassGraphShare"] >= t["minMaterialPassGraphShare"]
        ),
    }
    return {"flags": flags, "anyFired": any(flags.values())}


def replay_pso_recipes(
    bench_exe: Path,
    recipes: list[dict],
    pso_dir: Path,
    env_base: dict[str, str],
    driver_cache: str,
    timeout: float,
) -> list[dict]:
    pso_dir.mkdir(parents=True, exist_ok=False)
    env = dict(env_base)
    if driver_cache in ("disabled", "enabled"):
        env["METALLIC_VK_INTERNAL_PIPELINE_CACHE"] = driver_cache
    results = []
    for index, item in enumerate(recipes):
        run_dir = pso_dir / f"pso-{index:02d}-{item['expectedPsoHash'][:12]}"
        cmd = [
            str(bench_exe),
            "--recipe-file",
            item["recipePath"],
            "--iterations",
            "1",
            "--pipeline-cache",
            "empty",
            "--debug-mode",
            "disabled",
            "--output-dir",
            str(run_dir),
        ]
        proc = run_subprocess(cmd, env, run_dir, timeout)
        report = read_json(run_dir / "report.json")
        sample = driver.single_sample(report, native=True)
        pipeline = sample["pipeline"]
        native_ms = pipeline.get("native_create_ms")
        require(isinstance(native_ms, (int, float)) and math.isfinite(native_ms) and native_ms > 0.0, f"Invalid native_create_ms in {run_dir}")
        require(
            not any(
                pipeline.get(k, False)
                for k in ("native_cache_hit", "metadata_hit", "native_object_reused", "native_binary_cache_hit")
            ),
            f"Native PSO cache contamination in {run_dir}",
        )
        replayed_hash = pipeline.get("pso_hash")
        if len(item["expectedPsoHash"]) == 16 and all(c in "0123456789abcdefABCDEF" for c in item["expectedPsoHash"]):
            require(
                isinstance(replayed_hash, int) and replayed_hash == int(item["expectedPsoHash"], 16),
                f"Replayed PSO hash mismatch in {run_dir}: got {replayed_hash!r}, expected {item['expectedPsoHash']}",
            )
        results.append({
            "recipeFile": item["recipeFile"],
            "expectedPsoHash": item["expectedPsoHash"],
            "replayedPsoHash": replayed_hash,
            "spirvBytes": item["spirvBytes"],
            "nativeCreateMs": float(native_ms),
            "directory": run_dir.name,
            "pid": proc.get("pid"),
        })
    return results


def summarize_observation_runs(runs_data: list[dict]) -> dict:
    by_scene: dict[str, list[dict]] = {}
    for row in runs_data:
        by_scene.setdefault(row["scene"], []).append(row)
    repeatability = {}
    for scene_id, rows in by_scene.items():
        rows = sorted(rows, key=lambda r: r["process"])
        require(len(rows) >= 2, f"Need at least 2 consecutive processes for {scene_id}")
        first = rows[0]
        for other in rows[1:]:
            for exact_field in (
                "programs",
                "families",
                "backgroundPrograms",
                "mode",
                "materialPsoCount",
                "uniqueSpirvCount",
                "uniqueSpirvBytes",
                "totalPsoSpirvBytes",
                "hdrSha256",
            ):
                require(
                    other[exact_field] == first[exact_field],
                    f"Consecutive-process mismatch on {scene_id}.{exact_field}: {first[exact_field]} vs {other[exact_field]}",
                )

        def drift_pct(key: str) -> float:
            vals = [r[key] for r in rows]
            med = statistics.median(vals)
            return ((max(vals) - min(vals)) / med * 100.0) if med > 0.0 else 0.0

        repeatability[scene_id] = {
            "processCount": len(rows),
            "exactMetadataAndHdrMatch": True,
            "programs": first["programs"],
            "families": first["families"],
            "programToFamilyRatio": first["programToFamilyRatio"],
            "mode": first["mode"],
            "uniqueSpirvBytes": first["uniqueSpirvBytes"],
            "totalPsoSpirvBytes": first["totalPsoSpirvBytes"],
            "psoCreateTotalMedianMs": statistics.median(r["psoCreateTotalMs"] for r in rows),
            "psoCreateTotalSpreadPct": drift_pct("psoCreateTotalMs"),
            "materialPassGpuMedianMs": statistics.median(r["materialPassGpuMedianMs"] for r in rows),
            "materialPassGpuSpreadPct": drift_pct("materialPassGpuMedianMs"),
            "materialPassCpuMedianMs": statistics.median(r["materialPassCpuMedianMs"] for r in rows),
            "materialPassCpuSpreadPct": drift_pct("materialPassCpuMedianMs"),
            "anyM5TriggerFired": first["anyM5TriggerFired"],
            "m5TriggerFlags": first["m5Triggers"]["flags"],
        }
    return repeatability


def observe(args) -> dict:
    prepared_dir = Path(args.prepared).resolve()
    prepared = verify_prepared(prepared_dir)
    rhi_exe = Path(args.rhi_exe).resolve(strict=True)
    bench_exe = Path(args.bench_exe).resolve(strict=True)
    output = Path(args.output).resolve()
    require(args.runs >= 2, "AC2 requires at least 2 consecutive independent processes")
    output.mkdir(parents=True, exist_ok=False)

    env_base = clean_environment(args.descriptor_mode)
    rows: list[dict] = []
    processes: list[dict] = []
    for run_idx in range(args.runs):
        for scene_meta in prepared["observationScenes"]:
            scene_id = scene_meta["id"]
            cases_path = prepared_dir / scene_meta["casesFile"]
            run_dir = output / f"run-{run_idx:02d}" / scene_id
            recipe_root = run_dir / "recipes"
            env = dict(env_base)
            env["METALLIC_MATERIAL_BASELINE_CASES"] = str(cases_path)
            env["METALLIC_PIPELINE_RECIPE_DIRECTORY"] = str(recipe_root)
            cmd = [
                str(rhi_exe),
                "--rhi-bindless",
                "--rhi-no-validation",
                "--gtest_color=no",
                "--gtest_filter=RHIRendering.material_phase0_baseline",
                "--output-dir",
                str(run_dir),
                f"--gtest_output=xml:{run_dir / 'Tests.xml'}",
            ]
            print(f"[observe] run={run_idx} scene={scene_id}", flush=True)
            proc = run_subprocess(cmd, env, run_dir, args.timeout)
            processes.append({"run": run_idx, "scene": scene_id, "directory": run_dir.relative_to(output).as_posix(), **proc})
            validate_gtest_xml(run_dir / "Tests.xml")
            check_runtime_logs_clean(run_dir)

            log_text = (run_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")
            classifications = parse_classification_logs(log_text)
            require(bool(classifications), f"Missing [MaterialClosureClassification] log line for {scene_id} in {run_dir}")
            final_cls = classifications[-1]

            baseline = read_json(run_dir / "MaterialBaseline.json")
            require(baseline.get("validation") is False and len(baseline.get("cases", [])) == 1, "Unexpected MaterialBaseline.json")
            case_report = baseline["cases"][0]
            require(case_report.get("id") == scene_id and case_report.get("validHDR") is True, f"Invalid HDR for {scene_id}")
            require(case_report.get("nonfiniteComponents", 0) == 0, f"Nonfinite HDR components for {scene_id}")
            hdr_path = run_dir / case_report["image"]
            require(hdr_path.is_file() and Path(case_report["image"]).name == case_report["image"], "Missing HDR readback")
            hdr_sha = sha256_file(hdr_path)

            recipe_info = inspect_deferred_recipes(recipe_root / scene_id)
            pso_results = replay_pso_recipes(
                bench_exe,
                recipe_info["materialRecipes"],
                run_dir / "pso-replay",
                env_base,
                args.driver_cache,
                args.timeout,
            )
            pso_times = [r["nativeCreateMs"] for r in pso_results]
            timings = extract_node_timings(case_report, "Deferred", DEFERRED_CPU_SECTIONS)
            share = timings["nodeGpuMedianMs"] / timings["graphGpuMedianMs"]
            row = {
                "scene": scene_id,
                "process": run_idx,
                "generation": final_cls["generation"],
                "programs": final_cls["programs"],
                "families": final_cls["families"],
                "programToFamilyRatio": round(final_cls["programToFamilyRatio"], 4),
                "backgroundPrograms": final_cls["backgroundPrograms"],
                "mode": final_cls["mode"],
                "classificationLogLines": [c["rawLine"] for c in classifications],
                "materialPsoCount": recipe_info["materialPsoCount"],
                "uniqueSpirvCount": recipe_info["uniqueSpirvCount"],
                "uniqueSpirvBytes": recipe_info["uniqueSpirvBytes"],
                "totalPsoSpirvBytes": recipe_info["totalPsoSpirvBytes"],
                "maxProgramSpirvBytes": recipe_info["maxProgramSpirvBytes"],
                "psoCreateTotalMs": sum(pso_times),
                "psoCreateMaxMs": max(pso_times),
                "psoReplays": pso_results,
                "materialPassGpuMedianMs": timings["nodeGpuMedianMs"],
                "materialClassificationGpuMedianMs": timings["sectionGpuMedianMs"].get("Material classification", 0.0),
                "deferredShadingGpuMedianMs": timings["sectionGpuMedianMs"].get("Deferred shading", 0.0),
                "materialPassCpuMedianMs": timings["cpuSubmitMedianMs"],
                "graphGpuMedianMs": timings["graphGpuMedianMs"],
                "materialPassGraphShare": round(share, 4),
                "hdrSha256": hdr_sha,
                "directory": run_dir.relative_to(output).as_posix(),
            }
            triggers = evaluate_m5_triggers(row)
            row["m5Triggers"] = triggers
            row["anyM5TriggerFired"] = triggers["anyFired"]
            rows.append(row)

    repeatability = summarize_observation_runs(rows)
    report = {
        "protocol": PROTOCOL,
        "kind": "observation",
        "status": "passed",
        "descriptorMode": args.descriptor_mode,
        "driverCachePolicy": args.driver_cache,
        "runCount": args.runs,
        "preparedDir": str(prepared_dir),
        "m5TriggerThresholds": M5_TRIGGER_THRESHOLDS,
        "processes": processes,
        "rows": rows,
        "repeatability": repeatability,
    }
    save_json(output / "MaterialSchedulingObservation.json", report)
    save_csv(output / "MaterialSchedulingObservation.csv", OBSERVATION_CSV_FIELDS, rows)
    seal_directory(output)
    return verify(output)


def read_raw_array(path: Path, fmt, width: int, height: int, expected_bytes: int | None = None) -> tuple[bytes, np.ndarray]:
    raw = path.read_bytes()
    string_map = {
        "RGBA32F": ("<f4", 4),
        "RGBA16F": ("<f2", 4),
        "RG16F": ("<f2", 2),
        "RG32F": ("<f4", 2),
        "R32F": ("<f4", 1),
        "R16F": ("<f2", 1),
    }
    # Matches metallic::render::Format integer values recorded by MaterialBaselineTests.cpp.
    enum_map = {
        20: ("<f2", 1),
        25: ("<f2", 2),
        30: ("<f2", 4),
        33: ("<f4", 1),
        36: ("<f4", 2),
        39: ("<f4", 3),
        42: ("<f4", 4),
        47: ("<f4", 1),
    }
    layout = string_map.get(fmt) if isinstance(fmt, str) else enum_map.get(fmt)
    require(layout is not None, f"Unrecognized floating point readback format {fmt!r} for {path.name}")
    dt, channels = layout
    computed_bytes = width * height * channels * np.dtype(dt).itemsize
    if expected_bytes is not None:
        require(computed_bytes == expected_bytes, f"Byte count mismatch for {path.name}: {computed_bytes} vs {expected_bytes}")
    require(len(raw) == computed_bytes, f"Truncated readback {path.name} ({fmt!r}): got {len(raw)}, expected {computed_bytes}")
    arr = np.frombuffer(raw, dtype=dt).astype(np.float64)
    return raw, arr


def compare_wavefront_correctness(fused_dir: Path, wavefront_dir: Path, expected_cases: list[str]) -> dict:
    fused_report = read_json(fused_dir / "MaterialBaseline.json")
    wf_report = read_json(wavefront_dir / "MaterialBaseline.json")
    require(fused_report.get("validation") is True and wf_report.get("validation") is True, "Correctness requires --rhi-validation")
    require([c["id"] for c in fused_report["cases"]] == expected_cases, "Missing fused correctness cases")
    require([c["id"] for c in wf_report["cases"]] == expected_cases, "Missing wavefront correctness cases")

    per_case = {}
    for left, right in zip(fused_report["cases"], wf_report["cases"]):
        cid = left["id"]
        require(left.get("validHDR") is True and right.get("validHDR") is True, f"Invalid HDR in {cid}")
        require(left.get("nonfiniteComponents", 0) == 0 and right.get("nonfiniteComponents", 0) == 0, f"Nonfinite HDR in {cid}")
        require(
            normalize_wavefront_graph(left["resolvedGraph"], wavefront=False)
            == normalize_wavefront_graph(right["resolvedGraph"], wavefront=True),
            f"Resolved graph diverged beyond wavefrontPathTrace for {cid}",
        )
        require(
            left["width"] == right["width"] and left["height"] == right["height"] and left["format"] == right["format"],
            f"Readback dimensions/format changed for {cid}",
        )
        l_raw, l_arr = read_raw_array(fused_dir / left["image"], left["format"], left["width"], left["height"])
        r_raw, r_arr = read_raw_array(wavefront_dir / right["image"], right["format"], right["width"], right["height"])
        require(np.isfinite(l_arr).all() and np.isfinite(r_arr).all(), f"Nonfinite final HDR in {cid}")
        err = np.abs(l_arr - r_arr)
        bound = ABSOLUTE_HDR_TOLERANCE + RELATIVE_HDR_TOLERANCE * np.abs(l_arr)
        hdr_exact = l_raw == r_raw
        hdr_strict = bool(np.all(err <= bound))
        max_hdr_err = float(err.max(initial=0.0))
        hdr_diff_components = int(np.count_nonzero(err))

        l_caps = left.get("captures", [])
        r_caps = right.get("captures", [])
        require(len(l_caps) == len(r_caps), f"Capture count mismatch in {cid}")
        guides_exact = True
        temporal_hdr_exact = True
        temporal_hdr_strict = True
        capture_details = []
        for lc, rc in zip(l_caps, r_caps):
            require(lc == rc, f"Capture metadata mismatch in {cid}: {lc} vs {rc}")
            is_color = lc["output"].endswith(".color")
            lb, la = read_raw_array(fused_dir / lc["file"], lc["format"], left["width"], left["height"], lc["bytes"])
            rb, ra = read_raw_array(wavefront_dir / rc["file"], rc["format"], right["width"], right["height"], rc["bytes"])
            exact = lb == rb
            if is_color:
                require(np.isfinite(la).all() and np.isfinite(ra).all(), f"Nonfinite temporal HDR in {cid}")
                cerr = np.abs(la - ra)
                cbound = ABSOLUTE_HDR_TOLERANCE + RELATIVE_HDR_TOLERANCE * np.abs(la)
                temporal_hdr_exact &= exact
                temporal_hdr_strict &= bool(np.all(cerr <= cbound))
                max_hdr_err = max(max_hdr_err, float(cerr.max(initial=0.0)))
                capture_details.append({
                    "output": lc["output"],
                    "frame": lc["frame"],
                    "guide": False,
                    "byteExact": exact,
                    "strictPassed": bool(np.all(cerr <= cbound)),
                    "maxAbsError": float(cerr.max(initial=0.0)),
                })
            else:
                guides_exact &= exact
                capture_details.append({
                    "output": lc["output"],
                    "frame": lc["frame"],
                    "guide": True,
                    "byteExact": exact,
                    "strictPassed": exact,
                    "maxAbsError": float(np.abs(la - ra).max(initial=0.0)) if la.shape == ra.shape else -1.0,
                })

        all_exact = hdr_exact and temporal_hdr_exact and guides_exact
        strict_ok = hdr_strict and temporal_hdr_strict and guides_exact
        per_case[cid] = {
            "bitExactAllOutputs": all_exact,
            "hdrByteIdentical": hdr_exact and temporal_hdr_exact,
            "guidesByteIdentical": guides_exact,
            "strictCorrectnessQualified": strict_ok,
            "maxHdrAbsoluteError": max_hdr_err,
            "finalHdrDifferingComponents": hdr_diff_components,
            "captureCount": len(capture_details),
            "captures": capture_details,
        }
    return per_case


def paired_delta_stats(a_values: list[float], b_values: list[float]) -> dict:
    require(len(a_values) == len(b_values) and len(a_values) >= 2, "Need >=2 paired blocks")
    deltas_pct = [((b / a) - 1.0) * 100.0 for a, b in zip(a_values, b_values)]
    med_a = statistics.median(a_values)
    med_b = statistics.median(b_values)
    spread_a = (max(a_values) - min(a_values)) / med_a * 100.0 if med_a > 0.0 else 0.0
    spread_b = (max(b_values) - min(b_values)) / med_b * 100.0 if med_b > 0.0 else 0.0
    med_delta = statistics.median(deltas_pct)
    all_negative = all(d < 0.0 for d in deltas_pct)
    all_positive = all(d > 0.0 for d in deltas_pct)
    noise_floor = max(spread_a, spread_b)
    exceeds_noise = (all_negative or all_positive) and (abs(med_delta) > noise_floor)
    return {
        "armAMedianMs": med_a,
        "armBMedianMs": med_b,
        "armAValuesMs": a_values,
        "armBValuesMs": b_values,
        "armASpreadPct": round(spread_a, 3),
        "armBSpreadPct": round(spread_b, 3),
        "pairedDeltasPct": [round(d, 3) for d in deltas_pct],
        "pairedMedianDeltaPct": round(med_delta, 3),
        "pairedMinPct": round(min(deltas_pct), 3),
        "pairedMaxPct": round(max(deltas_pct), 3),
        "allBlocksSameSign": all_negative or all_positive,
        "exceedsNoise": exceeds_noise,
    }


def decide_wavefront_verdict(correctness: dict, gpu_stats: dict) -> str:
    if not correctness["strictCorrectnessQualified"]:
        return "unqualified_correctness_failure"
    if not gpu_stats["exceedsNoise"]:
        return "within_measurement_noise"
    if gpu_stats["pairedMedianDeltaPct"] < 0.0:
        return "adopt_candidate" if correctness["bitExactAllOutputs"] else "qualified_within_tolerance_speedup"
    return "regression_exceeds_noise"


def wavefront_ab(args) -> dict:
    prepared_dir = Path(args.prepared).resolve()
    prepared = verify_prepared(prepared_dir)
    rhi_exe = Path(args.rhi_exe).resolve(strict=True)
    output = Path(args.output).resolve()
    require(args.blocks >= 3, "AC3 paired A/B requires at least 3 balanced blocks (AB/BA/AB)")
    output.mkdir(parents=True, exist_ok=False)

    env_base = clean_environment(args.descriptor_mode)
    expected_cases = prepared["wavefrontCases"]
    processes: list[dict] = []

    # Stage A: Validation-enabled correctness pair (Fused vs Wavefront).
    corr_dirs: dict[str, Path] = {}
    for arm in ("fused", "wavefront"):
        dest = output / f"correctness-{arm}"
        env = dict(env_base)
        env["METALLIC_MATERIAL_BASELINE_CASES"] = str(prepared_dir / prepared["wavefrontFiles"]["correctness"][arm])
        cmd = [
            str(rhi_exe),
            "--rhi-bindless",
            "--rhi-validation",
            "--gtest_color=no",
            "--gtest_filter=RHIRendering.material_phase0_baseline",
            "--output-dir",
            str(dest),
            f"--gtest_output=xml:{dest / 'Tests.xml'}",
        ]
        print(f"[wavefront-ab] correctness arm={arm}", flush=True)
        proc = run_subprocess(cmd, env, dest, args.timeout)
        processes.append({"stage": "correctness", "arm": arm, "directory": dest.relative_to(output).as_posix(), **proc})
        validate_gtest_xml(dest / "Tests.xml")
        check_runtime_logs_clean(dest)
        corr_dirs[arm] = dest

    correctness = compare_wavefront_correctness(corr_dirs["fused"], corr_dirs["wavefront"], expected_cases)

    # Stage B: Balanced independent-process timing (AB / BA / AB ...).
    orders = ["AB" if block % 2 == 0 else "BA" for block in range(args.blocks)]
    arm_map = {"A": "fused", "B": "wavefront"}
    block_metrics: dict[str, dict[str, list[dict]]] = {cid: {"fused": [], "wavefront": []} for cid in expected_cases}
    for block, order in enumerate(orders):
        for code in order:
            arm = arm_map[code]
            dest = output / f"perf-b{block:02d}-{arm}"
            env = dict(env_base)
            env["METALLIC_MATERIAL_BASELINE_CASES"] = str(prepared_dir / prepared["wavefrontFiles"]["performance"][arm])
            cmd = [
                str(rhi_exe),
                "--rhi-bindless",
                "--rhi-no-validation",
                "--gtest_color=no",
                "--gtest_filter=RHIRendering.material_phase0_baseline",
                "--output-dir",
                str(dest),
                f"--gtest_output=xml:{dest / 'Tests.xml'}",
            ]
            print(f"[wavefront-ab] perf block={block} arm={arm}", flush=True)
            proc = run_subprocess(cmd, env, dest, args.timeout)
            processes.append({"stage": "performance", "block": block, "arm": arm, "directory": dest.relative_to(output).as_posix(), **proc})
            validate_gtest_xml(dest / "Tests.xml")
            check_runtime_logs_clean(dest)
            report = read_json(dest / "MaterialBaseline.json")
            require(report.get("validation") is False and [c["id"] for c in report["cases"]] == expected_cases, "Invalid perf MaterialBaseline.json")
            cpu_secs = WAVEFRONT_PT_CPU_SECTIONS if arm == "wavefront" else FUSED_PT_CPU_SECTIONS
            for case_report in report["cases"]:
                require(case_report.get("validHDR") is True and case_report.get("nonfiniteComponents", 0) == 0, "Invalid perf HDR")
                block_metrics[case_report["id"]][arm].append(extract_node_timings(case_report, "PathTrace", cpu_secs))

    summary_rows = []
    per_case_analysis = {}
    for cid in expected_cases:
        fused_list = block_metrics[cid]["fused"]
        wf_list = block_metrics[cid]["wavefront"]
        gpu_pass = paired_delta_stats([m["nodeGpuMedianMs"] for m in fused_list], [m["nodeGpuMedianMs"] for m in wf_list])
        gpu_graph = paired_delta_stats([m["graphGpuMedianMs"] for m in fused_list], [m["graphGpuMedianMs"] for m in wf_list])
        cpu_submit = paired_delta_stats([m["cpuSubmitMedianMs"] for m in fused_list], [m["cpuSubmitMedianMs"] for m in wf_list])
        corr = correctness[cid]
        verdict = decide_wavefront_verdict(corr, gpu_pass)
        per_case_analysis[cid] = {
            "correctness": corr,
            "gpuPass": gpu_pass,
            "gpuGraph": gpu_graph,
            "cpuSubmit": cpu_submit,
            "verdict": verdict,
        }
        summary_rows.append({
            "case": cid,
            "bitExactAllOutputs": corr["bitExactAllOutputs"],
            "hdrByteIdentical": corr["hdrByteIdentical"],
            "guidesByteIdentical": corr["guidesByteIdentical"],
            "strictCorrectnessQualified": corr["strictCorrectnessQualified"],
            "maxHdrAbsoluteError": corr["maxHdrAbsoluteError"],
            "blocks": args.blocks,
            "fusedGpuPassMedianMs": gpu_pass["armAMedianMs"],
            "wavefrontGpuPassMedianMs": gpu_pass["armBMedianMs"],
            "gpuPassPairedMedianDeltaPct": gpu_pass["pairedMedianDeltaPct"],
            "gpuPassPairedMinPct": gpu_pass["pairedMinPct"],
            "gpuPassPairedMaxPct": gpu_pass["pairedMaxPct"],
            "gpuPassArmASpreadPct": gpu_pass["armASpreadPct"],
            "gpuPassArmBSpreadPct": gpu_pass["armBSpreadPct"],
            "fusedGraphGpuMedianMs": gpu_graph["armAMedianMs"],
            "wavefrontGraphGpuMedianMs": gpu_graph["armBMedianMs"],
            "graphGpuPairedMedianDeltaPct": gpu_graph["pairedMedianDeltaPct"],
            "fusedCpuSubmitMedianMs": cpu_submit["armAMedianMs"],
            "wavefrontCpuSubmitMedianMs": cpu_submit["armBMedianMs"],
            "cpuSubmitPairedMedianDeltaPct": cpu_submit["pairedMedianDeltaPct"],
            "cpuSubmitPairedMinPct": cpu_submit["pairedMinPct"],
            "cpuSubmitPairedMaxPct": cpu_submit["pairedMaxPct"],
            "gpuExceedsNoise": gpu_pass["exceedsNoise"],
            "cpuExceedsNoise": cpu_submit["exceedsNoise"],
            "verdict": verdict,
        })

    all_strict_ok = all(per_case_analysis[cid]["correctness"]["strictCorrectnessQualified"] for cid in expected_cases)
    all_bit_exact = all(per_case_analysis[cid]["correctness"]["bitExactAllOutputs"] for cid in expected_cases)
    result = {
        "protocol": PROTOCOL,
        "kind": "wavefront_ab",
        "status": "passed" if all_strict_ok else "numeric_failure",
        "descriptorMode": args.descriptor_mode,
        "blocks": args.blocks,
        "orders": orders,
        "preparedDir": str(prepared_dir),
        "allCasesBitExact": all_bit_exact,
        "allCasesStrictCorrectnessQualified": all_strict_ok,
        "processes": processes,
        "cases": per_case_analysis,
        "summaryRows": summary_rows,
    }
    save_json(output / "WavefrontAB.json", result)
    save_csv(output / "WavefrontAB.csv", WAVEFRONT_CSV_FIELDS, summary_rows)
    seal_directory(output)
    return verify(output, allow_numeric_failure=not all_strict_ok)


def verify(output: Path, *, allow_numeric_failure: bool = False) -> dict:
    output = Path(output).resolve()
    verify_seal(output)
    if (output / "Prepared.json").is_file():
        return verify_prepared(output)

    if (output / "MaterialSchedulingObservation.json").is_file():
        report = read_json(output / "MaterialSchedulingObservation.json")
        require(report.get("protocol") == PROTOCOL and report.get("kind") == "observation", "Wrong observation protocol")
        require(report.get("status") == "passed", "Observation did not complete cleanly")
        prev_end = 0.0
        for proc in report["processes"]:
            require(proc["exitCode"] == 0 and not proc["timedOut"], f"Failed process in {proc['directory']}")
            require(proc["startedUnix"] >= prev_end, "Overlapping GPU processes detected")
            prev_end = proc["endedUnix"]
        recomputed = summarize_observation_runs(report["rows"])
        require(recomputed == report["repeatability"], "Observation repeatability summary does not match raw rows")
        require((output / "MaterialSchedulingObservation.csv").is_file(), "Missing CSV report")
        return {
            "verified": True,
            "kind": "observation",
            "runCount": report["runCount"],
            "scenes": list(recomputed.keys()),
            "repeatability": recomputed,
        }

    if (output / "WavefrontAB.json").is_file():
        report = read_json(output / "WavefrontAB.json")
        require(report.get("protocol") == PROTOCOL and report.get("kind") == "wavefront_ab", "Wrong wavefront A/B protocol")
        require(
            report.get("status") == "passed" or (allow_numeric_failure and report.get("status") == "numeric_failure"),
            f"Unexpected Wavefront A/B status: {report.get('status')}",
        )
        prev_end = 0.0
        for proc in report["processes"]:
            require(proc["exitCode"] == 0 and not proc["timedOut"], f"Failed process in {proc['directory']}")
            require(proc["startedUnix"] >= prev_end, "Overlapping GPU processes detected")
            prev_end = proc["endedUnix"]
        expected_cases = list(report["cases"].keys())
        rechecked_corr = compare_wavefront_correctness(output / "correctness-fused", output / "correctness-wavefront", expected_cases)
        for cid in expected_cases:
            require(rechecked_corr[cid] == report["cases"][cid]["correctness"], f"Correctness mismatch on recompute for {cid}")
        require((output / "WavefrontAB.csv").is_file(), "Missing WavefrontAB.csv")
        return {
            "verified": True,
            "kind": "wavefront_ab",
            "status": report["status"],
            "allCasesBitExact": report["allCasesBitExact"],
            "allCasesStrictCorrectnessQualified": report["allCasesStrictCorrectnessQualified"],
            "summaryRows": report["summaryRows"],
        }

    raise ValueError(f"Unrecognized sealed evidence directory: {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Prepare sealed observation and wavefront A/B fixtures")
    prep.add_argument("output", type=Path)
    prep.add_argument("--width", type=int, default=512)
    prep.add_argument("--height", type=int, default=512)
    prep.add_argument("--warmup-frames", type=int, default=16)
    prep.add_argument("--timing-frames", type=int, default=32)

    obs = sub.add_parser("observe", help="Run >=2 consecutive production Deferred scheduling observations")
    obs.add_argument("--prepared", type=Path, required=True)
    obs.add_argument("--rhi-exe", type=Path, required=True)
    obs.add_argument("--bench-exe", type=Path, required=True)
    obs.add_argument("--output", type=Path, required=True)
    obs.add_argument("--runs", type=int, default=2)
    obs.add_argument("--descriptor-mode", choices=("mapped", "native"), default="mapped")
    obs.add_argument("--driver-cache", choices=("disabled", "enabled", "default"), default="disabled")
    obs.add_argument("--timeout", type=float, default=600.0)

    wf = sub.add_parser("wavefront-ab", help="Run equal-workload Wavefront vs Fused correctness and AB/BA/AB timing")
    wf.add_argument("--prepared", type=Path, required=True)
    wf.add_argument("--rhi-exe", type=Path, required=True)
    wf.add_argument("--output", type=Path, required=True)
    wf.add_argument("--blocks", type=int, default=3)
    wf.add_argument("--descriptor-mode", choices=("mapped", "native"), default="mapped")
    wf.add_argument("--timeout", type=float, default=600.0)

    ver = sub.add_parser("verify", help="Verify sealed prepared, observation, or wavefront-ab output")
    ver.add_argument("output", type=Path)
    ver.add_argument("--allow-numeric-failure", action="store_true")

    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.output, width=args.width, height=args.height, warmup_frames=args.warmup_frames, timing_frames=args.timing_frames)
    elif args.command == "observe":
        result = observe(args)
    elif args.command == "wavefront-ab":
        result = wavefront_ab(args)
    else:
        result = verify(args.output, allow_numeric_failure=args.allow_numeric_failure)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
