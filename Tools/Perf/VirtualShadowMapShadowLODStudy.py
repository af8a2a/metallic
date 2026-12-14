"""Self-contained Shadow LOD & Refined Receiver ABCDDCBA timing + authored oracle study.

Drives the live `virtual_shadow_map_acceptance` RHI test (without editing
`VirtualShadowMapAcceptanceTests.cpp` or depending on retired `build-release` paths)
on the immutable multi-level Bunny + plane fixture:

- Arms:
    Off            : shadowLOD=False, shadowLODSmartBias=False (full 69,453-tri geometry)
    Legacy         : shadowLOD=True,  shadowLODSmartBias=False, worldErrorTexels=16
    RefinedZeroLen : shadowLOD=True,  shadowLODSmartBias=True,  screenRayLength=0.0, worldErrorTexels=16
    Refined        : shadowLOD=True,  shadowLODSmartBias=True,  screenRayLength=0.015, worldErrorTexels=16
- Workloads: Redraw (cacheEnabled=False) and Warm (cacheEnabled=True).
- Timing: >= 3 ABCDDCBA blocks per workload (paired block log ratios, 95% CI).
- Oracle: Exact double-precision authored-triangle CPU BVH oracle (2e-5 depth tolerance,
  0 erosion, epsilons 0/1e-6/1e-5/1e-4) implemented via a self-contained pure-NumPy BVH tracer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapGPUProfile as profile
import VirtualShadowMapLODSmartBiasQuality as quality


PROTOCOL = "virtual-shadow-map-shadow-lod-study-v1"
ORACLE_PROTOCOL = "virtual-shadow-map-shadow-lod-study-oracle-v1"
EPSILONS = (0.0, 1e-6, 1e-5, 1e-4)
TRIANGLE_EPSILON = 1e-7
DEPTH_TOLERANCE = 2e-5
WARM_CACHE_SHADOWS_GATE_PERCENT = 30.0
RAY_LENGTH = 0.015
WORLD_ERROR_TEXELS_SIMPLIFIED = 16.0
DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 512

ARMS: dict[str, dict[str, object]] = {
    "Off": {
        "shadowLOD": False,
        "shadowLODSmartBias": False,
        "shadowLODScreenRayLength": RAY_LENGTH,
        "shadowLODErrorTexels": 1.0,
        "shadowLODWorldErrorTexels": 0.0,
        "shadowLODFineWorldErrorTexels": 0.0,
    },
    "Legacy": {
        "shadowLOD": True,
        "shadowLODSmartBias": False,
        "shadowLODScreenRayLength": RAY_LENGTH,
        "shadowLODErrorTexels": 1.0,
        "shadowLODWorldErrorTexels": WORLD_ERROR_TEXELS_SIMPLIFIED,
        "shadowLODFineWorldErrorTexels": WORLD_ERROR_TEXELS_SIMPLIFIED,
    },
    "RefinedZeroLen": {
        "shadowLOD": True,
        "shadowLODSmartBias": True,
        "shadowLODScreenRayLength": 0.0,
        "shadowLODErrorTexels": 1.0,
        "shadowLODWorldErrorTexels": WORLD_ERROR_TEXELS_SIMPLIFIED,
        "shadowLODFineWorldErrorTexels": WORLD_ERROR_TEXELS_SIMPLIFIED,
    },
    "Refined": {
        "shadowLOD": True,
        "shadowLODSmartBias": True,
        "shadowLODScreenRayLength": RAY_LENGTH,
        "shadowLODErrorTexels": 1.0,
        "shadowLODWorldErrorTexels": WORLD_ERROR_TEXELS_SIMPLIFIED,
        "shadowLODFineWorldErrorTexels": WORLD_ERROR_TEXELS_SIMPLIFIED,
    },
}

WORKLOADS = ("Redraw", "Warm")
SCENARIOS = ("Baseline", "ReverseLight", "CloseView")
ABCDDCBA_BLOCK = (
    "Off", "Legacy", "RefinedZeroLen", "Refined",
    "Refined", "RefinedZeroLen", "Legacy", "Off",
)
METRICS = ("graphMs", "shadowsMs", *[f"{stage}Ms" for stage in profile.STAGES])
COMPARISONS = (
    ("Legacy", "Off"),
    ("RefinedZeroLen", "Legacy"),
    ("Refined", "RefinedZeroLen"),
    ("Refined", "Legacy"),
    ("Refined", "Off"),
)
CAMERA_BASE = {
    "eye": [1.5, 0.0, 8.0],
    "center": [1.5, 0.0, 0.0],
    "up": [0.0, 1.0, 0.0],
    "projection": "orthographic",
    "orthoHeight": 8.0,
    "fovDegrees": 60.0,
    "znear": 0.01,
    "zfar": 20.0,
}

# Two-sided 95% Student-t critical values indexed by df = blocks - 1.
T_CRITICAL_95 = {
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
}
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def default_exe(root: Path | None = None) -> Path:
    base = (root or acceptance.ROOT).resolve()
    candidates = [
        base / "build-ci/tests/MetallicRHITestsVSM.exe",
        base / "build-ci/tests/RelWithDebInfo/MetallicRHITestsVSM.exe",
        base / "build-ci/tests/Release/MetallicRHITestsVSM.exe",
        base / "build-ci/tests/MetallicRHITests.exe",
        base / "build-ci/tests/RelWithDebInfo/MetallicRHITests.exe",
        base / "build-ci/tests/Release/MetallicRHITests.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def scenario_settings(scenario: str) -> tuple[dict, list[float]]:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unsupported scenario: {scenario}")
    camera = copy.deepcopy(CAMERA_BASE)
    if scenario == "CloseView":
        camera["orthoHeight"] = 5.0
    sun_direction = [-2.0, 0.0, -1.0] if scenario == "ReverseLight" else [2.0, 0.0, -1.0]
    return camera, sun_direction


def build_schedule(phase: str, workloads: tuple[str, ...] | list[str], blocks: int = 3) -> list[dict]:
    if phase not in ("diagnostic", "timing"):
        raise ValueError(f"Unsupported phase: {phase}")
    if phase == "timing" and blocks < 3:
        raise ValueError("Timing requires at least 3 ABCDDCBA blocks")
    rows = []
    for workload in workloads:
        if workload not in WORKLOADS:
            raise ValueError(f"Unsupported workload: {workload}")
        if phase == "diagnostic":
            for arm in ARMS:
                idx = len(rows)
                rows.append({
                    "index": idx,
                    "workload": workload,
                    "arm": arm,
                    "block": None,
                    "package": f"process-{idx + 1:02d}-{workload}-{arm}",
                })
        else:
            for block in range(blocks):
                for arm in ABCDDCBA_BLOCK:
                    idx = len(rows)
                    rows.append({
                        "index": idx,
                        "workload": workload,
                        "arm": arm,
                        "block": block,
                        "package": f"process-{idx + 1:02d}-{workload}-b{block + 1}-{arm}",
                    })
    return rows


def inspect_bunny_fixture(scene_path: Path, stream_path: Path) -> tuple[dict, dict]:
    scene_path = scene_path.resolve()
    stream_path = stream_path.resolve()
    if not scene_path.is_file() or not stream_path.is_file():
        raise FileNotFoundError(f"Missing Bunny fixture files: {scene_path} / {stream_path}")
    scene = acceptance.read(scene_path)
    files = [scene_path, stream_path]
    for entry in scene.get("buffers", []) + scene.get("images", []):
        uri = entry.get("uri", "")
        if uri and not uri.startswith("data:"):
            files.append((scene_path.parent / uri).resolve())
    assets = {
        "files": [{"path": p.as_posix(), "sha256": acceptance.digest(p)} for p in sorted(set(files))],
    }
    primitives = []
    for mesh_index, mesh in enumerate(scene["meshes"]):
        for prim_index, prim in enumerate(mesh["primitives"]):
            if prim.get("mode", 4) != 4:
                raise ValueError("Shadow LOD fixture requires triangle primitives")
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs or "NORMAL" not in attrs:
                raise ValueError(f"Shadow LOD study primitive mesh={mesh_index} prim={prim_index} requires POSITION and NORMAL")
            if "material" not in prim or prim["material"] is None or int(prim["material"]) < 0:
                raise ValueError(
                    f"Shadow LOD study primitive mesh={mesh_index} prim={prim_index} requires an explicit material "
                    f"index for VisibilityBufferDeferredPass"
                )
            pos = scene["accessors"][attrs["POSITION"]]
            count = scene["accessors"][prim["indices"]]["count"] if "indices" in prim else pos["count"]
            if count % 3:
                raise ValueError("Incomplete triangle index stream in fixture")
            primitives.append({
                "mesh": mesh_index,
                "primitive": prim_index,
                "vertexCount": pos["count"],
                "triangleCount": count // 3,
            })

    size = stream_path.stat().st_size
    with stream_path.open("rb") as fh:
        header = fh.read(216)
        if len(header) != 216 or header[:8] != b"MTLMSTRM":
            raise ValueError("Invalid meshstream magic/header")
        version, endian = struct.unpack_from("<II", header, 8)
        if version != 9 or endian != 0x01020304 or struct.unpack_from("<Q", header, 16)[0] != size:
            raise ValueError("Expected complete little-endian version 9 meshstream asset")
        prim_count, inst_count, geom_count = struct.unpack_from("<III", header, 56)
        lod_count, group_count, _, node_count, page_count = struct.unpack_from("<IIIII", header, 72)
        lod_offset, group_offset = struct.unpack_from("<QQ", header, 144)
        fh.seek(lod_offset)
        levels = [struct.unpack("<IIIIIff", fh.read(28)) for _ in range(lod_count)]
        fh.seek(group_offset)
        groups = [struct.unpack("<IIIIfffffII", fh.read(44)) for _ in range(group_count)]
    group_levels = Counter(g[2] for g in groups)
    terminal_groups = sum(bool(g[10] & 1) for g in groups)
    if len(group_levels) < 2 or group_count <= terminal_groups:
        raise ValueError("Meshstream asset must contain multi-level LOD groups")
    metrics = {
        "sourcePrimitives": primitives,
        "authoredPrimitiveTriangleCount": sum(p["triangleCount"] for p in primitives),
        "stream": {
            "version": version,
            "byteSize": size,
            "primitiveCount": prim_count,
            "instanceCount": inst_count,
            "geometryCount": geom_count,
            "pageCount": page_count,
            "groupCount": group_count,
            "terminalGroupCount": terminal_groups,
            "nodeCount": node_count,
            "lodLevelRecordCount": lod_count,
            "maximumLOD": max(group_levels),
            "finestClusterCount": sum(lv[4] for lv in levels if lv[1] == 0),
        },
    }
    return assets, metrics


def build_study_graph(scene_path: Path, stream_path: Path, camera: dict,
                      workload: str, arm: str, phase: str) -> dict:
    if workload not in WORKLOADS:
        raise ValueError(f"Unsupported workload: {workload}")
    if arm not in ARMS:
        raise ValueError(f"Unsupported arm: {arm}")
    if phase not in ("diagnostic", "timing"):
        raise ValueError(f"Unsupported phase: {phase}")
    shadow_props = {
        "enabled": True,
        "pageSize": 128,
        "virtualPagesPerAxis": 16,
        "clipmapCount": 4,
        "maxWorkItems": 1048576,
        "firstClipmapExtent": 4.0,
        "physicalPageBudget": 256,
        "shadowBias": 0.002,
        "lightCapacity": 2,
        "filter": "hard",
        "cacheEnabled": workload == "Warm",
        "cacheLayering": False,
        "smrtTemporalEnabled": False,
        "receiverFootprint": True,
        "maxPagePoolLoadFactor": 0.0,
        "compactOutputs": True,
        "debugOutput": False,
        "benchmarkGPUProfile": True,
        "benchmarkGPUWork": phase == "diagnostic",
        "benchmarkCPUProfile": False,
        "benchmarkBuildSubstages": False,
        **ARMS[arm],
    }
    return {
        "name": f"ShadowLODStudy-{workload}-{arm}",
        "version": 1,
        "nodes": [
            {
                "id": 1,
                "name": "VBuffer",
                "type": "VisibilityBufferPass",
                "position": {"x": 80, "y": 240},
                "properties": {
                    "path": scene_path.as_posix(),
                    "sceneBinding": "world",
                    "streamAssetPath": stream_path.as_posix(),
                    "autoBuildStreamAsset": False,
                    "initialLoad": True,
                    "maxResidentPages": 128,
                    "maxLockedFallbackPages": 128,
                    "maxPageUploadsPerFrame": 128,
                    "pageLoadConcurrency": 0,
                    "autoLod": False,
                    "lodLevel": 0,
                    "hybridRaster": False,
                    "instanceFrustumCull": False,
                    "instanceHzbCull": False,
                    "meshletFrustumCull": False,
                    "meshletNormalConeCull": False,
                    "enableClas": False,
                    "enableClusterRtx": False,
                },
            },
            {
                "id": 2,
                "name": "Shadows",
                "type": "VirtualShadowMapLightsPass",
                "position": {"x": 420, "y": 0},
                "properties": shadow_props,
            },
            {
                "id": 3,
                "name": "Deferred",
                "type": "VisibilityBufferDeferredPass",
                "position": {"x": 760, "y": 240},
                "properties": {
                    "path": scene_path.as_posix(),
                    "sceneBinding": "world",
                    "lightingMode": "realtime",
                    "debugView": "final",
                    "materialBinning": True,
                    "outputLinear": True,
                    "exportUpscalerGuides": False,
                    "shadow.enabled": False,
                    "accumulate": False,
                },
            },
            {
                "id": 4,
                "name": "ColorGrading",
                "type": "ColorGradingLUTPass",
                "position": {"x": 760, "y": 480},
                "properties": {"toneCurve": "aces2"},
            },
            {
                "id": 5,
                "name": "FinalBlit",
                "type": "FinalBlitPass",
                "position": {"x": 1100, "y": 240},
                "properties": {},
            },
        ],
        "edges": [
            {"id": 1, "src": "VBuffer.visibility", "dst": "Deferred.visibility"},
            {"id": 2, "src": "VBuffer.depth", "dst": "Deferred.depth"},
            {"id": 3, "src": "VBuffer.rasterInfo", "dst": "Deferred.rasterInfo"},
            {"id": 4, "src": "VBuffer.depth", "dst": "Shadows.depth"},
            {"id": 5, "src": "VBuffer.rasterInfo", "dst": "Shadows.rasterInfo"},
            {"id": 6, "src": "VBuffer.visibility", "dst": "Shadows.visibility"},
            {"id": 7, "src": "Shadows.shadows", "dst": "Deferred.virtualShadows"},
            {"id": 8, "src": "Shadows.lights", "dst": "Deferred.virtualShadowLights"},
            {"id": 9, "src": "Deferred.color", "dst": "FinalBlit.source"},
            {"id": 10, "src": "ColorGrading.lut", "dst": "FinalBlit.lut"},
        ],
        "outputs": [],
        "view": {"camera": copy.deepcopy(camera), "temporalJitter": False},
    }


def build_case_spec(scenario: str, workload: str, arm: str, phase: str,
                    scene_path: Path, graph_path: Path, camera: dict,
                    sun_direction: list[float],
                    width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT) -> dict:
    is_diag = phase == "diagnostic"
    case = {
        "id": f"ShadowLOD{scenario}{workload}",
        "scene": scene_path.as_posix(),
        "graph": graph_path.as_posix(),
        "width": width,
        "height": height,
        "frames": 48 if is_diag else 96,
        "warmupFrames": 32,
        "camera": copy.deepcopy(camera),
        "temporalJitter": False,
        "metadataOnly": False,
        "requireNoRayCapabilities": True,
        "lighting": {
            "sun": {
                "direction": list(sun_direction),
                "illuminance": 3.0,
                "angularRadius": 0.0,
            }
        },
        "environment": {"enabled": False},
        "exposureEV100": 0.0,
        "output": "FinalBlit.color",
        "comparisonOutput": "Deferred.color",
    }
    if is_diag:
        case["captureFrames"] = [32, 47]
        case["shadowWorkDiagnostics"] = True
        case["captureCacheDiagnostics"] = True
        case["synchronizationValidation"] = True
        if workload == "Warm":
            case["comparisonFrames"] = [47]
    return {
        "version": 1,
        "mode": phase,
        "validation": is_diag,
        "cases": [case],
    }


def bunny_cook_command(exe: Path, cook_root: Path) -> list[str]:
    return [
        str(exe),
        "--gtest_filter=RHIRendering.virtual_shadow_map_shadow_lod_diagnostics",
        "--rhi-bindless", "--rhi-no-validation",
        "--output-dir", str(cook_root),
    ]


def ensure_bunny_fixture(fixture_dir: Path, exe: Path, timeout: float) -> tuple[Path, Path]:
    import shutil
    import tempfile

    fixture_dir = fixture_dir.resolve()
    scene_path = fixture_dir / "Fixture/scene.gltf"
    stream_path = fixture_dir / "Bunny.meshstream.bin"
    if scene_path.is_file() and stream_path.is_file():
        return scene_path, stream_path
    with tempfile.TemporaryDirectory(prefix="vsm-lod-bunny-cook-") as tmp:
        cook_root = Path(tmp)
        cmd = bunny_cook_command(exe, cook_root)
        proc = subprocess.run(cmd, cwd=acceptance.ROOT, capture_output=True, text=True, timeout=timeout, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to cook Bunny study fixture via virtual_shadow_map_shadow_lod_diagnostics:\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        cooked_base = cook_root / "VirtualShadowMapShadowLODDiagnostics"
        cooked_fixture = cooked_base / "Fixture"
        cooked_stream = cooked_base / "Bunny.meshstream.bin"
        if not (cooked_fixture / "scene.gltf").is_file() or not cooked_stream.is_file():
            raise FileNotFoundError(f"Expected cooked Bunny study fixture under {cooked_base}")
        (fixture_dir / "Fixture").mkdir(parents=True, exist_ok=True)
        for src_file in cooked_fixture.iterdir():
            if src_file.is_file():
                shutil.copy2(src_file, fixture_dir / "Fixture" / src_file.name)
        shutil.copy2(cooked_stream, stream_path)
    return scene_path, stream_path


def _is_sealed_member(path: Path) -> bool:
    # Resident scene.load() writes an auto-cached *.meshlets.bin sidecar alongside
    # scene.gltf on first read; exclude cache sidecars so prepared seals stay stable.
    return path.is_file() and path.name != "Manifest.json" and not path.name.endswith(".meshlets.bin")


def seal_directory(directory: Path) -> None:
    manifest = {
        str(p.relative_to(directory)): acceptance.digest(p)
        for p in sorted(directory.rglob("*"))
        if _is_sealed_member(p)
    }
    acceptance.save(directory / "Manifest.json", manifest)


def verify_seal(directory: Path) -> None:
    manifest = acceptance.read(directory / "Manifest.json")
    actual = {
        str(p.relative_to(directory)): acceptance.digest(p)
        for p in sorted(directory.rglob("*"))
        if _is_sealed_member(p)
    }
    if manifest != actual:
        raise ValueError(f"Sealed evidence manifest mismatch under {directory}")


def extract_frame_metrics(frame: dict) -> dict[str, float]:
    parsed = profile.profile_frame(frame)
    return {m: float(parsed[m]) for m in METRICS}


def compute_block_statistics(records: list[dict], workloads: list[str], blocks: int) -> list[dict]:
    if blocks < 3 or (blocks - 1) not in T_CRITICAL_95:
        raise ValueError(f"Unsupported block count for 95% CI: {blocks}")
    t_crit = T_CRITICAL_95[blocks - 1]
    output = []
    for workload in workloads:
        for candidate, baseline in COMPARISONS:
            for metric in METRICS:
                ratios = []
                cand_meds = []
                base_meds = []
                for b in range(blocks):
                    rows = [r for r in records if r["workload"] == workload and r["block"] == b]
                    a = [r["medians"][metric] for r in rows if r["arm"] == candidate]
                    c = [r["medians"][metric] for r in rows if r["arm"] == baseline]
                    if len(a) != 2 or len(c) != 2:
                        raise ValueError(f"Incomplete ABCDDCBA block {b} for {workload} {candidate}/{baseline}")
                    cand_meds.extend(a)
                    base_meds.extend(c)
                    if min(*a, *c) <= 0.0:
                        break
                    ratios.append(statistics.mean(map(math.log, a)) - statistics.mean(map(math.log, c)))
                item: dict[str, object] = {
                    "workload": workload,
                    "candidate": candidate,
                    "baseline": baseline,
                    "metric": metric,
                    "blocks": blocks,
                    "n": len(ratios),
                    "blockLogRatios": ratios,
                    "candidateMedianMs": statistics.median(cand_meds) if cand_meds else None,
                    "baselineMedianMs": statistics.median(base_meds) if base_meds else None,
                    "deltaMs": (statistics.median(cand_meds) - statistics.median(base_meds)) if (cand_meds and base_meds) else None,
                }
                if len(ratios) == blocks:
                    mean_r = statistics.mean(ratios)
                    sd_r = statistics.stdev(ratios)
                    half_ci = t_crit * sd_r / math.sqrt(blocks)
                    item["changePercent"] = 100.0 * math.expm1(mean_r)
                    item["ci95Percent"] = [100.0 * math.expm1(mean_r - half_ci), 100.0 * math.expm1(mean_r + half_ci)]
                else:
                    item["unavailable"] = "Non-positive stage timing prevented log-ratio computation"
                output.append(item)
    return output


def evaluate_warm_cache_gate(comparisons: list[dict]) -> dict:
    row = next(
        (r for r in comparisons if r["workload"] == "Warm" and r["candidate"] == "Refined"
         and r["baseline"] == "Off" and r["metric"] == "shadowsMs"),
        None,
    )
    if row is None or "changePercent" not in row:
        return {"available": False, "passed": False, "thresholdPercent": WARM_CACHE_SHADOWS_GATE_PERCENT}
    change = float(row["changePercent"])
    ci_low, ci_high = [float(v) for v in row["ci95Percent"]]
    return {
        "available": True,
        "thresholdPercent": WARM_CACHE_SHADOWS_GATE_PERCENT,
        "changePercent": change,
        "ci95Percent": [ci_low, ci_high],
        "pointEstimatePassed": change <= WARM_CACHE_SHADOWS_GATE_PERCENT,
        "ciUpperPassed": ci_high <= WARM_CACHE_SHADOWS_GATE_PERCENT,
        "passed": change <= WARM_CACHE_SHADOWS_GATE_PERCENT,
    }


def evaluate_oracle_pixel_sets(truth: np.ndarray, qualified: np.ndarray,
                               off: np.ndarray, legacy: np.ndarray,
                               zero_len: np.ndarray, refined: np.ndarray) -> dict:
    zero_len_exact = bool(np.array_equal(zero_len, legacy))
    added_leaks_vs_legacy = qualified & (truth == 0) & (legacy == 0) & (refined == 255)
    added_false_vs_legacy = qualified & (truth == 255) & (legacy == 255) & (refined == 0)
    acne_repaired_vs_legacy = qualified & (truth == 255) & (legacy == 0) & (refined == 255)
    arms = {
        name: quality.changes(truth, img, qualified)
        for name, img in (("Off", off), ("Legacy", legacy), ("RefinedZeroLen", zero_len), ("Refined", refined))
    }
    gates = {
        "zeroLenMatchesLegacy": zero_len_exact,
        "noAddedTrueLeaksVsLegacy": not bool(added_leaks_vs_legacy.any()),
        "noAddedFalseShadowsVsLegacy": not bool(added_false_vs_legacy.any()),
    }
    return {
        "qualifiedPixels": int(qualified.sum()),
        "addedTrueLeaksVsLegacy": int(added_leaks_vs_legacy.sum()),
        "addedFalseShadowsVsLegacy": int(added_false_vs_legacy.sum()),
        "acneRepairedVsLegacy": int(acne_repaired_vs_legacy.sum()),
        "arms": arms,
        "gates": gates,
        "passed": all(gates.values()),
    }


def cmd_prepare(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    exe = args.exe.resolve() if args.exe else default_exe()
    fixture_dir = args.fixture_dir.resolve() if args.fixture_dir else (output / "BunnyFixture")
    scene_path, stream_path = ensure_bunny_fixture(fixture_dir, exe, args.timeout)
    assets, metrics = inspect_bunny_fixture(scene_path, stream_path)
    camera, sun_direction = scenario_settings(args.scenario)

    inputs_dir = output / "Inputs"
    inputs_dir.mkdir()
    manifest_inputs = {}
    for phase in ("diagnostic", "timing"):
        for workload in WORKLOADS:
            for arm in ARMS:
                key = f"{phase}-{workload}-{arm}"
                graph = build_study_graph(scene_path, stream_path, camera, workload, arm, phase)
                graph_path = inputs_dir / f"{key}-Graph.json"
                cases_path = inputs_dir / f"{key}-Cases.json"
                acceptance.save(graph_path, graph)
                spec = build_case_spec(args.scenario, workload, arm, phase, scene_path, graph_path, camera, sun_direction)
                acceptance.save(cases_path, spec)
                manifest_inputs[key] = {
                    "graph": str(graph_path),
                    "graphSHA256": acceptance.digest(graph_path),
                    "cases": str(cases_path),
                    "casesSHA256": acceptance.digest(cases_path),
                }

    plan = {
        "protocol": PROTOCOL,
        "createdUtc": utc_now(),
        "scenario": args.scenario,
        "scene": scene_path.as_posix(),
        "stream": stream_path.as_posix(),
        "camera": camera,
        "sunDirection": sun_direction,
        "assets": assets,
        "metrics": metrics,
        "inputs": manifest_inputs,
    }
    acceptance.save(output / "Prepared.json", plan)
    seal_directory(output)
    print(output / "Prepared.json")


def cmd_run(args: argparse.Namespace) -> None:
    cases_dir = args.cases_dir.resolve()
    verify_seal(cases_dir)
    prepared = acceptance.read(cases_dir / "Prepared.json")
    if prepared.get("protocol") != PROTOCOL:
        raise ValueError("Prepared directory protocol mismatch")
    exe = args.exe.resolve() if args.exe else default_exe()
    if not exe.is_file():
        raise FileNotFoundError(f"Missing RHI test executable: {exe}")

    workloads = (args.workload,) if args.workload else WORKLOADS
    scheduled = build_schedule(args.phase, workloads, args.blocks)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    plan = {
        "protocol": PROTOCOL,
        "startedUtc": utc_now(),
        "phase": args.phase,
        "scenario": prepared["scenario"],
        "workloads": list(workloads),
        "blocks": None if args.phase == "diagnostic" else args.blocks,
        "exe": str(exe),
        "preparedDir": str(cases_dir),
        "preparedManifestSHA256": acceptance.digest(cases_dir / "Manifest.json"),
        "assets": prepared["assets"],
        "processes": scheduled,
    }
    acceptance.save(output / "Plan.json", plan)

    completed = []
    all_passed = True
    for entry in scheduled:
        key = f"{args.phase}-{entry['workload']}-{entry['arm']}"
        case_file = Path(prepared["inputs"][key]["cases"])
        pkg_dir = output / entry["package"]
        run_args = argparse.Namespace(
            cases=case_file,
            output=pkg_dir,
            exe=exe,
            runs=1,
            timeout=args.timeout,
        )
        passed = False
        error_msg = None
        try:
            acceptance.run(run_args)
            passed = True
        except Exception as exc:
            error_msg = str(exc)
            all_passed = False
        completed.append({**entry, "passed": passed, "error": error_msg})
        acceptance.save(output / "Processes.json", completed)
        if not passed:
            break

    acceptance.save(output / "Completion.json", {
        "completedUtc": utc_now(),
        "passed": all_passed and len(completed) == len(scheduled),
        "completedProcesses": len(completed),
        "scheduledProcesses": len(scheduled),
    })
    seal_directory(output)
    if not all_passed:
        raise RuntimeError(f"Shadow LOD study {args.phase} failed; partial evidence preserved at {output}")
    print(output)


def read_run_records(source: Path) -> tuple[dict, list[dict]]:
    source = source.resolve()
    verify_seal(source)
    plan = acceptance.read(source / "Plan.json")
    completion = acceptance.read(source / "Completion.json")
    processes = acceptance.read(source / "Processes.json")
    if plan.get("protocol") != PROTOCOL or not completion.get("passed") or len(processes) != len(plan["processes"]):
        raise ValueError(f"Incomplete or incompatible study package: {source}")

    records = []
    for entry, proc in zip(plan["processes"], processes, strict=True):
        if not proc.get("passed"):
            raise ValueError(f"Process {entry['package']} did not pass")
        pkg_dir = source / entry["package"]
        spec, captures = acceptance.verify_package(pkg_dir)
        if len(captures) != 1:
            raise ValueError("Expected one run per process package")
        report_path, report = captures[0]
        case = report["cases"][0]
        measured = [extract_frame_metrics(f) for f in case["frames"] if not f["warmup"]]
        medians = {m: statistics.median(f[m] for f in measured) for m in METRICS}
        means = {m: statistics.mean(f[m] for f in measured) for m in METRICS}
        diag_payload = None
        if plan["phase"] == "diagnostic":
            last_frame = case["frames"][-1]
            diag_payload = {
                "directory": str(report_path.parent),
                "captures": case.get("captures", []),
                "lodStatistics": last_frame.get("shadow", {}).get("lodStatistics", []),
                "gpuWorkTotals": last_frame.get("shadow", {}).get("gpuWork", {}).get("totals", {}),
                "comparisons": case.get("comparisons", []),
            }
        records.append({
            **entry,
            "caseSpec": spec["cases"][0],
            "medians": medians,
            "means": means,
            "frameCount": len(measured),
            "diagnostic": diag_payload,
        })
    return plan, records


def read_diagnostic_raw_images(record: dict, frame: int) -> dict[str, np.ndarray]:
    diag = record["diagnostic"]
    cap = next(c for c in diag["captures"] if c["frame"] == frame)
    base = Path(diag["directory"])
    out = {}
    for key, res, dtype in (
        ("shadow", "Shadows.shadows", "u1"),
        ("depth", "VBuffer.depth", "<f4"),
        ("visibility", "VBuffer.visibility", "<u4"),
    ):
        meta = cap["rawImages"][res]
        arr = np.fromfile(base / meta["file"], dtype=dtype).reshape(
            meta["layerCount"], meta["height"], meta["width"]
        )[0]
        out[key] = arr
    return out


def authored_triangles(scene_path: Path) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    document = acceptance.read(scene_path)
    buffers = [(scene_path.parent / entry["uri"]).read_bytes() for entry in document["buffers"]]

    def accessor(index: int) -> np.ndarray:
        value = document["accessors"][index]
        if "sparse" in value or value.get("normalized", False):
            raise ValueError("Expected non-sparse unnormalized accessors")
        view = document["bufferViews"][value["bufferView"]]
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[value["componentType"]])
        comps = {"SCALAR": 1, "VEC3": 3}[value["type"]]
        stride = view.get("byteStride", comps * dtype.itemsize)
        start = view.get("byteOffset", 0) + value.get("byteOffset", 0)
        return np.ndarray(
            (value["count"], comps), dtype=dtype,
            buffer=buffers[view["buffer"]], offset=start,
            strides=(stride, dtype.itemsize),
        ).copy()

    def local_matrix(node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
        x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot @ np.diag(node.get("scale", [1.0, 1.0, 1.0]))
        mat[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
        return mat

    triangles, owners, instances = [], [], []

    def visit(index: int, parent: np.ndarray) -> None:
        node = document["nodes"][index]
        world = parent @ local_matrix(node)
        if "mesh" in node:
            mesh = node["mesh"]
            for prim_idx, prim in enumerate(document["meshes"][mesh]["primitives"]):
                verts = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
                verts = verts @ world[:3, :3].T + world[:3, 3]
                indices = accessor(prim["indices"]).ravel() if "indices" in prim else np.arange(len(verts))
                tris = verts[indices.reshape(-1, 3)]
                triangles.append(tris)
                owners.append(np.full(len(tris), mesh, dtype=np.int32))
                instances.append({"node": index, "mesh": mesh, "primitive": prim_idx, "triangles": len(tris)})
        for child in node.get("children", []):
            visit(child, world)

    for root in document["scenes"][document.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4, dtype=np.float64))
    return np.ascontiguousarray(np.concatenate(triangles)), np.concatenate(owners), instances


def build_bvh(triangles: np.ndarray) -> tuple[dict, int]:
    lows, highs = triangles.min(axis=1), triangles.max(axis=1)
    centroids = triangles.mean(axis=1)
    order = np.arange(len(triangles), dtype=np.int32)
    bounds, nodes = [], []
    max_depth = 0

    def build(first: int, count: int, depth: int) -> int:
        nonlocal max_depth
        max_depth = max(max_depth, depth)
        sel = order[first:first + count]
        lo, hi = lows[sel].min(axis=0), highs[sel].max(axis=0)
        idx = len(nodes)
        bounds.append(np.concatenate((lo, hi)))
        nodes.append((first, count, -1, -1))
        if count > 16:
            axis = int(np.argmax(hi - lo))
            mid = count // 2
            order[first:first + count] = sel[np.argpartition(centroids[sel, axis], mid)]
            left = build(first, mid, depth + 1)
            right = build(first + mid, count - mid, depth + 1)
            nodes[idx] = (first, 0, left, right)
        return idx

    build(0, len(triangles), 0)
    a = np.ascontiguousarray(triangles[order, 0], dtype=np.float64)
    e1 = np.ascontiguousarray(triangles[order, 1] - triangles[order, 0], dtype=np.float64)
    e2 = np.ascontiguousarray(triangles[order, 2] - triangles[order, 0], dtype=np.float64)
    bvh = {
        "a": a,
        "e1": e1,
        "e2": e2,
        "bounds": np.asarray(bounds, dtype=np.float64),
        "nodes": nodes,
        "order": order,
    }
    return bvh, max_depth


def camera_rays_ortho(camera: dict, xs: np.ndarray, ys: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if camera["projection"] != "orthographic":
        raise ValueError("Authored Bunny oracle expects an orthographic camera")
    eye = np.asarray(camera["eye"], dtype=np.float64)
    forward = np.asarray(camera["center"], dtype=np.float64) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, camera["up"])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    half_h = camera["orthoHeight"] * 0.5
    origins = eye + np.outer((2.0 * (xs + 0.5) / width - 1.0) * (width / height) * half_h, right)
    origins += np.outer((1.0 - 2.0 * (ys + 0.5) / height) * half_h, up)
    return np.ascontiguousarray(origins), forward


def brute_ray_hit(origin: np.ndarray, direction: np.ndarray, minimum: float, maximum: float,
                  bvh: dict) -> tuple[float, int]:
    a, e1, e2, order = bvh["a"], bvh["e1"], bvh["e2"], bvh["order"]
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    valid = np.abs(det) >= 1e-12
    safe_det = np.where(valid, det, 1.0)
    tvec = origin[None, :] - a
    u = np.einsum("ij,ij->i", tvec, p) / safe_det
    q = np.cross(tvec, e1)
    v = np.einsum("j,ij->i", direction, q) / safe_det
    dist = np.einsum("ij,ij->i", e2, q) / safe_det
    hit = valid & (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1.0 + 1e-12) & (dist > minimum) & (dist < maximum)
    if not np.any(hit):
        return maximum, -1
    hit_idx = np.flatnonzero(hit)
    best_local = hit_idx[int(np.argmin(dist[hit_idx]))]
    return float(dist[best_local]), int(order[best_local])


def trace_parallel_rays(origins: np.ndarray, direction: np.ndarray, minimum: float, maximum: float,
                        bvh: dict, any_hit: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized float64 BVH tracer for parallel orthographic/directional rays."""
    n = len(origins)
    nearest = np.full(n, maximum, dtype=np.float64)
    hit_tri = np.full(n, -1, dtype=np.int32)
    if n == 0:
        return nearest, hit_tri

    a_all, e1_all, e2_all = bvh["a"], bvh["e1"], bvh["e2"]
    bounds, nodes, order = bvh["bounds"], bvh["nodes"], bvh["order"]
    # Precompute direction-dependent Möller-Trumbore terms once for all triangles.
    p_all = np.cross(direction, e2_all)
    det_all = np.einsum("ij,ij->i", e1_all, p_all)
    valid_tri = np.abs(det_all) >= 1e-12
    inv_det_all = np.where(valid_tri, 1.0 / np.where(valid_tri, det_all, 1.0), 0.0)

    parallel_axis = np.abs(direction) < 1e-12
    inv_dir = np.where(parallel_axis, 0.0, 1.0 / np.where(parallel_axis, 1.0, direction))

    def box_hits(node_idx: int, active: np.ndarray) -> np.ndarray:
        b = bounds[node_idx]
        orig = origins[active]
        t_near = np.full(len(active), minimum, dtype=np.float64)
        t_far = nearest[active].copy()
        ok = np.ones(len(active), dtype=bool)
        for ax in range(3):
            if parallel_axis[ax]:
                ok &= (orig[:, ax] >= b[ax] - 1e-9) & (orig[:, ax] <= b[ax + 3] + 1e-9)
            else:
                v0 = (b[ax] - 1e-9 - orig[:, ax]) * inv_dir[ax]
                v1 = (b[ax + 3] + 1e-9 - orig[:, ax]) * inv_dir[ax]
                lo = np.minimum(v0, v1)
                hi = np.maximum(v0, v1)
                t_near = np.maximum(t_near, lo)
                t_far = np.minimum(t_far, hi)
        ok &= (t_far >= t_near)
        return active[ok]

    stack: list[tuple[int, np.ndarray]] = [(0, np.arange(n, dtype=np.int32))]
    while stack:
        node_idx, active = stack.pop()
        if any_hit:
            active = active[hit_tri[active] < 0]
            if len(active) == 0:
                continue
        surviving = box_hits(node_idx, active)
        if len(surviving) == 0:
            continue
        first, count, left, right = nodes[node_idx]
        if count:
            orig = origins[surviving]
            cur_near = nearest[surviving]
            cur_tri = hit_tri[surviving]
            for pos in range(first, first + count):
                if not valid_tri[pos]:
                    continue
                tvec = orig - a_all[pos]
                u = (tvec @ p_all[pos]) * inv_det_all[pos]
                mask = (u >= -1e-12) & (u <= 1.0 + 1e-12)
                if not np.any(mask):
                    continue
                sub = np.flatnonzero(mask)
                q = np.cross(tvec[sub], e1_all[pos])
                v = (q @ direction) * inv_det_all[pos]
                dist = (q @ e2_all[pos]) * inv_det_all[pos]
                hit = (v >= -1e-12) & (u[sub] + v <= 1.0 + 1e-12) & (dist > minimum) & (dist < cur_near[sub])
                if np.any(hit):
                    h = sub[hit]
                    cur_near[h] = dist[hit]
                    cur_tri[h] = order[pos]
            nearest[surviving] = cur_near
            hit_tri[surviving] = cur_tri
        else:
            stack.append((right, surviving))
            stack.append((left, surviving))
    return nearest, hit_tri


def cmd_oracle(args: argparse.Namespace) -> None:
    source = args.source.resolve()
    plan, records = read_run_records(source)
    if plan["phase"] != "diagnostic":
        raise ValueError("Oracle evaluation requires a diagnostic study package")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    scene_path = Path(records[0]["caseSpec"]["scene"])
    triangles, owners, instances = authored_triangles(scene_path)
    bvh, max_depth = build_bvh(triangles)
    report = {
        "protocol": ORACLE_PROTOCOL,
        "createdUtc": utc_now(),
        "source": str(source),
        "sourceManifestSHA256": acceptance.digest(source / "Manifest.json"),
        "scenario": plan["scenario"],
        "contract": {
            "depthTolerance": DEPTH_TOLERANCE,
            "erodePixels": 0,
            "originOffsetsMetres": list(EPSILONS),
            "triangleMinimumDistanceMetres": TRIANGLE_EPSILON,
        },
        "geometry": {
            "scene": str(scene_path),
            "triangles": len(triangles),
            "bvhDepth": max_depth,
            "instances": len(instances),
        },
        "rows": [],
        "passed": False,
    }

    by_key = {(r["workload"], r["arm"]): r for r in records}
    primary_eps_idx = list(EPSILONS).index(1e-5)

    for workload in plan["workloads"]:
        case_spec = by_key[workload, "Off"]["caseSpec"]
        camera = case_spec["camera"]
        to_light = -np.asarray(case_spec["lighting"]["sun"]["direction"], dtype=np.float64)
        to_light /= np.linalg.norm(to_light)

        for frame in (32, 47):
            imgs = {arm: read_diagnostic_raw_images(by_key[workload, arm], frame) for arm in ARMS}
            ref = imgs["Off"]
            for arm in ARMS:
                if not np.array_equal(imgs[arm]["depth"], ref["depth"]) or not np.array_equal(imgs[arm]["visibility"], ref["visibility"]):
                    raise ValueError(f"Primary depth/visibility diverged between Off and {arm}")
            masks = quality.masks_for(ref, camera)
            bunny = masks["bunny"]
            ys, xs = np.where(bunny)
            height, width = bunny.shape
            origins, cam_dir = camera_rays_ortho(camera, xs, ys, width, height)
            distances, hit_ids = trace_parallel_rays(origins, cam_dir, camera["znear"], camera["zfar"], bvh, any_hit=False)
            has_hit = hit_ids >= 0
            hit_owners = np.full(len(hit_ids), -1, dtype=np.int32)
            hit_owners[has_hit] = owners[hit_ids[has_hit]]
            is_bunny = hit_owners == 0
            positions = origins[is_bunny] + distances[is_bunny, None] * cam_dir[None, :]
            cpu_depth = np.full(len(hit_ids), np.nan)
            cpu_depth[has_hit] = (camera["zfar"] - distances[has_hit]) / (camera["zfar"] - camera["znear"])
            residual = np.abs(cpu_depth - ref["depth"][ys, xs])
            qualified_vec = is_bunny & (residual <= DEPTH_TOLERANCE)
            qualified = np.zeros_like(bunny)
            qualified[ys, xs] = qualified_vec

            # Brute-force cross-check on deterministic subset + all unresolved pixels.
            subset = np.flatnonzero((xs % 31 == 0) & (ys % 29 == 0))
            unresolved = np.flatnonzero(~qualified_vec)
            cam_check = np.union1d(subset, unresolved)
            for idx in cam_check:
                dist_b, tri_b = brute_ray_hit(origins[idx], cam_dir, camera["znear"], camera["zfar"], bvh)
                if (tri_b >= 0) != bool(has_hit[idx]) or (tri_b >= 0 and (abs(dist_b - distances[idx]) > 1e-9 or owners[tri_b] != hit_owners[idx])):
                    raise ValueError("Authored BVH camera intersection disagreed with brute-force reference")

            bunny_indices = np.flatnonzero(is_bunny)
            shadow_subset = np.flatnonzero((xs[is_bunny] % 31 == 0) & (ys[is_bunny] % 29 == 0))
            eps_results = []
            for eps in EPSILONS:
                ray_origins = positions + to_light[None, :] * eps
                _, sh_hits = trace_parallel_rays(ray_origins, to_light, TRIANGLE_EPSILON, 1e30, bvh, any_hit=True)
                vals = np.where(sh_hits < 0, np.uint8(255), np.uint8(0))
                for idx in shadow_subset:
                    _, tri_b = brute_ray_hit(ray_origins[idx], to_light, TRIANGLE_EPSILON, 1e30, bvh)
                    if (tri_b < 0) != (vals[idx] == 255):
                        raise ValueError("Authored BVH shadow ray disagreed with brute-force reference")
                truth = np.full((height, width), 127, dtype=np.uint8)
                truth[ys[bunny_indices], xs[bunny_indices]] = vals
                res = evaluate_oracle_pixel_sets(
                    truth, qualified,
                    imgs["Off"]["shadow"], imgs["Legacy"]["shadow"],
                    imgs["RefinedZeroLen"]["shadow"], imgs["Refined"]["shadow"],
                )
                res["epsilonMetres"] = eps
                eps_results.append(res)

            row = {
                "workload": workload,
                "frame": frame,
                "bunnyPixels": int(bunny.sum()),
                "qualifiedPixels": int(qualified.sum()),
                "unresolvedPixels": int(np.count_nonzero(bunny & ~qualified)),
                "bruteForceCameraSamples": int(len(cam_check)),
                "bruteForceShadowSamples": int(len(shadow_subset) * len(EPSILONS)),
                "epsilonResults": eps_results,
                "passed": bool(eps_results[primary_eps_idx]["passed"]),
            }
            report["rows"].append(row)

    report["passed"] = bool(report["rows"]) and all(r["passed"] for r in report["rows"])
    acceptance.save(output / "OracleReport.json", report)
    seal_directory(output)
    print(f"{output / 'OracleReport.json'} (passed={report['passed']})")
    if not report["passed"]:
        raise RuntimeError("Independent authored-triangle oracle gate failed")


def cmd_report(args: argparse.Namespace) -> None:
    plan, records = read_run_records(args.source)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    summary: dict[str, object] = {
        "protocol": PROTOCOL,
        "phase": plan["phase"],
        "scenario": plan["scenario"],
        "workloads": plan["workloads"],
        "blocks": plan["blocks"],
        "records": [
            {k: r[k] for k in ("workload", "arm", "block", "package", "medians", "means", "frameCount")}
            for r in records
        ],
    }
    lines = [
        f"# VSM Shadow LOD Study Report ({plan['scenario']} / {plan['phase']})",
        "",
        "Fixed multi-level Bunny + plane fixture (768x512, orthographic Hard directional light, GPU hierarchical shadow LOD).",
        "Pass/graph GPU spans exclude presentation; no general application FPS claim.",
        "",
    ]

    if plan["phase"] == "timing":
        comparisons = compute_block_statistics(records, plan["workloads"], int(plan["blocks"]))
        gate = evaluate_warm_cache_gate(comparisons)
        summary["comparisons"] = comparisons
        summary["warmCacheShadowsGate"] = gate
        lines.append(f"Warm-cache Refined/Off Shadows gate (`<= +{WARM_CACHE_SHADOWS_GATE_PERCENT:.0f}%`): "
                     f"**{'PASS' if gate['passed'] else 'FAIL'}** "
                     f"({gate.get('changePercent', float('nan')):+.2f}%, 95% CI "
                     f"[{gate.get('ci95Percent', [float('nan'), float('nan')])[0]:+.2f}%, "
                     f"{gate.get('ci95Percent', [float('nan'), float('nan')])[1]:+.2f}%]).")
        lines += [
            "",
            "| Workload | Candidate / Baseline | Metric | Baseline (ms) | Candidate (ms) | Delta (ms) | Change | 95% CI |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for row in comparisons:
            if "changePercent" not in row:
                continue
            lo, hi = row["ci95Percent"]
            lines.append(
                f"| {row['workload']} | {row['candidate']} / {row['baseline']} | {row['metric']} | "
                f"{row['baselineMedianMs']:.4f} | {row['candidateMedianMs']:.4f} | "
                f"{row['deltaMs']:+.4f} | {row['changePercent']:+.2f}% | [{lo:+.2f}%, {hi:+.2f}%] |"
            )
    else:
        lines += [
            "| Workload | Arm | Selected Clusters | Selected Tri Slots | Base Tri Slots | Build Decoded Tris | Raster Decoded Tris |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in records:
            lod = r["diagnostic"]["lodStatistics"]
            wk = r["diagnostic"]["gpuWorkTotals"]
            lines.append(
                f"| {r['workload']} | {r['arm']} | {lod[4] if len(lod) > 4 else 0} | "
                f"{lod[5] if len(lod) > 5 else 0} | {lod[10] if len(lod) > 10 else 0} | "
                f"{wk.get('buildDecodedTriangles', 0)} | {wk.get('rasterDecodedTriangles', 0)} |"
            )

    acceptance.save(output / "Summary.json", summary)
    (output / "Report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "Report.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Cook/verify Bunny fixture and generate sealed study cases")
    p_prep.add_argument("--output", type=Path, required=True)
    p_prep.add_argument("--scenario", choices=SCENARIOS, default="Baseline")
    p_prep.add_argument("--fixture-dir", type=Path)
    p_prep.add_argument("--exe", type=Path)
    p_prep.add_argument("--timeout", type=float, default=600.0)

    p_run = sub.add_parser("run", help="Run diagnostic or ABCDDCBA timing processes")
    p_run.add_argument("--cases-dir", type=Path, required=True)
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--phase", choices=("diagnostic", "timing"), required=True)
    p_run.add_argument("--workload", choices=WORKLOADS)
    p_run.add_argument("--blocks", type=int, default=3)
    p_run.add_argument("--exe", type=Path)
    p_run.add_argument("--timeout", type=float, default=600.0)

    p_ora = sub.add_parser("oracle", help="Run double-precision authored-triangle CPU BVH oracle")
    p_ora.add_argument("source", type=Path)
    p_ora.add_argument("output", type=Path)

    p_rep = sub.add_parser("report", help="Generate Markdown and JSON summary from sealed package")
    p_rep.add_argument("source", type=Path)
    p_rep.add_argument("output", type=Path)

    args = parser.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run, "oracle": cmd_oracle, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
