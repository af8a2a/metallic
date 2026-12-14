"""Phase 0 fixed material workloads: capture, verify, and compare linear HDR evidence."""
import argparse
import copy
import csv
import hashlib
import importlib.util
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
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "LookDev/MaterialSystem"

UNSTABLE_RERUN_CASE_IDS = (
    "M04_BrushedMetal-uniform-Deferred",
    "M08_MaskedCard-textured-Deferred",
    "S02_IOR_Roughness-uniform-PT",
    "S03_Coat-uniform-PT",
    "S04_Anisotropy-uniform-PT",
)
NAN_RETEST_CASE_IDS = (
    "M06_SolidGlass-uniform-PT",
    "M06_SolidGlass-textured-PT",
    "S05_Transmission-uniform-PT",
)
MATERIAL_PASS_MARKER_TOKENS = (
    "Deferred",
    "Material classification",
    "Deferred shading",
    "Reference",
    "Path trace shading",
    "PathTrace",
    "Fiber",
    "VBuffer",
)
_PIPELINE_STAT_RE = re.compile(
    r"\[PipelineStatistics\] entry=(\S+) spirv=([0-9a-f]{16}) executable=(.*?) subgroup=(\d+) (.*?)=(.*?) \((.*)\)$"
)
_PIPELINE_BIND_RE = re.compile(
    r"\[PipelineStatisticsBinding\] cacheKey=([0-9a-f]{16}) inputSpirvFnv1a64=(\d+) deviceSpirvFnv1a64=(\d+) shader=(\S+) entry=(\S+)$"
)
_STALL_METRIC_TOKENS = (
    "stall", "scoreboard", "throttle", "wait", "not_selected",
    "barrier", "drain", "no_instruction", "branch_resolving", "warps_issue_stalled",
)
_OCCUPANCY_METRIC_TOKENS = (
    "warps_active", "occupancy", "active_threads", "predicated_on", "issue_active",
)
_THROUGHPUT_METRIC_TOKENS = (
    "throughput", "sm__", "l1tex__", "lts__", "dram__", "rtcore", "tpc__", "sol",
)


def detect_build_type(cache_path):
    text = Path(cache_path).read_text(encoding="utf-8-sig")
    for build_type in ("Release", "RelWithDebInfo"):
        if f"CMAKE_BUILD_TYPE:STRING={build_type}" in text:
            return build_type
    raise ValueError("Use an existing Release or RelWithDebInfo build")


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def asset_paths(case_path=None):
    if case_path is not None:
        config = read(case_path)
        return sorted({case_path, *[Path(p) for p in config["assetFiles"]],
                       *[case_path.parent / c["graph"] for c in config["cases"]]})
    files = set(FIXTURES.rglob("*.json"))
    for directory in [ROOT / "Asset/LookDev/OpenPBRDefault"]:
        files.update(p for p in directory.rglob("*") if p.is_file() and not p.name.endswith(".meshlets.bin"))
    groom = ROOT / "External/RTXCR-Assets/Claire/ponyTail_15vtx.gltf"
    files.add(groom)
    model = read(groom)
    for item in model.get("buffers", []) + model.get("images", []):
        uri = item.get("uri", "")
        if uri and not uri.startswith("data:"):
            files.add(groom.parent / uri)
    files.add(ROOT / "External/RTXCR-Assets/EnvironmentMaps/studio_small_09_1k.hdr")
    sidecar = groom.with_suffix(".metallic_scene.json")
    if sidecar.exists():
        files.add(sidecar)
    return sorted(files)


def identity(exe, case_path=None):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()
    sources = list((ROOT / "Shaders").rglob("*.slang")) + list((ROOT / "Shaders").rglob("*.hlsli"))
    sources += list((ROOT / "Source").rglob("*.cpp")) + list((ROOT / "Source").rglob("*.h"))
    sources += [ROOT / "tests/rhi/MaterialBaselineTests.cpp", Path(__file__)]
    # Inspect superproject metadata without requiring access to every optional
    # submodule checkout. External index entries and workload hashes remain recorded.
    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--short", "--ignore-submodules=all"),
            "statusScope": "Superproject only; submodule worktrees are not inspected",
            "submodules": git("ls-files", "--stage", "External"), "platform": platform.platform(),
            "python": sys.version, "exe": str(exe),
            "binaries": {str(p): digest(p) for p in [exe, *sorted(exe.parent.glob("*.dll"))]},
            "workload": {(str(p) if case_path else str(p.relative_to(ROOT)).replace("\\", "/")): digest(p)
                         for p in asset_paths(case_path)},
            "sources": {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in sorted(set(sources))}}


def seal(output):
    save(output / "Manifest.json", {str(p.relative_to(output)).replace("\\", "/"): digest(p)
         for p in sorted(output.rglob("*")) if p.is_file() and p.name != "Manifest.json"})


def images(output, excluded=()):
    import numpy as np
    result = {}
    for report_path in sorted(output.glob("run-*/MaterialBaseline.json")):
        report = read(report_path)
        for case in report["cases"]:
            if case["id"] in excluded or not case.get("validHDR", True):
                continue
            dtype = "<f2" if case["format"] == "RGBA16F" else "<f4"
            pixels = np.fromfile(report_path.parent / case["image"], dtype=dtype).astype(np.float32)
            pixels = pixels.reshape(case["height"], case["width"], 4)
            if not np.isfinite(pixels).all():
                raise ValueError("Nonfinite HDR image")
            result.setdefault(case["id"], []).append(pixels)
    return result


def validate_node_queues(nodes, expected=None):
    if expected is None:
        if any(type(node["queue"]) is not int or node["queue"] != 0 for node in nodes):
            raise ValueError("Unexpected asynchronous timing scope")
        return
    if (not isinstance(expected, dict) or not expected or
        any(not isinstance(name, str) or not name or type(queue) is not int or queue not in (0, 1, 2)
            for name, queue in expected.items())):
        raise ValueError("Invalid expectedNodeQueues contract")
    actual = {node["name"]: node["queue"] for node in nodes}
    if (len(actual) != len(nodes) or actual != expected or
        any(type(node["queue"]) is not int for node in nodes)):
        raise ValueError("Unexpected node timing queue contract")


def capture_cache_policy(warmup_frames):
    excluded = f"frames 0-{warmup_frames - 1} excluded" if warmup_frames else "no warmup frames excluded"
    return f"Existing disk caches retained; {excluded}; no GPU clock changes"


def capture_context(report, config):
    # Old sealed reports have no execution context. Preserve that uncertainty.
    specs = {case["id"]: case for case in config["cases"]}
    if "executionContext" not in report:
        if any("streamingPrimeFrames" in case for case in specs.values()):
            raise ValueError("Missing execution context for streaming priming")
        return None
    context = report["executionContext"]
    if context["selectedTests"] != 1 or context["baselineOrdinal"] != 1:
        raise ValueError("Isolated baseline process required for timing")
    readiness = {}
    ranges = {}
    for case in report["cases"]:
        sequence = case["frameSequence"]
        spec = specs[case["id"]]
        frames = spec.get("frameCount", config.get("frames", case.get("frameCount")))
        prime = spec.get("streamingPrimeFrames", 0)
        startup = sequence.get("streamingPrime", [])
        if (type(prime) is not int or prime < 0 or len(startup) != prime or
                case.get("streamingPrimeFrames", 0) != prime or
                any(row["executionId"] != i or not row["mapAvailable"] for i, row in enumerate(startup))):
            raise ValueError("Inconsistent streaming priming sequence")
        if prime and (sequence.get("accumulatedFrames") != frames or
                      spec["samplesPerFrame"] * frames != spec["accumulatedSpp"]):
            raise ValueError("GPU accumulation count differs from sample budget")
        ids = sequence["executionIds"]
        if (sequence["captureFrame"] != frames - 1 or len(ids) != frames or
                any(execution != prime + i for i, execution in enumerate(ids)) or
                any(row["executionId"] != prime + row["frame"] for row in case.get("warmup", []) + case["frames"])):
            raise ValueError("Inconsistent baseline execution sequence")
        ranges[case["id"]] = {"first": ids[0], "last": ids[-1], "streamingPrimeFrames": prime,
                              "accumulatedFrames": sequence.get("accumulatedFrames")}
        ready = sequence["firstEnvironmentReadyFrame"]
        readiness[case["id"]] = ready
        if spec.get("requireEnvironment", True):
            states = case["environmentTransitions"]
            # EnvironmentLightingStatus::Ready is 2 in the v1 report.
            if (ready != 0 or not states or states[0]["frame"] != 0 or
                    any(state["status"] != 2 or not state["mapAvailable"] for state in states)):
                raise ValueError("Environment unavailable during capture")
    return {**context, "firstEnvironmentReadyFrame": readiness, "executionRanges": ranges}


def verify(output):
    manifest = read(output / "Manifest.json")
    actual = {str(p.relative_to(output)).replace("\\", "/"): digest(p)
              for p in output.rglob("*") if p.is_file() and p.name != "Manifest.json"}
    if manifest != actual:
        raise ValueError("Evidence file set or hash changed")
    reports = sorted(output.glob("run-*/MaterialBaseline.json"))
    processes = read(output / "Process.json")
    run_count = processes.get("runCount", 3)
    if type(run_count) is not int or not 1 <= run_count <= 10:
        raise ValueError("runCount must be an integer from 1 to 10")
    if len(reports) != run_count or processes["exitCodes"] != [0] * run_count:
        raise ValueError(f"Exactly {run_count} successful independent processes required")
    config = read(output / "fixtures/Cases.json")
    specifications = config["cases"]
    expected = {c["id"] for c in specifications}
    if not expected or len(expected) != len(specifications):
        raise ValueError("Distinct material cases required")
    invalid_hdr = {}
    contexts = []
    signatures = {name: [] for name in expected}
    first_cases = {c["id"]: c for c in read(reports[0])["cases"]}
    for path in reports:
        report = read(path)
        if report["validation"] or len(report["cases"]) != len(expected) or {c["id"] for c in report["cases"]} != expected:
            raise ValueError("Invalid case set or diagnostic timings")
        contexts.append(capture_context(report, config))
        for case in report["cases"]:
            spec = next(c for c in specifications if c["id"] == case["id"])
            if "expectedNodeQueues" in spec and spec["expectedNodeQueues"] is None:
                raise ValueError("Invalid expectedNodeQueues contract")
            if any(case.get(key) != value for key, value in spec.items()):
                raise ValueError("Captured case differs from fixed fixture")
            if config.get("version", 1) >= 2:
                first = first_cases[case["id"]]
                if case["resolvedGraph"] != first["resolvedGraph"]:
                    raise ValueError("Resolved graph changed between processes")
                if spec.get("requireEnvironment", True) and not case["environmentTransitions"]:
                    raise ValueError("Missing HDR environment evidence")
            if case["format"] not in ("RGBA16F", "RGBA32F") or Path(case["image"]).name != case["image"]:
                raise ValueError("Invalid HDR format or image path")
            # A numeric comparison loses signed zero and the original storage format.
            image = path.parent / case["image"]
            texel_bytes = 8 if case["format"] == "RGBA16F" else 16
            if image.stat().st_size != case["width"] * case["height"] * texel_bytes:
                raise ValueError("HDR byte extent mismatch")
            signatures[case["id"]].append({"format": case["format"], "sha256": actual[image.relative_to(output).as_posix()]})
            if config.get("version", 1) >= 2:
                import numpy as np
                pixels = np.fromfile(path.parent / case["image"], dtype="<f2" if case["format"] == "RGBA16F" else "<f4")
                count_nonfinite = int(np.count_nonzero(~np.isfinite(pixels)))
                if (pixels.size != case["width"] * case["height"] * 4 or
                    count_nonfinite != case["nonfiniteComponents"] or case["validHDR"] != (count_nonfinite == 0)):
                    raise ValueError("HDR quality metadata mismatch")
                if count_nonfinite:
                    invalid_hdr.setdefault(case["id"], {})[path.parent.name] = count_nonfinite
            frames = case["frames"]
            warmup, count = config.get("warmupFrames", 32), config.get("timingFrames", 64)
            if [f["frame"] for f in frames] != list(range(warmup, warmup + count)):
                raise ValueError("Missing or reordered timing frames")
            if len({f["executionId"] for f in frames}) != count:
                raise ValueError("Repeated GPU execution IDs")
            if any(not math.isfinite(f["graphMs"]) or f["graphMs"] <= 0 for f in frames):
                raise ValueError("Invalid GPU times")
            required = spec.get("requiredTiming") or {"OpenPBRPathTrace": ("Reference", "Path trace shading"),
                        "OpenPBRDeferred": ("Deferred", "Material classification"),
                        "RTXCRChiang": ("PathTrace", "Path trace shading")}[case["id"]]
            for frame in frames:
                if config.get("version", 1) >= 2:
                    # The registered VBuffer graph forks early/late raster work,
                    # then joins before Deferred. Its graphics envelope includes
                    # those waits; it is not the sum of concurrent queue times.
                    expected_branches = spec.get("expectedAsyncComputeBranches", 2 if spec.get("backend") == "Deferred" else 0)
                    if frame["asyncComputeBranches"] != expected_branches:
                        raise ValueError("Unexpected asynchronous timing scope")
                    validate_node_queues(frame["nodes"], spec.get("expectedNodeQueues"))
                node = next((n for n in frame["nodes"] if n["name"] == required[0]), None)
                if node is None or node["gpuMs"] is None:
                    raise ValueError("Missing material pass timing")
                section = next((s for s in node["sections"] if s["name"] == required[1]), None)
                if required[1] and (section is None or section["gpuMs"] is None):
                    raise ValueError("Missing required GPU scope")
                if not math.isfinite(node["gpuMs"]) or node["gpuMs"] <= 0:
                    raise ValueError("Invalid material pass time")
    import numpy as np
    aa = {}
    for name, runs in images(output, invalid_hdr).items():
        if len(runs) != run_count:
            raise ValueError("Missing image repeat")
        if run_count == 1:
            aa[name] = {"qualified": False, "meaning": "One process; image A/A stability is untested.",
                        "maxAbsoluteDifference": None, "rgbRMSE": [], "exact": None, "images": signatures[name]}
            continue
        reference = runs[0].astype(np.float64)
        aa[name] = {"maxAbsoluteDifference": float(max(np.max(np.abs(x - reference)) for x in runs[1:])),
                    "rgbRMSE": [float(np.sqrt(np.mean((x[:, :, :3] - reference[:, :, :3]) ** 2))) for x in runs[1:]],
                    "exact": all(image == signatures[name][0] for image in signatures[name][1:]),
                    "images": signatures[name]}
    return {"verified": True, "meaning": "Evidence integrity only; invalidHDR cases are NOT qualified performance baselines.",
            "runCount": run_count, "executionContexts": contexts, "invalidHDR": invalid_hdr, "imageAA": aa}


def run(args):
    exe, output = args.exe.resolve(), args.output.resolve()
    if output.exists():
        raise ValueError("Use a new output directory")
    cache = exe.parent.parent / "CMakeCache.txt"
    build_type = detect_build_type(cache)
    if (ROOT / "build/shader-experiment.lock").exists():
        raise ValueError("Shader experiment lock exists; do not overlap GPU experiments")
    lock = ROOT / "build/material-phase0.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        output.mkdir(parents=True)
        case_path = args.cases.resolve() if args.cases else None
        before = identity(exe, case_path)
        before["buildType"] = build_type
        save(output / "Identity.json", before)
        shutil.copytree(case_path.parent if case_path else FIXTURES, output / "fixtures")
        shutil.copy2(cache, output / "CMakeCache.txt")
        shutil.copy2(__file__, output / "MaterialBaseline.py")
        shutil.copy2(ROOT / "tests/rhi/MaterialBaselineTests.cpp", output / "MaterialBaselineTests.cpp")
        with (output / "WorkingTree.patch").open("wb") as stream:
            subprocess.run(["git", "diff", "--binary", "--ignore-submodules=all", "HEAD"], cwd=ROOT, stdout=stream, check=True)
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,pstate,temperature.gpu", "--format=csv"], text=True)
        (output / "GPU.csv").write_text(gpu)
        (output / "GPUProcesses.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True))
        env = {k: v for k, v in os.environ.items() if not k.startswith("METALLIC_")}
        env.update(METALLIC_NSIGHT_GRAPHICS_CAPTURE="0", METALLIC_SHADER_CAPTURE_SYMBOLS="0")
        if env.get("VK_INSTANCE_LAYERS"):
            raise ValueError("Remove injected VK_INSTANCE_LAYERS for normal timing")
        if case_path:
            env["METALLIC_MATERIAL_BASELINE_CASES"] = str(case_path)
        save(output / "Environment.json", {k: v for k, v in env.items() if k.startswith("METALLIC_")})
        warmup_frames = read(output / "fixtures/Cases.json").get("warmupFrames", 32)
        processes = {"runCount": args.runs, "exitCodes": [], "commands": [], "timeoutSeconds": args.timeout,
                     "cache": capture_cache_policy(warmup_frames)}
        for index in range(args.runs):
            destination = output / f"run-{index}"
            destination.mkdir()
            command = [str(exe), "--gtest_filter=*material_phase0_baseline*", "--rhi-no-validation",
                       "--output-dir", str(destination), f"--gtest_output=xml:{destination / 'Tests.xml'}"]
            processes["commands"].append(command)
            print(f"Capturing process {index + 1}/{args.runs}: {destination}", flush=True)
            with (destination / "stdout.log").open("wb") as stdout, (destination / "stderr.log").open("wb") as stderr:
                with (destination / "Telemetry.csv").open("wb") as telemetry:
                    monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,pstate,temperature.gpu,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw", "--format=csv", "-l", "1"], stdout=telemetry, stderr=subprocess.DEVNULL)
                    try:
                        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, timeout=args.timeout)
                    finally:
                        monitor.terminate()
                        monitor.wait(timeout=10)
            processes["exitCodes"].append(completed.returncode)
            save(output / "Process.json", processes)
            tests = ET.parse(destination / "Tests.xml").getroot()
            if completed.returncode or tests.get("tests") != "1" or tests.get("failures") != "0" or tests.findall(".//skipped"):
                raise ValueError(f"Baseline process failed or skipped: {destination}")
        after = identity(exe, case_path)
        if any(before[key] != after[key] for key in ("binaries", "workload", "sources", "commit", "submodules")):
            raise ValueError("Inputs changed during capture")
        seal(output)
        print(json.dumps(verify(output), indent=2))
    finally:
        lock.unlink()


def compare(baseline, candidate):
    import numpy as np
    baseline_verification = verify(baseline)
    candidate_verification = verify(candidate)
    excluded = set(baseline_verification["invalidHDR"]) | set(candidate_verification["invalidHDR"])
    left, right = read(baseline / "Identity.json"), read(candidate / "Identity.json")
    if left["workload"] != right["workload"] or (baseline / "GPU.csv").read_text().splitlines()[0:1] != (candidate / "GPU.csv").read_text().splitlines()[0:1]:
        raise ValueError("Workload identity mismatch")
    # Temperature/pstate may change; GPU UUID and driver must remain identical.
    if (baseline / "GPU.csv").read_text().splitlines()[1].split(",")[:3] != (candidate / "GPU.csv").read_text().splitlines()[1].split(",")[:3]:
        raise ValueError("GPU or driver mismatch")
    a, b = images(baseline, excluded), images(candidate, excluded)
    result = {}
    for name in a:
        delta = b[name][0].astype(np.float64) - a[name][0]
        result[name] = {"maxAbsoluteDifference": float(np.abs(delta).max()), "rmse": float(np.sqrt(np.mean(delta * delta))),
                        "exact": (baseline_verification["imageAA"][name]["images"][0] ==
                                  candidate_verification["imageAA"][name]["images"][0])}
        for label, directory in (("baseline", baseline), ("candidate", candidate)):
            medians = []
            for path in sorted(directory.glob("run-*/MaterialBaseline.json")):
                case = next(c for c in read(path)["cases"] if c["id"] == name)
                medians.append(statistics.median(f["graphMs"] for f in case["frames"]))
            result[name][label + "GraphMediansMs"] = medians
    return {"cases": result, "excludedInvalidHDR": sorted(excluded), "baselineAA": baseline_verification["imageAA"],
            "candidateAA": candidate_verification["imageAA"],
            "baselineContexts": baseline_verification["executionContexts"],
            "candidateContexts": candidate_verification["executionContexts"],
            "performance": "Independent-process medians; these runs are not interleaved ABBA. No automatic speedup acceptance."}


def _percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * fraction
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo))


def parse_telemetry_csv(path):
    telemetry_path = Path(path)
    if not telemetry_path.is_file():
        return None
    raw_lines = [line.strip() for line in telemetry_path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    if len(raw_lines) < 2:
        return None
    reader = csv.reader(raw_lines)
    headers = [cell.strip().lower() for cell in next(reader)]

    def find_col(prefix):
        for index, header in enumerate(headers):
            if header.startswith(prefix):
                return index
        return None

    def parse_float(text):
        match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
        return float(match.group(0)) if match else None

    col_pstate = find_col("pstate")
    col_temp = find_col("temperature.gpu")
    col_util = find_col("utilization.gpu")
    col_mem = find_col("memory.used")
    col_sm = find_col("clocks.current.sm") if find_col("clocks.current.sm") is not None else find_col("clocks.sm")
    col_mclk = find_col("clocks.current.memory") if find_col("clocks.current.memory") is not None else find_col("clocks.mem")
    col_power = find_col("power.draw")

    pstates = []
    buckets = {"temperatureC": [], "utilizationPct": [], "memoryUsedMiB": [],
               "smClockMHz": [], "memClockMHz": [], "powerW": []}
    samples = 0
    for row in reader:
        if len(row) != len(headers):
            continue
        samples += 1
        if col_pstate is not None:
            state = row[col_pstate].strip()
            if state and state not in pstates:
                pstates.append(state)
        for key, col in (("temperatureC", col_temp), ("utilizationPct", col_util),
                         ("memoryUsedMiB", col_mem), ("smClockMHz", col_sm),
                         ("memClockMHz", col_mclk), ("powerW", col_power)):
            if col is not None:
                value = parse_float(row[col])
                if value is not None and math.isfinite(value):
                    buckets[key].append(value)

    def summarize(values):
        if not values:
            return None
        ordered = sorted(values)
        return {"min": ordered[0], "median": float(statistics.median(ordered)), "max": ordered[-1]}

    return {"sampleCount": samples, "pstates": pstates,
            **{key: summarize(vals) for key, vals in buckets.items()}}


def detect_spike_intervals(frame_rows, *, min_ratio=1.25, mad_sigma=3.0, warmup_rows=None):
    """Detect contiguous spike frame intervals within one timed process window."""
    if not frame_rows:
        raise ValueError("Cannot detect spikes on an empty timing window")
    ordered_frames = sorted(frame_rows, key=lambda row: row["frame"])
    values = [float(row["value"]) for row in ordered_frames]
    sorted_vals = sorted(values)
    median = float(statistics.median(sorted_vals))
    mad = float(statistics.median(abs(v - median) for v in values))
    mad_scaled = 1.4826 * mad
    threshold = max(median * min_ratio, median + mad_sigma * mad_scaled)
    q25 = _percentile(sorted_vals, 0.25)
    q75 = _percentile(sorted_vals, 0.75)

    intervals = []
    current = None
    for row in ordered_frames:
        frame_idx = int(row["frame"])
        val = float(row["value"])
        if val > threshold:
            if current is not None and frame_idx == current["endFrame"] + 1:
                current["endFrame"] = frame_idx
                current["frameCount"] += 1
                if val > current["peakMs"]:
                    current["peakMs"] = val
                    current["peakFrame"] = frame_idx
            else:
                if current is not None:
                    intervals.append(current)
                current = {
                    "startFrame": frame_idx,
                    "endFrame": frame_idx,
                    "frameCount": 1,
                    "peakFrame": frame_idx,
                    "peakMs": val,
                }
        elif current is not None:
            intervals.append(current)
            current = None
    if current is not None:
        intervals.append(current)

    for interval in intervals:
        interval["medianMs"] = median
        interval["thresholdMs"] = threshold
        interval["peakRatioToMedian"] = (interval["peakMs"] / median) if median > 0 else None

    quarter = max(1, len(ordered_frames) // 4)
    first_q = float(statistics.median(values[:quarter]))
    last_q = float(statistics.median(values[-quarter:]))
    drift = {
        "timedFirstQuarterMedianMs": first_q,
        "timedLastQuarterMedianMs": last_q,
        "firstToLastQuarterRatio": (first_q / last_q) if last_q > 0 else None,
        "warmupTailMedianMs": None,
    }
    if warmup_rows:
        ordered_warmup = sorted(warmup_rows, key=lambda row: row["frame"])
        tail = [float(row["value"]) for row in ordered_warmup[-min(8, len(ordered_warmup)):]]
        drift["warmupTailMedianMs"] = float(statistics.median(tail))

    return {
        "medianMs": median,
        "minMs": sorted_vals[0],
        "p95Ms": _percentile(sorted_vals, 0.95),
        "maxMs": sorted_vals[-1],
        "iqrMs": float(q75 - q25),
        "madScaledMs": mad_scaled,
        "spikeThresholdMs": threshold,
        "spikeFrameCount": sum(item["frameCount"] for item in intervals),
        "spikeIntervals": intervals,
        "drift": drift,
    }


def analyze_stability(output, threshold=None):
    """Verify evidence, compute stability & spike intervals, and strictly separate tables (AC1 & AC4)."""
    output = Path(output).resolve()
    verification = verify(output)
    config = read(output / "fixtures/Cases.json")
    limit = float(config.get("aaRelativeRangeLimit", 0.10) if threshold is None else threshold)
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("Stability threshold must be positive and finite")
    reports = [read(path) for path in sorted(output.glob("run-*/MaterialBaseline.json"))]
    run_dirs = sorted(path.parent for path in output.glob("run-*/MaterialBaseline.json"))
    telemetry_by_run = [parse_telemetry_csv(run_dir / "Telemetry.csv") for run_dir in run_dirs]
    specs = {spec["id"]: spec for spec in config["cases"]}
    invalid_hdr = verification["invalidHDR"]

    stable_table = []
    unstable_table = []
    nan_retest_table = []
    invalid_hdr_table = []

    for spec in config["cases"]:
        case_id = spec["id"]
        role = spec.get("caseRole", "nan-retest" if case_id in NAN_RETEST_CASE_IDS else "baseline")
        if case_id in invalid_hdr:
            invalid_hdr_table.append({
                "id": case_id,
                "caseRole": role,
                "group": spec.get("group"),
                "backend": spec.get("backend"),
                "validHDR": False,
                "nonfiniteByRun": invalid_hdr[case_id],
                "excludedFromRanking": True,
            })
            continue

        required = spec.get("requiredTiming") or {
            "OpenPBRPathTrace": ("Reference", "Path trace shading"),
            "OpenPBRDeferred": ("Deferred", "Material classification"),
            "RTXCRChiang": ("PathTrace", "Path trace shading"),
        }[case_id]
        node_name = required[0]

        graph_medians = []
        pass_medians = []
        per_process = []
        for proc_idx, report in enumerate(reports):
            case = next(item for item in report["cases"] if item["id"] == case_id)
            graph_frames = [{"frame": f["frame"], "value": f["graphMs"]} for f in case["frames"]]
            pass_frames = [
                {"frame": f["frame"], "value": next(n["gpuMs"] for n in f["nodes"] if n["name"] == node_name)}
                for f in case["frames"]
            ]
            graph_warmup = [{"frame": f["frame"], "value": f["graphMs"]} for f in case.get("warmup", [])]
            pass_warmup = [
                {"frame": f["frame"], "value": next(n["gpuMs"] for n in f["nodes"] if n["name"] == node_name)}
                for f in case.get("warmup", [])
            ]
            graph_diag = detect_spike_intervals(graph_frames, warmup_rows=graph_warmup)
            pass_diag = detect_spike_intervals(pass_frames, warmup_rows=pass_warmup)
            graph_medians.append(graph_diag["medianMs"])
            pass_medians.append(pass_diag["medianMs"])
            per_process.append({
                "process": proc_idx + 1,
                "runDir": run_dirs[proc_idx].name,
                "graph": graph_diag,
                "materialPass": pass_diag,
                "telemetry": telemetry_by_run[proc_idx],
            })

        graph_median = float(statistics.median(graph_medians))
        pass_median = float(statistics.median(pass_medians))
        graph_aa = float((max(graph_medians) - min(graph_medians)) / graph_median) if len(graph_medians) >= 2 else None
        pass_aa = float((max(pass_medians) - min(pass_medians)) / pass_median) if len(pass_medians) >= 2 else None
        max_aa = max(graph_aa, pass_aa) if (graph_aa is not None and pass_aa is not None) else None
        stable = bool(max_aa is not None and max_aa <= limit)

        cross_process_shifts = []
        for proc in per_process:
            g_dev = (proc["graph"]["medianMs"] - graph_median) / graph_median if graph_median > 0 else 0.0
            p_dev = (proc["materialPass"]["medianMs"] - pass_median) / pass_median if pass_median > 0 else 0.0
            if abs(g_dev) > 0.05 or abs(p_dev) > 0.05:
                cross_process_shifts.append({
                    "process": proc["process"],
                    "graphDeviationRatio": g_dev,
                    "passDeviationRatio": p_dev,
                })

        aa_info = verification["imageAA"].get(case_id, {})
        record = {
            "id": case_id,
            "caseRole": role,
            "group": spec.get("group"),
            "backend": spec.get("backend"),
            "passNode": node_name,
            "validHDR": True,
            "imageExactAA": aa_info.get("exact"),
            "imageMaxAbsDiffAA": aa_info.get("maxAbsoluteDifference"),
            "graphMedianMs": graph_median,
            "passMedianMs": pass_median,
            "graphProcessMediansMs": graph_medians,
            "passProcessMediansMs": pass_medians,
            "graphAaRelativeRange": graph_aa,
            "passAaRelativeRange": pass_aa,
            "maxAaRelativeRange": max_aa,
            "aaRelativeRangeLimit": limit,
            "stable": stable,
            "crossProcessShifts": cross_process_shifts,
            "perProcess": per_process,
        }

        if role == "nan-retest":
            nan_retest_table.append(record)
        elif stable:
            stable_table.append(record)
        else:
            unstable_table.append(record)

    stable_table.sort(key=lambda r: r["passMedianMs"])
    unstable_table.sort(key=lambda r: -(r["maxAaRelativeRange"] if r["maxAaRelativeRange"] is not None else -1.0))
    nan_retest_table.sort(key=lambda r: r["id"])
    invalid_hdr_table.sort(key=lambda r: r["id"])

    # Enforce AC4 invariant: zero overlap between stable, unstable, NaN-retest, and invalid-HDR tables.
    buckets = [
        {r["id"] for r in stable_table},
        {r["id"] for r in unstable_table},
        {r["id"] for r in nan_retest_table},
        {r["id"] for r in invalid_hdr_table},
    ]
    if sum(len(b) for b in buckets) != len(set().union(*buckets)):
        raise ValueError("Table separation invariant violated: overlapping case IDs")

    return {
        "protocol": "metallic-material-stability-v1",
        "evidence": str(output),
        "runCount": verification["runCount"],
        "assetProvenance": config.get("assetProvenance", "unspecified"),
        "aaRelativeRangeLimit": limit,
        "counts": {
            "total": len(config["cases"]),
            "stableBaseline": len(stable_table),
            "unstableObservation": len(unstable_table),
            "nanRetest": len(nan_retest_table),
            "invalidHDR": len(invalid_hdr_table),
        },
        "stableBaselineTable": stable_table,
        "unstableObservationTable": unstable_table,
        "nanRetestTable": nan_retest_table,
        "invalidHdrTable": invalid_hdr_table,
    }


def _load_color_matrix(name):
    import numpy as np
    text = (ROOT / "Source/Runtime/Render/Core/ColorSpaceMatrices.h").read_text(encoding="utf-8")
    match = re.search(r"METALLIC_COLOR_MATRIX\(" + re.escape(name) + r",([^)]*)\)", text)
    if not match:
        raise ValueError(f"Missing color matrix {name} in ColorSpaceMatrices.h")
    return np.array([float(x) for x in match.group(1).split(",")], dtype=np.float64).reshape(3, 3)


def _calibrate_white_studio_hdri(hdri_path, ev100=9.0, rotation_degrees=270.0):
    import numpy as np
    import OpenEXR
    with OpenEXR.File(str(hdri_path)) as image:
        channels = image.channels()
        env = channels["RGB" if "RGB" in channels else "RGBA"].pixels[:, :, :3].astype(np.float64, copy=True)
    if not np.isfinite(env).all() or env.min() < 0.0:
        raise ValueError(f"Expected finite non-negative EXR radiance: {hdri_path}")
    height, width, _ = env.shape
    theta = (np.arange(height) + 0.5) * (math.pi / height)
    phi = (np.arange(width) + 0.5) * (2.0 * math.pi / width) - math.pi
    sin_t = np.sin(theta)[:, None]
    domega = sin_t * (math.pi / height) * (2.0 * math.pi / width)
    rad = math.radians(rotation_degrees)
    nx, nz = -math.sin(rad), math.cos(rad)
    front_cos = np.maximum(0.0, sin_t * (nx * np.cos(phi)[None, :] + nz * np.sin(phi)[None, :]))
    e_front_rgb = (env * (front_cos * domega)[:, :, None]).sum(axis=(0, 1))
    luma_weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    e_front_luma = float(e_front_rgb @ luma_weights)
    if e_front_luma <= 0.0:
        raise ValueError(f"Non-positive frontal irradiance in HDRI: {hdri_path}")
    intensity = float((math.pi * (2.0 ** ev100)) / e_front_luma)
    return {
        "enabled": True,
        "path": Path(hdri_path).resolve().as_posix(),
        "colorSpace": "lin_rec709",
        "intensity": intensity,
        "rotationDegrees": float(rotation_degrees),
        "visible": True,
    }


def prepare_rerun(output, *, source_cases=None, reconstruct_from_repo=False,
                  case_ids=None, include_nan_retest=False, texture_size=512):
    """Prepare a targeted Cases.json for AC1 unstable reruns (+ optional AC4 NaN retest)."""
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Use a new output directory")
    if bool(source_cases) == bool(reconstruct_from_repo):
        raise ValueError("Specify exactly one of source_cases or reconstruct_from_repo")

    requested = list(case_ids) if case_ids else list(UNSTABLE_RERUN_CASE_IDS)
    if include_nan_retest:
        for cid in NAN_RETEST_CASE_IDS:
            if cid not in requested:
                requested.append(cid)

    if source_cases is not None:
        source_path = Path(source_cases).resolve()
        config = read(source_path)
        by_id = {c["id"]: c for c in config["cases"]}
        missing = [cid for cid in requested if cid not in by_id]
        if missing:
            raise ValueError(f"Requested cases missing from {source_path}: {missing}")
        output.mkdir(parents=True, exist_ok=False)
        selected = []
        referenced_assets = set()
        for cid in requested:
            spec = copy.deepcopy(by_id[cid])
            spec["caseRole"] = "nan-retest" if cid in NAN_RETEST_CASE_IDS else "unstable-rerun"
            src_graph = source_path.parent / spec["graph"]
            shutil.copy2(src_graph, output / spec["graph"])
            if spec.get("scene"):
                referenced_assets.add(str(Path(spec["scene"]).resolve()))
                sidecar = Path(spec["scene"]).with_suffix(".metallic_scene.json")
                if sidecar.exists():
                    referenced_assets.add(str(sidecar.resolve()))
            selected.append(spec)
        # Preserve original declared assetFiles so hashes cover all referenced scene assets.
        for asset in config.get("assetFiles", []):
            if Path(asset).exists():
                referenced_assets.add(str(Path(asset).resolve()))
        out_config = {
            **config,
            "cases": selected,
            "assetFiles": sorted(referenced_assets),
            "assetProvenance": "original-cases-json",
            "sourceCasesPath": str(source_path),
        }
        save(output / "Cases.json", out_config)
        return out_config

    # Reconstruct exact geometry, variants, textures, camera, and WhiteStudio02 lighting from repo sources.
    import numpy as np
    from PIL import Image

    prep_path = ROOT / "Tools/MaterialValidation/PreparePainter.py"
    spec_loader = importlib.util.spec_from_file_location("metallic_prepare_painter", prep_path)
    prep = importlib.util.module_from_spec(spec_loader)
    spec_loader.loader.exec_module(prep)

    hdri_path = ROOT / "Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr"
    if not hdri_path.is_file():
        raise FileNotFoundError(f"Missing WhiteStudio02 HDRI: {hdri_path}")
    openpbr_def = ROOT / "Asset/Materials/OpenPBR.materialdef"
    template = read(ROOT / "Pipelines/Samples/lookdev_vbuffer.metallic_graph.json")
    environment = _calibrate_white_studio_hdri(hdri_path, ev100=9.0, rotation_degrees=270.0)
    ap1_to_709 = _load_color_matrix("kXYZToRec709") @ _load_color_matrix("kD60ToD65") @ _load_color_matrix("kAP1ToXYZ")

    def color_rec709(rgb):
        return (ap1_to_709 @ np.asarray(rgb, dtype=np.float64)).tolist() + [0.0]

    def sample_expr(slot, component=None):
        expr = {"op": "textureSample", "texture": slot, "footprint": "RayCone", "args": [{"op": "uv"}, 0]}
        return {"op": "swizzle", "components": component * 4, "args": [expr]} if component else expr

    catalog = {name: (variants, maps, purpose) for name, variants, maps, purpose in prep.cases() + list(prep.sweeps())}

    import tempfile

    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(openpbr_def, output / "OpenPBR.materialdef")
    with tempfile.TemporaryDirectory() as raw_tmp:
        raw_textures_dir = Path(raw_tmp)
        prep.patterns(raw_textures_dir, texture_size)

        def load_raw_png_float(filename):
            img = Image.open(raw_textures_dir / filename)
            raw = np.asarray(img)
            denom = 65535.0 if raw.dtype in (np.uint16, np.int32) or img.mode.startswith("I") else 255.0
            return raw.astype(np.float32) / denom

        def write_rgba8_png(path, data):
            encoded = np.rint(np.clip(data, 0.0, 1.0) * 255.0).astype(np.uint8)
            Image.fromarray(encoded).save(path)

        specs = []
        assets = {hdri_path.resolve(), (output / "OpenPBR.materialdef").resolve()}

        for cid in requested:
            parts = cid.rsplit("-", 2)
            if len(parts) != 3:
                raise ValueError(f"Unsupported rerun case ID format (expected <Case>-<mode>-<backend>): {cid}")
            case_name, mode, backend = parts
            if case_name not in catalog or mode not in ("uniform", "textured") or backend not in ("Deferred", "PT"):
                raise ValueError(f"Unknown rerun case specification: {cid}")
            variants, maps, _purpose = catalog[case_name]
            if mode == "textured" and not maps:
                raise ValueError(f"Case {case_name} does not define textured overrides")

            scene_dir = output / case_name / mode
            scene_dir.mkdir(parents=True, exist_ok=True)
            columns = 5 if case_name.startswith("S") else len(variants)
            mesh_dir = Path(raw_tmp) / f"mesh_{case_name}_{mode}"
            prep.write_mesh(mesh_dir, variants, columns)
            model = read(mesh_dir / "GeometryOnly.gltf")

            overrides = []
            binding = f"{case_name}/{mode}"
            for index, var in enumerate(variants):
                p = var["parameters"]
                name = var["id"]
                resources = {}
                outputs = {"baseColor": color_rec709(p["base_color"])}
                params = {
                    "baseColor": [1.0, 1.0, 1.0],
                    "metalness": p["base_metalness"],
                    "roughness": p["specular_roughness"],
                    "ior": p["specular_ior"],
                    "specularWeight": p["specular_weight"],
                    "transmission": p["transmission_weight"],
                    "occlusionStrength": 0.0,
                    "emission": [1.0, 1.0, 1.0] if p["emission_luminance"] > 0 else [0.0, 0.0, 0.0],
                }
                flags = {
                    "alphaMode": "mask" if case_name == "M08_MaskedCard" else "opaque",
                    "doubleSided": case_name == "M08_MaskedCard",
                }
                for key, target in (("coat_weight", "coatWeight"), ("coat_roughness", "coatRoughness"),
                                    ("coat_ior", "coatIOR"), ("fuzz_weight", "fuzzWeight"),
                                    ("fuzz_roughness", "fuzzRoughness"),
                                    ("specular_roughness_anisotropy", "specularAnisotropy")):
                    if key in p:
                        outputs[target] = p[key]
                if "fuzz_color" in p:
                    outputs["fuzzColor"] = color_rec709(p["fuzz_color"])
                if p["transmission_weight"] > 0 or "transmission_color" in p:
                    params.update(thickness=var.get("thicknessMeters", 0.01),
                                  attenuationDistance=p.get("transmission_depth", 0.01))
                    outputs["attenuationColor"] = color_rec709(p.get("transmission_color", [1.0, 1.0, 1.0]))
                scale = p["emission_luminance"] / 1000.0
                outputs["emissive"] = color_rec709(np.asarray(p.get("emission_color", [0.0, 0.0, 0.0])) * scale)

                if mode == "textured":
                    if "geometry_opacity" in maps:
                        op_rgb = load_raw_png_float(maps["geometry_opacity"] + ".png")
                        rgba = np.ones((op_rgb.shape[0], op_rgb.shape[1], 4), dtype=np.float32)
                        rgba[:, :, 3] = op_rgb[:, :, 0] if op_rgb.ndim == 3 else op_rgb
                        tex_path = scene_dir / f"{name}_Coverage.png"
                        write_rgba8_png(tex_path, rgba)
                        resources["baseColorTexture"] = {"uri": f"asset://{binding}/{tex_path.name}", "colorSpace": "lin_rec709"}
                        assets.add(tex_path.resolve())
                    if "diagnostic_normal" in maps:
                        norm_rgb = load_raw_png_float(maps["diagnostic_normal"] + ".png")
                        tex_path = scene_dir / f"{name}_Normal.png"
                        write_rgba8_png(tex_path, norm_rgb[:, :, :3])
                        resources["normalTexture"] = {"uri": f"asset://{binding}/{tex_path.name}"}
                        assets.add(tex_path.resolve())
                    if "transmission_color" in maps:
                        tint_rgb = load_raw_png_float(maps["transmission_color"] + ".png")
                        tex_path = scene_dir / f"{name}_Absorption.png"
                        write_rgba8_png(tex_path, tint_rgb[:, :, :3])
                        resources["emissiveTexture"] = {"uri": f"asset://{binding}/{tex_path.name}", "colorSpace": "acescg"}
                        outputs["attenuationColor"] = sample_expr("emissive")
                        assets.add(tex_path.resolve())
                    if "diagnostic_tangent" in maps:
                        tan_rgb = load_raw_png_float(maps["diagnostic_tangent"] + ".png")
                        tex_path = scene_dir / f"{name}_Tangent.png"
                        write_rgba8_png(tex_path, tan_rgb[:, :, :3])
                        resources["occlusionTexture"] = {"uri": f"asset://{binding}/{tex_path.name}"}
                        outputs["anisotropyTangent"] = sample_expr("occlusion")
                        assets.add(tex_path.resolve())

                mat_asset = {
                    "type": "Metallic.MaterialInstance",
                    "version": 1,
                    "definitionVersion": 1,
                    "definition": "asset://OpenPBR.materialdef",
                    "parent": None,
                    "parameters": params,
                    "resources": resources,
                    "features": flags,
                }
                mat_path = scene_dir / f"{name}.material"
                save(mat_path, mat_asset)
                assets.add(mat_path.resolve())
                overrides.append({
                    "sourceId": "main",
                    "materialIndex": index,
                    "sourceName": name,
                    "materialAsset": {"uri": f"asset://{binding}/{name}.material", "root": str(output.resolve().as_posix())},
                    "properties": {"valueProgram": json.dumps({"version": 2, "nodes": {}, "outputs": outputs}, separators=(",", ":"))},
                })

            scene_path = scene_dir / "Scene.gltf"
            save(scene_path, model)
            sidecar_path = scene_path.with_suffix(".metallic_scene.json")
            save(sidecar_path, {
                "version": 3,
                "source": "Scene.gltf",
                "sceneIndex": 0,
                "nodes": [],
                "materials": overrides,
                "world": {
                    "environment": environment,
                    "lighting": {
                        "exposureEV100": 9.0,
                        "autoExposure": {"enabled": False, "compensation": 0.0},
                        "lights": [],
                    },
                },
            })
            assets.update({scene_path.resolve(), sidecar_path.resolve()})

            rows_grid = math.ceil(len(variants) / columns)
            size = max((columns - 1) * 0.14 + 0.1, (rows_grid - 1) * 0.14 + 0.1)
            distance = size * 0.5 / math.tan(math.radians(25.0)) * 1.3
            camera = {
                "eye": [0.0, size * 0.20, distance],
                "center": [0.0, 0.0, 0.0],
                "up": [0.0, 1.0, 0.0],
                "fovDegrees": 50.0,
                "projection": "perspective",
                "znear": 0.001,
                "zfar": 100.0,
            }

            graph = copy.deepcopy(template)
            keep_nodes = {"Deferred", "VBuffer"} if backend == "Deferred" else {"Reference"}
            graph["name"] = f"White Studio / {case_name} / {mode} / {backend}"
            graph["nodes"] = [n for n in graph["nodes"] if n["name"] in keep_nodes]
            graph["edges"] = [e for e in graph["edges"] if e["src"].split(".")[0] in keep_nodes and e["dst"].split(".")[0] in keep_nodes]
            for node in graph["nodes"]:
                props = node["properties"]
                if "path" in props:
                    props["path"] = scene_path.as_posix()
                if "camera" in props:
                    props["camera"] = camera
                if node["name"] == "Deferred":
                    props.update(samples=64, materialBinning=True, halfPrecision=True,
                                 exportUpscalerGuides=False, stochasticTextureFiltering=False,
                                 debugDisableShadows=False, debugDisableTransmission=False, debugView="final")
                if node["name"] == "Reference":
                    props.update(samples=4, maxDepth=12, accumulate=True, outputLinear=True)
            target = "Deferred.color" if backend == "Deferred" else "Reference.color"
            graph["outputs"] = [target]
            graph_name = f"{cid}.json"
            save(output / graph_name, graph)
            specs.append({
                "id": cid,
                "graph": graph_name,
                "scene": scene_path.as_posix(),
                "output": target,
                "width": 512,
                "height": 512,
                "requiredTiming": [target.split(".")[0], None],
                "group": "Surface",
                "backend": backend,
                "expectedAsyncComputeBranches": 1 if backend == "Deferred" else 0,
                "caseRole": "nan-retest" if cid in NAN_RETEST_CASE_IDS else "unstable-rerun",
            })

    out_config = {
        "version": 2,
        "frames": 97,
        "warmupFrames": 32,
        "timingFrames": 64,
        "aaRelativeRangeLimit": 0.10,
        "assetProvenance": "reconstructed-from-PreparePainter-and-WhiteStudio02-exr",
        "cases": specs,
        "assetFiles": sorted(str(p) for p in assets),
    }
    save(output / "Cases.json", out_config)
    return out_config


def parse_pipeline_executables(directory=None, log_text=None):
    """Parse driver pipeline executable statistics keyed by input_spirv_fnv1a64."""
    by_spirv = {}
    if directory is not None and Path(directory).is_dir():
        for manifest_path in sorted(Path(directory).rglob("manifest.json")):
            data = read(manifest_path)
            if data.get("status") != "queried" or not data.get("executables"):
                continue
            spirv_hash = int(data["input_spirv_fnv1a64"])
            exe_entry = data["executables"][0]
            stats_map = {stat["name"]: stat.get("value") for stat in exe_entry.get("statistics", [])}
            record = {
                "source": "pipeline-executable-manifest",
                "manifest": str(manifest_path),
                "shader": data.get("shader"),
                "entryPoint": data.get("entry_point"),
                "inputSpirvFnv1a64": spirv_hash,
                "deviceSpirvFnv1a64": int(data.get("device_spirv_fnv1a64", 0)),
                "executable": exe_entry.get("name"),
                "subgroupSize": exe_entry.get("subgroup_size"),
                "registerCount": stats_map.get("Register Count"),
                "binarySizeBytes": stats_map.get("Binary Size"),
                "sharedMemoryBytes": stats_map.get("Shared Memory Size"),
                "localMemoryBytes": stats_map.get("Local Memory Size"),
                "statistics": exe_entry.get("statistics", []),
            }
            by_spirv[spirv_hash] = record

    if log_text:
        bindings = {}
        grouped = {}
        for line in log_text.splitlines():
            bind = _PIPELINE_BIND_RE.search(line)
            if bind:
                cache_key, in_hash, dev_hash, shader, entry = bind.groups()
                bindings[cache_key] = {
                    "inputSpirvFnv1a64": int(in_hash),
                    "deviceSpirvFnv1a64": int(dev_hash),
                    "shader": shader,
                    "entryPoint": entry,
                }
                continue
            stat = _PIPELINE_STAT_RE.search(line)
            if stat and stat.group(2) in bindings:
                entry, cache_key, exe_name, subgroup, stat_name, stat_val, stat_desc = stat.groups()
                info = bindings[cache_key]
                key = info["inputSpirvFnv1a64"]
                bucket = grouped.setdefault(key, {
                    "source": "pipeline-statistics-log",
                    "shader": info["shader"],
                    "entryPoint": entry,
                    "inputSpirvFnv1a64": key,
                    "deviceSpirvFnv1a64": info["deviceSpirvFnv1a64"],
                    "executable": exe_name,
                    "subgroupSize": int(subgroup),
                    "statistics": [],
                })
                parsed_val = stat_val
                if re.fullmatch(r"-?\d+", stat_val):
                    parsed_val = int(stat_val)
                elif stat_val in ("true", "false"):
                    parsed_val = (stat_val == "true")
                else:
                    try:
                        parsed_val = float(stat_val)
                    except ValueError:
                        pass
                bucket["statistics"].append({"name": stat_name, "value": parsed_val, "description": stat_desc})
                if stat_name == "Register Count":
                    bucket["registerCount"] = parsed_val
                elif stat_name == "Binary Size":
                    bucket["binarySizeBytes"] = parsed_val
                elif stat_name == "Shared Memory Size":
                    bucket["sharedMemoryBytes"] = parsed_val
                elif stat_name == "Local Memory Size":
                    bucket["localMemoryBytes"] = parsed_val
        for spirv_hash, record in grouped.items():
            by_spirv.setdefault(spirv_hash, record)

    return by_spirv


def summarize_scale_sweep(output, *, threshold=0.10):
    """Verify and summarize a multi-process program scale sweep package (AC2)."""
    output = Path(output).resolve()
    manifest = read(output / "Manifest.json")
    actual = {str(p.relative_to(output)).replace("\\", "/"): digest(p)
              for p in output.rglob("*") if p.is_file() and p.name != "Manifest.json"}
    if manifest != actual:
        raise ValueError("Scale sweep evidence file set or hash changed")

    processes = read(output / "Process.json")
    run_count = processes["runCount"]
    if type(run_count) is not int or not 1 <= run_count <= 10:
        raise ValueError("Invalid scale sweep runCount")
    if processes["exitCodes"] != [0] * run_count:
        raise ValueError("Scale sweep timing processes did not all succeed")
    if processes.get("diagnosticExitCode") != 0:
        raise ValueError("Scale sweep diagnostic pipeline-statistics process did not succeed")

    timing_reports = [read(output / f"run-{i}/MaterialProgramScaleSweep.json") for i in range(run_count)]
    diag_report = read(output / "diagnostics/MaterialProgramScaleSweep.json")
    for report in [*timing_reports, diag_report]:
        if report.get("protocol") != "metallic-material-program-scale-v1" or report.get("status") != "passed":
            raise ValueError("Incomplete or failed scale sweep report")
        if report.get("validation"):
            raise ValueError("Validation must be disabled during scale sweep")

    if any(r.get("pipelineStatisticsRequested") for r in timing_reports):
        raise ValueError("Timing runs must not enable pipeline executable statistics")
    if not diag_report.get("pipelineStatisticsRequested"):
        raise ValueError("Diagnostic run did not enable pipeline executable statistics")

    diag_stdout = (output / "diagnostics/stdout.log").read_text(encoding="utf-8", errors="replace") if (output / "diagnostics/stdout.log").is_file() else None
    executables = parse_pipeline_executables(output / "diagnostics/executables", log_text=diag_stdout)

    cells_by_run = [{c["id"]: c for c in r["cells"]} for r in timing_reports]
    diag_cells = {c["id"]: c for c in diag_report["cells"]}
    expected_ids = [c["id"] for c in timing_reports[0]["cells"]]
    if any(list(m.keys()) != expected_ids for m in cells_by_run) or set(diag_cells) != set(expected_ids):
        raise ValueError("Scale sweep cell inventory drifted between processes")

    def attach_exec(variant_info):
        if not variant_info:
            return None
        spirv_hash = int(variant_info["inputSpirvFnv1a64"])
        matched = executables.get(spirv_hash)
        return {
            **variant_info,
            "driverExecutableMatched": matched is not None,
            "registerCount": matched.get("registerCount") if matched else None,
            "binarySizeBytes": matched.get("binarySizeBytes") if matched else None,
            "sharedMemoryBytes": matched.get("sharedMemoryBytes") if matched else None,
            "localMemoryBytes": matched.get("localMemoryBytes") if matched else None,
            "subgroupSize": matched.get("subgroupSize") if matched else None,
        }

    measured_cells = []
    rejected_cells = []
    for cell_id in expected_ids:
        rows = [m[cell_id] for m in cells_by_run]
        ref = rows[0]
        req_p = int(ref["requestedPrograms"])
        req_i = int(ref["requestedInstances"])
        budget = int(ref["budgetLimit"])

        if req_p > budget:
            for row in [*rows, diag_cells[cell_id]]:
                if row.get("status") != "rejected_over_budget" or not row.get("renderRejected"):
                    raise ValueError(f"Over-budget cell {cell_id} was not strictly rejected")
                if not row.get("diagnostic") or str(budget) not in row["diagnostic"]:
                    raise ValueError(f"Over-budget cell {cell_id} missing explicit budget diagnostic")
                if row.get("deferred") is not None or row.get("pathTrace") is not None:
                    raise ValueError(f"Over-budget cell {cell_id} must not report fabricated GPU timings")
            rejected_cells.append({
                "id": cell_id,
                "requestedPrograms": req_p,
                "requestedInstances": req_i,
                "budgetLimit": budget,
                "status": "rejected_over_budget",
                "diagnostic": ref["diagnostic"],
                "renderResult": ref.get("renderResult"),
                "frontendBuildMedianMs": float(statistics.median(r["frontendBuildMs"] for r in rows)),
            })
            continue

        for row in rows:
            if row.get("status") != "measured" or int(row["compiledPrograms"]) != req_p:
                raise ValueError(f"Unexpected status/programCount in cell {cell_id}")

        def agg_pass(key):
            if ref.get(key) is None:
                return None
            graph_meds = [float(r[key]["graphMedianMs"]) for r in rows]
            pass_meds = [float(r[key]["materialPassMedianMs"]) for r in rows]
            g_med = float(statistics.median(graph_meds))
            p_med = float(statistics.median(pass_meds))
            g_aa = float((max(graph_meds) - min(graph_meds)) / g_med) if len(graph_meds) >= 2 else None
            p_aa = float((max(pass_meds) - min(pass_meds)) / p_med) if len(pass_meds) >= 2 else None
            section_keys = sorted(ref[key].get("sectionMediansMs", {}).keys())
            sec_meds = {
                s: float(statistics.median(float(r[key]["sectionMediansMs"][s]) for r in rows if s in r[key].get("sectionMediansMs", {})))
                for s in section_keys
            }
            return {
                "graphMedianMs": g_med,
                "materialPassMedianMs": p_med,
                "graphProcessMediansMs": graph_meds,
                "materialPassProcessMediansMs": pass_meds,
                "graphAaRelativeRange": g_aa,
                "passAaRelativeRange": p_aa,
                "stable": bool(g_aa is not None and p_aa is not None and max(g_aa, p_aa) <= threshold),
                "sectionMediansMs": sec_meds,
                "firstFrameWallMedianMs": float(statistics.median(float(r[key]["firstFrameWallMs"]) for r in rows)),
            }

        diag_compiler = diag_cells[cell_id]["compiler"]
        compiler_summary = {
            "programSetKey": diag_compiler["programSetKey"],
            "generatedSlangBytes": diag_compiler["generatedSlangBytes"],
            "deferredClass3": attach_exec(diag_compiler.get("deferredClass3")),
            "deferredClass4": attach_exec(diag_compiler.get("deferredClass4")),
            "pathTrace": attach_exec(diag_compiler.get("pathTrace")),
        }

        measured_cells.append({
            "id": cell_id,
            "requestedPrograms": req_p,
            "requestedInstances": req_i,
            "compiledPrograms": int(ref["compiledPrograms"]),
            "materialInstanceCount": int(ref["materialInstanceCount"]),
            "materialValueBufferBytes": int(ref["materialValueBufferBytes"]),
            "renderedMeshInstanceCount": int(ref["renderedMeshInstanceCount"]),
            "activeScreenPrograms": int(ref["activeScreenPrograms"]),
            "budgetLimit": budget,
            "status": "measured",
            "frontendBuildMedianMs": float(statistics.median(float(r["frontendBuildMs"]) for r in rows)),
            "compiler": compiler_summary,
            "deferred": agg_pass("deferred"),
            "pathTrace": agg_pass("pathTrace"),
        })

    return {
        "protocol": "metallic-material-program-scale-summary-v1",
        "verified": True,
        "runCount": run_count,
        "budgetLimit": timing_reports[0]["budgetLimit"],
        "measuredCells": measured_cells,
        "rejectedOverBudgetCells": rejected_cells,
        "driverExecutableCount": len(executables),
    }


def run_scale_sweep(args):
    exe, output = args.exe.resolve(), args.output.resolve()
    if output.exists():
        raise ValueError("Use a new output directory")
    cache = exe.parent.parent / "CMakeCache.txt"
    build_type = detect_build_type(cache)
    if (ROOT / "build/shader-experiment.lock").exists():
        raise ValueError("Shader experiment lock exists; do not overlap GPU experiments")
    lock = ROOT / "build/material-phase0.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        output.mkdir(parents=True)
        env_hdr = ROOT / "Asset/LookDev/OpenPBRDefault/san_giuseppe_bridge_split.hdr"
        def _git(*gargs):
            return subprocess.check_output(["git", *gargs], cwd=ROOT, text=True, encoding="utf-8").strip()
        before = {
            "commit": _git("rev-parse", "HEAD"),
            "status": _git("status", "--short", "--ignore-submodules=all"),
            "statusScope": "Superproject only; submodule worktrees are not inspected",
            "platform": platform.platform(),
            "python": sys.version,
            "exe": str(exe),
            "buildType": build_type,
            "binaries": {str(p): digest(p) for p in [exe, *sorted(exe.parent.glob("*.dll"))]},
            "workload": {str(env_hdr.relative_to(ROOT)).replace("\\", "/"): digest(env_hdr)} if env_hdr.is_file() else {},
        }
        save(output / "Identity.json", before)
        shutil.copy2(cache, output / "CMakeCache.txt")
        shutil.copy2(__file__, output / "MaterialBaseline.py")
        shutil.copy2(ROOT / "tests/rhi/MaterialBaselineTests.cpp", output / "MaterialBaselineTests.cpp")
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version,pstate,temperature.gpu", "--format=csv"], text=True)
        (output / "GPU.csv").write_text(gpu, encoding="utf-8")
        (output / "GPUProcesses.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True), encoding="utf-8")

        base_config = {
            "programCounts": [int(x) for x in args.programs.split(",")],
            "instanceCounts": [int(x) for x in args.instances.split(",")],
            "width": args.width,
            "height": args.height,
            "warmupFrames": args.warmup,
            "timingFrames": args.timing,
            "deferredSamples": args.deferred_samples,
            "materialBinning": not args.no_binning,
            "measureColdSlangCompile": True,
            "measurePathTrace": not args.no_pt,
        }
        save(output / "ScaleSweepConfig.json", base_config)
        base_env = {k: v for k, v in os.environ.items() if not k.startswith("METALLIC_")}
        base_env.update(
            METALLIC_NSIGHT_GRAPHICS_CAPTURE="0",
            METALLIC_SHADER_CAPTURE_SYMBOLS="0",
            METALLIC_VK_PIPELINE_STATISTICS="0",
            METALLIC_MATERIAL_SCALE_SWEEP_CONFIG=str(output / "ScaleSweepConfig.json"),
        )
        if base_env.get("VK_INSTANCE_LAYERS"):
            raise ValueError("Remove injected VK_INSTANCE_LAYERS for scale sweep timing")

        processes = {"runCount": args.runs, "exitCodes": [], "commands": [], "diagnosticExitCode": None}
        for index in range(args.runs):
            destination = output / f"run-{index}"
            destination.mkdir()
            command = [str(exe), "--gtest_filter=*material_program_scale_benchmark*", "--rhi-no-validation",
                       "--rhi-no-html-report", "--output-dir", str(destination),
                       f"--gtest_output=xml:{destination / 'Tests.xml'}"]
            processes["commands"].append(command)
            print(f"Capturing scale sweep timing process {index + 1}/{args.runs}: {destination}", flush=True)
            with (destination / "stdout.log").open("wb") as stdout, (destination / "stderr.log").open("wb") as stderr:
                completed = subprocess.run(command, cwd=ROOT, env=base_env, stdout=stdout, stderr=stderr, timeout=args.timeout)
            processes["exitCodes"].append(completed.returncode)
            save(output / "Process.json", processes)
            tests = ET.parse(destination / "Tests.xml").getroot()
            if completed.returncode or tests.get("tests") != "1" or tests.get("failures") != "0" or tests.findall(".//skipped"):
                raise ValueError(f"Scale sweep timing process failed or skipped: {destination}")

        # Separate diagnostic process for VK_KHR_pipeline_executable_properties (registers, binary size, shared memory).
        diag_dir = output / "diagnostics"
        exec_dir = diag_dir / "executables"
        exec_dir.mkdir(parents=True)
        diag_env = {
            **base_env,
            "METALLIC_VK_PIPELINE_STATISTICS": "1",
            "METALLIC_VK_PIPELINE_EXECUTABLE_DIRECTORY": str(exec_dir),
        }
        diag_cmd = [str(exe), "--gtest_filter=*material_program_scale_benchmark*", "--rhi-no-validation",
                    "--rhi-no-html-report", "--output-dir", str(diag_dir),
                    f"--gtest_output=xml:{diag_dir / 'Tests.xml'}"]
        print(f"Capturing scale sweep diagnostic pipeline statistics: {diag_dir}", flush=True)
        with (diag_dir / "stdout.log").open("wb") as stdout, (diag_dir / "stderr.log").open("wb") as stderr:
            completed = subprocess.run(diag_cmd, cwd=ROOT, env=diag_env, stdout=stdout, stderr=stderr, timeout=args.timeout)
        processes["diagnosticCommand"] = diag_cmd
        processes["diagnosticExitCode"] = completed.returncode
        save(output / "Process.json", processes)
        diag_tests = ET.parse(diag_dir / "Tests.xml").getroot()
        if completed.returncode or diag_tests.get("tests") != "1" or diag_tests.get("failures") != "0" or diag_tests.findall(".//skipped"):
            raise ValueError(f"Scale sweep diagnostic process failed or skipped: {diag_dir}")

        seal(output)
        summary = summarize_scale_sweep(output)
        save(output / "ScaleSweepSummary.json", summary)
        seal(output)
        print(json.dumps(summary, indent=2))
    finally:
        lock.unlink()


def _read_tsv_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError(f"Empty or malformed Nsight TSV export: {path}")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError(f"Ragged Nsight TSV export: {path}")
    return rows


def _reconstruct_flattened_events(raw_names):
    if not any(name.startswith(" ") for name in raw_names):
        return list(raw_names)
    stack = []
    flattened = []
    for name in raw_names:
        spaces = len(name) - len(name.lstrip(" "))
        if spaces % 8 != 0:
            raise ValueError(f"Unexpected Nsight event indentation ({spaces} spaces): {name!r}")
        depth = spaces // 8
        if depth > len(stack):
            raise ValueError(f"Invalid Nsight event nesting depth {depth} > {len(stack)}: {name!r}")
        stack = stack[:depth] + [name[spaces:]]
        flattened.append("/".join(stack))
    return flattened


def _classify_nsight_metric(name):
    lower = name.lower()
    if any(tok in lower for tok in _STALL_METRIC_TOKENS):
        return "stall"
    if any(tok in lower for tok in _OCCUPANCY_METRIC_TOKENS):
        return "occupancy"
    if any(tok in lower for tok in _THROUGHPUT_METRIC_TOKENS):
        return "throughput"
    return "other"


def parse_nsight_gputrace_export(export_dir, *, pass_tokens=None):
    """Parse Nsight Graphics --auto-export TSV tables (D3DPERF_EVENTS / GPUTRACE_REGIMES / REPRO_INFO)."""
    export_dir = Path(export_dir).resolve()
    events_path = export_dir / "D3DPERF_EVENTS.xls"
    regimes_path = export_dir / "GPUTRACE_REGIMES.xls"
    repro_path = export_dir / "REPRO_INFO.xls"
    if not events_path.is_file() or not regimes_path.is_file():
        raise FileNotFoundError(f"Missing D3DPERF_EVENTS.xls or GPUTRACE_REGIMES.xls in {export_dir}")

    events = _read_tsv_table(events_path)
    regimes = _read_tsv_table(regimes_path)
    if regimes[0][0] != "flattened_event_name" or events[0][0] != "event_text":
        raise ValueError("Unrecognized Nsight auto-export header schema")

    flattened_events = _reconstruct_flattened_events([row[0] for row in events[1:]])
    regime_events = [row[0] for row in regimes[1:]]
    if flattened_events != regime_events:
        raise ValueError("D3DPERF_EVENTS.xls and GPUTRACE_REGIMES.xls row alignment mismatch")

    repro = {}
    if repro_path.is_file():
        with repro_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.reader(stream, delimiter="\t"):
                if len(row) >= 2 and row[0].strip():
                    repro[row[0].strip()] = row[1].strip()

    tokens = tuple(pass_tokens) if pass_tokens else MATERIAL_PASS_MARKER_TOKENS
    metric_headers = regimes[0][1:]
    matched_ranges = []
    for idx, full_name in enumerate(flattened_events, start=1):
        leaf = full_name.rsplit("/", 1)[-1]
        if not any(tok.lower() in full_name.lower() for tok in tokens):
            continue
        duration_cols = []
        for raw_val in events[idx][1:]:
            try:
                val = float(raw_val)
            except ValueError:
                continue
            if math.isfinite(val) and val >= 0.0:
                duration_cols.append(val)

        all_metrics = []
        categorized = {"stall": [], "occupancy": [], "throughput": [], "other": []}
        for col_offset, header in enumerate(metric_headers, start=1):
            raw_cell = regimes[idx][col_offset].strip()
            if not raw_cell:
                continue
            try:
                val = float(raw_cell)
            except ValueError:
                continue
            if not math.isfinite(val):
                continue
            entry = {"name": header, "column": col_offset + 1, "value": val}
            all_metrics.append(entry)
            categorized[_classify_nsight_metric(header)].append(entry)

        matched_ranges.append({
            "row": idx + 1,
            "marker": full_name,
            "leafName": leaf,
            "depth": full_name.count("/"),
            "durationMsColumns": duration_cols,
            "stallMetrics": categorized["stall"],
            "occupancyMetrics": categorized["occupancy"],
            "throughputMetrics": categorized["throughput"],
            "otherMetrics": categorized["other"],
            "metricCount": len(all_metrics),
        })

    # Discover any additional exported tables (e.g., shader profiler / top-down / warp stalls).
    extra_exports = []
    for item in sorted(export_dir.iterdir()):
        if not item.is_file() or item.name in ("D3DPERF_EVENTS.xls", "GPUTRACE_REGIMES.xls", "REPRO_INFO.xls"):
            continue
        extra_exports.append({
            "name": item.name,
            "bytes": item.stat().st_size,
            "sha256": digest(item),
        })

    return {
        "protocol": "metallic-material-nsight-counters-v1",
        "measurementKind": "diagnostic",
        "performanceEligible": False,
        "exportDirectory": str(export_dir),
        "reproInfo": repro,
        "availableMetricColumns": metric_headers,
        "totalEvents": len(flattened_events),
        "matchedRangeCount": len(matched_ranges),
        "passBreakdown": matched_ranges,
        "extraExportFiles": extra_exports,
        "notes": [
            "Nested marker durations are hierarchical GPU spans and must not be summed.",
            "Duplicate export columns are preserved with 1-based column indices without choosing or folding.",
            "Single-frame Nsight GPU Trace captures are diagnostic hardware-counter attributions, never normal A/A timing baselines.",
        ],
    }


def run_nsight_trace(args):
    """Capture a staged Nsight Graphics GPU Trace with hardware counters for one baseline case (AC3)."""
    exe, output = args.exe.resolve(), args.output.resolve()
    if output.exists():
        raise ValueError("Use a new output directory")
    cache = exe.parent.parent / "CMakeCache.txt"
    build_type = detect_build_type(cache)

    source_cases_path = args.cases.resolve() if args.cases else (FIXTURES / "Cases.json")
    source_config = read(source_cases_path)
    spec = next((c for c in source_config["cases"] if c["id"] == args.case_id), None)
    if spec is None:
        raise ValueError(f"Case ID {args.case_id!r} not found in {source_cases_path}")
    warmup = int(source_config.get("warmupFrames", 32))
    if not (0 < args.trace_frame < warmup):
        raise ValueError(f"--trace-frame must satisfy 0 < trace_frame < warmupFrames ({warmup})")

    output.mkdir(parents=True, exist_ok=False)
    trace_fixtures = output / "fixtures"
    trace_fixtures.mkdir()
    src_graph = source_cases_path.parent / spec["graph"]
    dst_graph = trace_fixtures / spec["graph"]
    dst_graph.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_graph, dst_graph)
    trace_config = {
        **source_config,
        "cases": [spec],
        "nsightTraceFrame": args.trace_frame,
    }
    trace_cases_path = trace_fixtures / "Cases.json"
    save(trace_cases_path, trace_config)

    staging_mod_path = Path(__file__).with_name("NsightCaptureStaging.py")
    staging_spec = importlib.util.spec_from_file_location("metallic_nsight_staging", staging_mod_path)
    staging = importlib.util.module_from_spec(staging_spec)
    staging_spec.loader.exec_module(staging)

    app_dir = output / "app"
    app_dir.mkdir()
    capture_root = output / "nsight"
    extra_args = list(args.ngfx_arg or ())
    if args.shader_profiler:
        extra_args.append("--real-time-shader-profiler")

    app_dir_arg = f'"{app_dir}"' if " " in str(app_dir) else str(app_dir)
    target_args = (
        f"--gtest_filter=*material_phase0_baseline* --rhi-no-validation "
        f"--rhi-no-html-report --output-dir {app_dir_arg}"
    )
    capture_result = staging.execute_capture(
        source_exe=exe,
        output_dir=capture_root,
        activity="GPU Trace Profiler",
        workload_profile="rhi-test",
        ngfx_path=args.ngfx,
        nsight_root=args.nsight_root,
        stage=not args.no_stage,
        working_dir=ROOT,
        repo_root=ROOT,
        target_args=target_args,
        env_overrides={
            "METALLIC_MATERIAL_BASELINE_CASES": str(trace_cases_path),
            "METALLIC_VK_PIPELINE_STATISTICS": "0",
            "METALLIC_NSIGHT_GRAPHICS_CAPTURE": "0",
            "METALLIC_SHADER_CAPTURE_SYMBOLS": "0",
        },
        architecture=args.architecture,
        metric_set_name=args.metric_set_name,
        start_with_ngfx_sdk=True,
        stop_with_ngfx_sdk=True,
        max_duration_ms=args.max_duration_ms,
        set_gpu_clocks=args.clocks,
        auto_export=True,
        trace_timeout=args.trace_timeout,
        extra_ngfx_args=extra_args,
        timeout_seconds=float(args.timeout),
    )

    baseline_report_path = app_dir / "MaterialBaseline.json"
    if not baseline_report_path.is_file():
        raise ValueError(f"Missing MaterialBaseline.json from Nsight trace capture: {baseline_report_path}")
    baseline_report = read(baseline_report_path)
    if (baseline_report.get("status") != "passed" or baseline_report.get("validation")
            or baseline_report.get("performanceEligible") is not False
            or not baseline_report.get("diagnostic")
            or baseline_report.get("shaderDebugMode") != "capture"
            or baseline_report.get("shaderOptimization") != "O1"):
        raise ValueError("Nsight trace MaterialBaseline.json failed diagnostic receipt checks")
    if len(baseline_report.get("cases", [])) != 1:
        raise ValueError("Nsight trace must record exactly one case")
    trace_case = baseline_report["cases"][0]
    sdk_trace = trace_case.get("sdkTrace", {})
    if not sdk_trace.get("complete") or sdk_trace.get("frame") != args.trace_frame or sdk_trace.get("frames") != 1:
        raise ValueError(f"Incomplete sdkTrace receipt in MaterialBaseline.json: {sdk_trace}")

    regime_tables = sorted((capture_root / "capture").rglob("GPUTRACE_REGIMES.xls"))
    if len(regime_tables) != 1:
        raise ValueError(f"Expected exactly 1 Nsight --auto-export GPUTRACE_REGIMES.xls under {capture_root / 'capture'}, found {len(regime_tables)}")
    counters = parse_nsight_gputrace_export(regime_tables[0].parent)
    result = {
        "protocol": "metallic-material-nsight-trace-v1",
        "caseId": args.case_id,
        "buildType": build_type,
        "traceFrame": args.trace_frame,
        "architecture": args.architecture,
        "metricSetName": args.metric_set_name,
        "clockPolicy": args.clocks,
        "shaderProfilerEnabled": bool(args.shader_profiler),
        "staged": not args.no_stage,
        "captureManifest": capture_result["manifestPath"],
        "tracePath": capture_result["manifest"]["artifacts"].get("tracePath"),
        "traceSha256": capture_result["manifest"]["artifacts"].get("traceSha256"),
        "sdkTrace": sdk_trace,
        "counters": counters,
    }
    save(output / "NsightHardwareCounters.json", result)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    capture = sub.add_parser("run")
    capture.add_argument("--exe", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--timeout", type=int, default=600)
    capture.add_argument("--runs", type=int, choices=range(1, 11), default=3,
                         help="Independent processes per package (default: 3); one run does not qualify image A/A stability")
    capture.add_argument("--cases", type=Path, help="Explicit Cases.json; defaults to Phase 0 fixtures")
    check = sub.add_parser("verify")
    check.add_argument("output", type=Path)
    diff = sub.add_parser("compare")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)

    prep = sub.add_parser("prepare-rerun", help="Prepare Cases.json for AC1 unstable reruns and optional AC4 NaN retest")
    prep.add_argument("output", type=Path)
    prep_src = prep.add_mutually_exclusive_group(required=True)
    prep_src.add_argument("--source-cases", type=Path, help="Existing Cases.json (e.g. build/material-perf-20261005-config/Cases.json)")
    prep_src.add_argument("--reconstruct-from-repo", action="store_true",
                          help="Reconstruct the AC1/AC4 scenes from Tools/MaterialValidation/PreparePainter.py and Asset/LookDev/WhiteStudio02")
    prep.add_argument("--case-id", action="append", help="Explicit case ID(s) to include (defaults to the 5 unstable AC1 cases)")
    prep.add_argument("--include-nan-retest", action="store_true", help="Include the 3 post-NaN-fix transmission PT cases (tagged separately)")
    prep.add_argument("--texture-size", type=int, default=512, choices=[256, 512, 1024])

    analyze = sub.add_parser("analyze", help="Compute stability verdicts, spike frame intervals, and non-mixed AC4 tables")
    analyze.add_argument("output", type=Path)
    analyze.add_argument("--threshold", type=float, default=None)
    analyze.add_argument("--write-json", type=Path, default=None)

    sweep = sub.add_parser("scale-sweep", help="Run 1/16/64/256 Program x 1/100/1000 Instance sweep with driver pipeline statistics (AC2)")
    sweep.add_argument("--exe", type=Path, required=True)
    sweep.add_argument("--output", type=Path, required=True)
    sweep.add_argument("--runs", type=int, choices=range(1, 11), default=3)
    sweep.add_argument("--programs", default="1,16,64,256")
    sweep.add_argument("--instances", default="1,100,1000")
    sweep.add_argument("--width", type=int, default=512)
    sweep.add_argument("--height", type=int, default=512)
    sweep.add_argument("--warmup", type=int, default=16)
    sweep.add_argument("--timing", type=int, default=32)
    sweep.add_argument("--deferred-samples", type=int, default=64)
    sweep.add_argument("--no-binning", action="store_true")
    sweep.add_argument("--no-pt", action="store_true")
    sweep.add_argument("--timeout", type=int, default=1200)

    verify_sweep = sub.add_parser("verify-scale-sweep", help="Verify and summarize a completed scale-sweep package offline")
    verify_sweep.add_argument("output", type=Path)

    nsight = sub.add_parser("nsight-trace", help="Capture staged Nsight Graphics GPU Trace hardware counters for one baseline case (AC3)")
    nsight.add_argument("--exe", type=Path, required=True)
    nsight.add_argument("--output", type=Path, required=True)
    nsight.add_argument("--case-id", required=True)
    nsight.add_argument("--cases", type=Path, default=None)
    nsight.add_argument("--trace-frame", type=int, default=16)
    nsight.add_argument("--architecture", default="Blackwell GB20x")
    nsight.add_argument("--metric-set-name", default="Top-Level Triage")
    nsight.add_argument("--clocks", choices=("unaltered", "base"), default="unaltered")
    nsight.add_argument("--shader-profiler", action="store_true")
    nsight.add_argument("--max-duration-ms", type=int, default=5000)
    nsight.add_argument("--trace-timeout", type=int, default=180)
    nsight.add_argument("--timeout", type=int, default=360)
    nsight.add_argument("--ngfx", type=Path, default=None)
    nsight.add_argument("--nsight-root", type=Path, default=None)
    nsight.add_argument("--no-stage", action="store_true")
    nsight.add_argument("--ngfx-arg", action="append", default=[])

    parse_ns = sub.add_parser("parse-nsight-export", help="Parse an offline Nsight --auto-export directory (AC3)")
    parse_ns.add_argument("export_dir", type=Path)

    args = parser.parse_args()
    if args.action == "run":
        run(args)
    elif args.action == "verify":
        print(json.dumps(verify(args.output), indent=2))
    elif args.action == "compare":
        print(json.dumps(compare(args.baseline, args.candidate), indent=2))
    elif args.action == "prepare-rerun":
        result = prepare_rerun(
            args.output,
            source_cases=args.source_cases,
            reconstruct_from_repo=args.reconstruct_from_repo,
            case_ids=args.case_id,
            include_nan_retest=args.include_nan_retest,
            texture_size=args.texture_size,
        )
        print(json.dumps({"output": str(args.output.resolve()), "cases": len(result["cases"]),
                          "assetProvenance": result["assetProvenance"]}, indent=2))
    elif args.action == "analyze":
        result = analyze_stability(args.output, threshold=args.threshold)
        if args.write_json:
            save(args.write_json.resolve(), result)
        print(json.dumps(result, indent=2))
    elif args.action == "scale-sweep":
        run_scale_sweep(args)
    elif args.action == "verify-scale-sweep":
        print(json.dumps(summarize_scale_sweep(args.output), indent=2))
    elif args.action == "nsight-trace":
        run_nsight_trace(args)
    elif args.action == "parse-nsight-export":
        print(json.dumps(parse_nsight_gputrace_export(args.export_dir), indent=2))


if __name__ == "__main__":
    main()
