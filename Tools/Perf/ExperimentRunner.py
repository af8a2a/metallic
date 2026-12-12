"""Bounded shader candidate experiments: guarded patch, ABBA, exact outputs and decisions.

No automatic promotion. All processes run serially; only the declared shader is
temporarily changed. An interrupted transaction can be recovered from its journal.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import csv
import datetime
import difflib
import hashlib
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import WorkloadCase as w

ROOT = w.ROOT
TARGET = "Shaders/Features/GPUDriven/GPUDrivenStreamWorkRaster.slang"
PROTOCOL = "metallic-shader-experiment-v1"
# The candidate schema is shared with diagnostic runners and remains v1.
V2_PROTOCOL = "metallic-shader-experiment-v2"
V3_PROTOCOL = "metallic-shader-experiment-v3"
CURRENT_PROTOCOL = "metallic-shader-experiment-v4"
LEGACY_POLICY = {"minimumGain": .03, "maximumGraphRegression": .02,
                 "confidence": .95, "primaryMetric": "softwareTotalMs", "promotion": "manual"}
V2_POLICY = {**LEGACY_POLICY, "version": 2, "statistic": "abba-log-ratio",
             "discoveryMinimumGain": .03}
V3_POLICY = {**V2_POLICY, "version": 3, "minimumGain": 0., "discoveryMinimumGain": 0.}
# v4 follows the repository A/B budget: one ABBA block, at most one extension block,
# and a separation rule instead of a block-level Student-t interval.
POLICY = {"version": 4, "statistic": "abba-separation", "primaryMetric": "softwareTotalMs",
          "noiseFloor": .01, "maximumGraphRegression": .02, "promotion": "manual",
          "discoveryBlocks": 1, "extensionBlocks": 1}
INTERVAL_POLICIES = (V2_POLICY, V3_POLICY)
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
       7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def process_alive(pid):
    if os.name == "nt":
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE, read only
        if not handle:
            return ctypes.get_last_error() != 87  # Only invalid PID proves absence.
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def gpu_identity():
    return subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=10, check=True).stdout.strip()


def validate_build(build_dir, executable):
    cache = (build_dir / 'CMakeCache.txt').read_text(encoding='utf-8')
    entries = dict(line.split('=',1) for line in cache.splitlines() if '=' in line and not line.startswith(('#','//')))
    w.require(entries.get('CMAKE_BUILD_TYPE:STRING') == 'Release', 'M3 requires a single-config Release build')
    w.require(Path(entries.get('CMAKE_HOME_DIRECTORY:INTERNAL', '')).resolve() == ROOT.resolve(), 'Build belongs to another source tree')
    w.require(executable.resolve() == (build_dir/'Source/MetallicGPUDrivenSample.exe').resolve(), 'Executable does not match the built target')
    return {'cacheSha256': w.digest(build_dir/'CMakeCache.txt'), 'configuration':'Release', 'sourceRoot':str(ROOT)}


def candidate_bytes(spec, original):
    w.require(set(spec) == {"protocol", "id", "hypothesis", "path", "baseSha256", "replacements"},
              "Unknown or missing candidate fields")
    w.require(spec["protocol"] == PROTOCOL and spec["path"] == TARGET,
              "First milestone supports only the WorkRaster shader file")
    w.require(all(isinstance(spec[k], str) and spec[k].strip() for k in ("id", "hypothesis")), "Missing hypothesis/id")
    w.require(sha(original) == spec["baseSha256"], "Candidate baseline hash mismatch")
    changes = spec["replacements"]
    w.require(isinstance(changes, list) and 1 <= len(changes) <= 16, "Invalid replacement count")
    result = original.decode("utf-8")
    for change in changes:
        w.require(set(change) == {"before", "after", "count"} and
                  isinstance(change["before"], str) and isinstance(change["after"], str) and
                  change["before"] and type(change["count"]) is int and 1 <= change["count"] <= 64,
                  "Invalid replacement")
        w.require(result.count(change["before"]) == change["count"], "Candidate context count mismatch")
        result = result.replace(change["before"], change["after"])
    encoded = result.encode("utf-8")
    w.require(encoded != original, "Candidate is a textual no-op")
    return encoded


def interval(values):
    w.require(len(values) in T95 and all(math.isfinite(v) for v in values), "Invalid independent pair sample")
    mean = statistics.mean(values)
    margin = T95[len(values)] * statistics.stdev(values) / math.sqrt(len(values))
    return {"pairs": len(values), "values": values, "mean": mean, "lower95": mean-margin, "upper95": mean+margin}


def block_gain(rows, metric):
    log_ratios = []
    for offset in range(0, len(rows), 4):
        times = [r["result"]["timings"][metric]["median"] for r in rows[offset:offset+4]]
        w.require(all(v > 0 and math.isfinite(v) for v in times), "Invalid block timing")
        a1, b1, b2, a2 = map(math.log, times)
        log_ratios.append(((b1-a1) + (b2-a2)) / 2)
    bounds = interval(log_ratios)
    # Interval is formed in log time-ratio space; decreasing transform reverses endpoints.
    return {"blocks": len(log_ratios), "logRatios": log_ratios,
            "values": [-math.expm1(value) for value in log_ratios],
            "meanLogRatio": bounds["mean"], "estimate": -math.expm1(bounds["mean"]),
            "lower95": -math.expm1(bounds["upper95"]), "upper95": -math.expm1(bounds["lower95"])}


def separation(rows, metric):
    """Gain over all process medians; spread and direction come from each ABBA block.

    A block is consistent when its candidate mean is on the same side of its baseline
    mean as every other block. Spread is the mean of the per-block relative ranges, so a
    single disturbed block widens it without making a clean extension block unusable.
    """
    blocks = []
    for offset in range(0, len(rows), 4):
        a = [r["result"]["timings"][metric]["median"] for r in rows[offset:offset+4] if r["arm"] == "A"]
        b = [r["result"]["timings"][metric]["median"] for r in rows[offset:offset+4] if r["arm"] == "B"]
        w.require(all(v > 0 and math.isfinite(v) for v in a + b), "Invalid process timing")
        mean_a = statistics.mean(a)
        blocks.append({"runMediansA": a, "runMediansB": b, "gain": 1 - statistics.mean(b) / mean_a,
                       "relativeSpread": max(max(a) - min(a), max(b) - min(b)) / mean_a})
    a = [v for block in blocks for v in block["runMediansA"]]
    b = [v for block in blocks for v in block["runMediansB"]]
    return {"blocks": blocks, "gain": 1 - statistics.mean(b) / statistics.mean(a),
            "relativeSpread": statistics.mean(block["relativeSpread"] for block in blocks),
            "candidateFasterInEveryBlock": all(block["gain"] > 0 for block in blocks),
            "candidateSlowerInEveryBlock": all(block["gain"] < 0 for block in blocks)}


def separation_verdict(rows, case, policy, stage):
    primary, graph = (separation(rows, metric) for metric in ("softwareTotalMs", "graphGpuMs"))
    limit = case["aaRelativeSpreadLimit"]
    evidence = {"separation": {"softwareTotalMs": primary, "graphGpuMs": graph},
                "noiseWarning": any(block["relativeSpread"] > limit
                                    for s in (primary, graph) for block in s["blocks"]),
                "correctness": "exact depth/visibility match across all checkpoints and arms",
                "statisticalUnit": "independent-process median in ABBA blocks; frame medians are not independent trials"}
    if (graph["candidateSlowerInEveryBlock"] and
            -graph["gain"] > max(policy["maximumGraphRegression"], graph["relativeSpread"])):
        return verdict("reject", "graph_regression", **evidence)
    if abs(primary["gain"]) < policy["noiseFloor"]:
        return verdict("inconclusive", "no_measurable_difference", **evidence)
    if primary["candidateSlowerInEveryBlock"] and -primary["gain"] > primary["relativeSpread"]:
        return verdict("reject", "primary_regression", **evidence)
    if (primary["candidateFasterInEveryBlock"] and primary["gain"] > primary["relativeSpread"] and
            -graph["gain"] <= policy["maximumGraphRegression"]):
        return verdict("accept", "separated_gain", **evidence)
    if stage == "discovery":
        return verdict("inconclusive", "mixed_result", **evidence)
    return verdict("inconclusive", "no_measurable_difference", **evidence)


def inputs(result):
    identity = copy.deepcopy(result["identity"])
    for resource in w.OUTPUTS:
        del identity["snapshot"][resource]
    for dispatch in identity["snapshot"]["productionDispatches"]:
        # This is the one intentional binding difference in a shader candidate.
        del dispatch["spirvFnv1a64"]
    return identity


def verdict(status, reason, **evidence):
    return {"decision": status, "reason": reason, "candidateAccepted": status == "accept", **evidence}


def classify(result, stage):
    categories = {
        "exact_depth_visibility_mismatch": ("valid", "correctness_failure", "reject_candidate"),
        "candidate_compiled_to_same_shader": ("valid", "no_shader_change", "revise_candidate"),
        "primary_regression": ("valid", "confirmed_regression", "reject_candidate"),
        "graph_regression": ("valid", "confirmed_regression", "reject_candidate"),
        "gain_below_threshold": ("valid", "below_target", "reject_candidate"),
        "no_positive_gain": ("valid", "no_gain", "reject_candidate"),
        "promising_gain": ("valid", "promising", "run_confirmation"),
        "qualified_gain": ("valid", "confirmed_gain", "accept_candidate"),
        "confidence_interval_crosses_gate": ("valid", "uncertain", "retain_candidate"),
        "discovery_below_screen": ("valid", "uncertain", "retain_candidate"),
        "separated_gain": ("valid", "confirmed_gain", "accept_candidate"),
        "mixed_result": ("valid", "uncertain", "extend_runs"),
        "no_measurable_difference": ("valid", "no_measurable_difference", "retain_baseline"),
        "no_completed_runs": ("incomplete", "not_assessed", "collect_complete_evidence"),
        "missing_comparison_arm": ("incomplete", "not_assessed", "collect_complete_evidence"),
        "incomplete_schedule": ("incomplete", "not_assessed", "collect_complete_evidence"),
        "restore_conflict": ("invalid", "not_assessed", "resolve_restore_conflict"),
        "experiment_did_not_finish": ("incomplete", "not_assessed", "inspect_failure"),
        "execution_failure": ("invalid", "not_assessed", "repair_evidence"),
        "invalid_or_instrumented_run": ("invalid", "not_assessed", "repair_evidence"),
        "process_or_environment_evidence_missing": ("invalid", "not_assessed", "repair_evidence"),
        "workload_input_or_binding_drift": ("invalid", "not_assessed", "repair_evidence"),
        "within_arm_identity_drift": ("invalid", "not_assessed", "repair_evidence"),
        "invalid_interleaving": ("invalid", "not_assessed", "repair_evidence"),
        "independent_process_evidence_invalid": ("invalid", "not_assessed", "repair_evidence"),
    }
    validity, effect, action = categories[result["reason"]]
    return {**result, "stage": stage, "evidenceValidity": validity,
            "effectAssessment": effect, "nextAction": action}


def should_confirm(decision, policy):
    if policy == LEGACY_POLICY:
        return decision["decision"] == "accept"
    if policy == POLICY:
        return decision["stage"] == "discovery" and decision["nextAction"] == "extend_runs"
    return decision["stage"] == "discovery" and decision["nextAction"] == "run_confirmation"


def independent_processes(rows):
    previous_end = None
    for row in rows:
        process = row['process']
        start, end = process.get('startedUnix'), process.get('endedUnix')
        if (type(process.get('pid')) is not int or process['pid'] <= 0 or
            not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end)) or
            start >= end or (previous_end is not None and start < previous_end)):
            return False
        previous_end = end
    return True


def assess(rows, case, policy, expected_runs, stage="confirmation", reference_rows=()):
    """Recomputed from raw runs by verify; never trust a supplied pass boolean."""
    w.require(policy in (LEGACY_POLICY, V2_POLICY, V3_POLICY, POLICY), "Unknown decision policy")
    w.require(stage in (("discovery", "extension") if policy == POLICY else ("discovery", "confirmation")),
              "Unknown experiment stage")
    legacy = policy == LEGACY_POLICY
    result = assess_stage(rows, case, policy, expected_runs, stage, legacy, reference_rows)
    return result if legacy else classify(result, stage)


def assess_stage(rows, case, policy, expected_runs, stage, legacy, reference_rows):
    if not rows:
        return verdict("inconclusive", "no_completed_runs")
    results = [r["result"] for r in rows]
    if any(not r["valid"] or not r["normalTiming"] for r in results):
        return verdict("inconclusive", "invalid_or_instrumented_run")
    if any(r["process"]["exitCode"] != 0 or not r["competition"]["covered"] for r in rows):
        return verdict("inconclusive", "process_or_environment_evidence_missing")
    a = [r for row, r in zip(rows, results) if row["arm"] == "A"]
    b = [r for row, r in zip(rows, results) if row["arm"] == "B"]
    if not a or not b:
        return verdict("inconclusive", "missing_comparison_arm")
    if not legacy:
        reference = reference_rows[0]["result"] if reference_rows else a[0]
        # Input drift invalidates attribution of changed outputs to the candidate.
        if any(inputs(r) != inputs(reference) for r in results):
            return verdict("inconclusive", "workload_input_or_binding_drift")
        if reference_rows:
            identities = {row["arm"]: row["result"]["identity"] for row in reference_rows}
            if any(r["identity"] != identities["A"] for r in a):
                return verdict("inconclusive", "within_arm_identity_drift")
    # Compare output bytes via hashes of validated readbacks before timing.
    output = lambda r: {key: r["identity"]["snapshot"][key] for key in w.OUTPUTS}
    if any(output(r) != output(a[0]) for r in results):
        return verdict("reject", "exact_depth_visibility_mismatch")
    if not legacy and reference_rows and any(r["identity"] != identities["B"] for r in b):
        return verdict("inconclusive", "within_arm_identity_drift")
    if legacy and any(inputs(r) != inputs(a[0]) for r in results):
        return verdict("inconclusive", "workload_input_or_binding_drift")
    if any(r["identity"] != arm[0]["identity"] for arm in (a, b) for r in arm):
        return verdict("inconclusive", "within_arm_identity_drift")
    fingerprints = lambda r: [d["spirvFnv1a64"] for d in r["identity"]["snapshot"]["productionDispatches"]]
    if fingerprints(a[0]) == fingerprints(b[0]):
        return verdict("inconclusive", "candidate_compiled_to_same_shader")
    if len(rows) != expected_runs:
        return verdict("inconclusive", "incomplete_schedule")
    if [r["arm"] for r in rows] != list("ABBA") * (expected_runs // 4):
        return verdict("inconclusive", "invalid_interleaving")
    if not independent_processes(rows):
        return verdict("inconclusive", "independent_process_evidence_invalid")
    if policy == POLICY:
        return separation_verdict(rows, case, policy, stage)
    qualification = {label: w.compare_runs(arm, case) for label, arm in (("A", a), ("B", b))}
    noisy = any(q["status"] != "stable" for q in qualification.values())
    if legacy and noisy:
        return verdict("inconclusive", "within_arm_timing_noise", qualification=qualification)
    gains = {}
    for metric in ("softwareTotalMs", "graphGpuMs"):
        if not legacy:
            gains[metric] = block_gain(rows, metric)
            continue
        samples = []
        for offset in range(0, len(rows), 2):
            pair = {r["arm"]: r["result"]["timings"][metric]["median"] for r in rows[offset:offset+2]}
            w.require(all(v > 0 and math.isfinite(v) for v in pair.values()), "Invalid pair timing")
            samples.append(1 - pair["B"] / pair["A"])
        gains[metric] = interval(samples)
    evidence = {"gains": gains, "qualification": qualification,
                "correctness": "exact depth/visibility match across all checkpoints and arms",
                "statisticalUnit": "adjacent independent-process pair; frame medians are not independent trials"}
    primary, graph = gains["softwareTotalMs"], gains["graphGpuMs"]
    if not legacy:
        evidence.update(noiseWarning=noisy,
                        statisticalUnit="ABBA block of four process medians; interval on block log time ratios")
        if graph["upper95"] < -policy["maximumGraphRegression"]:
            return verdict("reject", "graph_regression", **evidence)
        if primary["upper95"] < 0:
            return verdict("reject", "primary_regression", **evidence)
    # v3 accepts any demonstrated positive gain; zero is not an improvement.
    if policy == V3_POLICY and primary["upper95"] <= 0:
        return verdict("reject", "no_positive_gain", **evidence)
    if primary["upper95"] < policy["minimumGain"]:
        return verdict("reject", "gain_below_threshold", **evidence)
    if graph["upper95"] < -policy["maximumGraphRegression"]:
        return verdict("reject", "graph_regression", **evidence)
    if not legacy and stage == "discovery":
        promising = (primary["estimate"] > 0 if policy == V3_POLICY else
                     primary["estimate"] >= policy["discoveryMinimumGain"])
        if promising:
            return verdict("inconclusive", "promising_gain", **evidence)
        return verdict("inconclusive", "discovery_below_screen", **evidence)
    qualified = (primary["lower95"] > 0 if policy == V3_POLICY else
                 primary["lower95"] >= policy["minimumGain"])
    if qualified and graph["lower95"] >= -policy["maximumGraphRegression"]:
        return verdict("accept", "qualified_gain", **evidence)
    return verdict("inconclusive", "confidence_interval_crosses_gate", **evidence)


def stop_owned(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def monitor_coverage(directory, pid):
    result = w.competition_summary(directory, pid)
    capture = w.load(directory / 'Capture.json')
    windows = [(c['measurementBeginUnixMs'], c['measurementEndUnixMs']) for c in capture['cases']]
    covered = [False] * len(windows)
    with (directory / 'GpuProcesses.csv').open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if int(row['pid']) != pid:
                continue
            timestamp = datetime.datetime.fromisoformat(row['timestamp']).timestamp()*1000
            for index, (start, end) in enumerate(windows):
                covered[index] |= timestamp >= start and timestamp-1000 <= end
    result.update(windowCoverage=covered, covered=bool(covered) and all(covered))
    return result


def collect(case, executable, directory, timeout):
    directory.mkdir()
    w.save(directory / "Config.json", w.engine_config(case))
    env = os.environ.copy()
    # Pin all Metallic overrides instead of inheriting an unrelated capture session.
    for key in list(env):
        if key.startswith("METALLIC_"):
            del env[key]
    env.update(METALLIC_FULL_ROAM_CONFIG=str(directory / "Config.json"),
               METALLIC_FULL_ROAM_OUTPUT=str(directory), METALLIC_FULL_ROAM_HIDDEN="1",
               METALLIC_NSIGHT_GRAPHICS_CAPTURE="0", METALLIC_SHADER_CAPTURE_SYMBOLS="0")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = monitor = telemetry = None
    started = time.time()
    with (directory / "stdout.log").open("wb") as out, (directory / "stderr.log").open("wb") as err, \
         (directory / "GpuProcesses.csv").open("wb") as counters, \
         (directory / "GpuProcesses.stderr.log").open("wb") as counter_errors, \
         (directory / "Gpu.csv").open("wb") as gpu:
        try:
            telemetry = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,clocks.gr,temperature.gpu,power.draw",
                                          "--format=csv", "-l", "1"], stdout=gpu, stderr=subprocess.STDOUT, creationflags=flags)
            process = subprocess.Popen([str(executable), "--sample", case["sampleId"]], cwd=ROOT, env=env,
                                       stdout=out, stderr=err, creationflags=flags)
            monitor = subprocess.Popen(["powershell.exe", "-NoProfile", "-File", str(Path(__file__).with_name("MeasureExperimentGPU.ps1")),
                                        "-TargetProcessId", str(process.pid)],
                                       stdout=counters, stderr=counter_errors, creationflags=flags)
            code = process.wait(timeout=timeout)
            w.require(code == 0, f"Workload exit code {code}")
        finally:
            stop_owned(process)
            stop_owned(monitor)
            stop_owned(telemetry)
            w.save(directory / "Process.json", {"pid": process.pid if process else None,
                   "exitCode": process.returncode if process else None, "startedUnix": started,
                   "endedUnix": time.time(), "environment": {k:v for k,v in env.items() if k.startswith("METALLIC_")}})
    logs = "\n".join((directory / n).read_text(encoding="utf-8", errors="replace") for n in ("stdout.log", "stderr.log"))
    w.require(not any(s in logs for s in ("Validation Error", "VUID-", "DeviceLost", "VK_ERROR_DEVICE_LOST")), "GPU error in workload log")
    result = w.analyze_run(directory, case)
    w.require(result["normalTiming"], "Instrumented run")
    competition = monitor_coverage(directory, process.pid)
    w.save(directory / "Validation.json", result)
    w.save(directory / "Competition.json", competition)
    return {"result": result, "competition": competition, "process": w.load(directory / "Process.json")}


class ShaderTransaction:
    def __init__(self, output, original, candidate):
        self.output, self.original, self.candidate = output, original, candidate
        self.path = ROOT / TARGET
        self.current = original

    def install(self, data):
        w.require(self.path.read_bytes() == self.current, "Concurrent shader edit: refusing to overwrite")
        # Journal is durable before mutation; recovery also accepts either known state.
        w.save(self.output / "Transaction.json", {"path": TARGET, "baselineSha256": sha(self.original),
               "candidateSha256": sha(self.candidate), "state": "active"})
        if data != self.current:
            self.path.write_bytes(data)
        self.current = data

    def restore(self):
        self.install(self.original)
        value = w.load(self.output / "Transaction.json")
        value["state"] = "restored"
        w.save(self.output / "Transaction.json", value)


def recover(directory):
    lock = ROOT / "build" / "shader-experiment.lock"
    if lock.exists():
        owner = w.load(lock)
        w.require(Path(owner["output"]).resolve() == directory.resolve(), "Lock belongs to another experiment")
        w.require(not process_alive(owner["pid"]), "Experiment process is still alive; recovery refused")
    journal = w.load(directory / "Transaction.json")
    w.require(journal["path"] == TARGET, "Invalid recovery target")
    original = (directory / "Baseline.slang").read_bytes()
    w.require(sha(original) == journal["baselineSha256"], "Recovery baseline damaged")
    path = ROOT / TARGET
    current = w.digest(path)
    w.require(current in (journal["baselineSha256"], journal["candidateSha256"]),
              "Concurrent shader edit: manual recovery required; baseline preserved")
    if current != journal["baselineSha256"]:
        path.write_bytes(original)
    journal["state"] = "restored"
    w.save(directory / "Transaction.json", journal)
    if lock.exists():
        lock.unlink()
    # Keep the original manifest immutable. Recovery changes transaction evidence;
    # an interrupted experiment never becomes eligible for acceptance.
    return {"state": "restored", "path": TARGET}


def artifact_hashes(directory):
    return {p.relative_to(directory).as_posix(): w.digest(p) for p in directory.rglob("*")
            if p.is_file() and p != directory / "Manifest.json"}


def execute(args):
    case = w.validate_case(w.load(args.case))
    w.require(case["variant"] == "swWorkControl" and case["sampleId"] == "gpu-driven-sample" and
              "primeCameraOffset" in case and not case.get("nsightTraceFrames") and not case.get("profileHoldSeconds"),
              "M3 requires the qualified MiniZorah nonzero-late normal timing case")
    w.require(1 <= args.timeout <= 900, "Invalid process timeout")
    candidate = w.load(args.candidate)
    original = (ROOT / TARGET).read_bytes()
    changed = candidate_bytes(candidate, original)
    assets = w.load(args.assets)
    w.require(assets["protocol"] == "metallic-declared-assets-v1" and assets["stream"] == w.ASSETS[case["sampleId"]], "Wrong assets")
    w.asset_metadata_matches(assets)
    validate_build(args.build_dir.resolve(), args.exe.resolve())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    policy = dict(POLICY)
    manifest = {"protocol": CURRENT_PROTOCOL, "status": "running", "runs": [], "policy": policy,
                "toolHashes": {n: w.digest(Path(__file__).with_name(n)) for n in ("ExperimentRunner.py", "WorkloadCase.py", "MeasureExperimentGPU.ps1")}}
    w.save(output / "Manifest.json", manifest)
    for name in manifest["toolHashes"]:
        (output / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    for name, value in (("Candidate.json", candidate), ("Case.json", case), ("Assets.json", assets)):
        w.save(output / name, value)
    (output / "Baseline.slang").write_bytes(original)
    (output / "Candidate.slang").write_bytes(changed)
    (output / "Candidate.patch").write_text("".join(difflib.unified_diff(original.decode().splitlines(True),
         changed.decode().splitlines(True), fromfile="a/"+TARGET, tofile="b/"+TARGET)), encoding="utf-8")
    transaction = ShaderTransaction(output, original, changed)
    stage = "discovery"
    final = classify(verdict("inconclusive", "experiment_did_not_finish"), stage)
    lock = ROOT / "build" / "shader-experiment.lock"
    lock.parent.mkdir(exist_ok=True)
    # Lock is a cooperative runner mutex. A stale lock requires explicit recovery.
    lock_handle = None
    try:
        lock_handle = lock.open("x", encoding="utf-8")
        lock_handle.write(__import__('json').dumps({"output": str(output), "pid": os.getpid()})); lock_handle.flush()
        sources = w.source_inventory()
        manifest["baselineSources"] = sources
        for relative in sources:
            dest = output / "source" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT / relative).read_bytes())
            w.require(w.digest(dest) == sources[relative], "Source changed during archive")
        # Host build is explicit; shader candidate compilation occurs on process
        # startup through the production Slang compiler before timed warmup.
        build_command = ["cmake", "--build", str(args.build_dir.resolve()), "--target", "MetallicGPUDrivenSample", "--config", "Release"]
        with (output / "Build.log").open("wb") as log:
            build = subprocess.run(build_command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=900)
        w.save(output / "Build.json", {"argv": build_command, "exitCode": build.returncode,
               "shaderBuild": "production Slang at process startup, bound SPIR-V checked per arm"})
        w.require(build.returncode == 0, "Host build failed")
        manifest['buildIdentity'] = validate_build(args.build_dir.resolve(), args.exe.resolve())
        (output/'CMakeCache.txt').write_bytes((args.build_dir/'CMakeCache.txt').read_bytes())
        exe = args.exe.resolve()
        runtime = {str(p): w.digest(p) for p in [exe, *sorted(exe.parent.glob("*.dll"))]}
        manifest["runtime"] = runtime
        gpu = gpu_identity()
        manifest["gpu"] = gpu
        discovery_rows = []
        for stage, blocks in (("discovery", policy["discoveryBlocks"]), ("extension", policy["extensionBlocks"])):
            stage_rows = []
            for index, arm in enumerate(list("ABBA") * blocks):
                transaction.install(original if arm == "A" else changed)
                expected = {**sources, TARGET: sha(transaction.current)}
                w.require(w.source_inventory() == expected, "Source drift outside declared candidate")
                w.require(all(w.digest(Path(p)) == h for p,h in runtime.items()), "Runtime changed")
                w.asset_metadata_matches(assets)
                w.require(gpu_identity() == gpu, "GPU/driver identity changed")
                name = f"{stage}-{index+1:02d}-{arm}"
                print(f"{name}: start", flush=True)
                row = collect(case, exe, output / name, args.timeout)
                row.update(arm=arm, stage=stage, directory=name)
                stage_rows.append(row)
                manifest["runs"].append({k:row[k] for k in ("arm", "stage", "directory")})
                w.require(w.source_inventory() == expected, "Sources changed during measurement")
                w.require(all(w.digest(Path(p)) == h for p,h in runtime.items()), "Runtime changed during measurement")
                w.asset_metadata_matches(assets)
                # The extension extends the discovery sample; its decision covers every run.
                pooled = discovery_rows + stage_rows
                check = assess(pooled, case, policy, len(discovery_rows) + blocks*4, stage)
                w.save(output / "Manifest.json", manifest)
                print(f"{name}: verified; {check['reason']}", flush=True)
                if check["reason"] in ("exact_depth_visibility_mismatch", "workload_input_or_binding_drift",
                                       "within_arm_identity_drift", "candidate_compiled_to_same_shader",
                                       "process_or_environment_evidence_missing", "invalid_or_instrumented_run"):
                    break
            final = assess(discovery_rows + stage_rows, case, policy, len(discovery_rows) + blocks*4, stage)
            w.save(output / (stage + "-Decision.json"), final)
            if stage == "discovery":
                if not should_confirm(final, policy):
                    break
                discovery_rows = stage_rows
    except BaseException as error:
        final = classify(verdict("inconclusive", "execution_failure", error=str(error)), stage)
    finally:
        if lock_handle is not None:
            try:
                transaction.restore()
                manifest["restored"] = True
            except Exception as error:
                manifest["restored"] = False
                final = classify(verdict("inconclusive", "restore_conflict", error=str(error)), stage)
            lock_handle.close()
            if manifest.get("restored"):
                lock.unlink()
        manifest["status"] = "complete"
        w.save(output / "Decision.json", final)
        manifest["artifacts"] = artifact_hashes(output)
        w.save(output / "Manifest.json", manifest)
    return final


def verify(directory, *, perf_ctl=None):
    manifest = w.load(directory / "Manifest.json")
    policies = {PROTOCOL: LEGACY_POLICY, V2_PROTOCOL: V2_POLICY, V3_PROTOCOL: V3_POLICY, CURRENT_PROTOCOL: POLICY}
    w.require(manifest["protocol"] in policies and manifest["status"] == "complete",
              "Incomplete or unknown experiment protocol")
    legacy = manifest["protocol"] == PROTOCOL
    policy = policies[manifest["protocol"]]
    w.require(manifest["policy"] == policy, "Decision policy changed")
    current = policy == POLICY
    second = "extension" if current else "confirmation"
    if current:
        budgets = {"discovery": policy["discoveryBlocks"], second: policy["extensionBlocks"]}
    else:
        maximum_blocks = 5 if legacy else 10
        w.require(2 <= manifest['blocks'] <= maximum_blocks and
                  2 <= manifest['confirmationBlocks'] <= maximum_blocks, "Invalid schedule budget")
        budgets = {"discovery": manifest["blocks"], second: manifest["confirmationBlocks"]}
    for relative, expected in manifest["artifacts"].items():
        w.require(w.digest(w.file_in(directory, relative)) == expected, f"Artifact changed: {relative}")
    w.require(artifact_hashes(directory) == manifest["artifacts"], "Artifact inventory changed")
    required_tools = {'ExperimentRunner.py', 'WorkloadCase.py'}
    # Historical archives retain the original monitor file name in their hash inventories.
    monitor_tools = {'MeasureExperimentGPU.ps1', 'MeasureExperimentGpu.ps1'}
    producer_tools = set(manifest['toolHashes'])
    w.require(required_tools <= producer_tools <= required_tools | monitor_tools and
              len(producer_tools & monitor_tools) <= 1, 'Missing/unknown producer tools')
    for name, expected in manifest["toolHashes"].items():
        w.require(w.digest(w.file_in(directory, name)) == expected, "Archived producer tool changed")
    case = w.validate_case(w.load(directory / "Case.json"))
    candidate = w.load(directory / "Candidate.json")
    w.require(candidate_bytes(candidate, (directory / "Baseline.slang").read_bytes()) ==
              (directory / "Candidate.slang").read_bytes(), "Patch does not match candidate")
    final = w.load(directory / "Decision.json")
    w.require(final["decision"] in ("accept", "reject", "inconclusive") and
              final["candidateAccepted"] == (final["decision"] == "accept"), "Invalid decision")
    if not legacy:
        w.require(final.get("stage") in ("discovery", second), "Invalid final stage")
        w.require(classify(final, final["stage"]) == final, "Decision classification differs")
        planned = [(stage, arm) for stage, count in budgets.items() for arm in list("ABBA") * count]
        actual = [(entry["stage"], entry["arm"]) for entry in manifest["runs"]]
        w.require(actual == planned[:len(actual)], "Invalid experiment stage schedule")
    stages = {}
    seen = set()
    for entry in manifest["runs"]:
        w.require(entry['stage'] in ('discovery', second) and entry['arm'] in ('A','B'), "Unknown schedule entry")
        w.require(entry["directory"] not in seen, "Duplicate process evidence")
        seen.add(entry["directory"])
        run = w.file_in(directory, entry["directory"] + "/Capture.json").parent
        row = {**entry, "result": w.analyze_run(run, case, perf_ctl=perf_ctl), "process": w.load(run / "Process.json")}
        process = row['process']
        for measured in w.load(run / 'Capture.json')['cases']:
            start, end = measured['measurementBeginUnixMs'], measured['measurementEndUnixMs']
            w.require(process['startedUnix']*1000 <= start < end <= process['endedUnix']*1000,
                      'Measurement window is outside its process lifetime')
        row["competition"] = monitor_coverage(run, row["process"]["pid"])
        stages.setdefault(entry["stage"], []).append(row)
    calculated_stages = {}
    for stage, rows in stages.items():
        count = budgets[stage] * 4
        reference_rows = stages.get("discovery", []) if not legacy and stage == second else []
        if current and stage == second:
            # v4 extension decisions cover the pooled discovery and extension runs.
            rows, count, reference_rows = reference_rows + rows, count + len(reference_rows), []
        calculated = assess(rows, case, policy, count, stage, reference_rows)
        calculated_stages[stage] = calculated
        stage_file = directory / (stage + "-Decision.json")
        if stage_file.exists():
            w.require(calculated == w.load(stage_file), "Stage decision differs from raw evidence")
    w.require(independent_processes([r for rows in stages.values() for r in rows]),
              'Reused/overlapping independent-process evidence')
    if not legacy and second in stages:
        w.require("discovery" in calculated_stages and should_confirm(calculated_stages["discovery"], policy),
                  f"{second.capitalize()} missing eligible discovery")
    last = second if second in stages else "discovery"
    if final["decision"] == "accept":
        w.require(manifest.get("restored"), "Acceptance missing restore")
        if current:
            w.require(final == w.load(directory / (last + "-Decision.json")), "Final decision mismatch")
        else:
            w.require(set(stages) == {"discovery", "confirmation"}, "Acceptance missing confirmation/restore")
            discovery = w.load(directory / "discovery-Decision.json")
            confirmation = w.load(directory / "confirmation-Decision.json")
            w.require(should_confirm(discovery, policy) and confirmation["decision"] == "accept", "Acceptance gate failed")
            w.require(final == confirmation, "Final decision mismatch")
        w.require(w.load(directory / 'Build.json')['exitCode'] == 0 and
                  manifest['buildIdentity']['configuration'] == 'Release' and
                  w.digest(directory/'CMakeCache.txt') == manifest['buildIdentity']['cacheSha256'] and
                  w.load(directory / 'Transaction.json')['state'] == 'restored', "Build or restore failed")
    elif final["reason"] not in ("execution_failure", "restore_conflict"):
        w.require(final == w.load(directory / (last + "-Decision.json")), "Final decision mismatch")
    if not legacy and final["reason"] not in ("execution_failure", "restore_conflict"):
        w.require(final == calculated_stages.get(final["stage"]), "Final decision differs from raw evidence")
        w.require(final["nextAction"] not in ("run_confirmation", "extend_runs"),
                  f"Experiment missing scheduled {second}")
    return {"integrity": "passed", "producerToolsVerified": True,
            "verifierSha256": w.digest(Path(__file__)), **final}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    for name in ("case", "candidate", "assets", "exe", "build-dir", "output"):
        run.add_argument("--"+name, type=Path, required=True)
    run.add_argument("--timeout", type=int, default=300)
    check = commands.add_parser("verify")
    check.add_argument("directory", type=Path)
    check.add_argument("--perf-ctl", type=Path, help="Use metallicctl perf analyze for the per-frame timing reduction")
    commands.add_parser("recover").add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            result = execute(args)
        elif args.command == "verify":
            result = verify(args.directory.resolve(), perf_ctl=args.perf_ctl)
        else:
            result = recover(args.directory.resolve())
        print(__import__('json').dumps(result, indent=2))
        return 2 if result.get("decision") == "inconclusive" else 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
