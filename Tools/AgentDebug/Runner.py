"""Run only explicitly configured LookDev executables. Never execute a command from a bundle."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import subprocess
import tempfile
import time

from .Bundle import Bundle
from .Common import (MIB, Problem, available, bounded, decode, finite, integer, new_directory,
                     require, write_json, write_new)
from .Compare import compare
from .Inspect import visible_delta
from .Performance import estimate, selected, verdict


def _launch(executable, output, arguments, timeout):
    binary = Path(executable).resolve(strict=True)
    require(binary.is_file() and (os.name != "nt" or binary.suffix.lower() == ".exe"), "Use a LookDev executable")
    integer(timeout, "timeout", 1, 86400)
    output = Path(output).resolve()
    require(not output.exists(), "Expected a new output directory", "AlreadyExists")
    command = [str(binary), "--debug-bundle", str(output), *map(str, arguments)]
    begin = time.monotonic()
    with tempfile.TemporaryFile() as log:
        try:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise Problem("Timeout", f"LookDev exceeded {timeout}s. No complete run accepted.") from exc
        log.seek(max(0, log.tell() - MIB))
        tail = log.read().decode("utf-8", "replace")
    if output.is_dir():
        write_new(output / "render.log", tail)
    if result.returncode:
        raise Problem("RenderFailed", f"LookDev exited {result.returncode}. {tail[-2048:]}")
    bundle = Bundle(output)
    movie = arguments[arguments.index("--record") + 1] if "--record" in arguments else None
    verified = bundle.verify(movie)
    write_json(output / "run.json", {"schema": "metallic.agent-run.v1", "wallSeconds": time.monotonic() - begin,
                                   "executableSha256": bundle.manifest.get("executableSha256"),
                                   "caseSha256": bundle.manifest["caseSha256"], "verification": verified})
    return bundle


def run_spec(executable, spec, output, timeout=300, extra=()):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "case.json"
        write_json(path, spec)
        return _launch(executable, output, ["--case", path, *extra], timeout)


def reproduction(source, result, inspection=False):
    checked = different = compared = changed = skipped = added = 0
    first = None
    examples = []
    require(result.count <= source.count, "Replay contains extra frames", "ReplayMismatch")
    for row in result.rows:
        index = row["frame"]
        original = source.frame(index)
        require(original["camera"] == row["camera"] and original["changes"] == row["changes"],
                f"Camera or events differ at frame {index}", "ReplayMismatch")
        if "losslessSha256" in original and "losslessSha256" in row:
            checked += 1
            if row["losslessSha256"] != original["losslessSha256"]:
                different += 1
                if first is None:
                    first = index
        left, right = source.selections(index), result.selections(index)
        for key in sorted(left.keys() | right.keys()):
            a, b = left.get(key, []), right.get(key, [])
            compared += min(len(a), len(b))
            skipped += max(0, len(a) - len(b))
            added += max(0, len(b) - len(a))
            for old, new in zip(a, b):
                if old.metadata["sha256"] != new.metadata["sha256"]:
                    changed += 1
                    if len(examples) < 8:
                        examples.append({"frame": index, "resource": key[0], "at": "/".join(key[1:3]),
                                         "originalSha256": old.metadata["sha256"], "replaySha256": new.metadata["sha256"],
                                         **visible_delta(source, result, index, old, new)})
    film = "failed" if different else "passed" if checked == result.count else "inconclusive"
    raw = ("failed" if changed or (not inspection and (skipped or added)) else
           "inconclusive" if skipped or added else "passed" if compared else "not-requested")
    status = ("failed" if "failed" in (film, raw) else
              "passed" if film == "passed" and raw != "inconclusive" else "inconclusive")
    return {"status": status, "timelineMatched": result.count, "framesWithDigests": checked,
            "different": different, "firstMismatch": first, "imageStatus": film,
            "artifacts": {"status": raw, "compared": compared, "different": changed, "missing": skipped,
                          "additional": added, "examples": examples},
            "sameExecutable": (result.manifest["executableSha256"] == source.manifest["executableSha256"]
                               if "executableSha256" in result.manifest and "executableSha256" in source.manifest else None)}


def run(executable, output, case=None, replay=None, until_frame=None, record=None, ffmpeg=None,
        timeout=300, inspect_plan=None):
    require(bool(case) != bool(replay), "Choose a case or a replay bundle")
    require(not ffmpeg or record, "An encoder is only used when recording")
    require(not inspect_plan or replay, "An inspection plan requires an original replay bundle")
    extra = []
    if until_frame is not None:
        extra += ["--until-frame", str(integer(until_frame, "until frame", 0, 999999))]
    if record:
        extra += ["--record", str(Path(record).resolve())]
        if ffmpeg:
            extra += ["--ffmpeg", str(ffmpeg)]
    if case:
        result = _launch(executable, output, ["--case", Path(case).resolve(strict=True), *extra], timeout)
    else:
        source = Bundle(replay)
        source.verify()
        integer(until_frame if until_frame is not None else 0, "until frame", 0, source.count - 1)
        if inspect_plan is not None:
            if isinstance(inspect_plan, (str, Path)):
                inspect_plan = decode(bounded(inspect_plan, 4 * MIB))
            allowed = {"captures", "trigger", "pathTrace", "saveFrames", "validation", "budgetMiB"}
            require(isinstance(inspect_plan, dict) and set(inspect_plan) <= allowed,
                    "Inspection can change only evidence selection, validation and budget")
            spec = {**source.case, "mode": "diagnostic", **inspect_plan}
            if until_frame is None and source.count != spec["frames"]:
                extra += ["--until-frame", str(source.count - 1)]
            result = run_spec(executable, spec, output, timeout, extra)
            require(source.manifest["inputs"] == result.manifest["inputs"], "Replay inputs changed", "InputChanged")
            write_json(result.path / "inspection.json", {"parentCaseSha256": source.manifest["caseSha256"],
                                                        "inspection": inspect_plan})
        else:
            result = _launch(executable, output, ["--replay", source.path, *extra], timeout)
    summary = result.summary()
    if replay:
        check = reproduction(source, result, inspect_plan is not None)
        write_json(result.path / "reproduction.json", check)
        summary["reproduction"] = check
        # An inspection deliberately changes the evidence set. It can succeed
        # without establishing byte equality of the unrequested artifacts.
        summary["status"] = ("ok" if inspect_plan is not None and check["status"] == "inconclusive"
                             else check["status"])
    return summary


def arm(spec, variant, visual):
    data = copy.deepcopy(spec)
    require("pathTrace" not in spec, "Shader instrumentation cannot enter an ABBA performance experiment")
    for key in ("captures", "trigger", "validation"):
        data.pop(key, None)
    data.update(mode="diagnostic" if visual else "benchmark", saveFrames="all" if visual else "none")
    data.setdefault("settings", {}).update(variant)
    return data


def experiment(executable, case, output, variant, candidate=None, blocks=3, metric="graphGpuMs",
               pass_name=None, minimum_gain=0.03, maximum_graph_regression=0.02, noise_floor=0.01,
               tolerance=0, limits=None, timeout=300):
    integer(blocks, "blocks", 2, 16)
    for value in (minimum_gain, maximum_graph_regression, noise_floor):
        require(0 <= finite(value, "threshold") < 1, "Relative thresholds must lie in [0,1)")
    require(isinstance(variant, dict), "Variant must be a JSON object of runtime settings")
    spec = decode(bounded(case, 4 * MIB))
    require(spec.get("clock", "fixed") == "fixed", "Use fixed step for paired experiments")
    require(not metric.startswith("pass") or pass_name, "Pass timing requires pass_name")
    target = new_directory(output)
    binaries = {"A": executable, "B": candidate or executable}
    settings = {"A": {}, "B": variant}
    visual = [run_spec(binaries[name], arm(spec, settings[name], True), target / f"visual-{name}", timeout)
              for name in "AB"]
    available(visual[0].manifest["inputs"] == visual[1].manifest["inputs"], "A/B input assets differ", "UnmatchedCase")
    identities = {name: run.manifest.get("executableSha256") for name, run in zip("AB", visual)}
    gate = compare(*visual, tolerance=tolerance, limits=limits, output=target / "visual-diff", top=3)
    report = {"schema": "metallic.experiment.v1", "directory": str(target), "visual": gate,
              "variant": variant, "metric": metric, "pass": pass_name, "executableSha256": identities,
              "minimumGain": minimum_gain, "maximumGraphRegression": maximum_graph_regression, "noiseFloor": noise_floor,
              "method": "Independent offscreen processes, ABBA order, 95% t interval over block log ratios",
              "processes": []}
    if gate["status"] != "passed":
        report.update(status="failed", reason="Image gate failed. No timing claim.")
    else:
        for index, name in enumerate("ABBA" * blocks):
            label = f"{index:02d}-{name}"
            run = run_spec(binaries[name], arm(spec, settings[name], False), target / label, timeout)
            available(run.manifest["inputs"] == visual[0].manifest["inputs"] and
                      run.manifest.get("executableSha256") == identities[name], "Build or scene changed during experiment", "InputChanged")
            reference = visual[0 if name == "A" else 1]
            available(run.count == reference.count and run.warmup == reference.warmup and all(
                x["camera"] == y["camera"] and x["changes"] == y["changes"] for x, y in zip(run.rows, reference.rows)),
                "Benchmark and image gate have different timelines", "UnmatchedCase")
            report["processes"].append({"arm": name, "directory": label, "sampleCount": run.count,
                                        "primary": selected(run, metric, pass_name)["median"],
                                        "graphGpuMs": selected(run)["median"]})
        for field in ("primary", "graphGpuMs"):
            report[field] = estimate([row[field] for row in report["processes"]])
        report["status"], report["reason"] = verdict(report["primary"], report["graphGpuMs"],
                                                       minimum_gain, maximum_graph_regression, noise_floor)
    write_json(target / "experiment.json", report)
    return report
