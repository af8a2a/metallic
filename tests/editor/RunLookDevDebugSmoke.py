"""Native LookDev case, GPU readback, renderer-control and replay regressions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

TOOLS = Path(__file__).resolve().parents[2] / "Tools"
EXAMPLES = TOOLS / "AgentDebug" / "Examples"
sys.path.insert(0, str(TOOLS))


def check(value, message):
    if not value:
        raise RuntimeError(message)


def reject(executable, *args, message):
    proc = subprocess.run([executable, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=45, encoding="utf-8", errors="replace")
    check(proc.returncode == 1 and message in proc.stdout and '"event":"LookDevDebugBundle"' not in proc.stdout,
          f"Expected {message} from {args}, got {proc.returncode}: {proc.stdout[-1600:]}")


def arguments(executable, root):
    output = root / "invalid"
    target = root / "case.json"
    basic = {"version": 1, "sample": "hdr-calibration", "frames": 6}
    for overrides, message in [
        ({"version": 2}, "version must be"),
        ({"width": 640}, "Unknown case field"),
        ({"fps": -1}, "fps must be"),
        ({"resolution": [64, 1]}, "height must be"),
        ({"frames": 1.5}, "frames must be"),
        ({"saveFrames": [6]}, "saveFrames must be"),
        ({"mode": "benchmark", "saveFrames": "all"}, "Benchmark mode excludes"),
        ({"captures": [{"frame": 0, "pass": "FinalBlit", "resources": [
            {"id": "FinalBlit.color", "roi": {"x": 0, "y": 0, "width": 0, "height": 1}}]}]}, "width must be"),
        ({"captures": [{"frame": 0, "pass": "X", "resources": [{"id": "X.data", "count": 0}]}]},
         "count must be positive"),
    ]:
        target.write_text(json.dumps({**basic, **overrides}), encoding="utf-8")
        reject(executable, "--case", target, "--debug-bundle", output, message=message)
    target.write_text('{"version":1,"sample":"x","sample":"y"}', encoding="utf-8")
    reject(executable, "--case", target, "--debug-bundle", output, message="Duplicate JSON key")
    reject(executable, "--case", target, message="require --debug-bundle")
    reject(executable, "--start-paused", message="requires --debug-bundle")
    reject(executable, "--ffmpeg", "unused", "--debug-bundle", output, message="requires --record")
    reject(executable, "--case", target, "--fps", "10", "--debug-bundle", output, message="cannot be overridden")
    reject(executable, "--case", EXAMPLES / "Calibration.json", "--debug-bundle", output, "--until-frame", "6",
           message="--until-frame must")
    check(not output.exists(), "Argument errors created an output directory")


def load_case(name):
    return json.loads((EXAMPLES / (name + ".json")).read_text(encoding="utf-8"))


def smoke(exe, root, validation):
    from AgentDebug import Compare, Performance, Queries, Runner
    from AgentDebug.Bundle import Bundle

    case = load_case("Calibration")
    for name, invalid, expected in [
        ("wrong-range", {**case, "captures": [{"frame": 0, "pass": "FinalBlit", "resources": [
            {"id": "FinalBlit.color", "count": 4}]}]}, "Use roi and slices"),
        ("budget", {**case, "resolution": [640, 360], "budgetMiB": 1}, "BudgetExceeded"),
    ]:
        spec = root / (name + ".json")
        spec.write_text(json.dumps(invalid), encoding="utf-8")
        reject(exe, "--case", spec, "--debug-bundle", root / name, message=expected)
        check(not (root / name / "manifest.json").exists(), "Published an incomplete bundle")
    control = {**case, "events": [], "orbitDegrees": 45, "trigger": {
        "metric": "meanLuma", "op": "gt", "value": 2}}
    baseline = Runner.run_spec(exe, control, root / "baseline")
    check(baseline.manifest["trigger"]["state"] == "not-triggered", "Spurious trigger")
    changed = Runner.run_spec(exe, {**case, "orbitDegrees": 45}, root / "candidate")
    comparison = Compare.compare(baseline, changed, output=root / "diff")
    check((comparison["firstFailure"], comparison["failedFrames"]) == (2, 2), comparison)
    location = Compare.localize(baseline, changed)
    check(location["frame"] == 2 and location["firstTexture"]["resource"] == "FinalBlit.color", location)
    check(changed.frame(4)["camera"] == baseline.frame(4)["camera"], "Rollback rewound the orbital camera")
    check(changed.frame(4)["losslessSha256"] == baseline.frame(4)["losslessSha256"], "Rollback did not restore image")
    check(changed.artifact(2, "FinalBlit.color").stamp["execution"] == changed.frame(2)["evidence"]["execution"],
          "Capture belongs to a different graph execution")
    check(not Performance.summarize(changed)["eligible"], "Diagnostics were treated as a benchmark")
    check(changed.manifest["trigger"]["frame"] == 2, "Luma trigger missed the first changed frame")
    result = Runner.run(exe, root / "replay", replay=changed.path, until_frame=4)
    check(result["status"] == "passed" and result["frames"] == 5, result)
    check(result["reproduction"]["artifacts"]["compared"] == 1, "No GPU readback comparison")
    # The same texture is available at PostprocessParameters and AfterPass.
    at = "FinalBlit/PostprocessParameters"
    plan = Queries.plan(baseline, 0, ["FinalBlit.color"], [12, 12, 24, 32], at=at)
    Runner.run(exe, root / "inspection", replay=baseline.path, until_frame=0, inspect_plan=plan)
    inspected = Bundle(root / "inspection")
    check(inspected.saved == {0} and inspected.artifact(0, "FinalBlit.color", at).metadata["roi"]["width"] == 24,
          "First-frame inspection ROI failed")
    check(inspected.frame(0)["losslessSha256"] == baseline.frame(0)["losslessSha256"], "Inspection changed pixels")
    window = Runner.run_spec(exe, {**case, "saveFrames": "none", "validation": validation}, root / "window")
    check(window.saved == {1, 2, 3} and {p.stem for p in (window.path / "frames").glob("*.ppm")} == {"1", "2", "3"},
          "Wrong trigger window retained")
    check(all("losslessSha256" in r for r in window.rows), "Unretained frames cannot be verified")
    if validation:
        check(Queries.validation(window)["status"] == "passed", Queries.validation(window))
    keys = [{"frame": 0, "camera": {"eye": [0, 1, 3]}}, {"frame": 2, "camera": {"eye": [2, 1, 3]}},
            {"frame": 4, "camera": {"eye": [-2, 1, 3]}, "cut": True}]
    animated = Runner.run_spec(exe, {**case, "cameraKeys": keys, "events": [], "captures": []}, root / "animated")
    check([r["camera"]["eye"][0] for r in animated.rows] == [0, 1, 2, 2, -2, -2], "Incorrect camera key interpolation")
    check(animated.frame(4)["cutSerial"] != animated.frame(3)["cutSerial"], "Camera cut was ignored")
    benchmark = Runner.run_spec(exe, load_case("Benchmark"), root / "benchmark")
    check(benchmark.benchmark and not benchmark.saved and not (benchmark.path / "thumbnails").exists(), "Observer leak")
    perf = Performance.summarize(benchmark)
    check(perf["eligible"] and perf["timings"]["graphGpuMs"]["n"] == benchmark.count, perf)
    manifest = baseline.path / "manifest.json"
    baseline.manifest["inputs"]["graph"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(baseline.manifest), encoding="utf-8")
    reject(exe, "--replay", baseline.path, "--debug-bundle", root / "invalid-input", message="InputChanged")
    (changed.path / "case.json").write_text("{}", encoding="utf-8")
    reject(exe, "--replay", changed.path, "--debug-bundle", root / "invalid-case", message="Case digest mismatch")


def path_trace(exe, root):
    from AgentDebug import Inspect, Runner
    spec = load_case("CornellPath")
    run = Runner.run_spec(exe, spec, root / "trace")
    frame = spec["pathTrace"]["frame"]
    first = spec["seed"] + spec["warmup"] + frame
    for x, y in spec["pathTrace"]["pixels"]:
        path = Inspect.trace(run, frame, x, y, sample=1)
        check(path["submission"]["sampleFrame"] == first, "Seed did not reach the shader")
        check(path["maxAbsoluteError"] < 1e-5, "Reconstructed path radiance differs from GPU output")


def live(exe, ctl, root):
    from AgentDebug import Queries, Runner
    from AgentDebug.Bundle import Bundle
    from AgentDebug.Common import Problem

    case = load_case("Calibration")
    case["events"] = []
    case["captures"] = []
    case_file = root / "live.json"
    case_file.write_text(json.dumps(case), encoding="utf-8")
    target = root / "live"
    log = root / "live.log"
    with log.open("wb") as stream:
        proc = subprocess.Popen([exe, "--case", case_file, "--debug-bundle", target, "--debug-control",
                                 "--start-paused"], stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            while True:
                lines = log.read_bytes().splitlines()
                ready = next((line for line in lines if b'"event":"LookDevDebugControl"' in line and line.endswith(b"}")), None)
                if ready:
                    break
                check(time.monotonic() < deadline and proc.poll() is None, f"No debug session. {lines[-4:]}")
                time.sleep(.05)
            session = json.loads(ready)["session"]

            def request(method, **params):
                return Queries.live(ctl, proc.pid, session, method, params)["result"]

            def control(*args, valid=True):
                result = subprocess.run([ctl, "--pid", str(proc.pid), "--json", *args], capture_output=True, timeout=25)
                message = json.loads(result.stdout)
                check((result.returncode == 0) == valid and (message["status"] == "ok") == valid, message)
                return message.get("result")

            def paused_at(frame):
                deadline = time.monotonic() + 45
                while time.monotonic() < deadline:
                    state = request("playback.state")
                    if state["paused"] and state["nextFrame"] == frame and state["stepsRemaining"] == 0:
                        return
                    time.sleep(.02)
                raise RuntimeError(f"Step failed to stop at {frame}")

            paused_at(0)
            try:
                Queries.live(ctl, proc.pid, "wrong", "playback.resume")
            except Problem as error:
                check(error.code == "StaleSession", error)
            else:
                raise RuntimeError("Accepted stale session")
            key = "FinalBlit.calibrationPattern"
            check(key in control("settings", "list", "--prefix", "FinalBlit."), "Missing setting")
            control("settings", "set", key, "123", valid=False)
            control("playback", "step", "7", valid=False)
            control("playback", "step")
            paused_at(1)
            original = control("camera", "get")
            request("transaction.begin")
            request("camera.set", camera={"eye": [0, 5, -8]})
            request("settings.set", key="lighting.exposureEV100", value=1)
            control("settings", "set", key, "false")
            control("playback", "step", "2")
            paused_at(3)
            check(not request("settings.get", key=key)["value"], "Setting was not applied")
            control("transaction", "rollback")
            check(request("settings.get", key=key)["value"], "Rollback did not restore setting")
            check(request("camera.get") == original, "Rollback did not restore camera")
            control("transaction", "begin")
            control("transaction", "commit")
            control("history", "reset")
            control("playback", "resume")
            check(proc.wait(timeout=60) == 0, log.read_bytes()[-1600:])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    recorded = Bundle(target)
    first = recorded.frame(0)["losslessSha256"]
    check(first != recorded.frame(2)["losslessSha256"] and first == recorded.frame(3)["losslessSha256"],
          "Live changes did not reach the rendered frame")
    check([change["frame"] for change in recorded.case["events"]] == [1] * 4 + [3] * 4, "Unexpected event journal")
    result = Runner.run(exe, root / "live-replay", replay=target)
    check(result["status"] == "passed", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--ctl", type=Path)
    parser.add_argument("--arguments-only", action="store_true")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--path-trace", action="store_true")
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="Metallic debug ") as directory:
        root = Path(directory)
        if args.arguments_only:
            arguments(exe, root)
            print("LookDev debug argument checks passed")
            return 0
        try:
            from AgentDebug import Runner  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name not in {"numpy", "PIL", "scipy"}:
                raise
            print(f"{error}. Install Tools/AgentDebug/requirements.txt to run GPU tests.")
            return 77
        smoke(exe, root, args.validation)
        print("LookDev debug bundle, ROI, trigger, replay, cut and timing checks passed", flush=True)
        if args.path_trace:
            path_trace(exe, root)
            print("OpenPBR shader and GPU color agree at all requested pixels", flush=True)
        if args.ctl:
            live(exe, args.ctl.resolve(strict=True), root)
            print("Live session, step, rollback, commit and replay checks passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
