"""Measure one compute request in fresh processes with controlled application caches."""

import argparse
import hashlib
import math
import os
from pathlib import Path

import RunShaderPipelineDriver as driver


# A cold run populates both caches. Only shader-and-pso-loaded opens the .pso.
# A metadata match alone says nothing about native reuse.
CONDITIONS = ("cold", "shader-hit", "shader-and-pso-loaded")


def duration(source, key):
    value = source.get(key)
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {key}")
    return value


def measure(report, process, condition, expected_identity=None, *, driver_cache=None):
    sample = driver.single_sample(report, native=True)
    config = report["configuration"]
    pipeline = sample["pipeline"]
    if (condition not in CONDITIONS or sample.get("execution_model") != 5
            or config["compile_only"] or config["compute_backend"] != "pipeline"
            or config["shader_cache"] != "reuse" or config["mode"] != "serial"
            or config["pipeline_cache"] != ("empty" if condition == "shader-hit" else "reuse")):
        raise ValueError("expected one serial compute pipeline with the selected cache policy")
    if config["validation"] and not report["device"]["validation_active"]:
        raise ValueError("requested validation is unavailable")
    if report["environment"].get(driver.CACHE_ENVIRONMENT) != driver_cache:
        raise ValueError("driver cache control does not match the requested condition")
    identity = dict(shader=driver.shader_identity(report, sample), pso_hash=pipeline["pso_hash"],
                    postprocess=sample["effective_spirv_postprocess"],
                    postprocess_tool=config["spirv_postprocess_tool_version"],
                    device=report["device"], environment=report["environment"])
    if expected_identity is not None and identity != expected_identity:
        raise ValueError("request, SPIR-V, PSO, compiler, device or environment drift")
    cold = condition == "cold"
    hit = not cold
    loaded = condition == "shader-and-pso-loaded"
    phases = sample["compilation_phases"]
    if (sample["shader_cache_hit"] is not hit or phases["cache_hit"] is not hit
            or phases["compiler_executed"] is not cold or pipeline["metadata_hit"] is not loaded):
        raise ValueError(f"unexpected shader or pipeline cache state for {condition}")
    if cold and phases["compiler_reported_timing_available"] is not True:
        raise ValueError("Slang SDK did not report compiler timing")
    data = dict(compile_wall_ms=duration(sample, "compile_wall_ms"),
                native_create_ms=duration(pipeline, "native_create_ms"),
                pipeline_wall_ms=duration(sample, "pipeline_wall_ms"),
                process_wall_ms=duration(process, "process_wall_ms"))
    for key in ("code_generation_ms", "compiler_reported_downstream_ms", "postprocess_ms"):
        data[key] = duration(phases, key) if cold else None
    return identity, dict(condition=condition, shader_cache_hit=sample["shader_cache_hit"],
                          metadata_hit=pipeline["metadata_hit"], native_cache_hit=pipeline["native_cache_hit"],
                          measurements=data)


def summarize(runs):
    return {condition: {
        key: driver.timings([row["measurements"][key] for row in runs
                             if row["condition"] == condition and row["measurements"][key] is not None])
        for key in runs[0]["measurements"]} for condition in CONDITIONS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--request-index", type=int, required=True)
    parser.add_argument("--compute-variant", type=int, default=0)
    parser.add_argument("--runs", type=int, default=3, help="independent processes per condition")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--descriptor-mode", choices=("mapped", "native"), required=True)
    parser.add_argument("--driver-cache", choices=("enabled", "disabled"),
                        help="request the Vulkan internal cache diagnostic (default leaves device creation unchanged)")
    parser.add_argument("--slang-optimization", choices=("O0", "O1", "O2", "O3"), default="O1")
    parser.add_argument("--spirv-postprocess", choices=("none", "dead-branches", "slang-dead-branches"), default="none")
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    if min(args.request_index, args.compute_variant) < 0 or args.runs < 3 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("use nonnegative indices, at least three runs and a positive timeout")
    executable = args.executable.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    common = [str(executable), "--request-index", str(args.request_index),
              "--compute-variant", str(args.compute_variant), "--iterations", "1",
              "--shader-cache", "reuse", "--descriptor-mode", args.descriptor_mode,
              "--slang-optimization", args.slang_optimization, "--spirv-postprocess", args.spirv_postprocess]
    if args.validation:
        common.append("--validation")
    environment = {k: v for k, v in os.environ.items() if not k.upper().startswith("METALLIC_")}
    if args.driver_cache:
        environment[driver.CACHE_ENVIRONMENT] = args.driver_cache
    summary = dict(schema_version=1, status="running", runs=[],
                   driver_cache=args.driver_cache or "default",
                   executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
                   scope="One compute request per process. No dispatch, image or application startup measurement.",
                   caveats=["Only the selected Vulkan cache control applies. OS and other driver state may be warm.",
                            "Compiler wall, code generation and SDK downstream overlap. Never sum them.",
                            "Loading PSO metadata does not prove a native hit. Check native_cache_hit separately."])
    path = output / "summary.json"
    driver.save(path, summary)
    try:
        for index in range(args.runs):
            cache = output / f"cache-{index:02d}"
            # Reverse warm controls on alternating rounds to expose order effects.
            conditions = CONDITIONS if index % 2 == 0 else (CONDITIONS[0], *reversed(CONDITIONS[1:]))
            for condition in conditions:
                destination = output / f"{index:02d}-{condition}"
                command = common + ["--cache-dir", str(cache), "--output-dir", str(destination),
                                    "--pipeline-cache", "empty" if condition == "shader-hit" else "reuse"]
                print(destination.name, flush=True)
                process, report = driver.run_process(command, environment, destination, args.timeout)
                identity, row = measure(report, process, condition, summary.get("identity"), driver_cache=args.driver_cache)
                if (identity["shader"]["request"]["index"] != args.request_index
                        or identity["shader"]["compute_variant"]["index"] != args.compute_variant
                        or identity["shader"]["descriptor_mode"] != args.descriptor_mode
                        or identity["shader"]["slang_optimization"] != args.slang_optimization
                        or identity["postprocess"] != args.spirv_postprocess):
                    raise ValueError("effective shader configuration did not match the command")
                summary["identity"] = identity
                summary["runs"].append(dict(row, round=index, process=process, report=str(destination / "report.json")))
                driver.save(path, summary)
        if hashlib.sha256(executable.read_bytes()).hexdigest() != summary["executable_sha256"]:
            raise ValueError("benchmark executable changed during the run")
        summary.update(status="passed", timings=summarize(summary["runs"]))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        summary.update(status="failed", error=str(error))
        driver.save(path, summary)
        parser.exit(1, f"{error}\nEvidence: {path}\n")
    driver.save(path, summary)
    print(path)


if __name__ == "__main__":
    main()
