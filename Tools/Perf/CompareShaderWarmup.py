"""Compare completed 4/8/12-worker MeasureShaderWarmup.py summaries offline."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import sys

from MeasureShaderWarmup import aggregate, compiler_environment, require

JOBS = (4, 8, 12)
MEMORY_FIELDS = ("peak_working_set_bytes", "peak_commit_bytes")


def positive_number(value):
    return type(value) in (int, float) and value > 0 and math.isfinite(value)


def process_wall(process, command, cwd):
    require(process["command"] == command and process["cwd"] == cwd,
            "Unexpected compiler command or working directory")
    require(process["timed_out"] is False and type(process["exit_code"]) is int and process["exit_code"] == 0,
            "Compiler process failed or timed out")
    wall = process["process_wall_seconds"]
    require(positive_number(wall), "Invalid complete-process wall time")
    return wall


def input_inventory(inputs, executable):
    files = inputs["files"]
    sources, binaries, slang = (inputs[key] for key in ("source_paths", "binary_paths", "slang_binaries"))
    require(all(isinstance(paths, list) and paths and all(isinstance(path, str) and path for path in paths)
                and len(paths) == len(set(paths)) for paths in (sources, binaries, slang)),
            "Missing or invalid source, binary or Slang inventory")
    require(isinstance(files, dict) and set(files) == set(sources) | set(binaries) and executable in binaries
            and all(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) for digest in files.values()),
            "Missing or invalid recorded input SHA-256 hashes")
    require(set(slang) == {path for path in binaries if "slang" in PureWindowsPath(path).name.lower()},
            "Recorded Slang inventory disagrees with binary inventory")
    return dict(files=files, sources=set(sources), binaries=set(binaries), slang=set(slang))


def process_memory(process):
    memory = process.get("memory")
    if memory is None:
        memory = {}
    require(isinstance(memory, dict), "Invalid process memory record")
    provider = memory.get("provider")
    require(provider is None or isinstance(provider, str), "Invalid memory provider")
    values = {field: memory.get(field) for field in MEMORY_FIELDS}
    require(all(value is None or (type(value) is int and value >= 0) for value in values.values()),
            "Invalid peak memory counter in bytes")
    return dict(provider=provider, **values)


def qualify(summary, seen_caches):
    require(type(summary["schema_version"]) is int and summary["schema_version"] == 1,
            "Expected MeasureShaderWarmup schema version 1")
    require(summary["status"] == "passed", "Measurement did not complete with status=passed")
    jobs, repeats, threshold = (summary[key] for key in ("jobs", "repeats", "threshold_seconds"))
    require(type(jobs) is int and jobs in JOBS, "Expected a 4-, 8- or 12-worker measurement")
    require(type(repeats) is int and repeats > 0, "Invalid repeat count")
    require(positive_number(threshold), "Invalid threshold_seconds")

    environment = summary["environment"]
    require(isinstance(environment, dict) and environment.keys() == compiler_environment({}).keys()
            and all(value is None or isinstance(value, str) for value in environment.values()),
            "Missing or invalid recorded compiler environment")
    # --jobs is explicit for timed runs; the compiler ignores the env override for --jobs and --list.
    environment = {key: value for key, value in environment.items() if key != "METALLIC_SHADER_WARMUP_JOBS"}
    host = summary["host"]
    require(all(isinstance(host[key], str) and host[key] for key in ("platform", "python")),
            "Missing recorded platform or Python version")

    catalog = summary["catalog"]
    require(isinstance(catalog, list) and len(catalog) >= max(JOBS), "Catalog is too small for a 4/8/12 comparison")
    require(all(type(row["index"]) is int and row["index"] == index and
                type(row["total"]) is int and row["total"] == len(catalog) and
                isinstance(row["request"], str) and row["request"] and isinstance(row["define_text"], str)
                for index, row in enumerate(catalog, 1)), "Invalid or incomplete full catalog")

    executable, inputs = summary["executable"], summary["inputs"]
    inventory = input_inventory(inputs, executable)
    listing = summary["catalog_process"]
    cwd = listing["cwd"]
    process_wall(listing, [executable, "--list", "--debug-mode", "disabled"], cwd)
    # Interpret paths using the recording OS, not the OS doing the comparison.
    path_type = PureWindowsPath if PureWindowsPath(executable).is_absolute() else PurePosixPath
    output = path_type(inputs["excluded_output_directory"])
    require(all(path.is_absolute() and ".." not in path.parts for path in (path_type(executable), path_type(cwd), output)),
            "Expected absolute recorded executable, working and output directories")

    runs = summary["runs"]
    require(isinstance(runs, list) and len(runs) == repeats, "Incomplete repeat set")
    rows = []
    for repeat, run in enumerate(runs):
        require(type(run["repeat"]) is int and run["repeat"] == repeat, "Missing, duplicated or reordered repeats")
        cache = run["cache_directory"]
        cache_path = path_type(cache)
        require(cache_path == output / f"cache-{repeat:02}" and cache_path not in seen_caches,
                "Expected a distinct recorded cold cache per run")
        seen_caches.add(cache_path)
        process = run["process"]
        wall = process_wall(process, [executable, "--cache-dir", cache, "--jobs", str(jobs), "--debug-mode", "disabled"], cwd)
        for key, expected in (("workers", jobs), ("requests", len(catalog)), ("existing_cache_hits", 0), ("failures", 0)):
            require(type(run[key]) is int and run[key] == expected, f"Run {repeat} has unexpected {key}")
        rows.append(dict(repeat=repeat, process_wall_seconds=wall, memory=process_memory(process)))

    stats = aggregate(runs, threshold)
    require(summary["goal_reached"] is stats["goal_reached"]
            and summary["aggregate"]["goal_reached"] is stats["goal_reached"]
            and all(summary["aggregate"][key] == stats[key] for key in ("count", "min_seconds", "median_seconds", "max_seconds")),
            "Recorded aggregate disagrees with complete-process wall times and threshold")
    peaks = {}
    for field in MEMORY_FIELDS:
        values = [row["memory"][field] for row in rows if row["memory"][field] is not None]
        peaks[field] = dict(recorded_runs=len(values), max_bytes=max(values, default=None))
    comparable = dict(input_inventory=inventory, executable=executable, working_directory=cwd, catalog=catalog,
                      compiler_environment=environment, recorded_host_metadata=host, repeats=repeats, threshold_seconds=threshold)
    return comparable, dict(jobs=jobs, status=summary["status"], goal_reached=stats["goal_reached"],
                            process_wall_seconds=stats, observed_memory_peaks=peaks, runs=rows)


def compare(paths):
    by_jobs = {}
    baseline = None
    seen_caches = set()
    for path in paths:
        try:
            comparable, result = qualify(json.loads(path.read_text(encoding="utf-8")), seen_caches)
            if baseline is None:
                baseline = comparable
            else:
                for field, value in comparable.items():
                    require(value == baseline[field], f"Recorded {field} differs between summaries")
            jobs = result["jobs"]
            require(jobs not in by_jobs, f"Duplicate {jobs}-worker summary")
            by_jobs[jobs] = dict(summary=str(path), **result)
        except KeyError as error:
            raise ValueError(f"{path}: missing required field {error}") from error
        except (OSError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{path}: {error}") from error
    require(set(by_jobs) == set(JOBS), "Supply one completed summary each for 4, 8 and 12 workers")
    return dict(status="passed", threshold_seconds=baseline["threshold_seconds"],
                requests=len(baseline["catalog"]), recorded_host_metadata=baseline["recorded_host_metadata"],
                host_scope="Matching platform and Python metadata do not establish same-host collection.",
                timing_scope="Complete compiler-process wall time; the preparation listing is excluded. "
                             "Only the SPIR-V cache was cold. Overlapping worker phase sums are not wall time.",
                comparisons=[by_jobs[jobs] for jobs in JOBS])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs=3, type=Path, metavar="SUMMARY_JSON",
                        help="the three completed summary.json files, in any order")
    args = parser.parse_args(argv)
    try:
        report = compare(args.summaries)
        print(json.dumps(report, indent=2, allow_nan=False))
    except ValueError as error:
        print(f"Cannot compare shader warmup summaries: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
