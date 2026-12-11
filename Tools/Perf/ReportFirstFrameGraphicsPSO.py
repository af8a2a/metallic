"""Compare native graphics PSO calls in two single-process editor smoke logs."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


MODE_MARKERS = {
    "[Startup] Full shader warmup scheduled on the rendering device": "full",
    "[Startup] Shader/PSO compilation follows active runtime requests": "skip",
}
SMOKE_START = "[Startup] Run requested "
FRAME_START = "[Smoke] Starting editor frame sequence"
FIRST_PRESENT = "[Smoke] Presented editor frame"
PIPELINE_MARKER = "[PipelineCreate] "
IMGUI_MARKER = "[ImGuiPipelineCreate] "
WARMUP_COMPLETE = "[Native shader warmup] complete "
GRAPHICS_PATHS = ("graphics", "external-graphics", "imgui-backend")
STARTUP_RUN = re.compile(
    r"smokeTest=true .* startupSample='(.*)' sceneOverride='(.*)' streamAssetOverride='(.*)'")
PIPELINE_HEADER = re.compile(r"(Begin|End) kind=([\w-]+) (.*)")
PSO_IDENTITY = r"pso=([0-9a-f]{16}) cache='.*' shader='(.*)' entry=(\S+)"
PSO_BEGIN = re.compile(PSO_IDENTITY + r" metadataHit=(?:true|false) cacheLockWaitMs=\d+\.\d+")
PSO_END = re.compile(PSO_IDENTITY + r" result=(-?\d+) nativeMs=\d+\.\d+ "
                     r"driverMs=(?:unknown|\d+\.\d+) cacheLockWaitMs=\d+\.\d+ "
                     r"feedbackValid=(?:true|false) nativeHit=(true|false|unknown) metadataHit=(?:true|false)")
IMGUI_BEGIN = re.compile(r"Begin count=([1-9]\d*)")
IMGUI_END = re.compile(r"End count=([1-9]\d*) result=(-?\d+)")


def pipeline_event(line):
    """Return action, identity, pipeline batch size, result, and reported cache hit."""
    if PIPELINE_MARKER in line:
        event = line.split(PIPELINE_MARKER, 1)[1]
        header = PIPELINE_HEADER.fullmatch(event)
        if not header:
            raise ValueError("malformed pipeline record header")
        action, path, payload = header.groups()
        if path not in GRAPHICS_PATHS[:2]:
            return None
        record = (PSO_BEGIN if action == "Begin" else PSO_END).fullmatch(payload)
        if not record:
            raise ValueError(f"malformed {path} {action} record")
        pso, shader, entry, *outcome = record.groups()
        return action, (path, pso, shader, entry), 1, int(outcome[0]) if outcome else None, bool(outcome and outcome[1] == "true")
    if IMGUI_MARKER in line:
        event = line.split(IMGUI_MARKER, 1)[1]
        if match := IMGUI_BEGIN.fullmatch(event):
            count = int(match[1])
            return "Begin", ("imgui-backend", count), count, None, False
        if match := IMGUI_END.fullmatch(event):
            count = int(match[1])
            return "End", ("imgui-backend", count), count, int(match[2]), False
        raise ValueError("malformed ImGui pipeline record")
    return None


def parse_log(lines, expected_mode):
    modes = []
    workload = None
    graphics_stages_skipped = None
    phase = "startup"
    pending = Counter()
    counts = {
        name: {path: dict(calls=0, requestedPipelines=0, nonSuccessCalls=0, reportedNativeCacheHits=0)
               for path in GRAPHICS_PATHS}
        for name in ("startup", "firstFrame")
    }
    frame_identities = Counter()

    for line_number, raw_line in enumerate(lines, 1):
        line = raw_line.rstrip()
        try:
            for marker, mode in MODE_MARKERS.items():
                if line.endswith(marker):
                    modes.append(mode)
            if SMOKE_START in line:
                match = STARTUP_RUN.fullmatch(line.split(SMOKE_START, 1)[1])
                if not match or workload is not None or phase != "startup":
                    raise ValueError("expected a single editor smoke startup record")
                workload = dict(zip(("sample", "sceneOverride", "streamAssetOverride"), match.groups()))
            if line.endswith(FRAME_START):
                if phase != "startup" or workload is None or modes != [expected_mode]:
                    raise ValueError(f"expected one frame-sequence marker after {expected_mode} smoke startup")
                if pending:
                    raise ValueError("graphics creation records cross the frame-sequence boundary")
                phase = "firstFrame"
            if line.endswith(FIRST_PRESENT):
                if phase != "firstFrame" or modes != [expected_mode]:
                    raise ValueError(f"first successful present is missing its {expected_mode} frame start")
                if pending:
                    raise ValueError("unfinished graphics creation records at first successful present")
                break
            if WARMUP_COMPLETE in line:
                skipped = re.search(r"\bgraphicsSkipped=(\d+)(?=\s|$)", line.split(WARMUP_COMPLETE, 1)[1])
                if not skipped or graphics_stages_skipped is not None or expected_mode != "full":
                    raise ValueError("invalid or unexpected native warmup completion record")
                graphics_stages_skipped = int(skipped[1])

            event = pipeline_event(line)
            if event is None:
                continue
            action, key, batch_size, result, cache_hit = event
            if action == "Begin":
                pending[key] += 1
                continue
            if not pending[key]:
                raise ValueError(f"{key[0]} End record has no matching Begin")
            pending[key] -= 1
            if not pending[key]:
                del pending[key]
            row = counts[phase][key[0]]
            row["calls"] += 1
            row["requestedPipelines"] += batch_size
            row["nonSuccessCalls"] += result != 0
            row["reportedNativeCacheHits"] += cache_hit
            if phase == "firstFrame" and key[0] != "imgui-backend":
                frame_identities[key] += 1
        except ValueError as error:
            raise ValueError(f"line {line_number}: {error}") from error
    else:
        raise ValueError("missing first successful editor present")

    return {
        "mode": expected_mode,
        "workload": workload,
        "graphicsStagesSkipped": graphics_stages_skipped,
        **{name: {"nativeGraphicsCalls": sum(row["calls"] for row in by_path.values()), "byPath": by_path}
           for name, by_path in counts.items()},
        "firstFramePSOs": [dict(path=path, pso=pso, shader=shader, entry=entry, calls=count)
                          for (path, pso, shader, entry), count in sorted(frame_identities.items())],
    }


def read_log(path, mode):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            return parse_log(stream, mode)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-log", type=Path, required=True)
    parser.add_argument("--skip-log", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        full = read_log(args.full_log, "full")
        skip = read_log(args.skip_log, "skip")
        if full["workload"] != skip["workload"]:
            raise ValueError("full and skip smoke logs name different startup workloads")
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"full": full, "skip": skip}, indent=2))


if __name__ == "__main__":
    main()
