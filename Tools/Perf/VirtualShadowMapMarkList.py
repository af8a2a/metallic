"""Replay the multi-light Mark experiment from this benchmark revision, or audit its packages offline."""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
from statistics import mean, median, stdev
from types import SimpleNamespace

import numpy as np

import VirtualShadowMapMarkTiles as tiles
from VirtualShadowMapAcceptance import digest, read, run, save


# Shadow table kinds in admission order. Disabled slots must never trigger the list.
LIGHTS = {"Mixed": [0, 0, 2, 1], "Point": [2], "LocalPair": [2, 1], "SunMoon": [0, 0],
          "Sponza": [0], "Dense": [0], "SkyExterior": [0], "Motion": [0, 0, 2, 1]}
TIMED = ["Mixed", "Sponza", "Dense", "SkyExterior", "SunMoon"]
PLAN = dict(
    shadowStartFrame=16,
    reason="Use a list only for multiple admitted lights. Single point faces must use the original grid.",
    layout={k: [len(v), len(v) + 5 * v.count(2)] for k, v in LIGHTS.items()},
    names=TIMED, diagnostics=list(LIGHTS), arms=["A", "repeat", "B"], order="ABBA" * 3,
    frames=96, warmup=32, renderer="per-face Mark; same binary for A and B",
    comparison="Three block log ratios of process medians. 95% Student-t intervals df=2. "
               "Inclusive window first Mark start to last Mark end. "
               "Require Mixed lower bound > 0% and each Shadows and graph lower bound >= -2%.",
    captures="Sponza and Mixed frames 32-63, controls 32, 40, 48, 56 and 63, "
             "every postwarmup frame checks counters, statistics and resolved budgets.",
    correctness="Exact depth, visibility, shadow, HDR, page sets and three primary counters. No threshold changes.",
)


def scene(output, name):
    source = Path("Asset/LookDev/OpenPbrDefault/OpenPbrVSMQuality.metallic_scene.json").resolve()
    doc = read(source)
    world = doc["world"]
    env = world["environment"]
    env["path"] = str((source.parent / env["path"]).resolve())
    if name == "SunMoon":
        doc["source"] = str(Path("Asset/Sponza/glTF/Sponza.gltf").resolve())
        world["lighting"]["lights"] = []
    else:
        doc["source"] = str((source.parent / doc["source"]).resolve())
        env["moon"]["enabled"] = env["sun"]["enabled"] = False
        if name == "Point":
            for light in world["lighting"]["lights"]:
                light["enabled"] = light["type"] == "point"
    path = output / f"{name}.metallic_scene.json"
    save(path, doc)
    return str(path)


def prepare(output):
    tiles.prepare_cases(output)
    save(output / "Protocol.json", PLAN)
    inputs = output / "inputs"
    for graph in ("Sponza.json", "LookDev.json"):
        shutil.copyfile(inputs / graph, output / graph)
    for name in LIGHTS:
        base = "Mixed" if 2 in LIGHTS[name] else "Sponza"
        custom = scene(output, name) if name in ("Point", "LocalPair", "SunMoon") else None
        for mode in ("diagnostic", "timing"):
            spec = read(inputs / f"{base}-{mode}.json")
            case, = spec["cases"]
            if custom:
                case["scene"] = custom
                case.pop("lighting", None)
                case.pop("environment", None)
            if name == "Dense":
                case["camera"]["center"] = [0, 0, 0]
            if name == "SkyExterior":
                case["camera"].update(eye=[17, 13, 0], center=[0, 12, 0])
            if name == "Motion":
                case.update(width=767, height=511, cameraMotion=dict(axis=0, period=32, amplitude=.23))
            if mode == "diagnostic" and name not in tiles.SCENES:
                case["captureFrames"] = [32, 40, 48, 56, 63]
            for arm in ("A", "B"):
                case["shadowProperties"].update(benchmarkMarkList=arm == "B", benchmarkPageSets=mode == "diagnostic")
                save(output / f"{name}-{mode}-{arm}.json", spec)


def profile(row, lights, faces, arm):
    spans = tiles.profile.profile_frame(row)
    sections, = [node["sections"] for node in row["nodes"] if node["name"] == "Shadows"]
    parents = [i for i, s in enumerate(sections) if s["name"] == "VSM mark"]
    dispatches = [i for i, s in enumerate(sections) if s["name"] == "VSM mark dispatch" and not s["cpuOnly"]]
    if spans["faceCount"] != faces or [sections[i]["parent"] for i in dispatches] != parents:
        raise ValueError("Expected one Mark dispatch per admitted face")
    builds = [i for i, s in enumerate(sections) if s["name"] == "VSM list generation" and not s["cpuOnly"]]
    if len(builds) != int(arm == "B" and lights > 1) or (builds and (
            sections[builds[0]]["parent"] != parents[0] or builds[0] >= dispatches[0])):
        raise ValueError("Only multi-light B must build one list before the first dispatch")
    window, = [s["gpuMs"] for s in sections if s["name"] == "VSM inclusive mark window" and not s["cpuOnly"]]
    return dict(window=window, mark=spans["markMs"], list=sum(sections[i]["gpuMs"] for i in builds),
                shadows=spans["shadowsMs"], graph=spans["graphMs"])


def workload(case):
    # The same view must survive the transition from diagnostic A/A/B to low-overhead timing.
    ignored = ("captureFrames", "shadowWorkDiagnostics", "synchronizationValidation")
    props = {k: v for k, v in case["shadowProperties"].items() if k not in ("benchmarkMarkList", "benchmarkPageSets")}
    return dict({k: v for k, v in case.items() if k not in ignored}, shadowProperties=props)


def package(output, exe, name, label, diagnostic):
    arm = "A" if label == "repeat" else label[-1]
    path = output / f"{name}-{label}"
    mode = "diagnostic" if diagnostic else "timing"
    manifest = output / f"{name}-{mode}-{arm}.json"
    if exe:
        run(SimpleNamespace(exe=exe, cases=manifest, output=path, runs=1, timeout=1800))
    _, [(_, report, data)] = tiles.profile.load_package(path)
    case, = data["cases"]
    identity = read(path / "Identity.json")
    reference = read(output / "Mixed-A/Identity.json")
    if any(identity[key] != reference[key] for key in ("sources", "binaries")):
        raise ValueError(f"Renderer changed in {path}")
    spec = read(manifest)
    expected, = spec["cases"]
    baseline, = read(output / f"{name}-diagnostic-A.json")["cases"]
    hashes = {digest(manifest), digest(output / expected["graph"])}
    messages = data["validationMessages"]
    props, = [n["properties"] for n in case["resolvedGraph"]["nodes"] if n["name"] == "Shadows"]
    if (set(identity["inputs"].values()) != hashes or read(path / "Cases.json") != spec or case["spec"] != expected
            or workload(expected) != workload(baseline) or data["mode"] != mode
            or props["benchmarkMarkList"] != (arm == "B") or props["benchmarkPageSets"] != diagnostic
            or props["unifiedMark"] or props["distantLightSinglePage"] or expected["shadowStartFrame"] != 16
            or data["validation"] != diagnostic or case["synchronizationValidation"] != diagnostic
            or messages["captureFailed"] or messages["count"] or messages["messages"]
            or data["performanceEligible"] == diagnostic or case["gpuWorkDiagnostics"] != diagnostic
            or not case["gpuProfileDiagnostics"] or case["temporalJitter"]
            or len(case["frames"]) != (64 if diagnostic else 96)):
        raise ValueError(f"Unexpected validation, inputs or profiling in {path}")
    log = (report.parent / "Process.log").read_text(encoding="utf-8", errors="replace")
    hashes = set(re.findall(r"\[VSMShader\] entry=vsmMarkMain spirvSHA256=([a-f0-9]{64})", log))
    if not hashes:
        raise ValueError(f"No Mark shader hashes in {path}")
    lights, faces = PLAN["layout"][name]
    samples = []
    for row in case["frames"]:
        if not diagnostic and row["timingEligible"] != (row["frame"] >= 32):
            raise ValueError(f"Timing eligibility differs in {path}")
        if row["frame"] < 16:
            if diagnostic and row["shadow"]["header"]["admittedCount"]:
                raise ValueError(f"Early shadow admission in {path}")
            continue
        if diagnostic:
            shadow = row["shadow"]
            kinds = [e["kind"] for e in shadow["entries"] if e["status"] == 1]
            if (kinds != LIGHTS[name] or shadow["header"]["admittedCount"] != lights
                    or shadow["gpuWork"]["version"] != 7 or not tiles.profile.work_frame(row, mode)["gpuWorkAvailable"]):
                raise ValueError(f"Unexpected admission or workload in {path}")
        sample = profile(row, lights, faces, arm)
        if row["frame"] >= 32:
            samples.append(sample)
    return case, report.parent, hashes, samples


def check_captures(case, path, faces):
    if [c["frame"] for c in case["captures"]] != case["spec"]["captureFrames"]:
        raise ValueError(f"Unexpected capture sequence in {path}")
    transitions = 0
    previous = None
    empty = []
    for capture in case["captures"]:
        shadow = case["frames"][capture["frame"]]["shadow"]
        pages = shadow["markPageSets"]
        if len(pages) != faces or sum(v["count"] for v in pages.values()) != shadow["totals"][0]:
            raise ValueError(f"Inconsistent page request counts in {path}")
        image = tiles.raw_images(capture, case, path)["VBuffer.depth"]
        depth = np.fromfile(path / image["file"], dtype="<f4").reshape(image["height"], image["width"])
        h, w = depth.shape
        padded = np.pad(depth != 0, ((0, -h % 8), (0, -w % 8)))
        occupied = padded.reshape(padded.shape[0] // 8, 8, padded.shape[1] // 8, 8).any(axis=(1, 3))
        empty.append(occupied.size - int(occupied.sum()))
        for entry in shadow["entries"]:
            if entry["status"] == 1 and entry["kind"] == 0:
                face, = [f for f in shadow["gpuWork"]["faces"] if f["lightIndex"] == entry["index"] and not f["face"]]
                if face["counters"]["markReceiverDispatches"] != int(padded.sum()):
                    raise ValueError(f"Directional receiver count differs from depth in {path}")
        if previous is not None:
            transitions += int((~previous & occupied).sum())
        previous = occupied
    return dict(emptyTiles=median(empty), transitions=transitions, captures=len(empty), faces=faces)


def diagnostics(output, exe, name):
    lights, faces = PLAN["layout"][name]
    for arm in PLAN["arms"]:
        case, path, shaders, _ = package(output, exe, name, arm, True)
        summary = check_captures(case, path, faces)
        if name == "Motion" and not summary["transitions"]:
            raise ValueError("Motion did not cover any empty-to-occupied transition")
        if arm == "A":
            reference, original = case, shaders
            continue
        tiles.verify_reference(reference, case)
        shared = arm == "B" and lights > 1
        if (shared and not original.isdisjoint(shaders)) or (not shared and original != shaders):
            raise ValueError(f"Unexpected Mark permutation in {path}")
        for a, b in zip(reference["frames"][32:], case["frames"][32:], strict=True):
            left, right = a["shadow"], b["shadow"]
            for key in ("markPageSets", "entries", "statistics", "budgetDiagnostics", "resolutionDiagnostics"):
                if left.get(key) != right.get(key):
                    raise ValueError(f"Frame {a['frame']} differs on {key} in {path}")
            for f, g in zip(left["gpuWork"]["faces"], right["gpuWork"]["faces"], strict=True):
                if any(f["counters"][k] != g["counters"][k] for k in tiles.MARK_COUNTS):
                    raise ValueError(f"Frame {a['frame']} differs on Mark counters in {path}")
    return summary


def savings(rows, metric):
    # Three independent ABBA blocks. Each observation is the log ratio of the two geometric means.
    ratios = []
    for i in range(0, len(rows), 4):
        a, b, c, d = (math.log(row[metric]) for row in rows[i:i + 4])
        ratios.append((b + c - a - d) / 2)
    center = mean(ratios)
    half = 4.3026527297 * stdev(ratios) / math.sqrt(3)
    return [100 * (1 - math.exp(r)) for r in (center + half, center, center - half)]


def timing(output, exe, name):
    rows = []
    versions = {}
    for i, arm in enumerate(PLAN["order"], 1):
        _, path, shaders, samples = package(output, exe, name, f"{i:02d}-{arm}", False)
        if len(samples) != 64 or versions.setdefault(arm, shaders) != shaders:
            raise ValueError(f"Unexpected frame count or shader change in {path}")
        rows.append(dict(arm=arm, **{k: 1000 * median(row[k] for row in samples) for k in samples[0]}))
    if (versions["A"] == versions["B"]) != (len(LIGHTS[name]) == 1):
        raise ValueError(f"Unexpected timing permutations for {name}")
    intervals = {k: savings(rows, k) for k in ("window", "mark", "shadows", "graph")}
    return dict(processMediansUs=rows, savings95Percent=intervals)


def replay(output, exe):
    if exe:
        prepare(output)
    if read(output / "Protocol.json") != PLAN:
        raise ValueError("Unexpected Mark experiment plan")
    checks = {name: diagnostics(output, exe, name) for name in LIGHTS}
    times = {name: timing(output, exe, name) for name in TIMED}
    passed = times["Mixed"]["savings95Percent"]["window"][0] > 0 and all(
        row["savings95Percent"][k][0] >= -2 for row in times.values() for k in ("shadows", "graph"))
    return dict(diagnostics=checks, timing=times, adopt=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--exe", type=Path, help="Run the benchmark MetallicRHITests build in a new directory")
    args = parser.parse_args()
    print(json.dumps(replay(args.directory.resolve(), args.exe), indent=2))
