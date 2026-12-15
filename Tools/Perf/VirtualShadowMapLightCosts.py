"""Replay one Sun or one spot on the same OpenPBR geometry and report shares of Shadows GPU time."""
import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import PrepareVirtualShadowMapAcceptance as prepare
import VirtualShadowMapGPUProfile as profile
from VirtualShadowMapAcceptance import ROOT, digest, read, run, save


LIGHT_KIND = {"Sun": 0, "Spot": 1}  # VirtualShadowMapLightEntry.kind
ORDER = ("Sun", "Spot", "Spot", "Sun") * 3
STAGES = ("mark", "build", "projection")
COUNTERS = ("projectionReceivers", "markSamplePositions", "projectionRays")


def prepare_inputs(out):
    prepare.prepare(SimpleNamespace(output=out, frames=96, mode="timing", case=["LookDev"], motion=0, core_only=True))
    graph = read(out / "LookDev.json")
    case = read(out / "LookDevCases.json")["cases"][0]
    asset = ROOT / "Asset/LookDev/OpenPbrDefault"
    scene = read(asset / "OpenPbrVSMSun.metallic_scene.json")
    scene["source"] = (asset / scene["source"]).as_posix()
    env = scene["world"]["environment"]
    env["path"] = (asset / env["path"]).resolve().as_posix()
    sun = env["sun"]
    # Match the Sun direction and approximate angular radius at (0, 1, 0).
    # Scale intensity by squared distance before cone and range attenuation.
    spot = dict(name="Spot", type="spot", enabled=True, color=sun["color"], direction=sun["direction"],
                intensity=9 * sun["illuminance"], intensityUnit="candela", range=8, sourceRadius=0.01395,
                innerConeAngle=0.35, outerConeAngle=0.7,
                position=[v - 3 * d for v, d in zip([0, 1, 0], sun["direction"])])
    # The acceptance manifest can force a Sun independently of the scene file.
    del case["lighting"], case["environment"]
    case.update(temporalJitter=False, shadowProperties={"benchmarkGPUProfile": True})
    for arm in LIGHT_KIND:
        source = deepcopy(scene)
        if arm == "Spot":
            source["world"]["environment"]["sun"]["enabled"] = False
            source["world"]["lighting"]["lights"] = [spot]
        path = out / f"{arm}.metallic_scene.json"
        save(path, source)
        for node in graph["nodes"]:
            if node["name"] in ("VBuffer", "Deferred"):
                node["properties"]["path"] = path.as_posix()
        save(out / f"{arm}.json", graph)
        for mode in ("diagnostic", "timing"):
            diagnostic = mode == "diagnostic"
            settings = dict(case, id=arm, scene=path.as_posix(), graph=f"{arm}.json",
                            synchronizationValidation=diagnostic, shadowWorkDiagnostics=diagnostic)
            if diagnostic:
                settings["captureFrames"] = [31, 47]
            save(out / f"{arm}-{mode}.json", dict(version=1, mode=mode, frames=48 if diagnostic else 96,
                                                 warmupFrames=32, cases=[settings]))


def check_light(frame, arm):
    shadow = frame["shadow"]
    admitted = [entry for entry in shadow["entries"] if entry["status"] == 1]
    if len(admitted) != 1 or admitted[0]["kind"] != LIGHT_KIND[arm] or admitted[0]["faceCount"] != 1:
        raise ValueError(f"{arm} frame {frame['frame']}: expected one admitted {arm} face")
    work = profile.work_frame(frame, "diagnostic")
    if not work["gpuWorkAvailable"] or not work["projectionReceivers"] or not work["projectionRays"]:
        raise ValueError(f"{arm} frame {frame['frame']}: missing filtered receiver work")
    return {key: work[key] for key in COUNTERS}


def summarize(rows):
    # Use each frame's owning span, including the allocator, raster and unclassified work.
    if not rows or any(row["shadowsMs"] <= 0 for row in rows):
        raise ValueError("Expected positive Shadows spans after warmup")
    result = {key: median(row[key] for row in rows) for key in ("graphMs", "shadowsMs")}
    for stage in STAGES:
        key = stage + "Ms"
        result[key] = median(row[key] for row in rows)
        result[stage + "Percent"] = median(100 * row[key] / row["shadowsMs"] for row in rows)
    return result


def measure(package, arm, mode):
    _, captures = profile.load_package(package)
    (_, _, data), = captures
    case, = data["cases"]
    diagnostic = mode == "diagnostic"
    if (case["id"] != arm or data["mode"] != mode or data["validation"] != diagnostic
            or case["gpuWorkDiagnostics"] != diagnostic or case["synchronizationValidation"] != diagnostic
            or not case["gpuProfileDiagnostics"] or case["temporalJitter"] or case["enableStreamline"]):
        raise ValueError(f"Unexpected workload or instrumentation in {package}")
    rows = []
    for frame in case["frames"]:
        row = profile.profile_frame(frame, require_projection_details=True)
        if (row["faceCount"] != 1 or not frame["extentObservedThisFrame"]
                or (frame["actualRenderWidth"], frame["actualRenderHeight"]) != (768, 512)):
            raise ValueError(f"Unexpected face count or render extent in {package}")
        if frame["warmup"]:
            continue
        if diagnostic:
            rows.append(check_light(frame, arm))
        elif frame["timingEligible"]:
            rows.append(row)
        else:
            raise ValueError(f"Ineligible post-warmup frame in {package}")
    if diagnostic:
        return {key: median(row[key] for row in rows) for key in COUNTERS}
    return summarize(rows)


def input_hashes(inputs):
    scene = read(inputs / "Sun.metallic_scene.json")
    gltf = Path(scene["source"])
    asset = read(gltf)
    paths = [gltf, Path(scene["world"]["environment"]["path"]), *gltf.parent.glob(gltf.name + ".*bin"),
             *inputs.glob("*.json")]
    paths.extend(gltf.parent / item["uri"] for kind in ("buffers", "images") for item in asset.get(kind, [])
                 if "uri" in item and not item["uri"].startswith("data:"))
    return {p.as_posix(): digest(p) for p in sorted(paths)}


def replay(exe, output):
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    prepare_inputs(inputs)

    def capture(arm, mode, name):
        package = output / name
        run(SimpleNamespace(exe=exe, cases=inputs / f"{arm}-{mode}.json", output=package, runs=1, timeout=1800))
        return measure(package, arm, mode)

    diagnostics = {arm: capture(arm, "diagnostic", f"check-{arm}") for arm in ("Spot", "Sun")}
    # Diagnostic runs can populate the meshlet cache on a fresh checkout.
    hashes = input_hashes(inputs)
    save(output / "Inputs.json", hashes)
    processes = {arm: [] for arm in LIGHT_KIND}
    for index, arm in enumerate(ORDER, 1):
        processes[arm].append(capture(arm, "timing", f"{index:02d}-{arm}"))
    baseline = read(output / "check-Spot/Identity.json")
    for path in output.glob("*/Identity.json"):
        identity = read(path)
        if any(identity[key] != baseline[key] for key in ("sources", "binaries")):
            raise ValueError(f"Sources or binaries differ in {path}")
    if input_hashes(inputs) != hashes:
        raise ValueError("Scene, graph or asset changed during replay")
    save(output / "LightCosts.json", results(diagnostics, processes))


def results(diagnostics, processes):
    summary = {}
    for arm, rows in processes.items():
        summary[arm] = {}
        for key in rows[0]:
            values = [row[key] for row in rows]
            summary[arm][key] = dict(median=median(values), low=min(values), high=max(values))
    return dict(order=ORDER, diagnostics=diagnostics, processes=processes, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.exe, args.output.resolve())
