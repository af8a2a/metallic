"""Measure removable per-face VSM Mark groups on fixed Sponza and mixed-light views."""
import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np

import PrepareVirtualShadowMapAcceptance as prepare
import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapGPUProfile as profile
from VirtualShadowMapLODSelfShadow import raw_images


# Freeze the decision before any preview runs. These percentages have different denominators.
ORIGINAL_POLICY = {
    "X": 10, "xUnit": "percent of Mark GPU time attributable to empty group preparation",
    "xEvidence": "unavailable without an isolated counterfactual, never infer from counts",
    "Y": 25, "yUnit": "percent of original Mark groups removable after one list-building group per view tile",
    "yFormula": "100 * (emptyTiles * faces - tiles) / (tiles * faces)",
    "decision": "Per view, propose an A/B only if X or Y is met. Only Y is directly testable in this replay.",
    "scope": "Fixed 768x512, reversed Z, 8x8, default per-face Mark, one face per dispatch, no distant single page",
    "diagnostic": "One 64-frame process per scene. Capture D32 and v7 work for frames 32..63, median over all 32.",
    "timing": "Three separate 96-frame processes per scene, warmup 32. Mark spans only for context.",
    "order": ["Sponza", "Mixed", "Mixed", "Sponza", "Sponza", "Mixed"],
    "limits": "Group counts exclude scan, barriers, indirect setup and list traffic. No time saving or adoption claim.",
}
POLICY = dict(ORIGINAL_POLICY, shadowStartFrame=16, diagnosticsPerView=2,
              diagnostic="Two 64-frame processes per view. Compare frames 32..63 before timing.")
SCENES = {"Sponza": "Sponza", "Mixed": "LookDev"}
MARK_COUNTS = ("markReceiverDispatches", "markSamplePositions", "markLevelTests")


def prepare_cases(output):
    output.mkdir(parents=True, exist_ok=False)
    acceptance.save(output / "Budget.json", POLICY)
    inputs = output / "inputs"
    prepare.prepare(SimpleNamespace(output=inputs, frames=96, mode="timing",
                                    case=list(SCENES.values()), motion=0, core_only=True))
    for name, source in SCENES.items():
        case = acceptance.read(inputs / f"{source}Cases.json")["cases"][0]
        case["shadowStartFrame"] = POLICY["shadowStartFrame"]
        if name == "Mixed":
            # Keep the scene's Sun, Moon, point and spot instead of forcing a single Sun.
            del case["lighting"], case["environment"]
        case.update(id=name, temporalJitter=False, shadowProperties={
            "benchmarkGPUProfile": True, "unifiedMark": False, "distantLightSinglePage": False})
        for mode in ("diagnostic", "timing"):
            diagnostic = mode == "diagnostic"
            settings = dict(case, synchronizationValidation=diagnostic, shadowWorkDiagnostics=diagnostic)
            if diagnostic:
                settings["captureFrames"] = list(range(32, 64))
            spec = dict(version=1, mode=mode, frames=64 if diagnostic else 96, warmupFrames=32, cases=[settings])
            acceptance.save(inputs / f"{name}-{mode}.json", spec)


def count_tiles(depth, lights, faces):
    """Count group initializations before light-domain rejection, including partial edge groups."""
    height, width = depth.shape
    if not width or not height or not np.all(np.isfinite(depth) & (depth >= 0) & (depth <= 1)):
        raise ValueError("Expected finite, normalized receiver depth")
    # Reversed Z. The one-pixel halo supports normals but contributes no center lanes.
    valid = np.pad(depth != 0, ((0, -height % 8), (0, -width % 8)))
    occupied = valid.reshape(valid.shape[0] // 8, 8, valid.shape[1] // 8, 8).any(axis=(1, 3))
    tiles = occupied.size
    empty = tiles - int(np.count_nonzero(occupied))
    groups = tiles * faces
    # A single shared list still needs a producer dispatch covering the whole view.
    net = empty * faces - tiles
    # Keep the original Y estimate comparable. A six-face point light alone never builds the gated list.
    multi_light_net = net if lights > 1 else 0
    return dict(receivers=int(np.count_nonzero(valid)), tiles=tiles, empty=empty, emptyPercent=100 * empty / tiles,
                lights=lights, faces=faces, groups=groups, emptyGroups=empty * faces,
                crossLightRepeats=tiles * (lights - 1), sameLightExtraFaces=tiles * (faces - lights),
                repeatedPercent=100 * (groups - tiles) / groups, netGroups=net, netPercent=100 * net / groups,
                multiLightNetGroups=multi_light_net, multiLightNetPercent=100 * multi_light_net / groups)


def mark_frame(frame, faces):
    if not frame["extentObservedThisFrame"] or (frame["actualRenderWidth"], frame["actualRenderHeight"]) != (768, 512):
        raise ValueError("Unexpected Mark extent")
    spans = profile.profile_frame(frame)
    shadows, = [node for node in frame["nodes"] if node["name"] == "Shadows"]
    sections = shadows["sections"]
    if any(s["name"] == "VSM list generation" for s in sections):
        raise ValueError("Unexpected tile list generation in the per-face grid baseline")
    dispatches = [s["parent"] for s in sections if s["name"] == "VSM mark dispatch" and not s["cpuOnly"]]
    parents = [i for i, s in enumerate(sections) if s["name"] == "VSM mark"]
    if spans["faceCount"] != faces or dispatches != parents or spans["markMs"] <= 0:
        raise ValueError("Expected one per-face Mark dispatch per admitted face")
    return spans["markMs"]


def diagnostic_frame(frame, depth, name):
    work = profile.work_frame(frame, "diagnostic")
    shadow = frame["shadow"]
    if not work["gpuWorkAvailable"] or shadow["gpuWork"]["version"] != 7:
        raise ValueError("Expected per-face v7 Mark counters")
    # Disabled celestial slots and unused point faces still occupy readback rows.
    active = [entry for entry in shadow["entries"] if entry["status"] == 1]
    expected = {"Sponza": [0], "Mixed": [0, 0, 1, 2]}[name]
    if ([entry["index"] for entry in shadow["entries"]] != list(range(shadow["header"]["count"]))
            or len(active) != shadow["header"]["admittedCount"] or shadow["header"]["budgetDroppedCount"]
            or sorted(entry["kind"] for entry in active) != expected):
        raise ValueError(f"Unexpected admitted light set for {name}")
    if any(entry["faceCount"] != (6 if entry["kind"] == 2 else 1) for entry in active):
        raise ValueError("Unexpected point or single-face light layout")
    faces = sum(entry["faceCount"] for entry in active)
    mark_frame(frame, faces)
    counts = count_tiles(depth, len(active), faces)
    per_face = {(face["lightIndex"], face["face"]): face["counters"]["markReceiverDispatches"]
                for face in shadow["gpuWork"]["faces"]}
    expected_faces = {(entry["index"], side) for entry in active for side in range(entry["faceCount"])}
    if not expected_faces <= per_face.keys() or any(v for k, v in per_face.items() if k not in expected_faces):
        raise ValueError("Missing Mark face or work from an inactive face")
    for entry in active:
        receivers = sum(per_face[entry["index"], side] for side in range(entry["faceCount"]))
        if not receivers or (entry["kind"] == 0 and receivers != counts["receivers"]):
            raise ValueError(f"{name} frame {frame['frame']}: receiver mismatch for light {entry['index']}")
    return dict(frame=frame["frame"], **counts, **{k: work[k] for k in MARK_COUNTS})


def analyze_view(case, directory):
    captures = case["captures"]
    if [item["frame"] for item in captures] != list(range(32, 64)):
        raise ValueError("Require exactly the final 32 depth captures in frame order")
    rows = []
    for capture in captures:
        frame = case["frames"][capture["frame"]]
        image = raw_images(capture, case, directory)["VBuffer.depth"]
        shape = image["height"], image["width"]
        if shape != (frame["actualRenderHeight"], frame["actualRenderWidth"]):
            raise ValueError("Depth and Mark extents differ")
        depth = np.fromfile(directory / image["file"], dtype="<f4").reshape(shape)
        rows.append(diagnostic_frame(frame, depth, case["id"]))
    metrics = {key: median(row[key] for row in rows) for key in rows[0] if key != "frame"}
    return dict(frames=rows, medians=metrics, emptySetupTimePercent=None,
                proposeAB=metrics["netPercent"] >= POLICY["Y"])


def verify_shadow_start(case, expected):
    if case["spec"].get("shadowStartFrame") != expected:
        raise ValueError("Unexpected shadow start")
    if expected is not None:
        lights = {"Sponza": 1, "Mixed": 4}[case["id"]]
        for row in case["frames"]:
            if row["shadow"]["header"]["admittedCount"] != (lights if row["frame"] >= expected else 0):
                raise ValueError(f"Frame {row['frame']}: {case['id']} shadow admission differs from the warmup plan")


def verify_reference(left, right):
    """Require exact image and workload witnesses, not just identical medians."""
    for x, y in zip(left["captures"], right["captures"], strict=True):
        i = x["frame"]
        if i != y["frame"]:
            raise ValueError("Different reference capture frames")
        for resource in x["rawImages"]:
            if x["rawImages"][resource]["rawSha256"] != y["rawImages"][resource]["rawSha256"]:
                raise ValueError(f"Frame {i}: different {resource} image")
        a, b = (case["frames"][i]["shadow"] for case in (left, right))
        for key in ("entries", "resolutionDiagnostics", "budgetDiagnostics", "statistics"):
            if a[key] != b[key]:
                raise ValueError(f"Frame {i}: different {key}")
        for f, g in zip(a["gpuWork"]["faces"], b["gpuWork"]["faces"], strict=True):
            if (f["lightIndex"], f["face"]) != (g["lightIndex"], g["face"]):
                raise ValueError(f"Frame {i}: different shadow faces")
            for key in MARK_COUNTS:
                if f["counters"][key] != g["counters"][key]:
                    raise ValueError(f"Frame {i}: different {key} on light {f['lightIndex']} face {f['face']}")


def schedule(policy=POLICY):
    for name in SCENES:
        yield f"check-{name}", name, "diagnostic"
        if policy.get("diagnosticsPerView") == 2:
            yield f"repeat-{name}", name, "diagnostic"
    for index, name in enumerate(POLICY["order"], 1):
        yield f"{index}-{name}", name, "timing"


def load_case(package, name, mode):
    _, captures = profile.load_package(package)
    (_, path, data), = captures
    case, = data["cases"]
    diagnostic = mode == "diagnostic"
    if diagnostic:
        validation = data["validationMessages"]
        if validation["captureFailed"] or validation["count"] or validation["messages"]:
            raise ValueError(f"Missing or nonempty validation log in {package}")
    inputs = package.parent / "inputs"
    spec = inputs / f"{name}-{mode}.json"
    expected = acceptance.read(spec)
    graph = f"{SCENES[name]}.json"
    identity = acceptance.read(package / "Identity.json")
    # Keep evidence portable. Compare file contents, not absolute capture paths.
    hashes = {acceptance.digest(spec), acceptance.digest(inputs / graph)}
    if case["spec"]["graph"] != graph or set(identity["inputs"].values()) != hashes:
        raise ValueError(f"Graph or manifest hash mismatch in {package}")
    if (acceptance.read(package / "Cases.json") != expected or case["spec"] != expected["cases"][0]
            or case["id"] != name or data["mode"] != mode or data["validation"] != diagnostic
            or case["synchronizationValidation"] != diagnostic or case["gpuWorkDiagnostics"] != diagnostic
            or case["temporalJitter"] or case["enableStreamline"] or not case["gpuProfileDiagnostics"]):
        raise ValueError(f"Unexpected workload or instrumentation in {package}")
    shadows, = [node for node in case["resolvedGraph"]["nodes"] if node["name"] == "Shadows"]
    properties = shadows["properties"]
    if (not properties["enabled"] or properties["unifiedMark"] or properties["distantLightSinglePage"]
            or len(case["frames"]) != (64 if diagnostic else 96)
            or any(row["warmup"] != (row["frame"] < 32) for row in case["frames"])):
        raise ValueError(f"Expected fixed per-face Mark with 32 warmup frames in {package}")
    return case, path.parent, identity


def report(output, *, diagnostics_only=False):
    policy = acceptance.read(output / "Budget.json")
    if policy not in (POLICY, ORIGINAL_POLICY):
        raise ValueError("Mark tile thresholds or sampling plan changed")
    baseline = acceptance.read(output / "check-Sponza/Identity.json")
    workloads = {}
    views = {}
    for directory, name, mode in schedule(policy):
        if diagnostics_only and mode == "timing":
            break
        package = output / directory
        case, path, identity = load_case(package, name, mode)
        if mode == "diagnostic":
            verify_shadow_start(case, policy.get("shadowStartFrame"))
        if any(identity[key] != baseline[key] for key in ("sources", "binaries")):
            raise ValueError(f"Different renderer inputs in {package}")
        # Diagnostics add work readback and validation but must use the timed view.
        workload = {k: v for k, v in case["spec"].items()
                    if k not in ("captureFrames", "synchronizationValidation", "shadowWorkDiagnostics")}
        if workloads.setdefault(name, workload) != workload:
            raise ValueError(f"Diagnostic and timing workloads differ for {name}")
        if directory == f"repeat-{name}":
            analyze_view(case, path)
            verify_reference(reference, case)
            views[name]["referenceFramesMatched"] = len(case["captures"])
        elif mode == "diagnostic":
            reference = case
            views[name] = analyze_view(case, path)
            views[name]["markProcessMs"] = []
        else:
            if any(row["timingEligible"] == row["warmup"] for row in case["frames"]):
                raise ValueError(f"Ineligible timing sequence in {package}")
            samples = [mark_frame(row, views[name]["medians"]["faces"])
                       for row in case["frames"] if not row["warmup"]]
            views[name]["markProcessMs"].append(median(samples))
    if not diagnostics_only:
        for view in views.values():
            view["markMs"] = median(view["markProcessMs"])
    return dict(policy=policy, views=views)


def replay(exe, output):
    prepare_cases(output)
    checked = False
    for directory, name, mode in schedule():
        if mode == "timing" and not checked:
            report(output, diagnostics_only=True)
            checked = True
        cases = output / "inputs" / f"{name}-{mode}.json"
        acceptance.run(SimpleNamespace(exe=exe, cases=cases, output=output / directory, runs=1, timeout=1800))
    acceptance.save(output / "MarkTiles.json", report(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Existing experiment, or a new directory when using --exe")
    parser.add_argument("--exe", type=Path, help="Capture with MetallicRHITests before reporting")
    args = parser.parse_args()
    if args.exe:
        replay(args.exe, args.directory.resolve())
    else:
        print(json.dumps(report(args.directory.resolve()), indent=2))
