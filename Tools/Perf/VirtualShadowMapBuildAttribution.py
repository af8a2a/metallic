"""Verify, run and plot split-build attribution; never classify optimization acceptance.

Usage:
  python -B Tools/Perf/VirtualShadowMapBuildAttribution.py SOURCE NEW_REPORT
      [--diagnostic DIAGNOSTIC_SOURCE] [--budget BUDGET_JSON]
  python -B Tools/Perf/VirtualShadowMapBuildAttribution.py report SOURCE NEW_REPORT
      [--diagnostic DIAGNOSTIC_SOURCE] [--budget BUDGET_JSON]
  python -B Tools/Perf/VirtualShadowMapBuildAttribution.py run --cases-dir DIR
      --exe EXE --output NEW_DIR [--budget BUDGET_JSON] [--candidate LABEL]
  python -B Tools/Perf/VirtualShadowMapBuildAttribution.py prepare-cases
      --output NEW_DIR [--candidate LABEL] [--amplitude 1.5] [--period 128]

SOURCE holds a declared two-block ABBA Plan.json and sealed Acceptance packages.
Protocol v2 requires separate `VSM build finalize` (`finalizeMs`) and
`VSM build finalize publish` (`finalizePublishMs`) intervals within the same A/B batch.
Historical v1 packages remain readable offline (`finalizePublishMs` is unavailable).
"""
from __future__ import annotations

import argparse
import copy
import datetime
import math
from pathlib import Path
import platform
import re
import statistics
import sys
from types import SimpleNamespace

import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapBitset as bitset
import VirtualShadowMapGPUProfile as profile
import VirtualShadowMapOptimization as optimization


PROTOCOL = "virtual-shadow-map-build-attribution-v2"
LEGACY_PROTOCOL = "virtual-shadow-map-build-attribution-v1"
BUDGET_PROTOCOL = "virtual-shadow-map-compact-build-budget-v1"
STOPPING_RULE = "stop_after_discovery_if_not_promising_no_extra_samples"
METRICS = (*profile.BUILD_SUBSTAGES.values(), "buildUnattributedMs")
CACHE_ATOMIC_COUNTERS = (
    "compositeDirtyFinePages",
    "compositeDirtyCoarsePages",
    "staticDirtyFinePages",
    "staticDirtyCoarsePages",
    "staticReusedFinePages",
)
SPONZA_TEMPLATE_GRAPH = acceptance.ROOT / "Pipelines/Samples/virtual_shadow_map_sponza.metallic_graph.json"
SPONZA_SCENE = "Asset/Sponza/SponzaVSM.metallic_scene.json"


def schedule():
    return [{"index": index, "block": index // 4, "arm": arm, "package": f"process-{index + 1:02d}-{arm}"}
            for index, arm in enumerate(("A", "B", "B", "A") * 2)]


def normalized_workload(spec, graph, arm):
    if spec.get("mode") != "timing":
        raise ValueError("Attribution requires timing kernels without workload instrumentation")
    case = spec["cases"][0]
    if case.get("frames", spec.get("frames")) != 96:
        raise ValueError("Attribution budget requires exactly 96 frames")
    graph = copy.deepcopy(graph)
    shadows = [node for node in graph["nodes"] if node.get("name") == "Shadows"]
    if len(shadows) != 1 or shadows[0]["properties"].pop("benchmarkBuildSubstages", None) is not True:
        raise ValueError("Attribution requires explicit benchmarkBuildSubstages=true")
    # This is an attribution-only path, not a bypass of the ordinary acceptance gate.
    return bitset.normalized_workload(spec, graph, arm, compact=True)


def _attribution_scene_workload(workload):
    cleaned = optimization.scene_workload(workload)
    for node in cleaned["cases"][0]["graph"]["nodes"]:
        if node.get("name") == "Shadows":
            node.get("properties", {}).pop("benchmarkBuildSubstages", None)
    return cleaned


def propagate_mappings_ms(frame):
    """Extract optional nested `VSM propagate mappings` spans owned by `VSM build finalize`."""
    sections = next(node for node in frame["nodes"] if node["name"] == "Shadows")["sections"]
    finalizes = {index: profile.duration(section.get("gpuMs"), "VSM build finalize")
                 for index, section in enumerate(sections)
                 if section["name"] == "VSM build finalize"}
    if not finalizes:
        return None
    per_parent = {}
    for section in sections:
        if section["name"] != "VSM propagate mappings":
            continue
        parent = section["parent"]
        if parent not in finalizes:
            continue
        if section.get("cpuOnly", False):
            raise ValueError("CPU-only VSM propagate mappings section cannot supply GPU timing")
        value = profile.duration(section.get("gpuMs"), "VSM propagate mappings")
        per_parent[parent] = per_parent.get(parent, 0.0) + value
    if not per_parent:
        return None
    for parent, total in per_parent.items():
        parent_ms = finalizes[parent]
        if total > parent_ms + max(1e-5, parent_ms * 1e-5):
            raise ValueError("VSM propagate mappings child exceeds its owning VSM build finalize span")
    return sum(per_parent.values())


def build_budget(candidate="32-thread-compact", *, cases_dir=None, inputs=None, created=None,
                 attribution_blocks=2, discovery_blocks=2, confirmation_blocks=3,
                 diagnostic_frames=64, timing_frames=96, warmup_frames=32, comparison_start_frame=16):
    if not isinstance(candidate, str) or not candidate.strip():
        raise ValueError("Budget requires a nonempty candidate identifier")
    if (attribution_blocks != 2 or discovery_blocks != 2 or confirmation_blocks != 3 or
            diagnostic_frames != 64 or timing_frames != 96 or warmup_frames != 32 or
            comparison_start_frame != 16):
        raise ValueError("Fixed compact-build budget requires 2 attribution/discovery blocks, 3 conditional confirmation blocks, 64 diagnostic / 96 timing frames, warmup 32, cut at 16")
    budget = {
        "protocol": BUDGET_PROTOCOL,
        "created": created or optimization.utc(),
        "candidate": candidate.strip(),
        "stoppingRule": STOPPING_RULE,
        "scopeContract": "Pass-interval Build and RenderGraph GPU spans only; never whole-frame presentation FPS.",
        "attribution": {
            "protocol": PROTOCOL,
            "blocks": attribution_blocks,
            "processes": attribution_blocks * 4,
            "framesPerProcess": timing_frames,
            "warmupFrames": warmup_frames,
            "postWarmupFramesPerProcess": timing_frames - warmup_frames,
            "comparisonStartFrame": comparison_start_frame,
        },
        "diagnostic": {
            "protocol": bitset.COMPACT_PROTOCOL,
            "processes": 2,
            "framesPerProcess": diagnostic_frames,
            "warmupFrames": warmup_frames,
            "postWarmupFramesPerProcess": diagnostic_frames - warmup_frames,
            "comparisonStartFrame": comparison_start_frame,
            "captureFrames": [16, 32, 63],
        },
        "discovery": {
            "protocol": bitset.COMPACT_PROTOCOL,
            "blocks": discovery_blocks,
            "processes": discovery_blocks * 4,
            "framesPerProcess": timing_frames,
            "warmupFrames": warmup_frames,
            "postWarmupFramesPerProcess": timing_frames - warmup_frames,
            "comparisonStartFrame": comparison_start_frame,
        },
        "confirmation": {
            "protocol": bitset.COMPACT_PROTOCOL,
            "conditional": True,
            "blocks": confirmation_blocks,
            "processes": confirmation_blocks * 4,
            "framesPerProcess": timing_frames,
            "warmupFrames": warmup_frames,
            "postWarmupFramesPerProcess": timing_frames - warmup_frames,
            "comparisonStartFrame": comparison_start_frame,
            "entryGate": "Run only when discovery nextAction == run_confirmation; adoption requires confirmed Build gain >= 3% (lower95) and RenderGraph lower95 >= -2%.",
        },
    }
    if cases_dir is not None:
        budget["casesDir"] = str(Path(cases_dir).resolve())
    if inputs is not None:
        budget["inputs"] = inputs
    return budget


def verify_budget(budget, *, receipts=None, plan=None):
    if not isinstance(budget, dict) or budget.get("protocol") != BUDGET_PROTOCOL:
        raise ValueError("Missing or unknown pre-declared Budget.json protocol")
    if budget.get("stoppingRule") != STOPPING_RULE:
        raise ValueError("Budget.json must declare the fixed stopping rule without extra samples")
    created_raw = budget.get("created")
    if not isinstance(created_raw, str):
        raise ValueError("Budget.json missing UTC creation timestamp")
    created = datetime.datetime.fromisoformat(created_raw)
    if created.tzinfo is None:
        raise ValueError("Budget.json creation timestamp must include timezone")
    expected = build_budget(budget.get("candidate", ""), created=created_raw)
    for section in ("attribution", "diagnostic", "discovery", "confirmation"):
        if budget.get(section) != expected[section]:
            raise ValueError(f"Budget.json {section} declaration violates the fixed compact-build budget")
    if plan is not None:
        attr = budget["attribution"]
        if (plan.get("blocks") != attr["blocks"] or len(plan.get("processes", [])) != attr["processes"] or
                plan.get("frames") != attr["framesPerProcess"] or plan.get("warmupFrames") != attr["warmupFrames"] or
                plan.get("comparisonStartFrame") != attr["comparisonStartFrame"]):
            raise ValueError("Attribution Plan.json disagrees with pre-declared Budget.json")
    if receipts:
        first_started = datetime.datetime.fromisoformat(receipts[0]["started"])
        if created > first_started:
            raise ValueError("Budget.json must be written before the first GPU process starts")
    return budget


def _extract_diagnostic_ready_page_atomics(diagnostic_result):
    if diagnostic_result is None:
        return None
    arms = {}
    for arm in ("A", "B"):
        proc = next((row for row in diagnostic_result["processes"] if row["arm"] == arm), None)
        if proc is None:
            continue
        capture = acceptance.read(proc["capture"])
        frames = [frame for frame in capture["cases"][0]["frames"] if not frame["warmup"]]
        valid_fine = []
        cache_totals = {name: [] for name in CACHE_ATOMIC_COUNTERS}
        has_cache_diag = False
        for frame in frames:
            shadow = frame.get("shadow", {})
            totals = shadow.get("totals")
            if isinstance(totals, list) and len(totals) == 32:
                valid_fine.append(profile.integer_counter(totals[24], "validMappedFinePages"))
            cache_faces = shadow.get("cacheDiagnostics", {}).get("faces")
            if isinstance(cache_faces, list) and cache_faces:
                has_cache_diag = True
                for name in CACHE_ATOMIC_COUNTERS:
                    cache_totals[name].append(sum(
                        profile.integer_counter(face["counters"][name], name)
                        for face in cache_faces if name in face.get("counters", {})))
        if not valid_fine:
            continue
        med_valid = statistics.median(valid_fine)
        entry = {
            "postWarmupFrames": len(valid_fine),
            "validMappedFinePagesMedian": med_valid,
            "validMappedFinePagesMin": min(valid_fine),
            "validMappedFinePagesMax": max(valid_fine),
            "wave32ReadyPageAtomicLowerBound": math.ceil(med_valid / 32.0),
            "perPageLegacyAtomicCount": med_valid,
        }
        if has_cache_diag:
            entry["cacheDiagnosticsAtomicsMedian"] = {
                name: statistics.median(values) for name, values in cache_totals.items() if values
            }
            entry["vsmCacheAddAtomicsTotalMedian"] = sum(entry["cacheDiagnosticsAtomicsMedian"].values())
        arms[arm] = entry
    return arms or None


def ready_page_atomic_summary(diagnostic_result, processes, protocol):
    arm_b_build = [row["metrics"]["buildMs"] for row in processes if row["arm"] == "B" and "buildMs" in row["metrics"]]
    arm_b_fin = [row["metrics"]["finalizeMs"] for row in processes if row["arm"] == "B" and "finalizeMs" in row["metrics"]]
    arm_b_pub = [row["metrics"]["finalizePublishMs"] for row in processes if row["arm"] == "B" and "finalizePublishMs" in row["metrics"]]
    arm_b_prop = [row["metrics"]["propagateMappingsMs"] for row in processes if row["arm"] == "B" and "propagateMappingsMs" in row["metrics"]]
    build_b = statistics.median(arm_b_build) if arm_b_build else None
    fin_b = statistics.median(arm_b_fin) if arm_b_fin else None
    pub_b = statistics.median(arm_b_pub) if arm_b_pub else None
    prop_b = statistics.median(arm_b_prop) if arm_b_prop else None
    kernel_ub_b = max(0.0, fin_b - prop_b) if (fin_b is not None and prop_b is not None) else None
    diag_arms = _extract_diagnostic_ready_page_atomics(diagnostic_result)
    return {
        "protocol": protocol,
        "diagnosticCountsAvailable": diag_arms is not None,
        "diagnosticByArm": diag_arms,
        "armBBuildMsMedian": build_b,
        "armBFinalizeMsMedian": fin_b,
        "armBFinalizePublishMsMedian": pub_b,
        "armBPropagateMappingsMsMedian": prop_b,
        "armBFinalizeKernelAndInternalSyncUpperBoundMs": kernel_ub_b,
        "armBFinalizeShareOfBuild": (fin_b / build_b) if (fin_b is not None and build_b) else None,
        "armBFinalizePublishShareOfBuild": (pub_b / build_b) if (pub_b is not None and build_b) else None,
        "armBFinalizeKernelUpperBoundShareOfBuild": (kernel_ub_b / build_b) if (kernel_ub_b is not None and build_b) else None,
        "shaderImplementation": (
            "PageFinalize.slang:175-182 aggregates validMappedFinePages (statistics[24]) with "
            "WaveActiveSum(validFinePage) + WaveIsFirstLane() InterlockedAdd (landed in commit 6ca12fff), "
            "cutting ready-page counting atomics up to 32x versus per-page InterlockedAdd. "
            "Per-page vsmCacheAdd atomics remain at PageFinalize.slang:102,120,174 for dirty/reused cache counters."
        ),
        "measurementBoundary": (
            "BottomOfPipe pass/substage GPU timestamps measure command intervals, not isolated per-instruction "
            "LSU atomic stall cycles (which require hardware source-level profiling such as Nsight "
            "l1tex__t_requests_pipe_lsu_mem_global_op_atom). Consequently, finalizeMs (and finalizeMs minus "
            "nested propagateMappingsMs when present) provides a strict upper bound on all vsmFinalizeMain "
            "work—including ready-page counting atomics—within Arm B Build."
        ),
    }


def check_diagnostic(attribution_result, diagnostic_result):
    if (diagnostic_result["phase"] != "diagnostic" or
            diagnostic_result["plan"]["protocol"] != bitset.COMPACT_PROTOCOL or
            not diagnostic_result["exactPNGLinearHDRDepthShadowAndLegacyStatistics"] or
            attribution_result["identity"] != diagnostic_result["identity"] or
            _attribution_scene_workload(attribution_result["workload"]) != _attribution_scene_workload(diagnostic_result["workload"])):
        raise ValueError("Diagnostic reference differs in source, binary, protocol or scene workload")
    prior = {frame["frame"]: frame for frame in diagnostic_result["canonicalInputSignatures"]}
    for current in attribution_result["canonicalInputSignatures"]:
        if current["frame"] not in prior:
            continue
        left, right = copy.deepcopy(current), copy.deepcopy(prior[current["frame"]])
        for a_stream, b_stream in zip(left["streams"], right["streams"]):
            if not a_stream["textureSemanticIdentityAvailable"]:
                for row in (a_stream, b_stream):
                    for key in ("textureSemanticIdentitySha256", "textureSemanticIdentityBytes", "textureSemanticIdentityAvailable"):
                        row.pop(key, None)
        if left != right:
            raise ValueError("Canonical diagnostic/attribution input mismatch")


def verify(source, *, diagnostic=None, budget=None):
    source = Path(source).resolve()
    plan, receipts = acceptance.read(source / "Plan.json"), acceptance.read(source / "Processes.json")
    expected = schedule()
    protocol = plan.get("protocol")
    if protocol not in (PROTOCOL, LEGACY_PROTOCOL):
        raise ValueError("Unknown attribution plan or incomplete fixed two-block ABBA budget")
    if (plan.get("blocks") != 2 or plan.get("frames") != 96 or
            plan.get("warmupFrames") != 32 or plan.get("comparisonStartFrame") != 16 or
            plan.get("processes") != expected or len(receipts) != len(expected)):
        raise ValueError("Unknown attribution plan or incomplete fixed two-block ABBA budget")
    allow_legacy = protocol == LEGACY_PROTOCOL
    budget_path = Path(budget).resolve() if budget is not None else (source / "Budget.json" if (source / "Budget.json").is_file() else None)
    budget_data = None
    budget_sha256 = None
    if budget_path is not None:
        budget_data = verify_budget(acceptance.read(budget_path), receipts=receipts, plan=plan)
        budget_sha256 = acceptance.digest(budget_path)
    rows, frames, faces, input_rows = [], [], [], []
    identity = workload = canonical = previous_end = None
    for item, receipt in zip(expected, receipts):
        if any(receipt.get(key) != value for key, value in item.items()) or receipt.get("status") != "passed":
            raise ValueError("Failed, reordered or replaced attribution process")
        start, end = (datetime.datetime.fromisoformat(receipt[key]) for key in ("started", "ended"))
        if (start.tzinfo is None or end.tzinfo is None or end < start or
                previous_end is not None and start < previous_end):
            raise ValueError("Invalid or overlapping process timestamps")
        previous_end = end
        package = source / item["package"]
        if acceptance.digest(package / "Manifest.json") != receipt["manifestSHA256"]:
            raise ValueError("Attribution child package changed after receipt")
        spec, captures = acceptance.verify_package(package)
        integrity, children = acceptance.read(package / "Integrity.json"), acceptance.read(package / "Processes.json")
        if (len(captures) != 1 or integrity["requestedRuns"] != 1 or integrity["completedRuns"] != 1 or
                len(children) != 1 or children[0].get("timedOut")):
            raise ValueError("Attribution expects one complete independent process per package")
        path, data = captures[0]
        case = data["cases"][0]
        if data["mode"] != "timing" or case.get("buildSubstageDiagnostics") is not True:
            raise ValueError("Missing runtime build-substage attribution declaration")
        recorded = acceptance.read(package / "Identity.json")
        planned = plan["inputs"][item["arm"]]
        if any(recorded["inputs"].get(planned[key]) != planned[key + "SHA256"] for key in ("cases", "graph")):
            raise ValueError("Attribution package inputs differ from declared plan")
        current = {key: recorded[key] for key in ("sources", "binaries")}
        if (not all(current.values()) or any(not re.fullmatch(r"[0-9a-f]{64}", value)
                for values in current.values() for value in values.values()) or
                identity is not None and current != identity):
            raise ValueError("Empty or changed source/binary identity")
        identity = current
        current = normalized_workload(spec, case["resolvedGraph"], item["arm"])
        if workload is not None and current != workload:
            raise ValueError("Attribution workloads differ beyond compactBuild")
        workload = current
        streams = [optimization.stream_signature(frame, "timing", frame["frame"] >= 16) for frame in case["frames"]]
        current = [row for row in streams if row["frame"] >= 16]
        if canonical is not None and current != canonical:
            raise ValueError("Canonical streaming inputs drift between attribution processes")
        canonical = current
        input_rows.extend({"process": item["index"], "arm": item["arm"], **row} for row in streams)
        timings = []
        for frame in case["frames"]:
            # Reuse the strict optional-sidecar validators: enabled work is invalid here.
            profile.work_frame(frame, "timing")
            profile.build_frame(frame, "timing")
            row = profile.build_substage_frame(frame, required=True, allow_legacy=allow_legacy)
            if not allow_legacy and "finalizePublishMs" not in row:
                raise ValueError("Protocol v2 requires separate VSM build finalize publish timing")
            branch = "compact" if item["arm"] == "B" else "direct"
            if any(face["branch"] != branch for face in row["faces"]):
                raise ValueError("Measured build branch differs from the declared arm")
            faces.extend({"process": item["index"], "arm": item["arm"], "frame": row["frame"],
                          "warmup": row["warmup"], **face} for face in row.pop("faces"))
            entry = {**profile.profile_frame(frame), **row}
            prop_ms = propagate_mappings_ms(frame)
            if prop_ms is not None:
                entry["propagateMappingsMs"] = prop_ms
            timings.append(entry)
        if case.get("gpuWorkDiagnostics", data.get("gpuWorkDiagnostics", False)):
            raise ValueError("Attribution cannot contain workload counter instrumentation")
        valid = [row for row in timings if not row["warmup"]]
        all_candidates = ("buildMs", "graphMs", "shadowsMs", *METRICS, "propagateMappingsMs")
        names = [name for name in all_candidates if name in valid[0]]
        if any(any(name not in row for name in names) for row in valid):
            raise ValueError("Partially missing build-substage attribution")
        if any("propagateMappingsMs" in row for row in valid) and "propagateMappingsMs" not in names:
            raise ValueError("Partially missing VSM propagate mappings child attribution")
        row = {**item, "capture": str(path), "manifestSHA256": receipt["manifestSHA256"],
               "postWarmupFrames": len(valid), "metrics": {
                   name: statistics.median(frame[name] for frame in valid) for name in names},
               "shaders": bitset.shader_identity((path.parent / "Process.log").read_text(encoding="utf-8", errors="replace"),
                                                 item["arm"], "timing", compact=True)}
        rows.append(row)
        frames.extend({"process": item["index"], "arm": item["arm"], "block": item["block"], **row} for row in timings)
    bitset.check_shaders(rows, compact=True)
    result = {
        "protocol": protocol,
        "source": str(source),
        "evidenceValidity": "valid",
        "performanceAcceptance": "unavailable: split timestamps are attribution instrumentation",
        "planSHA256": acceptance.digest(source / "Plan.json"),
        "receiptsSHA256": acceptance.digest(source / "Processes.json"),
        "budget": budget_data,
        "budgetSHA256": budget_sha256,
        "budgetSource": str(budget_path) if budget_path is not None else None,
        "identity": identity,
        "workload": workload,
        "canonicalInputSignatures": canonical,
        "inputFrames": input_rows,
        "processes": rows,
        "frames": frames,
        "faces": faces,
    }
    diag_result = None
    if diagnostic is not None:
        diag_result = bitset.verify_experiment(diagnostic)
        check_diagnostic(result, diag_result)
        result["diagnosticLink"] = {
            "source": str(Path(diagnostic).resolve()),
            "planSHA256": diag_result["planSHA256"],
            "processesSHA256": diag_result["processesSHA256"],
        }
    result["readyPageAtomics"] = ready_page_atomic_summary(diag_result, rows, protocol)
    return result


def prepare_plan(cases_dir, exe):
    cases_dir = Path(cases_dir).resolve()
    inputs, previous = {}, None
    for arm in bitset.ARMS:
        cases = cases_dir / f"Timing-{arm}Cases.json"
        spec = acceptance.read(cases)
        if spec["mode"] != "timing":
            raise ValueError("Attribution cases must use timing mode")
        graph = (cases.parent / spec["cases"][0]["graph"]).resolve()
        graph_data = acceptance.read(graph)
        bitset.reject_retired_properties(graph_data)
        workload = normalized_workload(spec, graph_data, arm)
        if previous is not None and workload != previous:
            raise ValueError("Attribution cases/graphs differ beyond benchmarkCompactBuild")
        previous = workload
        inputs[arm] = {
            "cases": str(cases), "casesSHA256": acceptance.digest(cases),
            "graph": str(graph), "graphSHA256": acceptance.digest(graph),
        }
    return {
        "protocol": PROTOCOL,
        "created": optimization.utc(),
        "blocks": 2,
        "frames": 96,
        "warmupFrames": 32,
        "comparisonStartFrame": 16,
        "timeoutSeconds": 600,
        "runsPerPackage": 1,
        "exe": str(Path(exe).resolve()),
        "inputs": inputs,
        "processes": schedule(),
        "workload": bitset.declared_output_workload(previous),
    }


def run(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    try:
        plan = prepare_plan(args.cases_dir, args.exe)
        if args.budget is not None:
            budget = verify_budget(acceptance.read(args.budget), plan=plan)
        else:
            budget = build_budget(args.candidate, cases_dir=args.cases_dir, inputs=plan["inputs"])
        # Write pre-declared Budget.json and Plan.json BEFORE launching process 1.
        acceptance.save(output / "Budget.json", budget)
        acceptance.save(output / "Plan.json", plan)
        identity = None
        for item in plan["processes"]:
            row = {**item, "started": optimization.utc(), "status": "running"}
            rows.append(row)
            acceptance.save(output / "Processes.json", rows)
            try:
                for paths in plan["inputs"].values():
                    if any(acceptance.digest(paths[key]) != paths[key + "SHA256"] for key in ("cases", "graph")):
                        raise ValueError("Declared attribution input changed after planning")
                package = output / item["package"]
                acceptance.run(SimpleNamespace(
                    cases=Path(plan["inputs"][item["arm"]]["cases"]),
                    exe=Path(args.exe),
                    output=package,
                    runs=1,
                    timeout=600,
                ))
                acceptance.verify_package(package)
                current = acceptance.read(package / "Identity.json")
                current = {key: current[key] for key in ("sources", "binaries")}
                if identity is not None and current != identity:
                    raise ValueError("Source/binary identity changed during attribution batch")
                identity = current
                row.update(status="passed", manifestSHA256=acceptance.digest(package / "Manifest.json"))
            except BaseException as error:
                row.update(status="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                row["ended"] = optimization.utc()
                acceptance.save(output / "Processes.json", rows)
        verify(output)
        acceptance.save(output / "Completion.json", {"status": "passed", "ended": optimization.utc(), "processes": len(rows)})
    except BaseException as error:
        acceptance.save(output / "Failure.json", {"status": "failed", "ended": optimization.utc(),
                        "error": f"{type(error).__name__}: {error}", "recordedProcesses": len(rows)})
        raise
    print(output)
    return output


def prepare_cases(output, *, candidate="32-thread-compact", template_graph=None, amplitude=1.5, period=128):
    """Prepare Sponza core-only Diagnostic, Timing and Attribution case bundles plus pre-declared Budget.json."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    template_path = Path(template_graph).resolve() if template_graph is not None else SPONZA_TEMPLATE_GRAPH
    base_graph = acceptance.read(template_path)
    bitset.reject_retired_properties(base_graph)
    camera = copy.deepcopy(base_graph["view"]["camera"])
    resolution = base_graph["view"]["renderResolution"]
    width, height = int(resolution["width"]), int(resolution["height"])
    recorded_inputs = {}
    bundles = (
        ("Diagnostic", "diagnostic", 64, False),
        ("Timing", "timing", 96, False),
        ("Attribution", "timing", 96, True),
    )
    for folder, mode, frame_count, substages in bundles:
        sub = output / folder
        sub.mkdir()
        bundle_inputs = {}
        for arm in bitset.ARMS:
            graph_data = copy.deepcopy(base_graph)
            shadows = next(node for node in graph_data["nodes"] if node.get("name") == "Shadows")
            props = shadows["properties"]
            props["benchmarkGPUProfile"] = True
            props["benchmarkGPUWork"] = (mode == "diagnostic")
            props["benchmarkCPUProfile"] = False
            props["benchmarkProjectionStatistics"] = False
            props["benchmarkCompactBuild"] = (arm == "B")
            if substages:
                props["benchmarkBuildSubstages"] = True
            else:
                props.pop("benchmarkBuildSubstages", None)
            graph_name = f"{mode.title()}-{arm}.json"
            case_name = f"{mode.title()}-{arm}Cases.json"
            case_entry = {
                "id": "Sponza",
                "graph": graph_name,
                "scene": SPONZA_SCENE,
                "metadataOnly": False,
                "enableStreamline": False,
                "synchronizationValidation": mode == "diagnostic",
                "requireNoRayCapabilities": True,
                "temporalJitter": False,
                "width": width,
                "height": height,
                "output": "FinalBlit.color",
                "comparisonOutput": "Deferred.color",
                "camera": camera,
                "cameraMotion": {"axis": 0, "amplitude": float(amplitude), "period": int(period)},
                "lighting": {
                    "sun": {
                        "direction": [-0.3, -0.94, -0.16],
                        "color": [1.0, 0.93, 0.82],
                        "illuminance": 6.0,
                        "angularRadius": 0.00465,
                    }
                },
                "exposureEV100": 0.0,
                "comparisonStartFrame": 16,
                "freezeStreamingFrame": 16,
                "events": [{"frame": 16, "cameraCut": True}],
                "captureFrames": [16, 32, 63] if mode == "diagnostic" else [],
                "comparisonFrames": [],
                "requireShadow": True,
            }
            if mode == "diagnostic":
                case_entry["captureCacheDiagnostics"] = True
            spec = {
                "version": 1,
                "mode": mode,
                "validation": mode == "diagnostic",
                "frames": frame_count,
                "warmupFrames": 32,
                "cases": [case_entry],
            }
            if substages:
                normalized_workload(spec, graph_data, arm)
            else:
                bitset.normalized_workload(spec, graph_data, arm, compact=True)
            graph_path = sub / graph_name
            case_path = sub / case_name
            acceptance.save(graph_path, graph_data)
            acceptance.save(case_path, spec)
            bundle_inputs[arm] = {
                "cases": str(case_path), "casesSHA256": acceptance.digest(case_path),
                "graph": str(graph_path), "graphSHA256": acceptance.digest(graph_path),
            }
        recorded_inputs[folder] = bundle_inputs
    budget = build_budget(candidate, cases_dir=output, inputs=recorded_inputs)
    acceptance.save(output / "Budget.json", budget)
    print(output / "Budget.json")
    return output


def report(source, output, *, diagnostic=None, budget=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("Report must be outside the sealed source")
    result = verify(source, diagnostic=diagnostic, budget=budget)
    output.mkdir(parents=True, exist_ok=False)
    for name, key in (("Frames", "frames"), ("Faces", "faces"), ("Inputs", "inputFrames"), ("Processes", "processes")):
        acceptance.save(output / f"{name}.json", result[key])
        if name != "Processes":
            profile.write_csv(output / f"{name}.csv", result[key])
    medians = [{"process": row["index"], "arm": row["arm"], "block": row["block"], **row["metrics"]}
               for row in result["processes"]]
    profile.write_csv(output / "ProcessMedians.csv", medians)
    acceptance.save(output / "Summary.json", result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for position, row in enumerate(medians):
        bottom = 0.
        for index, metric in enumerate(METRICS):
            if metric in row:
                axes[0].bar(position + 1, row[metric], bottom=bottom, color=f"C{index % 10}",
                            label=metric if position == (1 if metric in ("compactMs", "compactSyncMs", "indirectMs") else 0) else None)
                bottom += row[metric]
        axes[1].scatter(position + 1, row["buildMs"], color="C0" if row["arm"] == "A" else "C1")
    axes[0].set(ylabel="Sum of per-process substage medians (ms)", xlabel="Independent process in fixed ABBA order",
                title="Split-build attribution (finalizeMs vs finalizePublishMs separated)")
    axes[0].legend(fontsize=8)
    axes[1].set(ylabel="Inclusive build median (ms)", xlabel="Independent process in fixed ABBA order",
                title="Instrumented parent build; A=direct, B=compact")
    for axis in axes:
        axis.set_xticks(range(1, 9), [f"{index + 1}\n{row['arm']}" for index, row in enumerate(medians)])
    fig.suptitle("VSM build attribution: 2 ABBA blocks, 96 frames/process, first 32 excluded")
    fig.savefig(output / "BuildAttribution.png", dpi=150)
    plt.close(fig)
    lines = ["# VSM build GPU attribution", "",
             f"Protocol: `{result['protocol']}`. A: direct build. B: compact candidates and indirect build. Fixed two ABBA blocks, 8 independent processes; 96 frames each, first 32 excluded.", "",
             "These additional timestamps are diagnostic attribution, not ordinary optimization acceptance. Work counters, validation and image readback are off. No stages are added twice to the inclusive build time. Missing/nonapplicable branch stages remain unavailable, never measured zero. Scope is pass-interval Build and RenderGraph GPU spans only, never presentation FPS.", "",
             "Each table value is the median of four independent process medians. Medians do not add exactly; per-frame parent/child bounds are checked before aggregation. No confidence interval is inferred from frames.", "",
             "| Stage (ms) | A direct | B compact |", "| --- | ---: | ---: |"]
    table_metrics = ["buildMs", *METRICS]
    has_prop = any("propagateMappingsMs" in row["metrics"] for row in result["processes"])
    if has_prop:
        table_metrics.append("propagateMappingsMs")
    table_metrics.extend(["shadowsMs", "graphMs"])
    for name in table_metrics:
        values = []
        for arm in ("A", "B"):
            samples = [row["metrics"][name] for row in result["processes"] if row["arm"] == arm and name in row["metrics"]]
            values.append(f"{statistics.median(samples):.6f}" if samples else "unavailable")
        label = "propagateMappingsMs *(child of finalizeMs)*" if name == "propagateMappingsMs" else name
        lines.append(f"| {label} | {' | '.join(values)} |")
    rpa = result["readyPageAtomics"]
    lines.extend([
        "",
        "`compactSyncMs` covers synchronization between compact writes and indirect reads; it is not an isolated hardware barrier latency. "
        "`finalizeSyncMs` covers the build-output dependency before finalize. "
        "`finalizeMs` covers `vsmFinalizeMain` (and nested `VSM propagate mappings` when `!singlePage`, reported separately above without double counting). "
        "`finalizePublishMs` covers the post-finalize publication barriers before `VSM raster` (empty when batched `overlapRasterPrepare` defers publication into `VSM raster prepare`). "
        "Child GPU spans include BottomOfPipe timestamp boundary effects. `buildUnattributedMs` is the measured parent-minus-children remainder, not a kernel.",
        "",
        "## Ready-page counting atomics and measurement boundary",
        "",
        f"- **Shader implementation**: {rpa['shaderImplementation']}",
        f"- **Measurement boundary**: {rpa['measurementBoundary']}",
    ])
    if rpa["armBFinalizeShareOfBuild"] is not None:
        lines.append(f"- **Arm B `finalizeMs` / `buildMs` upper bound**: {rpa['armBFinalizeMsMedian']:.6f} / {rpa['armBBuildMsMedian']:.6f} ms ({rpa['armBFinalizeShareOfBuild']:.2%})")
    if rpa["armBFinalizePublishShareOfBuild"] is not None:
        lines.append(f"- **Arm B `finalizePublishMs` / `buildMs`**: {rpa['armBFinalizePublishMsMedian']:.6f} / {rpa['armBBuildMsMedian']:.6f} ms ({rpa['armBFinalizePublishShareOfBuild']:.2%})")
    if rpa["armBFinalizeKernelUpperBoundShareOfBuild"] is not None:
        lines.append(
            f"- **Arm B `finalizeMs - propagateMappingsMs` upper bound on `vsmFinalizeMain` + internal sync**: "
            f"{rpa['armBFinalizeKernelAndInternalSyncUpperBoundMs']:.6f} ms ({rpa['armBFinalizeKernelUpperBoundShareOfBuild']:.2%} of Arm B Build)"
        )
    if rpa["diagnosticByArm"]:
        lines.extend(["", "| Diagnostic counter (post-warmup median/frame) | A direct | B compact |", "| --- | ---: | ---: |"])
        for label, key in (
            ("`validMappedFinePages` (`statistics[24]`)", "validMappedFinePagesMedian"),
            ("Wave-32 `statistics[24]` atomic lower bound (`ceil(valid/32)`)", "wave32ReadyPageAtomicLowerBound"),
        ):
            vals = [f"{rpa['diagnosticByArm'][arm][key]:.1f}" if arm in rpa["diagnosticByArm"] else "unavailable" for arm in ("A", "B")]
            lines.append(f"| {label} | {' | '.join(vals)} |")
        if any("vsmCacheAddAtomicsTotalMedian" in entry for entry in rpa["diagnosticByArm"].values()):
            vals = [f"{rpa['diagnosticByArm'][arm]['vsmCacheAddAtomicsTotalMedian']:.1f}"
                    if "vsmCacheAddAtomicsTotalMedian" in rpa["diagnosticByArm"].get(arm, {}) else "unavailable"
                    for arm in ("A", "B")]
            lines.append(f"| Residual `vsmCacheAdd` atomics (`PageFinalize.slang:102,120,174`) | {' | '.join(vals)} |")
    else:
        lines.append("- **Diagnostic page/atomic counts**: unavailable in timing-only attribution (pass `--diagnostic DIAGNOSTIC_SOURCE` to link verified diagnostic counts).")
    if result["budget"] is not None:
        lines.extend([
            "",
            "## Pre-declared budget verification",
            "",
            f"- `Budget.json` protocol `{result['budget']['protocol']}`, candidate `{result['budget']['candidate']}`, "
            f"created `{result['budget']['created']}` (verified <= first process start `{result['processes'][0]['index']}`), "
            f"stopping rule `{result['budget']['stoppingRule']}`.",
        ])
    lines.extend(["",
                  "Actual shader hashes, sealed receipts, source/binary identities and canonical streaming inputs were verified within this batch. Timing texture semantic hashes and images are unavailable here; use separate diagnostic equivalence captures. Separate before/after attribution batches cannot be pooled across changed source/binary identity.", "",
                  "![Build attribution](BuildAttribution.png)", "",
                  "Reproduce using `python -B Reproduce.py NEW_REPORT_DIRECTORY`; source packages are never modified."])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    tools = {str(Path(module.__file__).resolve()): acceptance.digest(module.__file__)
             for module in (acceptance, bitset, profile, optimization)}
    tools[str(Path(__file__).resolve())] = acceptance.digest(__file__)
    acceptance.save(output / "ReportTools.json", {"hashes": tools, "python": platform.python_version(),
                                                 "matplotlib": matplotlib.__version__, "unit": "milliseconds"})
    repro_cmd = [str(Path(__file__).resolve()), "report", str(source), "{REPORT_OUTPUT}"]
    if diagnostic is not None:
        repro_cmd.extend(["--diagnostic", str(Path(diagnostic).resolve())])
    if budget is not None:
        repro_cmd.extend(["--budget", str(Path(budget).resolve())])
    script = ("import hashlib, pathlib, subprocess, sys\n"
              f"hashes = {tools!r}\n"
              "for path, expected in hashes.items():\n"
              "    if hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest() != expected: raise SystemExit('Report tool changed: '+path)\n"
              f"arguments = {repro_cmd!r}\n"
              "subprocess.run([sys.executable, '-B', *[sys.argv[1] if item == '{REPORT_OUTPUT}' else item for item in arguments]], check=True)\n")
    (output / "Reproduce.py").write_text(script, encoding="utf-8")
    return output / "report.md"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    subcommands = {"report", "run", "prepare-cases"}
    if argv and argv[0] not in subcommands and not argv[0].startswith("-"):
        argv = ["report", *argv]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    rep = commands.add_parser("report")
    rep.add_argument("source", type=Path)
    rep.add_argument("output", type=Path)
    rep.add_argument("--diagnostic", type=Path)
    rep.add_argument("--budget", type=Path)

    execute = commands.add_parser("run")
    execute.add_argument("--cases-dir", type=Path, required=True)
    execute.add_argument("--exe", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--budget", type=Path)
    execute.add_argument("--candidate", default="32-thread-compact")

    prep = commands.add_parser("prepare-cases")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--candidate", default="32-thread-compact")
    prep.add_argument("--template-graph", type=Path)
    prep.add_argument("--amplitude", type=float, default=1.5)
    prep.add_argument("--period", type=int, default=128)

    args = parser.parse_args(argv)
    if args.command == "report":
        print(report(args.source, args.output, diagnostic=args.diagnostic, budget=args.budget))
    elif args.command == "run":
        run(args)
    elif args.command == "prepare-cases":
        prepare_cases(args.output, candidate=args.candidate, template_graph=args.template_graph,
                      amplitude=args.amplitude, period=args.period)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
