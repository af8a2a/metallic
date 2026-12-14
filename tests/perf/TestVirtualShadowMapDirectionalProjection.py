"""Offline unit tests for Tools/Perf/VirtualShadowMapDirectionalProjection.py."""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/Perf"))

import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapBitset as bitset
import VirtualShadowMapDirectionalProjection as dp


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_validation_receipt(*, count: int = 0, capture_failed: bool = False, encoding: str = "metallic-validation-v1"):
    return {
        "encoding": encoding,
        "captureFailed": capture_failed,
        "count": count,
        "messages": [f"VUID-fake-{i}" for i in range(count)],
    }


def _make_vsm_log(workload: str, arm: str, phase: str, *, one_pass_override: str | None = None, break_mark: bool = False) -> str:
    cfg = dp.WORKLOAD_SPECS[workload]
    want_work = str(bool(cfg["diagnosticGpuWork"]) if phase == "diagnostic" else False).lower()
    dir_flag = "true" if arm == "B" else "false"
    lines = []
    light_types = ("0",) if cfg["onePassMode"] == "single-face" else ("0", "1", "2")
    for lt in light_types:
        for entry in ("vsmMarkMain", "vsmBuildMain", "vsmProjectMain", "vsmRasterMeshMain", "vsmDepthFragmentMain"):
            if entry == "vsmProjectMain" and lt == "0":
                sha = _sha(f"{entry}:{lt}:{arm}:{want_work}")
                dp_val = dir_flag
            elif entry == "vsmMarkMain" and break_mark and arm == "B":
                sha = _sha(f"{entry}:{lt}:BROKEN:{want_work}")
                dp_val = "false"
            else:
                sha = _sha(f"{entry}:{lt}:shared:{want_work}")
                dp_val = "false"
            lines.append(
                f"[info] [VSMShader] entry={entry} spirvSHA256={sha} work={want_work} "
                f"lightType={lt} projectionStatistics=false directionalProjection={dp_val}"
            )
    if cfg["onePassMode"] != "single-face":
        if one_pass_override is not None:
            op_sha = one_pass_override
        elif cfg["onePassMode"] == "combined":
            op_sha = _sha(f"onePass:combined:{arm}:{want_work}")
        else:
            op_sha = _sha(f"onePass:split:localOnly:{want_work}")
        lines.append(
            f"[info] [VSMOnePassShader] entry=vsmProjectOnePassMain spirvSHA256={op_sha} "
            f"work={want_work} projectionStatistics=false refinedReceiver=true lightGrid=true adaptiveRayCount=true"
        )
    return "\n".join(lines) + "\n"


def _make_sections(face_count: int, projection_mode: str, metrics: dict[str, float]):
    sections = []
    # Per-face reset/mark/allocator
    for _ in range(face_count):
        sections.append({"name": "VSM reset", "parent": 0xFFFFFFFF, "cpuOnly": False, "gpuMs": metrics["resetMs"] / face_count})
        sections.append({"name": "VSM mark", "parent": 0xFFFFFFFF, "cpuOnly": False, "gpuMs": metrics["markMs"] / face_count})
        sections.append({"name": "VSM allocator", "parent": 0xFFFFFFFF, "cpuOnly": False, "gpuMs": metrics["allocatorMs"] / face_count})
    # Batched (or single) build/raster
    sections.append({"name": "VSM build", "parent": 0xFFFFFFFF, "cpuOnly": False, "gpuMs": metrics["buildMs"]})
    sections.append({"name": "VSM raster", "parent": 0xFFFFFFFF, "cpuOnly": False, "gpuMs": metrics["rasterMs"]})
    if projection_mode == "one-pass":
        sections.append({"name": "VSM one-pass projection", "parent": 0xFFFFFFFF, "cpuOnly": False, "gpuMs": metrics["projectionMs"]})
    else:
        for _ in range(face_count):
            sections.append({"name": "VSM projection", "parent": 0xFFFFFFFF, "cpuOnly": False, "gpuMs": metrics["projectionMs"] / face_count})
    return sections


def _make_synthetic_package(
    pkg_dir: Path,
    *,
    workload: str,
    arm: str,
    phase: str,
    cases_path: Path,
    graph_path: Path,
    exe_path: Path,
    dll_path: Path,
    metrics: dict[str, float],
    shadow_bytes: bytes | None = None,
    hdr_bytes: bytes | None = None,
    depth_bytes: bytes = b"\x00\x00\x80\x3f" * 4,
    vis_bytes: bytes = b"\x01\x00\x00\x00" * 4,
    one_pass_override: str | None = None,
    validation_receipt: dict | None = None,
    extra_stat_delta: tuple[int, int] | None = None,
):
    cfg = dp.WORKLOAD_SPECS[workload]
    spec = acceptance.read(cases_path)
    graph = acceptance.read(graph_path)
    case_spec = spec["cases"][0]
    frames_count = spec["frames"]
    warmup = spec["warmupFrames"]
    face_count = cfg["expectedFaceCount"]
    proj_mode = cfg["projectionMode"]

    pkg_dir.mkdir(parents=True, exist_ok=True)
    run_dir = pkg_dir / "run-1"
    run_dir.mkdir()

    width, height = 2, 2
    layers = 1 if face_count == 1 else 4
    if shadow_bytes is None:
        shadow_bytes = bytes([255] * (width * height * layers))
    if hdr_bytes is None:
        hdr_bytes = struct.pack(f"<{width * height * 4}f", *([0.5] * (width * height * 4)))

    captures = []
    if phase == "diagnostic":
        for fidx in dp.DIAGNOSTIC_CAPTURE_FRAMES:
            sh_name = f"cap-{fidx}-shadow.bin"
            dp_name = f"cap-{fidx}-depth.bin"
            vis_name = f"cap-{fidx}-vis.bin"
            hdr_name = f"cap-{fidx}-hdr.bin"
            (run_dir / sh_name).write_bytes(shadow_bytes)
            (run_dir / dp_name).write_bytes(depth_bytes)
            (run_dir / vis_name).write_bytes(vis_bytes)
            (run_dir / hdr_name).write_bytes(hdr_bytes)
            captures.append({
                "frame": fidx,
                "file": f"cap-{fidx}.png",
                "rawSha256": hashlib.sha256(shadow_bytes + hdr_bytes).hexdigest(),
                "depthSha256": hashlib.sha256(depth_bytes).hexdigest(),
                "shadowSha256": hashlib.sha256(shadow_bytes).hexdigest(),
                "linearHDR": {
                    "output": "Deferred.color",
                    "format": "RGBA32Sfloat",
                    "width": width,
                    "height": height,
                    "components": width * height * 4,
                    "nonfiniteComponents": 0,
                    "rawSha256": hashlib.sha256(hdr_bytes).hexdigest(),
                },
                "rawImages": {
                    "Shadows.shadows": {
                        "file": sh_name,
                        "format": "R8Unorm",
                        "width": width,
                        "height": height,
                        "layerCount": layers,
                        "bytesPerPixel": 1,
                        "rowStrideBytes": width,
                        "rawSha256": hashlib.sha256(shadow_bytes).hexdigest(),
                    },
                    "VBuffer.depth": {
                        "file": dp_name,
                        "format": "D32Sfloat",
                        "width": width,
                        "height": height,
                        "layerCount": 1,
                        "bytesPerPixel": 4,
                        "rowStrideBytes": width * 4,
                        "rawSha256": hashlib.sha256(depth_bytes).hexdigest(),
                    },
                    "VBuffer.visibility": {
                        "file": vis_name,
                        "format": "R32Uint",
                        "width": width,
                        "height": height,
                        "layerCount": 1,
                        "bytesPerPixel": 4,
                        "rowStrideBytes": width * 4,
                        "rawSha256": hashlib.sha256(vis_bytes).hexdigest(),
                    },
                    "Deferred.color": {
                        "file": hdr_name,
                        "format": "RGBA32Sfloat",
                        "width": width,
                        "height": height,
                        "layerCount": 1,
                        "bytesPerPixel": 16,
                        "rowStrideBytes": width * 16,
                        "rawSha256": hashlib.sha256(hdr_bytes).hexdigest(),
                    },
                },
            })

    frames_rows = []
    for fidx in range(frames_count):
        sections = _make_sections(face_count, proj_mode, metrics)
        row = {
            "frame": fidx,
            "warmup": fidx < warmup,
            "graphMs": metrics["graphMs"],
            "cpuMs": 0.5,
            "profilingOverflow": False,
            "nodes": [
                {
                    "name": "Shadows",
                    "type": "VirtualShadowMapLightsPass",
                    "gpuMs": metrics["shadowsMs"],
                    "cpuMs": 0.2,
                    "sections": sections,
                }
            ],
            "streaming": [],
            "memory": {
                "rayTracingAllocationBytes": 0,
                "clasAllocationBytes": 0,
                "liveAllocationBytes": 1048576,
                "domains": {
                    "RayTracing": {"peakAllocationBytes": 0},
                    "CLAS": {"peakAllocationBytes": 0},
                },
            },
        }
        if phase == "diagnostic":
            face_stats = []
            for fi in range(face_count):
                s = [0] * 32
                s[0] = 64
                s[1] = 64
                s[6] = 1000
                if extra_stat_delta is not None and fi == 0:
                    s[extra_stat_delta[0]] += extra_stat_delta[1]
                face_stats.append(s)
            shadow_obj = {
                "statistics": face_stats,
                "totals": [sum(f[i] for f in face_stats) for i in range(32)],
            }
            if cfg["diagnosticGpuWork"]:
                shadow_obj["gpuBuildDiagnostics"] = {"version": 3, "totals": {"clusterGroups": 12, "clusterPageTests": 34}}
                shadow_obj["gpuWork"] = {
                    "version": 1,
                    "faces": [
                        {
                            "lightIndex": 0,
                            "face": fi,
                            "counters": {
                                "markReceiverDispatches": 100,
                                "markPageRequests": 50 + (5 if arm == "B" else 0),
                                "buildDecodedTriangles": 200,
                                "projectionReceivers": 1000,
                                "projectionRays": 2000,
                            },
                        }
                        for fi in range(face_count)
                    ],
                }
            row["shadow"] = shadow_obj
        frames_rows.append(row)

    vsm_json = {
        "protocol": "virtual-shadow-map-acceptance-v2",
        "status": "passed",
        "mode": spec["mode"],
        "validation": phase == "diagnostic",
        "performanceEligible": phase != "diagnostic",
        "validationMessages": validation_receipt if validation_receipt is not None else _make_validation_receipt(),
        "cases": [
            {
                "id": case_spec["id"],
                "status": "passed",
                "noRayTracingAllocations": True,
                "noRayQueryOrRTAS": True,
                "resolvedGraph": graph,
                "frames": frames_rows,
                "captures": captures,
                "comparisons": [],
            }
        ],
    }
    acceptance.save(run_dir / "VirtualShadowMapAcceptance.json", vsm_json)
    (run_dir / "Process.log").write_text(
        _make_vsm_log(workload, arm, phase, one_pass_override=one_pass_override),
        encoding="utf-8",
    )

    identity = {
        "commit": "0" * 40,
        "status": "",
        "binaries": {
            str(exe_path.resolve()): acceptance.digest(exe_path),
            str(dll_path.resolve()): acceptance.digest(dll_path),
        },
        "inputs": {
            str(cases_path.resolve()): acceptance.digest(cases_path),
            str(graph_path.resolve()): acceptance.digest(graph_path),
        },
        "sources": {
            "Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowProjection.slang": _sha("shader-src"),
            "Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp": _sha("cpp-src"),
        },
    }
    acceptance.save(pkg_dir / "Identity.json", identity)
    acceptance.save(pkg_dir / "Cases.json", spec)
    acceptance.save(pkg_dir / "Processes.json", [{"exitCode": 0, "timedOut": False, "captureValid": True}])
    acceptance.save(pkg_dir / "Integrity.json", {
        "sourceAndInputsUnchanged": True,
        "binariesUnchanged": True,
        "requestedRuns": 1,
        "completedRuns": 1,
    })
    acceptance.save(pkg_dir / "Manifest.json", {
        str(p.relative_to(pkg_dir)): acceptance.digest(p)
        for p in sorted(pkg_dir.rglob("*")) if p.is_file() and p.name != "Manifest.json"
    })
    return pkg_dir


def _build_synthetic_experiment(
    exp_dir: Path,
    *,
    workload: str,
    phase: str,
    cases_dir: Path,
    budget_path: Path,
    exe_a: Path,
    exe_b: Path,
    dll_a: Path,
    dll_b: Path,
    metrics_by_process: list[dict[str, float]],
    diagnostic_dir: Path | None = None,
    shadow_bytes_b: bytes | None = None,
    one_pass_override: str | None = None,
):
    subdir = "Diagnostic" if phase == "diagnostic" else "Timing"
    cases_path = (cases_dir / subdir / f"{workload}-{subdir}Cases.json").resolve()
    graph_path = (cases_dir / subdir / f"{workload}-{subdir}.json").resolve()
    spec = acceptance.read(cases_path)
    graph = acceptance.read(graph_path)
    blocks = 0 if phase == "diagnostic" else 3
    procs = dp.schedule(phase, blocks if blocks else dp.MIN_BLOCKS)
    binaries = dp.validate_two_binaries(exe_a, exe_b)
    links = {}
    if diagnostic_dir is not None:
        links["diagnostic"] = {
            "source": str(diagnostic_dir.resolve()),
            "planSHA256": acceptance.digest(diagnostic_dir / "Plan.json"),
            "processesSHA256": acceptance.digest(diagnostic_dir / "Processes.json"),
        }
    plan = {
        "protocol": dp.PROTOCOL,
        "phase": phase,
        "mode": "diagnostic" if phase == "diagnostic" else "timing",
        "workload": workload,
        "onePassMode": dp.WORKLOAD_SPECS[workload]["onePassMode"],
        "created": datetime.datetime(2026, 12, 15, 0, 1, 0, tzinfo=datetime.timezone.utc).isoformat(),
        "blocks": blocks,
        "timeoutSeconds": dp.TIMEOUT_SECONDS,
        "runsPerPackage": 1,
        "budget": str(budget_path.resolve()),
        "budgetSHA256": acceptance.digest(budget_path),
        "binaries": binaries,
        "buildInfo": {"buildDir": "E:/metallic/build-ci", "buildType": "RelWithDebInfo", "cacheSHA256": _sha("cache")},
        "inputs": {
            "cases": str(cases_path),
            "casesSHA256": acceptance.digest(cases_path),
            "graph": str(graph_path),
            "graphSHA256": acceptance.digest(graph_path),
        },
        "links": links,
        "processes": procs,
        "toolHashes": dp.tool_hashes(),
        "workloadSpec": dp._validate_workload_spec(spec, graph, workload, phase),
    }
    exp_dir.mkdir(parents=True, exist_ok=True)
    acceptance.save(exp_dir / "Plan.json", plan)
    receipts = []
    base_time = datetime.datetime(2026, 12, 15, 0, 5, 0, tzinfo=datetime.timezone.utc)
    for idx, entry in enumerate(procs):
        arm = entry["arm"]
        pkg = exp_dir / entry["package"]
        _make_synthetic_package(
            pkg,
            workload=workload,
            arm=arm,
            phase=phase,
            cases_path=cases_path,
            graph_path=graph_path,
            exe_path=exe_a if arm == "A" else exe_b,
            dll_path=dll_a if arm == "A" else dll_b,
            metrics=metrics_by_process[idx],
            shadow_bytes=shadow_bytes_b if (arm == "B" and shadow_bytes_b is not None) else None,
            one_pass_override=one_pass_override,
        )
        t0 = base_time + datetime.timedelta(seconds=idx * 20)
        t1 = t0 + datetime.timedelta(seconds=10)
        receipts.append({
            **entry,
            "exeSHA256": binaries[arm]["exeSHA256"],
            "started": t0.isoformat(),
            "ended": t1.isoformat(),
            "status": "passed",
            "manifestSHA256": acceptance.digest(pkg / "Manifest.json"),
        })
    acceptance.save(exp_dir / "Processes.json", receipts)
    acceptance.save(exp_dir / "Completion.json", {"status": "passed", "ended": base_time.isoformat(), "processes": len(receipts)})
    acceptance.save(exp_dir / "Manifest.json", {
        str(p.relative_to(exp_dir).as_posix()): acceptance.digest(p)
        for p in sorted(exp_dir.rglob("*")) if p.is_file() and p.name != "Manifest.json"
    })
    return exp_dir


class TestVirtualShadowMapDirectionalProjection(unittest.TestCase):
    def test_prepare_cases_generates_zero_retired_keys_and_valid_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "Cases"
            dp.prepare_cases(out, blocks=3)
            budget = dp.verify_budget(acceptance.read(out / "Budget.json"))
            self.assertEqual(budget["workloads"], ["Sponza", "MixedCombined", "MixedSplit"])
            self.assertEqual(budget["confirmation"]["blocksPerWorkload"], 3)
            self.assertEqual(budget["confirmation"]["processesPerWorkload"], 12)
            for wl in dp.WORKLOADS:
                for subdir, phase in (("Diagnostic", "diagnostic"), ("Timing", "confirmation")):
                    spec = acceptance.read(out / subdir / f"{wl}-{subdir}Cases.json")
                    graph = acceptance.read(out / subdir / f"{wl}-{subdir}.json")
                    bitset.reject_retired_properties(graph)
                    dp._validate_workload_spec(spec, graph, wl, phase)
                    shadows = next(n for n in graph["nodes"] if n["name"] == "Shadows")
                    for retired in bitset.RETIRED_PROPERTIES:
                        self.assertNotIn(retired, shadows["properties"])
            # MixedSplit diagnostic must keep benchmarkGPUWork=false so splitCelestialLocal runs!
            split_diag_graph = acceptance.read(out / "Diagnostic/MixedSplit-Diagnostic.json")
            split_shadows = next(n for n in split_diag_graph["nodes"] if n["name"] == "Shadows")
            self.assertFalse(split_shadows["properties"]["benchmarkGPUWork"])
            # Sponza & MixedCombined diagnostic keep benchmarkGPUWork=true.
            for wl in ("Sponza", "MixedCombined"):
                g = acceptance.read(out / f"Diagnostic/{wl}-Diagnostic.json")
                s = next(n for n in g["nodes"] if n["name"] == "Shadows")
                self.assertTrue(s["properties"]["benchmarkGPUWork"])

    def test_budget_rejects_post_hoc_timestamp_or_small_blocks(self):
        with self.assertRaises(ValueError):
            dp.build_budget(blocks=2)
        budget = dp.build_budget(created="2026-12-15T12:00:00+00:00")
        with self.assertRaises(ValueError):
            dp.verify_budget(budget, receipts=[{"started": "2026-12-15T11:59:00+00:00"}])

    def test_validate_two_binaries_and_build_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a, dir_b = root / "ref", root / "prod"
            dir_a.mkdir()
            dir_b.mkdir()
            (dir_a / "MetallicRHITestsVSM.exe").write_bytes(b"REF-BIN")
            (dir_b / "MetallicRHITestsVSM.exe").write_bytes(b"PROD-BIN")
            (dir_a / "shared.dll").write_bytes(b"DLL-V1")
            (dir_b / "shared.dll").write_bytes(b"DLL-V1")

            info = dp.validate_two_binaries(dir_a / "MetallicRHITestsVSM.exe", dir_b / "MetallicRHITestsVSM.exe")
            self.assertNotEqual(info["A"]["exeSHA256"], info["B"]["exeSHA256"])
            self.assertEqual(info["A"]["dlls"], info["B"]["dlls"])

            # Identical exes must be rejected.
            with self.assertRaises(ValueError):
                dp.validate_two_binaries(dir_a / "MetallicRHITestsVSM.exe", dir_a / "MetallicRHITestsVSM.exe")

            # Differing sibling DLL must be rejected.
            (dir_b / "shared.dll").write_bytes(b"DLL-V2")
            with self.assertRaises(ValueError):
                dp.validate_two_binaries(dir_a / "MetallicRHITestsVSM.exe", dir_b / "MetallicRHITestsVSM.exe")

            # Build directory check: Release & RelWithDebInfo accepted; Debug rejected.
            for build_type in ("Release", "RelWithDebInfo"):
                bdir = root / f"build-{build_type}"
                bdir.mkdir()
                (bdir / "CMakeCache.txt").write_text(f"CMAKE_BUILD_TYPE:STRING={build_type}\n", encoding="utf-8")
                res = dp.validate_build_directory(bdir, (dir_a / "MetallicRHITestsVSM.exe",))
                self.assertEqual(res["buildType"], build_type)
            debug_dir = root / "build-Debug"
            debug_dir.mkdir()
            (debug_dir / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Debug\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                dp.validate_build_directory(debug_dir, (dir_a / "MetallicRHITestsVSM.exe",))

    def test_validation_receipt_strict_metallic_validation_v1(self):
        dp._validate_vulkan_validation_receipt(
            {"validation": True, "validationMessages": _make_validation_receipt()},
            "proc-01",
            "diagnostic",
        )
        for bad in (
            {"validation": True, "validationMessages": _make_validation_receipt(count=1)},
            {"validation": True, "validationMessages": _make_validation_receipt(capture_failed=True)},
            {"validation": True, "validationMessages": _make_validation_receipt(encoding="legacy")},
            {"validation": True, "validationMessages": []},
            {"validation": True, "validationMessages": None},
            {"validation": False, "validationMessages": _make_validation_receipt()},
        ):
            with self.assertRaises(ValueError):
                dp._validate_vulkan_validation_receipt(bad, "proc-bad", "diagnostic")

    def test_shader_identity_and_separation_rules(self):
        for wl in dp.WORKLOADS:
            for phase in ("diagnostic", "confirmation"):
                s_a = dp.parse_shader_identity(_make_vsm_log(wl, "A", phase), wl, "A", phase)
                s_b = dp.parse_shader_identity(_make_vsm_log(wl, "B", phase), wl, "B", phase)
                dp.check_shader_separation([{"arm": "A", "shaders": s_a}, {"arm": "B", "shaders": s_b}], wl)
                # Mutating unrelated Mark SPIR-V must fail!
                s_b_bad = dp.parse_shader_identity(_make_vsm_log(wl, "B", phase, break_mark=True), wl, "B", phase)
                with self.assertRaises(ValueError):
                    dp.check_shader_separation([{"arm": "A", "shaders": s_a}, {"arm": "B", "shaders": s_b_bad}], wl)
        # MixedCombined must fail if onePass SPIR-V does not change between A and B.
        same_op = _sha("identical-onepass")
        sa = dp.parse_shader_identity(_make_vsm_log("MixedCombined", "A", "confirmation", one_pass_override=same_op), "MixedCombined", "A", "confirmation")
        sb = dp.parse_shader_identity(_make_vsm_log("MixedCombined", "B", "confirmation", one_pass_override=same_op), "MixedCombined", "B", "confirmation")
        with self.assertRaises(ValueError):
            dp.check_shader_separation([{"arm": "A", "shaders": sa}, {"arm": "B", "shaders": sb}], "MixedCombined")
        # MixedSplit must fail if local-only onePass SPIR-V changes between A and B.
        sa_sp = dp.parse_shader_identity(_make_vsm_log("MixedSplit", "A", "confirmation", one_pass_override=_sha("opA")), "MixedSplit", "A", "confirmation")
        sb_sp = dp.parse_shader_identity(_make_vsm_log("MixedSplit", "B", "confirmation", one_pass_override=_sha("opB")), "MixedSplit", "B", "confirmation")
        with self.assertRaises(ValueError):
            dp.check_shader_separation([{"arm": "A", "shaders": sa_sp}, {"arm": "B", "shaders": sb_sp}], "MixedSplit")

    def test_confirmation_comparison_gates_and_build_noise_classification(self):
        gates = dp.build_budget()["gates"]

        def make_rows(a_vals, b_vals):
            rows = []
            for blk in range(3):
                for idx, arm in enumerate(dp.BLOCK):
                    v = a_vals[blk] if arm == "A" else b_vals[blk]
                    rows.append({"index": blk * 4 + idx, "block": blk, "arm": arm, "metrics": v})
            return rows

        # Case 1: Clean gain + graph guard passed + noisy Build -> accept & Build marked unusable_noisy_excluded.
        a1 = [
            {"projectionMs": 2.00, "shadowsMs": 4.00, "graphMs": 10.00, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.10, "rasterMs": 0.2, "resetMs": 0.05},
            {"projectionMs": 2.02, "shadowsMs": 4.04, "graphMs": 10.05, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.40, "rasterMs": 0.2, "resetMs": 0.05},
            {"projectionMs": 1.98, "shadowsMs": 3.96, "graphMs": 9.95, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.15, "rasterMs": 0.2, "resetMs": 0.05},
        ]
        b1 = [
            {"projectionMs": 1.70, "shadowsMs": 3.70, "graphMs": 9.70, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.35, "rasterMs": 0.2, "resetMs": 0.05},
            {"projectionMs": 1.72, "shadowsMs": 3.74, "graphMs": 9.75, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.12, "rasterMs": 0.2, "resetMs": 0.05},
            {"projectionMs": 1.68, "shadowsMs": 3.66, "graphMs": 9.65, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.25, "rasterMs": 0.2, "resetMs": 0.05},
        ]
        c1 = dp.compute_confirmation_comparison(make_rows(a1, b1), 3, gates)
        self.assertEqual(c1["decision"], "accept")
        self.assertTrue(c1["graphGuardPassed"])
        self.assertGreater(c1["gains"]["projectionMs"]["lower95"], 0.10)
        self.assertEqual(c1["buildIntervalAssessment"]["status"], "unusable_noisy_excluded")
        self.assertFalse(c1["buildIntervalAssessment"]["includedInInference"])

        # Case 2: Graph 95% CI lower bound crosses -2% (like historical -2.19%) -> inconclusive!
        a2 = [
            {"projectionMs": 2.00, "shadowsMs": 4.00, "graphMs": 10.00, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.30, "rasterMs": 0.2, "resetMs": 0.05},
            {"projectionMs": 2.00, "shadowsMs": 4.00, "graphMs": 10.00, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.30, "rasterMs": 0.2, "resetMs": 0.05},
            {"projectionMs": 2.00, "shadowsMs": 4.00, "graphMs": 10.00, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.30, "rasterMs": 0.2, "resetMs": 0.05},
        ]
        b2 = [
            {"projectionMs": 1.75, "shadowsMs": 3.75, "graphMs": 9.65, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.30, "rasterMs": 0.2, "resetMs": 0.05},
            {"projectionMs": 1.76, "shadowsMs": 3.76, "graphMs": 9.95, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.30, "rasterMs": 0.2, "resetMs": 0.05},
            {"projectionMs": 1.74, "shadowsMs": 3.74, "graphMs": 9.88, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.30, "rasterMs": 0.2, "resetMs": 0.05},
        ]
        c2 = dp.compute_confirmation_comparison(make_rows(a2, b2), 3, gates)
        self.assertEqual(c2["decision"], "inconclusive")
        self.assertFalse(c2["graphGuardPassed"])
        self.assertEqual(c2["buildIntervalAssessment"]["status"], "interpretable")
        self.assertTrue(c2["buildIntervalAssessment"]["includedInInference"])

    def test_end_to_end_verify_report_and_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases_dir = root / "Cases"
            dp.prepare_cases(cases_dir, blocks=3)
            budget_path = cases_dir / "Budget.json"
            # Pin budget creation time strictly before synthetic process timestamps.
            budget = acceptance.read(budget_path)
            budget["created"] = "2026-12-15T00:00:00+00:00"
            acceptance.save(budget_path, budget)

            bin_dir = root / "bins"
            bin_dir.mkdir()
            exe_a = bin_dir / "MetallicRHITestsVSM-ref.exe"
            exe_b = bin_dir / "MetallicRHITestsVSM-prod.exe"
            dll = bin_dir / "slang.dll"
            exe_a.write_bytes(b"REF-VSM-BINARY")
            exe_b.write_bytes(b"PROD-VSM-BINARY")
            dll.write_bytes(b"SLANG-DLL")

            base_a = {"projectionMs": 2.00, "shadowsMs": 4.00, "graphMs": 10.00, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.30, "rasterMs": 0.2, "resetMs": 0.05}
            base_b = {"projectionMs": 1.75, "shadowsMs": 3.75, "graphMs": 9.75, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.30, "rasterMs": 0.2, "resetMs": 0.05}

            report_dirs = {}
            for wl in dp.WORKLOADS:
                diag_dir = _build_synthetic_experiment(
                    root / f"Diag-{wl}",
                    workload=wl,
                    phase="diagnostic",
                    cases_dir=cases_dir,
                    budget_path=budget_path,
                    exe_a=exe_a,
                    exe_b=exe_b,
                    dll_a=dll,
                    dll_b=dll,
                    metrics_by_process=[base_a, base_b],
                )
                diag_res = dp.verify(diag_dir, budget_path=budget_path)
                self.assertEqual(diag_res["status"], "diagnostic_passed")
                self.assertTrue(diag_res["diagnosticComparison"]["allShadowByteExact"])

                conf_metrics = [
                    {**base_a, "projectionMs": base_a["projectionMs"] + 0.01 * (i // 4)} if arm == "A"
                    else {**base_b, "projectionMs": base_b["projectionMs"] + 0.01 * (i // 4)}
                    for i, arm in enumerate(dp.BLOCK * 3)
                ]
                conf_dir = _build_synthetic_experiment(
                    root / f"Conf-{wl}",
                    workload=wl,
                    phase="confirmation",
                    cases_dir=cases_dir,
                    budget_path=budget_path,
                    exe_a=exe_a,
                    exe_b=exe_b,
                    dll_a=dll,
                    dll_b=dll,
                    metrics_by_process=conf_metrics,
                    diagnostic_dir=diag_dir,
                )
                rep_dir = root / f"Report-{wl}"
                dp.report(SimpleNamespace(source=conf_dir, output=rep_dir, budget=budget_path, diagnostic=diag_dir))
                decision = acceptance.read(rep_dir / "Decision.json")
                self.assertEqual(decision["decision"], "accept")
                self.assertTrue(decision["graphGuardPassed"])
                report_dirs[wl] = rep_dir

            summary_dir = root / "Summary"
            dp.summarize(SimpleNamespace(
                sponza=report_dirs["Sponza"],
                mixed_combined=report_dirs["MixedCombined"],
                mixed_split=report_dirs["MixedSplit"],
                output=summary_dir,
            ))
            combined = acceptance.read(summary_dir / "CombinedSummary.json")
            self.assertEqual(combined["overallDecision"], "confirm_keep_production_default")
            self.assertTrue(combined["allGraphGuardsPassed"])
            self.assertTrue(combined["combinedVsSplitOnePassSeparated"])
            self.assertNotEqual(combined["combinedOnePassSpirvB"], combined["splitLocalOnlyOnePassSpirvB"])
            self.assertTrue((summary_dir / "CombinedReport.md").is_file())

    def test_diagnostic_rejects_excessive_shadow_mismatch_and_allows_tiny_fma_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases_dir = root / "Cases"
            dp.prepare_cases(cases_dir, blocks=3, workloads=("Sponza",))
            budget_path = cases_dir / "Budget.json"
            budget = acceptance.read(budget_path)
            budget["created"] = "2026-12-15T00:00:00+00:00"
            acceptance.save(budget_path, budget)
            bin_dir = root / "bins"
            bin_dir.mkdir()
            exe_a, exe_b, dll = bin_dir / "ref.exe", bin_dir / "prod.exe", bin_dir / "d.dll"
            exe_a.write_bytes(b"A")
            exe_b.write_bytes(b"B")
            dll.write_bytes(b"D")
            m = {"projectionMs": 2.0, "shadowsMs": 4.0, "graphMs": 10.0, "markMs": 1.0, "allocatorMs": 0.1, "buildMs": 0.3, "rasterMs": 0.2, "resetMs": 0.05}
            # 1 of 4 pixels = 25% mismatch > 0.5% -> must fail!
            bad_diag = _build_synthetic_experiment(
                root / "DiagBad",
                workload="Sponza",
                phase="diagnostic",
                cases_dir=cases_dir,
                budget_path=budget_path,
                exe_a=exe_a,
                exe_b=exe_b,
                dll_a=dll,
                dll_b=dll,
                metrics_by_process=[m, m],
                shadow_bytes_b=bytes([254, 255, 255, 255]),
            )
            with self.assertRaises(ValueError):
                dp.verify(bad_diag, budget_path=budget_path)

            # Direct unit check of _compare_raw_shadow_bytes for tiny FMA parity (1/1000 pixels = 0.1% <= 0.5%).
            a_bytes = bytes([255] * 1000)
            b_bytes = bytes([254] + [255] * 999)
            cmp_res = dp._compare_raw_shadow_bytes(a_bytes, b_bytes, 100, 10, 1)
            self.assertFalse(cmp_res["byteExact"])
            self.assertEqual(cmp_res["differingPixels"], 1)
            self.assertAlmostEqual(cmp_res["mismatchFraction"], 0.001, places=6)


if __name__ == "__main__":
    unittest.main()
