"""Unit tests for Tools/Perf/VirtualShadowMapAdaptiveRayCount.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

PERF_DIR = Path(__file__).resolve().parents[2] / "Tools/Perf"
if str(PERF_DIR) not in sys.path:
    sys.path.insert(0, str(PERF_DIR))

import VirtualShadowMapAcceptance as acceptance
import VirtualShadowMapAdaptiveRayCount as arc
import VirtualShadowMapGPUProfile as profile


WORK_COUNTERS_V7 = profile.WORK_COUNTERS_BY_VERSION[7]
SHA_REF_PROJ = "1" * 64
SHA_PROD_PROJ = "2" * 64
SHA_REF_ONEPASS = "3" * 64
SHA_PROD_ONEPASS = "4" * 64
SHA_MARK = "a" * 64
SHA_BUILD = "b" * 64
SHA_RASTER = "c" * 64
SHA_PROPAGATE = "d" * 64


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_sections(projection_ms: float, *, face_count: int = 1, one_pass: bool = False) -> tuple[float, list[dict]]:
    root = profile.ROOT_PARENT
    sections = []
    reset_ms = 0.002
    mark_ms = 0.020
    alloc_ms = 0.005
    build_ms = 0.012
    raster_ms = 0.005
    for _ in range(face_count):
        sections.extend([
            {"name": "VSM reset", "gpuMs": reset_ms, "parent": root},
            {"name": "VSM mark", "gpuMs": mark_ms, "parent": root},
            {"name": "VSM allocator", "gpuMs": alloc_ms, "parent": root},
            {"name": "VSM build", "gpuMs": build_ms, "parent": root},
            {"name": "VSM raster", "gpuMs": raster_ms, "parent": root},
        ])
    if one_pass:
        sections.append({"name": profile.ONE_PASS_PROJECTION_SECTION, "gpuMs": projection_ms, "parent": root})
    else:
        for _ in range(face_count):
            sections.append({"name": "VSM projection", "gpuMs": projection_ms / face_count, "parent": root})
    stage_sum = face_count * (reset_ms + mark_ms + alloc_ms + build_ms + raster_ms) + projection_ms
    shadows_ms = stage_sum + 0.050
    return shadows_ms, sections


def _make_work_counters(
    *,
    receivers: int,
    ray_count: int,
    arc_on: bool,
    lit: int,
    umbra: int,
    saved_rays: int,
    mapping_loads: int,
    atlas_loads: int,
    page_table_loads: int = 0,
    mapped_ancestors: int = 0,
    slow_paths: int = 0,
    saved_rays_offset: int = 0,
) -> dict[str, int]:
    total_rays = receivers * ray_count
    traced_rays = total_rays - saved_rays if arc_on else total_rays
    values = {name: 0 for name in WORK_COUNTERS_V7}
    values.update({
        "markReceiverDispatches": receivers,
        "markPageRequests": 1200 + (5 if arc_on else 0),  # unstable counter ignored
        "markReceiverMaskAtomicOrs": 300 + (3 if arc_on else 0),  # unstable counter ignored
        "buildActiveTriangleSlots": 4000,
        "rasterFineGroups": 12,
        "projectionReceivers": receivers,
        "projectionRays": traced_rays,
        "projectionAtlasLoads": atlas_loads,
        "projectionAdaptiveLitReceivers": lit if arc_on else 0,
        "projectionAdaptiveUmbraReceivers": umbra if arc_on else 0,
        "projectionAdaptiveSavedRays": (saved_rays + saved_rays_offset) if arc_on else 0,
        "projectionPageTableLoads": page_table_loads,
        "projectionMappingLoads": mapping_loads,
        "projectionMappedAncestors": mapped_ancestors,
        "projectionMappingSlowPaths": slow_paths,
    })
    return values


def _write_synthetic_package(
    pkg_dir: Path,
    *,
    spec: dict,
    graph: dict,
    arm: str,
    exe_path: Path,
    exe_sha: str,
    phase: str,
    ray_count: int,
    projection_ms: float,
    graph_ms: float,
    source_hashes: dict[str, str],
    one_pass: bool = False,
    depth_corrupt: bool = False,
    break_conservation: bool = False,
) -> None:
    is_diag = phase == "diagnostic"
    pkg_dir.mkdir(parents=True, exist_ok=False)
    run_dir = pkg_dir / "run-1"
    run_dir.mkdir()

    width, height = 8, 6
    layers = 9 if one_pass else 1
    case_id = spec["cases"][0]["id"]
    frames_count = spec["frames"]
    warmup = spec["warmupFrames"]
    arc_on = arm == "B"

    captures = []
    if is_diag:
        for frame_idx in arc.CAPTURE_FRAMES:
            stem = f"{case_id}-{frame_idx}"
            # Depth (D32Sfloat) — identical across arms unless depth_corrupt is tested.
            depth = np.full((1, height, width), 0.5, dtype="<f4")
            if depth_corrupt and arc_on and frame_idx == 16:
                depth[0, 1, 2] = 0.75
            depth_bytes = depth.tobytes()
            depth_file = f"{stem}-depth.bin"
            (run_dir / depth_file).write_bytes(depth_bytes)

            # Visibility (R32Uint) — identical across arms.
            vis = np.full((1, height, width), 7, dtype="<u4")
            vis_bytes = vis.tobytes()
            vis_file = f"{stem}-visibility.bin"
            (run_dir / vis_file).write_bytes(vis_bytes)

            # Shadows (R8Unorm) — localized ARC diff on a few pixels.
            shadow = np.full((layers, height, width), 128, dtype=np.uint8)
            if arc_on:
                delta = 64 if frame_idx == 16 else 16
                shadow[0, 2, 3] = 128 + delta
                shadow[0, 4, 5] = 128 - (delta // 2)
                if layers > 1:
                    shadow[3, 1, 1] = 128 + 32
            shadow_bytes = shadow.tobytes()
            shadow_file = f"{stem}-shadow.bin"
            (run_dir / shadow_file).write_bytes(shadow_bytes)

            # Linear HDR (RGBA16Sfloat) — localized ARC diff matching shadow pixels.
            hdr = np.full((1, height, width, 4), 0.25, dtype="<f2")
            hdr[:, :, :, 3] = 1.0
            if arc_on:
                hdr[0, 2, 3, :3] = np.array([0.75, 0.50, 0.375], dtype="<f2")
                hdr[0, 4, 5, :3] = np.array([0.125, 0.25, 0.25], dtype="<f2")
            hdr_bytes = hdr.tobytes()
            hdr_file = f"{stem}-hdr.bin"
            (run_dir / hdr_file).write_bytes(hdr_bytes)

            # Presentation PNG (RGBA8)
            png_arr = np.full((height, width, 4), 100, dtype=np.uint8)
            png_arr[:, :, 3] = 255
            if arc_on:
                png_arr[2, 3, :3] = [140, 120, 110]
            png_file = f"{stem}.png"
            Image.fromarray(png_arr, mode="RGBA").save(run_dir / png_file)
            png_raw_bytes = png_arr.tobytes()

            captures.append({
                "frame": frame_idx,
                "file": png_file,
                "rawSha256": _sha256_bytes(png_raw_bytes),
                "depthSha256": _sha256_bytes(depth_bytes),
                "shadowSha256": _sha256_bytes(shadow_bytes),
                "linearHDR": {
                    "output": "Deferred.color",
                    "format": "RGBA16Sfloat",
                    "width": width,
                    "height": height,
                    "components": width * height * 4,
                    "nonfiniteComponents": 0,
                    "rawSha256": _sha256_bytes(hdr_bytes),
                },
                "rawImages": {
                    "Shadows.shadows": {
                        "file": shadow_file,
                        "format": "R8Unorm",
                        "width": width,
                        "height": height,
                        "layerCount": layers,
                        "bytesPerPixel": 1,
                        "byteLength": len(shadow_bytes),
                        "rawSha256": _sha256_bytes(shadow_bytes),
                    },
                    "VBuffer.depth": {
                        "file": depth_file,
                        "format": "D32Sfloat",
                        "width": width,
                        "height": height,
                        "layerCount": 1,
                        "bytesPerPixel": 4,
                        "byteLength": len(depth_bytes),
                        "rawSha256": _sha256_bytes(depth_bytes),
                    },
                    "VBuffer.visibility": {
                        "file": vis_file,
                        "format": "R32Uint",
                        "width": width,
                        "height": height,
                        "layerCount": 1,
                        "bytesPerPixel": 4,
                        "byteLength": len(vis_bytes),
                        "rawSha256": _sha256_bytes(vis_bytes),
                    },
                    "Deferred.color": {
                        "file": hdr_file,
                        "format": "RGBA16Sfloat",
                        "width": width,
                        "height": height,
                        "layerCount": 1,
                        "bytesPerPixel": 8,
                        "byteLength": len(hdr_bytes),
                        "rawSha256": _sha256_bytes(hdr_bytes),
                    },
                },
            })

    lights_entries = (
        [{"kind": 0, "faceCount": 1}, {"kind": 0, "faceCount": 1}, {"kind": 2, "faceCount": 6}, {"kind": 1, "faceCount": 1}]
        if one_pass
        else [{"kind": 0, "faceCount": 1}]
    )
    face_pairs = [(li, f) for li, ent in enumerate(lights_entries) for f in range(ent["faceCount"])]
    frames_json = []
    for f_idx in range(frames_count):
        receivers = 1000
        if ray_count == 2:
            lit, umbra, saved = 400, 0, 400
        else:
            lit, umbra, saved = 300, 200, 300 * 7 + 200 * 6
        saved_offset = -1 if (break_conservation and arc_on and f_idx == 20) else 0
        mapping_loads = (receivers * ray_count * 6) if not arc_on else (receivers * ray_count * 6 - saved * 5)
        atlas_loads = (receivers * ray_count * 4) if not arc_on else (receivers * ray_count * 4 - saved * 3)
        stats = [100] * 30 + [8000 if not arc_on else 5000, 0]
        stats[5] = 0
        stats[9] = 0
        shadow_payload = {
            "header": {"admittedCount": len(lights_entries), "admittedFaceCount": layers, "budgetDroppedCount": 0},
            "lights": lights_entries,
            "totals": stats,
            "projectionMode": "one-pass" if one_pass else "per-face",
        }
        if is_diag:
            shadow_payload["gpuWork"] = {
                "enabled": True,
                "version": 7,
                "faces": [
                    {
                        "lightIndex": li,
                        "face": face,
                        "counters": _make_work_counters(
                            receivers=receivers,
                            ray_count=ray_count,
                            arc_on=arc_on,
                            lit=lit,
                            umbra=umbra,
                            saved_rays=saved,
                            mapping_loads=mapping_loads,
                            atlas_loads=atlas_loads,
                            saved_rays_offset=saved_offset,
                        ),
                    }
                    for li, face in face_pairs
                ],
            }
            shadow_payload["gpuBuildDiagnostics"] = {
                "enabled": True,
                "version": 7,
                "faces": [
                    {"lightIndex": li, "face": face, "counters": {f"diag{i}": 10 + i for i in range(60)}}
                    for li, face in face_pairs
                ],
            }

        shadows_ms, sections = _make_sections(projection_ms, face_count=layers, one_pass=one_pass)
        frames_json.append({
            "frame": f_idx,
            "warmup": f_idx < warmup,
            "graphMs": graph_ms,
            "nodes": [
                {"name": "Shadows", "type": "VirtualShadowMapLightsPass", "gpuMs": shadows_ms, "sections": sections},
            ],
            "memory": {
                "liveAllocationBytes": 16 << 20,
                "rayTracingAllocationBytes": 0,
                "clasAllocationBytes": 0,
                "domains": {
                    "RayTracing": {"peakAllocationBytes": 0},
                    "CLAS": {"peakAllocationBytes": 0},
                },
            },
            "shadow": shadow_payload,
        })

    resolved_graph = json.loads(json.dumps(graph))
    for node in resolved_graph["nodes"]:
        node.setdefault("properties", {})

    acceptance.save(run_dir / "VirtualShadowMapAcceptance.json", {
        "protocol": "virtual-shadow-map-acceptance-v2",
        "status": "passed",
        "mode": "diagnostic" if is_diag else "timing",
        "validation": is_diag,
        "performanceEligible": not is_diag,
        "cases": [{
            "id": case_id,
            "status": "passed",
            "noRayTracingAllocations": True,
            "noRayQueryOrRTAS": True,
            "resolvedGraph": resolved_graph,
            "captures": captures,
            "comparisons": [],
            "frames": frames_json,
        }],
    })

    proj_sha = SHA_PROD_PROJ if arc_on else SHA_REF_PROJ
    onepass_sha = SHA_PROD_ONEPASS if arc_on else SHA_REF_ONEPASS
    arc_str = "true" if arc_on else "false"
    log_lines = [
        f"[info] [VSMShader] entry=vsmMarkMain spirvSHA256={SHA_MARK} optimizeMark=true adaptiveRayCount=false dirtyPageHierarchy=false",
        f"[info] [VSMShader] entry=vsmBuildMain spirvSHA256={SHA_BUILD} optimizeMark=true adaptiveRayCount=false dirtyPageHierarchy=false",
        f"[info] [VSMShader] entry=vsmRasterMeshMain spirvSHA256={SHA_RASTER} optimizeMark=true adaptiveRayCount=false dirtyPageHierarchy=false",
        f"[info] [VSMShader] entry=vsmProjectMain spirvSHA256={proj_sha} optimizeMark=true adaptiveRayCount={arc_str} dirtyPageHierarchy=false",
        f"[info] [VSMMappingShader] entry=vsmProjectMain propagatedMapping=true spirvSHA256={proj_sha}",
        f"[info] [VSMMappingShader] entry=vsmPropagateMappingMain propagatedMapping=true spirvSHA256={SHA_PROPAGATE}",
    ]
    if one_pass:
        log_lines.append(
            f"[info] [VSMOnePassShader] entry=vsmProjectOnePassMain spirvSHA256={onepass_sha} "
            f"work={str(is_diag).lower()} projectionStatistics=false refinedReceiver=true lightGrid=true adaptiveRayCount={arc_str}"
        )
        log_lines.append(
            f"[info] [VSMMappingShader] entry=vsmProjectOnePassMain propagatedMapping=true spirvSHA256={onepass_sha}"
        )
    (run_dir / "Process.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    manifest_path = Path(spec["_manifestPath"])
    graph_path = Path(spec["_graphPath"])
    clean_spec = {k: v for k, v in spec.items() if not k.startswith("_")}
    acceptance.save(pkg_dir / "Cases.json", clean_spec)
    acceptance.save(pkg_dir / "Identity.json", {
        "inputs": {
            str(manifest_path): acceptance.digest(manifest_path),
            str(graph_path): acceptance.digest(graph_path),
        },
        "sources": source_hashes,
        "binaries": {str(exe_path): exe_sha},
    })
    acceptance.save(pkg_dir / "Processes.json", [{"exitCode": 0, "timedOut": False, "captureValid": True}])
    acceptance.save(pkg_dir / "Integrity.json", {
        "sourceAndInputsUnchanged": True,
        "binariesUnchanged": True,
        "requestedRuns": 1,
        "completedRuns": 1,
    })
    acceptance.save(pkg_dir / "Manifest.json", {
        str(p.relative_to(pkg_dir)): acceptance.digest(p)
        for p in sorted(pkg_dir.rglob("*"))
        if p.is_file() and p.name != "Manifest.json"
    })


def _seal_batch(
    batch_dir: Path,
    *,
    plan: dict,
    spec: dict,
    graph: dict,
    ref_exe: Path,
    prod_exe: Path,
    ray_count: int,
    one_pass: bool = False,
    depth_corrupt: bool = False,
    break_conservation: bool = False,
) -> None:
    batch_dir.mkdir(parents=True, exist_ok=False)
    acceptance.save(batch_dir / "Plan.json", plan)
    source_hashes = {"Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp": "f" * 64}
    receipts = []
    t0 = 10
    for idx, item in enumerate(plan["processes"]):
        arm = item["arm"]
        exe = ref_exe if arm == "A" else prod_exe
        exe_sha = plan["binaries"][arm]["sha256"]
        proj_ms = 0.250 if arm == "A" else (0.180 if ray_count == 8 else 0.240)
        graph_ms = 1.350 if arm == "A" else (1.280 if ray_count == 8 else 1.340)
        pkg_dir = batch_dir / item["package"]
        _write_synthetic_package(
            pkg_dir,
            spec=spec,
            graph=graph,
            arm=arm,
            exe_path=exe,
            exe_sha=exe_sha,
            phase=plan["phase"],
            ray_count=ray_count,
            projection_ms=proj_ms,
            graph_ms=graph_ms,
            source_hashes=source_hashes,
            one_pass=one_pass,
            depth_corrupt=depth_corrupt,
            break_conservation=break_conservation,
        )
        receipts.append({
            **item,
            "started": f"2026-12-15T00:{t0 + idx:02d}:00+00:00",
            "ended": f"2026-12-15T00:{t0 + idx:02d}:30+00:00",
            "status": "passed",
            "exeSHA256": exe_sha,
            "manifestSHA256": acceptance.digest(pkg_dir / "Manifest.json"),
        })
    acceptance.save(batch_dir / "Processes.json", receipts)
    acceptance.save(batch_dir / "Manifest.json", {
        str(p.relative_to(batch_dir)): acceptance.digest(p)
        for p in sorted(batch_dir.rglob("*"))
        if p.is_file() and p.name != "Manifest.json"
    })


class VirtualShadowMapAdaptiveRayCountTests(unittest.TestCase):
    def test_prepare_cases_builds_all_three_workloads_without_retired_properties(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cases"
            arc.prepare_cases(SimpleNamespace(output=out, workloads=list(arc.WORKLOADS), blocks=3))
            budget = acceptance.read(out / "Budget.json")
            self.assertEqual(budget["protocol"], arc.BUDGET_PROTOCOL)
            self.assertEqual(budget["timing"]["blocks"], 3)
            catalog = acceptance.read(out / "Catalog.json")
            self.assertEqual(set(catalog["manifests"]), {"Sponza8x8", "Sponza2x16", "Mixed8x8"})

            for name, cfg in arc.WORKLOADS.items():
                for phase in ("diagnostic", "timing"):
                    manifest_path = out / catalog["manifests"][name][phase]
                    spec = acceptance.read(manifest_path)
                    graph = acceptance.read(manifest_path.parent / spec["cases"][0]["graph"])
                    shadows = next(n for n in graph["nodes"] if n["name"] == "Shadows")
                    self.assertEqual(shadows["properties"]["smrtRayCount"], cfg["smrtRayCount"])
                    self.assertEqual(shadows["properties"]["smrtSamplesPerRay"], cfg["smrtSamplesPerRay"])
                    self.assertEqual(spec["cases"][0]["freezeStreamingFrame"], 16)
                    self.assertEqual(spec["cases"][0]["events"][0]["forceShadowRedraw"], True)
                    arc.validate_case(spec, graph, phase, name)

    def test_schedule_enforces_minimum_three_abba_blocks(self):
        self.assertEqual([p["arm"] for p in arc.schedule("diagnostic", 0)], ["A", "B"])
        self.assertEqual([p["arm"] for p in arc.schedule("timing", 3)], ["A", "B", "B", "A"] * 3)
        with self.assertRaises(ValueError):
            arc.schedule("timing", 2)

    def test_shader_audit_checks_projection_differs_and_non_projection_identical(self):
        log_a = (
            f"[VSMShader] entry=vsmMarkMain spirvSHA256={SHA_MARK} adaptiveRayCount=false\n"
            f"[VSMShader] entry=vsmProjectMain spirvSHA256={SHA_REF_PROJ} adaptiveRayCount=false\n"
            f"[VSMMappingShader] entry=vsmPropagateMappingMain propagatedMapping=true spirvSHA256={SHA_PROPAGATE}\n"
        )
        log_b = (
            f"[VSMShader] entry=vsmMarkMain spirvSHA256={SHA_MARK} adaptiveRayCount=false\n"
            f"[VSMShader] entry=vsmProjectMain spirvSHA256={SHA_PROD_PROJ} adaptiveRayCount=true\n"
            f"[VSMMappingShader] entry=vsmPropagateMappingMain propagatedMapping=true spirvSHA256={SHA_PROPAGATE}\n"
        )
        parsed_a = arc.parse_arc_shaders(log_a, "A")
        parsed_b = arc.parse_arc_shaders(log_b, "B")
        audit = arc.verify_arm_shader_audit(parsed_a, parsed_b)
        self.assertTrue(audit["projectionEntriesDiffer"])
        self.assertTrue(audit["nonProjectionEntriesIdentical"])
        self.assertEqual(audit["changedProjectionEntries"], ["vsmProjectMain"])

        # Reject wrong adaptiveRayCount flag for Arm B.
        with self.assertRaises(ValueError):
            arc.parse_arc_shaders(log_a, "B")

        # Reject changed non-projection SPIR-V.
        log_b_bad_mark = log_b.replace(SHA_MARK, "e" * 64)
        with self.assertRaises(ValueError):
            arc.verify_arm_shader_audit(parsed_a, arc.parse_arc_shaders(log_b_bad_mark, "B"))

    def test_compare_images_reports_exact_pixels_bbox_and_top_locations(self):
        a_u8 = np.full((2, 6, 8), 100, dtype=np.uint8)
        b_u8 = a_u8.copy()
        b_u8[0, 1, 2] = 150
        b_u8[1, 4, 6] = 20
        sh = arc.compare_u8_layers(a_u8, b_u8)
        self.assertEqual(sh["diffPixels"], 2)
        self.assertEqual(sh["maxAbsDiffU8"], 80)
        self.assertEqual(sh["bbox"], [2, 1, 6, 4])
        self.assertEqual(sh["topLocations"][0]["layer"], 1)
        self.assertEqual((sh["topLocations"][0]["x"], sh["topLocations"][0]["y"]), (6, 4))
        self.assertEqual(sh["topLocations"][0]["absDiffU8"], 80)

        a_hdr = np.zeros((4, 5, 4), dtype=np.float16)
        b_hdr = a_hdr.copy()
        b_hdr[2, 3, :3] = np.array([0.5, 0.25, 0.125], dtype=np.float16)
        hd = arc.compare_hdr_rgba(a_hdr, b_hdr)
        self.assertEqual(hd["diffPixels"], 1)
        self.assertAlmostEqual(hd["maxAbsDiff"], 0.5, places=4)
        self.assertEqual(hd["bbox"], [3, 2, 3, 2])
        self.assertEqual((hd["topLocations"][0]["x"], hd["topLocations"][0]["y"]), (3, 2))

        a_png = np.full((4, 5, 4), 80, dtype=np.uint8)
        b_png = a_png.copy()
        b_png[3, 1, 0] = 110
        pn = arc.compare_png_rgba(a_png, b_png)
        self.assertEqual(pn["diffPixels"], 1)
        self.assertEqual(pn["maxAbsDiffU8"], 30)
        self.assertEqual(pn["bbox"], [1, 3, 1, 3])

    def test_end_to_end_report_8x8_and_2x16_and_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases_dir = root / "cases"
            arc.prepare_cases(SimpleNamespace(output=cases_dir, workloads=["Sponza8x8", "Sponza2x16", "Mixed8x8"], blocks=3))
            ref_exe = root / "ref.exe"
            prod_exe = root / "prod.exe"
            ref_exe.write_bytes(b"ref-arc-off-binary")
            prod_exe.write_bytes(b"prod-arc-on-binary")

            for workload, one_pass in (("Sponza8x8", False), ("Sponza2x16", False), ("Mixed8x8", True)):
                ray_count = int(arc.WORKLOADS[workload]["smrtRayCount"])
                diag_plan = arc.prepare_plan(SimpleNamespace(
                    cases_dir=cases_dir, workload=workload, phase="diagnostic",
                    reference_exe=ref_exe, production_exe=prod_exe, blocks=0, timeout=60,
                ))
                diag_manifest = Path(diag_plan["input"]["cases"])
                diag_graph_path = Path(diag_plan["input"]["graph"])
                diag_spec = acceptance.read(diag_manifest)
                diag_spec["_manifestPath"] = str(diag_manifest)
                diag_spec["_graphPath"] = str(diag_graph_path)
                diag_graph = acceptance.read(diag_graph_path)
                diag_dir = root / f"diag-{workload}"
                _seal_batch(
                    diag_dir, plan=diag_plan, spec=diag_spec, graph=diag_graph,
                    ref_exe=ref_exe, prod_exe=prod_exe, ray_count=ray_count, one_pass=one_pass,
                )

                time_plan = arc.prepare_plan(SimpleNamespace(
                    cases_dir=cases_dir, workload=workload, phase="timing",
                    reference_exe=ref_exe, production_exe=prod_exe, blocks=3, timeout=60,
                ))
                time_manifest = Path(time_plan["input"]["cases"])
                time_graph_path = Path(time_plan["input"]["graph"])
                time_spec = acceptance.read(time_manifest)
                time_spec["_manifestPath"] = str(time_manifest)
                time_spec["_graphPath"] = str(time_graph_path)
                time_graph = acceptance.read(time_graph_path)
                time_dir = root / f"timing-{workload}"
                _seal_batch(
                    time_dir, plan=time_plan, spec=time_spec, graph=time_graph,
                    ref_exe=ref_exe, prod_exe=prod_exe, ray_count=ray_count, one_pass=one_pass,
                )

                rep_dir = root / f"report-{workload}"
                arc.report(SimpleNamespace(source=time_dir, output=rep_dir, diagnostic=diag_dir))
                summary = acceptance.read(rep_dir / "Summary.json")
                self.assertEqual(summary["workloadName"], workload)
                self.assertTrue(summary["diagnostic"]["rayConservationExact"])
                self.assertTrue(summary["diagnostic"]["imageDiffs"]["allDepthExactMatch"])
                self.assertGreater(summary["diagnostic"]["imageDiffs"]["frame16"]["shadow"]["diffPixels"], 0)
                self.assertTrue(summary["abba"]["ac5Gate"]["projectionGainMeets1Pct"])
                self.assertTrue((rep_dir / "Report.md").is_file())
                if ray_count == 2:
                    prod_totals = summary["diagnostic"]["jointCounters"]["productionArcOn"]["totals"]
                    self.assertEqual(prod_totals["projectionAdaptiveUmbraReceivers"], 0)
                    self.assertEqual(prod_totals["projectionAdaptiveSavedRays"], prod_totals["projectionAdaptiveLitReceivers"])
                else:
                    prod_totals = summary["diagnostic"]["jointCounters"]["productionArcOn"]["totals"]
                    self.assertGreater(prod_totals["projectionAdaptiveUmbraReceivers"], 0)

    def test_diagnostic_rejects_depth_mismatch_and_ray_conservation_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases_dir = root / "cases"
            arc.prepare_cases(SimpleNamespace(output=cases_dir, workloads=["Sponza8x8"], blocks=3))
            ref_exe = root / "ref.exe"
            prod_exe = root / "prod.exe"
            ref_exe.write_bytes(b"ref-binary-a")
            prod_exe.write_bytes(b"prod-binary-b")

            diag_plan = arc.prepare_plan(SimpleNamespace(
                cases_dir=cases_dir, workload="Sponza8x8", phase="diagnostic",
                reference_exe=ref_exe, production_exe=prod_exe, blocks=0, timeout=60,
            ))
            diag_manifest = Path(diag_plan["input"]["cases"])
            diag_graph_path = Path(diag_plan["input"]["graph"])
            diag_spec = acceptance.read(diag_manifest)
            diag_spec["_manifestPath"] = str(diag_manifest)
            diag_spec["_graphPath"] = str(diag_graph_path)
            diag_graph = acceptance.read(diag_graph_path)

            bad_depth_dir = root / "diag-bad-depth"
            _seal_batch(
                bad_depth_dir, plan=diag_plan, spec=diag_spec, graph=diag_graph,
                ref_exe=ref_exe, prod_exe=prod_exe, ray_count=8, depth_corrupt=True,
            )
            with self.assertRaisesRegex(ValueError, "VBuffer.depth differs"):
                arc.verify_source(bad_depth_dir, expected_phase="diagnostic")

            bad_rays_dir = root / "diag-bad-rays"
            _seal_batch(
                bad_rays_dir, plan=diag_plan, spec=diag_spec, graph=diag_graph,
                ref_exe=ref_exe, prod_exe=prod_exe, ray_count=8, break_conservation=True,
            )
            with self.assertRaisesRegex(ValueError, "ray conservation violated"):
                arc.verify_source(bad_rays_dir, expected_phase="diagnostic")


if __name__ == "__main__":
    unittest.main()
