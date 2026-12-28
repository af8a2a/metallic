#!/usr/bin/env python3
"""Rebuild the GeminiToon hero GLBs, external skins, rig and scene from the authored sources.

GeminiToonGeometry preserves the profile rings of hair, ear shells, eyes,
fabric and metalwork. Blender decimates the freeform surfaces, transfers skin
weights and writes MikkTSpace tangents. Only the dedicated Toon assets are
updated. The shared GeminiFullBody and GeminiToonFit sources stay intact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

# Freeform surfaces only. Grid, profile and jewelry budgets are set in GeminiToonGeometry.
TRI_TARGETS: dict[str, int] = {
    # toonFace
    "GeminiToon_Head": 8000,
    # main (active outfit & body)
    "Gemini_Gloves": 5200,
    "Gemini_Ivory": 2400,
    "Gemini_HairCap": 1200,
    # main (masked-out legacy proxies kept for rig eye pivots / index compatibility)
    "Gemini_Head": 2000,
    "Gemini_Eyes": 1600,
    "Gemini_Ears": 1200,
    "Gemini_EarFluff": 1200,
    "Gemini_Liner": 800,
    "Gemini_Lacrimal": 400,
}

# Meshes whose open boundary edges (e.g. head/body neck seam) stay pinned during collapse decimation.
PIN_BOUNDARY_MESHES = frozenset({"GeminiToon_Head"})

# These shells were split only for atlas seams. Collapse their shared edges
# as a unit while leaving both UV corners on the original chart.
WELD_SEAMS = frozenset({
    "Gemini_Gloves", "Gemini_Boot", "Gemini_Onyx", "Gemini_Gilt",
})

# Continuous smooth shells that transfer authored high-poly normals after decimation
# (multi-component trims like Gilt and Ivory keep geometric normals).
TRANSFER_NORMAL_MESHES: frozenset[str] = frozenset(
    {
        "GeminiToon_Head",
        "Gemini_Gloves",
    }
)

DEFAULT_BLENDER_CANDIDATES = (
    Path(r"E:\Blender\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe"),
)

# ---------------------------------------------------------------------------
# Blender Worker Mode (executed inside headless Blender Python)
# ---------------------------------------------------------------------------


def _box_project_uv(bm: Any) -> None:
    """Deterministic non-degenerate box projection normalized to [0.02..0.98]."""
    uv_layer = bm.loops.layers.uv.verify()
    coords = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
    if len(coords) == 0:
        return
    cmin = coords.min(axis=0)
    span = np.maximum(coords.max(axis=0) - cmin, 1e-4)
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            p = (np.array([loop.vert.co.x, loop.vert.co.y, loop.vert.co.z]) - cmin) / span
            if az >= ax and az >= ay:
                u, v = p[0], p[1]
            elif ax >= ay and ax >= az:
                u, v = p[2], p[1]
            else:
                u, v = p[0], p[2]
            loop[uv_layer].uv = (0.02 + 0.96 * float(u), 0.02 + 0.96 * float(v))


def _clean_non_manifold_bmesh(bm: Any, bmesh_mod: Any) -> int:
    """Remove duplicate vertices/faces and trim interior non-manifold slivers."""
    bmesh_mod.ops.remove_doubles(bm, verts=bm.verts[:], dist=5e-5)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Remove exact duplicate faces sharing identical vertex sets
    seen: set[tuple[int, ...]] = set()
    dup_faces = []
    for f in bm.faces:
        key = tuple(sorted(v.index for v in f.verts))
        if key in seen or f.calc_area() < 1e-11:
            dup_faces.append(f)
        else:
            seen.add(key)
    if dup_faces:
        bmesh_mod.ops.delete(bm, geom=dup_faces, context="FACES_ONLY")

    # Iteratively prune smallest-area interior faces causing edge_use > 2
    removed = len(dup_faces)
    for _ in range(4):
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        nm_edges = [e for e in bm.edges if len(e.link_faces) > 2]
        if not nm_edges:
            break
        to_del = set()
        for e in nm_edges:
            # Sort linked faces by area ascending; drop interior/smallest surplus faces
            linked = sorted(e.link_faces, key=lambda f: f.calc_area())
            surplus = len(linked) - 2
            for f in linked[:surplus]:
                to_del.add(f)
        if not to_del:
            break
        bmesh_mod.ops.delete(bm, geom=list(to_del), context="FACES_ONLY")
        removed += len(to_del)

    # Remove any orphaned loose verts
    loose = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose:
        bmesh_mod.ops.delete(bm, geom=loose, context="VERTS")
    return removed


def _split_fold_normals(mesh) -> None:
    """Break shading at sharp reversals before MikkTSpace sees the corner normals.

    On a tightly folded hem, a high-poly normal or a smoothed corner can end
    up on the opposite side of the simplified triangle. Keep the actual facet
    normal at that crease, without flattening adjacent panels or skin seams.
    """
    corners = np.empty((len(mesh.loops), 3), dtype=np.float32)
    facets = np.empty((len(mesh.polygons), 3), dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", corners.ravel())
    mesh.polygons.foreach_get("normal", facets.ravel())
    triangles = corners.reshape(-1, 3, 3)
    folded = np.sum(triangles.mean(1) * facets, axis=1) <= 0
    if folded.any():
        triangles[folded] = facets[folded, None]
        mesh.normals_split_custom_set(corners.tolist())
        mesh.update()


def run_blender_worker(work_dir: Path) -> None:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]

    job = json.loads((work_dir / "job.json").read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []

    for item in job["meshes"]:
        mesh_id = item["id"]
        mesh_name = item["name"]
        with np.load(work_dir / f"in_{mesh_id}.npz") as in_npz:
            pos = in_npz["pos"].astype(np.float32)
            orig_nor = in_npz["nor"].astype(np.float32) if "nor" in in_npz.files else None
            uv0 = in_npz["uv0"].astype(np.float32) if "uv0" in in_npz.files else None
            uv1 = in_npz["uv1"] if "uv1" in in_npz.files else None
            flat = in_npz["flat"] if "flat" in in_npz.files else None
            tris = in_npz["tris"].astype(np.int32)
            joints = in_npz["joints"].astype(np.uint16)
            weights = in_npz["weights"].astype(np.float32)
        target_tris = int(item.get("targetTris", 0))
        clean_nm = bool(item.get("cleanNonManifold", False))
        pull_bangs = bool(item.get("pullBangs", False))

        loop_uv = uv0[tris.ravel()] if uv0 is not None else None
        if mesh_name in WELD_SEAMS:
            identity = np.column_stack((pos, joints, weights))
            _, keep, shared = np.unique(identity, axis=0, return_index=True, return_inverse=True)
            pos, joints, weights = pos[keep], joints[keep], weights[keep]
            if orig_nor is not None:
                orig_nor = orig_nor[keep]
            tris = shared.ravel()[tris]

        # Clear scene cleanly between meshes
        bpy.ops.wm.read_factory_settings(use_empty=True)

        # Smoothly pull protruding front crest of HairBangs above z0=0.128m to fit Metallic <=40mm overlay window
        if pull_bangs:
            z0 = 0.1280
            mask = pos[:, 2] > z0
            pos = pos.copy()
            pos[mask, 2] = z0 + 0.36 * (pos[mask, 2] - z0)

        mesh = bpy.data.meshes.new(mesh_name)
        mesh.from_pydata(pos.tolist(), [], tris.tolist())
        mesh.update()

        obj = bpy.data.objects.new(mesh_name, mesh)
        bpy.context.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)

        # Attach UV0 on loops (if authored)
        has_input_uv0 = uv0 is not None
        if has_input_uv0:
            uv_layer = mesh.uv_layers.new(name="UVMap")
            uv_layer.data.foreach_set("uv", loop_uv.ravel())

        # Attach exact skin weights as vertex groups b<idx>
        used_bones = sorted(set(int(b) for b in joints[weights > 1e-5].tolist()))
        vg_map: dict[int, Any] = {}
        for b in used_bones:
            vg_map[b] = obj.vertex_groups.new(name=f"b{b}")
        for vi in range(len(pos)):
            for slot in range(4):
                w = float(weights[vi, slot])
                if w > 1e-5:
                    b = int(joints[vi, slot])
                    vg_map[b].add([vi], w, "REPLACE")

        # Smooth shading across faces
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

        # Snapshot high-poly reference with original authored normals before topology edits
        ref_obj = None
        if mesh_name in TRANSFER_NORMAL_MESHES:
            ref_mesh = mesh.copy()
            ref_mesh.polygons.foreach_set("use_smooth", [True] * len(ref_mesh.polygons))
            ref_mesh.normals_split_custom_set_from_vertices(orig_nor.tolist())
            ref_mesh.update()
            ref_obj = bpy.data.objects.new(mesh_name + "_ref", ref_mesh)
            bpy.context.collection.objects.link(ref_obj)

        # Optional non-manifold cleanup (Gemini_Ivory)
        nm_removed = 0
        if clean_nm:
            bm = bmesh.new()
            bm.from_mesh(mesh)
            nm_removed = _clean_non_manifold_bmesh(bm, bmesh)
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

        # Generate deterministic box UV0 for untextured meshes missing UV0
        if not has_input_uv0 or len(mesh.uv_layers) == 0:
            bm = bmesh.new()
            bm.from_mesh(mesh)
            _box_project_uv(bm)
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

        # Apply Collapse Decimate when over target triangle budget
        cur_tris = len(mesh.polygons)
        did_decimate = False
        if target_tris > 0 and cur_tris > int(target_tris * 1.05):
            pin_vg_name: str | None = None
            if mesh_name in PIN_BOUNDARY_MESHES:
                bm = bmesh.new()
                bm.from_mesh(mesh)
                b_verts = [v.index for v in bm.verts if v.is_boundary]
                bm.free()
                if b_verts:
                    pin_vg_name = "__pin_boundary__"
                    pin_vg = obj.vertex_groups.new(name=pin_vg_name)
                    pin_vg.add(b_verts, 1.0, "REPLACE")

            ratio = max(0.03, min(0.98, float(target_tris) / float(cur_tris)))
            mod = obj.modifiers.new(name="Decimate", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = ratio
            mod.use_collapse_triangulate = True
            if has_input_uv0:
                mod.delimit = {"UV"}
            if pin_vg_name is not None:
                mod.vertex_group = pin_vg_name
                mod.invert_vertex_group = True
                mod.vertex_group_factor = 1.0
            bpy.ops.object.modifier_apply(modifier=mod.name)
            if pin_vg_name is not None:
                stale_vg = obj.vertex_groups.get(pin_vg_name)
                if stale_vg is not None:
                    obj.vertex_groups.remove(stale_vg)
            did_decimate = True

        # Limit weights to max 4 and normalize cleanly
        if len(obj.vertex_groups) > 0:
            bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
            bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

        # Triangulate cleanly & transfer/preserve exact authored high-poly normals
        if did_decimate or clean_nm:
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="BEAUTY")
            bad_f = [f for f in bm.faces if f.calc_area() < 1e-12]
            if bad_f:
                bmesh.ops.delete(bm, geom=bad_f, context="FACES_ONLY")
            bm.to_mesh(mesh)
            bm.free()
            mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
            mesh.update()
            if ref_obj is not None:
                dt = obj.modifiers.new(name="TransferNormals", type="DATA_TRANSFER")
                dt.object = ref_obj
                dt.use_loop_data = True
                dt.data_types_loops = {"CUSTOM_NORMAL"}
                dt.loop_mapping = "NEAREST_POLYNOR"
                bpy.ops.object.modifier_apply(modifier=dt.name)
                mesh.update()
        elif orig_nor is not None and not pull_bangs and len(orig_nor) == len(mesh.vertices):
            # Preserve exact authored normals on untouched faceted crystals, stars, brows, lashes, lace, etc.
            mesh.normals_split_custom_set_from_vertices(orig_nor.tolist())
            mesh.update()
        else:
            if flat is not None:
                mesh.polygons.foreach_set("use_smooth", ~flat)
            elif uv1 is not None:
                # Flat end cuts have constant length. Keep their normals out
                # of the smooth sides of the lenses at the crown and tips.
                mesh.polygons.foreach_set("use_smooth", np.ptp(uv1[tris, 1], axis=1) > 0)
            else:
                mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
            mesh.update()

        # Re-read vertex group table (group index -> bone index)
        group_to_bone = {vg.index: int(vg.name[1:]) for vg in obj.vertex_groups if vg.name.startswith("b") and vg.name[1:].isdigit()}

        # Precompute per-mesh-vertex top-4 normalized (joints, weights)
        n_mverts = len(mesh.vertices)
        mv_j = np.zeros((n_mverts, 4), dtype=np.uint16)
        mv_w = np.zeros((n_mverts, 4), dtype=np.float32)
        for vi, v in enumerate(mesh.vertices):
            pairs = sorted(
                [(float(g.weight), group_to_bone[g.group]) for g in v.groups if g.group in group_to_bone and g.weight > 1e-6],
                reverse=True,
            )[:4]
            if not pairs:
                raise ValueError(f"Blender lost all influences for {mesh_name}, vertex {vi}")
            sw = sum(w for w, _ in pairs)
            for s_idx, (w, b) in enumerate(pairs):
                mv_j[vi, s_idx] = b
                mv_w[vi, s_idx] = w / sw

        # Compute Mikktspace tangents on UVMap
        _split_fold_normals(mesh)
        uv_name = mesh.uv_layers[0].name
        mesh.calc_tangents(uvmap=uv_name)
        uv_data = mesh.uv_layers[0].data

        # Build deduplicated split-vertex stream for glTF + .mcskin.bin 1-to-1 alignment
        vmap: dict[tuple[Any, ...], int] = {}
        out_pos: list[tuple[float, float, float]] = []
        out_nor: list[tuple[float, float, float]] = []
        out_tan: list[tuple[float, float, float, float]] = []
        out_uv0: list[tuple[float, float]] = []
        out_j: list[tuple[int, int, int, int]] = []
        out_w: list[tuple[float, float, float, float]] = []
        out_tris: list[tuple[int, int, int]] = []

        for poly in mesh.polygons:
            if poly.loop_total != 3:
                raise ValueError(f"Unexpected non-triangle in {mesh_name}")
            tri_idx = []
            for li in poly.loop_indices:
                lp = mesh.loops[li]
                vi = lp.vertex_index
                co = mesh.vertices[vi].co
                no = lp.normal
                # A constant-V end cut has no UV derivative. Mikk then emits
                # the X axis, which need not be tangent to the shaded surface.
                # Keep Mikk's handedness and orthogonalize in the split frame.
                ta = lp.tangent
                ta = ta - no * ta.dot(no)
                if ta.length < 1e-6:
                    # Only the direction in the tangent plane is undefined.
                    # Use the longest projected edge of this actual end cut.
                    edges = [mesh.vertices[i].co - co for i in poly.vertices if i != vi]
                    ta = max((edge - no * edge.dot(no) for edge in edges), key=lambda edge: edge.length_squared)
                if not np.isfinite(ta.length) or ta.length < 1e-9:
                    raise ValueError(f"Invalid tangent on {mesh_name}, corner {li}")
                ta.normalize()
                tx, ty, tz = ta
                tw = -1.0 if lp.bitangent_sign < 0.0 else 1.0
                uv = uv_data[li].uv
                u, v_coord = float(uv.x), float(uv.y)
                if not (np.isfinite(u) and np.isfinite(v_coord)):
                    raise ValueError(f"Non-finite UV on {mesh_name}, corner {li}")
                key = (
                    vi,
                    int(round(no.x * 2000)),
                    int(round(no.y * 2000)),
                    int(round(no.z * 2000)),
                    int(round(tx * 1000)),
                    int(round(ty * 1000)),
                    int(round(tz * 1000)),
                    1 if tw >= 0 else -1,
                    int(round(u * 20000)),
                    int(round(v_coord * 20000)),
                )
                oi = vmap.get(key)
                if oi is None:
                    oi = len(out_pos)
                    vmap[key] = oi
                    out_pos.append((float(co.x), float(co.y), float(co.z)))
                    out_nor.append((float(no.x), float(no.y), float(no.z)))
                    out_tan.append((tx, ty, tz, tw))
                    out_uv0.append((u, v_coord))
                    out_j.append((int(mv_j[vi, 0]), int(mv_j[vi, 1]), int(mv_j[vi, 2]), int(mv_j[vi, 3])))
                    out_w.append((float(mv_w[vi, 0]), float(mv_w[vi, 1]), float(mv_w[vi, 2]), float(mv_w[vi, 3])))
                tri_idx.append(oi)
            out_tris.append((tri_idx[0], tri_idx[1], tri_idx[2]))

        mesh.free_tangents()
        extra = {}
        if uv1 is not None:
            # Profiled hair bypasses decimation. Each split tangent corner
            # inherits the exact root-to-tip coordinate of its source point.
            extra["uv1"] = uv1[np.fromiter((key[0] for key in vmap), dtype=np.intp)]
        np.savez(
            work_dir / f"out_{mesh_id}.npz",
            pos=np.array(out_pos, dtype=np.float32),
            nor=np.array(out_nor, dtype=np.float32),
            tan=np.array(out_tan, dtype=np.float32),
            uv0=np.array(out_uv0, dtype=np.float32),
            joints=np.array(out_j, dtype=np.uint16),
            weights=np.array(out_w, dtype=np.float32),
            tris=np.array(out_tris, dtype=np.uint32),
            **extra,
        )
        results.append(
            {
                "id": mesh_id,
                "name": mesh_name,
                "inTris": int(len(tris)),
                "outTris": int(len(out_tris)),
                "inVerts": int(len(pos)),
                "outVerts": int(len(out_pos)),
                "nmRemoved": nm_removed,
            }
        )
        print(f"  [Blender] {mesh_name:24s}: tris {len(tris):6,d} -> {len(out_tris):6,d}, verts {len(pos):6,d} -> {len(out_pos):6,d}")

    (work_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Host Orchestrator (Textures, glTF/GLB & .mcskin.bin Packing, Scene Updates)
# ---------------------------------------------------------------------------


def _load_gltf_raw(path: Path) -> tuple[dict[str, Any], list[bytes]]:
    raw = path.read_bytes()
    buffers: list[bytes] = []
    if path.suffix.lower() == ".glb":
        clen, _ = struct.unpack_from("<2I", raw, 12)
        doc = json.loads(raw[20 : 20 + clen].decode("utf-8"))
        b_off = 20 + clen
        blen, _ = struct.unpack_from("<2I", raw, b_off)
        buffers.append(raw[b_off + 8 : b_off + 8 + blen])
        for bdef in doc.get("buffers", [])[1:]:
            uri = bdef.get("uri", "")
            if uri:
                buffers.append((path.parent / uri).read_bytes())
    else:
        doc = json.loads(raw.decode("utf-8-sig"))
        for bdef in doc.get("buffers", []):
            uri = bdef.get("uri", "")
            buffers.append((path.parent / uri).read_bytes())
    return doc, buffers


def _read_acc(doc: dict[str, Any], buffers: list[bytes], idx: int) -> np.ndarray:
    comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    acc = doc["accessors"][idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    buf = buffers[bv["buffer"]]
    dt = np.dtype(comp_map[acc["componentType"]]).newbyteorder("<")
    nc = type_map[acc["type"]]
    cnt = int(acc["count"])
    off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    arr = np.frombuffer(buf, dtype=dt, count=cnt * nc, offset=off).reshape(cnt, nc).copy()
    return arr if nc > 1 else arr.reshape(-1)


def _pad4(b: bytearray) -> None:
    while len(b) % 4 != 0:
        b.append(0)


def _write_optimized_glb_and_skin(
    glb_path: Path,
    skin_path: Path,
    src_doc: dict[str, Any],
    src_buffers: list[bytes],
    mesh_outputs: list[tuple[str, int, dict[str, np.ndarray]]],
    keep_tex_mat_indices: set[int],
    generator_name: str,
) -> list[dict[str, Any]]:
    """Pack positions, tangent frames, UV sets and the corresponding external skin."""
    bin_buf = bytearray()
    skin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    textures_out: list[dict[str, Any]] = []
    images_out: list[dict[str, Any]] = []
    samplers_out: list[dict[str, Any]] = list(src_doc.get("samplers", []))

    src_textures = src_doc.get("textures", [])
    src_images = src_doc.get("images", [])
    src_bvs = src_doc.get("bufferViews", [])
    tex_remap: dict[int, int] = {}
    img_remap: dict[int, int] = {}

    def copy_texture(old_tidx: int) -> int:
        if old_tidx in tex_remap:
            return tex_remap[old_tidx]
        tdef = dict(src_textures[old_tidx])
        if "source" in tdef:
            old_i = int(tdef["source"])
            if old_i not in img_remap:
                idef = dict(src_images[old_i])
                if "bufferView" in idef:
                    obv = src_bvs[int(idef["bufferView"])]
                    obuf = src_buffers[int(obv["buffer"])]
                    raw_img = obuf[int(obv.get("byteOffset", 0)) : int(obv.get("byteOffset", 0)) + int(obv["byteLength"])]
                    _pad4(bin_buf)
                    off = len(bin_buf)
                    bin_buf.extend(raw_img)
                    nbv = len(buffer_views)
                    buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw_img)})
                    idef["bufferView"] = nbv
                img_remap[old_i] = len(images_out)
                images_out.append(idef)
            tdef["source"] = img_remap[old_i]
        new_tidx = len(textures_out)
        textures_out.append(tdef)
        tex_remap[old_tidx] = new_tidx
        return new_tidx

    # Copy exact materials list so materialIndex matches GeminiToon.metallic_scene.json 1-to-1;
    # keep embedded textures only for materials without external .material overrides.
    for midx, mdef in enumerate(src_doc.get("materials", [])):
        mc = json.loads(json.dumps(mdef))
        if midx in keep_tex_mat_indices:
            pbr = mc.get("pbrMetallicRoughness", {})
            for k in ("baseColorTexture", "metallicRoughnessTexture"):
                if k in pbr and "index" in pbr[k]:
                    pbr[k]["index"] = copy_texture(int(pbr[k]["index"]))
            for k in ("normalTexture", "occlusionTexture", "emissiveTexture"):
                if k in mc and "index" in mc[k]:
                    mc[k]["index"] = copy_texture(int(mc[k]["index"]))
        else:
            pbr = mc.get("pbrMetallicRoughness", {})
            for k in ("baseColorTexture", "metallicRoughnessTexture"):
                pbr.pop(k, None)
            for k in ("normalTexture", "occlusionTexture", "emissiveTexture"):
                mc.pop(k, None)
        materials.append(mc)

    def add_acc(arr: np.ndarray, comp_type: int, acc_type: str, target: int) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        _pad4(bin_buf)
        off = len(bin_buf)
        bin_buf.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw), "target": target})
        acc: dict[str, Any] = {"bufferView": bv_idx, "componentType": comp_type, "count": int(arr.shape[0]), "type": acc_type}
        if acc_type == "VEC3" and arr.dtype == np.float32 and len(arr) > 0:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        a_idx = len(accessors)
        accessors.append(acc)
        return a_idx

    rig_entries: list[dict[str, Any]] = []
    for idx, (mname, mat_idx, data) in enumerate(mesh_outputs):
        pos = data["pos"].astype(np.float32)
        nor = data["nor"].astype(np.float32)
        tan = data["tan"].astype(np.float32)
        uv0 = data["uv0"].astype(np.float32)
        tris = data["tris"].astype(np.uint32).reshape(-1)
        joints = data["joints"].astype("<u2")
        weights = data["weights"].astype("<f4")

        attrs = {
            "POSITION": add_acc(pos, 5126, "VEC3", 34962),
            "NORMAL": add_acc(nor, 5126, "VEC3", 34962),
            "TANGENT": add_acc(tan, 5126, "VEC4", 34962),
            "TEXCOORD_0": add_acc(uv0, 5126, "VEC2", 34962),
        }
        if "uv1" in data:
            attrs["TEXCOORD_1"] = add_acc(data["uv1"], 5126, "VEC2", 34962)
        elif mname == "GeminiToon_Head":
            # Planar, symmetric face-paint space. Keep the shipped SDF on its UV0.
            chart = np.empty_like(uv0)
            chart[:, 0] = 0.5 + 0.48 * pos[:, 0] / np.abs(pos[:, 0]).max()
            chart[:, 1] = 0.02 + 0.96 * (pos[:, 1].max() - pos[:, 1]) / np.ptp(pos[:, 1])
            attrs["TEXCOORD_1"] = add_acc(chart, 5126, "VEC2", 34962)
        idx_acc = add_acc(tris, 5125, "SCALAR", 34963)
        meshes.append({"name": mname, "primitives": [{"attributes": attrs, "indices": idx_acc, "material": mat_idx}]})
        nodes.append({"name": mname, "mesh": idx})

        # Write matching skinning block to .mcskin.bin
        j_bytes = np.ascontiguousarray(joints).tobytes()
        w_bytes = np.ascontiguousarray(weights).tobytes()
        j_off = len(skin_buf)
        skin_buf.extend(j_bytes)
        w_off = len(skin_buf)
        skin_buf.extend(w_bytes)
        rig_entries.append(
            {
                "meshName": mname,
                "vertexCount": int(len(pos)),
                "jointsByteOffset": j_off,
                "jointsByteLength": len(j_bytes),
                "weightsByteOffset": w_off,
                "weightsByteLength": len(w_bytes),
            }
        )

    _pad4(bin_buf)
    gltf_out: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": generator_name},
        "scene": 0,
        "scenes": [{"name": glb_path.stem, "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    if "copyright" in src_doc.get("asset", {}):
        gltf_out["asset"]["copyright"] = src_doc["asset"]["copyright"]
    if textures_out:
        gltf_out["textures"] = textures_out
    if images_out:
        gltf_out["images"] = images_out
    if samplers_out and textures_out:
        gltf_out["samplers"] = samplers_out

    json_bytes = json.dumps(gltf_out, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<3I", 0x46546C67, 2, total_len)
    c0 = struct.pack("<2I", len(json_bytes), 0x4E4F534A) + json_bytes
    c1 = struct.pack("<2I", len(bin_buf), 0x004E4942) + bytes(bin_buf)
    glb_path.write_bytes(header + c0 + c1)
    skin_path.write_bytes(bytes(skin_buf))

    # Remove stale meshlet cache for our optimized GLB so LookDev cooks fresh meshlets cleanly
    stale_cache = Path(str(glb_path) + ".meshlets.bin")
    if stale_cache.is_file():
        stale_cache.unlink()

    return rig_entries


def _find_blender(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Blender executable not found: {explicit}")
        return explicit
    for cand in DEFAULT_BLENDER_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError("Blender executable not found; pass --blender <path/to/blender.exe>.")


def _source_bindings(scene_dir: Path) -> dict[str, dict[str, Any]]:
    """Read the bindings for the full-resolution inputs, never the optimized output."""
    sources = {}
    for name, ids in (("GeminiFullBody", ("main",)), ("GeminiToonFit", ("toonFace", "toonHair"))):
        rig = json.loads((scene_dir / f"{name}.mcrig.json").read_text(encoding="utf-8-sig"))
        for sid in ids:
            source, = (s for s in rig["sources"] if s["sourceId"] == sid)
            sources[sid] = source
    return sources


def optimize_gemini_toon(repo_root: Path, blender_exe: Path) -> None:
    from PIL import Image
    if __package__:
        from . import GeminiToonGeometry as geometry
    else:
        import GeminiToonGeometry as geometry

    char_dir = repo_root / "Asset/Characters/Gemini"
    toon_dir = char_dir / "Toon"
    scene_dir = repo_root / "Asset/LookDev/GroomShowcase/LocalCharacters"
    scene_path = scene_dir / "GeminiToon.metallic_scene.json"
    rig_path = scene_dir / "GeminiToon.mcrig.json"

    # -----------------------------------------------------------------------
    # 1. Texture & Material Fixes (non-destructive to GeminiFullBody)
    # -----------------------------------------------------------------------
    print("=== 1. Fixing Toon Textures & Materials ===")
    src_body_orm = char_dir / "Textures/BodySkin_ORM.png"
    dst_toon_orm = toon_dir / "Textures/ToonBodySkin_ORM.png"
    orm_arr = np.asarray(Image.open(src_body_orm).convert("RGB"), dtype=np.uint8).copy()
    orm_arr[:, :, 2] = 0  # Pure glTF 2.0 Metallic=0 on bare skin; keeps R=AO & G=Roughness intact
    Image.fromarray(orm_arr).save(dst_toon_orm, compress_level=6)
    print(f"  Wrote {dst_toon_orm.relative_to(repo_root)} (1024x1024, Metallic B=0)")

    body_mat_path = toon_dir / "Materials/ToonBodySkin.material"
    body_mat = json.loads(body_mat_path.read_text(encoding="utf-8-sig"))
    body_mat["resources"]["metallicRoughnessTexture"] = "asset://Characters/Gemini/Toon/Textures/ToonBodySkin_ORM.png"
    body_mat["resources"]["occlusionTexture"] = "asset://Characters/Gemini/Toon/Textures/ToonBodySkin_ORM.png"
    body_mat_path.write_text(json.dumps(body_mat, indent=2) + "\n", encoding="utf-8")
    print(f"  Updated {body_mat_path.relative_to(repo_root)} -> ToonBodySkin_ORM.png")

    star_gold_path = toon_dir / "Textures/ToonStarGold_Albedo.png"
    sg_im = Image.open(star_gold_path)
    if sg_im.size != (256, 512) and ((sg_im.size[0] & (sg_im.size[0] - 1)) != 0 or (sg_im.size[1] & (sg_im.size[1] - 1)) != 0):
        sg_im.resize((256, 512), Image.Resampling.LANCZOS).save(star_gold_path, compress_level=6)
        print(f"  Resampled {star_gold_path.relative_to(repo_root)}: {sg_im.size} -> (256, 512)")
    else:
        print(f"  {star_gold_path.relative_to(repo_root)} already power-of-two: {sg_im.size}")

    # -----------------------------------------------------------------------
    # 2. Extract Source Meshes + Exact .mcskin.bin Weights for Blender Worker
    # -----------------------------------------------------------------------
    print("\n=== 2. Running Blender Geometry Optimization ===")
    src_specs = [
        ("toonFace", toon_dir / "GeminiToonFace.glb", char_dir / "Gemini.mcskin.bin", toon_dir / "GeminiToonOptimized_Face.glb", toon_dir / "GeminiToonOptimized_Face.mcskin.bin"),
        ("main", toon_dir / "GeminiToonBase.gltf", char_dir / "Gemini.mcskin.bin", toon_dir / "GeminiToonOptimized_Main.glb", toon_dir / "GeminiToonOptimized_Main.mcskin.bin"),
        ("toonHair", toon_dir / "GeminiToonHair.glb", toon_dir / "GeminiToonHair.mcskin.bin", toon_dir / "GeminiToonOptimized_Hair.glb", toon_dir / "GeminiToonOptimized_Hair.mcskin.bin"),
    ]

    scene_doc = json.loads(scene_path.read_text(encoding="utf-8-sig"))
    rig_doc = json.loads(rig_path.read_text(encoding="utf-8-sig"))
    source_bindings = _source_bindings(scene_dir)
    skeleton = json.loads((char_dir / "Gemini.mcchar.json").read_text(encoding="utf-8-sig"))["skeleton"]
    bones = skeleton["bones"]
    bone_ids = {bone["name"]: bone["index"] for bone in bones}
    overrides_with_asset = {
        (m["sourceId"], int(m["materialIndex"]))
        for m in scene_doc.get("materials", [])
        if m.get("materialAsset")
    }
    hidden_proxies = {
        (m["sourceId"], int(m["materialIndex"]))
        for m in scene_doc.get("materials", [])
        if str(m.get("properties", {}).get("alphaMode", "")).lower() == "mask"
        and float(m.get("properties", {}).get("alphaCutoff", 0.5)) >= 0.999
    }

    with tempfile.TemporaryDirectory(prefix="metallic-opt-geminitoon-") as tmp:
        work_dir = Path(tmp)
        loaded_sources: dict[str, tuple[dict[str, Any], list[bytes], list[tuple[str, int, str]]]] = {}
        job_meshes: list[dict[str, Any]] = []
        seq = 0

        for sid, src_gltf_path, orig_skin_path, _, _ in src_specs:
            doc, buffers = _load_gltf_raw(src_gltf_path)
            binding = source_bindings[sid]
            if (scene_dir / binding["skinBinary"]).resolve() != orig_skin_path.resolve():
                raise ValueError(f"Unexpected source skin for {sid}: {binding['skinBinary']}")
            skin_raw = orig_skin_path.read_bytes()
            rig_map = {m["meshName"]: m for m in binding["meshes"]}
            mesh_records: list[tuple[str, int, str]] = []

            panels, charts = {}, {}
            for mdef in doc["meshes"]:
                name = mdef["name"]
                prim, = mdef["primitives"]
                attrs = prim["attributes"]
                pos = _read_acc(doc, buffers, attrs["POSITION"])
                nor = _read_acc(doc, buffers, attrs["NORMAL"])
                tris = _read_acc(doc, buffers, prim["indices"]).astype(np.int32).reshape(-1, 3)
                if (prim.get("mode", 4) != 4 or not len(tris) or tris.min() < 0 or tris.max() >= len(pos)
                        or pos.shape != nor.shape or pos.shape[1:] != (3,)
                        or not np.isfinite(pos).all() or not np.isfinite(nor).all()):
                    raise ValueError(f"Invalid triangle mesh for {sid}/{name}")
                panels[name] = (pos, nor, tris)
                if "TEXCOORD_0" in attrs:
                    uv = _read_acc(doc, buffers, attrs["TEXCOORD_0"])
                    if uv.shape != (len(pos), 2) or not np.isfinite(uv).all():
                        raise ValueError(f"Invalid UVs for {sid}/{name}")
                    charts[name] = uv

            if sid == "main":
                geometry.pair_stockings(panels, charts)
                flounce = geometry.fit_skirts(panels)
                guides = geometry.fit_train(*panels["Gemini_Train"][:2])
                guides.update(geometry.fit_boots(panels))
                guides.update(geometry.fit_garters(panels))

            for mdef in doc["meshes"]:
                mname = mdef["name"]
                mat_idx = int(mdef["primitives"][0]["material"])
                pos, nor, tris = panels[mname]
                uv0 = charts.get(mname)

                # Exact rig skin weights from .mcskin.bin (matches original full vertex count)
                rm = rig_map[mname]
                nv = int(rm["vertexCount"])
                if nv != len(pos):
                    raise ValueError(f"Vertex count mismatch {sid}/{mname}: gltf={len(pos)} vs rig={nv}")
                if rm["jointsByteLength"] != nv * 8 or rm["weightsByteLength"] != nv * 16:
                    raise ValueError(f"Invalid four-influence skin stream size for {sid}/{mname}")
                joints = np.frombuffer(skin_raw, "<u2", nv * 4, int(rm["jointsByteOffset"])).reshape(nv, 4).copy()
                weights = np.frombuffer(skin_raw, "<f4", nv * 4, int(rm["weightsByteOffset"])).reshape(nv, 4).copy()

                if (np.any(joints >= len(bones)) or not np.isfinite(weights).all()
                        or np.any(weights < 0) or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-6, rtol=0)):
                    raise ValueError(f"Invalid input skin for {sid}/{mname}")

                geometry.fit_accessories(mname, pos, nor, tris, joints, weights, bone_ids["Tail.08"])

                # Compact unused vertices (e.g. trimmed chest details on GeminiToonBase) before Blender decimate
                uniq_v, inv = np.unique(tris.reshape(-1), return_inverse=True)
                uv1_c = pos_c = uv0_c = flat = None
                if mname in ("Gemini_ToonEars", "Gemini_ToonEarFluff"):
                    uniq_v, inv = geometry.ear_shells(mname, pos, tris)
                elif mname == "Gemini_ToonEyes":
                    uniq_v, inv = geometry.eye_shells(uv0, tris)
                elif mname == "Gemini_Iolite":
                    uv0 = geometry.crystal_uv(pos, tris)
                elif mname == "Gemini_Gilt":
                    uniq_v, inv, pos_c, uv0_c, flat = geometry.gilt(pos, uv0, tris, guides, panels, flounce)
                elif mname == "Gemini_Onyx":
                    uniq_v, inv, flat = geometry.platform(tris)
                elif mname == "Gemini_Tail":
                    uniq_v, inv = geometry.tail_plume(pos, nor, uv0, tris)
                elif mname in geometry.PANEL_SAMPLES:
                    uniq_v, inv = geometry.fabric_panels(mname, tris)
                elif mname in ("Gemini_ToonBangs", "Gemini_ToonBackHair"):
                    uniq_v, inv, uv1_c, pos_c = geometry.hair_locks(mname, pos, uv0, tris)
                if pos_c is None:
                    pos_c = pos[uniq_v]
                tris_c = inv.reshape(-1, 3).astype(np.int32)
                joints_c = joints[uniq_v]
                weights_c = weights[uniq_v]
                if sid == "main":
                    geometry.bind_front_pleats(pos_c, joints_c, weights_c, bone_ids)
                if uv0_c is None and uv0 is not None:
                    uv0_c = uv0[uniq_v]

                mid = f"m{seq:02d}"
                seq += 1
                save_kwargs: dict[str, Any] = {"pos": pos_c, "tris": tris_c, "joints": joints_c, "weights": weights_c}
                if flat is not None:
                    save_kwargs["flat"] = flat
                elif uv1_c is not None:
                    save_kwargs["uv1"] = uv1_c
                else:
                    save_kwargs["nor"] = nor[uniq_v]
                if uv0_c is not None:
                    save_kwargs["uv0"] = uv0_c
                np.savez(work_dir / f"in_{mid}.npz", **save_kwargs)

                job_meshes.append(
                    {
                        "id": mid,
                        "sourceId": sid,
                        "name": mname,
                        "targetTris": TRI_TARGETS.get(mname, 0),
                        "cleanNonManifold": (mname == "Gemini_Ivory"),
                        "pullBangs": (mname == "Gemini_ToonBangs"),
                    }
                )
                mesh_records.append((mname, mat_idx, mid))

            loaded_sources[sid] = (doc, buffers, mesh_records)

        (work_dir / "job.json").write_text(json.dumps({"meshes": job_meshes}, indent=2), encoding="utf-8")

        # Keep collapse order and MikkTSpace reductions reproducible across
        # exports with the same Blender build.
        cmd = [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--threads",
            "1",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--blender-worker",
            str(work_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        for line in proc.stdout.splitlines():
            if "[Blender]" in line:
                print(line)
        if proc.returncode != 0:
            raise RuntimeError(f"Blender worker failed (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout}")

        # -------------------------------------------------------------------
        # 3. Pack Optimized GLBs & 1-to-1 .mcskin.bin Files
        # -------------------------------------------------------------------
        print("\n=== 3. Packing Optimized GLBs & Synchronized .mcskin.bin ===")
        new_rig_sources: list[dict[str, Any]] = []
        for sid, _, _, out_glb, out_skin in src_specs:
            doc, buffers, mesh_records = loaded_sources[sid]
            keep_tex_mats = {
                i
                for i in range(len(doc.get("materials", [])))
                if (sid, i) not in overrides_with_asset and (sid, i) not in hidden_proxies
            }
            mesh_outputs: list[tuple[str, int, dict[str, np.ndarray]]] = []
            for mname, mat_idx, mid in mesh_records:
                with np.load(work_dir / f"out_{mid}.npz") as od:
                    mesh_outputs.append((mname, mat_idx, {k: od[k] for k in od.files}))

            rig_entries = _write_optimized_glb_and_skin(
                out_glb,
                out_skin,
                doc,
                buffers,
                mesh_outputs,
                keep_tex_mats,
                "Metallic / Tools/ToonCharacter/OptimizeGeminiToon.py",
            )
            rel_skin = "../../../Characters/Gemini/Toon/" + out_skin.name
            new_rig_sources.append({"sourceId": sid, "skinBinary": rel_skin, "meshes": rig_entries})
            print(
                f"  Wrote {out_glb.name} ({out_glb.stat().st_size / (1024*1024):.2f} MB) + "
                f"{out_skin.name} ({out_skin.stat().st_size / (1024*1024):.2f} MB)"
            )

    # -----------------------------------------------------------------------
    # 4. Update GeminiToon.metallic_scene.json & GeminiToon.mcrig.json
    # -----------------------------------------------------------------------
    print("\n=== 4. Updating GeminiToon.metallic_scene.json & GeminiToon.mcrig.json ===")
    src_path_map = {
        "toonFace": "../../../Characters/Gemini/Toon/GeminiToonOptimized_Face.glb",
        "main": "../../../Characters/Gemini/Toon/GeminiToonOptimized_Main.glb",
        "toonHair": "../../../Characters/Gemini/Toon/GeminiToonOptimized_Hair.glb",
    }
    for src in scene_doc["sources"]:
        if src["id"] in src_path_map:
            src["path"] = src_path_map[src["id"]]

    # Add missing toonSurfaceMask entries (preserving all existing entries)
    add_masks = [
        ("toonFace", 2, "GeminiToon_Lacrimal", 8),   # stylized=1, class=0, outlineGroup=0
        ("main", 9, "Gemini_StarLace", 8),           # stylized=1, class=0, outlineGroup=0 (matches Gemini_Lace)
        ("main", 10, "Gemini_NightRibbon", 72),      # stylized=1, class=0, outlineGroup=4 (matches Satin/Lilac/Train)
        ("main", 17, "Gemini_Onyx", 120),            # stylized=1, class=0, outlineGroup=7 (matches Gilt/Ivory)
    ]
    existing_mat_map = {(m["sourceId"], int(m["materialIndex"])): m for m in scene_doc["materials"]}
    # Keep optical changes local to GeminiToon. The full-body character and Fit
    # variants still use the original materials.
    toon_materials = {"Gemini_Iolite": "ToonStarCrystal", "Gemini_Tail": "ToonTail", "Gemini_Boot": "ToonBoot"}
    main_materials = {m["sourceName"]: m for m in scene_doc["materials"] if m["sourceId"] == "main"}
    for name, material in toon_materials.items():
        main_materials[name]["materialAsset"]["uri"] = f"asset://Characters/Gemini/Toon/Materials/{material}.material"
    for sid, midx, sname, mask_val in add_masks:
        if (sid, midx) in existing_mat_map:
            existing_mat_map[(sid, midx)].setdefault("properties", {})["toonSurfaceMask"] = mask_val
        else:
            scene_doc["materials"].append(
                {"sourceId": sid, "materialIndex": midx, "sourceName": sname, "properties": {"toonSurfaceMask": mask_val}}
            )

    scene_path.write_text(json.dumps(scene_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Preserve exact rig source ordering: main, toonHair, toonFace
    order = {"main": 0, "toonHair": 1, "toonFace": 2}
    rig_doc["sources"] = sorted(new_rig_sources, key=lambda s: order[s["sourceId"]])
    rig_path.write_text(json.dumps(rig_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Updated GeminiToon.metallic_scene.json and GeminiToon.mcrig.json cleanly.")


def main() -> int:
    # Detect Blender worker invocation (`blender --background --python OptimizeGeminiToon.py -- --blender-worker <dir>`)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender-worker", type=Path, default=None)
    parser.add_argument("--blender", type=Path, default=None, help="Path to blender.exe.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Metallic repository root.",
    )
    args = parser.parse_args(argv)

    if args.blender_worker is not None:
        run_blender_worker(args.blender_worker)
        return 0

    blender_exe = _find_blender(args.blender)
    optimize_gemini_toon(args.repo_root.resolve(), blender_exe)
    return 0


if __name__ == "__main__":
    sys.exit(main())
