#!/usr/bin/env python3
"""Compose a lightweight, GPU-driven glTF 2.0 Forest showcase scene from the
NVIDIA Forest Ray Tracing content pack (extracted under Asset/Forest/).

Outputs:
  Asset/Forest/ForestScene.gltf
  Asset/Forest/ForestScene.bin
  Asset/Forest/Generated/*  (cropped terrain maps & unpacked GLB textures)

Usage:
  python Tools/BuildForestGPUDrivenScene.py [--forest-root Asset/Forest]
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import struct
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import Imath
import numpy as np
import OpenEXR
from PIL import Image


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> list[float]:
    n = float(np.linalg.norm(axis))
    if n < 1e-8 or abs(angle_rad) < 1e-8:
        return [0.0, 0.0, 0.0, 1.0]
    ax = axis / n
    half = 0.5 * angle_rad
    s = math.sin(half)
    c = math.cos(half)
    return [float(ax[0] * s), float(ax[1] * s), float(ax[2] * s), float(c)]


def quat_mul(q1: list[float], q2: list[float]) -> list[float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def quat_from_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> list[float]:
    a = v_from.astype(np.float64)
    b = v_to.astype(np.float64)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return [0.0, 0.0, 0.0, 1.0]
    if dot < -0.999999:
        return [0.0, 1.0, 0.0, 0.0]
    axis = np.cross(a, b)
    angle = math.acos(dot)
    return quat_from_axis_angle(axis, angle)


def quat_from_euler_xyz(rx: float, ry: float, rz: float) -> list[float]:
    qx = quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), rx)
    qy = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), ry)
    qz = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), rz)
    return quat_mul(qz, quat_mul(qy, qx))


def mat4_from_node(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.eye(4, dtype=np.float64)
    if "translation" in node:
        t[:3, 3] = node["translation"]
    r = np.eye(4, dtype=np.float64)
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    s = np.eye(4, dtype=np.float64)
    if "scale" in node:
        s[0, 0], s[1, 1], s[2, 2] = node["scale"]
    return t @ r @ s


def compute_smooth_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals (float32, unit length)."""
    tris = indices.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(positions, dtype=np.float64)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    bad = lens[:, 0] < 1e-10
    normals[~bad] /= lens[~bad]
    normals[bad] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return normals.astype(np.float32)


def z_up_to_y_up(pts: np.ndarray) -> np.ndarray:
    """Proper +90 deg X rotation (det = +1): (x, y, z)_Zup -> (x, z, -y)_Yup."""
    out = np.empty_like(pts)
    out[:, 0] = pts[:, 0]
    out[:, 1] = pts[:, 2]
    out[:, 2] = -pts[:, 1]
    return out


# ---------------------------------------------------------------------------
# glTF 2.0 Builder
# ---------------------------------------------------------------------------

class GltfBuilder:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.bin_chunks: list[bytes] = []
        self.bin_size = 0
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.images: list[dict[str, Any]] = []
        self.image_uri_map: dict[str, int] = {}
        self.samplers: list[dict[str, Any]] = [
            {
                "magFilter": 9729,  # LINEAR
                "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
                "wrapS": 10497,     # REPEAT
                "wrapT": 10497,     # REPEAT
            }
        ]
        self.textures: list[dict[str, Any]] = []
        self.texture_img_map: dict[int, int] = {}
        self.materials: list[dict[str, Any]] = []
        self.meshes: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self.scene_nodes: list[int] = []
        self.lights: list[dict[str, Any]] = []

    def _append_bytes(self, data: bytes, target: int | None = None) -> int:
        pad = (-self.bin_size) & 3
        if pad:
            self.bin_chunks.append(b"\x00" * pad)
            self.bin_size += pad
        offset = self.bin_size
        self.bin_chunks.append(data)
        self.bin_size += len(data)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
        }
        if target is not None:
            bv["target"] = target
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx

    def add_accessor_f32(self, arr: np.ndarray, acc_type: str, target: int = 34962, with_minmax: bool = False) -> int:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        bv = self._append_bytes(a.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv,
            "componentType": 5126,
            "count": int(a.shape[0]),
            "type": acc_type,
        }
        if with_minmax and a.shape[0] > 0:
            acc["min"] = [float(x) for x in a.min(axis=0)]
            acc["max"] = [float(x) for x in a.max(axis=0)]
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def add_accessor_u32(self, arr: np.ndarray, target: int = 34963) -> int:
        a = np.ascontiguousarray(arr.reshape(-1), dtype=np.uint32)
        bv = self._append_bytes(a.tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv,
            "componentType": 5125,
            "count": int(a.shape[0]),
            "type": "SCALAR",
        }
        idx = len(self.accessors)
        self.accessors.append(acc)
        return idx

    def add_texture_from_path(self, abs_path: Path, max_dim: int = 1024) -> int:
        # Downscale 4K/8K uncompressed PNG/JPG sources into Generated/tex so total
        # GPU texture memory stays lightweight (~180 MiB instead of >3.5 GiB).
        resolved = abs_path.resolve()
        tex_cache_dir = self.out_dir / "Generated" / "tex"
        tex_cache_dir.mkdir(parents=True, exist_ok=True)
        final_path = resolved
        if resolved.suffix.lower() in (".png", ".jpg", ".jpeg"):
            try:
                with Image.open(resolved) as im:
                    w, h = im.size
                    if max(w, h) > max_dim:
                        scale = max_dim / float(max(w, h))
                        nw = max(1, int(round(w * scale)))
                        nh = max(1, int(round(h * scale)))
                        ext = ".png" if im.mode in ("RGBA", "LA") else ".jpg"
                        stem = f"{resolved.parent.name}_{resolved.stem}_{max_dim}{ext}"
                        cached = tex_cache_dir / stem
                        if not cached.exists():
                            resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
                            if ext == ".jpg":
                                resized.convert("RGB").save(cached, quality=92)
                            else:
                                resized.save(cached, optimize=True)
                        final_path = cached
            except Exception:
                final_path = resolved

        rel_uri = os.path.relpath(final_path, self.out_dir).replace("\\", "/")
        if rel_uri in self.image_uri_map:
            img_idx = self.image_uri_map[rel_uri]
        else:
            img_idx = len(self.images)
            self.images.append({"uri": rel_uri})
            self.image_uri_map[rel_uri] = img_idx
        if img_idx in self.texture_img_map:
            return self.texture_img_map[img_idx]
        tex_idx = len(self.textures)
        self.textures.append({"sampler": 0, "source": img_idx})
        self.texture_img_map[img_idx] = tex_idx
        return tex_idx

    def add_material(self, mat: dict[str, Any]) -> int:
        idx = len(self.materials)
        self.materials.append(mat)
        return idx

    def add_mesh(self, name: str, primitives: list[dict[str, Any]]) -> int:
        idx = len(self.meshes)
        self.meshes.append({"name": name, "primitives": primitives})
        return idx

    def add_primitive(
        self,
        positions: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        indices: np.ndarray,
        material_idx: int,
    ) -> dict[str, Any]:
        pos_acc = self.add_accessor_f32(positions, "VEC3", target=34962, with_minmax=True)
        nrm_acc = self.add_accessor_f32(normals, "VEC3", target=34962)
        uv_acc = self.add_accessor_f32(uvs, "VEC2", target=34962)
        idx_acc = self.add_accessor_u32(indices, target=34963)
        return {
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "TEXCOORD_0": uv_acc,
            },
            "indices": idx_acc,
            "material": material_idx,
            "mode": 4,
        }

    def add_node(self, node: dict[str, Any], root: bool = False) -> int:
        idx = len(self.nodes)
        self.nodes.append(node)
        if root:
            self.scene_nodes.append(idx)
        return idx

    def save(self, gltf_path: Path, bin_filename: str) -> None:
        bin_path = gltf_path.parent / bin_filename
        with open(bin_path, "wb") as bf:
            for chunk in self.bin_chunks:
                bf.write(chunk)

        doc: dict[str, Any] = {
            "asset": {
                "version": "2.0",
                "generator": "Metallic BuildForestGPUDrivenScene.py",
            },
            "scene": 0,
            "scenes": [{"name": "ForestGPUDrivenScene", "nodes": self.scene_nodes}],
            "buffers": [{"uri": bin_filename, "byteLength": self.bin_size}],
            "bufferViews": self.buffer_views,
            "accessors": self.accessors,
            "samplers": self.samplers,
            "images": self.images,
            "textures": self.textures,
            "materials": self.materials,
            "meshes": self.meshes,
            "nodes": self.nodes,
        }
        if self.lights:
            doc["extensionsUsed"] = ["KHR_lights_punctual"]
            doc["extensions"] = {"KHR_lights_punctual": {"lights": self.lights}}

        with open(gltf_path, "w", encoding="utf-8") as gf:
            json.dump(doc, gf, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Terrain heightfield sampler & 4x4 tile builder
# ---------------------------------------------------------------------------

class ForestTerrain:
    def __init__(self, forest_root: Path, center_wx: float, center_wz: float, roi_size: float) -> None:
        self.forest_root = forest_root
        self.world_size = 5000.0
        self.center_wx = center_wx
        self.center_wz = center_wz
        self.roi_size = roi_size

        exr_path = forest_root / "terrain/maps/T_ForestAppTerrain_A1_HeightRaw.exr"
        exr = OpenEXR.InputFile(str(exr_path))
        dw = exr.header()["dataWindow"]
        self.w = dw.max.x - dw.min.x + 1
        self.h = dw.max.y - dw.min.y + 1
        raw = np.frombuffer(
            exr.channel("Y", Imath.PixelType(Imath.PixelType.FLOAT)), dtype=np.float32
        ).reshape(self.h, self.w)

        # Compute pixel bounds for the ROI (with 8-px margin for smooth normals)
        half = roi_size * 0.5
        self.u0 = (center_wx - half + 2500.0) / self.world_size
        self.u1 = (center_wx + half + 2500.0) / self.world_size
        self.v0 = (center_wz - half + 2500.0) / self.world_size
        self.v1 = (center_wz + half + 2500.0) / self.world_size

        self.px0 = max(0, int(math.floor(self.u0 * (self.w - 1))) - 4)
        self.px1 = min(self.w - 1, int(math.ceil(self.u1 * (self.w - 1))) + 4)
        self.py0 = max(0, int(math.floor(self.v0 * (self.h - 1))) - 4)
        self.py1 = min(self.h - 1, int(math.ceil(self.v1 * (self.h - 1))) + 4)

        self.crop_h = raw[self.py0 : self.py1 + 1, self.px0 : self.px1 + 1].copy()
        self.base_elev = self._sample_raw(0.0, 0.0)

        # Load cropped density maps for natural placement
        def load_crop(rel: str, divisor: float) -> np.ndarray:
            im = Image.open(forest_root / rel)
            crop = im.crop((self.px0, self.py0, self.px1 + 1, self.py1 + 1))
            return np.array(crop, dtype=np.float32) / divisor

        self.density_large = load_crop("terrain/maps/T_ForestAppTerrain_A1_DensityLargeBlur.png", 65535.0)
        self.density_medium = load_crop("terrain/maps/T_ForestAppTerrain_A1_DensityMediumBlur.png", 65535.0)
        self.density_grass = load_crop("terrain/maps/T_ForestAppTerrain_A1_DensityGrassBlur.png", 65535.0)

    def _local_to_crop_px(self, lx: float, lz: float) -> tuple[float, float]:
        wx = self.center_wx + lx
        wz = self.center_wz + lz
        u = (wx + 2500.0) / self.world_size
        v = (wz + 2500.0) / self.world_size
        fx = u * (self.w - 1) - self.px0
        fy = v * (self.h - 1) - self.py0
        return fx, fy

    def _bilinear(self, grid: np.ndarray, fx: float, fy: float) -> float:
        gh, gw = grid.shape[:2]
        fx = max(0.0, min(float(gw - 1) - 1e-4, fx))
        fy = max(0.0, min(float(gh - 1) - 1e-4, fy))
        x0 = int(fx)
        y0 = int(fy)
        tx = fx - x0
        ty = fy - y0
        h00 = float(grid[y0, x0])
        h10 = float(grid[y0, x0 + 1])
        h01 = float(grid[y0 + 1, x0])
        h11 = float(grid[y0 + 1, x0 + 1])
        return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty

    def _sample_raw(self, lx: float, lz: float) -> float:
        fx, fy = self._local_to_crop_px(lx, lz)
        return self._bilinear(self.crop_h, fx, fy)

    def height(self, lx: float, lz: float) -> float:
        return self._sample_raw(lx, lz) - self.base_elev

    def normal(self, lx: float, lz: float, eps: float = 1.0) -> np.ndarray:
        hx0 = self.height(lx - eps, lz)
        hx1 = self.height(lx + eps, lz)
        hz0 = self.height(lx, lz - eps)
        hz1 = self.height(lx, lz + eps)
        n = np.array([-(hx1 - hx0) / (2.0 * eps), 1.0, -(hz1 - hz0) / (2.0 * eps)], dtype=np.float64)
        return n / np.linalg.norm(n)

    def densities(self, lx: float, lz: float) -> tuple[float, float, float]:
        fx, fy = self._local_to_crop_px(lx, lz)
        return (
            self._bilinear(self.density_large, fx, fy),
            self._bilinear(self.density_medium, fx, fy),
            self._bilinear(self.density_grass, fx, fy),
        )

    def build_textures(self, gen_dir: Path) -> tuple[Path, Path]:
        gen_dir.mkdir(parents=True, exist_ok=True)
        albedo_out = gen_dir / "terrain_roi_albedo.jpg"
        normal_out = gen_dir / "terrain_roi_normal_gl.png"

        x0 = int(round(self.u0 * (self.w - 1)))
        x1 = int(round(self.u1 * (self.w - 1)))
        y0 = int(round(self.v0 * (self.h - 1)))
        y1 = int(round(self.v1 * (self.h - 1)))

        if not albedo_out.exists():
            im = Image.open(self.forest_root / "terrain/maps/T_ForestAppTerrain_A1_Albedo.jpg")
            crop = im.crop((x0, y0, x1, y1)).resize((2048, 2048), Image.Resampling.LANCZOS)
            crop.save(albedo_out, quality=93)

        if not normal_out.exists():
            im = Image.open(self.forest_root / "terrain/maps/T_ForestAppTerrain_A1_NormalDirectX.jpg")
            crop = im.crop((x0, y0, x1, y1)).resize((2048, 2048), Image.Resampling.LANCZOS)
            arr = np.array(crop, dtype=np.uint8)
            # Flip DirectX Y-down green channel to glTF OpenGL Y-up
            arr[:, :, 1] = 255 - arr[:, :, 1]
            Image.fromarray(arr).save(normal_out)

        return albedo_out, normal_out

    def emit_tiles(self, builder: GltfBuilder, gen_dir: Path, tiles_per_axis: int = 4, quads_per_tile: int = 64) -> None:
        albedo_path, normal_path = self.build_textures(gen_dir)
        alb_tex = builder.add_texture_from_path(albedo_path)
        nrm_tex = builder.add_texture_from_path(normal_path)
        terrain_mat = builder.add_material({
            "name": "ForestTerrainMat",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": alb_tex},
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9,
            },
            "normalTexture": {"index": nrm_tex, "scale": 1.0},
            "doubleSided": False,
        })

        total_quads = tiles_per_axis * quads_per_tile
        total_verts = total_quads + 1
        half = self.roi_size * 0.5

        # Sample full grid once so adjacent tiles share identical boundary vertices & normals
        xs = np.linspace(-half, half, total_verts, dtype=np.float64)
        zs = np.linspace(-half, half, total_verts, dtype=np.float64)
        grid_y = np.zeros((total_verts, total_verts), dtype=np.float64)
        for iz, z in enumerate(zs):
            for ix, x in enumerate(xs):
                grid_y[iz, ix] = self.height(float(x), float(z))

        step = self.roi_size / total_quads
        grid_nrm = np.zeros((total_verts, total_verts, 3), dtype=np.float32)
        dy_dx = np.gradient(grid_y, step, axis=1)
        dy_dz = np.gradient(grid_y, step, axis=0)
        nx = -dy_dx
        ny = np.ones_like(grid_y)
        nz = -dy_dz
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        grid_nrm[:, :, 0] = (nx / nlen).astype(np.float32)
        grid_nrm[:, :, 1] = (ny / nlen).astype(np.float32)
        grid_nrm[:, :, 2] = (nz / nlen).astype(np.float32)

        # Build reusable local triangle index buffer for a tile
        q = quads_per_tile
        n_v = q + 1
        ii, jj = np.meshgrid(np.arange(q, dtype=np.uint32), np.arange(q, dtype=np.uint32), indexing="ij")
        v00 = ii * n_v + jj
        v10 = v00 + 1
        v01 = v00 + n_v
        v11 = v01 + 1
        # CCW upward (+Y normal) when X goes right, Z goes forward
        tris = np.stack([v00, v01, v10, v10, v01, v11], axis=-1).reshape(-1)

        for tz in range(tiles_per_axis):
            for tx in range(tiles_per_axis):
                ix0 = tx * q
                iz0 = tz * q
                sub_x = xs[ix0 : ix0 + n_v]
                sub_z = zs[iz0 : iz0 + n_v]
                gx, gz = np.meshgrid(sub_x, sub_z, indexing="xy")
                gy = grid_y[iz0 : iz0 + n_v, ix0 : ix0 + n_v]
                pos = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)
                nrm = grid_nrm[iz0 : iz0 + n_v, ix0 : ix0 + n_v].reshape(-1, 3)
                u = ((gx + half) / self.roi_size).astype(np.float32)
                v = ((gz + half) / self.roi_size).astype(np.float32)
                uv = np.stack([u, v], axis=-1).reshape(-1, 2)
                prim = builder.add_primitive(pos, nrm, uv, tris, terrain_mat)
                mesh_idx = builder.add_mesh(f"TerrainTile_{tx}_{tz}", [prim])
                builder.add_node({"name": f"TerrainTile_{tx}_{tz}", "mesh": mesh_idx}, root=True)


# ---------------------------------------------------------------------------
# glTF / GLB Importer (for Dropship + Scatter Props)
# ---------------------------------------------------------------------------

def _read_accessor(doc: dict[str, Any], bin_data_list: list[bytes], acc_idx: int) -> np.ndarray:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    buf_bytes = bin_data_list[bv["buffer"]]
    byte_offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    comp_map = {
        5120: (np.int8, 1),
        5121: (np.uint8, 1),
        5122: (np.int16, 2),
        5123: (np.uint16, 2),
        5125: (np.uint32, 4),
        5126: (np.float32, 4),
    }
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dtype, item_sz = comp_map[acc["componentType"]]
    ncomp = type_counts[acc["type"]]
    stride = bv.get("byteStride", item_sz * ncomp)
    if stride == item_sz * ncomp:
        arr = np.frombuffer(buf_bytes, dtype=dtype, count=count * ncomp, offset=byte_offset)
        arr = arr.reshape((count, ncomp) if ncomp > 1 else (count,))
    else:
        raw = np.frombuffer(buf_bytes, dtype=np.uint8, count=stride * count, offset=byte_offset)
        raw = raw.reshape(count, stride)[:, : item_sz * ncomp]
        arr = np.frombuffer(raw.tobytes(), dtype=dtype).reshape((count, ncomp) if ncomp > 1 else (count,))
    return arr.copy()


def _load_gltf_or_glb(path: Path) -> tuple[dict[str, Any], list[bytes]]:
    if path.suffix.lower() == ".glb":
        with open(path, "rb") as f:
            magic, _ver, _length = struct.unpack("<III", f.read(12))
            if magic != 0x46546C67:
                raise RuntimeError(f"Invalid GLB: {path}")
            json_len, _ = struct.unpack("<II", f.read(8))
            doc = json.loads(f.read(json_len).decode("utf-8"))
            bin_len, _ = struct.unpack("<II", f.read(8))
            bin_bytes = f.read(bin_len)
        return doc, [bin_bytes]
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    bufs: list[bytes] = []
    for buf in doc.get("buffers", []):
        uri = buf["uri"]
        if uri.startswith("data:"):
            bufs.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            bufs.append((path.parent / uri).read_bytes())
    return doc, bufs


def import_gltf_as_single_mesh(
    builder: GltfBuilder,
    src_path: Path,
    gen_dir: Path,
    prefix: str,
    recenter_bottom: bool = True,
    force_double_sided: bool = False,
) -> tuple[int, tuple[float, float, float]]:
    """Import a glTF/GLB asset, baking its internal node transforms and returning
    a single glTF mesh index (with one primitive per unique material) plus its
    world-space size (sx, sy, sz)."""
    doc, bufs = _load_gltf_or_glb(src_path)

    # Map source images -> builder textures
    src_tex_to_dst: dict[int, int] = {}
    for ti, tex in enumerate(doc.get("textures", [])):
        img_idx = tex.get("source")
        if img_idx is None:
            continue
        img = doc["images"][img_idx]
        if "uri" in img and not img["uri"].startswith("data:"):
            img_path = (src_path.parent / img["uri"]).resolve()
            src_tex_to_dst[ti] = builder.add_texture_from_path(img_path)
        elif "bufferView" in img:
            bv = doc["bufferViews"][img["bufferView"]]
            raw = bufs[bv["buffer"]][bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
            mime = img.get("mimeType", "image/png")
            ext = ".jpg" if "jpeg" in mime else ".png"
            out_img = gen_dir / f"{prefix}_img{img_idx}{ext}"
            if not out_img.exists():
                out_img.write_bytes(raw)
            src_tex_to_dst[ti] = builder.add_texture_from_path(out_img)

    # Map source materials -> builder materials
    src_mat_to_dst: dict[int, int] = {}
    for mi, sm in enumerate(doc.get("materials", [])):
        dm: dict[str, Any] = {"name": f"{prefix}_{sm.get('name', f'mat{mi}')}"}
        pbr_src = sm.get("pbrMetallicRoughness", {})
        pbr_dst: dict[str, Any] = {}
        if "baseColorFactor" in pbr_src:
            pbr_dst["baseColorFactor"] = pbr_src["baseColorFactor"]
        if "metallicFactor" in pbr_src:
            pbr_dst["metallicFactor"] = pbr_src["metallicFactor"]
        if "roughnessFactor" in pbr_src:
            pbr_dst["roughnessFactor"] = pbr_src["roughnessFactor"]
        if "baseColorTexture" in pbr_src and pbr_src["baseColorTexture"]["index"] in src_tex_to_dst:
            pbr_dst["baseColorTexture"] = {"index": src_tex_to_dst[pbr_src["baseColorTexture"]["index"]]}
        if "metallicRoughnessTexture" in pbr_src and pbr_src["metallicRoughnessTexture"]["index"] in src_tex_to_dst:
            pbr_dst["metallicRoughnessTexture"] = {
                "index": src_tex_to_dst[pbr_src["metallicRoughnessTexture"]["index"]]
            }
        dm["pbrMetallicRoughness"] = pbr_dst
        if "normalTexture" in sm and sm["normalTexture"]["index"] in src_tex_to_dst:
            dm["normalTexture"] = {
                "index": src_tex_to_dst[sm["normalTexture"]["index"]],
                "scale": sm["normalTexture"].get("scale", 1.0),
            }
        if "occlusionTexture" in sm and sm["occlusionTexture"]["index"] in src_tex_to_dst:
            dm["occlusionTexture"] = {"index": src_tex_to_dst[sm["occlusionTexture"]["index"]]}
        if "emissiveTexture" in sm and sm["emissiveTexture"]["index"] in src_tex_to_dst:
            dm["emissiveTexture"] = {"index": src_tex_to_dst[sm["emissiveTexture"]["index"]]}
        if "emissiveFactor" in sm:
            dm["emissiveFactor"] = sm["emissiveFactor"]
        if "alphaMode" in sm:
            dm["alphaMode"] = sm["alphaMode"]
        if "alphaCutoff" in sm:
            dm["alphaCutoff"] = sm["alphaCutoff"]
        dm["doubleSided"] = bool(sm.get("doubleSided", False) or force_double_sided)
        src_mat_to_dst[mi] = builder.add_material(dm)

    default_mat = -1
    # Collect baked primitives grouped by destination material index
    grouped: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    nodes = doc.get("nodes", [])

    def walk(ni: int, parent_m: np.ndarray) -> None:
        nonlocal default_mat
        n = nodes[ni]
        m = parent_m @ mat4_from_node(n)
        det = float(np.linalg.det(m[:3, :3]))
        nrm_mat = np.linalg.inv(m[:3, :3]).T
        if "mesh" in n:
            for pr in doc["meshes"][n["mesh"]].get("primitives", []):
                if pr.get("mode", 4) != 4:
                    continue
                attrs = pr["attributes"]
                if "POSITION" not in attrs:
                    continue
                pos = _read_accessor(doc, bufs, attrs["POSITION"]).astype(np.float64)
                pos_w = (pos @ m[:3, :3].T + m[:3, 3]).astype(np.float32)

                if "indices" in pr:
                    idx = _read_accessor(doc, bufs, pr["indices"]).astype(np.uint32).reshape(-1)
                else:
                    idx = np.arange(pos_w.shape[0], dtype=np.uint32)
                if det < 0.0:
                    idx = idx.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)

                if "NORMAL" in attrs:
                    nrm = _read_accessor(doc, bufs, attrs["NORMAL"]).astype(np.float64)
                    nrm_w = nrm @ nrm_mat.T
                    nl = np.linalg.norm(nrm_w, axis=1, keepdims=True)
                    nrm_w = np.where(nl > 1e-8, nrm_w / np.maximum(nl, 1e-8), np.array([0.0, 1.0, 0.0]))
                    nrm_w = nrm_w.astype(np.float32)
                else:
                    nrm_w = compute_smooth_normals(pos_w, idx)

                if "TEXCOORD_0" in attrs:
                    uv = _read_accessor(doc, bufs, attrs["TEXCOORD_0"]).astype(np.float32)
                else:
                    uv = np.zeros((pos_w.shape[0], 2), dtype=np.float32)

                smi = pr.get("material")
                if smi is not None and smi in src_mat_to_dst:
                    dmi = src_mat_to_dst[smi]
                else:
                    if default_mat < 0:
                        default_mat = builder.add_material({
                            "name": f"{prefix}_default",
                            "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0], "roughnessFactor": 0.8},
                        })
                    dmi = default_mat
                grouped.setdefault(dmi, []).append((pos_w, nrm_w, uv, idx))
        for ch in n.get("children", []):
            walk(ch, m)

    scene_idx = doc.get("scene", 0)
    for r in doc.get("scenes", [{}])[scene_idx].get("nodes", []):
        walk(r, np.eye(4, dtype=np.float64))

    # Compute overall bounds to optionally recenter XZ and put bottom at Y=0
    all_mins = []
    all_maxs = []
    for parts in grouped.values():
        for p, _, _, _ in parts:
            all_mins.append(p.min(axis=0))
            all_maxs.append(p.max(axis=0))
    bmin = np.min(all_mins, axis=0)
    bmax = np.max(all_maxs, axis=0)
    offset = np.zeros(3, dtype=np.float32)
    if recenter_bottom:
        offset = np.array([(bmin[0] + bmax[0]) * 0.5, bmin[1], (bmin[2] + bmax[2]) * 0.5], dtype=np.float32)

    out_prims: list[dict[str, Any]] = []
    for dmi, parts in grouped.items():
        ps, ns, us, is_ = [], [], [], []
        v_base = 0
        for p, n, u, idx in parts:
            ps.append(p - offset)
            ns.append(n)
            us.append(u)
            is_.append(idx + v_base)
            v_base += p.shape[0]
        pos_m = np.concatenate(ps, axis=0)
        nrm_m = np.concatenate(ns, axis=0)
        uv_m = np.concatenate(us, axis=0)
        idx_m = np.concatenate(is_, axis=0)
        out_prims.append(builder.add_primitive(pos_m, nrm_m, uv_m, idx_m, dmi))

    mesh_idx = builder.add_mesh(prefix, out_prims)
    size = tuple(float(x) for x in (bmax - bmin))
    return mesh_idx, size  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# SpeedTreeRaw XML -> Nanite-Assembly-ready glTF Tree Species
# ---------------------------------------------------------------------------

class TreeSpecies:
    def __init__(
        self,
        name: str,
        trunk_mesh: int | None,
        leaf_parts: list[tuple[int, list[float], list[float], list[float]]],
        height_m: float,
    ) -> None:
        self.name = name
        self.trunk_mesh = trunk_mesh
        # Each part: (mesh_idx, translation, rotation_quat, scale_vec)
        self.leaf_parts = leaf_parts
        self.height_m = height_m


def _resolve_biome_tex(xml_dir: Path, filename: str) -> Path | None:
    if not filename:
        return None
    for cand in (xml_dir / filename, xml_dir.parent / "textures" / filename, xml_dir.parent / filename):
        if cand.exists():
            return cand
    return None


def import_speedtree_xml(
    builder: GltfBuilder,
    xml_path: Path,
    species_name: str,
    max_leaf_templates: int = 12,
    max_leaf_refs: int = 160,
    leaf_scale_boost: float = 1.0,
) -> TreeSpecies:
    rt = ET.parse(xml_path).getroot()
    xml_dir = xml_path.parent

    # 1. Materials
    st_mat_to_dst: dict[str, int] = {}
    for m_el in rt.findall("Materials/Material"):
        mid = m_el.attrib["ID"]
        two_sided = m_el.attrib.get("TwoSided", "0") == "1"
        maps = {mp.attrib.get("Name", ""): mp.attrib.get("File", "") for mp in m_el.findall("Map")}

        color_path = _resolve_biome_tex(xml_dir, maps.get("Color", ""))
        normal_path = _resolve_biome_tex(xml_dir, maps.get("Normal", ""))
        rough_path = _resolve_biome_tex(xml_dir, maps.get("Roughness", ""))

        has_alpha = False
        if color_path is not None and color_path.suffix.lower() == ".png":
            with Image.open(color_path) as im:
                if im.mode == "RGBA":
                    # Check if alpha actually has transparent pixels
                    extrema = im.getextrema()
                    if extrema[3][0] < 245:
                        has_alpha = True

        pbr: dict[str, Any] = {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.72 if two_sided else 0.90,
        }
        if color_path is not None:
            pbr["baseColorTexture"] = {"index": builder.add_texture_from_path(color_path)}
        if rough_path is not None:
            # ORM / ORS both store Roughness in G; metallicFactor=0 zeroes out B cleanly.
            pbr["metallicRoughnessTexture"] = {"index": builder.add_texture_from_path(rough_path)}

        mat_doc: dict[str, Any] = {
            "name": f"{species_name}_mat{mid}",
            "pbrMetallicRoughness": pbr,
            "doubleSided": two_sided,
        }
        if normal_path is not None:
            mat_doc["normalTexture"] = {"index": builder.add_texture_from_path(normal_path), "scale": 1.0}
        if has_alpha:
            mat_doc["alphaMode"] = "MASK"
            mat_doc["alphaCutoff"] = 0.45
        st_mat_to_dst[mid] = builder.add_material(mat_doc)

    # 2. Trunk & branch geometry (<Objects/Object> with <Points> + <Triangles>)
    trunk_groups: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    max_y = 1.0
    for obj in rt.findall("Objects/Object"):
        pts_el = obj.find("Points")
        verts_el = obj.find("Vertices")
        if pts_el is None or verts_el is None:
            continue
        px = np.fromstring(pts_el.find("X").text or "", sep=" ", dtype=np.float32)
        py = np.fromstring(pts_el.find("Y").text or "", sep=" ", dtype=np.float32)
        pz = np.fromstring(pts_el.find("Z").text or "", sep=" ", dtype=np.float32)
        if px.size == 0:
            continue
        P = z_up_to_y_up(np.stack([px, py, pz], axis=1))
        max_y = max(max_y, float(P[:, 1].max()))

        u = np.fromstring(verts_el.find("TexcoordU").text or "", sep=" ", dtype=np.float32)
        v = 1.0 - np.fromstring(verts_el.find("TexcoordV").text or "", sep=" ", dtype=np.float32)

        for tr_el in obj.findall("Triangles"):
            pi_text = tr_el.find("PointIndices").text if tr_el.find("PointIndices") is not None else ""
            vi_text = tr_el.find("VertexIndices").text if tr_el.find("VertexIndices") is not None else ""
            if not pi_text:
                continue
            pi = np.fromstring(pi_text, sep=" ", dtype=np.int32)
            vi = np.fromstring(vi_text, sep=" ", dtype=np.int32) if vi_text else pi
            if pi.size < 3:
                continue
            tri_count = (pi.size // 3) * 3
            pi = pi[:tri_count]
            vi = vi[:tri_count]

            # Build per-unique (point, vert) vertex array cleanly
            if pi.shape == vi.shape and np.array_equal(pi, vi) and P.shape[0] == u.shape[0]:
                v_pos = P
                v_uv = np.stack([u, v], axis=1)
                idx = pi.astype(np.uint32)
            else:
                keys = pi.astype(np.int64) * 1000003 + vi.astype(np.int64)
                uniq, inv = np.unique(keys, return_inverse=True)
                u_pi = (uniq // 1000003).astype(np.int32)
                u_vi = (uniq % 1000003).astype(np.int32)
                v_pos = P[u_pi]
                v_uv = np.stack([u[u_vi], v[u_vi]], axis=1)
                idx = inv.astype(np.uint32)

            # Auto-orient closed/tubular branch winding so outward normals are CCW
            tris = idx.reshape(-1, 3)
            rel_p = v_pos.astype(np.float64) - v_pos.mean(axis=0, dtype=np.float64)
            vol = float(
                np.sum(np.einsum("ij,ij->i", rel_p[tris[:, 0]], np.cross(rel_p[tris[:, 1]], rel_p[tris[:, 2]])))
            )
            if vol < 0.0:
                idx = tris[:, [0, 2, 1]].reshape(-1)

            v_nrm = compute_smooth_normals(v_pos, idx)
            dmi = st_mat_to_dst.get(tr_el.attrib.get("Material", "0"), next(iter(st_mat_to_dst.values())))
            trunk_groups.setdefault(dmi, []).append((v_pos, v_nrm, v_uv, idx))

    trunk_mesh: int | None = None
    if trunk_groups:
        trunk_prims: list[dict[str, Any]] = []
        for dmi, parts in trunk_groups.items():
            ps, ns, us, is_ = [], [], [], []
            v_base = 0
            for p, n, u, idx in parts:
                ps.append(p)
                ns.append(n)
                us.append(u)
                is_.append(idx + v_base)
                v_base += p.shape[0]
            trunk_prims.append(
                builder.add_primitive(
                    np.concatenate(ps, axis=0),
                    np.concatenate(ns, axis=0),
                    np.concatenate(us, axis=0),
                    np.concatenate(is_, axis=0),
                    dmi,
                )
            )
        trunk_mesh = builder.add_mesh(f"{species_name}_Trunk", trunk_prims)

    # 3. Twig templates (<Meshes/Mesh>) — cap to representative templates if a species has hundreds
    all_mesh_els = rt.findall("Meshes/Mesh")
    orig_id_to_mesh_idx: dict[int, int] = {}
    selected_els = all_mesh_els
    remap_mod = 0
    if len(all_mesh_els) > max_leaf_templates:
        stride = max(1, len(all_mesh_els) // max_leaf_templates)
        selected_els = all_mesh_els[::stride][:max_leaf_templates]
        remap_mod = len(selected_els)

    selected_mesh_indices: list[int] = []
    for slot, m_el in enumerate(selected_els):
        orig_id = int(m_el.attrib["ID"])
        lod0 = next((l for l in m_el.findall("LOD") if l.attrib.get("Level") == "0"), m_el.find("LOD"))
        if lod0 is None:
            continue
        v_el = lod0.find("Vertices")
        ti_el = lod0.find("TriangleIndices")
        if v_el is None or ti_el is None or not ti_el.text:
            continue
        mx = np.fromstring(v_el.find("X").text or "", sep=" ", dtype=np.float32)
        my = np.fromstring(v_el.find("Y").text or "", sep=" ", dtype=np.float32)
        mz = np.fromstring(v_el.find("Z").text or "", sep=" ", dtype=np.float32)
        mu = np.fromstring(v_el.find("TexcoordU").text or "", sep=" ", dtype=np.float32)
        mv = 1.0 - np.fromstring(v_el.find("TexcoordV").text or "", sep=" ", dtype=np.float32)
        idx = np.fromstring(ti_el.text, sep=" ", dtype=np.uint32)
        idx = idx[: (idx.size // 3) * 3]
        if mx.size == 0 or idx.size < 3:
            continue
        pos = z_up_to_y_up(np.stack([mx, my, mz], axis=1))
        uv = np.stack([mu, mv], axis=1)
        nrm = compute_smooth_normals(pos, idx)
        dmi = st_mat_to_dst.get(m_el.attrib.get("Material", "1"), next(iter(st_mat_to_dst.values())))
        prim = builder.add_primitive(pos, nrm, uv, idx, dmi)
        mesh_idx = builder.add_mesh(f"{species_name}_Twig{slot}", [prim])
        orig_id_to_mesh_idx[orig_id] = mesh_idx
        selected_mesh_indices.append(mesh_idx)

    # 4. LeafReferences -> stratified assembly parts (<= max_leaf_refs)
    raw_refs: list[tuple[int, list[float], list[float], list[float]]] = []
    for lr in rt.findall(".//LeafReferences"):
        x_el = lr.find("X")
        if x_el is None or not x_el.text:
            continue
        xs = np.fromstring(x_el.text, sep=" ", dtype=np.float64)
        ys = np.fromstring(lr.find("Y").text or "", sep=" ", dtype=np.float64)
        zs = np.fromstring(lr.find("Z").text or "", sep=" ", dtype=np.float64)
        sc = np.fromstring(lr.find("Scale").text or "", sep=" ", dtype=np.float64)
        rx = np.fromstring(lr.find("RotAxisX").text or "", sep=" ", dtype=np.float64)
        ry = np.fromstring(lr.find("RotAxisY").text or "", sep=" ", dtype=np.float64)
        rz = np.fromstring(lr.find("RotAxisZ").text or "", sep=" ", dtype=np.float64)
        ang = np.fromstring(lr.find("RotAngle").text or "", sep=" ", dtype=np.float64)
        mids = np.fromstring(lr.find("MeshID").text or "", sep=" ", dtype=np.float64)
        for i in range(xs.size):
            mid_int = int(round(float(mids[i])))
            if mid_int in orig_id_to_mesh_idx:
                mesh_idx = orig_id_to_mesh_idx[mid_int]
            elif selected_mesh_indices:
                mesh_idx = selected_mesh_indices[mid_int % len(selected_mesh_indices)]
            else:
                continue
            # Z-up -> Y-up for position & rotation axis
            t = [float(xs[i]), float(zs[i]), float(-ys[i])]
            max_y = max(max_y, t[1])
            ax = np.array([rx[i], rz[i], -ry[i]], dtype=np.float64)
            q = quat_from_axis_angle(ax, math.radians(float(ang[i])))
            s_val = float(sc[i]) * leaf_scale_boost
            raw_refs.append((mesh_idx, t, q, [s_val, s_val, s_val]))

    if len(raw_refs) > max_leaf_refs:
        # Evenly stratified pick across the full canopy
        pick = np.linspace(0, len(raw_refs) - 1, max_leaf_refs, dtype=np.int64)
        leaf_parts = [raw_refs[int(i)] for i in pick]
    else:
        leaf_parts = raw_refs

    return TreeSpecies(species_name, trunk_mesh, leaf_parts, max_y)


def emit_tree_instance(
    builder: GltfBuilder,
    species: TreeSpecies,
    inst_idx: int,
    pos: tuple[float, float, float],
    yaw_rad: float,
    scale: float,
) -> None:
    children: list[int] = []
    for p_i, (mesh_idx, t, q, s) in enumerate(species.leaf_parts):
        cid = builder.add_node({
            "name": f"{species.name}_{inst_idx}_L{p_i}",
            "mesh": mesh_idx,
            "translation": t,
            "rotation": q,
            "scale": s,
        })
        children.append(cid)

    node: dict[str, Any] = {
        "name": f"{species.name}_{inst_idx}",
        "translation": [float(pos[0]), float(pos[1]), float(pos[2])],
        "rotation": quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), yaw_rad),
        "scale": [float(scale), float(scale), float(scale)],
    }
    if species.trunk_mesh is not None:
        node["mesh"] = species.trunk_mesh
    if children:
        node["children"] = children
    builder.add_node(node, root=True)


# ---------------------------------------------------------------------------
# Procedural Outdoor Daylight Sky HDRI (.exr)
# ---------------------------------------------------------------------------

def generate_daylight_sky_exr(out_path: Path, sun_dir: np.ndarray, width: int = 1024, height: int = 512) -> Path:
    """Generate a physically-inspired Rayleigh+Mie daylight sky equirectangular EXR
    so the forest clearing has a crisp blue sky, horizon haze, and matching sun glow."""
    u = (np.arange(width, dtype=np.float32) + 0.5) / float(width)
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(height)
    uu, vv = np.meshgrid(u, v)
    # Standard lat-long equirectangular mapping: phi in [-pi, pi], theta in [0, pi]
    phi = (uu - 0.5) * (2.0 * math.pi)
    theta = vv * math.pi
    sin_t = np.sin(theta)
    dx = sin_t * np.cos(phi)
    dy = np.cos(theta)
    dz = sin_t * np.sin(phi)

    s = sun_dir.astype(np.float32)
    s /= max(1e-6, float(np.linalg.norm(s)))
    cos_sun = np.clip(dx * s[0] + dy * s[1] + dz * s[2], -1.0, 1.0)

    # Sky dome gradient (above horizon)
    elev = np.clip(dy, 0.0, 1.0)
    horizon_t = np.power(1.0 - elev, 2.8)
    zenith_col = np.array([0.22, 0.52, 1.00], dtype=np.float32)
    horizon_col = np.array([0.86, 0.93, 1.00], dtype=np.float32)
    sky = zenith_col[None, None, :] * (1.0 - horizon_t[:, :, None]) + horizon_col[None, None, :] * horizon_t[:, :, None]

    # Realistic bright daylight sky + golden Mie halo + crisp sun disc
    mie = np.power(np.clip(cos_sun, 0.0, 1.0), 10.0) * 1.4 + np.power(np.clip(cos_sun, 0.0, 1.0), 96.0) * 12.0
    sun_disc = np.power(np.clip(cos_sun, 0.0, 1.0), 2048.0) * 280.0
    sun_tint = np.array([1.0, 0.93, 0.80], dtype=np.float32)
    sky = sky * 2.8 + (mie + sun_disc)[:, :, None] * sun_tint[None, None, :]

    # Ground hemisphere: sunlit warm mossy forest bounce
    g_t = np.clip(-dy, 0.0, 1.0)
    ground_col = (
        np.array([0.36, 0.42, 0.28], dtype=np.float32)[None, None, :] * (1.0 - g_t[:, :, None])
        + np.array([0.14, 0.17, 0.10], dtype=np.float32)[None, None, :] * g_t[:, :, None]
    )
    blend = np.clip(dy * 20.0 + 0.5, 0.0, 1.0)[:, :, None]
    img = sky * blend + ground_col * (1.0 - blend)
    img = np.ascontiguousarray(img, dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = OpenEXR.Header(width, height)
    half_f = Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
    header["channels"] = {"R": half_f, "G": half_f, "B": half_f}
    exr = OpenEXR.OutputFile(str(out_path), header)
    exr.writePixels({
        "R": img[:, :, 0].tobytes(),
        "G": img[:, :, 1].tobytes(),
        "B": img[:, :, 2].tobytes(),
    })
    exr.close()
    return out_path


# ---------------------------------------------------------------------------
# Main scene composer
# ---------------------------------------------------------------------------

def build_forest_scene(forest_root: Path, roi_size: float = 360.0) -> None:
    t0 = time.time()
    gen_dir = forest_root / "Generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    builder = GltfBuilder(forest_root)

    # Sun positioned in upper front-right sky so the clearing, dropship, and forest ridge
    # receive warm direct sunlight with crisp diagonal ray-traced/VSM shadows.
    sun_to_sky = np.array([0.52, 0.62, 0.58], dtype=np.float32)
    sun_to_sky /= float(np.linalg.norm(sun_to_sky))
    sky_exr = generate_daylight_sky_exr(gen_dir / "forest_daylight_sky.exr", sun_to_sky)
    print(f"[Sky] Generated daylight sky HDRI: {sky_exr}")

    # Scenic clearing surrounded by rolling forested hills (center=(-1055, -117) on 5km map)
    terrain = ForestTerrain(forest_root, center_wx=-1055.0, center_wz=-117.0, roi_size=roi_size)
    print(f"[Terrain] Loaded EXR ROI {roi_size:.0f}m x {roi_size:.0f}m, base_elev={terrain.base_elev:.1f}m")
    terrain.emit_tiles(builder, gen_dir, tiles_per_axis=4, quads_per_tile=64)

    # 1. Hero Dropship in the central clearing
    dropship_mesh, dropship_size = import_gltf_as_single_mesh(
        builder, forest_root / "aircraft/dropship_weathered.glb", gen_dir, "Dropship", recenter_bottom=True
    )
    ds_x, ds_z = -4.0, -6.0
    ds_y = terrain.height(ds_x, ds_z) - 0.15
    ds_nrm = terrain.normal(ds_x, ds_z, eps=6.0)
    # Gentle pitch/roll alignment with the clearing terrain (clamped to +/- 4 deg)
    pitch = max(-0.07, min(0.07, float(math.asin(max(-1.0, min(1.0, ds_nrm[2]))))))
    roll = max(-0.07, min(0.07, float(-math.asin(max(-1.0, min(1.0, ds_nrm[0]))))))
    yaw = math.radians(38.0)
    builder.add_node(
        {
            "name": "Hero_Dropship",
            "mesh": dropship_mesh,
            "translation": [ds_x, ds_y, ds_z],
            "rotation": quat_from_euler_xyz(pitch, yaw, roll),
            "scale": [0.75, 0.75, 0.75],
        },
        root=True,
    )
    print(f"[Dropship] Imported size={dropship_size} placed at ({ds_x:.1f}, {ds_y:.2f}, {ds_z:.1f})")

    # 2. Biome tree & shrub species (SpeedTreeRaw XML -> Nanite-Assembly-ready trees)
    species_specs = [
        ("Pine_A1", "biome/Pine_A/model/SM_Pine_A1_1.xml", 12, 300, 1.75),
        ("Ash_A2", "biome/Ash_Tree_A/model/SM_AshTree_A2_01.xml", 6, 260, 1.65),
        ("Maple_Large", "biome/Maple_A/model/SM_Maple_A1_5.xml", 6, 280, 1.75),
        ("Maple_Med1", "biome/Maple_A/model/SM_Maple_A3_1.xml", 5, 173, 1.25),
        ("Maple_Med2", "biome/Maple_A/model/SM_Maple_A3_2.xml", 5, 94, 1.25),
        ("YoungTree_A1", "biome/Tree_A/model/SM_Tree_A_Young_A1_1.xml", 4, 139, 1.15),
        ("Bramble_A1", "biome/Bramble_A/model/SM_Bramble_A1_01.xml", 12, 96, 1.15),
    ]
    species_map: dict[str, TreeSpecies] = {}
    for sname, rel_xml, max_tmpl, max_refs, boost in species_specs:
        ts = time.time()
        sp = import_speedtree_xml(
            builder,
            forest_root / rel_xml,
            sname,
            max_leaf_templates=max_tmpl,
            max_leaf_refs=max_refs,
            leaf_scale_boost=boost,
        )
        species_map[sname] = sp
        print(
            f"[Biome] {sname:14s}: height={sp.height_m:.1f}m parts={len(sp.leaf_parts):3d} "
            f"trunk={'yes' if sp.trunk_mesh is not None else 'no '} ({time.time()-ts:.1f}s)"
        )

    # 3. Scatter props (glTF 2.0 rocks, boulders, deadwood, ferns, grass, sprouts)
    scatter_specs = [
        ("Boulder_A", "scatter/cliff_boulders/cliff_boulder_a.gltf", False),
        ("Boulder_B", "scatter/cliff_boulders/cliff_boulder_b.gltf", False),
        ("MossRock_A", "scatter/rock_moss_set_02/sm_rock_moss_set_02_a.gltf", False),
        ("MossRock_B", "scatter/rock_moss_set_02/sm_rock_moss_set_02_b.gltf", False),
        ("MossRock_C", "scatter/rock_moss_set_02/sm_rock_moss_set_02_c.gltf", False),
        ("DeadTrunk", "scatter/dead_tree_trunk_02/sm_dead_tree_trunk_02.gltf", False),
        ("DeadBranch", "scatter/Dead_Branch_A/SM_Dead_Branch_A1_01.gltf", False),
        ("Fern_01", "scatter/Fern_B/SM_Fern_BPatch01_1.gltf", True),
        ("Fern_02", "scatter/Fern_B/SM_Fern_BPatch02_1.gltf", True),
        ("WildGrass_01", "scatter/WildGrass/SM_WildGrass_Patch01_01.gltf", True),
        ("WildGrass_02", "scatter/WildGrass/SM_WildGrass_Patch02_01.gltf", True),
        ("Sprout_01", "scatter/Tree_A_Sprout/SM_Tree_A_SproutPatch01_1.gltf", True),
    ]
    scatter_meshes: dict[str, int] = {}
    for pname, rel_gltf, dbl in scatter_specs:
        mid, sz = import_gltf_as_single_mesh(
            builder, forest_root / rel_gltf, gen_dir, pname, recenter_bottom=True, force_double_sided=dbl
        )
        scatter_meshes[pname] = mid
        print(f"[Scatter] {pname:14s}: size=({sz[0]:.2f}, {sz[1]:.2f}, {sz[2]:.2f})")

    # 4. Deterministic procedural forest placement (seeded RNG + heroic grove framing)
    rng = np.random.default_rng(20261112)
    half = roi_size * 0.5 - 8.0

    # Startup camera sits at (24, h + 5.0, 28) looking across the sunlit clearing toward the dropship (-4, h + 3.8, -6).
    cam_x, cam_z = 24.0, 28.0

    def point_to_segment_dist2(px: float, pz: float, ax: float, az: float, bx: float, bz: float) -> float:
        abx, abz = bx - ax, bz - az
        apx, apz = px - ax, pz - az
        t = max(0.0, min(1.0, (apx * abx + apz * abz) / max(1e-6, abx * abx + abz * abz)))
        cx, cz = ax + t * abx, az + t * abz
        return (px - cx) ** 2 + (pz - cz) ** 2

    placed_trees: list[tuple[float, float, float]] = []  # (x, z, min_radius)
    species_inst_counter: dict[str, int] = {k: 0 for k in species_map}

    def place_trees(
        species_name: str,
        target_count: int,
        min_clear: float,
        scale_lo: float,
        scale_hi: float,
        min_dist: float,
        ring_lo: float,
        ring_hi: float,
        center_x: float = ds_x,
        center_z: float = ds_z,
    ) -> int:
        sp = species_map[species_name]
        placed = 0
        attempts = 0
        while placed < target_count and attempts < target_count * 50:
            attempts += 1
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = math.sqrt(float(rng.uniform(ring_lo * ring_lo, ring_hi * ring_hi)))
            x = center_x + math.cos(ang) * rad
            z = center_z + math.sin(ang) * rad
            if abs(x) > half or abs(z) > half:
                continue
            d_drop = math.hypot(x - ds_x, z - ds_z)
            if d_drop < 21.0:
                continue
            # Keep camera sightline corridor clear of tall trunks
            if point_to_segment_dist2(x, z, cam_x, cam_z, ds_x, ds_z) < min_clear * min_clear:
                continue
            too_close = False
            for tx, tz, tr in placed_trees:
                rr = max(min_dist, tr)
                if (x - tx) ** 2 + (z - tz) ** 2 < rr * rr:
                    too_close = True
                    break
            if too_close:
                continue
            y = terrain.height(x, z) - 0.35
            sc = float(rng.uniform(scale_lo, scale_hi))
            yaw_r = float(rng.uniform(0.0, 2.0 * math.pi))
            idx_num = species_inst_counter[species_name]
            species_inst_counter[species_name] = idx_num + 1
            emit_tree_instance(builder, sp, idx_num, (x, y, z), yaw_r, sc)
            placed_trees.append((x, z, min_dist))
            placed += 1
        return placed

    tree_counts: dict[str, int] = {}
    # Inner heroic grove ring (22..72m): dense wall of tall Pines, Maples & Ash framing the clearing & background ridge
    tree_counts["Pine_A1"] = place_trees("Pine_A1", 36, min_clear=11.0, scale_lo=0.92, scale_hi=1.25, min_dist=7.5, ring_lo=22.0, ring_hi=72.0)
    tree_counts["Maple_Large"] = place_trees("Maple_Large", 24, min_clear=12.0, scale_lo=0.90, scale_hi=1.18, min_dist=8.5, ring_lo=24.0, ring_hi=75.0)
    tree_counts["Ash_A2"] = place_trees("Ash_A2", 24, min_clear=11.0, scale_lo=0.95, scale_hi=1.25, min_dist=7.5, ring_lo=23.0, ring_hi=75.0)
    # Mid/outer forest ring (70..165m): distant forested hills for Nanite LOD streaming
    tree_counts["Pine_A1"] += place_trees("Pine_A1", 28, min_clear=12.0, scale_lo=0.95, scale_hi=1.30, min_dist=10.0, ring_lo=70.0, ring_hi=165.0)
    tree_counts["Maple_Large"] += place_trees("Maple_Large", 18, min_clear=12.0, scale_lo=0.90, scale_hi=1.20, min_dist=11.0, ring_lo=70.0, ring_hi=165.0)
    tree_counts["Ash_A2"] += place_trees("Ash_A2", 18, min_clear=12.0, scale_lo=0.95, scale_hi=1.25, min_dist=10.0, ring_lo=70.0, ring_hi=165.0)
    # Lush understory around clearing edge & hillsides
    tree_counts["Maple_Med1"] = place_trees("Maple_Med1", 44, min_clear=9.5, scale_lo=0.85, scale_hi=1.20, min_dist=5.0, ring_lo=21.0, ring_hi=95.0)
    tree_counts["Maple_Med2"] = place_trees("Maple_Med2", 44, min_clear=9.0, scale_lo=0.85, scale_hi=1.20, min_dist=4.5, ring_lo=21.0, ring_hi=95.0)
    tree_counts["YoungTree_A1"] = place_trees("YoungTree_A1", 55, min_clear=8.0, scale_lo=0.85, scale_hi=1.35, min_dist=3.5, ring_lo=21.0, ring_hi=95.0)
    tree_counts["Bramble_A1"] = place_trees("Bramble_A1", 40, min_clear=6.0, scale_lo=0.90, scale_hi=1.40, min_dist=2.8, ring_lo=19.0, ring_hi=80.0)
    print(f"[Trees] Placed {sum(tree_counts.values())} trees: {tree_counts}")

    # 5. Scatter props: boulders framing clearing, mossy rocks, dead logs, ferns & lush wild grass
    scatter_total = 0

    def place_scatter(names: list[str], count: int, r_lo: float, r_hi: float, sc_lo: float, sc_hi: float, sink: float, avoid_cam_r: float = 4.0) -> int:
        nonlocal scatter_total
        placed = 0
        for _ in range(count * 4):
            if placed >= count:
                break
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = math.sqrt(float(rng.uniform(r_lo * r_lo, r_hi * r_hi)))
            x = ds_x + math.cos(ang) * rad
            z = ds_z + math.sin(ang) * rad
            if abs(x) > half or abs(z) > half:
                continue
            if math.hypot(x - cam_x, z - cam_z) < avoid_cam_r:
                continue
            y = terrain.height(x, z) - sink
            pname = names[int(rng.integers(0, len(names)))]
            sc = float(rng.uniform(sc_lo, sc_hi))
            yaw_r = float(rng.uniform(0.0, 2.0 * math.pi))
            nrm = terrain.normal(x, z, eps=1.5)
            p_r = float(math.asin(max(-0.5, min(0.5, nrm[2])))) * 0.5
            r_r = float(-math.asin(max(-0.5, min(0.5, nrm[0])))) * 0.5
            builder.add_node(
                {
                    "name": f"Sc_{pname}_{scatter_total}",
                    "mesh": scatter_meshes[pname],
                    "translation": [x, y, z],
                    "rotation": quat_from_euler_xyz(p_r, yaw_r, r_r),
                    "scale": [sc, sc, sc],
                },
                root=True,
            )
            placed += 1
            scatter_total += 1
        return placed

    place_scatter(["Boulder_A", "Boulder_B"], 36, 18.0, 95.0, 1.3, 2.6, sink=0.30, avoid_cam_r=8.0)
    place_scatter(["MossRock_A", "MossRock_B", "MossRock_C"], 110, 14.0, 85.0, 0.85, 1.9, sink=0.12, avoid_cam_r=5.5)
    place_scatter(["DeadTrunk", "DeadBranch"], 60, 16.0, 90.0, 0.9, 1.5, sink=0.06, avoid_cam_r=5.5)
    place_scatter(["Fern_01", "Fern_02", "Sprout_01"], 280, 13.0, 75.0, 1.0, 1.7, sink=0.04, avoid_cam_r=3.5)
    place_scatter(["WildGrass_01", "WildGrass_02"], 560, 12.0, 70.0, 1.1, 1.9, sink=0.03, avoid_cam_r=3.0)
    print(f"[Scatter] Placed {scatter_total} scatter prop instances")

    # 6. High-altitude warm afternoon Sun key light (KHR_lights_punctual point light
    #    so both RayTracedShadowPass and VSM cast crisp shadows; glTF directional lights
    #    are intentionally ignored by Scene in favor of world.environment).
    sun_dist = 320.0
    sun_pos = (sun_to_sky * sun_dist).tolist()
    builder.lights.append({
        "name": "ForestSunKey",
        "type": "point",
        "color": [1.0, 0.94, 0.82],
        "intensity": 1.6e6,
        "range": 1200.0,
    })
    builder.add_node(
        {
            "name": "ForestSunNode",
            "translation": [float(sun_pos[0]), float(sun_pos[1]), float(sun_pos[2])],
            "extensions": {"KHR_lights_punctual": {"light": 0}},
        },
        root=True,
    )

    out_gltf = forest_root / "ForestScene.gltf"
    builder.save(out_gltf, "ForestScene.bin")

    cam_ground = terrain.height(cam_x, cam_z)
    ds_ground = terrain.height(ds_x, ds_z)
    print(
        f"[Done] Wrote {out_gltf} ({out_gltf.stat().st_size / 1e6:.2f} MB) + "
        f"ForestScene.bin ({builder.bin_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s"
    )
    print(
        f"  meshes={len(builder.meshes)} materials={len(builder.materials)} "
        f"textures={len(builder.textures)} nodes={len(builder.nodes)}"
    )
    print(
        f"  Suggested camera: eye=[{cam_x:.2f}, {cam_ground + 5.0:.2f}, {cam_z:.2f}] "
        f"center=[{ds_x:.2f}, {ds_ground + 3.8:.2f}, {ds_z:.2f}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Asset/Forest/ForestScene.gltf from NVIDIA Forest assets")
    parser.add_argument("--forest-root", type=Path, default=Path("Asset/Forest"))
    parser.add_argument("--roi-size", type=float, default=360.0)
    args = parser.parse_args()
    build_forest_scene(args.forest_root, roi_size=args.roi_size)


if __name__ == "__main__":
    main()
