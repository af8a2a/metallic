#!/usr/bin/env python3
"""
Bake physically grounded 2048x2048 portrait skin maps and a tileable 512x512
epidermal micro-pore detail normal map directly from BisquePortrait.glb's 3D
sculpted geometry, vertex curvature, UV-to-world texel density, and base albedo.

Outputs (under Asset/LookDev/GroomShowcase/Candidates/ChestnutLob/Textures/):
  - BisquePortrait_Skin_Albedo.png      (2048x2048 sRGB: portrait epidermal tone + subtle micro-mottling)
  - BisquePortrait_Skin_ORM.png         (2048x2048 Linear: R=Cavity AO, G=Regional Roughness, B=SSS Curvature/Wrap)
  - BisquePortrait_Skin_Normal.png      (2048x2048 Linear: anatomically masked macro/meso skin & lip normal)
  - BisquePortrait_PoreDetail_Normal.png (512x512 Linear: seamlessly tileable epidermal micro-pore detail normal)
"""

from __future__ import annotations

import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parents[1]
GLB_PATH = REPO / "Asset" / "LookDev" / "GroomShowcase" / "Candidates" / "ChestnutLob" / "BisquePortrait.glb"
OUT_DIR = REPO / "Asset" / "LookDev" / "GroomShowcase" / "Candidates" / "ChestnutLob" / "Textures"


def load_glb(path: Path) -> tuple[dict, bytes]:
    with path.open("rb") as f:
        magic, _ver, _length = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise ValueError(f"Not a valid GLB file: {path}")
        clen, _ctype = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(clen))
        blen, _btype = struct.unpack("<II", f.read(8))
        blob = f.read(blen)
    return gltf, blob


def read_accessor(gltf: dict, blob: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ctype_map = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    ncomp_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dt = ctype_map[acc["componentType"]]
    nc = ncomp_map[acc["type"]]
    arr = np.frombuffer(blob, dtype=dt, count=acc["count"] * nc, offset=off).copy()
    return arr.reshape((acc["count"], nc)) if nc > 1 else arr


def compute_vertex_curvature_and_ao(
    pos: np.ndarray,
    nrm: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute 1-ring + 2-ring mean curvature (signed, positive=convex, negative=concave)
    and multi-scale geometric cavity AO directly on the 3D sculpted head mesh.
    """
    nverts = len(pos)
    tris = indices.reshape(-1, 3)

    # Weld geometrically coincident UV-seam vertices so curvature has zero UV seam artifacts
    quant = np.round(pos * 1e5).astype(np.int64)
    _, inv, counts = np.unique(quant, axis=0, return_inverse=True, return_counts=True)
    nweld = len(counts)

    w_pos = np.zeros((nweld, 3), dtype=np.float64)
    w_nrm = np.zeros((nweld, 3), dtype=np.float64)
    np.add.at(w_pos, inv, pos)
    np.add.at(w_nrm, inv, nrm)
    w_pos /= counts[:, None]
    w_nrm_len = np.linalg.norm(w_nrm, axis=1, keepdims=True)
    w_nrm /= np.maximum(w_nrm_len, 1e-12)

    w_tris = inv[tris]
    edges_a = np.concatenate([w_tris[:, 0], w_tris[:, 1], w_tris[:, 2]])
    edges_b = np.concatenate([w_tris[:, 1], w_tris[:, 2], w_tris[:, 0]])
    src = np.concatenate([edges_a, edges_b])
    dst = np.concatenate([edges_b, edges_a])

    # Distance-weighted umbrella Laplacian (robust on non-uniform facial topology)
    diff = w_pos[dst] - w_pos[src]
    elen = np.linalg.norm(diff, axis=1)
    w_edge = 1.0 / np.maximum(elen, 1e-4)

    lap_sum = np.zeros((nweld, 3), dtype=np.float64)
    w_sum = np.zeros(nweld, dtype=np.float64)
    np.add.at(lap_sum, src, diff * w_edge[:, None])
    np.add.at(w_sum, src, w_edge)
    avg_offset = lap_sum / np.maximum(w_sum[:, None], 1e-12)

    # Signed mean curvature: if neighbors are behind normal -> convex (+), in front -> concave (-)
    curv_1 = -np.sum(avg_offset * w_nrm, axis=1)
    # Normalize by local average edge length so curvature is dimensionless
    elen_sum = np.zeros(nweld, dtype=np.float64)
    deg = np.zeros(nweld, dtype=np.float64)
    np.add.at(elen_sum, src, elen)
    np.add.at(deg, src, 1.0)
    mean_edge = elen_sum / np.maximum(deg, 1.0)
    curv_norm = curv_1 / np.maximum(mean_edge, 1e-4)

    # Multi-scale smooth curvature (2 diffusion steps) for broader cavity AO (eye sockets, nose wings, ear concha)
    curv_smooth = curv_norm.copy()
    for _ in range(4):
        s_num = np.zeros(nweld, dtype=np.float64)
        np.add.at(s_num, src, curv_smooth[dst])
        curv_smooth = 0.5 * curv_smooth + 0.5 * (s_num / np.maximum(deg, 1.0))

    # Multi-scale broad depression: compare vertex to smoothed position (6 iterations)
    p_smooth = w_pos.copy()
    for _ in range(6):
        p_num = np.zeros((nweld, 3), dtype=np.float64)
        np.add.at(p_num, src, p_smooth[dst])
        p_smooth = 0.5 * p_smooth + 0.5 * (p_num / np.maximum(deg[:, None], 1.0))
    broad_curv = -np.sum((p_smooth - w_pos) * w_nrm, axis=1) / np.maximum(mean_edge * 3.0, 1e-4)

    # Combine fine crease concavity + broader socket/ear concavity into Cavity AO in [0.28, 1.0]
    fine_concavity = np.clip(-curv_norm * 1.45, 0.0, 1.0)
    mid_concavity = np.clip(-curv_smooth * 1.85, 0.0, 1.0)
    broad_concavity = np.clip(-broad_curv * 0.95, 0.0, 1.0)
    cavity = np.clip(0.50 * fine_concavity + 0.35 * mid_concavity + 0.35 * broad_concavity, 0.0, 1.0)
    ao = np.clip(1.0 - 0.62 * cavity, 0.32, 1.0)

    # Positive convexity (nose bridge/tip, ear helix, lips, brow, cheekbones) for SSS wrap mask
    convex = np.clip(0.55 * np.clip(curv_smooth * 2.2, 0.0, 1.0) + 0.45 * np.clip(broad_curv * 1.35, 0.0, 1.0), 0.0, 1.0)

    return ao[inv].astype(np.float32), convex[inv].astype(np.float32)


def rasterize_uv_attributes(
    uv: np.ndarray,
    indices: np.ndarray,
    attrs: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Rasterize per-vertex attributes (N, C) into a (size, size, C) UV image using exact
    barycentric interpolation, returning (image, coverage_mask).
    """
    C = attrs.shape[1]
    img = np.zeros((size, size, C), dtype=np.float32)
    mask = np.zeros((size, size), dtype=np.bool_)

    tris = indices.reshape(-1, 3)
    uv_px = np.empty_like(uv, dtype=np.float32)
    uv_px[:, 0] = uv[:, 0] * (size - 1)
    uv_px[:, 1] = uv[:, 1] * (size - 1)  # glTF UV v=0 is top of image (matches PIL y=0)

    p0 = uv_px[tris[:, 0]]
    p1 = uv_px[tris[:, 1]]
    p2 = uv_px[tris[:, 2]]

    v0 = p1 - p0
    v1 = p2 - p0
    denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    valid = np.abs(denom) > 1e-8

    xmin = np.maximum(0, np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32))
    xmax = np.minimum(size - 1, np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32))
    ymin = np.maximum(0, np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32))
    ymax = np.minimum(size - 1, np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32))

    a0 = attrs[tris[:, 0]]
    a1 = attrs[tris[:, 1]]
    a2 = attrs[tris[:, 2]]

    for t in np.nonzero(valid)[0]:
        x0, x1 = xmin[t], xmax[t]
        y0, y1 = ymin[t], ymax[t]
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float32)
        ys = np.arange(y0, y1 + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        dx = gx - p0[t, 0]
        dy = gy - p0[t, 1]
        inv_d = 1.0 / denom[t]
        w1 = (dx * v1[t, 1] - dy * v1[t, 0]) * inv_d
        w2 = (v0[t, 0] * dy - v0[t, 1] * dx) * inv_d
        w0 = 1.0 - w1 - w2
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        iy, ix = np.nonzero(inside)
        py = y0 + iy
        px = x0 + ix
        val = (
            w0[inside, None] * a0[t]
            + w1[inside, None] * a1[t]
            + w2[inside, None] * a2[t]
        )
        img[py, px] = val
        mask[py, px] = True

    return img, mask


def dilate_uv_seams(img: np.ndarray, mask: np.ndarray, iterations: int = 12) -> np.ndarray:
    """Push valid UV island boundary values outward to eliminate mipmap seam bleeding."""
    out = img.copy()
    filled = mask.copy()
    shifts = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
    for _ in range(iterations):
        if np.all(filled):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(filled.shape, dtype=np.float32)
        for dy, dx in shifts:
            shifted_m = np.roll(np.roll(filled, dy, axis=0), dx, axis=1)
            shifted_v = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            # Zero out wraparound borders
            if dy > 0:
                shifted_m[:dy, :] = False
            elif dy < 0:
                shifted_m[dy:, :] = False
            if dx > 0:
                shifted_m[:, :dx] = False
            elif dx < 0:
                shifted_m[:, dx:] = False
            acc += shifted_v * shifted_m[..., None]
            cnt += shifted_m
        newly = (~filled) & (cnt > 0)
        if not np.any(newly):
            break
        out[newly] = acc[newly] / cnt[newly, None]
        filled[newly] = True
    return out


def periodic_value_noise(size: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    """Seamlessly tileable bicubic-like smooth 2D value noise."""
    grid = rng.random((freq, freq), dtype=np.float32)
    coords = np.linspace(0.0, float(freq), size, endpoint=False, dtype=np.float32)
    i0 = np.floor(coords).astype(np.int32) % freq
    i1 = (i0 + 1) % freq
    f = coords - np.floor(coords)
    u = f * f * (3.0 - 2.0 * f)
    v00 = grid[i0[:, None], i0[None, :]]
    v01 = grid[i0[:, None], i1[None, :]]
    v10 = grid[i1[:, None], i0[None, :]]
    v11 = grid[i1[:, None], i1[None, :]]
    top = v00 * (1.0 - u[None, :]) + v01 * u[None, :]
    bot = v10 * (1.0 - u[None, :]) + v11 * u[None, :]
    return top * (1.0 - u[:, None]) + bot * u[:, None]


def periodic_worley_pores(size: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    """
    Seamlessly tileable cellular pore dimple field (sharp inverted Worley dimples
    surrounded by soft epidermal ridges — physically resembles real sebaceous pores).
    """
    pts_y = (np.arange(cells)[:, None] + 0.15 + 0.70 * rng.random((cells, cells))) / cells
    pts_x = (np.arange(cells)[None, :] + 0.15 + 0.70 * rng.random((cells, cells))) / cells
    radii = 0.55 + 0.65 * rng.random((cells, cells))

    y = (np.arange(size, dtype=np.float32) + 0.5) / size
    x = (np.arange(size, dtype=np.float32) + 0.5) / size
    cy = np.floor(y * cells).astype(np.int32) % cells
    cx = np.floor(x * cells).astype(np.int32) % cells

    d1 = np.full((size, size), 1e9, dtype=np.float32)
    d2 = np.full((size, size), 1e9, dtype=np.float32)
    r1 = np.ones((size, size), dtype=np.float32)

    for dy in (-1, 0, 1):
        ny = (cy + dy) % cells
        for dx in (-1, 0, 1):
            nx = (cx + dx) % cells
            py = pts_y[ny[:, None], nx[None, :]]
            px = pts_x[ny[:, None], nx[None, :]]
            dd_y = y[:, None] - py
            dd_y -= np.round(dd_y)
            dd_x = x[None, :] - px
            dd_x -= np.round(dd_x)
            dist = np.sqrt(dd_x * dd_x + dd_y * dd_y) * cells
            closer = dist < d1
            d2 = np.where(closer, d1, np.minimum(d2, dist))
            r1 = np.where(closer, radii[ny[:, None], nx[None, :]], r1)
            d1 = np.where(closer, dist, d1)

    # Soft circular sebaceous pore dimple (avoid sharp polygonal Voronoi cell-edge ridges)
    pore_pit = np.exp(-((d1 / (0.24 * r1)) ** 2.0))
    soft_micro = np.exp(-((np.maximum(d2 - d1, 0.0) / 0.16) ** 2.0))
    return (-0.88 * pore_pit - 0.12 * soft_micro).astype(np.float32)


def height_to_normal(height: np.ndarray, strength: float, periodic: bool = False) -> np.ndarray:
    """Convert scalar heightfield to tangent-space normal map in [0, 1] RGB (OpenGL/glTF +Y up)."""
    if periodic:
        dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
        dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
    else:
        dx = np.zeros_like(height)
        dy = np.zeros_like(height)
        dx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 0.5
        dy[1:-1, :] = (height[2:, :] - height[:-2, :]) * 0.5

    # glTF tangent-space convention: +X = +U (right), +Y = +V (down in image -> invert dy for OpenGL/glTF +Y bitangent)
    nx = -dx * strength
    ny = dy * strength
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def gauss_3d(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / max(sigma, 1e-6)) ** 2)


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_tileable_pore_detail(size: int = 512) -> Image.Image:
    rng = np.random.default_rng(20261208)
    pores_fine = periodic_worley_pores(size, 42, rng)
    pores_mid = periodic_worley_pores(size, 24, rng)
    grain_hi = periodic_value_noise(size, 96, rng) - 0.5
    grain_lo = periodic_value_noise(size, 32, rng) - 0.5
    height = 0.45 * pores_fine + 0.25 * pores_mid + 0.20 * grain_hi + 0.10 * grain_lo
    normal_rgb = height_to_normal(height, strength=1.85, periodic=True)
    return Image.fromarray((normal_rgb * 255.0 + 0.5).astype(np.uint8))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gltf, blob = load_glb(GLB_PATH)

    # Extract original 1024x1024 skin albedo and 256x256 hazel iris albedo
    bv_img = gltf["bufferViews"][gltf["images"][0]["bufferView"]]
    off = bv_img.get("byteOffset", 0)
    orig_albedo = Image.open(io.BytesIO(blob[off : off + bv_img["byteLength"]])).convert("RGB")

    bv_iris = gltf["bufferViews"][gltf["images"][1]["bufferView"]]
    off_iris = bv_iris.get("byteOffset", 0)
    iris_albedo = Image.open(io.BytesIO(blob[off_iris : off_iris + bv_iris["byteLength"]])).convert("RGB")
    iris_albedo.save(OUT_DIR / "BisquePortrait_Iris_Albedo.png")

    # Mesh 0: GEO-head_sculpting_realistic.001
    prim = gltf["meshes"][0]["primitives"][0]
    pos = read_accessor(gltf, blob, prim["attributes"]["POSITION"])
    nrm = read_accessor(gltf, blob, prim["attributes"]["NORMAL"])
    uv = read_accessor(gltf, blob, prim["attributes"]["TEXCOORD_0"])
    indices = read_accessor(gltf, blob, prim["indices"])

    print(f"[Bake] Computing 3D curvature & Cavity AO on {len(pos)} verts / {len(indices)//3} tris...")
    v_ao, v_convex = compute_vertex_curvature_and_ao(pos, nrm, indices)

    # Pack per-vertex attributes for exact UV rasterization:
    # [0..2]: 3D position (x, y, z)
    # [3..5]: 3D normal (nx, ny, nz)
    # [6]:    Cavity AO
    # [7]:    Positive convexity
    v_attrs = np.concatenate([pos, nrm, v_ao[:, None], v_convex[:, None]], axis=1).astype(np.float32)

    size = 2048
    print(f"[Bake] Rasterizing {size}x{size} UV attribute maps...")
    uv_attrs, uv_mask = rasterize_uv_attributes(uv, indices, v_attrs, size)
    # Seed uncovered UV background with neutral AO=1.0, convex=0.45 before seam dilation
    uv_attrs[~uv_mask, 6] = 1.0
    uv_attrs[~uv_mask, 7] = 0.45
    uv_attrs = dilate_uv_seams(uv_attrs, uv_mask, iterations=28)

    px = uv_attrs[..., 0]
    py = uv_attrs[..., 1]
    pz = uv_attrs[..., 2]
    nx = uv_attrs[..., 3]
    ny = uv_attrs[..., 4]
    nz = uv_attrs[..., 5]
    baked_ao = np.clip(uv_attrs[..., 6], 0.30, 1.0)
    baked_convex = np.clip(uv_attrs[..., 7], 0.0, 1.0)

    # Upscale original albedo cleanly to 2048x2048
    albedo_pil = orig_albedo.resize((size, size), Image.Resampling.BICUBIC)
    albedo = np.asarray(albedo_pil, dtype=np.float32) / 255.0

    # Detect outer painted lips strictly on the vermilion lip area (normal skin redness is 0.148..0.165, lips jump to 0.205+)
    redness = albedo[..., 0] - 0.5 * (albedo[..., 1] + albedo[..., 2])
    lip_3d = smoothstep(0.32, 0.40, pz) * gauss_3d(px, 0.0, 0.11) * gauss_3d(py, -0.080, 0.045) * smoothstep(0.05, 0.45, nz)
    lip_mask = np.clip(smoothstep(0.175, 0.198, redness) * smoothstep(0.08, 0.30, lip_3d), 0.0, 1.0)

    # Smooth lip mask gently to keep crisp vermilion border with zero philtrum bleed
    lip_mask = np.asarray(
        Image.fromarray((lip_mask * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.5)),
        dtype=np.float32,
    ) / 255.0

    # Anatomical 3D masks aligned directly to BisquePortrait.glb landmarks:
    # Eyes at (+/-0.124, 0.176, 0.362), Nose tip at (0.0, 0.045, 0.488)
    front_face = smoothstep(0.12, 0.32, pz)
    nose_tip = gauss_3d(px, 0.0, 0.055) * gauss_3d(py, 0.048, 0.050) * smoothstep(0.38, 0.46, pz)
    nose_bridge = gauss_3d(px, 0.0, 0.045) * gauss_3d(py, 0.125, 0.075) * smoothstep(0.34, 0.42, pz)
    nose_wings = gauss_3d(np.abs(px), 0.058, 0.032) * gauss_3d(py, 0.035, 0.035) * smoothstep(0.34, 0.43, pz)
    forehead = gauss_3d(px, 0.0, 0.17) * gauss_3d(py, 0.30, 0.09) * smoothstep(0.24, 0.38, pz)
    cheeks = gauss_3d(np.abs(px), 0.155, 0.085) * gauss_3d(py, 0.06, 0.085) * smoothstep(0.22, 0.36, pz)
    chin = gauss_3d(px, 0.0, 0.085) * gauss_3d(py, -0.17, 0.065) * smoothstep(0.26, 0.38, pz)
    eye_region = gauss_3d(np.abs(px), 0.124, 0.068) * gauss_3d(py, 0.176, 0.048) * smoothstep(0.28, 0.37, pz)
    eyelid_upper = gauss_3d(np.abs(px), 0.124, 0.055) * gauss_3d(py, 0.205, 0.024) * smoothstep(0.30, 0.37, pz)
    ears = smoothstep(0.27, 0.36, np.abs(px)) * gauss_3d(py, 0.08, 0.12) * gauss_3d(pz, -0.02, 0.12)
    neck_torso = smoothstep(-0.14, -0.32, py)

    # T-zone sebum mask (nose + inner forehead + chin)
    t_zone = np.clip(1.0 * nose_tip + 0.85 * nose_bridge + 0.70 * nose_wings + 0.55 * forehead + 0.45 * chin, 0.0, 1.0)

    # 1. Cavity AO (R channel of ORM)
    # Enhance subtle eyelid crease, nostril, and under-chin grounding AO on top of baked 3D mesh concavity
    nostril_ao = gauss_3d(np.abs(px), 0.036, 0.018) * gauss_3d(py, 0.012, 0.016) * smoothstep(0.38, 0.45, pz) * smoothstep(0.1, -0.5, ny)
    under_chin_ao = gauss_3d(px, 0.0, 0.16) * gauss_3d(py, -0.25, 0.065) * smoothstep(0.10, 0.28, pz) * smoothstep(0.0, -0.65, ny)
    cavity_ao = np.clip(baked_ao * (1.0 - 0.38 * nostril_ao) * (1.0 - 0.20 * under_chin_ao) * (1.0 - 0.12 * eyelid_upper), 0.25, 1.0)

    # 2. Multi-scale skin noise for micro-roughness, fine pores, and epidermal albedo variation
    rng = np.random.default_rng(70705070)
    noise_low = periodic_value_noise(size, 32, rng)
    noise_mid = periodic_value_noise(size, 128, rng)
    noise_hi = periodic_value_noise(size, 384, rng)
    pores_macro = periodic_worley_pores(size, 260, rng)

    # 3. Regional Roughness (G channel of ORM)
    # Realistic human portrait epidermis roughness (natural satin skin, never sweaty):
    # Base face ~0.50, T-zone ~0.40-0.44, lips ~0.30, ears ~0.46, neck/shoulders ~0.55, cavities matte
    roughness = np.full((size, size), 0.50, dtype=np.float32)
    roughness += 0.05 * neck_torso
    roughness -= 0.08 * t_zone
    roughness -= 0.03 * cheeks * (1.0 - t_zone)
    roughness -= 0.04 * ears
    roughness = roughness * (1.0 - lip_mask) + 0.30 * lip_mask
    # Micro-variation from sebum mottling + fine pores
    roughness += (noise_mid - 0.5) * 0.045 + (noise_hi - 0.5) * 0.025 - pores_macro * 0.018
    # Cavities (nostrils, deep creases) stay matte so they don't show fake specular highlights
    roughness += (1.0 - cavity_ao) * 0.12
    roughness = np.clip(roughness, 0.25, 0.72)

    # 4. Anatomical SSS Curvature / Wrap Radius Mask (B channel of ORM)
    # High on ears, nose tip/wings, lips, convex facial ridges; moderate on cheeks/forehead; lower on thick torso
    sss_mask = 0.44 + 0.36 * baked_convex
    sss_mask += 0.26 * ears + 0.22 * nose_tip + 0.20 * nose_wings + 0.18 * lip_mask + 0.10 * cheeks
    sss_mask -= 0.14 * neck_torso
    sss_mask = np.clip(sss_mask, 0.25, 1.0)

    # Save ORM (R=Cavity AO, G=Roughness, B=SSS Curvature/Wrap) with clean seam dilation
    orm_rgb = np.stack([cavity_ao, roughness, sss_mask], axis=-1)
    orm_rgb = dilate_uv_seams(orm_rgb, uv_mask, iterations=28)
    Image.fromarray((orm_rgb * 255.0 + 0.5).astype(np.uint8)).save(OUT_DIR / "BisquePortrait_Skin_ORM.png")

    # 5. Anatomically Masked Skin Normal Map (2048x2048)
    # Regional pore strength: stronger on nose wings, inner cheeks, chin, forehead; delicate on eyelids/neck
    pore_strength_map = (
        0.35
        + 0.65 * np.clip(nose_wings + nose_tip * 0.8 + cheeks * 0.65 + chin * 0.6 + forehead * 0.45, 0.0, 1.0)
        - 0.22 * eye_region
        - 0.15 * neck_torso
    )
    pore_strength_map = np.clip(pore_strength_map * (1.0 - 0.85 * lip_mask), 0.12, 1.0)

    # Vertical micro-creases on the lips (oriented along V)
    lip_u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    lip_v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    lip_grooves = (
        np.sin(lip_u * 2.0 * math.pi * 165.0 + noise_mid * 4.5) * 0.55
        + np.sin(lip_u * 2.0 * math.pi * 310.0 + noise_hi * 3.0) * 0.45
    ) * (0.7 + 0.3 * np.sin(lip_v * 2.0 * math.pi * 38.0))

    skin_height = (
        (0.45 * pores_macro + 0.35 * (noise_hi - 0.5) + 0.20 * (noise_mid - 0.5)) * pore_strength_map
        + 0.14 * lip_grooves * lip_mask
    )
    # Subtle smooth height modulation so macro skin isn't CG-sterile
    skin_height += (noise_low - 0.5) * 0.04 * (1.0 - lip_mask)
    skin_normal = height_to_normal(skin_height, strength=0.85, periodic=False)
    Image.fromarray((skin_normal * 255.0 + 0.5).astype(np.uint8)).save(OUT_DIR / "BisquePortrait_Skin_Normal.png")

    # 6. Enhanced Portrait Skin Albedo (2048x2048 sRGB)
    # Preserve the warm fair portrait character of BisquePortrait while breaking up flat CG uniformity
    # with subtle regional hemoglobin/melanin shifts and fine epidermal micro-mottling.
    albedo_lin = np.power(np.clip(albedo, 0.0, 1.0), 2.2)

    # Subtle regional blood-flow warmth (cheeks, nose tip, ears) and slightly cooler forehead/jaw undertone
    warm_blood = np.clip(0.55 * cheeks + 0.48 * nose_tip + 0.45 * ears + 0.28 * chin, 0.0, 1.0) * (1.0 - lip_mask)
    cool_bone = np.clip(0.45 * forehead + 0.35 * neck_torso, 0.0, 1.0) * (1.0 - lip_mask)

    albedo_lin[..., 0] *= 1.0 + 0.045 * warm_blood - 0.015 * cool_bone
    albedo_lin[..., 1] *= 1.0 - 0.025 * warm_blood + 0.005 * cool_bone
    albedo_lin[..., 2] *= 1.0 - 0.040 * warm_blood + 0.020 * cool_bone

    # Gentle epidermal melanin/capillary micro-mottling (breaks up porcelain flatness without noisy dirt)
    mottle_warm = (noise_low - 0.5) * 0.045 + (noise_mid - 0.5) * 0.030
    mottle_fine = (noise_hi - 0.5) * 0.022 + pores_macro * 0.015
    albedo_lin[..., 0] *= 1.0 + mottle_warm * 0.70 + mottle_fine * 0.85
    albedo_lin[..., 1] *= 1.0 + mottle_warm * 0.45 + mottle_fine * 0.95
    albedo_lin[..., 2] *= 1.0 + mottle_warm * 0.25 + mottle_fine * 1.05

    # Subtle richness on lips (slightly deeper crimson & micro-groove shading)
    albedo_lin[..., 0] *= 1.0 + 0.05 * lip_mask + 0.03 * lip_grooves * lip_mask
    albedo_lin[..., 1] *= 1.0 - 0.08 * lip_mask + 0.03 * lip_grooves * lip_mask
    albedo_lin[..., 2] *= 1.0 - 0.07 * lip_mask + 0.03 * lip_grooves * lip_mask

    # Gentle cavity warmth/darkening baked softly into albedo crevices (nostrils/lid crease)
    albedo_lin *= (0.90 + 0.10 * cavity_ao)[..., None]
    albedo_lin = dilate_uv_seams(albedo_lin, uv_mask, iterations=28)

    albedo_srgb = np.power(np.clip(albedo_lin, 0.0, 1.0), 1.0 / 2.2)
    Image.fromarray((albedo_srgb * 255.0 + 0.5).astype(np.uint8)).save(OUT_DIR / "BisquePortrait_Skin_Albedo.png")

    # 7. Seamlessly tileable 512x512 epidermal micro-pore detail normal
    print("[Bake] Generating tileable 512x512 epidermal micro-pore detail normal...")
    detail_img = build_tileable_pore_detail(512)
    detail_img.save(OUT_DIR / "BisquePortrait_PoreDetail_Normal.png")

    print(f"[Bake] Done! Saved 4 skin maps to {OUT_DIR}")
    print(f"  Cavity AO range:     min={cavity_ao.min():.3f}, median={np.median(cavity_ao):.3f}, max={cavity_ao.max():.3f}")
    print(f"  Roughness range:     min={roughness.min():.3f}, median={np.median(roughness):.3f}, max={roughness.max():.3f}")
    print(f"  SSS Curvature range: min={sss_mask.min():.3f}, median={np.median(sss_mask):.3f}, max={sss_mask.max():.3f}")


if __name__ == "__main__":
    main()
