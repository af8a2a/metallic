"""Measure production textureFeedbackWave A/B performance and per-wave key cardinality.

Implements the Issue #29 measurement harness on local Vulkan GPUs:
1. Generates deterministic KTX2-backed glTF fixtures (synthetic coherent/diverse
   rooms plus KTX2-converted ABeautifulGame and Sponza scenes, plus a Sky control)
   so active texture streaming demand (kTextureDemandEnabled) runs on every frame
   without wall-clock mip-fade non-determinism.
2. Runs two validation-on correctness processes (wave-off vs wave-on) verifying
   0 VUIDs, distinct target SPIR-V with/without MaximallyReconvergesKHR, active
   non-zero streaming demand, and exact byte-for-byte HDR/temporal/guide parity.
3. Runs one untimed diagnostic process (diagnosticTextureFeedbackWaveHistogram)
   exporting per-wave distinct texture key cardinality and active-lane histograms.
4. Runs >= 3 serialized validation-off ABBA rounds (A, B, B, A per round) and
   reports per-round paired shading time, exact 95% Student-t confidence
   intervals, and explicitly separated within-round and round-to-round baseline drift.

Status: `ScenePathTracePass.textureFeedbackWave` is diagnostic-only (default `false`;
not adopted for production - see `Documentation/TextureFeedbackWave.md`).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys
import time
import traceback
import uuid

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import RunComputePipelineExperiments as experiment
import RunShaderPipelineDriver as driver
import ValidatePathTraceBackendRendering as rendering

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("wave-off", "wave-on")
DIAGNOSTIC_ARM = "wave-histogram"
CASES = (
    "CoherentOpaque-KTX2",
    "ABeautifulGame-KTX2",
    "Sponza-KTX2",
    "Diverse32-KTX2",
    "Sky-Control",
)
TEXTURED_CASES = (
    "CoherentOpaque-KTX2",
    "ABeautifulGame-KTX2",
    "Sponza-KTX2",
    "Diverse32-KTX2",
)
GUIDES = (
    "albedo",
    "specularAlbedo",
    "normalRoughness",
    "motionVectors",
    "linearDepth",
    "specularHitDistance",
    "depth",
)
TARGET_MODULES = (
    "Features/PathTracing/OpenPBRRayQueryPathTrace",
    "Features/PathTracing/OpenPBRRayQueryPathTraceGuides",
)
SCOPES = ("dispatch_scope_ms", "pass_ms", "graph_ms")
POLICY = dict(
    optimization="O1",
    postprocess="none",
    backend="pipeline",
    disable_driver_optimization=False,
)
KTX2_MAGIC = bytes([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A])
VK_FORMAT_BC4_UNORM = 139
VK_FORMAT_BC5_UNORM = 141
VK_FORMAT_BC7_UNORM = 145
VK_FORMAT_BC7_SRGB = 146
SPIRV_MAGIC = 0x07230203
SPIRV_OP_EXECUTION_MODE = 16
SPIRV_EXECUTION_MODE_MAXIMALLY_RECONVERGES_KHR = 6023
HISTOGRAM_BUCKETS = 64

# Exact two-tailed 95% Student-t critical values (alpha = 0.05, p = 0.975).
_T_CRIT_95 = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    12: 2.1788128296634177,
    13: 2.1603686564610127,
    14: 2.1447866879169273,
    15: 2.131449545559323,
    16: 2.1199052992210112,
    17: 2.1098155778331806,
    18: 2.10092204024096,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    21: 2.079613844727662,
    22: 2.0738730679040147,
    23: 2.0686576104190406,
    24: 2.0638985616280205,
    25: 2.059538552753294,
    26: 2.055529438642871,
    27: 2.0518305164802833,
    28: 2.048407141795244,
    29: 2.045229642132703,
    30: 2.0422724563012373,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def t_critical_95(df: int) -> float:
    require(isinstance(df, int) and df >= 1, f"Student-t degrees of freedom must be >= 1, got {df}")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    # Cornish-Fisher expansion accurate to <1e-5 for df > 30.
    z = 1.959963984540054
    return z + (z**3 + z) / (4.0 * df) + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df * df)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def encode_bc7_mode6_block(r: int, g: int, b: int, a: int = 255) -> bytes:
    """Encode a constant-RGBA 4x4 BC7 mode-6 block (16 bytes)."""
    val = 64  # 7-bit mode-6 prefix (0b1000000)
    bit = 7
    for channel in (r, g, b, a):
        c7 = max(0, min(255, int(channel))) >> 1
        val |= c7 << bit
        bit += 7
        val |= c7 << bit
        bit += 7
    # Endpoint p-bits match LSB of red (0 or 1); keep indices 0 so all 16 texels equal endpoint 0.
    p = max(0, min(255, int(r))) & 1
    val |= (p | (p << 1)) << bit
    return val.to_bytes(16, "little")


def bc_mip_bytes(vk_format: int, width: int, height: int) -> int:
    block_bytes = 8 if vk_format == VK_FORMAT_BC4_UNORM else 16
    return ((max(width, 1) + 3) // 4) * ((max(height, 1) + 3) // 4) * block_bytes


def write_ktx2_file(path: Path, width: int, height: int, vk_format: int, color_a: tuple[int, int, int, int],
                    color_b: tuple[int, int, int, int], swizzle: str = "rgba") -> Path:
    """Write a valid uncompressed (supercompression=0) full-mip-chain 2D KTX2 texture."""
    require(width > 0 and height > 0, "Invalid KTX2 dimensions")
    require(vk_format in (VK_FORMAT_BC7_SRGB, VK_FORMAT_BC7_UNORM), "Unsupported KTX2 format")
    mip_count = max(width, height).bit_length()
    dfd_offset = 80 + mip_count * 24
    dfd_size = 28
    kv_pair = b"KTXswizzle\x00" + swizzle.encode("ascii") + b"\x00"
    kv_padded = (len(kv_pair) + 3) & ~3
    kv_offset = dfd_offset + dfd_size
    kv_size = 4 + kv_padded

    data = bytearray(kv_offset + kv_size)
    data[0:12] = KTX2_MAGIC
    struct.pack_into("<I", data, 12, vk_format)
    struct.pack_into("<I", data, 16, 1)  # typeSize
    struct.pack_into("<I", data, 20, width)
    struct.pack_into("<I", data, 24, height)
    struct.pack_into("<I", data, 28, 0)  # pixelDepth
    struct.pack_into("<I", data, 32, 0)  # layerCount
    struct.pack_into("<I", data, 36, 1)  # faceCount
    struct.pack_into("<I", data, 40, mip_count)
    struct.pack_into("<I", data, 44, 0)  # supercompressionScheme = None
    struct.pack_into("<I", data, 48, dfd_offset)
    struct.pack_into("<I", data, 52, dfd_size)
    struct.pack_into("<I", data, 56, kv_offset)
    struct.pack_into("<I", data, 60, kv_size)
    struct.pack_into("<Q", data, 64, 0)  # sgdByteOffset
    struct.pack_into("<Q", data, 72, 0)  # sgdByteLength
    struct.pack_into("<I", data, dfd_offset, dfd_size)
    struct.pack_into("<I", data, kv_offset, len(kv_pair))
    data[kv_offset + 4:kv_offset + 4 + len(kv_pair)] = kv_pair

    block_a = encode_bc7_mode6_block(*color_a)
    block_b = encode_bc7_mode6_block(*color_b)
    for mip in range(mip_count):
        mw = max(width >> mip, 1)
        mh = max(height >> mip, 1)
        bx_count = (mw + 3) // 4
        by_count = (mh + 3) // 4
        # Alternating 4x4 block checker keeps texture content spatially distinct without expensive encoding.
        row_even = (block_a + block_b) * ((bx_count + 1) // 2)
        row_odd = (block_b + block_a) * ((bx_count + 1) // 2)
        row_even = row_even[:bx_count * 16]
        row_odd = row_odd[:bx_count * 16]
        payload = bytearray()
        for by in range(by_count):
            payload.extend(row_even if (by & 1) == 0 else row_odd)
        expected = bc_mip_bytes(vk_format, mw, mh)
        require(len(payload) == expected, "KTX2 mip byte length mismatch")
        level_offset = len(data)
        struct.pack_into("<QQQ", data, 80 + mip * 24, level_offset, expected, expected)
        data.extend(payload)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _deterministic_palette(seed: int, usage: str) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    h = ((seed * 2654435761) ^ 0x9E3779B9) & 0xFFFFFFFF
    if usage == "normal":
        rx = 112 + (h & 31)
        gy = 112 + ((h >> 5) & 31)
        return (rx, gy, 248, 255), (256 - rx, 256 - gy, 246, 255)
    if usage == "orm":
        rough = 96 + (h & 127)
        metal = 16 + ((h >> 8) & 63)
        return (230, rough, metal, 255), (210, min(245, rough + 20), metal, 255)
    r = 48 + (h & 191)
    g = 48 + ((h >> 8) & 191)
    b = 48 + ((h >> 16) & 191)
    return (r, g, b, 255), (max(24, r - 32), max(24, g - 32), max(24, b - 32), 255)


def build_synthetic_ktx2_room(folder: Path, material_count: int, grid_subdiv: int, tex_size: int = 256) -> Path:
    """Build an opaque textured glTF room with `material_count` materials and 3 KTX2 maps each."""
    folder.mkdir(parents=True, exist_ok=True)
    data = bytearray()
    views, accessors, primitives = [], [], []

    def add_accessor(values, kind, components):
        offset = len(data)
        fmt = "<" + "f" * components
        for value in values:
            data.extend(struct.pack(fmt, *value))
        views.append(dict(buffer=0, byteOffset=offset, byteLength=len(data) - offset))
        item = dict(bufferView=len(views) - 1, componentType=5126, count=len(values), type=kind)
        if kind == "VEC3":
            item.update(
                min=[min(v[c] for v in values) for c in range(3)],
                max=[max(v[c] for v in values) for c in range(3)],
            )
        accessors.append(item)
        return len(accessors) - 1

    # Group geometry per material so glTF has compact draw primitives.
    by_material: dict[int, tuple[list, list, list]] = {m: ([], [], []) for m in range(material_count)}

    def add_quad(a, b, c, d, normal, material):
        pos, nrm, uv = by_material[material]
        pos.extend([a, b, c, a, c, d])
        nrm.extend([normal] * 6)
        uv.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    def lerp3(p0, p1, t):
        return (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, p0[2] + (p1[2] - p0[2]) * t)

    def add_subdivided_quad(a, b, c, d, normal, mat_base, subdiv):
        if subdiv <= 1:
            add_quad(a, b, c, d, normal, mat_base % material_count)
            return
        for iy in range(subdiv):
            v0, v1 = iy / subdiv, (iy + 1) / subdiv
            left0, right0 = lerp3(a, d, v0), lerp3(b, c, v0)
            left1, right1 = lerp3(a, d, v1), lerp3(b, c, v1)
            for ix in range(subdiv):
                u0, u1 = ix / subdiv, (ix + 1) / subdiv
                q00 = lerp3(left0, right0, u0)
                q10 = lerp3(left0, right0, u1)
                q11 = lerp3(left1, right1, u1)
                q01 = lerp3(left1, right1, u0)
                mat = (mat_base + iy * subdiv + ix) % material_count
                add_quad(q00, q10, q11, q01, normal, mat)

    # 5-wall room (open +Z so Sky-Control can look into the environment sky cleanly).
    add_subdivided_quad((-2.0, -1.0, -2.0), (2.0, -1.0, -2.0), (2.0, 2.0, -2.0), (-2.0, 2.0, -2.0), (0.0, 0.0, 1.0), 0, grid_subdiv)
    add_subdivided_quad((-2.0, -1.0, 2.0), (2.0, -1.0, 2.0), (2.0, -1.0, -2.0), (-2.0, -1.0, -2.0), (0.0, 1.0, 0.0), 3, grid_subdiv)
    add_subdivided_quad((-2.0, 2.0, -2.0), (2.0, 2.0, -2.0), (2.0, 2.0, 2.0), (-2.0, 2.0, 2.0), (0.0, -1.0, 0.0), 7, grid_subdiv)
    add_subdivided_quad((-2.0, -1.0, -2.0), (-2.0, 2.0, -2.0), (-2.0, 2.0, 2.0), (-2.0, -1.0, 2.0), (1.0, 0.0, 0.0), 11, grid_subdiv)
    add_subdivided_quad((2.0, -1.0, 2.0), (2.0, 2.0, 2.0), (2.0, 2.0, -2.0), (2.0, -1.0, -2.0), (-1.0, 0.0, 0.0), 15, grid_subdiv)

    # Center box (uses material 1 in coherent mode, tiled across materials in diverse mode).
    x, y, z = -0.7, -1.0, -0.2
    X, Y, Z = 0.7, 0.8, 0.8
    box_base = 1 if material_count == 2 else 19
    box_subdiv = 1 if grid_subdiv <= 1 else max(4, grid_subdiv // 2)
    add_subdivided_quad((x, y, Z), (X, y, Z), (X, Y, Z), (x, Y, Z), (0.0, 0.0, 1.0), box_base, box_subdiv)
    add_subdivided_quad((X, y, z), (x, y, z), (x, Y, z), (X, Y, z), (0.0, 0.0, -1.0), box_base + 1, box_subdiv)
    add_subdivided_quad((X, y, Z), (X, y, z), (X, Y, z), (X, Y, Z), (1.0, 0.0, 0.0), box_base + 2, box_subdiv)
    add_subdivided_quad((x, y, z), (x, y, Z), (x, Y, Z), (x, Y, z), (-1.0, 0.0, 0.0), box_base + 3, box_subdiv)
    add_subdivided_quad((x, Y, Z), (X, Y, Z), (X, Y, z), (x, Y, z), (0.0, 1.0, 0.0), box_base + 4, box_subdiv)

    images, textures, materials = [], [], []
    for m in range(material_count):
        base_name = f"mat_{m:03d}_base.ktx2"
        orm_name = f"mat_{m:03d}_orm.ktx2"
        nrm_name = f"mat_{m:03d}_normal.ktx2"
        c0, c1 = _deterministic_palette(m * 3 + 1, "baseColor")
        o0, o1 = _deterministic_palette(m * 3 + 2, "orm")
        n0, n1 = _deterministic_palette(m * 3 + 3, "normal")
        write_ktx2_file(folder / base_name, tex_size, tex_size, VK_FORMAT_BC7_SRGB, c0, c1)
        write_ktx2_file(folder / orm_name, tex_size, tex_size, VK_FORMAT_BC7_UNORM, o0, o1)
        write_ktx2_file(folder / nrm_name, tex_size, tex_size, VK_FORMAT_BC7_UNORM, n0, n1)
        i_base = len(images)
        images.append(dict(uri=base_name, mimeType="image/ktx2"))
        images.append(dict(uri=orm_name, mimeType="image/ktx2"))
        images.append(dict(uri=nrm_name, mimeType="image/ktx2"))
        textures.append(dict(source=i_base))
        textures.append(dict(source=i_base + 1))
        textures.append(dict(source=i_base + 2))
        materials.append(dict(
            name=f"OpaqueMat_{m:03d}",
            doubleSided=True,
            alphaMode="OPAQUE",
            pbrMetallicRoughness=dict(
                baseColorTexture=dict(index=i_base),
                metallicRoughnessTexture=dict(index=i_base + 1),
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                metallicFactor=0.25,
                roughnessFactor=0.85,
            ),
            normalTexture=dict(index=i_base + 2, scale=0.8),
        ))
        pos, nrm, uv = by_material[m]
        if pos:
            primitives.append(dict(
                attributes=dict(
                    POSITION=add_accessor(pos, "VEC3", 3),
                    NORMAL=add_accessor(nrm, "VEC3", 3),
                    TEXCOORD_0=add_accessor(uv, "VEC2", 2),
                ),
                material=m,
            ))

    (folder / "Scene.bin").write_bytes(data)
    model = dict(
        asset=dict(version="2.0"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0)],
        meshes=[dict(primitives=primitives)],
        materials=materials,
        images=images,
        textures=textures,
        bufferViews=views,
        accessors=accessors,
        buffers=[dict(uri="Scene.bin", byteLength=len(data))],
    )
    scene_path = folder / "Scene.gltf"
    experiment.save(scene_path, model)
    return scene_path


def convert_gltf_to_ktx2_fixture(source_gltf: Path, dest_dir: Path, tex_size: int = 256) -> Path:
    """Copy a repo glTF's geometry buffers and replace all texture images with deterministic KTX2 files."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    model = experiment.read(source_gltf)
    for buf in model.get("buffers", []):
        uri = buf.get("uri", "")
        if uri and not uri.startswith("data:"):
            src = (source_gltf.parent / uri).resolve(strict=True)
            dst = dest_dir / Path(uri).name
            shutil.copyfile(src, dst)
            buf["uri"] = dst.name

    textures = model.get("textures", [])
    images = model.get("images", [])
    usage_by_image: dict[int, str] = {}

    def mark_tex(tex_info, usage: str):
        if not isinstance(tex_info, dict) or "index" not in tex_info:
            return
        t_idx = tex_info["index"]
        if 0 <= t_idx < len(textures):
            img_idx = textures[t_idx].get("source")
            if img_idx is not None and img_idx not in usage_by_image:
                usage_by_image[img_idx] = usage

    for mat in model.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        mark_tex(pbr.get("baseColorTexture"), "baseColor")
        mark_tex(mat.get("emissiveTexture"), "baseColor")
        mark_tex(pbr.get("metallicRoughnessTexture"), "orm")
        mark_tex(mat.get("occlusionTexture"), "orm")
        mark_tex(mat.get("normalTexture"), "normal")

    new_images = []
    for idx in range(len(images)):
        usage = usage_by_image.get(idx, "baseColor")
        vk_format = VK_FORMAT_BC7_SRGB if usage == "baseColor" else VK_FORMAT_BC7_UNORM
        c0, c1 = _deterministic_palette(idx + 17, usage)
        name = f"img_{idx:03d}.ktx2"
        write_ktx2_file(dest_dir / name, tex_size, tex_size, vk_format, c0, c1)
        new_images.append(dict(uri=name, mimeType="image/ktx2"))
    model["images"] = new_images
    dest_gltf = dest_dir / "Scene.gltf"
    experiment.save(dest_gltf, model)
    return dest_gltf


def path_trace_node(graph: dict) -> dict:
    nodes = [node for node in graph["nodes"] if node["type"] == "ScenePathTracePass"]
    require(len(nodes) == 1 and len(graph["nodes"]) == 1 and not graph.get("edges"),
            "Require a single ScenePathTracePass without postprocessing")
    require(nodes[0]["name"] == "PathTrace", "Unexpected path-trace node name")
    return nodes[0]


def make_graph(name: str, scene_path: Path, camera: dict, *, texture_feedback_wave: bool,
               diagnostic_histogram: bool, tex_size: int = 256) -> dict:
    props = dict(
        path=str(scene_path),
        camera=copy.deepcopy(camera),
        samples=2,
        maxDepth=12,
        bsdf="openpbr",
        cacheMode="off",
        accumulate=False,
        outputLinear=True,
        exportDenoiserGuides=True,
        inlineComputeRoot=True,
        trustedSceneParameters=True,
        textureFeedbackWave=bool(texture_feedback_wave),
        materialTextureMaxDimension=tex_size,
        materialTextureRefineDimension=tex_size,
        materialTextureBudgetMiB=2048,
    )
    if diagnostic_histogram:
        props["diagnosticTextureFeedbackWaveHistogram"] = True
    return dict(
        version=1,
        name=name,
        nodes=[dict(id=1, name="PathTrace", type="ScenePathTracePass", properties=props)],
        edges=[],
        outputs=["PathTrace.color"] + [f"PathTrace.{g}" for g in GUIDES],
    )


def prepare_workload(output: Path, *, width: int = 512, warmup_frames: int = 16,
                     timing_frames: int = 32, tex_size: int = 256) -> tuple[dict, dict]:
    """Create deterministic KTX2 fixtures and Cases.json workloads for A, B, and diagnostic histogram."""
    require(width > 0 and warmup_frames > 0 and timing_frames > 0, "Invalid resolution or timing window")
    fixtures_dir = output / "fixtures"
    coherent_scene = build_synthetic_ktx2_room(fixtures_dir / "CoherentOpaque", material_count=2, grid_subdiv=1, tex_size=tex_size)
    diverse_scene = build_synthetic_ktx2_room(fixtures_dir / "Diverse32", material_count=32, grid_subdiv=16, tex_size=tex_size)
    abg_src = (ROOT / "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf").resolve(strict=True)
    sponza_src = (ROOT / "Asset/Sponza/glTF/Sponza.gltf").resolve(strict=True)
    abg_scene = convert_gltf_to_ktx2_fixture(abg_src, fixtures_dir / "ABeautifulGame", tex_size=tex_size)
    sponza_scene = convert_gltf_to_ktx2_fixture(sponza_src, fixtures_dir / "Sponza", tex_size=tex_size)
    env_path = (ROOT / "Asset/ABeautifulGame/environment.hdr").resolve(strict=True)

    first_capture = warmup_frames + timing_frames
    frame_count = first_capture + 8
    move_frame = first_capture + 3

    case_defs = [
        (
            "CoherentOpaque-KTX2",
            coherent_scene,
            dict(eye=[0.0, 0.3, 4.5], center=[0.0, 0.3, 0.0], up=[0.0, 1.0, 0.0],
                 fovDegrees=55.0, projection="perspective", znear=0.001, zfar=100.0),
            [0.18, 0.0, 0.0],
            [0.02, 0.0, 0.0],
        ),
        (
            "ABeautifulGame-KTX2",
            abg_scene,
            dict(eye=[0.0, 0.42, 1.15], center=[0.0, 0.075, 0.0], up=[0.0, 1.0, 0.0],
                 fovDegrees=45.0, projection="perspective", znear=0.001, zfar=10000.0),
            [0.06, 0.0, 0.0],
            [0.01, 0.0, 0.0],
        ),
        (
            "Sponza-KTX2",
            sponza_scene,
            dict(eye=[8.7, 1.65, 0.15], center=[-8.0, 1.3, -0.3], up=[0.0, 1.0, 0.0],
                 fovDegrees=60.0, projection="perspective", znear=0.05, zfar=100.0),
            [0.0, 0.0, 0.25],
            [0.0, 0.0, 0.04],
        ),
        (
            "Diverse32-KTX2",
            diverse_scene,
            dict(eye=[0.0, 0.3, 4.5], center=[0.0, 0.3, 0.0], up=[0.0, 1.0, 0.0],
                 fovDegrees=55.0, projection="perspective", znear=0.001, zfar=100.0),
            [0.18, 0.0, 0.0],
            [0.02, 0.0, 0.0],
        ),
        (
            "Sky-Control",
            coherent_scene,
            dict(eye=[0.0, 0.3, 4.5], center=[0.0, 0.3, 8.0], up=[0.0, 1.0, 0.0],
                 fovDegrees=55.0, projection="perspective", znear=0.001, zfar=100.0),
            [0.18, 0.0, 0.0],
            [0.02, 0.0, 0.0],
        ),
    ]

    def build_arm_config(arm_name: str, *, wave: bool, histogram: bool) -> dict:
        arm_dir = output / "workloads" / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        cfg = dict(
            version=2,
            frames=frame_count,
            warmupFrames=warmup_frames,
            timingFrames=timing_frames,
            cases=[],
        )
        for case_id, scene_path, camera, move_delta, guide_delta in case_defs:
            graph = make_graph(case_id, scene_path, camera, texture_feedback_wave=wave,
                               diagnostic_histogram=histogram, tex_size=tex_size)
            graph_path = arm_dir / f"{case_id}.json"
            experiment.save(graph_path, graph)
            moved = copy.deepcopy(camera)
            for axis in range(3):
                moved["eye"][axis] += move_delta[axis]
            spec = dict(
                id=case_id,
                graph=str(graph_path),
                scene=None,
                output="PathTrace.color",
                width=width,
                height=width,
                frameCount=frame_count,
                useRenderView=False,
                requireEnvironment=True,
                environment=dict(path=str(env_path), intensity=1.0, rotationDegrees=25.0),
                requiredTiming=["PathTrace", "Path trace shading"],
                captureFrames=list(range(first_capture, frame_count)),
                cameraFrames=[dict(frame=move_frame, node="PathTrace", camera=moved)],
                captureOutputs=[f"PathTrace.{g}" for g in GUIDES],
                guideCameraStep=dict(node="PathTrace", delta=guide_delta),
            )
            if histogram:
                spec["captureTextureFeedbackWaveHistogram"] = True
            cfg["cases"].append(spec)
        cases_path = arm_dir / "Cases.json"
        experiment.save(cases_path, cfg)
        return dict(file=str(cases_path), configuration=cfg)

    workloads = {
        ARMS[0]: build_arm_config(ARMS[0], wave=False, histogram=False),
        ARMS[1]: build_arm_config(ARMS[1], wave=True, histogram=False),
        DIAGNOSTIC_ARM: build_arm_config(DIAGNOSTIC_ARM, wave=True, histogram=True),
    }
    canonical = copy.deepcopy(workloads[ARMS[0]]["configuration"])
    experiment.save(output / "Cases.json", canonical)
    return canonical, workloads


def schedule(rounds: int = 3) -> list[dict]:
    """Return the exact serialized schedule: 2 correctness + 1 diagnostic + R ABBA rounds."""
    require(isinstance(rounds, int) and rounds >= 3, "AC3 requires at least 3 ABBA rounds")
    rows = [
        dict(phase="correctness", round=0, slot=0, arm=ARMS[0], validation=True, label=f"correctness-{ARMS[0]}"),
        dict(phase="correctness", round=0, slot=1, arm=ARMS[1], validation=True, label=f"correctness-{ARMS[1]}"),
        dict(phase="diagnostic", round=0, slot=0, arm=DIAGNOSTIC_ARM, validation=False, label=f"diagnostic-{DIAGNOSTIC_ARM}"),
    ]
    abba_arms = (ARMS[0], ARMS[1], ARMS[1], ARMS[0])
    for r in range(rounds):
        for slot, arm in enumerate(abba_arms):
            rows.append(dict(
                phase="timing",
                round=r,
                slot=slot,
                arm=arm,
                validation=False,
                label=f"round-{r:02d}-slot{slot}-{arm}",
            ))
    return rows


def spirv_has_execution_mode(spirv_bytes: bytes, execution_mode: int) -> bool:
    """Scan a SPIR-V word stream for OpExecutionMode with the given execution mode ID."""
    require(len(spirv_bytes) >= 20 and (len(spirv_bytes) % 4) == 0, "Invalid SPIR-V byte length")
    word_count_total = len(spirv_bytes) // 4
    words = struct.unpack(f"<{word_count_total}I", spirv_bytes)
    require(words[0] == SPIRV_MAGIC, "Invalid SPIR-V magic number")
    offset = 5
    while offset < word_count_total:
        inst = words[offset]
        wc = inst >> 16
        op = inst & 0xFFFF
        require(wc >= 1 and offset + wc <= word_count_total, "Truncated SPIR-V instruction")
        if op == SPIRV_OP_EXECUTION_MODE and wc >= 3 and words[offset + 2] == execution_mode:
            return True
        offset += wc
    return False


def runtime_identity(directory: Path, arm_configuration: dict, arm: str, validation: bool) -> dict:
    """Validate process logs and per-case PSO recipes, including MaximallyReconvergesKHR SPIR-V check."""
    text = "\n".join(
        (directory / f"{stream}.log").read_text(encoding="utf-8", errors="replace")
        for stream in ("stdout", "stderr")
    ).lower()
    for marker in ("initial material compilation failed", "displaying the error material",
                   "validation error", "vuid-", "[shaderartifactoverride]"):
        require(marker not in text, f"Runtime fallback, override, or validation error ({marker}) in {directory}")

    expect_reconverge = arm in (ARMS[1], DIAGNOSTIC_ARM)
    devices, targets, ordinary = [], {}, {}
    for case in arm_configuration["cases"]:
        case_id = case["id"]
        manifests = sorted((directory / "recipes" / case_id).glob("*.recipe.json"))
        require(manifests, f"Missing per-case recipes for {case_id} in {directory}")
        target_rows, other_rows = [], []
        for path in manifests:
            recipe = experiment.read(path)
            dev = recipe["source_device"]
            require(dev.get("validation_enabled") is validation, "Recipe validation policy changed")
            norm_dev = copy.deepcopy(dev)
            norm_dev.pop("validation_enabled", None)
            if norm_dev not in devices:
                devices.append(norm_dev)
            stages = []
            for stage_name, stage in recipe["shaders"].items():
                if not stage.get("spirv_file"):
                    continue
                blob_path = (path.parent / stage["spirv_file"]).resolve(strict=True)
                require(blob_path.parent == path.parent.resolve(), "SPIR-V escaped recipe directory")
                blob = rendering.blob_identity(blob_path)
                require(blob["bytes"] == stage["spirv_bytes"] and blob["fnv1a64"] == stage["input_spirv_hash"],
                        "Recipe SPIR-V hash/size mismatch")
                has_reconverge = spirv_has_execution_mode(
                    blob_path.read_bytes(), SPIRV_EXECUTION_MODE_MAXIMALLY_RECONVERGES_KHR
                )
                stages.append(dict(
                    stage=stage_name,
                    module=stage["module_name"],
                    entry=stage["source_entry_point"],
                    device_entry=stage["entry_point"],
                    specialization=stage.get("specialization_constants", []),
                    maximally_reconverges_khr=has_reconverge,
                    **blob,
                ))
            row = dict(pipeline_type=recipe["pipeline_type"], state=recipe["state"],
                       shaders=stages, pso_hash=recipe["expected_pso_hash"])
            is_target = any(s["module"] in TARGET_MODULES for s in stages)
            if is_target:
                state = recipe["state"]
                require(
                    recipe["pipeline_type"] == "compute" and len(stages) == 1 and stages[0]["stage"] == "compute"
                    and state["bindless_user_push_data_size"] == 24 and state["uses_bindless_heap"]
                    and not state["indirect_bindable"] and state["compute_backend"] == 0
                    and not state["disable_optimization"],
                    f"Unexpected target pipeline state for {case_id}",
                )
                require(
                    stages[0]["maximally_reconverges_khr"] is expect_reconverge,
                    f"{case_id} ({arm}): MaximallyReconvergesKHR expected {expect_reconverge}, got {stages[0]['maximally_reconverges_khr']}",
                )
                if row not in target_rows:
                    target_rows.append(row)
            elif row not in other_rows:
                other_rows.append(row)
        require(len(target_rows) == 1, f"Need exactly one target PSO for {case_id}, got {len(target_rows)}")
        targets[case_id] = target_rows[0]
        ordinary[case_id] = sorted(other_rows, key=lambda r: json.dumps(r, sort_keys=True))
    require(len(devices) == 1, "Device/driver changed within one process")
    return dict(device=devices[0], targets=targets, ordinary=ordinary)


def validate_target_spirv_pair(targets_by_arm: dict) -> None:
    if not all(arm in targets_by_arm for arm in ARMS):
        return
    for case_id in CASES:
        a = targets_by_arm[ARMS[0]][case_id]
        b = targets_by_arm[ARMS[1]][case_id]
        require(a["shaders"][0]["sha256"] != b["shaders"][0]["sha256"],
                f"{case_id}: wave-off and wave-on produced identical target SPIR-V")
        require(a["shaders"][0]["maximally_reconverges_khr"] is False and
                b["shaders"][0]["maximally_reconverges_khr"] is True,
                f"{case_id}: MaximallyReconvergesKHR contract violated between arms")


def verify_active_streaming_demand(raw_report: dict) -> dict:
    """Verify active non-zero KTX2 streaming demand on all textured cases and zero hits on Sky-Control."""
    summary = {}
    for case in raw_report["cases"]:
        cid = case["id"]
        ts = case.get("textureStreaming")
        require(isinstance(ts, dict), f"{cid}: missing textureStreaming telemetry in MaterialBaseline.json")
        require(ts.get("streamingEnabled") is True, f"{cid}: texture streaming was not enabled")
        require(ts.get("ktxImageCount", 0) > 0, f"{cid}: no KTX2 images loaded")
        require(ts.get("feedbackFrames", 0) > 0, f"{cid}: no texture feedback frames consumed")
        if cid in TEXTURED_CASES:
            require(ts.get("feedbackTotalHits", 0) > 0,
                    f"{cid}: expected active non-zero texture demand hits, got 0")
        else:
            require(ts.get("feedbackTotalHits", 0) == 0,
                    f"{cid}: Sky-Control expected 0 texture demand hits, got {ts.get('feedbackTotalHits')}")
        summary[cid] = ts
    return summary


def compare_readbacks_exact(baseline_dir: Path, candidate_dir: Path, baseline_report: dict,
                            candidate_report: dict) -> list[dict]:
    """Verify byte-for-byte identical HDR, temporal, and denoiser-guide captures across all cases."""
    require([c["id"] for c in baseline_report["cases"]] == list(CASES), "Baseline cases mismatch")
    require([c["id"] for c in candidate_report["cases"]] == list(CASES), "Candidate cases mismatch")
    rows = []
    for base_case, cand_case in zip(baseline_report["cases"], candidate_report["cases"]):
        cid = base_case["id"]
        require(base_case.get("validHDR") is True and base_case.get("nonfiniteComponents") == 0,
                f"{cid}: invalid baseline HDR")
        require(cand_case.get("validHDR") is True and cand_case.get("nonfiniteComponents") == 0,
                f"{cid}: invalid candidate HDR")
        base_files = [("final_hdr", base_case["image"])] + [
            (f"{cap['output']}@{cap['frame']}", cap["file"]) for cap in base_case.get("captures", [])
        ]
        cand_files = [("final_hdr", cand_case["image"])] + [
            (f"{cap['output']}@{cap['frame']}", cap["file"]) for cap in cand_case.get("captures", [])
        ]
        require([tag for tag, _ in base_files] == [tag for tag, _ in cand_files],
                f"{cid}: capture file list mismatch between arms")
        total_bytes = 0
        mismatches = []
        for (tag, bname), (_, cname) in zip(base_files, cand_files):
            b_bytes = (baseline_dir / bname).read_bytes()
            c_bytes = (candidate_dir / cname).read_bytes()
            total_bytes += len(b_bytes)
            if b_bytes != c_bytes:
                mismatches.append(dict(
                    tag=tag,
                    baseline_bytes=len(b_bytes),
                    candidate_bytes=len(c_bytes),
                    baseline_sha256=sha256_bytes(b_bytes),
                    candidate_sha256=sha256_bytes(c_bytes),
                ))
        rows.append(dict(
            id=cid,
            files_compared=len(base_files),
            bytes_compared=total_bytes,
            byte_identical=len(mismatches) == 0,
            mismatches=mismatches,
        ))
        require(len(mismatches) == 0, f"{cid}: byte mismatch on readbacks: {mismatches[:2]}")
    return rows


def extract_timings(raw_report: dict, arm_configuration: dict) -> dict:
    """Extract per-case GPU timing medians/means for dispatch_scope_ms, pass_ms, and graph_ms."""
    expected_timing_frames = arm_configuration["timingFrames"]
    result = {}
    for case in raw_report["cases"]:
        cid = case["id"]
        frames = case.get("frames", [])
        require(len(frames) == expected_timing_frames,
                f"{cid}: expected {expected_timing_frames} timed frames, got {len(frames)}")
        graph_vals, pass_vals, scope_vals = [], [], []
        for frame in frames:
            require(frame.get("warmup") is False, f"{cid}: warmup frame entered timed rows")
            g = frame.get("graphMs")
            require(isinstance(g, (int, float)) and math.isfinite(g) and g > 0.0, f"{cid}: invalid graphMs")
            graph_vals.append(float(g))
            nodes = [n for n in frame.get("nodes", []) if n.get("name") == "PathTrace"]
            require(len(nodes) == 1, f"{cid}: missing PathTrace node timing")
            p = nodes[0].get("gpuMs")
            require(isinstance(p, (int, float)) and math.isfinite(p) and p > 0.0, f"{cid}: invalid PathTrace gpuMs")
            pass_vals.append(float(p))
            sections = [s for s in nodes[0].get("sections", []) if s.get("name") == "Path trace shading"]
            require(len(sections) == 1, f"{cid}: missing 'Path trace shading' section timing")
            s = sections[0].get("gpuMs")
            require(isinstance(s, (int, float)) and math.isfinite(s) and s > 0.0, f"{cid}: invalid shading gpuMs")
            scope_vals.append(float(s))

        def stats_dict(vals: list[float]) -> dict:
            sv = sorted(vals)
            n = len(sv)
            return dict(
                count=n,
                median=statistics.median(sv),
                mean=statistics.fmean(sv),
                min=sv[0],
                max=sv[-1],
                p10=sv[max(0, int(0.10 * (n - 1)))],
                p90=sv[min(n - 1, int(0.90 * (n - 1)))],
            )

        result[cid] = dict(
            dispatch_scope_ms=stats_dict(scope_vals),
            pass_ms=stats_dict(pass_vals),
            graph_ms=stats_dict(graph_vals),
        )
    return result


def _histogram_percentile(buckets: list[int], total: int, q: float) -> int:
    if total <= 0:
        return 0
    target = math.ceil(q * total)
    acc = 0
    for idx, count in enumerate(buckets):
        acc += count
        if acc >= target:
            return idx + 1
    return len(buckets)


def summarize_wave_histogram(raw_diag_report: dict) -> dict:
    """Validate and summarize per-wave distinct texture key and active-lane cardinality distributions."""
    require(raw_diag_report.get("diagnostic") is True and raw_diag_report.get("performanceEligible") is False,
            "Histogram report must be marked diagnostic and performanceEligible=false")
    cases_out = {}
    for case in raw_diag_report["cases"]:
        cid = case["id"]
        h = case.get("textureFeedbackWaveHistogram")
        require(isinstance(h, dict) and h.get("enabled") is True and h.get("capturedFrames", 0) > 0,
                f"{cid}: missing or disabled textureFeedbackWaveHistogram")
        wave_calls = int(h["waveCalls"])
        lane_calls = int(h["laneCalls"])
        wave_iters = int(h["waveIterations"])
        subgroup = int(h["subgroupSize"])
        key_buckets = [int(x) for x in h["distinctKeyWaves"]]
        lane_buckets = [int(x) for x in h["activeLaneWaves"]]
        require(len(key_buckets) == HISTOGRAM_BUCKETS and len(lane_buckets) == HISTOGRAM_BUCKETS,
                f"{cid}: expected {HISTOGRAM_BUCKETS} histogram buckets")
        require(sum(key_buckets) == wave_calls, f"{cid}: sum(distinctKeyWaves) != waveCalls")
        require(sum(lane_buckets) == wave_calls, f"{cid}: sum(activeLaneWaves) != waveCalls")
        weighted_keys = sum((i + 1) * c for i, c in enumerate(key_buckets))
        weighted_lanes = sum((i + 1) * c for i, c in enumerate(lane_buckets))
        require(weighted_keys <= wave_iters, f"{cid}: weighted key buckets exceed waveIterations")
        require(weighted_lanes <= lane_calls, f"{cid}: weighted lane buckets exceed laneCalls")
        if subgroup <= HISTOGRAM_BUCKETS:
            require(weighted_keys == wave_iters, f"{cid}: exact weighted key sum mismatch")
            require(weighted_lanes == lane_calls, f"{cid}: exact weighted lane sum mismatch")

        ts = case.get("textureStreaming", {})
        if cid in TEXTURED_CASES:
            require(wave_calls > 0 and lane_calls > 0 and wave_iters > 0,
                    f"{cid}: expected non-zero waveCalls in textured scene")
            require(subgroup > 0, f"{cid}: subgroupSize must be > 0 when waves ran")
        else:
            require(wave_calls == 0 and lane_calls == 0 and wave_iters == 0,
                    f"{cid}: Sky-Control expected 0 waveCalls")

        def share_pred(pred) -> float:
            if wave_calls == 0:
                return 0.0
            return sum(c for i, c in enumerate(key_buckets) if pred(i + 1)) / wave_calls

        nonzero_keys = [
            dict(k=i + 1, waves=c, fraction=c / wave_calls)
            for i, c in enumerate(key_buckets) if c > 0
        ]
        nonzero_lanes = [
            dict(active_lanes=i + 1, waves=c, fraction=c / wave_calls)
            for i, c in enumerate(lane_buckets) if c > 0
        ]
        cases_out[cid] = dict(
            subgroup_size=subgroup,
            captured_frames=int(h["capturedFrames"]),
            wave_calls=wave_calls,
            lane_calls=lane_calls,
            wave_iterations=wave_iters,
            feedback_total_hits=int(ts.get("feedbackTotalHits", 0)),
            lane_calls_equals_feedback_hits=(lane_calls == int(ts.get("feedbackTotalHits", 0))),
            mean_distinct_keys=(wave_iters / wave_calls) if wave_calls > 0 else 0.0,
            mean_active_lanes=(lane_calls / wave_calls) if wave_calls > 0 else 0.0,
            atomic_reduction_ratio=(lane_calls / wave_iters) if wave_iters > 0 else 0.0,
            p50_distinct_keys=_histogram_percentile(key_buckets, wave_calls, 0.50),
            p90_distinct_keys=_histogram_percentile(key_buckets, wave_calls, 0.90),
            p95_distinct_keys=_histogram_percentile(key_buckets, wave_calls, 0.95),
            p99_distinct_keys=_histogram_percentile(key_buckets, wave_calls, 0.99),
            max_distinct_keys=max((i + 1 for i, c in enumerate(key_buckets) if c > 0), default=0),
            share_k_eq_1=share_pred(lambda k: k == 1),
            share_k_le_2=share_pred(lambda k: k <= 2),
            share_k_le_4=share_pred(lambda k: k <= 4),
            share_k_ge_8=share_pred(lambda k: k >= 8),
            share_k_ge_16=share_pred(lambda k: k >= 16),
            distinct_key_distribution=nonzero_keys,
            active_lane_distribution=nonzero_lanes,
        )
    return cases_out


def summarize_abba(timing_runs: list[dict], rounds: int) -> dict:
    """Compute per-round ABBA paired ratios, exact 95% Student-t CIs, and isolated baseline drift."""
    require(rounds >= 3, "AC3 requires >= 3 ABBA rounds")
    require(len(timing_runs) == rounds * 4, f"Expected {rounds * 4} ABBA timing runs, got {len(timing_runs)}")
    t_crit = t_critical_95(rounds - 1)
    by_case = {}
    for cid in CASES:
        by_case[cid] = {}
        for scope in SCOPES:
            round_rows = []
            a_all, b_all = [], []
            within_a_drifts, within_b_drifts = [], []
            for r in range(rounds):
                slot_runs = [
                    next(run for run in timing_runs if run["round"] == r and run["slot"] == s)
                    for s in range(4)
                ]
                require(
                    [run["arm"] for run in slot_runs] == [ARMS[0], ARMS[1], ARMS[1], ARMS[0]],
                    f"Round {r} does not follow ABBA order",
                )
                a1, b1, b2, a2 = [run["timings"][cid][scope]["median"] for run in slot_runs]
                a_mean = 0.5 * (a1 + a2)
                b_mean = 0.5 * (b1 + b2)
                ratio = b_mean / a_mean
                diff_ms = b_mean - a_mean
                pct = 100.0 * (ratio - 1.0)
                a_drift_pct = 100.0 * (a2 / a1 - 1.0)
                b_drift_pct = 100.0 * (b2 / b1 - 1.0)
                a_all.extend([a1, a2])
                b_all.extend([b1, b2])
                within_a_drifts.append(a_drift_pct)
                within_b_drifts.append(b_drift_pct)
                round_rows.append(dict(
                    round=r,
                    a1_ms=a1,
                    b1_ms=b1,
                    b2_ms=b2,
                    a2_ms=a2,
                    a_mean_ms=a_mean,
                    b_mean_ms=b_mean,
                    diff_ms=diff_ms,
                    ratio=ratio,
                    pct_change=pct,
                    within_round_a_drift_pct=a_drift_pct,
                    within_round_b_drift_pct=b_drift_pct,
                ))

            diffs = [row["diff_ms"] for row in round_rows]
            log_ratios = [math.log(row["ratio"]) for row in round_rows]
            mean_diff = statistics.fmean(diffs)
            sd_diff = statistics.stdev(diffs)
            se_diff = sd_diff / math.sqrt(rounds)
            ci_diff = [mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff]

            mean_log = statistics.fmean(log_ratios)
            sd_log = statistics.stdev(log_ratios)
            se_log = sd_log / math.sqrt(rounds)
            geomean_ratio = math.exp(mean_log)
            pct_change = 100.0 * (geomean_ratio - 1.0)
            ci_pct = [
                100.0 * (math.exp(mean_log - t_crit * se_log) - 1.0),
                100.0 * (math.exp(mean_log + t_crit * se_log) - 1.0),
            ]

            a_round_means = [row["a_mean_ms"] for row in round_rows]
            round_to_round_a_drift = [100.0 * (v / a_round_means[0] - 1.0) for v in a_round_means]
            baseline_drift = dict(
                within_round_a_drift_pct=within_a_drifts,
                within_round_a_mean_abs_pct=statistics.fmean(abs(x) for x in within_a_drifts),
                within_round_a_max_abs_pct=max(abs(x) for x in within_a_drifts),
                within_round_b_drift_pct=within_b_drifts,
                within_round_b_mean_abs_pct=statistics.fmean(abs(x) for x in within_b_drifts),
                round_to_round_a_drift_pct=round_to_round_a_drift,
                end_to_end_a_drift_pct=100.0 * (a_all[-1] / a_all[0] - 1.0),
                a_process_span_pct=100.0 * (max(a_all) / min(a_all) - 1.0),
                all_a_process_medians_ms=a_all,
                all_b_process_medians_ms=b_all,
            )
            by_case[cid][scope] = dict(
                rounds=round_rows,
                round_count=rounds,
                df=rounds - 1,
                t_critical_95=t_crit,
                a_grand_mean_ms=statistics.fmean(a_round_means),
                b_grand_mean_ms=statistics.fmean(row["b_mean_ms"] for row in round_rows),
                mean_diff_ms=mean_diff,
                ci95_diff_ms=ci_diff,
                geomean_ratio=geomean_ratio,
                pct_change=pct_change,
                ci95_pct_change=ci_pct,
                median_pct_change=statistics.median(row["pct_change"] for row in round_rows),
                baseline_drift=baseline_drift,
            )
    return dict(
        cases=by_case,
        statistical_unit="One independent ABBA round (mean(B1,B2)/mean(A1,A2) across 4 serialized processes).",
        percent_change_definition="100 * (exp(mean(log(mean(B1,B2)/mean(A1,A2)))) - 1), with exact Student-t 95% CI on log-ratio.",
        baseline_drift_definition="Reported separately from paired treatment delta: within-round A2/A1 and round-to-round A_r/A_0.",
    )


def runtime_environment(arm_file: str, destination: Path, *, live: bool = True) -> dict:
    base = experiment.clean_environment() if live else {"METALLIC_SHADER_DEBUG_MODE": "disabled"}
    env = experiment.environment_for(POLICY, base, internal_cache="enabled")
    env.update(
        METALLIC_MATERIAL_BASELINE_CASES=arm_file,
        METALLIC_PSO_CACHE_DIRECTORY=str(destination / "pso-cache"),
        METALLIC_PIPELINE_RECIPE_DIRECTORY=str(destination / "recipes"),
        METALLIC_WORKING_COLOR_SPACE="acescg",
    )
    return env


def execute_process(command: list[str], environment: dict, destination: Path, timeout: int) -> dict:
    destination.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        execution_id=uuid.uuid4().hex,
        pid=None,
        command=command,
        started=time.time(),
        ended=None,
        exit_code=None,
        timed_out=False,
        interrupted=False,
        environment={k: v for k, v in environment.items() if k.startswith("METALLIC_")},
    )
    process = None
    with (destination / "stdout.log").open("w", encoding="utf-8") as stdout, \
         (destination / "stderr.log").open("w", encoding="utf-8") as stderr:
        try:
            with driver.suppress_windows_error_dialogs():
                process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stdout, stderr=stderr)
            metadata["pid"] = process.pid
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                metadata["timed_out"] = True
                raise
            except KeyboardInterrupt:
                metadata["interrupted"] = True
                raise
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)
                metadata["exit_code"] = process.returncode
                metadata["native_crash"] = driver.native_process_crashed(process.returncode)
            metadata["ended"] = time.time()
            experiment.save(destination / "process.json", metadata)
    require(metadata["exit_code"] == 0,
            f"Render process failed ({metadata['exit_code']}); inspect {destination / 'stderr.log'}")
    return metadata


def run_measurement(args) -> dict:
    output = args.output_dir.resolve()
    require(not output.exists() or not any(output.iterdir()),
            f"Output directory must be empty or new: {output}")
    output.mkdir(parents=True, exist_ok=True)
    executable = args.executable.resolve(strict=True)
    canonical, workloads = prepare_workload(
        output,
        width=args.width,
        warmup_frames=args.warmup_frames,
        timing_frames=args.timing_frames,
        tex_size=args.texture_size,
    )
    sched = schedule(args.rounds)
    summary = dict(
        schema_version=1,
        experiment="texture-feedback-wave",
        status="running",
        executable=str(executable),
        rounds=args.rounds,
        width=args.width,
        warmup_frames=args.warmup_frames,
        timing_frames=args.timing_frames,
        texture_size=args.texture_size,
        workload=canonical,
        workloads=workloads,
        schedule=sched,
        runs=[],
    )
    try:
        baseline_dir = None
        baseline_report = None
        targets_by_arm = {}
        device_ref = None
        for row in sched:
            dest = output / row["label"]
            arm_info = workloads[row["arm"]]
            cmd = [
                str(executable),
                "--gtest_filter=RHIRendering.material_phase0_baseline",
                "--rhi-validation" if row["validation"] else "--rhi-no-validation",
                "--output-dir",
                str(dest),
            ]
            env = runtime_environment(arm_info["file"], dest, live=True)
            proc = execute_process(cmd, env, dest, args.timeout)
            raw = experiment.read(dest / "MaterialBaseline.json")
            require(raw.get("validation") is row["validation"], "Report validation flag mismatch")
            ident = runtime_identity(dest, arm_info["configuration"], row["arm"], row["validation"])
            device_ref = ident["device"] if device_ref is None else device_ref
            require(ident["device"] == device_ref, "GPU device changed across processes")
            if row["arm"] in ARMS:
                prev_target = targets_by_arm.setdefault(row["arm"], ident["targets"])
                require(prev_target == ident["targets"], f"Target SPIR-V changed within arm {row['arm']}")
                validate_target_spirv_pair(targets_by_arm)
            streaming_stats = verify_active_streaming_demand(raw)
            run_entry = dict(
                **row,
                execution_id=proc["execution_id"],
                process=proc,
                identity=ident,
                texture_streaming=streaming_stats,
            )
            if baseline_dir is None:
                baseline_dir = dest
                baseline_report = raw
            run_entry["correctness"] = compare_readbacks_exact(baseline_dir, dest, baseline_report, raw)
            if row["phase"] == "diagnostic":
                summary["wave_histogram"] = summarize_wave_histogram(raw)
            elif row["phase"] == "timing":
                run_entry["timings"] = extract_timings(raw, arm_info["configuration"])
            summary["runs"].append(run_entry)
            experiment.save(output / "Summary.json", summary)

        summary["abba"] = summarize_abba([r for r in summary["runs"] if r["phase"] == "timing"], args.rounds)
        summary["device"] = device_ref
        summary["status"] = "passed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        summary["traceback"] = traceback.format_exc()
        experiment.save(output / "Summary.json", summary)
        raise
    experiment.save(output / "Summary.json", summary)
    return summary


def verify_output(output: Path) -> dict:
    """Re-verify an existing measurement output directory from raw artifacts on disk."""
    output = output.resolve(strict=True)
    summary = experiment.read(output / "Summary.json")
    require(summary.get("status") == "passed", f"Summary did not pass: {summary.get('error')}")
    rounds = summary["rounds"]
    expected = schedule(rounds)
    require(summary["schedule"] == expected and len(summary["runs"]) == len(expected), "Schedule mismatch")

    baseline_dir = None
    baseline_report = None
    targets_by_arm = {}
    device_ref = None
    prev_end = None
    exec_ids = set()
    timing_runs = []
    for item, row in zip(summary["runs"], expected):
        require(all(item[k] == v for k, v in row.items()), "Run order/metadata mismatch")
        dest = output / row["label"]
        proc = experiment.read(dest / "process.json")
        require(proc == item["process"] and proc["exit_code"] == 0, "Process metadata mismatch")
        require(proc["execution_id"] not in exec_ids, "Duplicate execution_id")
        require(prev_end is None or proc["started"] >= prev_end, "Overlapping process execution")
        exec_ids.add(proc["execution_id"])
        prev_end = proc["ended"]
        raw = experiment.read(dest / "MaterialBaseline.json")
        arm_cfg = summary["workloads"][row["arm"]]["configuration"]
        ident = runtime_identity(dest, arm_cfg, row["arm"], row["validation"])
        require(ident == item["identity"], "Recipe identity mismatch")
        device_ref = ident["device"] if device_ref is None else device_ref
        require(ident["device"] == device_ref, "Device mismatch across runs")
        if row["arm"] in ARMS:
            prev_target = targets_by_arm.setdefault(row["arm"], ident["targets"])
            require(prev_target == ident["targets"], f"Target SPIR-V changed within arm {row['arm']}")
            validate_target_spirv_pair(targets_by_arm)
        require(verify_active_streaming_demand(raw) == item["texture_streaming"], "Streaming demand stats mismatch")
        if baseline_dir is None:
            baseline_dir = dest
            baseline_report = raw
        require(compare_readbacks_exact(baseline_dir, dest, baseline_report, raw) == item["correctness"],
                "Exact readback comparison mismatch")
        if row["phase"] == "diagnostic":
            require(summarize_wave_histogram(raw) == summary["wave_histogram"], "Wave histogram summary mismatch")
        elif row["phase"] == "timing":
            require(extract_timings(raw, arm_cfg) == item["timings"], "Timing extraction mismatch")
            timing_runs.append(item)
    require(summarize_abba(timing_runs, rounds) == summary["abba"], "ABBA statistics mismatch")
    return summary


def print_compact_report(summary: dict) -> None:
    print("=== Issue #29 textureFeedbackWave Measurement Summary ===")
    print(f"Status: {summary['status']} | Rounds: {summary['rounds']} ABBA | Res: {summary['width']}x{summary['width']}")
    print("\n--- Per-Wave Texture Key Cardinality (Diagnostic Run) ---")
    for cid in CASES:
        h = summary["wave_histogram"][cid]
        print(
            f"  {cid:22s}: waves={h['wave_calls']:8d} lanes={h['lane_calls']:9d} "
            f"iters={h['wave_iterations']:8d} red={h['atomic_reduction_ratio']:5.2f}x "
            f"meanK={h['mean_distinct_keys']:5.2f} p50={h['p50_distinct_keys']:2d} "
            f"p90={h['p90_distinct_keys']:2d} p99={h['p99_distinct_keys']:2d} "
            f"K==1:{100*h['share_k_eq_1']:5.1f}% K<=2:{100*h['share_k_le_2']:5.1f}% "
            f"K>=8:{100*h['share_k_ge_8']:5.1f}%"
        )
    print("\n--- Paired ABBA Path Trace Shading Time & Baseline Drift ---")
    for cid in CASES:
        s = summary["abba"]["cases"][cid]["dispatch_scope_ms"]
        d = s["baseline_drift"]
        print(
            f"  {cid:22s}: A={s['a_grand_mean_ms']:.4f}ms B={s['b_grand_mean_ms']:.4f}ms "
            f"delta={s['pct_change']:+.2f}% 95%CI=[{s['ci95_pct_change'][0]:+.2f}%, {s['ci95_pct_change'][1]:+.2f}%] "
            f"| drift(A2/A1 max)={d['within_round_a_max_abs_pct']:.2f}% end2end={d['end_to_end_a_drift_pct']:+.2f}%"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure production textureFeedbackWave A/B and wave key cardinality.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare KTX2 fixtures and Cases.json workloads without running GPU.")
    p_prep.add_argument("--output-dir", type=Path, required=True)
    p_prep.add_argument("--width", type=int, default=512)
    p_prep.add_argument("--warmup-frames", type=int, default=16)
    p_prep.add_argument("--timing-frames", type=int, default=32)
    p_prep.add_argument("--texture-size", type=int, default=256)

    p_run = sub.add_parser("run", help="Run correctness, diagnostic wave histogram, and >=3-round ABBA timing.")
    p_run.add_argument("--executable", type=Path, required=True)
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--rounds", type=int, default=3)
    p_run.add_argument("--width", type=int, default=512)
    p_run.add_argument("--warmup-frames", type=int, default=16)
    p_run.add_argument("--timing-frames", type=int, default=32)
    p_run.add_argument("--texture-size", type=int, default=256)
    p_run.add_argument("--timeout", type=int, default=600)

    p_ver = sub.add_parser("verify", help="Re-verify Summary.json against raw artifacts on disk.")
    p_ver.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "prepare":
        prepare_workload(
            args.output_dir.resolve(),
            width=args.width,
            warmup_frames=args.warmup_frames,
            timing_frames=args.timing_frames,
            tex_size=args.texture_size,
        )
        print(f"Prepared Issue #29 KTX2 workloads in {args.output_dir.resolve()}")
        return 0
    if args.command == "run":
        summary = run_measurement(args)
        print_compact_report(summary)
        return 0
    if args.command == "verify":
        summary = verify_output(args.output_dir)
        print_compact_report(summary)
        print("VERIFIED: all raw reports, SPIR-V recipes, byte-exact readbacks, histograms, and ABBA stats match.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
