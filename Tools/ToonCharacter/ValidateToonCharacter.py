#!/usr/bin/env python3
"""Deterministic GF2-grade & Metallic Stylized Toon Character Asset Validator.

Enforces hard, machine-checkable modeling, topology, UV, normal, vertex-color,
skinning, toonSurfaceMask, depth-gap, material, and texture boundaries across
DCC/AI exports and Metallic LookDev scene packages so AI 3D pipelines and
Technical Artists can iterate inside a closed loop.

Supported inputs:
  1. Metallic scene manifest (*.metallic_scene.json) — resolves character GLB/glTF
     sources (skipping stage/studio backdrops), Metallic.MaterialInstance (.material)
     assets, 8-bit toonSurfaceMask semantic classes & outline groups, exact
     VisibilityBufferToonOverlayShade 40mm/48mm depth-gap bounds, and textures.
  2. glTF 2.0 / GLB file (.glb, .gltf, including external-view .gltf referencing
     packed .glb + .bin delta streams).
  3. Wavefront OBJ file (.obj + optional .mtl).
  4. Character directory containing .metallic_scene.json, .glb/.gltf/.obj,
     Materials/*.material, Textures/*, and/or *.mcchar.json.

Exit codes:
  0 — PASS or WARN only (0 errors)
  1 — FAIL (>= 1 error, or >= 1 warning when --fail-on-warn is set)
  2 — Invalid arguments / unreadable input
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from dataclasses import asdict, dataclass, field
import io
import json
from pathlib import Path
import re
import struct
import sys
from typing import Any

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore[assignment]


SCHEMA_VERSION = 1

# Metallic 8-bit toonSurfaceMask bit layout (ToonFaceCompositeParameters.h)
TOON_SURFACE_CLASS_MASK = 0x7
TOON_SURFACE_CLASS_NONE = 0
TOON_SURFACE_CLASS_FACE_SKIN = 1
TOON_SURFACE_CLASS_BODY_SKIN = 2
TOON_SURFACE_CLASS_EYE_LINER = 3
TOON_SURFACE_CLASS_EYEBROW = 4
TOON_SURFACE_CLASS_EYELASH = 5
TOON_SURFACE_CLASS_HAIR_BANGS = 6
TOON_SURFACE_CLASS_HAIR_MAIN = 7
TOON_SURFACE_STYLIZED_BIT = 1 << 3
TOON_SURFACE_OUTLINE_SHIFT = 4

# VisibilityBufferToonOverlayShade.slang frontal see-through depth-gap limits (meters)
METALLIC_EYE_OVERLAY_MAX_GAP_M = 0.040
METALLIC_BROW_LASH_OVERLAY_MAX_GAP_M = 0.048

# ACEScg (AP1) luminance weights (consistent with Metallic WorkingColor policy)
AP1_LUMA_WEIGHTS = (0.2722287, 0.6740818, 0.0536895)

STAGE_SOURCE_KEYWORDS = ("studio", "stage", "runway", "backdrop", "floor", "pedestal", "plinth", "room", "ground")


# ---------------------------------------------------------------------------
# Data Model (Unified Intermediate Representation)
# ---------------------------------------------------------------------------


@dataclass
class PartMesh:
    name: str
    role: str
    active: bool = True
    source_id: str = ""
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    normals: np.ndarray | None = None
    tangents: np.ndarray | None = None
    uv0: np.ndarray | None = None
    uv1: np.ndarray | None = None
    uv7: np.ndarray | None = None
    colors: np.ndarray | None = None  # float32 (N, 4) in [0..1]
    indices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int32))
    lossy_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    is_skinned: bool = False
    bone_weights: np.ndarray | None = None
    bone_indices: np.ndarray | None = None
    material_name: str = ""
    material_def: str = ""
    cull_mode: str = "unknown"  # "back" | "off" | "unknown"
    alpha_mode: str = "unknown"  # "opaque" | "mask" | "blend" | "unknown"
    toon_surface_mask: int | None = None
    face_sdf_assigned: bool = False
    uses_textures: bool = True


@dataclass
class TextureInfo:
    name: str
    path: str
    slot: str  # base | normal | gltf_orm | rmo | face_sdf | ramp | other
    material_role: str = "unknown"
    width: int = 0
    height: int = 0
    channels: int = 0
    sample_rgba: np.ndarray | None = None  # downsampled float32 [0..1] (H, W, 4)


@dataclass
class MaterialRecord:
    name: str
    path: str
    role: str
    definition: str = ""
    cull_mode: str = "unknown"
    alpha_mode: str = "unknown"
    toon_surface_mask: int | None = None
    face_sdf_assigned: bool = False
    uses_textures: bool = True
    active: bool = True


@dataclass
class CharacterAsset:
    name: str
    source_kind: str  # "metallic_scene" | "glb" | "obj" | "directory"
    source_path: str
    parts: list[PartMesh] = field(default_factory=list)
    materials: list[MaterialRecord] = field(default_factory=list)
    textures: list[TextureInfo] = field(default_factory=list)
    skeleton_bone_count: int | None = None
    has_head_bone: bool | None = None


@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str  # "error" | "warning" | "info"
    target: str
    metric: str
    threshold: str
    message: str
    fix: str


# ---------------------------------------------------------------------------
# Role Classification (Metallic toonSurfaceMask Authoritative -> Naming Fallback)
# ---------------------------------------------------------------------------


def role_from_toon_mask(mask: int | None, part_name: str = "", material_name: str = "") -> str | None:
    if mask is None:
        return None
    cls = mask & TOON_SURFACE_CLASS_MASK
    if cls == TOON_SURFACE_CLASS_FACE_SKIN:
        comb = f"{part_name} {material_name}".lower()
        if any(k in comb for k in ("mouth", "tongue", "teeth")):
            return "mouth"
        return "face"
    if cls == TOON_SURFACE_CLASS_BODY_SKIN:
        comb = f"{part_name} {material_name}".lower()
        if any(k in comb for k in ("nail", "fingernail")):
            return "nails"
        return "body"
    if cls == TOON_SURFACE_CLASS_EYE_LINER:
        comb = f"{part_name} {material_name}".lower()
        if any(k in comb for k in ("sclera", "eyewhite", "eye_white")):
            return "eye_sclera"
        if any(k in comb for k in ("plus", "shadow", "highlight", "blend")):
            return "eye_overlay"
        return "eye_iris"
    if cls == TOON_SURFACE_CLASS_EYEBROW:
        return "eyebrow"
    if cls == TOON_SURFACE_CLASS_EYELASH:
        return "eyelash"
    if cls == TOON_SURFACE_CLASS_HAIR_BANGS:
        return "bang"
    if cls == TOON_SURFACE_CLASS_HAIR_MAIN:
        return "hair"
    if cls == TOON_SURFACE_CLASS_NONE:
        comb = f"{part_name} {material_name}".lower()
        if any(k in comb for k in ("weapon", "rifle", "gun", "sword", "kar98")):
            return "weapon"
        if any(k in comb for k in ("fur", "fluff", "plush", "tail")):
            return "fur"
        if any(k in comb for k in ("emotion", "blush_card")):
            return "emotion"
        if any(k in comb for k in ("lacrimal", "mouth", "teeth", "tongue")):
            return "mouth"
        return "cloth"
    return None


def classify_role(
    part_name: str,
    material_name: str = "",
    material_def: str = "",
    toon_mask: int | None = None,
) -> str:
    masked = role_from_toon_mask(toon_mask, part_name, material_name)
    if masked is not None:
        return masked

    text = f"{part_name} {material_name} {material_def}".lower()
    if any(k in text for k in ("weapon", "rifle", "gun", "sword", "kar98", "cw_", "_wl_")):
        return "weapon"
    if any(k in text for k in ("emotion", "blush_card", "sweat_fx")):
        return "emotion"
    if any(k in text for k in ("eyelash", "lashes", "lash")):
        return "eyelash"
    if any(k in text for k in ("eyebrow", "brows", "brow")):
        return "eyebrow"
    if any(k in text for k in ("eyewhite", "eye_white", "sclera")):
        return "eye_sclera"
    if any(k in text for k in ("eyesplus", "eye_plus", "eyeshadow", "eye_shadow", "eyeblend", "eye_blend", "eyehighlight")):
        return "eye_overlay"
    if re.search(r"(^|[_\-\s])(eyes?|iris|pupil|liner|cornea)($|[_\-\s\d])", text):
        return "eye_iris"
    if any(k in text for k in ("mouth", "tongue", "teeth", "tooth", "lacrimal")):
        return "mouth"
    if any(k in text for k in ("bang", "fringe", "front_hair", "fronthair", "hair_front")):
        return "bang"
    if any(k in text for k in ("hair", "ponytail", "twintail", "ahoge")):
        return "hair"
    if any(k in text for k in ("nail", "fingernail", "toenail")):
        return "nails"
    if any(k in text for k in ("fur", "fluff", "plush", "tail", "earfluff")):
        return "fur"
    if any(k in text for k in ("headskin", "head_skin", "face", "complexion")) and "cloth" not in text:
        return "face"
    if any(k in text for k in ("bodyskin", "body_skin", "body", "skin", "ears")) and "cloth" not in text:
        return "body"
    if any(
        k in text
        for k in (
            "cloth",
            "fabric",
            "skirt",
            "sleeve",
            "boot",
            "shoe",
            "heel",
            "cape",
            "cloak",
            "coat",
            "jacket",
            "shirt",
            "top",
            "dress",
            "bodice",
            "corset",
            "velour",
            "satin",
            "silk",
            "gilt",
            "ivory",
            "iolite",
            "lilac",
            "train",
            "collar",
            "brooch",
            "hat",
            "cap",
            "sock",
            "stocking",
            "lace",
            "belt",
            "pantie",
            "glove",
            "gem",
            "prism",
            "jewel",
            "buckle",
            "button",
            "cord",
            "ribbon",
            "bow",
            "emblem",
            "deco",
            "acc",
            "armor",
            "metal",
            "leather",
            "lining",
            "filigree",
            "flounce",
            "pleat",
            "tabard",
        )
    ):
        return "cloth"
    return "unknown"


def classify_texture_slot(name: str, prop: str = "") -> str:
    p = (prop or "").lower()
    if p == "basecolortexture":
        return "base"
    if p == "normaltexture":
        return "normal"
    if p in ("metallicroughnesstexture", "occlusiontexture"):
        return "gltf_orm"
    if p == "customtexture0" and ("sdf" in name.lower() or "face" in name.lower()):
        return "face_sdf"

    n = name.lower()
    if "facesdf" in n or "face_sdf" in n or n.endswith("face_b"):
        return "face_sdf"
    if "ramp" in n:
        return "ramp"
    if re.search(r"(_orm|_mra)($|[_\.])", n) or n.endswith("orm"):
        return "gltf_orm"
    if re.search(r"(_rmo)($|[_\.])", n) or n.endswith("rmo"):
        return "rmo"
    if re.search(r"(_normal|_nrm|_n|_n_gl|_bump|relief)($|[_\.])", n) or "normal" in n:
        return "normal"
    if re.search(r"(_albedo|_base|_basecolor|_diffuse|_d|_da|_col)($|[_\.])", n):
        return "base"
    return "other"


# ---------------------------------------------------------------------------
# Image Helpers
# ---------------------------------------------------------------------------


def inspect_image_bytes(data: bytes, tex: TextureInfo) -> None:
    if Image is None:
        if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
            tex.width, tex.height = struct.unpack(">II", data[16:24])
            tex.channels = 4
        return
    try:
        with Image.open(io.BytesIO(data)) as im:
            tex.width, tex.height = im.size
            tex.channels = len(im.getbands())
            rgba = im.convert("RGBA")
            if max(tex.width, tex.height) > 256:
                scale = 256.0 / max(tex.width, tex.height)
                nw = max(1, int(round(tex.width * scale)))
                nh = max(1, int(round(tex.height * scale)))
                rgba = rgba.resize((nw, nh), Image.Resampling.BILINEAR)
            tex.sample_rgba = np.asarray(rgba, dtype=np.float32) / 255.0
    except Exception:
        pass


def inspect_image_file(path: Path, tex: TextureInfo) -> None:
    if not path.is_file():
        return
    ext = path.suffix.lower()
    if ext == ".exr":
        try:
            raw = path.read_bytes()
            if raw[:4] == b"\x76\x2f\x31\x01":
                idx = raw.find(b"dataWindow\x00box2i\x00")
                if idx != -1:
                    off = idx + len(b"dataWindow\x00box2i\x00") + 4
                    x0, y0, x1, y1 = struct.unpack_from("<4i", raw, off)
                    tex.width = x1 - x0 + 1
                    tex.height = y1 - y0 + 1
                    tex.channels = 4
        except Exception:
            pass
        return
    if ext == ".ktx2":
        # Minimal KTX2 header parser (vkFormat, pixelWidth, pixelHeight at offsets 12, 20, 24)
        try:
            hdr = path.read_bytes()[:32]
            if len(hdr) >= 28 and hdr[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
                tex.width, tex.height = struct.unpack_from("<2I", hdr, 20)
                tex.channels = 4
        except Exception:
            pass
        return
    try:
        inspect_image_bytes(path.read_bytes(), tex)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Loader 1: Pure Python + NumPy glTF 2.0 / GLB Parser
# ---------------------------------------------------------------------------

GLTF_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
GLTF_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _gltf_node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    q = np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    s = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    x, y, z, w = q
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    mat = rot @ np.diag([s[0], s[1], s[2], 1.0])
    mat[:3, 3] = t
    return mat


def _read_gltf_accessor(gltf: dict[str, Any], buffers: list[bytes], acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    dtype = np.dtype(GLTF_COMP_DTYPE[comp_type]).newbyteorder("<")
    ncomp = GLTF_TYPE_COUNT[acc["type"]]
    normalized = bool(acc.get("normalized", False))

    if "bufferView" not in acc:
        arr = np.zeros((count, ncomp), dtype=np.float32 if normalized else dtype)
    else:
        bv = gltf["bufferViews"][acc["bufferView"]]
        buf = buffers[bv["buffer"]]
        base_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        elem_size = dtype.itemsize * ncomp
        stride = int(bv.get("byteStride", 0))
        if stride == 0 or stride == elem_size:
            arr = np.frombuffer(buf, dtype=dtype, count=count * ncomp, offset=base_off).reshape(count, ncomp).copy()
        else:
            out = np.empty((count, ncomp), dtype=dtype)
            for c in range(ncomp):
                col = np.ndarray(
                    shape=(count,),
                    dtype=dtype,
                    buffer=buf,
                    offset=base_off + c * dtype.itemsize,
                    strides=(stride,),
                )
                out[:, c] = col
            arr = out

    if normalized:
        arr = arr.astype(np.float32)
        if comp_type == 5121:
            arr /= 255.0
        elif comp_type == 5123:
            arr /= 65535.0
        elif comp_type == 5120:
            arr = np.maximum(arr / 127.0, -1.0)
        elif comp_type == 5122:
            arr = np.maximum(arr / 32767.0, -1.0)
    return arr if ncomp > 1 else arr.reshape(-1)


def load_glb_or_gltf(
    path: Path,
    source_id: str = "",
    material_overrides: dict[int, dict[str, Any]] | None = None,
) -> CharacterAsset:
    raw = path.read_bytes()
    buffers: list[bytes] = []
    if path.suffix.lower() == ".glb":
        if len(raw) < 20 or raw[:4] != b"glTF":
            raise ValueError(f"Invalid GLB header: {path}")
        _, version, _ = struct.unpack_from("<3I", raw, 0)
        if version != 2:
            raise ValueError(f"Unsupported glTF version {version}: {path}")
        off = 12
        gltf: dict[str, Any] | None = None
        bin_chunk = b""
        while off + 8 <= len(raw):
            clen, ctype = struct.unpack_from("<2I", raw, off)
            off += 8
            payload = raw[off : off + clen]
            off += clen
            if ctype == 0x4E4F534A:
                gltf = json.loads(payload.decode("utf-8"))
            elif ctype == 0x004E4942:
                bin_chunk = payload
        if gltf is None:
            raise ValueError(f"Missing JSON chunk in GLB: {path}")
        buffers.append(bin_chunk)
        for bdef in gltf.get("buffers", [])[1:]:
            uri = bdef.get("uri", "")
            if uri and not uri.startswith("data:"):
                buffers.append((path.parent / uri).read_bytes())
    else:
        gltf = json.loads(raw.decode("utf-8-sig"))
        for bdef in gltf.get("buffers", []):
            uri = bdef.get("uri", "")
            if uri.startswith("data:"):
                buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            else:
                buffers.append((path.parent / uri).read_bytes())

    asset = CharacterAsset(name=path.stem, source_kind="glb", source_path=str(path))
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    mats = gltf.get("materials", [])
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    buffer_views = gltf.get("bufferViews", [])
    overrides = material_overrides or {}

    # Inspect skeleton joints if glTF skin is present
    skins = gltf.get("skins", [])
    if skins:
        joints = skins[0].get("joints", [])
        asset.skeleton_bone_count = len(joints)
        asset.has_head_bone = any("head" in nodes[int(j)].get("name", "").lower() for j in joints if int(j) < len(nodes))

    world_mats: dict[int, np.ndarray] = {}
    children_set: set[int] = set()
    for nd in nodes:
        for ch in nd.get("children", []):
            children_set.add(int(ch))

    def visit(nidx: int, parent_m: np.ndarray) -> None:
        wm = parent_m @ _gltf_node_local_matrix(nodes[nidx])
        world_mats[nidx] = wm
        for ch in nodes[nidx].get("children", []):
            visit(int(ch), wm)

    ident = np.eye(4, dtype=np.float64)
    for ridx in [i for i in range(len(nodes)) if i not in children_set]:
        visit(ridx, ident)

    mesh_instances: list[tuple[int, str, np.ndarray]] = []
    for nidx, nd in enumerate(nodes):
        if "mesh" in nd:
            mesh_instances.append((int(nd["mesh"]), nd.get("name", ""), world_mats.get(nidx, ident)))
    if not mesh_instances:
        for midx, mdef in enumerate(meshes):
            mesh_instances.append((midx, mdef.get("name", f"mesh_{midx}"), ident))

    image_usage: dict[int, tuple[str, str]] = {}
    for mat_idx, mdef in enumerate(mats):
        ov = overrides.get(mat_idx, {})
        mname = ov.get("name") or mdef.get("name", f"mat_{mat_idx}")
        tmask = ov.get("toon_surface_mask")
        mdef_uri = ov.get("definition", "")
        role = classify_role("", mname, mdef_uri, toon_mask=tmask)
        cull = ov.get("cull_mode") or ("off" if mdef.get("doubleSided", False) else "back")
        amode = ov.get("alpha_mode") or mdef.get("alphaMode", "OPAQUE").lower()
        mat_active = bool(ov.get("active", True))
        asset.materials.append(
            MaterialRecord(
                name=mname,
                path=ov.get("material_path", str(path)),
                role=role,
                definition=mdef_uri,
                cull_mode=cull,
                alpha_mode=amode,
                toon_surface_mask=tmask,
                face_sdf_assigned=bool(ov.get("face_sdf_assigned", False)),
                active=mat_active,
            )
        )
        if mat_active:
            pbr = mdef.get("pbrMetallicRoughness", {})
            for key, slot in (("baseColorTexture", "base"), ("metallicRoughnessTexture", "gltf_orm")):
                tref = pbr.get(key)
                if tref is not None and "index" in tref:
                    tdef = textures[int(tref["index"])]
                    if "source" in tdef:
                        image_usage.setdefault(int(tdef["source"]), (slot, role))
            for key, slot in (("normalTexture", "normal"), ("occlusionTexture", "gltf_orm")):
                tref = mdef.get(key)
                if tref is not None and "index" in tref:
                    tdef = textures[int(tref["index"])]
                    if "source" in tdef:
                        image_usage.setdefault(int(tdef["source"]), (slot, role))

    # Only inspect embedded glTF images if no external material overrides replace them completely
    for img_idx, idef in enumerate(images):
        if img_idx not in image_usage and overrides:
            continue
        iname = idef.get("name", f"image_{img_idx}")
        slot, mrole = image_usage.get(img_idx, (classify_texture_slot(iname), "unknown"))
        if slot == "other":
            slot = classify_texture_slot(iname)
        tinfo = TextureInfo(name=iname, path=str(path), slot=slot, material_role=mrole)
        if "bufferView" in idef:
            bv = buffer_views[int(idef["bufferView"])]
            buf = buffers[int(bv["buffer"])]
            off = int(bv.get("byteOffset", 0))
            inspect_image_bytes(buf[off : off + int(bv["byteLength"])], tinfo)
        elif "uri" in idef:
            uri = idef["uri"]
            if uri.startswith("data:"):
                inspect_image_bytes(base64.b64decode(uri.split(",", 1)[1]), tinfo)
            else:
                inspect_image_file(path.parent / uri, tinfo)
        asset.textures.append(tinfo)

    for midx, node_name, wm in mesh_instances:
        mdef = meshes[midx]
        mname = mdef.get("name") or node_name or f"mesh_{midx}"
        sx = float(np.linalg.norm(wm[:3, 0]))
        sy = float(np.linalg.norm(wm[:3, 1]))
        sz = float(np.linalg.norm(wm[:3, 2]))
        rot_scale = wm[:3, :3]
        try:
            norm_mat = np.linalg.inv(rot_scale).T
        except np.linalg.LinAlgError:
            norm_mat = rot_scale

        prims = mdef.get("primitives", [])
        for pidx, prim in enumerate(prims):
            if int(prim.get("mode", 4)) != 4:
                continue
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue

            pos_local = _read_gltf_accessor(gltf, buffers, int(attrs["POSITION"])).astype(np.float32)
            nv = len(pos_local)
            if "indices" in prim:
                idx_raw = _read_gltf_accessor(gltf, buffers, int(prim["indices"])).astype(np.int32).reshape(-1)
            else:
                idx_raw = np.arange(nv, dtype=np.int32)
            nt = len(idx_raw) // 3
            if nt == 0:
                continue
            tris = idx_raw[: nt * 3].reshape(-1, 3)

            uniq_v, inv = np.unique(tris.reshape(-1), return_inverse=True)
            tris_comp = inv.reshape(-1, 3).astype(np.int32)
            pos_w = (pos_local[uniq_v].astype(np.float64) @ rot_scale.T + wm[:3, 3]).astype(np.float32)

            nor_w = None
            if "NORMAL" in attrs:
                n_raw = _read_gltf_accessor(gltf, buffers, int(attrs["NORMAL"])).astype(np.float32)[uniq_v]
                n_tr = n_raw.astype(np.float64) @ norm_mat.T
                nl = np.linalg.norm(n_tr, axis=1, keepdims=True)
                nor_w = (n_tr / np.maximum(nl, 1e-8)).astype(np.float32)

            tan_arr = _read_gltf_accessor(gltf, buffers, int(attrs["TANGENT"])).astype(np.float32)[uniq_v] if "TANGENT" in attrs else None
            uv0 = _read_gltf_accessor(gltf, buffers, int(attrs["TEXCOORD_0"])).astype(np.float32)[uniq_v, :2] if "TEXCOORD_0" in attrs else None
            uv1 = _read_gltf_accessor(gltf, buffers, int(attrs["TEXCOORD_1"])).astype(np.float32)[uniq_v, :2] if "TEXCOORD_1" in attrs else None
            uv7 = None
            if "TEXCOORD_7" in attrs:
                u7_raw = _read_gltf_accessor(gltf, buffers, int(attrs["TEXCOORD_7"])).astype(np.float32)[uniq_v]
                if u7_raw.ndim == 2 and u7_raw.shape[1] >= 3:
                    uv7 = u7_raw[:, :3]

            colors = None
            if "COLOR_0" in attrs:
                c_raw = _read_gltf_accessor(gltf, buffers, int(attrs["COLOR_0"])).astype(np.float32)[uniq_v]
                if c_raw.ndim == 2 and c_raw.shape[1] == 3:
                    colors = np.hstack([c_raw, np.ones((len(c_raw), 1), dtype=np.float32)])
                elif c_raw.ndim == 2 and c_raw.shape[1] >= 4:
                    colors = c_raw[:, :4]

            bw = None
            bi = None
            is_skinned = "WEIGHTS_0" in attrs and "JOINTS_0" in attrs
            if is_skinned:
                bw = _read_gltf_accessor(gltf, buffers, int(attrs["WEIGHTS_0"])).astype(np.float32)[uniq_v]
                bi = _read_gltf_accessor(gltf, buffers, int(attrs["JOINTS_0"])).astype(np.int32)[uniq_v]
                if "WEIGHTS_1" in attrs:
                    bw = np.hstack([bw, _read_gltf_accessor(gltf, buffers, int(attrs["WEIGHTS_1"])).astype(np.float32)[uniq_v]])
                if "JOINTS_1" in attrs:
                    bi = np.hstack([bi, _read_gltf_accessor(gltf, buffers, int(attrs["JOINTS_1"])).astype(np.int32)[uniq_v]])

            mat_idx = int(prim["material"]) if "material" in prim else -1
            mat_name = ""
            cull = "unknown"
            amode = "unknown"
            tmask = None
            mdef_uri = ""
            face_sdf = False
            mat_active = True
            uses_tex = True
            if 0 <= mat_idx < len(mats):
                mobj = mats[mat_idx]
                ov = overrides.get(mat_idx, {})
                mat_name = ov.get("name") or mobj.get("name", f"mat_{mat_idx}")
                cull = ov.get("cull_mode") or ("off" if mobj.get("doubleSided", False) else "back")
                amode = ov.get("alpha_mode") or mobj.get("alphaMode", "OPAQUE").lower()
                tmask = ov.get("toon_surface_mask")
                mdef_uri = ov.get("definition", "")
                face_sdf = bool(ov.get("face_sdf_assigned", False))
                mat_active = bool(ov.get("active", True))
                if "uses_textures" in ov:
                    uses_tex = bool(ov["uses_textures"])
                else:
                    pbr = mobj.get("pbrMetallicRoughness", {})
                    uses_tex = any(k in pbr for k in ("baseColorTexture", "metallicRoughnessTexture")) or any(
                        k in mobj for k in ("normalTexture", "occlusionTexture", "emissiveTexture")
                    )

            pname = mname if len(prims) == 1 else f"{mname}::{mat_name or f'prim{pidx}'}"
            if source_id:
                pname = f"{source_id}/{pname}"
            role = classify_role(pname, mat_name, mdef_uri, toon_mask=tmask)
            if role == "unknown":
                role = classify_role(mname, mat_name, mdef_uri, toon_mask=tmask)

            asset.parts.append(
                PartMesh(
                    name=pname,
                    role=role,
                    active=(mat_active and role != "emotion"),
                    source_id=source_id,
                    positions=pos_w,
                    normals=nor_w,
                    tangents=tan_arr,
                    uv0=uv0,
                    uv1=uv1,
                    uv7=uv7,
                    colors=colors,
                    indices=tris_comp,
                    lossy_scale=(sx, sy, sz),
                    is_skinned=is_skinned,
                    bone_weights=bw,
                    bone_indices=bi,
                    material_name=mat_name,
                    material_def=mdef_uri,
                    cull_mode=cull,
                    alpha_mode=amode,
                    toon_surface_mask=tmask,
                    face_sdf_assigned=face_sdf,
                    uses_textures=uses_tex,
                )
            )
    return asset


# ---------------------------------------------------------------------------
# Loader 2: Wavefront OBJ Parser
# ---------------------------------------------------------------------------


def load_obj(path: Path) -> CharacterAsset:
    asset = CharacterAsset(name=path.stem, source_kind="obj", source_path=str(path))
    vs: list[tuple[float, float, float]] = []
    vts: list[tuple[float, float]] = []
    vns: list[tuple[float, float, float]] = []
    groups: dict[tuple[str, str], list[tuple[int, int, int, int, int, int, int, int, int]]] = {}
    cur_obj = path.stem
    cur_mtl = "default"
    mtl_files: list[Path] = []

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.split()
            if not parts:
                continue
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                vs.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "vt" and len(parts) >= 3:
                vts.append((float(parts[1]), float(parts[2])))
            elif tag == "vn" and len(parts) >= 4:
                vns.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag in ("o", "g") and len(parts) >= 2:
                cur_obj = parts[1]
            elif tag == "usemtl" and len(parts) >= 2:
                cur_mtl = parts[1]
            elif tag == "mtllib" and len(parts) >= 2:
                mtl_files.append(path.parent / " ".join(parts[1:]))
            elif tag == "f" and len(parts) >= 4:
                corners: list[tuple[int, int, int]] = []
                for tok in parts[1:]:
                    segs = tok.split("/")
                    vi = int(segs[0])
                    vi = vi - 1 if vi > 0 else len(vs) + vi
                    ti = int(segs[1]) if len(segs) > 1 and segs[1] else 0
                    ti = ti - 1 if ti > 0 else (len(vts) + ti if ti < 0 else -1)
                    ni = int(segs[2]) if len(segs) > 2 and segs[2] else 0
                    ni = ni - 1 if ni > 0 else (len(vns) + ni if ni < 0 else -1)
                    corners.append((vi, ti, ni))
                bucket = groups.setdefault((cur_obj, cur_mtl), [])
                for k in range(1, len(corners) - 1):
                    c0, c1, c2 = corners[0], corners[k], corners[k + 1]
                    bucket.append((c0[0], c0[1], c0[2], c1[0], c1[1], c1[2], c2[0], c2[1], c2[2]))

    vs_arr = np.array(vs, dtype=np.float32) if vs else np.zeros((0, 3), dtype=np.float32)
    vts_arr = np.array(vts, dtype=np.float32) if vts else None
    vns_arr = np.array(vns, dtype=np.float32) if vns else None

    for (oname, mname), tri_tuples in groups.items():
        if not tri_tuples:
            continue
        vmap: dict[tuple[int, int, int], int] = {}
        pos_l: list[tuple[float, float, float]] = []
        uv_l: list[tuple[float, float]] = []
        nor_l: list[tuple[float, float, float]] = []
        tris_l: list[tuple[int, int, int]] = []
        has_uv = vts_arr is not None
        has_nor = vns_arr is not None
        for t in tri_tuples:
            idx3 = []
            for k in range(3):
                vi, ti, ni = t[k * 3], t[k * 3 + 1], t[k * 3 + 2]
                if ti < 0:
                    has_uv = False
                if ni < 0:
                    has_nor = False
                vk = (vi, ti, ni)
                idx = vmap.get(vk)
                if idx is None:
                    idx = len(pos_l)
                    vmap[vk] = idx
                    pos_l.append(tuple(vs_arr[vi]))
                    uv_l.append(tuple(vts_arr[ti]) if (vts_arr is not None and ti >= 0) else (0.0, 0.0))
                    nor_l.append(tuple(vns_arr[ni]) if (vns_arr is not None and ni >= 0) else (0.0, 1.0, 0.0))
                idx3.append(idx)
            tris_l.append((idx3[0], idx3[1], idx3[2]))

        pname = f"{oname}::{mname}" if mname != "default" else oname
        role = classify_role(oname, mname)
        asset.parts.append(
            PartMesh(
                name=pname,
                role=role,
                active=(role != "emotion"),
                positions=np.array(pos_l, dtype=np.float32),
                normals=np.array(nor_l, dtype=np.float32) if has_nor else None,
                uv0=np.array(uv_l, dtype=np.float32) if has_uv else None,
                indices=np.array(tris_l, dtype=np.int32),
                material_name=mname,
            )
        )

    seen_tex: set[Path] = set()
    for mtl_p in mtl_files:
        if not mtl_p.is_file():
            continue
        cur_m = ""
        for line in mtl_p.read_text(encoding="utf-8", errors="replace").splitlines():
            toks = line.strip().split()
            if not toks:
                continue
            if toks[0] == "newmtl" and len(toks) >= 2:
                cur_m = toks[1]
            elif toks[0].lower().startswith("map_") and len(toks) >= 2:
                tf = (mtl_p.parent / toks[-1]).resolve()
                if tf.is_file() and tf not in seen_tex:
                    seen_tex.add(tf)
                    tinfo = TextureInfo(name=tf.stem, path=str(tf), slot=classify_texture_slot(tf.stem), material_role=classify_role("", cur_m))
                    inspect_image_file(tf, tinfo)
                    asset.textures.append(tinfo)

    return asset


# ---------------------------------------------------------------------------
# Loader 3: Metallic Scene Manifest (*.metallic_scene.json + .material + .mcchar.json)
# ---------------------------------------------------------------------------


def _resolve_asset_uri(uri: str, asset_root: Path) -> Path | None:
    if not uri:
        return None
    if uri.startswith("asset://"):
        rel = uri[len("asset://") :]
        cand = (asset_root / rel).resolve()
        if cand.is_file():
            return cand
        cand2 = (asset_root / "Asset" / rel).resolve()
        if cand2.is_file():
            return cand2
        return cand
    return (asset_root / uri).resolve()


def _find_metallic_asset_root(start: Path) -> Path:
    for anc in [start, *start.parents]:
        if anc.name == "Asset":
            return anc
        if (anc / "Asset").is_dir():
            return anc / "Asset"
    return start


def load_metallic_scene(scene_path: Path) -> CharacterAsset:
    doc = json.loads(scene_path.read_text(encoding="utf-8-sig"))
    asset_root = _find_metallic_asset_root(scene_path.parent)
    asset = CharacterAsset(name=scene_path.stem.replace(".metallic_scene", ""), source_kind="metallic_scene", source_path=str(scene_path))

    # Build per-source material override table from scene "materials"
    overrides_by_src: dict[str, dict[int, dict[str, Any]]] = {}
    seen_tex: set[tuple[Path, str]] = set()

    for mentry in doc.get("materials", []):
        sid = str(mentry.get("sourceId", ""))
        midx = int(mentry.get("materialIndex", -1))
        if not sid or midx < 0:
            continue
        props = mentry.get("properties", {})
        tmask = int(props["toonSurfaceMask"]) if "toonSurfaceMask" in props else None
        amode_prop = str(props.get("alphaMode", "")).lower()
        acut = float(props.get("alphaCutoff", 0.5))
        bcf = props.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        is_hidden_proxy = (
            amode_prop == "mask"
            and acut >= 0.999
            and isinstance(bcf, list)
            and len(bcf) >= 4
            and float(bcf[3]) <= 1e-4
        )

        ov: dict[str, Any] = {
            "name": mentry.get("sourceName", ""),
            "toon_surface_mask": tmask,
            "active": not is_hidden_proxy,
        }
        if amode_prop:
            ov["alpha_mode"] = amode_prop

        masset = mentry.get("materialAsset")
        if isinstance(masset, dict) and masset.get("uri"):
            m_root = (scene_path.parent / masset.get("root", ".")).resolve() if masset.get("root") else asset_root
            m_path = _resolve_asset_uri(masset["uri"], m_root)
            if m_path is None or not m_path.is_file():
                m_path = _resolve_asset_uri(masset["uri"], asset_root)
            if m_path is not None and m_path.is_file():
                mdoc = json.loads(m_path.read_text(encoding="utf-8-sig"))
                ov["material_path"] = str(m_path)
                ov["definition"] = mdoc.get("definition", "")
                feats = mdoc.get("features", {})
                if "doubleSided" in feats:
                    ov["cull_mode"] = "off" if feats["doubleSided"] else "back"
                if "alphaMode" in feats:
                    ov["alpha_mode"] = str(feats["alphaMode"]).lower()
                res = mdoc.get("resources", {})
                ov["uses_textures"] = bool(res)
                role = classify_role("", ov["name"], ov["definition"], toon_mask=tmask)
                for rkey, ruri in res.items():
                    if not isinstance(ruri, str):
                        continue
                    tpath = _resolve_asset_uri(ruri, asset_root)
                    if rkey == "customTexture0" and ("sdf" in ruri.lower() or "face" in ruri.lower()):
                        ov["face_sdf_assigned"] = True
                    if tpath is not None and tpath.is_file() and not is_hidden_proxy:
                        slot = classify_texture_slot(tpath.stem, rkey)
                        if (tpath, slot) not in seen_tex:
                            seen_tex.add((tpath, slot))
                            tinfo = TextureInfo(name=tpath.stem, path=str(tpath), slot=slot, material_role=role)
                            inspect_image_file(tpath, tinfo)
                            asset.textures.append(tinfo)

        overrides_by_src.setdefault(sid, {})[midx] = ov

    # Load all non-stage character sources
    mcchar_dirs: set[Path] = set()
    for src in doc.get("sources", []):
        sid = str(src.get("id", ""))
        spath = (scene_path.parent / src.get("path", "")).resolve()
        if any(k in sid.lower() or k in spath.stem.lower() for k in STAGE_SOURCE_KEYWORDS):
            continue
        if not spath.is_file():
            continue
        mcchar_dirs.add(spath.parent)
        mcchar_dirs.add(spath.parent.parent)
        if spath.suffix.lower() in (".glb", ".gltf"):
            sub = load_glb_or_gltf(spath, source_id=sid, material_overrides=overrides_by_src.get(sid))
            asset.parts.extend(sub.parts)
            asset.materials.extend(sub.materials)
            asset.textures.extend(sub.textures)
            if sub.skeleton_bone_count is not None and asset.skeleton_bone_count is None:
                asset.skeleton_bone_count = sub.skeleton_bone_count
                asset.has_head_bone = sub.has_head_bone

    # Check companion *.mcchar.json skeleton if available
    for cdir in sorted(mcchar_dirs):
        if not cdir.is_dir():
            continue
        for mc in sorted(cdir.glob("*.mcchar.json")):
            try:
                cdoc = json.loads(mc.read_text(encoding="utf-8-sig"))
                skel = cdoc.get("skeleton", {})
                bones = skel.get("bones", [])
                if bones:
                    asset.skeleton_bone_count = int(skel.get("boneCount", len(bones)))
                    asset.has_head_bone = any("head" in str(b.get("name", "")).lower() for b in bones)
                    break
            except Exception:
                pass

    return asset


def load_directory(dir_path: Path) -> CharacterAsset:
    scenes = sorted(dir_path.glob("*.metallic_scene.json"))
    if len(scenes) == 1:
        return load_metallic_scene(scenes[0])
    glbs = sorted(dir_path.glob("*.glb")) + sorted(dir_path.glob("*.gltf"))
    objs = sorted(dir_path.glob("*.obj"))
    asset = CharacterAsset(name=dir_path.name, source_kind="directory", source_path=str(dir_path))
    for g in glbs:
        if any(k in g.stem.lower() for k in STAGE_SOURCE_KEYWORDS):
            continue
        sub = load_glb_or_gltf(g, source_id=g.stem)
        asset.parts.extend(sub.parts)
        asset.materials.extend(sub.materials)
        asset.textures.extend(sub.textures)
        if sub.skeleton_bone_count is not None and asset.skeleton_bone_count is None:
            asset.skeleton_bone_count = sub.skeleton_bone_count
            asset.has_head_bone = sub.has_head_bone
    if not glbs:
        for o in objs:
            sub = load_obj(o)
            asset.parts.extend(sub.parts)
            asset.materials.extend(sub.materials)
            asset.textures.extend(sub.textures)
    for mc in sorted(dir_path.glob("*.mcchar.json")):
        try:
            cdoc = json.loads(mc.read_text(encoding="utf-8-sig"))
            bones = cdoc.get("skeleton", {}).get("bones", [])
            if bones:
                asset.skeleton_bone_count = len(bones)
                asset.has_head_bone = any("head" in str(b.get("name", "")).lower() for b in bones)
                break
        except Exception:
            pass
    return asset


# ---------------------------------------------------------------------------
# Geometry Analytics Helpers
# ---------------------------------------------------------------------------


def _triangle_edge_lengths_mm(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    if len(tris) == 0:
        return np.zeros(0, dtype=np.float32)
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    return np.concatenate([np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1), np.linalg.norm(v0 - v2, axis=1)]) * 1000.0


def _quantized_unique_pos_count(pos: np.ndarray, eps: float = 1e-4) -> int:
    if len(pos) == 0:
        return 0
    q = np.round(pos / eps).astype(np.int64)
    view = np.ascontiguousarray(q).view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel()
    return int(np.unique(view).size)


def _count_connected_islands(nv: int, tris: np.ndarray) -> tuple[int, int]:
    if nv == 0 or len(tris) == 0:
        return 0, 0
    parent = np.arange(nv, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for a, b, c in tris:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra
    tri_counts: Counter[int] = Counter()
    for a in tris[:, 0]:
        tri_counts[find(int(a))] += 1
    return len(tri_counts), sum(1 for cnt in tri_counts.values() if cnt <= 4)


def _non_manifold_edge_ratio(pos: np.ndarray, tris: np.ndarray, eps: float = 1e-4) -> tuple[int, int, float]:
    if len(tris) == 0 or len(pos) == 0:
        return 0, 0, 0.0
    q = np.round(pos / eps).astype(np.int64)
    view = np.ascontiguousarray(q).view(np.dtype((np.void, q.dtype.itemsize * 3))).ravel()
    _, inv = np.unique(view, return_inverse=True)
    wt = inv[tris].astype(np.int64)
    edges = np.vstack([np.sort(wt[:, [0, 1]], axis=1), np.sort(wt[:, [1, 2]], axis=1), np.sort(wt[:, [2, 0]], axis=1)])
    edges = edges[edges[:, 0] != edges[:, 1]]
    if len(edges) == 0:
        return 0, 0, 0.0
    keys = (edges[:, 0] << 32) | edges[:, 1]
    _, counts = np.unique(keys, return_counts=True)
    nm = int((counts > 2).sum())
    tot = int(len(counts))
    return nm, tot, (nm / max(tot, 1)) * 100.0


def _normal_geom_dot_stats(pos: np.ndarray, nor: np.ndarray, tris: np.ndarray) -> tuple[float, float]:
    if len(tris) == 0 or nor is None or len(nor) != len(pos):
        return 1.0, 0.0
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = fl[:, 0] > 1e-10
    if not np.any(valid):
        return 1.0, 0.0
    fn_u = fn[valid] / fl[valid]
    vn = nor[tris[valid]].mean(axis=1)
    vn_u = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
    dots = (fn_u * vn_u).sum(axis=1)
    return float(np.median(dots)), float((dots < 0.0).mean() * 100.0)


# ---------------------------------------------------------------------------
# Rule Engine (20 Deterministic GF2 + Metallic Rules)
# ---------------------------------------------------------------------------

PROFILES = {
    "gf2-hero": {
        "hero_min_tris": 25_000,
        "hero_max_tris": 130_000,
        "hard_max_tris": 300_000,
        "require_core_roles": True,
        "check_eye_stack": True,
        "check_proportions": True,
    },
    "metallic-toon": {
        "hero_min_tris": 10_000,
        "hero_max_tris": 150_000,
        "hard_max_tris": 300_000,
        "require_core_roles": True,
        "check_eye_stack": True,
        "check_proportions": True,
    },
    "part": {
        "hero_min_tris": 1,
        "hero_max_tris": 45_000,
        "hard_max_tris": 150_000,
        "require_core_roles": False,
        "check_eye_stack": False,
        "check_proportions": False,
    },
}


def validate_character(asset: CharacterAsset, profile: str = "gf2-hero", skip_rules: set[str] | None = None) -> dict[str, Any]:
    cfg = PROFILES[profile]
    skip = skip_rules or set()
    findings: list[Finding] = []
    is_metallic_scene = asset.source_kind == "metallic_scene"

    def add(rule: str, severity: str, target: str, metric: str, threshold: str, message: str, fix: str) -> None:
        if rule not in skip:
            findings.append(Finding(rule, severity, target, metric, threshold, message, fix))

    all_geom_parts = [p for p in asset.parts if len(p.positions) > 0 and len(p.indices) > 0]
    active_geom_parts = [p for p in all_geom_parts if p.active]
    char_parts = [p for p in active_geom_parts if p.role not in ("weapon", "emotion")]

    total_tris = sum(len(p.indices) for p in all_geom_parts)
    active_char_tris = sum(len(p.indices) for p in char_parts)
    total_verts = sum(len(p.positions) for p in active_geom_parts)
    metrics: dict[str, Any] = {
        "partCount": len(active_geom_parts),
        "totalPartCount": len(all_geom_parts),
        "materialCount": len([m for m in asset.materials if m.active]) or len({p.material_name for p in active_geom_parts if p.material_name}),
        "textureCount": len(asset.textures),
        "activeVertices": total_verts,
        "totalTriangles": total_tris,
        "activeCharacterTriangles": active_char_tris,
    }

    if active_geom_parts:
        # 1. Scale & Grounding
        if cfg["check_proportions"] and char_parts:
            all_pos = np.vstack([p.positions for p in char_parts])
            finite = np.isfinite(all_pos).all(axis=1)
            if np.any(finite):
                fp = all_pos[finite]
                bmin, bmax = fp.min(axis=0), fp.max(axis=0)
                height = float(bmax[1] - bmin[1])
                width = float(bmax[0] - bmin[0])
                center_x = float(0.5 * (bmin[0] + bmax[0]))
                min_y = float(bmin[1])
                metrics["boundsMeters"] = {
                    "min": [round(float(x), 4) for x in bmin],
                    "max": [round(float(x), 4) for x in bmax],
                    "height": round(height, 4),
                    "width": round(width, 4),
                }
                if height < 0.20 or height > 10.0:
                    add(
                        "scale-meters-height",
                        "error",
                        asset.name,
                        f"height={height:.4f}m",
                        "1.35m..1.90m (meters)",
                        f"Character bounding height {height:.4f}m indicates broken unit scale (cm/mm/100x).",
                        "Apply Scale in DCC and re-export in 1 unit = 1 meter scale (~1.50m–1.75m hero height).",
                    )
                elif height < 1.35 or height > 1.90:
                    add(
                        "scale-meters-height",
                        "warning",
                        asset.name,
                        f"height={height:.3f}m",
                        "1.35m..1.90m",
                        f"Character height {height:.3f}m is outside standard anime hero range (1.35m–1.90m).",
                        "Verify whether Q-style/tall scale is intentional; GF2 hero baseline is ~1.55m–1.70m.",
                    )
                if abs(min_y) > 0.15:
                    add(
                        "scale-meters-height",
                        "warning",
                        asset.name,
                        f"minY={min_y:+.3f}m",
                        "|minY| <= 0.15m",
                        f"Character lowest Y={min_y:+.3f}m is not grounded at Y=0.",
                        "Ground heel/sole to Y=0 in rest pose.",
                    )
                if abs(center_x) > 0.12:
                    add(
                        "symmetry-centering",
                        "warning",
                        asset.name,
                        f"centerX={center_x:+.3f}m",
                        "|centerX| <= 0.12m",
                        f"Character horizontal center X={center_x:+.3f}m is off-axis.",
                        "Center rest-pose character around X=0 for clean symmetry & orthographic bangs shadow framing.",
                    )

        # 2. Node Transform Scale Hygiene
        for p in active_geom_parts:
            abs_s = [abs(x) for x in p.lossy_scale]
            smax, smin = max(abs_s), min(abs_s)
            if smax > 10.0 or smin < 0.05:
                add(
                    "transform-scale-clean",
                    "error",
                    p.name,
                    f"scale=({p.lossy_scale[0]:.3g},{p.lossy_scale[1]:.3g},{p.lossy_scale[2]:.3g})",
                    "0.95..1.05",
                    f"Node '{p.name}' has extreme transform scale (Blender 0.01/100x export bug).",
                    "Apply Scale (Ctrl+A -> Scale) before exporting glTF/GLB so node scale is (1,1,1).",
                )
            elif smax > 1.05 or smin < 0.95:
                add(
                    "transform-scale-clean",
                    "warning",
                    p.name,
                    f"scale=({p.lossy_scale[0]:.3g},{p.lossy_scale[1]:.3g},{p.lossy_scale[2]:.3g})",
                    "0.95..1.05",
                    f"Node '{p.name}' has non-unit scale.",
                    "Freeze node transforms to (1,1,1) in DCC to keep Meshlet quantization and skinning clean.",
                )

        # 3. Triangle Budget
        eval_tris = active_char_tris if profile != "part" else sum(len(p.indices) for p in active_geom_parts)
        if eval_tris > cfg["hard_max_tris"]:
            add(
                "triangle-budget",
                "error",
                asset.name,
                f"tris={eval_tris:,}",
                f"<= {cfg['hard_max_tris']:,}",
                f"Active triangle count {eval_tris:,} exceeds hard real-time ceiling ({cfg['hard_max_tris']:,}).",
                "Retopologize high-poly AI sculpt to hero budget (40k–130k tris) and bake fine texture detail to Normal/ORM.",
            )
        elif eval_tris > cfg["hero_max_tris"]:
            add(
                "triangle-budget",
                "warning",
                asset.name,
                f"tris={eval_tris:,}",
                f"{cfg['hero_min_tris']:,}..{cfg['hero_max_tris']:,}",
                f"Active character triangles {eval_tris:,} exceed recommended {profile} target ({cfg['hero_max_tris']:,}).",
                "Trim over-subdivided interior/hidden triangles while preserving facial and silhouette edge loops.",
            )
        elif eval_tris < cfg["hero_min_tris"] and eval_tris > 0:
            add(
                "triangle-budget",
                "warning",
                asset.name,
                f"tris={eval_tris:,}",
                f">= {cfg['hero_min_tris']:,}",
                f"Active triangles {eval_tris:,} are below {profile} hero detail range.",
                "Add 3D silhouette craft (layered hair strips, real buttons/buckles/cords, folded hems).",
            )

        # 4. Mesh Integrity (NaN/Inf, degenerate triangles, non-manifold edges, tangent frames)
        missing_tangent_parts: list[str] = []
        for p in active_geom_parts:
            bad_pos = not np.isfinite(p.positions).all()
            bad_nor = p.normals is not None and not np.isfinite(p.normals).all()
            bad_uv0 = p.uv0 is not None and not np.isfinite(p.uv0).all()
            if bad_pos or bad_nor or bad_uv0:
                add(
                    "mesh-integrity",
                    "error",
                    p.name,
                    f"nan_inf(pos={bad_pos},nor={bad_nor},uv0={bad_uv0})",
                    "0 NaN/Inf",
                    f"Mesh '{p.name}' contains NaN or Inf vertex attributes.",
                    "Remove invalid vertices/normals/UVs in DCC and re-export.",
                )
                continue
            v0, v1, v2 = p.positions[p.indices[:, 0]], p.positions[p.indices[:, 1]], p.positions[p.indices[:, 2]]
            areas2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
            deg_pct = float((areas2 < 1e-12).mean() * 100.0)
            if deg_pct > 10.0:
                add(
                    "mesh-integrity",
                    "error",
                    p.name,
                    f"degenerate={deg_pct:.2f}%",
                    "<= 2.0%",
                    f"Mesh '{p.name}' has {deg_pct:.2f}% zero-area degenerate triangles.",
                    "Run Degenerate Dissolve / Merge by Distance in Blender and delete slivers.",
                )
            elif deg_pct > 2.0:
                add(
                    "mesh-integrity",
                    "warning",
                    p.name,
                    f"degenerate={deg_pct:.2f}%",
                    "<= 2.0%",
                    f"Mesh '{p.name}' has {deg_pct:.2f}% degenerate triangles.",
                    "Clean zero-area triangles to keep VisibilityBuffer tangent reconstruction stable.",
                )
            if len(p.indices) <= 250_000 and p.role not in ("fur",):
                nm, tot_e, nm_pct = _non_manifold_edge_ratio(p.positions, p.indices)
                if nm_pct > 3.0 and nm > 20:
                    add(
                        "mesh-integrity",
                        "warning",
                        p.name,
                        f"non_manifold={nm}/{tot_e} ({nm_pct:.2f}%)",
                        "<= 3.0%",
                        f"Mesh '{p.name}' has {nm} non-manifold edges ({nm_pct:.2f}%).",
                        "Fix T-junction interior faces and duplicate overlapping shells in DCC.",
                    )
            if p.tangents is None and asset.source_kind in ("glb", "metallic_scene"):
                missing_tangent_parts.append(p.name)
        if missing_tangent_parts:
            add(
                "tangent-frame-mikktspace",
                "warning",
                f"{len(missing_tangent_parts)}/{len(active_geom_parts)} mesh(es)",
                f"missing_TANGENT={len(missing_tangent_parts)}",
                "VEC4 TANGENT exported for normal-mapped glTF meshes",
                f"{len(missing_tangent_parts)} glTF mesh(es) omit explicit VEC4 TANGENT (e.g. {', '.join(missing_tangent_parts[:4])}).",
                "Export Mikktspace tangents in Blender glTF exporter (Data -> Mesh -> Tangents) for deterministic Meshlet tangent frames.",
            )

        # 5. Edge-Length Density Allocation
        role_edges: dict[str, list[np.ndarray]] = {}
        all_edges_list: list[np.ndarray] = []
        for p in char_parts:
            el = _triangle_edge_lengths_mm(p.positions, p.indices)
            if len(el) > 0:
                role_edges.setdefault(p.role, []).append(el)
                all_edges_list.append(el)
        if all_edges_list:
            all_e = np.concatenate(all_edges_list)
            micro_pct = float((all_e < 0.5).mean() * 100.0)
            metrics["medianEdgeMmByRole"] = {
                r: round(float(np.median(np.concatenate(arrs))), 2) for r, arrs in sorted(role_edges.items())
            }
            metrics["microEdgeLt05MmPct"] = round(micro_pct, 2)
            if micro_pct > 15.0:
                add(
                    "density-allocation",
                    "warning",
                    asset.name,
                    f"edges<0.5mm={micro_pct:.1f}%",
                    "<= 15%",
                    f"{micro_pct:.1f}% of edges are sub-0.5mm micro-triangles (hurts Meshlet packing & VBuffer raster occupancy).",
                    "Retopologize overly dense AI sculpt zones; put micro-texture in Normal/ORM and reserve ~3mm edges for hero buttons/cords/face.",
                )
            if "face" in role_edges:
                face_med = float(np.median(np.concatenate(role_edges["face"])))
                if face_med > 8.5:
                    add(
                        "density-allocation",
                        "warning",
                        "face",
                        f"face_med_edge={face_med:.2f}mm",
                        "<= 8.5mm (GF2 ~4.0mm)",
                        f"Face median edge ({face_med:.2f}mm) is too coarse for clean anime shading & blendshapes.",
                        "Increase facial edge-loop density around eyes, nose, lips, and jawline (~3.5–5.5mm).",
                    )
                if "cloth" in role_edges:
                    cloth_med = float(np.median(np.concatenate(role_edges["cloth"])))
                    if face_med > cloth_med * 1.35 and face_med > 6.0:
                        add(
                            "density-allocation",
                            "warning",
                            "face vs cloth",
                            f"face={face_med:.2f}mm > cloth={cloth_med:.2f}mm",
                            "face <= cloth * 1.35",
                            "Polygon density is inverted: clothing is finer than the face.",
                            "Rebalance density toward the face, bangs, and silhouette folds.",
                        )

        # 6. Modular Role Partitioning
        present_roles = {p.role for p in active_geom_parts}
        metrics["presentRoles"] = sorted(present_roles)
        if cfg["require_core_roles"]:
            if len(active_geom_parts) <= 1:
                add(
                    "role-partitioning",
                    "error",
                    asset.name,
                    f"parts={len(active_geom_parts)}",
                    ">= 5 semantic roles (FaceSkin, HairBangs, HairMain, Eye, Cloth)",
                    "Character is a single unpartitioned mesh; Metallic ToonFaceComposite (RayQuery bangs shadow, eye/brow/lash overlay, per-group outlines) cannot activate.",
                    "Split character into dedicated primitives/materials matching Metallic toonSurfaceMask classes (FaceSkin, BodySkin, EyeLiner/Eyebrow/Eyelash, HairBangs, HairMain, Cloth).",
                )
            else:
                missing_roles: list[str] = []
                if "bang" not in present_roles:
                    missing_roles.append("HairBangs")
                if "hair" not in present_roles:
                    missing_roles.append("HairMain")
                if not (present_roles & {"eye_iris", "eye_sclera", "eyebrow", "eyelash"}):
                    missing_roles.append("Eye/Brow/Lash")
                if "face" not in present_roles:
                    missing_roles.append("FaceSkin")
                if "cloth" not in present_roles:
                    missing_roles.append("Cloth/Outfit")
                if missing_roles:
                    sev = "error" if (is_metallic_scene or len(present_roles) <= 2) else "warning"
                    add(
                        "role-partitioning",
                        sev,
                        asset.name,
                        f"present={sorted(present_roles)}",
                        "HairBangs, HairMain, Eye/Brow/Lash, FaceSkin, Cloth",
                        f"Missing core stylized character role(s): {', '.join(missing_roles)}.",
                        "Separate and tag missing roles via distinct materials and Metallic toonSurfaceMask classes.",
                    )

        # 7. Metallic toonSurfaceMask Semantic & Outline Group Contract
        if is_metallic_scene:
            unmarked_stylized: list[str] = []
            bad_detail_outline: list[str] = []
            has_face_sdf = False
            for p in active_geom_parts:
                if p.role in ("weapon", "emotion"):
                    continue
                if p.toon_surface_mask is None:
                    unmarked_stylized.append(p.name)
                    continue
                m = p.toon_surface_mask
                cls = m & TOON_SURFACE_CLASS_MASK
                stylized = (m & TOON_SURFACE_STYLIZED_BIT) != 0
                ogroup = (m >> TOON_SURFACE_OUTLINE_SHIFT) & 0xF
                if not stylized:
                    unmarked_stylized.append(f"{p.name}(mask={m})")
                if cls in (TOON_SURFACE_CLASS_EYE_LINER, TOON_SURFACE_CLASS_EYEBROW, TOON_SURFACE_CLASS_EYELASH) and ogroup != 0:
                    bad_detail_outline.append(f"{p.name}(group={ogroup})")
                if p.role == "face" and p.face_sdf_assigned:
                    has_face_sdf = True
            if unmarked_stylized:
                add(
                    "metallic-toon-surface-mask",
                    "warning",
                    asset.name,
                    f"missing_stylized_bit={len(unmarked_stylized)}",
                    "bit3 (kToonSurfaceStylizedBit=8) set on active character materials",
                    f"{len(unmarked_stylized)} character part(s) omit toonSurfaceMask stylized bit: {', '.join(unmarked_stylized[:4])}.",
                    "Set properties.toonSurfaceMask with bit 3 (0x8) + semantic class (0..7) + outline group (bits 7:4) in *.metallic_scene.json.",
                )
            if bad_detail_outline:
                add(
                    "metallic-toon-surface-mask",
                    "warning",
                    "Eye/Brow/Lash",
                    f"nonzero_outline_group={bad_detail_outline}",
                    "outlineGroupId == 0 on EyeLiner/Eyebrow/Eyelash",
                    "Eye/Brow/Lash overlay surfaces have non-zero outlineGroupId (bits 7:4), which creates harsh artifacts around eyes.",
                    "Keep bits 7:4 == 0 on EyeLiner (mask=11), Eyebrow (mask=12), and Eyelash (mask=13).",
                )
            if "face" in present_roles and not has_face_sdf:
                add(
                    "metallic-toon-surface-mask",
                    "warning",
                    "FaceSkin",
                    "customTexture0(FaceSDF)=missing",
                    "Face SDF assigned to FaceSkin customTexture0",
                    "FaceSkin material has no Face SDF texture bound on customTexture0.",
                    "Bind a Linear Face SDF texture (e.g. HeadSkin_FaceSDF.png) to resources.customTexture0 in ToonHeadSkin.material.",
                )

        # 8. Eye Multi-Layer Stack & Metallic 40mm/48mm Bangs-Overlay Depth-Gap Guard
        if cfg["check_eye_stack"] and ("face" in present_roles or "eye_iris" in present_roles):
            eye_layers = {p.role for p in active_geom_parts if p.role in ("eye_sclera", "eye_iris", "eye_overlay", "eyebrow", "eyelash")}
            metrics["eyeLayers"] = sorted(eye_layers)
            if "eye_iris" in eye_layers and len(eye_layers) < 2:
                add(
                    "eye-layer-stack",
                    "warning",
                    "Eyes",
                    f"layers={sorted(eye_layers)}",
                    ">= 2–3 distinct layers (Eye/Iris + Eyebrow/Eyelash + optional Sclera/Overlay)",
                    f"Eye assembly has only {len(eye_layers)} layer; separate Iris/EyeLiner, Eyebrow, and Eyelash to activate Metallic see-through overlay shading.",
                    "Split EyeLiner/Iris (class 3), Eyebrow (class 4), and Eyelash (class 5) with 1–6mm forward Z offsets.",
                )
            bang_parts = [p for p in active_geom_parts if p.role == "bang"]
            overlay_checks = [
                ("EyeLiner/Iris", [p for p in active_geom_parts if p.role == "eye_iris"], METALLIC_EYE_OVERLAY_MAX_GAP_M),
                ("Eyebrow/Eyelash", [p for p in active_geom_parts if p.role in ("eyebrow", "eyelash")], METALLIC_BROW_LASH_OVERLAY_MAX_GAP_M),
            ]
            if bang_parts:
                bang_pos = np.vstack([p.positions for p in bang_parts])
                face_parts = [p for p in active_geom_parts if p.role == "face"]
                # Infer +Z or -Z facing authoritatively from outward normals on Face / Bangs / Eyes
                fwd_sign = 1.0
                norm_votes: list[float] = []
                for ref_p in active_geom_parts:
                    if ref_p.role in ("face", "bang", "eye_iris", "eyebrow", "eyelash") and ref_p.normals is not None and len(ref_p.normals) > 0:
                        nz = float(np.median(ref_p.normals[:, 2]))
                        if abs(nz) > 0.05:
                            norm_votes.append(nz)
                if norm_votes:
                    fwd_sign = 1.0 if float(np.median(norm_votes)) >= 0.0 else -1.0

                for label, o_parts, max_gap_m in overlay_checks:
                    if not o_parts:
                        continue
                    opos = np.vstack([p.positions for p in o_parts])
                    in_band = (
                        (bang_pos[:, 0] >= float(opos[:, 0].min()) - 0.02)
                        & (bang_pos[:, 0] <= float(opos[:, 0].max()) + 0.02)
                        & (bang_pos[:, 1] >= float(opos[:, 1].min()) - 0.02)
                        & (bang_pos[:, 1] <= float(opos[:, 1].max()) + 0.03)
                    )
                    if np.any(in_band):
                        oz = float(np.median(opos[:, 2]) * fwd_sign)
                        bz_front = float(np.percentile(bang_pos[in_band, 2] * fwd_sign, 85))
                        gap = bz_front - oz
                        metrics[f"bangTo{label.split('/')[0]}GapMeters"] = round(gap, 4)
                        if gap <= 0.0005:
                            add(
                                "eye-layer-stack",
                                "warning",
                                f"HairBangs -> {label}",
                                f"gap={gap*1000:.1f}mm",
                                f"2mm..{max_gap_m*1000:.0f}mm (VisibilityBufferToonOverlayShade limit)",
                                f"HairBangs sit behind or intersect {label} (gap={gap*1000:.1f}mm).",
                                f"Keep HairBangs 5mm–{max_gap_m*1000 - 4:.0f}mm in front of {label} so bangs shadow and see-through overlay both stay clean.",
                            )
                        elif gap > max_gap_m:
                            add(
                                "eye-layer-stack",
                                "warning",
                                f"HairBangs -> {label}",
                                f"gap={gap*1000:.1f}mm",
                                f"<= {max_gap_m*1000:.0f}mm (VisibilityBufferToonOverlayShade maxDepthGapM)",
                                f"HairBangs-to-{label} depth gap ({gap*1000:.1f}mm) exceeds Metallic's VisibilityBufferToonOverlayShade limit ({max_gap_m*1000:.0f}mm); see-through overlay will clip out.",
                                f"Bring inner HairBangs closer to the forehead/brow plane so frontal gap stays within 5mm–{max_gap_m*1000:.0f}mm.",
                            )

        # 9. Cull & Alpha Sub-Part Isolation
        cloth_parts = [p for p in active_geom_parts if p.role == "cloth"]
        if len(cloth_parts) == 1 and len(cloth_parts[0].indices) > 25_000 and cloth_parts[0].cull_mode == "off":
            add(
                "cull-alpha-isolation",
                "warning",
                cloth_parts[0].name,
                f"1 cloth part ({len(cloth_parts[0].indices):,} tris, doubleSided=True)",
                "split thin double-sided flaps from single-sided solid cloth/leather/metal",
                "Entire outfit is merged into one double-sided draw/material.",
                "Split thin flaps (skirts, sleeves, cape lining, lace) from back-culled solid shells (bodice, boots, buttons, leather).",
            )
        for p in active_geom_parts:
            if p.role in ("face", "body") and p.cull_mode == "off":
                add(
                    "cull-alpha-isolation",
                    "warning",
                    p.name,
                    "doubleSided=True on closed skin mesh",
                    "doubleSided=False (Cull Back)",
                    f"Closed skin mesh '{p.name}' enables doubleSided rendering.",
                    "Set features.doubleSided = false on closed FaceSkin/BodySkin materials.",
                )

        # 10. UV0 Quality & xatlas Soup Detection
        for p in active_geom_parts:
            if p.uv0 is None or len(p.uv0) != len(p.positions):
                if p.uses_textures or p.role in ("face", "body", "bang", "hair"):
                    add(
                        "uv0-quality-and-xatlas",
                        "error",
                        p.name,
                        "uv0=missing",
                        "valid UV0 required on textured/hero parts",
                        f"Textured/hero mesh '{p.name}' has no valid UV0 channel.",
                        "Author clean UV0 coordinates in DCC before export.",
                    )
                else:
                    add(
                        "uv0-quality-and-xatlas",
                        "info",
                        p.name,
                        "uv0=missing (untextured procedural material)",
                        "UV0 optional on untextured procedural solids",
                        f"Untextured part '{p.name}' omits UV0 (acceptable for procedural solid shaders).",
                        "Add UV0 only if binding albedo/normal/ORM textures later.",
                    )
                continue
            if p.role in ("face", "body", "bang", "hair") and len(p.indices) >= 100:
                uniq_pos = _quantized_unique_pos_count(p.positions)
                seam_ratio = (len(p.positions) - uniq_pos) / max(uniq_pos, 1)
                n_islands, tiny_islands = _count_connected_islands(len(p.positions), p.indices)
                if p.role == "face" and (seam_ratio > 0.70 or tiny_islands > 25):
                    add(
                        "uv0-quality-and-xatlas",
                        "warning",
                        p.name,
                        f"seam_dup={seam_ratio:.2f}, islands={n_islands}(tiny={tiny_islands})",
                        "seam_dup <= 0.70, tiny_islands <= 25",
                        f"Face mesh '{p.name}' exhibits fragmented xatlas-style UV soup.",
                        "Re-unwrap Face with a continuous front-facing pelted UV island (seams hidden behind hairline/ears).",
                    )
                elif p.role in ("bang", "hair") and p.uv1 is None and (seam_ratio > 1.35 or tiny_islands > 80):
                    add(
                        "uv0-quality-and-xatlas",
                        "warning",
                        p.name,
                        f"seam_dup={seam_ratio:.2f}, tiny_islands={tiny_islands}, uv1=None",
                        "straightened strand strips (or UV1)",
                        f"Hair mesh '{p.name}' has fragmented UVs without a straightened UV1 Angel-Ring layout.",
                        "Straighten hair cards root-to-tip along V in UV0 or dedicated UV1 for continuous anisotropic highlights.",
                    )

        # 11. UV1 Special Channels (Face SDF / Hair Angel Ring)
        for p in active_geom_parts:
            if p.role == "face" and p.uv1 is not None:
                u_min, u_max = float(p.uv1[:, 0].min()), float(p.uv1[:, 0].max())
                v_min, v_max = float(p.uv1[:, 1].min()), float(p.uv1[:, 1].max())
                if u_min < -0.05 or u_max > 1.05 or v_min < -0.05 or v_max > 1.05:
                    add(
                        "uv1-special-channels",
                        "warning",
                        p.name,
                        f"uv1=[{u_min:.2f}..{u_max:.2f}, {v_min:.2f}..{v_max:.2f}]",
                        "[0..1] x [0..1]",
                        f"Face UV1 extends outside [0,1]; clamped Face SDF sampling may streak.",
                        "Fit Face UV1 cleanly inside [0.02, 0.98].",
                    )

        # 12. UV7 Smooth Normals (when authored)
        for p in active_geom_parts:
            if p.uv7 is not None and len(p.uv7) == len(p.positions):
                lens = np.linalg.norm(p.uv7, axis=1)
                bad_pct = float((np.abs(lens - 1.0) > 0.15).mean() * 100.0)
                if bad_pct > 2.0:
                    add(
                        "uv7-smooth-normals",
                        "error",
                        p.name,
                        f"non_unit_uv7={bad_pct:.1f}%",
                        "<= 2% non-unit",
                        f"'{p.name}' has {bad_pct:.1f}% non-unit or zero UV7 smooth normal vectors.",
                        "Re-bake position-welded tangent-space smooth normals as normalized unit vectors.",
                    )

        # 13. Role-Specific Normal Regime (PBR faithful on Body/Cloth vs Stylized Face/Hair)
        for p in active_geom_parts:
            if p.normals is None or len(p.normals) != len(p.positions):
                continue
            med_dot, neg_pct = _normal_geom_dot_stats(p.positions, p.normals, p.indices)
            if p.role in ("body", "cloth", "weapon") and neg_pct > 5.0 and len(p.indices) >= 100:
                add(
                    "normal-regime-by-role",
                    "warning",
                    p.name,
                    f"N·G med={med_dot:.2f}, inverted={neg_pct:.1f}%",
                    "inverted <= 5.0% on PBR body/cloth/weapon",
                    f"PBR mesh '{p.name}' has {neg_pct:.1f}% faces with normals opposing geometric winding.",
                    "Recalculate outward normals in DCC; reserve custom spherical normal editing for Face and single-sided Hair.",
                )

        # 14. Vertex Color Outline Width Sanity (when COLOR_0 is present)
        for p in active_geom_parts:
            if p.colors is None or len(p.colors) != len(p.positions):
                continue
            c = p.colors
            r_span = float(c[:, 0].max() - c[:, 0].min())
            b_mean = float(c[:, 2].mean())
            if p.role in ("face", "bang", "hair") and r_span < 0.05:
                add(
                    "vertex-color-outline-width",
                    "warning",
                    p.name,
                    f"COLOR.r=[{c[:,0].min():.2f}..{c[:,0].max():.2f}] (flat)",
                    "tapered gradient [0..1]",
                    f"'{p.name}' carries COLOR_0 but COLOR.r outline width is completely flat.",
                    "Taper COLOR.r to 0 on inner facial features (nose/lips/eyelids) and hair tips while keeping outer silhouettes at 0.6–1.0.",
                )
            if b_mean < 0.15 and p.role != "fur":
                add(
                    "vertex-color-outline-width",
                    "warning",
                    p.name,
                    f"COLOR.b_mean={b_mean:.2f}",
                    ">= 0.15",
                    f"'{p.name}' has severely crushed COLOR.b AO channel.",
                    "Keep neutral COLOR.b = 1.0 and only darken deep crevices/roots to 0.3–0.6.",
                )

        # 15. Skinning Max-4 Weights & Skeleton Integrity
        skinned_count = 0
        for p in active_geom_parts:
            if not p.is_skinned:
                continue
            skinned_count += 1
            if p.bone_weights is not None and len(p.bone_weights) > 0:
                bw = p.bone_weights
                max_inf = int((bw > 1e-4).sum(axis=1).max())
                if max_inf > 4:
                    add(
                        "skinning-max4-weights",
                        "error",
                        p.name,
                        f"max_influences={max_inf}",
                        "<= 4 bones/vertex",
                        f"Skinned mesh '{p.name}' exceeds GPU 4-bone influence limit (max={max_inf}).",
                        "Limit Total bone weights to 4 per vertex and Normalize All in Blender before export.",
                    )
                bad_w_pct = float((np.abs(bw.sum(axis=1) - 1.0) > 0.02).mean() * 100.0)
                if bad_w_pct > 1.0:
                    add(
                        "skinning-max4-weights",
                        "error",
                        p.name,
                        f"unnormalized_weights={bad_w_pct:.1f}%",
                        "<= 1.0% with |sum-1| > 0.02",
                        f"Skinned mesh '{p.name}' has {bad_w_pct:.1f}% unnormalized skin weights.",
                        "Run Normalize All Weights in DCC and re-export.",
                    )
        metrics["skinnedPartCount"] = skinned_count
        if profile != "part" and asset.skeleton_bone_count is not None:
            metrics["skeletonBoneCount"] = asset.skeleton_bone_count
            if asset.has_head_bone is False:
                add(
                    "skinning-max4-weights",
                    "warning",
                    asset.name,
                    f"bones={asset.skeleton_bone_count}, headBone=missing",
                    "named Head bone present",
                    "Skeleton lacks an identifiable Head bone (required for head-focused orthographic bangs shadow framing & eye optics).",
                    "Ensure the head bone name contains 'Head' in the rig / *.mcchar.json.",
                )

    # 16–18. Texture Resolution Tier, Albedo De-lighting, ORM/RMO Channel Sanity
    seen_tex_keys: set[tuple[str, str]] = set()
    for tx in asset.textures:
        tkey = (Path(tx.name).stem.lower(), tx.slot)
        if tkey in seen_tex_keys:
            continue
        seen_tex_keys.add(tkey)

        if tx.width > 0 and tx.height > 0:
            is_pot = (tx.width & (tx.width - 1) == 0) and (tx.height & (tx.height - 1) == 0)
            if not is_pot:
                add(
                    "texture-resolution-tier",
                    "warning",
                    tx.name,
                    f"{tx.width}x{tx.height}",
                    "power-of-two",
                    f"Texture '{tx.name}' has non-power-of-two dimensions ({tx.width}x{tx.height}).",
                    "Resize to power-of-two (2048/1024/512/256) for clean mip chains and BC7/KTX2 compression.",
                )
            max_dim = max(tx.width, tx.height)
            if max_dim > 4096:
                add(
                    "texture-resolution-tier",
                    "error",
                    tx.name,
                    f"{tx.width}x{tx.height}",
                    "<= 4096 (recommended <= 2048)",
                    f"Texture '{tx.name}' exceeds 4096px hard character texture limit.",
                    "Downscale to 2048x2048 (hero cloth/hair) or 1024x1024 (face/body/weapon).",
                )
            elif max_dim > 2048:
                add(
                    "texture-resolution-tier",
                    "warning",
                    tx.name,
                    f"{tx.width}x{tx.height}",
                    "<= 2048",
                    f"Texture '{tx.name}' ({tx.width}x{tx.height}) exceeds GF2 hero tier (2048px).",
                    "Cap hero cloth/hair at 2048x2048 and put fine lace/cord patterns on dedicated 256px/512px tileable maps.",
                )
            elif tx.slot == "base" and tx.material_role in ("face", "body") and max_dim < 512:
                add(
                    "texture-resolution-tier",
                    "warning",
                    tx.name,
                    f"{tx.width}x{tx.height}",
                    ">= 512 (recommended 1024)",
                    f"Hero {tx.material_role} Albedo '{tx.name}' is under-resolved ({tx.width}x{tx.height}).",
                    "Author Face/Body Albedo at 1024x1024 for crisp makeup and skin tone transitions.",
                )

        if tx.slot == "base" and tx.material_role in ("face", "body") and tx.sample_rgba is not None:
            rgba = tx.sample_rgba
            vis = rgba[:, :, 3] > 0.5
            rgb = rgba[:, :, :3][vis]
            if len(rgb) > 64:
                luma = AP1_LUMA_WEIGHTS[0] * rgb[:, 0] + AP1_LUMA_WEIGHTS[1] * rgb[:, 1] + AP1_LUMA_WEIGHTS[2] * rgb[:, 2]
                non_bg = luma[luma >= 0.008]
                if len(non_bg) > 64:
                    med_luma = float(np.median(non_bg))
                    deep_shadow_pct = float((non_bg < 0.08).mean() * 100.0)
                    if med_luma < 0.35 or deep_shadow_pct > 40.0:
                        add(
                            "albedo-delighting-check",
                            "warning",
                            tx.name,
                            f"median_luma={med_luma:.2f}, dark(<8%)={deep_shadow_pct:.1f}%",
                            "median_luma >= 0.35, dark <= 40%",
                            f"Skin Albedo '{tx.name}' appears heavily darkened or carries baked lighting shadows.",
                            "De-light Albedo to neutral flat illumination and move crevice occlusion to ORM.R (AO) and shader shadow tint.",
                        )

        if tx.slot in ("gltf_orm", "rmo") and tx.sample_rgba is not None:
            rgb = tx.sample_rgba[:, :, :3]
            stds = rgb.reshape(-1, 3).std(axis=0)
            if tx.material_role in ("cloth", "body", "weapon") and float(stds.max()) < 0.005:
                add(
                    "orm-channel-sanity",
                    "warning",
                    tx.name,
                    f"std(R,G,B)=({stds[0]:.4f},{stds[1]:.4f},{stds[2]:.4f})",
                    "max(std) >= 0.005",
                    f"PBR mask texture '{tx.name}' ({tx.slot}) is completely constant/flat (likely dummy placeholder).",
                    "Author real AO / Roughness / Metallic variation matching material semantics (cloth vs leather vs metal).",
                )
            if tx.material_role in ("face", "body"):
                metal_ch = 2 if tx.slot == "gltf_orm" else 1
                metal_pct = float((rgb[:, :, metal_ch] > 0.25).mean() * 100.0)
                if metal_pct > 5.0:
                    ch_name = "B (glTF ORM Metallic)" if metal_ch == 2 else "G (RMO Metallic)"
                    add(
                        "orm-channel-sanity",
                        "warning",
                        tx.name,
                        f"skin_metallic[{ch_name}>0.25]={metal_pct:.1f}%",
                        "<= 5.0% on skin",
                        f"Skin PBR mask '{tx.name}' has {metal_pct:.1f}% high-metallic pixels in {ch_name}.",
                        "Zero out the Metallic channel on bare skin regions.",
                    )

    errors = sum(1 for f in findings if f.severity == "error")
    warnings = sum(1 for f in findings if f.severity == "warning")
    infos = sum(1 for f in findings if f.severity == "info")
    status = "FAIL" if errors > 0 else ("WARN" if warnings > 0 else "PASS")
    score = max(0, 100 - errors * 20 - warnings * 4)

    return {
        "schemaVersion": SCHEMA_VERSION,
        "status": status,
        "score": score,
        "profile": profile,
        "asset": {
            "name": asset.name,
            "sourceKind": asset.source_kind,
            "sourcePath": asset.source_path,
        },
        "summary": {
            "errors": errors,
            "warnings": warnings,
            "infos": infos,
            **metrics,
        },
        "findings": [asdict(f) for f in findings],
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def format_human_report(rep: dict[str, Any]) -> str:
    lines: list[str] = []
    s = rep["summary"]
    lines.append(
        f"=== Metallic / GF2 Toon Character Audit: {rep['asset']['name']} "
        f"[{rep['status']} | score={rep['score']}/100 | profile={rep['profile']}] ==="
    )
    lines.append(f"Source: {rep['asset']['sourceKind']} ({rep['asset']['sourcePath']})")
    lines.append(
        f"Stats : activeParts={s['partCount']}/{s['totalPartCount']}, mats={s['materialCount']}, tex={s['textureCount']}, "
        f"verts={s.get('activeVertices', 0):,}, activeCharTris={s.get('activeCharacterTriangles', 0):,}"
    )
    if "boundsMeters" in s:
        bm = s["boundsMeters"]
        lines.append(f"Bounds: height={bm['height']:.3f}m, width={bm['width']:.3f}m, minY={bm['min'][1]:+.3f}m")
    if "presentRoles" in s:
        lines.append(f"Roles : {', '.join(s['presentRoles'])}")
    if "medianEdgeMmByRole" in s:
        ed = ", ".join(f"{k}={v}mm" for k, v in s["medianEdgeMmByRole"].items())
        lines.append(f"Edges : {ed} (micro<0.5mm={s.get('microEdgeLt05MmPct', 0)}%)")
    lines.append(f"Result: {s['errors']} ERROR, {s['warnings']} WARNING, {s['infos']} INFO")
    for f in rep["findings"]:
        tag = f["severity"].upper()
        lines.append(f"  [{tag:7s}] ({f['rule']}) {f['target']} | {f['metric']} (want: {f['threshold']})")
        lines.append(f"            {f['message']}")
        lines.append(f"            Fix: {f['fix']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        type=Path,
        help="Path to *.metallic_scene.json, .glb, .gltf, .obj, or character asset directory.",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="gf2-hero",
        help="Validation profile thresholds (default: gf2-hero).",
    )
    parser.add_argument(
        "--skip-rule",
        action="append",
        default=[],
        help="Rule ID to skip (may be passed multiple times).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout.")
    parser.add_argument("--report", type=Path, help="Also write JSON report to this file path.")
    parser.add_argument(
        "--fail-on-warn",
        action="store_true",
        help="Exit with code 1 on warnings as well as errors (strict CI gate).",
    )
    args = parser.parse_args(argv)

    tp = args.target.resolve()
    if not tp.exists():
        print(f"[ERROR] Path does not exist: {tp}", file=sys.stderr)
        return 2

    try:
        if tp.is_dir():
            asset = load_directory(tp)
        elif tp.name.endswith(".metallic_scene.json"):
            asset = load_metallic_scene(tp)
        elif tp.suffix.lower() in (".glb", ".gltf"):
            asset = load_glb_or_gltf(tp)
        elif tp.suffix.lower() == ".obj":
            asset = load_obj(tp)
        else:
            print(
                f"[ERROR] Unsupported format '{tp.name}'. Use *.metallic_scene.json, .glb, .gltf, .obj, or a directory.",
                file=sys.stderr,
            )
            return 2
    except Exception as ex:
        print(f"[ERROR] Failed to load target asset: {ex}", file=sys.stderr)
        return 2

    report = validate_character(asset, profile=args.profile, skip_rules=set(args.skip_rule))

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_human_report(report))

    if report["summary"]["errors"] > 0:
        return 1
    if args.fail_on_warn and report["summary"]["warnings"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
