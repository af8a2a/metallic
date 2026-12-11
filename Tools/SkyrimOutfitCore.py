#!/usr/bin/env python3
"""
SkyrimOutfitCore.py — M1 Skyrim SE Outfit Fitting, Embedded-Body Deduplication,
Auto Body Masking, Multi-Layer SDF Anti-Clipping, High-Heel (HH_Offset) Grounding,
and Dual-Track CS PBR (_rmaos) / Legacy Material Conversion Library.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ConvertSkyrimPresetToHeadGlb import (
    compute_mikkt_tangents,
    compute_smooth_normals,
    png_bytes_from_array,
)
from SkyrimBodyCore import (
    BodySlidePreset,
    BsaArchive,
    CanonicalMetricSpace,
    NifRichShape,
    NifShaderInfo,
    OspSliderSet,
    apply_weight_and_trip,
    evaluate_osp_preset_on_shape,
    parse_bodyslide_preset,
    parse_nif_full,
    parse_osp,
    parse_trip_tri,
)


# ---------------------------------------------------------------------------
# Extended glTF 2.0 (.glb) Writer with Full ORM + Emissive + Texture Dedup
# ---------------------------------------------------------------------------

@dataclass
class PbrGlbPart:
    node_name: str
    material_name: str
    verts: np.ndarray            # (V, 3) float32
    normals: np.ndarray          # (V, 3) float32
    tangents: np.ndarray         # (V, 4) float32
    uvs: np.ndarray              # (V, 2) float32
    tris: np.ndarray             # (T, 3) uint32
    base_color_png: bytes | None = None
    normal_png: bytes | None = None
    orm_png: bytes | None = None          # R=AO, G=Roughness, B=Metallic
    emissive_png: bytes | None = None
    base_color_factor: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic_factor: float = 1.0
    roughness_factor: float = 1.0
    emissive_factor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    occlusion_strength: float = 1.0
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False


def write_pbr_glb(path: Path, parts: list[PbrGlbPart]) -> list[str]:
    """Write a self-contained glTF 2.0 .glb with full ORM, Normal, Emissive & PNG dedup. Returns ordered material names."""
    bin_chunks = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    png_hash_to_tex: dict[str, int] = {}

    def append_bytes(data: bytes, target: int | None = None) -> int:
        pad = (4 - (len(bin_chunks) % 4)) % 4
        if pad:
            bin_chunks.extend(b"\x00" * pad)
        offset = len(bin_chunks)
        bin_chunks.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def append_accessor(arr: np.ndarray, comp_type: int, acc_type: str, target: int, with_minmax: bool = False) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        bv_idx = append_bytes(raw, target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(len(arr)),
            "type": acc_type,
        }
        if with_minmax and len(arr) > 0:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def append_texture(png_data: bytes) -> int:
        h = hashlib.sha256(png_data).hexdigest()
        if h in png_hash_to_tex:
            return png_hash_to_tex[h]
        bv_idx = append_bytes(png_data, target=None)
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        tex_idx = len(textures)
        textures.append({"source": img_idx, "sampler": 0})
        png_hash_to_tex[h] = tex_idx
        return tex_idx

    mat_name_to_idx: dict[str, int] = {}
    mat_order: list[str] = []

    for part in parts:
        if len(part.tris) == 0 or len(part.verts) == 0:
            continue
        if part.material_name not in mat_name_to_idx:
            pbr_mr: dict[str, Any] = {
                "baseColorFactor": [float(x) for x in part.base_color_factor],
                "metallicFactor": float(part.metallic_factor),
                "roughnessFactor": float(part.roughness_factor),
            }
            if part.base_color_png is not None:
                pbr_mr["baseColorTexture"] = {"index": append_texture(part.base_color_png)}
            if part.orm_png is not None:
                orm_tex = append_texture(part.orm_png)
                pbr_mr["metallicRoughnessTexture"] = {"index": orm_tex}
            else:
                orm_tex = None

            mat: dict[str, Any] = {
                "name": part.material_name,
                "pbrMetallicRoughness": pbr_mr,
                "doubleSided": bool(part.double_sided),
            }
            if part.normal_png is not None:
                mat["normalTexture"] = {"index": append_texture(part.normal_png)}
            if orm_tex is not None:
                mat["occlusionTexture"] = {"index": orm_tex, "strength": float(part.occlusion_strength)}
            if part.emissive_png is not None:
                mat["emissiveTexture"] = {"index": append_texture(part.emissive_png)}
                mat["emissiveFactor"] = [float(x) for x in part.emissive_factor]
            elif any(c > 1e-4 for c in part.emissive_factor):
                mat["emissiveFactor"] = [float(x) for x in part.emissive_factor]
            if part.alpha_mode != "OPAQUE":
                mat["alphaMode"] = part.alpha_mode
                if part.alpha_mode == "MASK":
                    mat["alphaCutoff"] = float(part.alpha_cutoff)

            mat_name_to_idx[part.material_name] = len(materials)
            mat_order.append(part.material_name)
            materials.append(mat)
        mat_idx = mat_name_to_idx[part.material_name]

        pos_acc = append_accessor(part.verts.astype(np.float32), 5126, "VEC3", 34962, with_minmax=True)
        nrm_acc = append_accessor(part.normals.astype(np.float32), 5126, "VEC3", 34962)
        tan_acc = append_accessor(part.tangents.astype(np.float32), 5126, "VEC4", 34962)
        uv_acc = append_accessor(part.uvs.astype(np.float32), 5126, "VEC2", 34962)
        idx_acc = append_accessor(part.tris.reshape(-1).astype(np.uint32), 5125, "SCALAR", 34963)

        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": part.node_name,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": pos_acc,
                            "NORMAL": nrm_acc,
                            "TANGENT": tan_acc,
                            "TEXCOORD_0": uv_acc,
                        },
                        "indices": idx_acc,
                        "material": mat_idx,
                    }
                ],
            }
        )
        nodes.append({"name": part.node_name, "mesh": mesh_idx})

    pad = (4 - (len(bin_chunks) % 4)) % 4
    if pad:
        bin_chunks.extend(b"\x00" * pad)

    gltf = {
        "asset": {"version": "2.0", "generator": "Metallic SkyrimOutfitCore.py"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "textures": textures,
        "images": images,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (4 - (len(json_bytes) % 4)) % 4
    if jpad:
        json_bytes += b" " * jpad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)
    return mat_order


# ---------------------------------------------------------------------------
# Embedded Body / Virtual Collision Proxy Classification
# ---------------------------------------------------------------------------

VIRTUAL_PROXY_KEYWORDS = (
    "virtualbody",
    "virtualcbbe",
    "vcbbe",
    "virtualground",
    "collision body",
    "collisionbody",
    "colbody",
    "femcol",
    "hdtsmp",
    "smpcol",
)

EMBEDDED_BODY_EXACT_NAMES = {
    "3ba",
    "3ba_anus",
    "3ba_vagina",
    "3ba ref",
    "cbbe",
    "cbbe body",
    "hands",
    "arthands",
    "body",
    "baseshape",
    "femalebody",
    "femalehands",
}


def classify_outfit_shape(shape: NifRichShape, hh_offset: float = 0.0) -> str:
    """
    Classify a shape inside a Skyrim outfit NIF:
      - 'virtual_proxy' : Invisible HDT-SMP collision/ground proxy -> ALWAYS drop
      - 'highheel_feet' : Posed high-heel replacement feet inside open-toe shoe NIF -> weld & shade with pure skin
      - 'embedded_body' : Embedded reference body/hands/genitals duplicate -> drop (deduplicate!)
      - 'garment'       : Actual clothing / armor / accessory geometry -> keep & fit!
    """
    nm = shape.name.strip().lower()
    t0 = (shape.textures[0] if shape.textures else "").strip().lower().replace("/", "\\")

    # 1. Virtual collision proxies (always invisible in Skyrim)
    if any(k in nm for k in VIRTUAL_PROXY_KEYWORDS):
        return "virtual_proxy"
    if not t0 and (len(shape.tris) <= 8 or any(bp == 52 for _, bp in shape.dismember_partitions)):
        return "virtual_proxy"

    # 2. High-heel replacement feet (open-toe high heels like Fawnia Shoes)
    is_feet_ref = (nm in ("feet", "femalefeet", "cbbe feet") or ("feet" in nm and "femalebody" in t0))
    if is_feet_ref:
        min_z = float(shape.verts[:, 2].min()) if len(shape.verts) > 0 else 0.0
        if hh_offset > 0.5 or min_z < -1.0:
            return "highheel_feet"
        return "embedded_body"

    # 3. Embedded reference body / hands / anatomy
    if nm in EMBEDDED_BODY_EXACT_NAMES:
        return "embedded_body"
    if any(k in t0 for k in ("femalebody_1.dds", "femalebody_etc", "femalehands_1.dds", "unibody\\uni_d.dds")):
        # Double-check it's not a custom outfit texture using body path
        return "embedded_body"

    return "garment"


# ---------------------------------------------------------------------------
# Dual-Track Material & Texture Converter (CS PBR _rmaos + Legacy _d/_n/_m/_g)
# ---------------------------------------------------------------------------

@dataclass
class ResolvedOutfitMaterial:
    name: str
    track: str                         # "cs_pbr" or "legacy"
    base_color_png: bytes
    normal_png: bytes | None
    orm_png: bytes                     # glTF ORM: R=AO, G=Roughness, B=Metallic
    emissive_png: bytes | None = None
    emissive_factor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = True
    is_sheer_or_cutout: bool = False


class SkyrimOutfitMaterialResolver:
    """
    Resolves Skyrim outfit materials with automatic priority:
      1. Community Shaders PBR (PBRNifPatcher/*.json + textures/PBR/.../_rmaos.dds + _n.dds)
      2. Classic loose DDS textures across active outfit/Xtudo 4K patch mods
      3. Packed .bsa archives (via SkyrimBodyCore.BsaArchive)
    """

    def __init__(self, mods_root: Path, search_mod_dirs: list[Path], tex_size: int = 2048):
        self.mods_root = mods_root
        self.search_mod_dirs = [d for d in search_mod_dirs if d.exists()]
        self.tex_size = int(tex_size)
        self._pbr_index: dict[str, tuple[Path, dict[str, Any]]] = {}  # lower_tex_stem -> (mod_dir, pbr_json_entry)
        self._bsas: list[BsaArchive] = []
        self._cache: dict[str, ResolvedOutfitMaterial] = {}
        self._build_indices()

    def _build_indices(self) -> None:
        for md in self.search_mod_dirs:
            # Index CS PBRNifPatcher JSON metadata
            pbr_root = md / "PBRNifPatcher"
            if pbr_root.exists():
                for jp in sorted(pbr_root.rglob("*.json")):
                    try:
                        data = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
                        entries = data if isinstance(data, list) else [data]
                        for ent in entries:
                            if not isinstance(ent, dict) or "texture" not in ent:
                                continue
                            key = str(ent["texture"]).strip().lower().replace("/", "\\").lstrip("\\")
                            if key.endswith(".dds"):
                                key = key[:-4]
                            if key not in self._pbr_index:
                                self._pbr_index[key] = (md, ent)
                    except Exception:
                        pass
            # Index any .bsa archives in mod folder
            for bp in sorted(md.glob("*.bsa")):
                try:
                    self._bsas.append(BsaArchive(bp))
                except Exception:
                    pass

    def _open_dds(self, rel_path: str) -> Image.Image | None:
        norm = rel_path.strip().replace("/", "\\").lstrip("\\")
        if not norm:
            return None
        if not norm.lower().startswith("textures\\"):
            norm = "textures\\" + norm

        # 1. Search explicit mod dirs in priority order (PBR / Xtudo 4K patches first!)
        for md in self.search_mod_dirs:
            p = md / norm
            if p.exists():
                return Image.open(p)
            # Case-insensitive fallback inside mod textures folder
            p_low = norm.lower()
            if (md / "textures").exists():
                for cand in (md / "textures").rglob(Path(norm).name):
                    if str(cand.relative_to(md)).lower() == p_low:
                        return Image.open(cand)

        # 2. Search BSA archives
        for bsa in self._bsas:
            if bsa.has(norm):
                try:
                    return Image.open(io.BytesIO(bsa.read_bytes(norm)))
                except Exception:
                    pass
        return None

    def _resize(self, im: Image.Image) -> Image.Image:
        w, h = im.size
        max_dim = max(w, h)
        if max_dim > self.tex_size:
            scale = self.tex_size / float(max_dim)
            nw = max(4, int(round(w * scale)))
            nh = max(4, int(round(h * scale)))
            return im.resize((nw, nh), Image.Resampling.LANCZOS)
        return im

    def _determine_alpha(self, shader: NifShaderInfo, base_im: Image.Image) -> tuple[str, float, bool]:
        if not shader.has_alpha_prop:
            return "OPAQUE", 0.5, False
        # NiAlphaProperty flags: bit 0 = alpha blend, bit 9 (0x200) = alpha test
        has_test = bool(shader.alpha_flags & 0x200)
        has_blend = bool(shader.alpha_flags & 0x001)
        cutoff = float(np.clip(shader.alpha_threshold / 255.0, 0.05, 0.90))
        if has_test:
            # Prefer crisp MASK for visibility-buffer deferred compatibility (e.g. leaves, sheer mesh!)
            return "MASK", max(cutoff, 0.25 if cutoff < 0.15 else cutoff), True
        if has_blend:
            # Check if alpha channel actually has partial transparency
            if "A" in base_im.getbands():
                a_arr = np.asarray(base_im.getchannel("A"), dtype=np.float32) / 255.0
                if float(np.percentile(a_arr, 5)) < 0.95:
                    return "MASK", 0.35, True
        return "OPAQUE", 0.5, False

    def resolve(self, shader: NifShaderInfo, fallback_name: str) -> ResolvedOutfitMaterial:
        t0_raw = (shader.textures[0] if len(shader.textures) > 0 else "").strip().replace("/", "\\").lstrip("\\")
        t1_raw = (shader.textures[1] if len(shader.textures) > 1 else "").strip().replace("/", "\\").lstrip("\\")
        t2_raw = (shader.textures[2] if len(shader.textures) > 2 else "").strip().replace("/", "\\").lstrip("\\")
        t5_raw = (shader.textures[5] if len(shader.textures) > 5 else "").strip().replace("/", "\\").lstrip("\\")

        cache_key = f"{t0_raw.lower()}|{shader.has_alpha_prop}|{shader.alpha_flags}|{shader.alpha_threshold}|{shader.double_sided}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Normalize key for CS PBR lookup: strip leading "textures\" and trailing ".dds"
        stem_key = t0_raw.lower()
        if stem_key.startswith("textures\\"):
            stem_key = stem_key[len("textures\\") :]
        if stem_key.endswith(".dds"):
            stem_key = stem_key[:-4]

        # Note: ".dds" was already stripped above; use .name (NOT .stem!) so filenames
        # containing dots such as "AnyConv.com__DSB-H-LeftBoot" do not collide to "anyconv"!
        mat_label = Path(stem_key).name if stem_key else fallback_name
        mat_label = "".join(c if (c.isalnum() or c in "_-") else "_" for c in mat_label)

        # ---- Track 1: Community Shaders PBR (PBRNifPatcher + _rmaos.dds) ----
        if stem_key in self._pbr_index:
            pbr_mod, pbr_meta = self._pbr_index[stem_key]
            pbr_base = pbr_mod / "textures" / "PBR" / (stem_key + ".dds")
            pbr_nrm = pbr_mod / "textures" / "PBR" / (stem_key + "_n.dds")
            pbr_rmaos = pbr_mod / "textures" / "PBR" / (stem_key + "_rmaos.dds")
            pbr_em = pbr_mod / "textures" / "PBR" / (stem_key + "_e.dds")

            if pbr_base.exists() and pbr_rmaos.exists():
                base_im = self._resize(Image.open(pbr_base))
                alpha_mode, alpha_cutoff, is_cutout = self._determine_alpha(shader, base_im)
                if alpha_mode != "OPAQUE":
                    base_arr = np.asarray(base_im.convert("RGBA"), dtype=np.float32) / 255.0
                    base_png = png_bytes_from_array(base_arr, "RGBA")
                else:
                    base_arr = np.asarray(base_im.convert("RGB"), dtype=np.float32) / 255.0
                    base_png = png_bytes_from_array(base_arr, "RGB")

                # Swizzle CS RMAOS (R=Roughness, G=Metallic, B=AO, A=Spec) -> glTF ORM (R=AO, G=Roughness, B=Metallic)
                rmaos_im = self._resize(Image.open(pbr_rmaos).convert("RGBA"))
                rmaos = np.asarray(rmaos_im, dtype=np.float32) / 255.0
                r_scale = float(pbr_meta.get("roughness_scale", 1.0))
                ao = np.clip(rmaos[..., 2], 0.15, 1.0)
                rough = np.clip(rmaos[..., 0] * r_scale, 0.06, 0.98)
                metal = np.clip(rmaos[..., 1], 0.0, 1.0)
                orm_png = png_bytes_from_array(np.stack([ao, rough, metal], axis=-1), "RGB")

                nrm_png = None
                if pbr_nrm.exists():
                    nim = self._resize(Image.open(pbr_nrm).convert("RGB"))
                    narr = np.asarray(nim, dtype=np.float32) / 255.0
                    nrm_png = png_bytes_from_array(narr, "RGB")

                em_png = None
                em_fac = (0.0, 0.0, 0.0)
                if pbr_meta.get("emissive", False) and pbr_em.exists():
                    eim = self._resize(Image.open(pbr_em).convert("RGB"))
                    em_png = png_bytes_from_array(np.asarray(eim, dtype=np.float32) / 255.0, "RGB")
                    em_fac = (1.0, 1.0, 1.0)

                res = ResolvedOutfitMaterial(
                    name=f"PBR_{mat_label}",
                    track="cs_pbr",
                    base_color_png=base_png,
                    normal_png=nrm_png,
                    orm_png=orm_png,
                    emissive_png=em_png,
                    emissive_factor=em_fac,
                    alpha_mode=alpha_mode,
                    alpha_cutoff=alpha_cutoff,
                    double_sided=bool(shader.double_sided or is_cutout),
                    is_sheer_or_cutout=is_cutout,
                )
                self._cache[cache_key] = res
                return res

        # ---- Track 2: Classic Skyrim Legacy BSLightingShaderProperty (_d / _n / _m / _g) ----
        base_im = self._open_dds(t0_raw)
        if base_im is None:
            base_im = Image.fromarray(np.full((64, 64, 3), 140, dtype=np.uint8))
        base_im = self._resize(base_im)
        alpha_mode, alpha_cutoff, is_cutout = self._determine_alpha(shader, base_im)

        if alpha_mode != "OPAQUE":
            base_arr = np.asarray(base_im.convert("RGBA"), dtype=np.float32) / 255.0
            base_png = png_bytes_from_array(base_arr, "RGBA")
        else:
            base_arr = np.asarray(base_im.convert("RGB"), dtype=np.float32) / 255.0
            base_png = png_bytes_from_array(base_arr, "RGB")

        h_out, w_out = base_arr.shape[:2]

        # Normal map + Skyrim specular mask in Alpha channel of _n.dds!
        nrm_im = self._open_dds(t1_raw)
        spec_alpha = np.full((h_out, w_out), 0.35, dtype=np.float32)
        nrm_png = None
        if nrm_im is not None:
            nrm_im = self._resize(nrm_im)
            if "A" in nrm_im.getbands():
                sa = nrm_im.getchannel("A").resize((w_out, h_out), Image.Resampling.LANCZOS)
                spec_alpha = np.asarray(sa, dtype=np.float32) / 255.0
            narr = np.asarray(nrm_im.convert("RGB"), dtype=np.float32) / 255.0
            nrm_png = png_bytes_from_array(narr, "RGB")

        # Environment / Metallic mask (_m.dds in texture slot 5)
        env_im = self._open_dds(t5_raw) if t5_raw else None
        if env_im is not None:
            em_l = env_im.convert("L").resize((w_out, h_out), Image.Resampling.LANCZOS)
            env_mask = np.asarray(em_l, dtype=np.float32) / 255.0
        else:
            env_mask = np.zeros((h_out, w_out), dtype=np.float32)

        # Physically grounded heuristic from Skyrim glossiness + specular alpha + env mask:
        # Leather/cloth -> roughness 0.42..0.82, metal trim (bright _m & _n.A) -> metallic 0.6..0.95
        gloss_norm = float(np.clip(np.log2(max(shader.glossiness, 2.0)) / 8.0, 0.15, 0.95))
        spec_scale = float(np.clip(shader.specular_strength, 0.15, 1.5))
        eff_spec = np.clip(spec_alpha * min(spec_scale, 1.2), 0.0, 1.0)
        rough = np.clip(0.86 - 0.52 * eff_spec - 0.12 * gloss_norm, 0.16, 0.90)

        if shader.has_env_map and env_im is not None:
            metal = np.clip((env_mask - 0.38) / 0.38, 0.0, 1.0)
            rough = np.where(metal > 0.5, np.minimum(rough, 0.36), rough)
        else:
            # Subtle dielectric-vs-metal detection when bright metallic hardware appears on specular map
            luma = 0.299 * base_arr[..., 0] + 0.587 * base_arr[..., 1] + 0.114 * base_arr[..., 2]
            metal = np.where((eff_spec > 0.78) & (luma > 0.42), np.clip((eff_spec - 0.75) * 3.0, 0.0, 0.85), 0.0).astype(np.float32)

        # Gentle micro-AO from albedo/spec folds (keeps fabric folds grounded without crushing dark leather)
        ao = np.clip(0.86 + 0.14 * np.sqrt(np.clip(spec_alpha, 0.0, 1.0)), 0.82, 1.0).astype(np.float32)
        orm_png = png_bytes_from_array(np.stack([ao, rough, metal], axis=-1), "RGB")

        # Glow / Emissive (_g.dds in slot 2)
        em_png = None
        em_fac = (0.0, 0.0, 0.0)
        if t2_raw and shader.emissive_mult > 0.05:
            gim = self._open_dds(t2_raw)
            if gim is not None:
                gim = self._resize(gim.convert("RGB"))
                em_png = png_bytes_from_array(np.asarray(gim, dtype=np.float32) / 255.0, "RGB")
                em_fac = tuple(float(c * shader.emissive_mult) for c in shader.emissive_color)

        res = ResolvedOutfitMaterial(
            name=f"Leg_{mat_label}",
            track="legacy",
            base_color_png=base_png,
            normal_png=nrm_png,
            orm_png=orm_png,
            emissive_png=em_png,
            emissive_factor=em_fac,
            alpha_mode=alpha_mode,
            alpha_cutoff=alpha_cutoff,
            double_sided=bool(shader.double_sided or is_cutout),
            is_sheer_or_cutout=is_cutout,
        )
        self._cache[cache_key] = res
        return res


# ---------------------------------------------------------------------------
# Multi-Layer SDF Anti-Clipping & Rigid Accessory Preservation
# ---------------------------------------------------------------------------

def fit_garment_layer_to_surface(
    verts_m: np.ndarray,
    tris: np.ndarray,
    obstacle_verts_m: np.ndarray,
    obstacle_normals: np.ndarray,
    min_clearance_m: float = 0.0014,
    max_capture_dist_m: float = 0.020,
    max_penetration_m: float = 0.018,
    smooth_iters: int = 4,
    rigid_vert_threshold: int = 450,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Push penetrating garment vertices outward past an obstacle surface (body + inner layers)
    with delta-only Laplacian smoothing so cloth conforms without kinks, while translating
    small rigid accessory components (gems/buckles/medallions) rigidly without squashing.
    """
    v_out = verts_m.astype(np.float64).copy()
    if len(v_out) == 0 or len(obstacle_verts_m) == 0:
        return verts_m.astype(np.float32), {"prePenetrating": 0, "postPenetrating": 0, "maxPushMm": 0.0}

    tree = cKDTree(obstacle_verts_m.astype(np.float64))

    # Position-weld garment topology for component analysis and smooth Laplacian delta blending
    quant = np.round(v_out * 20000.0).astype(np.int64)
    _, inv = np.unique(quant, axis=0, return_inverse=True)
    nu = int(inv.max()) + 1
    wt = inv[tris]
    e0 = np.concatenate([wt[:, 0], wt[:, 1], wt[:, 2], wt[:, 1], wt[:, 2], wt[:, 0]])
    e1 = np.concatenate([wt[:, 1], wt[:, 2], wt[:, 0], wt[:, 0], wt[:, 1], wt[:, 2]])
    adj = csr_matrix((np.ones(len(e0), dtype=np.float64), (e0, e1)), shape=(nu, nu))
    adj.sum_duplicates()
    adj.data[:] = 1.0
    deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
    nc, comp_labels = connected_components(adj, directed=False)

    # Evaluate signed distance to closest obstacle vertex
    dists, nn = tree.query(v_out)
    p_ref = obstacle_verts_m[nn].astype(np.float64)
    n_ref = obstacle_normals[nn].astype(np.float64)
    signed_d = np.sum((v_out - p_ref) * n_ref, axis=1)

    # Genuine near-surface penetrations (ignore far loose hems/straps and deep opposite-side folds)
    pen_mask = (dists < max_capture_dist_m) & (signed_d > -max_penetration_m) & (signed_d < min_clearance_m)
    pre_pen = int(pen_mask.sum())
    if pre_pen == 0:
        return verts_m.astype(np.float32), {"prePenetrating": 0, "postPenetrating": 0, "maxPushMm": 0.0, "rigidComponents": 0}

    raw_push = np.zeros_like(v_out)
    need = np.where(pen_mask, min_clearance_m - signed_d, 0.0)
    raw_push = n_ref * need[:, None]

    # Identify small rigid components (compact buckles, gems, buttons) -> rigid translation
    final_push = np.zeros_like(v_out)
    deform_mask = np.ones(len(v_out), dtype=bool)
    rigid_count = 0

    for ci in range(nc):
        u_in = np.nonzero(comp_labels == ci)[0]
        if len(u_in) == 0:
            continue
        v_mask = comp_labels[inv] == ci
        v_pts = v_out[v_mask]
        extent = float(np.linalg.norm(v_pts.max(axis=0) - v_pts.min(axis=0)))
        if len(u_in) <= rigid_vert_threshold and extent < 0.14:
            deform_mask[v_mask] = False
            pen_in_comp = pen_mask & v_mask
            if np.any(pen_in_comp):
                # Rigidly translate entire component along average outward normal by max needed depth
                avg_n = n_ref[pen_in_comp].mean(axis=0)
                avg_n /= max(float(np.linalg.norm(avg_n)), 1e-8)
                max_need = float(need[pen_in_comp].max())
                final_push[v_mask] = avg_n * max_need
                rigid_count += 1

    # Delta-only Laplacian smoothing on deformable cloth shells (never pulls non-penetrating cloth inward!)
    if np.any(deform_mask & pen_mask):
        u_push = np.zeros((nu, 3), dtype=np.float64)
        u_cnt = np.zeros(nu, dtype=np.float64)
        np.add.at(u_push, inv, np.where(deform_mask[:, None], raw_push, 0.0))
        np.add.at(u_cnt, inv, 1.0)
        u_push /= np.maximum(u_cnt[:, None], 1.0)
        u_raw = u_push.copy()
        u_raw_mag = np.linalg.norm(u_raw, axis=1)

        cur = u_push.copy()
        for _ in range(smooth_iters):
            nbr_avg = (adj @ cur) / deg[:, None]
            cur = 0.55 * cur + 0.45 * nbr_avg
            # Enforce minimum outward push on originally penetrating vertices so zero poke-through returns!
            cur_mag = np.linalg.norm(cur, axis=1)
            boost = u_raw_mag > (cur_mag + 1e-7)
            if np.any(boost):
                cur[boost] = np.where(
                    cur_mag[boost, None] > 1e-7,
                    cur[boost] * (u_raw_mag[boost, None] / np.maximum(cur_mag[boost, None], 1e-7)),
                    u_raw[boost],
                )
        cloth_push = cur[inv]
        final_push[deform_mask] = cloth_push[deform_mask]

    v_out += final_push

    # Post-fit audit
    dists2, nn2 = tree.query(v_out)
    sd2 = np.sum((v_out - obstacle_verts_m[nn2].astype(np.float64)) * obstacle_normals[nn2].astype(np.float64), axis=1)
    post_pen = int(((dists2 < max_capture_dist_m) & (sd2 > -max_penetration_m) & (sd2 < min_clearance_m * 0.5)).sum())
    max_push_mm = float(np.linalg.norm(final_push, axis=1).max() * 1e3)
    return v_out.astype(np.float32), {
        "prePenetrating": pre_pen,
        "postPenetrating": post_pen,
        "maxPushMm": round(max_push_mm, 3),
        "rigidComponents": rigid_count,
    }


# ---------------------------------------------------------------------------
# Automatic Body Mask (Per-Triangle Skin Hiding with 2-Ring Interior Safety Margin)
# ---------------------------------------------------------------------------

def compute_body_visibility_mask(
    body_verts_m: np.ndarray,
    body_normals: np.ndarray,
    body_tris: np.ndarray,
    opaque_garment_verts_m: np.ndarray,
    opaque_garment_normals: np.ndarray,
    erode_rings: int = 2,
    max_cover_dist_m: float = 0.024,
    hide_all: bool = False,
) -> np.ndarray:
    """
    Compute boolean triangle KEEP mask (True = visible skin, False = hidden under opaque clothing).
    Applies N-ring topological erosion on the occluded vertex set so necklines, armholes, cuffs,
    and skirt edges NEVER expose accidental missing-skin gaps!
    """
    ntris = len(body_tris)
    if hide_all or ntris == 0:
        return np.zeros(ntris, dtype=bool)
    if len(opaque_garment_verts_m) == 0:
        return np.ones(ntris, dtype=bool)

    # Weld body vertices so erosion traverses UV seams cleanly
    quant = np.round(body_verts_m.astype(np.float64) * 20000.0).astype(np.int64)
    _, inv = np.unique(quant, axis=0, return_inverse=True)
    nu = int(inv.max()) + 1
    wt = inv[body_tris]
    e0 = np.concatenate([wt[:, 0], wt[:, 1], wt[:, 2], wt[:, 1], wt[:, 2], wt[:, 0]])
    e1 = np.concatenate([wt[:, 1], wt[:, 2], wt[:, 0], wt[:, 0], wt[:, 1], wt[:, 2]])
    adj = csr_matrix((np.ones(len(e0), dtype=np.uint8), (e0, e1)), shape=(nu, nu))

    # Query closest opaque garment point to each body vertex
    gtree = cKDTree(opaque_garment_verts_m.astype(np.float64))
    dists, nn = gtree.query(body_verts_m.astype(np.float64))
    delta = opaque_garment_verts_m[nn].astype(np.float64) - body_verts_m.astype(np.float64)
    bn = body_normals.astype(np.float64)
    gn = opaque_garment_normals[nn].astype(np.float64)

    normal_proj = np.sum(delta * bn, axis=1)
    tangential = np.linalg.norm(delta - normal_proj[:, None] * bn, axis=1)
    # Vertex is covered if an opaque garment sits just outside it (within 24mm, tangential < 11mm)
    # and is not strictly facing opposite on the far side of a thin limb
    v_covered = (dists < max_cover_dist_m) & (normal_proj > -0.004) & (tangential < 0.012) & (np.sum(bn * gn, axis=1) > -0.35)

    # Project covered flags to welded vertices (conservative: all dupes covered -> covered)
    u_uncovered = np.zeros(nu, dtype=bool)
    np.logical_or.at(u_uncovered, inv, ~v_covered)
    u_covered = ~u_uncovered

    # Erode covered region by `erode_rings` topological rings to keep a rock-solid border under every hem!
    for _ in range(max(0, erode_rings)):
        if not np.any(u_covered):
            break
        u_not = (~u_covered).astype(np.int32)
        nbr_not = (adj @ u_not) > 0
        u_covered = u_covered & (~nbr_not)

    # Hide a triangle ONLY when all 3 of its vertices are strictly inside the eroded covered interior
    tri_covered = u_covered[inv[body_tris[:, 0]]] & u_covered[inv[body_tris[:, 1]]] & u_covered[inv[body_tris[:, 2]]]
    return ~tri_covered


# ---------------------------------------------------------------------------
# Dual-Source Outfit Piece Loader (ZARD TRIP OR BodySlide OSP/OSD)
# ---------------------------------------------------------------------------

@dataclass
class LoadedOutfitShape:
    piece_name: str
    slot_id: str
    layer: int
    role: str                    # "garment" | "highheel_feet"
    shape: NifRichShape
    verts_sky: np.ndarray        # (V, 3) float32 morphed Skyrim space
    verts_m: np.ndarray          # (V, 3) float32 canonical metric glTF space
    normals_m: np.ndarray        # (V, 3) float32
    tris: np.ndarray             # (T, 3) uint32
    hh_offset_sky: float


def load_outfit_piece_osp(
    osp_path: Path,
    slider_set_name: str,
    shapedata_roots: list[Path],
    preset: BodySlidePreset | None,
    actor_weight: float,
    slider_overrides: dict[str, float],
    metric_space: CanonicalMetricSpace,
    slot_id: str,
    layer: int,
    active_zaps: set[str] | None = None,
) -> tuple[list[LoadedOutfitShape], float, dict[str, int]]:
    """Load and morph one BodySlide SliderSet (.osp + .osd + Preset XML) into canonical metric space."""
    sets = parse_osp(osp_path)
    matched: OspSliderSet | None = None
    for ss in sets:
        if ss.name.lower() == slider_set_name.lower():
            matched = ss
            break
    if matched is None:
        raise ValueError(f"SliderSet '{slider_set_name}' not found in {osp_path}; available={[s.name for s in sets]}")

    # Locate source NIF under shapedata_roots
    src_nif: Path | None = None
    for root in shapedata_roots:
        for cand in (root / matched.data_folder / matched.source_file, root / matched.source_file):
            if cand.exists():
                src_nif = cand
                break
        if src_nif is not None:
            break
    if src_nif is None:
        raise FileNotFoundError(f"Could not locate SourceFile '{matched.data_folder}/{matched.source_file}' for '{slider_set_name}'")

    shapes, file_floats, _ = parse_nif_full(src_nif)
    hh_offset = float(file_floats.get("HH_Offset", 0.0))
    shape_to_target = {sh_name: tgt for sh_name, tgt, _ in matched.shapes}

    loaded: list[LoadedOutfitShape] = []
    stats = {"kept_garment": 0, "kept_hh_feet": 0, "dropped_body": 0, "dropped_proxy": 0}

    for s in shapes:
        role = classify_outfit_shape(s, hh_offset)
        if role == "virtual_proxy":
            stats["dropped_proxy"] += 1
            continue
        if role == "embedded_body":
            stats["dropped_body"] += 1
            continue

        tgt = shape_to_target.get(s.name, s.name)
        v_sky, zmask = evaluate_osp_preset_on_shape(
            s.verts, matched, tgt, shapedata_roots, preset, actor_weight, slider_overrides, active_zaps
        )
        tris = s.tris.copy()
        if np.any(zmask):
            keep_t = ~(zmask[tris[:, 0]] | zmask[tris[:, 1]] | zmask[tris[:, 2]])
            tris = tris[keep_t]
        if len(tris) == 0:
            continue

        v_m = metric_space.pos_to_gltf(v_sky)
        n_m = compute_smooth_normals(v_m, tris)
        loaded.append(
            LoadedOutfitShape(
                piece_name=slider_set_name,
                slot_id=slot_id,
                layer=layer,
                role=role,
                shape=s,
                verts_sky=v_sky,
                verts_m=v_m,
                normals_m=n_m,
                tris=tris,
                hh_offset_sky=hh_offset,
            )
        )
        if role == "highheel_feet":
            stats["kept_hh_feet"] += 1
        else:
            stats["kept_garment"] += 1

    return loaded, hh_offset, stats


def load_outfit_piece_trip(
    nif_0_path: Path,
    nif_1_path: Path,
    tri_path: Path | None,
    preset: BodySlidePreset | None,
    actor_weight: float,
    slider_overrides: dict[str, float],
    metric_space: CanonicalMetricSpace,
    slot_id: str,
    layer: int,
    apply_preset_on_zeroed: bool = True,
) -> tuple[list[LoadedOutfitShape], float, dict[str, int]]:
    """Load and morph one ZARD_BS_Output built outfit piece (_0/_1.nif + .tri TRIP) in lockstep with body."""
    shapes0, fl0, _ = parse_nif_full(nif_0_path)
    shapes1, fl1, _ = parse_nif_full(nif_1_path) if nif_1_path.exists() else (shapes0, fl0, {})
    hh_offset = float(fl0.get("HH_Offset", fl1.get("HH_Offset", 0.0)))
    by_name1 = {s.name: s for s in shapes1}
    trip_map = parse_trip_tri(tri_path) if (tri_path is not None and tri_path.exists()) else {}

    loaded: list[LoadedOutfitShape] = []
    stats = {"kept_garment": 0, "kept_hh_feet": 0, "dropped_body": 0, "dropped_proxy": 0}

    for s0 in shapes0:
        role = classify_outfit_shape(s0, hh_offset)
        if role == "virtual_proxy":
            stats["dropped_proxy"] += 1
            continue
        if role == "embedded_body":
            stats["dropped_body"] += 1
            continue

        s1 = by_name1.get(s0.name, s0)
        v1 = s1.verts if len(s1.verts) == len(s0.verts) else s0.verts
        smorphs = trip_map.get(s0.name)
        v_sky = apply_weight_and_trip(
            s0.verts, v1, actor_weight, smorphs, preset, slider_overrides, apply_preset_on_zeroed=apply_preset_on_zeroed
        )
        v_m = metric_space.pos_to_gltf(v_sky)
        n_m = compute_smooth_normals(v_m, s0.tris)
        loaded.append(
            LoadedOutfitShape(
                piece_name=nif_0_path.stem.removesuffix("_0"),
                slot_id=slot_id,
                layer=layer,
                role=role,
                shape=s0,
                verts_sky=v_sky,
                verts_m=v_m,
                normals_m=n_m,
                tris=s0.tris.copy(),
                hh_offset_sky=hh_offset,
            )
        )
        if role == "highheel_feet":
            stats["kept_hh_feet"] += 1
        else:
            stats["kept_garment"] += 1

    return loaded, hh_offset, stats
