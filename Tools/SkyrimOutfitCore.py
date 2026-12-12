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
    SparseMorph,
    _get_str,
    apply_weight_and_trip,
    evaluate_osp_preset_on_shape,
    parse_bodyslide_preset,
    parse_nif_full,
    parse_nif_header,
    parse_osd,
    parse_osp,
    parse_trip_tri,
)

# Curated 28 CBBE 3BA anatomical sliders exported for M2.2 GPU real-time lock-step body+outfit morphing.
CURATED_MORPH_SLIDERS: list[tuple[str, str]] = [
    ("Chest", "Breasts"),
    ("Chest", "BreastsSmall"),
    ("Chest", "BreastsNewSH"),
    ("Chest", "BreastsFantasy"),
    ("Chest", "BreastHeight"),
    ("Chest", "BreastCleavage"),
    ("Chest", "BreastGravity2"),
    ("Torso", "Waist"),
    ("Torso", "WideWaistLine"),
    ("Torso", "BigTorso"),
    ("Torso", "ShoulderWidth"),
    ("Torso", "Belly"),
    ("Torso", "TummyTuck"),
    ("Torso", "ChubbyWaist"),
    ("Hips", "Hips"),
    ("Hips", "BigButt"),
    ("Hips", "Butt"),
    ("Hips", "ButtSmall"),
    ("Hips", "AppleCheeks"),
    ("Hips", "HipBone"),
    ("Limbs", "Thighs"),
    ("Limbs", "SlimThighs"),
    ("Limbs", "ChubbyLegs"),
    ("Limbs", "CalfSize"),
    ("Limbs", "Arms"),
    ("Limbs", "ChubbyArms"),
    ("Limbs", "WristSize"),
    ("Limbs", "AnkleSize"),
]
CURATED_MORPH_NAMES: set[str] = {name for _, name in CURATED_MORPH_SLIDERS}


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
    "collegs",
    "femcol",
    "hdtsmp",
    "smpcol",
    "boxs",
    "collider",
)
VIRTUAL_PROXY_EXACT_NAMES = {"col", "collision", "proxy"}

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
    if nm in VIRTUAL_PROXY_EXACT_NAMES or any(k in nm for k in VIRTUAL_PROXY_KEYWORDS):
        return "virtual_proxy"
    if not t0 and (
        len(shape.tris) <= 8
        or any(bp == 52 for _, bp in shape.dismember_partitions)
        or shape.shader.emissive_mult <= 1e-4
    ):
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
                        data = json.loads(jp.read_text(encoding="utf-8-sig", errors="replace"))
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

    @staticmethod
    def _open_dds_pil(src: Path | bytes) -> Image.Image:
        """Open DDS via Pillow, transparently remapping DX10 sRGB BCn formats (72/75/78/99) if needed."""
        try:
            return Image.open(src if isinstance(src, Path) else io.BytesIO(src))
        except Exception:
            raw = bytearray(src.read_bytes() if isinstance(src, Path) else src)
            if len(raw) >= 132 and raw[84:88] == b"DX10":
                fmt = int.from_bytes(raw[128:132], "little")
                srgb_to_unorm = {72: 71, 75: 74, 78: 77, 99: 98}
                if fmt in srgb_to_unorm:
                    raw[128:132] = srgb_to_unorm[fmt].to_bytes(4, "little")
                    return Image.open(io.BytesIO(raw))
            raise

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
                return self._open_dds_pil(p)
            # Case-insensitive fallback inside mod textures folder
            p_low = norm.lower()
            if (md / "textures").exists():
                for cand in (md / "textures").rglob(Path(norm).name):
                    if str(cand.relative_to(md)).lower() == p_low:
                        return self._open_dds_pil(cand)

        # 2. Search BSA archives
        for bsa in self._bsas:
            if bsa.has(norm):
                try:
                    return self._open_dds_pil(bsa.read_bytes(norm))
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
        # NiAlphaProperty flags: bit 0 (0x001) = alpha blend, bit 9 (0x200) = alpha test.
        # In Skyrim, 0x12ed sets BOTH blend=1 and test=1 with low threshold (e.g. thr=11)
        # for true continuous semi-transparency (sheer stockings, chiffon, lace, fur shells)
        # while discarding near-zero cutout holes! Check true BLEND *before* MASK.
        has_test = bool(shader.alpha_flags & 0x200)
        has_blend = bool(shader.alpha_flags & 0x001)
        raw_cutoff = float(np.clip(shader.alpha_threshold / 255.0, 0.0, 0.95))
        if has_blend:
            if shader.alpha < 0.98:
                return "BLEND", raw_cutoff, True
            if "A" in base_im.getbands():
                a_arr = np.asarray(base_im.getchannel("A"), dtype=np.float32) / 255.0
                visible = a_arr > max(raw_cutoff, 0.04)
                if np.any(visible):
                    semi_frac = float(np.mean((a_arr[visible] > 0.04) & (a_arr[visible] < 0.96)))
                    if semi_frac >= 0.025:
                        return "BLEND", raw_cutoff, True
                # Pure binary mask with blend flag set (e.g. crisp leaves/cutouts)
                if float(np.percentile(a_arr, 5)) < 0.95:
                    return "MASK", max(raw_cutoff, 0.35), True
        if has_test:
            return "MASK", max(raw_cutoff, 0.25 if raw_cutoff < 0.15 else raw_cutoff), True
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

            # CS PBR sibling maps may append directly to stem_key OR strip _albedo/_basecolor/_d/_diffuse suffix
            alt_stems = [stem_key]
            for suf in ("_albedo", "_basecolor", "_diffuse", "_color", "_d"):
                if stem_key.endswith(suf) and len(stem_key) > len(suf):
                    alt_stems.append(stem_key[: -len(suf)])
                    break

            def _find_pbr_sibling(suffixes: tuple[str, ...]) -> Path:
                for st in alt_stems:
                    for sfx in suffixes:
                        cand = pbr_mod / "textures" / "PBR" / (st + sfx)
                        if cand.exists():
                            return cand
                return pbr_mod / "textures" / "PBR" / (stem_key + suffixes[0])

            pbr_nrm = _find_pbr_sibling(("_n.dds",))
            pbr_rmaos = _find_pbr_sibling(("_rmaos.dds",))
            pbr_em = _find_pbr_sibling(("_g.dds", "_e.dds"))

            if pbr_base.exists() and pbr_rmaos.exists():
                base_im = self._resize(self._open_dds_pil(pbr_base))
                alpha_mode, alpha_cutoff, is_cutout = self._determine_alpha(shader, base_im)
                if alpha_mode != "OPAQUE":
                    base_arr = np.asarray(base_im.convert("RGBA"), dtype=np.float32) / 255.0
                    if alpha_mode == "BLEND":
                        if shader.alpha < 0.999:
                            base_arr[..., 3] = np.clip(base_arr[..., 3] * float(shader.alpha), 0.0, 1.0)
                        if bool(shader.alpha_flags & 0x200) and alpha_cutoff > 0.0:
                            base_arr[..., 3] = np.where(base_arr[..., 3] < alpha_cutoff, 0.0, base_arr[..., 3])
                    base_png = png_bytes_from_array(base_arr, "RGBA")
                else:
                    base_arr = np.asarray(base_im.convert("RGB"), dtype=np.float32) / 255.0
                    base_png = png_bytes_from_array(base_arr, "RGB")

                # Swizzle CS RMAOS (R=Roughness, G=Metallic, B=AO, A=Spec) -> glTF ORM (R=AO, G=Roughness, B=Metallic)
                rmaos_im = self._resize(self._open_dds_pil(pbr_rmaos).convert("RGBA"))
                rmaos = np.asarray(rmaos_im, dtype=np.float32) / 255.0
                r_scale = float(pbr_meta.get("roughness_scale", 1.0))
                ao = np.clip(rmaos[..., 2], 0.15, 1.0)
                rough = np.clip(rmaos[..., 0] * r_scale, 0.06, 0.98)
                metal = np.clip(rmaos[..., 1], 0.0, 1.0)
                orm_png = png_bytes_from_array(np.stack([ao, rough, metal], axis=-1), "RGB")

                nrm_png = None
                if pbr_nrm.exists():
                    nim = self._resize(self._open_dds_pil(pbr_nrm).convert("RGB"))
                    narr = np.asarray(nim, dtype=np.float32) / 255.0
                    nrm_png = png_bytes_from_array(narr, "RGB")

                em_png = None
                em_fac = (0.0, 0.0, 0.0)
                if pbr_meta.get("emissive", False) and pbr_em.exists():
                    eim = self._resize(self._open_dds_pil(pbr_em).convert("RGB"))
                    earr = np.asarray(eim, dtype=np.float32) / 255.0
                    if float(earr.max()) > 0.01:
                        em_png = png_bytes_from_array(earr, "RGB")
                        em_scale = float(pbr_meta.get("emissive_scale", 1.8))
                        em_fac = (em_scale, em_scale, em_scale)

                res = ResolvedOutfitMaterial(
                    name=f"PBR_{mat_label}" if alpha_mode == "OPAQUE" else f"PBR_{mat_label}_{alpha_mode}",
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
            if alpha_mode == "BLEND":
                if shader.alpha < 0.999:
                    base_arr[..., 3] = np.clip(base_arr[..., 3] * float(shader.alpha), 0.0, 1.0)
                if bool(shader.alpha_flags & 0x200) and alpha_cutoff > 0.0:
                    base_arr[..., 3] = np.where(base_arr[..., 3] < alpha_cutoff, 0.0, base_arr[..., 3])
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
        if t2_raw and shader.emissive_mult > 0.05 and any(c > 1e-4 for c in shader.emissive_color):
            gim = self._open_dds(t2_raw)
            if gim is not None:
                gim = self._resize(gim.convert("RGB"))
                em_png = png_bytes_from_array(np.asarray(gim, dtype=np.float32) / 255.0, "RGB")
                em_scale = min(float(shader.emissive_mult), 3.5)
                em_fac = tuple(float(c * em_scale) for c in shader.emissive_color)

        res = ResolvedOutfitMaterial(
            name=f"Leg_{mat_label}" if alpha_mode == "OPAQUE" else f"Leg_{mat_label}_{alpha_mode}",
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

    # Second residual clearance pass for high-curvature convex regions (e.g. breast apex / knees)
    dists2, nn2 = tree.query(v_out)
    p_ref2 = obstacle_verts_m[nn2].astype(np.float64)
    n_ref2 = obstacle_normals[nn2].astype(np.float64)
    sd2 = np.sum((v_out - p_ref2) * n_ref2, axis=1)
    res_mask = deform_mask & (dists2 < max_capture_dist_m) & (sd2 > -max_penetration_m) & (sd2 < min_clearance_m)
    if np.any(res_mask):
        res_need = np.where(res_mask, (min_clearance_m * 1.15) - sd2, 0.0)
        res_push = n_ref2 * res_need[:, None]
        u_res = np.zeros((nu, 3), dtype=np.float64)
        u_rcnt = np.zeros(nu, dtype=np.float64)
        np.add.at(u_res, inv, res_push)
        np.add.at(u_rcnt, inv, 1.0)
        u_res /= np.maximum(u_rcnt[:, None], 1.0)
        cur2 = u_res.copy()
        for _ in range(3):
            avg2 = (adj @ cur2) / deg[:, None]
            cur2 = 0.65 * cur2 + 0.35 * avg2
            b2 = np.linalg.norm(u_res, axis=1) > 1e-6
            if np.any(b2):
                cur2[b2] = np.where(
                    np.linalg.norm(cur2[b2], axis=1, keepdims=True) >= np.linalg.norm(u_res[b2], axis=1, keepdims=True),
                    cur2[b2],
                    u_res[b2],
                )
        v_out[deform_mask] += cur2[inv][deform_mask]
        final_push[deform_mask] += cur2[inv][deform_mask]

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
    source_nif: Path | None = None
    morphs_m: dict[str, SparseMorph] = field(default_factory=dict)


def extract_osp_metric_morphs(
    nverts: int,
    slider_set: OspSliderSet,
    shape_target: str,
    shapedata_roots: list[Path],
    metric_space: CanonicalMetricSpace,
    allowed_names: set[str] = CURATED_MORPH_NAMES,
    osd_cache: dict[Path, dict[str, SparseMorph]] | None = None,
    min_delta_m: float = 5e-5,
) -> dict[str, SparseMorph]:
    """
    Extract sparse canonical-metric morph deltas (relative to baked baseline) for one OSP shape.
    Honors slider.invert so +dw produces the exact same direction as TRIP / .mcmorph.bin.
    """
    cache = osd_cache if osd_cache is not None else {}

    def resolve_osd_block(file_rel: str, fallback_name: str) -> SparseMorph | None:
        norm = file_rel.replace("/", "\\")
        if ".osd\\" not in norm.lower():
            return None
        idx = norm.lower().index(".osd\\")
        osd_rel = norm[: idx + 4]
        block_name = norm[idx + 5 :]
        for root in shapedata_roots:
            for c in (root / slider_set.data_folder / osd_rel, root / osd_rel):
                if c.exists():
                    if c not in cache:
                        cache[c] = parse_osd(c)
                    blocks = cache[c]
                    return blocks.get(block_name) or blocks.get(fallback_name)
        return None

    out: dict[str, SparseMorph] = {}
    for sl in slider_set.sliders:
        if sl.is_uv or sl.zap or sl.name not in allowed_names:
            continue
        sign = -1.0 if sl.invert else 1.0
        accum: np.ndarray | None = None
        for ref in sl.data_refs:
            if ref.target != shape_target:
                continue
            m = resolve_osd_block(ref.file_rel, ref.name)
            if m is None or len(m.indices) == 0:
                continue
            if accum is None:
                accum = np.zeros((nverts, 3), dtype=np.float32)
            valid = m.indices < nverts
            if np.any(valid):
                accum[m.indices[valid]] += m.deltas[valid] * np.float32(sign)
        if accum is None:
            continue
        deltas_m = metric_space.delta_to_gltf(accum).astype(np.float32)
        mag = np.linalg.norm(deltas_m, axis=1)
        keep = np.nonzero(mag > min_delta_m)[0].astype(np.uint32)
        if len(keep) > 0:
            out[sl.name] = SparseMorph(name=sl.name, indices=keep, deltas=np.ascontiguousarray(deltas_m[keep]))
    return out


def extract_trip_metric_morphs(
    nverts: int,
    trip_morphs: dict[str, SparseMorph] | None,
    metric_space: CanonicalMetricSpace,
    allowed_names: set[str] = CURATED_MORPH_NAMES,
    min_delta_m: float = 5e-5,
) -> dict[str, SparseMorph]:
    """Convert TRIP sparse morphs for one shape into canonical metric space."""
    if not trip_morphs:
        return {}
    out: dict[str, SparseMorph] = {}
    for name, m in trip_morphs.items():
        if name not in allowed_names or len(m.indices) == 0:
            continue
        valid = m.indices < nverts
        if not np.any(valid):
            continue
        idx = m.indices[valid].astype(np.uint32)
        deltas_m = metric_space.delta_to_gltf(m.deltas[valid]).astype(np.float32)
        mag = np.linalg.norm(deltas_m, axis=1)
        keep = mag > min_delta_m
        if np.any(keep):
            out[name] = SparseMorph(
                name=name,
                indices=np.ascontiguousarray(idx[keep]),
                deltas=np.ascontiguousarray(deltas_m[keep]),
            )
    return out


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
    osd_cache: dict[Path, dict[str, SparseMorph]] = {}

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
        morphs_m = extract_osp_metric_morphs(
            len(s.verts), matched, tgt, shapedata_roots, metric_space, osd_cache=osd_cache
        )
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
                source_nif=src_nif,
                morphs_m=morphs_m,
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
        morphs_m = extract_trip_metric_morphs(len(s0.verts), smorphs, metric_space)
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
                source_nif=nif_0_path,
                morphs_m=morphs_m,
            )
        )
        if role == "highheel_feet":
            stats["kept_hh_feet"] += 1
        else:
            stats["kept_garment"] += 1

    return loaded, hh_offset, stats


# ---------------------------------------------------------------------------
# M2 Shared-Skeleton + Custom HDT-SMP Bone Chain Extractor & Rig Manifest
# ---------------------------------------------------------------------------

def extract_nif_node_hierarchy(
    nif_path: Path,
    metric_space: CanonicalMetricSpace,
) -> dict[str, dict[str, Any]]:
    """
    Parse every NiNode/BSFadeNode inside an outfit NIF to recover custom HDT-SMP
    cloth/skirt/leaf bone parent chains and canonical metric world transforms.
    Returns {node_name: {"parentName": str | None, "worldMatrix": (4,4) float64}}.
    """
    b, _ver, _uv, _uv2, strings, blocks = parse_nif_header(nif_path)
    raw_nodes: dict[int, dict[str, Any]] = {}
    child_to_parent: dict[int, int] = {}

    for bi, bt, cur, sz in blocks:
        if bt not in ("NiNode", "BSFadeNode", "BSFlattenedBoneTree"):
            continue
        p = cur
        if p + 68 > cur + sz:
            continue
        nidx = struct.unpack_from("<i", b, p)[0]
        p += 4
        nextra = struct.unpack_from("<I", b, p)[0]
        p += 4 + 4 * nextra
        p += 8  # ctrl, flags
        trans = np.array(struct.unpack_from("<3f", b, p), dtype=np.float64)
        p += 12
        rot = np.array(struct.unpack_from("<9f", b, p), dtype=np.float64).reshape(3, 3)
        p += 36
        scale = float(struct.unpack_from("<f", b, p)[0])
        p += 4
        p += 4  # collision
        nchild = struct.unpack_from("<I", b, p)[0]
        p += 4
        children = [c for c in struct.unpack_from(f"<{nchild}i", b, p) if c >= 0] if nchild > 0 else []
        name = _get_str(strings, nidx, f"Node_{bi}")
        raw_nodes[bi] = {"name": name, "rot": rot, "trans": trans, "scale": scale, "children": children}
        for c in children:
            child_to_parent[c] = bi

    roots = [bi for bi in raw_nodes if bi not in child_to_parent]
    world_sky: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    def dfs(bi: int, pr: np.ndarray, pt: np.ndarray, ps: float) -> None:
        nd = raw_nodes[bi]
        wr = pr @ nd["rot"]
        wt = pt + (pr @ nd["trans"]) * ps
        ws = ps * nd["scale"]
        world_sky[bi] = (wr, wt, ws)
        for c in nd["children"]:
            if c in raw_nodes:
                dfs(c, wr, wt, ws)

    for r in roots:
        dfs(r, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 1.0)

    out: dict[str, dict[str, Any]] = {}
    for bi, nd in raw_nodes.items():
        if bi not in world_sky:
            continue
        wr, wt, ws = world_sky[bi]
        w_mat = metric_space.mat_sky_to_gltf(wr, wt, ws, is_world=True)
        p_bi = child_to_parent.get(bi)
        p_name = raw_nodes[p_bi]["name"] if p_bi in raw_nodes else None
        out[nd["name"]] = {"parentName": p_name, "worldMatrix": w_mat}
    return out


def remap_shape_skin_with_custom_bones(
    shape: NifRichShape,
    verts_m: np.ndarray,
    nif_nodes: dict[str, dict[str, Any]],
    xp_name_to_idx: dict[str, int],
    xp_world_mats: list[np.ndarray],
    custom_bone_registry: dict[str, dict[str, Any]],
    custom_bone_list: list[dict[str, Any]],
    body_ref_tree: cKDTree,
    body_ref_joints: np.ndarray,
    body_ref_weights: np.ndarray,
    slot_id: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """
    Remap one outfit shape's per-vertex top-4 skin weights onto the unified
    bone space [0..N_xp-1] (XPMSSE) + [N_xp..N_xp+K-1] (custom HDT-SMP chains).
    - Preserves multi-bone SMP skirt/cloak chains (e.g. vv1 2..8 -> NPC Pelvis).
    - Smartly reparents limb-mounted SMP leaf/vine cards (whose NIF dummy root
      sits on Spine2/Pelvis) onto the nearest limb XPMSSE bone so arm/leg leaves
      follow posed limbs cleanly instead of floating in A-pose!
    - Guarantees 100% normalized weights (zero-weight fallback binds to nearest
      body vertex).
    """
    nverts = int(len(verts_m))
    base_xp_count = len(xp_world_mats)
    pelvis_idx = xp_name_to_idx.get("NPC Pelvis [Pelv]", xp_name_to_idx.get("NPC COM [COM ]", 0))
    generic_trunk_names = {
        "NPC Spine2 [Spn2]", "NPC Spine1 [Spn1]", "NPC Spine [Spn0]",
        "NPC Pelvis [Pelv]", "NPC COM [COM ]", "NPC Root [Root]", "NPC", "Scene Root",
    }
    limb_keywords = ("upperarm", "forearm", "hand", "wrist", "thigh", "calf", "foot", "toe")

    # Precompute vertex centroids per local bone name in this shape for smart leaf reparenting
    local_bone_centroids: dict[str, np.ndarray] = {}
    if shape.skin_joints is not None and shape.skin_weights is not None and shape.bone_names:
        for li, bname in enumerate(shape.bone_names):
            if bname in xp_name_to_idx:
                continue
            mask = np.any((shape.skin_joints == li) & (shape.skin_weights > 0.05), axis=1)
            if np.any(mask):
                local_bone_centroids[bname] = verts_m[mask].mean(axis=0).astype(np.float64)

    def ensure_custom_bone(bname: str, slot_prefix: str) -> int:
        # Namespace custom bones per slot when names could collide (e.g. generic Bone01),
        # while reusing identical chain bones within the same slot!
        key = f"{slot_prefix}::{bname}"
        if key in custom_bone_registry:
            return int(custom_bone_registry[key]["index"])

        nd = nif_nodes.get(bname)
        w_mat = nd["worldMatrix"].copy() if nd is not None else np.eye(4, dtype=np.float64)
        if not np.all(np.isfinite(w_mat)) or abs(float(np.linalg.det(w_mat[:3, :3]))) < 1e-6:
            w_mat = np.eye(4, dtype=np.float64)
            if bname in local_bone_centroids:
                w_mat[:3, 3] = local_bone_centroids[bname]

        p_name = nd["parentName"] if nd is not None else None
        # Detect HDT-SMP limb leaf/vine cards whose NIF dummy root sits on Spine2/Pelvis
        # (e.g. EllxeBoneLeavesLeft_01 -> EllxeBoneLeavesLeft_00 -> NPC Spine2)
        b_low = bname.lower()
        p_low = (p_name or "").lower()
        grand_name = nif_nodes[p_name]["parentName"] if (p_name in nif_nodes) else None
        is_dummy_root_child = (
            p_name in generic_trunk_names
            or (p_name is not None and p_name not in xp_name_to_idx and (p_low.endswith("_00") or p_low.endswith("00")) and grand_name in generic_trunk_names)
        )
        is_limb_decor = any(k in b_low for k in ("leaf", "leaves", "vine")) or any(k in slot_prefix.lower() for k in ("arm_vine", "leg_vine"))

        parent_idx: int
        if is_dummy_root_child and is_limb_decor and bname in local_bone_centroids:
            cpos = local_bone_centroids[bname]
            dist, bvi = body_ref_tree.query(cpos)
            cand_bi = int(body_ref_joints[bvi, 0])
            # Check whether nearest body vertex is on a limb and far from trunk bone
            # (or simply trust nearest body vertex bone when within 8 cm!)
            if dist < 0.08:
                parent_idx = cand_bi
            else:
                parent_idx = xp_name_to_idx.get(p_name or "", xp_name_to_idx.get(grand_name or "", pelvis_idx))
        elif p_name is not None and p_name in xp_name_to_idx:
            parent_idx = xp_name_to_idx[p_name]
        elif p_name is not None and p_name in nif_nodes and p_name != bname:
            # Recursive topological registration of parent custom bone first!
            parent_idx = ensure_custom_bone(p_name, slot_prefix)
        else:
            # Fallback: bind to nearest body vertex dominant bone if close, else pelvis
            if bname in local_bone_centroids:
                dist, bvi = body_ref_tree.query(local_bone_centroids[bname])
                parent_idx = int(body_ref_joints[bvi, 0]) if dist < 0.12 else pelvis_idx
            else:
                parent_idx = pelvis_idx

        # Compute exact localMatrix = inv(parentWorld) @ w_mat and invBindMatrix = inv(w_mat)
        if parent_idx < base_xp_count:
            p_world = xp_world_mats[parent_idx]
        else:
            p_world = custom_bone_list[parent_idx - base_xp_count]["_worldMatrix"]
        l_mat = np.linalg.inv(p_world) @ w_mat
        inv_bind = np.linalg.inv(w_mat)

        new_idx = base_xp_count + len(custom_bone_list)
        rec = {
            "index": new_idx,
            "name": bname,
            "slot": slot_prefix,
            "parent": parent_idx,
            "category": "CustomSMP",
            "restWorldPosMeters": [round(float(x), 6) for x in w_mat[:3, 3]],
            "restLocalMatrix": [round(float(x), 6) for x in l_mat.reshape(-1)],
            "invBindMatrix": [round(float(x), 6) for x in inv_bind.reshape(-1)],
            "_worldMatrix": w_mat,
        }
        custom_bone_registry[key] = rec
        custom_bone_list.append(rec)
        return new_idx

    joints = np.zeros((nverts, 4), dtype=np.uint16)
    weights = np.zeros((nverts, 4), dtype=np.float32)
    stats = {"xpmsseBones": 0, "customBones": 0, "nearestFallbackVerts": 0}

    if shape.skin_joints is not None and shape.skin_weights is not None and shape.bone_names and len(shape.skin_joints) == nverts:
        remap = np.zeros(len(shape.bone_names), dtype=np.uint16)
        for li, bname in enumerate(shape.bone_names):
            if bname in xp_name_to_idx:
                remap[li] = xp_name_to_idx[bname]
                stats["xpmsseBones"] += 1
            else:
                remap[li] = ensure_custom_bone(bname, slot_id)
                stats["customBones"] += 1
        joints = remap[np.clip(shape.skin_joints, 0, len(remap) - 1)]
        weights = np.maximum(shape.skin_weights.astype(np.float32), 0.0)
        wsum = weights.sum(axis=1)
        valid = wsum > 1e-5
        weights[valid] /= wsum[valid, None]
        if not np.all(valid):
            bad_idx = np.where(~valid)[0]
            _, nn = body_ref_tree.query(verts_m[bad_idx].astype(np.float64))
            joints[bad_idx] = body_ref_joints[nn]
            weights[bad_idx] = body_ref_weights[nn]
            stats["nearestFallbackVerts"] = int(len(bad_idx))
    else:
        # Unskinned rigid accessory (e.g. gem/brooch): bind each vertex to nearest body vertex skinning
        _, nn = body_ref_tree.query(verts_m.astype(np.float64))
        joints = body_ref_joints[nn].copy()
        weights = body_ref_weights[nn].copy()
        stats["nearestFallbackVerts"] = nverts

    return joints, weights, stats
