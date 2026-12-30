"""Convert the local VividRP Lisbeth LookDev prefab to a static Metallic scene.

Run from the repository root. Requires NumPy, Pillow, PyYAML and SciPy.
Only the generated material instances and glTF live under LocalCharacters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation
import yaml

ASSET = Path(__file__).resolve().parents[2] / "Asset"
LOCAL = ASSET / "LookDev/GroomShowcase/LocalCharacters"
OUT = LOCAL / "LisbethGF2"
SCENE = LOCAL / "LisbethGF2.metallic_scene.json"
PREFAB = "Lisbeth_GFL2_LookDev.prefab"
MASKS = {
    "Face": 25, "BodySkin": 26, "Mouth": 8, "Nails": 26,
    "Eyes": 11, "EyeWhite": 11, "Brows": 12, "Lashes": 13,
    "HairBangs": 46, "HairBack": 47, "Cloth4_CapeFurs": 8,
    "Cloth6_TopLace": 8, "Cloth11_Lace": 8, "Cloth8_SheerSkirt": 8, "Socks": 8,
}


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def uri(path: Path) -> str:
    return "asset://" + path.relative_to(ASSET).as_posix()


def unity_documents(path: Path) -> list[dict]:
    # Keep local fileIDs for hierarchy resolution. These are Unity object
    # identifiers, not cross-document YAML anchors.
    text = re.sub(r"^--- !u!\d+ &(-?\d+)$", r"---\nfileID: \1", path.read_text(encoding="utf-8-sig"), flags=re.M)
    return list(yaml.load_all(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)))


def active_renderers(documents: list[dict]) -> dict[int, tuple[str, str]]:
    """Resolve active MeshFilter/MeshRenderer pairs in a baked static prefab."""
    ids = {doc["fileID"]: doc for doc in documents}
    if len(ids) != len(documents) or 0 in ids:
        raise ValueError("Missing or duplicate prefab object id")
    result = {}
    for key, obj in ids.items():
        if "GameObject" not in obj or not obj["GameObject"]["m_IsActive"]:
            continue
        game_object = obj["GameObject"]
        components = [ids[ref["component"]["fileID"]] for ref in game_object["m_Component"]]
        renderers = [c["MeshRenderer"] for c in components if "MeshRenderer" in c and c["MeshRenderer"]["m_Enabled"]]
        if not renderers:
            continue
        renderer, = renderers
        mesh, = [c["MeshFilter"] for c in components if "MeshFilter" in c]
        transform, = [c for c in components if "Transform" in c]
        if any(c["m_GameObject"]["fileID"] != key for c in (renderer, mesh, transform["Transform"])):
            raise ValueError(f"Inconsistent component owner on {game_object['m_Name']}")
        chain = {}
        while transform:
            tid = transform["fileID"]
            if tid in chain:
                raise ValueError(f"Cyclic prefab transform {tid}")
            node = transform["Transform"]
            if not ids[node["m_GameObject"]["fileID"]]["GameObject"]["m_IsActive"]:
                break
            chain[tid] = node
            parent = node["m_Father"]["fileID"]
            transform = ids[parent] if parent else None
        else:
            # All active meshes in this prefab are baked into root space.
            for tid, node in chain.items():
                if (node["m_LocalPosition"] != {"x": 0, "y": 0, "z": 0}
                        or node["m_LocalScale"] != {"x": 1, "y": 1, "z": 1}
                        or node["m_LocalRotation"] != {"x": 0, "y": 0, "z": 0, "w": 1}):
                    raise ValueError(f"Non-identity transform {tid} on {game_object['m_Name']}")
            binding, = renderer["m_Materials"]
            result[key] = (mesh["m_Mesh"]["guid"], binding["guid"])
    return result


def read_prefab(root: Path) -> tuple[dict[str, tuple[Path, Path]], dict[str, Path]]:
    """Follow GameObject -> renderer/filter -> GUID, excluding disabled objects."""
    assets = {}
    for meta in root.rglob("*.meta"):
        match = re.search(r"^guid: ([a-f0-9]{32})$", meta.read_text(encoding="utf-8-sig"), re.M)
        if not match or match[1] in assets:
            raise ValueError(f"Missing or duplicate GUID in {meta}")
        assets[match[1]] = meta.with_suffix("")
    parts = {}
    for mesh_id, mat_id in active_renderers(unity_documents(root / PREFAB)).values():
        mesh, mat = assets[mesh_id], assets[mat_id]
        name = mesh.stem.removeprefix("Lisbeth_")
        if (not re.fullmatch(r"Lisbeth_\w+\.asset", mesh.name) or name in parts
                or not re.fullmatch(r"M_Lisbeth_\w+\.mat", mat.name)):
            raise ValueError(f"Unexpected prefab binding {mesh.name} / {mat.name}")
        parts[name] = (mesh, mat)
    for name in ("Face", "HairBack", "HairBangs", "Eyes", "EyesPlus", "EyeWhite", "Lashes", "Brows", "BodySkin"):
        if name not in parts:
            raise ValueError(f"Missing active Lisbeth mesh {name}")
    return dict(sorted(parts.items())), assets


def unit(v: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(v, axis=1, keepdims=True)
    if np.any(length < 1e-7):
        raise ValueError("Invalid zero-length vertex axis")
    return v / length


def mesh_data(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    mesh = unity_documents(path)[0]["Mesh"]
    sub, = mesh["m_SubMeshes"]
    data = mesh["m_VertexData"]
    count = data["m_VertexCount"]
    if (mesh["m_MeshCompression"] or mesh["m_IndexFormat"] != 0 or sub["topology"] != 0
            or sub["baseVertex"] or sub["firstByte"] or sub["firstVertex"] or count != sub["vertexCount"]
            or sub["indexCount"] <= 0 or sub["indexCount"] % 3 or not 0 < count <= 65536):
        raise ValueError(f"Unsupported mesh layout in {path}")
    # Unity's YAML binary scalar for m_IndexBuffer has a trailing 'y'.
    indices = np.frombuffer(bytes.fromhex(mesh["m_IndexBuffer"].removesuffix("y")), "<u2").reshape(-1, 3)
    raw = bytes.fromhex(data["_typelessdata"])
    if (indices.size != sub["indexCount"] or indices.max() >= count
            or len(raw) != data["m_DataSize"] or len(raw) % count):
        raise ValueError(f"Inconsistent mesh buffers in {path}")
    stride = len(raw) // count

    def channel(index: int, components: int):
        ch = data["m_Channels"][index]
        if (ch["format"] != 0 or ch["stream"] or ch["dimension"] != components
                or not 0 <= ch["offset"] <= stride - 4 * components):
            raise ValueError(f"Unsupported vertex channel {index} in {path}")
        values = np.ndarray((count, components), "<f4", raw, ch["offset"], (stride, 4)).copy()
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite channel {index} in {path}")
        return values

    pos, normal, tangent, uv = channel(0, 3), channel(1, 3), channel(2, 4), channel(4, 2)
    # Reflect X for Unity -> glTF, and V for top-left texture coordinates.
    # These two reflections cancel in the tangent's handedness.
    pos[:, 0] *= -1
    normal[:, 0] *= -1
    normal = unit(normal)
    tangent[:, 0] *= -1
    tangent[:, :3] = unit(tangent[:, :3] - normal * (normal * tangent[:, :3]).sum(axis=1, keepdims=True))
    uv[:, 1] = 1 - uv[:, 1]
    attributes = {"POSITION": pos, "NORMAL": normal, "TANGENT": tangent, "TEXCOORD_0": uv, "COLOR_0": channel(3, 4)}
    if data["m_Channels"][5]["dimension"]:
        uv1 = channel(5, 2)
        uv1[:, 1] = 1 - uv1[:, 1]
        attributes["TEXCOORD_1"] = uv1
    smooth = unit(channel(11, 3))
    smooth[:, 1] *= -1
    attributes["_SMOOTH_NORMAL_TS"] = smooth
    triangles = indices[:, [0, 2, 1]]
    p, q, r = pos[triangles].transpose(1, 0, 2)
    triangles = triangles[np.linalg.norm(np.cross(q - p, r - p), axis=1) > 1e-12]
    if not len(triangles):
        raise ValueError(f"No nondegenerate triangles in {path}")
    return attributes, triangles


def uv_lookup(attributes: dict, indices: np.ndarray, size: int) -> np.ndarray:
    """Transfer the authored UV1 to a filterable RGBA8 lookup indexed by UV0."""
    uv = attributes["TEXCOORD_0"]
    secondary = attributes["TEXCOORD_1"]
    if min(uv.min(), secondary.min()) < 0 or max(uv.max(), secondary.max()) > 1:
        raise ValueError("The face/hair UV transfer requires a single [0,1] tile")
    table = np.zeros((size, size, 2), np.float32)
    coverage = np.zeros((size, size), bool)
    for tri in indices:
        xy = uv[tri] * size - 0.5
        (x0, y0), (x1, y1) = np.ceil(xy.min(0)).astype(int), np.floor(xy.max(0)).astype(int)
        a, b, c = xy
        u, v = b - a, c - a
        det = u[0] * v[1] - v[0] * u[1]
        if abs(det) < 1e-7 or x0 > x1 or y0 > y1:
            continue
        ys, xs = np.ogrid[y0:y1+1, x0:x1+1]
        dx, dy = xs - a[0], ys - a[1]
        s, t = (dx * v[1] - dy * v[0]) / det, (dy * u[0] - dx * u[1]) / det
        inside = (s >= 0) & (t >= 0) & (s + t <= 1)
        y, x = np.nonzero(inside)
        f, g, h = secondary[tri]
        table[y+y0, x+x0] = f + s[inside, None] * (g-f) + t[inside, None] * (h-f)
        coverage[y+y0, x+x0] = True
    if not coverage.any():
        raise ValueError("No triangle covered a UV lookup texel")
    nearest = distance_transform_edt(~coverage, return_distances=False, return_indices=True)
    packed = np.rint(table[tuple(nearest)] * 65535).astype(np.uint16)
    return np.concatenate([packed >> 8, packed & 255], axis=2).astype(np.uint8)


def eye_transform(iris: dict, overlay: dict) -> list[float]:
    uv, out = iris["TEXCOORD_0"], overlay["TEXCOORD_0"]
    if uv.shape != out.shape:
        raise ValueError("EyesPlus topology differs from the iris")
    (scale, x, y), _, rank, _ = np.linalg.lstsq(np.c_[uv.reshape(-1), np.tile(np.eye(2), (len(uv), 1))],
                                                out.reshape(-1), rcond=None)
    if rank != 3 or not np.allclose(uv * scale + [x, y], out, rtol=0, atol=1e-6):
        raise ValueError("EyesPlus no longer uses an affine transform of the iris UVs")
    return [round(v, 7) for v in (scale, x, y)]


def material_data(path: Path, assets: dict) -> tuple[dict, dict]:
    material = unity_documents(path)[0]["Material"]
    saved = material["m_SavedProperties"]
    values = {k: v for group in ("m_Floats", "m_Colors") for pair in saved[group] for k, v in pair.items()}
    if "_ToonMaterialType" in values:
        kinds = {0: "CLOTH", 1: "METAL", 2: "SILK", 3: "STOCKING"}
        kind = values["_ToonMaterialType"]
        keywords = [k for k in material["m_ValidKeywords"] if k.startswith("_TOONMATERIALTYPE_")]
        if kind not in kinds or keywords != ["_TOONMATERIALTYPE_" + kinds[kind]]:
            raise ValueError(f"Unexpected ToonLit variant in {path}")
    textures = {}
    for pair in saved["m_TexEnvs"]:
        for slot, binding in pair.items():
            if binding["m_Texture"]["fileID"] and slot not in ("_MainTex", "_InkProfile"):
                if binding["m_Scale"] != {"x": 1, "y": 1} or binding["m_Offset"] != {"x": 0, "y": 0}:
                    raise ValueError(f"Unexpected UV transform {slot} in {path}")
                textures[slot] = assets[binding["m_Texture"]["guid"]]
    return values, textures


def convert_rmo(path: Path, values: dict) -> Image.Image:
    """Apply each material's VividToonUnpackRMO ranges before packing glTF ORM."""
    with Image.open(path) as image:
        if image.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Expected RGB(A) RMO texture in {path}")
        channels = image.split()
    output = []
    for index, name in ((2, "AO"), (0, "Roughness"), (1, "Metallic")):
        lo, hi = values[f"_{name}RemapMin"], values[f"_{name}RemapMax"]
        if not 0 <= lo <= hi <= 1:
            raise ValueError(f"Invalid {name} range for {path}")
        table = [round(255 * lo + i * (hi - lo)) for i in range(256)]
        output.append(channels[index].point(table))
    return Image.merge("RGBA" if len(channels) == 4 else "RGB", output + list(channels[3:]))


def fringe_texture(path: Path, values: dict) -> Image.Image:
    """Bake VividToonLitForward's opacity curve for Metallic's OIT pass."""
    mode = values["_SoftAlphaFringe"]
    cutoff = values["_Cutoff"]
    power, boost = values["_AlphaFringePower"], values["_AlphaFringeBoost"]
    if mode not in (1, 2) or not 0 < cutoff <= 1 or not 0.25 <= power <= 2.5 or not 0.25 <= boost <= 2.5:
        raise ValueError(f"Invalid fringe parameters for {path}")
    with Image.open(path) as source:
        if "A" not in source.getbands():
            raise ValueError(f"Missing fringe alpha in {path}")
        image = source.convert("RGBA")

    def opacity(value: int) -> int:
        alpha = value * values["_BaseColor"]["a"] / 255
        if alpha <= 0.004:
            return 0
        if mode == 1:
            # Fold the depth-writing core and the softer edge into one OIT layer.
            if alpha >= cutoff:
                return 255
            alpha /= max(cutoff, 0.05)
        out = min(1.0, min(1.0, alpha) ** power * boost)
        return 0 if out <= 0.004 else round(255 * out)

    image.putalpha(image.getchannel("A").point([opacity(i) for i in range(256)]))
    return image


def material_instance(name: str, path: Path, assets: dict, geometry: dict, overlay: tuple[dict, dict]) -> dict:
    values, maps = material_data(path, assets)
    directory = OUT / "Textures"

    def texture(source: Path, *, color=False):
        dest = directory / source.name
        shutil.copyfile(source, dest)
        return {"uri": uri(dest), "colorSpace": "srgb"} if color else uri(dest)

    def color(key: str):
        return [values[key][c] for c in "rgba"]

    def vector(*keys: str):
        return [values["_" + k] for k in keys]

    alpha_mode = "mask" if values["_AlphaClip"] else "opaque"
    if values.get("_SoftAlphaFringe", 0):
        # The skirt and stockings share a source but use different opacity curves.
        packed = directory / (name + "_Alpha.png")
        fringe_texture(maps["_BaseMap"], values).save(packed, compress_level=3)
        resources = {"baseColorTexture": uri(packed)}
        alpha_mode = "blend"
    else:
        resources = {"baseColorTexture": texture(maps["_BaseMap"])}
    row = 0
    if values["_UseRampAtlas"]:
        row = values["_RampRowIndex"]
        if not 0 < row < 1:
            raise ValueError(f"Invalid ramp row in {path}")
        resources["customTexture1"] = texture(maps["_RampAtlas"], color=True)
    if "_BumpMap" in maps:
        resources["normalTexture"] = texture(maps["_BumpMap"])
    use_orm = "_RMOMap" in maps
    if use_orm:
        packed = directory / (name + "_ORM.png")
        convert_rmo(maps["_RMOMap"], values).save(packed, compress_level=3)
        resources["metallicRoughnessTexture"] = uri(packed)
    if "_MatCapMap" in maps:
        resources["customTexture5"] = texture(maps["_MatCapMap"], color=True)
    if name in ("Face", "HairBangs", "HairBack"):
        lookup = directory / (name + "_UV1.png")
        Image.fromarray(uv_lookup(*geometry[name], 2048 if name != "Face" else 1024)).save(lookup, compress_level=3)
        resources["customTexture2"] = uri(lookup)

    params = {
        "0": color("_BaseColor"), "1": color("_ShadowTint"),
        "4": [values["_CelDiffuseBlend"], values.get("_PbrDiffuseWrap", 0.5), 0.5 + values["_RampOffset"], row],
        "5": [values.get("_PbrSpecularIntensity", 0), values.get("_SheenWeight", 0),
              values.get("_RimIntensity", 0), values.get("_SpecularStylize", 0)],
        "6": [1 if use_orm else values.get("_Roughness", 0.5), int(use_orm), 0.55, values.get("_SpecularAnisotropy", 0)],
        "7": [values.get("_RimLightDirMask", 0), values.get("_HairSpecShadowSuppress", 0),
              values.get("_MatCapIntensity", 0), values.get("_MatCapAlbedoTint", 0)],
        "8": [values["_EnvShadowWeight"], values.get("_EnvSpecIntensity", 0.08),
              values["_AmbientWeight"], values["_RampSoftness"]],
    }
    if "_RimColor" in values:
        params["2"] = color("_RimColor")
    if "_SheenColor" in values:
        params["3"] = color("_SheenColor")
    if "_ToonMaterialType" in values:
        # VividToonLitForward selects these mutually exclusive modes at compile time.
        kind = values["_ToonMaterialType"]
        backlit = values["_AlphaFringeBacklit"] if values["_SoftAlphaFringe"] else 0
        params["15"] = [kind, backlit, values["_MatCapFresnelPower"], 0]
        if kind == 1:
            params["5"][1] = 0
        elif kind == 2:
            params["9"] = color("_SpecularColor")[:3] + [values["_SpecularIntensity"]]
            params["11"] = vector("SilkAnisoShift", "SpecularPower", "SpecularStepThreshold", "SpecularStepSoftness")
        elif kind == 3:
            if (values["_SoftAlphaFringe"] != 2 or values["_UseRmoAlphaMask"]
                    or values["_StockingGlintIntensity"] != 0):
                raise ValueError(f"Expected Lisbeth's fully open, translucent stocking preset without glints in {path}")
            params["5"] = [0.25 * values["_PbrSpecularIntensity"], 0,
                           values["_RimIntensity"] * values["_StockingRimScale"], values["_SpecularStylize"]]
            params["6"][1] = 0
            params["7"][1] = 0.65
            params["9"] = color("_StockingFiberColor")
            params["10"] = color("_StockingSkinColor")
            params["11"] = color("_StockingSheenColor")[:3] + [values["_StockingSheenIntensity"]]
            params["12"] = vector("StockingDenier", "StockingPower", "StockingSssLift", "StockingSheenRoughness")
            params["13"] = vector("StockingSheenAniso", "StockingKnitAspect", "StockingKnitStrength")
            params["13"].append(values["_StockingKnitScale"] / 1024)
    if name in ("BodySkin", "Nails"):
        params["9"] = [0, 0, values["_SkinSssBandStrength"], 0]
    if name == "Face":
        if not all(values[key] == 1 for key in ("_UseFaceSDF", "_FaceSDFAlphaMode", "_FaceSDFFlipX", "_FaceSDFUseUV1")):
            raise ValueError(f"Expected Lisbeth's dual-hemisphere flipped SDF in UV1 in {path}")
        resources["customTexture0"] = texture(maps["_FaceSDFMap"])
        resources["customTexture3"] = texture(maps["_FaceSDFOmniMap"])
        resources["customTexture4"] = texture(maps["_SkinMaskMap"])
        params["9"] = vector("FaceSDFSoftness", "FaceSDFPitchStrength", "SkinSssBandStrength", "BlushStrength")
        params["10"] = vector("FaceSpecIntensity", "FaceSpecWidth", "FaceSpecSoftness", "FaceSpecShiftScale")
    if name in ("HairBangs", "HairBack"):
        if values["_HairSpecMapUseUV1"] != 1 or values["_HairStrandAxis"] != 0:
            raise ValueError(f"Expected Lisbeth's V-axis strands and UV1 specular in {path}")
        resources["customTexture3"] = texture(maps["_HairSpecMap"])
        params["11"] = vector("HairPrimaryShift", "HairPrimaryPower", "HairPrimaryIntensity", "HairShiftNoiseScale")
        params["12"] = vector("HairSecondaryShift", "HairSecondaryPower", "HairSecondaryIntensity", "HairStrandCarve")
        params["13"] = vector("HairSpecMapSlideU", "HairSpecMapSlideV", "HairSpecMapOffsetV", "HairSpecMapIntensity")
        params["14"] = vector("HairStrandFreq", "HairSpecThreshold", "HairSpecSoftness", "HairSilkSheenWeight")
    if name == "Eyes":
        plus, plus_maps = overlay
        if values["_IrisCenterUV"]["r"] != 0.5 or values["_IrisCenterUV"]["g"] != 0.5 or plus["_EyeBlendMode"] != 1:
            raise ValueError(f"Expected centered iris and additive EyesPlus in {path}")
        resources["customTexture4"] = texture(plus_maps["_BaseMap"], color=True)
        params["5"] = [0.28, 0, 0, 0.2]
        params["6"][0] = values["_CorneaRoughness"]
        params["7"] = [0, 0, values["_IrisMinBrightness"], plus["_EyeBlendOpacity"]]
        params["8"][1] = values["_CorneaIBLIntensity"]
        params["9"] = vector("IrisRadiusUV", "IrisParallaxDepth", "PupilParallaxDepth", "CorneaCurvature")
        params["10"] = vector("PupilRadius", "PupilSoftness", "CorneaIOR", "CorneaFresnelStrength")
        params["11"] = color("_PupilColor")[:3] + [values["_IrisCausticStrength"]]
        params["12"] = color("_IrisCausticColor")[:3] + [values["_CatchlightIntensity"]]
        for slot, key in (("13", "_CatchlightPrimary"), ("14", "_CatchlightSecondary")):
            x, y, radius, softness = color(key)
            params[slot] = [x, 1 - y, radius, softness]
        params["15"] = eye_transform(geometry["Eyes"][0], geometry["EyesPlus"][0]) + [plus["_CatchlightParallax"]]
    if name == "EyeWhite":
        params["5"] = [0.12, 0, 0, 0.15]
        params["6"][0] = max(0.16, 2 * values["_CorneaRoughness"])
        params["8"][1] = 0.28 * values["_CorneaIBLIntensity"]

    return {
        "type": "Metallic.MaterialInstance", "version": 1, "definitionVersion": 1,
        "definition": "asset://Materials/GF2Toon.materialdef",
        "features": {"doubleSided": values["_Cull"] == 0, "alphaMode": alpha_mode},
        "parameters": {"alphaCutoff": values["_Cutoff"], "normalScale": values.get("_BumpScale", 0)},
        "resources": resources, "valueParameters": params,
    }


def add_cameras(doc: dict) -> None:
    # Without a source camera the editor frames the bounds of the entire
    # cyclorama. Keep the default portrait and review angles with the model.
    doc["cameras"] = []
    for name, eye, target, fov in (
        ("Lisbeth Portrait", [0.41, 1.495, 1.34], [0, 1.385, 0], 25.6),
        ("Lisbeth Full Body", [0, 0.836, 5], [0, 0.836, 0], 21.2),
        ("Lisbeth Face", [0, 1.465, 0.87], [0, 1.465, 0], 19),
        ("Lisbeth Back", [0, 0.85, -5.2], [0, 0.85, 0], 21),
    ):
        z = np.subtract(eye, target)
        z /= np.linalg.norm(z)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        rotation = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_quat()
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append({"name": name, "camera": len(doc["cameras"]),
                             "translation": eye, "rotation": rotation.tolist()})
        doc["cameras"].append({"name": name, "type": "perspective",
                               "perspective": {"yfov": np.deg2rad(fov), "znear": 0.01, "zfar": 100}})


def write_geometry(geometry: dict, bindings: dict, instances: dict) -> dict:
    doc = {"asset": {"version": "2.0", "generator": "Metallic ImportLisbeth"},
           "accessors": [], "bufferViews": [], "nodes": [], "meshes": [], "materials": [],
           "scene": 0, "scenes": [{"nodes": []}]}
    data = bytearray()

    def accessor(array: np.ndarray, semantic: str):
        elements = array.shape[1] if array.ndim == 2 else 1
        index = len(doc["accessors"])
        is_index = semantic == "indices"
        data.extend(bytes(-len(data) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": array.nbytes,
                                   "target": 34963 if is_index else 34962})
        data.extend(array.tobytes())
        item = {"bufferView": index, "count": len(array), "componentType": 5123 if is_index else 5126,
                "type": "SCALAR" if is_index else f"VEC{elements}"}
        if semantic == "POSITION":
            item.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        doc["accessors"].append(item)
        return index

    indices = {}
    overrides = []
    for name, instance in sorted(instances.items()):
        index = len(indices)
        indices[name] = index
        source_name = "Lisbeth_" + name
        doc["materials"].append({"name": source_name, "doubleSided": instance["features"]["doubleSided"]})
        if name.startswith(("Cloth3_", "Cloth5_", "Cloth9_")):
            group = 4
        elif name.startswith(("Cloth2", "Cloth10")):
            group = 5
        else:
            group = 3
        overrides.append({
            "sourceId": "lisbeth", "materialIndex": index, "sourceName": source_name,
            "materialAsset": {"root": "../../..", "uri": uri(OUT / "Materials" / (name + ".material"))},
            "properties": {"toonSurfaceMask": MASKS.get(name, group * 16 + 8)},
        })

    for name, (attrs, faces) in geometry.items():
        if name == "EyesPlus":
            continue
        index = len(doc["meshes"])
        source_name = "Lisbeth_" + name
        primitive = {"attributes": {k: accessor(v, k) for k, v in attrs.items()},
                     "indices": accessor(faces.reshape(-1), "indices"), "material": indices[bindings[name]]}
        doc["scenes"][0]["nodes"].append(index)
        doc["nodes"].append({"name": source_name, "mesh": index})
        doc["meshes"].append({"name": source_name, "primitives": [primitive]})

    add_cameras(doc)
    doc["buffers"] = [{"uri": "Lisbeth.bin", "byteLength": len(data)}]
    (OUT / "Lisbeth.bin").write_bytes(data)
    write_json(OUT / "Lisbeth.gltf", doc)
    return {
        "version": 4,
        "sources": [{"id": "lisbeth", "path": "LisbethGF2/Lisbeth.gltf"},
                    {"id": "studio", "path": "../../../Characters/Gemini/Studio.glb"}],
        "nodes": [], "materials": overrides,
        "world": {
            "environment": {
                "enabled": True, "visible": True, "path": "../../WhiteStudio02/white_studio_02_4k.exr",
                "colorSpace": "lin_rec709", "intensity": 0.55, "rotationDegrees": 270,
                "sun": {"enabled": True, "irradianceMode": "photometric", "illuminance": 1.65,
                        "direction": [0.8832716, -0.2259532, -0.410824], "color": [1, 0.975, 0.95]},
                "moon": {"enabled": False},
            },
            "lighting": {"exposureEV100": 0.0, "autoExposure": {"enabled": False}, "lights": []},
            "grooms": [],
        },
    }


def build(source: Path) -> None:
    parts, assets = read_prefab(source)
    geometry = {n: mesh_data(mesh) for n, (mesh, _) in parts.items()}
    bindings = {n: mat.stem.removeprefix("M_Lisbeth_") for n, (_, mat) in parts.items()}
    overlay = material_data(parts["EyesPlus"][1], assets)
    for folder in ("Textures", "Materials"):
        (OUT / folder).mkdir(exist_ok=True, parents=True)
    instances = {}
    for part, name in bindings.items():
        if part == "EyesPlus" or name in instances:
            continue
        instance = material_instance(name, parts[part][1], assets, geometry, overlay)
        instances[name] = instance
        write_json(OUT / "Materials" / (name + ".material"), instance)
    scene = write_geometry(geometry, bindings, instances)
    write_json(SCENE, scene)
    print(f"{len(parts)} active renderers -> {len(parts)-1} meshes including iris + cornea, {len(instances)} materials")
    print(SCENE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="VividRP Assets/lookdev/LisbethLookDev directory")
    build(parser.parse_args().source.resolve(strict=True))
