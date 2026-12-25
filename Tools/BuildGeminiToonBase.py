"""Build the fitted Toon outfit with Gemini.glb's vertex order and skin."""

import json
from pathlib import Path
import struct

import numpy as np


GEMINI = Path(__file__).resolve().parents[1] / "Asset/Characters/Gemini"
PARTS = {"Gemini_" + n for n in ("Velour", "Gilt", "Ivory", "Iolite", "Satin", "IrisSilk")}
COLLAR = GEMINI / "Toon/GeminiToonCollar.bin"
TRIM = GEMINI / "Toon/GeminiToonTrim.bin"
# Half-open vertex intervals and triangle counts in Gemini.glb. Only complete
# components may be removed. Keep the central star, its setting and the collar.
CHEST_DETAILS = {
    "Gemini_Gilt": (
        (12732, 12943, 304), (14678, 14889, 304),  # paired strap buckles
        (17765, 21695, 5712),  # necklace loops
        (22011, 23500, 1896),  # hanging stars and chain
    ),
    "Gemini_Ivory": ((1488, 1551, 96), (2181, 3290, 1636)),  # pearls and pendant
    "Gemini_Iolite": ((318, 414, 32),),  # pendant crystal
}
FITTED = {"Gemini_" + n for n in ("Body", "Velour", "Gilt", "Ivory", "Satin")}


def bind_collar(doc, data):
    # The fitted neck, collar and trim carry only position and tangent-frame
    # streams in original accessor order. Leave UVs and skin in the GLB.
    streams = {}
    for mesh in doc["meshes"]:
        if mesh["name"] in FITTED:
            primitive, = mesh["primitives"]
            for key, index in primitive["attributes"].items():
                if key in ("POSITION", "NORMAL", "TANGENT"):
                    streams[index] = key

    offset = 0
    for index, key in sorted(streams.items()):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        width = 4 if key == "TANGENT" else 3
        size = acc["count"] * width * 4
        if (acc["componentType"] != 5126 or acc["type"] != f"VEC{width}" or
                acc.get("byteOffset", 0) or "byteStride" in view or "sparse" in acc or
                view["byteLength"] != size or offset + size > len(data)):
            raise ValueError(f"Collar stream does not match Gemini accessor {index}")
        values = np.frombuffer(data, "<f4", acc["count"] * width, offset).reshape(-1, width)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite collar data at accessor {index}")
        for bound, reduce in (("min", np.min), ("max", np.max)):
            if bound in acc:
                acc[bound] = reduce(values, axis=0).tolist()
        view.update(buffer=1, byteOffset=offset)
        offset += size
    if not offset or offset != len(data):
        raise ValueError("Unexpected Gemini Toon collar buffer size")
    doc["buffers"].append({"uri": COLLAR.name, "byteLength": offset})


def simplify_trim(name, triangles):
    remove = np.zeros(len(triangles), dtype=bool)
    for first, end, count in CHEST_DETAILS[name]:
        selected = (triangles >= first) & (triangles < end)
        subset = selected.all(axis=1)
        if (not np.array_equal(selected.any(axis=1), subset) or subset.sum() != count or
                np.unique(triangles[subset]).size != end - first or (remove & subset).any()):
            raise ValueError(f"{name} chest detail no longer matches vertices [{first}, {end})")
        remove |= subset
    return triangles[~remove]


def external_view(blob, uri):
    """Address packed GLB streams from a glTF variant without duplicating them."""
    magic, version, size, length, chunk = struct.unpack_from("<4s3I4s", blob)
    if (magic, version, size, chunk) != (b"glTF", 2, len(blob), b"JSON"):
        raise ValueError(f"Expected a glTF 2 JSON header in {uri}")
    start = 28 + length
    if struct.unpack_from("<I4s", blob, start - 8) != (len(blob) - start, b"BIN\0"):
        raise ValueError(f"Invalid binary chunk in {uri}")
    doc = json.loads(blob[20:20 + length])
    buffer, = doc["buffers"]
    # The external buffer includes the GLB header and JSON, unlike the embedded BIN.
    buffer.update(uri=uri, byteLength=len(blob))
    for view in doc["bufferViews"]:
        view["byteOffset"] = start + view.get("byteOffset", 0)
    return doc


def build_outfit(blob, collar=None):
    doc = external_view(blob, "../Gemini.glb")
    doc["asset"].update(generator="Metallic / Tools/BuildGeminiToonBase.py",
                        copyright=doc["asset"]["copyright"].replace("README.md", "../README.md"))

    def array(index):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]]
        width = {"SCALAR": 1, "VEC4": 4}[acc["type"]]
        if acc.get("byteOffset", 0) or "byteStride" in view or "sparse" in acc:
            raise ValueError(f"Expected a packed Gemini accessor at {index}")
        values = np.frombuffer(blob, dtype, acc["count"] * width, view["byteOffset"])
        if values.nbytes != view["byteLength"]:
            raise ValueError(f"Unexpected size of Gemini buffer view at accessor {index}")
        return values.reshape(-1, width)

    skin, = doc["skins"]
    head, = (i for i, node in enumerate(skin["joints"]) if doc["nodes"][node]["name"] == "NPC Head [Head]")
    meshes = {m["name"]: m for m in doc["meshes"]}
    trim = bytearray()
    for name in sorted(PARTS):
        primitive, = meshes[name]["primitives"]
        attrs = primitive["attributes"]
        # Only the ornaments are rigidly attached to the head. The collar has blended weights.
        rigid = ((array(attrs["JOINTS_0"]) == head) & (array(attrs["WEIGHTS_0"]) == 1)).any(axis=1)
        triangles = array(primitive["indices"]).reshape(-1, 3)
        mask = rigid[triangles]
        count = int((~mask.any(axis=1)).sum())
        if not 0 < count < len(triangles) or mask[:count].any() or not mask[count:].all():
            raise ValueError(f"{name} no longer ends with a separate set of head ornaments")
        triangles = triangles[:count]
        indices = doc["accessors"][primitive["indices"]]
        view = doc["bufferViews"][indices["bufferView"]]
        # One packed draw per material keeps the rig's primitive mapping intact.
        # Only the three non-contiguous subsets need an external index stream.
        if name in CHEST_DETAILS:
            triangles = simplify_trim(name, triangles)
            trim.extend(bytes(-len(trim) % 4))
            view.update(buffer=2, byteOffset=len(trim))
            trim.extend(triangles.tobytes())
        indices["count"] = triangles.size
        view["byteLength"] = triangles.nbytes
    bind_collar(doc, COLLAR.read_bytes() if collar is None else collar)
    doc["buffers"].append({"uri": TRIM.name, "byteLength": len(trim)})
    return doc, bytes(trim)


def build_view(blob, collar=None):
    return build_outfit(blob, collar)[0]


if __name__ == "__main__":
    result, trim = build_outfit((GEMINI / "Gemini.glb").read_bytes())
    TRIM.write_bytes(trim)
    (GEMINI / "Toon/GeminiToonBase.gltf").write_bytes(
        (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
