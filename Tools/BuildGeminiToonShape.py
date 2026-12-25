"""Build the Stage 25B body study on the Stage 25A 47% outfit.

The new views reuse every triangle, UV, material and native skin binding. Only
reshaped vertex streams are written to the shared sidecar. Work in bind-pose mm.
"""

from pathlib import Path

import numpy as np

from BuildGeminiToonBase import external_view
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, TOON, read_json, unit, write_json


VARIANT = "GeminiToonFit_25B"
SHAPE = "GeminiToonShape"
SOURCES = {"main": "Form", "toonFace": "Face", "toonHair": "Hair", "outfit": "Outfit"}
HEAD_SCALE = 1.094
CHIN_BASE = 1508.
# Keep the eyes almost stationary. The crown rises slightly and the chin
# drops towards the stand collar without changing any facial landmark ratio.
HEAD_PIVOT = np.array([0., 1602., 17.])


def ramp(a, b, value):
    t = np.clip((value - a) / (b - a), 0., 1.)
    return t*t*(3 - 2*t)


def bell(y, centre, radius):
    return np.exp(-((y - centre) / radius)**2)


def head(p):
    return HEAD_PIVOT + (p - HEAD_PIVOT) * HEAD_SCALE


def shoulder(p):
    """Carry the same clavicle slope through skin, halter, trim and upper sleeves."""
    x, y, z = p.T
    side = np.abs(x)
    top = ramp(1150, 1288, y) * (1 - ramp(218, 334, side))
    cap = ramp(55, 176, side)
    q = p.copy()
    q[:, 0] -= x * top * (.043 + .029*cap)
    q[:, 1] -= top * cap * (3 + 10*ramp(1290, 1415, y))
    q[:, 2] -= (z + 6) * top * (.036 + .036*cap)
    return q


def face(p):
    # The head mesh continues down under the collar. Below the chin blend
    # into precisely the same deformation as the 104 shared neck vertices.
    t = ramp(1465, CHIN_BASE, p[:, 1])[:, None]
    return (1 - t)*shoulder(p) + t*head(p)


def hand(p):
    # Shorten along the palm, preserving finger thickness and the cuff seam.
    side = np.sign(p[:, 0])
    axis = np.column_stack((.265*side, np.full(len(p), -.705), np.full(len(p), .658)))
    wrist = np.column_stack((446.75*side, np.full(len(p), 1055.3), np.full(len(p), 140.4)))
    length = np.sum((p - wrist)*axis, axis=1)
    return p - (.079*ramp(0, 78, length)*length)[:, None]*axis


def outfit(p):
    # Move all three swatches of the trailing cuff together so the walk's
    # backswing clears the longer reach of the uniformly scaled hair.
    x, y, z = p.T
    edge = ramp(320, 380, np.abs(x)) * bell(np.abs(x), 500, 63) * bell(y, 935, 65) * bell(z, 32, 70)
    delta = np.column_stack((7*np.sign(x)*edge, 5*edge, 7*edge))
    return body(p + delta)


def upper_sleeve(p):
    # Resolve the upper cuff in the arm's frame, sliding the inside of the
    # rolled lip towards the elbow. The navy band starts below this area.
    x, y, z = p.T
    dx, dy = np.abs(x) - 163.51, y - 1364.97
    along = .678*dx - .735*dy + .0174*(z + 7.25)
    inside = -.735*dx - .678*dy
    cuff = ramp(144, 164, np.abs(x))*ramp(1190, 1240, y)
    tip = ramp(24, 60, -inside)*(1 - ramp(52, 115, along))
    shift = (40*ramp(-25, 69, inside)*(1 - ramp(35, 140, along)) + 8*tip)*cuff
    pinch = (17*(np.maximum(inside - 16, 0)/47)**2.5*(1 - ramp(96, 150, along)) - 3.5*tip)*cuff
    delta = np.column_stack((np.sign(x)*(.678*shift + .735*pinch),
                             .678*pinch - .735*shift, .0174*shift))
    return outfit(p + delta)


def leg(p):
    """Shape each leg around its own axis. Keep the boot and pelvis fixed."""
    x, y, z = p.T
    active = ramp(215, 340, y) * (1 - ramp(740, 855, y))
    knee = bell(y, 508, 34)
    calf = bell(y, 456, 48)
    ankle = bell(y, 328, 72)
    centre = 139.7 - .135*(y - 521)
    taper = .083 + .037*bell(y, 565, 55) - .071*knee - .071*calf + .059*ankle
    bias = 4*bell(y, 548, 111) + 2*bell(y, 738, 84)
    q = p.copy()
    # Fade into the uncut panel above the two leg openings.
    q[:, 0] -= np.sign(x)*active*ramp(0, 24, np.abs(x))*((np.abs(x) - centre)*taper + bias)
    q[:, 1] += active*(11*bell(y, 505, 75) + 3*calf)
    q[:, 2] -= active*((z - 6)*(.086 - .046*calf + .055*ankle) + 6*bell(y, 529, 54))
    return q


def body(p):
    # The feet, skinned underlayer, stockings and gaiters all use this map.
    # The bell sleeves end above the leg transition even when unposed.
    return shoulder(leg(p))


def deformation(name):
    if name == "GeminiToon_Head":
        return face
    if name in ("Gemini_Eyes", "Gemini_HairCap") or name.startswith(("GeminiToon_", "Gemini_Toon")):
        return head
    if name == "Gemini_Gloves":
        return hand
    if name in ("GeminiToonOutfit_Violet", "GeminiToonOutfit_Ivory"):
        return upper_sleeve
    if name == "GeminiToonOutfit_Navy":
        return outfit
    if name in ("Gemini_Body", "GeminiToonOutfit_Skin"):
        return body
    if name == "Gemini_Tail":
        return None
    raise ValueError(f"Unknown Gemini mesh {name}")


def frame(transform, p, normal, tangent):
    # Preserve the authored smooth normals and deliberate hard folds. The
    # differential maps tangent vectors, its inverse transpose maps normals.
    steps = np.eye(3) * .05
    jac = np.stack([(transform(p+h) - transform(p-h)) / .1 for h in steps], axis=2)
    if not np.all(np.linalg.det(jac) > 0):
        raise ValueError("Folded or singular silhouette transform")
    n = unit(np.linalg.solve(jac.transpose(0, 2, 1), normal[..., None])[..., 0])
    t = np.einsum("ijk,ik->ij", jac, tangent[:, :3])
    t = unit(t - n*np.sum(n*t, axis=1, keepdims=True))
    return n, np.column_stack((t, tangent[:, 3]))


def read_source(path):
    if path.suffix == ".glb":
        blob = path.read_bytes()
        return external_view(blob, path.name), [blob]
    doc = read_json(path)
    buffers = []
    for entry in doc["buffers"]:
        source = (path.parent / entry["uri"]).resolve(strict=True)
        if not source.is_relative_to(GEMINI):
            raise ValueError(f"Invalid Gemini buffer path {source}")
        blob = source.read_bytes()
        if len(blob) != entry["byteLength"]:
            raise ValueError(f"Unexpected size for {source}")
        buffers.append(blob)
    return doc, buffers


def make_view(path, data):
    doc, buffers = read_source(path)
    doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonShape.py"
    new_buffer = {"uri": SHAPE + ".bin"}
    doc["buffers"].append(new_buffer)
    for mesh in doc["meshes"]:
        transform = deformation(mesh["name"])
        if transform is None:
            continue
        primitive, = mesh["primitives"]
        attrs = primitive["attributes"]

        def array(key):
            acc = doc["accessors"][attrs[key]]
            view = doc["bufferViews"][acc["bufferView"]]
            width = 4 if key == "TANGENT" else 3
            count = acc["count"] * width
            if (acc["componentType"] != 5126 or acc["type"] != f"VEC{width}" or
                    "sparse" in acc or acc.get("byteOffset", 0) or "byteStride" in view or
                    view["byteLength"] != count*4):
                raise ValueError(f"Expected a packed {key} on {mesh['name']}")
            values = np.frombuffer(buffers[view["buffer"]], "<f4", count, view.get("byteOffset", 0))
            return values.reshape(-1, width).astype(float)

        p = array("POSITION") * 1000
        revised = {"POSITION": transform(p) / 1000}
        if transform is not head:
            n, t = array("NORMAL"), array("TANGENT")
            # Uniform scaling preserves the face's authored shading frame.
            region = p[:, 1] < CHIN_BASE if transform is face else slice(None)
            n[region], t[region] = frame(transform, p[region], n[region], t[region])
            revised.update(NORMAL=n, TANGENT=t)
        for key, values in revised.items():
            acc = doc["accessors"][attrs[key]]
            view = doc["bufferViews"][acc["bufferView"]]
            stream = values.astype("<f4")
            if not np.isfinite(stream).all() or stream.nbytes != view["byteLength"]:
                raise ValueError(f"Invalid {key} data on {mesh['name']}")
            view.update(buffer=len(buffers), byteOffset=len(data))
            data.extend(stream.tobytes())
            for bound, reduce in (("min", np.min), ("max", np.max)):
                if bound in acc:
                    acc[bound] = reduce(stream, axis=0).tolist()

    # The original collar sidecar may have no streams left in the body view.
    used = sorted({v["buffer"] for v in doc["bufferViews"]})
    doc["buffers"] = [doc["buffers"][i] for i in used]
    for v in doc["bufferViews"]:
        v["buffer"] = used.index(v["buffer"])
    return doc, new_buffer


def build():
    preset = read_json(GEMINI / "GeminiToonFit_47.lookdev_preset.json")
    scene = read_json(ROOT / preset["wardrobe"]["outfitScenePath"])
    sources = {s["id"]: s for s in scene["sources"]}
    data = bytearray()
    views = {}
    for key, suffix in SOURCES.items():
        source = sources[key]
        path = (SCENES / source["path"]).resolve(strict=True)
        if path.parent != TOON:
            raise ValueError(f"Unexpected Toon source {path}")
        output = TOON / f"{SHAPE}{suffix}.gltf"
        views[output] = make_view(path, data)
        source["path"] = Path(source["path"]).with_name(output.name).as_posix()
    (TOON / (SHAPE + ".bin")).write_bytes(data)
    for file, (doc, stream) in views.items():
        stream["byteLength"] = len(data)
        write_json(file, doc)
    # Preserve the body surface class and switch only these three overrides
    # to the skin ink group from StylizedOutlineParameters.h.
    skin_mask = (10 << 4) | (1 << 3) | 2
    for material in scene["materials"]:
        if material["sourceName"] in ("Gemini_SkinBody", "Gemini_Gloves", "GeminiToonOutfit_Skin"):
            material["properties"]["toonSurfaceMask"] = skin_mask
    scene_path = SCENES / (VARIANT + ".metallic_scene.json")
    write_json(scene_path, scene)
    preset["name"] = "Gemini / Stage 25B / 47%"
    preset["wardrobe"]["outfitScenePath"] = scene_path.relative_to(ROOT).as_posix()
    write_json(GEMINI / (VARIANT + ".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
