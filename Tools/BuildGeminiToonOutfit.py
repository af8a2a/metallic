"""Generate the two Gemini Toon silhouette studies in the original bind pose.

All pattern dimensions are in millimetres. The two skirts share topology and a
skin stream. Only the gathered portion below the waistband changes length.
"""

from copy import deepcopy
import json
from pathlib import Path
import struct

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
GEMINI = ROOT / "Asset/Characters/Gemini"
TOON = GEMINI / "Toon"
SCENES = ROOT / "Asset/LookDev/GroomShowcase/LocalCharacters"
SOURCE = "../../../Characters/Gemini/Toon/"
HEIGHT = 1743.0  # sole to crown, excluding ears and the flyaway
HEMS = (47, 52)
PALETTE = {
    "Navy": [0.079, 0.081, 0.248],
    "Violet": [0.331, 0.197, 0.735],
    "Ivory": [0.985, 0.924, 0.957],
    "Skin": [1.0, 0.75, 0.709],
}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


class FittedBase:
    """Read just the packed streams needed from the fitted 24N base."""

    def __init__(self):
        self.doc = read_json(TOON / "GeminiToonBase.gltf")
        self.buffers = []
        for b in self.doc["buffers"]:
            path = (TOON / b["uri"]).resolve(strict=True)
            if not path.is_relative_to(GEMINI):
                raise ValueError(f"Invalid Gemini buffer path {path}")
            data = path.read_bytes()
            if len(data) != b["byteLength"]:
                raise ValueError(f"Size mismatch for {path}")
            self.buffers.append(data)
        self.meshes = {m["name"]: m["primitives"][0] for m in self.doc["meshes"]}
        skin, = self.doc["skins"]
        self.joints = [self.doc["nodes"][j]["name"] for j in skin["joints"]]
        # Pattern weights address the existing native skin by joint index.
        for i, names in (
            (2, ["NPC Pelvis [Pelv]", "NPC Spine [Spn0]", "NPC Spine1 [Spn1]", "NPC Spine2 [Spn2]"]),
            (9, ["NPC L UpperArm [LUar]", "NPC L Forearm [LLar]"]),
            (13, ["NPC R UpperArm [RUar]", "NPC R Forearm [RLar]"]),
            (17, ["NPC L Calf [LClf]", "NPC L Foot [Lft ]"]),
            (21, ["NPC R Calf [RClf]", "NPC R Foot [Rft ]"]),
            (66, ["TrainUpper.l", "TrainLower.l", "Flounce.l", "TrainUpper.r", "TrainLower.r", "Flounce.r"]),
        ):
            if self.joints[i:i + len(names)] != names:
                raise ValueError(f"Gemini joint layout changed at index {i}, expected {names}")

    def array(self, idx):
        acc = self.doc["accessors"][idx]
        view = self.doc["bufferViews"][acc["bufferView"]]
        dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[acc["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        if "sparse" in acc or acc.get("byteOffset", 0) or "byteStride" in view:
            raise ValueError(f"Expected packed Gemini stream {idx}")
        a = np.frombuffer(self.buffers[view["buffer"]], dtype, acc["count"] * width, view.get("byteOffset", 0))
        if a.nbytes != view["byteLength"] or not np.isfinite(a).all():
            raise ValueError(f"Invalid Gemini stream {idx}")
        return a.reshape(-1, width)

    def piece(self, name, first, end):
        """Select a complete, contiguous set of original garment components."""
        prim = self.meshes["Gemini_" + name]
        faces = self.array(prim["indices"]).reshape(-1, 3).astype(int)
        inside = (faces >= first) & (faces < end)
        keep = inside.all(axis=1)
        if not np.array_equal(keep, inside.any(axis=1)) or len(np.unique(faces[keep])) != end - first:
            raise ValueError(f"{name} no longer has an isolated component at [{first}, {end})")
        attrs = prim["attributes"]
        pos, joints, weights, normal = (self.array(attrs[key])[first:end]
                                        for key in ("POSITION", "JOINTS_0", "WEIGHTS_0", "NORMAL"))
        return pos.astype(float) * 1000, faces[keep] - first, (joints, weights), normal

    def body_view(self):
        """Keep existing skin, fingers, tail and cap in their original buffers."""
        doc = new_document("GeminiToonForm", self.doc["asset"]["copyright"])
        buffers = {}
        # The masked eyes supply the two virtual eye pivots used by the rig.
        for name in ("Gemini_Body", "Gemini_Gloves", "Gemini_Tail", "Gemini_Eyes", "Gemini_HairCap"):
            src = self.meshes[name]
            material = deepcopy(self.doc["materials"][src["material"]])
            pbr = material["pbrMetallicRoughness"]
            for key in ("normalTexture", "occlusionTexture"):
                material.pop(key, None)
            for key in ("baseColorTexture", "metallicRoughnessTexture"):
                pbr.pop(key, None)
            prim = append_mesh(doc, name, material)
            for semantic, index in (src["attributes"] | {"indices": src["indices"]}).items():
                if semantic in ("JOINTS_0", "WEIGHTS_0"):
                    continue  # Metallic reads both from the shared native skin.
                acc = deepcopy(self.doc["accessors"][index])
                view = deepcopy(self.doc["bufferViews"][acc["bufferView"]])
                buf = view["buffer"]
                if buf not in buffers:
                    buffers[buf] = len(doc["buffers"])
                    doc["buffers"].append(self.doc["buffers"][buf])
                view["buffer"] = buffers[buf]
                append_stream(doc, prim, semantic, view, acc)
        return doc


def new_document(name, credit):
    return {
        "asset": {"version": "2.0", "generator": "Metallic / Tools/BuildGeminiToonOutfit.py", "copyright": credit},
        "scene": 0, "scenes": [{"name": name, "nodes": []}], "nodes": [], "meshes": [],
        "materials": [], "buffers": [], "bufferViews": [], "accessors": [],
    }


def append_mesh(doc, name, material):
    i = len(doc["meshes"])
    doc["scenes"][0]["nodes"].append(i)
    doc["nodes"].append({"name": name, "mesh": i})
    prim = {"attributes": {}, "material": i}
    doc["materials"].append(material)
    doc["meshes"].append({"name": name, "primitives": [prim]})
    return prim


def append_stream(doc, prim, semantic, view, acc):
    dst = prim if semantic == "indices" else prim["attributes"]
    dst[semantic] = len(doc["accessors"])
    acc["bufferView"] = len(doc["bufferViews"])
    doc["bufferViews"].append(view)
    doc["accessors"].append(acc)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def circle(count):
    return np.arange(count) * (2 * np.pi / count)


def blend(a, b, t):
    return a + (b - a) * t


def cubic(a, b, c, d, t):
    return a*(1-t)**3 + 3*t*(1-t)**2*b + 3*t*t*(1-t)*c + t**3*d


def skin(count, *influences):
    j = np.zeros((count, 4), dtype="<u2")
    w = np.zeros((count, 4), dtype="<f4")
    for slot, (joint, weight) in enumerate(influences):
        j[:, slot] = np.broadcast_to(joint, (count,))
        w[:, slot] = np.broadcast_to(weight, (count,))
    return j, w


def rigid(count, bone):
    return skin(count, (bone, 1))


def trunk(y):
    """Linear blend across the pelvis and three spine joints."""
    stops = np.array([1000., 1060., 1130., 1260.])
    y = np.clip(np.ravel(y), stops[0], stops[-1])
    i = np.searchsorted(stops[1:-1], y)
    t = (y - stops[i]) / (stops[i + 1] - stops[i])
    return skin(len(y), (2 + i, 1 - t), (3 + i, t))


def write_streams(doc, prim, data, bindings, skin_offset, name, p, f, j, w, n, uv):
    """Pack one glTF draw and its matching native four-weight skin slice."""
    if j.shape != (len(p), 4) or j.dtype != np.dtype("<u2") or w.shape != j.shape:
        raise ValueError(f"Expected four native joint indices and weights per vertex on {name}")
    # Interpolating a trim in pattern space promotes its weights to float64.
    # The native skin reader always consumes four little-endian floats.
    w = np.asarray(w, dtype="<f4")
    axis = np.eye(3)[np.argmin(abs(n), axis=1)]
    tangent = np.column_stack((unit(np.cross(axis, n)), np.ones(len(n))))
    for key, arr in (("POSITION", p / 1000), ("NORMAL", n), ("TANGENT", tangent),
                     ("TEXCOORD_0", uv), ("indices", f.reshape(-1, 1))):
        index = key == "indices"
        values = np.asarray(arr, dtype=("<u4" if index else "<f4"))
        view = {"buffer": 0, "byteOffset": len(data), "byteLength": values.nbytes,
                "target": 34963 if index else 34962}
        acc = {"componentType": 5125 if index else 5126, "count": len(values),
               "type": "SCALAR" if index else f"VEC{values.shape[1]}"}
        if key == "POSITION":
            acc.update(min=values.min(0).tolist(), max=values.max(0).tolist())
        append_stream(doc, prim, key, view, acc)
        data.extend(values.tobytes())
    mesh = {"meshName": name, "vertexCount": len(p)}
    for key, values in (("joints", j), ("weights", w)):
        mesh[key + "ByteOffset"] = skin_offset + len(bindings)
        mesh[key + "ByteLength"] = values.nbytes
        bindings.extend(values.tobytes())
    return mesh


class Pattern:
    """One draw per swatch. Preserve the construction order for shared skinning."""

    def __init__(self, label):
        self.label = label
        self.groups = {}

    def add(self, color, pos, faces, binding, normal=None):
        pos = np.asarray(pos, dtype=float).reshape(-1, 3)
        faces = np.asarray(faces, dtype=int).reshape(-1, 3)
        if normal is None:
            a, b, c = pos[faces].transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            normal = np.zeros_like(pos)
            for i in range(3):
                np.add.at(normal, faces[:, i], cross)
            normal = unit(normal)
        if isinstance(binding, int):
            binding = rigid(len(pos), binding)
        self.groups.setdefault(color, []).append((pos, faces, *binding, normal))

    def cloth(self, color, rows, binding, *, closed=True, reverse=False):
        p = np.asarray(rows)
        n, m, _ = p.shape
        a = np.arange((n - 1) * m).reshape(n - 1, m)
        b = np.roll(a, -1, axis=1)
        if not closed:
            a, b = a[:, :-1], b[:, :-1]
        f = np.stack((a, a + m, b, b, a + m, b + m), axis=-1).reshape(-1, 3)
        if reverse:
            f = f[:, ::-1]
        self.add(color, p, f, binding)

    def merged(self):
        for color, pieces in self.groups.items():
            offsets = np.cumsum([0] + [len(item[0]) for item in pieces[:-1]])
            faces = np.vstack([item[1] + offset for offset, item in zip(offsets, pieces)])
            pos, joints, weights, normal = (np.vstack([item[i] for item in pieces]) for i in (0, 2, 3, 4))
            if (len(pos) != len(joints) or not np.isfinite(pos).all() or not np.isfinite(normal).all()
                    or not np.allclose(weights.sum(axis=1), 1) or np.min(weights) < 0):
                raise ValueError(f"Invalid {self.label} {color} geometry or skin weights")
            yield color, pos, faces, joints, weights, normal

    def encode(self, credit, skin_offset):
        doc = new_document(self.label, credit)
        data, bindings = bytearray(), bytearray()
        meshes = []
        for color, p, f, j, w, n in self.merged():
            name = self.label + "_" + color
            prim = append_mesh(doc, name, {
                "name": name, "doubleSided": True,
                "pbrMetallicRoughness": {"baseColorFactor": [*PALETTE[color], 1.0],
                                         "metallicFactor": 0.0, "roughnessFactor": 0.88},
            })
            # The study has no fabric maps. Supply a valid planar UV stream.
            uv = p[:, :2] / 2000 + [0.5, 0]
            meshes.append(write_streams(doc, prim, data, bindings, skin_offset, name, p, f, j, w, n, uv))
        doc["buffers"].append({"byteLength": len(data)})
        header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
        header += b" " * (-len(header) % 4)
        blob = struct.pack("<4s3I4s", b"glTF", 2, 28 + len(header) + len(data), len(header), b"JSON")
        return blob + header + struct.pack("<I4s", len(data), b"BIN\0") + data, bindings, meshes


def oval(theta, y, width, front, back):
    return xyz(width * np.sin(theta), y, (front + back + (front - back) * np.cos(theta)) * .5)


def star(pattern, color, center, rx, ry, joint, depth=5, slope=0):
    # A single four-point silhouette, with a shallow central ridge.
    t = circle(8)
    scale = np.where(np.arange(8) % 2, .39, 1)
    y = ry * scale * np.sin(t)
    rim = xyz(rx * scale * np.cos(t), y, slope * y)
    points = np.vstack((rim, [0, 0, depth], [0, 0, -12])) + center
    faces = [[i, (i + 1) % 8, 8] for i in range(8)]
    faces.extend([i, 9, (i + 1) % 8] for i in range(8))
    pattern.add(color, points, faces, joint)


def bodice(pattern, base):
    # Reuse the fitted collar and its piping. No straps or corset boning.
    pattern.add("Navy", *base.piece("Velour", 16549, 16987))
    pattern.add("Ivory", *base.piece("Gilt", 16451, 17765))
    pattern.add("Violet", *base.piece("Gilt", 21695, 21791))
    pattern.add("Ivory", *base.piece("Iolite", 222, 318))

    a = circle(80)
    def shell(color, sections):
        rows = np.array([oval(a, *s) for s in sections])
        pattern.cloth(color, rows, trunk(rows[:, :, 1]))

    # A continuous waist between the crop top and high-rise belt.
    shell("Skin", [(1250, 121, 119, -76), (1210, 114, 104, -69),
                   (1170, 108, 100, -64), (1145, 107, 99, -62),
                   (1100, 114, 99, -68), (1070, 123, 101, -72)])
    upper = [(1323, 130, 82, -71), (1324, 155, 117, -96), (1300, 155, 138, -98),
             (1275, 150, 150, -96), (1253, 144, 148, -92),
             (1230, 138, 141, -87), (1208, 130, 126, -80),
             (1188 + 17*np.maximum(np.cos(a), 0)**5, 124, 117, -77)]
    shell("Navy", upper)
    # A high central point on the violet band echoes the waist V below.
    lift = 39 * np.maximum(1 - np.abs(np.sin(a)), 0) * np.maximum(np.cos(a), 0)
    shell("Violet", [(1204 + lift, 134 + .3 * lift, 132 + .58 * lift, -86),
                     (1188 + .92 * lift, 129 + .31 * lift, 126 + .7 * lift, -83),
                     (1169 + .83 * lift, 128 + .28 * lift, 118 + .6 * lift, -81),
                     (1172 + .83 * lift, 121 + .28 * lift, 110 + .6 * lift, -76)])

    # Map the large ivory kite and the halter straps to matching cross sections.
    # The side seams of the white panel meet the navy along the same curve.
    collar_to_chest = [
        # height, radius, front, back, half width of inset, half width of halter
        (1426, 101, 46, -71, 2, 43), (1409, 116, 56, -85, 22, 66),
        (1383, 144, 80, -96, 56, 92), (1357, 165, 98, -102, 86, 116),
        (1334, 169, 114, -103, 106, 139), (1324, 160, 122, -104, 93, 151),
        (1300, 159, 142, -102, 57, 152), (1275, 154, 154, -98, 24, 146),
        (1253, 148, 152, -94, 1, 137),
    ]
    for part, color in ((-1, "Navy"), (0, "Ivory"), (1, "Navy")):
        rows = []
        for y, r, front, back, inner, outer in collar_to_chest:
            start, end = {0: (-inner, inner), 1: (inner, outer), -1: (-outer, -inner)}[part]
            theta = np.arcsin(np.linspace(start, end, 17) / r)
            rows.append(oval(theta, y, r, front, back))
        pattern.cloth(color, rows, 5, closed=False)
    star(pattern, "Violet", (0, 1346, 109), 19, 32, 5, 6, -.73)
    star(pattern, "Ivory", (0, 1231, 154), 26, 33, 5, 6, .34)


def sleeves(pattern):
    # Bind-pose joint centres in mm. The long back corner hangs below the
    # wrist and the short front lip leaves the palm and facing visible.
    shoulder = np.array([163.51, 1364.97, -7.25])
    elbow = np.array([330.48, 1184.12, -2.96])
    wrist = np.array([446.75, 1055.3, 140.4])
    a = circle(56)
    c, s = np.cos(a), np.sin(a)
    def frame(start, end):
        n = unit(end - start)
        u = unit(np.array([-n[1], n[0], 0]))
        return c[:, None] * u + s[:, None] * np.cross(n, u)
    upper, lower = frame(shoulder, elbow), frame(elbow, wrist)
    folds = .027 * np.cos(6*a + .4) + .013 * np.sin(3*a - .4)
    # Bias the volume away from the ribs. The trailing point hangs behind
    # the arm instead of sweeping through the skirt during the walk.
    hang = np.maximum(1 - np.arccos(-s) / (np.pi*.59), 0)**1.25
    u = lower[0]
    v = lower[len(a)//4]
    axis = unit(wrist-elbow)
    fold = np.maximum(c + .27*s, 0)**2
    for sign, bone in ((1, 9), (-1, 13)):
        def sew(color, rings, inside=False):
            rows = np.asarray([p for p, _ in rings]) * [sign, 1, 1]
            forearm = np.repeat([w for _, w in rings], len(a))
            weights = skin(forearm.size, (bone, 1 - forearm), (bone+1, forearm))
            pattern.cloth(color, rows, weights, reverse=(sign == 1) != inside)

        def puff(t, r, scallop=0):
            along = t + scallop * np.sin(4*a - .7) - .046*c
            p = blend(shoulder, elbow, along[:, None]) + upper * (r*(1 + folds))[:, None]
            return p, 0.

        sew("Ivory", [puff(.39, 51), puff(.49, 48), puff(.64, 47), puff(.72, 45)])
        sew("Violet", [puff(.34, 46), puff(.275, 57, .016), puff(.255, 61, .023),
                       puff(.29, 61, .021), puff(.39, 51)])
        sew("Navy", [puff(.675, 51), puff(.708, 52), puff(.802, 51)])

        def bell(t, radius, drop, weight, inset=0):
            center = shoulder + t*(elbow-shoulder) if t < 1 else elbow+(t-1)*(wrist-elbow)
            radial = blend(upper, lower, weight)
            flare = np.clip((t-1.02)/.67, 0, 1)
            pleat = 1 + folds*(1 + drop*.008) + .026 * np.cos(4*a + t)
            opening = (c*(.754 + .32*c))[:, None]*u + (.81*s)[:, None]*v
            p = center + blend(radial, opening, flare) * ((radius - inset) * pleat)[:, None]
            p += (hang*drop)[:, None] * (.70*axis - .78*v - .02*u)
            # Extend only the outer lip so the palm remains visible inside.
            p += (.64*fold*drop)[:, None] * (axis - .38*u)
            return p, weight

        start = [puff(.802, 51), bell(.91, 54, 1, .17),
                 bell(1.02, 57, 4, .55), bell(1.24, 64, 17, .91)]
        edge = bell(1.765, 115, 134, 1)
        binding = bell(1.825, 122, 149, 1)
        lip = bell(1.99, 113, 184, 1)
        sew("Navy", start + [bell(1.45, 78, 41, 1), bell(1.64, 98, 86, 1), edge])
        sew("Violet", [edge, binding])
        sew("Ivory", [binding, bell(1.86, 126, 155, 1), bell(1.87, 105, 146, 1), lip])
        facing = bell(1.64, 98, 86, 1, 16)
        sew("Navy", [bell(1.34, 70, 28, 1, 11), facing], inside=True)
        sew("Ivory", [facing, bell(1.765, 115, 134, 1, 25),
                      bell(1.87, 105, 146, 1, 6), lip], inside=True)


def footwear(pattern, base):
    # Keep the rolling contact edge, widen the toe box above it.
    sole, faces, weights, _ = base.piece("Onyx", 0, 910)
    sole[:, 1] += np.maximum(0, sole[:, 1] - 5) * 1.16
    pattern.add("Violet", sole, faces, weights)
    boot, faces, weights, _ = base.piece("Boot", 0, 5044)
    boot[:, 1] = 47 + (boot[:, 1] - 22) * .83
    pattern.add("Navy", boot, faces, weights)

    a = circle(48)
    for sign, calf in ((1, 17), (-1, 21)):
        def sock(color, rows):
            points = []
            for y, w, d, tilt in rows:
                cx = np.interp(y, [115, 210, 310, 380], [168, 168, 163, 157])
                cz = np.interp(y, [115, 210, 310, 380], [3, -5, -8, -6])
                ripple = np.sin(a*3 + y/54) * 1.45
                points.append(xyz(sign*(cx + (w + ripple)*np.sin(a)),
                                  y + tilt*np.sin(a+.5) + ripple, cz + (d + ripple)*np.cos(a)))
            h = np.array(points)[:, :, 1].ravel()
            mix = np.clip((164 - h) / 68, 0., 1.)
            pattern.cloth(color, points, skin(h.size, (calf, 1-mix), (calf+1, mix)), reverse=sign < 0)

        # A short, asymmetric stocking edge keeps the lower leg from reading
        # as a single tube. Wide, staggered folds lead into the platform shoe.
        if sign == 1:
            sock("Navy", [(374, 50, 52, 3), (369, 51, 53, 3), (291, 43, 45, -2)])
        sock("Ivory", [(310, 39, 42, 4), (315, 47, 50, 4), (308, 48, 51, 4),
                       (263, 44, 49, -4), (238, 46, 51, -12), (225, 52, 56, -15),
                       (216, 49, 52, -14), (207, 44, 47, -8), (184, 50, 54, 9),
                       (171, 55, 58, 15), (161, 51, 54, 10), (154, 45, 51, 5),
                       (136, 52, 58, -6), (121, 57, 63, -12), (113, 53, 59, -12),
                       (118, 42, 54, -9)])
        sock("Violet", [(127, 54, 62, -10), (119, 58, 64, -11), (111, 57, 62, -12),
                        (106, 46, 59, -12)])


def lining(pattern, base):
    # This underlayer meets the 108 welded vertices of the existing legs. Split
    # it above the irregular boundary, interpolating both sides of the new seam
    # at the same edge locations so the shorts stay closed as the knees swing.
    p, faces, (j, w), n = base.piece("Velour", 0, 1775)
    # Drop the inseams below the fork of the legs. Both leg openings stay
    # separate, including when visible under the higher hem.
    side = np.clip((np.abs(p[:, 0]) - 14) / 120, 0, 1)
    height = p[:, 1] - 805 - 37 * side**2 * (3 - 2*side)
    faces_below = height[faces] < 0
    cut = faces[faces_below.any(1) & ~faces_below.all(1)]
    edges = np.unique(np.sort(np.vstack((cut[:, [0, 1]], cut[:, [1, 2]], cut[:, [2, 0]])), axis=1), axis=0)
    left, right = edges[height[edges].prod(axis=1) < 0].T
    crossings = {(a, b): len(p)+i for i, (a, b) in enumerate(zip(left, right))}
    t = (height[left] / (height[left] - height[right]))[:, None]
    def intersect(values):
        return blend(values[left], values[right], t)

    # The same bones may be packed into different slots at opposite ends.
    dense = np.zeros((len(p), len(base.joints)))
    np.add.at(dense, (np.arange(len(p))[:, None], j), w)
    mixed = intersect(dense)
    order = np.argsort(-mixed, axis=1)[:, :4]
    seam_w = np.take_along_axis(mixed, order, axis=1)
    p = np.vstack((p, intersect(p)))
    n = np.vstack((n, unit(intersect(n))))
    j = np.vstack((j, order.astype("<u2")))
    w = np.vstack((w, seam_w.astype("<f4")))
    for color, keep in (("Navy", height >= 0), ("Skin", height < 0)):
        triangles = faces[keep[faces].all(1)].tolist()
        for tri in cut:
            polygon = []
            for a, b in zip(tri, np.roll(tri, -1)):
                if keep[a]:
                    polygon.append(a)
                if keep[a] != keep[b]:
                    polygon.append(crossings[min(a, b), max(a, b)])
            triangles.extend((polygon[0], polygon[i-1], polygon[i]) for i in range(2, len(polygon)))
        ids, remap = np.unique(np.ravel(triangles), return_inverse=True)
        pattern.add(color, p[ids], remap.reshape(-1, 3), (j[ids], w[ids]), n[ids])


def waist_seam(a):
    dip = 22 * (1 - np.abs(np.sin(a))) * np.maximum(np.cos(a), 0)
    return oval(a, 1052 - dip, 162, 138, -106)


def belt(pattern, base):
    lining(pattern, base)
    a = circle(144)
    dip = 37 * (1 - np.abs(np.sin(a))) * np.maximum(np.cos(a), 0)
    # The skirt attaches to this rim. Match its positions and pelvis weight
    # exactly, so the pleats cannot cut a scalloped hole in the waistband.
    navy = np.array([oval(a, 1149 - dip, 113, 105, -69),
                     oval(a, 1124 - dip*.90, 124, 114, -76),
                     oval(a, 1091 - dip*.75, 140, 124, -90), waist_seam(a)])
    j, w = trunk(navy[:, :, 1])
    j[-len(a):], w[-len(a):] = rigid(len(a), 2)
    pattern.cloth("Navy", navy, (j, w))
    ivory = np.array([oval(a, 1152 - dip, 114, 106, -70), oval(a, 1145 - dip, 118, 110, -73)])
    pattern.cloth("Ivory", ivory, trunk(ivory[:, :, 1]))
    star(pattern, "Violet", (0, 1089, 130), 30, 37, 4, 8, -.48)
    star(pattern, "Ivory", (0, 1089, 138), 19, 25, 4, 4, -.48)


def skirt(hem):
    pattern = Pattern("GeminiToonSkirt")
    # Front is theta=0. The gussets open towards the outer thigh. Keep skin
    # weights in pattern coordinates so raising the hem has no rig side effects.
    def panel(color, a, t_values, bottom, relief, folds):
        p, sway = [], []
        phase = 14*a + .59*np.sin(3*a) + .34
        seam = waist_seam(a)
        for t in t_values:
            turn = np.clip((t-.845)/.14, 0, 1)
            pleat = (np.cos(phase+.28*t) - .31*np.cos(2*phase+.56*t)) * folds * t**1.65
            drape = relief * (1 - (1-t)**3) + pleat * (1+.24*turn)
            # The rising ends of the wrap sit nearer the hip than its point.
            reach = t * (1 - (bottom - HEIGHT * hem/100)/236) if relief else t
            y = blend(seam[:, 1], bottom, t)
            # Clearance over the advancing thigh is local to the lower front.
            ease = 28*t*t*np.sin(2*a)**2
            delta = oval(a, 0, 70*reach + drape + 7*turn, 34*t + drape + ease, -49*t - drape)
            p.append(xyz(seam[:, 0], y, seam[:, 2]) + delta)
            sway.append(.87 * t**1.6 * np.ones_like(a))
        w = np.ravel(sway)
        side = np.tile(np.clip(.5 + 1.8*np.sin(a), 0, 1), len(p))
        binding = skin(len(w), (2, 1-w), (68, w*side), (71, w*(1-side)))
        pattern.cloth(color, p, binding, closed=False)

    a = np.linspace(-np.pi, np.pi, 145)
    def edge(q):
        return (HEIGHT * hem/100 + 16*np.sin(q+.15) - 12*np.sin(2*q-.4) - 6*np.cos(q)
                + 6*np.sin(14*q + .59*np.sin(3*q)) - 11*np.maximum(-np.cos(q), 0))
    # White flounce with a gathered seam and one visible turn-under.
    panel("Ivory", a, [0, .16, .35, .55, .72, .81], edge(a), 0, 15)
    panel("Violet", a, [.81, .842], edge(a), 0, 15)
    panel("Ivory", a, [.842, .9, .975, 1], edge(a), 0, 15)
    # One offset wrap with a pointed front and a rising cut over the right leg.
    a = np.arange(-30, 11) * np.pi/72
    point = HEIGHT * hem/100 + np.interp(a, [-1.31, -.84, -.58, -.23, .15, .44], [93, 69, 53, 26, 59, 91])
    panel("Navy", a, [0, .16, .38, .6, .8, .94], point, 13, 3)
    panel("Ivory", a, [.94, .965], point, 13, 3)
    panel("Navy", a, [.965, 1], point, 13, 3)

    # Long, split, open-sided panels. The centre back remains open for the tail.
    start = np.arange(30, 57) * np.pi/72
    x0, y0, z0 = waist_seam(start).T
    u = np.linspace(0, 1, len(start))
    # Place the corner on the tenth of the 26 intervals, towards the outside.
    corner = np.minimum(u / (10/26), (1-u) / (16/26))
    bow = np.sin(u * np.pi)
    for sign, train in ((1, 66), (-1, 69)):
        def side_panel(color, levels):
            points, weights = [], []
            for t in levels:
                # Wrap over the widest pleat, turn behind the hand, then fan
                # back out below the fingertips. Both hems use the same cuts.
                y = blend(y0, 664 - 119*corner + sign*10 + 46*u, t)
                x = cubic(x0, 324 - 108*u + 25*bow, 152 - 13*u, 355 - 173*u + 13*bow, t)
                z = cubic(z0, -102 - 75*u, -167 - 43*u, -147 - 127*u - 13*bow, t)
                points.append(xyz(sign*x, y, z))
                weights.append(np.full(len(u), t))
            t = np.ravel(weights)
            upper = .71 * np.clip(t*3, 0, 1)
            lower = .71 * np.clip((t-.37)*1.45, 0, 1)
            skinning = skin(len(t), (2, 1-upper), (train, upper-lower), (train+1, lower))
            pattern.cloth(color, points, skinning, closed=False, reverse=sign < 0)
        side_panel("Navy", [0, .11, .21, .26, .32, .41, .50, .56, .62, .68, .74])
        side_panel("Violet", [.74, .81, .87, .915])
        side_panel("Ivory", [.915, .93])
        side_panel("Violet", [.93, 1])
    return pattern


def swatch(color):
    skin_color = color == "Skin"
    values = {
        0: [.92, .63, .69, 1] if skin_color else [.55, .51, .76, 1],
        1: [1, .50, .46, 1] if skin_color else [.75, .56, .94, 1],
        2: [1, .92, .95, 1] if skin_color else [.73, .69, 1, 1],
        3: .44 if skin_color else .80, 4: .40, 5: .13 if skin_color else .085,
        6: .04, 7: .012, 8: .60, 9: .9, 10: 0., 11: [*PALETTE[color], 1], 12: 0.,
    }
    return {
        "type": "Metallic.MaterialInstance", "version": 1, "definitionVersion": 1,
        "definition": "asset://Materials/StylizedToon.materialdef",
        "features": {"doubleSided": True, "alphaMode": "opaque"},
        "parameters": {"normalScale": 0., "occlusionStrength": 0., "ior": 1.45},
        "valueParameters": {str(k): (v if isinstance(v, list) else [v]*4) for k, v in values.items()},
    }


def override(source, index, name, color):
    return {
        "sourceId": source, "materialIndex": index, "sourceName": name,
        "materialAsset": {"root": "../../..", "uri": f"asset://Characters/Gemini/Toon/Materials/Fit{color}.material"},
        "properties": {"toonSurfaceMask": 26 if color == "Skin" else 56},
    }


def build():
    base = FittedBase()
    form = base.body_view()
    garment = Pattern("GeminiToonOutfit")
    bodice(garment, base)
    belt(garment, base)
    sleeves(garment)
    footwear(garment, base)
    credit = form["asset"]["copyright"]
    outfit_blob, bindings, outfit_meshes = garment.encode(credit, 0)
    skirts = {}
    for hem in HEMS:
        blob, sk, meshes = skirt(hem).encode(credit, len(bindings))
        if not skirts:
            skirt_bindings, skirt_meshes = sk, meshes
        elif sk != skirt_bindings or meshes != skirt_meshes:
            raise ValueError("The two skirt lengths must share the same skin and topology")
        skirts[hem] = blob

    scene = read_json(SCENES / "GeminiToon.metallic_scene.json")
    rig = read_json(SCENES / "GeminiToon.mcrig.json")
    main, = [s for s in rig["sources"] if s["sourceId"] == "main"]
    old_meshes = {m["meshName"]: m for m in main["meshes"]}
    main["meshes"] = [old_meshes[m["name"]] for m in form["meshes"]]
    main_source, = [s for s in scene["sources"] if s["id"] == "main"]
    main_source["path"] = SOURCE + "GeminiToonForm.gltf"
    old = {o["sourceName"]: o for o in scene["materials"] if o["sourceId"] == "main"}
    scene["materials"] = [o for o in scene["materials"] if o["sourceId"] != "main"]
    for i, mat in enumerate(form["materials"]):
        name = mat["name"]
        item = override("main", i, name, "Skin") if name in ("Gemini_Gloves", "Gemini_SkinBody") else old[name]
        item["materialIndex"] = i
        scene["materials"].append(item)
    for source, meshes in (("outfit", outfit_meshes), ("skirt", skirt_meshes)):
        rig["sources"].append({"sourceId": source, "skinBinary": SOURCE + "GeminiToonOutfit.mcskin.bin",
                               "meshes": meshes})
        for i, mesh in enumerate(meshes):
            name = mesh["meshName"]
            scene["materials"].append(override(source, i, name, name.rsplit("_", 1)[1]))
    scene["sources"].insert(-1, {"id": "outfit", "path": SOURCE + "GeminiToonOutfit.glb"})
    variant = {"id": "skirt"}
    scene["sources"].insert(-1, variant)
    preset = read_json(GEMINI / "GeminiToon.lookdev_preset.json")
    preset["rig"].update(posePreset="relaxed", clipPlaying=False)
    preset["camera"].update(orbitAzimuthOffsetDeg=-10, orbitElevationOffsetDeg=-2.5,
                            distanceScale=1.033, targetHeightOffsetM=-.003, focalLengthMm=160)

    write_json(TOON / "GeminiToonForm.gltf", form)
    (TOON / "GeminiToonOutfit.glb").write_bytes(outfit_blob)
    (TOON / "GeminiToonOutfit.mcskin.bin").write_bytes(bindings + skirt_bindings)
    write_json(SCENES / "GeminiToonFit.mcrig.json", rig)
    for color in PALETTE:
        write_json(TOON / "Materials" / f"Fit{color}.material", swatch(color))
    for hem, blob in skirts.items():
        skirt_file = f"GeminiToonSkirt{hem}.glb"
        (TOON / skirt_file).write_bytes(blob)
        variant["path"] = SOURCE + skirt_file
        name = f"GeminiToonFit_{hem}"
        path = SCENES / (name + ".metallic_scene.json")
        write_json(path, scene)
        preset["name"] = f"Gemini / Stage 25A / {hem}%"
        preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
        write_json(GEMINI / (name + ".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
