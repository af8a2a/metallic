"""Check the shipped Gemini sample against its portable glTF skin and animation."""

import json
from pathlib import Path
import struct
import sys
import unittest

try:
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation, Slerp
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "scipy"}:
        raise
    print("Gemini asset tests require requirements-cpu.txt", file=sys.stderr)
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "Asset"
GEMINI = ASSET / "Characters/Gemini"
sys.path.insert(0, str(ROOT / "Tools"))
import BuildGeminiToonBase
import CookGroomV2 as groom


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_glb(path):
    glb = path.read_bytes()
    magic, version, size, length, kind = struct.unpack_from("<4s3I4s", glb)
    if (magic, version, size, kind) != (b"glTF", 2, len(glb), b"JSON"):
        raise ValueError(f"Invalid {path.name} header")
    data = glb[28 + length:]
    if struct.unpack_from("<I4s", glb, 20 + length) != (len(data), b"BIN\0"):
        raise ValueError(f"Invalid {path.name} binary chunk")
    return json.loads(glb[20:20 + length]), data


def triangles_intersect(left, right):
    """Test the overlapping bounding boxes on the triangle separating axes."""
    def bounds(faces):
        lower, upper = faces.min(axis=1), faces.max(axis=1)
        return cKDTree((lower + upper) / 2), (upper - lower) / 2

    a, ra = bounds(left)
    b, rb = bounds(right)
    candidates = a.sparse_distance_matrix(b, ra.max() + rb.max(), p=np.inf, output_type="ndarray")
    i, j = candidates["i"], candidates["j"]
    overlap = (abs(a.data[i] - b.data[j]) <= ra[i] + rb[j]).all(axis=1)
    if not overlap.any():
        return False
    p, q = left[i[overlap]], right[j[overlap]]
    u, v = p - np.roll(p, 1, axis=1), q - np.roll(q, 1, axis=1)
    n, m = np.cross(u[:, 0], u[:, 1]), np.cross(v[:, 0], v[:, 1])
    # Face normals, all edge pairs, and in-plane directions for coplanar pairs.
    pairs = np.cross(u[:, :, None], v[:, None, :]).reshape(len(p), 9, 3)
    axes = np.concatenate((n[:, None], m[:, None], pairs,
                           np.cross(u, n[:, None]), np.cross(v, m[:, None])), axis=1)
    x = np.einsum("nij,nkj->nik", axes, p)
    y = np.einsum("nij,nkj->nik", axes, q)
    return ((x.max(2) >= y.min(2)) & (y.max(2) >= x.min(2))).all(1).any()


class GeminiCharacterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preset = read_json(GEMINI / "GeminiWalk.lookdev_preset.json")
        cls.scene_path = ROOT / cls.preset["wardrobe"]["outfitScenePath"]
        cls.scene = read_json(cls.scene_path)
        cls.rig = read_json(cls.scene_path.with_name("GeminiFullBody.mcrig.json"))
        cls.character = read_json(cls.scene_path.parent / cls.rig["mcchar"])
        cls.skeleton = cls.character["skeleton"]
        cls.clip = ROOT / cls.preset["rig"]["animationClipPath"]
        cls.info = read_json(cls.clip.with_suffix(".json"))
        cls.doc, cls.data = read_glb(GEMINI / "Gemini.glb")
        cls.skin, = cls.doc["skins"]
        cls.bones = [cls.doc["nodes"][i] for i in cls.skin["joints"]]
        cls.names = [bone["name"] for bone in cls.bones]
        cls.rest = np.array([bone["translation"] for bone in cls.bones])
        cls.meshes = {m["name"]: m["primitives"][0] for m in cls.doc["meshes"]}

    def array(self, index, glb=None):
        # Gemini writes one tightly packed accessor per view.
        doc, data = (self.doc, self.data) if glb is None else glb
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        if isinstance(data, tuple):
            data = data[view["buffer"]]
        else:
            self.assertEqual(view["buffer"], 0)
        dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[acc["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
        result = np.frombuffer(data, dtype, width * acc["count"], view["byteOffset"])
        self.assertEqual(view["byteLength"], result.nbytes)
        return result.reshape(-1, width)

    def toon_base(self, path):
        self.assertEqual(path.resolve(), GEMINI / "Toon/GeminiToonBase.gltf")
        doc = read_json(path)
        files = [(path.parent / b["uri"]).resolve(strict=True) for b in doc["buffers"]]
        self.assertEqual(files, [GEMINI / "Gemini.glb", GEMINI / "Toon/GeminiToonCollar.bin",
                                 GEMINI / "Toon/GeminiToonTrim.bin"])
        buffers = tuple(file.read_bytes() for file in files)
        self.assertEqual(list(map(len, buffers)), [b["byteLength"] for b in doc["buffers"]])
        return doc, buffers

    def asset_uri(self, uri):
        self.assertTrue(uri.startswith("asset://"), uri)
        file = (ASSET / uri.removeprefix("asset://")).resolve(strict=True)
        self.assertTrue(file.is_relative_to(ASSET) and file.is_file(), uri)
        return file

    def test_public_scene(self):
        self.assertEqual(self.scene_path,
                         ASSET / "LookDev/GroomShowcase/LocalCharacters/GeminiFullBody.metallic_scene.json")
        self.assertEqual(self.scene["version"], 4)
        # The first source owns the groom attachment indices.
        sources = [(s["id"], (self.scene_path.parent / s["path"]).resolve(strict=True))
                   for s in self.scene["sources"]]
        self.assertEqual(sources, [("main", GEMINI / "Gemini.glb"), ("studio", GEMINI / "Studio.glb")])
        self.assertEqual((self.scene_path.parent / self.rig["mcchar"]).resolve(), GEMINI / "Gemini.mcchar.json")
        self.assertEqual(self.clip, GEMINI / "Animations/GeminiWalk.mcanim.bin")
        controls = self.preset["rig"]
        self.assertEqual(controls["posePreset"], "clip")
        self.assertTrue(controls["enabled"] and controls["clipPlaying"] and controls["clipLoop"])
        self.assertTrue(self.preset["groom"]["hairAppearance"]["enabled"])
        env = self.scene["world"]["environment"]
        self.assertTrue((self.scene_path.parent / env["path"]).resolve(strict=True).is_relative_to(ASSET))
        self.assertEqual(
            {m["sourceName"] for m in self.scene["materials"]},
            {
                "Gemini_Skin", "Gemini_SkinBody", "Gemini_Eyes",
                "Gemini_Velour", "Gemini_Gloves", "Gemini_Ears", "Gemini_EarFluff", "Gemini_Tail",
                "Gemini_Satin", "Gemini_IrisSilk", "Gemini_Lilac", "Gemini_Train", "Gemini_CorsetInset",
                "Gemini_Lace", "Gemini_Pearl", "Gemini_Gilt", "Gemini_Iolite", "Gemini_Ivory", "Gemini_Boot",
            },
        )
        for override in self.scene["materials"]:
            self.assertEqual(override["sourceId"], "main")
            self.assertEqual(self.doc["materials"][override["materialIndex"]]["name"], override["sourceName"])
            ref = override["materialAsset"]
            self.assertEqual((self.scene_path.parent / ref["root"]).resolve(), ASSET)
            material = read_json(self.asset_uri(ref["uri"]))
            self.assertEqual(read_json(self.asset_uri(material["definition"]))["implementation"], "OpenPBR.Value")
            for path in material["resources"].values():
                self.asset_uri(path)
        mat_by_name = {m["name"]: m for m in self.doc["materials"]}
        self.assertEqual(mat_by_name["Gemini_Lace"].get("alphaMode"), "MASK")
        self.assertEqual(mat_by_name["Gemini_Pearl"].get("alphaMode"), "BLEND")

    def toon_assets(self):
        preset = read_json(GEMINI / "GeminiToon.lookdev_preset.json")
        path = ROOT / preset["wardrobe"]["outfitScenePath"]
        scene = read_json(path)
        rig = read_json(path.with_name("GeminiToon.mcrig.json"))
        paths = {s["id"]: path.parent / s["path"] for s in scene["sources"]}
        return path, scene, rig, paths

    def test_toon_face_bindings(self):
        path, scene, rig, paths = self.toon_assets()
        self.assertEqual(scene["sources"][0]["id"], "toonFace")
        self.assertEqual(paths["toonFace"].resolve(), GEMINI / "Toon/GeminiToonOptimized_Face.glb")
        face = read_glb(paths["toonFace"])
        meshes = {m["name"]: m["primitives"][0] for m in face[0]["meshes"]}
        bindings = next(s for s in rig["sources"] if s["sourceId"] == "toonFace")
        self.assertEqual((path.parent / bindings["skinBinary"]).resolve(),
                         GEMINI / "Toon/GeminiToonOptimized_Face.mcskin.bin")
        self.assertCountEqual(meshes, ["GeminiToon_Head", "GeminiToon_Liner", "GeminiToon_Lacrimal"])
        self.assertCountEqual(meshes, [m["meshName"] for m in bindings["meshes"]])
        face_binary = (path.parent / bindings["skinBinary"]).read_bytes()
        offset = 0
        for entry in bindings["meshes"]:
            name = entry["meshName"]
            count = len(self.array(meshes[name]["attributes"]["POSITION"], face))
            offset, _, _ = self.read_toon_skin(face_binary, offset, entry, count)
        self.assertEqual(offset, len(face_binary))

        # The optimized head must keep its 104 neck-seam vertices welded to the optimized body.
        opt_main = read_glb(paths["main"])
        opt_main_meshes = {m["name"]: m["primitives"][0] for m in opt_main[0]["meshes"]}
        opt_head_pos = self.array(meshes["GeminiToon_Head"]["attributes"]["POSITION"], face)
        opt_body_pos = self.array(opt_main_meshes["Gemini_Body"]["attributes"]["POSITION"], opt_main)
        opt_neck_dist, _ = cKDTree(opt_body_pos).query(opt_head_pos)
        self.assertEqual(int((opt_neck_dist < 1e-6).sum()), 104)

        # Unoptimized GeminiToonFace.glb (shared by GeminiToonFit variants) must still align with
        # Gemini.glb skin slices and the GeminiToonBase.gltf neck seam.
        orig_face = read_glb(GEMINI / "Toon/GeminiToonFace.glb")
        orig_meshes = {m["name"]: m["primitives"][0] for m in orig_face[0]["meshes"]}
        original, = self.rig["sources"]
        slices = {m["meshName"]: m for m in original["meshes"]}
        self.assertCountEqual(orig_meshes, ["GeminiToon_Head", "GeminiToon_Liner", "GeminiToon_Lacrimal"])
        for name, prim in orig_meshes.items():
            source = name.replace("GeminiToon_", "Gemini_")
            self.assertEqual(len(self.array(prim["attributes"]["POSITION"], orig_face)), slices[source]["vertexCount"])
            np.testing.assert_array_equal(self.array(prim["indices"], orig_face),
                                          self.array(self.meshes[source]["indices"]), err_msg=name)
        head = self.meshes["Gemini_Head"]["attributes"]
        toon = orig_meshes["GeminiToon_Head"]["attributes"]
        np.testing.assert_array_equal(self.array(toon["TEXCOORD_0"], orig_face), self.array(head["TEXCOORD_0"]))
        body = self.array(self.meshes["Gemini_Body"]["attributes"]["POSITION"])
        distance, matching = cKDTree(body).query(self.array(head["POSITION"]))
        neck = distance < 1e-6
        self.assertEqual(int(neck.sum()), 104)
        base = self.toon_base(GEMINI / "Toon/GeminiToonBase.gltf")
        for key in ("POSITION", "NORMAL"):
            fitted = self.array(self.meshes["Gemini_Body"]["attributes"][key], base)
            np.testing.assert_array_equal(self.array(toon[key], orig_face)[neck], fitted[matching[neck]])

        overrides = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == "main"}
        for name in ("Gemini_Head", "Gemini_Liner", "Gemini_Lacrimal", "Gemini_Eyes",
                     "Gemini_Ears", "Gemini_EarFluff"):
            index = self.meshes[name]["material"]
            self.assertEqual(overrides[index]["sourceName"], self.doc["materials"][index]["name"])
            props = overrides[index]["properties"]
            self.assertEqual(props["alphaMode"], "MASK")
            self.assertLess(props["baseColorFactor"][3], props["alphaCutoff"])

        hair = read_glb(paths["toonHair"])
        eyes = next(m for m in hair[0]["meshes"] if m["name"] == "Gemini_ToonEyes")
        new_x = self.array(eyes["primitives"][0]["attributes"]["POSITION"], hair)[:, 0]
        old_x = self.array(self.meshes["Gemini_Eyes"]["attributes"]["POSITION"])[:, 0]
        for side in (-1, 1):
            old = old_x[old_x * side > 0] * side
            new = new_x[new_x * side > 0] * side
            self.assertLess((new.min() + new.max()) / 2, (old.min() + old.max()) / 2)

    def test_toon_eye_seams_and_ink(self):
        _, scene, _, paths = self.toon_assets()
        orig_face = read_glb(GEMINI / "Toon/GeminiToonFace.glb")
        orig_meshes = {m["name"]: m["primitives"][0] for m in orig_face[0]["meshes"]}
        orig_head = self.array(orig_meshes["GeminiToon_Head"]["attributes"]["POSITION"], orig_face)
        orig_wall = self.array(orig_meshes["GeminiToon_Lacrimal"]["attributes"]["POSITION"], orig_face)
        # The first lacrimal ring meets the skin. The skin subdivides each
        # edge once, so matching only the endpoints can leave a visible slit.
        ring = orig_wall.reshape(2, 6, 65, 3)[:, 0]
        midpoints = (ring[:, 1:] + ring[:, :-1]) * 0.5
        seam = np.concatenate((ring, midpoints), axis=1).reshape(-1, 3)
        distances, _ = cKDTree(orig_head).query(seam)
        self.assertLess(distances.max(), 1e-6)

        # Optimized face splits UV/tangent vertices on export, so verify the rim ring by position.
        face = read_glb(paths["toonFace"])
        meshes = {m["name"]: m["primitives"][0] for m in face[0]["meshes"]}
        head = self.array(meshes["GeminiToon_Head"]["attributes"]["POSITION"], face)
        wall = self.array(meshes["GeminiToon_Lacrimal"]["attributes"]["POSITION"], face)
        self.assertLess(cKDTree(wall).query(ring.reshape(-1, 3))[0].max(), 1e-6)
        self.assertLess(cKDTree(head).query(ring.reshape(-1, 3))[0].max(), 1e-6)

        hair = read_glb(paths["toonHair"])
        lashes, = (m["primitives"][0] for m in hair[0]["meshes"] if m["name"] == "Gemini_ToonEyelashes")
        binding, = (m for m in scene["materials"]
                    if m["sourceId"] == "toonHair" and m["materialIndex"] == lashes["material"])
        material = read_json(self.asset_uri(binding["materialAsset"]["uri"]))
        ink = self.asset_uri(material["resources"]["baseColorTexture"])
        self.assertEqual(ink, GEMINI / "Toon/Textures/ToonEyelash_Albedo.png")
        self.assertTrue(ink.is_file())
        uv = self.array(lashes["attributes"]["TEXCOORD_0"], hair)
        self.assertTrue(((uv > 0) & (uv < 1)).all())
        bands = np.floor(uv[:, 0] * 4)
        self.assertEqual(set(bands), {0, 1, 2, 3})
        faces = self.array(lashes["indices"], hair).reshape(-1, 3)
        self.assertFalse(np.ptp(bands[faces], axis=1).any())

    def test_toon_ear_bindings(self):
        path, scene, _, paths = self.toon_assets()
        hair, data = read_glb(paths["toonHair"])
        meshes = {m["name"]: m["primitives"][0] for m in hair["meshes"]}
        overrides = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == "toonHair"}
        palette = GEMINI / "Toon/Textures/ToonEarPalette.png"
        ranges = {}
        for part in ("Ears", "EarFluff"):
            index = meshes[f"Gemini_Toon{part}"]["material"]
            override = overrides[index]
            self.assertEqual(hair["materials"][index]["name"], f"Toon_{part}")
            self.assertEqual(override["sourceName"], hair["materials"][index]["name"])
            ref = override["materialAsset"]
            self.assertEqual((path.parent / ref["root"]).resolve(), ASSET)
            material_path = self.asset_uri(ref["uri"])
            self.assertEqual(material_path, GEMINI / f"Toon/Materials/Toon{part}.material")
            material = read_json(material_path)
            self.assertEqual(self.asset_uri(material["resources"]["baseColorTexture"]), palette)
            uv = self.array(meshes[f"Gemini_Toon{part}"]["attributes"]["TEXCOORD_0"], (hair, data))
            self.assertTrue(((uv >= 0) & (uv <= 1)).all())
            ranges[part] = uv[:, 0].min(), uv[:, 0].max()
        # The pink inner ear and the tufts sample different strips in the same palette.
        self.assertLess(ranges["Ears"][1], ranges["EarFluff"][0])

    def test_toon_ear_shells(self):
        _, _, _, paths = self.toon_assets()
        for glb_path in (GEMINI / "Toon/GeminiToonHair.glb", paths["toonHair"]):
            hair = read_glb(glb_path)
            meshes = {m["name"]: m["primitives"][0] for m in hair[0]["meshes"]}
            for name in ("Gemini_ToonEars", "Gemini_ToonEarFluff"):
                primitive = meshes[name]
                positions = self.array(primitive["attributes"]["POSITION"], hair)
                faces = self.array(primitive["indices"], hair).reshape(-1, 3)
                _, weld = np.unique(positions, axis=0, return_inverse=True)
                vertices = weld.ravel()[faces]
                edges = np.stack((vertices, np.roll(vertices, -1, axis=1)), axis=-1).reshape(-1, 2)
                self.assertFalse((edges[:, 0] == edges[:, 1]).any(), name)
                unique = np.unique(edges, axis=0)
                self.assertEqual(len(unique), len(edges), name)
                np.testing.assert_array_equal(unique, np.unique(edges[:, ::-1], axis=0), err_msg=name)

    def test_toon_hair_materials(self):
        _, scene, _, paths = self.toon_assets()
        hair = read_glb(paths["toonHair"])
        overrides = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == "toonHair"}
        meshes = {m["name"]: m["primitives"][0] for m in hair[0]["meshes"]}
        definition = GEMINI / "Toon/Materials/ToonHair.materialdef"
        program = read_json(definition)["surfaceProgram"]
        self.assertEqual(program["closure"]["name"], "StylizedToon")
        # R/G carry the facet and recess masks. B/A offset and shape the ring.
        paint = program["nodes"]["lockPaint"]
        self.assertEqual((paint["op"], paint["texture"]), ("textureSampleLinear", "custom0"))
        self.assertEqual(program["nodes"]["paintUV"]["args"][1][:2], [1 / 16, 1.0])
        # Ray cones use the original UV area. A column spans 1/16 of that area,
        # so the isotropic mip bias is log2(sqrt(1/16)) = -2.
        self.assertEqual(paint["footprint"], "RayCone")
        self.assertEqual(paint["args"], [{"ref": "paintUV"}, -2.0])
        atlas = GEMINI / "Toon/Textures/ToonHair_LockPaint.png"
        with atlas.open("rb") as f:
            header = f.read(26)
        self.assertEqual(header[:8], b"\x89PNG\r\n\x1a\n")
        width, height, bits, color_type = struct.unpack_from(">IIBB", header, 16)
        self.assertEqual((width % 16, bits, color_type), (0, 8, 6))  # 16 RGBA8 columns
        self.assertGreaterEqual(width, 16)
        self.assertGreater(height, 0)

        # Value IR counts both references and inline operators toward its 24-level limit.
        # A rejected material can still produce a valid snapshot with unshaded white hair.
        def check_depth(node, depth=0):
            self.assertLessEqual(depth, 24)
            if isinstance(node, dict):
                if "ref" in node:
                    check_depth(program["nodes"][node["ref"]], depth + 1)
                for arg in node.get("args", ()):
                    check_depth(arg, depth + 1)

        for node in program["closure"]["inputs"].values():
            check_depth(node)

        for part, surface in (("Bangs", 6), ("BackHair", 7)):
            primitive = meshes[f"Gemini_Toon{part}"]
            binding = overrides[primitive["material"]]
            # Only the two inked hair classes participate in inter-lock occlusion.
            self.assertEqual(binding["properties"]["toonSurfaceMask"], (9 << 4) | (1 << 3) | surface)
            material = read_json(self.asset_uri(binding["materialAsset"]["uri"]))
            self.assertEqual(self.asset_uri(material["definition"]), definition)
            self.assertEqual(self.asset_uri(material["resources"]["customTexture0"]), atlas)
            for texture in ("baseColorTexture", "metallicRoughnessTexture", "normalTexture"):
                self.assertTrue(self.asset_uri(material["resources"][texture]).is_file())
            values = material["valueParameters"]
            self.assertLess(values["3"][0], 0, part)
            v = self.array(primitive["attributes"]["TEXCOORD_0"], hair)[:, 1]
            center, width = values["14"][0], values["15"][0]
            self.assertGreater(width, 0, part)
            self.assertGreater(center - width, v.min(), part)
            self.assertLess(center + width, v.max(), part)
            self.assertLess(values["13"][0], v.max(), part)

    def test_toon_hair_uv_groups(self):
        _, _, _, paths = self.toon_assets()
        hair = read_glb(paths["toonHair"])
        meshes = {m["name"]: m["primitives"][0] for m in hair[0]["meshes"]}
        # Fractional U repeats the strand textures. Whole tiles select the painted
        # layers: crown (4), braids (5-7), curls (8), long hair (9), temples (10-12)
        # and bangs (13-15). Only the scalp spans several repeats in one surface.
        bangs = meshes["Gemini_ToonBangs"]
        bang_uv = self.array(bangs["attributes"]["TEXCOORD_0"], hair)
        self.assertTrue(np.isfinite(bang_uv).all())
        bang_tiles = np.floor(bang_uv[:, 0])
        self.assertEqual(set(bang_tiles), {13, 14, 15})
        faces = self.array(bangs["indices"], hair).reshape(-1, 3)
        self.assertFalse(np.ptp(bang_tiles[faces], axis=1).any())
        atlas = GEMINI / "Toon/Textures/ToonHair_LockPaint.png"
        with atlas.open("rb") as stream:
            width_per_tile = struct.unpack_from(">I", stream.read(20), 16)[0] // 16
        # The six crossing locks in column 14 have independent painted shadows.
        # Weld by position so normal/UV seam splits from glTF export do not split a single lock.
        local = faces[bang_tiles[faces[:, 0]] == 14]
        bang_pos = self.array(bangs["attributes"]["POSITION"], hair)
        _, bang_weld = np.unique(bang_pos.round(6), axis=0, return_inverse=True)
        wlocal = bang_weld.ravel()[local]
        links = coo_matrix((np.ones(wlocal.size), (wlocal.ravel(), np.roll(wlocal, 1, axis=1).ravel())),
                           shape=(int(bang_weld.max()) + 1, int(bang_weld.max()) + 1))
        _, labels = connected_components(links, directed=False)
        groups = np.unique(labels[wlocal])
        self.assertEqual(len(groups), 6)
        vert_group = labels[bang_weld.ravel()]
        spans = sorted((bang_uv[vert_group == group, 0].min(), bang_uv[vert_group == group, 0].max())
                       for group in groups)
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertGreaterEqual((start - end) * width_per_tile, 2)
        # Authored unoptimized BackHair must never cross UV region boundaries.
        orig_hair = read_glb(GEMINI / "Toon/GeminiToonHair.glb")
        orig_back = next(m["primitives"][0] for m in orig_hair[0]["meshes"] if m["name"] == "Gemini_ToonBackHair")
        orig_u = self.array(orig_back["attributes"]["TEXCOORD_0"], orig_hair)[:, 0]
        orig_tris = self.array(orig_back["indices"], orig_hair).reshape(-1, 3)
        orig_region = np.searchsorted([3.5, 5, 8, 9, 10, 11, 12], orig_u, side="right")
        self.assertFalse(np.ptp(orig_region[orig_tris], axis=1).any())

        back = meshes["Gemini_ToonBackHair"]
        uv = self.array(back["attributes"]["TEXCOORD_0"], hair)
        self.assertTrue(np.isfinite(uv).all())
        u = uv[:, 0]
        self.assertTrue(((u >= 0) & (u < 13)).all())
        triangles = self.array(back["indices"], hair).reshape(-1, 3)
        region = np.searchsorted([3.5, 5, 8, 9, 10, 11, 12], u, side="right")
        self.assertFalse(np.ptp(region[triangles], axis=1).any())
        # The two buns share 13 wraps and one core in five strips per tile.
        # The recessed crown fold uses the low-V area of tile 7.
        knot = (u >= 5) & (u < 8) & (uv[:, 1] >= 0.2)
        strips = np.where(knot, np.floor((u - 5) * 5), -1)
        self.assertFalse(np.ptp(strips[triangles], axis=1).any())
        position = self.array(back["attributes"]["POSITION"], hair)
        for side in (-1, 1):
            on_side = position[:, 0] * side > 0
            self.assertEqual(set(strips[knot & on_side]), set(range(14)))
            tiles = np.floor(u[on_side]).astype(int)
            self.assertTrue(set(range(4, 13)).issubset(tiles))

    def test_toon_bun_and_lash_winding(self):
        _, _, _, paths = self.toon_assets()
        for glb_path in (GEMINI / "Toon/GeminiToonHair.glb", paths["toonHair"]):
            hair = read_glb(glb_path)
            meshes = {m["name"]: m["primitives"][0] for m in hair[0]["meshes"]}
            for name in ("Gemini_ToonBackHair", "Gemini_ToonEyelashes"):
                primitive = meshes[name]
                attributes = primitive["attributes"]
                triangles = self.array(primitive["indices"], hair).reshape(-1, 3)
                if name == "Gemini_ToonBackHair":
                    # Only the bun wraps and cores are closed here. The flat crown
                    # ribbons deliberately use two-sided shading and bent normals.
                    u, v = self.array(attributes["TEXCOORD_0"], hair).T
                    bun = (u >= 5) & (u < 8) & (v >= 0.2)
                    triangles = triangles[bun[triangles].all(axis=1)]
                self.assertGreater(len(triangles), 0, name)
                a, b, c = self.array(attributes["POSITION"], hair)[triangles].transpose(1, 0, 2)
                geometric = np.cross(b - a, c - a)
                shaded = self.array(attributes["NORMAL"], hair)[triangles].mean(axis=1)
                aligned = np.sum(geometric * shaded, axis=1) > 0
                self.assertTrue(aligned.all(), f"{glb_path.name}:{name}")

    def test_toon_exported_frames(self):
        _, _, _, paths = self.toon_assets()
        for key in ("main", "toonFace", "toonHair"):
            glb = read_glb(paths[key])
            for mesh in glb[0]["meshes"]:
                name = mesh["name"]
                prim, = mesh["primitives"]
                attrs = prim["attributes"]
                n = self.array(attrs["NORMAL"], glb)
                t = self.array(attrs["TANGENT"], glb)
                np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5, err_msg=name)
                np.testing.assert_allclose(np.linalg.norm(t[:, :3], axis=1), 1, atol=1e-5, err_msg=name)
                np.testing.assert_array_equal(abs(t[:, 3]), np.ones(len(n)), err_msg=name)
                np.testing.assert_allclose(np.sum(n * t[:, :3], axis=1), 0, atol=1e-5, err_msg=name)
                f = self.array(prim["indices"], glb).reshape(-1, 3)
                x, y, z = self.array(attrs["POSITION"], glb)[f].transpose(1, 0, 2)
                self.assertTrue((np.sum(np.cross(y - x, z - x) * n[f].mean(axis=1), axis=1) > 0).all(), name)
                if name in ("GeminiToon_Head", "Gemini_ToonBangs", "Gemini_ToonBackHair"):
                    uv = self.array(attrs["TEXCOORD_1"], glb)
                    self.assertTrue(((uv >= 0) & (uv <= 1)).all(), name)
                    self.assertTrue((np.ptp(uv, axis=0) >= .95).all(), name)

    def test_toon_eye_islands_and_metalwork(self):
        _, _, _, paths = self.toon_assets()
        for key, name in (("toonHair", "Gemini_ToonEyes"), ("main", "Gemini_Gilt")):
            glb = read_glb(paths[key])
            prim = next(m["primitives"][0] for m in glb[0]["meshes"] if m["name"] == name)
            p = self.array(prim["attributes"]["POSITION"], glb)
            positions, weld = np.unique(p, axis=0, return_inverse=True)
            f = weld.ravel()[self.array(prim["indices"], glb).reshape(-1, 3)]
            e = np.column_stack((f.ravel(), np.roll(f, -1, axis=1).ravel()))
            if key == "main":
                # Hard metal facets may share positions, but never an edge with three faces.
                _, degree = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
                self.assertLessEqual(degree.max(), 2)
            else:
                links = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(positions), len(positions)))
                count, labels = connected_components(links, directed=False)
                self.assertEqual(count, 2)
                left, right = (np.unique(labels[positions[:, 0] * sign > 0]) for sign in (-1, 1))
                self.assertEqual((len(left), len(right)), (1, 1))
                self.assertNotEqual(left[0], right[0])

    def test_toon_local_material_bindings(self):
        _, scene, _, _ = self.toon_assets()
        materials = {m["sourceName"]: m for m in scene["materials"] if m["sourceId"] == "main"}
        for name, asset, mask in (("Iolite", "ToonStarCrystal", 0x68),
                                  ("Boot", "ToonBoot", 0x68), ("Tail", "ToonTail", 0x88)):
            binding = materials["Gemini_" + name]
            path = self.asset_uri(binding["materialAsset"]["uri"])
            self.assertEqual(path, GEMINI / "Toon/Materials" / (asset + ".material"))
            self.assertEqual(binding["properties"]["toonSurfaceMask"], mask)
            material = read_json(path)
            self.assertEqual(material["definition"], "asset://Materials/StylizedToon.materialdef")
            if name in ("Boot", "Tail"):
                source = read_json(GEMINI / "Materials" / (name + ".material"))
                self.assertEqual(material["resources"], source["resources"])
                self.assertEqual(material["features"]["doubleSided"], name == "Tail")

    def test_toon_back_hair_coverage(self):
        _, _, _, paths = self.toon_assets()
        hair = read_glb(paths["toonHair"])
        back, = (m["primitives"][0] for m in hair[0]["meshes"] if m["name"] == "Gemini_ToonBackHair")
        positions = self.array(back["attributes"]["POSITION"], hair)
        uv = self.array(back["attributes"]["TEXCOORD_0"], hair)
        triangles = self.array(back["indices"], hair).reshape(-1, 3)
        # Only the long hair (tile 9) should cover the centre behind the neck and shoulders.
        # Intersect its edges with horizontal planes and merge the projected X intervals.
        locks = positions[triangles[(np.floor(uv[triangles, 0]) == 9).all(axis=1)]]
        for height in (1.54, 1.45, 1.34, 1.25):
            above = locks[:, :, 1] >= height
            cuts = above != np.roll(above, -1, axis=1)
            a, b = locks[cuts], np.roll(locks, -1, axis=1)[cuts]
            t = (height - a[:, 1]) / (b[:, 1] - a[:, 1])
            x = (a[:, 0] + t * (b[:, 0] - a[:, 0])).reshape(-1, 2)
            end = -0.06
            for left, right in sorted(zip(x.min(axis=1), x.max(axis=1))):
                if left > end + 1e-6:
                    break
                end = max(end, right)
            self.assertGreaterEqual(end, 0.06, f"Gap in long hair at {height} m")

    def test_toon_outfit_excludes_head_accessories(self):
        path, _, rig, paths = self.toon_assets()
        view, buffers = self.toon_base(GEMINI / "Toon/GeminiToonBase.gltf")
        expected_view, trim = BuildGeminiToonBase.build_outfit(buffers[0], buffers[1])
        self.assertEqual(view, expected_view)
        self.assertEqual(buffers[2], trim)
        self.assertEqual(view["meshes"], self.doc["meshes"])

        # Verify the active optimized outfit retains synchronized skin slices and excludes head accessories.
        self.assertEqual(paths["main"].resolve(), GEMINI / "Toon/GeminiToonOptimized_Main.glb")
        opt_main = read_glb(paths["main"])
        opt_meshes = {m["name"]: m["primitives"][0] for m in opt_main[0]["meshes"]}
        main, = (s for s in rig["sources"] if s["sourceId"] == "main")
        self.assertEqual((path.parent / main["skinBinary"]).resolve(),
                         GEMINI / "Toon/GeminiToonOptimized_Main.mcskin.bin")
        self.assertCountEqual(opt_meshes, [m["meshName"] for m in main["meshes"]])
        opt_binary = (path.parent / main["skinBinary"]).read_bytes()
        head = self.names.index("NPC Head [Head]")
        parts = ("Velour", "Gilt", "Ivory", "Iolite", "Satin", "IrisSilk")
        clothing = {"Gemini_" + part for part in parts}
        offset = 0
        for entry in main["meshes"]:
            name = entry["meshName"]
            prim = opt_meshes[name]
            count = len(self.array(prim["attributes"]["POSITION"], opt_main))
            offset, joints, weights = self.read_toon_skin(opt_binary, offset, entry, count)
            if name in clothing:
                tris = self.array(prim["indices"], opt_main).reshape(-1, 3)
                rigid = ((joints == head) & (weights > 0.999)).any(axis=1)
                self.assertFalse(rigid[tris].all(axis=1).any(), name)
        self.assertEqual(offset, len(opt_binary))

        # Every original vertex (including the blended collar) must keep its skin binding.
        # Check original triangle ranges independently of the builder's vertex selection.
        # Preserve the main star and its setting between the necklace and pendant.
        omitted = {
            "Gemini_Gilt": ((19622, 19926), (22600, 22904), (27464, 33176), (33496, 35392)),
            "Gemini_Ivory": ((2032, 2128), (3100, 4736)),
            "Gemini_Iolite": ((256, 288),),
        }
        self.assertTrue(clothing.issubset(self.meshes))
        fitted = {"Gemini_" + part for part in ("Body", "Velour", "Gilt", "Ivory", "Satin")}
        for name, primitive in self.meshes.items():
            attrs = primitive["attributes"]
            height = self.array(attrs["POSITION"])[:, 1]
            for key, index in attrs.items():
                original = self.array(index)
                actual = self.array(index, (view, buffers))
                if name not in fitted or key not in ("POSITION", "NORMAL", "TANGENT"):
                    np.testing.assert_array_equal(actual, original, err_msg=name)
                    continue
                acc = view["accessors"][index]
                self.assertEqual(view["bufferViews"][acc["bufferView"]]["buffer"], 1)
                self.assertEqual(actual.shape, original.shape)
                self.assertTrue(np.isfinite(actual).all())
                changed = (actual != original).any(axis=1)
                self.assertTrue(changed.any(), name)
                allowed = (height > 1.397) & (height < 1.480)
                if name == "Gemini_Gilt" and key in ("NORMAL", "TANGENT"):
                    # Two rear facets meet at the bottom tip of the fitted brooch.
                    allowed[[21741, 21752]] = True
                self.assertFalse((changed & ~allowed).any(), name)
                if key != "POSITION":
                    np.testing.assert_allclose(np.linalg.norm(actual[changed, :3], axis=1), 1, atol=1e-5)
            idx = primitive["indices"]
            expected = self.array(idx).reshape(-1, 3)
            if name in clothing:
                joints = self.array(attrs["JOINTS_0"])
                weights = self.array(attrs["WEIGHTS_0"])
                rigid = ((joints == head) & (weights == 1)).any(axis=1)
                self.assertTrue(rigid.any(), name)
                expected = expected[~rigid[expected].all(axis=1)]
            index_view = view["bufferViews"][view["accessors"][idx]["bufferView"]]
            self.assertEqual(index_view["buffer"], 2 if name in omitted else 0, name)
            if name in omitted:
                keep = np.ones(len(expected), dtype=bool)
                for first, end in omitted[name]:
                    keep[first:end] = False
                self.assertEqual(np.intersect1d(expected[keep], expected[~keep]).size, 0, name)
                expected = expected[keep]
            actual = self.array(idx, (view, buffers)).reshape(-1, 3)
            np.testing.assert_array_equal(actual, expected, err_msg=name)

    def test_toon_collar(self):
        _, _, _, paths = self.toon_assets()
        base = self.toon_base(GEMINI / "Toon/GeminiToonBase.gltf")
        blob, collar, _ = base[1]
        with self.assertRaises(ValueError):
            BuildGeminiToonBase.build_view(blob, collar[:-4])
        with self.assertRaises(ValueError):
            BuildGeminiToonBase.build_view(blob, struct.pack("<f", float("nan")) + collar[4:])
        materials = GEMINI / "Toon/Materials"
        instance = read_json(materials / "ToonVelour.material")
        self.assertEqual(self.asset_uri(instance["definition"]), materials / "ToonVelour.materialdef")
        # The collar shader selects a single UV island. No triangle can cross its boundary.
        velour = self.meshes["Gemini_Velour"]
        u, v = self.array(velour["attributes"]["TEXCOORD_0"], base).T
        island = (abs(u - 0.16666667) <= 0.05555) & (abs(v - 0.3125) <= 0.0625)
        triangles = island[self.array(velour["indices"], base).reshape(-1, 3)]
        self.assertEqual(int(triangles.all(axis=1).sum()), 720)
        np.testing.assert_array_equal(triangles.any(axis=1), triangles.all(axis=1))
        collar_pos = self.array(velour["attributes"]["POSITION"], base)[island]
        self.assertGreater(collar_pos[:, 1].min(), 1.40)
        self.assertGreater(collar_pos[np.abs(collar_pos[:, 0]) < 0.02, 1].min(), 1.41)
        # Both lower wings must reach the shoulders without widening the neck.
        hem = collar_pos[v[island] == v[island].min()]
        self.assertLess(hem[:, 0].min(), -0.085)
        self.assertGreater(hem[:, 0].max(), 0.085)
        self.assertLess(np.abs(collar_pos[v[island] > 0.32, 0]).max(), 0.04)

        # Verify the decimated preview collar preserves island isolation and shoulder/neck bounds.
        opt_main = read_glb(paths["main"])
        opt_velour = next(m["primitives"][0] for m in opt_main[0]["meshes"] if m["name"] == "Gemini_Velour")
        ou, ov = self.array(opt_velour["attributes"]["TEXCOORD_0"], opt_main).T
        oisland = (abs(ou - 0.16666667) <= 0.05555) & (abs(ov - 0.3125) <= 0.0625)
        otris = oisland[self.array(opt_velour["indices"], opt_main).reshape(-1, 3)]
        self.assertGreater(int(otris.all(axis=1).sum()), 0)
        np.testing.assert_array_equal(otris.any(axis=1), otris.all(axis=1))
        opos = self.array(opt_velour["attributes"]["POSITION"], opt_main)[oisland]
        self.assertGreater(opos[:, 1].min(), 1.40)
        self.assertGreater(opos[np.abs(opos[:, 0]) < 0.02, 1].min(), 1.41)
        ohem = opos[ov[oisland] <= ov[oisland].min() + 1e-4]
        self.assertLess(ohem[:, 0].min(), -0.085)
        self.assertGreater(ohem[:, 0].max(), 0.085)
        self.assertLess(np.abs(opos[ov[oisland] > 0.32, 0]).max(), 0.04)

        # Only extend the rear mount into the fabric. All visible points and
        # the stone stay in the original position, including the lower tip.
        idx = self.meshes["Gemini_Gilt"]["attributes"]["POSITION"]
        brooch = slice(21695, 21791)
        source = self.array(idx)[brooch]
        fitted = self.array(idx, base)[brooch]
        mount = source[:, 2] < 0.052
        self.assertEqual(mount.sum(), 8)
        np.testing.assert_array_equal(fitted[~mount], source[~mount])
        np.testing.assert_array_equal(fitted[mount, :2], source[mount, :2])
        seam = collar_pos[(np.abs(collar_pos[:, 0]) < 1e-5) & (collar_pos[:, 2] > 0)]
        ring = seam[np.abs(seam[:, 1] - source[mount, 1].mean()) < 1e-5]
        self.assertEqual(len(ring), 2)
        self.assertTrue((fitted[mount, 2] < ring[:, 2].min()).all())

    def test_toon_strap_joins(self):
        base = self.toon_base(GEMINI / "Toon/GeminiToonBase.gltf")
        materials = GEMINI / "Toon/Materials"
        instance = read_json(materials / "ToonSatin.material")
        self.assertEqual(self.asset_uri(instance["definition"]), materials / "ToonVelour.materialdef")
        self.assertEqual(instance["valueParameters"]["13"], [1.0] * 4)
        straps = self.meshes["Gemini_Satin"]
        u, v = self.array(straps["attributes"]["TEXCOORD_0"], base).T
        mask = (u >= 2 / 3) & (v <= 0.2)
        np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(6062, 7362))
        faces = mask[self.array(straps["indices"], base).reshape(-1, 3)]
        np.testing.assert_array_equal(faces.any(axis=1), faces.all(axis=1))
        gold = self.array(self.meshes["Gemini_Gilt"]["attributes"]["POSITION"], base)
        satin = self.array(straps["attributes"]["POSITION"], base)
        # Each gold loop repeats its first point at the UV seam.
        collar = gold[16889:17327].reshape(-1, 6, 3)[:, :5].mean(axis=1)
        tips = np.array([gold[start + 72:start + 77].mean(axis=0)
                         for start in (12365, 12443, 14311, 14389)])
        shoulders = satin[mask].reshape(2, 26, 25, 3)[:, -1, [0, -1]].reshape(-1, 3)
        np.testing.assert_allclose(tips, shoulders, atol=1e-5)
        self.assertLess(cKDTree(collar).query(tips)[0].max(), 0.001)

    def test_toon_star_hairpin(self):
        _, scene, _, paths = self.toon_assets()
        hair = read_glb(paths["toonHair"])
        overrides = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == "toonHair"}
        meshes = {m["name"]: m["primitives"][0] for m in hair[0]["meshes"]}
        for part, material, texture in (("StarFrame", "ToonStarGold", "ToonStarGold_Albedo"),
                                        ("PrismStar", "ToonStarCrystal", "ToonStarPrism_LUT")):
            override = overrides[meshes[f"Gemini_Toon{part}"]["material"]]
            self.assertEqual(override["sourceName"], f"Toon_{part}")
            path = self.asset_uri(override["materialAsset"]["uri"])
            self.assertEqual(path, GEMINI / f"Toon/Materials/{material}.material")
            instance = read_json(path)
            self.assertEqual(self.asset_uri(instance["resources"]["baseColorTexture"]),
                             GEMINI / f"Toon/Textures/{texture}.png")
            attributes = meshes[f"Gemini_Toon{part}"]["attributes"]
            uv = self.array(attributes["TEXCOORD_0"], hair)
            self.assertTrue(((uv >= 0) & (uv <= 1)).all())
        # Weld the prism facets to count the main star and the two smaller pendants.
        crystal = meshes["Gemini_ToonPrismStar"]
        points = self.array(crystal["attributes"]["POSITION"], hair)
        unique, weld = np.unique(points.round(6), axis=0, return_inverse=True)
        tri = weld.ravel()[self.array(crystal["indices"], hair).reshape(-1, 3)]
        edges = (tri.ravel(), np.roll(tri, 1, axis=1).ravel())
        graph = coo_matrix((np.ones(tri.size), edges), shape=(len(unique), len(unique)))
        self.assertEqual(connected_components(graph, directed=False, return_labels=False), 3)

    def read_toon_skin(self, binary, offset, entry, count):
        name = entry["meshName"]
        self.assertEqual(entry["vertexCount"], count, name)
        streams = []
        for key, dtype in (("joints", "<u2"), ("weights", "<f4")):
            self.assertEqual(entry[key + "ByteOffset"], offset, name)
            values = np.frombuffer(binary, dtype, count * 4, offset).reshape(count, 4)
            self.assertEqual(entry[key + "ByteLength"], values.nbytes, name)
            streams.append(values)
            offset += values.nbytes
        joints, weights = streams
        self.assertLess(joints.max(), len(self.bones), name)
        self.assertTrue((weights >= 0).all(), name)
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-7, err_msg=name)
        return offset, joints, weights

    def test_toon_hair_skin(self):
        path, _, rig, paths = self.toon_assets()
        hair = read_glb(paths["toonHair"])
        meshes = {m["name"]: m["primitives"][0] for m in hair[0]["meshes"]}
        self.assertEqual(len(meshes), len(hair[0]["meshes"]))
        source, = (s for s in rig["sources"] if s["sourceId"] == "toonHair")
        self.assertCountEqual(meshes, [m["meshName"] for m in source["meshes"]])
        binary = (path.parent / source["skinBinary"]).read_bytes()
        offset = 0
        for entry in source["meshes"]:
            name = entry["meshName"]
            count = len(self.array(meshes[name]["attributes"]["POSITION"], hair))
            offset, _, _ = self.read_toon_skin(binary, offset, entry, count)
        self.assertEqual(offset, len(binary))

    def fit_assets(self, hem):
        preset = read_json(GEMINI / f"GeminiToonFit_{hem}.lookdev_preset.json")
        path = ROOT / preset["wardrobe"]["outfitScenePath"]
        scene = read_json(path)
        # From 25C onwards the rig follows the scene, which can serve several poses.
        prefix = "GeminiToonFit" if hem in (47, 52, "25B") else path.name.removesuffix(".metallic_scene.json")
        rig = read_json(path.with_name(prefix + ".mcrig.json"))
        paths = {s["id"]: (path.parent / s["path"]).resolve(strict=True) for s in scene["sources"]}
        return preset, scene, rig, paths

    def test_toon_fit_variants(self):
        _, original, rig, paths = self.toon_assets()
        a, first, shared, files = self.fit_assets(47)
        b, second, other, alternate = self.fit_assets(52)
        self.assertEqual(a["camera"], b["camera"])
        self.assertEqual(a["rig"], b["rig"])
        self.assertEqual(a["rig"]["posePreset"], "relaxed")
        self.assertEqual(a["camera"]["activePreset"], "fullbody")
        self.assertEqual(shared, other)
        self.assertEqual(first["materials"], second["materials"])
        self.assertEqual(first["world"], second["world"])
        self.assertEqual(files | {"skirt": alternate["skirt"]}, alternate)
        self.assertNotEqual(files["skirt"], alternate["skirt"])
        bindings = {s["sourceId"]: s for s in shared["sources"]}
        self.assertEqual(files["toonFace"], GEMINI / "Toon/GeminiToonFace.glb")
        self.assertEqual(files["toonHair"], GEMINI / "Toon/GeminiToonHair.glb")
        self.assertEqual((self.scene_path.parent / bindings["toonFace"]["skinBinary"]).resolve(),
                         GEMINI / "Gemini.mcskin.bin")
        self.assertEqual((self.scene_path.parent / bindings["toonHair"]["skinBinary"]).resolve(),
                         GEMINI / "Toon/GeminiToonHair.mcskin.bin")
        self.assertEqual([m for m in first["materials"] if m["sourceId"] == "toonHair"],
                         [m for m in original["materials"] if m["sourceId"] == "toonHair"])
        fit_face_mats = {m["sourceName"]: m for m in first["materials"] if m["sourceId"] == "toonFace"}
        orig_face_mats = {m["sourceName"]: m for m in original["materials"] if m["sourceId"] == "toonFace"}
        for name, override in fit_face_mats.items():
            self.assertEqual(override, orig_face_mats[name])
        # The original masked eyes are required even with toon eyeballs. They
        # supply the pivots which the runtime maps to the two virtual bones.
        form = read_json(files["main"])
        names = [m["name"] for m in form["meshes"]]
        self.assertCountEqual(names, ["Gemini_Body", "Gemini_Gloves", "Gemini_Eyes", "Gemini_Tail", "Gemini_HairCap"])
        original_main, = self.rig["sources"]
        original_slices = {m["meshName"]: m for m in original_main["meshes"]}
        self.assertEqual(bindings["main"]["skinBinary"], original_main["skinBinary"])
        self.assertEqual(bindings["main"]["meshes"], [original_slices[name] for name in names])
        for buf in form["buffers"]:
            self.assertEqual((files["main"].parent / buf["uri"]).stat().st_size, buf["byteLength"])

    def test_toon_fit_skin_and_proportions(self):
        _, scene, rig, files = self.fit_assets(47)
        _, _, _, alternate = self.fit_assets(52)
        bindings = {s["sourceId"]: s for s in rig["sources"]}
        self.assertEqual(bindings["outfit"]["skinBinary"], bindings["skirt"]["skinBinary"])
        binary = (self.scene_path.parent / bindings["outfit"]["skinBinary"]).read_bytes()
        lining = {}
        offset = 0
        for source in ("outfit", "skirt"):
            glb = read_glb(files[source])
            meshes = glb[0]["meshes"]
            overrides = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == source}
            entries = bindings[source]["meshes"]
            self.assertEqual([m["name"] for m in meshes], [m["meshName"] for m in entries])
            colors = ["Ivory", "Navy", "Violet"] + (["Skin"] if source == "outfit" else [])
            self.assertCountEqual([m["name"].rsplit("_", 1)[1] for m in meshes], colors)
            if source == "skirt":
                short = read_glb(alternate[source])
                self.assertEqual([m["name"] for m in meshes], [m["name"] for m in short[0]["meshes"]])
            for i, (mesh, entry) in enumerate(zip(meshes, entries)):
                prim, = mesh["primitives"]
                name = mesh["name"]
                color = name.rsplit("_", 1)[1]
                override = overrides[prim["material"]]
                self.assertEqual(override["sourceName"], name)
                path = self.asset_uri(override["materialAsset"]["uri"])
                self.assertEqual(path, GEMINI / "Toon/Materials" / f"Fit{color}.material")
                material = read_json(path)
                self.assertEqual(material["definition"], "asset://Materials/StylizedToon.materialdef")
                pbr = glb[0]["materials"][prim["material"]]["pbrMetallicRoughness"]
                self.assertEqual(pbr["baseColorFactor"], material["valueParameters"]["11"])
                p = self.array(prim["attributes"]["POSITION"], glb)
                n = self.array(prim["attributes"]["NORMAL"], glb)
                f = self.array(prim["indices"], glb).reshape(-1, 3)
                self.assertTrue(np.isfinite(p).all() and f.max() < len(p), name)
                np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6, err_msg=name)
                offset, joints, weights = self.read_toon_skin(binary, offset, entry, len(p))
                if source == "skirt":
                    alternate_prim, = short[0]["meshes"][i]["primitives"]
                    q = self.array(alternate_prim["attributes"]["POSITION"], short)
                    np.testing.assert_array_equal(f, self.array(alternate_prim["indices"], short).reshape(-1, 3))
                    np.testing.assert_array_equal(p[:, [0, 2]], q[:, [0, 2]])
                    delta = q[:, 1] - p[:, 1]
                    self.assertGreaterEqual(delta.min(), 0)
                    self.assertLessEqual(delta.max(), .05 * 1.743 + 1e-6)
                    if color == "Ivory":
                        # Measure the front flounce, excluding the long rear panels.
                        for points, hem in ((p, .47), (q, .52)):
                            front = points[(abs(points[:, 0]) < .01) & (points[:, 2] > .14)]
                            self.assertAlmostEqual(front[:, 1].min(), hem * 1.743, delta=.008)
                elif color == "Violet":
                    soles = p[:, 1] < .06
                    self.assertTrue((weights[soles, 0] == 1).all())
                    self.check_walk_contacts(p[soles], joints[soles, 0])
                elif color in ("Skin", "Navy"):
                    lining[color] = (p, joints, weights)
        self.assertEqual(offset, len(binary))
        self.check_lining_seams(lining["Navy"], lining["Skin"])

    def check_lining_seams(self, shorts, legs):
        # Each opening must sit below the fork, with identical vertex weights
        # on both sides of the material split as the legs move independently.
        p, joints, weights = shorts
        q, leg_joints, leg_weights = legs
        distance, index = cKDTree(q).query(p)
        seam = (distance < 1e-6) & (p[:, 1] < .9)
        edge = p[seam]
        self.assertLess(edge[:, 0].min(), -.15)
        self.assertGreater(edge[:, 0].max(), .15)
        self.assertGreater(abs(edge[:, 0]).min(), .01)
        self.assertLess(edge[:, 1].min(), .815)
        np.testing.assert_array_equal(joints[seam], leg_joints[index[seam]])
        np.testing.assert_array_equal(weights[seam], leg_weights[index[seam]])

    def fit_geometry(self, path):
        if path.suffix == ".glb":
            glb = read_glb(path)
        else:
            doc = read_json(path)
            buffers = []
            for entry in doc["buffers"]:
                file = (path.parent / entry["uri"]).resolve(strict=True)
                self.assertTrue(file.is_relative_to(GEMINI))
                data = file.read_bytes()
                self.assertEqual(len(data), entry["byteLength"])
                buffers.append(data)
            glb = doc, tuple(buffers)
        result = {}
        for mesh in glb[0]["meshes"]:
            prim, = mesh["primitives"]
            streams = prim["attributes"] | {"indices": prim["indices"]}
            result[mesh["name"]] = {key: self.array(index, glb) for key, index in streams.items()}
        return result

    def test_toon_shape_preserves_fit(self):
        a, first, rig, files = self.fit_assets(47)
        b, second, other, variant = self.fit_assets("25B")
        self.assertEqual(a["camera"], b["camera"])
        self.assertEqual(a["rig"], b["rig"])
        self.assertEqual(rig, other)
        self.assertEqual(files["skirt"], variant["skirt"])
        self.assertEqual(files["studio"], variant["studio"])
        # Only the skin ink group changes. Preserve surface class and all
        # face, hair, fabric and lighting settings from the shorter study.
        skin = {"Gemini_SkinBody", "Gemini_Gloves", "GeminiToonOutfit_Skin"}
        for material in first["materials"]:
            if material["sourceName"] in skin:
                material["properties"]["toonSurfaceMask"] = 170
        self.assertEqual(first | {"sources": second["sources"]}, second)
        for source in ("main", "toonFace", "toonHair", "outfit"):
            original = self.fit_geometry(files[source])
            shaped = self.fit_geometry(variant[source])
            self.assertEqual(original.keys(), shaped.keys())
            for name, mesh in shaped.items():
                before = original[name]
                self.assertEqual(before.keys(), mesh.keys())
                for key in mesh:
                    self.assertTrue(np.isfinite(mesh[key]).all(), name)
                    if key not in ("POSITION", "NORMAL", "TANGENT") or name == "Gemini_Tail":
                        np.testing.assert_array_equal(mesh[key], before[key], err_msg=name)
                for key in ("NORMAL", "TANGENT"):
                    if key in mesh:
                        length = np.linalg.norm(mesh[key][:, :3], axis=1)
                        np.testing.assert_allclose(length, 1., atol=1e-6, err_msg=name)
                p, q = before["POSITION"], mesh["POSITION"]
                if source in ("toonFace", "toonHair") or name in ("Gemini_Eyes", "Gemini_HairCap"):
                    # The portion of the head mesh below the chin joins the neck.
                    keep = p[:, 1] >= 1.508 if name == "GeminiToon_Head" else slice(None)
                    pivot = np.array([0., 1.602, .017])
                    np.testing.assert_allclose(q[keep], pivot + 1.094*(p[keep] - pivot), atol=1e-7, err_msg=name)
                    for key in ("NORMAL", "TANGENT"):
                        if key in mesh:
                            np.testing.assert_array_equal(mesh[key][keep], before[key][keep], err_msg=name)
                else:
                    np.testing.assert_array_equal(p[p[:, 1] < .215], q[p[:, 1] < .215], err_msg=name)

    def test_toon_shape_proportions_and_seams(self):
        _, _, _, files = self.fit_assets("25B")
        form = self.fit_geometry(files["main"])
        head = self.fit_geometry(files["toonFace"])["GeminiToon_Head"]
        hair = self.fit_geometry(files["toonHair"])["Gemini_ToonBackHair"]
        body = form["Gemini_Body"]
        for part, count in ((head, 104), (form["Gemini_Gloves"], 94)):
            distance, index = cKDTree(body["POSITION"]).query(part["POSITION"])
            seam = distance < 1e-6
            self.assertEqual(seam.sum(), count)
            for key in ("POSITION", "NORMAL"):
                np.testing.assert_array_equal(part[key][seam], body[key][index[seam]])
        # Measure from the sole to the ordinary crown, excluding ears and flyaway.
        crown = hair["POSITION"][np.floor(hair["TEXCOORD_0"][:, 0]) == 11, 1].max()
        chin = head["POSITION"][head["POSITION"][:, 2] > .097, 1].min()
        self.assertAlmostEqual(crown / (crown - chin), 6.9, delta=.05)
        p = self.array(self.meshes["Gemini_Body"]["attributes"]["POSITION"])
        q = body["POSITION"]
        shoulder = p[:, 1] > 1.37
        self.assertLess(np.ptp(q[shoulder, 0]), .95 * np.ptp(p[shoulder, 0]))
        ankle = (p[:, 0] > 0) & (abs(p[:, 1] - .35) < .015)
        self.assertLess(np.ptp(q[ankle, 0]), .92 * np.ptp(p[ankle, 0]))

    def test_toon_flow_preserves_shape(self):
        before, first, previous, files = self.fit_assets("25B")
        after, second, rig, variant = self.fit_assets("25C")
        self.assertEqual(before["camera"], after["camera"])
        self.assertEqual(before["rig"], after["rig"])
        self.assertEqual(first["world"], second["world"])
        for source in ("toonFace", "outfit", "studio"):
            self.assertEqual(files[source], variant[source])
        for source in ("toonFace", "toonHair", "outfit"):
            self.assertEqual([m for m in first["materials"] if m["sourceId"] == source],
                             [m for m in second["materials"] if m["sourceId"] == source])
        # The old tail is the only removed draw. Do not change the original
        # body, eye pivots, hands, hair cap or the native slices they use.
        old = {s["sourceId"]: s for s in previous["sources"]}
        new = {s["sourceId"]: s for s in rig["sources"]}
        old["main"]["meshes"] = [m for m in old["main"]["meshes"] if m["meshName"] != "Gemini_Tail"]
        self.assertEqual(old | {"skirt": new["skirt"]}, new)
        for source in ("main", "toonHair"):
            original = self.fit_geometry(files[source])
            if source == "main":
                del original["Gemini_Tail"]
            updated = self.fit_geometry(variant[source])
            self.assertEqual(original.keys(), updated.keys())
            for name, mesh in original.items():
                dst = updated[name]
                self.assertEqual(mesh.keys(), dst.keys(), name)
                for key, stream in mesh.items():
                    if name == "Gemini_ToonBackHair" and key in ("POSITION", "NORMAL", "TANGENT"):
                        # Only the long locks on tile 9 below the nape can move.
                        change = (np.floor(mesh["TEXCOORD_0"][:, 0]) == 9) & (mesh["POSITION"][:, 1] < 1.49)
                        self.assertTrue(np.isfinite(dst[key]).all())
                        np.testing.assert_array_equal(stream[~change], dst[key][~change], err_msg=name)
                        if key == "POSITION":
                            self.assertGreater(np.max(dst[key][change, 1] - stream[change, 1]), .10)
                        else:
                            np.testing.assert_allclose(np.linalg.norm(dst[key][:, :3], axis=1), 1, atol=1e-6)
                    else:
                        np.testing.assert_array_equal(stream, dst[key], err_msg=name)

    def test_toon_flow_geometry_and_skin(self):
        _, scene, rig, files = self.fit_assets("25C")
        source, = (s for s in rig["sources"] if s["sourceId"] == "skirt")
        meshes = self.fit_geometry(files["skirt"])
        self.assertEqual(list(meshes), [m["meshName"] for m in source["meshes"]])
        overrides = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == "skirt"}
        self.assertEqual(len(overrides), len(meshes))
        binary = (self.scene_path.parent / source["skinBinary"]).read_bytes()
        bones = {"Gemini_Tail": set(range(54, 66)), "GeminiToonFlow_Waves": {7, *range(72, 78)}}
        offset = 0
        for index, entry in enumerate(source["meshes"]):
            name = entry["meshName"]
            mesh = meshes[name]
            p, n = mesh["POSITION"], mesh["NORMAL"]
            faces = mesh["indices"].reshape(-1, 3)
            self.assertTrue(np.isfinite(p).all() and faces.max() < len(p), name)
            np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=1e-6, err_msg=name)
            a, b, c = p[faces].transpose(1, 0, 2)
            normal = np.cross(b-a, c-a)
            self.assertTrue((np.linalg.norm(normal, axis=1) > 0).all(), name)
            offset, joints, weights = self.read_toon_skin(binary, offset, entry, len(p))
            override = overrides[index]
            self.assertEqual(override["sourceName"], name)
            path = self.asset_uri(override["materialAsset"]["uri"])
            color = name.rsplit("_", 1)[1]
            if name in bones:
                self.assertEqual(set(joints[weights > 0]), bones[name])
                self.assertTrue((np.sum(normal * n[faces].mean(axis=1), axis=1) > 0).all(), name)
                self.assertEqual(path.name, f"Flow{color}.material")
                self.assertEqual(read_json(path)["definition"], "asset://Characters/Gemini/Toon/Materials/ToonHair.materialdef")
                self.assertEqual(override["properties"]["toonSurfaceMask"], 159)
            else:
                self.assertEqual(path.name, f"Fit{color}.material")
        self.assertEqual(offset, len(binary))
        self.assertLess(meshes["Gemini_Tail"]["POSITION"][:, 1].min(), .30)
        waves = meshes["GeminiToonFlow_Waves"]["POSITION"]
        self.assertGreater(np.ptp(waves[abs(waves[:, 1]-1.) < .02, 0]), .8)
        # Retain the full circumference of the original fitted waist seam
        # and the nominal 47% front hem, independent of the rear streamers.
        earlier = self.fit_geometry(self.fit_assets("25B")[-1]["skirt"])
        ivory = meshes["GeminiToonFlow_Ivory"]["POSITION"]
        np.testing.assert_array_equal(ivory[:144], earlier["GeminiToonSkirt_Ivory"]["POSITION"][:144])
        front = ivory[(abs(ivory[:, 0]) < .01) & (ivory[:, 2] > .14)]
        self.assertAlmostEqual(front[:, 1].min(), .47 * 1.743, delta=.008)

    def test_toon_dress_preserves_silhouette(self):
        before, first, previous, files = self.fit_assets("25C")
        after, second, rig, variant = self.fit_assets("25D")
        self.assertEqual(before | {"name": after["name"], "wardrobe": after["wardrobe"]}, after)
        self.assertEqual(first["world"], second["world"])
        for source in ("main", "toonFace", "toonHair", "studio"):
            self.assertEqual(files[source], variant[source])
            self.assertEqual([m for m in first["materials"] if m["sourceId"] == source],
                             [m for m in second["materials"] if m["sourceId"] == source])
        # The old "skirt" source is now a view of just the two hair draws.
        # Both must use their original byte offsets in the 25C skin binary.
        original = self.fit_geometry(files["skirt"])
        retained = self.fit_geometry(variant["skirt"])
        self.assertEqual(set(retained), {"Gemini_Tail", "GeminiToonFlow_Waves"})
        old = {s["sourceId"]: s for s in previous["sources"]}
        new = {s["sourceId"]: s for s in rig["sources"]}
        old["skirt"]["meshes"] = [m for m in old["skirt"]["meshes"] if m["meshName"] in retained]
        self.assertEqual(old | {"outfit": new["outfit"]}, new)
        for i, (name, mesh) in enumerate(retained.items()):
            for key, values in original[name].items():
                np.testing.assert_array_equal(mesh[key], values, err_msg=name)
            prior, = (m for m in first["materials"] if m["sourceName"] == name)
            current, = (m for m in second["materials"] if m["sourceName"] == name)
            self.assertEqual(prior | {"materialIndex": i}, current)

        old = self.fit_geometry(files["outfit"])
        dress = self.fit_geometry(variant["outfit"])
        for key in ("POSITION", "NORMAL", "indices"):
            np.testing.assert_array_equal(old["GeminiToonOutfit_Skin"][key], dress["GeminiToonDress_Skin"][key])
        def bodice(mesh):
            p = mesh["POSITION"]
            return p[(abs(p[:, 0]) < .16) & (p[:, 1] > 1.15)]

        for color in ("Navy", "Ivory", "Violet"):
            np.testing.assert_array_equal(bodice(old["GeminiToonOutfit_"+color]),
                                          bodice(dress["GeminiToonDress_"+color]))
        ivory = dress["GeminiToonDress_Ivory"]["POSITION"]
        seam = original["GeminiToonFlow_Ivory"]["POSITION"][:144]
        distance, _ = cKDTree(ivory).query(seam)
        self.assertEqual(distance.max(), 0)
        front = ivory[(abs(ivory[:, 0]) < .01) & (ivory[:, 2] > .14)]
        self.assertAlmostEqual(front[:, 1].min(), .47 * 1.743, delta=.008)

    def test_toon_dress_bindings_and_foot_contacts(self):
        _, scene, rig, files = self.fit_assets("25D")
        source, = (s for s in rig["sources"] if s["sourceId"] == "outfit")
        meshes = self.fit_geometry(files["outfit"])
        swatches = ("Navy", "Ivory", "Violet", "Skin", "Ink", "Lining", "Filigree", "Iris", "Prism")
        self.assertEqual(set(meshes), {"GeminiToonDress_" + color for color in swatches})
        self.assertEqual(list(meshes), [m["meshName"] for m in source["meshes"]])
        overrides = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == "outfit"}
        self.assertEqual(len(overrides), len(meshes))
        binary = (self.scene_path.parent / source["skinBinary"]).read_bytes()
        sole, feet = [], []
        offset = 0
        for i, entry in enumerate(source["meshes"]):
            name = entry["meshName"]
            mesh = meshes[name]
            p, n = mesh["POSITION"], mesh["NORMAL"]
            f = mesh["indices"].reshape(-1, 3)
            self.assertTrue(np.isfinite(p).all() and f.max() < len(p), name)
            np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6, err_msg=name)
            a, b, c = p[f].transpose(1, 0, 2)
            self.assertTrue((np.sum(np.cross(b-a, c-a) * n[f].mean(axis=1), axis=1) > 0).all(), name)
            offset, joints, weights = self.read_toon_skin(binary, offset, entry, len(p))
            self.assertEqual(overrides[i]["sourceName"], name)
            path = self.asset_uri(overrides[i]["materialAsset"]["uri"])
            material = read_json(path)
            self.assertEqual(material["definition"], "asset://Materials/StylizedToon.materialdef")
            color = name.rsplit("_", 1)[1]
            if color in ("Iris", "Prism"):
                lut = self.asset_uri(material["resources"]["baseColorTexture"])
                self.assertEqual(lut.name, "DressPearl_LUT.png" if color == "Iris" else "ToonStarPrism_LUT.png")
                uv = mesh["TEXCOORD_0"]
                self.assertTrue(((uv >= 0) & (uv <= 1)).all() and np.ptp(uv[:, 0]) > .5)
            if color == "Prism":
                # Belt, cuffs, calf chains, shoes and rear streamers.
                self.assertEqual(set(joints[weights > 0]), {2, 4, 9, 10, 13, 14, 17, 18, 21, 22, 67, 70})
            support = p[:, 1] < .047
            if support.any():
                self.assertTrue((weights[support, 0] == 1).all())
                np.testing.assert_array_equal(joints[support, 0], np.where(p[support, 0] > 0, 18, 22))
                sole.append(p[support])
                feet.append(joints[support, 0])
        self.assertEqual(offset, len(binary))
        # The new colour boundaries duplicate a few rows but preserve the
        # original ground contact patch and the foot that each point follows.
        earlier = self.fit_geometry(self.fit_assets("25C")[-1]["outfit"])
        p = earlier["GeminiToonOutfit_Violet"]["POSITION"]
        np.testing.assert_array_equal(np.unique(np.vstack(sole), axis=0), np.unique(p[p[:, 1] < .047], axis=0))
        self.check_walk_contacts(np.vstack(sole), np.concatenate(feet))

    def test_toon_fabric_preserves_dress_and_rig(self):
        before, first, previous, files = self.fit_assets("25D")
        after, second, rig, variant = self.fit_assets("25E")
        self.assertEqual(before | {"name": after["name"], "wardrobe": after["wardrobe"]}, after)
        self.assertEqual(previous["sources"], rig["sources"][:-1])
        self.assertEqual(first["world"], second["world"])
        self.assertEqual(files | {k: variant[k] for k in ("outfit", "brooch")}, variant)
        self.assertEqual([m for m in first["materials"] if m["sourceId"] != "outfit"],
                         [m for m in second["materials"] if m["sourceId"] not in ("outfit", "brooch")])
        old = self.fit_geometry(files["outfit"])
        new = self.fit_geometry(variant["outfit"])
        self.assertEqual(list(new), list(old))
        overrides = {m["sourceName"]: m for m in second["materials"] if m["sourceId"] == "outfit"}
        tiles = set()
        for name, mesh in new.items():
            color = name.rsplit("_", 1)[1]
            for key in ("POSITION", "NORMAL"):
                np.testing.assert_array_equal(mesh[key], old[name][key])
            if color in ("Ivory", "Violet"):
                # Only the two flat stars leave the index buffer. The old
                # vertex offsets remain valid for the unchanged native rig.
                indices = old[name]["indices"].reshape(-1, 3)
                removed = np.setdiff1d(indices, mesh["indices"])
                self.assertEqual(len(removed), 10)
                points = mesh["POSITION"][removed]
                self.assertTrue((abs(points[:, 0]) < .028).all() and (points[:, 2] > .07).all())
                self.assertTrue(((points[:, 1] > 1.19) & (points[:, 1] < 1.39)).all())
                kept = indices[~np.isin(indices, removed).any(axis=1)]
                np.testing.assert_array_equal(mesh["indices"].ravel(), kept.ravel())
            else:
                np.testing.assert_array_equal(mesh["indices"], old[name]["indices"])
            if color not in ("Navy", "Violet", "Ivory", "Lining"):
                np.testing.assert_array_equal(mesh["TEXCOORD_0"], old[name]["TEXCOORD_0"])
                np.testing.assert_array_equal(mesh["TANGENT"], old[name]["TANGENT"])
                continue
            path = self.asset_uri(overrides[name]["materialAsset"]["uri"])
            mat = read_json(path)
            self.assertEqual(path.name, "Fabric"+color+".material")
            self.assertEqual(self.asset_uri(mat["definition"]), GEMINI / "Toon/Materials/ToonFabric.materialdef")
            self.assertEqual(self.asset_uri(mat["resources"]["customTexture0"]),
                             GEMINI / "Toon/Textures/ToonFabric_Folds.png")
            t = mesh["TANGENT"][:, :3]
            np.testing.assert_allclose(np.linalg.norm(t, axis=1), 1, atol=1e-6)
            np.testing.assert_allclose(np.sum(t*mesh["NORMAL"], axis=1), 0, atol=1e-6)
            uv = mesh["TEXCOORD_0"]*4
            self.assertTrue(((uv >= 0) & (uv < 4)).all())
            cell = np.floor(uv).astype(int)
            self.assertFalse(np.ptp(cell[mesh["indices"].reshape(-1, 3)], axis=1).any())
            tiles.update(cell[:, 0]+4*cell[:, 1])
        self.assertEqual(tiles, set(range(16)))

    def test_toon_fabric_shading_and_brooch(self):
        _, scene, rig, files = self.fit_assets("25E")
        program = read_json(GEMINI / "Toon/Materials/ToonFabric.materialdef")["surfaceProgram"]
        self.assertEqual(program["closure"]["name"], "StylizedToon")
        nodes = program["nodes"]
        self.assertEqual(nodes["folds"]["op"], "textureSampleLinear")
        self.assertEqual(nodes["folds"]["texture"], "custom0")
        for name, channel in zip(("valley", "ridge", "fleck"), "xyz"):
            self.assertEqual(nodes[name]["components"], channel*4)
            self.assertEqual(nodes[name]["args"], [{"ref": "folds"}])
        with (GEMINI / "Toon/Textures/ToonFabric_Folds.png").open("rb") as stream:
            width, height, bits, kind = struct.unpack_from(">IIBB", stream.read(26), 16)
        self.assertEqual((width, height, bits, kind), (1280, 1280, 8, 2))

        source, = (s for s in rig["sources"] if s["sourceId"] == "brooch")
        meshes = self.fit_geometry(files["brooch"])
        self.assertEqual(set(meshes), {"GeminiToonBrooch_"+c for c in ("Prism", "Ink", "Filigree")})
        materials = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == "brooch"}
        binary = (self.scene_path.parent / source["skinBinary"]).read_bytes()
        offset = 0
        for i, entry in enumerate(source["meshes"]):
            name = entry["meshName"]
            self.assertEqual(materials[i]["sourceName"], name)
            mat = read_json(self.asset_uri(materials[i]["materialAsset"]["uri"]))
            mesh = meshes[name]
            p, n, f = mesh["POSITION"], mesh["NORMAL"], mesh["indices"].reshape(-1, 3)
            a, b, c = p[f].transpose(1, 0, 2)
            self.assertTrue((np.sum(np.cross(b-a, c-a)*n[f].mean(axis=1), axis=1) > 0).all(), name)
            offset, joints, weights = self.read_toon_skin(binary, offset, entry, len(p))
            upper = p[:, 1] > 1.28
            self.assertEqual(set(joints[upper][weights[upper] > 0]), {5})
            self.assertEqual(set(joints[~upper][weights[~upper] > 0]), {4, 5})
            if name.endswith("_Prism"):
                self.assertEqual(self.asset_uri(mat["resources"]["baseColorTexture"]).name, "DressPearl_LUT.png")
                uv = mesh["TEXCOORD_0"]
                self.assertTrue(((uv >= 0) & (uv <= 1)).all() and np.ptp(uv[:, 0]) > .5)
                self.assertTrue((abs(p[:, 0]) <= .022).all())
        self.assertEqual(offset, len(binary))

    def check_panel_replacement(self, previous, stage, layer, sources=("outfit",), retired=(), retired_layers=()):
        before, first, original, files = self.fit_assets(previous)
        after, second, rig, variant = self.fit_assets(stage)
        for layer_id in retired_layers:
            del files[layer_id]
        if retired_layers:
            first["materials"] = [m for m in first["materials"] if m["sourceId"] not in retired_layers]
            original["sources"] = [s for s in original["sources"] if s["sourceId"] not in retired_layers]
        self.assertEqual(before | {"name": after["name"], "wardrobe": after["wardrobe"]}, after)
        self.assertEqual(files | {k: variant[k] for k in (*sources, layer)}, variant)
        self.assertEqual(first["nodes"], second["nodes"])
        self.assertEqual(first["world"], second["world"])
        if retired:
            # Empty draws disappear entirely. Only local material indices are
            # renumbered, the retained meshes still read the same skin slices.
            first["materials"] = [m for m in first["materials"] if m["sourceName"] not in retired]
            for source in original["sources"]:
                if source["sourceId"] in sources:
                    source["meshes"] = [m for m in source["meshes"] if m["meshName"] not in retired]
                    stream = (m for m in first["materials"] if m["sourceId"] == source["sourceId"])
                    for index, mat in enumerate(stream):
                        mat["materialIndex"] = index
        self.assertEqual(first["materials"], [m for m in second["materials"] if m["sourceId"] != layer])
        self.assertEqual(original, rig | {"sources": rig["sources"][:-1]})
        self.assertEqual(rig["sources"][-1]["sourceId"], layer)
        replaced = {}
        for source in sources:
            replaced.update(self.retained_panels(files[source], variant[source], retired))
        return replaced

    def retained_panels(self, original, variant, retired):
        # The retained wardrobe is a view of the original. Replacing a whole panel
        # changes only its index stream, never the existing skin offsets.
        old = self.fit_geometry(original)
        new = self.fit_geometry(variant)
        self.assertEqual([name for name in old if name not in retired], list(new))
        replaced = {name: mesh["POSITION"][np.unique(mesh["indices"])]
                    for name, mesh in old.items() if name in retired}
        for name, mesh in new.items():
            for key in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"):
                np.testing.assert_array_equal(mesh[key], old[name][key])
            faces = old[name]["indices"].reshape(-1, 3)
            removed = np.setdiff1d(faces, mesh["indices"])
            drop = np.isin(faces, removed)
            self.assertTrue(np.array_equal(drop.all(1), drop.any(1)), name)
            np.testing.assert_array_equal(faces[~drop.any(1)].ravel(), mesh["indices"].ravel())
            replaced[name] = mesh["POSITION"][removed]
        return replaced

    def test_toon_ribbon_keeps_fitting(self):
        for name, gone in self.check_panel_replacement("25E", "25F", "ribbon").items():
            # Only below the elbow or on the rear of the skirt. Preserve
            # the front wrap, chest, back clasp, shoes and hair.
            self.assertTrue(((abs(gone[:, 0]) > .235) | (gone[:, 2] < .05)).all(), name)
            self.assertTrue(((gone[:, 1] > .34) & (gone[:, 1] < 1.27)).all(), name)

    def check_sewn_layer(self, stage, layer):
        _, scene, rig, files = self.fit_assets(stage)
        source, = (s for s in rig["sources"] if s["sourceId"] == layer)
        meshes = self.fit_geometry(files[layer])
        binary = (self.scene_path.parent / source["skinBinary"]).read_bytes()
        materials = {m["materialIndex"]: m for m in scene["materials"] if m["sourceId"] == layer}
        self.assertEqual(list(meshes), [s["meshName"] for s in source["meshes"]])
        offset = 0
        bindings = {}
        for i, entry in enumerate(source["meshes"]):
            name = entry["meshName"]
            color = name.rsplit("_", 1)[1]
            self.assertEqual(materials[i]["sourceName"], name)
            path = self.asset_uri(materials[i]["materialAsset"]["uri"])
            if layer == "shoeSatin":
                self.assertEqual(path.name, {"Navy": "SatinLoop.material", "Violet": "SatinInstep.material"}[color])
            mat = read_json(path)
            mesh = meshes[name]
            p, n, f = mesh["POSITION"], mesh["NORMAL"], mesh["indices"].reshape(-1, 3)
            self.assertEqual(len(np.unique(f)), len(p), name)
            a, b, c = p[f].transpose(1, 0, 2)
            self.assertTrue((np.sum(np.cross(b-a, c-a)*n[f].mean(1), axis=1) > 0).all(), name)
            offset, j, w = self.read_toon_skin(binary, offset, entry, len(p))
            bindings[color] = p, j, w
            if layer == "tabard":
                names = {"Navy": "Tabard", "Violet": "TabardLilac", "Ivory": "VeilUnderlay",
                         "Ink": "DressInk", "Filigree": "TabardSilver", "Prism": "FabricCrystal"}
                self.assertEqual(path.name, names[color]+".material")
                if color in ("Navy", "Violet", "Ivory"):
                    self.assertTrue(((mesh["TEXCOORD_0"] > 0.) & (mesh["TEXCOORD_0"] < 1.)).all())
                continue
            if layer in ("waistHem", "skirtDrape"):
                names = ({"Navy": "WaistHem", "Ivory": "VeilUnderlay", "Violet": "FabricViolet"}
                         if layer == "waistHem" else
                         {"Navy": "SkirtDrape", "Ivory": "VeilUnderlay", "Violet": "SkirtLilac"})
                self.assertEqual(path.name, names[color]+".material")
                self.assertTrue(((mesh["TEXCOORD_0"] > 0.) & (mesh["TEXCOORD_0"] < 1.)).all())
                continue
            if color in ("Navy", "Ivory", "Violet", "Lining"):
                self.assertEqual(self.asset_uri(mat["definition"]).name, "ToonFabric.materialdef")
                texture = self.asset_uri(mat["resources"]["customTexture0"])
                self.assertTrue(texture.is_file())
                if layer in ("bodice", "tailoring", "bell", "shoeSatin"):
                    atlas = layer[0].upper()+layer[1:]
                    self.assertEqual(texture.name, atlas+"_Folds.png")
                    uv = mesh["TEXCOORD_0"]
                    self.assertTrue(((uv > 0.) & (uv < 1.)).all())
                    if layer == "bodice":
                        self.assertTrue((uv[:, 1] < .5).all() if color == "Navy" else (uv[:, 1] > .5).all())
                    else:
                        strip = np.floor(uv*4) if layer == "shoeSatin" else np.floor(uv[:, 1]*4)
                        self.assertFalse(np.ptp(strip[f], axis=1).any(), name)
                    a, b, c = uv[f].transpose(1, 0, 2)
                    ab, ac = b-a, c-a
                    self.assertTrue((ab[:, 0]*ac[:, 1] != ab[:, 1]*ac[:, 0]).all(), name)
                    continue
                if layer == "flounce" and color == "Ivory":
                    self.assertEqual(texture.name, "Flounce_Folds.png")
                    uv = mesh["TEXCOORD_0"]
                    self.assertTrue(((uv > 0.) & (uv < 1.)).all())
                    continue
                if layer == "pleats":
                    self.assertEqual(texture.name, "Pleats_Folds.png")
                    uv = mesh["TEXCOORD_0"]
                    self.assertTrue(((uv > [0., .5]) & (uv < [.75, 1.])).all())
                    continue
                packed = layer == "couture" and color in ("Navy", "Ivory")
                self.assertEqual(texture.name, "Couture_Folds.png" if packed else "ToonFabric_Folds.png")
                tiles = 2 if packed else 4
                uv = mesh["TEXCOORD_0"] * tiles
                self.assertTrue(((uv >= 0) & (uv < tiles)).all())
                self.assertFalse(np.ptp(np.floor(uv[f]), axis=1).any(), name)
        self.assertEqual(offset, len(binary))
        return meshes, bindings

    def test_toon_ribbon_panels_and_mounts(self):
        _, bindings = self.check_sewn_layer("25F", "ribbon")

        # The lower points of the long ribbons and short side trains carry
        # four independent drops. A pendant must follow its own corner.
        gems, joints, weights = bindings["Prism"]
        for sign, bone in ((1, 67), (-1, 70)):
            for color in ("Navy", "Violet"):
                p, j, w = bindings[color]
                # The violet edging of the long ribbon is behind the
                # shorter train and should not supply its attachment.
                rear = p[:, 2] < -.26
                candidates = np.flatnonzero((rear == (color == "Navy")) & ((j == bone) & (w > 0)).any(1))
                tip = candidates[p[candidates, 1].argmin()]
                self.assertGreater(sign*p[tip, 0], .16)
                mounted = ((joints == j[tip]) & (weights == w[tip])).all(1)
                self.assertTrue(mounted.any(), color)
                self.assertLess(gems[mounted, 1].min(), p[tip, 1]-.07)
                self.assertLess(abs(gems[mounted, 0]-p[tip, 0]).max(), .04)
        p, j, w = bindings["Navy"]
        band = p[((j == 20) & (w > 0)).any(1)]
        self.assertTrue((band[:, 0] < 0).all() and np.ptp(band[:, 1]) > .025)

    def test_toon_couture_keeps_fitting(self):
        recut = self.check_panel_replacement("25F", "25G", "couture")
        for name, gone in recut.items():
            x, y, z = gone.T
            halter = (abs(x) < .143) & (z > .038) & (y > 1.25) & (y <= 1.4261)
            hem = (y > .777) & (y < .865)
            boots = (y >= 0) & (y < .196)
            self.assertTrue((halter | hem | boots).all(), name)

    def sewn_boundaries(self, meshes, bindings, low, high):
        # Weld only coincident positions with the same four influences.
        # A loose seam in the skin would open when the outfit moves.
        parts = []
        for name, mesh in meshes.items():
            p, joints, weights = bindings[name.rsplit("_", 1)[1]]
            f = mesh["indices"].reshape(-1, 3)
            region = (p[:, 1] >= low) & (p[:, 1] < high)
            ids = f[region[f].all(1)]
            parts.append(np.column_stack((p, joints, weights))[ids])
        triangles = np.vstack(parts)
        keys = triangles.reshape(-1, triangles.shape[2]).round(7)
        points, ids = np.unique(keys, axis=0, return_inverse=True)
        faces = ids.reshape(-1, 3)
        edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        pairs, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        border = pairs[count == 1]
        self.assertTrue((np.bincount(border.ravel())[np.unique(border)] == 2).all())
        return points[:, :3], border

    def check_openwork(self, meshes, bindings, low, high, loops):
        p, border = self.sewn_boundaries(meshes, bindings, low, high)
        graph = coo_matrix((np.ones(len(border)), border.T), shape=(len(p), len(p)))
        _, component = connected_components(graph, directed=False)
        size = np.bincount(component)
        self.assertCountEqual(size[size > 1], loops)

    def test_toon_couture_seams_and_openwork(self):
        meshes, bindings = self.check_sewn_layer("25G", "couture")
        # The linked straps and bib share one perimeter. The skirt has
        # its upper seam, two turned hems and 48 open eight-edge eyelets.
        for low, high, loops in ((1.2, 1.5, [112]), (.7, .9, [8]*48+[144, 288, 288])):
            self.check_openwork(meshes, bindings, low, high, loops)

        # Only the two ankle openings are free. In particular the 64 to
        # 96 stitch between shoe and welt must leave no lower boundary.
        p, border = self.sewn_boundaries(meshes, bindings, 0., .2)
        self.assertTrue((p[border, 1] > .19).all())
        for side in (-1., 1.):
            foot = p[p[:, 0]*side > 0]
            sole = foot[foot[:, 1] == 0, 2]
            self.assertLess(sole.min(), -.04)
            self.assertGreater(sole.max(), .16)
            self.assertGreater(foot[(foot[:, 2] > .014) & (foot[:, 2] < .040), 1].min(), .018)
            # The welt climbs toward the heel without moving the tread.
            trim = bindings["Violet"][0]
            welt = trim[(trim[:, 0]*side > 0) & (trim[:, 1] < .1)]
            heel = welt[welt[:, 2] < -.035, 1].max()
            toe = welt[welt[:, 2] > .15, 1].max()
            self.assertAlmostEqual(float(heel-toe), .019, places=6)

    def test_toon_pleats_keep_couture(self):
        before, original, rig, files = self.fit_assets("25G")
        after, scene, fitted, variant = self.fit_assets("25H")
        self.assertEqual(before | {"name": after["name"], "wardrobe": after["wardrobe"]}, after)
        self.assertEqual(files | {"pleats": variant["pleats"]}, variant)
        self.assertEqual(rig, fitted | {"sources": fitted["sources"][:-1]})
        self.assertEqual(fitted["sources"][-1]["sourceId"], "pleats")
        self.assertEqual(scene["world"], original["world"])
        self.assertEqual(scene["nodes"], original["nodes"])
        # The underskirt keeps its original fabric values. Only its fold atlas
        # changes, so the shadow of the new flounce can follow the old cut.
        self.assertEqual(scene["materials"][-1]["sourceId"], "pleats")
        under, = (m for m in original["materials"] if m["sourceName"] == "GeminiToonDress_Ivory")
        path = self.asset_uri(under["materialAsset"]["uri"])
        under["materialAsset"]["uri"] = "asset://Characters/Gemini/Toon/Materials/PleatsUnderlay.material"
        self.assertEqual(original["materials"], scene["materials"][:-1])
        mat = read_json(self.asset_uri(under["materialAsset"]["uri"]))
        self.assertEqual(read_json(path) | {"resources": mat["resources"]}, mat)
        self.assertEqual(self.asset_uri(mat["resources"]["customTexture0"]),
                         GEMINI / "Toon/Textures/Pleats_Folds.png")

    def test_toon_pleats_waist_and_bias_edge(self):
        meshes, bindings = self.check_sewn_layer("25H", "pleats")
        p, joints, weights = bindings["Ivory"]
        self.assertEqual(set(joints[weights > 0]), {2, 68, 71})
        # Weld the four panels by both geometry and binding. There should be
        # one continuous disk, with no free edge between the gathers and lip.
        points, ids = np.unique(np.column_stack((p, joints, weights)), axis=0, return_inverse=True)
        faces = ids.ravel()[meshes["GeminiToonPleats_Ivory"]["indices"]].reshape(-1, 3)
        edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        pairs, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertLessEqual(count.max(), 2)
        self.assertEqual(len(points)-len(pairs)+len(faces), 1)
        border = pairs[count == 1]
        perimeter, degree = np.unique(border, return_counts=True)
        self.assertTrue((degree == 2).all())
        graph = coo_matrix((np.ones(len(border)), border.T), shape=(len(points), len(points)))
        _, component = connected_components(graph, directed=False)
        self.assertEqual(len(np.unique(component[perimeter])), 1)

        _, _, rig, files = self.fit_assets("25G")
        outfit, = (s for s in rig["sources"] if s["sourceId"] == "outfit")
        ivory, = (s for s in outfit["meshes"] if s["meshName"] == "GeminiToonDress_Ivory")
        binary = (self.scene_path.parent / outfit["skinBinary"]).read_bytes()
        base = self.fit_geometry(files["outfit"])[ivory["meshName"]]["POSITION"]
        _, j, w = self.read_toon_skin(binary, ivory["jointsByteOffset"], ivory, len(base))
        shared = cKDTree(np.column_stack((base, j, w))).query(points)[0] == 0
        self.assertEqual(shared.sum(), 47)
        self.assertEqual(shared[border].all(axis=1).sum(), 46)
        self.assertTrue((points[shared, 1] > 1.02).all())
        x, y = points[perimeter, :2].T
        self.assertGreater(y[x > .206].min() - y[abs(x) < .07].min(), .035)

    def test_toon_flounce_keeps_pleats(self):
        recut = self.check_panel_replacement("25H", "25I", "flounce", ("outfit", "couture"))
        for name, gone in recut.items():
            self.assertTrue(((gone[:, 1] > .775) & (gone[:, 1] < .883)).all(), name)
        self.assertEqual({name for name, gone in recut.items() if len(gone)}, {
            "GeminiToonDress_Iris", "GeminiToonDress_Ivory", "GeminiToonDress_Lining",
            "GeminiToonCouture_Ivory", "GeminiToonCouture_Lining",
        })

    def test_toon_flounce_binding_and_openwork(self):
        meshes, bindings = self.check_sewn_layer("25I", "flounce")
        # The new tape follows the original upper seam, even in motion.
        _, before, rig, first = self.fit_assets("25H")
        _, after, _, second = self.fit_assets("25I")
        original, = (m for m in before["materials"] if m["sourceName"] == "GeminiToonDress_Iris")
        binding, = (m for m in after["materials"] if m["sourceName"] == "GeminiToonFlounce_Iris")
        self.assertEqual(original["materialAsset"], binding["materialAsset"])
        outfit, = (s for s in rig["sources"] if s["sourceId"] == "outfit")
        trim, = (s for s in outfit["meshes"] if s["meshName"] == "GeminiToonDress_Iris")
        binary = (self.scene_path.parent / outfit["skinBinary"]).read_bytes()
        old = self.fit_geometry(first["outfit"])[trim["meshName"]]
        kept = self.fit_geometry(second["outfit"])[trim["meshName"]]["indices"]
        hi, lo = np.setdiff1d(old["indices"], kept).reshape(2, 145)
        p = old["POSITION"]
        _, j, w = self.read_toon_skin(binary, trim["jointsByteOffset"], trim, len(p))
        band, joints, weights = bindings["Iris"]
        np.testing.assert_array_equal(joints, j[np.r_[hi, lo]])
        for actual, source in ((band, p), (weights, w)):
            np.testing.assert_array_equal(actual[:145], source[hi])
            np.testing.assert_allclose(actual[145:], .66*source[hi]+.34*source[lo], atol=1e-7)
        # Each opening, the tape's upper seam and both turned edges must close.
        self.check_openwork(meshes, bindings, .7, .9, [12]*48+[144, 576, 576])
        # The lip doubles back less than a millimetre. The wide gathers should
        # still read distinctly beside the close ones after the mesh is packed.
        hem, lip = bindings["Ivory"][0][-1154:].reshape(2, 577, 3)
        self.assertLess(np.linalg.norm(hem-lip, axis=1).max(), .001)
        centers = hem[6::12]
        pitch = np.linalg.norm(centers-np.roll(centers, 1, axis=0), axis=1)
        narrow, wide = np.percentile(pitch, [10, 90])
        self.assertGreater(wide, 1.7*narrow)

    def test_toon_bodice_keeps_skirt_and_halter(self):
        recut = self.check_panel_replacement("25I", "25J", "bodice", ("outfit", "couture"))
        self.assertEqual({name: len(p) for name, p in recut.items() if len(p)}, {
            "GeminiToonDress_Navy": 640, "GeminiToonDress_Violet": 320, "GeminiToonCouture_Navy": 170,
        })
        for name, p in recut.items():
            self.assertTrue(((p[:, 1] > 1.168) & (p[:, 1] < 1.333)).all(), name)

    def test_toon_bodice_seams_and_skin(self):
        meshes, bindings = self.check_sewn_layer("25J", "bodice")
        # Only the neckline and inside of the turned hem may be free edges.
        self.check_openwork(meshes, bindings, 1.16, 1.34, [178, 206])
        _, _, rig, files = self.fit_assets("25J")
        couture, = (s for s in rig["sources"] if s["sourceId"] == "couture")
        binary = (self.scene_path.parent / couture["skinBinary"]).read_bytes()
        original = self.fit_geometry(files["couture"])
        retained = []
        for entry in couture["meshes"]:
            mesh = original[entry["meshName"]]
            p = mesh["POSITION"]
            _, j, w = self.read_toon_skin(binary, entry["jointsByteOffset"], entry, len(p))
            retained.append(np.column_stack((p, j, w))[np.unique(mesh["indices"])])
        # The two straps share their end stitches with the ivory bib.
        navy = np.unique(np.column_stack(bindings["Navy"]), axis=0)
        dist, _ = cKDTree(np.vstack(retained)).query(navy)
        self.assertEqual(np.count_nonzero(dist < 1e-7), 34+25-2)

    def test_toon_tailoring_keeps_bodice_and_cuffs(self):
        recut = self.check_panel_replacement("25J", "25K", "tailoring", ("outfit", "couture"),
                                             ("GeminiToonCouture_Ivory", "GeminiToonCouture_Lining"))
        self.assertEqual({name: len(p) for name, p in recut.items() if len(p)}, {
            "GeminiToonDress_Navy": 438, "GeminiToonDress_Ivory": 1314+448,
            "GeminiToonDress_Lining": 336, "GeminiToonDress_Violet": 336,
            "GeminiToonCouture_Ink": 40, "GeminiToonCouture_Violet": 20,
            "GeminiToonCouture_Navy": 130, "GeminiToonCouture_Ivory": 135, "GeminiToonCouture_Lining": 56,
        })
        for name, p in recut.items():
            self.assertTrue((p[:, 1] >= 1.17).all(), name)

    def test_toon_tailoring_seams_and_skin(self):
        meshes, bindings = self.check_sewn_layer("25K", "tailoring")
        # Two collar returns, one perimeter round both straps and the inset,
        # and the two openings of each sleeve. Check both UV and material seams.
        self.check_openwork(meshes, bindings, 1., 1.5, [72, 72, 144]+[56]*4)
        _, bodice = self.check_sewn_layer("25K", "bodice")
        points = np.unique(np.vstack([np.column_stack(b) for b in bindings.values()]), axis=0)
        sewn = cKDTree(points)
        panel = np.unique(np.column_stack(bodice["Navy"]), axis=0)
        self.assertEqual(np.count_nonzero(sewn.query(panel)[0] < 1e-7), 57)

        # At the upper arm and cuff the old rings must match in bind pose AND skin.
        _, _, rig, old = self.fit_assets("25J")
        _, _, _, fitted = self.fit_assets("25K")
        outfit, = (s for s in rig["sources"] if s["sourceId"] == "outfit")
        binary = (self.scene_path.parent / outfit["skinBinary"]).read_bytes()
        before = self.fit_geometry(old["outfit"])
        after = self.fit_geometry(fitted["outfit"])
        for color, end in (("Lining", 0), ("Ivory", -1)):
            name = "GeminiToonDress_"+color
            entry, = (s for s in outfit["meshes"] if s["meshName"] == name)
            p = before[name]["POSITION"]
            _, j, w = self.read_toon_skin(binary, entry["jointsByteOffset"], entry, len(p))
            gone = np.setdiff1d(before[name]["indices"], after[name]["indices"])
            arms = gone[p[gone, 1] < 1.4].reshape(2, -1, 56)
            edge = np.column_stack((p, j, w))[arms[:, end].ravel()]
            self.assertTrue((sewn.query(edge)[0] < 1e-7).all(), name)

    def test_toon_bell_keeps_upper_sleeves(self):
        recut = self.check_panel_replacement("25K", "25L", "bell", ("ribbon",), ("GeminiToonRibbon_Ivory",))
        self.assertEqual({name: len(p) for name, p in recut.items() if len(p)}, {
            "GeminiToonRibbon_Navy": 1008, "GeminiToonRibbon_Ink": 448, "GeminiToonRibbon_Violet": 224,
            "GeminiToonRibbon_Lining": 1008, "GeminiToonRibbon_Ivory": 896,
            "GeminiToonRibbon_Filigree": 984, "GeminiToonRibbon_Prism": 192,
        })
        for name, p in recut.items():
            self.assertTrue((abs(p[:, 0]) > .25).all(), name)

    def test_toon_bell_seams_and_drops(self):
        meshes, bindings = self.check_sewn_layer("25L", "bell")
        cloth = {k: m for k, m in meshes.items() if k.rsplit("_", 1)[1] not in ("Filigree", "Prism")}
        # The only boundaries are two upper arm seams and two openings deep
        # inside the sleeve. The rolled edges must weld across UV islands.
        self.check_openwork(cloth, bindings, .6, 1.35, [56]*4)
        _, _, rig, original = self.fit_assets("25K")
        _, _, _, fitted = self.fit_assets("25L")
        ribbon, = (s for s in rig["sources"] if s["sourceId"] == "ribbon")
        binary = (self.scene_path.parent / ribbon["skinBinary"]).read_bytes()
        before = self.fit_geometry(original["ribbon"])
        after = self.fit_geometry(fitted["ribbon"])
        for color in ("Navy", "Ink", "Filigree", "Prism"):
            name = "GeminiToonRibbon_"+color
            entry, = (m for m in ribbon["meshes"] if m["meshName"] == name)
            p = before[name]["POSITION"]
            _, j, w = self.read_toon_skin(binary, entry["jointsByteOffset"], entry, len(p))
            gone = np.setdiff1d(before[name]["indices"], after[name]["indices"])
            old = np.column_stack((p, j, w))[gone]
            if color in ("Navy", "Ink"):
                # Both the outside and the dark inner facing now use Navy.
                ring = 0 if color == "Navy" else 2
                edge = old.reshape(2, -1, 56, old.shape[1])[:, ring]
                sewn = cKDTree(np.column_stack(bindings["Navy"]))
                self.assertTrue((sewn.query(edge)[0] < 1e-7).all(), name)
            else:
                if color == "Filigree":
                    # The first two bands of metallic piping are now woven into the edge.
                    old = old[2*2*56:]
                np.testing.assert_array_equal(old, np.column_stack(bindings[color]))

    def test_toon_drape_preserves_bell_skin(self):
        original, first, old_rig, before = self.fit_assets("25L")
        preset, scene, rig, after = self.fit_assets("25M")
        self.assertEqual(original | {k: preset[k] for k in ("name", "wardrobe", "rig")}, preset)
        self.assertEqual(original["rig"] | {
            "posePreset": "clip", "animationClipPath": "Asset/Characters/Gemini/Animations/GeminiDrape.mcanim.bin",
            "clipLoop": False, "ozzAnimationEnabled": False,
        }, preset["rig"])
        self.assertEqual(old_rig, rig)
        self.assertEqual(first | {"sources": scene["sources"]}, scene)
        self.assertEqual(before | {"bell": after["bell"]}, after)
        self.assertNotEqual(before["bell"], after["bell"])
        old = self.fit_geometry(before["bell"])
        meshes, bindings = self.check_sewn_layer("25M", "bell")
        for name, mesh in meshes.items():
            np.testing.assert_array_equal(mesh["indices"], old[name]["indices"])
            if name.endswith(("_Navy", "_Violet", "_Ivory", "_Lining")):
                np.testing.assert_array_equal(mesh["TEXCOORD_0"], old[name]["TEXCOORD_0"])
                cap = old[name]["POSITION"][:, 1] >= 1.14
                np.testing.assert_array_equal(mesh["POSITION"][cap], old[name]["POSITION"][cap])
        cloth = {k: m for k, m in meshes.items() if not k.endswith(("_Filigree", "_Prism"))}
        self.check_openwork(cloth, bindings, .6, 1.35, [56]*4)

    def static_pose(self, preset, rotations, positions=()):
        path = ROOT / preset["rig"]["animationClipPath"]
        data = path.read_bytes()
        meta = read_json(path.with_suffix(".json"))
        header = struct.unpack_from("<4s4I3f8I", data)
        count = len(rotations)+len(positions)
        self.assertEqual(header[:5], (b"MCAN", 1, 8, 1, count))
        self.assertEqual(header[3], meta["frameCount"])
        self.assertAlmostEqual(header[5], meta["durationSeconds"])
        self.assertEqual(header[6], meta["sampleRateHz"])
        size, desc, names, rot, pos, end, _, _ = header[8:]
        self.assertLessEqual(names+size, rot)
        self.assertEqual((desc, names, pos, end), (64, 64+32*count, rot+16*len(rotations), len(data)))
        self.assertEqual(pos+12*len(positions), end)
        world = np.tile(np.eye(4), (len(self.bones), 1, 1))
        world[:, :3, 3] = self.rest
        for i, joint in enumerate((*positions, *rotations)):
            start, length, mask, index, t, *_ = struct.unpack_from("<8I", data, desc+32*i)
            name = data[names+start:names+start+length].decode()
            self.assertEqual(name, self.names[joint])
            if i < len(positions):
                self.assertEqual((mask, t), (4, i))
                world[joint, :3, 3] += np.frombuffer(data, "<f4", 3, pos+12*t)
                continue
            self.assertEqual((mask, index), (65, i-len(positions)))
            q = np.frombuffer(data, "<f4", 4, rot+16*index)
            self.assertAlmostEqual(np.linalg.norm(q), 1., places=6)
            world[joint, :3, :3] = Rotation.from_quat(q).as_matrix()
        for j, bone in enumerate(self.skeleton["bones"]):
            if bone["parent"] >= 0:
                world[j] = world[bone["parent"]] @ world[j]
        return world

    def test_toon_drape_pose_and_plumb_line(self):
        preset, _, _, _ = self.fit_assets("25M")
        world = self.static_pose(preset, range(8, 16))
        _, bindings = self.check_sewn_layer("25M", "bell")
        gems, joints, weights = bindings["Prism"]
        for sign, upper in ((1, 9), (-1, 13)):
            shoulder, elbow, wrist = world[upper:upper+3, :3, 3]
            self.assertTrue(shoulder[1] > elbow[1] > wrist[1])
            self.assertTrue(.27 < sign*wrist[0] < .32 and .90 < wrist[1] < .95)
            # Each gem has two fans of eight facets. Their centers must line
            # up with gravity after the corner's two-bone DQ rotation.
            side = gems[:, 0]*sign > 0
            self.assertTrue((joints[side, :2] == [upper, upper+1]).all())
            w, = np.unique(weights[side], axis=0)
            # Interpolate the two girdles at depths -0.85h and +0.27h.
            # Averaging all facets biases the larger gem towards the back.
            fans = gems[side].reshape(2, 2, 8, 3, 3)
            centers = np.average(fans[:, :, :, 1].mean(axis=2), axis=1, weights=[.27, .85])
            q = Rotation.from_matrix(world[upper:upper+2, :3, :3]).as_quat()
            line = Rotation.from_quat(w[:2] @ q).apply(centers[1]-centers[0])
            np.testing.assert_allclose(line[[0, 2]], 0., atol=1e-6)
            self.assertLess(line[1], -.05)

    def test_toon_stance_balance_and_contacts(self):
        old, _, original_rig, _ = self.fit_assets("25M")
        preset, _, rig, files = self.fit_assets("25N")
        self.assertEqual(rig, original_rig)
        clip = "Asset/Characters/Gemini/Animations/GeminiStance.mcanim.bin"
        self.assertEqual(preset, old | {"name": preset["name"], "rig": old["rig"] | {"animationClipPath": clip}})
        arms = range(8, 16)
        before = self.static_pose(old, arms)
        world = self.static_pose(preset, (2, 3, *arms, 20, 21, 22, 16, 17, 18), positions=(1,))
        np.testing.assert_allclose(world[3:16, :3, :3], before[3:16, :3, :3], atol=1e-6)
        x, y, z = world[:, :3, 3].T
        self.assertTrue(x[2] < 0 and y[20] > y[16])
        self.assertTrue(x[20] < x[21] < x[22] < 0 < x[17] < x[16] < x[18])
        self.assertTrue(z[18] < z[22] < z[17])

        # Check the skinned platform soles, since ankle heights alone miss toe penetration.
        source, = (s for s in rig["sources"] if s["sourceId"] == "couture")
        entry, = (m for m in source["meshes"] if m["meshName"] == "GeminiToonCouture_Ink")
        mesh = self.fit_geometry(files["couture"])[entry["meshName"]]
        p = mesh["POSITION"]
        binary = (self.scene_path.parent / source["skinBinary"]).read_bytes()
        _, j, w = self.read_toon_skin(binary, entry["jointsByteOffset"], entry, len(p))
        sole = np.unique(mesh["indices"])
        sole = sole[p[sole, 1] < 1e-5]
        self.assertTrue((w[sole, 0] == 1.).all())
        skin = world @ self.array(self.skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        for foot in (22, 18):
            vertices = p[sole[j[sole, 0] == foot]]
            self.assertEqual(len(vertices), 100)
            height = vertices @ skin[foot, 1, :3]+skin[foot, 1, 3]
            if foot == 22:
                np.testing.assert_allclose(height, 0., atol=1e-5)
            else:
                self.assertAlmostEqual(height.min(), 0., delta=1e-5)
                self.assertAlmostEqual(height[vertices[:, 2].argmin()], .0587, delta=.001)

    def test_toon_legs_preserve_stance_and_skin(self):
        old, first, binding, before = self.fit_assets("25N")
        preset, second, rig, after = self.fit_assets("25O")
        self.assertEqual(preset, old | {"name": preset["name"], "wardrobe": preset["wardrobe"]})
        self.assertEqual(binding, rig)
        self.assertEqual(first | {k: second[k] for k in ("sources", "materials")}, second)
        layers = {"main": ("Gemini_Body", .687), "outfit": ("GeminiToonDress_Ivory", .4)}
        self.assertEqual(before | {k: after[k] for k in layers}, after)
        for key, (target, limit) in layers.items():
            original, changed = self.fit_geometry(before[key]), self.fit_geometry(after[key])
            self.assertEqual(original.keys(), changed.keys())
            for name, mesh in original.items():
                new = changed[name]
                fixed = mesh["POSITION"][:, 1] >= limit
                for attr, data in mesh.items():
                    if name != target or attr == "indices" or (key == "main" and attr == "TEXCOORD_0"):
                        np.testing.assert_array_equal(data, new[attr])
                    else:
                        np.testing.assert_array_equal(data[fixed], new[attr][fixed])
                if name == target:
                    pos = new["POSITION"]
                    f = new["indices"].reshape(-1, 3)
                    f = f[~fixed[f].any(axis=1)]
                    a, b, c = pos[f].transpose(1, 0, 2)
                    area = np.cross(b-a, c-a)
                    self.assertTrue((np.sum(area*new["NORMAL"][f].mean(1), axis=1) > 0).all())
                    n, t = new["NORMAL"][~fixed], new["TANGENT"][~fixed, :3]
                    np.testing.assert_allclose(np.sum(n*t, axis=1), 0., atol=1e-5)
        maps = {"Gemini_SkinBody": ("baseColorTexture", "LegSkin.png"),
                  "GeminiToonDress_Ivory": ("customTexture0", "GaiterIvory.png")}
        for a, b in zip(first["materials"], second["materials"], strict=True):
            if a["sourceName"] not in maps:
                self.assertEqual(a, b)
                continue
            self.assertEqual(a | {"materialAsset": b["materialAsset"]}, b)
            slot, texture = maps[a["sourceName"]]
            mat = read_json(self.asset_uri(b["materialAsset"]["uri"]))
            self.assertEqual(self.asset_uri(mat["resources"][slot]), GEMINI / "Toon/Textures" / texture)

    def test_toon_legs_taper_and_gathers(self):
        def parts(stage):
            files = self.fit_assets(stage)[-1]
            skin = self.fit_geometry(files["main"])["Gemini_Body"]["POSITION"]
            ivory = self.fit_geometry(files["outfit"])["GeminiToonDress_Ivory"]["POSITION"]
            return skin[skin[:, 0] > 0], ivory[ivory[:, 1] < .4].reshape(2, 25, 64, 3)

        original, old = parts("25N")
        leg, sock = parts("25O")
        def width(p, height):
            return np.ptp(p[abs(p[:, 1]-height) < .007, 0])

        for height in (.355, .520):
            self.assertTrue(.84 < width(leg, height)/width(original, height) < .96)
        # The cuff, welt and split fold crests must stay sewn on both legs.
        np.testing.assert_array_equal(old[:, [0, -1]], sock[:, [0, -1]])
        cuts = [1, 4, 9, 14, 19]
        np.testing.assert_array_equal(sock[:, cuts], sock[:, np.add(cuts, 1)])
        gaps = np.delete(-np.diff(sock[..., 1], axis=1), cuts, axis=1)
        self.assertGreater(gaps.min(), .001)
        self.assertTrue((np.ptp(sock[:, 12, :, 0], axis=1) < np.ptp(old[:, 12, :, 0], axis=1)).all())

    def test_toon_footwear_fit_and_contacts(self):
        old, first, binding, before = self.fit_assets("25O")
        preset, scene, rig, after = self.fit_assets("25P")
        self.assertEqual(old | {"name": preset["name"], "wardrobe": preset["wardrobe"]}, preset)
        self.assertEqual(binding, rig)
        layers = ("outfit", "couture")
        # Only footwear views and their material URIs may change.
        for a, b in zip(first["sources"], scene["sources"], strict=True):
            if a["id"] in layers:
                a["path"] = b["path"]
        bindings = {"GeminiToonDress_Ivory": "PlushIvory", "GeminiToonDress_Navy": "SatinBow",
                    "GeminiToonCouture_Navy": "PolishedToe", "GeminiToonCouture_Iris": "PearlPlatform"}
        for a, b in zip(first["materials"], scene["materials"], strict=True):
            if a != b:
                self.assertIn(a["sourceId"], layers)
                name = bindings.pop(a["sourceName"])
                path = self.asset_uri(b["materialAsset"]["uri"])
                self.assertEqual(path, GEMINI / "Toon/Materials" / (name+".material"))
                material = read_json(path)
                self.asset_uri(material["definition"])
                slot, tex = (("baseColorTexture", "Platform_Pearl.png") if name == "PearlPlatform"
                             else ("customTexture0", "Footwear_Folds.png"))
                self.assertEqual(self.asset_uri(material["resources"][slot]), GEMINI / "Toon/Textures" / tex)
                a["materialAsset"]["uri"] = b["materialAsset"]["uri"]
        self.assertFalse(bindings)
        self.assertEqual(first, scene)

        positions = {}
        for key in layers:
            original, revised = self.fit_geometry(before[key]), self.fit_geometry(after[key])
            self.assertEqual(original.keys(), revised.keys())
            for name, mesh in original.items():
                np.testing.assert_array_equal(mesh["indices"], revised[name]["indices"])
                p, q = mesh["POSITION"], revised[name]["POSITION"]
                self.assertEqual(p.shape, q.shape)
                fixed = p[:, 1] >= .4
                for attr in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"):
                    np.testing.assert_array_equal(mesh[attr][fixed], revised[name][attr][fixed])
                n, t = revised[name]["NORMAL"], revised[name]["TANGENT"][:, :3]
                np.testing.assert_allclose(np.sum(n[~fixed]*t[~fixed], axis=1), 0., atol=1e-5)
                if name == "GeminiToonCouture_Iris":
                    # The mirrored soles must not interpolate across the wrap seam.
                    uv = revised[name]["TEXCOORD_0"]
                    self.assertTrue(np.all((uv >= 0.) & (uv <= 1.)))
                    tri = mesh["indices"].reshape(-1, 3)
                    self.assertLess(np.ptp(uv[tri, 0], axis=1).max(), .5)
                positions[name] = p, q

        # Identical foot tracks and weights carry these same contact points into the stance.
        p, q = positions["GeminiToonCouture_Ink"]
        np.testing.assert_array_equal(p[p[:, 1] < 1e-5], q[q[:, 1] < 1e-5])
        p, q = positions["GeminiToonDress_Ivory"]
        sock, puff = (v[p[:, 1] < .4].reshape(2, 25, 64, 3) for v in (p, q))
        np.testing.assert_array_equal(sock[:, [0, -1]], puff[:, [0, -1]])
        wider = np.ptp(puff, axis=2)-np.ptp(sock, axis=2)
        self.assertTrue((wider[..., [0, 2]].max(axis=(1, 2)) > 0).all())
        cap, dome = positions["GeminiToonCouture_Navy"]
        bow, ribbon = positions["GeminiToonDress_Navy"]
        for sign in (-1, 1):
            toe = (cap[:, 0]*sign > 0) & (cap[:, 1] < .2) & (cap[:, 2] > .14)
            self.assertGreater(dome[toe, 1].max(), cap[toe, 1].max())
            ankle = (bow[:, 0]*sign > 0) & (bow[:, 1] < .2)
            self.assertFalse(np.allclose(bow[ankle], ribbon[ankle]))

    def test_toon_shoe_satin_replaces_ankle_panels(self):
        recut = self.check_panel_replacement("25P", "25Q", "shoeSatin")
        self.assertEqual({name: len(p) for name, p in recut.items() if len(p)}, {
            "GeminiToonDress_Navy": 832, "GeminiToonDress_Violet": 400,
            "GeminiToonDress_Ink": 260, "GeminiToonDress_Iris": 104,
        })
        for name, p in recut.items():
            self.assertTrue(((p[:, 1] > .035) & (p[:, 1] < .18)).all(), name)

        meshes, bindings = self.check_sewn_layer("25Q", "shoeSatin")
        self.assertEqual(set(meshes), {"GeminiToonShoeSatin_Navy", "GeminiToonShoeSatin_Violet"})
        # Each old strap is four rows of 37 stitches, followed by the two
        # violet loop edges. Keep its exact fit between the gold borders.
        strap, feet, rigid = bindings["Violet"]
        old = recut["GeminiToonDress_Violet"].reshape(2, 200, 3)
        np.testing.assert_array_equal(strap.reshape(2, 148, 3), old[:, :148])
        np.testing.assert_array_equal(feet[:, 0], np.where(strap[:, 0] > 0, 18, 22))
        np.testing.assert_array_equal(rigid[:, 0], 1.)

        bow, joints, weights = bindings["Navy"]
        foot = np.where(bow[:, 0] > 0, 18, 22)
        np.testing.assert_array_equal(joints[:, :2], np.column_stack((foot-1, foot)))
        np.testing.assert_allclose(weights[:, 0], .48)
        np.testing.assert_allclose(weights[:, 1], .52)

        # Weld the split shading seams. The four loops and four tails
        # must each enclose a lining, with no exposed or doubled edges.
        points, ids = np.unique(bow, axis=0, return_inverse=True)
        faces = ids.ravel()[meshes["GeminiToonShoeSatin_Navy"]["indices"]].reshape(-1, 3)
        edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        pairs, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        np.testing.assert_array_equal(count, 2)
        graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(points), len(points)))
        self.assertEqual(connected_components(graph, directed=False, return_labels=False), 8)

    def test_toon_painted_fabric_preserves_fitting(self):
        old, previous, old_rig, sources = self.fit_assets("25Q")
        preset, scene, rig, files = self.fit_assets("25R")
        self.assertEqual(preset, old | {"name": preset["name"], "wardrobe": preset["wardrobe"]})
        self.assertEqual((rig, files), (old_rig, sources))
        self.assertEqual(scene, previous | {"materials": scene["materials"]})

        # Some of the same 25Q swatches are used on the shoe and sock trim.
        # Scope substitutions to the source, even when the incoming URI matches.
        expected = {
            "outfit": {"Navy"}, "ribbon": {"Navy", "Violet", "Lining"},
            "pleats": {"Ivory"}, "flounce": {"Ivory", "Lining"}, "bodice": {"Navy", "Violet"},
            "tailoring": {"Navy", "Ivory", "Violet", "Lining"}, "bell": {"Navy", "Ivory", "Violet", "Lining"},
        }
        definition = GEMINI / "Toon/Materials/PaintedFabric.materialdef"
        slots = read_json(definition)["defaults"]["valueParameterMetadata"]
        panels = {}
        for a, b in zip(previous["materials"], scene["materials"], strict=True):
            if a == b:
                continue
            key = a["sourceId"], a["sourceName"].split("_")[-1]
            self.assertNotIn(key, panels)
            self.assertEqual(b, a | {"materialAsset": a["materialAsset"] | {"uri": b["materialAsset"]["uri"]}})
            instance = read_json(self.asset_uri(b["materialAsset"]["uri"]))
            self.assertEqual(self.asset_uri(instance["definition"]), definition)
            mask = self.asset_uri(instance["resources"]["customTexture0"])
            self.assertEqual(mask.parent, GEMINI / "Toon/Textures")
            values = instance["valueParameters"]
            self.assertEqual(set(values), {str(s["slot"]) for s in slots})
            for slot in slots:
                value = values[str(slot["slot"])]
                self.assertEqual(len(value), 4)
                self.assertTrue(all(slot["min"] <= v <= slot["max"] for v in value), (key, slot))
            panels[key] = values

        self.assertEqual(set(panels), {(k, colour) for k, group in expected.items() for colour in group})
        for colour, layers in (("Navy", ("outfit", "bodice", "tailoring", "bell")),
                               ("Ivory", ("pleats", "flounce", "tailoring", "bell")),
                               ("Violet", ("bodice", "bell", "ribbon"))):
            self.assertEqual(len({tuple(panels[k, colour]["11"]) for k in layers}), 1)
        # Dark cloth, satin and pale facing must remain ordered in both
        # the dye and its crease colour, even if the palette is retuned.
        dye = np.array([panels["bell", k]["11"][:3] for k in ("Navy", "Violet", "Lining", "Ivory")])
        shadow = np.array([panels["bell", k]["0"][:3] for k in ("Navy", "Violet", "Lining", "Ivory")])
        for swatches in (dye, dye*shadow):
            self.assertTrue((np.diff(swatches @ [.2126, .7152, .0722]) > 0.).all())

    def test_toon_painted_fabric_masks(self):
        from PIL import Image

        program = read_json(GEMINI / "Toon/Materials/PaintedFabric.materialdef")["surfaceProgram"]
        self.assertEqual(program["closure"]["name"], "StylizedToon")
        nodes = program["nodes"]
        self.assertEqual(nodes["folds"]["op"], "textureSampleLinear")
        self.assertEqual(nodes["folds"]["texture"], "custom0")
        for node, channel in zip(("valley", "ridge", "fleck", "dyeMask"), "xyzw"):
            self.assertEqual(nodes[node]["components"], channel*4)
            self.assertEqual(nodes[node]["args"], [{"ref": "folds"}])

        # The two cuts of the train meet at v=.74. Keep the common indigo
        # dye there and restore the full swatch before the fine white piping.
        from BuildGeminiToonFabric import chart
        with Image.open(GEMINI / "Toon/Textures/PaintTrims_Folds.png") as atlas:
            self.assertEqual(atlas.mode, "RGBA")
            u, v = np.meshgrid(np.linspace(0., 1., 27), [.50, .74, .915])
            x, y = (chart("train", u, v)*atlas.size).astype(int).T
            mask = np.asarray(atlas)[:, :, 3]
            alpha = mask[y, x].reshape(u.shape)
            np.testing.assert_array_equal(alpha[1], 0)
            np.testing.assert_array_equal(alpha[[0, 2]], 255)
            for tile in ("plain", "wrap", "belt", "yoke", "streamer", "bow"):
                x, y = (chart(tile, u, v)*atlas.size).astype(int).T
                np.testing.assert_array_equal(mask[y, x], 255)

    def test_toon_brush_preserves_pose_and_palette(self):
        old, base, previous_rig, sources = self.fit_assets("25R")
        preset, scene, rig, files = self.fit_assets("25S")
        path = preset["wardrobe"]["outfitScenePath"]
        self.assertEqual(preset, old | {"name": preset["name"], "wardrobe": old["wardrobe"] | {"outfitScenePath": path}})
        self.assertEqual((rig, files), (previous_rig, sources))
        self.assertEqual(scene, base | {"materials": scene["materials"]})

        expected = {("bell", "GeminiToonBell_Navy"): "BrushSleeves",
                    ("outfit", "GeminiToonDress_Navy"): "BrushWaist"}
        for a, b in zip(base["materials"], scene["materials"], strict=True):
            if a == b:
                continue
            name = expected.pop((a["sourceId"], a["sourceName"]))
            uri = b["materialAsset"]["uri"]
            self.assertEqual(b, a | {"materialAsset": a["materialAsset"] | {"uri": uri}})
            self.assertEqual(self.asset_uri(uri), GEMINI / "Toon/Materials" / (name+".material"))
            prior = read_json(self.asset_uri(a["materialAsset"]["uri"]))
            updated = read_json(self.asset_uri(uri))
            mask = updated["resources"]["customTexture0"]
            self.assertEqual(updated, prior | {"resources": prior["resources"] | {"customTexture0": mask}})
            self.assertEqual(self.asset_uri(mask), GEMINI / "Toon/Textures" / (name+"_Folds.png"))
        self.assertFalse(expected)

    def test_toon_brush_panels(self):
        from PIL import Image
        from BuildGeminiToonBell import PAD as bell_pad
        from BuildGeminiToonFabric import TILE, TILES, PAD

        def atlas(name):
            with Image.open(GEMINI / "Toon/Textures" / (name+"_Folds.png")) as image:
                return np.asarray(image)

        def resemblance(a, b):
            return np.corrcoef(a.ravel(), b.ravel())[0, 1]

        # Each sleeve occupies half the first row. Compare the reflection on
        # the exposed folds in matching UVs and protect the seam and piping.
        old, new = atlas("PaintBell"), atlas("BrushSleeves")
        h, w = old.shape[0]//4, old.shape[1]//2
        np.testing.assert_array_equal(new[h:], old[h:])
        v = (.25*(np.arange(h)+.5)/h-bell_pad)/(.25-2*bell_pad)
        u = (.5*(np.arange(w)+.5)/w-.25)/(.25-bell_pad)
        trim = ((v <= .05) | (v >= .855))[:, None] | (abs(u) >= .965)
        np.testing.assert_array_equal(new[:h][np.tile(trim, 2)], old[:h][np.tile(trim, 2)])
        folds = ((v > .16) & (v < .82))[:, None] & (u > -.18) & (u < .75)

        def sleeve_pair(image):
            left, right = np.hsplit(image[:h, :, 1], 2)
            return resemblance(left[folds], right[folds])

        self.assertLess(sleeve_pair(new), sleeve_pair(old))

        # Only the three front panels may change. Alpha contains the train dye.
        old, new = atlas("PaintTrims"), atlas("BrushWaist")
        np.testing.assert_array_equal(new[..., 3], old[..., 3])
        for i, name in enumerate(TILES):
            y, x = divmod(i, 4)
            tile = np.s_[y*TILE:(y+1)*TILE, x*TILE:(x+1)*TILE, :3]
            self.assertEqual(not np.array_equal(new[tile], old[tile]), name in ("belt", "yoke", "wrap"), name)
            if name == "belt":
                a, b = (image[tile][PAD:-PAD, PAD:-PAD, 1] for image in (old, new))
                self.assertLess(resemblance(b, b[:, ::-1]), resemblance(a, a[:, ::-1]))

    def test_toon_indigo_keeps_pose_and_folds(self):
        old, base, previous_rig, sources = self.fit_assets("25S")
        preset, scene, rig, files = self.fit_assets("25T")
        path = preset["wardrobe"]["outfitScenePath"]
        self.assertEqual(preset, old | {"name": preset["name"], "wardrobe": old["wardrobe"] | {"outfitScenePath": path}})
        self.assertEqual((rig, files), (previous_rig, sources))
        self.assertEqual(scene, base | {"materials": scene["materials"]})

        # Shoes and other navy pieces share colour names, not surface programs.
        expected = {"outfit": "Waist", "bell": "Sleeves", "ribbon": "Bow", "bodice": "Bodice", "tailoring": "Collar"}
        for a, b in zip(base["materials"], scene["materials"], strict=True):
            if a == b:
                continue
            name = "Indigo"+expected.pop(a["sourceId"])
            self.assertTrue(a["sourceName"].endswith("_Navy"))
            uri = b["materialAsset"]["uri"]
            self.assertEqual(b, a | {"materialAsset": a["materialAsset"] | {"uri": uri}})
            self.assertEqual(self.asset_uri(uri), GEMINI / "Toon/Materials" / (name+".material"))
            old_mat = read_json(self.asset_uri(a["materialAsset"]["uri"]))
            mat = read_json(self.asset_uri(uri))
            mask = mat["resources"]["customTexture1"]
            self.assertEqual(self.asset_uri(mask), GEMINI / "Toon/Textures" / (name+"_Reflection.png"))
            self.assertEqual(self.asset_uri(mat["definition"]), GEMINI / "Toon/Materials/IndigoFabric.materialdef")
            self.assertEqual(mat, old_mat | {"definition": mat["definition"],
                                             "resources": old_mat["resources"] | {"customTexture1": mask}})
        self.assertFalse(expected)

    def test_toon_indigo_reflection_masks(self):
        from PIL import Image
        from BuildGeminiToonBell import PAD
        from BuildGeminiToonFabric import TILES, chart

        program = read_json(GEMINI / "Toon/Materials/IndigoFabric.materialdef")["surfaceProgram"]
        nodes = program["nodes"]
        self.assertEqual(program["closure"]["name"], "StylizedToon")
        self.assertEqual(nodes["folds"]["texture"], "custom0")
        self.assertEqual(nodes["reflection"], nodes["folds"] | {"texture": "custom1"})
        self.assertEqual(nodes["reflection"]["op"], "textureSampleLinear")
        for name, channel in zip(("pool", "violet", "edge"), "xyz"):
            self.assertEqual(nodes[name], {"op": "swizzle", "components": channel*4, "args": [{"ref": "reflection"}]})

        def mask(name):
            with Image.open(GEMINI / "Toon/Textures" / ("Indigo"+name+"_Reflection.png")) as image:
                self.assertEqual(image.mode, "RGB")
                return np.asarray(image)

        # The same belt UVs address the waist on one mesh and the leg band
        # on another. The latter must not inherit the waist reflection.
        for name, active in (("Waist", {"belt", "wrap", "yoke"}), ("Bow", {"train", "streamer", "bow"})):
            atlas = mask(name)
            n = atlas.shape[0]//4
            for i, tile in enumerate(TILES):
                y, x = divmod(i, 4)
                rgb = atlas[y*n:(y+1)*n, x*n:(x+1)*n]
                self.assertEqual(bool(np.any(rgb)), tile in active, (name, tile))
            if name == "Bow":
                u, v = np.meshgrid(np.linspace(0., 1., 17), [.74, .85, .915])
                x, y = (chart("train", u, v)*atlas.shape[0]).astype(int).T
                np.testing.assert_array_equal(atlas[y, x][:, [0, 2]], 0)

        sleeves = mask("Sleeves")
        h = sleeves.shape[0]//4
        np.testing.assert_array_equal(sleeves[h:], 0)
        v = (.25*(np.arange(h)+.5)/h-PAD)/(.25-2*PAD)
        np.testing.assert_array_equal(sleeves[:h][v >= .855, :, ::2], 0)
        left, right = np.hsplit(sleeves[:h, :, 2], 2)
        self.assertFalse(np.array_equal(left, right))
        for panel in (left, right):
            np.testing.assert_array_equal(panel[:, [0, -1]], 0)
        for name in ("Bodice", "Collar"):
            image = mask(name)
            self.assertTrue(np.any(image[..., 2]))
            np.testing.assert_array_equal(image[len(image)//2:], 0)

    def test_toon_ivory_layers_keep_material_boundaries(self):
        old, base, previous_rig, sources = self.fit_assets("25T")
        preset, scene, rig, files = self.fit_assets("25U")
        path = preset["wardrobe"]["outfitScenePath"]
        self.assertEqual(preset, old | {"name": preset["name"], "wardrobe": old["wardrobe"] | {"outfitScenePath": path}})
        self.assertEqual((rig, files), (previous_rig, sources))
        self.assertEqual(scene, base | {"materials": scene["materials"]})
        definition = GEMINI / "Toon/Materials/IvoryVeil.materialdef"
        palette = read_json(definition)["defaults"]["valueParameters"]
        expected = {("bell", "Ivory"): "Cuff", ("bell", "Lining"): "CuffLining",
                    ("pleats", "Ivory"): "Pleats", ("flounce", "Ivory"): "Lace",
                    ("flounce", "Lining"): "Backing", ("outfit", "Ivory"): "Underlay"}
        for a, b in zip(base["materials"], scene["materials"], strict=True):
            if a == b:
                continue
            name = expected.pop((a["sourceId"], a["sourceName"].rsplit("_", 1)[1]))
            uri = b["materialAsset"]["uri"]
            self.assertEqual(b, a | {"materialAsset": a["materialAsset"] | {"uri": uri}})
            self.assertEqual(self.asset_uri(uri), GEMINI / "Toon/Materials" / ("Veil"+name+".material"))
            old_mat = read_json(self.asset_uri(a["materialAsset"]["uri"]))
            mat = read_json(self.asset_uri(uri))
            if name == "Underlay":
                atlas = mat["resources"]["customTexture0"]
                self.assertEqual(self.asset_uri(atlas), GEMINI / "Toon/Textures/VeilUnderlay_Folds.png")
                self.assertEqual(mat, old_mat | {"resources": old_mat["resources"] | {"customTexture0": atlas}})
                continue
            mask = mat["resources"]["customTexture1"]
            texture = "Veil"+name.removesuffix("Lining")+"_Light.png"
            self.assertEqual(self.asset_uri(mask), GEMINI / "Toon/Textures" / texture)
            self.assertEqual(self.asset_uri(mat["definition"]), definition)
            values = palette
            if a["sourceName"].endswith("_Lining"):
                dye = mat["valueParameters"]["11"]
                self.assertLess(dye[0], palette["11"][0])
                self.assertGreater(dye[2], dye[0])
                values = palette | {"11": dye}
            self.assertEqual(mat, old_mat | {"definition": mat["definition"], "valueParameters": values,
                                             "resources": old_mat["resources"] | {"customTexture1": mask}})
            self.assertEqual(mat["features"]["alphaMode"], "opaque")
        self.assertFalse(expected)

    def test_toon_ivory_veil_and_shared_atlases(self):
        from PIL import Image
        from BuildGeminiToonFabric import TILE, TILES
        from BuildGeminiToonFootwear import ATLAS

        program = read_json(GEMINI / "Toon/Materials/IvoryVeil.materialdef")["surfaceProgram"]
        nodes = program["nodes"]
        self.assertEqual(program["closure"]["name"], "StylizedToon")
        self.assertEqual(nodes["folds"]["texture"], "custom0")
        self.assertEqual(nodes["veil"], nodes["folds"] | {"texture": "custom1"})
        self.assertEqual(nodes["veil"]["op"], "textureSampleLinear")
        for name, channel in zip(("overlap", "thin", "chip"), "xyz"):
            self.assertEqual(nodes[name], {"op": "swizzle", "components": channel*4, "args": [{"ref": "veil"}]})

        def pixels(name):
            with Image.open(GEMINI / "Toon/Textures" / name) as image:
                return np.asarray(image)

        # One draw addresses both the underskirt and footwear. The new
        # fold map must preserve every texel outside the pleats tile.
        diff = pixels(ATLAS) != pixels("VeilUnderlay_Folds.png")
        for i, tile in enumerate(TILES):
            y, x = divmod(i, 4)
            changed = diff[y*TILE:(y+1)*TILE, x*TILE:(x+1)*TILE].any()
            self.assertEqual(changed, tile == "pleats")
        def light(name):
            mask = pixels("Veil"+name+"_Light.png")
            self.assertEqual(mask.shape[2], 3)
            self.assertTrue((np.ptp(mask, axis=(0, 1)) > 80).all())
            return mask

        lace = light("Lace")
        self.assertGreater(lace[-40:, :, 1].mean(), lace[:40, :, 1].mean())
        pleats = light("Pleats")
        self.assertFalse(pleats[:2*TILE].any() or pleats[:, 3*TILE:].any())
        backing = light("Backing")
        self.assertFalse(backing[TILE:].any() or backing[:, :2*TILE].any() or backing[:, 3*TILE:].any())
        cuff = light("Cuff")
        n = len(cuff)//4
        self.assertFalse(cuff[:n].any() or cuff[3*n:].any())
        self.assertFalse(np.array_equal(*np.hsplit(cuff, 2)))
        for wrist in np.hsplit(cuff, 2):
            self.assertTrue(wrist[n:2*n].any(axis=(0, 1)).all())
            self.assertTrue(wrist[2*n:3*n].any(axis=(0, 1)).all())

    def test_toon_waist_satin_keeps_outfit_and_pose(self):
        old, base, previous_rig, sources = self.fit_assets("25U")
        preset, scene, rig, files = self.fit_assets("25V")
        path = preset["wardrobe"]["outfitScenePath"]
        self.assertEqual(preset, old | {"name": preset["name"], "wardrobe": old["wardrobe"] | {"outfitScenePath": path}})
        self.assertEqual((rig, files), (previous_rig, sources))
        self.assertEqual(scene, base | {"materials": scene["materials"]})
        before, after = base["materials"], scene["materials"]
        (a, b), = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
        self.assertEqual((a["sourceId"], a["sourceName"]), ("outfit", "GeminiToonDress_Navy"))
        uri = b["materialAsset"]["uri"]
        self.assertEqual(self.asset_uri(uri), GEMINI / "Toon/Materials/WaistSatin.material")
        self.assertEqual(b, a | {"materialAsset": a["materialAsset"] | {"uri": uri}})
        parent = read_json(self.asset_uri(a["materialAsset"]["uri"]))
        mat = read_json(self.asset_uri(uri))
        self.assertEqual(mat, parent | {"resources": mat["resources"]})
        self.assertEqual(self.asset_uri(mat["definition"]), GEMINI / "Toon/Materials/IndigoFabric.materialdef")
        self.assertEqual(set(mat["resources"]), {"customTexture0", "customTexture1"})
        for slot, suffix in (("customTexture0", "Folds"), ("customTexture1", "Reflection")):
            expected = GEMINI / "Toon/Textures" / ("WaistSatin_"+suffix+".png")
            self.assertEqual(self.asset_uri(mat["resources"][slot]), expected)

    def test_toon_waist_satin_isolated_from_wrap(self):
        from PIL import Image
        from BuildGeminiToonFabric import TILES

        def pixels(name, mode):
            with Image.open(GEMINI / "Toon/Textures" / name) as image:
                self.assertEqual(image.mode, mode)
                return np.asarray(image)

        # The skirt and the two tiers of the belt are a single draw.
        for source, kind, mode in (("BrushWaist", "Folds", "RGBA"), ("IndigoWaist", "Reflection", "RGB")):
            original = pixels(source+"_"+kind+".png", mode)
            satin = pixels("WaistSatin_"+kind+".png", mode)
            self.assertEqual(satin.shape, original.shape)
            if kind == "Folds":
                np.testing.assert_array_equal(satin[:, :, 3], original[:, :, 3])
            n = len(satin)//4
            for i, name in enumerate(TILES):
                y, x = divmod(i, 4)
                tile = np.s_[y*n:(y+1)*n, x*n:(x+1)*n]
                if name in ("belt", "yoke"):
                    # More light on the broad folds, less in the sharp
                    # specular flecks and the view-dependent edge mask.
                    a, b = original[tile], satin[tile]
                    if kind == "Folds":
                        self.assertGreater(b[:, :, 1].mean(), a[:, :, 1].mean())
                    self.assertLess(b[:, :, 2].mean(), a[:, :, 2].mean())
                    self.assertGreater(b[:, :, 2].max(), 0)
                else:
                    np.testing.assert_array_equal(satin[tile], original[tile])

    def check_continuous_panel(self, meshes):
        # Weld the different material regions. Only the perimeter of the
        # whole cut should be exposed, with no extra boundary at a stitch.
        pieces, triangles = [], []
        start = 0
        for mesh in meshes.values():
            pieces.append(mesh["POSITION"])
            triangles.append(mesh["indices"].reshape(-1, 3)+start)
            start += len(pieces[-1])
        points, ids = np.unique(np.vstack(pieces), axis=0, return_inverse=True)
        faces = ids.ravel()[np.vstack(triangles)]
        edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertEqual(counts.max(), 2)
        self.assertEqual(len(points)-len(pairs)+len(faces), 1)
        border = pairs[counts == 1]
        _, degree = np.unique(border, return_counts=True)
        np.testing.assert_array_equal(degree, 2)
        graph = coo_matrix((np.ones(len(border)), border.T), shape=(len(points), len(points)))
        _, labels = connected_components(graph, directed=False)
        self.assertEqual(len(np.unique(labels[border])), 1)

    def test_toon_waist_hem_fit_and_seams(self):
        removed = self.check_panel_replacement("25V", "25W", "waistHem")
        self.assertEqual({name: len(p) for name, p in removed.items() if len(p)}, {
            "GeminiToonDress_Navy": 220, "GeminiToonDress_Violet": 110, "GeminiToonDress_Ivory": 110,
        })
        meshes, bindings = self.check_sewn_layer("25W", "waistHem")
        self.assertEqual(set(bindings), {"Navy", "Violet", "Ivory"})
        for p, joints, weights in bindings.values():
            np.testing.assert_array_equal(joints[:, 0], 2)
            np.testing.assert_array_equal(weights[:, 0], 1.)

        # The 55 original stitches stay put, extending by three at each
        # end to meet the two train roots on the same fitted belt ring.
        _, _, _, files = self.fit_assets("25W")
        pins = bindings["Navy"][0][:61]
        np.testing.assert_array_equal(pins[3:-3], removed["GeminiToonDress_Navy"][:55])
        for part, name, seam in (("outfit", "GeminiToonDress_Navy", pins),
                                 ("ribbon", "GeminiToonRibbon_Navy", pins[::60])):
            mesh = self.fit_geometry(files[part])[name]
            live = mesh["POSITION"][np.unique(mesh["indices"])]
            np.testing.assert_array_equal(cKDTree(live).query(seam)[0], 0.)

        self.check_continuous_panel(meshes)

        old = removed["GeminiToonDress_Violet"].reshape(2, 55, 3)
        tape = bindings["Violet"][0].reshape(3, 121, 3)
        width = np.linalg.norm(np.diff(tape, axis=0), axis=2).sum(0)
        self.assertLess(width.max(), np.linalg.norm(old[0]-old[1], axis=1).max())
        self.assertGreater(width.min(), .001)
        hem = bindings["Ivory"][0].reshape(4, 121, 3)[2]
        self.assertGreater(np.max(abs(hem[:, 1]-hem[::-1, 1])), .002)
        self.assertLess(abs(hem[np.argmin(hem[:, 1]), 0]), .015)

    def test_toon_waist_hem_folds(self):
        from PIL import Image

        mats = GEMINI / "Toon/Materials"
        old = read_json(mats / "WaistSatin.material")
        mat = read_json(mats / "WaistHem.material")
        self.assertEqual(mat, old | {"resources": mat["resources"]})
        for slot, key, mode in (("customTexture0", "Folds", "RGBA"), ("customTexture1", "Reflection", "RGB")):
            path = self.asset_uri(mat["resources"][slot])
            self.assertEqual(path.name, "WaistHem_"+key+".png")
            with Image.open(path) as image:
                self.assertEqual((image.size, image.mode), ((512, 128), mode))
                data = np.asarray(image)
            # The back of the turned edge must not catch the highlights of the face.
            self.assertGreater(data[:104, :, 2].max(), 0)
            np.testing.assert_array_equal(data[110:, :, 2], 0)
            if key == "Folds":
                np.testing.assert_array_equal(data[:, :, 3], 255)
                np.testing.assert_array_equal(data[110:, :, 1], 0)

    def test_toon_skirt_drape_fit_and_roll(self):
        removed = self.check_panel_replacement("25W", "25X", "skirtDrape")
        self.assertEqual({name: len(p) for name, p in removed.items() if len(p)}, {
            "GeminiToonDress_Navy": 310, "GeminiToonDress_Iris": 24, "GeminiToonDress_Ivory": 82,
        })
        meshes, bindings = self.check_sewn_layer("25X", "skirtDrape")
        self.check_continuous_panel(meshes)
        _, _, _, files = self.fit_assets("25X")
        pins = self.fit_geometry(files["waistHem"])["GeminiToonWaistHem_Navy"]["POSITION"][:41]
        # Both dyes meet at pin 37. Compare skin data as well as positions
        # across the common bias seam, light stripe and turn-under.
        for stream in range(3):
            navy, lilac, stripe = (bindings[c][stream] for c in ("Navy", "Violet", "Ivory"))
            seam = np.vstack((navy[:38], lilac[1:4]))
            if stream == 0:
                np.testing.assert_array_equal(seam, pins)
            elif stream == 1:
                np.testing.assert_array_equal(seam[:, 0], 2)
            else:
                np.testing.assert_array_equal(seam[:, 0], 1.)
            dim = navy.shape[1]
            body = navy[38:-6*93].reshape(-1, 75, dim)
            insert = lilac[4:].reshape(-1, 19, dim)
            border = navy[-6*93:].reshape(6, 93, dim)
            np.testing.assert_array_equal(navy[37], lilac[0])
            np.testing.assert_array_equal(body[:, -1], insert[:, 0])
            np.testing.assert_array_equal(stripe[:93], np.vstack((body[-1], insert[-1, 1:])))
            np.testing.assert_array_equal(stripe[-93:], border[0])
            if stream:
                for row in border[3:]:
                    np.testing.assert_array_equal(row, border[2])
        p, j, w = bindings["Navy"]
        self.assertEqual(set(np.unique(j[w > 0.])), {2, 68, 71})
        border = p[-6*93:].reshape(6, 93, 3)
        rim = border[2]
        tip = rim[rim[:, 1].argmin()]
        old = removed["GeminiToonDress_Navy"]
        self.assertLess(abs(tip[1]-old[:, 1].min()), .005)
        self.assertLess(tip[0], -.035)
        # At both lifted ends the facing must stay inside the local cloth
        # surface. A radial offset can cut across the short corner.
        inward = np.cross(np.gradient(rim, axis=0), rim-border[0])
        inward /= np.linalg.norm(inward, axis=1)[:, None]
        depth = np.sum((border[-1]-rim)*inward, axis=1)
        self.assertGreater(depth.min(), .001)
        self.assertGreater(np.ptp(depth), .001)

    def test_toon_skirt_drape_shading(self):
        from PIL import Image

        mats = GEMINI / "Toon/Materials"
        base, navy, lilac = (read_json(mats / (name+".material"))
                             for name in ("WaistHem", "SkirtDrape", "SkirtLilac"))
        self.assertEqual(navy, base | {"resources": navy["resources"]})
        self.assertEqual(lilac, navy | {"valueParameters": lilac["valueParameters"]})
        self.assertGreater(lilac["valueParameters"]["11"][2], navy["valueParameters"]["11"][2])
        for slot, key, mode in (("customTexture0", "Folds", "RGBA"), ("customTexture1", "Reflection", "RGB")):
            path = self.asset_uri(navy["resources"][slot])
            self.assertEqual(path.name, "SkirtDrape_"+key+".png")
            with Image.open(path) as image:
                self.assertEqual((image.size, image.mode), ((512, 256), mode))
                data = np.asarray(image)
            self.assertGreater(data[:216, :, 2].max(), 0)
            np.testing.assert_array_equal(data[230:, :, 2], 0)
        _, _, _, files = self.fit_assets("25X")
        meshes = self.fit_geometry(files["skirtDrape"])
        navy = meshes["GeminiToonSkirtDrape_Navy"]["TEXCOORD_0"]
        lilac = meshes["GeminiToonSkirtDrape_Violet"]["TEXCOORD_0"]
        np.testing.assert_array_equal(navy[38:-6*93].reshape(-1, 75, 2)[:, -1],
                                      lilac[4:].reshape(-1, 19, 2)[:, 0])
        self.assertTrue((navy[-6*93:, 1]*256 >= 229.).all())

    def test_toon_tabard_panels_and_clasps(self):
        old = self.check_panel_replacement("25X", "25Y", "tabard", retired_layers=("waistHem", "skirtDrape"))
        self.assertEqual({name: len(p) for name, p in old.items() if len(p)}, {
            "GeminiToonDress_Ink": 50, "GeminiToonDress_Filigree": 3068, "GeminiToonDress_Prism": 54,
        })
        meshes, bindings = self.check_sewn_layer("25Y", "tabard")
        self.assertEqual(set(bindings), {"Navy", "Ivory", "Violet", "Ink", "Filigree", "Prism"})
        _, _, _, files = self.fit_assets("25X")
        # The left, centre and right pieces have separate edges below the
        # clasps. Every original waist pin must still be bound to the pelvis.
        pins = self.fit_geometry(files["waistHem"])["GeminiToonWaistHem_Navy"]["POSITION"][:61]
        p, j, w = bindings["Navy"]
        attached = np.all(p[:, None] == pins, axis=2)
        self.assertTrue(attached.any(axis=0).all())
        self.assertEqual(np.flatnonzero(attached.sum(axis=0) == 2).tolist(), [18, 42])
        np.testing.assert_array_equal(j[attached.any(axis=1), 0], 2)
        np.testing.assert_array_equal(w[attached.any(axis=1), 0], 1.)
        self.assertEqual(set(np.unique(j[w > 0.])), {2, 68, 71})

        # Trim and inset must follow the same skin everywhere they meet the cloth.
        cloth = ("Navy", "Ivory", "Violet")
        points, joints, weights = (np.vstack([bindings[c][i] for c in cloth]) for i in range(3))
        _, first, ids = np.unique(points, axis=0, return_index=True, return_inverse=True)
        for stream in (joints, weights):
            np.testing.assert_array_equal(stream[first[ids.ravel()]], stream)
        front = meshes["GeminiToonTabard_Navy"]["TEXCOORD_0"][:, 0] < .5
        self.assertLess(abs(p[front, 0]).max(), .095)
        self.assertLess(abs(p[front][p[front, 1].argmin(), 0]), .02)
        self.assertLess(p[~front & (p[:, 0] < 0), 1].min()+.05, p[~front & (p[:, 0] > 0), 1].min())
        stars = bindings["Prism"][0]
        upper = stars[stars[:, 1] > 1.08]
        self.assertLess(upper[:, 0].min(), -.09)
        self.assertGreater(upper[:, 0].max(), .09)
        self.assertLess(abs(upper[:, 0]).max(), .11)
        crystal = stars[(stars[:, 1] < 1.04) & (stars[:, 1] > .94) & (stars[:, 0] > 0)]
        self.assertGreater(np.ptp(crystal[:, 0]), .055)
        self.assertGreater(np.ptp(crystal[:, 1]), .065)

    def test_toon_tabard_fabric_tiles(self):
        from PIL import Image

        mats = GEMINI / "Toon/Materials"
        navy, lilac = (read_json(mats / (name+".material")) for name in ("Tabard", "TabardLilac"))
        self.assertEqual(navy["resources"], lilac["resources"])
        self.assertEqual(self.asset_uri(navy["definition"]).name, "IndigoFabric.materialdef")
        self.assertGreater(lilac["valueParameters"]["11"][2], navy["valueParameters"]["11"][2])
        for slot, key, mode in (("customTexture0", "Folds", "RGBA"), ("customTexture1", "Reflection", "RGB")):
            path = self.asset_uri(navy["resources"][slot])
            self.assertEqual(path.name, "Tabard_"+key+".png")
            with Image.open(path) as image:
                self.assertEqual((image.size, image.mode), ((512, 384), mode))
                data = np.asarray(image)
            for tile in np.hsplit(data, 2):
                self.assertGreater(np.ptp(tile[:328, :, 2]), 0)
            np.testing.assert_array_equal(data[348:, :256, 2], 0)
        _, _, _, files = self.fit_assets("25Y")
        meshes = self.fit_geometry(files["tabard"])
        for color in ("Navy", "Violet"):
            mesh = meshes["GeminiToonTabard_"+color]
            tile = np.floor(2*mesh["TEXCOORD_0"][:, 0])
            self.assertEqual(set(tile), {0., 1.})
            self.assertFalse(np.ptp(tile[mesh["indices"].reshape(-1, 3)], axis=1).any())

    def test_embedded_resources(self):
        signatures = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}
        for doc, data in [(self.doc, self.data), read_glb(GEMINI / "Studio.glb")]:
            self.assertEqual(doc["buffers"], [{"byteLength": len(data)}])
            for image in doc["images"]:
                self.assertNotIn("uri", image)
                view = doc["bufferViews"][image["bufferView"]]
                start = view["byteOffset"]
                end = start + view["byteLength"]
                self.assertLessEqual(end, len(data))
                self.assertTrue(data.startswith(signatures[image["mimeType"]], start, end))
                # The OpenPBR head & body skin instances read these exact maps from disk.
                if image.get("name") in {"HeadSkin_Albedo.jpg", "HeadSkin_Normal.png", "BodySkin_Albedo.jpg", "BodySkin_Normal.png"}:
                    self.assertTrue(data[start:end] == (GEMINI / "Textures" / image["name"]).read_bytes(),
                                    image["name"])

    def test_skin(self):
        source, = self.rig["sources"]
        self.assertEqual(source["sourceId"], "main")
        skin_path = (self.scene_path.parent / source["skinBinary"]).resolve(strict=True)
        self.assertEqual(skin_path, GEMINI / self.character["skinBinaryFile"])
        binary = skin_path.read_bytes()
        bones = self.skeleton["bones"]
        self.assertEqual(self.skeleton["boneCount"], len(bones))
        self.assertEqual(len(set(self.names)), len(bones))
        self.assertEqual(self.names, [b["name"] for b in bones])
        parents = {c: i for i, b in enumerate(self.bones) for c in b.get("children", [])}
        world = []
        for i, bone in enumerate(bones):
            parent = parents.get(self.skin["joints"][i], -1)
            self.assertEqual((bone["index"], bone["parent"]), (i, parent))
            matrix = np.eye(4)
            matrix[:3, 3] = self.rest[i]
            np.testing.assert_allclose(matrix.ravel(), bone["restLocalMatrix"], atol=1e-8)
            world.append(matrix if parent < 0 else world[parent] @ matrix)
        inverse = self.array(self.skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        np.testing.assert_allclose(inverse @ world, np.broadcast_to(np.eye(4), inverse.shape), atol=2e-7)
        self.assertEqual(self.skeleton["inverseBindMatrices"], {"byteOffset": 0, "byteLength": inverse.nbytes})
        self.assertEqual(binary[:inverse.nbytes], inverse.tobytes())
        self.assertCountEqual(self.meshes, [m["meshName"] for m in source["meshes"]])
        self.assertCountEqual([node["mesh"] for node in self.doc["nodes"] if node.get("skin") == 0],
                              range(len(self.meshes)))
        offset = inverse.nbytes
        for entry in source["meshes"]:
            name = entry["meshName"]
            attrs = self.meshes[name]["attributes"]
            joints = self.array(attrs["JOINTS_0"])
            weights = self.array(attrs["WEIGHTS_0"])
            positions = self.array(attrs["POSITION"])
            self.assertEqual(len(positions), entry["vertexCount"], name)
            self.assertTrue(np.isfinite(positions).all(), name)
            self.assertLess(self.array(self.meshes[name]["indices"]).max(), len(positions), name)
            self.assertEqual(joints.shape, weights.shape)
            self.assertEqual(joints.shape, (entry["vertexCount"], 4))
            self.assertLess(joints.max(), len(bones))
            self.assertTrue((weights >= 0).all(), name)
            np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-7, err_msg=name)
            for key, array in [("joints", joints), ("weights", weights)]:
                self.assertEqual(entry[key + "ByteOffset"], offset, name)
                self.assertEqual(entry[key + "ByteLength"], array.nbytes, name)
                self.assertTrue(binary[offset:offset + array.nbytes] == array.tobytes(), f"{name} {key}")
                offset += array.nbytes
        self.assertEqual(offset, len(binary))

    def test_head_boundaries(self):
        head = self.meshes["Gemini_Head"]
        attrs = head["attributes"]
        positions = self.array(attrs["POSITION"])
        # Weld splits from UV charts and tangent parity in bind space.
        _, first, weld = np.unique(positions.round(6), axis=0, return_index=True, return_inverse=True)
        triangles = weld.ravel()[self.array(head["indices"]).reshape(-1, 3)]
        pairs = np.stack((triangles, np.roll(triangles, 1, axis=1)), axis=-1).reshape(-1, 2)
        edges, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
        self.assertLessEqual(counts.max(), 2)
        vertices, local, degree = np.unique(edges[counts == 1], return_inverse=True, return_counts=True)
        self.assertTrue((degree == 2).all())
        # Only the two eye openings and the join to the body should be open.
        a, b = local.reshape(-1, 2).T
        graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(vertices), len(vertices)))
        self.assertEqual(connected_components(graph, directed=False, return_labels=False), 3)
        boundary = first[vertices]
        neck = boundary[positions[boundary, 1] < 1.5]
        body = self.meshes["Gemini_Body"]["attributes"]
        distance, matching = cKDTree(self.array(body["POSITION"])).query(positions[neck])
        self.assertLess(distance.max(), 1e-6)
        for attribute in ("NORMAL", "JOINTS_0", "WEIGHTS_0"):
            np.testing.assert_allclose(self.array(attrs[attribute])[neck], self.array(body[attribute])[matching],
                                       rtol=0, atol=1e-6, err_msg=attribute)
        # Gemini_Face_UV7 canthi and lid heights after fitting to the body, in metres.
        eyes = positions[boundary[positions[boundary, 1] >= 1.5]]
        for side in (-1, 1):
            lid = eyes[eyes[:, 0] * side > 0] * [side, 1, 1]
            np.testing.assert_allclose(lid.min(axis=0)[:2], [0.02769, 1.56912], atol=0.0005)
            np.testing.assert_allclose(lid.max(axis=0)[:2], [0.06589, 1.59567], atol=0.0005)

    def animation(self):
        anim, = self.doc["animations"]
        self.assertEqual(anim["name"], self.info["name"])
        frame_count = self.info["frameCount"]
        expected = np.arange(frame_count) / self.info["sampleRateHz"]
        self.assertAlmostEqual(expected[-1], self.info["durationSeconds"])
        tracks = {}
        for channel in anim["channels"]:
            sampler = anim["samplers"][channel["sampler"]]
            np.testing.assert_allclose(self.array(sampler["input"])[:, 0], expected, atol=1e-7)
            target = channel["target"]
            joint = self.skin["joints"].index(target["node"])
            key = (joint, target["path"])
            self.assertNotIn(key, tracks)
            self.assertEqual(sampler["interpolation"], "LINEAR")
            values = self.array(sampler["output"])
            self.assertTrue(np.isfinite(values).all())
            np.testing.assert_allclose(values[0], values[-1], atol=1e-6, err_msg=self.names[joint])
            if target["path"] == "rotation":
                np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1, atol=1e-6)
                self.assertTrue((np.sum(values[:-1] * values[1:], axis=1) > 0).all())
            tracks[key] = values
        return tracks

    def test_native_clip_matches_glb(self):
        tracks = self.animation()
        data = self.clip.read_bytes()
        header = struct.unpack_from("<4s4I3f8I", data)
        magic, version, flags, frames, count, duration, fps, _ = header[:8]
        name_size, desc, names, rot, pos, end, _, _ = header[8:]
        self.assertEqual((magic, version, flags), (b"MCAN", 1, 9))  # loop, rest-relative
        self.assertEqual((frames, fps), (self.info["frameCount"], self.info["sampleRateHz"]))
        self.assertAlmostEqual(duration, self.info["durationSeconds"], places=6)
        self.assertEqual((desc, names, rot, end), (64, 64 + 32 * count, names + name_size, len(data)))
        seen = set()
        for i in range(count):
            start, length, mask, r, t, _, _, _ = struct.unpack_from("<8I", data, desc + 32 * i)
            name = data[names + start:names + start + length].decode()
            joint = self.names.index(name)
            self.assertNotIn(joint, seen, name)
            seen.add(joint)
            self.assertIn(mask, (65, 67, 77))  # static / sampled rotations, COM translation
            n = frames if mask & 2 else 1
            q = np.frombuffer(data, "<f4", n * 4, rot + 16 * r).reshape(n, 4)
            if mask & 4:
                delta = np.frombuffer(data, "<f4", frames * 3, pos + 12 * t).reshape(frames, 3)
                np.testing.assert_allclose(self.rest[joint] + delta, tracks[joint, "translation"], atol=1e-7)
                np.testing.assert_array_equal(q[0], [0, 0, 0, 1])
            else:
                np.testing.assert_allclose(np.broadcast_to(q, (frames, 4)), tracks[joint, "rotation"],
                                           atol=1e-7, err_msg=name)
        self.assertEqual(count, len(tracks))
        self.assertEqual(seen, {i for i, _ in tracks})

    def test_walk_contacts(self):
        attrs = self.meshes["Gemini_Onyx"]["attributes"]
        self.assertTrue((self.array(attrs["WEIGHTS_0"])[:, 0] == 1).all())
        self.check_walk_contacts(self.array(attrs["POSITION"]), self.array(attrs["JOINTS_0"])[:, 0])

    def walk_skin_matrices(self):
        # Reconstruct world transforms from the exported keys, including three
        # subframes per interval. The duplicate last key is excluded on playback.
        tracks = self.animation()
        count = 4 * (self.info["frameCount"] - 1)
        samples = np.arange(count) / 4
        world = np.tile(np.eye(4), (count, len(self.bones), 1, 1))
        world[:, :, :3, 3] = self.rest
        k = samples.astype(int)
        for (joint, path), keys in tracks.items():
            if path == "rotation":
                interpolate = Slerp(np.arange(len(keys)), Rotation.from_quat(keys))
                world[:, joint, :3, :3] = interpolate(samples).as_matrix()
            else:
                world[:, joint, :3, 3] = keys[k] + (keys[k + 1] - keys[k]) * (samples - k)[:, None]
        for i, bone in enumerate(self.skeleton["bones"]):
            if bone["parent"] >= 0:
                world[:, i] = world[:, bone["parent"]] @ world[:, i]

        ibm = self.array(self.skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        return world @ ibm

    def toon_main_geometry(self, names):
        path, _, rig, paths = self.toon_assets()
        main = read_glb(paths["main"])
        source, = (s for s in rig["sources"] if s["sourceId"] == "main")
        binary = (path.parent / source["skinBinary"]).read_bytes()
        for name in names:
            prim = next(m["primitives"][0] for m in main[0]["meshes"] if m["name"] == name)
            xyz = self.array(prim["attributes"]["POSITION"], main)
            entry = next(m for m in source["meshes"] if m["meshName"] == name)
            _, joints, weights = self.read_toon_skin(binary, entry["jointsByteOffset"], entry, len(xyz))
            yield xyz, self.array(prim["indices"], main).reshape(-1, 3), joints, weights

    def test_toon_stocking_follows_skin(self):
        body, stocking = self.toon_main_geometry(("Gemini_Body", "Gemini_Pearl"))
        skin, surface, joints, weights = body
        sheer, fabric, bones, influences = stocking
        # Both shells use the same triangulation around the knee. Independent
        # simplification separated the weights enough for skin to break through.
        distance, ids = cKDTree(skin).query(sheer)
        np.testing.assert_allclose(distance, .00105, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(bones, joints[ids])
        np.testing.assert_array_equal(influences, weights[ids])
        _, weld = np.unique(skin, axis=0, return_inverse=True)
        faces = {tuple(row) for row in np.sort(weld.ravel()[surface], axis=1)}
        for row in np.sort(weld.ravel()[ids[fabric]], axis=1):
            self.assertIn(tuple(row), faces)

    def test_toon_stockings_clear_garters_and_skirt_on_walk(self):
        # The stocking bends with the knee while the clasp stays on the
        # thigh. The pleats and lining must also clear it during a high step.
        flounces = [self.names.index(name) for name in ("Flounce.l", "Flounce.r")]

        def triangles(name, mesh):
            p, faces, j, w = mesh
            y = p[faces, 1]
            if name == "Gemini_Pearl":
                faces = faces[y.max(axis=1) > .49]
            else:
                # Separate the two bands and the lower skirt from the bodice,
                # sleeves and shoe details using the same materials.
                band = (p[:, 1] > .56) & (p[:, 1] < .65) & (abs(p[:, 2]) < .12)
                skirt = ((w > 0) & np.isin(j, flounces)).any(axis=1)
                hem = skirt[faces].any(axis=1) & (y.min(axis=1) < .82)
                faces = faces[band[faces].all(axis=1) | hem]
            ids, local = np.unique(faces, return_inverse=True)
            self.assertLess(p[ids, 0].min(), 0)
            self.assertGreater(p[ids, 0].max(), 0)
            points = np.column_stack((p[ids], np.ones(len(ids))))

            def sample(frame):
                xyz = np.einsum("ni,nijk,nk->nj", w[ids], frame[j[ids], :3], points)
                return xyz[local.reshape(-1, 3)]

            return sample

        names = ("Gemini_Pearl", "Gemini_Velour", "Gemini_Lace", "Gemini_Gilt", "Gemini_Iolite",
                 "Gemini_Lilac", "Gemini_CorsetInset", "Gemini_IrisSilk", "Gemini_Satin")
        stocking, *layers = [triangles(name, mesh) for name, mesh in zip(names, self.toon_main_geometry(names))]
        for i, frame in enumerate(self.walk_skin_matrices()[::4]):
            trim = np.vstack([sample(frame) for sample in layers])
            self.assertFalse(triangles_intersect(stocking(frame), trim), f"Stocking contact at walk frame {i}")

    def test_toon_boot_seams_and_walk_contacts(self):
        boots, soles = self.toon_main_geometry(("Gemini_Boot", "Gemini_Onyx"))
        p, j, w = (np.vstack((boots[i], soles[i])) for i in (0, 2, 3))
        # Weld only if both position and skin agree. The only free edges of
        # the assembled shoe should be the openings above the ankle.
        points, weld = np.unique(np.column_stack((p, j, w)), axis=0, return_inverse=True)
        f = weld.ravel()[np.vstack((boots[1], soles[1] + len(boots[0])))]
        edges = np.column_stack((f.ravel(), np.roll(f, -1, axis=1).ravel()))
        edge, degree = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertLessEqual(degree.max(), 2)
        openings = points[edge[degree == 1]]
        self.assertTrue((openings[:, :, 1] > .19).all())
        for sign in (-1, 1):
            self.assertTrue((openings[:, :, 0] * sign > 0).any())
            foot = p[p[:, 0] * sign > 0]
            arch = foot[(foot[:, 2] > .015) & (foot[:, 2] < .040)]
            self.assertGreater(arch[:, 1].min(), .018)
        support = p[:, 1] < .047
        self.assertTrue((w[support, 0] == 1).all())
        self.check_walk_contacts(p[support], j[support, 0])

    def test_toon_tail_clears_train_on_walk(self):
        def skinned(mesh):
            xyz, faces, joints, weights = mesh
            p = np.column_stack((xyz, np.ones(len(xyz))))

            def deform(frame):
                return np.einsum("ni,nijk,nk->nj", weights, frame[joints, :3], p)

            return deform, faces

        plume, skirt = self.toon_main_geometry(("Gemini_Tail", "Gemini_Train"))
        tail, _ = skinned(plume)
        train, faces = skinned(skirt)
        # Sample the cloth and the full plume at each of the clip's native keys.
        # This guards against pushing the tail through a panel in the bind pose
        # or leaving too little clearance for the two different chains of bones.
        for i, frame in enumerate(self.walk_skin_matrices()[::4]):
            p = train(frame)
            a, b, c = p[faces].transpose(1, 0, 2)
            samples = np.vstack((p, (a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3))
            distance, _ = cKDTree(samples).query(tail(frame), distance_upper_bound=0.003)
            self.assertFalse(np.isfinite(distance).any(), f"Tail near train at walk frame {i}")

    def check_walk_contacts(self, positions, joints):
        transforms = self.walk_skin_matrices()
        count = len(transforms)
        heights = []
        for side in "LR":
            joint = self.names.index(f"NPC {side} Foot [{side}ft ]")
            sole = positions[joints == joint]
            foot = transforms[:, joint]
            deformed = sole @ foot[:, :3, :3].transpose(0, 2, 1) + foot[:, None, :3, 3]
            y = deformed[:, :, 1].min(axis=1)
            heights.append(y)
            self.assertGreater(y.max(), 0.045)
            # During stance one point rolls from heel to toe. Add treadmill
            # travel back and check the horizontal contact stays planted.
            phase = (np.arange(count) / count + (0.5 if side == "R" else 0)) % 1
            support = phase <= 0.60
            self.assertLess(abs(y[support]).max(), 0.001)
            self.assertLess(np.ptp(foot[support, 0, 3]), 0.001)
            bottom = np.flatnonzero(sole[:, 1] == 0)
            pivot = bottom[deformed[:, bottom, 1].argmin(axis=1)]
            drift = deformed[np.arange(count), pivot, 2] - sole[pivot, 2] + phase * self.info["strideMeters"]
            self.assertLess(np.ptp(drift[support]), 0.001)
        self.assertLess(abs(np.min(heights, axis=0)).max(), 0.001)
        self.assertTrue(np.allclose(heights[0], np.roll(heights[1], count // 2), atol=0.001))

    def test_groom_bindings(self):
        layers = self.scene["world"]["grooms"]
        self.assertEqual(len(layers), 4)
        self.assertEqual(
            {layer["name"] for layer in layers},
            {"Gemini Waves", "Gemini Fringe", "Gemini Eyebrows", "Gemini Eyelashes"},
        )
        for layer in layers:
            self.assertTrue(layer["visible"])
            mesh_idx = self.doc["nodes"][layer["attachedRenderNode"]]["mesh"]
            host_name = self.doc["meshes"][mesh_idx]["name"]
            self.assertEqual(host_name, "Gemini_Head")
            host = self.meshes[host_name]
            points = self.array(host["attributes"]["POSITION"])
            triangles = self.array(host["indices"]).reshape(-1, 3)
            path = (self.scene_path.parent / layer["assetPath"]).resolve(strict=True)
            self.assertEqual(path.parent, GEMINI / "Groom")
            desc = read_json(path)
            self.assertEqual((path.parent / desc["materialRoot"]).resolve(), ASSET)
            for uri in desc["materials"]:
                self.asset_uri(read_json(self.asset_uri(uri))["definition"])

            binary = path.parent / desc["binaryData"]
            records, pts = groom.read_mgrm_base(binary)
            data = binary.read_bytes()
            _, version, strands, count, guides, guide_pts, flags = struct.unpack_from("<7I", data)
            self.assertEqual(version, groom.MGRM_V2)
            self.assertEqual(flags, groom.FLAG_HAS_SCALP | (groom.FLAG_HAS_GUIDES if guides else 0))
            self.assertEqual(bool(guides), binary.name == "Gemini.mgrm")
            self.assertLess(records["material"].max(), len(desc["materials"]))
            self.assertTrue((pts["r"] > 0).all())
            offset = 48 + records.nbytes + pts.nbytes

            def take(dtype, size):
                nonlocal offset
                items = np.frombuffer(data, dtype, size, offset)
                offset += items.nbytes
                return items

            curves = [(records, pts)]
            if guides:
                curves.append((take(groom.GUIDE_REC_DTYPE, guides), take(groom.POINT_DTYPE, guide_pts)))
                links = take(groom.GUIDE_BIND_DTYPE, strands)
                self.assertLess(max(links[key].max() for key in ("g0", "g1", "g2")), guides)
                np.testing.assert_allclose(links["w0"] + links["w1"] + links["w2"], 1, atol=1e-6)
            for curveset, vertices in curves:
                self.assertTrue(np.isfinite(vertices.view("<f4")).all())
                self.assertGreaterEqual(curveset["pointCount"].min(), 2)
                np.testing.assert_array_equal(curveset["pointOffset"] + curveset["pointCount"],
                                              np.cumsum(curveset["pointCount"]))
                self.assertEqual(curveset["pointCount"].sum(), len(vertices))
                roots = vertices[curveset["pointOffset"]].view("<f4").reshape(-1, 4)[:, :3]
                anchors = take(groom.SCALP_BIND_DTYPE, len(curveset))
                a, b, c = points[triangles[anchors["tri"]]].transpose(1, 0, 2)
                projected = a + anchors["u"][:, None] * (b - a) + anchors["v"][:, None] * (c - a)
                np.testing.assert_allclose(projected, np.column_stack([anchors[k] for k in ("px", "py", "pz")]),
                                           atol=1e-6)
                self.assertLess(np.linalg.norm(roots - projected, axis=1).max(), 0.0005)
            self.assertEqual(offset, len(data))


if __name__ == "__main__":
    unittest.main()
