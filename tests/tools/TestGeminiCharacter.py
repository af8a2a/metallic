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
        face = read_glb(paths["toonFace"])
        meshes = {m["name"]: m["primitives"][0] for m in face[0]["meshes"]}
        bindings = next(s for s in rig["sources"] if s["sourceId"] == "toonFace")
        original, = self.rig["sources"]
        self.assertEqual((path.parent / bindings["skinBinary"]).resolve(),
                         (self.scene_path.parent / original["skinBinary"]).resolve())
        slices = {m["meshName"]: m for m in original["meshes"]}
        self.assertCountEqual(meshes, ["GeminiToon_Head", "GeminiToon_Liner", "GeminiToon_Lacrimal"])
        self.assertCountEqual(meshes, [m["meshName"] for m in bindings["meshes"]])
        for entry in bindings["meshes"]:
            name = entry["meshName"]
            source = name.replace("GeminiToon_", "Gemini_")
            self.assertEqual(entry, dict(slices[source], meshName=name))
            attrs = meshes[name]["attributes"]
            self.assertEqual(len(self.array(attrs["POSITION"], face)), entry["vertexCount"])
            np.testing.assert_array_equal(self.array(meshes[name]["indices"], face),
                                          self.array(self.meshes[source]["indices"]), err_msg=name)
        # Reusing the original skin slices requires matching vertex order, including the neck seam.
        head = self.meshes["Gemini_Head"]["attributes"]
        toon = meshes["GeminiToon_Head"]["attributes"]
        np.testing.assert_array_equal(self.array(toon["TEXCOORD_0"], face), self.array(head["TEXCOORD_0"]))
        body = self.array(self.meshes["Gemini_Body"]["attributes"]["POSITION"])
        distance, matching = cKDTree(body).query(self.array(head["POSITION"]))
        neck = distance < 1e-6
        self.assertEqual(int(neck.sum()), 104)
        base = self.toon_base(paths["main"])
        for key in ("POSITION", "NORMAL"):
            fitted = self.array(self.meshes["Gemini_Body"]["attributes"][key], base)
            np.testing.assert_array_equal(self.array(toon[key], face)[neck], fitted[matching[neck]])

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
        face = read_glb(paths["toonFace"])
        meshes = {m["name"]: m["primitives"][0] for m in face[0]["meshes"]}
        head = self.array(meshes["GeminiToon_Head"]["attributes"]["POSITION"], face)
        wall = self.array(meshes["GeminiToon_Lacrimal"]["attributes"]["POSITION"], face)
        # The first lacrimal ring meets the skin. The skin subdivides each
        # edge once, so matching only the endpoints can leave a visible slit.
        ring = wall.reshape(2, 6, 65, 3)[:, 0]
        midpoints = (ring[:, 1:] + ring[:, :-1]) * 0.5
        seam = np.concatenate((ring, midpoints), axis=1).reshape(-1, 3)
        distances, _ = cKDTree(head).query(seam)
        self.assertLess(distances.max(), 1e-6)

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
        hair = read_glb(paths["toonHair"])
        meshes = {m["name"]: m["primitives"][0] for m in hair[0]["meshes"]}
        for name in ("Gemini_ToonEars", "Gemini_ToonEarFluff"):
            primitive = meshes[name]
            positions = self.array(primitive["attributes"]["POSITION"], hair)
            faces = self.array(primitive["indices"], hair).reshape(-1, 3)
            # UV seams duplicate vertices. After welding by exact position, each
            # edge of the shell or a tuft must meet one oppositely wound edge.
            _, weld = np.unique(positions, axis=0, return_inverse=True)
            vertices = weld.reshape(-1)[faces]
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
        local = faces[bang_tiles[faces[:, 0]] == 14]
        links = coo_matrix((np.ones(local.size), (local.ravel(), np.roll(local, 1, axis=1).ravel())),
                           shape=(len(bang_uv), len(bang_uv)))
        _, labels = connected_components(links, directed=False)
        groups = np.unique(labels[local])
        self.assertEqual(len(groups), 6)
        spans = sorted((bang_uv[labels == group, 0].min(), bang_uv[labels == group, 0].max())
                       for group in groups)
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertGreaterEqual((start - end) * width_per_tile, 2)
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
        hair = read_glb(paths["toonHair"])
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
            # Tight turns can fold over locally even with unchanged indices.
            self.assertTrue((np.sum(geometric * shaded, axis=1) > 0).all(), name)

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
        _, _, rig, paths = self.toon_assets()
        view, buffers = self.toon_base(paths["main"])
        expected_view, trim = BuildGeminiToonBase.build_outfit(buffers[0], buffers[1])
        self.assertEqual(view, expected_view)
        self.assertEqual(buffers[2], trim)
        self.assertEqual(view["meshes"], self.doc["meshes"])
        main, = (s for s in rig["sources"] if s["sourceId"] == "main")
        self.assertEqual(main, self.rig["sources"][0])

        # Every original vertex (including the blended collar) must keep its skin binding.
        # Check original triangle ranges independently of the builder's vertex selection.
        # Preserve the main star and its setting between the necklace and pendant.
        omitted = {
            "Gemini_Gilt": ((19622, 19926), (22600, 22904), (27464, 33176), (33496, 35392)),
            "Gemini_Ivory": ((2032, 2128), (3100, 4736)),
            "Gemini_Iolite": ((256, 288),),
        }
        head = self.names.index("NPC Head [Head]")
        parts = ("Velour", "Gilt", "Ivory", "Iolite", "Satin", "IrisSilk")
        clothing = {"Gemini_" + part for part in parts}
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
        base = self.toon_base(paths["main"])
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
        _, _, _, paths = self.toon_assets()
        base = self.toon_base(paths["main"])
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
            self.assertEqual(entry["vertexCount"], count, name)
            for key, dtype in (("joints", "<u2"), ("weights", "<f4")):
                self.assertEqual(entry[key + "ByteOffset"], offset, name)
                values = np.frombuffer(binary, dtype, count * 4, offset).reshape(count, 4)
                self.assertEqual(entry[key + "ByteLength"], values.nbytes, name)
                if key == "joints":
                    self.assertLess(values.max(), len(self.bones), name)
                else:
                    self.assertTrue((values >= 0).all(), name)
                    np.testing.assert_allclose(values.sum(axis=1), 1, atol=2e-7, err_msg=name)
                offset += values.nbytes
        self.assertEqual(offset, len(binary))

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
        attrs = self.meshes["Gemini_Onyx"]["attributes"]
        self.assertTrue((self.array(attrs["WEIGHTS_0"])[:, 0] == 1).all())
        positions = self.array(attrs["POSITION"])
        joints = self.array(attrs["JOINTS_0"])[:, 0]
        heights = []
        for side in "LR":
            joint = self.names.index(f"NPC {side} Foot [{side}ft ]")
            sole = positions[joints == joint]
            foot = world[:, joint] @ ibm[joint]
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
