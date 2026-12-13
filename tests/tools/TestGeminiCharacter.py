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

    def array(self, index):
        # Gemini writes one tightly packed accessor per view.
        acc = self.doc["accessors"][index]
        view = self.doc["bufferViews"][acc["bufferView"]]
        dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[acc["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
        result = np.frombuffer(self.data, dtype, width * acc["count"], view["byteOffset"])
        self.assertEqual(view["byteLength"], result.nbytes)
        return result.reshape(-1, width)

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
