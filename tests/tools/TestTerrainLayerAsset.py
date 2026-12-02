"""Regression checks for Houdini terrain layer assets and weight alignment."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import Imath
    import numpy as np
    import OpenEXR
    from PIL import Image
except ModuleNotFoundError as error:
    if error.name not in {"Imath", "numpy", "OpenEXR", "PIL"}:
        raise
    print("Terrain layer tests require Tools/requirements-terrain.txt", file=sys.stderr)
    sys.exit(77)

TOOLS = Path(__file__).resolve().parents[2] / "Tools"
sys.path.insert(0, str(TOOLS))
from BuildTerrainLayerTextures import build_layer_material
from BuildTerrainMesh import TerrainBuildError
from BuildTerrainRegionMaterials import build_region_materials
from BuildTerrainRegions import build_regions
from BuildTerrainVSMMaterial import build_sample_material
from BuildTerrainVSMSample import build_sample
from ExportTerrainMultilayerExample import export_example
from ImportTerrainLayers import import_terrain_layers
from Perf.TerrainLayerReference import load_terrain_layer_reference
from TerrainLayerAsset import load_terrain_layer_asset, read_layer_weights


class TerrainLayerAssetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "mountain.layers.json"
        self.weight_map = self.root / "weights.exr"
        textures = self.root / "textures"
        textures.mkdir()
        Image.new("RGB", (1, 1), (120, 150, 50)).save(textures / "color.png")
        Image.new("RGB", (1, 1), (128, 128, 255)).save(textures / "normal.png")
        Image.new("L", (1, 1), 168).save(textures / "roughness.png")
        texture_paths = {
            "baseColor": "textures/color.png",
            "normal": "textures/normal.png",
            "roughness": "textures/roughness.png",
        }
        self.document = {
            "type": "Metallic.TerrainLayers",
            "version": 1,
            "weightMap": "weights.exr",
            "defaultLayer": "bedrock",
            "layers": [
                {"name": "grass", "channel": "B", "worldTileSize": [3, 5], **texture_paths},
                {"name": "bedrock", "channel": "A", "worldTileSize": 8, **texture_paths},
                {"name": "sand", "channel": "R", "worldTileSize": 6, **texture_paths},
            ],
        }
        self.terrain = {"sourceDataWindow": [-3, 7, -2, 8], "flipZ": False}
        self.planes = {
            "R": [0.125, 0.25, 0, 0],
            "G": [1, 1, 1, 1],
            "B": [0.375, 0.5, 0, 0.5],
            "A": [0.5, 0.25, 0, 0],
        }
        self.write_exr(self.planes)

    def write_exr(self, planes, data_window=None, path=None):
        min_x, min_y, max_x, max_y = data_window or self.terrain["sourceDataWindow"]
        header = OpenEXR.Header(max_x - min_x + 1, max_y - min_y + 1)
        header["dataWindow"] = Imath.Box2i(Imath.V2i(min_x, min_y), Imath.V2i(max_x, max_y))
        header["displayWindow"] = header["dataWindow"]
        header["channels"] = {
            name: Imath.Channel(Imath.PixelType(Imath.PixelType.HALF if name == "A" else Imath.PixelType.FLOAT))
            for name in planes
        }
        image = OpenEXR.OutputFile(str(path or self.weight_map), header)
        try:
            image.writePixels({
                name: np.array(values, dtype=np.float16 if name == "A" else np.float32).tobytes()
                for name, values in planes.items()
            })
        finally:
            image.close()

    def load(self, document=None):
        self.path.write_text(json.dumps(document if document is not None else self.document), encoding="utf-8")
        return load_terrain_layer_asset(self.path)

    def build_four_layer_sample(self):
        height_path = self.root / "height.exr"
        terrain_path = self.root / "terrain.gltf"
        output = self.root / "baked" / "terrain.gltf"
        self.write_exr({"Y": [0, 1, 2, 3]}, path=height_path)
        self.planes["G"] = [1, 1, 0, 1]
        self.write_exr(self.planes)
        template = self.document["layers"][0]
        clay_texture = output.parent / "source" / "clay_color.png"
        clay_texture.parent.mkdir(parents=True)
        Image.new("RGB", (1, 1), (70, 110, 155)).save(clay_texture)
        self.document["layers"].append({**template, "name": "clay", "channel": "G",
                                        "baseColor": clay_texture.relative_to(self.root).as_posix()})
        self.load()
        bake = subprocess.run([
            sys.executable, "-B", str(TOOLS / "BuildTerrainMesh.py"), str(height_path),
            "--output", str(terrain_path), "--horizontal-size", "30", "--flip-z",
        ], capture_output=True, text=True)
        self.assertEqual(0, bake.returncode, bake.stdout + bake.stderr)
        lighting = self.root / "lighting.json"
        lighting.write_text(json.dumps({"world": {"environment": {"path": "environment.hdr"}}}), encoding="utf-8")
        build_sample(terrain_path, lighting,
                     TOOLS.parent / "Pipelines/Samples/gpu_driven_terrain_vsm.metallic_graph.json", output,
                     terrain_material="multilayer")
        build_sample_material(output, layer_asset=self.path)
        return terrain_path, output, clay_texture

    def make_dual_map_dcc_source(self):
        second = self.root / "weights_second.exr"
        first_planes = {channel: [0.125, 0.125, 0, 0.5] for channel in "RGBA"}
        second_planes = {
            "R": [0.25, 0, 0, 0.125], "G": [0.125, 0.5, 0, 0.125],
            "B": [0.375, 0, 0, 0.125], "A": [0.25, 0.5, 0, 0.125],
        }
        self.write_exr(first_planes)
        self.write_exr(second_planes, path=second)
        texture_paths = self.document["layers"][0]
        textures = {role: {"path": texture_paths[role], "colorSpace": space} for role, space in
                    (("baseColor", "sRGB"), ("normal", "Linear"), ("roughness", "Linear"))}
        source = {
            "type": "AncientRiftValley.DCCSource", "version": 1,
            "normalConvention": "OpenGL tangent-space +Y",
            "coordinateSystem": {"unit": "meter", "up": "+Y", "worldBoundsXZ": [-15, -15, 15, 15],
                                 "heightfieldColumnAxis": "+X", "heightfieldRowAxis": "+Z", "flipZ": False},
            "sampling": {"dataWindowInclusive": self.terrain["sourceDataWindow"]},
            "weightMaps": [{"path": path.name, "channels": "RGBA", "colorSpace": "Linear"}
                           for path in (self.weight_map, second)],
            "defaultLayer": "pad1A",
            "layers": [
                {"name": f"pad{index}{channel}", "weightMap": index, "channel": channel,
                 "worldTileSizeMeters": [3, 5], "textures": textures}
                for index in range(2) for channel in "RGBA"
            ],
        }
        return source, second, second_planes

    def test_scale_paths_and_stable_layer_channel_mapping(self):
        asset = self.load()
        self.assertEqual(self.weight_map.resolve(), asset.weight_map)
        self.assertEqual("bedrock", asset.default_layer)
        self.assertEqual(("grass", "bedrock", "sand"), tuple(layer.name for layer in asset.layers))
        self.assertEqual(("B", "A", "R"), tuple(layer.channel for layer in asset.layers))
        self.assertEqual(((3.0, 5.0), (8.0, 8.0), (6.0, 6.0)), tuple(layer.world_tile_size for layer in asset.layers))
        self.assertEqual(self.root.resolve() / "textures" / "color.png", asset.layers[0].base_color)
        reordered_document = deepcopy(self.document)
        reordered_document["layers"][0]["name"] = "草地"
        reordered_document["layers"].reverse()
        reordered_asset = self.load(reordered_document)
        self.assertEqual(("sand", "bedrock", "草地"), tuple(layer.name for layer in reordered_asset.layers))
        np.testing.assert_array_equal(read_layer_weights(reordered_asset, self.terrain),
                                      read_layer_weights(asset, self.terrain))

    def test_linear_weights_use_alpha_default_and_follow_height_flip_z(self):
        asset = self.load()
        expected = np.array([
            [[0.125, 0, 0.375, 0.5], [0.25, 0, 0.5, 0.25]],
            [[0, 0, 0, 1], [0, 0, 1, 0]],
        ], dtype=np.float32)
        weights = read_layer_weights(asset, self.terrain)
        self.assertEqual(np.float32, weights.dtype)
        np.testing.assert_array_equal(weights, expected)
        self.terrain["flipZ"] = True
        np.testing.assert_array_equal(read_layer_weights(asset, self.terrain), expected[::-1])

    def test_equal_size_exr_with_shifted_data_window_is_rejected(self):
        self.write_exr(self.planes, [-2, 7, -1, 8])
        with self.assertRaisesRegex(TerrainBuildError, "data windows must match"):
            read_layer_weights(self.load(), self.terrain)

    def test_missing_channel_and_out_of_range_weights_are_rejected(self):
        asset = self.load()
        for replacement, message in (
            ({"a": self.planes["A"]}, "missing channel 'A'"),
            ({"A": [1.5, 0, 0, 0]}, "finite and in"),
            ({"A": [float("nan"), 0, 0, 0]}, "finite and in"),
        ):
            with self.subTest(message=message, replacement=replacement):
                planes = dict(self.planes)
                del planes["A"]
                planes.update(replacement)
                self.write_exr(planes)
                with self.assertRaisesRegex(TerrainBuildError, message):
                    read_layer_weights(asset, self.terrain)

    def test_invalid_layer_metadata_is_rejected(self):
        for fields, message in (
            ({"channel": "A"}, "repeats a layer name or RGBA channel"),
            ({"name": "BEDROCK"}, "repeats a layer name or RGBA channel"),
            ({"worldTileSize": [1, 0]}, "positive finite number or a pair"),
            ({"worldTileSize": 10**400}, "positive finite number or a pair"),
            ({"baseColor": "D:/asset/sand.png"}, "must be relative"),
        ):
            with self.subTest(fields=fields):
                document = deepcopy(self.document)
                document["layers"][0].update(fields)
                with self.assertRaisesRegex(TerrainBuildError, message):
                    self.load(document)
        document = {**self.document, "defaultLayer": "Bedrock"}
        with self.assertRaisesRegex(TerrainBuildError, "must exactly name a declared layer"):
            self.load(document)

    def test_import_baked_terrain_writes_linear_weight_texture_and_world_transforms(self):
        height_path = self.root / "height.exr"
        terrain_path = self.root / "terrain.gltf"
        output = self.root / "baked" / "material" / "terrain.layers.json"
        self.write_exr({"Y": [0, 1, 2, 3]}, path=height_path)
        self.load()
        bake = subprocess.run([
            sys.executable, "-B", str(TOOLS / "BuildTerrainMesh.py"), str(height_path),
            "--output", str(terrain_path), "--horizontal-size", "30", "--flip-z",
        ], capture_output=True, text=True)
        self.assertEqual(0, bake.returncode, bake.stdout + bake.stderr)

        import_terrain_layers(terrain_path, self.path, output)
        manifest_bytes = output.read_bytes()
        manifest = json.loads(manifest_bytes)
        self.assertEqual("Metallic.ImportedTerrainLayers", manifest["type"])
        self.assertEqual(self.terrain["sourceDataWindow"], manifest["terrain"]["sourceDataWindow"])
        self.assertEqual([2, 2], manifest["terrain"]["sourceResolution"])
        self.assertTrue(manifest["terrain"]["flipZ"])
        self.assertEqual("bedrock", manifest["defaultLayer"])
        layer = manifest["layers"][0]
        self.assertEqual("grass", layer["name"])
        self.assertEqual([10, 0, -5, 0, 6, -3], layer["uvTransform"])
        for role, name, color_space in (
            ("baseColor", "color.png", "srgb"),
            ("normal", "normal.png", "linear"),
            ("roughness", "roughness.png", "linear"),
        ):
            resource_path = Path(layer[role]["path"])
            self.assertFalse(resource_path.is_absolute())
            self.assertEqual((self.root / "textures" / name).resolve(), (output.parent / resource_path).resolve())
            self.assertEqual(color_space, layer[role]["colorSpace"])

        weight_map = manifest["weightMap"]
        weight_path = output.parent / weight_map["path"]
        self.assertEqual("linear", weight_map["colorSpace"])
        self.assertEqual("RGBA8", weight_map["format"])
        with Image.open(weight_path) as image:
            self.assertEqual("RGBA", image.mode)
            self.assertEqual((4, 4), image.size)
            self.assertFalse({"srgb", "gamma", "icc_profile", "chromaticity"} & image.info.keys())
            rgba = np.asarray(image)
        np.testing.assert_array_equal(rgba.sum(axis=-1), np.full((4, 4), 255))
        sx, _, ox, _, sz, oz = weight_map["uvTransform"]
        for edge, expected in ((0, [0, 0, 0, 1]), (1, [0.25, 0, 0.5, 0.25])):
            sample_x = (sx * edge + ox) * rgba.shape[1] - 0.5
            sample_z = (sz * edge + oz) * rgba.shape[0] - 0.5
            self.assertEqual((edge, edge), (sample_x, sample_z))
            np.testing.assert_allclose(rgba[int(sample_z), int(sample_x)] / 255, expected, atol=1 / 255, rtol=0)

        png_bytes = weight_path.read_bytes()
        import_terrain_layers(terrain_path, self.path, output)
        self.assertEqual(manifest_bytes, output.read_bytes())
        self.assertEqual(png_bytes, weight_path.read_bytes())

    def test_legacy_weight_map_preserves_the_rock_and_grass_entry(self):
        self.write_exr({"R": [0, 0.25, 0.5, 1]})
        terrain = {**self.terrain, "horizontalSize": 30, "flipZ": True}
        _, metadata = build_layer_material(self.root / "legacy.gltf", self.weight_map, terrain)
        self.assertEqual(("R", "1-R"), (metadata["rockWeight"], metadata["grassWeight"]))
        with Image.open(self.root / "legacy_weight.png") as image:
            self.assertEqual("L", image.mode)
            np.testing.assert_array_equal(np.asarray(image), [
                [128, 255, 255, 128], [0, 64, 64, 0], [0, 64, 64, 0], [128, 255, 255, 128],
            ])
        material = json.loads((self.root / "legacy.material").read_text(encoding="utf-8"))
        weight_map = material["resources"]["occlusionTexture"]
        self.assertEqual("asset://legacy_weight.png", weight_map["uri"])
        self.assertEqual([0.25, 0, 0.125, 0, 0.25, 0.125], weight_map["transform"])

    def test_dual_weights_share_normalization_and_reimport_independently_of_geometry(self):
        source, second, second_planes = self.make_dual_map_dcc_source()
        asset = self.load(source)
        terrain = {**self.terrain, "horizontalSize": 30}
        weights = read_layer_weights(asset, terrain)
        self.assertEqual((2, 2, 8), weights.shape)
        np.testing.assert_allclose(weights[0, 0], np.array([0.125] * 4 + [0.25, 0.125, 0.375, 0.25]) / 1.5)
        np.testing.assert_array_equal(weights[1, 0], [0, 0, 0, 0, 0, 0, 0, 1])
        np.testing.assert_allclose(weights.sum(axis=-1), 1)

        sample = self.root / "two_map.gltf"
        sample.write_text(json.dumps({"extras": {"metallicTerrainTiles": terrain},
                                      "materials": [{"name": "Terrain Multilayer"}]}), encoding="utf-8")
        sample.with_suffix(".bin").write_bytes(b"geometry")
        sample.with_suffix(".metallic_scene.json").write_bytes(b"scene")

        def fingerprint(path):
            return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns

        def instance():
            return json.loads(sample.with_suffix(".material").read_text(encoding="utf-8"))["terrainLayers"]

        def image_path(binding):
            return self.root / binding["uri"].removeprefix("asset://")

        protected = (sample, sample.with_suffix(".bin"), sample.with_suffix(".metallic_scene.json"))
        geometry = {path: fingerprint(path) for path in protected}
        build_sample_material(sample, layer_asset=self.path)
        material = instance()
        self.assertNotIn("weights", material)
        self.assertEqual([(index, channel) for index in range(2) for channel in "RGBA"],
                         [(layer["weightMap"], layer["channel"]) for layer in material["layers"]])
        self.assertEqual("pad1A", material["defaultLayer"])
        packed = []
        for binding in material["weightMaps"]:
            self.assertEqual([0.5, 0, 0.25, 0, 0.5, 0.25], binding["transform"])
            with Image.open(image_path(binding)) as image:
                self.assertEqual(("RGBA", (2, 2)), (image.mode, image.size))
                self.assertFalse({"srgb", "gamma", "icc_profile", "chromaticity"} & image.info.keys())
                packed.append(np.array(image))
        encoded = np.concatenate(packed, axis=-1)
        np.testing.assert_array_equal(encoded.sum(axis=-1), np.full((2, 2), 255))
        np.testing.assert_allclose(encoded / 255, weights, atol=1 / 255, rtol=0)
        metadata = json.loads(sample.with_suffix(".terrain-layers.json").read_text(encoding="utf-8"))
        self.assertEqual(2, metadata["version"])
        self.assertEqual([image_path(binding).name for binding in material["weightMaps"]],
                         [weight_map["path"] for weight_map in metadata["weightMaps"]])

        before = {path: fingerprint(path) for path in (image_path(binding) for binding in material["weightMaps"])}
        second_planes["R"], second_planes["G"] = second_planes["G"], second_planes["R"]
        self.write_exr(second_planes, path=second)
        build_sample_material(sample, layer_asset=self.path)
        updated = instance()
        self.assertEqual(material["weightMaps"][0], updated["weightMaps"][0])
        self.assertNotEqual(material["weightMaps"][1], updated["weightMaps"][1])
        self.assertEqual(before, {path: fingerprint(path) for path in before})
        self.assertEqual(geometry, {path: fingerprint(path) for path in protected})

    def test_dual_map_rejects_repeated_slots_and_incompatible_grids(self):
        source, second, second_planes = self.make_dual_map_dcc_source()
        duplicate = deepcopy(source)
        duplicate["layers"][4]["weightMap"] = 0
        with self.assertRaisesRegex(TerrainBuildError, "repeats a layer name or RGBA channel"):
            self.load(duplicate)
        invalid_index = deepcopy(source)
        invalid_index["layers"][4]["weightMap"] = 2
        with self.assertRaisesRegex(TerrainBuildError, "valid weightMap index"):
            self.load(invalid_index)
        asset = self.load(source)
        with self.assertRaisesRegex(TerrainBuildError, "baked global grid"):
            read_layer_weights(asset, {**self.terrain, "horizontalSize": 500})
        self.write_exr(second_planes, [-2, 7, -1, 8], second)
        with self.assertRaisesRegex(TerrainBuildError, "data windows must match"):
            read_layer_weights(asset, {**self.terrain, "horizontalSize": 30})

    def test_sample_binds_four_layers_with_private_linear_and_color_resources(self):
        textures = self.root / "textures"
        normals = np.array([[[0, 128, 255], [12, 200, 20]], [[250, 3, 1], [111, 222, 33]]], dtype=np.uint8)
        roughness = np.array([[255, 6], [42, 0]], dtype=np.uint8)
        Image.fromarray(normals).save(textures / "normal.png")
        Image.fromarray(roughness).save(textures / "roughness.png")
        Image.new("L", (1, 1), 123).save(textures / "different_size.png")
        self.document["layers"][1]["roughness"] = "textures/different_size.png"
        _, output, _ = self.build_four_layer_sample()
        sidecar = json.loads(output.with_suffix(".metallic_scene.json").read_text(encoding="utf-8"))
        binding, = sidecar["materials"]
        self.assertEqual(0, binding["materialIndex"])
        self.assertEqual({"uri": "asset://terrain.material", "root": "."}, binding["materialAsset"])
        definition = json.loads(output.with_suffix(".materialdef").read_text(encoding="utf-8"))
        self.assertEqual("OpenPBR.TerrainLayers", definition["implementation"])
        material = json.loads(output.with_suffix(".material").read_text(encoding="utf-8"))
        self.assertNotIn("resources", material)
        terrain_layers = material["terrainLayers"]
        self.assertEqual("bedrock", terrain_layers["defaultLayer"])
        self.assertEqual(["B", "A", "R", "G"], [layer["channel"] for layer in terrain_layers["layers"]])
        weights = terrain_layers["weights"]
        self.assertEqual([0.25, 0, 0.125, 0, 0.25, 0.125], weights["transform"])
        self.assertTrue(weights["uri"].startswith("asset://"))
        with Image.open(output.parent / weights["uri"].removeprefix("asset://")) as image:
            self.assertEqual("RGBA", image.mode)
            rgba = np.asarray(image)
            np.testing.assert_array_equal(rgba.sum(axis=-1), np.full((4, 4), 255))
            np.testing.assert_array_equal(rgba[0, 0], [0, 0, 0, 255])
        first = terrain_layers["layers"][0]
        self.assertNotIn("normal", first)
        self.assertNotIn("roughness", first)
        for role in ("baseColor", "normalRoughness"):
            resource = first[role]
            self.assertEqual([10, 0, -5, 0, 6, -3], resource["transform"])
            self.assertEqual("srgb" if role == "baseColor" else None, resource.get("colorSpace"))
            texture_uri = resource["uri"].removeprefix("asset://")
            self.assertEqual(Path(texture_uri).name, texture_uri)
        self.assertEqual((textures / "color.png").read_bytes(),
                         (output.parent / first["baseColor"]["uri"].removeprefix("asset://")).read_bytes())
        with Image.open(output.parent / first["normalRoughness"]["uri"].removeprefix("asset://")) as image:
            self.assertEqual("RGBA", image.mode)
            self.assertFalse({"srgb", "gamma", "icc_profile", "chromaticity"} & image.info.keys())
            np.testing.assert_array_equal(np.asarray(image)[..., :3], normals)
            np.testing.assert_array_equal(np.asarray(image)[..., 3], roughness)
        second = terrain_layers["layers"][1]
        self.assertNotIn("normalRoughness", second)
        for role, texture in (("normal", "normal.png"), ("roughness", "different_size.png")):
            uri = second[role]["uri"].removeprefix("asset://")
            self.assertEqual((textures / texture).read_bytes(), (output.parent / uri).read_bytes())
        reference_scene = output.with_name("reference.gltf")
        reference_scene.write_text(json.dumps({"extras": {"metallicTerrainTiles": {"horizontalSize": 30}}}),
                                   encoding="utf-8")
        reference = load_terrain_layer_reference(reference_scene, scene_document=output.with_suffix(".metallic_scene.json"))
        packed_grass, legacy_bedrock, *_ = reference.layers
        for layer, expected_roughness in ((packed_grass, roughness), (legacy_bedrock, np.array([[123]]))):
            normal_mips = layer.textures["normal"].mips
            roughness_mips = layer.textures["roughness"].mips
            np.testing.assert_array_equal(normal_mips[0], normals / 255)
            np.testing.assert_array_equal(normal_mips[1][0, 0], ((normals.sum(axis=(0, 1)) + 2) // 4) / 255)
            np.testing.assert_array_equal(roughness_mips[0][..., 0], expected_roughness / 255)
            count = expected_roughness.size
            self.assertEqual(((expected_roughness.sum() + count // 2) // count) / 255, roughness_mips[-1][0, 0, 0])

    def test_sample_material_reimport_updates_only_changed_weight_and_layer_resources(self):
        terrain, sample, clay_texture = self.build_four_layer_sample()

        def fingerprint(path):
            return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns

        untouched = (terrain, terrain.with_suffix(".bin"), sample, sample.with_suffix(".bin"),
                     sample.with_suffix(".metallic_scene.json"))
        original_geometry = {path: fingerprint(path) for path in untouched}

        def resources():
            material = json.loads(sample.with_suffix(".material").read_text(encoding="utf-8"))["terrainLayers"]
            bindings = {"weights": material["weights"]["uri"]}
            for layer in material["layers"]:
                for role in ("baseColor", "normalRoughness"):
                    bindings[f"{layer['name']}.{role}"] = layer[role]["uri"]
            return {role: sample.parent / uri.removeprefix("asset://") for role, uri in bindings.items()}

        original_resources = resources()
        original_textures = {path: fingerprint(path) for path in original_resources.values()}
        self.planes["R"][2] = 1
        self.write_exr(self.planes)
        build_sample_material(sample, layer_asset=self.path)

        weighted_resources = resources()
        self.assertEqual({"weights"}, {role for role in original_resources
                                      if original_resources[role] != weighted_resources[role]})
        with Image.open(weighted_resources["weights"]) as updated:
            self.assertEqual((255, 0, 0, 0), updated.getpixel((0, 0)))
        self.assertEqual(original_geometry, {path: fingerprint(path) for path in untouched})
        self.assertEqual(original_textures, {path: fingerprint(path) for path in original_resources.values()})

        Image.new("RGB", (1, 1), (201, 42, 23)).save(clay_texture)
        stable_textures = {path: fingerprint(path) for path in weighted_resources.values()}
        build_sample_material(sample, layer_asset=self.path)

        updated_resources = resources()
        self.assertEqual({"clay.baseColor"}, {role for role in weighted_resources
                                             if weighted_resources[role] != updated_resources[role]})
        self.assertEqual(clay_texture.read_bytes(), updated_resources["clay.baseColor"].read_bytes())
        self.assertEqual(original_geometry, {path: fingerprint(path) for path in untouched})
        self.assertEqual(stable_textures, {path: fingerprint(path) for path in weighted_resources.values()})

        Image.new("L", (1, 1), 37).save(self.root / "textures" / "roughness.png")
        old_packed = updated_resources["clay.normalRoughness"]
        old_packed_fingerprint = fingerprint(old_packed)
        build_sample_material(sample, layer_asset=self.path)
        packed_resources = resources()
        self.assertEqual({f"{layer['name']}.normalRoughness" for layer in self.document["layers"]},
                         {role for role, path in updated_resources.items() if path != packed_resources[role]})
        self.assertEqual(old_packed_fingerprint, fingerprint(old_packed))
        with Image.open(packed_resources["clay.normalRoughness"]) as pixels:
            self.assertEqual((128, 128, 255, 37), pixels.getpixel((0, 0)))
        self.assertEqual(original_geometry, {path: fingerprint(path) for path in untouched})

    def test_region_material_comparison_shares_geometry_and_layer_resources(self):
        size = 129
        window = [-3, 7, -3 + size - 1, 7 + size - 1]
        height = self.root / "height.exr"
        terrain = self.root / "terrain.gltf"
        height_field = self.root / "terrain.heightfield.bin"
        self.write_exr({"Y": np.linspace(0, 1, size * size)}, window, height)
        self.write_exr({"R": np.ones(size * size)}, window)
        bake = subprocess.run([
            sys.executable, "-B", str(TOOLS / "BuildTerrainMesh.py"), str(height), "--output", str(terrain),
            "--tiles-per-axis", "2", "--horizontal-size", "256", "--flip-z",
            "--height-field-output", str(height_field),
        ], capture_output=True, text=True)
        self.assertEqual(0, bake.returncode, bake.stdout + bake.stderr)
        directory = self.root / "regions"
        build_regions(terrain, directory, height_field=height_field)
        source_scene = directory / "terrain_regions.gltf"

        def fingerprint(path):
            return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns

        original_files = {path: fingerprint(path) for path in directory.iterdir()}
        layer_asset = self.root / "authoring" / "terrain.layers.json"
        export_example(self.weight_map, layer_asset, terrain)
        build_region_materials(source_scene, layer_asset)
        self.assertEqual(original_files, {path: fingerprint(path) for path in original_files})

        variants = []
        for name in ("two", "four"):
            path = directory / f"terrain_regions_{name}"
            scene = json.loads(path.with_suffix(".metallic_scene.json").read_text(encoding="utf-8"))
            self.assertEqual(source_scene.name, scene["source"])
            self.assertEqual([0, 1], [material["materialIndex"] for material in scene["materials"]])
            self.assertEqual(["Terrain Region West", "Terrain Region East"],
                             [material["sourceName"] for material in scene["materials"]])
            for material in scene["materials"]:
                self.assertEqual({"uri": f"asset://{path.name}.material", "root": "."}, material["materialAsset"])
            instance = json.loads(path.with_suffix(".material").read_text(encoding="utf-8"))
            variants.append(instance["terrainLayers"])

        two, four = variants
        self.assertEqual(two["weights"], four["weights"])
        self.assertEqual("grass", two["defaultLayer"])
        self.assertEqual(two["layers"], [layer for layer in four["layers"] if layer["channel"] in "RG"])
        image_path = directory / four["weights"]["uri"].removeprefix("asset://")
        with Image.open(image_path) as image:
            for column in (63, 65):  # World X=-2 and X=2 on either side of the boundary.
                self.assertTrue(all(weight > 25 for weight in image.getpixel((column, 80))))  # World Z=32
                self.assertEqual((0, 0), image.getpixel((column, 83))[:2])  # World Z=38


if __name__ == "__main__":
    unittest.main()
