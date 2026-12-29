"""Synthetic regression fixtures. No VividRP checkout or character data required."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml

if __package__:
    from . import ImportLisbeth as importer
else:
    import ImportLisbeth as importer


class LisbethImportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def test_prefab_uses_active_hierarchy_and_baked_transforms(self):
        source = self.path / "model.prefab"
        source.write_text("""%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &1
GameObject:
  m_Name: Root
  m_IsActive: 1
  m_Component: [{component: {fileID: 2}}]
--- !u!4 &2
Transform:
  m_GameObject: {fileID: 1}
  m_Father: {fileID: 0}
  m_LocalPosition: {x: 0, y: 0, z: 0}
  m_LocalRotation: {x: 0, y: 0, z: 0, w: 1}
  m_LocalScale: {x: 1, y: 1, z: 1}
--- !u!1 &3
GameObject:
  m_Name: Mesh
  m_IsActive: 1
  m_Component: [{component: {fileID: 4}}, {component: {fileID: 5}}, {component: {fileID: 6}}]
--- !u!4 &4
Transform:
  m_GameObject: {fileID: 3}
  m_Father: {fileID: 2}
  m_LocalPosition: {x: 0, y: 0, z: 0}
  m_LocalRotation: {x: 0, y: 0, z: 0, w: 1}
  m_LocalScale: {x: 1, y: 1, z: 1}
--- !u!33 &5
MeshFilter:
  m_GameObject: {fileID: 3}
  m_Mesh: {guid: triangle}
--- !u!23 &6
MeshRenderer:
  m_GameObject: {fileID: 3}
  m_Enabled: 1
  m_Materials: [{guid: cloth}]
""", encoding="utf-8")
        docs = importer.unity_documents(source)
        self.assertEqual(importer.active_renderers(docs), {3: ("triangle", "cloth")})
        docs[5]["MeshRenderer"]["m_Enabled"] = 0
        self.assertEqual(importer.active_renderers(docs), {})
        docs[5]["MeshRenderer"]["m_Enabled"] = 1
        docs[0]["GameObject"]["m_IsActive"] = 0
        docs[1]["Transform"]["m_LocalScale"]["y"] = 2
        self.assertEqual(importer.active_renderers(docs), {})
        docs[0]["GameObject"]["m_IsActive"] = 1
        with self.assertRaisesRegex(ValueError, "Non-identity"):
            importer.active_renderers(docs)
        docs[1]["Transform"]["m_Father"]["fileID"] = 4
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            importer.active_renderers(docs)

    def test_mesh_winding_axes_uvs_and_buffer_validation(self):
        channels = []
        offset = 0
        for count in (3, 3, 4, 4, 2, 2, 0, 0, 0, 0, 0, 3):
            channels.append(dict(offset=offset, dimension=count, format=0, stream=0))
            offset += count * 4
        vertices = np.zeros((3, offset // 4), "<f4")
        vertices[1, 0] = vertices[2, 1] = 1
        vertices[:, 5] = vertices[:, 6] = vertices[:, 9] = vertices[:, -1] = 1
        vertices[:, 14:18] = [0.1, 0.25, 0.3, 0.75]
        mesh = dict(m_MeshCompression=0, m_IndexFormat=0, m_IndexBuffer="000001000200y",
                    m_SubMeshes=[dict(topology=0, firstByte=0, baseVertex=0, firstVertex=0, indexCount=3, vertexCount=3)],
                    m_VertexData=dict(m_VertexCount=3, m_DataSize=vertices.nbytes,
                                      m_Channels=channels, _typelessdata=vertices.tobytes().hex()))
        path = self.path / "triangle.asset"

        def read():
            path.write_text("--- !u!43 &4300000\n" + yaml.safe_dump({"Mesh": mesh}), encoding="utf-8")
            return importer.mesh_data(path)

        attrs, indices = read()
        np.testing.assert_array_equal(indices, [[0, 2, 1]])
        np.testing.assert_array_equal(attrs["POSITION"][1], [-1, 0, 0])
        np.testing.assert_array_equal(attrs["TANGENT"][0], [-1, 0, 0, 1])
        np.testing.assert_allclose(attrs["TEXCOORD_0"][0], [0.1, 0.75])
        np.testing.assert_allclose(attrs["TEXCOORD_1"][0], [0.3, 0.25])
        mesh["m_IndexBuffer"] = "000001000300y"
        with self.assertRaisesRegex(ValueError, "Inconsistent mesh buffers"):
            read()
        mesh["m_IndexBuffer"] = "000001000200y"
        vertices[0, 2] = np.nan
        mesh["m_VertexData"]["_typelessdata"] = vertices.tobytes().hex()
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            read()

    def test_uv_lookup_retains_precision_through_filtering(self):
        uv = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32)
        attrs = {"TEXCOORD_0": uv, "TEXCOORD_1": 0.85 * uv[:, ::-1] + 0.07}
        triangles = np.array([[0, 1, 2], [1, 3, 2]])
        data = importer.uv_lookup(attrs, triangles, 16).astype(float) / 255
        values = (data[:, :, :2] * 256 + data[:, :, 2:]) / 257
        expected = (np.mgrid[:16, :16].transpose(1, 2, 0) + 0.5) * 0.85 / 16 + 0.07
        np.testing.assert_allclose(values, expected, atol=1 / 65535)
        sample = data[7:9, 7:9].mean(axis=(0, 1))
        np.testing.assert_allclose((sample[:2] * 256 + sample[2:]) / 257, [0.495, 0.495], atol=1 / 65535)
        attrs["TEXCOORD_1"][2, 0] = -1
        with self.assertRaisesRegex(ValueError, "single"):
            importer.uv_lookup(attrs, triangles, 16)

    def test_iris_transform_rejects_nonuniform_distortion(self):
        uv = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32)
        iris, overlay = {"TEXCOORD_0": uv}, {"TEXCOORD_0": uv * 0.5 + [0.2, 0.3]}
        np.testing.assert_allclose(importer.eye_transform(iris, overlay), [0.5, 0.2, 0.3])
        overlay["TEXCOORD_0"][2, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "affine"):
            importer.eye_transform(iris, overlay)

    def test_cameras_frame_the_character_independently_of_studio_bounds(self):
        doc = {"nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}]}
        importer.add_cameras(doc)
        self.assertEqual(doc["scenes"][0]["nodes"], [0, 1, 2, 3, 4])
        for node, height in zip(doc["nodes"][1:], (1.385, 0.836, 1.465, 0.85), strict=True):
            eye = np.array(node["translation"])
            forward = importer.Rotation.from_quat(node["rotation"]).apply([0, 0, -1])
            target = eye - forward * (eye[2] / forward[2])
            np.testing.assert_allclose(target, [0, height, 0], atol=1e-6)
            self.assertGreater(np.dot(forward, target - eye), 0)

    def test_rmo_remaps_and_preserves_reserved_alpha(self):
        source = self.path / "rmo.png"
        Image.new("RGBA", (1, 1), (100, 210, 60, 71)).save(source)
        values = {"_RoughnessRemapMin": 0.2, "_RoughnessRemapMax": 0.6,
                  "_MetallicRemapMin": 0, "_MetallicRemapMax": 0.5, "_AORemapMin": 0, "_AORemapMax": 1}
        self.assertEqual(importer.convert_rmo(source, values).getpixel((0, 0)), (60, 91, 105, 71))
        values["_RoughnessRemapMin"] = 0.9
        with self.assertRaisesRegex(ValueError, "Roughness"):
            importer.convert_rmo(source, values)

    def test_lit_presets_match_keywords_and_keep_transmission_separate_from_texture_alpha(self):
        source = self.path / "base.png"
        Image.new("RGBA", (1, 1), (12, 34, 56, 128)).save(source)
        white = dict(r=1, g=1, b=1, a=1)
        colors = {k: white for k in ("_BaseColor", "_ShadowTint", "_SpecularColor", "_StockingFiberColor",
                                     "_StockingSkinColor", "_StockingSheenColor")}
        values = dict(_UseRampAtlas=0, _AlphaClip=0, _Cull=2, _Cutoff=0.5, _SoftAlphaFringe=2,
                      _AlphaFringePower=1, _AlphaFringeBoost=1, _AlphaFringeBacklit=0.14,
                      _CelDiffuseBlend=0.5, _RampOffset=0, _RampSoftness=0.1, _EnvShadowWeight=1,
                      _AmbientWeight=1, _PbrSpecularIntensity=0.8, _SpecularIntensity=0.45,
                      _MatCapFresnelPower=0, _SilkAnisoShift=0.15, _SpecularPower=32,
                      _SpecularStepThreshold=0.65, _SpecularStepSoftness=0.06, _SpecularStylize=0.2,
                      _SheenWeight=0.3, _UseRmoAlphaMask=0, _RimIntensity=0.2, _StockingRimScale=0,
                      _StockingGlintIntensity=0, _StockingSheenIntensity=0.72, _StockingDenier=0.42,
                      _StockingPower=1.68, _StockingSssLift=0.24, _StockingSheenRoughness=0.46,
                      _StockingSheenAniso=0.46, _StockingKnitAspect=0.72, _StockingKnitStrength=0.24,
                      _StockingKnitScale=960)
        binding = dict(m_Texture=dict(fileID=1, guid="tex"), m_Offset=dict(x=0, y=0), m_Scale=dict(x=1, y=1))
        root = self.path / "output"
        (root / "Textures").mkdir(parents=True)

        def load(kind, keyword):
            mat = self.path / "fabric.mat"
            saved = dict(m_Floats=[values, {"_ToonMaterialType": kind}], m_Colors=[colors],
                         m_TexEnvs=[{"_BaseMap": binding}])
            data = dict(m_ValidKeywords=["_TOONMATERIALTYPE_" + keyword], m_SavedProperties=saved)
            mat.write_text("--- !u!21 &1\n" + yaml.safe_dump({"Material": data}), encoding="utf8")
            with patch.object(importer, "OUT", root), patch.object(importer, "ASSET", self.path):
                return importer.material_instance("Fabric", mat, {"tex": source}, {}, ({}, {}))["valueParameters"]

        self.assertEqual(load(1, "METAL")["5"][1], 0)
        silk = load(2, "SILK")
        self.assertEqual(silk["11"], [0.15, 32, 0.65, 0.06])
        self.assertEqual(silk["15"], [2, 0.14, 0, 0])
        sheer = load(3, "STOCKING")
        self.assertEqual(sheer["5"], [0.2, 0, 0, 0.2])
        self.assertEqual(sheer["12"], [0.42, 1.68, 0.24, 0.46])
        self.assertEqual(sheer["13"], [0.46, 0.72, 0.24, 960 / 1024])
        with Image.open(root / "Textures/Fabric_Alpha.png") as result:
            self.assertEqual(result.getpixel((0, 0))[3], 128)
        with self.assertRaisesRegex(ValueError, "variant"):
            load(2, "CLOTH")
        values["_UseRmoAlphaMask"] = 1
        with self.assertRaisesRegex(ValueError, "stocking preset"):
            load(3, "STOCKING")

    def test_fur_core_and_sheer_use_distinct_alpha_curves(self):
        source = self.path / "albedo.png"
        Image.new("RGBA", (1, 1), (12, 34, 56, 128)).save(source)
        values = {"_SoftAlphaFringe": 1, "_Cutoff": 0.5, "_AlphaFringePower": 2,
                  "_AlphaFringeBoost": 1, "_BaseColor": {"a": 1}}
        self.assertEqual(importer.fringe_texture(source, values).getpixel((0, 0)), (12, 34, 56, 255))
        values["_SoftAlphaFringe"] = 2
        self.assertEqual(importer.fringe_texture(source, values).getpixel((0, 0)), (12, 34, 56, 64))


if __name__ == "__main__":
    unittest.main()
