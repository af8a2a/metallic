"""Offline regression tests for packaging and restoring the Lisbeth runtime."""

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "Tools/ToonCharacter"))
import InitializeProject as assets
import PackageLisbeth as pack


class ProjectAssetTests(unittest.TestCase):
    TAG = "lisbeth-gf2-v999"
    TEXTURE = assets.MODEL + "/Textures/Face.png"
    MATERIAL = assets.MODEL + "/Materials/Head.material"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = Path(temp.name).resolve()
        self.root = work / "empty checkout"
        self.root.mkdir()
        self.cache = self.root / ".cache/asset-releases"
        self.source = work / "source"
        self.output = work / "release"
        self.write(pack.SCENE, {
            "sources": [{"id": "lisbeth", "path": "LisbethGF2/Lisbeth.gltf"},
                        {"id": "studio", "path": "../../../Characters/Gemini/Studio.glb"}],
            "world": {"environment": {"path": "../../WhiteStudio02/white_studio_02_4k.exr"}},
            "materials": [{"sourceName": "Head",
                           "materialAsset": {"root": "../../..", "uri": self.uri(self.MATERIAL)}}],
        })
        self.write(pack.CHARACTER / "Lisbeth.gltf",
                   {"buffers": [{"uri": "Lisbeth.bin"}], "materials": [{"name": "Head"}]})
        self.write(self.MATERIAL, {"definition": "asset://Materials/GF2Toon.materialdef",
                                  "resources": {"albedo": {"uri": self.uri(self.TEXTURE)}}})
        for name in (pack.STUDIO, pack.ENVIRONMENT, pack.CHARACTER / "Lisbeth.bin", self.TEXTURE):
            self.write(name, b"payload")
        self.write(pack.CHARACTER / "unrelated.bin", b"not part of the release")
        pack.package(self.source, self.output, self.TAG)
        self.manifest = self.output / "LisbethGF2.release.json"
        self.archive = self.output / (self.TAG + "-runtime.zip")
        self.cached = self.cache / self.archive.name
        manifest = patch.object(assets, "MANIFEST", self.manifest)
        manifest.start()
        self.addCleanup(manifest.stop)
        network = patch.object(assets, "urlopen", side_effect=AssertionError("Unexpected download"))
        self.request = network.start()
        self.addCleanup(network.stop)

    @staticmethod
    def uri(name):
        return "asset://" + name[len("Asset/"):]

    def write(self, name, data):
        path = self.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())

    def download(self):
        self.request.side_effect = None
        self.request.return_value = io.BytesIO(self.archive.read_bytes())
        assets.initialize(self.root)
        self.request.assert_called_once_with(f"{assets.RELEASES}/{self.TAG}/{self.archive.name}", timeout=90)
        self.request.side_effect = AssertionError("Repeated download")

    def test_package_contains_only_referenced_files_and_is_repeatable(self):
        self.assertEqual(set(assets.load_release()["files"]), assets.REQUIRED | {self.TEXTURE, self.MATERIAL})
        other = self.output / "second"
        pack.package(self.source, other, self.TAG)
        for path in (self.archive, self.manifest):
            self.assertEqual(path.read_bytes(), (other / path.name).read_bytes())

    def test_packager_rejects_lfs_pointer(self):
        self.write(pack.STUDIO, b"version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "LFS pointer"):
            pack.package(self.source, self.output / "incomplete", self.TAG)
        self.assertEqual(list((self.output / "incomplete").iterdir()), [])

    def test_packager_rejects_nonportable_material_root(self):
        scene = json.loads((self.source / pack.SCENE).read_bytes())
        scene["materials"][0]["materialAsset"]["root"] = "C:/another/checkout/Asset"
        self.write(pack.SCENE, scene)
        with self.assertRaisesRegex(ValueError, "material bindings"):
            pack.package(self.source, self.output / "not-portable", self.TAG)

    def test_offline_check_never_installs_or_downloads(self):
        with self.assertRaisesRegex(ValueError, "missing or mismatched"):
            assets.initialize(self.root, check=True)
        self.assertEqual(list(self.root.iterdir()), [])
        assets.initialize(self.root, archive=self.archive)
        assets.initialize(self.root, check=True)
        self.assertFalse(self.cached.exists())

    def test_download_then_offline_repair_preserves_edits_and_unrelated_files(self):
        self.download()
        payload = self.root / self.TEXTURE
        original_time = payload.stat().st_mtime_ns
        assets.initialize(self.root)
        self.assertEqual(payload.stat().st_mtime_ns, original_time)
        payload.write_bytes(b"changed")  # Same length as the original.
        with self.assertRaisesRegex(ValueError, "1 missing or mismatched"):
            assets.initialize(self.root, check=True)
        (self.root / assets.SCENE).unlink()
        (self.root / pack.STUDIO).write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        unrelated = self.root / pack.CHARACTER / "custom.txt"
        unrelated.write_bytes(b"manual edit")
        assets.initialize(self.root)
        backup, = self.cache.glob("backup-*")
        self.assertEqual((backup / self.TEXTURE).read_bytes(), b"changed")
        self.assertEqual(unrelated.read_bytes(), b"manual edit")
        for name in assets.load_release()["files"]:
            self.assertEqual((self.root / name).read_bytes(), (self.source / name).read_bytes())

    def test_bad_cache_is_replaced(self):
        self.cache.mkdir(parents=True)
        self.cached.write_bytes(b"x" * self.archive.stat().st_size)
        self.download()
        self.assertEqual(self.cached.read_bytes(), self.archive.read_bytes())

    def test_invalid_download_is_never_published(self):
        data = self.archive.read_bytes()
        for bad in (data[:-1], data + b"x", bytes(len(data))):
            with self.subTest(length=len(bad)):
                self.request.side_effect = None
                self.request.return_value = io.BytesIO(bad)
                with self.assertRaises(ValueError):
                    assets.initialize(self.root)
                self.assertFalse(self.cached.exists())
                self.assertFalse((self.root / "Asset").exists())

    def test_bad_payload_does_not_overwrite_locally_edited_file(self):
        pin = assets.load_release()
        pin["files"][self.TEXTURE]["sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(pin))
        studio = self.root / pack.STUDIO
        studio.parent.mkdir(parents=True)
        studio.write_bytes(b"local")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            assets.initialize(self.root, archive=self.archive)
        self.assertEqual(studio.read_bytes(), b"local")
        self.assertFalse((self.root / assets.SCENE).exists())

    def test_unexpected_archive_entry_is_rejected_even_if_zip_digest_matches(self):
        with ZipFile(self.archive, "a") as bundle:
            bundle.writestr("../other", b"extra")
        pin = assets.load_release()
        pin.update(bytes=self.archive.stat().st_size, sha256=hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.manifest.write_text(json.dumps(pin))
        with self.assertRaisesRegex(ValueError, "ZIP entries"):
            assets.initialize(self.root, archive=self.archive)
        self.assertFalse((self.root / "Asset").exists())

    def test_invalid_manifest_path_cannot_escape_checkout(self):
        pin = assets.load_release()
        pin["files"]["../other"] = pin["files"].pop(self.TEXTURE)
        self.manifest.write_text(json.dumps(pin))
        with self.assertRaisesRegex(ValueError, "Unexpected asset path"):
            assets.initialize(self.root)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
