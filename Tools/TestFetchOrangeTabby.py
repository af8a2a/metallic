"""Offline tests for the Orange Tabby release installer. No GPU or network required."""

import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import FetchOrangeTabby as fetch


class FetchOrangeTabbyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.assets = self.root / fetch.ASSET
        self.archive = self.root / "fixture.zip"
        self.data = {name: name.encode() for name in fetch.BINARIES.keys() | fetch.TEXT}
        self.write_archive()
        self.pin = patch.multiple(fetch, ARCHIVE_SIZE=self.archive.stat().st_size,
                                  ARCHIVE_SHA256=fetch.sha256(self.archive),
                                  BINARIES={name: hashlib.sha256(self.data[name]).hexdigest()
                                            for name in fetch.BINARIES})
        self.pin.start()
        self.addCleanup(self.pin.stop)
        network = patch.object(fetch, "urlopen", side_effect=AssertionError("Unexpected network request"))
        self.network = network.start()
        self.addCleanup(network.stop)

    def write_archive(self):
        with ZipFile(self.archive, "w") as package:
            for name, content in self.data.items():
                package.writestr((fetch.ASSET / name).as_posix(), content)

    def test_download_and_second_run_are_idempotent(self):
        self.network.side_effect = None
        self.network.return_value = io.BytesIO(self.archive.read_bytes())
        fetch.install(self.root)
        self.network.assert_called_once()
        for name, data in self.data.items():
            self.assertEqual((self.assets / name).read_bytes(), data)
        before = {name: (self.assets / name).stat().st_mtime_ns for name in self.data}
        fetch.install(self.root, check=True)
        fetch.install(self.root)
        self.network.assert_called_once()
        self.assertEqual(before, {name: (self.assets / name).stat().st_mtime_ns for name in self.data})

    def test_preserve_material_and_require_force_for_binary(self):
        fetch.install(self.root, archive=self.archive)
        shelf = self.assets / "BoguShelf.glb"
        material = self.assets / "Groom/Ginger.material"
        shelf.write_bytes(b"local model")
        material.write_bytes(b"custom tint")
        with self.assertRaisesRegex(ValueError, "BoguShelf"):
            fetch.install(self.root, archive=self.archive)
        self.assertEqual(shelf.read_bytes(), b"local model")
        fetch.install(self.root, archive=self.archive, force=True)
        self.assertEqual(shelf.read_bytes(), self.data["BoguShelf.glb"])
        self.assertEqual(material.read_bytes(), b"custom tint")
        fetch.install(self.root, check=True)

    def test_check_missing_never_installs(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            fetch.install(self.root, check=True)
        self.assertFalse(self.assets.exists())

    def test_corrupt_package_does_not_replace_any_file(self):
        self.assets.mkdir(parents=True)
        cat = self.assets / "OrangeTabby.glb"
        cat.write_bytes(b"local")
        self.archive.write_bytes(b"X" + self.archive.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fetch.install(self.root, archive=self.archive, force=True)
        self.assertEqual(list(self.assets.iterdir()), [cat])
        self.assertEqual(cat.read_bytes(), b"local")

    def test_binary_hash_mismatch_is_detected_before_install(self):
        with patch.dict(fetch.BINARIES, {"TabbyStudio.glb": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "TabbyStudio"):
                fetch.install(self.root, archive=self.archive)
        self.assertFalse(self.assets.exists())

    def test_unexpected_package_member_is_rejected(self):
        self.data["../../../unexpected"] = b"unexpected"
        self.write_archive()
        with patch.multiple(fetch, ARCHIVE_SHA256=fetch.sha256(self.archive), ARCHIVE_SIZE=self.archive.stat().st_size):
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                fetch.install(self.root, archive=self.archive)
        self.assertFalse((self.root / "unexpected").exists())
        self.assertFalse(self.assets.exists())

    def test_oversize_download_is_rejected(self):
        self.network.side_effect = None
        self.network.return_value = io.BytesIO(self.archive.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            fetch.install(self.root)
        self.assertFalse(self.assets.exists())


if __name__ == "__main__":
    unittest.main()
