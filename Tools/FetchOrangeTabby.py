#!/usr/bin/env python3
"""Install the pinned Orange Tabby v2 runtime from GitHub Releases (Python 3.9+)."""

import argparse
import hashlib
from http.client import HTTPException
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


URL = "https://github.com/af8a2a/metallic/releases/download/orange-tabby-v2/orange-tabby-v2-runtime.zip"
ARCHIVE_SIZE = 108_080_149
ARCHIVE_SHA256 = "ebaa7b7e7133670c994866d7b72fba90cd17399d893ba4fed049136f6b0acdd1"
ASSET = Path("Asset/Characters/OrangeTabby")
BINARIES = {
    "OrangeTabby.glb": "581f860b90fd5e912d83d06ab44f4733e5eeb9391a8c8fd61bf5613d54d7ba34",
    "BoguShelf.glb": "e7ba3de3da8e253291bdbf962c54ebf5586fcfa38db1dd5d779b655c0ce8bcd8",
    "TabbyStudio.glb": "b24db7e7f036519eed74756bd31d27a1d3afbeb00f690e60579afeda580fbb0b",
    "Groom/Coat.mgrm": "b8db35f07dc07354ef8e4c7cc5f2612dbd557a7495bd3156a6276fc65dd39a21",
    "Groom/CoatDense.mgrm": "a4a55930ba75b8d6196a4a997e1acabd6fc01d207f4a175513005b81dd2924a8",
    "GroomFlow.png": "2fe5fa7065c438e51db07bdae1ca636a79a4c3898cf14f4d9f0b0603a3b851f9",
    "GroomMask.png": "b1caba125f2594551567e17edaa1721470ba2149f07e3fd31e29df74858a540e",
    "GroomTint.jpg": "338433a4c9a3f3a2d0f2eeabaa312b849806d0de75da474d17e0f8c86a3ee87d",
}
# Also support the standalone script attached to the release. Existing text belongs to the checkout.
TEXT = {
    "OrangeTabbyBogu.metallic_scene.json", "OrangeTabbyStudio.metallic_scene.json",
    "OrangeTabby.Advanced.case.json", "OrangeTabby.Bogu.case.json", "OrangeTabby.Studio.case.json",
    "README.md", "OrangeTabby.metallic_scene.json", "OrangeTabbyDense.metallic_scene.json",
    "OrangeTabbyShell.metallic_scene.json", "OrangeTabby.Shell.case.json",
    "OrangeTabby.Strands.case.json", "OrangeTabby.StrandsDense.case.json",
    "Groom/Coat.strands.json", "Groom/CoatDense.strands.json",
    "Groom/Butter.material", "Groom/Cinnamon.material", "Groom/Copper.material", "Groom/Cream.material",
    "Groom/Ginger.material", "Groom/Honey.material", "Groom/Ivory.material", "Groom/Wheat.material",
}
CHUNK = 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(path):
    print(f"Downloading {URL}", flush=True)
    with urlopen(URL, timeout=90) as source, path.open("xb") as output:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            if output.tell() + len(chunk) > ARCHIVE_SIZE:
                raise ValueError("Download exceeds the pinned archive size")
            output.write(chunk)


def stage(archive, directory, needed):
    if archive.stat().st_size != ARCHIVE_SIZE or sha256(archive) != ARCHIVE_SHA256:
        raise ValueError(f"Invalid Orange Tabby v2 archive size or SHA-256: {archive}")
    with ZipFile(archive) as package:
        if sorted(package.namelist()) != sorted((ASSET / name).as_posix() for name in BINARIES.keys() | TEXT):
            raise ValueError("Unexpected Orange Tabby archive entries")
        for name in needed:
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with package.open((ASSET / name).as_posix()) as source, path.open("xb") as output:
                shutil.copyfileobj(source, output, CHUNK)
            if name in BINARIES and sha256(path) != BINARIES[name]:
                raise ValueError(f"SHA-256 mismatch for {name}")


def install(root, *, check=False, archive=None, force=False):
    root = root.resolve(strict=True)
    destination = root / ASSET
    missing, changed = [], []
    for name in sorted(BINARIES.keys() | TEXT):
        path = destination / name
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Refusing a redirected asset path: {path}")
        if not path.exists():
            missing.append(name)
        elif not path.is_file():
            raise ValueError(f"Expected a regular file: {path}")
        elif name in BINARIES and sha256(path) != BINARIES[name]:
            changed.append(name)

    if changed and (check or not force):
        raise ValueError(f"Modified binaries: {', '.join(changed)}. Back up edits and use --force to replace them.")
    if missing and check:
        raise ValueError(f"Missing: {', '.join(missing)}. Run FetchOrangeTabby.py without --check to install.")
    needed = missing + changed
    if not needed:
        print(f"Orange Tabby v2 ready. Verified {len(BINARIES)} binaries in {destination}")
        return

    # Validate every replacement before touching the scene. Keep staging on the destination volume.
    with tempfile.TemporaryDirectory(prefix=".orange-tabby-", dir=root) as tmp:
        directory = Path(tmp)
        if archive is None:
            archive = directory / "runtime.zip"
            download(archive)
        stage(archive, directory, needed)
        for name in needed:
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            (directory / name).replace(path)
    print(f"Installed {len(needed)} files in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    location = Path(__file__).resolve().parent
    parser.add_argument("--root", type=Path, default=location.parent if location.name == "Tools" else Path.cwd(),
                        help="Metallic repository root (default: parent of Tools, or cwd for a standalone copy)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check installed binaries and text file presence offline")
    mode.add_argument("--archive", type=Path, help="Use a local orange-tabby-v2-runtime.zip instead of downloading")
    parser.add_argument("--force", action="store_true", help="Allow replacement of changed binaries only")
    args = parser.parse_args()
    if args.check and args.force:
        parser.error("--check cannot be used with --force")
    try:
        install(**vars(args))
    except (OSError, HTTPException, ValueError, BadZipFile) as error:
        print(f"Orange Tabby: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
