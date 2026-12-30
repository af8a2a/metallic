#!/usr/bin/env python3
"""Check the Lisbeth GF2 runtime and restore missing or damaged assets from GitHub Releases."""

import argparse
from contextlib import contextmanager
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import time
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "Tools/ToonCharacter/LisbethGF2.release.json"
RELEASES = "https://github.com/af8a2a/metallic/releases/download"
MODEL = "Asset/LookDev/GroomShowcase/LocalCharacters/LisbethGF2"
SCENE = MODEL + ".metallic_scene.json"
REQUIRED = {
    SCENE, MODEL + "/Lisbeth.gltf", MODEL + "/Lisbeth.bin",
    "Asset/Characters/Gemini/Studio.glb", "Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr",
}
CHUNK = 1024 * 1024


def load_release():
    # Trust the version and digests in the checkout, never a downloaded manifest.
    release = json.loads(MANIFEST.read_bytes())
    files = release["files"]
    if not re.fullmatch(r"lisbeth-gf2-v[1-9][0-9]*", release["tag"]) or not REQUIRED.issubset(files):
        raise ValueError(f"Invalid Lisbeth release manifest: {MANIFEST}")
    for name in files:
        if name not in REQUIRED and not re.fullmatch(
            MODEL + r"/(Materials/[A-Za-z0-9_-]+\.material|Textures/[A-Za-z0-9_-]+\.png)", name
        ):
            raise ValueError(f"Unexpected asset path: {name}")
    if len({name.casefold() for name in files}) != len(files):
        raise ValueError("Duplicate asset paths on case-insensitive filesystems")
    for pin in (release, *files.values()):
        if not isinstance(pin["bytes"], int) or pin["bytes"] <= 0 or not re.fullmatch("[0-9a-f]{64}", pin["sha256"]):
            raise ValueError(f"Invalid size or SHA-256 in {MANIFEST}")
    return release


def local_path(root, name):
    path = root / name
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Refusing redirected path: {path}")
    return path


def matches(path, pin):
    try:
        info = path.stat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    if info.st_size != pin["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest() == pin["sha256"]


def incomplete(root, files):
    return [name for name, pin in files.items() if not matches(local_path(root, name), pin)]


def copy_verified(source, path, pin):
    digest = hashlib.sha256()
    remaining = pin["bytes"]
    with path.open("xb") as output:
        for block in iter(lambda: source.read(CHUNK), b""):
            remaining -= len(block)
            if remaining < 0:
                raise ValueError(f"Size limit exceeded: {path.name}")
            output.write(block)
            digest.update(block)
    if remaining or digest.hexdigest() != pin["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch: {path.name}")


def fetch(release, cache, staging):
    name = release["tag"] + "-runtime.zip"
    archive = local_path(cache, name)
    if matches(archive, release):
        print(f"Using verified archive {archive}")
        return archive
    url = f"{RELEASES}/{release['tag']}/{name}"
    print(f"Downloading {url}", flush=True)
    temporary = staging / name
    with urlopen(url, timeout=90) as response:
        copy_verified(response, temporary, release)
    temporary.replace(archive)
    return archive


def stage(archive, staging, files, needed):
    with ZipFile(archive) as package:
        if sorted(package.namelist()) != sorted(files):
            raise ValueError("Unexpected, duplicate or missing runtime ZIP entries")
        for name in needed:
            entry = package.getinfo(name)
            if entry.file_size != files[name]["bytes"] or stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"Invalid archive entry: {name}")
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(entry) as source:
                copy_verified(source, target, files[name])


@contextmanager
def install_lock(cache):
    # Independent build trees share the same checkout. Handles release their
    # locks on close, including after an interrupted build.
    with local_path(cache, "install.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            deadline = time.monotonic() + 300
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for another asset installation") from exc
                    time.sleep(0.25)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def restore(root, release, cache, archive):
    files = release["files"]
    with install_lock(cache), tempfile.TemporaryDirectory(dir=cache, prefix="stage-") as directory:
        needed = incomplete(root, files)
        if not needed:
            return
        staging = Path(directory)
        if archive is None:
            archive = fetch(release, cache, staging)
        elif not matches(archive, release):
            raise ValueError(f"Invalid archive size or SHA-256: {archive}")
        stage(archive, staging, files, needed)

        # Keep local edits recoverable. Never publish a scene before its payloads.
        changed = [name for name in needed if (root / name).exists()]
        if changed:
            backup = Path(tempfile.mkdtemp(dir=cache, prefix="backup-"))
            print(f"Backing up {len(changed)} mismatched files to {backup}", flush=True)
            for name in changed:
                (backup / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_path(root, name), backup / name)
        for name in sorted(needed, key=lambda item: item == SCENE):
            path = local_path(root, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(path)
        print(f"Restored {len(needed)} assets")


def initialize(root, *, check=False, archive=None):
    root = root.resolve(strict=True)
    release = load_release()
    files = release["files"]
    needed = incomplete(root, files)
    if needed and not check:
        cache = local_path(root, ".cache/asset-releases")
        cache.mkdir(parents=True, exist_ok=True)
        restore(root, release, cache, archive)
        needed = incomplete(root, files)
    if needed:
        raise ValueError(f"{len(needed)} missing or mismatched files: {', '.join(needed[:5])}")
    print(f"{release['tag']}: verified {len(files)} assets (SHA-256)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Destination checkout (defaults to this repository)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify offline, without writing or downloading")
    mode.add_argument("--archive", type=Path, help="Use a local release ZIP for offline installation")
    try:
        initialize(**vars(parser.parse_args()))
    except (OSError, HTTPException, ValueError, BadZipFile, KeyError, TypeError) as exc:
        print(f"Asset initialization failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
