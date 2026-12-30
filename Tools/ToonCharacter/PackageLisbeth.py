#!/usr/bin/env python3
"""Build the Lisbeth GF2 runtime ZIP and checkout manifest, without publishing."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[2]
LOCAL = Path("Asset/LookDev/GroomShowcase/LocalCharacters")
CHARACTER = LOCAL / "LisbethGF2"
SCENE = LOCAL / "LisbethGF2.metallic_scene.json"
STUDIO = Path("Asset/Characters/Gemini/Studio.glb")
ENVIRONMENT = Path("Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr")


def runtime_files(root):
    """Follow only this scene's runtime references, never sweep LocalCharacters."""
    def asset(uri, folder, suffix):
        prefix = "asset://" + (CHARACTER / folder).relative_to("Asset").as_posix() + "/"
        if not uri.startswith(prefix) or not re.fullmatch(r"[A-Za-z0-9_-]+" + re.escape(suffix), uri[len(prefix):]):
            raise ValueError(f"Unexpected {folder} reference: {uri}")
        return CHARACTER / folder / uri[len(prefix):]

    def read(path):
        return json.loads((root / path).read_bytes())

    scene = read(SCENE)
    if (scene["sources"] != [{"id": "lisbeth", "path": "LisbethGF2/Lisbeth.gltf"},
                             {"id": "studio", "path": "../../../Characters/Gemini/Studio.glb"}]
            or scene["world"]["environment"]["path"] != "../../WhiteStudio02/white_studio_02_4k.exr"):
        raise ValueError("Unexpected Lisbeth scene sources or environment")
    model = CHARACTER / "Lisbeth.gltf"
    gltf = read(model)
    if [b["uri"] for b in gltf["buffers"]] != ["Lisbeth.bin"] or gltf.get("images"):
        raise ValueError("Unexpected glTF dependencies")
    if [m["name"] for m in gltf["materials"]] != [m["sourceName"] for m in scene["materials"]]:
        raise ValueError("Lisbeth material bindings do not match the glTF")
    paths = {SCENE, model, CHARACTER / "Lisbeth.bin", STUDIO, ENVIRONMENT}
    for override in scene["materials"]:
        binding = override["materialAsset"]
        if binding["root"] != "../../..":
            raise ValueError("Lisbeth material bindings must resolve against the checkout's Asset directory")
        material = asset(binding["uri"], "Materials", ".material")
        paths.add(material)
        instance = read(material)
        if instance["definition"] != "asset://Materials/GF2Toon.materialdef":
            raise ValueError(f"Unexpected material definition: {material}")
        for value in instance["resources"].values():
            paths.add(asset(value["uri"] if isinstance(value, dict) else value, "Textures", ".png"))
    return sorted(paths, key=Path.as_posix)


def write_bundle(root, archive, tag):
    files = {}
    with ZipFile(archive, "x") as bundle:
        for relative in runtime_files(root):
            path = root / relative
            if path.resolve(strict=True) != path or not path.is_file():
                raise ValueError(f"Not a regular asset file: {path}")
            data = path.read_bytes()
            if not data or data.startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"Missing payload or unresolved LFS pointer: {path}")
            name = relative.as_posix()
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
            files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"tag": tag, "bytes": archive.stat().st_size, "sha256": digest.hexdigest(), "files": files}


def package(root, output, tag):
    if not re.fullmatch(r"lisbeth-gf2-v[1-9][0-9]*", tag):
        raise ValueError("Expected a version tag such as lisbeth-gf2-v1")
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"{tag}-runtime.zip"
    checkout = output / "LisbethGF2.release.json"
    if archive.exists() or checkout.exists():
        raise FileExistsError(f"Choose a fresh release directory: {output}")
    # A missing texture or LFS payload must not leave a publishable partial ZIP.
    with tempfile.TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        manifest = write_bundle(root, staging / archive.name, tag)
        (staging / checkout.name).write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        (staging / archive.name).rename(archive)
        (staging / checkout.name).rename(checkout)
    print(f"{archive}: {len(manifest['files'])} files, {manifest['bytes']} bytes, SHA-256 {manifest['sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New release staging directory")
    options = parser.parse_args()
    package(ROOT, options.output, options.tag)
