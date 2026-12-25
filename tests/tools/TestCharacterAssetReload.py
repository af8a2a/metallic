"""GPU integration test for HighQualityCharacter --lookdev-session.

Run from the repo root with an existing build and the shipped 25E assets.
All edits are made to disposable copies, including the faulty export case.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
GEMINI = ROOT / "Asset/Characters/Gemini"
TOON = GEMINI / "Toon"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def fixture(directory):
    preset = read(GEMINI / "GeminiToonFit_25E.lookdev_preset.json")
    scene_path = ROOT / preset["wardrobe"]["outfitScenePath"]
    scene = read(scene_path)
    rig_name = scene_path.name.replace(".metallic_scene.json", ".mcrig.json")
    rig = read(scene_path.with_name(rig_name))
    copy = directory / "LocalCharacters"
    copy.mkdir()
    preset["wardrobe"]["outfitScenePath"] = (copy / scene_path.name).as_posix()
    preset["rig"]["posePreset"] = "bind"
    preset["camera"].update(distanceScale=.454, targetHeightOffsetM=.35)
    write(copy / "current.lookdev_preset.json", preset)

    for source in scene["sources"]:
        path = (scene_path.parent / source["path"]).resolve(strict=True)
        if source["id"] == "brooch":
            shutil.copyfile(path, copy / path.name)
            shutil.copyfile(TOON / "GeminiToonFabric.bin", copy / "GeminiToonFabric.bin")
            source["path"] = path.name
        else:
            source["path"] = path.as_posix()
    for m in scene["materials"]:
        binding = m.get("materialAsset")
        if binding:
            root = (scene_path.parent / binding["root"]).resolve(strict=True)
            binding["root"] = copy.as_posix() if m["sourceName"] == "GeminiToonDress_Navy" else root.as_posix()
    for relative in ("Materials/FabricNavy.material", "Materials/ToonFabric.materialdef",
                     "Textures/ToonFabric_Folds.png"):
        target = copy / "Characters/Gemini/Toon" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TOON / relative, target)
    write(copy / scene_path.name, scene)
    rig["mcchar"] = (scene_path.parent / rig["mcchar"]).resolve(strict=True).as_posix()
    for source in rig["sources"]:
        skin = (scene_path.parent / source["skinBinary"]).resolve(strict=True)
        if source["sourceId"] == "brooch":
            shutil.copyfile(skin, copy / skin.name)
            source["skinBinary"] = skin.name
        else:
            source["skinBinary"] = skin.as_posix()
    write(copy / rig_name, rig)
    return copy


def exercise(exe, directory):
    copy = fixture(directory)
    preset = copy / "current.lookdev_preset.json"
    material = copy / "Characters/Gemini/Toon/Materials/FabricNavy.material"
    definition = material.with_name("ToonFabric.materialdef")
    texture = copy / "Characters/Gemini/Toon/Textures/ToonFabric_Folds.png"
    cmd = [exe, "--lumen-dlss", "--lookdev-preset", preset, "--lookdev-session"]
    env = os.environ | {"METALLIC_SMOKE_TEST_FRAMES": "16", "METALLIC_SMOKE_TEST_HIDDEN": "1"}
    startup = None
    if os.name == "nt":
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
    with subprocess.Popen(cmd, cwd=ROOT, env=env, startupinfo=startup, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
        sequence = 0
        reloads = 0
        applied = 0

        def capture(name, *, fails=False, **request):
            nonlocal sequence, reloads, applied
            sequence += 1
            png = copy / (name + ".png")
            request["snapshot"] = str(png)
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            for line in process.stdout:
                if line.startswith("METALLIC_LOOKDEV "):
                    result = json.loads(line.split(" ", 1)[1])
                    assert result["shot"] == sequence and result["ok"] == (not fails), result
                    assert png.is_file() == (not fails), name
                    if fails:
                        print(name, result["error"][:175], flush=True)
                        return
                    with Image.open(png) as frame:
                        assert frame.size == (1920, 1080)
                        return np.array(frame, dtype=np.int16)[:, :, :3]
                if "[CharacterWatch] Reloading " in line:
                    reloads += 1
                if "[CharacterWatch] Applied " in line:
                    applied += 1
                if "[error]" in line or "[warning]" in line:
                    print(line.rstrip(), flush=True)
            raise RuntimeError(f"Renderer stopped before request {name} completed")

        def delta(a, b):
            return float(np.abs(a-b).mean())

        original = capture("initial")
        stats = copy / "repeat.stats.json"
        repeat = capture("repeat", gpuStats=str(stats))
        frames = read(stats)
        assert frames["frameCount"] == len(frames["frames"]) == 16, frames["frameCount"]
        assert all(frame["gpuTimingAvailable"] for frame in frames["frames"])
        noise = delta(original, repeat)
        print("PID", process.pid, "repeat MAE", round(noise, 4), flush=True)

        def compare(name, image, changed=True):
            diff = delta(original, image)
            print(name, "MAE", round(diff, 4), flush=True)
            if changed:
                assert diff > max(.5, 2*noise), f"{name} not visible"
            else:
                assert diff < max(.6, noise+.25), f"{name} did not restore the view"

        old = material.read_bytes()
        mat = read(material)
        mat["valueParameters"]["11"] = [.93, .15, .06, 1.]
        write(material, mat)
        material_view = capture("material")
        compare("same-path material", material_view)
        # Measure the texture response on the actual fabric, excluding pixels
        # outside the material and noisy silhouette edges.
        fabric = (np.abs(original-material_view).max(axis=2) > 55) & (
            np.abs(original-repeat).max(axis=2) <= 3)
        assert fabric.sum() > 1000
        material.write_bytes(old)
        compare("restored", capture("restored"), False)

        old = definition.read_bytes()
        shader = read(definition)
        shader["surfaceProgram"]["closure"]["inputs"]["baseColor"] = [.08, .72, .29, 1.]
        write(definition, shader)
        compare("same-path definition", capture("definition"))
        definition.write_bytes(old)
        compare("restored", capture("shader-restored"), False)

        old = texture.read_bytes()
        shutil.copyfile(TOON / "Textures/DressPearl_LUT.png", texture)
        mapped = capture("texture")
        texture_response = delta(original[fabric], mapped[fabric])
        noise_on_fabric = delta(original[fabric], repeat[fabric])
        print("same-path texture fabric MAE", round(texture_response, 4), "noise", round(noise_on_fabric, 4), flush=True)
        assert texture_response > max(1., noise_on_fabric*3), "texture did not update"
        texture.write_bytes(old)
        compare("restored", capture("texture-restored"), False)

        # Move just the brooch in its external buffer. All JSON and GPU cache
        # paths remain unchanged. Verify the change is local to the chest.
        geometry = copy / "GeminiToonFabric.bin"
        original_bytes = geometry.read_bytes()
        data = bytearray(original_bytes)
        model = read(copy / "GeminiToonBrooch.gltf")
        for mesh in model["meshes"]:
            index = mesh["primitives"][0]["attributes"]["POSITION"]
            accessor = model["accessors"][index]
            offset = model["bufferViews"][accessor["bufferView"]]["byteOffset"]
            xyz = np.frombuffer(data, "<f4", accessor["count"]*3, offset).reshape(-1, 3)
            xyz[:, 0] += .045
        geometry.write_bytes(data)
        moved = capture("binary")
        region = np.s_[290:620, 825:1095]
        print("same-path glTF buffer MAE", round(delta(original[region], moved[region]), 4), flush=True)
        assert delta(original[region], moved[region]) > 1
        geometry.write_bytes(original_bytes)
        compare("restored", capture("buffer-restored"), False)

        assert reloads == 8, f"expected one refresh per edited file, got {reloads}"
        preset.write_bytes(preset.read_bytes())
        capture("identical-preset")
        assert reloads == 8 and applied == 0, "unchanged export reset camera"
        camera = read(preset)
        initial_angle = camera["camera"]["orbitAzimuthOffsetDeg"]
        camera["camera"]["orbitAzimuthOffsetDeg"] = 42
        write(preset, camera)
        turned = capture("camera")
        compare("same-path preset", turned)
        assert reloads == 8 and applied == 1, "camera-only change reloaded geometry"
        forced = capture("forced", reload=True)
        assert reloads == 9, "explicit reload was ignored"
        assert delta(turned, forced) < max(1.5, noise+.5), "camera changed on forced reload"

        preset.write_text("{", encoding="utf-8")
        capture("invalid-preset", fails=True)
        capture("still-invalid", fails=True)
        write(preset, camera)
        assert delta(turned, capture("preset-recovery")) < max(1.5, noise+.5)

        previous = material.read_bytes()
        material.write_text("{", encoding="utf-8")
        capture("incomplete", fails=True)
        material.write_bytes(previous)
        recovered = capture("recovered")
        assert delta(turned, recovered) < max(1.5, noise+.5), "reload lost the last camera"
        skin = copy / "GeminiToonBrooch.mcskin.bin"
        skin_bytes = skin.read_bytes()
        skin.write_bytes(skin_bytes[:64])
        capture("partial-skin", fails=True)
        skin.write_bytes(skin_bytes)
        assert delta(turned, capture("skin-recovery")) < max(1.5, noise+.5)

        # A rejected switch must not displace the active preset or its watch.
        bad = copy / "broken.lookdev_preset.json"
        damaged = copy / "damaged.metallic_scene.json"
        damaged.write_text("{", encoding="utf-8")
        camera["wardrobe"]["outfitScenePath"] = damaged.as_posix()
        write(bad, camera)
        capture("bad-switch", preset=str(bad), fails=True)
        camera = read(preset)
        camera["camera"]["orbitAzimuthOffsetDeg"] = initial_angle
        write(preset, camera)
        compare("after rejected switch", capture("after-switch"), False)
        print(sequence, "requests, camera preserved, recovered after incomplete writes", flush=True)
        process.stdin.close()
        for line in process.stdout:
            if "[error]" in line:
                print(line.rstrip())
        # The deliberately failed request is reflected in the session status.
        assert process.wait(timeout=30) == 1
    print("PASS. All hot reload checks used a single process.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lookdev-reload-", dir=cache) as scratch:
        exercise(args.exe.resolve(strict=True), Path(scratch))
