"""Stage 25M. A static arm pose and a gravity-adjusted cut for the 25L bells."""

import struct

import numpy as np
from scipy.spatial.transform import Rotation as R

import BuildGeminiToonBell as bell
import BuildGeminiToonDress as dress
import BuildGeminiToonRibbon as ribbon
from BuildGeminiToonOutfit import GEMINI, ROOT, SCENES, SOURCE, TOON, read_json, unit, write_json
from BuildGeminiToonShape import ramp


NAME = "GeminiToonFit_25M"
DRAPE = "GeminiToonDrape"
CLIP = GEMINI / "Animations/GeminiDrape.mcanim.bin"


def pose():
    # Angles in degrees. Arm and elbow adduction are cumulative from bind.
    # Unwind part of the existing forward bend, keeping the palms relaxed.
    result = {}
    for side, first in ((1, 8), (-1, 12)):
        arm, elbow, bend, pitch, twist, hand, tilt, clav = (
            (22., 22.5, 18., 0., 1., 8., 7., 2.) if side == 1 else
            (21., 23., 21., .25, -1., 9., 5., 1.75))
        result[first] = R.from_euler("z", -side*clav, degrees=True)
        result[first+1] = R.from_euler("zx", [-side*(arm-clav), pitch], degrees=True)
        result[first+2] = R.from_euler("zxy", [-side*(elbow-arm), bend, side*twist], degrees=True)
        result[first+3] = R.from_euler("zx", [side*hand, tilt], degrees=True)
    return result


def write_clip(bones, rotations, path, *, com_delta=None):
    """Single-frame MCAN with rest-relative XYZW rotations and optional COM translation."""
    # MCAN v1 header flag 8 = rest-relative. Track 0x41 = static local rotation.
    names, tracks, keys = bytearray(), bytearray(), bytearray()

    def track(joint, mask, key):
        name = bones[joint]["name"].encode("utf-8")
        tracks.extend(struct.pack("<8I", len(names), len(name), mask, key, 0, 0, 0, 0))
        names.extend(name+b"\0")

    translation = b""
    if com_delta is not None:
        track(1, 0x04, 0)  # Static local translation, in metres.
        translation = struct.pack("<3f", *com_delta)
    for i, (joint, rot) in enumerate(rotations.items()):
        track(joint, 0x41, i)
        keys.extend(struct.pack("<4f", *rot.as_quat()))
    name_start = 64+len(tracks)
    key_start = (name_start+len(names)+15) & ~15
    end = key_start+len(keys)
    header = struct.pack("<4s4I3f8I", b"MCAN", 1, 8, 1, len(tracks)//32, 1./30, 30., 0.,
                         len(names), 64, name_start, key_start, end, end+len(translation), 0, 0)
    path.write_bytes((header+tracks+names).ljust(key_start, b"\0")+keys+translation)


def drape(cloth, border, folds, lining, dark):
    """Bias the hem towards the front of the wrist. Coordinates in mm before mirroring."""
    for panel in (cloth, border, folds, lining):
        x, y, z = panel[..., :3].copy().transpose(2, 0, 1)
        # Fold the back of the bell up while extending the palm-side corner.
        # Keep the fitted sleeve cap fixed and ease out over the inner facing.
        free = ramp(377., 548., x)*ramp(1140., 1080., y)
        tail = ramp(1015., 813., y)
        back = ramp(220., 130., z)
        pull = ramp(550., 680., x)
        panel[..., 0] += free*(16.-43.*tail)
        panel[..., 1] += free*(.74*(99.-z)+20.*tail+25.*pull)
        panel[..., 2] += free*(29.*tail-14.)*back+18.*pull
        # Round the elbow just enough to clear the straight inner sleeve.
        panel[..., 0] += 9.*ramp(370., 463., x)*ramp(508., 460., x)*ramp(1130., 1080., y)
    dark[-1] = lining[0]
    # Leave room for the return to fold behind the ivory when the elbow bends.
    normal = unit(folds[0, :, :3]-lining[-4, :, :3])
    lining[-3, :, :3] -= 1.5*normal
    lining[-2, :, :3] -= 0.8*normal


def pendant(g, point, mount, sign, scale, *, front):
    """Build the chain on the plumb line, then undo the corner's blended rotation."""
    rotations = pose()
    root = 8 if sign == 1 else 12
    arm = rotations[root]*rotations[root+1]
    forearm = arm*rotations[root+2]
    # Every link uses the two corner influences. The rotation is the
    # normalized real quaternion of the same DQ blend as the sleeve.
    q = mount[1][0]*arm.as_quat()+mount[1][1]*forearm.as_quat()
    inverse = R.from_quat(q).inv()
    ornament = ribbon.Ribbon()
    length = 56.*scale
    dress.chain(ornament, lambda t: t[:, None]*[0., -length, 0.],
                mount, 11.*scale, 1.75*scale)
    facing = (.64*sign, 0., 1. if front else -1.)
    dress.plaque(ornament, [0., -.21*length, 0.], scale*np.array([12, 14]), mount, facing, pendant=True)
    dress.plaque(ornament, [0., -length-36.*scale, 0.], scale*np.array([30, 38]), mount, facing,
                 point=.42, pendant=True)
    for color, parts in ornament.groups.items():
        for p, f, j, w, n in parts:
            g.add(color, point+inverse.apply(p), f, (j, w), normal=inverse.apply(n))


def build():
    preset = read_json(GEMINI / (bell.NAME+".lookdev_preset.json"))
    scene = read_json(SCENES / (bell.NAME+".metallic_scene.json"))
    rig = read_json(SCENES / (bell.NAME+".mcrig.json"))
    layer, = (s for s in scene["sources"] if s["id"] == "bell")
    skin, = (s for s in rig["sources"] if s["sourceId"] == "bell")
    credit = read_json(SCENES / layer["path"])["asset"]["copyright"]
    payload = bytearray()
    pattern = bell.pattern(dress.pattern().groups, drape=drape, pendant=pendant)
    materials = {k: "Bell"+k for k in ("Navy", "Ivory", "Violet", "Lining")}
    doc, weights, entries, draws = ribbon.garment_meshes(payload, credit, pattern, "bell", materials)
    # Both stages use the same vertex order, material slots and rig offsets.
    if entries != skin["meshes"] or (SCENES / skin["skinBinary"]).read_bytes() != weights:
        raise ValueError("25M must retain the 25L bell bindings")
    if draws != [m for m in scene["materials"] if m["sourceId"] == "bell"]:
        raise ValueError("25M must retain the 25L bell material mapping")
    doc["asset"]["generator"] = "Metallic / Tools/BuildGeminiToonDrape.py"
    doc["buffers"].append({"uri": DRAPE+".bin", "byteLength": len(payload)})
    (TOON / (DRAPE+".bin")).write_bytes(payload)
    write_json(TOON / (DRAPE+".gltf"), doc)
    layer["path"] = SOURCE+DRAPE+".gltf"
    path = SCENES / (NAME+".metallic_scene.json")
    write_json(SCENES / (NAME+".mcrig.json"), rig)
    write_json(path, scene)

    bones = read_json(GEMINI / "Gemini.mcchar.json")["skeleton"]["bones"]
    write_clip(bones, pose(), CLIP)
    write_json(CLIP.with_suffix(".json"), {
        "name": "GeminiDrape", "label": "Gemini / Drape", "category": "Pose",
        "durationSeconds": 1./30, "frameCount": 1, "sampleRateHz": 30, "loopHint": False,
    })
    preset["name"] = "Gemini / Stage 25M / 47%"
    preset["wardrobe"]["outfitScenePath"] = path.relative_to(ROOT).as_posix()
    preset["rig"].update(posePreset="clip", clipLoop=False, ozzAnimationEnabled=False,
                         animationClipPath=CLIP.relative_to(ROOT).as_posix())
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
