"""Stage 25N. Weight on the garter leg, with the other forefoot touching the floor."""

import numpy as np
from scipy.spatial.transform import Rotation as R

import BuildGeminiToonDrape as drape
from BuildGeminiToonOutfit import GEMINI, ROOT, read_json, unit, write_json


NAME = "GeminiToonFit_25N"
CLIP = GEMINI / "Animations/GeminiStance.mcanim.bin"
# Gemini's bind pose has identity joint rotations. Work in outfit millimetres.
SUPPORT, FREE = 20, 16
SOLE_FRONT_Z = 166.  # Forward edge of the flat platform in the bind pose.


def aim(rest, target, yaw):
    """Apply the leg twist, then swing the bone onto its solved direction."""
    twist = R.from_euler("y", yaw, degrees=True)
    a, b = twist.apply(unit(rest)), unit(target)
    return R.from_quat(np.r_[np.cross(a, b), 1.+a@b])*twist


def solve_leg(offsets, pelvis, drop, joint, *, x, z, pole, twist, toe, pitch):
    """Solve in the COM's horizontal frame. Feet are specified in world orientation."""
    origin = offsets[1]+pelvis.apply(offsets[joint])+[0., drop, 0.]
    thigh, shin = offsets[joint+1:joint+3]
    ankle = offsets[1]+offsets[joint:joint+3].sum(axis=0)
    foot = R.from_euler("xy", [pitch, toe], degrees=True)
    contact = foot.apply([0., -ankle[1], SOLE_FRONT_Z-ankle[2]])
    goal = np.array([x, -contact[1], z])
    axis = goal-origin
    distance = np.linalg.norm(axis)
    upper, lower = np.linalg.norm(thigh), np.linalg.norm(shin)
    if not abs(upper-lower) < distance < upper+lower:
        raise ValueError(f"Unreachable ankle target for Gemini leg {joint}")
    axis /= distance
    along = (distance**2+thigh@thigh-shin@shin)/(2.*distance)
    hint = R.from_euler("y", pole, degrees=True).apply([0., 0., 1.])
    knee = origin+along*axis+np.sqrt(thigh@thigh-along**2)*unit(hint-axis*(hint@axis))
    femur = aim(thigh, knee-origin, twist)
    tibia = aim(shin, goal-knee, twist)
    return {joint: pelvis.inv()*femur, joint+1: femur.inv()*tibia, joint+2: tibia.inv()*foot}


def pose(bones):
    offsets = np.array([b["restLocalMatrix"] for b in bones]).reshape(-1, 4, 4)[:, :3, 3]*1000.
    pelvis = R.from_euler("zy", [-4., -1.75], degrees=True)
    # Cancel the tilt at the first spine joint to preserve the 25M head and arms.
    rotations = {2: pelvis, 3: pelvis.inv(), **drape.pose()}
    # Solve pelvis height from the planted ankle, leaving 1 mm of extension in reserve.
    x, z = -44., 25.
    hip = offsets[1]+pelvis.apply(offsets[SUPPORT])
    thigh, shin = offsets[SUPPORT+1:SUPPORT+3]
    reach = np.linalg.norm(thigh)+np.linalg.norm(shin)-1.
    height = np.sqrt(reach**2-(x-hip[0])**2-(z-hip[2])**2)
    drop = offsets[1, 1]+offsets[SUPPORT:SUPPORT+3, 1].sum()-hip[1]+height
    rotations.update(solve_leg(offsets, pelvis, drop, SUPPORT, x=x, z=z,
                               pole=3., twist=-5., toe=-5., pitch=0.))
    rotations.update(solve_leg(offsets, pelvis, drop, FREE, x=194., z=-105.,
                               pole=-47., twist=-24.44, toe=-19., pitch=16.))
    return rotations, np.array([-15., drop, 0.])*.001


def build():
    preset = read_json(GEMINI / (drape.NAME+".lookdev_preset.json"))
    bones = read_json(GEMINI / "Gemini.mcchar.json")["skeleton"]["bones"]
    rotations, delta = pose(bones)
    drape.write_clip(bones, rotations, CLIP, com_delta=delta)
    write_json(CLIP.with_suffix(".json"), {
        "name": "GeminiStance", "label": "Gemini / Stance", "category": "Pose",
        "durationSeconds": 1./30, "frameCount": 1, "sampleRateHz": 30, "loopHint": False,
    })
    preset["name"] = "Gemini / Stage 25N / 47%"
    preset["rig"]["animationClipPath"] = CLIP.relative_to(ROOT).as_posix()
    write_json(GEMINI / (NAME+".lookdev_preset.json"), preset)


if __name__ == "__main__":
    build()
