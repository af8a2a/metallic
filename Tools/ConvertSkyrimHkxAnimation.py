#!/usr/bin/env python3
"""
ConvertSkyrimHkxAnimation.py — Convert Skyrim SE 64-bit Havok (.hkx) character
animations into Metallic's canonical metric binary clip format (.mcanim.bin)
with a companion .mcanim.json metadata sidecar.

Key design guarantees:
  1. Exact Skyrim -> Metallic canonical metric space conversion:
       R_gltf = R_SKY_TO_GLTF @ R_sky @ R_SKY_TO_GLTF.T   ((-X, +Z, +Y), det=+1)
       t_gltf = (R_SKY_TO_GLTF @ t_sky) * skyrimToMeters  (1 / 77.6)
  2. Rest-pose-relative delta retargeting against skeleton_female.hkx:
       q_delta_local = conj(q_hkx_ref_gltf) * q_hkx_anim_gltf
       t_delta_local = t_hkx_anim_gltf - t_hkx_ref_gltf   (only for unlocked bones)
       s_mult_local  = s_hkx_anim / s_hkx_ref
     Preserves XPMSSE / Hands Redone rest hand scales (0.8517) and finger rest
     angles with zero distortion, while mapping 1:1 on all body/limb/spine bones.
  3. Respects hkaSkeleton.lockTranslation (by default only NPC COM [COM ] and
     optional NPC Root [Root] receive animated translation deltas), preventing
     limb stretching or baked exporter pelvis-offset artifacts.
  4. Compact binary layout (MCAN v1): static tracks store 1 sample instead of F,
     unchanged/unmatched weapon/camera/wing tracks are pruned cleanly.

Usage:
  # Convert one .hkx clip:
  python Tools/ConvertSkyrimHkxAnimation.py --hkx <path.hkx> --out-dir <dir> --name Goetia_Idle

  # Convert a curated local OAR starter pack from MO2 for AnnieFullBody:
  python Tools/ConvertSkyrimHkxAnimation.py --batch-curated
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from SkyrimBodyCore import DEFAULT_SKYRIM_TO_METERS, R_SKY_TO_GLTF
from SkyrimHkxCore import HkxAnimationClip, HkxSkeleton, parse_hkx_animation, parse_hkx_skeleton

# ---------------------------------------------------------------------------
# MCAN v1 Binary Format Constants
# ---------------------------------------------------------------------------

MCAN_MAGIC = b"MCAN"
MCAN_VERSION = 1

MCAN_FLAG_LOOPING_HINT = 1 << 0
MCAN_FLAG_ADDITIVE = 1 << 1
MCAN_FLAG_HAS_ROOT_MOTION = 1 << 2
MCAN_FLAG_REST_RELATIVE = 1 << 3

TRACK_FLAG_HAS_ROT = 1 << 0
TRACK_FLAG_ROT_DYNAMIC = 1 << 1
TRACK_FLAG_HAS_POS = 1 << 2
TRACK_FLAG_POS_DYNAMIC = 1 << 3
TRACK_FLAG_HAS_SCALE = 1 << 4
TRACK_FLAG_SCALE_DYNAMIC = 1 << 5
TRACK_FLAG_ROT_REST_RELATIVE = 1 << 6

DEFAULT_SKELETON_HKX = Path(
    r"E:\Crimson Sin\MO2\mods\[前置] - XP32 Maximum Skeleton Special Extended"
    r"\meshes\actors\character\character assets female\skeleton_female.hkx"
)
DEFAULT_MCCHAR_JSON = (
    TOOLS_DIR.parent
    / "Asset"
    / "LookDev"
    / "GroomShowcase"
    / "LocalCharacters"
    / "AnnieFullBody"
    / "AnnieFullBody.mcchar.json"
)
DEFAULT_OUT_DIR = (
    TOOLS_DIR.parent
    / "Asset"
    / "LookDev"
    / "GroomShowcase"
    / "LocalCharacters"
    / "AnnieFullBody"
    / "Animations"
)

# Curated local MO2 OAR female clips covering Idle, Walk/Run, Turn (L/R 90/180), Pose/Wave & Magic
CURATED_OAR_CLIPS: list[dict[str, Any]] = [
    # ---- Idle ----
    {
        "name": "Runway_Idle",
        "label": "Female Runway Idle",
        "category": "Idle",
        "loop": True,
        "rel_hkx": r"[动作 移动] - 女性无甲非战斗走路动作 - CATA Addon - Female Runway Animations\meshes\actors\character\animations\OpenAnimationReplacer\CATA\No armor\female\mt_idle.hkx",
    },
    {
        "name": "Goetia_MageIdle",
        "label": "Goetia Mage Idle",
        "category": "Idle",
        "loop": True,
        "rel_hkx": r"[动作 移动] - 布甲女性走跑 - CATA Addon - Goetia female idle Walk Run\meshes\actors\character\animations\OpenAnimationReplacer\CATA\No armor Mage\female\mt_idle.hkx",
    },
    {
        "name": "Vanargand_Idle",
        "label": "Vanargand II Idle",
        "category": "Idle",
        "loop": True,
        "rel_hkx": r"[动作 移动] - 轻甲女性走跑 - CATA Addon - Vanargand II Female Idle Walk Run\meshes\actors\character\animations\OpenAnimationReplacer\CATA\Light Armor\female\mt_idle.hkx",
    },
    {
        "name": "SVFI_BaseIdle",
        "label": "SVFI Feminine Base Idle",
        "category": "Idle",
        "loop": True,
        "rel_hkx": r"[动作 闲置] - Seamless女性闲置动作 - Seamless Varied Feminine Idles\meshes\actors\character\animations\OpenAnimationReplacer\SDB SVFI\SVFI 1 Base Idle\female\mt_idle.hkx",
    },
    {
        "name": "SQ_Idle",
        "label": "SQ Graceful Clasped Idle",
        "category": "Idle",
        "loop": True,
        "rel_hkx": r"[动作] - SQ女性动作集（玩家专用） - SQ Female Movement Animation OAR Player Only v3\meshes\actors\character\animations\OpenAnimationReplacer\SQ Female movement animation OAR\Move\female\mt_idle.hkx",
    },
    # ---- Walk / Locomotion ----
    {
        "name": "Runway_Walk",
        "label": "Female Runway Walk",
        "category": "Locomotion",
        "loop": True,
        "rel_hkx": r"[动作 移动] - 女性无甲非战斗走路动作 - CATA Addon - Female Runway Animations\meshes\actors\character\animations\OpenAnimationReplacer\CATA\No armor\female\mt_walkforward.hkx",
    },
    {
        "name": "SQ_Walk",
        "label": "SQ Feminine Walk",
        "category": "Locomotion",
        "loop": True,
        "rel_hkx": r"[动作] - SQ女性动作集（玩家专用） - SQ Female Movement Animation OAR Player Only v3\meshes\actors\character\animations\OpenAnimationReplacer\SQ Female movement animation OAR\Move\female\mt_walkforward.hkx",
    },
    {
        "name": "Goetia_MageWalk",
        "label": "Goetia Mage Walk",
        "category": "Locomotion",
        "loop": True,
        "rel_hkx": r"[动作 移动] - 布甲女性走跑 - CATA Addon - Goetia female idle Walk Run\meshes\actors\character\animations\OpenAnimationReplacer\CATA\No armor Mage\female\mt_walkforward.hkx",
    },
    {
        "name": "Vanargand_Walk",
        "label": "Vanargand II Walk",
        "category": "Locomotion",
        "loop": True,
        "rel_hkx": r"[动作 移动] - 轻甲女性走跑 - CATA Addon - Vanargand II Female Idle Walk Run\meshes\actors\character\animations\OpenAnimationReplacer\CATA\Light Armor\female\mt_walkforward.hkx",
    },
    {
        "name": "Goetia_MageRun",
        "label": "Goetia Mage Run",
        "category": "Locomotion",
        "loop": True,
        "rel_hkx": r"[动作 移动] - 布甲女性走跑 - CATA Addon - Goetia female idle Walk Run\meshes\actors\character\animations\OpenAnimationReplacer\CATA\No armor Mage\female\mt_runforward.hkx",
    },
    # ---- Turn (Unarmed Feminine Pivot Steps) ----
    {
        "name": "Turn_Left90",
        "label": "Turn Left 90 deg",
        "category": "Turn",
        "loop": False,
        "turn_yaw_deg": 90.0,
        "rel_hkx": r"[随从] - 暗影不再 - There Is No Umbra - Chapter III\meshes\actors\character\animations\DynamicAnimationReplacer\_CustomConditions\2130083630\female\npc_turnleft90.hkx",
    },
    {
        "name": "Turn_Right90",
        "label": "Turn Right 90 deg",
        "category": "Turn",
        "loop": False,
        "turn_yaw_deg": -90.0,
        "rel_hkx": r"[随从] - 暗影不再 - There Is No Umbra - Chapter III\meshes\actors\character\animations\DynamicAnimationReplacer\_CustomConditions\2130083630\female\npc_turnright90.hkx",
    },
    {
        "name": "Turn_Left180",
        "label": "Turn Left 180 deg",
        "category": "Turn",
        "loop": False,
        "turn_yaw_deg": 180.0,
        "rel_hkx": r"[随从] - 暗影不再 - There Is No Umbra - Chapter III\meshes\actors\character\animations\DynamicAnimationReplacer\_CustomConditions\2130083630\female\npc_turnleft180.hkx",
    },
    {
        "name": "Turn_Right180",
        "label": "Turn Right 180 deg",
        "category": "Turn",
        "loop": False,
        "turn_yaw_deg": -180.0,
        "rel_hkx": r"[随从] - 暗影不再 - There Is No Umbra - Chapter III\meshes\actors\character\animations\DynamicAnimationReplacer\_CustomConditions\2130083630\female\npc_turnright180.hkx",
    },
    # ---- Pose / Gesture ----
    {
        "name": "Ashe_Wave",
        "label": "Friendly Wave Greeting",
        "category": "Pose",
        "loop": False,
        "rel_hkx": r"[随从] - Ashe - Crystal Heart\meshes\actors\character\animations\AsheFireandBlood\MM_Ashe_Wave.hkx",
    },
    {
        "name": "SVFI_BothHandsHip",
        "label": "SVFI Both Hands on Hip",
        "category": "Pose",
        "loop": True,
        "rel_hkx": r"[动作 闲置] - Seamless女性闲置动作 - Seamless Varied Feminine Idles\meshes\actors\character\animations\OpenAnimationReplacer\SDB SVFI\SVFI 2 EXT Both Hands Hip\female\mt_idle.hkx",
    },
    {
        "name": "SVFI_RightHandHip",
        "label": "SVFI Right Hand on Hip",
        "category": "Pose",
        "loop": True,
        "rel_hkx": r"[动作 闲置] - Seamless女性闲置动作 - Seamless Varied Feminine Idles\meshes\actors\character\animations\OpenAnimationReplacer\SDB SVFI\SVFI 3 Right Hand Hip\female\mt_idle.hkx",
    },
    {
        "name": "SVFI_LeftHandHip",
        "label": "SVFI Left Hand on Hip",
        "category": "Pose",
        "loop": True,
        "rel_hkx": r"[动作 闲置] - Seamless女性闲置动作 - Seamless Varied Feminine Idles\meshes\actors\character\animations\OpenAnimationReplacer\SDB SVFI\SVFI 4 Left Hand Hip\female\mt_idle.hkx",
    },
    {
        "name": "SVFI_RightHandBehind",
        "label": "SVFI Right Hand Behind",
        "category": "Pose",
        "loop": True,
        "rel_hkx": r"[动作 闲置] - Seamless女性闲置动作 - Seamless Varied Feminine Idles\meshes\actors\character\animations\OpenAnimationReplacer\SDB SVFI\SVFI 5 Right Hand Behind\female\mt_idle.hkx",
    },
    {
        "name": "SVFI_LeftHandBehind",
        "label": "SVFI Left Hand Behind",
        "category": "Pose",
        "loop": True,
        "rel_hkx": r"[动作 闲置] - Seamless女性闲置动作 - Seamless Varied Feminine Idles\meshes\actors\character\animations\OpenAnimationReplacer\SDB SVFI\SVFI 6 Left Hand Behind\female\mt_idle.hkx",
    },
    {
        "name": "SVFI_RightKick",
        "label": "SVFI Playful Foot Kick",
        "category": "Pose",
        "loop": True,
        "rel_hkx": r"[动作 闲置] - Seamless女性闲置动作 - Seamless Varied Feminine Idles\meshes\actors\character\animations\OpenAnimationReplacer\SDB SVFI\SVFI 7 Right Kick\female\mt_idle.hkx",
    },
    # ---- Magic / Reference ----
    {
        "name": "SpellIdle_Arcane",
        "label": "Arcane Dual-Spell Idle",
        "category": "Magic",
        "loop": True,
        "rel_hkx": r"[动作 施法] - Dynamic Random Spell Idle\meshes\actors\character\animations\OpenAnimationReplacer\Dynamic Random Spell Idle\Base\dualmagic_idle.hkx",
    },
    {
        "name": "SpellIdle_Mystic",
        "label": "Mystic Dual-Spell Idle",
        "category": "Magic",
        "loop": True,
        "rel_hkx": r"[动作 施法] - Dynamic Random Spell Idle\meshes\actors\character\animations\OpenAnimationReplacer\Dynamic Random Spell Idle\Random Idle 1\dualmagic_idle.hkx",
    },
    {
        "name": "RaceMenu_APose",
        "label": "RaceMenu Stand Still (A-Pose)",
        "category": "Reference",
        "loop": True,
        "rel_hkx": r"[动作] - 捏脸站定动画-Stand still in RaceMenu OAR A-pose\meshes\actors\character\animations\OpenAnimationReplacer\Stand\Still\Female\mt_idle.hkx",
    },
]


# ---------------------------------------------------------------------------
# Quaternion Math (x, y, z, w)
# ---------------------------------------------------------------------------

def quat_sky_to_gltf(q_sky: np.ndarray) -> np.ndarray:
    """Convert right-handed Skyrim quaternion (..., 4) (x,y,z,w) to Metallic glTF (-X, +Z, +Y).

    Since R_SKY_TO_GLTF is a proper rotation (det = +1) mapping axis v_sky -> (-vx, vz, vy),
    an axis-angle rotation (axis, theta) conjugates to (R_SKY_TO_GLTF @ axis, theta), so
    q_gltf = (-qx, qz, qy, qw)!
    """
    q = np.asarray(q_sky, dtype=np.float64)
    out = np.empty_like(q)
    out[..., 0] = -q[..., 0]
    out[..., 1] = q[..., 2]
    out[..., 2] = q[..., 1]
    out[..., 3] = q[..., 3]
    nrm = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(nrm, 1e-12)


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., :3] = -out[..., :3]
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.float64)
    out[..., 0] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 1] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 2] = aw * bz + ax * by - ay * bx + az * bw
    out[..., 3] = aw * bw - ax * bx - ay * by - az * bz
    return out


def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def ensure_quat_continuity(qs: np.ndarray) -> np.ndarray:
    """Flip quaternion signs frame-to-frame so consecutive dot products are >= 0."""
    out = qs.copy()
    if len(out) > 0 and out[0, 3] < 0.0:
        out[0] = -out[0]
    for f in range(1, len(out)):
        if float(np.dot(out[f - 1], out[f])) < 0.0:
            out[f] = -out[f]
    return out


def _align(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


# ---------------------------------------------------------------------------
# Conversion Pipeline
# ---------------------------------------------------------------------------

def convert_hkx_to_mcanim(
    hkx_path: Path,
    skeleton: HkxSkeleton,
    out_dir: Path,
    clip_name: str,
    display_label: str = "",
    category: str = "OAR",
    loop_hint: bool = True,
    turn_yaw_deg: float = 0.0,
    skyrim_to_meters: float = DEFAULT_SKYRIM_TO_METERS,
    allowed_bone_names: set[str] | None = None,
    strip_root_horizontal_drift: bool = True,
    include_scale_tracks: bool = False,
) -> dict[str, Any]:
    clip: HkxAnimationClip = parse_hkx_animation(hkx_path)
    nframes = clip.frame_count
    nb_skel = len(skeleton.bone_names)

    # Identify unlocked translation bones (typically NPC COM [COM ] and NPC Root [Root])
    # Always allow COM translation; avoid unlocked non-anatomical item/wing bones if filtered out.
    unlocked_trans_names = {
        skeleton.bone_names[i]
        for i in range(nb_skel)
        if not skeleton.lock_translation[i]
    }
    unlocked_trans_names.add("NPC COM [COM ]")

    # Convert reference pose quaternions and positions to Metallic metric glTF space
    ref_rot_gltf = quat_sky_to_gltf(skeleton.ref_rot)
    ref_pos_gltf = (skeleton.ref_pos @ R_SKY_TO_GLTF.T) * float(skyrim_to_meters)

    # Also compute rest ankle height in meters for ground-contact reference
    ankle_y_rest = 0.0785
    try:
        lfoot_i = skeleton.bone_names.index("NPC L Foot [Lft ]")
        W_rest = [np.eye(4, dtype=np.float64) for _ in range(nb_skel)]
        for i in range(nb_skel):
            M = np.eye(4, dtype=np.float64)
            M[:3, :3] = quat_to_mat3(ref_rot_gltf[i])
            M[:3, 3] = ref_pos_gltf[i]
            p = skeleton.parent_indices[i]
            W_rest[i] = W_rest[p] @ M if p >= 0 else M
        ankle_y_rest = float(W_rest[lfoot_i][1, 3])
    except ValueError:
        pass

    track_records: list[dict[str, Any]] = []
    rot_chunks: list[np.ndarray] = []
    pos_chunks: list[np.ndarray] = []
    scl_chunks: list[np.ndarray] = []
    rot_cursor = 0
    pos_cursor = 0
    scl_cursor = 0

    com_y_min = 0.0
    com_y_max = 0.0
    max_frame_step_deg = 0.0
    dynamic_rot_tracks = 0
    static_rot_tracks = 0

    for t in range(clip.track_count):
        bone_idx = clip.track_to_bone[t] if t < len(clip.track_to_bone) else t
        if bone_idx < 0 or bone_idx >= nb_skel:
            continue
        bname = skeleton.bone_names[bone_idx]
        if allowed_bone_names is not None and bname not in allowed_bone_names:
            continue

        tflags = 0
        rot_start = 0
        pos_start = 0
        scl_start = 0

        # ---- Rotation (rest-pose-relative delta quaternion in Metallic bone-local space) ----
        if clip.rot_animated[t]:
            q_anim_g = quat_sky_to_gltf(clip.rot[:, t, :])
            if clip.blend_hint == 1:
                # Additive clip already stores delta rotation directly
                q_delta = q_anim_g
            else:
                q_ref_inv = quat_conj(ref_rot_gltf[bone_idx])
                q_delta = quat_mul(q_ref_inv[None, :], q_anim_g)
                q_delta /= np.maximum(np.linalg.norm(q_delta, axis=-1, keepdims=True), 1e-12)
            q_delta = ensure_quat_continuity(q_delta)

            # Check whether this track actually deviates from identity (|w| < 1 - eps)
            max_ang_err = float(np.max(1.0 - np.abs(q_delta[:, 3])))
            if max_ang_err > 1e-7:
                tflags |= TRACK_FLAG_HAS_ROT | TRACK_FLAG_ROT_REST_RELATIVE
                # Check if static across all frames
                q0 = q_delta[0]
                frame_spread = float(np.max(1.0 - np.abs(np.sum(q_delta * q0[None, :], axis=-1))))
                if frame_spread <= 1e-7 or nframes == 1:
                    rot_start = rot_cursor
                    rot_chunks.append(q0.astype(np.float32).reshape(1, 4))
                    rot_cursor += 1
                    static_rot_tracks += 1
                else:
                    tflags |= TRACK_FLAG_ROT_DYNAMIC
                    rot_start = rot_cursor
                    rot_chunks.append(q_delta.astype(np.float32))
                    rot_cursor += nframes
                    dynamic_rot_tracks += 1
                    step_dots = np.clip(np.abs(np.sum(q_delta[1:] * q_delta[:-1], axis=-1)), 0.0, 1.0)
                    step_deg = float(np.max(2.0 * np.degrees(np.arccos(step_dots))))
                    max_frame_step_deg = max(max_frame_step_deg, step_deg)

        # ---- Translation (unlocked bones only, stored as delta in Metallic meters) ----
        if clip.pos_animated[t] and bname in unlocked_trans_names:
            p_anim_g = (clip.pos[:, t, :] @ R_SKY_TO_GLTF.T) * float(skyrim_to_meters)
            if clip.blend_hint == 1:
                p_delta = p_anim_g
            else:
                p_delta = p_anim_g - ref_pos_gltf[bone_idx][None, :]

            if strip_root_horizontal_drift and bname == "NPC Root [Root]":
                p_delta[:, 0] = 0.0
                p_delta[:, 2] = 0.0

            if bname == "NPC COM [COM ]":
                com_y_min = float(np.min(p_delta[:, 1]))
                com_y_max = float(np.max(p_delta[:, 1]))

            if float(np.max(np.abs(p_delta))) > 1e-5:
                tflags |= TRACK_FLAG_HAS_POS
                spread = float(np.max(np.abs(p_delta - p_delta[0:1])))
                if spread <= 1e-5 or nframes == 1:
                    pos_start = pos_cursor
                    pos_chunks.append(p_delta[0:1].astype(np.float32))
                    pos_cursor += 1
                else:
                    tflags |= TRACK_FLAG_POS_DYNAMIC
                    pos_start = pos_cursor
                    pos_chunks.append(p_delta.astype(np.float32))
                    pos_cursor += nframes

        # ---- Scale (ignored by default for Skyrim humanoid rigs) ----
        # Skyrim SE preserves skeleton_female.nif rest scales (e.g. 0.8517 on NPC L/R Hand);
        # Blender-authored OAR .hkx files often write unit scale (1.0) which would otherwise
        # create a 1.174x scale ratio vs skeleton_female.hkx and break rigid DQS skinning.
        if include_scale_tracks and clip.scale_animated[t]:
            ref_s = np.where(np.abs(skeleton.ref_scale[bone_idx]) > 1e-5, skeleton.ref_scale[bone_idx], 1.0)
            s_mult = clip.scale[:, t, :] / ref_s[None, :]
            if float(np.max(np.abs(s_mult - 1.0))) > 1e-4:
                tflags |= TRACK_FLAG_HAS_SCALE
                spread = float(np.max(np.abs(s_mult - s_mult[0:1])))
                if spread <= 1e-4 or nframes == 1:
                    scl_start = scl_cursor
                    scl_chunks.append(s_mult[0:1].astype(np.float32))
                    scl_cursor += 1
                else:
                    tflags |= TRACK_FLAG_SCALE_DYNAMIC
                    scl_start = scl_cursor
                    scl_chunks.append(s_mult.astype(np.float32))
                    scl_cursor += nframes

        if tflags != 0:
            track_records.append(
                {
                    "name": bname,
                    "flags": tflags,
                    "rotStart": rot_start,
                    "posStart": pos_start,
                    "sclStart": scl_start,
                }
            )

    # Assemble binary blobs
    name_blob = bytearray()
    track_descs = bytearray()
    for rec in track_records:
        nb = rec["name"].encode("utf-8")
        nm_off = len(name_blob)
        name_blob.extend(nb)
        name_blob.append(0)
        track_descs.extend(
            struct.pack(
                "<8I",
                nm_off,
                len(nb),
                rec["flags"],
                rec["rotStart"],
                rec["posStart"],
                rec["sclStart"],
                0,
                0,
            )
        )

    rot_bytes = np.concatenate(rot_chunks, axis=0).astype("<f4").tobytes() if rot_chunks else b""
    pos_bytes = np.concatenate(pos_chunks, axis=0).astype("<f4").tobytes() if pos_chunks else b""
    scl_bytes = np.concatenate(scl_chunks, axis=0).astype("<f4").tobytes() if scl_chunks else b""

    header_size = 64
    track_desc_offset = header_size
    bone_name_offset = _align(track_desc_offset + len(track_descs), 16)
    rot_data_offset = _align(bone_name_offset + len(name_blob), 16)
    pos_data_offset = _align(rot_data_offset + len(rot_bytes), 16)
    scl_data_offset = _align(pos_data_offset + len(pos_bytes), 16)
    root_motion_offset = 0

    mcan_flags = MCAN_FLAG_REST_RELATIVE
    if loop_hint:
        mcan_flags |= MCAN_FLAG_LOOPING_HINT
    if clip.blend_hint == 1:
        mcan_flags |= MCAN_FLAG_ADDITIVE

    sample_rate = (1.0 / clip.frame_duration) if clip.frame_duration > 1e-6 else (
        (nframes - 1) / max(clip.duration, 1e-4)
    )

    header = struct.pack(
        "<4s4I3f8I",
        MCAN_MAGIC,
        MCAN_VERSION,
        mcan_flags,
        nframes,
        len(track_records),
        float(clip.duration),
        float(sample_rate),
        float(ankle_y_rest),
        len(name_blob),
        track_desc_offset,
        bone_name_offset,
        rot_data_offset,
        pos_data_offset,
        scl_data_offset,
        root_motion_offset,
        0,
    )
    assert len(header) == header_size

    out_buf = bytearray(scl_data_offset + len(scl_bytes))
    out_buf[0:header_size] = header
    out_buf[track_desc_offset : track_desc_offset + len(track_descs)] = track_descs
    out_buf[bone_name_offset : bone_name_offset + len(name_blob)] = name_blob
    out_buf[rot_data_offset : rot_data_offset + len(rot_bytes)] = rot_bytes
    out_buf[pos_data_offset : pos_data_offset + len(pos_bytes)] = pos_bytes
    out_buf[scl_data_offset : scl_data_offset + len(scl_bytes)] = scl_bytes

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{clip_name}.mcanim.bin"
    json_path = out_dir / f"{clip_name}.mcanim.json"
    bin_path.write_bytes(bytes(out_buf))

    meta: dict[str, Any] = {
        "schema": "Metallic.CharacterAnimationClip",
        "version": MCAN_VERSION,
        "name": clip_name,
        "label": display_label or clip_name.replace("_", " "),
        "category": category,
        "binaryFile": bin_path.name,
        "sourceHkx": str(hkx_path),
        "sourceClass": clip.class_name,
        "sourceSkeleton": clip.original_skeleton_name,
        "durationSeconds": round(float(clip.duration), 5),
        "sampleRateHz": round(float(sample_rate), 3),
        "frameCount": int(nframes),
        "trackCount": len(track_records),
        "dynamicRotTracks": dynamic_rot_tracks,
        "staticRotTracks": static_rot_tracks,
        "loop": bool(loop_hint),
        "turnYawDeg": round(float(turn_yaw_deg), 2),
        "additive": bool(clip.blend_hint == 1),
        "restRelative": True,
        "ankleYRestMeters": round(float(ankle_y_rest), 5),
        "comDeltaYRangeMeters": [round(com_y_min, 5), round(com_y_max, 5)],
        "maxFrameStepDeg": round(max_frame_step_deg, 3),
        "binarySizeBytes": len(out_buf),
        "quantization": clip.quantization_summary,
    }
    json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def load_mcchar_bone_names(mcchar_path: Path) -> set[str] | None:
    if not mcchar_path.exists():
        return None
    doc = json.loads(mcchar_path.read_text(encoding="utf-8"))
    bones = doc.get("skeleton", {}).get("bones", [])
    return {str(b["name"]) for b in bones if "name" in b}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert Skyrim SE 64-bit .hkx animations to Metallic .mcanim.bin clips."
    )
    parser.add_argument("--hkx", type=Path, help="Input Skyrim SE .hkx animation file.")
    parser.add_argument("--name", type=str, help="Output clip base name (without extension).")
    parser.add_argument("--label", type=str, default="", help="Human-friendly display label.")
    parser.add_argument("--category", type=str, default="OAR", help="Animation category tag.")
    parser.add_argument("--no-loop", action="store_true", help="Mark clip as non-looping.")
    parser.add_argument("--skeleton-hkx", type=Path, default=DEFAULT_SKELETON_HKX, help="XPMSSE skeleton_female.hkx.")
    parser.add_argument("--mcchar", type=Path, default=DEFAULT_MCCHAR_JSON, help="Optional .mcchar.json to prune non-rig tracks.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for .mcanim.bin/.json.")
    parser.add_argument("--mods-root", type=Path, default=Path(r"E:\Crimson Sin\MO2\mods"), help="MO2 mods root for --batch-curated.")
    parser.add_argument("--batch-curated", action="store_true", help="Convert all curated local MO2 OAR female clips (Idle/Walk/Turn/Pose/Magic).")
    parser.add_argument("--batch-dir", type=Path, help="Recursively batch-convert all .hkx files inside a directory.")
    parser.add_argument("--batch-prefix", type=str, default="", help="Optional name prefix for --batch-dir outputs.")
    parser.add_argument("--turn-yaw-deg", type=float, default=0.0, help="Optional root heading yaw sweep hint (deg) for single-clip Turn conversions.")
    parser.add_argument("--no-prune", action="store_true", help="Keep all skeleton bones instead of pruning to .mcchar.json.")
    parser.add_argument("--include-scale", action="store_true", help="Export animated bone scale multipliers (off by default for Skyrim humanoid rigs).")
    args = parser.parse_args()

    if not args.skeleton_hkx.exists():
        print(f"ERROR: Skeleton HKX not found: {args.skeleton_hkx}", file=sys.stderr)
        return 1

    skeleton = parse_hkx_skeleton(args.skeleton_hkx)
    allowed_bones = None if args.no_prune else load_mcchar_bone_names(args.mcchar)
    print(
        f"[HKX] Loaded skeleton '{skeleton.name}' ({len(skeleton.bone_names)} bones); "
        f"target filter={len(allowed_bones) if allowed_bones else 'ALL'}"
    )

    jobs: list[dict[str, Any]] = []
    if args.batch_curated:
        for entry in CURATED_OAR_CLIPS:
            p = args.mods_root / entry["rel_hkx"]
            if not p.exists():
                print(f"[WARN] Skipping missing curated clip: {p}")
                continue
            jobs.append(
                {
                    "hkx": p,
                    "name": entry["name"],
                    "label": entry["label"],
                    "category": entry["category"],
                    "loop": entry["loop"],
                    "turn_yaw_deg": float(entry.get("turn_yaw_deg", 0.0)),
                }
            )
    elif args.batch_dir is not None:
        if not args.batch_dir.is_dir():
            print(f"ERROR: Batch directory not found: {args.batch_dir}", file=sys.stderr)
            return 1
        seen_names: set[str] = set()
        for p in sorted(args.batch_dir.rglob("*.hkx")):
            stem = p.stem
            low = stem.lower()
            inferred_cat = args.category if args.category != "OAR" else (
                "Turn" if "turn" in low else
                ("Locomotion" if ("walk" in low or "run" in low or "sprint" in low) else
                 ("Idle" if "idle" in low else "Pose"))
            )
            inferred_loop = (not args.no_loop) and (inferred_cat != "Turn")
            inferred_yaw = 0.0
            if "turnleft180" in low:
                inferred_yaw = 180.0
            elif "turnright180" in low:
                inferred_yaw = -180.0
            elif "turnleft90" in low:
                inferred_yaw = 90.0
            elif "turnright90" in low:
                inferred_yaw = -90.0
            elif "turnleft60" in low:
                inferred_yaw = 60.0
            elif "turnright60" in low:
                inferred_yaw = -60.0
            base_name = f"{args.batch_prefix}{stem}" if args.batch_prefix else stem
            out_name = base_name
            suffix = 2
            while out_name.lower() in seen_names:
                out_name = f"{base_name}_{suffix}"
                suffix += 1
            seen_names.add(out_name.lower())
            jobs.append(
                {
                    "hkx": p,
                    "name": out_name,
                    "label": out_name.replace("_", " "),
                    "category": inferred_cat,
                    "loop": inferred_loop,
                    "turn_yaw_deg": inferred_yaw,
                }
            )
    elif args.hkx is not None:
        if not args.hkx.exists():
            print(f"ERROR: Input HKX not found: {args.hkx}", file=sys.stderr)
            return 1
        jobs.append(
            {
                "hkx": args.hkx,
                "name": args.name or args.hkx.stem,
                "label": args.label,
                "category": args.category,
                "loop": not args.no_loop,
                "turn_yaw_deg": float(args.turn_yaw_deg),
            }
        )
    else:
        parser.print_help()
        return 1

    manifest: list[dict[str, Any]] = []
    for job in jobs:
        meta = convert_hkx_to_mcanim(
            hkx_path=job["hkx"],
            skeleton=skeleton,
            out_dir=args.out_dir,
            clip_name=job["name"],
            display_label=job["label"],
            category=job["category"],
            loop_hint=job["loop"],
            turn_yaw_deg=job["turn_yaw_deg"],
            allowed_bone_names=allowed_bones,
            include_scale_tracks=args.include_scale,
        )
        manifest.append(meta)
        print(
            f"  [OK] {meta['name']:22s} | {meta['category']:10s} | {meta['durationSeconds']:5.2f}s @ {meta['sampleRateHz']:4.1f}Hz "
            f"({meta['frameCount']:4d}f) | {meta['trackCount']:2d} trk ({meta['dynamicRotTracks']:2d} dyn) | "
            f"COM_dY=[{meta['comDeltaYRangeMeters'][0]:+.3f},{meta['comDeltaYRangeMeters'][1]:+.3f}]m | "
            f"maxStep={meta['maxFrameStepDeg']:5.2f}deg | {meta['binarySizeBytes']/1024.0:6.1f} KB"
        )

    if len(manifest) > 1:
        manifest_path = args.out_dir / "AnimationsManifest.json"
        manifest_doc = {
            "schema": "Metallic.CharacterAnimationLibrary",
            "version": MCAN_VERSION,
            "clipCount": len(manifest),
            "clips": [
                {
                    "name": m["name"],
                    "label": m["label"],
                    "category": m["category"],
                    "binaryFile": m["binaryFile"],
                    "durationSeconds": m["durationSeconds"],
                    "frameCount": m["frameCount"],
                    "loop": m["loop"],
                    "turnYawDeg": m.get("turnYawDeg", 0.0),
                }
                for m in manifest
            ],
        }
        manifest_path.write_text(json.dumps(manifest_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[HKX] Wrote library manifest -> {manifest_path}")

    print(f"[HKX] Converted {len(manifest)} animation clip(s) -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
