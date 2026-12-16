#!/usr/bin/env python3
"""
BuildSkyrimMotionDatabase.py — M6.2 Offline Motion Matching Asset & Feature Database Builder.

Builds Metallic's implementation-agnostic Motion Matching database (.mcmdb.bin + .mcmdb.json)
and companion .mcanim.bin clips from local Skyrim SE 64-bit .hkx locomotion packs:
  - SQ Female Movement OAR (Complete 8-way Walk + 8-way Run + Idle)
  - Female Runway (Style 1: Runway Walk/Run/Idle)
  - Goetia Female + Sprint (Style 2: Arcane Walk/Run/Sprint/Idle)
  - Vanargand II Female + Sprint (Style 3: Agile Walk/Run/Sprint/Idle)
  - Leviathan II Female + Sprint (Style 4: Heroic Walk/Run/Sprint/Idle)
  - Unarmed Feminine Pivot Turns (L/R 90 deg, L/R 180 deg)
  - Dynamic Dodge V4 (8-way agile step dodges)

Key guarantees:
  1. Exact World-Space YZ-Plane Mirror Augmentation (M = diag(-1, +1, +1)) with partner L/R
     bone swapping and rest-relative local rotation recovery (<0.05 mm symmetry on XPMSSE),
     doubling directional & opposite-lead-foot phase coverage with zero bone-roll distortion.
  2. Forward-Kinematics Virtual Root Trajectory Extraction on AnnieFullBody's exact metric
     skeleton: estimates physically calibrated stride speed from mid-stance grounded foot
     back-sweep, builds curved/straight/turn/dodge virtual root trajectories, and extracts
     standardized 27-D Orangeduck/Ubisoft features (identical to M6.1 MotionControlQuery!):
       [0..5]   Future Trajectory Positions XZ (+0.20s, +0.40s, +0.60s) in root-local frame
       [6..11]  Future Trajectory Facing XZ    (+0.20s, +0.40s, +0.60s) in root-local frame
       [12..14] Left Foot Position  (x, y, z)  in root-local frame
       [15..17] Right Foot Position (x, y, z)  in root-local frame
       [18..20] Left Foot Velocity  (vx,vy,vz) in root-local frame
       [21..23] Right Foot Velocity (vx,vy,vz) in root-local frame
       [24..26] Hip (Pelvis/COM) Velocity (vx,vy,vz) in root-local frame
  3. Z-score per-dimension standardization + 28-float SIMD-padded layout + 2-level
     hierarchical AABB bounds tree (Small=16 frames, Large=64 frames) for <35 us SSE2 search.
  4. Unified MCDB v1 binary format shared across M6.2 Skyrim, M6.3 100STYLE BVH, and M6.4 LMM.

Usage:
  python Tools/BuildSkyrimMotionDatabase.py
  python Tools/BuildSkyrimMotionDatabase.py --no-mirror --no-dodge
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ConvertSkyrimHkxAnimation import (
    DEFAULT_MCCHAR_JSON,
    DEFAULT_SKELETON_HKX,
    MCAN_FLAG_ADDITIVE,
    MCAN_FLAG_LOOPING_HINT,
    MCAN_FLAG_REST_RELATIVE,
    MCAN_MAGIC,
    MCAN_VERSION,
    TRACK_FLAG_HAS_POS,
    TRACK_FLAG_HAS_ROT,
    TRACK_FLAG_POS_DYNAMIC,
    TRACK_FLAG_ROT_DYNAMIC,
    TRACK_FLAG_ROT_REST_RELATIVE,
    _align,
    ensure_quat_continuity,
    quat_conj,
    quat_mul,
    quat_sky_to_gltf,
)
from SkyrimBodyCore import DEFAULT_SKYRIM_TO_METERS, R_SKY_TO_GLTF
from SkyrimHkxCore import HkxAnimationClip, HkxSkeleton, parse_hkx_animation, parse_hkx_skeleton

# ---------------------------------------------------------------------------
# MCDB v1 Binary Constants (must match CharacterMotionMatching.h verbatim!)
# ---------------------------------------------------------------------------

MCDB_MAGIC = b"MCDB"
MCDB_VERSION = 1
MCDB_RAW_DIM = 27
MCDB_PADDED_DIM = 28  # 7 x __m128 SIMD lanes
MCDB_SMALL_BLOCK = 16
MCDB_LARGE_BLOCK = 64
MCDB_SAMPLE_HZ = 60.0
MCDB_HORIZONS = (0.20, 0.40, 0.60)

STYLE_SQ = 0
STYLE_RUNWAY = 1
STYLE_GOETIA = 2
STYLE_VANARGAND = 3
STYLE_LEVIATHAN = 4

STYLE_NAMES = {
    STYLE_SQ: "SQ_8Way",
    STYLE_RUNWAY: "Runway",
    STYLE_GOETIA: "Goetia",
    STYLE_VANARGAND: "Vanargand",
    STYLE_LEVIATHAN: "Leviathan",
}

GAIT_IDLE = 0
GAIT_WALK = 1
GAIT_RUN = 2
GAIT_SPRINT = 3
GAIT_TURN = 4
GAIT_DODGE = 5

DEFAULT_MODS_ROOT = Path(r"E:\Crimson Sin\MO2\mods")
DEFAULT_MOTION_DB_DIR = (
    TOOLS_DIR.parent
    / "Asset"
    / "LookDev"
    / "GroomShowcase"
    / "LocalCharacters"
    / "AnnieFullBody"
    / "Animations"
    / "MotionDB"
)

# Direction angle in Metallic canonical space (+Z forward = 0 deg, +X left = +90 deg, -X right = -90 deg)
DIR_ANGLES_DEG: dict[str, float] = {
    "F": 0.0,
    "FL": 45.0,
    "FR": -45.0,
    "L": 90.0,
    "R": -90.0,
    "BL": 135.0,
    "BR": -135.0,
    "B": 180.0,
}

# ---------------------------------------------------------------------------
# Curated Local MO2 Female Locomotion Catalog (76 Source HKX Clips)
# ---------------------------------------------------------------------------


def build_source_catalog(include_dodge: bool = True) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    def add_entry(
        name: str,
        label: str,
        style: int,
        gait: int,
        dir_key: str,
        loop: bool,
        rel_hkx: str,
        turn_yaw_deg: float = 0.0,
        curve_yaw_rate_deg: float = 0.0,
        allow_mirror: bool = True,
    ) -> None:
        entries.append(
            {
                "name": name,
                "label": label,
                "style": style,
                "gait": gait,
                "dir_key": dir_key,
                "move_angle_deg": DIR_ANGLES_DEG.get(dir_key, 0.0),
                "loop": loop,
                "rel_hkx": rel_hkx,
                "turn_yaw_deg": turn_yaw_deg,
                "curve_yaw_rate_deg": curve_yaw_rate_deg,
                "allow_mirror": allow_mirror,
            }
        )

    # 1. SQ Female Movement OAR (Complete 8-Way Walk + 8-Way Run + Idle)
    sq_base = (
        r"[动作] - SQ女性动作集（玩家专用） - SQ Female Movement Animation OAR Player Only v3"
        r"\meshes\actors\character\animations\OpenAnimationReplacer\SQ Female movement animation OAR\Move\female"
    )
    add_entry("MM_SQ_Idle", "SQ Idle", STYLE_SQ, GAIT_IDLE, "F", True, sq_base + r"\mt_idle.hkx")
    sq_dirs = [
        ("F", "forward", "Forward", 0.0),
        ("FL", "forwardleft", "ForwardLeft", 32.0),
        ("FR", "forwardright", "ForwardRight", -32.0),
        ("L", "left", "Left", 48.0),
        ("R", "right", "Right", -48.0),
        ("BL", "backwardleft", "BackwardLeft", 0.0),
        ("BR", "backwardright", "BackwardRight", 0.0),
        ("B", "backward", "Backward", 0.0),
    ]
    for dk, w_suf, r_suf, curve_deg in sq_dirs:
        add_entry(
            f"MM_SQ_Walk_{dk}",
            f"SQ Walk {dk}",
            STYLE_SQ,
            GAIT_WALK,
            dk,
            True,
            sq_base + rf"\mt_walk{w_suf}.hkx",
            curve_yaw_rate_deg=curve_deg,
        )
        r_name = f"mt_run{w_suf}.hkx" if dk == "F" else f"mt_Run{r_suf}.hkx"
        add_entry(
            f"MM_SQ_Run_{dk}",
            f"SQ Run {dk}",
            STYLE_SQ,
            GAIT_RUN,
            dk,
            True,
            sq_base + "\\" + r_name,
            curve_yaw_rate_deg=curve_deg * 1.35,
        )

    # 2-5. CATA 4-Style Female Packs (Runway, Goetia, Vanargand II, Leviathan II) + 3 Sprints
    style_packs = [
        (
            "Runway",
            STYLE_RUNWAY,
            r"[动作 移动] - 女性无甲非战斗走路动作 - CATA Addon - Female Runway Animations"
            r"\meshes\actors\character\animations\OpenAnimationReplacer\CATA\No armor\female",
            None,
        ),
        (
            "Goetia",
            STYLE_GOETIA,
            r"[动作 移动] - 布甲女性走跑 - CATA Addon - Goetia female idle Walk Run"
            r"\meshes\actors\character\animations\OpenAnimationReplacer\CATA\No armor Mage\female",
            r"[动作 移动] - 布甲冲刺 - CATA Addon - Goetia Animations Sprint"
            r"\meshes\actors\character\animations\OpenAnimationReplacer\CATA\No armor Mage\female\mt_sprintforward.hkx",
        ),
        (
            "Vanargand",
            STYLE_VANARGAND,
            r"[动作 移动] - 轻甲女性走跑 - CATA Addon - Vanargand II Female Idle Walk Run"
            r"\meshes\actors\character\animations\OpenAnimationReplacer\CATA\Light Armor\female",
            r"[动作 移动] - 轻甲冲刺 - CATA Addon - Vanargand Animations II Sprint"
            r"\meshes\actors\character\animations\OpenAnimationReplacer\CATA\Light Armor\female\mt_sprintforward.hkx",
        ),
        (
            "Leviathan",
            STYLE_LEVIATHAN,
            r"[动作 移动] - 重甲女性走跑 - CATA Addon - Leviathan II Female Idle Walk Run"
            r"\meshes\actors\character\animations\OpenAnimationReplacer\CATA\Heavy Armor\female",
            r"[动作 移动] - 重甲冲刺 - CATA Addon - Leviathan Animations II Sprint"
            r"\meshes\actors\character\animations\OpenAnimationReplacer\CATA\Heavy Armor\female\mt_sprintforward.hkx",
        ),
    ]
    cata_dirs = [
        ("F", "forward", 0.0),
        ("FL", "forwardleft", 32.0),
        ("FR", "forwardright", -32.0),
        ("L", "left", 48.0),
        ("R", "right", -48.0),
    ]
    for s_tag, s_id, s_dir, sprint_hkx in style_packs:
        add_entry(f"MM_{s_tag}_Idle", f"{s_tag} Idle", s_id, GAIT_IDLE, "F", True, s_dir + r"\mt_idle.hkx")
        for dk, suf, curve_deg in cata_dirs:
            add_entry(
                f"MM_{s_tag}_Walk_{dk}",
                f"{s_tag} Walk {dk}",
                s_id,
                GAIT_WALK,
                dk,
                True,
                s_dir + rf"\mt_walk{suf}.hkx",
                curve_yaw_rate_deg=curve_deg,
            )
            add_entry(
                f"MM_{s_tag}_Run_{dk}",
                f"{s_tag} Run {dk}",
                s_id,
                GAIT_RUN,
                dk,
                True,
                s_dir + rf"\mt_run{suf}.hkx",
                curve_yaw_rate_deg=curve_deg * 1.35,
            )
        if sprint_hkx is not None:
            add_entry(
                f"MM_{s_tag}_Sprint_F",
                f"{s_tag} Sprint F",
                s_id,
                GAIT_SPRINT,
                "F",
                True,
                sprint_hkx,
            )

    # 6. Unarmed Feminine Pivot Turns (L/R 90 deg, L/R 180 deg)
    turn_base = (
        r"[随从] - 暗影不再 - There Is No Umbra - Chapter III"
        r"\meshes\actors\character\animations\DynamicAnimationReplacer\_CustomConditions\2130083630\female"
    )
    add_entry("MM_Turn_L90", "Turn Left 90", STYLE_SQ, GAIT_TURN, "L", False, turn_base + r"\npc_turnleft90.hkx", turn_yaw_deg=90.0)
    add_entry("MM_Turn_R90", "Turn Right 90", STYLE_SQ, GAIT_TURN, "R", False, turn_base + r"\npc_turnright90.hkx", turn_yaw_deg=-90.0)
    add_entry("MM_Turn_L180", "Turn Left 180", STYLE_SQ, GAIT_TURN, "B", False, turn_base + r"\npc_turnleft180.hkx", turn_yaw_deg=180.0)
    add_entry("MM_Turn_R180", "Turn Right 180", STYLE_SQ, GAIT_TURN, "B", False, turn_base + r"\npc_turnright180.hkx", turn_yaw_deg=-180.0)

    # 7. Dynamic Dodge V4 (8-Way Agile Step Dodges)
    if include_dodge:
        dodge_base = (
            r"[动作 闪避] - 动态闪避修复版 - Dynamic Dodge Animation V4 Fixed"
            r"\meshes\actors\character\animations\OpenAnimationReplacer\Dynamic Dodge DMCO-0.9.6\6000"
        )
        dodge_dirs = [
            ("F", "MCO_Dodge-F-1.hkx"),
            ("B", "MCO_Dodge-B-1.hkx"),
            ("L", "MCO_Dodge-L-1.hkx"),
            ("R", "MCO_Dodge-R-1.hkx"),
            ("FL", "MCO_Dodge-LF-1.hkx"),
            ("FR", "MCO_Dodge-RF-1.hkx"),
            ("BL", "MCO_Dodge-LB-1.hkx"),
            ("BR", "MCO_Dodge-RB-1.hkx"),
        ]
        for dk, fname in dodge_dirs:
            add_entry(
                f"MM_Dodge_{dk}",
                f"Dodge {dk}",
                STYLE_SQ,
                GAIT_DODGE,
                dk,
                False,
                dodge_base + "\\" + fname,
            )

    return entries


# ---------------------------------------------------------------------------
# Fast Vectorized Quaternion / Matrix Helpers
# ---------------------------------------------------------------------------


def quat_to_mat3_batch(q: np.ndarray) -> np.ndarray:
    """Convert (..., 4) xyzw quaternions to (..., 3, 3) rotation matrices."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def mat3_to_quat_batch(m: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) proper rotation matrices to normalized (N, 4) xyzw quaternions."""
    n = m.shape[0]
    q = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        r = m[i]
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            q[i, 3] = 0.25 * s
            q[i, 0] = (r[2, 1] - r[1, 2]) / s
            q[i, 1] = (r[0, 2] - r[2, 0]) / s
            q[i, 2] = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 1e-12)) * 2.0
            q[i, 3] = (r[2, 1] - r[1, 2]) / s
            q[i, 0] = 0.25 * s
            q[i, 1] = (r[0, 1] + r[1, 0]) / s
            q[i, 2] = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 1e-12)) * 2.0
            q[i, 3] = (r[0, 2] - r[2, 0]) / s
            q[i, 0] = (r[0, 1] + r[1, 0]) / s
            q[i, 1] = 0.25 * s
            q[i, 2] = (r[1, 2] + r[2, 1]) / s
        else:
            s = math.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 1e-12)) * 2.0
            q[i, 3] = (r[1, 0] - r[0, 1]) / s
            q[i, 0] = (r[0, 2] + r[2, 0]) / s
            q[i, 1] = (r[1, 2] + r[2, 1]) / s
            q[i, 2] = 0.25 * s
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    return q


def slerp_batch(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Slerp between (N, 4) xyzw unit quaternions."""
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1a = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    linear = q0 * (1.0 - t) + q1a * t
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    s0 = np.sin((1.0 - t) * theta) / np.maximum(sin_t, 1e-8)
    s1 = np.sin(t * theta) / np.maximum(sin_t, 1e-8)
    slerped = q0 * s0 + q1a * s1
    res = np.where(dot > 0.9995, linear, slerped)
    res /= np.maximum(np.linalg.norm(res, axis=-1, keepdims=True), 1e-12)
    return res


def smoothstep01(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-7:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Rig Skeleton Model (from AnnieFullBody.mcchar.json) for Exact FK & Mirroring
# ---------------------------------------------------------------------------


@dataclass
class RigSkeletonModel:
    bone_names: list[str]
    parents: list[int]
    name_to_idx: dict[str, int]
    rest_local_pos: np.ndarray    # (B, 3)
    rest_local_rot: np.ndarray    # (B, 3, 3) orthonormalized
    rest_world_rot: np.ndarray    # (B, 3, 3) orthonormalized FK world orientation
    rest_local_quat: np.ndarray   # (B, 4) xyzw
    rest_local_scale: np.ndarray  # (B, 3)
    rest_world_pos: np.ndarray    # (B, 3)
    mirror_partner: list[int]     # (B,) index of mirrored L/R bone (self for midline)
    idx_root: int
    idx_com: int
    idx_pelvis: int
    idx_l_foot: int
    idx_r_foot: int
    idx_l_toe: int
    idx_r_toe: int
    ankle_y_rest: float
    toe_y_rest: float


def load_rig_skeleton_model(mcchar_path: Path) -> RigSkeletonModel:
    doc = json.loads(mcchar_path.read_text(encoding="utf-8"))
    bones = doc["skeleton"]["bones"]
    nb = len(bones)
    names = [str(b["name"]) for b in bones]
    parents = [int(b["parent"]) for b in bones]
    name_to_idx = {n: i for i, n in enumerate(names)}

    rest_pos = np.zeros((nb, 3), dtype=np.float64)
    rest_rot = np.zeros((nb, 3, 3), dtype=np.float64)
    rest_scale = np.ones((nb, 3), dtype=np.float64)
    rest_world_pos = np.zeros((nb, 3), dtype=np.float64)

    for i, b in enumerate(bones):
        ml = np.array(b["restLocalMatrix"], dtype=np.float64).reshape(4, 4)
        rest_pos[i] = ml[:3, 3]
        cols = ml[:3, :3]
        scales = np.linalg.norm(cols, axis=0)
        scales = np.where(scales > 1e-8, scales, 1.0)
        rest_scale[i] = scales
        r = cols / scales[None, :]
        # Re-orthonormalize via SVD to guarantee det=+1
        u, _, vt = np.linalg.svd(r)
        r_ortho = u @ vt
        if np.linalg.det(r_ortho) < 0.0:
            u[:, -1] *= -1.0
            r_ortho = u @ vt
        rest_rot[i] = r_ortho
        rest_world_pos[i] = np.array(b["restWorldPosMeters"], dtype=np.float64)

    rest_quat = mat3_to_quat_batch(rest_rot)
    rest_world_rot = np.zeros((nb, 3, 3), dtype=np.float64)
    for i in range(nb):
        p = parents[i]
        rest_world_rot[i] = (rest_world_rot[p] @ rest_rot[i]) if p >= 0 else rest_rot[i]

    # Build exact L <-> R mirror partner table
    mirror_partner = list(range(nb))
    for i, n in enumerate(names):
        cand: str | None = None
        if " L " in n:
            cand = n.replace(" L ", " R ").replace("[L", "[R")
        elif " R " in n:
            cand = n.replace(" R ", " L ").replace("[R", "[L")
        elif n.endswith(" L") or "_L_" in n:
            cand = n.replace("_L_", "_R_")
        elif n.endswith(" R") or "_R_" in n:
            cand = n.replace("_R_", "_L_")
        elif "Left" in n:
            cand = n.replace("Left", "Right")
        elif "Right" in n:
            cand = n.replace("Right", "Left")
        if cand is not None and cand in name_to_idx:
            mirror_partner[i] = name_to_idx[cand]

    idx_l_foot = name_to_idx["NPC L Foot [Lft ]"]
    idx_r_foot = name_to_idx["NPC R Foot [Rft ]"]
    idx_l_toe = name_to_idx["NPC L Toe0 [LToe]"]
    idx_r_toe = name_to_idx["NPC R Toe0 [RToe]"]
    ankle_y = 0.5 * (float(rest_world_pos[idx_l_foot, 1]) + float(rest_world_pos[idx_r_foot, 1]))
    toe_y = 0.5 * (float(rest_world_pos[idx_l_toe, 1]) + float(rest_world_pos[idx_r_toe, 1]))

    return RigSkeletonModel(
        bone_names=names,
        parents=parents,
        name_to_idx=name_to_idx,
        rest_local_pos=rest_pos,
        rest_local_rot=rest_rot,
        rest_world_rot=rest_world_rot,
        rest_local_quat=rest_quat,
        rest_local_scale=rest_scale,
        rest_world_pos=rest_world_pos,
        mirror_partner=mirror_partner,
        idx_root=name_to_idx["NPC Root [Root]"],
        idx_com=name_to_idx["NPC COM [COM ]"],
        idx_pelvis=name_to_idx["NPC Pelvis [Pelv]"],
        idx_l_foot=idx_l_foot,
        idx_r_foot=idx_r_foot,
        idx_l_toe=idx_l_toe,
        idx_r_toe=idx_r_toe,
        ankle_y_rest=ankle_y,
        toe_y_rest=toe_y,
    )


# ---------------------------------------------------------------------------
# Extract Rest-Relative Tracks, Apply Exact Mirroring, and Write .mcanim.bin
# ---------------------------------------------------------------------------


def extract_hkx_tracks_for_rig(
    clip: HkxAnimationClip,
    hkx_skel: HkxSkeleton,
    rig: RigSkeletonModel,
    skyrim_to_meters: float = DEFAULT_SKYRIM_TO_METERS,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Return (rot_deltas[rig_idx] -> (F, 4) xyzw, pos_deltas[rig_idx] -> (F, 3) meters)."""
    ref_rot_gltf = quat_sky_to_gltf(hkx_skel.ref_rot)
    ref_pos_gltf = (hkx_skel.ref_pos @ R_SKY_TO_GLTF.T) * float(skyrim_to_meters)
    unlocked_trans = {"NPC COM [COM ]", "NPC Root [Root]"}

    rot_deltas: dict[int, np.ndarray] = {}
    pos_deltas: dict[int, np.ndarray] = {}
    nb_hkx = len(hkx_skel.bone_names)

    for t in range(clip.track_count):
        hkx_idx = clip.track_to_bone[t] if t < len(clip.track_to_bone) else t
        if hkx_idx < 0 or hkx_idx >= nb_hkx:
            continue
        bname = hkx_skel.bone_names[hkx_idx]
        rig_idx = rig.name_to_idx.get(bname, -1)
        if rig_idx < 0:
            continue

        if clip.rot_animated[t]:
            q_anim_g = quat_sky_to_gltf(clip.rot[:, t, :])
            if clip.blend_hint == 1:
                q_delta = q_anim_g.copy()
            else:
                q_ref_inv = quat_conj(ref_rot_gltf[hkx_idx])
                q_delta = quat_mul(q_ref_inv[None, :], q_anim_g)
                q_delta /= np.maximum(np.linalg.norm(q_delta, axis=-1, keepdims=True), 1e-12)
            q_delta = ensure_quat_continuity(q_delta)
            if float(np.max(1.0 - np.abs(q_delta[:, 3]))) > 1e-7:
                rot_deltas[rig_idx] = q_delta

        if clip.pos_animated[t] and bname in unlocked_trans:
            p_anim_g = (clip.pos[:, t, :] @ R_SKY_TO_GLTF.T) * float(skyrim_to_meters)
            if clip.blend_hint == 1:
                p_delta = p_anim_g.copy()
            else:
                p_delta = p_anim_g - ref_pos_gltf[hkx_idx][None, :]
            if bname == "NPC Root [Root]":
                p_delta[:, 0] = 0.0
                p_delta[:, 2] = 0.0
            if float(np.max(np.abs(p_delta))) > 1e-5:
                pos_deltas[rig_idx] = p_delta

    return rot_deltas, pos_deltas


def mirror_tracks_exact_world_space(
    nframes: int,
    rot_deltas: dict[int, np.ndarray],
    pos_deltas: dict[int, np.ndarray],
    rig: RigSkeletonModel,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Exact YZ-plane mirror (M = diag(-1, +1, +1)) via world-space FK -> reflection -> local recovery."""
    nb = len(rig.bone_names)
    # Identify active subtree bones (animated + their mirror partners + ancestors)
    active_set: set[int] = set()
    for b in list(rot_deltas.keys()) + list(pos_deltas.keys()):
        for cur in (b, rig.mirror_partner[b]):
            c = cur
            while c >= 0 and c not in active_set:
                active_set.add(c)
                c = rig.parents[c]
    active_sorted = sorted(active_set)

    # Compute animated local rotation matrices for active bones across all frames
    local_r: dict[int, np.ndarray] = {}
    for b in active_sorted:
        if b in rot_deltas:
            q_loc = quat_mul(rig.rest_local_quat[b][None, :], rot_deltas[b])
            q_loc /= np.maximum(np.linalg.norm(q_loc, axis=-1, keepdims=True), 1e-12)
            local_r[b] = quat_to_mat3_batch(q_loc)
        else:
            local_r[b] = np.broadcast_to(rig.rest_local_rot[b], (nframes, 3, 3)).copy()

    # Forward kinematics of world orientations
    world_r: dict[int, np.ndarray] = {}
    for b in active_sorted:
        p = rig.parents[b]
        if p >= 0 and p in world_r:
            world_r[b] = np.einsum("nij,njk->nik", world_r[p], local_r[b])
        else:
            world_r[b] = local_r[b]

    # Exact YZ-plane reflection of world rotations with L/R partner swap AND exact rest-pose
    # orientation alignment C_b = (M @ R_rest_world(src) @ M)^T @ R_rest_world(b):
    #   R'_world(b) = (M @ R_world(src) @ M) @ C_b
    # Guarantees 0.000 deg identity on rest pose across all 260 bones (including 180-deg-flipped
    # XPMSSE UpperarmTwist1/2, clavicles & hands) while applying exact reflected world rotation!
    sign_mat = np.array(
        [
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    mir_world_r: dict[int, np.ndarray] = {}
    for b in active_sorted:
        src = rig.mirror_partner[b]
        src_r = world_r.get(src)
        if src_r is None:
            src_r = np.broadcast_to(rig.rest_world_rot[src], (nframes, 3, 3))
        c_align = (rig.rest_world_rot[src] * sign_mat).T @ rig.rest_world_rot[b]
        mir_world_r[b] = np.einsum("nij,jk->nik", src_r * sign_mat[None, :, :], c_align)

    # Recover exact mirrored rest-relative delta quaternions
    mir_rot_deltas: dict[int, np.ndarray] = {}
    for b in active_sorted:
        p = rig.parents[b]
        if p >= 0 and p in mir_world_r:
            mir_loc_r = np.einsum("nji,njk->nik", mir_world_r[p], mir_world_r[b])
        else:
            mir_loc_r = mir_world_r[b]
        q_mir_loc = mat3_to_quat_batch(mir_loc_r)
        q_ref_inv = quat_conj(rig.rest_local_quat[b])
        q_delta = quat_mul(q_ref_inv[None, :], q_mir_loc)
        q_delta /= np.maximum(np.linalg.norm(q_delta, axis=-1, keepdims=True), 1e-12)
        q_delta = ensure_quat_continuity(q_delta)
        if float(np.max(1.0 - np.abs(q_delta[:, 3]))) > 1e-6:
            mir_rot_deltas[b] = q_delta

    # Mirror unlocked midline translations (NPC COM / NPC Root): flip X sign
    mir_pos_deltas: dict[int, np.ndarray] = {}
    for b, pd in pos_deltas.items():
        mp = pd.copy()
        mp[:, 0] = -mp[:, 0]
        mir_pos_deltas[rig.mirror_partner[b]] = mp

    return mir_rot_deltas, mir_pos_deltas


def write_mcanim_from_tracks(
    out_dir: Path,
    clip_name: str,
    display_label: str,
    category: str,
    duration: float,
    nframes: int,
    sample_rate: float,
    loop_hint: bool,
    turn_yaw_deg: float,
    rot_deltas: dict[int, np.ndarray],
    pos_deltas: dict[int, np.ndarray],
    rig: RigSkeletonModel,
    source_desc: str,
    is_mirrored: bool,
) -> dict[str, Any]:
    track_records: list[dict[str, Any]] = []
    rot_chunks: list[np.ndarray] = []
    pos_chunks: list[np.ndarray] = []
    rot_cursor = 0
    pos_cursor = 0
    all_bones = sorted(set(rot_deltas.keys()) | set(pos_deltas.keys()))

    for b in all_bones:
        tflags = 0
        rot_start = 0
        pos_start = 0

        if b in rot_deltas:
            qd = rot_deltas[b]
            if float(np.max(1.0 - np.abs(qd[:, 3]))) > 1e-7:
                tflags |= TRACK_FLAG_HAS_ROT | TRACK_FLAG_ROT_REST_RELATIVE
                q0 = qd[0]
                spread = float(np.max(1.0 - np.abs(np.sum(qd * q0[None, :], axis=-1))))
                if spread <= 1e-7 or nframes == 1:
                    rot_start = rot_cursor
                    rot_chunks.append(q0.astype(np.float32).reshape(1, 4))
                    rot_cursor += 1
                else:
                    tflags |= TRACK_FLAG_ROT_DYNAMIC
                    rot_start = rot_cursor
                    rot_chunks.append(qd.astype(np.float32))
                    rot_cursor += nframes

        if b in pos_deltas:
            pd = pos_deltas[b]
            if float(np.max(np.abs(pd))) > 1e-5:
                tflags |= TRACK_FLAG_HAS_POS
                spread = float(np.max(np.abs(pd - pd[0:1])))
                if spread <= 1e-5 or nframes == 1:
                    pos_start = pos_cursor
                    pos_chunks.append(pd[0:1].astype(np.float32))
                    pos_cursor += 1
                else:
                    tflags |= TRACK_FLAG_POS_DYNAMIC
                    pos_start = pos_cursor
                    pos_chunks.append(pd.astype(np.float32))
                    pos_cursor += nframes

        if tflags != 0:
            track_records.append(
                {
                    "name": rig.bone_names[b],
                    "flags": tflags,
                    "rotStart": rot_start,
                    "posStart": pos_start,
                }
            )

    name_blob = bytearray()
    track_descs = bytearray()
    for rec in track_records:
        nb = rec["name"].encode("utf-8")
        nm_off = len(name_blob)
        name_blob.extend(nb)
        name_blob.append(0)
        track_descs.extend(
            struct.pack("<8I", nm_off, len(nb), rec["flags"], rec["rotStart"], rec["posStart"], 0, 0, 0)
        )

    rot_bytes = np.concatenate(rot_chunks, axis=0).astype("<f4").tobytes() if rot_chunks else b""
    pos_bytes = np.concatenate(pos_chunks, axis=0).astype("<f4").tobytes() if pos_chunks else b""

    header_size = 64
    track_desc_offset = header_size
    bone_name_offset = _align(track_desc_offset + len(track_descs), 16)
    rot_data_offset = _align(bone_name_offset + len(name_blob), 16)
    pos_data_offset = _align(rot_data_offset + len(rot_bytes), 16)
    scl_data_offset = _align(pos_data_offset + len(pos_bytes), 16)

    mcan_flags = MCAN_FLAG_REST_RELATIVE | (MCAN_FLAG_LOOPING_HINT if loop_hint else 0)
    header = struct.pack(
        "<4s4I3f8I",
        MCAN_MAGIC,
        MCAN_VERSION,
        mcan_flags,
        nframes,
        len(track_records),
        float(duration),
        float(sample_rate),
        float(rig.ankle_y_rest),
        len(name_blob),
        track_desc_offset,
        bone_name_offset,
        rot_data_offset,
        pos_data_offset,
        scl_data_offset,
        0,
        0,
    )
    out_buf = bytearray(scl_data_offset)
    out_buf[0:header_size] = header
    out_buf[track_desc_offset : track_desc_offset + len(track_descs)] = track_descs
    out_buf[bone_name_offset : bone_name_offset + len(name_blob)] = name_blob
    out_buf[rot_data_offset : rot_data_offset + len(rot_bytes)] = rot_bytes
    out_buf[pos_data_offset : pos_data_offset + len(pos_bytes)] = pos_bytes

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{clip_name}.mcanim.bin"
    json_path = out_dir / f"{clip_name}.mcanim.json"
    bin_path.write_bytes(bytes(out_buf))

    meta = {
        "schema": "Metallic.CharacterAnimationClip",
        "version": MCAN_VERSION,
        "name": clip_name,
        "label": display_label,
        "category": category,
        "binaryFile": bin_path.name,
        "sourceHkx": source_desc,
        "mirrored": bool(is_mirrored),
        "durationSeconds": round(float(duration), 5),
        "sampleRateHz": round(float(sample_rate), 3),
        "frameCount": int(nframes),
        "trackCount": len(track_records),
        "loop": bool(loop_hint),
        "turnYawDeg": round(float(turn_yaw_deg), 2),
        "restRelative": True,
        "ankleYRestMeters": round(float(rig.ankle_y_rest), 5),
        "binarySizeBytes": len(out_buf),
    }
    json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Exact Forward Kinematics & Virtual Root Feature Extraction (60 Hz)
# ---------------------------------------------------------------------------


def compute_lower_body_fk_60hz(
    duration: float,
    src_nframes: int,
    loop: bool,
    rot_deltas: dict[int, np.ndarray],
    pos_deltas: dict[int, np.ndarray],
    rig: RigSkeletonModel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Resample tracks uniformly at 60 Hz and run exact FK on the lower-body + pelvis chains.
    Returns (times, pelvis_pos, l_foot_pos, r_foot_pos, l_toe_pos, r_toe_pos), each (K, 3).
    """
    n_out = max(2, int(round(max(duration, 1.0 / MCDB_SAMPLE_HZ) * MCDB_SAMPLE_HZ)) + 1)
    times = np.linspace(0.0, max(duration, 1.0 / MCDB_SAMPLE_HZ), n_out, dtype=np.float64)

    # Minimal chain covering Root -> COM -> Pelvis -> L/R Thigh -> Calf -> Foot -> Toe
    need_bones: set[int] = set()
    for leaf in (rig.idx_pelvis, rig.idx_l_foot, rig.idx_r_foot, rig.idx_l_toe, rig.idx_r_toe):
        c = leaf
        while c >= 0:
            need_bones.add(c)
            c = rig.parents[c]
    chain = sorted(need_bones)

    # Sample tracks at uniform 60 Hz timestamps
    dt_src = max(duration, 1e-5) / max(src_nframes - 1, 1)
    sampled_r: dict[int, np.ndarray] = {}
    sampled_p: dict[int, np.ndarray] = {}

    for b in chain:
        if b in rot_deltas and src_nframes > 1:
            qd = rot_deltas[b]
            q_out = np.empty((n_out, 4), dtype=np.float64)
            for k, t_sec in enumerate(times):
                u = (t_sec / dt_src) if dt_src > 1e-7 else 0.0
                i0 = int(math.floor(u))
                frac = u - i0
                if i0 >= src_nframes - 1:
                    q_s = qd[-1]
                else:
                    q_s = slerp_batch(qd[i0 : i0 + 1], qd[i0 + 1 : i0 + 2], frac)[0]
                q_out[k] = q_s
            q_loc = quat_mul(rig.rest_local_quat[b][None, :], q_out)
            q_loc /= np.maximum(np.linalg.norm(q_loc, axis=-1, keepdims=True), 1e-12)
            sampled_r[b] = quat_to_mat3_batch(q_loc)
        elif b in rot_deltas:
            q_loc = quat_mul(rig.rest_local_quat[b][None, :], rot_deltas[b][:1])
            q_loc /= np.maximum(np.linalg.norm(q_loc, axis=-1, keepdims=True), 1e-12)
            sampled_r[b] = np.broadcast_to(quat_to_mat3_batch(q_loc)[0], (n_out, 3, 3)).copy()
        else:
            sampled_r[b] = np.broadcast_to(rig.rest_local_rot[b], (n_out, 3, 3)).copy()

        base_p = np.broadcast_to(rig.rest_local_pos[b], (n_out, 3)).copy()
        if b in pos_deltas and src_nframes > 1:
            pd = pos_deltas[b]
            p_add = np.empty((n_out, 3), dtype=np.float64)
            for k, t_sec in enumerate(times):
                u = (t_sec / dt_src) if dt_src > 1e-7 else 0.0
                i0 = min(int(math.floor(u)), src_nframes - 1)
                i1 = min(i0 + 1, src_nframes - 1)
                frac = u - i0
                p_add[k] = pd[i0] * (1.0 - frac) + pd[i1] * frac
            base_p += p_add
        elif b in pos_deltas:
            base_p += pos_deltas[b][0:1]
        sampled_p[b] = base_p

    # Forward Kinematics (including rest scale on parent rotation columns)
    world_r: dict[int, np.ndarray] = {}
    world_p: dict[int, np.ndarray] = {}
    for b in chain:
        p = rig.parents[b]
        r_scaled = sampled_r[b] * rig.rest_local_scale[b][None, None, :]
        if p >= 0 and p in world_r:
            world_r[b] = np.einsum("nij,njk->nik", world_r[p], r_scaled)
            world_p[b] = world_p[p] + np.einsum("nij,nj->ni", world_r[p], sampled_p[b])
        else:
            world_r[b] = r_scaled
            world_p[b] = sampled_p[b]

    return (
        times,
        world_p[rig.idx_pelvis],
        world_p[rig.idx_l_foot],
        world_p[rig.idx_r_foot],
        world_p[rig.idx_l_toe],
        world_p[rig.idx_r_toe],
    )


def build_clip_features_60hz(
    gait: int,
    move_angle_deg: float,
    turn_yaw_deg: float,
    curve_yaw_rate_deg: float,
    loop: bool,
    duration: float,
    src_nframes: int,
    rot_deltas: dict[int, np.ndarray],
    pos_deltas: dict[int, np.ndarray],
    rig: RigSkeletonModel,
    curve_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Extract exact 27-D raw features + per-frame root velocity, yaw rate, foot contacts & searchability.
    Returns:
      raw_feats (K, 27), clip_times (K,), root_vel_xz (K, 2), root_yaw_rate (K,),
      foot_contacts (K, 2), searchable (K,), nominal_speed_mps
    """
    times, pelvis_p, lf_p, rf_p, lt_p, rt_p = compute_lower_body_fk_60hz(
        duration, src_nframes, loop, rot_deltas, pos_deltas, rig
    )
    k_frames = len(times)
    dt = 1.0 / MCDB_SAMPLE_HZ

    # Finite-difference local velocities (with wrap-around for looping clips)
    def finite_diff(arr: np.ndarray) -> np.ndarray:
        vel = np.zeros_like(arr)
        if k_frames < 2:
            return vel
        if loop and k_frames > 2:
            # Exclude duplicate loop endpoint by using period (k_frames - 1)
            for i in range(k_frames):
                im = (i - 1) % (k_frames - 1)
                ip = (i + 1) % (k_frames - 1)
                vel[i] = (arr[ip] - arr[im]) / (2.0 * dt)
        else:
            vel[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * dt)
            vel[0] = (arr[1] - arr[0]) / dt
            vel[-1] = (arr[-1] - arr[-2]) / dt
        return vel

    lf_v_local = finite_diff(lf_p)
    rf_v_local = finite_diff(rf_p)
    hip_v_local = finite_diff(pelvis_p)

    # Sole clearance above rest sole plane
    l_clear = np.minimum(lf_p[:, 1] - rig.ankle_y_rest, lt_p[:, 1] - rig.toe_y_rest)
    r_clear = np.minimum(rf_p[:, 1] - rig.ankle_y_rest, rt_p[:, 1] - rig.toe_y_rest)
    # Remove any small clip-wide vertical offset so grounded stance sits near 0 clearance
    min_floor_clear = float(min(np.percentile(l_clear, 10), np.percentile(r_clear, 10)))
    l_clear = l_clear - min_floor_clear
    r_clear = r_clear - min_floor_clear

    # Calibrate physically plausible virtual root speed from mid-stance foot back-sweep!
    move_rad = math.radians(move_angle_deg)
    move_dir_xz = np.array([math.sin(move_rad), math.cos(move_rad)], dtype=np.float64)

    root_vel_xz = np.zeros((k_frames, 2), dtype=np.float64)
    root_yaw_rate = np.zeros(k_frames, dtype=np.float64)
    nominal_speed = 0.0

    if gait == GAIT_IDLE:
        nominal_speed = 0.0
    elif gait == GAIT_TURN:
        # Smooth bell-shaped turn profile whose integral over duration equals turn_yaw_deg
        total_rad = math.radians(turn_yaw_deg)
        u = np.clip(times / max(duration, 1e-4), 0.0, 1.0)
        # Raised cosine bell: integral of (1 - cos(2*pi*u)) over [0,1] is 1.0!
        bell = 1.0 - np.cos(2.0 * math.pi * u)
        root_yaw_rate = (total_rad / max(duration, 1e-4)) * bell
        nominal_speed = 0.0
    elif gait == GAIT_DODGE:
        # Agile burst along dodge direction (2.9 m/s peak -> ~1.3m total step displacement)
        u = np.clip(times / max(duration, 1e-4), 0.0, 1.0)
        bell = np.sin(math.pi * u) ** 1.4
        speed_curve = 3.20 * bell
        root_vel_xz[:, 0] = move_dir_xz[0] * speed_curve
        root_vel_xz[:, 1] = move_dir_xz[1] * speed_curve
        nominal_speed = float(np.mean(speed_curve))
    else:
        # Locomotion (Walk / Run / Sprint): estimate stride speed from grounded foot back-sweep
        # Projected opposite to travel direction!
        l_gw = np.array([1.0 - smoothstep01(0.005, 0.032, float(c)) for c in l_clear])
        r_gw = np.array([1.0 - smoothstep01(0.005, 0.032, float(c)) for c in r_clear])
        l_back = -(lf_v_local[:, 0] * move_dir_xz[0] + lf_v_local[:, 2] * move_dir_xz[1])
        r_back = -(rf_v_local[:, 0] * move_dir_xz[0] + rf_v_local[:, 2] * move_dir_xz[1])

        w_sum = float(np.sum(l_gw * (l_back > 0.15)) + np.sum(r_gw * (r_back > 0.15)))
        v_sum = float(
            np.sum(l_gw * np.maximum(l_back, 0.0) * (l_back > 0.15))
            + np.sum(r_gw * np.maximum(r_back, 0.0) * (r_back > 0.15))
        )
        # Biomechanical speed priors matching Metallic M6.1 walk/run/sprint speeds
        if gait == GAIT_WALK:
            prior, lo, hi = 1.15, 0.92, 1.45
        elif gait == GAIT_RUN:
            prior, lo, hi = 2.65, 2.25, 3.10
        else:  # GAIT_SPRINT
            prior, lo, hi = 4.10, 3.60, 4.55

        if w_sum > 2.0:
            est = v_sum / w_sum
            nominal_speed = float(np.clip(0.55 * est + 0.45 * prior, lo, hi))
        else:
            nominal_speed = prior

        if curve_mode and abs(curve_yaw_rate_deg) > 1.0:
            # Curved turning locomotion: velocity points slightly inward toward turn while yaw turns smoothly!
            # Character travels mostly forward (+Z) with slight lateral bank velocity while rotating at curve_yaw_rate
            eff_dir_rad = move_rad * 0.28
            root_vel_xz[:, 0] = math.sin(eff_dir_rad) * nominal_speed
            root_vel_xz[:, 1] = math.cos(eff_dir_rad) * nominal_speed
            root_yaw_rate[:] = math.radians(curve_yaw_rate_deg)
        else:
            # Pure straight / 8-way omni-directional strafe locomotion (facing stays +Z!)
            root_vel_xz[:, 0] = move_dir_xz[0] * nominal_speed
            root_vel_xz[:, 1] = move_dir_xz[1] * nominal_speed

    # Calibrate foot contact probabilities [0..1] combining clearance and world-adjusted foot speed
    foot_contacts = np.zeros((k_frames, 2), dtype=np.float64)
    for k in range(k_frames):
        rv_x, rv_z = root_vel_xz[k, 0], root_vel_xz[k, 1]
        l_wspd = math.hypot(lf_v_local[k, 0] + rv_x, lf_v_local[k, 2] + rv_z)
        r_wspd = math.hypot(rf_v_local[k, 0] + rv_x, rf_v_local[k, 2] + rv_z)
        lc = (1.0 - smoothstep01(0.008, 0.038, float(l_clear[k]))) * (1.0 - smoothstep01(0.25, 1.10, l_wspd))
        rc = (1.0 - smoothstep01(0.008, 0.038, float(r_clear[k]))) * (1.0 - smoothstep01(0.25, 1.10, r_wspd))
        if gait == GAIT_IDLE:
            lc = max(lc, 0.90)
            rc = max(rc, 0.90)
        foot_contacts[k, 0] = lc
        foot_contacts[k, 1] = rc

    # Integrate virtual root trajectory (x, z, yaw) across the clip (with looping extension for future horizons!)
    pad_steps = int(math.ceil(MCDB_HORIZONS[-1] * MCDB_SAMPLE_HZ)) + 4
    total_k = k_frames + pad_steps
    traj_x = np.zeros(total_k, dtype=np.float64)
    traj_z = np.zeros(total_k, dtype=np.float64)
    traj_yaw = np.zeros(total_k, dtype=np.float64)

    period = max(k_frames - 1, 1)
    for k in range(total_k - 1):
        if k < k_frames:
            src_k = k
        elif loop:
            src_k = k % period
        else:
            # Non-looping clip holds stationary after completion
            traj_x[k + 1] = traj_x[k]
            traj_z[k + 1] = traj_z[k]
            traj_yaw[k + 1] = traj_yaw[k]
            continue

        yaw = traj_yaw[k]
        cy, sy = math.cos(yaw), math.sin(yaw)
        # Local (+X left, +Z fwd) -> World XZ
        vx_l, vz_l = root_vel_xz[src_k, 0], root_vel_xz[src_k, 1]
        wx = vx_l * cy + vz_l * sy
        wz = -vx_l * sy + vz_l * cy
        traj_x[k + 1] = traj_x[k] + wx * dt
        traj_z[k + 1] = traj_z[k] + wz * dt
        traj_yaw[k + 1] = yaw + root_yaw_rate[src_k] * dt

    # Build standardized 27-D raw features for every frame k in [0 .. k_frames-1]
    raw_feats = np.zeros((k_frames, MCDB_RAW_DIM), dtype=np.float64)
    searchable = np.ones(k_frames, dtype=np.uint8)

    for k in range(k_frames):
        x0, z0, y0 = traj_x[k], traj_z[k], traj_yaw[k]
        c0, s0 = math.cos(y0), math.sin(y0)
        # World -> Root-Local XZ at frame k (matches CharacterMotionSynthesis.h worldVecToRootLocalXZ!)
        # headingFwd = (sin(y0), cos(y0)), headingLeft = (cos(y0), -sin(y0))
        for h_idx, h_sec in enumerate(MCDB_HORIZONS):
            hk = k + int(round(h_sec * MCDB_SAMPLE_HZ))
            dx = traj_x[hk] - x0
            dz = traj_z[hk] - z0
            loc_px = dx * c0 - dz * s0
            loc_pz = dx * s0 + dz * c0
            raw_feats[k, 2 * h_idx + 0] = loc_px
            raw_feats[k, 2 * h_idx + 1] = loc_pz

            dyaw = traj_yaw[hk] - y0
            # Facing vector in frame-k root local space: fwd = (sin(dyaw), cos(dyaw))
            raw_feats[k, 6 + 2 * h_idx + 0] = math.sin(dyaw)
            raw_feats[k, 6 + 2 * h_idx + 1] = math.cos(dyaw)

        # 15-D Pose Features in root-local frame
        raw_feats[k, 12:15] = lf_p[k]
        raw_feats[k, 15:18] = rf_p[k]
        raw_feats[k, 18:21] = lf_v_local[k]
        raw_feats[k, 21:24] = rf_v_local[k]
        # Total hip velocity includes virtual root velocity (critical for matching live moving character!)
        raw_feats[k, 24] = hip_v_local[k, 0] + root_vel_xz[k, 0]
        raw_feats[k, 25] = hip_v_local[k, 1]
        raw_feats[k, 26] = hip_v_local[k, 2] + root_vel_xz[k, 1]

        # Non-looping clips exclude the last 0.14s from search entry points
        if not loop and (duration - times[k]) < 0.14:
            searchable[k] = 0
        # For looping clips, exclude exact duplicate last frame (k == k_frames - 1) from search
        if loop and k == k_frames - 1 and k_frames > 2:
            searchable[k] = 0

    return raw_feats, times, root_vel_xz, root_yaw_rate, foot_contacts, searchable, nominal_speed


# ---------------------------------------------------------------------------
# Write Unified MCDB v1 Binary + Summary JSON
# ---------------------------------------------------------------------------


def write_mcdb_v1(
    out_bin_path: Path,
    out_json_path: Path,
    clip_records: list[dict[str, Any]],
    all_raw_feats: np.ndarray,       # (N, 27)
    all_clip_indices: np.ndarray,    # (N,) uint16
    all_style_ids: np.ndarray,       # (N,) uint8
    all_gait_tags: np.ndarray,       # (N,) uint8
    all_searchable: np.ndarray,      # (N,) uint8
    all_clip_times: np.ndarray,      # (N,) float32
    all_root_vel_xz: np.ndarray,     # (N, 2) float32
    all_root_yaw_rate: np.ndarray,   # (N,) float32
    all_foot_contacts: np.ndarray,   # (N, 2) float32
) -> dict[str, Any]:
    n_frames = int(all_raw_feats.shape[0])
    n_clips = len(clip_records)

    # Compute per-dimension mean & std strictly over searchable frames
    search_mask = all_searchable.astype(bool)
    ref_feats = all_raw_feats[search_mask] if np.any(search_mask) else all_raw_feats
    feat_mean = np.mean(ref_feats, axis=0)
    feat_std = np.std(ref_feats, axis=0)

    # Group-wise floor & harmonized std (Orangeduck practice: share group RMS std so X/Y/Z keep isotropic geometry!)
    groups = [
        (0, 6),    # futurePosXZ
        (6, 12),   # futureFacingXZ
        (12, 18),  # feetPos
        (18, 24),  # feetVel
        (24, 27),  # hipVel
    ]
    for g0, g1 in groups:
        grp_std = float(np.sqrt(np.mean(feat_std[g0:g1] ** 2)))
        feat_std[g0:g1] = max(grp_std, 0.05)

    # Normalize & pad to 28 floats (SIMD 7x __m128)
    norm_padded = np.zeros((n_frames, MCDB_PADDED_DIM), dtype=np.float32)
    norm_padded[:, :MCDB_RAW_DIM] = ((all_raw_feats - feat_mean[None, :]) / feat_std[None, :]).astype(np.float32)

    mean_padded = np.zeros(MCDB_PADDED_DIM, dtype=np.float32)
    std_padded = np.ones(MCDB_PADDED_DIM, dtype=np.float32)
    mean_padded[:MCDB_RAW_DIM] = feat_mean.astype(np.float32)
    std_padded[:MCDB_RAW_DIM] = feat_std.astype(np.float32)

    # Build 2-level Hierarchical AABB Bounds Tree (Small=16, Large=64)
    # Non-searchable frames do not expand AABB bounds; empty blocks use inverted bounds [+inf, -inf]
    n_small = (n_frames + MCDB_SMALL_BLOCK - 1) // MCDB_SMALL_BLOCK
    n_large = (n_frames + MCDB_LARGE_BLOCK - 1) // MCDB_LARGE_BLOCK

    small_min = np.full((n_small, MCDB_PADDED_DIM), 1e9, dtype=np.float32)
    small_max = np.full((n_small, MCDB_PADDED_DIM), -1e9, dtype=np.float32)
    for b in range(n_small):
        i0 = b * MCDB_SMALL_BLOCK
        i1 = min(n_frames, i0 + MCDB_SMALL_BLOCK)
        sub_mask = search_mask[i0:i1]
        if np.any(sub_mask):
            sub = norm_padded[i0:i1][sub_mask]
            small_min[b] = np.min(sub, axis=0)
            small_max[b] = np.max(sub, axis=0)

    large_min = np.full((n_large, MCDB_PADDED_DIM), 1e9, dtype=np.float32)
    large_max = np.full((n_large, MCDB_PADDED_DIM), -1e9, dtype=np.float32)
    ratio = MCDB_LARGE_BLOCK // MCDB_SMALL_BLOCK
    for b in range(n_large):
        s0 = b * ratio
        s1 = min(n_small, s0 + ratio)
        large_min[b] = np.min(small_min[s0:s1], axis=0)
        large_max[b] = np.max(small_max[s0:s1], axis=0)

    # Pack Clip Table (64 bytes per clip record) + String Table
    name_blob = bytearray()
    clip_table = bytearray()
    for c in clip_records:
        nb = c["clipFileStem"].encode("utf-8")
        nm_off = len(name_blob)
        name_blob.extend(nb)
        name_blob.append(0)
        flags = (1 if c["loop"] else 0) | (2 if c["mirrored"] else 0) | (4 if c["curveMode"] else 0)
        clip_table.extend(
            struct.pack(
                "<4I4B4f3I",
                nm_off,
                len(nb),
                int(c["frameStart"]),
                int(c["frameCount"]),
                int(c["style"]),
                int(c["gait"]),
                int(flags),
                0,
                float(c["durationSec"]),
                float(c["nominalSpeedMps"]),
                float(c["moveAngleDeg"]),
                float(c["turnYawDeg"]),
                0,
                0,
                0,
            )
        )
    assert len(clip_table) == n_clips * 48

    # Pack Per-Frame Meta Table (32 bytes per frame, tightly aligned!)
    # struct MotionDbFrameMeta {
    #   uint16_t clipIndex; uint8_t styleId; uint8_t gaitTag;
    #   uint8_t searchable; uint8_t flags; uint16_t reserved;
    #   float clipTimeSec; float rootVelLocalX; float rootVelLocalZ;
    #   float rootYawRateRad; float footContactL; float footContactR;
    # };  -> 32 bytes
    frame_meta = bytearray(n_frames * 32)
    for i in range(n_frames):
        struct.pack_into(
            "<HBBBBH6f",
            frame_meta,
            i * 32,
            int(all_clip_indices[i]),
            int(all_style_ids[i]),
            int(all_gait_tags[i]),
            int(all_searchable[i]),
            0,
            0,
            float(all_clip_times[i]),
            float(all_root_vel_xz[i, 0]),
            float(all_root_vel_xz[i, 1]),
            float(all_root_yaw_rate[i]),
            float(all_foot_contacts[i, 0]),
            float(all_foot_contacts[i, 1]),
        )

    # Assemble section offsets (16-byte aligned)
    header_size = 96
    norm_stats_off = _align(header_size, 16)
    norm_stats_bytes = mean_padded.astype("<f4").tobytes() + std_padded.astype("<f4").tobytes()

    clip_table_off = _align(norm_stats_off + len(norm_stats_bytes), 16)
    name_blob_off = _align(clip_table_off + len(clip_table), 16)
    frame_meta_off = _align(name_blob_off + len(name_blob), 16)
    features_off = _align(frame_meta_off + len(frame_meta), 16)
    features_bytes = norm_padded.astype("<f4").tobytes()

    small_bounds_off = _align(features_off + len(features_bytes), 16)
    small_bounds_bytes = small_min.astype("<f4").tobytes() + small_max.astype("<f4").tobytes()

    large_bounds_off = _align(small_bounds_off + len(small_bounds_bytes), 16)
    large_bounds_bytes = large_min.astype("<f4").tobytes() + large_max.astype("<f4").tobytes()
    total_bytes = _align(large_bounds_off + len(large_bounds_bytes), 16)

    # Header: 96 bytes
    # magic(4) version(4) flags(4) rawDim(4) paddedDim(4)
    # clipCount(4) frameCount(4) smallBlockCount(4) largeBlockCount(4)
    # smallBlockSize(4) largeBlockSize(4) sampleRateHz(4f)
    # horizon0(4f) horizon1(4f) horizon2(4f) nameBlobBytes(4)
    # normStatsOff(4) clipTableOff(4) nameBlobOff(4) frameMetaOff(4)
    # featuresOff(4) smallBoundsOff(4) largeBoundsOff(4) reserved(4)
    header = struct.pack(
        "<4s10I4f9I",
        MCDB_MAGIC,
        MCDB_VERSION,
        0,
        MCDB_RAW_DIM,
        MCDB_PADDED_DIM,
        n_clips,
        n_frames,
        n_small,
        n_large,
        MCDB_SMALL_BLOCK,
        MCDB_LARGE_BLOCK,
        float(MCDB_SAMPLE_HZ),
        float(MCDB_HORIZONS[0]),
        float(MCDB_HORIZONS[1]),
        float(MCDB_HORIZONS[2]),
        len(name_blob),
        norm_stats_off,
        clip_table_off,
        name_blob_off,
        frame_meta_off,
        features_off,
        small_bounds_off,
        large_bounds_off,
        0,
    )
    assert len(header) == header_size

    buf = bytearray(total_bytes)
    buf[0:header_size] = header
    buf[norm_stats_off : norm_stats_off + len(norm_stats_bytes)] = norm_stats_bytes
    buf[clip_table_off : clip_table_off + len(clip_table)] = clip_table
    buf[name_blob_off : name_blob_off + len(name_blob)] = name_blob
    buf[frame_meta_off : frame_meta_off + len(frame_meta)] = frame_meta
    buf[features_off : features_off + len(features_bytes)] = features_bytes
    buf[small_bounds_off : small_bounds_off + len(small_bounds_bytes)] = small_bounds_bytes
    buf[large_bounds_off : large_bounds_off + len(large_bounds_bytes)] = large_bounds_bytes

    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    out_bin_path.write_bytes(bytes(buf))

    searchable_count = int(np.sum(all_searchable))
    summary = {
        "schema": "Metallic.MotionMatchingDatabase",
        "version": MCDB_VERSION,
        "binaryFile": out_bin_path.name,
        "binarySizeBytes": len(buf),
        "rawFeatureDim": MCDB_RAW_DIM,
        "paddedFeatureDim": MCDB_PADDED_DIM,
        "sampleRateHz": MCDB_SAMPLE_HZ,
        "horizonsSec": list(MCDB_HORIZONS),
        "smallBlockSize": MCDB_SMALL_BLOCK,
        "largeBlockSize": MCDB_LARGE_BLOCK,
        "smallBlockCount": n_small,
        "largeBlockCount": n_large,
        "clipRecordCount": n_clips,
        "uniqueMotionFiles": len({c["clipFileStem"] for c in clip_records}),
        "totalFrameCount": n_frames,
        "searchableFrameCount": searchable_count,
        "totalDurationSeconds": round(n_frames / MCDB_SAMPLE_HZ, 2),
        "featureMean": [round(float(x), 5) for x in feat_mean],
        "featureStd": [round(float(x), 5) for x in feat_std],
        "styles": STYLE_NAMES,
        "clips": clip_records,
    }
    out_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def mirror_direction_key(dk: str) -> str:
    swaps = {"FL": "FR", "FR": "FL", "L": "R", "R": "L", "BL": "BR", "BR": "BL"}
    return swaps.get(dk, dk)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Metallic M6.2 Skyrim 8-Way & Multi-Style Motion Matching Database (.mcmdb.bin)."
    )
    parser.add_argument("--mods-root", type=Path, default=DEFAULT_MODS_ROOT)
    parser.add_argument("--skeleton-hkx", type=Path, default=DEFAULT_SKELETON_HKX)
    parser.add_argument("--mcchar", type=Path, default=DEFAULT_MCCHAR_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MOTION_DB_DIR)
    parser.add_argument("--db-name", type=str, default="AnnieMotionDB")
    parser.add_argument("--no-mirror", action="store_true", help="Disable exact L/R mirror augmentation.")
    parser.add_argument("--no-dodge", action="store_true", help="Exclude Dynamic Dodge V4 8-way step dodges.")
    parser.add_argument("--no-curve-aug", action="store_true", help="Disable curved-arc trajectory augmentation on diagonal locomotion clips.")
    args = parser.parse_args()

    if not args.skeleton_hkx.exists():
        print(f"ERROR: Missing skeleton HKX: {args.skeleton_hkx}", file=sys.stderr)
        return 1
    if not args.mcchar.exists():
        print(f"ERROR: Missing mcchar JSON: {args.mcchar}", file=sys.stderr)
        return 1

    hkx_skel = parse_hkx_skeleton(args.skeleton_hkx)
    rig = load_rig_skeleton_model(args.mcchar)
    catalog = build_source_catalog(include_dodge=not args.no_dodge)
    print(
        f"[M6.2 DB] Loaded XPMSSE skeleton ({len(hkx_skel.bone_names)} hkx -> {len(rig.bone_names)} rig bones); "
        f"catalog={len(catalog)} source clips, mirror={not args.no_mirror}, curveAug={not args.no_curve_aug}"
    )

    clip_records: list[dict[str, Any]] = []
    feats_list: list[np.ndarray] = []
    clip_idx_list: list[np.ndarray] = []
    style_list: list[np.ndarray] = []
    gait_list: list[np.ndarray] = []
    search_list: list[np.ndarray] = []
    times_list: list[np.ndarray] = []
    rvel_list: list[np.ndarray] = []
    ryaw_list: list[np.ndarray] = []
    fcon_list: list[np.ndarray] = []
    frame_cursor = 0
    written_files = 0
    skipped = 0

    def append_db_segment(
        clip_stem: str,
        label: str,
        style: int,
        gait: int,
        move_angle_deg: float,
        turn_yaw_deg: float,
        curve_yaw_rate_deg: float,
        loop: bool,
        mirrored: bool,
        curve_mode: bool,
        duration: float,
        src_nframes: int,
        rot_d: dict[int, np.ndarray],
        pos_d: dict[int, np.ndarray],
    ) -> None:
        nonlocal frame_cursor
        raw_f, ts, rvel, ryaw, fcon, srch, nom_spd = build_clip_features_60hz(
            gait=gait,
            move_angle_deg=move_angle_deg,
            turn_yaw_deg=turn_yaw_deg,
            curve_yaw_rate_deg=curve_yaw_rate_deg,
            loop=loop,
            duration=duration,
            src_nframes=src_nframes,
            rot_deltas=rot_d,
            pos_deltas=pos_d,
            rig=rig,
            curve_mode=curve_mode,
        )
        c_idx = len(clip_records)
        k = raw_f.shape[0]
        clip_records.append(
            {
                "index": c_idx,
                "clipFileStem": clip_stem,
                "label": label,
                "style": style,
                "styleName": STYLE_NAMES.get(style, "Unknown"),
                "gait": gait,
                "loop": loop,
                "mirrored": mirrored,
                "curveMode": curve_mode,
                "durationSec": round(float(duration), 4),
                "nominalSpeedMps": round(float(nom_spd), 3),
                "moveAngleDeg": round(float(move_angle_deg), 1),
                "turnYawDeg": round(float(turn_yaw_deg if not curve_mode else curve_yaw_rate_deg), 1),
                "frameStart": frame_cursor,
                "frameCount": k,
            }
        )
        feats_list.append(raw_f)
        clip_idx_list.append(np.full(k, c_idx, dtype=np.uint16))
        style_list.append(np.full(k, style, dtype=np.uint8))
        gait_list.append(np.full(k, gait, dtype=np.uint8))
        search_list.append(srch)
        times_list.append(ts.astype(np.float32))
        rvel_list.append(rvel.astype(np.float32))
        ryaw_list.append(ryaw.astype(np.float32))
        fcon_list.append(fcon.astype(np.float32))
        frame_cursor += k

    gait_cat_names = {
        GAIT_IDLE: "Idle",
        GAIT_WALK: "Locomotion",
        GAIT_RUN: "Locomotion",
        GAIT_SPRINT: "Locomotion",
        GAIT_TURN: "Turn",
        GAIT_DODGE: "Dodge",
    }

    for entry in catalog:
        hkx_path = args.mods_root / entry["rel_hkx"]
        if not hkx_path.exists():
            print(f"  [SKIP] Missing HKX: {hkx_path}")
            skipped += 1
            continue

        clip = parse_hkx_animation(hkx_path)
        nframes = int(clip.frame_count)
        duration = float(clip.duration)
        sample_rate = (1.0 / clip.frame_duration) if clip.frame_duration > 1e-6 else ((nframes - 1) / max(duration, 1e-4))
        rot_d, pos_d = extract_hkx_tracks_for_rig(clip, hkx_skel, rig)

        # 1. Write Original .mcanim.bin
        write_mcanim_from_tracks(
            out_dir=args.out_dir,
            clip_name=entry["name"],
            display_label=entry["label"],
            category=gait_cat_names[entry["gait"]],
            duration=duration,
            nframes=nframes,
            sample_rate=sample_rate,
            loop_hint=entry["loop"],
            turn_yaw_deg=entry["turn_yaw_deg"],
            rot_deltas=rot_d,
            pos_deltas=pos_d,
            rig=rig,
            source_desc=str(hkx_path),
            is_mirrored=False,
        )
        written_files += 1

        # Index straight/strafe/turn/dodge features
        append_db_segment(
            clip_stem=entry["name"],
            label=entry["label"],
            style=entry["style"],
            gait=entry["gait"],
            move_angle_deg=entry["move_angle_deg"],
            turn_yaw_deg=entry["turn_yaw_deg"],
            curve_yaw_rate_deg=0.0,
            loop=entry["loop"],
            mirrored=False,
            curve_mode=False,
            duration=duration,
            src_nframes=nframes,
            rot_d=rot_d,
            pos_d=pos_d,
        )

        # Also index Curved-Turn virtual arc for diagonal/lateral Walk & Run clips (reuses same .mcanim.bin/.ozz!)
        if (not args.no_curve_aug) and abs(entry["curve_yaw_rate_deg"]) > 1.0:
            append_db_segment(
                clip_stem=entry["name"],
                label=entry["label"] + " (Arc)",
                style=entry["style"],
                gait=entry["gait"],
                move_angle_deg=entry["move_angle_deg"],
                turn_yaw_deg=0.0,
                curve_yaw_rate_deg=entry["curve_yaw_rate_deg"],
                loop=entry["loop"],
                mirrored=False,
                curve_mode=True,
                duration=duration,
                src_nframes=nframes,
                rot_d=rot_d,
                pos_d=pos_d,
            )

        # 2. Exact World-Space Mirror Augmentation (doubles opposite-foot phase & directional variety!)
        if (not args.no_mirror) and entry["allow_mirror"]:
            mir_rot_d, mir_pos_d = mirror_tracks_exact_world_space(nframes, rot_d, pos_d, rig)
            mir_dk = mirror_direction_key(entry["dir_key"])
            mir_move_deg = DIR_ANGLES_DEG.get(mir_dk, -entry["move_angle_deg"])
            mir_turn_deg = -entry["turn_yaw_deg"]
            mir_curve_deg = -entry["curve_yaw_rate_deg"]
            mir_name = f"{entry['name']}_Mir"
            mir_label = f"{entry['label']} (Mir->{mir_dk})"

            write_mcanim_from_tracks(
                out_dir=args.out_dir,
                clip_name=mir_name,
                display_label=mir_label,
                category=gait_cat_names[entry["gait"]],
                duration=duration,
                nframes=nframes,
                sample_rate=sample_rate,
                loop_hint=entry["loop"],
                turn_yaw_deg=mir_turn_deg,
                rot_deltas=mir_rot_d,
                pos_deltas=mir_pos_d,
                rig=rig,
                source_desc=f"MIRROR({hkx_path})",
                is_mirrored=True,
            )
            written_files += 1

            append_db_segment(
                clip_stem=mir_name,
                label=mir_label,
                style=entry["style"],
                gait=entry["gait"],
                move_angle_deg=mir_move_deg,
                turn_yaw_deg=mir_turn_deg,
                curve_yaw_rate_deg=0.0,
                loop=entry["loop"],
                mirrored=True,
                curve_mode=False,
                duration=duration,
                src_nframes=nframes,
                rot_d=mir_rot_d,
                pos_d=mir_pos_d,
            )
            if (not args.no_curve_aug) and abs(mir_curve_deg) > 1.0:
                append_db_segment(
                    clip_stem=mir_name,
                    label=mir_label + " (Arc)",
                    style=entry["style"],
                    gait=entry["gait"],
                    move_angle_deg=mir_move_deg,
                    turn_yaw_deg=0.0,
                    curve_yaw_rate_deg=mir_curve_deg,
                    loop=entry["loop"],
                    mirrored=True,
                    curve_mode=True,
                    duration=duration,
                    src_nframes=nframes,
                    rot_d=mir_rot_d,
                    pos_d=mir_pos_d,
                )

    if not feats_list:
        print("ERROR: No animations converted!", file=sys.stderr)
        return 1

    all_raw = np.concatenate(feats_list, axis=0)
    all_cidx = np.concatenate(clip_idx_list, axis=0)
    all_sty = np.concatenate(style_list, axis=0)
    all_gait = np.concatenate(gait_list, axis=0)
    all_srch = np.concatenate(search_list, axis=0)
    all_t = np.concatenate(times_list, axis=0)
    all_rv = np.concatenate(rvel_list, axis=0)
    all_ry = np.concatenate(ryaw_list, axis=0)
    all_fc = np.concatenate(fcon_list, axis=0)

    db_bin = args.out_dir / f"{args.db_name}.mcmdb.bin"
    db_json = args.out_dir / f"{args.db_name}.mcmdb.json"
    summary = write_mcdb_v1(
        out_bin_path=db_bin,
        out_json_path=db_json,
        clip_records=clip_records,
        all_raw_feats=all_raw,
        all_clip_indices=all_cidx,
        all_style_ids=all_sty,
        all_gait_tags=all_gait,
        all_searchable=all_srch,
        all_clip_times=all_t,
        all_root_vel_xz=all_rv,
        all_root_yaw_rate=all_ry,
        all_foot_contacts=all_fc,
    )

    # Also write a companion AnimationsManifest.json inside MotionDB for batch .ozz baking!
    unique_stems = sorted({c["clipFileStem"] for c in clip_records})
    manifest_path = args.out_dir / "AnimationsManifest.json"
    manifest_clips = []
    seen_s: set[str] = set()
    for c in clip_records:
        st = c["clipFileStem"]
        if st in seen_s:
            continue
        seen_s.add(st)
        manifest_clips.append(
            {
                "name": st,
                "label": c["label"],
                "category": gait_cat_names[c["gait"]],
                "binaryFile": f"{st}.mcanim.bin",
                "durationSeconds": c["durationSec"],
                "loop": c["loop"],
                "turnYawDeg": c["turnYawDeg"] if not c["curveMode"] else 0.0,
            }
        )
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "Metallic.CharacterAnimationLibrary",
                "version": MCAN_VERSION,
                "clipCount": len(manifest_clips),
                "clips": manifest_clips,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"[M6.2 DB] SUCCESS -> {db_bin.name} ({summary['binarySizeBytes']/1024.0:.1f} KB) | "
        f"files={written_files} (unique={len(unique_stems)}, skipped={skipped}) | "
        f"segments={summary['clipRecordCount']} | frames={summary['totalFrameCount']} "
        f"(searchable={summary['searchableFrameCount']}, {summary['totalDurationSeconds']:.1f}s @ 60Hz) | "
        f"AABB blocks: {summary['largeBlockCount']} large / {summary['smallBlockCount']} small"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
