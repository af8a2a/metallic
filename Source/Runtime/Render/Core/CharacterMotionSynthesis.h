#pragma once

#include "Runtime/Render/Core/CharacterAnimationClip.h"
#include "Runtime/Render/Core/CharacterAnimationStateMachine.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace metallic::render {

// ============================================================================
// M6.1 Implementation-Agnostic Motion Synthesis & Real-Time Character Control
//
// Two-tier decoupled architecture supporting Classic Motion Matching (M6.2),
// Continuous Mocap BVH Databases (M6.3), and Neural Learned Motion Matching /
// Hybrid Style Residual Networks (M6.4) with ZERO downstream rig changes:
//
//   Layer 1: IMotionSynthesisBackend
//     - Uniform input:  MotionControlQuery (27-D trajectory + pose feedback + gait/style)
//     - Uniform output: MotionSynthesisFrame (core pose OR clip/time + root delta +
//                       foot contact probabilities + Dead-Blending cut trigger)
//
//   Layer 2: INeuralModelRuntime
//     - Pluggable forward-pass runtime for neural backends (AVX2/FMA SimdMlpRuntime
//       or optional ONNX Runtime for DeepPhase / Diffusion / Transformer graphs).
//
//   Shared Foundation:
//     - Canonical 24-bone XPMSSE locomotion core subset + 6D continuous rotation math
//     - Critically-damped Spring Simulation Bone & analytical future trajectory
//       predictor (+0.20s / +0.40s / +0.60s) with soft root clamping & obstacle bounds
//     - Built-in StateMachineMotionSynthesisAdapter (M6.1 baseline backend)
// ============================================================================

enum class CharacterMotionControlMode : uint8_t {
    Off = 0,
    ThirdPersonPlay = 1,    // Free camera-relative movement (character turns smoothly into travel dir)
    StrafeLockOn = 2,       // Camera-facing lock-on (character faces camera/target while strafing)
    AutoTrajectoryDemo = 3, // Autonomous figure-8 / slalom / sharp-reversal spring trajectory showcase
    Count = 4,
};

enum class CharacterMotionGait : uint8_t {
    Idle = 0,
    Walk = 1,
    Run = 2,
    Sprint = 3,
    Count = 4,
};

enum class CharacterMotionBackendKind : uint8_t {
    StateMachineAdapter = 0,   // M6.1 built-in IMotionSynthesisBackend over ozz state machine + Dead Blending
    ClassicMotionMatching = 1, // M6.2 27-D feature DB + 2-level AABB-BVH + ozz::SamplingJob
    LearnedMotionMatching = 2, // M6.4 Decompressor + Stepper + Projector neural MLPs
    HybridNeuralResidual = 3,  // M6.4 Classic MM base + neural style/transition residual MLP
    Count = 4,
};

inline const char* characterMotionControlModeName(CharacterMotionControlMode mode)
{
    switch (mode) {
    case CharacterMotionControlMode::Off:                return "off";
    case CharacterMotionControlMode::ThirdPersonPlay:    return "thirdperson";
    case CharacterMotionControlMode::StrafeLockOn:       return "strafe";
    case CharacterMotionControlMode::AutoTrajectoryDemo: return "demo";
    default:                                             return "off";
    }
}

inline const char* characterMotionControlModeLabel(CharacterMotionControlMode mode)
{
    switch (mode) {
    case CharacterMotionControlMode::Off:                return "Off (Scripted / Manual Pose)";
    case CharacterMotionControlMode::ThirdPersonPlay:    return "Third-Person Play (WASD / Gamepad)";
    case CharacterMotionControlMode::StrafeLockOn:       return "Strafe Lock-On (Face Camera)";
    case CharacterMotionControlMode::AutoTrajectoryDemo: return "Auto Trajectory Demo (Figure-8 / 180 Cuts)";
    default:                                             return "Off";
    }
}

inline bool parseCharacterMotionControlMode(std::string_view text, CharacterMotionControlMode& outMode)
{
    std::string k;
    k.reserve(text.size());
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            k.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (k == "off" || k == "none" || k == "disabled" || k == "0") {
        outMode = CharacterMotionControlMode::Off;
        return true;
    }
    if (k == "thirdperson" || k == "thirdpersonplay" || k == "play" || k == "wasd" || k == "free" || k == "1") {
        outMode = CharacterMotionControlMode::ThirdPersonPlay;
        return true;
    }
    if (k == "strafe" || k == "strafelockon" || k == "lockon" || k == "focus" || k == "2") {
        outMode = CharacterMotionControlMode::StrafeLockOn;
        return true;
    }
    if (k == "demo" || k == "auto" || k == "autotrajectory" || k == "autotrajectorydemo" || k == "figure8" || k == "3") {
        outMode = CharacterMotionControlMode::AutoTrajectoryDemo;
        return true;
    }
    return false;
}

inline const char* characterMotionGaitLabel(CharacterMotionGait gait)
{
    switch (gait) {
    case CharacterMotionGait::Idle:   return "Idle";
    case CharacterMotionGait::Walk:   return "Walk";
    case CharacterMotionGait::Run:    return "Run";
    case CharacterMotionGait::Sprint: return "Sprint";
    default:                          return "Idle";
    }
}

inline const char* characterMotionBackendKindName(CharacterMotionBackendKind kind)
{
    switch (kind) {
    case CharacterMotionBackendKind::StateMachineAdapter:   return "state-machine-adapter";
    case CharacterMotionBackendKind::ClassicMotionMatching: return "classic-mm";
    case CharacterMotionBackendKind::LearnedMotionMatching: return "learned-mm";
    case CharacterMotionBackendKind::HybridNeuralResidual:  return "hybrid-neural-residual";
    default:                                                return "state-machine-adapter";
    }
}

inline const char* characterMotionBackendKindLabel(CharacterMotionBackendKind kind)
{
    switch (kind) {
    case CharacterMotionBackendKind::StateMachineAdapter:   return "M6.1 State-Machine Adapter (ozz + Dead Blend)";
    case CharacterMotionBackendKind::ClassicMotionMatching: return "M6.2 Classic Motion Matching (AABB-BVH)";
    case CharacterMotionBackendKind::LearnedMotionMatching: return "M6.4 Learned Motion Matching (Neural LMM)";
    case CharacterMotionBackendKind::HybridNeuralResidual:  return "M6.4 Hybrid Classic MM + Neural Style Residual";
    default:                                                return "State-Machine Adapter";
    }
}

inline bool parseCharacterMotionBackendKind(std::string_view text, CharacterMotionBackendKind& outKind)
{
    std::string k;
    k.reserve(text.size());
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            k.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (k == "statemachineadapter" || k == "adapter" || k == "sm" || k == "0") {
        outKind = CharacterMotionBackendKind::StateMachineAdapter;
        return true;
    }
    if (k == "classicmm" || k == "classic" || k == "mm" || k == "motionmatching" || k == "bvh" || k == "1") {
        outKind = CharacterMotionBackendKind::ClassicMotionMatching;
        return true;
    }
    if (k == "learnedmm" || k == "lmm" || k == "neural" || k == "2") {
        outKind = CharacterMotionBackendKind::LearnedMotionMatching;
        return true;
    }
    if (k == "hybridneuralresidual" || k == "hybrid" || k == "residual" || k == "3") {
        outKind = CharacterMotionBackendKind::HybridNeuralResidual;
        return true;
    }
    return false;
}

// ============================================================================
// Canonical 24-Bone XPMSSE Locomotion Core Subset & 6D Continuous Rotation Math
// (Zhou et al. CVPR 2019 — eliminates quaternion double-cover flips in MLPs!)
// ============================================================================

inline constexpr size_t kMotionCoreBoneCount = 24u;

inline constexpr std::array<std::string_view, kMotionCoreBoneCount> kMotionCoreXpmsseBoneNames = {{
    "NPC Root [Root]",
    "NPC COM [COM ]",
    "NPC Pelvis [Pelv]",
    "NPC Spine [Spn0]",
    "NPC Spine1 [Spn1]",
    "NPC Spine2 [Spn2]",
    "NPC Neck [Neck]",
    "NPC Head [Head]",
    "NPC L Clavicle [LClv]",
    "NPC L UpperArm [LUar]",
    "NPC L Forearm [LLar]",
    "NPC L Hand [LHnd]",
    "NPC R Clavicle [RClv]",
    "NPC R UpperArm [RUar]",
    "NPC R Forearm [RLar]",
    "NPC R Hand [RHnd]",
    "NPC L Thigh [LThg]",
    "NPC L Calf [LClf]",
    "NPC L Foot [Lft ]",
    "NPC L Toe0 [LToe]",
    "NPC R Thigh [RThg]",
    "NPC R Calf [RClf]",
    "NPC R Foot [Rft ]",
    "NPC R Toe0 [RToe]",
}};

inline std::array<float, 6> animQuatToRot6D(const AnimQuat& qIn)
{
    const AnimQuat q = animQuatNormalize(qIn);
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    // Column 0 (X basis) and Column 1 (Y basis) of the 3x3 rotation matrix
    return {
        1.0f - 2.0f * (yy + zz),
        2.0f * (xy + wz),
        2.0f * (xz - wy),
        2.0f * (xy - wz),
        1.0f - 2.0f * (xx + zz),
        2.0f * (yz + wx),
    };
}

inline AnimQuat animRot6DToQuat(const float r6[6])
{
    float3 c0(r6[0], r6[1], r6[2]);
    const float l0 = length(c0);
    c0 = (l0 > 1e-6f) ? (c0 * (1.0f / l0)) : float3(1.0f, 0.0f, 0.0f);

    float3 c1(r6[3], r6[4], r6[5]);
    c1 = c1 - c0 * dot(c0, c1);
    const float l1 = length(c1);
    c1 = (l1 > 1e-6f) ? (c1 * (1.0f / l1)) : float3(0.0f, 1.0f, 0.0f);

    const float3 c2 = cross(c0, c1);
    const float4x4 m(
        c0.x, c1.x, c2.x, 0.0f,
        c0.y, c1.y, c2.y, 0.0f,
        c0.z, c1.z, c2.z, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f);
    return animQuatFromMat3(m);
}

// ============================================================================
// Orangeduck Analytical Critically-Damped Spring-Damper & Simulation Bone
// Reference: Daniel Holden, "Spring-It-On" & "Code vs Data Driven Displacement"
// ============================================================================

inline constexpr float kMotionPi = 3.14159265358979323846f;
inline constexpr float kMotionLn2 = 0.69314718055994530942f;
inline constexpr size_t kMotionTrajectoryHorizonCount = 3u;
inline constexpr std::array<float, kMotionTrajectoryHorizonCount> kMotionTrajectoryHorizonSec = {0.20f, 0.40f, 0.60f};

inline float motionWrapAngleRad(float rad)
{
    float w = std::fmod(rad + kMotionPi, 2.0f * kMotionPi);
    if (w < 0.0f) {
        w += 2.0f * kMotionPi;
    }
    return w - kMotionPi;
}

inline float motionFastNegExp(float x)
{
    const float xc = std::max(0.0f, x);
    return 1.0f / (1.0f + xc + 0.48f * xc * xc + 0.235f * xc * xc * xc);
}

inline float motionHalflifeToDamping(float halflife, float eps = 1e-5f)
{
    return (4.0f * kMotionLn2) / (std::max(halflife, 0.0f) + eps);
}

// Exact analytical critically-damped spring tracking a desired velocity vector (no overshoot!)
inline void motionSpringTrackVelocity(
    float3& pos,
    float3& vel,
    float3& accel,
    const float3& desiredVel,
    float halflifeSec,
    float dt)
{
    if (dt <= 1e-6f) {
        return;
    }
    if (halflifeSec <= 1e-4f) {
        vel = desiredVel;
        accel = float3(0.0f, 0.0f, 0.0f);
        pos = pos + desiredVel * dt;
        return;
    }
    const float y = motionHalflifeToDamping(halflifeSec) * 0.5f;
    const float3 j0 = vel - desiredVel;
    const float3 j1 = accel + j0 * y;
    const float eydt = motionFastNegExp(y * dt);

    const float invY = 1.0f / y;
    const float invY2 = invY * invY;
    pos = eydt * (((-j1) * invY2) + ((-j0 - j1 * dt) * invY)) +
          (j1 * invY2) + (j0 * invY) + desiredVel * dt + pos;
    vel = eydt * (j0 + j1 * dt) + desiredVel;
    accel = eydt * (accel - j1 * y * dt);
}

// Exact analytical critically-damped spring tracking a target yaw angle along shortest arc
inline void motionSpringTrackYawRad(
    float& yawRad,
    float& yawVelRad,
    float desiredYawRad,
    float halflifeSec,
    float dt)
{
    if (dt <= 1e-6f) {
        return;
    }
    if (halflifeSec <= 1e-4f) {
        yawRad = motionWrapAngleRad(desiredYawRad);
        yawVelRad = 0.0f;
        return;
    }
    const float y = motionHalflifeToDamping(halflifeSec) * 0.5f;
    float j0 = motionWrapAngleRad(yawRad - desiredYawRad);
    // Deterministic +/-pi branch-cut tie-breaker: prevent erratic left/right flip on exact 180 deg U-turns
    if (std::abs(std::abs(j0) - kMotionPi) < 0.06f) {
        const float turnSign = (std::abs(yawVelRad) > 0.05f) ? ((yawVelRad > 0.0f) ? -1.0f : 1.0f) : 1.0f;
        j0 = turnSign * (kMotionPi - 0.01f);
    }
    const float j1 = yawVelRad + j0 * y;
    const float eydt = motionFastNegExp(y * dt);

    yawRad = motionWrapAngleRad(eydt * (j0 + j1 * dt) + desiredYawRad);
    yawVelRad = eydt * (yawVelRad - j1 * y * dt);
}

struct MotionStageObstacleCylinder {
    float2 centerXZ{0.0f, 0.0f};
    float radiusM = 0.25f;
};

struct MotionTrajectorySample {
    float timeOffsetSec = 0.0f;
    float3 worldPos{0.0f, 0.0f, 0.0f};
    float3 worldVel{0.0f, 0.0f, 0.0f};
    float worldYawRad = 0.0f;
    float2 localPosXZ{0.0f, 0.0f};    // In character root local space (+X left, +Z forward)
    float2 localFacingXZ{0.0f, 1.0f}; // Unit 2D facing direction in character root local space
};

struct CharacterSimulationBone {
    float3 worldPos{0.0f, 0.0f, 0.0f};
    float3 worldVel{0.0f, 0.0f, 0.0f};
    float3 worldAccel{0.0f, 0.0f, 0.0f};
    float worldYawRad = 0.0f;
    float worldYawVelRad = 0.0f;

    float3 desiredVelWorld{0.0f, 0.0f, 0.0f};
    float desiredYawRad = 0.0f;
    CharacterMotionGait activeGait = CharacterMotionGait::Idle;
    bool initialized = false;

    std::array<MotionTrajectorySample, kMotionTrajectoryHorizonCount> futureSamples{};
    float2 pastPosLocalXZ{0.0f, 0.0f};
    float3 prevDesiredVelWorld{0.0f, 0.0f, 0.0f};
    float sharpChangeCooldownSec = 0.0f;

    void reset(const float3& pos, float yawRad)
    {
        worldPos = pos;
        worldVel = float3(0.0f, 0.0f, 0.0f);
        worldAccel = float3(0.0f, 0.0f, 0.0f);
        worldYawRad = motionWrapAngleRad(yawRad);
        worldYawVelRad = 0.0f;
        desiredVelWorld = float3(0.0f, 0.0f, 0.0f);
        prevDesiredVelWorld = float3(0.0f, 0.0f, 0.0f);
        sharpChangeCooldownSec = 0.0f;
        desiredYawRad = worldYawRad;
        activeGait = CharacterMotionGait::Idle;
        pastPosLocalXZ = float2(0.0f, 0.0f);
        for (size_t i = 0u; i < kMotionTrajectoryHorizonCount; ++i) {
            futureSamples[i] = MotionTrajectorySample{
                .timeOffsetSec = kMotionTrajectoryHorizonSec[i],
                .worldPos = pos,
                .worldVel = float3(0.0f, 0.0f, 0.0f),
                .worldYawRad = worldYawRad,
                .localPosXZ = float2(0.0f, 0.0f),
                .localFacingXZ = float2(0.0f, 1.0f),
            };
        }
        initialized = true;
    }

    static void clampToStageBounds(
        float3& pos,
        float3& vel,
        bool clampBounds,
        float minX,
        float maxX,
        float minZ,
        float maxZ,
        std::span<const MotionStageObstacleCylinder> obstacles)
    {
        if (clampBounds) {
            if (pos.x < minX) { pos.x = minX; if (vel.x < 0.0f) { vel.x = 0.0f; } }
            if (pos.x > maxX) { pos.x = maxX; if (vel.x > 0.0f) { vel.x = 0.0f; } }
            if (pos.z < minZ) { pos.z = minZ; if (vel.z < 0.0f) { vel.z = 0.0f; } }
            if (pos.z > maxZ) { pos.z = maxZ; if (vel.z > 0.0f) { vel.z = 0.0f; } }
        }
        for (const auto& obs : obstacles) {
            const float dx = pos.x - obs.centerXZ.x;
            const float dz = pos.z - obs.centerXZ.y;
            const float dist = std::hypot(dx, dz);
            if (dist < obs.radiusM) {
                const float nx = (dist > 1e-4f) ? (dx / dist) : -1.0f;
                const float nz = (dist > 1e-4f) ? (dz / dist) : 0.0f;
                pos.x = obs.centerXZ.x + nx * obs.radiusM;
                pos.z = obs.centerXZ.y + nz * obs.radiusM;
                const float vn = vel.x * nx + vel.z * nz;
                if (vn < 0.0f) {
                    vel.x -= nx * vn;
                    vel.z -= nz * vn;
                }
            }
        }
    }

    // Returns true when a sharp stick reversal or abrupt start/stop warrants an instant MM re-query
    bool stepAndPredict(
        const float3& targetVelWorld,
        float targetYawRad,
        float posHalflifeSec,
        float rotHalflifeSec,
        float dt,
        const float3& refRootPos,
        float refRootYawRad,
        bool clampBounds = false,
        float minX = -3.0f,
        float maxX = 3.0f,
        float minZ = -3.0f,
        float maxZ = 3.0f,
        std::span<const MotionStageObstacleCylinder> obstacles = {})
    {
        if (!initialized) {
            reset(refRootPos, refRootYawRad);
        }

        const float dtSafe = std::clamp(dt, 0.0f, 0.1f);
        if (sharpChangeCooldownSec > 0.0f) {
            sharpChangeCooldownSec = std::max(0.0f, sharpChangeCooldownSec - dtSafe);
        }

        const float prevDesiredSpd = std::hypot(prevDesiredVelWorld.x, prevDesiredVelWorld.z);
        const float newDesiredSpd = std::hypot(targetVelWorld.x, targetVelWorld.z);
        bool sharpChange = false;
        if ((prevDesiredSpd < 0.10f && newDesiredSpd >= 0.28f) ||
            (prevDesiredSpd >= 0.30f && newDesiredSpd < 0.06f)) {
            sharpChange = true;
        } else if (prevDesiredSpd >= 0.55f && newDesiredSpd >= 0.55f) {
            const float dotDir =
                (prevDesiredVelWorld.x * targetVelWorld.x + prevDesiredVelWorld.z * targetVelWorld.z) /
                (prevDesiredSpd * newDesiredSpd);
            // Trigger immediate re-search only on decisive cut-backs (> ~99 deg reversal),
            // never on ordinary 45/90 deg WASD steering taps!
            if (dotDir < -0.15f) {
                sharpChange = true;
            }
        }
        if (sharpChange) {
            if (sharpChangeCooldownSec > 0.0f) {
                sharpChange = false;
            } else {
                sharpChangeCooldownSec = 0.16f;
            }
        }
        prevDesiredVelWorld = targetVelWorld;
        desiredVelWorld = targetVelWorld;
        desiredYawRad = motionWrapAngleRad(targetYawRad);

        // 1. Advance live simulation bone with exact critically-damped springs.
        // During sharp 180 deg reversals while moving briskly, tighten braking halflife slightly so
        // horizontal velocity decelerates cleanly through the pivot instead of sliding backward!
        const float curLiveSpd = std::hypot(worldVel.x, worldVel.z);
        float effPosHalflife = posHalflifeSec;
        if (curLiveSpd > 0.35f && newDesiredSpd > 0.35f) {
            const float dotRev = (worldVel.x * desiredVelWorld.x + worldVel.z * desiredVelWorld.z) /
                (curLiveSpd * newDesiredSpd);
            if (dotRev < -0.25f) {
                effPosHalflife = posHalflifeSec * 0.68f;
            }
        }
        motionSpringTrackVelocity(worldPos, worldVel, worldAccel, desiredVelWorld, effPosHalflife, dt);
        motionSpringTrackYawRad(worldYawRad, worldYawVelRad, desiredYawRad, rotHalflifeSec, dt);
        clampToStageBounds(worldPos, worldVel, clampBounds, minX, maxX, minZ, maxZ, obstacles);

        // Classify active gait from post-clamp simulated speed & active intent:
        // Enter Walk immediately on decisive press (>= 0.25 m/s) so starts never lag in Idle,
        // and yield Idle cleanly when stopped or blocked by a wall/pedestal.
        const float liveSpd = std::hypot(worldVel.x, worldVel.z);
        if (clampBounds && liveSpd < 0.07f && curLiveSpd < 0.09f) {
            activeGait = CharacterMotionGait::Idle;
        } else if (newDesiredSpd >= 0.25f) {
            if (liveSpd < 1.85f) {
                activeGait = CharacterMotionGait::Walk;
            } else if (liveSpd < 3.45f) {
                activeGait = CharacterMotionGait::Run;
            } else {
                activeGait = CharacterMotionGait::Sprint;
            }
        } else if (liveSpd < 0.16f) {
            activeGait = CharacterMotionGait::Idle;
        } else if (liveSpd < 1.85f) {
            activeGait = CharacterMotionGait::Walk;
        } else if (liveSpd < 3.45f) {
            activeGait = CharacterMotionGait::Run;
        } else {
            activeGait = CharacterMotionGait::Sprint;
        }

        // 2. Roll analytical spring forward to predict +0.20s / +0.40s / +0.60s future trajectory
        // Reference frame: Metallic character root (+Z forward, +X left when yaw=0)
        const float cRef = std::cos(refRootYawRad);
        const float sRef = std::sin(refRootYawRad);
        auto worldVecToRootLocalXZ = [&](float wx, float wz) -> float2 {
            // headingFwd = (sin(yaw), cos(yaw)), headingLeft = (cos(yaw), -sin(yaw))
            return float2(wx * cRef - wz * sRef, wx * sRef + wz * cRef);
        };

        float3 p = worldPos;
        float3 v = worldVel;
        float3 a = worldAccel;
        float y = worldYawRad;
        float yv = worldYawVelRad;
        float accumT = 0.0f;
        for (size_t i = 0u; i < kMotionTrajectoryHorizonCount; ++i) {
            const float targetT = kMotionTrajectoryHorizonSec[i];
            const float stepDt = std::max(targetT - accumT, 1e-4f);
            motionSpringTrackVelocity(p, v, a, desiredVelWorld, posHalflifeSec, stepDt);
            motionSpringTrackYawRad(y, yv, desiredYawRad, rotHalflifeSec, stepDt);
            clampToStageBounds(p, v, clampBounds, minX, maxX, minZ, maxZ, obstacles);
            accumT = targetT;

            const float relX = p.x - refRootPos.x;
            const float relZ = p.z - refRootPos.z;
            const float fwdX = std::sin(y);
            const float fwdZ = std::cos(y);
            futureSamples[i] = MotionTrajectorySample{
                .timeOffsetSec = targetT,
                .worldPos = p,
                .worldVel = v,
                .worldYawRad = y,
                .localPosXZ = worldVecToRootLocalXZ(relX, relZ),
                .localFacingXZ = worldVecToRootLocalXZ(fwdX, fwdZ),
            };
        }

        // Approximate past -0.20s position in root-local frame via backward kinematics
        const float pastRelX = (worldPos.x - worldVel.x * 0.20f) - refRootPos.x;
        const float pastRelZ = (worldPos.z - worldVel.z * 0.20f) - refRootPos.z;
        pastPosLocalXZ = worldVecToRootLocalXZ(pastRelX, pastRelZ);
        return sharpChange;
    }

    // Soft radial root clamping ("Code vs Data Driven Displacement"): keeps live character root
    // within maxLagM of the responsive Simulation Bone without hard visual pops.
    float clampRootPosXZ(float3& rootWorldPos, float maxLagM) const
    {
        const float dx = rootWorldPos.x - worldPos.x;
        const float dz = rootWorldPos.z - worldPos.z;
        const float lag = std::hypot(dx, dz);
        if (maxLagM > 1e-4f && lag > maxLagM) {
            const float s = maxLagM / lag;
            rootWorldPos.x = worldPos.x + dx * s;
            rootWorldPos.z = worldPos.z + dz * s;
            return maxLagM;
        }
        return lag;
    }
};

// ============================================================================
// Layer 1: IMotionSynthesisBackend (Uniform Query -> Uniform Frame Contract)
// ============================================================================

struct MotionControlQuery {
    float dtSeconds = 1.0f / 60.0f;
    bool resetState = false;
    bool forceResearch = false;

    // 12-D Future Trajectory Features (in character root local space)
    std::array<float2, kMotionTrajectoryHorizonCount> futurePosXZ{};
    std::array<float2, kMotionTrajectoryHorizonCount> futureFacingXZ{};
    float2 pastPosXZ{0.0f, 0.0f};

    // 15-D Live Pose Matching Features (in character root local space)
    float3 leftFootPosLocal{0.0f, 0.0f, 0.0f};
    float3 rightFootPosLocal{0.0f, 0.0f, 0.0f};
    float3 leftFootVelLocal{0.0f, 0.0f, 0.0f};
    float3 rightFootVelLocal{0.0f, 0.0f, 0.0f};
    float3 hipVelLocal{0.0f, 0.0f, 0.0f};

    // Control Context & Conditioning Channels
    float simSpeedMps = 0.0f;
    float desiredSpeedMps = 0.0f;
    float desiredMoveLocalAngleRad = 0.0f; // Relative angle of desired velocity vs current facing
    float headingErrorRad = 0.0f;          // Desired facing yaw - current facing yaw
    CharacterMotionGait gait = CharacterMotionGait::Idle;
    bool strafeMode = false;
    float styleWeight = 0.0f;
    float terrainSlopePitchRad = 0.0f;
};

struct MotionSynthesisFrame {
    // Mode A (Clip-Reference Output: StateMachineAdapter / ClassicMotionMatchingBackend)
    CharacterAnimStateId recommendedState = CharacterAnimStateId::Idle;
    uint32_t selectedClipId = UINT32_MAX;
    float selectedClipTimeSec = 0.0f;
    bool selectedClipLoop = true;
    float recommendedPlaybackSpeed = 1.0f;

    // Mode B (Direct Core-Bone Pose Output: LearnedMotionMatchingBackend / Neural Residual)
    bool writesDirectCorePose = false;
    std::span<const uint16_t> coreBoneIndices{};
    std::span<const AnimDecomposedTrs> coreBoneLocalTrs{};

    // Unified Motion & Contact Outputs
    float3 rootDeltaLocalPos{0.0f, 0.0f, 0.0f};
    float rootDeltaYawRad = 0.0f;
    float2 footContactProb{1.0f, 1.0f}; // [Left, Right] in [0..1]
    bool poseCutTriggered = false;      // Triggers ozz SoA Dead Blending seamlessly!
    float suggestedBlendHalflifeSec = 0.12f;

    // Unified Telemetry for Live Editor Panel & 60 Hz Audits
    const char* backendTag = "StateMachineAdapter";
    float matchCost = 0.0f;
    float evalMicros = 0.0f;
    uint32_t activeClusterOrClipId = 0u;
};

class IMotionSynthesisBackend {
public:
    virtual ~IMotionSynthesisBackend() = default;
    virtual const char* name() const = 0;
    virtual CharacterMotionBackendKind kind() const = 0;
    virtual bool isReady() const = 0;
    virtual void reset() = 0;
    virtual bool step(const MotionControlQuery& query, MotionSynthesisFrame& outFrame) = 0;
};

// ============================================================================
// Layer 2: INeuralModelRuntime (Pluggable Inference Engine for M6.4 LMM/Residual)
// ============================================================================

class INeuralModelRuntime {
public:
    virtual ~INeuralModelRuntime() = default;
    virtual const char* runtimeName() const = 0;
    virtual bool load(const std::filesystem::path& modelPath, std::string* outError = nullptr) = 0;
    virtual bool isLoaded() const = 0;
    virtual uint32_t inputDim() const = 0;
    virtual uint32_t outputDim() const = 0;
    virtual void forward(std::span<const float> inFeatures, std::span<float> outFeatures) const = 0;
};

// ============================================================================
// M6.1 Built-in Baseline Backend: StateMachineMotionSynthesisAdapter
// Implements IMotionSynthesisBackend directly on top of the verified ozz state
// machine + Dead Blending, proving the full real-time controller, spring bone,
// trajectory prediction, and hot-swap interface end-to-end before M6.2/M6.4!
// ============================================================================

class StateMachineMotionSynthesisAdapter final : public IMotionSynthesisBackend {
public:
    const char* name() const override { return "M6.1 State-Machine Adapter (ozz + Dead Blend)"; }
    CharacterMotionBackendKind kind() const override { return CharacterMotionBackendKind::StateMachineAdapter; }
    bool isReady() const override { return true; }

    void reset() override
    {
        currentState_ = CharacterAnimStateId::Idle;
        stateHoldSec_ = 0.0f;
        cutCooldownSec_ = 0.0f;
    }

    bool step(const MotionControlQuery& query, MotionSynthesisFrame& outFrame) override
    {
        if (query.resetState) {
            reset();
        }
        const float dt = std::max(query.dtSeconds, 0.0f);
        stateHoldSec_ += dt;
        cutCooldownSec_ = std::max(0.0f, cutCooldownSec_ - dt);

        // Evaluate desired locomotion state with hysteresis to prevent chatter around thresholds
        CharacterAnimStateId desiredState = currentState_;
        const float spd = query.simSpeedMps;
        const float reqSpd = query.desiredSpeedMps;
        const float absHeadErrDeg = std::abs(query.headingErrorRad) * (180.0f / kMotionPi);

        if (spd < 0.14f && reqSpd < 0.12f) {
            if (absHeadErrDeg > 58.0f && stateHoldSec_ > 0.14f) {
                if (absHeadErrDeg > 135.0f) {
                    desiredState = CharacterAnimStateId::Turn180;
                } else {
                    desiredState = (query.headingErrorRad > 0.0f)
                        ? CharacterAnimStateId::TurnLeft
                        : CharacterAnimStateId::TurnRight;
                }
            } else {
                desiredState = CharacterAnimStateId::Idle;
            }
        } else {
            // Active locomotion: Walk vs Run (hysteresis band 1.75 .. 2.05 m/s)
            if (currentState_ == CharacterAnimStateId::Run) {
                desiredState = (spd < 1.68f && reqSpd < 1.85f)
                    ? CharacterAnimStateId::Walk
                    : CharacterAnimStateId::Run;
            } else {
                desiredState = (spd > 1.98f || query.gait == CharacterMotionGait::Run || query.gait == CharacterMotionGait::Sprint)
                    ? CharacterAnimStateId::Run
                    : CharacterAnimStateId::Walk;
            }
        }

        bool triggeredCut = false;
        if (desiredState != currentState_ && (cutCooldownSec_ <= 0.0f || query.forceResearch)) {
            currentState_ = desiredState;
            stateHoldSec_ = 0.0f;
            cutCooldownSec_ = 0.10f;
            triggeredCut = true;
        } else if (query.forceResearch && cutCooldownSec_ <= 0.0f) {
            // Sharp direction reversal while moving triggers a crisp Dead-Blend momentum absorb
            cutCooldownSec_ = 0.12f;
            triggeredCut = true;
        }

        // Compute playback speed matched to live simulation speed vs nominal clip speed
        float playSpeed = 1.0f;
        if (currentState_ == CharacterAnimStateId::Walk) {
            playSpeed = std::clamp(spd / 1.08f, 0.55f, 1.55f);
        } else if (currentState_ == CharacterAnimStateId::Run) {
            playSpeed = std::clamp(spd / 3.25f, 0.65f, 1.45f);
        }

        // Simple kinematic cost proxy (distance between predicted +0.4s trajectory and current heading)
        const float2 pMid = query.futurePosXZ[1];
        const float predDist = std::hypot(pMid.x, pMid.y);
        const float expectedDist = spd * kMotionTrajectoryHorizonSec[1];

        outFrame = MotionSynthesisFrame{};
        outFrame.recommendedState = currentState_;
        outFrame.selectedClipLoop = !characterAnimStateIsOneShot(currentState_);
        outFrame.recommendedPlaybackSpeed = playSpeed;
        outFrame.writesDirectCorePose = false;
        outFrame.rootDeltaLocalPos = float3(0.0f, 0.0f, spd * dt);
        outFrame.rootDeltaYawRad = std::clamp(query.headingErrorRad, -3.5f * dt, 3.5f * dt);
        outFrame.footContactProb = (currentState_ == CharacterAnimStateId::Idle)
            ? float2(1.0f, 1.0f)
            : float2(0.5f, 0.5f);
        outFrame.poseCutTriggered = triggeredCut;
        outFrame.suggestedBlendHalflifeSec = (currentState_ == CharacterAnimStateId::Run) ? 0.095f : 0.125f;
        outFrame.backendTag = "StateMachineAdapter";
        outFrame.matchCost = std::abs(predDist - expectedDist) + 0.25f * std::abs(query.headingErrorRad);
        outFrame.activeClusterOrClipId = static_cast<uint32_t>(currentState_);
        return true;
    }

private:
    CharacterAnimStateId currentState_ = CharacterAnimStateId::Idle;
    float stateHoldSec_ = 0.0f;
    float cutCooldownSec_ = 0.0f;
};

} // namespace metallic::render
