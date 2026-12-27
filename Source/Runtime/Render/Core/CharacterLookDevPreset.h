#pragma once

#include "Runtime/IO/DocumentFile.h"
#include "Runtime/Render/Core/CharacterCameraPresets.h"
#include "Runtime/Render/Core/StudioLightingPresets.h"
#include "Runtime/Render/GAPI/RHIResult.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace metallic::render {

inline constexpr const char* kCharacterLookDevPresetSchema = "Metallic.CharacterLookDevPreset";
inline constexpr uint32_t kCharacterLookDevPresetSchemaVersion = 1u;
inline constexpr std::string_view kCharacterLookDevPresetExtension = ".lookdev_preset.json";
inline constexpr const char* kDefaultLookDevPresetRelativeDir =
    "Asset/LookDev/GroomShowcase/LocalCharacters/LookDevPresets";
inline constexpr const char* kDepthOfFieldGraphNodeName = "DepthOfField";

// ============================================================================
// Cinematic Depth of Field Runtime Controls (matched to DepthOfFieldPass node)
// ============================================================================
struct CharacterDoFControls {
    bool enabled = false;
    bool autoFocusFace = true;
    float fStop = 2.8f;                // Aperture f-number [1.0..22.0] (UI [1.4..16.0])
    float focusDistanceM = 1.8f;       // Focus distance in meters along camera forward axis [0.05..50.0]
    float maxBlurRadiusPx = 32.0f;     // 1080p-equivalent full-res max bokeh radius [4.0..48.0]
    float bokehHighlightBoost = 0.35f; // Specular/emissive bokeh highlight boost [0.0..2.0]

    bool operator==(const CharacterDoFControls&) const = default;
};

inline void clampCharacterDoFControls(CharacterDoFControls& dof)
{
    auto finiteOr = [](float value, float fallback) -> float {
        return std::isfinite(value) ? value : fallback;
    };
    dof.fStop = std::clamp(finiteOr(dof.fStop, 2.8f), 1.0f, 22.0f);
    dof.focusDistanceM = std::clamp(finiteOr(dof.focusDistanceM, 1.8f), 0.05f, 50.0f);
    dof.maxBlurRadiusPx = std::clamp(finiteOr(dof.maxBlurRadiusPx, 32.0f), 4.0f, 48.0f);
    dof.bokehHighlightBoost = std::clamp(finiteOr(dof.bokehHighlightBoost, 0.35f), 0.0f, 2.0f);
}

// ============================================================================
// LookDev Preset Data Model (Schema v1: M3.1-M3.5 Complete Character State)
// ============================================================================
enum class CharacterGroomLayerRole : uint8_t {
    Scalp = 0,
    Eyelashes = 1,
    Eyebrows = 2,
};

struct CharacterLookDevGroomState {
    std::string scalpHairstyleAssetPath; // Relative to repo root with '/' separators when possible
    std::string scalpHairstyleName;
    bool scalpVisible = true;
    bool eyelashesVisible = true;
    bool eyebrowsVisible = true;
    GroomHairAppearanceOverride hairAppearance{};
};

struct CharacterLookDevRigState {
    bool enabled = true;
    CharacterPosePreset posePreset = CharacterPosePreset::RelaxedStudio;
    std::string animationClipPath; // Relative to repo root with '/' separators when possible
    bool clipPlaying = true;
    bool clipLoop = true;
    float clipPlaybackSpeed = 1.0f;
    float clipCrossFadeDurationSec = 0.28f;
    bool clipAdditiveBreathing = true;
    bool clipFloorContactIk = true;
    bool useDualQuaternionSkinning = true;
    bool legIkEnabled = true;
    float walkCadenceHz = 0.78f;
    float walkStrideScale = 1.0f;

    HighHeelPostureMode highHeelMode = HighHeelPostureMode::Auto;
    float proceduralHeelHeightMeters = 0.0f;

    bool breathingEnabled = true;
    float breathingRateHz = 0.25f;
    float breathingAmplitude = 1.0f;

    bool idleMicroMotionEnabled = true;
    float idleMicroMotionScale = 1.0f;

    bool softBodyEnabled = true;
    float softBodyAmplitude = 1.0f;
    float softBodyStiffness = 1.0f;
    float softBodyDamping = 1.0f;

    bool smpPhysicsEnabled = true;
    bool smpBodyCollisionEnabled = true;
    bool smpLeafFlutterEnabled = true;
    float smpStiffness = 0.65f;
    float smpDamping = 4.5f;
    float smpGravityScale = 1.0f;
    float smpWindStrength = 0.65f;
    float smpWindAzimuthDeg = 35.0f;
    float smpWindTurbulence = 0.45f;

    bool facialAnimationEnabled = true;
    bool autoBlinkEnabled = true;
    float blinkIntervalSeconds = 3.8f;
    float blinkClosurePeak = 0.90f;

    CharacterEyeGazeMode eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
    bool eyeMicroSaccadesEnabled = true;
    float eyeSaccadeAmplitudeDeg = 2.0f;
    float eyeManualYawDeg = 0.0f;
    float eyeManualPitchDeg = 0.0f;
    float eyelidGazeFollowStrength = 0.85f;
    // M4.4 Physiological Eye-Lid Coupling, Micro-Breath Lip Parting & RaceMenu Head+Neck+Eye Gaze
    bool headGazeFollowEnabled = true;
    float headGazeFollowWeight = 0.72f;
    float headGazeMaxYawDeg = 36.0f;
    float headGazeMaxPitchDeg = 20.0f;
    float headGazeSmoothingSec = 0.22f;
    float eyelidYawCouplingStrength = 0.65f;
    float gazeBrowLiftStrength = 0.55f;
    bool breathLipPartingEnabled = true;
    float breathLipPartingAmplitude = 1.0f;

    CharacterFacialExpressionPreset facialExpressionPreset = CharacterFacialExpressionPreset::Neutral;
    std::map<std::string, float> facialMorphOverrides; // Delta/custom Face slider overrides vs facialExpressionPreset
    std::map<std::string, float> bodyMorphWeights;     // Non-zero body/outfit morph weights
    // M4.2 OpenRigLogic DNA Evaluator
    bool rigLogicEnabled = true;
    std::string rigLogicDnaPath;
    std::map<std::string, float> rigLogicGuiControls;  // Non-zero DNA GUI control values
    // M4.3 Dynamic Facial Wrinkle Shading
    bool dynamicWrinklesEnabled = true;
    float dynamicWrinkleNormalStrength = 1.0f;
    float dynamicWrinkleCavityStrength = 1.0f;
    float dynamicWrinkleRoughnessStrength = 1.0f;
    // M4.5A Corneal Optics, Tear-Line Meniscus Wetness & Dynamic Cheek Blush
    bool eyeOpticsEnabled = true;
    float eyeOpticsStrength = 1.0f;
    bool tearLineWetnessEnabled = true;
    float tearLineWetnessStrength = 1.0f;
    bool cheekBlushEnabled = true;
    float cheekBlushStrength = 1.0f;
    float cheekBlushBase = 0.25f;
    // M4.5B Multi-HKX Animation State Machine & Timeline Choreography
    CharacterAnimStateId animTargetState = CharacterAnimStateId::Idle;
    CharacterAnimTimelinePreset animTimelinePreset = CharacterAnimTimelinePreset::Off;
    bool animTimelineLoop = true;
    bool animApplyTurnRootYaw = true;
    bool animTimelineSyncExpressions = true;
    float animStateBlendScale = 1.0f;
    // M5.1 / M5.2 ozz-animation SIMD Backend, Layered Blending & IK
    bool ozzAnimationEnabled = true;
    CharacterOzzPartialMask ozzPartialMask = CharacterOzzPartialMask::Off;
    std::string ozzPartialClipName = "Ashe_Wave";
    float ozzPartialWeight = 1.0f;
    float ozzPartialPlaybackSpeed = 1.0f;
    bool ozzPartialLoop = true;
    bool ozzAdditiveLayerEnabled = false;
    std::string ozzAdditiveClipName = "Goetia_MageIdle";
    float ozzAdditiveWeight = 0.65f;
    CharacterOzzPartialMask ozzAdditiveMask = CharacterOzzPartialMask::UpperBody;
    float ozzAdditivePlaybackSpeed = 1.0f;
    bool ozzTwoBoneIkEnabled = true;
    float ozzLegIkSoften = 0.97f;
    bool ozzAimIkEnabled = true;
    // M5.3 ozz Foot-Locking, Pelvis Drop Compensation & Ankle Floor Alignment
    bool ozzFootLockEnabled = true;
    float ozzFootLockWeight = 1.0f;
    float ozzFootLockEngageHeightM = 0.028f;
    float ozzFootLockReleaseHeightM = 0.055f;
    float ozzFootLockEngageSpeedMps = 0.55f;
    bool ozzFootAnkleAlignEnabled = true;
    float ozzFootAnkleAlignStrength = 0.88f;
    float ozzFootPelvisDropMaxM = 0.035f;
    // M5.4A World Root Motion, Stride Velocity Extraction & Path Choreography
    CharacterRootMotionMode rootMotionMode = CharacterRootMotionMode::InPlace;
    float rootMotionSpeedScale = 1.0f;
    float rootMotionRunwayLengthM = 3.2f;
    float rootMotionCircleRadiusM = 1.35f;
    bool rootMotionCircleClockwise = false;
    float rootMotionTurnHoldSec = 2.0f;
    // M5.4B Slope / Stairs Terrain Adaptation, Pelvis Drop & 3D Ankle Surface-Normal Alignment
    bool terrainAdaptationEnabled = true;
    CharacterTerrainMode terrainMode = CharacterTerrainMode::AutoScene;
    float terrainNormalAlignStrength = 0.92f;
    float terrainMaxSlopeDeg = 32.0f;
    float terrainMaxPelvisDropM = 0.16f;
    // M5.4C Dual-Arm ozz::IKTwoBoneJob, Handrail Sliding Contact IK, 15-Bone Grips & Handheld Props
    bool handIkEnabled = true;
    float armIkSoften = 0.96f;
    float armClavicleLeadWeight = 0.22f;
    float forearmTwistDistribution = 0.90f;
    bool handrailContactEnabled = true;
    float handrailContactWeight = 1.0f;
    bool worldReachEnabled = false;
    bool worldReachRightHand = true;
    float3 worldReachTargetPos{-0.34f, 1.24f, 0.36f};
    float worldReachWeight = 1.0f;
    bool worldReachGazeGlance = true;
    CharacterHandheldPropPreset handheldPropPreset = CharacterHandheldPropPreset::None;
    bool propPendulumEnabled = true;
    float propPendulumAmplitude = 1.0f;
    bool propTwoHandedIkEnabled = true;
    // M5.5A Full-Body Inertial COM Posture, Stride/Orientation Warping & Auto Turn-in-Place
    bool inertialPostureEnabled = true;
    float inertialPostureStrength = 1.0f;
    float inertialMaxPitchDeg = 16.0f;
    float inertialMaxBankDeg = 18.0f;
    float inertialSlopeLeanGain = 0.52f;
    float inertialPropCounterGain = 1.0f;
    bool strideWarpingEnabled = true;
    float strideWarpStrength = 1.0f;
    bool orientationWarpingEnabled = true;
    float orientationWarpMaxDeg = 22.0f;
    bool turnInPlaceEnabled = true;
    float turnInPlaceTriggerDeg = 62.0f;
    float turnInPlaceDwellSec = 0.28f;
    // M5.5B World Prop Pickup / Carry / Place & Hand-to-Hand Transfer State Machine
    CharacterPropInteractMode propInteractMode = CharacterPropInteractMode::Off;
    uint8_t propInteractSourcePedestal = 0u;
    uint8_t propInteractDestPedestal = 1u;
    bool propInteractAutoHandTransfer = true;
    bool propInteractPreferredHandRight = true;
    float propInteractSpeedScale = 1.0f;
    float propInteractSpineBendDeg = 11.0f;
    bool propInteractGazeLock = true;
    // M6.1 Implementation-Agnostic Motion Synthesis, SoA Dead Blending & Interactive Play Control
    bool deadBlendingEnabled = true;
    float deadBlendHalflifeSec = 0.11f;
    float deadBlendDurationSec = 0.26f;
    CharacterMotionControlMode motionControlMode = CharacterMotionControlMode::Off;
    CharacterMotionBackendKind motionBackendKind = CharacterMotionBackendKind::StateMachineAdapter;
    float motionControlWalkSpeedMps = 1.15f;
    float motionControlRunSpeedMps = 2.65f;
    float motionControlSprintSpeedMps = 3.85f;
    float motionControlPosHalflifeSec = 0.22f;
    float motionControlRotHalflifeSec = 0.16f;
    float motionControlRootClampM = 0.14f;
    bool motionControlStageBoundsClamp = true;
    bool motionControlDebugTrajectory = true;
    // M6.2 Classic Motion Matching
    CharacterMotionStyle motionMatchingStyle = CharacterMotionStyle::Runway;
    float motionMatchingTrajectoryWeight = 1.35f;
    float motionMatchingPoseWeight = 1.00f;
    float motionMatchingContinuationBias = 0.32f;
    float motionMatchingSearchIntervalSec = 0.10f;
    bool motionMatchingAllowDodge = false;
    // M6.3 Neural Learned Motion Matching
    bool lmmStyleMorphEnabled = false;
    std::array<float, kLmmStyleDim> lmmStyleWeights = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    float lmmManifoldAnchorRate = 0.14f;
    // M4.5C Parallel Procedural Facial Performance & Soft-Speech Viseme Timeline
    CharacterFacialPerformancePreset facialPerformancePreset = CharacterFacialPerformancePreset::Off;
    bool facialPerformancePlaying = true;
    bool facialPerformanceLoop = true;
    bool facialPerformanceSyncBodyTimeline = true;
    bool facialPerformanceSpeechEnabled = true;
    bool facialPerformanceHeadGazeAccents = true;
    float facialPerformanceSpeed = 1.0f;
    float facialPerformanceIntensity = 1.0f;
    float facialPerformanceSpeechIntensity = 0.85f;
};

struct CharacterLookDevPreset {
    uint32_t schemaVersion = kCharacterLookDevPresetSchemaVersion;
    std::string name;
    std::string notes;
    std::string savedTimestamp; // ISO-8601 UTC timestamp, e.g. "2026-12-12T22:00:00Z"

    std::string outfitScenePath; // Relative to repo root with '/' separators when inside repo
    std::map<std::string, bool> outfitSlotVisibility; // Modular outfit slotId -> enabled

    CharacterLookDevGroomState groom{};
    CharacterLookDevRigState rig{};
    StudioLightingControls lighting{};
    CharacterCameraControls camera{};
    CharacterDoFControls dof{};
};

// The editor updates only the preset it loaded or saved. Distinct names can
// map to the same sanitized filename, even within one editing session.
struct LookDevPresetRevision {
    std::filesystem::path path;
    std::string name;
    io::DocumentText contents;
};

struct DiscoveredLookDevPreset {
    std::string name;
    std::string notes;
    std::string savedTimestamp;
    std::string outfitScenePath;
    std::filesystem::path filePath;
};

// ============================================================================
// Enum Canonical Slugs & Parsers
// ============================================================================
namespace detail {

inline std::string normalizeLookDevToken(std::string_view text)
{
    std::string key;
    key.reserve(text.size());
    for (const unsigned char c : text) {
        if (std::isalnum(c)) {
            key.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    return key;
}

inline std::string toLowerAsciiCopy(std::string_view text)
{
    std::string out;
    out.reserve(text.size());
    for (const unsigned char c : text) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

inline std::filesystem::path resolveRepoRoot(const std::filesystem::path& repoRoot)
{
    if (!repoRoot.empty()) {
        return repoRoot;
    }
#ifdef PROJECT_SOURCE_DIR
    return std::filesystem::path(PROJECT_SOURCE_DIR);
#else
    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec);
    return ec ? std::filesystem::path(".") : cwd;
#endif
}

inline bool readOptionalBool(
    const nlohmann::json& obj,
    const char* key,
    bool& outValue,
    std::string_view section,
    std::string& outError)
{
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return true;
    }
    if (!it->is_boolean()) {
        outError = "Field '" + std::string(section) + "." + key + "' must be a boolean.";
        return false;
    }
    outValue = it->get<bool>();
    return true;
}

inline bool readOptionalFloat(
    const nlohmann::json& obj,
    const char* key,
    float minValue,
    float maxValue,
    float& outValue,
    std::string_view section,
    std::string& outError)
{
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return true;
    }
    if (!it->is_number()) {
        outError = "Field '" + std::string(section) + "." + key + "' must be a number.";
        return false;
    }
    const double raw = it->get<double>();
    if (!std::isfinite(raw)) {
        outError = "Field '" + std::string(section) + "." + key + "' must be a finite number.";
        return false;
    }
    const double clamped = std::clamp(raw, static_cast<double>(minValue), static_cast<double>(maxValue));
    outValue = static_cast<float>(clamped);
    return true;
}

inline bool readOptionalString(
    const nlohmann::json& obj,
    const char* key,
    std::string& outValue,
    std::string_view section,
    std::string& outError)
{
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return true;
    }
    if (!it->is_string()) {
        outError = "Field '" + std::string(section) + "." + key + "' must be a string.";
        return false;
    }
    outValue = it->get<std::string>();
    return true;
}

inline bool readOptionalFloat3(
    const nlohmann::json& obj,
    const char* key,
    float minValue,
    float maxValue,
    float3& outValue,
    std::string_view section,
    std::string& outError)
{
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return true;
    }
    if (!it->is_array() || it->size() != 3u) {
        outError = "Field '" + std::string(section) + "." + key + "' must be a 3-element number array.";
        return false;
    }
    float vals[3]{};
    for (size_t i = 0u; i < 3u; ++i) {
        const auto& elem = (*it)[i];
        if (!elem.is_number()) {
            outError = "Field '" + std::string(section) + "." + key + "[" + std::to_string(i) + "]' must be a number.";
            return false;
        }
        const double raw = elem.get<double>();
        if (!std::isfinite(raw)) {
            outError = "Field '" + std::string(section) + "." + key + "[" + std::to_string(i) + "]' must be finite.";
            return false;
        }
        const double clamped = std::clamp(raw, static_cast<double>(minValue), static_cast<double>(maxValue));
        vals[i] = static_cast<float>(clamped);
    }
    outValue = float3(vals[0], vals[1], vals[2]);
    return true;
}

inline bool readOptionalBoolMap(
    const nlohmann::json& obj,
    const char* key,
    std::map<std::string, bool>& outMap,
    std::string_view section,
    std::string& outError)
{
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return true;
    }
    if (!it->is_object()) {
        outError = "Field '" + std::string(section) + "." + key + "' must be a JSON object.";
        return false;
    }
    outMap.clear();
    for (auto entry = it->begin(); entry != it->end(); ++entry) {
        if (entry.key().empty()) {
            continue;
        }
        if (!entry.value().is_boolean()) {
            outError = "Entry '" + std::string(section) + "." + key + "." + entry.key() + "' must be a boolean.";
            return false;
        }
        outMap.emplace(entry.key(), entry.value().get<bool>());
    }
    return true;
}

inline bool readOptionalFloatMap(
    const nlohmann::json& obj,
    const char* key,
    float minValue,
    float maxValue,
    std::map<std::string, float>& outMap,
    std::string_view section,
    std::string& outError)
{
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        return true;
    }
    if (!it->is_object()) {
        outError = "Field '" + std::string(section) + "." + key + "' must be a JSON object.";
        return false;
    }
    outMap.clear();
    for (auto entry = it->begin(); entry != it->end(); ++entry) {
        if (entry.key().empty()) {
            continue;
        }
        if (!entry.value().is_number()) {
            outError = "Entry '" + std::string(section) + "." + key + "." + entry.key() + "' must be a number.";
            return false;
        }
        const double raw = entry.value().get<double>();
        if (!std::isfinite(raw)) {
            outError = "Entry '" + std::string(section) + "." + key + "." + entry.key() + "' must be finite.";
            return false;
        }
        const double clamped = std::clamp(raw, static_cast<double>(minValue), static_cast<double>(maxValue));
        outMap.emplace(entry.key(), static_cast<float>(clamped));
    }
    return true;
}

inline float finiteOrClamp(float value, float fallback, float minValue, float maxValue)
{
    return std::clamp(std::isfinite(value) ? value : fallback, minValue, maxValue);
}

inline std::string stripPresetExtension(std::string filename)
{
    const std::string low = toLowerAsciiCopy(filename);
    if (low.size() > kCharacterLookDevPresetExtension.size() &&
        low.ends_with(kCharacterLookDevPresetExtension)) {
        filename.resize(filename.size() - kCharacterLookDevPresetExtension.size());
    } else if (low.size() > 5u && low.ends_with(".json")) {
        filename.resize(filename.size() - 5u);
    }
    return filename;
}

} // namespace detail

inline const char* characterPosePresetName(CharacterPosePreset preset)
{
    switch (preset) {
    case CharacterPosePreset::BindAPose:             return "bind";
    case CharacterPosePreset::RelaxedStudio:         return "relaxed";
    case CharacterPosePreset::Runway:                return "runway";
    case CharacterPosePreset::CatwalkWalk:           return "walk";
    case CharacterPosePreset::AnimationClip:         return "clip";
    case CharacterPosePreset::AnimationStateMachine: return "state_machine";
    }
    return "relaxed";
}

inline bool parseCharacterPosePreset(std::string_view text, CharacterPosePreset& outPreset)
{
    const std::string key = detail::normalizeLookDevToken(text);
    if (key == "bind" || key == "apose" || key == "bindapose") {
        outPreset = CharacterPosePreset::BindAPose;
        return true;
    }
    if (key == "relaxed" || key == "relaxedstudio" || key == "studio") {
        outPreset = CharacterPosePreset::RelaxedStudio;
        return true;
    }
    if (key == "runway") {
        outPreset = CharacterPosePreset::Runway;
        return true;
    }
    if (key == "walk" || key == "catwalk" || key == "catwalkwalk") {
        outPreset = CharacterPosePreset::CatwalkWalk;
        return true;
    }
    if (key == "clip" || key == "anim" || key == "animation" || key == "animationclip" || key == "hkx") {
        outPreset = CharacterPosePreset::AnimationClip;
        return true;
    }
    if (key == "statemachine" || key == "animationstatemachine" || key == "sm" || key == "timeline" || key == "choreography") {
        outPreset = CharacterPosePreset::AnimationStateMachine;
        return true;
    }
    return false;
}

inline const char* highHeelPostureModeName(HighHeelPostureMode mode)
{
    switch (mode) {
    case HighHeelPostureMode::Auto:                return "auto";
    case HighHeelPostureMode::Flat:                return "flat";
    case HighHeelPostureMode::PrePosedBaked:       return "pre-posed-baked";
    case HighHeelPostureMode::ProceduralAnklePose: return "procedural";
    }
    return "auto";
}

inline bool parseHighHeelPostureMode(std::string_view text, HighHeelPostureMode& outMode)
{
    const std::string key = detail::normalizeLookDevToken(text);
    if (key == "auto" || key == "manifest") {
        outMode = HighHeelPostureMode::Auto;
        return true;
    }
    if (key == "flat") {
        outMode = HighHeelPostureMode::Flat;
        return true;
    }
    if (key == "preposedbaked" || key == "preposed" || key == "baked") {
        outMode = HighHeelPostureMode::PrePosedBaked;
        return true;
    }
    if (key == "procedural" || key == "proceduralanklepose" || key == "ankle") {
        outMode = HighHeelPostureMode::ProceduralAnklePose;
        return true;
    }
    return false;
}

inline const char* characterFacialExpressionPresetName(CharacterFacialExpressionPreset preset)
{
    switch (preset) {
    case CharacterFacialExpressionPreset::Neutral:     return "neutral";
    case CharacterFacialExpressionPreset::SoftSmile:   return "soft-smile";
    case CharacterFacialExpressionPreset::WarmSmile:   return "warm-smile";
    case CharacterFacialExpressionPreset::Surprised:   return "surprised";
    case CharacterFacialExpressionPreset::Pensive:     return "pensive";
    case CharacterFacialExpressionPreset::Fierce:      return "fierce";
    case CharacterFacialExpressionPreset::PlayfulWink: return "wink";
    case CharacterFacialExpressionPreset::EyesClosed:  return "closed";
    }
    return "neutral";
}

inline bool parseCharacterFacialExpressionPreset(std::string_view text, CharacterFacialExpressionPreset& outPreset)
{
    const std::string key = detail::normalizeLookDevToken(text);
    if (key == "neutral" || key == "none") {
        outPreset = CharacterFacialExpressionPreset::Neutral;
        return true;
    }
    if (key == "softsmile") {
        outPreset = CharacterFacialExpressionPreset::SoftSmile;
        return true;
    }
    if (key == "warmsmile" || key == "smile") {
        outPreset = CharacterFacialExpressionPreset::WarmSmile;
        return true;
    }
    if (key == "surprised" || key == "surprise") {
        outPreset = CharacterFacialExpressionPreset::Surprised;
        return true;
    }
    if (key == "pensive" || key == "sad") {
        outPreset = CharacterFacialExpressionPreset::Pensive;
        return true;
    }
    if (key == "fierce" || key == "angry") {
        outPreset = CharacterFacialExpressionPreset::Fierce;
        return true;
    }
    if (key == "wink" || key == "playfulwink") {
        outPreset = CharacterFacialExpressionPreset::PlayfulWink;
        return true;
    }
    if (key == "closed" || key == "eyesclosed") {
        outPreset = CharacterFacialExpressionPreset::EyesClosed;
        return true;
    }
    return false;
}

inline const char* characterEyeGazeModeName(CharacterEyeGazeMode mode)
{
    switch (mode) {
    case CharacterEyeGazeMode::Forward:      return "forward";
    case CharacterEyeGazeMode::LookAtCamera: return "camera";
    case CharacterEyeGazeMode::Manual:       return "manual";
    }
    return "camera";
}

inline const char* characterRootMotionModeName(CharacterRootMotionMode mode)
{
    switch (mode) {
    case CharacterRootMotionMode::InPlace:          return "inplace";
    case CharacterRootMotionMode::FreeLocomotion:   return "free";
    case CharacterRootMotionMode::RunwayCatwalk:    return "runway";
    case CharacterRootMotionMode::CircularShowcase: return "circle";
    }
    return "inplace";
}

inline bool parseCharacterRootMotionMode(std::string_view text, CharacterRootMotionMode& outMode)
{
    const std::string key = detail::normalizeLookDevToken(text);
    if (key == "inplace" || key == "treadmill" || key == "off" || key == "none") {
        outMode = CharacterRootMotionMode::InPlace;
        return true;
    }
    if (key == "free" || key == "freelocomotion" || key == "world" || key == "locomotion") {
        outMode = CharacterRootMotionMode::FreeLocomotion;
        return true;
    }
    if (key == "runway" || key == "runwaycatwalk" || key == "catwalk") {
        outMode = CharacterRootMotionMode::RunwayCatwalk;
        return true;
    }
    if (key == "circle" || key == "circular" || key == "circularshowcase" || key == "orbit" || key == "patrol") {
        outMode = CharacterRootMotionMode::CircularShowcase;
        return true;
    }
    return false;
}

inline const char* characterTerrainModeName(CharacterTerrainMode mode)
{
    switch (mode) {
    case CharacterTerrainMode::FlatFloor:           return "flat";
    case CharacterTerrainMode::AutoScene:           return "auto";
    case CharacterTerrainMode::RunwayRampAndStairs: return "stage";
    case CharacterTerrainMode::GentleHillSlope:     return "hill";
    }
    return "auto";
}

inline bool parseCharacterTerrainMode(std::string_view text, CharacterTerrainMode& outMode)
{
    const std::string key = detail::normalizeLookDevToken(text);
    if (key == "flat" || key == "flatfloor" || key == "off" || key == "none") {
        outMode = CharacterTerrainMode::FlatFloor;
        return true;
    }
    if (key == "auto" || key == "autoscene" || key == "scene" || key == "mesh") {
        outMode = CharacterTerrainMode::AutoScene;
        return true;
    }
    if (key == "stage" || key == "runway" || key == "runwayrampandstairs" || key == "ramp" || key == "stairs") {
        outMode = CharacterTerrainMode::RunwayRampAndStairs;
        return true;
    }
    if (key == "hill" || key == "gentlehill" || key == "gentlehillslope" || key == "slope") {
        outMode = CharacterTerrainMode::GentleHillSlope;
        return true;
    }
    return false;
}

inline const char* characterHandheldPropPresetName(CharacterHandheldPropPreset preset)
{
    switch (preset) {
    case CharacterHandheldPropPreset::None:                   return "none";
    case CharacterHandheldPropPreset::BrassLanternRight:      return "lantern-r";
    case CharacterHandheldPropPreset::BrassLanternLeft:       return "lantern-l";
    case CharacterHandheldPropPreset::CeremonialStaffRight:   return "staff-r";
    case CharacterHandheldPropPreset::CeremonialStaffTwoHand: return "staff-2h";
    }
    return "none";
}

inline bool parseCharacterHandheldPropPreset(std::string_view text, CharacterHandheldPropPreset& outPreset)
{
    const std::string key = detail::normalizeLookDevToken(text);
    if (key == "none" || key == "off" || key == "empty") {
        outPreset = CharacterHandheldPropPreset::None;
        return true;
    }
    if (key == "lanternr" || key == "lanternright" || key == "lantern" || key == "brasslanternr" || key == "brasslanternright") {
        outPreset = CharacterHandheldPropPreset::BrassLanternRight;
        return true;
    }
    if (key == "lanternl" || key == "lanternleft" || key == "brasslanternl" || key == "brasslanternleft") {
        outPreset = CharacterHandheldPropPreset::BrassLanternLeft;
        return true;
    }
    if (key == "staffr" || key == "staffright" || key == "staff" || key == "ceremonialstaffr" || key == "ceremonialstaffright") {
        outPreset = CharacterHandheldPropPreset::CeremonialStaffRight;
        return true;
    }
    if (key == "staff2h" || key == "stafftwohand" || key == "stafftwohanded" || key == "twohandstaff" || key == "ceremonialstafftwohand") {
        outPreset = CharacterHandheldPropPreset::CeremonialStaffTwoHand;
        return true;
    }
    return false;
}

inline const char* characterPropInteractModeName(CharacterPropInteractMode mode)
{
    switch (mode) {
    case CharacterPropInteractMode::Off:             return "off";
    case CharacterPropInteractMode::DeliverAtoB:     return "deliver-a-b";
    case CharacterPropInteractMode::DeliverBtoC:     return "deliver-b-c";
    case CharacterPropInteractMode::RoundTripPatrol: return "patrol";
    case CharacterPropInteractMode::PickupAndCarry:  return "pickup";
    case CharacterPropInteractMode::TransferDemo:    return "transfer";
    }
    return "off";
}

inline bool parseCharacterPropInteractMode(std::string_view text, CharacterPropInteractMode& outMode)
{
    const std::string key = detail::normalizeLookDevToken(text);
    if (key == "off" || key == "none") {
        outMode = CharacterPropInteractMode::Off;
        return true;
    }
    if (key == "deliverab" || key == "ab" || key == "atob" || key == "deliver") {
        outMode = CharacterPropInteractMode::DeliverAtoB;
        return true;
    }
    if (key == "deliverbc" || key == "bc" || key == "btoc") {
        outMode = CharacterPropInteractMode::DeliverBtoC;
        return true;
    }
    if (key == "patrol" || key == "roundtrip" || key == "roundtrippatrol" || key == "loop") {
        outMode = CharacterPropInteractMode::RoundTripPatrol;
        return true;
    }
    if (key == "pickup" || key == "pickupcarry" || key == "pickupandcarry" || key == "grab") {
        outMode = CharacterPropInteractMode::PickupAndCarry;
        return true;
    }
    if (key == "transfer" || key == "transferdemo" || key == "handoff" || key == "swap") {
        outMode = CharacterPropInteractMode::TransferDemo;
        return true;
    }
    return false;
}

inline bool parseCharacterEyeGazeMode(std::string_view text, CharacterEyeGazeMode& outMode)
{
    const std::string key = detail::normalizeLookDevToken(text);
    if (key == "forward" || key == "headaligned") {
        outMode = CharacterEyeGazeMode::Forward;
        return true;
    }
    if (key == "camera" || key == "lookat" || key == "lookatcamera") {
        outMode = CharacterEyeGazeMode::LookAtCamera;
        return true;
    }
    if (key == "manual") {
        outMode = CharacterEyeGazeMode::Manual;
        return true;
    }
    return false;
}

inline const char* studioLightingPresetSlug(StudioLightingPreset preset)
{
    switch (preset) {
    case StudioLightingPreset::SceneDefault:    return "scene-default";
    case StudioLightingPreset::DualRimWarmCool: return "dual-rim";
    case StudioLightingPreset::SoftboxBeauty:   return "softbox-beauty";
    case StudioLightingPreset::DramaticSideRim: return "dramatic-side-rim";
    case StudioLightingPreset::GoldenHour:      return "golden-hour";
    case StudioLightingPreset::NeonCyberDuo:    return "neon-cyber-duo";
    }
    return "scene-default";
}

inline bool parseStudioLightingPresetFlexible(std::string_view token, StudioLightingPreset& outPreset)
{
    if (parseStudioLightingPreset(token, outPreset)) {
        return true;
    }
    const std::string key = detail::normalizeLookDevToken(token);
    if (key == "scenedefault" || key == "default") {
        outPreset = StudioLightingPreset::SceneDefault;
        return true;
    }
    if (key == "dualrimwarmcool" || key == "dualrim") {
        outPreset = StudioLightingPreset::DualRimWarmCool;
        return true;
    }
    if (key == "softboxbeauty" || key == "softboxstudio" || key == "softbox") {
        outPreset = StudioLightingPreset::SoftboxBeauty;
        return true;
    }
    if (key == "dramaticsiderim" || key == "dramaticrim" || key == "dramatic") {
        outPreset = StudioLightingPreset::DramaticSideRim;
        return true;
    }
    if (key == "goldenhour" || key == "golden") {
        outPreset = StudioLightingPreset::GoldenHour;
        return true;
    }
    if (key == "neoncyberduo" || key == "neoncyber" || key == "neon") {
        outPreset = StudioLightingPreset::NeonCyberDuo;
        return true;
    }
    return false;
}

// ============================================================================
// Path, Timestamp & Filename Helpers
// ============================================================================
inline std::string currentUtcTimestampIso8601()
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t nowT = std::chrono::system_clock::to_time_t(now);
    std::tm utcTm{};
#if defined(_WIN32)
    gmtime_s(&utcTm, &nowT);
#else
    gmtime_r(&nowT, &utcTm);
#endif
    char buf[32]{};
    std::snprintf(
        buf,
        sizeof(buf),
        "%04d-%02d-%02dT%02d:%02d:%02dZ",
        utcTm.tm_year + 1900,
        utcTm.tm_mon + 1,
        utcTm.tm_mday,
        utcTm.tm_hour,
        utcTm.tm_min,
        utcTm.tm_sec);
    return std::string(buf);
}

inline std::filesystem::path defaultLookDevPresetDirectory(const std::filesystem::path& repoRoot = {})
{
    return (detail::resolveRepoRoot(repoRoot) / kDefaultLookDevPresetRelativeDir).lexically_normal();
}

inline std::string normalizeLookDevAssetPathForPreset(
    const std::filesystem::path& rawPath,
    const std::filesystem::path& repoRoot = {})
{
    if (rawPath.empty()) {
        return {};
    }
    const std::filesystem::path root = detail::resolveRepoRoot(repoRoot);
    std::error_code rootEc;
    const std::filesystem::path canonRoot = std::filesystem::weakly_canonical(root, rootEc);
    const std::filesystem::path baseRoot = rootEc ? root.lexically_normal() : canonRoot;

    std::filesystem::path absPath = rawPath.is_relative() ? (baseRoot / rawPath) : rawPath;
    std::error_code pathEc;
    const std::filesystem::path canonPath = std::filesystem::weakly_canonical(absPath, pathEc);
    const std::filesystem::path targetPath = pathEc ? absPath.lexically_normal() : canonPath;

    std::error_code relEc;
    const std::filesystem::path rel = std::filesystem::relative(targetPath, baseRoot, relEc);
    if (!relEc && !rel.empty() && !rel.is_absolute()) {
        const auto firstComp = rel.begin();
        if (firstComp != rel.end() && *firstComp != "..") {
            return io::pathUtf8(rel);
        }
    }
    return io::pathUtf8(rawPath.lexically_normal());
}

inline std::filesystem::path resolveLookDevPresetAssetPath(
    std::string_view storedPath,
    const std::filesystem::path& repoRoot = {})
{
    if (storedPath.empty()) {
        return {};
    }
    auto p = io::pathFromUtf8(storedPath);
    if (p.is_relative()) {
        p = detail::resolveRepoRoot(repoRoot) / p;
    }
    return p.lexically_normal();
}

inline std::string sanitizeLookDevPresetFilename(std::string_view presetName)
{
    std::string stripped = detail::stripPresetExtension(std::string(presetName));
    std::string out;
    out.reserve(stripped.size());
    bool prevUnderscore = false;
    for (const unsigned char ch : stripped) {
        if (ch >= 0x80u || std::isalnum(ch) || ch == '-' || ch == '.') {
            if (ch == '.' && !out.empty() && out.back() == '.') {
                continue;
            }
            out.push_back(static_cast<char>(ch));
            prevUnderscore = false;
        } else if (!prevUnderscore && !out.empty()) {
            out.push_back('_');
            prevUnderscore = true;
        }
    }
    while (!out.empty() && (out.front() == '_' || out.front() == '.')) {
        out.erase(out.begin());
    }
    while (!out.empty() && (out.back() == '_' || out.back() == '.')) {
        out.pop_back();
    }
    if (out.size() > 96u) {
        size_t end = 96u;
        while (end > 0u && (static_cast<unsigned char>(out[end]) & 0xc0u) == 0x80u) { --end; }
        out.resize(end);
        while (!out.empty() && (out.back() == '_' || out.back() == '.')) {
            out.pop_back();
        }
    }
    if (out.empty()) {
        return "lookdev_preset";
    }
    // Guard against Windows reserved device filenames (CON, PRN, AUX, NUL, COM1-9, LPT1-9)
    const std::string upperStem = [&]() {
        const size_t dotPos = out.find('.');
        std::string stem = (dotPos == std::string::npos) ? out : out.substr(0u, dotPos);
        std::transform(stem.begin(), stem.end(), stem.begin(),
            [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return stem;
    }();
    const bool isWindowsReserved =
        upperStem == "CON" || upperStem == "PRN" || upperStem == "AUX" || upperStem == "NUL" ||
        ((upperStem.size() == 4u) &&
         (upperStem.starts_with("COM") || upperStem.starts_with("LPT")) &&
         (upperStem[3] >= '1' && upperStem[3] <= '9'));
    if (isWindowsReserved) {
        out = "preset_" + out;
    }
    return out;
}

inline std::filesystem::path makeLookDevPresetFilePath(
    const std::filesystem::path& directory,
    std::string_view presetName)
{
    const auto filename = sanitizeLookDevPresetFilename(presetName) + std::string(kCharacterLookDevPresetExtension);
    return (directory / io::pathFromUtf8(filename)).lexically_normal();
}

// ============================================================================
// Live Scene / Groom / CharacterRig Capture & Apply Helpers
// ============================================================================
inline CharacterGroomLayerRole classifyCharacterGroomLayer(const scene::GroomInstance& inst)
{
    const std::string combined = detail::toLowerAsciiCopy(inst.name + " " + io::pathUtf8(inst.assetPath));
    if (combined.find("eyelash") != std::string::npos || combined.find("lash") != std::string::npos) {
        return CharacterGroomLayerRole::Eyelashes;
    }
    if (combined.find("eyebrow") != std::string::npos || combined.find("brow") != std::string::npos) {
        return CharacterGroomLayerRole::Eyebrows;
    }
    return CharacterGroomLayerRole::Scalp;
}

inline std::map<std::string, bool> captureOutfitSlotVisibility(const scene::Scene& scene)
{
    std::map<std::string, bool> slots;
    for (const auto& src : scene.sources()) {
        if (src.id.empty() || src.id == "character" || src.id == "main") {
            continue;
        }
        slots.emplace(src.id, src.enabled);
    }
    return slots;
}

inline bool applyOutfitSlotVisibility(scene::Scene& scene, const std::map<std::string, bool>& slotVisibility)
{
    if (slotVisibility.empty()) {
        return false;
    }
    bool anyChanged = false;
    for (const auto& src : scene.sources()) {
        if (src.id.empty() || src.id == "character" || src.id == "main") {
            continue;
        }
        if (const auto it = slotVisibility.find(src.id); it != slotVisibility.end()) {
            if (src.enabled != it->second && scene.setSourceEnabled(src.id, it->second)) {
                anyChanged = true;
            }
        }
    }
    return anyChanged;
}

inline CharacterLookDevGroomState captureCharacterGroomState(
    const scene::Scene& scene,
    const GroomSubsystem* groomSub,
    const std::filesystem::path& repoRoot = {})
{
    CharacterLookDevGroomState state{};
    bool foundScalp = false;
    for (const auto& inst : scene.groomInstances()) {
        switch (classifyCharacterGroomLayer(inst)) {
        case CharacterGroomLayerRole::Scalp:
            if (!foundScalp) {
                state.scalpHairstyleAssetPath = normalizeLookDevAssetPathForPreset(inst.assetPath, repoRoot);
                state.scalpHairstyleName = inst.name;
                state.scalpVisible = inst.visible;
                foundScalp = true;
            }
            break;
        case CharacterGroomLayerRole::Eyelashes:
            state.eyelashesVisible = inst.visible;
            break;
        case CharacterGroomLayerRole::Eyebrows:
            state.eyebrowsVisible = inst.visible;
            break;
        }
    }
    if (groomSub != nullptr) {
        state.hairAppearance = groomSub->hairAppearanceOverride();
    }
    return state;
}

inline bool applyCharacterGroomLayerVisibility(scene::Scene& scene, const CharacterLookDevGroomState& groomState)
{
    bool anyChanged = false;
    for (const auto& inst : scene.groomInstances()) {
        bool want = true;
        switch (classifyCharacterGroomLayer(inst)) {
        case CharacterGroomLayerRole::Scalp:
            want = groomState.scalpVisible;
            break;
        case CharacterGroomLayerRole::Eyelashes:
            want = groomState.eyelashesVisible;
            break;
        case CharacterGroomLayerRole::Eyebrows:
            want = groomState.eyebrowsVisible;
            break;
        }
        if (inst.visible != want && scene.setGroomInstanceVisible(inst.id, want)) {
            anyChanged = true;
        }
    }
    return anyChanged;
}

inline CharacterLookDevRigState captureCharacterRigPresetState(const CharacterRigRuntimeControls& controls)
{
    CharacterLookDevRigState state{};
    state.enabled = controls.enabled;
    state.posePreset = controls.posePreset;
    state.animationClipPath = controls.animationClipPath.empty()
        ? std::string{}
        : normalizeLookDevAssetPathForPreset(io::pathFromUtf8(controls.animationClipPath));
    state.clipPlaying = controls.clipPlaying;
    state.clipLoop = controls.clipLoop;
    state.clipPlaybackSpeed = controls.clipPlaybackSpeed;
    state.clipCrossFadeDurationSec = controls.clipCrossFadeDurationSec;
    state.clipAdditiveBreathing = controls.clipAdditiveBreathing;
    state.clipFloorContactIk = controls.clipFloorContactIk;
    state.useDualQuaternionSkinning = controls.useDualQuaternionSkinning;
    state.legIkEnabled = controls.legIkEnabled;
    state.walkCadenceHz = controls.walkCadenceHz;
    state.walkStrideScale = controls.walkStrideScale;
    state.highHeelMode = controls.highHeelMode;
    state.proceduralHeelHeightMeters = controls.proceduralHeelHeightMeters;
    state.breathingEnabled = controls.breathingEnabled;
    state.breathingRateHz = controls.breathingRateHz;
    state.breathingAmplitude = controls.breathingAmplitude;
    state.idleMicroMotionEnabled = controls.idleMicroMotionEnabled;
    state.idleMicroMotionScale = controls.idleMicroMotionScale;
    state.softBodyEnabled = controls.softBodyEnabled;
    state.softBodyAmplitude = controls.softBodyAmplitude;
    state.softBodyStiffness = controls.softBodyStiffness;
    state.softBodyDamping = controls.softBodyDamping;
    state.smpPhysicsEnabled = controls.smpPhysicsEnabled;
    state.smpBodyCollisionEnabled = controls.smpBodyCollisionEnabled;
    state.smpLeafFlutterEnabled = controls.smpLeafFlutterEnabled;
    state.smpStiffness = controls.smpStiffness;
    state.smpDamping = controls.smpDamping;
    state.smpGravityScale = controls.smpGravityScale;
    state.smpWindStrength = controls.smpWindStrength;
    state.smpWindAzimuthDeg = controls.smpWindAzimuthDeg;
    state.smpWindTurbulence = controls.smpWindTurbulence;
    state.facialAnimationEnabled = controls.facialAnimationEnabled;
    state.autoBlinkEnabled = controls.autoBlinkEnabled;
    state.blinkIntervalSeconds = controls.blinkIntervalSeconds;
    state.blinkClosurePeak = controls.blinkClosurePeak;
    state.eyeGazeMode = controls.eyeGazeMode;
    state.eyeMicroSaccadesEnabled = controls.eyeMicroSaccadesEnabled;
    state.eyeSaccadeAmplitudeDeg = controls.eyeSaccadeAmplitudeDeg;
    state.eyeManualYawDeg = controls.eyeManualYawDeg;
    state.eyeManualPitchDeg = controls.eyeManualPitchDeg;
    state.eyelidGazeFollowStrength = controls.eyelidGazeFollowStrength;
    state.headGazeFollowEnabled = controls.headGazeFollowEnabled;
    state.headGazeFollowWeight = controls.headGazeFollowWeight;
    state.headGazeMaxYawDeg = controls.headGazeMaxYawDeg;
    state.headGazeMaxPitchDeg = controls.headGazeMaxPitchDeg;
    state.headGazeSmoothingSec = controls.headGazeSmoothingSec;
    state.eyelidYawCouplingStrength = controls.eyelidYawCouplingStrength;
    state.gazeBrowLiftStrength = controls.gazeBrowLiftStrength;
    state.breathLipPartingEnabled = controls.breathLipPartingEnabled;
    state.breathLipPartingAmplitude = controls.breathLipPartingAmplitude;
    state.facialExpressionPreset = controls.initialFacialPreset;
    state.rigLogicEnabled = controls.rigLogicEnabled;
    state.rigLogicDnaPath = controls.rigLogicDnaPath.empty()
        ? std::string{}
        : normalizeLookDevAssetPathForPreset(io::pathFromUtf8(controls.rigLogicDnaPath));
    state.dynamicWrinklesEnabled = controls.dynamicWrinklesEnabled;
    state.dynamicWrinkleNormalStrength = controls.dynamicWrinkleNormalStrength;
    state.dynamicWrinkleCavityStrength = controls.dynamicWrinkleCavityStrength;
    state.dynamicWrinkleRoughnessStrength = controls.dynamicWrinkleRoughnessStrength;
    state.eyeOpticsEnabled = controls.eyeOpticsEnabled;
    state.eyeOpticsStrength = controls.eyeOpticsStrength;
    state.tearLineWetnessEnabled = controls.tearLineWetnessEnabled;
    state.tearLineWetnessStrength = controls.tearLineWetnessStrength;
    state.cheekBlushEnabled = controls.cheekBlushEnabled;
    state.cheekBlushStrength = controls.cheekBlushStrength;
    state.cheekBlushBase = controls.cheekBlushBase;
    state.animTargetState = controls.animTargetState;
    state.animTimelinePreset = controls.animTimelinePreset;
    state.animTimelineLoop = controls.animTimelineLoop;
    state.animApplyTurnRootYaw = controls.animApplyTurnRootYaw;
    state.animTimelineSyncExpressions = controls.animTimelineSyncExpressions;
    state.animStateBlendScale = controls.animStateBlendScale;
    state.ozzAnimationEnabled = controls.ozzAnimationEnabled;
    state.ozzPartialMask = controls.ozzPartialMask;
    state.ozzPartialClipName = controls.ozzPartialClipName;
    state.ozzPartialWeight = controls.ozzPartialWeight;
    state.ozzPartialPlaybackSpeed = controls.ozzPartialPlaybackSpeed;
    state.ozzPartialLoop = controls.ozzPartialLoop;
    state.ozzAdditiveLayerEnabled = controls.ozzAdditiveLayerEnabled;
    state.ozzAdditiveClipName = controls.ozzAdditiveClipName;
    state.ozzAdditiveWeight = controls.ozzAdditiveWeight;
    state.ozzAdditiveMask = controls.ozzAdditiveMask;
    state.ozzAdditivePlaybackSpeed = controls.ozzAdditivePlaybackSpeed;
    state.ozzTwoBoneIkEnabled = controls.ozzTwoBoneIkEnabled;
    state.ozzLegIkSoften = controls.ozzLegIkSoften;
    state.ozzAimIkEnabled = controls.ozzAimIkEnabled;
    state.ozzFootLockEnabled = controls.ozzFootLockEnabled;
    state.ozzFootLockWeight = controls.ozzFootLockWeight;
    state.ozzFootLockEngageHeightM = controls.ozzFootLockEngageHeightM;
    state.ozzFootLockReleaseHeightM = controls.ozzFootLockReleaseHeightM;
    state.ozzFootLockEngageSpeedMps = controls.ozzFootLockEngageSpeedMps;
    state.ozzFootAnkleAlignEnabled = controls.ozzFootAnkleAlignEnabled;
    state.ozzFootAnkleAlignStrength = controls.ozzFootAnkleAlignStrength;
    state.ozzFootPelvisDropMaxM = controls.ozzFootPelvisDropMaxM;
    state.rootMotionMode = controls.rootMotionMode;
    state.rootMotionSpeedScale = controls.rootMotionSpeedScale;
    state.rootMotionRunwayLengthM = controls.rootMotionRunwayLengthM;
    state.rootMotionCircleRadiusM = controls.rootMotionCircleRadiusM;
    state.rootMotionCircleClockwise = controls.rootMotionCircleClockwise;
    state.rootMotionTurnHoldSec = controls.rootMotionTurnHoldSec;
    state.terrainAdaptationEnabled = controls.terrainAdaptationEnabled;
    state.terrainMode = controls.terrainMode;
    state.terrainNormalAlignStrength = controls.terrainNormalAlignStrength;
    state.terrainMaxSlopeDeg = controls.terrainMaxSlopeDeg;
    state.terrainMaxPelvisDropM = controls.terrainMaxPelvisDropM;
    state.handIkEnabled = controls.handIkEnabled;
    state.armIkSoften = controls.armIkSoften;
    state.armClavicleLeadWeight = controls.armClavicleLeadWeight;
    state.forearmTwistDistribution = controls.forearmTwistDistribution;
    state.handrailContactEnabled = controls.handrailContactEnabled;
    state.handrailContactWeight = controls.handrailContactWeight;
    state.worldReachEnabled = controls.worldReachEnabled;
    state.worldReachRightHand = controls.worldReachRightHand;
    state.worldReachTargetPos = controls.worldReachTargetPos;
    state.worldReachWeight = controls.worldReachWeight;
    state.worldReachGazeGlance = controls.worldReachGazeGlance;
    state.handheldPropPreset = controls.handheldPropPreset;
    state.propPendulumEnabled = controls.propPendulumEnabled;
    state.propPendulumAmplitude = controls.propPendulumAmplitude;
    state.propTwoHandedIkEnabled = controls.propTwoHandedIkEnabled;
    state.inertialPostureEnabled = controls.inertialPostureEnabled;
    state.inertialPostureStrength = controls.inertialPostureStrength;
    state.inertialMaxPitchDeg = controls.inertialMaxPitchDeg;
    state.inertialMaxBankDeg = controls.inertialMaxBankDeg;
    state.inertialSlopeLeanGain = controls.inertialSlopeLeanGain;
    state.inertialPropCounterGain = controls.inertialPropCounterGain;
    state.strideWarpingEnabled = controls.strideWarpingEnabled;
    state.strideWarpStrength = controls.strideWarpStrength;
    state.orientationWarpingEnabled = controls.orientationWarpingEnabled;
    state.orientationWarpMaxDeg = controls.orientationWarpMaxDeg;
    state.turnInPlaceEnabled = controls.turnInPlaceEnabled;
    state.turnInPlaceTriggerDeg = controls.turnInPlaceTriggerDeg;
    state.turnInPlaceDwellSec = controls.turnInPlaceDwellSec;
    state.propInteractMode = controls.propInteractMode;
    state.propInteractSourcePedestal = controls.propInteractSourcePedestal;
    state.propInteractDestPedestal = controls.propInteractDestPedestal;
    state.propInteractAutoHandTransfer = controls.propInteractAutoHandTransfer;
    state.propInteractPreferredHandRight = controls.propInteractPreferredHandRight;
    state.propInteractSpeedScale = controls.propInteractSpeedScale;
    state.propInteractSpineBendDeg = controls.propInteractSpineBendDeg;
    state.propInteractGazeLock = controls.propInteractGazeLock;
    state.deadBlendingEnabled = controls.deadBlendingEnabled;
    state.deadBlendHalflifeSec = controls.deadBlendHalflifeSec;
    state.deadBlendDurationSec = controls.deadBlendDurationSec;
    state.motionControlMode = controls.motionControlMode;
    state.motionBackendKind = controls.motionBackendKind;
    state.motionControlWalkSpeedMps = controls.motionControlWalkSpeedMps;
    state.motionControlRunSpeedMps = controls.motionControlRunSpeedMps;
    state.motionControlSprintSpeedMps = controls.motionControlSprintSpeedMps;
    state.motionControlPosHalflifeSec = controls.motionControlPosHalflifeSec;
    state.motionControlRotHalflifeSec = controls.motionControlRotHalflifeSec;
    state.motionControlRootClampM = controls.motionControlRootClampM;
    state.motionControlStageBoundsClamp = controls.motionControlStageBoundsClamp;
    state.motionControlDebugTrajectory = controls.motionControlDebugTrajectory;
    state.motionMatchingStyle = controls.motionMatchingStyle;
    state.motionMatchingTrajectoryWeight = controls.motionMatchingTrajectoryWeight;
    state.motionMatchingPoseWeight = controls.motionMatchingPoseWeight;
    state.motionMatchingContinuationBias = controls.motionMatchingContinuationBias;
    state.motionMatchingSearchIntervalSec = controls.motionMatchingSearchIntervalSec;
    state.motionMatchingAllowDodge = controls.motionMatchingAllowDodge;
    state.lmmStyleMorphEnabled = controls.lmmStyleMorphEnabled;
    state.lmmStyleWeights = controls.lmmStyleWeights;
    state.lmmManifoldAnchorRate = controls.lmmManifoldAnchorRate;
    state.facialPerformancePreset = controls.facialPerformancePreset;
    state.facialPerformancePlaying = controls.facialPerformancePlaying;
    state.facialPerformanceLoop = controls.facialPerformanceLoop;
    state.facialPerformanceSyncBodyTimeline = controls.facialPerformanceSyncBodyTimeline;
    state.facialPerformanceSpeechEnabled = controls.facialPerformanceSpeechEnabled;
    state.facialPerformanceHeadGazeAccents = controls.facialPerformanceHeadGazeAccents;
    state.facialPerformanceSpeed = controls.facialPerformanceSpeed;
    state.facialPerformanceIntensity = controls.facialPerformanceIntensity;
    state.facialPerformanceSpeechIntensity = controls.facialPerformanceSpeechIntensity;
    return state;
}

inline CharacterLookDevRigState captureCharacterRigPresetState(const CharacterRigSubsystem& rig)
{
    CharacterLookDevRigState state = captureCharacterRigPresetState(rig.controls());
    state.facialExpressionPreset = rig.activeFacialExpressionPreset();
    state.facialMorphOverrides = rig.exportFacialMorphOverrides();
    state.bodyMorphWeights = rig.exportActiveBodyMorphWeights();
    state.rigLogicGuiControls = rig.exportActiveRigLogicGuiControls();
    return state;
}

// Writes LookDev rig fields onto CharacterRigRuntimeControls while preserving deterministic
// capture harness hooks (fixedTimeSeconds, smpPrewarmFrames, manualBlinkOverride).
inline void applyCharacterRigPresetToControls(
    const CharacterLookDevRigState& state,
    CharacterRigRuntimeControls& inOutControls)
{
    inOutControls.enabled = state.enabled;
    inOutControls.posePreset = state.posePreset;
    inOutControls.animationClipPath = state.animationClipPath;
    inOutControls.clipPlaying = state.clipPlaying;
    inOutControls.clipLoop = state.clipLoop;
    inOutControls.clipPlaybackSpeed = detail::finiteOrClamp(state.clipPlaybackSpeed, 1.0f, 0.05f, 3.0f);
    inOutControls.clipCrossFadeDurationSec = detail::finiteOrClamp(state.clipCrossFadeDurationSec, 0.28f, 0.0f, 1.5f);
    inOutControls.clipAdditiveBreathing = state.clipAdditiveBreathing;
    inOutControls.clipFloorContactIk = state.clipFloorContactIk;
    inOutControls.useDualQuaternionSkinning = state.useDualQuaternionSkinning;
    inOutControls.legIkEnabled = state.legIkEnabled;
    inOutControls.walkCadenceHz = detail::finiteOrClamp(state.walkCadenceHz, 0.78f, 0.35f, 1.40f);
    inOutControls.walkStrideScale = detail::finiteOrClamp(state.walkStrideScale, 1.0f, 0.40f, 1.40f);
    inOutControls.highHeelMode = state.highHeelMode;
    inOutControls.proceduralHeelHeightMeters = detail::finiteOrClamp(state.proceduralHeelHeightMeters, 0.0f, 0.0f, 0.12f);
    inOutControls.breathingEnabled = state.breathingEnabled;
    inOutControls.breathingRateHz = detail::finiteOrClamp(state.breathingRateHz, 0.25f, 0.05f, 1.0f);
    inOutControls.breathingAmplitude = detail::finiteOrClamp(state.breathingAmplitude, 1.0f, 0.0f, 2.0f);
    inOutControls.idleMicroMotionEnabled = state.idleMicroMotionEnabled;
    inOutControls.idleMicroMotionScale = detail::finiteOrClamp(state.idleMicroMotionScale, 1.0f, 0.0f, 2.0f);
    inOutControls.softBodyEnabled = state.softBodyEnabled;
    inOutControls.softBodyAmplitude = detail::finiteOrClamp(state.softBodyAmplitude, 1.0f, 0.0f, 2.0f);
    inOutControls.softBodyStiffness = detail::finiteOrClamp(state.softBodyStiffness, 1.0f, 0.35f, 2.5f);
    inOutControls.softBodyDamping = detail::finiteOrClamp(state.softBodyDamping, 1.0f, 0.35f, 2.0f);
    inOutControls.smpPhysicsEnabled = state.smpPhysicsEnabled;
    inOutControls.smpBodyCollisionEnabled = state.smpBodyCollisionEnabled;
    inOutControls.smpLeafFlutterEnabled = state.smpLeafFlutterEnabled;
    inOutControls.smpStiffness = detail::finiteOrClamp(state.smpStiffness, 0.65f, 0.05f, 3.0f);
    inOutControls.smpDamping = detail::finiteOrClamp(state.smpDamping, 4.5f, 0.5f, 15.0f);
    inOutControls.smpGravityScale = detail::finiteOrClamp(state.smpGravityScale, 1.0f, 0.0f, 2.5f);
    inOutControls.smpWindStrength = detail::finiteOrClamp(state.smpWindStrength, 0.65f, 0.0f, 10.0f);
    inOutControls.smpWindAzimuthDeg = detail::finiteOrClamp(state.smpWindAzimuthDeg, 35.0f, -180.0f, 180.0f);
    inOutControls.smpWindTurbulence = detail::finiteOrClamp(state.smpWindTurbulence, 0.45f, 0.0f, 1.5f);
    inOutControls.facialAnimationEnabled = state.facialAnimationEnabled;
    inOutControls.autoBlinkEnabled = state.autoBlinkEnabled;
    inOutControls.blinkIntervalSeconds = detail::finiteOrClamp(state.blinkIntervalSeconds, 3.8f, 1.2f, 10.0f);
    inOutControls.blinkClosurePeak = detail::finiteOrClamp(state.blinkClosurePeak, 0.90f, 0.5f, 1.05f);
    inOutControls.eyeGazeMode = state.eyeGazeMode;
    inOutControls.eyeMicroSaccadesEnabled = state.eyeMicroSaccadesEnabled;
    inOutControls.eyeSaccadeAmplitudeDeg = detail::finiteOrClamp(state.eyeSaccadeAmplitudeDeg, 2.0f, 0.0f, 6.0f);
    inOutControls.eyeManualYawDeg = detail::finiteOrClamp(state.eyeManualYawDeg, 0.0f, -24.0f, 24.0f);
    inOutControls.eyeManualPitchDeg = detail::finiteOrClamp(state.eyeManualPitchDeg, 0.0f, -15.0f, 15.0f);
    inOutControls.eyelidGazeFollowStrength = detail::finiteOrClamp(state.eyelidGazeFollowStrength, 0.85f, 0.0f, 1.5f);
    inOutControls.headGazeFollowEnabled = state.headGazeFollowEnabled;
    inOutControls.headGazeFollowWeight = detail::finiteOrClamp(state.headGazeFollowWeight, 0.72f, 0.0f, 1.2f);
    inOutControls.headGazeMaxYawDeg = detail::finiteOrClamp(state.headGazeMaxYawDeg, 36.0f, 0.0f, 55.0f);
    inOutControls.headGazeMaxPitchDeg = detail::finiteOrClamp(state.headGazeMaxPitchDeg, 20.0f, 0.0f, 35.0f);
    inOutControls.headGazeSmoothingSec = detail::finiteOrClamp(state.headGazeSmoothingSec, 0.22f, 0.0f, 0.8f);
    inOutControls.eyelidYawCouplingStrength = detail::finiteOrClamp(state.eyelidYawCouplingStrength, 0.65f, 0.0f, 1.5f);
    inOutControls.gazeBrowLiftStrength = detail::finiteOrClamp(state.gazeBrowLiftStrength, 0.55f, 0.0f, 1.5f);
    inOutControls.breathLipPartingEnabled = state.breathLipPartingEnabled;
    inOutControls.breathLipPartingAmplitude = detail::finiteOrClamp(state.breathLipPartingAmplitude, 1.0f, 0.0f, 2.0f);
    inOutControls.initialFacialPreset = state.facialExpressionPreset;
    inOutControls.rigLogicEnabled = state.rigLogicEnabled;
    inOutControls.rigLogicDnaPath = state.rigLogicDnaPath;
    inOutControls.dynamicWrinklesEnabled = state.dynamicWrinklesEnabled;
    inOutControls.dynamicWrinkleNormalStrength = detail::finiteOrClamp(state.dynamicWrinkleNormalStrength, 1.0f, 0.0f, 2.5f);
    inOutControls.dynamicWrinkleCavityStrength = detail::finiteOrClamp(state.dynamicWrinkleCavityStrength, 1.0f, 0.0f, 2.5f);
    inOutControls.dynamicWrinkleRoughnessStrength = detail::finiteOrClamp(state.dynamicWrinkleRoughnessStrength, 1.0f, 0.0f, 2.5f);
    inOutControls.eyeOpticsEnabled = state.eyeOpticsEnabled;
    inOutControls.eyeOpticsStrength = detail::finiteOrClamp(state.eyeOpticsStrength, 1.0f, 0.0f, 2.0f);
    inOutControls.tearLineWetnessEnabled = state.tearLineWetnessEnabled;
    inOutControls.tearLineWetnessStrength = detail::finiteOrClamp(state.tearLineWetnessStrength, 1.0f, 0.0f, 2.0f);
    inOutControls.cheekBlushEnabled = state.cheekBlushEnabled;
    inOutControls.cheekBlushStrength = detail::finiteOrClamp(state.cheekBlushStrength, 1.0f, 0.0f, 2.0f);
    inOutControls.cheekBlushBase = detail::finiteOrClamp(state.cheekBlushBase, 0.25f, 0.0f, 1.0f);
    inOutControls.animTargetState = state.animTargetState;
    inOutControls.animTimelinePreset = state.animTimelinePreset;
    inOutControls.animTimelineLoop = state.animTimelineLoop;
    inOutControls.animApplyTurnRootYaw = state.animApplyTurnRootYaw;
    inOutControls.animTimelineSyncExpressions = state.animTimelineSyncExpressions;
    inOutControls.animStateBlendScale = detail::finiteOrClamp(state.animStateBlendScale, 1.0f, 0.25f, 2.5f);
    inOutControls.ozzAnimationEnabled = state.ozzAnimationEnabled;
    inOutControls.ozzPartialMask = state.ozzPartialMask;
    inOutControls.ozzPartialClipName = state.ozzPartialClipName;
    inOutControls.ozzPartialWeight = detail::finiteOrClamp(state.ozzPartialWeight, 1.0f, 0.0f, 1.0f);
    inOutControls.ozzPartialPlaybackSpeed = detail::finiteOrClamp(state.ozzPartialPlaybackSpeed, 1.0f, 0.25f, 2.5f);
    inOutControls.ozzPartialLoop = state.ozzPartialLoop;
    inOutControls.ozzAdditiveLayerEnabled = state.ozzAdditiveLayerEnabled;
    inOutControls.ozzAdditiveClipName = state.ozzAdditiveClipName;
    inOutControls.ozzAdditiveWeight = detail::finiteOrClamp(state.ozzAdditiveWeight, 0.65f, 0.0f, 1.0f);
    inOutControls.ozzAdditiveMask = state.ozzAdditiveMask;
    inOutControls.ozzAdditivePlaybackSpeed = detail::finiteOrClamp(state.ozzAdditivePlaybackSpeed, 1.0f, 0.25f, 2.5f);
    inOutControls.ozzTwoBoneIkEnabled = state.ozzTwoBoneIkEnabled;
    inOutControls.ozzLegIkSoften = detail::finiteOrClamp(state.ozzLegIkSoften, 0.97f, 0.85f, 1.0f);
    inOutControls.ozzAimIkEnabled = state.ozzAimIkEnabled;
    inOutControls.ozzFootLockEnabled = state.ozzFootLockEnabled;
    inOutControls.ozzFootLockWeight = detail::finiteOrClamp(state.ozzFootLockWeight, 1.0f, 0.0f, 1.0f);
    inOutControls.ozzFootLockEngageHeightM = detail::finiteOrClamp(state.ozzFootLockEngageHeightM, 0.028f, 0.005f, 0.08f);
    inOutControls.ozzFootLockReleaseHeightM = detail::finiteOrClamp(state.ozzFootLockReleaseHeightM, 0.055f, 0.015f, 0.14f);
    inOutControls.ozzFootLockEngageSpeedMps = detail::finiteOrClamp(state.ozzFootLockEngageSpeedMps, 0.55f, 0.10f, 1.50f);
    inOutControls.ozzFootAnkleAlignEnabled = state.ozzFootAnkleAlignEnabled;
    inOutControls.ozzFootAnkleAlignStrength = detail::finiteOrClamp(state.ozzFootAnkleAlignStrength, 0.88f, 0.0f, 1.0f);
    inOutControls.ozzFootPelvisDropMaxM = detail::finiteOrClamp(state.ozzFootPelvisDropMaxM, 0.035f, 0.0f, 0.08f);
    inOutControls.rootMotionMode = state.rootMotionMode;
    inOutControls.rootMotionSpeedScale = detail::finiteOrClamp(state.rootMotionSpeedScale, 1.0f, 0.25f, 2.0f);
    inOutControls.rootMotionRunwayLengthM = detail::finiteOrClamp(state.rootMotionRunwayLengthM, 3.2f, 1.5f, 8.0f);
    inOutControls.rootMotionCircleRadiusM = detail::finiteOrClamp(state.rootMotionCircleRadiusM, 1.35f, 0.75f, 3.5f);
    inOutControls.rootMotionCircleClockwise = state.rootMotionCircleClockwise;
    inOutControls.rootMotionTurnHoldSec = detail::finiteOrClamp(state.rootMotionTurnHoldSec, 2.0f, 0.5f, 5.0f);
    inOutControls.terrainAdaptationEnabled = state.terrainAdaptationEnabled;
    inOutControls.terrainMode = state.terrainMode;
    inOutControls.terrainNormalAlignStrength = detail::finiteOrClamp(state.terrainNormalAlignStrength, 0.92f, 0.0f, 1.0f);
    inOutControls.terrainMaxSlopeDeg = detail::finiteOrClamp(state.terrainMaxSlopeDeg, 32.0f, 10.0f, 45.0f);
    inOutControls.terrainMaxPelvisDropM = detail::finiteOrClamp(state.terrainMaxPelvisDropM, 0.16f, 0.03f, 0.24f);
    inOutControls.handIkEnabled = state.handIkEnabled;
    inOutControls.armIkSoften = detail::finiteOrClamp(state.armIkSoften, 0.96f, 0.85f, 1.0f);
    inOutControls.armClavicleLeadWeight = detail::finiteOrClamp(state.armClavicleLeadWeight, 0.22f, 0.0f, 0.45f);
    inOutControls.forearmTwistDistribution = detail::finiteOrClamp(state.forearmTwistDistribution, 0.90f, 0.0f, 1.0f);
    inOutControls.handrailContactEnabled = state.handrailContactEnabled;
    inOutControls.handrailContactWeight = detail::finiteOrClamp(state.handrailContactWeight, 1.0f, 0.0f, 1.0f);
    inOutControls.worldReachEnabled = state.worldReachEnabled;
    inOutControls.worldReachRightHand = state.worldReachRightHand;
    inOutControls.worldReachTargetPos = float3(
        detail::finiteOrClamp(state.worldReachTargetPos.x, -0.34f, -4.0f, 4.0f),
        detail::finiteOrClamp(state.worldReachTargetPos.y,  1.24f,  0.1f, 3.0f),
        detail::finiteOrClamp(state.worldReachTargetPos.z,  0.36f, -4.0f, 4.0f));
    inOutControls.worldReachWeight = detail::finiteOrClamp(state.worldReachWeight, 1.0f, 0.0f, 1.0f);
    inOutControls.worldReachGazeGlance = state.worldReachGazeGlance;
    inOutControls.handheldPropPreset = state.handheldPropPreset;
    inOutControls.propPendulumEnabled = state.propPendulumEnabled;
    inOutControls.propPendulumAmplitude = detail::finiteOrClamp(state.propPendulumAmplitude, 1.0f, 0.0f, 2.0f);
    inOutControls.propTwoHandedIkEnabled = state.propTwoHandedIkEnabled;
    inOutControls.inertialPostureEnabled = state.inertialPostureEnabled;
    inOutControls.inertialPostureStrength = detail::finiteOrClamp(state.inertialPostureStrength, 1.0f, 0.0f, 2.0f);
    inOutControls.inertialMaxPitchDeg = detail::finiteOrClamp(state.inertialMaxPitchDeg, 16.0f, 4.0f, 24.0f);
    inOutControls.inertialMaxBankDeg = detail::finiteOrClamp(state.inertialMaxBankDeg, 18.0f, 4.0f, 28.0f);
    inOutControls.inertialSlopeLeanGain = detail::finiteOrClamp(state.inertialSlopeLeanGain, 0.52f, 0.0f, 1.0f);
    inOutControls.inertialPropCounterGain = detail::finiteOrClamp(state.inertialPropCounterGain, 1.0f, 0.0f, 2.0f);
    inOutControls.strideWarpingEnabled = state.strideWarpingEnabled;
    inOutControls.strideWarpStrength = detail::finiteOrClamp(state.strideWarpStrength, 1.0f, 0.0f, 1.0f);
    inOutControls.orientationWarpingEnabled = state.orientationWarpingEnabled;
    inOutControls.orientationWarpMaxDeg = detail::finiteOrClamp(state.orientationWarpMaxDeg, 22.0f, 0.0f, 35.0f);
    inOutControls.turnInPlaceEnabled = state.turnInPlaceEnabled;
    inOutControls.turnInPlaceTriggerDeg = detail::finiteOrClamp(state.turnInPlaceTriggerDeg, 62.0f, 35.0f, 110.0f);
    inOutControls.turnInPlaceDwellSec = detail::finiteOrClamp(state.turnInPlaceDwellSec, 0.28f, 0.05f, 1.5f);
    inOutControls.propInteractMode = state.propInteractMode;
    inOutControls.propInteractSourcePedestal = std::min<uint8_t>(state.propInteractSourcePedestal, 2u);
    inOutControls.propInteractDestPedestal = std::min<uint8_t>(state.propInteractDestPedestal, 2u);
    inOutControls.propInteractAutoHandTransfer = state.propInteractAutoHandTransfer;
    inOutControls.propInteractPreferredHandRight = state.propInteractPreferredHandRight;
    inOutControls.propInteractSpeedScale = detail::finiteOrClamp(state.propInteractSpeedScale, 1.0f, 0.5f, 2.0f);
    inOutControls.propInteractSpineBendDeg = detail::finiteOrClamp(state.propInteractSpineBendDeg, 11.0f, 0.0f, 20.0f);
    inOutControls.propInteractGazeLock = state.propInteractGazeLock;
    inOutControls.deadBlendingEnabled = state.deadBlendingEnabled;
    inOutControls.deadBlendHalflifeSec = detail::finiteOrClamp(state.deadBlendHalflifeSec, 0.11f, 0.03f, 0.35f);
    inOutControls.deadBlendDurationSec = detail::finiteOrClamp(state.deadBlendDurationSec, 0.26f, 0.08f, 0.65f);
    inOutControls.motionControlMode = state.motionControlMode;
    inOutControls.motionBackendKind = state.motionBackendKind;
    inOutControls.motionControlWalkSpeedMps = detail::finiteOrClamp(state.motionControlWalkSpeedMps, 1.15f, 0.4f, 2.2f);
    inOutControls.motionControlRunSpeedMps = detail::finiteOrClamp(state.motionControlRunSpeedMps, 2.65f, 1.2f, 4.0f);
    inOutControls.motionControlSprintSpeedMps = detail::finiteOrClamp(state.motionControlSprintSpeedMps, 3.85f, 2.0f, 5.5f);
    inOutControls.motionControlPosHalflifeSec = detail::finiteOrClamp(state.motionControlPosHalflifeSec, 0.22f, 0.05f, 0.60f);
    inOutControls.motionControlRotHalflifeSec = detail::finiteOrClamp(state.motionControlRotHalflifeSec, 0.16f, 0.04f, 0.50f);
    inOutControls.motionControlRootClampM = detail::finiteOrClamp(state.motionControlRootClampM, 0.14f, 0.04f, 0.40f);
    inOutControls.motionControlStageBoundsClamp = state.motionControlStageBoundsClamp;
    inOutControls.motionControlDebugTrajectory = state.motionControlDebugTrajectory;
    inOutControls.motionMatchingStyle = state.motionMatchingStyle;
    inOutControls.motionMatchingTrajectoryWeight = detail::finiteOrClamp(state.motionMatchingTrajectoryWeight, 1.35f, 0.2f, 3.5f);
    inOutControls.motionMatchingPoseWeight = detail::finiteOrClamp(state.motionMatchingPoseWeight, 1.00f, 0.2f, 3.5f);
    inOutControls.motionMatchingContinuationBias = detail::finiteOrClamp(state.motionMatchingContinuationBias, 0.22f, 0.0f, 0.85f);
    inOutControls.motionMatchingSearchIntervalSec = detail::finiteOrClamp(state.motionMatchingSearchIntervalSec, 0.08f, 0.016f, 0.25f);
    inOutControls.motionMatchingAllowDodge = state.motionMatchingAllowDodge;
    inOutControls.lmmStyleMorphEnabled = state.lmmStyleMorphEnabled;
    for (size_t si = 0u; si < kLmmStyleDim; ++si) {
        inOutControls.lmmStyleWeights[si] = detail::finiteOrClamp(state.lmmStyleWeights[si], si == 1u ? 1.0f : 0.0f, 0.0f, 1.0f);
    }
    inOutControls.lmmManifoldAnchorRate = detail::finiteOrClamp(state.lmmManifoldAnchorRate, 0.14f, 0.02f, 0.40f);
    inOutControls.facialPerformancePreset = state.facialPerformancePreset;
    inOutControls.facialPerformancePlaying = state.facialPerformancePlaying;
    inOutControls.facialPerformanceLoop = state.facialPerformanceLoop;
    inOutControls.facialPerformanceSyncBodyTimeline = state.facialPerformanceSyncBodyTimeline;
    inOutControls.facialPerformanceSpeechEnabled = state.facialPerformanceSpeechEnabled;
    inOutControls.facialPerformanceHeadGazeAccents = state.facialPerformanceHeadGazeAccents;
    inOutControls.facialPerformanceSpeed = detail::finiteOrClamp(state.facialPerformanceSpeed, 1.0f, 0.25f, 2.0f);
    inOutControls.facialPerformanceIntensity = detail::finiteOrClamp(state.facialPerformanceIntensity, 1.0f, 0.0f, 1.5f);
    inOutControls.facialPerformanceSpeechIntensity = detail::finiteOrClamp(state.facialPerformanceSpeechIntensity, 0.85f, 0.0f, 1.5f);
    inOutControls.initialMorphOverrides.clear();
    inOutControls.initialMorphOverrides.reserve(state.bodyMorphWeights.size() + state.facialMorphOverrides.size());
    for (const auto& [name, val] : state.bodyMorphWeights) {
        if (std::isfinite(val)) {
            inOutControls.initialMorphOverrides.emplace_back(name, std::clamp(val, -2.0f, 3.0f));
        }
    }
    for (const auto& [name, val] : state.facialMorphOverrides) {
        if (std::isfinite(val)) {
            inOutControls.initialMorphOverrides.emplace_back(name, std::clamp(val, -2.0f, 3.0f));
        }
    }
}

inline void applyCharacterRigPresetState(const CharacterLookDevRigState& state, CharacterRigSubsystem& rig)
{
    CharacterRigRuntimeControls ctrl = rig.controls();
    applyCharacterRigPresetToControls(state, ctrl);
    rig.setControls(ctrl);
    if (!state.animationClipPath.empty()) {
        const std::filesystem::path clipPath = resolveLookDevPresetAssetPath(state.animationClipPath);
        (void)rig.loadAnimationClip(
            clipPath,
            state.posePreset == CharacterPosePreset::AnimationClip,
            /*crossFade=*/false);
        CharacterRigRuntimeControls updated = rig.controls();
        updated.clipPlaying = state.clipPlaying;
        updated.clipLoop = state.clipLoop;
        updated.clipPlaybackSpeed = detail::finiteOrClamp(state.clipPlaybackSpeed, 1.0f, 0.05f, 3.0f);
        updated.clipCrossFadeDurationSec = detail::finiteOrClamp(state.clipCrossFadeDurationSec, 0.28f, 0.0f, 1.5f);
        updated.clipAdditiveBreathing = state.clipAdditiveBreathing;
        updated.clipFloorContactIk = state.clipFloorContactIk;
        rig.setControls(updated);
    }
    if (state.posePreset == CharacterPosePreset::AnimationStateMachine) {
        if (state.animTimelinePreset != CharacterAnimTimelinePreset::Off) {
            rig.setAnimTimelinePreset(state.animTimelinePreset, /*switchToStateMachine=*/true, /*resetTime=*/true);
        } else {
            (void)rig.requestAnimState(state.animTargetState, /*blendDurationSec=*/0.0f, /*switchToStateMachine=*/true);
        }
    }
    rig.setRootMotionMode(state.rootMotionMode, /*resetOrigin=*/true);
    if (state.propInteractMode != CharacterPropInteractMode::Off) {
        rig.setPropInteractMode(state.propInteractMode, /*restart=*/true);
    } else if (state.motionControlMode != CharacterMotionControlMode::Off) {
        rig.setMotionControlMode(state.motionControlMode, /*resetPose=*/false);
    }
    if (state.facialPerformancePreset != CharacterFacialPerformancePreset::Off) {
        rig.setFacialPerformancePreset(state.facialPerformancePreset, /*resetTime=*/true);
    }
    rig.applyMorphAndFacialState(
        state.facialExpressionPreset,
        state.facialMorphOverrides,
        state.bodyMorphWeights);
    if (!state.rigLogicDnaPath.empty()) {
        const std::filesystem::path dnaPath = resolveLookDevPresetAssetPath(state.rigLogicDnaPath);
        if (!rig.hasRigLogicDna() ||
            std::filesystem::path(rig.rigLogicEvaluator().summary().dnaPath).lexically_normal() != dnaPath.lexically_normal()) {
            (void)rig.loadRigLogicDna(dnaPath);
        }
    }
    rig.resetRigLogicGuiControls();
    for (const auto& [gName, gVal] : state.rigLogicGuiControls) {
        if (std::isfinite(gVal)) {
            (void)rig.setRigLogicGuiControlByName(gName, gVal);
        }
    }
}

// ============================================================================
// JSON v1 Serializer & Validated Deserializer
// ============================================================================
[[nodiscard]] inline nlohmann::json serializeCharacterLookDevPresetJson(const CharacterLookDevPreset& preset)
{
    nlohmann::json slotVis = nlohmann::json::object();
    for (const auto& [slotId, enabled] : preset.outfitSlotVisibility) {
        if (!slotId.empty()) {
            slotVis[slotId] = enabled;
        }
    }

    nlohmann::json facialOverrides = nlohmann::json::object();
    for (const auto& [sliderName, weight] : preset.rig.facialMorphOverrides) {
        if (!sliderName.empty() && std::isfinite(weight)) {
            facialOverrides[sliderName] = std::clamp(weight, -2.0f, 3.0f);
        }
    }

    nlohmann::json bodyMorphs = nlohmann::json::object();
    for (const auto& [sliderName, weight] : preset.rig.bodyMorphWeights) {
        if (!sliderName.empty() && std::isfinite(weight)) {
            bodyMorphs[sliderName] = std::clamp(weight, -2.0f, 3.0f);
        }
    }

    nlohmann::json rigLogicGuis = nlohmann::json::object();
    for (const auto& [guiName, val] : preset.rig.rigLogicGuiControls) {
        if (!guiName.empty() && std::isfinite(val)) {
            rigLogicGuis[guiName] = std::clamp(val, -1.0f, 1.0f);
        }
    }

    const GroomHairAppearanceOverride& hair = preset.groom.hairAppearance;
    const CharacterLookDevRigState& rig = preset.rig;
    const StudioLightingControls& light = preset.lighting;
    const CharacterCameraControls& cam = preset.camera;
    CharacterDoFControls dof = preset.dof;
    clampCharacterDoFControls(dof);

    return nlohmann::json{
        {"schema", kCharacterLookDevPresetSchema},
        {"schemaVersion", kCharacterLookDevPresetSchemaVersion},
        {"name", preset.name},
        {"notes", preset.notes},
        {"savedTimestamp", preset.savedTimestamp},
        {"wardrobe", {
            {"outfitScenePath", preset.outfitScenePath},
            {"outfitSlotVisibility", std::move(slotVis)},
        }},
        {"groom", {
            {"scalpHairstyleAssetPath", preset.groom.scalpHairstyleAssetPath},
            {"scalpHairstyleName", preset.groom.scalpHairstyleName},
            {"layers", {
                {"scalp", preset.groom.scalpVisible},
                {"eyelashes", preset.groom.eyelashesVisible},
                {"eyebrows", preset.groom.eyebrowsVisible},
            }},
            {"hairAppearance", {
                {"enabled", hair.enabled},
                {"preset", groomHairDyePresetName(hair.preset)},
                {"melanin", detail::finiteOrClamp(hair.melanin, 0.74f, 0.02f, 0.98f)},
                {"melaninRedness", detail::finiteOrClamp(hair.melaninRedness, 0.24f, 0.0f, 1.0f)},
                {"dyeWeight", detail::finiteOrClamp(hair.dyeWeight, 0.0f, 0.0f, 1.0f)},
                {"dyeTint", {
                    detail::finiteOrClamp(hair.dyeTint.x, 0.14f, 0.0f, 1.0f),
                    detail::finiteOrClamp(hair.dyeTint.y, 0.08f, 0.0f, 1.0f),
                    detail::finiteOrClamp(hair.dyeTint.z, 0.05f, 0.0f, 1.0f),
                }},
                {"longitudinalRoughness", detail::finiteOrClamp(hair.longitudinalRoughness, 0.25f, 0.06f, 0.85f)},
                {"azimuthalRoughness", detail::finiteOrClamp(hair.azimuthalRoughness, 0.27f, 0.08f, 0.85f)},
                {"cuticleAngleDegrees", detail::finiteOrClamp(hair.cuticleAngleDegrees, 2.8f, -10.0f, 10.0f)},
                {"diffuseReflectionWeight", detail::finiteOrClamp(hair.diffuseReflectionWeight, 0.03f, 0.0f, 0.35f)},
                {"harmonizeEyebrows", hair.harmonizeEyebrows},
            }},
        }},
        {"rig", {
            {"enabled", rig.enabled},
            {"posePreset", characterPosePresetName(rig.posePreset)},
            {"animationClipPath", rig.animationClipPath},
            {"clipPlaying", rig.clipPlaying},
            {"clipLoop", rig.clipLoop},
            {"clipPlaybackSpeed", detail::finiteOrClamp(rig.clipPlaybackSpeed, 1.0f, 0.05f, 3.0f)},
            {"clipCrossFadeDurationSec", detail::finiteOrClamp(rig.clipCrossFadeDurationSec, 0.28f, 0.0f, 1.5f)},
            {"clipAdditiveBreathing", rig.clipAdditiveBreathing},
            {"clipFloorContactIk", rig.clipFloorContactIk},
            {"useDualQuaternionSkinning", rig.useDualQuaternionSkinning},
            {"legIkEnabled", rig.legIkEnabled},
            {"walkCadenceHz", detail::finiteOrClamp(rig.walkCadenceHz, 0.78f, 0.35f, 1.40f)},
            {"walkStrideScale", detail::finiteOrClamp(rig.walkStrideScale, 1.0f, 0.40f, 1.40f)},
            {"highHeelMode", highHeelPostureModeName(rig.highHeelMode)},
            {"proceduralHeelHeightMeters", detail::finiteOrClamp(rig.proceduralHeelHeightMeters, 0.0f, 0.0f, 0.12f)},
            {"breathingEnabled", rig.breathingEnabled},
            {"breathingRateHz", detail::finiteOrClamp(rig.breathingRateHz, 0.25f, 0.05f, 1.0f)},
            {"breathingAmplitude", detail::finiteOrClamp(rig.breathingAmplitude, 1.0f, 0.0f, 2.0f)},
            {"idleMicroMotionEnabled", rig.idleMicroMotionEnabled},
            {"idleMicroMotionScale", detail::finiteOrClamp(rig.idleMicroMotionScale, 1.0f, 0.0f, 2.0f)},
            {"softBodyEnabled", rig.softBodyEnabled},
            {"softBodyAmplitude", detail::finiteOrClamp(rig.softBodyAmplitude, 1.0f, 0.0f, 2.0f)},
            {"softBodyStiffness", detail::finiteOrClamp(rig.softBodyStiffness, 1.0f, 0.35f, 2.5f)},
            {"softBodyDamping", detail::finiteOrClamp(rig.softBodyDamping, 1.0f, 0.35f, 2.0f)},
            {"smpPhysicsEnabled", rig.smpPhysicsEnabled},
            {"smpBodyCollisionEnabled", rig.smpBodyCollisionEnabled},
            {"smpLeafFlutterEnabled", rig.smpLeafFlutterEnabled},
            {"smpStiffness", detail::finiteOrClamp(rig.smpStiffness, 0.65f, 0.05f, 3.0f)},
            {"smpDamping", detail::finiteOrClamp(rig.smpDamping, 4.5f, 0.5f, 15.0f)},
            {"smpGravityScale", detail::finiteOrClamp(rig.smpGravityScale, 1.0f, 0.0f, 2.5f)},
            {"smpWindStrength", detail::finiteOrClamp(rig.smpWindStrength, 0.65f, 0.0f, 10.0f)},
            {"smpWindAzimuthDeg", detail::finiteOrClamp(rig.smpWindAzimuthDeg, 35.0f, -180.0f, 180.0f)},
            {"smpWindTurbulence", detail::finiteOrClamp(rig.smpWindTurbulence, 0.45f, 0.0f, 1.5f)},
            {"facialAnimationEnabled", rig.facialAnimationEnabled},
            {"autoBlinkEnabled", rig.autoBlinkEnabled},
            {"blinkIntervalSeconds", detail::finiteOrClamp(rig.blinkIntervalSeconds, 3.8f, 1.2f, 10.0f)},
            {"blinkClosurePeak", detail::finiteOrClamp(rig.blinkClosurePeak, 0.90f, 0.5f, 1.05f)},
            {"eyeGazeMode", characterEyeGazeModeName(rig.eyeGazeMode)},
            {"eyeMicroSaccadesEnabled", rig.eyeMicroSaccadesEnabled},
            {"eyeSaccadeAmplitudeDeg", detail::finiteOrClamp(rig.eyeSaccadeAmplitudeDeg, 2.0f, 0.0f, 6.0f)},
            {"eyeManualYawDeg", detail::finiteOrClamp(rig.eyeManualYawDeg, 0.0f, -24.0f, 24.0f)},
            {"eyeManualPitchDeg", detail::finiteOrClamp(rig.eyeManualPitchDeg, 0.0f, -15.0f, 15.0f)},
            {"eyelidGazeFollowStrength", detail::finiteOrClamp(rig.eyelidGazeFollowStrength, 0.85f, 0.0f, 1.5f)},
            {"headGazeFollowEnabled", rig.headGazeFollowEnabled},
            {"headGazeFollowWeight", detail::finiteOrClamp(rig.headGazeFollowWeight, 0.72f, 0.0f, 1.2f)},
            {"headGazeMaxYawDeg", detail::finiteOrClamp(rig.headGazeMaxYawDeg, 36.0f, 0.0f, 55.0f)},
            {"headGazeMaxPitchDeg", detail::finiteOrClamp(rig.headGazeMaxPitchDeg, 20.0f, 0.0f, 35.0f)},
            {"headGazeSmoothingSec", detail::finiteOrClamp(rig.headGazeSmoothingSec, 0.22f, 0.0f, 0.8f)},
            {"eyelidYawCouplingStrength", detail::finiteOrClamp(rig.eyelidYawCouplingStrength, 0.65f, 0.0f, 1.5f)},
            {"gazeBrowLiftStrength", detail::finiteOrClamp(rig.gazeBrowLiftStrength, 0.55f, 0.0f, 1.5f)},
            {"breathLipPartingEnabled", rig.breathLipPartingEnabled},
            {"breathLipPartingAmplitude", detail::finiteOrClamp(rig.breathLipPartingAmplitude, 1.0f, 0.0f, 2.0f)},
            {"facialExpressionPreset", characterFacialExpressionPresetName(rig.facialExpressionPreset)},
            {"facialMorphOverrides", std::move(facialOverrides)},
            {"bodyMorphWeights", std::move(bodyMorphs)},
            {"rigLogicEnabled", rig.rigLogicEnabled},
            {"rigLogicDnaPath", rig.rigLogicDnaPath},
            {"rigLogicGuiControls", std::move(rigLogicGuis)},
            {"dynamicWrinklesEnabled", rig.dynamicWrinklesEnabled},
            {"dynamicWrinkleNormalStrength", detail::finiteOrClamp(rig.dynamicWrinkleNormalStrength, 1.0f, 0.0f, 2.5f)},
            {"dynamicWrinkleCavityStrength", detail::finiteOrClamp(rig.dynamicWrinkleCavityStrength, 1.0f, 0.0f, 2.5f)},
            {"dynamicWrinkleRoughnessStrength", detail::finiteOrClamp(rig.dynamicWrinkleRoughnessStrength, 1.0f, 0.0f, 2.5f)},
            {"eyeOpticsEnabled", rig.eyeOpticsEnabled},
            {"eyeOpticsStrength", detail::finiteOrClamp(rig.eyeOpticsStrength, 1.0f, 0.0f, 2.0f)},
            {"tearLineWetnessEnabled", rig.tearLineWetnessEnabled},
            {"tearLineWetnessStrength", detail::finiteOrClamp(rig.tearLineWetnessStrength, 1.0f, 0.0f, 2.0f)},
            {"cheekBlushEnabled", rig.cheekBlushEnabled},
            {"cheekBlushStrength", detail::finiteOrClamp(rig.cheekBlushStrength, 1.0f, 0.0f, 2.0f)},
            {"cheekBlushBase", detail::finiteOrClamp(rig.cheekBlushBase, 0.25f, 0.0f, 1.0f)},
            {"animTargetState", characterAnimStateName(rig.animTargetState)},
            {"animTimelinePreset", characterAnimTimelineName(rig.animTimelinePreset)},
            {"animTimelineLoop", rig.animTimelineLoop},
            {"animApplyTurnRootYaw", rig.animApplyTurnRootYaw},
            {"animTimelineSyncExpressions", rig.animTimelineSyncExpressions},
            {"animStateBlendScale", detail::finiteOrClamp(rig.animStateBlendScale, 1.0f, 0.25f, 2.5f)},
            {"ozzAnimationEnabled", rig.ozzAnimationEnabled},
            {"ozzPartialMask", characterOzzPartialMaskName(rig.ozzPartialMask)},
            {"ozzPartialClipName", rig.ozzPartialClipName},
            {"ozzPartialWeight", detail::finiteOrClamp(rig.ozzPartialWeight, 1.0f, 0.0f, 1.0f)},
            {"ozzPartialPlaybackSpeed", detail::finiteOrClamp(rig.ozzPartialPlaybackSpeed, 1.0f, 0.25f, 2.5f)},
            {"ozzPartialLoop", rig.ozzPartialLoop},
            {"ozzAdditiveLayerEnabled", rig.ozzAdditiveLayerEnabled},
            {"ozzAdditiveClipName", rig.ozzAdditiveClipName},
            {"ozzAdditiveWeight", detail::finiteOrClamp(rig.ozzAdditiveWeight, 0.65f, 0.0f, 1.0f)},
            {"ozzAdditiveMask", characterOzzPartialMaskName(rig.ozzAdditiveMask)},
            {"ozzAdditivePlaybackSpeed", detail::finiteOrClamp(rig.ozzAdditivePlaybackSpeed, 1.0f, 0.25f, 2.5f)},
            {"ozzTwoBoneIkEnabled", rig.ozzTwoBoneIkEnabled},
            {"ozzLegIkSoften", detail::finiteOrClamp(rig.ozzLegIkSoften, 0.97f, 0.85f, 1.0f)},
            {"ozzAimIkEnabled", rig.ozzAimIkEnabled},
            {"ozzFootLockEnabled", rig.ozzFootLockEnabled},
            {"ozzFootLockWeight", detail::finiteOrClamp(rig.ozzFootLockWeight, 1.0f, 0.0f, 1.0f)},
            {"ozzFootLockEngageHeightM", detail::finiteOrClamp(rig.ozzFootLockEngageHeightM, 0.028f, 0.005f, 0.08f)},
            {"ozzFootLockReleaseHeightM", detail::finiteOrClamp(rig.ozzFootLockReleaseHeightM, 0.055f, 0.015f, 0.14f)},
            {"ozzFootLockEngageSpeedMps", detail::finiteOrClamp(rig.ozzFootLockEngageSpeedMps, 0.55f, 0.10f, 1.50f)},
            {"ozzFootAnkleAlignEnabled", rig.ozzFootAnkleAlignEnabled},
            {"ozzFootAnkleAlignStrength", detail::finiteOrClamp(rig.ozzFootAnkleAlignStrength, 0.88f, 0.0f, 1.0f)},
            {"ozzFootPelvisDropMaxM", detail::finiteOrClamp(rig.ozzFootPelvisDropMaxM, 0.035f, 0.0f, 0.08f)},
            {"rootMotionMode", characterRootMotionModeName(rig.rootMotionMode)},
            {"rootMotionSpeedScale", detail::finiteOrClamp(rig.rootMotionSpeedScale, 1.0f, 0.25f, 2.0f)},
            {"rootMotionRunwayLengthM", detail::finiteOrClamp(rig.rootMotionRunwayLengthM, 3.2f, 1.5f, 8.0f)},
            {"rootMotionCircleRadiusM", detail::finiteOrClamp(rig.rootMotionCircleRadiusM, 1.35f, 0.75f, 3.5f)},
            {"rootMotionCircleClockwise", rig.rootMotionCircleClockwise},
            {"rootMotionTurnHoldSec", detail::finiteOrClamp(rig.rootMotionTurnHoldSec, 2.0f, 0.5f, 5.0f)},
            {"terrainAdaptationEnabled", rig.terrainAdaptationEnabled},
            {"terrainMode", characterTerrainModeName(rig.terrainMode)},
            {"terrainNormalAlignStrength", detail::finiteOrClamp(rig.terrainNormalAlignStrength, 0.92f, 0.0f, 1.0f)},
            {"terrainMaxSlopeDeg", detail::finiteOrClamp(rig.terrainMaxSlopeDeg, 32.0f, 10.0f, 45.0f)},
            {"terrainMaxPelvisDropM", detail::finiteOrClamp(rig.terrainMaxPelvisDropM, 0.16f, 0.03f, 0.24f)},
            {"handIkEnabled", rig.handIkEnabled},
            {"armIkSoften", detail::finiteOrClamp(rig.armIkSoften, 0.96f, 0.85f, 1.0f)},
            {"armClavicleLeadWeight", detail::finiteOrClamp(rig.armClavicleLeadWeight, 0.22f, 0.0f, 0.45f)},
            {"forearmTwistDistribution", detail::finiteOrClamp(rig.forearmTwistDistribution, 0.90f, 0.0f, 1.0f)},
            {"handrailContactEnabled", rig.handrailContactEnabled},
            {"handrailContactWeight", detail::finiteOrClamp(rig.handrailContactWeight, 1.0f, 0.0f, 1.0f)},
            {"worldReachEnabled", rig.worldReachEnabled},
            {"worldReachRightHand", rig.worldReachRightHand},
            {"worldReachTargetPos", {
                detail::finiteOrClamp(rig.worldReachTargetPos.x, -0.34f, -4.0f, 4.0f),
                detail::finiteOrClamp(rig.worldReachTargetPos.y,  1.24f,  0.1f, 3.0f),
                detail::finiteOrClamp(rig.worldReachTargetPos.z,  0.36f, -4.0f, 4.0f),
            }},
            {"worldReachWeight", detail::finiteOrClamp(rig.worldReachWeight, 1.0f, 0.0f, 1.0f)},
            {"worldReachGazeGlance", rig.worldReachGazeGlance},
            {"handheldPropPreset", characterHandheldPropPresetName(rig.handheldPropPreset)},
            {"propPendulumEnabled", rig.propPendulumEnabled},
            {"propPendulumAmplitude", detail::finiteOrClamp(rig.propPendulumAmplitude, 1.0f, 0.0f, 2.0f)},
            {"propTwoHandedIkEnabled", rig.propTwoHandedIkEnabled},
            {"inertialPostureEnabled", rig.inertialPostureEnabled},
            {"inertialPostureStrength", detail::finiteOrClamp(rig.inertialPostureStrength, 1.0f, 0.0f, 2.0f)},
            {"inertialMaxPitchDeg", detail::finiteOrClamp(rig.inertialMaxPitchDeg, 16.0f, 4.0f, 24.0f)},
            {"inertialMaxBankDeg", detail::finiteOrClamp(rig.inertialMaxBankDeg, 18.0f, 4.0f, 28.0f)},
            {"inertialSlopeLeanGain", detail::finiteOrClamp(rig.inertialSlopeLeanGain, 0.52f, 0.0f, 1.0f)},
            {"inertialPropCounterGain", detail::finiteOrClamp(rig.inertialPropCounterGain, 1.0f, 0.0f, 2.0f)},
            {"strideWarpingEnabled", rig.strideWarpingEnabled},
            {"strideWarpStrength", detail::finiteOrClamp(rig.strideWarpStrength, 1.0f, 0.0f, 1.0f)},
            {"orientationWarpingEnabled", rig.orientationWarpingEnabled},
            {"orientationWarpMaxDeg", detail::finiteOrClamp(rig.orientationWarpMaxDeg, 22.0f, 0.0f, 35.0f)},
            {"turnInPlaceEnabled", rig.turnInPlaceEnabled},
            {"turnInPlaceTriggerDeg", detail::finiteOrClamp(rig.turnInPlaceTriggerDeg, 62.0f, 35.0f, 110.0f)},
            {"turnInPlaceDwellSec", detail::finiteOrClamp(rig.turnInPlaceDwellSec, 0.28f, 0.05f, 1.5f)},
            {"propInteractMode", characterPropInteractModeName(rig.propInteractMode)},
            {"propInteractSourcePedestal", static_cast<int>(std::min<uint8_t>(rig.propInteractSourcePedestal, 2u))},
            {"propInteractDestPedestal", static_cast<int>(std::min<uint8_t>(rig.propInteractDestPedestal, 2u))},
            {"propInteractAutoHandTransfer", rig.propInteractAutoHandTransfer},
            {"propInteractPreferredHandRight", rig.propInteractPreferredHandRight},
            {"propInteractSpeedScale", detail::finiteOrClamp(rig.propInteractSpeedScale, 1.0f, 0.5f, 2.0f)},
            {"propInteractSpineBendDeg", detail::finiteOrClamp(rig.propInteractSpineBendDeg, 11.0f, 0.0f, 20.0f)},
            {"propInteractGazeLock", rig.propInteractGazeLock},
            {"deadBlendingEnabled", rig.deadBlendingEnabled},
            {"deadBlendHalflifeSec", detail::finiteOrClamp(rig.deadBlendHalflifeSec, 0.11f, 0.03f, 0.35f)},
            {"deadBlendDurationSec", detail::finiteOrClamp(rig.deadBlendDurationSec, 0.26f, 0.08f, 0.65f)},
            {"motionControlMode", characterMotionControlModeName(rig.motionControlMode)},
            {"motionBackendKind", characterMotionBackendKindName(rig.motionBackendKind)},
            {"motionControlWalkSpeedMps", detail::finiteOrClamp(rig.motionControlWalkSpeedMps, 1.15f, 0.4f, 2.2f)},
            {"motionControlRunSpeedMps", detail::finiteOrClamp(rig.motionControlRunSpeedMps, 2.65f, 1.2f, 4.0f)},
            {"motionControlSprintSpeedMps", detail::finiteOrClamp(rig.motionControlSprintSpeedMps, 3.85f, 2.0f, 5.5f)},
            {"motionControlPosHalflifeSec", detail::finiteOrClamp(rig.motionControlPosHalflifeSec, 0.22f, 0.05f, 0.60f)},
            {"motionControlRotHalflifeSec", detail::finiteOrClamp(rig.motionControlRotHalflifeSec, 0.16f, 0.04f, 0.50f)},
            {"motionControlRootClampM", detail::finiteOrClamp(rig.motionControlRootClampM, 0.14f, 0.04f, 0.40f)},
            {"motionControlStageBoundsClamp", rig.motionControlStageBoundsClamp},
            {"motionControlDebugTrajectory", rig.motionControlDebugTrajectory},
            {"motionMatchingStyle", characterMotionStyleName(rig.motionMatchingStyle)},
            {"motionMatchingTrajectoryWeight", detail::finiteOrClamp(rig.motionMatchingTrajectoryWeight, 1.35f, 0.2f, 3.5f)},
            {"motionMatchingPoseWeight", detail::finiteOrClamp(rig.motionMatchingPoseWeight, 1.00f, 0.2f, 3.5f)},
            {"motionMatchingContinuationBias", detail::finiteOrClamp(rig.motionMatchingContinuationBias, 0.22f, 0.0f, 0.85f)},
            {"motionMatchingSearchIntervalSec", detail::finiteOrClamp(rig.motionMatchingSearchIntervalSec, 0.08f, 0.016f, 0.25f)},
            {"motionMatchingAllowDodge", rig.motionMatchingAllowDodge},
            {"lmmStyleMorphEnabled", rig.lmmStyleMorphEnabled},
            {"lmmStyleWeights", {
                detail::finiteOrClamp(rig.lmmStyleWeights[0], 0.0f, 0.0f, 1.0f),
                detail::finiteOrClamp(rig.lmmStyleWeights[1], 1.0f, 0.0f, 1.0f),
                detail::finiteOrClamp(rig.lmmStyleWeights[2], 0.0f, 0.0f, 1.0f),
                detail::finiteOrClamp(rig.lmmStyleWeights[3], 0.0f, 0.0f, 1.0f),
                detail::finiteOrClamp(rig.lmmStyleWeights[4], 0.0f, 0.0f, 1.0f),
            }},
            {"lmmManifoldAnchorRate", detail::finiteOrClamp(rig.lmmManifoldAnchorRate, 0.14f, 0.02f, 0.40f)},
            {"facialPerformancePreset", characterFacialPerformanceName(rig.facialPerformancePreset)},
            {"facialPerformancePlaying", rig.facialPerformancePlaying},
            {"facialPerformanceLoop", rig.facialPerformanceLoop},
            {"facialPerformanceSyncBodyTimeline", rig.facialPerformanceSyncBodyTimeline},
            {"facialPerformanceSpeechEnabled", rig.facialPerformanceSpeechEnabled},
            {"facialPerformanceHeadGazeAccents", rig.facialPerformanceHeadGazeAccents},
            {"facialPerformanceSpeed", detail::finiteOrClamp(rig.facialPerformanceSpeed, 1.0f, 0.25f, 2.0f)},
            {"facialPerformanceIntensity", detail::finiteOrClamp(rig.facialPerformanceIntensity, 1.0f, 0.0f, 1.5f)},
            {"facialPerformanceSpeechIntensity", detail::finiteOrClamp(rig.facialPerformanceSpeechIntensity, 0.85f, 0.0f, 1.5f)},
        }},
        {"lighting", {
            {"preset", studioLightingPresetSlug(light.preset)},
            {"rigAzimuthOffsetDeg", detail::finiteOrClamp(light.rigAzimuthOffsetDeg, 0.0f, -180.0f, 180.0f)},
            {"keyIntensityScale", detail::finiteOrClamp(light.keyIntensityScale, 1.0f, 0.0f, 3.0f)},
            {"rimIntensityScale", detail::finiteOrClamp(light.rimIntensityScale, 1.0f, 0.0f, 3.0f)},
            {"envIntensityScale", detail::finiteOrClamp(light.envIntensityScale, 1.0f, 0.0f, 3.0f)},
            {"envRotationOffsetDeg", detail::finiteOrClamp(light.envRotationOffsetDeg, 0.0f, -180.0f, 180.0f)},
            {"exposureOffsetEV", detail::finiteOrClamp(light.exposureOffsetEV, 0.0f, -4.0f, 4.0f)},
        }},
        {"camera", {
            {"activePreset", characterCameraPresetName(cam.activePreset)},
            {"focalLengthMm", detail::finiteOrClamp(cam.focalLengthMm, 50.0f, 16.0f, 200.0f)},
            {"orbitAzimuthOffsetDeg", detail::finiteOrClamp(cam.orbitAzimuthOffsetDeg, 0.0f, -180.0f, 180.0f)},
            {"orbitElevationOffsetDeg", detail::finiteOrClamp(cam.orbitElevationOffsetDeg, 0.0f, -45.0f, 65.0f)},
            {"distanceScale", detail::finiteOrClamp(cam.distanceScale, 1.0f, 0.45f, 2.20f)},
            {"targetHeightOffsetM", detail::finiteOrClamp(cam.targetHeightOffsetM, 0.0f, -0.45f, 0.45f)},
            {"turntableEnabled", cam.turntableEnabled},
            {"turntableSpeedDegPerSec", detail::finiteOrClamp(cam.turntableSpeedDegPerSec, 18.0f, -60.0f, 60.0f)},
            {"turntablePauseOnDrag", cam.turntablePauseOnDrag},
            {"turntableSyncLightRig", cam.turntableSyncLightRig},
            {"followCharacterRoot", cam.followCharacterRoot},
            {"followCharacterHeading", cam.followCharacterHeading},
            {"followDampingTauSec", detail::finiteOrClamp(cam.followDampingTauSec, 0.24f, 0.0f, 1.0f)},
        }},
        {"dof", {
            {"enabled", dof.enabled},
            {"autoFocusFace", dof.autoFocusFace},
            {"fStop", dof.fStop},
            {"focusDistanceM", dof.focusDistanceM},
            {"maxBlurRadiusPx", dof.maxBlurRadiusPx},
            {"bokehHighlightBoost", dof.bokehHighlightBoost},
        }},
    };
}

[[nodiscard]] inline Result<CharacterLookDevPreset> parseCharacterLookDevPresetJson(
    const nlohmann::json& root,
    std::string& outError)
{
    outError.clear();
    if (!root.is_object()) {
        outError = "LookDev preset root must be a JSON object.";
        return makeError(Error::InvalidArgument);
    }

    if (const auto it = root.find("schema"); it != root.end() && !it->is_null()) {
        if (!it->is_string()) {
            outError = "Field 'schema' must be a string.";
            return makeError(Error::InvalidArgument);
        }
        const std::string schema = it->get<std::string>();
        if (schema != kCharacterLookDevPresetSchema) {
            outError = "Unexpected LookDev preset schema '" + schema + "'; expected '" +
                std::string(kCharacterLookDevPresetSchema) + "'.";
            return makeError(Error::InvalidArgument);
        }
    }

    CharacterLookDevPreset preset{};
    if (const auto it = root.find("schemaVersion"); it != root.end() && !it->is_null()) {
        if (!it->is_number_integer()) {
            outError = "Field 'schemaVersion' must be an integer.";
            return makeError(Error::InvalidArgument);
        }
        const int64_t ver = it->get<int64_t>();
        if (ver < 1 || ver > static_cast<int64_t>(kCharacterLookDevPresetSchemaVersion)) {
            outError = "Unsupported LookDev preset schemaVersion " + std::to_string(ver) +
                " (supported: 1.." + std::to_string(kCharacterLookDevPresetSchemaVersion) + ").";
            return makeError(Error::Unsupported);
        }
        preset.schemaVersion = static_cast<uint32_t>(ver);
    }

    if (!detail::readOptionalString(root, "name", preset.name, "root", outError) ||
        !detail::readOptionalString(root, "notes", preset.notes, "root", outError) ||
        !detail::readOptionalString(root, "savedTimestamp", preset.savedTimestamp, "root", outError)) {
        return makeError(Error::InvalidArgument);
    }

    // 1. Wardrobe & modular outfit slots
    if (const auto it = root.find("wardrobe"); it != root.end() && !it->is_null()) {
        if (!it->is_object()) {
            outError = "Section 'wardrobe' must be a JSON object.";
            return makeError(Error::InvalidArgument);
        }
        if (!detail::readOptionalString(*it, "outfitScenePath", preset.outfitScenePath, "wardrobe", outError) ||
            !detail::readOptionalBoolMap(*it, "outfitSlotVisibility", preset.outfitSlotVisibility, "wardrobe", outError)) {
            return makeError(Error::InvalidArgument);
        }
    }

    // 2. 3D Groom state
    if (const auto it = root.find("groom"); it != root.end() && !it->is_null()) {
        if (!it->is_object()) {
            outError = "Section 'groom' must be a JSON object.";
            return makeError(Error::InvalidArgument);
        }
        const auto& g = *it;
        if (!detail::readOptionalString(g, "scalpHairstyleAssetPath", preset.groom.scalpHairstyleAssetPath, "groom", outError) ||
            !detail::readOptionalString(g, "scalpHairstyleName", preset.groom.scalpHairstyleName, "groom", outError)) {
            return makeError(Error::InvalidArgument);
        }
        if (const auto layersIt = g.find("layers"); layersIt != g.end() && !layersIt->is_null()) {
            if (!layersIt->is_object()) {
                outError = "Section 'groom.layers' must be a JSON object.";
                return makeError(Error::InvalidArgument);
            }
            if (!detail::readOptionalBool(*layersIt, "scalp", preset.groom.scalpVisible, "groom.layers", outError) ||
                !detail::readOptionalBool(*layersIt, "eyelashes", preset.groom.eyelashesVisible, "groom.layers", outError) ||
                !detail::readOptionalBool(*layersIt, "eyebrows", preset.groom.eyebrowsVisible, "groom.layers", outError)) {
                return makeError(Error::InvalidArgument);
            }
        }
        if (const auto hairIt = g.find("hairAppearance"); hairIt != g.end() && !hairIt->is_null()) {
            if (!hairIt->is_object()) {
                outError = "Section 'groom.hairAppearance' must be a JSON object.";
                return makeError(Error::InvalidArgument);
            }
            const auto& ha = *hairIt;
            GroomHairAppearanceOverride ov{};
            std::string dyePresetToken;
            if (!detail::readOptionalString(ha, "preset", dyePresetToken, "groom.hairAppearance", outError)) {
                return makeError(Error::InvalidArgument);
            }
            if (!dyePresetToken.empty()) {
                GroomHairDyePreset parsedDye = GroomHairDyePreset::AssetDefault;
                if (!parseGroomHairDyePreset(dyePresetToken, parsedDye)) {
                    outError = "Invalid groom.hairAppearance.preset value '" + dyePresetToken + "'.";
                    return makeError(Error::InvalidArgument);
                }
                // Seed physical dye defaults from preset so minimal hand-authored JSON works cleanly;
                // any explicit numeric/bool keys below override these values losslessly.
                ov = makeGroomHairDyeOverride(parsedDye);
            }
            if (!detail::readOptionalBool(ha, "enabled", ov.enabled, "groom.hairAppearance", outError) ||
                !detail::readOptionalFloat(ha, "melanin", 0.02f, 0.98f, ov.melanin, "groom.hairAppearance", outError) ||
                !detail::readOptionalFloat(ha, "melaninRedness", 0.0f, 1.0f, ov.melaninRedness, "groom.hairAppearance", outError) ||
                !detail::readOptionalFloat(ha, "dyeWeight", 0.0f, 1.0f, ov.dyeWeight, "groom.hairAppearance", outError) ||
                !detail::readOptionalFloat3(ha, "dyeTint", 0.0f, 1.0f, ov.dyeTint, "groom.hairAppearance", outError) ||
                !detail::readOptionalFloat(ha, "longitudinalRoughness", 0.06f, 0.85f, ov.longitudinalRoughness, "groom.hairAppearance", outError) ||
                !detail::readOptionalFloat(ha, "azimuthalRoughness", 0.08f, 0.85f, ov.azimuthalRoughness, "groom.hairAppearance", outError) ||
                !detail::readOptionalFloat(ha, "cuticleAngleDegrees", -10.0f, 10.0f, ov.cuticleAngleDegrees, "groom.hairAppearance", outError) ||
                !detail::readOptionalFloat(ha, "diffuseReflectionWeight", 0.0f, 0.35f, ov.diffuseReflectionWeight, "groom.hairAppearance", outError) ||
                !detail::readOptionalBool(ha, "harmonizeEyebrows", ov.harmonizeEyebrows, "groom.hairAppearance", outError)) {
                return makeError(Error::InvalidArgument);
            }
            preset.groom.hairAppearance = ov;
        }
    }

    // 3. Character Rig state
    if (const auto it = root.find("rig"); it != root.end() && !it->is_null()) {
        if (!it->is_object()) {
            outError = "Section 'rig' must be a JSON object.";
            return makeError(Error::InvalidArgument);
        }
        const auto& r = *it;
        auto& dst = preset.rig;

        std::string poseToken;
        std::string heelToken;
        std::string gazeToken;
        std::string exprToken;
        if (!detail::readOptionalBool(r, "enabled", dst.enabled, "rig", outError) ||
            !detail::readOptionalString(r, "posePreset", poseToken, "rig", outError) ||
            !detail::readOptionalString(r, "animationClipPath", dst.animationClipPath, "rig", outError) ||
            !detail::readOptionalBool(r, "clipPlaying", dst.clipPlaying, "rig", outError) ||
            !detail::readOptionalBool(r, "clipLoop", dst.clipLoop, "rig", outError) ||
            !detail::readOptionalFloat(r, "clipPlaybackSpeed", 0.05f, 3.0f, dst.clipPlaybackSpeed, "rig", outError) ||
            !detail::readOptionalFloat(r, "clipCrossFadeDurationSec", 0.0f, 1.5f, dst.clipCrossFadeDurationSec, "rig", outError) ||
            !detail::readOptionalBool(r, "clipAdditiveBreathing", dst.clipAdditiveBreathing, "rig", outError) ||
            !detail::readOptionalBool(r, "clipFloorContactIk", dst.clipFloorContactIk, "rig", outError) ||
            !detail::readOptionalBool(r, "useDualQuaternionSkinning", dst.useDualQuaternionSkinning, "rig", outError) ||
            !detail::readOptionalBool(r, "legIkEnabled", dst.legIkEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "walkCadenceHz", 0.35f, 1.40f, dst.walkCadenceHz, "rig", outError) ||
            !detail::readOptionalFloat(r, "walkStrideScale", 0.40f, 1.40f, dst.walkStrideScale, "rig", outError) ||
            !detail::readOptionalString(r, "highHeelMode", heelToken, "rig", outError) ||
            !detail::readOptionalFloat(r, "proceduralHeelHeightMeters", 0.0f, 0.12f, dst.proceduralHeelHeightMeters, "rig", outError) ||
            !detail::readOptionalBool(r, "breathingEnabled", dst.breathingEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "breathingRateHz", 0.05f, 1.0f, dst.breathingRateHz, "rig", outError) ||
            !detail::readOptionalFloat(r, "breathingAmplitude", 0.0f, 2.0f, dst.breathingAmplitude, "rig", outError) ||
            !detail::readOptionalBool(r, "idleMicroMotionEnabled", dst.idleMicroMotionEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "idleMicroMotionScale", 0.0f, 2.0f, dst.idleMicroMotionScale, "rig", outError) ||
            !detail::readOptionalBool(r, "softBodyEnabled", dst.softBodyEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "softBodyAmplitude", 0.0f, 2.0f, dst.softBodyAmplitude, "rig", outError) ||
            !detail::readOptionalFloat(r, "softBodyStiffness", 0.35f, 2.5f, dst.softBodyStiffness, "rig", outError) ||
            !detail::readOptionalFloat(r, "softBodyDamping", 0.35f, 2.0f, dst.softBodyDamping, "rig", outError) ||
            !detail::readOptionalBool(r, "smpPhysicsEnabled", dst.smpPhysicsEnabled, "rig", outError) ||
            !detail::readOptionalBool(r, "smpBodyCollisionEnabled", dst.smpBodyCollisionEnabled, "rig", outError) ||
            !detail::readOptionalBool(r, "smpLeafFlutterEnabled", dst.smpLeafFlutterEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "smpStiffness", 0.05f, 3.0f, dst.smpStiffness, "rig", outError) ||
            !detail::readOptionalFloat(r, "smpDamping", 0.5f, 15.0f, dst.smpDamping, "rig", outError) ||
            !detail::readOptionalFloat(r, "smpGravityScale", 0.0f, 2.5f, dst.smpGravityScale, "rig", outError) ||
            !detail::readOptionalFloat(r, "smpWindStrength", 0.0f, 10.0f, dst.smpWindStrength, "rig", outError) ||
            !detail::readOptionalFloat(r, "smpWindAzimuthDeg", -180.0f, 180.0f, dst.smpWindAzimuthDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "smpWindTurbulence", 0.0f, 1.5f, dst.smpWindTurbulence, "rig", outError) ||
            !detail::readOptionalBool(r, "facialAnimationEnabled", dst.facialAnimationEnabled, "rig", outError) ||
            !detail::readOptionalBool(r, "autoBlinkEnabled", dst.autoBlinkEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "blinkIntervalSeconds", 1.2f, 10.0f, dst.blinkIntervalSeconds, "rig", outError) ||
            !detail::readOptionalFloat(r, "blinkClosurePeak", 0.5f, 1.05f, dst.blinkClosurePeak, "rig", outError) ||
            !detail::readOptionalString(r, "eyeGazeMode", gazeToken, "rig", outError) ||
            !detail::readOptionalBool(r, "eyeMicroSaccadesEnabled", dst.eyeMicroSaccadesEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "eyeSaccadeAmplitudeDeg", 0.0f, 6.0f, dst.eyeSaccadeAmplitudeDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "eyeManualYawDeg", -24.0f, 24.0f, dst.eyeManualYawDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "eyeManualPitchDeg", -15.0f, 15.0f, dst.eyeManualPitchDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "eyelidGazeFollowStrength", 0.0f, 1.5f, dst.eyelidGazeFollowStrength, "rig", outError) ||
            !detail::readOptionalBool(r, "headGazeFollowEnabled", dst.headGazeFollowEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "headGazeFollowWeight", 0.0f, 1.2f, dst.headGazeFollowWeight, "rig", outError) ||
            !detail::readOptionalFloat(r, "headGazeMaxYawDeg", 0.0f, 55.0f, dst.headGazeMaxYawDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "headGazeMaxPitchDeg", 0.0f, 35.0f, dst.headGazeMaxPitchDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "headGazeSmoothingSec", 0.0f, 0.8f, dst.headGazeSmoothingSec, "rig", outError) ||
            !detail::readOptionalFloat(r, "eyelidYawCouplingStrength", 0.0f, 1.5f, dst.eyelidYawCouplingStrength, "rig", outError) ||
            !detail::readOptionalFloat(r, "gazeBrowLiftStrength", 0.0f, 1.5f, dst.gazeBrowLiftStrength, "rig", outError) ||
            !detail::readOptionalBool(r, "breathLipPartingEnabled", dst.breathLipPartingEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "breathLipPartingAmplitude", 0.0f, 2.0f, dst.breathLipPartingAmplitude, "rig", outError) ||
            !detail::readOptionalString(r, "facialExpressionPreset", exprToken, "rig", outError) ||
            !detail::readOptionalFloatMap(r, "facialMorphOverrides", -2.0f, 3.0f, dst.facialMorphOverrides, "rig", outError) ||
            !detail::readOptionalFloatMap(r, "bodyMorphWeights", -2.0f, 3.0f, dst.bodyMorphWeights, "rig", outError) ||
            !detail::readOptionalBool(r, "rigLogicEnabled", dst.rigLogicEnabled, "rig", outError) ||
            !detail::readOptionalString(r, "rigLogicDnaPath", dst.rigLogicDnaPath, "rig", outError) ||
            !detail::readOptionalFloatMap(r, "rigLogicGuiControls", -1.0f, 1.0f, dst.rigLogicGuiControls, "rig", outError) ||
            !detail::readOptionalBool(r, "dynamicWrinklesEnabled", dst.dynamicWrinklesEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "dynamicWrinkleNormalStrength", 0.0f, 2.5f, dst.dynamicWrinkleNormalStrength, "rig", outError) ||
            !detail::readOptionalFloat(r, "dynamicWrinkleCavityStrength", 0.0f, 2.5f, dst.dynamicWrinkleCavityStrength, "rig", outError) ||
            !detail::readOptionalFloat(r, "dynamicWrinkleRoughnessStrength", 0.0f, 2.5f, dst.dynamicWrinkleRoughnessStrength, "rig", outError) ||
            !detail::readOptionalBool(r, "eyeOpticsEnabled", dst.eyeOpticsEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "eyeOpticsStrength", 0.0f, 2.0f, dst.eyeOpticsStrength, "rig", outError) ||
            !detail::readOptionalBool(r, "tearLineWetnessEnabled", dst.tearLineWetnessEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "tearLineWetnessStrength", 0.0f, 2.0f, dst.tearLineWetnessStrength, "rig", outError) ||
            !detail::readOptionalBool(r, "cheekBlushEnabled", dst.cheekBlushEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "cheekBlushStrength", 0.0f, 2.0f, dst.cheekBlushStrength, "rig", outError) ||
            !detail::readOptionalFloat(r, "cheekBlushBase", 0.0f, 1.0f, dst.cheekBlushBase, "rig", outError) ||
            !detail::readOptionalBool(r, "animTimelineLoop", dst.animTimelineLoop, "rig", outError) ||
            !detail::readOptionalBool(r, "animApplyTurnRootYaw", dst.animApplyTurnRootYaw, "rig", outError) ||
            !detail::readOptionalBool(r, "animTimelineSyncExpressions", dst.animTimelineSyncExpressions, "rig", outError) ||
            !detail::readOptionalFloat(r, "animStateBlendScale", 0.25f, 2.5f, dst.animStateBlendScale, "rig", outError) ||
            !detail::readOptionalBool(r, "ozzAnimationEnabled", dst.ozzAnimationEnabled, "rig", outError) ||
            !detail::readOptionalString(r, "ozzPartialClipName", dst.ozzPartialClipName, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzPartialWeight", 0.0f, 1.0f, dst.ozzPartialWeight, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzPartialPlaybackSpeed", 0.25f, 2.5f, dst.ozzPartialPlaybackSpeed, "rig", outError) ||
            !detail::readOptionalBool(r, "ozzPartialLoop", dst.ozzPartialLoop, "rig", outError) ||
            !detail::readOptionalBool(r, "ozzAdditiveLayerEnabled", dst.ozzAdditiveLayerEnabled, "rig", outError) ||
            !detail::readOptionalString(r, "ozzAdditiveClipName", dst.ozzAdditiveClipName, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzAdditiveWeight", 0.0f, 1.0f, dst.ozzAdditiveWeight, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzAdditivePlaybackSpeed", 0.25f, 2.5f, dst.ozzAdditivePlaybackSpeed, "rig", outError) ||
            !detail::readOptionalBool(r, "ozzTwoBoneIkEnabled", dst.ozzTwoBoneIkEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzLegIkSoften", 0.85f, 1.0f, dst.ozzLegIkSoften, "rig", outError) ||
            !detail::readOptionalBool(r, "ozzAimIkEnabled", dst.ozzAimIkEnabled, "rig", outError) ||
            !detail::readOptionalBool(r, "ozzFootLockEnabled", dst.ozzFootLockEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzFootLockWeight", 0.0f, 1.0f, dst.ozzFootLockWeight, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzFootLockEngageHeightM", 0.005f, 0.08f, dst.ozzFootLockEngageHeightM, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzFootLockReleaseHeightM", 0.015f, 0.14f, dst.ozzFootLockReleaseHeightM, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzFootLockEngageSpeedMps", 0.10f, 1.50f, dst.ozzFootLockEngageSpeedMps, "rig", outError) ||
            !detail::readOptionalBool(r, "ozzFootAnkleAlignEnabled", dst.ozzFootAnkleAlignEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzFootAnkleAlignStrength", 0.0f, 1.0f, dst.ozzFootAnkleAlignStrength, "rig", outError) ||
            !detail::readOptionalFloat(r, "ozzFootPelvisDropMaxM", 0.0f, 0.08f, dst.ozzFootPelvisDropMaxM, "rig", outError) ||
            !detail::readOptionalFloat(r, "rootMotionSpeedScale", 0.25f, 2.0f, dst.rootMotionSpeedScale, "rig", outError) ||
            !detail::readOptionalFloat(r, "rootMotionRunwayLengthM", 1.5f, 8.0f, dst.rootMotionRunwayLengthM, "rig", outError) ||
            !detail::readOptionalFloat(r, "rootMotionCircleRadiusM", 0.75f, 3.5f, dst.rootMotionCircleRadiusM, "rig", outError) ||
            !detail::readOptionalBool(r, "rootMotionCircleClockwise", dst.rootMotionCircleClockwise, "rig", outError) ||
            !detail::readOptionalFloat(r, "rootMotionTurnHoldSec", 0.5f, 5.0f, dst.rootMotionTurnHoldSec, "rig", outError) ||
            !detail::readOptionalBool(r, "terrainAdaptationEnabled", dst.terrainAdaptationEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "terrainNormalAlignStrength", 0.0f, 1.0f, dst.terrainNormalAlignStrength, "rig", outError) ||
            !detail::readOptionalFloat(r, "terrainMaxSlopeDeg", 10.0f, 45.0f, dst.terrainMaxSlopeDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "terrainMaxPelvisDropM", 0.03f, 0.24f, dst.terrainMaxPelvisDropM, "rig", outError) ||
            !detail::readOptionalBool(r, "handIkEnabled", dst.handIkEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "armIkSoften", 0.85f, 1.0f, dst.armIkSoften, "rig", outError) ||
            !detail::readOptionalFloat(r, "armClavicleLeadWeight", 0.0f, 0.45f, dst.armClavicleLeadWeight, "rig", outError) ||
            !detail::readOptionalFloat(r, "forearmTwistDistribution", 0.0f, 1.0f, dst.forearmTwistDistribution, "rig", outError) ||
            !detail::readOptionalBool(r, "handrailContactEnabled", dst.handrailContactEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "handrailContactWeight", 0.0f, 1.0f, dst.handrailContactWeight, "rig", outError) ||
            !detail::readOptionalBool(r, "worldReachEnabled", dst.worldReachEnabled, "rig", outError) ||
            !detail::readOptionalBool(r, "worldReachRightHand", dst.worldReachRightHand, "rig", outError) ||
            !detail::readOptionalFloat3(r, "worldReachTargetPos", -4.0f, 4.0f, dst.worldReachTargetPos, "rig", outError) ||
            !detail::readOptionalFloat(r, "worldReachWeight", 0.0f, 1.0f, dst.worldReachWeight, "rig", outError) ||
            !detail::readOptionalBool(r, "worldReachGazeGlance", dst.worldReachGazeGlance, "rig", outError) ||
            !detail::readOptionalBool(r, "propPendulumEnabled", dst.propPendulumEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "propPendulumAmplitude", 0.0f, 2.0f, dst.propPendulumAmplitude, "rig", outError) ||
            !detail::readOptionalBool(r, "propTwoHandedIkEnabled", dst.propTwoHandedIkEnabled, "rig", outError) ||
            !detail::readOptionalBool(r, "inertialPostureEnabled", dst.inertialPostureEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "inertialPostureStrength", 0.0f, 2.0f, dst.inertialPostureStrength, "rig", outError) ||
            !detail::readOptionalFloat(r, "inertialMaxPitchDeg", 4.0f, 24.0f, dst.inertialMaxPitchDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "inertialMaxBankDeg", 4.0f, 28.0f, dst.inertialMaxBankDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "inertialSlopeLeanGain", 0.0f, 1.0f, dst.inertialSlopeLeanGain, "rig", outError) ||
            !detail::readOptionalFloat(r, "inertialPropCounterGain", 0.0f, 2.0f, dst.inertialPropCounterGain, "rig", outError) ||
            !detail::readOptionalBool(r, "strideWarpingEnabled", dst.strideWarpingEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "strideWarpStrength", 0.0f, 1.0f, dst.strideWarpStrength, "rig", outError) ||
            !detail::readOptionalBool(r, "orientationWarpingEnabled", dst.orientationWarpingEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "orientationWarpMaxDeg", 0.0f, 35.0f, dst.orientationWarpMaxDeg, "rig", outError) ||
            !detail::readOptionalBool(r, "turnInPlaceEnabled", dst.turnInPlaceEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "turnInPlaceTriggerDeg", 35.0f, 110.0f, dst.turnInPlaceTriggerDeg, "rig", outError) ||
            !detail::readOptionalFloat(r, "turnInPlaceDwellSec", 0.05f, 1.5f, dst.turnInPlaceDwellSec, "rig", outError) ||
            !detail::readOptionalBool(r, "propInteractAutoHandTransfer", dst.propInteractAutoHandTransfer, "rig", outError) ||
            !detail::readOptionalBool(r, "propInteractPreferredHandRight", dst.propInteractPreferredHandRight, "rig", outError) ||
            !detail::readOptionalFloat(r, "propInteractSpeedScale", 0.5f, 2.0f, dst.propInteractSpeedScale, "rig", outError) ||
            !detail::readOptionalFloat(r, "propInteractSpineBendDeg", 0.0f, 20.0f, dst.propInteractSpineBendDeg, "rig", outError) ||
            !detail::readOptionalBool(r, "propInteractGazeLock", dst.propInteractGazeLock, "rig", outError) ||
            !detail::readOptionalBool(r, "deadBlendingEnabled", dst.deadBlendingEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "deadBlendHalflifeSec", 0.03f, 0.35f, dst.deadBlendHalflifeSec, "rig", outError) ||
            !detail::readOptionalFloat(r, "deadBlendDurationSec", 0.08f, 0.65f, dst.deadBlendDurationSec, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionControlWalkSpeedMps", 0.4f, 2.2f, dst.motionControlWalkSpeedMps, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionControlRunSpeedMps", 1.2f, 4.0f, dst.motionControlRunSpeedMps, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionControlSprintSpeedMps", 2.0f, 5.5f, dst.motionControlSprintSpeedMps, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionControlPosHalflifeSec", 0.05f, 0.60f, dst.motionControlPosHalflifeSec, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionControlRotHalflifeSec", 0.04f, 0.50f, dst.motionControlRotHalflifeSec, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionControlRootClampM", 0.04f, 0.40f, dst.motionControlRootClampM, "rig", outError) ||
            !detail::readOptionalBool(r, "motionControlStageBoundsClamp", dst.motionControlStageBoundsClamp, "rig", outError) ||
            !detail::readOptionalBool(r, "motionControlDebugTrajectory", dst.motionControlDebugTrajectory, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionMatchingTrajectoryWeight", 0.2f, 3.5f, dst.motionMatchingTrajectoryWeight, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionMatchingPoseWeight", 0.2f, 3.5f, dst.motionMatchingPoseWeight, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionMatchingContinuationBias", 0.0f, 0.85f, dst.motionMatchingContinuationBias, "rig", outError) ||
            !detail::readOptionalFloat(r, "motionMatchingSearchIntervalSec", 0.016f, 0.25f, dst.motionMatchingSearchIntervalSec, "rig", outError) ||
            !detail::readOptionalBool(r, "motionMatchingAllowDodge", dst.motionMatchingAllowDodge, "rig", outError) ||
            !detail::readOptionalBool(r, "lmmStyleMorphEnabled", dst.lmmStyleMorphEnabled, "rig", outError) ||
            !detail::readOptionalFloat(r, "lmmManifoldAnchorRate", 0.02f, 0.40f, dst.lmmManifoldAnchorRate, "rig", outError) ||
            !detail::readOptionalBool(r, "facialPerformancePlaying", dst.facialPerformancePlaying, "rig", outError) ||
            !detail::readOptionalBool(r, "facialPerformanceLoop", dst.facialPerformanceLoop, "rig", outError) ||
            !detail::readOptionalBool(r, "facialPerformanceSyncBodyTimeline", dst.facialPerformanceSyncBodyTimeline, "rig", outError) ||
            !detail::readOptionalBool(r, "facialPerformanceSpeechEnabled", dst.facialPerformanceSpeechEnabled, "rig", outError) ||
            !detail::readOptionalBool(r, "facialPerformanceHeadGazeAccents", dst.facialPerformanceHeadGazeAccents, "rig", outError) ||
            !detail::readOptionalFloat(r, "facialPerformanceSpeed", 0.25f, 2.0f, dst.facialPerformanceSpeed, "rig", outError) ||
            !detail::readOptionalFloat(r, "facialPerformanceIntensity", 0.0f, 1.5f, dst.facialPerformanceIntensity, "rig", outError) ||
            !detail::readOptionalFloat(r, "facialPerformanceSpeechIntensity", 0.0f, 1.5f, dst.facialPerformanceSpeechIntensity, "rig", outError)) {
            return makeError(Error::InvalidArgument);
        }
        if (const auto wIt = r.find("lmmStyleWeights"); wIt != r.end() && !wIt->is_null()) {
            if (!wIt->is_array() || wIt->size() != kLmmStyleDim) {
                outError = "Field 'rig.lmmStyleWeights' must be a 5-element number array.";
                return makeError(Error::InvalidArgument);
            }
            for (size_t si = 0u; si < kLmmStyleDim; ++si) {
                if (!(*wIt)[si].is_number()) {
                    outError = "Field 'rig.lmmStyleWeights' elements must be numbers.";
                    return makeError(Error::InvalidArgument);
                }
                const double raw = (*wIt)[si].get<double>();
                if (!std::isfinite(raw)) {
                    outError = "Field 'rig.lmmStyleWeights' elements must be finite.";
                    return makeError(Error::InvalidArgument);
                }
                dst.lmmStyleWeights[si] = static_cast<float>(std::clamp(raw, 0.0, 1.0));
            }
        }
        std::string animStateToken;
        std::string animTimelineToken;
        std::string facialPerfToken;
        std::string ozzPartialMaskToken;
        std::string ozzAdditiveMaskToken;
        std::string rootMotionModeToken;
        std::string terrainModeToken;
        std::string handheldPropToken;
        std::string propInteractModeToken;
        std::string motionControlModeToken;
        std::string motionBackendKindToken;
        std::string motionMatchingStyleToken;
        float propSrcPedF = static_cast<float>(dst.propInteractSourcePedestal);
        float propDstPedF = static_cast<float>(dst.propInteractDestPedestal);
        if (!detail::readOptionalString(r, "animTargetState", animStateToken, "rig", outError) ||
            !detail::readOptionalString(r, "animTimelinePreset", animTimelineToken, "rig", outError) ||
            !detail::readOptionalString(r, "facialPerformancePreset", facialPerfToken, "rig", outError) ||
            !detail::readOptionalString(r, "ozzPartialMask", ozzPartialMaskToken, "rig", outError) ||
            !detail::readOptionalString(r, "ozzAdditiveMask", ozzAdditiveMaskToken, "rig", outError) ||
            !detail::readOptionalString(r, "rootMotionMode", rootMotionModeToken, "rig", outError) ||
            !detail::readOptionalString(r, "terrainMode", terrainModeToken, "rig", outError) ||
            !detail::readOptionalString(r, "handheldPropPreset", handheldPropToken, "rig", outError) ||
            !detail::readOptionalString(r, "propInteractMode", propInteractModeToken, "rig", outError) ||
            !detail::readOptionalString(r, "motionControlMode", motionControlModeToken, "rig", outError) ||
            !detail::readOptionalString(r, "motionBackendKind", motionBackendKindToken, "rig", outError) ||
            !detail::readOptionalString(r, "motionMatchingStyle", motionMatchingStyleToken, "rig", outError) ||
            !detail::readOptionalFloat(r, "propInteractSourcePedestal", 0.0f, 2.0f, propSrcPedF, "rig", outError) ||
            !detail::readOptionalFloat(r, "propInteractDestPedestal", 0.0f, 2.0f, propDstPedF, "rig", outError)) {
            return makeError(Error::InvalidArgument);
        }
        dst.propInteractSourcePedestal = static_cast<uint8_t>(std::lround(std::clamp(propSrcPedF, 0.0f, 2.0f)));
        dst.propInteractDestPedestal = static_cast<uint8_t>(std::lround(std::clamp(propDstPedF, 0.0f, 2.0f)));
        if (!motionControlModeToken.empty()) {
            CharacterMotionControlMode parsedMc = CharacterMotionControlMode::Off;
            if (!parseCharacterMotionControlMode(motionControlModeToken, parsedMc)) {
                outError = "Invalid rig.motionControlMode value '" + motionControlModeToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.motionControlMode = parsedMc;
        }
        if (!motionBackendKindToken.empty()) {
            CharacterMotionBackendKind parsedBk = CharacterMotionBackendKind::StateMachineAdapter;
            if (!parseCharacterMotionBackendKind(motionBackendKindToken, parsedBk)) {
                outError = "Invalid rig.motionBackendKind value '" + motionBackendKindToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.motionBackendKind = parsedBk;
        }
        if (!motionMatchingStyleToken.empty()) {
            if (const auto parsedStyle = parseCharacterMotionStyle(motionMatchingStyleToken)) {
                dst.motionMatchingStyle = *parsedStyle;
            } else {
                outError = "Invalid rig.motionMatchingStyle value '" + motionMatchingStyleToken + "'.";
                return makeError(Error::InvalidArgument);
            }
        }
        if (!propInteractModeToken.empty()) {
            CharacterPropInteractMode parsedPi = CharacterPropInteractMode::Off;
            if (!parseCharacterPropInteractMode(propInteractModeToken, parsedPi)) {
                outError = "Invalid rig.propInteractMode value '" + propInteractModeToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.propInteractMode = parsedPi;
        }
        if (!handheldPropToken.empty()) {
            CharacterHandheldPropPreset parsedProp = CharacterHandheldPropPreset::None;
            if (!parseCharacterHandheldPropPreset(handheldPropToken, parsedProp)) {
                outError = "Invalid rig.handheldPropPreset value '" + handheldPropToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.handheldPropPreset = parsedProp;
        }
        if (!rootMotionModeToken.empty()) {
            CharacterRootMotionMode parsedRm = CharacterRootMotionMode::InPlace;
            if (!parseCharacterRootMotionMode(rootMotionModeToken, parsedRm)) {
                outError = "Invalid rig.rootMotionMode value '" + rootMotionModeToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.rootMotionMode = parsedRm;
        }
        if (!terrainModeToken.empty()) {
            CharacterTerrainMode parsedTm = CharacterTerrainMode::AutoScene;
            if (!parseCharacterTerrainMode(terrainModeToken, parsedTm)) {
                outError = "Invalid rig.terrainMode value '" + terrainModeToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.terrainMode = parsedTm;
        }
        if (!ozzPartialMaskToken.empty()) {
            const auto parsedMask = parseCharacterOzzPartialMask(ozzPartialMaskToken);
            if (!parsedMask) {
                outError = "Invalid rig.ozzPartialMask value '" + ozzPartialMaskToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.ozzPartialMask = *parsedMask;
        }
        if (!ozzAdditiveMaskToken.empty()) {
            const auto parsedAddMask = parseCharacterOzzPartialMask(ozzAdditiveMaskToken);
            if (!parsedAddMask) {
                outError = "Invalid rig.ozzAdditiveMask value '" + ozzAdditiveMaskToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.ozzAdditiveMask = *parsedAddMask;
        }
        if (!animStateToken.empty()) {
            const auto parsedState = parseCharacterAnimStateId(animStateToken);
            if (!parsedState) {
                outError = "Invalid rig.animTargetState value '" + animStateToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.animTargetState = *parsedState;
        }
        if (!animTimelineToken.empty()) {
            const auto parsedTl = parseCharacterAnimTimelinePreset(animTimelineToken);
            if (!parsedTl) {
                outError = "Invalid rig.animTimelinePreset value '" + animTimelineToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.animTimelinePreset = *parsedTl;
        }
        if (!facialPerfToken.empty()) {
            const auto parsedFp = parseCharacterFacialPerformancePreset(facialPerfToken);
            if (!parsedFp) {
                outError = "Invalid rig.facialPerformancePreset value '" + facialPerfToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            dst.facialPerformancePreset = *parsedFp;
        }

        if (!poseToken.empty() && !parseCharacterPosePreset(poseToken, dst.posePreset)) {
            outError = "Invalid rig.posePreset value '" + poseToken + "'.";
            return makeError(Error::InvalidArgument);
        }
        if (!heelToken.empty() && !parseHighHeelPostureMode(heelToken, dst.highHeelMode)) {
            outError = "Invalid rig.highHeelMode value '" + heelToken + "'.";
            return makeError(Error::InvalidArgument);
        }
        if (!gazeToken.empty() && !parseCharacterEyeGazeMode(gazeToken, dst.eyeGazeMode)) {
            outError = "Invalid rig.eyeGazeMode value '" + gazeToken + "'.";
            return makeError(Error::InvalidArgument);
        }
        if (!exprToken.empty() && !parseCharacterFacialExpressionPreset(exprToken, dst.facialExpressionPreset)) {
            outError = "Invalid rig.facialExpressionPreset value '" + exprToken + "'.";
            return makeError(Error::InvalidArgument);
        }
    }

    // 4. Portrait Studio Lighting
    if (const auto it = root.find("lighting"); it != root.end() && !it->is_null()) {
        if (!it->is_object()) {
            outError = "Section 'lighting' must be a JSON object.";
            return makeError(Error::InvalidArgument);
        }
        const auto& l = *it;
        std::string lightPresetToken;
        if (!detail::readOptionalString(l, "preset", lightPresetToken, "lighting", outError) ||
            !detail::readOptionalFloat(l, "rigAzimuthOffsetDeg", -180.0f, 180.0f, preset.lighting.rigAzimuthOffsetDeg, "lighting", outError) ||
            !detail::readOptionalFloat(l, "keyIntensityScale", 0.0f, 3.0f, preset.lighting.keyIntensityScale, "lighting", outError) ||
            !detail::readOptionalFloat(l, "rimIntensityScale", 0.0f, 3.0f, preset.lighting.rimIntensityScale, "lighting", outError) ||
            !detail::readOptionalFloat(l, "envIntensityScale", 0.0f, 3.0f, preset.lighting.envIntensityScale, "lighting", outError) ||
            !detail::readOptionalFloat(l, "envRotationOffsetDeg", -180.0f, 180.0f, preset.lighting.envRotationOffsetDeg, "lighting", outError) ||
            !detail::readOptionalFloat(l, "exposureOffsetEV", -4.0f, 4.0f, preset.lighting.exposureOffsetEV, "lighting", outError)) {
            return makeError(Error::InvalidArgument);
        }
        if (!lightPresetToken.empty() && !parseStudioLightingPresetFlexible(lightPresetToken, preset.lighting.preset)) {
            outError = "Invalid lighting.preset value '" + lightPresetToken + "'.";
            return makeError(Error::InvalidArgument);
        }
    }

    // 5. Portrait Camera & Turntable
    if (const auto it = root.find("camera"); it != root.end() && !it->is_null()) {
        if (!it->is_object()) {
            outError = "Section 'camera' must be a JSON object.";
            return makeError(Error::InvalidArgument);
        }
        const auto& c = *it;
        std::string camPresetToken;
        if (!detail::readOptionalString(c, "activePreset", camPresetToken, "camera", outError)) {
            return makeError(Error::InvalidArgument);
        }
        if (!camPresetToken.empty()) {
            if (!parseCharacterCameraPreset(camPresetToken, preset.camera.activePreset)) {
                outError = "Invalid camera.activePreset value '" + camPresetToken + "'.";
                return makeError(Error::InvalidArgument);
            }
            preset.camera.focalLengthMm = characterCameraDefaultFocalMm(preset.camera.activePreset);
        }
        if (!detail::readOptionalFloat(c, "focalLengthMm", 16.0f, 200.0f, preset.camera.focalLengthMm, "camera", outError) ||
            !detail::readOptionalFloat(c, "orbitAzimuthOffsetDeg", -180.0f, 180.0f, preset.camera.orbitAzimuthOffsetDeg, "camera", outError) ||
            !detail::readOptionalFloat(c, "orbitElevationOffsetDeg", -45.0f, 65.0f, preset.camera.orbitElevationOffsetDeg, "camera", outError) ||
            !detail::readOptionalFloat(c, "distanceScale", 0.45f, 2.20f, preset.camera.distanceScale, "camera", outError) ||
            !detail::readOptionalFloat(c, "targetHeightOffsetM", -0.45f, 0.45f, preset.camera.targetHeightOffsetM, "camera", outError) ||
            !detail::readOptionalBool(c, "turntableEnabled", preset.camera.turntableEnabled, "camera", outError) ||
            !detail::readOptionalFloat(c, "turntableSpeedDegPerSec", -60.0f, 60.0f, preset.camera.turntableSpeedDegPerSec, "camera", outError) ||
            !detail::readOptionalBool(c, "turntablePauseOnDrag", preset.camera.turntablePauseOnDrag, "camera", outError) ||
            !detail::readOptionalBool(c, "turntableSyncLightRig", preset.camera.turntableSyncLightRig, "camera", outError) ||
            !detail::readOptionalBool(c, "followCharacterRoot", preset.camera.followCharacterRoot, "camera", outError) ||
            !detail::readOptionalBool(c, "followCharacterHeading", preset.camera.followCharacterHeading, "camera", outError) ||
            !detail::readOptionalFloat(c, "followDampingTauSec", 0.0f, 1.0f, preset.camera.followDampingTauSec, "camera", outError)) {
            return makeError(Error::InvalidArgument);
        }
    }

    // 6. Cinematic Depth of Field
    if (const auto it = root.find("dof"); it != root.end() && !it->is_null()) {
        if (!it->is_object()) {
            outError = "Section 'dof' must be a JSON object.";
            return makeError(Error::InvalidArgument);
        }
        const auto& d = *it;
        if (!detail::readOptionalBool(d, "enabled", preset.dof.enabled, "dof", outError) ||
            !detail::readOptionalBool(d, "autoFocusFace", preset.dof.autoFocusFace, "dof", outError) ||
            !detail::readOptionalFloat(d, "fStop", 1.0f, 22.0f, preset.dof.fStop, "dof", outError) ||
            !detail::readOptionalFloat(d, "focusDistanceM", 0.05f, 50.0f, preset.dof.focusDistanceM, "dof", outError) ||
            !detail::readOptionalFloat(d, "maxBlurRadiusPx", 4.0f, 48.0f, preset.dof.maxBlurRadiusPx, "dof", outError) ||
            !detail::readOptionalFloat(d, "bokehHighlightBoost", 0.0f, 2.0f, preset.dof.bokehHighlightBoost, "dof", outError)) {
            return makeError(Error::InvalidArgument);
        }
    }

    clampCharacterDoFControls(preset.dof);
    return preset;
}

// ============================================================================
// File I/O & Preset Directory Discovery Helpers
// ============================================================================
[[nodiscard]] inline Result<> saveCharacterLookDevPresetFile(
    const std::filesystem::path& path,
    const CharacterLookDevPreset& preset,
    std::string& outError,
    LookDevPresetRevision* revision = nullptr)
{
    outError.clear();
    if (path.empty()) {
        outError = "Cannot save LookDev preset to an empty file path.";
        return makeError(Error::InvalidArgument);
    }

    CharacterLookDevPreset toSave = preset;
    toSave.schemaVersion = kCharacterLookDevPresetSchemaVersion;
    if (toSave.savedTimestamp.empty()) {
        toSave.savedTimestamp = currentUtcTimestampIso8601();
    }
    if (toSave.name.empty()) {
        toSave.name = detail::stripPresetExtension(io::pathUtf8(path.filename()));
    }

    std::string serialized;
    try {
        serialized = serializeCharacterLookDevPresetJson(toSave).dump(2) + "\n";
    } catch (const std::exception& e) {
        outError = std::string("Failed to serialize LookDev preset JSON: ") + e.what();
        return makeError(Error::Failure);
    }

    const io::DocumentText missing;
    const bool updating = revision && revision->path == path && revision->name == toSave.name;
    const auto* expected = updating ? &revision->contents : (revision ? &missing : nullptr);
    const auto result = io::writeDocument(path, serialized, outError, expected);
    if (result != io::DocumentWrite::Saved) {
        if (result == io::DocumentWrite::Conflict) {
            outError = updating ? "Preset changed on disk. Reload or save under a new name: "
                                : "Preset already exists. Load it first or choose a new name: ";
            outError += io::pathUtf8(path);
        }
        return makeError(Error::Failure);
    }
    if (revision) { *revision = {path, toSave.name, std::move(serialized)}; }
    return {};
}

[[nodiscard]] inline Result<CharacterLookDevPreset> loadCharacterLookDevPresetFile(
    const std::filesystem::path& path,
    std::string& outError,
    LookDevPresetRevision* revision = nullptr)
{
    outError.clear();
    if (path.empty()) {
        outError = "LookDev preset file path is empty.";
        return makeError(Error::InvalidArgument);
    }

    io::DocumentText contents;
    if (!io::readDocument(path, contents, outError)) { return makeError(Error::Failure); }
    if (!contents) {
        outError = "Failed to open LookDev preset file: " + io::pathUtf8(path);
        return makeError(Error::Failure);
    }

    nlohmann::json root;
    try {
        root = nlohmann::json::parse(*contents);
    } catch (const std::exception& e) {
        outError = "Malformed JSON in LookDev preset '" + io::pathUtf8(path) + "': " + e.what();
        return makeError(Error::InvalidArgument);
    }

    auto parsed = parseCharacterLookDevPresetJson(root, outError);
    if (!parsed) {
        outError = "Invalid LookDev preset '" + io::pathUtf8(path) + "': " + outError;
        return makeError(parsed.error());
    }
    if (parsed->name.empty()) {
        parsed->name = detail::stripPresetExtension(io::pathUtf8(path.filename()));
    }
    if (revision) { *revision = {path, parsed->name, std::move(contents)}; }
    return parsed;
}

[[nodiscard]] inline Result<> deleteCharacterLookDevPresetFile(
    const std::filesystem::path& path,
    std::string& outError)
{
    outError.clear();
    if (path.empty()) {
        outError = "Cannot delete LookDev preset: path is empty.";
        return makeError(Error::InvalidArgument);
    }
    std::error_code ec;
    const bool removed = std::filesystem::remove(path, ec);
    if (ec) {
        outError = "Failed to delete LookDev preset '" + io::pathUtf8(path) + "': " + ec.message();
        return makeError(Error::Failure);
    }
    if (!removed) {
        outError = "LookDev preset file does not exist: " + io::pathUtf8(path);
        return makeError(Error::InvalidArgument);
    }
    return {};
}

[[nodiscard]] inline std::vector<DiscoveredLookDevPreset> discoverCharacterLookDevPresets(
    const std::filesystem::path& directory)
{
    std::vector<DiscoveredLookDevPreset> discovered;
    std::error_code dirEc;
    if (directory.empty() || !std::filesystem::is_directory(directory, dirEc)) {
        return discovered;
    }

    std::error_code iterEc;
    for (const auto& entry : std::filesystem::directory_iterator(directory, iterEc)) {
        if (iterEc) {
            break;
        }
        std::error_code fileEc;
        if (!entry.is_regular_file(fileEc) || fileEc) {
            continue;
        }
        const std::string fname = io::pathUtf8(entry.path().filename());
        const std::string fnameLow = detail::toLowerAsciiCopy(fname);
        if (!fnameLow.ends_with(".json")) {
            continue;
        }

        std::ifstream in(entry.path(), std::ios::binary);
        if (!in.is_open()) {
            continue;
        }
        nlohmann::json j;
        try {
            in >> j;
        } catch (...) {
            continue;
        }
        if (!j.is_object()) {
            continue;
        }
        if (const auto sIt = j.find("schema"); sIt != j.end() && sIt->is_string()) {
            if (sIt->get<std::string>() != kCharacterLookDevPresetSchema) {
                continue;
            }
        } else if (!fnameLow.ends_with(kCharacterLookDevPresetExtension)) {
            continue;
        }
        if (const auto vIt = j.find("schemaVersion"); vIt != j.end() && !vIt->is_null()) {
            if (!vIt->is_number_integer()) {
                continue;
            }
            const int64_t ver = vIt->get<int64_t>();
            if (ver < 1 || ver > static_cast<int64_t>(kCharacterLookDevPresetSchemaVersion)) {
                continue;
            }
        }

        DiscoveredLookDevPreset item{};
        item.filePath = entry.path().lexically_normal();
        if (const auto it = j.find("name"); it != j.end() && it->is_string()) {
            item.name = it->get<std::string>();
        }
        if (item.name.empty()) {
            item.name = detail::stripPresetExtension(fname);
        }
        if (const auto it = j.find("notes"); it != j.end() && it->is_string()) {
            item.notes = it->get<std::string>();
        }
        if (const auto it = j.find("savedTimestamp"); it != j.end() && it->is_string()) {
            item.savedTimestamp = it->get<std::string>();
        }
        if (const auto wIt = j.find("wardrobe"); wIt != j.end() && wIt->is_object()) {
            if (const auto pIt = wIt->find("outfitScenePath"); pIt != wIt->end() && pIt->is_string()) {
                item.outfitScenePath = pIt->get<std::string>();
            }
        }
        discovered.push_back(std::move(item));
    }

    std::sort(discovered.begin(), discovered.end(),
        [](const DiscoveredLookDevPreset& a, const DiscoveredLookDevPreset& b) {
            if (a.savedTimestamp != b.savedTimestamp) {
                return a.savedTimestamp > b.savedTimestamp; // Newest first
            }
            if (a.name != b.name) {
                return a.name < b.name;
            }
            return a.filePath < b.filePath;
        });
    return discovered;
}

} // namespace metallic::render
