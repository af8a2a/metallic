#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace metallic::render {

// ============================================================================
// M4.5B Multi-HKX Skeletal Animation State Machine & Timeline Choreography
// ============================================================================

enum class CharacterAnimStateId : uint8_t {
    Idle = 0,
    Walk = 1,
    Run = 2,
    TurnLeft = 3,
    TurnRight = 4,
    Turn180 = 5,
    Wave = 6,
    Pose = 7,
    Count = 8,
};

inline constexpr size_t kCharacterAnimStateCount = static_cast<size_t>(CharacterAnimStateId::Count);

enum class CharacterAnimTimelinePreset : uint8_t {
    Off = 0,
    RunwayShowcase = 1,
    LocomotionCycle = 2,
    EditorialPoses = 3,
    Count = 4,
};

struct CharacterAnimTimelineSegment {
    std::string label;
    CharacterAnimStateId state = CharacterAnimStateId::Idle;
    std::string clipOverride;      // Optional explicit clip name/path (empty = use state's bound clip)
    float durationSec = 2.5f;      // Segment wall-clock hold before next transition
    float blendInSec = 0.35f;      // C2 quintic dual-clip cross-fade window on segment entry
    float playbackSpeed = 1.0f;    // Clip local playback multiplier
    bool loopClip = true;          // Wrap clip or hold end pose inside segment
    float turnYawDeltaDeg = 0.0f;  // Smooth root heading yaw sweep over [0.10..0.90] of segment
    uint8_t facialPresetIndex = 0u;// CharacterFacialExpressionPreset enum value when syncExpression==true
    bool syncExpression = false;
};

// C2-continuous Quintic Smoothstep: zero first & second derivatives at t=0 and t=1
// Eliminates velocity kinks and bone acceleration snaps during clip cross-fades & turn sweeps.
inline float animQuinticSmoothstep(float t)
{
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline const char* characterAnimStateName(CharacterAnimStateId state)
{
    switch (state) {
    case CharacterAnimStateId::Idle:      return "idle";
    case CharacterAnimStateId::Walk:      return "walk";
    case CharacterAnimStateId::Run:       return "run";
    case CharacterAnimStateId::TurnLeft:  return "turn-left";
    case CharacterAnimStateId::TurnRight: return "turn-right";
    case CharacterAnimStateId::Turn180:   return "turn-180";
    case CharacterAnimStateId::Wave:      return "wave";
    case CharacterAnimStateId::Pose:      return "pose";
    default:                              return "idle";
    }
}

inline const char* characterAnimStateDisplayName(CharacterAnimStateId state)
{
    switch (state) {
    case CharacterAnimStateId::Idle:      return "Idle";
    case CharacterAnimStateId::Walk:      return "Walk";
    case CharacterAnimStateId::Run:       return "Run";
    case CharacterAnimStateId::TurnLeft:  return "Turn L 90";
    case CharacterAnimStateId::TurnRight: return "Turn R 90";
    case CharacterAnimStateId::Turn180:   return "Turn 180";
    case CharacterAnimStateId::Wave:      return "Wave";
    case CharacterAnimStateId::Pose:      return "Pose";
    default:                              return "Idle";
    }
}

inline std::optional<CharacterAnimStateId> parseCharacterAnimStateId(std::string_view text)
{
    std::string k;
    k.reserve(text.size());
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            k.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (k == "idle" || k == "stand") { return CharacterAnimStateId::Idle; }
    if (k == "walk" || k == "catwalk" || k == "locomotion") { return CharacterAnimStateId::Walk; }
    if (k == "run" || k == "jog" || k == "sprint") { return CharacterAnimStateId::Run; }
    if (k == "turnleft" || k == "turnl" || k == "turnleft90" || k == "left") { return CharacterAnimStateId::TurnLeft; }
    if (k == "turnright" || k == "turnr" || k == "turnright90" || k == "right") { return CharacterAnimStateId::TurnRight; }
    if (k == "turn180" || k == "turnback" || k == "pivot180" || k == "180") { return CharacterAnimStateId::Turn180; }
    if (k == "wave" || k == "greet" || k == "greeting") { return CharacterAnimStateId::Wave; }
    if (k == "pose" || k == "hip" || k == "hippose") { return CharacterAnimStateId::Pose; }
    return std::nullopt;
}

inline bool characterAnimStateIsOneShot(CharacterAnimStateId state)
{
    return state == CharacterAnimStateId::TurnLeft ||
           state == CharacterAnimStateId::TurnRight ||
           state == CharacterAnimStateId::Turn180 ||
           state == CharacterAnimStateId::Wave;
}

inline bool characterAnimStateIsCyclicLocomotion(CharacterAnimStateId state)
{
    return state == CharacterAnimStateId::Walk || state == CharacterAnimStateId::Run;
}

inline float characterAnimStateDefaultYawDeltaDeg(CharacterAnimStateId state)
{
    switch (state) {
    case CharacterAnimStateId::TurnLeft:  return +90.0f;
    case CharacterAnimStateId::TurnRight: return -90.0f;
    case CharacterAnimStateId::Turn180:   return +180.0f;
    default:                              return 0.0f;
    }
}

// Curated transition cross-fade matrix (seconds)
inline float characterAnimDefaultBlendSec(CharacterAnimStateId fromState, CharacterAnimStateId toState)
{
    if (fromState == toState) {
        return 0.25f;
    }
    if (characterAnimStateIsCyclicLocomotion(fromState) && characterAnimStateIsCyclicLocomotion(toState)) {
        return 0.26f; // Phase-matched Walk <-> Run
    }
    if (toState == CharacterAnimStateId::TurnLeft ||
        toState == CharacterAnimStateId::TurnRight ||
        toState == CharacterAnimStateId::Turn180) {
        return 0.28f;
    }
    if (fromState == CharacterAnimStateId::TurnLeft ||
        fromState == CharacterAnimStateId::TurnRight ||
        fromState == CharacterAnimStateId::Turn180) {
        return 0.34f;
    }
    if (toState == CharacterAnimStateId::Wave || fromState == CharacterAnimStateId::Wave) {
        return 0.34f;
    }
    if (toState == CharacterAnimStateId::Pose || fromState == CharacterAnimStateId::Pose) {
        return 0.42f;
    }
    return 0.35f; // Idle <-> Walk / default
}

inline std::vector<std::string_view> characterAnimStateDefaultClipCandidates(CharacterAnimStateId state)
{
    switch (state) {
    case CharacterAnimStateId::Idle:
        return {"Runway_Idle", "SVFI_BaseIdle", "Goetia_MageIdle", "Vanargand_Idle", "SQ_Idle"};
    case CharacterAnimStateId::Walk:
        return {"Runway_Walk", "SQ_Walk", "Vanargand_Walk", "Goetia_MageWalk"};
    case CharacterAnimStateId::Run:
        return {"Goetia_MageRun", "Runway_Walk", "Vanargand_Walk"};
    case CharacterAnimStateId::TurnLeft:
        return {"Turn_Left90", "Turn_Left180", "SVFI_LeftHandHip"};
    case CharacterAnimStateId::TurnRight:
        return {"Turn_Right90", "Turn_Right180", "SVFI_RightHandHip"};
    case CharacterAnimStateId::Turn180:
        return {"Turn_Left180", "Turn_Right180", "Turn_Left90"};
    case CharacterAnimStateId::Wave:
        return {"Ashe_Wave", "SVFI_RightHandHip", "SVFI_BothHandsHip"};
    case CharacterAnimStateId::Pose:
        return {"SVFI_BothHandsHip", "SVFI_RightHandHip", "SVFI_LeftHandHip", "SQ_Idle"};
    default:
        return {"Runway_Idle"};
    }
}

inline const char* characterAnimTimelineName(CharacterAnimTimelinePreset preset)
{
    switch (preset) {
    case CharacterAnimTimelinePreset::Off:             return "off";
    case CharacterAnimTimelinePreset::RunwayShowcase:  return "runway";
    case CharacterAnimTimelinePreset::LocomotionCycle: return "locomotion";
    case CharacterAnimTimelinePreset::EditorialPoses:  return "poses";
    default:                                           return "off";
    }
}

inline const char* characterAnimTimelineDisplayName(CharacterAnimTimelinePreset preset)
{
    switch (preset) {
    case CharacterAnimTimelinePreset::Off:             return "Manual States";
    case CharacterAnimTimelinePreset::RunwayShowcase:  return "Runway Showcase (Idle-Walk-Turn-Pose-Wave)";
    case CharacterAnimTimelinePreset::LocomotionCycle: return "Locomotion Cycle (Idle-Walk-Run-Turn)";
    case CharacterAnimTimelinePreset::EditorialPoses:  return "Editorial Poses (SVFI + Wave)";
    default:                                           return "Manual States";
    }
}

inline std::optional<CharacterAnimTimelinePreset> parseCharacterAnimTimelinePreset(std::string_view text)
{
    std::string k;
    k.reserve(text.size());
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            k.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (k == "off" || k == "none" || k == "manual") { return CharacterAnimTimelinePreset::Off; }
    if (k == "runway" || k == "runwayshowcase" || k == "showcase" || k == "catwalk") {
        return CharacterAnimTimelinePreset::RunwayShowcase;
    }
    if (k == "locomotion" || k == "locomotioncycle" || k == "walk" || k == "move") {
        return CharacterAnimTimelinePreset::LocomotionCycle;
    }
    if (k == "poses" || k == "editorial" || k == "editorialposes" || k == "svfi") {
        return CharacterAnimTimelinePreset::EditorialPoses;
    }
    return std::nullopt;
}

// Build built-in multi-clip choreographed timelines with zero-drift loop yaw closure (sum(yawDelta) == 0 deg).
// facialPresetIndex matches CharacterFacialExpressionPreset: 0=Neutral, 1=SoftSmile, 2=WarmSmile
inline std::vector<CharacterAnimTimelineSegment> buildCharacterAnimTimeline(CharacterAnimTimelinePreset preset)
{
    std::vector<CharacterAnimTimelineSegment> segs;
    if (preset == CharacterAnimTimelinePreset::RunwayShowcase) {
        // Total = 15.50s | Sum(turnYawDeltaDeg) = +65 - 65 = 0.0 deg (exact loop closure!)
        segs.push_back({"Runway Idle",    CharacterAnimStateId::Idle,      "Runway_Idle",       2.20f, 0.40f, 1.00f, true,   0.0f, 1u, true});
        segs.push_back({"Catwalk Walk",   CharacterAnimStateId::Walk,      "Runway_Walk",       3.00f, 0.36f, 1.00f, true,   0.0f, 0u, true});
        segs.push_back({"Turn Left 3/4",  CharacterAnimStateId::TurnLeft,  "Turn_Left90",       1.70f, 0.30f, 1.00f, false, +65.0f, 1u, true});
        segs.push_back({"Hip Pose 3/4",   CharacterAnimStateId::Pose,      "SVFI_BothHandsHip", 2.20f, 0.42f, 1.00f, true,   0.0f, 1u, true});
        segs.push_back({"Turn Right Back",CharacterAnimStateId::TurnRight, "Turn_Right90",      1.90f, 0.32f, 1.00f, false, -65.0f, 1u, true});
        segs.push_back({"Wave Greeting",  CharacterAnimStateId::Wave,      "Ashe_Wave",         2.80f, 0.34f, 1.00f, false,  0.0f, 2u, true});
        segs.push_back({"Idle Finale",    CharacterAnimStateId::Idle,      "Runway_Idle",       1.70f, 0.40f, 1.00f, true,   0.0f, 1u, true});
    } else if (preset == CharacterAnimTimelinePreset::LocomotionCycle) {
        // Total = 13.60s | Sum(turnYawDeltaDeg) = +90 - 90 = 0.0 deg
        segs.push_back({"Mage Idle",      CharacterAnimStateId::Idle,      "Goetia_MageIdle",   1.80f, 0.36f, 1.00f, true,   0.0f, 0u, true});
        segs.push_back({"Feminine Walk",  CharacterAnimStateId::Walk,      "SQ_Walk",           2.60f, 0.34f, 1.00f, true,   0.0f, 0u, true});
        segs.push_back({"Mage Run",       CharacterAnimStateId::Run,       "Goetia_MageRun",    2.00f, 0.26f, 1.00f, true,   0.0f, 0u, true});
        segs.push_back({"Catwalk Slow",   CharacterAnimStateId::Walk,      "Runway_Walk",       2.20f, 0.30f, 1.00f, true,   0.0f, 0u, true});
        segs.push_back({"Turn Left 90",   CharacterAnimStateId::TurnLeft,  "Turn_Left90",       1.65f, 0.28f, 1.00f, false, +90.0f, 0u, true});
        segs.push_back({"Turn Right 90",  CharacterAnimStateId::TurnRight, "Turn_Right90",      1.85f, 0.28f, 1.00f, false, -90.0f, 0u, true});
        segs.push_back({"Settle Idle",    CharacterAnimStateId::Idle,      "Goetia_MageIdle",   1.50f, 0.38f, 1.00f, true,   0.0f, 1u, true});
    } else if (preset == CharacterAnimTimelinePreset::EditorialPoses) {
        // Total = 15.20s | Pure portrait / studio pose choreography
        segs.push_back({"Base Idle",      CharacterAnimStateId::Idle,      "SVFI_BaseIdle",        2.20f, 0.42f, 1.00f, true, 0.0f, 1u, true});
        segs.push_back({"Right Hand Hip", CharacterAnimStateId::Pose,      "SVFI_RightHandHip",    2.60f, 0.44f, 1.00f, true, 0.0f, 1u, true});
        segs.push_back({"Wave Greeting",  CharacterAnimStateId::Wave,      "Ashe_Wave",            2.90f, 0.36f, 1.00f, false,0.0f, 2u, true});
        segs.push_back({"Left Hand Hip",  CharacterAnimStateId::Pose,      "SVFI_LeftHandHip",     2.50f, 0.44f, 1.00f, true, 0.0f, 1u, true});
        segs.push_back({"Hands Behind",   CharacterAnimStateId::Pose,      "SVFI_RightHandBehind", 2.50f, 0.44f, 1.00f, true, 0.0f, 1u, true});
        segs.push_back({"Both Hands Hip", CharacterAnimStateId::Pose,      "SVFI_BothHandsHip",    2.50f, 0.44f, 1.00f, true, 0.0f, 1u, true});
    }
    return segs;
}

} // namespace metallic::render
