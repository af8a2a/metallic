#pragma once

#include "Runtime/Render/Core/CharacterAnimationClip.h"
#include "Runtime/Render/Core/CharacterAnimationStateMachine.h"
#include "Runtime/Render/Core/CharacterFacialPerformance.h"
#include "Runtime/Render/Core/CharacterLearnedMotionMatching.h"
#include "Runtime/Render/Core/CharacterMotionMatching.h"
#include "Runtime/Render/Core/CharacterMotionSynthesis.h"
#include "Runtime/Render/Core/CharacterOzzRuntime.h"
#include "Runtime/Render/Core/CharacterRigLogicEvaluator.h"
#include "Runtime/Render/Core/CharacterSkinningParameters.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/GroomSimulationParameters.h"
#include "Runtime/Render/StreamSkinning.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Scene/scene.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace metallic::scene { class TerrainHeightField; }

namespace metallic::render {

class MeshletStreamRuntime;

enum class CharacterPosePreset : uint8_t {
    BindAPose = 0,
    RelaxedStudio = 1,
    Runway = 2,
    CatwalkWalk = 3,
    AnimationClip = 4,
    AnimationStateMachine = 5,
};

enum class HighHeelPostureMode : uint8_t {
    Auto = 0,               // Uses manifest highHeelMode ("Flat" or "PrePosedBaked")
    Flat = 1,               // Neutral ankle, zero procedural lift
    PrePosedBaked = 2,      // Arched high-heel mesh baked in rest pose (no extra ankle pitch)
    ProceduralAnklePose = 3,// Live ankle plantarflexion + toe dorsiflexion + COM lift
};

enum class CharacterFacialExpressionPreset : uint8_t {
    Neutral = 0,
    SoftSmile = 1,
    WarmSmile = 2,
    Surprised = 3,
    Pensive = 4,
    Fierce = 5,
    PlayfulWink = 6,
    EyesClosed = 7,
};

enum class CharacterEyeGazeMode : uint8_t {
    Forward = 0,
    LookAtCamera = 1,
    Manual = 2,
};

enum class CharacterRootMotionMode : uint8_t {
    InPlace = 0,          // Classic treadmill behavior at world origin (0, 0)
    FreeLocomotion = 1,   // Unbounded world locomotion from stance-foot velocity extraction + turns
    RunwayCatwalk = 2,    // Automated out-and-back fashion runway with end-mark pose & 180 deg pivot turns
    CircularShowcase = 3, // Continuous closed-loop circular patrol around origin (Walk or Run)
};

enum class CharacterTerrainMode : uint8_t {
    FlatFloor = 0,           // Classic flat studio floor (Y = 0, N = (0,1,0))
    AutoScene = 1,           // Real static walkable scene meshes + TerrainHeightField fallback
    RunwayRampAndStairs = 2, // Exact analytical Runway Ramp (+14.04 deg) & 5-Step Stairs stage profile
    GentleHillSlope = 3,     // Smooth analytical rolling terrain (multi-axis pitch + lateral camber)
};

enum class CharacterHandGripPose : uint8_t {
    OpenRelaxed = 0,
    HandrailGlide = 1,
    CylinderGrip = 2,
    PinchHold = 3,
    PointReach = 4,
};

enum class CharacterHandheldPropPreset : uint8_t {
    None = 0,
    BrassLanternRight = 1,      // Filigree brass emissive lantern in Right Hand + 2-DOF gravity pendulum
    BrassLanternLeft = 2,       // Filigree brass emissive lantern in Left Hand + 2-DOF gravity pendulum
    CeremonialStaffRight = 3,   // Carved ebony/gold staff in Right Hand (single-hand stride carry)
    CeremonialStaffTwoHand = 4, // Staff in Right Hand + Left Arm secondary-grip ozz::IKTwoBoneJob
};

// M5.5B World Prop Pickup / Carry / Place & Hand-to-Hand Transfer State Machine
enum class CharacterPropInteractMode : uint8_t {
    Off = 0,             // Classic M5.4C direct attach / detach
    DeliverAtoB = 1,     // Pick Lantern from Plaza Pedestal A -> Auto Hand-Transfer + Ramp Handrail -> Place on Front Deck Pedestal B
    DeliverBtoC = 2,     // Pick Lantern from Front Deck B -> Descend Ramp + Climb 5-Step Stairs -> Place on Rear Deck Pedestal C
    RoundTripPatrol = 3, // Continuous autonomous patrol A -> B -> C -> A across ramp & stairs
    PickupAndCarry = 4,  // Approach source pedestal, pick up lantern, and hold/carry interactively
    TransferDemo = 5,    // Smooth two-hand chest-level Right <-> Left prop transfer loop
};

enum class CharacterPropInteractPhase : uint8_t {
    Idle = 0,
    ApproachSource = 1,
    AlignToSource = 2,
    ReachToSource = 3,
    GraspClose = 4,
    LiftFromSource = 5,
    CarryTransport = 6,
    HandTransfer = 7,
    ApproachDest = 8,
    AlignToDest = 9,
    ReachToDest = 10,
    ReleaseAtDest = 11,
    RetractComplete = 12,
};

inline const char* characterPropInteractPhaseLabel(CharacterPropInteractPhase phase)
{
    switch (phase) {
    case CharacterPropInteractPhase::Idle:            return "Idle (Prop On Pedestal)";
    case CharacterPropInteractPhase::ApproachSource:  return "Approach Source Pedestal";
    case CharacterPropInteractPhase::AlignToSource:   return "Align To Source";
    case CharacterPropInteractPhase::ReachToSource:   return "Reach & Lean To Bail";
    case CharacterPropInteractPhase::GraspClose:      return "15-Bone Grasp Close";
    case CharacterPropInteractPhase::LiftFromSource:  return "Zero-Snap Lift";
    case CharacterPropInteractPhase::CarryTransport:  return "Carry Across Stage";
    case CharacterPropInteractPhase::HandTransfer:    return "Hand-to-Hand Transfer";
    case CharacterPropInteractPhase::ApproachDest:    return "Approach Dest Pedestal";
    case CharacterPropInteractPhase::AlignToDest:     return "Align To Destination";
    case CharacterPropInteractPhase::ReachToDest:     return "Lower & Damp Pendulum";
    case CharacterPropInteractPhase::ReleaseAtDest:   return "Zero-Snap Release";
    case CharacterPropInteractPhase::RetractComplete: return "Retract & Settle";
    }
    return "Idle";
}

struct CharacterMorphSliderDesc {
    uint32_t index = 0;
    std::string name;
    std::string group;
    float minValue = -1.0f;
    float maxValue = 1.5f;
};

struct CharacterRigStatus {
    bool loaded = false;
    std::string rigName;
    uint32_t xpmsseBoneCount = 0;
    uint32_t customBoneCount = 0;
    uint32_t matchedMeshCount = 0;
    uint32_t skinnedVertexCount = 0;
    uint32_t morphEntryCount = 0;
    uint32_t smpChainCount = 0;
    uint32_t smpChainBoneCount = 0;
    uint32_t smpLeafBoneCount = 0;
    uint32_t smpLateralLinkCount = 0;
    uint32_t smpBodyColliderCount = 0;
    uint32_t softBodyBreastBoneCount = 0;
    uint32_t softBodyGluteBoneCount = 0;
    uint32_t softBodyBellyBoneCount = 0;
    uint32_t facialSliderCount = 0;
    bool hasEyeRig = false;
    HighHeelPostureMode manifestHighHeelMode = HighHeelPostureMode::Flat;
    float manifestHighHeelLiftMeters = 0.0f;
    float effectiveProceduralLiftMeters = 0.0f;
    // M4.1 Skyrim SE .hkx -> .mcanim.bin Playback Status
    bool hasLoadedClip = false;
    std::string loadedClipName;
    std::string loadedClipLabel;
    float loadedClipDurationSeconds = 0.0f;
    float loadedClipTimeSeconds = 0.0f;
    uint32_t loadedClipMatchedTrackCount = 0u;
    bool crossFadeActive = false;
    // M4.2 OpenRigLogic DNA Evaluator Status
    bool hasRigLogicDna = false;
    bool rigLogicActive = false;
    std::string rigLogicDnaName;
    uint16_t rigLogicGuiControlCount = 0u;
    uint16_t rigLogicRawControlCount = 0u;
    uint16_t rigLogicPsdCount = 0u;
    uint16_t rigLogicJointCount = 0u;
    uint16_t rigLogicBlendShapeCount = 0u;
    uint16_t rigLogicAnimatedMapCount = 0u;
    uint32_t rigLogicPsdCorrectiveRuleCount = 0u;
    float rigLogicEvalMicroseconds = 0.0f;
    // M4.4 Live RaceMenu Head+Neck+Eye Gaze & Micro-Breath Lip Telemetry
    float liveHeadGazeYawDeg = 0.0f;
    float liveHeadGazePitchDeg = 0.0f;
    float liveHeadGazeRollDeg = 0.0f;
    float liveEyeYawDeg = 0.0f;
    float liveEyePitchDeg = 0.0f;
    float liveBreathLipParting = 0.0f;
    // M4.5A Live Periocular & Cheek Blush Telemetry
    float liveEyeLidShadow = 0.0f;
    float liveCheekBlush = 0.0f;
    // M4.5B Multi-HKX Animation State Machine & Timeline Choreography Telemetry
    bool animStateMachineActive = false;
    CharacterAnimStateId animCurrentState = CharacterAnimStateId::Idle;
    CharacterAnimStateId animOutgoingState = CharacterAnimStateId::Idle;
    std::string animCurrentClipLabel;
    std::string animOutgoingClipLabel;
    bool animTransitionBlending = false;
    float animTransitionAlpha = 1.0f;
    float animHeadingYawDeg = 0.0f;
    CharacterAnimTimelinePreset animTimelinePreset = CharacterAnimTimelinePreset::Off;
    std::string animTimelineSegmentLabel;
    uint32_t animTimelineSegmentIndex = 0u;
    uint32_t animTimelineSegmentCount = 0u;
    float animTimelineTimeSeconds = 0.0f;
    float animTimelineDurationSeconds = 0.0f;
    uint32_t animCachedClipCount = 0u;
    float lastMaxBoneStepDeg = 0.0f;
    float lastMinFootY = 0.0f;
    // M4.5C Parallel Facial Performance & Co-Articulated Soft-Speech Viseme Telemetry
    bool facialPerformanceActive = false;
    CharacterFacialPerformancePreset facialPerformancePreset = CharacterFacialPerformancePreset::Off;
    std::string facialPerformanceCueLabel;
    std::string facialPerformanceActiveViseme;
    uint32_t facialPerformanceCueIndex = 0u;
    uint32_t facialPerformanceCueCount = 0u;
    float facialPerformanceTimeSeconds = 0.0f;
    float facialPerformanceDurationSeconds = 0.0f;
    float facialPerformanceSpeechEnvelope = 0.0f;
    // M5.1 ozz-animation SIMD Runtime Telemetry
    bool ozzCompiledIn = false;
    bool ozzActive = false;
    uint32_t ozzJointCount = 0u;
    uint32_t ozzSoaJointCount = 0u;
    uint32_t ozzCachedClipCount = 0u;
    uint32_t ozzDiskCacheHitCount = 0u;
    uint32_t ozzBakedClipCount = 0u;
    uint32_t ozzNativeOzzClipCount = 0u;
    uint64_t ozzTotalSourceBytes = 0u;
    uint64_t ozzTotalCompressedBytes = 0u;
    float lastAnimEvalMicroseconds = 0.0f;
    float lastOzzEvalMicroseconds = 0.0f;
    float lastLegacyEvalMicroseconds = 0.0f;
    // M5.2 ozz Partial-Body Masks, Additive Layers & Industrial IK Telemetry
    uint32_t ozzAdditiveClipCount = 0u;
    bool ozzPartialLayerActive = false;
    CharacterOzzPartialMask ozzPartialMask = CharacterOzzPartialMask::Off;
    std::string ozzPartialClipLabel;
    uint32_t ozzPartialMaskedJointCount = 0u;
    bool ozzAdditiveLayerActive = false;
    std::string ozzAdditiveClipLabel;
    bool ozzTwoBoneIkActive = false;
    bool ozzLeftLegIkReached = true;
    bool ozzRightLegIkReached = true;
    bool ozzAimIkActive = false;
    bool ozzAimIkReached = true;
    // M5.3 ozz Foot-Locking (Anti-Slide), Pelvis Drop Compensation & Ankle Floor Alignment Telemetry
    bool ozzFootLockActive = false;
    float ozzLeftFootLockWeight = 0.0f;
    float ozzRightFootLockWeight = 0.0f;
    float ozzLeftFootGroundWeight = 0.0f;
    float ozzRightFootGroundWeight = 0.0f;
    float ozzPelvisDropMeters = 0.0f;
    float ozzLeftFootSlideMm = 0.0f;
    float ozzRightFootSlideMm = 0.0f;
    float ozzMinToeY = 0.0f;
    // M5.4A World Root Motion, Stride Velocity Extraction & Path Choreography Telemetry
    bool rootMotionActive = false;
    CharacterRootMotionMode rootMotionMode = CharacterRootMotionMode::InPlace;
    float3 rootWorldPosition{0.0f, 0.0f, 0.0f};
    float3 rootWorldVelocity{0.0f, 0.0f, 0.0f};
    float rootWorldSpeedMps = 0.0f;
    float rootWorldHeadingYawDeg = 0.0f;
    float rootTotalDistanceMeters = 0.0f;
    std::string rootPathPhaseLabel;
    float lastSmpHemTrailMm = 0.0f;
    float lastSoftBodyDispMm = 0.0f;
    // M5.4B Slope / Stairs Terrain Adaptation Telemetry
    bool terrainAdaptationActive = false;
    CharacterTerrainMode terrainMode = CharacterTerrainMode::AutoScene;
    uint32_t terrainWalkableTriCount = 0u;
    float terrainRootGroundY = 0.0f;
    float terrainLeftFootGroundY = 0.0f;
    float terrainRightFootGroundY = 0.0f;
    float terrainLeftSlopePitchDeg = 0.0f;
    float terrainRightSlopePitchDeg = 0.0f;
    float terrainLeftSlopeRollDeg = 0.0f;
    float terrainRightSlopeRollDeg = 0.0f;
    float terrainMaxFootHeightErrMm = 0.0f;
    // M5.4C Dual-Arm IK, Handrail Contact & Zero-Lag Handheld Prop Telemetry
    bool handIkActive = false;
    bool handrailDetected = false;
    bool handrailContactActive = false;
    int32_t handrailActiveSide = -1; // -1=none, 0=Left, 1=Right
    float leftArmIkWeight = 0.0f;
    float rightArmIkWeight = 0.0f;
    bool leftArmIkReached = true;
    bool rightArmIkReached = true;
    float leftHandTargetErrMm = 0.0f;
    float rightHandTargetErrMm = 0.0f;
    float leftForearmTwistDeg = 0.0f;
    float rightForearmTwistDeg = 0.0f;
    CharacterHandheldPropPreset activeHandheldProp = CharacterHandheldPropPreset::None;
    bool propAttachedActive = false;
    bool hasLanternProp = false;
    bool hasStaffProp = false;
    float propPendulumSwingDeg = 0.0f;
    float propSecondaryGripErrMm = 0.0f;
    // M5.5A Full-Body Inertial COM Posture, Stride/Orientation Warping & Auto Turn-in-Place Telemetry
    bool inertialPostureActive = false;
    float inertialLeanPitchDeg = 0.0f;       // Live spine forward (+)/backward (-) pitch lean (deg)
    float inertialBankRollDeg = 0.0f;        // Live centripetal / counter-load roll bank (deg; - = lean left, + = lean right)
    float inertialAccelFwdMps2 = 0.0f;       // Filtered longitudinal acceleration (m/s^2)
    float inertialCentripetalLatMps2 = 0.0f; // Filtered lateral centripetal acceleration v*omega (m/s^2)
    float inertialSlopePitchDeg = 0.0f;      // Sampled terrain uphill (+)/downhill (-) slope angle (deg)
    float inertialComShiftMm = 0.0f;         // Live horizontal COM shift magnitude (mm)
    bool strideWarpingActive = false;
    float strideWarpEffectiveScale = 1.0f;   // Active swing-foot stride length multiplier [0.45..1.55]
    bool orientationWarpingActive = false;
    float orientationWarpYawDeg = 0.0f;      // Active upper-torso turn-lead / orientation warp yaw (deg)
    bool turnInPlaceActive = false;
    float turnInPlaceYawErrDeg = 0.0f;       // Camera vs character heading yaw delta (deg)
    uint32_t turnInPlaceTriggerCount = 0u;   // Cumulative auto Turn-in-Place pivot step count
    // M5.5B World Prop Pickup / Carry / Place & Hand-to-Hand Transfer Telemetry
    bool propInteractActive = false;
    CharacterPropInteractMode propInteractMode = CharacterPropInteractMode::Off;
    CharacterPropInteractPhase propInteractPhase = CharacterPropInteractPhase::Idle;
    std::string propInteractPhaseLabel;
    bool propPedestalsDetected = false;
    int32_t propRestingPedestal = 0;         // 0=A(Plaza), 1=B(FrontDeck), 2=C(RearDeck), -1=InHand
    int32_t propSourcePedestal = 0;
    int32_t propDestPedestal = 1;
    int32_t propCarryHandSide = -1;          // -1=none, 0=Left, 1=Right
    float3 propLiveWorldPos{0.0f, 0.0f, 0.0f};
    float propLastHandoffJumpMm = 0.0f;      // Peak world-space position jump at exact World<->Hand / Hand<->Hand frame
    float propLastPlaceErrorMm = 0.0f;       // Resting base-to-pedestal seating error (mm)
    uint32_t propInteractDeliveryCount = 0u;
    uint32_t propInteractTransferCount = 0u;
    // M6.1 Implementation-Agnostic Motion Synthesis, SoA Dead Blending & Spring Simulation Bone Telemetry
    bool deadBlendingActive = false;
    float deadBlendMaxResidualDeg = 0.0f;
    uint32_t deadBlendCutCount = 0u;
    float deadBlendEvalUs = 0.0f;
    bool motionControlActive = false;
    CharacterMotionControlMode motionControlMode = CharacterMotionControlMode::Off;
    CharacterMotionGait motionControlGait = CharacterMotionGait::Idle;
    CharacterMotionBackendKind motionBackendKind = CharacterMotionBackendKind::StateMachineAdapter;
    std::string motionSynthesisBackendName;
    float3 simBoneWorldPos{0.0f, 0.0f, 0.0f};
    float3 simBoneWorldVel{0.0f, 0.0f, 0.0f};
    float simBoneHeadingYawDeg = 0.0f;
    float simToRootLagMm = 0.0f;
    std::array<float3, kMotionTrajectoryHorizonCount> predictedTrajectoryWorldPos{};
    std::array<float, kMotionTrajectoryHorizonCount> predictedTrajectoryYawDeg{};
    float motionSynthesisCost = 0.0f;
    float motionSynthesisEvalUs = 0.0f;
    bool motionControlGamepadConnected = false;
    // M6.2 Classic Motion Matching Database & SIMD AABB Telemetry
    bool motionDbLoaded = false;
    uint32_t motionDbClipCount = 0u;
    uint32_t motionDbFrameCount = 0u;
    uint32_t motionDbSearchableFrames = 0u;
    std::string motionMatchedClipName;
    float motionMatchedClipTimeSec = 0.0f;
    float motionLastSearchUs = 0.0f;
    float motionLastPrunedPct = 0.0f;
    uint32_t motionClipSwitchCount = 0u;
    uint32_t motionSearchCount = 0u;
    // M6.3 Neural Learned Motion Matching (SimdMlpRuntime AVX2/FMA) Telemetry
    bool lmmModelLoaded = false;
    std::string lmmRuntimeName;
    uint32_t lmmTotalWeightBytes = 0u;
    uint32_t lmmTrainingFrames = 0u;
    float lmmTrainedRotErrDeg = 0.0f;
    float lmmTrainedFootErrMm = 0.0f;
    float lmmLastDecompUs = 0.0f;
    float lmmLastStepperUs = 0.0f;
    float lmmLastProjectorUs = 0.0f;
    uint32_t lmmProjectionCount = 0u;
    uint32_t lmmDeadBlendCutCount = 0u;
    std::array<float, kLmmStyleDim> lmmActiveStyleWeights = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
};

struct CharacterEyeAutoFocusResult {
    float3 anchorWorldPos{0.0f, 0.0f, 0.0f};      // Portrait Eye-AF target (near-eye cornea lock)
    float3 leftCorneaWorldPos{0.0f, 0.0f, 0.0f};  // Character's left eye cornea (+X side) in world space
    float3 rightCorneaWorldPos{0.0f, 0.0f, 0.0f}; // Character's right eye cornea (-X side) in world space
    bool hasExactEyeRig = false;
};

struct CharacterRigRuntimeControls {
    bool enabled = true;
    CharacterPosePreset posePreset = CharacterPosePreset::RelaxedStudio;
    HighHeelPostureMode highHeelMode = HighHeelPostureMode::Auto;
    float proceduralHeelHeightMeters = 0.0f; // Used when highHeelMode == ProceduralAnklePose [0..0.12]
    bool breathingEnabled = true;
    float breathingRateHz = 0.25f;
    float breathingAmplitude = 1.0f;
    // M2.4 Natural Idle Micro-Motion & Optional Slow Catwalk Walk Cycle
    bool idleMicroMotionEnabled = true;
    float idleMicroMotionScale = 1.0f;   // Weight-shift sway & subtle head/gaze drift [0..2.0]
    float walkCadenceHz = 0.78f;         // Full stride cycle frequency for CatwalkWalk [0.35..1.40]
    float walkStrideScale = 1.0f;        // Stride length & arm swing scale [0.4..1.4]
    // M2.4 CBBE 3BA Controlled Damped Inertial Soft-Body Springs (Breasts / Glutes / Belly)
    bool softBodyEnabled = true;
    float softBodyAmplitude = 1.0f;      // Overall inertial response scale [0..2.0]
    float softBodyStiffness = 1.0f;      // Restoring stiffness multiplier [0.35..2.5]
    float softBodyDamping = 1.0f;        // Damping ratio multiplier [0.35..2.0]
    bool useDualQuaternionSkinning = true;
    // Pipeline-native Nanite/Stream skinning: keeps MeshletStreamRuntime::pageBuffer_
    // 100% immutable (rest-pose read-only) and evaluates skinning on the fly in
    // VisibilityBuffer raster, VSM shadows, and Deferred shading. Automatically
    // falls back to legacy in-place page overwrite when GPU sparse morphs are active.
    bool usePipelineNativeSkinning = false;
    bool legIkEnabled = true;
    // M2.3 Custom Outfit SMP Secondary Dynamics & Anatomical Body Collision
    bool smpPhysicsEnabled = true;
    bool smpBodyCollisionEnabled = true;
    bool smpLeafFlutterEnabled = true;
    float smpStiffness = 0.65f;       // Restoring spring stiffness scale [0.05..3.0]
    float smpDamping = 4.5f;          // Exponential velocity damping [0.5..15.0]
    float smpGravityScale = 1.0f;     // Dynamic gravity droop scale [0.0..2.5]
    float smpWindStrength = 0.65f;    // Aerodynamic wind strength (m/s) [0.0..10.0]
    float smpWindAzimuthDeg = 35.0f;  // XZ wind direction in degrees (0=+X, 90=+Z)
    float smpWindTurbulence = 0.45f;  // Multi-octave traveling gust turbulence [0.0..1.5]
    uint32_t smpPrewarmFrames = 0u;   // Optional initial settle steps for deterministic captures
    // M3.1 Facial Vitality: Procedural Blink, Eye Look-At / Micro-Saccades & Facial Expressions
    bool facialAnimationEnabled = true;
    bool autoBlinkEnabled = true;
    float blinkIntervalSeconds = 3.8f;    // Mean interval between natural blinks [1.5..8.0]
    float blinkClosurePeak = 0.90f;       // Exact upper-to-lower lid closure weight [0.5..1.05]
    float manualBlinkOverride = 0.0f;     // >0 forces deterministic blink fraction [0..1]
    CharacterEyeGazeMode eyeGazeMode = CharacterEyeGazeMode::LookAtCamera;
    bool eyeMicroSaccadesEnabled = true;
    float eyeSaccadeAmplitudeDeg = 2.0f;  // Natural fixation micro-saccade excursion [0..6.0]
    float eyeManualYawDeg = 0.0f;         // + = character left / viewer right [-24..24]
    float eyeManualPitchDeg = 0.0f;       // + = look up [-15..15]
    float eyelidGazeFollowStrength = 0.85f; // Coupled LookUp / LookDown + upper-lid drape tracking [0..1.5]
    // M4.4 RaceMenu Head+Neck+Eye Gaze Tracking, Asymmetric Lid Coupling & Micro-Breath Lip Parting
    bool headGazeFollowEnabled = true;          // Coordinated Spine2 + Neck + Head + Eye camera tracking
    float headGazeFollowWeight = 0.72f;         // Head/neck participation ratio [0..1.2]
    float headGazeMaxYawDeg = 36.0f;            // Max combined neck+head yaw [0..55]
    float headGazeMaxPitchDeg = 20.0f;          // Max combined neck+head pitch [0..35]
    float headGazeSmoothingSec = 0.22f;         // Exponential head/neck smoothing tau in seconds [0..0.8]
    float eyelidYawCouplingStrength = 0.65f;    // Asymmetric horizontal saccade lid/canthus coupling [0..1.5]
    float gazeBrowLiftStrength = 0.55f;         // Upward gaze frontalis brow lift assist [0..1.5]
    bool breathLipPartingEnabled = true;        // Subtle inhale/exhale micro lip parting synced to breathing phase
    float breathLipPartingAmplitude = 1.0f;     // Micro-breath lip parting amplitude [0..2.0]
    CharacterFacialExpressionPreset initialFacialPreset = CharacterFacialExpressionPreset::Neutral;
    // M4.1 Skyrim SE .hkx (.mcanim.bin) Skeletal Animation Playback & Cross-Fade
    std::string animationClipPath;           // Optional clip path or name loaded on rig init
    bool clipPlaying = true;
    bool clipLoop = true;
    float clipPlaybackSpeed = 1.0f;          // Playback rate multiplier [0.1..2.5]
    float clipCrossFadeDurationSec = 0.28f;  // Smooth TRS blend window on pose/clip switches [0..1.5]
    bool clipAdditiveBreathing = true;       // Subtle additive breathing on top of .hkx clips
    bool clipFloorContactIk = true;          // Prevent animated feet from penetrating floor plane
    // M4.5B Multi-HKX Animation State Machine & Timeline Choreography
    CharacterAnimStateId animTargetState = CharacterAnimStateId::Idle;
    CharacterAnimTimelinePreset animTimelinePreset = CharacterAnimTimelinePreset::Off;
    bool animTimelineLoop = true;
    bool animApplyTurnRootYaw = true;        // Sweep root heading smoothly during Turn states
    bool animTimelineSyncExpressions = true; // Sync facial expression presets with timeline cues
    float animStateBlendScale = 1.0f;        // Multiplier for transition cross-fade durations [0.25..2.5]
    // M5.1 ozz-animation SIMD Sampling, Blending & Local-to-Model Backend
    bool ozzAnimationEnabled = true;         // Use ozz-animation SIMD backend when available (toggle for A/B validation)
    // M5.2 ozz Partial-Body Masked Overlay, Additive Layer & Industrial IK (IKTwoBoneJob + IKAimJob)
    CharacterOzzPartialMask ozzPartialMask = CharacterOzzPartialMask::Off; // UpperBody / RightArmWave / LeftArmOnly
    std::string ozzPartialClipName = "Ashe_Wave"; // Clip layered onto masked upper-body / arm joints
    float ozzPartialWeight = 1.0f;           // Partial overlay blend weight [0..1]
    float ozzPartialPlaybackSpeed = 1.0f;    // Overlay clip playback speed [0.25..2.5]
    bool ozzPartialLoop = true;              // Loop overlay clip continuously over locomotion
    bool ozzAdditiveLayerEnabled = false;    // Enable true delta AdditiveAnimationBuilder layer in BlendingJob::additive_layers
    std::string ozzAdditiveClipName = "Goetia_MageIdle"; // Clip baked into delta additive .additive.ozz
    float ozzAdditiveWeight = 0.60f;         // Additive layer intensity [0..1]
    CharacterOzzPartialMask ozzAdditiveMask = CharacterOzzPartialMask::UpperBody; // Per-joint mask for additive layer (Off=Full)
    float ozzAdditivePlaybackSpeed = 1.0f;   // Additive layer playback speed [0.25..2.5]
    bool ozzTwoBoneIkEnabled = true;         // Upgrade Stage 4 Leg IK to ozz::animation::IKTwoBoneJob with knee softening
    float ozzLegIkSoften = 0.97f;            // IKTwoBoneJob soften ratio [0.85..1.0] (prevents straight-knee snap/pop)
    bool ozzAimIkEnabled = true;             // Upgrade Stage 4.1 Spine2->Neck->Head gaze to child-to-parent ozz::animation::IKAimJob
    // M5.3 ozz Foot-Locking (Anti-Slide), Pelvis Drop Compensation & Ankle Floor Alignment
    bool ozzFootLockEnabled = true;          // Hysteresis XZ foot-lock (turns/blends/stance) + stance vertical floor-lock
    float ozzFootLockWeight = 1.0f;          // Foot-lock blend authority [0..1]
    float ozzFootLockEngageHeightM = 0.028f; // Sole clearance below which foot-lock engages [0.005..0.08]
    float ozzFootLockReleaseHeightM = 0.055f;// Sole clearance above which foot-lock releases (hysteresis) [0.015..0.14]
    float ozzFootLockEngageSpeedMps = 0.55f; // Max XZ speed (m/s) for stationary/pivot XZ lock engage [0.10..1.50]
    bool ozzFootAnkleAlignEnabled = true;    // Level sole roll & clamp heel/toe pitch against floor plane (Y = 0)
    float ozzFootAnkleAlignStrength = 0.88f; // Ankle floor leveling & toe hinge protection blend [0..1]
    float ozzFootPelvisDropMaxM = 0.035f;    // Max vertical COM compensation to keep grounded knees naturally bent [0..0.08]
    // M5.4A World Root Motion, Stride Velocity Extraction & Path Choreography
    CharacterRootMotionMode rootMotionMode = CharacterRootMotionMode::InPlace;
    float rootMotionSpeedScale = 1.0f;       // Stride-extracted forward speed multiplier [0.25..2.0]
    float rootMotionRunwayLengthM = 3.2f;    // Out-and-back runway span [-L/2..+L/2] along Z [1.5..8.0 m]
    float rootMotionCircleRadiusM = 1.35f;   // Circular showcase patrol radius around origin [0.75..3.5 m]
    bool rootMotionCircleClockwise = false;  // Circular orbit direction (false = CCW, true = CW)
    float rootMotionTurnHoldSec = 2.0f;      // Editorial pose/wave hold duration at runway front mark [0.5..5.0 s]
    // M5.4B Slope / Stairs Terrain Adaptation, Pelvis Drop & 3D Ankle Surface-Normal Alignment
    bool terrainAdaptationEnabled = true;    // Adapt feet, pelvis & root height to slopes/stairs
    CharacterTerrainMode terrainMode = CharacterTerrainMode::AutoScene;
    float terrainNormalAlignStrength = 0.92f;// 3D ankle pitch + roll terrain normal alignment strength [0..1]
    float terrainMaxSlopeDeg = 32.0f;        // Max walkable slope angle clamp for ankle alignment [10..45 deg]
    float terrainMaxPelvisDropM = 0.16f;     // Adaptive pelvis vertical drop budget on slopes & stairs [0.03..0.24 m]
    // M5.4C Dual-Arm ozz::IKTwoBoneJob, Handrail Sliding Contact IK, 15-Bone Grips & Handheld Props
    bool handIkEnabled = true;               // Master enable for Stage 4.15 arm IK, handrail contact & prop sockets
    float armIkSoften = 0.96f;               // ozz::IKTwoBoneJob elbow soft-limit [0.85..1.0] (anti-pop)
    float armClavicleLeadWeight = 0.22f;     // Clavicle shoulder lead ratio [0..0.45] for extended reach
    float forearmTwistDistribution = 0.90f;  // ForearmTwist1 (33%) + ForearmTwist2 (66%) wrist roll sharing [0..1]
    bool handrailContactEnabled = true;      // Auto-proximity sliding palm & fingers along stage brass handrail
    float handrailContactWeight = 1.0f;      // Handrail sliding IK blend authority [0..1]
    bool worldReachEnabled = false;          // Interactive world-space 3D reach target IK
    bool worldReachRightHand = true;         // true = Right Arm reaches target, false = Left Arm
    float3 worldReachTargetPos{-0.34f, 1.24f, 0.36f}; // World-space reach target (meters)
    float worldReachWeight = 1.0f;           // World reach IK blend weight [0..1]
    bool worldReachGazeGlance = true;        // Subtle gaze glance bias toward active world reach target
    CharacterHandheldPropPreset handheldPropPreset = CharacterHandheldPropPreset::None;
    bool propPendulumEnabled = true;         // 2-DOF damped gravity pendulum for hanging brass lantern
    float propPendulumAmplitude = 1.0f;      // Pendulum inertial swing sensitivity [0..2.0]
    bool propTwoHandedIkEnabled = true;      // Enable secondary arm ozz::IKTwoBoneJob on two-handed staff
    // M5.5A Full-Body Inertial COM Posture, Stride/Orientation Warping & Auto Turn-in-Place
    bool inertialPostureEnabled = true;      // Master enable for inertial accel/banking/slope/prop spine & COM feedback
    float inertialPostureStrength = 1.0f;    // Global inertial lean & COM response gain [0..2.0]
    float inertialMaxPitchDeg = 16.0f;       // Max anatomical forward/backward spine pitch lean [4..24 deg]
    float inertialMaxBankDeg = 18.0f;        // Max anatomical centripetal curve bank angle [4..28 deg]
    float inertialSlopeLeanGain = 0.52f;     // Uphill forward / downhill backward torso slope lean ratio [0..1.0]
    float inertialPropCounterGain = 1.0f;    // Weighted spine counter-balance when carrying lantern or staff [0..2.0]
    bool strideWarpingEnabled = true;        // Dynamic swing-foot stride length warping matched to speedScale
    float strideWarpStrength = 1.0f;         // Stride warping authority [0..1.0]
    bool orientationWarpingEnabled = true;   // Pelvis/Spine curved-path orientation warping & turn-lead S-twist
    float orientationWarpMaxDeg = 22.0f;     // Max orientation warp lead yaw angle [0..35 deg]
    bool turnInPlaceEnabled = true;          // Auto Turn-in-Place locked-foot pivot when camera orbits behind Idle
    float turnInPlaceTriggerDeg = 62.0f;     // Horizontal camera yaw threshold to trigger pivot step [35..110 deg]
    float turnInPlaceDwellSec = 0.28f;       // Dwell hold before stepping so fleeting camera swings stay calm [0.05..1.5 s]
    // M5.5B World Prop Pickup / Carry / Place & Hand-to-Hand Transfer State Machine
    CharacterPropInteractMode propInteractMode = CharacterPropInteractMode::Off;
    uint8_t propInteractSourcePedestal = 0u; // 0=Pedestal A (Plaza), 1=Pedestal B (Front Deck), 2=Pedestal C (Rear Deck)
    uint8_t propInteractDestPedestal = 1u;
    bool propInteractAutoHandTransfer = true; // Auto-transfer lantern away from handrail-facing side so free hand glides on rail
    bool propInteractPreferredHandRight = true; // Preferred pickup hand (true=Right, false=Left)
    float propInteractSpeedScale = 1.0f;     // Reach / Grasp / Transfer / Place choreography tempo [0.5..2.0]
    float propInteractSpineBendDeg = 11.0f;  // Natural spine forward reach lean over pedestal [0..20 deg]
    bool propInteractGazeLock = true;        // Glance eyes & head naturally toward lantern/pedestal during reach, transfer & place
    // M6.1 Implementation-Agnostic Motion Synthesis, SoA Dead Blending & Interactive Third-Person Controller
    bool deadBlendingEnabled = true;         // Per-joint Orangeduck exponential velocity-extrapolation Dead Blending on cuts
    float deadBlendHalflifeSec = 0.11f;      // Velocity decay half-life [0.03..0.30 s]
    float deadBlendDurationSec = 0.26f;      // Smooth C2 blend window on pose cuts [0.08..0.55 s]
    CharacterMotionControlMode motionControlMode = CharacterMotionControlMode::Off;
    CharacterMotionBackendKind motionBackendKind = CharacterMotionBackendKind::StateMachineAdapter;
    float motionControlWalkSpeedMps = 1.15f;   // Target walk speed [0.5..2.0 m/s]
    float motionControlRunSpeedMps = 2.65f;    // Target run speed [1.5..3.8 m/s]
    float motionControlSprintSpeedMps = 3.85f; // Target sprint speed [2.5..5.2 m/s]
    float motionControlPosHalflifeSec = 0.22f; // Critically-damped spring velocity response halflife [0.06..0.55 s]
    float motionControlRotHalflifeSec = 0.16f; // Critically-damped spring facing response halflife [0.05..0.45 s]
    float motionControlRootClampM = 0.14f;     // Soft radial clamp between character root and simulation bone [0.04..0.35 m]
    bool motionControlStageBoundsClamp = true; // Keep interactive character inside stage bounds & clear of pedestals
    bool motionControlDebugTrajectory = true;  // Draw 3D Simulation Bone & +0.2/0.4/0.6s predicted trajectory in Viewport
    // M6.2 Classic Motion Matching (SIMD 2-Level AABB Search & Multi-Style Preference)
    CharacterMotionStyle motionMatchingStyle = CharacterMotionStyle::Runway;
    float motionMatchingTrajectoryWeight = 1.35f;   // Weight on +0.2/0.4/0.6s future trajectory pos & facing [0.2..3.5]
    float motionMatchingPoseWeight = 1.00f;         // Weight on feet pos/vel & hip velocity [0.2..3.5]
    float motionMatchingContinuationBias = 0.32f;   // Proportional + additive hysteresis favoring current clip [0..0.85]
    float motionMatchingSearchIntervalSec = 0.10f;  // Periodic search cadence in seconds [0.016..0.25]
    bool motionMatchingAllowDodge = false;          // Allow agile 8-way step dodges on extreme bursts
    // M6.3 Neural Learned Motion Matching (SimdMlpRuntime AVX2/FMA + Continuous 5-Style Morphing)
    bool lmmStyleMorphEnabled = false;              // True = continuous convex blend across all 5 styles in latent space
    std::array<float, kLmmStyleDim> lmmStyleWeights = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f}; // SQ, Runway, Goetia, Vanargand, Leviathan
    float lmmManifoldAnchorRate = 0.14f;            // Gentle non-cut manifold pull [0.02..0.40]
    // M4.5C Parallel Procedural Facial Performance & Co-Articulated Soft-Speech Visemes
    CharacterFacialPerformancePreset facialPerformancePreset = CharacterFacialPerformancePreset::Off;
    bool facialPerformancePlaying = true;
    bool facialPerformanceLoop = true;
    bool facialPerformanceSyncBodyTimeline = true;  // Lock clock to M4.5B choreography timeline when both active
    bool facialPerformanceSpeechEnabled = true;     // Enable 11-viseme co-articulated soft-speech articulation
    bool facialPerformanceHeadGazeAccents = true;   // Enable subtle conversational head nod/tilt & gaze glance offsets
    float facialPerformanceSpeed = 1.0f;            // Playback rate multiplier [0.25..2.0]
    float facialPerformanceIntensity = 1.0f;        // Emotional expression intensity [0.0..1.5]
    float facialPerformanceSpeechIntensity = 0.85f; // Soft-speech viseme amplitude [0.0..1.5]
    // M4.2 OpenRigLogic DNA Facial/Rig Evaluator
    bool rigLogicEnabled = true;             // Use OpenRigLogic DNA evaluator (PSD + Joint + AnimatedMap) when .dna loaded
    std::string rigLogicDnaPath;             // Optional explicit .dna path (empty = auto-discover sibling <CharName>.dna)
    // M4.3 Dynamic Facial Wrinkle Shading (OpenRigLogic 6-ch AnimatedMaps -> OpenPBR Skin Micro-Normal / Roughness / Cavity AO)
    bool dynamicWrinklesEnabled = true;
    float dynamicWrinkleNormalStrength = 1.0f;    // Crease micro-normal perturbation scale [0..2.5]
    float dynamicWrinkleCavityStrength = 1.0f;    // Crease valley Cavity AO & warm dermal shadow scale [0..2.5]
    float dynamicWrinkleRoughnessStrength = 1.0f; // Crease valley roughening & ridge specular tension scale [0..2.5]
    bool dynamicWrinkleDebugMask = false;         // Diagnostic UV wrinkle-zone heatmap overlay
    // M4.5A Corneal Parallax Optics, Tear-Line Meniscus Wetness & Dynamic Emotional Cheek Blush
    bool eyeOpticsEnabled = true;                 // Snell corneal parallax refraction, iris caustics, limbus & dynamic lid shadow
    float eyeOpticsStrength = 1.0f;               // Corneal parallax & iris caustics intensity [0..2.0]
    bool tearLineWetnessEnabled = true;           // Lower-eyelid waterline meniscus & inner caruncle wet clearcoat sheen
    float tearLineWetnessStrength = 1.0f;         // Tear-line wet specular intensity [0..2.0]
    bool cheekBlushEnabled = true;                // Dynamic emotional zygomatic cheek flush + warm radiance
    float cheekBlushStrength = 1.0f;              // Cheek blush intensity scale [0..2.0]
    float cheekBlushBase = 0.25f;                 // Resting healthy cheek warmth baseline [0..1.0]
    float fixedTimeSeconds = -1.0f;          // >= 0 overrides continuous clock (deterministic captures)
    float fixedStepDeltaSeconds = 0.0f;      // > 0 overrides wall-clock dt when fixedTimeSeconds < 0 (deterministic 60Hz sim)
    std::vector<std::pair<std::string, float>> initialMorphOverrides;
};

class CharacterRigSubsystem final : public IRenderSubsystem {
public:
    static constexpr RenderSubsystemId kSubsystemId = "render.character-rig";

    struct Desc {
        CharacterRigRuntimeControls initialControls{};
    };

    CharacterRigSubsystem() = default;
    ~CharacterRigSubsystem() override = default;

    Result<> initialize(const RenderSubsystemInitContext& context, std::string& log) override;
    void onWorldChanged(RenderWorld* world) override;
    Result<> beginFrame(
        const RenderSubsystemFrameContext& context,
        RenderChangeBits& changes,
        std::string& log) override;
    Result<> recordPreGraph(const RenderSubsystemFrameContext& context, std::string& log) override;
    void shutdown() override;

    CharacterRigRuntimeControls& controls() { return controls_; }
    const CharacterRigRuntimeControls& controls() const { return controls_; }
    void setControls(const CharacterRigRuntimeControls& c) { controls_ = c; poseDirty_ = true; }
    void resetAnimationHistory() {
        resetHistoryNextFrame_ = true;
        animTimeSeconds_ = 0.0f;
        footLockResetPending_ = true;
        rootMotionResetPending_ = true;
        propPendulumInitialized_ = false;
        inertialInitialized_ = false;
        turnInPlaceDwellSec_ = 0.0f;
        turnInPlaceCooldownSec_ = 0.0f;
        turnInPlaceActive_ = false;
        ozzRuntime_.resetDeadBlend();
        simBone_.initialized = false;
        motionControlResetPending_ = true;
        motionPrevPoseFeaturesValid_ = false;
    }
    // M5.4A World Root Motion & Path Choreography API
    void setRootMotionMode(CharacterRootMotionMode mode, bool resetOrigin = false);
    void resetRootMotionPose();
    void setRootWorldPose(float3 worldPos, float headingYawDeg, bool resetVelocity = true);
    float3 liveRootWorldOffset() const { return rootWorldPos_; }
    float3 liveRootWorldVelocity() const { return rootWorldVel_; }
    float liveRootWorldHeadingYawDeg() const { return rootWorldYawDeg_; }
    void advanceDeterministicPose(float dtSeconds);
    // M5.4B Slope / Stairs Terrain Sampling & Adaptation API
    struct TerrainGroundSample {
        float heightY = 0.0f;
        float3 normal{0.0f, 1.0f, 0.0f};
        bool hit = false;
        bool isStairEdge = false;
    };
    TerrainGroundSample sampleTerrainSurface(
        float worldX,
        float worldZ,
        float refY = 0.0f,
        bool ignoreEnableFlag = false) const;
    bool hasActiveTerrainSurface() const;
    uint32_t walkableTerrainTriangleCount() const { return static_cast<uint32_t>(terrainWalkableTris_.size()); }
    void setExternalTerrainHeightField(const scene::TerrainHeightField* heightField) {
        externalTerrainHeightField_ = heightField;
        poseDirty_ = true;
    }

    bool hasActiveRig() const { return rigLoaded_ && controls_.enabled; }
    bool hasActiveRigForScene(const scene::Scene* scene) const;
    bool hasSmpPhysicsBodies() const { return !smpChains_.empty() || !smpLeaves_.empty(); }
    bool hasSoftBodyBones() const { return !softBodyNodes_.empty(); }
    bool hasFacialMorphs() const { return facialSliderCount_ > 0u; }
    bool hasEyeRig() const { return bEyeL_ >= 0 && bEyeR_ >= 0; }
    bool hasRigLogicDna() const { return rigLogicEvaluator_.loaded(); }
    bool isRigLogicActive() const {
        return rigLogicEvaluator_.loaded() && controls_.rigLogicEnabled && controls_.facialAnimationEnabled;
    }
    const CharacterRigLogicEvaluator& rigLogicEvaluator() const { return rigLogicEvaluator_; }
    Result<> loadRigLogicDna(const std::filesystem::path& dnaPath, std::string* outError = nullptr);
    void unloadRigLogicDna();
    std::span<const float> rigLogicGuiControlValues() const { return rigLogicGuiValues_; }
    bool setRigLogicGuiControl(uint16_t guiIndex, float value);
    bool setRigLogicGuiControlByName(std::string_view name, float value);
    void resetRigLogicGuiControls();
    std::map<std::string, float> exportActiveRigLogicGuiControls(float epsilon = 1e-4f) const;
    bool hasLoadedAnimationClip() const {
        return (activeClip_ && activeClip_->valid()) || activeClipOzzId_ != UINT32_MAX;
    }
    const CharacterAnimationClip* activeAnimationClip() const { return activeClip_.get(); }
    bool isOzzAnimationActive() const { return ozzRuntime_.isReady() && controls_.ozzAnimationEnabled; }
    const CharacterOzzRuntime& ozzRuntime() const { return ozzRuntime_; }
    const std::vector<float4x4>& currentWorldMatrices() const { return currentWorldMats_; }
    uint32_t baseXpmsseBoneCount() const { return xpmsseBoneCount_; }
    struct OzzBenchmarkCase {
        std::string label;
        float sampleTimeSec = 0.0f;
        bool dualClipBlending = false;
        float ozzMeanUs = 0.0f;
        float legacyMeanUs = 0.0f;
        float speedupRatio = 1.0f;
        float maxBonePosDiffMm = 0.0f;
        float maxBoneRotDiffDeg = 0.0f;
        std::string worstBoneName;
    };
    std::vector<OzzBenchmarkCase> runOzzVsLegacyBenchmark(uint32_t iterationsPerCase = 400u);
    // M5.3 Batch Offline .ozz / .additive.ozz Pre-Bake & Quantitative Gait-Grounding Regression Audit
    struct OzzBatchBakeClipEntry {
        std::string name;
        std::string label;
        uint64_t sourceBytes = 0u;
        uint64_t baseOzzBytes = 0u;
        uint64_t additiveOzzBytes = 0u;
        bool baseCacheHit = false;
        bool additiveCacheHit = false;
        bool ok = false;
        std::string error;
    };
    struct OzzBatchBakeSummary {
        uint32_t totalClips = 0u;
        uint32_t baseCacheHits = 0u;
        uint32_t baseNewlyBaked = 0u;
        uint32_t additiveCacheHits = 0u;
        uint32_t additiveNewlyBaked = 0u;
        uint32_t failedCount = 0u;
        uint64_t totalSourceBytes = 0u;
        uint64_t totalBaseOzzBytes = 0u;
        uint64_t totalAdditiveOzzBytes = 0u;
        float elapsedMs = 0.0f;
        std::vector<OzzBatchBakeClipEntry> clips;
    };
    OzzBatchBakeSummary prebakeAllDiscoveredOzzClips(bool includeAdditive = true, bool forceRebuild = false);

    struct GaitGroundingFrameSample {
        float timeSec = 0.0f;
        float offMinFootY = 0.0f;
        float onMinFootY = 0.0f;
        float offMinToeY = 0.0f;
        float onMinToeY = 0.0f;
        float offAnklePenMm = 0.0f;
        float onAnklePenMm = 0.0f;
        float offToePenMm = 0.0f;
        float onToePenMm = 0.0f;
        float offPivotSlideMm = 0.0f;
        float onPivotSlideMm = 0.0f;
        float leftLockWeight = 0.0f;
        float rightLockWeight = 0.0f;
        float pelvisDropMm = 0.0f;
    };
    struct GaitGroundingCaseMetrics {
        std::string label;
        uint32_t frameCount = 0u;
        float durationSec = 0.0f;
        float offMaxAnklePenMm = 0.0f;
        float onMaxAnklePenMm = 0.0f;
        float offMaxToePenMm = 0.0f;
        float onMaxToePenMm = 0.0f;
        float offMeanStanceRollDeg = 0.0f;
        float onMeanStanceRollDeg = 0.0f;
        float offTotalPivotSlideMm = 0.0f;
        float onTotalPivotSlideMm = 0.0f;
        float offMaxPivotSlideMps = 0.0f;
        float onMaxPivotSlideMps = 0.0f;
        float onMaxPelvisDropMm = 0.0f;
        float onMeanLockDutyPct = 0.0f;
        float offMeanEvalUs = 0.0f;
        float onMeanEvalUs = 0.0f;
        std::vector<GaitGroundingFrameSample> frames;
    };
    std::vector<GaitGroundingCaseMetrics> runM53GaitGroundingAudit();
    // M5.4A World Root Motion, Walk/Run 100% World XZ Foot-Locking & Path Choreography Audit
    struct RootMotionFrameSample {
        float timeSec = 0.0f;
        float posX = 0.0f;
        float posZ = 0.0f;
        float headingYawDeg = 0.0f;
        float speedMps = 0.0f;
        float offStanceSlipMm = 0.0f;
        float onStanceSlipMm = 0.0f;
        float offToePenMm = 0.0f;
        float onToePenMm = 0.0f;
        float leftLockWeight = 0.0f;
        float rightLockWeight = 0.0f;
        float pelvisDropMm = 0.0f;
        float smpTrailMm = 0.0f;
        float softBodyDispMm = 0.0f;
    };
    struct RootMotionAuditCaseMetrics {
        std::string label;
        CharacterRootMotionMode mode = CharacterRootMotionMode::InPlace;
        uint32_t frameCount = 0u;
        float durationSec = 0.0f;
        float totalDistanceMeters = 0.0f;
        float meanSpeedMps = 0.0f;
        float maxSpeedMps = 0.0f;
        float minPosX = 0.0f;
        float maxPosX = 0.0f;
        float minPosZ = 0.0f;
        float maxPosZ = 0.0f;
        float headingSpanDeg = 0.0f;
        float pathRadialErrorMm = 0.0f;
        float offTotalStanceSlipMm = 0.0f;
        float onTotalStanceSlipMm = 0.0f;
        float offMaxStanceSlipMps = 0.0f;
        float onMaxStanceSlipMps = 0.0f;
        float offMaxToePenMm = 0.0f;
        float onMaxToePenMm = 0.0f;
        float onMaxAnklePenMm = 0.0f;
        float onMaxPelvisDropMm = 0.0f;
        float onMeanLockDutyPct = 0.0f;
        float maxSmpTrailMm = 0.0f;
        float maxSoftBodyDispMm = 0.0f;
        float onMeanEvalUs = 0.0f;
        std::vector<RootMotionFrameSample> frames;
    };
    std::vector<RootMotionAuditCaseMetrics> runM54RootMotionAudit();
    // M5.4B Slope / Stairs Terrain Adaptation, Pelvis Drop & 3D Ankle Normal Alignment Audit
    struct TerrainAdaptationFrameSample {
        float timeSec = 0.0f;
        float posX = 0.0f;
        float posY = 0.0f;
        float posZ = 0.0f;
        float groundRootY = 0.0f;
        float leftFootGroundY = 0.0f;
        float rightFootGroundY = 0.0f;
        float offMaxFootErrMm = 0.0f;
        float onMaxFootErrMm = 0.0f;
        float offMaxToePenMm = 0.0f;
        float onMaxToePenMm = 0.0f;
        float leftSlopePitchDeg = 0.0f;
        float rightSlopePitchDeg = 0.0f;
        float leftSlopeRollDeg = 0.0f;
        float rightSlopeRollDeg = 0.0f;
        float pelvisDropMm = 0.0f;
        float onStanceSlipMm = 0.0f;
    };
    struct TerrainAdaptationAuditCaseMetrics {
        std::string label;
        CharacterTerrainMode terrainMode = CharacterTerrainMode::AutoScene;
        CharacterRootMotionMode rootMotionMode = CharacterRootMotionMode::RunwayCatwalk;
        uint32_t frameCount = 0u;
        float durationSec = 0.0f;
        uint32_t walkableTriCount = 0u;
        float minRootY = 0.0f;
        float maxRootY = 0.0f;
        float maxSlopePitchDeg = 0.0f;
        float maxSlopeRollDeg = 0.0f;
        float offMaxFootErrMm = 0.0f;
        float onMaxFootErrMm = 0.0f;
        float offMeanFootErrMm = 0.0f;
        float onMeanFootErrMm = 0.0f;
        float offMaxToePenMm = 0.0f;
        float onMaxToePenMm = 0.0f;
        float onMaxAnklePenMm = 0.0f;
        float onMaxPelvisDropMm = 0.0f;
        float onTotalStanceSlipMm = 0.0f;
        float onMeanEvalUs = 0.0f;
        std::vector<TerrainAdaptationFrameSample> frames;
    };
    std::vector<TerrainAdaptationAuditCaseMetrics> runM54BTerrainAdaptationAudit();
    // M5.4C Dual-Arm IK, Handrail Sliding Contact, 15-Bone Grip & Zero-Lag Handheld Prop Audit
    struct HandInteractionFrameSample {
        float timeSec = 0.0f;
        float posX = 0.0f;
        float posY = 0.0f;
        float posZ = 0.0f;
        float leftArmW = 0.0f;
        float rightArmW = 0.0f;
        float leftErrMm = 0.0f;
        float rightErrMm = 0.0f;
        float leftTwistDeg = 0.0f;
        float rightTwistDeg = 0.0f;
        float pendulumDeg = 0.0f;
        float secondaryErrMm = 0.0f;
        int32_t handrailSide = -1;
    };
    struct HandInteractionAuditCaseMetrics {
        std::string label;
        uint32_t frameCount = 0u;
        float durationSec = 0.0f;
        float maxLeftErrMm = 0.0f;
        float maxRightErrMm = 0.0f;
        float meanActiveErrMm = 0.0f;
        float maxSecondaryGripErrMm = 0.0f;
        float maxForearmTwistDeg = 0.0f;
        float maxPendulumSwingDeg = 0.0f;
        float handrailActiveDutyPct = 0.0f;
        bool switchedHandrailSides = false;
        float meanEvalUs = 0.0f;
        std::vector<HandInteractionFrameSample> frames;
    };
    std::vector<HandInteractionAuditCaseMetrics> runM54CHandInteractionAudit();
    // M5.5A Full-Body Inertial COM Posture, Stride/Orientation Warping & Auto Turn-in-Place 60Hz Audit
    struct InertialWarpingFrameSample {
        float timeSec = 0.0f;
        float posX = 0.0f;
        float posY = 0.0f;
        float posZ = 0.0f;
        float rootYawDeg = 0.0f;
        float speedMps = 0.0f;
        float accelFwdMps2 = 0.0f;
        float centripetalLatMps2 = 0.0f;
        float leanPitchDeg = 0.0f;
        float bankRollDeg = 0.0f;
        float expectedBankDeg = 0.0f;
        float slopePitchDeg = 0.0f;
        float strideScale = 1.0f;
        float orientWarpYawDeg = 0.0f;
        float footSlideMm = 0.0f;
        float footErrMm = 0.0f;
        float camYawErrDeg = 0.0f;
        bool turnInPlaceActive = false;
    };
    struct InertialWarpingAuditCaseMetrics {
        std::string label;
        uint32_t frameCount = 0u;
        float durationSec = 0.0f;
        float minLeanPitchDeg = 0.0f;
        float maxLeanPitchDeg = 0.0f;
        float maxAbsBankRollDeg = 0.0f;
        float meanBankPhysicsErrDeg = 0.0f; // Mean |actualBank - expectedCentripetalBank| during steady turn
        float maxOrientWarpYawDeg = 0.0f;
        float minStrideScale = 1.0f;
        float maxStrideScale = 1.0f;
        float measuredStrideRatio = 1.0f;   // Actual foot stride span ratio vs 1.0x baseline
        float totalStanceSlideMm = 0.0f;
        float maxFootErrMm = 0.0f;
        uint32_t turnInPlaceTriggers = 0u;
        float finalCamYawErrDeg = 0.0f;
        float meanEvalUs = 0.0f;
        std::vector<InertialWarpingFrameSample> frames;
    };
    std::vector<InertialWarpingAuditCaseMetrics> runM55AInertialAndWarpingAudit();
    // M5.5B World Prop Pickup / Carry / Place & Hand-to-Hand Transfer API
    void setPropInteractMode(CharacterPropInteractMode mode, bool restart = true);
    void startPropDeliveryTask(uint8_t sourcePedestal, uint8_t destPedestal, bool autoTransfer = true);
    void triggerPropHandTransfer();
    void resetPropInteractionState(uint8_t restingPedestal = 0u);
    bool hasDetectedPedestals() const { return hasScenePedestals_; }

    struct PropInteractFrameSample {
        float timeSec = 0.0f;
        uint8_t phase = 0u;
        float posX = 0.0f;
        float posY = 0.0f;
        float posZ = 0.0f;
        float propX = 0.0f;
        float propY = 0.0f;
        float propZ = 0.0f;
        float leftArmW = 0.0f;
        float rightArmW = 0.0f;
        float handErrMm = 0.0f;
        float handoffJumpMm = 0.0f;
        float pendulumDeg = 0.0f;
        float spineLeanDeg = 0.0f;
        int32_t carrySide = -1;
        int32_t handrailSide = -1;
    };
    struct PropInteractAuditCaseMetrics {
        std::string label;
        uint32_t frameCount = 0u;
        float durationSec = 0.0f;
        bool reachedPickup = false;
        bool reachedTransfer = false;
        bool reachedPlacement = false;
        uint32_t deliveriesCompleted = 0u;
        uint32_t transfersCompleted = 0u;
        float maxHandoffJumpMm = 0.0f;   // Peak world jump across Pickup / Transfer / Place handoff frames
        float maxGraspReachErrMm = 0.0f; // Peak hand-to-bail error during locked Grasp / Transfer
        float finalPlaceErrMm = 0.0f;    // Resting base-to-pedestal seating error (mm)
        float maxPendulumDeg = 0.0f;
        float handrailCarryDutyPct = 0.0f;
        float meanEvalUs = 0.0f;
        std::vector<PropInteractFrameSample> frames;
    };
    std::vector<PropInteractAuditCaseMetrics> runM55BPropInteractionAudit();
    // M6.1 Implementation-Agnostic Motion Synthesis Backend, SoA Dead Blending & Real-Time Controller API
    void setMotionSynthesisBackend(std::unique_ptr<IMotionSynthesisBackend> backend);
    const char* motionSynthesisBackendName() const;
    void setMotionControlMode(CharacterMotionControlMode mode, bool resetPose = false);
    void setMotionControlLiveInput(
        float2 desiredMoveWorldXZ,
        float desiredFacingYawDeg,
        bool hasExplicitFacing,
        CharacterMotionGait requestedGait,
        bool gamepadConnected = false);
    void clearMotionControlLiveInput();
    void triggerDeadBlendNow(float halflifeSec = -1.0f, float durationSec = -1.0f);
    const CharacterSimulationBone& liveSimulationBone() const { return simBone_; }

    struct MotionControlFrameSample {
        float timeSec = 0.0f;
        float posX = 0.0f;
        float posY = 0.0f;
        float posZ = 0.0f;
        float simX = 0.0f;
        float simZ = 0.0f;
        float rootYawDeg = 0.0f;
        float simSpeedMps = 0.0f;
        float simToRootLagMm = 0.0f;
        float maxBoneStepDeg = 0.0f;
        float boneAccelSpikeDeg = 0.0f;
        float deadBlendResidualDeg = 0.0f;
        float footSlideMm = 0.0f;
        float leanPitchDeg = 0.0f;
        float bankRollDeg = 0.0f;
        int32_t handrailSide = -1;
        uint8_t gait = 0u;
    };
    struct MotionControlAuditCaseMetrics {
        std::string label;
        uint32_t frameCount = 0u;
        float durationSec = 0.0f;
        float deadBlendMaxBoneStepDeg = 0.0f;
        float crossFadeMaxBoneStepDeg = 0.0f;
        float deadBlendPeakAccelDeg = 0.0f;
        float crossFadePeakAccelDeg = 0.0f;
        float deadBlendEvalUs = 0.0f;
        uint32_t deadBlendCuts = 0u;
        float maxSimToRootLagMm = 0.0f;
        float maxSpeedMps = 0.0f;
        float totalDistanceM = 0.0f;
        float totalFootSlideMm = 0.0f;
        float maxFootErrMm = 0.0f;
        float handrailActiveDutyPct = 0.0f;
        float meanBackendUs = 0.0f;
        float meanEvalUs = 0.0f;
        std::vector<MotionControlFrameSample> frames;
    };
    std::vector<MotionControlAuditCaseMetrics> runM61ControlAndDeadBlendAudit();
    // M6.2 Classic Motion Matching Database, Backend Selection & 60 Hz Audit API
    bool loadMotionMatchingDatabase(const std::filesystem::path& dbPath, std::string* outError = nullptr);
    bool hasMotionMatchingDatabase() const { return motionDb_ != nullptr && motionDb_->isLoaded(); }
    bool selectMotionSynthesisBackendKind(CharacterMotionBackendKind kind, bool resetPose = false);
    MotionMatchingTelemetry liveMotionMatchingTelemetry() const;
    struct MotionMatchingAuditFrameSample {
        float timeSec = 0.0f;
        float posX = 0.0f;
        float posY = 0.0f;
        float posZ = 0.0f;
        float rootYawDeg = 0.0f;
        float simSpeedMps = 0.0f;
        float simToRootLagMm = 0.0f;
        float matchCost = 0.0f;
        float searchUs = 0.0f;
        float prunedPct = 0.0f;
        float maxBoneStepDeg = 0.0f;
        float footSlideMm = 0.0f;
        float leanPitchDeg = 0.0f;
        float bankRollDeg = 0.0f;
        uint32_t activeClipId = 0u;
        int32_t handrailSide = -1;
        uint8_t styleId = 0u;
        uint8_t gait = 0u;
    };
    struct MotionMatchingAuditCaseMetrics {
        std::string label;
        std::string backendName;
        uint32_t frameCount = 0u;
        float durationSec = 0.0f;
        uint32_t uniqueClipsMatched = 0u;
        uint32_t uniqueDirectionsMatched = 0u;
        uint32_t uniqueStylesMatched = 0u;
        uint32_t clipSwitches = 0u;
        uint32_t deadBlendCuts = 0u;
        float meanMatchCost = 0.0f;
        float meanSearchUs = 0.0f;
        float meanPrunedPct = 0.0f;
        float maxBoneStepDeg = 0.0f;
        float peakAccelDeg = 0.0f;
        float maxSimToRootLagMm = 0.0f;
        float maxSpeedMps = 0.0f;
        float totalDistanceM = 0.0f;
        float totalFootSlideMm = 0.0f;
        float maxFootErrMm = 0.0f;
        float handrailActiveDutyPct = 0.0f;
        float meanEvalUs = 0.0f;
        uint32_t turnInPlaceTriggers = 0u;
        // Optional M6.1 State-Machine Adapter baseline comparison (populated on Case 1)
        float smBaselineMaxBoneStepDeg = 0.0f;
        float smBaselineTotalFootSlideMm = 0.0f;
        uint32_t smBaselineUniqueClips = 0u;
        // Optional M6.3 Neural LMM per-stage SIMD timing breakdown (microseconds)
        float lmmMeanDecompUs = 0.0f;
        float lmmMeanStepperUs = 0.0f;
        float lmmMeanProjectorUs = 0.0f;
        uint32_t lmmProjectionCount = 0u;
        std::vector<std::string> matchedClipNames;
        std::vector<MotionMatchingAuditFrameSample> frames;
    };
    std::vector<MotionMatchingAuditCaseMetrics> runM62MotionMatchingAudit();
    // M6.3 Neural Learned Motion Matching (INeuralModelRuntime + SimdMlpRuntime AVX2/FMA) API & 60 Hz A/B Audit
    bool loadLearnedMotionMatchingModel(const std::filesystem::path& manifestPath, std::string* outError = nullptr);
    bool hasLearnedMotionMatchingModel() const { return lmmModelSet_ != nullptr && lmmModelSet_->isLoaded(); }
    LearnedMotionMatchingTelemetry liveLearnedMotionMatchingTelemetry() const;
    std::vector<MotionMatchingAuditCaseMetrics> runM63LearnedVsClassicAudit();
    bool hasDetectedHandrail() const { return hasSceneHandrail_; }
    bool hasDetectedLanternProp() const { return !propLanternNodes_.empty(); }
    bool hasDetectedStaffProp() const { return !propStaffNodes_.empty(); }
    const std::filesystem::path& animationsSearchDirectory() const { return animationsSearchDir_; }
    Result<> loadAnimationClip(
        const std::filesystem::path& clipPath,
        bool switchToClipMode = true,
        bool crossFade = true,
        std::string* outError = nullptr);
    void unloadAnimationClip();
    void triggerPoseCrossFade(float durationSeconds = -1.0f);
    void setClipTimeSeconds(float timeSeconds);
    float clipTimeSeconds() const { return clipTimeSeconds_; }
    float clipDurationSeconds() const { return activeClip_ ? activeClip_->durationSeconds : 0.0f; }
    // M4.5B Multi-HKX Animation State Machine & Choreography Timeline API
    Result<> requestAnimState(
        CharacterAnimStateId state,
        float blendDurationSec = -1.0f,
        bool switchToStateMachine = true,
        std::string* outError = nullptr);
    Result<> setAnimStateClipBinding(
        CharacterAnimStateId state,
        std::string_view clipNameOrPath,
        std::string* outError = nullptr);
    std::string animStateClipBinding(CharacterAnimStateId state) const;
    void setAnimTimelinePreset(
        CharacterAnimTimelinePreset preset,
        bool switchToStateMachine = true,
        bool resetTime = true);
    void setAnimTimelineTimeSeconds(float timeSeconds);
    float animTimelineTimeSeconds() const { return smTimelineTimeSec_; }
    float animTimelineDurationSeconds() const { return smTimelineTotalSec_; }
    const std::vector<CharacterAnimTimelineSegment>& animTimelineSegments() const { return smTimelineSegments_; }
    void resetAnimStateMachineHeading();
    // M4.5C Parallel Procedural Facial Performance & Viseme Timeline API
    void setFacialPerformancePreset(CharacterFacialPerformancePreset preset, bool resetTime = true);
    void setFacialPerformanceTimeSeconds(float timeSeconds);
    float facialPerformanceTimeSeconds() const { return facialPerfTimeSec_; }
    float facialPerformanceDurationSeconds() const { return facialPerfTotalSec_; }
    const std::vector<CharacterFacialPerformanceCue>& facialPerformanceCues() const { return facialPerfCues_; }
    bool wantsContinuousAnimation(const scene::Scene* scene) const;
    void resetSmpSimulation();
    void setGazeCameraWorldPos(float3 worldPos);
    void triggerBlinkNow();
    float3 effectiveWindVector() const;

    // Invoked by StreamerSubsystem::recordSceneTraversal right before cmdPreTraversal
    // so deformed streamPages + refitted clusters + dynamic CLAS/BLAS are ready on the same frame!
    void setUsePipelineNativeSkinning(bool enabled);
    bool pipelineNativeSkinningActive() const { return pipelineSkinningActive_; }
    Result<> preparePipelineNativeSkinning(
        const scene::Scene& scene,
        MeshletStreamRuntime& streamRuntime,
        std::string& log);
    Result<> recordGpuDeform(
        CommandBuffer& commandBuffer,
        const scene::Scene& scene,
        MeshletStreamRuntime& streamRuntime,
        std::string& log);

    // Optional per-vertex previous-frame local positions for VisibilityBufferDeferred motion vectors.
    Buffer* prevStreamPositionsBuffer(const scene::Scene* scene) const;
    Buffer* prevStreamPageTableBuffer(const scene::Scene* scene) const;
    // M4.3 Dynamic facial wrinkle uniform buffer (CharacterDynamicWrinkleParams) for VisibilityBufferDeferred skin shading.
    Buffer* dynamicWrinklesBuffer(const scene::Scene* scene) const;
    CharacterDynamicWrinkleParams currentDynamicWrinkleParams() const;

    // Zero-readback GPU-skinned Head scalp (curr + prev world positions) for GroomDeformScalpPass.
    Buffer* groomScalpCurrPrevBuffer(const scene::Scene* scene, uint32_t& outVertexCount) const;

    // Transform rest-pose anatomical head/neck/shoulder colliders by their current driving bones.
    uint32_t transformGroomAutoColliders(
        const scene::Scene* scene,
        std::span<const GroomSimColliderCapsule> restColliders,
        GroomSimColliderCapsule (&outColliders)[kGroomMaxColliders]) const;

    // Effective vertical height lift above rest soles (for capture camera framing).
    float effectiveVerticalLiftMeters() const;

    // M3.5 Live world-space Eye-AF anchor (near-eye cornea focus for thin-lens DoF).
    bool getLiveEyeAutoFocusWorldPos(
        const scene::Scene* scene,
        float3 cameraWorldPos,
        float3 cameraForwardDir,
        CharacterEyeAutoFocusResult& outResult) const;
    bool getLiveEyeAutoFocusWorldPos(
        const scene::Scene* scene,
        float3 cameraWorldPos,
        float3& outAnchorWorldPos) const;

    // M2.2 Live Body & Outfit Lock-Step Morph Sliders + M3.1 Facial Expressions
    const std::vector<CharacterMorphSliderDesc>& morphSliders() const { return morphSliders_; }
    std::span<const float> morphWeights() const { return morphWeights_; }
    std::span<const float> effectiveMorphWeights() const { return effectiveMorphWeights_; }
    bool setMorphWeight(uint32_t sliderIndex, float weight);
    bool setMorphWeightByName(std::string_view name, float weight);
    void resetAllMorphWeights();
    void resetBodyMorphWeights();
    void resetFacialMorphWeights();
    void applyMorphPreset(std::span<const std::pair<std::string_view, float>> overrides);
    void applyFacialExpressionPreset(CharacterFacialExpressionPreset preset);
    CharacterFacialExpressionPreset activeFacialExpressionPreset() const { return activeFacialPreset_; }
    static std::span<const std::pair<std::string_view, float>> facialExpressionPresetWeights(
        CharacterFacialExpressionPreset preset);
    std::map<std::string, float> exportActiveBodyMorphWeights(float epsilon = 1e-4f) const;
    std::map<std::string, float> exportFacialMorphOverrides(float epsilon = 1e-4f) const;
    void applyMorphAndFacialState(
        CharacterFacialExpressionPreset facialPreset,
        const std::map<std::string, float>& facialMorphOverrides,
        const std::map<std::string, float>& bodyMorphWeights);
    bool hasActiveMorphs() const;
    CharacterRigStatus status() const;

    const std::string& lastLog() const { return lastLog_; }

private:
    struct BoneDef {
        uint32_t index = 0;
        int32_t parent = -1;
        std::string name;
        std::string category;
        float4x4 restLocal = float4x4::Identity();
        float4x4 restWorld = float4x4::Identity();
        float4x4 invBind = float4x4::Identity();
        AnimDecomposedTrs restTrs{};
    };

    struct RigMeshSkin {
        std::string sourceId;
        std::string meshName;
        int32_t renderPrimitiveIndex = -1;
        uint32_t vertexCount = 0;
        std::vector<uint16_t> joints; // 4 * vertexCount
        std::vector<float> weights;   // 4 * vertexCount
        // M2.2 Per-canonical-vertex sparse morph CSR table (size vertexCount + 1)
        std::vector<uint32_t> morphOffsets;
        std::vector<CharacterMorphEntry> morphEntries;
    };

    static constexpr uint32_t kMaxSmpBodyColliders = 16u;

    struct SmpBodyCollider {
        int32_t boneIdx = -1;
        float3 localP0 = float3(0.0f);
        float3 localP1 = float3(0.0f);
        float baseRadius = 0.05f;
        float liveRadius = 0.05f;
        float minRadius = 0.03f;
        float maxRadius = 0.22f;
        float margin = 0.008f;
        float3 worldP0 = float3(0.0f);
        float3 worldP1 = float3(0.0f);
    };

    struct SmpBodySampleVertex {
        float3 restPos = float3(0.0f);
        uint32_t morphOffset = 0u;
        uint32_t morphCount = 0u;
        uint16_t colliderMask = 0u;
    };

    struct SmpChainNode {
        int32_t boneIdx = -1; // -1 for virtual hem tip particle
        float segmentLength = 0.0f;
        float3 restTipOffsetLocal = float3(0.0f); // For virtual tip: offset from last bone in local space
        float3 restMorphOffsetLocal = float3(0.0f); // Average live morph delta of this bone's skinned verts
        float invMass = 1.0f; // 0 for kinematic anchor
        float stiffnessWeight = 1.0f;
        float windWeight = 1.0f;
        float maxConeRad = 0.70f;
        float colliderBlend = 1.0f;
        std::array<float, kMaxSmpBodyColliders> restColliderCap{};
        float3 pos = float3(0.0f);
        float3 prevPos = float3(0.0f);
        float3 vel = float3(0.0f);
        float3 targetPos = float3(0.0f);
    };

    struct SmpChain {
        int32_t parentXpmsseBone = -1;
        float phaseOffset = 0.0f;
        bool rootHasSkinnedVerts = false;
        std::vector<SmpChainNode> nodes; // [0]=anchor, [1..M-1]=dynamic bones, [M]=virtual tip
    };

    struct SmpLateralLink {
        uint16_t chainA = 0u;
        uint16_t nodeA = 0u;
        uint16_t chainB = 0u;
        uint16_t nodeB = 0u;
        float restDist = 0.0f;
        float compliance = 0.0015f;
    };

    struct SmpLeafSpring {
        int32_t boneIdx = -1;
        int32_t parentBoneIdx = -1;
        float3 tipOffsetLocal = float3(0.0f);
        float tipLength = 0.04f;
        float phaseOffset = 0.0f;
        float maxSwingRad = 0.38f;
        float3 tipPos = float3(0.0f);
        float3 tipVel = float3(0.0f);
        float3 prevPivotPos = float3(0.0f);
    };

    struct SmpBoneMorphSummary {
        uint32_t sliderIdx = 0u;
        float3 avgDelta = float3(0.0f);
    };

    enum class SoftBodyRegion : uint8_t {
        LeftBreast = 0,
        RightBreast = 1,
        LeftGlute = 2,
        RightGlute = 3,
        Belly = 4,
    };

    struct SoftBodyBoneTarget {
        int32_t boneIdx = -1;
        float dispWeight = 1.0f;      // Progressive amplitude along 3BA chain (0.28 / 0.68 / 1.00)
        float lagWeight = 0.0f;       // Subtle secondary tip follow-through weight
        float pitchScaleRadPerM = 0.0f;
        float yawScaleRadPerM = 0.0f;
    };

    struct SoftBodyNode {
        SoftBodyRegion region = SoftBodyRegion::LeftBreast;
        int32_t anchorBoneIdx = -1;   // Parent rigid anchor (Spine2 / Pelvis / Spine1)
        float3 anchorLocalRef = float3(0.0f); // Sample point in anchor local space
        float3 baseFreqRad = float3(18.0f, 15.0f, 21.0f); // Anisotropic natural frequencies (X, Y, Z)
        float baseDampingRatio = 0.44f;
        float3 maxNegMeters = float3(-0.007f, -0.012f, -0.005f);
        float3 maxPosMeters = float3(+0.007f, +0.009f, +0.006f);
        float gravitySensitivity = 0.35f;
        float inertialGain = 1.0f;
        std::vector<SoftBodyBoneTarget> targets;
        // Live simulation state
        float3 prevAnchorWorldPos = float3(0.0f);
        float3 prevAnchorWorldVel = float3(0.0f);
        float3 dispLocal = float3(0.0f);
        float3 velLocal = float3(0.0f);
        float3 tipDispLocal = float3(0.0f);
        float3 tipVelLocal = float3(0.0f);
        bool stateValid = false;
    };

    static std::filesystem::path locateRigManifest(const scene::Scene& scene);
    bool loadRigManifest(const scene::Scene& scene, const std::filesystem::path& rigPath, std::string& error);
    void clearRigData();
    void buildSmpPhysicsSystem(const scene::Scene& scene);
    void buildSoftBodyPhysicsSystem();
    void buildWalkableTerrainGrid(const scene::Scene& scene);
    void clearWalkableTerrainGrid();
    void discoverInteractiveStageAndProps(const scene::Scene& scene);
    void clearInteractiveStageAndProps();
    void syncDynamicPropsToGpuScene();
    void updateBodyColliderRadiiFromMorphs();
    void updateSmpBodyCollidersWorld();
    void stepSoftBodyPhysics(float dtSeconds, float breathPhase);
    void stepSmpPhysics(float dtSeconds, float simTimeSeconds);
    void resetSmpStatesToCurrentPose();
    void rebindActiveClipToSkeleton();
    void rebindRigLogicToCharacter();
    // M4.5B State Machine helpers
    struct BoundAnimClip {
        std::shared_ptr<CharacterAnimationClip> clip;
        std::vector<int32_t> trackToBone;
        uint32_t matchedTrackCount = 0u;
        uint32_t ozzClipId = UINT32_MAX;
        mutable uint32_t ozzAdditiveClipId = UINT32_MAX;
    };
    struct StateMachineSlot {
        CharacterAnimStateId state = CharacterAnimStateId::Idle;
        std::string clipKey;
        const BoundAnimClip* bound = nullptr;
        float clipTimeSec = 0.0f;
        float playbackSpeed = 1.0f;
        bool loop = true;
        float turnYawStartDeg = 0.0f;
        float turnYawDeltaDeg = 0.0f;
    };
    void initDefaultStateMachineBindings();
    void rebindClipBankToSkeleton();
    const BoundAnimClip* resolveAndLoadBoundClip(std::string_view clipNameOrPath, std::string* outError = nullptr);
    const BoundAnimClip* resolveBoundClipForState(CharacterAnimStateId state, std::string_view clipOverride = {});
    void sampleBoundClipToLocalMats(
        const BoundAnimClip& bound,
        float clipTimeSeconds,
        bool loop,
        std::vector<float4x4>& outLocalMats) const;
    void rebuildTimelineIfNeeded();
    void rebuildFacialPerformanceIfNeeded();
    Result<> ensureKernelsCompiled(std::string& log);
    Result<> ensureBonePaletteUploaded(CommandBuffer& commandBuffer);
    Result<> ensureMorphWeightsUploaded(CommandBuffer& commandBuffer);
    Result<> ensureDynamicWrinklesUploaded(CommandBuffer& commandBuffer);
    Result<> ensureScalpBridgeBuilt(CommandBuffer& commandBuffer, const scene::Scene& scene);
    void evaluatePose(float dtSeconds, bool& outGeometryChanged);

    // Helper bone lookups cached at load time
    int32_t findBone(std::string_view name) const;
    void applyWorldDeltaRotation(
        std::vector<float4x4>& localMats,
        int32_t boneIdx,
        float3 axisWorld,
        float angleRad) const;
    void solveTwoBoneLegIk(
        std::vector<float4x4>& worldMats,
        std::vector<float4x4>& localMats,
        int32_t thighIdx,
        int32_t calfIdx,
        int32_t footIdx,
        int32_t toeIdx,
        float3 targetFootWorldPos,
        float poleForwardBias,
        CharacterOzzRuntime* ozzRuntime = nullptr) const;

    Device* device_ = nullptr;
    RenderSubsystemHost* host_ = nullptr;
    RenderWorld* world_ = nullptr;

    CharacterRigRuntimeControls controls_{};
    const scene::Scene* observedScene_ = nullptr;
    uint64_t observedSceneIdentity_ = 0;
    bool rigLoaded_ = false;
    bool poseEvaluated_ = false;
    bool poseDirty_ = true;
    bool resetHistoryNextFrame_ = true;
    float animTimeSeconds_ = 0.0f;
    HighHeelPostureMode manifestHighHeelMode_ = HighHeelPostureMode::Flat;
    float manifestHighHeelLiftMeters_ = 0.0f;
    float lastProceduralLiftMeters_ = 0.0f;
    uint64_t poseSignatureHash_ = 0;

    std::string loadedRigName_;
    uint32_t xpmsseBoneCount_ = 0;
    std::vector<BoneDef> bones_;
    std::vector<RigMeshSkin> meshSkins_;
    std::vector<CharacterMorphSliderDesc> morphSliders_;
    std::vector<float> morphWeights_;
    std::vector<float> effectiveMorphWeights_;
    uint32_t facialSliderCount_ = 0u;
    CharacterFacialExpressionPreset activeFacialPreset_ = CharacterFacialExpressionPreset::Neutral;
    int32_t mBlinkL_ = -1, mBlinkR_ = -1, mLookUp_ = -1, mLookDown_ = -1;
    int32_t mSquintL_ = -1, mSquintR_ = -1, mBrowUpL_ = -1, mBrowUpR_ = -1;
    int32_t mBrowDownL_ = -1, mBrowDownR_ = -1, mBrowInL_ = -1, mBrowInR_ = -1;
    int32_t mAah_ = -1, mBigAah_ = -1, mOh_ = -1, mEee_ = -1, mOohQ_ = -1;
    int32_t mBMP_ = -1, mFV_ = -1, mEh_ = -1, mChJSh_ = -1, mTh_ = -1, mW_ = -1;
    int32_t mMoodSurprise_ = -1, mMoodFear_ = -1, mMoodAnger_ = -1;
    int32_t mMoodHappy_ = -1, mDialogueHappy_ = -1, mMoodSad_ = -1, mMoodPuzzled_ = -1;
    int32_t bEyeL_ = -1, bEyeR_ = -1;
    float eyeRadiusL_ = 0.012f, eyeRadiusR_ = 0.012f;
    float3 gazeCameraWorldPos_ = float3(0.0f, 1.60f, 1.20f);
    bool hasGazeCameraWorldPos_ = false;
    float manualBlinkTriggerStart_ = -100.0f;
    // M4.4 Smoothed RaceMenu Head+Neck Gaze & Live Physiological Telemetry
    bool headGazeInitialized_ = false;
    bool headGazeConverging_ = false;
    float smoothedHeadGazeYawDeg_ = 0.0f;
    float smoothedHeadGazePitchDeg_ = 0.0f;
    float smoothedHeadGazeRollDeg_ = 0.0f;
    float lastEvalEyeYawDeg_ = 0.0f;
    float lastEvalEyePitchDeg_ = 0.0f;
    float lastEvalBreathLipParting_ = 0.0f;
    float lastEvalBlinkW_ = 0.0f;
    float lastEvalLookDownW_ = 0.0f;
    float lastEvalEmotionBlush_ = 0.0f;
    std::vector<float4x4> currentWorldMats_;
    std::vector<float4x4> currentSkinMats_;
    std::vector<CharacterBoneSkinData> cpuBoneSkinData_;
    std::vector<float4x4> lastEvaluatedLocalMats_;

    // M4.1 Active Skyrim SE .hkx (.mcanim.bin) Clip & Smooth TRS Cross-Fade State
    std::filesystem::path animationsSearchDir_;
    std::shared_ptr<CharacterAnimationClip> activeClip_;
    std::vector<int32_t> activeClipTrackToBone_;
    uint32_t activeClipMatchedTrackCount_ = 0u;
    uint32_t activeClipOzzId_ = UINT32_MAX;
    uint64_t activeClipSerial_ = 0u;
    float clipTimeSeconds_ = 0.0f;
    std::vector<AnimDecomposedTrs> crossFadeFromTrs_;
    float crossFadeElapsedSec_ = 0.0f;
    float crossFadeDurationSec_ = 0.0f;
    bool crossFadeActive_ = false;

    // M5.1 / M5.2 ozz-animation SIMD Runtime, Layered Blending & IK State
    CharacterOzzRuntime ozzRuntime_;
    std::vector<CharacterOzzBoneDesc> ozzBaseBones_;
    bool lastEvalUsedOzz_ = false;
    float lastAnimEvalUs_ = 0.0f;
    float lastOzzEvalUs_ = 0.0f;
    float lastLegacyEvalUs_ = 0.0f;
    // M5.2 Cached joint-space IK axes (computed from exact restWorld on rig load)
    float3 ozzLeftKneeMidAxisLocal_{-1.0f, 0.0f, 0.0f};
    float3 ozzRightKneeMidAxisLocal_{-1.0f, 0.0f, 0.0f};
    float3 ozzHeadForwardLocal_{0.0f, 0.0f, 1.0f};
    float3 ozzHeadUpLocal_{0.0f, 1.0f, 0.0f};
    float3 ozzNeckUpLocal_{0.0f, 1.0f, 0.0f};
    float3 ozzSpine2UpLocal_{0.0f, 1.0f, 0.0f};
    float3 ozzHeadEyeOffsetLocal_{0.0f, 0.04f, 0.08f};
    // M5.2 Live partial/additive layer clocks & IK telemetry
    float ozzPartialTimeSec_ = 0.0f;
    float ozzAdditiveTimeSec_ = 0.0f;
    bool ozzLastPartialActive_ = false;
    std::string ozzLastPartialClipLabel_;
    bool ozzLastAdditiveActive_ = false;
    std::string ozzLastAdditiveClipLabel_;
    bool ozzLastTwoBoneIkActive_ = false;
    bool ozzLastLeftLegReached_ = true;
    bool ozzLastRightLegReached_ = true;
    bool ozzLastAimIkActive_ = false;
    bool ozzLastAimReached_ = true;
    // M5.3 Foot-Locking (Anti-Slide), Pelvis Drop Compensation & Ankle Floor Alignment State
    struct FootLockState {
        bool initialized = false;
        bool locked = false;
        bool needsLiftBeforeRelock = false;
        float lockWeight = 0.0f;
        float groundWeight = 0.0f;
        float3 anchorWorldPos{0.0f, 0.0f, 0.0f};
        float3 prevRawFootPos{0.0f, 0.0f, 0.0f};
        float3 prevSolvedFootPos{0.0f, 0.0f, 0.0f};
        bool hasPrevSolved = false;
        float stanceLateralCoord = 0.0f;
        bool stanceLateralValid = false;
        float lastSlideMm = 0.0f;
        // M5.4B Smoothed terrain normal & support state per foot
        float3 smoothedSurfNormal{0.0f, 1.0f, 0.0f};
        float smoothedGroundY = 0.0f;
        float lockedGroundH = 0.0f;
        float smoothedTargetY = 0.0f;
        bool hasSmoothedTargetY = false;
        bool terrainStateValid = false;
    };
    std::array<FootLockState, 2> footLock_{};
    bool footLockResetPending_ = true;
    float smoothedPelvisDropM_ = 0.0f;
    bool ozzLastFootLockActive_ = false;
    float ozzLastMinToeY_ = 0.0f;
    // M5.3 Precomputed rest foot axes & leg segment lengths (0=Left, 1=Right)
    std::array<float3, 2> ozzFootLocalRight_{{{1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}};
    std::array<float3, 2> ozzFootLocalUp_{{{0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}}};
    std::array<float3, 2> ozzFootLocalFwd_{{{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}}};
    std::array<float, 2> ozzFootRestLen_{0.11f, 0.11f};
    std::array<float, 2> ozzLegUpperLen_{0.46f, 0.46f};
    std::array<float, 2> ozzLegLowerLen_{0.36f, 0.36f};

    // M5.4A World Root Motion, Stride Velocity Extraction & Path Choreography State
    enum class RunwayPathPhase : uint8_t {
        OutboundWalk = 0,
        FrontHoldPose = 1,
        FrontTurn180 = 2,
        ReturnWalk = 3,
        BackTurn180 = 4,
        BackHoldPose = 5,
    };
    bool rootMotionInitialized_ = false;
    bool rootMotionResetPending_ = true;
    CharacterRootMotionMode lastRootMotionMode_ = CharacterRootMotionMode::InPlace;
    float3 rootWorldPos_{0.0f, 0.0f, 0.0f};
    float3 rootWorldVel_{0.0f, 0.0f, 0.0f};
    float rootWorldYawDeg_ = 0.0f;
    float rootSmoothedSpeedMps_ = 0.0f;
    float rootTotalDistanceMeters_ = 0.0f;
    std::array<float, 2> rootPrevFootLocalFwd_{0.0f, 0.0f};
    bool rootPrevFootLocalValid_ = false;
    RunwayPathPhase runwayPhase_ = RunwayPathPhase::OutboundWalk;
    float runwayPhaseElapsedSec_ = 0.0f;
    uint32_t runwayLapCount_ = 0u;
    std::string rootPathPhaseLabel_;
    float lastSmpHemTrailMeters_ = 0.0f;
    float lastSoftBodyMaxDispMeters_ = 0.0f;

    // M5.4B Static Walkable Scene Mesh Uniform Grid & Live Terrain Telemetry
    struct WalkableTriangle {
        float3 v0{0.0f};
        float3 v1{0.0f};
        float3 v2{0.0f};
        float3 normal{0.0f, 1.0f, 0.0f};
        float minX = 0.0f, maxX = 0.0f;
        float minZ = 0.0f, maxZ = 0.0f;
        float minY = 0.0f, maxY = 0.0f;
        int32_t renderNodeIndex = -1;
    };
    std::vector<WalkableTriangle> terrainWalkableTris_;
    std::vector<uint32_t> terrainGridCellOffsets_;
    std::vector<uint32_t> terrainGridTriIndices_;
    float terrainGridMinX_ = 0.0f;
    float terrainGridMinZ_ = 0.0f;
    float terrainGridCellSize_ = 0.16f;
    uint32_t terrainGridCellsX_ = 0u;
    uint32_t terrainGridCellsZ_ = 0u;
    const scene::TerrainHeightField* externalTerrainHeightField_ = nullptr;
    bool terrainLastActive_ = false;
    float terrainLastRootGroundY_ = 0.0f;
    std::array<float, 2> terrainLastFootGroundY_{0.0f, 0.0f};
    std::array<float, 2> terrainLastSlopePitchDeg_{0.0f, 0.0f};
    std::array<float, 2> terrainLastSlopeRollDeg_{0.0f, 0.0f};
    float terrainLastMaxFootErrMm_ = 0.0f;

    // M5.4C Precomputed Arm/Hand/Finger Local Axes, Handrail Segments, Pendulum & Zero-Lag Prop Socket State
    std::array<float, 2> ozzArmUpperLen_{0.29f, 0.29f};
    std::array<float, 2> ozzArmLowerLen_{0.21f, 0.21f};
    std::array<float3, 2> ozzElbowMidAxisLocal_{{{1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}};
    std::array<float3, 2> ozzForearmAxisLocal_{{{0.0f, -1.0f, 0.0f}, {0.0f, -1.0f, 0.0f}}};
    std::array<float3, 2> ozzFTwist1AxisLocal_{{{0.0f, -1.0f, 0.0f}, {0.0f, -1.0f, 0.0f}}};
    std::array<float3, 2> ozzFTwist2AxisLocal_{{{0.0f, -1.0f, 0.0f}, {0.0f, -1.0f, 0.0f}}};
    std::array<float3, 2> ozzHandFingerDirLocal_{{{0.0f, -1.0f, 0.0f}, {0.0f, -1.0f, 0.0f}}};
    std::array<float3, 2> ozzHandIndexDirLocal_{{{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}}};
    std::array<float3, 2> ozzHandPalmNormalLocal_{{{-1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}}};
    std::array<float3, 2> ozzHandPalmOffsetLocal_{{{0.0f, -0.05f, 0.0f}, {0.0f, -0.05f, 0.0f}}};
    std::array<float3, 2> ozzThumbOppAxisLocal_{{{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f}}};
    std::array<std::array<std::array<float3, 3>, 5>, 2> ozzFingerCurlAxisLocal_{};

    struct HandrailSegment {
        float3 p0{0.0f};
        float3 p1{0.0f};
        float radiusM = 0.020f;
    };
    struct DynamicPropNodeRecord {
        uint32_t renderNodeIndex = 0u;
        float4x4 authoredWorldMatrix = float4x4::Identity();
        float4x4 currWorldMatrix = float4x4::Identity();
        float4x4 prevWorldMatrix = float4x4::Identity();
        bool currVisible = true;
        bool hasPrev = false;
    };
    std::vector<HandrailSegment> handrailSegments_;
    std::vector<uint32_t> handrailRenderNodes_;
    bool hasSceneHandrail_ = false;
    std::vector<DynamicPropNodeRecord> propLanternNodes_;
    std::vector<DynamicPropNodeRecord> propStaffNodes_;
    bool propGpuOverridesActive_ = false;
    // Live temporal smoothing & pendulum dynamics state
    std::array<float, 2> armSmoothedWeight_{0.0f, 0.0f};
    std::array<float3, 2> armSmoothedTargetRig_{{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}}};
    std::array<bool, 2> armTargetValid_{false, false};
    int32_t handrailLockedSide_ = -1;
    // 2-DOF damped gravity pendulum for hanging lantern
    bool propPendulumInitialized_ = false;
    float3 propPrevGripWorldPos_{0.0f, 0.0f, 0.0f};
    float3 propPrevGripWorldVel_{0.0f, 0.0f, 0.0f};
    float2 propPendulumAnglesRad_{0.0f, 0.0f}; // (pitch around world X, roll around world Z)
    float2 propPendulumVelRad_{0.0f, 0.0f};
    // Live M5.4C telemetry
    bool handIkLastActive_ = false;
    bool handrailLastActive_ = false;
    int32_t handrailLastSide_ = -1;
    std::array<bool, 2> armLastReached_{true, true};
    std::array<float, 2> armLastErrMm_{0.0f, 0.0f};
    std::array<float, 2> armLastTwistDeg_{0.0f, 0.0f};
    bool propLastAttachedActive_ = false;
    float propLastPendulumSwingDeg_ = 0.0f;
    float propLastSecondaryErrMm_ = 0.0f;

    // M5.5A Full-Body Inertial COM Posture, Stride/Orientation Warping & Auto Turn-in-Place State
    bool inertialInitialized_ = false;
    float3 inertialMacroVel_{0.0f, 0.0f, 0.0f};
    float3 inertialPrevVel_{0.0f, 0.0f, 0.0f};
    float inertialPrevYawDeg_ = 0.0f;
    float3 inertialSmoothedAccelW_{0.0f, 0.0f, 0.0f};
    float inertialSmoothedFwdAccel_ = 0.0f;
    float inertialSmoothedYawRateRad_ = 0.0f;
    float inertialPitchRad_ = 0.0f;
    float inertialPitchVelRad_ = 0.0f;
    float inertialBankRad_ = 0.0f;
    float inertialBankVelRad_ = 0.0f;
    float inertialOrientYawRad_ = 0.0f;
    float inertialLastAccelFwdMps2_ = 0.0f;
    float inertialLastCentripetalLatMps2_ = 0.0f;
    float inertialLastSlopePitchDeg_ = 0.0f;
    float inertialLastComShiftMm_ = 0.0f;
    bool inertialLastActive_ = false;
    bool strideWarpLastActive_ = false;
    float strideWarpLastScale_ = 1.0f;
    bool orientWarpLastActive_ = false;
    float orientWarpLastYawDeg_ = 0.0f;
    bool turnInPlaceActive_ = false;
    float turnInPlaceDwellSec_ = 0.0f;
    float turnInPlaceCooldownSec_ = 0.0f;
    float turnInPlaceLastYawErrDeg_ = 0.0f;
    uint32_t turnInPlaceTriggerCount_ = 0u;

    // M5.5B World Prop Pickup / Carry / Place & Hand-to-Hand Transfer State
    struct InteractivePedestalAnchor {
        std::string name;
        float3 basePos{0.0f, 0.0f, 0.0f};      // Supporting floor center (X, groundY, Z)
        float topSurfaceY = 0.72f;             // Flat marble seating surface height
        float3 standPos{0.0f, 0.0f, 0.0f};     // Ergonomic character stand mark (X, groundY, Z)
        float standYawDeg = 90.0f;             // Facing yaw toward pedestal center
    };
    std::vector<InteractivePedestalAnchor> propPedestals_;
    std::vector<uint32_t> pedestalRenderNodes_;
    bool hasScenePedestals_ = false;
    CharacterPropInteractMode propInteractLastMode_ = CharacterPropInteractMode::Off;
    CharacterPropInteractPhase propInteractPhase_ = CharacterPropInteractPhase::Idle;
    float propInteractPhaseTimeSec_ = 0.0f;
    int32_t propRestingPedestal_ = 0;          // 0=A, 1=B, 2=C, -1=held in hand
    int32_t propSourcePedestal_ = 0;
    int32_t propDestPedestal_ = 1;
    int32_t propCarrySide_ = -1;               // -1=none, 0=Left, 1=Right
    int32_t propTransferFromSide_ = -1;
    int32_t propTransferToSide_ = -1;
    bool propTransferPending_ = false;
    bool propTransferSwitched_ = false;
    float propInteractGripCurl_ = 0.0f;        // Smooth [0..1] finger curl progression during Grasp/Release/Transfer
    float propInteractSpineBendRad_ = 0.0f;    // Smoothed reach spine pitch toward pedestal
    float propInteractSpineYawRad_ = 0.0f;     // Smoothed reach torso yaw toward pedestal
    bool propInteractGazeActive_ = false;
    float3 propInteractGazeTargetW_{0.0f, 1.0f, 0.0f};
    float3 propLastWorldPos_{0.58f, 1.008f, 0.02f};
    bool propLastWorldPosValid_ = false;
    float3 propHandoffRefPos_{0.0f, 0.0f, 0.0f};
    bool propHandoffCheckPending_ = false;
    float propLastHandoffJumpMm_ = 0.0f;
    float propLastPlaceErrMm_ = 0.0f;
    uint32_t propInteractDeliveryCount_ = 0u;
    uint32_t propInteractTransferCount_ = 0u;
    bool propInteractLastActive_ = false;

    // M4.5B Multi-HKX Skeletal Animation State Machine & Timeline Choreography
    std::unordered_map<std::string, std::unique_ptr<BoundAnimClip>> clipBank_;
    std::array<std::string, kCharacterAnimStateCount> smStateClipNames_{};
    StateMachineSlot smCurrent_{};
    StateMachineSlot smOutgoing_{};
    bool smHasOutgoing_ = false;
    std::vector<AnimDecomposedTrs> smBlendFromSnapshot_;
    bool smBlendFromSnapshotActive_ = false;
    bool smBlendActive_ = false;
    float smBlendElapsedSec_ = 0.0f;
    float smBlendDurationSec_ = 0.35f;
    float smHeadingYawDeg_ = 0.0f;
    CharacterAnimStateId smReturnState_ = CharacterAnimStateId::Idle;
    std::vector<CharacterAnimTimelineSegment> smTimelineSegments_;
    CharacterAnimTimelinePreset smBuiltTimelinePreset_ = CharacterAnimTimelinePreset::Off;
    float smTimelineTimeSec_ = 0.0f;
    float smTimelineTotalSec_ = 0.0f;
    uint32_t smTimelineLoopCount_ = 0u;
    int32_t smLastTimelineSegIdx_ = -1;
    uint64_t smStateSerial_ = 0u;
    std::string smLastClipLabel_;
    std::string smLastOutgoingLabel_;
    bool smLastBlendActive_ = false;
    float smLastBlendAlpha_ = 1.0f;
    std::string smLastSegLabel_;
    uint32_t smLastSegIdx_ = 0u;
    float lastMaxBoneStepDeg_ = 0.0f;
    float lastMinFootY_ = 0.0f;

    // M4.5C Parallel Procedural Facial Performance & Soft-Speech Viseme Timeline State
    std::vector<CharacterFacialPerformanceCue> facialPerfCues_;
    CharacterFacialPerformancePreset facialPerfBuiltPreset_ = CharacterFacialPerformancePreset::Off;
    float facialPerfTimeSec_ = 0.0f;
    float facialPerfTotalSec_ = 0.0f;
    uint64_t facialPerfSerial_ = 0u;
    bool facialPerfLastActive_ = false;
    std::string facialPerfLastCueLabel_;
    std::string facialPerfLastViseme_;
    uint32_t facialPerfLastCueIdx_ = 0u;
    float facialPerfLastSpeechEnv_ = 0.0f;

    // M4.2 OpenRigLogic DNA Evaluator State
    CharacterRigLogicEvaluator rigLogicEvaluator_;
    std::filesystem::path dnaSearchDir_;
    std::vector<float> rigLogicGuiValues_;
    uint64_t rigLogicSerial_ = 0u;
    std::vector<std::pair<uint32_t, uint16_t>> faceSliderToDnaRaw_;
    int32_t dnaRawBlinkL_ = -1, dnaRawBlinkR_ = -1;
    int32_t dnaRawLookUp_ = -1, dnaRawLookDown_ = -1;
    int32_t dnaRawSquintL_ = -1, dnaRawSquintR_ = -1;
    int32_t dnaRawBrowUpL_ = -1, dnaRawBrowUpR_ = -1;
    int32_t dnaRawBrowDownL_ = -1, dnaRawBrowDownR_ = -1;
    int32_t dnaRawBrowInL_ = -1, dnaRawBrowInR_ = -1;
    int32_t dnaRawAah_ = -1, dnaRawBigAah_ = -1, dnaRawOh_ = -1, dnaRawEee_ = -1, dnaRawOohQ_ = -1;
    int32_t dnaRawMoodSurprise_ = -1, dnaRawMoodFear_ = -1, dnaRawMoodAnger_ = -1;
    int32_t dnaRawMoodHappy_ = -1, dnaRawDialogueHappy_ = -1, dnaRawMoodSad_ = -1, dnaRawMoodPuzzled_ = -1;
    int32_t dnaRawEyeLeftL_ = -1, dnaRawEyeRightL_ = -1, dnaRawEyeUpL_ = -1, dnaRawEyeDownL_ = -1;
    int32_t dnaRawEyeLeftR_ = -1, dnaRawEyeRightR_ = -1, dnaRawEyeUpR_ = -1, dnaRawEyeDownR_ = -1;
    int32_t dnaAnimMapForehead_ = -1, dnaAnimMapGlabella_ = -1;
    int32_t dnaAnimMapCrowsL_ = -1, dnaAnimMapCrowsR_ = -1;
    int32_t dnaAnimMapNasoL_ = -1, dnaAnimMapNasoR_ = -1;
    uint32_t headMaterialIndex_ = UINT32_MAX;
    uint32_t eyeMaterialIndex_ = UINT32_MAX;
    float headUvCenterU_ = 0.4836f;

    // Cached key XPMSSE bone indices
    int32_t bRoot_ = -1, bCom_ = -1, bPelvis_ = -1;
    int32_t bSpine_ = -1, bSpine1_ = -1, bSpine2_ = -1, bNeck_ = -1, bHead_ = -1;
    int32_t bLClav_ = -1, bLUArm_ = -1, bLFArm_ = -1, bLHand_ = -1;
    int32_t bRClav_ = -1, bRUArm_ = -1, bRFArm_ = -1, bRHand_ = -1;
    int32_t bLFTwist1_ = -1, bLFTwist2_ = -1, bRFTwist1_ = -1, bRFTwist2_ = -1;
    std::array<std::array<std::array<int32_t, 3>, 5>, 2> armFingerBones_{}; // [side][finger 0=Thumb..4=Pinky][phalanx 0..2]
    int32_t bLThigh_ = -1, bLCalf_ = -1, bLFoot_ = -1, bLToe_ = -1;
    int32_t bRThigh_ = -1, bRCalf_ = -1, bRFoot_ = -1, bRToe_ = -1;
    int32_t bLButt_ = -1, bRButt_ = -1, bBelly_ = -1;
    std::vector<int32_t> leftFingerBones_;
    std::vector<int32_t> rightFingerBones_;

    // M2.4 CBBE 3BA Controlled Damped Soft-Body Nodes (Breasts / Glutes / Belly)
    std::vector<SoftBodyNode> softBodyNodes_;
    uint32_t softBodyBreastBoneCount_ = 0u;
    uint32_t softBodyGluteBoneCount_ = 0u;
    uint32_t softBodyBellyBoneCount_ = 0u;
    bool softBodyResetPending_ = true;

    // M2.3 Custom Outfit SMP Secondary Dynamics & Morph-Coupled Body Colliders
    std::vector<SmpBodyCollider> smpBodyColliders_;
    std::vector<SmpBodySampleVertex> smpBodySampleVerts_;
    std::vector<CharacterMorphEntry> smpBodySampleMorphs_;
    std::vector<SmpChain> smpChains_;
    std::vector<SmpLateralLink> smpLateralLinks_;
    std::vector<SmpLeafSpring> smpLeaves_;
    std::vector<std::vector<SmpBoneMorphSummary>> smpBoneMorphSummaries_; // indexed by boneIdx (custom bones)
    uint64_t smpMorphRadiusHash_ = 0;
    bool smpInitialized_ = false;
    bool smpResetPending_ = true;
    uint32_t smpChainBoneTotal_ = 0u;
    uint32_t smpPrewarmRemaining_ = 0u;
    float smpSimTimeSeconds_ = 0.0f;
    uint64_t lastWallClockNs_ = 0;

    // GPU Kernels
    bool kernelsCompiled_ = false;
    ComputeKernel skinStreamKernel_;
    ComputeKernel refitClustersKernel_;
    ComputeKernel publishScalpKernel_;

    // GPU Buffers bound to a specific scene's MeshletStreamAsset layout (shared across VBuffer/SceneAS/PathTrace runtimes)
    struct PerStreamRuntimeState {
        const Buffer* pageBufferPtr = nullptr;
        std::vector<uint64_t> lastResidentPageOffset;
        bool needsInitialSkin = true;
        bool prevFrameMoved = false;
        uint64_t lastPoseVersionSkinned = UINT64_MAX;
    };
    uint32_t boundStreamPageCount_ = 0;
    uint32_t boundSkinnedVertexCount_ = 0;
    uint32_t boundSkinnedClusterCount_ = 0;
    uint32_t boundTotalPrevSlots_ = 0;
    std::vector<uint32_t> dynamicPages_;
    std::unordered_map<const MeshletStreamRuntime*, PerStreamRuntimeState> streamRuntimeStates_;
    uint64_t poseVersion_ = 1;
    bool geometryChangedThisFrame_ = true;
    bool prevFrameMoved_ = false;
    bool bonePaletteUploadedThisFrame_ = false;
    bool morphWeightsUploadedThisFrame_ = false;
    bool dynamicWrinklesUploadedThisFrame_ = false;
    bool scalpResetPending_ = true;
    uint64_t lastFrameIndex_ = UINT64_MAX;
    std::shared_ptr<Buffer> boneDataUploadRing_[3];
    std::shared_ptr<Buffer> morphWeightsUploadRing_[3];
    std::shared_ptr<Buffer> dynamicWrinklesUploadRing_[3];
    uint32_t boneRingCursor_ = 0;
    std::shared_ptr<Buffer> skinnedVerticesBuffer_;
    std::shared_ptr<Buffer> skinnedClustersBuffer_;
    std::shared_ptr<Buffer> morphEntriesBuffer_;
    uint32_t boundMorphEntryCount_ = 0;
    std::shared_ptr<Buffer> prevStreamPositionsBuffer_;
    std::shared_ptr<Buffer> prevStreamPageTableBuffer_;

    // Pipeline-native Nanite/Stream skinning runtime (immutable pageBuffer_ path)
    StreamSkinningRuntime pipelineSkinning_;
    bool pipelineSkinningActive_ = false;
    uint32_t pipelineSkinBoundPageCount_ = 0u;
    uint64_t pipelineSkinningUploadedFrame_ = UINT64_MAX;
    uint64_t pipelineSkinningUploadedPoseVersion_ = UINT64_MAX;
    std::vector<uint32_t> skinnedRenderNodeIndices_;
    std::vector<StreamSkinningVertexWeight> pipelineSkinWeightsCpu_;
    std::vector<uint32_t> pipelineSkinPageTableCpu_;

    // GPU Groom Scalp Direct Bridge (Head mesh renderNode 0)
    uint32_t scalpVertexCount_ = 0;
    float4x4 headNodeWorldMatrix_ = float4x4::Identity();
    float4x4 headNodeWorldMatrixInv_ = float4x4::Identity();
    std::shared_ptr<Buffer> scalpRestSkinBuffer_;
    std::shared_ptr<Buffer> scalpMorphEntriesBuffer_;
    uint32_t scalpMorphEntryCount_ = 0u;
    std::shared_ptr<Buffer> scalpCurrPrevBuffer_;
    bool scalpPublishedOnce_ = false;

    std::string lastLog_;

    // M6.1 Implementation-Agnostic Motion Synthesis Backend, Spring Simulation Bone & Live Input State
    std::unique_ptr<IMotionSynthesisBackend> motionSynthesisBackend_;
    CharacterSimulationBone simBone_{};
    CharacterMotionControlMode motionControlLastMode_ = CharacterMotionControlMode::Off;
    float motionControlDemoTimeSec_ = 0.0f;
    float2 motionLiveInputMoveXZ_{0.0f, 0.0f};
    float motionLiveInputFacingYawDeg_ = 0.0f;
    bool motionLiveInputHasExplicitFacing_ = false;
    CharacterMotionGait motionLiveInputGait_ = CharacterMotionGait::Idle;
    bool motionLiveInputActive_ = false;
    bool motionLiveGamepadConnected_ = false;
    bool motionControlLastActive_ = false;
    bool motionControlResetPending_ = false;
    float motionRootMoveAuth_ = 0.0f;
    float motionLastSimRootLagMm_ = 0.0f;
    float motionLastBackendCost_ = 0.0f;
    float motionLastBackendEvalUs_ = 0.0f;
    std::string motionLastBackendName_ = "M6.1 State-Machine Adapter (ozz + Dead Blend)";
    std::array<uint16_t, kMotionCoreBoneCount> motionCoreBoneIndices_{};
    std::array<AnimDecomposedTrs, kMotionCoreBoneCount> motionCoreRestTrs_{};
    bool motionCoreBonesResolved_ = false;
    // Cached previous-frame root-local foot & hip positions + filtered velocities for 15-D pose feedback
    float3 motionPrevFootLocalL_{0.0f, 0.0f, 0.0f};
    float3 motionPrevFootLocalR_{0.0f, 0.0f, 0.0f};
    float3 motionPrevHipLocal_{0.0f, 0.0f, 0.0f};
    float3 motionFilteredFootVelL_{0.0f, 0.0f, 0.0f};
    float3 motionFilteredFootVelR_{0.0f, 0.0f, 0.0f};
    float3 motionFilteredHipVel_{0.0f, 0.0f, 0.0f};
    bool motionPrevPoseFeaturesValid_ = false;
    float lastBoneStepPrevDeg_ = 0.0f;
    // M6.2 Classic Motion Matching Database & Bound DB Clip Table
    const BoundAnimClip* resolveMotionDbClip(uint32_t dbClipIndex);
    void syncMotionSynthesisBackendFromControls();
    std::shared_ptr<MotionMatchingDatabase> motionDb_;
    std::vector<const BoundAnimClip*> motionDbBoundClips_;
    CharacterMotionBackendKind activeMotionBackendKind_ = CharacterMotionBackendKind::StateMachineAdapter;
    ClassicMotionMatchingBackend* classicMmBackendPtr_ = nullptr;
    std::shared_ptr<LearnedMotionMatchingModelSet> lmmModelSet_;
    LearnedMotionMatchingBackend* learnedMmBackendPtr_ = nullptr;
    float lmmLastDecompUs_ = 0.0f;
    float lmmLastStepperUs_ = 0.0f;
    float lmmLastProjectorUs_ = 0.0f;
    uint32_t lmmLastProjectionCount_ = 0u;
    uint32_t lmmLastDeadBlendCutCount_ = 0u;
    std::array<float, kLmmStyleDim> lmmLastActiveStyleWeights_ = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    std::string motionLastMatchedClipName_;
    float motionLastMatchedClipTimeSec_ = 0.0f;
    float motionLastSearchUs_ = 0.0f;
    float motionLastPrunedPct_ = 0.0f;
    uint32_t motionLastClipSwitchCount_ = 0u;
    uint32_t motionLastSearchCount_ = 0u;
};

} // namespace metallic::render
