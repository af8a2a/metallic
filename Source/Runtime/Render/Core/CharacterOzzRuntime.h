#pragma once

#include "Runtime/Render/Core/CharacterAnimationClip.h"
#include "Runtime/Render/GAPI/RHIResult.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace metallic::render {

// ============================================================================
// M5.1 / M5.2 ozz-animation SIMD Runtime, Layered Blending & IK Engine
//   - M5.1: Skeleton builder/cache, native .ozz & auto-cached .mcanim.bin->.ozz,
//           zero-allocation SamplingJob + BlendingJob + LocalToModelJob.
//   - M5.2: Hierarchical partial-body masking (BlendingJob::Layer::joint_weights),
//           true AdditiveAnimationBuilder + BlendingJob::additive_layers,
//           soft-limit IKTwoBoneJob (leg/high-heel anti-pop), and multi-joint
//           child-to-parent IKAimJob (Spine2 -> Neck -> Head gaze aiming).
// ============================================================================

enum class CharacterOzzPartialMask : uint8_t {
    Off = 0,
    UpperBody = 1,       // Feathered Spine1 (0.45) -> Spine2 (0.85) -> Neck/Head (0.90) -> Both Arms (1.0)
    UpperBodyNoHead = 2, // Feathered Spine1/Spine2 + Both Arms (1.0), preserves base/gaze Neck & Head
    RightArmWave = 3,    // Subtle Spine2 (0.28) + R Clavicle (0.82) + R Arm/Hand/Fingers (1.0), keeps L arm walking
    LeftArmOnly = 4,     // Subtle Spine2 (0.28) + L Clavicle (0.82) + L Arm/Hand/Fingers (1.0), keeps R arm walking
    Count = 5,
};

inline const char* characterOzzPartialMaskName(CharacterOzzPartialMask mask)
{
    switch (mask) {
    case CharacterOzzPartialMask::Off:             return "off";
    case CharacterOzzPartialMask::UpperBody:       return "upper-body";
    case CharacterOzzPartialMask::UpperBodyNoHead: return "upper-no-head";
    case CharacterOzzPartialMask::RightArmWave:    return "right-arm";
    case CharacterOzzPartialMask::LeftArmOnly:     return "left-arm";
    default:                                       return "off";
    }
}

inline const char* characterOzzPartialMaskLabel(CharacterOzzPartialMask mask)
{
    switch (mask) {
    case CharacterOzzPartialMask::Off:             return "Off (Full Body Base)";
    case CharacterOzzPartialMask::UpperBody:       return "Upper Body (Torso + Both Arms + Head)";
    case CharacterOzzPartialMask::UpperBodyNoHead: return "Upper Body (Torso + Arms, Keep Gaze)";
    case CharacterOzzPartialMask::RightArmWave:    return "Right Arm Wave (Keep Left Arm Swing)";
    case CharacterOzzPartialMask::LeftArmOnly:     return "Left Arm Gesture (Keep Right Arm Swing)";
    default:                                       return "Off (Full Body Base)";
    }
}

inline std::optional<CharacterOzzPartialMask> parseCharacterOzzPartialMask(std::string_view sv)
{
    std::string k;
    k.reserve(sv.size());
    for (unsigned char c : sv) {
        if (std::isalnum(c)) {
            k.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (k == "off" || k == "none" || k == "disabled") { return CharacterOzzPartialMask::Off; }
    if (k == "upper" || k == "upperbody" || k == "torso") { return CharacterOzzPartialMask::UpperBody; }
    if (k == "uppernohead" || k == "upperbodynohead" || k == "arms" || k == "torsoarms") { return CharacterOzzPartialMask::UpperBodyNoHead; }
    if (k == "rightarm" || k == "rightarmwave" || k == "rarm" || k == "wave") { return CharacterOzzPartialMask::RightArmWave; }
    if (k == "leftarm" || k == "leftarmonly" || k == "larm") { return CharacterOzzPartialMask::LeftArmOnly; }
    return std::nullopt;
}

struct CharacterOzzBoneDesc {
    uint32_t index = 0u;
    int32_t parent = -1;
    std::string name;
    AnimDecomposedTrs restTrs{};
};

struct CharacterOzzClipStats {
    std::string name;
    std::filesystem::path sourcePath;
    std::filesystem::path ozzPath;
    uint64_t sourceBytes = 0u;
    uint64_t ozzBytes = 0u;
    uint32_t trackCount = 0u;
    float durationSeconds = 0.0f;
    bool loadedFromDiskCache = false;
    bool nativeOzzFile = false;
    bool isAdditive = false;
};

struct CharacterOzzStatus {
    bool compiledIn = false;
    bool skeletonReady = false;
    uint32_t jointCount = 0u;
    uint32_t soaJointCount = 0u;
    uint32_t cachedClipCount = 0u;
    uint32_t diskCacheHitCount = 0u;
    uint32_t bakedClipCount = 0u;
    uint32_t nativeOzzClipCount = 0u;
    uint32_t additiveClipCount = 0u;
    uint64_t totalSourceBytes = 0u;
    uint64_t totalOzzBytes = 0u;
    std::string skeletonCachePath;
};

// Multi-layer evaluate request for M5.2 single-pass SIMD BlendingJob:
//   - Base: single clip OR live dual-clip C2 blend (outClip -> inClip @ baseAlpha)
//   - Optional Partial-Body Overlay Layer (e.g. RightArmWave or UpperBody) via Layer::joint_weights
//   - Optional Additive Clip Layer (baked via AdditiveAnimationBuilder) via BlendingJob::additive_layers
//   - Optional Procedural Additive Layer (e.g. thoracic breathing) via BlendingJob::additive_layers
struct CharacterOzzLayeredEvalRequest {
    uint32_t baseInClipId = UINT32_MAX;
    float baseInTimeSec = 0.0f;
    bool baseInLoop = true;

    uint32_t baseOutClipId = UINT32_MAX;
    float baseOutTimeSec = 0.0f;
    bool baseOutLoop = true;
    float baseBlendAlpha = 1.0f; // 1.0 = 100% baseInClipId, <1.0 = dual-clip blend

    uint32_t partialClipId = UINT32_MAX;
    float partialTimeSec = 0.0f;
    bool partialLoop = true;
    CharacterOzzPartialMask partialMask = CharacterOzzPartialMask::Off;
    float partialWeight = 0.0f; // [0..1]

    uint32_t additiveClipId = UINT32_MAX;
    float additiveTimeSec = 0.0f;
    bool additiveLoop = true;
    float additiveWeight = 0.0f; // [0..1.5]
    CharacterOzzPartialMask additiveMask = CharacterOzzPartialMask::Off; // Off = full-body additive

    bool includeProceduralAdditive = false;
    float proceduralAdditiveWeight = 1.0f;
};

struct CharacterOzzAimJointSpec {
    int32_t rigBoneIdx = -1;
    float weight = 1.0f;
    float3 localUp{0.0f, 1.0f, 0.0f};
    float3 poleVectorModel{0.0f, 1.0f, 0.0f};
    float twistAngleRad = 0.0f;
};

struct CharacterOzzDeadBlendStatus {
    bool active = false;
    float elapsedSec = 0.0f;
    float durationSec = 0.0f;
    float halflifeSec = 0.12f;
    float maxResidualDeg = 0.0f;
    uint32_t cutCount = 0u;
    float lastEvalUs = 0.0f;
};

class CharacterOzzRuntime {
public:
    CharacterOzzRuntime();
    ~CharacterOzzRuntime();

    CharacterOzzRuntime(const CharacterOzzRuntime&) = delete;
    CharacterOzzRuntime& operator=(const CharacterOzzRuntime&) = delete;
    CharacterOzzRuntime(CharacterOzzRuntime&&) noexcept;
    CharacterOzzRuntime& operator=(CharacterOzzRuntime&&) noexcept;

    static bool isCompiledIn();

    // Build (or load validated disk cache of) the runtime ozz::animation::Skeleton
    // from base XPMSSE skeleton bone definitions.
    Result<void> buildSkeleton(
        const std::vector<CharacterOzzBoneDesc>& baseBones,
        const std::filesystem::path& cacheSkeletonOzzPath = {},
        std::string* outError = nullptr);

    void clear();

    bool isReady() const;
    uint32_t jointCount() const;
    uint32_t soaJointCount() const;
    CharacterOzzStatus status() const;

    // Ensure a runtime ozz::animation::Animation exists for a loaded .mcanim.bin clip
    Result<uint32_t> ensureClipFromMcAnim(
        const CharacterAnimationClip& clip,
        const std::vector<CharacterOzzBoneDesc>& baseBones,
        std::string* outError = nullptr,
        bool forceRebuild = false);

    // M5.2 Ensure a true delta Additive Animation exists (via AdditiveAnimationBuilder + AnimationOptimizer)
    // cached as sibling <stem>.additive.ozz for zero-overhead BlendingJob::additive_layers!
    Result<uint32_t> ensureAdditiveClipFromMcAnim(
        const CharacterAnimationClip& clip,
        const std::vector<CharacterOzzBoneDesc>& baseBones,
        std::string* outError = nullptr,
        bool forceRebuild = false);

    // Load a native standard .ozz animation archive (e.g., from gltf2ozz / fbx2ozz / cached .ozz).
    Result<uint32_t> loadNativeOzzClip(
        const std::filesystem::path& ozzPath,
        std::string* outError = nullptr);

    const CharacterOzzClipStats* clipStats(uint32_t clipId) const;
    float clipDuration(uint32_t clipId) const;

    // ------------------------------------------------------------------------
    // M5.2 Hierarchical Partial-Body Mask Setup (UpperBody / RightArmWave / LeftArmOnly)
    // ------------------------------------------------------------------------
    void configureStandardBodyMasks(
        int32_t bSpine1,
        int32_t bSpine2,
        int32_t bNeck,
        int32_t bHead,
        int32_t bLClav,
        int32_t bLUArm,
        int32_t bRClav,
        int32_t bRUArm);
    uint32_t maskedJointCount(CharacterOzzPartialMask mask) const;

    // ------------------------------------------------------------------------
    // M5.2 Procedural SoA Additive Layer (fed directly into BlendingJob::additive_layers)
    // ------------------------------------------------------------------------
    void resetProceduralAdditive();
    void setProceduralAdditiveRotMat3(int32_t rigBoneIdx, const float4x4& deltaLocalMat);
    void setProceduralAdditiveTranslation(int32_t rigBoneIdx, const float3& deltaLocalPos);

    // ------------------------------------------------------------------------
    // Zero-Allocation SoA SIMD Evaluation Pipeline
    // ------------------------------------------------------------------------
    void resetWorkingToRestPose();
    void loadWorkingFromLocalMats(const std::vector<float4x4>& rigLocalMats);

    // SamplingJob -> workingLocal_
    bool sampleSingle(uint32_t clipId, float timeSec, bool loop);

    // SamplingJob(outClip -> bufB) + SamplingJob(inClip -> bufA) + BlendingJob -> workingLocal_
    bool sampleAndBlendTwo(
        uint32_t outClipId,
        float outTimeSec,
        bool outLoop,
        uint32_t inClipId,
        float inTimeSec,
        bool inLoop,
        float alpha);

    // M5.2 Full Multi-Layer SIMD Pipeline: Base (1 or 2 clips) + Partial Mask Layer + Additive Clip + Procedural Additive
    bool evaluateLayeredPose(const CharacterOzzLayeredEvalRequest& req);

    // Snapshot capture & SoA BlendingJob cross-fade (eliminates mat4 <-> TRS decomposition)
    void captureSnapshotFromWorking();
    void captureSnapshotFromLocalMats(const std::vector<float4x4>& rigLocalMats);
    bool hasSnapshot() const;
    void clearSnapshot();
    bool blendFromSnapshotToWorking(float alpha);

    // O(1) per-bone SoA lane mutators
    void postMultiplyLocalRotQuat(int32_t rigBoneIdx, const AnimQuat& deltaLocalQuat);
    void postMultiplyLocalRotMat3(int32_t rigBoneIdx, const float4x4& deltaLocalMat);
    void addLocalTranslation(int32_t rigBoneIdx, const float3& deltaLocalPos);

    // Frame-to-frame XPMSSE max angular step (degrees) directly from SoA quaternions
    float computeMaxBoneStepDegAndUpdatePrev(bool validPrev);

    // LocalToModelJob across full skeleton -> scatters into outWorldMats[0 .. baseBoneCount-1]
    bool runLocalToModel(std::vector<float4x4>& outWorldMats);

    // LocalToModelJob restricted to DFS subtree of rootRigBoneIdx -> updates only affected joints
    bool runLocalToModelSubtree(int32_t rootRigBoneIdx, std::vector<float4x4>& inOutWorldMats);

    // ------------------------------------------------------------------------
    // M5.2 Industrial ozz IK Jobs (IKTwoBoneJob with Soften + Multi-Joint IKAimJob)
    // ------------------------------------------------------------------------
    bool solveTwoBoneIk(
        int32_t startRigBoneIdx,
        int32_t midRigBoneIdx,
        int32_t endRigBoneIdx,
        const float3& targetModelPos,
        const float3& midAxisLocal,
        const float3& poleVectorModel,
        float soften,
        float weight,
        float twistAngleRad,
        std::vector<float4x4>& inOutWorldMats,
        bool* outReached = nullptr);

    // Child-to-parent multi-joint IKAimJob chain (e.g. [Head, Neck, Spine2]) with ONE subtree LocalToModelJob pass
    bool solveAimIkChain(
        std::span<const CharacterOzzAimJointSpec> childToParentChain,
        const float3& headForwardLocal,
        const float3& headEyeOffsetLocal,
        const float3& targetModelPos,
        std::vector<float4x4>& inOutWorldMats,
        bool* outReached = nullptr);

    // Optional debug / interop unpack from SoA workingLocal_ to rig local 4x4 matrices
    void exportWorkingToLocalMats(std::vector<float4x4>& outRigLocalMats) const;

    // ------------------------------------------------------------------------
    // M6.1 Per-Joint Exponential Dead Blending (Orangeduck Momentum-Preserving Cut Smoother)
    // & Core-Bone Read/Write Bridge for IMotionSynthesisBackend (Classic MM & Neural LMM)
    // ------------------------------------------------------------------------
    void resetDeadBlend();
    void triggerDeadBlend(float halflifeSec = 0.12f, float durationSec = 0.28f);
    void applyDeadBlendAndTrackVelocity(float dtSeconds, bool enableDeadBlend, bool validVelocityHistory);
    CharacterOzzDeadBlendStatus deadBlendStatus() const;

    void writeCoreBoneLocalTrs(
        std::span<const uint16_t> rigBoneIndices,
        std::span<const AnimDecomposedTrs> coreTrs);
    void readCoreBoneLocalTrs(
        std::span<const uint16_t> rigBoneIndices,
        std::vector<AnimDecomposedTrs>& outCoreTrs) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
