#pragma once

#include "Runtime/Render/Core/CharacterAnimationClip.h"
#include "Runtime/Render/GAPI/RHIResult.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace metallic::render {

// ============================================================================
// M5.1 ozz-animation Runtime & Offline Builder Bridge
//   - Manages an ozz::animation::Skeleton built from stable base XPMSSE bones
//     (or loaded natively from a standard .ozz skeleton archive), keeping
//     outfit-specific custom SMP bones cleanly decoupled downstream.
//   - Supports native .ozz animation archives AND automatic offline conversion,
//     AnimationOptimizer compression, and sibling .ozz disk caching from
//     existing Skyrim .mcanim.bin clips.
//   - Executes 4-wide SIMD SamplingJob, BlendingJob, and LocalToModelJob
//     (full skeleton and fast DFS subtree updates) with zero per-frame heap
//     allocations.
// ============================================================================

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
    uint64_t totalSourceBytes = 0u;
    uint64_t totalOzzBytes = 0u;
    std::string skeletonCachePath;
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

    // Ensure a runtime ozz::animation::Animation exists for a loaded .mcanim.bin clip:
    //   1) Returns cached handle if already resident in memory.
    //   2) Loads sibling <stem>.ozz if present, up-to-date, and matching skeleton track count.
    //   3) Otherwise converts Rest-Relative tracks -> absolute Local TRS, runs
    //      ozz::animation::offline::AnimationOptimizer + AnimationBuilder, and saves <stem>.ozz.
    Result<uint32_t> ensureClipFromMcAnim(
        const CharacterAnimationClip& clip,
        const std::vector<CharacterOzzBoneDesc>& baseBones,
        std::string* outError = nullptr);

    // Load a native standard .ozz animation archive (e.g., from gltf2ozz / fbx2ozz / cached .ozz).
    Result<uint32_t> loadNativeOzzClip(
        const std::filesystem::path& ozzPath,
        std::string* outError = nullptr);

    const CharacterOzzClipStats* clipStats(uint32_t clipId) const;
    float clipDuration(uint32_t clipId) const;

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

    // Snapshot capture & SoA BlendingJob cross-fade (eliminates mat4 <-> TRS decomposition)
    void captureSnapshotFromWorking();
    void captureSnapshotFromLocalMats(const std::vector<float4x4>& rigLocalMats);
    bool hasSnapshot() const;
    void clearSnapshot();
    bool blendFromSnapshotToWorking(float alpha);

    // O(1) per-bone SoA lane mutators for procedural breathing, COM shift, root yaw, Leg IK, and Head Gaze
    void postMultiplyLocalRotQuat(int32_t rigBoneIdx, const AnimQuat& deltaLocalQuat);
    void postMultiplyLocalRotMat3(int32_t rigBoneIdx, const float4x4& deltaLocalMat);
    void addLocalTranslation(int32_t rigBoneIdx, const float3& deltaLocalPos);

    // Frame-to-frame XPMSSE max angular step (degrees) directly from SoA quaternions
    float computeMaxBoneStepDegAndUpdatePrev(bool validPrev);

    // LocalToModelJob across full skeleton -> scatters into outWorldMats[0 .. baseBoneCount-1]
    bool runLocalToModel(std::vector<float4x4>& outWorldMats);

    // LocalToModelJob restricted to DFS subtree of rootRigBoneIdx -> updates only affected joints
    bool runLocalToModelSubtree(int32_t rootRigBoneIdx, std::vector<float4x4>& inOutWorldMats);

    // Optional debug / interop unpack from SoA workingLocal_ to rig local 4x4 matrices
    void exportWorkingToLocalMats(std::vector<float4x4>& outRigLocalMats) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
