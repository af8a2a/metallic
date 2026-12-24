#pragma once

#include "Runtime/Render/Core/StreamSkinningParameters.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace metallic::render {

// Pack a row-major 3x4 affine skinning matrix (W * IBM) into LBS rows plus
// exact unit dual quaternion (dqReal, dqDual) for artifact-free DQS evaluation.
StreamSkinningBone packStreamSkinningBone(
    const float (&row0)[4],
    const float (&row1)[4],
    const float (&row2)[4]);

StreamSkinningBone makeIdentityStreamSkinningBone();

StreamSkinningBone makeAxisAngleStreamSkinningBone(
    float tx, float ty, float tz,
    float axisX, float axisY, float axisZ,
    float angleRadians);

// Normalize 4 vertex weights and quantize to unorm16 with exact sum == 65535.
StreamSkinningVertexWeight packStreamSkinningWeight(
    const uint16_t (&joints)[4],
    const float (&weights)[4]);

// Pipeline-native Nanite/Stream skinning & procedural-deform runtime.
// Keeps MeshletStreamRuntime::pageBuffer_ 100% immutable (rest-pose geometry)
// while allowing arbitrary N crowd instances or wind-animated foliage instances
// sharing one streamed mesh asset to evaluate independent poses and exact
// per-pixel temporal motion vectors on the fly.
class StreamSkinningRuntime final
{
public:
    static constexpr uint32_t kRingSlots = 3u;

    Result<> initialize(Device& device, uint32_t maxInstances, uint32_t maxBonesPerFrame, std::string& log);

    // Upload shared read-only per-page skinning weights once (indexed by pageIndex
    // -> baseVertex + pageVertexIndex). Optional for procedural-wind-only scenes.
    Result<> setPageWeights(
        Device& device,
        uint32_t pageCount,
        std::span<const uint32_t> pageTable,
        std::span<const StreamSkinningVertexWeight> weights,
        std::string& log);

    // Advance ring slot before authoring a frame's per-instance headers and bones.
    // Preserves previous frame's bone slice in-place for zero-copy motion vectors.
    void beginFrame(bool resetHistory = false);

    // Bind a skeletal bone palette slice for one gpuSceneInstanceIndex in the current frame.
    Result<> setInstanceBones(
        uint32_t gpuSceneInstanceIndex,
        uint32_t boneOffset,
        std::span<const StreamSkinningBone> bones,
        bool useDualQuaternion,
        float boundsPadding);

    // Enable or update procedural height-weighted wind sway for one gpuSceneInstanceIndex.
    // Can be used standalone (no bone/weight buffers needed) or layered on top of skeletal bones.
    Result<> setInstanceProceduralWind(
        uint32_t gpuSceneInstanceIndex,
        float windPhase,
        float prevWindPhase,
        float windStrength,
        float boundsPadding);

    // Mark an instance rigid (unskinned).
    Result<> clearInstance(uint32_t gpuSceneInstanceIndex);

    // Enable or disable UE6-style Nanite Recompute Tangents for one gpuSceneInstanceIndex.
    // Relative mode (absoluteMode=false) rotates imported normals by the rest->skinned face
    // normal delta; Absolute mode uses the recomputed skinned geometric normal directly.
    Result<> setInstanceRecomputeTangents(
        uint32_t gpuSceneInstanceIndex,
        bool enable,
        bool absoluteMode = false);

    // Flush current frame's headers and bone slice to GPU host-upload storage buffers.
    Result<> upload(std::string& log);

    StreamSkinningBindingView bindingView() const;
    bool initialized() const { return maxInstances_ != 0u; }
    uint32_t maxInstances() const { return maxInstances_; }
    uint32_t maxBonesPerFrame() const { return maxBonesPerFrame_; }
    void clear();

private:
    uint32_t maxInstances_ = 0u;
    uint32_t maxBonesPerFrame_ = 0u;
    uint32_t bonesPerSlot_ = 0u;
    uint32_t ringSlot_ = 0u;
    uint32_t prevRingSlot_ = 0u;
    bool hasPreviousFrame_ = false;
    bool bonesDirty_ = false;
    bool hasRecomputeTangents_ = false;
    float maxBoundsPadding_ = 0.0f;
    uint64_t uploadRevision_ = 0u;

    std::vector<StreamSkinningInstanceHeader> cpuInstances_;
    std::vector<uint8_t> prevActiveMask_;
    std::vector<uint8_t> currActiveMask_;
    std::vector<uint32_t> prevBoneOffsets_;
    std::vector<StreamSkinningBone> cpuBones_;

    std::array<std::unique_ptr<Buffer>, kRingSlots> instancesRing_;
    std::unique_ptr<Buffer> bonesBuffer_;
    std::unique_ptr<Buffer> weightsBuffer_;
    std::unique_ptr<Buffer> pageTableBuffer_;
};

} // namespace metallic::render
