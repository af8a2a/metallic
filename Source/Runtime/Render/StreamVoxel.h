#pragma once

#include "Runtime/Render/Core/StreamVoxelParameters.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace metallic::scene {
class MeshletStreamAsset;
}

namespace metallic::render {

// ============================================================================
// StreamVoxelRuntime — UE6 Nanite Voxels (4x4x4 Brick) Host Manager
// ============================================================================
// Manages immutable 4x4x4 occupancy Brick clusters & compact per-voxel shading
// attributes, plus a 3-slot host-upload ring buffer of StreamVoxelInstance
// headers (preserving currWorld / prevWorld for exact temporal Motion Vectors).
class StreamVoxelRuntime {
public:
    static constexpr uint32_t kRingSlots = 3u;

    StreamVoxelRuntime() = default;
    ~StreamVoxelRuntime() = default;

    StreamVoxelRuntime(const StreamVoxelRuntime&) = delete;
    StreamVoxelRuntime& operator=(const StreamVoxelRuntime&) = delete;

    // Uploads immutable VoxelCluster, 20 B Brick, and 16 B Attribute buffers.
    Result<> setDefinitions(
        Device& device,
        std::span<const StreamVoxelCluster> clusters,
        std::span<const StreamVoxelBrick> bricks,
        std::span<const StreamVoxelAttribute> attributes,
        std::string& log);

    // One-shot loader that hydrates baked Nanite Voxels directly from a cooked .meshstream.bin.
    Result<> loadFromAsset(
        Device& device,
        const scene::MeshletStreamAsset& asset,
        std::string& log);

    // Allocates the 3-slot host-upload ring buffer for placed StreamVoxelInstance records.
    Result<> initializeInstances(
        Device& device,
        uint32_t maxInstances,
        std::string& log);

    // Advances the instance ring slot and shifts currWorld -> prevWorld for temporal MV.
    void beginFrame(bool resetHistory = false);

    // Updates a single placed Voxel instance (column-major world0..3 basis).
    Result<> setInstance(
        uint32_t slot,
        uint32_t clusterIndex,
        uint32_t materialOverrideIndex,
        const float (&world0)[4],
        const float (&world1)[4],
        const float (&world2)[4],
        const float (&world3)[4],
        bool visible = true);

    // Flushes the current ring slot of StreamVoxelInstance headers to GPU-visible memory.
    Result<> upload(std::string& log);

    StreamVoxelBindingView bindingView() const;
    bool hasDefinitions() const { return clusterCount_ > 0u && brickCount_ > 0u && attributeCount_ > 0u; }
    uint32_t activeInstanceCount() const { return activeInstanceCount_; }
    uint64_t revision() const { return uploadRevision_; }

    void clear();

private:
    std::unique_ptr<Buffer> clustersBuffer_;
    std::unique_ptr<Buffer> bricksBuffer_;
    std::unique_ptr<Buffer> attributesBuffer_;
    std::unique_ptr<Buffer> coverageBuffer_;
    std::array<std::unique_ptr<Buffer>, kRingSlots> instancesRing_{};

    uint32_t clusterCount_ = 0u;
    uint32_t brickCount_ = 0u;
    uint32_t attributeCount_ = 0u;
    uint32_t maxInstances_ = 0u;
    uint32_t activeInstanceCount_ = 0u;
    uint32_t ringSlot_ = 0u;
    bool hasPreviousFrame_ = false;
    uint64_t uploadRevision_ = 0u;
    uint64_t definitionsRevision_ = 0u;

    std::vector<StreamVoxelCluster> cpuClusters_;
    std::vector<StreamVoxelInstance> cpuInstances_;
    std::vector<uint8_t> hadPreviousMask_;
    float boundsMin_[3] = {};
    float boundsMax_[3] = {};
    bool boundsValid_ = false;
};

// CPU packing utilities matching StreamVoxelDDA.slang & UE6 NaniteDataDecode.ush.
uint32_t packStreamVoxelNormal(float nx, float ny, float nz);
uint32_t packStreamVoxelUV(float u, float v);
uint64_t reverseBits64(uint64_t forwardOccupancyMask);
uint32_t cpuStreamVoxelPrefixSum64(uint64_t reverseOccupancyMask, uint32_t voxelLocalIndex);

// Builds a UE6-compatible 20 B StreamVoxelBrick from a forward 64-bit occupancy mask
// (bit = x + y*4 + z*16), brick grid start position (signed 19-bit), brick extent (1..4),
// local attribute offset (0..65535), and optional bone index.
StreamVoxelBrick packStreamVoxelBrick(
    uint64_t forwardOccupancyMask,
    int32_t startX, int32_t startY, int32_t startZ,
    uint32_t maxX, uint32_t maxY, uint32_t maxZ,
    uint32_t vertOffset,
    uint32_t boneIndex = 0u);

// Convenience CPU voxelizer: converts a dense 3D voxel list into packed 4x4x4 Bricks + Attributes.
struct StreamVoxelSample {
    int32_t gx = 0;
    int32_t gy = 0;
    int32_t gz = 0;
    float nx = 0.0f;
    float ny = 1.0f;
    float nz = 0.0f;
    float u = 0.0f;
    float v = 0.0f;
    uint32_t materialIndex = METALLIC_STREAM_VOXEL_INVALID_INDEX;
};

StreamVoxelCluster buildStreamVoxelClusterFromSamples(
    std::span<const StreamVoxelSample> samples,
    float voxelSize,
    uint32_t defaultMaterialIndex,
    std::vector<StreamVoxelBrick>& ioBricks,
    std::vector<StreamVoxelAttribute>& ioAttributes);

} // namespace metallic::render
