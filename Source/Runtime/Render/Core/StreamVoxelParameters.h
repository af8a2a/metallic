#pragma once

#include "../../../../Shaders/Interop/StreamVoxel.h"

#include <cstdint>

namespace metallic::render {

class Buffer;

// Non-owning GPU binding view for UE6-style Nanite Voxel 4x4x4 Brick clusters and
// placed Voxel instances attached to a MeshletStreamRuntime.
struct StreamVoxelBindingView {
    Buffer* clusters = nullptr;    // StructuredBuffer<StreamVoxelCluster>
    Buffer* bricks = nullptr;      // StructuredBuffer<StreamVoxelBrick> (20 B/brick)
    Buffer* attributes = nullptr;  // StructuredBuffer<StreamVoxelAttribute> (16 B/occupied voxel)
    Buffer* coverage = nullptr;    // Optional StructuredBuffer<uint32_t> packed u8 coverage (4 voxels/uint32, 16x smaller than attributes)
    Buffer* instances = nullptr;   // StructuredBuffer<StreamVoxelInstance> (optional if only Assembly proxies)
    uint32_t clusterCount = 0u;
    uint32_t brickCount = 0u;
    uint32_t attributeCount = 0u;
    uint32_t instanceCount = 0u;
    uint64_t revision = 0u;
    uint64_t definitionsRevision = 0u;
    const StreamVoxelCluster* cpuClusters = nullptr;
    float boundsMin[3] = {};
    float boundsMax[3] = {};
    bool boundsValid = false;

    // Valid as long as voxel brick definitions exist (even when instanceCount == 0
    // and only dynamic Assembly far-LOD proxies reference the clusters!).
    bool hasDefinitions() const
    {
        return clusters != nullptr && bricks != nullptr && attributes != nullptr &&
            clusterCount > 0u && brickCount > 0u && attributeCount > 0u;
    }

    bool valid() const
    {
        return hasDefinitions() && (instances != nullptr && instanceCount > 0u);
    }
};

} // namespace metallic::render
