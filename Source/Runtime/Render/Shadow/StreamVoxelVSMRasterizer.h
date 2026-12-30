#pragma once

#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCasters.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

class ResourceRegistry;

struct StreamVoxelVSMInputs {
    VirtualShadowMapVoxelCasters voxels;
    Buffer* projections = nullptr;
    Buffer* pages = nullptr;
    Buffer* statistics = nullptr;
    Buffer* owners = nullptr;
    uint32_t pageHierarchyOffset = 0u;
    uint32_t pageHierarchyLevelWords = 0u;
    uint32_t clipmapCount = 0u;
    uint32_t virtualPagesPerAxis = 0u;
    uint32_t physicalPagesX = 0u;
    uint32_t physicalPagesY = 0u;
    uint32_t physicalPageCount = 0u;
    uint32_t pageSize = 0u;
    uint32_t totalPages = 0u;
    uint32_t dirtyBitMask = 2u; // bit 1 = dynamic dirty, bit 3 = static dirty
    bool sharedPhysicalPool = false;
};

// GPU 4x4x4 Nanite Voxel Brick shadow caster for VirtualShadowMaps.
// Stage 1 (recordBuildWork, Compute) builds per-dirty-page Brick quads before VSM beginRendering.
// Stage 2 (recordDraw, Mesh+Fragment) merges voxel DDA depth directly into VSM's active D32_SFLOAT
// depth attachment via hardware CompareOp::GreaterEqual with zero extra atlas memory.
class StreamVoxelVSMRasterizer {
public:
    StreamVoxelVSMRasterizer();
    ~StreamVoxelVSMRasterizer();

    StreamVoxelVSMRasterizer(const StreamVoxelVSMRasterizer&) = delete;
    StreamVoxelVSMRasterizer& operator=(const StreamVoxelVSMRasterizer&) = delete;

    Result<> initialize(
        Device& device,
        std::shared_ptr<ResourceRegistry> registry,
        bool sharedPhysicalPool,
        uint32_t maxWorkQuads,
        std::string& log);

    Result<> recordBuildWork(
        CommandBuffer& commands,
        const StreamVoxelVSMInputs& inputs,
        std::string& log);

    Result<> recordDraw(
        CommandBuffer& commands,
        const StreamVoxelVSMInputs& inputs,
        std::string& log);

    Buffer* drawIndirectBuffer() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
