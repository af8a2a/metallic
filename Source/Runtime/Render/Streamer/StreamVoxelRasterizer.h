#pragma once

#include "Runtime/Render/Core/StreamVoxelParameters.h"
#include "Runtime/Render/GAPI/RHITypes.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

class ResourceRegistry;

struct StreamVoxelRasterInputs {
    Buffer* pixelBuffer = nullptr;
    Buffer* viewConstantsBuffer = nullptr;
    Buffer* hzbBuffer = nullptr;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t hzbMipCount = 0u;
    StreamVoxelBindingView voxel{};
    bool hasAssemblyVoxelProxies = false;
};

// GPU software rasterizer for UE6-style Nanite Voxels (4x4x4 64-bit Occupancy Bricks).
// Owns the per-frame StreamVoxelVisibleBrick[] table, dynamic Assembly far-LOD proxy queue,
// and rasterization telemetry buffer, writing voxel hits directly into VisibilityHybridRasterizer's
// 64-bit depth+visibility pixel buffer for unified Z-merge and OpenPBR Deferred Shading.
class StreamVoxelRasterizer {
public:
    StreamVoxelRasterizer();
    ~StreamVoxelRasterizer();

    Result<> initialize(
        Device& device,
        std::shared_ptr<ResourceRegistry> registry,
        uint32_t maxVisibleBricks,
        uint32_t maxDynamicAssemblyProxies,
        std::string& log);

    // Resets assemblyVoxelProxies counter before StreamAssemblyExpand appends far-LOD proxies.
    Result<> recordResetAssemblyProxies(CommandBuffer& commands, std::string& log);

    // Rasterizes explicit StreamVoxelInstance[] and any dynamic Assembly Voxel Proxies into pixelBuffer.
    Result<> recordRasterize(CommandBuffer& commands, const StreamVoxelRasterInputs& inputs, std::string& log);

    Buffer* visibleBricksBuffer() const;
    Buffer* dynamicInstancesBuffer() const;
    Buffer* statsBuffer() const;
    Buffer* proxyStatsBuffer() const;
    uint32_t dynamicInstanceCapacity() const;
    uint32_t visibleBrickCapacity() const;
    uint32_t dynamicInstancesHandle() const;
    uint32_t statsHandle() const;
    uint32_t proxyStatsHandle() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
