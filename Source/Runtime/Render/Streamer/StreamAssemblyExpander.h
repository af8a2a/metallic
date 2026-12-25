#pragma once

#include "Runtime/Render/Core/StreamAssemblyParameters.h"
#include "Runtime/Render/GAPI/RHITypes.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

class ResourceRegistry;

struct StreamAssemblyExpandInputs {
    Buffer* activeGroups = nullptr;
    Buffer* activeHeader = nullptr;
    Buffer* drawIndirect = nullptr;
    Buffer* primitives = nullptr;
    Buffer* groups = nullptr;
    Buffer* pageTable = nullptr;
    Buffer* params = nullptr;
    uint32_t activeGroupsHandle = UINT32_MAX;
    uint32_t activeHeaderHandle = UINT32_MAX;
    uint32_t drawIndirectHandle = UINT32_MAX;
    uint32_t primitivesHandle = UINT32_MAX;
    uint32_t groupsHandle = UINT32_MAX;
    uint32_t pageTableHandle = UINT32_MAX;
    uint32_t paramsHandle = UINT32_MAX;
    uint32_t pageRequestsHandle = UINT32_MAX;
    uint32_t voxelDynamicInstancesHandle = UINT32_MAX;
    uint32_t voxelStatsHandle = UINT32_MAX;
    uint32_t voxelDynamicInstanceCapacity = 0u;
    Buffer* voxelClusters = nullptr;
    uint32_t voxelClusterCount = 0u;
    uint32_t rasterBindingsHandle = UINT32_MAX;
    StreamAssemblyBindingView assembly{};
};

// GPU-driven two-level Nanite Assembly culling & ActiveGroup expansion pass.
// Owns the transient per-frame StreamAssemblyRuntimeTransform buffer (prevWorld0..3)
// consumed by VisibilityBufferSurfaceDecode.slang for exact temporal motion vectors.
class StreamAssemblyExpander {
public:
    StreamAssemblyExpander();
    ~StreamAssemblyExpander();

    Result<> initialize(Device& device, std::shared_ptr<ResourceRegistry> registry,
        uint32_t maxRuntimeTransforms, std::string& log);

    Result<> record(CommandBuffer& commands, const StreamAssemblyExpandInputs& inputs, std::string& log);
    Result<> recordLateRecovery(CommandBuffer& commands, const StreamAssemblyExpandInputs& inputs,
        bool publishDrawIndirect, std::string& log);

    Buffer* runtimeTransformsBuffer() const;
    Buffer* statsBuffer() const;
    uint32_t runtimeTransformCapacity() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
