#pragma once

#include "Runtime/Render/Core/StreamVoxelParameters.h"
#include "Runtime/Render/GAPI/RHITypes.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

class Buffer;
class CommandBuffer;
class Device;
class ResourceRegistry;

struct StreamVoxelRayTracingInputs {
    StreamVoxelBindingView voxel{};
    Buffer* dynamicInstances = nullptr;
    Buffer* voxelStats = nullptr;
    uint32_t dynamicInstanceCapacity = 0u;
    uint32_t tlasDynamicSlotCount = 0u;
    Buffer* tlasInstances = nullptr;
    uint32_t tlasInstancesHandle = UINT32_MAX;
    uint32_t tlasStaticBaseOffset = 0u;
    uint32_t tlasDynamicBaseOffset = 0u;
    uint32_t tlasInstanceMask = 0x09u; // Opaque (0x01) | CastShadow (0x08)
    Buffer* blasHeader = nullptr;
    uint32_t blasHeaderHandle = UINT32_MAX;
    uint64_t streamVoxelRevision = 0u;
};

// Manages shared per-cluster Procedural AABB BLASes (VK_GEOMETRY_TYPE_AABBS_KHR),
// dynamic TLAS instance emission, and blasHeader BDA sidecar publication for
// UE6-style 4x4x4 Nanite Voxel Bricks.
class StreamVoxelRayTracing {
public:
    StreamVoxelRayTracing();
    ~StreamVoxelRayTracing();

    Result<> initialize(Device& device, std::shared_ptr<ResourceRegistry> registry, std::string& log);

    // Builds/reuses per-cluster AABB BLASes (only when voxel definitions change),
    // emits TLAS instances into inputs.tlasInstances, and publishes (or clears) the
    // StreamVoxelRayGeometry BDA sidecar in inputs.blasHeader[40..43].
    Result<> recordBuildAndPublish(
        CommandBuffer& commands,
        const StreamVoxelRayTracingInputs& inputs,
        std::string& log);

    uint32_t builtClusterBlasCount() const;
    uint64_t blasBuildCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
