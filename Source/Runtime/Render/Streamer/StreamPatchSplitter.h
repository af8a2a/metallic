#pragma once

#include "Runtime/Render/Core/StreamSkinningParameters.h"
#include "Runtime/Render/GAPI/RHITypes.h"
#include "../../../../Shaders/Interop/StreamPatchSplit.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

class Buffer;
class CommandBuffer;
class Device;
class ResourceRegistry;

struct StreamPatchSplitInputs {
    Buffer* visibleRecords = nullptr;
    Buffer* activeHeader = nullptr;
    Buffer* activeGroups = nullptr;
    Buffer* pageBuffer = nullptr;
    Buffer* pageTable = nullptr;
    Buffer* streamParams = nullptr;
    Buffer* gpuSceneInstances = nullptr;
    Buffer* tessellationBuffer = nullptr;
    Buffer* viewConstants = nullptr;
    Buffer* hzbBuffer = nullptr;
    StreamSkinningBindingView skinning{};
    uint32_t visibleRecordCapacity = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t hzbMipCount = 0u;
    uint32_t maxSplitDepth = 5u;
    uint32_t maxTessFactor = 8u;
    float targetEdgePixels = 4.0f;
    float softwareDiceMaxPatchPixels = 32.0f;
    bool enableFrustumCull = true;
    bool enableHzbCull = true;
    bool recordOccluded = true;
    bool applyConeBounds = true;
    bool seedFromOccluded = false;
};

// CPU reference helper mirroring UE6 NaniteSplit.usf::DisplaceBounds (Niessner & Loop 2021).
void cpuStreamPatchDisplaceBounds(
    const float (&coneCenter)[3],
    float coneCos,
    float displacementMin,
    float displacementMax,
    float (&boundsMin)[3],
    float (&boundsMax)[3]);

// GPU Ping-Pong recursive adaptive patch splitter with Niessner-Loop Cone Displacement
// Bounds and Per-Patch Frustum + Reverse-Z HZB occlusion culling (UE6 NaniteSplit.usf).
class StreamPatchSplitter {
public:
    StreamPatchSplitter();
    ~StreamPatchSplitter();

    Result<> initialize(
        Device& device,
        std::shared_ptr<ResourceRegistry> registry,
        uint32_t queueCapacity,
        uint32_t leafCapacity,
        uint32_t occludedCapacity,
        std::string& log);

    Result<> recordSplit(
        CommandBuffer& commands,
        const StreamPatchSplitInputs& inputs,
        std::string& log);

    Buffer* visibleLeavesBuffer() const;
    Buffer* occludedPatchesBuffer() const;
    Buffer* statsBuffer() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
