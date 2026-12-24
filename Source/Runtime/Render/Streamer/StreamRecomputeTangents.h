#pragma once

#include "Runtime/Render/Core/StreamSkinningParameters.h"
#include "Runtime/Render/GAPI/RHITypes.h"
#include "../../../../Shaders/Interop/StreamRecomputeTangents.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

class Buffer;
class CommandBuffer;
class Device;
class ResourceRegistry;

struct StreamRecomputeTangentsInputs {
    Buffer* visibleRecords = nullptr;
    Buffer* activeHeader = nullptr;
    Buffer* activeGroups = nullptr;
    Buffer* pageBuffer = nullptr;
    Buffer* pageTable = nullptr;
    Buffer* streamParams = nullptr;
    StreamSkinningBindingView skinning{};
    uint32_t visibleRecordCapacity = 0u;
    bool collectStats = true;
};

// GPU pipeline implementing UE6 NaniteRecomputeTangents (AfterVisBuffer):
// allocates normal ranges only for visible deforming clusters, computes angle-weighted
// rest & skinned face normals in LDS, welds cluster boundaries/seams via a 64-bit
// atomic Weld Hash, and publishes packed 16x2 octahedral normals for Deferred shading.
class StreamRecomputeTangents {
public:
    StreamRecomputeTangents();
    ~StreamRecomputeTangents();

    Result<> initialize(
        Device& device,
        std::shared_ptr<ResourceRegistry> registry,
        uint32_t maxClusters,
        uint32_t maxVertices,
        uint32_t maxWeldHashSlots,
        std::string& log);

    Result<> recordRecompute(
        CommandBuffer& commands,
        const StreamRecomputeTangentsInputs& inputs,
        std::string& log);

    Buffer* recordOffsetsBuffer() const;
    Buffer* recomputedNormalsBuffer() const;
    Buffer* stateBuffer() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
