#pragma once

#include "Runtime/Render/Core/StreamSkinningParameters.h"
#include "Runtime/Render/GAPI/RHITypes.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::scene { class MeshletStreamAsset; }
namespace metallic::render {

class ResourceRegistry;

struct StreamCLASSkinningInputs {
    Buffer* pages = nullptr;
    Buffer* pageTable = nullptr;
    Buffer* instances = nullptr;
    Buffer* primitives = nullptr;
    Buffer* groups = nullptr;
    Buffer* params = nullptr;
    Buffer* representations = nullptr;
    Buffer* representationGroups = nullptr;
    Buffer* representationState = nullptr;
    Buffer* blasHeader = nullptr;
    Buffer* tlasInstances = nullptr;
    uint32_t pageDescriptor = 0;
    uint32_t pageTableDescriptor = 0;
    StreamSkinningBindingView skinning{};
    uint64_t skinningRevision = 0;
};

// Per-frame GPU-driven dynamic CLAS + BLAS builder for pipeline-native skinned and
// procedural-wind instances on immutable MeshletStream pages. Mirrors StreamCLASTessellation's
// ordered AS lifetime and publishes deformed BLAS addresses directly into tlasInstances without
// mutating pageBuffer_ or touching rigid instances' static CLAS.
class StreamCLASSkinning {
public:
    StreamCLASSkinning();
    ~StreamCLASSkinning();

    Result<> initialize(Device& device, std::shared_ptr<ResourceRegistry> registry,
        const scene::MeshletStreamAsset& asset, std::string& log);

    Result<> record(CommandBuffer& commands, const StreamCLASSkinningInputs& inputs, std::string& log);
    Result<> publish(CommandBuffer& commands);

    uint32_t instanceCapacity() const;
    uint32_t clusterCapacity() const;
    uint32_t vertexCapacity() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
