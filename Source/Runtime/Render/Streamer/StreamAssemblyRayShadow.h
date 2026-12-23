#pragma once

#include "Runtime/Render/Core/StreamAssemblyParameters.h"
#include "Runtime/Render/GAPI/RHITypes.h"

#include <cstdint>
#include <memory>
#include <string>

namespace metallic::render {

class ResourceRegistry;

struct StreamAssemblyExpandedInstanceInputs {
    Buffer* staticInstances = nullptr;
    Buffer* primitives = nullptr;
    uint32_t staticInstancesHandle = UINT32_MAX;
    uint32_t primitivesHandle = UINT32_MAX;
    uint32_t staticInstanceCount = 0u;
    uint32_t primitiveCount = 0u;
    StreamAssemblyBindingView assembly{};
};

struct StreamAssemblyTLASInputs {
    Buffer* fallbackBlasAddresses = nullptr;
    Buffer* tlasInstances = nullptr;
    uint32_t fallbackBlasAddressesHandle = UINT32_MAX;
    uint32_t gpuSceneInstancesHandle = UINT32_MAX;
    uint32_t tlasInstancesHandle = UINT32_MAX;
    uint32_t staticInstanceCount = 0u;
    uint32_t primitiveCount = 0u;
    uint32_t slotCount = 0u;
};

// GPU compute builder that expands Nanite Assembly base & part slots into a unified
// StreamInstance[] buffer (for VSM dynamic shadows & RT hit decoding) and emits
// shared-static-BLAS TLAS instances (zero extra CLAS/BLAS duplication per part).
class StreamAssemblyRayShadow {
public:
    StreamAssemblyRayShadow();
    ~StreamAssemblyRayShadow();

    Result<> initialize(Device& device, std::shared_ptr<ResourceRegistry> registry, std::string& log);

    // Ensures expandedInstanceBuffer_ is allocated on host before descriptors or VSM/RT views bind it.
    Result<> ensureCapacity(uint32_t totalInstances, std::string& log);

    // Ensures expandedInstanceBuffer_ holds at least totalInstances and dispatches Phase 0.
    Result<> recordBuildExpandedInstances(
        CommandBuffer& commands,
        const StreamAssemblyExpandedInstanceInputs& inputs,
        std::string& log);

    // Dispatches Phase 1 to append shared-static-BLAS TLAS instances after static instances.
    Result<> recordEmitTLASInstances(
        CommandBuffer& commands,
        const StreamAssemblyTLASInputs& inputs,
        std::string& log);

    Buffer* expandedInstancesBuffer() const;
    uint32_t expandedInstanceCapacity() const;
    uint32_t expandedInstanceCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
