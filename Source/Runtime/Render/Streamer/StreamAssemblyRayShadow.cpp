#include "Runtime/Render/Streamer/StreamAssemblyRayShadow.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"

#include <algorithm>
#include <vector>

namespace metallic::render {

struct StreamAssemblyRayShadow::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;
    std::unique_ptr<ShaderModule> shader;
    std::unique_ptr<ComputePipeline> pipeline;
    std::unique_ptr<Buffer> expandedInstances;
    ResourceLease expandedInstancesLease;
    std::vector<std::unique_ptr<Buffer>> retiredBuffers;
    std::vector<ResourceLease> retiredLeases;
    uint32_t instanceCapacity = 0u;
    uint32_t activeCount = 0u;
};

StreamAssemblyRayShadow::StreamAssemblyRayShadow() : impl_(std::make_unique<Impl>()) {}
StreamAssemblyRayShadow::~StreamAssemblyRayShadow() = default;

Result<> StreamAssemblyRayShadow::initialize(
    Device& device,
    std::shared_ptr<ResourceRegistry> registry,
    std::string& log)
{
    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);

    ShaderCompileResult compiled;
    auto result = ShaderRegistry::instance().getShader({
        .moduleName = "Features/GPUDriven/StreamAssemblyRayShadow",
        .entryPointName = "streamAssemblyRayShadowMain",
        .searchPath = PROJECT_SOURCE_DIR "/Shaders",
    }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
    if (!result) {
        log = compiled.diagnostics;
        return result;
    }
    result = ShaderRegistry::instance().getShaderModule(device, {
        .spirv = compiled.spirv,
        .debugName = "StreamAssemblyRayShadow.streamAssemblyRayShadowMain",
    }).transform([&](auto value) { p.shader = std::move(value); });
    if (result) {
        result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {p.shader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamAssemblyRayShadowPush),
        }).transform([&](auto value) { p.pipeline = std::move(value); });
    }
    if (!result) {
        log = "StreamAssemblyRayShadow: failed to create compute pipeline";
    }
    return result;
}

Result<> StreamAssemblyRayShadow::ensureCapacity(uint32_t totalInstances, std::string& log)
{
    auto& p = *impl_;
    if (p.device == nullptr || p.registry == nullptr || totalInstances == 0u) {
        return {};
    }
    if (p.expandedInstances != nullptr && totalInstances <= p.instanceCapacity) {
        return {};
    }
    uint32_t nextCap = std::max(p.instanceCapacity, 256u);
    while (nextCap < totalInstances) { nextCap *= 2u; }
    auto created = p.device->createBuffer({
        .size = static_cast<uint64_t>(nextCap) * sizeof(MeshletStreamGPUInstance),
        .structureStride = sizeof(MeshletStreamGPUInstance),
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!created) {
        log = "StreamAssemblyRayShadow: failed to allocate expanded StreamInstance buffer";
        return makeError(created.error());
    }
    auto lease = p.registry->storageBuffer(**created);
    if (!lease) {
        log = "StreamAssemblyRayShadow: failed to register expanded StreamInstance lease";
        return makeError(lease.error());
    }
    if (p.expandedInstances) {
        p.retiredBuffers.push_back(std::move(p.expandedInstances));
    }
    if (p.expandedInstancesLease.valid()) {
        p.retiredLeases.push_back(std::move(p.expandedInstancesLease));
    }
    p.expandedInstances = std::move(*created);
    p.expandedInstancesLease = std::move(*lease);
    p.instanceCapacity = nextCap;
    return {};
}

Result<> StreamAssemblyRayShadow::recordBuildExpandedInstances(
    CommandBuffer& commands,
    const StreamAssemblyExpandedInstanceInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.device == nullptr || p.registry == nullptr || p.pipeline == nullptr ||
        inputs.staticInstances == nullptr || inputs.primitives == nullptr ||
        !inputs.assembly.valid() || inputs.assembly.slots == nullptr || inputs.assembly.slotCount == 0u) {
        return {};
    }

    const uint32_t totalCount = inputs.staticInstanceCount + inputs.assembly.slotCount;
    if (auto r = ensureCapacity(totalCount, log); !r) {
        return r;
    }
    p.activeCount = totalCount;

    std::vector<ResourceLease> tempLeases;
    tempLeases.push_back(p.expandedInstancesLease);
    auto bindBuf = [&](Buffer* buf, uint32_t& outHandle) -> Result<> {
        if (buf == nullptr) { outHandle = UINT32_MAX; return {}; }
        auto lease = p.registry->storageBuffer(*buf);
        if (!lease) { return makeError(lease.error()); }
        outHandle = lease->shaderIndex();
        tempLeases.push_back(std::move(*lease));
        return {};
    };

    StreamAssemblyRayShadowPush push{};
    if (auto r = bindBuf(inputs.assembly.assemblies, push.assembliesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.assembly.parts, push.partsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.assembly.boneInfluences, push.boneInfluencesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.assembly.instances, push.assemblyInstancesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.assembly.skinBones, push.skinBonesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.assembly.slots, push.slotsBuffer); !r) { return r; }
    push.staticInstancesBuffer = inputs.staticInstancesHandle;
    push.expandedInstancesBuffer = p.expandedInstancesLease.shaderIndex();
    push.primitivesBuffer = inputs.primitivesHandle;
    push.fallbackBlasAddressesBuffer = UINT32_MAX;
    push.gpuSceneInstancesBuffer = UINT32_MAX;
    push.tlasInstancesBuffer = UINT32_MAX;
    push.assemblyCount = inputs.assembly.assemblyCount;
    push.partCount = inputs.assembly.partCount;
    push.boneInfluenceCount = inputs.assembly.boneInfluenceCount;
    push.assemblyInstanceCount = inputs.assembly.instanceCount;
    push.skinBoneCount = inputs.assembly.skinBoneCount;
    push.staticInstanceCount = inputs.staticInstanceCount;
    push.slotCount = inputs.assembly.slotCount;
    push.primitiveCount = inputs.primitiveCount;
    push.phase = 0u;

    auto* frameCtx = RenderFrameContext::from(commands);
    for (Buffer* buf : {inputs.assembly.assemblies, inputs.assembly.parts, inputs.assembly.boneInfluences,
            inputs.assembly.instances, inputs.assembly.skinBones, inputs.assembly.slots, p.expandedInstances.get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }
    if (auto r = p.registry->bind(commands, tempLeases); !r) {
        log = "StreamAssemblyRayShadow: failed to bind descriptor leases";
        return r;
    }

    commands.hostWriteBarrier();
    if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch((totalCount + 63u) / 64u, 1u, 1u); !r) { return r; }

    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

Result<> StreamAssemblyRayShadow::recordEmitTLASInstances(
    CommandBuffer& commands,
    const StreamAssemblyTLASInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.device == nullptr || p.registry == nullptr || p.pipeline == nullptr ||
        p.expandedInstances == nullptr || inputs.tlasInstances == nullptr ||
        inputs.fallbackBlasAddresses == nullptr || inputs.slotCount == 0u) {
        return {};
    }

    StreamAssemblyRayShadowPush push{};
    push.assembliesBuffer = UINT32_MAX;
    push.partsBuffer = UINT32_MAX;
    push.boneInfluencesBuffer = UINT32_MAX;
    push.assemblyInstancesBuffer = UINT32_MAX;
    push.skinBonesBuffer = UINT32_MAX;
    push.slotsBuffer = UINT32_MAX;
    push.staticInstancesBuffer = UINT32_MAX;
    push.expandedInstancesBuffer = p.expandedInstancesLease.shaderIndex();
    push.primitivesBuffer = UINT32_MAX;
    push.fallbackBlasAddressesBuffer = inputs.fallbackBlasAddressesHandle;
    push.gpuSceneInstancesBuffer = inputs.gpuSceneInstancesHandle;
    push.tlasInstancesBuffer = inputs.tlasInstancesHandle;
    push.staticInstanceCount = inputs.staticInstanceCount;
    push.slotCount = inputs.slotCount;
    push.primitiveCount = inputs.primitiveCount;
    push.phase = 1u;

    std::vector<ResourceLease> leases{p.expandedInstancesLease};
    if (auto r = p.registry->bind(commands, leases); !r) { return r; }
    if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch((inputs.slotCount + 63u) / 64u, 1u, 1u); !r) { return r; }

    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::AccelerationStructureBuild | PipelineStageBits::ComputeShader |
            PipelineStageBits::RayTracingShader,
            AccessBits::ShaderRead | AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

Buffer* StreamAssemblyRayShadow::expandedInstancesBuffer() const
{
    return impl_->expandedInstances.get();
}

uint32_t StreamAssemblyRayShadow::expandedInstanceCapacity() const
{
    return impl_->instanceCapacity;
}

uint32_t StreamAssemblyRayShadow::expandedInstanceCount() const
{
    return impl_->activeCount;
}

} // namespace metallic::render
