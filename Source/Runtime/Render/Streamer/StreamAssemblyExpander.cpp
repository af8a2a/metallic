#include "Runtime/Render/Streamer/StreamAssemblyExpander.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <algorithm>
#include <vector>

namespace metallic::render {
namespace {

Result<> synchronizeAssemblyCompute(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect | PipelineStageBits::PreRasterization,
            AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

} // namespace

struct StreamAssemblyExpander::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;
    std::unique_ptr<ShaderModule> shader;
    std::unique_ptr<ComputePipeline> pipeline;
    std::unique_ptr<Buffer> runtimeTransforms;
    std::unique_ptr<Buffer> stats;
    std::unique_ptr<Buffer> occludedAssemblies;
    ResourceLease runtimeTransformsLease;
    ResourceLease statsLease;
    ResourceLease occludedAssembliesLease;
    uint32_t transformCapacity = 0u;
    uint32_t occludedCapacity = 0u;
};

StreamAssemblyExpander::StreamAssemblyExpander() : impl_(std::make_unique<Impl>()) {}
StreamAssemblyExpander::~StreamAssemblyExpander() = default;

Result<> StreamAssemblyExpander::initialize(Device& device, std::shared_ptr<ResourceRegistry> registry,
    uint32_t maxRuntimeTransforms, std::string& log)
{
    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);
    p.transformCapacity = std::clamp(maxRuntimeTransforms, 256u, 262144u);

    auto rtBuf = device.createBuffer({
        .size = uint64_t(p.transformCapacity) * sizeof(StreamAssemblyRuntimeTransform),
        .structureStride = sizeof(StreamAssemblyRuntimeTransform),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!rtBuf) {
        log = "StreamAssemblyExpander: failed to allocate runtimeTransforms buffer";
        return makeError(rtBuf.error());
    }
    auto statsBuf = device.createBuffer({
        .size = sizeof(StreamAssemblyExpandStats),
        .structureStride = sizeof(StreamAssemblyExpandStats),
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!statsBuf) {
        log = "StreamAssemblyExpander: failed to allocate stats buffer";
        return makeError(statsBuf.error());
    }
    p.runtimeTransforms = std::move(*rtBuf);
    p.stats = std::move(*statsBuf);
    p.occludedCapacity = 32768u;
    auto occBuf = device.createBuffer({
        .size = uint64_t(p.occludedCapacity + 4u) * sizeof(uint32_t),
        .structureStride = sizeof(uint32_t),
        .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!occBuf) {
        log = "StreamAssemblyExpander: failed to allocate occludedAssemblies buffer";
        return makeError(occBuf.error());
    }
    p.occludedAssemblies = std::move(*occBuf);

    auto rtLease = p.registry->storageBuffer(*p.runtimeTransforms);
    auto statsLease = p.registry->storageBuffer(*p.stats);
    auto occLease = p.registry->storageBuffer(*p.occludedAssemblies);
    if (!rtLease || !statsLease || !occLease) {
        log = "StreamAssemblyExpander: failed to register storage buffer leases";
        return makeError(!rtLease ? rtLease.error() : (!statsLease ? statsLease.error() : occLease.error()));
    }
    p.runtimeTransformsLease = std::move(*rtLease);
    p.statsLease = std::move(*statsLease);
    p.occludedAssembliesLease = std::move(*occLease);

    ShaderCompileResult compiled;
    auto result = ShaderRegistry::instance().getShader({
        .moduleName = "Features/GPUDriven/StreamAssemblyExpand",
        .entryPointName = "streamAssemblyExpandMain",
        .searchPath = PROJECT_SOURCE_DIR "/Shaders",
    }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
    if (!result) {
        log = compiled.diagnostics;
        return result;
    }
    result = ShaderRegistry::instance().getShaderModule(device, {
        .spirv = compiled.spirv,
        .debugName = "StreamAssemblyExpand.streamAssemblyExpandMain",
    }).transform([&](auto value) { p.shader = std::move(value); });
    if (result) {
        result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {p.shader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamAssemblyExpandPush),
        }).transform([&](auto value) { p.pipeline = std::move(value); });
    }
    return result;
}

Result<> StreamAssemblyExpander::record(
    CommandBuffer& commands, const StreamAssemblyExpandInputs& inputs, std::string& log)
{
    auto& p = *impl_;
    if (!p.pipeline || !inputs.assembly.valid()) {
        return {};
    }

    std::vector<ResourceLease> leases;
    leases.reserve(10);
    leases.push_back(p.runtimeTransformsLease);
    leases.push_back(p.statsLease);
    leases.push_back(p.occludedAssembliesLease);

    auto registerOpt = [&](Buffer* buf, uint32_t& outHandle) -> Result<> {
        outHandle = UINT32_MAX;
        if (buf == nullptr) { return {}; }
        auto lease = p.registry->storageBuffer(*buf);
        if (!lease) { return makeError(lease.error()); }
        outHandle = lease->shaderIndex();
        leases.push_back(std::move(*lease));
        return {};
    };

    StreamAssemblyExpandPush push{};
    push.runtimeTransformsBuffer = p.runtimeTransformsLease.shaderIndex();
    push.statsBuffer = p.statsLease.shaderIndex();
    push.activeGroupsBuffer = inputs.activeGroupsHandle;
    push.activeHeaderBuffer = inputs.activeHeaderHandle;
    push.drawIndirectBuffer = inputs.drawIndirectHandle;
    push.primitivesBuffer = inputs.primitivesHandle;
    push.groupsBuffer = inputs.groupsHandle;
    push.pageTableBuffer = inputs.pageTableHandle;
    push.paramsBuffer = inputs.paramsHandle;
    push.assemblyCount = inputs.assembly.assemblyCount;
    push.partCount = inputs.assembly.partCount;
    push.boneInfluenceCount = inputs.assembly.boneInfluenceCount;
    push.assemblyInstanceCount = inputs.assembly.instanceCount;
    push.skinBoneCount = inputs.assembly.skinBoneCount;
    push.runtimeTransformCapacity = p.transformCapacity;
    push.voxelDynamicInstancesBuffer = inputs.voxelDynamicInstancesHandle;
    push.voxelStatsBuffer = inputs.voxelStatsHandle;
    push.voxelDynamicInstanceCapacity = inputs.voxelDynamicInstanceCapacity;
    push.pageRequestsBuffer = inputs.pageRequestsHandle;
    push.voxelClusterCount = inputs.voxelClusterCount;
    push.rasterBindingsBuffer = inputs.rasterBindingsHandle;
    push.occludedAssembliesBuffer = p.occludedAssembliesLease.shaderIndex();
    push.occludedAssemblyCapacity = p.occludedCapacity;

    if (auto r = registerOpt(inputs.assembly.assemblies, push.assembliesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.parts, push.partsBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.boneInfluences, push.boneInfluencesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.instances, push.assemblyInstancesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.skinBones, push.skinBonesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.voxelClusters, push.voxelClustersBuffer); !r) { return r; }

    auto* frameCtx = RenderFrameContext::from(commands);
    for (Buffer* buf : {inputs.assembly.assemblies, inputs.assembly.parts, inputs.assembly.boneInfluences,
            inputs.assembly.instances, inputs.assembly.skinBones, inputs.voxelClusters,
            p.runtimeTransforms.get(), p.stats.get(), p.occludedAssemblies.get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }
    if (auto r = p.registry->bind(commands, leases); !r) {
        log = "StreamAssemblyExpander: failed to bind descriptor leases";
        return r;
    }

    commands.hostWriteBarrier();
    // Ensure preceding Emit writes to activeGroups/activeHeader are visible before Assembly append.
    if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }

    // Phase 0: Reset expansion counters, occluded list, and assemblyVoxelProxies in one dispatch.
    push.phase = 0u;
    if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }

    // Phase 1: Two-level GPU Assembly culling (Frustum + prev-frame HZB) + part transform/skinning + ActiveGroup emit.
    push.phase = 1u;
    const uint32_t x = std::min(inputs.assembly.instanceCount, 65535u);
    const uint32_t y = (inputs.assembly.instanceCount + x - 1u) / x;
    if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(x, y, 1u); !r) { return r; }
    if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }

    // Phase 2: Publish updated drawIndirect[0..1] and Phase 3 occluded indirect dispatch args.
    push.phase = 2u;
    if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    return synchronizeAssemblyCompute(commands);
}

Result<> StreamAssemblyExpander::recordLateRecovery(
    CommandBuffer& commands, const StreamAssemblyExpandInputs& inputs, bool publishDrawIndirect, std::string& log)
{
    auto& p = *impl_;
    if (!p.pipeline || !inputs.assembly.valid() || !p.occludedAssemblies ||
        inputs.rasterBindingsHandle == UINT32_MAX) {
        return {};
    }

    std::vector<ResourceLease> leases;
    leases.reserve(10);
    leases.push_back(p.runtimeTransformsLease);
    leases.push_back(p.statsLease);
    leases.push_back(p.occludedAssembliesLease);

    auto registerOpt = [&](Buffer* buf, uint32_t& outHandle) -> Result<> {
        outHandle = UINT32_MAX;
        if (buf == nullptr) { return {}; }
        auto lease = p.registry->storageBuffer(*buf);
        if (!lease) { return makeError(lease.error()); }
        outHandle = lease->shaderIndex();
        leases.push_back(std::move(*lease));
        return {};
    };

    StreamAssemblyExpandPush push{};
    push.runtimeTransformsBuffer = p.runtimeTransformsLease.shaderIndex();
    push.statsBuffer = p.statsLease.shaderIndex();
    push.activeGroupsBuffer = inputs.activeGroupsHandle;
    push.activeHeaderBuffer = inputs.activeHeaderHandle;
    push.drawIndirectBuffer = inputs.drawIndirectHandle;
    push.primitivesBuffer = inputs.primitivesHandle;
    push.groupsBuffer = inputs.groupsHandle;
    push.pageTableBuffer = inputs.pageTableHandle;
    push.paramsBuffer = inputs.paramsHandle;
    push.assemblyCount = inputs.assembly.assemblyCount;
    push.partCount = inputs.assembly.partCount;
    push.boneInfluenceCount = inputs.assembly.boneInfluenceCount;
    push.assemblyInstanceCount = inputs.assembly.instanceCount;
    push.skinBoneCount = inputs.assembly.skinBoneCount;
    push.runtimeTransformCapacity = p.transformCapacity;
    push.voxelDynamicInstancesBuffer = inputs.voxelDynamicInstancesHandle;
    push.voxelStatsBuffer = inputs.voxelStatsHandle;
    push.voxelDynamicInstanceCapacity = inputs.voxelDynamicInstanceCapacity;
    push.pageRequestsBuffer = inputs.pageRequestsHandle;
    push.voxelClusterCount = inputs.voxelClusterCount;
    push.rasterBindingsBuffer = inputs.rasterBindingsHandle;
    push.occludedAssembliesBuffer = p.occludedAssembliesLease.shaderIndex();
    push.occludedAssemblyCapacity = p.occludedCapacity;

    if (auto r = registerOpt(inputs.assembly.assemblies, push.assembliesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.parts, push.partsBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.boneInfluences, push.boneInfluencesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.instances, push.assemblyInstancesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.skinBones, push.skinBonesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.voxelClusters, push.voxelClustersBuffer); !r) { return r; }

    auto* frameCtx = RenderFrameContext::from(commands);
    for (Buffer* buf : {inputs.assembly.assemblies, inputs.assembly.parts, inputs.assembly.boneInfluences,
            inputs.assembly.instances, inputs.assembly.skinBones, inputs.voxelClusters,
            p.runtimeTransforms.get(), p.stats.get(), p.occludedAssemblies.get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }
    if (auto r = p.registry->bind(commands, leases); !r) {
        log = "StreamAssemblyExpander: failed to bind late recovery descriptor leases";
        return r;
    }

    // Phase 3: Re-test Phase 1 HZB-occluded assemblies against current-frame Early HZB.
    push.phase = 3u;
    if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
    auto indirectSlice = p.occludedAssemblies->slice({sizeof(uint32_t), 3u * sizeof(uint32_t)});
    if (!indirectSlice) { return makeError(indirectSlice.error()); }
    if (auto r = commands.dispatchIndirect(*indirectSlice); !r) { return r; }
    if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }

    if (publishDrawIndirect) {
        push.phase = 2u;
        if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
        return synchronizeAssemblyCompute(commands);
    }
    return {};
}

Buffer* StreamAssemblyExpander::runtimeTransformsBuffer() const { return impl_->runtimeTransforms.get(); }
Buffer* StreamAssemblyExpander::statsBuffer() const { return impl_->stats.get(); }
uint32_t StreamAssemblyExpander::runtimeTransformCapacity() const { return impl_->transformCapacity; }

} // namespace metallic::render
