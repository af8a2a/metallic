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
    std::unique_ptr<ShaderModule> cullCompactShader;
    std::unique_ptr<ComputePipeline> cullCompactPipeline;
    std::unique_ptr<ShaderModule> shader;
    std::unique_ptr<ComputePipeline> pipeline;
    std::unique_ptr<Buffer> runtimeTransforms;
    std::unique_ptr<Buffer> stats;
    std::unique_ptr<Buffer> occludedAssemblies;
    std::unique_ptr<Buffer> expandedAssemblies;
    ResourceLease runtimeTransformsLease;
    ResourceLease statsLease;
    ResourceLease occludedAssembliesLease;
    ResourceLease expandedAssembliesLease;
    uint32_t transformCapacity = 0u;
    uint32_t occludedCapacity = 0u;
    uint32_t expandedCapacity = 0u;
    const Buffer* lastHysteresisInstances = nullptr;
    uint32_t lastHysteresisInstanceCount = 0u;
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
    p.expandedCapacity = 32768u;
    // Layout: [0..3] indirect dispatch header, [4..4+cap-1] compacted expanded indices,
    // [4+cap..4+3*cap-1] persistent per-instance 64-bit LOD hysteresis state (2 uints/instance:
    // word 0 = whole/ultra/parts 0..29, word 1 = parts 30..61).
    auto expBuf = device.createBuffer({
        .size = uint64_t(p.expandedCapacity * 3u + 4u) * sizeof(uint32_t),
        .structureStride = sizeof(uint32_t),
        .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!expBuf) {
        log = "StreamAssemblyExpander: failed to allocate expandedAssemblies buffer";
        return makeError(expBuf.error());
    }
    p.expandedAssemblies = std::move(*expBuf);

    auto rtLease = p.registry->storageBuffer(*p.runtimeTransforms);
    auto statsLease = p.registry->storageBuffer(*p.stats);
    auto occLease = p.registry->storageBuffer(*p.occludedAssemblies);
    auto expLease = p.registry->storageBuffer(*p.expandedAssemblies);
    if (!rtLease || !statsLease || !occLease || !expLease) {
        log = "StreamAssemblyExpander: failed to register storage buffer leases";
        return makeError(!rtLease ? rtLease.error()
            : (!statsLease ? statsLease.error() : (!occLease ? occLease.error() : expLease.error())));
    }
    p.runtimeTransformsLease = std::move(*rtLease);
    p.statsLease = std::move(*statsLease);
    p.occludedAssembliesLease = std::move(*occLease);
    p.expandedAssembliesLease = std::move(*expLease);

    auto createEntryPipeline = [&](const char* entry, const char* debugName,
        std::unique_ptr<ShaderModule>& outShader, std::unique_ptr<ComputePipeline>& outPipe) -> Result<> {
        ShaderCompileResult compiled;
        auto res = ShaderRegistry::instance().getShader({
            .moduleName = "Features/GPUDriven/StreamAssemblyExpand",
            .entryPointName = entry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
        }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
        if (!res) {
            log = compiled.diagnostics;
            return res;
        }
        res = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = compiled.spirv,
            .debugName = debugName,
        }).transform([&](auto value) { outShader = std::move(value); });
        if (res) {
            res = ShaderRegistry::instance().getComputePipeline(device, {
                .computeShader = {outShader.get(), "main"},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(StreamAssemblyExpandPush),
            }).transform([&](auto value) { outPipe = std::move(value); });
        }
        return res;
    };
    if (auto r = createEntryPipeline("streamAssemblyCullCompactMain",
            "StreamAssemblyExpand.streamAssemblyCullCompactMain", p.cullCompactShader, p.cullCompactPipeline); !r) {
        return r;
    }
    return createEntryPipeline("streamAssemblyExpandMain",
        "StreamAssemblyExpand.streamAssemblyExpandMain", p.shader, p.pipeline);
}

Result<> StreamAssemblyExpander::record(
    CommandBuffer& commands, const StreamAssemblyExpandInputs& inputs, std::string& log)
{
    auto& p = *impl_;
    if (!p.pipeline || !inputs.assembly.valid()) {
        return {};
    }

    std::vector<ResourceLease> leases;
    leases.reserve(11);
    leases.push_back(p.runtimeTransformsLease);
    leases.push_back(p.statsLease);
    leases.push_back(p.occludedAssembliesLease);
    leases.push_back(p.expandedAssembliesLease);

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
    push.expandedAssembliesBuffer = p.expandedAssembliesLease.shaderIndex();
    push.expandedAssemblyCapacity = p.expandedCapacity;

    if (auto r = registerOpt(inputs.assembly.assemblies, push.assembliesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.parts, push.partsBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.boneInfluences, push.boneInfluencesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.instances, push.assemblyInstancesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.assembly.skinBones, push.skinBonesBuffer); !r) { return r; }
    if (auto r = registerOpt(inputs.voxelClusters, push.voxelClustersBuffer); !r) { return r; }

    auto* frameCtx = RenderFrameContext::from(commands);
    for (Buffer* buf : {inputs.assembly.assemblies, inputs.assembly.parts, inputs.assembly.boneInfluences,
            inputs.assembly.instances, inputs.assembly.skinBones, inputs.voxelClusters,
            p.runtimeTransforms.get(), p.stats.get(), p.occludedAssemblies.get(), p.expandedAssemblies.get()}) {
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

    // One-time (or scene-change) zero-init of the persistent per-instance hysteresis slice.
    if (p.expandedAssemblies != nullptr &&
        (p.lastHysteresisInstances != inputs.assembly.instances ||
         p.lastHysteresisInstanceCount != inputs.assembly.instanceCount)) {
        const uint32_t clearCount = std::min(inputs.assembly.instanceCount, p.expandedCapacity);
        const uint32_t clearGroups = (clearCount + 63u) / 64u;
        if (clearGroups > 0u) {
            const uint32_t gx = std::min(clearGroups, 65535u);
            const uint32_t gy = (clearGroups + gx - 1u) / gx;
            push.phase = 5u;
            if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
            if (auto r = commands.dispatch(gx, gy, 1u); !r) { return r; }
            if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }
        }
        p.lastHysteresisInstances = inputs.assembly.instances;
        p.lastHysteresisInstanceCount = inputs.assembly.instanceCount;
    }

    // Phase 0: Reset expansion counters, occluded list, expanded list, and assemblyVoxelProxies.
    push.phase = 0u;
    if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }

    // Pass A (P1-1): 1 thread per assembly instance (64 instances/WG) performs Tier-1 frustum+HZB cull,
    // emits coarse/ultra-far voxel proxies directly, compacts only expanded trees into expandedAssemblies,
    // and maintains expandedAssemblies[1] directly when expandedCapacity <= 65535 (eliminates Phase 4 + barrier!).
    if (p.cullCompactPipeline != nullptr && p.expandedAssemblies != nullptr) {
        const uint32_t cullGroups = (inputs.assembly.instanceCount + 63u) / 64u;
        const uint32_t cx = std::min(cullGroups, 65535u);
        const uint32_t cy = cullGroups != 0u ? (cullGroups + cx - 1u) / cx : 1u;
        push.phase = 1u;
        if (auto r = commands.bindExecution(p.cullCompactPipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(cx, cy, 1u); !r) { return r; }
        if (p.expandedCapacity > 65535u) {
            if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }
            push.phase = 4u;
            if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
            if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
        }
        if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }

        // Pass B: 1 64-lane WG per compacted expanded assembly only (~11% of instances -> eliminates 63/64 lane waste).
        push.phase = 1u;
        if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
        auto expandedSlice = p.expandedAssemblies->slice({sizeof(uint32_t), 3u * sizeof(uint32_t)});
        if (!expandedSlice) { return makeError(expandedSlice.error()); }
        if (auto r = commands.dispatchIndirect(*expandedSlice); !r) { return r; }
        if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }
    } else {
        push.expandedAssembliesBuffer = UINT32_MAX;
        push.phase = 1u;
        const uint32_t x = std::min(inputs.assembly.instanceCount, 65535u);
        const uint32_t y = (inputs.assembly.instanceCount + x - 1u) / x;
        if (auto r = commands.bindExecution(p.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(x, y, 1u); !r) { return r; }
        if (auto r = synchronizeAssemblyCompute(commands); !r) { return r; }
    }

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
    push.expandedAssembliesBuffer = UINT32_MAX;
    push.expandedAssemblyCapacity = 0u;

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
