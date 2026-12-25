#include "Runtime/Render/Streamer/StreamRecomputeTangents.h"

#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <algorithm>
#include <array>
#include <vector>

namespace metallic::render {
namespace {

uint32_t recomputeTangentsRoundUpPow2(uint32_t v)
{
    uint32_t p = 1024u;
    while (p < v && p < (1u << 24u)) { p <<= 1u; }
    return p;
}

Result<> recomputeTangentsSyncComputeToCompute(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

Result<> recomputeTangentsSyncComputeToIndirectAndCompute(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::DrawIndirect | PipelineStageBits::ComputeShader,
                  AccessBits::IndirectRead | AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

Result<> recomputeTangentsSyncComputeToDeferredReaders(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader,
                  AccessBits::ShaderRead},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

} // namespace

struct StreamRecomputeTangents::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;

    std::unique_ptr<ShaderModule> resetShader;
    std::unique_ptr<ShaderModule> allocateShader;
    std::unique_ptr<ShaderModule> finalizeArgsShader;
    std::unique_ptr<ShaderModule> clearWeldHashShader;
    std::unique_ptr<ShaderModule> recomputeClusterShader;
    std::unique_ptr<ShaderModule> resolveShader;

    std::unique_ptr<ComputePipeline> resetPipeline;
    std::unique_ptr<ComputePipeline> allocatePipeline;
    std::unique_ptr<ComputePipeline> finalizeArgsPipeline;
    std::unique_ptr<ComputePipeline> clearWeldHashPipeline;
    std::unique_ptr<ComputePipeline> recomputeClusterPipeline;
    std::unique_ptr<ComputePipeline> resolvePipeline;

    std::unique_ptr<Buffer> stateBuffer;
    std::unique_ptr<Buffer> indirectArgsBuffer;
    std::unique_ptr<Buffer> recomputeClustersBuffer;
    std::unique_ptr<Buffer> recordOffsetsBuffer;
    std::unique_ptr<Buffer> weldHashBuffer;
    std::unique_ptr<Buffer> recomputedNormalsBuffer;

    ResourceLease stateLease;
    ResourceLease indirectArgsLease;
    ResourceLease recomputeClustersLease;
    ResourceLease recordOffsetsLease;
    ResourceLease weldHashLease;
    ResourceLease recomputedNormalsLease;

    uint32_t maxClusters = 0u;
    uint32_t maxVertices = 0u;
    uint32_t maxWeldHashSlots = 0u;
    uint32_t recordOffsetsCapacity = 0u;
};

StreamRecomputeTangents::StreamRecomputeTangents() : impl_(std::make_unique<Impl>()) {}
StreamRecomputeTangents::~StreamRecomputeTangents() = default;

Result<> StreamRecomputeTangents::initialize(
    Device& device,
    std::shared_ptr<ResourceRegistry> registry,
    uint32_t maxClusters,
    uint32_t maxVertices,
    uint32_t maxWeldHashSlots,
    std::string& log)
{
    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);
    p.maxClusters = std::clamp(maxClusters, 256u, 131072u);
    p.maxVertices = std::clamp(maxVertices, 16384u, 8388608u);
    p.maxWeldHashSlots = recomputeTangentsRoundUpPow2(std::clamp(maxWeldHashSlots, 4096u, 4194304u));

    auto createDevBuf = [&](uint64_t bytes, uint32_t stride, BufferUsageBits extraUsage,
                            std::unique_ptr<Buffer>& outBuf, ResourceLease& outLease, const char* label) -> Result<> {
        auto buf = device.createBuffer({
            .size = bytes,
            .structureStride = stride,
            .usage = BufferUsageBits::Storage | extraUsage,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!buf) {
            log = std::string("StreamRecomputeTangents: failed to allocate ") + label;
            return makeError(buf.error());
        }
        auto lease = p.registry->storageBuffer(**buf);
        if (!lease) {
            log = std::string("StreamRecomputeTangents: failed to lease ") + label;
            return makeError(lease.error());
        }
        outBuf = std::move(*buf);
        outLease = std::move(*lease);
        return {};
    };

    if (auto r = createDevBuf(
            uint64_t(METALLIC_STREAM_RECOMPUTE_STATE_WORDS) * sizeof(uint32_t),
            sizeof(uint32_t), BufferUsageBits::TransferSource,
            p.stateBuffer, p.stateLease, "stateBuffer"); !r) { return r; }
    if (auto r = createDevBuf(
            9u * sizeof(uint32_t),
            sizeof(uint32_t), BufferUsageBits::Indirect,
            p.indirectArgsBuffer, p.indirectArgsLease, "indirectArgsBuffer"); !r) { return r; }
    if (auto r = createDevBuf(
            uint64_t(p.maxClusters) * sizeof(uint32_t) * 2u,
            sizeof(uint32_t) * 2u, BufferUsageBits::None,
            p.recomputeClustersBuffer, p.recomputeClustersLease, "recomputeClustersBuffer"); !r) { return r; }
    if (auto r = createDevBuf(
            uint64_t(p.maxWeldHashSlots) * METALLIC_STREAM_RECOMPUTE_WELD_SLOT_U64S * sizeof(uint64_t),
            sizeof(uint64_t), BufferUsageBits::None,
            p.weldHashBuffer, p.weldHashLease, "weldHashBuffer"); !r) { return r; }
    if (auto r = createDevBuf(
            uint64_t(p.maxVertices) * sizeof(uint32_t) * 2u,
            sizeof(uint32_t) * 2u, BufferUsageBits::TransferSource,
            p.recomputedNormalsBuffer, p.recomputedNormalsLease, "recomputedNormalsBuffer"); !r) { return r; }

    auto compileStage = [&](const char* entry, const char* debugName,
                            std::unique_ptr<ShaderModule>& outMod,
                            std::unique_ptr<ComputePipeline>& outPipe) -> Result<> {
        ShaderCompileResult compiled;
        auto r = ShaderRegistry::instance().getShader({
            .moduleName = "Features/GPUDriven/StreamRecomputeTangents",
            .entryPointName = entry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
        }, compiled.diagnostics).transform([&](auto v) { compiled = std::move(v); });
        if (!r) { log = compiled.diagnostics; return r; }
        r = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = compiled.spirv,
            .debugName = debugName,
        }).transform([&](auto v) { outMod = std::move(v); });
        if (!r) { log = std::string("StreamRecomputeTangents: shader module failed for ") + entry; return r; }
        r = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {outMod.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamRecomputeTangentsPush),
        }).transform([&](auto v) { outPipe = std::move(v); });
        if (!r) { log = std::string("StreamRecomputeTangents: compute pipeline failed for ") + entry; }
        return r;
    };

    if (auto r = compileStage("streamRecomputeResetMain", "StreamRecomputeTangents.Reset", p.resetShader, p.resetPipeline); !r) { return r; }
    if (auto r = compileStage("streamRecomputeAllocateMain", "StreamRecomputeTangents.Allocate", p.allocateShader, p.allocatePipeline); !r) { return r; }
    if (auto r = compileStage("streamRecomputeFinalizeArgsMain", "StreamRecomputeTangents.FinalizeArgs", p.finalizeArgsShader, p.finalizeArgsPipeline); !r) { return r; }
    if (auto r = compileStage("streamRecomputeClearWeldHashMain", "StreamRecomputeTangents.ClearWeldHash", p.clearWeldHashShader, p.clearWeldHashPipeline); !r) { return r; }
    if (auto r = compileStage("streamRecomputeClusterMain", "StreamRecomputeTangents.Cluster", p.recomputeClusterShader, p.recomputeClusterPipeline); !r) { return r; }
    if (auto r = compileStage("streamRecomputeResolveMain", "StreamRecomputeTangents.Resolve", p.resolveShader, p.resolvePipeline); !r) { return r; }
    return {};
}

Result<> StreamRecomputeTangents::recordRecompute(
    CommandBuffer& commands,
    const StreamRecomputeTangentsInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.device == nullptr || p.registry == nullptr || p.recomputeClusterPipeline == nullptr ||
        inputs.visibleRecords == nullptr || inputs.activeHeader == nullptr || inputs.activeGroups == nullptr ||
        inputs.pageBuffer == nullptr || inputs.pageTable == nullptr || inputs.streamParams == nullptr ||
        !inputs.skinning.valid() || inputs.visibleRecordCapacity == 0u) {
        log = "StreamRecomputeTangents::recordRecompute invalid inputs";
        return makeError(Error::InvalidArgument);
    }

    auto* frameCtx = RenderFrameContext::from(commands);

    if (p.recordOffsetsBuffer == nullptr || p.recordOffsetsCapacity < inputs.visibleRecordCapacity) {
        const uint32_t nextCap = std::max(inputs.visibleRecordCapacity, 1024u);
        auto buf = p.device->createBuffer({
            .size = uint64_t(nextCap) * sizeof(uint32_t),
            .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!buf) {
            log = "StreamRecomputeTangents: failed to allocate recordOffsetsBuffer";
            return makeError(buf.error());
        }
        auto lease = p.registry->storageBuffer(**buf);
        if (!lease) {
            log = "StreamRecomputeTangents: failed to lease recordOffsetsBuffer";
            return makeError(lease.error());
        }
        if (p.recordOffsetsBuffer && frameCtx != nullptr) {
            frameCtx->retain(p.recordOffsetsBuffer->retainAllocation());
        }
        p.recordOffsetsBuffer = std::move(*buf);
        p.recordOffsetsLease = std::move(*lease);
        p.recordOffsetsCapacity = nextCap;
    }

    std::vector<ResourceLease> leases{
        p.stateLease,
        p.indirectArgsLease,
        p.recomputeClustersLease,
        p.recordOffsetsLease,
        p.weldHashLease,
        p.recomputedNormalsLease,
    };
    auto bindBuf = [&](Buffer* buf, uint32_t& outHandle) -> Result<> {
        if (buf == nullptr) { outHandle = UINT32_MAX; return {}; }
        auto lease = p.registry->storageBuffer(*buf);
        if (!lease) { return makeError(lease.error()); }
        outHandle = lease->shaderIndex();
        leases.push_back(std::move(*lease));
        return {};
    };

    StreamRecomputeTangentsPush push{};
    if (auto r = bindBuf(inputs.visibleRecords, push.visibleRecordsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.activeHeader, push.activeHeaderBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.activeGroups, push.activeGroupsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.pageBuffer, push.pageBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.pageTable, push.pageTableBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.streamParams, push.streamParamsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.skinning.instances, push.skinInstancesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.skinning.bones, push.skinBonesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.skinning.weights, push.skinWeightsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.skinning.pageTable, push.skinPageTableBuffer); !r) { return r; }

    push.stateBuffer = p.stateLease.shaderIndex();
    push.indirectArgsBuffer = p.indirectArgsLease.shaderIndex();
    push.recomputeClustersBuffer = p.recomputeClustersLease.shaderIndex();
    push.recordOffsetsBuffer = p.recordOffsetsLease.shaderIndex();
    push.weldHashBuffer = p.weldHashLease.shaderIndex();
    push.recomputedNormalsBuffer = p.recomputedNormalsLease.shaderIndex();
    push.visibleRecordCapacity = inputs.visibleRecordCapacity;
    push.maxClusters = p.maxClusters;
    push.maxVertices = p.maxVertices;
    push.maxWeldHashMask = p.maxWeldHashSlots - 1u;
    push.flags = inputs.collectStats ? 1u : 0u;

    for (Buffer* buf : {inputs.visibleRecords, inputs.activeHeader, inputs.activeGroups,
            inputs.pageBuffer, inputs.pageTable, inputs.streamParams,
            inputs.skinning.instances, inputs.skinning.bones, inputs.skinning.weights, inputs.skinning.pageTable,
            p.stateBuffer.get(), p.indirectArgsBuffer.get(), p.recomputeClustersBuffer.get(),
            p.recordOffsetsBuffer.get(), p.weldHashBuffer.get(), p.recomputedNormalsBuffer.get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }

    // Ensure prior raster writes to visibleClusterBuffer are visible to compute.
    const MemoryBarrierDesc preBarrier{
        .before = {PipelineStageBits::PreRasterization | PipelineStageBits::ComputeShader,
                   AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    if (auto r = commands.synchronize({.memory = {&preBarrier, 1}}); !r) { return r; }
    commands.hostWriteBarrier();

    if (auto r = p.registry->bind(commands, leases); !r) {
        log = "StreamRecomputeTangents: failed to bind descriptor leases";
        return r;
    }

    // Phase 0: Reset state & visible record normal offsets.
    push.phase = 0u;
    const uint32_t resetGroups = (std::max(inputs.visibleRecordCapacity, METALLIC_STREAM_RECOMPUTE_STATE_WORDS) + 63u) / 64u;
    if (auto r = commands.bindExecution(p.resetPipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(resetGroups, 1u, 1u); !r) { return r; }
    if (auto r = recomputeTangentsSyncComputeToCompute(commands); !r) { return r; }

    // Phase 1: Allocate normal ranges for visible skinned clusters.
    push.phase = 1u;
    const uint32_t allocGroups = (inputs.visibleRecordCapacity + 63u) / 64u;
    if (auto r = commands.bindExecution(p.allocatePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(allocGroups, 1u, 1u); !r) { return r; }
    if (auto r = recomputeTangentsSyncComputeToCompute(commands); !r) { return r; }

    // Phase 2: Finalize dynamic weld hash size & indirect dispatch arguments.
    push.phase = 2u;
    if (auto r = commands.bindExecution(p.finalizeArgsPipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    if (auto r = recomputeTangentsSyncComputeToIndirectAndCompute(commands); !r) { return r; }

    auto clearArgs = p.indirectArgsBuffer->slice({0u, 12u});
    auto recomputeArgs = p.indirectArgsBuffer->slice({12u, 12u});
    auto resolveArgs = p.indirectArgsBuffer->slice({24u, 12u});
    if (!clearArgs || !recomputeArgs || !resolveArgs) {
        return makeError(Error::InvalidArgument);
    }

    // Phase 3: Clear only the active slice of the 64-bit Weld Hash (Indirect).
    push.phase = 3u;
    if (auto r = commands.bindExecution(p.clearWeldHashPipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatchIndirect(*clearArgs); !r) { return r; }
    if (auto r = recomputeTangentsSyncComputeToCompute(commands); !r) { return r; }

    // Phase 4: Recompute per-cluster angle-weighted face normals & insert boundary welds (Indirect).
    push.phase = 4u;
    if (auto r = commands.bindExecution(p.recomputeClusterPipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatchIndirect(*recomputeArgs); !r) { return r; }
    if (auto r = recomputeTangentsSyncComputeToCompute(commands); !r) { return r; }

    // Phase 5: Resolve pending welded boundary vertices (Indirect).
    push.phase = 5u;
    if (auto r = commands.bindExecution(p.resolvePipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatchIndirect(*resolveArgs); !r) { return r; }
    if (auto r = recomputeTangentsSyncComputeToDeferredReaders(commands); !r) { return r; }

    return {};
}

Buffer* StreamRecomputeTangents::recordOffsetsBuffer() const { return impl_->recordOffsetsBuffer.get(); }
Buffer* StreamRecomputeTangents::recomputedNormalsBuffer() const { return impl_->recomputedNormalsBuffer.get(); }
Buffer* StreamRecomputeTangents::stateBuffer() const { return impl_->stateBuffer.get(); }

} // namespace metallic::render
