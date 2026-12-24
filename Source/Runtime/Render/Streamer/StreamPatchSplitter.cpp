#include "Runtime/Render/Streamer/StreamPatchSplitter.h"

#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace metallic::render {
namespace {

Result<> syncComputeToCompute(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

Result<> syncComputeToIndirectAndCompute(CommandBuffer& commands)
{
    const MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::DrawIndirect | PipelineStageBits::ComputeShader,
                  AccessBits::IndirectRead | AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    return commands.synchronize({.memory = {&barrier, 1}});
}

} // namespace

void cpuStreamPatchDisplaceBounds(
    const float (&coneCenter)[3],
    float coneCos,
    float displacementMin,
    float displacementMax,
    float (&boundsMin)[3],
    float (&boundsMax)[3])
{
    const float cosClamped = std::clamp(coneCos, -1.0f, 1.0f);
    const float sinSq = std::clamp(1.0f - cosClamped * cosClamped, 0.0f, 1.0f);
    for (int i = 0; i < 3; ++i) {
        const float ac = std::fabs(coneCenter[i]);
        const float A = cosClamped * ac;
        const float B = std::sqrt(sinSq * std::clamp(1.0f - ac * ac, 0.0f, 1.0f));
        const float capMin = A - B;
        const float capMax = (ac >= cosClamped) ? 1.0f : (A + B);
        const float p00 = capMin * displacementMin;
        const float p01 = capMin * displacementMax;
        const float p10 = capMax * displacementMin;
        const float p11 = capMax * displacementMax;
        const float dispMin = std::min(std::min(p00, p01), std::min(p10, p11));
        const float dispMax = std::max(std::max(p00, p01), std::max(p10, p11));
        boundsMin[i] += (coneCenter[i] >= 0.0f) ? dispMin : -dispMax;
        boundsMax[i] += (coneCenter[i] >= 0.0f) ? dispMax : -dispMin;
    }
}

struct StreamPatchSplitter::Impl {
    Device* device = nullptr;
    std::shared_ptr<ResourceRegistry> registry;

    std::unique_ptr<ShaderModule> resetShader;
    std::unique_ptr<ShaderModule> seedShader;
    std::unique_ptr<ShaderModule> prepareLevelShader;
    std::unique_ptr<ShaderModule> splitStepShader;

    std::unique_ptr<ComputePipeline> resetPipeline;
    std::unique_ptr<ComputePipeline> seedPipeline;
    std::unique_ptr<ComputePipeline> prepareLevelPipeline;
    std::unique_ptr<ComputePipeline> splitStepPipeline;

    std::unique_ptr<Buffer> queueA;
    std::unique_ptr<Buffer> queueB;
    std::unique_ptr<Buffer> visibleLeaves;
    std::unique_ptr<Buffer> occludedPatches;
    std::unique_ptr<Buffer> stats;
    std::unique_ptr<Buffer> indirectArgs;

    ResourceLease queueALease;
    ResourceLease queueBLease;
    ResourceLease visibleLeavesLease;
    ResourceLease occludedPatchesLease;
    ResourceLease statsLease;
    ResourceLease indirectArgsLease;

    uint32_t queueCapacity = 0u;
    uint32_t leafCapacity = 0u;
    uint32_t occludedCapacity = 0u;
};

StreamPatchSplitter::StreamPatchSplitter() : impl_(std::make_unique<Impl>()) {}
StreamPatchSplitter::~StreamPatchSplitter() = default;

Result<> StreamPatchSplitter::initialize(
    Device& device,
    std::shared_ptr<ResourceRegistry> registry,
    uint32_t queueCapacity,
    uint32_t leafCapacity,
    uint32_t occludedCapacity,
    std::string& log)
{
    auto& p = *impl_;
    p.device = &device;
    p.registry = std::move(registry);
    p.queueCapacity = std::clamp(queueCapacity, 4096u, 4194304u);
    p.leafCapacity = std::clamp(leafCapacity, 4096u, 4194304u);
    p.occludedCapacity = std::clamp(occludedCapacity, 4096u, 2097152u);

    auto createDevBuf = [&](uint64_t bytes, uint32_t stride, BufferUsageBits extra,
                            std::unique_ptr<Buffer>& outBuf, ResourceLease& outLease, const char* label) -> Result<> {
        auto buf = device.createBuffer({
            .size = bytes,
            .structureStride = stride,
            .usage = BufferUsageBits::Storage | extra,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!buf) {
            log = std::string("StreamPatchSplitter: failed to allocate ") + label;
            return makeError(buf.error());
        }
        auto lease = p.registry->storageBuffer(**buf);
        if (!lease) {
            log = std::string("StreamPatchSplitter: failed to lease ") + label;
            return makeError(lease.error());
        }
        outBuf = std::move(*buf);
        outLease = std::move(*lease);
        return {};
    };

    if (auto r = createDevBuf(uint64_t(p.queueCapacity) * sizeof(StreamSplitPatch), sizeof(StreamSplitPatch),
            BufferUsageBits::None, p.queueA, p.queueALease, "queueA"); !r) { return r; }
    if (auto r = createDevBuf(uint64_t(p.queueCapacity) * sizeof(StreamSplitPatch), sizeof(StreamSplitPatch),
            BufferUsageBits::None, p.queueB, p.queueBLease, "queueB"); !r) { return r; }
    if (auto r = createDevBuf(uint64_t(p.leafCapacity) * sizeof(StreamVisibleLeafPatch), sizeof(StreamVisibleLeafPatch),
            BufferUsageBits::TransferSource, p.visibleLeaves, p.visibleLeavesLease, "visibleLeaves"); !r) { return r; }
    if (auto r = createDevBuf(uint64_t(p.occludedCapacity) * sizeof(StreamSplitPatch), sizeof(StreamSplitPatch),
            BufferUsageBits::TransferSource, p.occludedPatches, p.occludedPatchesLease, "occludedPatches"); !r) { return r; }
    if (auto r = createDevBuf(sizeof(StreamPatchSplitStats), sizeof(StreamPatchSplitStats),
            BufferUsageBits::TransferSource, p.stats, p.statsLease, "stats"); !r) { return r; }
    if (auto r = createDevBuf(3u * sizeof(uint32_t), sizeof(uint32_t),
            BufferUsageBits::Indirect, p.indirectArgs, p.indirectArgsLease, "indirectArgs"); !r) { return r; }

    auto compileStage = [&](const char* entry, const char* debugName,
                            std::unique_ptr<ShaderModule>& outMod,
                            std::unique_ptr<ComputePipeline>& outPipe) -> Result<> {
        ShaderCompileResult compiled;
        auto r = ShaderRegistry::instance().getShader({
            .moduleName = "Features/GPUDriven/StreamPatchSplit",
            .entryPointName = entry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
        }, compiled.diagnostics).transform([&](auto v) { compiled = std::move(v); });
        if (!r) { log = compiled.diagnostics; return r; }
        r = ShaderRegistry::instance().getShaderModule(device, {
            .spirv = compiled.spirv,
            .debugName = debugName,
        }).transform([&](auto v) { outMod = std::move(v); });
        if (!r) { log = std::string("StreamPatchSplitter: shader module failed for ") + entry; return r; }
        r = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {outMod.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamPatchSplitPush),
        }).transform([&](auto v) { outPipe = std::move(v); });
        if (!r) { log = std::string("StreamPatchSplitter: pipeline failed for ") + entry; }
        return r;
    };

    if (auto r = compileStage("streamPatchSplitResetMain", "StreamPatchSplit.Reset", p.resetShader, p.resetPipeline); !r) { return r; }
    if (auto r = compileStage("streamPatchSplitSeedMain", "StreamPatchSplit.Seed", p.seedShader, p.seedPipeline); !r) { return r; }
    if (auto r = compileStage("streamPatchSplitPrepareLevelMain", "StreamPatchSplit.PrepareLevel", p.prepareLevelShader, p.prepareLevelPipeline); !r) { return r; }
    if (auto r = compileStage("streamPatchSplitStepMain", "StreamPatchSplit.Step", p.splitStepShader, p.splitStepPipeline); !r) { return r; }
    return {};
}

Result<> StreamPatchSplitter::recordSplit(
    CommandBuffer& commands,
    const StreamPatchSplitInputs& inputs,
    std::string& log)
{
    auto& p = *impl_;
    if (p.device == nullptr || p.registry == nullptr || p.splitStepPipeline == nullptr ||
        inputs.visibleRecords == nullptr || inputs.activeHeader == nullptr || inputs.activeGroups == nullptr ||
        inputs.pageBuffer == nullptr || inputs.pageTable == nullptr || inputs.streamParams == nullptr ||
        inputs.tessellationBuffer == nullptr || inputs.viewConstants == nullptr ||
        inputs.visibleRecordCapacity == 0u || inputs.width == 0u || inputs.height == 0u) {
        log = "StreamPatchSplitter::recordSplit invalid inputs";
        return makeError(Error::InvalidArgument);
    }

    auto* frameCtx = RenderFrameContext::from(commands);

    std::vector<ResourceLease> leases{
        p.queueALease, p.queueBLease, p.visibleLeavesLease,
        p.occludedPatchesLease, p.statsLease, p.indirectArgsLease,
    };
    auto bindBuf = [&](Buffer* buf, uint32_t& outHandle) -> Result<> {
        if (buf == nullptr) { outHandle = UINT32_MAX; return {}; }
        auto lease = p.registry->storageBuffer(*buf);
        if (!lease) { return makeError(lease.error()); }
        outHandle = lease->shaderIndex();
        leases.push_back(std::move(*lease));
        return {};
    };

    StreamPatchSplitPush push{};
    if (auto r = bindBuf(inputs.visibleRecords, push.visibleRecordsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.activeHeader, push.activeHeaderBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.activeGroups, push.activeGroupsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.pageBuffer, push.pageBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.pageTable, push.pageTableBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.streamParams, push.streamParamsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.gpuSceneInstances, push.gpuSceneInstancesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.tessellationBuffer, push.tessellationBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.viewConstants, push.viewConstantsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.hzbBuffer, push.hzbBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.skinning.instances, push.skinInstancesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.skinning.bones, push.skinBonesBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.skinning.weights, push.skinWeightsBuffer); !r) { return r; }
    if (auto r = bindBuf(inputs.skinning.pageTable, push.skinPageTableBuffer); !r) { return r; }

    push.visibleLeavesBuffer = p.visibleLeavesLease.shaderIndex();
    push.occludedPatchesBuffer = p.occludedPatchesLease.shaderIndex();
    push.statsBuffer = p.statsLease.shaderIndex();
    push.indirectArgsBuffer = p.indirectArgsLease.shaderIndex();
    push.visibleRecordCapacity = inputs.visibleRecordCapacity;
    push.queueCapacity = p.queueCapacity;
    push.leafCapacity = p.leafCapacity;
    push.occludedCapacity = p.occludedCapacity;
    push.widthAndHeight = (inputs.width & 0xffffu) | ((inputs.height & 0xffffu) << 16u);

    const uint32_t maxSplitDepth = std::clamp(inputs.maxSplitDepth, 0u, 8u);
    const uint32_t maxTessFactor = std::clamp(inputs.maxTessFactor, 1u, 8u);
    const uint32_t hzbMips = (inputs.hzbBuffer != nullptr) ? std::min(inputs.hzbMipCount, 255u) : 0u;
    const uint32_t targetEdgeQ = std::clamp(static_cast<uint32_t>(std::round(inputs.targetEdgePixels * 256.0f)), 64u, 65535u);
    const uint32_t swMaxPatchQ = std::clamp(static_cast<uint32_t>(std::round(inputs.softwareDiceMaxPatchPixels * 16.0f)), 16u, 65535u);
    push.packedParams = targetEdgeQ | (swMaxPatchQ << 16u);

    uint32_t baseFlags = 0u;
    if (inputs.enableFrustumCull) { baseFlags |= METALLIC_STREAM_PATCH_FLAG_ENABLE_FRUSTUM_CULL; }
    if (inputs.enableHzbCull && hzbMips > 0u) { baseFlags |= METALLIC_STREAM_PATCH_FLAG_ENABLE_HZB_CULL; }
    if (inputs.recordOccluded) { baseFlags |= METALLIC_STREAM_PATCH_FLAG_RECORD_OCCLUDED; }
    if (inputs.applyConeBounds) { baseFlags |= METALLIC_STREAM_PATCH_FLAG_APPLY_CONE_BOUNDS; }
    if (inputs.seedFromOccluded) { baseFlags |= METALLIC_STREAM_PATCH_FLAG_SEED_FROM_OCCLUDED; }

    for (Buffer* buf : {inputs.visibleRecords, inputs.activeHeader, inputs.activeGroups,
            inputs.pageBuffer, inputs.pageTable, inputs.streamParams, inputs.gpuSceneInstances,
            inputs.tessellationBuffer, inputs.viewConstants, inputs.hzbBuffer,
            inputs.skinning.instances, inputs.skinning.bones, inputs.skinning.weights, inputs.skinning.pageTable,
            p.queueA.get(), p.queueB.get(), p.visibleLeaves.get(), p.occludedPatches.get(),
            p.stats.get(), p.indirectArgs.get()}) {
        if (buf == nullptr) { continue; }
        auto alloc = buf->retainAllocation();
        if (frameCtx != nullptr) { frameCtx->retain(alloc); }
        if (auto r = commands.retainResource(std::move(alloc)); !r) { return r; }
    }

    const MemoryBarrierDesc preBarrier{
        .before = {PipelineStageBits::PreRasterization | PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    if (auto r = commands.synchronize({.memory = {&preBarrier, 1}}); !r) { return r; }
    commands.hostWriteBarrier();
    if (auto r = p.registry->bind(commands, leases); !r) {
        log = "StreamPatchSplitter: failed to bind descriptor leases";
        return r;
    }

    auto indirectSlice = p.indirectArgs->slice({0u, 12u});
    if (!indirectSlice) { return makeError(Error::InvalidArgument); }

    // Phase 0: Reset stats & counters (when seedFromOccluded is true, preserves Pass 1 totals
    // and occludedQueueCount while writing indirect Seed dispatch args).
    push.queueInBuffer = p.queueALease.shaderIndex();
    push.queueOutBuffer = p.queueALease.shaderIndex();
    push.flagsAndSlots = baseFlags | (0u << 16u);
    if (auto r = commands.bindExecution(p.resetPipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
    if (inputs.seedFromOccluded) {
        if (auto r = syncComputeToIndirectAndCompute(commands); !r) { return r; }
    } else {
        if (auto r = syncComputeToCompute(commands); !r) { return r; }
    }

    // Phase 1: Seed root patches into queueA (or re-seed occludedPatches via indirect dispatch).
    push.queueInBuffer = p.queueALease.shaderIndex();
    push.queueOutBuffer = p.queueALease.shaderIndex();
    push.flagsAndSlots = baseFlags | (1u << 16u);
    if (auto r = commands.bindExecution(p.seedPipeline->execution(), &push, sizeof(push)); !r) { return r; }
    if (inputs.seedFromOccluded) {
        if (auto r = commands.dispatchIndirect(*indirectSlice); !r) { return r; }
    } else {
        const uint32_t gx = std::min(inputs.visibleRecordCapacity, 65535u);
        const uint32_t gy = (inputs.visibleRecordCapacity + gx - 1u) / gx;
        if (auto r = commands.dispatch(gx, gy, 1u); !r) { return r; }
    }
    if (auto r = syncComputeToCompute(commands); !r) { return r; }

    // Phases 2 & 3: Ping-Pong recursive split levels 0..maxSplitDepth.
    for (uint32_t level = 0u; level <= maxSplitDepth; ++level) {
        const uint32_t inSlot = level & 1u;
        push.queueInBuffer = (inSlot == 0u) ? p.queueALease.shaderIndex() : p.queueBLease.shaderIndex();
        push.queueOutBuffer = (inSlot == 0u) ? p.queueBLease.shaderIndex() : p.queueALease.shaderIndex();
        push.hzbMipAndLevel =
            (hzbMips & 0xffu) |
            ((level & 0xffu) << 8u) |
            ((maxSplitDepth & 0xffu) << 16u) |
            ((maxTessFactor & 0xffu) << 24u);

        // Prepare DispatchIndirect for this level & clear output ping-pong counter.
        push.flagsAndSlots = baseFlags | (inSlot << 8u) | (2u << 16u);
        if (auto r = commands.bindExecution(p.prepareLevelPipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
        if (auto r = syncComputeToIndirectAndCompute(commands); !r) { return r; }

        // Evaluate / cull / split or emit leaf patches (Indirect; 0 groups if previous level converged!).
        push.flagsAndSlots = baseFlags | (inSlot << 8u) | (3u << 16u);
        if (auto r = commands.bindExecution(p.splitStepPipeline->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = commands.dispatchIndirect(*indirectSlice); !r) { return r; }
        if (auto r = syncComputeToCompute(commands); !r) { return r; }
    }

    return {};
}

Buffer* StreamPatchSplitter::visibleLeavesBuffer() const { return impl_->visibleLeaves.get(); }
Buffer* StreamPatchSplitter::occludedPatchesBuffer() const { return impl_->occludedPatches.get(); }
Buffer* StreamPatchSplitter::statsBuffer() const { return impl_->stats.get(); }

} // namespace metallic::render
