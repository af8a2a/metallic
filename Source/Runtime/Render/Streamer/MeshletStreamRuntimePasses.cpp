#include "Runtime/Render/Streamer/MeshletStreamRuntimeInternal.h"

namespace metallic::render {

using namespace meshlet_stream_detail;

Result<> MeshletStreamRuntime::UpdatePass::initialize(Device& device, ResourceRegistry& registry, uint64_t updateByteSize, uint32_t frameSlots, std::string& log,
    PipelineCache* pipelineCache)
{
    if (updateByteSize == 0 || frameSlots == 0) {
        return makeError(Error::InvalidArgument);
    }
    Result<> result;
    updateBuffers_.resize(frameSlots);
    updateHandles_.resize(frameSlots);
    for (uint32_t slot = 0; slot < frameSlots; ++slot) {
        result = createHostStorageBuffer(device, updateByteSize, updateBuffers_[slot], log, "MeshletStreamRuntime update");
        if (!result) { return result; }
        result = allocateAndWriteBuffer(registry, *updateBuffers_[slot], updateHandles_[slot], log, "meshlet stream update");
        if (!result) { return result; }
    }

    device_ = &device;
    registry_ = &registry;
    auto initializeKernel = [&](const char* entry, ComputeKernel& kernel) -> Result<> {
        auto shader = ShaderRegistry::instance().getShader({
            .moduleName = kMeshletStreamShaderModuleName,
            .entryPointName = entry,
            .searchPath = kMeshletStreamShaderSearchPath,
        }, log);
        if (!shader) { return makeError(shader.error()); }
        return kernel.initialize(device, {
            .spirv = shader->spirv,
            .parameters = parameterAbi<MeshletStreamUserPush>(kPageTableABI, ParameterTransport::InlinePush),
            .debugName = entry,
            .pipelineCache = pipelineCache,
        }, log);
    };
    result = initializeKernel(kMeshletStreamPageTableInitEntryPoint, pageTableInitKernel_);
    if (!result) { return result; }
    result = initializeKernel(kMeshletStreamUpdateEntryPoint, updateKernel_);
    if (!result) { return result; }
    return {};
}

Result<> MeshletStreamRuntime::UpdatePass::initializePageTable(
    CommandBuffer& commandBuffer,
    MeshletStreamUserPush push,
    uint32_t pageCount,
    Buffer& pageTableBuffer,
    ResourceState& pageTableState)
{
    if (!ready() || pageCount == 0) {
        return makeError(Error::Failure);
    }
    constexpr uint32_t kMaxDispatchGroupsPerDimension = 65535u;
    const uint32_t totalGroups = (pageCount - 1u) / 64u + 1u;
    const uint32_t groupCountX = std::min(totalGroups, kMaxDispatchGroupsPerDimension);
    const uint32_t groupCountY =
        (totalGroups + kMaxDispatchGroupsPerDimension - 1u) / kMaxDispatchGroupsPerDimension;

    push.activeBuildPhase = pageCount;
    if (auto commandResult = transitionBuffer(commandBuffer, pageTableBuffer, pageTableState, ResourceState::General); !commandResult) { return commandResult; }
    ParameterWriter writer(*device_, *registry_, RenderFrameContext::from(commandBuffer));
    auto parameters = writer.encode(push, kPageTableABI, ParameterTransport::InlinePush);
    if (!parameters) { return makeError(parameters.error()); }
    if (auto dispatched = pageTableInitKernel_.dispatch(commandBuffer, *parameters, groupCountX, groupCountY); !dispatched) { return dispatched; }
    if (auto commandResult = transitionBuffer(commandBuffer, pageTableBuffer, pageTableState, ResourceState::General, true); !commandResult) { return commandResult; }
    return {};
}

Result<> MeshletStreamRuntime::UpdatePass::apply(
    CommandBuffer& commandBuffer,
    MeshletStreamUserPush push,
    std::span<const StreamPageTablePatch> patches,
    uint32_t maxUpdatePatches,
    uint32_t frameIndex,
    Buffer& pageTableBuffer,
    ResourceState& pageTableState)
{
    if (patches.empty()) {
        return {};
    }
    if (!ready() || patches.size() > maxUpdatePatches) {
        return makeError(Error::Failure);
    }

    const uint32_t patchCount = static_cast<uint32_t>(patches.size());
    uint32_t unloadPatchCount = 0;
    for (const StreamPageTablePatch& patch : patches) {
        if (streamPageTablePatchState(patch) == MeshletStreamPageResidencyState::Unloaded) {
            ++unloadPatchCount;
        }
    }

    const uint32_t slot = metallic::render::RenderFrameContext::from(commandBuffer) ? metallic::render::RenderFrameContext::from(commandBuffer)->slotIndex() :
        frameIndex % static_cast<uint32_t>(updateBuffers_.size());
    if (slot >= updateBuffers_.size()) { return makeError(Error::InvalidArgument); }
    auto& updateBuffer = *updateBuffers_[slot];
    auto retained = commandBuffer.retainResource(updateBuffers_[slot]->retainAllocation());
    if (!retained) { return retained; }
    push.updateBuffer = updateHandles_[slot].shaderIndex();
    void* mapped = updateBuffer.map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    auto* header = static_cast<StreamUpdateBufferHeader*>(mapped);
    *header = StreamUpdateBufferHeader{
        .patchUnloadPageCount = unloadPatchCount,
        .patchPageCount = patchCount,
        .frameIndex = frameIndex,
    };
    auto* patchData = reinterpret_cast<StreamPageTablePatch*>(
        static_cast<uint8_t*>(mapped) + sizeof(StreamUpdateBufferHeader));
    uint32_t writeIndex = 0;
    for (const StreamPageTablePatch& patch : patches) {
        if (streamPageTablePatchState(patch) == MeshletStreamPageResidencyState::Unloaded) {
            patchData[writeIndex++] = patch;
        }
    }
    for (const StreamPageTablePatch& patch : patches) {
        if (streamPageTablePatchState(patch) != MeshletStreamPageResidencyState::Unloaded) {
            patchData[writeIndex++] = patch;
        }
    }
    updateBuffer.flush({0, sizeof(StreamUpdateBufferHeader) + static_cast<uint64_t>(patchCount) * sizeof(StreamPageTablePatch)});
    updateBuffer.unmap();

    if (auto commandResult = transitionBuffer(commandBuffer, pageTableBuffer, pageTableState, ResourceState::General); !commandResult) { return commandResult; }
    ParameterWriter writer(*device_, *registry_, RenderFrameContext::from(commandBuffer));
    if (auto used = writer.use(updateHandles_[slot]); !used) { return used; }
    auto parameters = writer.encode(push, kPageTableABI, ParameterTransport::InlinePush);
    if (!parameters) { return makeError(parameters.error()); }
    if (auto dispatched = updateKernel_.dispatch(commandBuffer, *parameters, (patchCount + 63u) / 64u, 1); !dispatched) { return dispatched; }
    if (auto commandResult = transitionBuffer(commandBuffer, pageTableBuffer, pageTableState, ResourceState::General, true); !commandResult) { return commandResult; }
    return {};
}

Result<> MeshletStreamRuntime::TraversalPass::initialize(Device& device, std::string& log, PipelineCache* pipelineCache)
{
    Result<> result = createSlangShaderModule(
        device,
        kMeshletStreamShaderModuleName,
        kMeshletStreamTraversalEntryPoint,
        traversalShader_,
        log);
    if (!result) {
        return result;
    }

    result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
        .computeShader = {traversalShader_.get(), "main"},
        .usesBindlessHeap = true,
        .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
        .pipelineCache = pipelineCache,
    }).transform([&](auto rhiValue) { traversalPipeline_ = std::move(rhiValue); });
    if (!result || traversalPipeline_ == nullptr) {
        log += resultMessage("createComputePipeline(MeshletStreamRuntime traversal)", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    return {};
}

Result<> MeshletStreamRuntime::TraversalPass::dispatch(
    CommandBuffer& commandBuffer,
    BindlessHeap& bindlessHeap,
    const MeshletStreamUserPush& push,
    uint32_t threadCount,
    Buffer& pageTableBuffer,
    ResourceState& pageTableState,
    Buffer& requestBuffer,
    ResourceState& requestBufferState,
    PipelineStageBits beforeShaderStages,
    SyncScope trailingConsumer)
{
    if (threadCount == 0) {
        return {};
    }
    if (!ready()) {
        return makeError(Error::Failure);
    }

    if (auto commandResult = transitionBuffers(commandBuffer, {{
        {&pageTableBuffer, &pageTableState},
        {&requestBuffer, &requestBufferState},
    }}, ResourceState::General, false, PipelineStageBits::ComputeShader, beforeShaderStages); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.bindBindlessHeap(bindlessHeap); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.bindExecution((traversalPipeline_)->execution(), &push, sizeof(push)); !commandResult) { return commandResult; }
    const uint64_t groups = (uint64_t(threadCount) + 63u) / 64u;
    if (auto commandResult = commandBuffer.dispatch(static_cast<uint32_t>(std::min<uint64_t>(groups, 65535u)),
        static_cast<uint32_t>((groups + 65534u) / 65535u), 1); !commandResult) { return commandResult; }
    if (trailingConsumer.stages == PipelineStageBits::None) {
        return {};
    }
    return recordMemoryBarrier(commandBuffer,
        {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        trailingConsumer);
}

Result<> MeshletStreamRuntime::ActiveBuildPass::initialize(Device& device, std::string& log, PipelineCache* pipelineCache)
{
    profiling::CPUPhase phase("streamInit.activeShader");
    Result<> result = createSlangShaderModule(
        device,
        kMeshletStreamShaderModuleName,
        kMeshletStreamActiveBuildEntryPoint,
        activeBuildShader_,
        log);
    if (!result) {
        return result;
    }

    phase.next("streamInit.activePipeline");
    result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
        .computeShader = {activeBuildShader_.get(), "main"},
        .usesBindlessHeap = true,
        .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
        .pipelineCache = pipelineCache,
    }).transform([&](auto rhiValue) { activeBuildPipeline_ = std::move(rhiValue); });
    if (!result || activeBuildPipeline_ == nullptr) {
        log += resultMessage("createComputePipeline(MeshletStreamRuntime active build)", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    phase.next("streamInit.cooperativeShader");
    result = createSlangShaderModule(device, kMeshletStreamShaderModuleName,
        kMeshletStreamCooperativeBuildEntryPoint, cooperativeShader_, log);
    if (!result) { return result; }
    phase.next("streamInit.cooperativePipeline");
    result = ShaderRegistry::instance().getComputePipeline(device, {
        .computeShader = {cooperativeShader_.get(), "main"},
        .usesBindlessHeap = true,
        .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
        .pipelineCache = pipelineCache,
    }).transform([&](auto rhiValue) { cooperativePipeline_ = std::move(rhiValue); });
    if (!result) {
        log += resultMessage("createComputePipeline(MeshletStreamRuntime cooperative LOD)", result);
        return result;
    }
    result = createSlangShaderModule(device, kMeshletStreamShaderModuleName,
        kMeshletStreamDemandEntryPoint, demandShader_, log);
    if (!result) { return result; }
    result = ShaderRegistry::instance().getComputePipeline(device, {
        .computeShader = {demandShader_.get(), "main"},
        .usesBindlessHeap = true,
        .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
        .pipelineCache = pipelineCache,
    }).transform([&](auto rhiValue) { demandPipeline_ = std::move(rhiValue); });
    if (!result) { return result; }
    const auto& caps = device.capabilities();
    subgroupSize_ = caps.subgroupSize;
    if (caps.computeSubgroupBallotArithmetic && caps.subgroupSize == 32u &&
        caps.minSubgroupSize == 32u && caps.maxSubgroupSize == 32u) {
        phase.next("streamInit.frontier32Shader");
        result = createSlangShaderModule(device, kMeshletStreamShaderModuleName,
            kMeshletStreamCooperativeBuild32EntryPoint, frontier32Shader_, log);
        if (!result) { return result; }
        phase.next("streamInit.frontier32Pipeline");
        result = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {frontier32Shader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
            .pipelineCache = pipelineCache,
        }).transform([&](auto value) { frontier32Pipeline_ = std::move(value); });
        if (!result) { return result; }
    }
    phase.next("streamInit.lodCacheStatus");
    spdlog::info("[MeshletStreamRuntime] LOD PSO cache enabled={} activeHit={} cooperativeHit={}",
        pipelineCache != nullptr, activeBuildPipeline_->pipelineCacheHit(), cooperativePipeline_->pipelineCacheHit());
    return {};
}

Result<> MeshletStreamRuntime::ActiveBuildPass::dispatch(
    CommandBuffer& commandBuffer,
    BindlessHeap& bindlessHeap,
    const MeshletStreamUserPush& push,
    uint32_t threadCount,
    Buffer& activeGroupBuffer,
    ResourceState& activeGroupBufferState,
    Buffer& activeHeaderBuffer,
    ResourceState& activeHeaderBufferState,
    Buffer& pageTableBuffer,
    ResourceState& pageTableState,
    Buffer& requestBuffer,
    ResourceState& requestBufferState,
    Buffer& drawIndirectBuffer,
    ResourceState& drawIndirectBufferState,
    Buffer& traversalHeaderBuffer,
    ResourceState& traversalHeaderBufferState,
    Buffer& traversalWorkBuffer,
    ResourceState& traversalWorkBufferState,
    bool frontierWave32,
    bool synchronizeBuffers)
{
    if (threadCount == 0) {
        return {};
    }
    if (!ready()) {
        return makeError(Error::Failure);
    }

    if (synchronizeBuffers) {
        if (auto commandResult = transitionBuffers(commandBuffer, {{
            {&activeGroupBuffer, &activeGroupBufferState},
            {&activeHeaderBuffer, &activeHeaderBufferState},
            {&pageTableBuffer, &pageTableState},
            {&requestBuffer, &requestBufferState},
            {&drawIndirectBuffer, &drawIndirectBufferState},
            {&traversalHeaderBuffer, &traversalHeaderBufferState},
            {&traversalWorkBuffer, &traversalWorkBufferState},
        }}, ResourceState::General, false, PipelineStageBits::ComputeShader); !commandResult) { return commandResult; }
    }
    if (auto commandResult = commandBuffer.bindBindlessHeap(bindlessHeap); !commandResult) { return commandResult; }
    const bool cooperative = push.activeBuildPhase == kMeshletStreamActiveBuildFrontierPhase ||
        push.activeBuildPhase == kMeshletStreamActiveBuildEmitPhase ||
        push.activeBuildPhase == kMeshletStreamActiveBuildPrefetchPhase ||
        push.activeBuildPhase == kMeshletStreamActiveBuildClearPhase ||
        push.activeBuildPhase == kMeshletStreamActiveBuildMaskPhase ||
        push.activeBuildPhase == kMeshletStreamActiveBuildPersistentFrontierPhase ||
        push.activeBuildPhase == kMeshletStreamActiveBuildPersistentFrontierTilesPhase ||
        push.activeBuildPhase == kMeshletStreamActiveBuildPersistentFrontierCompactPhase;
    const bool demand = push.activeBuildPhase == kMeshletStreamActiveBuildDemandPhase ||
        push.activeBuildPhase == kMeshletStreamActiveBuildDemandResetPhase;
    const bool useWave32 = frontierWave32 &&
        (push.activeBuildPhase == kMeshletStreamActiveBuildFrontierPhase ||
         push.activeBuildPhase == kMeshletStreamActiveBuildEmitPhase ||
         push.activeBuildPhase == kMeshletStreamActiveBuildPersistentFrontierPhase ||
         push.activeBuildPhase == kMeshletStreamActiveBuildPersistentFrontierTilesPhase ||
         push.activeBuildPhase == kMeshletStreamActiveBuildPersistentFrontierCompactPhase);
    const auto& pipeline = useWave32
        ? frontier32Pipeline_ : demand ? demandPipeline_ : cooperative ? cooperativePipeline_ : activeBuildPipeline_;
    if (auto commandResult = commandBuffer.bindExecution(pipeline->execution(), &push, sizeof(push)); !commandResult) { return commandResult; }
    const uint32_t groups = cooperative ? threadCount : threadCount / 64u + (threadCount % 64u != 0u ? 1u : 0u);
    {
        std::optional<profiling::NvPerfRange> counterRange;
        if (profiling::nvPerfPassActive()) {
            const char* rangeName = push.activeBuildPhase == kMeshletStreamActiveBuildClearPhase ? "Streaming/Seed"
                : push.activeBuildPhase == kMeshletStreamActiveBuildDemandPhase ? "Streaming/Demand"
                : push.activeBuildPhase == kMeshletStreamActiveBuildFrontierPhase ? "Streaming/Frontier" : nullptr;
            if (rangeName) {
                const bool wave32 = frontierWave32 && push.activeBuildPhase == kMeshletStreamActiveBuildFrontierPhase;
                const auto* shader = demand ? demandShader_.get() : wave32 ? frontier32Shader_.get() : cooperativeShader_.get();
                const nlohmann::json identity{
                    {"phase", push.activeBuildPhase}, {"threadCount", threadCount},
                    {"dispatchXYZ", {std::min(groups, 65535u), (groups + 65534u) / 65535u, 1u}},
                    {"module", kMeshletStreamShaderModuleName},
                    {"entryPoint", demand ? kMeshletStreamDemandEntryPoint : wave32 ? kMeshletStreamCooperativeBuild32EntryPoint : kMeshletStreamCooperativeBuildEntryPoint},
                    {"spirvHash", std::to_string(shader->contentHash())}, {"workgroupSize", wave32 ? 32u : 64u},
                    {"subgroupSize", subgroupSize_},
                    {"queue", "graphics"}, {"scope", "production-dispatch-only-excludes-barriers"}};
                counterRange.emplace(commandBuffer, rangeName, identity);
            }
        }
        if (auto commandResult = commandBuffer.dispatch(std::min(groups, 65535u), (groups + 65534u) / 65535u, 1); !commandResult) { return commandResult; }
    }
    if (synchronizeBuffers) {
        if (auto commandResult = recordMemoryBarrier(commandBuffer,
            {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite});
            !commandResult) { return commandResult; }
    }
    return {};
}

int MeshletStreamRuntime::GPUBLASAllocator::phaseSlot(uint32_t phase)
{
    switch (phase) {
    case 0u: return 0;
    case 1u: return 1;
    case 2u: return 2;
    case 3u: return 3;
    case 5u: return 4;
    case 6u: return 5;
    case 8u: return 6;
    default: return -1;
    }
}

Result<> MeshletStreamRuntime::GPUBLASAllocator::initialize(Device& device, Buffer& owners, Buffer& header, Buffer& infos,
    Buffer& sizes, Buffer& addresses, Buffer& arena, uint64_t referenceAddress, uint32_t count,
    uint64_t stagingBytes, const ClusterAccelerationStructureProperties& properties,
    uint32_t moveBudget, Buffer& priorityState,
    uint64_t importanceAddress, uint64_t priorityOrderAddress, uint64_t priorityCacheControlAddress, uint32_t referenceCapacity,
    uint32_t buildCapacity, QueueAccessBits feedbackQueueAccess, std::string& log, PipelineCache* pipelineCache)
{
    ownerCount = count;
    relocateBudget = moveBudget;
    referenced = {&owners, &header, &infos, &sizes, &addresses, &priorityState};
    const auto buffer = [&](uint64_t bytes, std::unique_ptr<Buffer>& output, std::string_view label,
                            MemoryLocation location = MemoryLocation::Device,
                            BufferUsageBits usage = kDefaultBufferUsage,
                            QueueAccessBits queueAccess = QueueAccessBits::Graphics) {
        return createNamedBuffer(device, {.size = bytes, .usage = usage, .memoryLocation = location, .queueAccess = queueAccess},
            output, log, label);
    };
    Result<> result;
    const uint64_t nodeCount = uint64_t(count) * 4u + 1u;
    if (nodeCount > UINT32_MAX) { return makeError(Error::OutOfMemory); }
    if (!(result = buffer(kBLASAllocatorStateWords * 4u, state, "BLAS allocator state",
            MemoryLocation::Device, kDefaultBufferUsage, feedbackQueueAccess)) ||
        !(result = buffer(nodeCount * sizeof(MeshletStreamBLASAllocatorGap), gaps, "BLAS allocator gaps")) ||
        !(result = buffer(uint64_t(count) * sizeof(MeshletStreamBLASAllocatorAllocation), allocations, "BLAS allocations")) ||
        !(result = buffer(uint64_t(count) * 4u, buildOwners, "BLAS build owners")) ||
        !(result = buffer(uint64_t(count) * 16u, moveSources, "BLAS move sources")) ||
        !(result = buffer(uint64_t(count) * 16u, moveDestinations, "BLAS move destinations", MemoryLocation::Device,
            BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress | BufferUsageBits::AccelerationStructureStorage)) ||
        !(result = buffer(8u, moveCounts, "BLAS move counts")) ||
        !(result = buffer(sizeof(MeshletStreamBLASAllocatorParameters), parameters,
            "BLAS allocator parameters", MemoryLocation::HostUpload))) { return result; }
    if (!(result = buffer(stagingBytes, staging, "BLAS implicit build staging", MemoryLocation::Device,
            BufferUsageBits::AccelerationStructureStorage | BufferUsageBits::ShaderDeviceAddress))) { return result; }
    if (moveBudget != 0u && !(result = buffer(moveBudget, relocationStaging, "BLAS relocation staging",
            MemoryLocation::Device, BufferUsageBits::AccelerationStructureStorage |
                BufferUsageBits::ShaderDeviceAddress))) { return result; }
    auto moveSizes = device.queryClusterAccelerationStructureMoveSizes(count,
        std::max<uint64_t>(arena.desc().size, moveBudget), ClusterAccelerationStructureObjectType::BottomLevel);
    if (!moveSizes) { return makeError(moveSizes.error()); }
    if (!(result = buffer(moveSizes->updateScratchSize + properties.scratchAlignment,
            scratch, "BLAS move scratch"))) { return result; }
    const MeshletStreamBLASAllocatorParameters params{
        state->deviceAddress(), gaps->deviceAddress(), allocations->deviceAddress(), owners.deviceAddress(),
        header.deviceAddress(), infos.deviceAddress(), buildOwners->deviceAddress(), sizes.deviceAddress(),
        addresses.deviceAddress(), moveSources->deviceAddress(), moveDestinations->deviceAddress(), moveCounts->deviceAddress(),
        referenceAddress, arena.deviceAddress(), count, uint32_t(properties.bottomLevelStorageAlignment),
        uint32_t(arena.desc().size), moveBudget, uint32_t(nodeCount), std::min(count, 256u), 0u, 0u,
        relocationStaging ? relocationStaging->deviceAddress() : 0u,
        priorityOrderAddress, importanceAddress, referenceCapacity, buildCapacity, priorityCacheControlAddress};
    if (!(result = updateHostBuffer(*parameters, &params, sizeof(params)))) { return result; }
    parameterValues = params;
    static constexpr std::array<const char*, kPhasePipelineCount> kPhaseEntries{
        "allocatorInitMain",
        "allocatorReleaseMain",
        "allocatorAllocateMain",
        "allocatorCommitMain",
        "allocatorDiffMain",
        "allocatorPrepareMain",
        "allocatorFinishMain",
    };
    for (size_t slot = 0; slot < kPhasePipelineCount; ++slot) {
        ShaderCompileResult compiled;
        result = ShaderRegistry::instance().getShader({.moduleName = "Features/GPUDriven/StreamBLASAllocator",
            .entryPointName = kPhaseEntries[slot], .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, log)
            .transform([&](auto value) { compiled = std::move(value); });
        if (!result) { return result; }
        std::string debugName = std::string("StreamBLASAllocator.") + kPhaseEntries[slot];
        result = ShaderRegistry::instance().getShaderModule(device, {.spirv = compiled.spirv,
            .debugName = debugName.c_str()}).transform([&](auto value) { shaders[slot] = std::move(value); });
        if (!result) { return result; }
        result = ShaderRegistry::instance().getComputePipeline(device, {.computeShader = {shaders[slot].get(), "main"},
            .usesBindlessHeap = true, .bindlessUserPushDataSize = sizeof(MeshletStreamBLASAllocatorPush),
            .pipelineCache = pipelineCache}).transform([&](auto value) { pipelines[slot] = std::move(value); });
        if (!result) { return result; }
    }
    return {};
}

Result<> MeshletStreamRuntime::GPUBLASAllocator::barrier(CommandBuffer& commandBuffer, Buffer& buffer)
{
    const BufferBarrierDesc barrier{.buffer = &buffer,
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
    return commandBuffer.synchronize({.buffers = {&barrier, 1}});
}

Result<> MeshletStreamRuntime::GPUBLASAllocator::dispatch(CommandBuffer& commandBuffer, BindlessHeap& heap, uint32_t phase)
{
    for (Buffer* buffer : referenced) {
        if (auto result = commandBuffer.retainResource(buffer->retainAllocation()); !result) { return result; }
    }
    for (Buffer* buffer : {state.get(), gaps.get(), allocations.get(), buildOwners.get(), moveSources.get(),
             moveDestinations.get(), moveCounts.get(), parameters.get()}) {
        if (auto result = commandBuffer.retainResource(buffer->retainAllocation()); !result) { return result; }
    }
    const MemoryBarrierDesc dependency{
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
    if (auto result = commandBuffer.synchronize({.memory = {&dependency, 1}}); !result) { return result; }
    if (auto result = commandBuffer.bindBindlessHeap(heap); !result) { return result; }
    const int slot = phaseSlot(phase);
    if (slot < 0 || !pipelines[size_t(slot)]) { return makeError(Error::InvalidArgument); }
    const MeshletStreamBLASAllocatorPush push{parameters->deviceAddress(), phase, 0u};
    if (auto result = commandBuffer.bindExecution(pipelines[size_t(slot)]->execution(), &push, sizeof(push)); !result) { return result; }
    const bool parallel = phase == 0u || phase == 3u || phase == 4u || phase == 5u || phase == 6u;
    const uint32_t groups = parallel ? (ownerCount + 63u) / 64u : 1u;
    return commandBuffer.dispatch(std::min(groups, 65535u), (groups + 65534u) / 65535u, 1u);
}

Result<> MeshletStreamRuntime::GPUBLASAllocator::initializeOnGPU(CommandBuffer& commands, BindlessHeap& heap)
{
    if (*initialized) { return {}; }
    if (auto result = dispatch(commands, heap, 0u); !result) { return result; }
    return commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
        [value = initialized] { *value = true; }, nullptr));
}

Result<> MeshletStreamRuntime::GPUBLASAllocator::resetDiagnostic(uint32_t storageBytes, uint64_t priorityOrder, uint64_t priorityCacheControl)
{
    auto values = parameterValues;
    values.storageBytes = storageBytes;
    values.priorityOrder = priorityOrder;
    values.priorityCacheControl = priorityCacheControl;
    if (auto result = updateHostBuffer(*parameters, &values, sizeof(values)); !result) { return result; }
    parameterValues = values;
    *initialized = false;
    return {};
}

Result<> MeshletStreamRuntime::GPUBLASAllocator::move(CommandBuffer& commands, Buffer& arena, uint32_t list, bool stageClean)
{
    const uint64_t offset = uint64_t(list) * ownerCount * sizeof(uint64_t);
    auto sources = moveSources->slice({offset, uint64_t(ownerCount) * 8u});
    auto destinations = moveDestinations->slice({offset, uint64_t(ownerCount) * 8u});
    auto count = moveCounts->slice({uint64_t(list) * 4u, 4u});
    auto work = scratch->slice();
    auto sourceStorage = (list == 0 ? staging.get() : stageClean ? &arena : relocationStaging.get())->slice();
    auto targetStorage = (stageClean ? relocationStaging.get() : &arena)->slice();
    if (!sources || !destinations || !count || !work || !sourceStorage || !targetStorage) {
        return makeError(Error::InvalidArgument);
    }
    return commands.moveClusterAccelerationStructuresIndirect({
        .maxObjectCount = ownerCount,
        .maxMovedBytes = list == 0 ? arena.desc().size : relocateBudget,
        .sourceAddressBuffer = *sources, .destinationAddressBuffer = *destinations,
        .objectCountBuffer = *count, .scratchBuffer = *work,
        .sourceStorageBuffer = *sourceStorage, .destinationStorageBuffer = *targetStorage,
        .objectType = ClusterAccelerationStructureObjectType::BottomLevel});
}

Result<> MeshletStreamRuntime::BLASInputPass::initialize(Device& device, std::string& log, PipelineCache* pipelineCache)
{
    Result<> result = createSlangShaderModule(
        device,
        kMeshletStreamShaderModuleName,
        kMeshletStreamBLASInputEntryPoint,
        blasInputShader_,
        log);
    if (!result) {
        return result;
    }

    result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
        .computeShader = {blasInputShader_.get(), "main"},
        .usesBindlessHeap = true,
        .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
        .pipelineCache = pipelineCache,
    }).transform([&](auto rhiValue) { blasInputPipeline_ = std::move(rhiValue); });
    if (!result || blasInputPipeline_ == nullptr) {
        log += resultMessage("createComputePipeline(MeshletStreamRuntime BLAS input)", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    return {};
}

Result<> MeshletStreamRuntime::BLASInputPass::dispatch(
    CommandBuffer& commandBuffer,
    BindlessHeap& bindlessHeap,
    const MeshletStreamUserPush& push,
    uint32_t threadCount,
    Buffer& activeGroupBuffer,
    ResourceState& activeGroupBufferState,
    Buffer& activeHeaderBuffer,
    ResourceState& activeHeaderBufferState,
    Buffer& blasHeaderBuffer,
    ResourceState& blasHeaderBufferState,
    Buffer& instanceBlasBuffer,
    ResourceState& instanceBlasBufferState,
    Buffer& blasBuildInfoBuffer,
    ResourceState& blasBuildInfoBufferState,
    Buffer& blasClusterReferenceBuffer,
    ResourceState& blasClusterReferenceBufferState,
    bool oneWorkgroupPerItem)
{
    if (threadCount == 0) {
        return {};
    }
    if (!ready()) {
        return makeError(Error::Failure);
    }

    const bool indirect = (threadCount & 0x80000000u) != 0u;
    const std::array<BufferTransitionRef, 6> refs{{
        {&activeGroupBuffer, &activeGroupBufferState},
        {&activeHeaderBuffer, &activeHeaderBufferState},
        {&blasHeaderBuffer, &blasHeaderBufferState},
        {&instanceBlasBuffer, &instanceBlasBufferState},
        {&blasBuildInfoBuffer, &blasBuildInfoBufferState},
        {&blasClusterReferenceBuffer, &blasClusterReferenceBufferState},
    }};
    if (auto commandResult = transitionBuffers(commandBuffer, refs, ResourceState::General, false,
            PipelineStageBits::ComputeShader); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.bindBindlessHeap(bindlessHeap); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.bindExecution((blasInputPipeline_)->execution(), &push, sizeof(push)); !commandResult) { return commandResult; }
    if (indirect) {
        const uint64_t offsetBytes = static_cast<uint64_t>(threadCount & 0x7fffffffu);
        auto slice = activeHeaderBuffer.slice({offsetBytes, 12u});
        if (!slice) { return makeError(slice.error()); }
        if (auto commandResult = commandBuffer.dispatchIndirect(*slice); !commandResult) { return commandResult; }
    } else {
        const uint32_t workgroupCount = oneWorkgroupPerItem ? threadCount : (threadCount + 63u) / 64u;
        // Cooperative RT phases flatten this guaranteed Vulkan-sized X grid;
        // large unique-primitive scenes therefore do not exceed dispatch limits.
        const uint32_t workgroupCountX = oneWorkgroupPerItem ? std::min(workgroupCount, 65535u) : workgroupCount;
        const uint32_t workgroupCountY = oneWorkgroupPerItem ? (workgroupCount - 1u) / 65535u + 1u : 1u;
        if (auto commandResult = commandBuffer.dispatch(workgroupCountX, workgroupCountY, 1); !commandResult) { return commandResult; }
    }
    // One compute memory barrier covers all RT/BLAS storage & indirect buffers
    // instead of 11 separate per-buffer pipeline barriers per dispatch.
    return recordMemoryBarrier(commandBuffer,
        {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect | PipelineStageBits::AccelerationStructureBuild,
         AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead | AccessBits::AccelerationStructureRead});
}

Result<> MeshletStreamRuntime::GPUFallbackPass::initialize(Device& device, std::string& log)
{
    device_ = &device;
    auto shader = ShaderRegistry::instance().getShader({
        .moduleName = "Features/GPUDriven/StreamFallbackBLAS", .entryPointName = "streamFallbackBLASMain",
        .searchPath = kMeshletStreamShaderSearchPath}, log);
    if (!shader) { return makeError(shader.error()); }
    return kernel_.initialize(device, {.spirv = shader->spirv,
        .parameters = parameterAbi<Push>(kABI, ParameterTransport::InlinePush),
        .debugName = "StreamFallbackBLAS"}, log);
}

Result<> MeshletStreamRuntime::GPUFallbackPass::populateWorkspace(
    MeshletStreamRuntime& runtime, Device& device, FallbackBLASBuild::Workspace& workspace, std::string& log)
{
    device_ = &device;
    primitiveCount_ = uint32_t(runtime.fallbackBlasPrimitives_.size());
    maxReferences_ = 0;
    std::vector<uint32_t> metadata;
    std::vector<uint32_t> pages;
    uint64_t references = 0;
    for (const auto& primitive : runtime.fallbackBlasPrimitives_) {
        const auto groups = runtime.asset_.primitiveTerminalGroups(primitive.primitiveIndex);
        metadata.insert(metadata.end(), {primitive.primitiveIndex, primitive.referenceCount,
            uint32_t(primitive.referenceOffset), uint32_t(primitive.referenceOffset >> 32u),
            uint32_t(primitive.storageOffset), uint32_t(primitive.storageOffset >> 32u),
            uint32_t(pages.size() / 2u), uint32_t(groups.size())});
        for (auto group : groups) {
            const auto page = runtime.asset_.groups()[group].pageIndex;
            pages.insert(pages.end(), {page, runtime.asset_.pages()[page].clusterCount});
        }
        references += primitive.referenceCount;
        maxReferences_ = std::max(maxReferences_, primitive.referenceCount);
    }
    if (references > UINT32_MAX) {
        log = "GPU fallback reference table exceeds shader indexing capacity";
        return makeError(Error::InvalidArgument);
    }
    totalReferences_ = uint32_t(references);
    auto upload = [&](const std::vector<uint32_t>& data, std::unique_ptr<Buffer>& target) -> Result<> {
        auto result = createHostStorageBuffer(device, data.size() * sizeof(uint32_t), target, log, "GPU fallback metadata");
        if (!result) { return result; }
        auto* mapped = target->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(mapped, data.data(), data.size() * sizeof(uint32_t));
        target->flush();
        target->unmap();
        return {};
    };
    if (auto r = upload(metadata, workspace.metadata); !r) { return r; }
    if (auto r = upload(pages, workspace.pages); !r) { return r; }
    auto allocate = [&](uint64_t bytes, std::unique_ptr<Buffer>& target, BufferUsageBits extra = BufferUsageBits::None) {
        return createNamedBuffer(device, {.size = bytes,
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress |
                BufferUsageBits::AccelerationStructureBuildInput | extra,
            .memoryLocation = MemoryLocation::Device}, target, log, "GPU fallback inputs");
    };
    if (auto r = allocate(uint64_t(primitiveCount_) * 16u, workspace.infos); !r) { return r; }
    if (auto r = allocate(uint64_t(primitiveCount_) * 8u, workspace.destinations, BufferUsageBits::AccelerationStructureStorage); !r) { return r; }
    if (auto r = allocate(uint64_t(primitiveCount_) * 4u, workspace.selected); !r) { return r; }
    if (auto r = allocate(4u, workspace.count); !r) { return r; }
    auto sizes = device.queryClusterAccelerationStructureBottomLevelBuildSizes({
        .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
        .maxClusterCountPerAccelerationStructure = maxReferences_,
        .maxTotalClusterCount = totalReferences_, .maxAccelerationStructureCount = primitiveCount_});
    if (!sizes) { return makeError(sizes.error()); }
    const auto properties = device.queryClusterAccelerationStructureProperties();
    if (!properties) { return makeError(properties.error()); }
    return allocate(sizes->buildScratchSize + properties->scratchAlignment, workspace.scratch);
}

Result<> MeshletStreamRuntime::GPUFallbackPass::record(MeshletStreamRuntime& runtime, CommandBuffer& commands)
{
    const bool forceDynamicRebuild = runtime.pendingDynamicFallbackBlasRebuild_;
    if (!forceDynamicRebuild && std::all_of(runtime.fallbackBlasPrimitives_.begin(), runtime.fallbackBlasPrimitives_.end(),
            [](const auto& fallback) { return fallback.recorded(); })) {
        return {};
    }
    if (auto r = commands.retainResource(runtime.fallbackBuild_->workspace); !r) { return r; }
    auto& workspace = *runtime.fallbackBuild_->workspace;
    ParameterWriter writer(*device_, *runtime.registry_, RenderFrameContext::from(commands));
    Push push{writer.buffer(workspace.metadata.get()).index, writer.buffer(workspace.pages.get()).index,
        writer.buffer(runtime.clasPool_->pageTableBuffer()).index,
        writer.buffer(runtime.clasPool_->clusterAddressBuffer()).index,
        writer.buffer(workspace.references.get()).index,
        writer.buffer(workspace.infos.get()).index, writer.buffer(workspace.destinations.get()).index,
        writer.buffer(workspace.count.get()).index, writer.buffer(workspace.selected.get()).index,
        writer.buffer(runtime.fallbackBlasAddressBuffer_.get()).index, primitiveCount_, 0u,
        workspace.references->deviceAddress(), runtime.fallbackBlasStorageBuffer_->deviceAddress()};
    writer.retain(runtime.fallbackBlasStorageBuffer_->retainAllocation());
    if (auto r = writer.status(); !r) { return r; }
    const MemoryBarrierDesc barrier{.before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
    auto dispatch = [&](uint32_t phase, uint32_t groups) -> Result<> {
        push.phase = phase;
        auto parameters = writer.encode(push, kABI, ParameterTransport::InlinePush);
        if (!parameters) { return makeError(parameters.error()); }
        auto r = kernel_.dispatch(commands, *parameters, std::min(groups, 65535u), (groups - 1u) / 65535u + 1u);
        if (!r) { return r; }
        return commands.synchronize({.memory = {&barrier, 1}});
    };
    commands.hostWriteBarrier();
    if (auto r = commands.synchronize({.memory = {&barrier, 1}}); !r) { return r; }
    if (auto r = dispatch(0u, 1u); !r) { return r; }
    if (auto r = dispatch(1u | (forceDynamicRebuild ? 0x80000000u : 0u), primitiveCount_); !r) { return r; }
    const auto infos = workspace.infos->slice();
    const auto destinations = workspace.destinations->slice();
    const auto count = workspace.count->slice();
    const auto scratch = workspace.scratch->slice();
    const auto storage = runtime.fallbackBlasStorageBuffer_->slice();
    if (!infos || !destinations || !count || !scratch || !storage) { return makeError(Error::InvalidArgument); }
    auto result = commands.buildClusterAccelerationStructureBottomLevels({
        .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
        .destinationMode = ClusterAccelerationStructureDestinationMode::Explicit,
        .maxClusterCountPerAccelerationStructure = maxReferences_,
        .maxTotalClusterCount = totalReferences_, .maxAccelerationStructureCount = primitiveCount_,
        .buildInfoBuffer = *infos, .buildInfoStride = 16u, .buildInfoCountBuffer = *count,
        .destinationStorageBuffer = *storage, .destinationAddressBuffer = *destinations, .scratchBuffer = *scratch});
    if (!result) { return result; }
    if (auto r = commands.synchronize({.memory = {&barrier, 1}}); !r) { return r; }
    if (auto r = dispatch(2u, primitiveCount_); !r) { return r; }

    // This delayed mirror only completes the editor's startup readiness gate.
    // GPU BLAS publication above has already happened without host feedback.
    const bool rootsReady = std::all_of(runtime.lockedFallbackPages_.begin(), runtime.lockedFallbackPages_.end(),
        [&](uint32_t page) { return runtime.clasPool_->pageHasClas(page); });
    if (rootsReady) {
        auto publication = runtime.fallbackBuildPublication(primitiveCount_);
        if (auto r = commands.addSubmissionTransaction(publication); !r) { return r; }
        for (auto& fallback : runtime.fallbackBlasPrimitives_) {
            fallback.built = true;
            fallback.buildTransaction = publication;
        }
    }
    runtime.pendingDynamicFallbackBlasRebuild_ = false;
    runtime.sceneReadinessCache_->valid = false;
    return {};
}

Result<> MeshletStreamRuntime::TLASInputPass::initialize(Device& device, std::string& log, PipelineCache* pipelineCache)
{
    Result<> result = createSlangShaderModule(
        device,
        kMeshletStreamShaderModuleName,
        kMeshletStreamTLASInputEntryPoint,
        tlasInputShader_,
        log);
    if (!result) {
        return result;
    }
    result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
        .computeShader = {tlasInputShader_.get(), "main"},
        .usesBindlessHeap = true,
        .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
        .pipelineCache = pipelineCache,
    }).transform([&](auto rhiValue) { tlasInputPipeline_ = std::move(rhiValue); });
    if (!result || tlasInputPipeline_ == nullptr) {
        log += resultMessage("createComputePipeline(MeshletStreamRuntime TLAS input)", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    return {};
}

Result<> MeshletStreamRuntime::TLASInputPass::dispatch(
    CommandBuffer& commandBuffer,
    BindlessHeap& bindlessHeap,
    const MeshletStreamUserPush& push,
    uint32_t threadCount,
    Buffer& instanceBlasBuffer,
    ResourceState& instanceBlasBufferState,
    Buffer& tlasInstanceBuffer,
    ResourceState& tlasInstanceBufferState)
{
    if (threadCount == 0) {
        return {};
    }
    if (!ready()) {
        return makeError(Error::Failure);
    }
    if (auto commandResult = commandBuffer.bindBindlessHeap(bindlessHeap); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.bindExecution((tlasInputPipeline_)->execution(), &push, sizeof(push)); !commandResult) { return commandResult; }
    if (auto commandResult = commandBuffer.dispatch((threadCount + 63u) / 64u, 1, 1); !commandResult) { return commandResult; }
    return {};
}

void MeshletStreamRuntime::reset()
{
    // These submissions are detached from the frame that retains the stream.
    // Drain them before releasing the source or destination buffers.
    (void)requestCopyTracker_.reset();
    requestCopyCompletion_ = {};
    requestCopyQueue_ = nullptr;
    tessellation_.reset();
    clasSkinning_.reset();
    assemblyExpander_.reset();
    assemblyRayShadow_.reset();
    voxelRasterizer_.reset();
    voxelRayTracing_.reset();
    recomputeTangents_.reset();
    patchSplitter_.reset();
    patchDiceRasterizer_.reset();
    tlasInstanceCapacity_ = 0;
    retiredTlas_.clear();
    retiredTlasBuffers_.clear();
    retiredTlasLeases_.clear();
    instanceMetaAssemblyRevision_ = 0;
    instanceMetaAssemblySlotCount_ = 0;
    ++shadingStateRevision_;
    sceneReadinessCache_ = std::make_shared<SceneReadinessCache>();
    rasterSnapshotFrozen_ = false;
    sourceResidencyFrozen_ = false;
    diagnosticBlasResetEpoch_ = 0;
    ++debugGeneration_;
    debugRequestSourceKnown_ = false;
    tlasBuilt_ = false;
    topLevelBuildPending_ = false;
    residency_.reset();
    asset_.close();
    drawBounds_.reset();
    shadowGeometryRevision_ = 0;
    sceneTransformRevision_ = 0;
    sceneVisibilityRevision_ = 0;
    sceneResourceIdentity_ = 0;
    instanceUpload_.reset();
    runtimeRenderNodeIndices_.clear();
    runtimeRenderNodeRevision_ = 0;
    runtimeRenderNodeMappingRevision_ = 0;
    gpuSceneInstanceMapping_.clear();
    gpuSceneMappingRevision_ = 0;
    boundGpuSceneInstances_ = nullptr;
    boundGpuSceneInstancesAllocation_.reset();
    rasterInstanceCandidates_.clear();
    pageBuffer_.reset();
    activeGroupBuffer_.reset();
    activeHeaderBuffer_.reset();
    pageTableBuffer_.reset();
    requestBuffer_.reset();
    requestReadbacks_.clear();
    shadowRequestReadbacks_.clear();
    device_ = nullptr;
    consumedRequestFrame_ = 0;
    maintenancePrepared_ = false;
    requestClearBuffer_.reset();
    frameUploads_.clear();
    currentUploadSlot_ = 0;
    paramsBuffer_.reset();
    visibleClusterBuffer_.reset();
    rasterBindingsBuffer_.reset();
    fallbackViewConstantsBuffer_.reset();
    residentPageFrames_.clear();
    instanceMetaBuffers_.clear();
    instanceMetaValid_ = false;
    cpuInstances_.clear();
    instanceBuffer_.reset();
    rasterInstanceCandidatesBuffer_.reset();
    primitiveBuffer_.reset();
    lodLevelBuffer_.reset();
    groupBuffer_.reset();
    lodTopologyBuffer_.reset();
    immutableMetadataUpload_.reset();
    deviceImmutableMetadata_ = false;
    lodStateBuffer_.reset();
    demandBuffer_.reset();
    demandHandle_ = {};
    demandBufferState_ = ResourceState::Undefined;
    frontierTailBuffer_.reset();
    frontierTailHandle_ = {};
    frontierTailBufferState_ = ResourceState::Undefined;
    frontierQueueBuffer_.reset();
    frontierQueueHandle_ = {};
    frontierQueueBufferState_ = ResourceState::Undefined;
    frontierQueueCapacity_ = 0;
    demandTaskOffset_ = 0;
    demandTaskCount_ = 0;
    originalTopologyHash_ = 0;
    primitiveMetadataHash_ = 0;
    demandInstanceOffsetsOffset_ = 0;
    distributedPageDemand_ = false;
    currentFrameDistributedDemand_ = true;
    currentFrameQuiescentCutReused_ = false;
    if (quiescentCutState_) { quiescentCutState_->invalidate(); }
    if (assemblyRayShadowCache_) { *assemblyRayShadowCache_ = {}; }
    rtIndirectArgsBuffer_.reset();
    rtIndirectArgsHandle_ = {};
    rtIndirectArgsBufferState_ = ResourceState::Undefined;
    hasValidRasterBindings_ = false;
    currentSlotRasterBindingsValid_ = false;
    lastValidRasterBindings_ = {};
    lastRasterWidth_ = 0;
    lastRasterHeight_ = 0;
    lastRasterHzbValid_ = 0;
    sceneMaterialRevision_ = 0;
    *compactTraversalVisRevision_ = UINT64_MAX;
    *compactRtVisRevision_ = UINT64_MAX;
    *compactTlasVisRevision_ = UINT64_MAX;
    lastConsumedFeedbackFrame_ = 0;
    lastConsumedLoadCounter_ = UINT32_MAX;
    lastConsumedLoadOverflowCounter_ = UINT32_MAX;
    lastConsumedUnloadComplete_ = false;
    currentFrameFrontierWave32_ = false;
    currentFrameFrontierTailDiagnostics_ = false;
    currentFramePersistentFrontierQueue_ = false;
    distributedDemandMinGroups_ = 65536;
    recentDemandGroupTests_ = UINT32_MAX;
    recentDemandStats_ = {};
    lodTransitionHistoryBytes_ = 0;
    recentPrefetchGpuLimit_ = 0;
    recentPrefetchGpuRequests_ = 0;
    recentPrefetchGpuDropped_ = 0;
    lodInstanceOffsetsOffset_ = 0;
    lodStateBufferState_ = ResourceState::Undefined;
    lodHistoryState_ = std::make_shared<MeshletStreamLODHistoryState>();
    rtLodHistoryBytes_ = 0;
    rtLodPolicyRevision_ = 1;
    rtLodDisplayPixelError_ = 1.5f;
    nodeBuffer_.reset();
    drawIndirectBuffer_.reset();
    traversalHeaderBuffer_.reset();
    traversalWorkBuffer_.reset();
    blasHeaderBuffer_.reset();
    blasCacheInitialized_ = std::make_shared<bool>(false);
    gpuBlasAllocator_.reset();
    recentBlasAllocatorState_ = {};
    instanceBlasBuffer_.reset();
    rtRepresentationBuffer_.reset();
    rtRepresentationGroupBuffer_.reset();
    rtRepresentationHeaderBuffer_.reset();
    rtRepresentationStateBuffer_.reset();
    rtRepresentationCacheBuffer_.reset();
    rtRepresentationMetadataBuffer_.reset();
    blasBuildInfoBuffer_.reset();
    blasClusterReferenceBuffer_.reset();
    blasStorageBuffer_.reset();
    blasScratchBuffer_.reset();
    blasAddressBuffer_.reset();
    blasSizeBuffer_.reset();
    gpuFallbackPass_.reset();
    fallbackBuild_.reset();
    fallbackBlasStorageBuffer_.reset();
    fallbackBlasAddressBuffer_.reset();
    tlasInstanceBuffer_.reset();
    tlasScratchBuffer_.reset();
    tlas_.reset();
    registry_.reset();
    updatePass_.reset();
    traversalPass_.reset();
    activeBuildPass_.reset();
    blasInputPass_.reset();
    tlasInputPass_.reset();
    clasPool_.reset();
    pendingClasPlans_.clear();
    dynamicClasPlanCache_.clear();
    pendingDynamicClasPages_.clear();
    hasDynamicGeometry_ = false;
    dynamicDisplacementBound_ = 0.0f;
    pendingDynamicBlasRebuild_ = false;
    pendingDynamicFallbackBlasRebuild_ = false;
    pendingClasPages_.clear();
    queuedClasPages_.clear();
    maxClasBuildClusters_ = 0;
    coldPageRetentionFrames_ = 0;
    adaptivePageRetention_ = false;
    geometryReclaimReserveBytes_ = 0;
    geometryDemandReserveBytes_ = 0;
    minPrefetchPageBytes_ = 0;
    clusterRtxEnabled_ = false;
    pageHandle_ = {};
    activeGroupHandle_ = {};
    activeHeaderHandle_ = {};
    pageTableHandle_ = {};
    paramsHandle_ = {};
    visibleClusterHandle_ = {};
    rasterBindingsHandle_ = {};
    fallbackViewConstantsHandle_ = {};
    requestHandle_ = {};
    instanceHandle_ = {};
    rasterInstanceCandidatesHandle_ = {};
    gpuSceneInstanceHandle_ = {};
    primitiveHandle_ = {};
    lodLevelHandle_ = {};
    groupHandle_ = {};
    lodTopologyHandle_ = {};
    lodStateHandle_ = {};
    nodeHandle_ = {};
    drawIndirectHandle_ = {};
    traversalHeaderHandle_ = {};
    traversalWorkHandle_ = {};
    clasAddressHandle_ = {};
    clasPageTableHandle_ = {};
    blasHeaderHandle_ = {};
    instanceBlasHandle_ = {};
    rtRepresentationHandle_ = {};
    rtRepresentationGroupHandle_ = {};
    rtRepresentationHeaderHandle_ = {};
    rtRepresentationStateHandle_ = {};
    rtRepresentationCacheHandle_ = {};
    rtRepresentationMetadataHandle_ = {};
    blasBuildInfoHandle_ = {};
    blasClusterReferenceHandle_ = {};
    fallbackBlasAddressHandle_ = {};
    dynamicBlasAddressHandle_ = {};
    tlasInstanceHandle_ = {};
    pageBufferState_ = ResourceState::Undefined;
    activeGroupBufferState_ = ResourceState::Undefined;
    activeHeaderBufferState_ = ResourceState::Undefined;
    pageTableState_ = ResourceState::Undefined;
    requestBufferState_ = ResourceState::Undefined;
    visibleClusterBufferState_ = ResourceState::Undefined;
    drawIndirectBufferState_ = ResourceState::Undefined;
    traversalHeaderBufferState_ = ResourceState::Undefined;
    traversalWorkBufferState_ = ResourceState::Undefined;
    blasHeaderBufferState_ = ResourceState::Undefined;
    instanceBlasBufferState_ = ResourceState::Undefined;
    rtRepresentationBufferState_ = ResourceState::Undefined;
    rtRepresentationGroupBufferState_ = ResourceState::Undefined;
    rtRepresentationHeaderBufferState_ = ResourceState::Undefined;
    rtRepresentationStateBufferState_ = ResourceState::Undefined;
    rtRepresentationCacheBufferState_ = ResourceState::Undefined;
    blasBuildInfoBufferState_ = ResourceState::Undefined;
    blasClusterReferenceBufferState_ = ResourceState::Undefined;
    tlasInstanceBufferState_ = ResourceState::Undefined;
    pageTableInitialized_ = std::make_shared<bool>(false);
    currentFrameOrderedUploadCount_ = 0;
    recentBlasHeader_ = {};
    requestReadbackValid_ = false;
    frameIndex_ = 0;
    maxResidentPages_ = 0;
    maxPageUploadsPerFrame_ = 0;
    maxUploadBytesPerFrame_ = 0;
    maxGpuPageRequests_ = 0;
    screenSpacePagePriority_ = false;
    viewDrivenPageDemand_ = false;
    prefetchPages_ = false;
    predictivePrefetch_ = true;
    lodTransitionTelemetry_ = false;
    prefetchPredictor_.reset();
    prefetchForecast_ = {};
    previousPrefetchTime_ = 0;
    currentFramePrefetch_ = false;
    recentGpuRequestCount_ = 0;
    maxGpuPageUnloadRequests_ = 0;
    maxUpdatePatches_ = 0;
    residentPageCapacity_ = 0;
    currentResidentPageCount_ = 0;
    maxResidentBytes_ = 0;
    lockedFallbackPages_.clear();
    regionForInstance_.clear();
    publishedRegionInstances_.clear();
    regionPageAdmission_.clear();
    wantedRegions_.clear();
    publishedRegions_.clear();
    wantedTerminalPages_.clear();
    pinnedRegionPages_.clear();
    retiringRegionPages_.clear();
    allRegionTerminalPages_.clear();
    regionCount_ = 0;
    maxLockedRegionPages_ = 0;
    regionPublicationRevision_ = 0;
    regionVisibilityDirty_ = false;
    maxActiveGroups_ = 0;
    rasterCandidateCapacity_ = 0;
    maxActiveGroupClusters_ = 0;
    maxPrimitiveGroupCount_ = 0;
    traversalWorkerCount_ = 0;
    traversalWorkCapacity_ = 0;
    blasClusterReferenceCapacity_ = 0;
    blasBuildCapacity_ = 0;
    blasRepresentationsEnabled_ = false;
    diagnosticBlasStorageBytes_ = 0;
    rtRepresentationCount_ = 0;
    rtRepresentationGroupCapacity_ = 0;
    rtRepresentationStateWordCount_ = 0;
    pageTableMutationSerial_ = 1;
    shadowTrianglePageTableMutationSerial_ = 1;
    shadowTrianglePageMask_.clear();
    shadowObservedPageMask_.reset();
    maxBlasClustersPerBuild_ = 0;
    blasPublicationEpoch_ = std::make_shared<uint32_t>(0);
    blasAddressBufferState_ = ResourceState::Undefined;
    blasClusterReferenceAddress_ = 0;
    fallbackBlasPrimitives_.clear();
    currentFrameUploadCount_ = 0;
    previousFrameParams_ = {};
    previousFrameParamsValid_ = false;
}

bool MeshletStreamRuntime::immutableMetadataReady() const
{
    if (!deviceImmutableMetadata_) { return true; }
    const auto& upload = immutableMetadataUpload_;
    if (upload && upload->completed) { return true; }
    const bool completed = upload && upload->submittedBytes == upload->totalBytes && upload->submission &&
        upload->submission->resolved() && !upload->submission->cancelled() &&
        upload->completion.isSubmitted() && upload->completion.isComplete();
    if (completed) { upload->completed = true; }
    return completed;
}

uint64_t MeshletStreamRuntime::immutableMetadataUploadedBytes() const
{
    return immutableMetadataUpload_ ? immutableMetadataUpload_->submittedBytes : 0;
}

uint64_t MeshletStreamRuntime::immutableMetadataTotalBytes() const
{
    return immutableMetadataUpload_ ? immutableMetadataUpload_->totalBytes : 0;
}

Result<> MeshletStreamRuntime::prepareImmutableMetadataRead(CommandBuffer& commandBuffer) const
{
    if (!immutableMetadataReady()) { return makeError(Error::InvalidArgument); }
    if (!immutableMetadataUpload_) { return {}; }
    // Retain and wait the timeline even after the loader's CPU wait/reset: a
    // consumer may use a different queue from the initial upload queue.
    return addCommandDependency(commandBuffer, immutableMetadataUpload_->completion);
}

Result<> MeshletStreamRuntime::uploadImmutableMetadata(CommandBuffer& commandBuffer, uint64_t maxMetadataBytes)
{
    const auto upload = immutableMetadataUpload_;
    auto* frame = metallic::render::RenderFrameContext::from(commandBuffer);
    if (!upload || !upload->staging || !frame || !frame->recording() || !commandBuffer.recording() ||
        maxMetadataBytes < 4 || (maxMetadataBytes != UINT64_MAX && (maxMetadataBytes % 4u) != 0)) {
        return makeError(Error::InvalidArgument);
    }
    // Do not reuse mapped staging while a previous accepted copy still reads it.
    // A cancelled copy never advances the offset, including a cancelled tail
    // whose frame aggregate covers some other accepted commands.
    if (upload->submission && (!upload->submission->resolved() ||
        (!upload->submission->cancelled() && !upload->completion.isComplete()))) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t offset = upload->submittedBytes;
    if (offset >= upload->totalBytes) { return makeError(Error::InvalidArgument); }
    const uint64_t bytes = std::min({upload->totalBytes - offset, upload->staging->desc().size, maxMetadataBytes});
    const uint64_t groupBytes = groupBuffer_->desc().size;
    const uint64_t groupCopyBytes = offset < groupBytes ? std::min(bytes, groupBytes - offset) : 0;
    const uint64_t topologyOffset = offset > groupBytes ? offset - groupBytes : 0;
    const uint64_t topologyCopyBytes = bytes - groupCopyBytes;
    auto* mapped = static_cast<std::byte*>(upload->staging->map());
    if (!mapped) { return makeError(Error::Failure); }
    if (groupCopyBytes) {
        std::memcpy(mapped, upload->groups.data() + offset, static_cast<size_t>(groupCopyBytes));
    }
    if (topologyCopyBytes) {
        std::memcpy(mapped + groupCopyBytes, upload->topology.data() + topologyOffset,
            static_cast<size_t>(topologyCopyBytes));
    }
    upload->staging->flush({0, bytes});
    upload->staging->unmap();

    auto result = commandBuffer.retainResource(upload);
    if (result) { result = commandBuffer.retainResource(upload->staging->retainAllocation()); }
    for (const auto& lease : {groupHandle_, lodTopologyHandle_}) {
        if (result) { result = registry_->retain(commandBuffer, lease); }
    }
    if (!result) { return result; }
    const BufferBarrierDesc stagingReady{
        .buffer = upload->staging.get(),
        .before = {PipelineStageBits::Host, AccessBits::HostWrite},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        .range = {0, bytes},
    };
    result = commandBuffer.synchronize({.buffers = {&stagingReady, 1}});
    if (!result) { return result; }
    const auto copy = [&](Buffer& destination, uint64_t destinationOffset,
                          uint64_t sourceOffset, uint64_t copyBytes) -> Result<> {
        if (copyBytes == 0) { return {}; }
        const BufferBarrierDesc transferReady{
            .buffer = &destination, .before = {},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {destinationOffset, copyBytes},
        };
        auto copied = commandBuffer.synchronize({.buffers = {&transferReady, 1}});
        if (!copied) { return copied; }
        auto source = upload->staging->slice({sourceOffset, copyBytes});
        if (!source) { return std::unexpected(source.error()); }
        auto target = destination.slice({destinationOffset, copyBytes});
        if (!target) { return std::unexpected(target.error()); }
        copied = commandBuffer.copyBuffer(*source, *target);
        if (!copied) { return copied; }
        const BufferBarrierDesc shaderReady{
            .buffer = &destination,
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            .range = {destinationOffset, copyBytes},
        };
        return commandBuffer.synchronize({.buffers = {&shaderReady, 1}});
    };
    result = copy(*groupBuffer_, offset, 0, groupCopyBytes);
    if (result) { result = copy(*lodTopologyBuffer_, topologyOffset, groupCopyBytes, topologyCopyBytes); }
    if (!result) { return result; }
    const auto weak = std::weak_ptr<ImmutableMetadataUpload>(upload);
    auto transaction = std::make_shared<SubmissionTransaction>(
        [weak, bytes, cache = sceneReadinessCache_] {
            if (auto accepted = weak.lock()) {
                accepted->submittedBytes += bytes;
                ++accepted->uploadBatches;
                if (accepted->submittedBytes == accepted->totalBytes) {
                    std::vector<std::byte>().swap(accepted->groups);
                    std::vector<std::byte>().swap(accepted->topology);
                }
            }
            cache->valid = false;
        },
        [cache = sceneReadinessCache_] { cache->valid = false; });
    result = commandBuffer.addSubmissionTransaction(transaction);
    if (!result) { return result; }
    upload->submission = std::move(transaction);
    upload->completion = frame->completion();
    sceneReadinessCache_->valid = false;
    return {};
}

bool MeshletStreamRuntime::ready() const
{
    return asset_.valid() &&
        registry_ != nullptr &&
        updatePass_ != nullptr &&
        updatePass_->ready() &&
        traversalPass_ != nullptr &&
        traversalPass_->ready() &&
        activeBuildPass_ != nullptr &&
        activeBuildPass_->ready() &&
        pageBuffer_ != nullptr &&
        activeGroupBuffer_ != nullptr &&
        activeHeaderBuffer_ != nullptr &&
        pageTableBuffer_ != nullptr &&
        requestBuffer_ != nullptr &&
        !requestReadbacks_.empty() &&
        requestReadbacks_.front().buffer != nullptr &&
        requestClearBuffer_ != nullptr &&
        paramsBuffer_ != nullptr &&
        visibleClusterBuffer_ != nullptr &&
        rasterBindingsBuffer_ != nullptr &&
        instanceBuffer_ != nullptr &&
        primitiveBuffer_ != nullptr &&
        lodLevelBuffer_ != nullptr &&
        groupBuffer_ != nullptr &&
        lodTopologyBuffer_ != nullptr &&
        lodStateBuffer_ != nullptr &&
        nodeBuffer_ != nullptr &&
        drawIndirectBuffer_ != nullptr &&
        traversalHeaderBuffer_ != nullptr &&
        traversalWorkBuffer_ != nullptr &&
        (clasPool_ == nullptr || clasPool_->ready()) &&
        (!clusterRtxEnabled_ ||
            (blasInputPass_ != nullptr &&
                blasInputPass_->ready() &&
                tlasInputPass_ != nullptr &&
                tlasInputPass_->ready() &&
                blasHeaderBuffer_ != nullptr &&
                instanceBlasBuffer_ != nullptr &&
                blasBuildInfoBuffer_ != nullptr &&
                blasClusterReferenceBuffer_ != nullptr &&
                blasStorageBuffer_ != nullptr &&
                blasScratchBuffer_ != nullptr &&
                blasAddressBuffer_ != nullptr &&
                blasSizeBuffer_ != nullptr &&
                fallbackBlasStorageBuffer_ != nullptr &&
                fallbackBuild_ != nullptr &&
                (!fallbackBuild_->workspace || (fallbackBuild_->workspace->references &&
                    fallbackBuild_->workspace->scratch && fallbackBuild_->workspace->infos &&
                    fallbackBuild_->workspace->destinations)) &&
                fallbackBlasAddressBuffer_ != nullptr &&
                tlasInstanceBuffer_ != nullptr &&
                tlasScratchBuffer_ != nullptr &&
                tlas_ != nullptr &&
                tlas_->valid()));
}

StreamSceneReadiness MeshletStreamRuntime::sceneReadiness() const
{
    auto& cache = *sceneReadinessCache_;
    const bool metadataReady = immutableMetadataReady();
    if (!metadataReady) { cache.valid = false; }
    if (cache.valid || cache.rootsInvalidated) {
        auto value = cache.value;
        value.ready = value.ready && metadataReady;
        return value;
    }
    ++cache.scans;
    StreamSceneReadiness result;
    const bool needsClas = clusterRtxEnabled_ && clasPool_;
    result.requiredPages = static_cast<uint32_t>(lockedFallbackPages_.size()) * (needsClas ? 2u : 1u);
    for (uint32_t page : lockedFallbackPages_) {
        result.completedPages += residency_.pageResident(page) ? 1u : 0u;
        if (needsClas) { result.completedPages += clasPool_->pageHasClas(page) ? 1u : 0u; }
    }
    result.ready = ready() && metadataReady && *pageTableInitialized_ && (result.requiredPages != 0 || regionCount_ != 0) &&
        result.completedPages == result.requiredPages &&
        (!clusterRtxEnabled_ || std::all_of(fallbackBlasPrimitives_.begin(), fallbackBlasPrimitives_.end(),
            [](const auto& fallback) { return fallback.submitted(); }));
    cache.value = result;
    cache.valid = true;
    return result;
}

Result<> MeshletStreamRuntime::initializeRegions(const MeshletStreamRuntimeDesc& desc, std::string& log)
{
    if (desc.regions.empty()) {
        if (!desc.initialRegions.empty()) {
            log = "Initial meshlet stream regions require an instance range directory";
            return makeError(Error::InvalidArgument);
        }
        return {};
    }

    regionCount_ = static_cast<uint32_t>(desc.regions.size());
    maxLockedRegionPages_ = desc.maxLockedFallbackPages;
    regionForInstance_.assign(asset_.instanceCount(), UINT32_MAX);
    std::vector<uint32_t> allRegions;
    for (uint32_t region = 0; region < regionCount_; ++region) {
        const auto& range = desc.regions[region];
        if (range.instanceCount == 0 || uint64_t(range.firstInstance) + range.instanceCount > regionForInstance_.size()) {
            log = "Meshlet stream region instance range is empty or out of bounds";
            return makeError(Error::InvalidArgument);
        }
        for (uint32_t index = range.firstInstance; index < range.firstInstance + range.instanceCount; ++index) {
            if (regionForInstance_[index] != UINT32_MAX) {
                log = "Meshlet stream region instance ranges overlap";
                return makeError(Error::InvalidArgument);
            }
            regionForInstance_[index] = region;
        }
        allRegions.push_back(region);
    }
    publishedRegions_ = desc.initialRegions;
    std::ranges::sort(publishedRegions_);
    publishedRegions_.erase(std::unique(publishedRegions_.begin(), publishedRegions_.end()), publishedRegions_.end());
    if (!publishedRegions_.empty() && publishedRegions_.back() >= regionCount_) {
        log = "Initial meshlet stream region index is out of bounds";
        return makeError(Error::InvalidArgument);
    }
    wantedRegions_ = publishedRegions_;
    publishedRegionInstances_.resize(regionForInstance_.size());
    regionPageAdmission_.resize(asset_.pageCount());
    collectRegionTerminalPages(allRegions, allRegionTerminalPages_);
    updatePublishedRegionInstances();
    updateRegionPageAdmission();
    return {};
}

uint64_t MeshletStreamRuntime::collectRegionTerminalPages(
    std::span<const uint32_t> regions, std::vector<uint32_t>& pages) const
{
    uint64_t terminalInstanceGroups = 0;
    pages.clear();
    for (size_t index = 0; index < regionForInstance_.size(); ++index) {
        const uint32_t region = regionForInstance_[index];
        if (region != UINT32_MAX && !std::ranges::binary_search(regions, region)) { continue; }
        const auto groups = asset_.primitiveTerminalGroups(asset_.instances()[index].primitiveIndex);
        terminalInstanceGroups += groups.size();
        for (const auto group : groups) { pages.push_back(asset_.groups()[group].pageIndex); }
    }
    std::ranges::sort(pages);
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    return terminalInstanceGroups;
}

void MeshletStreamRuntime::updatePublishedRegionInstances()
{
    std::ranges::transform(regionForInstance_, publishedRegionInstances_.begin(), [&](uint32_t region) -> uint8_t {
        return region == UINT32_MAX || std::ranges::binary_search(publishedRegions_, region);
    });
    regionVisibilityDirty_ = true;
}

void MeshletStreamRuntime::updateRegionPageAdmission()
{
    std::vector<uint8_t> enabledPrimitives(asset_.primitiveCount(), 0);
    for (size_t index = 0; index < publishedRegionInstances_.size(); ++index) {
        if (publishedRegionInstances_[index] != 0) { enabledPrimitives[asset_.instances()[index].primitiveIndex] = 1; }
    }
    std::ranges::transform(asset_.pages(), regionPageAdmission_.begin(), [&](const auto& page) {
        return enabledPrimitives[page.primitiveIndex];
    });
    residency_.setPageAdmissionMask(regionPageAdmission_);
}

void MeshletStreamRuntime::retireExcludedRegionPages()
{
    std::erase_if(retiringRegionPages_, [&](uint32_t page) {
        if (regionPageAdmission_[page] != 0 || std::ranges::binary_search(wantedTerminalPages_, page) ||
            !residency_.pageAllocated(page)) { return true; }
        // Queued I/O and already recorded uploads retain their allocation
        // until completion. This also keeps a discarded decode out of the
        // actual I/O failure counts.
        if (residency_.pageResident(page)) { residency_.unloadPage(page); }
        return false;
    });
}

Result<> MeshletStreamRuntime::updateRegionSelection(std::span<const uint32_t> wantedRegions, std::string& log)
{
    log.clear();
    if (!ready() || regionCount_ == 0) {
        log = "Meshlet stream regions are not initialized";
        return makeError(Error::InvalidArgument);
    }
    if (!std::ranges::equal(wantedRegions, wantedRegions_)) {
        std::vector<uint32_t> target(wantedRegions.begin(), wantedRegions.end());
        std::ranges::sort(target);
        target.erase(std::unique(target.begin(), target.end()), target.end());
        if (!target.empty() && target.back() >= regionCount_) {
            log = "Wanted meshlet stream region index is out of bounds";
            return makeError(Error::InvalidArgument);
        }
        std::vector<uint32_t> targetRoots;
        const uint64_t targetGroups = collectRegionTerminalPages(target, targetRoots);
        std::vector<uint32_t> overlap;
        std::ranges::set_union(lockedFallbackPages_, targetRoots, std::back_inserter(overlap));
        uint64_t overlapBytes = 0;
        for (const uint32_t page : overlap) {
            overlapBytes += residency_.storage().allocationSize(scene::meshletStreamDevicePayloadSize(asset_.pages()[page]));
        }
        if (overlap.size() > maxLockedRegionPages_ ||
            (maxResidentPages_ != 0 && overlap.size() > maxResidentPages_) ||
            overlapBytes > residency_.maxResidentBytes() || targetGroups > maxActiveGroups_) {
            log = "Meshlet stream region handoff cannot fit the published and incoming terminal cuts";
            return makeError(Error::InvalidArgument);
        }
        wantedRegions_ = std::move(target);
        wantedTerminalPages_ = std::move(targetRoots);
        std::erase_if(pinnedRegionPages_, [&](uint32_t page) {
            if (std::ranges::binary_search(overlap, page)) { return false; }
            residency_.unpinFallbackPage(page);
            retiringRegionPages_.push_back(page);
            return true;
        });
        residency_.prioritizeFallbackPins(wantedRegions_ != publishedRegions_);
    }

    prepareMaintenance(nullptr, true);
    retireExcludedRegionPages();
    if (wantedRegions_ == publishedRegions_) { return {}; }

    const auto pin = [&](uint32_t page) {
        const auto position = std::ranges::lower_bound(pinnedRegionPages_, page);
        if (position != pinnedRegionPages_.end() && *position == page) { return; }
        if (residency_.tryPinFallbackPage(page)) { pinnedRegionPages_.insert(position, page); }
    };
    // Protect already allocated incoming roots before considering detail victims.
    for (const uint32_t page : wantedTerminalPages_) {
        if (residency_.pageAllocated(page)) { pin(page); }
    }
    for (const uint32_t page : wantedTerminalPages_) {
        if (!residency_.pageAllocated(page)) { pin(page); }
    }
    for (const uint32_t page : pinnedRegionPages_) {
        if (!residency_.pageAllocated(page)) {
            log = "A pinned meshlet stream region terminal page failed to load: " + std::to_string(page);
            return makeError(Error::Failure);
        }
    }
    if (!std::ranges::all_of(wantedTerminalPages_, [&](uint32_t page) {
            return residency_.pageState(page) == MeshletStreamPageResidencyState::LockedFallback;
        })) { return {}; }

    // syncRuntimeScene writes a shared host-upload instance buffer. Older
    // raster, deferred and VSM readers must finish before changing its flags.
    const auto quiesced = residency_.quiesceGeometryUses();
    if (!quiesced) {
        log = "Meshlet stream region handoff could not drain previous geometry readers";
        return std::unexpected(quiesced.error());
    }
    if (!*quiesced) { return {}; }

    publishedRegions_ = wantedRegions_;
    lockedFallbackPages_ = wantedTerminalPages_;
    updatePublishedRegionInstances();
    updateRegionPageAdmission();
    sceneReadinessCache_->valid = false;
    shadowGeometryRevision_ = nextShadowGeometryRevision.fetch_add(1, std::memory_order_relaxed);
    ++regionPublicationRevision_;
    std::erase_if(pinnedRegionPages_, [&](uint32_t page) {
        if (std::ranges::binary_search(lockedFallbackPages_, page)) { return false; }
        residency_.unpinFallbackPage(page);
        return true;
    });
    for (uint32_t page = 0; page < asset_.pageCount(); ++page) {
        if (regionPageAdmission_[page] == 0 && residency_.pageAllocated(page)) { retiringRegionPages_.push_back(page); }
    }
    std::ranges::sort(retiringRegionPages_);
    retiringRegionPages_.erase(std::unique(retiringRegionPages_.begin(), retiringRegionPages_.end()), retiringRegionPages_.end());
    retireExcludedRegionPages();
    residency_.prioritizeFallbackPins(false);
    return {};
}

RayTracingAccelerationStructure* MeshletStreamRuntime::accelerationStructure() const
{
    return tlasBuilt_ ? tlas_.get() : nullptr;
}

void MeshletStreamRuntime::prepareMaintenance(CPUProfileRecorder* profiler, bool allowLegacyReadback)
{
    if (immutableMetadataReady() && immutableMetadataUpload_) { immutableMetadataUpload_->staging.reset(); }
    if (maintenancePrepared_ || rasterSnapshotFrozen_ || sourceResidencyFrozen_ || !ready()) { return; }
    maintenancePrepared_ = true;
    if (!sceneReadinessCache_->value.ready) { sceneReadinessCache_->valid = false; }
    CPUProfileScope profile(profiler, "Residency completion");
    residency_.beginFrame(profiler);
    profile.next("GPU request feedback");
    consumeGpuRequestReadback(profiler, allowLegacyReadback);
    consumeShadowPageRequests(profiler);
    profile.next("Joint cold page reclaim");
    if (coldPageRetentionFrames_ != 0) {
        const auto clas = clasPool_ ? clasPool_->stats() : MeshletStreamCLASPoolStats{};
        residency_.reclaimColdPages({.clasUsedBytes = clas.usedStorageBytes, .clasCapacityBytes = clas.storageBudgetBytes,
            .clasRetiringBytes = clas.retiringStorageBytes, .retentionFrames = coldPageRetentionFrames_,
            .maxPages = adaptivePageRetention_ ? 1024u : 256u,
            .geometryReserveBytes = geometryReclaimReserveBytes_,
            .geometryPressureReserveBytes = geometryReclaimReserveBytes_ / 2u,
            .retainDemandCache = adaptivePageRetention_,
            .clasPageBytes = [this](uint32_t page) { return clasPool_ ? clasPool_->pageStorageBytes(page) : 0; }}, profiler);
    }
    profile.next("Discard obsolete CLAS plans");
    if (clasPool_) {
        std::erase_if(pendingClasPlans_, [this](const auto& entry) { return !residency_.pageAllocated(entry.first); });
    }
}

Result<> MeshletStreamRuntime::cmdBeginFrame(
    CommandBuffer& commandBuffer,
    Streamer& streamer,
    const MeshletStreamFrameDesc& frame,
    const std::function<Result<>()>& flushUploads)
{
    return beginUploadBatch(commandBuffer, streamer, frame, flushUploads, false);
}

Result<> MeshletStreamRuntime::resetDiagnosticBLAS(uint32_t storageBytes)
{
    if (!gpuBlasAllocator_ || !blasRepresentationsEnabled_ || storageBytes == 0u ||
        storageBytes > blasStorageBuffer_->desc().size || storageBytes % gpuBlasAllocator_->parameterValues.alignment != 0u) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t importanceOffset = (uint64_t(asset_.groupCount()) * 3u + uint64_t(asset_.lodLevelCount()) * 4u +
        uint64_t(asset_.primitiveCount()) * 12u + uint64_t(asset_.instanceCount()) * 4u) * sizeof(uint32_t);
    const uint64_t orderAddress = rtRepresentationStateBuffer_->deviceAddress() + importanceOffset +
        uint64_t(rtRepresentationCount_) * sizeof(MeshletStreamGPURTRepresentationImportance);
    const uint64_t controlAddress = orderAddress + uint64_t(rtRepresentationCount_) * 6u * sizeof(uint32_t);
    if (auto result = gpuBlasAllocator_->resetDiagnostic(storageBytes, orderAddress, controlAddress); !result) { return result; }
    diagnosticBlasStorageBytes_ = storageBytes;
    *blasCacheInitialized_ = false;
    recentBlasHeader_ = {};
    recentBlasAllocatorState_ = {};
    requestReadbackValid_ = false;
    for (const auto& request : requestReadbacks_) { consumedRequestFrame_ = std::max(consumedRequestFrame_, request.frame); }
    debugRequestSourceKnown_ = false;
    return {};
}

Result<> MeshletStreamRuntime::initializeSceneMetadataBuffers(Device& device, std::string& log)
{
    const std::span<const scene::MeshletStreamPrimitiveInfo> primitives = asset_.primitives();
    const std::span<const scene::MeshletStreamInstanceInfo> instances = asset_.instances();
    gpuSceneInstanceMapping_.assign(instances.size(), kMeshletStreamInvalidClusterIndex);
    gpuSceneMappingRevision_ = 0;
    runtimeRenderNodeMappingRevision_ = 0;
    rasterInstanceCandidates_.clear();
    rasterInstanceCandidates_.reserve(instances.size());
    for (uint32_t index = 0; index < instances.size(); ++index) {
        const bool staticVisible =
            (instances[index].visible & scene::kMeshletStreamInstanceAssemblyOwned) == 0u &&
            (instances[index].visible & scene::kMeshletStreamInstanceVisible) != 0u;
        if (staticVisible && (regionCount_ == 0 || publishedRegionInstances_[index] != 0)) {
            rasterInstanceCandidates_.push_back(index);
        }
    }
    auto candidateResult = createHostStorageBuffer(device,
        std::max<uint64_t>(instances.size(), 1u) * sizeof(uint32_t),
        rasterInstanceCandidatesBuffer_, log, "MeshletStreamRuntime instance candidates");
    if (!candidateResult) { return candidateResult; }
    cpuInstances_.assign(instances.size(), MeshletStreamGPUInstance{});
    Result<> result = createAndPopulateHostStorageBuffer<MeshletStreamGPUInstance>(
        device,
        instances.size(),
        instanceBuffer_,
        log,
        "MeshletStreamRuntime instances",
        [this, primitives, instances](MeshletStreamGPUInstance& gpuInstance, size_t index) {
            const scene::MeshletStreamInstanceInfo& instance = instances[index];
            gpuInstance = MeshletStreamGPUInstance{};
            gpuInstance.primitiveIndex = instance.primitiveIndex;
            gpuInstance.materialIndex = instance.materialIndex;
            const bool staticVisible =
                (instance.visible & scene::kMeshletStreamInstanceAssemblyOwned) == 0u &&
                (instance.visible & scene::kMeshletStreamInstanceVisible) != 0u;
            gpuInstance.visible = (staticVisible && (regionCount_ == 0 || publishedRegionInstances_[index] != 0)) ? 1u : 0u;
            gpuInstance.gpuSceneInstanceIndex = gpuSceneInstanceMapping_[index];
            for (uint32_t row = 0; row < 4; ++row) {
                gpuInstance.world0[row] = instance.worldMatrix[0 + row];
                gpuInstance.world1[row] = instance.worldMatrix[4 + row];
                gpuInstance.world2[row] = instance.worldMatrix[8 + row];
                gpuInstance.world3[row] = instance.worldMatrix[12 + row];
            }
            scene::Bounds worldBounds;
            if (instance.primitiveIndex < primitives.size()) {
                includeTransformedBounds(
                    worldBounds,
                    primitives[instance.primitiveIndex].bounds,
                    instance.worldMatrix);
            }
            const float3 center = worldBounds.valid ? worldBounds.center() : drawBounds_.center();
            const float radius = std::max(
                worldBounds.valid ? worldBounds.radius() : drawBounds_.radius(),
                0.001f);
            gpuInstance.boundsCenterRadius[0] = center.x;
            gpuInstance.boundsCenterRadius[1] = center.y;
            gpuInstance.boundsCenterRadius[2] = center.z;
            gpuInstance.boundsCenterRadius[3] = radius;
            cpuInstances_[index] = gpuInstance;
        }, BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination |
            (clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None));
    if (!result) {
        return result;
    }

    const std::span<const scene::MeshletStreamLODLevelInfo> lodLevels = asset_.lodLevels();
    result = createAndPopulateHostStorageBuffer<MeshletStreamGPULODLevel>(
        device,
        lodLevels.size(),
        lodLevelBuffer_,
        log,
        "MeshletStreamRuntime LOD levels",
        [lodLevels](MeshletStreamGPULODLevel& gpuLod, size_t index) {
            const scene::MeshletStreamLODLevelInfo& lod = lodLevels[index];
            gpuLod = MeshletStreamGPULODLevel{
                .pageOffset = lod.pageOffset,
                .pageCount = lod.pageCount,
                .lodLevel = lod.lodLevel,
                .clusterCount = lod.clusterCount,
                .minBoundingSphereRadius = lod.minBoundingSphereRadius,
                .minMaxQuadricError = lod.minMaxQuadricError,
            };
        });
    if (!result) {
        return result;
    }

    const auto refinedGroups = asset_.refinedGroups();
    const std::span<const scene::MeshletStreamGroupInfo> groups = asset_.groups();
    std::vector<MeshletLODRefinementBounds> refinementBounds;
    if (viewDrivenPageDemand_) {
        std::vector<MeshletLODGroupRecord> metrics(groups.size());
        std::vector<MeshletLODGroupRange> ranges(groups.size());
        for (size_t i = 0; i < groups.size(); ++i) {
            std::copy_n(groups[i].boundsCenterRadius, 4, metrics[i].sphere.begin());
            metrics[i].error = groups[i].maxQuadricError;
            metrics[i].flags = groups[i].flags;
            ranges[i] = {groups[i].clusterRefinedOffset, groups[i].clusterCount};
        }
        if (!buildMeshletLodRefinementBounds(metrics, ranges, refinedGroups, refinementBounds, log)) {
            return makeError(Error::InvalidArgument);
        }
    }
    std::vector<uint32_t> topology(refinedGroups.begin(), refinedGroups.end());
    std::vector<std::vector<uint32_t>> parents(asset_.groupCount());
    for (uint32_t owner = 0; owner < asset_.groupCount(); ++owner) {
        const auto& group = asset_.groups()[owner];
        for (uint32_t cluster = 0; cluster < group.clusterCount; ++cluster) {
            const uint32_t refined = refinedGroups[group.clusterRefinedOffset + cluster];
            if (refined != UINT32_MAX) {
                parents[refined].push_back(owner);
            }
        }
    }
    std::vector<uint32_t> parentOffsets(parents.size());
    for (size_t index = 0; index < parents.size(); ++index) {
        auto& list = parents[index];
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
        if (topology.size() + list.size() > UINT32_MAX) {
            log = "MeshletStreamRuntime LOD topology exceeds 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
        parentOffsets[index] = static_cast<uint32_t>(topology.size());
        topology.insert(topology.end(), list.begin(), list.end());
    }
    // The BVH is derived from resident v8/v9 metadata once; geometry payloads
    // and the on-disk asset format stay independent of selection acceleration.
    std::vector<uint32_t> bvhOffsets(primitives.size()), bvhCounts(primitives.size()), tileOffsets(primitives.size());
    std::vector<MeshletLODGroupRecord> lodGroups;
    std::vector<MeshletLODBVHNode> bvh;
    std::vector<std::vector<uint32_t>> demandRoots(primitives.size());
    for (size_t index = 0; index < primitives.size(); ++index) {
        const auto& primitive = primitives[index];
        lodGroups.resize(primitive.groupCount);
        for (uint32_t local = 0; local < primitive.groupCount; ++local) {
            const auto& group = asset_.groups()[primitive.groupOffset + local];
            auto& metric = lodGroups[local];
            std::copy_n(group.boundsCenterRadius, 4, metric.sphere.begin());
            metric.error = group.maxQuadricError;
            metric.level = group.lodLevel;
            metric.flags = group.flags;
        }
        const auto demandBounds = refinementBounds.empty() ? std::span<const MeshletLODRefinementBounds>{} :
            std::span<const MeshletLODRefinementBounds>(refinementBounds).subspan(primitive.groupOffset, primitive.groupCount);
        if (!buildMeshletLodBvh(lodGroups, bvh, log, demandBounds)) {
            log = "MeshletStreamRuntime LOD BVH: " + log;
            return makeError(Error::InvalidArgument);
        }
        constexpr size_t kNodeWords = sizeof(MeshletLODBVHNode) / sizeof(uint32_t);
        const uint64_t wordCount = bvh.size() * uint64_t(kNodeWords);
        if (topology.size() + wordCount > UINT32_MAX) {
            log = "MeshletStreamRuntime LOD BVH exceeds 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
        bvhOffsets[index] = static_cast<uint32_t>(topology.size());
        bvhCounts[index] = static_cast<uint32_t>(bvh.size());
        topology.resize(topology.size() + static_cast<size_t>(wordCount));
        if (!bvh.empty()) {
            std::memcpy(topology.data() + bvhOffsets[index], bvh.data(), bvh.size() * sizeof(MeshletLODBVHNode));
        }
        if (!buildMeshletLodTiles(lodGroups, bvh, log, demandBounds)) { return makeError(Error::InvalidArgument); }
        demandRoots[index] = buildMeshletLodDemandRoots(bvh);
        const uint64_t tileWords = bvh.size() * uint64_t(kNodeWords);
        if (topology.size() + 1u + tileWords + bvh.size() > UINT32_MAX) {
            log = "MeshletStreamRuntime cooperative tiles exceed 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
        tileOffsets[index] = static_cast<uint32_t>(topology.size());
        topology.push_back(static_cast<uint32_t>(bvh.size()));
        topology.resize(topology.size() + static_cast<size_t>(tileWords));
        if (!bvh.empty()) { std::memcpy(topology.data() + tileOffsets[index] + 1, bvh.data(), tileWords * sizeof(uint32_t)); }
        const auto tileParents = buildMeshletLodTileParents(bvh);
        topology.insert(topology.end(), tileParents.begin(), tileParents.end());
    }
    primitiveMetadataHash_ = detail::kFnvOffset;
    result = createAndPopulateHostStorageBuffer<MeshletStreamGPUPrimitive>(
        device, primitives.size(), primitiveBuffer_, log, "MeshletStreamRuntime primitives",
        [this, primitives, &bvhOffsets, &bvhCounts, &tileOffsets](MeshletStreamGPUPrimitive& gpuPrimitive, size_t index) {
            const auto& primitive = primitives[index];
            gpuPrimitive = MeshletStreamGPUPrimitive{
                .lodLevelOffset = primitive.lodLevelOffset,
                .lodLevelCount = primitive.lodLevelCount,
                .pageOffset = primitive.pageOffset,
                .pageCount = primitive.pageCount,
                .fallbackPageOffset = primitive.fallbackPageOffset,
                .fallbackPageCount = primitive.fallbackPageCount,
                .groupOffset = primitive.groupOffset,
                .groupCount = primitive.groupCount,
                .fallbackGroupOffset = primitive.fallbackGroupOffset,
                .fallbackGroupCount = primitive.fallbackGroupCount,
                .materialIndex = primitive.materialIndex,
                .nodeOffset = primitive.nodeOffset,
                .nodeCount = primitive.nodeCount,
                .lodBvhOffset = bvhOffsets[index],
                .lodBvhNodeCount = bvhCounts[index],
                .lodTileOffset = tileOffsets[index],
            };
            primitiveMetadataHash_ = detail::hashBytes(primitiveMetadataHash_, &gpuPrimitive, sizeof(gpuPrimitive));
        }, clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None);
    if (!result) { return result; }

    lodInstanceOffsetsOffset_ = static_cast<uint32_t>(topology.size());
    uint64_t stateWords = instances.size() * 4ull;
    lodTransitionHistoryBytes_ = 0;
    rtLodHistoryBytes_ = 0;
    for (const auto& instance : instances) {
        const bool assemblyOwned = (instance.visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u;
        if (assemblyOwned) {
            topology.push_back(UINT32_MAX);
            continue;
        }
        topology.push_back(static_cast<uint32_t>(stateWords));
        if (instance.primitiveIndex < primitives.size()) {
            // Active/mask pairs, sparse header and the previous/current active
            // IDs. Only previous active entries need clearing each frame.
            const uint64_t groupCount = primitives[instance.primitiveIndex].groupCount;
            stateWords += 4ull + groupCount * 3ull;
            if (clusterRtxEnabled_) {
                // GPU-submitted frame tokens and desired refinement history.
                // Independent of optional diagnostic telemetry and page availability.
                const uint64_t historyWords = 3ull + groupCount * 2ull;
                stateWords += historyWords;
                rtLodHistoryBytes_ += historyWords * sizeof(uint32_t);
            }
            if (lodTransitionTelemetry_) {
                const uint64_t historyWords = 1ull + groupCount * 2ull;
                stateWords += historyWords;
                lodTransitionHistoryBytes_ += historyWords * sizeof(uint32_t);
            }
        }
        if (stateWords > UINT32_MAX || topology.size() > UINT32_MAX) {
            log = "MeshletStreamRuntime LOD frontier exceeds 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
    }
    demandInstanceOffsetsOffset_ = static_cast<uint32_t>(topology.size());
    uint64_t demandBits = 0, demandTasks = 0;
    for (const auto& instance : instances) {
        const bool assemblyOwned = (instance.visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u;
        if (assemblyOwned) {
            topology.push_back(0u);
            topology.push_back(0u);
            topology.push_back(0u);
            topology.push_back(0u);
            continue;
        }
        topology.push_back(static_cast<uint32_t>(demandBits));
        if (instance.primitiveIndex < primitives.size()) { demandBits += primitives[instance.primitiveIndex].groupCount; }
        topology.push_back(static_cast<uint32_t>(demandBits));
        if (instance.primitiveIndex < primitives.size()) { demandBits += topology[tileOffsets[instance.primitiveIndex]]; }
        topology.push_back(static_cast<uint32_t>(demandTasks));
        const uint32_t count = instance.primitiveIndex < demandRoots.size()
            ? static_cast<uint32_t>(demandRoots[instance.primitiveIndex].size()) : 0u;
        topology.push_back(count);
        demandTasks += count;
        if (demandBits > UINT32_MAX || topology.size() > UINT32_MAX) {
            log = "MeshletStreamRuntime demand topology exceeds 32-bit addressing";
            return makeError(Error::InvalidArgument);
        }
    }
    // Store immutable task templates; a separate GPU dispatch culls and
    // publishes them each frame before workers start claiming queue ranges.
    if (distributedPageDemand_ && (demandTasks > traversalWorkCapacity_ || topology.size() + demandTasks > UINT32_MAX)) {
        spdlog::warn("[MeshletStreamRuntime] Demand task budget exceeded ({} > {}); using ordered demand", demandTasks, traversalWorkCapacity_);
        distributedPageDemand_ = false;
    }
    demandTaskOffset_ = static_cast<uint32_t>(topology.size());
    if (distributedPageDemand_) {
        for (uint32_t instance = 0; instance < instances.size(); ++instance) {
            if ((instances[instance].visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u) { continue; }
            if (instances[instance].primitiveIndex >= demandRoots.size()) { continue; }
            for (uint32_t root : demandRoots[instances[instance].primitiveIndex]) {
                topology.push_back(root);
            }
        }
        demandTaskCount_ = static_cast<uint32_t>(demandTasks);
    }
    originalTopologyHash_ = detail::hashBytes(detail::kFnvOffset, topology.data(), topology.size() * sizeof(uint32_t));
    result = createNamedBuffer(device, BufferDesc{
        .size = (kMeshletStreamDemandStatsWords + (distributedPageDemand_ ? (demandBits + 31u) / 32u : 0u)) * sizeof(uint32_t),
        .structureStride = sizeof(uint32_t),
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = requestCopyQueue_ ? QueueAccessBits::Graphics | QueueAccessBits::Copy : QueueAccessBits::Graphics,
    }, demandBuffer_, log, "MeshletStreamRuntime demand bits and statistics");
    if (!result) { return result; }
    result = createAndPopulateImmutableStorageBuffer<uint32_t>(device, deviceImmutableMetadata_, topology.size(),
        lodTopologyBuffer_, immutableMetadataUpload_ ? &immutableMetadataUpload_->topology : nullptr,
        log, "MeshletStreamRuntime LOD topology",
        [&topology](uint32_t& word, size_t index) { word = topology[index]; });
    if (!result) {
        return result;
    }
    result = createNamedBuffer(device, BufferDesc{
        .size = std::max<uint64_t>(stateWords, 1u) * sizeof(uint32_t),
        .structureStride = sizeof(uint32_t),
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
    }, lodStateBuffer_, log, "MeshletStreamRuntime LOD frontier");
    if (!result) {
        return result;
    }

    result = createAndPopulateImmutableStorageBuffer<MeshletStreamGPUGroup>(
        device,
        deviceImmutableMetadata_,
        groups.size(),
        groupBuffer_,
        immutableMetadataUpload_ ? &immutableMetadataUpload_->groups : nullptr,
        log,
        "MeshletStreamRuntime groups",
        [groups, &parents, &parentOffsets, &refinementBounds](MeshletStreamGPUGroup& gpuGroup, size_t index) {
            const scene::MeshletStreamGroupInfo& group = groups[index];
            gpuGroup = MeshletStreamGPUGroup{
                .primitiveIndex = group.primitiveIndex,
                .pageIndex = group.pageIndex,
                .lodLevel = group.lodLevel,
                .clusterCount = group.clusterCount,
                .maxQuadricError = group.maxQuadricError,
                .clusterRefinedOffset = group.clusterRefinedOffset,
                .flags = group.flags,
                .parentOffset = parentOffsets[index],
                .parentCount = static_cast<uint32_t>(parents[index].size()),
                .refinementBounds = refinementBounds.empty() ? MeshletLODRefinementBounds{} : refinementBounds[index],
            };
            std::copy(
                std::begin(group.boundsCenterRadius),
                std::end(group.boundsCenterRadius),
                std::begin(gpuGroup.boundsCenterRadius));
        }, clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None);
    if (!result) {
        return result;
    }

    const std::span<const scene::MeshletStreamNodeInfo> nodes = asset_.nodes();
    result = createAndPopulateHostStorageBuffer<MeshletStreamGPUNode>(
        device,
        nodes.size(),
        nodeBuffer_,
        log,
        "MeshletStreamRuntime hierarchy nodes",
        [nodes](MeshletStreamGPUNode& gpuNode, size_t index) {
            const scene::MeshletStreamNodeInfo& node = nodes[index];
            gpuNode = MeshletStreamGPUNode{
                .primitiveIndex = node.primitiveIndex,
                .childOffset = node.childOffset,
                .childCount = node.childCount,
                .groupIndex = node.groupIndex,
                .maxQuadricError = node.maxQuadricError,
                .lodLevel = node.lodLevel,
            };
            std::copy(
                std::begin(node.boundsCenterRadius),
                std::end(node.boundsCenterRadius),
                std::begin(gpuNode.boundsCenterRadius));
        });
    if (!result || !immutableMetadataUpload_) { return result; }
    auto& upload = *immutableMetadataUpload_;
    upload.totalBytes = groupBuffer_->desc().size + lodTopologyBuffer_->desc().size;
    std::unique_ptr<Buffer> staging;
    result = createNamedBuffer(device, BufferDesc{
        .size = std::min(upload.totalBytes, kImmutableMetadataUploadBatchBytes),
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
        .memoryDomain = MemoryBudgetDomain::Upload,
    }, staging, log, "MeshletStreamRuntime immutable metadata staging");
    if (!result) { return result; }
    upload.stagingPeakBytes = staging->desc().size;
    upload.stagingAllocatedBytes = staging->memoryInfo().sizeBytes;
    upload.staging = std::move(staging);
    return {};
}

} // namespace metallic::render
