#include "Runtime/Render/Streamer/MeshletStreamRuntimeInternal.h"
#include "Runtime/IO/Utf8Path.h"

namespace metallic::render {

using namespace meshlet_stream_detail;

namespace meshlet_stream_detail {

uint64_t alignUp(uint64_t value, uint64_t alignment)
{
    if (alignment <= 1) {
        return value;
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

std::string resultMessage(std::string_view label, const Result<>& result)
{
    std::string message(label);
    message += " returned ";
    message += resultToString(result);
    return message;
}

float finiteOr(float value, float fallback)
{
    return std::isfinite(value) ? value : fallback;
}

float3 transformPoint(const float matrix[16], const float3& point)
{
    return float3(
        matrix[0] * point.x + matrix[4] * point.y + matrix[8] * point.z + matrix[12],
        matrix[1] * point.x + matrix[5] * point.y + matrix[9] * point.z + matrix[13],
        matrix[2] * point.x + matrix[6] * point.y + matrix[10] * point.z + matrix[14]);
}

void includeTransformedBounds(scene::Bounds& outBounds, const scene::MeshletStreamBounds& bounds, const float matrix[16])
{
    if (bounds.valid == 0) {
        return;
    }
    const float3 minBounds(bounds.min[0], bounds.min[1], bounds.min[2]);
    const float3 maxBounds(bounds.max[0], bounds.max[1], bounds.max[2]);
    for (uint32_t z = 0; z < 2; ++z) {
        for (uint32_t y = 0; y < 2; ++y) {
            for (uint32_t x = 0; x < 2; ++x) {
                const float3 corner(
                    x == 0 ? minBounds.x : maxBounds.x,
                    y == 0 ? minBounds.y : maxBounds.y,
                    z == 0 ? minBounds.z : maxBounds.z);
                outBounds.include(transformPoint(matrix, corner));
            }
        }
    }
}

scene::Bounds computeDrawBounds(const scene::MeshletStreamAsset& asset)
{
    scene::Bounds bounds;
    const std::span<const scene::MeshletStreamPrimitiveInfo> primitives = asset.primitives();
    for (const scene::MeshletStreamInstanceInfo& instance : asset.instances()) {
        if (instance.primitiveIndex >= primitives.size()) {
            continue;
        }
        includeTransformedBounds(bounds, primitives[instance.primitiveIndex].bounds, instance.worldMatrix);
    }
    return bounds;
}

Result<> createNamedBuffer(
    Device& device,
    const BufferDesc& desc,
    std::unique_ptr<Buffer>& outBuffer,
    std::string& log,
    std::string_view label)
{
    BufferDesc shared = desc;
    if (hasFlag(shared.usage, BufferUsageBits::Storage) ||
        hasFlag(shared.usage, BufferUsageBits::AccelerationStructureStorage)) {
        shared.queueAccess = shared.queueAccess | QueueAccessBits::Graphics | QueueAccessBits::Compute;
    }
    Result<> result = device.createBuffer(shared).transform([&](auto rhiValue) { outBuffer = std::move(rhiValue); });
    if (!result || outBuffer == nullptr) {
        log += resultMessage(std::string("createBuffer(") + std::string(label) + ")", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    return {};
}

Result<> createHostStorageBuffer(
    Device& device,
    uint64_t byteSize,
    std::unique_ptr<Buffer>& outBuffer,
    std::string& log,
    std::string_view label,
    BufferUsageBits additionalUsage)
{
    return createNamedBuffer(
        device,
        BufferDesc{
            .size = byteSize,
            .structureStride = 0,
            .usage = BufferUsageBits::Storage | additionalUsage,
            .memoryLocation = MemoryLocation::HostUpload,
        },
        outBuffer,
        log,
        label);
}

Result<> updateHostBuffer(Buffer& buffer, const void* data, uint64_t byteSize)
{
    if (byteSize > buffer.desc().size || (byteSize > 0 && data == nullptr)) {
        return makeError(Error::InvalidArgument);
    }
    void* mapped = buffer.map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    if (byteSize > 0) {
        std::memcpy(mapped, data, static_cast<size_t>(byteSize));
        buffer.flush({0, byteSize});
    }
    buffer.unmap();
    return {};
}

Result<> allocateAndWriteBuffer(ResourceRegistry& registry, Buffer& buffer,
    ResourceLease& outHandle, std::string& log, std::string_view label)
{
    auto result = registry.storageBuffer(buffer).transform([&](auto value) { outHandle = std::move(value); });
    if (!result) { log += resultMessage(std::string("register buffer ") + std::string(label), result); }
    return result;
}

Result<> transitionBuffer(
    CommandBuffer& commandBuffer,
    Buffer& buffer,
    ResourceState& state,
    ResourceState nextState,
    bool forceBarrier)
{
    if (!forceBarrier && state == nextState) {
        return {};
    }
    BufferBarrierDesc barrier{
        .buffer = &buffer,
        .before = resourceSyncScope(state, PipelineStageBits::AllCommands),
        .after = resourceSyncScope(nextState, PipelineStageBits::AllCommands),
        .range = {.offset = 0, .size = buffer.desc().size},
    };
    if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
        .buffers = {&barrier, 1},
    }); !commandResult) { return commandResult; }
    state = nextState;
    return {};
}

SyncScope narrowStateScope(ResourceState state, PipelineStageBits shaderStages)
{
    switch (state) {
    case ResourceState::Undefined:
    case ResourceState::Present: return {};
    case ResourceState::General: return {shaderStages, AccessBits::ShaderRead | AccessBits::ShaderWrite};
    case ResourceState::ShaderRead: return {shaderStages, AccessBits::ShaderRead};
    case ResourceState::IndirectArgument: return {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead};
    case ResourceState::TransferSource: return {PipelineStageBits::Transfer, AccessBits::TransferRead};
    case ResourceState::TransferDestination: return {PipelineStageBits::Transfer, AccessBits::TransferWrite};
    default: return resourceSyncScope(state, shaderStages);
    }
}

Result<> transitionBuffers(
    CommandBuffer& commandBuffer,
    std::span<const BufferTransitionRef> entries,
    ResourceState nextState,
    bool forceBarrier,
    PipelineStageBits generalComputeStages,
    PipelineStageBits beforeShaderStages)
{
    std::array<BufferBarrierDesc, 16> barriers{};
    uint32_t count = 0;
    const bool narrow = generalComputeStages != PipelineStageBits::AllCommands;
    const SyncScope after = (nextState == ResourceState::General && narrow)
        ? SyncScope{generalComputeStages, AccessBits::ShaderRead | AccessBits::ShaderWrite}
        : narrow
            ? narrowStateScope(nextState, generalComputeStages)
            : resourceSyncScope(nextState, PipelineStageBits::AllCommands);
    for (const auto& entry : entries) {
        if (!entry.buffer || !entry.state || (!forceBarrier && !entry.force && *entry.state == nextState)) {
            continue;
        }
        assert(count < barriers.size());
        barriers[count++] = BufferBarrierDesc{
            .buffer = entry.buffer,
            .before = beforeShaderStages != PipelineStageBits::AllCommands
                ? narrowStateScope(*entry.state, beforeShaderStages)
                : resourceSyncScope(*entry.state, PipelineStageBits::AllCommands),
            .after = after,
            .range = {.offset = 0, .size = entry.buffer->desc().size},
        };
    }
    if (count == 0) {
        return {};
    }
    if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
        .buffers = {barriers.data(), count},
    }); !commandResult) { return commandResult; }
    for (const auto& entry : entries) {
        if (entry.buffer && entry.state && (forceBarrier || entry.force || *entry.state != nextState)) {
            *entry.state = nextState;
        }
    }
    return {};
}

Result<> recordMemoryBarrier(
    CommandBuffer& commandBuffer,
    SyncScope before,
    SyncScope after)
{
    const MemoryBarrierDesc barrier{.before = before, .after = after};
    return commandBuffer.synchronize(BarrierDesc{.memory = {&barrier, 1}});
}

Result<> createSlangShaderModule(
    Device& device,
    const char* moduleName,
    const char* entryPoint,
    std::unique_ptr<ShaderModule>& outShader,
    std::string& log)
{
    ShaderCompileResult compileResult;
    Result<> result = ShaderRegistry::instance().getShader(SlangShaderDesc{
            .moduleName = moduleName,
            .entryPointName = entryPoint,
            .searchPath = kMeshletStreamShaderSearchPath,
        }, compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
    if (!result) {
        log += "compileSlangShaderToSpirv(";
        log += moduleName;
        log += ".";
        log += entryPoint;
        log += ") returned ";
        log += resultToString(result);
        if (!compileResult.diagnostics.empty()) {
            log += ": ";
            log += compileResult.diagnostics;
        }
        log += '\n';
        return result;
    }

    const std::string shaderDebugName = std::string(moduleName) + "." + entryPoint;
    result = ShaderRegistry::instance().getShaderModule(device, ShaderModuleDesc{
        .spirv = compileResult.spirv,
        .debugName = shaderDebugName.c_str(),
    }).transform([&](auto rhiValue) { outShader = std::move(rhiValue); });
    if (!result || outShader == nullptr) {
        log += resultMessage("createShaderModule", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    return {};
}

} // namespace meshlet_stream_detail

MeshletStreamRuntime::MeshletStreamRuntime() = default;
MeshletStreamRuntime::~MeshletStreamRuntime()
{
    reset();
}

Result<> MeshletStreamRuntime::initialize(Device& device, const MeshletStreamRuntimeDesc& desc, std::string& log,
    PipelineCache* pipelineCache)
{
    SlangShaderValidationScope shaderValidationScope;
    profiling::CPUPhase phase("streamInit.reset");
    reset();
    device_ = &device;
    requestCopyQueue_ = desc.asyncFeedbackReadback ? device.getQueue(QueueType::Copy) : nullptr;
    const QueueAccessBits feedbackQueueAccess = requestCopyQueue_ ?
        QueueAccessBits::Graphics | QueueAccessBits::Copy : QueueAccessBits::Graphics;
    log.clear();

    phase.next("streamInit.openAsset");
    std::string reason;
    scene::MeshletStreamAsset openedAsset;
    if (!openedAsset.open(desc.streamAssetPath, reason) ||
        !openedAsset.isRuntimeCompatibleForSource(desc.sourcePath, reason)) {
        log = "MeshletStreamRuntime cannot use streamasset '" + io::nativePathUtf8(desc.streamAssetPath) +
            "' for source '" + io::nativePathUtf8(desc.sourcePath) + "': " + reason +
            "; run MetallicMeshletCook --source <source> --output <streamasset> to rebuild";
        if (desc.autoBuildStreamAsset) {
            log += "; runtime auto-build is no longer supported";
        }
        return makeError(Error::Failure);
    }

    phase.next("streamInit.boundsAndBudget");
    asset_ = std::move(openedAsset);
    shadowGeometryRevision_ = nextShadowGeometryRevision.fetch_add(1, std::memory_order_relaxed);
    rebuildShadowTrianglePageMask();
    if (desc.compactShadingAttributes && !asset_.compactShadingForDevice(reason)) {
        log = "MeshletStreamRuntime compact shading: " + reason;
        return makeError(Error::InvalidArgument);
    }
    drawBounds_ = computeDrawBounds(asset_);
    if (!drawBounds_.valid) {
        log = "MeshletStreamRuntime streamasset bounds are unavailable";
        return makeError(Error::Failure);
    }

    coldPageRetentionFrames_ = desc.coldPageRetentionFrames;
    deviceImmutableMetadata_ = desc.deviceImmutableMetadata;
    if (deviceImmutableMetadata_) {
        immutableMetadataUpload_ = std::make_shared<ImmutableMetadataUpload>();
    }
    if (desc.enableClusterRtx && (!desc.enableClas || !device.capabilities().clusterAccelerationStructure)) {
        log = "MeshletStreamRuntime ray tracing requires CLAS support and enableClas";
        return makeError(Error::Unsupported);
    }
    const bool enableClas = desc.enableClas && device.capabilities().clusterAccelerationStructure;
    if (!desc.regions.empty() && (desc.enableClusterRtx || desc.enableClas)) {
        log = "Meshlet stream regions require raster geometry without CLAS or ray tracing";
        return makeError(Error::Unsupported);
    }
    clusterRtxEnabled_ = desc.enableClusterRtx;
    maxResidentPages_ = desc.maxResidentPages;
    maxPageUploadsPerFrame_ = desc.maxPageUploadsPerFrame;
    maxUploadBytesPerFrame_ = desc.maxUploadBytesPerFrame;
    maxGpuPageRequests_ = std::max(desc.maxGpuPageRequests, 1u);
    screenSpacePagePriority_ = desc.screenSpacePagePriority;
    viewDrivenPageDemand_ = desc.viewDrivenPageDemand || clusterRtxEnabled_;
    distributedPageDemand_ = desc.distributedPageDemand;
    distributedDemandMinGroups_ = desc.distributedDemandMinGroups;
    prefetchPages_ = desc.prefetchPages && desc.viewDrivenPageDemand && desc.screenSpacePagePriority &&
        asset_.pageCount() < kStreamPrefetchPageTag;
    predictivePrefetch_ = desc.predictivePrefetch;
    lodTransitionTelemetry_ = desc.enableLodTransitionTelemetry;
    maxGpuPageUnloadRequests_ = std::max(desc.maxGpuPageUnloadRequests, 1u);
    const uint64_t pageStride = alignUp(asset_.maxPagePayloadBytes(), 256);
    maxResidentBytes_ = desc.maxResidentBytes;
    if (maxResidentBytes_ == 0) {
        if (maxResidentPages_ == 0) {
            log = "MeshletStreamRuntime requires maxResidentBytes or maxResidentPages to be greater than zero";
            return makeError(Error::Failure);
        }
        if (pageStride == 0 ||
            pageStride > std::numeric_limits<uint64_t>::max() / maxResidentPages_) {
            log = "MeshletStreamRuntime resident byte budget overflowed";
            return makeError(Error::Failure);
        }
        maxResidentBytes_ = pageStride * maxResidentPages_;
    }
    if (maxResidentBytes_ == 0 || maxResidentBytes_ > std::numeric_limits<uint32_t>::max()) {
        log = "MeshletStreamRuntime resident page buffer size overflowed";
        return makeError(Error::Failure);
    }
    if (asset_.maxPagePayloadBytes() > maxResidentBytes_) {
        log = "MeshletStreamRuntime resident budget cannot hold the largest page payload";
        return makeError(Error::Failure);
    }
    maxResidentBytes_ = alignUp(maxResidentBytes_, kMeshletStreamStorageAlignment);
    if (maxResidentBytes_ > std::numeric_limits<uint32_t>::max()) {
        log = "MeshletStreamRuntime resident page buffer aligned size overflowed";
        return makeError(Error::Failure);
    }

    const bool gpuDecompression = desc.enableGpuDecompression && desc.completionDrivenUploads &&
        device.capabilities().memoryDecompression;
    auto saveDeferral = ShaderRegistry::instance().deferPipelineCacheSaves(device);
    if (ScopedPreparedHotReloadShaders::current() == nullptr) {
        std::vector<SlangShaderDesc> prewarmDescs;
        prewarmDescs.reserve(16);
        auto addStreamEntry = [&](const char* entry) {
            prewarmDescs.push_back({
                .moduleName = kMeshletStreamShaderModuleName,
                .entryPointName = entry,
                .searchPath = kMeshletStreamShaderSearchPath,
            });
        };
        addStreamEntry(kMeshletStreamPageTableInitEntryPoint);
        addStreamEntry(kMeshletStreamUpdateEntryPoint);
        addStreamEntry(kMeshletStreamTraversalEntryPoint);
        addStreamEntry(kMeshletStreamActiveBuildEntryPoint);
        addStreamEntry(kMeshletStreamCooperativeBuildEntryPoint);
        addStreamEntry(kMeshletStreamDemandEntryPoint);
        const auto& caps = device.capabilities();
        if (caps.computeSubgroupBallotArithmetic && caps.subgroupSize == 32u &&
            caps.minSubgroupSize == 32u && caps.maxSubgroupSize == 32u) {
            addStreamEntry(kMeshletStreamCooperativeBuild32EntryPoint);
        }
        if (desc.enableClusterRtx) {
            addStreamEntry(kMeshletStreamBLASInputEntryPoint);
            addStreamEntry(kMeshletStreamTLASInputEntryPoint);
            for (const char* entry : {
                    "allocatorInitMain", "allocatorReleaseMain", "allocatorAllocateMain",
                    "allocatorCommitMain", "allocatorDiffMain", "allocatorPrepareMain", "allocatorFinishMain"}) {
                prewarmDescs.push_back({
                    .moduleName = "Features/GPUDriven/StreamBLASAllocator",
                    .entryPointName = entry,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                });
            }
        }
        std::string prewarmLog;
        auto prewarmed = ShaderRegistry::instance().getWarmupShaders(
            prewarmDescs, {.jobs = desc.enableClusterRtx ? 2u : 1u, .shareSessions = true}, prewarmLog);
        if (!prewarmed) {
            log += prewarmLog;
            return makeError(prewarmed.error());
        }
    }
    BufferUsageBits pageBufferUsage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination;
    if (gpuDecompression) { pageBufferUsage = pageBufferUsage | BufferUsageBits::MemoryDecompression; }
    if (desc.enableClusterRtx || enableClas) {
        if (!device.capabilities().clusterAccelerationStructure) {
            log = "MeshletStreamRuntime cluster RTX requires cluster acceleration structure support";
            return makeError(Error::Unsupported);
        }
        pageBufferUsage = pageBufferUsage |
            BufferUsageBits::ShaderDeviceAddress |
            BufferUsageBits::AccelerationStructureBuildInput;
    }

    phase.next("streamInit.pagePool", maxResidentBytes_);
    Result<> result = device.createBuffer(BufferDesc{
            .size = maxResidentBytes_,
            .structureStride = 0,
            .usage = pageBufferUsage,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            .memoryDomain = MemoryBudgetDomain::Geometry,
        }).transform([&](auto rhiValue) { pageBuffer_ = std::move(rhiValue); });
    if (!result || pageBuffer_ == nullptr) {
        log += resultMessage("createBuffer(MeshletStreamRuntime pages)", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    pageBufferState_ = ResourceState::Undefined;

    phase.next("streamInit.residency");
    const auto pageSizes = meshletStreamDevicePageSizes(asset_);
    // Discovery only needs room for a possible refinement. Admission checks
    // each actual payload after demand, with the same reserve and allocator.
    minPrefetchPageBytes_ = pageSizes.smallestRefinement;
    adaptivePageRetention_ = desc.adaptivePageRetention && coldPageRetentionFrames_ != 0;
    if (adaptivePageRetention_) {
        // Keep the reclaim target and pressure trigger independent of
        // the spare bytes required to admit speculative pages.
        const uint64_t uploadBudget = std::min(maxResidentBytes_,
            maxUploadBytesPerFrame_ != 0 ? maxUploadBytesPerFrame_ : 8ull * 1024ull * 1024ull);
        geometryReclaimReserveBytes_ = std::min(maxResidentBytes_ / 8u,
            std::max(uploadBudget * 8u, pageSizes.largest * 2u));
        geometryReclaimReserveBytes_ -= geometryReclaimReserveBytes_ % kMeshletStreamStorageAlignment;
        geometryDemandReserveBytes_ = meshletStreamPrefetchReserveBytes(geometryReclaimReserveBytes_ / 2u,
            maxUploadBytesPerFrame_, alignUp(pageSizes.largest, kMeshletStreamStorageAlignment),
            std::max(desc.queuedFrameCount, 1u));
    }
    if (!residency_.initialize(
            MeshletStreamResidencyDesc{
                .asset = &asset_,
                .maxResidentBytes = maxResidentBytes_,
                .maxResidentPages = maxResidentPages_,
                .queuedFrameCount = std::max(desc.queuedFrameCount, 1u),
                .pageStride = pageStride,
                .pageLoadConcurrency = desc.pageLoadConcurrency,
                .maxPageLoadsInFlight = desc.maxPageLoadsInFlight,
                .measurePageLatency = desc.measurePageLatency,
                .immediateGpuRequests = desc.lowLatencyRequests,
                .completionDrivenUploads = desc.completionDrivenUploads,
                .gpuDecompression = gpuDecompression,
                .gpuDecompressionMinBatchBytes = desc.gpuDecompressionMinBatchBytes,
                .prefetchReserveBytes = geometryDemandReserveBytes_,
                .maxPageEvictionsPerFrame = adaptivePageRetention_ ? 1024u : 256u,
                .maxEvictionBytesPerFrame = adaptivePageRetention_
                    ? std::max(geometryReclaimReserveBytes_, alignUp(pageSizes.largest, kMeshletStreamStorageAlignment)) : 0u,
            },
            reason)) {
        log = "MeshletStreamRuntime residency initialization failed: " + reason;
        return makeError(Error::Failure);
    }

    phase.next("streamInit.terminalCutAndCapacity");
    if (auto result = initializeRegions(desc, log); !result) { return result; }
    const MeshletStreamStorage& residencyStorage = residency_.storage();
    // Every terminal branch belongs to the base cut, including branches
    // that stopped simplifying before the primitive's coarsest level.
    // Reserve hidden instances too, so later visibility changes remain safe.
    std::vector<uint32_t> fallbackPages;
    std::vector<uint32_t> lockedFallbackPrimitives;
    std::unordered_set<uint32_t> consideredFallbackPrimitives;
    uint64_t terminalInstanceCount = 0;
    for (size_t instanceIndex = 0; instanceIndex < asset_.instances().size(); ++instanceIndex) {
        if (regionCount_ != 0 && publishedRegionInstances_[instanceIndex] == 0) { continue; }
        const auto& instance = asset_.instances()[instanceIndex];
        if (instance.primitiveIndex >= asset_.primitiveCount()) {
            continue;
        }
        if ((instance.visible & scene::kMeshletStreamInstanceAssemblyOwned) == 0u) {
            terminalInstanceCount += asset_.primitiveTerminalGroups(instance.primitiveIndex).size();
        }
        if (!consideredFallbackPrimitives.insert(instance.primitiveIndex).second) {
            continue;
        }
        lockedFallbackPrimitives.push_back(instance.primitiveIndex);
        for (uint32_t groupIndex : asset_.primitiveTerminalGroups(instance.primitiveIndex)) {
            fallbackPages.push_back(asset_.groups()[groupIndex].pageIndex);
        }
    }
    std::sort(fallbackPages.begin(), fallbackPages.end());
    fallbackPages.erase(std::unique(fallbackPages.begin(), fallbackPages.end()), fallbackPages.end());
    uint64_t lockedFallbackBytes = 0;
    for (uint32_t pageIndex : fallbackPages) {
        lockedFallbackBytes += residencyStorage.allocationSize(scene::meshletStreamDevicePayloadSize(asset_.pages()[pageIndex]));
    }
    const bool needsStreamingReserve = fallbackPages.size() < asset_.pageCount();
    const uint64_t streamedPageReserveBytes = needsStreamingReserve
        ? residencyStorage.allocationSize(asset_.maxPagePayloadBytes()) : 0;
    if (fallbackPages.size() > desc.maxLockedFallbackPages ||
        (maxResidentPages_ != 0 && fallbackPages.size() + (needsStreamingReserve ? 1u : 0u) > maxResidentPages_) ||
        lockedFallbackBytes + streamedPageReserveBytes > residencyStorage.capacityBytes() ||
        terminalInstanceCount > desc.maxActiveGroups) {
        log = "MeshletStreamRuntime budget cannot hold the complete terminal LOD cut (" +
            std::to_string(fallbackPages.size()) + " pages, " +
            std::to_string(lockedFallbackBytes) + " bytes, " +
            std::to_string(terminalInstanceCount) + " instance groups) plus a streaming page";
        return makeError(Error::InvalidArgument);
    }
    if (!residency_.lockFallbackPages(fallbackPages, reason)) {
        log = "MeshletStreamRuntime fallback residency initialization failed: " + reason;
        return makeError(Error::Failure);
    }
    lockedFallbackPages_ = std::move(fallbackPages);
    if (regionCount_ != 0) {
        wantedTerminalPages_ = lockedFallbackPages_;
        pinnedRegionPages_ = lockedFallbackPages_;
    }

    maxActiveGroups_ = computeMaxActiveGroups(desc.maxActiveGroups);
    maxActiveGroupClusters_ = asset_.maxPageClusters();
    maxPrimitiveGroupCount_ = computeMaxPrimitiveGroups();
    const uint32_t requestedTraversalWorkers = std::min(
        std::max(desc.maxTraversalWorkers, 1u),
        kMeshletStreamMaxTraversalWorkers);
    const uint32_t activeTraversalWorkers = std::min(asset_.instanceCount(), requestedTraversalWorkers);
    traversalWorkerCount_ = ((activeTraversalWorkers + 63u) / 64u) * 64u;
    traversalWorkCapacity_ = std::min(
        std::max(desc.maxTraversalWorkItems, 1u),
        kMeshletStreamMaxTraversalWorkItems);
    if (maxActiveGroupClusters_ > kMeshletStreamMaxActiveGroupClusters) {
        log = "MeshletStreamRuntime group exceeds the 32-cluster selection mask capacity";
        return makeError(Error::Failure);
    }

    if (desc.enableClusterRtx || enableClas) {
        const uint64_t defaultBuildClusters =
            static_cast<uint64_t>(std::max(maxPageUploadsPerFrame_, 1u)) * asset_.maxPageClusters();
        const uint64_t buildClusters = desc.maxClasBuildClusters != 0
            ? desc.maxClasBuildClusters
            : defaultBuildClusters;
        if (desc.maxClasBytes == 0 ||
            buildClusters < asset_.maxPageClusters() ||
            buildClusters > std::numeric_limits<uint32_t>::max()) {
            log = "MeshletStreamRuntime cluster RTX capacities are invalid";
            return makeError(Error::InvalidArgument);
        }
        maxClasBuildClusters_ = static_cast<uint32_t>(buildClusters);
        // Sparse-capable devices use same-submission compaction. Preserve the
        // existing compact backend where sparse binding is unavailable.
        const bool gpuClasAllocation = desc.compactClas && device.capabilities().sparseBuffers;
        const bool sparseClasStorage = gpuClasAllocation;
        clasPool_ = std::make_unique<MeshletStreamCLASPool>();
        result = clasPool_->initialize(
            device,
            MeshletStreamCLASPoolDesc{
                .asset = &asset_,
                .maxStorageBytes = desc.maxClasBytes,
                .maxBuildClusters = static_cast<uint32_t>(buildClusters),
                .queuedFrameCount = std::max(desc.queuedFrameCount, 1u),
                .compactStorage = desc.compactClas,
                .gpuAllocation = gpuClasAllocation,
                .sparseStorage = sparseClasStorage,
                .startStorageBytes = desc.startClasBytes,
                .growStorageBytes = desc.growClasBytes,
                .emptyChunkRetentionFrames = desc.clasEmptyChunkRetentionFrames,
                .persistentGrowStorageBytes = desc.persistentClasGrowBytes,
                .persistentPages = lockedFallbackPages_,
            },
            log);
        if (!result) {
            log = "MeshletStreamRuntime CLAS pool initialization failed: " + log;
            return result;
        }
        if (clusterRtxEnabled_) {
            clasPool_->setInvalidationObserver([cache = sceneReadinessCache_, roots = lockedFallbackPages_](
                std::span<const uint32_t> pages) {
                if (pages.empty() || std::any_of(pages.begin(), pages.end(), [&](uint32_t page) {
                        return std::binary_search(roots.begin(), roots.end(), page);
                    })) {
                    // Root references in fallback BLAS cannot survive a destructive
                    // pool edit. Require a runtime rebuild, even if CLAS reappears.
                    cache->rootsInvalidated = true;
                    cache->value.ready = false;
                    cache->value.completedPages = 0;
                    cache->valid = true;
                }
            });
        }
    }
    if (maxActiveGroups_ == 0 ||
        maxActiveGroupClusters_ == 0 ||
        maxPrimitiveGroupCount_ == 0 ||
        traversalWorkerCount_ == 0) {
        log = "MeshletStreamRuntime streamasset has no drawable active groups";
        return makeError(Error::Failure);
    }
    const uint64_t visibleRecordCapacity =
        static_cast<uint64_t>(maxActiveGroups_) * maxActiveGroupClusters_;
    if (!visibilityRecordCapacityFitsId(visibleRecordCapacity)) {
        log = "MeshletStreamRuntime visible cluster capacity exceeds the common visibility ID record limit";
        return makeError(Error::Failure);
    }
    if (visibleRecordCapacity * kMeshletStreamTriangleChunkCount >
        std::numeric_limits<uint32_t>::max()) {
        log = "MeshletStreamRuntime active group draw task count overflowed";
        return makeError(Error::Failure);
    }
    rasterCandidateCapacity_ = desc.maxRasterCandidates == 0 ? visibleClusterCapacity() :
        std::min(visibleClusterCapacity(), std::max(maxActiveGroups_, desc.maxRasterCandidates));
    if (desc.enableClusterRtx) {
        const uint32_t activeClusterCapacity = visibleClusterCapacity();
        blasClusterReferenceCapacity_ = desc.maxBlasClusterReferences == 0
            ? activeClusterCapacity
            : std::min(desc.maxBlasClusterReferences, activeClusterCapacity);
        if (blasClusterReferenceCapacity_ == 0) {
            log = "MeshletStreamRuntime cluster RTX requires a non-zero BLAS cluster reference capacity";
            return makeError(Error::InvalidArgument);
        }
    }

    uint64_t residentPageCapacity = std::min<uint64_t>(
        asset_.pageCount(),
        maxResidentBytes_ / kMeshletStreamStorageAlignment);
    if (maxResidentPages_ != 0) {
        residentPageCapacity = std::min<uint64_t>(residentPageCapacity, maxResidentPages_);
    }
    residentPageCapacity_ = static_cast<uint32_t>(residentPageCapacity);
    const uint64_t maxUpdatePatches64 = std::max(residentPageCapacity * 2ull, 1ull);
    if (maxUpdatePatches64 > std::numeric_limits<uint32_t>::max()) {
        log = "MeshletStreamRuntime update patch capacity overflowed";
        return makeError(Error::Failure);
    }
    maxUpdatePatches_ = static_cast<uint32_t>(maxUpdatePatches64);

    const uint64_t pageTableByteSize =
        static_cast<uint64_t>(asset_.pageCount()) * sizeof(StreamPageTableEntry);
    const uint64_t requestReadbackByteSize =
        sizeof(StreamRequestBufferHeader) +
        (static_cast<uint64_t>(maxGpuPageRequests_) * (screenSpacePagePriority_ ? 2u : 1u) +
            maxGpuPageUnloadRequests_) * sizeof(uint32_t);
    const uint64_t requestByteSize = requestReadbackByteSize +
        (screenSpacePagePriority_ ? uint64_t(asset_.pageCount()) * sizeof(uint32_t) : 0u);
    if (requestByteSize / sizeof(uint32_t) > UINT32_MAX) {
        log += "Stream page priority buffer exceeds 32-bit word addressing\n";
        return makeError(Error::InvalidArgument);
    }
    const uint64_t updateByteSize =
        sizeof(StreamUpdateBufferHeader) + static_cast<uint64_t>(maxUpdatePatches_) * sizeof(StreamPageTablePatch);

    phase.next("streamInit.sceneMetadata");
    result = initializeSceneMetadataBuffers(device, log);
    if (!result) {
        return result;
    }

    phase.next("streamInit.buffersAndDescriptors");
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = static_cast<uint64_t>(maxActiveGroups_) * sizeof(MeshletStreamGPUActiveGroup),
            .structureStride = sizeof(MeshletStreamGPUActiveGroup),
            .usage = debugReadbackEnabled_ ? BufferUsageBits::Storage | BufferUsageBits::TransferSource : BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        activeGroupBuffer_,
        log,
        "MeshletStreamRuntime active groups");
    if (!result) {
        return result;
    }
    activeGroupBufferState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = sizeof(MeshletStreamGPUActiveHeader),
            .structureStride = sizeof(MeshletStreamGPUActiveHeader),
            .usage = debugReadbackEnabled_ ? BufferUsageBits::Storage | BufferUsageBits::TransferSource : BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        activeHeaderBuffer_,
        log,
        "MeshletStreamRuntime active header");
    if (!result) {
        return result;
    }
    activeHeaderBufferState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = kMeshletStreamDrawIndirectCommandCount * sizeof(MeshletStreamGPUDrawIndirect),
            .structureStride = sizeof(MeshletStreamGPUDrawIndirect),
            .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect,
            .memoryLocation = MemoryLocation::Device,
        },
        drawIndirectBuffer_,
        log,
        "MeshletStreamRuntime draw indirect");
    if (!result) {
        return result;
    }
    drawIndirectBufferState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = sizeof(MeshletStreamGPUTraversalHeader),
            .structureStride = sizeof(MeshletStreamGPUTraversalHeader),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        traversalHeaderBuffer_,
        log,
        "MeshletStreamRuntime traversal header");
    if (!result) {
        return result;
    }
    traversalHeaderBufferState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = static_cast<uint64_t>(traversalWorkCapacity_) * sizeof(MeshletStreamGPUTraversalWorkItem),
            .structureStride = sizeof(MeshletStreamGPUTraversalWorkItem),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        traversalWorkBuffer_,
        log,
        "MeshletStreamRuntime traversal work");
    if (!result) {
        return result;
    }
    traversalWorkBufferState_ = ResourceState::Undefined;
    if (desc.enableClusterRtx) {
        blasRepresentationsEnabled_ = true;
        const uint64_t representationCount = uint64_t(asset_.primitiveCount()) *
            kMeshletStreamRTRepresentationsPerPrimitive;
        const uint64_t representationStateWords = uint64_t(asset_.groupCount()) * 3u +
            uint64_t(asset_.lodLevelCount()) * 4u + uint64_t(asset_.primitiveCount()) * 12u +
            uint64_t(asset_.instanceCount()) * 4u + representationCount * (kMeshletStreamRTImportanceWords + 6u) +
            kMeshletStreamRTPriorityControlWords;
        if (representationCount > UINT32_MAX || representationStateWords > UINT32_MAX) {
            log = "MeshletStreamRuntime RT representation metadata exceeds GPU addressing limits";
            return makeError(Error::OutOfMemory);
        }
        rtRepresentationCount_ = static_cast<uint32_t>(representationCount);
        rtRepresentationStateWordCount_ = static_cast<uint32_t>(representationStateWords);
        ClusterAccelerationStructureProperties clusterProperties;
        result = device.queryClusterAccelerationStructureProperties().transform([&](auto rhiValue) { clusterProperties = std::move(rhiValue); });
        if (!result) {
            log = std::string("queryClusterAccelerationStructureProperties(stream BLAS) returned ") +
                resultToString(result);
            return result;
        }
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = sizeof(MeshletStreamGPUBLASHeader) +
                    (std::min(uint64_t(asset_.groupCount()) * 3u, uint64_t(blasClusterReferenceCapacity_)) +
                        (uint64_t(rtRepresentationCount_) + 63u) / 64u) * 16u,
                .structureStride = sizeof(MeshletStreamGPUBLASHeader),
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                    BufferUsageBits::Indirect |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = feedbackQueueAccess,
            },
            blasHeaderBuffer_,
            log,
            "MeshletStreamRuntime BLAS header");
        if (!result) {
            return result;
        }
        blasHeaderBufferState_ = ResourceState::Undefined;

        // The per-build upper bound is conservative; references themselves are
        // packed from the selected cut on the GPU, never reserved per instance.
        uint32_t maximumPrimitiveClusters = 0;
        for (const auto& primitive : asset_.primitives()) {
            uint64_t count = 0;
            for (uint32_t local = 0; local < primitive.groupCount; ++local) {
                count += asset_.groups()[primitive.groupOffset + local].clusterCount;
            }
            maximumPrimitiveClusters = std::max(maximumPrimitiveClusters,
                static_cast<uint32_t>(std::min<uint64_t>(count, blasClusterReferenceCapacity_)));
        }
        // Hidden instances may become visible without recreating this session.
        const uint32_t instanceCapacity = rtRepresentationCount_;
        if (desc.maxBlasBytes == 0 || desc.maxBlasBuilds == 0 ||
            instanceCapacity == 0 || maximumPrimitiveClusters == 0) {
            log = "MeshletStreamRuntime cluster RTX requires non-zero BLAS budgets and geometry";
            return makeError(Error::InvalidArgument);
        }
        uint32_t referenceLimit = blasClusterReferenceCapacity_;
        const uint32_t buildLimit = std::min(desc.maxBlasBuilds, instanceCapacity);
        ClusterAccelerationStructureBuildSizes blasSizes;
        for (;;) {
            // Every admitted build has at least one reference. Preserve instance
            // coverage while reducing reference storage to fit the byte budget.
            const uint32_t buildCount = std::min(buildLimit, referenceLimit);
            const uint32_t perBuild = std::min(maximumPrimitiveClusters, referenceLimit);
            result = device.queryClusterAccelerationStructureBottomLevelBuildSizes(
                ClusterAccelerationStructureBottomLevelBuildSizesDesc{
                    .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                    .maxClusterCountPerAccelerationStructure = perBuild,
                    .maxTotalClusterCount = referenceLimit,
                    .maxAccelerationStructureCount = buildCount,
                }).transform([&](auto rhiValue) { blasSizes = std::move(rhiValue); });
            if (!result || blasSizes.accelerationStructureSize == 0 || blasSizes.buildScratchSize == 0) {
                log = std::string("queryClusterAccelerationStructureBottomLevelBuildSizes(stream BLAS) returned ") +
                    resultToString(result);
                return result ? makeError(Error::Failure) : result;
            }
            if (blasSizes.accelerationStructureSize <= desc.maxBlasBytes) {
                blasClusterReferenceCapacity_ = referenceLimit;
                blasBuildCapacity_ = buildCount;
                maxBlasClustersPerBuild_ = perBuild;
                break;
            }
            if (referenceLimit == 1) {
                log = "MeshletStreamRuntime maxBlasBytes cannot hold one dynamic cluster BLAS";
                return makeError(Error::OutOfMemory);
            }
            referenceLimit = std::max(referenceLimit / 2u, 1u);
        }
        if (blasSizes.accelerationStructureSize > UINT32_MAX) { return makeError(Error::OutOfMemory); }
        const uint64_t blasAlign = std::max<uint64_t>(clusterProperties.bottomLevelStorageAlignment, 1u);
        const uint64_t minPersistentBytes = std::min<uint64_t>(
            desc.maxBlasBytes,
            std::max<uint64_t>(blasSizes.accelerationStructureSize * 4u, 16ull * 1024ull * 1024ull));
        uint64_t persistentBytes = std::min<uint64_t>(
            desc.maxBlasBytes,
            ((minPersistentBytes + blasAlign - 1u) / blasAlign) * blasAlign);
        if (persistentBytes > UINT32_MAX) {
            persistentBytes = (uint64_t(UINT32_MAX) / blasAlign) * blasAlign;
        }
        if (blasSizes.accelerationStructureSize > desc.maxBlasStagingBytes) {
            log = "Dirty BLAS implicit build arena exceeds maxBlasStagingBytes";
            return makeError(Error::OutOfMemory);
        }
        uint32_t relocationBytes = 4u * 1024u * 1024u;
        if (const char* value = std::getenv("METALLIC_BLAS_STORAGE_BYTES")) {
            char* end = nullptr;
            const auto bytes = std::strtoull(value, &end, 10);
            if (end == value || *end != '\0' || bytes == 0 || bytes > std::min<uint64_t>(desc.maxBlasBytes, UINT32_MAX) ||
                bytes % clusterProperties.bottomLevelStorageAlignment != 0) {
                log = "METALLIC_BLAS_STORAGE_BYTES must be aligned, nonzero and within maxBlasBytes";
                return makeError(Error::InvalidArgument);
            }
            persistentBytes = bytes;
        }
        if (const char* value = std::getenv("METALLIC_BLAS_RELOCATE_BYTES")) {
            char* end = nullptr;
            const auto bytes = std::strtoull(value, &end, 10);
            if (end == value || *end != '\0' || bytes > UINT32_MAX) {
                log = "METALLIC_BLAS_RELOCATE_BYTES must be a 32-bit byte budget";
                return makeError(Error::InvalidArgument);
            }
            relocationBytes = uint32_t(bytes);
        }
        spdlog::info("[MeshletStreamRuntime] BLAS storageBytes={} referenceCapacity={} buildCapacity={}",
            persistentBytes,
            blasClusterReferenceCapacity_, blasBuildCapacity_);
        result = createAndPopulateHostStorageBuffer<MeshletStreamGPUInstanceBLAS>(
            device, asset_.instanceCount(), instanceBlasBuffer_, log,
            "MeshletStreamRuntime instance BLAS inputs",
            [](MeshletStreamGPUInstanceBLAS& instanceBlas, size_t) {
                instanceBlas = MeshletStreamGPUInstanceBLAS{};
            }, BufferUsageBits::TransferSource | BufferUsageBits::ShaderDeviceAddress);
        if (!result) { return result; }
        instanceBlasBufferState_ = ResourceState::Undefined;

        {
            rtRepresentationGroupCapacity_ = static_cast<uint32_t>(std::min(
                uint64_t(asset_.groupCount()) * 3u, uint64_t(blasClusterReferenceCapacity_)));
            result = createAndPopulateHostStorageBuffer<MeshletStreamGPUInstanceBLAS>(
                device, rtRepresentationCount_, rtRepresentationBuffer_, log,
                "MeshletStreamRuntime RT representations",
                [](MeshletStreamGPUInstanceBLAS& representation, size_t) { representation = {}; },
                BufferUsageBits::TransferSource | BufferUsageBits::ShaderDeviceAddress);
            if (!result) { return result; }
            const auto createRTBuffer = [&](uint64_t bytes, uint32_t stride,
                                            std::unique_ptr<Buffer>& buffer, std::string_view label) {
                return createNamedBuffer(device, BufferDesc{
                    .size = bytes, .structureStride = stride,
                    .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::ShaderDeviceAddress,
                    .memoryLocation = MemoryLocation::Device,
                }, buffer, log, label);
            };
            result = createRTBuffer(uint64_t(rtRepresentationGroupCapacity_) * sizeof(MeshletStreamGPURTRepresentationGroup),
                sizeof(MeshletStreamGPURTRepresentationGroup), rtRepresentationGroupBuffer_,
                "MeshletStreamRuntime RT representation groups");
            if (!result) { return result; }
            result = createRTBuffer(sizeof(MeshletStreamGPUActiveHeader), sizeof(MeshletStreamGPUActiveHeader),
                rtRepresentationHeaderBuffer_, "MeshletStreamRuntime RT representation header");
            if (!result) { return result; }
            result = createRTBuffer(uint64_t(rtRepresentationStateWordCount_) * sizeof(uint32_t), sizeof(uint32_t),
                rtRepresentationStateBuffer_, "MeshletStreamRuntime RT representation state");
            if (!result) { return result; }
            result = createRTBuffer(uint64_t(asset_.primitiveCount()) * 16u * sizeof(uint32_t), sizeof(uint32_t),
                rtRepresentationCacheBuffer_, "MeshletStreamRuntime RT representation cache");
            if (!result) { return result; }

            // LOD classification records followed by one actual terminal-cut
            // approximation record per primitive for owner demand importance.
            std::vector<MeshletStreamGPURTRepresentationLODMetadata> metadata(
                size_t(asset_.lodLevelCount()) + asset_.primitiveCount());
            std::vector<std::array<double, 6>> bounds(metadata.size(), {
                std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()});
            const auto includeBounds = [&](size_t level, const auto& group) {
                for (uint32_t axis = 0; axis < 3; ++axis) {
                    bounds[level][axis] = std::min(bounds[level][axis],
                        double(group.boundsCenterRadius[axis]) - group.boundsCenterRadius[3]);
                    bounds[level][axis + 3] = std::max(bounds[level][axis + 3],
                        double(group.boundsCenterRadius[axis]) + group.boundsCenterRadius[3]);
                }
            };
            for (const auto& group : asset_.groups()) {
                const uint32_t level = asset_.primitives()[group.primitiveIndex].lodLevelOffset + group.lodLevel;
                includeBounds(level, group);
                metadata[level].errorAndPadding[0] = std::max(metadata[level].errorAndPadding[0], group.maxQuadricError);
            }
            for (uint32_t primitive = 0; primitive < asset_.primitiveCount(); ++primitive) {
                const size_t output = size_t(asset_.lodLevelCount()) + primitive;
                // A terminal group's own error is the FLT_MAX stop sentinel.
                // Its clusters carry the approximation error of the groups
                // which generated them; original clusters have no such error.
                for (uint32_t terminal : asset_.primitiveTerminalGroups(primitive)) {
                    const auto& group = asset_.groups()[terminal];
                    includeBounds(output, group);
                    for (uint32_t cluster = 0; cluster < group.clusterCount; ++cluster) {
                        const uint32_t refined = asset_.refinedGroups()[group.clusterRefinedOffset + cluster];
                        if (refined == UINT32_MAX) { continue; }
                        const auto& source = asset_.groups()[refined];
                        includeBounds(output, source);
                        metadata[output].errorAndPadding[0] = std::max(
                            metadata[output].errorAndPadding[0], source.maxQuadricError);
                    }
                }
            }
            for (size_t level = 0; level < metadata.size(); ++level) {
                if (bounds[level][0] == std::numeric_limits<double>::infinity()) { continue; }
                double radiusSquared = 0.0;
                for (uint32_t axis = 0; axis < 3; ++axis) {
                    const double center = (bounds[level][axis] + bounds[level][axis + 3]) * 0.5;
                    metadata[level].boundsCenterRadius[axis] = static_cast<float>(center);
                    // Account for rounding the center, then round the enclosing
                    // radius outward so classification remains conservative.
                    const double extent = std::max(
                        std::abs(bounds[level][axis] - metadata[level].boundsCenterRadius[axis]),
                        std::abs(bounds[level][axis + 3] - metadata[level].boundsCenterRadius[axis]));
                    radiusSquared += extent * extent;
                }
                metadata[level].boundsCenterRadius[3] = std::nextafter(
                    static_cast<float>(std::sqrt(radiusSquared)), std::numeric_limits<float>::infinity());
            }
            result = createAndPopulateHostStorageBuffer<MeshletStreamGPURTRepresentationLODMetadata>(
                device, metadata.size(), rtRepresentationMetadataBuffer_, log,
                "MeshletStreamRuntime RT LOD and fallback metadata",
                [&metadata](MeshletStreamGPURTRepresentationLODMetadata& output, size_t index) { output = metadata[index]; },
                BufferUsageBits::TransferSource);
            if (!result) { return result; }
        }

        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = std::max<uint64_t>(
                    static_cast<uint64_t>(blasBuildCapacity_) * sizeof(MeshletStreamGPUBLASBuildInfo),
                    sizeof(MeshletStreamGPUBLASBuildInfo)),
                .structureStride = sizeof(MeshletStreamGPUBLASBuildInfo),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasBuildInfoBuffer_,
            log,
            "MeshletStreamRuntime BLAS build infos");
        if (!result) {
            return result;
        }
        blasBuildInfoBufferState_ = ResourceState::Undefined;

        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = static_cast<uint64_t>(blasClusterReferenceCapacity_) * sizeof(uint64_t),
                .structureStride = sizeof(uint64_t),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasClusterReferenceBuffer_,
            log,
            "MeshletStreamRuntime BLAS cluster references");
        if (!result) {
            return result;
        }
        blasClusterReferenceBufferState_ = ResourceState::Undefined;
        blasClusterReferenceAddress_ = blasClusterReferenceBuffer_->deviceAddress();
        if (blasClusterReferenceAddress_ == 0) {
            log = "MeshletStreamRuntime BLAS cluster reference buffer has no device address";
            return makeError(Error::Failure);
        }

        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = persistentBytes,
                .usage = BufferUsageBits::AccelerationStructureStorage |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasStorageBuffer_,
            log,
            "MeshletStreamRuntime dynamic BLAS storage");
        if (!result) {
            return result;
        }
        const uint64_t scratchAlignment = clusterProperties.scratchAlignment;
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = blasSizes.buildScratchSize + scratchAlignment - 1u,
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasScratchBuffer_,
            log,
            "MeshletStreamRuntime dynamic BLAS scratch");
        if (!result) {
            return result;
        }
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = static_cast<uint64_t>(blasBuildCapacity_) * sizeof(uint64_t),
                .structureStride = sizeof(uint64_t),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::AccelerationStructureStorage |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasAddressBuffer_,
            log,
            "MeshletStreamRuntime dynamic BLAS addresses");
        if (!result) {
            return result;
        }
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = static_cast<uint64_t>(blasBuildCapacity_) * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            blasSizeBuffer_,
            log,
            "MeshletStreamRuntime dynamic BLAS sizes");
        if (!result) {
            return result;
        }

        if (blasStorageBuffer_->deviceAddress() == 0 ||
            blasScratchBuffer_->deviceAddress() == 0 ||
            blasAddressBuffer_->deviceAddress() == 0 ||
            blasSizeBuffer_->deviceAddress() == 0) {
            log = "MeshletStreamRuntime dynamic BLAS buffers have no device addresses";
            return makeError(Error::Failure);
        }

        gpuBlasAllocator_ = std::make_unique<GPUBLASAllocator>();
        const uint64_t importanceOffset = (uint64_t(asset_.groupCount()) * 3u +
            uint64_t(asset_.lodLevelCount()) * 4u + uint64_t(asset_.primitiveCount()) * 12u +
            uint64_t(asset_.instanceCount()) * 4u) * sizeof(uint32_t);
        const uint64_t importanceAddress = rtRepresentationStateBuffer_->deviceAddress() + importanceOffset;
        const uint64_t priorityOrderAddress = importanceAddress +
            uint64_t(rtRepresentationCount_) * sizeof(MeshletStreamGPURTRepresentationImportance);
        const uint64_t priorityCacheControlAddress = priorityOrderAddress +
            uint64_t(rtRepresentationCount_) * 6u * sizeof(uint32_t);
        result = gpuBlasAllocator_->initialize(device,
            *rtRepresentationBuffer_,
            *blasHeaderBuffer_, *blasBuildInfoBuffer_, *blasSizeBuffer_, *blasAddressBuffer_, *blasStorageBuffer_,
            blasClusterReferenceAddress_, instanceCapacity, blasSizes.accelerationStructureSize,
            clusterProperties, relocationBytes, *rtRepresentationStateBuffer_,
            importanceAddress, priorityOrderAddress, priorityCacheControlAddress,
            blasClusterReferenceCapacity_, blasBuildCapacity_, feedbackQueueAccess, log, pipelineCache);
        if (!result) { return result; }
        spdlog::info("[MeshletStreamRuntime] GPU BLAS allocator persistentBytes={} stagingBytes={} relocationBudget={}",
            persistentBytes, blasSizes.accelerationStructureSize, relocationBytes);

        if (desc.maxFallbackBlasBytes == 0) {
            log = "MeshletStreamRuntime fallback BLAS budget must be non-zero";
            return makeError(Error::InvalidArgument);
        }
        if (lockedFallbackPrimitives.empty()) {
            log = "MeshletStreamRuntime cluster RTX requires at least one locked fallback primitive";
            return makeError(Error::OutOfMemory);
        }

        const uint64_t bottomLevelAlignment = clusterProperties.bottomLevelStorageAlignment;
        if (bottomLevelAlignment == 0) {
            log = "MeshletStreamRuntime fallback BLAS alignment is unavailable";
            return makeError(Error::Failure);
        }
        std::unordered_map<uint32_t, ClusterAccelerationStructureBuildSizes> sizeCache;
        uint64_t totalFallbackReferences = 0;
        uint64_t fallbackStorageBytes = 0;
        uint64_t fallbackScratchBytes = 0;
        fallbackBlasPrimitives_.reserve(lockedFallbackPrimitives.size());
        for (uint32_t primitiveIndex : lockedFallbackPrimitives) {
            uint64_t primitiveReferences = 0;
            for (uint32_t groupIndex : asset_.primitiveTerminalGroups(primitiveIndex)) {
                const uint32_t pageIndex = asset_.groups()[groupIndex].pageIndex;
                const uint32_t clusterCount = asset_.pages()[pageIndex].clusterCount;
                if (clusterCount > std::numeric_limits<uint64_t>::max() - primitiveReferences) {
                    log = "MeshletStreamRuntime primitive fallback CLAS reference count overflowed";
                    return makeError(Error::InvalidArgument);
                }
                primitiveReferences += clusterCount;
            }
            if (primitiveReferences == 0 || primitiveReferences > std::numeric_limits<uint32_t>::max()) {
                log = "MeshletStreamRuntime primitive fallback CLAS reference count overflowed";
                return makeError(Error::InvalidArgument);
            }
            const uint32_t clusterCount = static_cast<uint32_t>(primitiveReferences);
            auto [iter, inserted] = sizeCache.try_emplace(clusterCount);
            if (inserted) {
                result = device.queryClusterAccelerationStructureBottomLevelBuildSizes(ClusterAccelerationStructureBottomLevelBuildSizesDesc{
                        .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                        .maxClusterCountPerAccelerationStructure = clusterCount,
                        .maxTotalClusterCount = clusterCount,
                        .maxAccelerationStructureCount = 1,
                    }).transform([&](auto rhiValue) { iter->second = std::move(rhiValue); });
                if (!result ||
                    iter->second.accelerationStructureSize == 0 ||
                    iter->second.buildScratchSize == 0) {
                    log = std::string("queryClusterAccelerationStructureBottomLevelBuildSizes(fallback BLAS) returned ") +
                        resultToString(result);
                    return result ? makeError(Error::Failure) : result;
                }
            }
            if (fallbackStorageBytes >
                std::numeric_limits<uint64_t>::max() - (bottomLevelAlignment - 1u)) {
                log = "MeshletStreamRuntime fallback BLAS storage alignment overflowed";
                return makeError(Error::InvalidArgument);
            }
            const uint64_t storageOffset = alignUp(fallbackStorageBytes, bottomLevelAlignment);
            if (storageOffset > desc.maxFallbackBlasBytes ||
                iter->second.accelerationStructureSize > desc.maxFallbackBlasBytes - storageOffset) {
                log = "MeshletStreamRuntime maxFallbackBlasBytes cannot hold all terminal fallback BLASes";
                return makeError(Error::OutOfMemory);
            }
            if (primitiveReferences > std::numeric_limits<uint64_t>::max() - totalFallbackReferences) {
                log = "MeshletStreamRuntime total fallback CLAS reference count overflowed";
                return makeError(Error::InvalidArgument);
            }
            fallbackBlasPrimitives_.push_back(FallbackBLASPrimitive{
                .primitiveIndex = primitiveIndex,
                .referenceCount = clusterCount,
                .referenceOffset = totalFallbackReferences,
                .storageOffset = storageOffset,
            });
            totalFallbackReferences += primitiveReferences;
            if (iter->second.accelerationStructureSize >
                std::numeric_limits<uint64_t>::max() - storageOffset) {
                log = "MeshletStreamRuntime fallback BLAS storage size overflowed";
                return makeError(Error::InvalidArgument);
            }
            fallbackStorageBytes = storageOffset + iter->second.accelerationStructureSize;
            fallbackScratchBytes = std::max(fallbackScratchBytes, iter->second.buildScratchSize);
        }
        if (fallbackBlasPrimitives_.empty()) {
            log = "MeshletStreamRuntime maxFallbackBlasBytes cannot hold one locked fallback primitive";
            return makeError(Error::OutOfMemory);
        }
        if (totalFallbackReferences > std::numeric_limits<uint64_t>::max() / sizeof(uint64_t)) {
            log = "MeshletStreamRuntime total fallback CLAS reference bytes overflowed";
            return makeError(Error::InvalidArgument);
        }

        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = fallbackStorageBytes,
                .usage = BufferUsageBits::AccelerationStructureStorage |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            fallbackBlasStorageBuffer_,
            log,
            "MeshletStreamRuntime fallback BLAS storage");
        if (!result) {
            return result;
        }
        const uint64_t fallbackStorageAddress =
            fallbackBlasStorageBuffer_->deviceAddress();

        fallbackBuild_ = std::make_shared<FallbackBLASBuild>();
        fallbackBuild_->remainingPrimitives = fallbackBlasPrimitives_.size();
        fallbackBuild_->totalReferences = totalFallbackReferences;
        fallbackBuild_->scratchBytes = fallbackScratchBytes;
        fallbackBuild_->scratchAlignment = scratchAlignment;

        const uint64_t primitiveAddressBytes =
            static_cast<uint64_t>(asset_.primitiveCount()) * sizeof(uint64_t);
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = primitiveAddressBytes,
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
            },
            fallbackBlasAddressBuffer_,
            log,
            "MeshletStreamRuntime fallback BLAS address table");
        if (!result) {
            return result;
        }
        auto* fallbackAddresses = static_cast<uint64_t*>(fallbackBlasAddressBuffer_->map());
        if (fallbackAddresses == nullptr) {
            log = "MeshletStreamRuntime fallback BLAS address table map failed";
            return makeError(Error::Failure);
        }
        std::fill_n(fallbackAddresses, asset_.primitiveCount(), uint64_t{0});
        fallbackBlasAddressBuffer_->flush({0, primitiveAddressBytes});
        fallbackBlasAddressBuffer_->unmap();

        if (fallbackStorageAddress == 0) {
            log = "MeshletStreamRuntime fallback BLAS storage buffer has no device address";
            return makeError(Error::Failure);
        }

        tlasInstanceCapacity_ = std::max<uint32_t>(
            asset_.instanceCount() + std::max<uint32_t>(asset_.assemblyInstanceCount() * 8u, 256u), 1u);
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = static_cast<uint64_t>(tlasInstanceCapacity_) *
                    sizeof(RayTracingGPUInstance),
                .structureStride = sizeof(RayTracingGPUInstance),
                .usage = BufferUsageBits::Storage |
                    BufferUsageBits::TransferSource |
                    BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            tlasInstanceBuffer_,
            log,
            "MeshletStreamRuntime TLAS instances");
        if (!result) {
            return result;
        }
        tlasInstanceBufferState_ = ResourceState::Undefined;
        const RayTracingAccelerationStructureBuildInputs tlasInputs{
            .type = RayTracingAccelerationStructureType::TopLevel,
            .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .instanceCount = tlasInstanceCapacity_,
        };
        RayTracingAccelerationStructureBuildSizes tlasSizes;
        result = device.queryRayTracingAccelerationStructureBuildSizes(tlasInputs).transform([&](auto rhiValue) { tlasSizes = std::move(rhiValue); });
        if (!result) {
            log = resultMessage(
                "queryRayTracingAccelerationStructureBuildSizes(MeshletStreamRuntime TLAS)",
                result);
            return result;
        }

        RayTracingAccelerationStructureProperties rtasProperties;
        result = device.queryRayTracingAccelerationStructureProperties().transform([&](auto rhiValue) { rtasProperties = std::move(rhiValue); });
        if (!result) {
            log = resultMessage(
                "queryRayTracingAccelerationStructureProperties(MeshletStreamRuntime)",
                result);
            return result;
        }
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = tlasSizes.buildScratchSize + rtasProperties.scratchAlignment - 1u,
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            tlasScratchBuffer_,
            log,
            "MeshletStreamRuntime TLAS scratch");
        if (!result) {
            return result;
        }
        result = device.createRayTracingAccelerationStructure(RayTracingAccelerationStructureDesc{
                .type = RayTracingAccelerationStructureType::TopLevel,
                .buildFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                .size = tlasSizes.accelerationStructureSize,
            }).transform([&](auto rhiValue) { tlas_ = std::move(rhiValue); });
        if (!result) {
            log = resultMessage(
                "createRayTracingAccelerationStructure(MeshletStreamRuntime TLAS)",
                result);
            return result;
        }
    }
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = pageTableByteSize,
            .structureStride = sizeof(StreamPageTableEntry),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination |
                (clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None) |
                (debugReadbackEnabled_ ? BufferUsageBits::TransferSource : BufferUsageBits::None),
            .memoryLocation = MemoryLocation::Device,
        },
        pageTableBuffer_,
        log,
        "MeshletStreamRuntime page table");
    if (!result) {
        return result;
    }
    pageTableState_ = ResourceState::Undefined;
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = requestByteSize,
            .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = feedbackQueueAccess,
        },
        requestBuffer_,
        log,
        "MeshletStreamRuntime request");
    if (!result) {
        return result;
    }
    requestBufferState_ = ResourceState::Undefined;
    const BufferDesc readbackDesc{
        .size = requestReadbackByteSize + kMeshletStreamDemandStatsWords * sizeof(uint32_t) +
            sizeof(MeshletStreamGPUBLASHeader) + sizeof(recentBlasAllocatorState_),
        .usage = BufferUsageBits::TransferDestination,
        .memoryLocation = MemoryLocation::HostReadback,
        .queueAccess = feedbackQueueAccess,
    };
    requestReadbacks_.resize(std::max(desc.queuedFrameCount, 1u) + 1u);
    for (auto& readback : requestReadbacks_) {
        result = createNamedBuffer(device, readbackDesc, readback.buffer,
            log, "MeshletStreamRuntime completed feedback");
        if (!result) { return result; }
    }
    if (requestCopyQueue_) {
        result = requestCopyTracker_.initialize(device, *requestCopyQueue_);
        if (!result) {
            log += resultMessage("initialize meshlet feedback copy queue", result);
            return result;
        }
    }
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = sizeof(StreamRequestBufferHeader),
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
        },
        requestClearBuffer_,
        log,
        "MeshletStreamRuntime request clear");
    if (!result) {
        return result;
    }
    StreamRequestBufferHeader clearHeader{
        .maxLoadRequests = maxGpuPageRequests_,
        .maxUnloadRequests = maxGpuPageUnloadRequests_,
    };
    result = updateHostBuffer(*requestClearBuffer_, &clearHeader, sizeof(clearHeader));
    if (!result) {
        return result;
    }
    result = createHostStorageBuffer(
        device,
        sizeof(MeshletStreamGPUParams),
        paramsBuffer_,
        log,
        "MeshletStreamRuntime params", clusterRtxEnabled_ ? BufferUsageBits::ShaderDeviceAddress : BufferUsageBits::None);
    if (!result) {
        return result;
    }
    result = createNamedBuffer(
        device,
        BufferDesc{
            .size = static_cast<uint64_t>(visibleClusterCapacity()) *
                sizeof(CompactStreamVisibleRecord),
            .structureStride = sizeof(CompactStreamVisibleRecord),
            .usage = debugReadbackEnabled_ ? BufferUsageBits::Storage | BufferUsageBits::TransferSource : BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        },
        visibleClusterBuffer_,
        log,
        "MeshletStreamRuntime visible clusters");
    if (!result) {
        return result;
    }
    spdlog::info("[MeshletStreamRuntime] Visible records capacity={} stride={} bytes={}",
        visibleClusterCapacity(), sizeof(CompactStreamVisibleRecord), visibleClusterBuffer_->desc().size);
    visibleClusterBufferState_ = ResourceState::Undefined;
    result = createHostStorageBuffer(
        device,
        sizeof(MeshletStreamGPURasterBindings),
        rasterBindingsBuffer_,
        log,
        "MeshletStreamRuntime raster bindings");
    if (!result) {
        return result;
    }
    result = createHostStorageBuffer(
        device,
        sizeof(ViewConstants),
        fallbackViewConstantsBuffer_,
        log,
        "MeshletStreamRuntime fallback view constants");
    if (!result) {
        return result;
    }

    residentPageFrames_.resize(std::max(desc.queuedFrameCount, 1u));
    for (ResidentPageFrame& frame : residentPageFrames_) {
        result = createHostStorageBuffer(
            device,
            std::max<uint64_t>(
                static_cast<uint64_t>(residentPageCapacity_) * sizeof(uint32_t),
                sizeof(uint32_t)),
            frame.buffer,
            log,
            "MeshletStreamRuntime resident pages");
        if (!result) {
            return result;
        }
    }

    // Lazy per-slot allocation: non-HWRT views allocate 0 buffers and static
    // HWRT scenes allocate only 1 buffer instead of eagerly creating 3 slots.
    instanceMetaBuffers_.clear();
    instanceMetaBuffers_.resize(std::max(desc.queuedFrameCount, 3u));
    instanceMetaSlot_ = 0;
    instanceMetaCount_ = static_cast<uint32_t>(asset_.instanceCount());
    instanceMetaSceneIdentity_ = 0;
    instanceMetaStructuralRevision_ = 0;
    instanceMetaContentRevision_ = 0;
    instanceMetaTransformRevision_ = 0;
    instanceMetaVisibilityRevision_ = 0;
    instanceMetaRegionRevision_ = 0;
    instanceMetaLastFrameIndex_ = UINT64_MAX;
    instanceMetaValid_ = false;
    instanceMetaHadMoving_ = false;
    instanceMetaTransformRevisions_.clear();

    if (uint64_t(desc.rasterMaterialTextureCapacity) + 4u > device.capabilities().maxBindlessSampledImages) {
        log = "Stream raster material textures exceed the device descriptor capacity";
        return makeError(Error::Unsupported);
    }
    result = metallic::render::ResourceRegistry::forDevice(device).transform([&](auto rhiValue) { registry_ = std::move(rhiValue); });
    if (!result) { return result; }
    result = allocateAndWriteBuffer(*registry_, *pageBuffer_, pageHandle_, log, "meshlet stream pages");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *activeGroupBuffer_, activeGroupHandle_, log, "meshlet stream active groups");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *activeHeaderBuffer_, activeHeaderHandle_, log, "meshlet stream active header");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *pageTableBuffer_, pageTableHandle_, log, "meshlet stream page table");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *paramsBuffer_, paramsHandle_, log, "meshlet stream params");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *visibleClusterBuffer_,
        visibleClusterHandle_,
        log,
        "meshlet stream visible clusters");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *rasterBindingsBuffer_,
        rasterBindingsHandle_,
        log,
        "meshlet stream raster bindings");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *fallbackViewConstantsBuffer_,
        fallbackViewConstantsHandle_,
        log,
        "meshlet stream fallback view constants");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *rasterInstanceCandidatesBuffer_,
        rasterInstanceCandidatesHandle_, log, "meshlet stream instance candidates");
    if (!result) { return result; }
    result = updateRasterBindings(MeshletStreamGPURasterBindings{});
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *requestBuffer_, requestHandle_, log, "meshlet stream request");
    if (!result) {
        return result;
    }
    for (ResidentPageFrame& frame : residentPageFrames_) {
        result = allocateAndWriteBuffer(
            *registry_,
            *frame.buffer,
            frame.handle,
            log,
            "meshlet stream resident pages");
        if (!result) {
            return result;
        }
    }
    result = allocateAndWriteBuffer(*registry_, *instanceBuffer_, instanceHandle_, log, "meshlet stream instances");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *primitiveBuffer_, primitiveHandle_, log, "meshlet stream primitives");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *lodLevelBuffer_, lodLevelHandle_, log, "meshlet stream LOD levels");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *groupBuffer_, groupHandle_, log, "meshlet stream groups");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *lodTopologyBuffer_, lodTopologyHandle_, log, "meshlet stream LOD topology");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *lodStateBuffer_, lodStateHandle_, log, "meshlet stream LOD frontier");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(*registry_, *demandBuffer_, demandHandle_, log, "meshlet stream demand");
    if (!result) { return result; }
    result = allocateAndWriteBuffer(*registry_, *nodeBuffer_, nodeHandle_, log, "meshlet stream hierarchy nodes");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *drawIndirectBuffer_,
        drawIndirectHandle_,
        log,
        "meshlet stream draw indirect");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *traversalHeaderBuffer_,
        traversalHeaderHandle_,
        log,
        "meshlet stream traversal header");
    if (!result) {
        return result;
    }
    result = allocateAndWriteBuffer(
        *registry_,
        *traversalWorkBuffer_,
        traversalWorkHandle_,
        log,
        "meshlet stream traversal work");
    if (!result) {
        return result;
    }
    if (clasPool_ != nullptr) {
        result = allocateAndWriteBuffer(
            *registry_,
            *clasPool_->clusterAddressBuffer(),
            clasAddressHandle_,
            log,
            "meshlet stream CLAS addresses");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *clasPool_->pageTableBuffer(),
            clasPageTableHandle_,
            log,
            "meshlet stream CLAS page table");
        if (!result) {
            return result;
        }
    }
    if (desc.enableClusterRtx) {
        result = allocateAndWriteBuffer(
            *registry_,
            *blasHeaderBuffer_,
            blasHeaderHandle_,
            log,
            "meshlet stream BLAS header");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *instanceBlasBuffer_,
            instanceBlasHandle_,
            log,
            "meshlet stream instance BLAS inputs");
        if (!result) {
            return result;
        }
        if (blasRepresentationsEnabled_) {
            for (auto [buffer, handle, label] : {
                     std::tuple{rtRepresentationBuffer_.get(), &rtRepresentationHandle_, "meshlet RT representations"},
                     std::tuple{rtRepresentationGroupBuffer_.get(), &rtRepresentationGroupHandle_, "meshlet RT representation groups"},
                     std::tuple{rtRepresentationHeaderBuffer_.get(), &rtRepresentationHeaderHandle_, "meshlet RT representation header"},
                     std::tuple{rtRepresentationStateBuffer_.get(), &rtRepresentationStateHandle_, "meshlet RT representation state"},
                     std::tuple{rtRepresentationCacheBuffer_.get(), &rtRepresentationCacheHandle_, "meshlet RT representation cache"},
                     std::tuple{rtRepresentationMetadataBuffer_.get(), &rtRepresentationMetadataHandle_, "meshlet RT representation metadata"}}) {
                result = allocateAndWriteBuffer(*registry_, *buffer, *handle, log, label);
                if (!result) { return result; }
            }
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *blasBuildInfoBuffer_,
            blasBuildInfoHandle_,
            log,
            "meshlet stream BLAS build infos");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *blasClusterReferenceBuffer_,
            blasClusterReferenceHandle_,
            log,
            "meshlet stream BLAS cluster references");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *fallbackBlasAddressBuffer_,
            fallbackBlasAddressHandle_,
            log,
            "meshlet stream fallback BLAS addresses");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *blasAddressBuffer_,
            dynamicBlasAddressHandle_,
            log,
            "meshlet stream dynamic BLAS addresses");
        if (!result) {
            return result;
        }
        result = allocateAndWriteBuffer(
            *registry_,
            *tlasInstanceBuffer_,
            tlasInstanceHandle_,
            log,
            "meshlet stream TLAS instances");
        if (!result) {
            return result;
        }
    }

    phase.next("streamInit.updatePass");
    updatePass_ = std::make_unique<UpdatePass>();
    result = updatePass_->initialize(device, *registry_, updateByteSize, desc.queuedFrameCount, log, pipelineCache);
    if (!result) {
        return result;
    }
    phase.next("streamInit.traversalPass");
    traversalPass_ = std::make_unique<TraversalPass>();
    result = traversalPass_->initialize(device, log, pipelineCache);
    if (!result) {
        return result;
    }
    phase.next("streamInit.activePass");
    activeBuildPass_ = std::make_unique<ActiveBuildPass>();
    result = activeBuildPass_->initialize(device, log, pipelineCache);
    if (!result) {
        return result;
    }
    if (desc.enableClusterRtx) {
        blasInputPass_ = std::make_unique<BLASInputPass>();
        result = blasInputPass_->initialize(device, log, pipelineCache);
        if (!result) {
            return result;
        }
        tlasInputPass_ = std::make_unique<TLASInputPass>();
        result = tlasInputPass_->initialize(device, log, pipelineCache);
        if (!result) {
            return result;
        }
        if (clasPool_->usesGPUAllocation()) {
            gpuFallbackPass_ = std::make_unique<GPUFallbackPass>();
            result = gpuFallbackPass_->initialize(device, log);
            if (!result) { return result; }
        }
        result = createFallbackBuildWorkspace(device, log);
        if (!result) { return result; }
    }

    frameUploads_.resize(std::max(desc.queuedFrameCount, 1u));
    for (size_t i = 1; i < frameUploads_.size(); ++i) {
        auto& slot = frameUploads_[i];
        if (!(result = device.createBuffer(paramsBuffer_->desc()).transform([&](auto rhiValue) { slot.params = std::move(rhiValue); })) ||
            !(result = device.createBuffer(rasterBindingsBuffer_->desc()).transform([&](auto rhiValue) { slot.raster = std::move(rhiValue); })) ||
            !(result = device.createBuffer(requestClearBuffer_->desc()).transform([&](auto rhiValue) { slot.clear = std::move(rhiValue); })) ||
            !(result = device.createBuffer(rasterInstanceCandidatesBuffer_->desc()).transform([&](auto rhiValue) { slot.instanceCandidates = std::move(rhiValue); })) ||
            !(result = device.createBuffer(fallbackViewConstantsBuffer_->desc()).transform([&](auto rhiValue) { slot.fallbackView = std::move(rhiValue); })) ||
            !(result = allocateAndWriteBuffer(*registry_, *slot.params, slot.paramsHandle, log, "stream frame params")) ||
            !(result = allocateAndWriteBuffer(*registry_, *slot.instanceCandidates, slot.instanceCandidatesHandle, log, "stream frame instance candidates")) ||
            !(result = allocateAndWriteBuffer(*registry_, *slot.fallbackView, slot.fallbackViewHandle, log, "stream frame fallback view")) ||
            !(result = allocateAndWriteBuffer(*registry_, *slot.raster, slot.rasterHandle, log, "stream frame raster"))) {
            return result;
        }
    }
    return {};
}

Result<> MeshletStreamRuntime::createFallbackBuildWorkspace(Device& device, std::string& log)
{
    if (!fallbackBuild_ || !clasPool_ || !fallbackBlasStorageBuffer_) {
        log = "MeshletStreamRuntime fallback BLAS workspace prerequisites are not initialized";
        return makeError(Error::InvalidArgument);
    }
    auto workspace = std::make_shared<FallbackBLASBuild::Workspace>();
    Result<> result = createNamedBuffer(
        device,
        BufferDesc{
            .size = fallbackBuild_->totalReferences * sizeof(uint64_t),
            .structureStride = sizeof(uint64_t),
            .usage = BufferUsageBits::Storage |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::HostUpload,
        },
        workspace->references,
        log,
        "MeshletStreamRuntime fallback BLAS references");
    if (!result) { return result; }
    const uint64_t fallbackReferenceAddress = workspace->references->deviceAddress();
    const uint64_t fallbackStorageAddress = fallbackBlasStorageBuffer_->deviceAddress();

    if (!clasPool_->usesGPUAllocation()) {
        result = createNamedBuffer(
            device,
            BufferDesc{
                .size = fallbackBuild_->scratchBytes + fallbackBuild_->scratchAlignment - 1u,
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            },
            workspace->scratch,
            log,
            "MeshletStreamRuntime fallback BLAS scratch");
        if (!result) { return result; }

        auto createFallbackHostBuffer = [&device, &log](
                                            uint64_t size,
                                            BufferUsageBits usage,
                                            std::unique_ptr<Buffer>& buffer,
                                            std::string_view label) {
            return createNamedBuffer(
                device,
                BufferDesc{
                    .size = size,
                    .usage = usage,
                    .memoryLocation = MemoryLocation::HostUpload,
                },
                buffer,
                log,
                label);
        };
        const uint64_t fallbackPrimitiveCount = fallbackBlasPrimitives_.size();
        const uint64_t fallbackBuildInfoBytes =
            fallbackPrimitiveCount * sizeof(MeshletStreamGPUBLASBuildInfo);
        const uint64_t fallbackDestinationBytes = fallbackPrimitiveCount * sizeof(uint64_t);

        result = createFallbackHostBuffer(
            fallbackBuildInfoBytes,
            BufferUsageBits::AccelerationStructureBuildInput | BufferUsageBits::ShaderDeviceAddress,
            workspace->infos,
            "MeshletStreamRuntime fallback BLAS build infos");
        if (!result) { return result; }
        auto* fallbackBuildInfos = static_cast<MeshletStreamGPUBLASBuildInfo*>(workspace->infos->map());
        if (fallbackBuildInfos == nullptr) {
            log = "MeshletStreamRuntime fallback BLAS build info buffer map failed";
            return makeError(Error::Failure);
        }
        for (size_t fallbackIndex = 0; fallbackIndex < fallbackBlasPrimitives_.size(); ++fallbackIndex) {
            const FallbackBLASPrimitive& fallback = fallbackBlasPrimitives_[fallbackIndex];
            const uint64_t referenceAddress = fallbackReferenceAddress +
                fallback.referenceOffset * sizeof(uint64_t);
            fallbackBuildInfos[fallbackIndex] = MeshletStreamGPUBLASBuildInfo{
                .clusterReferencesCount = fallback.referenceCount,
                .clusterReferencesStride = sizeof(uint64_t),
                .clusterReferencesAddressLow = static_cast<uint32_t>(referenceAddress),
                .clusterReferencesAddressHigh = static_cast<uint32_t>(referenceAddress >> 32u),
            };
        }
        workspace->infos->flush({0, fallbackBuildInfoBytes});
        workspace->infos->unmap();

        result = createFallbackHostBuffer(
            fallbackDestinationBytes,
            BufferUsageBits::Storage |
                BufferUsageBits::AccelerationStructureStorage |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            workspace->destinations,
            "MeshletStreamRuntime fallback BLAS destinations");
        if (!result) { return result; }
        auto* fallbackDestinations = static_cast<uint64_t*>(workspace->destinations->map());
        if (fallbackDestinations == nullptr) {
            log = "MeshletStreamRuntime fallback BLAS destination buffer map failed";
            return makeError(Error::Failure);
        }
        for (size_t fallbackIndex = 0; fallbackIndex < fallbackBlasPrimitives_.size(); ++fallbackIndex) {
            fallbackDestinations[fallbackIndex] =
                fallbackStorageAddress + fallbackBlasPrimitives_[fallbackIndex].storageOffset;
        }
        workspace->destinations->flush({0, fallbackDestinationBytes});
        workspace->destinations->unmap();

        if (fallbackStorageAddress == 0 || fallbackReferenceAddress == 0 ||
            workspace->scratch->deviceAddress() == 0 ||
            workspace->infos->deviceAddress() == 0 ||
            workspace->destinations->deviceAddress() == 0) {
            log = "MeshletStreamRuntime fallback BLAS buffers have no device addresses";
            return makeError(Error::Failure);
        }
    } else {
        if (fallbackStorageAddress == 0 || fallbackReferenceAddress == 0) {
            log = "MeshletStreamRuntime fallback BLAS buffers have no device addresses";
            return makeError(Error::Failure);
        }
        if (!gpuFallbackPass_) {
            log = "MeshletStreamRuntime GPU fallback pass is not initialized";
            return makeError(Error::InvalidArgument);
        }
        result = gpuFallbackPass_->populateWorkspace(*this, device, *workspace, log);
        if (!result) { return result; }
    }

    fallbackBuild_->workspace = std::move(workspace);
    const auto& ws = *fallbackBuild_->workspace;
    for (const auto* buffer : {ws.references.get(), ws.scratch.get(), ws.infos.get(),
            ws.destinations.get(), ws.metadata.get(), ws.pages.get(),
            ws.count.get(), ws.selected.get()}) {
        if (buffer) {
            fallbackBuild_->allocations.push_back({buffer->retainAllocation(), buffer->memoryInfo().sizeBytes});
        }
    }
    return {};
}

Result<> MeshletStreamRuntime::syncInstanceMeta(
    const scene::Scene& scene,
    std::span<const uint32_t> runtimeRenderNodeIndices,
    uint64_t frameIndex,
    std::string& log)
{
    if (!ready() || !scene.valid() || instanceMetaBuffers_.empty()) {
        log = "MeshletStreamRuntime is not ready for HWRT instance metadata sync.";
        return makeError(Error::InvalidArgument);
    }
    const std::span<const scene::MeshletStreamInstanceInfo> instances = asset_.instances();
    if (runtimeRenderNodeIndices.size() != instances.size()) {
        log = "MeshletStreamRuntime HWRT instance metadata mapping does not match stream instances.";
        return makeError(Error::InvalidArgument);
    }

    const uint64_t sceneIdentity = scene.resourceIdentity();
    const uint64_t structuralRevision = scene.sceneGraph().structuralRevision();
    const uint64_t contentRevision = scene.contentRevision();
    const uint64_t transformRevision = scene.transformRevision();
    const uint64_t visibilityRevision = scene.visibilityRevision();
    const uint64_t regionRevision = regionPublicationRevision_;

    const uint32_t assemblySlotCount = streamAssemblyView_.valid()
        ? static_cast<uint32_t>(streamAssemblyView_.cpuShadowSlots.size())
        : 0u;
    const uint32_t totalRecordCount = static_cast<uint32_t>(instances.size()) + assemblySlotCount;
    const bool sameInputs = instanceMetaValid_ &&
        instanceMetaSceneIdentity_ == sceneIdentity &&
        instanceMetaStructuralRevision_ == structuralRevision &&
        instanceMetaContentRevision_ == contentRevision &&
        instanceMetaTransformRevision_ == transformRevision &&
        instanceMetaVisibilityRevision_ == visibilityRevision &&
        instanceMetaRegionRevision_ == regionRevision &&
        instanceMetaAssemblyRevision_ == streamAssemblyRevision_ &&
        instanceMetaAssemblySlotCount_ == assemblySlotCount &&
        instanceMetaCount_ == totalRecordCount;

    if (sameInputs && (frameIndex == instanceMetaLastFrameIndex_ || !instanceMetaHadMoving_)) {
        instanceMetaLastFrameIndex_ = frameIndex;
        return {};
    }

    const bool comparePreviousMotion = instanceMetaValid_ &&
        instanceMetaSceneIdentity_ == sceneIdentity &&
        instanceMetaStructuralRevision_ == structuralRevision &&
        instanceMetaTransformRevisions_.size() == instances.size() &&
        frameIndex != instanceMetaLastFrameIndex_;

    std::vector<MeshletStreamInstanceMeta> records(totalRecordCount);
    std::vector<uint64_t> nextTransformRevisions(instances.size(), 0);
    const auto& renderNodes = scene.renderNodes();
    const auto& renderPrimitives = scene.renderPrimitives();
    const auto& materials = scene.materials();
    bool anyMoving = false;

    for (size_t index = 0; index < instances.size(); ++index) {
        const uint32_t runtimeRenderNodeIndex = runtimeRenderNodeIndices[index];
        if (runtimeRenderNodeIndex >= renderNodes.size()) {
            log = "MeshletStreamRuntime HWRT instance metadata render-node index out of range.";
            return makeError(Error::InvalidArgument);
        }
        const scene::RenderNode& renderNode = renderNodes[runtimeRenderNodeIndex];
        nextTransformRevisions[index] = renderNode.transformRevision;

        int32_t materialIndex = renderNode.materialIndex;
        if (materialIndex < 0 && renderNode.renderPrimitiveIndex >= 0 &&
            static_cast<size_t>(renderNode.renderPrimitiveIndex) < renderPrimitives.size()) {
            materialIndex = renderPrimitives[static_cast<size_t>(renderNode.renderPrimitiveIndex)].materialIndex;
        }

        uint32_t flags = 0;
        const bool assemblyOwned = (instances[index].visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u;
        const bool visible = !assemblyOwned && renderNode.visible && (regionCount_ == 0 || publishedRegionInstances_[index] != 0);
        if (visible) {
            flags |= kMeshletStreamInstanceVisible;
        }
        bool isBlend = false;
        if (materialIndex >= 0 && static_cast<size_t>(materialIndex) < materials.size()) {
            const scene::RenderMaterial& material = materials[static_cast<size_t>(materialIndex)];
            if (material.doubleSided) {
                flags |= kMeshletStreamInstanceDoubleSided;
            }
            if (material.alphaMode == "MASK") {
                flags |= kMeshletStreamInstanceAlphaMasked;
            } else if (material.alphaMode == "BLEND") {
                flags |= kMeshletStreamInstanceAlphaBlend;
                isBlend = true;
            }
        }
        if (visible && !isBlend) {
            flags |= kMeshletStreamInstanceCastShadow;
        }
        if (comparePreviousMotion && renderNode.transformRevision != instanceMetaTransformRevisions_[index]) {
            flags |= kMeshletStreamInstanceMoving;
            anyMoving = true;
        }

        records[index] = MeshletStreamInstanceMeta{
            .objectId = static_cast<uint32_t>(renderNode.object),
            .flags = flags,
        };
    }

    // Append HWRT instance metadata for GPU-expanded Nanite Assembly base & part slots
    // so Lumen HWRT & PathTrace recognize all Assembly TLAS customIndex entries.
    if (assemblySlotCount > 0u) {
        const auto slots = streamAssemblyView_.cpuShadowSlots;
        for (uint32_t s = 0u; s < assemblySlotCount; ++s) {
            const StreamAssemblyShadowSlot& slot = slots[s];
            int32_t materialIndex = slot.materialIndex != METALLIC_STREAM_ASSEMBLY_INVALID_INDEX
                ? static_cast<int32_t>(slot.materialIndex)
                : (slot.primitiveIndex < asset_.primitives().size()
                    ? static_cast<int32_t>(asset_.primitives()[slot.primitiveIndex].materialIndex)
                    : 0);
            uint32_t flags = 0u;
            if (slot.visible) {
                flags |= kMeshletStreamInstanceVisible;
            }
            bool isBlend = false;
            if (materialIndex >= 0 && static_cast<size_t>(materialIndex) < materials.size()) {
                const scene::RenderMaterial& material = materials[static_cast<size_t>(materialIndex)];
                if (material.doubleSided) { flags |= kMeshletStreamInstanceDoubleSided; }
                if (material.alphaMode == "MASK") { flags |= kMeshletStreamInstanceAlphaMasked; }
                else if (material.alphaMode == "BLEND") { flags |= kMeshletStreamInstanceAlphaBlend; isBlend = true; }
            }
            if (slot.visible && !isBlend) {
                flags |= kMeshletStreamInstanceCastShadow;
            }
            if (slot.dynamic) {
                flags |= kMeshletStreamInstanceMoving;
                anyMoving = true;
            }
            uint32_t objectId = 0u;
            if (slot.templateInstanceIndex < runtimeRenderNodeIndices.size()) {
                const uint32_t rni = runtimeRenderNodeIndices[slot.templateInstanceIndex];
                if (rni < renderNodes.size()) {
                    objectId = static_cast<uint32_t>(renderNodes[rni].object);
                }
            }
            records[instances.size() + s] = MeshletStreamInstanceMeta{
                .objectId = objectId,
                .flags = flags,
            };
        }
    }

    const uint32_t nextSlot = instanceMetaValid_
        ? static_cast<uint32_t>((instanceMetaSlot_ + 1u) % instanceMetaBuffers_.size())
        : 0u;
    const uint64_t requiredMetaBytes = std::max<uint64_t>(
        static_cast<uint64_t>(records.size()) * sizeof(MeshletStreamInstanceMeta),
        sizeof(MeshletStreamInstanceMeta));
    if (instanceMetaBuffers_[nextSlot] == nullptr ||
        instanceMetaBuffers_[nextSlot]->desc().size < requiredMetaBytes) {
        if (device_ == nullptr) {
            log = "MeshletStreamRuntime HWRT instance metadata allocation requires a live Device.";
            return makeError(Error::Failure);
        }
        std::unique_ptr<Buffer> nextMetaBuffer;
        const Result<> allocResult = createHostStorageBuffer(
            *device_,
            requiredMetaBytes,
            nextMetaBuffer,
            log,
            "MeshletStreamRuntime HWRT instance meta");
        if (!allocResult) {
            return allocResult;
        }
        if (instanceMetaBuffers_[nextSlot] != nullptr) {
            retiredTlasBuffers_.push_back(std::move(instanceMetaBuffers_[nextSlot]));
        }
        instanceMetaBuffers_[nextSlot] = std::move(nextMetaBuffer);
    }
    Buffer* targetBuffer = instanceMetaBuffers_[nextSlot].get();
    if (targetBuffer == nullptr) {
        log = "MeshletStreamRuntime HWRT instance metadata buffer is null.";
        return makeError(Error::Failure);
    }
    if (!records.empty()) {
        const Result<> uploadResult = updateHostBuffer(
            *targetBuffer,
            records.data(),
            static_cast<uint64_t>(records.size()) * sizeof(MeshletStreamInstanceMeta));
        if (!uploadResult) {
            log = "Failed to upload MeshletStreamRuntime HWRT instance metadata.";
            return uploadResult;
        }
    }

    instanceMetaSlot_ = nextSlot;
    instanceMetaCount_ = static_cast<uint32_t>(records.size());
    instanceMetaSceneIdentity_ = sceneIdentity;
    instanceMetaStructuralRevision_ = structuralRevision;
    instanceMetaContentRevision_ = contentRevision;
    instanceMetaTransformRevision_ = transformRevision;
    instanceMetaVisibilityRevision_ = visibilityRevision;
    instanceMetaRegionRevision_ = regionRevision;
    instanceMetaAssemblyRevision_ = streamAssemblyRevision_;
    instanceMetaAssemblySlotCount_ = assemblySlotCount;
    instanceMetaLastFrameIndex_ = frameIndex;
    instanceMetaValid_ = true;
    instanceMetaHadMoving_ = anyMoving;
    instanceMetaTransformRevisions_ = std::move(nextTransformRevisions);
    return {};
}

MeshletStreamRayTracingView MeshletStreamRuntime::rayTracingStreamView(bool hasGroomInstance) const
{
    MeshletStreamRayTracingView view{};
    view.stream = deferredGpuResources();
    if (instanceMetaValid_ && instanceMetaSlot_ < instanceMetaBuffers_.size()) {
        view.instanceMetaBuffer = instanceMetaBuffers_[instanceMetaSlot_].get();
        view.instanceMetaCount = instanceMetaCount_;
    }
    view.gpuSceneOpaqueClassified = gpuSceneInstanceHandle_.valid();
    view.hasTessellationSidecar = tessellation_ != nullptr;
    view.hasSkinningSidecar = clasSkinning_ != nullptr && streamSkinningView_.valid();
    view.hasVoxelSidecar = streamVoxelView_.valid() ||
        (streamVoxelView_.hasDefinitions() && streamAssemblyView_.valid());
    view.hasGroomInstance = hasGroomInstance;
    return view;
}


} // namespace metallic::render
