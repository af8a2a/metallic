#include "Runtime/Render/Streamer/MeshletStreamRuntimeInternal.h"
#include "Runtime/IO/Utf8Path.h"

namespace metallic::render {

using namespace meshlet_stream_detail;

Result<> MeshletStreamRuntime::uploadInstanceBuffer(
    std::span<const MeshletStreamGPUInstance> gpuInstances,
    CommandBuffer* commandBuffer,
    std::string& log)
{
    if (device_ == nullptr || instanceBuffer_ == nullptr) {
        log = "MeshletStreamRuntime is not ready for an instance buffer upload.";
        return makeError(Error::InvalidArgument);
    }
    const uint64_t byteSize = static_cast<uint64_t>(gpuInstances.size()) * sizeof(MeshletStreamGPUInstance);
    if (byteSize != instanceBuffer_->desc().size) {
        log = "MeshletStreamRuntime instance layout changed.";
        return makeError(Error::InvalidArgument);
    }

    if (commandBuffer != nullptr) {
        std::shared_ptr<Buffer> staging;
        Result<> result = device_->createBuffer(BufferDesc{
                .size = byteSize,
                .structureStride = sizeof(MeshletStreamGPUInstance),
                .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics,
            }).transform([&](auto rhiValue) { staging = std::move(rhiValue); });
        if (!result || staging == nullptr) {
            log = "MeshletStreamRuntime failed to create instance staging buffer: ";
            log += resultToString(result);
            return result ? makeError(Error::Failure) : result;
        }
        void* mapped = staging->map();
        if (mapped == nullptr) {
            log = "MeshletStreamRuntime failed to map instance staging buffer.";
            return makeError(Error::Failure);
        }
        std::memcpy(mapped, gpuInstances.data(), static_cast<size_t>(byteSize));
        staging->flush({0, byteSize});
        staging->unmap();

        BufferBarrierDesc toTransfer{
            .buffer = instanceBuffer_.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {.offset = 0, .size = byteSize},
        };
        if (auto commandResult = commandBuffer->synchronize(BarrierDesc{
                .buffers = {&toTransfer, 1},
            }); !commandResult) {
            return commandResult;
        }
        {
            auto sourceSlice = staging->slice({0, byteSize});
            if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
            auto destinationSlice = instanceBuffer_->slice({0, byteSize});
            if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
            if (auto commandResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) {
                return commandResult;
            }
        }
        BufferBarrierDesc toRead{
            .buffer = instanceBuffer_.get(),
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            .range = {.offset = 0, .size = byteSize},
        };
        if (auto commandResult = commandBuffer->synchronize(BarrierDesc{
                .buffers = {&toRead, 1},
            }); !commandResult) {
            return commandResult;
        }

        if (auto* frame = RenderFrameContext::from(*commandBuffer)) {
            frame->retain(staging);
        } else if (auto retainResult = commandBuffer->retainResource(staging); !retainResult) {
            return retainResult;
        }
        // Revisions describe the CPU mirror as soon as this copy is recorded.
        // If recording is discarded, the next sync must upload the mirror again.
        auto upload = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
        if (auto tracked = commandBuffer->addSubmissionTransaction(upload); !tracked) { return tracked; }
        instanceUpload_ = std::move(upload);
        return {};
    }

    void* mapped = instanceBuffer_->map();
    if (mapped == nullptr) {
        log = "MeshletStreamRuntime failed to map instance buffer.";
        return makeError(Error::Failure);
    }
    std::memcpy(mapped, gpuInstances.data(), static_cast<size_t>(byteSize));
    instanceBuffer_->flush({0, byteSize});
    instanceBuffer_->unmap();
    instanceUpload_.reset();
    return {};
}

Result<> MeshletStreamRuntime::syncRuntimeScene(const scene::Scene& scene, std::string& log)
{
    const std::span<const scene::MeshletStreamInstanceInfo> instances = asset_.instances();
    std::vector<uint32_t> runtimeRenderNodeIndices(instances.size());
    for (size_t index = 0; index < instances.size(); ++index) {
        runtimeRenderNodeIndices[index] = instances[index].renderNodeIndex;
    }
    return syncRuntimeScene(scene, runtimeRenderNodeIndices, log);
}

Result<> MeshletStreamRuntime::syncRuntimeScene(
    const scene::Scene& scene,
    std::span<const uint32_t> runtimeRenderNodeIndices,
    std::string& log,
    CPUProfileScope* profile,
    CommandBuffer* commandBuffer,
    uint64_t mappingRevision)
{
    log.clear();
    if (!ready() || !scene.valid() || instanceBuffer_ == nullptr) {
        log = "MeshletStreamRuntime is not ready for a scene transform update.";
        return makeError(Error::InvalidArgument);
    }
    const std::span<const scene::MeshletStreamInstanceInfo> instances = asset_.instances();
    if (runtimeRenderNodeIndices.size() != instances.size()) {
        log = "MeshletStreamRuntime runtime render-node mapping does not match the stream instances.";
        return makeError(Error::InvalidArgument);
    }
    const bool mappingMatches = runtimeRenderNodeIndices_.size() == runtimeRenderNodeIndices.size() &&
        ((mappingRevision != 0 && runtimeRenderNodeMappingRevision_ == mappingRevision) ||
            std::equal(
                runtimeRenderNodeIndices.begin(),
                runtimeRenderNodeIndices.end(),
                runtimeRenderNodeIndices_.begin()));
    if ((!instanceUpload_ || !instanceUpload_->cancelled()) &&
        !regionVisibilityDirty_ && sceneResourceIdentity_ == scene.resourceIdentity() &&
        sceneTransformRevision_ == scene.transformRevision() &&
        sceneVisibilityRevision_ == scene.visibilityRevision() &&
        mappingMatches) {
        if (mappingRevision != 0) {
            runtimeRenderNodeMappingRevision_ = mappingRevision;
        }
        if (profile) {
            profile->work("cacheHit", 1);
            profile->work("mappingElements", runtimeRenderNodeIndices.size());
            profile->work("transformRecordsWritten", 0);
            profile->work("uploadBytes", 0);
        }
        return {};
    }
    if (profile) {
        profile->work("cacheHit", 0);
        profile->work("mappingElements", runtimeRenderNodeIndices.size());
        profile->work("transformRecordsWritten", instances.size());
        profile->work("uploadBytes", instanceBuffer_->desc().size);
    }

    const std::span<const scene::MeshletStreamPrimitiveInfo> primitives = asset_.primitives();
    if (instances.size() * sizeof(MeshletStreamGPUInstance) != instanceBuffer_->desc().size) {
        log = "MeshletStreamRuntime instance layout changed.";
        return makeError(Error::InvalidArgument);
    }

    std::vector<MeshletStreamGPUInstance> gpuInstances(instances.size());
    scene::Bounds updatedBounds;
    for (size_t index = 0; index < instances.size(); ++index) {
        const scene::MeshletStreamInstanceInfo& instance = instances[index];
        const uint32_t runtimeRenderNodeIndex = runtimeRenderNodeIndices[index];
        if (runtimeRenderNodeIndex >= scene.renderNodes().size() ||
            instance.primitiveIndex >= primitives.size()) {
            log = "MeshletStreamRuntime instance mapping does not match the runtime scene.";
            return makeError(Error::InvalidArgument);
        }
        const scene::RenderNode& renderNode = scene.renderNodes()[runtimeRenderNodeIndex];
        MeshletStreamGPUInstance& gpuInstance = gpuInstances[index];
        gpuInstance = MeshletStreamGPUInstance{};
        gpuInstance.primitiveIndex = instance.primitiveIndex;
        // The cook owns shared geometry; the runtime node owns the binding.
        // Composed scenes rebase material indices independently of the cache.
        gpuInstance.materialIndex = static_cast<uint32_t>(std::max(renderNode.materialIndex, 0));
        const bool assemblyOwned = (instance.visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u;
        gpuInstance.visible = !assemblyOwned && renderNode.visible && (regionCount_ == 0 || publishedRegionInstances_[index] != 0) ? 1u : 0u;
        gpuInstance.gpuSceneInstanceIndex = index < gpuSceneInstanceMapping_.size()
            ? gpuSceneInstanceMapping_[index]
            : kMeshletStreamInvalidClusterIndex;
        for (uint32_t row = 0; row < 4; ++row) {
            gpuInstance.world0[row] = renderNode.worldMatrix.a[0 + row];
            gpuInstance.world1[row] = renderNode.worldMatrix.a[4 + row];
            gpuInstance.world2[row] = renderNode.worldMatrix.a[8 + row];
            gpuInstance.world3[row] = renderNode.worldMatrix.a[12 + row];
        }
        scene::Bounds worldBounds;
        includeTransformedBounds(
            worldBounds,
            primitives[instance.primitiveIndex].bounds,
            renderNode.worldMatrix.a);
        if (worldBounds.valid) {
            updatedBounds.include(worldBounds.min);
            updatedBounds.include(worldBounds.max);
        }
        const float3 center = worldBounds.valid ? worldBounds.center() : drawBounds_.center();
        gpuInstance.boundsCenterRadius[0] = center.x;
        gpuInstance.boundsCenterRadius[1] = center.y;
        gpuInstance.boundsCenterRadius[2] = center.z;
        gpuInstance.boundsCenterRadius[3] = std::max(
            worldBounds.valid ? worldBounds.radius() : drawBounds_.radius(),
            0.001f);
    }

    if (auto uploadResult = uploadInstanceBuffer(gpuInstances, commandBuffer, log); !uploadResult) {
        return uploadResult;
    }
    cpuInstances_ = std::move(gpuInstances);
    rasterInstanceCandidates_.clear();
    for (uint32_t index = 0; index < cpuInstances_.size(); ++index) {
        if (cpuInstances_[index].visible != 0u) {
            rasterInstanceCandidates_.push_back(index);
        }
    }
    if (updatedBounds.valid) {
        drawBounds_ = updatedBounds;
    }
    ++shadingStateRevision_;
    sceneTransformRevision_ = scene.transformRevision();
    sceneVisibilityRevision_ = scene.visibilityRevision();
    regionVisibilityDirty_ = false;
    sceneResourceIdentity_ = scene.resourceIdentity();
    runtimeRenderNodeIndices_.assign(
        runtimeRenderNodeIndices.begin(),
        runtimeRenderNodeIndices.end());
    runtimeRenderNodeMappingRevision_ = mappingRevision;
    ++runtimeRenderNodeRevision_;
    return {};
}

Result<> MeshletStreamRuntime::updateDynamicInstanceTransforms(
    std::span<const DynamicInstanceTransformOverride> overrides,
    CommandBuffer* commandBuffer)
{
    if (overrides.empty() || !ready() || instanceBuffer_ == nullptr) {
        return {};
    }
    const std::span<const scene::MeshletStreamInstanceInfo> instances = asset_.instances();
    const std::span<const scene::MeshletStreamPrimitiveInfo> primitives = asset_.primitives();
    if (instances.size() * sizeof(MeshletStreamGPUInstance) != instanceBuffer_->desc().size ||
        runtimeRenderNodeIndices_.size() != instances.size() ||
        cpuInstances_.size() != instances.size()) {
        return {};
    }

    std::vector<MeshletStreamGPUInstance> updatedInstances = cpuInstances_;
    bool anyUpdated = false;
    bool visibilityChanged = false;

    for (const DynamicInstanceTransformOverride& ov : overrides) {
        for (size_t idx = 0; idx < runtimeRenderNodeIndices_.size(); ++idx) {
            if (runtimeRenderNodeIndices_[idx] != ov.renderNodeIndex) {
                continue;
            }
            const scene::MeshletStreamInstanceInfo& inst = instances[idx];
            if (inst.primitiveIndex >= primitives.size()) {
                continue;
            }
            MeshletStreamGPUInstance& gpuInst = updatedInstances[idx];
            const bool assemblyOwned = (inst.visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u;
            const uint32_t newVis = (!assemblyOwned && ov.visible && (regionCount_ == 0 || publishedRegionInstances_[idx] != 0)) ? 1u : 0u;
            if (gpuInst.visible != newVis) {
                gpuInst.visible = newVis;
                visibilityChanged = true;
            }
            for (uint32_t row = 0; row < 4; ++row) {
                gpuInst.world0[row] = ov.worldMatrix.a[0 + row];
                gpuInst.world1[row] = ov.worldMatrix.a[4 + row];
                gpuInst.world2[row] = ov.worldMatrix.a[8 + row];
                gpuInst.world3[row] = ov.worldMatrix.a[12 + row];
            }
            scene::Bounds worldBounds;
            includeTransformedBounds(
                worldBounds,
                primitives[inst.primitiveIndex].bounds,
                ov.worldMatrix.a);
            if (worldBounds.valid) {
                drawBounds_.include(worldBounds.min);
                drawBounds_.include(worldBounds.max);
            }
            const float3 center = worldBounds.valid ? worldBounds.center() : drawBounds_.center();
            gpuInst.boundsCenterRadius[0] = center.x;
            gpuInst.boundsCenterRadius[1] = center.y;
            gpuInst.boundsCenterRadius[2] = center.z;
            gpuInst.boundsCenterRadius[3] = std::max(
                worldBounds.valid ? worldBounds.radius() : drawBounds_.radius(),
                0.001f);
            anyUpdated = true;
        }
    }

    if (anyUpdated) {
        std::string uploadLog;
        if (auto uploadResult = uploadInstanceBuffer(updatedInstances, commandBuffer, uploadLog); !uploadResult) {
            return uploadResult;
        }
        cpuInstances_ = std::move(updatedInstances);
        if (visibilityChanged) {
            rasterInstanceCandidates_.clear();
            for (size_t idx = 0; idx < instances.size(); ++idx) {
                if (cpuInstances_[idx].visible != 0u) {
                    rasterInstanceCandidates_.push_back(static_cast<uint32_t>(idx));
                }
            }
        }
        ++shadingStateRevision_;
    }
    return {};
}

Result<> MeshletStreamRuntime::bindGPUSceneInstances(Buffer* instances)
{
    if (instances == nullptr) {
        gpuSceneInstanceHandle_ = {};
        boundGpuSceneInstances_ = nullptr;
        boundGpuSceneInstancesAllocation_.reset();
        return {};
    }
    const auto allocation = instances->retainAllocation();
    if (gpuSceneInstanceHandle_.valid() &&
        boundGpuSceneInstances_ == instances &&
        boundGpuSceneInstancesAllocation_.lock() == allocation) {
        return {};
    }
    return registry_->storageBuffer(*instances).transform([&](auto handle) {
        gpuSceneInstanceHandle_ = std::move(handle);
        boundGpuSceneInstances_ = instances;
        boundGpuSceneInstancesAllocation_ = allocation;
    });
}

Result<> MeshletStreamRuntime::syncGPUSceneInstanceMapping(
    std::span<const uint32_t> mapping,
    CPUProfileScope* profile,
    CommandBuffer* commandBuffer,
    uint64_t mappingRevision)
{
    if (!ready() || instanceBuffer_ == nullptr || mapping.size() != asset_.instances().size() ||
        cpuInstances_.size() != mapping.size()) {
        return makeError(Error::InvalidArgument);
    }
    const bool mappingMatches = gpuSceneInstanceMapping_.size() == mapping.size() &&
        ((mappingRevision != 0 && gpuSceneMappingRevision_ == mappingRevision) ||
            std::equal(mapping.begin(), mapping.end(), gpuSceneInstanceMapping_.begin()));
    if ((!instanceUpload_ || !instanceUpload_->cancelled()) && mappingMatches) {
        if (mappingRevision != 0) {
            gpuSceneMappingRevision_ = mappingRevision;
        }
        if (profile) {
            profile->work("cacheHit", 1);
            profile->work("mappingElements", mapping.size());
            profile->work("mappingRecordsWritten", 0);
            profile->work("uploadBytes", 0);
        }
        return {};
    }
    if (profile) {
        profile->work("cacheHit", 0);
        profile->work("mappingElements", mapping.size());
        profile->work("mappingRecordsWritten", mapping.size());
        profile->work("uploadBytes", instanceBuffer_->desc().size);
    }

    std::vector<MeshletStreamGPUInstance> updatedInstances = cpuInstances_;
    for (size_t index = 0; index < mapping.size(); ++index) {
        updatedInstances[index].gpuSceneInstanceIndex = mapping[index];
    }
    std::string uploadLog;
    if (auto uploadResult = uploadInstanceBuffer(updatedInstances, commandBuffer, uploadLog); !uploadResult) {
        return uploadResult;
    }
    cpuInstances_ = std::move(updatedInstances);
    gpuSceneInstanceMapping_.assign(mapping.begin(), mapping.end());
    gpuSceneMappingRevision_ = mappingRevision;
    return {};
}

Result<> MeshletStreamRuntime::cmdDrawMeshTasks(CommandBuffer& commandBuffer, bool tessellation) const
{
    if (!ready() || drawTaskCount() == 0) { return {}; }
    auto result = prepareImmutableMetadataRead(commandBuffer);
    return result ? (*drawIndirectBuffer_).slice({tessellation ? sizeof(MeshletStreamGPUDrawIndirect) : 0u, 12}).and_then([&](const auto& bufferSlice) { return commandBuffer.drawMeshTasksIndirect(bufferSlice); })
                  : result;
}

uint32_t MeshletStreamRuntime::computeMaxActiveGroups(uint32_t capacity) const
{
    if (capacity == 0) {
        return 0;
    }
    uint64_t total = 0;
    const std::span<const scene::MeshletStreamPrimitiveInfo> primitives = asset_.primitives();
    for (const scene::MeshletStreamInstanceInfo& instance : asset_.instances()) {
        if (instance.primitiveIndex >= primitives.size()) {
            continue;
        }
        const scene::MeshletStreamPrimitiveInfo& primitive = primitives[instance.primitiveIndex];
        total += primitive.groupCount;
        if (total >= capacity) {
            return capacity;
        }
    }
    if (total == 0) {
        return 0;
    }
    // Reserve active-group headroom for GPU-expanded Nanite Assembly shared-part
    // instances without exceeding the configured capacity or visibility ID budget.
    constexpr uint64_t kAssemblyActiveGroupHeadroom = 8192ull;
    const uint32_t maxClustersPerGroup = std::max(asset_.maxPageClusters(), 1u);
    const uint64_t maxIdGroups = kVisibilityMaxRecordCount / maxClustersPerGroup;
    const uint64_t maxSafeCapacity = std::min<uint64_t>(capacity, maxIdGroups);
    if (total >= maxSafeCapacity) {
        return static_cast<uint32_t>(std::min<uint64_t>(total, capacity));
    }
    return static_cast<uint32_t>(std::min<uint64_t>(maxSafeCapacity, total + kAssemblyActiveGroupHeadroom));
}

uint32_t MeshletStreamRuntime::computeMaxPrimitiveGroups() const
{
    uint32_t maxGroups = 0;
    for (const scene::MeshletStreamPrimitiveInfo& primitive : asset_.primitives()) {
        maxGroups = std::max(maxGroups, primitive.groupCount);
    }
    return maxGroups;
}


void MeshletStreamRuntime::consumeShadowPageRequests(CPUProfileRecorder* profiler)
{
    if (shadowRequestReadbacks_.empty()) { return; }
    CPUProfileScope profile(profiler, "Shadow page feedback");
    std::vector<uint32_t> pages;
    for (auto& readback : shadowRequestReadbacks_) {
        if (!readback.submission || readback.submission->cancelled() || !readback.submission->resolved() ||
            !readback.completion.isSubmitted() || !readback.completion.isComplete()) { continue; }
        readback.buffer->invalidate();
        const auto* flags = static_cast<const uint32_t*>(readback.buffer->map());
        if (!flags) {
            spdlog::error("MeshletStreamRuntime could not map completed shadow page feedback");
            continue;
        }
        for (uint32_t page = 0; page < asset_.pageCount(); ++page) {
            if (flags[page] != 0) { pages.push_back(page); }
        }
        readback.buffer->unmap();
        readback.submission.reset();
        readback.completion = {};
    }
    // Consume every completed pass, including equal frame indices. Touch the
    // union of selected pages before any missing-page admission can evict them.
    std::ranges::sort(pages);
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    if (!pages.empty()) { (void)requestShadowPages(pages); }
}

void MeshletStreamRuntime::consumeGpuRequestReadback(CPUProfileRecorder* profiler, bool allowLegacyReadback, bool consumeResidency)
{
    RequestReadback* latest = nullptr;
    for (auto& candidate : requestReadbacks_) {
        if (candidate.submission && candidate.submission->resolved() && !candidate.submission->cancelled() &&
            candidate.completion.isSubmitted() && candidate.completion.isComplete() && candidate.frame > consumedRequestFrame_ &&
            (!latest || candidate.frame > latest->frame)) { latest = &candidate; }
    }
    Buffer* readback = latest ? latest->buffer.get() :
        (allowLegacyReadback && requestReadbackValid_ && !requestReadbacks_.empty()
            ? requestReadbacks_.front().buffer.get() : nullptr);
    if (!readback) { return; }
    CPUProfileScope profile(profiler, "Map feedback");
    readback->invalidate();
    const void* mapped = readback->map();
    if (mapped == nullptr) {
        requestReadbackValid_ = false;
        return;
    }

    if (latest) { consumedRequestFrame_ = latest->frame; }

    const auto* header = static_cast<const StreamRequestBufferHeader*>(mapped);
    if (distributedPageDemand_ || lodTransitionTelemetry_) {
        std::memcpy(recentDemandStats_.data(), static_cast<const uint8_t*>(mapped) +
            readback->desc().size - sizeof(recentDemandStats_) - sizeof(MeshletStreamGPUBLASHeader), sizeof(recentDemandStats_));
        recentDemandGroupTests_ = recentDemandStats_[18];
    }
    if (clusterRtxEnabled_) {
        std::memcpy(&recentBlasHeader_, static_cast<const uint8_t*>(mapped) +
            readback->desc().size - sizeof(MeshletStreamGPUBLASHeader), sizeof(recentBlasHeader_));
        if (gpuBlasAllocator_) {
            std::memcpy(recentBlasAllocatorState_.data(), static_cast<const uint8_t*>(mapped) +
                readback->desc().size - sizeof(recentDemandStats_) - sizeof(MeshletStreamGPUBLASHeader) -
                sizeof(recentBlasAllocatorState_), sizeof(recentBlasAllocatorState_));
        }
        // Telemetry only: replaying this delayed feedback into shadingRevision()
        // would clear PT/SHaRC a second time after the same-frame GPU invalidation.
    }
    recentGpuRequestCount_ = header->loadCounter;
    recentPrefetchGpuLimit_ = header->prefetchRequestLimit;
    recentPrefetchGpuRequests_ = header->prefetchRequestCounter;
    recentPrefetchGpuDropped_ = header->prefetchDroppedCounter;
    const uint32_t loadCapacity = std::min(header->maxLoadRequests, maxGpuPageRequests_);
    const uint32_t unloadCapacity = std::min(header->maxUnloadRequests, maxGpuPageUnloadRequests_);
    const uint32_t loadCount = std::min(header->loadCounter, loadCapacity);
    const uint32_t unloadCount = std::min(header->unloadCounter, unloadCapacity);
    lastConsumedFeedbackFrame_ = header->frameIndex;
    lastConsumedLoadCounter_ = header->loadCounter;
    lastConsumedLoadOverflowCounter_ = header->loadOverflowCounter;
    lastConsumedUnloadComplete_ = header->unloadOverflowCounter == 0 &&
        header->invalidPageCounter == 0 &&
        header->unloadCounter <= unloadCount;
    // This header is already consumed for residency even when debug capture is off.
    debugRequestSourceFrame_ = header->frameIndex;
    debugRequestSourceKnown_ = true;
    const auto* pageIds = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(mapped) + sizeof(StreamRequestBufferHeader));
    const uint32_t* loadPageIds = pageIds;
    const uint32_t* unloadPageIds = pageIds + maxGpuPageRequests_;
    std::span<const float> loadPriorities;
    const uint32_t expectedOffset = kStreamRequestHeaderWordCount + maxGpuPageRequests_ + maxGpuPageUnloadRequests_;
    if (screenSpacePagePriority_ && header->loadPriorityOffset == expectedOffset) {
        loadPriorities = {reinterpret_cast<const float*>(mapped) + expectedOffset, loadCount};
    }
    profile.next("Consume requests");
    // Empty feedback is meaningful: every enumerated resident page was used.
    if (consumeResidency) {
        (void)residency_.consumeGpuRequests(StreamGPURequestBatch{
            .loadPageIds = std::span<const uint32_t>(loadPageIds, loadCount),
            .unloadPageIds = std::span<const uint32_t>(unloadPageIds, unloadCount),
            .loadRequestCounter = header->loadCounter,
            .unloadRequestCounter = header->unloadCounter,
            .loadOverflowCounter = header->loadOverflowCounter,
            .unloadOverflowCounter = header->unloadOverflowCounter,
            .invalidPageCounter = header->invalidPageCounter,
            .frameIndex = header->frameIndex,
            .residentDemandFeedback = true,
            .loadPriorities = loadPriorities,
            .taggedPrefetchRequests = prefetchPages_ && header->prefetchRequestLimit != 0,
        }, profiler);
    }

    profile.next("Unmap feedback");
    readback->unmap();
    requestReadbackValid_ = false;
}

void MeshletStreamRuntime::appendReplayBindings(std::vector<profiling::WorkControlReplayBinding>& bindings) const
{
    bindings.insert(bindings.end(), {
        {"pages", pageBuffer_.get(), pageHandle_.shaderIndex()},
        {"groups", activeGroupBuffer_.get(), activeGroupHandle_.shaderIndex()},
        {"header", activeHeaderBuffer_.get(), activeHeaderHandle_.shaderIndex()},
        {"pageTable", pageTableBuffer_.get(), pageTableHandle_.shaderIndex()},
        {"params", paramsBuffer_.get(), paramsHandle_.shaderIndex()},
        {"rasterBindings", rasterBindingsBuffer_.get(), rasterBindingsHandle_.shaderIndex()},
        {"fallbackViewConstants", fallbackViewConstantsBuffer_.get(), fallbackViewConstantsHandle_.shaderIndex()},
        {"instanceCandidates", rasterInstanceCandidatesBuffer_.get(), rasterInstanceCandidatesHandle_.shaderIndex()},
        {"requests", requestBuffer_.get(), UINT32_MAX},
        {"visibleRecords", visibleClusterBuffer_.get(), UINT32_MAX},
        {"lodState", lodStateBuffer_.get(), UINT32_MAX},
    });
}

void MeshletStreamRuntime::appendDebugBindings(std::vector<DebugResourceBinding>& bindings, const std::string& prefix) const
{
    if (!ready()) { return; }
    const auto add = [&](std::string name, Buffer* buffer, ResourceState state, std::string layout,
                         uint64_t offset = 0, uint64_t size = 0) {
        if (!buffer) { return; }
        bindings.push_back({.id = prefix + name, .buffer = buffer, .state = state, .offset = offset, .size = size,
            .layout = std::move(layout), .allocation = debugGeneration_,
            .metadata = {{"streamFrame", frameIndex_}, {"streamGeneration", debugGeneration_},
                {"scenePrimitiveCount", asset_.primitiveCount()}, {"sceneInstanceCount", asset_.instanceCount()},
                {"rtInstanceStateWordOffset", uint64_t(asset_.groupCount()) * 3u +
                    uint64_t(asset_.lodLevelCount()) * 4u + uint64_t(asset_.primitiveCount()) * 12u},
                {"blasStorageAddress", blasStorageBuffer_ ? blasStorageBuffer_->deviceAddress() : uint64_t{0}},
                {"validity", "Only header-defined live ranges contain records"}}});
    };
    // Counts and optional diagnostic sizes support transfer readback without
    // rebuilding the current producer for general debug capture.
    if (tessellation_) {
        add("tessellationCounts", tessellation_->statisticsBuffer(), ResourceState::General, "u32");
        bindings.back().metadata["templatePoolGeneration"] = tessellation_->templatePoolGeneration();
        bindings.back().metadata["generatedBaseClusterId"] = uint64_t(asset_.pageCount()) * METALLIC_STREAM_CLAS_CLUSTER_STRIDE;
        add("tessellationSizes", tessellation_->buildSizesBuffer(), ResourceState::General, "u32");
        add("tessellationBounds", tessellation_->templateBoundsBuffer(), ResourceState::General, "f32",
            tessellation_->templateBoundsOffset(), 24);
        if (tessellation_->buildSizesBuffer()) {
            add("tessellationLeaves", tessellation_->metadataBuffer(), ResourceState::General, "StreamCLASTessellationLeaf");
            add("tessellationVertices", tessellation_->vertexBuffer(), ResourceState::General, "StreamCLASTessellationVertex");
            add("tessellationInstanceData", instanceBuffer_.get(), ResourceState::ShaderRead, "MeshletStreamGPUInstance");
            add("tessellationTLASInstances", tlasInstanceBuffer_.get(), tlasInstanceBufferState_, "RayTracingGPUInstance");
        }
    }
    if (!debugReadbackEnabled_) { return; }
    add("requestHeader", requestBuffer_.get(), requestBufferState_, "StreamRequestBufferHeader", 0, sizeof(StreamRequestBufferHeader));
    add("loadRequests", requestBuffer_.get(), requestBufferState_, "u32", sizeof(StreamRequestBufferHeader), uint64_t(maxGpuPageRequests_) * 4);
    add("unloadRequests", requestBuffer_.get(), requestBufferState_, "u32", sizeof(StreamRequestBufferHeader) + uint64_t(maxGpuPageRequests_) * 4, uint64_t(maxGpuPageUnloadRequests_) * 4);
    if (screenSpacePagePriority_) {
        add("loadPriorities", requestBuffer_.get(), requestBufferState_, "f32",
            sizeof(StreamRequestBufferHeader) + (uint64_t(maxGpuPageRequests_) + maxGpuPageUnloadRequests_) * 4,
            uint64_t(maxGpuPageRequests_) * 4);
    }
    add("pageTable", pageTableBuffer_.get(), pageTableState_, "StreamPageTableEntry");
    add("instances", instanceBuffer_.get(), ResourceState::ShaderRead, "MeshletStreamGPUInstance");
    if (clasPool_) { add("clasPageTable", clasPool_->pageTableBuffer(), ResourceState::General, "MeshletStreamCLASPageEntry"); }
    add("fallbackBlasAddresses", fallbackBlasAddressBuffer_.get(), ResourceState::ShaderRead, "u64");
    add("activeHeader", activeHeaderBuffer_.get(), activeHeaderBufferState_, "MeshletStreamGPUActiveHeader");
    add("blasHeader", blasHeaderBuffer_.get(), blasHeaderBufferState_, "MeshletStreamGPUBLASHeader", 0,
        sizeof(MeshletStreamGPUBLASHeader));
    if (tessellation_ && !tessellation_->buildSizesBuffer()) {
        add("tessellationLeaves", tessellation_->metadataBuffer(), ResourceState::General, "StreamCLASTessellationLeaf");
        add("tessellationVertices", tessellation_->vertexBuffer(), ResourceState::General, "StreamCLASTessellationVertex");
    }
    add("activeGroups", activeGroupBuffer_.get(), activeGroupBufferState_, "MeshletStreamGPUActiveGroup");
    add("instanceBlas", instanceBlasBuffer_.get(), instanceBlasBufferState_, "MeshletStreamGPUInstanceBLAS");
    add("tlasInstances", tlasInstanceBuffer_.get(), tlasInstanceBufferState_, "RayTracingGPUInstance");
    add("rtRepresentations", rtRepresentationBuffer_.get(), rtRepresentationBufferState_, "MeshletStreamGPUInstanceBLAS");
    add("rtRepresentationGroups", rtRepresentationGroupBuffer_.get(), rtRepresentationGroupBufferState_, "MeshletStreamGPURTRepresentationGroup");
    add("rtRepresentationHeader", rtRepresentationHeaderBuffer_.get(), rtRepresentationHeaderBufferState_, "MeshletStreamGPUActiveHeader");
    add("rtRepresentationState", rtRepresentationStateBuffer_.get(), rtRepresentationStateBufferState_, "u32");
    add("rtRepresentationCache", rtRepresentationCacheBuffer_.get(), rtRepresentationCacheBufferState_, "u32");
    add("rtRepresentationMetadata", rtRepresentationMetadataBuffer_.get(), ResourceState::ShaderRead, "MeshletStreamGPURTRepresentationLODMetadata");
    add("lodState", lodStateBuffer_.get(), lodStateBufferState_, "u32");
    if (distributedPageDemand_ || lodTransitionTelemetry_) {
        add("demandStats", demandBuffer_.get(), demandBufferState_, "u32", 0, kMeshletStreamDemandStatsWords * sizeof(uint32_t));
        bindings.back().metadata["distributedDemandActive"] = currentFrameDistributedDemand_;
        bindings.back().metadata["demandShaderIdentity"] = {
            {"module", kMeshletStreamShaderModuleName}, {"entryPoint", kMeshletStreamDemandEntryPoint},
            {"spirvHash", activeBuildPass_->demandShaderHash()}, {"workgroupSize", 64u},
            {"subgroupSize", activeBuildPass_->subgroupSize()}};
    }
    add("visibleClusters", visibleClusterBuffer_.get(), visibleClusterBufferState_, "CompactStreamVisibleRecord");
}

SceneStreamingProfile MeshletStreamRuntime::profilingStats() const
{
    const auto stats = residency_.stats(false);
    SceneStreamingProfile result;
    result.assetPath = io::pathUtf8(asset_.path());
    if (tessellation_) { result.tessellationIdentity = tessellation_->diagnosticIdentity(); }
    result.generation = debugGeneration_;
    result.frameIndex = frameIndex_;
    result.blasDiagnosticResetEpoch = diagnosticBlasResetEpoch_;
    if (fallbackBuild_) {
        for (const auto& allocation : fallbackBuild_->allocations) {
            if (allocation.lifetime.expired()) { result.fallbackBuildReleasedBytes += allocation.bytes; }
            else { result.fallbackBuildWorkspaceBytes += allocation.bytes; }
        }
    }
    result.feedbackFrame = debugRequestSourceKnown_ ? debugRequestSourceFrame_ : UINT64_MAX;
    result.nodeDemandC1 = clusterRtxEnabled_;
    result.nodeDemandC2 = (previousFrameParams_.rtLodFlags & 3u) == 3u;
    result.rtDemandMode = clusterRtxEnabled_ ? 1u : 0u;
    result.frontierWave32 = currentFrameFrontierWave32_;
    result.originalTopologyHash = originalTopologyHash_;
    result.primitiveMetadataHash = primitiveMetadataHash_;
    result.demandTaskCount = demandTaskCount_;
    result.terminalOnlyMask = (previousFrameParams_.flags & kMeshletStreamParamSplitFrontier) != 0u;
    result.terminalMaskDiagnostics =
        (previousFrameParams_.flags & kMeshletStreamParamEnableTerminalMaskDiagnostics) != 0u;
    if (activeBuildPass_ && activeBuildPass_->ready()) {
        result.maskShaderHash = activeBuildPass_->frontierShaderHash(false);
        result.frontierShaderHash = activeBuildPass_->frontierShaderHash(currentFrameFrontierWave32_);
        result.frontierSubgroupSize = activeBuildPass_->subgroupSize();
    }
    result.rtLodHistoryBytes = rtLodHistoryBytes_;
    result.deviceImmutableMetadata = deviceImmutableMetadata_;
    result.immutableMetadataReady = immutableMetadataReady();
    result.immutableGroupBytes = groupBuffer_ ? groupBuffer_->desc().size : 0;
    result.immutableTopologyBytes = lodTopologyBuffer_ ? lodTopologyBuffer_->desc().size : 0;
    result.immutableMetadataBytes = result.immutableGroupBytes + result.immutableTopologyBytes;
    result.immutableMetadataAllocatedBytes = (groupBuffer_ ? groupBuffer_->memoryInfo().sizeBytes : 0) +
        (lodTopologyBuffer_ ? lodTopologyBuffer_->memoryInfo().sizeBytes : 0);
    if (immutableMetadataUpload_) {
        result.immutableMetadataSubmittedBytes = immutableMetadataUpload_->submittedBytes;
        result.immutableMetadataStagingBytes = immutableMetadataUpload_->staging ?
            immutableMetadataUpload_->staging->desc().size : 0;
        result.immutableMetadataUploadBatches = immutableMetadataUpload_->uploadBatches;
    }
    result.lodTransitionTelemetryEnabled = lodTransitionTelemetry_;
    result.lodTransitionHistoryBytes = lodTransitionHistoryBytes_;
    result.lodDemandedGroups = recentDemandStats_[19];
    result.lodOwnPageBlockedGroups = recentDemandStats_[20];
    result.lodDependencyBlockedGroups = recentDemandStats_[21];
    result.lodCatchupActivatedGroups = recentDemandStats_[22];
    result.lodCatchupSelectedGroups = recentDemandStats_[23];
    result.lodCatchupSelectedClusters = recentDemandStats_[24];
    result.lodThresholdSelectedGroups = recentDemandStats_[25];
    result.lodThresholdSelectedClusters = recentDemandStats_[26];
    result.lodUnclassifiedSelectedGroups = recentDemandStats_[27];
    result.lodUnclassifiedSelectedClusters = recentDemandStats_[28];
    result.predictivePrefetchEnabled = predictivePrefetch_;
    result.prefetchEnabled = prefetchPages_;
    result.prefetchMemoryWatermarkBlocked = !residency_.canPrefetchPage(minPrefetchPageBytes_);
    result.prefetchQueueBlocked = residency_.availablePrefetchRequests() == 0;
    result.prefetchForecastActive = currentFramePrefetch_ && predictivePrefetch_ && prefetchForecast_.active;
    result.prefetchMeasuredLatency = prefetchForecast_.measuredLatency;
    result.prefetchHorizonMilliseconds = prefetchForecast_.horizonSeconds * 1000.0;
    result.prefetchTranslationDistance = prefetchForecast_.translationDistance;
    result.prefetchRotationDegrees = prefetchForecast_.rotationDegrees;
    const auto demandLatency = residency_.recentDemandLatency();
    result.prefetchLatencySamples = demandLatency.count;
    result.prefetchDemandLatencyP95Milliseconds = demandLatency.p95;
    const auto cumulativeDemandLatency = residency_.demandLatencySummary();
    result.demandLatency = StreamDemandLatencyProfile{
        .enabled = cumulativeDemandLatency.enabled,
        .count = cumulativeDemandLatency.demandToDrawable.count,
        .p50Milliseconds = cumulativeDemandLatency.demandToDrawable.p50,
        .p95Milliseconds = cumulativeDemandLatency.demandToDrawable.p95,
        .p99Milliseconds = cumulativeDemandLatency.demandToDrawable.p99,
        .maxMilliseconds = cumulativeDemandLatency.demandToDrawable.maximum,
        .meanMilliseconds = cumulativeDemandLatency.demandToDrawable.mean,
        .pendingDemand = cumulativeDemandLatency.pendingDemand,
        .pendingPrefetch = cumulativeDemandLatency.pendingPrefetch,
        .abandonedDemand = cumulativeDemandLatency.abandonedDemand,
        .abandonedPrefetch = cumulativeDemandLatency.abandonedPrefetch,
    };
    result.totalPrefetchAdmitted = stats.totalPrefetchAdmitted;
    result.totalPrefetchUsed = stats.totalPrefetchUsed;
    result.totalPrefetchDeferred = stats.totalPrefetchDeferred;
    result.prefetchGpuLimit = recentPrefetchGpuLimit_;
    result.prefetchGpuRequests = recentPrefetchGpuRequests_;
    result.prefetchGpuDropped = recentPrefetchGpuDropped_;
    result.adaptivePageRetentionEnabled = adaptivePageRetention_;
    result.geometryReclaimReserveBytes = geometryReclaimReserveBytes_;
    result.geometryDemandReserveBytes = geometryDemandReserveBytes_;
    result.coldResidentBytes = stats.frameColdResidentBytes;
    result.pendingFreeBytes = stats.framePendingFreeBytes;
    result.evictedGeometryBytes = stats.frameEvictedGeometryBytes;
    result.evictedPrefetchPages = stats.frameEvictedPrefetchPages;
    result.blasFeedbackAvailable = clusterRtxEnabled_ && debugRequestSourceKnown_;
    result.blasFeedbackFrame = recentBlasHeader_.frameIndex;
    result.blasBuildCount = recentBlasHeader_.blasBuildCount;
    result.blasClusterReferences = recentBlasHeader_.clusterReferenceCount;
    result.blasOverflowCount = recentBlasHeader_.overflowCount;
    result.blasRequestedClusterReferences = recentBlasHeader_.requestedClusterReferences;
    result.blasRequestedInstances = recentBlasHeader_.requestedInstances;
    result.blasReferenceBudgetRejected = recentBlasHeader_.referenceBudgetRejected;
    result.blasBuildBudgetRejected = recentBlasHeader_.buildBudgetRejected;
    result.blasOversizedInstances = recentBlasHeader_.oversizedInstances;
    result.blasMissingClasInstances = recentBlasHeader_.missingClasInstances;
    result.blasInvalidGroups = recentBlasHeader_.invalidGroups;
    result.blasLiveClusterReferences = recentBlasHeader_.liveClusterReferences;
    result.blasAdmittedInstances = recentBlasHeader_.admittedInstances;
    result.blasInstanceReuseEnabled = blasRepresentationsEnabled_;
    result.blasDirtyInstances = recentBlasHeader_.dirtyInstances;
    result.blasReusedInstances = recentBlasHeader_.reusedInstances;
    result.blasStorageRejected = recentBlasHeader_.storageRejected;
    result.blasArenaUsedBytes = recentBlasHeader_.arenaUsedBytes;
    result.blasArenaRepack = recentBlasHeader_.arenaRepack;
    if (gpuBlasAllocator_) {
        result.blasGPUAllocatorEnabled = true;
        result.blasPriorityEnabled = true;
        result.blasPriorityCacheEnabled = true;
        result.blasMergedSharingEnabled = true;
        result.blasFallbackPolicy = 0u;
        result.blasMixedTileFastPathEnabled = true;
        result.blasPrioritySortReused = recentBlasAllocatorState_[kBLASAllocatorSortReusedWord];
        result.blasPriorityAdmissionReused = recentBlasAllocatorState_[kBLASAllocatorAdmissionReusedWord];
        result.blasRequestedVisibleConsumers = recentBlasAllocatorState_[kBLASAllocatorRequestedVisibleWord];
        result.blasRequestedOffscreenConsumers = recentBlasAllocatorState_[kBLASAllocatorRequestedOffscreenWord];
        result.blasRejectedVisibleConsumers = recentBlasAllocatorState_[kBLASAllocatorRejectedVisibleWord];
        result.blasRejectedOffscreenConsumers = recentBlasAllocatorState_[kBLASAllocatorRejectedOffscreenWord];
        const auto errorPixels = [](uint32_t key) { return key == 0u ? 0.0f : std::bit_cast<float>(key - 1u); };
        result.blasRejectedMaxErrorPixels = errorPixels(recentBlasAllocatorState_[kBLASAllocatorRejectedMaxErrorWord]);
        result.blasRejectedVisibleMaxErrorPixels = errorPixels(recentBlasAllocatorState_[kBLASAllocatorRejectedVisibleMaxErrorWord]);
        result.blasAdmittedOffscreenConsumers = recentBlasAllocatorState_[kBLASAllocatorAdmittedOffscreenWord];
        result.blasPriorityEvictedOwners = recentBlasAllocatorState_[kBLASAllocatorPriorityEvictedWord];
        result.blasCompactionTargetBytes = recentBlasAllocatorState_[kBLASAllocatorCompactionTargetWord];
        result.blasWaitingBuildCount = recentBlasAllocatorState_[kBLASAllocatorWaitingCountWord];
        result.blasPostBuildBudgetRejected = recentBlasAllocatorState_[kBLASAllocatorPostBuildBudgetRejectedWord];
        result.blasPhysicalAllocationFailed = recentBlasAllocatorState_[kBLASAllocatorPhysicalAllocationFailedWord];
        result.blasWaitingClaimBytes = recentBlasAllocatorState_[kBLASAllocatorWaitingClaimBytesWord];
        result.blasMaxWaitingBytes = recentBlasAllocatorState_[kBLASAllocatorMaxWaitingBytesWord];
        result.blasUnknownBuildCount = recentBlasAllocatorState_[kBLASAllocatorUnknownBuildCountWord];
        result.blasProjectedRetryDeferredCount = recentBlasAllocatorState_[kBLASAllocatorProjectedRetryDeferredCountWord];
        result.blasProjectedDirtyClaimBytes = recentBlasAllocatorState_[kBLASAllocatorProjectedDirtyClaimBytesWord];
        result.blasEncodedBytes = recentBlasAllocatorState_[kBLASAllocatorEncodedBytesWord];
        result.blasAllocatedBytes = recentBlasAllocatorState_[kBLASAllocatorAllocatedBytesWord];
        result.blasFreeBytes = recentBlasAllocatorState_[kBLASAllocatorFreeBytesWord];
        result.blasLargestFreeBytes = recentBlasAllocatorState_[kBLASAllocatorLargestFreeWord];
        result.blasRelocatedCount = recentBlasAllocatorState_[kBLASAllocatorRelocatedCountWord];
        result.blasRelocatedBytes = recentBlasAllocatorState_[kBLASAllocatorRelocatedBytesWord];
        result.blasSuppressedBuilds = recentBlasAllocatorState_[kBLASAllocatorSuppressedBuildsWord];
        result.blasFailedAllocations = recentBlasAllocatorState_[kBLASAllocatorFailedAllocationsWord];
        result.blasPersistentBytes = blasStorageBuffer_->desc().size;
        result.blasStagingBytes = gpuBlasAllocator_->staging ? gpuBlasAllocator_->staging->desc().size : 0;
        result.blasMoveScratchBytes = gpuBlasAllocator_->scratch ? gpuBlasAllocator_->scratch->desc().size : 0;
        result.blasRelocationStagingBytes = gpuBlasAllocator_->relocationStaging ? gpuBlasAllocator_->relocationStaging->desc().size : 0;
    }
    result.blasPublicationInvalidated = recentBlasHeader_.publicationInvalidated;
    result.blasRepresentationsEnabled = blasRepresentationsEnabled_;
    result.blasRepresentationCount = recentBlasHeader_.representationCount;
    result.blasSharingInstances = recentBlasHeader_.sharingInstanceCount;
    result.blasMergedInstances = recentBlasHeader_.mergedInstanceCount;
    result.blasCachedInstances = recentBlasHeader_.cachedInstanceCount;
    result.blasRepresentationGroupCount = recentBlasHeader_.representationGroupCount;
    result.blasRepresentationGroupOverflow = recentBlasHeader_.representationGroupOverflow;
    result.blasCacheDependencyInvalidations = recentBlasHeader_.cacheDependencyInvalidations;
    result.blasSemanticChangeCount = recentBlasHeader_.semanticChangeCount;


    result.geometryUsedBytes = stats.usedResidentBytes;
    result.geometryBudgetBytes = stats.maxResidentBytes;
    result.totalPages = stats.pageCount;
    if (regionCount_ != 0) {
        result.wantedRegions = wantedRegions_;
        result.publishedRegions = publishedRegions_;
        result.pinnedTerminalPages = pinnedRegionPages_;
        result.regionPublicationRevision = regionPublicationRevision_;
        for (const uint32_t page : pinnedRegionPages_) {
            result.pinnedTerminalBytes += residency_.allocationBytesForPage(page);
        }
        for (const uint32_t page : allRegionTerminalPages_) {
            const auto bytes = residency_.allocationBytesForPage(page);
            if (bytes == 0) { continue; }
            result.committedTerminalPages.push_back(page);
            result.committedTerminalBytes += bytes;
        }
    }
    result.maxResidentPages = stats.maxResidentPages;
    result.activePages = stats.activePageCount;
    result.residentPages = stats.residentPageCount;
    result.pendingPages = stats.pendingPageCount;
    result.gpuLoadRequests = recentGpuRequestCount_;
    result.geometryPendingTasks = uint64_t(stats.queuedRequestTaskCount) + stats.queuedStorageTaskCount +
        stats.queuedUnloadTaskCount + stats.queuedUpdateTaskCount;
    result.geometryPendingPatches = stats.pendingPatchCount;
    result.geometryPublicationRevision = pageTableMutationSerial_;
    result.clasPublicationRevision = clasPool_ ? clasPool_->publicationRevision() : 0;
    result.ioQueued = stats.pendingPageLoadCount;
    result.ioActive = stats.activePageLoadCount;
    result.uploadQueued = stats.queuedUploadCount;
    result.requests = stats.frameGpuRequestCount;
    result.uploads = stats.frameCompletedUploadCount;
    result.evictions = stats.frameEvictedPageCount;
    result.requestOverflows = stats.frameGpuRequestOverflowCount;
    result.allocationFailures = stats.frameAllocationFailureCount;
    result.allocationBudgetDeferrals = stats.frameAllocationBudgetDeferralCount;
    result.allocationPageLimit = stats.frameAllocationPageLimitCount;
    result.allocationByteLimit = stats.frameAllocationByteLimitCount;
    result.allocationFragmentation = stats.frameAllocationFragmentationCount;
    result.prefetchMemoryDeferrals = stats.framePrefetchMemoryDeferrals;
    result.prefetchQueueDeferrals = stats.framePrefetchQueueDeferrals;
    result.demandQueueDeferrals = stats.frameAdmissionDeferredCount;
    result.allocationEvictionSchedulingFailures = stats.frameAllocationEvictionSchedulingFailureCount;
    result.allocationStorageFailures = stats.frameAllocationStorageFailureCount;
    result.allocationAddressRangeOverflows = stats.frameAllocationAddressRangeOverflowCount;
    result.uploadBytes = stats.frameUploadBytes;
    result.totalUploadBytes = stats.totalUploadBytes;
    result.storedUploadBytes = stats.frameStoredUploadBytes;
    result.totalStoredUploadBytes = stats.totalStoredUploadBytes;
    result.gpuDecompressedPages = stats.frameGpuDecompressedPages;
    result.totalGpuDecompressedPages = stats.totalGpuDecompressedPages;
    result.loadFailures = stats.totalPageLoadFailureCount;
    result.throughput = residency_.throughputSnapshot();
    result.cpuWork = stats.cpuWork;
    result.clasEnabled = clasPool_ && clasPool_->ready();
    if (result.clasEnabled) {
        const auto clas = clasPool_->stats();
        result.clasUsedBytes = clas.usedStorageBytes;
        result.clasCapacityBytes = clas.storageBudgetBytes;
        result.clasAllocatedBytes = clas.storageBytes;
        result.clasStorageChunks = clas.storageChunkCount;
        result.clasStartBytes = clas.startStorageBytes;
        result.clasGrowBytes = clas.growStorageBytes;
        result.clasEmptyBytes = clas.emptyStorageBytes;
        result.clasGrowthCount = clas.totalStorageGrowthCount;
        result.clasReleasedBytes = clas.totalStorageReleasedBytes;
        result.clasPersistentAllocatedBytes = clas.persistentStorageBytes;
        result.clasPersistentGrowBytes = clas.persistentGrowStorageBytes;
        result.clasPersistentUsedBytes = clas.persistentUsedBytes;
        result.clasTransientAllocatedBytes = clas.transientStorageBytes;
        result.clasTransientUsedBytes = clas.transientUsedBytes;
        result.clasFragmentedFreeBytes = clas.fragmentedFreeBytes;
        result.clasEncodedBytes = clas.encodedStorageBytes;
        result.clasWorstCaseBytes = clas.worstCaseStorageBytes;
        result.clasScratchBytes = clas.scratchBytes;
        result.clasVirtualBytes = clas.virtualStorageBytes;
        result.clasSizeReadbackBytes = clas.frameSizeReadbackBytes;
        result.clasAllocatorPages = clas.frameAllocatorPageCount;
        result.clasReadyLatencySamples = clas.readyLatencySamples;
        result.clasReadyLatencyFrameTotal = clas.readyLatencyFrameTotal;
        result.clasReadyLatencyFrameMax = clas.readyLatencyFrameMax;
        result.clasReadyLatencyFramesP50 = clas.readyLatencyFramesP50;
        result.clasReadyLatencyFramesP95 = clas.readyLatencyFramesP95;
        result.clasReadyLatencyHistogram = clas.readyLatencyHistogram;
        result.clasMovedClusters = clas.frameMovedClusterCount;
        result.clasResidentPages = clas.builtPageCount;
        result.clasResidentClusters = clas.builtClusterCount;
        result.clasRetiringPages = clas.retiringPageCount;
        result.clasPendingPages = static_cast<uint32_t>(queuedClasPages_.size());
        result.clasBuiltPages = clas.frameBuiltPageCount;
        result.clasBuiltClusters = clas.frameBuiltClusterCount;
        result.clasRejectedPages = clas.frameRejectedPageCount;
        result.clasTotalBuiltPages = clas.totalBuiltPageCount;
        result.clasTotalBuiltClusters = clas.totalBuiltClusterCount;
    }
    return result;
}

nlohmann::json MeshletStreamRuntime::debugCaptureProvenance() const
{
    return {{"generation", debugGeneration_}, {"frame", frameIndex_},
        {"requestSourceFrame", debugRequestSourceKnown_ ? debug::DebugValue(debugRequestSourceFrame_) : debug::DebugValue(nullptr)}};
}

nlohmann::json MeshletStreamRuntime::debugSnapshot(bool includePages) const
{
    const auto recentDemandLatency = residency_.recentDemandLatency();
    using debug::DebugValue;
    const auto stats = residency_.stats();
    const auto latency = residency_.latencySnapshot();
    const auto speed = residency_.throughputSnapshot();
    const DebugValue throughputJson{
        {"windowSeconds", speed.windowSeconds}, {"loadedPagesPerSecond", speed.loadedPagesPerSecond},
        {"loadedStoredMiBPerSecond", speed.loadedStoredMiBPerSecond}, {"preparedMiBPerSecond", speed.preparedMiBPerSecond},
        {"transferMiBPerSecond", speed.transferMiBPerSecond}, {"geometryReadyPagesPerSecond", speed.geometryReadyPagesPerSecond},
        {"geometryReadyMiBPerSecond", speed.geometryReadyMiBPerSecond},
        {"loadedPages", speed.totals.loadedPages}, {"loadedStoredBytes", speed.totals.loadedStoredBytes},
        {"preparedDeviceBytes", speed.totals.preparedDeviceBytes}, {"transferPayloadBytes", speed.totals.transferPayloadBytes},
        {"geometryReadyPages", speed.totals.geometryReadyPages}, {"geometryReadyBytes", speed.totals.geometryReadyBytes},
        {"smallBatchCpuPages", speed.totals.smallBatchCpuPages}};
    const auto distribution = [](const MeshletStreamLatencySummary& sample) -> DebugValue {
        return {{"count", sample.count}, {"p50", sample.p50}, {"p95", sample.p95},
            {"p99", sample.p99}, {"max", sample.maximum}, {"mean", sample.mean}};
    };
    DebugValue latencyJson{{"enabled", latency.enabled}, {"pendingDemand", latency.pendingDemand},
        {"pendingPrefetch", latency.pendingPrefetch}, {"abandonedDemand", latency.abandonedDemand},
        {"abandonedPrefetch", latency.abandonedPrefetch}, {"oldestPendingDemandMilliseconds", latency.oldestPendingDemandMilliseconds},
        {"demandFrames", distribution(latency.demandFrames)}};
    constexpr std::array names{"feedback", "admission", "ioQueue", "decode", "readyToUpload", "uploadToDrawable", "demandToDrawable", "prefetchToDrawable"};
    for (size_t i = 0; i < names.size(); ++i) { latencyJson["milliseconds"][names[i]] = distribution(latency.milliseconds[i]); }
    const auto terminalResidentPages = std::count_if(lockedFallbackPages_.begin(), lockedFallbackPages_.end(),
        [this](uint32_t page) { return residency_.pageResident(page); });
    DebugValue pages = DebugValue::array();
    const uint32_t count = includePages ? std::min(residency_.trackedPageCount(), 4096u) : 0u;
    for (uint32_t i = 0; i < count; ++i) {
        pages.push_back({{"index", i}, {"state", static_cast<uint32_t>(residency_.pageState(i))},
            {"deviceOffset", residency_.deviceOffsetForPage(i)}, {"deviceSize", residency_.deviceSizeForPage(i)}, {"age", residency_.pageAge(i)}});
    }
    const auto readiness = sceneReadiness();
    return {{"generation", debugGeneration_}, {"frame", frameIndex_},
        {"orderedUploadPages", currentFrameOrderedUploadCount_},
        {"activeGroupCapacity", maxActiveGroups_},
        {"visibleRecordCapacity", visibleClusterCapacity()},
        {"blasBuildCapacity", blasBuildCapacity_},
        {"blasClusterReferenceCapacity", blasClusterReferenceCapacity_},
        {"maxBlasClustersPerBuild", maxBlasClustersPerBuild_},
        {"visibleRecordStride", sizeof(CompactStreamVisibleRecord)},
        {"visibleRecordBytes", visibleClusterBuffer_ ? visibleClusterBuffer_->desc().size : 0ull},
        {"rasterCandidateCapacity", rasterCandidateCapacity_},
        {"sceneReady", readiness.ready}, {"scenePreparationFraction", readiness.fraction()},
        {"sceneReadinessScans", sceneReadinessCache_->scans},
        {"sceneRootsInvalidated", sceneReadinessCache_->rootsInvalidated},
        {"fallbackBlasRecorded", std::count_if(fallbackBlasPrimitives_.begin(), fallbackBlasPrimitives_.end(),
            [](const auto& fallback) { return fallback.recorded(); })},
        {"fallbackBlasSubmitted", std::count_if(fallbackBlasPrimitives_.begin(), fallbackBlasPrimitives_.end(),
            [](const auto& fallback) { return fallback.submitted(); })},
        {"primitiveCount", asset_.primitiveCount()}, {"instanceCount", asset_.instanceCount()},
        {"terminalPageCount", lockedFallbackPages_.size()}, {"terminalResidentPageCount", terminalResidentPages},
        {"terminalReady", !lockedFallbackPages_.empty() && terminalResidentPages == lockedFallbackPages_.size()},
        {"pageBufferBytes", maxResidentBytes_}, {"clusterRtxEnabled", clusterRtxEnabled_}, {"clasEnabled", clasPool_ != nullptr},
        {"maxUploadBytesPerFrame", maxUploadBytesPerFrame_},
        {"gpuDecompressionEnabled", pageBuffer_ && hasFlag(pageBuffer_->desc().usage, BufferUsageBits::MemoryDecompression)},
        {"gpuDecompressionMinBatchBytes", residency_.gpuDecompressionMinBatchBytes()},
        {"throughput", throughputJson},
        {"screenSpacePagePriority", screenSpacePagePriority_},
        {"viewDrivenPageDemand", viewDrivenPageDemand_},
        {"rtLod", {{"enabled", clusterRtxEnabled_}, {"historyBytes", rtLodHistoryBytes_},
            {"preserveRasterLod", (previousFrameParams_.rtLodFlags & 2u) != 0u},
            {"nodeDemandC1", clusterRtxEnabled_},
            {"nodeDemandC2", (previousFrameParams_.rtLodFlags & 3u) == 3u},
            {"demandMode", clusterRtxEnabled_ ? 1u : 0u},
            {"historyPacked", false}, {"historySparseWrites", false},
            {"frameToken", previousFrameParams_.rtLodFrameToken},
            {"offscreenErrorScale", previousFrameParams_.rtOffscreenErrorScale},
            {"hysteresis", previousFrameParams_.rtLodHysteresis},
            {"refineDisplayPixels", rtLodDisplayPixelError_},
            {"coarsenDisplayPixels", rtLodDisplayPixelError_ * (1.f - previousFrameParams_.rtLodHysteresis)},
            {"policyRevision", rtLodPolicyRevision_}}},
        {"distributedPageDemand", distributedPageDemand_}, {"demandTaskCount", demandTaskCount_},
        {"originalTopologyHash", std::to_string(originalTopologyHash_)},
        {"primitiveMetadataHash", std::to_string(primitiveMetadataHash_)},
        {"distributedDemandActive", currentFrameDistributedDemand_},
        {"distributedDemandMinGroups", distributedDemandMinGroups_}, {"recentDemandGroupTests", recentDemandGroupTests_},
        {"demandTaskCapacity", traversalWorkCapacity_}, {"demandWorkers", traversalWorkerCount_},
        {"demandBufferBytes", demandBuffer_ ? demandBuffer_->desc().size : 0},
        {"prefetchPages", prefetchPages_}, {"prefetchActive", currentFramePrefetch_},
        {"retention", {{"adaptive", adaptivePageRetention_},
            {"reclaimReserveBytes", geometryReclaimReserveBytes_}, {"demandReserveBytes", geometryDemandReserveBytes_},
            {"coldResidentBytes", stats.frameColdResidentBytes}, {"pendingFreeBytes", stats.framePendingFreeBytes},
            {"evictedGeometryBytes", stats.frameEvictedGeometryBytes}, {"evictedPrefetchPages", stats.frameEvictedPrefetchPages},
            {"pressureEvictions", stats.cpuWork.coldPressureScheduled}, {"retentionEvictions", stats.cpuWork.coldRetentionScheduled}}},
        {"prefetchMemoryWatermarkBlocked", !residency_.canPrefetchPage(minPrefetchPageBytes_)},
        {"prefetchQueueBlocked", residency_.availablePrefetchRequests() == 0},
        {"predictivePrefetch", predictivePrefetch_},
        {"prefetchForecast", {{"active", currentFramePrefetch_ && predictivePrefetch_ && prefetchForecast_.active},
            {"horizonMilliseconds", prefetchForecast_.horizonSeconds * 1000.0},
            {"translationDistance", prefetchForecast_.translationDistance}, {"rotationDegrees", prefetchForecast_.rotationDegrees},
            {"measuredLatency", prefetchForecast_.measuredLatency},
            {"latencySamples", recentDemandLatency.count}, {"demandLatencyP95Milliseconds", recentDemandLatency.p95},
            {"gpuLimit", recentPrefetchGpuLimit_},
            {"gpuRequests", recentPrefetchGpuRequests_}, {"gpuDropped", recentPrefetchGpuDropped_}}},
        {"lodTransitions", {{"enabled", lodTransitionTelemetry_}, {"historyBytes", lodTransitionHistoryBytes_},
            {"feedbackFrame", debugRequestSourceKnown_ ? DebugValue(debugRequestSourceFrame_) : DebugValue(nullptr)},
            {"demandedGroups", recentDemandStats_[19]}, {"ownPageBlockedGroups", recentDemandStats_[20]},
            {"dependencyBlockedGroups", recentDemandStats_[21]}, {"catchupActivatedGroups", recentDemandStats_[22]},
            {"catchupSelectedGroups", recentDemandStats_[23]}, {"catchupSelectedClusters", recentDemandStats_[24]},
            {"thresholdSelectedGroups", recentDemandStats_[25]}, {"thresholdSelectedClusters", recentDemandStats_[26]},
            {"unclassifiedSelectedGroups", recentDemandStats_[27]}, {"unclassifiedSelectedClusters", recentDemandStats_[28]}}},
        {"latency", std::move(latencyJson)},
        {"requestBufferBytes", requestBuffer_ ? requestBuffer_->desc().size : 0},
        {"requestReadbackBytes", !requestReadbacks_.empty() && requestReadbacks_.front().buffer
            ? requestReadbacks_.front().buffer->desc().size * requestReadbacks_.size() : 0},
        {"shadowRequestReadbackBytes", uint64_t(shadowRequestReadbacks_.size()) * asset_.pageCount() * sizeof(uint32_t)},
        {"consumedRequestFrame", consumedRequestFrame_}, {"maintenancePrepared", maintenancePrepared_},
        {"lodTopologyBytes", lodTopologyBuffer_ ? lodTopologyBuffer_->desc().size : 0},
        {"groupsBytes", groupBuffer_ ? groupBuffer_->desc().size : 0},
        {"rtRepresentations", {{"enabled", blasRepresentationsEnabled_},
            {"capacity", rtRepresentationCount_}, {"groupCapacity", rtRepresentationGroupCapacity_},
            {"recordBytes", rtRepresentationBuffer_ ? rtRepresentationBuffer_->desc().size : 0},
            {"groupBytes", rtRepresentationGroupBuffer_ ? rtRepresentationGroupBuffer_->desc().size : 0},
            {"stateBytes", rtRepresentationStateBuffer_ ? rtRepresentationStateBuffer_->desc().size : 0},
            {"cacheBytes", rtRepresentationCacheBuffer_ ? rtRepresentationCacheBuffer_->desc().size : 0},
            {"pageTableMutationSerial", pageTableMutationSerial_},
            {"metadataBytes", rtRepresentationMetadataBuffer_ ? rtRepresentationMetadataBuffer_->desc().size : 0},
            {"active", recentBlasHeader_.representationCount},
            {"sharingInstances", recentBlasHeader_.sharingInstanceCount},
            {"mergedInstances", recentBlasHeader_.mergedInstanceCount},
            {"cachedInstances", recentBlasHeader_.cachedInstanceCount},
            {"groups", recentBlasHeader_.representationGroupCount},
            {"groupOverflow", recentBlasHeader_.representationGroupOverflow},
            {"cacheDependencyInvalidations", recentBlasHeader_.cacheDependencyInvalidations}}},
        {"tessellation", {{"allocated", tessellation_ != nullptr},
            {"patchCapacity", tessellation_ ? tessellation_->patchCapacity() : 0u},
            {"generatedPatches", recentBlasHeader_.tessPatchCount},
            {"rejectedInstances", recentBlasHeader_.tessRejectedInstances}}},
        {"immutableMetadataDeviceRequested", deviceImmutableMetadata_},
        {"immutableMetadataReady", immutableMetadataReady()},
        {"immutableMetadataBytes", (groupBuffer_ ? groupBuffer_->desc().size : 0) +
            (lodTopologyBuffer_ ? lodTopologyBuffer_->desc().size : 0)},
        {"immutableMetadataAllocatedBytes", (groupBuffer_ ? groupBuffer_->memoryInfo().sizeBytes : 0) +
            (lodTopologyBuffer_ ? lodTopologyBuffer_->memoryInfo().sizeBytes : 0)},
        {"immutableMetadataSubmittedBytes", immutableMetadataUploadedBytes()},
        {"immutableMetadataCopyPending", immutableMetadataUpload_ && immutableMetadataUpload_->submission &&
            (!immutableMetadataUpload_->submission->resolved() ||
                (!immutableMetadataUpload_->submission->cancelled() && !immutableMetadataUpload_->completion.isComplete()))},
        {"immutableMetadataStagingBytes", immutableMetadataUpload_ && immutableMetadataUpload_->staging ?
            immutableMetadataUpload_->staging->desc().size : 0},
        {"immutableMetadataStagingPeakBytes", immutableMetadataUpload_ ? immutableMetadataUpload_->stagingPeakBytes : 0},
        {"immutableMetadataStagingAllocatedBytes", immutableMetadataUpload_ ? immutableMetadataUpload_->stagingAllocatedBytes : 0},
        {"immutableMetadataUploadBatches", immutableMetadataUpload_ ? immutableMetadataUpload_->uploadBatches : 0},
        {"lodStateBytes", lodStateBuffer_ ? lodStateBuffer_->desc().size : 0},
        {"requestSourceFrame", debugRequestSourceKnown_ ? DebugValue(debugRequestSourceFrame_) : DebugValue(nullptr)},
        {"pageCount", residency_.trackedPageCount()}, {"pages", std::move(pages)}, {"pagesTruncated", count < residency_.trackedPageCount()},
        {"stats", {{"residentPageCount", stats.residentPageCount}, {"pendingPageCount", stats.pendingPageCount},
            {"queuedUploadCount", stats.queuedUploadCount}, {"usedResidentBytes", stats.usedResidentBytes}, {"freeResidentBytes", stats.freeResidentBytes},
            {"pendingPageLoadCount", stats.pendingPageLoadCount}, {"activePageLoadCount", stats.activePageLoadCount},
            {"pendingPatchCount", stats.pendingPatchCount}, {"frameGpuRequestCount", stats.frameGpuRequestCount},
            {"frameGpuRequestOverflowCount", stats.frameGpuRequestOverflowCount}, {"frameGpuInvalidRequestCount", stats.frameGpuInvalidRequestCount},
            {"frameEvictedPageCount", stats.frameEvictedPageCount}, {"frameAllocationFailureCount", stats.frameAllocationFailureCount},
            {"frameAllocationBudgetDeferralCount", stats.frameAllocationBudgetDeferralCount},
            {"frameAllocationPageLimitCount", stats.frameAllocationPageLimitCount},
            {"frameAllocationByteLimitCount", stats.frameAllocationByteLimitCount},
            {"frameAllocationFragmentationCount", stats.frameAllocationFragmentationCount},
            {"framePrefetchMemoryDeferrals", stats.framePrefetchMemoryDeferrals},
            {"framePrefetchQueueDeferrals", stats.framePrefetchQueueDeferrals},
            {"frameAllocationEvictionSchedulingFailureCount", stats.frameAllocationEvictionSchedulingFailureCount},
            {"frameAllocationStorageFailureCount", stats.frameAllocationStorageFailureCount},
            {"frameAllocationAddressRangeOverflowCount", stats.frameAllocationAddressRangeOverflowCount},
            {"frameEvictionScanCount", stats.frameEvictionScanCount}, {"frameEvictionCandidateTests", stats.frameEvictionCandidateTests},
            {"frameAllocationDeferredCount", stats.frameAllocationDeferredCount}, {"frameAdmissionDeferredCount", stats.frameAdmissionDeferredCount},
            {"frameCachedUnusedPageCount", stats.frameCachedUnusedPageCount}, {"frameResidentDemandTransitionCount", stats.frameResidentDemandTransitionCount},
            {"frameUploadBytes", stats.frameUploadBytes}, {"totalUploadBytes", stats.totalUploadBytes},
            {"frameStoredUploadBytes", stats.frameStoredUploadBytes}, {"totalStoredUploadBytes", stats.totalStoredUploadBytes},
            {"frameGpuDecompressedPages", stats.frameGpuDecompressedPages}, {"totalGpuDecompressedPages", stats.totalGpuDecompressedPages},
            {"totalEvictedPageCount", stats.totalEvictedPageCount}, {"totalCompletedUnloadCount", stats.totalCompletedUnloadCount},
            {"totalCancelledQueuedLoadCount", stats.totalCancelledQueuedLoadCount},
            {"totalPrefetchAdmitted", stats.totalPrefetchAdmitted}, {"totalPrefetchUsed", stats.totalPrefetchUsed},
            {"totalPrefetchDeferred", stats.totalPrefetchDeferred},
            {"totalCancelledUploads", stats.totalCancelledUploads},
            {"totalCompletionDrivenUploads", stats.totalCompletionDrivenUploads},
            {"totalCompletedPageLoadCount", stats.totalCompletedPageLoadCount},
            {"totalCompletedUploadCount", stats.totalCompletedUploadCount},
            {"totalPageLoadFailureCount", stats.totalPageLoadFailureCount},
            {"totalGpuInvalidRequestCount", stats.totalGpuInvalidRequestCount}}}};
}

} // namespace metallic::render
