#include "Runtime/Render/Streamer/MeshletStreamRuntimeInternal.h"

namespace metallic::render {

using namespace meshlet_stream_detail;

// The scene AS pass can run on a compute-only family. Cross-queue consumers
// are synchronized by the graph, so barriers here name only local stages.
static PipelineStageBits streamRasterStages(const CommandBuffer& commands)
{
    return hasFlag(commands.queueCapabilities(), QueueAccessBits::Graphics)
        ? PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization
        : PipelineStageBits::ComputeShader;
}

Result<> MeshletStreamRuntime::cmdLoadInitialResources(
    CommandBuffer& commandBuffer, Streamer& streamer, const std::function<Result<>()>& flushUploads,
    const MeshletStreamInitialLoadBatchLimits& limits)
{
    if (!ready() || !limits.valid() || !metallic::render::RenderFrameContext::from(commandBuffer) ||
        !metallic::render::RenderFrameContext::from(commandBuffer)->recording()) {
        return makeError(Error::InvalidArgument);
    }
    if (!immutableMetadataReady()) { return uploadImmutableMetadata(commandBuffer, limits.maxMetadataBytesPerBatch); }
    if (immutableMetadataUpload_) { immutableMetadataUpload_->staging.reset(); }
    auto result = beginUploadBatch(commandBuffer, streamer, {}, flushUploads, true, limits);
    if (!result) { return result; }
    if (residency_.stats().framePageLoadFailureCount != 0) { return makeError(Error::Failure); }
    if (!(result = initializePageTableIfNeeded(commandBuffer))) { return result; }
    if (!(result = applyPageTablePatches(commandBuffer))) { return result; }
    if (!(result = transitionPageBufferForTraversal(commandBuffer))) { return result; }
    return cmdBuildPendingClas(commandBuffer);
}

Result<> MeshletStreamRuntime::beginUploadBatch(
    CommandBuffer& commandBuffer,
    Streamer& streamer,
    const MeshletStreamFrameDesc& frame,
    const std::function<Result<>()>& flushUploads,
    bool initialLoad,
    const MeshletStreamInitialLoadBatchLimits& limits)
{
    if (!registry_) { return makeError(Error::InvalidArgument); }
    if (requestCopyCompletion_.isSubmitted()) {
        // The persistent GPU feedback buffers can be written again this frame.
        // Only their next producer has to wait for the detached readback.
        if (auto result = addCommandDependency(commandBuffer, requestCopyCompletion_); !result) { return result; }
    }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (auto result = ensureFrontierDiagnosticBuffers(frame); !result) { return result; }
    for (const auto& lease : {
        pageHandle_, activeGroupHandle_, activeHeaderHandle_, pageTableHandle_,
        paramsHandle_, visibleClusterHandle_, rasterBindingsHandle_, requestHandle_,
        instanceHandle_, rasterInstanceCandidatesHandle_, gpuSceneInstanceHandle_, primitiveHandle_, lodLevelHandle_, groupHandle_,
        lodTopologyHandle_, lodStateHandle_, demandHandle_, frontierTailHandle_, frontierQueueHandle_, nodeHandle_,
        drawIndirectHandle_, traversalHeaderHandle_, traversalWorkHandle_, clasAddressHandle_,
        clasPageTableHandle_, blasHeaderHandle_, instanceBlasHandle_, blasBuildInfoHandle_,
        rtRepresentationHandle_, rtRepresentationGroupHandle_, rtRepresentationHeaderHandle_,
        rtRepresentationStateHandle_, rtRepresentationMetadataHandle_, rtRepresentationCacheHandle_,
        blasClusterReferenceHandle_, fallbackBlasAddressHandle_, dynamicBlasAddressHandle_, tlasInstanceHandle_,
        rtIndirectArgsHandle_}) {
        if (lease.valid()) {
            auto retained = registry_->retain(commandBuffer, lease);
            if (!retained) { return retained; }
        }
    }
    for (const auto& slot : frameUploads_) {
        for (const auto& lease : {slot.paramsHandle, slot.rasterHandle, slot.instanceCandidatesHandle}) {
            if (!lease.valid()) { continue; }
            auto retained = registry_->retain(commandBuffer, lease);
            if (!retained) { return retained; }
        }
    }
    for (const auto& slot : residentPageFrames_) {
        if (!slot.handle.valid()) { continue; }
        auto retained = registry_->retain(commandBuffer, slot.handle);
        if (!retained) { return retained; }
    }

    // Geometry roots are locked; completed root CLAS / accepted fallback BLAS
    // remain valid until reset or an explicit root invalidation. While loading,
    // completion polling below can advance progress, so refresh once per frame.
    if (!sceneReadinessCache_->value.ready) { sceneReadinessCache_->valid = false; }
    // Re-freezing can retain a different cut even within one graph generation.
    if (frame.freezeRasterSnapshot && !rasterSnapshotFrozen_) { ++rasterFreezeEpoch_; }
    rasterSnapshotFrozen_ = frame.freezeRasterSnapshot;
    sourceResidencyFrozen_ = frame.freezeSourceResidency;
    if (frame.diagnosticBlasResetEpoch != 0u && frame.diagnosticBlasResetEpoch != diagnosticBlasResetEpoch_) {
        // The diagnostic harness drains every prior submission before changing epoch.
        if (!sourceResidencyFrozen_) { return makeError(Error::InvalidArgument); }
        if (auto result = resetDiagnosticBLAS(frame.diagnosticBlasStorageBytes); !result) { return result; }
        // Reconstruct live demand and owners from a canonical cold history.
        // The older diagnostic keeps its retained raster cut and history.
        if (frame.benchmarkDemandTraversal) { lodHistoryState_->invalidate(); }
        diagnosticBlasResetEpoch_ = frame.diagnosticBlasResetEpoch;
    }
    if (frame.diagnosticBlasResetEpoch == 0u) { diagnosticBlasResetEpoch_ = 0u; }
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }

    beginFrameCpuProfile_.reset();
    auto* profiler = &beginFrameCpuProfile_;
    CPUProfileScope profile(profiler, "Residency completion");
    ++frameIndex_;
    if (clusterRtxEnabled_) { lodHistoryState_->advanceFrameToken(); }
    const uint32_t uploadSlot = frameIndex_ % uint32_t(frameUploads_.size());
    auto& nextUpload = frameUploads_[uploadSlot];
    if (nextUpload.completion.isSubmitted() && !nextUpload.completion.isComplete()) {
        const auto result = nextUpload.completion.wait(UINT64_MAX);
        if (!result) { return result; }
    }
    const auto swapUpload = [&](FrameUploads& slot) {
        slot.params.swap(paramsBuffer_);
        slot.raster.swap(rasterBindingsBuffer_);
        slot.clear.swap(requestClearBuffer_);
        slot.instanceCandidates.swap(rasterInstanceCandidatesBuffer_);
        slot.fallbackView.swap(fallbackViewConstantsBuffer_);
        std::swap(slot.paramsHandle, paramsHandle_);
        std::swap(slot.rasterHandle, rasterBindingsHandle_);
        std::swap(slot.instanceCandidatesHandle, rasterInstanceCandidatesHandle_);
        std::swap(slot.fallbackViewHandle, fallbackViewConstantsHandle_);
    };
    if (uploadSlot != currentUploadSlot_) {
        swapUpload(frameUploads_[currentUploadSlot_]);
        swapUpload(nextUpload);
        currentUploadSlot_ = uploadSlot;
    }
    currentSlotRasterBindingsValid_ = false;
    if (hasValidRasterBindings_ && rasterBindingsBuffer_ != nullptr && rasterInstanceCandidatesBuffer_ != nullptr) {
        MeshletStreamGPURasterBindings carried = lastValidRasterBindings_;
        if (frame.width != 0u && frame.height != 0u &&
            (frame.width != lastRasterWidth_ || frame.height != lastRasterHeight_)) {
            carried.hzbValid = 0u;
            carried.hzbMipCount = 0u;
            carried.hzbBuffer0 = UINT32_MAX;
            carried.hzbBuffer1 = UINT32_MAX;
        }
        carried.visibleClusterBuffer = visibleClusterHandle_.shaderIndex();
        carried.candidateInstanceIdsBuffer = rasterInstanceCandidatesHandle_.shaderIndex();
        carried.candidateInstanceCount = rasterInstanceCandidateCount();
        if (carried.viewConstantsBuffer == UINT32_MAX && fallbackViewConstantsHandle_.valid()) {
            carried.viewConstantsBuffer = fallbackViewConstantsHandle_.shaderIndex();
        }
        if (!rasterInstanceCandidates_.empty()) {
            if (auto candResult = updateHostBuffer(*rasterInstanceCandidatesBuffer_,
                    rasterInstanceCandidates_.data(),
                    rasterInstanceCandidates_.size() * sizeof(uint32_t)); !candResult) {
                return candResult;
            }
        }
        if (auto rbResult = updateHostBuffer(*rasterBindingsBuffer_, &carried, sizeof(carried)); !rbResult) {
            return rbResult;
        }
        currentSlotRasterBindingsValid_ = true;
    }
    nextUpload.completion = metallic::render::RenderFrameContext::from(commandBuffer) ? metallic::render::RenderFrameContext::from(commandBuffer)->completion() : GPUCompletionPoint{};
    residency_.trackGeometryUse(nextUpload.completion);
    if (rasterSnapshotFrozen_ || sourceResidencyFrozen_) {
        // Rotate host-write frame slots, but do not publish completions, consume
        // requests, reclaim pages or enqueue new geometry/CLAS work.
        currentFrameUploadCount_ = 0;
        if (sourceResidencyFrozen_) { consumeGpuRequestReadback(profiler, false, false); }
        return {};
    }
    prepareMaintenance(profiler, true);
    maintenancePrepared_ = false;
    // CLAS publication writes GPU-visible metadata and stays after graph dependencies.
    if (clasPool_ != nullptr) {
        profile.next("CLAS completion / expiry");
        clasPool_->beginFrame(profiler);
        profile.next("Retire unloaded CLAS");
        clasPool_->retirePages(residency_.newlyUnloadedPages());
    }
    MeshletStreamResidencyManager::UploadObserver prepareClas;
    MeshletStreamResidencyManager::GPUUploadObserver prepareGpuClas;
    std::string planError;
    if (clasPool_) {
        prepareClas = [&](uint32_t page, std::span<const uint8_t> payload) {
            MeshletStreamCLASPagePlan plan;
            std::string reason;
            if (!buildMeshletStreamClasPagePlan(asset_.pages()[page], payload, page,
                    page * asset_.maxPageClusters(), plan, reason)) {
                planError = std::move(reason);
                return;
            }
            pendingClasPlans_.insert_or_assign(page, std::move(plan));
        };
    }
    if (clasPool_) {
        prepareGpuClas = [&](uint32_t page, const scene::MeshletStreamGPUPage& payload) {
            MeshletStreamCLASPagePlan plan;
            std::string reason;
            if (!buildMeshletStreamClasGpuPagePlan(payload, page,
                    page * asset_.maxPageClusters(), plan, reason)) {
                planError = std::move(reason);
                return;
            }
            pendingClasPlans_.insert_or_assign(page, std::move(plan));
        };
    }
    profile.next("Prepare page uploads");
    // Initialization advances by submission completion rather than Present. Keep
    // staging bounded independently of the steady-state per-frame controls while
    // honoring caller-supplied interactive batch limits.
    const uint32_t uploadPages = initialLoad
        ? std::min({limits.maxPagesPerBatch, 1024u, maxUpdatePatches_})
        : maxPageUploadsPerFrame_;
    const uint64_t uploadBytes = initialLoad
        ? std::min(limits.maxUploadBytesPerBatch, 64ull * 1024ull * 1024ull)
        : maxUploadBytesPerFrame_;
    currentFrameUploadCount_ = residency_.processUploads(streamer, *pageBuffer_, uploadPages,
        prepareClas, profiler, uploadBytes, prepareGpuClas);
    if (!planError.empty()) {
        spdlog::error("[MeshletStreamRuntime] CLAS upload plan failed: {}", planError);
        return makeError(Error::Failure);
    }
    if (currentFrameUploadCount_ != 0) {
        profile.next("Record page copies");
        if (auto commandResult = transitionBuffer(commandBuffer, *pageBuffer_, pageBufferState_, ResourceState::TransferDestination); !commandResult) { return commandResult; }
        if (flushUploads) { if (auto commandResult = flushUploads(); !commandResult) { return commandResult; } }
        else { if (auto commandResult = streamer.copyStreamedData(commandBuffer); !commandResult) { return commandResult; } }
        if (auto commandResult = transitionBuffer(commandBuffer, *pageBuffer_, pageBufferState_, ResourceState::ShaderRead); !commandResult) { return commandResult; }
    }
    profile.next("Queue resident CLAS");
    if (clasPool_) {
        for (uint32_t page : residency_.newlyResidentPages()) {
            if (queuedClasPages_.insert(page).second) { pendingClasPages_.push_back(page); }
        }
    }
    profile.next("Publish resident pages");
    const std::span<const uint32_t> residentPages = residency_.residentPages();
    if (residentPages.size() > residentPageCapacity_ || residentPageFrames_.empty()) {
        return makeError(Error::Failure);
    }
    currentResidentPageCount_ = static_cast<uint32_t>(residentPages.size());
    if (!residentPages.empty()) {
        ResidentPageFrame& residentFrame = residentPageFrames_[frameIndex_ % residentPageFrames_.size()];
        const Result<> residentUpdate = updateHostBuffer(
            *residentFrame.buffer,
            residentPages.data(),
            static_cast<uint64_t>(residentPages.size()) * sizeof(uint32_t));
        if (!residentUpdate) {
            return residentUpdate;
        }
    }
    return {};
}

Result<> MeshletStreamRuntime::cmdPreTraversal(CommandBuffer& commandBuffer, const MeshletStreamFrameDesc& frame,
    const TraversalCheckpoint& checkpoint, bool deferTopLevelBuild)
{
    topLevelBuildPending_ = false;
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (auto result = ensureFrontierDiagnosticBuffers(frame); !result) { return result; }
    for (const auto& lease : {frontierTailHandle_, frontierQueueHandle_}) {
        if (lease.valid()) {
            if (auto retained = registry_->retain(commandBuffer, lease); !retained) { return retained; }
        }
    }

    if (rasterSnapshotFrozen_ || sourceResidencyFrozen_) {
        currentFrameQuiescentCutReused_ = false;
        Result<> result = clearRequestBuffer(commandBuffer);
        if (result) { result = updateParamsBuffer(frame); }
        if (result) { result = transitionPageBufferForTraversal(commandBuffer); }
        if (result && sourceResidencyFrozen_) {
            if (frame.benchmarkDemandTraversal) {
                if (checkpoint) { checkpoint("AfterStreamUpdates"); }
                if (result) { result = buildActiveTable(commandBuffer, checkpoint); }
                if (result) { result = transitionPageBufferForTraversal(commandBuffer); }
            }
            if (result) { result = buildBlasInputs(commandBuffer, checkpoint); }
            if (result && checkpoint) { checkpoint("BeforeBlasBuild"); }
            if (result) { result = cmdBuildBlas(commandBuffer, checkpoint); }
            if (result) { result = cmdBuildTessellation(commandBuffer, frame, checkpoint); }
            if (result) { result = cmdBuildSkinnedClas(commandBuffer); }
            if (result) {
                topLevelBuildPending_ = true;
                return deferTopLevelBuild ? Result<>{} : cmdBuildTopLevelAccelerationStructure(commandBuffer, checkpoint);
            }
        }
        return result;
    }
    if (checkpoint) { checkpoint("BeforeStreamUpdates"); }
    currentFrameQuiescentCutReused_ = false;
    Result<> result = initializePageTableIfNeeded(commandBuffer);
    if (!result) {
        return result;
    }
    const uint64_t mutationBeforePatches = pageTableMutationSerial_;
    result = applyPageTablePatches(commandBuffer);
    if (!result) {
        return result;
    }
    const bool pageTablePatched = pageTableMutationSerial_ != mutationBeforePatches;

    includeVoxelRayTracingInTlas_ = frame.includeVoxelRayTracingInTlas;
    result = updateParamsBuffer(frame);
    if (!result) {
        return result;
    }
    QuiescentCutState::Signature currentSignature{};
    std::copy_n(previousFrameParams_.culling.eye, 4u, currentSignature.eye.data());
    std::copy_n(previousFrameParams_.culling.center, 4u, currentSignature.center.data());
    std::copy_n(previousFrameParams_.culling.upProjection, 4u, currentSignature.upProjection.data());
    std::copy_n(previousFrameParams_.culling.viewport, 4u, currentSignature.viewport.data());
    std::copy_n(previousFrameParams_.culling.clipOrtho, 4u, currentSignature.clipOrtho.data());
    currentSignature.lodPixelError = previousFrameParams_.lodPixelError;
    currentSignature.displacementBound = lastRasterDisplacementBound_;
    currentSignature.enableGpuLodSelection =
        (previousFrameParams_.flags & kMeshletStreamParamEnableGpuLodSelection) != 0u ? 1u : 0u;
    currentSignature.selectedLodLevel = previousFrameParams_.selectedLodLevel;
    currentSignature.cullingFlags = lastRasterCullingFlags_;
    currentSignature.hzbValid = lastRasterHzbValid_;
    currentSignature.rtLodPolicyRevision = rtLodPolicyRevision_;
    currentSignature.sceneTransformRevision = sceneTransformRevision_;
    currentSignature.sceneVisibilityRevision = sceneVisibilityRevision_;
    currentSignature.pageTableMutationSerial = pageTableMutationSerial_;
    const MeshletStreamCLASPoolStats clasStats = clasPool_ ? clasPool_->stats() : MeshletStreamCLASPoolStats{};
    currentSignature.clasPublicationRevision = clasStats.publicationRevision;
    currentSignature.clasBuiltPageCount = clasStats.builtPageCount;
    currentSignature.clasRetiringPageCount = clasStats.retiringPageCount;
    currentSignature.clasTrackedPageCount = clasStats.trackedPageCount;
    currentSignature.streamAssemblyRevision = streamAssemblyRevision_;
    currentSignature.streamVoxelRevision = streamVoxelRevision_;
    currentSignature.shadingStateRevision = shadingStateRevision_;
    currentSignature.sceneMaterialRevision = sceneMaterialRevision_;
    currentSignature.instanceMetaContentRevision = instanceMetaContentRevision_;
    currentSignature.gpuSceneInstanceHandle =
        gpuSceneInstanceHandle_.valid() ? gpuSceneInstanceHandle_.shaderIndex() : UINT32_MAX;
    currentSignature.includeVoxelRayTracingInTlas = includeVoxelRayTracingInTlas_ ? 1u : 0u;

    const auto residencySnapshot = residency_.stats(false);
    const bool anyPageUnloadedOrRetiring =
        residencySnapshot.frameScheduledUnloadCount != 0 ||
        residencySnapshot.frameCompletedUnloadCount != 0 ||
        clasStats.retiringPageCount != 0u;
    if (pageTablePatched && quiescentCutState_) {
        if (anyPageUnloadedOrRetiring) {
            quiescentCutState_->invalidate();
        } else {
            // Additive page upload leaves all parent CLAS addresses resident and valid.
            // Refresh raster LOD immediately without wiping the RT/BLAS hysteresis cache.
            quiescentCutState_->invalidateRasterOnly();
        }
    }
    const bool residencyQuiescent =
        residencySnapshot.pendingPageCount == 0 &&
        residencySnapshot.queuedUploadCount == 0 &&
        residencySnapshot.pendingPageLoadCount == 0 &&
        residencySnapshot.activePageLoadCount == 0 &&
        residencySnapshot.preparedPageLoadCount == 0 &&
        residencySnapshot.queuedUnloadTaskCount == 0 &&
        residencySnapshot.pendingPatchCount == 0 &&
        residencySnapshot.frameScheduledUnloadCount == 0 &&
        residencySnapshot.frameCompletedUnloadCount == 0;
    const bool hasAnimatedAssemblies = streamAssemblyView_.valid() && streamAssemblyView_.skinBoneCount != 0u;
    const bool fallbacksReady = !clusterRtxEnabled_ ||
        std::all_of(fallbackBlasPrimitives_.begin(), fallbackBlasPrimitives_.end(),
            [](const auto& fallback) { return fallback.recorded(); });
    const bool rtConverged = !clusterRtxEnabled_ ||
        (tlasBuilt_ &&
         *blasCacheInitialized_ &&
         fallbacksReady &&
         clasStats.retiringPageCount == 0u &&
         !tessellation_ &&
         !clasSkinning_ &&
         !hasDynamicGeometry_ &&
         !pendingDynamicBlasRebuild_ &&
         !pendingDynamicFallbackBlasRebuild_ &&
         recentBlasHeader_.blasBuildCount == 0u &&
         recentBlasHeader_.dirtyInstances == 0u &&
         recentBlasHeader_.semanticChangeCount == 0u &&
         recentBlasHeader_.missingClasInstances == 0u &&
         recentBlasHeader_.storageRejected == 0u &&
         quiescentCutState_ &&
         quiescentCutState_->stableFrames >= 2u);
    const bool canReuseQuiescentCut =
        frame.allowTemporalCutReuse &&
        !hasAnimatedAssemblies &&
        !lodTransitionTelemetry_ &&
        !frame.benchmarkDemandTraversal &&
        !frame.frontierTailDiagnostics &&
        !frame.persistentFrontierQueue &&
        !currentFramePrefetch_ &&
        !pageTablePatched &&
        *pageTableInitialized_ &&
        lodHistoryState_->initialized &&
        currentFrameUploadCount_ == 0 &&
        currentFrameOrderedUploadCount_ == 0 &&
        pendingClasPages_.empty() &&
        pendingDynamicClasPages_.empty() &&
        residencyQuiescent &&
        rtConverged &&
        quiescentCutState_ &&
        quiescentCutState_->valid &&
        quiescentCutState_->signature == currentSignature &&
        lastConsumedFeedbackFrame_ >= quiescentCutState_->builtFrame &&
        lastConsumedLoadCounter_ == 0 &&
        lastConsumedLoadOverflowCounter_ == 0 &&
        lastConsumedUnloadComplete_;

    if (canReuseQuiescentCut) {
        currentFrameQuiescentCutReused_ = true;
        residency_.refreshQuiescentDemand(frameIndex_);
        if (auto* recording = RenderFrameContext::from(commandBuffer)) {
            if (assemblyExpander_) { recording->retain(assemblyExpander_); }
            if (assemblyRayShadow_) { recording->retain(assemblyRayShadow_); }
            if (voxelRasterizer_) { recording->retain(voxelRasterizer_); }
            if (voxelRayTracing_) { recording->retain(voxelRayTracing_); }
        }
        return transitionPageBufferForTraversal(commandBuffer);
    }

    // P0-3: Evaluate smooth moving-frame RT/BLAS/CLAS hysteresis before CLAS build so
    // tiny trickle uploads (< 16 pages, zero unloads/retirements) coalesce cleanly into
    // the next RT refresh (every <=4 frames, ~30 Hz at 120 FPS) while raster LOD and
    // prefetch continue updating every frame.
    const float rtHysteresisMaxDelta = std::clamp(
        finiteOr(drawBounds_.radius(), 1.0f) * 0.015f,
        0.5f,
        25.0f);
    const float rtHysteresisMaxDeltaSq = rtHysteresisMaxDelta * rtHysteresisMaxDelta;
    auto rtCutWithinHysteresis = [rtHysteresisMaxDeltaSq](const QuiescentCutState::Signature& prev,
                                                          const QuiescentCutState::Signature& curr) -> bool {
        if (prev.lodPixelError != curr.lodPixelError ||
            prev.displacementBound != curr.displacementBound ||
            prev.enableGpuLodSelection != curr.enableGpuLodSelection ||
            prev.selectedLodLevel != curr.selectedLodLevel ||
            prev.rtLodPolicyRevision != curr.rtLodPolicyRevision ||
            prev.sceneTransformRevision != curr.sceneTransformRevision ||
            prev.sceneVisibilityRevision != curr.sceneVisibilityRevision ||
            prev.streamAssemblyRevision != curr.streamAssemblyRevision ||
            prev.streamVoxelRevision != curr.streamVoxelRevision ||
            prev.shadingStateRevision != curr.shadingStateRevision ||
            prev.sceneMaterialRevision != curr.sceneMaterialRevision ||
            prev.instanceMetaContentRevision != curr.instanceMetaContentRevision ||
            prev.gpuSceneInstanceHandle != curr.gpuSceneInstanceHandle ||
            prev.includeVoxelRayTracingInTlas != curr.includeVoxelRayTracingInTlas ||
            prev.viewport != curr.viewport ||
            prev.clipOrtho != curr.clipOrtho ||
            prev.upProjection[3] != curr.upProjection[3]) {
            return false;
        }
        const float dx = curr.eye[0] - prev.eye[0];
        const float dy = curr.eye[1] - prev.eye[1];
        const float dz = curr.eye[2] - prev.eye[2];
        if (dx * dx + dy * dy + dz * dz > rtHysteresisMaxDeltaSq) { return false; }
        const float pfx = prev.center[0] - prev.eye[0];
        const float pfy = prev.center[1] - prev.eye[1];
        const float pfz = prev.center[2] - prev.eye[2];
        const float cfx = curr.center[0] - curr.eye[0];
        const float cfy = curr.center[1] - curr.eye[1];
        const float cfz = curr.center[2] - curr.eye[2];
        const float plen = std::sqrt(pfx * pfx + pfy * pfy + pfz * pfz);
        const float clen = std::sqrt(cfx * cfx + cfy * cfy + cfz * cfz);
        if (plen <= 1e-6f || clen <= 1e-6f) { return false; }
        const float cosAngle = (pfx * cfx + pfy * cfy + pfz * cfz) / (plen * clen);
        return cosAngle >= 0.985f;
    };
    const bool cameraStationary = quiescentCutState_ && quiescentCutState_->valid &&
        quiescentCutState_->signature.eye == currentSignature.eye &&
        quiescentCutState_->signature.center == currentSignature.center;
    const bool canSkipRtBlasHysteresis =
        clusterRtxEnabled_ &&
        frame.allowTemporalCutReuse &&
        tlasBuilt_ &&
        *blasCacheInitialized_ &&
        fallbacksReady &&
        !hasAnimatedAssemblies &&
        !lodTransitionTelemetry_ &&
        !frame.benchmarkDemandTraversal &&
        !frame.frontierTailDiagnostics &&
        !frame.persistentFrontierQueue &&
        !anyPageUnloadedOrRetiring &&
        pendingDynamicClasPages_.empty() &&
        pendingClasPages_.size() < 16u &&
        (!cameraStationary || pendingClasPages_.empty()) &&
        !tessellation_ &&
        !clasSkinning_ &&
        !hasDynamicGeometry_ &&
        !pendingDynamicBlasRebuild_ &&
        !pendingDynamicFallbackBlasRebuild_ &&
        recentBlasHeader_.missingClasInstances == 0u &&
        recentBlasHeader_.storageRejected == 0u &&
        recentBlasHeader_.overflowCount == 0u &&
        recentBlasHeader_.buildBudgetRejected == 0u &&
        recentBlasHeader_.referenceBudgetRejected == 0u &&
        quiescentCutState_ &&
        quiescentCutState_->rtCutValid &&
        quiescentCutState_->rtCutSkippedFrames < 3u &&
        lastConsumedFeedbackFrame_ != 0u &&
        rtCutWithinHysteresis(quiescentCutState_->rtCutSignature, currentSignature);

    result = clearRequestBuffer(commandBuffer);
    if (!result) {
        return result;
    }
    // Publish completed CLAS work before selecting the ray-tracing cut. Both
    // activation and parent replacement use this same published page table.
    // Pending pages remain demanded, with their usable ancestors kept hot and
    // charged to the existing geometry/CLAS budgets until refinement is ready.
    // When RT hysteresis skips this frame on the GPU CLAS pool, coalesce small
    // trickle page builds (<16 pages) into the next RT refresh frame.
    result = transitionPageBufferForTraversal(commandBuffer);
    const bool deferTrickleClasBuild = canSkipRtBlasHysteresis &&
        clasPool_ != nullptr && clasPool_->usesGPUAllocation();
    if (result && !deferTrickleClasBuild) { result = cmdBuildPendingClas(commandBuffer, checkpoint); }
    if (!result) { return result; }
    if (checkpoint) { checkpoint("AfterStreamUpdates"); }
    result = buildActiveTable(commandBuffer, checkpoint);
    if (!result) {
        return result;
    }
    if (quiescentCutState_) {
        if (hasAnimatedAssemblies) {
            quiescentCutState_->valid = false;
            quiescentCutState_->stableFrames = 0;
        } else {
            const bool signatureChanged = !quiescentCutState_->valid || quiescentCutState_->signature != currentSignature;
            const uint32_t nextStableFrames = signatureChanged ? 1u : std::min(quiescentCutState_->stableFrames + 1u, 4u);
            if (signatureChanged || quiescentCutState_->stableFrames < 2u) {
                const uint64_t builtFrame = frameIndex_;
                auto state = quiescentCutState_;
                auto commit = std::make_shared<SubmissionTransaction>(
                    [state, currentSignature, builtFrame, nextStableFrames]() {
                        state->signature = currentSignature;
                        state->builtFrame = builtFrame;
                        state->stableFrames = nextStableFrames;
                        state->valid = true;
                    },
                    [state]() { state->valid = false; state->stableFrames = 0; });
                if (auto added = commandBuffer.addSubmissionTransaction(std::move(commit)); !added) { return added; }
            }
        }
    }
    result = dispatchTraversal(
        commandBuffer,
        currentResidentPageCount_,
        kMeshletStreamTraversalUnloadPhase,
        {streamShaderStages(commandBuffer), AccessBits::ShaderRead | AccessBits::ShaderWrite});
    if (!result) {
        return result;
    }
    result = transitionPageBufferForTraversal(commandBuffer);
    if (!result || clasPool_ == nullptr) {
        return result;
    }

    if (!clusterRtxEnabled_) { return result; }
    if (canSkipRtBlasHysteresis) {
        auto state = quiescentCutState_;
        const uint32_t nextSkipped = state->rtCutSkippedFrames + 1u;
        auto commit = std::make_shared<SubmissionTransaction>(
            [state, nextSkipped]() { state->rtCutSkippedFrames = nextSkipped; },
            [state]() { state->rtCutValid = false; state->rtCutSkippedFrames = 0; });
        if (auto added = commandBuffer.addSubmissionTransaction(std::move(commit)); !added) { return added; }
    } else {
        result = buildBlasInputs(commandBuffer, checkpoint);
        if (!result) {
            return result;
        }
        if (checkpoint) { checkpoint("BeforeBlasBuild"); }
        result = cmdBuildBlas(commandBuffer, checkpoint);
        if (!result) {
            return result;
        }
        if (quiescentCutState_) {
            auto state = quiescentCutState_;
            const uint64_t builtFrame = frameIndex_;
            const bool allowCache = !hasAnimatedAssemblies && !hasDynamicGeometry_;
            auto commit = std::make_shared<SubmissionTransaction>(
                [state, currentSignature, builtFrame, allowCache]() {
                    state->rtCutSignature = currentSignature;
                    state->rtCutBuiltFrame = builtFrame;
                    state->rtCutSkippedFrames = 0;
                    state->rtCutValid = allowCache;
                },
                [state]() { state->rtCutValid = false; state->rtCutSkippedFrames = 0; });
            if (auto added = commandBuffer.addSubmissionTransaction(std::move(commit)); !added) { return added; }
        }
    }
    result = cmdBuildTessellation(commandBuffer, frame, checkpoint);
    if (!result) { return result; }
    result = cmdBuildSkinnedClas(commandBuffer);
    if (!result) { return result; }
    const bool hasVoxelRtActive = includeVoxelRayTracingInTlas_ &&
        (streamVoxelView_.valid() ||
            (streamVoxelView_.hasDefinitions() && streamAssemblyView_.valid() && voxelRasterizer_ != nullptr));
    const bool skipRedundantTlasRebuild = canSkipRtBlasHysteresis &&
        tlasBuilt_ && !hasVoxelRtActive && !tessellation_ && !clasSkinning_;
    if (skipRedundantTlasRebuild) {
        topLevelBuildPending_ = false;
        return {};
    }
    topLevelBuildPending_ = true;
    return deferTopLevelBuild ? Result<>{} : cmdBuildTopLevelAccelerationStructure(commandBuffer, checkpoint);
}

Result<> MeshletStreamRuntime::configureTessellation(Device& device, const scene::Scene& scene,
    const ScenePathTraceResources& resources, const StreamCLASTessellationSettings& settings, std::string& log)
{
    if (!settings.enabled) { return {}; }
    if (settings.buildMode == StreamCLASTessellationBuildMode::Invalid ||
        settings.templateShape == StreamCLASTessellationTemplateShape::Invalid ||
        settings.instantiationFlags == StreamCLASTessellationInstantiationFlags::Invalid ||
        settings.templateBoundsMode == StreamCLASTessellationTemplateBoundsMode::Invalid) {
        log = "Invalid CLAS tessellation build mode, template shape, instantiation flags, or bounds policy.";
        return makeError(Error::InvalidArgument);
    }
    if (!clusterRtxEnabled_) {
        log = "CLAS tessellation requires the streamed ray-tracing runtime.";
        return makeError(Error::Unsupported);
    }
    const auto templateShape = settings.buildMode == StreamCLASTessellationBuildMode::Templates
        ? settings.templateShape : StreamCLASTessellationTemplateShape::Right;
    const auto instantiationFlags = settings.buildMode == StreamCLASTessellationBuildMode::Templates
        ? settings.instantiationFlags : StreamCLASTessellationInstantiationFlags::FastTrace;
    const auto boundsMode = settings.buildMode == StreamCLASTessellationBuildMode::Templates
        ? settings.templateBoundsMode : StreamCLASTessellationTemplateBoundsMode::None;
    if (!tessellation_ || tessellation_->patchCapacity() != settings.maxPatches ||
        tessellation_->buildMode() != settings.buildMode || tessellation_->templateShape() != templateShape ||
        tessellation_->instantiationFlags() != instantiationFlags || tessellation_->templateBoundsMode() != boundsMode) {
        auto replacement = std::make_shared<StreamCLASTessellation>();
        auto result = replacement->initialize(device, registry_, asset_, settings, log);
        if (!result) { return result; }
        if (tessellation_) { replacement->reusePersistentState(*tessellation_); }
        result = replacement->updateMaterials(scene, resources, log);
        if (!result) { return result; }
        tessellation_ = std::move(replacement);
    } else {
        auto result = tessellation_->updateMaterials(scene, resources, log);
        if (!result) { return result; }
    }
    // syncRuntimeScene has validated and published this exact node mapping and
    // current transforms before scene-begin configures tessellation.
    tessellation_->updateTemplateBounds(asset_, scene, runtimeRenderNodeIndices_);
    return {};
}

Result<> MeshletStreamRuntime::cmdBuildTessellation(CommandBuffer& commands, const MeshletStreamFrameDesc& frame,
    const TraversalCheckpoint& checkpoint)
{
    if (!tessellation_) {
        return frame.rtTessellation.enabled ? makeError(Error::InvalidArgument) : Result<>{};
    }
    // The ray consumers can execute after the producer command buffer retires.
    // Keep this allocation generation alive through the entire joined frame,
    // including when a subsequent graph changes the tessellation capacity.
    if (auto* recording = RenderFrameContext::from(commands)) { recording->retain(tessellation_); }
    std::string log;
    if (checkpoint) { checkpoint("BeforeTessellation"); }
    auto result = tessellation_->record(commands, {
        .pages = pageBuffer_.get(), .pageTable = pageTableBuffer_.get(),
        .instances = instanceBuffer_.get(), .primitives = primitiveBuffer_.get(),
        .groups = groupBuffer_.get(), .params = paramsBuffer_.get(),
        .representations = rtRepresentationBuffer_.get(), .representationGroups = rtRepresentationGroupBuffer_.get(),
        .representationState = rtRepresentationStateBuffer_.get(), .blasHeader = blasHeaderBuffer_.get(),
        .tlasInstances = tlasInstanceBuffer_.get(), .pageDescriptor = pageHandle_.shaderIndex(),
        .pageTableDescriptor = pageTableHandle_.shaderIndex()}, frame, log, checkpoint);
    if (checkpoint) { checkpoint("AfterTessellation"); }
    if (!result) { spdlog::error("[MeshletStreamRuntime] CLAS tessellation: {}", log); }
    return result;
}

Result<> MeshletStreamRuntime::cmdBuildSkinnedClas(CommandBuffer& commands)
{
    if (!clusterRtxEnabled_ || (!clasSkinning_ && !streamSkinningView_.valid())) {
        return {};
    }
    if (!clasSkinning_) {
        std::string initLog;
        auto skinClas = std::make_shared<StreamCLASSkinning>();
        if (auto r = skinClas->initialize(*device_, registry_, asset_, initLog); !r) {
            spdlog::error("[MeshletStreamRuntime] CLAS skinning initialize failed: {}", initLog);
            return r;
        }
        clasSkinning_ = std::move(skinClas);
    }
    if (auto* recording = RenderFrameContext::from(commands)) { recording->retain(clasSkinning_); }
    std::string log;
    auto result = clasSkinning_->record(commands, {
        .pages = pageBuffer_.get(),
        .pageTable = pageTableBuffer_.get(),
        .instances = instanceBuffer_.get(),
        .primitives = primitiveBuffer_.get(),
        .groups = groupBuffer_.get(),
        .params = paramsBuffer_.get(),
        .representations = rtRepresentationBuffer_.get(),
        .representationGroups = rtRepresentationGroupBuffer_.get(),
        .representationState = rtRepresentationStateBuffer_.get(),
        .blasHeader = blasHeaderBuffer_.get(),
        .tlasInstances = tlasInstanceBuffer_.get(),
        .pageDescriptor = pageHandle_.shaderIndex(),
        .pageTableDescriptor = pageTableHandle_.shaderIndex(),
        .skinning = streamSkinningView_,
        .skinningRevision = streamSkinningRevision_,
    }, log);
    if (!result) { spdlog::error("[MeshletStreamRuntime] CLAS skinning: {}", log); }
    return result;
}

void MeshletStreamRuntime::setStreamAssemblyView(const StreamAssemblyBindingView& view)
{
    const bool changed =
        view.assemblies != streamAssemblyView_.assemblies ||
        view.parts != streamAssemblyView_.parts ||
        view.boneInfluences != streamAssemblyView_.boneInfluences ||
        view.instances != streamAssemblyView_.instances ||
        view.skinBones != streamAssemblyView_.skinBones ||
        view.slots != streamAssemblyView_.slots ||
        view.instanceCount != streamAssemblyView_.instanceCount ||
        view.slotCount != streamAssemblyView_.slotCount ||
        view.revision != streamAssemblyView_.revision ||
        view.topologyRevision != streamAssemblyView_.topologyRevision;
    streamAssemblyView_ = view;
    if (changed) {
        ++streamAssemblyRevision_;
        rebuildShadowTrianglePageMask();
        if (quiescentCutState_) { quiescentCutState_->invalidate(); }
        if (assemblyRayShadowCache_) { assemblyRayShadowCache_->expandedValid = false; assemblyRayShadowCache_->tlasValid = false; }
    }
    if (view.valid() && view.slotCount > 0u && device_ != nullptr && registry_ != nullptr &&
        (changed || !assemblyRayShadow_ || (clusterRtxEnabled_ && tlasInstanceCapacity_ < asset_.instanceCount() + view.slotCount))) {
        std::string log;
        if (!assemblyRayShadow_) {
            auto builder = std::make_shared<StreamAssemblyRayShadow>();
            if (auto r = builder->initialize(*device_, registry_, log); r) {
                assemblyRayShadow_ = std::move(builder);
            } else {
                spdlog::error("[MeshletStreamRuntime] StreamAssemblyRayShadow initialize failed: {}", log);
            }
        }
        if (assemblyRayShadow_) {
            if (auto r = assemblyRayShadow_->ensureCapacity(asset_.instanceCount() + view.slotCount, log); !r) {
                spdlog::error("[MeshletStreamRuntime] StreamAssemblyRayShadow ensureCapacity failed: {}", log);
            }
        }
        if (clusterRtxEnabled_) {
            if (auto r = ensureTlasCapacity(asset_.instanceCount() + view.slotCount); !r) {
                spdlog::error("[MeshletStreamRuntime] ensureTlasCapacity failed for {} assembly slots", view.slotCount);
            }
        }
    }
}

uint32_t MeshletStreamRuntime::activeTlasInstanceCount() const
{
    const uint32_t staticCount = asset_.instanceCount();
    const uint32_t asmSlots = (streamAssemblyView_.valid() && streamAssemblyView_.slots != nullptr)
        ? streamAssemblyView_.slotCount
        : 0u;
    if (!includeVoxelRayTracingInTlas_) {
        return staticCount + asmSlots;
    }
    const uint32_t voxelStatic = streamVoxelView_.valid() ? streamVoxelView_.instanceCount : 0u;
    const uint32_t voxelDynamic = (streamVoxelView_.hasDefinitions() && streamAssemblyView_.valid() &&
        voxelRasterizer_ != nullptr)
        ? std::min(streamAssemblyView_.instanceCount, voxelRasterizer_->dynamicInstanceCapacity())
        : 0u;
    return staticCount + asmSlots + voxelStatic + voxelDynamic;
}

Result<> MeshletStreamRuntime::ensureTlasCapacity(uint32_t requiredInstances)
{
    if (!clusterRtxEnabled_ || device_ == nullptr || registry_ == nullptr) {
        return {};
    }
    if (requiredInstances <= tlasInstanceCapacity_ &&
        tlasInstanceBuffer_ != nullptr && tlasScratchBuffer_ != nullptr && tlas_ != nullptr) {
        return {};
    }
    uint32_t nextCap = std::max(tlasInstanceCapacity_, 256u);
    while (nextCap < requiredInstances) { nextCap *= 2u; }

    std::string log;
    std::unique_ptr<Buffer> nextInstBuf;
    Result<> result = createNamedBuffer(
        *device_,
        BufferDesc{
            .size = static_cast<uint64_t>(nextCap) * sizeof(RayTracingGPUInstance),
            .structureStride = sizeof(RayTracingGPUInstance),
            .usage = BufferUsageBits::Storage |
                BufferUsageBits::TransferSource |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
        },
        nextInstBuf,
        log,
        "MeshletStreamRuntime TLAS instances (assembly grown)");
    if (!result) { return result; }

    const RayTracingAccelerationStructureBuildInputs tlasInputs{
        .type = RayTracingAccelerationStructureType::TopLevel,
        .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
        .instanceCount = nextCap,
    };
    RayTracingAccelerationStructureBuildSizes tlasSizes;
    result = device_->queryRayTracingAccelerationStructureBuildSizes(tlasInputs)
        .transform([&](auto value) { tlasSizes = std::move(value); });
    if (!result) { return result; }

    RayTracingAccelerationStructureProperties rtasProperties;
    result = device_->queryRayTracingAccelerationStructureProperties()
        .transform([&](auto value) { rtasProperties = std::move(value); });
    if (!result) { return result; }

    std::unique_ptr<Buffer> nextScratch;
    result = createNamedBuffer(
        *device_,
        BufferDesc{
            .size = tlasSizes.buildScratchSize + rtasProperties.scratchAlignment - 1u,
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
        },
        nextScratch,
        log,
        "MeshletStreamRuntime TLAS scratch (assembly grown)");
    if (!result) { return result; }

    std::unique_ptr<RayTracingAccelerationStructure> nextTlas;
    result = device_->createRayTracingAccelerationStructure(RayTracingAccelerationStructureDesc{
        .type = RayTracingAccelerationStructureType::TopLevel,
        .buildFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
        .size = tlasSizes.accelerationStructureSize,
    }).transform([&](auto value) { nextTlas = std::move(value); });
    if (!result) { return result; }

    ResourceLease nextLease;
    result = allocateAndWriteBuffer(*registry_, *nextInstBuf, nextLease, log, "meshlet stream TLAS instances");
    if (!result) { return result; }

    if (tlasInstanceBuffer_) { retiredTlasBuffers_.push_back(std::move(tlasInstanceBuffer_)); }
    if (tlasScratchBuffer_) { retiredTlasBuffers_.push_back(std::move(tlasScratchBuffer_)); }
    if (tlas_) { retiredTlas_.push_back(std::move(tlas_)); }
    if (tlasInstanceHandle_.valid()) { retiredTlasLeases_.push_back(std::move(tlasInstanceHandle_)); }

    tlasInstanceBuffer_ = std::move(nextInstBuf);
    tlasScratchBuffer_ = std::move(nextScratch);
    tlas_ = std::move(nextTlas);
    tlasInstanceHandle_ = std::move(nextLease);
    tlasInstanceBufferState_ = ResourceState::Undefined;
    tlasInstanceCapacity_ = nextCap;
    tlasBuilt_ = false;
    if (assemblyRayShadowCache_) { assemblyRayShadowCache_->tlasValid = false; }
    *compactTlasVisRevision_ = UINT64_MAX;
    return {};
}

Result<> MeshletStreamRuntime::cmdBuildAssemblyExpandedInstances(CommandBuffer& commands)
{
    if (!streamAssemblyView_.valid() || streamAssemblyView_.slots == nullptr || streamAssemblyView_.slotCount == 0u) {
        return {};
    }
    if (!assemblyRayShadow_) {
        std::string initLog;
        auto builder = std::make_shared<StreamAssemblyRayShadow>();
        if (auto r = builder->initialize(*device_, registry_, initLog); !r) {
            spdlog::error("[MeshletStreamRuntime] StreamAssemblyRayShadow initialize failed: {}", initLog);
            return r;
        }
        assemblyRayShadow_ = std::move(builder);
    }
    if (auto* recording = RenderFrameContext::from(commands)) { recording->retain(assemblyRayShadow_); }
    std::string log;
    auto result = assemblyRayShadow_->recordBuildExpandedInstances(commands, {
        .staticInstances = instanceBuffer_.get(),
        .primitives = primitiveBuffer_.get(),
        .staticInstancesHandle = instanceHandle_.shaderIndex(),
        .primitivesHandle = primitiveHandle_.shaderIndex(),
        .staticInstanceCount = asset_.instanceCount(),
        .primitiveCount = asset_.primitiveCount(),
        .assembly = streamAssemblyView_,
    }, log);
    if (!result) { spdlog::error("[MeshletStreamRuntime] Build assembly expanded instances failed: {}", log); }
    return result;
}

Result<> MeshletStreamRuntime::cmdEmitAssemblyTlasInstances(CommandBuffer& commands)
{
    if (!clusterRtxEnabled_ || !assemblyRayShadow_ || !streamAssemblyView_.valid() ||
        streamAssemblyView_.slots == nullptr || streamAssemblyView_.slotCount == 0u) {
        return {};
    }
    if (auto* recording = RenderFrameContext::from(commands)) { recording->retain(assemblyRayShadow_); }
    std::string log;
    auto result = assemblyRayShadow_->recordEmitTLASInstances(commands, {
        .fallbackBlasAddresses = fallbackBlasAddressBuffer_.get(),
        .tlasInstances = tlasInstanceBuffer_.get(),
        .fallbackBlasAddressesHandle = fallbackBlasAddressHandle_.shaderIndex(),
        .gpuSceneInstancesHandle = gpuSceneInstanceHandle_.valid() ? gpuSceneInstanceHandle_.shaderIndex() : UINT32_MAX,
        .tlasInstancesHandle = tlasInstanceHandle_.shaderIndex(),
        .staticInstanceCount = asset_.instanceCount(),
        .primitiveCount = asset_.primitiveCount(),
        .slotCount = streamAssemblyView_.slotCount,
    }, log);
    if (!result) { spdlog::error("[MeshletStreamRuntime] Emit assembly TLAS instances failed: {}", log); }
    return result;
}

void MeshletStreamRuntime::setStreamVoxelView(const StreamVoxelBindingView& view)
{
    const bool changed =
        view.clusters != streamVoxelView_.clusters ||
        view.bricks != streamVoxelView_.bricks ||
        view.attributes != streamVoxelView_.attributes ||
        view.coverage != streamVoxelView_.coverage ||
        view.instances != streamVoxelView_.instances ||
        view.clusterCount != streamVoxelView_.clusterCount ||
        view.brickCount != streamVoxelView_.brickCount ||
        view.attributeCount != streamVoxelView_.attributeCount ||
        view.instanceCount != streamVoxelView_.instanceCount ||
        view.revision != streamVoxelView_.revision ||
        view.definitionsRevision != streamVoxelView_.definitionsRevision;
    streamVoxelView_ = view;
    if (changed) {
        ++streamVoxelRevision_;
        rebuildShadowTrianglePageMask();
        if (quiescentCutState_) {
            quiescentCutState_->invalidate();
        }
        if (clusterRtxEnabled_) {
            topLevelBuildPending_ = true;
        }
    }
}

Result<> MeshletStreamRuntime::ensureVoxelRasterizer()
{
    if (voxelRasterizer_) { return {}; }
    if (device_ == nullptr || registry_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    std::string initLog;
    auto rasterizer = std::make_shared<StreamVoxelRasterizer>();
    if (auto r = rasterizer->initialize(*device_, registry_, 3145728u, 32768u, initLog); !r) {
        spdlog::error("[MeshletStreamRuntime] StreamVoxelRasterizer initialize failed: {}", initLog);
        return r;
    }
    voxelRasterizer_ = std::move(rasterizer);
    return {};
}

Result<> MeshletStreamRuntime::cmdRasterizeVoxels(
    CommandBuffer& commandBuffer,
    Buffer& pixelBuffer,
    Buffer* viewConstantsBuffer,
    uint32_t width,
    uint32_t height,
    Buffer* hzbBuffer,
    uint32_t hzbMipCount)
{
    if (!ready() || !streamVoxelView_.hasDefinitions()) {
        return {};
    }
    const bool hasAssemblyProxies = streamAssemblyView_.valid();
    if (!streamVoxelView_.valid() && !hasAssemblyProxies) {
        return {};
    }
    if (auto r = ensureVoxelRasterizer(); !r) { return r; }
    if (auto* recording = RenderFrameContext::from(commandBuffer)) {
        recording->retain(voxelRasterizer_);
    }
    Buffer* effectiveView = viewConstantsBuffer != nullptr
        ? viewConstantsBuffer
        : fallbackViewConstantsBuffer_.get();
    if (effectiveView == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    std::string log;
    auto result = voxelRasterizer_->recordRasterize(commandBuffer, {
        .pixelBuffer = &pixelBuffer,
        .viewConstantsBuffer = effectiveView,
        .hzbBuffer = hzbBuffer,
        .width = width,
        .height = height,
        .hzbMipCount = hzbMipCount,
        .voxel = streamVoxelView_,
        .hasAssemblyVoxelProxies = hasAssemblyProxies,
    }, log);
    if (!result) {
        spdlog::error("[MeshletStreamRuntime] StreamVoxelRasterizer failed: {}", log);
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdRecomputeTangents(CommandBuffer& commandBuffer)
{
    if (!ready() || !streamSkinningView_.valid() || !streamSkinningView_.hasRecomputeTangents) {
        return {};
    }
    const uint32_t recordCap = visibleClusterCapacity();
    if (recordCap == 0u || visibleClusterBuffer_ == nullptr || activeHeaderBuffer_ == nullptr ||
        activeGroupBuffer_ == nullptr || pageBuffer_ == nullptr || pageTableBuffer_ == nullptr ||
        paramsBuffer_ == nullptr) {
        return {};
    }
    if (!recomputeTangents_) {
        std::string initLog;
        auto recompute = std::make_shared<StreamRecomputeTangents>();
        if (auto r = recompute->initialize(*device_, registry_, 16384u, 1048576u, 262144u, initLog); !r) {
            spdlog::error("[MeshletStreamRuntime] StreamRecomputeTangents initialize failed: {}", initLog);
            return r;
        }
        recomputeTangents_ = std::move(recompute);
    }
    if (auto* recording = RenderFrameContext::from(commandBuffer)) {
        recording->retain(recomputeTangents_);
    }
    std::string log;
    auto result = recomputeTangents_->recordRecompute(commandBuffer, {
        .visibleRecords = visibleClusterBuffer_.get(),
        .activeHeader = activeHeaderBuffer_.get(),
        .activeGroups = activeGroupBuffer_.get(),
        .pageBuffer = pageBuffer_.get(),
        .pageTable = pageTableBuffer_.get(),
        .streamParams = paramsBuffer_.get(),
        .skinning = streamSkinningView_,
        .visibleRecordCapacity = recordCap,
        .collectStats = true,
    }, log);
    if (!result) {
        spdlog::error("[MeshletStreamRuntime] StreamRecomputeTangents record failed: {}", log);
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdSplitAdaptivePatches(
    CommandBuffer& commandBuffer,
    const StreamPatchSplitInputs& overrides)
{
    Buffer* effectiveView = overrides.viewConstants != nullptr
        ? overrides.viewConstants
        : fallbackViewConstantsBuffer_.get();
    if (!ready() || overrides.tessellationBuffer == nullptr || effectiveView == nullptr) {
        return {};
    }
    const uint32_t recordCap = visibleClusterCapacity();
    if (recordCap == 0u || visibleClusterBuffer_ == nullptr || activeHeaderBuffer_ == nullptr ||
        activeGroupBuffer_ == nullptr || pageBuffer_ == nullptr || pageTableBuffer_ == nullptr ||
        paramsBuffer_ == nullptr) {
        return {};
    }
    if (!patchSplitter_) {
        std::string initLog;
        auto splitter = std::make_shared<StreamPatchSplitter>();
        if (auto r = splitter->initialize(*device_, registry_, 131072u, 262144u, 131072u, initLog); !r) {
            spdlog::error("[MeshletStreamRuntime] StreamPatchSplitter initialize failed: {}", initLog);
            return r;
        }
        patchSplitter_ = std::move(splitter);
    }
    if (auto* recording = RenderFrameContext::from(commandBuffer)) {
        recording->retain(patchSplitter_);
    }
    StreamPatchSplitInputs inputs = overrides;
    inputs.visibleRecords = visibleClusterBuffer_.get();
    inputs.activeHeader = activeHeaderBuffer_.get();
    inputs.activeGroups = activeGroupBuffer_.get();
    inputs.pageBuffer = pageBuffer_.get();
    inputs.pageTable = pageTableBuffer_.get();
    inputs.streamParams = paramsBuffer_.get();
    inputs.viewConstants = effectiveView;
    inputs.skinning = streamSkinningView_;
    inputs.visibleRecordCapacity = recordCap;
    std::string log;
    auto result = patchSplitter_->recordSplit(commandBuffer, inputs, log);
    if (!result) {
        spdlog::error("[MeshletStreamRuntime] StreamPatchSplitter record failed: {}", log);
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdRasterizeAdaptivePatches(
    CommandBuffer& commandBuffer,
    const StreamPatchDiceInputs& overrides)
{
    Buffer* effectiveView = overrides.viewConstants != nullptr
        ? overrides.viewConstants
        : fallbackViewConstantsBuffer_.get();
    if (!ready() || !patchSplitter_ || overrides.tessellationBuffer == nullptr || effectiveView == nullptr) {
        return {};
    }
    if (visibleClusterBuffer_ == nullptr || activeGroupBuffer_ == nullptr ||
        pageBuffer_ == nullptr || pageTableBuffer_ == nullptr || paramsBuffer_ == nullptr) {
        return {};
    }
    if (!patchDiceRasterizer_) {
        std::string initLog;
        auto rasterizer = std::make_shared<StreamPatchDiceRasterizer>();
        if (auto r = rasterizer->initialize(*device_, registry_, 262144u, initLog); !r) {
            spdlog::error("[MeshletStreamRuntime] StreamPatchDiceRasterizer initialize failed: {}", initLog);
            return r;
        }
        patchDiceRasterizer_ = std::move(rasterizer);
    }
    if (auto* recording = RenderFrameContext::from(commandBuffer)) {
        recording->retain(patchDiceRasterizer_);
    }
    StreamPatchDiceInputs inputs = overrides;
    inputs.visibleRecords = visibleClusterBuffer_.get();
    inputs.activeGroups = activeGroupBuffer_.get();
    inputs.pageBuffer = pageBuffer_.get();
    inputs.pageTable = pageTableBuffer_.get();
    inputs.streamParams = paramsBuffer_.get();
    inputs.viewConstants = effectiveView;
    inputs.visibleLeaves = patchSplitter_->visibleLeavesBuffer();
    inputs.splitStats = patchSplitter_->statsBuffer();
    inputs.skinning = streamSkinningView_;
    if (inputs.leafCapacity == 0u) {
        inputs.leafCapacity = 262144u;
    }
    std::string log;
    auto result = patchDiceRasterizer_->recordRasterize(commandBuffer, inputs, log);
    if (!result) {
        spdlog::error("[MeshletStreamRuntime] StreamPatchDiceRasterizer record failed: {}", log);
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdExpandAssemblies(CommandBuffer& commands)
{
    if (!streamAssemblyView_.valid()) {
        return {};
    }
    if (!assemblyExpander_) {
        std::string initLog;
        auto expander = std::make_shared<StreamAssemblyExpander>();
        if (auto r = expander->initialize(*device_, registry_, 131072u, initLog); !r) {
            spdlog::error("[MeshletStreamRuntime] Assembly expander initialize failed: {}", initLog);
            return r;
        }
        assemblyExpander_ = std::move(expander);
    }
    if (auto* recording = RenderFrameContext::from(commands)) { recording->retain(assemblyExpander_); }
    uint32_t voxelDynamicInstancesHandle = UINT32_MAX;
    uint32_t voxelStatsHandle = UINT32_MAX;
    uint32_t voxelDynamicInstanceCapacity = 0u;
    if (streamVoxelView_.hasDefinitions()) {
        if (auto r = ensureVoxelRasterizer(); !r) { return r; }
        if (auto* recording = RenderFrameContext::from(commands)) { recording->retain(voxelRasterizer_); }
        voxelDynamicInstancesHandle = voxelRasterizer_->dynamicInstancesHandle();
        voxelStatsHandle = voxelRasterizer_->proxyStatsHandle();
        voxelDynamicInstanceCapacity = voxelRasterizer_->dynamicInstanceCapacity();
    }
    std::string log;
    auto result = assemblyExpander_->record(commands, {
        .activeGroups = activeGroupBuffer_.get(),
        .activeHeader = activeHeaderBuffer_.get(),
        .drawIndirect = drawIndirectBuffer_.get(),
        .primitives = primitiveBuffer_.get(),
        .groups = groupBuffer_.get(),
        .pageTable = pageTableBuffer_.get(),
        .params = paramsBuffer_.get(),
        .activeGroupsHandle = activeGroupHandle_.shaderIndex(),
        .activeHeaderHandle = activeHeaderHandle_.shaderIndex(),
        .drawIndirectHandle = drawIndirectHandle_.shaderIndex(),
        .primitivesHandle = primitiveHandle_.shaderIndex(),
        .groupsHandle = groupHandle_.shaderIndex(),
        .pageTableHandle = pageTableHandle_.shaderIndex(),
        .paramsHandle = paramsHandle_.shaderIndex(),
        .pageRequestsHandle = requestHandle_.valid() ? requestHandle_.shaderIndex() : UINT32_MAX,
        .voxelDynamicInstancesHandle = voxelDynamicInstancesHandle,
        .voxelStatsHandle = voxelStatsHandle,
        .voxelDynamicInstanceCapacity = voxelDynamicInstanceCapacity,
        .voxelClusters = streamVoxelView_.hasDefinitions() ? streamVoxelView_.clusters : nullptr,
        .voxelClusterCount = streamVoxelView_.hasDefinitions() ? streamVoxelView_.clusterCount : 0u,
        .rasterBindingsHandle = (currentSlotRasterBindingsValid_ && lastValidRasterBindings_.hzbMipCount > 0u)
            ? rasterBindingsHandle_.shaderIndex()
            : UINT32_MAX,
        .assembly = streamAssemblyView_,
    }, log);
    if (!result) { spdlog::error("[MeshletStreamRuntime] Assembly expand failed: {}", log); }
    return result;
}

Result<> MeshletStreamRuntime::cmdExpandAssembliesLate(CommandBuffer& commands, bool publishDrawIndirect)
{
    if (!ready() || !streamAssemblyView_.valid() || !assemblyExpander_ ||
        !currentSlotRasterBindingsValid_ || currentFrameQuiescentCutReused_) {
        return {};
    }
    if (auto* recording = RenderFrameContext::from(commands)) {
        recording->retain(assemblyExpander_);
        if (voxelRasterizer_) { recording->retain(voxelRasterizer_); }
    }
    std::string log;
    auto result = assemblyExpander_->recordLateRecovery(commands, {
        .activeGroups = activeGroupBuffer_.get(),
        .activeHeader = activeHeaderBuffer_.get(),
        .drawIndirect = drawIndirectBuffer_.get(),
        .primitives = primitiveBuffer_.get(),
        .groups = groupBuffer_.get(),
        .pageTable = pageTableBuffer_.get(),
        .params = paramsBuffer_.get(),
        .activeGroupsHandle = activeGroupHandle_.shaderIndex(),
        .activeHeaderHandle = activeHeaderHandle_.shaderIndex(),
        .drawIndirectHandle = drawIndirectHandle_.shaderIndex(),
        .primitivesHandle = primitiveHandle_.shaderIndex(),
        .groupsHandle = groupHandle_.shaderIndex(),
        .pageTableHandle = pageTableHandle_.shaderIndex(),
        .paramsHandle = paramsHandle_.shaderIndex(),
        .pageRequestsHandle = requestHandle_.valid() ? requestHandle_.shaderIndex() : UINT32_MAX,
        .voxelDynamicInstancesHandle = voxelRasterizer_ ? voxelRasterizer_->dynamicInstancesHandle() : UINT32_MAX,
        .voxelStatsHandle = voxelRasterizer_ ? voxelRasterizer_->proxyStatsHandle() : UINT32_MAX,
        .voxelDynamicInstanceCapacity = voxelRasterizer_ ? voxelRasterizer_->dynamicInstanceCapacity() : 0u,
        .voxelClusters = streamVoxelView_.hasDefinitions() ? streamVoxelView_.clusters : nullptr,
        .voxelClusterCount = streamVoxelView_.hasDefinitions() ? streamVoxelView_.clusterCount : 0u,
        .rasterBindingsHandle = rasterBindingsHandle_.shaderIndex(),
        .assembly = streamAssemblyView_,
    }, publishDrawIndirect, log);
    if (!result) { spdlog::error("[MeshletStreamRuntime] Assembly late recovery failed: {}", log); }
    return result;
}

Result<> MeshletStreamRuntime::cmdBuildTopLevelAccelerationStructure(CommandBuffer& commands,
    const TraversalCheckpoint& checkpoint)
{
    if (!topLevelBuildPending_) { return {}; }
    if (activeTlasInstanceCount() > tlasInstanceCapacity_) {
        if (auto r = ensureTlasCapacity(activeTlasInstanceCount()); !r) { return r; }
    }
    if (!instanceBlasBuffer_ || !tlasInstanceBuffer_ || !tlasScratchBuffer_ || !tlas_) {
        return makeError(Error::InvalidArgument);
    }
    using namespace detail;
    using Access = RenderGraphResourceAccess;
    constexpr auto compute = RenderGraphPassKind::Compute;
    // Buffer allocations have no layouts. Declaring the producer frontier makes
    // input generation -> AS build and scratch/AS reuse ordinary graph hazards.
    const std::array resources{
        GraphAccessResource{RenderGraphResourceType::Buffer, ResourceState::General,
            resourceSyncScope(instanceBlasBufferState_, PipelineStageBits::AllCommands)},
        GraphAccessResource{RenderGraphResourceType::Buffer, ResourceState::General,
            resourceSyncScope(tlasInstanceBufferState_, PipelineStageBits::AllCommands)},
        GraphAccessResource{RenderGraphResourceType::Buffer, ResourceState::General,
            scopeForGraphAccess(Access::BufferAccelerationStructureScratchReadWrite, compute)},
        GraphAccessResource{RenderGraphResourceType::AccelerationStructure,
            tlasBuilt_ ? ResourceState::ShaderRead : ResourceState::Undefined,
            scopeForGraphAccess(Access::AccelerationStructureShaderRead, RenderGraphPassKind::Unsafe)},
    };
    const std::array passes{
        GraphAccessPass{0, {declaredGraphAccess(0, Access::BufferShaderRead, compute),
            declaredGraphAccess(1, Access::BufferStorageWrite, compute)}},
        GraphAccessPass{0, {declaredGraphAccess(1, Access::BufferAccelerationStructureBuildRead, compute),
            declaredGraphAccess(2, Access::BufferAccelerationStructureScratchReadWrite, compute),
            declaredGraphAccess(3, Access::AccelerationStructureBuildWrite, compute)}},
        GraphAccessPass{0, {declaredGraphAccess(3, Access::AccelerationStructureShaderRead,
            RenderGraphPassKind::Unsafe)}},
    };
    auto plan = buildGraphAccessPlan(resources, passes);
    if (!plan) { return makeError(plan.error()); }
    std::array<RenderGraphResource, 4> allocations;
    allocations[0].type = allocations[1].type = allocations[2].type = RenderGraphResourceType::Buffer;
    allocations[0].buffer = instanceBlasBuffer_.get();
    allocations[1].buffer = tlasInstanceBuffer_.get();
    allocations[2].buffer = tlasScratchBuffer_.get();
    for (size_t i = 0; i < 3; ++i) { allocations[i].bufferDesc = allocations[i].buffer->desc(); }
    allocations[3].type = RenderGraphResourceType::AccelerationStructure;
    allocations[3].accelerationStructure = tlas_.get();
    std::array<GraphAccessBinding, 4> bindings;
    for (size_t i = 0; i < bindings.size(); ++i) {
        auto binding = bindGraphAccessResource(allocations[i]);
        if (!binding) { return makeError(binding.error()); }
        bindings[i] = std::move(*binding);
    }
    if (checkpoint) { checkpoint("BeforeTlasInput"); }
    auto result = recordGraphAccessBarriers(commands, plan->passes[0], bindings);
    if (result) { result = buildTlasInstances(commands); }
    if (result && tessellation_) {
        if (checkpoint) { checkpoint("BeforeTessellationPublish"); }
        result = tessellation_->publish(commands);
        if (checkpoint) { checkpoint("AfterTessellationPublish"); }
    }
    if (result && clasSkinning_) {
        result = clasSkinning_->publish(commands);
    }
    if (result && streamAssemblyView_.valid() && streamAssemblyView_.slots != nullptr &&
        streamAssemblyView_.slotCount > 0u) {
        const uint32_t gpuSceneHandle = gpuSceneInstanceHandle_.valid() ? gpuSceneInstanceHandle_.shaderIndex() : UINT32_MAX;
        const bool animatedAsm = streamAssemblyView_.skinBoneCount != 0u;
        const bool expandedHit = !animatedAsm && assemblyRayShadow_ && assemblyRayShadowCache_ &&
            assemblyRayShadowCache_->expandedValid &&
            assemblyRayShadowCache_->assemblyRevision == streamAssemblyRevision_ &&
            assemblyRayShadowCache_->shadingRevision == shadingStateRevision_ &&
            assemblyRayShadowCache_->slotCount == streamAssemblyView_.slotCount;
        const bool tlasEmitHit = expandedHit && tlasBuilt_ &&
            assemblyRayShadowCache_->tlasValid &&
            assemblyRayShadowCache_->materialRevision == sceneMaterialRevision_ &&
            assemblyRayShadowCache_->contentRevision == instanceMetaContentRevision_ &&
            assemblyRayShadowCache_->tlasBuffer == tlasInstanceBuffer_.get() &&
            assemblyRayShadowCache_->tlasCapacity == tlasInstanceCapacity_ &&
            assemblyRayShadowCache_->gpuSceneHandle == gpuSceneHandle;
        if (tlasEmitHit) {
            if (auto* recording = RenderFrameContext::from(commands)) { recording->retain(assemblyRayShadow_); }
        } else {
            if (!expandedHit) {
                result = cmdBuildAssemblyExpandedInstances(commands);
            } else if (auto* recording = RenderFrameContext::from(commands)) {
                recording->retain(assemblyRayShadow_);
            }
            if (result) { result = cmdEmitAssemblyTlasInstances(commands); }
            if (result && !animatedAsm && assemblyRayShadowCache_) {
                auto cache = assemblyRayShadowCache_;
                const uint64_t asmRev = streamAssemblyRevision_;
                const uint64_t shadeRev = shadingStateRevision_;
                const uint64_t matRev = sceneMaterialRevision_;
                const uint64_t contentRev = instanceMetaContentRevision_;
                const uint32_t slots = streamAssemblyView_.slotCount;
                const uint32_t cap = tlasInstanceCapacity_;
                const Buffer* tlasBuf = tlasInstanceBuffer_.get();
                result = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                    [cache, asmRev, shadeRev, matRev, contentRev, slots, cap, tlasBuf, gpuSceneHandle]() {
                        cache->expandedValid = true;
                        cache->tlasValid = true;
                        cache->assemblyRevision = asmRev;
                        cache->shadingRevision = shadeRev;
                        cache->materialRevision = matRev;
                        cache->contentRevision = contentRev;
                        cache->slotCount = slots;
                        cache->tlasCapacity = cap;
                        cache->tlasBuffer = tlasBuf;
                        cache->gpuSceneHandle = gpuSceneHandle;
                    },
                    [cache]() { cache->expandedValid = false; cache->tlasValid = false; }));
            }
        }
    }
    const bool emitVoxelTlas = includeVoxelRayTracingInTlas_ &&
        (streamVoxelView_.valid() ||
            (streamVoxelView_.hasDefinitions() && streamAssemblyView_.valid() && voxelRasterizer_ != nullptr));
    if (result && (emitVoxelTlas || voxelRayTracing_ != nullptr)) {
        if (emitVoxelTlas && !voxelRayTracing_) {
            std::string voxelRtLog;
            auto voxelRt = std::make_shared<StreamVoxelRayTracing>();
            result = voxelRt->initialize(*device_, registry_, voxelRtLog);
            if (!result) {
                spdlog::error("[MeshletStreamRuntime] StreamVoxelRayTracing initialize failed: {}", voxelRtLog);
            } else {
                voxelRayTracing_ = std::move(voxelRt);
            }
        }
        if (result && voxelRayTracing_) {
            if (auto* recording = RenderFrameContext::from(commands)) {
                recording->retain(voxelRayTracing_);
            }
            const uint32_t asmSlots = (streamAssemblyView_.valid() && streamAssemblyView_.slots != nullptr)
                ? streamAssemblyView_.slotCount
                : 0u;
            const uint32_t voxelStaticCount = (emitVoxelTlas && streamVoxelView_.valid()) ? streamVoxelView_.instanceCount : 0u;
            const uint32_t voxelDynamicSlots = (emitVoxelTlas && streamVoxelView_.hasDefinitions() &&
                streamAssemblyView_.valid() && voxelRasterizer_ != nullptr)
                ? std::min(streamAssemblyView_.instanceCount, voxelRasterizer_->dynamicInstanceCapacity())
                : 0u;
            std::string voxelRtLog;
            result = voxelRayTracing_->recordBuildAndPublish(commands, {
                .voxel = emitVoxelTlas ? streamVoxelView_ : StreamVoxelBindingView{},
                .dynamicInstances = (emitVoxelTlas && voxelRasterizer_) ? voxelRasterizer_->dynamicInstancesBuffer() : nullptr,
                .voxelStats = (emitVoxelTlas && voxelRasterizer_) ? voxelRasterizer_->proxyStatsBuffer() : nullptr,
                .dynamicInstanceCapacity = (emitVoxelTlas && voxelRasterizer_) ? voxelRasterizer_->dynamicInstanceCapacity() : 0u,
                .tlasDynamicSlotCount = voxelDynamicSlots,
                .tlasInstances = tlasInstanceBuffer_.get(),
                .tlasInstancesHandle = tlasInstanceHandle_.valid() ? tlasInstanceHandle_.shaderIndex() : UINT32_MAX,
                .tlasStaticBaseOffset = asset_.instanceCount() + asmSlots,
                .tlasDynamicBaseOffset = asset_.instanceCount() + asmSlots + voxelStaticCount,
                .tlasInstanceMask = kMeshletStreamTLASMaskOpaque | kMeshletStreamTLASMaskCastShadow,
                .blasHeader = blasHeaderBuffer_.get(),
                .blasHeaderHandle = blasHeaderHandle_.valid() ? blasHeaderHandle_.shaderIndex() : UINT32_MAX,
                .streamVoxelRevision = streamVoxelRevision_,
            }, voxelRtLog);
            if (!result) {
                spdlog::error("[MeshletStreamRuntime] StreamVoxelRayTracing build/publish failed: {}", voxelRtLog);
            }
        }
    }
    if (!result) { return result; }
    if (checkpoint) { checkpoint("BeforeTlasBuild"); }
    result = recordGraphAccessBarriers(commands, plan->passes[1], bindings);
    if (result) { result = cmdBuildTlas(commands); }
    if (result) { result = recordGraphAccessBarriers(commands, plan->passes[2], bindings); }
    if (!result) { return result; }
    instanceBlasBufferState_ = tlasInstanceBufferState_ = ResourceState::General;
    topLevelBuildPending_ = false;
    if (checkpoint) { checkpoint("AfterTlasBuild"); }
    return {};
}

Result<> MeshletStreamRuntime::cmdBuildPendingClas(CommandBuffer& commandBuffer,
    const TraversalCheckpoint& checkpoint)
{
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (!clasPool_) { return {}; }
    Result<> result;
    if (checkpoint) { checkpoint("BeforeStreamClasBuild"); }
    std::vector<MeshletStreamCLASPageBuild> clasBuilds;
    uint32_t clusterCount = 0;
    const size_t pendingCount = pendingClasPages_.size();
    // Visit only queued pages, with a bounded batch. No resident-set scan or I/O.
    for (size_t i = 0; i < pendingCount; ++i) {
        const uint32_t page = pendingClasPages_.front();
        if (residency_.pageResident(page)) {
            const uint32_t count = clasPool_->pageHasClas(page) || clasPool_->pageBuildPending(page)
                ? 0 : asset_.pages()[page].clusterCount;
            if (count > maxClasBuildClusters_ - clusterCount) { break; }
            const auto plan = pendingClasPlans_.find(page);
            // A retired CLAS may have expired between upload admission and completion.
            // Always retain an upload plan until the resident page is built.
            if (count && plan == pendingClasPlans_.end()) {
                spdlog::error("[MeshletStreamRuntime] Missing CLAS upload plan: page={} state={} frame={} pending={} geometryOffset={}",
                    page, static_cast<uint32_t>(residency_.pageState(page)), frameIndex_, pendingClasPages_.size(),
                    residency_.deviceOffsetForPage(page));
                return makeError(Error::Failure);
            }
            clasBuilds.push_back({.pageIndex = page, .deviceOffsetBytes = residency_.deviceOffsetForPage(page),
                .plan = plan != pendingClasPlans_.end() ? &plan->second : nullptr});
            clusterCount += count;
        } else {
            // This queue entry belongs to an old residency. A new upload may
            // already own a plan while waiting for completion. Drop only the
            // queue entry; beginFrame releases plans with their allocations.
            queuedClasPages_.erase(page);
        }
        pendingClasPages_.pop_front();
    }
    { // Pending size/move batches also need progress on frames without new pages.
        std::string clasLog;
        result = clasPool_->cmdBuildPages(commandBuffer, *pageBuffer_, clasBuilds, clasLog, nullptr, checkpoint);
        if (!result) {
            spdlog::error("[MeshletStreamRuntime] CLAS build failed: {}", clasLog);
            return result;
        }
        for (const auto& build : clasBuilds) {
            // Keep the source plan while a direct build is only recorded. A
            // cancelled frame must be able to rebuild rather than reuse an
            // address whose construction never reached the GPU.
            if (clasPool_->pageHasClas(build.pageIndex) && !clasPool_->pageBuildPending(build.pageIndex)) {
                pendingClasPlans_.erase(build.pageIndex);
                queuedClasPages_.erase(build.pageIndex);
            } else {
                pendingClasPages_.push_back(build.pageIndex);
            }
        }
    }
    if (!pendingDynamicClasPages_.empty()) {
        std::vector<MeshletStreamCLASPageBuild> dynamicBuilds;
        dynamicBuilds.reserve(pendingDynamicClasPages_.size());
        for (uint32_t page : pendingDynamicClasPages_) {
            if (!residency_.pageResident(page) || !clasPool_->pageHasClas(page) || clasPool_->pageBuildPending(page)) {
                continue;
            }
            auto it = dynamicClasPlanCache_.find(page);
            if (it == dynamicClasPlanCache_.end()) {
                MeshletStreamCLASPagePlan plan;
                std::string planErr;
                const bool built = buildMeshletStreamClasPagePlan(
                    asset_, page, page * asset_.maxPageClusters(), plan, planErr);
                if (!built) {
                    spdlog::warn("[MeshletStreamRuntime] Skipping dynamic CLAS plan for page {}: {}", page, planErr);
                    continue;
                }
                it = dynamicClasPlanCache_.emplace(page, std::move(plan)).first;
            }
            dynamicBuilds.push_back({
                .pageIndex = page,
                .deviceOffsetBytes = residency_.deviceOffsetForPage(page),
                .plan = &it->second,
            });
        }
        pendingDynamicClasPages_.clear();
        if (!dynamicBuilds.empty()) {
            std::string dynLog;
            result = clasPool_->cmdRebuildDynamicPages(commandBuffer, *pageBuffer_, dynamicBuilds, dynLog);
            if (!result) {
                spdlog::error("[MeshletStreamRuntime] Dynamic CLAS rebuild failed: {}", dynLog);
                return result;
            }
            pendingDynamicBlasRebuild_ = true;
            pendingDynamicFallbackBlasRebuild_ = true;
            if (!gpuFallbackPass_) {
                for (auto& fallback : fallbackBlasPrimitives_) {
                    fallback.built = false;
                    fallback.buildTransaction.reset();
                }
            }
        }
    }
    if (checkpoint) { checkpoint("AfterStreamClasBuild"); }
    if (!clusterRtxEnabled_) { return {}; }
    if (checkpoint) { checkpoint("BeforeFallbackBlas"); }
    result = cmdBuildFallbackBlas(commandBuffer);
    if (!result) {
        return result;
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdPostTraversal(CommandBuffer& commandBuffer)
{
    return ready() ? prepareImmutableMetadataRead(commandBuffer) : makeError(Error::InvalidArgument);
}

Result<> MeshletStreamRuntime::cmdEndFrame(CommandBuffer& commandBuffer, RequestReadbackSubmission* submitReadback)
{
    if (submitReadback) { *submitReadback = {}; }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (rasterSnapshotFrozen_) { return ready() ? Result<>{} : makeError(Error::InvalidArgument); }
    if (sourceResidencyFrozen_) { return copyRequestBufferForReadback(commandBuffer, submitReadback); }
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }
    if (currentFrameQuiescentCutReused_) {
        if (auto* frame = RenderFrameContext::from(commandBuffer); frame != nullptr && !requestReadbacks_.empty()) {
            RequestReadback* slot = nullptr;
            for (auto& candidate : requestReadbacks_) {
                if (!candidate.submission || candidate.submission->cancelled() ||
                    (candidate.submission->resolved() && candidate.completion.isSubmitted() && candidate.completion.isComplete())) {
                    if (!slot || candidate.frame < slot->frame) { slot = &candidate; }
                }
            }
            if (slot != nullptr && slot->buffer != nullptr) {
                if (void* mapped = slot->buffer->map()) {
                    const uint64_t totalBytes = slot->buffer->desc().size;
                    const uint64_t blasHeaderOffset = totalBytes - sizeof(MeshletStreamGPUBLASHeader);
                    const uint64_t demandBytes = kMeshletStreamDemandStatsWords * sizeof(uint32_t);
                    const uint64_t demandOffset = blasHeaderOffset - demandBytes;
                    const uint64_t allocatorOffset = demandOffset - sizeof(recentBlasAllocatorState_);
                    StreamRequestBufferHeader header{};
                    header.maxLoadRequests = maxGpuPageRequests_;
                    header.maxUnloadRequests = maxGpuPageUnloadRequests_;
                    header.frameIndex = frameIndex_;
                    std::memcpy(mapped, &header, sizeof(header));
                    if (distributedPageDemand_ || lodTransitionTelemetry_) {
                        std::memcpy(static_cast<uint8_t*>(mapped) + demandOffset,
                            recentDemandStats_.data(), demandBytes);
                    }
                    if (clusterRtxEnabled_) {
                        std::memcpy(static_cast<uint8_t*>(mapped) + blasHeaderOffset,
                            &recentBlasHeader_, sizeof(MeshletStreamGPUBLASHeader));
                        if (gpuBlasAllocator_) {
                            std::memcpy(static_cast<uint8_t*>(mapped) + allocatorOffset,
                                recentBlasAllocatorState_.data(), sizeof(recentBlasAllocatorState_));
                        }
                    }
                    slot->buffer->flush({0, totalBytes});
                    slot->buffer->unmap();
                    auto transaction = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
                    if (auto added = commandBuffer.addSubmissionTransaction(transaction); !added) { return added; }
                    slot->submission = std::move(transaction);
                    slot->completion = frame->completion();
                    slot->frame = frameIndex_;
                }
            }
        }
        return {};
    }

    Result<> result;
    if (screenSpacePagePriority_) {
        // copyRequestBufferForReadback immediately transitions requestBuffer_ from Compute -> Transfer.
        result = dispatchTraversal(commandBuffer, maxGpuPageRequests_, 3u, SyncScope{});
        if (!result) { return result; }
    }
    result = copyRequestBufferForReadback(commandBuffer, submitReadback);
    if (!result) {
        return result;
    }

    if (currentFrameUploadCount_ > 0 && pageBufferState_ != ResourceState::TransferDestination) {
        const PipelineStageBits pageStages = streamShaderStages(commandBuffer) |
            (clasPool_ != nullptr ? PipelineStageBits::AccelerationStructureBuild : PipelineStageBits::None);
        const BufferBarrierDesc barrier{
            .buffer = pageBuffer_.get(),
            .before = narrowStateScope(pageBufferState_, pageStages),
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {.offset = 0, .size = pageBuffer_->desc().size},
        };
        if (auto commandResult = commandBuffer.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
        pageBufferState_ = ResourceState::TransferDestination;
    }
    return {};
}

MeshletStreamUserPush MeshletStreamRuntime::userPush() const
{
    return MeshletStreamUserPush{
        .pageBuffer = pageHandle_.shaderIndex(),
        .activeGroupBuffer = activeGroupHandle_.shaderIndex(),
        .pageTableBuffer = pageTableHandle_.shaderIndex(),
        .paramsBuffer = paramsHandle_.shaderIndex(),
        .requestBuffer = requestHandle_.shaderIndex(),
        .residentPageBuffer = !residentPageFrames_.empty()
            ? residentPageFrames_[frameIndex_ % residentPageFrames_.size()].handle.shaderIndex()
            : 0u,
        .updateBuffer = updatePass_ != nullptr ? updatePass_->updateHandle().shaderIndex() : 0u,
        .activeHeaderBuffer = activeHeaderHandle_.shaderIndex(),
        .instanceBuffer = instanceHandle_.shaderIndex(),
        .primitiveBuffer = primitiveHandle_.shaderIndex(),
        .lodLevelBuffer = lodLevelHandle_.shaderIndex(),
        .groupBuffer = groupHandle_.shaderIndex(),
        .nodeBuffer = nodeHandle_.shaderIndex(),
        .drawIndirectBuffer = drawIndirectHandle_.shaderIndex(),
        .traversalHeaderBuffer = traversalHeaderHandle_.shaderIndex(),
        .traversalWorkBuffer = traversalWorkHandle_.shaderIndex(),
        .clasAddressBuffer = clasAddressHandle_.valid() ? clasAddressHandle_.shaderIndex() : 0u,
        .clasPageTableBuffer = clasPageTableHandle_.valid() ? clasPageTableHandle_.shaderIndex() : 0u,
        .blasHeaderBuffer = blasHeaderHandle_.valid() ? blasHeaderHandle_.shaderIndex() : 0u,
        .instanceBlasBuffer = instanceBlasHandle_.valid() ? instanceBlasHandle_.shaderIndex() : 0u,
        .blasBuildInfoBuffer = blasBuildInfoHandle_.valid() ? blasBuildInfoHandle_.shaderIndex() : 0u,
        .blasClusterReferenceBuffer = blasClusterReferenceHandle_.valid()
            ? blasClusterReferenceHandle_.shaderIndex()
            : 0u,
        .fallbackBlasAddressBuffer = fallbackBlasAddressHandle_.valid()
            ? fallbackBlasAddressHandle_.shaderIndex()
            : 0u,
        .dynamicBlasAddressBuffer = dynamicBlasAddressHandle_.valid()
            ? dynamicBlasAddressHandle_.shaderIndex()
            : 0u,
        .tlasInstanceBuffer = tlasInstanceHandle_.valid() ? tlasInstanceHandle_.shaderIndex() : 0u,
        .rasterBindingsBuffer = rasterBindingsHandle_.shaderIndex(),
        .clasPublicationRevision = clasPool_ ? uint32_t(clasPool_->publicationRevision()) : 0u,
        .pageTableMutationSerial = pageTableMutationSerial_,
    };
}

void MeshletStreamRuntime::setSceneMaterialRevision(uint64_t revision)
{
    if (revision != sceneMaterialRevision_) {
        sceneMaterialRevision_ = revision;
        if (quiescentCutState_) {
            quiescentCutState_->invalidate();
        }
        if (assemblyRayShadowCache_) {
            assemblyRayShadowCache_->tlasValid = false;
        }
    }
}

Result<> MeshletStreamRuntime::updateRasterBindings(
    const MeshletStreamGPURasterBindings& bindings)
{
    if (rasterBindingsBuffer_ == nullptr || !visibleClusterHandle_.valid()) {
        return makeError(Error::InvalidArgument);
    }
    MeshletStreamGPURasterBindings resolved = bindings;
    if (hasDynamicGeometry_ && dynamicDisplacementBound_ > 0.0f) {
        resolved.displacementBound = std::max(resolved.displacementBound, dynamicDisplacementBound_);
    }
    lastRasterCullingFlags_ = resolved.cullingFlags;
    lastRasterDisplacementBound_ = resolved.displacementBound;
    lastRasterHzbValid_ = resolved.hzbValid;
    resolved.visibleClusterBuffer = visibleClusterHandle_.shaderIndex();
    // Candidate IDs share the completion-tracked upload slot with these bindings.
    // Global and Stream instance indices stay stable when scene visibility changes.
    resolved.candidateInstanceIdsBuffer = rasterInstanceCandidatesHandle_.shaderIndex();
    resolved.candidateInstanceCount = rasterInstanceCandidateCount();
    if (resolved.viewConstantsBuffer == UINT32_MAX && fallbackViewConstantsHandle_.valid()) {
        resolved.viewConstantsBuffer = fallbackViewConstantsHandle_.shaderIndex();
    }
    if (resolved.width > 0u && resolved.height > 0u) {
        lastValidRasterBindings_ = resolved;
        lastRasterWidth_ = resolved.width;
        lastRasterHeight_ = resolved.height;
        hasValidRasterBindings_ = true;
        currentSlotRasterBindingsValid_ = true;
    }
    if (!rasterInstanceCandidates_.empty()) {
        auto result = updateHostBuffer(*rasterInstanceCandidatesBuffer_,
            rasterInstanceCandidates_.data(), rasterInstanceCandidates_.size() * sizeof(uint32_t));
        if (!result) { return result; }
    }
    return updateHostBuffer(*rasterBindingsBuffer_, &resolved, sizeof(resolved));
}

Result<> MeshletStreamRuntime::cmdPrepareVisibility(CommandBuffer& commandBuffer)
{
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    std::array<BufferBarrierDesc, 2> barriers{};
    uint32_t count = 0;
    if (drawIndirectBufferState_ != ResourceState::IndirectArgument) {
        barriers[count++] = BufferBarrierDesc{
            .buffer = drawIndirectBuffer_.get(),
            .before = narrowStateScope(drawIndirectBufferState_, PipelineStageBits::ComputeShader),
            .after = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead},
            .range = {.offset = 0, .size = drawIndirectBuffer_->desc().size},
        };
        drawIndirectBufferState_ = ResourceState::IndirectArgument;
    }
    const PipelineStageBits rasterStages = streamRasterStages(commandBuffer);
    barriers[count++] = BufferBarrierDesc{
        .buffer = visibleClusterBuffer_.get(),
        .before = narrowStateScope(visibleClusterBufferState_, streamShaderStages(commandBuffer)),
        .after = {rasterStages, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        .range = {.offset = 0, .size = visibleClusterBuffer_->desc().size},
    };
    visibleClusterBufferState_ = ResourceState::General;
    if (auto commandResult = commandBuffer.synchronize({.buffers = {barriers.data(), count}}); !commandResult) { return commandResult; }
    return {};
}

Result<> MeshletStreamRuntime::cmdPrepareDeferred(CommandBuffer& commandBuffer)
{
    if (!ready()) {
        return makeError(Error::InvalidArgument);
    }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    const BufferBarrierDesc barrier{
        .buffer = visibleClusterBuffer_.get(),
        .before = {streamRasterStages(commandBuffer), AccessBits::ShaderWrite},
        .after = {streamShaderStages(commandBuffer), AccessBits::ShaderRead},
        .range = {.offset = 0, .size = visibleClusterBuffer_->desc().size},
    };
    if (auto commandResult = commandBuffer.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
    visibleClusterBufferState_ = ResourceState::ShaderRead;
    return {};
}

MeshletStreamShadowGeometryView MeshletStreamRuntime::shadowGeometryResources() const
{
    Buffer* effectiveInstances =
        (assemblyRayShadow_ && streamAssemblyView_.valid() && streamAssemblyView_.slotCount > 0u &&
         assemblyRayShadow_->expandedInstancesBuffer() != nullptr)
            ? assemblyRayShadow_->expandedInstancesBuffer()
            : instanceBuffer_.get();
    return {.instanceBuffer = effectiveInstances, .pageBuffer = pageBuffer_.get(),
        .pageTableBuffer = pageTableBuffer_.get(), .asset = &asset_,
        .pageBufferBytes = static_cast<uint32_t>(residency_.pageBufferSize()),
        .runtimeRenderNodeIndices = runtimeRenderNodeIndices_,
        .runtimeRenderNodeRevision = runtimeRenderNodeRevision_,
        .publishedRegionInstances = publishedRegionInstances_,
        .publishedRegionRevision = regionPublicationRevision_,
        .geometryRevision = shadowGeometryRevision_,
        .pageTableMutationSerial = shadowTrianglePageTableMutationSerial_,
        .instanceStateRevision = shadingStateRevision_,
        .skinning = streamSkinningView_,
        .skinningRevision = streamSkinningRevision_,
        .assembly = streamAssemblyView_,
        .assemblyRevision = streamAssemblyRevision_,
        .voxel = streamVoxelView_,
        .voxelDynamicInstancesBuffer = (voxelRasterizer_ && streamVoxelView_.hasDefinitions())
            ? voxelRasterizer_->dynamicInstancesBuffer()
            : nullptr,
        .voxelStatsBuffer = (voxelRasterizer_ && streamVoxelView_.hasDefinitions())
            ? voxelRasterizer_->proxyStatsBuffer()
            : nullptr,
        .voxelRevision = streamVoxelRevision_};
}

MeshletStreamRuntime::ShadowPageRequests MeshletStreamRuntime::requestShadowPages(
    std::span<const uint32_t> pageIndices)
{
    ShadowPageRequests result;
    // Refresh all resident readers before admitting requests that may trigger
    // budget eviction. The recording already owns their geometry-use fence.
    if (shadowPageRequestsEnabled()) {
        for (const uint32_t page : pageIndices) {
            if (residency_.pageResident(page)) { residency_.requestPage(page); }
        }
    }
    for (const uint32_t page : pageIndices) {
        if (residency_.pageResident(page)) { continue; }
        if (!shadowPageRequestsEnabled()) {
            ++result.blockedPages;
            continue;
        }
        // requestPage returns false for a newly queued upload as well as a
        // rejection. Allocation/state, rather than that bool, owns admission.
        residency_.requestPage(page);
        const bool admitted = residency_.pageAllocated(page) &&
            residency_.pageState(page) != MeshletStreamPageResidencyState::PendingUnload;
        result.requestedPages += admitted ? 1u : 0u;
        result.blockedPages += admitted ? 0u : 1u;
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdCollectShadowPageRequests(CommandBuffer& commandBuffer, Buffer& flags,
    uint32_t pageCount)
{
    auto* frame = RenderFrameContext::from(commandBuffer);
    if (!ready() || !frame || !frame->recording() || pageCount != asset_.pageCount()) {
        return makeError(Error::InvalidArgument);
    }
    if (!shadowPageRequestsEnabled() || pageCount == 0) { return {}; }
    const uint64_t bytes = uint64_t(pageCount) * sizeof(uint32_t);
    auto source = flags.slice({0, bytes});
    if (!source) { return std::unexpected(source.error()); }
    auto slot = std::find_if(shadowRequestReadbacks_.begin(), shadowRequestReadbacks_.end(), [](const auto& candidate) {
        // A cancelled recording can still own an accepted GPU prefix. Its
        // allocation becomes reusable only after that prefix has completed.
        return !candidate.submission || (candidate.submission->cancelled() && candidate.completion.isComplete());
    });
    if (slot == shadowRequestReadbacks_.end()) {
        auto buffer = device_->createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback, .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
        if (!buffer) { return std::unexpected(buffer.error()); }
        shadowRequestReadbacks_.push_back({.buffer = std::move(*buffer)});
        slot = std::prev(shadowRequestReadbacks_.end());
    }
    auto destination = slot->buffer->slice({0, bytes});
    if (!destination) { return std::unexpected(destination.error()); }
    const BufferBarrierDesc copyReady{.buffer = &flags,
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}, .range = {0, bytes}};
    if (auto result = commandBuffer.synchronize({.buffers = {&copyReady, 1}}); !result) { return result; }
    if (auto result = commandBuffer.copyBuffer(*source, *destination); !result) { return result; }
    const BufferBarrierDesc shaderReady{.buffer = &flags,
        .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}, .range = {0, bytes}};
    if (auto result = commandBuffer.synchronize({.buffers = {&shaderReady, 1}}); !result) { return result; }
    auto transaction = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
    if (auto result = commandBuffer.addSubmissionTransaction(transaction); !result) { return result; }
    slot->completion = frame->completion();
    slot->submission = std::move(transaction);
    return {};
}

Result<> MeshletStreamRuntime::cmdPrepareShadowGeometry(CommandBuffer& commandBuffer)
{
    if (!ready()) { return makeError(Error::InvalidArgument); }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    auto* frame = RenderFrameContext::from(commandBuffer);
    if (!frame || !frame->recording()) { return makeError(Error::InvalidArgument); }
    residency_.trackGeometryUse(frame->completion());
    for (const auto& lease : {pageHandle_, pageTableHandle_, instanceHandle_}) {
        if (auto result = registry_->retain(commandBuffer, lease); !result) { return result; }
    }
    if (auto result = transitionBuffer(commandBuffer, *pageBuffer_, pageBufferState_, ResourceState::ShaderRead);
        !result) { return result; }
    if (auto result = transitionBuffer(commandBuffer, *pageTableBuffer_, pageTableState_, ResourceState::ShaderRead);
        !result) { return result; }
    if (streamAssemblyView_.valid() && streamAssemblyView_.slots != nullptr && streamAssemblyView_.slotCount > 0u) {
        const bool animatedAsm = streamAssemblyView_.skinBoneCount != 0u;
        const bool expandedHit = !animatedAsm && assemblyRayShadow_ && assemblyRayShadowCache_ &&
            assemblyRayShadowCache_->expandedValid &&
            assemblyRayShadowCache_->assemblyRevision == streamAssemblyRevision_ &&
            assemblyRayShadowCache_->shadingRevision == shadingStateRevision_ &&
            assemblyRayShadowCache_->slotCount == streamAssemblyView_.slotCount;
        if (expandedHit) {
            frame->retain(assemblyRayShadow_);
            return {};
        }
        auto built = cmdBuildAssemblyExpandedInstances(commandBuffer);
        if (built && !animatedAsm && assemblyRayShadowCache_) {
            auto cache = assemblyRayShadowCache_;
            const uint64_t asmRev = streamAssemblyRevision_;
            const uint64_t shadeRev = shadingStateRevision_;
            const uint32_t slots = streamAssemblyView_.slotCount;
            built = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                [cache, asmRev, shadeRev, slots]() {
                    cache->expandedValid = true;
                    cache->assemblyRevision = asmRev;
                    cache->shadingRevision = shadeRev;
                    cache->slotCount = slots;
                },
                [cache]() { cache->expandedValid = false; cache->tlasValid = false; }));
        }
        return built;
    }
    return {};
}

MeshletStreamDeferredGPUResourcesView MeshletStreamRuntime::deferredGpuResources() const
{
    Buffer* effectiveInstances =
        (assemblyRayShadow_ && streamAssemblyView_.valid() && streamAssemblyView_.slotCount > 0u &&
         assemblyRayShadow_->expandedInstancesBuffer() != nullptr)
            ? assemblyRayShadow_->expandedInstancesBuffer()
            : instanceBuffer_.get();
    return MeshletStreamDeferredGPUResourcesView{
        .instanceBuffer = effectiveInstances,
        .pageBuffer = pageBuffer_.get(),
        .activeGroupBuffer = activeGroupBuffer_.get(),
        .pageTableBuffer = pageTableBuffer_.get(),
        .activeHeaderBuffer = activeHeaderBuffer_.get(),
        .paramsBuffer = paramsBuffer_.get(),
        .visibleClusterBuffer = visibleClusterBuffer_.get(),
        .visibleRecordCapacity = visibleClusterCapacity(),
        .accelerationStructure = accelerationStructure(),
        .shadingChangeBuffer = shadingChangeBuffer(),
        .skinning = streamSkinningView_,
        .assemblyTransformsBuffer = (assemblyExpander_ && streamAssemblyView_.valid())
            ? assemblyExpander_->runtimeTransformsBuffer()
            : nullptr,
        .voxel = streamVoxelView_,
        .voxelVisibleBricksBuffer = (voxelRasterizer_ && streamVoxelView_.hasDefinitions())
            ? voxelRasterizer_->visibleBricksBuffer()
            : nullptr,
        .voxelDynamicInstancesBuffer = (voxelRasterizer_ && streamVoxelView_.hasDefinitions())
            ? voxelRasterizer_->dynamicInstancesBuffer()
            : nullptr,
        .recomputeClusterOffsetsBuffer = (recomputeTangents_ && streamSkinningView_.valid() && streamSkinningView_.hasRecomputeTangents)
            ? recomputeTangents_->recordOffsetsBuffer()
            : nullptr,
        .recomputeNormalsBuffer = (recomputeTangents_ && streamSkinningView_.valid() && streamSkinningView_.hasRecomputeTangents)
            ? recomputeTangents_->recomputedNormalsBuffer()
            : nullptr,
    };
}

uint32_t MeshletStreamRuntime::visibleClusterCapacity() const
{
    if (maxActiveGroups_ == 0 || maxActiveGroupClusters_ == 0) {
        return 0;
    }
    const uint64_t count = static_cast<uint64_t>(maxActiveGroups_) * maxActiveGroupClusters_;
    return visibilityRecordCapacityFitsId(count) ? static_cast<uint32_t>(count) : 0u;
}

uint32_t MeshletStreamRuntime::drawTaskCount() const
{
    const uint32_t clusterCapacity = visibleClusterCapacity();
    if (clusterCapacity == 0) {
        return 0;
    }
    const uint64_t count = static_cast<uint64_t>(clusterCapacity) *
        kMeshletStreamTriangleChunkCount;
    return count > std::numeric_limits<uint32_t>::max() ? 0u : static_cast<uint32_t>(count);
}

uint64_t MeshletStreamRuntime::shadingRevision() const
{
    // Physical CLAS publication/relocation only invalidates acceleration-structure
    // references. GPU cut changes invalidate shading in the frame they execute.
    return shadingStateRevision_;
}

void MeshletStreamRuntime::advancePageTableMutationSerial(bool mutatesShadowTrianglePage)
{
    // A recorded mutation may be cancelled or partially submitted. Never roll
    // back its serial: the next GPU cut must distinguish that recording too.
    if (++pageTableMutationSerial_ == 0u) {
        pageTableMutationSerial_ = 1;
        *blasCacheInitialized_ = false;
    }
    if (mutatesShadowTrianglePage) {
        if (++shadowTrianglePageTableMutationSerial_ == 0u) {
            shadowTrianglePageTableMutationSerial_ = 1;
        }
    }
}

void MeshletStreamRuntime::rebuildShadowTrianglePageMask()
{
    const uint32_t pageCount = asset_.pageCount();
    std::vector<uint8_t> nextMask(pageCount, 0u);
    const auto primitives = asset_.primitives();
    const auto markPrimitivePages = [&](uint32_t primitiveIndex) {
        if (primitiveIndex >= primitives.size()) { return; }
        const auto& primitive = primitives[primitiveIndex];
        const uint32_t begin = std::min(primitive.pageOffset, pageCount);
        const uint32_t end = std::min(begin + primitive.pageCount, pageCount);
        for (uint32_t page = begin; page < end; ++page) {
            nextMask[page] = 1u;
        }
    };
    for (const auto& instance : asset_.instances()) {
        if ((instance.visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u) { continue; }
        markPrimitivePages(instance.primitiveIndex);
    }
    if (streamAssemblyView_.valid() && !streamAssemblyView_.cpuShadowSlots.empty()) {
        const bool voxelDefinitionsReady = streamVoxelView_.hasDefinitions() &&
            streamAssemblyView_.assemblies != nullptr && streamAssemblyView_.instances != nullptr &&
            streamAssemblyView_.assemblyCount > 0u && streamAssemblyView_.instanceCount > 0u;
        for (const StreamAssemblyShadowSlot& slot : streamAssemblyView_.cpuShadowSlots) {
            if (voxelDefinitionsReady && slot.hasVoxelProxy) { continue; }
            markPrimitivePages(slot.primitiveIndex);
        }
    }
    if (nextMask != shadowTrianglePageMask_) {
        shadowTrianglePageMask_ = std::move(nextMask);
        if (++shadowTrianglePageTableMutationSerial_ == 0u) {
            shadowTrianglePageTableMutationSerial_ = 1;
        }
    }
}

void MeshletStreamRuntime::setShadowObservedPageMask(std::shared_ptr<const std::vector<uint8_t>> pageMask)
{
    if (shadowObservedPageMask_ == pageMask) { return; }
    shadowObservedPageMask_ = std::move(pageMask);
}

Result<> MeshletStreamRuntime::initializePageTableIfNeeded(CommandBuffer& commandBuffer)
{
    if (*pageTableInitialized_) {
        return {};
    }

    advancePageTableMutationSerial();
    Result<> result = updatePass_->initializePageTable(
        commandBuffer,
        userPush(),
        asset_.pageCount(),
        *pageTableBuffer_,
        pageTableState_);
    if (!result) {
        return result;
    }
    // Reconstruct CPU-confirmed state after an abandoned recording as well as
    // on first use. Capture only the shared validity flag, never a runtime pointer.
    result = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(nullptr,
        [valid = pageTableInitialized_, cache = sceneReadinessCache_] {
            *valid = false;
            cache->valid = false;
            cache->value.ready = false;
        }));
    if (!result) { return result; }
    residency_.rebuildPendingPatches();
    *pageTableInitialized_ = true;
    sceneReadinessCache_->valid = false;
    return {};
}

Result<> MeshletStreamRuntime::applyPageTablePatches(CommandBuffer& commandBuffer)
{
    std::vector<StreamPageTablePatch> patches;
    currentFrameOrderedUploadCount_ = residency_.buildOrderedUploadPatches(commandBuffer, patches);
    if (!patches.empty()) {
        const auto tracked = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(nullptr,
            [valid = pageTableInitialized_, cache = sceneReadinessCache_] {
                *valid = false;
                cache->valid = false;
                cache->value.ready = false;
            }));
        if (!tracked) { return tracked; }
        const auto& observedMask = (shadowObservedPageMask_ && !shadowObservedPageMask_->empty())
            ? *shadowObservedPageMask_ : shadowTrianglePageMask_;
        bool mutatesShadowTrianglePage = false;
        for (const StreamPageTablePatch& patch : patches) {
            if (patch.pageId >= observedMask.size() || observedMask[patch.pageId] != 0u) {
                mutatesShadowTrianglePage = true;
                break;
            }
        }
        advancePageTableMutationSerial(mutatesShadowTrianglePage);
    }
    Result<> result = updatePass_->apply(
        commandBuffer,
        userPush(),
        patches,
        maxUpdatePatches_,
        frameIndex_,
        *pageTableBuffer_,
        pageTableState_);
    if (!result) {
        return result;
    }
    residency_.clearPendingPatches();
    return {};
}

Result<> MeshletStreamRuntime::clearRequestBuffer(CommandBuffer& commandBuffer)
{
    const StreamRequestBufferHeader clearHeader{
        .maxLoadRequests = maxGpuPageRequests_,
        .maxUnloadRequests = maxGpuPageUnloadRequests_,
        .frameIndex = frameIndex_,
        .loadPriorityOffset = screenSpacePagePriority_
            ? kStreamRequestHeaderWordCount + maxGpuPageRequests_ + maxGpuPageUnloadRequests_ : 0u,
        .priorityTableOffset = screenSpacePagePriority_
            ? kStreamRequestHeaderWordCount + 2u * maxGpuPageRequests_ + maxGpuPageUnloadRequests_ : 0u,
        .prefetchRequestLimit = prefetchPages_ ? std::min(maxGpuPageRequests_ / 4u, residency_.availablePrefetchRequests()) : 0u,
    };
    Result<> result = updateHostBuffer(*requestClearBuffer_, &clearHeader, sizeof(clearHeader));
    if (!result) {
        return result;
    }

    if (requestBufferState_ != ResourceState::TransferDestination) {
        const BufferBarrierDesc preClear{
            .buffer = requestBuffer_.get(),
            .before = narrowStateScope(requestBufferState_, streamRasterStages(commandBuffer)),
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {.offset = 0, .size = requestBuffer_->desc().size},
        };
        if (auto commandResult = commandBuffer.synchronize({.buffers = {&preClear, 1}}); !commandResult) { return commandResult; }
        requestBufferState_ = ResourceState::TransferDestination;
    }
    {
        auto sourceSlice = requestClearBuffer_.get()->slice({0, sizeof(StreamRequestBufferHeader)});
        if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
        auto destinationSlice = requestBuffer_.get()->slice({0, sizeof(StreamRequestBufferHeader)});
        if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
        if (auto commandResult = commandBuffer.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return commandResult; }
    }
    {
        const BufferBarrierDesc postClear{
            .buffer = requestBuffer_.get(),
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
            .range = {.offset = 0, .size = requestBuffer_->desc().size},
        };
        if (auto commandResult = commandBuffer.synchronize({.buffers = {&postClear, 1}}); !commandResult) { return commandResult; }
        requestBufferState_ = ResourceState::General;
    }
    return {};
}

Result<> MeshletStreamRuntime::copyRequestBufferForReadback(
    CommandBuffer& commandBuffer, RequestReadbackSubmission* submitReadback)
{
    if (requestReadbacks_.empty() || requestReadbacks_.front().buffer == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    Buffer* readback = requestReadbacks_.front().buffer.get();
    auto* frame = RenderFrameContext::from(commandBuffer);
    RequestReadback* slot = nullptr;
    const bool async = frame && requestCopyQueue_ && submitReadback;
    if (frame) {
        for (auto& candidate : requestReadbacks_) {
            if (!candidate.submission || candidate.submission->cancelled() ||
                (candidate.submission->resolved() && candidate.completion.isSubmitted() && candidate.completion.isComplete())) {
                if (!slot || candidate.frame < slot->frame) { slot = &candidate; }
            }
        }
        // Bounded backpressure: retain prior feedback rather than wait or race.
        if (!slot) { return {}; }
        auto transaction = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
        const auto result = commandBuffer.addSubmissionTransaction(transaction);
        if (!result) { return result; }
        slot->submission = std::move(transaction);
        slot->completion = async ? GPUCompletionPoint{} : frame->completion();
        slot->frame = frameIndex_;
        readback = slot->buffer.get();
    }
    // Coalesce all feedback readback transitions into one narrow Compute/PreRaster -> Transfer barrier.
    std::array<BufferBarrierDesc, 3> readbackBarriers{};
    uint32_t readbackBarrierCount = 0;
    const auto addReadbackBarrier = [&](Buffer* buffer, ResourceState& state, PipelineStageBits producerStages) {
        if (!buffer || state == ResourceState::TransferSource) { return; }
        readbackBarriers[readbackBarrierCount++] = BufferBarrierDesc{
            .buffer = buffer,
            .before = narrowStateScope(state, producerStages),
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
            .range = {.offset = 0, .size = buffer->desc().size},
        };
        state = ResourceState::TransferSource;
    };
    addReadbackBarrier(requestBuffer_.get(), requestBufferState_, streamRasterStages(commandBuffer));
    if (distributedPageDemand_ || lodTransitionTelemetry_) {
        addReadbackBarrier(demandBuffer_.get(), demandBufferState_, PipelineStageBits::ComputeShader);
    }
    if (clusterRtxEnabled_ && blasHeaderBuffer_) {
        addReadbackBarrier(blasHeaderBuffer_.get(), blasHeaderBufferState_, PipelineStageBits::ComputeShader);
    }
    if (readbackBarrierCount != 0) {
        if (auto commandResult = commandBuffer.synchronize({.buffers = {readbackBarriers.data(), readbackBarrierCount}}); !commandResult) { return commandResult; }
    }
    if (gpuBlasAllocator_) {
        if (auto result = gpuBlasAllocator_->barrier(commandBuffer, *gpuBlasAllocator_->state); !result) { return result; }
    }
    if (async) {
        requestReadbackValid_ = false;
        *submitReadback = [this, slot](const GPUCompletionPoint& producer) {
            return submitRequestReadback(*slot, producer);
        };
        return {};
    }
    auto result = recordRequestReadbackCopies(commandBuffer, *readback);
    if (result) { requestReadbackValid_ = frame == nullptr; }
    return result;
}

Result<> MeshletStreamRuntime::recordRequestReadbackCopies(CommandBuffer& commandBuffer, Buffer& readback)
{
    const auto copy = [&](Buffer& source, uint64_t destinationOffset, uint64_t size) -> Result<> {
        auto sourceSlice = source.slice({0, size});
        if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
        auto destinationSlice = readback.slice({destinationOffset, size});
        if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
        return commandBuffer.copyBuffer(*sourceSlice, *destinationSlice);
    };
    const uint64_t blasHeaderOffset = readback.desc().size - sizeof(MeshletStreamGPUBLASHeader);
    const uint64_t demandBytes = kMeshletStreamDemandStatsWords * sizeof(uint32_t);
    const uint64_t demandOffset = blasHeaderOffset - demandBytes;
    const uint64_t allocatorOffset = demandOffset - sizeof(recentBlasAllocatorState_);
    auto result = copy(*requestBuffer_, 0, allocatorOffset);
    if (!result) { return result; }
    if (distributedPageDemand_ || lodTransitionTelemetry_) {
        result = copy(*demandBuffer_, demandOffset, demandBytes);
        if (!result) { return result; }
    }
    if (clusterRtxEnabled_ && blasHeaderBuffer_) {
        result = copy(*blasHeaderBuffer_, blasHeaderOffset, sizeof(MeshletStreamGPUBLASHeader));
        if (!result) { return result; }
    }
    if (gpuBlasAllocator_) {
        result = copy(*gpuBlasAllocator_->state, allocatorOffset, sizeof(recentBlasAllocatorState_));
    }
    return result;
}

Result<> MeshletStreamRuntime::submitRequestReadback(RequestReadback& slot, const GPUCompletionPoint& producer)
{
    if (!producer.isSubmitted()) { return makeError(Error::InvalidArgument); }
    if (!slot.copyRecording) {
        auto recording = std::make_unique<RequestReadbackRecording>();
        auto result = recording->commands.initialize(*device_, *requestCopyQueue_);
        if (!result) {
            slot.submission.reset();
            return result;
        }
        slot.copyRecording = std::move(recording);
    }
    auto& recording = *slot.copyRecording;
    auto result = recording.commands.reset();
    if (result) { result = recording.frame.begin(slot.frame, 0); }
    if (result) { result = recording.frame.addDependency(producer); }
    if (result) {
        auto prepared = recording.commands.prepare(recording.frame);
        if (!prepared) {
            result = std::unexpected(prepared.error());
        } else {
            CommandBuffer* commands = *prepared;
            commands->beginDebugLabel({.name = "Meshlet feedback readback"});
            result = recordRequestReadbackCopies(*commands, *slot.buffer);
            const BufferBarrierDesc hostRead{
                .buffer = slot.buffer.get(),
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead},
            };
            if (result) { result = commands->synchronize({.buffers = {&hostRead, 1}}); }
            commands->endDebugLabel();
            if (result) { result = commands->end(); }
            if (result) {
                result = requestCopyTracker_.submit({.commandBuffers = {&commands, 1}}, recording.frame);
            }
        }
    }
    if (!result) { recording.frame.cancel(); }
    slot.completion = recording.frame.completion();
    if (slot.completion.isSubmitted()) {
        requestCopyCompletion_ = slot.completion;
    } else {
        slot.submission.reset();
    }
    return result;
}

Result<> MeshletStreamRuntime::ensureFrontierDiagnosticBuffers(const MeshletStreamFrameDesc& frame)
{
    if (!device_ || !registry_) { return {}; }
    if (frame.frontierTailDiagnostics && !frontierTailBuffer_) {
        const uint64_t words = kMeshletStreamFrontierTailHeaderWords +
            uint64_t(asset_.instanceCount()) * kMeshletStreamFrontierTailInstanceWords;
        std::string log;
        auto result = createNamedBuffer(*device_, BufferDesc{
            .size = std::max<uint64_t>(words, 1u) * sizeof(uint32_t),
            .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::Device,
        }, frontierTailBuffer_, log, "MeshletStreamRuntime frontier tail diagnostics");
        if (!result) {
            spdlog::error("[MeshletStreamRuntime] {}", log);
            return result;
        }
        result = allocateAndWriteBuffer(*registry_, *frontierTailBuffer_, frontierTailHandle_, log,
            "meshlet stream frontier tail diagnostics");
        if (!result) {
            frontierTailBuffer_.reset();
            spdlog::error("[MeshletStreamRuntime] {}", log);
            return result;
        }
        frontierTailBufferState_ = ResourceState::Undefined;
    }
    if (frame.persistentFrontierQueue && !frontierQueueBuffer_) {
        const uint32_t capacity = std::max<uint32_t>(asset_.instanceCount(), 1u);
        const uint64_t words = uint64_t(kMeshletStreamFrontierQueueHeaderWords) + uint64_t(capacity) * 2u;
        std::string log;
        auto result = createNamedBuffer(*device_, BufferDesc{
            .size = words * sizeof(uint32_t),
            .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::Device,
        }, frontierQueueBuffer_, log, "MeshletStreamRuntime persistent frontier queue");
        if (!result) {
            spdlog::error("[MeshletStreamRuntime] {}", log);
            return result;
        }
        result = allocateAndWriteBuffer(*registry_, *frontierQueueBuffer_, frontierQueueHandle_, log,
            "meshlet stream persistent frontier queue");
        if (!result) {
            frontierQueueBuffer_.reset();
            spdlog::error("[MeshletStreamRuntime] {}", log);
            return result;
        }
        frontierQueueCapacity_ = capacity;
        frontierQueueBufferState_ = ResourceState::Undefined;
    }
    return {};
}

Result<> MeshletStreamRuntime::updateParamsBuffer(const MeshletStreamFrameDesc& frame)
{
    MeshletStreamGPUParams params;
    const uint32_t width = std::max(frame.width, 1u);
    const uint32_t height = std::max(frame.height, 1u);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);

    params.culling.eye[0] = finiteOr(frame.camera.eye.x, 0.0f);
    params.culling.eye[1] = finiteOr(frame.camera.eye.y, 0.0f);
    params.culling.eye[2] = finiteOr(frame.camera.eye.z, 0.0f);
    params.culling.eye[3] = 1.0f;
    params.culling.center[0] = finiteOr(frame.camera.center.x, 0.0f);
    params.culling.center[1] = finiteOr(frame.camera.center.y, 0.0f);
    params.culling.center[2] = finiteOr(frame.camera.center.z, 0.0f);
    params.culling.center[3] = 1.0f;
    params.culling.upProjection[0] = finiteOr(frame.camera.up.x, 0.0f);
    params.culling.upProjection[1] = finiteOr(frame.camera.up.y, 0.0f);
    params.culling.upProjection[2] = finiteOr(frame.camera.up.z, 0.0f);
    params.culling.upProjection[3] = frame.camera.orthographic ? 1.0f : 0.0f;
    params.culling.viewport[0] = aspect;
    params.culling.viewport[1] = static_cast<float>(width);
    params.culling.viewport[2] = static_cast<float>(height);
    params.culling.viewport[3] = finiteOr(frame.camera.fovDegrees, 60.0f) * 0.017453292519943295f;
    params.culling.clipOrtho[0] = finiteOr(frame.camera.znear, 0.1f);
    params.culling.clipOrtho[1] = finiteOr(frame.camera.zfar, 1000.0f);
    params.culling.clipOrtho[2] = std::max(finiteOr(frame.camera.orthoHeight, 10.0f), 0.0001f);
    params.culling.clipOrtho[3] = 1.0f;
    params.clearColor[0] = 0.015f;
    params.clearColor[1] = 0.018f;
    params.clearColor[2] = 0.024f;
    params.clearColor[3] = 1.0f;
    params.debugColorMode = frame.debugColorMode;
    params.pageBufferBytes = static_cast<uint32_t>(residency_.maxResidentBytes());
    params.flags = kMeshletStreamParamEnableGpuUnloadRequests |
        (frame.enableGpuLodSelection ? kMeshletStreamParamEnableGpuLodSelection : 0u);
    params.drawTaskCount = drawTaskCount();
    params.frameIndex = frameIndex_ == 0 ? 1u : frameIndex_;
    params.activeGroupCount = maxActiveGroups_;
    params.maxActiveGroupClusters = maxActiveGroupClusters_;
    params.sceneInstanceCount = asset_.instanceCount();
    params.scenePrimitiveCount = asset_.primitiveCount();
    params.sceneLodLevelCount = asset_.lodLevelCount();
    params.scenePageCount = asset_.pageCount();
    params.selectedLodLevel = frame.enableGpuLodSelection
        ? kMeshletStreamNoDebugLODOverride
        : frame.selectedLodLevel;
    params.rayClasPageTableBuffer = clusterRtxEnabled_ && clasPageTableHandle_.valid()
        ? clasPageTableHandle_.shaderIndex() : UINT32_MAX;
    const float displayPixelError = std::clamp(finiteOr(frame.lodPixelError, 1.5f), 0.05f, 16.0f) *
        std::exp2(std::clamp(finiteOr(frame.lodBias, 0.0f), -4.0f, 4.0f));
    params.lodPixelError = meshletLodRenderPixelThreshold(displayPixelError, height, frame.displayHeight);
    params.rtOffscreenErrorScale = std::clamp(finiteOr(frame.rtOffscreenErrorScale, 2.0f), 1.0f, 16.0f);
    params.rtLodHysteresis = std::clamp(finiteOr(frame.rtLodHysteresis, 0.2f), 0.0f, 0.9f);
    params.rtLodFlags = clusterRtxEnabled_ ? 1u | (frame.preserveRasterLod ? 2u : 0u) : 0u;
    if (clusterRtxEnabled_ && previousFrameParamsValid_ &&
        (rtLodDisplayPixelError_ != displayPixelError ||
         previousFrameParams_.rtOffscreenErrorScale != params.rtOffscreenErrorScale ||
         previousFrameParams_.rtLodHysteresis != params.rtLodHysteresis ||
         previousFrameParams_.rtLodFlags != params.rtLodFlags ||
         ((previousFrameParams_.flags ^ params.flags) & kMeshletStreamParamEnableGpuLodSelection) != 0u ||
         previousFrameParams_.selectedLodLevel != params.selectedLodLevel)) {
        ++rtLodPolicyRevision_;
        if (rtLodPolicyRevision_ == 0) { rtLodPolicyRevision_ = 1; lodHistoryState_->invalidate(); }
    }
    rtLodDisplayPixelError_ = displayPixelError;
    params.rtLodPolicyRevision = rtLodPolicyRevision_;
    params.rtLodFrameToken = lodHistoryState_->frameToken;
    params.lodTopologyBuffer = lodTopologyHandle_.shaderIndex();
    params.lodStateBuffer = lodStateHandle_.shaderIndex();
    const uint64_t threshold = uint64_t(distributedDemandMinGroups_) +
        (currentFrameDistributedDemand_ ? 0u : distributedDemandMinGroups_ / 8u);
    currentFrameDistributedDemand_ = distributedPageDemand_ &&
        (distributedDemandMinGroups_ == 0 || recentDemandGroupTests_ == UINT32_MAX || recentDemandGroupTests_ >= threshold);
    params.demandBuffer = currentFrameDistributedDemand_ ? demandHandle_.shaderIndex() : UINT32_MAX;
    params.demandStatsBuffer = distributedPageDemand_ || lodTransitionTelemetry_ ? demandHandle_.shaderIndex() : UINT32_MAX;
    params.demandTaskOffset = demandTaskOffset_;
    params.demandInstanceOffsetsOffset = demandInstanceOffsetsOffset_;
    if (currentFrameDistributedDemand_) { params.flags |= kMeshletStreamParamSplitFrontier; }
    if (currentFrameDistributedDemand_ && frame.terminalMaskDiagnostics) {
        params.flags |= kMeshletStreamParamEnableTerminalMaskDiagnostics;
    }
    currentFrameFrontierTailDiagnostics_ = frame.frontierTailDiagnostics && frontierTailHandle_.valid();
    if (currentFrameFrontierTailDiagnostics_) {
        params.flags |= kMeshletStreamParamEnableFrontierTailDiagnostics;
        params.frontierTailBuffer = frontierTailHandle_.shaderIndex();
    }
    currentFramePersistentFrontierQueue_ = frame.persistentFrontierQueue &&
        currentFrameDistributedDemand_ && !lodTransitionTelemetry_ &&
        frontierQueueHandle_.valid() && frontierQueueCapacity_ != 0u;
    if (currentFramePersistentFrontierQueue_) {
        params.flags |= kMeshletStreamParamPersistentFrontierQueue;
        params.frontierQueueBuffer = frontierQueueHandle_.shaderIndex();
        params.frontierQueueCapacity = frontierQueueCapacity_;
    }
    currentFrameFrontierWave32_ = activeBuildPass_->supportsFrontier32();
    params.lodInstanceOffsetsOffset = lodInstanceOffsetsOffset_;
    params.sceneGroupCount = asset_.groupCount();
    params.maxPrimitiveGroupCount = maxPrimitiveGroupCount_;
    params.sceneNodeCount = asset_.nodeCount();
    params.traversalWorkerCount = traversalWorkerCount_;
    params.traversalWorkCapacity = traversalWorkCapacity_;
    params.blasClusterReferenceCapacity = blasClusterReferenceCapacity_;
    params.maxBlasClustersPerBuild = maxBlasClustersPerBuild_;
    const uint64_t blasStorageAddress = blasStorageBuffer_ ? blasStorageBuffer_->deviceAddress() : 0u;
    params.blasStorageAddressLow = static_cast<uint32_t>(blasStorageAddress);
    params.blasStorageAddressHigh = static_cast<uint32_t>(blasStorageAddress >> 32u);
    params.rtRepresentationBuffer = rtRepresentationHandle_.shaderIndex();
    params.rtRepresentationGroupBuffer = rtRepresentationGroupHandle_.shaderIndex();
    params.rtRepresentationHeaderBuffer = rtRepresentationHeaderHandle_.shaderIndex();
    params.rtRepresentationStateBuffer = rtRepresentationStateHandle_.shaderIndex();
    params.rtRepresentationMetadataBuffer = rtRepresentationMetadataHandle_.shaderIndex();
    params.rtRepresentationCacheBuffer = rtRepresentationCacheHandle_.shaderIndex();
    params.rtRepresentationCount = rtRepresentationCount_;
    params.rtRepresentationGroupCapacity = rtRepresentationGroupCapacity_;
    params.gpuSceneInstanceBufferIndexPlusOne = gpuSceneInstanceHandle_.valid() ? gpuSceneInstanceHandle_.shaderIndex() + 1u : 0u;
    const auto& renderCamera = frame.useSeparateRenderCamera ? frame.renderCamera : frame.camera;
    params.render.eye[0] = finiteOr(renderCamera.eye.x, 0.0f);
    params.render.eye[1] = finiteOr(renderCamera.eye.y, 0.0f);
    params.render.eye[2] = finiteOr(renderCamera.eye.z, 0.0f);
    params.render.eye[3] = finiteOr(frame.jitterX, 0.0f);
    params.render.center[0] = finiteOr(renderCamera.center.x, 0.0f);
    params.render.center[1] = finiteOr(renderCamera.center.y, 0.0f);
    params.render.center[2] = finiteOr(renderCamera.center.z, 0.0f);
    params.render.center[3] = finiteOr(frame.jitterY, 0.0f);
    params.render.upProjection[0] = finiteOr(renderCamera.up.x, 0.0f);
    params.render.upProjection[1] = finiteOr(renderCamera.up.y, 1.0f);
    params.render.upProjection[2] = finiteOr(renderCamera.up.z, 0.0f);
    params.render.upProjection[3] = renderCamera.orthographic ? 1.0f : 0.0f;
    std::copy_n(params.culling.viewport, 4, params.render.viewport);
    params.render.viewport[3] = finiteOr(renderCamera.fovDegrees, 60.0f) * 0.017453292519943295f;
    params.render.clipOrtho[0] = finiteOr(renderCamera.znear, 0.1f);
    params.render.clipOrtho[1] = finiteOr(renderCamera.zfar, 1000.0f);
    params.render.clipOrtho[2] = std::max(finiteOr(renderCamera.orthoHeight, 10.0f), 0.0001f);
    params.render.clipOrtho[3] = 1.0f;
    const MeshletStreamGPUParams& previous = previousFrameParamsValid_
        ? previousFrameParams_
        : params;
    params.previous = previous.culling;
    params.previousLodPixelError = previous.lodPixelError;
    const bool moved = !previousFrameParamsValid_ ||
        std::memcmp(&params.culling, &previous.culling, sizeof(params.culling)) != 0;
    const uint64_t now = meshletStreamTimeMicroseconds();
    const double deltaSeconds = previousPrefetchTime_ != 0 && now >= previousPrefetchTime_
        ? double(now - previousPrefetchTime_) * 1e-6 : 0;
    previousPrefetchTime_ = now;
    MeshletStreamPrefetchConfig forecastConfig;
    const double sceneRadius = std::max(double(finiteOr(drawBounds_.radius(), 1.f)), 0.001);
    forecastConfig.maxTranslationDistance = sceneRadius * 0.02;
    forecastConfig.teleportDistance = sceneRadius * 0.1;
    const MeshletStreamPrefetchCamera forecastCamera{
        .eye = {params.culling.eye[0], params.culling.eye[1], params.culling.eye[2]},
        .center = {params.culling.center[0], params.culling.center[1], params.culling.center[2]},
        .up = {params.culling.upProjection[0], params.culling.upProjection[1], params.culling.upProjection[2]},
        .fovDegrees = finiteOr(frame.camera.fovDegrees, 60.f),
        .orthoHeight = params.culling.clipOrtho[2], .orthographic = frame.camera.orthographic};
    prefetchForecast_ = prefetchPredictor_.update(forecastCamera, deltaSeconds,
        residency_.recentDemandLatency(now), !frame.enableGpuLodSelection, forecastConfig);
    const bool allPagesResident =
        residency_.stats(false).residentPageCount >= asset_.pageCount() &&
        (regionCount_ == 0 || wantedRegions_ == publishedRegions_);
    currentFramePrefetch_ = prefetchPages_ && frame.enableGpuLodSelection && !allPagesResident &&
        residency_.availablePrefetchRequests() != 0 &&
        (moved || recentGpuRequestCount_ != 0) &&
        residency_.canPrefetchPage(minPrefetchPageBytes_);
    params.prefetchParams[0] = 1.0625f;
    params.prefetchParams[1] = .95f;
    params.prefetchParams[2] = currentFramePrefetch_ ? 1.f : 0.f;
    params.prefetchParams[3] = predictivePrefetch_ && prefetchForecast_.active ? 1.f : 0.f;
    std::copy_n(prefetchForecast_.camera.eye.data(), 3u, params.prefetchEye);
    std::copy_n(prefetchForecast_.camera.center.data(), 3u, params.prefetchCenter);
    std::copy_n(prefetchForecast_.camera.up.data(), 3u, params.prefetchUp);
    if (lodTransitionTelemetry_ && !frame.freezeRasterSnapshot) {
        params.flags |= kMeshletStreamParamEnableLodTransitionTelemetry;
    }
    Result<> result = updateHostBuffer(*paramsBuffer_, &params, sizeof(params));
    if (result && fallbackViewConstantsBuffer_ != nullptr) {
        ViewConstants fallbackView;
        fallbackView.current = params.render;
        fallbackView.current.eye[3] = 0.0f;
        fallbackView.current.center[3] = 0.0f;
        fallbackView.jitter[0] = params.render.eye[3];
        fallbackView.jitter[1] = params.render.center[3];
        fallbackView.frame[0] = params.frameIndex;
        fallbackView.frame[2] = (params.render.eye[3] != 0.0f || params.render.center[3] != 0.0f) ? 1u : 0u;
        fallbackView.previous = fallbackView.current;
        populateViewConstantsBases(fallbackView);
        result = updateHostBuffer(*fallbackViewConstantsBuffer_, &fallbackView, sizeof(fallbackView));
    }
    if (result) {
        previousFrameParams_ = params;
        previousFrameParamsValid_ = true;
    }
    return result;
}

PipelineStageBits MeshletStreamRuntime::streamShaderStages(const CommandBuffer& commands) const
{
    PipelineStageBits stages = streamRasterStages(commands);
    if (hasFlag(commands.queueCapabilities(), QueueAccessBits::Graphics)) {
        stages = stages | PipelineStageBits::FragmentShader;
    }
    if (clusterRtxEnabled_ && device_ != nullptr && device_->capabilities().rayTracingPipeline) {
        stages = stages | PipelineStageBits::RayTracingShader;
    }
    return stages;
}

Result<> MeshletStreamRuntime::dispatchTraversal(
    CommandBuffer& commandBuffer,
    uint32_t threadCount,
    uint32_t traversalPhase,
    SyncScope trailingConsumer)
{
    if (traversalPass_ == nullptr || registry_ == nullptr || !traversalPass_->ready()) {
        return makeError(Error::InvalidArgument);
    }
    MeshletStreamUserPush push = userPush();
    push.traversalPhase = traversalPhase;
    push.activeBuildPhase = threadCount;
    return traversalPass_->dispatch(
        commandBuffer,
        *registry_->heap(),
        push,
        threadCount,
        *pageTableBuffer_,
        pageTableState_,
        *requestBuffer_,
        requestBufferState_,
        streamShaderStages(commandBuffer),
        trailingConsumer);
}

Result<> MeshletStreamRuntime::buildActiveTable(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint)
{
    if (activeBuildPass_ == nullptr || registry_ == nullptr || !activeBuildPass_->ready()) {
        return makeError(Error::InvalidArgument);
    }

    MeshletStreamUserPush push = userPush();
    // The diagnostic observation packs a 26-bit frame tag. Reset at its wrap,
    // once per 67 million frames, so an old unvisited group cannot alias history.
    const bool initializeState = !lodHistoryState_->initialized ||
        (lodTransitionTelemetry_ && (frameIndex_ & 0x03ffffffu) == 0u);
    const PipelineStageBits priorShaderStages = streamShaderStages(commandBuffer);
    const auto transitionMutableBuffers = [&](PipelineStageBits nextComputeStages) {
        std::array<BufferTransitionRef, 11> entries{{
            {activeGroupBuffer_.get(), &activeGroupBufferState_},
            {activeHeaderBuffer_.get(), &activeHeaderBufferState_},
            {pageTableBuffer_.get(), &pageTableState_},
            {requestBuffer_.get(), &requestBufferState_},
            {drawIndirectBuffer_.get(), &drawIndirectBufferState_},
            {traversalHeaderBuffer_.get(), &traversalHeaderBufferState_},
            {traversalWorkBuffer_.get(), &traversalWorkBufferState_},
            {lodStateBuffer_.get(), &lodStateBufferState_, true},
            {(distributedPageDemand_ || lodTransitionTelemetry_) ? demandBuffer_.get() : nullptr, &demandBufferState_, true},
            {currentFrameFrontierTailDiagnostics_ ? frontierTailBuffer_.get() : nullptr, &frontierTailBufferState_, true},
            {currentFramePersistentFrontierQueue_ ? frontierQueueBuffer_.get() : nullptr, &frontierQueueBufferState_, true},
        }};
        return transitionBuffers(commandBuffer, entries, ResourceState::General, false, nextComputeStages, priorShaderStages);
    };
    if (auto commandResult = transitionMutableBuffers(PipelineStageBits::ComputeShader); !commandResult) { return commandResult; }
    bool dispatchedPhase = false;
    const bool useCompactTraversal =
        currentSlotRasterBindingsValid_ &&
        rasterInstanceCandidates_.size() < asset_.instanceCount() &&
        !currentFramePersistentFrontierQueue_ &&
        !initializeState &&
        *compactTraversalVisRevision_ == sceneVisibilityRevision_ &&
        !rasterSnapshotFrozen_ &&
        !sourceResidencyFrozen_;
    const uint32_t instanceDispatchCount = useCompactTraversal
        ? rasterInstanceCandidateCount()
        : asset_.instanceCount();
    const auto dispatchPhase = [&](uint32_t phase, uint32_t threadCount, bool compactCandidates = false) {
        if (dispatchedPhase) {
            if (auto commandResult = recordMemoryBarrier(commandBuffer,
                {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite});
                !commandResult) { return commandResult; }
        }
        push.activeBuildPhase = phase;
        push.traversalPhase = compactCandidates ? 1u : 0u;
        Result<> result = activeBuildPass_->dispatch(
            commandBuffer, *registry_->heap(), push, threadCount,
            *activeGroupBuffer_, activeGroupBufferState_,
            *activeHeaderBuffer_, activeHeaderBufferState_,
            *pageTableBuffer_, pageTableState_, *requestBuffer_, requestBufferState_,
            *drawIndirectBuffer_, drawIndirectBufferState_,
            *traversalHeaderBuffer_, traversalHeaderBufferState_,
            *traversalWorkBuffer_, traversalWorkBufferState_, currentFrameFrontierWave32_, false);
        if (result) { dispatchedPhase = true; }
        return result;
    };
    if (initializeState) {
        // Recording changes resource state immediately, but only GPU submission
        // makes its contents initialized. Retry the clear after cancellation.
        const uint64_t generation = lodHistoryState_->beginInitialization();
        auto transaction = std::make_shared<SubmissionTransaction>(
            [state = lodHistoryState_, generation] { state->finishInitialization(generation, true); },
            [state = lodHistoryState_, generation] { state->finishInitialization(generation, false); });
        if (auto added = commandBuffer.addSubmissionTransaction(transaction); !added) { return added; }
        // Device allocations have undefined contents. Initialize once before
        // sparse clearing; subsequent frames touch only formerly active IDs.
        const Result<> result = dispatchPhase(kMeshletStreamActiveBuildInitializeLODStatePhase,
            static_cast<uint32_t>(lodStateBuffer_->desc().size / sizeof(uint32_t)));
        if (!result) { return result; }
    }
    uint32_t resetThreads = screenSpacePagePriority_ ? std::max(asset_.pageCount(), 1u) : 1u;
    if (currentFrameFrontierTailDiagnostics_ && frontierTailBuffer_ != nullptr) {
        const uint32_t tailWords = kMeshletStreamFrontierTailHeaderWords +
            asset_.instanceCount() * kMeshletStreamFrontierTailInstanceWords;
        resetThreads = std::max(resetThreads, tailWords);
    }
    if (currentFramePersistentFrontierQueue_ && frontierQueueBuffer_ != nullptr) {
        resetThreads = std::max(resetThreads, kMeshletStreamFrontierQueueHeaderWords);
    }
    auto result = dispatchPhase(kMeshletStreamActiveBuildResetPhase, resetThreads);
    if (!result) { return result; }
    if (checkpoint) { checkpoint("AfterStreamPriorityClear"); }
    if (currentFrameDistributedDemand_) {
        result = dispatchPhase(kMeshletStreamActiveBuildDemandResetPhase,
            static_cast<uint32_t>(demandBuffer_->desc().size / sizeof(uint32_t)));
        if (!result) { return result; }
        result = dispatchPhase(kMeshletStreamActiveBuildClearPhase, instanceDispatchCount, useCompactTraversal);
        if (!result) { return result; }
    }
    if (checkpoint) { checkpoint("AfterStreamStateClear"); }
    if (currentFrameDistributedDemand_) {
        result = dispatchPhase(kMeshletStreamActiveBuildDemandPhase, traversalWorkerCount_);
        if (!result) { return result; }
    }
    if (checkpoint) { checkpoint("AfterStreamDemand"); }
    // Prefix budgets complete per-instance cuts and publishes drawIndirect before
    // Emit writes activeGroups; no separate Finalize dispatch is needed.
    if (currentFramePersistentFrontierQueue_) {
        const uint32_t persistentWorkers = std::min(kMeshletStreamPersistentFrontierWorkers,
            std::max(asset_.instanceCount(), 1u));
        result = dispatchPhase(kMeshletStreamActiveBuildPersistentFrontierPhase, persistentWorkers);
        if (!result) { return result; }
        if (maxPrimitiveGroupCount_ > kMeshletStreamFrontierHeavyGroupThreshold) {
            const uint32_t tileWorkers = std::min(kMeshletStreamPersistentFrontierWorkers,
                std::max(traversalWorkCapacity_, 1u));
            result = dispatchPhase(kMeshletStreamActiveBuildPersistentFrontierTilesPhase, tileWorkers);
            if (!result) { return result; }
            result = dispatchPhase(kMeshletStreamActiveBuildPersistentFrontierCompactPhase, persistentWorkers);
            if (!result) { return result; }
        }
        if (checkpoint) { checkpoint("AfterStreamFrontier"); }
        result = dispatchPhase(kMeshletStreamActiveBuildMaskPhase, persistentWorkers);
        if (!result) { return result; }
        if (checkpoint) { checkpoint("AfterStreamMask"); }
        result = dispatchPhase(kMeshletStreamActiveBuildPrefixPhase, 1u);
        if (!result) { return result; }
        if (checkpoint) { checkpoint("AfterStreamPrefix"); }
        result = dispatchPhase(kMeshletStreamActiveBuildEmitPhase, persistentWorkers);
        if (!result) { return result; }
        if (checkpoint) { checkpoint("AfterStreamEmit"); }
    } else {
        for (uint32_t phase : {kMeshletStreamActiveBuildFrontierPhase, kMeshletStreamActiveBuildMaskPhase,
                 kMeshletStreamActiveBuildPrefixPhase, kMeshletStreamActiveBuildEmitPhase}) {
            const bool perInstance = phase == kMeshletStreamActiveBuildFrontierPhase ||
                phase == kMeshletStreamActiveBuildMaskPhase || phase == kMeshletStreamActiveBuildEmitPhase;
            // Keep the original combined frontier for ordered demand and capacity
            // fallback; splitting its clear/mask without distributed work adds cost.
            if (phase != kMeshletStreamActiveBuildMaskPhase || currentFrameDistributedDemand_) {
                result = dispatchPhase(phase, perInstance ? instanceDispatchCount : 1u,
                    perInstance && useCompactTraversal);
                if (!result) { return result; }
            }
            if (checkpoint) {
                if (phase == kMeshletStreamActiveBuildFrontierPhase) { checkpoint("AfterStreamFrontier"); }
                if (phase == kMeshletStreamActiveBuildMaskPhase) { checkpoint("AfterStreamMask"); }
                if (phase == kMeshletStreamActiveBuildPrefixPhase) { checkpoint("AfterStreamPrefix"); }
                if (phase == kMeshletStreamActiveBuildEmitPhase) { checkpoint("AfterStreamEmit"); }
            }
        }
    }
    if (!useCompactTraversal && currentSlotRasterBindingsValid_ && !rasterSnapshotFrozen_ && !sourceResidencyFrozen_ &&
        !currentFramePersistentFrontierQueue_) {
        const uint64_t visRev = sceneVisibilityRevision_;
        if (auto added = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                [rev = compactTraversalVisRevision_, visRev]() { *rev = visRev; }, nullptr)); !added) {
            return added;
        }
    }
    if (currentFramePrefetch_) {
        const auto result = dispatchPhase(kMeshletStreamActiveBuildPrefetchPhase, instanceDispatchCount, useCompactTraversal);
        if (!result) { return result; }
    }
    if (checkpoint) { checkpoint("BeforeAssemblyExpand"); }
    if (streamAssemblyView_.valid()) {
        if (auto asmResult = cmdExpandAssemblies(commandBuffer); !asmResult) { return asmResult; }
        dispatchedPhase = true;
    }
    if (dispatchedPhase) {
        if (auto commandResult = recordMemoryBarrier(commandBuffer,
            {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            {priorShaderStages | PipelineStageBits::DrawIndirect,
             AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead});
            !commandResult) { return commandResult; }
    }
    if (checkpoint) { checkpoint("AfterStreamPrefetch"); }
    return {};
}

Result<> MeshletStreamRuntime::dispatchBlasPhase(CommandBuffer& commandBuffer, uint32_t phase,
    uint32_t threadCount, bool publicationWrapped, uint32_t sortParameters)
{
    MeshletStreamUserPush push = userPush();
    push.activeBuildPhase = phase;
    push.traversalPhase = (*blasCacheInitialized_ ? 0u : 1u) | (publicationWrapped ? 2u : 0u);
    if (rtIndirectArgsHandle_.valid()) {
        push.hybridQueueBuffer = rtIndirectArgsHandle_.shaderIndex();
    }
    const bool compactRtPhase =
        (phase == 21u || phase == 23u || phase == 24u || phase == 29u) &&
        currentSlotRasterBindingsValid_ &&
        rasterInstanceCandidates_.size() < asset_.instanceCount() &&
        *blasCacheInitialized_ &&
        *compactRtVisRevision_ == sceneVisibilityRevision_ &&
        !sourceResidencyFrozen_;
    if (compactRtPhase) {
        push.traversalPhase |= 4u;
        threadCount = rasterInstanceCandidateCount();
    }
    if (phase == 36u || phase == 37u) { push.traversalPhase = sortParameters; }
    const std::array<BufferTransitionRef, 5> rtRefs{{
        {rtRepresentationBuffer_.get(), &rtRepresentationBufferState_},
        {rtRepresentationGroupBuffer_.get(), &rtRepresentationGroupBufferState_},
        {rtRepresentationHeaderBuffer_.get(), &rtRepresentationHeaderBufferState_},
        {rtRepresentationStateBuffer_.get(), &rtRepresentationStateBufferState_},
        {rtRepresentationCacheBuffer_.get(), &rtRepresentationCacheBufferState_},
    }};
    if (auto result = transitionBuffers(commandBuffer, rtRefs, ResourceState::General, false,
            PipelineStageBits::ComputeShader); !result) { return result; }
    const bool indirect = (threadCount & 0x80000000u) != 0u && rtIndirectArgsBuffer_ != nullptr;
    Buffer& headerArgBuffer = indirect ? *rtIndirectArgsBuffer_ : *activeHeaderBuffer_;
    ResourceState& headerArgState = indirect ? rtIndirectArgsBufferState_ : activeHeaderBufferState_;
    return blasInputPass_->dispatch(
        commandBuffer,
        *registry_->heap(),
        push,
        threadCount,
        *activeGroupBuffer_,
        activeGroupBufferState_,
        headerArgBuffer,
        headerArgState,
        *blasHeaderBuffer_,
        blasHeaderBufferState_,
        *instanceBlasBuffer_,
        instanceBlasBufferState_,
        *blasBuildInfoBuffer_,
        blasBuildInfoBufferState_,
        *blasClusterReferenceBuffer_,
        blasClusterReferenceBufferState_,
        !indirect && (phase == 22u || phase == 25u || phase == 27u));
}

Result<> MeshletStreamRuntime::buildBlasInputs(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint)
{
    if (blasInputPass_ == nullptr ||
        !blasInputPass_->ready() ||
        registry_ == nullptr ||
        clasPool_ == nullptr ||
        blasHeaderBuffer_ == nullptr ||
        instanceBlasBuffer_ == nullptr ||
        blasBuildInfoBuffer_ == nullptr ||
        blasClusterReferenceBuffer_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    if (!rtIndirectArgsBuffer_ && device_ != nullptr) {
        std::string indirectLog;
        auto r = createNamedBuffer(*device_, BufferDesc{
            .size = 48u,
            .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        }, rtIndirectArgsBuffer_, indirectLog, "MeshletStreamRuntime RT indirect args");
        if (!r) { return r; }
        r = allocateAndWriteBuffer(*registry_, *rtIndirectArgsBuffer_, rtIndirectArgsHandle_, indirectLog,
            "meshlet stream RT indirect args");
        if (!r) { rtIndirectArgsBuffer_.reset(); return r; }
        rtIndirectArgsBufferState_ = ResourceState::Undefined;
    }
    if (rtIndirectArgsHandle_.valid()) {
        if (auto retained = registry_->retain(commandBuffer, rtIndirectArgsHandle_); !retained) { return retained; }
    }

    // A 32-bit page-generation wrap rebuilds physical references, while keeping
    // the prior semantic cut. Commit the epoch only when the recording is accepted.
    const auto publicationEpoch = static_cast<uint32_t>(clasPool_->publicationRevision() >> 32u);
    const bool publicationWrapped = publicationEpoch != *blasPublicationEpoch_ || pendingDynamicBlasRebuild_;
    pendingDynamicBlasRebuild_ = false;
    commandBuffer.hostWriteBarrier();
    if (auto r = transitionBuffer(commandBuffer, *blasAddressBuffer_, blasAddressBufferState_, ResourceState::General, true); !r) { return r; }

    const auto dispatchPhase = [this, &commandBuffer, publicationWrapped](uint32_t phase, uint32_t threadCount) {
        return dispatchBlasPhase(commandBuffer, phase, threadCount, publicationWrapped);
    };
    const uint32_t phase28Dispatch = rtIndirectArgsBuffer_ ? (0x80000000u | 0u) : maxActiveGroups_;
    const uint32_t blasGroupDispatch = rtIndirectArgsBuffer_ ? (0x80000000u | 16u) : rtRepresentationGroupCapacity_;

    // These cuts own BLAS allocation and history independently of raster groups.
    // All writes stay on the existing ordered traversal/build submission. The
    // downstream TLAS fork is joined before ray consumers, and the next frame's
    // AS build waits for prior AS reads before reusing this arena. Page/CLAS
    // generations are checked before publication; retired allocations retain
    // the existing queued-frame grace period for in-flight ray consumers.
    {
        if (checkpoint) { checkpoint("BeforeRTRepresentationClassify"); }
        auto result = dispatchPhase(20u, std::max({asset_.primitiveCount(), asset_.lodLevelCount(), 1u}));
        if (result) { result = dispatchPhase(21u, asset_.instanceCount()); }
        if (result) { result = dispatchPhase(28u, phase28Dispatch); }
        if (result) { result = dispatchPhase(29u, asset_.instanceCount()); }
        if (result) { result = dispatchPhase(22u, asset_.primitiveCount()); }
        if (result) { result = dispatchPhase(23u, asset_.instanceCount()); }
        if (result) {
            result = dispatchPhase(41u, rtRepresentationCount_);
            if (result) { result = dispatchPhase(35u, rtRepresentationCount_); }
            uint32_t parity = 0u;
            for (uint32_t width = 6u; result && (uint64_t(1) << width) < rtRepresentationCount_; ++width) {
                result = dispatchBlasPhase(commandBuffer, 36u, rtRepresentationCount_, publicationWrapped,
                    width | (parity << 8u));
                parity ^= 1u;
            }
            if (result) { result = dispatchBlasPhase(commandBuffer, 37u, rtRepresentationCount_, publicationWrapped, parity << 8u); }
        }
        if (!result) { return result; }
        if (checkpoint) { checkpoint("BeforeRTRepresentationCut"); }
        result = dispatchPhase(25u, asset_.primitiveCount());
        if (result) { result = dispatchPhase(31u, asset_.primitiveCount()); }
        if (result) { result = dispatchPhase(26u, 1u); }
        if (checkpoint) { checkpoint("BeforeRTCutAdmission"); }
        if (result) {
            result = dispatchPhase(38u, rtRepresentationCount_);
            if (result) { result = dispatchPhase(39u, 1u); }
            if (result) { result = dispatchPhase(40u, rtRepresentationCount_); }
        }
        if (checkpoint) { checkpoint("BeforeRTCutCacheSelection"); }
        if (result) { result = dispatchPhase(32u, asset_.primitiveCount()); }
        if (result) { result = dispatchPhase(33u, 1u); }
        if (result) { result = dispatchPhase(34u, asset_.primitiveCount()); }
        if (checkpoint) { checkpoint("BeforeRTCutPublish"); }
        if (result) { result = dispatchPhase(27u, asset_.primitiveCount()); }
        if (!result) { return result; }
    }
    const uint32_t allocationCount = rtRepresentationCount_;
    if (checkpoint) { checkpoint("BeforeBlasReset"); }
    Result<> result = dispatchPhase(
        kMeshletStreamBLASInputResetPhase,
        std::max(allocationCount, 1u));
    if (!result) {
        return result;
    }
    result = dispatchPhase(5u, std::max(allocationCount, 1u));
    if (!result) { return result; }
    // Only an accepted recording initializes the GPU cache. Cancelling a later
    // frame leaves its previous cut and semantic history intact on the GPU.
    const bool ranFullRtInstances = !(currentSlotRasterBindingsValid_ &&
        rasterInstanceCandidates_.size() < asset_.instanceCount() &&
        *blasCacheInitialized_ &&
        *compactRtVisRevision_ == sceneVisibilityRevision_ &&
        !sourceResidencyFrozen_);
    const uint64_t rtVisRev = sceneVisibilityRevision_;
    result = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
        [valid = blasCacheInitialized_, epoch = blasPublicationEpoch_, publicationEpoch,
         compactRev = compactRtVisRevision_, ranFullRtInstances, rtVisRev] {
            *valid = true;
            *epoch = publicationEpoch;
            if (ranFullRtInstances) { *compactRev = rtVisRev; }
        }, nullptr));
    if (!result) { return result; }
    if (checkpoint) { checkpoint("BeforeBlasCount"); }
    result = dispatchPhase(kMeshletStreamBLASInputCountPhase, blasGroupDispatch);
    if (!result) {
        return result;
    }
    // Count current per-instance ranges before comparing against the previous
    // compact cut. Changes in other instances' offsets do not invalidate reuse.
    if (checkpoint) { checkpoint("BeforeBlasCompare"); }
    result = dispatchPhase(4u, blasGroupDispatch);
    if (!result) { return result; }
    if (checkpoint) { checkpoint("BeforeBlasPrefix"); }
    result = dispatchPhase(kMeshletStreamBLASInputPrefixPhase, std::max(allocationCount, 1u));
    if (!result) { return result; }
    result = dispatchPhase(kMeshletStreamBLASInputBlockPrefixPhase, 1u);
    if (!result) { return result; }
    if (checkpoint) { checkpoint("BeforeBlasSetup"); }
    result = dispatchPhase(
        kMeshletStreamBLASInputSetupPhase,
        std::max(allocationCount, 1u));
    if (!result) {
        return result;
    }
    if (checkpoint) { checkpoint("BeforeBlasAllocate"); }
    result = gpuBlasAllocator_->initializeOnGPU(commandBuffer, *registry_->heap());
    if (!result) { return result; }
    result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 5u);
    if (result) { result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 1u); }
    if (result) { result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 6u); }
    if (!result) { return result; }
    for (Buffer* buffer : {blasHeaderBuffer_.get(), blasBuildInfoBuffer_.get(), rtRepresentationBuffer_.get()}) {
        if (auto barrier = gpuBlasAllocator_->barrier(commandBuffer, *buffer); !barrier) { return barrier; }
    }
    if (checkpoint) { checkpoint("BeforeBlasInsert"); }
    result = dispatchPhase(kMeshletStreamBLASInputInsertPhase, blasGroupDispatch);
    if (!result) { return result; }
    return {};
}

Result<> MeshletStreamRuntime::cmdBuildBlas(CommandBuffer& commandBuffer, const TraversalCheckpoint& checkpoint)
{
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (clasPool_ == nullptr ||
        blasBuildCapacity_ == 0 ||
        maxBlasClustersPerBuild_ == 0 ||
        blasClusterReferenceCapacity_ == 0 ||
        blasHeaderBuffer_ == nullptr ||
        blasBuildInfoBuffer_ == nullptr ||
        blasStorageBuffer_ == nullptr ||
        blasScratchBuffer_ == nullptr ||
        blasAddressBuffer_ == nullptr ||
        blasSizeBuffer_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    auto infos = blasBuildInfoBuffer_->slice();
    if (!infos) { return makeError(infos.error()); }
    auto count = blasHeaderBuffer_->slice({offsetof(MeshletStreamGPUBLASHeader, blasBuildCount), sizeof(uint32_t)});
    if (!count) { return makeError(count.error()); }
    auto storage = gpuBlasAllocator_->staging->slice();
    if (!storage) { return makeError(storage.error()); }
    auto addresses = blasAddressBuffer_->slice();
    if (!addresses) { return makeError(addresses.error()); }
    auto sizes = blasSizeBuffer_->slice();
    if (!sizes) { return makeError(sizes.error()); }
    auto scratch = blasScratchBuffer_->slice();
    if (!scratch) { return makeError(scratch.error()); }
    auto result = commandBuffer.buildClusterAccelerationStructureBottomLevels(
        ClusterAccelerationStructureBottomLevelBuildDesc{
            .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .destinationMode = ClusterAccelerationStructureDestinationMode::Implicit,
            .maxClusterCountPerAccelerationStructure = maxBlasClustersPerBuild_,
            .maxTotalClusterCount = blasClusterReferenceCapacity_,
            .maxAccelerationStructureCount = blasBuildCapacity_,
            .buildInfoBuffer = *infos,
            .buildInfoStride = sizeof(MeshletStreamGPUBLASBuildInfo),
            .buildInfoCountBuffer = *count,
            .destinationStorageBuffer = *storage,
            .destinationAddressBuffer = *addresses,
            .destinationSizeBuffer = *sizes,
            .scratchBuffer = *scratch,
        });
    if (!result) { return result; }
    for (Buffer* buffer : {blasSizeBuffer_.get(), blasAddressBuffer_.get()}) {
        if (auto barrier = gpuBlasAllocator_->barrier(commandBuffer, *buffer); !barrier) { return barrier; }
    }
    if (checkpoint) { checkpoint("BeforeBlasGPUAllocate"); }
    result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 2u);
    if (checkpoint) { checkpoint("BeforeBlasMove"); }
    if (result) { result = gpuBlasAllocator_->move(commandBuffer, *blasStorageBuffer_, 0u); }
    if (result && gpuBlasAllocator_->relocateBudget != 0u) {
        result = gpuBlasAllocator_->move(commandBuffer, *blasStorageBuffer_, 1u, true);
    }
    if (result) { result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 8u); }
    if (result && gpuBlasAllocator_->relocateBudget != 0u) {
        result = gpuBlasAllocator_->move(commandBuffer, *blasStorageBuffer_, 1u);
    }
    if (checkpoint) { checkpoint("BeforeBlasPublish"); }
    if (result) { result = gpuBlasAllocator_->dispatch(commandBuffer, *registry_->heap(), 3u); }
    if (!result) { return result; }
    for (Buffer* buffer : {blasHeaderBuffer_.get(), rtRepresentationBuffer_.get()}) {
        if (auto barrier = gpuBlasAllocator_->barrier(commandBuffer, *buffer); !barrier) { return barrier; }
    }
    const uint32_t owners = rtRepresentationCount_;
    const uint32_t groups = rtRepresentationGroupCapacity_;
    const uint32_t publishDispatch = rtIndirectArgsBuffer_ ? (0x80000000u | 32u) : std::max(groups, owners);
    result = dispatchBlasPhase(commandBuffer, 11u, publishDispatch);
    if (result) {
        result = dispatchBlasPhase(commandBuffer, 24u, asset_.instanceCount());
    }
    return result;
}

std::shared_ptr<SubmissionTransaction> MeshletStreamRuntime::fallbackBuildPublication(size_t primitiveCount)
{
    return std::make_shared<SubmissionTransaction>(
        [cache = sceneReadinessCache_, build = fallbackBuild_, primitiveCount] {
            cache->valid = false;
            // Only an accepted batch consumes roots. Cancelled recordings can be
            // retried, and earlier submissions retain their own workspace leases.
            // Dynamic geometry retains the workspace for in-place fallback rebuilds.
            build->remainingPrimitives -= std::min(build->remainingPrimitives, primitiveCount);
            if (build->remainingPrimitives == 0 && !build->retainForDynamicGeometry) {
                build->workspace.reset();
            }
        },
        [cache = sceneReadinessCache_] { cache->valid = false; cache->value.ready = false; });
}

Result<> MeshletStreamRuntime::cmdBuildFallbackBlas(CommandBuffer& commandBuffer)
{
    if (!fallbackBuild_->workspace) {
        if (!pendingDynamicFallbackBlasRebuild_) { return {}; } // All immutable roots have been submitted.
        fallbackBuild_->retainForDynamicGeometry = true;
        std::string rebuildLog;
        if (auto r = createFallbackBuildWorkspace(*device_, rebuildLog); !r) {
            spdlog::error("[MeshletStreamRuntime] Failed to recreate fallback BLAS workspace: {}", rebuildLog);
            return r;
        }
    }
    if (gpuFallbackPass_) { return gpuFallbackPass_->record(*this, commandBuffer); }
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }

    std::vector<uint32_t> readyFallbackIndices;
    for (uint32_t fallbackIndex = 0;
         fallbackIndex < fallbackBlasPrimitives_.size();
         ++fallbackIndex) {
        const FallbackBLASPrimitive& fallback = fallbackBlasPrimitives_[fallbackIndex];
        if (fallback.recorded()) {
            continue;
        }
        const uint32_t primitiveIndex = fallback.primitiveIndex;
        bool ready = true;
        for (uint32_t groupIndex : asset_.primitiveTerminalGroups(primitiveIndex)) {
            if (!clasPool_->pageHasClas(asset_.groups()[groupIndex].pageIndex)) {
                ready = false;
                break;
            }
        }
        if (ready) {
            readyFallbackIndices.push_back(fallbackIndex);
        }
    }
    if (readyFallbackIndices.empty()) {
        return {};
    }

    // References and explicit destinations are device addresses inside build inputs.
    if (auto r = commandBuffer.retainResource(fallbackBuild_->workspace); !r) { return r; }
    if (auto r = commandBuffer.retainResource(fallbackBlasStorageBuffer_->retainAllocation()); !r) { return r; }
    auto& workspace = *fallbackBuild_->workspace;
    auto* referenceData = static_cast<uint64_t*>(workspace.references->map());
    auto* addressData = static_cast<uint64_t*>(fallbackBlasAddressBuffer_->map());
    if (referenceData == nullptr || addressData == nullptr) {
        if (referenceData != nullptr) {
            workspace.references->unmap();
        }
        if (addressData != nullptr) {
            fallbackBlasAddressBuffer_->unmap();
        }
        return makeError(Error::Failure);
    }

    const uint64_t fallbackStorageAddress =
        fallbackBlasStorageBuffer_->deviceAddress();
    for (uint32_t fallbackIndex : readyFallbackIndices) {
        const FallbackBLASPrimitive& fallback = fallbackBlasPrimitives_[fallbackIndex];
        const uint32_t primitiveIndex = fallback.primitiveIndex;
        const uint64_t referenceOffset = fallback.referenceOffset;
        uint64_t writeOffset = referenceOffset;
        for (uint32_t groupIndex : asset_.primitiveTerminalGroups(primitiveIndex)) {
            const uint32_t pageIndex = asset_.groups()[groupIndex].pageIndex;
            const uint32_t clusterCount = asset_.pages()[pageIndex].clusterCount;
            for (uint32_t clusterIndex = 0; clusterIndex < clusterCount; ++clusterIndex) {
                referenceData[writeOffset++] = clasPool_->clusterAddress(pageIndex, clusterIndex);
            }
        }
        if (writeOffset - referenceOffset != fallback.referenceCount) {
            workspace.references->unmap();
            fallbackBlasAddressBuffer_->unmap();
            return makeError(Error::Failure);
        }
        addressData[primitiveIndex] =
            fallbackStorageAddress + fallback.storageOffset;
        workspace.references->flush({referenceOffset * sizeof(uint64_t), static_cast<uint64_t>(fallback.referenceCount) * sizeof(uint64_t)});
        fallbackBlasAddressBuffer_->flush({static_cast<uint64_t>(primitiveIndex) * sizeof(uint64_t), sizeof(uint64_t)});
    }
    workspace.references->unmap();
    fallbackBlasAddressBuffer_->unmap();

    if (workspace.infos->deviceAddress() == 0 ||
        workspace.destinations->deviceAddress() == 0 ||
        fallbackStorageAddress == 0 ||
        workspace.scratch->deviceAddress() == 0) {
        return makeError(Error::InvalidArgument);
    }

    auto publication = fallbackBuildPublication(readyFallbackIndices.size());
    const auto tracked = commandBuffer.addSubmissionTransaction(publication);
    if (!tracked) { return tracked; }
    sceneReadinessCache_->valid = false;
    for (uint32_t fallbackIndex : readyFallbackIndices) {
        FallbackBLASPrimitive& fallback = fallbackBlasPrimitives_[fallbackIndex];
        const uint32_t clusterCount = fallback.referenceCount;
        auto infos = workspace.infos->slice({uint64_t(fallbackIndex) * sizeof(MeshletStreamGPUBLASBuildInfo), sizeof(MeshletStreamGPUBLASBuildInfo)});
        auto destinations = workspace.destinations->slice({uint64_t(fallbackIndex) * sizeof(uint64_t), sizeof(uint64_t)});
        auto scratch = workspace.scratch->slice();
        if (!infos || !destinations || !scratch) { return makeError(Error::InvalidArgument); }
        const Result<> result = commandBuffer.buildClusterAccelerationStructureBottomLevels(
            ClusterAccelerationStructureBottomLevelBuildDesc{
                .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
                .destinationMode = ClusterAccelerationStructureDestinationMode::Explicit,
                .maxClusterCountPerAccelerationStructure = clusterCount,
                .maxTotalClusterCount = clusterCount,
                .maxAccelerationStructureCount = 1,
                .buildInfoBuffer = *infos,
                .buildInfoStride = sizeof(MeshletStreamGPUBLASBuildInfo),
                .destinationAddressBuffer = *destinations,
                .scratchBuffer = *scratch,
            });
        if (!result) {
            return result;
        }
        fallback.built = true;
        fallback.buildTransaction = publication;
    }
    pendingDynamicFallbackBlasRebuild_ = false;
    return {};
}

Result<> MeshletStreamRuntime::buildTlasInstances(CommandBuffer& commandBuffer)
{
    if (tlasInputPass_ == nullptr ||
        !tlasInputPass_->ready() ||
        registry_ == nullptr ||
        instanceBlasBuffer_ == nullptr ||
        tlasInstanceBuffer_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    commandBuffer.hostWriteBarrier();
    MeshletStreamUserPush push = userPush();
    const bool useCompactTlas =
        currentSlotRasterBindingsValid_ &&
        rasterInstanceCandidates_.size() < asset_.instanceCount() &&
        tlasBuilt_ &&
        *compactTlasVisRevision_ == sceneVisibilityRevision_ &&
        !sourceResidencyFrozen_;
    push.traversalPhase = useCompactTlas ? 1u : 0u;
    const uint32_t count = useCompactTlas ? rasterInstanceCandidateCount() : asset_.instanceCount();
    auto result = tlasInputPass_->dispatch(
        commandBuffer,
        *registry_->heap(),
        push,
        count,
        *instanceBlasBuffer_,
        instanceBlasBufferState_,
        *tlasInstanceBuffer_,
        tlasInstanceBufferState_);
    if (result && !useCompactTlas && currentSlotRasterBindingsValid_ && !sourceResidencyFrozen_) {
        const uint64_t visRev = sceneVisibilityRevision_;
        result = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
            [rev = compactTlasVisRevision_, visRev]() { *rev = visRev; }, nullptr));
    }
    return result;
}

Result<> MeshletStreamRuntime::cmdBuildTlas(CommandBuffer& commandBuffer)
{
    if (auto result = prepareImmutableMetadataRead(commandBuffer); !result) { return result; }
    if (tlas_ == nullptr ||
        !tlas_->valid() ||
        tlasScratchBuffer_ == nullptr ||
        tlasInstanceBuffer_ == nullptr ||
        asset_.instanceCount() == 0) {
        return makeError(Error::InvalidArgument);
    }
    auto instances = tlasInstanceBuffer_->slice();
    auto scratch = tlasScratchBuffer_->slice();
    if (!instances || !scratch) { return makeError(Error::InvalidArgument); }
    const uint32_t totalInstances = activeTlasInstanceCount();
    const Result<> result = commandBuffer.buildRayTracingAccelerationStructure(
        RayTracingAccelerationStructureBuildDesc{
            .destination = tlas_.get(),
            .mode = RayTracingAccelerationStructureBuildMode::Build,
            .instanceBuffer = *instances,
            .instanceCount = totalInstances,
            .scratchBuffer = *scratch,
            .graphManagedSynchronization = true,
        });
    if (!result) {
        return result;
    }
    tlasBuilt_ = true;
    return {};
}

Result<> MeshletStreamRuntime::cmdBeginDynamicPageWrite(CommandBuffer& commandBuffer)
{
    if (!ready() || pageBuffer_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    const PipelineStageBits beforeStages = streamShaderStages(commandBuffer) |
        (clasPool_ != nullptr ? PipelineStageBits::AccelerationStructureBuild : PipelineStageBits::None) |
        PipelineStageBits::Transfer;
    const BufferBarrierDesc barrier{
        .buffer = pageBuffer_.get(),
        .before = pageBufferState_ == ResourceState::General
            ? SyncScope{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}
            : narrowStateScope(pageBufferState_, beforeStages),
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        .range = {.offset = 0, .size = pageBuffer_->desc().size},
    };
    if (auto r = commandBuffer.synchronize({.buffers = {&barrier, 1}}); !r) { return r; }
    pageBufferState_ = ResourceState::General;
    return {};
}

Result<> MeshletStreamRuntime::cmdEndDynamicPageWrite(
    CommandBuffer& commandBuffer,
    std::span<const uint32_t> deformedPages,
    bool geometryChanged,
    float dynamicBoundsMargin)
{
    if (!ready() || pageBuffer_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    (void)commandBuffer;
    pageBufferState_ = ResourceState::General;
    dynamicDisplacementBound_ = std::isfinite(dynamicBoundsMargin) ? std::max(0.0f, dynamicBoundsMargin) : 0.0f;
    if (geometryChanged) {
        hasDynamicGeometry_ = true;
        pendingDynamicBlasRebuild_ = true;
        pendingDynamicFallbackBlasRebuild_ = true;
        if (fallbackBuild_) {
            fallbackBuild_->retainForDynamicGeometry = true;
        }
        if (quiescentCutState_) {
            quiescentCutState_->invalidate();
        }
        if (assemblyRayShadowCache_) {
            assemblyRayShadowCache_->expandedValid = false;
            assemblyRayShadowCache_->tlasValid = false;
        }
    }
    for (uint32_t page : deformedPages) {
        if (page >= asset_.pageCount()) { continue; }
        if (!std::ranges::binary_search(lockedFallbackPages_, page)) {
            (void)residency_.tryPinFallbackPage(page);
        }
        if (geometryChanged && clasPool_ != nullptr && residency_.pageResident(page)) {
            if (clasPool_->pageHasClas(page) && !clasPool_->pageBuildPending(page)) {
                pendingDynamicClasPages_.push_back(page);
            }
        }
    }
    return {};
}

Result<> MeshletStreamRuntime::transitionPageBufferForTraversal(CommandBuffer& commandBuffer)
{
    if (drawTaskCount() == 0 || pageBufferState_ == ResourceState::ShaderRead) {
        return {};
    }
    const PipelineStageBits pageStages = streamShaderStages(commandBuffer) |
        (clasPool_ != nullptr ? PipelineStageBits::AccelerationStructureBuild : PipelineStageBits::None);
    const BufferBarrierDesc barrier{
        .buffer = pageBuffer_.get(),
        .before = narrowStateScope(pageBufferState_, pageStages),
        .after = {pageStages, AccessBits::ShaderRead},
        .range = {.offset = 0, .size = pageBuffer_->desc().size},
    };
    if (auto commandResult = commandBuffer.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
    pageBufferState_ = ResourceState::ShaderRead;
    return {};
}

} // namespace metallic::render
