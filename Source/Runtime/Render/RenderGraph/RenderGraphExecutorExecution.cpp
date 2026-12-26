#include "Runtime/Render/RenderGraph/RenderGraphExecutorInternal.h"
#include "Runtime/Render/Profiling/CPUPhaseTrace.h"
#include "Runtime/Render/Profiling/NsightEvents.h"
#include "Runtime/Render/RenderGraph/RenderGraphGPULabels.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Subsystem/BuiltinRenderSubsystems.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Task/TaskSystem.h"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>

namespace metallic::render {

using namespace detail;

Result<> RenderGraphExecutor::execute(CommandBuffer& commandBuffer, HistoryResourceManager* historyResources)
{
    impl_->preparationWorkerLimit = 1;
    METALLIC_TRACY_CPU_SCOPE("RenderGraph Record");
    DebugExecutionScope debugScope;
    if (!compiled()) { impl_->isCompiled = false; }
    if (!impl_->isCompiled) {
        return makeError(Error::InvalidArgument);
    }
    if (impl_->hasResourceAliases()) {
        if (!metallic::render::RenderFrameContext::from(commandBuffer)) { return makeError(Error::Unsupported); }
        if (!metallic::render::RenderFrameContext::from(commandBuffer)->recording()) { return makeError(Error::InvalidArgument); }
        if (std::any_of(impl_->externalCompletions.begin(), impl_->externalCompletions.end(), [](const auto& point) {
                return point.valid() && !point.isSubmitted() && !point.isCancelled();
            })) { return makeError(Error::InvalidArgument); }
    }

    std::string sceneLog;
    Result<> sceneResult = impl_->refreshFrameSceneBindings(historyResources, sceneLog);
    if (!sceneResult) { spdlog::error("[RenderGraph] {}", sceneLog); return sceneResult; }

    // External command buffers now outlive execute(). Guard destructive graph
    // changes and legacy passes using the same completion points as the caller.
    const scene::Scene* currentScene = impl_->runtimeScene;
    const std::array<uint64_t, 3> structuralSceneStamp = currentScene != nullptr
        ? std::array<uint64_t, 3>{currentScene->resourceIdentity(), currentScene->contentRevision(),
            currentScene->sceneGraph().structuralRevision()}
        : std::array<uint64_t, 3>{};
    const std::array<uint64_t, 2> dynamicSceneStamp = currentScene != nullptr
        ? std::array<uint64_t, 2>{currentScene->transformRevision(), currentScene->visibilityRevision()}
        : std::array<uint64_t, 2>{};
    const bool requiresCompletedFrame = std::any_of(impl_->executionList.begin(), impl_->executionList.end(),
        [](const Impl::CompiledNode& node) { return !node.pass->supportsExternalFrameOverlap(); });
    const bool anyPassRecompilesOnDynamicEdit = std::any_of(impl_->executionList.begin(), impl_->executionList.end(),
        [](const Impl::CompiledNode& node) {
            return node.sceneDependency.source != RenderGraphSceneSource::None &&
                node.sceneDependency.recompileOnTransform;
        });
    const bool sceneRequiresDrain = structuralSceneStamp != impl_->recordedStructuralSceneStamp ||
        (dynamicSceneStamp != impl_->recordedDynamicSceneStamp && anyPassRecompilesOnDynamicEdit);
    if (requiresCompletedFrame || sceneRequiresDrain || impl_->hasSubmittedWork) {
        const profiling::NsightProfileRange waitMarker(profiling::NsightDomain::Render,
            "Wait Graph Resources", profiling::NsightCategory::RenderGraph);
        Result<> result = impl_->waitForSubmittedWork(UINT64_MAX);
        if (!result) {
            return result;
        }
    }
    impl_->recordedStructuralSceneStamp = structuralSceneStamp;
    impl_->recordedDynamicSceneStamp = dynamicSceneStamp;
    std::erase_if(impl_->externalCompletions, [](const auto& point) { return point.isComplete(); });
    if (impl_->hasResourceAliases()) {
        for (const auto& completion : impl_->externalCompletions) {
            Result<> result = addCommandDependency(commandBuffer, completion);
            if (!result) { return result; }
        }
    }
    if (RenderFrameContext* frame = metallic::render::RenderFrameContext::from(commandBuffer)) {
        if (!frame->recording()) {
            return makeError(Error::InvalidArgument);
        }
        if (std::none_of(impl_->externalCompletions.begin(), impl_->externalCompletions.end(),
                [&](const auto& point) { return point.sameSubmission(frame->completion()); })) {
            impl_->externalCompletions.push_back(frame->completion());
        }
    }
    Result<> dependencyResult = addCommandDependency(commandBuffer, impl_->lastSubmittedCompletion);
    if (!dependencyResult) { return dependencyResult; }
    impl_->historyResources = historyResources;
    std::string subsystemLog;
    const uint64_t frameIndex = impl_->executionFrameIndex++;
    impl_->graphHistoryResources.beginFrame(frameIndex);
    const profiling::NsightProfileRange executeMarker(
        profiling::NsightDomain::Render,
        "Render Graph Execute",
        profiling::NsightCategory::RenderGraph,
        frameIndex);
    RenderFrameContext* frameResources = metallic::render::RenderFrameContext::from(commandBuffer);
    if (const auto* view = impl_->renderView()) {
        if (auto* rig = impl_->subsystemHost->get<CharacterRigSubsystem>()) {
            const auto& eye = view->camera().eye;
            rig->setGazeCameraWorldPos(float3(eye[0], eye[1], eye[2]));
        }
    }
    Result<> result = impl_->subsystemHost->beginFrame(
        frameResources != nullptr ? frameResources->frameIndex() : frameIndex,
        frameResources != nullptr ? frameResources->slotIndex()
            : static_cast<uint32_t>(frameIndex % impl_->subsystemHost->frameSlotCount()),
        historyResources,
        subsystemLog,
        frameResources);
    if (!result) {
        spdlog::error("[RenderGraph] {}", subsystemLog);
        impl_->historyResources = nullptr;
        return result;
    }
    std::string temporalLog;
    result = impl_->prepareTemporalResources(frameIndex, frameResources, temporalLog);
    if (!result) {
        spdlog::error("[RenderGraph] {}", temporalLog);
        impl_->subsystemHost->endFrame();
        impl_->historyResources = nullptr;
        return result;
    }
    Impl::ExecutionCaptureScope captureScope{*impl_};
    result = impl_->prepareView(commandBuffer, frameIndex);
    if (!result) {
        impl_->subsystemHost->endFrame();
        impl_->historyResources = nullptr;
        return result;
    }
    StreamerSubsystem* upload = impl_->streamerSubsystem();
    const std::vector<RenderSubsystemId> requiredSubsystems = impl_->requiredSubsystemViews();
    impl_->beginDebugExecution(frameIndex, frameResources ? frameResources->slotIndex() : 0);
    debugScope.observer = impl_->debugObserver;
    result = impl_->subsystemHost->recordPreGraph(
        commandBuffer,
        upload != nullptr ? upload->streamer() : nullptr,
        requiredSubsystems,
        subsystemLog);
    if (result && upload != nullptr) {
        result = upload->flush(commandBuffer);
    }
    if (!result) {
        spdlog::error("[RenderGraph] {}", subsystemLog);
        std::string cleanupLog;
        (void)impl_->subsystemHost->recordPostGraph(
            commandBuffer,
            upload != nullptr ? upload->streamer() : nullptr,
            requiredSubsystems,
            cleanupLog);
        impl_->subsystemHost->endFrame();
        impl_->historyResources = nullptr;
        return result;
    }
    Impl::FrameProviderPlan providerPlan;
    std::string requestLog;
    result = impl_->prepareResourceRequests(frameIndex, providerPlan, requestLog);
    if (!result) {
        spdlog::error("[RenderGraph] {}", requestLog);
        std::string cleanupLog;
        (void)impl_->subsystemHost->recordPostGraph(
            commandBuffer,
            upload != nullptr ? upload->streamer() : nullptr,
            requiredSubsystems,
            cleanupLog);
        impl_->subsystemHost->endFrame();
        impl_->historyResources = nullptr;
        return result;
    }
    const std::vector<uint32_t> queues(impl_->executionList.size(), 0);
    const std::vector<uint32_t> providerQueues(providerPlan.producerWorks.size(), 0);
    result = impl_->buildAccessPlan(queues, &providerPlan, providerQueues);
    if (!result) {
        providerPlan.cancelPendingProducers();
        impl_->activePassSnapshots.clear();
        impl_->activePassHostBarrier.clear();
        std::string cleanupLog;
        (void)impl_->subsystemHost->recordPostGraph(
            commandBuffer,
            upload != nullptr ? upload->streamer() : nullptr,
            requiredSubsystems,
            cleanupLog);
        impl_->subsystemHost->endFrame();
        impl_->historyResources = nullptr;
        return result;
    }
    impl_->beginExecutionCapture(frameIndex, true);
    for (const auto& snapshot : providerPlan.passSnapshots) {
        if (!snapshot) { continue; }
        Result<> retainResult = commandBuffer.retainResource(snapshot);
        if (!retainResult) {
            providerPlan.cancelPendingProducers();
            impl_->activePassSnapshots.clear();
            impl_->activePassHostBarrier.clear();
            std::string cleanupLog;
            (void)impl_->subsystemHost->recordPostGraph(
                commandBuffer,
                upload != nullptr ? upload->streamer() : nullptr,
                requiredSubsystems,
                cleanupLog);
            impl_->subsystemHost->endFrame();
            impl_->historyResources = nullptr;
            return retainResult;
        }
        if (frameResources != nullptr) { frameResources->retain(snapshot); }
    }
    for (size_t prodIndex = 0; prodIndex < providerPlan.producerWorks.size(); ++prodIndex) {
        auto& work = providerPlan.producerWorks[prodIndex];
        for (const auto& wait : work.waitCompletions) {
            if (wait.valid() && wait.isSubmitted() && !wait.isCancelled()) {
                result = addCommandDependency(commandBuffer, wait);
                if (!result) { break; }
            }
        }
        if (result) {
            result = impl_->applyProviderProducerReadBarriers(commandBuffer, prodIndex);
        }
        if (result) {
            auto onAccepted = std::move(work.onAccepted);
            auto onCancelled = std::move(work.onCancelled);
            work.onAccepted = nullptr;
            work.onCancelled = nullptr;
            auto transaction = std::make_shared<SubmissionTransaction>(
                [onAccepted = std::move(onAccepted), completion = frameResources ? frameResources->completion() : GPUCompletionPoint{}]() {
                    if (onAccepted) { onAccepted(completion); }
                },
                [onCancelled = std::move(onCancelled)]() {
                    if (onCancelled) { onCancelled(); }
                });
            result = commandBuffer.addSubmissionTransaction(std::move(transaction));
        }
        if (result) {
            std::string producerLog;
            result = work.record(commandBuffer, producerLog);
            if (!result && !producerLog.empty()) {
                spdlog::error("[RenderGraph] Provider producer '{}' failed: {}", work.debugName, producerLog);
            }
        }
        if (!result) {
            for (size_t remaining = prodIndex + 1; remaining < providerPlan.producerWorks.size(); ++remaining) {
                if (providerPlan.producerWorks[remaining].onCancelled) {
                    providerPlan.producerWorks[remaining].onCancelled();
                    providerPlan.producerWorks[remaining].onCancelled = nullptr;
                }
            }
            impl_->activePassSnapshots.clear();
            impl_->activePassHostBarrier.clear();
            std::string cleanupLog;
            (void)impl_->subsystemHost->recordPostGraph(
                commandBuffer,
                upload != nullptr ? upload->streamer() : nullptr,
                requiredSubsystems,
                cleanupLog);
            impl_->subsystemHost->endFrame();
            impl_->historyResources = nullptr;
            return result;
        }
    }
    for (const auto& waits : providerPlan.passExternalWaits) {
        for (const auto& wait : waits) {
            if (wait.valid() && wait.isSubmitted() && !wait.isCancelled()) {
                result = addCommandDependency(commandBuffer, wait);
                if (!result) { break; }
            }
        }
        if (!result) { break; }
    }
    if (!result) {
        impl_->activePassSnapshots.clear();
        impl_->activePassHostBarrier.clear();
        std::string cleanupLog;
        (void)impl_->subsystemHost->recordPostGraph(
            commandBuffer,
            upload != nullptr ? upload->streamer() : nullptr,
            requiredSubsystems,
            cleanupLog);
        impl_->subsystemHost->endFrame();
        impl_->historyResources = nullptr;
        return result;
    }
    const auto clearActiveFrameSnapshot = [&]() {
        impl_->activePassSnapshots.clear();
        impl_->activePassHostBarrier.clear();
    };
    impl_->lastExecutionStats = RenderGraphExecutionStats{.executionId = frameIndex, .graphGeneration = impl_->profilingGeneration};
    impl_->lastExecutionStats.textureMemory = impl_->textureMemory;
    impl_->lastExecutionStats.bufferMemory = impl_->bufferMemory;
    struct ExternalResourceStateRecord {
        std::string key;
        uint64_t backingId = 0;
        ResourceState beforeState = ResourceState::Undefined;
        ResourceState afterState = ResourceState::Undefined;
    };
    std::vector<ExternalResourceStateRecord> externalResourceStates;
    externalResourceStates.reserve(impl_->resources.size());
    // Serialized external frames also reuse ordinary graph backing. A cancelled
    // command buffer must leave that backing in its last submitted layout.
    const bool restoreSharedBacking = requiresCompletedFrame && frameResources != nullptr;
    for (const auto& [name, slot] : impl_->resources) {
        if ((slot.versionPoolEligible || restoreSharedBacking) && !slot.aliasTransient) {
            externalResourceStates.push_back({
                .key = name,
                .backingId = slot.versionPoolEligible ? Impl::backingAllocationIdFor(slot.resource) : 0,
                .beforeState = slot.resource.state,
            });
        }
    }
    impl_->beginGpuTiming(commandBuffer);
    const auto cpuBegin = std::chrono::steady_clock::now();
    std::vector<Impl::PendingTemporalPublication> externalTemporalPublications;
    for (Impl::CompiledNode& node : impl_->executionList) {
        result = impl_->executeNode(commandBuffer, node, frameIndex, {}, nullptr, nullptr, &externalTemporalPublications);
        if (!result) {
            break;
        }
    }
    const Result<> graphResult = result;
    Result<> postResult = impl_->subsystemHost->recordPostGraph(
        commandBuffer,
        upload != nullptr ? upload->streamer() : nullptr,
        requiredSubsystems,
        subsystemLog);
    if (graphResult && postResult && !externalTemporalPublications.empty()) {
        std::shared_ptr<bool> alive = impl_->aliveToken;
        auto temporalTx = std::make_shared<SubmissionTransaction>(
            [alive, pubs = externalTemporalPublications]() {
                if (!alive || !*alive) { return; }
                (void)Impl::commitTemporalPublications(pubs);
            },
            [alive, pubs = std::move(externalTemporalPublications)]() {
                if (!alive || !*alive) { return; }
                for (const auto& pub : pubs) {
                    if (pub.manager != nullptr) {
                        pub.manager->invalidateSlotAtOffset(
                            pub.historyKey, pub.frameOffset, pub.expectedGeneration, pub.slotIndex);
                    }
                }
            });
        (void)commandBuffer.addSubmissionTransaction(std::move(temporalTx));
    }
    if (graphResult && postResult && impl_->debugObserver) {
        impl_->subsystemHost->publishDebugResources(commandBuffer, upload != nullptr ? upload->streamer() : nullptr,
            requiredSubsystems, *impl_->debugObserver);
    }
    if (graphResult && postResult && !externalResourceStates.empty()) {
        for (auto& rec : externalResourceStates) {
            if (auto iter = impl_->resources.find(rec.key); iter != impl_->resources.end()) {
                rec.afterState = iter->second.resource.state;
            }
        }
        std::shared_ptr<bool> alive = impl_->aliveToken;
        Impl* impl = impl_.get();
        const uint64_t compileGen = impl_->profilingGeneration;
        auto backingTx = std::make_shared<SubmissionTransaction>(
            [alive, impl, compileGen, records = externalResourceStates]() {
                if (!alive || !*alive || impl->profilingGeneration != compileGen) { return; }
                for (const auto& rec : records) {
                    if (rec.backingId != 0) {
                        impl->versionPool.updateBackingState(rec.backingId, rec.afterState);
                        impl->crossFrameTracker.updateBackingState(rec.backingId, rec.afterState);
                    }
                }
            },
            [alive, impl, compileGen, records = std::move(externalResourceStates)]() {
                if (!alive || !*alive || impl->profilingGeneration != compileGen) { return; }
                for (const auto& rec : records) {
                    if (auto iter = impl->resources.find(rec.key); iter != impl->resources.end()) {
                        if (rec.backingId == 0 || Impl::backingAllocationIdFor(iter->second.resource) == rec.backingId) {
                            iter->second.resource.state = rec.beforeState;
                        }
                    }
                }
            });
        (void)commandBuffer.addSubmissionTransaction(std::move(backingTx));
    }
    const auto cpuEnd = std::chrono::steady_clock::now();
    impl_->lastExecutionStats.cpuMilliseconds =
        std::chrono::duration<double, std::milli>(cpuEnd - cpuBegin).count();
    // Include subsystem epilogue work, including asynchronous texture demand
    // readback, in the same GPU envelope as executeAndSubmit().
    impl_->finishGpuTiming(commandBuffer, graphResult.has_value() && postResult.has_value());
    impl_->subsystemHost->endFrame();
    if (!postResult) {
        spdlog::error("[RenderGraph] {}", subsystemLog);
    }

    debugScope.success = graphResult.has_value() && postResult.has_value();
    if (!debugScope.success) { impl_->isCompiled = false; }
    clearActiveFrameSnapshot();
    impl_->historyResources = nullptr;
    if (impl_->activeExecutionCapture) {
        // The external owner submits later. Queue acceptance and GPU completion
        // remain unknown until its existing submission transaction/frame resolves.
        auto transaction = std::make_shared<SubmissionTransaction>([] {}, [] {});
        if (debugScope.success && commandBuffer.addSubmissionTransaction(transaction)) {
            impl_->capturedExternalSubmission = std::move(transaction);
        }
        impl_->finishExecutionCapture(debugScope.success ? RenderGraphExecutionSnapshotStatus::Recorded
            : RenderGraphExecutionSnapshotStatus::Failed, debugScope.success,
            frameResources ? frameResources->completion() : GPUCompletionPoint{});
    }
    return graphResult ? postResult : graphResult;
}


Result<> RenderGraphExecutor::execute(const RenderGraphSubmitDesc& desc)
{
    profiling::SchedulingMetrics scheduling;
    profiling::SchedulingCapture schedulingCapture(desc.schedulingDiagnostics || profiling::SchedulingCapture::requested() ? &scheduling : nullptr);
    CPUProfileRecorder preparation;
    CPUProfileScope preparationPhase(&preparation, "Refresh scene bindings");
    profiling::CPUPhase phase("graph.refreshSceneBindings");
    DebugExecutionScope debugScope;
    if (!compiled()) { impl_->isCompiled = false; }
    if (!impl_->isCompiled || impl_->device == nullptr || impl_->executionList.empty()) {
        return makeError(Error::InvalidArgument);
    }
    if (impl_->hasResourceAliases() &&
        std::any_of(impl_->externalCompletions.begin(), impl_->externalCompletions.end(), [](const auto& point) {
            return point.valid() && !point.isSubmitted() && !point.isCancelled();
        })) { return makeError(Error::InvalidArgument); }

    std::string sceneLog;
    Result<> sceneResult = impl_->refreshFrameSceneBindings(desc.historyResources, sceneLog, &preparationPhase);
    if (!sceneResult) { spdlog::error("[RenderGraph] {}", sceneLog); return sceneResult; }

    phase.next("graph.preflight");
    preparationPhase.next("Preflight");
    CPUProfileScope preflightDetail(&preparation, "Validate queue contracts");
    // Preflight before beginning a slot or mutating subsystem/resource state.
    // Unreviewed passes retain the universal-queue execution contract.
    const auto selectedType = [](const Impl::CompiledNode& node) {
        return node.pass->supportsAsyncQueue() ? node.queueType : QueueType::Graphics;
    };
    const auto selectedQueue = [&](QueueType type) {
        Queue* queue = queueForSubmitDesc(desc, type);
        return queue != nullptr ? queue : desc.graphicsQueue;
    };
    const bool textureFeedbackCommands = std::any_of(impl_->executionList.begin(), impl_->executionList.end(),
        [](const Impl::CompiledNode& node) { return node.sceneRequirements.textureFeedback; });
    const bool subsystemCommands = impl_->requiredSubsystemIds.size() > 1 || textureFeedbackCommands;
    std::vector<std::string> submissionBlockingPasses;
    for (const auto& node : impl_->executionList) {
        if (!node.pass->supportsPipelinedSubmission() || node.preparedScene ||
            node.sceneDependency.source != RenderGraphSceneSource::None || !node.pass->requiredSubsystems().empty()) {
            submissionBlockingPasses.push_back(node.name);
        }
    }
    const bool pipelined = desc.submissionMode == FrameSubmissionMode::Pipelined &&
        submissionBlockingPasses.empty() && !subsystemCommands && !impl_->debugObserver;
    if (desc.graphicsQueue != nullptr && desc.graphicsQueue->type() != QueueType::Graphics) {
        return makeError(Error::InvalidArgument);
    }
    if (subsystemCommands && desc.graphicsQueue == nullptr) { return makeError(Error::InvalidArgument); }
    for (const auto& node : impl_->executionList) {
        const QueueType type = selectedType(node);
        Queue* queue = selectedQueue(type);
        if (queue == nullptr || (type == QueueType::Graphics && queue->type() != QueueType::Graphics) ||
            (type == QueueType::Compute && queue->type() == QueueType::Copy)) {
            return makeError(Error::InvalidArgument);
        }
    }
    preflightDetail.next("Compile resource access plan");
    std::vector<Queue*> nativeQueues;
    std::vector<uint32_t> accessQueues;
    for (const auto& node : impl_->executionList) {
        Queue* queue = selectedQueue(selectedType(node));
        const auto found = std::find_if(nativeQueues.begin(), nativeQueues.end(),
            [&](Queue* previous) { return previous->sameQueue(*queue); });
        const uint32_t identity = uint32_t(found - nativeQueues.begin());
        if (found == nativeQueues.end()) { nativeQueues.push_back(queue); }
        accessQueues.push_back(identity);
    }
    preflightDetail.next("Append incoming waits");
    std::vector<SemaphoreSubmitDesc> initialWaits;
    for (const auto& point : desc.waitCompletions) {
        Result<> result = point.appendWaits(initialWaits);
        if (!result) { return result; }
    }

    // Output consumers are GPU dependencies, not a reason to drain the CPU.
    // Keep unfinished points for rebuild/shutdown and prune completed generations
    // so a continuously presented viewport does not accumulate old frame states.
    preflightDetail.next("Poll / retire external completions");
    std::erase_if(impl_->externalCompletions, [](const auto& point) { return point.isComplete(); });
    preflightDetail.next("Copy external dependencies");
    const auto externalDependencies = impl_->externalCompletions;
    preflightDetail.next("Read scene revisions");
    const scene::Scene* scene = impl_->runtimeScene;
    const std::array<uint64_t, 3> structuralSceneStamp = scene != nullptr
        ? std::array<uint64_t, 3>{scene->resourceIdentity(), scene->contentRevision(),
            scene->sceneGraph().structuralRevision()}
        : std::array<uint64_t, 3>{};
    const std::array<uint64_t, 2> dynamicSceneStamp = scene != nullptr
        ? std::array<uint64_t, 2>{scene->transformRevision(), scene->visibilityRevision()}
        : std::array<uint64_t, 2>{};
    preflightDetail.next("Check frame overlap contracts");
    // Evaluate each dynamic contract once; diagnostics use the same result.
    std::vector<std::string> overlapBlockingPasses;
    bool anyPassRecompilesOnDynamicEdit = false;
    for (const auto& node : impl_->executionList) {
        if (!node.pass->supportsFrameOverlap()) { overlapBlockingPasses.push_back(node.name); }
        if (node.sceneDependency.source != RenderGraphSceneSource::None &&
            node.sceneDependency.recompileOnTransform) {
            anyPassRecompilesOnDynamicEdit = true;
        }
    }
    const bool sceneRequiresDrain = structuralSceneStamp != impl_->recordedStructuralSceneStamp ||
        (dynamicSceneStamp != impl_->recordedDynamicSceneStamp && anyPassRecompilesOnDynamicEdit);
    const uint32_t drainReasonMask = (!overlapBlockingPasses.empty() ? 1u : 0u) |
        (sceneRequiresDrain ? 2u : 0u);
    preflightDetail.end();
    if (drainReasonMask != 0) {
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::frameWaitNs);
        phase.next("graph.priorFrameDrain");
        preparationPhase.next("Prior frame drain");
        Result<> result = impl_->waitForSubmittedWork(desc.slotWaitTimeoutNanoseconds);
        if (!result) { return result; }
    }

    const uint64_t frameIndex = impl_->executionFrameIndex;
    const uint32_t slotCount = std::min(
        uint32_t(impl_->submissionSlots.size()),
        impl_->subsystemHost->frameSlotCount());
    if (slotCount == 0) { return makeError(Error::InvalidArgument); }
    Impl::SubmissionSlot& slot = *impl_->submissionSlots[frameIndex % slotCount];
    phase.next("graph.slotWait", frameIndex);
    preparationPhase.next("Submission slot wait");
    Result<> result;
    {
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::frameWaitNs);
        result = slot.frame.wait(desc.slotWaitTimeoutNanoseconds);
    }
    if (!result) { return result; }
    phase.next("graph.poolReset");
    preparationPhase.next("Command pool reset");
    slot.commandBuffers.clear();
    for (auto& contexts : slot.recordingContexts) {
        for (auto& context : contexts) {
            result = context->reset();
            if (!result) { return result; }
        }
    }
    for (auto& context : slot.queues) {
        if (context.commandPool != nullptr) {
            result = context.commandPool->reset();
            if (!result) { return result; }
        }
    }
    phase.next("graph.frameBegin");
    preparationPhase.next("Frame begin");
    result = slot.frame.begin(frameIndex, 0, pipelined ? FrameSubmissionMode::Pipelined : FrameSubmissionMode::Joined);
    if (!result) { return result; }
    phase.next("graph.frameSetup");
    preparationPhase.next("Frame setup");
    for (const auto& point : desc.waitCompletions) {
        slot.frame.retain(std::make_shared<GPUCompletionPoint>(point));
    }
    // Every queue segment waits for output readers before reusing shared targets.
    // Frame dependencies retain their timeline semaphores until GPU completion.
    // Do not retire the external points here: a failed recording or destructive
    // graph change must still wait for the consumer that owns those resources.
    for (const auto& point : externalDependencies) {
        result = slot.frame.addDependency(point);
        if (!result) { slot.frame.cancel(); return result; }
    }
    impl_->recordedStructuralSceneStamp = structuralSceneStamp;
    impl_->recordedDynamicSceneStamp = dynamicSceneStamp;
    impl_->historyResources = desc.historyResources;
    preparationPhase.end();
    const auto cpuBegin = std::chrono::steady_clock::now();
    impl_->lastExecutionStats = RenderGraphExecutionStats{.executionId = frameIndex, .graphGeneration = impl_->profilingGeneration};
    impl_->lastExecutionStats.textureMemory = impl_->textureMemory;
    impl_->lastExecutionStats.bufferMemory = impl_->bufferMemory;
    impl_->lastExecutionStats.preparation = std::move(preparation.sections);
    impl_->lastExecutionStats.drainReasonMask = drainReasonMask;
    impl_->lastExecutionStats.externalCompletionCount = uint32_t(externalDependencies.size());
    impl_->lastExecutionStats.overlapBlockingPasses = std::move(overlapBlockingPasses);
    impl_->lastExecutionStats.pipelinedSubmission = pipelined;
    impl_->lastExecutionStats.submissionBlockingPasses = std::move(submissionBlockingPasses);
    impl_->lastExecutionStats.memoryPolicy = impl_->compileOptions.memoryPolicy;
    impl_->lastExecutionStats.maxFramesInFlight = slotCount;
    struct BoundaryCapture {
        CPUProfileRecorder recorder;
        std::vector<RenderGraphProfileSection>& output;
        ~BoundaryCapture() { output = std::move(recorder.sections); }
    } boundaryCapture{.output = impl_->lastExecutionStats.recordingBoundaries};
    auto* recordingProfile = desc.captureWorkerIntervals ? &boundaryCapture.recorder : nullptr;
    if (recordingProfile) { recordingProfile->sections.reserve(impl_->executionList.size() * 16); }
    const auto updateCpuTime = [&]() {
        scheduling.executeNs = schedulingCapture.elapsed();
        impl_->lastExecutionStats.scheduling = scheduling;
        impl_->lastExecutionStats.cpuMilliseconds = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cpuBegin).count();
        for (auto& timing : impl_->gpuTimingSlots) {
            if (timing.pending && timing.stats.executionId == frameIndex) {
                timing.stats.cpuMilliseconds = impl_->lastExecutionStats.cpuMilliseconds;
                timing.stats.submittedBatchCount = impl_->lastExecutionStats.submittedBatchCount;
                timing.stats.batchesSubmittedWhileRecording = impl_->lastExecutionStats.batchesSubmittedWhileRecording;
                timing.stats.scheduling = scheduling;
            }
        }
    };
    Impl::ExecutionCaptureScope captureScope{*impl_};
    std::vector<Impl::SubmissionSegment> segments;
    Impl::FrameProviderPlan providerPlan;
    const auto abort = [&](Result<> failure) {
        impl_->activePassSnapshots.clear();
        impl_->activePassHostBarrier.clear();
        impl_->recordingQueue = nullptr;
        impl_->historyResources = nullptr;
        impl_->activeGpuTimingSlot = nullptr;
        impl_->activeGpuTimingValid = false;
        for (auto& segment : segments) {
            if (!segment.accepted && segment.onCancelled) {
                segment.onCancelled();
                segment.onCancelled = nullptr;
            }
            segment.onAccepted = nullptr;
        }
        providerPlan.cancelPendingProducers();
        const bool discardAll = !slot.frame.hasAcceptedWork();
        // Roll back in reverse recording order before destroying individual
        // command buffers; container destruction order is not transaction order.
        slot.frame.cancel(); // Preserves resources for any accepted prefix.
        if (discardAll) {
            slot.commandBuffers.clear();
            for (auto& contexts : slot.recordingContexts) {
                for (auto& context : contexts) { (void)context->reset(); }
            }
            for (auto& context : slot.queues) {
                if (context.commandPool != nullptr) { (void)context.commandPool->reset(); }
            }
        }
        if (slot.frame.completion().isSubmitted()) {
            impl_->lastSubmittedCompletion = slot.frame.completion();
            impl_->hasSubmittedWork = true;
        }
        // Resource states were advanced while recording. Recompile before retrying.
        impl_->isCompiled = false;
        if (desc.historyResources != nullptr) {
            const bool hasLegacyImperativeHistory = std::any_of(impl_->executionList.begin(), impl_->executionList.end(),
                [](const Impl::CompiledNode& node) {
                    return !node.pass->supportsPipelinedSubmission() &&
                        std::none_of(node.reflection.fields().begin(), node.reflection.fields().end(),
                            [](const RenderGraphField& field) { return field.isTemporal(); });
                });
            if (hasLegacyImperativeHistory) {
                // A partially accepted legacy graph can still reference history.
                (void)slot.frame.wait();
                desc.historyResources->reset();
                (void)desc.historyResources->initialize(*impl_->device);
            }
        }
        updateCpuTime();
        impl_->finishExecutionCapture(RenderGraphExecutionSnapshotStatus::Failed, false, slot.frame.completion());
        return failure;
    };

    std::string log;
    ++impl_->executionFrameIndex;
    if (desc.historyResources != nullptr) { desc.historyResources->beginFrame(frameIndex); }
    impl_->graphHistoryResources.beginFrame(frameIndex);
    phase.next("graph.subsystemBegin");
    RenderSubsystemFrameEndScope subsystemFrameScope(
        desc.captureWorkerIntervals ? &impl_->lastExecutionStats.subsystems : nullptr);
    auto* subsystemProfile = subsystemFrameScope.profiler();
    if (const auto* view = impl_->renderView()) {
        if (auto* rig = impl_->subsystemHost->get<CharacterRigSubsystem>()) {
            const auto& eye = view->camera().eye;
            rig->setGazeCameraWorldPos(float3(eye[0], eye[1], eye[2]));
        }
    }
    result = impl_->subsystemHost->beginFrame(frameIndex, slot.frame.slotIndex(),
        desc.historyResources, log, &slot.frame, subsystemProfile);
    if (!result) {
        spdlog::error("[RenderGraph] Frame {}: {}", frameIndex, log);
        return abort(result);
    }
    subsystemFrameScope.endFrameOnExit(*impl_->subsystemHost);
    impl_->prepareViewCPU(frameIndex);

    // Acquire budgeted physical backings and resolve declarative temporal slots
    // before building the unified access plan and cross-frame hazard frontiers.
    result = impl_->acquireVersionPoolBackings(frameIndex, &slot.frame);
    if (!result) { return abort(result); }
    {
        std::string temporalLog;
        result = impl_->prepareTemporalResources(frameIndex, &slot.frame, temporalLog);
        if (!result) {
            spdlog::error("[RenderGraph] {}", temporalLog);
            return abort(result);
        }
    }

    bool crossFrameScheduled = false;
    phase.next("graph.record");
    impl_->beginDebugExecution(frameIndex, slot.frame.slotIndex());
    debugScope.observer = impl_->debugObserver;
    StreamerSubsystem* upload = impl_->streamerSubsystem();
    const auto requiredSubsystems = impl_->requiredSubsystemViews();
    uint32_t capturePassId = UINT32_MAX;
    const bool graphicsTimings = desc.graphicsQueue && impl_->gpuTimingSlots[0].queryPools[0];
    const auto beginSegment = [&](QueueType type, CommandRecordingContext* recording = nullptr,
        RenderGraphSegmentRole role = RenderGraphSegmentRole::Pass, CPUProfileRecorder* profile = nullptr) -> Result<> {
        Queue* queue = selectedQueue(type);
        Result<> created;
        auto& tracker = impl_->submissionTrackers[queue];
        if (tracker == nullptr) {
            tracker = std::make_unique<QueueSubmissionTracker>();
            created = tracker->initialize(*impl_->device, *queue);
            if (!created) { tracker.reset(); return created; }
        }
        CommandBuffer* commands = nullptr;
        if (recording) {
            CPUProfileScope scope(profile, "Prepare recording context");
            created = recording->prepare(slot.frame).transform([&](auto value) { commands = value; });
        } else {
            CommandPool* pool = nullptr;
            created = impl_->prepareCommandPool(slot, type, *queue, pool);
            if (!created) { return created; }
            CPUProfileScope scope(profile, "Allocate command buffer");
            std::unique_ptr<CommandBuffer> buffer;
            created = pool->createCommandBuffer().transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
            if (!created) { return created; }
            slot.commandBuffers.push_back(std::move(buffer));
            commands = slot.commandBuffers.back().get();
            scope.next("Begin command buffer");
            created = commands->begin(slot.frame.submissionContext());
        }
        if (!created) { return created; }
        segments.push_back({.queue = queue, .commandBuffer = commands});
        if (impl_->activeExecutionCapture) {
            const uint32_t queueId = impl_->captureQueue(queue);
            impl_->activeExecutionCapture->segments.push_back({.id = uint32_t(segments.size() - 1),
                .passId = capturePassId, .queueId = queueId,
                .role = role == RenderGraphSegmentRole::Pass && capturePassId == UINT32_MAX
                    ? RenderGraphSegmentRole::Prologue : role});
        }
        impl_->recordingQueue = queue;
        if (segments.size() == 1) {
            created = impl_->prepareView(*commands, frameIndex);
            if (created && graphicsTimings) { impl_->beginGpuTiming(*commands); }
            return created;
        }
        return {};
    };
    const auto addDependency = [&](size_t destination, size_t source) {
        auto& predecessors = segments[destination].predecessors;
        if (source != destination && std::find(predecessors.begin(), predecessors.end(), source) == predecessors.end()) {
            predecessors.push_back(source);
            if (impl_->activeExecutionCapture) {
                impl_->activeExecutionCapture->segments[destination].predecessors.push_back(uint32_t(source));
            }
        }
    };
    struct PendingBatch {
        size_t end = 0;
        uint64_t readyNs = 0;
        uint32_t captureId = UINT32_MAX;
        RecordedBatch commands;
    };
    std::map<size_t, PendingBatch> sealedBatches;
    size_t nextSubmission = 0;
    std::unordered_set<Queue*> startedQueues;
    // Seal contiguous commands only. Merging across another queue can introduce
    // a cycle (graphics A -> compute B -> graphics C).
    const auto sealRange = [&](size_t first, size_t end, bool coalesce = false, uint64_t readyNs = 0) -> Result<> {
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::sealNs);
        while (first < end) {
            size_t last = first + 1;
            while (coalesce && last < end && segments[last].queue->sameQueue(*segments[first].queue)) { ++last; }
            std::vector<CommandBuffer*> commands;
            for (size_t i = first; i < last; ++i) { commands.push_back(segments[i].commandBuffer); }
            PendingBatch batch{.end = last, .readyNs = readyNs ? readyNs : schedulingCapture.elapsed()};
            auto sealed = batch.commands.seal(slot.frame, commands);
            if (!sealed) { return sealed; }
            if (impl_->activeExecutionCapture) {
                auto& capture = *impl_->activeExecutionCapture;
                batch.captureId = uint32_t(capture.batches.size());
                auto& captured = capture.batches.emplace_back();
                captured.id = batch.captureId;
                captured.queueId = capture.segments[first].queueId;
                for (size_t index = first; index < last; ++index) {
                    captured.segmentIds.push_back(uint32_t(index));
                    capture.segments[index].recorded = true;
                }
            }
            sealedBatches.emplace(first, std::move(batch));
            first = last;
        }
        return {};
    };
    const auto finishRecordings = [&](size_t first, size_t end, bool coalesce = false, uint64_t readyNs = 0) -> Result<> {
        const uint64_t recorded = readyNs ? readyNs : schedulingCapture.elapsed();
        for (size_t index = first; index < end; ++index) {
            segments[index].readyNs = recorded;
            if (impl_->activeExecutionCapture) { impl_->activeExecutionCapture->segments[index].recorded = true; }
        }
        // Joined batches are planned over the entire frame, independently of
        // recording lanes and worker waves. Pipelined keeps its early sealing.
        return pipelined ? sealRange(first, end, coalesce, recorded) : Result<>{};
    };
    const auto sealJoinedRecordings = [&]() -> Result<> {
        std::vector<Queue*> queues;
        std::vector<size_t> queueIds;
        for (const auto& segment : segments) {
            const auto found = std::find_if(queues.begin(), queues.end(),
                [&](Queue* queue) { return queue->sameQueue(*segment.queue); });
            queueIds.push_back(size_t(found - queues.begin()));
            if (found == queues.end()) { queues.push_back(segment.queue); }
        }
        std::vector<bool> signalBoundaries(segments.size(), false);
        for (size_t index = 0; index < segments.size(); ++index) {
            // A detached readback waits on this batch and can overlap later passes.
            if (segments[index].submitReadback) { signalBoundaries[index] = true; }
            for (size_t predecessor : segments[index].predecessors) {
                if (queueIds[predecessor] != queueIds[index]) { signalBoundaries[predecessor] = true; }
            }
        }
        // An ALL_COMMANDS wait on a later producer covers earlier submissions
        // on that actual queue, even when their Queue wrappers differ.
        std::vector<std::vector<size_t>> waitedProducers(queues.size(), std::vector<size_t>(queues.size(), SIZE_MAX));
        std::vector<std::unordered_map<Semaphore*, uint64_t>> waitedCommands(queues.size());
        size_t first = 0;
        uint64_t readyNs = 0;
        for (size_t index = 0; index < segments.size(); ++index) {
            const size_t queueId = queueIds[index];
            bool newWait = false;
            for (size_t predecessor : segments[index].predecessors) {
                const size_t sourceQueue = queueIds[predecessor];
                if (sourceQueue == queueId) { continue; }
                auto& waited = waitedProducers[queueId][sourceQueue];
                if (waited == SIZE_MAX || predecessor > waited) {
                    newWait = true;
                    waited = predecessor;
                }
            }
            // Opaque uploads and private resources attach waits directly to
            // commands. Do not hoist a new wait onto preceding independent work.
            for (const auto& wait : segments[index].commandBuffer->dependencyWaits()) {
                auto [found, inserted] = waitedCommands[queueId].try_emplace(wait.semaphore, wait.value);
                if (inserted || wait.value > found->second) {
                    newWait = true;
                    found->second = wait.value;
                }
            }
            if (!segments[index].crossFrameWaits.empty()) {
                newWait = true;
            }
            if (index > first && (queueIds[index - 1] != queueId || signalBoundaries[index - 1] || newWait)) {
                auto sealed = sealRange(first, index, true, readyNs);
                if (!sealed) { return sealed; }
                first = index;
                readyNs = 0;
            }
            readyNs = std::max(readyNs, segments[index].readyNs);
        }
        return sealRange(first, segments.size(), true, readyNs);
    };
    // Stable graph order preserves actual-queue order even when queue wrappers
    // alias. A consumer is never submitted against a merely reserved signal.
    const auto submitReady = [&](bool whileRecording = false) -> Result<> {
        for (;;) {
            auto ready = sealedBatches.find(nextSubmission);
            if (ready == sealedBatches.end()) { return {}; }
            const size_t end = ready->second.end;
            Queue* queue = segments[nextSubmission].queue;
            RenderGraphExecutionBatchSnapshot* capturedBatch = impl_->activeExecutionCapture
                ? &impl_->activeExecutionCapture->batches[ready->second.captureId] : nullptr;
            std::vector<SemaphoreSubmitDesc> waits;
            if (!startedQueues.contains(queue)) {
                waits = initialWaits;
                if (capturedBatch && !crossFrameScheduled && impl_->lastSubmittedCompletion.isSubmitted()) {
                    capturedBatch->waitReasons.push_back("Conservative prior-frame aggregate wait");
                }
            }
            if (capturedBatch) { capturedBatch->externalWaitCount = uint32_t(waits.size()); }
            for (size_t i = nextSubmission; i < end; ++i) {
                for (const auto& crossWait : segments[i].crossFrameWaits) {
                    const size_t beforeCount = waits.size();
                    auto appended = crossWait.appendWaits(waits);
                    if (!appended) { return appended; }
                    if (waits.size() > beforeCount) {
                        impl_->lastExecutionStats.crossFrameWaitCount += uint32_t(waits.size() - beforeCount);
                    }
                }
                if (capturedBatch) {
                    for (const auto& reason : segments[i].crossFrameWaitReasons) {
                        capturedBatch->waitReasons.push_back(reason);
                    }
                }
                for (size_t predecessor : segments[i].predecessors) {
                    if (predecessor >= nextSubmission && predecessor < end) { continue; }
                    const auto& producer = segments[predecessor];
                    if (!producer.completion.isSubmitted()) { return makeError(Error::InvalidArgument); }
                    if (!producer.queue->sameQueue(*queue)) {
                        auto appended = producer.completion.appendWaits(waits);
                        if (!appended) { return appended; }
                        if (capturedBatch && std::find(capturedBatch->waitPredecessors.begin(),
                                capturedBatch->waitPredecessors.end(), uint32_t(predecessor)) == capturedBatch->waitPredecessors.end()) {
                            capturedBatch->waitPredecessors.push_back(uint32_t(predecessor));
                            capturedBatch->waitReasons.push_back("Intra-frame cross-queue wait on S" + std::to_string(predecessor));
                        }
                    }
                }
            }
            SubmissionReceipt receipt;
            const uint64_t submitBegin = schedulingCapture.elapsed();
            if (capturedBatch) { capturedBatch->semaphoreWaitCount = uint32_t(waits.size()); }
            auto accepted = impl_->submissionTrackers.at(queue)->submitBatch(ready->second.commands, {
                .waitSemaphores = waits,
            }, slot.frame).transform([&](auto value) { receipt = std::move(value); });
            if (!accepted) { return accepted; }
            if (capturedBatch) {
                capturedBatch->accepted = true;
                for (size_t index = nextSubmission; index < end; ++index) {
                    auto& captured = impl_->activeExecutionCapture->segments[index];
                    captured.accepted = true;
                    captured.completionKnown = true;
                }
            }
            if (scheduling.enabled) {
                const uint64_t delay = submitBegin - ready->second.readyNs;
                scheduling.readyDelayNs += delay;
                scheduling.maxReadyDelayNs = std::max(scheduling.maxReadyDelayNs, delay);
                if (!scheduling.firstSubmitNs) { scheduling.firstSubmitNs = submitBegin; }
                if (!scheduling.firstPassSubmitNs && std::any_of(segments.begin() + nextSubmission, segments.begin() + end,
                        [](const auto& segment) { return segment.passWork; })) { scheduling.firstPassSubmitNs = submitBegin; }
            }
            startedQueues.insert(queue);
            for (size_t i = nextSubmission; i < end; ++i) {
                segments[i].completion = receipt.completion();
                segments[i].accepted = true;
                for (auto& access : segments[i].acceptedAccesses) {
                    access.completion = receipt.completion();
                    impl_->crossFrameTracker.commitAcceptedAccess(access);
                    impl_->versionPool.updateBackingState(access.backingAllocationId, access.state);
                }
                segments[i].acceptedAccesses.clear();
                if (!segments[i].temporalPublications.empty()) {
                    auto temporalCommitted = Impl::commitTemporalPublications(segments[i].temporalPublications);
                    segments[i].temporalPublications.clear();
                    if (!temporalCommitted) { return temporalCommitted; }
                }
                if (segments[i].onAccepted) {
                    segments[i].onAccepted(receipt.completion());
                    segments[i].onAccepted = nullptr;
                    segments[i].onCancelled = nullptr;
                }
                if (segments[i].submitReadback) {
                    auto submitted = segments[i].submitReadback(receipt.completion());
                    if (!submitted) { return submitted; }
                }
            }
            ++impl_->lastExecutionStats.submittedBatchCount;
            if (whileRecording) { ++impl_->lastExecutionStats.batchesSubmittedWhileRecording; }
            nextSubmission = end;
            sealedBatches.erase(ready);
        }
    };
    RenderGraphExecutionContext::ParallelRecorder parallel;
    if (desc.computeQueue && desc.graphicsQueue && desc.computeQueue->type() != QueueType::Copy &&
        !desc.computeQueue->sameQueue(*desc.graphicsQueue)) {
        parallel = [&](RenderGraphExecutionContext& context,
            const RenderGraphExecutionContext::CommandRecorder& compute,
            const RenderGraphExecutionContext::CommandRecorder& graphics) -> Result<> {
            const size_t producer = segments.size() - 1;
            if (segments[producer].queue != desc.graphicsQueue ||
                segments[producer].commandBuffer != &context.commandBuffer()) { return makeError(Error::InvalidArgument); }
            Result<> result = segments[producer].commandBuffer->end();
            if (!result) { return result; }
            result = beginSegment(QueueType::Compute, nullptr, RenderGraphSegmentRole::ComputeBranch);
            if (!result) { return result; }
            const size_t software = segments.size() - 1;
            segments[software].passWork = true;
            addDependency(software, producer);
            result = compute(*segments[software].commandBuffer);
            if (result) { result = segments[software].commandBuffer->end(); }
            if (!result) { return result; }
            result = beginSegment(QueueType::Graphics, nullptr, RenderGraphSegmentRole::GraphicsBranch);
            if (!result) { return result; }
            const size_t hardware = segments.size() - 1;
            segments[hardware].passWork = true;
            addDependency(hardware, producer); // Deliberately independent of software.
            // Context-based stage recording must follow the graphics branch's
            // live commands. Disable another fork until this branch has joined.
            {
                struct RestoreParallelRecorder {
                    RenderGraphExecutionContext::ParallelRecorder& target;
                    RenderGraphExecutionContext::ParallelRecorder saved;
                    ~RestoreParallelRecorder() { target = std::move(saved); }
                } restore{context.parallelRecorder_, std::move(context.parallelRecorder_)};
                context.commandBuffer_ = segments[hardware].commandBuffer;
                result = graphics(*segments[hardware].commandBuffer);
            }
            if (result) { result = segments[hardware].commandBuffer->end(); }
            if (!result) { return result; }
            result = beginSegment(QueueType::Graphics, nullptr, RenderGraphSegmentRole::Join);
            if (!result) { return result; }
            const size_t join = segments.size() - 1;
            segments[join].passWork = true;
            addDependency(join, hardware);
            addDependency(join, software);
            context.commandBuffer_ = segments[join].commandBuffer;
            ++impl_->lastExecutionStats.asyncComputeBranches;
            return {};
        };
    }
    // Explicit subsystem requirements and scene texture feedback get graphics
    // prologue/epilogue boundaries because their private resource accesses are
    // not graph fields. Feedback readback follows every consumer at the epilogue.
    if (subsystemCommands) {
        result = beginSegment(QueueType::Graphics);
        if (!result) { return abort(result); }
        auto& commands = *segments.back().commandBuffer;
        result = impl_->subsystemHost->recordPreGraph(commands,
            upload != nullptr ? upload->streamer() : nullptr, requiredSubsystems, log, subsystemProfile);
        if (!result) {
            std::string cleanupLog;
            (void)impl_->subsystemHost->recordPostGraph(commands,
                upload != nullptr ? upload->streamer() : nullptr, requiredSubsystems, cleanupLog, subsystemProfile);
            return abort(result);
        }
        if (upload != nullptr) {
            result = upload->flush(commands);
            if (!result) { return abort(result); }
        }
        result = commands.end();
        if (!result) { return abort(result); }
    }

    // Keep graph timestamps on graphics and join other queues at the end.
    // The start timestamp must not gate independent compute/copy work.
    if (!subsystemCommands && graphicsTimings) {
        result = beginSegment(QueueType::Graphics);
        if (result) { result = segments.back().commandBuffer->end(); }
        if (!result) { return abort(result); }
    }

    // Resolve declarative resource requests, build the unified GraphAccessPlan
    // (covering graph, temporal, and Provider resources), evaluate cross-frame
    // scheduling contracts, and schedule conditional hidden ProviderProducer
    // segments BEFORE any pass recording begins.
    {
        std::string requestLog;
        result = impl_->prepareResourceRequests(frameIndex, providerPlan, requestLog);
        if (!result) {
            spdlog::error("[RenderGraph] {}", requestLog);
            return abort(result);
        }
        for (const auto& snapshot : providerPlan.passSnapshots) {
            if (snapshot) { slot.frame.retain(snapshot); }
        }
    }
    std::vector<uint32_t> providerQueues;
    providerQueues.reserve(providerPlan.producerWorks.size());
    for (const auto& work : providerPlan.producerWorks) {
        Queue* queue = selectedQueue(work.preferredQueue);
        const auto found = std::find_if(nativeQueues.begin(), nativeQueues.end(),
            [&](Queue* previous) { return previous->sameQueue(*queue); });
        const uint32_t identity = uint32_t(found - nativeQueues.begin());
        if (found == nativeQueues.end()) { nativeQueues.push_back(queue); }
        providerQueues.push_back(identity);
    }
    result = impl_->buildAccessPlan(accessQueues, &providerPlan, providerQueues, nativeQueues);
    if (!result) { return abort(result); }

    // Evaluate explicit opt-in proof for per-resource cross-frame scheduling.
    // Any unmigrated pass, opaque subsystem, debug observer, or undeclared external
    // domain falls back conservatively to prior-frame aggregate completion ordering.
    std::vector<std::string> conservativeFallbackReasons;
    std::unordered_set<std::string> seenConservativeReasons;
    const auto pushConservativeReason = [&](std::string reason) {
        if (seenConservativeReasons.insert(reason).second) {
            conservativeFallbackReasons.push_back(std::move(reason));
        }
    };
    if (drainReasonMask != 0) {
        pushConservativeReason("Prior-frame CPU drain active (overlap-blocking pass or scene revision change)");
    }
    if (subsystemCommands) {
        pushConservativeReason("Opaque subsystem pre/post-graph commands active");
    }
    if (impl_->debugObserver != nullptr) {
        pushConservativeReason("Debug capture observer attached");
    }
    for (const auto& contract : providerPlan.externalDomains) {
        if (contract.hasUndeclaredImplicitAccesses) {
            pushConservativeReason("Declared external domain '" + contract.domainName + "' (" +
                renderGraphResourceOwnershipName(contract.ownership) + "): " +
                (contract.conservativeReason.empty() ? "undeclared implicit accesses" : contract.conservativeReason));
        }
    }
    for (const auto& node : impl_->executionList) {
        if (!node.pass->supportsCrossFrameResourceScheduling()) {
            pushConservativeReason("Pass '" + node.name + "' does not opt into supportsCrossFrameResourceScheduling()");
        }
        if (node.preparedScene || node.sceneDependency.source != RenderGraphSceneSource::None) {
            pushConservativeReason("Pass '" + node.name + "' depends on prepared scene/streaming state");
        }
        for (const RenderSubsystemId subId : node.pass->requiredSubsystems()) {
            const IRenderSubsystem* subsystem = impl_->subsystemHost ? impl_->subsystemHost->get(subId) : nullptr;
            const auto* provider = dynamic_cast<const IRenderGraphResourceProvider*>(subsystem);
            if (provider != nullptr) {
                if (auto contract = provider->externalDomainContract(); contract && contract->hasUndeclaredImplicitAccesses) {
                    pushConservativeReason("Subsystem '" + contract->domainName + "' (" +
                        renderGraphResourceOwnershipName(contract->ownership) + "): " +
                        (contract->conservativeReason.empty() ? "undeclared implicit accesses" : contract->conservativeReason));
                }
            } else {
                pushConservativeReason("Pass '" + node.name + "' requires unmigrated subsystem '" + std::string(subId) + "'");
            }
        }
        if (auto contract = node.pass->externalDomainContract(); contract && contract->hasUndeclaredImplicitAccesses) {
            pushConservativeReason("Pass '" + node.name + "' external domain '" + contract->domainName +
                "' (" + renderGraphResourceOwnershipName(contract->ownership) + "): " +
                (contract->conservativeReason.empty() ? "undeclared implicit accesses" : contract->conservativeReason));
        }
    }
    crossFrameScheduled = conservativeFallbackReasons.empty();

    const size_t providerPassCount = impl_->accessPlanPassOffset;
    std::vector<std::vector<GPUCompletionPoint>> producerCrossFrameWaits(providerPassCount);
    std::vector<std::vector<std::string>> producerCrossFrameWaitReasons(providerPassCount);
    std::vector<std::vector<AcceptedCrossFrameAccess>> producerAcceptedAccesses(providerPassCount);
    std::vector<std::vector<GPUCompletionPoint>> passCrossFrameWaits(impl_->executionList.size());
    std::vector<std::vector<std::string>> passCrossFrameWaitReasons(impl_->executionList.size());
    std::vector<std::vector<AcceptedCrossFrameAccess>> passAcceptedAccesses(impl_->executionList.size());
    {
        std::unordered_set<uint64_t> writtenInCurrentFrame;
        std::unordered_map<uint64_t, std::unordered_set<Queue*>> readQueuesInCurrentFrame;
        const auto planUnit = [&](
            const std::string& unitName,
            Queue* unitQueue,
            const GraphAccessPassPlan& unitPlan,
            std::vector<GPUCompletionPoint>& outWaits,
            std::vector<std::string>& outWaitReasons,
            std::vector<AcceptedCrossFrameAccess>& outAccepted) {
            for (const auto& use : unitPlan.uses) {
                if (use.resource >= impl_->accessResources.size() || impl_->accessResources[use.resource] == nullptr) {
                    continue;
                }
                const RenderGraphResource& res = *impl_->accessResources[use.resource];
                const uint64_t backingId = Impl::backingAllocationIdFor(res);
                if (backingId == 0) {
                    if (crossFrameScheduled) {
                        crossFrameScheduled = false;
                        pushConservativeReason("Pass '" + unitName + "' uses resource with unknown backingAllocationId");
                    }
                    continue;
                }
                const QueueAccessBits resAccess = Impl::resourceQueueAccessBits(res);
                const bool exclusiveOwnership = Impl::isExclusiveQueueOwnership(res);
                const bool hasPlannedOwnershipTransfer =
                    std::any_of(unitPlan.barriers.begin(), unitPlan.barriers.end(),
                        [&](const GraphAccessBarrier& barrier) {
                            return barrier.resource == use.resource &&
                                barrier.queueOwnership == GraphAccessQueueOwnershipOp::Acquire;
                        }) ||
                    std::any_of(unitPlan.postBarriers.begin(), unitPlan.postBarriers.end(),
                        [&](const GraphAccessBarrier& barrier) {
                            return barrier.resource == use.resource &&
                                barrier.queueOwnership == GraphAccessQueueOwnershipOp::Release;
                        });
                const bool crossesUnsharedQueue = exclusiveOwnership && !hasPlannedOwnershipTransfer &&
                    unitQueue != nullptr &&
                    (resAccess == QueueAccessBits::None ||
                        (!hasFlag(resAccess, Impl::queueAccessBitForQueue(unitQueue->type())) &&
                            (desc.graphicsQueue == nullptr || !unitQueue->sameQueue(*desc.graphicsQueue))));
                if (crossesUnsharedQueue) {
                    crossFrameScheduled = false;
                    pushConservativeReason("Exclusive/unshared queue-family ownership on '" + unitName +
                        "' (#60 conservative boundary)");
                }
                const bool layoutChanged = res.type == RenderGraphResourceType::Texture2D &&
                    std::any_of(unitPlan.barriers.begin(), unitPlan.barriers.end(),
                        [&](const GraphAccessBarrier& barrier) {
                            return barrier.resource == use.resource && barrier.before != barrier.after;
                        });
                const bool mutatesResource = use.writes || layoutChanged;
                if (crossFrameScheduled && !writtenInCurrentFrame.contains(backingId)) {
                    const bool needsPlan = mutatesResource || readQueuesInCurrentFrame[backingId].insert(unitQueue).second;
                    if (needsPlan) {
                        const auto plannedAccess = impl_->crossFrameTracker.planAccess(
                            backingId, unitName, res.type, unitQueue, use.state, mutatesResource, exclusiveOwnership);
                        if (plannedAccess.requiresConservativeFallback) {
                            crossFrameScheduled = false;
                            pushConservativeReason(plannedAccess.conservativeReason);
                        } else {
                            for (const auto& wait : plannedAccess.waits) {
                                outWaits.push_back(wait);
                                slot.frame.retain(std::make_shared<GPUCompletionPoint>(wait));
                            }
                            for (const auto& reason : plannedAccess.waitReasons) {
                                outWaitReasons.push_back(reason);
                            }
                        }
                    }
                    if (mutatesResource) {
                        writtenInCurrentFrame.insert(backingId);
                    }
                }
                outAccepted.push_back(AcceptedCrossFrameAccess{
                    .backingAllocationId = backingId,
                    .logicalId = res.logicalResourceId != 0
                        ? LogicalResourceId{.value = res.logicalResourceId, .name = unitName}
                        : makeLogicalResourceId("render.graph", unitName),
                    .version = {},
                    .type = res.type,
                    .frameIndex = frameIndex,
                    .queue = unitQueue,
                    .state = use.state,
                    .scope = use.scope,
                    .writes = use.writes,
                    .layoutChanged = layoutChanged,
                    .exclusiveQueueOwnership = exclusiveOwnership,
                    .completion = {},
                    .passName = unitName,
                });
            }
        };

        for (size_t prodIndex = 0; prodIndex < providerPassCount; ++prodIndex) {
            Queue* prodQueue = nativeQueues[providerQueues[prodIndex]];
            planUnit(
                providerPlan.producerWorks[prodIndex].debugName,
                prodQueue,
                impl_->accessPlan.passes[prodIndex],
                producerCrossFrameWaits[prodIndex],
                producerCrossFrameWaitReasons[prodIndex],
                producerAcceptedAccesses[prodIndex]);
        }
        for (size_t passIndex = 0; passIndex < impl_->executionList.size(); ++passIndex) {
            const auto& node = impl_->executionList[passIndex];
            Queue* passQueue = nativeQueues[accessQueues[passIndex]];
            planUnit(
                node.name,
                passQueue,
                impl_->accessPlan.passes[providerPassCount + passIndex],
                passCrossFrameWaits[passIndex],
                passCrossFrameWaitReasons[passIndex],
                passAcceptedAccesses[passIndex]);
        }
    }

    if (!crossFrameScheduled) {
        for (auto& waits : producerCrossFrameWaits) { waits.clear(); }
        for (auto& reasons : producerCrossFrameWaitReasons) { reasons.clear(); }
        for (auto& waits : passCrossFrameWaits) { waits.clear(); }
        for (auto& reasons : passCrossFrameWaitReasons) { reasons.clear(); }
        // Conservative path: shared graph targets/history remain ordered across
        // frames via the previous graph's aggregate completion point.
        result = impl_->lastSubmittedCompletion.appendWaits(initialWaits);
        if (!result) { return abort(result); }
        slot.frame.retain(std::make_shared<GPUCompletionPoint>(impl_->lastSubmittedCompletion));
    }

    const auto poolStats = impl_->versionPool.stats();
    const uint64_t managedBytes = impl_->textureMemory.backingBytes + impl_->bufferMemory.backingBytes + poolStats.extraVersionBytes;
    impl_->peakManagedVramBytes = std::max(impl_->peakManagedVramBytes, managedBytes);
    impl_->lastExecutionStats.crossFrameResourceScheduled = crossFrameScheduled;
    impl_->lastExecutionStats.extraVersionCount = poolStats.extraVersionCount;
    impl_->lastExecutionStats.extraVersionBytes = poolStats.extraVersionBytes;
    impl_->lastExecutionStats.graphManagedVramBytes = managedBytes;
    impl_->lastExecutionStats.peakManagedVramBytes = impl_->peakManagedVramBytes;
    {
        std::unordered_map<uint64_t, uint64_t> provBytes;
        std::unordered_map<uint64_t, uint64_t> histBytes;
        for (const auto* source : impl_->accessResources) {
            if (!source || source->type == RenderGraphResourceType::AccelerationStructure) { continue; }
            const ResourceMemoryInfo mem = source->type == RenderGraphResourceType::Buffer
                ? source->buffer->memoryInfo() : source->texture->memoryInfo();
            const uint64_t bid = mem.backingAllocationId != 0 ? mem.backingAllocationId : mem.allocationId;
            const uint64_t bsz = mem.backingSizeBytes != 0 ? mem.backingSizeBytes : mem.sizeBytes;
            if (bid == 0) { continue; }
            if (impl_->frameProviderByResource.contains(source)) {
                provBytes[bid] = std::max(provBytes[bid], bsz);
            } else if (impl_->frameTemporalByResource.contains(source)) {
                histBytes[bid] = std::max(histBytes[bid], bsz);
            }
        }
        for (const auto& [bid, bsz] : provBytes) { impl_->lastExecutionStats.providerManagedVramBytes += bsz; }
        for (const auto& [bid, bsz] : histBytes) { impl_->lastExecutionStats.historyManagedVramBytes += bsz; }
        if (impl_->device != nullptr) {
            const DeviceMemoryBudget budget = impl_->device->memoryBudget();
            impl_->lastExecutionStats.deviceTrackedVramBytes = budget.trackedDeviceLocalBytes;
            impl_->peakDeviceTrackedVramBytes = std::max({impl_->peakDeviceTrackedVramBytes,
                budget.trackedDeviceLocalBytes, budget.peakTrackedDeviceLocalBytes});
            impl_->lastExecutionStats.peakDeviceTrackedVramBytes = impl_->peakDeviceTrackedVramBytes;
            if (budget.driverBudget && budget.primaryDeviceLocalHeap < budget.heaps.size()) {
                impl_->lastExecutionStats.driverDeviceVramAvailable = true;
                impl_->lastExecutionStats.driverDeviceVramBytes = budget.heaps[budget.primaryDeviceLocalHeap].usageBytes;
                impl_->peakDriverDeviceVramBytes = std::max(impl_->peakDriverDeviceVramBytes,
                    impl_->lastExecutionStats.driverDeviceVramBytes);
                impl_->lastExecutionStats.peakDriverDeviceVramBytes = impl_->peakDriverDeviceVramBytes;
            }
        }
    }
    impl_->lastExecutionStats.conservativeFallbackReasons = conservativeFallbackReasons;

    impl_->beginExecutionCapture(frameIndex, false, nativeQueues, accessQueues);
    if (impl_->activeExecutionCapture) {
        impl_->activeExecutionCapture->pipelinedSubmission = pipelined;
        impl_->activeExecutionCapture->crossFrameResourceScheduled = crossFrameScheduled;
        impl_->activeExecutionCapture->conservativeFallbackReasons = conservativeFallbackReasons;
        // Backfill prologue segments opened before prepareResourceRequests().
        for (size_t seg = 0; seg < segments.size(); ++seg) {
            const uint32_t queueId = impl_->captureQueue(segments[seg].queue);
            impl_->activeExecutionCapture->segments.push_back({
                .id = uint32_t(seg),
                .passId = UINT32_MAX,
                .queueId = queueId,
                .role = RenderGraphSegmentRole::Prologue,
                .debugName = "Subsystem Prologue",
            });
        }
    }

    std::vector<size_t> producerSegments(providerPlan.producerWorks.size(), SIZE_MAX);
    capturePassId = UINT32_MAX;
    for (size_t prodIndex = 0; prodIndex < providerPlan.producerWorks.size(); ++prodIndex) {
        auto& work = providerPlan.producerWorks[prodIndex];
        result = beginSegment(work.preferredQueue, nullptr, RenderGraphSegmentRole::ProviderProducer);
        if (!result) { return abort(result); }
        const size_t segIndex = segments.size() - 1;
        if (impl_->activeExecutionCapture && segIndex < impl_->activeExecutionCapture->segments.size()) {
            impl_->activeExecutionCapture->segments[segIndex].debugName = work.debugName;
        }
        producerSegments[prodIndex] = segIndex;
        segments[segIndex].onAccepted = std::move(work.onAccepted);
        segments[segIndex].onCancelled = std::move(work.onCancelled);
        work.onAccepted = nullptr;
        work.onCancelled = nullptr;
        if (subsystemCommands) { addDependency(segIndex, 0); }
        for (const size_t predecessor : impl_->accessPlan.passes[prodIndex].predecessors) {
            if (predecessor < producerSegments.size() && producerSegments[predecessor] != SIZE_MAX) {
                addDependency(segIndex, producerSegments[predecessor]);
            }
        }
        for (uint64_t prereqKey : work.prerequisiteDedupKeys) {
            const auto found = providerPlan.producerByDedupKey.find(prereqKey);
            if (found != providerPlan.producerByDedupKey.end() && producerSegments[found->second] != SIZE_MAX) {
                addDependency(segIndex, producerSegments[found->second]);
            }
        }
        if (crossFrameScheduled) {
            segments[segIndex].crossFrameWaits = std::move(producerCrossFrameWaits[prodIndex]);
            segments[segIndex].crossFrameWaitReasons = std::move(producerCrossFrameWaitReasons[prodIndex]);
        }
        segments[segIndex].acceptedAccesses = std::move(producerAcceptedAccesses[prodIndex]);
        for (const auto& wait : work.waitCompletions) {
            if (wait.valid() && wait.isSubmitted() && !wait.isCancelled()) {
                segments[segIndex].crossFrameWaits.push_back(wait);
                segments[segIndex].crossFrameWaitReasons.push_back(
                    "Provider producer dependency: " + work.debugName);
                slot.frame.retain(std::make_shared<GPUCompletionPoint>(wait));
            }
        }
        result = impl_->applyProviderProducerReadBarriers(*segments[segIndex].commandBuffer, prodIndex);
        if (!result) { return abort(result); }
        std::string producerLog;
        result = work.record(*segments[segIndex].commandBuffer, producerLog);
        if (!result) {
            if (!producerLog.empty()) {
                spdlog::error("[RenderGraph] Provider producer '{}' failed: {}", work.debugName, producerLog);
            }
            return abort(result);
        }
        result = impl_->applyProviderProducerPostBarriers(*segments[segIndex].commandBuffer, prodIndex);
        if (!result) { return abort(result); }
        result = segments[segIndex].commandBuffer->end();
        if (!result) { return abort(result); }
    }

    std::vector<size_t> passCompletions(impl_->executionList.size(), SIZE_MAX);
    result = finishRecordings(0, segments.size());
    if (result && pipelined) { result = submitReady(); }
    if (!result) { return abort(result); }
    // Subsystem hooks can write private GPU resources, so their prologue is an
    // ordering boundary. A timing-only prologue has no such producer accesses.
    size_t orderingBoundary = subsystemCommands ? 0 : SIZE_MAX;
    const auto taskSystem = task::detail::tryAcquireTaskSystem();
    const uint32_t workerLimit = taskSystem && !task::isInsideTaskCallback() && !impl_->debugObserver
        ? std::max(1u, std::min(taskSystem->workerCount(), desc.recordingWorkerLimit ? desc.recordingWorkerLimit : 8u)) : 1u;
    impl_->preparationWorkerLimit = workerLimit;
    impl_->preparationBatchWorkload = desc.preparationBatchWorkload;
    auto* workerIntervals = desc.captureWorkerIntervals ? &impl_->lastExecutionStats.workerIntervals : nullptr;
    struct RecordingBatch {
        CommandRecordingContext* context = nullptr;
        size_t first = 0;
        uint64_t workload = 0;
        std::vector<std::unique_ptr<Impl::NodeRecording>> nodes;
        Result<> result = makeError(Error::Failure);
        std::atomic<bool> done = false;
        bool sealed = false;
        uint64_t readyNs = 0;
        profiling::SchedulingMetrics scheduling;
    };
    std::vector<std::unique_ptr<RecordingBatch>> batches;
    std::unordered_set<RenderGraphResource*> pendingAccelerationStructurePublications;
    const auto flushRecordings = [&]() -> Result<> {
        if (batches.empty()) { return {}; }
        CPUProfileScope scope(recordingProfile, "Flush recording batches");
        phase.next("graph.recordBatches", batches.size());
        std::mutex completionMutex;
        std::condition_variable completionCv;
        size_t completedBatches = 0;
        const auto record = [&](RecordingBatch& batch) {
            profiling::SchedulingCapture workerCapture(scheduling.enabled ? &batch.scheduling : nullptr, schedulingCapture.origin());
            try {
                batch.result = batch.context->record([&]() -> Result<> {
                    for (auto& node : batch.nodes) {
                        auto recorded = impl_->recordNode(*node, workerIntervals != nullptr);
                        if (!recorded) { return recorded; }
                    }
                    return {};
                });
            } catch (const std::exception& error) {
                spdlog::error("[RenderGraph] Recording task failed: {}", error.what());
                batch.result = makeError(Error::Failure);
            } catch (...) { batch.result = makeError(Error::Failure); }
            batch.readyNs = workerCapture.elapsed();
            {
                std::lock_guard lock(completionMutex);
                batch.done.store(true, std::memory_order_release);
                ++completedBatches;
            }
            completionCv.notify_one();
        };
        Result<> submitted;
        const auto collectBatches = [&]() {
            // Observe every completed failure before accepting another batch.
            for (const auto& batch : batches) {
                if (batch->done.load(std::memory_order_acquire) && !batch->result) {
                    submitted = batch->result;
                    return;
                }
            }
            if (!submitted) { return; }
            for (auto& batch : batches) {
                if (!batch->sealed && batch->done.load(std::memory_order_acquire)) {
                    for (size_t k = 0; k < batch->nodes.size(); ++k) {
                        segments[batch->first + k].temporalPublications =
                            std::move(batch->nodes[k]->temporalPublications);
                    }
                    submitted = finishRecordings(batch->first, batch->first + batch->nodes.size(), true, batch->readyNs);
                    if (!submitted) { return; }
                    batch->sealed = true;
                }
            }
            if (pipelined) {
                const bool recording = std::any_of(batches.begin(), batches.end(),
                    [](const auto& batch) { return !batch->done.load(std::memory_order_acquire); });
                submitted = submitReady(recording);
            }
        };
        bool completed = true;
        if (batches.size() > 1) {
            task::TaskGraph graph("Render graph recording");
            for (auto& batch : batches) {
                auto* work = batch.get();
                graph.addTask({.name = "Record " + work->nodes.front()->node->name, .category = "Render recording",
                    .userTag = work->workload}, [&, work] { record(*work); });
            }
            auto run = taskSystem->submit(std::move(graph));
            if (!run) { return makeError(Error::Failure); }
            impl_->lastExecutionStats.recordingTaskCount += uint32_t(batches.size());
            for (const auto& batch : batches) { impl_->lastExecutionStats.parallelRecordedPassCount += uint32_t(batch->nodes.size()); }
            try {
                if (pipelined) {
                    while (!run->isComplete()) {
                        size_t observedCompletions;
                        {
                            std::lock_guard lock(completionMutex);
                            observedCompletions = completedBatches;
                        }
                        collectBatches();
                        if (!submitted || observedCompletions == batches.size()) { break; }
                        std::unique_lock lock(completionMutex);
                        // Bounded polling also handles TaskSystem shutdown cancelling
                        // a job before it can publish done. The predicate preserves
                        // notifications arriving during collection/submission.
                        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::waitNs);
                        completionCv.wait_for(lock, std::chrono::milliseconds(1), [&] {
                            return completedBatches != observedCompletions || run->isComplete();
                        });
                    }
                }
            } catch (...) { submitted = makeError(Error::Failure); }
            // Always join, including a queue error or exception after acceptance.
            auto joined = [&] {
                profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::waitNs);
                return run->wait();
            }();
            completed = joined && joined->status == task::TaskGraphStatus::Succeeded;
            if (workerIntervals && joined) {
                for (const auto& taskNode : joined->nodes) {
                    for (auto& node : batches[taskNode.handle.nodeIndex]->nodes) {
                        if (node->stats.cpuExecuteInterval) { node->stats.cpuWorkerThreadId = taskNode.workerThreadId; }
                    }
                }
                appendWorkerIntervals(*workerIntervals, *joined);
            }
        } else { record(*batches.front()); }
        if (completed && submitted) { collectBatches(); }
        // Task completion order never changes submission/cancellation order.
        Result<> result = completed ? submitted : makeError(Error::Failure);
        for (auto& batch : batches) {
            if (scheduling.enabled) { scheduling.mergeRecording(batch->scheduling); }
            ++impl_->lastExecutionStats.recordingBatchCount;
            if (result && !batch->result) { result = batch->result; }
            for (auto& node : batch->nodes) { impl_->mergeRecording(*node); }
        }
        batches.clear();
        pendingAccelerationStructurePublications.clear();
        return result;
    };
    const auto invokePass = [](auto&& callback) -> Result<> {
        try { return callback(); }
        catch (const std::exception& error) { spdlog::error("[RenderGraph] Pass callback failed: {}", error.what()); }
        catch (...) { spdlog::error("[RenderGraph] Pass callback failed with an unknown exception"); }
        return makeError(Error::Failure);
    };
    for (auto& node : impl_->executionList) {
        CPUProfileScope open(recordingProfile, recordingProfile ? "Open segment / " + node.name : std::string{});
        const size_t passIndex = size_t(&node - impl_->executionList.data());
        capturePassId = node.id;
        const QueueType type = selectedType(node);
        // A native AS is selected during producer recording. GPU submission
        // dependencies cannot make that CPU publication ready for a consumer's
        // preparation/recording. Join only waves that still own a needed slot.
        const bool needsAccelerationStructurePublication = std::any_of(node.reflection.fields().begin(),
            node.reflection.fields().end(), [&](const RenderGraphField& field) {
                return field.visibility == RenderGraphFieldVisibility::Input &&
                    field.resourceType == RenderGraphResourceType::AccelerationStructure &&
                    pendingAccelerationStructurePublications.contains(impl_->fieldResource(node, field));
            });
        if (needsAccelerationStructurePublication) {
            result = flushRecordings();
            if (!result) { return abort(result); }
        }
        const bool recordOnWorker = workerLimit > 1 &&
            node.pass->cpuRecordingPolicy() == CPURecordingPolicy::ParallelJoined &&
            !node.preparedScene && node.sceneDependency.source == RenderGraphSceneSource::None &&
            node.pass->requiredSubsystems().empty() && !impl_->firstFeatureReservations.contains(node.name);
        RecordingBatch* batch = nullptr;
        if (recordOnWorker) {
            const uint32_t workload = std::max(1u, node.pass->recordingWorkload());
            const uint32_t target = std::max(1u, desc.recordingBatchWorkload);
            if (batches.empty() || batches.back()->context->queue() != selectedQueue(type) ||
                batches.back()->workload + workload > target) {
                if (batches.size() == workerLimit) {
                    result = flushRecordings();
                    if (!result) { return abort(result); }
                }
                auto& contexts = slot.recordingContexts[Impl::queueContextIndex(type)];
                const size_t lane = batches.size();
                while (contexts.size() <= lane) { contexts.push_back(std::make_unique<CommandRecordingContext>()); }
                auto& context = contexts[lane];
                if (context->queue() != selectedQueue(type)) {
                    context = std::make_unique<CommandRecordingContext>();
                    result = context->initialize(*impl_->device, *selectedQueue(type));
                    if (!result) { return abort(result); }
                }
                auto created = std::make_unique<RecordingBatch>();
                created->context = context.get();
                created->first = segments.size();
                batches.push_back(std::move(created));
            }
            batch = batches.back().get();
            batch->workload += workload;
        } else {
            result = flushRecordings();
            if (!result) { return abort(result); }
        }
        result = beginSegment(type, batch ? batch->context : nullptr, RenderGraphSegmentRole::Pass, recordingProfile);
        if (!result) { return abort(result); }
        CPUProfileScope dependencies(recordingProfile, "Register dependencies");
        const size_t index = segments.size() - 1;
        segments[index].passWork = true;
        if (orderingBoundary != SIZE_MAX) { addDependency(index, orderingBoundary); }
        const bool opaque = !node.pass->supportsAsyncQueue();
        if (opaque) {
            for (size_t previous = 0; previous < index; ++previous) { addDependency(index, previous); }
            orderingBoundary = index;
        }
        // The same access plan supplies both barriers and queue dependencies.
        // A pass with GPU branches completes at its join, not its producer.
        for (const size_t predecessor : impl_->accessPlan.passes[providerPassCount + passIndex].predecessors) {
            if (predecessor < providerPassCount) {
                if (predecessor < producerSegments.size() && producerSegments[predecessor] != SIZE_MAX) {
                    addDependency(index, producerSegments[predecessor]);
                }
            } else {
                addDependency(index, passCompletions[predecessor - providerPassCount]);
            }
        }
        for (const size_t prodIdx : providerPlan.passRequiredProducers[passIndex]) {
            if (prodIdx < producerSegments.size() && producerSegments[prodIdx] != SIZE_MAX) {
                addDependency(index, producerSegments[prodIdx]);
            }
        }
        if (crossFrameScheduled) {
            segments[index].crossFrameWaits = std::move(passCrossFrameWaits[passIndex]);
            segments[index].crossFrameWaitReasons = std::move(passCrossFrameWaitReasons[passIndex]);
        }
        for (size_t waitIdx = 0; waitIdx < providerPlan.passExternalWaits[passIndex].size(); ++waitIdx) {
            const auto& wait = providerPlan.passExternalWaits[passIndex][waitIdx];
            if (wait.valid() && wait.isSubmitted() && !wait.isCancelled()) {
                segments[index].crossFrameWaits.push_back(wait);
                if (waitIdx < providerPlan.passExternalWaitReasons[passIndex].size()) {
                    segments[index].crossFrameWaitReasons.push_back(
                        providerPlan.passExternalWaitReasons[passIndex][waitIdx]);
                } else {
                    segments[index].crossFrameWaitReasons.push_back("Provider external dependency");
                }
                slot.frame.retain(std::make_shared<GPUCompletionPoint>(wait));
            }
        }
        passCompletions[passIndex] = index;
        dependencies.end();
        open.end();
        if (batch) {
            segments[index].acceptedAccesses = std::move(passAcceptedAccesses[passIndex]);
            auto recording = std::make_unique<Impl::NodeRecording>();
            result = invokePass([&] {
                return impl_->prepareRecording(*recording, *segments[index].commandBuffer, node, frameIndex,
                    workerIntervals, recordingProfile);
            });
            if (!result) { return abort(result); }
            batch->nodes.push_back(std::move(recording));
            for (const auto& field : node.reflection.fields()) {
                if (field.visibility == RenderGraphFieldVisibility::Output &&
                    field.resourceType == RenderGraphResourceType::AccelerationStructure) {
                    if (auto* resource = impl_->fieldResource(node, field)) {
                        pendingAccelerationStructurePublications.insert(resource);
                    }
                }
            }
            continue;
        }
        std::vector<Impl::PendingTemporalPublication> serialTemporalPublications;
        MeshletStreamRuntime::RequestReadbackSubmission submitReadback;
        result = invokePass([&] { return impl_->executeNode(*segments[index].commandBuffer, node, frameIndex,
            segments[index].queue == desc.graphicsQueue ? parallel : RenderGraphExecutionContext::ParallelRecorder{},
            workerIntervals, recordingProfile, &serialTemporalPublications, &submitReadback); });
        if (!result) {
            if (subsystemCommands && beginSegment(QueueType::Graphics)) {
                std::string cleanupLog;
                (void)impl_->subsystemHost->recordPostGraph(*segments.back().commandBuffer,
                    upload != nullptr ? upload->streamer() : nullptr, requiredSubsystems, cleanupLog, subsystemProfile);
            }
            return abort(result);
        }
        if (recordingProfile) {
            const RenderGraphCPUInterval interval{
                impl_->lastExecutionStats.nodes.back().cpuInterval->end, RenderGraphLogClock::now()};
            recordingProfile->sections.push_back({.name = "Finalize pass / " + node.name,
                .cpuMilliseconds = interval.milliseconds(), .cpuOnly = true, .cpuInterval = interval});
        }
        {
            CPUProfileScope close(recordingProfile, recordingProfile ? "Close segment / " + node.name : std::string{});
            const size_t completedIndex = segments.size() - 1;
            segments[completedIndex].acceptedAccesses = std::move(passAcceptedAccesses[passIndex]);
            segments[completedIndex].temporalPublications = std::move(serialTemporalPublications);
            segments[completedIndex].submitReadback = std::move(submitReadback);
            if (opaque) { orderingBoundary = completedIndex; }
            passCompletions[passIndex] = completedIndex;
            CPUProfileScope phaseScope(recordingProfile, "End command buffer");
            result = segments[completedIndex].commandBuffer->end();
            if (result) {
                phaseScope.next("Mark recording ready");
                result = finishRecordings(index, completedIndex + 1);
            }
            if (result && pipelined) {
                phaseScope.next("Submit ready");
                result = submitReady();
            }
        }
        if (!result) { return abort(result); }
    }
    result = flushRecordings();
    if (!result) { return abort(result); }
    const size_t epilogueBegin = segments.size();
    capturePassId = UINT32_MAX;
    if (subsystemCommands) {
        result = beginSegment(QueueType::Graphics, nullptr, RenderGraphSegmentRole::Epilogue);
        if (!result) { return abort(result); }
        const size_t index = segments.size() - 1;
        for (size_t previous = 0; previous < index; ++previous) { addDependency(index, previous); }
        result = impl_->subsystemHost->recordPostGraph(*segments[index].commandBuffer,
            upload != nullptr ? upload->streamer() : nullptr, requiredSubsystems, log, subsystemProfile);
        if (!result) { return abort(result); }
        if (impl_->debugObserver) {
            impl_->subsystemHost->publishDebugResources(*segments[index].commandBuffer,
                upload != nullptr ? upload->streamer() : nullptr, requiredSubsystems, *impl_->debugObserver);
        }
        if (graphicsTimings) { impl_->finishGpuTiming(*segments[index].commandBuffer, true); }
        result = segments[index].commandBuffer->end();
        if (!result) { return abort(result); }
    }
    if (!subsystemCommands && graphicsTimings) {
        result = beginSegment(QueueType::Graphics, nullptr, RenderGraphSegmentRole::Epilogue);
        if (!result) { return abort(result); }
        const size_t index = segments.size() - 1;
        for (size_t previous = 0; previous < index; ++previous) { addDependency(index, previous); }
        impl_->finishGpuTiming(*segments[index].commandBuffer, true);
        result = segments[index].commandBuffer->end();
        if (!result) { return abort(result); }
    }
    impl_->activePassSnapshots.clear();
    impl_->activePassHostBarrier.clear();
    impl_->recordingQueue = nullptr;
    impl_->historyResources = nullptr;

    phase.next("graph.submit", segments.size());
    result = finishRecordings(epilogueBegin, segments.size());
    scheduling.recordingEndNs = schedulingCapture.elapsed();
    if (result && !pipelined) { result = sealJoinedRecordings(); }
    if (result) { result = slot.frame.sealRecording(); }
    if (result) { result = submitReady(); }
    if (!result) { return abort(result); }
    if (nextSubmission != segments.size()) { return abort(makeError(Error::Failure)); }
    phase.next("graph.sealAndFinish");
    result = slot.frame.finishSubmission();
    if (!result) { return abort(result); }
    impl_->lastSubmittedCompletion = slot.frame.completion();
    impl_->hasSubmittedWork = true;
    updateCpuTime();
    debugScope.success = true;
    impl_->finishExecutionCapture(RenderGraphExecutionSnapshotStatus::Submitted, true, slot.frame.completion());
    return {};
}


} // namespace metallic::render
