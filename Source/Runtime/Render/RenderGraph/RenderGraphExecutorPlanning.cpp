#include "Runtime/IO/Utf8Path.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutorInternal.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/RenderGraph/RenderGraphGPULabels.h"
#include "Runtime/Render/Streamer/StreamingUploads.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Subsystem/BuiltinRenderSubsystems.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Scene/SceneLighting.h"

#include <algorithm>
#include <limits>
#include <queue>
#include <type_traits>
#include <utility>

namespace metallic::render {

using namespace detail;

RenderGraphExecutor::Impl::SceneBinding RenderGraphExecutor::Impl::captureSceneBinding(const scene::Scene* source)
{
    if (source == nullptr) { return {}; }
    return {source, {source->resourceIdentity(), source->sceneGraph().lifetimeRevision(),
        source->sceneGraph().structuralRevision(), source->contentRevision(),
        source->transformRevision(), source->visibilityRevision(), source->materialRevision()}, io::pathUtf8(source->filename())};
}

void RenderGraphExecutor::Impl::publishDebugGraph(const RenderGraph& graph)
{
    if (!debugReadback) { return; }
    ++debugGeneration;
    debugGraph = {{"id", std::to_string(debugGraphId)}, {"generation", debugGeneration}, {"name", graph.name()}, {"state", "Ready"},
        {"passes", debug::DebugValue::array()}, {"edges", debug::DebugValue::array()},
        {"executionOrder", debug::DebugValue::array()}, {"resources", debug::DebugValue::array()}};
    for (const auto& node : graph.nodes()) {
        const auto found = std::find_if(executionList.begin(), executionList.end(), [&](const auto& item) { return item.id == node.id; });
        debug::DebugValue value{{"id", node.id}, {"name", node.name}, {"type", node.type}, {"active", found != executionList.end()},
            {"properties", node.properties}, {"runtimeProperties", node.runtimeProperties}};
        if (found != executionList.end()) {
            value["sceneBinding"] = {{"source", static_cast<uint32_t>(found->sceneDependency.source)},
                {"inputs", found->sceneDependency.inputs}, {"path", found->sceneBinding.path},
                {"identity", found->sceneBinding.version[0]}, {"version", found->sceneBinding.version}};
            value["checkpoints"] = found->pass->debugCheckpoints();
            value["declaredQueue"] = static_cast<uint32_t>(found->queueType);
            value["runtimeSettings"] = debug::DebugValue::array();
            for (const auto& setting : found->pass->runtimeSettings()) {
                value["runtimeSettings"].push_back({{"key", setting.key}, {"type", static_cast<uint32_t>(setting.type)},
                    {"default", setting.defaultValue}, {"min", setting.minValue}, {"max", setting.maxValue},
                    {"invalidateHistory", setting.invalidateHistory}, {"rebuildGraph", setting.rebuildGraph}});
            }
        }
        debugGraph["passes"].push_back(std::move(value));
    }
    for (const auto& node : executionList) { debugGraph["executionOrder"].push_back(node.name); }
    for (const auto& edge : graph.edges()) {
        debugGraph["edges"].push_back({{"srcPass", edge.srcPass}, {"srcField", edge.srcField}, {"dstPass", edge.dstPass}, {"dstField", edge.dstField}});
    }
    for (const auto& [name, slot] : resources) {
        const auto& resource = slot.resource;
        debugGraph["resources"].push_back({{"id", name}, {"allocation", debugGeneration},
            {"kind", resource.type == RenderGraphResourceType::AccelerationStructure ? "accelerationStructure" :
                resource.buffer ? "buffer" : "texture"}, {"size", resource.bufferDesc.size}, {"stride", resource.bufferDesc.structureStride},
            {"width", resource.desc.width}, {"height", resource.desc.height}, {"depth", resource.desc.depth},
            {"layerCount", resource.desc.layerCount},
            {"textureType", static_cast<uint32_t>(resource.desc.type)}, {"format", static_cast<uint32_t>(resource.desc.format)}});
        if (resource.buffer) { debugGraph["resources"].back()["layout"] = resource.debugLayout.empty() ? "raw" : resource.debugLayout; }
    }
    for (const auto& [aliasName, canonicalName] : outputAliases) {
        const auto found = resources.find(canonicalName);
        if (found == resources.end()) { continue; }
        const auto& resource = found->second.resource;
        debugGraph["resources"].push_back({{"id", aliasName}, {"aliasOf", canonicalName}, {"allocation", debugGeneration},
            {"kind", resource.type == RenderGraphResourceType::AccelerationStructure ? "accelerationStructure" :
                resource.buffer ? "buffer" : "texture"}, {"size", resource.bufferDesc.size}, {"stride", resource.bufferDesc.structureStride},
            {"width", resource.desc.width}, {"height", resource.desc.height}, {"depth", resource.desc.depth},
            {"layerCount", resource.desc.layerCount},
            {"textureType", static_cast<uint32_t>(resource.desc.type)}, {"format", static_cast<uint32_t>(resource.desc.format)}});
        if (resource.buffer) { debugGraph["resources"].back()["layout"] = resource.debugLayout.empty() ? "raw" : resource.debugLayout; }
    }
    debugGraph["subsystems"] = debug::DebugValue::array();
    for (const auto& id : subsystemHost->debugSubsystemIds(requiredSubsystemViews())) {
        debugGraph["subsystems"].push_back({{"name", "subsystem." + id}, {"subsystem", id},
            {"active", true}, {"checkpoints", {"AfterGraph"}}});
    }
    debugSceneIdentity = runtimeScene ? std::array<uint64_t, 2>{runtimeScene->resourceIdentity(), runtimeScene->contentRevision()} : std::array<uint64_t, 2>{};
    if (debugObserver) { debugObserver->compiled(debugGraph); }
}

void RenderGraphExecutor::Impl::beginDebugExecution(uint64_t frameIndex, uint32_t slotIndex)
{
    if (!debugObserver) { return; }
    for (auto& description : debugGraph["passes"]) {
        const auto found = std::find_if(executionList.begin(), executionList.end(),
            [&](const auto& node) { return description.at("id") == node.id; });
        if (found != executionList.end()) {
            description["sceneBinding"] = {{"source", static_cast<uint32_t>(found->sceneDependency.source)},
                {"inputs", found->sceneDependency.inputs}, {"path", found->sceneBinding.path},
                {"identity", found->sceneBinding.version[0]}, {"version", found->sceneBinding.version}};
        }
    }
    const auto identity = runtimeScene ? std::array<uint64_t, 2>{runtimeScene->resourceIdentity(), runtimeScene->contentRevision()} : std::array<uint64_t, 2>{};
    if (identity != debugSceneIdentity) {
        debugSceneIdentity = identity;
        debugGraph["generation"] = ++debugGeneration;
        for (auto& resource : debugGraph["resources"]) { resource["allocation"] = debugGeneration; }
        debugObserver->compiled(debugGraph);
    }
    debugObserver->beginExecution(*device, {.graph = std::to_string(debugGraphId), .generation = debugGeneration,
        .execution = debugExecutionIndex++, .frameSlot = slotIndex,
        .provenance = {{"sceneIdentity", identity[0]}, {"sceneContentRevision", identity[1]}, {"renderFrame", frameIndex},
            {"runtimeRevision", debugGraph.value("runtimeRevision", uint64_t(0))},
            {"historyFrame", historyResources ? debug::DebugValue(historyResources->frameIndex()) : debug::DebugValue(nullptr)}}}, subsystemHost);
}

void RenderGraphExecutor::Impl::prepareViewCPU(uint64_t frameIndex)
{
    auto* view = renderView();
    if (view == nullptr) {
        preparedViewFrameIndex = UINT64_MAX;
        return;
    }
    if (preparedViewFrameIndex == frameIndex) {
        return;
    }
    uint32_t sceneWidth = renderWidth, sceneHeight = renderHeight;
    // Resolution negotiation already resolved scene producers before recording.
    // The view uses the scene's render extent, not an upscaler's display extent.
    for (const auto& node : executionList) {
        if (node.sceneDependency.source != RenderGraphSceneSource::None &&
            !node.sceneBinding.localView) {
            const auto hasTextureOutput = [&](TextureType type) {
                return std::ranges::any_of(node.reflection.fields(), [&](const RenderGraphField& field) {
                    return !field.isTemporal() && field.visibility == RenderGraphFieldVisibility::Output &&
                        field.resourceType == RenderGraphResourceType::Texture2D && field.textureType == type;
                });
            };
            // A world-space volume has its own grid pitch and cannot size the camera view.
            if (hasTextureOutput(TextureType::Texture3D) && !hasTextureOutput(TextureType::Texture2D)) {
                continue;
            }
            sceneWidth = node.executionWidth;
            sceneHeight = node.executionHeight;
            break;
        }
    }
    frameView = view->constants(frameIndex, sceneWidth, sceneHeight, renderWidth, renderHeight,
        hasPreviousView && previousViewCompletion.isSubmitted() ? &previousView : nullptr);
    frameCameraProperties = view->cameraProperties();
    preparedViewFrameIndex = frameIndex;
}

Result<> RenderGraphExecutor::Impl::prepareView(CommandBuffer& commands, uint64_t frameIndex)
{
    auto* view = renderView();
    frameViewBuffer = nullptr;
    if (view == nullptr) { return {}; }
    prepareViewCPU(frameIndex);
    RenderFrameContext* frame = metallic::render::RenderFrameContext::from(commands);
    const uint32_t slot = frame != nullptr ? frame->slotIndex() : 0;
    if (viewBuffers.size() <= slot) { viewBuffers.resize(slot + 1); }
    if (viewBuffers[slot] == nullptr) {
        std::unique_ptr<Buffer> buffer;
        Result<> result = device->createBuffer({.size = sizeof(ViewConstants), .structureStride = sizeof(ViewConstants),
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute}).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
        if (!result) { return result; }
        viewBuffers[slot] = std::move(buffer);
    }
    frameViewBuffer = viewBuffers[slot].get();
    void* mapped = frameViewBuffer->map();
    if (mapped == nullptr) { return makeError(Error::Failure); }
    std::memcpy(mapped, &frameView, sizeof(frameView));
    frameViewBuffer->unmap();
    frameViewBuffer->flush();
    const BufferBarrierDesc barrier{.buffer = frameViewBuffer, .before = {}, .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}};
    if (auto commandResult = commands.synchronize({.buffers = {&barrier, 1}}); !commandResult) { return commandResult; }
    if (frame != nullptr) { frame->retain(viewBuffers[slot]); }
    previousView = frameView;
    hasPreviousView = frame != nullptr;
    previousViewCompletion = frame != nullptr ? frame->completion() : GPUCompletionPoint{};
    return {};
}

Result<> RenderGraphExecutor::Impl::prepareResourceRequests(uint64_t frameIndex, FrameProviderPlan& plan, std::string& log)
{
    plan = {};
    const size_t passCount = executionList.size();
    plan.passSnapshots.resize(passCount);
    plan.passRequiredProducers.resize(passCount);
    plan.passExternalWaits.resize(passCount);
    plan.passExternalWaitReasons.resize(passCount);
    plan.passNeedsHostWriteBarrier.assign(passCount, false);
    plan.passTrackedPublications.resize(passCount);

    class PassRequestBuilder final : public RenderGraphResourceRequestBuilder {
    public:
        PassRequestBuilder(
            FrameProviderPlan& plan,
            size_t passIndex,
            std::string passName,
            FrameExecutionResourceSnapshot& snapshot)
            : plan_(plan)
            , passIndex_(passIndex)
            , passName_(std::move(passName))
            , snapshot_(snapshot)
        {
        }

        void publishOutputObserver(
            std::string_view outputFieldName,
            const std::array<double, 3>& observerWorldMetres) override
        {
            plan_.publishedObservers[makeRenderGraphFieldName(passName_, std::string(outputFieldName))] = observerWorldMetres;
        }

        Result<> bindResourceSetRaw(
            std::type_index type,
            std::shared_ptr<const void> data,
            std::shared_ptr<void> owner,
            LogicalResourceId setId,
            ResourceVersionId version) override
        {
            return snapshot_.bindResourceSetRaw(type, std::move(data), std::move(owner), std::move(setId), std::move(version));
        }

        Result<> registerProducerWork(RenderGraphProviderProducerWork work) override
        {
            if (!work.record) { return makeError(Error::InvalidArgument); }
            if (work.dedupKey != 0) {
                if (plan_.producerByDedupKey.contains(work.dedupKey)) {
                    if (work.onCancelled) { work.onCancelled(); }
                    return {};
                }
                plan_.producerByDedupKey.emplace(work.dedupKey, plan_.producerWorks.size());
            }
            for (const auto& pub : work.publications) {
                if (pub.owner) {
                    (void)snapshot_.retainOwner(pub.owner);
                }
            }
            plan_.producerWorks.push_back(std::move(work));
            return {};
        }

        Result<> requireProducer(uint64_t producerDedupKey) override
        {
            const auto found = plan_.producerByDedupKey.find(producerDedupKey);
            if (found == plan_.producerByDedupKey.end()) {
                return makeError(Error::InvalidArgument);
            }
            auto& required = plan_.passRequiredProducers[passIndex_];
            if (std::find(required.begin(), required.end(), found->second) == required.end()) {
                required.push_back(found->second);
            }
            return {};
        }

        Result<> addExternalDependency(const GPUCompletionPoint& completion, std::string reason) override
        {
            // Preserve already-completed submitted completions so another
            // consumer queue still establishes a device-side semaphore wait
            // for cross-queue memory visibility.
            if (!completion.valid() || completion.isCancelled() || !completion.isSubmitted()) {
                return {};
            }
            auto& waits = plan_.passExternalWaits[passIndex_];
            const bool exists = std::any_of(waits.begin(), waits.end(),
                [&](const GPUCompletionPoint& existing) { return existing.sameSubmission(completion); });
            if (!exists) {
                waits.push_back(completion);
                if (!reason.empty()) {
                    plan_.passExternalWaitReasons[passIndex_].push_back(std::move(reason));
                }
            }
            return {};
        }

        Result<> declareExternalDomain(RenderGraphExternalDomainContract contract) override
        {
            plan_.externalDomains.push_back(std::move(contract));
            return {};
        }

        Result<> trackPublishedResource(const ExternalResourcePublication& publication, bool writes) override
        {
            if (publication.needsHostWriteBarrier) {
                plan_.passNeedsHostWriteBarrier[passIndex_] = true;
            }
            if (publication.owner) {
                Result<> retained = snapshot_.retainOwner(publication.owner);
                if (!retained) { return retained; }
            }
            ResolvedLogicalBinding binding{
                .logicalId = publication.logicalId,
                .version = publication.version,
                .ownership = publication.ownership,
                .type = publication.type,
                .texture = publication.texture,
                .textureView = publication.textureView,
                .buffer = publication.buffer,
                .bufferView = publication.bufferView,
                .accelerationStructure = publication.accelerationStructure,
                .backingAllocationId = publication.backingAllocationId,
                .sizeBytes = publication.sizeBytes,
                .producerCompletion = publication.producerCompletion,
                .owner = publication.owner,
                .producerName = publication.logicalId.ownerDomain,
            };
            const std::string key = publication.logicalId.ownerDomain + "." + publication.logicalId.name;
            (void)snapshot_.bindLogicalResource(key, std::move(binding));
            const size_t publicationIndex = plan_.trackedPublications.size();
            plan_.trackedPublications.push_back(publication);
            plan_.passTrackedPublications[passIndex_].push_back({publicationIndex, writes});
            return {};
        }

    private:
        FrameProviderPlan& plan_;
        size_t passIndex_ = 0;
        std::string passName_;
        FrameExecutionResourceSnapshot& snapshot_;
    };

    auto* view = renderView();
    for (size_t passIndex = 0; passIndex < passCount; ++passIndex) {
        CompiledNode& node = executionList[passIndex];
        auto snapshot = std::make_shared<FrameExecutionResourceSnapshot>();
        snapshot->beginBuild(frameIndex, profilingGeneration);
        const bool usesView = view != nullptr && !node.sceneBinding.localView;
        RenderGraphProperties executionProperties = node.effectiveProperties;
        if (usesView) {
            executionProperties["camera"] = frameCameraProperties;
            executionProperties["temporalJitter"] = frameView.frame[2] != 0;
        }
        uint64_t viewKey = node.sceneBinding.localView
            ? uint64_t(node.id)
            : (view != nullptr ? uint64_t(reinterpret_cast<uintptr_t>(view)) : 0ull);
        viewKey = (viewKey * 1099511628211ull) ^ node.sceneBinding.version[0];
        auto observerResolver = [&](std::string_view inputFieldName) -> std::optional<std::array<double, 3>> {
            const std::string inputFull = makeRenderGraphFieldName(node.name, std::string(inputFieldName));
            const auto alias = inputAliases.find(inputFull);
            if (alias == inputAliases.end()) { return std::nullopt; }
            const auto found = plan.publishedObservers.find(alias->second);
            if (found == plan.publishedObservers.end()) { return std::nullopt; }
            return found->second;
        };
        RenderGraphResourceRequestContext requestContext(
            device,
            frameIndex,
            viewKey,
            node.executionWidth,
            node.executionHeight,
            node.name,
            executionProperties,
            node.sceneBinding.source != nullptr ? node.sceneBinding.source : runtimeScene,
            world,
            subsystemHost,
            usesView ? &frameView : nullptr,
            observerResolver);
        PassRequestBuilder builder(plan, passIndex, node.name, *snapshot);
        std::string passLog;
        Result<> requestResult = node.pass->declareResourceRequests(requestContext, builder, passLog);
        if (!requestResult) {
            log = passLog.empty()
                ? ("Pass '" + node.name + "' failed declareResourceRequests")
                : ("Pass '" + node.name + "' declareResourceRequests: " + passLog);
            plan.cancelPendingProducers();
            return requestResult;
        }
        if (auto* streamer = streamerSubsystem(); streamer != nullptr && node.preparedScene != nullptr) {
            Result<> streamReq = streamer->declarePreparedSceneResources(*node.preparedScene, viewKey, builder);
            if (!streamReq) {
                log = "StreamerSubsystem declarePreparedSceneResources failed for pass '" + node.name + "'";
                plan.cancelPendingProducers();
                return streamReq;
            }
        }
        if (auto passDomain = node.pass->externalDomainContract()) {
            plan.externalDomains.push_back(std::move(*passDomain));
        }
        snapshot->freeze();
        plan.passSnapshots[passIndex] = std::move(snapshot);
    }

    activePassSnapshots.clear();
    activePassSnapshots.reserve(passCount);
    for (const auto& snapshot : plan.passSnapshots) {
        activePassSnapshots.push_back(snapshot);
    }
    activePassHostBarrier = plan.passNeedsHostWriteBarrier;
    return {};
}

StreamerSubsystem* RenderGraphExecutor::Impl::streamerSubsystem() const
{
    return subsystemHost != nullptr ? subsystemHost->get<StreamerSubsystem>() : nullptr;
}

std::vector<RenderSubsystemId> RenderGraphExecutor::Impl::requiredSubsystemViews() const
{
    std::vector<RenderSubsystemId> result;
    result.reserve(requiredSubsystemIds.size());
    for (const std::string& id : requiredSubsystemIds) {
        result.push_back(id);
    }
    return result;
}

std::string_view RenderGraphExecutor::Impl::canonicalResourceName(std::string_view fullName) const
{
    const auto iter = outputAliases.find(std::string(fullName));
    return iter == outputAliases.end() ? fullName : std::string_view(iter->second);
}

std::string RenderGraphExecutor::Impl::makeFieldUsageKey(
    std::string_view passName,
    RenderGraphFieldVisibility visibility,
    std::string_view fieldName)
{
    std::string key;
    key.reserve(passName.size() + fieldName.size() + 6);
    key.append(passName);
    key.append(visibility == RenderGraphFieldVisibility::Input ? ".in." : ".out.");
    key.append(fieldName);
    return key;
}

bool RenderGraphExecutor::Impl::isFieldUnused(
    std::string_view passName,
    RenderGraphFieldVisibility visibility,
    std::string_view fieldName) const
{
    return unusedPassFields.contains(makeFieldUsageKey(passName, visibility, fieldName));
}

void RenderGraphExecutor::Impl::buildPassThroughAndLivenessPlan(
    Device& graphDevice,
    const RenderGraph& graph,
    const ActiveGraph& activeGraph,
    const RenderGraphCompileOptions& options,
    const ResolvedTextureExtentMap& resolvedTextureExtents)
{
    outputAliases.clear();
    unusedPassFields.clear();
    consumedOutputs.clear();
    graphConsumedOutputs.clear();
    proceduralAccelerationStructureOutputs.clear();

    const RenderGraphCompileContext compileContext{
        .device = &graphDevice,
        .graphicsQueue = graphDevice.getQueue(QueueType::Graphics),
        .runtimeScene = runtimeScene,
        .renderWorld = world,
        .subsystemHost = subsystemHost,
        .width = renderWidth,
        .height = renderHeight,
        .defaultFormat = defaultFormat,
        .debugReadback = debugReadback,
        .renderView = renderView(),
        .displayOutput = displayOutput,
        .presentationWidth = width,
        .presentationHeight = height,
    };

    for (const CompiledNode& node : executionList) {
        const auto nodeContext = contextForScene(compileContext, node.sceneBinding, node.preparedScene);
        for (const std::string& inputName : node.pass->unusedInputs(nodeContext)) {
            const RenderGraphField* field = node.reflection.findField(inputName, RenderGraphFieldVisibility::Input);
            if (field != nullptr && !field->isTemporal()) {
                unusedPassFields.insert(makeFieldUsageKey(node.name, RenderGraphFieldVisibility::Input, field->name));
            }
        }
        for (const RenderGraphPassThrough& passThrough : node.pass->passThroughOutputs(nodeContext)) {
            const RenderGraphField* inField = node.reflection.findField(
                passThrough.inputField, RenderGraphFieldVisibility::Input);
            const RenderGraphField* outField = node.reflection.findField(
                passThrough.outputField, RenderGraphFieldVisibility::Output);
            if (inField == nullptr || outField == nullptr ||
                inField->isTemporal() || outField->isTemporal() ||
                inField->resourceType != outField->resourceType ||
                outField->resourceType == RenderGraphResourceType::AccelerationStructure ||
                outField->presentationOutput) {
                continue;
            }
            const std::string inputFull = makeRenderGraphFieldName(node.name, inField->name);
            const std::string outputFull = makeRenderGraphFieldName(node.name, outField->name);
            if (outputAliases.contains(outputFull)) { continue; }
            const auto inAlias = inputAliases.find(inputFull);
            if (inAlias == inputAliases.end()) { continue; }

            const std::string canonical(canonicalResourceName(inAlias->second));
            std::string prodPass;
            std::string prodFieldName;
            if (!splitRenderGraphFieldName(canonical, prodPass, prodFieldName)) { continue; }
            const RenderGraphField* prodField = reflectedField(
                prodPass, prodFieldName, RenderGraphFieldVisibility::Output);
            if (prodField == nullptr || prodField->isTemporal() ||
                prodField->resourceType != outField->resourceType ||
                prodField->exclusiveQueueOwnership != outField->exclusiveQueueOwnership) {
                continue;
            }

            if (outField->resourceType == RenderGraphResourceType::Texture2D) {
                const Format prodFormat = resolveFormat(prodField->format, defaultFormat);
                const Format outFormat = resolveFormat(outField->format, defaultFormat);
                const bool inFormatOk = inField->format == Format::Unknown ||
                    resolveFormat(inField->format, defaultFormat) == prodFormat;
                if (!inFormatOk || prodFormat != outFormat ||
                    prodField->textureType != outField->textureType ||
                    prodField->depth != outField->depth ||
                    prodField->mipCount != outField->mipCount ||
                    prodField->layerCount != outField->layerCount) {
                    continue;
                }
                const auto prodExtent = resolvedTextureExtents.find(canonical);
                const auto outExtent = resolvedTextureExtents.find(outputFull);
                if (prodExtent == resolvedTextureExtents.end() || outExtent == resolvedTextureExtents.end() ||
                    prodExtent->second.width != outExtent->second.width ||
                    prodExtent->second.height != outExtent->second.height) {
                    continue;
                }
            } else if (outField->resourceType == RenderGraphResourceType::Buffer) {
                if (!prodField->extentSourceInput.empty() || !outField->extentSourceInput.empty() ||
                    prodField->size != outField->size ||
                    prodField->structureStride != outField->structureStride ||
                    prodField->memoryLocation != outField->memoryLocation) {
                    continue;
                }
            }

            if (passThrough.readsInput) {
                const bool inputReadOnly =
                    inField->access == RenderGraphResourceAccess::TextureSampleRead ||
                    inField->access == RenderGraphResourceAccess::TextureSampleReadGeneral ||
                    inField->access == RenderGraphResourceAccess::TextureStorageRead ||
                    inField->access == RenderGraphResourceAccess::TextureTransferRead ||
                    inField->access == RenderGraphResourceAccess::BufferShaderRead ||
                    inField->access == RenderGraphResourceAccess::BufferStorageRead ||
                    inField->access == RenderGraphResourceAccess::BufferConstantRead ||
                    inField->access == RenderGraphResourceAccess::BufferTransferRead ||
                    inField->access == RenderGraphResourceAccess::BufferIndirectRead;
                if (!inputReadOnly) { continue; }
            }
            outputAliases.emplace(outputFull, canonical);
            if (!passThrough.readsInput) {
                unusedPassFields.insert(makeFieldUsageKey(node.name, RenderGraphFieldVisibility::Input, inField->name));
            }
            unusedPassFields.insert(makeFieldUsageKey(node.name, RenderGraphFieldVisibility::Output, outField->name));
        }
    }

    for (const CompiledNode& node : executionList) {
        for (const RenderGraphField& field : node.reflection.fields()) {
            if (field.isTemporal() || field.visibility != RenderGraphFieldVisibility::Output) { continue; }
            const std::string outFull = makeRenderGraphFieldName(node.name, field.name);
            const bool explicitlyExported = field.presentationOutput ||
                isOutputMarked(graph, outFull) ||
                std::find(options.extraOutputs.begin(), options.extraOutputs.end(), outFull) != options.extraOutputs.end();
            const bool externallyObserved = explicitlyExported || debugReadback;
            if (externallyObserved) {
                consumedOutputs.insert(std::string(canonicalResourceName(outFull)));
            }
            if (explicitlyExported) {
                graphConsumedOutputs.insert(std::string(canonicalResourceName(outFull)));
            }
            if (field.resourceType == RenderGraphResourceType::AccelerationStructure && explicitlyExported) {
                proceduralAccelerationStructureOutputs.insert(std::string(canonicalResourceName(outFull)));
            }
        }
    }
    for (const RenderGraphEdge& edge : graph.edges()) {
        if (!activeGraph.activePasses.contains(edge.srcPass) ||
            !activeGraph.activePasses.contains(edge.dstPass)) {
            continue;
        }
        if (isFieldUnused(edge.dstPass, RenderGraphFieldVisibility::Input, edge.dstField)) {
            continue;
        }
        const std::string srcFull = makeRenderGraphFieldName(edge.srcPass, edge.srcField);
        const std::string canonicalSrc(canonicalResourceName(srcFull));
        consumedOutputs.insert(canonicalSrc);
        graphConsumedOutputs.insert(canonicalSrc);
        if (const RenderGraphField* dstField = reflectedField(
                edge.dstPass, edge.dstField, RenderGraphFieldVisibility::Input);
            dstField != nullptr &&
            dstField->resourceType == RenderGraphResourceType::AccelerationStructure &&
            !dstField->accelerationStructureTriangleOnly) {
            proceduralAccelerationStructureOutputs.insert(canonicalSrc);
        }
    }
}

RenderGraphResource* RenderGraphExecutor::Impl::resource(std::string_view fullName)
{
    auto iter = resources.find(std::string(canonicalResourceName(fullName)));
    return iter == resources.end() ? nullptr : &iter->second.resource;
}

const RenderGraphResource* RenderGraphExecutor::Impl::resource(std::string_view fullName) const
{
    auto iter = resources.find(std::string(canonicalResourceName(fullName)));
    return iter == resources.end() ? nullptr : &iter->second.resource;
}

const RenderGraphExecutor::Impl::CompiledNode* RenderGraphExecutor::Impl::compiledNode(std::string_view name) const
{
    const auto iter = std::find_if(
        executionList.begin(),
        executionList.end(),
        [name](const CompiledNode& node) {
            return node.name == name;
        });
    return iter == executionList.end() ? nullptr : &(*iter);
}

const RenderGraphField* RenderGraphExecutor::Impl::reflectedField(
    std::string_view passName,
    std::string_view fieldName,
    RenderGraphFieldVisibility visibility) const
{
    const CompiledNode* node = compiledNode(passName);
    if (node == nullptr) {
        return nullptr;
    }
    return node->reflection.findField(fieldName, visibility);
}

bool RenderGraphExecutor::Impl::usesBindlessResource(const CompiledNode& node)
{
    return std::any_of(
        node.reflection.fields().begin(),
        node.reflection.fields().end(),
        [](const RenderGraphField& field) {
            return isBindlessField(field);
        });
}

bool RenderGraphExecutor::Impl::canReuseCompiledPasses(
    Device& newDevice,
    const RenderGraph& graph,
    const ActiveGraph& activeGraph) const
{
    if (!isCompiled ||
        device != &newDevice ||
        executionList.size() != activeGraph.executionOrder.size()) {
        return false;
    }

    for (size_t index = 0; index < activeGraph.executionOrder.size(); ++index) {
        const std::string& passName = activeGraph.executionOrder[index];
        const RenderGraphNode* graphNode = graph.findNode(passName);
        if (graphNode == nullptr) {
            return false;
        }

        const CompiledNode& compiledNode = executionList[index];
        if (compiledNode.pass == nullptr ||
            compiledNode.id != graphNode->id ||
            compiledNode.name != graphNode->name ||
            compiledNode.type != graphNode->type ||
            compiledNode.staticProperties != graphNode->properties) {
            return false;
        }
    }

    return true;
}

void RenderGraphExecutor::Impl::rebuildInputAliases(const RenderGraph& graph, const ActiveGraph& activeGraph)
{
    inputAliases.clear();
    outputAliases.clear();
    unusedPassFields.clear();
    consumedOutputs.clear();
    graphConsumedOutputs.clear();
    proceduralAccelerationStructureOutputs.clear();
    for (const RenderGraphEdge& edge : graph.edges()) {
        if (!activeGraph.activePasses.contains(edge.srcPass) ||
            !activeGraph.activePasses.contains(edge.dstPass)) {
            continue;
        }
        inputAliases.emplace(
            makeRenderGraphFieldName(edge.dstPass, edge.dstField),
            makeRenderGraphFieldName(edge.srcPass, edge.srcField));
    }
}

RenderGraphCompileContext RenderGraphExecutor::Impl::contextForScene(
    const RenderGraphCompileContext& context, const SceneBinding& binding,
    const std::shared_ptr<PreparedSceneResources>& prepared) const
{
    auto result = context;
    result.preparedScene = prepared;
    result.dynamicMaterialParameters = binding.source != nullptr && binding.source == runtimeScene;
    if (binding.source != nullptr) { result.runtimeScene = binding.source; }
    if (binding.localView) { result.renderView = nullptr; }
    return result;
}

Result<> RenderGraphExecutor::Impl::prepareNodeScene(CompiledNode& node, RenderGraphCompileContext& context, std::string& log)
{
    node.sceneRequirements = node.pass->sceneResourcesRequired(context);
    node.sceneProperties = node.effectiveProperties;
    auto result = streamerSubsystem()->prepareScene(node.sceneRequirements, node.sceneProperties,
        context.runtimeScene, node.preparedScene, log, context.debugReadback);
    context.preparedScene = node.preparedScene;
    return result;
}

void RenderGraphExecutor::Impl::applySceneProperties(CompiledNode& node, const SceneBinding& binding)
{
    node.effectiveProperties = mergeRenderGraphProperties(node.staticProperties, node.runtimeProperties);
    if (binding.source != nullptr) {
        node.effectiveProperties["path"] = binding.path;
    }
    node.pass->setProperties(node.effectiveProperties);
}

Result<> RenderGraphExecutor::Impl::resolveSceneBindings(std::vector<SceneBinding>& bindings, std::string& log)
{
    bindings.assign(executionList.size(), {});
    auto* resources = streamerSubsystem();
    if (resources == nullptr) { return makeError(Error::InvalidArgument); }
    for (size_t index = 0; index < executionList.size(); ++index) {
        const auto& node = executionList[index];
        const auto& dependency = node.sceneDependency;
        auto properties = mergeRenderGraphProperties(node.staticProperties, node.runtimeProperties);
        if (dependency.source == RenderGraphSceneSource::None) {
            bindings[index].localView = renderGraphUsesLocalView(properties);
            continue;
        }
        const std::string mode = properties.value("sceneBinding", "world");
        if (mode != "world" && mode != "asset") {
            log = "Pass '" + node.name + "' has invalid sceneBinding '" + mode + "'";
            return makeError(Error::InvalidArgument);
        }
        if (dependency.source == RenderGraphSceneSource::Input) {
            const CompiledNode* producer = nullptr;
            for (const auto& input : dependency.inputs) {
                const auto alias = inputAliases.find(makeRenderGraphFieldName(node.name, input));
                if (alias == inputAliases.end()) {
                    const auto* field = node.reflection.findField(input, RenderGraphFieldVisibility::Input);
                    if (field != nullptr && field->optional) { continue; }
                }
                std::string sourceName, sourceField;
                if (alias == inputAliases.end() ||
                    !splitRenderGraphFieldName(alias->second, sourceName, sourceField)) {
                    log = "Pass '" + node.name + "' scene input '" + input + "' is not connected";
                    return makeError(Error::InvalidArgument);
                }
                const auto source = std::find_if(executionList.begin(), executionList.begin() + index,
                    [&](const auto& candidate) { return candidate.name == sourceName; });
                if (source == executionList.begin() + index ||
                    (producer != nullptr && producer != &*source) ||
                    bindings[static_cast<size_t>(source - executionList.begin())].source == nullptr) {
                    log = "Pass '" + node.name + "' scene inputs must come from the same scene producer";
                    return makeError(Error::InvalidArgument);
                }
                producer = &*source;
                bindings[index] = bindings[static_cast<size_t>(source - executionList.begin())];
            }
            if (producer == nullptr) {
                log = "Pass '" + node.name + "' declares no scene inputs";
                return makeError(Error::InvalidArgument);
            }
        } else if (mode == "world" && runtimeScene != nullptr && runtimeScene->valid()) {
            bindings[index] = captureSceneBinding(runtimeScene);
        } else {
            const scene::Scene* source = nullptr;
            // Only an explicit asset binding or an absent world may resolve path.
            Result<> result = resources->manager().resolveScene(properties, nullptr, log, dependency.requireCpuGeometry).transform([&](auto value) { source = std::move(value); });
            if (!result) { log = "Pass '" + node.name + "' scene resolution failed: " + log; return result; }
            bindings[index] = captureSceneBinding(source);
        }
        bindings[index].localView = bindings[index].localView || renderGraphUsesLocalView(properties);
    }
    return {};
}

Result<> RenderGraphExecutor::Impl::refreshFrameSceneBindings(HistoryResourceManager* history, std::string& log,
    CPUProfileScope* profile, bool overlapParameters)
{
    std::vector<SceneBinding> bindings;
    Result<> result = resolveSceneBindings(bindings, log);
    if (!result) { return result; }
    const bool forceRefresh = !sceneBindingsReady;
    bool changed = forceRefresh;
    bool geometryMotion = !forceRefresh;
    bool needsDrain = forceRefresh;
    for (size_t index = 0; index < executionList.size(); ++index) {
        const auto& node = executionList[index];
        const auto& previous = node.sceneBinding;
        if (bindings[index] == previous) { continue; }
        changed = true;
        const bool dynamicOnly = bindings[index].matchesExceptTransform(previous);
        geometryMotion &= dynamicOnly;
        // Material changes still invalidate accumulation and refresh tables.
        // Only the previous frame's GPU lifetime can be handled asynchronously.
        if (overlapParameters && bindings[index].source == runtimeScene &&
            bindings[index].canReusePass(previous, node.sceneDependency)) { continue; }
        if (node.sceneDependency.source != RenderGraphSceneSource::None &&
            (!dynamicOnly || node.sceneDependency.recompileOnTransform)) {
            needsDrain = true;
        }
    }
    if (!changed) { return {}; }
    // Destructive changes must retire all old recordings before preparation.
    if (needsDrain) {
        result = waitForSubmittedWork(UINT64_MAX);
        if (!result) { return result; }
    }
    sceneBindingsReady = false;
    const auto reason = geometryMotion ? HistoryInvalidationReason::GeometryMotion : HistoryInvalidationReason::Discontinuity;
    if (history != nullptr) { history->invalidateAll(reason); }
    graphHistoryResources.invalidateAll(reason);
    const RenderGraphCompileContext context{
        .device = device, .graphicsQueue = device->getQueue(QueueType::Graphics),
        .runtimeScene = runtimeScene,
        .renderWorld = world, .subsystemHost = subsystemHost, .width = renderWidth, .height = renderHeight,
        .defaultFormat = defaultFormat, .debugReadback = debugReadback,
        .renderView = renderView(),
        .displayOutput = displayOutput,
        .presentationWidth = width, .presentationHeight = height,
    };
    auto cacheSaveDeferral = ShaderRegistry::instance().deferPipelineCacheSaves(*device);
    uint32_t recompiledPasses = 0;
    for (size_t index = 0; index < executionList.size(); ++index) {
        auto& node = executionList[index];
        if (node.sceneDependency.source == RenderGraphSceneSource::None || (!forceRefresh && bindings[index] == node.sceneBinding)) { continue; }
        const bool keepCompiledPass = !forceRefresh && bindings[index].canReusePass(node.sceneBinding, node.sceneDependency);
        if (keepCompiledPass) {
            if (node.preparedScene != nullptr) {
                ScopedShaderDependencyCapture sceneCapture(node.sceneShaderDependencies.get());
                if (overlapParameters && bindings[index].source == runtimeScene &&
                    bindings[index].matchesExceptMaterialParameters(node.sceneBinding)) {
                    result = streamerSubsystem()->refreshMaterialParameters(*runtimeScene, *node.preparedScene, log);
                } else {
                    result = streamerSubsystem()->prepareScene(node.sceneRequirements, node.effectiveProperties,
                        bindings[index].source, node.preparedScene, log, context.debugReadback);
                }
                if (!result) { return result; }
            }
            continue;
        }
        applySceneProperties(node, bindings[index]);
        auto nodeContext = contextForScene(context, bindings[index]);
        {
            ScopedShaderDependencyCapture sceneCapture(node.sceneShaderDependencies.get());
            result = prepareNodeScene(node, nodeContext, log);
        }
        if (!result) { return result; }
        {
            ScopedShaderDependencyCapture passCapture(node.shaderDependencies.get());
            result = node.pass->prepare(nodeContext, log);
            if (result) { result = node.pass->compile(nodeContext, log); }
        }
        if (!result) { log = "Scene refresh failed for pass '" + node.name + "': " + log; return result; }
        ++recompiledPasses;
        // Scene refresh keeps exported graph handles stable for external users.
        if (node.pass->reflect(nodeContext) != node.reflection) {
            log = "Scene refresh changed the resource contract of pass '" + node.name + "'; rebuild the graph";
            return makeError(Error::InvalidArgument);
        }
    }
    if (profile != nullptr) { profile->work("recompiledPasses", recompiledPasses); }
    for (size_t index = 0; index < executionList.size(); ++index) {
        executionList[index].sceneBinding = bindings[index];
    }
    if (auto* streamer = streamerSubsystem(); streamer != nullptr) {
        streamer->collectReleasedStreams();
    }
    sceneBindingsReady = true;
    return {};
}

Result<> RenderGraphExecutor::Impl::refreshReusablePasses(
    const RenderGraph& graph,
    const ActiveGraph& activeGraph,
    const RenderGraphCompileContext& compileContext,
    std::string& log)
{
    if (executionList.size() != activeGraph.executionOrder.size()) {
        log = validationPrefix("compiled pass list does not match active graph");
        return makeError(Error::InvalidArgument);
    }

    rebuildInputAliases(graph, activeGraph);
    for (auto& node : executionList) {
        const auto* graphNode = graph.findNode(node.id);
        if (graphNode == nullptr) { return makeError(Error::InvalidArgument); }
        node.runtimeProperties = graphNode->runtimeProperties;
    }
    std::vector<SceneBinding> sceneBindings;
    Result<> bindingResult = resolveSceneBindings(sceneBindings, log);
    if (!bindingResult) { return bindingResult; }
    for (size_t index = 0; index < activeGraph.executionOrder.size(); ++index) {
        const std::string& passName = activeGraph.executionOrder[index];
        const RenderGraphNode* graphNode = graph.findNode(passName);
        if (graphNode == nullptr) {
            log = validationPrefix(std::string("active pass is missing '") + passName + "'");
            return makeError(Error::InvalidArgument);
        }

        CompiledNode& compiledNode = executionList[index];
        if (compiledNode.pass == nullptr ||
            compiledNode.id != graphNode->id ||
            compiledNode.name != graphNode->name ||
            compiledNode.type != graphNode->type ||
            compiledNode.staticProperties != graphNode->properties) {
            log = validationPrefix("compiled pass reuse rejected by graph mismatch");
            return makeError(Error::InvalidArgument);
        }

        applySceneProperties(compiledNode, sceneBindings[index]);
        auto nodeContext = contextForScene(compileContext, sceneBindings[index]);
        std::string prepareLog;
        Result<> prepareResult = prepareNodeScene(compiledNode, nodeContext, prepareLog);
        if (!prepareResult) { log = prepareLog; return prepareResult; }
        prepareResult = compiledNode.pass->prepare(nodeContext, prepareLog);
        if (prepareResult && sceneBindings[index] != compiledNode.sceneBinding) {
            prepareResult = compiledNode.pass->compile(nodeContext, prepareLog);
        }
        if (!prepareResult) {
            log = "RenderGraph prepare failed for pass '" + compiledNode.name + "' (" +
                compiledNode.type + ")";
            if (!prepareLog.empty()) {
                log += ": " + prepareLog;
            }
            return prepareResult;
        }
        compiledNode.kind = compiledNode.pass->kind();
        compiledNode.queueType = compiledNode.pass->queueType();
        compiledNode.reflection = compiledNode.pass->reflect(nodeContext);
        compiledNode.sceneBinding = sceneBindings[index];
    }

    return {};
}

RenderGraphExecutor::Impl::BindlessResourcePlan RenderGraphExecutor::Impl::collectBindlessResourcePlan() const
{
    BindlessResourcePlan plan;
    for (const CompiledNode& node : executionList) {
        for (const RenderGraphField& field : node.reflection.fields()) {
            if (field.isTemporal() || !isBindlessField(field) ||
                isFieldUnused(node.name, field.visibility, field.name)) {
                continue;
            }

            const std::string fullName = makeRenderGraphFieldName(node.name, field.name);
            std::string resourceName = fullName;
            if (field.visibility == RenderGraphFieldVisibility::Input) {
                const auto alias = inputAliases.find(fullName);
                if (alias == inputAliases.end()) {
                    continue;
                }
                resourceName = alias->second;
            }
            resourceName = std::string(canonicalResourceName(resourceName));

            if (isBindlessSampledImageField(field) &&
                plan.sampledImageResourceSet.insert(resourceName).second) {
                plan.sampledImageResources.push_back(std::move(resourceName));
                continue;
            }
            if (isBindlessBufferField(field) &&
                plan.bufferResourceSet.insert(resourceName).second) {
                plan.bufferResources.push_back(std::move(resourceName));
            }
        }
    }
    return plan;
}

Result<> RenderGraphExecutor::Impl::resolveTextureOutputExtents(
    const RenderGraph& graph,
    const ActiveGraph& activeGraph,
    ResolvedTextureExtentMap& resolvedExtents,
    std::string& log) const
{
    resolvedExtents.clear();
    std::unordered_map<std::string, std::vector<std::string>> node2DTextureOutputs;
    struct DerivedExtent {
        std::string input, output;
        uint32_t divisor;
    };
    std::vector<DerivedExtent> derived;
    for (const CompiledNode& node : executionList) {
        std::vector<std::string>& outputs = node2DTextureOutputs[node.name];
        for (const RenderGraphField& field : node.reflection.fields()) {
            if (field.isTemporal() ||
                field.visibility != RenderGraphFieldVisibility::Output ||
                field.resourceType != RenderGraphResourceType::Texture2D) {
                continue;
            }
            const std::string fullName = makeRenderGraphFieldName(node.name, field.name);
            if (!field.extentSourceInput.empty()) {
                const auto input = inputAliases.find(makeRenderGraphFieldName(node.name, field.extentSourceInput));
                if (input == inputAliases.end() || field.extentDivisor == 0 || field.matchOutputExtent) {
                    log = validationPrefix("invalid derived texture extent for " + fullName);
                    return makeError(Error::InvalidArgument);
                }
                derived.push_back({input->second, fullName, field.extentDivisor});
            }
            if (field.textureType == TextureType::Texture2D && field.matchOutputExtent) {
                outputs.push_back(fullName);
            }
            resolvedExtents.emplace(
                fullName,
                ResolvedTextureExtent{
                    .width = field.width,
                    .height = field.height,
                    .widthSource = field.width != 0 ? std::string("output '") + fullName + "'" : std::string{},
                    .heightSource = field.height != 0 ? std::string("output '") + fullName + "'" : std::string{},
                });
        }
    }

    const auto constrainDimension = [&log](
                                        uint32_t& value,
                                        std::string& source,
                                        uint32_t constraint,
                                        const std::string& constraintSource,
                                        const char* dimension,
                                        bool& changed) {
        if (constraint == 0) {
            return true;
        }
        if (value == 0) {
            value = constraint;
            source = constraintSource;
            changed = true;
            return true;
        }
        if (value == constraint) {
            return true;
        }
        log = validationPrefix(
            std::string("texture ") + dimension + " extent conflict: " +
            source + " requests " + std::to_string(value) + ", " +
            constraintSource + " requests " + std::to_string(constraint));
        return false;
    };
    const auto linkDimension = [&constrainDimension](
                                   uint32_t& left,
                                   std::string& leftSource,
                                   uint32_t& right,
                                   std::string& rightSource,
                                   const std::string& relation,
                                   const char* dimension,
                                   bool& changed) {
        if (left != 0) {
            const std::string source = leftSource.empty() ? relation : leftSource;
            return constrainDimension(
                right,
                rightSource,
                left,
                source,
                dimension,
                changed);
        }
        if (right != 0) {
            const std::string source = rightSource.empty() ? relation : rightSource;
            return constrainDimension(
                left,
                leftSource,
                right,
                source,
                dimension,
                changed);
        }
        return true;
    };

    const size_t maximumIterations = resolvedExtents.size() * 2u + 2u;
    for (size_t iteration = 0; iteration < maximumIterations; ++iteration) {
        const bool forceRefresh = !sceneBindingsReady;
    bool changed = forceRefresh;

        for (const auto& [nodeName, outputNames] : node2DTextureOutputs) {
            if (outputNames.size() < 2) {
                continue;
            }
            ResolvedTextureExtent& anchor = resolvedExtents.at(outputNames.front());
            for (size_t index = 1; index < outputNames.size(); ++index) {
                ResolvedTextureExtent& output = resolvedExtents.at(outputNames[index]);
                const std::string relation = std::string("pass '") + nodeName + "' output extent";
                if (!linkDimension(
                        anchor.width,
                        anchor.widthSource,
                        output.width,
                        output.widthSource,
                        relation,
                        "width",
                        changed) ||
                    !linkDimension(
                        anchor.height,
                        anchor.heightSource,
                        output.height,
                        output.heightSource,
                        relation,
                        "height",
                        changed)) {
                    return makeError(Error::InvalidArgument);
                }
            }
        }

        for (const RenderGraphEdge& edge : graph.edges()) {
            if (!activeGraph.activePasses.contains(edge.srcPass) ||
                !activeGraph.activePasses.contains(edge.dstPass)) {
                continue;
            }
            const std::string sourceName = makeRenderGraphFieldName(edge.srcPass, edge.srcField);
            auto sourceIter = resolvedExtents.find(sourceName);
            if (sourceIter == resolvedExtents.end()) {
                continue;
            }
            const RenderGraphField* destinationField = reflectedField(
                edge.dstPass,
                edge.dstField,
                RenderGraphFieldVisibility::Input);
            if (destinationField == nullptr ||
                destinationField->resourceType != RenderGraphResourceType::Texture2D) {
                continue;
            }

            ResolvedTextureExtent& source = sourceIter->second;
            const std::string destinationName = makeRenderGraphFieldName(
                edge.dstPass,
                edge.dstField);
            const auto destinationOutputs = node2DTextureOutputs.find(edge.dstPass);
            const bool destinationHasTextureOutputs =
                destinationOutputs != node2DTextureOutputs.end() &&
                !destinationOutputs->second.empty();

            if (destinationField->width != 0) {
                if (!constrainDimension(
                        source.width,
                        source.widthSource,
                        destinationField->width,
                        std::string("input '") + destinationName + "'",
                        "width",
                        changed)) {
                    return makeError(Error::InvalidArgument);
                }
            } else if (!destinationField->matchOutputExtent) {
                // Resampling inputs keep their producer's independent extent.
            } else if (!destinationHasTextureOutputs) {
                if (!constrainDimension(
                        source.width,
                        source.widthSource,
                        width,
                        std::string("graph width for input '") + destinationName + "'",
                        "width",
                        changed)) {
                    return makeError(Error::InvalidArgument);
                }
            } else {
                for (const std::string& outputName : destinationOutputs->second) {
                    ResolvedTextureExtent& destination = resolvedExtents.at(outputName);
                    if (!linkDimension(
                            source.width,
                            source.widthSource,
                            destination.width,
                            destination.widthSource,
                            std::string("implicit input '") + destinationName + "'",
                            "width",
                            changed)) {
                        return makeError(Error::InvalidArgument);
                    }
                }
            }

            if (destinationField->height != 0) {
                if (!constrainDimension(
                        source.height,
                        source.heightSource,
                        destinationField->height,
                        std::string("input '") + destinationName + "'",
                        "height",
                        changed)) {
                    return makeError(Error::InvalidArgument);
                }
            } else if (!destinationField->matchOutputExtent) {
                // Resampling inputs keep their producer's independent extent.
            } else if (!destinationHasTextureOutputs) {
                if (!constrainDimension(
                        source.height,
                        source.heightSource,
                        height,
                        std::string("graph height for input '") + destinationName + "'",
                        "height",
                        changed)) {
                    return makeError(Error::InvalidArgument);
                }
            } else {
                for (const std::string& outputName : destinationOutputs->second) {
                    ResolvedTextureExtent& destination = resolvedExtents.at(outputName);
                    if (!linkDimension(
                            source.height,
                            source.heightSource,
                            destination.height,
                            destination.heightSource,
                            std::string("implicit input '") + destinationName + "'",
                            "height",
                            changed)) {
                        return makeError(Error::InvalidArgument);
                    }
                }
            }
        }

        for (const auto& relation : derived) {
            const auto input = resolvedExtents.find(relation.input);
            if (input == resolvedExtents.end()) {
                log = validationPrefix("extent source is not a texture output: " + relation.input);
                return makeError(Error::InvalidArgument);
            }
            auto& output = resolvedExtents.at(relation.output);
            const auto tiles = [&](uint32_t n) { return n / relation.divisor + (n % relation.divisor != 0); };
            if (!constrainDimension(output.width, output.widthSource, tiles(input->second.width),
                    relation.input, "width", changed) ||
                !constrainDimension(output.height, output.heightSource, tiles(input->second.height),
                    relation.input, "height", changed)) {
                return makeError(Error::InvalidArgument);
            }
        }
        if (!changed) {
            // Unconstrained upstream textures use the graph's render size. Seed in
            // producer order, then propagate through any downstream relays.
            for (const auto& relation : derived) {
                auto& source = resolvedExtents.at(relation.input);
                if (!source.width || !source.height) {
                    if (!source.width) { source.width = renderWidth; }
                    if (!source.height) { source.height = renderHeight; }
                    changed = true;
                    break;
                }
            }
            if (!changed) { break; }
        }
        if (iteration + 1 == maximumIterations) {
            log = validationPrefix("texture extent constraint resolution did not converge");
            return makeError(Error::Failure);
        }
    }

    for (auto& [fullName, extent] : resolvedExtents) {
        (void)fullName;
        if (extent.width == 0) {
            extent.width = renderWidth;
            extent.widthSource = "graph default width";
        }
        if (extent.height == 0) {
            extent.height = renderHeight;
            extent.heightSource = "graph default height";
        }
    }
    return {};
}

Result<> RenderGraphExecutor::Impl::resolveNodeExecutionExtents(std::string& log)
{
    for (CompiledNode& node : executionList) {
        node.executionWidth = renderWidth;
        node.executionHeight = renderHeight;
        bool foundTextureOutput = false;
        const RenderGraphResource* firstVolumeOutput = nullptr;
        for (const RenderGraphField& field : node.reflection.fields()) {
            if (field.isTemporal() ||
                field.visibility != RenderGraphFieldVisibility::Output ||
                field.resourceType != RenderGraphResourceType::Texture2D) {
                continue;
            }

            const std::string fullName = makeRenderGraphFieldName(node.name, field.name);
            const RenderGraphResource* output = resource(fullName);
            if (output == nullptr || output->texture == nullptr) {
                log = validationPrefix(std::string("texture output resource is missing '") + fullName + "'");
                return makeError(Error::InvalidArgument);
            }
            // Volume passes dispatch from their individual texture extents.
            // A page table and its physical atlas can have different dimensions.
            if (output->desc.type == TextureType::Texture3D) {
                if (!firstVolumeOutput) { firstVolumeOutput = output; }
                continue;
            }
            if (!field.matchOutputExtent) {
                continue;
            }
            if (!foundTextureOutput) {
                node.executionWidth = output->desc.width;
                node.executionHeight = output->desc.height;
                foundTextureOutput = true;
                continue;
            }
            if (node.executionWidth != output->desc.width ||
                node.executionHeight != output->desc.height) {
                log = validationPrefix(
                    std::string("pass '") + node.name +
                    "' has 2D texture outputs with different extents; split the pass or use matching output extents");
                return makeError(Error::InvalidArgument);
            }
        }
        if (!foundTextureOutput && firstVolumeOutput) {
            node.executionWidth = firstVolumeOutput->desc.width;
            node.executionHeight = firstVolumeOutput->desc.height;
        }
    }
    return {};
}

template <RenderGraphResourceType resourceType>
Result<> RenderGraphExecutor::Impl::allocateGraphAliasedResources(Device& graphDevice, const RenderGraph& graph,
    const RenderGraphCompileOptions& options, const BindlessResourcePlan& bindlessPlan, std::string& log)
{
    constexpr bool texture = resourceType == RenderGraphResourceType::Texture2D;
    using MemoryStats = std::conditional_t<texture, RenderGraphTextureMemoryStats, RenderGraphBufferMemoryStats>;
    using Description = std::conditional_t<texture, TextureDesc, BufferDesc>;
    const bool enabled = texture ? options.enableTextureAliasing : options.enableBufferAliasing;
    const char* kind = texture ? "Texture" : "Buffer";
    auto& aliasPlan = texture ? textureAliasPlan : bufferAliasPlan;
    auto& names = texture ? textureAliasNames : bufferAliasNames;
    MemoryStats memoryStats{.aliasingEnabled = enabled, .complete = true};
    uint32_t count = 0, transientCount = 0, pinnedCount = 0, eligibleCount = 0, aliasedCount = 0, unknownCount = 0;
    std::vector<GraphResourceAliasCandidate> candidates;
    std::unordered_map<RenderGraphResource*, size_t> identities;
    std::unordered_map<std::string, size_t> passIndices;
    const auto description = [](const ResourceSlot& slot) -> const auto& {
        if constexpr (texture) { return slot.resource.desc; }
        else { return slot.resource.bufferDesc; }
    };
    const auto memoryInfo = [](const ResourceSlot& slot) {
        if constexpr (texture) { return slot.resource.texture->memoryInfo(); }
        else { return slot.resource.buffer->memoryInfo(); }
    };
    names.clear();
    aliasPlan = {};
    for (size_t passIndex = 0; passIndex < executionList.size(); ++passIndex) {
        const auto& node = executionList[passIndex];
        passIndices.emplace(node.name, passIndex);
        for (const auto& field : node.reflection.fields()) {
            if (field.isTemporal() || field.visibility != RenderGraphFieldVisibility::Output || field.resourceType != resourceType) { continue; }
            auto name = makeRenderGraphFieldName(node.name, field.name);
            if (outputAliases.contains(name)) { continue; }
            auto& slot = resources.at(name);
            ++count;
            if (field.lifetime == RenderGraphResourceLifetime::Transient) { ++transientCount; }
            if (slot.pinned) { ++pinnedCount; }
            const size_t index = candidates.size();
            identities.emplace(&slot.resource, index);
            names.push_back(name);
            auto& candidate = candidates.emplace_back();
            candidate.resource = index;
            candidate.name = std::move(name);
            // Scene-dependent passes can be skipped before the initializing
            // invocation. Native requirements also exclude host/AS resources.
            if (enabled && !debugReadback && slot.transientCandidate && !slot.pinned &&
                !node.preparedScene && node.sceneDependency.source == RenderGraphSceneSource::None) {
                auto requirements = [&]() {
                    if constexpr (texture) { return graphDevice.textureAliasAllocationRequirements(description(slot)); }
                    else { return graphDevice.bufferAliasAllocationRequirements(description(slot)); }
                }();
                if (requirements && !requirements->requiresDedicatedAllocation) {
                    candidate.sizeBytes = requirements->sizeBytes;
                    candidate.alignment = requirements->alignmentBytes;
                    candidate.memoryTypeBits = requirements->memoryTypeBits;
                    candidate.eligible = true;
                    ++eligibleCount;
                } else if (!requirements && requirements.error() != Error::Unsupported &&
                    requirements.error() != Error::InvalidArgument) {
                    log += std::string(kind) + " alias requirements failed: " + candidate.name;
                    return makeError(requirements.error());
                }
            }
        }
    }
    if (std::any_of(candidates.begin(), candidates.end(), [](const auto& candidate) { return candidate.eligible; })) {
        constexpr AccessBits kReadBits =
            AccessBits::ShaderRead | AccessBits::UniformRead | AccessBits::IndirectRead |
            AccessBits::TransferRead | AccessBits::ColorRead | AccessBits::DepthStencilRead |
            AccessBits::AccelerationStructureRead | AccessBits::DecompressionRead |
            AccessBits::DescriptorRead | AccessBits::HostRead | AccessBits::MemoryRead;
        std::vector<bool> hasSubresourceUse(candidates.size(), false);
        for (size_t passIndex = 0; passIndex < executionList.size(); ++passIndex) {
            const auto& node = executionList[passIndex];
            for (const auto& field : node.reflection.fields()) {
                if (isFieldUnused(node.name, field.visibility, field.name)) { continue; }
                const auto found = identities.find(fieldResource(node, field));
                if (found == identities.end()) { continue; }
                const size_t candidateIndex = found->second;
                candidates[candidateIndex].uses.push_back(passIndex);
                if constexpr (texture) {
                    if (!field.textureRange.isWholeResource()) {
                        hasSubresourceUse[candidateIndex] = true;
                    }
                } else {
                    if (field.bufferRange != BufferRange{}) {
                        hasSubresourceUse[candidateIndex] = true;
                    }
                }
            }
        }
        for (size_t candidateIndex = 0; candidateIndex < candidates.size(); ++candidateIndex) {
            auto& candidate = candidates[candidateIndex];
            if (!candidate.eligible || !hasSubresourceUse[candidateIndex]) { continue; }
            candidate.resourceType = resourceType;
            const auto& desc = description(resources.at(names[candidateIndex]));
            if constexpr (texture) {
                candidate.mipCount = std::max(1u, desc.mipCount);
                candidate.layerCount = std::max(1u, desc.layerCount);
                candidate.aspects = defaultTextureAspectsForFormat(desc.format);
            } else {
                candidate.logicalBufferSize = desc.size;
            }
        }
        for (size_t passIndex = 0; passIndex < executionList.size(); ++passIndex) {
            const auto& node = executionList[passIndex];
            for (const auto& field : node.reflection.fields()) {
                if (isFieldUnused(node.name, field.visibility, field.name)) { continue; }
                const auto found = identities.find(fieldResource(node, field));
                if (found == identities.end()) { continue; }
                const size_t candidateIndex = found->second;
                if (!candidates[candidateIndex].eligible || !hasSubresourceUse[candidateIndex]) { continue; }
                const bool writes = fieldAccessWrites(field);
                const SyncScope scope = fieldAccessScope(field, node.kind);
                const bool reads = !writes ||
                    (static_cast<uint64_t>(scope.access) & static_cast<uint64_t>(kReadBits)) != 0;
                const bool initializes = field.initialization != RenderGraphInitialization::Unknown ||
                    (writes && !reads);
                candidates[candidateIndex].subresourceUses.push_back({
                    .pass = passIndex,
                    .writes = writes,
                    .reads = reads,
                    .initializes = initializes,
                    .bufferRange = field.bufferRange,
                    .textureRange = field.textureRange,
                });
            }
        }
        std::vector<GraphResourceAliasDependency> dependencies;
        for (const auto& edge : graph.edges()) {
            const auto source = passIndices.find(edge.srcPass);
            const auto destination = passIndices.find(edge.dstPass);
            if (source != passIndices.end() && destination != passIndices.end()) {
                dependencies.push_back({source->second, destination->second});
            }
        }
        auto planned = buildGraphResourceAliasPlan(executionList.size(), candidates, dependencies);
        if (!planned) { return makeError(planned.error()); }
        aliasPlan = std::move(*planned);
        eligibleCount = 0;
        for (size_t candidateIndex = 0; candidateIndex < candidates.size(); ++candidateIndex) {
            if (candidates[candidateIndex].eligible &&
                candidateIndex < aliasPlan.resourceSlots.size() &&
                aliasPlan.resourceSlots[candidateIndex] != kNoGraphResourceAliasSlot) {
                ++eligibleCount;
            }
        }
    }
    for (const auto& group : aliasPlan.slots) {
        if (group.resources.size() < 2) { continue; }
        std::vector<Description> descriptions;
        for (size_t member : group.resources) { descriptions.push_back(description(resources.at(names[member]))); }
        auto allocations = [&]() {
            if constexpr (texture) { return graphDevice.createAliasedTextures(descriptions); }
            else { return graphDevice.createAliasedBuffers(descriptions); }
        }();
        if (!allocations) { log += std::string("Create ") + kind + " alias slot failed"; return makeError(allocations.error()); }
        for (size_t member = 0; member < group.resources.size(); ++member) {
            auto& slot = resources.at(names[group.resources[member]]);
            if constexpr (texture) { slot.texture = std::move((*allocations)[member]); }
            else { slot.buffer = std::move((*allocations)[member]); }
            slot.aliasTransient = true;
            slot.versionPoolEligible = false;
        }
    }
    for (const auto& name : names) {
        auto& slot = resources.at(name);
        const auto& desc = description(slot);
        if constexpr (texture) {
            if (slot.versionPoolEligible && !slot.texture) {
                const TextureViewDesc viewDesc{.format = desc.format,
                    .range = {.baseMip = 0, .mipCount = desc.mipCount, .baseLayer = 0, .layerCount = desc.layerCount}};
                auto acquired = versionPool.acquireTexture(
                    graphDevice, slot.versionPoolLogicalId, desc, viewDesc, 0,
                    crossFrameTracker, versionPoolDeferredReleases);
                if (!acquired) { log += "Create version-pooled texture failed: " + name; return makeError(acquired.error()); }
                slot.poolOwner = acquired->owner;
                slot.allocationGeneration = acquired->allocationGeneration;
                slot.physicalVersionCount = acquired->physicalVersionCount;
                slot.extraPhysicalVersion = acquired->extraVersion;
                slot.resource.texture = acquired->texture;
                slot.resource.view = acquired->view;
                slot.resource.state = acquired->state;
            } else {
                if (!slot.texture) {
                    auto image = graphDevice.createTexture(desc);
                    if (!image) { log += "Create texture failed: " + name; return makeError(image.error()); }
                    slot.texture = std::move(*image);
                }
                auto view = graphDevice.createTextureView(*slot.texture, {.format = desc.format,
                    .range = {.baseMip = 0, .mipCount = desc.mipCount, .baseLayer = 0, .layerCount = desc.layerCount}});
                if (!view) { log += "Create texture view failed: " + name; return makeError(view.error()); }
                slot.textureView = std::move(*view);
                slot.resource.texture = slot.texture.get();
                slot.resource.view = slot.textureView.get();
            }
        } else {
            if (slot.versionPoolEligible && !slot.buffer) {
                auto acquired = versionPool.acquireBuffer(
                    graphDevice, slot.versionPoolLogicalId, desc, nullptr, 0,
                    crossFrameTracker, versionPoolDeferredReleases);
                if (!acquired) { log += "Create version-pooled buffer failed: " + name; return makeError(acquired.error()); }
                slot.poolOwner = acquired->owner;
                slot.allocationGeneration = acquired->allocationGeneration;
                slot.physicalVersionCount = acquired->physicalVersionCount;
                slot.extraPhysicalVersion = acquired->extraVersion;
                slot.resource.buffer = acquired->buffer;
                slot.resource.bufferView = acquired->view;
                slot.resource.state = acquired->state;
            } else {
                if (!slot.buffer) {
                    auto buffer = graphDevice.createBuffer(desc);
                    if (!buffer) { log += "Create buffer failed: " + name; return makeError(buffer.error()); }
                    slot.buffer = std::move(*buffer);
                }
                if (bindlessPlan.bufferResourceSet.contains(name)) {
                    auto view = graphDevice.createBufferView(*slot.buffer, slot.resource.bufferViewDesc);
                    if (!view) { log += "Create buffer view failed: " + name; return makeError(view.error()); }
                    slot.bufferView = std::move(*view);
                    slot.resource.bufferViewDesc = slot.bufferView->desc();
                }
                slot.resource.buffer = slot.buffer.get();
                slot.resource.bufferView = slot.bufferView.get();
            }
        }
    }
    // Compile-time native measurements only. A failed counterfactual query
    // invalidates diagnostics without discarding successfully allocated work.
    std::vector<uint64_t> independentBytes(names.size(), 0);
    std::vector<bool> independentKnown(names.size(), false);
    std::unordered_set<uint64_t> backingIds;
    for (size_t index = 0; index < names.size(); ++index) {
        const auto& slot = resources.at(names[index]);
        const auto info = memoryInfo(slot);
        const uint64_t backingId = info.backingAllocationId ? info.backingAllocationId : info.allocationId;
        const uint64_t backingBytes = info.backingSizeBytes ? info.backingSizeBytes : info.sizeBytes;
        bool known = info.known && backingId && backingBytes;
        if (known && backingIds.insert(backingId).second) {
            ++memoryStats.backingAllocationCount;
            memoryStats.backingBytes += backingBytes;
        }
        if (slot.aliasTransient) {
            ++aliasedCount;
            auto independent = [&]() {
                if constexpr (texture) { return graphDevice.textureAllocationSize(description(slot)); }
                else { return graphDevice.bufferAllocationSize(description(slot)); }
            }();
            if (independent) { independentBytes[index] = *independent; }
            else {
                known = false;
                spdlog::warn("[RenderGraph] {} memory comparison unavailable for '{}': {}",
                    kind, names[index], resultToString(independent));
            }
        } else if (known) { independentBytes[index] = backingBytes; }
        memoryStats.logicalBytes += independentBytes[index];
        independentKnown[index] = known;
        if (!known) { ++unknownCount; memoryStats.complete = false; }
    }
    for (const auto& slot : aliasPlan.slots) {
        if (slot.resources.size() < 2) { continue; }
        auto& group = memoryStats.slots.emplace_back();
        const auto info = memoryInfo(resources.at(names[slot.resources.front()]));
        group.backingAllocationId = info.backingAllocationId;
        group.backingBytes = info.backingSizeBytes;
        group.complete = info.known && group.backingAllocationId && group.backingBytes;
        for (size_t member : slot.resources) {
            group.resources.push_back(names[member]);
            group.logicalBytes += independentBytes[member];
            group.complete = group.complete && independentKnown[member];
        }
        group.savedBytes = group.complete && group.logicalBytes > group.backingBytes
            ? group.logicalBytes - group.backingBytes : 0;
        group.overheadBytes = group.complete && group.backingBytes > group.logicalBytes
            ? group.backingBytes - group.logicalBytes : 0;
    }
    memoryStats.aliasSlotCount = uint32_t(memoryStats.slots.size());
    memoryStats.savedBytes = memoryStats.complete && memoryStats.logicalBytes > memoryStats.backingBytes
        ? memoryStats.logicalBytes - memoryStats.backingBytes : 0;
    memoryStats.overheadBytes = memoryStats.complete && memoryStats.backingBytes > memoryStats.logicalBytes
        ? memoryStats.backingBytes - memoryStats.logicalBytes : 0;
    spdlog::info("[RenderGraph] {} memory aliasing={} complete={} resources={} eligible={} aliased={} slots={} "
        "independentBytes={} backingBytes={} savedBytes={} overheadBytes={}", kind, enabled, memoryStats.complete,
        count, eligibleCount, aliasedCount, memoryStats.aliasSlotCount, memoryStats.logicalBytes,
        memoryStats.backingBytes, memoryStats.savedBytes, memoryStats.overheadBytes);
    if constexpr (texture) {
        memoryStats.textureCount = count; memoryStats.transientTextureCount = transientCount;
        memoryStats.pinnedTextureCount = pinnedCount; memoryStats.eligibleTextureCount = eligibleCount;
        memoryStats.aliasedTextureCount = aliasedCount; memoryStats.unknownTextureCount = unknownCount;
        textureMemory = std::move(memoryStats);
    } else {
        memoryStats.bufferCount = count; memoryStats.transientBufferCount = transientCount;
        memoryStats.pinnedBufferCount = pinnedCount; memoryStats.eligibleBufferCount = eligibleCount;
        memoryStats.aliasedBufferCount = aliasedCount; memoryStats.unknownBufferCount = unknownCount;
        bufferMemory = std::move(memoryStats);
    }
    return {};
}

Result<> RenderGraphExecutor::Impl::allocateGraphResources(
    Device& graphDevice,
    const RenderGraph& graph,
    const ActiveGraph& activeGraph,
    const RenderGraphCompileOptions& options,
    const BindlessResourcePlan& bindlessPlan,
    std::string& log)
{
    textureMemory = {};
    bufferMemory = {};
    resources.clear();
    versionPool.retireAll(crossFrameTracker, versionPoolDeferredReleases);
    versionPoolDeferredReleases.collect();
    versionPool.clear();
    crossFrameTracker.clear();
    versionPool.setPolicy({
        .mode = options.memoryPolicy,
        .extraVersionBudgetBytes = options.versionPoolBudgetBytes,
        .maxPhysicalVersionsPerResource = std::clamp(options.maxPhysicalVersionsPerResource, 1u, 3u),
    });
    resourceRegistry.reset();
    bindlessLeases.clear();

    ResolvedTextureExtentMap resolvedTextureExtents;
    Result<> extentConstraintResult = resolveTextureOutputExtents(
        graph,
        activeGraph,
        resolvedTextureExtents,
        log);
    if (!extentConstraintResult) {
        return extentConstraintResult;
    }

    buildPassThroughAndLivenessPlan(graphDevice, graph, activeGraph, options, resolvedTextureExtents);
    const BindlessResourcePlan effectiveBindlessPlan = collectBindlessResourcePlan();
    (void)bindlessPlan;

    std::unordered_map<std::string, std::vector<std::string>> aliasesByCanonical;
    for (const auto& [aliasName, canonicalName] : outputAliases) {
        aliasesByCanonical[canonicalName].push_back(aliasName);
    }
    const auto isMarkedOrExtra = [&](std::string_view fullName, bool& outMarked, bool& outExtra) {
        outMarked = isOutputMarked(graph, fullName);
        outExtra = std::find(options.extraOutputs.begin(), options.extraOutputs.end(), fullName) != options.extraOutputs.end();
        if (const auto found = aliasesByCanonical.find(std::string(fullName)); found != aliasesByCanonical.end()) {
            for (const std::string& aliasName : found->second) {
                outMarked = outMarked || isOutputMarked(graph, aliasName);
                outExtra = outExtra ||
                    std::find(options.extraOutputs.begin(), options.extraOutputs.end(), aliasName) != options.extraOutputs.end();
            }
        }
    };

    for (const CompiledNode& node : executionList) {
        for (const RenderGraphField& field : node.reflection.fields()) {
            if (field.isTemporal() || field.visibility != RenderGraphFieldVisibility::Output) {
                continue;
            }

            const std::string fullName = makeRenderGraphFieldName(node.name, field.name);
            if (outputAliases.contains(fullName)) {
                continue;
            }
            ResourceSlot slot;
            bool markedOutput = false;
            bool extraOutput = false;
            isMarkedOrExtra(fullName, markedOutput, extraOutput);

            if (field.resourceType == RenderGraphResourceType::Texture2D) {
                const auto resolvedExtent = resolvedTextureExtents.find(fullName);
                if (resolvedExtent == resolvedTextureExtents.end()) {
                    log = validationPrefix(
                        std::string("resolved texture extent is missing '") + fullName + "'");
                    return makeError(Error::InvalidArgument);
                }

                TextureUsageBits usage = textureUsageForField(field);
                if (usage == TextureUsageBits::None) {
                    usage = TextureUsageBits::ColorAttachment;
                }
                if (field.presentationOutput || markedOutput ||
                    options.enablePreviewOutputAccess) {
                    usage = addTextureUsage(usage, TextureUsageBits::TransferSource);
                    usage = addTextureUsage(usage, TextureUsageBits::Sampled);
                }
                if (debugReadback) { usage = addTextureUsage(usage, TextureUsageBits::TransferSource); }
                for (const RenderGraphEdge& edge : graph.edges()) {
                    if (!activeGraph.activePasses.contains(edge.dstPass) ||
                        isFieldUnused(edge.dstPass, RenderGraphFieldVisibility::Input, edge.dstField)) {
                        continue;
                    }
                    const std::string srcFull = makeRenderGraphFieldName(edge.srcPass, edge.srcField);
                    if (canonicalResourceName(srcFull) != fullName) {
                        continue;
                    }

                    const RenderGraphField* dstField = reflectedField(
                        edge.dstPass,
                        edge.dstField,
                        RenderGraphFieldVisibility::Input);
                    if (dstField != nullptr) {
                        usage = addTextureUsage(usage, textureUsageForField(*dstField));
                    }
                }

                const QueueAccessBits exclusiveQueueAccess =
                    node.queueType == QueueType::Compute ? QueueAccessBits::Compute
                    : node.queueType == QueueType::Copy ? QueueAccessBits::Copy
                    : QueueAccessBits::Graphics;
                TextureDesc desc{
                    .type = field.textureType,
                    .usage = usage,
                    .format = resolveFormat(field.format, defaultFormat),
                    .width = resolvedExtent->second.width,
                    .height = resolvedExtent->second.height,
                    .depth = field.depth,
                    .mipCount = std::max(1u, field.mipCount),
                    .layerCount = field.layerCount,
                    .memoryLocation = MemoryLocation::Device,
                    .queueAccess = field.exclusiveQueueOwnership
                        ? exclusiveQueueAccess
                        : (QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy),
                };

                // Resolve every descriptor before allocating, so different
                // VkImages can be placed into a proven disjoint alias slot.
                slot.transientCandidate = field.lifetime == RenderGraphResourceLifetime::Transient &&
                    field.initialization != RenderGraphInitialization::Unknown && fieldAccessWrites(field);
                slot.pinned = field.presentationOutput || markedOutput || extraOutput;
                slot.versionPoolLogicalId = makeLogicalResourceId("render.graph", fullName).value;
                slot.versionPoolEligible = !debugReadback &&
                    !field.exclusiveQueueOwnership &&
                    !node.preparedScene && node.sceneDependency.source == RenderGraphSceneSource::None &&
                    field.initialization != RenderGraphInitialization::Unknown && fieldAccessWrites(field) &&
                    !effectiveBindlessPlan.sampledImageResourceSet.contains(fullName);
                slot.resource = RenderGraphResource{
                    .type = RenderGraphResourceType::Texture2D,
                    .texture = slot.texture.get(),
                    .view = slot.textureView.get(),
                    .desc = desc,
                    .colorEncoding = field.colorEncoding,
                    .state = ResourceState::Undefined,
                };
            } else if (field.resourceType == RenderGraphResourceType::AccelerationStructure) {
                if (field.exclusiveQueueOwnership) {
                    log = validationPrefix("acceleration structure output '" + fullName +
                        "' does not support exclusiveQueueOwnership");
                    return makeError(Error::InvalidArgument);
                }
                slot.resource = RenderGraphResource{
                    .type = RenderGraphResourceType::AccelerationStructure,
                    .logicalResourceId = (uint64_t{1} << 63) | nextAccelerationStructureResourceId.fetch_add(1),
                };
            } else {
                uint64_t resolvedBufferSize = field.size;
                if (!field.extentSourceInput.empty()) {
                    const auto input = inputAliases.find(makeRenderGraphFieldName(node.name, field.extentSourceInput));
                    if (input == inputAliases.end() || field.extentDivisor == 0) {
                        log = validationPrefix("invalid derived buffer extent for " + fullName);
                        return makeError(Error::InvalidArgument);
                    }
                    const auto sourceExtent = resolvedTextureExtents.find(input->second);
                    if (sourceExtent == resolvedTextureExtents.end()) {
                        log = validationPrefix("buffer extent source is not a texture output: " + input->second);
                        return makeError(Error::InvalidArgument);
                    }
                    const auto tiles = [&](uint32_t n) -> uint64_t {
                        return uint64_t(n / field.extentDivisor + (n % field.extentDivisor != 0u));
                    };
                    const uint64_t elements = std::max<uint64_t>(
                        tiles(sourceExtent->second.width) * tiles(sourceExtent->second.height), 1u);
                    const uint64_t elementBytes = field.structureStride > 0u ? field.structureStride : 1u;
                    resolvedBufferSize = elements * elementBytes;
                }
                if (!field.debugLayout.empty()) {
                    static const auto layouts = renderDebugLayouts();
                    const auto layout = layouts.find(field.debugLayout);
                    if (layout == layouts.end() || !layout->second.stride ||
                        layout->second.stride != field.structureStride || resolvedBufferSize % layout->second.stride != 0) {
                        log = validationPrefix("buffer debug layout/stride mismatch for '" + fullName + "': " + field.debugLayout);
                        return makeError(Error::InvalidArgument);
                    }
                }
                BufferUsageBits usage = bufferUsageForField(field);
                if (usage == BufferUsageBits::None) {
                    usage = BufferUsageBits::Storage;
                }
                BufferViewType viewType = bufferViewTypeForField(field);
                for (const RenderGraphEdge& edge : graph.edges()) {
                    if (!activeGraph.activePasses.contains(edge.dstPass) ||
                        isFieldUnused(edge.dstPass, RenderGraphFieldVisibility::Input, edge.dstField)) {
                        continue;
                    }
                    const std::string srcFull = makeRenderGraphFieldName(edge.srcPass, edge.srcField);
                    if (canonicalResourceName(srcFull) != fullName) {
                        continue;
                    }

                    const RenderGraphField* dstField = reflectedField(
                        edge.dstPass,
                        edge.dstField,
                        RenderGraphFieldVisibility::Input);
                    if (dstField == nullptr) {
                        continue;
                    }
                    usage = addBufferUsage(usage, bufferUsageForField(*dstField));
                    if (dstField->access == RenderGraphResourceAccess::BufferStorageReadWrite ||
                        dstField->access == RenderGraphResourceAccess::BufferStorageWrite) {
                        viewType = dstField->structureStride == 0
                            ? BufferViewType::ReadWriteRaw
                            : BufferViewType::ReadWriteStructured;
                    }
                }

                const bool markedBufferOutput = markedOutput;
                if (debugReadback) { usage = addBufferUsage(usage, BufferUsageBits::TransferSource); }
                if (markedBufferOutput || options.enablePreviewOutputAccess) {
                    usage = addBufferUsage(usage, BufferUsageBits::TransferSource);
                }
                const QueueAccessBits exclusiveQueueAccess =
                    node.queueType == QueueType::Compute ? QueueAccessBits::Compute
                    : node.queueType == QueueType::Copy ? QueueAccessBits::Copy
                    : QueueAccessBits::Graphics;
                BufferDesc desc{
                    .size = resolvedBufferSize,
                    .structureStride = field.structureStride,
                    .usage = usage,
                    .memoryLocation = markedBufferOutput
                        ? MemoryLocation::HostReadback
                        : field.memoryLocation,
                    .queueAccess = field.exclusiveQueueOwnership
                        ? exclusiveQueueAccess
                        : (QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy),
                };

                // Defer allocation until all descriptors and input aliases
                // are resolved, exactly as for graph-owned textures.
                slot.transientCandidate = field.lifetime == RenderGraphResourceLifetime::Transient &&
                    field.initialization != RenderGraphInitialization::Unknown && fieldAccessWrites(field);
                slot.pinned = field.presentationOutput || markedOutput || extraOutput;
                slot.versionPoolLogicalId = makeLogicalResourceId("render.graph", fullName).value;
                slot.versionPoolEligible = !debugReadback &&
                    !field.exclusiveQueueOwnership &&
                    desc.memoryLocation == MemoryLocation::Device &&
                    !node.preparedScene && node.sceneDependency.source == RenderGraphSceneSource::None &&
                    field.initialization != RenderGraphInitialization::Unknown && fieldAccessWrites(field) &&
                    !effectiveBindlessPlan.bufferResourceSet.contains(fullName);
                BufferViewDesc viewDesc{
                    .type = viewType,
                    .range = {.offset = 0, .size = desc.size},
                    .structureStride = desc.structureStride,
                };

                slot.resource = RenderGraphResource{
                    .type = RenderGraphResourceType::Buffer,
                    .buffer = slot.buffer.get(),
                    .bufferView = slot.bufferView.get(),
                    .bufferDesc = desc,
                    .bufferViewDesc = viewDesc,
                    .state = ResourceState::Undefined,
                    .debugLayout = field.debugLayout,
                };
            }

            resources.emplace(fullName, std::move(slot));
        }
    }

    Result<> allocationResult = allocateGraphAliasedResources<RenderGraphResourceType::Texture2D>(
        graphDevice, graph, options, effectiveBindlessPlan, log);
    if (!allocationResult) { return allocationResult; }
    allocationResult = allocateGraphAliasedResources<RenderGraphResourceType::Buffer>(
        graphDevice, graph, options, effectiveBindlessPlan, log);
    if (!allocationResult) { return allocationResult; }
    Result<> extentResult = resolveNodeExecutionExtents(log);
    if (!extentResult) {
        return extentResult;
    }

    if (!effectiveBindlessPlan.sampledImageResources.empty() || !effectiveBindlessPlan.bufferResources.empty()) {
        auto registry = ResourceRegistry::forDevice(graphDevice);
        if (!registry) { return makeError(registry.error()); }
        resourceRegistry = *registry;

        for (const std::string& fullName : effectiveBindlessPlan.sampledImageResources) {
            RenderGraphResource* graphResource = resource(fullName);
            if (graphResource == nullptr || graphResource->view == nullptr) {
                log = validationPrefix(std::string("bindless sampled image resource is missing '") + fullName + "'");
                return makeError(Error::InvalidArgument);
            }

            auto lease = resourceRegistry->sampledImage(*graphResource->view);
            if (!lease) { return makeError(lease.error()); }
            graphResource->bindlessHandle = lease->descriptorHandle();
            graphResource->sampledImageBindlessHandle = lease->descriptorHandle();
            bindlessLeases.push_back(std::move(*lease));
        }

        for (const std::string& fullName : effectiveBindlessPlan.bufferResources) {
            RenderGraphResource* graphResource = resource(fullName);
            if (graphResource == nullptr || graphResource->bufferView == nullptr) {
                log = validationPrefix(std::string("bindless buffer resource is missing '") + fullName + "'");
                return makeError(Error::InvalidArgument);
            }

            auto lease = resourceRegistry->bufferView(*graphResource->bufferView);
            if (!lease) { return makeError(lease.error()); }
            graphResource->bindlessHandle = lease->descriptorHandle();
            bindlessLeases.push_back(std::move(*lease));
        }
    }

    return {};
}

Result<> RenderGraphExecutor::Impl::rebuildGraphResources(
    Device& graphDevice,
    const RenderGraph& graph,
    const ActiveGraph& activeGraph,
    const RenderGraphCompileOptions& options,
    std::string& log)
{
    rebuildInputAliases(graph, activeGraph);
    BindlessResourcePlan bindlessPlan = collectBindlessResourcePlan();
    if ((!bindlessPlan.sampledImageResources.empty() || !bindlessPlan.bufferResources.empty()) &&
        !graphDevice.capabilities().bindlessDescriptorHeap) {
        log = "RenderGraph compile failed: bindless resources require "
            "DeviceCapabilities::bindlessDescriptorHeap";
        return makeError(Error::Unsupported);
    }

    return allocateGraphResources(graphDevice, graph, activeGraph, options, bindlessPlan, log);
}

} // namespace metallic::render
