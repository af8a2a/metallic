#include "Runtime/Render/RenderGraph/RenderGraphExecutorInternal.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Profiling/CPUPhaseTrace.h"
#include "Runtime/Render/RenderGraph/RenderGraphGPULabels.h"
#include "Runtime/Render/Streamer/StreamingUploads.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Subsystem/BuiltinRenderSubsystems.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Task/TaskSystem.h"

#include <algorithm>
#include <mutex>
#include <thread>
#include <utility>

namespace metallic::render {

using namespace detail;

RenderGraphProperties mergeRenderGraphProperties(
    const RenderGraphProperties& staticProperties,
    const RenderGraphProperties& runtimeProperties)
{
    RenderGraphProperties merged = staticProperties.is_object()
        ? staticProperties
        : RenderGraphProperties::object();
    if (!runtimeProperties.is_object()) {
        return merged;
    }

    std::function<void(RenderGraphProperties&, const RenderGraphProperties&)> mergeObject =
        [&](RenderGraphProperties& destination, const RenderGraphProperties& source) {
            for (auto iter = source.begin(); iter != source.end(); ++iter) {
                if (iter.value().is_object() &&
                    destination.contains(iter.key()) &&
                    destination[iter.key()].is_object()) {
                    mergeObject(destination[iter.key()], iter.value());
                    continue;
                }
                destination[iter.key()] = iter.value();
            }
        };
    mergeObject(merged, runtimeProperties);
    return merged;
}

RenderGraphExecutor::RenderGraphExecutor()
    : impl_(std::make_unique<Impl>())
{
}

RenderGraphExecutor::RenderGraphExecutor(RenderSubsystemHost& subsystemHost, RenderWorld& world)
    : impl_(std::make_unique<Impl>())
{
    impl_->subsystemHost = &subsystemHost;
    impl_->world = &world;
}

RenderGraphExecutor::~RenderGraphExecutor() = default;
RenderGraphExecutor::RenderGraphExecutor(RenderGraphExecutor&&) noexcept = default;
RenderGraphExecutor& RenderGraphExecutor::operator=(RenderGraphExecutor&&) noexcept = default;

Result<> RenderGraphExecutor::compile(
    Device& device,
    const RenderGraph& graph,
    uint32_t width,
    uint32_t height,
    std::string& log)
{
    return compile(device, graph, width, height, RenderGraphCompileOptions{}, log);
}

Result<> RenderGraphExecutor::compile(
    Device& device,
    const RenderGraph& authoredGraph,
    uint32_t width,
    uint32_t height,
    const RenderGraphCompileOptions& options,
    std::string& log)
{
    const bool sceneRealtimeGI = usesSceneRealtimeGI(authoredGraph);
    const uint64_t previousRealtimeGIScene = impl_->realtimeGIScene;
    impl_->sceneRealtimeGICapable = sceneRealtimeGI && device.capabilities().shaderStorageImageExtendedFormats;
    impl_->sceneRealtimeGIAllowsPhysicalAtmosphere = sceneRealtimeGIAllowsPhysicalAtmosphere(authoredGraph);
    impl_->realtimeGIScene = impl_->sceneRealtimeGICapable ? realtimeGISceneIdentity(
        impl_->runtimeScene, *impl_->world, impl_->sceneRealtimeGIAllowsPhysicalAtmosphere) : 0;
    impl_->realtimeGIProperties.clear();
    std::optional<RenderGraph> resolvedGraph;
    if (hasSceneRealtimeGIRoute(authoredGraph)) {
        resolvedGraph = authoredGraph;
        if (!resolveSceneRealtimeGI(*resolvedGraph, impl_->realtimeGIScene ? impl_->runtimeScene : nullptr,
                impl_->realtimeGIProperties, log)) {
            impl_->isCompiled = false;
            return makeError(Error::InvalidArgument);
        }
        spdlog::info("[RenderGraph] Scene realtime GI: {}", impl_->realtimeGIScene ? "enabled" : "direct lighting");
    }
    const RenderGraph& graph = resolvedGraph ? *resolvedGraph : authoredGraph;
    impl_->captureGraphName = graph.name();
    impl_->capturedExecution.reset();
    impl_->capturedCompletion = {};
    impl_->capturedExternalSubmission.reset();
    RenderGraphLogScope compileScope(
        "compile graph '" + graph.name() + "' " + std::to_string(width) + "x" + std::to_string(height));
    SlangShaderValidationScope shaderValidationScope;
    spdlog::info(
        "[RenderGraph] Compile inputs graphNodes={} graphEdges={} markedOutputs={} extraOutputs={}",
        graph.nodes().size(),
        graph.edges().size(),
        graph.outputs().size(),
        options.extraOutputs.size());

    if (impl_->debugObserver) {
        impl_->debugGraph = {{"id", std::to_string(impl_->debugGraphId)}, {"generation", ++impl_->debugGeneration},
            {"state", "Unavailable"}, {"reason", "Graph recompilation invalidates pending handles until success"}};
        impl_->debugObserver->compiled(impl_->debugGraph);
    }

    if (width == 0 || height == 0) {
        log = validationPrefix("invalid default dimensions");
        return makeError(Error::InvalidArgument);
    }

    std::string validationLog;
    if (!graph.validate(validationLog)) {
        log = validationLog;
        impl_->isCompiled = false;
        return makeError(Error::InvalidArgument);
    }
    impl_->debugReadback = options.enableDebugReadback || impl_->debugObserver != nullptr;

    std::unordered_map<std::string, std::unique_ptr<RenderGraphPass>> schedulingPasses;
    const auto schedulingTraits = [&](const RenderGraphNode& node) {
        auto pass = createRenderGraphPass(node.type);
        ActiveGraphSchedulingTraits traits;
        if (pass) {
            pass->setProperties(mergeRenderGraphProperties(node.properties, node.runtimeProperties));
            traits.opaque = !pass->supportsAsyncQueue();
            traits.queue = traits.opaque ? QueueType::Graphics : pass->queueType();
        }
        schedulingPasses.emplace(node.name, std::move(pass));
        return traits;
    };
    ActiveGraph activeGraph;
    if (!buildActiveGraph(graph, options.extraOutputs, activeGraph, log, schedulingTraits)) {
        impl_->isCompiled = false;
        return makeError(Error::InvalidArgument);
    }
    spdlog::info(
        "[RenderGraph] Active graph passCount={} requestedExtraOutputs={}",
        activeGraph.executionOrder.size(),
        options.extraOutputs.size());

    Result<> pendingResult;
    {
        RenderGraphLogScope scope("wait for previous submitted RenderGraph work");
        pendingResult = impl_->waitForSubmittedWork(UINT64_MAX);
    }
    if (!pendingResult) {
        log = resultMessage("RenderGraph waitForSubmittedWork", pendingResult);
        impl_->isCompiled = false;
        return pendingResult;
    }
    const uint32_t requestedFrameSlots = std::clamp(options.maxFramesInFlight, 1u, 3u);
    if (impl_->submissionSlots.size() != requestedFrameSlots) {
        impl_->submissionSlots.clear();
        impl_->submissionSlots.reserve(requestedFrameSlots);
        for (uint32_t i = 0; i < requestedFrameSlots; ++i) {
            impl_->submissionSlots.push_back(std::make_unique<Impl::SubmissionSlot>(i));
        }
    }
    impl_->peakManagedVramBytes = 0;
    impl_->graphHistoryResources.reset();

    const auto releaseCompiledState = [&](bool collectStreams) {
        impl_->executionList.clear();
        impl_->textureMemory = {};
        impl_->bufferMemory = {};
        impl_->resources.clear();
        impl_->inputAliases.clear();
        impl_->outputAliases.clear();
        impl_->unusedPassFields.clear();
        impl_->consumedOutputs.clear();
        impl_->graphConsumedOutputs.clear();
        impl_->proceduralAccelerationStructureOutputs.clear();
        impl_->resourceRegistry.reset();
        impl_->bindlessLeases.clear();
        impl_->graphHistoryResources.reset();
        impl_->isCompiled = false;
        if (collectStreams) {
            if (auto* streamer = impl_->streamerSubsystem(); streamer != nullptr) {
                streamer->collectReleasedStreams();
            }
        }
    };

    impl_->firstFeatureReservations.clear();
    if (!impl_->isCompiled &&
        (!impl_->executionList.empty() || !impl_->resources.empty())) {
        releaseCompiledState(true);
    }
    device.logMemoryBudget("graph load / previous work complete");
    MemoryBudgetReservation graphReservation;
    std::unordered_map<std::string, MemoryBudgetReservation> featureReservations;
    const auto budgetPolicy = device.memoryBudget().policy;
    Result<> budgetResult = device.reserveMemoryBudget(budgetPolicy.graphReserveBytes).transform([&](auto rhiValue) { graphReservation = std::move(rhiValue); });
    for (const auto& passName : activeGraph.executionOrder) {
        const auto passIter = schedulingPasses.find(passName);
        if (budgetResult && passIter != schedulingPasses.end() && passIter->second != nullptr &&
                passIter->second->requiresExternalFeatureMemoryReserve(device)) {
            budgetResult = device.reserveMemoryBudget(budgetPolicy.externalFeatureReserveBytes).transform([&](auto rhiValue) { featureReservations[passName] = std::move(rhiValue); });
        }
    }
    if (!budgetResult) {
        log = "Unified GPU budget cannot reserve headroom for graph resources and external features";
        impl_->isCompiled = false;
        return budgetResult;
    }
    device.logMemoryBudget("graph load / headroom reserved");

    if (impl_->device != nullptr && impl_->device != &device) {
        impl_->tracyGpuProfiler = {};
        impl_->viewBuffers.clear();
        impl_->hasPreviousView = false;
        for (auto& slot : impl_->submissionSlots) {
            slot->commandBuffers.clear();
            (void)slot->frame.reset();
            slot->queues = {};
        }
        impl_->lastSubmittedCompletion = {};
        impl_->submissionTrackers.clear();
        impl_->pendingSceneResourceSnapshot.reset();
    }

    if (impl_->ownedViewProperties != graph.viewProperties()) {
        const bool hadView = impl_->renderView() != nullptr;
        if (!graph.viewProperties().is_object()) {
            log = "RenderGraph view must be an object";
            impl_->isCompiled = false;
            return makeError(Error::InvalidArgument);
        }
        impl_->ownedView = RenderView{};
        impl_->hasOwnedView = !graph.viewProperties().empty();
        if (impl_->hasOwnedView && (!impl_->ownedView.setCameraProperties(
                graph.viewProperties().value("camera", RenderGraphProperties::object())) ||
                !impl_->ownedView.setRenderResolutionProperties(
                    graph.viewProperties().value("renderResolution", RenderGraphProperties::object())) ||
                !graph.viewProperties().value("temporalJitter", RenderGraphProperties(false)).is_boolean())) {
            log = "RenderGraph contains invalid view properties";
            impl_->isCompiled = false;
            return makeError(Error::InvalidArgument);
        }
        impl_->ownedView.setTemporalJitter(graph.viewProperties().value("temporalJitter", false));
        impl_->ownedViewProperties = graph.viewProperties();
        impl_->hasPreviousView = false;
        if (hadView != (impl_->renderView() != nullptr)) { impl_->isCompiled = false; }
    }
    impl_->accessPlan = {};
    impl_->accessPlanPassOffset = 0;
    impl_->frameProviderResources.clear();
    impl_->frameProviderByResource.clear();
    impl_->accessResources.clear();
    impl_->accessBindings.clear();
    if (!registerBuiltInRenderSubsystems(*impl_->subsystemHost, log)) {
        impl_->isCompiled = false;
        return makeError(Error::InvalidArgument);
    }
    if (impl_->subsystemHost->device() != nullptr && impl_->subsystemHost->device() != &device) {
        if (impl_->subsystemHost != &impl_->ownedSubsystemHost) {
            log = "RenderGraphExecutor external RenderSubsystemHost belongs to another Device";
            impl_->isCompiled = false;
            return makeError(Error::InvalidArgument);
        }
        impl_->subsystemHost->shutdown();
    }
    if (impl_->subsystemHost == &impl_->ownedSubsystemHost &&
        impl_->subsystemHost->device() == &device &&
        impl_->subsystemHost->frameSlotCount() != 0 &&
        impl_->subsystemHost->frameSlotCount() != requestedFrameSlots) {
        impl_->subsystemHost->shutdown();
    }
    Result<> subsystemResult = impl_->subsystemHost->initialize(device,
        impl_->subsystemHost->frameSlotCount() != 0 ? impl_->subsystemHost->frameSlotCount() : requestedFrameSlots, log);
    if (!subsystemResult) {
        impl_->isCompiled = false;
        return subsystemResult;
    }
    impl_->subsystemHost->setWorld(impl_->world);

    impl_->requiredSubsystemIds.clear();
    impl_->requiredSubsystemIds.emplace_back(StreamerSubsystem::kSubsystemId);
    std::unordered_set<std::string> requiredSubsystemSet(impl_->requiredSubsystemIds.begin(), impl_->requiredSubsystemIds.end());
    std::vector<std::pair<std::string, std::string>> passSubsystemRequirements;
    for (const std::string& passName : activeGraph.executionOrder) {
        const RenderGraphNode* node = graph.findNode(passName);
        if (node == nullptr) {
            continue;
        }
        const auto& pass = schedulingPasses.at(passName);
        if (pass == nullptr) {
            log = validationPrefix(std::string("unknown pass type '") + node->type + "'");
            impl_->isCompiled = false;
            return makeError(Error::InvalidArgument);
        }
        for (RenderSubsystemId id : pass->requiredSubsystems()) {
            if (requiredSubsystemSet.emplace(id).second) {
                impl_->requiredSubsystemIds.emplace_back(id);
                passSubsystemRequirements.emplace_back(std::string(id), passName);
            }
        }
    }
    subsystemResult = impl_->subsystemHost->activate(StreamerSubsystem::kSubsystemId, log);
    if (!subsystemResult) {
        impl_->isCompiled = false;
        return subsystemResult;
    }
    for (const auto& [subsystemId, passName] : passSubsystemRequirements) {
        std::string activationLog;
        subsystemResult = impl_->subsystemHost->activate(subsystemId, activationLog);
        if (!subsystemResult) {
            log = "RenderGraph pass '" + passName + "' requires subsystem '" +
                subsystemId + "': " + activationLog;
            impl_->isCompiled = false;
            return subsystemResult;
        }
    }

    const auto* view = impl_->renderView();
    const uint32_t renderWidth = view != nullptr ? view->renderWidth(width) : width;
    const uint32_t renderHeight = view != nullptr ? view->renderHeight(height) : height;
    const bool dimensionsChanged = impl_->width != width || impl_->height != height ||
        impl_->renderWidth != renderWidth || impl_->renderHeight != renderHeight;
    if (!options.displayOutput.valid()) {
        log = "Invalid display output parameters";
        return makeError(Error::InvalidArgument);
    }
    const bool canReuseCompiledPasses = previousRealtimeGIScene == impl_->realtimeGIScene &&
        impl_->displayOutput == options.displayOutput &&
        impl_->canReuseCompiledPasses(device, graph, activeGraph);
    impl_->displayOutput = options.displayOutput;

    impl_->device = &device;
    impl_->compileOptions = options;
    impl_->width = width;
    impl_->height = height;
    impl_->renderWidth = renderWidth;
    impl_->renderHeight = renderHeight;

    StreamerSubsystem* sceneResources = impl_->streamerSubsystem();
    if (sceneResources == nullptr) {
        log = "RenderGraph compile failed: render.streamer was not activated";
        impl_->isCompiled = false;
        return makeError(Error::Failure);
    }

    const RenderGraphCompileContext compileContext{
        .device = &device,
        .graphicsQueue = device.getQueue(QueueType::Graphics),
        .runtimeScene = impl_->runtimeScene,
        .renderWorld = impl_->world,
        .subsystemHost = impl_->subsystemHost,
        .width = renderWidth,
        .height = renderHeight,
        .defaultFormat = impl_->defaultFormat,
        .debugReadback = impl_->debugReadback,
        .renderView = impl_->renderView(),
        .displayOutput = impl_->displayOutput,
        .presentationWidth = width, .presentationHeight = height,
    };

    if (auto* gpuScene = impl_->subsystemHost->get<GPUSceneSubsystem>()) {
        gpuScene->setDebugReadbackEnabled(impl_->debugReadback);
    }

    const auto initializeGraphHistory = [&]() -> Result<> {
        const uint32_t maxAllowedHistorySlots = std::max(2u, requestedFrameSlots);
        uint32_t requiredGraphHistorySlots = 2u;
        for (const auto& node : impl_->executionList) {
            for (const RenderGraphField& field : node.reflection.fields()) {
                if (!field.isTemporal() || !field.temporal.graphOwnedHistory) { continue; }
                if (field.temporal.access == RenderGraphTemporalAccess::ReadPrevious) {
                    const int64_t offset = static_cast<int64_t>(field.temporal.frameOffset);
                    const bool validOffset = offset < 0 &&
                        static_cast<uint64_t>(-offset) < maxAllowedHistorySlots;
                    if (!validOffset) {
                        log = "RenderGraph compile failed: temporal field '" +
                            makeRenderGraphFieldName(node.name, field.name) + "' frameOffset " +
                            std::to_string(field.temporal.frameOffset) + " is out of range for " +
                            std::to_string(maxAllowedHistorySlots) + " graph history slots";
                        impl_->isCompiled = false;
                        return makeError(Error::InvalidArgument);
                    }
                    requiredGraphHistorySlots = std::max<uint32_t>(
                        requiredGraphHistorySlots,
                        static_cast<uint32_t>(1ull + static_cast<uint64_t>(-offset)));
                }
            }
        }
        // Under MinimizeMemory, only allocate the temporal history depth actually
        // requested by passes (2 slots for standard -1 ping-pong even when
        // maxFramesInFlight == 3); MaximizeOverlap retains full flight-depth slots.
        const uint32_t graphHistorySlots = options.memoryPolicy == RenderGraphMemoryPolicy::MaximizeOverlap
            ? maxAllowedHistorySlots
            : requiredGraphHistorySlots;
        if (auto result = impl_->graphHistoryResources.initialize(device, graphHistorySlots); !result) {
            log = resultMessage("RenderGraph history initialization", result);
            impl_->isCompiled = false;
            return result;
        }
        return {};
    };

    if (canReuseCompiledPasses) {
        impl_->isCompiled = false;
        Result<> refreshResult;
        {
            RenderGraphLogScope scope("refresh reusable passes");
            refreshResult = impl_->refreshReusablePasses(graph, activeGraph, compileContext, log);
        }
        if (!refreshResult) {
            return refreshResult;
        }
        if (auto historyResult = initializeGraphHistory(); !historyResult) {
            return historyResult;
        }

        Result<> resourceResult;
        graphReservation.reset();
        {
            RenderGraphLogScope scope("rebuild graph resources");
            resourceResult = impl_->rebuildGraphResources(device, graph, activeGraph, options, log);
        }
        if (!resourceResult) {
            return resourceResult;
        }

        impl_->sceneBindingsReady = true;
        impl_->isCompiled = true;
        log = dimensionsChanged ? "RenderGraph resized" : "RenderGraph resources rebuilt";
        impl_->firstFeatureReservations = std::move(featureReservations);
        device.logMemoryBudget("graph rebuilt / external feature pending");
        impl_->publishDebugGraph(graph);
        return {};
    }

    releaseCompiledState(false);
    device.logMemoryBudget("graph load / previous graph resources released");
    struct FailedCompileCleanup {
        const decltype(releaseCompiledState)& release;
        bool committed = false;
        ~FailedCompileCleanup()
        {
            if (!committed) {
                release(true);
            }
        }
    } failedCompileCleanup{releaseCompiledState};

    for (const std::string& passName : activeGraph.executionOrder) {
        const RenderGraphNode* node = graph.findNode(passName);
        if (node == nullptr) {
            log = validationPrefix(std::string("active pass is missing '") + passName + "'");
            return makeError(Error::InvalidArgument);
        }

        std::unique_ptr<RenderGraphPass> pass = std::move(schedulingPasses.at(passName));
        if (pass == nullptr) {
            log = validationPrefix(std::string("unknown pass type '") + node->type + "'");
            return makeError(Error::InvalidArgument);
        }
        const RenderGraphProperties effectiveProperties =
            mergeRenderGraphProperties(node->properties, node->runtimeProperties);
        pass->setProperties(effectiveProperties);
        impl_->executionList.push_back(Impl::CompiledNode{
            .id = node->id, .name = node->name, .type = node->type,
            .staticProperties = node->properties, .runtimeProperties = node->runtimeProperties,
            .effectiveProperties = effectiveProperties, .pass = std::move(pass),
        });
        auto& compiledNode = impl_->executionList.back();
        compiledNode.sceneDependency = compiledNode.pass->sceneDependency();
        // Resolve input optionality before scene preparation, using the same
        // scene-independent reflection contract as RenderGraph::validate().
        compiledNode.reflection = compiledNode.pass->reflect(RenderGraphCompileContext{});
    }
    spdlog::info("[RenderGraph] Created {} compiled pass objects", impl_->executionList.size());
    impl_->rebuildInputAliases(graph, activeGraph);
    std::vector<Impl::SceneBinding> sceneBindings;
    Result<> bindingResult = impl_->resolveSceneBindings(sceneBindings, log);
    if (!bindingResult) { return bindingResult; }
    for (size_t index = 0; index < impl_->executionList.size(); ++index) {
        auto& node = impl_->executionList[index];
        node.sceneBinding = sceneBindings[index];
        impl_->applySceneProperties(node, node.sceneBinding);
        auto nodeContext = impl_->contextForScene(compileContext, node.sceneBinding);
        Result<> result;
        {
            ScopedShaderDependencyCapture sceneCapture(node.sceneShaderDependencies.get());
            result = impl_->prepareNodeScene(node, nodeContext, log);
        }
        if (!result) { return result; }
        {
            ScopedShaderDependencyCapture passCapture(node.shaderDependencies.get());
            result = node.pass->prepare(nodeContext, log);
        }
        if (!result) { log = "RenderGraph prepare failed for pass '" + node.name + "': " + log; return result; }
        node.kind = node.pass->kind();
        node.queueType = node.pass->queueType();
        node.reflection = node.pass->reflect(nodeContext);
    }
    if (auto historyResult = initializeGraphHistory(); !historyResult) {
        return historyResult;
    }
    Impl::BindlessResourcePlan bindlessPlan = impl_->collectBindlessResourcePlan();
    if ((!bindlessPlan.sampledImageResources.empty() || !bindlessPlan.bufferResources.empty()) &&
        !device.capabilities().bindlessDescriptorHeap) {
        log = "RenderGraph compile failed: bindless resources require "
            "DeviceCapabilities::bindlessDescriptorHeap";
        return makeError(Error::Unsupported);
    }

    auto cacheSaveDeferral = ShaderRegistry::instance().deferPipelineCacheSaves(device);

    struct NodeCompileWork {
        Impl::CompiledNode* node = nullptr;
        RenderGraphCompileContext context;
        Result<> result;
        std::string log;
    };

    std::vector<NodeCompileWork> compileWorks;
    compileWorks.reserve(impl_->executionList.size());
    for (Impl::CompiledNode& node : impl_->executionList) {
        compileWorks.push_back(NodeCompileWork{
            .node = &node,
            .context = impl_->contextForScene(compileContext, node.sceneBinding, node.preparedScene),
            .result = {},
            .log = {},
        });
    }

    const auto taskSystem = task::detail::tryAcquireTaskSystem();
    const bool parallelCompile = taskSystem != nullptr &&
        !task::isInsideTaskCallback() &&
        compileWorks.size() > 1;

    if (parallelCompile) {
        task::TaskGraph compileGraph("RenderGraph compile passes");
        for (auto& work : compileWorks) {
            compileGraph.addTask({
                .name = "Compile " + work.node->name,
                .category = "Render compilation",
            }, [&work, &shaderValidationScope] {
                SlangShaderValidationScope::ThreadBinding validationBinding(shaderValidationScope);
                RenderGraphLogScope scope(
                    "compile pass '" + work.node->name + "' (" + work.node->type + ")");
                ScopedShaderDependencyCapture passCapture(work.node->shaderDependencies.get());
                work.result = work.node->pass->compile(work.context, work.log);
            });
        }
        auto run = taskSystem->submit(std::move(compileGraph));
        if (run) {
            auto joined = run->wait();
            if (!joined || joined->status != task::TaskGraphStatus::Succeeded) {
                for (auto& work : compileWorks) {
                    if (work.result) {
                        work.result = makeError(Error::Failure);
                        if (work.log.empty()) {
                            work.log = "task graph execution failed or was interrupted";
                        }
                    }
                }
            }
        } else {
            for (auto& work : compileWorks) {
                RenderGraphLogScope scope(
                    "compile pass '" + work.node->name + "' (" + work.node->type + ")");
                ScopedShaderDependencyCapture passCapture(work.node->shaderDependencies.get());
                work.result = work.node->pass->compile(work.context, work.log);
            }
        }
    } else {
        for (auto& work : compileWorks) {
            RenderGraphLogScope scope(
                "compile pass '" + work.node->name + "' (" + work.node->type + ")");
            ScopedShaderDependencyCapture passCapture(work.node->shaderDependencies.get());
            work.result = work.node->pass->compile(work.context, work.log);
        }
    }

    for (auto& work : compileWorks) {
        if (!work.result) {
            log = "RenderGraph compile failed for pass '" + work.node->name + "': " + work.log;
            impl_->isCompiled = false;
            return work.result;
        }
        work.node->pass->setProperties(work.node->effectiveProperties);
    }

    Result<> resourceResult;
    graphReservation.reset(); // Spend the graph promise; newly created resources enter heap usage.
    {
        RenderGraphLogScope scope("allocate graph resources");
        resourceResult = impl_->allocateGraphResources(
            device,
            graph,
            activeGraph,
            options,
            bindlessPlan,
            log);
    }
    if (!resourceResult) {
        impl_->isCompiled = false;
        return resourceResult;
    }

    impl_->initializeGpuTiming(device);
    impl_->sceneBindingsReady = true;
    impl_->isCompiled = true;
    ++impl_->compileGeneration;
    impl_->firstFeatureReservations = std::move(featureReservations);
    failedCompileCleanup.committed = true;
    device.logMemoryBudget("graph compiled / external feature pending");
    log = "RenderGraph compiled";
    impl_->publishDebugGraph(graph);
    return {};
}

Result<> RenderGraphExecutor::reloadShaders(std::string& log)
{
    return reloadShaders({}, log);
}

ShaderHotReloadPlan RenderGraphExecutor::planShaderHotReload(std::span<const std::string> changedFiles) const
{
    ShaderHotReloadPlan plan;
    plan.changedFiles.assign(changedFiles.begin(), changedFiles.end());
    if (!impl_->isCompiled || impl_->device == nullptr || impl_->executionList.empty()) {
        return plan;
    }
    plan.graphGeneration = impl_->compileGeneration;

    std::unordered_set<std::string> normalizedChanged;
    normalizedChanged.reserve(changedFiles.size());
    for (const std::string& path : changedFiles) {
        if (!path.empty()) { normalizedChanged.insert(normalizeHotReloadDependencyPath(path)); }
    }
    const bool filterByChanges = !normalizedChanged.empty();

    std::unordered_map<std::string, RecordedHotReloadShaderRequest> allRequests;
    std::unordered_map<uint64_t, std::string> allSpirvToIdentity;
    std::unordered_set<std::string> affectedIdentitySet;
    std::unordered_map<uint64_t, RecordedHotReloadPipelineTemplate> candidatePipelines;

    auto inspectTracker = [&](const ShaderHotReloadDependencyTracker& tracker) -> bool {
        if (filterByChanges && !tracker.intersects(normalizedChanged)) { return false; }
        std::lock_guard lock(tracker.mutex);
        for (const auto& [identity, req] : tracker.requests) {
            allRequests.try_emplace(identity, req);
            if (!filterByChanges) {
                affectedIdentitySet.insert(identity);
            } else {
                for (const std::string& changed : normalizedChanged) {
                    if (req.normalizedDependencies.contains(changed)) {
                        affectedIdentitySet.insert(identity);
                        break;
                    }
                }
            }
        }
        for (const auto& [spirvHash, identity] : tracker.spirvHashToRequestIdentity) {
            allSpirvToIdentity.try_emplace(spirvHash, identity);
        }
        for (const auto& [psoHash, tmpl] : tracker.pipelines) {
            candidatePipelines.try_emplace(psoHash, tmpl);
        }
        return true;
    };

    for (const Impl::CompiledNode& node : impl_->executionList) {
        const bool passDirty = node.shaderDependencies && inspectTracker(*node.shaderDependencies);
        const bool sceneDirty = node.sceneShaderDependencies && inspectTracker(*node.sceneShaderDependencies);
        if (passDirty || sceneDirty || !filterByChanges) {
            ++plan.affectedPassCount;
        }
    }
    if (impl_->subsystemHost != nullptr) {
        for (const auto& tracker : impl_->subsystemHost->shaderDependencyTrackers()) {
            if (tracker && inspectTracker(*tracker)) {
                ++plan.affectedSubsystemCount;
            }
        }
    }

    plan.affectedRequests.reserve(affectedIdentitySet.size());
    for (const std::string& identity : affectedIdentitySet) {
        if (const auto found = allRequests.find(identity); found != allRequests.end()) {
            plan.affectedRequests.push_back(found->second);
        }
    }

    std::unordered_set<std::string> unchangedNeeded;
    for (auto& [psoHash, tmpl] : candidatePipelines) {
        (void)psoHash;
        bool touchesAffected = false;
        bool allStagesResolved = true;
        std::vector<std::string> stageIdentities;
        for (uint64_t stageHash : tmpl.stageSpirvHashes) {
            if (stageHash == 0) { continue; }
            const auto foundId = allSpirvToIdentity.find(stageHash);
            if (foundId == allSpirvToIdentity.end()) {
                allStagesResolved = false;
                break;
            }
            if (affectedIdentitySet.contains(foundId->second)) {
                touchesAffected = true;
            } else {
                stageIdentities.push_back(foundId->second);
            }
        }
        if (touchesAffected && allStagesResolved) {
            for (const std::string& id : stageIdentities) { unchangedNeeded.insert(id); }
            plan.affectedPipelines.push_back(std::move(tmpl));
        }
    }
    for (const std::string& identity : unchangedNeeded) {
        if (const auto found = allRequests.find(identity); found != allRequests.end()) {
            plan.unchangedStageRequests.push_back(found->second);
        }
    }
    return plan;
}

PreparedHotReloadArtifacts::PreparedHotReloadArtifacts() = default;
PreparedHotReloadArtifacts::~PreparedHotReloadArtifacts() = default;
PreparedHotReloadArtifacts::PreparedHotReloadArtifacts(PreparedHotReloadArtifacts&&) noexcept = default;
PreparedHotReloadArtifacts& PreparedHotReloadArtifacts::operator=(PreparedHotReloadArtifacts&&) noexcept = default;

Result<PreparedHotReloadArtifacts> RenderGraphExecutor::precompileShaderHotReload(
    Device& device, const ShaderHotReloadPlan& plan, std::string& log)
{
    const auto begin = std::chrono::steady_clock::now();
    log.clear();
    PreparedHotReloadArtifacts artifacts;
    artifacts.changedFiles = plan.changedFiles;
    artifacts.graphGeneration = plan.graphGeneration;
    artifacts.affectedPassCount = plan.affectedPassCount;
    artifacts.affectedSubsystemCount = plan.affectedSubsystemCount;

    if (plan.affectedRequests.empty()) {
        artifacts.precompileMilliseconds = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count();
        return artifacts;
    }

    struct OwnedDescView {
        std::vector<const char*> searchPaths;
        std::vector<const char*> capabilities;
        std::vector<SlangMacroDefine> macros;
        SlangShaderDesc desc{};
    };
    auto buildView = [](const RecordedHotReloadShaderRequest& req) -> OwnedDescView {
        OwnedDescView view;
        view.searchPaths.reserve(req.additionalSearchPaths.size());
        for (const std::string& path : req.additionalSearchPaths) { view.searchPaths.push_back(path.c_str()); }
        view.capabilities.reserve(req.capabilities.size());
        for (const std::string& cap : req.capabilities) { view.capabilities.push_back(cap.c_str()); }
        view.macros.reserve(req.macroDefines.size());
        for (const auto& [name, value] : req.macroDefines) {
            view.macros.push_back({name.c_str(), value.c_str()});
        }
        view.desc = SlangShaderDesc{
            .moduleName = req.moduleName.c_str(),
            .entryPointName = req.entryPointName.c_str(),
            .searchPath = req.searchPath.c_str(),
            .profileName = req.profileName.empty() ? kDefaultSlangProfileName : req.profileName.c_str(),
            .additionalSearchPaths = view.searchPaths,
            .capabilities = view.capabilities,
            .macroDefines = view.macros,
            .descriptorHeapMode = req.descriptorHeapMode,
            .descriptorHeapStrides = req.descriptorHeapStrides,
            .optimizationLevel = req.optimizationLevel,
            .postprocessMode = req.postprocessMode,
        };
        return view;
    };

    std::vector<OwnedDescView> views;
    std::vector<SlangShaderDesc> descs;
    views.reserve(plan.affectedRequests.size());
    descs.reserve(plan.affectedRequests.size());
    for (const auto& req : plan.affectedRequests) {
        views.push_back(buildView(req));
        descs.push_back(views.back().desc);
    }

    const size_t hardwareThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
    const size_t workerCount = std::clamp<size_t>(hardwareThreads, 1, 8);
    std::string batchLog;
    auto batch = ShaderRegistry::instance().getWarmupShaders(descs, SlangWarmupBatchOptions{
        .cache = SlangShaderCacheOptions{},
        .jobs = std::min(workerCount, descs.size()),
        .shareSessions = true,
    }, batchLog);
    if (!batch) {
        log = batchLog.empty() ? "Background shader hot-reload compilation failed" : std::move(batchLog);
        return makeError(batch.error());
    }
    if (batch->shaders.size() != plan.affectedRequests.size()) {
        log = "Background shader hot-reload produced incomplete shader results";
        return makeError(Error::Failure);
    }

    std::unordered_map<uint64_t, const std::vector<uint32_t>*> oldHashToNewSpirv;
    artifacts.shaders.reserve(plan.affectedRequests.size() + plan.unchangedStageRequests.size());
    for (size_t i = 0; i < plan.affectedRequests.size(); ++i) {
        const auto& req = plan.affectedRequests[i];
        auto [it, inserted] = artifacts.shaders.insert_or_assign(req.identityKey, std::move(batch->shaders[i]));
        (void)inserted;
        if (req.lastSpirvHash != 0) {
            oldHashToNewSpirv[req.lastSpirvHash] = &it->second.spirv;
        }
    }
    artifacts.recompiledShaderCount = plan.affectedRequests.size();

    for (const auto& req : plan.unchangedStageRequests) {
        const auto view = buildView(req);
        std::string stageLog;
        auto shader = ShaderRegistry::instance().getShader(view.desc, stageLog);
        if (!shader) { continue; }
        auto [it, inserted] = artifacts.shaders.insert_or_assign(req.identityKey, std::move(*shader));
        (void)inserted;
        if (req.lastSpirvHash != 0) {
            oldHashToNewSpirv[req.lastSpirvHash] = &it->second.spirv;
        }
    }

    if (!plan.affectedPipelines.empty()) {
        auto cacheSaveDeferral = ShaderRegistry::instance().deferPipelineCacheSaves(device);
        const size_t pipelineJobs = std::min<size_t>(workerCount, plan.affectedPipelines.size());
        std::vector<std::unique_ptr<ComputePipeline>> compiledCompute(plan.affectedPipelines.size());
        std::vector<std::unique_ptr<GraphicsPipeline>> compiledGraphics(plan.affectedPipelines.size());
        std::atomic<size_t> nextIndex{0};
        std::vector<std::jthread> workers;
        workers.reserve(pipelineJobs);
        for (size_t worker = 0; worker < pipelineJobs; ++worker) {
            workers.emplace_back([&] {
                auto& registry = ShaderRegistry::instance();
                for (;;) {
                    const size_t index = nextIndex.fetch_add(1, std::memory_order_relaxed);
                    if (index >= plan.affectedPipelines.size()) { return; }
                    const auto& tmpl = plan.affectedPipelines[index];
                    auto makeStageModule = [&](uint64_t oldHash, const char* debugName) -> std::unique_ptr<ShaderModule> {
                        if (oldHash == 0) { return {}; }
                        const auto found = oldHashToNewSpirv.find(oldHash);
                        if (found == oldHashToNewSpirv.end() || !found->second || found->second->empty()) { return {}; }
                        auto mod = registry.getShaderModule(device, {.spirv = *found->second, .debugName = debugName});
                        return mod ? std::move(*mod) : std::unique_ptr<ShaderModule>{};
                    };
                    if (tmpl.recipe.type == PipelineRecipeType::Compute) {
                        auto shader = makeStageModule(tmpl.stageSpirvHashes[0], tmpl.recipe.computeShader.sourceEntryPoint.c_str());
                        if (!shader) { continue; }
                        const auto desc = tmpl.recipe.computeDesc(shader.get());
                        if (auto pipe = registry.getComputePipeline(device, desc)) {
                            compiledCompute[index] = std::move(*pipe);
                        }
                    } else if (tmpl.recipe.type == PipelineRecipeType::Graphics) {
                        auto v = makeStageModule(tmpl.stageSpirvHashes[1], tmpl.recipe.vertexShader.sourceEntryPoint.c_str());
                        auto t = makeStageModule(tmpl.stageSpirvHashes[2], tmpl.recipe.taskShader.sourceEntryPoint.c_str());
                        auto m = makeStageModule(tmpl.stageSpirvHashes[3], tmpl.recipe.meshShader.sourceEntryPoint.c_str());
                        auto f = makeStageModule(tmpl.stageSpirvHashes[4], tmpl.recipe.fragmentShader.sourceEntryPoint.c_str());
                        if ((tmpl.stageSpirvHashes[1] && !v) || (tmpl.stageSpirvHashes[2] && !t) ||
                            (tmpl.stageSpirvHashes[3] && !m) || (tmpl.stageSpirvHashes[4] && !f)) {
                            continue;
                        }
                        const auto desc = tmpl.recipe.graphicsDesc(v.get(), t.get(), m.get(), f.get());
                        if (auto pipe = registry.getGraphicsPipeline(device, desc)) {
                            compiledGraphics[index] = std::move(*pipe);
                        }
                    }
                }
            });
        }
        workers.clear();
        for (auto& pipe : compiledCompute) {
            if (pipe) { artifacts.computePipelines.push_back(std::move(pipe)); }
        }
        for (auto& pipe : compiledGraphics) {
            if (pipe) { artifacts.graphicsPipelines.push_back(std::move(pipe)); }
        }
        artifacts.precompiledPipelineCount = artifacts.computePipelines.size() + artifacts.graphicsPipelines.size();
    }

    artifacts.precompileMilliseconds = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin).count();
    return artifacts;
}

Result<> RenderGraphExecutor::applyShaderHotReload(PreparedHotReloadArtifacts&& prepared, std::string& log)
{
    if (!impl_->isCompiled || impl_->device == nullptr) {
        log = "RenderGraph was cleared before async shader hot-reload could be applied";
        return makeError(Error::InvalidArgument);
    }
    if (prepared.graphGeneration != 0 && prepared.graphGeneration != impl_->compileGeneration) {
        log = "RenderGraph was recompiled while async shader hot-reload was in flight";
        return makeError(Error::InvalidArgument);
    }
    ScopedPreparedHotReloadShaders preparedScope(&prepared);
    return reloadShaders(prepared.changedFiles, log);
}

Result<> RenderGraphExecutor::reloadShaders(std::span<const std::string> changedFiles, std::string& log)
{
    RenderGraphLogScope reloadScope("transactional shader reload");
    log.clear();
    if (!impl_->isCompiled || impl_->device == nullptr || impl_->executionList.empty()) {
        log = "RenderGraph shader reload requires a compiled graph";
        return makeError(Error::InvalidArgument);
    }

    std::unordered_set<std::string> normalizedChanged;
    normalizedChanged.reserve(changedFiles.size());
    for (const std::string& path : changedFiles) {
        if (!path.empty()) { normalizedChanged.insert(normalizeHotReloadDependencyPath(path)); }
    }
    const bool filterByChanges = !normalizedChanged.empty();

    std::vector<bool> nodePassDirty(impl_->executionList.size(), !filterByChanges);
    std::vector<bool> nodeSceneDirty(impl_->executionList.size(), !filterByChanges);
    size_t dirtyPassCount = 0;
    bool anySceneDirty = !filterByChanges;
    if (filterByChanges) {
        for (size_t index = 0; index < impl_->executionList.size(); ++index) {
            const auto& node = impl_->executionList[index];
            const bool passDirty = node.shaderDependencies && node.shaderDependencies->intersects(normalizedChanged);
            const bool sceneDirty = node.sceneShaderDependencies && node.sceneShaderDependencies->intersects(normalizedChanged);
            nodePassDirty[index] = passDirty || sceneDirty;
            nodeSceneDirty[index] = sceneDirty;
            if (nodePassDirty[index]) { ++dirtyPassCount; }
            if (sceneDirty) { anySceneDirty = true; }
        }
    } else {
        dirtyPassCount = impl_->executionList.size();
    }

    const bool subsystemsDirty = !filterByChanges ||
        (impl_->subsystemHost != nullptr && impl_->subsystemHost->hasDirtyShaders(normalizedChanged));
    if (filterByChanges && dirtyPassCount == 0 && !subsystemsDirty) {
        log = "No active render passes or subsystems depend on the changed shader file(s)";
        return {};
    }

    Result<> result = impl_->waitForSubmittedWork(UINT64_MAX);
    if (!result) {
        log = resultMessage("RenderGraph waitForSubmittedWork before shader reload", result);
        return result;
    }
    result = impl_->device->waitIdle();
    if (!result) {
        log = resultMessage("Device waitIdle before shader reload", result);
        return result;
    }

    StreamerSubsystem* sceneResources = impl_->streamerSubsystem();
    if (sceneResources == nullptr) {
        log = "RenderGraph shader reload requires render.streamer";
        return makeError(Error::Failure);
    }
    const RenderGraphCompileContext compileContext{
        .device = impl_->device,
        .graphicsQueue = impl_->device->getQueue(QueueType::Graphics),
        .runtimeScene = impl_->runtimeScene,
        .renderWorld = impl_->world,
        .subsystemHost = impl_->subsystemHost,
        .width = impl_->renderWidth,
        .height = impl_->renderHeight,
        .defaultFormat = impl_->defaultFormat,
        .debugReadback = impl_->debugReadback,
        .renderView = impl_->renderView(),
        .displayOutput = impl_->displayOutput,
        .presentationWidth = impl_->width, .presentationHeight = impl_->height,
        .shaderReload = true,
    };

    auto cacheSaveDeferral = ShaderRegistry::instance().deferPipelineCacheSaves(*impl_->device);

    if (anySceneDirty) {
        result = impl_->refreshFrameSceneBindings(nullptr, log);
        if (!result) { return result; }
    }

    struct PendingPassReload {
        size_t nodeIndex = 0;
        Impl::CompiledNode replacement;
        RenderGraphCompileContext context;
        Result<> result;
        std::string passLog;
    };
    std::vector<PendingPassReload> pendingReloads;
    pendingReloads.reserve(dirtyPassCount);
    for (size_t index = 0; index < impl_->executionList.size(); ++index) {
        if (!nodePassDirty[index]) { continue; }
        const Impl::CompiledNode& compiledNode = impl_->executionList[index];
        std::unique_ptr<RenderGraphPass> pass = createRenderGraphPass(compiledNode.type);
        if (pass == nullptr) {
            log = "Shader reload could not recreate pass '" + compiledNode.name +
                "' of type '" + compiledNode.type + "'";
            return makeError(Error::InvalidArgument);
        }
        auto nextPassDeps = std::make_shared<ShaderHotReloadDependencyTracker>();
        auto nextSceneDeps = nodeSceneDirty[index]
            ? std::make_shared<ShaderHotReloadDependencyTracker>()
            : compiledNode.sceneShaderDependencies;
        auto preparedScene = compiledNode.preparedScene;
        if (nodeSceneDirty[index] && preparedScene && preparedScene->geometry) {
            // Reload internal traversal/streaming shaders transactionally as well.
            // A failed replacement must leave the active session and its heap intact.
            preparedScene = std::make_shared<PreparedSceneResources>(*preparedScene);
            preparedScene->state.reset();
            preparedScene->geometry.reset();
            ScopedShaderDependencyCapture sceneCapture(nextSceneDeps.get());
            result = impl_->streamerSubsystem()->prepareScene(compiledNode.sceneRequirements,
                compiledNode.effectiveProperties, compiledNode.sceneBinding.source,
                preparedScene, log, compileContext.debugReadback);
            if (!result) { return result; }
        }
        const auto nodeContext = impl_->contextForScene(compileContext, compiledNode.sceneBinding, preparedScene);
        pass->setProperties(compiledNode.effectiveProperties);
        std::string prepareLog;
        {
            ScopedShaderDependencyCapture passCapture(nextPassDeps.get());
            result = pass->prepare(nodeContext, prepareLog);
        }
        if (!result) {
            log = "Shader reload could not prepare pass '" + compiledNode.name + "' (" +
                compiledNode.type + ")";
            if (!prepareLog.empty()) {
                log += ": " + prepareLog;
            }
            return result;
        }
        const RenderGraphPassKind kind = pass->kind();
        const QueueType queueType = pass->queueType();
        RenderPassReflection reflection = pass->reflect(nodeContext);
        const std::span<const RenderSubsystemId> oldSubsystems =
            compiledNode.pass->requiredSubsystems();
        const std::span<const RenderSubsystemId> newSubsystems = pass->requiredSubsystems();
        const bool subsystemRequirementsMatch =
            oldSubsystems.size() == newSubsystems.size() &&
            std::equal(oldSubsystems.begin(), oldSubsystems.end(), newSubsystems.begin());
        if (kind != compiledNode.kind ||
            queueType != compiledNode.queueType ||
            reflection != compiledNode.reflection ||
            !subsystemRequirementsMatch || pass->sceneDependency() != compiledNode.sceneDependency ||
            pass->sceneResourcesRequired(nodeContext) != compiledNode.sceneRequirements) {
            log = "Shader reload rejected pass '" + compiledNode.name +
                "' because its render-graph contract changed; rebuild the graph instead";
            return makeError(Error::InvalidArgument);
        }

        pendingReloads.push_back(PendingPassReload{
            .nodeIndex = index,
            .replacement = Impl::CompiledNode{
                .id = compiledNode.id,
                .name = compiledNode.name,
                .type = compiledNode.type,
                .kind = kind,
                .queueType = queueType,
                .staticProperties = compiledNode.staticProperties,
                .runtimeProperties = compiledNode.runtimeProperties,
                .effectiveProperties = compiledNode.effectiveProperties,
                .sceneProperties = compiledNode.sceneProperties,
                .pass = std::move(pass),
                .reflection = std::move(reflection),
                .sceneDependency = compiledNode.sceneDependency,
                .preparedScene = std::move(preparedScene),
                .sceneRequirements = compiledNode.sceneRequirements,
                .sceneBinding = compiledNode.sceneBinding,
                .executionWidth = compiledNode.executionWidth,
                .executionHeight = compiledNode.executionHeight,
                .shaderDependencies = std::move(nextPassDeps),
                .sceneShaderDependencies = std::move(nextSceneDeps),
            },
            .context = nodeContext,
        });
    }

    const auto* activePreparedShaders = ScopedPreparedHotReloadShaders::current();
    const auto compilePending = [activePreparedShaders](PendingPassReload& work) {
        RenderGraphLogScope scope(
            "reload shaders for pass '" + work.replacement.name + "' (" +
            work.replacement.type + ")");
        ScopedPreparedHotReloadShaders preparedScope(activePreparedShaders);
        ScopedShaderDependencyCapture passCapture(work.replacement.shaderDependencies.get());
        work.result = work.replacement.pass->compile(work.context, work.passLog);
    };

    const auto taskSystem = task::detail::tryAcquireTaskSystem();
    const bool parallelReload = taskSystem != nullptr &&
        !task::isInsideTaskCallback() &&
        pendingReloads.size() > 1;
    if (parallelReload) {
        task::TaskGraph reloadGraph("RenderGraph reload shaders");
        for (auto& work : pendingReloads) {
            reloadGraph.addTask({
                .name = "Reload " + work.replacement.name,
                .category = "Render compilation",
            }, [&work, &compilePending] { compilePending(work); });
        }
        auto run = taskSystem->submit(std::move(reloadGraph));
        if (run) {
            auto joined = run->wait();
            if (!joined || joined->status != task::TaskGraphStatus::Succeeded) {
                for (auto& work : pendingReloads) {
                    if (work.result) {
                        work.result = makeError(Error::Failure);
                        if (work.passLog.empty()) {
                            work.passLog = "task graph execution failed or was interrupted";
                        }
                    }
                }
            }
        } else {
            for (auto& work : pendingReloads) { compilePending(work); }
        }
    } else {
        for (auto& work : pendingReloads) { compilePending(work); }
    }

    std::string reloadDetails;
    for (auto& work : pendingReloads) {
        if (!work.result) {
            log = "Shader reload failed for pass '" + work.replacement.name + "' (" +
                work.replacement.type + ")";
            if (!work.passLog.empty()) {
                log += ": " + work.passLog;
            }
            return work.result;
        }
        if (!work.passLog.empty()) {
            if (!reloadDetails.empty()) { reloadDetails += '\n'; }
            reloadDetails += work.replacement.name + ": " + work.passLog;
        }
        work.replacement.pass->setProperties(work.replacement.effectiveProperties);
    }

    std::string subsystemLog;
    if (subsystemsDirty && impl_->subsystemHost != nullptr) {
        result = impl_->subsystemHost->reloadShaders(changedFiles, subsystemLog);
        if (!result) {
            log = subsystemLog.empty()
                ? "Render subsystem shader reload failed"
                : std::move(subsystemLog);
            return result;
        }
    }

    for (auto& work : pendingReloads) {
        impl_->executionList[work.nodeIndex] = std::move(work.replacement);
    }
    if (impl_->debugReadback) {
        impl_->debugGraph["generation"] = ++impl_->debugGeneration;
        for (auto& resource : impl_->debugGraph["resources"]) { resource["allocation"] = impl_->debugGeneration; }
        if (impl_->debugObserver) { impl_->debugObserver->compiled(impl_->debugGraph); }
    }
    log = "Reloaded shaders for " + std::to_string(pendingReloads.size()) +
        "/" + std::to_string(impl_->executionList.size()) + " render pass(es)";
    if (!subsystemLog.empty()) {
        log += '\n';
        log += subsystemLog;
    }
    if (!reloadDetails.empty()) {
        log += '\n';
        log += reloadDetails;
    }
    return {};
}


void RenderGraphExecutor::bindRuntimeScene(const scene::Scene* scene)
{
    impl_->runtimeScene = scene;
    if (impl_->world != nullptr) {
        impl_->world->setScene(scene);
    }
}

void RenderGraphExecutor::bindRenderWorld(RenderWorld* world)
{
    impl_->world = world != nullptr ? world : &impl_->ownedWorld;
    impl_->runtimeScene = impl_->world->scene();
    impl_->subsystemHost->setWorld(impl_->world);
}

void RenderGraphExecutor::bindRenderView(RenderView* view)
{
    if (impl_->externalView != view) {
        impl_->externalView = view;
        impl_->hasPreviousView = false;
        impl_->isCompiled = false;
    }
}

RenderView* RenderGraphExecutor::renderView()
{
    return impl_->renderView();
}

RenderSubsystemHost* RenderGraphExecutor::subsystemHost()
{
    return impl_->subsystemHost;
}

const RenderSubsystemHost* RenderGraphExecutor::subsystemHost() const
{
    return impl_->subsystemHost;
}

Result<> RenderGraphExecutor::beginSceneResourcePreparation(
    Device& device,
    const RenderGraphProperties& properties,
    const scene::Scene& scene,
    std::string& log,
    const RenderGraph* graph)
{
    Queue* graphicsQueue = device.getQueue(QueueType::Graphics);
    if (graphicsQueue == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    if (!registerBuiltInRenderSubsystems(*impl_->subsystemHost, log)) {
        return makeError(Error::InvalidArgument);
    }
    Result<> result = impl_->subsystemHost->initialize(device,
        impl_->subsystemHost->frameSlotCount() != 0 ? impl_->subsystemHost->frameSlotCount() : 2, log);
    if (!result) {
        return result;
    }
    result = impl_->subsystemHost->activate(StreamerSubsystem::kSubsystemId, log);
    if (!result) {
        return result;
    }
    StreamerSubsystem* sceneResources = impl_->streamerSubsystem();
    if (sceneResources == nullptr) {
        return makeError(Error::Failure);
    }
    auto sceneProperties = properties;
    if (graph != nullptr) {
        ActiveGraph activeGraph;
        std::string graphLog;
        if (!buildActiveGraph(*graph, activeGraph, graphLog)) {
            log = std::move(graphLog);
            return makeError(Error::InvalidArgument);
        }
        const auto producer = std::find_if(graph->nodes().begin(), graph->nodes().end(), [&](const auto& node) {
            return (node.type == "ScenePathTracePass" || node.type == "SceneRealtimePass" ||
                node.type == "SceneDeferredPass" || node.type == "SceneRTXDIPass" ||
                node.type == "SceneMaterialVisualizationPass" ||
                node.type == "VisibilityBufferPass" || node.type == "VisibilityBufferDeferredPass") &&
                (activeGraph.activePasses.empty() || activeGraph.activePasses.contains(node.name));
        });
        if (producer != graph->nodes().end()) {
            // Reuse the material settings of the scene consumer on compile.
            // The incoming path names the scene currently being opened.
            sceneProperties = mergeRenderGraphProperties(
                mergeRenderGraphProperties(producer->properties, producer->runtimeProperties), properties);
        }
    }
    cancelSceneResourcePreparation();
    return sceneResources->manager().beginAcquireAsync(device, *graphicsQueue, sceneProperties, scene, SceneResourceFeatureBits::Materials |
            SceneResourceFeatureBits::MaterialTextures, log).transform([&](auto value) { impl_->pendingSceneResourceSnapshot = std::move(value); });
}

Result<bool> RenderGraphExecutor::pumpSceneResourcePreparation(
    const scene::Scene& scene,
    double budgetMilliseconds,
    scene::SceneLoadProgress& progress,
    std::string& log)
{
    if (impl_->pendingSceneResourceSnapshot == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    StreamerSubsystem* sceneResources = impl_->streamerSubsystem();
    if (sceneResources == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    return sceneResources->manager().pumpAsync(
        impl_->pendingSceneResourceSnapshot, scene, budgetMilliseconds, progress, log);
}

void RenderGraphExecutor::cancelSceneResourcePreparation()
{
    StreamerSubsystem* sceneResources = impl_->streamerSubsystem();
    if (sceneResources != nullptr) {
        sceneResources->manager().discard(impl_->pendingSceneResourceSnapshot);
    }
    impl_->pendingSceneResourceSnapshot.reset();
}

void RenderGraphExecutor::acceptSceneResourcePreparation()
{
    impl_->pendingSceneResourceSnapshot.reset();
}


GPUCompletionPoint RenderGraphExecutor::lastSubmittedCompletion() const
{
    return impl_->lastSubmittedCompletion;
}

bool RenderGraphExecutor::setDebugObserver(IRenderDebugObserver* observer)
{
    const bool needsCompile = observer && (!impl_->isCompiled || impl_->hasResourceAliases() ||
        (observer->requiresResourceReadback() && !impl_->debugReadback));
    if (needsCompile) {
        // Late attachment to a graph without capture capability must first add
        // transfer usages and pin intermediate lifetimes.
        impl_->isCompiled = false;
    }
    impl_->debugObserver = observer;
    if (observer && !needsCompile && impl_->debugReadback) { observer->compiled(impl_->debugGraph); }
    return needsCompile;
}

Result<> RenderGraphExecutor::waitForSubmittedWork(uint64_t timeoutNanoseconds)
{
    return impl_->waitForSubmittedWork(timeoutNanoseconds);
}

bool RenderGraphExecutor::syncProperties(const RenderGraph& graph)
{
    return syncRuntimeProperties(graph);
}

bool RenderGraphExecutor::syncRuntimeProperties(const RenderGraph& graph)
{
    if (!impl_->isCompiled) {
        return false;
    }

    bool synced = false;
    for (Impl::CompiledNode& compiledNode : impl_->executionList) {
        const RenderGraphNode* graphNode = graph.findNode(compiledNode.id);
        if (graphNode == nullptr ||
            graphNode->name != compiledNode.name ||
            graphNode->type != compiledNode.type ||
            (impl_->realtimeGIProperties.contains(graphNode->id) ?
                applyRealtimeGIProperties(*graphNode, impl_->realtimeGIProperties) != compiledNode.staticProperties :
                graphNode->properties != compiledNode.staticProperties)) {
            return false;
        }

        if (compiledNode.runtimeProperties != graphNode->runtimeProperties) {
            compiledNode.runtimeProperties = graphNode->runtimeProperties;
            impl_->applySceneProperties(compiledNode, compiledNode.sceneBinding);
            synced = true;
        }
    }
    if (synced && impl_->debugReadback) {
        for (auto& description : impl_->debugGraph["passes"]) {
            const auto node = std::find_if(impl_->executionList.begin(), impl_->executionList.end(),
                [&](const auto& value) { return description.at("id") == value.id; });
            if (node != impl_->executionList.end()) { description["runtimeProperties"] = node->runtimeProperties; }
        }
        impl_->debugGraph["runtimeRevision"] = impl_->debugGraph.value("runtimeRevision", uint64_t(0)) + 1;
        if (impl_->debugObserver) { impl_->debugObserver->compiled(impl_->debugGraph); }
    }
    return synced;
}

Result<> RenderGraphExecutor::transitionOutput(
    CommandBuffer& commandBuffer,
    std::string_view fullName,
    ResourceState state)
{
    if (!compiled()) { return makeError(Error::InvalidArgument); }
    const std::string key(impl_->canonicalResourceName(fullName));
    const auto slotIter = impl_->resources.find(key);
    if (slotIter == impl_->resources.end() || slotIter->second.aliasTransient) {
        return makeError(Error::InvalidArgument);
    }
    Impl::ResourceSlot& slot = slotIter->second;
    RenderGraphResource* resource = &slot.resource;
    if (slot.poolOwner) {
        Result<> retainResult = commandBuffer.retainResource(slot.poolOwner);
        if (!retainResult) { return retainResult; }
    }
    if (impl_->lastSubmittedCompletion.valid()) {
        Result<> result = addCommandDependency(commandBuffer, impl_->lastSubmittedCompletion);
        if (!result) { return result; }
        if (auto* frame = metallic::render::RenderFrameContext::from(commandBuffer)) {
            if (std::none_of(impl_->externalCompletions.begin(), impl_->externalCompletions.end(),
                    [&](const auto& point) { return point.sameSubmission(frame->completion()); })) {
                impl_->externalCompletions.push_back(frame->completion());
            }
        }
    }
    const uint64_t backingId = Impl::backingAllocationIdFor(*resource);
    const ResourceState beforeState = resource->state;
    const uint64_t compileGeneration = impl_->profilingGeneration;
    std::shared_ptr<bool> alive = impl_->aliveToken;
    Impl* impl = impl_.get();
    Result<> transitionResult = impl_->transition(
        commandBuffer,
        *resource,
        state,
        explicitAccessForState(resource->type, state));
    if (!transitionResult) { return transitionResult; }
    // Commit pooled/cross-frame backing state ONLY when the external recording
    // is accepted by a queue; roll back recorded resource state on cancellation
    // (reverse transaction order unwinds chained transitions cleanly).
    auto transaction = std::make_shared<SubmissionTransaction>(
        [alive, impl, key, backingId, compileGeneration, state]() {
            if (!alive || !*alive || impl->profilingGeneration != compileGeneration) { return; }
            if (backingId != 0) {
                impl->versionPool.updateBackingState(backingId, state);
                impl->crossFrameTracker.updateBackingState(backingId, state);
            }
            if (auto iter = impl->resources.find(key); iter != impl->resources.end()) {
                if (backingId == 0 || Impl::backingAllocationIdFor(iter->second.resource) == backingId) {
                    iter->second.resource.state = state;
                }
            }
        },
        [alive, impl, key, backingId, compileGeneration, beforeState]() {
            if (!alive || !*alive || impl->profilingGeneration != compileGeneration) { return; }
            if (auto iter = impl->resources.find(key); iter != impl->resources.end()) {
                if (backingId == 0 || Impl::backingAllocationIdFor(iter->second.resource) == backingId) {
                    iter->second.resource.state = beforeState;
                }
            }
        });
    Result<> txResult = commandBuffer.addSubmissionTransaction(std::move(transaction));
    if (!txResult) {
        resource->state = beforeState;
        return txResult;
    }
    return {};
}

RenderGraphResource* RenderGraphExecutor::outputResource(std::string_view fullName)
{
    return impl_->resource(fullName);
}

const RenderGraphResource* RenderGraphExecutor::outputResource(std::string_view fullName) const
{
    return impl_->resource(fullName);
}

bool RenderGraphExecutor::isExportedOutput(std::string_view fullName) const
{
    const auto slot = impl_->resources.find(std::string(impl_->canonicalResourceName(fullName)));
    return slot != impl_->resources.end() && !slot->second.aliasTransient;
}

const RenderGraphTextureMemoryStats& RenderGraphExecutor::textureMemoryStats() const
{
    return impl_->textureMemory;
}

const RenderGraphBufferMemoryStats& RenderGraphExecutor::bufferMemoryStats() const
{
    return impl_->bufferMemory;
}

const RenderGraphExecutionStats& RenderGraphExecutor::executionStats() const
{
    return impl_->lastExecutionStats;
}

void RenderGraphExecutor::setExecutionCaptureEnabled(bool enabled)
{
    impl_->executionCaptureEnabled = enabled;
}

std::shared_ptr<const RenderGraphExecutionSnapshot> RenderGraphExecutor::executionSnapshot() const
{
    const auto& current = impl_->capturedExecution;
    if (!current) { return {}; }
    const bool cancelled = impl_->capturedExternalSubmission && impl_->capturedExternalSubmission->cancelled();
    const bool accepted = impl_->capturedExternalSubmission && impl_->capturedExternalSubmission->resolved() && !cancelled;
    const bool completed = impl_->capturedCompletion.valid() && impl_->capturedCompletion.isComplete() &&
        !impl_->capturedCompletion.isCancelled();
    const bool completionChanged = completed && std::any_of(current->segments.begin(), current->segments.end(),
        [](const auto& segment) { return segment.accepted && !segment.completed; });
    if ((current->externalRecording && current->status == RenderGraphExecutionSnapshotStatus::Recorded && (accepted || cancelled)) ||
        completionChanged) {
        auto updated = std::make_shared<RenderGraphExecutionSnapshot>(*current);
        if (current->externalRecording) {
            updated->status = cancelled ? RenderGraphExecutionSnapshotStatus::Failed : RenderGraphExecutionSnapshotStatus::Submitted;
            updated->success = !cancelled;
        }
        for (auto& segment : updated->segments) {
            if (segment.accepted) { segment.completionKnown = true; segment.completed = completed; }
        }
        impl_->capturedExecution = std::move(updated);
    }
    return impl_->capturedExecution;
}

Result<std::vector<RenderGraphExecutionStats>> RenderGraphExecutor::collectCompletedGpuExecutionStats()
{
    Result<> result = impl_->resolveGpuTimings();
    if (!result) {
        return makeError(result.error());
    }
    auto outStats = std::move(impl_->completedGpuExecutionStats);
    impl_->completedGpuExecutionStats.clear();
    return outStats;
}

const RenderGraphStreamingStats& RenderGraphExecutor::streamingStats() const
{
    static const RenderGraphStreamingStats kEmptyStats;
    const StreamerSubsystem* upload = impl_->subsystemHost != nullptr
        ? impl_->subsystemHost->get<StreamerSubsystem>()
        : nullptr;
    return upload != nullptr ? upload->stats() : kEmptyStats;
}

bool RenderGraphExecutor::compiled() const
{
    const auto* view = impl_->renderView();
    const bool resolutionMatches = view == nullptr ||
        (impl_->renderWidth == view->renderWidth(impl_->width) &&
            impl_->renderHeight == view->renderHeight(impl_->height));
    const bool realtimeGIMatches = !impl_->sceneRealtimeGICapable ||
        impl_->realtimeGIScene == realtimeGISceneIdentity(
            impl_->runtimeScene, *impl_->world, impl_->sceneRealtimeGIAllowsPhysicalAtmosphere);
    return impl_->isCompiled && resolutionMatches && realtimeGIMatches && (!impl_->hasResourceAliases() ||
        std::none_of(impl_->externalCompletions.begin(), impl_->externalCompletions.end(),
            [](const auto& point) { return point.isCancelled(); }));
}

uint32_t RenderGraphExecutor::width() const
{
    return impl_->width;
}

uint32_t RenderGraphExecutor::height() const
{
    return impl_->height;
}

} // namespace metallic::render
