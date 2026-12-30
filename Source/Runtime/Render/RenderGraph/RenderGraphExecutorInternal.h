#pragma once

#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/Profiling/TracyProfiler.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/RenderGraph/RenderGraphInternal.h"
#include "Runtime/Render/RenderGraph/RenderGraphRealtimeGI.h"
#include "Runtime/Render/RenderGraph/RenderGraphResourceAliasPlan.h"
#include "Runtime/Render/RenderPass/RuntimeSceneBinding.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/SceneResourceManager.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"

#include <spdlog/spdlog.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace metallic::render {

class StreamerSubsystem;

RenderGraphProperties mergeRenderGraphProperties(
    const RenderGraphProperties& staticProperties,
    const RenderGraphProperties& runtimeProperties);

namespace detail {

inline std::atomic<uint64_t> nextDebugGraphId{1};
inline std::atomic<uint64_t> nextAccelerationStructureResourceId{1};

struct DebugExecutionScope {
    IRenderDebugObserver* observer = nullptr;
    bool success = false;
    ~DebugExecutionScope() { if (observer) { observer->endExecution(success); } }
};

using RenderGraphLogClock = std::chrono::steady_clock;

inline double renderGraphElapsedMilliseconds(RenderGraphLogClock::time_point begin)
{
    return std::chrono::duration<double, std::milli>(RenderGraphLogClock::now() - begin).count();
}

class RenderGraphLogScope {
public:
    explicit RenderGraphLogScope(std::string label)
        : label_(std::move(label))
    {
        spdlog::info("[RenderGraph] Begin {}", label_);
    }

    ~RenderGraphLogScope()
    {
        spdlog::info("[RenderGraph] End {} in {:.2f} ms", label_, renderGraphElapsedMilliseconds(begin_));
    }

private:
    std::string label_;
    RenderGraphLogClock::time_point begin_ = RenderGraphLogClock::now();
};

class RenderSubsystemFrameEndScope {
public:
    explicit RenderSubsystemFrameEndScope(std::vector<RenderGraphProfileSection>* samples)
        : samples_(samples)
    {
    }

    ~RenderSubsystemFrameEndScope()
    {
        if (host_ != nullptr) {
            host_->endFrame(profiler());
        }
        if (samples_ != nullptr) { *samples_ = std::move(profile_.sections); }
    }

    CPUProfileRecorder* profiler() { return samples_ != nullptr ? &profile_ : nullptr; }
    void endFrameOnExit(RenderSubsystemHost& host) { host_ = &host; }

private:
    RenderSubsystemHost* host_ = nullptr;
    std::vector<RenderGraphProfileSection>* samples_;
    CPUProfileRecorder profile_;
};

} // namespace detail

struct RenderGraphExecutor::Impl {
    struct ResourceSlot {
        std::unique_ptr<Texture> texture;
        std::unique_ptr<TextureView> textureView;
        std::unique_ptr<Buffer> buffer;
        std::unique_ptr<BufferView> bufferView;
        RenderGraphResource resource;
        bool transientCandidate = false;
        bool pinned = false;
        bool aliasTransient = false;
        bool versionPoolEligible = false;
        uint64_t versionPoolLogicalId = 0;
        uint64_t allocationGeneration = 0;
        uint32_t physicalVersionCount = 1;
        bool extraPhysicalVersion = false;
        std::shared_ptr<void> poolOwner;
    };

    struct SceneBinding {
        const scene::Scene* source = nullptr;
        // Capture values, not a pointer dereference during execute: a SceneDocument
        // can be replaced in-place while retaining its C++ address.
        std::array<uint64_t, 7> version{};
        std::string path;
        bool localView = false;
        bool operator==(const SceneBinding&) const = default;

        bool matchesExceptTransform(const SceneBinding& previous) const
        {
            return matches(previous, true, false);
        }

        bool matchesExceptMaterialParameters(const SceneBinding& previous) const
        {
            return matches(previous, false, true);
        }

        bool canReusePass(const SceneBinding& previous, const RenderGraphSceneDependency& dependency) const
        {
            return matches(previous, !dependency.recompileOnTransform,
                dependency.materialParameters != MaterialParameterUpdate::Recompile);
        }

    private:
        bool matches(const SceneBinding& previous, bool allowTransform, bool allowMaterialParameters) const
        {
            if (source != previous.source || path != previous.path || localView != previous.localView) { return false; }
            auto previousVersion = previous.version;
            if (allowTransform) {
                previousVersion[4] = version[4]; // World transform revision.
                previousVersion[5] = version[5]; // Visibility revision.
            }
            if (allowMaterialParameters && source && source->onlyMaterialParametersChangedSince(previous.version[6])) {
                // Scene content is graph content + material revision. Preserve
                // any simultaneous change to the underlying graph content.
                previousVersion[3] += version[6] - previous.version[6];
                previousVersion[6] = version[6];
            }
            return version == previousVersion;
        }
    };

    static SceneBinding captureSceneBinding(const scene::Scene* source);

    struct CompiledNode {
        uint32_t id = 0;
        std::string name;
        std::string type;
        RenderGraphPassKind kind = RenderGraphPassKind::Unsafe;
        QueueType queueType = QueueType::Graphics;
        RenderGraphProperties staticProperties = RenderGraphProperties::object();
        RenderGraphProperties runtimeProperties = RenderGraphProperties::object();
        RenderGraphProperties effectiveProperties = RenderGraphProperties::object();
        RenderGraphProperties sceneProperties = RenderGraphProperties::object();
        std::unique_ptr<RenderGraphPass> pass;
        RenderPassReflection reflection;
        RenderGraphSceneDependency sceneDependency;
        std::shared_ptr<PreparedSceneResources> preparedScene;
        SceneStreamingRequirements sceneRequirements;
        SceneBinding sceneBinding;
        uint32_t executionWidth = 0;
        uint32_t executionHeight = 0;
        std::shared_ptr<ShaderHotReloadDependencyTracker> shaderDependencies =
            std::make_shared<ShaderHotReloadDependencyTracker>();
        std::shared_ptr<ShaderHotReloadDependencyTracker> sceneShaderDependencies =
            std::make_shared<ShaderHotReloadDependencyTracker>();
    };

    struct QueueCommandContext {
        Queue* queue = nullptr;
        std::unique_ptr<CommandPool> commandPool;
    };

    struct SubmissionSlot {
        RenderFrameContext frame;
        std::array<QueueCommandContext, 3> queues;
        std::vector<std::unique_ptr<CommandBuffer>> commandBuffers;
        std::array<std::vector<std::unique_ptr<CommandRecordingContext>>, 3> recordingContexts;
        explicit SubmissionSlot(uint32_t index) : frame(index) {}
    };

    struct PendingTemporalPublication {
        HistoryResourceManager* manager = nullptr;
        std::string historyKey;
        int32_t frameOffset = 0;
        std::optional<uint32_t> slotIndex;
        uint64_t expectedGeneration = 0;
        RenderGraphResourceType type = RenderGraphResourceType::Texture2D;
        ResourceState state = ResourceState::Undefined;
        bool markValid = false;
        std::shared_ptr<void> owner;
    };

    struct SubmissionSegment {
        Queue* queue = nullptr;
        CommandBuffer* commandBuffer = nullptr;
        std::vector<size_t> predecessors;
        GPUCompletionPoint completion;
        uint64_t readyNs = 0;
        bool passWork = false;
        bool accepted = false;
        std::function<void(const GPUCompletionPoint&)> onAccepted;
        std::function<void()> onCancelled;
        MeshletStreamRuntime::RequestReadbackSubmission submitReadback;
        std::vector<GPUCompletionPoint> crossFrameWaits;
        std::vector<std::string> crossFrameWaitReasons;
        std::vector<AcceptedCrossFrameAccess> acceptedAccesses;
        std::vector<PendingTemporalPublication> temporalPublications;
    };

    struct TemporalResourceEntry {
        HistoryResourceManager* manager = nullptr;
        std::string historyKey;
        int32_t frameOffset = 0;
        std::optional<uint32_t> slotIndex;
        uint64_t backingAllocationId = 0;
        uint64_t allocationGeneration = 0;
        uint64_t invalidationRevision = 0;
        uint32_t physicalVersionCount = 2;
        bool valid = false;
        LogicalResourceId logicalId;
        ResourceVersionId version;
        std::shared_ptr<void> owner;
        RenderGraphResource resource;
    };

    struct FrameProviderPlan {
        struct PassTrackedPublication {
            size_t publicationIndex = 0;
            bool writes = false;
        };

        std::vector<std::shared_ptr<FrameExecutionResourceSnapshot>> passSnapshots;
        std::unordered_map<std::string, std::array<double, 3>> publishedObservers;
        std::vector<RenderGraphProviderProducerWork> producerWorks;
        std::unordered_map<uint64_t, size_t> producerByDedupKey;
        std::vector<std::vector<size_t>> passRequiredProducers;
        std::vector<std::vector<GPUCompletionPoint>> passExternalWaits;
        std::vector<std::vector<std::string>> passExternalWaitReasons;
        std::vector<bool> passNeedsHostWriteBarrier;
        std::vector<ExternalResourcePublication> trackedPublications;
        std::vector<std::vector<PassTrackedPublication>> passTrackedPublications;
        std::vector<RenderGraphExternalDomainContract> externalDomains;

        void cancelPendingProducers()
        {
            for (auto& work : producerWorks) {
                if (work.onCancelled) {
                    work.onCancelled();
                    work.onCancelled = nullptr;
                }
                work.onAccepted = nullptr;
            }
        }
    };

    struct BindlessResourcePlan {
        std::vector<std::string> sampledImageResources;
        std::vector<std::string> bufferResources;
        std::unordered_set<std::string> sampledImageResourceSet;
        std::unordered_set<std::string> bufferResourceSet;
    };

    struct ResolvedTextureExtent {
        uint32_t width = 0;
        uint32_t height = 0;
        std::string widthSource;
        std::string heightSource;
    };

    using ResolvedTextureExtentMap = std::unordered_map<std::string, ResolvedTextureExtent>;

    struct TimerRef {
        uint32_t queue = UINT32_MAX;
        uint32_t begin = 0;
    };
    struct NodeRecording {
        CompiledNode* node = nullptr;
        RenderGraphProperties properties;
        std::vector<RenderGraphResource> resources;
        std::unique_ptr<RenderGraphExecutionContext> context;
        RenderGraphNodeExecutionStat stats;
        std::vector<SceneStreamingProfile> streaming;
        std::vector<PendingTemporalPublication> temporalPublications;
        profiling::GPUProfileFrame profile;
        TimerRef passTimer;
        std::vector<TimerRef> sectionTimers;
        TimestampQueryPool* queryPool = nullptr;
        uint32_t queueIndex = 0;
        uint32_t firstQuery = 0;
        uint32_t nextQuery = 0;
        uint32_t endQuery = 0;
        bool timingValid = true;
        bool profilingOverflow = false;
        Result<> result = makeError(Error::Failure);

        TimerRef beginInterval(CommandBuffer& commands)
        {
            if (!queryPool || !timingValid) { return {}; }
            if (nextQuery + 2 > endQuery) { profilingOverflow = true; return {}; }
            TimerRef timer{queueIndex, nextQuery};
            nextQuery += 2;
            timingValid = commands.writeTimestamp(*queryPool, firstQuery + timer.begin, PipelineStageBits::BottomOfPipe).has_value();
            return timer;
        }
        void endInterval(CommandBuffer& commands, TimerRef timer)
        {
            if (!timingValid || timer.queue == UINT32_MAX) { return; }
            timingValid = commands.writeTimestamp(*queryPool, firstQuery + timer.begin + 1, PipelineStageBits::BottomOfPipe).has_value();
        }
    };
    struct GPUTimingSlot {
        std::array<std::unique_ptr<TimestampQueryPool>, 3> queryPools;
        uint32_t firstQuery = 0;
        uint32_t queryCount = 0;
        bool pending = false;
        GPUCompletionPoint completion;
        RenderGraphExecutionStats stats;
        profiling::GPUProfileFrame profile;
        std::array<uint32_t, 3> used{};
        TimerRef frameTimer;
        std::vector<TimerRef> nodeTimers;
        std::vector<std::vector<TimerRef>> sectionTimers;
    };

    static constexpr uint32_t kGPUTimingSlotCount = 3;

    Device* device = nullptr;
    std::unordered_map<std::string, MemoryBudgetReservation> firstFeatureReservations;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t renderWidth = 0;
    uint32_t renderHeight = 0;
    Format defaultFormat = Format::RGBA8Unorm;
    DisplayOutputParameters displayOutput;
    HistoryResourceManager* historyResources = nullptr;
    HistoryResourceManager graphHistoryResources;
    const scene::Scene* runtimeScene = nullptr;
    bool sceneRealtimeGICapable = false;
    bool sceneRealtimeGIAllowsPhysicalAtmosphere = false;
    uint64_t realtimeGIScene = 0;
    detail::RealtimeGIProperties realtimeGIProperties;
    RenderSubsystemHost ownedSubsystemHost;
    RenderWorld ownedWorld;
    RenderSubsystemHost* subsystemHost = &ownedSubsystemHost;
    RenderWorld* world = &ownedWorld;
    RenderView ownedView;
    RenderView* externalView = nullptr;
    bool hasOwnedView = false;
    RenderGraphProperties ownedViewProperties;
    ViewConstants frameView;
    ViewConstants previousView;
    bool hasPreviousView = false;
    GPUCompletionPoint previousViewCompletion;
    RenderGraphProperties frameCameraProperties;
    std::vector<std::shared_ptr<Buffer>> viewBuffers;
    Buffer* frameViewBuffer = nullptr;
    std::vector<CompiledNode> executionList;
    // Shared subsystem hosts may serve independent executors. Their completion
    // trackers cannot protect a shared mutable graph-managed TLAS allocation.
    std::unordered_map<std::string, ResourceSlot> resources;
    std::unordered_map<std::string, std::string> inputAliases;
    // Compile-time zero-copy pass-through outputs mapped to their canonical producer output name.
    std::unordered_map<std::string, std::string> outputAliases;
    // Pass fields omitted from the access plan (accepted pass-throughs and declared unusedInputs).
    std::unordered_set<std::string> unusedPassFields;
    // Canonical producer output names with at least one active reader or external observation.
    std::unordered_set<std::string> consumedOutputs;
    // Canonical producer output names with an active downstream edge or explicit export (excludes blanket debugReadback).
    std::unordered_set<std::string> graphConsumedOutputs;
    // Canonical AccelerationStructure producer outputs with at least one active
    // non-triangleOnly consumer or explicit graph export.
    std::unordered_set<std::string> proceduralAccelerationStructureOutputs;
    detail::GraphResourceAliasPlan textureAliasPlan;
    std::vector<std::string> textureAliasNames;
    RenderGraphTextureMemoryStats textureMemory;
    detail::GraphResourceAliasPlan bufferAliasPlan;
    std::vector<std::string> bufferAliasNames;
    RenderGraphBufferMemoryStats bufferMemory;

    bool hasResourceAliases() const
    {
        return !textureAliasPlan.handoffs.empty() || !bufferAliasPlan.handoffs.empty();
    }
    std::shared_ptr<ResourceRegistry> resourceRegistry;
    std::vector<ResourceLease> bindlessLeases;
    std::shared_ptr<SceneResourceSnapshot> pendingSceneResourceSnapshot;
    std::vector<std::string> requiredSubsystemIds;
    std::vector<std::unique_ptr<SubmissionSlot>> submissionSlots;
    std::unordered_map<Queue*, std::unique_ptr<QueueSubmissionTracker>> submissionTrackers;
    GPUCompletionPoint lastSubmittedCompletion;
    RenderGraphCompileOptions compileOptions;
    CrossFrameResourceTracker crossFrameTracker;
    RenderGraphResourceVersionPool versionPool;
    DeferredReleaseQueue versionPoolDeferredReleases;
    uint64_t peakManagedVramBytes = 0;
    uint64_t peakDeviceTrackedVramBytes = 0;
    uint64_t peakDriverDeviceVramBytes = 0;
    std::deque<TemporalResourceEntry> frameTemporalEntries;
    std::unordered_map<std::string, TemporalResourceEntry*> frameTemporalFieldMap;
    std::unordered_map<const RenderGraphResource*, TemporalResourceEntry*> frameTemporalByResource;
    std::vector<std::shared_ptr<const FrameExecutionResourceSnapshot>> activePassSnapshots;
    std::vector<bool> activePassHostBarrier;
    uint64_t preparedViewFrameIndex = UINT64_MAX;
    Queue* recordingQueue = nullptr;
    detail::GraphAccessPlan accessPlan;
    size_t accessPlanPassOffset = 0;
    std::vector<RenderGraphResource*> accessResources;
    std::vector<detail::GraphAccessBinding> accessBindings;
    std::vector<Queue*> accessPlanQueues;
    struct ProviderResourceCaptureMeta {
        ExternalResourcePublication publication;
        std::string producerName;
        std::vector<std::string> consumerNames;
    };
    std::deque<RenderGraphResource> frameProviderResources;
    std::unordered_map<const RenderGraphResource*, ProviderResourceCaptureMeta> frameProviderByResource;
    std::array<GPUTimingSlot, kGPUTimingSlotCount> gpuTimingSlots;
    std::vector<RenderGraphExecutionStats> completedGpuExecutionStats;
    GPUTimingSlot* activeGpuTimingSlot = nullptr;
    uint32_t nextGpuTimingSlot = 0;
    bool activeGpuTimingValid = false;
    profiling::TracyGPUProfiler tracyGpuProfiler;
    RenderGraphExecutionStats lastExecutionStats;
    bool executionCaptureEnabled = false;
    std::string captureGraphName;
    std::shared_ptr<RenderGraphExecutionSnapshot> activeExecutionCapture;
    mutable std::shared_ptr<const RenderGraphExecutionSnapshot> capturedExecution;
    std::vector<std::vector<RenderGraphExecutionResourceSnapshot>> capturedImports;
    std::vector<Queue*> captureQueues;
    GPUCompletionPoint capturedCompletion;
    std::shared_ptr<SubmissionTransaction> capturedExternalSubmission;
    uint32_t preparationWorkerLimit = 1, preparationBatchWorkload = 1;
    uint64_t executionFrameIndex = 0;
    uint64_t compileGeneration = 0;
    uint64_t profilingGeneration = 0;
    inline static std::atomic_uint64_t nextProfilingGeneration{1};
    std::vector<GPUCompletionPoint> externalCompletions;
    struct SceneStamp {
        std::array<uint64_t, 3> structure{};
        std::array<uint64_t, 2> transforms{};
        uint64_t materials = 0;

        explicit SceneStamp(const scene::Scene* source = nullptr)
        {
            if (!source) { return; }
            const auto& graph = source->sceneGraph();
            structure = {source->resourceIdentity(), graph.contentRevision(), graph.structuralRevision()};
            transforms = {source->transformRevision(), source->visibilityRevision()};
            materials = source->materialRevision();
        }

        bool requiresDrain(const SceneStamp& previous, bool recompileTransforms, bool overlapParameters) const
        {
            return structure != previous.structure || (!overlapParameters && materials != previous.materials) ||
                (recompileTransforms && transforms != previous.transforms);
        }
    };
    SceneStamp recordedSceneStamp;
    bool hasSubmittedWork = false;
    bool isCompiled = false;
    bool sceneBindingsReady = true;
    IRenderDebugObserver* debugObserver = nullptr;
    bool debugReadback = false;
    uint64_t debugGraphId = detail::nextDebugGraphId++;
    uint64_t debugGeneration = 0;
    uint64_t debugExecutionIndex = 0;
    debug::DebugValue debugGraph;
    std::array<uint64_t, 2> debugSceneIdentity{};

    std::shared_ptr<bool> aliveToken = std::make_shared<bool>(true);

    Impl()
    {
        submissionSlots.push_back(std::make_unique<SubmissionSlot>(0));
        submissionSlots.push_back(std::make_unique<SubmissionSlot>(1));
    }

    ~Impl()
    {
        if (aliveToken) { *aliveToken = false; }
        (void)waitForSubmittedWork(UINT64_MAX);
        versionPool.retireAll(crossFrameTracker, versionPoolDeferredReleases);
        versionPoolDeferredReleases.collect();
        versionPool.clear();
        crossFrameTracker.clear();
    }

    RenderView* renderView() { return externalView != nullptr ? externalView : hasOwnedView ? &ownedView : nullptr; }

    void clearFrameTransientState()
    {
        activePassSnapshots.clear();
        activePassHostBarrier.clear();
        frameProviderByResource.clear();
        frameProviderResources.clear();
        frameTemporalByResource.clear();
        frameTemporalFieldMap.clear();
        frameTemporalEntries.clear();
        accessPlan = {};
        accessPlanPassOffset = 0;
        accessResources.clear();
        accessBindings.clear();
        accessPlanQueues.clear();
    }

    struct ExecutionCaptureScope {
        Impl& owner;
        ~ExecutionCaptureScope()
        {
            if (owner.activeExecutionCapture) {
                owner.finishExecutionCapture(RenderGraphExecutionSnapshotStatus::Failed, false);
            }
            owner.clearFrameTransientState();
        }
    };

    void publishDebugGraph(const RenderGraph& graph);
    void beginDebugExecution(uint64_t frameIndex, uint32_t slotIndex);
    void prepareViewCPU(uint64_t frameIndex);
    Result<> prepareView(CommandBuffer& commands, uint64_t frameIndex);
    Result<> prepareResourceRequests(uint64_t frameIndex, FrameProviderPlan& plan, std::string& log);
    StreamerSubsystem* streamerSubsystem() const;
    std::vector<RenderSubsystemId> requiredSubsystemViews() const;
    RenderGraphResource* resource(std::string_view fullName);
    const RenderGraphResource* resource(std::string_view fullName) const;
    std::string_view canonicalResourceName(std::string_view fullName) const;
    static std::string makeFieldUsageKey(
        std::string_view passName,
        RenderGraphFieldVisibility visibility,
        std::string_view fieldName);
    bool isFieldUnused(
        std::string_view passName,
        RenderGraphFieldVisibility visibility,
        std::string_view fieldName) const;
    void buildPassThroughAndLivenessPlan(
        Device& graphDevice,
        const RenderGraph& graph,
        const detail::ActiveGraph& activeGraph,
        const RenderGraphCompileOptions& options,
        const ResolvedTextureExtentMap& resolvedTextureExtents);
    const CompiledNode* compiledNode(std::string_view name) const;
    const RenderGraphField* reflectedField(
        std::string_view passName,
        std::string_view fieldName,
        RenderGraphFieldVisibility visibility) const;
    static bool usesBindlessResource(const CompiledNode& node);
    bool canReuseCompiledPasses(
        Device& newDevice,
        const RenderGraph& graph,
        const detail::ActiveGraph& activeGraph) const;
    void rebuildInputAliases(const RenderGraph& graph, const detail::ActiveGraph& activeGraph);
    RenderGraphCompileContext contextForScene(
        const RenderGraphCompileContext& context, const SceneBinding& binding,
        const std::shared_ptr<PreparedSceneResources>& prepared = {}) const;
    Result<> prepareNodeScene(CompiledNode& node, RenderGraphCompileContext& context, std::string& log);
    void applySceneProperties(CompiledNode& node, const SceneBinding& binding);
    Result<> resolveSceneBindings(std::vector<SceneBinding>& bindings, std::string& log);
    Result<> refreshFrameSceneBindings(HistoryResourceManager* history, std::string& log,
        CPUProfileScope* profile = nullptr, bool overlapParameters = false);
    Result<> refreshReusablePasses(
        const RenderGraph& graph,
        const detail::ActiveGraph& activeGraph,
        const RenderGraphCompileContext& compileContext,
        std::string& log);
    BindlessResourcePlan collectBindlessResourcePlan() const;
    Result<> resolveTextureOutputExtents(
        const RenderGraph& graph,
        const detail::ActiveGraph& activeGraph,
        ResolvedTextureExtentMap& resolvedExtents,
        std::string& log) const;
    Result<> resolveNodeExecutionExtents(std::string& log);
    template <RenderGraphResourceType resourceType>
    Result<> allocateGraphAliasedResources(Device& graphDevice, const RenderGraph& graph,
        const RenderGraphCompileOptions& options, const BindlessResourcePlan& bindlessPlan, std::string& log);
    Result<> allocateGraphResources(
        Device& graphDevice,
        const RenderGraph& graph,
        const detail::ActiveGraph& activeGraph,
        const RenderGraphCompileOptions& options,
        const BindlessResourcePlan& bindlessPlan,
        std::string& log);
    Result<> rebuildGraphResources(
        Device& graphDevice,
        const RenderGraph& graph,
        const detail::ActiveGraph& activeGraph,
        const RenderGraphCompileOptions& options,
        std::string& log);

    static size_t queueContextIndex(QueueType type);
    Result<> waitForSubmittedWork(uint64_t timeoutNanoseconds);
    uint32_t timingQueueIndex() const;
    void initializeGpuTiming(Device& graphDevice);
    TimerRef beginInterval(CommandBuffer& commands);
    void endInterval(CommandBuffer& commands, TimerRef timer);
    Result<> resolveGpuTimings();
    void beginGpuTiming(CommandBuffer& commands);
    void finishGpuTiming(CommandBuffer& commands, bool completed);
    Result<> prepareCommandPool(SubmissionSlot& slot, QueueType type, Queue& queue, CommandPool*& out);
    static std::string makeTemporalFieldMapKey(
        std::string_view nodeName,
        RenderGraphFieldVisibility visibility,
        std::string_view fieldName);
    static QueueAccessBits queueAccessBitForQueue(QueueType type);
    static QueueAccessBits resourceQueueAccessBits(const RenderGraphResource& resource);
    static bool isExclusiveQueueOwnership(const RenderGraphResource& resource);
    static uint64_t backingAllocationIdFor(const RenderGraphResource& resource);
    Result<> acquireVersionPoolBackings(uint64_t frameIndex, RenderFrameContext* frame);
    Result<> prepareTemporalResources(uint64_t frameIndex, RenderFrameContext* frame, std::string& log);
    Result<> collectTemporalPublications(
        CommandBuffer& commands,
        const RenderGraphExecutionContext& context,
        const CompiledNode& node,
        std::vector<PendingTemporalPublication>& out) const;
    static Result<> commitTemporalPublications(std::span<const PendingTemporalPublication> publications);
    RenderGraphResource* fieldResource(const CompiledNode& node, const RenderGraphField& field);
    static detail::GraphAccessResource accessInitialState(const RenderGraphResource& resource);
    uint32_t captureQueue(Queue* queue);
    void beginExecutionCapture(uint64_t frameIndex, bool external,
        std::span<Queue* const> queues = {}, std::span<const uint32_t> passQueues = {});
    void finishExecutionCapture(RenderGraphExecutionSnapshotStatus status, bool success,
        GPUCompletionPoint completion = {});
    Result<> buildAccessPlan(
        std::span<const uint32_t> queues,
        const FrameProviderPlan* providerPlan = nullptr,
        std::span<const uint32_t> providerQueues = {},
        std::span<Queue* const> nativeQueues = {});
    Result<> applyProviderProducerReadBarriers(CommandBuffer& commands, size_t producerIndex) const;
    Result<> applyProviderProducerPostBarriers(CommandBuffer& commands, size_t producerIndex) const;
    static Result<> applyAccessPlan(CommandBuffer& commands, const detail::GraphAccessPassPlan& pass,
        std::span<RenderGraphResource* const> resolved, std::span<const detail::GraphAccessBinding> bindings,
        std::span<Queue* const> queues = {}, Queue* activeQueue = nullptr);
    static Result<> applyAccessPlanPostBarriers(CommandBuffer& commands, const detail::GraphAccessPassPlan& pass,
        std::span<const detail::GraphAccessBinding> bindings, std::span<Queue* const> queues = {});
    Result<> transition(CommandBuffer& commands, RenderGraphResource& resource,
        ResourceState state, RenderGraphResourceAccess access);
    Result<> prepareNode(CommandBuffer& commandBuffer, CompiledNode& node, uint64_t frameIndex,
        RenderGraphProperties& executionProperties, std::unique_ptr<RenderGraphExecutionContext>& prepared,
        std::vector<RenderGraphWorkerInterval>* workerIntervals, CPUProfileRecorder* recordingProfile,
        std::vector<RenderGraphResource>* snapshots = nullptr);
    Result<> prepareRecording(
        NodeRecording& recording,
        CommandBuffer& commands,
        CompiledNode& node,
        uint64_t frameIndex,
        std::vector<RenderGraphWorkerInterval>* workerIntervals, CPUProfileRecorder* recordingProfile);
    Result<> recordNode(NodeRecording& recording, bool captureCPUIntervals);
    void mergeRecording(NodeRecording& recording);
    Result<> executeNode(CommandBuffer& commandBuffer, CompiledNode& node, uint64_t frameIndex,
        const RenderGraphExecutionContext::ParallelRecorder& parallel = {},
        std::vector<RenderGraphWorkerInterval>* workerIntervals = nullptr, CPUProfileRecorder* recordingProfile = nullptr,
        std::vector<PendingTemporalPublication>* outTemporalPublications = nullptr,
        MeshletStreamRuntime::RequestReadbackSubmission* submitReadback = nullptr);
};

} // namespace metallic::render
