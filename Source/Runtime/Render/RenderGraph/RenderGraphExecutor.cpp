#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/Profiling/CPUPhaseTrace.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/RenderGraph/RenderGraphInternal.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/RenderGraph/RenderGraphResourceAliasPlan.h"
#include "Runtime/Render/RenderGraph/RenderGraphRealtimeGI.h"
#include "Runtime/Render/RenderGraph/RenderGraphGPULabels.h"
#include "Runtime/Render/Streamer/StreamingUploads.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanStreamline.h"
#include "Runtime/Render/Profiling/NsightEvents.h"
#include "Runtime/Render/Profiling/TracyProfiler.h"
#include "Runtime/Render/Streamer/SceneResourceManager.h"
#include "Runtime/Render/RenderPass/RuntimeSceneBinding.h"
#include "Runtime/Render/Subsystem/BuiltinRenderSubsystems.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Task/TaskSystem.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <type_traits>

namespace metallic::render {

using namespace detail;

namespace {
std::atomic<uint64_t> nextDebugGraphId{1};
std::atomic<uint64_t> nextAccelerationStructureResourceId{1};
struct DebugExecutionScope {
    IRenderDebugObserver* observer = nullptr;
    bool success = false;
    ~DebugExecutionScope() { if (observer) { observer->endExecution(success); } }
};
}

namespace {

using RenderGraphLogClock = std::chrono::steady_clock;

double renderGraphElapsedMilliseconds(RenderGraphLogClock::time_point begin)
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

uint32_t previewReadbackTexelByteSize(Format format)
{
    switch (format) {
    case Format::R8Unorm:
    case Format::R8Snorm:
    case Format::R8Uint:
    case Format::R8Sint:
        return 1;
    case Format::RG8Unorm:
    case Format::RG8Snorm:
    case Format::RG8Uint:
    case Format::RG8Sint:
    case Format::BGRA4Unorm:
    case Format::R16Unorm:
    case Format::R16Snorm:
    case Format::R16Uint:
    case Format::R16Sint:
    case Format::R16Sfloat:
        return 2;
    case Format::BGRA8Unorm:
    case Format::BGRA8sRGB:
    case Format::RGBA8Unorm:
    case Format::RGBA8Snorm:
    case Format::RGBA8sRGB:
    case Format::RGBA8Uint:
    case Format::RGBA8Sint:
    case Format::RG16Unorm:
    case Format::RG16Snorm:
    case Format::RG16Uint:
    case Format::RG16Sint:
    case Format::RG16Sfloat:
    case Format::R32Uint:
    case Format::R32Sint:
    case Format::R32Sfloat:
    case Format::A2B10G10R10UnormPack32:
    case Format::A2R10G10B10UintPack32:
    case Format::B10G11R11UfloatPack32:
    case Format::E5B9G9R9UfloatPack32:
    case Format::D32Sfloat:
        return 4;
    case Format::RGBA16Sfloat:
        return 8;
    case Format::RGBA32Sfloat:
    case Format::RGBA32Uint:
        return 16;
    default:
        return 0;
    }
}

float halfToFloat(uint16_t value)
{
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16u;
    uint32_t exponent = (value >> 10u) & 0x1fu;
    uint32_t mantissa = value & 0x03ffu;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 113u;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1u;
                --exponent;
            }
            mantissa &= 0x03ffu;
            bits = sign | (exponent << 23u) | (mantissa << 13u);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13u);
    } else {
        bits = sign | ((exponent + 112u) << 23u) | (mantissa << 13u);
    }
    return std::bit_cast<float>(bits);
}

uint8_t floatToUnorm8(float value)
{
    if (!(value > 0.0f)) {
        return 0;
    }
    if (value >= 1.0f) {
        return 255;
    }
    return static_cast<uint8_t>(value * 255.0f + 0.5f);
}

bool convertPreviewReadback(
    Format format,
    const void* source,
    size_t pixelCount,
    std::vector<uint32_t>& destination)
{
    if (source == nullptr || destination.size() != pixelCount) {
        return false;
    }
    const uint32_t texelByteSize = previewReadbackTexelByteSize(format);
    if (texelByteSize > 0 && texelByteSize <= 4) {
        std::fill(destination.begin(), destination.end(), 0u);
        std::memcpy(destination.data(), source, pixelCount * texelByteSize);
        return true;
    }
    if (format == Format::RGBA32Uint) {
        const auto* sourceBytes = static_cast<const std::byte*>(source);
        auto* destinationBytes = reinterpret_cast<uint8_t*>(destination.data());
        for (size_t i = 0; i < pixelCount * 4; ++i) {
            uint32_t value;
            std::memcpy(&value, sourceBytes + i * sizeof(uint32_t), sizeof(value));
            destinationBytes[i] = uint8_t(std::min(value,255u));
        }
        return true; // Raw readback retains full integer IDs; preview is diagnostic only.
    }
    if (format == Format::RGBA32Sfloat) {
        const auto* sourceBytes = static_cast<const std::byte*>(source);
        auto* destinationBytes = reinterpret_cast<uint8_t*>(destination.data());
        for (size_t i = 0; i < pixelCount * 4; ++i) {
            float value;
            std::memcpy(&value, sourceBytes + i * sizeof(float), sizeof(float));
            destinationBytes[i] = floatToUnorm8(value);
        }
        return true;
    }
    if (format != Format::RGBA16Sfloat) {
        return false;
    }

    const auto* sourceBytes = static_cast<const uint8_t*>(source);
    auto* destinationBytes = reinterpret_cast<uint8_t*>(destination.data());
    for (size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex) {
        for (size_t component = 0; component < 4; ++component) {
            uint16_t half = 0;
            std::memcpy(
                &half,
                sourceBytes + (pixelIndex * 4u + component) * sizeof(uint16_t),
                sizeof(half));
            destinationBytes[pixelIndex * 4u + component] = floatToUnorm8(halfToFloat(half));
        }
    }
    return true;
}

} // namespace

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
            auto previousVersion = previous.version;
            previousVersion[4] = version[4]; // World transform revision.
            return source == previous.source && path == previous.path &&
                localView == previous.localView && version == previousVersion;
        }
    };

    static SceneBinding captureSceneBinding(const scene::Scene* source)
    {
        if (source == nullptr) { return {}; }
        return {source, {source->resourceIdentity(), source->sceneGraph().lifetimeRevision(),
            source->sceneGraph().structuralRevision(), source->contentRevision(),
            source->transformRevision(), source->visibilityRevision(), source->materialRevision()}, source->filename().generic_string()};
    }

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
    RealtimeGIProperties realtimeGIProperties;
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
    GraphResourceAliasPlan textureAliasPlan;
    std::vector<std::string> textureAliasNames;
    RenderGraphTextureMemoryStats textureMemory;
    GraphResourceAliasPlan bufferAliasPlan;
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
    GraphAccessPlan accessPlan;
    size_t accessPlanPassOffset = 0;
    std::vector<RenderGraphResource*> accessResources;
    std::vector<GraphAccessBinding> accessBindings;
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
    std::array<uint64_t, 5> recordedSceneStamp{};
    bool hasSubmittedWork = false;
    bool isCompiled = false;
    bool sceneBindingsReady = true;
    IRenderDebugObserver* debugObserver = nullptr;
    bool debugReadback = false;
    uint64_t debugGraphId = nextDebugGraphId++;
    uint64_t debugGeneration = 0;
    uint64_t debugExecutionIndex = 0;
    debug::DebugValue debugGraph;
    std::array<uint64_t, 2> debugSceneIdentity{};

    void publishDebugGraph(const RenderGraph& graph)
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
        debugGraph["subsystems"] = debug::DebugValue::array();
        for (const auto& id : subsystemHost->debugSubsystemIds(requiredSubsystemViews())) {
            debugGraph["subsystems"].push_back({{"name", "subsystem." + id}, {"subsystem", id},
                {"active", true}, {"checkpoints", {"AfterGraph"}}});
        }
        debugSceneIdentity = runtimeScene ? std::array<uint64_t, 2>{runtimeScene->resourceIdentity(), runtimeScene->contentRevision()} : std::array<uint64_t, 2>{};
        if (debugObserver) { debugObserver->compiled(debugGraph); }
    }

    void beginDebugExecution(uint64_t frameIndex, uint32_t slotIndex)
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

    void prepareViewCPU(uint64_t frameIndex)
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

    Result<> prepareView(CommandBuffer& commands, uint64_t frameIndex)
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

    Result<> prepareResourceRequests(uint64_t frameIndex, FrameProviderPlan& plan, std::string& log)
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

    StreamerSubsystem* streamerSubsystem() const
    {
        return subsystemHost != nullptr ? subsystemHost->get<StreamerSubsystem>() : nullptr;
    }

    std::vector<RenderSubsystemId> requiredSubsystemViews() const
    {
        std::vector<RenderSubsystemId> result;
        result.reserve(requiredSubsystemIds.size());
        for (const std::string& id : requiredSubsystemIds) {
            result.push_back(id);
        }
        return result;
    }

    RenderGraphResource* resource(std::string_view fullName)
    {
        auto iter = resources.find(std::string(fullName));
        return iter == resources.end() ? nullptr : &iter->second.resource;
    }

    const RenderGraphResource* resource(std::string_view fullName) const
    {
        auto iter = resources.find(std::string(fullName));
        return iter == resources.end() ? nullptr : &iter->second.resource;
    }

    const CompiledNode* compiledNode(std::string_view name) const
    {
        const auto iter = std::find_if(
            executionList.begin(),
            executionList.end(),
            [name](const CompiledNode& node) {
                return node.name == name;
            });
        return iter == executionList.end() ? nullptr : &(*iter);
    }

    const RenderGraphField* reflectedField(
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

    static bool usesBindlessResource(const CompiledNode& node)
    {
        return std::any_of(
            node.reflection.fields().begin(),
            node.reflection.fields().end(),
            [](const RenderGraphField& field) {
                return isBindlessField(field);
            });
    }

    bool canReuseCompiledPasses(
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

    void rebuildInputAliases(const RenderGraph& graph, const ActiveGraph& activeGraph)
    {
        inputAliases.clear();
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

    RenderGraphCompileContext contextForScene(
        const RenderGraphCompileContext& context, const SceneBinding& binding,
        const std::shared_ptr<PreparedSceneResources>& prepared = {}) const
    {
        auto result = context;
        result.preparedScene = prepared;
        if (binding.source != nullptr) { result.runtimeScene = binding.source; }
        if (binding.localView) { result.renderView = nullptr; }
        return result;
    }

    Result<> prepareNodeScene(CompiledNode& node, RenderGraphCompileContext& context, std::string& log)
    {
        node.sceneRequirements = node.pass->sceneResourcesRequired(context);
        node.sceneProperties = node.effectiveProperties;
        auto result = streamerSubsystem()->prepareScene(node.sceneRequirements, node.sceneProperties,
            context.runtimeScene, node.preparedScene, log, context.debugReadback);
        context.preparedScene = node.preparedScene;
        return result;
    }

    void applySceneProperties(CompiledNode& node, const SceneBinding& binding)
    {
        node.effectiveProperties = mergeRenderGraphProperties(node.staticProperties, node.runtimeProperties);
        if (binding.source != nullptr) {
            node.effectiveProperties["path"] = binding.path;
        }
        node.pass->setProperties(node.effectiveProperties);
    }

    Result<> resolveSceneBindings(std::vector<SceneBinding>& bindings, std::string& log)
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

    Result<> refreshFrameSceneBindings(HistoryResourceManager* history, std::string& log,
        CPUProfileScope* profile = nullptr)
    {
        std::vector<SceneBinding> bindings;
        Result<> result = resolveSceneBindings(bindings, log);
        if (!result) { return result; }
        const bool forceRefresh = !sceneBindingsReady;
        bool changed = forceRefresh;
        bool geometryMotion = !forceRefresh;
        for (size_t index = 0; index < executionList.size(); ++index) {
            const auto& previous = executionList[index].sceneBinding;
            if (bindings[index] == previous) { continue; }
            changed = true;
            geometryMotion &= bindings[index].matchesExceptTransform(previous);
        }
        if (!changed) { return {}; }
        // Prepare the entire scene dependency set before recording any pass. Old
        // GPU resources remain valid until their submitted work has completed.
        result = waitForSubmittedWork(UINT64_MAX);
        if (!result) { return result; }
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
            const bool keepCompiledPass = !forceRefresh && !node.sceneDependency.recompileOnTransform &&
                bindings[index].matchesExceptTransform(node.sceneBinding);
            if (keepCompiledPass) {
                if (node.preparedScene != nullptr) {
                    ScopedShaderDependencyCapture sceneCapture(node.sceneShaderDependencies.get());
                    result = streamerSubsystem()->prepareScene(node.sceneRequirements, node.effectiveProperties,
                        bindings[index].source, node.preparedScene, log, context.debugReadback);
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
        sceneBindingsReady = true;
        return {};
    }

    Result<> refreshReusablePasses(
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

    BindlessResourcePlan collectBindlessResourcePlan() const
    {
        BindlessResourcePlan plan;
        for (const CompiledNode& node : executionList) {
            for (const RenderGraphField& field : node.reflection.fields()) {
                if (field.isTemporal() || !isBindlessField(field)) {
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

    Result<> resolveTextureOutputExtents(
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

    Result<> resolveNodeExecutionExtents(std::string& log)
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
    Result<> allocateGraphAliasedResources(Device& graphDevice, const RenderGraph& graph,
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
            for (size_t passIndex = 0; passIndex < executionList.size(); ++passIndex) {
                const auto& node = executionList[passIndex];
                for (const auto& field : node.reflection.fields()) {
                    const auto found = identities.find(fieldResource(node, field));
                    if (found != identities.end()) { candidates[found->second].uses.push_back(passIndex); }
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

    Result<> allocateGraphResources(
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

        for (const CompiledNode& node : executionList) {
            for (const RenderGraphField& field : node.reflection.fields()) {
                if (field.isTemporal() || field.visibility != RenderGraphFieldVisibility::Output) {
                    continue;
                }

                const std::string fullName = makeRenderGraphFieldName(node.name, field.name);
                ResourceSlot slot;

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
                    if (field.presentationOutput || isOutputMarked(graph, fullName) ||
                        options.enablePreviewOutputAccess) {
                        usage = addTextureUsage(usage, TextureUsageBits::TransferSource);
                        usage = addTextureUsage(usage, TextureUsageBits::Sampled);
                    }
                    if (debugReadback) { usage = addTextureUsage(usage, TextureUsageBits::TransferSource); }
                    for (const RenderGraphEdge& edge : graph.edges()) {
                        if (edge.srcPass != node.name ||
                            edge.srcField != field.name ||
                            !activeGraph.activePasses.contains(edge.dstPass)) {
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

                    TextureDesc desc{
                        .type = field.textureType,
                        .usage = usage,
                        .format = resolveFormat(field.format, defaultFormat),
                        .width = resolvedExtent->second.width,
                        .height = resolvedExtent->second.height,
                        .depth = field.depth,
                        .mipCount = 1,
                        .layerCount = field.layerCount,
                        .memoryLocation = MemoryLocation::Device,
                        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
                    };

                    // Resolve every descriptor before allocating, so different
                    // VkImages can be placed into a proven disjoint alias slot.
                    slot.transientCandidate = field.lifetime == RenderGraphResourceLifetime::Transient &&
                        field.initialization != RenderGraphInitialization::Unknown && fieldAccessWrites(field);
                    slot.pinned = field.presentationOutput || isOutputMarked(graph, fullName) ||
                        std::find(options.extraOutputs.begin(), options.extraOutputs.end(), fullName) != options.extraOutputs.end();
                    slot.versionPoolLogicalId = makeLogicalResourceId("render.graph", fullName).value;
                    slot.versionPoolEligible = !debugReadback &&
                        !node.preparedScene && node.sceneDependency.source == RenderGraphSceneSource::None &&
                        field.initialization != RenderGraphInitialization::Unknown && fieldAccessWrites(field) &&
                        !bindlessPlan.sampledImageResourceSet.contains(fullName);
                    slot.resource = RenderGraphResource{
                        .type = RenderGraphResourceType::Texture2D,
                        .texture = slot.texture.get(),
                        .view = slot.textureView.get(),
                        .desc = desc,
                        .colorEncoding = field.colorEncoding,
                        .state = ResourceState::Undefined,
                    };
                } else if (field.resourceType == RenderGraphResourceType::AccelerationStructure) {
                    slot.resource = RenderGraphResource{
                        .type = RenderGraphResourceType::AccelerationStructure,
                        .logicalResourceId = (uint64_t{1} << 63) | nextAccelerationStructureResourceId.fetch_add(1),
                    };
                } else {
                    if (!field.debugLayout.empty()) {
                        static const auto layouts = renderDebugLayouts();
                        const auto layout = layouts.find(field.debugLayout);
                        if (layout == layouts.end() || !layout->second.stride ||
                            layout->second.stride != field.structureStride || field.size % layout->second.stride != 0) {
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
                        if (edge.srcPass != node.name ||
                            edge.srcField != field.name ||
                            !activeGraph.activePasses.contains(edge.dstPass)) {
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

                    const bool markedBufferOutput = isOutputMarked(graph, fullName);
                    if (debugReadback) { usage = addBufferUsage(usage, BufferUsageBits::TransferSource); }
                    if (markedBufferOutput || options.enablePreviewOutputAccess) {
                        usage = addBufferUsage(usage, BufferUsageBits::TransferSource);
                    }
                    BufferDesc desc{
                        .size = field.size,
                        .structureStride = field.structureStride,
                        .usage = usage,
                        .memoryLocation = markedBufferOutput
                            ? MemoryLocation::HostReadback
                            : field.memoryLocation,
                        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
                    };

                    // Defer allocation until all descriptors and input aliases
                    // are resolved, exactly as for graph-owned textures.
                    slot.transientCandidate = field.lifetime == RenderGraphResourceLifetime::Transient &&
                        field.initialization != RenderGraphInitialization::Unknown && fieldAccessWrites(field);
                    slot.pinned = field.presentationOutput || isOutputMarked(graph, fullName) ||
                        std::find(options.extraOutputs.begin(), options.extraOutputs.end(), fullName) != options.extraOutputs.end();
                    slot.versionPoolLogicalId = makeLogicalResourceId("render.graph", fullName).value;
                    slot.versionPoolEligible = !debugReadback &&
                        desc.memoryLocation == MemoryLocation::Device &&
                        !node.preparedScene && node.sceneDependency.source == RenderGraphSceneSource::None &&
                        field.initialization != RenderGraphInitialization::Unknown && fieldAccessWrites(field) &&
                        !bindlessPlan.bufferResourceSet.contains(fullName);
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
            graphDevice, graph, options, bindlessPlan, log);
        if (!allocationResult) { return allocationResult; }
        allocationResult = allocateGraphAliasedResources<RenderGraphResourceType::Buffer>(
            graphDevice, graph, options, bindlessPlan, log);
        if (!allocationResult) { return allocationResult; }
        Result<> extentResult = resolveNodeExecutionExtents(log);
        if (!extentResult) {
            return extentResult;
        }

        if (!bindlessPlan.sampledImageResources.empty() || !bindlessPlan.bufferResources.empty()) {
            auto registry = ResourceRegistry::forDevice(graphDevice);
            if (!registry) { return makeError(registry.error()); }
            resourceRegistry = *registry;

            for (const std::string& fullName : bindlessPlan.sampledImageResources) {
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

            for (const std::string& fullName : bindlessPlan.bufferResources) {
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

    Result<> rebuildGraphResources(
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

    static size_t queueContextIndex(QueueType type)
    {
        switch (type) {
        case QueueType::Graphics:
            return 0;
        case QueueType::Compute:
            return 1;
        case QueueType::Copy:
            return 2;
        }

        return 0;
    }

    Result<> waitForSubmittedWork(uint64_t timeoutNanoseconds)
    {
        if (hasResourceAliases() && std::any_of(externalCompletions.begin(),
                externalCompletions.end(), [](const auto& point) { return point.isCancelled(); })) {
            isCompiled = false;
        }
        profiling::CPUPhase phase("drain.externalWait");
        const auto begin = std::chrono::steady_clock::now();
        auto remaining = [&]() {
            if (timeoutNanoseconds == UINT64_MAX) { return UINT64_MAX; }
            const auto elapsed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - begin).count());
            return timeoutNanoseconds - std::min(timeoutNanoseconds, elapsed);
        };
        for (const GPUCompletionPoint& completion : externalCompletions) {
            Result<> result = completion.wait(remaining());
            if (!result) { return result; }
        }
        externalCompletions.clear();
        phase.next("drain.slotWait");
        for (const auto& slot : submissionSlots) {
            Result<> result = slot->frame.wait(remaining());
            if (!result) { return result; }
        }
        // Descriptor heap reserved ranges remain associated with executable
        // command buffers even after GPU completion. Drop completed recordings
        // before recompile/scene refresh can recycle their heap addresses.
        phase.next("drain.releaseCommands");
        for (const auto& slot : submissionSlots) {
            slot->commandBuffers.clear();
            for (auto& contexts : slot->recordingContexts) {
                for (auto& context : contexts) {
                    auto result = context->reset();
                    if (!result) { return result; }
                }
            }
        }
        hasSubmittedWork = false;
        // Also flush the last frames at shutdown/recompile; no additional wait
        // is introduced beyond the caller's existing completion wait above.
        phase.next("drain.resolveTimings");
        (void)resolveGpuTimings();
        // Completion alone does not release retained scene/stream owners. A
        // graph switch must retire them before allocating the replacement graph,
        // rather than waiting for begin() on a slot the new graph may never reach.
        phase.next("drain.releaseResources");
        for (const auto& slot : submissionSlots) {
            Result<> result = slot->frame.reset();
            if (!result) { return result; }
        }
        // Host completion proves GPU work retired, NOT that prior writes are
        // visible to other queues. Prune active entries while preserving
        // cross-queue writer/layout visibility and #60 queue ownership frontiers.
        crossFrameTracker.pruneCompleted();
        versionPoolDeferredReleases.collect();
        return {};
    }

    uint32_t timingQueueIndex() const
    {
        const auto type = recordingQueue ? recordingQueue->type() : QueueType::Graphics;
        return type == QueueType::Compute ? 1u : type == QueueType::Copy ? 2u : 0u;
    }

    void initializeGpuTiming(Device& graphDevice)
    {
        profilingGeneration = nextProfilingGeneration.fetch_add(1, std::memory_order_relaxed);
        gpuTimingSlots = {};
        completedGpuExecutionStats.clear();
        activeGpuTimingSlot = nullptr;
        nextGpuTimingSlot = 0;
        activeGpuTimingValid = false;
        if (executionList.empty() || !graphDevice.capabilities().timestampQueries) { return; }
        // Bounded dynamic scope space per queue, in addition to every pass and frame.
        const auto parallelNodes = std::count_if(executionList.begin(), executionList.end(), [](const auto& node) {
            return node.pass->cpuRecordingPolicy() == CPURecordingPolicy::ParallelJoined;
        });
        // Parallel nodes own a bounded range for their 256 nested scopes. Only
        // actual intervals are resolved; unused reserved queries stay unwritten.
        const uint64_t perSlot = (executionList.size() + 1ull) * 2ull + 512ull * (parallelNodes + 1);
        if (perSlot * kGPUTimingSlotCount > UINT32_MAX) { return; }
        constexpr std::array types{QueueType::Graphics, QueueType::Compute, QueueType::Copy};
        // A pool belongs to one completion generation. Separate native pools
        // keep host reset independent of commands using another frame's slots.
        for (auto& slot : gpuTimingSlots) {
            slot.queryCount = uint32_t(perSlot);
            for (uint32_t i = 0; i < types.size(); ++i) {
                auto* queue = graphDevice.getQueue(types[i]);
                if (!queue || queue->timestampValidBits() == 0) { continue; }
                const auto result = graphDevice.createTimestampQueryPool(*queue,
                    {.queryCount = uint32_t(perSlot)}).transform([&](auto rhiValue) { slot.queryPools[i] = std::move(rhiValue); });
                if (!result) { slot.queryPools[i].reset(); }
            }
        }
    }

    TimerRef beginInterval(CommandBuffer& commands)
    {
        if (!activeGpuTimingSlot || !activeGpuTimingValid) { return {}; }
        auto& slot = *activeGpuTimingSlot;
        const uint32_t queue = timingQueueIndex();
        auto* pool = slot.queryPools[queue].get();
        if (!pool) { return {}; }
        auto& used = slot.used[queue];
        if (used + 2 > slot.queryCount) { lastExecutionStats.profilingOverflow = true; return {}; }
        TimerRef timer{queue, used};
        used += 2;
        if (!commands.writeTimestamp(*pool, slot.firstQuery + timer.begin, PipelineStageBits::BottomOfPipe)) {
            activeGpuTimingValid = false; return {};
        }
        return timer;
    }

    void endInterval(CommandBuffer& commands, TimerRef timer)
    {
        if (!activeGpuTimingSlot || !activeGpuTimingValid || timer.queue == UINT32_MAX) { return; }
        if (!commands.writeTimestamp(*activeGpuTimingSlot->queryPools[timer.queue],
            activeGpuTimingSlot->firstQuery + timer.begin + 1, PipelineStageBits::BottomOfPipe)) {
            activeGpuTimingValid = false;
        }
    }

    Result<> resolveGpuTimings()
    {
        std::array<GPUTimingSlot*, kGPUTimingSlotCount> ordered;
        for (size_t i = 0; i < ordered.size(); ++i) { ordered[i] = &gpuTimingSlots[i]; }
        std::sort(ordered.begin(), ordered.end(), [](const auto* a, const auto* b) { return a->stats.executionId < b->stats.executionId; });
        for (auto* entry : ordered) {
            auto& slot = *entry;
            if (!slot.pending) { continue; }
            if (slot.completion.isCancelled()) {
                slot.pending = false; slot.stats = {}; slot.profile = {}; continue;
            }
            if (!slot.completion.valid() || !slot.completion.isComplete()) { break; }
            std::array<std::vector<TimestampQueryResult>, 3> values;
            bool ready = true;
            for (uint32_t q = 0; q < values.size(); ++q) {
                if (!slot.used[q]) { continue; }
                values[q].resize(slot.used[q]);
                const auto result = slot.queryPools[q]->readResults(slot.firstQuery, {values[q].data(), slot.used[q]});
                if (!result) { return result; }
            }
            const auto intervalReady = [&](TimerRef timer) {
                return timer.queue == UINT32_MAX ||
                    (values[timer.queue][timer.begin].available && values[timer.queue][timer.begin + 1].available);
            };
            ready &= intervalReady(slot.frameTimer);
            for (auto timer : slot.nodeTimers) { ready &= intervalReady(timer); }
            for (const auto& sections : slot.sectionTimers) {
                for (auto timer : sections) { ready &= intervalReady(timer); }
            }
            if (!ready) { break; }
            slot.stats.gpuTimingIntervalsUsed = {};
            const auto resolve = [&](TimerRef timer, double& ms, bool& available) {
                if (timer.queue == UINT32_MAX) { return; }
                const auto& data = values[timer.queue];
                ms = slot.queryPools[timer.queue]->durationMilliseconds(data[timer.begin].value, data[timer.begin + 1].value);
                available = true;
                if (timer.queue < slot.stats.gpuTimingIntervalsUsed.size()) {
                    ++slot.stats.gpuTimingIntervalsUsed[timer.queue];
                }
            };
            resolve(slot.frameTimer, slot.stats.gpuMilliseconds, slot.stats.gpuTimingAvailable);
            for (size_t n = 0; n < slot.stats.nodes.size(); ++n) {
                auto& node = slot.stats.nodes[n];
                resolve(slot.nodeTimers[n], node.gpuMilliseconds, node.gpuTimingAvailable);
                for (size_t i = 0; i < node.sections.size(); ++i) {
                    resolve(slot.sectionTimers[n][i], node.sections[i].gpuMilliseconds, node.sections[i].gpuTimingAvailable);
                }
            }
            // Preserve the existing Tracy graphics envelope; never mix queue clocks
            // or misrepresent concurrent compute intervals as serialized graphics zones.
            if (slot.frameTimer.queue == 0 && std::all_of(slot.nodeTimers.begin(), slot.nodeTimers.end(),
                [](auto timer) { return timer.queue == 0; })) {
                std::vector<TimestampQueryResult> tracy{values[0][slot.frameTimer.begin], values[0][slot.frameTimer.begin + 1]};
                for (auto timer : slot.nodeTimers) {
                    tracy.push_back(values[0][timer.begin]); tracy.push_back(values[0][timer.begin + 1]);
                }
                tracyGpuProfiler.publish(slot.profile, tracy, device->capabilities().timestampPeriodNanoseconds);
            }
            if (auto* trace = profiling::CPUPhaseTrace::active;
                trace && trace->gpuSpans.size() < profiling::CPUPhaseTrace::kMaxFrames && slot.frameTimer.queue == 0) {
                GPUClockCalibration calibration;
                const auto before = profiling::CPUPhaseTrace::Clock::now();
                const auto* queue = device->getQueue(QueueType::Graphics);
                const auto calibrated = queue ? queue->calibrateTimestamps().transform([&](auto rhiValue) { calibration = std::move(rhiValue); }) : makeError(Error::Unsupported);
                const auto after = profiling::CPUPhaseTrace::Clock::now();
                if (calibrated) {
                    trace->gpuSpans.push_back({slot.stats.executionId, values[0][slot.frameTimer.begin].value, values[0][slot.frameTimer.begin + 1].value,
                        calibration.gpuTimestamp, device->capabilities().timestampPeriodNanoseconds,
                        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(before + (after - before) / 2 - trace->origin).count()),
                        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(after - before).count()), calibration.maxDeviationNanoseconds});
                }
            }
            slot.profile = {};
            completedGpuExecutionStats.push_back(std::move(slot.stats));
            slot.stats = {}; slot.pending = false;
        }
        return {};
    }

    void beginGpuTiming(CommandBuffer& commands)
    {
        activeGpuTimingSlot = nullptr; activeGpuTimingValid = false;
        // Raw external recording exposes no GPU completion. Queue acceptance
        // and query availability cannot distinguish an unexecuted reset from
        // a previous query generation, so retain CPU scopes without timestamps.
        if (!metallic::render::RenderFrameContext::from(commands) ||
            !metallic::render::RenderFrameContext::from(commands)->completion().valid()) { return; }
        const auto resolved = resolveGpuTimings();
        if (!resolved) { return; }
        bool hasGraphicsPool = false;
        for (uint32_t offset = 0; offset < kGPUTimingSlotCount; ++offset) {
            const uint32_t index = (nextGpuTimingSlot + offset) % kGPUTimingSlotCount;
            auto& slot = gpuTimingSlots[index];
            hasGraphicsPool |= slot.queryPools[0] != nullptr;
            // Invalid samples can still belong to accepted GPU work. Pending
            // only describes result collection, never permission to reset.
            if (slot.pending || !slot.completion.isComplete() || !slot.queryPools[0]) { continue; }
            slot.stats = {}; slot.profile = {}; slot.used = {};
            slot.nodeTimers.clear(); slot.sectionTimers.clear();
            activeGpuTimingSlot = &slot; activeGpuTimingValid = true;
            slot.completion = metallic::render::RenderFrameContext::from(commands)->completion();
            // Reuse only after the previous completion generation has retired.
            // Host reset allows transfer timestamps without a graphics dependency.
            for (const auto& pool : slot.queryPools) {
                if (pool && !pool->reset(slot.firstQuery, slot.queryCount)) {
                    activeGpuTimingValid = false;
                }
            }
            slot.frameTimer = beginInterval(commands);
            if (auto* queue = device->getQueue(QueueType::Graphics)) { tracyGpuProfiler.beginFrame(*queue, slot.profile); }
            nextGpuTimingSlot = (index + 1) % kGPUTimingSlotCount;
            return;
        }
        if (hasGraphicsPool) {
            lastExecutionStats.profilingOverflow = true;
            spdlog::warn(
                "[RenderGraph] All {} GPU timing slots are busy; omitting GPU timestamps for execution {}",
                kGPUTimingSlotCount,
                lastExecutionStats.executionId);
        }
    }

    void finishGpuTiming(CommandBuffer& commands, bool completed)
    {
        if (!activeGpuTimingSlot) { return; }
        endInterval(commands, activeGpuTimingSlot->frameTimer);
        tracyGpuProfiler.endFrame(activeGpuTimingSlot->profile);
        if (completed && activeGpuTimingValid) {
            activeGpuTimingSlot->stats = lastExecutionStats;
            activeGpuTimingSlot->pending = true;
        } else {
            activeGpuTimingSlot->stats = {}; activeGpuTimingSlot->profile = {}; activeGpuTimingSlot->pending = false;
        }
        activeGpuTimingSlot = nullptr; activeGpuTimingValid = false;
    }

    Result<> prepareCommandPool(SubmissionSlot& slot, QueueType type, Queue& queue, CommandPool*& out)
    {
        QueueCommandContext& context = slot.queues[queueContextIndex(type)];
        if (context.queue != &queue || context.commandPool == nullptr) {
            context.commandPool.reset();
            Result<> result = device->createCommandPool(queue).transform([&](auto rhiValue) { context.commandPool = std::move(rhiValue); });
            if (!result) { return result; }
            context.queue = &queue;
        }
        out = context.commandPool.get();
        return out != nullptr ? Result<>{} : makeError(Error::Failure);
    }

    static std::string makeTemporalFieldMapKey(
        std::string_view nodeName,
        RenderGraphFieldVisibility visibility,
        std::string_view fieldName)
    {
        std::string key;
        key.reserve(nodeName.size() + fieldName.size() + 6);
        key.append(nodeName);
        key.append(visibility == RenderGraphFieldVisibility::Input ? ".in." : ".out.");
        key.append(fieldName);
        return key;
    }

    static QueueAccessBits queueAccessBitForQueue(QueueType type)
    {
        switch (type) {
        case QueueType::Graphics: return QueueAccessBits::Graphics;
        case QueueType::Compute: return QueueAccessBits::Compute;
        case QueueType::Copy: return QueueAccessBits::Copy;
        }
        return QueueAccessBits::None;
    }

    static QueueAccessBits resourceQueueAccessBits(const RenderGraphResource& resource)
    {
        if (resource.type == RenderGraphResourceType::Texture2D && resource.texture != nullptr) {
            return resource.texture->desc().queueAccess;
        }
        if (resource.type == RenderGraphResourceType::Buffer && resource.buffer != nullptr) {
            return resource.buffer->desc().queueAccess;
        }
        return QueueAccessBits::None;
    }

    static bool isExclusiveQueueOwnership(const RenderGraphResource& resource)
    {
        const QueueAccessBits access = resourceQueueAccessBits(resource);
        const uint32_t bits =
            (hasFlag(access, QueueAccessBits::Graphics) ? 1u : 0u) +
            (hasFlag(access, QueueAccessBits::Compute) ? 1u : 0u) +
            (hasFlag(access, QueueAccessBits::Copy) ? 1u : 0u);
        return bits <= 1u;
    }

    static uint64_t backingAllocationIdFor(const RenderGraphResource& resource)
    {
        if (resource.type == RenderGraphResourceType::Texture2D && resource.texture != nullptr) {
            const auto mem = resource.texture->memoryInfo();
            return mem.backingAllocationId != 0 ? mem.backingAllocationId : mem.allocationId;
        }
        if (resource.type == RenderGraphResourceType::Buffer && resource.buffer != nullptr) {
            const auto mem = resource.buffer->memoryInfo();
            return mem.backingAllocationId != 0 ? mem.backingAllocationId : mem.allocationId;
        }
        if (resource.type == RenderGraphResourceType::AccelerationStructure) {
            return resource.logicalResourceId;
        }
        return 0;
    }

    Result<> acquireVersionPoolBackings(uint64_t frameIndex, RenderFrameContext* frame)
    {
        crossFrameTracker.pruneCompleted();
        versionPoolDeferredReleases.collect();
        for (auto& [name, slot] : resources) {
            (void)name;
            if (!slot.versionPoolEligible || slot.aliasTransient) { continue; }
            if (slot.resource.type == RenderGraphResourceType::Texture2D) {
                const TextureViewDesc viewDesc{
                    .format = slot.resource.desc.format,
                    .range = {.baseMip = 0, .mipCount = slot.resource.desc.mipCount,
                        .baseLayer = 0, .layerCount = slot.resource.desc.layerCount},
                };
                auto acquired = versionPool.acquireTexture(
                    *device, slot.versionPoolLogicalId, slot.resource.desc, viewDesc,
                    frameIndex, crossFrameTracker, versionPoolDeferredReleases);
                if (!acquired) { return makeError(acquired.error()); }
                slot.poolOwner = acquired->owner;
                slot.allocationGeneration = acquired->allocationGeneration;
                slot.physicalVersionCount = acquired->physicalVersionCount;
                slot.extraPhysicalVersion = acquired->extraVersion;
                slot.resource.texture = acquired->texture;
                slot.resource.view = acquired->view;
                slot.resource.state = acquired->state;
                if (frame != nullptr && acquired->owner) { frame->retain(acquired->owner); }
            } else if (slot.resource.type == RenderGraphResourceType::Buffer) {
                auto acquired = versionPool.acquireBuffer(
                    *device, slot.versionPoolLogicalId, slot.resource.bufferDesc, nullptr,
                    frameIndex, crossFrameTracker, versionPoolDeferredReleases);
                if (!acquired) { return makeError(acquired.error()); }
                slot.poolOwner = acquired->owner;
                slot.allocationGeneration = acquired->allocationGeneration;
                slot.physicalVersionCount = acquired->physicalVersionCount;
                slot.extraPhysicalVersion = acquired->extraVersion;
                slot.resource.buffer = acquired->buffer;
                slot.resource.bufferView = acquired->view;
                slot.resource.state = acquired->state;
                if (frame != nullptr && acquired->owner) { frame->retain(acquired->owner); }
            }
        }
        const auto poolStats = versionPool.stats();
        const uint64_t currentVram = textureMemory.backingBytes + bufferMemory.backingBytes + poolStats.extraVersionBytes;
        peakManagedVramBytes = std::max(peakManagedVramBytes, std::max(currentVram, poolStats.peakManagedBytes));
        return {};
    }

    Result<> prepareTemporalResources(uint64_t frameIndex, RenderFrameContext* frame, std::string& log)
    {
        (void)frameIndex;
        frameTemporalEntries.clear();
        frameTemporalFieldMap.clear();
        frameTemporalByResource.clear();

        struct AggregatedTemporalKey {
            HistoryResourceManager* manager = nullptr;
            std::string historyKey;
            bool operator==(const AggregatedTemporalKey& other) const = default;
        };
        struct AggregatedTemporalKeyHash {
            size_t operator()(const AggregatedTemporalKey& key) const noexcept
            {
                const size_t h1 = std::hash<const void*>{}(key.manager);
                const size_t h2 = std::hash<std::string>{}(key.historyKey);
                return h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2));
            }
        };
        struct AggregatedTemporalDesc {
            RenderGraphResourceType resourceType = RenderGraphResourceType::Texture2D;
            std::string firstFieldName;
            TextureDesc texDesc{};
            BufferDesc bufDesc{};
        };
        struct ActiveTemporalField {
            const CompiledNode* node = nullptr;
            const RenderGraphField* field = nullptr;
            HistoryResourceManager* manager = nullptr;
            std::string historyKey;
            std::string fieldMapKey;
        };

        std::unordered_map<AggregatedTemporalKey, AggregatedTemporalDesc, AggregatedTemporalKeyHash> aggregated;
        std::vector<AggregatedTemporalKey> aggregatedOrder;
        std::vector<ActiveTemporalField> activeFields;

        // Pass 1: evaluate allocation predicates, validate frame offsets against
        // actual ring capacity, merge read/write usages per logical key, and reject
        // incompatible descriptors before calling ensureTexture/ensureBuffer once.
        for (const CompiledNode& node : executionList) {
            for (const RenderGraphField& field : node.reflection.fields()) {
                if (!field.isTemporal()) { continue; }
                HistoryResourceManager* manager = field.temporal.graphOwnedHistory
                    ? &graphHistoryResources
                    : historyResources;
                const std::string historyKey = field.temporal.perPassScope
                    ? makeRenderGraphFieldName(node.name, field.temporal.key)
                    : field.temporal.key;
                const std::string fieldFullName = makeRenderGraphFieldName(node.name, field.name);

                if (!node.pass->shouldAllocateTemporalField(node.effectiveProperties, field.name)) {
                    if (!field.optional) {
                        log = "Non-optional temporal field '" + fieldFullName +
                            "' refused allocation via shouldAllocateTemporalField()";
                        return makeError(Error::InvalidArgument);
                    }
                    if (manager != nullptr && manager->hasRecord(historyKey)) {
                        manager->invalidate(historyKey);
                    }
                    continue;
                }

                if (manager == nullptr) {
                    if (!field.optional) {
                        log = "Temporal field '" + fieldFullName + "' requires a HistoryResourceManager";
                        return makeError(Error::InvalidArgument);
                    }
                    continue;
                }

                if (field.temporal.access == RenderGraphTemporalAccess::WriteCurrent &&
                    field.temporal.frameOffset != 0) {
                    log = "Temporal write field '" + fieldFullName + "' must use frameOffset 0";
                    return makeError(Error::InvalidArgument);
                }
                if (field.temporal.access == RenderGraphTemporalAccess::ReadPrevious &&
                    field.temporal.frameOffset >= 0) {
                    log = "Temporal read field '" + fieldFullName + "' must use a negative frameOffset";
                    return makeError(Error::InvalidArgument);
                }
                if (!manager->isValidFrameOffset(field.temporal.frameOffset)) {
                    log = "Temporal field '" + fieldFullName + "' frameOffset " +
                        std::to_string(field.temporal.frameOffset) + " is out of range for " +
                        std::to_string(manager->slotCount()) + " history slots";
                    return makeError(Error::InvalidArgument);
                }

                AggregatedTemporalKey key{.manager = manager, .historyKey = historyKey};
                if (field.resourceType == RenderGraphResourceType::Texture2D) {
                    TextureUsageBits usage = textureUsageForField(field);
                    if (usage == TextureUsageBits::None) {
                        usage = TextureUsageBits::Sampled;
                    }
                    usage = addTextureUsage(usage, TextureUsageBits::TransferSource);
                    const Format format = resolveFormat(field.format, defaultFormat);
                    const TextureDesc texDesc{
                        .type = field.textureType,
                        .usage = usage,
                        .format = format,
                        .width = field.width != 0 ? field.width : node.executionWidth,
                        .height = field.height != 0 ? field.height : node.executionHeight,
                        .depth = field.depth,
                        .mipCount = 1,
                        .layerCount = field.layerCount,
                        .memoryLocation = MemoryLocation::Device,
                        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
                    };
                    auto [iter, inserted] = aggregated.try_emplace(key);
                    if (inserted) {
                        iter->second = AggregatedTemporalDesc{
                            .resourceType = RenderGraphResourceType::Texture2D,
                            .firstFieldName = fieldFullName,
                            .texDesc = texDesc,
                        };
                        aggregatedOrder.push_back(key);
                    } else {
                        auto& existing = iter->second;
                        if (existing.resourceType != RenderGraphResourceType::Texture2D ||
                            existing.texDesc.type != texDesc.type ||
                            existing.texDesc.format != texDesc.format ||
                            existing.texDesc.width != texDesc.width ||
                            existing.texDesc.height != texDesc.height ||
                            existing.texDesc.depth != texDesc.depth ||
                            existing.texDesc.layerCount != texDesc.layerCount) {
                            log = "Temporal key '" + historyKey + "' has incompatible texture descriptors between '" +
                                existing.firstFieldName + "' and '" + fieldFullName + "'";
                            return makeError(Error::InvalidArgument);
                        }
                        existing.texDesc.usage = addTextureUsage(existing.texDesc.usage, texDesc.usage);
                    }
                } else if (field.resourceType == RenderGraphResourceType::Buffer) {
                    BufferUsageBits usage = bufferUsageForField(field);
                    if (usage == BufferUsageBits::None) {
                        usage = BufferUsageBits::Storage;
                    }
                    usage = addBufferUsage(usage, BufferUsageBits::TransferSource);
                    usage = addBufferUsage(usage, BufferUsageBits::TransferDestination);
                    const BufferDesc bufDesc{
                        .size = field.size,
                        .structureStride = field.structureStride,
                        .usage = usage,
                        .memoryLocation = field.memoryLocation,
                        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
                    };
                    auto [iter, inserted] = aggregated.try_emplace(key);
                    if (inserted) {
                        iter->second = AggregatedTemporalDesc{
                            .resourceType = RenderGraphResourceType::Buffer,
                            .firstFieldName = fieldFullName,
                            .bufDesc = bufDesc,
                        };
                        aggregatedOrder.push_back(key);
                    } else {
                        auto& existing = iter->second;
                        if (existing.resourceType != RenderGraphResourceType::Buffer ||
                            existing.bufDesc.size != bufDesc.size ||
                            existing.bufDesc.structureStride != bufDesc.structureStride ||
                            existing.bufDesc.memoryLocation != bufDesc.memoryLocation) {
                            log = "Temporal key '" + historyKey + "' has incompatible buffer descriptors between '" +
                                existing.firstFieldName + "' and '" + fieldFullName + "'";
                            return makeError(Error::InvalidArgument);
                        }
                        existing.bufDesc.usage = addBufferUsage(existing.bufDesc.usage, bufDesc.usage);
                    }
                } else {
                    log = "Unsupported temporal resource type on '" + fieldFullName + "'";
                    return makeError(Error::InvalidArgument);
                }

                activeFields.push_back(ActiveTemporalField{
                    .node = &node,
                    .field = &field,
                    .manager = manager,
                    .historyKey = historyKey,
                    .fieldMapKey = makeTemporalFieldMapKey(node.name, field.visibility, field.name),
                });
            }
        }

        // Ensure physical ring allocations exactly once per unique (manager, historyKey).
        for (const auto& key : aggregatedOrder) {
            const auto& desc = aggregated.at(key);
            if (desc.resourceType == RenderGraphResourceType::Texture2D) {
                Result<> ensured = key.manager->ensureTexture(
                    key.historyKey, desc.texDesc, TextureViewDesc{.format = desc.texDesc.format});
                if (!ensured) {
                    log = "Failed to ensure temporal texture '" + key.historyKey + "'";
                    return ensured;
                }
            } else if (desc.resourceType == RenderGraphResourceType::Buffer) {
                Result<> ensured = key.manager->ensureBuffer(key.historyKey, desc.bufDesc);
                if (!ensured) {
                    log = "Failed to ensure temporal buffer '" + key.historyKey + "'";
                    return ensured;
                }
            }
        }

        // Pass 2: resolve slot references and write-origin version IDs.
        std::unordered_map<std::string, TemporalResourceEntry*> dedupSlots;
        for (const auto& active : activeFields) {
            const RenderGraphField& field = *active.field;
            HistoryResourceManager* manager = active.manager;
            const std::string& historyKey = active.historyKey;
            const auto slotIndex = manager->slotIndexForOffset(field.temporal.frameOffset);
            if (!slotIndex) { return makeError(Error::InvalidArgument); }

            if (field.resourceType == RenderGraphResourceType::Texture2D) {
                const HistoryTextureRef ref = manager->textureAtOffset(historyKey, field.temporal.frameOffset);
                if (ref.texture == nullptr || ref.view == nullptr) { return makeError(Error::InvalidArgument); }
                if (frame != nullptr && ref.owner) { frame->retain(ref.owner); }
                const std::string dedupKey = std::to_string(reinterpret_cast<uintptr_t>(manager)) + ":" +
                    historyKey + ":" + std::to_string(ref.backingAllocationId);
                TemporalResourceEntry* entry = nullptr;
                if (auto found = dedupSlots.find(dedupKey); found != dedupSlots.end()) {
                    entry = found->second;
                } else {
                    const LogicalResourceId logicalId = makeLogicalResourceId("render.temporal", historyKey);
                    const uint64_t versionNum = field.temporal.access == RenderGraphTemporalAccess::ReadPrevious
                        ? (ref.valid ? ref.version : 0ull)
                        : ((ref.valid && ref.version != 0) ? ref.version : manager->peekNextVersion(historyKey));
                    frameTemporalEntries.push_back(TemporalResourceEntry{
                        .manager = manager,
                        .historyKey = historyKey,
                        .frameOffset = field.temporal.frameOffset,
                        .slotIndex = slotIndex,
                        .backingAllocationId = ref.backingAllocationId,
                        .allocationGeneration = ref.allocationGeneration,
                        .invalidationRevision = manager->invalidationRevision(),
                        .physicalVersionCount = manager->slotCount(),
                        .valid = ref.valid,
                        .logicalId = logicalId,
                        .version = ResourceVersionId{
                            .logicalId = logicalId,
                            .version = versionNum,
                            .contentRevision = manager->invalidationRevision(),
                            .allocationGeneration = ref.allocationGeneration,
                        },
                        .owner = ref.owner,
                        .resource = RenderGraphResource{
                            .type = RenderGraphResourceType::Texture2D,
                            .texture = ref.texture,
                            .view = ref.view,
                            .desc = ref.desc != nullptr ? *ref.desc : ref.texture->desc(),
                            .colorEncoding = field.colorEncoding,
                            .logicalResourceId = logicalId.value,
                            .state = ref.state,
                        },
                    });
                    entry = &frameTemporalEntries.back();
                    dedupSlots.emplace(dedupKey, entry);
                    frameTemporalByResource.emplace(&entry->resource, entry);
                }
                frameTemporalFieldMap.emplace(active.fieldMapKey, entry);
            } else if (field.resourceType == RenderGraphResourceType::Buffer) {
                const HistoryBufferRef ref = manager->bufferAtOffset(historyKey, field.temporal.frameOffset);
                if (ref.buffer == nullptr) { return makeError(Error::InvalidArgument); }
                if (frame != nullptr && ref.owner) { frame->retain(ref.owner); }
                const std::string dedupKey = std::to_string(reinterpret_cast<uintptr_t>(manager)) + ":" +
                    historyKey + ":" + std::to_string(ref.backingAllocationId);
                TemporalResourceEntry* entry = nullptr;
                if (auto found = dedupSlots.find(dedupKey); found != dedupSlots.end()) {
                    entry = found->second;
                } else {
                    const LogicalResourceId logicalId = makeLogicalResourceId("render.temporal", historyKey);
                    const uint64_t versionNum = field.temporal.access == RenderGraphTemporalAccess::ReadPrevious
                        ? (ref.valid ? ref.version : 0ull)
                        : ((ref.valid && ref.version != 0) ? ref.version : manager->peekNextVersion(historyKey));
                    frameTemporalEntries.push_back(TemporalResourceEntry{
                        .manager = manager,
                        .historyKey = historyKey,
                        .frameOffset = field.temporal.frameOffset,
                        .slotIndex = slotIndex,
                        .backingAllocationId = ref.backingAllocationId,
                        .allocationGeneration = ref.allocationGeneration,
                        .invalidationRevision = manager->invalidationRevision(),
                        .physicalVersionCount = manager->slotCount(),
                        .valid = ref.valid,
                        .logicalId = logicalId,
                        .version = ResourceVersionId{
                            .logicalId = logicalId,
                            .version = versionNum,
                            .contentRevision = manager->invalidationRevision(),
                            .allocationGeneration = ref.allocationGeneration,
                        },
                        .owner = ref.owner,
                        .resource = RenderGraphResource{
                            .type = RenderGraphResourceType::Buffer,
                            .buffer = ref.buffer,
                            .bufferView = ref.view,
                            .bufferDesc = ref.desc != nullptr ? *ref.desc : ref.buffer->desc(),
                            .logicalResourceId = logicalId.value,
                            .state = ref.state,
                            .debugLayout = field.debugLayout,
                        },
                    });
                    entry = &frameTemporalEntries.back();
                    dedupSlots.emplace(dedupKey, entry);
                    frameTemporalByResource.emplace(&entry->resource, entry);
                }
                frameTemporalFieldMap.emplace(active.fieldMapKey, entry);
            }
        }
        return {};
    }

    // Pure recording-side collection: never mutates HistoryResourceManager on
    // worker threads. Coordinator applies collected publications in deterministic
    // queue-acceptance order inside submitReady() or external SubmissionTransaction.
    Result<> collectTemporalPublications(
        CommandBuffer& commands,
        const RenderGraphExecutionContext& context,
        const CompiledNode& node,
        std::vector<PendingTemporalPublication>& out) const
    {
        for (const auto& binding : context.bindings_) {
            if (!binding.temporal || binding.resource == nullptr) { continue; }
            const RenderGraphField* field = node.reflection.findField(binding.fieldName, binding.visibility);
            if (field == nullptr || !field->isTemporal()) { continue; }
            const auto found = frameTemporalFieldMap.find(
                makeTemporalFieldMapKey(node.name, field->visibility, field->name));
            if (found == frameTemporalFieldMap.end() || found->second == nullptr || found->second->manager == nullptr) {
                continue;
            }
            const TemporalResourceEntry& entry = *found->second;
            if (entry.owner != nullptr) {
                if (auto retained = commands.retainResource(entry.owner); !retained) {
                    return retained;
                }
            }
            const bool written = field->temporal.access == RenderGraphTemporalAccess::WriteCurrent &&
                binding.temporalWritten;
            const ResourceState state = binding.resource->state != ResourceState::Undefined
                ? binding.resource->state
                : stateForAccess(field->access);
            out.push_back(PendingTemporalPublication{
                .manager = entry.manager,
                .historyKey = entry.historyKey,
                .frameOffset = field->temporal.frameOffset,
                .slotIndex = entry.slotIndex,
                .expectedGeneration = entry.allocationGeneration,
                .type = entry.resource.type,
                .state = state,
                .markValid = written,
                .owner = entry.owner,
            });
        }
        return {};
    }

    static Result<> commitTemporalPublications(std::span<const PendingTemporalPublication> publications)
    {
        for (const auto& pub : publications) {
            if (pub.manager == nullptr || pub.state == ResourceState::Undefined) { continue; }
            Result<> committed;
            if (pub.type == RenderGraphResourceType::Texture2D) {
                committed = pub.manager->commitAcceptedTextureStateAtOffset(
                    pub.historyKey, pub.frameOffset, pub.state, pub.markValid, pub.expectedGeneration, pub.slotIndex);
            } else if (pub.type == RenderGraphResourceType::Buffer) {
                committed = pub.manager->commitAcceptedBufferStateAtOffset(
                    pub.historyKey, pub.frameOffset, pub.state, pub.markValid, pub.expectedGeneration, pub.slotIndex);
            }
            if (!committed) { return committed; }
        }
        return {};
    }

    RenderGraphResource* fieldResource(const CompiledNode& node, const RenderGraphField& field)
    {
        if (field.isTemporal()) {
            const auto found = frameTemporalFieldMap.find(
                makeTemporalFieldMapKey(node.name, field.visibility, field.name));
            return found == frameTemporalFieldMap.end() ? nullptr : &found->second->resource;
        }
        const std::string name = makeRenderGraphFieldName(node.name, field.name);
        if (field.visibility == RenderGraphFieldVisibility::Output) { return resource(name); }
        const auto alias = inputAliases.find(name);
        return alias == inputAliases.end() ? nullptr : resource(alias->second);
    }

    static GraphAccessResource accessInitialState(const RenderGraphResource& resource)
    {
        // Incoming completion waits cover prior queues. Keep a conservative local
        // scope as well: the external-command API does not expose queue identity,
        // and the last reader alone does not describe visibility of earlier writes.
        return {resource.type, resource.state,
            {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
    }

    uint32_t captureQueue(Queue* queue)
    {
        if (!activeExecutionCapture || !queue) { return UINT32_MAX; }
        const auto found = std::find_if(captureQueues.begin(), captureQueues.end(),
            [&](Queue* previous) { return previous->sameQueue(*queue); });
        const uint32_t id = uint32_t(found - captureQueues.begin());
        if (found == captureQueues.end()) {
            captureQueues.push_back(queue);
            activeExecutionCapture->queues.push_back({id, queue->type()});
        }
        return id;
    }

    void beginExecutionCapture(uint64_t frameIndex, bool external,
        std::span<Queue* const> queues = {}, std::span<const uint32_t> passQueues = {})
    {
        if (!executionCaptureEnabled) { return; }
        activeExecutionCapture = std::make_shared<RenderGraphExecutionSnapshot>();
        auto& capture = *activeExecutionCapture;
        capture.executionId = frameIndex;
        capture.graphGeneration = profilingGeneration;
        capture.graphName = captureGraphName;
        capture.externalRecording = external;
        capture.status = RenderGraphExecutionSnapshotStatus::Recording;
        capture.textureMemory = textureMemory;
        capture.bufferMemory = bufferMemory;
        capturedExternalSubmission.reset();
        capturedImports.clear();
        capturedImports.resize(executionList.size());
        captureQueues.clear();
        for (auto* queue : queues) { captureQueue(queue); }
        std::vector<uint64_t> ids;
        ids.reserve(accessResources.size());
        const auto poolStats = versionPool.stats();
        capture.memoryPolicy = compileOptions.memoryPolicy;
        capture.maxFramesInFlight = uint32_t(submissionSlots.size());
        capture.extraVersionCount = poolStats.extraVersionCount;
        capture.extraVersionBytes = poolStats.extraVersionBytes;
        const uint64_t managedBytes = textureMemory.backingBytes + bufferMemory.backingBytes + poolStats.extraVersionBytes;
        peakManagedVramBytes = std::max(peakManagedVramBytes, managedBytes);
        capture.graphManagedVramBytes = managedBytes;
        capture.peakManagedVramBytes = peakManagedVramBytes;
        if (device != nullptr) {
            const DeviceMemoryBudget budget = device->memoryBudget();
            capture.deviceTrackedVramBytes = budget.trackedDeviceLocalBytes;
            peakDeviceTrackedVramBytes = std::max({peakDeviceTrackedVramBytes, budget.trackedDeviceLocalBytes, budget.peakTrackedDeviceLocalBytes});
            capture.peakDeviceTrackedVramBytes = peakDeviceTrackedVramBytes;
            if (budget.driverBudget && budget.primaryDeviceLocalHeap < budget.heaps.size()) {
                capture.driverDeviceVramAvailable = true;
                capture.driverDeviceVramBytes = budget.heaps[budget.primaryDeviceLocalHeap].usageBytes;
                peakDriverDeviceVramBytes = std::max(peakDriverDeviceVramBytes, capture.driverDeviceVramBytes);
                capture.peakDriverDeviceVramBytes = peakDriverDeviceVramBytes;
            }
        }
        std::unordered_map<uint64_t, uint64_t> providerBackingBytes;
        std::unordered_map<uint64_t, uint64_t> historyBackingBytes;
        for (const auto* source : accessResources) {
            auto& resource = capture.resources.emplace_back();
            resource.type = source->type;
            resource.textureDesc = source->desc;
            resource.bufferDesc = source->bufferDesc;
            const auto temporalIter = frameTemporalByResource.find(source);
            const auto providerIter = frameProviderByResource.find(source);
            const bool isTemporalResource = temporalIter != frameTemporalByResource.end();
            const bool isProviderResource = providerIter != frameProviderByResource.end();
            resource.ownership = isProviderResource
                ? providerIter->second.publication.ownership
                : (isTemporalResource
                    ? RenderGraphResourceOwnership::TemporalOwned
                    : RenderGraphResourceOwnership::GraphOwned);
            if (source->type == RenderGraphResourceType::AccelerationStructure) {
                if (source->accelerationStructure) {
                    resource.memory = source->accelerationStructure->memoryInfo();
                    resource.accelerationStructureDesc = source->accelerationStructure->desc();
                }
                resource.id = source->logicalResourceId;
            } else {
                resource.memory = source->type == RenderGraphResourceType::Buffer
                    ? source->buffer->memoryInfo() : source->texture->memoryInfo();
                resource.id = resource.memory.allocationId;
            }
            ids.push_back(resource.id);
            if (isProviderResource) {
                const auto& meta = providerIter->second;
                const auto& pub = meta.publication;
                resource.name = pub.logicalId.ownerDomain.empty()
                    ? pub.logicalId.name
                    : (pub.logicalId.ownerDomain + "." + pub.logicalId.name);
                resource.producerName = meta.producerName.empty() ? pub.logicalId.ownerDomain : meta.producerName;
                resource.consumerNames = meta.consumerNames;
                resource.logicalResourceId = pub.logicalId.value;
                resource.versionId = pub.version.version;
                resource.contentRevision = pub.version.contentRevision;
                resource.allocationGeneration = pub.version.allocationGeneration != 0
                    ? pub.version.allocationGeneration : resource.id;
                resource.physicalVersionCount = 1;
                const uint64_t backingId = resource.memory.backingAllocationId != 0
                    ? resource.memory.backingAllocationId : resource.id;
                const uint64_t backingSize = resource.memory.backingSizeBytes != 0
                    ? resource.memory.backingSizeBytes
                    : (resource.memory.sizeBytes != 0 ? resource.memory.sizeBytes : pub.sizeBytes);
                if (backingId != 0) {
                    providerBackingBytes[backingId] = std::max(providerBackingBytes[backingId], backingSize);
                }
            } else {
                for (const auto& node : executionList) {
                    for (const auto& field : node.reflection.fields()) {
                        if (fieldResource(node, field) != source) { continue; }
                        const auto name = makeRenderGraphFieldName(node.name, field.name);
                        const bool ambiguous = std::count_if(node.reflection.fields().begin(), node.reflection.fields().end(),
                            [&](const auto& candidate) { return candidate.name == field.name; }) > 1;
                        resource.aliases.push_back(ambiguous ? makeRenderGraphFieldName(node.name,
                            (field.visibility == RenderGraphFieldVisibility::Input ? "input." : "output.") + field.name) : name);
                        if (field.visibility == RenderGraphFieldVisibility::Output) {
                            resource.name = name;
                            resource.producerName = node.name;
                        } else if (std::find(resource.consumerNames.begin(), resource.consumerNames.end(), node.name) ==
                            resource.consumerNames.end()) {
                            resource.consumerNames.push_back(node.name);
                        }
                    }
                }
                if (isTemporalResource) {
                    const auto& t = *temporalIter->second;
                    if (resource.name.empty()) { resource.name = "temporal." + t.historyKey; }
                    resource.logicalResourceId = t.logicalId.value;
                    resource.contentRevision = t.version.contentRevision;
                    resource.allocationGeneration = t.allocationGeneration;
                    resource.versionId = t.version.version;
                    resource.physicalVersionCount = t.physicalVersionCount;
                    const uint64_t backingId = resource.memory.backingAllocationId != 0
                        ? resource.memory.backingAllocationId : resource.id;
                    const uint64_t backingSize = resource.memory.backingSizeBytes != 0
                        ? resource.memory.backingSizeBytes : resource.memory.sizeBytes;
                    if (backingId != 0) {
                        historyBackingBytes[backingId] = std::max(historyBackingBytes[backingId], backingSize);
                    }
                } else {
                    if (!resource.name.empty()) {
                        resource.logicalResourceId = makeLogicalResourceId("render.graph", resource.name).value;
                        if (const auto slotIter = resources.find(resource.name); slotIter != resources.end()) {
                            resource.allocationGeneration = slotIter->second.allocationGeneration != 0
                                ? slotIter->second.allocationGeneration : resource.id;
                            resource.physicalVersionCount = slotIter->second.physicalVersionCount;
                            resource.extraPhysicalVersion = slotIter->second.extraPhysicalVersion;
                        } else {
                            resource.allocationGeneration = resource.id;
                        }
                    } else {
                        resource.allocationGeneration = resource.id;
                    }
                    resource.versionId = frameIndex + 1;
                    resource.contentRevision = frameIndex + 1;
                }
            }
        }
        for (const auto& [backingId, bytes] : providerBackingBytes) { capture.providerManagedVramBytes += bytes; }
        for (const auto& [backingId, bytes] : historyBackingBytes) { capture.historyManagedVramBytes += bytes; }
        capture.passes.reserve(executionList.size());
        for (size_t index = 0; index < executionList.size(); ++index) {
            const auto& node = executionList[index];
            auto& pass = capture.passes.emplace_back();
            pass.id = node.id;
            pass.name = node.name;
            pass.type = node.type;
            pass.kind = node.kind;
            pass.logicalQueue = node.queueType;
            pass.actualQueueId = external ? UINT32_MAX : passQueues[index];
            const size_t planIndex = accessPlanPassOffset + index;
            captureGraphAccessBoundary(accessPlan.passes[planIndex], ids, pass.uses, pass.barriers);
            for (const auto& field : node.reflection.fields()) {
                const auto* resource = fieldResource(node, field);
                if (!resource) { continue; }
                const auto found = std::find(accessResources.begin(), accessResources.end(), resource);
                if (found == accessResources.end()) { continue; }
                const auto id = ids[size_t(found - accessResources.begin())];
                for (auto& use : pass.uses) {
                    if (use.resourceId != id) { continue; }
                    captureGraphDeclaredAccess(use, field.access);
                    for (const auto& internal : field.internalAccesses) { captureGraphDeclaredAccess(use, internal.access); }
                }
            }
            for (size_t predecessor : accessPlan.passes[planIndex].predecessors) {
                if (predecessor >= accessPlanPassOffset) {
                    pass.predecessors.push_back(executionList[predecessor - accessPlanPassOffset].id);
                }
            }
        }
    }

    void finishExecutionCapture(RenderGraphExecutionSnapshotStatus status, bool success,
        GPUCompletionPoint completion = {})
    {
        if (!activeExecutionCapture) { return; }
        auto& capture = *activeExecutionCapture;
        for (const auto* source : accessResources) {
            if (source->type != RenderGraphResourceType::AccelerationStructure || !source->accelerationStructure) { continue; }
            for (auto& resource : capture.resources) {
                if (resource.id == source->logicalResourceId) {
                    resource.memory = source->accelerationStructure->memoryInfo();
                    resource.accelerationStructureDesc = source->accelerationStructure->desc();
                }
            }
        }
        for (auto& imports : capturedImports) {
            for (auto& resource : imports) {
                const auto found = std::find_if(capture.resources.begin(), capture.resources.end(),
                    [&](const auto& existing) { return existing.id == resource.id; });
                if (found == capture.resources.end()) { capture.resources.push_back(std::move(resource)); }
                else {
                    for (auto& alias : resource.aliases) {
                        if (std::find(found->aliases.begin(), found->aliases.end(), alias) == found->aliases.end()) {
                            found->aliases.push_back(std::move(alias));
                        }
                    }
                }
            }
        }
        capture.status = status;
        capture.success = success;
        capturedCompletion = std::move(completion);
        capturedExecution = std::move(activeExecutionCapture);
        capturedImports.clear();
        captureQueues.clear();
    }

    struct ExecutionCaptureScope {
        Impl& owner;
        ~ExecutionCaptureScope()
        {
            if (owner.activeExecutionCapture) {
                owner.finishExecutionCapture(RenderGraphExecutionSnapshotStatus::Failed, false);
            }
        }
    };

    Result<> buildAccessPlan(
        std::span<const uint32_t> queues,
        const FrameProviderPlan* providerPlan = nullptr,
        std::span<const uint32_t> providerQueues = {})
    {
        if (queues.size() != executionList.size()) { return makeError(Error::InvalidArgument); }
        const size_t producerCount = providerPlan != nullptr ? providerPlan->producerWorks.size() : 0;
        if (producerCount != 0 && !providerQueues.empty() && providerQueues.size() != producerCount) {
            return makeError(Error::InvalidArgument);
        }
        // Builders may replace their public AS wrapper between frames. Logical
        // slots preserve GPU hazard state while publishing this frame's result.
        for (auto& [name, slot] : resources) {
            if (slot.resource.type == RenderGraphResourceType::AccelerationStructure) {
                slot.resource.accelerationStructure = nullptr;
            }
        }
        frameProviderResources.clear();
        frameProviderByResource.clear();

        std::vector<GraphAccessResource> initial;
        std::vector<RenderGraphResource*> resolved;
        std::vector<GraphAccessBinding> bindings;
        std::unordered_map<RenderGraphResource*, size_t> identities;
        std::unordered_map<const void*, size_t> providerNativeIdentities;
        std::vector<GraphAccessPass> passes;
        std::unordered_set<RenderGraphResource*> transientAllocations;
        for (auto& [name, slot] : resources) {
            if (slot.aliasTransient) { transientAllocations.insert(&slot.resource); }
        }

        const auto registerProviderPublication = [&](
            const ExternalResourcePublication& pub,
            std::string_view producerName,
            std::string_view consumerName,
            bool producedThisFrame) -> Result<size_t> {
            const void* nativeKey = nullptr;
            if (pub.type == RenderGraphResourceType::Texture2D && pub.texture != nullptr) {
                nativeKey = pub.texture;
            } else if (pub.type == RenderGraphResourceType::Buffer && pub.buffer != nullptr) {
                nativeKey = pub.buffer;
            } else {
                return makeError(Error::InvalidArgument);
            }
            if (auto found = providerNativeIdentities.find(nativeKey); found != providerNativeIdentities.end()) {
                auto& meta = frameProviderByResource.at(resolved[found->second]);
                if (!producerName.empty() && meta.producerName.empty()) {
                    meta.producerName = std::string(producerName);
                }
                if (!consumerName.empty() &&
                    std::find(meta.consumerNames.begin(), meta.consumerNames.end(), consumerName) == meta.consumerNames.end()) {
                    meta.consumerNames.push_back(std::string(consumerName));
                }
                if (pub.version.version > meta.publication.version.version) {
                    meta.publication.version = pub.version;
                }
                return found->second;
            }
            RenderGraphResource res{};
            res.type = pub.type;
            res.logicalResourceId = pub.logicalId.value;
            res.state = pub.finalState != ResourceState::Undefined ? pub.finalState : ResourceState::ShaderRead;
            if (pub.type == RenderGraphResourceType::Texture2D) {
                res.texture = pub.texture;
                res.view = pub.textureView;
                res.desc = pub.texture->desc();
            } else {
                res.buffer = pub.buffer;
                res.bufferView = pub.bufferView;
                res.bufferDesc = pub.buffer->desc();
            }
            frameProviderResources.push_back(res);
            RenderGraphResource* allocation = &frameProviderResources.back();
            auto binding = bindGraphAccessResource(*allocation);
            if (!binding) { return makeError(binding.error()); }
            const size_t id = resolved.size();
            identities.emplace(allocation, id);
            providerNativeIdentities.emplace(nativeKey, id);
            resolved.push_back(allocation);
            bindings.push_back(std::move(*binding));
            GraphAccessResource initState = accessInitialState(*allocation);
            if (producedThisFrame) {
                initState.boundarySynchronized = true;
                initState.scope = {};
            }
            initial.push_back(initState);
            ProviderResourceCaptureMeta meta{
                .publication = pub,
                .producerName = !producerName.empty() ? std::string(producerName) : pub.logicalId.ownerDomain,
                .consumerNames = {},
            };
            if (!consumerName.empty()) {
                meta.consumerNames.push_back(std::string(consumerName));
            }
            frameProviderByResource.emplace(allocation, std::move(meta));
            return id;
        };

        passes.reserve(producerCount + executionList.size());
        if (providerPlan != nullptr) {
            for (size_t prodIndex = 0; prodIndex < producerCount; ++prodIndex) {
                const auto& work = providerPlan->producerWorks[prodIndex];
                auto& pass = passes.emplace_back();
                pass.queue = prodIndex < providerQueues.size() ? providerQueues[prodIndex] : 0u;
                for (const auto& pub : work.publications) {
                    if (pub.type == RenderGraphResourceType::Texture2D && pub.texture == nullptr) { continue; }
                    if (pub.type == RenderGraphResourceType::Buffer && pub.buffer == nullptr) { continue; }
                    if (pub.type != RenderGraphResourceType::Texture2D && pub.type != RenderGraphResourceType::Buffer) { continue; }
                    auto resIdx = registerProviderPublication(
                        pub,
                        pub.writtenByProducer ? std::string_view(work.debugName) : std::string_view{},
                        {},
                        pub.writtenByProducer);
                    if (!resIdx) { return makeError(resIdx.error()); }
                    const ResourceState targetState = pub.finalState != ResourceState::Undefined
                        ? pub.finalState : ResourceState::ShaderRead;
                    const SyncScope scope = pub.writtenByProducer
                        ? SyncScope{PipelineStageBits::AllCommands, AccessBits::MemoryWrite}
                        : SyncScope{PipelineStageBits::AllCommands, AccessBits::ShaderRead};
                    pass.uses.push_back({*resIdx, targetState, scope, pub.writtenByProducer});
                }
            }
        }

        for (size_t i = 0; i < executionList.size(); ++i) {
            const auto& node = executionList[i];
            auto& pass = passes.emplace_back();
            pass.queue = queues[i];
            for (const auto& field : node.reflection.fields()) {
                auto* allocation = fieldResource(node, field);
                if (!allocation) { continue; }
                // An optional AS output has no physical accesses on devices
                // without AS support. Do not carry a fictitious build write to
                // the next frame and emit a stage the device cannot execute.
                if (allocation->type == RenderGraphResourceType::AccelerationStructure &&
                    !device->capabilities().rayTracingAccelerationStructure) {
                    if (!field.optional) { return makeError(Error::Unsupported); }
                    continue;
                }
                // Graph-owned slots are canonical allocation identities for this
                // compile generation. Every input alias resolves to the same slot.
                const auto [entry, inserted] = identities.try_emplace(allocation, resolved.size());
                if (inserted) {
                    auto binding = bindGraphAccessResource(*allocation);
                    if (!binding) { return makeError(binding.error()); }
                    resolved.push_back(allocation);
                    bindings.push_back(std::move(*binding));
                    initial.push_back(accessInitialState(*allocation));
                    if (transientAllocations.contains(allocation)) {
                        // Each distinct resource begins a fresh lifetime every
                        // execution. Its previous contents belong to the slot's
                        // prior occupant and must be discarded.
                        initial.back().state = ResourceState::Undefined;
                        initial.back().scope = {};
                    }
                }
                pass.uses.push_back({entry->second, stateForAccess(field.access),
                    fieldAccessScope(field, node.kind), fieldAccessWrites(field)});
            }
            if (providerPlan != nullptr && i < providerPlan->passTrackedPublications.size()) {
                for (const auto& tracked : providerPlan->passTrackedPublications[i]) {
                    if (tracked.publicationIndex >= providerPlan->trackedPublications.size()) { continue; }
                    const auto& pub = providerPlan->trackedPublications[tracked.publicationIndex];
                    if (pub.type == RenderGraphResourceType::Texture2D && pub.texture == nullptr) { continue; }
                    if (pub.type == RenderGraphResourceType::Buffer && pub.buffer == nullptr) { continue; }
                    if (pub.type != RenderGraphResourceType::Texture2D && pub.type != RenderGraphResourceType::Buffer) { continue; }
                    auto resIdx = registerProviderPublication(pub, {}, node.name, false);
                    if (!resIdx) { return makeError(resIdx.error()); }
                    const RenderGraphResourceAccess access = pub.type == RenderGraphResourceType::Texture2D
                        ? (tracked.writes ? RenderGraphResourceAccess::TextureStorageReadWrite
                                          : RenderGraphResourceAccess::TextureSampleRead)
                        : (tracked.writes ? RenderGraphResourceAccess::BufferStorageReadWrite
                                          : RenderGraphResourceAccess::BufferShaderRead);
                    const ResourceState targetState = tracked.writes
                        ? ResourceState::General
                        : (pub.finalState != ResourceState::Undefined ? pub.finalState : ResourceState::ShaderRead);
                    pass.uses.push_back({*resIdx, targetState,
                        scopeForGraphAccess(access, node.kind), tracked.writes});
                }
            }
        }
        auto planned = buildGraphAccessPlan(initial, passes);
        if (!planned) {
            spdlog::error("[RenderGraph] Conflicting or invalid pass resource access declarations");
            return makeError(planned.error());
        }
        if (hasResourceAliases()) {
            const auto applyAliasPlan = [&](const GraphResourceAliasPlan& plan,
                const std::vector<std::string>& names) -> Result<> {
                const auto appendPredecessor = [&](size_t pass, size_t predecessor) {
                    auto& predecessors = planned->passes[pass].predecessors;
                    if (std::find(predecessors.begin(), predecessors.end(), predecessor) == predecessors.end()) {
                        predecessors.push_back(predecessor);
                    }
                };
                // Preserve every semantic edge used by the lifetime proof,
                // including read/read edges without a logical resource hazard.
                for (const auto& edge : plan.safetyDependencies) {
                    appendPredecessor(producerCount + edge.successor, producerCount + edge.predecessor);
                }
                for (const auto& handoff : plan.handoffs) {
                    for (size_t predecessor : handoff.predecessors) {
                        appendPredecessor(producerCount + handoff.activationPass, producerCount + predecessor);
                    }
                }
                const SyncScope aliasScope{PipelineStageBits::AllCommands,
                    AccessBits::MemoryRead | AccessBits::MemoryWrite};
                for (const auto& slot : plan.slots) {
                    if (slot.resources.size() < 2) { continue; }
                    for (size_t member : slot.resources) {
                        auto* resource = &resources.at(names[member]).resource;
                        const size_t identity = identities.at(resource);
                        const auto activation = std::find_if(passes.begin() + static_cast<std::ptrdiff_t>(producerCount),
                            passes.end(), [&](const auto& pass) {
                                return std::any_of(pass.uses.begin(), pass.uses.end(), [&](const auto& use) {
                                    return use.resource == identity;
                                });
                            });
                        if (activation == passes.end()) { return makeError(Error::InvalidArgument); }
                        auto& barriers = planned->passes[size_t(activation - passes.begin())].barriers;
                        if (resource->type == RenderGraphResourceType::Texture2D) {
                            for (auto& barrier : barriers) {
                                if (barrier.resource == identity && barrier.before == ResourceState::Undefined) {
                                    // Discard transitions must follow the previous
                                    // physical occupant's accesses as well.
                                    barrier.beforeScope = aliasScope;
                                }
                            }
                        }
                        // Buffers have no discard layout; this physical dependency
                        // orders all previous occupants before full initialization.
                        barriers.insert(barriers.begin(), GraphAccessBarrier{.resource = identity,
                            .beforeScope = aliasScope, .afterScope = aliasScope, .memoryAliasing = true});
                    }
                }
                return {};
            };
            auto applied = applyAliasPlan(textureAliasPlan, textureAliasNames);
            if (!applied) { return applied; }
            applied = applyAliasPlan(bufferAliasPlan, bufferAliasNames);
            if (!applied) { return applied; }
            for (auto& pass : planned->passes) {
                std::sort(pass.predecessors.begin(), pass.predecessors.end());
            }
        }
        accessPlan = std::move(*planned);
        accessPlanPassOffset = producerCount;
        accessResources = std::move(resolved);
        accessBindings = std::move(bindings);
        return {};
    }

    // Emit pre-producer barriers only for read-only prerequisites (e.g. a shared
    // static medium LUT read by a second view's producer). Freshly written provider
    // outputs perform their own internal Undefined -> General -> ShaderRead transitions.
    Result<> applyProviderProducerReadBarriers(CommandBuffer& commands, size_t producerIndex) const
    {
        if (producerIndex >= accessPlanPassOffset || producerIndex >= accessPlan.passes.size()) {
            return {};
        }
        const auto& fullPass = accessPlan.passes[producerIndex];
        GraphAccessPassPlan readOnlyPass;
        std::unordered_set<size_t> readResources;
        for (const auto& use : fullPass.uses) {
            if (!use.writes) {
                readOnlyPass.uses.push_back(use);
                readResources.insert(use.resource);
            }
        }
        for (const auto& barrier : fullPass.barriers) {
            if (readResources.contains(barrier.resource)) {
                readOnlyPass.barriers.push_back(barrier);
            }
        }
        if (readOnlyPass.uses.empty() && readOnlyPass.barriers.empty()) {
            return {};
        }
        return recordGraphAccessBarriers(commands, readOnlyPass, accessBindings);
    }

    static Result<> applyAccessPlan(CommandBuffer& commands, const GraphAccessPassPlan& pass,
        std::span<RenderGraphResource* const> resolved, std::span<const GraphAccessBinding> bindings)
    {
        for (const auto& use : pass.uses) {
            if (use.resource >= resolved.size() || !resolved[use.resource]) {
                return makeError(Error::InvalidArgument);
            }
        }
        auto result = recordGraphAccessBarriers(commands, pass, bindings);
        if (!result) { return result; }
        for (const auto& use : pass.uses) {
            auto& resource = *resolved[use.resource];
            resource.state = use.state;
        }
        return {};
    }

    Result<> transition(CommandBuffer& commands, RenderGraphResource& resource,
        ResourceState state, RenderGraphResourceAccess access)
    {
        SyncScope scope = scopeForGraphAccess(access, RenderGraphPassKind::Unsafe);
        bool writes = accessWrites(access);
        // External consumers also use states that have no graph field spelling.
        // Preserve their destination access instead of treating None as a read.
        switch (state) {
        case ResourceState::IndirectArgument:
            scope = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead};
            break;
        case ResourceState::DecompressionSource:
            scope = {PipelineStageBits::MemoryDecompression, AccessBits::DecompressionRead};
            break;
        case ResourceState::DecompressionDestination:
            scope = {PipelineStageBits::MemoryDecompression, AccessBits::DecompressionWrite};
            writes = true;
            break;
        default:
            break;
        }
        const std::array initial{accessInitialState(resource)};
        const std::array passes{GraphAccessPass{.uses = {{0, state, scope, writes}}}};
        auto planned = buildGraphAccessPlan(initial, passes);
        if (!planned) { return makeError(planned.error()); }
        auto binding = bindGraphAccessResource(resource);
        if (!binding) { return makeError(binding.error()); }
        const std::array resolved{&resource};
        const std::array bindings{std::move(*binding)};
        return applyAccessPlan(commands, planned->passes.front(), resolved, bindings);
    }

    Result<> prepareNode(CommandBuffer& commandBuffer, CompiledNode& node, uint64_t frameIndex,
        RenderGraphProperties& executionProperties, std::unique_ptr<RenderGraphExecutionContext>& prepared,
        std::vector<RenderGraphWorkerInterval>* workerIntervals, CPUProfileRecorder* recordingProfile,
        std::vector<RenderGraphResource>* snapshots = nullptr)
    {
        profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::prepareNs);
        std::vector<RenderGraphExecutionContext::Binding> bindings;
        const size_t passIndex = size_t(&node - executionList.data());
        CPUProfileScope phase(recordingProfile, "Apply access plan");
        const auto beforeSync = activeExecutionCapture ? commandBuffer.synchronizationStats() : SynchronizationStats{};
        auto synchronized = applyAccessPlan(commandBuffer, accessPlan.passes[accessPlanPassOffset + passIndex], accessResources, accessBindings);
        if (!synchronized) { return synchronized; }
        if (activeExecutionCapture) {
            activeExecutionCapture->passes[passIndex].synchronization =
                synchronizationDelta(beforeSync, commandBuffer.synchronizationStats());
        }

        phase.next("Build resource bindings");
        for (const RenderGraphField& field : node.reflection.fields()) {
            const std::string localName = field.name;
            RenderGraphResource* resource = fieldResource(node, field);
            RenderGraphExecutionContext::Binding binding{
                .fieldName = localName,
                .resource = resource,
                .visibility = field.visibility,
                .bindlessAccess = field.bindlessAccess,
                .scope = fieldAccessScope(field, node.kind),
                .internalLayouts = fieldChangesLayout(field),
                .bindlessHandle = resource != nullptr
                    ? resource->bindlessHandle
                    : BindlessHandle{},
                .sampledImageBindlessHandle = resource != nullptr
                    ? resource->sampledImageBindlessHandle
                    : BindlessHandle{},
            };
            if (field.isTemporal()) {
                binding.temporal = true;
                const auto found = frameTemporalFieldMap.find(
                    makeTemporalFieldMapKey(node.name, field.visibility, field.name));
                if (found != frameTemporalFieldMap.end() && found->second != nullptr) {
                    binding.temporalValid = found->second->valid;
                    binding.temporalInvalidationRevision = found->second->invalidationRevision;
                    binding.logicalId = found->second->logicalId;
                    binding.version = found->second->version;
                }
            }
            bindings.push_back(std::move(binding));
        }

        if (resourceRegistry != nullptr && usesBindlessResource(node)) {
            phase.next("Bind resource registry");
            if (auto commandResult = resourceRegistry->bind(commandBuffer, bindlessLeases); !commandResult) { return commandResult; }
        }

        phase.next("Build execution context");
        StreamerSubsystem* upload = streamerSubsystem();
        const bool usesView = frameViewBuffer != nullptr && !node.sceneBinding.localView;
        executionProperties = node.effectiveProperties;
        if (usesView) {
            // Compatibility adapter for passes still using the packed camera ABI.
            // Authored node properties remain untouched; RenderView is authoritative.
            executionProperties["camera"] = frameCameraProperties;
            executionProperties["temporalJitter"] = frameView.frame[2] != 0;
        }
        prepared.reset(new RenderGraphExecutionContext(
            commandBuffer,
            frameIndex,
            node.executionWidth,
            node.executionHeight,
            node.name,
            executionProperties,
            std::move(bindings),
            historyResources,
            graphHistoryResources,
            upload != nullptr ? upload->streamer() : nullptr,
            node.sceneBinding.source != nullptr ? node.sceneBinding.source : runtimeScene,
            world,
            subsystemHost));
        auto& context = *prepared;
        context.displayWidth_ = width;
        context.displayHeight_ = height;
        if (activeExecutionCapture) {
            context.executionCapture_ = &activeExecutionCapture->passes[passIndex];
            context.capturedImports_ = &capturedImports[passIndex];
        }
        context.preparedScene_ = node.preparedScene;
        context.preparationWorkerLimit_ = preparationWorkerLimit;
        context.preparationBatchWorkload_ = preparationBatchWorkload;
        context.workerIntervals_ = workerIntervals;
        context.viewConstants_ = usesView ? &frameView : nullptr;
        context.viewConstantsBuffer_ = usesView ? frameViewBuffer : nullptr;
        context.debugObserver_ = debugObserver;
        context.debugPassId_ = node.id;
        context.resourceSnapshot_ = passIndex < activePassSnapshots.size() ? activePassSnapshots[passIndex] : nullptr;
        if (passIndex < activePassHostBarrier.size() && activePassHostBarrier[passIndex]) {
            commandBuffer.hostWriteBarrier();
        }
        node.pass->prepareResourceMetadata(context);
        if (snapshots) {
            snapshots->reserve(context.bindings_.size());
            std::unordered_map<RenderGraphResource*, RenderGraphResource*> copies;
            for (auto& binding : context.bindings_) {
                if (!binding.resource) { continue; }
                if (binding.resource->type == RenderGraphResourceType::AccelerationStructure) { continue; }
                auto [entry, inserted] = copies.try_emplace(binding.resource);
                if (inserted) {
                    snapshots->push_back(*binding.resource);
                    entry->second = &snapshots->back();
                }
                binding.resource = entry->second;
            }
        }
        return {};
    }

    Result<> prepareRecording(
        NodeRecording& recording,
        CommandBuffer& commands,
        CompiledNode& node,
        uint64_t frameIndex,
        std::vector<RenderGraphWorkerInterval>* workerIntervals, CPUProfileRecorder* recordingProfile)
    {
        CPUProfileScope setup(recordingProfile, recordingProfile ? "Set up pass / " + node.name : std::string{});
        recording.node = &node;
        recording.stats = {.id = node.id, .name = node.name, .type = node.type, .queue = recordingQueue->type()};
        auto result = prepareNode(commands, node, frameIndex, recording.properties, recording.context,
            workerIntervals, recordingProfile, &recording.resources);
        if (!result) { return result; }
        CPUProfileScope timing(recordingProfile, "Initialize pass timing");
        if (activeGpuTimingSlot && activeGpuTimingValid) {
            auto& slot = *activeGpuTimingSlot;
            const uint32_t queue = timingQueueIndex();
            constexpr uint32_t queries = 2 * (256 + 1);
            if (slot.queryPools[queue] && slot.used[queue] + queries <= slot.queryCount) {
                recording.queryPool = slot.queryPools[queue].get();
                recording.queueIndex = queue;
                recording.firstQuery = slot.firstQuery;
                recording.nextQuery = slot.used[queue];
                slot.used[queue] += queries;
                recording.endQuery = slot.used[queue];
            } else if (slot.queryPools[queue]) { recording.profilingOverflow = true; }
            recording.profile.active = slot.profile.active;
        }
        recording.passTimer = recording.beginInterval(commands);
        timing.end();
        setup.end();
        const auto begin = std::chrono::steady_clock::now();
        {
            profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::prepareNs);
            result = node.pass->prepareExecution(*recording.context);
        }
        const RenderGraphCPUInterval interval{begin, RenderGraphLogClock::now()};
        recording.stats.cpuMilliseconds = interval.milliseconds();
        if (workerIntervals) { recording.stats.cpuPrepareInterval = interval; }
        return result;
    }

    // Only the batch worker touches this result. Merge statistics, query metadata
    // and CPU publication order on the coordinator after every task has joined.
    Result<> recordNode(NodeRecording& recording, bool captureCPUIntervals)
    {
        auto& context = *recording.context;
        auto& commands = context.commandBuffer();
        auto& stats = recording.stats;
        const std::string marker = passProfileMarkerName(stats.name, stats.type);
        METALLIC_TRACY_CPU_SCOPE(marker.c_str());
        const profiling::NsightProfileRange passMarker(profiling::NsightDomain::Render, marker.c_str(),
            profiling::NsightCategory::RenderPass, stats.id, profiling::nsightColorFromName(stats.type));
        RenderGraphGPULabels<CommandBuffer> labels(marker, debugLabelColorFromArgb(profiling::nsightColorFromName(stats.type)));
        labels.resume(commands);
        tracyGpuProfiler.beginZone(recording.profile, marker);
        context.beginProfile_ = [&](CommandBuffer& buffer, std::string_view name, uint32_t parent) {
            if (stats.sections.size() >= 256) { recording.profilingOverflow = true; return UINT32_MAX; }
            const auto index = uint32_t(stats.sections.size());
            stats.sections.push_back({.name = std::string(name), .parent = parent, .queue = stats.queue});
            labels.begin(name, debugLabelColorFromArgb(profiling::nsightColorFromName(name)));
            recording.sectionTimers.push_back(recording.beginInterval(buffer));
            return index;
        };
        context.endProfile_ = [&](CommandBuffer& buffer, uint32_t index, RenderGraphCPUInterval interval) {
            auto& section = stats.sections[index];
            section.cpuMilliseconds = interval.milliseconds();
            section.cpuInterval = interval;
            recording.endInterval(buffer, recording.sectionTimers[index]);
            labels.end();
        };
        context.cpuProfile_ = [&](std::span<const RenderGraphProfileSection> samples, uint32_t parent) {
            if (stats.sections.size() + samples.size() > 256) { recording.profilingOverflow = true; return; }
            const uint32_t base = uint32_t(stats.sections.size());
            for (uint32_t i = 0; i < samples.size(); ++i) {
                auto section = samples[i];
                section.parent = section.parent < i ? base + section.parent : parent;
                section.cpuOnly = true;
                section.gpuTimingAvailable = false;
                section.gpuMilliseconds = 0;
                stats.sections.push_back(std::move(section));
                recording.sectionTimers.push_back({});
            }
        };
        context.streamingProfile_ = [&](SceneStreamingProfile sample) { recording.streaming.push_back(std::move(sample)); };
        const auto begin = std::chrono::steady_clock::now();
        {
            profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::workerExecuteNs);
            ScopedShaderDependencyCapture executeCapture(recording.node->shaderDependencies.get());
            recording.result = recording.node->pass->execute(context);
        }
        const RenderGraphCPUInterval interval{begin, RenderGraphLogClock::now()};
        stats.cpuMilliseconds += interval.milliseconds();
        if (captureCPUIntervals) { stats.cpuExecuteInterval = interval; }
        if (recording.result) {
            recording.result = collectTemporalPublications(commands, context, *recording.node, recording.temporalPublications);
        }
        tracyGpuProfiler.endZone(recording.profile);
        if (recording.result) { recording.endInterval(commands, recording.passTimer); }
        labels.suspend();
        if (recording.result) { recording.result = commands.end(); }
        if (context.executionCapture_) { context.executionCapture_->recorded = recording.result.has_value(); }
        return recording.result;
    }

    void mergeRecording(NodeRecording& recording)
    {
        lastExecutionStats.profilingOverflow |= recording.profilingOverflow;
        if (recording.context) { lastExecutionStats.preparationTaskCount += recording.context->preparationTaskCount_; }
        activeGpuTimingValid &= recording.timingValid;
        if (activeGpuTimingSlot) {
            activeGpuTimingSlot->nodeTimers.push_back(recording.passTimer);
            activeGpuTimingSlot->sectionTimers.push_back(std::move(recording.sectionTimers));
            for (auto& zone : recording.profile.zones) { activeGpuTimingSlot->profile.zones.push_back(std::move(zone)); }
        }
        for (auto& sample : recording.streaming) { lastExecutionStats.streaming.push_back(std::move(sample)); }
        if (!recording.result) {
            spdlog::error("[RenderGraph] Parallel recording of '{}' failed: {}", recording.stats.name, resultToString(recording.result));
        }
        lastExecutionStats.nodes.push_back(std::move(recording.stats));
    }

    Result<> executeNode(CommandBuffer& commandBuffer, CompiledNode& node, uint64_t frameIndex,
        const RenderGraphExecutionContext::ParallelRecorder& parallel = {},
        std::vector<RenderGraphWorkerInterval>* workerIntervals = nullptr, CPUProfileRecorder* recordingProfile = nullptr,
        std::vector<PendingTemporalPublication>* outTemporalPublications = nullptr,
        MeshletStreamRuntime::RequestReadbackSubmission* submitReadback = nullptr)
    {
        CPUProfileScope setup(recordingProfile, recordingProfile ? "Set up pass / " + node.name : std::string{});
        RenderGraphProperties executionProperties;
        std::unique_ptr<RenderGraphExecutionContext> prepared;
        auto preparation = prepareNode(commandBuffer, node, frameIndex, executionProperties, prepared, workerIntervals, recordingProfile);
        if (!preparation) { return preparation; }
        CPUProfileScope timing(recordingProfile, "Initialize pass timing");
        auto& context = *prepared;
        StreamerSubsystem* upload = streamerSubsystem();
        const std::string markerName = passProfileMarkerName(node.name, node.type);
        METALLIC_TRACY_CPU_SCOPE(markerName.c_str());
        const uint32_t markerColor = profiling::nsightColorFromName(node.type);
        const profiling::NsightProfileRange passMarker(
            profiling::NsightDomain::Render,
            markerName.c_str(),
            profiling::NsightCategory::RenderPass,
            node.id,
            markerColor);
        const size_t nodeIndex = lastExecutionStats.nodes.size();
        lastExecutionStats.nodes.push_back({.id = node.id, .name = node.name, .type = node.type,
            .queue = recordingQueue ? recordingQueue->type() : QueueType::Graphics});
        // Timestamp scopes may span the graphics producer/join. Recreate balanced
        // label ranges on each branch so Nsight sees the work and its ancestry
        // on the queue that executes it.
        RenderGraphGPULabels<CommandBuffer> labels(markerName, debugLabelColorFromArgb(markerColor));
        labels.resume(commandBuffer);
        if (parallel) {
            context.parallelRecorder_ = [&](RenderGraphExecutionContext& current,
                const RenderGraphExecutionContext::CommandRecorder& compute,
                const RenderGraphExecutionContext::CommandRecorder& graphics) -> Result<> {
                labels.suspend();
                const auto branch = [&](CommandBuffer& commands,
                    const RenderGraphExecutionContext::CommandRecorder& record) {
                    labels.resume(commands);
                    const Result<> result = record(commands);
                    labels.suspend();
                    return result;
                };
                const Result<> result = parallel(current,
                    [&](CommandBuffer& commands) { return branch(commands, compute); },
                    [&](CommandBuffer& commands) { return branch(commands, graphics); });
                // A failed fork may leave current pointing at an ended producer.
                // Outer RAII scopes must not emit timestamps into that recording.
                if (!result) { activeGpuTimingValid = false; }
                if (result) {
                    labels.resume(current.commandBuffer());
                }
                return result;
            };
        }
        const TimerRef passTimer = beginInterval(commandBuffer);
        if (activeGpuTimingSlot) {
            activeGpuTimingSlot->nodeTimers.push_back(passTimer);
            activeGpuTimingSlot->sectionTimers.emplace_back();
            tracyGpuProfiler.beginZone(activeGpuTimingSlot->profile, markerName);
        }
        context.beginProfile_ = [&, nodeIndex](CommandBuffer& commands, std::string_view name, uint32_t parent) {
            auto& sections = lastExecutionStats.nodes[nodeIndex].sections;
            if (sections.size() >= 256) { lastExecutionStats.profilingOverflow = true; return UINT32_MAX; }
            const uint32_t index = uint32_t(sections.size());
            sections.push_back({.name = std::string(name), .parent = parent,
                .queue = recordingQueue ? recordingQueue->type() : QueueType::Graphics});
            labels.begin(name, debugLabelColorFromArgb(profiling::nsightColorFromName(name)));
            const TimerRef timer = beginInterval(commands);
            if (activeGpuTimingSlot) { activeGpuTimingSlot->sectionTimers[nodeIndex].push_back(timer); }
            return index;
        };
        context.endProfile_ = [&, nodeIndex](CommandBuffer& commands, uint32_t index, RenderGraphCPUInterval interval) {
            auto& section = lastExecutionStats.nodes[nodeIndex].sections[index];
            section.cpuMilliseconds = interval.milliseconds();
            section.cpuInterval = interval;
            if (activeGpuTimingSlot) { endInterval(commands, activeGpuTimingSlot->sectionTimers[nodeIndex][index]); }
            // On fork failure the producer has ended and its labels are already
            // closed; only unwind logical scopes while the pass returns its error.
            labels.end();
        };
        context.cpuProfile_ = [&, nodeIndex](std::span<const RenderGraphProfileSection> samples, uint32_t parent) {
            auto& sections = lastExecutionStats.nodes[nodeIndex].sections;
            if (sections.size() + samples.size() > 256) { lastExecutionStats.profilingOverflow = true; return; }
            const uint32_t base = uint32_t(sections.size());
            for (uint32_t i = 0; i < samples.size(); ++i) {
                auto section = samples[i];
                section.parent = section.parent < i ? base + section.parent : parent;
                section.cpuOnly = true;
                section.gpuTimingAvailable = false;
                section.gpuMilliseconds = 0;
                sections.push_back(std::move(section));
                // Keep indices aligned without allocating a GPU timestamp pair.
                if (activeGpuTimingSlot) { activeGpuTimingSlot->sectionTimers[nodeIndex].push_back({}); }
            }
        };
        context.streamingProfile_ = [&](SceneStreamingProfile sample) { lastExecutionStats.streaming.push_back(std::move(sample)); };
        timing.end();
        setup.end();
        const auto cpuBegin = std::chrono::steady_clock::now();
        const auto featureReservation = firstFeatureReservations.find(node.name);
        const bool firstFeature = featureReservation != firstFeatureReservations.end() && bool(featureReservation->second);
        if (firstFeature) { device->logMemoryBudget("before first external feature"); }
        std::string streamingLog;
        Result<> result;
        if (upload && node.preparedScene) {
            profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::scenePrepareNs);
            auto scope = context.profileScope("Streamer prepare");
            MeshletStreamFrameDesc view;
            view.freezeRasterSnapshot = context.properties().value("benchmarkFreezeStreaming", false);
            view.freezeSourceResidency = context.properties().value("benchmarkFreezeResidency", false);
            view.benchmarkDemandTraversal = context.properties().value("benchmarkDemandTraversal", false);
            view.diagnosticBlasResetEpoch = context.properties().value("benchmarkBlasResetEpoch", 0u);
            view.diagnosticBlasStorageBytes = context.properties().value("benchmarkBlasStorageBytes", 0u);
            result = upload->recordSceneBegin(*node.preparedScene, node.sceneRequirements, context, view, streamingLog);
        }
        const bool sceneReady = !node.preparedScene || node.preparedScene->ready;
        if (result && sceneReady) {
            profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::prepareNs);
            const auto begin = workerIntervals ? RenderGraphLogClock::now() : RenderGraphLogClock::time_point{};
            result = node.pass->prepareExecution(context);
            if (workerIntervals) {
                lastExecutionStats.nodes[nodeIndex].cpuPrepareInterval = RenderGraphCPUInterval{begin, RenderGraphLogClock::now()};
            }
        }
        if (result && sceneReady && upload && node.preparedScene && node.preparedScene->geometry) {
            profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::scenePrepareNs);
            MeshletStreamFrameDesc view;
            node.pass->describeSceneView(context, view);
            result = upload->recordSceneTraversal(*node.preparedScene, context, view,
                [&](std::string_view point) { node.pass->sceneTraversalCheckpoint(context, point); });
        }
        if (result && sceneReady) {
            profiling::SchedulingPhase diagnostic(&profiling::SchedulingMetrics::serialExecuteNs);
            const auto begin = workerIntervals ? RenderGraphLogClock::now() : RenderGraphLogClock::time_point{};
            {
                ScopedShaderDependencyCapture executeCapture(node.shaderDependencies.get());
                result = node.pass->execute(context);
            }
            if (result && outTemporalPublications != nullptr) {
                result = collectTemporalPublications(context.commandBuffer(), context, node, *outTemporalPublications);
            }
            if (workerIntervals) {
                lastExecutionStats.nodes[nodeIndex].cpuExecuteInterval = RenderGraphCPUInterval{begin, RenderGraphLogClock::now()};
            }
        }
        if (result && sceneReady && upload && node.preparedScene) {
            result = upload->recordSceneEnd(*node.preparedScene, context, submitReadback);
        }
        if (firstFeature) {
            firstFeatureReservations.erase(featureReservation);
            device->logMemoryBudget("after first external feature");
        }
        if (!result) {
            const auto& sections = lastExecutionStats.nodes[nodeIndex].sections;
            spdlog::error("[RenderGraph] Pass '{}' ({}) failed in '{}': {}", node.name, node.type,
                sections.empty() ? std::string_view("execute") : std::string_view(sections.back().name), resultToString(result));
            if (!streamingLog.empty()) { spdlog::error("[Streamer] {}", streamingLog); }
        }
        if (result && upload != nullptr) {
            auto scope = context.profileScope("Upload flush");
            result = upload->flush(context.commandBuffer());
        }
        lastExecutionStats.preparationTaskCount += context.preparationTaskCount_;
        const RenderGraphCPUInterval interval{cpuBegin, RenderGraphLogClock::now()};
        lastExecutionStats.nodes[nodeIndex].cpuMilliseconds = interval.milliseconds();
        lastExecutionStats.nodes[nodeIndex].cpuInterval = interval;
        if (activeGpuTimingSlot) { tracyGpuProfiler.endZone(activeGpuTimingSlot->profile); }
        if (result) { endInterval(context.commandBuffer(), passTimer); }
        labels.suspend();
        if (result && debugObserver && !context.debugAfterPassPublished_) { context.debugCheckpoint("AfterPass"); }
        if (context.executionCapture_) { context.executionCapture_->recorded = result.has_value(); }
        return result;
    }
};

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
    if (auto result = impl_->graphHistoryResources.initialize(device, std::max(2u, requestedFrameSlots)); !result) {
        log = resultMessage("RenderGraph history initialization", result);
        impl_->isCompiled = false;
        return result;
    }

    impl_->firstFeatureReservations.clear();
    device.logMemoryBudget("graph load / previous work complete");
    MemoryBudgetReservation graphReservation;
    std::unordered_map<std::string, MemoryBudgetReservation> featureReservations;
    const auto budgetPolicy = device.memoryBudget().policy;
    Result<> budgetResult = device.reserveMemoryBudget(budgetPolicy.graphReserveBytes).transform([&](auto rhiValue) { graphReservation = std::move(rhiValue); });
    for (const auto& passName : activeGraph.executionOrder) {
        const auto* node = graph.findNode(passName);
        if (budgetResult && node && mergeRenderGraphProperties(node->properties, node->runtimeProperties).value("enabled", true) &&
                (node->type == "StreamlineDLSSSRPass" || node->type == "StreamlineDLSSRRPass" || node->type == "DLSSNRPass")) {
            budgetResult = device.reserveMemoryBudget(budgetPolicy.externalFeatureReserveBytes).transform([&](auto rhiValue) { featureReservations[node->name] = std::move(rhiValue); });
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

    impl_->executionList.clear();
    impl_->textureMemory = {};
    impl_->bufferMemory = {};
    impl_->resources.clear();
    impl_->inputAliases.clear();
    impl_->resourceRegistry.reset();
    impl_->bindlessLeases.clear();
    impl_->isCompiled = false;
    device.logMemoryBudget("graph load / previous graph resources released");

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
        for (const RenderGraphField& field : node.reflection.fields()) {
            if (!field.isTemporal() || !field.temporal.graphOwnedHistory) { continue; }
            if (field.temporal.access == RenderGraphTemporalAccess::ReadPrevious &&
                !impl_->graphHistoryResources.isValidFrameOffset(field.temporal.frameOffset)) {
                log = "RenderGraph compile failed: temporal field '" +
                    makeRenderGraphFieldName(node.name, field.name) + "' frameOffset " +
                    std::to_string(field.temporal.frameOffset) + " is out of range for " +
                    std::to_string(impl_->graphHistoryResources.slotCount()) + " graph history slots";
                return makeError(Error::InvalidArgument);
            }
        }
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
    const std::array<uint64_t, 5> sceneStamp = currentScene != nullptr
        ? std::array<uint64_t, 5>{currentScene->resourceIdentity(), currentScene->contentRevision(),
            currentScene->sceneGraph().structuralRevision(), currentScene->transformRevision(),
            currentScene->visibilityRevision()}
        : std::array<uint64_t, 5>{};
    const bool requiresCompletedFrame = std::any_of(impl_->executionList.begin(), impl_->executionList.end(),
        [](const Impl::CompiledNode& node) { return !node.pass->supportsExternalFrameOverlap(); });
    if (requiresCompletedFrame || sceneStamp != impl_->recordedSceneStamp || impl_->hasSubmittedWork) {
        const profiling::NsightProfileRange waitMarker(profiling::NsightDomain::Render,
            "Wait Graph Resources", profiling::NsightCategory::RenderGraph);
        Result<> result = impl_->waitForSubmittedWork(UINT64_MAX);
        if (!result) {
            return result;
        }
    }
    impl_->recordedSceneStamp = sceneStamp;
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
    const std::array<uint64_t, 5> sceneStamp = scene != nullptr
        ? std::array<uint64_t, 5>{scene->resourceIdentity(), scene->contentRevision(),
            scene->sceneGraph().structuralRevision(), scene->transformRevision(), scene->visibilityRevision()}
        : std::array<uint64_t, 5>{};
    preflightDetail.next("Check frame overlap contracts");
    // Evaluate each dynamic contract once; diagnostics use the same result.
    std::vector<std::string> overlapBlockingPasses;
    for (const auto& node : impl_->executionList) {
        if (!node.pass->supportsFrameOverlap()) { overlapBlockingPasses.push_back(node.name); }
    }
    const uint32_t drainReasonMask = (!overlapBlockingPasses.empty() ? 1u : 0u) |
        (sceneStamp != impl_->recordedSceneStamp ? 2u : 0u);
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
    impl_->recordedSceneStamp = sceneStamp;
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
    result = impl_->subsystemHost->beginFrame(frameIndex, slot.frame.slotIndex(),
        desc.historyResources, log, &slot.frame, subsystemProfile);
    if (!result) { return abort(result); }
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
    result = impl_->buildAccessPlan(accessQueues, &providerPlan, providerQueues);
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
                const bool crossesUnsharedQueue = exclusiveOwnership && unitQueue != nullptr &&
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
    const std::string key(fullName);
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
    const auto slot = impl_->resources.find(std::string(fullName));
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

struct RenderGraphPreviewRenderer::Impl {
    Impl() : executor(subsystemHost, world) {}

    ~Impl()
    {
        if (device != nullptr) {
            (void)device->waitIdle();
        }
        if (commandPool != nullptr) {
            (void)commandPool->reset();
        }
        (void)frameContext.reset();
        (void)submissions.reset();
    }

    std::unique_ptr<Device> ownedDevice;
    Device* device = nullptr;
    Queue* graphicsQueue = nullptr;
    std::unique_ptr<CommandPool> commandPool;
    std::unique_ptr<CommandBuffer> commandBuffer;
    QueueSubmissionTracker submissions;
    RenderFrameContext frameContext;
    std::unique_ptr<Buffer> readbackBuffer;
    RenderSubsystemHost subsystemHost;
    RenderWorld world;
    RenderGraphExecutor executor;
    HistoryResourceManager historyResources;
    std::vector<uint32_t> pixels;
    std::vector<std::byte> rawReadback;
    Format rawFormat = Format::Unknown;
    bool rawReadbackEnabled = false;
    bool enableStreamline = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t readbackWidth = 0;
    uint32_t readbackHeight = 0;
    uint32_t readbackTexelByteSize = 0;
    uint64_t historyFrameIndex = 0;
    uint32_t recordingWorkerLimit = 0;
    std::string lastLog;

    Result<> finishOffscreenFrame()
    {
        if (!enableStreamline) { return {}; }
        // Preview owns no swapchain. Its completed evaluations still need the
        // common plugin's per-frame bookkeeping and tagged-resource retirement.
        auto result = vulkan::notifyStreamlineOffscreenFrame();
        if (!result) { lastLog = resultMessage("Streamline offscreen frame completion", result); }
        return result;
    }

    Result<> ensureReadback(uint32_t newWidth, uint32_t newHeight, uint32_t texelByteSize)
    {
        if (device == nullptr || newWidth == 0 || newHeight == 0 || texelByteSize == 0) {
            return makeError(Error::InvalidArgument);
        }
        const uint32_t allocationTexelByteSize = std::max(texelByteSize, 4u);
        if (readbackBuffer != nullptr &&
            readbackWidth == newWidth &&
            readbackHeight == newHeight &&
            readbackTexelByteSize == allocationTexelByteSize) {
            return {};
        }
        readbackBuffer.reset();
        const uint64_t byteSize =
            static_cast<uint64_t>(newWidth) *
            static_cast<uint64_t>(newHeight) *
            allocationTexelByteSize;
        Result<> result = device->createBuffer(BufferDesc{
                .size = byteSize,
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
            }).transform([&](auto rhiValue) { readbackBuffer = std::move(rhiValue); });
        if (!result) {
            return result;
        }
        readbackWidth = newWidth;
        readbackHeight = newHeight;
        readbackTexelByteSize = allocationTexelByteSize;
        pixels.resize(static_cast<size_t>(newWidth) * static_cast<size_t>(newHeight));
        return {};
    }
};

RenderGraphPreviewRenderer::RenderGraphPreviewRenderer()
    : impl_(std::make_unique<Impl>())
{
}

RenderGraphPreviewRenderer::~RenderGraphPreviewRenderer() = default;
RenderGraphPreviewRenderer::RenderGraphPreviewRenderer(RenderGraphPreviewRenderer&&) noexcept = default;
RenderGraphPreviewRenderer& RenderGraphPreviewRenderer::operator=(RenderGraphPreviewRenderer&&) noexcept = default;

void RenderGraphPreviewRenderer::setRecordingWorkerLimit(uint32_t limit)
{
    impl_->recordingWorkerLimit = limit;
}

void RenderGraphPreviewRenderer::setEnvironment(EnvironmentSettings environment)
{
    impl_->world.setEnvironment(std::move(environment));
}

bool RenderGraphPreviewRenderer::setLighting(scene::LightingSettings lighting)
{
    return impl_->world.setLighting(std::move(lighting));
}

bool RenderGraphPreviewRenderer::setWorldEnvironment(environment::WorldEnvironment environment)
{
    return impl_->world.setWorldEnvironment(std::move(environment));
}

void RenderGraphPreviewRenderer::setDebugObserver(IRenderDebugObserver* observer)
{
    impl_->executor.setDebugObserver(observer);
}

void RenderGraphPreviewRenderer::bindRuntimeScene(const scene::Scene* scene)
{
    impl_->executor.bindRuntimeScene(scene);
}

void RenderGraphPreviewRenderer::bindRenderView(RenderView* view)
{
    impl_->executor.bindRenderView(view);
}

RenderSubsystemHost* RenderGraphPreviewRenderer::subsystemHost()
{
    return &impl_->subsystemHost;
}

Device* RenderGraphPreviewRenderer::device() const
{
    return impl_->device;
}

const RenderSubsystemHost* RenderGraphPreviewRenderer::subsystemHost() const
{
    return &impl_->subsystemHost;
}

const RenderGraphExecutionStats& RenderGraphPreviewRenderer::executionStats() const
{
    return impl_->executor.executionStats();
}

DeviceDesc RenderGraphPreviewRenderer::defaultDeviceDesc(bool enableValidation, bool enableRayQuery, bool enableAftermath,
    bool enableSynchronizationValidation, ValidationSink validationSink, bool enableStreamline)
{
    return DeviceDesc{
        .applicationName = "Metallic RenderGraph Preview",
        .enableValidation = enableValidation,
        .enableSynchronizationValidation = enableSynchronizationValidation,
        .enableBindlessDescriptorHeap = true,
        .enableShaderObject = true,
        .enableMeshShader = true,
        .enableTaskShader = true,
        .enableTaskShaderSubgroupBallot = true,
        .enableGeometryShader = true,
        .enableSubgroupSizeControl = true,
        .enableComputeFullSubgroups = true,
        .preferredTaskSubgroupSize = 32,
        .enableRayTracingAccelerationStructure = enableRayQuery,
        .enableRayQuery = enableRayQuery,
        .enableRayTracingPipeline = enableRayQuery,
        .enableRayTracingInvocationReorder = enableRayQuery,
        .enableClusterAccelerationStructure = enableRayQuery,
        .validationSink = validationSink,
        .enableAsyncCompute = true,
        .enableStreamline = enableStreamline,
        .enableAftermath = enableAftermath,
    };
}

Result<> RenderGraphPreviewRenderer::initialize(bool enableValidation, bool enableRayQuery, bool enableAftermath,
    bool enableSynchronizationValidation, ValidationSink validationSink, bool enableStreamline)
{
    Result<> result = createDevice(defaultDeviceDesc(enableValidation, enableRayQuery, enableAftermath,
            enableSynchronizationValidation, validationSink, enableStreamline))
        .transform([&](auto rhiValue) {
            impl_->ownedDevice = std::move(rhiValue);
            impl_->device = impl_->ownedDevice.get();
        });
    if (!result) {
        return result;
    }

    return initializeWithDevice(*impl_->device, enableStreamline);
}

Result<> RenderGraphPreviewRenderer::initializeWithDevice(Device& externalDevice, bool enableStreamline)
{
    if (impl_->ownedDevice.get() != &externalDevice) {
        impl_->ownedDevice.reset();
        impl_->device = &externalDevice;
    }

    impl_->enableStreamline = enableStreamline;
    impl_->graphicsQueue = impl_->device->getQueue(QueueType::Graphics);
    if (impl_->graphicsQueue == nullptr) {
        return makeError(Error::Unsupported);
    }

    Result<> result = impl_->device->createCommandPool(*impl_->graphicsQueue).transform([&](auto rhiValue) { impl_->commandPool = std::move(rhiValue); });
    if (!result) {
        return result;
    }
    result = impl_->commandPool->createCommandBuffer().transform([&](auto rhiValue) { impl_->commandBuffer = std::move(rhiValue); });
    if (!result) {
        return result;
    }
    result = impl_->historyResources.initialize(*impl_->device);
    if (!result) {
        return result;
    }
    return impl_->submissions.initialize(*impl_->device, *impl_->graphicsQueue);
}

Result<> RenderGraphPreviewRenderer::render(RenderGraph& graph, uint32_t newWidth, uint32_t newHeight)
{
    return render(graph, newWidth, newHeight, graph.firstOutputName());
}

Result<> RenderGraphPreviewRenderer::render(
    RenderGraph& graph,
    uint32_t newWidth,
    uint32_t newHeight,
    std::string_view outputName, bool readback)
{
    profiling::CPUPhase phase("preview.preflight");
    if (impl_->device == nullptr ||
        impl_->graphicsQueue == nullptr ||
        impl_->commandPool == nullptr ||
        impl_->commandBuffer == nullptr ||
        newWidth == 0 ||
        newHeight == 0) {
        return makeError(Error::InvalidArgument);
    }

    const std::string resolvedOutputName = outputName.empty()
        ? graph.firstOutputName()
        : std::string(outputName);
    if (resolvedOutputName.empty()) {
        impl_->lastLog = "RenderGraph preview output resource is missing";
        return makeError(Error::InvalidArgument);
    }

    phase.next("preview.previousReadbackWait");
    Result<> result = impl_->frameContext.wait();
    if (!result) {
        return result;
    }

    phase.next("preview.compileCheck");
    const bool outputCompiled = impl_->executor.compiled() &&
        impl_->executor.isExportedOutput(resolvedOutputName);
    const bool needsCompile =
        graph.dirty() ||
        !impl_->executor.compiled() ||
        impl_->executor.width() != newWidth ||
        impl_->executor.height() != newHeight ||
        !outputCompiled;
    if (needsCompile) {
        phase.next("preview.compile");
        result = impl_->device->waitIdle();
        if (!result) {
            return result;
        }
        impl_->historyResources.invalidateAll();
        impl_->historyFrameIndex = 0;
        RenderGraphCompileOptions options;
        options.extraOutputs.push_back(resolvedOutputName);
        options.enablePreviewOutputAccess = true;
        const char* aliasing = std::getenv("METALLIC_RENDER_GRAPH_TEXTURE_ALIASING");
        options.enableTextureAliasing = aliasing != nullptr && std::string_view(aliasing) == "1";
        const char* bufferAliasing = std::getenv("METALLIC_RENDER_GRAPH_BUFFER_ALIASING");
        options.enableBufferAliasing = bufferAliasing != nullptr && std::string_view(bufferAliasing) == "1";
        result = impl_->executor.compile(
            *impl_->device,
            graph,
            newWidth,
            newHeight,
            options,
            impl_->lastLog);
        if (!result) {
            return result;
        }
        graph.clearDirty();
    } else {
        phase.next("preview.syncProperties");
        impl_->executor.syncRuntimeProperties(graph);
    }

    phase.next("preview.outputCheck");
    RenderGraphResource* output = impl_->executor.outputResource(resolvedOutputName);
    if (output == nullptr) {
        impl_->lastLog = std::string("RenderGraph preview output resource is missing '") + resolvedOutputName + "'";
        return makeError(Error::InvalidArgument);
    }
    if (output->type != RenderGraphResourceType::Texture2D || output->texture == nullptr ||
        output->desc.type != TextureType::Texture2D || output->desc.layerCount != 1) {
        impl_->lastLog = std::string("RenderGraph preview output is not a Texture2D '") + resolvedOutputName + "'";
        return makeError(Error::InvalidArgument);
    }
    const uint32_t outputWidth = output->desc.width;
    const uint32_t outputHeight = output->desc.height;
    const uint32_t outputTexelByteSize = previewReadbackTexelByteSize(output->desc.format);
    if (outputWidth == 0 || outputHeight == 0 || outputTexelByteSize == 0) {
        impl_->lastLog =
            std::string("RenderGraph preview output has an unsupported readback format '") +
            resolvedOutputName + "'";
        return makeError(Error::Unsupported);
    }

    if (!readback) {
        ++impl_->historyFrameIndex;
        phase.next("preview.execute");
        result = impl_->executor.execute(RenderGraphSubmitDesc{.graphicsQueue = impl_->graphicsQueue,
            .computeQueue = impl_->device->getQueue(QueueType::Compute), .historyResources = &impl_->historyResources,
            .recordingWorkerLimit = impl_->recordingWorkerLimit});
        phase.next("preview.waitAndCollect");
        if (result) { result = impl_->executor.waitForSubmittedWork(); }
        if (result) { result = impl_->finishOffscreenFrame(); }
        phase.next("preview.finish");
        impl_->pixels.clear();
        impl_->rawReadback.clear();
        impl_->rawFormat = Format::Unknown;
        impl_->width = outputWidth;
        impl_->height = outputHeight;
        return result;
    }
    phase.next("preview.readbackSetup");
    result = impl_->ensureReadback(outputWidth, outputHeight, outputTexelByteSize);
    if (!result) {
        return result;
    }

    impl_->pixels.resize(static_cast<size_t>(outputWidth) * outputHeight);
    result = impl_->frameContext.begin(impl_->historyFrameIndex);
    if (!result) {
        return result;
    }
    struct RecordingScope {
        Impl& impl;
        RenderGraph& graph;
        ~RecordingScope()
        {
            if (impl.frameContext.recording()) {
                (void)impl.commandPool->reset();
                impl.frameContext.cancel();
                impl.historyResources.invalidateAll();
                graph.markDirty();
            }
        }
    } recordingScope{*impl_, graph};
    result = impl_->commandPool->reset();
    if (!result) {
        return result;
    }
    result = impl_->commandBuffer->begin(impl_->frameContext.submissionContext());
    if (!result) {
        return result;
    }

    ++impl_->historyFrameIndex;
    phase.next("preview.execute");
    result = impl_->executor.execute(RenderGraphSubmitDesc{.graphicsQueue = impl_->graphicsQueue,
        .computeQueue = impl_->device->getQueue(QueueType::Compute), .historyResources = &impl_->historyResources,
        .recordingWorkerLimit = impl_->recordingWorkerLimit});
    if (!result) {
        return result;
    }

    phase.next("preview.readbackRecord");
    if (impl_->readbackBuffer == nullptr) {
        impl_->lastLog = std::string("RenderGraph preview output resource is missing '") + resolvedOutputName + "'";
        return makeError(Error::InvalidArgument);
    }
    result = impl_->executor.transitionOutput(
        *impl_->commandBuffer,
        resolvedOutputName,
        ResourceState::TransferSource);
    if (!result) {
        return result;
    }
    if (auto commandResult = (impl_->readbackBuffer.get())->slice().and_then([&](const auto& bufferSlice) { return impl_->commandBuffer->copyTextureToBuffer(BufferTextureRegion{
        .texture = output->texture,
        .buffer = bufferSlice,
        .width = outputWidth,
        .height = outputHeight,
        .depth = 1,
        .mipLevel = 0,
        .baseLayer = 0,
    }); }); !commandResult) { return commandResult; }

    result = impl_->commandBuffer->end();
    if (!result) {
        return result;
    }

    CommandBuffer* commandBuffers[] = {impl_->commandBuffer.get()};
    phase.next("preview.readbackSubmit");
    result = impl_->submissions.submit(QueueSubmitDesc{
        .commandBuffers = {commandBuffers, 1},
    }, impl_->frameContext);
    if (!result) {
        return result;
    }
    phase.next("preview.readbackWait");
    result = impl_->frameContext.wait();
    if (!result) {
        return result;
    }
    result = impl_->finishOffscreenFrame();
    if (!result) { return result; }

    phase.next("preview.readbackConvert");
    impl_->readbackBuffer->invalidate();
    void* mapped = impl_->readbackBuffer->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    const size_t pixelCount = static_cast<size_t>(outputWidth) * static_cast<size_t>(outputHeight);
    const auto* bytes = static_cast<const std::byte*>(mapped);
    if (impl_->rawReadbackEnabled) {
        impl_->rawReadback.assign(bytes, bytes + pixelCount * outputTexelByteSize);
        impl_->rawFormat = output->desc.format;
    }
    if (!convertPreviewReadback(output->desc.format, mapped, pixelCount, impl_->pixels)) {
        impl_->readbackBuffer->unmap();
        impl_->lastLog =
            std::string("RenderGraph preview could not convert output readback '") +
            resolvedOutputName + "'";
        return makeError(Error::Unsupported);
    }
    impl_->readbackBuffer->unmap();

    impl_->width = outputWidth;
    impl_->height = outputHeight;
    return {};
}

Result<> RenderGraphPreviewRenderer::readbackOutput(
    std::string_view outputName,
    std::vector<std::byte>& outBytes,
    Format* outFormat)
{
    std::vector<std::vector<std::byte>> batchBytes;
    std::vector<Format> batchFormats;
    Result<> result = readbackOutputs(
        std::span<const std::string_view>(&outputName, 1),
        batchBytes,
        outFormat != nullptr ? &batchFormats : nullptr);
    if (!result) {
        return result;
    }
    outBytes = std::move(batchBytes[0]);
    if (outFormat != nullptr) {
        *outFormat = batchFormats[0];
    }
    return {};
}

Result<> RenderGraphPreviewRenderer::readbackOutputs(
    std::span<const std::string_view> outputNames,
    std::vector<std::vector<std::byte>>& outBytes,
    std::vector<Format>* outFormats)
{
    outBytes.clear();
    if (outFormats != nullptr) {
        outFormats->clear();
    }
    if (outputNames.empty()) {
        return {};
    }
    if (impl_->device == nullptr ||
        impl_->graphicsQueue == nullptr ||
        impl_->commandPool == nullptr ||
        impl_->commandBuffer == nullptr ||
        !impl_->executor.compiled()) {
        return makeError(Error::InvalidArgument);
    }

    Result<> result = impl_->frameContext.wait();
    if (!result) {
        return result;
    }

    struct Target {
        std::string name;
        RenderGraphResource* resource = nullptr;
        uint64_t offset = 0;
        uint64_t byteSize = 0;
    };
    std::vector<Target> targets;
    targets.reserve(outputNames.size());
    uint64_t totalBytes = 0;
    for (const std::string_view outputName : outputNames) {
        if (outputName.empty()) {
            impl_->lastLog = "RenderGraph preview readback output name is empty";
            return makeError(Error::InvalidArgument);
        }
        std::string name(outputName);
        RenderGraphResource* output = impl_->executor.outputResource(name);
        if (output == nullptr) {
            impl_->lastLog = std::string("RenderGraph preview output resource is missing '") + name + "'";
            return makeError(Error::InvalidArgument);
        }
        if (output->type != RenderGraphResourceType::Texture2D || output->texture == nullptr ||
            output->desc.type != TextureType::Texture2D || output->desc.layerCount != 1) {
            impl_->lastLog = std::string("RenderGraph preview output is not a Texture2D '") + name + "'";
            return makeError(Error::InvalidArgument);
        }
        const uint32_t texelByteSize = previewReadbackTexelByteSize(output->desc.format);
        if (output->desc.width == 0 || output->desc.height == 0 || texelByteSize == 0) {
            impl_->lastLog = std::string("RenderGraph preview output has an unsupported readback format '") + name + "'";
            return makeError(Error::Unsupported);
        }
        totalBytes = (totalBytes + 15u) & ~uint64_t(15u);
        const uint64_t byteSize =
            static_cast<uint64_t>(output->desc.width) *
            static_cast<uint64_t>(output->desc.height) *
            static_cast<uint64_t>(texelByteSize);
        targets.push_back(Target{
            .name = std::move(name),
            .resource = output,
            .offset = totalBytes,
            .byteSize = byteSize,
        });
        totalBytes += byteSize;
    }

    std::unique_ptr<Buffer> staging;
    result = impl_->device->createBuffer(BufferDesc{
            .size = totalBytes,
            .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback,
        }).transform([&](auto rhiValue) { staging = std::move(rhiValue); });
    if (!result) {
        return result;
    }

    result = impl_->frameContext.begin(impl_->historyFrameIndex);
    if (!result) {
        return result;
    }
    struct ReadbackRecordingScope {
        Impl& impl;
        ~ReadbackRecordingScope()
        {
            if (impl.frameContext.recording()) {
                (void)impl.commandPool->reset();
                impl.frameContext.cancel();
            }
        }
    } recordingScope{*impl_};

    result = impl_->commandPool->reset();
    if (!result) {
        return result;
    }
    result = impl_->commandBuffer->begin(impl_->frameContext.submissionContext());
    if (!result) {
        return result;
    }

    for (const Target& target : targets) {
        result = impl_->executor.transitionOutput(
            *impl_->commandBuffer,
            target.name,
            ResourceState::TransferSource);
        if (!result) {
            return result;
        }
        result = staging->slice({target.offset, target.byteSize}).and_then([&](const auto& bufferSlice) {
            return impl_->commandBuffer->copyTextureToBuffer(BufferTextureRegion{
                .texture = target.resource->texture,
                .buffer = bufferSlice,
                .width = target.resource->desc.width,
                .height = target.resource->desc.height,
                .depth = 1,
                .mipLevel = 0,
                .baseLayer = 0,
            });
        });
        if (!result) {
            return result;
        }
    }

    result = impl_->commandBuffer->end();
    if (!result) {
        return result;
    }

    CommandBuffer* commandBuffers[] = {impl_->commandBuffer.get()};
    result = impl_->submissions.submit(QueueSubmitDesc{
        .commandBuffers = {commandBuffers, 1},
    }, impl_->frameContext);
    if (!result) {
        return result;
    }
    result = impl_->frameContext.wait();
    if (!result) {
        return result;
    }

    staging->invalidate();
    void* mapped = staging->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    const auto* base = static_cast<const std::byte*>(mapped);
    outBytes.resize(targets.size());
    if (outFormats != nullptr) {
        outFormats->resize(targets.size());
    }
    for (size_t index = 0; index < targets.size(); ++index) {
        const Target& target = targets[index];
        outBytes[index].assign(base + target.offset, base + target.offset + target.byteSize);
        if (outFormats != nullptr) {
            (*outFormats)[index] = target.resource->desc.format;
        }
    }
    staging->unmap();
    return {};
}
Result<std::vector<RenderGraphExecutionStats>> RenderGraphPreviewRenderer::collectCompletedGpuExecutionStats()
{
    return impl_->executor.collectCompletedGpuExecutionStats();
}

void RenderGraphPreviewRenderer::setExecutionCaptureEnabled(bool enabled)
{
    impl_->executor.setExecutionCaptureEnabled(enabled);
}

std::shared_ptr<const RenderGraphExecutionSnapshot> RenderGraphPreviewRenderer::executionSnapshot() const
{
    return impl_->executor.executionSnapshot();
}

const std::vector<uint32_t>& RenderGraphPreviewRenderer::pixels() const
{
    return impl_->pixels;
}

const std::vector<std::byte>& RenderGraphPreviewRenderer::readbackBytes() const
{
    return impl_->rawReadback;
}

Format RenderGraphPreviewRenderer::readbackFormat() const
{
    return impl_->rawFormat;
}

void RenderGraphPreviewRenderer::setRawReadbackEnabled(bool enabled)
{
    impl_->rawReadbackEnabled = enabled;
    impl_->rawReadback.clear();
    impl_->rawFormat = Format::Unknown;
}

uint32_t RenderGraphPreviewRenderer::width() const
{
    return impl_->width;
}

uint32_t RenderGraphPreviewRenderer::height() const
{
    return impl_->height;
}

const std::string& RenderGraphPreviewRenderer::lastLog() const
{
    return impl_->lastLog;
}

} // namespace metallic::render
