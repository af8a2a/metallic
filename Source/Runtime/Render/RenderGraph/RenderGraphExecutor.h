#pragma once

#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/RenderGraph/RenderGraphNode.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutionSnapshot.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Profiling/SchedulingDiagnostics.h"
#include "Runtime/Render/Streamer/StreamingUploads.h"
#include "Runtime/Scene/SceneEnvironment.h"
#include "Runtime/Scene/SceneLoad.h"

namespace metallic::scene {
struct LightingSettings;
}

namespace metallic::environment {
struct WorldEnvironment;
}

namespace metallic::render {

using EnvironmentSettings = scene::EnvironmentSettings;
struct RenderGraphSubmitDesc {
    Queue* graphicsQueue = nullptr;
    Queue* computeQueue = nullptr;
    Queue* copyQueue = nullptr;
    HistoryResourceManager* historyResources = nullptr;
    // Dependencies supplied by the caller, retained until this graph completes.
    std::span<const GPUCompletionPoint> waitCompletions;
    uint64_t slotWaitTimeoutNanoseconds = UINT64_MAX;
    // 0 uses up to eight TaskSystem workers; 1 records inline. A queue change
    // starts a batch. Pipelining requires every pass's explicit safety contract.
    uint32_t recordingWorkerLimit = 0;
    uint32_t recordingBatchWorkload = 8;
    // Pure preparation uses the same worker limit, with independent CPU batches.
    uint32_t preparationBatchWorkload = 1;
    FrameSubmissionMode submissionMode = FrameSubmissionMode::Pipelined;
    // CPU attribution only; can also be enabled process-wide by
    // METALLIC_RENDER_SCHEDULING_DIAGNOSTICS=1. No diagnostic clocks run while disabled.
    bool schedulingDiagnostics = false;
    // Publish worker intervals and CPU timeline detail for pass recording.
    bool captureWorkerIntervals = false;
};

struct RenderGraphCompileOptions {
    std::vector<std::string> extraOutputs;
    bool enablePreviewOutputAccess = false;
    // Opt-in; only audited transient textures with disjoint GPU lifetimes alias.
    bool enableTextureAliasing = false;
    // Independent opt-in; host buffers and exported/persistent resources never alias.
    bool enableBufferAliasing = false;
    // Allocate capture-capable resources without attaching a per-frame observer.
    // Pins intermediate lifetimes; takes precedence over memory aliasing.
    bool enableDebugReadback = false;
    DisplayOutputParameters displayOutput;
    // Cross-frame physical version pool policy. MinimizeMemory is the default;
    // MaximizeOverlap allocates extra backings within versionPoolBudgetBytes.
    RenderGraphMemoryPolicy memoryPolicy = RenderGraphMemoryPolicy::MinimizeMemory;
    uint32_t maxFramesInFlight = 2;
    uint64_t versionPoolBudgetBytes = 0;
    uint32_t maxPhysicalVersionsPerResource = 2;
};

struct RenderGraphNodeExecutionStat {
    uint32_t id = 0;
    std::string name;
    std::string type;
    double cpuMilliseconds = 0.0;
    double gpuMilliseconds = 0.0;
    bool gpuTimingAvailable = false;
    QueueType queue = QueueType::Graphics;
    std::vector<RenderGraphProfileSection> sections;
    // The aggregate CPU interval is contiguous only for serial passes.
    std::optional<RenderGraphCPUInterval> cpuInterval;
    std::optional<RenderGraphCPUInterval> cpuPrepareInterval, cpuExecuteInterval;
    std::optional<uint64_t> cpuWorkerThreadId;
};

struct RenderGraphExecutionStats {
    uint32_t asyncComputeBranches = 0;
    uint64_t executionId = 0;
    uint64_t graphGeneration = 0;
    double cpuMilliseconds = 0.0;
    double gpuMilliseconds = 0.0;
    bool gpuTimingAvailable = false;
    std::vector<RenderGraphNodeExecutionStat> nodes;
    std::vector<SceneStreamingProfile> streaming;
    bool profilingOverflow = false;
    // Resolved GPU timestamp intervals per queue (0=Graphics, 1=Compute, 2=Copy).
    std::array<uint32_t, 3> gpuTimingIntervalsUsed{};
    std::vector<RenderGraphProfileSection> preparation;
    std::vector<RenderGraphProfileSection> recordingBoundaries;
    std::vector<RenderGraphProfileSection> subsystems;
    std::vector<std::string> overlapBlockingPasses;
    uint32_t drainReasonMask = 0; // 1: pass contract, 2: scene revision; legacy bit 4 no longer drains
    uint32_t externalCompletionCount = 0; // Unfinished external consumers carried as GPU dependencies
    uint32_t recordingBatchCount = 0;
    uint32_t parallelRecordedPassCount = 0;
    uint32_t recordingTaskCount = 0;
    std::vector<RenderGraphWorkerInterval> workerIntervals;
    uint32_t preparationTaskCount = 0;
    bool pipelinedSubmission = false;
    uint32_t submittedBatchCount = 0;
    uint32_t batchesSubmittedWhileRecording = 0;
    std::vector<std::string> submissionBlockingPasses;
    profiling::SchedulingMetrics scheduling;
    RenderGraphTextureMemoryStats textureMemory;
    RenderGraphBufferMemoryStats bufferMemory;
    bool crossFrameResourceScheduled = false;
    RenderGraphMemoryPolicy memoryPolicy = RenderGraphMemoryPolicy::MinimizeMemory;
    uint32_t maxFramesInFlight = 2;
    uint32_t crossFrameWaitCount = 0;
    uint32_t extraVersionCount = 0;
    uint64_t extraVersionBytes = 0;
    uint64_t graphManagedVramBytes = 0;
    uint64_t peakManagedVramBytes = 0;
    uint64_t providerManagedVramBytes = 0;
    uint64_t historyManagedVramBytes = 0;
    uint64_t deviceTrackedVramBytes = 0;
    uint64_t peakDeviceTrackedVramBytes = 0;
    uint64_t driverDeviceVramBytes = 0;
    uint64_t peakDriverDeviceVramBytes = 0;
    bool driverDeviceVramAvailable = false;
    std::vector<std::string> conservativeFallbackReasons;
};

struct ShaderHotReloadPlan {
    std::vector<std::string> changedFiles;
    uint64_t graphGeneration = 0;
    size_t affectedPassCount = 0;
    size_t affectedSubsystemCount = 0;
    std::vector<RecordedHotReloadShaderRequest> affectedRequests;
    std::vector<RecordedHotReloadShaderRequest> unchangedStageRequests;
    std::vector<RecordedHotReloadPipelineTemplate> affectedPipelines;
};

class RenderGraphExecutor {
public:
    RenderGraphExecutor();
    RenderGraphExecutor(RenderSubsystemHost& subsystemHost, RenderWorld& world);
    ~RenderGraphExecutor();

    RenderGraphExecutor(RenderGraphExecutor&&) noexcept;
    RenderGraphExecutor& operator=(RenderGraphExecutor&&) noexcept;

    RenderGraphExecutor(const RenderGraphExecutor&) = delete;
    RenderGraphExecutor& operator=(const RenderGraphExecutor&) = delete;

    // width/height specify presentation size. A bound or graph-owned RenderView
    // supplies a fixed extent or follows presentation in adaptive mode;
    // graphs without a view use these defaults.
    Result<> compile(
        Device& device,
        const RenderGraph& graph,
        uint32_t width,
        uint32_t height,
        std::string& log);
    Result<> compile(
        Device& device,
        const RenderGraph& graph,
        uint32_t width,
        uint32_t height,
        const RenderGraphCompileOptions& options,
        std::string& log);
    // Call between frames, with no recorded-but-unsubmitted command buffers that
    // reference this graph. On failure the current passes and resources stay valid.
    Result<> reloadShaders(std::string& log);
    Result<> reloadShaders(std::span<const std::string> changedFiles, std::string& log);
    // Two-phase non-blocking hot reload: plan on the main thread (<1 ms),
    // precompile Slang + Vulkan PSOs on a background thread (no VkQueue use),
    // then atomically swap only dirty passes on the main thread.
    [[nodiscard]] ShaderHotReloadPlan planShaderHotReload(std::span<const std::string> changedFiles) const;
    [[nodiscard]] static Result<PreparedHotReloadArtifacts> precompileShaderHotReload(
        Device& device, const ShaderHotReloadPlan& plan, std::string& log);
    Result<> applyShaderHotReload(PreparedHotReloadArtifacts&& prepared, std::string& log);
    Result<> execute(CommandBuffer& commandBuffer, HistoryResourceManager* historyResources = nullptr);
    Result<> execute(const RenderGraphSubmitDesc& desc);
    GPUCompletionPoint lastSubmittedCompletion() const;
    Result<> waitForSubmittedWork(uint64_t timeoutNanoseconds = UINT64_MAX);
    void bindRuntimeScene(const scene::Scene* scene);
    void bindRenderWorld(RenderWorld* world);
    // One view per executor; separate viewports/executors retain independent history.
    // Resolution changes require compile() before the next execution.
    void bindRenderView(RenderView* view);
    RenderView* renderView();
    RenderSubsystemHost* subsystemHost();
    const RenderSubsystemHost* subsystemHost() const;
    Result<> beginSceneResourcePreparation(
        Device& device,
        const RenderGraphProperties& properties,
        const scene::Scene& scene,
        std::string& log,
        const RenderGraph* graph = nullptr);
    [[nodiscard]] Result<bool> pumpSceneResourcePreparation(
        const scene::Scene& scene,
        double budgetMilliseconds,
        scene::SceneLoadProgress& progress,
        std::string& log);
    void cancelSceneResourcePreparation();
    void acceptSceneResourcePreparation();
    bool syncProperties(const RenderGraph& graph);
    bool syncRuntimeProperties(const RenderGraph& graph);
    // Switch between frames; observer and device outlive submitted work. Returns
    // true when attachment requires compile() to prepare capture-capable resources.
    bool setDebugObserver(IRenderDebugObserver* observer);
    Result<> transitionOutput(
        CommandBuffer& commandBuffer,
        std::string_view fullName,
        ResourceState state);

    RenderGraphResource* outputResource(std::string_view fullName);
    const RenderGraphResource* outputResource(std::string_view fullName) const;
    // Aliased intermediate contents must be pinned with extraOutputs before use
    // outside the graph. Native handles remain available for metadata queries.
    bool isExportedOutput(std::string_view fullName) const;
    // Available immediately after compile; no GPU wait or per-frame native query.
    const RenderGraphTextureMemoryStats& textureMemoryStats() const;
    const RenderGraphBufferMemoryStats& bufferMemoryStats() const;
    const RenderGraphExecutionStats& executionStats() const;
    // Owner-thread control/query. Disabling capture preserves the last snapshot;
    // returned immutable values can outlive the executor and its GPU resources.
    void setExecutionCaptureEnabled(bool enabled);
    std::shared_ptr<const RenderGraphExecutionSnapshot> executionSnapshot() const;
    [[nodiscard]] Result<std::vector<RenderGraphExecutionStats>> collectCompletedGpuExecutionStats();
    const RenderGraphStreamingStats& streamingStats() const;
    bool compiled() const;
    uint32_t width() const;
    uint32_t height() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class RenderGraphPreviewRenderer {
public:
    RenderGraphPreviewRenderer();
    ~RenderGraphPreviewRenderer();

    RenderGraphPreviewRenderer(RenderGraphPreviewRenderer&&) noexcept;
    RenderGraphPreviewRenderer& operator=(RenderGraphPreviewRenderer&&) noexcept;

    RenderGraphPreviewRenderer(const RenderGraphPreviewRenderer&) = delete;
    RenderGraphPreviewRenderer& operator=(const RenderGraphPreviewRenderer&) = delete;

    static DeviceDesc defaultDeviceDesc(bool enableValidation = false, bool enableRayQuery = false, bool enableAftermath = true,
        bool enableSynchronizationValidation = false, ValidationSink validationSink = {}, bool enableStreamline = false);
    Result<> initialize(bool enableValidation = false, bool enableRayQuery = false, bool enableAftermath = true,
        bool enableSynchronizationValidation = false, ValidationSink validationSink = {}, bool enableStreamline = false);
    // Borrow an external Device (caller must keep externalDevice alive past renderer destruction).
    Result<> initializeWithDevice(Device& externalDevice, bool enableStreamline = false);
    Result<> render(RenderGraph& graph, uint32_t width, uint32_t height);
    // Disabling readback still completes the frame, but leaves pixels() empty.
    Result<> render(
        RenderGraph& graph,
        uint32_t width,
        uint32_t height,
        std::string_view outputName,
        bool readback = true);
    // Read back exported Texture2D outputs from the last rendered frame without re-executing the graph.
    Result<> readbackOutput(std::string_view outputName, std::vector<std::byte>& outBytes, Format* outFormat = nullptr);
    Result<> readbackOutputs(
        std::span<const std::string_view> outputNames,
        std::vector<std::vector<std::byte>>& outBytes,
        std::vector<Format>* outFormats = nullptr);
    // Bind before rendering; the scene must outlive the preview renderer.
    // This keeps scene-owned lighting and world overrides in the same scene.
    void bindRuntimeScene(const scene::Scene* scene);
    void setDebugObserver(IRenderDebugObserver* observer);
    // Update a live camera without recompiling the graph or clearing HZB history.
    // The view must outlive the preview renderer.
    void bindRenderView(RenderView* view);
    // Same policy as RenderGraphSubmitDesc; useful for reproducible CPU comparisons.
    void setRecordingWorkerLimit(uint32_t limit);
    void setEnvironment(EnvironmentSettings environment);
    bool setLighting(scene::LightingSettings lighting);
    bool setWorldEnvironment(environment::WorldEnvironment environment);
    Device* device() const;
    RenderSubsystemHost* subsystemHost();
    const RenderSubsystemHost* subsystemHost() const;
    const std::vector<uint32_t>& pixels() const;
    // Exact bytes before preview conversion/quantization. Empty when readback
    // is disabled; interpret using readbackFormat(), width() and height().
    const std::vector<std::byte>& readbackBytes() const;
    Format readbackFormat() const;
    void setRawReadbackEnabled(bool enabled);
    uint32_t width() const;
    uint32_t height() const;
    const std::string& lastLog() const;
    const RenderGraphExecutionStats& executionStats() const;
    void setExecutionCaptureEnabled(bool enabled);
    std::shared_ptr<const RenderGraphExecutionSnapshot> executionSnapshot() const;
    [[nodiscard]] Result<std::vector<RenderGraphExecutionStats>> collectCompletedGpuExecutionStats();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
