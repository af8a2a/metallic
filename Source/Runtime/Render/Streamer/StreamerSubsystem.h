#pragma once

#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Streamer/MeshletStreamInitialLoader.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/SceneResourceManager.h"
#include "Runtime/Render/Streamer/StreamingUploads.h"
#include "Runtime/Render/RenderGraph/RenderGraphResourceLifecycle.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"

#include <chrono>
#include <optional>
#include <unordered_set>

namespace metallic::render {

class StreamAssemblyRuntime;
class StreamVoxelRuntime;

// One owner for scene resources, geometry residency, page IO, CLAS pools and
// upload completion. Raster passes borrow a session; GPUScene owns identities.
class StreamerSubsystem final : public IRenderSubsystem, public IRenderGraphResourceProvider {
public:
    struct Desc {};
    static constexpr RenderSubsystemId kSubsystemId = "render.streamer";

    RenderSubsystemId providerSubsystemId() const override { return kSubsystemId; }
    std::optional<RenderGraphExternalDomainContract> externalDomainContract() const override
    {
        return RenderGraphExternalDomainContract{
            .domainName = "render.streamer",
            .ownership = RenderGraphResourceOwnership::ProviderOwned,
            .hasUndeclaredImplicitAccesses = true,
            .conservativeReason = "Demand-driven meshlet page IO, CLAS BLAS/TLAS relocation, and async bindless material texture residency retain conservative frame boundaries",
        };
    }
    Result<> declarePreparedSceneResources(
        const PreparedSceneResources& prepared,
        uint64_t viewId,
        RenderGraphResourceRequestBuilder& builder) const;

    Result<> initialize(const RenderSubsystemInitContext& context, std::string& log) override;
    Result<> beginFrame(
        const RenderSubsystemFrameContext& context,
        RenderChangeBits& changes,
        std::string& log) override;
    Result<> recordPostGraph(const RenderSubsystemFrameContext& context, std::string& log) override;
    void endFrame(const RenderSubsystemFrameContext& context) override;
    void shutdown() override;
    void appendDebugBindings(const RenderSubsystemFrameContext& context, std::vector<DebugResourceBinding>& bindings) override;

    // Only for an unchanged scene binding and geometry with new parameter values.
    Result<> refreshMaterialParameters(const scene::Scene& scene, const PreparedSceneResources& prepared, std::string& log);
    Result<> prepareScene(const SceneStreamingRequirements& requirements,
        const RenderGraphProperties& properties, const scene::Scene* scene,
        std::shared_ptr<PreparedSceneResources>& prepared, std::string& log, bool debugReadback = false);
    Result<> recordSceneBegin(PreparedSceneResources& prepared, const SceneStreamingRequirements& requirements,
        RenderGraphExecutionContext& context, const MeshletStreamFrameDesc& view, std::string& log);
    Result<> recordSceneTraversal(PreparedSceneResources& prepared, RenderGraphExecutionContext& context,
        const MeshletStreamFrameDesc& view, const MeshletStreamRuntime::TraversalCheckpoint& checkpoint);
    Result<> recordSceneEnd(PreparedSceneResources& prepared, RenderGraphExecutionContext& context,
        MeshletStreamRuntime::RequestReadbackSubmission* submitReadback);

    [[nodiscard]] Result<std::shared_ptr<MeshletStreamRuntime>> acquireStream(
        const MeshletStreamRuntimeDesc& desc,
        bool debugReadback,
        std::string& log,
        PipelineCache* cache = nullptr);
    size_t streamCount() const { return streams_.size(); }
    StreamSceneReadiness sceneReadiness() const;
    // Incremental, budget-bounded initial loader driver for interactive callers.
    // Returns true once all pending initial loads have completed; false while
    // work remains in flight so UI/input/cancellation can interleave on the main thread.
    [[nodiscard]] Result<bool> pumpInitialLoads(
        double budgetMilliseconds,
        std::string& log,
        const MeshletStreamInitialLoadBatchLimits& limits = MeshletStreamInitialLoadBatchLimits::interactive(),
        bool waitForGpuWithinBudget = true);
    // Cancels pending initial loads: refuses further submissions, drains only
    // already-accepted GPU work, and clears pending queue entries for clean reload.
    Result<> cancelInitialLoads(std::string& log);
    bool hasPendingInitialLoads() const;
    MeshletStreamInitialLoadProgress initialLoadProgress() const;
    StreamLoadStageTimings loadStageTimings() const { return loadStageTimings_; }
    void observeStreamConvergence(bool converged);
    void setInitialLoadGpuWaitTimeoutNanoseconds(uint64_t timeoutNanoseconds);
    void collectReleasedStreams();
    void prepareBeforePacing(CPUProfileRecorder* profiler = nullptr);
    [[nodiscard]] Result<> flush(CommandBuffer& commands, const StreamUploadPhaseCallback& phase = {});
    Streamer* streamer() const { return uploads_.streamer(); }
    const RenderGraphStreamingStats& stats() const { return uploads_.stats(); }
    SceneResourceManager& manager() { return resources_; }
    const SceneResourceManager& manager() const { return resources_; }
    void setSceneStreamSkinningView(const scene::Scene* scene, const StreamSkinningBindingView& view);
    void clearSceneStreamSkinningView(const scene::Scene* scene);
    StreamSkinningBindingView sceneStreamSkinningView(const scene::Scene* scene) const;
    void setSceneStreamAssemblyView(const scene::Scene* scene, const StreamAssemblyBindingView& view);
    void clearSceneStreamAssemblyView(const scene::Scene* scene);
    StreamAssemblyBindingView sceneStreamAssemblyView(const scene::Scene* scene) const;
    void setSceneStreamVoxelView(const scene::Scene* scene, const StreamVoxelBindingView& view);
    void clearSceneStreamVoxelView(const scene::Scene* scene);
    StreamVoxelBindingView sceneStreamVoxelView(const scene::Scene* scene) const;
    std::shared_ptr<MeshletStreamRuntime> activeStreamForScene(const scene::Scene* scene) const;

private:
    Result<> completeInitialLoads(std::string& log);
    void pruneExpiredInitialLoads();
    Result<> switchInitialLoaderTarget(const std::shared_ptr<MeshletStreamRuntime>& session,
        bool metadataOnly, std::string& log);
    struct TextureFrame {
        std::shared_ptr<ScenePathTraceResources> resources;
        TextureFeedbackResources feedback;
        bool captureDemand = false;
        uint64_t frameIndex = 0;
    };
    std::unordered_map<const ScenePathTraceResources*, TextureFrame> textureFrames_;
    std::unordered_map<const scene::Scene*, StreamSkinningBindingView> sceneSkinningViews_;
    std::unordered_map<const scene::Scene*, StreamAssemblyBindingView> sceneAssemblyViews_;
    std::unordered_map<const scene::Scene*, StreamVoxelBindingView> sceneVoxelViews_;
    std::unordered_map<const scene::Scene*, std::shared_ptr<StreamAssemblyRuntime>> bakedSceneAssemblies_;
    std::unordered_map<const scene::Scene*, const MeshletStreamRuntime*> bakedSceneAssemblyOwners_;
    std::unordered_map<const scene::Scene*, uint64_t> bakedSceneAssemblyMappingRevisions_;
    std::unordered_map<const scene::Scene*, std::shared_ptr<StreamVoxelRuntime>> bakedSceneVoxels_;
    std::unordered_map<const scene::Scene*, const MeshletStreamRuntime*> bakedSceneVoxelOwners_;
    std::unordered_map<const scene::Scene*, std::weak_ptr<MeshletStreamRuntime>> sceneStreams_;
    uint64_t nextMappingRevision_ = 1;
    Device* device_ = nullptr;
    StreamingUploads uploads_;
    SceneResourceManager resources_;
    // Sessions are view-specific: traversal feedback must not be consumed by
    // another view. The subsystem retains ownership until all borrowers retire.
    std::vector<std::shared_ptr<MeshletStreamRuntime>> streams_;
    struct DebugStreamIdentity {
        std::weak_ptr<MeshletStreamRuntime> owner;
        uint64_t id = 0;
    };
    std::unordered_map<const MeshletStreamRuntime*, DebugStreamIdentity> debugStreamIds_;
    std::unordered_set<const MeshletStreamRuntime*> debugFrameStreams_;
    uint64_t nextDebugStreamId_ = 0;
    // Do not populate replacement roots while old passes still own their stream.
    struct InitialLoad {
        std::weak_ptr<MeshletStreamRuntime> runtime;
        std::optional<Error> failure;
        std::string failureLog;
        bool metadataOnly = false;
    };
    std::vector<InitialLoad> initialLoads_;
    MeshletStreamInitialLoader initialLoader_;
    std::weak_ptr<MeshletStreamRuntime> activeInitialLoadRuntime_;
    std::shared_ptr<MeshletStreamRuntime> inFlightInitialLoadPin_;
    bool activeInitialLoadMetadataOnly_ = false;
    uint64_t initialLoadGpuWaitTimeoutNanoseconds_ = MeshletStreamInitialLoader::kDefaultGPUWaitTimeoutNanoseconds;
    bool loadRequestActive_ = false;
    std::chrono::steady_clock::time_point loadRequestStartedAt_{};
    std::chrono::steady_clock::time_point loadFirstReadyAt_{};
    std::chrono::steady_clock::time_point loadConvergedAt_{};
    uint64_t completedRequestBatchesSubmitted_ = 0;
    uint64_t completedRequestBatchesCompleted_ = 0;
    uint64_t completedRequestUploadedBytes_ = 0;
    StreamLoadStageTimings loadStageTimings_{};
    MeshletStreamInitialLoadProgress lastInitialLoadProgress_{};
};

} // namespace metallic::render
