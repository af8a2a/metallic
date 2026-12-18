#pragma once

#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Subsystem/GPUScene.h"
#include "Runtime/Render/ClusterLightGrid.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/RenderGraph/RenderGraphResourceLifecycle.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"

#include <optional>
#include <span>
#include <string>
#include <memory>
#include <unordered_map>
#include <utility>

namespace metallic::render {

struct GPUSceneSourceOverrideToken {
    uint64_t value = 0;

    bool valid() const { return value != 0; }
    explicit operator bool() const { return valid(); }
    auto operator<=>(const GPUSceneSourceOverrideToken&) const = default;
};

struct GPUSceneGPUUploadStats {
    uint64_t fullUploadCount = 0;
    uint64_t instanceUploadCount = 0;
    uint64_t materialUploadCount = 0;
    uint64_t uploadedByteCount = 0;
    uint32_t drawSetGeneration = 0;
    uint64_t drawSetRevision = 0;
};

struct GPUSceneCullRecordDesc {
    GPUSceneCullPhase phase = GPUSceneCullPhase::Early;
    BindlessHeap* bindlessHeap = nullptr;
    ComputePipeline* resetPipeline = nullptr;
    ComputePipeline* instanceCullPipeline = nullptr;
    ComputePipeline* compactPipeline = nullptr;
    const void* pushData = nullptr;
    uint32_t pushDataSize = 0;
    uint32_t instanceGroupCountX = 0;
    uint32_t meshletGroupCountX = 0;
};

struct GPUSceneInstanceCullRecordDesc {
    GPUSceneCullPhase phase = GPUSceneCullPhase::Early;
    BindlessHeap* bindlessHeap = nullptr;
    ComputePipeline* resetPipeline = nullptr;
    ComputePipeline* instanceCullPipeline = nullptr;
    const void* pushData = nullptr;
    uint32_t pushDataSize = 0;
    uint32_t instanceGroupCountX = 0;
    uint32_t resetGroupCountX = 1;
};

struct GPUSceneComputeDispatchDesc {
    const void* pushData = nullptr;
    uint32_t pushDataSize = 0;
    uint32_t groupCountX = 0;
    uint32_t groupCountY = 0;
    uint32_t groupCountZ = 1;
};

struct GPUSceneHZBRecordDesc {
    BindlessHeap* bindlessHeap = nullptr;
    ComputePipeline* pipeline = nullptr;
    std::span<const GPUSceneComputeDispatchDesc> dispatches;
    // SPD supplies one dispatch for the entire chain. Scratch is caller-owned
    // and retained through submission; resetSource contains one zero uint.
    bool singleDispatch = false;
    Buffer* counterBuffer = nullptr;
    Buffer* counterResetSource = nullptr;
    // Optional GPU-driven indirect dispatch for singleDispatch (e.g. skipping
    // Late HZB when Late raster emitted zero clusters). Requires a prior
    // completed singleDispatch build in the same frame to leave counter == 0.
    std::optional<BufferSlice> indirectDispatchArguments;
};

// Non-owning snapshot of one {View, frame slot} GPU allocation. Buffer and
// BufferView addresses remain stable until ensureViewGpuResources replaces
// the allocation or destroyView retires it.
struct GPUSceneViewGPUResourcesView {
    GPUSceneViewId sourceView;
    GPUSceneViewDesc desc;
    uint32_t frameSlot = 0;
    GPUSceneBufferView instanceVisibilityStates;
    GPUSceneBufferView visibleInstanceIds;
    GPUSceneBufferView visibleInstanceCounter;
    std::array<GPUSceneCullPhaseGPUView, kGPUSceneCullPhaseCount> phases;
    std::array<GPUSceneBufferView, 2> hzbHistory;
    uint64_t allocationId = 0;
    // Reflects initialization of the shared per-View Device culling buffers.
    bool frameSlotInitialized = false;
    bool hzbInitialized = false;
};

// 32-byte tightly packed vertex for Standard Triangle BLAS HWRT Lumen (non-NV fallback).
// Object-space position sits at byte offset 0 (stride 32, RGB32Sfloat) so the same buffer serves
// both VkAccelerationStructureGeometryTrianglesDataKHR::vertexData and Slang StructuredBuffer reads.
struct alignas(16) LumenHWRTTriangleVertex {
    std::array<float, 4> positionAndU{}; // xyz = object-space position, w = texcoord0.x
    std::array<float, 4> normalAndV{};   // xyz = object-space normal,   w = texcoord0.y
};
static_assert(sizeof(LumenHWRTTriangleVertex) == 32 && alignof(LumenHWRTTriangleVertex) == 16 &&
    offsetof(LumenHWRTTriangleVertex, positionAndU) == 0 &&
    offsetof(LumenHWRTTriangleVertex, normalAndV) == 16);

// 16-byte per-instance triangle geometry descriptor indexed by TLAS customIndex (instanceId).
struct alignas(16) LumenHWRTTriangleInstanceDesc {
    uint32_t vertexOffset = 0;   // base element index into triangleVertices
    uint32_t indexOffset = 0;    // base element index into triangleIndices (uint32_t)
    uint32_t materialIndex = 0;  // scene material index (0..scene.materials().size()-1)
    uint32_t triangleCount = 0;  // primitive triangle count for bounds checking
};
static_assert(sizeof(LumenHWRTTriangleInstanceDesc) == 16 && alignof(LumenHWRTTriangleInstanceDesc) == 16 &&
    offsetof(LumenHWRTTriangleInstanceDesc, vertexOffset) == 0 &&
    offsetof(LumenHWRTTriangleInstanceDesc, indexOffset) == 4 &&
    offsetof(LumenHWRTTriangleInstanceDesc, materialIndex) == 8 &&
    offsetof(LumenHWRTTriangleInstanceDesc, triangleCount) == 12);

// Unified HWRT geometry view published per TLAS (supports both NV CLAS and Standard Triangles).
// Inherits MeshletStreamRayTracingView so all existing CLAS fields and callers stay 100% compatible.
struct LumenHardwareRayTracingStreamView : MeshletStreamRayTracingView {
    bool usesStandardTriangles = false;
    Buffer* triangleGeometryTable = nullptr; // StructuredBuffer<LumenHWRTTriangleInstanceDesc>
    Buffer* triangleVertices = nullptr;      // StructuredBuffer<LumenHWRTTriangleVertex>
    Buffer* triangleIndices = nullptr;       // StructuredBuffer<uint32_t>
    uint32_t triangleGeometryCount = 0;

    LumenHardwareRayTracingStreamView() = default;
    LumenHardwareRayTracingStreamView(const MeshletStreamRayTracingView& base)
        : MeshletStreamRayTracingView(base)
    {}

    bool valid() const
    {
        if (usesStandardTriangles) {
            return instanceMetaBuffer != nullptr &&
                instanceMetaCount != 0 &&
                triangleGeometryTable != nullptr &&
                triangleVertices != nullptr &&
                triangleIndices != nullptr &&
                triangleGeometryCount != 0;
        }
        return MeshletStreamRayTracingView::valid();
    }
};

class GPUSceneSubsystem final : public IRenderSubsystem, public IRenderGraphResourceProvider {
public:
    struct Desc {};

    static constexpr RenderSubsystemId kSubsystemId = "render.gpu-scene";

    RenderSubsystemId providerSubsystemId() const override { return kSubsystemId; }
    std::optional<RenderGraphExternalDomainContract> externalDomainContract() const override
    {
        return RenderGraphExternalDomainContract{
            .domainName = "render.gpu-scene",
            .ownership = RenderGraphResourceOwnership::ExternallyOwned,
            .hasUndeclaredImplicitAccesses = true,
            .conservativeReason = "GPUScene bindless/BDA geometry, visibility streams, and light tables remain conservative",
        };
    }

    Result<> initialize(const RenderSubsystemInitContext& context, std::string& log) override;
    void onWorldChanged(RenderWorld* world) override;
    Result<> beginFrame(
        const RenderSubsystemFrameContext& context,
        RenderChangeBits& changes,
        std::string& log) override;
    Result<> recordPreGraph(
        const RenderSubsystemFrameContext& context,
        std::string& log) override;
    void endFrame(const RenderSubsystemFrameContext& context) override;
    [[nodiscard]] Result<std::unique_ptr<RenderSubsystemShaderReload>> prepareShaderReload(
        const RenderSubsystemInitContext& context,
        std::string& log) override;
    void shutdown() override;
    void appendDebugBindings(const RenderSubsystemFrameContext& context, std::vector<DebugResourceBinding>& bindings) override;

    GPUScene& scene() { return scene_; }
    const GPUScene& scene() const { return scene_; }
    const GPUSceneDrawSet& drawSet() const { return scene_.drawSet(); }
    std::span<const GPUSceneGeometryRecord> geometries() const { return scene_.geometries(); }
    std::span<const GPUSceneMaterialRecord> materials() const { return scene_.materials(); }
    std::span<const GPUSceneInstanceRecord> instances() const { return scene_.instances(); }
    std::span<const GPUSceneLightRecord> lights() const { return scene_.lights(); }
    const GPUSceneStats& stats() const { return scene_.stats(); }
    // Set before allocating Views. Toggled only when starting a debug-enabled graph.
    void setDebugReadbackEnabled(bool enabled) { debugReadbackEnabled_ = enabled; }

    const GPUSceneGeometryRecord* geometry(GPUSceneGeometryId id) const
    {
        return scene_.geometry(id);
    }
    const GPUSceneMaterialRecord* material(GPUSceneMaterialId id) const
    {
        return scene_.material(id);
    }
    const GPUSceneInstanceRecord* instance(GPUSceneInstanceId id) const
    {
        return scene_.instance(id);
    }
    GPUSceneInstanceId instanceForRenderNode(uint32_t renderNodeIndex) const
    {
        return scene_.instanceForRenderNode(renderNodeIndex);
    }
    // M5.4C Zero-lag same-frame dynamic rigid prop transform override (uploads in recordPreGraph)
    bool setDynamicInstanceTransform(
        uint32_t renderNodeIndex,
        const float4x4& worldMatrix,
        const float4x4& previousWorldMatrix,
        bool visible);
    bool clearDynamicInstanceTransforms();
    const GPUSceneLightRecord* light(GPUSceneLightId id) const
    {
        return scene_.light(id);
    }
    const GPUSceneVisibleLightSet* visibleLights(GPUSceneViewId view, uint32_t frameSlot) const
    {
        return scene_.visibleLights(view, frameSlot);
    }
    const GPUSceneVisibleLightSet* visibleLights(GPUSceneViewId view) const
    {
        return scene_.visibleLights(view, currentFrameSlot_);
    }

    uint64_t currentFrameIndex() const { return currentFrameIndex_; }
    uint32_t currentFrameSlot() const { return currentFrameSlot_; }
    uint32_t frameSlotCount() const { return frameSlotCount_; }

    [[nodiscard]] Result<GPUSceneSourceOverrideToken> acquireSourceOverride(
        const scene::Scene* scene,
        std::string& log);
    bool releaseSourceOverride(GPUSceneSourceOverrideToken token);
    void setSourceOverride(const scene::Scene* scene);
    bool clearSourceOverride(const scene::Scene* scene);
    const scene::Scene* sourceOverride() const;

    [[nodiscard]] Result<GPUSceneViewId> createView(const GPUSceneViewDesc& desc, std::string& log);
    bool destroyView(GPUSceneViewId view);
    // Borrowed from the raster producer for consumers in this execution only.
    // View generation and frame identity prevent reuse after resize/scene switch.
    void publishVisibilityStream(GPUSceneViewId view, uint64_t frameIndex,
        uint64_t sceneIdentity, MeshletStreamDeferredGPUResourcesView resources);
    const MeshletStreamDeferredGPUResourcesView* visibilityStream(
        GPUSceneViewId view, uint64_t frameIndex, uint64_t sceneIdentity) const;
    void publishShadowGeometry(GPUSceneViewId view, uint64_t frameIndex,
        uint64_t sceneIdentity, MeshletStreamShadowGeometryView resources);
    const MeshletStreamShadowGeometryView* shadowGeometry(
        GPUSceneViewId view, uint64_t frameIndex, uint64_t sceneIdentity) const;
    const MeshletStreamShadowGeometryView* latestShadowGeometry(
        uint64_t frameIndex, uint64_t sceneIdentity) const;
    // TLAS-keyed geometry publication for inline RayQuery consumers (Lumen HWRT), supporting
    // both NV CLAS streams (VisibilityBufferPass/SceneAccelerationStructurePass) and Standard Triangle BLAS.
    void publishRayTracingStream(const RayTracingAccelerationStructure* accelerationStructure,
        uint64_t frameIndex, uint64_t sceneIdentity, LumenHardwareRayTracingStreamView resources);
    const LumenHardwareRayTracingStreamView* rayTracingStreamForAccelerationStructure(
        const RayTracingAccelerationStructure* accelerationStructure,
        uint64_t frameIndex, uint64_t sceneIdentity) const;
    Result<> ensureViewGpuResources(
        GPUSceneViewId view,
        const GPUSceneViewDesc& desc,
        std::string& log);
    bool viewGpuResources(
        GPUSceneViewId view,
        uint32_t frameSlot,
        GPUSceneViewGPUResourcesView& resources) const;
    Result<> recordInitialize(
        CommandBuffer& commandBuffer,
        GPUSceneViewId view,
        uint32_t frameSlot,
        std::string& log);
    Result<> publishViewGpuResources(
        GPUSceneViewId view,
        uint32_t frameSlot,
        uint32_t hzbWriteIndex,
        std::string& log);
    bool prepareView(
        GPUSceneViewId view,
        const GPUScene::VisibilityPredicate& predicate = {})
    {
        return scene_.prepareView(view, currentFrameSlot_, predicate);
    }
    bool prepareView(
        GPUSceneViewId view,
        uint32_t frameSlot,
        const GPUScene::VisibilityPredicate& predicate = {})
    {
        return scene_.prepareView(view, frameSlot, predicate);
    }
    bool prepareView(
        GPUSceneViewId view,
        const GPUSceneViewPrepareInfo& info,
        const GPUScene::VisibilityPredicate& predicate = {})
    {
        return scene_.prepareView(view, currentFrameSlot_, info, predicate);
    }
    bool prepareView(
        GPUSceneViewId view,
        uint32_t frameSlot,
        const GPUSceneViewPrepareInfo& info,
        const GPUScene::VisibilityPredicate& predicate = {})
    {
        return scene_.prepareView(view, frameSlot, info, predicate);
    }
    bool markViewHzbValid(
        GPUSceneViewId view,
        uint32_t frameSlot,
        bool valid = true)
    {
        return scene_.markViewHzbValid(view, frameSlot, valid);
    }
    const GPUSceneVisibleDrawSet* visibleDrawSet(GPUSceneViewId view) const
    {
        return scene_.visibleDrawSet(view, currentFrameSlot_);
    }
    const GPUSceneVisibleDrawSet* visibleDrawSet(
        GPUSceneViewId view,
        uint32_t frameSlot) const
    {
        return scene_.visibleDrawSet(view, frameSlot);
    }
    bool setVisibleGpuResources(
        GPUSceneViewId view,
        uint32_t frameSlot,
        GPUSceneVisibleGPUResources resources)
    {
        return scene_.setVisibleGpuResources(view, frameSlot, std::move(resources));
    }

    const GPUSceneGlobalBufferViews& globalBufferViews() const
    {
        return scene_.globalBufferViews();
    }
    bool setGlobalBufferViews(GPUSceneGlobalBufferViews views)
    {
        return scene_.setGlobalBufferViews(std::move(views));
    }

    const GPUSceneGPUUploadStats& gpuUploadStats() const { return gpuUploadStats_; }
    [[nodiscard]] Result<GPUSceneConsumerBindings> createBindings(std::string& log) const;
    void releaseBindings(GPUSceneConsumerBindings& bindings) const;

    Result<> recordCull(
        CommandBuffer& commandBuffer,
        GPUSceneViewId view,
        uint32_t frameSlot,
        const GPUSceneCullRecordDesc& desc,
        std::string& log);
    Result<> recordInstanceCull(
        CommandBuffer& commandBuffer,
        GPUSceneViewId view,
        uint32_t frameSlot,
        const GPUSceneInstanceCullRecordDesc& desc,
        std::string& log);
    Result<> recordBuildHzb(
        CommandBuffer& commandBuffer,
        GPUSceneViewId view,
        uint32_t frameSlot,
        const GPUSceneHZBRecordDesc& desc,
        std::string& log);
    // Requires commandBuffer to belong to a recording RenderFrameContext.
    Result<> recordLightGrid(CommandBuffer& commandBuffer, GPUSceneViewId view,
        uint32_t frameSlot, const ClusterLightGridDesc& desc, std::string& log);
    const ClusterLightGridSnapshot* lightGrid(GPUSceneViewId view, uint32_t frameSlot) const;

private:
    struct GPUBufferResource;
    struct GPUResources;
    struct UploadResources;
    struct ViewGPUResources;

    enum class PendingUpload : uint8_t {
        None,
        Incremental,
        Full,
    };

    const scene::Scene* effectiveSourceOverride() const;
    void sourceOverrideChanged(const scene::Scene* previousOverride);
    void requestUpload(PendingUpload upload);
    Result<> uploadFullScene(
        const RenderSubsystemFrameContext& context,
        std::string& log);
    Result<> uploadChangedTables(
        const RenderSubsystemFrameContext& context,
        std::string& log);
    template<typename Record>
    Result<> uploadTable(
        const RenderSubsystemFrameContext& context, GPUSceneGlobalBufferKind kind,
        const std::vector<Record>& records, std::string& log);
    static uint64_t viewResourceKey(GPUSceneViewId view);
    void retireViewGpuResources(std::shared_ptr<ViewGPUResources> resources);
    Result<> ensureViewGpuDependency(
        CommandBuffer& commandBuffer,
        const std::shared_ptr<ViewGPUResources>& owned);

    Device* device_ = nullptr;
    RenderSubsystemHost* host_ = nullptr;
    RenderWorld* world_ = nullptr;
    const scene::Scene* sourceScene_ = nullptr;
    const scene::Scene* sourceOverride_ = nullptr;
    const scene::Scene* leasedSourceOverride_ = nullptr;
    std::unordered_map<uint64_t, const scene::Scene*> sourceOverrideLeases_;
    GPUScene scene_;
    uint64_t currentFrameIndex_ = 0;
    uint32_t currentFrameSlot_ = 0;
    uint32_t frameSlotCount_ = 1;
    uint64_t sourceOverrideRevision_ = 0;
    uint64_t nextSourceOverrideToken_ = 1;
    std::shared_ptr<GPUResources> gpuResources_;
    std::shared_ptr<SubmissionTransaction> pendingPublication_;
    std::unordered_map<uint64_t, std::shared_ptr<ViewGPUResources>> viewGpuResources_;
    struct VisibilityStreamSnapshot {
        uint64_t frameIndex = 0;
        uint64_t sceneIdentity = 0;
        MeshletStreamDeferredGPUResourcesView resources;
    };
    std::unordered_map<uint64_t, VisibilityStreamSnapshot> visibilityStreams_;
    struct ShadowGeometrySnapshot {
        uint64_t frameIndex = 0;
        uint64_t sceneIdentity = 0;
        MeshletStreamShadowGeometryView resources;
    };
    std::unordered_map<uint64_t, ShadowGeometrySnapshot> shadowGeometry_;
    struct RayTracingStreamSnapshot {
        uint64_t frameIndex = 0;
        uint64_t sceneIdentity = 0;
        LumenHardwareRayTracingStreamView resources;
    };
    std::unordered_map<const RayTracingAccelerationStructure*, RayTracingStreamSnapshot> rayTracingStreams_;
    std::unordered_map<uint64_t, std::shared_ptr<ClusterLightGrid>> lightGrids_;
    std::vector<GPURectLight> rectLights_;
    uint64_t nextViewGpuResourceAllocationId_ = 1;
    GPUSceneGPUUploadStats gpuUploadStats_;
    PendingUpload pendingUpload_ = PendingUpload::Full;
    bool sourceDirty_ = true;
    bool debugReadbackEnabled_ = false;
};

} // namespace metallic::render
