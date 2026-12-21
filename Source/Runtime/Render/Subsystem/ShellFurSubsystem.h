#pragma once

#include "Runtime/Render/Core/ShellFurParameters.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Scene/scene.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace metallic::render {

struct ShellFurGPUStats {
    uint32_t emittedShellMeshGroups = 0;
    uint32_t activeShellsSum = 0;
    uint32_t frustumLodCulledClusters = 0;
    uint32_t emittedFinEdges = 0;
    uint32_t normalConeCulledClusters = 0;
    uint32_t hzbCulledClusters = 0;
    uint32_t culledFinClusters = 0;
    uint32_t reserved = 0;
};

struct ShellFurOverdrawStats {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t totalPixels = 0;
    uint32_t coveredPixels = 0;
    uint64_t totalInvocations = 0;
    double averageOverdraw = 0.0;
    double fullFrameAverageOverdraw = 0.0;
    uint32_t p50Overdraw = 0;
    uint32_t p95Overdraw = 0;
    uint32_t p99Overdraw = 0;
    uint32_t maxOverdraw = 0;
    bool valid = false;
};

struct ShellFurDynamicsState {
    bool initialized = false;
    float4x4 prevWorldMatrix = float4x4::Identity();
    float3 prevWorldOrigin{0.0f, 0.0f, 0.0f};
    float3 prevWorldBasisX{1.0f, 0.0f, 0.0f};
    float3 prevWorldBasisY{0.0f, 1.0f, 0.0f};
    float3 prevVelocity{0.0f, 0.0f, 0.0f};
    float3 springOffset{0.0f, 0.0f, 0.0f};
    float3 springVelocity{0.0f, 0.0f, 0.0f};
    float3 prevTotalForce{0.0f, 0.0f, 0.0f};
    float3 currTotalForce{0.0f, 0.0f, 0.0f};
};

struct ShellFurSnapshot {
    std::shared_ptr<Buffer> verticesBuffer;
    std::shared_ptr<Buffer> meshletVerticesBuffer;
    std::shared_ptr<Buffer> meshletTrianglesBuffer;
    std::shared_ptr<Buffer> clustersBuffer;
    std::shared_ptr<Buffer> finEdgesBuffer;
    std::shared_ptr<Buffer> finClustersBuffer;
    std::shared_ptr<Buffer> instancesBuffer;
    std::shared_ptr<Buffer> gpuStatsBuffer;
    std::shared_ptr<Buffer> gpuStatsReadbackBuffer;
    std::vector<std::shared_ptr<TextureView>> textureViews;
    std::vector<std::shared_ptr<Texture>> textures;
    uint32_t vertexCount = 0;
    uint32_t meshletVertexCount = 0;
    uint32_t meshletTriangleCount = 0;
    uint32_t sourceTriangleCount = 0;
    uint32_t proxyTriangleCount = 0;
    uint32_t clusterCount = 0;
    uint32_t finEdgeCount = 0;
    uint32_t finClusterCount = 0;
    uint32_t instanceCount = 0;
    uint32_t maxShellCount = 0;
    uint64_t revision = 0;
    uint64_t geometryRevision = 0;
    uint64_t uploadCount = 0;
    bool usingAutoFallback = false;

    bool valid() const
    {
        return clusterCount > 0u &&
            instanceCount > 0u &&
            verticesBuffer != nullptr &&
            meshletVerticesBuffer != nullptr &&
            meshletTrianglesBuffer != nullptr &&
            clustersBuffer != nullptr &&
            instancesBuffer != nullptr;
    }
};

// Runtime parameter overrides usable by RenderGraph LookDev passes.
struct ShellFurOverrideConfig {
    bool autoAttachPrimaryMesh = false;
    bool overrideParameters = false;
    int32_t targetRenderNode = scene::kInvalidSceneIndex; // -1 = auto select largest primary mesh
    scene::ShellFurInstance defaults{};
};

class ShellFurSubsystem final : public IRenderSubsystem {
public:
    static constexpr RenderSubsystemId kSubsystemId = "render.shell-fur";

    ShellFurSubsystem() = default;
    ~ShellFurSubsystem() override = default;

    Result<> initialize(const RenderSubsystemInitContext& context, std::string& log) override;
    void onWorldChanged(RenderWorld* world) override;
    Result<> beginFrame(
        const RenderSubsystemFrameContext& context,
        RenderChangeBits& changes,
        std::string& log) override;
    Result<> recordPreGraph(const RenderSubsystemFrameContext& context, std::string& log) override;
    void shutdown() override;

    // Allows LookDev passes to request fallback attachment or live parameter overrides
    // when a scene does not author explicit world.shellFurs entries.
    void setLookDevOverride(const ShellFurOverrideConfig& config);
    const ShellFurSnapshot& snapshot() const { return snapshot_; }
    const std::string& lastLog() const { return lastLog_; }
    const ShellFurDynamicsState* dynamicsState(uint32_t instanceId) const;
    float proxyBiasLocal(uint32_t instanceId) const
    {
        const auto it = instanceProxyBiasLocal_.find(instanceId);
        return it != instanceProxyBiasLocal_.end() ? it->second : 0.0f;
    }
    ShellFurGPUStats readLastGpuStats() const;

    void setDeferredOverdrawBuffer(std::shared_ptr<Buffer> buffer, uint32_t width, uint32_t height)
    {
        deferredOverdrawBuffer_ = std::move(buffer);
        deferredOverdrawWidth_ = width;
        deferredOverdrawHeight_ = height;
    }
    std::shared_ptr<Buffer> deferredOverdrawBuffer(uint32_t width, uint32_t height) const
    {
        return (deferredOverdrawWidth_ == width && deferredOverdrawHeight_ == height)
            ? deferredOverdrawBuffer_
            : nullptr;
    }
    void setLastOverdrawStats(bool isBlendPass, const ShellFurOverdrawStats& stats)
    {
        if (isBlendPass) { lastBlendOverdrawStats_ = stats; }
        else { lastDeferredOverdrawStats_ = stats; }
    }
    const ShellFurOverdrawStats& lastDeferredOverdrawStats() const { return lastDeferredOverdrawStats_; }
    const ShellFurOverdrawStats& lastBlendOverdrawStats() const { return lastBlendOverdrawStats_; }

    // Helper exposed for tests and standalone builds: welds normals by spatial position.
    static std::vector<float3> computePositionWeldedSmoothNormals(
        const std::vector<float3>& positions,
        const std::vector<float3>& shadingNormals,
        const std::vector<uint32_t>& indices);

private:
    struct CachedFurTexture {
        std::filesystem::file_time_type lastWriteTime{};
        bool hasWriteTime = false;
        bool srgb = false;
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> pendingRgba8;
        std::vector<uint8_t> cpuLenCovRG; // Persistent 2 B/texel (R=lengthScale, A=coverageMask) for cluster bounds
        std::shared_ptr<Texture> texture;
        std::shared_ptr<TextureView> view;
        bool needsUpload = false;
    };

    Result<std::string> loadOrCacheTextureKey(
        const std::filesystem::path& rawPath,
        bool srgb,
        std::string& log);
    Result<> rebuildFromScene(
        const scene::Scene& scene,
        double timeSeconds,
        std::string& log);
    void clearSnapshot(RenderSubsystemHost* host);

    Device* device_ = nullptr;
    RenderWorld* world_ = nullptr;

    const scene::Scene* observedScene_ = nullptr;
    uint64_t observedSceneIdentity_ = 0;
    uint64_t observedShellFurRevision_ = 0;
    uint64_t observedShellFurGeometryRevision_ = 0;
    uint64_t observedTransformRevision_ = 0;
    bool overrideDirty_ = false;
    bool geometryOverrideDirty_ = false;
    bool hasBuiltGeometry_ = false;
    double previousTimeSeconds_ = 0.0;
    uint64_t frameCounter_ = 0;

    ShellFurOverrideConfig overrideConfig_{};
    std::unordered_map<uint32_t, ShellFurDynamicsState> dynamicsStates_;
    std::unordered_map<uint32_t, float> instanceProxyBiasLocal_;
    std::unordered_map<std::string, CachedFurTexture> textureCache_;
    std::vector<std::string> activeTextureKeys_;

    std::vector<ShellFurVertex> pendingVertices_;
    std::vector<uint32_t> pendingMeshletVertices_;
    std::vector<uint32_t> pendingMeshletTriangles_;
    std::vector<ShellFurCluster> pendingClusters_;
    std::vector<ShellFurFinEdge> pendingFinEdges_;
    std::vector<ShellFurFinCluster> pendingFinClusters_;
    std::vector<ShellFurInstanceGPU> pendingInstances_;
    uint32_t pendingSourceTriangles_ = 0;
    uint32_t pendingProxyTriangles_ = 0;
    bool pendingGeometryUpload_ = false;
    bool pendingInstanceUpload_ = false;
    bool pendingTextureUpload_ = false;

    ShellFurSnapshot snapshot_;
    std::shared_ptr<Buffer> deferredOverdrawBuffer_;
    uint32_t deferredOverdrawWidth_ = 0;
    uint32_t deferredOverdrawHeight_ = 0;
    ShellFurOverdrawStats lastDeferredOverdrawStats_{};
    ShellFurOverdrawStats lastBlendOverdrawStats_{};
    std::string lastLog_;
};

} // namespace metallic::render
