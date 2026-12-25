#pragma once

#include "Runtime/Render/Core/GroomSimulationParameters.h"
#include "Runtime/Render/Core/StrandParameters.h"
#include "Runtime/Render/Material/MaterialRuntime.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Scene/StrandAsset.h"
#include "Runtime/Scene/scene.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace metallic::render {

enum class GroomHairDyePreset : uint8_t {
    AssetDefault = 0,
    JetObsidian,
    EspressoBrown,
    ChestnutCopper,
    HoneyBlonde,
    PlatinumSilver,
    SakuraRose,
    CrimsonWine,
    MidnightBlue,
    Count
};

struct GroomHairAppearanceOverride {
    bool enabled = false;
    GroomHairDyePreset preset = GroomHairDyePreset::AssetDefault;
    float melanin = 0.74f;
    float melaninRedness = 0.24f;
    float dyeWeight = 0.0f;
    float3 dyeTint{0.14f, 0.08f, 0.05f};
    float longitudinalRoughness = 0.25f;
    float azimuthalRoughness = 0.27f;
    float cuticleAngleDegrees = 2.8f;
    float diffuseReflectionWeight = 0.03f;
    bool harmonizeEyebrows = true;
};

const char* groomHairDyePresetName(GroomHairDyePreset preset);
const char* groomHairDyePresetLabel(GroomHairDyePreset preset);
bool parseGroomHairDyePreset(std::string_view text, GroomHairDyePreset& outPreset);
GroomHairAppearanceOverride makeGroomHairDyeOverride(GroomHairDyePreset preset);

struct GroomSnapshot {
    std::shared_ptr<Buffer> segmentsBuffer;
    std::shared_ptr<Buffer> materialsBuffer;
    std::shared_ptr<Buffer> guideCurvesBuffer;
    std::shared_ptr<Buffer> guideRestPointsBuffer;
    std::shared_ptr<Buffer> segmentBindingsBuffer;
    std::shared_ptr<Buffer> guideScalpBindingsBuffer;
    std::shared_ptr<Buffer> strandScalpBindingsBuffer;
    std::shared_ptr<Buffer> scalpRestVerticesBuffer;
    std::shared_ptr<Buffer> scalpIndicesBuffer;
    uint32_t segmentCount = 0;
    uint32_t segmentCapacity = 0;
    uint64_t hotRegionBytes = 0;
    uint64_t coldRegionBytes = 0;
    uint32_t guideCount = 0;
    uint32_t guidePointCount = 0;
    uint32_t guideCapacity = 0;
    uint32_t guidePointCapacity = 0;
    uint32_t strandScalpBindingCount = 0;
    uint32_t scalpVertexCount = 0;
    uint32_t scalpIndexCount = 0;
    uint32_t materialCount = 0;
    uint32_t visibleInstanceCount = 0;
    bool hasNearFieldMaterial = false;
    std::array<GroomSimColliderCapsule, kGroomMaxColliders> autoColliders{};
    uint32_t autoColliderCount = 0;
    float3 boundsMin{0.0f, 0.0f, 0.0f};
    float3 boundsMax{0.0f, 0.0f, 0.0f};
    float maxRadius = 0.001f;
    float effectiveLodBias = 1.0f;
    uint64_t revision = 0;
    uint64_t geometryRevision = 0;
    uint64_t materialRevision = 0;
    uint64_t guideTopologyRevision = 0;
    uint64_t geometryUploadCount = 0;
    uint64_t materialUploadCount = 0;
    uint64_t assetCacheHits = 0;
    uint64_t assetCacheMisses = 0;
    std::shared_ptr<const MaterialGeneration> materialGeneration;

    bool valid() const
    {
        return segmentCount > 0u &&
            segmentsBuffer != nullptr &&
            materialsBuffer != nullptr &&
            materialGeneration != nullptr;
    }

    bool hasSimulationData() const
    {
        return valid() &&
            guideCount > 0u &&
            guidePointCount > 0u &&
            guideCurvesBuffer != nullptr &&
            guideRestPointsBuffer != nullptr &&
            segmentBindingsBuffer != nullptr;
    }

    bool hasScalpDeformData() const
    {
        return valid() &&
            segmentBindingsBuffer != nullptr &&
            strandScalpBindingCount > 0u &&
            scalpVertexCount > 0u &&
            scalpIndexCount >= 3u &&
            strandScalpBindingsBuffer != nullptr &&
            scalpRestVerticesBuffer != nullptr &&
            scalpIndicesBuffer != nullptr;
    }
};

class GroomSubsystem final : public IRenderSubsystem {
public:
    static constexpr RenderSubsystemId kSubsystemId = "render.groom";
    static constexpr uint32_t kMaxMaterials = 64u;

    GroomSubsystem() = default;
    ~GroomSubsystem() override = default;

    Result<> initialize(const RenderSubsystemInitContext& context, std::string& log) override;
    void onWorldChanged(RenderWorld* world) override;
    Result<> beginFrame(
        const RenderSubsystemFrameContext& context,
        RenderChangeBits& changes,
        std::string& log) override;
    Result<> recordPreGraph(const RenderSubsystemFrameContext& context, std::string& log) override;
    void shutdown() override;

    const GroomSnapshot& snapshot() const { return snapshot_; }
    const std::string& lastLog() const { return lastLog_; }

    const GroomHairAppearanceOverride& hairAppearanceOverride() const { return hairAppearanceOverride_; }
    void setHairAppearanceOverride(const GroomHairAppearanceOverride& overrideParams);
    uint64_t hairAppearanceRevision() const { return hairAppearanceRevision_; }

    // Fast inspection of total segment count across authored scene groom instances
    // (reads compact binary headers or JSON strand counts without full GPU build).
    static uint32_t peekSceneSegmentCount(const scene::Scene* scene);
    static uint32_t peekSceneGuidePointCount(const scene::Scene* scene);
    static uint32_t peekSceneScalpVertexCount(const scene::Scene* scene);

private:
    struct CachedStrandAsset {
        std::filesystem::file_time_type lastWriteTime{};
        bool hasWriteTime = false;
        scene::StrandAsset asset;
    };

    const scene::StrandAsset* loadOrCacheAsset(const std::filesystem::path& rawPath, std::string& error);
    Result<> rebuildGeometryAndMaterials(
        const scene::Scene& scene,
        const std::unordered_map<uint32_t, float4x4>& currentWorlds,
        bool& outHadDynamicMotion,
        std::string& log);
    Result<> rebuildMaterialsOnly(const scene::Scene& scene, std::string& log);
    void clearSnapshotData(RenderSubsystemHost* host);

    Device* device_ = nullptr;
    RenderWorld* world_ = nullptr;

    const scene::Scene* observedScene_ = nullptr;
    uint64_t observedSceneIdentity_ = 0;
    uint64_t observedGroomGeometryRevision_ = 0;
    uint64_t observedGroomMaterialRevision_ = 0;
    uint64_t hairAppearanceRevision_ = 0;
    uint64_t observedHairAppearanceRevision_ = 0;
    GroomHairAppearanceOverride hairAppearanceOverride_{};
    bool hasBuiltOnce_ = false;
    bool hadDynamicMotionLastFrame_ = false;

    std::unordered_map<uint32_t, float4x4> lastBuiltWorldMatrices_;
    std::unordered_map<std::string, CachedStrandAsset> assetCache_;

    std::vector<StrandSegmentHot> pendingHot_;
    std::vector<StrandSegmentCold> pendingCold_;
    std::vector<GroomSimGuideCurve> pendingGuideCurves_;
    std::vector<GroomSimGuidePoint> pendingGuideRestPoints_;
    std::vector<GroomSimSegmentBinding> pendingSegmentBindings_;
    std::vector<GroomSimScalpBinding> pendingGuideScalpBindings_;
    std::vector<GroomSimScalpBinding> pendingStrandScalpBindings_;
    std::vector<std::array<float, 4>> pendingScalpRestVertices_;
    std::vector<uint32_t> pendingScalpIndices_;
    std::vector<SceneMaterialData> pendingMaterials_;
    std::vector<SceneMaterialData> lastBuiltMaterials_;
    uint64_t lastGuideTopologyHash_ = 0;
    bool pendingGeometryUpload_ = false;
    bool pendingMaterialUpload_ = false;

    GroomSnapshot snapshot_;
    std::string lastLog_;
};

} // namespace metallic::render
