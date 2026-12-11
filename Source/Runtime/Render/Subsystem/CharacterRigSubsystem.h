#pragma once

#include "Runtime/Render/Core/CharacterSkinningParameters.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/GroomSimulationParameters.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Scene/scene.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace metallic::render {

class MeshletStreamRuntime;

enum class CharacterPosePreset : uint8_t {
    BindAPose = 0,
    RelaxedStudio = 1,
    Runway = 2,
};

enum class HighHeelPostureMode : uint8_t {
    Auto = 0,               // Uses manifest highHeelMode ("Flat" or "PrePosedBaked")
    Flat = 1,               // Neutral ankle, zero procedural lift
    PrePosedBaked = 2,      // Arched high-heel mesh baked in rest pose (no extra ankle pitch)
    ProceduralAnklePose = 3,// Live ankle plantarflexion + toe dorsiflexion + COM lift
};

struct CharacterMorphSliderDesc {
    uint32_t index = 0;
    std::string name;
    std::string group;
    float minValue = -1.0f;
    float maxValue = 1.5f;
};

struct CharacterRigStatus {
    bool loaded = false;
    std::string rigName;
    uint32_t xpmsseBoneCount = 0;
    uint32_t customBoneCount = 0;
    uint32_t matchedMeshCount = 0;
    uint32_t skinnedVertexCount = 0;
    uint32_t morphEntryCount = 0;
    HighHeelPostureMode manifestHighHeelMode = HighHeelPostureMode::Flat;
    float manifestHighHeelLiftMeters = 0.0f;
    float effectiveProceduralLiftMeters = 0.0f;
};

struct CharacterRigRuntimeControls {
    bool enabled = true;
    CharacterPosePreset posePreset = CharacterPosePreset::RelaxedStudio;
    HighHeelPostureMode highHeelMode = HighHeelPostureMode::Auto;
    float proceduralHeelHeightMeters = 0.0f; // Used when highHeelMode == ProceduralAnklePose [0..0.12]
    bool breathingEnabled = true;
    float breathingRateHz = 0.25f;
    float breathingAmplitude = 1.0f;
    bool useDualQuaternionSkinning = true;
    bool legIkEnabled = true;
    float fixedTimeSeconds = -1.0f; // >= 0 overrides continuous clock (deterministic captures)
    std::vector<std::pair<std::string, float>> initialMorphOverrides;
};

class CharacterRigSubsystem final : public IRenderSubsystem {
public:
    static constexpr RenderSubsystemId kSubsystemId = "render.character-rig";

    struct Desc {
        CharacterRigRuntimeControls initialControls{};
    };

    CharacterRigSubsystem() = default;
    ~CharacterRigSubsystem() override = default;

    Result<> initialize(const RenderSubsystemInitContext& context, std::string& log) override;
    void onWorldChanged(RenderWorld* world) override;
    Result<> beginFrame(
        const RenderSubsystemFrameContext& context,
        RenderChangeBits& changes,
        std::string& log) override;
    Result<> recordPreGraph(const RenderSubsystemFrameContext& context, std::string& log) override;
    void shutdown() override;

    CharacterRigRuntimeControls& controls() { return controls_; }
    const CharacterRigRuntimeControls& controls() const { return controls_; }
    void setControls(const CharacterRigRuntimeControls& c) { controls_ = c; poseDirty_ = true; }
    void resetAnimationHistory() { resetHistoryNextFrame_ = true; animTimeSeconds_ = 0.0f; }

    bool hasActiveRig() const { return rigLoaded_ && controls_.enabled; }
    bool hasActiveRigForScene(const scene::Scene* scene) const;

    // Invoked by StreamerSubsystem::recordSceneTraversal right before cmdPreTraversal
    // so deformed streamPages + refitted clusters + dynamic CLAS/BLAS are ready on the same frame!
    Result<> recordGpuDeform(
        CommandBuffer& commandBuffer,
        const scene::Scene& scene,
        MeshletStreamRuntime& streamRuntime,
        std::string& log);

    // Optional per-vertex previous-frame local positions for VisibilityBufferDeferred motion vectors.
    Buffer* prevStreamPositionsBuffer(const scene::Scene* scene) const;
    Buffer* prevStreamPageTableBuffer(const scene::Scene* scene) const;

    // Zero-readback GPU-skinned Head scalp (curr + prev world positions) for GroomDeformScalpPass.
    Buffer* groomScalpCurrPrevBuffer(const scene::Scene* scene, uint32_t& outVertexCount) const;

    // Transform rest-pose anatomical head/neck/shoulder colliders by their current driving bones.
    uint32_t transformGroomAutoColliders(
        const scene::Scene* scene,
        std::span<const GroomSimColliderCapsule> restColliders,
        GroomSimColliderCapsule (&outColliders)[kGroomMaxColliders]) const;

    // Effective vertical height lift above rest soles (for capture camera framing).
    float effectiveVerticalLiftMeters() const;

    // M2.2 Live Body & Outfit Lock-Step Morph Sliders
    const std::vector<CharacterMorphSliderDesc>& morphSliders() const { return morphSliders_; }
    std::span<const float> morphWeights() const { return morphWeights_; }
    bool setMorphWeight(uint32_t sliderIndex, float weight);
    bool setMorphWeightByName(std::string_view name, float weight);
    void resetAllMorphWeights();
    void applyMorphPreset(std::span<const std::pair<std::string_view, float>> overrides);
    bool hasActiveMorphs() const;
    CharacterRigStatus status() const;

    const std::string& lastLog() const { return lastLog_; }

private:
    struct BoneDef {
        uint32_t index = 0;
        int32_t parent = -1;
        std::string name;
        std::string category;
        float4x4 restLocal = float4x4::Identity();
        float4x4 restWorld = float4x4::Identity();
        float4x4 invBind = float4x4::Identity();
    };

    struct RigMeshSkin {
        std::string sourceId;
        std::string meshName;
        int32_t renderPrimitiveIndex = -1;
        uint32_t vertexCount = 0;
        std::vector<uint16_t> joints; // 4 * vertexCount
        std::vector<float> weights;   // 4 * vertexCount
        // M2.2 Per-canonical-vertex sparse morph CSR table (size vertexCount + 1)
        std::vector<uint32_t> morphOffsets;
        std::vector<CharacterMorphEntry> morphEntries;
    };

    static std::filesystem::path locateRigManifest(const scene::Scene& scene);
    bool loadRigManifest(const scene::Scene& scene, const std::filesystem::path& rigPath, std::string& error);
    void clearRigData();
    Result<> ensureKernelsCompiled(std::string& log);
    Result<> ensureBonePaletteUploaded(CommandBuffer& commandBuffer);
    Result<> ensureScalpBridgeBuilt(CommandBuffer& commandBuffer, const scene::Scene& scene);
    void evaluatePose(float dtSeconds, bool& outGeometryChanged);

    // Helper bone lookups cached at load time
    int32_t findBone(std::string_view name) const;
    void applyWorldDeltaRotation(
        std::vector<float4x4>& localMats,
        int32_t boneIdx,
        float3 axisWorld,
        float angleRad) const;
    void solveTwoBoneLegIk(
        std::vector<float4x4>& worldMats,
        std::vector<float4x4>& localMats,
        int32_t thighIdx,
        int32_t calfIdx,
        int32_t footIdx,
        int32_t toeIdx,
        float3 targetFootWorldPos,
        float poleForwardBias) const;

    Device* device_ = nullptr;
    RenderSubsystemHost* host_ = nullptr;
    RenderWorld* world_ = nullptr;

    CharacterRigRuntimeControls controls_{};
    const scene::Scene* observedScene_ = nullptr;
    uint64_t observedSceneIdentity_ = 0;
    bool rigLoaded_ = false;
    bool poseDirty_ = true;
    bool resetHistoryNextFrame_ = true;
    float animTimeSeconds_ = 0.0f;
    HighHeelPostureMode manifestHighHeelMode_ = HighHeelPostureMode::Flat;
    float manifestHighHeelLiftMeters_ = 0.0f;
    float lastProceduralLiftMeters_ = 0.0f;
    uint64_t poseSignatureHash_ = 0;

    std::string loadedRigName_;
    uint32_t xpmsseBoneCount_ = 0;
    std::vector<BoneDef> bones_;
    std::vector<RigMeshSkin> meshSkins_;
    std::vector<CharacterMorphSliderDesc> morphSliders_;
    std::vector<float> morphWeights_;
    std::vector<float4x4> currentWorldMats_;
    std::vector<float4x4> currentSkinMats_;
    std::vector<CharacterBoneSkinData> cpuBoneSkinData_;

    // Cached key XPMSSE bone indices
    int32_t bRoot_ = -1, bCom_ = -1, bPelvis_ = -1;
    int32_t bSpine_ = -1, bSpine1_ = -1, bSpine2_ = -1, bNeck_ = -1, bHead_ = -1;
    int32_t bLClav_ = -1, bLUArm_ = -1, bLFArm_ = -1, bLHand_ = -1;
    int32_t bRClav_ = -1, bRUArm_ = -1, bRFArm_ = -1, bRHand_ = -1;
    int32_t bLThigh_ = -1, bLCalf_ = -1, bLFoot_ = -1, bLToe_ = -1;
    int32_t bRThigh_ = -1, bRCalf_ = -1, bRFoot_ = -1, bRToe_ = -1;
    std::vector<int32_t> leftFingerBones_;
    std::vector<int32_t> rightFingerBones_;

    // GPU Kernels
    bool kernelsCompiled_ = false;
    ComputeKernel skinStreamKernel_;
    ComputeKernel refitClustersKernel_;
    ComputeKernel publishScalpKernel_;

    // GPU Buffers bound to a specific MeshletStreamRuntime lifetime
    const MeshletStreamRuntime* boundStreamRuntime_ = nullptr;
    uint32_t boundStreamPageCount_ = 0;
    uint32_t boundSkinnedVertexCount_ = 0;
    uint32_t boundSkinnedClusterCount_ = 0;
    uint32_t boundTotalPrevSlots_ = 0;
    std::vector<uint32_t> dynamicPages_;
    std::vector<uint64_t> lastResidentPageOffset_;
    bool geometryChangedThisFrame_ = true;
    bool prevFrameMoved_ = false;
    bool bonePaletteUploadedThisFrame_ = false;
    bool scalpResetPending_ = true;
    uint64_t lastFrameIndex_ = UINT64_MAX;
    std::shared_ptr<Buffer> boneDataUploadRing_[3];
    std::shared_ptr<Buffer> morphWeightsUploadRing_[3];
    uint32_t boneRingCursor_ = 0;
    std::shared_ptr<Buffer> skinnedVerticesBuffer_;
    std::shared_ptr<Buffer> skinnedClustersBuffer_;
    std::shared_ptr<Buffer> morphEntriesBuffer_;
    uint32_t boundMorphEntryCount_ = 0;
    std::shared_ptr<Buffer> prevStreamPositionsBuffer_;
    std::shared_ptr<Buffer> prevStreamPageTableBuffer_;

    // GPU Groom Scalp Direct Bridge (Head mesh renderNode 0)
    uint32_t scalpVertexCount_ = 0;
    float4x4 headNodeWorldMatrix_ = float4x4::Identity();
    float4x4 headNodeWorldMatrixInv_ = float4x4::Identity();
    std::shared_ptr<Buffer> scalpRestSkinBuffer_;
    std::shared_ptr<Buffer> scalpCurrPrevBuffer_;
    bool scalpPublishedOnce_ = false;

    std::string lastLog_;
};

} // namespace metallic::render
