// Included at the end of LumenScreenProbeGatherPass.cpp (global scope) so build-nrd-sl
// builds LumenReSTIRGatherPass incrementally without triggering a CMake reconfigure.

#include "Runtime/Render/RenderGraph/NRDRuntime.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenHardwareRayTracing.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenHeightFog.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenSky.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <spdlog/spdlog.h>

namespace metallic::render::builtin_pass {
namespace {

constexpr char kLumenReSTIRShaderModule[] = "Features/DistanceField/LumenReSTIRGather";

constexpr uint64_t kLumenReSTIRValidateABI                      = 0x4c554d454e0a0101ull;
constexpr uint64_t kLumenReSTIRInitialSampleABI                 = 0x4c554d454e0a0202ull;
constexpr uint64_t kLumenReSTIRInitialSampleCompactABI          = 0x4c554d454e0a0222ull;
constexpr uint64_t kLumenReSTIRTemporalResampleABI              = 0x4c554d454e0a0203ull;
constexpr uint64_t kLumenReSTIRSpatialResampleNoHwrtABI         = 0x4c554d454e0a0144ull;
constexpr uint64_t kLumenReSTIRSpatialResampleHwrtABI           = 0x4c554d454e0a0146ull;
constexpr uint64_t kLumenReSTIRUpsampleABI                      = 0x4c554d454e0a0225ull;
constexpr uint64_t kLumenReSTIRValidateMaterialABI              = 0x4c554d454e0a0111ull;
constexpr uint64_t kLumenReSTIRInitialSampleMaterialABI         = 0x4c554d454e0a0212ull;
constexpr uint64_t kLumenReSTIRInitialSampleMaterialCompactABI  = 0x4c554d454e0a0232ull;
constexpr uint64_t kLumenReSTIRHitLightingDispatchABI           = 0x4c554d454e0a0140ull;
constexpr uint64_t kLumenReSTIRHitLightingABI                   = 0x4c554d454e0a0141ull;
constexpr uint64_t kLumenReSTIRSpatialResampleMaterialABI       = 0x4c554d454e0a0148ull;
constexpr uint64_t kLumenReSTIRUpsampleNRDABI                   = 0x4c554d454e0a0235ull;

constexpr uint32_t kRestirHitLightingItemStride = 24u;

constexpr uint32_t kRestirTraceFlagHasWRC        = 1u << 0u;
constexpr uint32_t kRestirTraceFlagHeightFog     = 1u << 1u;
constexpr uint32_t kRestirTraceFlagUseSceneDepth = 1u << 2u;

constexpr uint32_t kRestirTemporalFlagHistoryValid     = 1u << 0u;
constexpr uint32_t kRestirTemporalFlagHasPrevPos       = 1u << 1u;
constexpr uint32_t kRestirTemporalFlagEnabled          = 1u << 2u;
constexpr uint32_t kRestirTemporalFlagUseMotionVectors = 1u << 3u;

constexpr uint32_t kRestirVisibilityNone      = 0u;
constexpr uint32_t kRestirVisibilityScreenHZB = 1u;
constexpr uint32_t kRestirVisibilityHwrtFinal = 2u;
constexpr uint32_t kRestirVisibilityHwrtLazy  = 3u;

constexpr uint32_t kRestirUpsampleJitteredBilinear = 0u;
constexpr uint32_t kRestirUpsampleSpiral           = 1u;
constexpr uint32_t kRestirUpsamplePassthrough      = 2u;

constexpr uint32_t kRestirUpsampleFlagWriteIrradiance = 1u << 0u;
constexpr uint32_t kRestirUpsampleFlagWriteRoughSpec  = 1u << 1u;
constexpr uint32_t kRestirUpsampleFlagWriteVariance   = 1u << 2u;
constexpr uint32_t kRestirUpsampleFlagWriteDebug      = 1u << 3u;
constexpr uint32_t kRestirUpsampleFlagFastUpdate      = 1u << 4u;
constexpr uint32_t kRestirUpsampleFlagHasPrevPos      = 1u << 5u;
constexpr uint32_t kRestirUpsampleFlagHistoryValid    = 1u << 6u;
constexpr uint32_t kRestirUpsampleFlagWriteColor       = 1u << 7u;
constexpr uint32_t kRestirUpsampleFlagWriteDiffuse     = 1u << 8u;
constexpr uint32_t kRestirUpsampleFlagUseSceneDepth    = 1u << 9u;
constexpr uint32_t kRestirUpsampleFlagUseMotionVectors = 1u << 10u;

constexpr uint32_t kRestirScreenTraceViewStride = sizeof(ViewConstants) + 4u * sizeof(uint32_t);
constexpr uint32_t kRestirRadianceCacheClipmapStride = 48u;

struct alignas(16) LumenReSTIRValidateParams {
    ShaderLumenHardwareTraceBindings hwTrace;
    ShaderLumenHeightFogParams heightFog;
    LumenSkyParameters sky;
    ShaderSampledImage prevReservoirGeom;
    ShaderSampledImage prevReservoirRadiance;
    ShaderSampledImage prevDownsampledGeom;
    ShaderStorageImage outReservoirGeom;
    ShaderStorageImage outReservoirRadiance;
    ShaderBuffer cacheIndirection;
    ShaderBuffer cacheClipmaps;
    ShaderSampledImage cacheRadiance;
    ShaderBuffer view;
    uint32_t width;
    uint32_t height;
    uint32_t reservoirWidth;
    uint32_t reservoirHeight;
    uint32_t downsampleFactor;
    uint32_t prevTemporalIndex;
    uint32_t flags;
    float maxTraceDistance;
    float maxRayIntensity;
    float rayBias;
    float minSurfaceCacheDistance;
};
static_assert(sizeof(LumenReSTIRValidateParams) == 256 &&
    offsetof(LumenReSTIRValidateParams, heightFog) == 64 &&
    offsetof(LumenReSTIRValidateParams, sky) == 160 &&
    offsetof(LumenReSTIRValidateParams, prevReservoirGeom) == 176 &&
    offsetof(LumenReSTIRValidateParams, view) == 208 &&
    offsetof(LumenReSTIRValidateParams, width) == 212 &&
    offsetof(LumenReSTIRValidateParams, maxTraceDistance) == 240);

struct alignas(16) LumenReSTIRValidateMaterialParams {
    LumenReSTIRValidateParams base;
    ShaderLumenHardwareMaterialBindings hwMaterial;
};
static_assert(sizeof(LumenReSTIRValidateMaterialParams) == 336 &&
    offsetof(LumenReSTIRValidateMaterialParams, hwMaterial) == 256);

struct alignas(16) LumenReSTIRInitialSampleParams {
    ShaderLumenHardwareTraceBindings hwTrace;
    ShaderLumenHeightFogParams heightFog;
    LumenSkyParameters sky;
    ShaderSampledImage position;
    ShaderSampledImage normal;
    ShaderSampledImage blueNoiseVec2;
    ShaderStorageImage outDownsampledGeom;
    ShaderStorageImage outReservoirGeom;
    ShaderStorageImage outReservoirRadiance;
    ShaderBuffer cacheIndirection;
    ShaderBuffer cacheClipmaps;
    ShaderSampledImage cacheRadiance;
    uint32_t width;
    uint32_t height;
    uint32_t reservoirWidth;
    uint32_t reservoirHeight;
    uint32_t downsampleFactor;
    uint32_t temporalIndex;
    uint32_t flags;
    float maxTraceDistance;
    float maxRayIntensity;
    float rayBias;
    float minSurfaceCacheDistance;
    ShaderSampledImage sceneDepth;
    ShaderBuffer view;
    uint32_t initPad0;
    uint32_t initPad1;
};
static_assert(sizeof(LumenReSTIRInitialSampleParams) == 272 &&
    offsetof(LumenReSTIRInitialSampleParams, heightFog) == 64 &&
    offsetof(LumenReSTIRInitialSampleParams, sky) == 160 &&
    offsetof(LumenReSTIRInitialSampleParams, position) == 176 &&
    offsetof(LumenReSTIRInitialSampleParams, width) == 212 &&
    offsetof(LumenReSTIRInitialSampleParams, maxTraceDistance) == 240 &&
    offsetof(LumenReSTIRInitialSampleParams, sceneDepth) == 256);

struct LumenReSTIRHitLightingDispatchParams {
    ShaderBuffer hitLightingCount;
    ShaderBuffer hitLightingArgs;
    uint32_t maxItems;
    uint32_t pad0;
};
static_assert(sizeof(LumenReSTIRHitLightingDispatchParams) == 16 &&
    offsetof(LumenReSTIRHitLightingDispatchParams, maxItems) == 8);

struct LumenReSTIRInitialHitLightingTail {
    ShaderBuffer hitLightingCount;
    ShaderBuffer hitLightingItems;
    uint32_t maxHitLightingItems;
    uint32_t compactPad0;
};
static_assert(sizeof(LumenReSTIRInitialHitLightingTail) == 16);

struct alignas(16) LumenReSTIRInitialSampleCompactParams {
    LumenReSTIRInitialSampleParams base;
    LumenReSTIRInitialHitLightingTail hitLighting;
};
static_assert(sizeof(LumenReSTIRInitialSampleCompactParams) == 288 &&
    offsetof(LumenReSTIRInitialSampleCompactParams, hitLighting) == 272);

struct alignas(16) LumenReSTIRInitialSampleMaterialParams {
    LumenReSTIRInitialSampleParams base;
    ShaderLumenHardwareMaterialBindings hwMaterial;
};
static_assert(sizeof(LumenReSTIRInitialSampleMaterialParams) == 352 &&
    offsetof(LumenReSTIRInitialSampleMaterialParams, hwMaterial) == 272);

struct alignas(16) LumenReSTIRInitialSampleMaterialCompactParams {
    LumenReSTIRInitialSampleMaterialParams material;
    LumenReSTIRInitialHitLightingTail hitLighting;
};
static_assert(sizeof(LumenReSTIRInitialSampleMaterialCompactParams) == 368 &&
    offsetof(LumenReSTIRInitialSampleMaterialCompactParams, hitLighting) == 352);

struct alignas(16) LumenReSTIRHitLightingParams {
    ShaderLumenHardwareTraceBindings hwTrace;
    ShaderLumenHeightFogParams heightFog;
    ShaderLumenHardwareMaterialBindings hwMaterial;
    ShaderBuffer hitLightingCount;
    ShaderBuffer hitLightingItems;
    ShaderSampledImage downsampledGeom;
    ShaderBuffer view;
    ShaderStorageImage outReservoirGeom;
    ShaderStorageImage outReservoirRadiance;
    uint32_t width;
    uint32_t height;
    uint32_t downsampleFactor;
    uint32_t temporalIndex;
    uint32_t flags;
    uint32_t maxItems;
    float maxRayIntensity;
    float rayBias;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(LumenReSTIRHitLightingParams) == 304 &&
    offsetof(LumenReSTIRHitLightingParams, heightFog) == 64 &&
    offsetof(LumenReSTIRHitLightingParams, hwMaterial) == 160 &&
    offsetof(LumenReSTIRHitLightingParams, hitLightingCount) == 240 &&
    offsetof(LumenReSTIRHitLightingParams, width) == 264 &&
    offsetof(LumenReSTIRHitLightingParams, maxRayIntensity) == 288);

struct LumenReSTIRTemporalResampleParams {
    ShaderSampledImage initReservoirGeom;
    ShaderSampledImage initReservoirRadiance;
    ShaderSampledImage downsampledGeom;
    ShaderSampledImage prevReservoirGeom;
    ShaderSampledImage prevReservoirRadiance;
    ShaderSampledImage prevDownsampledGeom;
    ShaderSampledImage previousPosition;
    ShaderSampledImage blueNoiseScalar;
    ShaderBuffer view;
    ShaderStorageImage outReservoirGeom;
    ShaderStorageImage outReservoirRadiance;
    uint32_t width;
    uint32_t height;
    uint32_t reservoirWidth;
    uint32_t reservoirHeight;
    uint32_t prevReservoirWidth;
    uint32_t prevReservoirHeight;
    uint32_t downsampleFactor;
    uint32_t temporalIndex;
    uint32_t prevTemporalIndex;
    uint32_t flags;
    float maxTemporalM;
    float planeErrorThreshold;
    float normalDotThreshold;
    float globalLightingFastUpdate;
    ShaderSampledImage motionVectors;
    uint32_t padding1;
    uint32_t padding2;
};
static_assert(sizeof(LumenReSTIRTemporalResampleParams) == 112 &&
    offsetof(LumenReSTIRTemporalResampleParams, width) == 44 &&
    offsetof(LumenReSTIRTemporalResampleParams, prevTemporalIndex) == 76 &&
    offsetof(LumenReSTIRTemporalResampleParams, flags) == 80 &&
    offsetof(LumenReSTIRTemporalResampleParams, maxTemporalM) == 84);

struct alignas(16) LumenReSTIRSpatialResampleBaseParams {
    ShaderSampledImage inReservoirGeom;
    ShaderSampledImage inReservoirRadiance;
    ShaderSampledImage downsampledGeom;
    ShaderSampledImage blueNoiseScalar;
    ShaderBuffer view;
    ShaderStorageImage outReservoirGeom;
    ShaderStorageImage outReservoirRadiance;
    ShaderSampledImage closestHZB;
    ShaderBuffer traceView;
    uint32_t width;
    uint32_t height;
    uint32_t reservoirWidth;
    uint32_t reservoirHeight;
    uint32_t downsampleFactor;
    uint32_t temporalIndex;
    uint32_t passIndex;
    uint32_t numPasses;
    uint32_t numSamples;
    uint32_t visibilityMode;
    uint32_t flags;
    float kernelRadiusFraction;
    float planeErrorThreshold;
    float normalDotThreshold;
    float maxSpatialM;
    float rayBias;
    float screenTraceRelativeDepthThickness;
    float screenOcclusionMaxDistance;
    float spatialRadiusDecay;
};
static_assert(sizeof(LumenReSTIRSpatialResampleBaseParams) == 112 &&
    offsetof(LumenReSTIRSpatialResampleBaseParams, view) == 16 &&
    offsetof(LumenReSTIRSpatialResampleBaseParams, width) == 36 &&
    offsetof(LumenReSTIRSpatialResampleBaseParams, kernelRadiusFraction) == 80 &&
    offsetof(LumenReSTIRSpatialResampleBaseParams, rayBias) == 96);

struct alignas(16) LumenReSTIRSpatialResampleHwrtParams {
    ShaderLumenHardwareTraceBindings hwTrace;
    LumenReSTIRSpatialResampleBaseParams base;
};
static_assert(sizeof(LumenReSTIRSpatialResampleHwrtParams) == 176 &&
    offsetof(LumenReSTIRSpatialResampleHwrtParams, base) == 64);

struct alignas(16) LumenReSTIRSpatialResampleMaterialParams {
    LumenReSTIRSpatialResampleHwrtParams hwrt;
    ShaderLumenHardwareMaterialBindings hwMaterial;
};
static_assert(sizeof(LumenReSTIRSpatialResampleMaterialParams) == 256 &&
    offsetof(LumenReSTIRSpatialResampleMaterialParams, hwMaterial) == 176);

struct LumenReSTIRUpsampleParams {
    ShaderSampledImage reservoirGeom;
    ShaderSampledImage reservoirRadiance;
    ShaderSampledImage downsampledGeom;
    ShaderSampledImage position;
    ShaderSampledImage normal;
    ShaderSampledImage diffuse;
    ShaderSampledImage directColor;
    ShaderSampledImage specular;
    ShaderSampledImage blueNoiseScalar;
    ShaderBuffer view;
    ShaderStorageImage outIndirectDiffuse;
    ShaderStorageImage outIndirectIrradiance;
    ShaderStorageImage outRoughSpecular;
    ShaderStorageImage outColor;
    ShaderStorageImage outResolveVariance;
    ShaderStorageImage outDebug;
    uint32_t width;
    uint32_t height;
    uint32_t reservoirWidth;
    uint32_t reservoirHeight;
    uint32_t downsampleFactor;
    uint32_t temporalIndex;
    uint32_t upsampleMethod;
    uint32_t numSamples;
    uint32_t flags;
    float kernelSize;
    float depthWeightScale;
    float normalWeightPower;
    float maxRayIntensity;
    ShaderSampledImage sceneDepth;
    ShaderSampledImage motionVectors;
    uint32_t padding2;
};
static_assert(sizeof(LumenReSTIRUpsampleParams) == 128 &&
    offsetof(LumenReSTIRUpsampleParams, width) == 64 &&
    offsetof(LumenReSTIRUpsampleParams, flags) == 96 &&
    offsetof(LumenReSTIRUpsampleParams, kernelSize) == 100);

struct alignas(16) LumenReSTIRUpsampleNRDParams {
    LumenReSTIRUpsampleParams base;
    ShaderSampledImage previousPosition;
    ShaderStorageImage outNrdNoisyDiffuse;
    ShaderStorageImage outNrdNoisySpecular;
    ShaderStorageImage outNrdNormalRoughness;
    ShaderStorageImage outNrdMotionVectors;
    ShaderStorageImage outNrdViewZ;
    float maxTraceDistance;
    uint32_t nrdPad0;
};
static_assert(sizeof(LumenReSTIRUpsampleNRDParams) == 160 &&
    offsetof(LumenReSTIRUpsampleNRDParams, previousPosition) == 128 &&
    offsetof(LumenReSTIRUpsampleNRDParams, outNrdNoisyDiffuse) == 132 &&
    offsetof(LumenReSTIRUpsampleNRDParams, outNrdViewZ) == 148 &&
    offsetof(LumenReSTIRUpsampleNRDParams, maxTraceDistance) == 152);

struct ReSTIRHistoryContent {
    uint64_t reprojectionRevision = 0;
    uint64_t sceneIdentity = 0;
    uint64_t sceneLifetimeRevision = 0;
    uint64_t sceneStructuralRevision = 0;
    uint64_t sceneContentRevision = 0;
    uint64_t geometryTransformRevision = 0;
    uint64_t visibilityRevision = 0;
    uint64_t nonSunLightingRevision = 0;
    uint64_t environmentRevision = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t reservoirWidth = 0;
    uint32_t reservoirHeight = 0;
    uint32_t downsampleFactor = 0;
    uint32_t cameraCutSerial = 0;
    LumenHeightFogHistoryKey heightFog{};
    bool operator==(const ReSTIRHistoryContent&) const = default;
};

uint32_t parseRestirVisibilityMode(const RenderGraphProperties& props)
{
    const auto it = props.find("spatialVisibility");
    if (it == props.end() || !it->is_string()) { return kRestirVisibilityHwrtFinal; }
    const std::string_view value = it->get_ref<const std::string&>();
    if (value == "none") { return kRestirVisibilityNone; }
    if (value == "screenHZB") { return kRestirVisibilityScreenHZB; }
    if (value == "hwrtLazy") { return kRestirVisibilityHwrtLazy; }
    return kRestirVisibilityHwrtFinal;
}

uint32_t parseRestirUpsampleMethod(const RenderGraphProperties& props)
{
    const auto it = props.find("upsampleMethod");
    if (it == props.end() || !it->is_string()) { return kRestirUpsampleSpiral; }
    const std::string_view value = it->get_ref<const std::string&>();
    if (value == "jitteredBilinear") { return kRestirUpsampleJitteredBilinear; }
    if (value == "passthrough") { return kRestirUpsamplePassthrough; }
    return kRestirUpsampleSpiral;
}

class LumenReSTIRGatherPass final : public ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }
    bool supportsAsyncQueue() const override { return optionEnabled("asyncOverlap"); }
    QueueType queueType() const override { return QueueType::Graphics; }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            EnvironmentLightingSubsystem::kSubsystemId,
            GPUSceneSubsystem::kSubsystemId,
        };
        return required;
    }

    RenderGraphSceneDependency sceneDependency() const override
    {
        return lumenHardwareTraceSceneDependency(true);
    }

    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        return lumenHardwareTraceSceneResourcesRequired(
            optionEnabled("hardwareAlphaTest", false) || optionEnabled("hitLighting", false));
    }

    Result<> declareResourceRequests(const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder, std::string& log) override
    {
        return declareLumenSky(context, builder, log);
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            {.key = "downsampleFactor", .label = "Reservoir Downsample",
                .type = RenderGraphRuntimeSettingType::Enum, .defaultValue = 2,
                .options = {{"Full Res (1x1)", 1}, {"Half Res (2x2)", 2}},
                .invalidateHistory = true, .rebuildGraph = true},
            {.key = "spatialVisibility", .label = "Spatial Visibility",
                .type = RenderGraphRuntimeSettingType::Enum, .defaultValue = "hwrtFinal",
                .options = {{"HWRT Final (Default)", "hwrtFinal"}, {"HWRT Lazy", "hwrtLazy"},
                    {"Screen HZB", "screenHZB"}, {"None", "none"}},
                .invalidateHistory = false, .rebuildGraph = true},
            {.key = "upsampleMethod", .label = "Upsample Method",
                .type = RenderGraphRuntimeSettingType::Enum, .defaultValue = "spiral",
                .options = {{"Spiral Pattern", "spiral"}, {"Jittered Bilinear", "jitteredBilinear"},
                    {"Passthrough", "passthrough"}},
                .invalidateHistory = false, .rebuildGraph = false},
            {.key = "temporalResampling", .label = "Temporal Resampling",
                .type = RenderGraphRuntimeSettingType::Bool, .defaultValue = true,
                .invalidateHistory = true, .rebuildGraph = false},
            {.key = "spatialResampling", .label = "Spatial Resampling",
                .type = RenderGraphRuntimeSettingType::Bool, .defaultValue = true,
                .invalidateHistory = false, .rebuildGraph = true},
            {.key = "numSpatialPasses", .label = "Spatial Passes",
                .type = RenderGraphRuntimeSettingType::Int, .defaultValue = 2,
                .minValue = 0, .maxValue = 4,
                .invalidateHistory = false, .rebuildGraph = true},
            {.key = "validateEveryNFrames", .label = "Validate Every N Frames",
                .type = RenderGraphRuntimeSettingType::Int, .defaultValue = 0,
                .minValue = 0, .maxValue = 16,
                .invalidateHistory = false, .rebuildGraph = true},
            {.key = "hardwareAlphaTest", .label = "HWRT Alpha Test",
                .type = RenderGraphRuntimeSettingType::Bool, .defaultValue = false,
                .invalidateHistory = true, .rebuildGraph = true},
            {.key = "hitLighting", .label = "HWRT Hit Lighting Fallback",
                .type = RenderGraphRuntimeSettingType::Bool, .defaultValue = false,
                .invalidateHistory = true, .rebuildGraph = true},
        };
    }

    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override;
    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> execute(RenderGraphExecutionContext& context) override;

private:
    bool optionEnabled(std::string_view name, bool fallback = false) const
    {
        const auto it = properties().find(name);
        return it != properties().end() && it->is_boolean() ? it->get<bool>() : fallback;
    }

    uint32_t readDownsampleFactor() const
    {
        const auto it = properties().find("downsampleFactor");
        if (it != properties().end() && it->is_number_integer()) {
            const int64_t v = it->get<int64_t>();
            if (v == 1 || v == 2) { return static_cast<uint32_t>(v); }
        }
        return 2u;
    }

    uint32_t readNumSpatialPasses() const
    {
        if (!optionEnabled("spatialResampling", true)) { return 0u; }
        const auto it = properties().find("numSpatialPasses");
        if (it != properties().end() && it->is_number_integer()) {
            return static_cast<uint32_t>(std::clamp<int64_t>(it->get<int64_t>(), 0, 4));
        }
        return 2u;
    }

    uint32_t readValidateEveryNFrames() const
    {
        const auto it = properties().find("validateEveryNFrames");
        if (it != properties().end() && it->is_number_integer()) {
            return static_cast<uint32_t>(std::clamp<int64_t>(it->get<int64_t>(), 0, 64));
        }
        return 0u;
    }

    bool needsPingPongB() const
    {
        return readNumSpatialPasses() >= 2u || readValidateEveryNFrames() > 0u;
    }

    Device* device_ = nullptr;
    ComputeKernel validateKernel_;
    ComputeKernel initHitLightingCountKernel_;
    ComputeKernel initialSampleKernel_;
    ComputeKernel setupHitLightingArgsKernel_;
    ComputeKernel hitLightingKernel_;
    ComputeKernel temporalResampleKernel_;
    ComputeKernel spatialResampleNoHwrtKernel_;
    ComputeKernel spatialResampleHwrtKernel_;
    ComputeKernel upsampleKernel_;
    std::unique_ptr<TextureView> blueNoiseVec2_;
    std::unique_ptr<TextureView> blueNoiseScalar_;

    uint32_t downsampleFactor_ = 2u;
    uint32_t numSpatialPasses_ = 2u;
    uint32_t numSpatialSamples_ = 4u;
    uint32_t validateEveryNFrames_ = 0u;
    uint32_t spatialVisibilityMode_ = kRestirVisibilityHwrtFinal;
    uint32_t upsampleMethod_ = kRestirUpsampleSpiral;
    uint32_t upsampleNumSamples_ = 12u;
    int32_t fixedJitterIndex_ = -1;
    float maxTraceDistance_ = 40.0f;
    float maxRayIntensity_ = 40.0f;
    float maxTemporalM_ = 20.0f;
    float spatialKernelRadius_ = 0.05f;
    float spatialRadiusDecay_ = 0.5f;
    float resamplingAngleThresholdDeg_ = 25.0f;
    float resamplingPlaneErrorThreshold_ = 0.01f;
    float upsampleKernelSize_ = 2.5f;
    float upsampleDepthWeightScale_ = 100000.0f;
    float upsampleNormalWeightPower_ = 8.0f;
    float rayBias_ = 0.005f;
    float minSurfaceCacheDistance_ = 0.02f;
    float screenTraceRelativeDepthThickness_ = 0.02f;
    float screenOcclusionMaxDistance_ = 2.0f;

    bool temporalResampling_ = true;
    bool dynamicReprojection_ = false;
    bool fastLightingUpdate_ = false;
    bool roughSpecular_ = false;
    bool exportIndirectDiffuse_ = true;
    bool exportIndirectIrradiance_ = false;
    bool exportColor_ = true;
    bool exportResolveVariance_ = false;
    bool exportDebug_ = false;
    bool exportNRDInputs_ = false;
    bool radianceCache_ = false;
    bool heightFog_ = true;
    bool hardwareAlphaTest_ = false;
    bool hitLighting_ = false;
    bool hardwarePositionFetch_ = true;
    LumenHardwareTraceGeometryBackend hardwareRayTracingBackend_ = LumenHardwareTraceGeometryBackend::Auto;
    LumenHardwareTraceBindingMode hardwareBindingMode_ = LumenHardwareTraceBindingMode::Any;

    HistoryResourceManager history_;
    std::optional<ReSTIRHistoryContent> lastContent_;
    uint64_t lastFrame_ = 0;
    uint32_t prevTemporalIndex_ = 0;
    float previousSunIrradianceMax_ = 0.0f;
    LumenCelestialFastUpdateTracker celestialMotion_;
};

RenderPassReflection LumenReSTIRGatherPass::reflect(const RenderGraphCompileContext& context) const
{
    using Access = RenderGraphResourceAccess;
    RenderPassReflection reflection;

    reflectLumenHardwareTraceInputs(reflection);

    const bool expColor = optionEnabled("exportColor", true);
    const bool expDiff = optionEnabled("exportIndirectDiffuse", true);
    reflection.addTextureInput("position", "Optional receiver world position and positive linear view depth (alternative to sceneDepth)")
        .sampledRead().setOptional().format = Format::RGBA32Sfloat;
    reflection.addTextureInput("sceneDepth", "Optional reversed-Z scene depth (reconstructs world position without RGBA32F G-Buffer)")
        .sampledRead().setOptional().format = Format::D32Sfloat;
    reflection.addTextureInput("normal", "Receiver shading normal")
        .sampledRead().format = Format::RGBA16Sfloat;
    if (expDiff || expColor) {
        reflection.addTextureInput("diffuse", "Receiver diffuse response")
            .sampledRead().format = Format::RGBA16Sfloat;
    }
    if (expColor) {
        reflection.addTextureInput("directColor", "Unexposed deferred scene color before indirect diffuse")
            .sampledRead().format = Format::RGBA32Sfloat;
    }

    if (optionEnabled("dynamicReprojection", false)) {
        reflection.addTextureInput("previousPosition", "Optional previous world position of the current receiver and validity")
            .sampledRead().setOptional().format = Format::RGBA32Sfloat;
        reflection.addTextureInput("motionVectors", "Optional unjittered current-to-previous UV motion (replaces RGBA32F previousPosition)")
            .sampledRead().setOptional().format = Format::RG16Sfloat;
    }
    if (optionEnabled("roughSpecular", false)) {
        reflection.addTextureInput("specular", "Receiver integrated specular response and perceptual roughness")
            .sampledRead().format = Format::RGBA16Sfloat;
        auto& rough = reflection.addTextureOutput("roughSpecular", "Unmodulated ReSTIR rough specular radiance")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        rough.format = Format::RGBA16Sfloat;
        rough.colorEncoding = DisplayColorEncoding::SceneLinear;
    }
    if (optionEnabled("radianceCache", false)) {
        reflection.addBufferInput("cacheIndirection", "World Radiance Cache clipmap cell-to-probe indices")
            .buffer(0, sizeof(uint32_t)).storageRead();
        reflection.addBufferInput("cacheClipmaps", "World Radiance Cache clipmap geometry and atlas layout")
            .buffer(0, kRestirRadianceCacheClipmapStride).storageRead();
        auto& cacheRad = reflection.addTextureInput("cacheRadiance", "Bordered directional World Radiance Cache atlas")
            .sampledRead();
        cacheRad.format = Format::RGBA16Sfloat;
        cacheRad.matchOutputExtent = false;
    }
    if (parseRestirVisibilityMode(properties()) == kRestirVisibilityScreenHZB) {
        auto& hzb = reflection.addTextureInput("closestHZB", "Current closest reversed-Z depth hierarchy (2D R16F mip chain)")
            .sampledRead();
        hzb.format = Format::R16Sfloat;
        hzb.matchOutputExtent = false;
        reflection.addBufferInput("traceView", "Screen trace view constants")
            .buffer(kRestirScreenTraceViewStride, kRestirScreenTraceViewStride).storageRead();
    }

    const uint32_t ds = readDownsampleFactor();
    const bool hitLighting = optionEnabled("hitLighting", false);

    auto addTransientRes = [&](const char* name, const char* desc, Format fmt, bool fullOverwrite, bool allowReadWrite) {
        auto& f = reflection.addTextureOutput(name, desc)
            .storageWrite().stageAccess(Access::TextureSampleRead);
        if (allowReadWrite) { f.stageAccess(Access::TextureStorageReadWrite); }
        f.format = fmt;
        f.matchOutputExtent = false;
        f.extentSourceInput = "normal";
        f.extentDivisor = ds;
        if (fullOverwrite) { f.transient(RenderGraphInitialization::FullOverwrite); }
    };
    addTransientRes("reservoirGeomA", "Transient packed ReSTIR reservoir geometry/weights A", Format::RGBA32Uint, true, hitLighting);
    addTransientRes("reservoirRadianceA", "Transient ReSTIR reservoir radiance/M A", Format::RGBA16Sfloat, true, false);
    if (needsPingPongB()) {
        addTransientRes("reservoirGeomB", "Transient packed ReSTIR reservoir geometry/weights B", Format::RGBA32Uint, false, false);
        addTransientRes("reservoirRadianceB", "Transient ReSTIR reservoir radiance/M B", Format::RGBA16Sfloat, false, false);
    }
    if (hitLighting) {
        const uint64_t resW = (uint64_t(context.width) + ds - 1u) / ds;
        const uint64_t resH = (uint64_t(context.height) + ds - 1u) / ds;
        const uint64_t maxItems = std::max<uint64_t>(resW * resH, 1u);
        reflection.addBufferOutput("hitLightingWorkCount", "Compacted unbaked ReSTIR hit-lighting count")
            .buffer(sizeof(uint32_t), sizeof(uint32_t)).storageReadWrite().bufferLayout("u32")
            .transient(RenderGraphInitialization::FullOverwrite);
        reflection.addBufferOutput("hitLightingDispatchArgs", "Indirect dispatch arguments for compacted ReSTIR hit-lighting")
            .buffer(3u * sizeof(uint32_t), sizeof(uint32_t)).storageWrite()
            .stageAccess(Access::BufferIndirectRead).bufferLayout("u32")
            .transient(RenderGraphInitialization::FullOverwrite);
        auto& hlItems = reflection.addBufferOutput("hitLightingItems", "Compacted 24-byte ReSTIR hit-lighting bookmarks")
            .buffer(maxItems * kRestirHitLightingItemStride, kRestirHitLightingItemStride)
            .storageReadWrite().transient(RenderGraphInitialization::FullOverwrite);
        hlItems.extentSourceInput = "normal";
        hlItems.extentDivisor = ds;
    }

    if (expDiff) {
        auto& indirect = reflection.addTextureOutput("indirectDiffuse", "Unexposed ReSTIR indirect diffuse after receiver response")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        indirect.format = Format::RGBA16Sfloat;
        indirect.colorEncoding = DisplayColorEncoding::SceneLinear;
    }

    if (optionEnabled("exportIndirectIrradiance", false)) {
        auto& irr = reflection.addTextureOutput("indirectIrradiance", "Unexposed ReSTIR indirect irradiance over pi before material response")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        irr.format = Format::RGBA16Sfloat;
        irr.colorEncoding = DisplayColorEncoding::SceneLinear;
    }

    if (optionEnabled("exportColor", true)) {
        auto& color = reflection.addTextureOutput("color", "Unexposed scene color with ReSTIR indirect diffuse")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        color.format = Format::RGBA32Sfloat;
        color.colorEncoding = DisplayColorEncoding::SceneLinear;
    }

    if (optionEnabled("exportResolveVariance", false)) {
        reflection.addTextureOutput("resolveVariance", "Spatial upsample Welford relative variance for bilateral filtering")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite).format = Format::R16Sfloat;
    }

    if (optionEnabled("exportDebug", false)) {
        auto& dbg = reflection.addTextureOutput("reservoirDebug", "ReSTIR reservoir diagnostic (M, W, hitDistance, flags)")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        dbg.format = Format::RGBA16Sfloat;
    }

    if (optionEnabled("exportNRDInputs", false)) {
        auto addNrdOut = [&](const char* name, const char* desc, Format fmt, bool sceneLinear) {
            auto& f = reflection.addTextureOutput(name, desc)
                .storageWrite().stageAccess(Access::TextureSampleRead)
                .transient(RenderGraphInitialization::FullOverwrite);
            f.format = fmt;
            if (sceneLinear) { f.colorEncoding = DisplayColorEncoding::SceneLinear; }
        };
        addNrdOut("nrdNoisyDiffuse", "NRD RELAX/REBLUR packed noisy diffuse irradiance and hit distance",
            Format::RGBA16Sfloat, true);
        addNrdOut("nrdNoisySpecular", "NRD RELAX/REBLUR packed noisy rough specular radiance and hit distance",
            Format::RGBA16Sfloat, true);
        addNrdOut("nrdNormalRoughness", "NRD packed world normal and perceptual roughness",
            nrdNormalRoughnessFormat(), false);
        addNrdOut("nrdMotionVectors", "NRD 2D previous-minus-current screen UV motion vectors",
            Format::RGBA16Sfloat, false);
        addNrdOut("nrdViewZ", "NRD positive linear view depth (kNRDFP16Max on sky)",
            Format::R16Sfloat, false);
    }

    return reflection;
}

Result<> LumenReSTIRGatherPass::prepare(const RenderGraphCompileContext& context, std::string& log)
{
    const uint32_t ds = readDownsampleFactor();
    const uint32_t passes = readNumSpatialPasses();
    const uint32_t validateN = readValidateEveryNFrames();
    const uint32_t visMode = parseRestirVisibilityMode(properties());
    const uint32_t upMethod = parseRestirUpsampleMethod(properties());
    const uint32_t upSamples = std::clamp(properties().value("upsampleNumSamples", 12u), 1u, 16u);
    const bool tempResample = optionEnabled("temporalResampling", true);
    const bool dynReproj = optionEnabled("dynamicReprojection", false);
    const bool fastUpdate = optionEnabled("fastLightingUpdate", false);
    const bool roughSpec = optionEnabled("roughSpecular", false);
    const bool expDiff = optionEnabled("exportIndirectDiffuse", true);
    const bool expIrr = optionEnabled("exportIndirectIrradiance", false);
    const bool expColor = optionEnabled("exportColor", true);
    const bool expVar = optionEnabled("exportResolveVariance", false);
    const bool expDbg = optionEnabled("exportDebug", false);
    const bool expNrd = optionEnabled("exportNRDInputs", false);
    const bool wrc = optionEnabled("radianceCache", false);
    const bool fog = optionEnabled("heightFog", true);
    const bool hwAlphaTest = optionEnabled("hardwareAlphaTest", false);
    const bool hitLight = optionEnabled("hitLighting", false);
    const bool hwPosFetch = optionEnabled("hardwarePositionFetch", true);
    std::string backendLog;
    const auto hwBackend = parseLumenHardwareTraceBackendProperty(properties(), backendLog);
    const bool backendChanged = !hwBackend || *hwBackend != hardwareRayTracingBackend_;

    if (!initialSampleKernel_.valid() || ds != downsampleFactor_ || passes != numSpatialPasses_ ||
        validateN != validateEveryNFrames_ || visMode != spatialVisibilityMode_ || upMethod != upsampleMethod_ ||
        upSamples != upsampleNumSamples_ ||
        tempResample != temporalResampling_ || dynReproj != dynamicReprojection_ || fastUpdate != fastLightingUpdate_ ||
        roughSpec != roughSpecular_ || expDiff != exportIndirectDiffuse_ || expIrr != exportIndirectIrradiance_ ||
        expColor != exportColor_ || expVar != exportResolveVariance_ ||
        expDbg != exportDebug_ || expNrd != exportNRDInputs_ || wrc != radianceCache_ || fog != heightFog_ ||
        hwAlphaTest != hardwareAlphaTest_ || hitLight != hitLighting_ ||
        hwPosFetch != hardwarePositionFetch_ || backendChanged) {
        return compile(context, log);
    }
    return {};
}

Result<> LumenReSTIRGatherPass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    if (!context.device || !context.graphicsQueue) {
        log = "LumenReSTIRGatherPass requires a rendering device and a graphics queue";
        return makeError(Error::InvalidArgument);
    }
    const auto hwBackend = parseLumenHardwareTraceBackendProperty(properties(), log);
    if (!hwBackend) { return makeError(hwBackend.error()); }
    const auto hwPosFetch = parseLumenHardwarePositionFetchProperty(properties(), log);
    if (!hwPosFetch) { return makeError(hwPosFetch.error()); }
    if (auto r = validateLumenHardwareTraceCapabilities(context.device, log, *hwBackend); !r) {
        return r;
    }

    for (std::string_view key : {"temporalResampling", "spatialResampling", "dynamicReprojection",
             "fastLightingUpdate", "roughSpecular", "exportIndirectDiffuse", "exportIndirectIrradiance",
             "exportColor", "exportResolveVariance",
             "exportDebug", "exportNRDInputs", "radianceCache", "heightFog", "hardwareAlphaTest", "hitLighting", "asyncOverlap"}) {
        const auto it = properties().find(key);
        if (it != properties().end() && !it->is_boolean()) {
            log = "LumenReSTIRGatherPass property '" + std::string(key) + "' must be a boolean";
            return makeError(Error::InvalidArgument);
        }
    }

    if (const auto it = properties().find("downsampleFactor"); it != properties().end()) {
        if (!it->is_number_integer() || (it->get<int64_t>() != 1 && it->get<int64_t>() != 2)) {
            log = "LumenReSTIRGatherPass downsampleFactor must be 1 or 2";
            return makeError(Error::InvalidArgument);
        }
    }
    if (const auto it = properties().find("spatialVisibility"); it != properties().end()) {
        if (!it->is_string() || (it->get_ref<const std::string&>() != "none" &&
                it->get_ref<const std::string&>() != "screenHZB" &&
                it->get_ref<const std::string&>() != "hwrtFinal" &&
                it->get_ref<const std::string&>() != "hwrtLazy")) {
            log = "LumenReSTIRGatherPass spatialVisibility must be one of none, screenHZB, hwrtFinal, hwrtLazy";
            return makeError(Error::InvalidArgument);
        }
    }
    if (const auto it = properties().find("upsampleMethod"); it != properties().end()) {
        if (!it->is_string() || (it->get_ref<const std::string&>() != "spiral" &&
                it->get_ref<const std::string&>() != "jitteredBilinear" &&
                it->get_ref<const std::string&>() != "passthrough")) {
            log = "LumenReSTIRGatherPass upsampleMethod must be one of spiral, jitteredBilinear, passthrough";
            return makeError(Error::InvalidArgument);
        }
    }

    try {
        downsampleFactor_ = readDownsampleFactor();
        temporalResampling_ = optionEnabled("temporalResampling", true);
        numSpatialPasses_ = readNumSpatialPasses();
        numSpatialSamples_ = std::clamp(properties().value("numSpatialSamples", 4u), 1u, 8u);
        validateEveryNFrames_ = readValidateEveryNFrames();
        spatialVisibilityMode_ = parseRestirVisibilityMode(properties());
        upsampleMethod_ = parseRestirUpsampleMethod(properties());
        upsampleNumSamples_ = std::clamp(properties().value("upsampleNumSamples", 12u), 1u, 16u);
        fixedJitterIndex_ = properties().value("fixedJitterIndex", -1);
        maxTraceDistance_ = properties().value("maxTraceDistance", 40.0f);
        maxRayIntensity_ = properties().value("maxRayIntensity", 40.0f);
        maxTemporalM_ = static_cast<float>(std::clamp(properties().value("maxTemporalM", 20u), 1u, 64u));
        spatialKernelRadius_ = properties().value("spatialKernelRadius", 0.05f);
        spatialRadiusDecay_ = properties().value("spatialRadiusDecay", 0.5f);
        resamplingAngleThresholdDeg_ = properties().value("resamplingAngleThresholdDeg", 25.0f);
        resamplingPlaneErrorThreshold_ = properties().value("resamplingPlaneErrorThreshold", 0.01f);
        upsampleKernelSize_ = properties().value("upsampleKernelSize", 2.5f);
        upsampleDepthWeightScale_ = properties().value("upsampleDepthWeightScale", 100000.0f);
        upsampleNormalWeightPower_ = properties().value("upsampleNormalWeightPower", 8.0f);
        rayBias_ = properties().value("rayBias", 0.005f);
        minSurfaceCacheDistance_ = properties().value("minSurfaceCacheDistance", 0.02f);
        screenTraceRelativeDepthThickness_ = properties().value("screenTraceRelativeDepthThickness", 0.02f);
        screenOcclusionMaxDistance_ = properties().value("screenOcclusionMaxDistance", 2.0f);
    } catch (const RenderGraphProperties::exception& e) {
        log = "Invalid LumenReSTIRGatherPass properties: " + std::string(e.what());
        return makeError(Error::InvalidArgument);
    }

    if (!(std::isfinite(maxTraceDistance_) && maxTraceDistance_ >= 0.01f) ||
        !(std::isfinite(maxRayIntensity_) && maxRayIntensity_ > 0.0f && maxRayIntensity_ <= 64000.0f) ||
        !(std::isfinite(spatialKernelRadius_) && spatialKernelRadius_ > 0.0f && spatialKernelRadius_ <= 0.5f) ||
        !(std::isfinite(spatialRadiusDecay_) && spatialRadiusDecay_ >= 0.1f && spatialRadiusDecay_ <= 1.0f) ||
        !(std::isfinite(resamplingAngleThresholdDeg_) && resamplingAngleThresholdDeg_ > 0.0f && resamplingAngleThresholdDeg_ <= 90.0f) ||
        !(std::isfinite(resamplingPlaneErrorThreshold_) && resamplingPlaneErrorThreshold_ > 0.0f) ||
        !(std::isfinite(upsampleKernelSize_) && upsampleKernelSize_ >= 0.5f && upsampleKernelSize_ <= 16.0f) ||
        !(std::isfinite(rayBias_) && rayBias_ >= 0.0005f)) {
        log = "LumenReSTIRGatherPass numeric parameters out of valid range";
        return makeError(Error::InvalidArgument);
    }

    dynamicReprojection_ = optionEnabled("dynamicReprojection", false);
    fastLightingUpdate_ = optionEnabled("fastLightingUpdate", false);
    roughSpecular_ = optionEnabled("roughSpecular", false);
    exportIndirectDiffuse_ = optionEnabled("exportIndirectDiffuse", true);
    exportIndirectIrradiance_ = optionEnabled("exportIndirectIrradiance", false);
    exportColor_ = optionEnabled("exportColor", true);
    exportResolveVariance_ = optionEnabled("exportResolveVariance", false);
    exportDebug_ = optionEnabled("exportDebug", false);
    exportNRDInputs_ = optionEnabled("exportNRDInputs", false);
    if (!exportIndirectDiffuse_ && (exportColor_ || (!exportIndirectIrradiance_ && !exportNRDInputs_))) {
        log = "LumenReSTIRGatherPass exportIndirectDiffuse=false requires exportColor=false and exportIndirectIrradiance or exportNRDInputs";
        return makeError(Error::InvalidArgument);
    }
    radianceCache_ = optionEnabled("radianceCache", false);
    heightFog_ = optionEnabled("heightFog", true);
    hardwareAlphaTest_ = optionEnabled("hardwareAlphaTest", false);
    hitLighting_ = optionEnabled("hitLighting", false);
    hardwarePositionFetch_ = *hwPosFetch;
    hardwareRayTracingBackend_ = *hwBackend;

    device_ = context.device;
    hardwareBindingMode_ = resolveLumenHardwareTraceBindingMode(
        *device_, hardwareRayTracingBackend_, hardwarePositionFetch_, hardwareAlphaTest_, hitLighting_);
    lastContent_.reset();
    prevTemporalIndex_ = 0u;
    celestialMotion_.reset();
    if (auto r = history_.initialize(*device_); !r) { return r; }

    auto bnVec2 = loadLumenBlueNoise(*device_, *context.graphicsQueue, LumenBlueNoise::Vec2, log);
    if (!bnVec2) { return makeError(bnVec2.error()); }
    blueNoiseVec2_ = std::move(*bnVec2);

    auto bnScalar = loadLumenBlueNoise(*device_, *context.graphicsQueue, LumenBlueNoise::Scalar, log);
    if (!bnScalar) { return makeError(bnScalar.error()); }
    blueNoiseScalar_ = std::move(*bnScalar);

    const bool validateNeedsMaterials = hardwareAlphaTest_ || hitLighting_;
    std::vector<SlangMacroDefine> validateHwrtDefines{{"METALLIC_LUMEN_RESTIR_HWRT", "1"}};
    std::vector<const char*> validateHwrtCapabilities;
    appendLumenHardwareTraceShaderOptions(
        *device_, validateHwrtDefines, validateHwrtCapabilities,
        hardwarePositionFetch_, hardwareAlphaTest_, hitLighting_, hardwareRayTracingBackend_);

    // Initial ReSTIR Pass 1A never inlines Hit-Lighting (only SurfaceCache + optional Tier B Alpha-Mask);
    // when hitLighting_ is enabled, Pass 1A emits compact 24B bookmarks evaluated indirectly in Pass 1B.
    std::vector<SlangMacroDefine> initialHwrtDefines{{"METALLIC_LUMEN_RESTIR_HWRT", "1"}};
    std::vector<const char*> initialHwrtCapabilities;
    appendLumenHardwareTraceShaderOptions(
        *device_, initialHwrtDefines, initialHwrtCapabilities,
        hardwarePositionFetch_, hardwareAlphaTest_, false, hardwareRayTracingBackend_);
    if (hitLighting_) {
        initialHwrtDefines.push_back({"METALLIC_LUMEN_HWRT_HIT_BOOKMARK", "1"});
        initialHwrtDefines.push_back({"METALLIC_LUMEN_RESTIR_COMPACT_HIT_LIGHTING", "1"});
    }

    // Spatial HWRT visibility never invokes Hit-Lighting, only optional Tier B Alpha-Mask.
    std::vector<SlangMacroDefine> spatialHwrtDefines{{"METALLIC_LUMEN_RESTIR_HWRT", "1"}};
    std::vector<const char*> spatialHwrtCapabilities;
    appendLumenHardwareTraceShaderOptions(
        *device_, spatialHwrtDefines, spatialHwrtCapabilities,
        hardwarePositionFetch_, hardwareAlphaTest_, false, hardwareRayTracingBackend_);

    auto& registry = ShaderRegistry::instance();
    const auto compileHwrtStage = [&](const char* entry, const char* debugName, ParameterABI abi,
                                      const std::vector<SlangMacroDefine>& defines,
                                      const std::vector<const char*>& capabilities,
                                      ComputeKernel& outKernel) -> Result<> {
        return registry.getComputeKernel(*device_,
            {.moduleName = kLumenReSTIRShaderModule, .entryPointName = entry,
                .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                .capabilities = capabilities,
                .macroDefines = defines},
            {.parameters = abi, .debugName = debugName},
            outKernel, log);
    };
    const auto compilePureComputeStage = [&](const char* entry, const char* debugName, ParameterABI abi,
                                             std::span<const SlangMacroDefine> defines,
                                             ComputeKernel& outKernel) -> Result<> {
        return registry.getComputeKernel(*device_,
            {.moduleName = kLumenReSTIRShaderModule, .entryPointName = entry,
                .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                .macroDefines = defines},
            {.parameters = abi, .debugName = debugName},
            outKernel, log);
    };

    const ParameterABI validateAbi = validateNeedsMaterials
        ? parameterAbi<LumenReSTIRValidateMaterialParams>(kLumenReSTIRValidateMaterialABI)
        : parameterAbi<LumenReSTIRValidateParams>(kLumenReSTIRValidateABI);
    const ParameterABI initialSampleAbi = hardwareAlphaTest_
        ? (hitLighting_
            ? parameterAbi<LumenReSTIRInitialSampleMaterialCompactParams>(kLumenReSTIRInitialSampleMaterialCompactABI)
            : parameterAbi<LumenReSTIRInitialSampleMaterialParams>(kLumenReSTIRInitialSampleMaterialABI))
        : (hitLighting_
            ? parameterAbi<LumenReSTIRInitialSampleCompactParams>(kLumenReSTIRInitialSampleCompactABI)
            : parameterAbi<LumenReSTIRInitialSampleParams>(kLumenReSTIRInitialSampleABI));
    const ParameterABI spatialHwrtAbi = hardwareAlphaTest_
        ? parameterAbi<LumenReSTIRSpatialResampleMaterialParams>(kLumenReSTIRSpatialResampleMaterialABI)
        : parameterAbi<LumenReSTIRSpatialResampleHwrtParams>(kLumenReSTIRSpatialResampleHwrtABI);

    if (auto r = compileHwrtStage("lumenReSTIRValidateMain", "LumenReSTIRValidate",
            validateAbi, validateHwrtDefines, validateHwrtCapabilities, validateKernel_); !r) { return r; }
    if (auto r = compileHwrtStage("lumenReSTIRInitialSampleMain",
            hitLighting_ ? "LumenReSTIRInitialSampleCompact" : "LumenReSTIRInitialSample",
            initialSampleAbi, initialHwrtDefines, initialHwrtCapabilities, initialSampleKernel_); !r) { return r; }
    if (hitLighting_) {
        const auto hlDispatchAbi = parameterAbi<LumenReSTIRHitLightingDispatchParams>(kLumenReSTIRHitLightingDispatchABI);
        if (auto r = compilePureComputeStage("lumenReSTIRInitHitLightingCountMain", "LumenReSTIRInitHitLightingCount",
                hlDispatchAbi, {}, initHitLightingCountKernel_); !r) { return r; }
        if (auto r = compilePureComputeStage("lumenReSTIRSetupHitLightingArgsMain", "LumenReSTIRSetupHitLightingArgs",
                hlDispatchAbi, {}, setupHitLightingArgsKernel_); !r) { return r; }
        if (auto r = compileHwrtStage("lumenReSTIRHitLightingMain", "LumenReSTIRHitLighting",
                parameterAbi<LumenReSTIRHitLightingParams>(kLumenReSTIRHitLightingABI),
                validateHwrtDefines, validateHwrtCapabilities, hitLightingKernel_); !r) { return r; }
    }
    if (auto r = compilePureComputeStage("lumenReSTIRTemporalResampleMain", "LumenReSTIRTemporalResample",
            parameterAbi<LumenReSTIRTemporalResampleParams>(kLumenReSTIRTemporalResampleABI), {}, temporalResampleKernel_); !r) { return r; }
    if (auto r = compilePureComputeStage("lumenReSTIRSpatialResampleMain", "LumenReSTIRSpatialResampleNoHwrt",
            parameterAbi<LumenReSTIRSpatialResampleBaseParams>(kLumenReSTIRSpatialResampleNoHwrtABI), {}, spatialResampleNoHwrtKernel_); !r) { return r; }
    if (spatialVisibilityMode_ == kRestirVisibilityHwrtFinal || spatialVisibilityMode_ == kRestirVisibilityHwrtLazy) {
        if (auto r = compileHwrtStage("lumenReSTIRSpatialResampleMain", "LumenReSTIRSpatialResampleHwrt",
                spatialHwrtAbi, spatialHwrtDefines, spatialHwrtCapabilities, spatialResampleHwrtKernel_); !r) { return r; }
    }
    const uint32_t effectiveUpsampleMethod =
        (downsampleFactor_ == 1u && upsampleMethod_ != kRestirUpsampleSpiral) ? kRestirUpsamplePassthrough : upsampleMethod_;
    const char* upsampleMethodStr = effectiveUpsampleMethod == kRestirUpsampleJitteredBilinear ? "0"
        : (effectiveUpsampleMethod == kRestirUpsampleSpiral ? "1" : "2");
    const std::string upsampleNumTapsStr = std::to_string(upsampleNumSamples_);
    std::vector<SlangMacroDefine> upsampleDefines{
        {"METALLIC_LUMEN_RESTIR_UPSAMPLE_METHOD", upsampleMethodStr},
        {"METALLIC_LUMEN_RESTIR_UPSAMPLE_NUM_TAPS", upsampleNumTapsStr.c_str()},
        {"METALLIC_LUMEN_RESTIR_UPSAMPLE_ROUGH_SPEC", roughSpecular_ ? "1" : "0"},
        {"METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_DIFFUSE", exportIndirectDiffuse_ ? "1" : "0"},
        {"METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_IRRADIANCE", exportIndirectIrradiance_ ? "1" : "0"},
        {"METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_COLOR", exportColor_ ? "1" : "0"},
        {"METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_VARIANCE", exportResolveVariance_ ? "1" : "0"},
        {"METALLIC_LUMEN_RESTIR_UPSAMPLE_WRITE_DEBUG", exportDebug_ ? "1" : "0"},
        {"METALLIC_LUMEN_RESTIR_UPSAMPLE_FAST_UPDATE", fastLightingUpdate_ ? "1" : "0"},
    };
    if (exportNRDInputs_) {
        upsampleDefines.push_back({"METALLIC_LUMEN_RESTIR_EXPORT_NRD", "1"});
        if (auto r = compilePureComputeStage("lumenReSTIRUpsampleIntegrateMain", "LumenReSTIRUpsampleIntegrateNRD",
                parameterAbi<LumenReSTIRUpsampleNRDParams>(kLumenReSTIRUpsampleNRDABI), upsampleDefines, upsampleKernel_); !r) {
            return r;
        }
    } else if (auto r = compilePureComputeStage("lumenReSTIRUpsampleIntegrateMain", "LumenReSTIRUpsampleIntegrate",
            parameterAbi<LumenReSTIRUpsampleParams>(kLumenReSTIRUpsampleABI), upsampleDefines, upsampleKernel_); !r) {
        return r;
    }

    return {};
}

Result<> LumenReSTIRGatherPass::execute(RenderGraphExecutionContext& context)
{
    const auto* view = context.viewConstants();
    auto* viewBuffer = context.viewConstantsBuffer();
    if (!view || !viewBuffer) {
        spdlog::error("LumenReSTIRGatherPass requires graph view constants");
        return makeError(Error::InvalidArgument);
    }

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }

    const auto posTex = context.inputTexture("position");
    const auto depthTex = context.inputTexture("sceneDepth");
    if (!posTex.valid() && !depthTex.valid()) {
        spdlog::error("LumenReSTIRGatherPass requires either position or sceneDepth input");
        return makeError(Error::InvalidArgument);
    }
    const bool useSceneDepth = !posTex.valid();
    const auto prevPosTex = dynamicReprojection_ ? context.inputTexture("previousPosition") : decltype(posTex){};
    const auto motionTex = dynamicReprojection_ ? context.inputTexture("motionVectors") : decltype(posTex){};
    if (dynamicReprojection_ && !prevPosTex.valid() && !motionTex.valid()) {
        spdlog::error("LumenReSTIRGatherPass dynamicReprojection requires either previousPosition or motionVectors input");
        return makeError(Error::InvalidArgument);
    }
    const bool useMotionVectors = dynamicReprojection_ && !prevPosTex.valid();

    const auto normalTex = context.inputTexture("normal");
    const auto resTex = context.outputTexture("reservoirGeomA");
    const uint32_t width = normalTex.desc().width;
    const uint32_t height = normalTex.desc().height;
    const uint32_t resW = resTex.desc().width;
    const uint32_t resH = resTex.desc().height;

    const auto* world = context.world();
    const auto* scene = world ? world->scene() : context.runtimeScene();
    const auto* globalHistory = context.historyResources();
    const uint64_t reprojectionRevision = globalHistory
        ? (dynamicReprojection_ ? globalHistory->motionReprojectionInvalidationRevision()
            : globalHistory->sunLightingReprojectionInvalidationRevision())
        : 0;
    const float sunIrradianceMax = world ? world->sunIrradianceMax() : 0.0f;
    const ShaderLumenHeightFogParams heightFogParams = world
        ? packLumenHeightFogParams(world->environmentSnapshot(), heightFog_)
        : ShaderLumenHeightFogParams{};

    const ReSTIRHistoryContent content{
        .reprojectionRevision = reprojectionRevision,
        .sceneIdentity = scene ? scene->resourceIdentity() : 0,
        .sceneLifetimeRevision = dynamicReprojection_ && scene ? scene->sceneGraph().lifetimeRevision() : 0,
        .sceneStructuralRevision = dynamicReprojection_ && scene ? scene->sceneGraph().structuralRevision() : 0,
        .sceneContentRevision = scene ? scene->contentRevision() : 0,
        .geometryTransformRevision = !dynamicReprojection_ && scene ? scene->geometryTransformRevision() : 0,
        .visibilityRevision = scene ? scene->visibilityRevision() : 0,
        .nonSunLightingRevision = world ? world->nonSunLightingRevision() : 0,
        .environmentRevision = world ? world->environmentRevision() : 0,
        .width = width,
        .height = height,
        .reservoirWidth = resW,
        .reservoirHeight = resH,
        .downsampleFactor = downsampleFactor_,
        .cameraCutSerial = view->frame[3],
        .heightFog = lumenHeightFogHistoryKey(heightFogParams),
    };

    const std::string scope = "LumenReSTIRGather." + context.passName() + ".";
    const std::array histNames{
        scope + "reservoirGeom",
        scope + "reservoirRadiance",
        scope + "downsampledGeom",
    };
    const std::array histFormats{
        Format::RGBA32Uint,
        Format::RGBA16Sfloat,
        Format::RG32Uint,
    };

    history_.beginFrame(context.frameIndex());
    const bool historyReset = lastContent_ != content || lastFrame_ + 1 != context.frameIndex() ||
        view->frame[1] == 0 || lumenGlobalSunLightingChanged(previousSunIrradianceMax_, sunIrradianceMax);
    if (historyReset) {
        history_.invalidateAll();
    }

    const LumenCelestialMotionSample celestialSample = world
        ? sampleLumenCelestialMotion(world->environmentSnapshot(), sunIrradianceMax)
        : LumenCelestialMotionSample{};
    const float globalLightingFastUpdate = celestialMotion_.update(celestialSample, !historyReset);

    for (size_t i = 0; i < histNames.size(); ++i) {
        const TextureDesc desc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
            .format = histFormats[i],
            .width = resW,
            .height = resH,
            .depth = 1,
            .mipCount = 1,
            .layerCount = 1,
            .memoryLocation = MemoryLocation::Device,
        };
        if (auto r = history_.ensureTexture(histNames[i], desc, TextureViewDesc{.format = desc.format}); !r) {
            return r;
        }
    }

    const auto currResGeom  = history_.texture(histNames[0], HistorySlot::Current);
    const auto currResRad   = history_.texture(histNames[1], HistorySlot::Current);
    const auto currDownGeom = history_.texture(histNames[2], HistorySlot::Current);

    const auto prevResGeom  = history_.texture(histNames[0], HistorySlot::Previous);
    const auto prevResRad   = history_.texture(histNames[1], HistorySlot::Previous);
    const auto prevDownGeom = history_.texture(histNames[2], HistorySlot::Previous);

    const bool historyValid = !historyReset && prevResGeom.valid && prevResRad.valid && prevDownGeom.valid;

    auto& commands = context.commandBuffer();
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));

    auto hwTrace = bindLumenHardwareTrace(context, writer, 0.05f, 0.01f, 0.10f, hardwareBindingMode_);
    if (!hwTrace) { return makeError(hwTrace.error()); }

    const LumenSkyParameters sky = context.resources<EnvironmentResourceSet>() != nullptr
        ? bindLumenSky(context, writer) : LumenSkyParameters{};

    const bool needsMaterials = hardwareAlphaTest_ || hitLighting_;
    ShaderLumenHardwareMaterialBindings hwMaterial{};
    if (needsMaterials) {
        auto mat = bindLumenHardwareMaterial(context, writer, &sky, hardwareBindingMode_);
        if (!mat) { return makeError(mat.error()); }
        hwMaterial = *mat;
    }

    const auto sampledIn = [&](const char* name) { return writer.sampledImageHandle(context.inputTexture(name).view()); };
    const auto sampledOut = [&](const char* name) { return writer.sampledImageHandle(context.outputTexture(name).view()); };
    const auto storageOut = [&](const char* name) { return writer.storageImageHandle(context.outputTexture(name).view()); };

    const uint32_t temporalIndex = fixedJitterIndex_ >= 0
        ? static_cast<uint32_t>(fixedJitterIndex_)
        : static_cast<uint32_t>(context.frameIndex());

    const uint32_t traceFlags = (radianceCache_ ? kRestirTraceFlagHasWRC : 0u) |
        (heightFog_ ? kRestirTraceFlagHeightFog : 0u);
    const ShaderBuffer cacheIndir = radianceCache_ ? writer.buffer(context.inputBuffer("cacheIndirection").buffer()) : ShaderBuffer{};
    const ShaderBuffer cacheClips = radianceCache_ ? writer.buffer(context.inputBuffer("cacheClipmaps").buffer()) : ShaderBuffer{};
    const ShaderSampledImage cacheRad = radianceCache_ ? sampledIn("cacheRadiance") : ShaderSampledImage{};

    const float normalDotThreshold = std::cos(resamplingAngleThresholdDeg_ * (std::numbers::pi_v<float> / 180.0f));
    const uint32_t resGroupsX = (resW + 7u) / 8u;
    const uint32_t resGroupsY = (resH + 7u) / 8u;
    const uint32_t fullGroupsX = (width + 7u) / 8u;
    const uint32_t fullGroupsY = (height + 7u) / 8u;

    using Access = RenderGraphResourceAccess;
    const auto importTex = [](std::string_view name, const HistoryTextureRef& tex) {
        return RenderGraphTextureImport{name, tex.texture, tex.view, tex.state, ResourceState::ShaderRead};
    };

    std::vector<RenderGraphTextureImport> importedTextures{
        importTex("currReservoirGeom", currResGeom),
        importTex("currReservoirRadiance", currResRad),
        importTex("currDownsampledGeom", currDownGeom),
    };
    if (historyValid) {
        importedTextures.push_back(importTex("prevReservoirGeom", prevResGeom));
        importedTextures.push_back(importTex("prevReservoirRadiance", prevResRad));
        importedTextures.push_back(importTex("prevDownsampledGeom", prevDownGeom));
    }

    const auto appendHwrtUses = [&](std::vector<RenderGraphStageUse>& uses) {
        uses.insert(uses.end(), {
            {"accelerationStructure", Access::AccelerationStructureShaderRead},
            {"cards", Access::BufferStorageRead},
            {"cardScene", Access::BufferStorageRead},
            {"cardDepth", Access::TextureSampleRead},
            {"cardLighting", Access::TextureSampleRead},
        });
    };
    const auto appendWrcUses = [&](std::vector<RenderGraphStageUse>& uses) {
        if (!radianceCache_) { return; }
        uses.insert(uses.end(), {
            {"cacheIndirection", Access::BufferStorageRead},
            {"cacheClipmaps", Access::BufferStorageRead},
            {"cacheRadiance", Access::TextureSampleRead},
        });
    };

    std::vector<RenderGraphStage> stages;

    // ------------------------------------------------------------------------
    // Stage 0 (Optional): Periodic Hardware Validation of Temporal History
    // ------------------------------------------------------------------------
    const bool runValidation = historyValid && temporalResampling_ &&
        validateEveryNFrames_ > 0u && (context.frameIndex() % validateEveryNFrames_) == 0u;
    EncodedParameters encodedValidate{};
    std::vector<RenderGraphStageUse> validateUses;
    if (runValidation) {
        const LumenReSTIRValidateParams valParams{
            .hwTrace = *hwTrace,
            .heightFog = heightFogParams,
            .sky = sky,
            .prevReservoirGeom = writer.sampledImageHandle(prevResGeom.view),
            .prevReservoirRadiance = writer.sampledImageHandle(prevResRad.view),
            .prevDownsampledGeom = writer.sampledImageHandle(prevDownGeom.view),
            .outReservoirGeom = storageOut("reservoirGeomB"),
            .outReservoirRadiance = storageOut("reservoirRadianceB"),
            .cacheIndirection = cacheIndir,
            .cacheClipmaps = cacheClips,
            .cacheRadiance = cacheRad,
            .view = writer.buffer(viewBuffer),
            .width = width,
            .height = height,
            .reservoirWidth = resW,
            .reservoirHeight = resH,
            .downsampleFactor = downsampleFactor_,
            .prevTemporalIndex = prevTemporalIndex_,
            .flags = traceFlags,
            .maxTraceDistance = maxTraceDistance_,
            .maxRayIntensity = maxRayIntensity_,
            .rayBias = rayBias_,
            .minSurfaceCacheDistance = minSurfaceCacheDistance_,
        };
        auto enc = needsMaterials
            ? writer.encode(LumenReSTIRValidateMaterialParams{valParams, hwMaterial}, kLumenReSTIRValidateMaterialABI)
            : writer.encode(valParams, kLumenReSTIRValidateABI);
        if (!enc) { return makeError(enc.error()); }
        encodedValidate = *enc;
        appendHwrtUses(validateUses);
        appendWrcUses(validateUses);
        validateUses.insert(validateUses.end(), {
            {"prevReservoirGeom", Access::TextureSampleRead},
            {"prevReservoirRadiance", Access::TextureSampleRead},
            {"prevDownsampledGeom", Access::TextureSampleRead},
            {"reservoirGeomB", Access::TextureStorageWrite},
            {"reservoirRadianceB", Access::TextureStorageWrite},
        });
        stages.push_back({"Validate ReSTIR temporal reservoir history", validateUses,
            [&](CommandBuffer& cmd) { return validateKernel_.dispatch(cmd, encodedValidate, resGroupsX, resGroupsY, 1); }});
    }

    // ------------------------------------------------------------------------
    // Stage 1: Fused Downsample + Initial Sampling via Inline RayQuery
    //          (Two-Pass Compacted Hit-Lighting when hitLighting_ is enabled)
    // ------------------------------------------------------------------------
    const uint32_t maxHitLightingItems = std::max<uint32_t>(resW * resH, 1u);
    EncodedParameters encodedHitLightingDispatch{};
    EncodedParameters encodedHitLightingEval{};
    std::vector<RenderGraphStageUse> initHitCountUses;
    std::vector<RenderGraphStageUse> setupHitArgsUses;
    std::vector<RenderGraphStageUse> hitLightingEvalUses;
    if (hitLighting_) {
        auto encDisp = writer.encode(LumenReSTIRHitLightingDispatchParams{
            .hitLightingCount = writer.buffer(context.outputBuffer("hitLightingWorkCount").buffer()),
            .hitLightingArgs = writer.buffer(context.outputBuffer("hitLightingDispatchArgs").buffer()),
            .maxItems = maxHitLightingItems,
            .pad0 = 0u,
        }, kLumenReSTIRHitLightingDispatchABI);
        if (!encDisp) { return makeError(encDisp.error()); }
        encodedHitLightingDispatch = *encDisp;
        initHitCountUses.push_back({"hitLightingWorkCount", Access::BufferStorageWrite});
        stages.push_back({"Initialize ReSTIR hit-lighting count", initHitCountUses,
            [&](CommandBuffer& cmd) { return initHitLightingCountKernel_.dispatch(cmd, encodedHitLightingDispatch, 1u, 1u, 1u); }});
    }

    const ShaderSampledImage posSampled = useSceneDepth ? sampledIn("normal") : sampledIn("position");
    const ShaderSampledImage sceneDepthSampled = useSceneDepth ? sampledIn("sceneDepth") : ShaderSampledImage{};
    const ShaderSampledImage motionVectorsSampled = useMotionVectors ? sampledIn("motionVectors") : ShaderSampledImage{};

    const LumenReSTIRInitialSampleParams initParams{
        .hwTrace = *hwTrace,
        .heightFog = heightFogParams,
        .sky = sky,
        .position = posSampled,
        .normal = sampledIn("normal"),
        .blueNoiseVec2 = writer.sampledImageHandle(blueNoiseVec2_.get()),
        .outDownsampledGeom = writer.storageImageHandle(currDownGeom.view),
        .outReservoirGeom = storageOut("reservoirGeomA"),
        .outReservoirRadiance = storageOut("reservoirRadianceA"),
        .cacheIndirection = cacheIndir,
        .cacheClipmaps = cacheClips,
        .cacheRadiance = cacheRad,
        .width = width,
        .height = height,
        .reservoirWidth = resW,
        .reservoirHeight = resH,
        .downsampleFactor = downsampleFactor_,
        .temporalIndex = temporalIndex,
        .flags = traceFlags | (useSceneDepth ? kRestirTraceFlagUseSceneDepth : 0u),
        .maxTraceDistance = maxTraceDistance_,
        .maxRayIntensity = maxRayIntensity_,
        .rayBias = rayBias_,
        .minSurfaceCacheDistance = minSurfaceCacheDistance_,
        .sceneDepth = sceneDepthSampled,
        .view = writer.buffer(viewBuffer),
        .initPad0 = 0u,
        .initPad1 = 0u,
    };
    const LumenReSTIRInitialHitLightingTail hitLightingTail = hitLighting_
        ? LumenReSTIRInitialHitLightingTail{
            .hitLightingCount = writer.buffer(context.outputBuffer("hitLightingWorkCount").buffer()),
            .hitLightingItems = writer.buffer(context.outputBuffer("hitLightingItems").buffer()),
            .maxHitLightingItems = maxHitLightingItems,
            .compactPad0 = 0u,
        }
        : LumenReSTIRInitialHitLightingTail{};
    auto encodedInit = hardwareAlphaTest_
        ? (hitLighting_
            ? writer.encode(LumenReSTIRInitialSampleMaterialCompactParams{{initParams, hwMaterial}, hitLightingTail},
                kLumenReSTIRInitialSampleMaterialCompactABI)
            : writer.encode(LumenReSTIRInitialSampleMaterialParams{initParams, hwMaterial},
                kLumenReSTIRInitialSampleMaterialABI))
        : (hitLighting_
            ? writer.encode(LumenReSTIRInitialSampleCompactParams{initParams, hitLightingTail},
                kLumenReSTIRInitialSampleCompactABI)
            : writer.encode(initParams, kLumenReSTIRInitialSampleABI));
    if (!encodedInit) { return makeError(encodedInit.error()); }
    std::vector<RenderGraphStageUse> initUses{
        {useSceneDepth ? "sceneDepth" : "position", Access::TextureSampleRead},
        {"normal", Access::TextureSampleRead},
        {"currDownsampledGeom", Access::TextureStorageWrite},
        {"reservoirGeomA", Access::TextureStorageWrite},
        {"reservoirRadianceA", Access::TextureStorageWrite},
    };
    if (hitLighting_) {
        initUses.push_back({"hitLightingWorkCount", Access::BufferStorageReadWrite});
        initUses.push_back({"hitLightingItems", Access::BufferStorageWrite});
    }
    appendHwrtUses(initUses);
    appendWrcUses(initUses);
    stages.push_back({"Initial ReSTIR sampling (Inline RayQuery)", initUses,
        [&](CommandBuffer& cmd) { return initialSampleKernel_.dispatch(cmd, *encodedInit, resGroupsX, resGroupsY, 1); }});

    if (hitLighting_) {
        setupHitArgsUses.insert(setupHitArgsUses.end(), {
            {"hitLightingWorkCount", Access::BufferStorageRead},
            {"hitLightingDispatchArgs", Access::BufferStorageWrite},
        });
        stages.push_back({"Set up ReSTIR hit-lighting dispatch", setupHitArgsUses,
            [&](CommandBuffer& cmd) { return setupHitLightingArgsKernel_.dispatch(cmd, encodedHitLightingDispatch, 1u, 1u, 1u); }});

        auto encEval = writer.encode(LumenReSTIRHitLightingParams{
            .hwTrace = *hwTrace,
            .heightFog = heightFogParams,
            .hwMaterial = hwMaterial,
            .hitLightingCount = hitLightingTail.hitLightingCount,
            .hitLightingItems = hitLightingTail.hitLightingItems,
            .downsampledGeom = writer.sampledImageHandle(currDownGeom.view),
            .view = writer.buffer(viewBuffer),
            .outReservoirGeom = storageOut("reservoirGeomA"),
            .outReservoirRadiance = storageOut("reservoirRadianceA"),
            .width = width,
            .height = height,
            .downsampleFactor = downsampleFactor_,
            .temporalIndex = temporalIndex,
            .flags = traceFlags,
            .maxItems = maxHitLightingItems,
            .maxRayIntensity = maxRayIntensity_,
            .rayBias = rayBias_,
            .pad0 = 0u,
            .pad1 = 0u,
        }, kLumenReSTIRHitLightingABI);
        if (!encEval) { return makeError(encEval.error()); }
        encodedHitLightingEval = *encEval;

        appendHwrtUses(hitLightingEvalUses);
        hitLightingEvalUses.insert(hitLightingEvalUses.end(), {
            {"hitLightingDispatchArgs", Access::BufferIndirectRead},
            {"hitLightingWorkCount", Access::BufferStorageRead},
            {"hitLightingItems", Access::BufferStorageRead},
            {"currDownsampledGeom", Access::TextureSampleRead},
            {"reservoirGeomA", Access::TextureStorageReadWrite},
            {"reservoirRadianceA", Access::TextureStorageWrite},
        });
        stages.push_back({"Evaluate compacted ReSTIR Hit-Lighting", hitLightingEvalUses,
            [&](CommandBuffer& cmd) -> Result<> {
                const auto dispatch = context.outputBuffer("hitLightingDispatchArgs").buffer()->slice({0u, 3u * sizeof(uint32_t)});
                if (!dispatch) { return makeError(dispatch.error()); }
                return hitLightingKernel_.dispatchIndirect(cmd, encodedHitLightingEval, *dispatch);
            }});
    }

    // ------------------------------------------------------------------------
    // Stage 2: Temporal Resampling (writes Temporal History BEFORE Spatial!)
    // ------------------------------------------------------------------------
    const ShaderSampledImage histGeomSampled = historyValid
        ? (runValidation ? sampledOut("reservoirGeomB") : writer.sampledImageHandle(prevResGeom.view))
        : sampledOut("reservoirGeomA");
    const ShaderSampledImage histRadSampled = historyValid
        ? (runValidation ? sampledOut("reservoirRadianceB") : writer.sampledImageHandle(prevResRad.view))
        : sampledOut("reservoirRadianceA");
    const ShaderSampledImage prevPosSampled = (dynamicReprojection_ && !useMotionVectors)
        ? sampledIn("previousPosition") : posSampled;

    const LumenReSTIRTemporalResampleParams tempParams{
        .initReservoirGeom = sampledOut("reservoirGeomA"),
        .initReservoirRadiance = sampledOut("reservoirRadianceA"),
        .downsampledGeom = writer.sampledImageHandle(currDownGeom.view),
        .prevReservoirGeom = histGeomSampled,
        .prevReservoirRadiance = histRadSampled,
        .prevDownsampledGeom = historyValid ? writer.sampledImageHandle(prevDownGeom.view) : writer.sampledImageHandle(currDownGeom.view),
        .previousPosition = prevPosSampled,
        .blueNoiseScalar = writer.sampledImageHandle(blueNoiseScalar_.get()),
        .view = writer.buffer(viewBuffer),
        .outReservoirGeom = writer.storageImageHandle(currResGeom.view),
        .outReservoirRadiance = writer.storageImageHandle(currResRad.view),
        .width = width,
        .height = height,
        .reservoirWidth = resW,
        .reservoirHeight = resH,
        .prevReservoirWidth = resW,
        .prevReservoirHeight = resH,
        .downsampleFactor = downsampleFactor_,
        .temporalIndex = temporalIndex,
        .prevTemporalIndex = prevTemporalIndex_,
        .flags = (historyValid ? kRestirTemporalFlagHistoryValid : 0u) |
            ((dynamicReprojection_ && !useMotionVectors) ? kRestirTemporalFlagHasPrevPos : 0u) |
            (temporalResampling_ ? kRestirTemporalFlagEnabled : 0u) |
            (useMotionVectors ? kRestirTemporalFlagUseMotionVectors : 0u),
        .maxTemporalM = maxTemporalM_,
        .planeErrorThreshold = resamplingPlaneErrorThreshold_,
        .normalDotThreshold = normalDotThreshold,
        .globalLightingFastUpdate = globalLightingFastUpdate,
        .motionVectors = motionVectorsSampled,
        .padding1 = 0u,
        .padding2 = 0u,
    };
    auto encodedTemporal = writer.encode(tempParams, kLumenReSTIRTemporalResampleABI);
    if (!encodedTemporal) { return makeError(encodedTemporal.error()); }
    std::vector<RenderGraphStageUse> tempUses{
        {"reservoirGeomA", Access::TextureSampleRead},
        {"reservoirRadianceA", Access::TextureSampleRead},
        {"currDownsampledGeom", Access::TextureSampleRead},
        {"currReservoirGeom", Access::TextureStorageWrite},
        {"currReservoirRadiance", Access::TextureStorageWrite},
    };
    if (dynamicReprojection_) {
        tempUses.push_back({useMotionVectors ? "motionVectors" : "previousPosition", Access::TextureSampleRead});
    }
    if (historyValid) {
        tempUses.push_back({runValidation ? "reservoirGeomB" : "prevReservoirGeom", Access::TextureSampleRead});
        tempUses.push_back({runValidation ? "reservoirRadianceB" : "prevReservoirRadiance", Access::TextureSampleRead});
        tempUses.push_back({"prevDownsampledGeom", Access::TextureSampleRead});
    }
    stages.push_back({"Temporal ReSTIR resampling", tempUses,
        [&](CommandBuffer& cmd) { return temporalResampleKernel_.dispatch(cmd, *encodedTemporal, resGroupsX, resGroupsY, 1); }});

    // ------------------------------------------------------------------------
    // Stage 3: Spatial Resampling Ping-Pong (0..4 passes, dual no-HWRT / HWRT PSOs)
    // ------------------------------------------------------------------------
    const char* finalGeomName = "currReservoirGeom";
    const char* finalRadName = "currReservoirRadiance";
    ShaderSampledImage finalGeomHandle = writer.sampledImageHandle(currResGeom.view);
    ShaderSampledImage finalRadHandle = writer.sampledImageHandle(currResRad.view);

    std::vector<EncodedParameters> encodedSpatial;
    std::vector<std::vector<RenderGraphStageUse>> spatialUsesList;
    std::vector<bool> spatialUsesHwrt;
    encodedSpatial.reserve(numSpatialPasses_);
    spatialUsesList.reserve(numSpatialPasses_);
    spatialUsesHwrt.reserve(numSpatialPasses_);

    const ShaderSampledImage closestHZB = spatialVisibilityMode_ == kRestirVisibilityScreenHZB
        ? sampledIn("closestHZB") : ShaderSampledImage{};
    const ShaderBuffer traceView = spatialVisibilityMode_ == kRestirVisibilityScreenHZB
        ? writer.buffer(context.inputBuffer("traceView").buffer()) : ShaderBuffer{};

    for (uint32_t passIndex = 0; passIndex < numSpatialPasses_; ++passIndex) {
        const bool writeA = (passIndex % 2u) == 0u;
        const char* outGeomName = writeA ? "reservoirGeomA" : "reservoirGeomB";
        const char* outRadName  = writeA ? "reservoirRadianceA" : "reservoirRadianceB";
        const bool isLastPass = (passIndex + 1u) >= numSpatialPasses_;
        const bool usesHwrt = spatialVisibilityMode_ == kRestirVisibilityHwrtLazy ||
            (spatialVisibilityMode_ == kRestirVisibilityHwrtFinal && isLastPass);

        const LumenReSTIRSpatialResampleBaseParams spBase{
            .inReservoirGeom = finalGeomHandle,
            .inReservoirRadiance = finalRadHandle,
            .downsampledGeom = writer.sampledImageHandle(currDownGeom.view),
            .blueNoiseScalar = writer.sampledImageHandle(blueNoiseScalar_.get()),
            .view = writer.buffer(viewBuffer),
            .outReservoirGeom = storageOut(outGeomName),
            .outReservoirRadiance = storageOut(outRadName),
            .closestHZB = closestHZB,
            .traceView = traceView,
            .width = width,
            .height = height,
            .reservoirWidth = resW,
            .reservoirHeight = resH,
            .downsampleFactor = downsampleFactor_,
            .temporalIndex = temporalIndex,
            .passIndex = passIndex,
            .numPasses = numSpatialPasses_,
            .numSamples = numSpatialSamples_,
            .visibilityMode = spatialVisibilityMode_,
            .flags = 0u,
            .kernelRadiusFraction = spatialKernelRadius_,
            .planeErrorThreshold = resamplingPlaneErrorThreshold_,
            .normalDotThreshold = normalDotThreshold,
            .maxSpatialM = std::min(maxTemporalM_ * 8.0f, 512.0f),
            .rayBias = rayBias_,
            .screenTraceRelativeDepthThickness = screenTraceRelativeDepthThickness_,
            .screenOcclusionMaxDistance = screenOcclusionMaxDistance_,
            .spatialRadiusDecay = spatialRadiusDecay_,
        };
        auto enc = usesHwrt
            ? (hardwareAlphaTest_
                ? writer.encode(LumenReSTIRSpatialResampleMaterialParams{{*hwTrace, spBase}, hwMaterial}, kLumenReSTIRSpatialResampleMaterialABI)
                : writer.encode(LumenReSTIRSpatialResampleHwrtParams{*hwTrace, spBase}, kLumenReSTIRSpatialResampleHwrtABI))
            : writer.encode(spBase, kLumenReSTIRSpatialResampleNoHwrtABI);
        if (!enc) { return makeError(enc.error()); }
        encodedSpatial.push_back(*enc);
        spatialUsesHwrt.push_back(usesHwrt);

        std::vector<RenderGraphStageUse> spUses{
            {finalGeomName, Access::TextureSampleRead},
            {finalRadName, Access::TextureSampleRead},
            {"currDownsampledGeom", Access::TextureSampleRead},
            {outGeomName, Access::TextureStorageWrite},
            {outRadName, Access::TextureStorageWrite},
        };
        if (usesHwrt) { appendHwrtUses(spUses); }
        if (spatialVisibilityMode_ == kRestirVisibilityScreenHZB) {
            spUses.push_back({"closestHZB", Access::TextureSampleRead});
            spUses.push_back({"traceView", Access::BufferStorageRead});
        }
        spatialUsesList.push_back(std::move(spUses));

        const size_t stageSlot = encodedSpatial.size() - 1u;
        stages.push_back({usesHwrt ? "Spatial ReSTIR resampling (HWRT)" : "Spatial ReSTIR resampling", spatialUsesList.back(),
            [&, stageSlot](CommandBuffer& cmd) {
                const ComputeKernel& k = spatialUsesHwrt[stageSlot] ? spatialResampleHwrtKernel_ : spatialResampleNoHwrtKernel_;
                return k.dispatch(cmd, encodedSpatial[stageSlot], resGroupsX, resGroupsY, 1);
            }});

        finalGeomName = outGeomName;
        finalRadName = outRadName;
        finalGeomHandle = sampledOut(outGeomName);
        finalRadHandle = sampledOut(outRadName);
    }

    // ------------------------------------------------------------------------
    // Stage 4: Full-Resolution Upsample & Diffuse / RoughSpecular Integration
    // ------------------------------------------------------------------------
    const ShaderStorageImage fallbackOut = exportIndirectDiffuse_
        ? storageOut("indirectDiffuse")
        : (exportIndirectIrradiance_ ? storageOut("indirectIrradiance") : storageOut("nrdNoisyDiffuse"));
    const ShaderStorageImage indirectDiffuseOut = exportIndirectDiffuse_ ? storageOut("indirectDiffuse") : fallbackOut;
    const ShaderStorageImage indirectIrradianceOut = exportIndirectIrradiance_
        ? storageOut("indirectIrradiance") : fallbackOut;
    const ShaderStorageImage roughSpecOut = roughSpecular_ ? storageOut("roughSpecular") : fallbackOut;
    const ShaderStorageImage colorOut = exportColor_ ? storageOut("color") : fallbackOut;
    const ShaderStorageImage varianceOut = exportResolveVariance_ ? storageOut("resolveVariance") : ShaderStorageImage{};
    const ShaderStorageImage debugOut = exportDebug_ ? storageOut("reservoirDebug") : fallbackOut;
    const ShaderSampledImage diffuseIn = (exportIndirectDiffuse_ || exportColor_) ? sampledIn("diffuse") : sampledIn("normal");

    const LumenReSTIRUpsampleParams upParams{
        .reservoirGeom = finalGeomHandle,
        .reservoirRadiance = finalRadHandle,
        .downsampledGeom = writer.sampledImageHandle(currDownGeom.view),
        .position = posSampled,
        .normal = sampledIn("normal"),
        .diffuse = diffuseIn,
        .directColor = exportColor_ ? sampledIn("directColor") : diffuseIn,
        .specular = roughSpecular_ ? sampledIn("specular") : diffuseIn,
        .blueNoiseScalar = writer.sampledImageHandle(blueNoiseScalar_.get()),
        .view = writer.buffer(viewBuffer),
        .outIndirectDiffuse = indirectDiffuseOut,
        .outIndirectIrradiance = indirectIrradianceOut,
        .outRoughSpecular = roughSpecOut,
        .outColor = colorOut,
        .outResolveVariance = varianceOut,
        .outDebug = debugOut,
        .width = width,
        .height = height,
        .reservoirWidth = resW,
        .reservoirHeight = resH,
        .downsampleFactor = downsampleFactor_,
        .temporalIndex = temporalIndex,
        .upsampleMethod = upsampleMethod_,
        .numSamples = upsampleNumSamples_,
        .flags = (exportIndirectIrradiance_ ? kRestirUpsampleFlagWriteIrradiance : 0u) |
            (roughSpecular_ ? kRestirUpsampleFlagWriteRoughSpec : 0u) |
            (exportResolveVariance_ ? kRestirUpsampleFlagWriteVariance : 0u) |
            (exportDebug_ ? kRestirUpsampleFlagWriteDebug : 0u) |
            (fastLightingUpdate_ ? kRestirUpsampleFlagFastUpdate : 0u) |
            ((dynamicReprojection_ && !useMotionVectors) ? kRestirUpsampleFlagHasPrevPos : 0u) |
            ((historyValid && view->frame[1] != 0u) ? kRestirUpsampleFlagHistoryValid : 0u) |
            (exportColor_ ? kRestirUpsampleFlagWriteColor : 0u) |
            (exportIndirectDiffuse_ ? kRestirUpsampleFlagWriteDiffuse : 0u) |
            (useSceneDepth ? kRestirUpsampleFlagUseSceneDepth : 0u) |
            (useMotionVectors ? kRestirUpsampleFlagUseMotionVectors : 0u),
        .kernelSize = upsampleKernelSize_,
        .depthWeightScale = upsampleDepthWeightScale_,
        .normalWeightPower = upsampleNormalWeightPower_,
        .maxRayIntensity = maxRayIntensity_,
        .sceneDepth = sceneDepthSampled,
        .motionVectors = motionVectorsSampled,
        .padding2 = 0u,
    };
    auto encodedUpsample = exportNRDInputs_
        ? writer.encode(
            LumenReSTIRUpsampleNRDParams{
                .base = upParams,
                .previousPosition = prevPosSampled,
                .outNrdNoisyDiffuse = storageOut("nrdNoisyDiffuse"),
                .outNrdNoisySpecular = storageOut("nrdNoisySpecular"),
                .outNrdNormalRoughness = storageOut("nrdNormalRoughness"),
                .outNrdMotionVectors = storageOut("nrdMotionVectors"),
                .outNrdViewZ = storageOut("nrdViewZ"),
                .maxTraceDistance = maxTraceDistance_,
                .nrdPad0 = 0u,
            },
            kLumenReSTIRUpsampleNRDABI)
        : writer.encode(upParams, kLumenReSTIRUpsampleABI);
    if (!encodedUpsample) { return makeError(encodedUpsample.error()); }

    std::vector<RenderGraphStageUse> upUses{
        {finalGeomName, Access::TextureSampleRead},
        {finalRadName, Access::TextureSampleRead},
        {"currDownsampledGeom", Access::TextureSampleRead},
        {useSceneDepth ? "sceneDepth" : "position", Access::TextureSampleRead},
        {"normal", Access::TextureSampleRead},
    };
    if (exportIndirectDiffuse_ || exportColor_) { upUses.push_back({"diffuse", Access::TextureSampleRead}); }
    if (exportIndirectDiffuse_) { upUses.push_back({"indirectDiffuse", Access::TextureStorageWrite}); }
    if (exportColor_) {
        upUses.push_back({"directColor", Access::TextureSampleRead});
        upUses.push_back({"color", Access::TextureStorageWrite});
    }
    if (roughSpecular_) {
        upUses.push_back({"specular", Access::TextureSampleRead});
        upUses.push_back({"roughSpecular", Access::TextureStorageWrite});
    }
    if (exportIndirectIrradiance_) { upUses.push_back({"indirectIrradiance", Access::TextureStorageWrite}); }
    if (exportResolveVariance_) { upUses.push_back({"resolveVariance", Access::TextureStorageWrite}); }
    if (exportDebug_) { upUses.push_back({"reservoirDebug", Access::TextureStorageWrite}); }
    if (exportNRDInputs_) {
        if (dynamicReprojection_) {
            upUses.push_back({useMotionVectors ? "motionVectors" : "previousPosition", Access::TextureSampleRead});
        }
        upUses.push_back({"nrdNoisyDiffuse", Access::TextureStorageWrite});
        upUses.push_back({"nrdNoisySpecular", Access::TextureStorageWrite});
        upUses.push_back({"nrdNormalRoughness", Access::TextureStorageWrite});
        upUses.push_back({"nrdMotionVectors", Access::TextureStorageWrite});
        upUses.push_back({"nrdViewZ", Access::TextureStorageWrite});
    }

    stages.push_back({"Upsample and integrate ReSTIR diffuse/rough specular", upUses,
        [&](CommandBuffer& cmd) { return upsampleKernel_.dispatch(cmd, *encodedUpsample, fullGroupsX, fullGroupsY, 1); }});

    if (auto r = context.executeStages(stages, {}, importedTextures); !r) { return r; }

    for (const auto& name : histNames) {
        if (auto r = history_.publishTextureState(commands, name, HistorySlot::Current, ResourceState::ShaderRead, true); !r) {
            return r;
        }
    }
    lastContent_ = content;
    lastFrame_ = context.frameIndex();
    prevTemporalIndex_ = temporalIndex;
    previousSunIrradianceMax_ = sunIrradianceMax;
    return {};
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenReSTIRGatherPass()
{
    return std::make_unique<LumenReSTIRGatherPass>();
}

} // namespace metallic::render::builtin_pass
