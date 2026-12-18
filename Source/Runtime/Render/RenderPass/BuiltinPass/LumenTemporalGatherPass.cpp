#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenLightingHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenScreenTraceHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenBlueNoise.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/Scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <spdlog/spdlog.h>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint64_t kLumenTemporalGatherABI = 0x4c554d454e03003cull;
constexpr uint64_t kLumenTemporalFastUpdateABI = 0x4c554d454e03003dull;
constexpr uint64_t kLumenTemporalRoughSpecularABIBit = 0x0000000000100000ull;
constexpr uint64_t kLumenHistoryFixABI = 0x4c554d454e03003eull;
constexpr uint64_t kLumenHistoryFixFastUpdateABI = 0x4c554d454e03003full;
constexpr uint32_t kLumenTemporalGeomUseSceneDepth = 1u << 0u;
constexpr uint32_t kLumenTemporalGeomUseMotionVectors = 1u << 1u;
constexpr uint32_t kHistoryFixMaxDispatchX = 65535u;
constexpr float kDefaultReflectionMaxRoughness = 0.4f;

uint32_t selectTemporalWaveOpSize(const DeviceCapabilities& caps)
{
    if (!caps.computeSubgroupBallotArithmetic) { return 0u; }
    const uint32_t waveSize = (caps.subgroupSize == 32u || caps.subgroupSize == 64u) ? caps.subgroupSize : 0u;
    if (waveSize == 0u) { return 0u; }
    const bool boundsValid = (caps.minSubgroupSize == 0u && caps.maxSubgroupSize == 0u) ||
        (caps.minSubgroupSize <= waveSize && caps.maxSubgroupSize >= waveSize);
    const uint32_t requiredSubgroups = 64u / waveSize;
    if (!boundsValid || caps.maxComputeWorkgroupSubgroups < requiredSubgroups) { return 0u; }
    return waveSize;
}

struct LumenTemporalGatherParams {
    ShaderSampledImage indirectDiffuse, position, normal, directColor;
    ShaderSampledImage previousDiffuse, previousGeometry;
    ShaderStorageImage indirectOutput, color, historyWeight, currentDiffuse, currentGeometry;
    uint32_t historyValid;
    uint32_t width, height;
    float previousJitter[2];
    ViewCameraConstants currentCamera, previousCamera;
    ShaderSampledImage sceneDepth;
    ShaderStorageImage screenHistoryDepth, screenHistoryColor;
    uint32_t publishScreenTraceHistory;
    float maxFramesAccumulated;
    ShaderSampledImage blueNoiseScalar;
    uint32_t frameIndex;
    ShaderSampledImage previousPosition;
    ShaderSampledImage shortRangeAORaw, previousShortRangeAO;
    ShaderStorageImage shortRangeAO, currentShortRangeAO;
    ShaderSampledImage diffuseAlbedo;
    float currentJitter[2];
    ShaderStorageImage fastUpdateAmount;
    ShaderStorageImage temporalHistoryState, temporalHistoryGeometry;
    uint32_t publishTemporalHistory;
    float globalLightingFastUpdate;
    float neighborhoodClampGamma;
    ShaderSampledImage resolveVariance, previousResolveVariance;
    ShaderStorageImage currentResolveVariance;
    ShaderStorageImage historyFinalDiffuse, historyFinalShortRangeAO, historyFinalRoughSpecular;
    ShaderBuffer historyFixWorkCount, historyFixActiveTiles;
    float historyFixNumFrames;
    float bilateralVarianceThreshold;
    uint32_t hasDiffuseAlbedo;
    ShaderSampledImage bilateralReflections, specular;
    float reflectionMaxRoughness;
    ShaderSampledImage motionVectors;
    uint32_t geometryFlags;
    ShaderSampler historyLinearSampler;
    ShaderSampler historyPointSampler;
    float hdrPreExposure;
};
static_assert(sizeof(LumenTemporalGatherParams) == 384 &&
    offsetof(LumenTemporalGatherParams, maxFramesAccumulated) == 240 &&
    offsetof(LumenTemporalGatherParams, previousPosition) == 252 &&
    offsetof(LumenTemporalGatherParams, shortRangeAORaw) == 256 &&
    offsetof(LumenTemporalGatherParams, currentJitter) == 276 &&
    offsetof(LumenTemporalGatherParams, fastUpdateAmount) == 284 &&
    offsetof(LumenTemporalGatherParams, temporalHistoryState) == 288 &&
    offsetof(LumenTemporalGatherParams, publishTemporalHistory) == 296 &&
    offsetof(LumenTemporalGatherParams, globalLightingFastUpdate) == 300 &&
    offsetof(LumenTemporalGatherParams, neighborhoodClampGamma) == 304 &&
    offsetof(LumenTemporalGatherParams, currentResolveVariance) == 316 &&
    offsetof(LumenTemporalGatherParams, historyFinalDiffuse) == 320 &&
    offsetof(LumenTemporalGatherParams, historyFixWorkCount) == 332 &&
    offsetof(LumenTemporalGatherParams, hasDiffuseAlbedo) == 348 &&
    offsetof(LumenTemporalGatherParams, bilateralReflections) == 352 &&
    offsetof(LumenTemporalGatherParams, reflectionMaxRoughness) == 360 &&
    offsetof(LumenTemporalGatherParams, motionVectors) == 364 &&
    offsetof(LumenTemporalGatherParams, geometryFlags) == 368 &&
    offsetof(LumenTemporalGatherParams, historyLinearSampler) == 372 &&
    offsetof(LumenTemporalGatherParams, historyPointSampler) == 376);

struct LumenTemporalRoughSpecularParams {
    LumenTemporalGatherParams base;
    ShaderSampledImage roughSpecular, previousRoughSpecular;
    ShaderStorageImage roughSpecularOutput, currentRoughSpecular;
};
static_assert(offsetof(LumenTemporalRoughSpecularParams, roughSpecular) == 384 &&
    sizeof(LumenTemporalRoughSpecularParams) == 400);

struct LumenHistoryFixParams {
    ShaderSampledImage tempDiffuse, position, normal, directColor, indirectDiffuse;
    ShaderSampledImage diffuseAlbedo, sceneDepth;
    ShaderStorageImage indirectOutput, color, currentDiffuse;
    ShaderStorageImage screenHistoryDepth, screenHistoryColor;
    uint32_t width, height, frameIndex, publishScreenTraceHistory;
    uint32_t hasDiffuseAlbedo, historyFixNumSamplePairs;
    float maxFramesAccumulated, historyFixNumFrames;
    float historyFixKernelRadius, historyFixDepthWeightScale;
    ShaderSampledImage tempShortRangeAO;
    ShaderStorageImage shortRangeAO, currentShortRangeAO;
    ShaderSampledImage resolveVariance;
    float bilateralVarianceThreshold, bilateralStrongVarianceThreshold;
    ShaderBuffer historyFixWorkCount, historyFixActiveTiles, historyFixDispatchArgs;
    uint32_t maxDispatchX;
    ShaderSampledImage bilateralReflections, specular;
    float reflectionMaxRoughness;
    uint32_t useSceneDepth;
    ViewCameraConstants currentCamera;
    float currentJitter[2];
    uint32_t directDispatch;
    float hdrPreExposure;
};
static_assert(sizeof(LumenHistoryFixParams) == 240 &&
    offsetof(LumenHistoryFixParams, width) == 48 &&
    offsetof(LumenHistoryFixParams, maxFramesAccumulated) == 72 &&
    offsetof(LumenHistoryFixParams, tempShortRangeAO) == 88 &&
    offsetof(LumenHistoryFixParams, resolveVariance) == 100 &&
    offsetof(LumenHistoryFixParams, bilateralVarianceThreshold) == 104 &&
    offsetof(LumenHistoryFixParams, historyFixWorkCount) == 112 &&
    offsetof(LumenHistoryFixParams, maxDispatchX) == 124 &&
    offsetof(LumenHistoryFixParams, bilateralReflections) == 128 &&
    offsetof(LumenHistoryFixParams, reflectionMaxRoughness) == 136 &&
    offsetof(LumenHistoryFixParams, currentCamera) == 144);

struct LumenHistoryFixRoughSpecularParams {
    LumenHistoryFixParams base;
    ShaderSampledImage tempRoughSpecular;
    ShaderStorageImage roughSpecularOutput, currentRoughSpecular;
    uint32_t padding1;
};
static_assert(offsetof(LumenHistoryFixRoughSpecularParams, tempRoughSpecular) == 240 &&
    sizeof(LumenHistoryFixRoughSpecularParams) == 256);

struct TemporalGatherHistoryContent {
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
    uint32_t cameraCutSerial = 0;
    bool operator==(const TemporalGatherHistoryContent&) const = default;
};

class LumenTemporalGatherPass final : public ComputePass {
public:
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override;
    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        const auto* directColor = context.input("directColor");
        auto* color = context.output("color");
        if (directColor != nullptr && color != nullptr) {
            color->hdrPreExposure = preExposedHdrEnabled() ? directColor->hdrPreExposure : 1.0f;
        }
    }
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        const auto ao = properties().value("shortRangeAO", RenderGraphProperties(false));
        const auto dynamic = properties().value("dynamicReprojection", RenderGraphProperties(false));
        const auto fast = properties().value("fastLightingUpdate", RenderGraphProperties(false));
        const auto roughSpecular = properties().value("roughSpecular", RenderGraphProperties(false));
        const auto historyFix = properties().value("historyFix", RenderGraphProperties(false));
        const auto fixNumFrames = properties().value("historyFixNumFrames", RenderGraphProperties(4.0f));
        const auto fixNumSamples = properties().value("historyFixNumSamples", RenderGraphProperties(8u));
        const auto fixKernelRadius = properties().value("historyFixKernelRadius", RenderGraphProperties(16.0f));
        const auto fixDepthWeightScale = properties().value("historyFixDepthWeightScale", RenderGraphProperties(10000.0f));
        const auto clampProp = properties().value("neighborhoodClamp", RenderGraphProperties(false));
        const auto clampGamma = properties().value("neighborhoodClampGamma", RenderGraphProperties(1.5f));
        const auto varBilateral = properties().value("varianceGuidedBilateral", RenderGraphProperties(false));
        const auto varThresh = properties().value("bilateralVarianceThreshold", RenderGraphProperties(0.04f));
        const auto strongVarThresh = properties().value("bilateralStrongVarianceThreshold", RenderGraphProperties(0.5f));
        const auto composeReflections = properties().value("composeReflections", RenderGraphProperties(false));
        const auto reflMaxRough = properties().value("reflectionMaxRoughness", RenderGraphProperties(kDefaultReflectionMaxRoughness));
        const auto exportRoughSpec = properties().value("exportRoughSpecular", RenderGraphProperties(true));
        const auto exportDiagnostics = properties().value("exportDiagnostics", RenderGraphProperties(true));
        const auto publishScreen = properties().value("publishScreenTraceHistory", RenderGraphProperties(false));
        const auto publishTemporal = properties().value("publishTemporalHistory", RenderGraphProperties(false));
        const auto preExposedHdr = properties().value("preExposedHdr", RenderGraphProperties(false));
        return !ao.is_boolean() || ao != compiledShortRangeAO_ ||
            !dynamic.is_boolean() || dynamic != compiledDynamicReprojection_ ||
            !fast.is_boolean() || fast != compiledFastLightingUpdate_ ||
            !roughSpecular.is_boolean() || roughSpecular != compiledRoughSpecular_ ||
            !historyFix.is_boolean() || historyFix != compiledHistoryFix_ ||
            !clampProp.is_boolean() || clampProp != compiledNeighborhoodClamp_ ||
            !clampGamma.is_number() || clampGamma.get<float>() != neighborhoodClampGamma_ ||
            !varBilateral.is_boolean() || varBilateral != compiledVarianceGuidedBilateral_ ||
            !varThresh.is_number() || varThresh.get<float>() != bilateralVarianceThreshold_ ||
            !strongVarThresh.is_number() || strongVarThresh.get<float>() != bilateralStrongVarianceThreshold_ ||
            !fixNumFrames.is_number() || fixNumFrames.get<float>() != historyFixNumFrames_ ||
            !fixNumSamples.is_number_integer() || fixNumSamples.get<int64_t>() < 1 ||
            fixNumSamples.get<int64_t>() != int64_t(historyFixNumSamples_) ||
            !fixKernelRadius.is_number() || fixKernelRadius.get<float>() != historyFixKernelRadius_ ||
            !fixDepthWeightScale.is_number() || fixDepthWeightScale.get<float>() != historyFixDepthWeightScale_ ||
            !composeReflections.is_boolean() || composeReflections != compiledComposeReflections_ ||
            !reflMaxRough.is_number() || reflMaxRough.get<float>() != reflectionMaxRoughness_ ||
            !exportRoughSpec.is_boolean() || exportRoughSpec != compiledExportRoughSpecular_ ||
            !exportDiagnostics.is_boolean() || exportDiagnostics != compiledExportDiagnostics_ ||
            !publishScreen.is_boolean() || publishScreen != compiledPublishScreenTraceHistory_ ||
            !publishTemporal.is_boolean() || publishTemporal != compiledPublishTemporalHistory_ ||
            !preExposedHdr.is_boolean() || preExposedHdr != compiledPreExposedHdr_
            ? compile(context, log) : Result<>{};
    }
    Result<> execute(RenderGraphExecutionContext& context) override;
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }
    // ScreenTrace and Temporal's private histories stay on graphics.
    bool supportsAsyncQueue() const override { return properties().value("asyncOverlap", RenderGraphProperties(false)) == true; }
    QueueType queueType() const override { return QueueType::Graphics; }

private:
    bool dynamicReprojection() const
    {
        const auto value = properties().find("dynamicReprojection");
        return value != properties().end() && *value == true;
    }

    bool publishesScreenTraceHistory() const
    {
        const auto value = properties().find("publishScreenTraceHistory");
        return value != properties().end() && *value == true;
    }

    bool publishesTemporalHistory() const
    {
        const auto value = properties().find("publishTemporalHistory");
        return value != properties().end() && *value == true;
    }

    bool shortRangeAOEnabled() const
    {
        const auto value = properties().find("shortRangeAO");
        return value != properties().end() && *value == true;
    }

    bool fastLightingUpdateEnabled() const
    {
        const auto value = properties().find("fastLightingUpdate");
        return value != properties().end() && *value == true;
    }

    bool roughSpecularEnabled() const
    {
        const auto value = properties().find("roughSpecular");
        return value != properties().end() && *value == true;
    }

    bool historyFixEnabled() const
    {
        const auto value = properties().find("historyFix");
        return value != properties().end() && *value == true;
    }

    bool neighborhoodClampEnabled() const
    {
        const auto value = properties().find("neighborhoodClamp");
        return value != properties().end() && *value == true;
    }

    bool varianceGuidedBilateralEnabled() const
    {
        const auto value = properties().find("varianceGuidedBilateral");
        return value != properties().end() && *value == true;
    }

    bool composeReflectionsEnabled() const
    {
        const auto value = properties().find("composeReflections");
        return value != properties().end() && *value == true;
    }

    bool exportRoughSpecularEnabled() const
    {
        const auto value = properties().find("exportRoughSpecular");
        return value == properties().end() || *value == true;
    }

    bool exportDiagnosticsEnabled() const
    {
        const auto value = properties().find("exportDiagnostics");
        return value == properties().end() || *value == true;
    }

    bool preExposedHdrEnabled() const
    {
        const auto value = properties().find("preExposedHdr");
        return value != properties().end() && *value == true;
    }

    Device* device_ = nullptr;
    ComputeKernel kernel_;
    ComputeKernel historyFixInitWorkKernel_;
    ComputeKernel historyFixSetupArgsKernel_;
    ComputeKernel historyFixKernel_;
    ComputeKernel historyFixCommitKernel_;
    std::unique_ptr<TextureView> blueNoiseScalar_;
    float maxFramesAccumulated_ = 10.0f;
    float historyFixNumFrames_ = 4.0f;
    uint32_t historyFixNumSamples_ = 8u;
    float historyFixKernelRadius_ = 16.0f;
    float historyFixDepthWeightScale_ = 10000.0f;
    float neighborhoodClampGamma_ = 1.5f;
    float bilateralVarianceThreshold_ = 0.04f;
    float bilateralStrongVarianceThreshold_ = 0.5f;
    float reflectionMaxRoughness_ = kDefaultReflectionMaxRoughness;
    bool compiledShortRangeAO_ = false;
    bool compiledDynamicReprojection_ = false;
    bool compiledFastLightingUpdate_ = false;
    bool compiledRoughSpecular_ = false;
    bool compiledHistoryFix_ = false;
    bool compiledNeighborhoodClamp_ = false;
    bool compiledVarianceGuidedBilateral_ = false;
    bool compiledComposeReflections_ = false;
    bool compiledExportRoughSpecular_ = true;
    bool compiledExportDiagnostics_ = true;
    bool compiledPublishScreenTraceHistory_ = false;
    bool compiledPublishTemporalHistory_ = false;
    bool compiledPreExposedHdr_ = false;
    // The shared manager invalidates its resources during ordinary editor camera
    // motion. Retain this pass's reprojectable history across that event.
    HistoryResourceManager history_;
    std::optional<TemporalGatherHistoryContent> lastContent_;
    uint64_t lastFrame_ = 0;
    float previousSunIrradianceMax_ = 0.0f;
    LumenCelestialFastUpdateTracker celestialMotion_;
};

RenderPassReflection LumenTemporalGatherPass::reflect(const RenderGraphCompileContext& context) const
{
    RenderPassReflection reflection;
    const bool shortRangeAO = shortRangeAOEnabled();
    const bool historyFix = historyFixEnabled();
    const bool roughSpecular = roughSpecularEnabled();
    reflection.addTextureInput("currentIndirectDiffuse", shortRangeAO ? "Current unexposed irradiance over pi before receiver response" :
        "Current unexposed indirect diffuse (or pre-albedo irradiance over pi when diffuseAlbedo is wired)")
        .sampledRead().format = Format::RGBA16Sfloat;
    reflection.addTextureInput("position", "Optional receiver world position and linear depth (alternative to sceneDepth)")
        .sampledRead().setOptional().format = Format::RGBA32Sfloat;
    reflection.addTextureInput("normal", "Receiver shading normal").sampledRead().format = Format::RGBA16Sfloat;
    if (dynamicReprojection()) {
        reflection.addTextureInput("previousPosition", "Optional previous world position of the current receiver and validity")
            .sampledRead().setOptional().format = Format::RGBA32Sfloat;
        reflection.addTextureInput("motionVectors", "Optional unjittered current-to-previous UV motion (replaces RGBA32F previousPosition)")
            .sampledRead().setOptional().format = Format::RG16Sfloat;
    }
    const Format hdrColorFormat = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
    reflection.addTextureInput("directColor", "Scene color before indirect diffuse")
        .sampledRead().format = hdrColorFormat;
    {
        auto& depth = reflection.addTextureInput("sceneDepth",
            publishesScreenTraceHistory()
                ? "Reversed-Z depth of the composited frame"
                : "Optional reversed-Z scene depth (reconstructs world position without RGBA32F G-Buffer)")
            .sampledRead();
        depth.format = Format::D32Sfloat;
        if (!publishesScreenTraceHistory()) { depth.setOptional(); }
    }
    if (shortRangeAO) {
        auto& aoRaw = reflection.addTextureInput("shortRangeAORaw", "Current half-resolution packed world-space bent normal")
            .sampledRead();
        aoRaw.format = Format::R32Uint;
        aoRaw.matchOutputExtent = false;
        reflection.addTextureInput("diffuseAlbedo", "Unoccluded diffuse receiver response")
            .sampledRead().format = Format::RGBA16Sfloat;
        reflection.addTextureOutput("shortRangeAO", "Reprojected full-resolution packed world-space bent normal")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite).format = Format::R32Uint;
    } else if (historyFix) {
        reflection.addTextureInput("diffuseAlbedo", "Optional unoccluded diffuse receiver response for pre-albedo HistoryFix")
            .sampledRead().setOptional().format = Format::RGBA16Sfloat;
    }
    if (roughSpecular) {
        reflection.addTextureInput("currentRoughSpecular", "Current unexposed rough specular radiance before receiver response")
            .sampledRead().format = Format::RGBA16Sfloat;
        if (exportRoughSpecularEnabled()) {
            auto& roughOutput = reflection.addTextureOutput("roughSpecular", "Accumulated unexposed rough specular radiance")
                .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
            roughOutput.format = Format::RGBA16Sfloat;
            roughOutput.colorEncoding = DisplayColorEncoding::SceneLinear;
        }
    }
    if (composeReflectionsEnabled()) {
        reflection.addTextureInput("bilateralReflections", "Bilateral-filtered reflection radiance and roughness fade")
            .sampledRead().format = Format::RGBA16Sfloat;
        reflection.addTextureInput("specular", "Integrated receiver specular response and perceptual roughness")
            .sampledRead().format = Format::RGBA16Sfloat;
    }
    if (historyFix) {
        using Access = RenderGraphResourceAccess;
        if (varianceGuidedBilateralEnabled()) {
            reflection.addTextureInput("resolveVariance", "Optional spatial resolve relative variance for variance-guided bilateral HistoryFix")
                .sampledRead().format = Format::R16Sfloat;
        }
        auto& tempDiffuse = reflection.addTextureOutput("historyFixTempDiffuse", "Pre-HistoryFix temporal diffuse and packed state")
            .storageWrite().stageAccess(Access::TextureSampleRead).transient(RenderGraphInitialization::FullOverwrite);
        tempDiffuse.format = Format::RGBA16Sfloat;
        tempDiffuse.colorEncoding = DisplayColorEncoding::SceneLinear;
        if (shortRangeAO) {
            reflection.addTextureOutput("historyFixTempShortRangeAO", "Pre-HistoryFix temporal packed world-space bent normal")
                .storageWrite().stageAccess(Access::TextureSampleRead).transient(RenderGraphInitialization::FullOverwrite)
                .format = Format::R32Uint;
        }
        if (roughSpecular) {
            auto& tempRough = reflection.addTextureOutput("historyFixTempRoughSpecular", "Pre-HistoryFix temporal rough specular")
                .storageWrite().stageAccess(Access::TextureSampleRead).transient(RenderGraphInitialization::FullOverwrite);
            tempRough.format = Format::RGBA16Sfloat;
            tempRough.colorEncoding = DisplayColorEncoding::SceneLinear;
        }
        const uint64_t tileCount = std::max<uint64_t>(
            uint64_t((context.width + 7u) / 8u) * ((context.height + 7u) / 8u), 1u);
        reflection.addBufferOutput("historyFixWorkCount", "Number of tiles needing HistoryFix")
            .buffer(sizeof(uint32_t), sizeof(uint32_t)).storageReadWrite().bufferLayout("u32")
            .transient(RenderGraphInitialization::FullOverwrite);
        auto& activeTiles = reflection.addBufferOutput("historyFixActiveTiles", "Packed coordinates of tiles needing HistoryFix")
            .buffer(tileCount * sizeof(uint32_t), sizeof(uint32_t)).storageReadWrite().bufferLayout("u32")
            .transient(RenderGraphInitialization::FullOverwrite);
        activeTiles.extentSourceInput = "normal";
        activeTiles.extentDivisor = 8u;
        reflection.addBufferOutput("historyFixDispatchArgs", "Indirect compute dispatch arguments for HistoryFix")
            .buffer(3u * sizeof(uint32_t), sizeof(uint32_t)).storageReadWrite()
            .stageAccess(Access::BufferIndirectRead).transient(RenderGraphInitialization::FullOverwrite);
    }

    const bool exportDiagnostics = exportDiagnosticsEnabled();
    if (exportDiagnostics) {
        auto& indirect = reflection.addTextureOutput("indirectDiffuse", "Accumulated unexposed indirect diffuse")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        indirect.format = Format::RGBA16Sfloat;
        indirect.colorEncoding = DisplayColorEncoding::SceneLinear;
    }
    auto& color = reflection.addTextureOutput("color", "Scene color with accumulated indirect diffuse")
        .storageWrite().transient(RenderGraphInitialization::FullOverwrite);
    color.format = hdrColorFormat;
    color.colorEncoding = DisplayColorEncoding::SceneLinear;
    if (exportDiagnostics) {
        reflection.addTextureOutput("historyWeight", "Accumulated history contribution after geometry rejection")
            .storageWrite().transient(RenderGraphInitialization::FullOverwrite).format = Format::R32Sfloat;
        if (fastLightingUpdateEnabled()) {
            reflection.addTextureOutput("fastUpdateAmount", "Current diffuse fast-update amount before applying history")
                .storageWrite().transient(RenderGraphInitialization::FullOverwrite).format = Format::R32Sfloat;
        }
    }
    return reflection;
}

Result<> LumenTemporalGatherPass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    const auto publish = properties().find("publishScreenTraceHistory");
    if (publish != properties().end() && !publish->is_boolean()) {
        log = "Lumen Temporal Gather publishScreenTraceHistory must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto publishTemporal = properties().find("publishTemporalHistory");
    if (publishTemporal != properties().end() && !publishTemporal->is_boolean()) {
        log = "Lumen Temporal Gather publishTemporalHistory must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto dynamic = properties().find("dynamicReprojection");
    if (dynamic != properties().end() && !dynamic->is_boolean()) {
        log = "Lumen Temporal Gather dynamicReprojection must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto fast = properties().find("fastLightingUpdate");
    if (fast != properties().end() && (!fast->is_boolean() || (*fast == true && !dynamicReprojection()))) {
        log = "Lumen Temporal Gather fastLightingUpdate must be a boolean and requires dynamicReprojection when enabled";
        return makeError(Error::InvalidArgument);
    }
    const auto frames = properties().find("maxFramesAccumulated");
    if (frames != properties().end() && (!frames->is_number_integer() || *frames < 1 ||
        *frames > std::numeric_limits<int32_t>::max())) {
        log = "Lumen maxFramesAccumulated must be a positive 32-bit integer";
        return makeError(Error::InvalidArgument);
    }
    maxFramesAccumulated_ = static_cast<float>(properties().value("maxFramesAccumulated", 10u));
    const auto quantization = properties().find("stochasticHistoryQuantization");
    if (quantization != properties().end() && !quantization->is_boolean()) {
        log = "Lumen stochasticHistoryQuantization must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto ao = properties().find("shortRangeAO");
    if (ao != properties().end() && !ao->is_boolean()) {
        log = "Lumen Temporal Gather shortRangeAO must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto roughSpecular = properties().find("roughSpecular");
    if (roughSpecular != properties().end() && !roughSpecular->is_boolean()) {
        log = "Lumen Temporal Gather roughSpecular must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto historyFix = properties().find("historyFix");
    if (historyFix != properties().end() && !historyFix->is_boolean()) {
        log = "Lumen Temporal Gather historyFix must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto fixFrames = properties().find("historyFixNumFrames");
    if (fixFrames != properties().end() &&
        (!fixFrames->is_number() || !std::isfinite(fixFrames->get<float>()) || fixFrames->get<float>() <= 0.0f)) {
        log = "Lumen Temporal Gather historyFixNumFrames must be a finite positive number";
        return makeError(Error::InvalidArgument);
    }
    historyFixNumFrames_ = properties().value("historyFixNumFrames", 4.0f);
    const auto fixSamples = properties().find("historyFixNumSamples");
    if (fixSamples != properties().end() && (!fixSamples->is_number_integer() || *fixSamples < 1 ||
        *fixSamples > std::numeric_limits<int32_t>::max())) {
        log = "Lumen Temporal Gather historyFixNumSamples must be a positive 32-bit integer";
        return makeError(Error::InvalidArgument);
    }
    historyFixNumSamples_ = properties().value("historyFixNumSamples", 8u);
    const auto fixRadius = properties().find("historyFixKernelRadius");
    if (fixRadius != properties().end() &&
        (!fixRadius->is_number() || !std::isfinite(fixRadius->get<float>()) || fixRadius->get<float>() < 1.0f)) {
        log = "Lumen Temporal Gather historyFixKernelRadius must be a finite number >= 1";
        return makeError(Error::InvalidArgument);
    }
    historyFixKernelRadius_ = properties().value("historyFixKernelRadius", 16.0f);
    const auto fixDepthScale = properties().find("historyFixDepthWeightScale");
    if (fixDepthScale != properties().end() &&
        (!fixDepthScale->is_number() || !std::isfinite(fixDepthScale->get<float>()) || fixDepthScale->get<float>() < 0.0f)) {
        log = "Lumen Temporal Gather historyFixDepthWeightScale must be a finite nonnegative number";
        return makeError(Error::InvalidArgument);
    }
    historyFixDepthWeightScale_ = properties().value("historyFixDepthWeightScale", 10000.0f);
    const auto clampProp = properties().find("neighborhoodClamp");
    if (clampProp != properties().end() && !clampProp->is_boolean()) {
        log = "Lumen Temporal Gather neighborhoodClamp must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto clampGamma = properties().find("neighborhoodClampGamma");
    if (clampGamma != properties().end() &&
        (!clampGamma->is_number() || !std::isfinite(clampGamma->get<float>()) ||
            clampGamma->get<float>() < 0.25f || clampGamma->get<float>() > 8.0f)) {
        log = "Lumen Temporal Gather neighborhoodClampGamma must be a finite number in [0.25, 8]";
        return makeError(Error::InvalidArgument);
    }
    neighborhoodClampGamma_ = properties().value("neighborhoodClampGamma", 1.5f);
    const auto varBilateral = properties().find("varianceGuidedBilateral");
    if (varBilateral != properties().end() &&
        (!varBilateral->is_boolean() || (*varBilateral == true && !historyFixEnabled()))) {
        log = "Lumen Temporal Gather varianceGuidedBilateral must be a boolean and requires historyFix when enabled";
        return makeError(Error::InvalidArgument);
    }
    const auto varThresh = properties().find("bilateralVarianceThreshold");
    if (varThresh != properties().end() &&
        (!varThresh->is_number() || !std::isfinite(varThresh->get<float>()) ||
            varThresh->get<float>() < 0.0f || varThresh->get<float>() > 1.0f)) {
        log = "Lumen Temporal Gather bilateralVarianceThreshold must be a finite number in [0, 1]";
        return makeError(Error::InvalidArgument);
    }
    bilateralVarianceThreshold_ = properties().value("bilateralVarianceThreshold", 0.04f);
    const auto strongVarThresh = properties().find("bilateralStrongVarianceThreshold");
    if (strongVarThresh != properties().end() &&
        (!strongVarThresh->is_number() || !std::isfinite(strongVarThresh->get<float>()) ||
            strongVarThresh->get<float>() <= bilateralVarianceThreshold_ || strongVarThresh->get<float>() > 2.0f)) {
        log = "Lumen Temporal Gather bilateralStrongVarianceThreshold must exceed bilateralVarianceThreshold and be <= 2";
        return makeError(Error::InvalidArgument);
    }
    bilateralStrongVarianceThreshold_ = properties().value("bilateralStrongVarianceThreshold", 0.5f);
    const auto composeRefl = properties().find("composeReflections");
    if (composeRefl != properties().end() && !composeRefl->is_boolean()) {
        log = "Lumen Temporal Gather composeReflections must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto reflMaxRough = properties().find("reflectionMaxRoughness");
    if (reflMaxRough != properties().end() &&
        (!reflMaxRough->is_number() || !std::isfinite(reflMaxRough->get<float>()) ||
            reflMaxRough->get<float>() < 0.0f || reflMaxRough->get<float>() > 1.0f)) {
        log = "Lumen Temporal Gather reflectionMaxRoughness must be a finite number in [0, 1]";
        return makeError(Error::InvalidArgument);
    }
    reflectionMaxRoughness_ = properties().value("reflectionMaxRoughness", kDefaultReflectionMaxRoughness);
    const auto exportRough = properties().find("exportRoughSpecular");
    if (exportRough != properties().end() && !exportRough->is_boolean()) {
        log = "Lumen Temporal Gather exportRoughSpecular must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    if (roughSpecularEnabled() && !exportRoughSpecularEnabled() && !composeReflectionsEnabled()) {
        log = "Lumen Temporal Gather exportRoughSpecular=false requires composeReflections when roughSpecular is enabled";
        return makeError(Error::InvalidArgument);
    }
    const auto exportDiag = properties().find("exportDiagnostics");
    if (exportDiag != properties().end() && !exportDiag->is_boolean()) {
        log = "Lumen Temporal Gather exportDiagnostics must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    const auto preExposedHdr = properties().find("preExposedHdr");
    if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
        log = "Lumen Temporal Gather preExposedHdr must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    compiledShortRangeAO_ = shortRangeAOEnabled();
    compiledDynamicReprojection_ = dynamicReprojection();
    compiledFastLightingUpdate_ = fastLightingUpdateEnabled();
    compiledRoughSpecular_ = roughSpecularEnabled();
    compiledHistoryFix_ = historyFixEnabled();
    compiledNeighborhoodClamp_ = neighborhoodClampEnabled();
    compiledVarianceGuidedBilateral_ = varianceGuidedBilateralEnabled();
    compiledComposeReflections_ = composeReflectionsEnabled();
    compiledExportRoughSpecular_ = exportRoughSpecularEnabled();
    compiledExportDiagnostics_ = exportDiagnosticsEnabled();
    compiledPublishScreenTraceHistory_ = publishesScreenTraceHistory();
    compiledPublishTemporalHistory_ = publishesTemporalHistory();
    compiledPreExposedHdr_ = preExposedHdrEnabled();
    device_ = context.device;
    const bool ditherHistory = properties().value("stochasticHistoryQuantization", false);
    if (ditherHistory || compiledShortRangeAO_) {
        if (!context.graphicsQueue) {
            log = "Lumen Temporal Gather requires a graphics queue to upload blue noise";
            return makeError(Error::InvalidArgument);
        }
        auto loaded = loadLumenBlueNoise(*device_, *context.graphicsQueue, LumenBlueNoise::Scalar, log);
        if (!loaded) { return makeError(loaded.error()); }
        blueNoiseScalar_ = std::move(*loaded);
    } else {
        blueNoiseScalar_.reset();
    }
    const uint32_t waveOpSize = selectTemporalWaveOpSize(device_->capabilities());
    const char* waveOpStr = waveOpSize == 64u ? "64" : (waveOpSize == 32u ? "32" : "0");
    std::array<SlangMacroDefine, 20> defines{};
    size_t defineCount = 0;
    defines[defineCount++] = {"METALLIC_LUMEN_TEMPORAL_WAVE_OP_SIZE", waveOpStr};
    if (ditherHistory) { defines[defineCount++] = {"METALLIC_LUMEN_DITHER_HISTORY", "1"}; }
    if (compiledDynamicReprojection_) { defines[defineCount++] = {"METALLIC_LUMEN_DYNAMIC_REPROJECTION", "1"}; }
    if (compiledShortRangeAO_) { defines[defineCount++] = {"METALLIC_LUMEN_SHORT_RANGE_AO", "1"}; }
    if (compiledFastLightingUpdate_) { defines[defineCount++] = {"METALLIC_LUMEN_FAST_LIGHTING_UPDATE", "1"}; }
    if (compiledRoughSpecular_) { defines[defineCount++] = {"METALLIC_LUMEN_ROUGH_SPECULAR", "1"}; }
    if (compiledHistoryFix_) { defines[defineCount++] = {"METALLIC_LUMEN_HISTORY_FIX", "1"}; }
    if (compiledNeighborhoodClamp_) { defines[defineCount++] = {"METALLIC_LUMEN_NEIGHBORHOOD_CLAMP", "1"}; }
    if (compiledVarianceGuidedBilateral_) { defines[defineCount++] = {"METALLIC_LUMEN_VARIANCE_BILATERAL", "1"}; }
    if (compiledVarianceGuidedBilateral_ && compiledRoughSpecular_) {
        defines[defineCount++] = {"METALLIC_LUMEN_PACKED_ROUGH_SPEC_VARIANCE", "1"};
    }
    if (compiledComposeReflections_) { defines[defineCount++] = {"METALLIC_LUMEN_COMPOSE_REFLECTIONS", "1"}; }
    if (compiledRoughSpecular_ && compiledExportRoughSpecular_) {
        defines[defineCount++] = {"METALLIC_LUMEN_EXPORT_ROUGH_SPECULAR", "1"};
    }
    if (compiledExportDiagnostics_) { defines[defineCount++] = {"METALLIC_LUMEN_EXPORT_DIAGNOSTICS", "1"}; }
    if (compiledHistoryFix_ && !compiledExportDiagnostics_) {
        defines[defineCount++] = {"METALLIC_LUMEN_DIRECT_TO_HISTORY", "1"};
    }
    if (compiledPublishScreenTraceHistory_) { defines[defineCount++] = {"METALLIC_LUMEN_PUBLISH_SCREEN_TRACE_HISTORY", "1"}; }
    if (compiledPublishTemporalHistory_) { defines[defineCount++] = {"METALLIC_LUMEN_PUBLISH_TEMPORAL_HISTORY", "1"}; }
    if (compiledPreExposedHdr_) { defines[defineCount++] = {"METALLIC_LUMEN_PRE_EXPOSED_HDR", "1"}; }
    lastContent_.reset();
    celestialMotion_.reset();
    if (auto result = history_.initialize(*device_); !result) { return result; }
    const uint64_t baseABI = compiledFastLightingUpdate_ ? kLumenTemporalFastUpdateABI : kLumenTemporalGatherABI;
    const auto parameters = compiledRoughSpecular_ ?
        parameterAbi<LumenTemporalRoughSpecularParams>(baseABI | kLumenTemporalRoughSpecularABIBit) :
        parameterAbi<LumenTemporalGatherParams>(baseABI);
    if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = "Features/DistanceField/LumenTemporalGather", .entryPointName = "lumenTemporalGatherMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = {defines.data(), defineCount}},
            {.parameters = parameters, .debugName = "LumenTemporalGather"}, kernel_, log); !result) {
        return result;
    }
    if (compiledHistoryFix_) {
        const uint64_t fixBaseABI = compiledFastLightingUpdate_ ? kLumenHistoryFixFastUpdateABI : kLumenHistoryFixABI;
        const auto fixParameters = compiledRoughSpecular_ ?
            parameterAbi<LumenHistoryFixRoughSpecularParams>(fixBaseABI | kLumenTemporalRoughSpecularABIBit) :
            parameterAbi<LumenHistoryFixParams>(fixBaseABI);
        if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = "Features/DistanceField/LumenTemporalGather", .entryPointName = "lumenHistoryFixInitWorkMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = {defines.data(), defineCount}},
                {.parameters = fixParameters, .debugName = "LumenHistoryFixInitWork"}, historyFixInitWorkKernel_, log); !result) {
            return result;
        }
        if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = "Features/DistanceField/LumenTemporalGather", .entryPointName = "lumenHistoryFixSetupArgsMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = {defines.data(), defineCount}},
                {.parameters = fixParameters, .debugName = "LumenHistoryFixSetupArgs"}, historyFixSetupArgsKernel_, log); !result) {
            return result;
        }
        if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = "Features/DistanceField/LumenTemporalGather", .entryPointName = "lumenHistoryFixMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = {defines.data(), defineCount}},
                {.parameters = fixParameters, .debugName = "LumenHistoryFix"}, historyFixKernel_, log); !result) {
            return result;
        }
        return ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = "Features/DistanceField/LumenTemporalGather", .entryPointName = "lumenHistoryFixCommitMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = {defines.data(), defineCount}},
            {.parameters = fixParameters, .debugName = "LumenHistoryFixCommit"}, historyFixCommitKernel_, log);
    }
    return {};
}

Result<> LumenTemporalGatherPass::execute(RenderGraphExecutionContext& context)
{
    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    const auto* view = context.viewConstants();
    const auto* world = context.world();
    if (compiledShortRangeAO_ && (!view ||
        (world && world->worldEnvironment().source == environment::EnvironmentSource::PhysicalAtmosphere))) {
        spdlog::error("Lumen Short Range AO requires a graph view and opaque diffuse composition without physical aerial perspective");
        return makeError(Error::InvalidArgument);
    }
    const auto* scene = world ? world->scene() : context.runtimeScene();
    const auto* globalHistory = context.historyResources();
    const bool dynamic = compiledDynamicReprojection_;
    const uint64_t reprojectionRevision = globalHistory
        ? (dynamic ? globalHistory->motionReprojectionInvalidationRevision() :
            globalHistory->sunLightingReprojectionInvalidationRevision())
        : 0;
    const float sunIrradianceMax = world ? world->sunIrradianceMax() : 0.0f;
    const TemporalGatherHistoryContent content{
        .reprojectionRevision = reprojectionRevision,
        .sceneIdentity = scene ? scene->resourceIdentity() : 0,
        .sceneLifetimeRevision = dynamic && scene ? scene->sceneGraph().lifetimeRevision() : 0,
        .sceneStructuralRevision = dynamic && scene ? scene->sceneGraph().structuralRevision() : 0,
        .sceneContentRevision = scene ? scene->contentRevision() : 0,
        .geometryTransformRevision = !dynamic && scene ? scene->geometryTransformRevision() : 0,
        .visibilityRevision = scene ? scene->visibilityRevision() : 0,
        .nonSunLightingRevision = world ? world->nonSunLightingRevision() : 0,
        .environmentRevision = world ? world->environmentRevision() : 0,
        .width = context.width(),
        .height = context.height(),
        .cameraCutSerial = view ? view->frame[3] : 0,
    };

    const bool packedRoughSpecVariance = compiledVarianceGuidedBilateral_ && compiledRoughSpecular_;
    const std::string historyScope = "LumenTemporalGather." + context.passName() + ".";
    const std::array names{historyScope + "diffuse", historyScope + "geometry", historyScope + "shortRangeAO",
        historyScope + "roughSpecular", historyScope + "resolveVariance"};
    const std::array formats{Format::RGBA16Sfloat, Format::R32Uint, Format::R32Uint, Format::RGBA16Sfloat,
        Format::R16Sfloat};
    const std::array enabledHistories{true, true, compiledShortRangeAO_, compiledRoughSpecular_,
        compiledVarianceGuidedBilateral_ && !packedRoughSpecVariance};
    history_.beginFrame(context.frameIndex());
    const bool historyReset = lastContent_ != content || lastFrame_ + 1 != context.frameIndex() || !view || view->frame[1] == 0 ||
        lumenGlobalSunLightingChanged(previousSunIrradianceMax_, sunIrradianceMax);
    if (historyReset) {
        history_.invalidateAll();
    }
    const LumenCelestialMotionSample celestialSample = world
        ? sampleLumenCelestialMotion(world->environmentSnapshot(), sunIrradianceMax)
        : LumenCelestialMotionSample{};
    const float globalLightingFastUpdate = celestialMotion_.update(celestialSample, !historyReset);

    for (size_t index = 0; index < names.size(); ++index) {
        if (!enabledHistories[index]) { continue; }
        const TextureDesc desc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
            .format = formats[index],
            .width = content.width,
            .height = content.height,
            .depth = 1,
            .mipCount = 1,
            .layerCount = 1,
            .memoryLocation = MemoryLocation::Device,
        };
        auto result = history_.ensureTexture(names[index], desc, TextureViewDesc{.format = desc.format});
        if (!result) { return result; }
    }

    const auto currentDiffuse = history_.texture(names[0], HistorySlot::Current);
    const auto currentGeometry = history_.texture(names[1], HistorySlot::Current);
    const auto previousDiffuse = history_.texture(names[0], HistorySlot::Previous);
    const auto previousGeometry = history_.texture(names[1], HistorySlot::Previous);
    const auto previousShortRangeAO = compiledShortRangeAO_ ? history_.texture(names[2], HistorySlot::Previous) : HistoryTextureRef{};
    const auto previousRoughSpecular = compiledRoughSpecular_ ? history_.texture(names[3], HistorySlot::Previous) : HistoryTextureRef{};
    const auto previousResolveVariance = (compiledVarianceGuidedBilateral_ && !packedRoughSpecVariance)
        ? history_.texture(names[4], HistorySlot::Previous) : HistoryTextureRef{};
    const bool historyValid = previousDiffuse.valid && previousGeometry.valid &&
        (!compiledShortRangeAO_ || previousShortRangeAO.valid) &&
        (!compiledRoughSpecular_ || previousRoughSpecular.valid) &&
        (!compiledVarianceGuidedBilateral_ || packedRoughSpecVariance || previousResolveVariance.valid);

    auto& commands = context.commandBuffer();
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
    LumenTemporalRoughSpecularParams roughSpecularParams{};
    auto& params = roughSpecularParams.base;
    params.maxFramesAccumulated = maxFramesAccumulated_;
    params.frameIndex = static_cast<uint32_t>(context.frameIndex());
    if (blueNoiseScalar_) {
        params.blueNoiseScalar = writer.sampledImageHandle(blueNoiseScalar_.get());
    }
    const auto posInput = context.inputTexture("position");
    const auto depthInput = context.inputTexture("sceneDepth");
    if (!posInput.valid() && !depthInput.valid()) {
        spdlog::error("LumenTemporalGatherPass requires either position or sceneDepth input");
        return makeError(Error::InvalidArgument);
    }
    const bool useSceneDepth = !posInput.valid();
    if (useSceneDepth && !view) {
        spdlog::error("LumenTemporalGatherPass sceneDepth position reconstruction requires graph view constants");
        return makeError(Error::InvalidArgument);
    }
    const auto prevPosInput = dynamic ? context.inputTexture("previousPosition") : decltype(posInput){};
    const auto motionInput = dynamic ? context.inputTexture("motionVectors") : decltype(posInput){};
    if (dynamic && !prevPosInput.valid() && !motionInput.valid()) {
        spdlog::error("LumenTemporalGatherPass dynamicReprojection requires either previousPosition or motionVectors input");
        return makeError(Error::InvalidArgument);
    }
    const bool useMotionVectors = dynamic && !prevPosInput.valid();

    params.indirectDiffuse = writer.sampledImageHandle(context.inputTexture("currentIndirectDiffuse").view());
    params.normal = writer.sampledImageHandle(context.inputTexture("normal").view());
    params.position = useSceneDepth ? params.normal : writer.sampledImageHandle(posInput.view());
    if (depthInput.valid()) {
        params.sceneDepth = writer.sampledImageHandle(depthInput.view());
    }
    const auto* directColorResource = context.input("directColor");
    const float hdrPreExposure = compiledPreExposedHdr_
        ? ((directColorResource != nullptr && std::isfinite(directColorResource->hdrPreExposure) &&
            directColorResource->hdrPreExposure > 0.0f)
              ? directColorResource->hdrPreExposure : 1.0f)
        : 1.0f;
    params.directColor = writer.sampledImageHandle(context.inputTexture("directColor").view());
    params.hdrPreExposure = hdrPreExposure;
    params.geometryFlags = (useSceneDepth ? kLumenTemporalGeomUseSceneDepth : 0u) |
        (useMotionVectors ? kLumenTemporalGeomUseMotionVectors : 0u);
    params.historyLinearSampler = writer.samplerHandle(SamplerDesc{});
    params.historyPointSampler = writer.samplerHandle(SamplerDesc{
        .minFilter = SamplerFilter::Nearest,
        .magFilter = SamplerFilter::Nearest,
        .mipFilter = SamplerFilter::Nearest,
    });
    params.previousDiffuse = historyValid ? writer.sampledImageHandle(previousDiffuse.view) : params.indirectDiffuse;
    params.previousGeometry = historyValid ? writer.sampledImageHandle(previousGeometry.view) : ShaderSampledImage{};
    if (compiledExportDiagnostics_) {
        params.indirectOutput = writer.storageImageHandle(context.outputTexture("indirectDiffuse").view());
        params.historyWeight = writer.storageImageHandle(context.outputTexture("historyWeight").view());
    }
    const bool directToHistory = compiledHistoryFix_ && !compiledExportDiagnostics_;
    params.color = writer.storageImageHandle(context.outputTexture("color").view());
    // Direct-to-History (when diagnostic outputs are off) avoids duplicate full-res temp writes on steady-state tiles.
    params.currentDiffuse = (compiledHistoryFix_ && !directToHistory)
        ? writer.storageImageHandle(context.outputTexture("historyFixTempDiffuse").view())
        : writer.storageImageHandle(currentDiffuse.view);
    params.currentGeometry = writer.storageImageHandle(currentGeometry.view);
    params.historyValid = historyValid;
    params.globalLightingFastUpdate = globalLightingFastUpdate;
    params.neighborhoodClampGamma = neighborhoodClampGamma_;
    params.width = content.width;
    params.height = content.height;
    if (view) {
        params.currentCamera = view->current;
        params.previousCamera = view->previous;
        params.previousJitter[0] = view->jitter[2];
        params.previousJitter[1] = view->jitter[3];
        params.currentJitter[0] = view->jitter[0];
        params.currentJitter[1] = view->jitter[1];
    }
    using Access = RenderGraphResourceAccess;
    std::vector<RenderGraphStageUse> uses{
        {"currentIndirectDiffuse", Access::TextureSampleRead},
        {useSceneDepth ? "sceneDepth" : "position", Access::TextureSampleRead},
        {"normal", Access::TextureSampleRead}, {"directColor", Access::TextureSampleRead},
        {"color", Access::TextureStorageWrite},
        {"currentDiffuse", Access::TextureStorageWrite},
        {"currentGeometry", Access::TextureStorageWrite},
    };
    if (compiledExportDiagnostics_) {
        uses.insert(uses.end(), {
            {"indirectDiffuse", Access::TextureStorageWrite},
            {"historyWeight", Access::TextureStorageWrite},
        });
    }
    if (compiledComposeReflections_) {
        params.bilateralReflections = writer.sampledImageHandle(context.inputTexture("bilateralReflections").view());
        params.specular = writer.sampledImageHandle(context.inputTexture("specular").view());
        params.reflectionMaxRoughness = reflectionMaxRoughness_;
        uses.insert(uses.end(), {
            {"bilateralReflections", Access::TextureSampleRead},
            {"specular", Access::TextureSampleRead},
        });
    }
    const uint64_t totalTiles = uint64_t((content.width + 7u) / 8u) * uint64_t((content.height + 7u) / 8u);
    const bool directHistoryFixDispatch = compiledHistoryFix_ && totalTiles <= kHistoryFixMaxDispatchX;
    if (compiledHistoryFix_) {
        params.historyFinalDiffuse = writer.storageImageHandle(currentDiffuse.view);
        params.historyFixWorkCount = writer.buffer(
            (directHistoryFixDispatch ? context.outputBuffer("historyFixDispatchArgs") : context.outputBuffer("historyFixWorkCount")).buffer());
        params.historyFixActiveTiles = writer.buffer(context.outputBuffer("historyFixActiveTiles").buffer());
        params.historyFixNumFrames = std::min(historyFixNumFrames_, maxFramesAccumulated_);
        params.bilateralVarianceThreshold = bilateralVarianceThreshold_;
        uses.insert(uses.end(), {
            {directHistoryFixDispatch ? "historyFixDispatchArgs" : "historyFixWorkCount", Access::BufferStorageReadWrite},
            {"historyFixActiveTiles", Access::BufferStorageWrite},
        });
        if (!directToHistory) {
            uses.push_back({"historyFixTempDiffuse", Access::TextureStorageWrite});
        }
    }
    if (dynamic) {
        if (useMotionVectors) {
            params.motionVectors = writer.sampledImageHandle(motionInput.view());
            uses.push_back({"motionVectors", Access::TextureSampleRead});
        } else {
            params.previousPosition = writer.sampledImageHandle(prevPosInput.view());
            uses.push_back({"previousPosition", Access::TextureSampleRead});
        }
    }
    if (compiledFastLightingUpdate_ && compiledExportDiagnostics_) {
        params.fastUpdateAmount = writer.storageImageHandle(context.outputTexture("fastUpdateAmount").view());
        uses.push_back({"fastUpdateAmount", Access::TextureStorageWrite});
    }
    const auto import = [](std::string_view name, const HistoryTextureRef& texture) {
        return RenderGraphTextureImport{name, texture.texture, texture.view, texture.state, ResourceState::ShaderRead};
    };
    std::vector<RenderGraphTextureImport> textures{
        import("currentDiffuse", currentDiffuse), import("currentGeometry", currentGeometry),
    };
    if (historyValid) {
        uses.insert(uses.end(), {{"previousDiffuse", Access::TextureSampleRead}, {"previousGeometry", Access::TextureSampleRead}});
        textures.push_back(import("previousDiffuse", previousDiffuse));
        textures.push_back(import("previousGeometry", previousGeometry));
    }
    HistoryTextureRef currentShortRangeAO{};
    if (compiledShortRangeAO_) {
        currentShortRangeAO = history_.texture(names[2], HistorySlot::Current);
        params.shortRangeAORaw = writer.sampledImageHandle(context.inputTexture("shortRangeAORaw").view());
        params.diffuseAlbedo = writer.sampledImageHandle(context.inputTexture("diffuseAlbedo").view());
        params.hasDiffuseAlbedo = 1u;
        params.shortRangeAO = writer.storageImageHandle(context.outputTexture("shortRangeAO").view());
        params.currentShortRangeAO = (compiledHistoryFix_ && !directToHistory)
            ? writer.storageImageHandle(context.outputTexture("historyFixTempShortRangeAO").view())
            : writer.storageImageHandle(currentShortRangeAO.view);
        params.historyFinalShortRangeAO = writer.storageImageHandle(currentShortRangeAO.view);
        params.previousShortRangeAO = historyValid ? writer.sampledImageHandle(previousShortRangeAO.view) : params.shortRangeAORaw;
        uses.insert(uses.end(), {{"shortRangeAORaw", Access::TextureSampleRead},
            {"diffuseAlbedo", Access::TextureSampleRead},
            {"shortRangeAO", Access::TextureStorageWrite}, {"currentShortRangeAO", Access::TextureStorageWrite}});
        if (compiledHistoryFix_ && !directToHistory) {
            uses.push_back({"historyFixTempShortRangeAO", Access::TextureStorageWrite});
        }
        textures.push_back(import("currentShortRangeAO", currentShortRangeAO));
        if (historyValid) {
            uses.push_back({"previousShortRangeAO", Access::TextureSampleRead});
            textures.push_back(import("previousShortRangeAO", previousShortRangeAO));
        }
    } else if (compiledHistoryFix_) {
        const auto optionalAlbedo = context.inputTexture("diffuseAlbedo");
        if (optionalAlbedo.valid()) {
            params.diffuseAlbedo = writer.sampledImageHandle(optionalAlbedo.view());
            params.hasDiffuseAlbedo = 1u;
            uses.push_back({"diffuseAlbedo", Access::TextureSampleRead});
        }
    }
    HistoryTextureRef currentRoughSpecular{};
    if (compiledRoughSpecular_) {
        currentRoughSpecular = history_.texture(names[3], HistorySlot::Current);
        roughSpecularParams.roughSpecular = writer.sampledImageHandle(context.inputTexture("currentRoughSpecular").view());
        if (compiledExportRoughSpecular_) {
            roughSpecularParams.roughSpecularOutput = writer.storageImageHandle(context.outputTexture("roughSpecular").view());
        }
        roughSpecularParams.currentRoughSpecular = (compiledHistoryFix_ && !directToHistory)
            ? writer.storageImageHandle(context.outputTexture("historyFixTempRoughSpecular").view())
            : writer.storageImageHandle(currentRoughSpecular.view);
        params.historyFinalRoughSpecular = writer.storageImageHandle(currentRoughSpecular.view);
        roughSpecularParams.previousRoughSpecular = historyValid ? writer.sampledImageHandle(previousRoughSpecular.view) :
            roughSpecularParams.roughSpecular;
        uses.insert(uses.end(), {{"currentRoughSpecular", Access::TextureSampleRead},
            {"roughSpecularHistory", Access::TextureStorageWrite}});
        if (compiledExportRoughSpecular_) {
            uses.push_back({"roughSpecular", Access::TextureStorageWrite});
        }
        if (compiledHistoryFix_ && !directToHistory) {
            uses.push_back({"historyFixTempRoughSpecular", Access::TextureStorageWrite});
        }
        textures.push_back(import("roughSpecularHistory", currentRoughSpecular));
        if (historyValid) {
            uses.push_back({"previousRoughSpecular", Access::TextureSampleRead});
            textures.push_back(import("previousRoughSpecular", previousRoughSpecular));
        }
    }
    HistoryTextureRef currentResolveVariance{};
    if (compiledVarianceGuidedBilateral_) {
        params.resolveVariance = writer.sampledImageHandle(context.inputTexture("resolveVariance").view());
        uses.push_back({"resolveVariance", Access::TextureSampleRead});
        if (!packedRoughSpecVariance) {
            currentResolveVariance = history_.texture(names[4], HistorySlot::Current);
            params.previousResolveVariance = historyValid
                ? writer.sampledImageHandle(previousResolveVariance.view) : params.resolveVariance;
            params.currentResolveVariance = writer.storageImageHandle(currentResolveVariance.view);
            uses.push_back({"currentResolveVariance", Access::TextureStorageWrite});
            textures.push_back(import("currentResolveVariance", currentResolveVariance));
            if (historyValid) {
                uses.push_back({"previousResolveVariance", Access::TextureSampleRead});
                textures.push_back(import("previousResolveVariance", previousResolveVariance));
            }
        }
    }
    const bool publishScreenHistory = publishesScreenTraceHistory();
    const auto screenNames = publishScreenHistory ? lumenScreenTraceHistoryNames(context.passName()) : std::array<std::string, 2>{};
    const bool publishTemporal = publishesTemporalHistory();
    const auto temporalNames = publishTemporal ? lumenTemporalHistoryNames(context.passName()) : std::array<std::string, 2>{};
    auto& graphHistory = context.graphHistoryResources();
    if (publishTemporal) {
        if (auto result = ensureLumenTemporalHistory(
                graphHistory, temporalNames, params.width, params.height, compiledDynamicReprojection_); !result) {
            return result;
        }
        const auto temporalState = graphHistory.texture(temporalNames[0], HistorySlot::Current);
        const auto temporalGeometry = graphHistory.texture(temporalNames[1], HistorySlot::Current);
        params.temporalHistoryState = writer.storageImageHandle(temporalState.view);
        params.temporalHistoryGeometry = writer.storageImageHandle(temporalGeometry.view);
        params.publishTemporalHistory = 1u;
        uses.insert(uses.end(), {{"temporalHistoryState", Access::TextureStorageWrite},
            {"temporalHistoryGeometry", Access::TextureStorageWrite}});
        textures.push_back(import("temporalHistoryState", temporalState));
        textures.push_back(import("temporalHistoryGeometry", temporalGeometry));
    }
    HistoryTextureRef screenDepthRef{}, screenColorRef{};
    if (publishScreenHistory) {
        if (auto result = ensureLumenScreenTraceHistory(
                graphHistory, screenNames, params.width, params.height, compiledFastLightingUpdate_); !result) {
            return result;
        }
        screenDepthRef = graphHistory.texture(screenNames[0], HistorySlot::Current);
        screenColorRef = graphHistory.texture(screenNames[1], HistorySlot::Current);
        params.sceneDepth = writer.sampledImageHandle(context.inputTexture("sceneDepth").view());
        params.screenHistoryDepth = writer.storageImageHandle(screenDepthRef.view);
        params.screenHistoryColor = writer.storageImageHandle(screenColorRef.view);
        params.publishScreenTraceHistory = 1u;
        if (!useSceneDepth) {
            uses.push_back({"sceneDepth", Access::TextureSampleRead});
        }
        uses.insert(uses.end(), {
            {"screenHistoryDepth", Access::TextureStorageWrite}, {"screenHistoryColor", Access::TextureStorageWrite}});
        textures.push_back(import("screenHistoryDepth", screenDepthRef));
        textures.push_back(import("screenHistoryColor", screenColorRef));
    }
    const uint64_t baseABI = compiledFastLightingUpdate_ ? kLumenTemporalFastUpdateABI : kLumenTemporalGatherABI;
    const auto encoded = compiledRoughSpecular_ ? writer.encode(roughSpecularParams, baseABI | kLumenTemporalRoughSpecularABIBit) :
        writer.encode(params, baseABI);
    if (!encoded) { return makeError(encoded.error()); }

    std::vector<RenderGraphStage> stages;
    EncodedParameters encodedHistoryFix{};
    EncodedParameters encodedHistoryFixCommit{};
    std::vector<RenderGraphStageUse> fixUses;
    std::vector<RenderGraphStageUse> commitUses;
    const RenderGraphStageUse initFixUses[]{
        {"historyFixWorkCount", Access::BufferStorageWrite},
        {"historyFixDispatchArgs", Access::BufferStorageWrite},
    };
    const RenderGraphStageUse setupFixUses[]{
        {"historyFixWorkCount", Access::BufferStorageRead},
        {"historyFixDispatchArgs", Access::BufferStorageWrite},
    };
    if (compiledHistoryFix_) {
        LumenHistoryFixRoughSpecularParams fixRoughParams{};
        auto& fix = fixRoughParams.base;
        fix.tempDiffuse = directToHistory
            ? writer.sampledImageHandle(currentDiffuse.view)
            : writer.sampledImageHandle(context.outputTexture("historyFixTempDiffuse").view());
        fix.position = params.position;
        fix.normal = params.normal;
        fix.directColor = params.directColor;
        fix.indirectDiffuse = params.indirectDiffuse;
        fix.indirectOutput = params.indirectOutput;
        fix.color = params.color;
        fix.currentDiffuse = directToHistory
            ? writer.storageImageHandle(context.outputTexture("historyFixTempDiffuse").view())
            : writer.storageImageHandle(currentDiffuse.view);
        fix.width = params.width;
        fix.height = params.height;
        fix.frameIndex = params.frameIndex;
        fix.maxFramesAccumulated = maxFramesAccumulated_;
        // UE6 LumenScreenProbeGather.cpp:1467-1470 parameter clamping.
        fix.historyFixNumFrames = std::min(historyFixNumFrames_, maxFramesAccumulated_);
        fix.historyFixNumSamplePairs = (std::clamp(historyFixNumSamples_, 1u, 32u) + 1u) / 2u;
        fix.historyFixKernelRadius = std::clamp(historyFixKernelRadius_, 1.0f, 64.0f);
        fix.historyFixDepthWeightScale = std::max(historyFixDepthWeightScale_, 0.0f);
        fix.bilateralVarianceThreshold = bilateralVarianceThreshold_;
        fix.bilateralStrongVarianceThreshold = bilateralStrongVarianceThreshold_;
        fix.historyFixWorkCount = writer.buffer(context.outputBuffer("historyFixWorkCount").buffer());
        fix.historyFixActiveTiles = params.historyFixActiveTiles;
        fix.historyFixDispatchArgs = writer.buffer(context.outputBuffer("historyFixDispatchArgs").buffer());
        fix.maxDispatchX = kHistoryFixMaxDispatchX;
        fix.sceneDepth = params.sceneDepth;
        fix.useSceneDepth = useSceneDepth ? 1u : 0u;
        fix.currentCamera = params.currentCamera;
        fix.currentJitter[0] = params.currentJitter[0];
        fix.currentJitter[1] = params.currentJitter[1];
        fix.directDispatch = directHistoryFixDispatch ? 1u : 0u;
        fix.hdrPreExposure = hdrPreExposure;
        fixUses = {
            {"historyFixDispatchArgs", Access::BufferIndirectRead},
            {"historyFixActiveTiles", Access::BufferStorageRead},
            {directToHistory ? "currentDiffuse" : "historyFixTempDiffuse", Access::TextureSampleRead},
            {useSceneDepth ? "sceneDepth" : "position", Access::TextureSampleRead}, {"normal", Access::TextureSampleRead},
            {"directColor", Access::TextureSampleRead},
            {"color", Access::TextureStorageWrite},
            {directToHistory ? "historyFixTempDiffuse" : "currentDiffuse", Access::TextureStorageWrite},
        };
        if (!directHistoryFixDispatch) {
            fixUses.push_back({"historyFixWorkCount", Access::BufferStorageRead});
        }
        if (directToHistory) {
            commitUses = {
                {"historyFixDispatchArgs", Access::BufferIndirectRead},
                {"historyFixActiveTiles", Access::BufferStorageRead},
                {"historyFixTempDiffuse", Access::TextureSampleRead},
                {"currentDiffuse", Access::TextureStorageWrite},
            };
            if (!directHistoryFixDispatch) {
                commitUses.push_back({"historyFixWorkCount", Access::BufferStorageRead});
            }
        }
        if (compiledExportDiagnostics_) {
            fixUses.insert(fixUses.end(), {
                {"currentIndirectDiffuse", Access::TextureSampleRead},
                {"indirectDiffuse", Access::TextureStorageWrite},
            });
        }
        if (compiledComposeReflections_) {
            fix.bilateralReflections = params.bilateralReflections;
            fix.specular = params.specular;
            fix.reflectionMaxRoughness = params.reflectionMaxRoughness;
            fixUses.insert(fixUses.end(), {
                {"bilateralReflections", Access::TextureSampleRead},
                {"specular", Access::TextureSampleRead},
            });
        }
        if (compiledVarianceGuidedBilateral_ && !packedRoughSpecVariance) {
            fix.resolveVariance = writer.sampledImageHandle(currentResolveVariance.view);
            fixUses.push_back({"currentResolveVariance", Access::TextureSampleRead});
        }
        if (compiledShortRangeAO_) {
            fix.diffuseAlbedo = params.diffuseAlbedo;
            fix.hasDiffuseAlbedo = 1u;
            fix.tempShortRangeAO = directToHistory
                ? writer.sampledImageHandle(currentShortRangeAO.view)
                : writer.sampledImageHandle(context.outputTexture("historyFixTempShortRangeAO").view());
            fix.shortRangeAO = params.shortRangeAO;
            fix.currentShortRangeAO = directToHistory
                ? writer.storageImageHandle(context.outputTexture("historyFixTempShortRangeAO").view())
                : writer.storageImageHandle(currentShortRangeAO.view);
            fixUses.insert(fixUses.end(), {{"diffuseAlbedo", Access::TextureSampleRead},
                {directToHistory ? "currentShortRangeAO" : "historyFixTempShortRangeAO", Access::TextureSampleRead},
                {"shortRangeAO", Access::TextureStorageWrite},
                {directToHistory ? "historyFixTempShortRangeAO" : "currentShortRangeAO", Access::TextureStorageWrite}});
            if (directToHistory) {
                commitUses.insert(commitUses.end(), {
                    {"historyFixTempShortRangeAO", Access::TextureSampleRead},
                    {"currentShortRangeAO", Access::TextureStorageWrite},
                });
            }
        } else if (params.hasDiffuseAlbedo != 0u) {
            fix.diffuseAlbedo = params.diffuseAlbedo;
            fix.hasDiffuseAlbedo = 1u;
            fixUses.push_back({"diffuseAlbedo", Access::TextureSampleRead});
        }
        if (compiledRoughSpecular_) {
            fixRoughParams.tempRoughSpecular = directToHistory
                ? writer.sampledImageHandle(currentRoughSpecular.view)
                : writer.sampledImageHandle(context.outputTexture("historyFixTempRoughSpecular").view());
            fixRoughParams.roughSpecularOutput = roughSpecularParams.roughSpecularOutput;
            fixRoughParams.currentRoughSpecular = directToHistory
                ? writer.storageImageHandle(context.outputTexture("historyFixTempRoughSpecular").view())
                : writer.storageImageHandle(currentRoughSpecular.view);
            fixUses.insert(fixUses.end(), {
                {directToHistory ? "roughSpecularHistory" : "historyFixTempRoughSpecular", Access::TextureSampleRead},
                {directToHistory ? "historyFixTempRoughSpecular" : "roughSpecularHistory", Access::TextureStorageWrite}});
            if (compiledExportRoughSpecular_) {
                fixUses.push_back({"roughSpecular", Access::TextureStorageWrite});
            }
            if (directToHistory) {
                commitUses.insert(commitUses.end(), {
                    {"historyFixTempRoughSpecular", Access::TextureSampleRead},
                    {"roughSpecularHistory", Access::TextureStorageWrite},
                });
            }
        }
        if (publishScreenHistory) {
            fix.sceneDepth = params.sceneDepth;
            fix.screenHistoryDepth = params.screenHistoryDepth;
            fix.screenHistoryColor = params.screenHistoryColor;
            fix.publishScreenTraceHistory = 1u;
            if (!useSceneDepth) {
                fixUses.push_back({"sceneDepth", Access::TextureSampleRead});
            }
            fixUses.insert(fixUses.end(), {
                {"screenHistoryDepth", Access::TextureStorageWrite}, {"screenHistoryColor", Access::TextureStorageWrite}});
        }
        const uint64_t fixBaseABI = compiledFastLightingUpdate_ ? kLumenHistoryFixFastUpdateABI : kLumenHistoryFixABI;
        const auto fixEncoded = compiledRoughSpecular_
            ? writer.encode(fixRoughParams, fixBaseABI | kLumenTemporalRoughSpecularABIBit)
            : writer.encode(fix, fixBaseABI);
        if (!fixEncoded) { return makeError(fixEncoded.error()); }
        encodedHistoryFix = *fixEncoded;

        if (directToHistory) {
            LumenHistoryFixRoughSpecularParams commitRoughParams = fixRoughParams;
            commitRoughParams.base.tempDiffuse = writer.sampledImageHandle(context.outputTexture("historyFixTempDiffuse").view());
            commitRoughParams.base.currentDiffuse = writer.storageImageHandle(currentDiffuse.view);
            if (compiledShortRangeAO_) {
                commitRoughParams.base.tempShortRangeAO = writer.sampledImageHandle(context.outputTexture("historyFixTempShortRangeAO").view());
                commitRoughParams.base.currentShortRangeAO = writer.storageImageHandle(currentShortRangeAO.view);
            }
            if (compiledRoughSpecular_) {
                commitRoughParams.tempRoughSpecular = writer.sampledImageHandle(context.outputTexture("historyFixTempRoughSpecular").view());
                commitRoughParams.currentRoughSpecular = writer.storageImageHandle(currentRoughSpecular.view);
            }
            const auto commitEncoded = compiledRoughSpecular_
                ? writer.encode(commitRoughParams, fixBaseABI | kLumenTemporalRoughSpecularABIBit)
                : writer.encode(commitRoughParams.base, fixBaseABI);
            if (!commitEncoded) { return makeError(commitEncoded.error()); }
            encodedHistoryFixCommit = *commitEncoded;
        }

        stages.push_back({"Initialize history fix work count", initFixUses,
            [&](CommandBuffer& cmd) {
                return historyFixInitWorkKernel_.dispatch(cmd, encodedHistoryFix, 1u, 1u, 1u);
            }});
    }
    stages.push_back({"Reproject and accumulate diffuse", uses,
        [&](CommandBuffer& cmd) {
            return kernel_.dispatch(cmd, *encoded, (params.width + 7u) / 8u, (params.height + 7u) / 8u, 1);
        }});
    if (compiledHistoryFix_) {
        if (!directHistoryFixDispatch) {
            stages.push_back({"Set up history fix dispatch", setupFixUses,
                [&](CommandBuffer& cmd) {
                    return historyFixSetupArgsKernel_.dispatch(cmd, encodedHistoryFix, 1u, 1u, 1u);
                }});
        }
        stages.push_back({"Fix disoccluded lighting history", fixUses,
            [&](CommandBuffer& cmd) -> Result<> {
                const auto dispatch = context.outputBuffer("historyFixDispatchArgs").buffer()->slice(
                    {0u, 3u * sizeof(uint32_t)});
                if (!dispatch) { return makeError(dispatch.error()); }
                return historyFixKernel_.dispatchIndirect(cmd, encodedHistoryFix, *dispatch);
            }});
        if (directToHistory) {
            stages.push_back({"Commit fixed lighting history", commitUses,
                [&](CommandBuffer& cmd) -> Result<> {
                    const auto dispatch = context.outputBuffer("historyFixDispatchArgs").buffer()->slice(
                        {0u, 3u * sizeof(uint32_t)});
                    if (!dispatch) { return makeError(dispatch.error()); }
                    return historyFixCommitKernel_.dispatchIndirect(cmd, encodedHistoryFixCommit, *dispatch);
                }});
        }
    }
    auto result = context.executeStages(stages, {}, textures);
    if (!result) { return result; }

    for (size_t index = 0; index < names.size(); ++index) {
        if (!enabledHistories[index]) { continue; }
        result = history_.publishTextureState(commands, names[index], HistorySlot::Current, ResourceState::ShaderRead, true);
        if (!result) { return result; }
    }
    if (publishTemporal) {
        for (const auto& name : temporalNames) {
            result = graphHistory.publishTextureState(commands, name, HistorySlot::Current, ResourceState::ShaderRead, true);
            if (!result) { return result; }
        }
    }
    if (publishScreenHistory) {
        for (const auto& name : screenNames) {
            result = graphHistory.publishTextureState(commands, name, HistorySlot::Current, ResourceState::ShaderRead, true);
            if (!result) { return result; }
        }
    }
    lastContent_ = content;
    lastFrame_ = context.frameIndex();
    previousSunIrradianceMax_ = sunIrradianceMax;
    return {};
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenTemporalGatherPass()
{
    return std::make_unique<LumenTemporalGatherPass>();
}

} // namespace metallic::render::builtin_pass
