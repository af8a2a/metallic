#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/Environment/CloudNeuralResources.h"
#include "Runtime/Render/Environment/VolumetricCloudViewParameters.h"
#include "Runtime/Render/GAPI/CommandSubmission.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"

#include <spdlog/spdlog.h>
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenBlueNoise.h"
#include "Runtime/Render/Shadow/VirtualShadowMapWorld.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <deque>
#include <unordered_map>

namespace metallic::render::builtin_pass {
namespace {

using Access = RenderGraphResourceAccess;
using StageUse = RenderGraphStageUse;
constexpr char kStaticCount[] = "cloudStaticSampleCount";
constexpr char kPreviousStaticCount[] = "previousCloudStaticSampleCount";
constexpr char kFarShadowVoxels[] = "farShadowVoxels";
constexpr char kFarShadowUpdate[] = "farShadowUpdate";
constexpr char kNeuralEnvLut[] = "neuralEnvLut";
constexpr char kFroxelHistory[] = "froxelHistory";
constexpr char kPrevFroxelHistory[] = "prevFroxelHistory";
constexpr char kFroxelRange[] = "froxelRange";
constexpr char kPrevFroxelRange[] = "prevFroxelRange";
constexpr char kFroxelDilatedOcc[] = "froxelDilatedOcc";
constexpr char kPrevFroxelDilatedOcc[] = "prevFroxelDilatedOcc";
constexpr char kFroxelRaw[] = "froxelRaw";
constexpr char kFroxelRawOcc[] = "froxelRawOcc";
constexpr char kFroxelActiveBuffer[] = "activeFroxels";
constexpr char kFroxelIndirectArgs[] = "froxelIndirectArgs";
constexpr char kDefaultVoxelTraceMode[] = "Fixed";
constexpr char kDefaultShadingMode[] = "FollowWorld";
constexpr char kDefaultNeuralEvalMode[] = "PerSample";
constexpr char kDefaultNeuralProfile[] = "Balanced";
constexpr char kDefaultNeuralBackend[] = "Auto";
constexpr char kDefaultFarShadowCacheMode[] = "Auto";
constexpr float kDefaultNeuralScale = 1.0f;
constexpr float kMinNeuralScale = 0.0f;
constexpr float kMaxNeuralScale = 4.0f;
constexpr uint32_t kFarShadowUpdatePhases = 4;
constexpr double kMaxFarShadowWindDriftMeters = 25.0;
constexpr uint64_t kFroxelActiveBufferBytes = 3'686'416ull;
constexpr uint64_t kFroxelIndirectArgsBytes = 16ull;
static_assert(kCloudFarShadowWidth % (8u * kFarShadowUpdatePhases) == 0);
static_assert(kCloudFarShadowHeight == 32u);
static_assert(kFroxelActiveBufferBytes >= (uint64_t(kCloudFroxelMaxCount) + 1ull) * sizeof(uint32_t));

float computeFroxelRadianceScale(const GPUAtmosphereParameters& a)
{
    const double ox = a.observerPlanetBottom[0];
    const double oy = a.observerPlanetBottom[1];
    const double oz = a.observerPlanetBottom[2];
    const double r = std::hypot(ox, oy, oz);
    const double ux = (r > 1e-6) ? (ox / r) : 0.0;
    const double uy = (r > 1e-6) ? (oy / r) : 1.0;
    const double uz = (r > 1e-6) ? (oz / r) : 0.0;

    const auto lightEffectivePeak = [&](const AtmosphereFloat4& dirRad, const AtmosphereFloat4& irrEn) -> float {
        if (irrEn[3] <= 0.0f) { return 0.0f; }
        const float peak = std::max({irrEn[0], irrEn[1], irrEn[2], 0.0f}) * irrEn[3];
        if (peak <= 0.0f) { return 0.0f; }
        const double sinElev = double(dirRad[0]) * ux + double(dirRad[1]) * uy + double(dirRad[2]) * uz;
        if (sinElev >= -0.05) { return peak; }
        if (sinElev <= -0.26) { return 0.0f; }
        const double t = (-0.05 - sinElev) / (-0.05 - (-0.26));
        return static_cast<float>(double(peak) * std::pow(10.0, -5.0 * t));
    };

    const float sunRef = lightEffectivePeak(a.sunDirectionRadius, a.sunIrradianceEnabled);
    const float moonRef = lightEffectivePeak(a.moonDirectionRadius, a.moonIrradianceEnabled);
    const float refPeak = std::max(sunRef, moonRef);
    if (!std::isfinite(refPeak) || refPeak <= 1e-18f) {
        return 1.0f;
    }
    return 1.0f / refPeak;
}

float haltonSequence(uint32_t index, uint32_t base)
{
    float f = 1.0f;
    float r = 0.0f;
    while (index > 0u) {
        f /= float(base);
        r += f * float(index % base);
        index /= base;
    }
    return r;
}

CloudNeuralProfile cloudNeuralProfileFromIndex(uint32_t index)
{
    switch (index) {
    case 0u: return CloudNeuralProfile::Performance;
    case 2u: return CloudNeuralProfile::Quality;
    default: return CloudNeuralProfile::Balanced;
    }
}

uint32_t neuralEvalFlagsForProfile(CloudNeuralProfile profile)
{
    switch (profile) {
    case CloudNeuralProfile::Performance:
        return kCloudNeuralFlagMultiScatterStride2 | kCloudNeuralFlagFarShadowStride4 | kCloudNeuralFlagEarlyOutT015;
    case CloudNeuralProfile::Balanced:
        return kCloudNeuralFlagMultiScatterStride2 | kCloudNeuralFlagFarShadowStride4;
    case CloudNeuralProfile::Quality:
        return 0u;
    }
    return kCloudNeuralFlagMultiScatterStride2 | kCloudNeuralFlagFarShadowStride4;
}

struct CloudKernelKey {
    VolumetricCloudShaderEntry entry = VolumetricCloudShaderEntry::FullResolution;
    bool neural = false;
    bool coopVec = false;
    uint32_t hiddenDim = 0u;
    uint32_t hiddenLayers = 0u;
    bool shellOnly = false;
    bool froxel = false;

    bool operator==(const CloudKernelKey&) const = default;
};

struct CloudKernelKeyHash {
    size_t operator()(const CloudKernelKey& key) const noexcept
    {
        uint64_t h = static_cast<uint64_t>(key.entry);
        h = (h << 1) | uint64_t(key.neural);
        h = (h << 1) | uint64_t(key.coopVec);
        h = (h << 1) | uint64_t(key.shellOnly);
        h = (h << 1) | uint64_t(key.froxel);
        h = (h << 8) | uint64_t(key.hiddenDim & 0xFFu);
        h = (h << 8) | uint64_t(key.hiddenLayers & 0xFFu);
        return std::hash<uint64_t>{}(h);
    }
};

struct CloudFroxelShadeKey {
    bool coopVec = false;
    uint32_t hiddenDim = 64u;
    uint32_t hiddenLayers = 4u;

    bool operator==(const CloudFroxelShadeKey&) const = default;
};

struct CloudFroxelShadeKeyHash {
    size_t operator()(const CloudFroxelShadeKey& key) const noexcept
    {
        uint64_t h = uint64_t(key.coopVec);
        h = (h << 8) | uint64_t(key.hiddenDim & 0xFFu);
        h = (h << 8) | uint64_t(key.hiddenLayers & 0xFFu);
        return std::hash<uint64_t>{}(h);
    }
};

// Each frame traces one of four interleaved locations in the reconstruction grid.
struct CloudChannel {
    const char* trace;
    const char* current;
    const char* previous;
    Format format;
    ColorValue clear;
    ShaderSampledImage VolumetricCloudViewParams::*input;
    ShaderSampledImage VolumetricCloudViewParams::*past;
    ShaderStorageImage VolumetricCloudViewParams::*output;
};
using CloudParams = VolumetricCloudViewParams;
constexpr float kDefaultDistanceToSampleMaxCountKm = 15.0f;
// UE 5.7.4 VolumetricCloudComponent.h base samples and VolumetricCloudRendering.cpp Scalability caps.
constexpr int32_t kDefaultViewRaySamples = 96, kMaxViewRaySamples = 768;
constexpr int32_t kDefaultShadowViewRaySamples = 10, kMaxShadowViewRaySamples = 80;
constexpr std::array<CloudChannel, 4> kCloudChannels{{
    {"traceFar", "currentFar", "previousFar", Format::RGBA32Sfloat, {0, 0, 0, 1},
        &CloudParams::currentFar, &CloudParams::previousFar, &CloudParams::writeFar},
    {"traceNear", "currentNear", "previousNear", Format::RGBA32Sfloat, {0, 0, 0, 1},
        &CloudParams::currentNear, &CloudParams::previousNear, &CloudParams::writeNear},
    {"traceDepth", "currentDepth", "previousDepth", Format::RGBA32Sfloat, {65504, 65504, 65504, 65504},
        &CloudParams::currentDepth, &CloudParams::previousDepth, &CloudParams::writeDepth},
    {"traceRepresentativeDepth", "currentRepresentative", "previousRepresentative", Format::RG32Sfloat, {},
        &CloudParams::currentRepresentativeDepth, &CloudParams::previousRepresentativeDepth, &CloudParams::writeRepresentativeDepth},
}};

struct CloudHistoryContent {
    uint64_t scene, discontinuity, atmosphereRevision, rasterSettings;
    uint32_t viewIndex, viewGeneration, cutSerial, width, height, skyVisible;
    float invDistanceToSampleCountMax;
    uint32_t viewRaySampleMaxCount, shadowViewRaySampleMaxCount;
    uint32_t historyDivisor;
    uint32_t shadingMode, neuralEvaluationMode, neuralBackend, neuralProfile, neuralEvalFlags;
    float neuralMultiScatterScale, neuralAmbientScale, neuralGroundBounceScale;
    bool cachedFarShadow, splitNearFarIntegration;
    environment::WeatherState weather;
    std::array<environment::CelestialLight, environment::kCelestialLightCount> authoredLights;
    environment::EnvironmentTimeState authoredTime;
    environment::AstronomyState astronomy;
    bool operator==(const CloudHistoryContent&) const = default;
};

struct CloudFroxelHistoryContent {
    uint64_t scene, discontinuity, atmosphereRevision;
    uint32_t cutSerial, viewRaySampleMaxCount, shadowViewRaySampleMaxCount;
    uint32_t shadowMask, neuralBackend, neuralProfile;
    float neuralMultiScatterScale, neuralAmbientScale, neuralGroundBounceScale;
    bool cachedFarShadow;
    environment::WeatherState weather;
    std::array<environment::CelestialLight, environment::kCelestialLightCount> authoredLights;
    environment::EnvironmentTimeState authoredTime;
    environment::AstronomyState astronomy;
    bool operator==(const CloudFroxelHistoryContent&) const = default;
};

struct CloudFroxelWrite {
    CloudFroxelHistoryContent content;
    ViewCameraConstants camera;
    float radianceScale = 1.0f;
    double elapsedSeconds = 0.0;
    uint32_t nextFrameId = 0u;
};

struct CloudFarShadowKey {
    uint64_t scene;
    std::array<double, 3> planetCenter;
    float bottomRadiusKm, extinctionPerKm, enabled;
    CloudViewFloat4 gridMinKm, gridInvExtentKm, layer, shape;
    std::array<float, 3> detail;
    std::array<float, 2> windDirection;
    float patternPeriodKm, windSpeed;
    uint32_t noiseSeed;
    std::array<float, 3> sunDirection, moonDirection;
    uint32_t sampleCount;
    bool operator==(const CloudFarShadowKey&) const = default;
};

struct CloudFarShadowSnapshot {
    CloudFarShadowKey key;
    CloudViewFloat4 observerPlanetBottom, observerWorldTop, advection, detailSampling;
    double elapsedSeconds;

    bool sameWindPhase(const CloudFarShadowSnapshot& other) const
    {
        return advection[0] == other.advection[0] && advection[2] == other.advection[2] &&
            detailSampling[2] == other.detailSampling[2] && detailSampling[3] == other.detailSampling[3];
    }
};

struct CloudFarShadowGrid {
    std::unique_ptr<Texture> texture;
    std::unique_ptr<TextureView> view;
    std::shared_ptr<SubmissionTransaction> build;
    CloudFarShadowSnapshot snapshot{};
    uint32_t nextPhase = 0;
    uint64_t lastWriteFrame = 0;
};

struct CloudFarShadowWrite {
    CloudFarShadowGrid* grid;
    CloudFarShadowSnapshot snapshot;
    uint32_t nextPhase;
};

struct CloudViewStages {
    std::vector<RenderGraphStage> stages;
    std::vector<RenderGraphBufferImport> bufferImports;
    std::vector<RenderGraphTextureImport> imports;
    std::deque<std::vector<StageUse>> dynamicStageUses;
    std::optional<CloudFarShadowWrite> farShadowWrite;
    std::optional<CloudFroxelWrite> froxelWrite;
};

class VolumetricCloudViewPass final : public ComputePass {
public:
    QueueType queueType() const override { return QueueType::Graphics; }
    // The self-submitting graph orders private cloud history through the previous
    // graph's GPU completion. Caller-owned recording does not guarantee that ordering.
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        auto setting = runtimeBoolSetting("temporalReconstruction", "Temporal cloud reconstruction", true, true);
        setting.rebuildGraph = true;
        auto farResolution = runtimeBoolSetting("highResolutionFarClouds", "High-resolution distant clouds", false, true);
        farResolution.rebuildGraph = true;
        auto shadowCacheMode = runtimeEnumSetting("farShadowCacheMode", "Distant cloud self-shadow cache",
            kDefaultFarShadowCacheMode,
            {{"Auto (Neural only)", "Auto"}, {"Off", "Off"}, {"On", "On"}}, true, false);
        auto splitIntegration = runtimeBoolSetting("splitNearFarIntegration", "Split near and far cloud integration", false, true);
        splitIntegration.rebuildGraph = true;
        auto shadingMode = runtimeEnumSetting("shadingMode", "Cloud shading model", kDefaultShadingMode,
            {{"Follow world weather", "FollowWorld"}, {"Analytical (3-octave)", "Analytical"}, {"Neural (EVNCS)", "Neural"}},
            true, true);
        auto neuralEvalMode = runtimeEnumSetting("neuralEvaluationMode", "Neural cloud evaluation mode",
            kDefaultNeuralEvalMode,
            {{"Per-sample (Reference)", "PerSample"}, {"Froxel volume (160x90x64)", "Froxel"}},
            true, true);
        auto neuralProfile = runtimeEnumSetting("neuralProfile", "Neural shading profile", kDefaultNeuralProfile,
            {{"Performance (2x16)", "Performance"}, {"Balanced (2x32)", "Balanced"}, {"Quality (4x64)", "Quality"}},
            true, false);
        auto neuralBackend = runtimeEnumSetting("neuralBackend", "Neural shading backend", kDefaultNeuralBackend,
            {{"Auto", "Auto"}, {"Cooperative Vector (FP16)", "CoopVec"}, {"Portable (FP16)", "Portable"}}, true, false);
        return {std::move(setting),
            std::move(farResolution),
            std::move(shadowCacheMode),
            std::move(splitIntegration),
            std::move(shadingMode),
            std::move(neuralEvalMode),
            std::move(neuralProfile),
            std::move(neuralBackend),
            runtimeFloatSetting("neuralMultiScatterScale", "Neural multi-scattering scale",
                kDefaultNeuralScale, kMinNeuralScale, kMaxNeuralScale, true),
            runtimeFloatSetting("neuralAmbientScale", "Neural sky ambient scale",
                kDefaultNeuralScale, kMinNeuralScale, kMaxNeuralScale, true),
            runtimeFloatSetting("neuralGroundBounceScale", "Neural ground bounce scale",
                kDefaultNeuralScale, kMinNeuralScale, kMaxNeuralScale, true),
            runtimeBoolSetting("farShadowAmortizedUpdates", "Spread wind-driven cloud shadow updates", false, true),
            runtimeEnumSetting("voxelTraceMode", "Voxel cloud tracing", kDefaultVoxelTraceMode,
                {{"Fixed step", "Fixed"}, {"Skip empty space", "SkipEmpty"}, {"Adaptive step", "Adaptive"}}),
            runtimeBoolSetting("staticAccumulation", "Static sky cloud accumulation", false, true),
            runtimeBoolSetting("skySpatialFilter", "Sky cloud reconstruction filter", false, true),
            runtimeIntSetting("viewRaySampleMaxCount", "Maximum view ray samples", kDefaultViewRaySamples, 2, kMaxViewRaySamples, true),
            runtimeFloatSetting("distanceToSampleMaxCountKm", "Distance to maximum sample count (km)",
                kDefaultDistanceToSampleMaxCountKm, 0.0f, 350.0f, true),
            runtimeIntSetting("shadowViewRaySampleMaxCount", "Cloud self-shadow ray samples",
                kDefaultShadowViewRaySamples, 2, kMaxShadowViewRaySamples, true)};
    }

    RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = RenderGraphSceneSource::Input, .inputs = {"depth", "rasterInfo"}, .recompileOnTransform = false, .materialParameters = MaterialParameterUpdate::Refresh};
    }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        const Format hdrFormat = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
        r.addTextureInput("sceneColor", "Scene-linear HDR with the clear camera sky and aerial perspective")
            .sampledRead().format = hdrFormat;
        r.addTextureInput("depth", "Opaque reversed-Z raster depth").sampledRead().format = Format::D32Sfloat;
        auto& info = r.addBufferInput("rasterInfo", "Camera and jitter that produced the opaque depth")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
        info.memoryLocation = MemoryLocation::HostUpload;
        constexpr uint32_t side = AtmosphereResourcesGPU::kAerialSize;
        r.addBufferInput("cameraAerial", "Gas aerial radiance and transmittance for this raster view")
            .buffer(side * side * side * 2 * 16, 16).storageRead().setOptional().sharedProducerInput = "rasterInfo";
        r.addBufferInput("worldShadowFaces", "Directional VSM pages for cloud and atmosphere lighting")
            .buffer(0, sizeof(VirtualShadowMapWorldFace)).bufferLayout("VirtualShadowMapWorldFace")
            .storageRead().setOptional().sharedProducerInput = "rasterInfo";

        const auto output = [&](const char* name, const char* description, Format format) -> RenderGraphField& {
            auto& field = r.addTextureOutput(name, description).storageWrite().transient(RenderGraphInitialization::FullOverwrite);
            field.format = format;
            return field;
        };
        output("scattering", "Premultiplied cloud radiance with aerial perspective, alpha is cloud coverage",
            hdrFormat).colorEncoding = DisplayColorEncoding::SceneLinear;
        output("transmittance", "Cloud transmittance along the visible segment", Format::R32Sfloat);
        output("cloudDepth", "Representative cloud distance along the camera ray in metres, zero on a miss",
            Format::R32Sfloat);
        output("color", "Scene-linear HDR after cloud compositing", hdrFormat).colorEncoding = DisplayColorEncoding::SceneLinear;
        if (temporalEnabled()) {
            for (const auto& channel : kCloudChannels) {
                auto& field = output(channel.trace, "Interleaved cloud ray samples", channel.format);
                field.matchOutputExtent = false;
                field.extentSourceInput = "depth";
                field.extentDivisor = highResolutionFarClouds() ? 2 : 4;
                field.stageAccess(Access::TextureSampleRead).stageAccess(Access::TextureTransferWrite);
            }
        }
        if (explicitNeuralShading()) {
            auto& envLut = output(kNeuralEnvLut,
                "Altitude-resolved Sun/Moon illuminance and directional sky/ground radiance for neural cloud shading",
                Format::RGBA32Sfloat);
            envLut.matchOutputExtent = false;
            envLut.width = kCloudNeuralEnvLutWidth;
            envLut.height = 1;
            envLut.stageAccess(Access::TextureSampleRead).stageAccess(Access::TextureTransferWrite);
        }
        return r;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        const auto* sceneColor = context.input("sceneColor");
        const float preExposure = (preExposedHdrEnabled() && sceneColor != nullptr)
            ? sceneColor->hdrPreExposure : 1.0f;
        if (auto* color = context.output("color")) { color->hdrPreExposure = preExposure; }
        if (auto* scattering = context.output("scattering")) { scattering->hdrPreExposure = preExposure; }
    }

    Result<> declareResourceRequests(const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder, std::string& log) override
    {
        const auto world = resolveWorldEnvironment(context.runtimeScene(), context.world());
        const auto& weather = world.weather;
        if (world.source != environment::EnvironmentSource::PhysicalAtmosphere || !weather.cloudEnabled ||
            weather.cloudCoverage == 0.0f || weather.cloudDensity == 0.0f || weather.cloudExtinctionPerKm == 0.0f) {
            return {};
        }
        auto observer = context.inputObserver("rasterInfo");
        if (!observer) {
            const auto* view = context.viewConstants();
            if (!view) {
                log = "VolumetricCloudViewPass requires a published raster observer or RenderView for cloud lighting";
                return makeError(Error::InvalidArgument);
            }
            observer = std::array<double, 3>{view->current.eye[0], view->current.eye[1], view->current.eye[2]};
        }
        auto result = context.subsystem<EnvironmentLightingSubsystem>()->declareEnvironmentRequest(context, builder,
            {.environment = world, .observerWorldMetres = *observer, .viewId = context.viewKey(),
                .needCelestial = false, .needAerialBuffer = false}, log);
        return result ? Result<>{} : makeError(result.error());
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        const auto property = properties().find("temporalReconstruction");
        if (property != properties().end() && !property->is_boolean()) {
            log = "VolumetricCloudViewPass temporalReconstruction must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto accumulation = properties().find("staticAccumulation");
        if (accumulation != properties().end() && !accumulation->is_boolean()) {
            log = "VolumetricCloudViewPass staticAccumulation must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto farResolution = properties().find("highResolutionFarClouds");
        if (farResolution != properties().end() && !farResolution->is_boolean()) {
            log = "VolumetricCloudViewPass highResolutionFarClouds must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto splitIntegration = properties().find("splitNearFarIntegration");
        if (splitIntegration != properties().end() && !splitIntegration->is_boolean()) {
            log = "VolumetricCloudViewPass splitNearFarIntegration must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto skyFilter = properties().find("skySpatialFilter");
        if (skyFilter != properties().end() && !skyFilter->is_boolean()) {
            log = "VolumetricCloudViewPass skySpatialFilter must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto shadowCache = properties().find("farShadowVoxelCache");
        if (shadowCache != properties().end() && !shadowCache->is_boolean()) {
            log = "VolumetricCloudViewPass farShadowVoxelCache must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto amortizedUpdates = properties().find("farShadowAmortizedUpdates");
        if (amortizedUpdates != properties().end() && !amortizedUpdates->is_boolean()) {
            log = "VolumetricCloudViewPass farShadowAmortizedUpdates must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto preExposedHdr = properties().find("preExposedHdr");
        if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
            log = "VolumetricCloudViewPass preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto voxelTraceMode = properties().find("voxelTraceMode");
        if (voxelTraceMode != properties().end() && *voxelTraceMode != "Fixed" &&
            *voxelTraceMode != "SkipEmpty" && *voxelTraceMode != "Adaptive") {
            log = "VolumetricCloudViewPass voxelTraceMode must be Fixed, SkipEmpty, or Adaptive";
            return makeError(Error::InvalidArgument);
        }
        if (!validateNeuralSettings(log)) { return makeError(Error::InvalidArgument); }
        const auto distance = properties().find("distanceToSampleMaxCountKm");
        if (distance != properties().end() && (!distance->is_number() || !std::isfinite(distance->get<float>()) ||
            distance->get<float>() < 0.0f)) {
            log = "VolumetricCloudViewPass distanceToSampleMaxCountKm must be a finite non-negative distance";
            return makeError(Error::InvalidArgument);
        }
        CloudParams sampling{};
        if (!readSampleCounts(sampling, log)) { return makeError(Error::InvalidArgument); }

        device_ = context.device;
        cloudKernels_.clear();
        froxelShadeKernels_.clear();
        froxelRangeOccKernel_ = {};
        froxelCompactKernel_ = {};
        froxelTemporalKernel_ = {};
        releaseFroxelResources();
        neuralProfileCache_ = {};
        farShadowKernel_ = {};
        neuralEnvLutKernel_ = {};

        const auto compileComposite = [&](const char* entry, ComputeKernel& kernel) {
            return ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = "Features/Environment/VolumetricCloudComposite", .entryPointName = entry,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<VolumetricCloudViewParams>(kVolumetricCloudViewABI), .debugName = entry},
                kernel, log);
        };
        auto result = compileComposite("clearCloudViewMain", clearKernel_);
        if (!result) { return result; }
        if (temporalEnabled()) {
            if (!(result = compileComposite("cloudReconstructMain", reconstruct_))) { return result; }
            if (!(result = compileComposite("cloudComposeMain", compose_))) { return result; }
        }

        if (explicitNeuralShading()) {
            if (!(result = ensureNeuralEnvLutKernel(log))) { return result; }
            auto registry = ResourceRegistry::forDevice(*device_);
            if (!registry) { return makeError(registry.error()); }
            const CloudNeuralProfile profile = effectiveNeuralProfile(nullptr);
            auto neural = acquireNeuralResources(**registry, profile, log);
            if (!neural) { return makeError(neural.error()); }
            const bool useCoopVec = resolveNeuralCoopVec(**neural);
            const bool froxelMode = froxelEvaluationEnabled();
            if (froxelMode) {
                if (!(result = ensureFroxelKernels(log))) { return result; }
                if (auto k = acquireFroxelShadeKernel({
                        .coopVec = useCoopVec,
                        .hiddenDim = (*neural)->spec.hiddenDim,
                        .hiddenLayers = (*neural)->spec.hiddenLayerCount,
                    }, log); !k) {
                    return makeError(k.error());
                }
            }
            const VolumetricCloudShaderOptions baseOptions{
                .entry = temporalEnabled() ? VolumetricCloudShaderEntry::TemporalTrace : VolumetricCloudShaderEntry::FullResolution,
                .neural = true,
                .coopVec = useCoopVec,
                .hiddenDim = (*neural)->spec.hiddenDim,
                .hiddenLayers = (*neural)->spec.hiddenLayerCount,
                .shellOnly = true,
                .froxel = froxelMode,
            };
            if (auto kernel = acquireCloudKernel(baseOptions, log); !kernel) { return makeError(kernel.error()); }
            if (temporalEnabled() && splitNearFarEnabled()) {
                auto splitTrace = baseOptions;
                splitTrace.entry = VolumetricCloudShaderEntry::SplitTrace;
                if (auto k = acquireCloudKernel(splitTrace, log); !k) { return makeError(k.error()); }
                auto splitCompose = baseOptions;
                splitCompose.entry = VolumetricCloudShaderEntry::SplitCompose;
                splitCompose.froxel = false;
                if (auto k = acquireCloudKernel(splitCompose, log); !k) { return makeError(k.error()); }
            }
        } else {
            const VolumetricCloudShaderOptions analyticalOptions{
                .entry = temporalEnabled() ? VolumetricCloudShaderEntry::TemporalTrace : VolumetricCloudShaderEntry::FullResolution,
                .neural = false,
                .shellOnly = false,
            };
            if (auto kernel = acquireCloudKernel(analyticalOptions, log); !kernel) { return makeError(kernel.error()); }
            if (temporalEnabled() && splitNearFarEnabled()) {
                if (auto k = acquireCloudKernel({.entry = VolumetricCloudShaderEntry::SplitTrace, .neural = false}, log); !k) {
                    return makeError(k.error());
                }
                if (auto k = acquireCloudKernel({.entry = VolumetricCloudShaderEntry::SplitCompose, .neural = false}, log); !k) {
                    return makeError(k.error());
                }
            }
        }

        if (farShadowCacheEnabled(explicitNeuralShading())) {
            if (!(result = ensureFarShadowKernel(log))) { return result; }
        }
        farShadowGrid_ = {};
        farShadowBackGrid_ = {};
        farShadowElapsedSeconds_ = 0.0;
        auto noise = loadLumenBlueNoise(*device_, *context.graphicsQueue, LumenBlueNoise::Scalar, log);
        if (!noise) { return makeError(noise.error()); }
        blueNoise_ = std::move(*noise);
        lastContent_.reset();
        return history_.initialize(*device_);
    }

    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (!validateNeuralSettings(log)) { return makeError(Error::InvalidArgument); }
        if (!farShadowCacheEnabled(true)) {
            farShadowGrid_ = {};
            farShadowBackGrid_ = {};
            farShadowElapsedSeconds_ = 0.0;
        }
        if (!froxelEvaluationEnabled() || explicitAnalyticalShading()) {
            releaseFroxelResources();
        }
        const bool missingComposite = temporalEnabled() && (!reconstruct_.valid() || !compose_.valid());
        const bool missingEnvLut = explicitNeuralShading() && !neuralEnvLutKernel_.valid();
        if (clearKernel_.valid() && (missingComposite || missingEnvLut)) {
            return compile(context, log);
        }
        if (explicitNeuralShading() && device_ != nullptr) {
            auto registry = ResourceRegistry::forDevice(*device_);
            if (!registry) { return makeError(registry.error()); }
            const CloudNeuralProfile profile = effectiveNeuralProfile(nullptr);
            auto neural = acquireNeuralResources(**registry, profile, log);
            if (!neural) { return makeError(neural.error()); }
            const bool useCoopVec = resolveNeuralCoopVec(**neural);
            const bool froxelMode = froxelEvaluationEnabled();
            if (froxelMode) {
                if (auto r = ensureFroxelKernels(log); !r) { return r; }
                if (auto k = acquireFroxelShadeKernel({
                        .coopVec = useCoopVec,
                        .hiddenDim = (*neural)->spec.hiddenDim,
                        .hiddenLayers = (*neural)->spec.hiddenLayerCount,
                    }, log); !k) {
                    return makeError(k.error());
                }
            }
            const VolumetricCloudShaderOptions opts{
                .entry = temporalEnabled() ? VolumetricCloudShaderEntry::TemporalTrace : VolumetricCloudShaderEntry::FullResolution,
                .neural = true,
                .coopVec = useCoopVec,
                .hiddenDim = (*neural)->spec.hiddenDim,
                .hiddenLayers = (*neural)->spec.hiddenLayerCount,
                .shellOnly = true,
                .froxel = froxelMode,
            };
            if (auto k = acquireCloudKernel(opts, log); !k) { return makeError(k.error()); }
        }
        if (farShadowCacheEnabled(explicitNeuralShading()) && device_ != nullptr) {
            if (auto r = ensureFarShadowKernel(log); !r) { return r; }
        }
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        const auto metadata = context.inputBuffer("rasterInfo");
        if (metadata.desc().size != sizeof(VisibilityBufferFrameInfo) || metadata.desc().memoryLocation != MemoryLocation::HostUpload) {
            spdlog::error("VolumetricCloudViewPass requires visibility raster metadata in a host upload buffer");
            return makeError(Error::InvalidArgument);
        }
        VisibilityBufferFrameInfo raster;
        const auto* mapped = metadata.buffer()->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(&raster, mapped, sizeof(raster));
        metadata.buffer()->unmap();
        if (raster.width != context.width() || raster.height != context.height() ||
            raster.frameIndex != context.frameIndex() || raster.sceneIdentity != context.runtimeScene()->resourceIdentity()) {
            spdlog::error("VolumetricCloudViewPass requires depth and camera metadata from the current raster scene and frame");
            return makeError(Error::InvalidArgument);
        }

        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        auto& commands = context.commandBuffer();
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
        VolumetricCloudViewParams p{};
        static_assert(offsetof(VisibilityBufferFrameInfo, width) == sizeof(ViewCameraConstants));
        std::memcpy(&p.camera, raster.eye, sizeof(p.camera));
        p.jitter[0] = raster.jitter[0];
        p.jitter[1] = raster.jitter[1];
        p.sceneColor = writer.sampledImageHandle(context.inputTexture("sceneColor").view());
        p.color = writer.storageImageHandle(context.outputTexture("color").view());
        p.scattering = writer.storageImageHandle(context.outputTexture("scattering").view());
        p.transmittance = writer.storageImageHandle(context.outputTexture("transmittance").view());
        p.cloudDepth = writer.storageImageHandle(context.outputTexture("cloudDepth").view());
        const bool preExposed = preExposedHdrEnabled();
        const auto* sceneColorResource = context.input("sceneColor");
        p.preExposedHdr = preExposed ? 1u : 0u;
        p.hdrPreExposure = (preExposed && sceneColorResource != nullptr &&
            std::isfinite(sceneColorResource->hdrPreExposure) && sceneColorResource->hdrPreExposure > 0.0f)
            ? sceneColorResource->hdrPreExposure : 1.0f;

        CloudViewStages work;
        const auto* set = context.resources<EnvironmentResourceSet>();
        const bool voxelCloud = set && set->atmosphereParameters->voxelCloudMinKm[3] != 0.0f;
        std::optional<environment::EnvironmentSnapshot> worldEnv;
        if (set) {
            worldEnv = resolveWorldEnvironment(context.runtimeScene(), context.world());
        }
        const bool neural = set != nullptr && effectiveNeuralShading(worldEnv ? &*worldEnv : nullptr);
        const CloudNeuralProfile activeProfile = effectiveNeuralProfile(worldEnv ? &*worldEnv : nullptr);
        bool useCoopVec = false;
        bool usesLocalEnvLut = false;
        std::shared_ptr<const CloudNeuralResources> activeNeuralResources;
        float multiScatterScale = kDefaultNeuralScale;
        float ambientScale = kDefaultNeuralScale;
        float groundBounceScale = kDefaultNeuralScale;

        if (neural) {
            std::string neuralLog;
            if (!validateNeuralSettings(neuralLog) ||
                !readNeuralScale("neuralMultiScatterScale", multiScatterScale, neuralLog) ||
                !readNeuralScale("neuralAmbientScale", ambientScale, neuralLog) ||
                !readNeuralScale("neuralGroundBounceScale", groundBounceScale, neuralLog)) {
                spdlog::error("{}", neuralLog);
                return makeError(Error::InvalidArgument);
            }
            auto acquired = acquireNeuralResources(**registry, activeProfile, neuralLog);
            if (!acquired) {
                spdlog::error("{}", neuralLog);
                return makeError(acquired.error());
            }
            activeNeuralResources = std::move(*acquired);
            useCoopVec = resolveNeuralCoopVec(*activeNeuralResources);
        }
        if (voxelCloud) {
            const auto mode = properties().value("voxelTraceMode", std::string(kDefaultVoxelTraceMode));
            if (mode == "SkipEmpty") { p.voxelTraceMode = kVoxelCloudTraceSkipEmpty; }
            else if (mode == "Adaptive") { p.voxelTraceMode = kVoxelCloudTraceAdaptive; }
        }
        if (set) {
            std::string log;
            if (!readSampleCounts(p, log)) {
                spdlog::error("{}", log);
                return makeError(Error::InvalidArgument);
            }
            // UE 5.7.4 VolumetricCloudRendering.cpp clamps the denominator to one centimetre.
            const float distanceKm = properties().value("distanceToSampleMaxCountKm", kDefaultDistanceToSampleMaxCountKm);
            p.invDistanceToSampleCountMax = 1.0f / std::max(0.01f, 1000.0f * distanceKm);
            p.depth = writer.sampledImageHandle(context.inputTexture("depth").view());
            const auto& lighting = set->lighting;
            p.atmosphereParameters = writer.buffer(lighting.atmosphereParametersBuffer);
            if (!voxelCloud && farShadowCacheEnabled(neural) && p.shadowViewRaySampleMaxCount > 2u) {
                if (auto r = ensureFarShadowKernel(log); !r) {
                    spdlog::error("{}", log);
                    return r;
                }
                if (auto r = prepareFarShadow(context, *set->atmosphereParameters, raster, p, writer, work); !r) { return r; }
            }
            p.transmittanceLut = writer.sampledImageHandle(lighting.transmittanceView);
            p.multiScatteringLut = writer.sampledImageHandle(lighting.multiScatteringView);
            p.skyVisible = lighting.settings.visible;
            p.blueNoise = writer.sampledImageHandle(blueNoise_.get());
            if (auto aerial = context.inputBuffer("cameraAerial"); aerial.valid()) {
                p.aerialPerspective = writer.buffer(aerial.buffer());
            }
            if (auto faces = context.inputBuffer("worldShadowFaces"); faces.valid()) {
                for (uint32_t slot = 0; slot < worldEnv->celestial.size(); ++slot) {
                    if (worldEnv->celestial[slot].enabled && worldEnv->celestial[slot].castShadowsOnAtmosphere) {
                        p.shadowMask |= 1u << slot;
                    }
                }
                p.worldShadowFaces = writer.buffer(faces.buffer());
            }
            if (neural) {
                const auto& weights = useCoopVec ? activeNeuralResources->coopVec : activeNeuralResources->portable;
                const auto& meta = activeNeuralResources->metadata;
                p.shadingMode = kCloudShadingNeural;
                p.neuralWeightBuffer = writer.buffer(weights.buffer.get());
                p.neuralEvalFlags = neuralEvalFlagsForProfile(activeProfile);
                p.neuralWeightOffsets0 = weights.weightOffsets0;
                p.neuralWeightOffsets1 = weights.weightOffsets1;
                p.neuralBiasOffsets0 = weights.biasOffsets0;
                p.neuralBiasOffsets1 = weights.biasOffsets1;
                p.neuralPhaseWeightsAlbedo = {
                    meta.phaseWeights[0], meta.phaseWeights[1], meta.phaseWeights[2],
                    meta.singleScatteringAlbedo,
                };
                p.neuralPhaseGAndCap = {
                    meta.phaseG[0], meta.phaseG[1], meta.phaseG[2],
                    meta.whiteFurnaceCap,
                };
                p.neuralShadingScales = {
                    multiScatterScale, ambientScale, groundBounceScale,
                    meta.expShift,
                };

                if (lighting.cloudNeuralEnvLutView != nullptr) {
                    // Reuse EnvironmentLightingSubsystem's shared 9x1 LUT directly without per-frame dispatch.
                    p.neuralEnvLutTexture = writer.sampledImageHandle(lighting.cloudNeuralEnvLutView);
                    usesLocalEnvLut = false;
                } else {
                    if (!explicitNeuralShading()) {
                        spdlog::error("VolumetricCloudViewPass FollowWorld neural shading requires EnvironmentLightingSnapshot::cloudNeuralEnvLutView");
                        return makeError(Error::InvalidArgument);
                    }
                    if (auto r = ensureNeuralEnvLutKernel(log); !r) {
                        spdlog::error("{}", log);
                        return r;
                    }
                    const auto envLut = context.outputTexture(kNeuralEnvLut);
                    p.neuralEnvLutTexture = writer.sampledImageHandle(envLut.view());
                    usesLocalEnvLut = true;

                    CloudNeuralEnvironmentLutParams envParams{};
                    envParams.atmosphereParameters = p.atmosphereParameters;
                    envParams.transmittanceLut = p.transmittanceLut;
                    envParams.multiScatteringLut = p.multiScatteringLut;
                    envParams.outputLut = writer.storageImageHandle(envLut.view());
                    auto envPacket = writer.encode(envParams, kCloudNeuralEnvironmentLutABI);
                    if (!envPacket) { return makeError(envPacket.error()); }
                    static constexpr StageUse envLutUses[]{{kNeuralEnvLut, Access::TextureStorageWrite}};
                    work.stages.push_back({"Build cloud neural environment LUT", envLutUses,
                        [this, packet = std::move(*envPacket)](CommandBuffer& cmd) {
                            return neuralEnvLutKernel_.dispatch(cmd, packet, 1u, 1u, 1u);
                        }});
                }
            }
        }
        const bool useFroxel = set != nullptr && neural && !voxelCloud &&
            froxelEvaluationEnabled() && (p.camera.upProjection[3] == 0.0f);
        if (!useFroxel && (froxelHistoryInitialized_ || froxelRawTexture_ != nullptr ||
            froxelRawOccTexture_ != nullptr || froxelActiveBuffer_ != nullptr ||
            froxelIndirectArgsBuffer_ != nullptr)) {
            releaseFroxelResources();
        }
        if (useFroxel) {
            if (auto r = prepareFroxel(context, *set->atmosphereParameters, *worldEnv, raster, p, writer, work,
                    useCoopVec, activeProfile, *activeNeuralResources, usesLocalEnvLut); !r) {
                return r;
            }
        }
        if (set && !voxelCloud && temporalEnabled() && p.camera.upProjection[3] == 0.0f) {
            return executeTemporal(context, raster, p, writer, work, useCoopVec, activeProfile,
                activeNeuralResources.get(), usesLocalEnvLut);
        }
        lastContent_.reset();
        auto packet = writer.encode(p, kVolumetricCloudViewABI);
        if (!packet) { return makeError(packet.error()); }
        ComputeKernel* kernelPtr = &clearKernel_;
        if (set) {
            std::string kernelLog;
            const VolumetricCloudShaderOptions fullOptions{
                .entry = VolumetricCloudShaderEntry::FullResolution,
                .neural = neural,
                .coopVec = useCoopVec,
                .hiddenDim = activeNeuralResources ? activeNeuralResources->spec.hiddenDim : 32u,
                .hiddenLayers = activeNeuralResources ? activeNeuralResources->spec.hiddenLayerCount : 2u,
                .shellOnly = !voxelCloud || useFroxel,
                .froxel = useFroxel,
            };
            auto acquiredKernel = acquireCloudKernel(fullOptions, kernelLog);
            if (!acquiredKernel) {
                spdlog::error("{}", kernelLog);
                return makeError(acquiredKernel.error());
            }
            kernelPtr = *acquiredKernel;
        }
        const uint32_t fullGroupsX = (raster.width + 7u) / 8u;
        const uint32_t fullGroupsY = (raster.height + 7u) / 8u;
        const auto trace = [kernelPtr, packetValue = *packet, fullGroupsX, fullGroupsY](CommandBuffer& cmd) {
            return kernelPtr->dispatch(cmd, packetValue, fullGroupsX, fullGroupsY, 1u);
        };
        std::vector<StageUse> fullUses;
        if (set && (usesLocalEnvLut || voxelCloud || useFroxel || p.farShadowCache.index != UINT32_MAX)) {
            fullUses = {{"sceneColor", Access::TextureSampleRead}, {"depth", Access::TextureSampleRead},
                {"color", Access::TextureStorageWrite}, {"scattering", Access::TextureStorageWrite},
                {"transmittance", Access::TextureStorageWrite}, {"cloudDepth", Access::TextureStorageWrite}};
            if (usesLocalEnvLut) { fullUses.push_back({kNeuralEnvLut, Access::TextureSampleRead}); }
            if (useFroxel) {
                fullUses.push_back({kFroxelHistory, Access::TextureSampleRead});
                fullUses.push_back({kFroxelRange, Access::TextureSampleRead});
            } else if (p.farShadowCache.index != UINT32_MAX) {
                fullUses.push_back({kFarShadowVoxels, Access::TextureSampleRead});
            }
            if (context.inputBuffer("cameraAerial").valid()) { fullUses.push_back({"cameraAerial", Access::BufferStorageRead}); }
            if (context.inputBuffer("worldShadowFaces").valid()) { fullUses.push_back({"worldShadowFaces", Access::BufferStorageRead}); }
            work.stages.push_back({"Cloud full-resolution trace", fullUses, trace});
        } else if (auto r = trace(commands); !r) {
            return r;
        }
        std::vector<StageUse> clearUses;
        if (temporalEnabled()) {
            // The diagnostic trace outputs are public even for an empty or orthographic view.
            for (const auto& channel : kCloudChannels) { clearUses.push_back({channel.trace, Access::TextureTransferWrite}); }
        }
        if (!set && explicitNeuralShading()) {
            clearUses.push_back({kNeuralEnvLut, Access::TextureTransferWrite});
        }
        if (!clearUses.empty()) {
            work.stages.push_back({"Clear cloud trace", clearUses, [&](CommandBuffer& cmd) -> Result<> {
                if (temporalEnabled()) {
                    for (const auto& channel : kCloudChannels) {
                        if (auto r = cmd.clearColorTexture(*context.outputTexture(channel.trace).texture(),
                            TextureLayout::TransferDestination, channel.clear); !r) { return r; }
                    }
                }
                if (!set && explicitNeuralShading()) {
                    if (auto r = cmd.clearColorTexture(*context.outputTexture(kNeuralEnvLut).texture(),
                        TextureLayout::TransferDestination, ColorValue{0, 0, 0, 1}); !r) { return r; }
                }
                return {};
            }});
        }
        return work.stages.empty() ? Result<>{} : recordStages(context, work);
    }

private:
    bool readSampleCounts(CloudParams& p, std::string& log) const
    {
        const auto read = [&](const char* key, int32_t defaultValue, int32_t maxValue, uint32_t& count) {
            const auto it = properties().find(key);
            if (it == properties().end()) {
                count = defaultValue;
                return true;
            }
            if (!it->is_number_integer() || *it < 2 || *it > maxValue) {
                log = fmt::format("VolumetricCloudViewPass {} must be an integer in [2, {}]", key, maxValue);
                return false;
            }
            count = it->get<uint32_t>();
            return true;
        };
        return read("viewRaySampleMaxCount", kDefaultViewRaySamples, kMaxViewRaySamples, p.viewRaySampleMaxCount) &&
            read("shadowViewRaySampleMaxCount", kDefaultShadowViewRaySamples, kMaxShadowViewRaySamples, p.shadowViewRaySampleMaxCount);
    }

    bool readNeuralScale(const char* key, float& outValue, std::string& log) const
    {
        const auto it = properties().find(key);
        if (it == properties().end()) {
            outValue = kDefaultNeuralScale;
            return true;
        }
        if (!it->is_number()) {
            log = fmt::format("VolumetricCloudViewPass {} must be a finite number in [{}, {}]",
                key, kMinNeuralScale, kMaxNeuralScale);
            return false;
        }
        const float value = it->get<float>();
        if (!std::isfinite(value) || value < kMinNeuralScale || value > kMaxNeuralScale) {
            log = fmt::format("VolumetricCloudViewPass {} must be a finite number in [{}, {}]",
                key, kMinNeuralScale, kMaxNeuralScale);
            return false;
        }
        outValue = value;
        return true;
    }

    bool temporalEnabled() const
    {
        const auto value = properties().find("temporalReconstruction");
        return value == properties().end() || *value == true;
    }

    bool highResolutionFarClouds() const
    {
        const auto it = properties().find("highResolutionFarClouds");
        return it != properties().end() && *it == true;
    }

    bool splitNearFarEnabled() const
    {
        const auto it = properties().find("splitNearFarIntegration");
        return it != properties().end() && *it == true;
    }

    bool farShadowCacheEnabled(bool effectiveNeural) const
    {
        if (const auto mode = properties().find("farShadowCacheMode"); mode != properties().end()) {
            if (*mode == "On") { return true; }
            if (*mode == "Off") { return false; }
            return effectiveNeural; // "Auto"
        }
        if (const auto legacy = properties().find("farShadowVoxelCache"); legacy != properties().end()) {
            return legacy->get<bool>();
        }
        return effectiveNeural; // Default "Auto"
    }

    bool preExposedHdrEnabled() const
    {
        const auto it = properties().find("preExposedHdr");
        return it != properties().end() && *it == true;
    }

    bool validateNeuralSettings(std::string& log) const
    {
        const auto shading = properties().find("shadingMode");
        if (shading != properties().end() &&
            *shading != "FollowWorld" && *shading != "Analytical" && *shading != "Neural") {
            log = "VolumetricCloudViewPass shadingMode must be FollowWorld, Analytical, or Neural";
            return false;
        }
        const auto evalMode = properties().find("neuralEvaluationMode");
        if (evalMode != properties().end() && *evalMode != "PerSample" && *evalMode != "Froxel") {
            log = "VolumetricCloudViewPass neuralEvaluationMode must be PerSample or Froxel";
            return false;
        }
        const auto profile = properties().find("neuralProfile");
        if (profile != properties().end() &&
            *profile != "Performance" && *profile != "Balanced" && *profile != "Quality") {
            log = "VolumetricCloudViewPass neuralProfile must be Performance, Balanced, or Quality";
            return false;
        }
        const auto backend = properties().find("neuralBackend");
        if (backend != properties().end() && *backend != "Auto" && *backend != "CoopVec" && *backend != "Portable") {
            log = "VolumetricCloudViewPass neuralBackend must be Auto, CoopVec, or Portable";
            return false;
        }
        const auto cacheMode = properties().find("farShadowCacheMode");
        if (cacheMode != properties().end() &&
            *cacheMode != "Auto" && *cacheMode != "Off" && *cacheMode != "On") {
            log = "VolumetricCloudViewPass farShadowCacheMode must be Auto, Off, or On";
            return false;
        }
        float scale = 0.0f;
        return readNeuralScale("neuralMultiScatterScale", scale, log) &&
            readNeuralScale("neuralAmbientScale", scale, log) &&
            readNeuralScale("neuralGroundBounceScale", scale, log);
    }

    bool explicitNeuralShading() const
    {
        const auto it = properties().find("shadingMode");
        return it != properties().end() && *it == "Neural";
    }

    bool explicitAnalyticalShading() const
    {
        const auto it = properties().find("shadingMode");
        return it != properties().end() && *it == "Analytical";
    }

    bool froxelEvaluationEnabled() const
    {
        const auto it = properties().find("neuralEvaluationMode");
        return it != properties().end() && *it == "Froxel";
    }

    bool effectiveNeuralShading(const environment::EnvironmentSnapshot* env) const
    {
        if (explicitNeuralShading()) { return true; }
        if (explicitAnalyticalShading()) { return false; }
        return env != nullptr && env->weather.cloudShadingModel == environment::CloudShadingModel::Neural;
    }

    CloudNeuralProfile effectiveNeuralProfile(const environment::EnvironmentSnapshot* env) const
    {
        if (const auto it = properties().find("neuralProfile"); it != properties().end()) {
            if (*it == "Performance") { return CloudNeuralProfile::Performance; }
            if (*it == "Quality") { return CloudNeuralProfile::Quality; }
            return CloudNeuralProfile::Balanced;
        }
        if (!explicitNeuralShading() && env != nullptr) {
            return cloudNeuralProfileFromIndex(env->weather.cloudNeuralProfile);
        }
        return CloudNeuralProfile::Balanced;
    }

    uint32_t requestedNeuralBackend() const
    {
        const auto it = properties().find("neuralBackend");
        if (it == properties().end() || *it == "Auto") { return 0u; }
        if (*it == "CoopVec") { return 1u; }
        return 2u;
    }

    bool resolveNeuralCoopVec(const CloudNeuralResources& resources)
    {
        const uint32_t requestedBackend = requestedNeuralBackend();
        const bool coopAvailable = device_ != nullptr &&
            device_->capabilities().cooperativeVector && resources.coopVec.valid();
        if (requestedBackend == 0u) {
            return coopAvailable;
        }
        if (requestedBackend == 1u) {
            if (coopAvailable) { return true; }
            if (!warnedCoopVecFallback_) {
                spdlog::warn("VolumetricCloudViewPass neuralBackend=CoopVec requested without cooperative vector support; falling back to Portable FP16");
                warnedCoopVecFallback_ = true;
            }
            return false;
        }
        return false;
    }

    Result<std::shared_ptr<const CloudNeuralResources>> acquireNeuralResources(
        ResourceRegistry& registry, CloudNeuralProfile profile, std::string& log)
    {
        const size_t slot = static_cast<size_t>(profile);
        if (slot < neuralProfileCache_.size() && neuralProfileCache_[slot] != nullptr) {
            return neuralProfileCache_[slot];
        }
        auto loaded = cloudNeuralResources(*device_, registry, profile, log);
        if (!loaded) { return makeError(loaded.error()); }
        if (slot < neuralProfileCache_.size()) {
            neuralProfileCache_[slot] = *loaded;
        }
        return loaded;
    }

    Result<ComputeKernel*> acquireCloudKernel(const VolumetricCloudShaderOptions& rawOptions, std::string& log)
    {
        VolumetricCloudShaderOptions canonical = rawOptions;
        if (canonical.entry != VolumetricCloudShaderEntry::FullResolution || canonical.froxel) {
            canonical.shellOnly = true;
        }
        if (!canonical.neural || canonical.froxel) {
            canonical.coopVec = false;
            canonical.hiddenDim = 0u;
            canonical.hiddenLayers = 0u;
        }
        const CloudKernelKey key{
            canonical.entry, canonical.neural, canonical.coopVec,
            canonical.hiddenDim, canonical.hiddenLayers, canonical.shellOnly, canonical.froxel};
        if (const auto it = cloudKernels_.find(key); it != cloudKernels_.end() && it->second.valid()) {
            return &it->second;
        }
        const ShaderRequest request = makeVolumetricCloudShaderRequest(canonical);
        const ShaderRequestView view(request);
        ComputeKernel compiled;
        auto result = ShaderRegistry::instance().getComputeKernel(*device_, view.desc(),
            {.parameters = parameterAbi<VolumetricCloudViewParams>(kVolumetricCloudViewABI),
                .debugName = request.entry.c_str()},
            compiled, log);
        if (!result) { return makeError(result.error()); }
        auto [inserted, _] = cloudKernels_.insert_or_assign(key, std::move(compiled));
        return &inserted->second;
    }

    Result<> ensureFroxelKernels(std::string& log)
    {
        const auto compileEntry = [&](const char* entry, ComputeKernel& kernel) -> Result<> {
            if (kernel.valid()) { return {}; }
            return ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = "Features/Environment/VolumetricCloudFroxel",
                    .entryPointName = entry,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<CloudFroxelParams>(kCloudFroxelABI), .debugName = entry},
                kernel, log);
        };
        if (auto r = compileEntry("cloudFroxelRangeAndOccMain", froxelRangeOccKernel_); !r) { return r; }
        if (auto r = compileEntry("cloudFroxelCompactMain", froxelCompactKernel_); !r) { return r; }
        return compileEntry("cloudFroxelTemporalMain", froxelTemporalKernel_);
    }

    Result<ComputeKernel*> acquireFroxelShadeKernel(
        const VolumetricCloudFroxelShadeShaderOptions& options, std::string& log)
    {
        const CloudFroxelShadeKey key{options.coopVec, options.hiddenDim, options.hiddenLayers};
        if (const auto it = froxelShadeKernels_.find(key); it != froxelShadeKernels_.end() && it->second.valid()) {
            return &it->second;
        }
        const ShaderRequest request = makeVolumetricCloudFroxelShadeShaderRequest(options);
        const ShaderRequestView view(request);
        ComputeKernel compiled;
        auto result = ShaderRegistry::instance().getComputeKernel(*device_, view.desc(),
            {.parameters = parameterAbi<CloudFroxelParams>(kCloudFroxelABI),
                .debugName = request.entry.c_str()},
            compiled, log);
        if (!result) { return makeError(result.error()); }
        auto [inserted, _] = froxelShadeKernels_.insert_or_assign(key, std::move(compiled));
        return &inserted->second;
    }

    void releaseFroxelResources()
    {
        if (froxelHistoryInitialized_) {
            froxelHistory_.reset();
            froxelHistoryInitialized_ = false;
        }
        froxelRawView_.reset();
        froxelRawTexture_.reset();
        froxelRawOccView_.reset();
        froxelRawOccTexture_.reset();
        froxelActiveBuffer_.reset();
        froxelIndirectArgsBuffer_.reset();
        froxelLastContent_.reset();
        froxelPreviousCamera_ = {};
        froxelPreviousRadianceScale_ = 1.0f;
        froxelPreviousElapsedSeconds_ = 0.0;
        froxelFrameId_ = 0u;
    }

    Result<> ensureFarShadowKernel(std::string& log)
    {
        if (farShadowKernel_.valid()) { return {}; }
        return ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = "Features/Environment/VolumetricCloudView", .entryPointName = "cloudFarShadowCacheMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<VolumetricCloudFarShadowParams>(kVolumetricCloudFarShadowABI),
                .debugName = "cloudFarShadowCacheMain"}, farShadowKernel_, log);
    }

    Result<> ensureNeuralEnvLutKernel(std::string& log)
    {
        if (neuralEnvLutKernel_.valid()) { return {}; }
        return ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = "Features/Environment/CloudNeuralEnvironmentLut",
                .entryPointName = "cloudNeuralEnvironmentLutMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<CloudNeuralEnvironmentLutParams>(kCloudNeuralEnvironmentLutABI),
                .debugName = "cloudNeuralEnvironmentLutMain"}, neuralEnvLutKernel_, log);
    }

    Result<> executeTemporal(RenderGraphExecutionContext& context, const VisibilityBufferFrameInfo& raster,
        CloudParams& p, ParameterWriter& writer, CloudViewStages& work, bool useCoopVec,
        CloudNeuralProfile activeProfile, const CloudNeuralResources* activeNeuralResources, bool usesLocalEnvLut);
    Result<> prepareFroxel(RenderGraphExecutionContext& context, const GPUAtmosphereParameters& atmosphere,
        const environment::EnvironmentSnapshot& environment, const VisibilityBufferFrameInfo& raster,
        CloudParams& p, ParameterWriter& writer, CloudViewStages& work, bool useCoopVec,
        CloudNeuralProfile activeProfile, const CloudNeuralResources& activeNeuralResources, bool usesLocalEnvLut);
    Result<> prepareFarShadow(RenderGraphExecutionContext& context, const GPUAtmosphereParameters& atmosphere,
        const VisibilityBufferFrameInfo& raster, CloudParams& p, ParameterWriter& writer, CloudViewStages& work);
    Result<> scheduleFarShadow(CloudFarShadowGrid& grid, const CloudFarShadowSnapshot& snapshot,
        uint32_t phase, uint32_t phaseCount, ShaderBuffer atmosphereParameters, ParameterWriter& writer, CloudViewStages& work);
    Result<> recordStages(RenderGraphExecutionContext& context, const CloudViewStages& work);

    Device* device_ = nullptr;
    std::unordered_map<CloudKernelKey, ComputeKernel, CloudKernelKeyHash> cloudKernels_;
    std::unordered_map<CloudFroxelShadeKey, ComputeKernel, CloudFroxelShadeKeyHash> froxelShadeKernels_;
    ComputeKernel clearKernel_, reconstruct_, compose_;
    ComputeKernel froxelRangeOccKernel_, froxelCompactKernel_, froxelTemporalKernel_;
    ComputeKernel farShadowKernel_;
    ComputeKernel neuralEnvLutKernel_;
    std::array<std::shared_ptr<const CloudNeuralResources>, 3> neuralProfileCache_{};
    bool warnedCoopVecFallback_ = false;
    CloudFarShadowGrid farShadowGrid_, farShadowBackGrid_;
    double farShadowElapsedSeconds_ = 0.0;
    std::unique_ptr<TextureView> blueNoise_;
    HistoryResourceManager history_;
    std::optional<CloudHistoryContent> lastContent_;
    ViewCameraConstants previousCamera_{};
    uint64_t previousCelestialRevision_ = 0;
    uint32_t frameId_ = 0;
    uint32_t staticFrameId_ = 0;
    HistoryResourceManager froxelHistory_;
    bool froxelHistoryInitialized_ = false;
    std::unique_ptr<Texture> froxelRawTexture_;
    std::unique_ptr<TextureView> froxelRawView_;
    std::unique_ptr<Texture> froxelRawOccTexture_;
    std::unique_ptr<TextureView> froxelRawOccView_;
    std::unique_ptr<Buffer> froxelActiveBuffer_;
    std::unique_ptr<Buffer> froxelIndirectArgsBuffer_;
    std::optional<CloudFroxelHistoryContent> froxelLastContent_;
    ViewCameraConstants froxelPreviousCamera_{};
    float froxelPreviousRadianceScale_ = 1.0f;
    double froxelPreviousElapsedSeconds_ = 0.0;
    uint32_t froxelFrameId_ = 0u;
};

Result<> VolumetricCloudViewPass::prepareFroxel(RenderGraphExecutionContext& context,
    const GPUAtmosphereParameters& atmosphere, const environment::EnvironmentSnapshot& environment,
    const VisibilityBufferFrameInfo& raster, CloudParams& p, ParameterWriter& writer, CloudViewStages& work,
    bool useCoopVec, CloudNeuralProfile activeProfile, const CloudNeuralResources& activeNeuralResources,
    bool usesLocalEnvLut)
{
    std::string log;
    if (auto r = ensureFroxelKernels(log); !r) {
        spdlog::error("{}", log);
        return r;
    }
    auto shadeKernelResult = acquireFroxelShadeKernel({
        .coopVec = useCoopVec,
        .hiddenDim = activeNeuralResources.spec.hiddenDim,
        .hiddenLayers = activeNeuralResources.spec.hiddenLayerCount,
    }, log);
    if (!shadeKernelResult) {
        spdlog::error("{}", log);
        return makeError(shadeKernelResult.error());
    }
    ComputeKernel* shadeKernelPtr = *shadeKernelResult;

    if (!froxelHistoryInitialized_) {
        if (auto r = froxelHistory_.initialize(*device_); !r) { return r; }
        froxelHistoryInitialized_ = true;
    }
    if (!froxelRawTexture_) {
        auto tex = device_->createTexture({
            .type = TextureType::Texture3D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
            .format = Format::RGBA16Sfloat,
            .width = kCloudFroxelWidth,
            .height = kCloudFroxelHeight,
            .depth = kCloudFroxelDepth,
        });
        if (!tex) { return makeError(tex.error()); }
        auto view = device_->createTextureView(**tex, {});
        if (!view) { return makeError(view.error()); }
        froxelRawTexture_ = std::move(*tex);
        froxelRawView_ = std::move(*view);
    }
    if (!froxelRawOccTexture_) {
        auto tex = device_->createTexture({
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
            .format = Format::RG32Uint,
            .width = kCloudFroxelWidth,
            .height = kCloudFroxelHeight,
        });
        if (!tex) { return makeError(tex.error()); }
        auto view = device_->createTextureView(**tex, {});
        if (!view) { return makeError(view.error()); }
        froxelRawOccTexture_ = std::move(*tex);
        froxelRawOccView_ = std::move(*view);
    }
    if (!froxelActiveBuffer_) {
        auto buf = device_->createBuffer({
            .size = kFroxelActiveBufferBytes,
            .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        });
        if (!buf) { return makeError(buf.error()); }
        froxelActiveBuffer_ = std::move(*buf);
    }
    if (!froxelIndirectArgsBuffer_) {
        auto buf = device_->createBuffer({
            .size = kFroxelIndirectArgsBytes,
            .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect,
            .memoryLocation = MemoryLocation::Device,
        });
        if (!buf) { return makeError(buf.error()); }
        froxelIndirectArgsBuffer_ = std::move(*buf);
    }

    auto activeSlice = froxelActiveBuffer_->slice({0, kFroxelActiveBufferBytes});
    if (!activeSlice) { return makeError(activeSlice.error()); }
    auto indirectFullSlice = froxelIndirectArgsBuffer_->slice({0, kFroxelIndirectArgsBytes});
    if (!indirectFullSlice) { return makeError(indirectFullSlice.error()); }
    auto indirectDispatchSlice = froxelIndirectArgsBuffer_->slice({0, 12});
    if (!indirectDispatchSlice) { return makeError(indirectDispatchSlice.error()); }

    froxelHistory_.beginFrame(context.frameIndex());
    const TextureDesc histDesc{
        .type = TextureType::Texture3D,
        .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
        .format = Format::RGBA16Sfloat,
        .width = kCloudFroxelWidth,
        .height = kCloudFroxelHeight,
        .depth = kCloudFroxelDepth,
    };
    const TextureDesc rangeDesc{
        .type = TextureType::Texture2D,
        .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
        .format = Format::RG32Sfloat,
        .width = kCloudFroxelWidth,
        .height = kCloudFroxelHeight,
    };
    const TextureDesc occDesc{
        .type = TextureType::Texture2D,
        .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
        .format = Format::RG32Uint,
        .width = kCloudFroxelWidth,
        .height = kCloudFroxelHeight,
    };
    if (auto r = froxelHistory_.ensureTexture(kFroxelHistory, histDesc, {.format = histDesc.format}); !r) { return r; }
    if (auto r = froxelHistory_.ensureTexture(kFroxelRange, rangeDesc, {.format = rangeDesc.format}); !r) { return r; }
    if (auto r = froxelHistory_.ensureTexture(kFroxelDilatedOcc, occDesc, {.format = occDesc.format}); !r) { return r; }

    const auto currHist = froxelHistory_.texture(kFroxelHistory, HistorySlot::Current);
    const auto prevHist = froxelHistory_.texture(kFroxelHistory, HistorySlot::Previous);
    const auto currRange = froxelHistory_.texture(kFroxelRange, HistorySlot::Current);
    const auto prevRange = froxelHistory_.texture(kFroxelRange, HistorySlot::Previous);
    const auto currOcc = froxelHistory_.texture(kFroxelDilatedOcc, HistorySlot::Current);
    const auto prevOcc = froxelHistory_.texture(kFroxelDilatedOcc, HistorySlot::Previous);

    const auto* view = context.viewConstants();
    const auto* shared = context.historyResources();
    const CloudFroxelHistoryContent content{
        raster.sceneIdentity,
        (shared ? *shared : context.graphHistoryResources()).geometryReprojectionInvalidationRevision(),
        environment.atmosphereRevision,
        view ? view->frame[3] : 0u,
        p.viewRaySampleMaxCount,
        p.shadowViewRaySampleMaxCount,
        p.shadowMask,
        useCoopVec ? 1u : 2u,
        static_cast<uint32_t>(activeProfile),
        p.neuralShadingScales[0],
        p.neuralShadingScales[1],
        p.neuralShadingScales[2],
        p.farShadowCache.index != UINT32_MAX,
        environment.weather,
        environment.authoredCelestial,
        environment.time,
        environment.astronomy,
    };
    const bool elapsedRewind = environment.elapsedSeconds < froxelPreviousElapsedSeconds_;
    bool reuseFroxelHistory = froxelLastContent_ == content &&
        !elapsedRewind &&
        (!view || view->frame[1] != 0u) &&
        !properties().value("benchmarkDisableHistory", false) &&
        prevHist.valid && prevHist.writtenFrameIndex + 1 == context.frameIndex() &&
        prevRange.valid && prevRange.writtenFrameIndex + 1 == context.frameIndex() &&
        prevOcc.valid && prevOcc.writtenFrameIndex + 1 == context.frameIndex();

    const float currScale = computeFroxelRadianceScale(atmosphere);
    const float invCurrScale = (currScale > 0.0f && std::isfinite(currScale)) ? (1.0f / currScale) : 1.0f;
    float historyRescale = 1.0f;
    if (reuseFroxelHistory) {
        if (froxelPreviousRadianceScale_ > 0.0f && std::isfinite(froxelPreviousRadianceScale_)) {
            historyRescale = currScale / froxelPreviousRadianceScale_;
            if (!std::isfinite(historyRescale) || historyRescale < 1e-4f || historyRescale > 1e4f) {
                reuseFroxelHistory = false;
                historyRescale = 1.0f;
            }
        } else {
            reuseFroxelHistory = false;
            historyRescale = 1.0f;
        }
    }

    const uint32_t sampleIdx = (froxelFrameId_ % 16u) + 1u;
    const CloudViewFloat4 jitterAndAlpha = reuseFroxelHistory
        ? CloudViewFloat4{haltonSequence(sampleIdx, 2u), haltonSequence(sampleIdx, 3u),
            haltonSequence(sampleIdx, 5u), 0.20f}
        : CloudViewFloat4{0.5f, 0.5f, 0.5f, 1.0f};
    CloudViewFloat4 windDeltaMeters{0.0f, 0.0f, 0.0f, 0.0f};
    if (reuseFroxelHistory && environment.weather.windSpeed > 0.0f) {
        const double dt = environment.elapsedSeconds - froxelPreviousElapsedSeconds_;
        const auto wind = environment::normalizedWeatherWindDirection(environment.weather);
        const double distMeters = dt * double(environment.weather.windSpeed);
        windDeltaMeters = {
            static_cast<float>(distMeters * double(wind.x)),
            0.0f,
            static_cast<float>(distMeters * double(wind.y)),
            0.0f,
        };
    }

    const GPUSamplerHandle linearClamp = writer.samplerHandle({});
    CloudFroxelParams fp{};
    fp.camera = p.camera;
    fp.previousCamera = reuseFroxelHistory ? froxelPreviousCamera_ : p.camera;
    fp.gridDimsAndSteps = {kCloudFroxelWidth, kCloudFroxelHeight, kCloudFroxelDepth, p.viewRaySampleMaxCount};
    fp.jitterAndAlpha = jitterAndAlpha;
    fp.windDeltaMeters = windDeltaMeters;
    fp.radianceScales = {currScale, invCurrScale, historyRescale, 0.0f};
    fp.farShadowGridMinKm = p.farShadowGridMinKm;
    fp.farShadowGridInvExtentKm = p.farShadowGridInvExtentKm;
    fp.neuralWeightOffsets0 = p.neuralWeightOffsets0;
    fp.neuralWeightOffsets1 = p.neuralWeightOffsets1;
    fp.neuralBiasOffsets0 = p.neuralBiasOffsets0;
    fp.neuralBiasOffsets1 = p.neuralBiasOffsets1;
    fp.neuralPhaseWeightsAlbedo = p.neuralPhaseWeightsAlbedo;
    fp.neuralPhaseGAndCap = p.neuralPhaseGAndCap;
    fp.neuralShadingScales = p.neuralShadingScales;
    fp.atmosphereParameters = p.atmosphereParameters;
    fp.worldShadowFaces = p.worldShadowFaces;
    fp.shadowMask = p.shadowMask;
    fp.shadowViewRaySampleMaxCount = p.shadowViewRaySampleMaxCount;
    fp.neuralWeightBuffer = p.neuralWeightBuffer;
    fp.neuralEnvLutTexture = p.neuralEnvLutTexture;
    fp.farShadowCache = p.farShadowCache;
    fp.linearClampSampler = linearClamp;
    fp.froxelRange = writer.sampledImageHandle(currRange.view);
    fp.writeFroxelRange = writer.storageImageHandle(currRange.view);
    fp.prevFroxelRange = reuseFroxelHistory ? writer.sampledImageHandle(prevRange.view) : CloudViewDepthPairIn{};
    fp.froxelRawOcc = writer.sampledImageHandle(froxelRawOccView_.get());
    fp.writeFroxelRawOcc = writer.storageImageHandle(froxelRawOccView_.get());
    fp.froxelDilatedOcc = writer.sampledImageHandle(currOcc.view);
    fp.writeFroxelDilatedOcc = writer.storageImageHandle(currOcc.view);
    fp.prevFroxelDilatedOcc = reuseFroxelHistory ? writer.sampledImageHandle(prevOcc.view) : CloudViewOccIn{};
    fp.activeFroxels = writer.buffer(froxelActiveBuffer_.get());
    fp.froxelIndirectArgs = writer.buffer(froxelIndirectArgsBuffer_.get());
    fp.froxelRaw = writer.sampledImageHandle(froxelRawView_.get());
    fp.writeFroxelRaw = writer.storageImageHandle(froxelRawView_.get());
    fp.prevFroxelHistory = reuseFroxelHistory ? writer.sampledImageHandle(prevHist.view) : CloudViewVoxelIn{};
    fp.writeFroxelHistory = writer.storageImageHandle(currHist.view);
    fp.froxelHistoryValid = reuseFroxelHistory ? 1u : 0u;
    fp.froxelFlags = 0u;

    auto froxelPacket = writer.encode(fp, kCloudFroxelABI);
    if (!froxelPacket) { return makeError(froxelPacket.error()); }

    work.imports.push_back({kFroxelHistory, currHist.texture, currHist.view, currHist.state, ResourceState::ShaderRead});
    work.imports.push_back({kFroxelRange, currRange.texture, currRange.view, currRange.state, ResourceState::ShaderRead});
    work.imports.push_back({kFroxelDilatedOcc, currOcc.texture, currOcc.view, currOcc.state, ResourceState::ShaderRead});
    if (reuseFroxelHistory) {
        work.imports.push_back({kPrevFroxelHistory, prevHist.texture, prevHist.view, prevHist.state, ResourceState::ShaderRead});
        work.imports.push_back({kPrevFroxelRange, prevRange.texture, prevRange.view, prevRange.state, ResourceState::ShaderRead});
        work.imports.push_back({kPrevFroxelDilatedOcc, prevOcc.texture, prevOcc.view, prevOcc.state, ResourceState::ShaderRead});
    }
    work.imports.push_back({kFroxelRaw, froxelRawTexture_.get(), froxelRawView_.get(),
        ResourceState::Undefined, ResourceState::Undefined});
    work.imports.push_back({kFroxelRawOcc, froxelRawOccTexture_.get(), froxelRawOccView_.get(),
        ResourceState::Undefined, ResourceState::Undefined});
    work.bufferImports.push_back({kFroxelActiveBuffer, *activeSlice, Access::BufferStorageReadWrite});
    work.bufferImports.push_back({kFroxelIndirectArgs, *indirectFullSlice, Access::BufferStorageReadWrite});

    static constexpr StageUse f0aUses[]{
        {kFroxelRange, Access::TextureStorageWrite},
        {kFroxelRawOcc, Access::TextureStorageWrite},
        {kFroxelActiveBuffer, Access::BufferStorageWrite},
        {kFroxelIndirectArgs, Access::BufferStorageWrite},
    };
    static constexpr StageUse f0bUses[]{
        {kFroxelRange, Access::TextureSampleRead},
        {kFroxelRawOcc, Access::TextureSampleRead},
        {kFroxelDilatedOcc, Access::TextureStorageWrite},
        {kFroxelActiveBuffer, Access::BufferStorageReadWrite},
        {kFroxelIndirectArgs, Access::BufferStorageReadWrite},
    };
    auto& f1Uses = work.dynamicStageUses.emplace_back(std::vector<StageUse>{
        {kFroxelIndirectArgs, Access::BufferIndirectRead},
        {kFroxelActiveBuffer, Access::BufferStorageRead},
        {kFroxelRange, Access::TextureSampleRead},
        {kFroxelRaw, Access::TextureStorageWrite},
    });
    if (usesLocalEnvLut) { f1Uses.push_back({kNeuralEnvLut, Access::TextureSampleRead}); }
    if (p.farShadowCache.index != UINT32_MAX) { f1Uses.push_back({kFarShadowVoxels, Access::TextureSampleRead}); }
    if (context.inputBuffer("worldShadowFaces").valid()) { f1Uses.push_back({"worldShadowFaces", Access::BufferStorageRead}); }

    auto& f2Uses = work.dynamicStageUses.emplace_back(std::vector<StageUse>{
        {kFroxelRaw, Access::TextureSampleRead},
        {kFroxelRange, Access::TextureSampleRead},
        {kFroxelDilatedOcc, Access::TextureSampleRead},
        {kFroxelHistory, Access::TextureStorageWrite},
    });
    if (reuseFroxelHistory) {
        f2Uses.push_back({kPrevFroxelHistory, Access::TextureSampleRead});
        f2Uses.push_back({kPrevFroxelRange, Access::TextureSampleRead});
        f2Uses.push_back({kPrevFroxelDilatedOcc, Access::TextureSampleRead});
    }

    const EncodedParameters packetValue = *froxelPacket;
    const BufferSlice indirectSliceValue = *indirectDispatchSlice;
    work.stages.push_back({"Cloud froxel range and occupancy", f0aUses,
        [this, packetValue](CommandBuffer& cmd) {
            return froxelRangeOccKernel_.dispatch(cmd, packetValue, kCloudFroxelWidth, kCloudFroxelHeight, 1u);
        }});
    work.stages.push_back({"Cloud froxel dilate and compact", f0bUses,
        [this, packetValue](CommandBuffer& cmd) {
            return froxelCompactKernel_.dispatch(cmd, packetValue,
                (kCloudFroxelWidth + 7u) / 8u, (kCloudFroxelHeight + 7u) / 8u, 1u);
        }});
    work.stages.push_back({"Cloud froxel neural shading", f1Uses,
        [shadeKernelPtr, packetValue, indirectSliceValue](CommandBuffer& cmd) {
            return shadeKernelPtr->dispatchIndirect(cmd, packetValue, indirectSliceValue);
        }});
    work.stages.push_back({"Cloud froxel temporal filter", f2Uses,
        [this, packetValue](CommandBuffer& cmd) {
            return froxelTemporalKernel_.dispatch(cmd, packetValue,
                (kCloudFroxelWidth + 3u) / 4u, (kCloudFroxelHeight + 3u) / 4u, (kCloudFroxelDepth + 3u) / 4u);
        }});

    p.shadingMode = kCloudShadingFroxel;
    p.froxelHistory = writer.sampledImageHandle(currHist.view);
    p.froxelRange = writer.sampledImageHandle(currRange.view);
    p.froxelSampler = linearClamp;
    p.froxelInvRadianceScale = invCurrScale;
    p.froxelGridDims = {kCloudFroxelWidth, kCloudFroxelHeight, kCloudFroxelDepth, 0u};

    work.froxelWrite = CloudFroxelWrite{
        .content = content,
        .camera = p.camera,
        .radianceScale = currScale,
        .elapsedSeconds = environment.elapsedSeconds,
        .nextFrameId = reuseFroxelHistory ? (froxelFrameId_ + 1u) : 0u,
    };
    return {};
}

Result<> VolumetricCloudViewPass::prepareFarShadow(RenderGraphExecutionContext& context,
    const GPUAtmosphereParameters& a, const VisibilityBufferFrameInfo& raster, CloudParams& p, ParameterWriter& writer,
    CloudViewStages& work)
{
    const auto activeDirection = [](const AtmosphereFloat4& direction, const AtmosphereFloat4& irradiance) {
        return irradiance[3] > 0.0f && (irradiance[0] > 0.0f || irradiance[1] > 0.0f || irradiance[2] > 0.0f)
            ? std::array{direction[0], direction[1], direction[2]} : std::array<float, 3>{};
    };
    const auto sun = activeDirection(a.sunDirectionRadius, a.sunIrradianceEnabled);
    const auto moon = activeDirection(a.moonDirectionRadius, a.moonIrradianceEnabled);
    if (sun == std::array<float, 3>{} && moon == std::array<float, 3>{}) { return {}; }

    const auto environment = resolveWorldEnvironment(context.runtimeScene(), context.world());
    const auto& center = environment.atmosphere.planetCenter;
    const double radius = std::hypot(raster.eye[0] - center[0], raster.eye[1] - center[1], raster.eye[2] - center[2]);
    if (radius == 0.0) { return {}; } // No local cloud shell direction at the planet centre.
    constexpr double widthKm = 64.0;
    const double middleRadiusKm = a.observerPlanetBottom[3] + 0.5 * (double(a.cloudLayer[0]) + a.cloudLayer[1]);
    const double shellMidYKm = center[1] * 0.001 + (raster.eye[1] - center[1]) / radius * middleRadiusKm;
    // Pad for the drop in shell height across the box and the half-texel sampling border.
    const double curvatureKm = 0.25 * widthKm * widthKm / middleRadiusKm;
    const double heightKm = (a.cloudLayer[1] - a.cloudLayer[0] + 2.0 * curvatureKm) *
        kCloudFarShadowHeight / (kCloudFarShadowHeight - 2u);
    const auto lowerEdge = [](double middle, double span, uint32_t cells) {
        const double cell = span / cells;
        return static_cast<float>(std::round(middle / cell) * cell - 0.5 * span);
    };
    p.farShadowGridMinKm = {lowerEdge(0.001 * raster.eye[0], widthKm, kCloudFarShadowWidth),
        lowerEdge(shellMidYKm, heightKm, kCloudFarShadowHeight),
        lowerEdge(0.001 * raster.eye[2], widthKm, kCloudFarShadowWidth), 0.0f};
    p.farShadowGridInvExtentKm = {1.0f / float(widthKm), float(1.0 / heightKm), 1.0f / float(widthKm), 0.0f};
    const auto wind = environment::normalizedWeatherWindDirection(environment.weather);
    const CloudFarShadowSnapshot snapshot{{raster.sceneIdentity, center, a.observerPlanetBottom[3], a.cloudOptics[0],
        a.cloudOptics[3], p.farShadowGridMinKm, p.farShadowGridInvExtentKm, a.cloudLayer, a.cloudShapeTransform,
        {a.cloudDetailSampling[0], a.cloudDetailSampling[1], a.cloudDetailSampling[0] == 0.0f ? a.cloudDetailSampling[2] : 0.0f},
        {wind.x, wind.y}, a.cloudAdvection[1],
        environment.weather.windSpeed, std::bit_cast<uint32_t>(a.cloudAdvection[3]), sun, moon, p.shadowViewRaySampleMaxCount},
        a.observerPlanetBottom, a.observerWorldTop, a.cloudAdvection, a.cloudDetailSampling, environment.elapsedSeconds};

    // Imported layouts are known only after submission. The recorded command
    // retains its own allocation if a caller abandons it or records again first.
    for (auto* grid : {&farShadowGrid_, &farShadowBackGrid_}) {
        if (grid->build && (!grid->build->resolved() || grid->build->cancelled())) { *grid = {}; }
    }
    const bool rewind = snapshot.elapsedSeconds < farShadowElapsedSeconds_;
    farShadowElapsedSeconds_ = snapshot.elapsedSeconds;
    const bool amortize = properties().value("farShadowAmortizedUpdates", false);
    const auto windDriftMeters = [&](const CloudFarShadowSnapshot& prior) -> double {
        if (prior.sameWindPhase(snapshot)) { return 0.0; }
        return std::abs(snapshot.elapsedSeconds - prior.elapsedSeconds) * double(snapshot.key.windSpeed);
    };
    const auto backSnapshotUsable = [&](const CloudFarShadowSnapshot& prior) {
        return prior.key == snapshot.key && !rewind &&
            windDriftMeters(prior) <= kMaxFarShadowWindDriftMeters;
    };
    // Both slots return to ShaderRead at the graph boundary. A fully accepted
    // back grid can become the front when this recording starts.
    if (!amortize || (farShadowBackGrid_.nextPhase != 0 &&
        (farShadowBackGrid_.lastWriteFrame + 1 != context.frameIndex() || !backSnapshotUsable(farShadowBackGrid_.snapshot)))) {
        farShadowBackGrid_.nextPhase = 0;
    }
    if (farShadowBackGrid_.nextPhase == kFarShadowUpdatePhases) {
        std::swap(farShadowGrid_, farShadowBackGrid_);
        farShadowBackGrid_.nextPhase = 0;
    }

    // Gate wind-driven FarShadow rebuilds on horizontal drift >= kMaxFarShadowWindDriftMeters (25 m)
    // rather than rebuilding every frame on sub-metre wind ticks.
    const bool frontKeyValid = farShadowGrid_.build && farShadowGrid_.snapshot.key == snapshot.key && !rewind;
    const double frontDriftMeters = frontKeyValid ? windDriftMeters(farShadowGrid_.snapshot) : 0.0;
    const bool frontWithinHysteresis = frontKeyValid &&
        (farShadowGrid_.snapshot.sameWindPhase(snapshot) || frontDriftMeters < kMaxFarShadowWindDriftMeters);
    const bool frontUsableForAmortized = frontKeyValid &&
        (farShadowGrid_.snapshot.sameWindPhase(snapshot) || frontDriftMeters <= 2.0 * kMaxFarShadowWindDriftMeters);

    if (!frontWithinHysteresis && (!amortize || !frontUsableForAmortized)) {
        farShadowBackGrid_.nextPhase = 0;
        if (auto r = scheduleFarShadow(farShadowGrid_, snapshot, 0, 1, p.atmosphereParameters, writer, work); !r) { return r; }
    } else {
        work.imports.push_back({kFarShadowVoxels, farShadowGrid_.texture.get(), farShadowGrid_.view.get(),
            ResourceState::ShaderRead, ResourceState::ShaderRead});
        if (amortize && (!frontWithinHysteresis || farShadowBackGrid_.nextPhase != 0)) {
            const uint32_t phase = farShadowBackGrid_.nextPhase;
            const auto& frozen = phase == 0 ? snapshot : farShadowBackGrid_.snapshot;
            if (auto r = scheduleFarShadow(farShadowBackGrid_, frozen, phase, kFarShadowUpdatePhases,
                p.atmosphereParameters, writer, work); !r) { return r; }
        }
    }
    p.farShadowCache = writer.sampledImageHandle(farShadowGrid_.view.get());
    p.farShadowSampler = writer.samplerHandle({});
    return {};
}

Result<> VolumetricCloudViewPass::scheduleFarShadow(CloudFarShadowGrid& grid, const CloudFarShadowSnapshot& snapshot,
    uint32_t phase, uint32_t phaseCount, ShaderBuffer atmosphereParameters, ParameterWriter& writer, CloudViewStages& work)
{
    if (!grid.texture) {
        auto texture = device_->createTexture({.type = TextureType::Texture3D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage, .format = Format::RGBA16Sfloat,
            .width = kCloudFarShadowWidth, .height = kCloudFarShadowHeight, .depth = kCloudFarShadowWidth});
        if (!texture) { return makeError(texture.error()); }
        auto view = device_->createTextureView(**texture, {});
        if (!view) { return makeError(view.error()); }
        grid.texture = std::move(*texture);
        grid.view = std::move(*view);
    }
    const bool partial = phaseCount > 1;
    const char* name = partial ? kFarShadowUpdate : kFarShadowVoxels;
    work.imports.push_back({name, grid.texture.get(), grid.view.get(),
        grid.build ? ResourceState::ShaderRead : ResourceState::Undefined, ResourceState::ShaderRead});
    const VolumetricCloudFarShadowParams params{snapshot.observerPlanetBottom, snapshot.observerWorldTop,
        snapshot.advection, snapshot.detailSampling, snapshot.key.gridMinKm, snapshot.key.gridInvExtentKm,
        atmosphereParameters, writer.storageImageHandle(grid.view.get()), snapshot.key.sampleCount, phase, phaseCount};
    auto packet = writer.encode(params, kVolumetricCloudFarShadowABI);
    if (!packet) { return makeError(packet.error()); }
    static constexpr StageUse fullWrite[]{{kFarShadowVoxels, Access::TextureStorageWrite}};
    static constexpr StageUse partialWrite[]{{kFarShadowUpdate, Access::TextureStorageWrite}};
    work.stages.push_back({partial ? "Update cloud far-shadow slice" : "Build cloud far-shadow voxels",
        partial ? std::span<const StageUse>(partialWrite) : std::span<const StageUse>(fullWrite),
        [this, packet = std::move(*packet), phaseCount](CommandBuffer& commands) {
            const uint32_t sliceCount = kCloudFarShadowWidth / phaseCount;
            return farShadowKernel_.dispatch(commands, packet, (kCloudFarShadowWidth + 7u) / 8u, 1u, sliceCount);
        }});
    work.farShadowWrite = CloudFarShadowWrite{&grid, snapshot, phase + 1};
    return {};
}

Result<> VolumetricCloudViewPass::recordStages(RenderGraphExecutionContext& context, const CloudViewStages& work)
{
    if (auto r = context.executeStages(work.stages, work.bufferImports, work.imports); !r) { return r; }
    if (work.farShadowWrite) {
        auto submission = std::make_shared<SubmissionTransaction>([] {}, [] {});
        if (auto r = context.commandBuffer().addSubmissionTransaction(submission); !r) { return r; }
        const auto& write = *work.farShadowWrite;
        write.grid->snapshot = write.snapshot;
        write.grid->nextPhase = write.nextPhase;
        write.grid->lastWriteFrame = context.frameIndex();
        write.grid->build = std::move(submission);
    }
    if (work.froxelWrite) {
        for (const char* name : {kFroxelHistory, kFroxelRange, kFroxelDilatedOcc}) {
            if (auto r = froxelHistory_.publishTextureState(context.commandBuffer(), name,
                HistorySlot::Current, ResourceState::ShaderRead, true); !r) { return r; }
        }
        const auto& write = *work.froxelWrite;
        froxelLastContent_ = write.content;
        froxelPreviousCamera_ = write.camera;
        froxelPreviousRadianceScale_ = write.radianceScale;
        froxelPreviousElapsedSeconds_ = write.elapsedSeconds;
        froxelFrameId_ = write.nextFrameId;
    }
    return {};
}

Result<> VolumetricCloudViewPass::executeTemporal(RenderGraphExecutionContext& context, const VisibilityBufferFrameInfo& raster,
    CloudParams& p, ParameterWriter& writer, CloudViewStages& work, bool useCoopVec,
    CloudNeuralProfile activeProfile, const CloudNeuralResources* activeNeuralResources, bool usesLocalEnvLut)
{
    const auto environment = resolveWorldEnvironment(context.runtimeScene(), context.world());
    const auto* view = context.viewConstants();
    const auto* shared = context.historyResources();
    const bool adaptiveResolution = highResolutionFarClouds();
    const bool splitEnabled = splitNearFarEnabled();
    bool splitNearFar = false;
    p.historyDivisor = 2u;
    if (adaptiveResolution || splitEnabled) {
        const auto& center = environment.atmosphere.planetCenter;
        const double altitudeKm = std::hypot(raster.eye[0] - center[0], raster.eye[1] - center[1],
            raster.eye[2] - center[2]) * 0.001 - environment.atmosphere.bottomRadiusKm;
        const double clearanceKm = std::max(environment.weather.cloudBaseAltitudeKm - altitudeKm,
            altitudeKm - environment.weather.cloudTopAltitudeKm);
        // The shell clearance is a lower bound for all perspective rays.
        splitNearFar = splitEnabled && clearanceKm < kCloudSplitDistanceMeters * 0.001;
        if (adaptiveResolution) {
            const bool wasFar = lastContent_ && lastContent_->historyDivisor == 1u &&
                lastContent_->scene == raster.sceneIdentity && lastContent_->cutSerial == (view ? view->frame[3] : 0u);
            if (clearanceKm >= (wasFar ? 0.20 : 0.25)) { p.historyDivisor = 1u; }
        }
    }
    // With the option enabled the public trace outputs always have half-resolution capacity.
    p.traceStorageStride = adaptiveResolution ? p.historyDivisor : 1u;
    // Weather revision advances with wind and celestial revision advances with time of day.
    // Compare the authored controls so ordinary playback can reuse the last cloud image.
    const bool useFroxel = p.shadingMode == kCloudShadingFroxel;
    const bool neural = p.shadingMode == kCloudShadingNeural || useFroxel;
    const uint32_t neuralEvalModeValue = useFroxel ? kCloudNeuralEvalFroxel : kCloudNeuralEvalPerSample;
    const uint32_t effectiveNeuralBackend = neural ? (useCoopVec ? 1u : 2u) : 0u;
    const uint32_t effectiveProfileValue = neural ? static_cast<uint32_t>(activeProfile) : 0u;
    const CloudHistoryContent content{raster.sceneIdentity,
        (shared ? *shared : context.graphHistoryResources()).geometryReprojectionInvalidationRevision(),
        environment.atmosphereRevision, raster.rasterSettingsRevision, raster.lightGridViewIndex, raster.lightGridViewGeneration,
        view ? view->frame[3] : 0u, raster.width, raster.height, p.skyVisible, p.invDistanceToSampleCountMax,
        p.viewRaySampleMaxCount, p.shadowViewRaySampleMaxCount, p.historyDivisor,
        p.shadingMode, neuralEvalModeValue, effectiveNeuralBackend, effectiveProfileValue, p.neuralEvalFlags,
        p.neuralShadingScales[0], p.neuralShadingScales[1], p.neuralShadingScales[2],
        p.farShadowCache.index != UINT32_MAX, splitNearFar,
        environment.weather, environment.authoredCelestial,
        environment.time, environment.astronomy};
    history_.beginFrame(context.frameIndex());
    const uint32_t historyWidth = (raster.width + p.historyDivisor - 1u) / p.historyDivisor;
    const uint32_t historyHeight = (raster.height + p.historyDivisor - 1u) / p.historyDivisor;
    bool valid = lastContent_ == content && (!view || view->frame[1] != 0u);
    for (const auto& channel : kCloudChannels) {
        auto desc = context.outputTexture(channel.trace).desc();
        desc.width = historyWidth;
        desc.height = historyHeight;
        desc.usage = TextureUsageBits::Storage | TextureUsageBits::Sampled;
        if (auto r = history_.ensureTexture(channel.current, desc, {.format = desc.format}); !r) { return r; }
        const auto previous = history_.texture(channel.current, HistorySlot::Previous);
        valid = valid && previous.valid && previous.writtenFrameIndex + 1 == context.frameIndex();
    }

    // Keep the sparse tracing phase matched in the history-off diagnostic.
    const bool reuseHistory = valid && !properties().value("benchmarkDisableHistory", false);
    const bool accumulation = properties().value("staticAccumulation", false);
    HistoryTextureRef currentStaticCount, previousStaticCount;
    bool stationary = false;
    if (accumulation) {
        const TextureDesc desc{.usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
            .format = Format::R32Uint, .width = historyWidth, .height = historyHeight};
        if (auto r = history_.ensureTexture(kStaticCount, desc, {.format = desc.format}); !r) { return r; }
        currentStaticCount = history_.texture(kStaticCount, HistorySlot::Current);
        previousStaticCount = history_.texture(kStaticCount, HistorySlot::Previous);
        // Raster camera constants have no padding and exclude projection jitter.
        stationary = reuseHistory && previousStaticCount.valid && previousStaticCount.writtenFrameIndex + 1 == context.frameIndex() &&
            environment.weather.windSpeed == 0.0f && previousCelestialRevision_ == environment.celestialRevision &&
            std::memcmp(&p.camera, &previousCamera_, sizeof(p.camera)) == 0;
    }

    // FVolumetricRenderTargetViewStateData::Initialise increments FrameId before selecting the phase.
    constexpr std::array<uint32_t, 4> orderDithering{0, 2, 3, 1};
    const uint32_t frameId = ((valid ? frameId_ : 0u) + 1u) % 4u;
    const uint32_t offset = orderDithering[frameId];
    p.tracingPixelOffset = {offset % 2u, offset / 2u};
    p.noiseFrameIndex = uint32_t(context.frameIndex() % 8u);
    p.staticSamplePhase = stationary ? staticFrameId_ / uint32_t(orderDithering.size()) : uint32_t(-1);
    p.staticSampleCount = environment.weather.cloudDetailWorldSizeKm == 0.0f ? 2u * kCloudStaticBaseStrata : kCloudStaticBaseStrata;
    p.previousCamera = reuseHistory ? previousCamera_ : p.camera;
    auto reconstruction = p, composite = p;
    if (splitNearFar && useFroxel) { composite.shadingMode = kCloudShadingNeural; }
    composite.skySpatialFilter = properties().value("skySpatialFilter", false);
    const auto import = [&](const char* name, const HistoryTextureRef& h) {
        work.imports.push_back({name, h.texture, h.view, h.state, ResourceState::ShaderRead});
        return h.view;
    };
    std::vector<StageUse> traceUses{{"depth", Access::TextureSampleRead}};
    if (usesLocalEnvLut) { traceUses.push_back({kNeuralEnvLut, Access::TextureSampleRead}); }
    if (useFroxel) {
        traceUses.push_back({kFroxelHistory, Access::TextureSampleRead});
        traceUses.push_back({kFroxelRange, Access::TextureSampleRead});
    } else if (p.farShadowCache.index != UINT32_MAX) {
        traceUses.push_back({kFarShadowVoxels, Access::TextureSampleRead});
    }
    if (context.inputBuffer("cameraAerial").valid()) { traceUses.push_back({"cameraAerial", Access::BufferStorageRead}); }
    if (context.inputBuffer("worldShadowFaces").valid()) { traceUses.push_back({"worldShadowFaces", Access::BufferStorageRead}); }
    std::vector<StageUse> reconstructUses;
    std::vector<StageUse> composeUses{{"sceneColor", Access::TextureSampleRead}, {"depth", Access::TextureSampleRead},
        {"color", Access::TextureStorageWrite}, {"scattering", Access::TextureStorageWrite},
        {"transmittance", Access::TextureStorageWrite}, {"cloudDepth", Access::TextureStorageWrite}};
    if (splitNearFar) {
        if (usesLocalEnvLut) { composeUses.push_back({kNeuralEnvLut, Access::TextureSampleRead}); }
        if (p.farShadowCache.index != UINT32_MAX) { composeUses.push_back({kFarShadowVoxels, Access::TextureSampleRead}); }
        if (context.inputBuffer("cameraAerial").valid()) { composeUses.push_back({"cameraAerial", Access::BufferStorageRead}); }
        if (context.inputBuffer("worldShadowFaces").valid()) { composeUses.push_back({"worldShadowFaces", Access::BufferStorageRead}); }
    }
    for (const auto& channel : kCloudChannels) {
        auto* traceView = context.outputTexture(channel.trace).view();
        auto* current = import(channel.current, history_.texture(channel.current, HistorySlot::Current));
        p.*channel.output = writer.storageImageHandle(traceView);
        reconstruction.*channel.input = writer.sampledImageHandle(traceView);
        reconstruction.*channel.output = writer.storageImageHandle(current);
        composite.*channel.input = writer.sampledImageHandle(current);
        traceUses.push_back({channel.trace, Access::TextureStorageWrite});
        reconstructUses.push_back({channel.trace, Access::TextureSampleRead});
        reconstructUses.push_back({channel.current, Access::TextureStorageWrite});
        composeUses.push_back({channel.current, Access::TextureSampleRead});
        if (reuseHistory) {
            auto* previous = import(channel.previous, history_.texture(channel.current, HistorySlot::Previous));
            reconstruction.*channel.past = writer.sampledImageHandle(previous);
            reconstructUses.push_back({channel.previous, Access::TextureSampleRead});
        }
    }
    if (accumulation) {
        reconstruction.writeStaticSampleCount = writer.storageImageHandle(import(kStaticCount, currentStaticCount));
        reconstructUses.push_back({kStaticCount, Access::TextureStorageWrite});
        if (stationary) {
            reconstruction.previousStaticSampleCount = writer.sampledImageHandle(import(kPreviousStaticCount, previousStaticCount));
            reconstructUses.push_back({kPreviousStaticCount, Access::TextureSampleRead});
        }
    }
    auto tracePacket = writer.encode(p, kVolumetricCloudViewABI);
    if (!tracePacket) { return makeError(tracePacket.error()); }
    auto reconstructionPacket = writer.encode(reconstruction, kVolumetricCloudViewABI);
    if (!reconstructionPacket) { return makeError(reconstructionPacket.error()); }
    auto composePacket = writer.encode(composite, kVolumetricCloudViewABI);
    if (!composePacket) { return makeError(composePacket.error()); }
    const uint32_t traceWidth = (historyWidth + 1u) / 2u, traceHeight = (historyHeight + 1u) / 2u;

    std::string kernelLog;
    const VolumetricCloudShaderOptions traceOptions{
        .entry = splitNearFar ? VolumetricCloudShaderEntry::SplitTrace : VolumetricCloudShaderEntry::TemporalTrace,
        .neural = neural,
        .coopVec = useCoopVec,
        .hiddenDim = activeNeuralResources ? activeNeuralResources->spec.hiddenDim : 32u,
        .hiddenLayers = activeNeuralResources ? activeNeuralResources->spec.hiddenLayerCount : 2u,
        .shellOnly = true,
        .froxel = useFroxel,
    };
    auto traceKernelResult = acquireCloudKernel(traceOptions, kernelLog);
    if (!traceKernelResult) {
        spdlog::error("{}", kernelLog);
        return makeError(traceKernelResult.error());
    }
    ComputeKernel* traceKernelPtr = *traceKernelResult;
    ComputeKernel* composeKernelPtr = &compose_;
    if (splitNearFar) {
        auto composeOptions = traceOptions;
        composeOptions.entry = VolumetricCloudShaderEntry::SplitCompose;
        composeOptions.froxel = false;
        auto composeKernelResult = acquireCloudKernel(composeOptions, kernelLog);
        if (!composeKernelResult) {
            spdlog::error("{}", kernelLog);
            return makeError(composeKernelResult.error());
        }
        composeKernelPtr = *composeKernelResult;
    }

    const EncodedParameters tracePacketValue = *tracePacket;
    const EncodedParameters reconstructionPacketValue = *reconstructionPacket;
    const EncodedParameters composePacketValue = *composePacket;
    const uint32_t composeGroupsX = (raster.width + 7u) / 8u;
    const uint32_t composeGroupsY = (raster.height + 7u) / 8u;
    work.stages.insert(work.stages.end(), {
        {p.historyDivisor == 1u ? "Cloud half-resolution trace" : "Cloud quarter-resolution trace", traceUses,
            [traceKernelPtr, tracePacketValue, traceWidth, traceHeight](CommandBuffer& cmd) {
                return traceKernelPtr->dispatch(cmd, tracePacketValue, (traceWidth + 7u) / 8u, (traceHeight + 7u) / 8u, 1u);
            }},
        {stationary ? "Cloud static accumulation" : reuseHistory ? "Cloud temporal reconstruction" : "Cloud spatial reconstruction",
            reconstructUses, [this, reconstructionPacketValue, historyWidth, historyHeight](CommandBuffer& cmd) {
                return reconstruct_.dispatch(cmd, reconstructionPacketValue, (historyWidth + 7u) / 8u, (historyHeight + 7u) / 8u, 1u);
            }},
        {splitNearFar ? "Cloud near integration and composite" : "Cloud full-resolution composite", composeUses,
            [composeKernelPtr, composePacketValue, composeGroupsX, composeGroupsY](CommandBuffer& cmd) {
                return composeKernelPtr->dispatch(cmd, composePacketValue, composeGroupsX, composeGroupsY, 1u);
            }},
    });
    if (auto r = recordStages(context, work); !r) { return r; }
    for (const auto& channel : kCloudChannels) {
        if (auto r = history_.publishTextureState(context.commandBuffer(), channel.current,
            HistorySlot::Current, ResourceState::ShaderRead, true); !r) { return r; }
    }
    if (accumulation) {
        if (auto r = history_.publishTextureState(context.commandBuffer(), kStaticCount,
            HistorySlot::Current, ResourceState::ShaderRead, true); !r) { return r; }
    }
    lastContent_ = content;
    previousCamera_ = p.camera;
    previousCelestialRevision_ = environment.celestialRevision;
    frameId_ = frameId;
    staticFrameId_ = stationary ? (staticFrameId_ + 1u) % (uint32_t(orderDithering.size()) * p.staticSampleCount) : 0u;
    return {};
}

} // namespace

std::unique_ptr<RenderGraphPass> createVolumetricCloudViewPass()
{
    return std::make_unique<VolumetricCloudViewPass>();
}

} // namespace metallic::render::builtin_pass
