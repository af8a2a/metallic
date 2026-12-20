#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenBlueNoise.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenGlobalTraceBindings.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenHardwareRayTracing.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenHeightFog.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenLightingHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenMeshSDFGrid.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenScreenTraceHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenSky.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/Scene.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint64_t kLumenReflectionABI = 0x4c554d454e050031ull;
constexpr uint64_t kLumenReflectionTiledABI = 0x4c554d454e050032ull;
constexpr uint64_t kLumenReflectionHardwareABI = 0x4c554d454e050033ull;
constexpr uint64_t kLumenReflectionTiledHardwareABI = 0x4c554d454e050034ull;
constexpr uint64_t kLumenReflectionHardwareMaterialABI = 0x4c554d454e050035ull;
constexpr uint64_t kLumenReflectionTiledHardwareMaterialABI = 0x4c554d454e050036ull;
constexpr uint64_t kLumenReflectionScheduleABI = 0x4c554d454e050018ull;
constexpr uint64_t kLumenReflectionTemporalABI = 0x4c554d454e060011ull;
constexpr uint64_t kLumenReflectionTemporalTiledABI = 0x4c554d454e060013ull;
constexpr uint64_t kLumenReflectionBilateralABI = 0x4c554d454e070012ull;
constexpr uint64_t kLumenReflectionBilateralTiledABI = 0x4c554d454e070013ull;
constexpr uint64_t kLumenReflectionCompositeABI = 0x4c554d454e080002ull;
constexpr uint32_t kReflectionFlagUseSceneDepth = 1u << 0u;
constexpr uint32_t kReflectionFlagFastPath = 1u << 1u;
constexpr uint32_t kReflectionTemporalUseSceneDepth = 1u << 0u;
constexpr uint32_t kReflectionTemporalUseMotionVectors = 1u << 1u;
constexpr uint32_t kReflectionTemporalFastPath = 1u << 2u;
constexpr uint32_t kReflectionBilateralUseSceneDepth = 1u << 0u;
constexpr uint32_t kReflectionBilateralFastPath = 1u << 1u;
constexpr char kLumenReflectionShaderModule[] = "Features/DistanceField/LumenReflection";
constexpr char kScheduleModule[] = "Features/DistanceField/LumenReflectionSchedule";
constexpr char kTemporalModule[] = "Features/DistanceField/LumenReflectionTemporal";
constexpr char kBilateralModule[] = "Features/DistanceField/LumenReflectionBilateral";
constexpr char kCompositeModule[] = "Features/DistanceField/LumenReflectionComposite";
constexpr SlangMacroDefine kDownsample2X{"METALLIC_LUMEN_REFLECTION_DOWNSAMPLE_2X", "1"};
constexpr SlangMacroDefine kExportDedicatedRays{"METALLIC_LUMEN_REFLECTION_EXPORT_DEDICATED_RAYS", "1"};
constexpr SlangMacroDefine kHardwareRayTracing{"METALLIC_LUMEN_REFLECTION_HWRT", "1"};
constexpr SlangMacroDefine kHardwareRayTracingMaterial{"METALLIC_LUMEN_REFLECTION_HWRT_MATERIAL", "1"};
constexpr SlangMacroDefine kTiledDenoise{"METALLIC_LUMEN_REFLECTION_TILED_DENOISE", "1"};
constexpr std::array kHistoryNames{"lighting", "depth", "age"};
constexpr std::array kHistoryFormats{Format::RGBA16Sfloat, Format::R32Sfloat, Format::R8Unorm};
constexpr uint32_t kReflectionScreenTraceViewStride = sizeof(ViewConstants) + 4 * sizeof(uint32_t);
constexpr uint32_t kReflectionTileSize = 8;
constexpr uint32_t kReflectionMaxDispatchX = 65535;
constexpr uint32_t kReflectionMaxExtent = 1u << 14u;
constexpr uint32_t kReflectionDispatchBytes = 3 * sizeof(uint32_t);
constexpr float kDefaultMaxRoughness = 0.4f;
constexpr float kDefaultMaxRayIntensity = 40.0f;
constexpr float kDefaultHitLightingRoughnessThreshold = 0.2f;
// Leave room for filter roundoff below the FP16 invalid-lighting sentinel.
constexpr float kMaxStoredRayIntensity = 64000.0f;

enum class ReflectionDispatch : uint32_t { ActiveTiles, ClearTiles, CompactRays, DetailRays, GDFRays, Count };

uint32_t reflectionTileCount(uint32_t pixels)
{
    return (pixels + kReflectionTileSize - 1u) / kReflectionTileSize;
}

struct LumenReflectionScreenBindings {
    ShaderSampledImage closestHZB;
    ShaderSampledImage previousDepth, previousColor;
    ShaderBuffer traceView;
};

struct LumenReflectionParams {
    ShaderLumenGlobalTraceBindings scene;
    ShaderSampledImage position, normal, specular, sceneColor, blueNoise;
    ShaderStorageImage outputReflections, trace;
    float maxRayIntensity;
    ShaderSampledImage reflections;
    ViewCameraConstants camera;
    uint32_t width, height, clipmapCount, frameIndex;
    float maxTraceDistance, maxRoughness;
    ShaderStorageImage outputRayData, outputRayHitDistance, outputResolvedReflections, outputResolvedHitDistance;
    ShaderSampledImage rayData, rayHitDistance, bilateralReflections;
    LumenReflectionScreenBindings screen;
    ShaderLumenMeshSDFGridBindings detail;
    ShaderStorageImage outputTraceDepth;
    ShaderSampledImage traceDepth;
    ShaderLumenHeightFogParams heightFog;
    ShaderStorageImage outputDedicatedReflectionRays;
    ShaderSampledImage sceneDepth;
    uint32_t hasSceneDepth, padding2;
    float currentJitter[2];
    uint32_t fastFlags, frameGen;
};
static_assert(offsetof(LumenReflectionParams, camera) == 80 && offsetof(LumenReflectionParams, width) == 160 &&
    offsetof(LumenReflectionParams, maxRayIntensity) == 72 && offsetof(LumenReflectionParams, maxTraceDistance) == 176 &&
    offsetof(LumenReflectionParams, outputRayData) == 184 && offsetof(LumenReflectionParams, rayData) == 200 &&
    offsetof(LumenReflectionParams, screen) == 212 && offsetof(LumenReflectionParams, detail) == 228 &&
    offsetof(LumenReflectionParams, outputTraceDepth) == 296 &&
    offsetof(LumenReflectionParams, heightFog) == 304 &&
    offsetof(LumenReflectionParams, outputDedicatedReflectionRays) == 400 &&
    offsetof(LumenReflectionParams, currentJitter) == 416 &&
    sizeof(LumenReflectionParams) == 432);

struct LumenReflectionTiledParams {
    LumenReflectionParams base;
    ShaderBuffer activeTiles, clearTiles, workCounts, rayList;
    uint32_t maxDispatchX;
    ShaderStorageImage outputTemporalReflections;
    ShaderStorageImage outputTemporalState;
    ShaderStorageImage outputCurrentLighting;
    ShaderStorageImage outputCurrentDepth;
    ShaderStorageImage outputCurrentAge;
    ShaderStorageImage outputBilateralReflections;
    ShaderBuffer fastState;
};
static_assert(offsetof(LumenReflectionTiledParams, activeTiles) == 432 &&
    offsetof(LumenReflectionTiledParams, maxDispatchX) == 448 &&
    offsetof(LumenReflectionTiledParams, outputTemporalReflections) == 452 &&
    offsetof(LumenReflectionTiledParams, outputBilateralReflections) == 472 &&
    offsetof(LumenReflectionTiledParams, fastState) == 476 &&
    sizeof(LumenReflectionTiledParams) == 480);

struct alignas(16) LumenReflectionHardwareParams {
    ShaderLumenHardwareTraceBindings hwScene;
    LumenSkyParameters sky;
    LumenReflectionParams base;
};
static_assert(sizeof(LumenReflectionHardwareParams) == 512 &&
    alignof(LumenReflectionHardwareParams) == 16 &&
    offsetof(LumenReflectionHardwareParams, hwScene) == 0 &&
    offsetof(LumenReflectionHardwareParams, sky) == 64 &&
    offsetof(LumenReflectionHardwareParams, base) == 80);

struct alignas(16) LumenReflectionTiledHardwareParams {
    ShaderLumenHardwareTraceBindings hwScene;
    LumenSkyParameters sky;
    LumenReflectionTiledParams tiled;
};
static_assert(sizeof(LumenReflectionTiledHardwareParams) == 560 &&
    alignof(LumenReflectionTiledHardwareParams) == 16 &&
    offsetof(LumenReflectionTiledHardwareParams, hwScene) == 0 &&
    offsetof(LumenReflectionTiledHardwareParams, sky) == 64 &&
    offsetof(LumenReflectionTiledHardwareParams, tiled) == 80);

struct alignas(16) LumenReflectionHardwareMaterialParams {
    ShaderLumenHardwareTraceBindings hwScene;
    LumenSkyParameters sky;
    ShaderLumenHardwareMaterialBindings hwMaterial;
    float hitLightingRoughnessThreshold;
    uint32_t materialPad0, materialPad1, materialPad2;
    LumenReflectionParams base;
};
static_assert(sizeof(LumenReflectionHardwareMaterialParams) == 608 &&
    alignof(LumenReflectionHardwareMaterialParams) == 16 &&
    offsetof(LumenReflectionHardwareMaterialParams, hwScene) == 0 &&
    offsetof(LumenReflectionHardwareMaterialParams, sky) == 64 &&
    offsetof(LumenReflectionHardwareMaterialParams, hwMaterial) == 80 &&
    offsetof(LumenReflectionHardwareMaterialParams, hitLightingRoughnessThreshold) == 160 &&
    offsetof(LumenReflectionHardwareMaterialParams, base) == 176);

struct alignas(16) LumenReflectionTiledHardwareMaterialParams {
    ShaderLumenHardwareTraceBindings hwScene;
    LumenSkyParameters sky;
    ShaderLumenHardwareMaterialBindings hwMaterial;
    float hitLightingRoughnessThreshold;
    uint32_t materialPad0, materialPad1, materialPad2;
    LumenReflectionTiledParams tiled;
};
static_assert(sizeof(LumenReflectionTiledHardwareMaterialParams) == 656 &&
    alignof(LumenReflectionTiledHardwareMaterialParams) == 16 &&
    offsetof(LumenReflectionTiledHardwareMaterialParams, hwScene) == 0 &&
    offsetof(LumenReflectionTiledHardwareMaterialParams, sky) == 64 &&
    offsetof(LumenReflectionTiledHardwareMaterialParams, hwMaterial) == 80 &&
    offsetof(LumenReflectionTiledHardwareMaterialParams, hitLightingRoughnessThreshold) == 160 &&
    offsetof(LumenReflectionTiledHardwareMaterialParams, tiled) == 176);

struct LumenReflectionScheduleParams {
    ShaderSampledImage position, specular, rayData, rayHitDistance, trace;
    ShaderBuffer tileMask, activeTiles, clearTiles, workCounts, rayList, indirectArgs;
    uint32_t width, height, maxDispatchX;
    float maxRoughness, meshSDFTraceDistance, cardTraceEndDistance, maxTraceDistance;
    ShaderSampledImage traceDepth;
    ShaderSampledImage sceneDepth;
    uint32_t useSceneDepth, frameGen, fastStateWords;
    ShaderBuffer fastState, traceActiveTiles;
    ShaderStorageImage outputBilateralReflections, outputCurrentLighting, outputCurrentDepth;
};
static_assert(offsetof(LumenReflectionScheduleParams, width) == 44 &&
    offsetof(LumenReflectionScheduleParams, sceneDepth) == 76 &&
    offsetof(LumenReflectionScheduleParams, fastState) == 92 &&
    sizeof(LumenReflectionScheduleParams) == 112);

struct LumenReflectionTemporalParams {
    ShaderSampledImage position, normal, specular, previousPosition;
    ShaderSampledImage resolvedReflections, resolvedHitDistance, previousLighting, previousDepth, previousAge;
    ShaderStorageImage temporalReflections, temporalState, currentLighting, currentDepth, currentAge;
    uint32_t width, height;
    ViewCameraConstants currentCamera, previousCamera;
    uint32_t historyValid, dynamicReprojection, frameIndex;
    float globalLightingFastUpdate;
    ShaderSampledImage sceneDepth, motionVectors;
    float currentJitter[2], previousJitter[2];
    uint32_t fastFlags;
    ShaderBuffer tileMask;
};
static_assert(offsetof(LumenReflectionTemporalParams, temporalReflections) == 36 &&
    offsetof(LumenReflectionTemporalParams, width) == 56 &&
    offsetof(LumenReflectionTemporalParams, currentCamera) == 64 &&
    offsetof(LumenReflectionTemporalParams, previousCamera) == 144 &&
    offsetof(LumenReflectionTemporalParams, historyValid) == 224 &&
    offsetof(LumenReflectionTemporalParams, globalLightingFastUpdate) == 236 &&
    offsetof(LumenReflectionTemporalParams, currentJitter) == 248 &&
    offsetof(LumenReflectionTemporalParams, tileMask) == 268 &&
    sizeof(LumenReflectionTemporalParams) == 272);

struct LumenReflectionTemporalTiledParams {
    LumenReflectionTemporalParams base;
    ShaderBuffer activeTiles, workCounts;
    uint32_t maxDispatchX, countOffset;
};
static_assert(offsetof(LumenReflectionTemporalTiledParams, activeTiles) == 272 &&
    offsetof(LumenReflectionTemporalTiledParams, maxDispatchX) == 280 &&
    sizeof(LumenReflectionTemporalTiledParams) == 288);

struct LumenReflectionBilateralParams {
    ViewCameraConstants camera;
    ShaderSampledImage position, normal, specular, temporalReflections, currentLighting, currentAge;
    ShaderStorageImage bilateralReflections;
    uint32_t width, height, frameIndex;
    ShaderSampledImage blueNoise;
    float globalLightingFastUpdate;
    float currentJitter[2];
    ShaderSampledImage sceneDepth;
    float maxRoughness;
    uint32_t fastFlags, biPad0, biPad1, biPad2;
};
static_assert(offsetof(LumenReflectionBilateralParams, position) == 80 &&
    offsetof(LumenReflectionBilateralParams, bilateralReflections) == 104 &&
    offsetof(LumenReflectionBilateralParams, frameIndex) == 116 &&
    offsetof(LumenReflectionBilateralParams, blueNoise) == 120 &&
    offsetof(LumenReflectionBilateralParams, globalLightingFastUpdate) == 124 &&
    offsetof(LumenReflectionBilateralParams, currentJitter) == 128 &&
    sizeof(LumenReflectionBilateralParams) == 160);

struct LumenReflectionBilateralTiledParams {
    LumenReflectionBilateralParams base;
    ShaderBuffer activeTiles, workCounts;
    uint32_t maxDispatchX;
    uint32_t countOffset;
};
static_assert(offsetof(LumenReflectionBilateralTiledParams, activeTiles) == 160 &&
    offsetof(LumenReflectionBilateralTiledParams, maxDispatchX) == 168 &&
    sizeof(LumenReflectionBilateralTiledParams) == 176);

struct LumenReflectionCompositeParams {
    ShaderSampledImage sceneColor, specular, bilateralReflections, position, roughSpecular;
    ShaderStorageImage color;
    uint32_t width, height;
    float maxRoughness;
    float hdrPreExposure;
};
static_assert(offsetof(LumenReflectionCompositeParams, width) == 24 && sizeof(LumenReflectionCompositeParams) == 40);

bool reflectionOptionEnabled(const RenderGraphProperties& properties, std::string_view name)
{
    const auto value = properties.find(name);
    return value != properties.end() && *value == true;
}

void reflectComposite(RenderPassReflection& reflection, bool roughSpecular, bool preExposedHdr)
{
    const Format hdrFormat = preExposedHdr ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
    reflection.addTextureInput("sceneColor", "Scene-linear color before specular reflections")
        .sampledRead().format = hdrFormat;
    if (roughSpecular) {
        reflection.addTextureInput("roughSpecular", "Accumulated probe rough-specular radiance before material response")
            .sampledRead().format = Format::RGBA16Sfloat;
    }
    auto& color = reflection.addTextureOutput("color", "Scene-linear color with the reflection response applied")
        .storageWrite();
    color.format = hdrFormat;
    color.colorEncoding = DisplayColorEncoding::SceneLinear;
}

Result<> compileComposite(Device& device, bool roughSpecular, bool preExposedHdr, ComputeKernel& kernel, std::string& log)
{
    std::vector<SlangMacroDefine> defines;
    if (roughSpecular) { defines.push_back({"METALLIC_LUMEN_REFLECTION_ROUGH_SPECULAR", "1"}); }
    if (preExposedHdr) { defines.push_back({"METALLIC_LUMEN_PRE_EXPOSED_HDR", "1"}); }
    return ShaderRegistry::instance().getComputeKernel(device,
        {.moduleName = kCompositeModule, .entryPointName = "lumenReflectionCompositeMain",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = defines},
        {.parameters = parameterAbi<LumenReflectionCompositeParams>(kLumenReflectionCompositeABI), .debugName = "LumenReflectionComposite"},
        kernel, log);
}

Result<EncodedParameters> encodeComposite(RenderGraphExecutionContext& context, ParameterWriter& writer,
    ShaderSampledImage bilateralReflections, bool roughSpecular, float maxRoughness, bool preExposedHdr)
{
    const auto sampled = [&](const char* name) { return writer.sampledImageHandle(context.inputTexture(name).view()); };
    const auto& output = context.outputTexture("color");
    const auto* sceneColorResource = context.input("sceneColor");
    const float hdrPreExposure = preExposedHdr
        ? ((sceneColorResource != nullptr && std::isfinite(sceneColorResource->hdrPreExposure) &&
            sceneColorResource->hdrPreExposure > 0.0f)
              ? sceneColorResource->hdrPreExposure : 1.0f)
        : 1.0f;
    return writer.encode(LumenReflectionCompositeParams{
        .sceneColor = sampled("sceneColor"),
        .specular = sampled("specular"),
        .bilateralReflections = bilateralReflections,
        .position = roughSpecular ? sampled("position") : ShaderSampledImage{},
        .roughSpecular = roughSpecular ? sampled("roughSpecular") : ShaderSampledImage{},
        .color = writer.storageImageHandle(output.view()),
        .width = output.desc().width,
        .height = output.desc().height,
        .maxRoughness = maxRoughness,
        .hdrPreExposure = hdrPreExposure,
    }, kLumenReflectionCompositeABI);
}

class LumenReflectionCompositePass final : public ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    QueueType queueType() const override { return QueueType::Graphics; }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        const bool roughSpecular = reflectionOptionEnabled(properties(), "roughSpecular");
        const bool preExposedHdr = reflectionOptionEnabled(properties(), "preExposedHdr");
        reflectComposite(reflection, roughSpecular, preExposedHdr);
        reflection.addTextureInput("bilateralReflections", "Bilateral-filtered reflection radiance and roughness fade")
            .sampledRead().format = Format::RGBA16Sfloat;
        reflection.addTextureInput("specular", "Integrated receiver specular response and perceptual roughness")
            .sampledRead().format = Format::RGBA16Sfloat;
        if (roughSpecular) {
            reflection.addTextureInput("position", "World receiver position and positive linear depth")
                .sampledRead().format = Format::RGBA32Sfloat;
        }
        return reflection;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        const auto* sceneColor = context.input("sceneColor");
        auto* color = context.output("color");
        if (sceneColor != nullptr && color != nullptr) {
            color->hdrPreExposure = reflectionOptionEnabled(properties(), "preExposedHdr") ? sceneColor->hdrPreExposure : 1.0f;
        }
    }

    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        const auto rough = properties().value("roughSpecular", RenderGraphProperties(false));
        const auto preExposed = properties().value("preExposedHdr", RenderGraphProperties(false));
        const auto max = properties().find("maxRoughness");
        const bool maxChanged = max != properties().end() && (!max->is_number() || max->get<float>() != maxRoughness_);
        if (!kernel_.valid() || !rough.is_boolean() || rough != roughSpecular_ ||
            !preExposed.is_boolean() || preExposed != preExposedHdr_ || maxChanged) {
            return compile(context, log);
        }
        return {};
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        const auto rough = properties().find("roughSpecular");
        if (rough != properties().end() && !rough->is_boolean()) {
            log = "Lumen Reflection Composite roughSpecular must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto preExposed = properties().find("preExposedHdr");
        if (preExposed != properties().end() && !preExposed->is_boolean()) {
            log = "Lumen Reflection Composite preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        const auto max = properties().find("maxRoughness");
        if (max != properties().end()) {
            if (!max->is_number() || !(*max >= 0 && *max <= 1)) {
                log = "Lumen Reflection Composite maxRoughness must be a number in [0, 1]";
                return makeError(Error::InvalidArgument);
            }
            maxRoughness_ = max->get<float>();
        } else {
            maxRoughness_ = kDefaultMaxRoughness;
        }
        roughSpecular_ = reflectionOptionEnabled(properties(), "roughSpecular");
        preExposedHdr_ = reflectionOptionEnabled(properties(), "preExposedHdr");
        device_ = context.device;
        return compileComposite(*device_, roughSpecular_, preExposedHdr_, kernel_, log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        auto& commands = context.commandBuffer();
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
        const auto bilateral = writer.sampledImageHandle(context.inputTexture("bilateralReflections").view());
        const auto encoded = encodeComposite(context, writer, bilateral, roughSpecular_, maxRoughness_, preExposedHdr_);
        if (!encoded) { return makeError(encoded.error()); }
        const auto& output = context.outputTexture("color").desc();
        return kernel_.dispatch(commands, *encoded, reflectionTileCount(output.width), reflectionTileCount(output.height));
    }

private:
    Device* device_ = nullptr;
    ComputeKernel kernel_;
    float maxRoughness_ = kDefaultMaxRoughness;
    bool roughSpecular_ = false;
    bool preExposedHdr_ = false;
};

struct LumenReflectionHistoryContent {
    uint64_t reprojectionRevision;
    uint64_t sceneIdentity;
    uint64_t sceneLifetimeRevision;
    uint64_t sceneStructuralRevision;
    uint64_t sceneContentRevision;
    uint64_t geometryTransformRevision;
    uint64_t visibilityRevision;
    uint64_t nonSunLightingRevision;
    uint64_t environmentRevision;
    uint32_t width;
    uint32_t height;
    uint32_t cameraCutSerial;
    LumenHeightFogHistoryKey heightFog;
    bool operator==(const LumenReflectionHistoryContent&) const = default;
};

class LumenReflectionPass final : public ComputePass {
public:
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        if (optionEnabled("hardwareRayTracing")) {
            static constexpr std::array required{
                EnvironmentLightingSubsystem::kSubsystemId,
                GPUSceneSubsystem::kSubsystemId,
            };
            return required;
        }
        return {};
    }
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        return lumenHardwareTraceSceneResourcesRequired(
            optionEnabled("hardwareRayTracing") &&
            (optionEnabled("hardwareAlphaTest") || optionEnabled("hitLighting")));
    }
    RenderGraphSceneDependency sceneDependency() const override
    {
        return lumenHardwareTraceSceneDependency(optionEnabled("hardwareRayTracing"));
    }
    Result<> declareResourceRequests(const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder, std::string& log) override
    {
        if (!optionEnabled("hardwareRayTracing")) { return {}; }
        return declareLumenSky(context, builder, log);
    }
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override;
    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        if (!optionEnabled("traceOnly")) {
            const auto* sceneColor = context.input("sceneColor");
            auto* color = context.output("color");
            if (sceneColor != nullptr && color != nullptr) {
                color->hdrPreExposure = optionEnabled("preExposedHdr") ? sceneColor->hdrPreExposure : 1.0f;
            }
        }
    }
    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        const auto preExposed = properties().value("preExposedHdr", RenderGraphProperties(false));
        if (!preExposed.is_boolean() || preExposed != preExposedHdr_) {
            return compile(context, log);
        }
        return {};
    }
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> execute(RenderGraphExecutionContext& context) override;
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }
    bool supportsAsyncQueue() const override { return optionEnabled("traceOnly"); }
    QueueType queueType() const override
    {
        return optionEnabled("asyncCompute") ? QueueType::Compute : QueueType::Graphics;
    }

private:
    bool optionEnabled(std::string_view name) const
    {
        return reflectionOptionEnabled(properties(), name);
    }
    bool optionEnabledDefaultTrue(std::string_view name) const
    {
        const auto value = properties().find(name);
        return value == properties().end() || *value == true;
    }
    bool halfResolution() const
    {
        const auto factor = properties().find("downsampleFactor");
        return factor != properties().end() && *factor == 2;
    }
    bool usesHardwareMaterials() const { return hardwareAlphaTest_ || hitLighting_; }
    bool fastHardwarePath() const { return optionEnabled("fastHardwarePath"); }
    Result<> compileClassifiedTracing(const std::vector<SlangMacroDefine>& traceDefines, std::string& log);
    Result<> compileFastHardwarePath(const std::vector<SlangMacroDefine>& traceDefines, std::string& log);
    Result<> ensureFastStateBuffer(uint32_t requiredWords)
    {
        const uint32_t allocWords = std::max(requiredWords, 64u);
        if (fastState_ && fastStateWords_ >= allocWords) {
            return {};
        }
        auto buf = device_->createBuffer({
            .size = uint64_t(allocWords) * sizeof(uint32_t),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!buf || !*buf) {
            return makeError(buf ? Error::Failure : buf.error());
        }
        fastState_ = std::shared_ptr<Buffer>(std::move(*buf));
        fastStateWords_ = allocWords;
        fastStateControl_->zeroed = false;
        return {};
    }

    struct FastStateControl {
        GPUCompletionPoint lastAcceptedCompletion;
        bool zeroed = false;
    };

    Device* device_ = nullptr;
    std::unique_ptr<TextureView> blueNoise_;
    ComputeKernel trace_;
    ComputeKernel initWork_, markTiles_, buildTileLists_, setupTileArgs_;
    ComputeKernel buildTraceTileLists_, clearResolveTiles_;
    ComputeKernel generateTiledRays_, clearTiles_, traceScreenTiles_;
    ComputeKernel compactDetailRays_, setupDetailArgs_, traceDetailRays_;
    ComputeKernel compactGDFRays_, setupGDFArgs_, traceGDFRays_;
    ComputeKernel fastInit_, classifyFast_, setupFastArgs_, setupFastHwrtArgs_;
    ComputeKernel traceFastHardware_, traceFastScreen_, traceFastHwrtCompacted_;
    ComputeKernel resolve_;
    ComputeKernel temporal_;
    ComputeKernel bilateral_;
    ComputeKernel composite_;
    std::shared_ptr<Buffer> fastState_;
    uint32_t fastStateWords_ = 0u;
    std::shared_ptr<FastStateControl> fastStateControl_ = std::make_shared<FastStateControl>();
    MeshDistanceFieldGPU meshFields_;
    LumenMeshSDFGrid meshGrid_;
    float maxTraceDistance_ = 200.0f;
    float maxRoughness_ = kDefaultMaxRoughness;
    float maxRayIntensity_ = kDefaultMaxRayIntensity;
    float meshSDFTraceDistance_ = kLumenDefaultMeshSDFTraceDistance;
    float hitLightingRoughnessThreshold_ = kDefaultHitLightingRoughnessThreshold;
    bool heightFog_ = true;
    bool exportDedicatedReflectionRays_ = false;
    bool hardwareRayTracing_ = false;
    bool hardwareAlphaTest_ = false;
    bool hitLighting_ = false;
    bool fastHardwarePath_ = false;
    bool preExposedHdr_ = false;
    bool hardwarePositionFetch_ = true;
    LumenHardwareTraceGeometryBackend hardwareRayTracingBackend_ = LumenHardwareTraceGeometryBackend::Auto;
    LumenHardwareTraceBindingMode hardwareBindingMode_ = LumenHardwareTraceBindingMode::Any;
    // Preserve reprojectable history across ordinary camera motion, as diffuse gather does.
    HistoryResourceManager history_;
    std::array<std::string, 2> screenTraceHistoryNames_;
    bool hasScreenTraceHistoryProducer_ = false;
    std::optional<LumenReflectionHistoryContent> lastContent_;
    uint64_t lastFrame_ = 0;
    float previousSunIrradianceMax_ = 0.0f;
    LumenCelestialFastUpdateTracker celestialMotion_;
};

RenderPassReflection LumenReflectionPass::reflect(const RenderGraphCompileContext& context) const
{
    using Access = RenderGraphResourceAccess;
    using Initialization = RenderGraphInitialization;
    RenderPassReflection reflection;
    const bool half = halfResolution();
    const bool fastPath = fastHardwarePath();
    const uint32_t tracingWidth = half ? (context.width + 1u) / 2u : context.width;
    const uint32_t tracingHeight = half ? (context.height + 1u) / 2u : context.height;
    const auto setTraceExtent = [&](RenderGraphField& field) {
        if (half) {
            field.matchOutputExtent = false;
            field.extentSourceInput = "normal";
            field.extentDivisor = 2;
        }
    };
    const auto setDerivedBufferExtent = [](RenderGraphField& field, uint32_t divisor) -> RenderGraphField& {
        field.extentSourceInput = "normal";
        field.extentDivisor = divisor;
        return field;
    };
    const bool hardwareRayTracing = optionEnabled("hardwareRayTracing");
    if (hardwareRayTracing) {
        reflectLumenHardwareTraceInputs(reflection);
    } else {
        reflectLumenGlobalTraceInputs(reflection);
    }
    reflection.addTextureInput("position", "Optional world receiver position and positive linear depth (alternative to sceneDepth)")
        .sampledRead().setOptional().format = Format::RGBA32Sfloat;
    reflection.addTextureInput("sceneDepth", "Optional reversed-Z scene depth (reconstructs world position and accelerates screen traces)")
        .sampledRead().setOptional().format = Format::D32Sfloat;
    reflection.addTextureInput("normal", "World receiver shading normal")
        .sampledRead().format = Format::RGBA16Sfloat;
    reflection.addTextureInput("specular", "Integrated receiver specular response and perceptual roughness")
        .sampledRead().format = Format::RGBA16Sfloat;
    if (optionEnabled("dynamicReprojection")) {
        reflection.addTextureInput("previousPosition", "Optional previous world position of the current receiver and validity")
            .sampledRead().setOptional().format = Format::RGBA32Sfloat;
        reflection.addTextureInput("motionVectors", "Optional unjittered current-to-previous UV motion (replaces RGBA32F previousPosition)")
            .sampledRead().setOptional().format = Format::RG16Sfloat;
    }
    if (optionEnabled("screenTraces")) {
        {
            auto& hzb = reflection.addTextureInput("closestHZB", "Current closest reversed-Z depth hierarchy (2D R16F mip chain)")
                .sampledRead();
            hzb.format = Format::R16Sfloat;
            hzb.matchOutputExtent = false;
        }
        const auto producer = properties().find("screenTraceHistoryProducer");
        const bool zeroCopyProducer = producer != properties().end() && producer->is_string() &&
            !producer->get_ref<const std::string&>().empty();
        {
            auto& prevDepth = reflection.addTextureInput("previousDepth", "Previous device depth").sampledRead();
            prevDepth.format = Format::R32Sfloat;
            if (zeroCopyProducer) { prevDepth.setOptional(); }
        }
        {
            auto& prevColor = reflection.addTextureInput("previousColor", "Previous scene-linear color for reflection screen hits")
                .sampledRead();
            prevColor.format = Format::RGBA32Sfloat;
            if (zeroCopyProducer) { prevColor.setOptional(); }
        }
        reflection.addBufferInput("traceView", "Screen trace view and history validity")
            .buffer(kReflectionScreenTraceViewStride, kReflectionScreenTraceViewStride).storageRead();
    }
    if (!hardwareRayTracing && optionEnabled("detailTracing")) { LumenMeshSDFGrid::reflect(reflection, context); }
    const bool classifiedTracing = optionEnabled("classifiedTracing");
    if (classifiedTracing) {
        const uint64_t tileCount = uint64_t(reflectionTileCount(context.width)) * reflectionTileCount(context.height);
        const uint64_t pixelCount = uint64_t(tracingWidth) * tracingHeight;
        const auto addWorkBuffer = [&](const char* name, const char* description, uint64_t words) -> auto& {
            return reflection.addBufferOutput(name, description).buffer(words * sizeof(uint32_t), sizeof(uint32_t))
                .storageReadWrite().bufferLayout("u32");
        };
        setDerivedBufferExtent(addWorkBuffer("reflectionTileMask", "Per-tile reflection participation bit", tileCount)
            .transient(Initialization::FullOverwrite), kReflectionTileSize);
        setDerivedBufferExtent(addWorkBuffer("reflectionActiveTiles", "Packed full-resolution reflection tiles", tileCount),
            kReflectionTileSize);
        if (fastPath) {
            const bool fastScreenSplit = optionEnabled("screenTraces");
            const uint32_t fastSlots = fastScreenSplit ? 3u : 2u;
            addWorkBuffer("reflectionWorkCounts", "Active full-resolution, trace tile, and fast HWRT ray counts", fastSlots)
                .transient(Initialization::FullOverwrite);
            reflection.addBufferOutput("reflectionDispatchArgs", "Fast active full-resolution, trace tile, and HWRT dispatches")
                .buffer(fastSlots * kReflectionDispatchBytes, sizeof(uint32_t)).storageWrite()
                .stageAccess(Access::BufferIndirectRead).transient(Initialization::FullOverwrite);
            if (fastScreenSplit) {
                setDerivedBufferExtent(addWorkBuffer("reflectionRayList", "Compacted reflection screen-trace misses for HWRT", pixelCount),
                    half ? 2u : 1u);
            }
            if (half) {
                const uint64_t traceTiles = uint64_t(reflectionTileCount(tracingWidth)) * reflectionTileCount(tracingHeight);
                setDerivedBufferExtent(addWorkBuffer("reflectionTraceActiveTiles", "Packed half-resolution tracing tiles", traceTiles),
                    kReflectionTileSize * 2u);
            }
        } else {
            setDerivedBufferExtent(addWorkBuffer("reflectionClearTiles", "Packed tiles without reflection rays", tileCount),
                kReflectionTileSize);
            addWorkBuffer("reflectionWorkCounts", "Active tiles, clear tiles, Mesh SDF rays and GDF rays", 4)
                .transient(Initialization::FullOverwrite);
            setDerivedBufferExtent(addWorkBuffer("reflectionRayList", "Packed pixel coordinates from the latest unfinished-ray compaction", pixelCount),
                half ? 2u : 1u);
            const auto addDispatchArgs = [&](const char* name, const char* description) {
                reflection.addBufferOutput(name, description)
                    .buffer(uint32_t(ReflectionDispatch::Count) * kReflectionDispatchBytes, sizeof(uint32_t)).storageWrite()
                    .stageAccess(Access::BufferIndirectRead).transient(Initialization::FullOverwrite);
            };
            addDispatchArgs("reflectionDispatchArgs", "Active tiles, clear tiles, compaction, Mesh SDF and GDF dispatches");
            if (half) {
                const uint64_t traceTiles = uint64_t(reflectionTileCount(tracingWidth)) * reflectionTileCount(tracingHeight);
                setDerivedBufferExtent(addWorkBuffer("reflectionTraceActiveTiles", "Packed half-resolution tracing tiles", traceTiles),
                    kReflectionTileSize * 2u);
                setDerivedBufferExtent(addWorkBuffer("reflectionTraceClearTiles", "Half-resolution tiles without reflection rays", traceTiles),
                    kReflectionTileSize * 2u);
                addWorkBuffer("reflectionTraceWorkCounts", "Active and clear tracing tiles, Mesh SDF rays and GDF rays", 4)
                    .transient(Initialization::FullOverwrite);
                addDispatchArgs("reflectionTraceDispatchArgs", "Half-resolution tracing, compaction and traversal dispatches");
            }
        }
    }

    auto& reflections = reflection.addTextureOutput("reflections", "Raw scene-linear reflection radiance and roughness fade")
        .storageWrite().stageAccess(Access::TextureSampleRead);
    reflections.format = Format::RGBA16Sfloat;
    reflections.colorEncoding = DisplayColorEncoding::SceneLinear;
    setTraceExtent(reflections);
    if (!fastPath) {
        auto& trace = reflection.addTextureOutput("trace",
            "Hit distance in meters, trace classification (5 Screen, 9 Mesh SDF), GDF clipmap and card cache classification")
            .storageWrite();
        trace.format = Format::RGBA32Sfloat;
        setTraceExtent(trace);
    }
    auto& rayData = reflection.addTextureOutput("rayData", "Reflection ray direction and reciprocal PDF")
        .storageWrite().stageAccess(Access::TextureSampleRead).transient(Initialization::FullOverwrite);
    rayData.format = Format::RGBA16Sfloat;
    setTraceExtent(rayData);
    auto& rayHitDistance = reflection.addTextureOutput("rayHitDistance", "Encoded reflection ray distance in centimeters")
        .storageWrite().stageAccess(Access::TextureSampleRead).transient(Initialization::FullOverwrite);
    rayHitDistance.format = Format::R16Sfloat;
    if (classifiedTracing && (!fastPath || optionEnabled("screenTraces"))) { rayHitDistance.stageAccess(Access::TextureStorageReadWrite); }
    setTraceExtent(rayHitDistance);
    if (half && !fastPath) {
        auto& traceDepth = reflection.addTextureOutput("traceDepth", "Jittered receiver depth, negative when tracing is skipped")
            .storageWrite().stageAccess(Access::TextureSampleRead).transient(Initialization::FullOverwrite);
        traceDepth.format = Format::R32Sfloat;
        setTraceExtent(traceDepth);
    }
    auto& resolvedReflections = reflection.addTextureOutput("resolvedReflections",
        fastPath
            ? "Resolved scene-linear reflection radiance and hit distance in centimeters"
            : "Resolved scene-linear reflection radiance and roughness fade");
    resolvedReflections.storageWrite().stageAccess(Access::TextureSampleRead).transient(Initialization::FullOverwrite);
    resolvedReflections.format = Format::RGBA16Sfloat;
    resolvedReflections.colorEncoding = DisplayColorEncoding::SceneLinear;
    if (!fastPath) {
        reflection.addTextureOutput("resolvedHitDistance", "Resolved reflection hit distance in centimeters")
            .storageWrite().stageAccess(Access::TextureSampleRead).transient(Initialization::FullOverwrite)
            .format = Format::R16Sfloat;
        auto& temporalReflections = reflection.addTextureOutput("temporalReflections", "Accumulated scene-linear reflection radiance and roughness fade")
            .storageWrite().stageAccess(Access::TextureSampleRead).transient(Initialization::FullOverwrite);
        temporalReflections.format = Format::RGBA16Sfloat;
        temporalReflections.colorEncoding = DisplayColorEncoding::SceneLinear;
        reflection.addTextureOutput("temporalState", "Reflection history age and reprojection method")
            .storageWrite().transient(Initialization::FullOverwrite).format = Format::RG16Sfloat;
    }
    auto& bilateralReflections = reflection.addTextureOutput("bilateralReflections",
        "Bilateral-filtered scene-linear reflection radiance and roughness fade")
        .storageWrite().stageAccess(Access::TextureSampleRead).transient(Initialization::FullOverwrite);
    bilateralReflections.format = Format::RGBA16Sfloat;
    bilateralReflections.colorEncoding = DisplayColorEncoding::SceneLinear;
    if (optionEnabled("exportDedicatedReflectionRays")) {
        auto& dedicatedRays = reflection.addTextureOutput("dedicatedReflectionRays",
            "Dedicated reflection ray activity over directional-lit geometry")
            .storageWrite().transient(Initialization::FullOverwrite);
        dedicatedRays.format = Format::RGBA8Unorm;
        dedicatedRays.colorEncoding = DisplayColorEncoding::DisplayLinearRec709;
    }
    if (!optionEnabled("traceOnly")) { reflectComposite(reflection, optionEnabled("roughSpecular"), optionEnabled("preExposedHdr")); }
    return reflection;
}

Result<> LumenReflectionPass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    if (!context.device || !context.graphicsQueue) {
        log = "Lumen Reflection requires a rendering device and a graphics queue";
        return makeError(Error::InvalidArgument);
    }
    for (std::string_view option : {"dynamicReprojection", "screenTraces", "detailTracing", "classifiedTracing", "roughSpecular",
            "traceOnly", "asyncCompute", "heightFog", "exportDedicatedReflectionRays", "hardwareRayTracing",
            "hardwareAlphaTest", "hitLighting", "fastHardwarePath", "preExposedHdr"}) {
        const auto value = properties().find(option);
        if (value != properties().end() && !value->is_boolean()) {
            log = "Lumen Reflection " + std::string(option) + " must be a boolean";
            return makeError(Error::InvalidArgument);
        }
    }
    heightFog_ = optionEnabledDefaultTrue("heightFog");
    exportDedicatedReflectionRays_ = optionEnabled("exportDedicatedReflectionRays");
    hardwareRayTracing_ = optionEnabled("hardwareRayTracing");
    hardwareAlphaTest_ = optionEnabled("hardwareAlphaTest");
    hitLighting_ = optionEnabled("hitLighting");
    fastHardwarePath_ = optionEnabled("fastHardwarePath");
    preExposedHdr_ = optionEnabled("preExposedHdr");
    if (fastHardwarePath_ && (!hardwareRayTracing_ || !optionEnabled("classifiedTracing") ||
            !optionEnabled("traceOnly") || exportDedicatedReflectionRays_ || optionEnabled("detailTracing"))) {
        log = "Lumen Reflection fastHardwarePath requires hardwareRayTracing, classifiedTracing, traceOnly, and no detailTracing or dedicated-ray diagnostics";
        return makeError(Error::InvalidArgument);
    }
    fastState_.reset();
    fastStateWords_ = 0u;
    fastStateControl_ = std::make_shared<FastStateControl>();
    const auto hwBackend = parseLumenHardwareTraceBackendProperty(properties(), log);
    if (!hwBackend) { return makeError(hwBackend.error()); }
    const auto hwPosFetch = parseLumenHardwarePositionFetchProperty(properties(), log);
    if (!hwPosFetch) { return makeError(hwPosFetch.error()); }
    hardwareRayTracingBackend_ = *hwBackend;
    hardwarePositionFetch_ = *hwPosFetch;
    if ((hardwareAlphaTest_ || hitLighting_) && !hardwareRayTracing_) {
        log = "Lumen Reflection hardwareAlphaTest and hitLighting require hardwareRayTracing";
        return makeError(Error::InvalidArgument);
    }
    if (hardwareRayTracing_ && optionEnabled("detailTracing")) {
        log = "Lumen Reflection hardwareRayTracing cannot be combined with detailTracing (Mesh SDFs are replaced by hardware ray tracing)";
        return makeError(Error::InvalidArgument);
    }
    if (hardwareRayTracing_) {
        if (auto result = validateLumenHardwareTraceCapabilities(context.device, log, hardwareRayTracingBackend_); !result) { return result; }
    }
    if (optionEnabled("asyncCompute") && !optionEnabled("traceOnly")) {
        log = "Lumen Reflection asyncCompute requires traceOnly";
        return makeError(Error::InvalidArgument);
    }
    const auto factor = properties().find("downsampleFactor");
    if (factor != properties().end() && (!factor->is_number_integer() || (*factor != 1 && *factor != 2))) {
        log = "Lumen Reflection downsampleFactor must be 1 or 2";
        return makeError(Error::InvalidArgument);
    }
    if (halfResolution() && (!optionEnabled("traceOnly") || !optionEnabled("classifiedTracing"))) {
        log = "Lumen Reflection downsampleFactor 2 requires traceOnly and classifiedTracing";
        return makeError(Error::InvalidArgument);
    }
    if (optionEnabled("classifiedTracing") && (context.width > kReflectionMaxExtent || context.height > kReflectionMaxExtent)) {
        log = "Lumen classified reflection coordinates require a render extent of at most 16384 pixels per axis";
        return makeError(Error::InvalidArgument);
    }
    try {
        // UE 5.7.4 FPostProcessSettings defaults to 20000 cm and roughness 0.4.
        maxTraceDistance_ = properties().value("maxTraceDistance", 200.0f);
        maxRoughness_ = properties().value("maxRoughness", kDefaultMaxRoughness);
        maxRayIntensity_ = properties().value("maxRayIntensity", kDefaultMaxRayIntensity);
        meshSDFTraceDistance_ = properties().value("meshSDFTraceDistance", kLumenDefaultMeshSDFTraceDistance);
    } catch (const RenderGraphProperties::exception& error) {
        log = "Invalid Lumen Reflection properties: " + std::string(error.what());
        return makeError(Error::InvalidArgument);
    }
    if (!(std::isfinite(maxTraceDistance_) && maxTraceDistance_ >= 0.0001f) ||
        !(maxRoughness_ >= 0.0f && maxRoughness_ <= 1.0f)) {
        log = "Lumen Reflection requires a finite trace distance of at least 0.0001 m and roughness in [0, 1]";
        return makeError(Error::InvalidArgument);
    }
    if (!(maxRayIntensity_ > 0.0f && maxRayIntensity_ <= kMaxStoredRayIntensity)) {
        log = "Lumen Reflection maxRayIntensity must be in (0, 64000]";
        return makeError(Error::InvalidArgument);
    }
    if (const auto threshold = properties().find("hitLightingRoughnessThreshold"); threshold != properties().end()) {
        if (!threshold->is_number()) {
            log = "Lumen Reflection hitLightingRoughnessThreshold must be a finite number in [0, 1]";
            return makeError(Error::InvalidArgument);
        }
        hitLightingRoughnessThreshold_ = threshold->get<float>();
    } else {
        hitLightingRoughnessThreshold_ = kDefaultHitLightingRoughnessThreshold;
    }
    if (!(std::isfinite(hitLightingRoughnessThreshold_) && hitLightingRoughnessThreshold_ >= 0.0f &&
            hitLightingRoughnessThreshold_ <= 1.0f)) {
        log = "Lumen Reflection hitLightingRoughnessThreshold must be a finite number in [0, 1]";
        return makeError(Error::InvalidArgument);
    }

    device_ = context.device;
    hardwareBindingMode_ = hardwareRayTracing_
        ? resolveLumenHardwareTraceBindingMode(*device_, hardwareRayTracingBackend_,
            hardwarePositionFetch_, hardwareAlphaTest_, hitLighting_)
        : LumenHardwareTraceBindingMode::Any;
    Queue* computeConsumer = optionEnabled("asyncCompute") ? device_->getQueue(QueueType::Compute) : nullptr;
    std::vector<SlangMacroDefine> traceDefines;
    if (halfResolution()) { traceDefines.push_back(kDownsample2X); }
    if (optionEnabled("screenTraces")) {
        traceDefines.push_back({"METALLIC_LUMEN_REFLECTION_SCREEN_TRACES", "1"});
    }
    hasScreenTraceHistoryProducer_ = false;
    screenTraceHistoryNames_ = {};
    if (const auto producer = properties().find("screenTraceHistoryProducer"); producer != properties().end()) {
        if (!producer->is_string() || producer->get_ref<const std::string&>().empty()) {
            log = "Lumen Reflection screenTraceHistoryProducer must be a non-empty pass name string";
            return makeError(Error::InvalidArgument);
        }
        screenTraceHistoryNames_ = lumenScreenTraceHistoryNames(producer->get_ref<const std::string&>());
        hasScreenTraceHistoryProducer_ = true;
    }
    if (optionEnabled("detailTracing")) {
        const auto paths = properties().find("detailDistanceFieldPaths");
        if (!context.runtimeScene || paths == properties().end() || !paths->is_array() || paths->empty()) {
            log = "Lumen Reflection detail tracing requires a scene and detailDistanceFieldPaths";
            return makeError(Error::InvalidArgument);
        }
        if (!(std::isfinite(meshSDFTraceDistance_) && meshSDFTraceDistance_ >= 0.0001f)) {
            log = "Lumen Reflection meshSDFTraceDistance must be finite and at least 0.0001 m";
            return makeError(Error::InvalidArgument);
        }
        meshSDFTraceDistance_ = std::min(meshSDFTraceDistance_, maxTraceDistance_);
        std::vector<std::filesystem::path> fields;
        for (const auto& path : *paths) {
            if (!path.is_string()) {
                log = "Lumen Reflection detailDistanceFieldPaths must contain paths";
                return makeError(Error::InvalidArgument);
            }
            fields.push_back(std::filesystem::path(PROJECT_SOURCE_DIR) / path.get_ref<const std::string&>());
        }
        if (auto result = meshFields_.initialize(*device_, *context.graphicsQueue, *context.runtimeScene, fields, log,
                computeConsumer); !result) {
            return result;
        }
        if (auto result = meshGrid_.compile(*device_, log); !result) { return result; }
        traceDefines.push_back({"METALLIC_LUMEN_REFLECTION_DETAIL_TRACING", "1"});
    }
    lastContent_.reset();
    celestialMotion_.reset();
    if (auto result = history_.initialize(*device_); !result) { return result; }
    auto blueNoise = loadLumenBlueNoise(*device_, *context.graphicsQueue, LumenBlueNoise::Vec2, log, computeConsumer);
    if (!blueNoise) { return makeError(blueNoise.error()); }
    blueNoise_ = std::move(*blueNoise);
    auto& registry = ShaderRegistry::instance();
    if (fastHardwarePath_) {
        if (auto result = compileFastHardwarePath(traceDefines, log); !result) { return result; }
    } else if (optionEnabled("classifiedTracing")) {
        if (auto result = compileClassifiedTracing(traceDefines, log); !result) { return result; }
    } else {
        if (hardwareRayTracing_) {
            auto hwTraceDefines = traceDefines;
            hwTraceDefines.push_back(kHardwareRayTracing);
            const bool hwMaterials = usesHardwareMaterials();
            if (hwMaterials) { hwTraceDefines.push_back(kHardwareRayTracingMaterial); }
            std::vector<const char*> hwCapabilities;
            appendLumenHardwareTraceShaderOptions(*device_, hwTraceDefines, hwCapabilities,
                hardwarePositionFetch_, hardwareAlphaTest_, hitLighting_, hardwareRayTracingBackend_);
            const auto hwAbi = hwMaterials
                ? parameterAbi<LumenReflectionHardwareMaterialParams>(kLumenReflectionHardwareMaterialABI)
                : parameterAbi<LumenReflectionHardwareParams>(kLumenReflectionHardwareABI);
            if (auto result = registry.getComputeKernel(*device_,
                    {.moduleName = kLumenReflectionShaderModule, .entryPointName = "lumenReflectionTraceMain",
                        .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                        .capabilities = hwCapabilities,
                        .macroDefines = hwTraceDefines},
                    {.parameters = hwAbi,
                        .debugName = hwMaterials ? "LumenReflectionHardwareMaterialTrace" : "LumenReflectionHardwareTrace"},
                    trace_, log); !result) {
                return result;
            }
        } else if (auto result = registry.getComputeKernel(*device_,
                {.moduleName = kLumenReflectionShaderModule, .entryPointName = "lumenReflectionTraceMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = traceDefines},
                {.parameters = parameterAbi<LumenReflectionParams>(kLumenReflectionABI), .debugName = "LumenReflectionTrace"},
                trace_, log); !result) {
            return result;
        }
        std::vector<SlangMacroDefine> resolveDefines;
        if (exportDedicatedReflectionRays_) { resolveDefines.push_back(kExportDedicatedRays); }
        if (auto result = registry.getComputeKernel(*device_,
                {.moduleName = kLumenReflectionShaderModule, .entryPointName = "lumenReflectionResolveMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = resolveDefines},
                {.parameters = parameterAbi<LumenReflectionParams>(kLumenReflectionABI), .debugName = "LumenReflectionResolve"},
                resolve_, log); !result) {
            return result;
        }
    }
    const bool classified = optionEnabled("classifiedTracing");
    std::vector<SlangMacroDefine> temporalDefines;
    if (halfResolution()) { temporalDefines.push_back(kDownsample2X); }
    if (classified) { temporalDefines.push_back(kTiledDenoise); }
    const auto temporalAbi = classified
        ? parameterAbi<LumenReflectionTemporalTiledParams>(kLumenReflectionTemporalTiledABI)
        : parameterAbi<LumenReflectionTemporalParams>(kLumenReflectionTemporalABI);
    auto result = registry.getComputeKernel(*device_,
        {.moduleName = kTemporalModule, .entryPointName = "lumenReflectionTemporalMain",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = temporalDefines},
        {.parameters = temporalAbi,
            .debugName = classified ? "LumenReflectionTemporalTiled" : "LumenReflectionTemporal"}, temporal_, log);
    if (!result) { return result; }
    const auto bilateralDefines = classified ? std::span(&kTiledDenoise, 1u) : std::span<const SlangMacroDefine>{};
    const auto bilateralAbi = classified
        ? parameterAbi<LumenReflectionBilateralTiledParams>(kLumenReflectionBilateralTiledABI)
        : parameterAbi<LumenReflectionBilateralParams>(kLumenReflectionBilateralABI);
    result = registry.getComputeKernel(*device_,
        {.moduleName = kBilateralModule, .entryPointName = "lumenReflectionBilateralMain",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = bilateralDefines},
        {.parameters = bilateralAbi,
            .debugName = classified ? "LumenReflectionBilateralTiled" : "LumenReflectionBilateral"}, bilateral_, log);
    if (!result || optionEnabled("traceOnly")) { return result; }
    return compileComposite(*device_, optionEnabled("roughSpecular"), preExposedHdr_, composite_, log);
}

constexpr uint32_t kReflectionCompactionTilesWaveOps = 4u;

uint32_t selectReflectionWaveOpSize(const DeviceCapabilities& caps)
{
    // ComputeKernel does not enable ALLOW_VARYING_SUBGROUP_SIZE, so Vulkan compute
    // stages execute with the device default subgroupSize (prefer 32, also support 64).
    if (!caps.computeSubgroupBallotArithmetic || !caps.computeSubgroupShuffle) { return 0u; }
    uint32_t waveSize = 0u;
    if (caps.subgroupSize == 32u) {
        waveSize = 32u;
    } else if (caps.subgroupSize == 64u) {
        waveSize = 64u;
    } else {
        return 0u;
    }
    const bool boundsValid = (caps.minSubgroupSize == 0u && caps.maxSubgroupSize == 0u) ||
        (caps.minSubgroupSize <= waveSize && caps.maxSubgroupSize >= waveSize);
    const uint32_t requiredSubgroups =
        (kReflectionCompactionTilesWaveOps * kReflectionTileSize * kReflectionTileSize) / waveSize;
    if (!boundsValid || caps.maxComputeWorkgroupSubgroups < requiredSubgroups) { return 0u; }
    return waveSize;
}

Result<> LumenReflectionPass::compileClassifiedTracing(const std::vector<SlangMacroDefine>& traceDefines, std::string& log)
{
    auto& registry = ShaderRegistry::instance();
    const auto caps = device_->capabilities();
    std::vector<SlangMacroDefine> scheduleDefines;
    if (halfResolution()) { scheduleDefines.push_back(kDownsample2X); }
    // UE6 WAVE_OP_WAVE_SIZE = 0 | 32 | 64: 16 tiles (1024 lanes) per compaction group on Wave32/Wave64.
    const uint32_t waveOpSize = selectReflectionWaveOpSize(caps);
    scheduleDefines.push_back({"METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE",
        waveOpSize == 64u ? "64" : (waveOpSize == 32u ? "32" : "0")});
    const auto schedule = [&](const char* entry, const char* label, ComputeKernel& kernel) {
        return registry.getComputeKernel(*device_,
            {.moduleName = kScheduleModule, .entryPointName = entry,
                .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = scheduleDefines},
            {.parameters = parameterAbi<LumenReflectionScheduleParams>(kLumenReflectionScheduleABI), .debugName = label},
            kernel, log);
    };
    struct KernelEntry { const char* entry; const char* label; ComputeKernel& kernel; };
    const KernelEntry scheduleEntries[]{
        {"lumenReflectionInitWorkMain", "LumenReflectionInitWork", initWork_},
        {"lumenReflectionMarkTilesMain", "LumenReflectionMarkTiles", markTiles_},
        {"lumenReflectionBuildTileListsMain", "LumenReflectionBuildTileLists", buildTileLists_},
        {"lumenReflectionSetupTileArgsMain", "LumenReflectionSetupTileArgs", setupTileArgs_},
        {"lumenReflectionCompactRaysMain", "LumenReflectionCompactGDFRays", compactGDFRays_},
        {"lumenReflectionSetupGDFArgsMain", "LumenReflectionSetupGDFArgs", setupGDFArgs_},
    };
    for (const auto& [entry, label, kernel] : scheduleEntries) {
        if (auto result = schedule(entry, label, kernel); !result) { return result; }
    }
    if (halfResolution()) {
        scheduleDefines.push_back({"METALLIC_LUMEN_REFLECTION_TRACE_TILE_LIST", "1"});
        const auto result = schedule("lumenReflectionBuildTileListsMain", "LumenReflectionBuildTraceTileLists", buildTraceTileLists_);
        scheduleDefines.pop_back();
        if (!result) { return result; }
    }
    if (optionEnabled("detailTracing")) {
        if (auto result = schedule("lumenReflectionSetupDetailArgsMain", "LumenReflectionSetupDetailArgs", setupDetailArgs_); !result) {
            return result;
        }
        scheduleDefines.push_back({"METALLIC_LUMEN_REFLECTION_COMPACT_DETAIL", "1"});
        if (auto result = schedule("lumenReflectionCompactRaysMain", "LumenReflectionCompactDetailRays", compactDetailRays_); !result) {
            return result;
        }
    }
    auto tiledDefines = traceDefines;
    tiledDefines.push_back({"METALLIC_LUMEN_REFLECTION_TILED_TRACING", "1"});
    auto tiledResolveDefines = tiledDefines;
    if (exportDedicatedReflectionRays_) { tiledResolveDefines.push_back(kExportDedicatedRays); }
    const auto tiled = [&](const char* entry, const char* label, ComputeKernel& kernel,
                           const std::vector<SlangMacroDefine>& defines) {
        return registry.getComputeKernel(*device_,
            {.moduleName = kLumenReflectionShaderModule, .entryPointName = entry,
                .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = defines},
            {.parameters = parameterAbi<LumenReflectionTiledParams>(kLumenReflectionTiledABI), .debugName = label}, kernel, log);
    };
    if (auto result = tiled("lumenReflectionGenerateTiledRaysMain", "LumenReflectionGenerateTiledRays",
            generateTiledRays_, tiledDefines); !result) {
        return result;
    }
    if (hardwareRayTracing_) {
        auto hwTiledDefines = tiledDefines;
        hwTiledDefines.push_back(kHardwareRayTracing);
        const bool hwMaterials = usesHardwareMaterials();
        if (hwMaterials) { hwTiledDefines.push_back(kHardwareRayTracingMaterial); }
        std::vector<const char*> hwCapabilities;
        appendLumenHardwareTraceShaderOptions(*device_, hwTiledDefines, hwCapabilities,
            hardwarePositionFetch_, hardwareAlphaTest_, hitLighting_, hardwareRayTracingBackend_);
        const auto hwAbi = hwMaterials
            ? parameterAbi<LumenReflectionTiledHardwareMaterialParams>(kLumenReflectionTiledHardwareMaterialABI)
            : parameterAbi<LumenReflectionTiledHardwareParams>(kLumenReflectionTiledHardwareABI);
        if (auto result = registry.getComputeKernel(*device_,
                {.moduleName = kLumenReflectionShaderModule, .entryPointName = "lumenReflectionTraceHardwareTiledMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                    .capabilities = hwCapabilities,
                    .macroDefines = hwTiledDefines},
                {.parameters = hwAbi,
                    .debugName = hwMaterials ? "LumenReflectionTraceHardwareMaterialRays" : "LumenReflectionTraceHardwareRays"},
                traceGDFRays_, log); !result) {
            return result;
        }
    } else if (auto result = tiled("lumenReflectionTraceGDFTiledMain", "LumenReflectionTraceGDFRays",
            traceGDFRays_, tiledDefines); !result) {
        return result;
    }
    if (auto result = tiled("lumenReflectionClearTilesMain", "LumenReflectionClearTiles", clearTiles_,
            halfResolution() ? tiledDefines : tiledResolveDefines); !result) {
        return result;
    }
    if (auto result = tiled("lumenReflectionResolveTiledMain", "LumenReflectionResolveTiles", resolve_,
            tiledResolveDefines); !result) {
        return result;
    }
    if (halfResolution()) {
        if (auto result = tiled("lumenReflectionClearResolveTilesMain", "LumenReflectionClearResolveTiles", clearResolveTiles_,
                tiledResolveDefines); !result) {
            return result;
        }
    }
    if (optionEnabled("screenTraces")) {
        if (auto result = tiled("lumenReflectionTraceScreenTiledMain", "LumenReflectionTraceScreenTiles", traceScreenTiles_,
                tiledDefines); !result) {
            return result;
        }
    }
    if (optionEnabled("detailTracing")) {
        return tiled("lumenReflectionTraceDetailTiledMain", "LumenReflectionTraceDetailRays", traceDetailRays_, tiledDefines);
    }
    return {};
}

Result<> LumenReflectionPass::compileFastHardwarePath(const std::vector<SlangMacroDefine>& traceDefines, std::string& log)
{
    auto& registry = ShaderRegistry::instance();
    const auto caps = device_->capabilities();
    std::vector<SlangMacroDefine> scheduleDefines;
    if (halfResolution()) { scheduleDefines.push_back(kDownsample2X); }
    const uint32_t waveOpSize = selectReflectionWaveOpSize(caps);
    scheduleDefines.push_back({"METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE",
        waveOpSize == 64u ? "64" : (waveOpSize == 32u ? "32" : "0")});
    const auto schedule = [&](const char* entry, const char* label, ComputeKernel& kernel) {
        return registry.getComputeKernel(*device_,
            {.moduleName = kScheduleModule, .entryPointName = entry,
                .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = scheduleDefines},
            {.parameters = parameterAbi<LumenReflectionScheduleParams>(kLumenReflectionScheduleABI), .debugName = label},
            kernel, log);
    };
    if (auto r = schedule("lumenReflectionFastInitMain", "LumenReflectionFastInit", fastInit_); !r) { return r; }
    if (auto r = schedule("lumenReflectionClassifyFastMain", "LumenReflectionClassifyFast", classifyFast_); !r) { return r; }
    if (auto r = schedule("lumenReflectionSetupFastArgsMain", "LumenReflectionSetupFastArgs", setupFastArgs_); !r) { return r; }

    const bool fastScreenSplit = optionEnabled("screenTraces");
    auto tiledDefines = traceDefines;
    tiledDefines.push_back({"METALLIC_LUMEN_REFLECTION_TILED_TRACING", "1"});
    auto hwTiledDefines = tiledDefines;
    hwTiledDefines.push_back(kHardwareRayTracing);
    const bool hwMaterials = usesHardwareMaterials();
    if (hwMaterials) { hwTiledDefines.push_back(kHardwareRayTracingMaterial); }
    std::vector<const char*> hwCapabilities;
    appendLumenHardwareTraceShaderOptions(*device_, hwTiledDefines, hwCapabilities,
        hardwarePositionFetch_, hardwareAlphaTest_, hitLighting_, hardwareRayTracingBackend_);
    const auto hwAbi = hwMaterials
        ? parameterAbi<LumenReflectionTiledHardwareMaterialParams>(kLumenReflectionTiledHardwareMaterialABI)
        : parameterAbi<LumenReflectionTiledHardwareParams>(kLumenReflectionTiledHardwareABI);
    if (fastScreenSplit) {
        if (auto r = schedule("lumenReflectionSetupFastHWRTArgsMain", "LumenReflectionSetupFastHWRTArgs", setupFastHwrtArgs_); !r) {
            return r;
        }
        auto fastScreenDefines = tiledDefines;
        fastScreenDefines.push_back({"METALLIC_LUMEN_REFLECTION_FAST_SCREEN_TRACE", "1"});
        fastScreenDefines.push_back({"METALLIC_LUMEN_REFLECTION_WAVE_OP_SIZE",
            waveOpSize == 64u ? "64" : (waveOpSize == 32u ? "32" : "0")});
        if (auto r = registry.getComputeKernel(*device_,
                {.moduleName = kLumenReflectionShaderModule, .entryPointName = "lumenReflectionTraceScreenFastTiledMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                    .macroDefines = fastScreenDefines},
                {.parameters = parameterAbi<LumenReflectionTiledParams>(kLumenReflectionTiledABI),
                    .debugName = "LumenReflectionFastScreenTrace"},
                traceFastScreen_, log); !r) {
            return r;
        }
        if (auto r = registry.getComputeKernel(*device_,
                {.moduleName = kLumenReflectionShaderModule, .entryPointName = "lumenReflectionTraceHardwareFastCompactedMain",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                    .capabilities = hwCapabilities,
                    .macroDefines = hwTiledDefines},
                {.parameters = hwAbi,
                    .debugName = hwMaterials ? "LumenReflectionFastHardwareMaterialCompacted" : "LumenReflectionFastHardwareCompacted"},
                traceFastHwrtCompacted_, log); !r) {
            return r;
        }
    } else if (auto r = registry.getComputeKernel(*device_,
            {.moduleName = kLumenReflectionShaderModule, .entryPointName = "lumenReflectionTraceHardwareFastTiledMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                .capabilities = hwCapabilities,
                .macroDefines = hwTiledDefines},
            {.parameters = hwAbi,
                .debugName = hwMaterials ? "LumenReflectionFastHardwareMaterialTrace" : "LumenReflectionFastHardwareTrace"},
            traceFastHardware_, log); !r) {
        return r;
    }
    return registry.getComputeKernel(*device_,
        {.moduleName = kLumenReflectionShaderModule, .entryPointName = "lumenReflectionResolveTiledMain",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = tiledDefines},
        {.parameters = parameterAbi<LumenReflectionTiledParams>(kLumenReflectionTiledABI),
            .debugName = "LumenReflectionFastResolveTiles"},
        resolve_, log);
}

Result<> LumenReflectionPass::execute(RenderGraphExecutionContext& context)
{
    const auto* world = context.world();
    if (world && !hardwareRayTracing_) {
        const bool physical = world->worldEnvironment().source == environment::EnvironmentSource::PhysicalAtmosphere;
        if (physical ? !optionEnabled("allowPhysicalAtmosphere") : world->environment().enabled) {
            spdlog::error("Lumen Reflection requires skylight disabled or an explicit physical atmosphere opt-in");
            return makeError(Error::Unsupported);
        }
    }
    const auto* view = context.viewConstants();
    if (!view) {
        spdlog::error("Lumen Reflection requires the graph camera");
        return makeError(Error::InvalidArgument);
    }
    uint32_t clipmapCount = 0u;
    if (!hardwareRayTracing_) {
        const auto resolvedClipmaps = lumenGlobalTraceClipmapCount(context);
        if (!resolvedClipmaps) { return makeError(Error::InvalidArgument); }
        clipmapCount = *resolvedClipmaps;
    }
    const auto& output = context.outputTexture("bilateralReflections").desc();
    const auto* scene = (context.preparedScene() && context.preparedScene()->sourceScene)
        ? context.preparedScene()->sourceScene
        : (world ? world->scene() : context.runtimeScene());
    const auto* globalHistory = context.historyResources();
    const bool dynamic = optionEnabled("dynamicReprojection");
    const bool screenTraces = optionEnabled("screenTraces");
    const bool half = halfResolution();
    const auto environment = resolveWorldEnvironment(context.runtimeScene(), world);
    const ShaderLumenHeightFogParams heightFogParams = packLumenHeightFogParams(environment, heightFog_);
    const uint64_t reprojectionRevision = globalHistory
        ? (dynamic ? globalHistory->motionReprojectionInvalidationRevision() :
            globalHistory->sunLightingReprojectionInvalidationRevision())
        : 0;
    const LumenReflectionHistoryContent content{
        .reprojectionRevision = reprojectionRevision,
        .sceneIdentity = scene ? scene->resourceIdentity() : 0,
        .sceneLifetimeRevision = dynamic && scene ? scene->sceneGraph().lifetimeRevision() : 0,
        .sceneStructuralRevision = dynamic && scene ? scene->sceneGraph().structuralRevision() : 0,
        .sceneContentRevision = scene ? scene->contentRevision() : 0,
        .geometryTransformRevision = !dynamic && scene ? scene->geometryTransformRevision() : 0,
        .visibilityRevision = scene ? scene->visibilityRevision() : 0,
        .nonSunLightingRevision = world ? world->nonSunLightingRevision() : 0,
        .environmentRevision = world ? world->environmentRevision() : 0,
        .width = output.width,
        .height = output.height,
        .cameraCutSerial = view->frame[3],
        .heightFog = lumenHeightFogHistoryKey(heightFogParams),
    };
    const uint64_t frameIndex = context.frameIndex();
    const float sunIrradianceMax = world ? world->sunIrradianceMax() : 0.0f;
    history_.beginFrame(frameIndex);
    const bool historyReset = lastContent_ != content || lastFrame_ + 1 != frameIndex || view->frame[1] == 0 ||
        lumenGlobalSunLightingChanged(previousSunIrradianceMax_, sunIrradianceMax);
    if (historyReset) {
        history_.invalidateAll();
    }
    const float globalLightingFastUpdate = celestialMotion_.update(
        sampleLumenCelestialMotion(environment, sunIrradianceMax), !historyReset);
    for (size_t index = 0; index < kHistoryNames.size(); ++index) {
        const TextureDesc desc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
            .format = kHistoryFormats[index],
            .width = content.width,
            .height = content.height,
            .depth = 1,
            .mipCount = 1,
            .layerCount = 1,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = optionEnabled("asyncCompute") ? QueueAccessBits::Graphics | QueueAccessBits::Compute : QueueAccessBits::Graphics,
        };
        auto result = history_.ensureTexture(kHistoryNames[index], desc, TextureViewDesc{.format = desc.format});
        if (!result) {
            spdlog::error("LumenReflectionPass failed to ensure history texture '{}' ({}x{}): {}",
                kHistoryNames[index], content.width, content.height, resultToString(result));
            return result;
        }
    }
    const auto currentLighting = history_.texture(kHistoryNames[0], HistorySlot::Current);
    const auto currentDepth = history_.texture(kHistoryNames[1], HistorySlot::Current);
    const auto currentAge = history_.texture(kHistoryNames[2], HistorySlot::Current);
    const auto previousLighting = history_.texture(kHistoryNames[0], HistorySlot::Previous);
    const auto previousDepth = history_.texture(kHistoryNames[1], HistorySlot::Previous);
    const auto previousAge = history_.texture(kHistoryNames[2], HistorySlot::Previous);
    const bool historyValid = previousLighting.valid && previousDepth.valid && previousAge.valid;

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    auto& commands = context.commandBuffer();
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
    const auto sampled = [&](const char* name) { return writer.sampledImageHandle(context.inputTexture(name).view()); };
    const auto sampledOutput = [&](const char* name) { return writer.sampledImageHandle(context.outputTexture(name).view()); };
    const auto storage = [&](const char* name) { return writer.storageImageHandle(context.outputTexture(name).view()); };
    std::optional<ShaderLumenHardwareTraceBindings> hwScene;
    std::optional<ShaderLumenHardwareMaterialBindings> hwMaterial;
    LumenSkyParameters sky{};
    if (hardwareRayTracing_) {
        auto boundHw = bindLumenHardwareTrace(context, writer, 0.05f, 0.01f, 0.10f, hardwareBindingMode_);
        if (!boundHw) { return makeError(boundHw.error()); }
        hwScene.emplace(*boundHw);
        if (context.resources<EnvironmentResourceSet>() != nullptr) {
            sky = bindLumenSky(context, writer);
        }
        if (usesHardwareMaterials()) {
            auto boundMat = bindLumenHardwareMaterial(context, writer, &sky, hardwareBindingMode_);
            if (!boundMat) { return makeError(boundMat.error()); }
            hwMaterial.emplace(*boundMat);
        }
    }
    const auto posInput = context.inputTexture("position");
    const auto depthInput = context.inputTexture("sceneDepth");
    if (!posInput.valid() && !depthInput.valid()) {
        spdlog::error("LumenReflectionPass requires either position or sceneDepth input");
        return makeError(Error::InvalidArgument);
    }
    const bool useSceneDepth = !posInput.valid();
    const auto prevPosInput = dynamic ? context.inputTexture("previousPosition") : decltype(posInput){};
    const auto motionInput = dynamic ? context.inputTexture("motionVectors") : decltype(posInput){};
    if (dynamic && !prevPosInput.valid() && !motionInput.valid()) {
        spdlog::error("LumenReflectionPass dynamicReprojection requires either previousPosition or motionVectors input");
        return makeError(Error::InvalidArgument);
    }
    const bool useMotionVectors = dynamic && !prevPosInput.valid();
    const char* const posResourceName = useSceneDepth ? "sceneDepth" : "position";
    const char* const prevPosResourceName = useMotionVectors ? "motionVectors" : "previousPosition";
    const uint32_t fastFrameGen = static_cast<uint32_t>((frameIndex & 0x7fffffffu) + 1u);

    const ShaderSampledImage normalSampled = sampled("normal");
    const ShaderSampledImage posSampled = useSceneDepth ? normalSampled : writer.sampledImageHandle(posInput.view());
    const ShaderSampledImage sceneDepthSampled = depthInput.valid()
        ? writer.sampledImageHandle(depthInput.view()) : ShaderSampledImage{};
    const ShaderSampledImage motionVectorsSampled = useMotionVectors
        ? writer.sampledImageHandle(motionInput.view()) : ShaderSampledImage{};
    const ShaderStorageImage reflectionsStorage = storage("reflections");
    const ShaderStorageImage resolvedReflectionsStorage = storage("resolvedReflections");
    const ShaderSampledImage rayHitDistanceSampled = sampledOutput("rayHitDistance");

    LumenReflectionParams parameters{
        .scene = hardwareRayTracing_ ? ShaderLumenGlobalTraceBindings{} : bindLumenGlobalTrace(context, writer),
        .position = posSampled,
        .normal = normalSampled,
        .specular = sampled("specular"),
        .blueNoise = writer.sampledImageHandle(blueNoise_.get()),
        .outputReflections = reflectionsStorage,
        .trace = fastHardwarePath_ ? reflectionsStorage : storage("trace"),
        .maxRayIntensity = maxRayIntensity_,
        .reflections = sampledOutput("reflections"),
        .camera = view->current,
        .width = output.width,
        .height = output.height,
        .clipmapCount = clipmapCount,
        .frameIndex = view->frame[0],
        .maxTraceDistance = maxTraceDistance_,
        .maxRoughness = maxRoughness_,
        .outputRayData = storage("rayData"),
        .outputRayHitDistance = storage("rayHitDistance"),
        .outputResolvedReflections = resolvedReflectionsStorage,
        .outputResolvedHitDistance = fastHardwarePath_ ? ShaderStorageImage{} : storage("resolvedHitDistance"),
        .rayData = sampledOutput("rayData"),
        .rayHitDistance = rayHitDistanceSampled,
        .bilateralReflections = sampledOutput("bilateralReflections"),
        .outputTraceDepth = (half && !fastHardwarePath_) ? storage("traceDepth") : ShaderStorageImage{},
        .traceDepth = (half && !fastHardwarePath_) ? sampledOutput("traceDepth") : rayHitDistanceSampled,
        .heightFog = heightFogParams,
        .outputDedicatedReflectionRays = exportDedicatedReflectionRays_ ? storage("dedicatedReflectionRays") : ShaderStorageImage{},
        .sceneDepth = sceneDepthSampled,
        .hasSceneDepth = depthInput.valid() ? 1u : 0u,
        .padding2 = 0,
        .currentJitter = {view->jitter[0], view->jitter[1]},
        .fastFlags = (useSceneDepth ? kReflectionFlagUseSceneDepth : 0u) |
            (fastHardwarePath_ ? kReflectionFlagFastPath : 0u),
        .frameGen = fastFrameGen,
    };
    bool screenHistoryFromGraph = false;
    bool screenHistoryWired = false;
    bool screenSceneDepthBound = depthInput.valid();
    HistoryTextureRef graphScreenDepth{}, graphScreenColor{};
    if (screenTraces) {
        const ShaderSampledImage hzbHandle = sampled("closestHZB");
        const auto wiredPrevDepth = context.inputTexture("previousDepth");
        const auto wiredPrevColor = context.inputTexture("previousColor");
        ShaderSampledImage screenPrevDepth = hzbHandle;
        ShaderSampledImage screenPrevColor = parameters.position;
        if (wiredPrevDepth.valid() && wiredPrevColor.valid()) {
            screenPrevDepth = writer.sampledImageHandle(wiredPrevDepth.view());
            screenPrevColor = writer.sampledImageHandle(wiredPrevColor.view());
            screenHistoryWired = true;
        } else if (hasScreenTraceHistoryProducer_) {
            auto& graphHistory = context.graphHistoryResources();
            graphScreenDepth = graphHistory.texture(screenTraceHistoryNames_[0], HistorySlot::Previous);
            graphScreenColor = graphHistory.texture(screenTraceHistoryNames_[1], HistorySlot::Previous);
            if (graphScreenDepth.valid && graphScreenColor.valid &&
                graphScreenDepth.desc->width == output.width && graphScreenDepth.desc->height == output.height &&
                graphScreenColor.desc->width == output.width && graphScreenColor.desc->height == output.height) {
                screenPrevDepth = writer.sampledImageHandle(graphScreenDepth.view);
                screenPrevColor = writer.sampledImageHandle(graphScreenColor.view);
                screenHistoryFromGraph = true;
            }
        } else {
            spdlog::error("LumenReflectionPass screenTraces requires previousDepth/previousColor edges or screenTraceHistoryProducer");
            return makeError(Error::InvalidArgument);
        }
        parameters.screen = {hzbHandle, screenPrevDepth, screenPrevColor,
            writer.buffer(context.inputBuffer("traceView").buffer())};
        if (!depthInput.valid()) {
            parameters.sceneDepth = hzbHandle;
        }
    }
    std::optional<LumenMeshSDFGrid::Frame> meshGridFrame;
    if (optionEnabled("detailTracing")) {
        auto grid = meshGrid_.prepare(context, writer, meshFields_, meshSDFTraceDistance_, kLumenCardTraceEndDistance);
        if (!grid) { return makeError(grid.error()); }
        meshGridFrame.emplace(std::move(*grid));
        parameters.detail = meshGridFrame->bindings;
    }
    std::optional<EncodedParameters> encoded;
    if (!optionEnabled("classifiedTracing")) {
        const auto enc = writer.encode(parameters, kLumenReflectionABI);
        if (!enc) { return makeError(enc.error()); }
        encoded.emplace(*enc);
    }
    std::optional<EncodedParameters> encodedHardwareTrace;
    if (hardwareRayTracing_ && !optionEnabled("classifiedTracing")) {
        const auto encodedHw = hwMaterial
            ? writer.encode(LumenReflectionHardwareMaterialParams{
                    *hwScene, sky, *hwMaterial, hitLightingRoughnessThreshold_, 0u, 0u, 0u, parameters},
                kLumenReflectionHardwareMaterialABI)
            : writer.encode(LumenReflectionHardwareParams{*hwScene, sky, parameters},
                kLumenReflectionHardwareABI);
        if (!encodedHw) { return makeError(encodedHw.error()); }
        encodedHardwareTrace.emplace(*encodedHw);
    }

    const auto resolvedReflections = sampledOutput("resolvedReflections");
    const auto resolvedHitDistance = fastHardwarePath_ ? rayHitDistanceSampled : sampledOutput("resolvedHitDistance");
    const ShaderBuffer tileMaskBuf = optionEnabled("classifiedTracing")
        ? writer.buffer(context.outputBuffer("reflectionTileMask").buffer())
        : ShaderBuffer{};
    const LumenReflectionTemporalParams temporalParams{
        .position = parameters.position,
        .normal = parameters.normal,
        .specular = parameters.specular,
        .previousPosition = (dynamic && !useMotionVectors) ? writer.sampledImageHandle(prevPosInput.view()) : parameters.position,
        .resolvedReflections = resolvedReflections,
        .resolvedHitDistance = resolvedHitDistance,
        .previousLighting = historyValid ? writer.sampledImageHandle(previousLighting.view) : resolvedReflections,
        .previousDepth = historyValid ? writer.sampledImageHandle(previousDepth.view) : resolvedHitDistance,
        .previousAge = historyValid ? writer.sampledImageHandle(previousAge.view) : resolvedHitDistance,
        .temporalReflections = fastHardwarePath_ ? ShaderStorageImage{} : storage("temporalReflections"),
        .temporalState = fastHardwarePath_ ? ShaderStorageImage{} : storage("temporalState"),
        .currentLighting = writer.storageImageHandle(currentLighting.view),
        .currentDepth = writer.storageImageHandle(currentDepth.view),
        .currentAge = writer.storageImageHandle(currentAge.view),
        .width = parameters.width,
        .height = parameters.height,
        .currentCamera = view->current,
        .previousCamera = view->previous,
        .historyValid = historyValid,
        .dynamicReprojection = dynamic,
        .frameIndex = parameters.frameIndex,
        .globalLightingFastUpdate = globalLightingFastUpdate,
        .sceneDepth = parameters.sceneDepth,
        .motionVectors = motionVectorsSampled,
        .currentJitter = {view->jitter[0], view->jitter[1]},
        .previousJitter = {view->jitter[2], view->jitter[3]},
        .fastFlags = (useSceneDepth ? kReflectionTemporalUseSceneDepth : 0u) |
            (useMotionVectors ? kReflectionTemporalUseMotionVectors : 0u) |
            (fastHardwarePath_ ? kReflectionTemporalFastPath : 0u),
        .tileMask = tileMaskBuf,
    };
    const LumenReflectionBilateralParams bilateralParams{
        .camera = parameters.camera,
        .position = parameters.position,
        .normal = parameters.normal,
        .specular = parameters.specular,
        .temporalReflections = fastHardwarePath_ ? resolvedReflections : sampledOutput("temporalReflections"),
        .currentLighting = writer.sampledImageHandle(currentLighting.view),
        .currentAge = writer.sampledImageHandle(currentAge.view),
        .bilateralReflections = storage("bilateralReflections"),
        .width = parameters.width,
        .height = parameters.height,
        .frameIndex = parameters.frameIndex,
        .blueNoise = parameters.blueNoise,
        .globalLightingFastUpdate = globalLightingFastUpdate,
        .currentJitter = {view->jitter[0], view->jitter[1]},
        .sceneDepth = parameters.sceneDepth,
        .maxRoughness = maxRoughness_,
        .fastFlags = (useSceneDepth ? kReflectionBilateralUseSceneDepth : 0u) |
            (fastHardwarePath_ ? kReflectionBilateralFastPath : 0u),
        .biPad0 = 0u,
        .biPad1 = 0u,
        .biPad2 = 0u,
    };
    const bool classified = optionEnabled("classifiedTracing");
    std::optional<EncodedParameters> encodedTemporal;
    std::optional<EncodedParameters> encodedBilateral;
    if (!classified) {
        const auto encT = writer.encode(temporalParams, kLumenReflectionTemporalABI);
        if (!encT) { return makeError(encT.error()); }
        encodedTemporal.emplace(*encT);
        const auto encB = writer.encode(bilateralParams, kLumenReflectionBilateralABI);
        if (!encB) { return makeError(encB.error()); }
        encodedBilateral.emplace(*encB);
    }

    const bool traceOnly = optionEnabled("traceOnly");
    const bool roughSpecular = optionEnabled("roughSpecular");
    std::optional<EncodedParameters> encodedComposite;
    if (!traceOnly) {
        const auto encodedComp = encodeComposite(context, writer, parameters.bilateralReflections, roughSpecular, maxRoughness_, preExposedHdr_);
        if (!encodedComp) { return makeError(encodedComp.error()); }
        encodedComposite.emplace(*encodedComp);
    }

    using Access = RenderGraphResourceAccess;
    std::vector<RenderGraphStageUse> traceUses{
        {posResourceName, Access::TextureSampleRead}, {"normal", Access::TextureSampleRead},
        {"specular", Access::TextureSampleRead},
        {"cards", Access::BufferStorageRead}, {"cardScene", Access::BufferStorageRead},
        {"cardDepth", Access::TextureSampleRead}, {"cardLighting", Access::TextureSampleRead},
        {"reflections", Access::TextureStorageWrite},
        {"rayData", Access::TextureStorageWrite}, {"rayHitDistance", Access::TextureStorageWrite},
    };
    if (!fastHardwarePath_) {
        traceUses.push_back({"trace", Access::TextureStorageWrite});
    }
    if (hardwareRayTracing_) {
        traceUses.push_back({"accelerationStructure", Access::AccelerationStructureShaderRead});
    } else {
        traceUses.insert(traceUses.end(), {
            {"pageTable", Access::TextureSampleRead}, {"pageAtlas", Access::TextureSampleRead},
            {"coarseMip", Access::TextureSampleRead}, {"domain", Access::BufferStorageRead},
            {"objectGrid", Access::BufferStorageRead}, {"objectGridScene", Access::BufferStorageRead},
        });
    }
    if (screenTraces) {
        traceUses.insert(traceUses.end(), {{"closestHZB", Access::TextureSampleRead},
            {"traceView", Access::BufferStorageRead}});
        if (screenHistoryWired) {
            traceUses.insert(traceUses.end(), {{"previousDepth", Access::TextureSampleRead},
                {"previousColor", Access::TextureSampleRead}});
        } else if (screenHistoryFromGraph) {
            traceUses.insert(traceUses.end(), {{"historyScreenDepth", Access::TextureSampleRead},
                {"historyScreenColor", Access::TextureSampleRead}});
        }
        if (screenSceneDepthBound && !useSceneDepth) {
            traceUses.push_back({"sceneDepth", Access::TextureSampleRead});
        }
    }
    std::vector<RenderGraphStageUse> resolveUses{
        {posResourceName, Access::TextureSampleRead}, {"normal", Access::TextureSampleRead},
        {"specular", Access::TextureSampleRead}, {"reflections", Access::TextureSampleRead},
        {"rayData", Access::TextureSampleRead}, {"rayHitDistance", Access::TextureSampleRead},
        {"resolvedReflections", Access::TextureStorageWrite},
    };
    if (!fastHardwarePath_) {
        resolveUses.push_back({"resolvedHitDistance", Access::TextureStorageWrite});
    }
    if (exportDedicatedReflectionRays_) {
        resolveUses.push_back({"dedicatedReflectionRays", Access::TextureStorageWrite});
    }
    std::vector<RenderGraphStageUse> temporalUses{
        {posResourceName, Access::TextureSampleRead}, {"normal", Access::TextureSampleRead},
        {"specular", Access::TextureSampleRead}, {"resolvedReflections", Access::TextureSampleRead},
        {"currentLighting", Access::TextureStorageWrite},
        {"currentDepth", Access::TextureStorageWrite}, {"currentAge", Access::TextureStorageWrite},
    };
    if (!fastHardwarePath_) {
        temporalUses.insert(temporalUses.end(), {
            {"resolvedHitDistance", Access::TextureSampleRead},
            {"temporalReflections", Access::TextureStorageWrite},
            {"temporalState", Access::TextureStorageWrite},
        });
    } else {
        temporalUses.push_back({"reflectionTileMask", Access::BufferStorageRead});
    }
    if (dynamic) { temporalUses.push_back({prevPosResourceName, Access::TextureSampleRead}); }
    const auto import = [](std::string_view name, const HistoryTextureRef& texture) {
        return RenderGraphTextureImport{name, texture.texture, texture.view, texture.state, ResourceState::ShaderRead};
    };
    std::vector<RenderGraphTextureImport> textures{
        import("currentLighting", currentLighting), import("currentDepth", currentDepth), import("currentAge", currentAge),
    };
    if (historyValid) {
        temporalUses.insert(temporalUses.end(), {{"previousLighting", Access::TextureSampleRead},
            {"previousReflectionDepth", Access::TextureSampleRead}, {"previousAge", Access::TextureSampleRead}});
        textures.insert(textures.end(), {import("previousLighting", previousLighting), import("previousReflectionDepth", previousDepth),
            import("previousAge", previousAge)});
    }
    if (screenHistoryFromGraph) {
        textures.insert(textures.end(), {
            import("historyScreenDepth", graphScreenDepth),
            import("historyScreenColor", graphScreenColor),
        });
    }
    std::vector<RenderGraphStageUse> bilateralUses{
        {posResourceName, Access::TextureSampleRead}, {"normal", Access::TextureSampleRead},
        {"specular", Access::TextureSampleRead},
        {"currentLighting", Access::TextureSampleRead}, {"currentAge", Access::TextureSampleRead},
        {"bilateralReflections", Access::TextureStorageWrite},
    };
    if (!fastHardwarePath_) {
        bilateralUses.push_back({"temporalReflections", Access::TextureSampleRead});
    }
    const RenderGraphStageUse compositeUses[]{
        {"sceneColor", Access::TextureSampleRead}, {"bilateralReflections", Access::TextureSampleRead},
        {"specular", Access::TextureSampleRead}, {"color", Access::TextureStorageWrite},
        {"position", Access::TextureSampleRead}, {"roughSpecular", Access::TextureSampleRead},
    };
    const uint32_t groupsX = reflectionTileCount(parameters.width);
    const uint32_t groupsY = reflectionTileCount(parameters.height);
    std::vector<RenderGraphStage> stages;
    const auto executeWithDenoising = [&] {
        stages.insert(stages.end(), {
            {"Reproject and accumulate reflections", temporalUses, [&](CommandBuffer& cmd) {
                return temporal_.dispatch(cmd, *encodedTemporal, groupsX, groupsY);
            }},
            {"Bilateral filter reflections", bilateralUses, [&](CommandBuffer& cmd) {
                return bilateral_.dispatch(cmd, *encodedBilateral, groupsX, groupsY);
            }},
        });
        if (encodedComposite) {
            stages.push_back({"Composite reflections", std::span(compositeUses).first(roughSpecular ? 6u : 4u), [&](CommandBuffer& cmd) {
                return composite_.dispatch(cmd, *encodedComposite, groupsX, groupsY);
            }});
        }
        return context.executeStages(stages, {}, textures);
    };
    Result<> result;
    if (fastHardwarePath_) {
        const auto work = [&](const char* name) { return writer.buffer(context.outputBuffer(name).buffer()); };
        const uint32_t traceTilesX = (groupsX + 1u) / 2u;
        const uint32_t traceTilesY = (groupsY + 1u) / 2u;
        const uint32_t requiredFastWords = 3u + (half ? (traceTilesX * traceTilesY) : 0u);
        if (auto r = ensureFastStateBuffer(requiredFastWords); !r) {
            spdlog::error("LumenReflectionPass fastHardwarePath ensureFastStateBuffer({}) failed: {}",
                requiredFastWords, resultToString(r));
            return r;
        }
        const auto& fastBuf = fastState_;
        if (auto r = commands.retainResource(fastBuf); !r) {
            spdlog::error("LumenReflectionPass fastHardwarePath retainResource(fastState) failed: {}", resultToString(r));
            return r;
        }
        auto fastCtrl = fastStateControl_;
        const bool previousFastZeroed = fastCtrl->zeroed;
        RenderFrameContext* fastFrame = RenderFrameContext::from(commands);
        const GPUCompletionPoint fastCompletion = fastFrame != nullptr ? fastFrame->completion() : GPUCompletionPoint{};
        if (fastCompletion.valid() &&
            fastCtrl->lastAcceptedCompletion.valid() &&
            fastCtrl->lastAcceptedCompletion.isSubmitted() &&
            !fastCtrl->lastAcceptedCompletion.isCancelled() &&
            !fastCtrl->lastAcceptedCompletion.isComplete() &&
            !fastCtrl->lastAcceptedCompletion.sameSubmission(fastCompletion)) {
            if (auto r = addCommandDependency(commands, fastCtrl->lastAcceptedCompletion); !r) {
                spdlog::error("LumenReflectionPass fastHardwarePath addCommandDependency failed: {}", resultToString(r));
                return r;
            }
        }
        auto fastTx = std::make_shared<SubmissionTransaction>(
            [fastCtrl, fastCompletion]() {
                if (fastCompletion.valid()) { fastCtrl->lastAcceptedCompletion = fastCompletion; }
            },
            [fastCtrl, previousFastZeroed]() {
                fastCtrl->zeroed = previousFastZeroed;
            });
        if (auto r = commands.addSubmissionTransaction(fastTx); !r) {
            spdlog::error("LumenReflectionPass fastHardwarePath addSubmissionTransaction failed: {}", resultToString(r));
            return r;
        }
        const bool needFastInit = !previousFastZeroed || fastFrameGen == 1u;
        auto fastSlice = fastBuf->slice();
        if (!fastSlice) {
            spdlog::error("LumenReflectionPass fastHardwarePath fastState slice failed: {}", resultToString(fastSlice));
            return makeError(fastSlice.error());
        }
        std::vector<RenderGraphBufferImport> bufferImports{
            {"reflectionFastState", *fastSlice, Access::BufferStorageReadWrite},
        };
        const ShaderBuffer fastStateHandle = writer.buffer(fastBuf.get());
        const char* traceActiveName = half ? "reflectionTraceActiveTiles" : "reflectionActiveTiles";
        const ShaderBuffer traceActiveHandle = work(traceActiveName);
        const ShaderBuffer workCountsHandle = work("reflectionWorkCounts");
        const ShaderBuffer rayListHandle = screenTraces ? work("reflectionRayList") : ShaderBuffer{};

        const auto fastSchedule = writer.encode(LumenReflectionScheduleParams{
            .position = parameters.position,
            .specular = parameters.specular,
            .rayData = parameters.rayData,
            .rayHitDistance = parameters.rayHitDistance,
            .trace = ShaderSampledImage{},
            .tileMask = tileMaskBuf,
            .activeTiles = work("reflectionActiveTiles"),
            .clearTiles = ShaderBuffer{},
            .workCounts = workCountsHandle,
            .rayList = rayListHandle,
            .indirectArgs = work("reflectionDispatchArgs"),
            .width = parameters.width,
            .height = parameters.height,
            .maxDispatchX = kReflectionMaxDispatchX,
            .maxRoughness = parameters.maxRoughness,
            .meshSDFTraceDistance = meshSDFTraceDistance_,
            .cardTraceEndDistance = kLumenCardTraceEndDistance,
            .maxTraceDistance = parameters.maxTraceDistance,
            .traceDepth = parameters.traceDepth,
            .sceneDepth = parameters.sceneDepth,
            .useSceneDepth = useSceneDepth ? 1u : 0u,
            .frameGen = fastFrameGen,
            .fastStateWords = fastStateWords_,
            .fastState = fastStateHandle,
            .traceActiveTiles = traceActiveHandle,
            .outputBilateralReflections = bilateralParams.bilateralReflections,
            .outputCurrentLighting = temporalParams.currentLighting,
            .outputCurrentDepth = temporalParams.currentDepth,
        }, kLumenReflectionScheduleABI);
        if (!fastSchedule) {
            spdlog::error("LumenReflectionPass fastHardwarePath encode(fastSchedule) failed: {}", resultToString(fastSchedule));
            return makeError(fastSchedule.error());
        }

        const LumenReflectionTiledParams resolveTiledParams{
            parameters, work("reflectionActiveTiles"), ShaderBuffer{}, workCountsHandle, ShaderBuffer{},
            kReflectionMaxDispatchX, ShaderStorageImage{}, ShaderStorageImage{},
            temporalParams.currentLighting, temporalParams.currentDepth, temporalParams.currentAge,
            bilateralParams.bilateralReflections, half ? fastStateHandle : tileMaskBuf,
        };
        const auto encodedResolveTiled = writer.encode(resolveTiledParams, kLumenReflectionTiledABI);
        if (!encodedResolveTiled) { return makeError(encodedResolveTiled.error()); }

        const LumenReflectionTiledParams traceTiledParams{
            parameters, traceActiveHandle, ShaderBuffer{}, workCountsHandle, rayListHandle,
            kReflectionMaxDispatchX, ShaderStorageImage{}, ShaderStorageImage{},
            temporalParams.currentLighting, temporalParams.currentDepth, temporalParams.currentAge,
            bilateralParams.bilateralReflections, fastStateHandle,
        };
        std::optional<EncodedParameters> encodedFastScreen;
        if (screenTraces) {
            const auto encScreen = writer.encode(traceTiledParams, kLumenReflectionTiledABI);
            if (!encScreen) { return makeError(encScreen.error()); }
            encodedFastScreen.emplace(*encScreen);
        }
        const auto encodedFastHw = hwMaterial
            ? writer.encode(LumenReflectionTiledHardwareMaterialParams{
                    *hwScene, sky, *hwMaterial, hitLightingRoughnessThreshold_, 0u, 0u, 0u, traceTiledParams},
                kLumenReflectionTiledHardwareMaterialABI)
            : writer.encode(LumenReflectionTiledHardwareParams{*hwScene, sky, traceTiledParams},
                kLumenReflectionTiledHardwareABI);
        if (!encodedFastHw) { return makeError(encodedFastHw.error()); }

        const auto encodedTemporalTiled = writer.encode(LumenReflectionTemporalTiledParams{
            temporalParams, work("reflectionActiveTiles"), workCountsHandle, kReflectionMaxDispatchX, 0u,
        }, kLumenReflectionTemporalTiledABI);
        if (!encodedTemporalTiled) { return makeError(encodedTemporalTiled.error()); }
        const auto encodedBilateralTiled = writer.encode(LumenReflectionBilateralTiledParams{
            bilateralParams, work("reflectionActiveTiles"), workCountsHandle, kReflectionMaxDispatchX, 0u,
        }, kLumenReflectionBilateralTiledABI);
        if (!encodedBilateralTiled) { return makeError(encodedBilateralTiled.error()); }

        const auto indirectFast = [&](ComputeKernel& kernel, const EncodedParameters& args, uint32_t slotIndex,
                                      CommandBuffer& cmd) -> Result<> {
            const auto dispatch = context.outputBuffer("reflectionDispatchArgs").buffer()->slice(
                {slotIndex * kReflectionDispatchBytes, kReflectionDispatchBytes});
            if (!dispatch) { return makeError(dispatch.error()); }
            return kernel.dispatchIndirect(cmd, args, *dispatch);
        };

        constexpr Access read = Access::BufferStorageRead;
        constexpr Access write = Access::BufferStorageWrite;
        constexpr Access readWrite = Access::BufferStorageReadWrite;
        constexpr Access sample = Access::TextureSampleRead;
        constexpr Access store = Access::TextureStorageWrite;
        constexpr RenderGraphStageUse dispatchArgsUse{"reflectionDispatchArgs", Access::BufferIndirectRead};
        constexpr RenderGraphStageUse workCountsUse{"reflectionWorkCounts", read};
        constexpr RenderGraphStageUse activeTilesUse{"reflectionActiveTiles", read};

        std::vector<RenderGraphStageUse> initFastUses{{"reflectionFastState", write}};
        if (needFastInit) {
            const uint32_t initGroups = (fastStateWords_ + 63u) / 64u;
            stages.push_back({"Initialize fast reflection state", initFastUses,
                [this, encodedInit = *fastSchedule, initGroups](CommandBuffer& cmd) {
                    return fastInit_.dispatch(cmd, encodedInit, initGroups, 1u);
                }});
        }

        std::vector<RenderGraphStageUse> classifyUses{
            {posResourceName, sample}, {"specular", sample},
            {"reflectionTileMask", write}, {"reflectionFastState", readWrite},
            {"reflectionActiveTiles", write},
            {"bilateralReflections", store}, {"currentLighting", store}, {"currentDepth", store},
        };
        if (half) { classifyUses.push_back({"reflectionTraceActiveTiles", write}); }

        const RenderGraphStageUse setupFastUses[]{
            {"reflectionFastState", readWrite},
            {"reflectionWorkCounts", write},
            {"reflectionDispatchArgs", write},
        };

        std::vector<RenderGraphStageUse> fastResolveUses(resolveUses.begin(), resolveUses.end());
        fastResolveUses.insert(fastResolveUses.end(), {
            dispatchArgsUse, workCountsUse, activeTilesUse,
            {half ? "reflectionFastState" : "reflectionTileMask", read},
        });

        std::vector<RenderGraphStageUse> fastTemporalUses(temporalUses.begin(), temporalUses.end());
        fastTemporalUses.insert(fastTemporalUses.end(), {dispatchArgsUse, workCountsUse, activeTilesUse});

        std::vector<RenderGraphStageUse> fastBilateralUses(bilateralUses.begin(), bilateralUses.end());
        fastBilateralUses.insert(fastBilateralUses.end(), {dispatchArgsUse, workCountsUse, activeTilesUse});

        stages.insert(stages.end(), {
            {"Classify reflection tiles and clear inactive outputs", classifyUses,
                [&](CommandBuffer& cmd) { return classifyFast_.dispatch(cmd, *fastSchedule, groupsX, groupsY); }},
            {"Set up fast reflection dispatches", setupFastUses,
                [&](CommandBuffer& cmd) { return setupFastArgs_.dispatch(cmd, *fastSchedule, 1u, 1u); }},
        });
        if (screenTraces) {
            std::vector<RenderGraphStageUse> fastScreenUses{
                dispatchArgsUse, workCountsUse, {traceActiveName, read},
                {posResourceName, sample}, {"normal", sample}, {"specular", sample},
                {"closestHZB", sample}, {"traceView", read},
                {"reflectionFastState", readWrite}, {"reflectionRayList", write},
                {"reflections", store}, {"rayData", store}, {"rayHitDistance", store},
            };
            if (screenHistoryWired) {
                fastScreenUses.insert(fastScreenUses.end(), {{"previousDepth", sample}, {"previousColor", sample}});
            } else if (screenHistoryFromGraph) {
                fastScreenUses.insert(fastScreenUses.end(), {{"historyScreenDepth", sample}, {"historyScreenColor", sample}});
            }
            if (screenSceneDepthBound && !useSceneDepth) {
                fastScreenUses.push_back({"sceneDepth", sample});
            }
            const RenderGraphStageUse setupFastHwrtUses[]{
                {"reflectionFastState", readWrite},
                {"reflectionWorkCounts", write},
                {"reflectionDispatchArgs", write},
            };
            const RenderGraphStageUse fastHwrtUses[]{
                dispatchArgsUse, workCountsUse, {"reflectionRayList", read},
                {posResourceName, sample}, {"normal", sample}, {"specular", sample}, {"rayData", sample},
                {"cards", read}, {"cardScene", read}, {"cardDepth", sample}, {"cardLighting", sample},
                {"accelerationStructure", Access::AccelerationStructureShaderRead},
                {"reflections", store}, {"rayHitDistance", Access::TextureStorageReadWrite},
            };
            stages.insert(stages.end(), {
                {"Generate and screen-trace active reflection tiles", fastScreenUses,
                    [&](CommandBuffer& cmd) { return indirectFast(traceFastScreen_, *encodedFastScreen, 1u, cmd); }},
                {"Set up fast reflection HWRT dispatch", setupFastHwrtUses,
                    [&](CommandBuffer& cmd) { return setupFastHwrtArgs_.dispatch(cmd, *fastSchedule, 1u, 1u); }},
                {"Trace compacted reflections through HWRT", fastHwrtUses,
                    [&](CommandBuffer& cmd) { return indirectFast(traceFastHwrtCompacted_, *encodedFastHw, 2u, cmd); }},
            });
        } else {
            std::vector<RenderGraphStageUse> fastTraceUses(traceUses.begin(), traceUses.end());
            fastTraceUses.insert(fastTraceUses.end(), {dispatchArgsUse, workCountsUse, {traceActiveName, read}});
            stages.push_back({"Trace active reflection tiles (HWRT)", fastTraceUses,
                [&](CommandBuffer& cmd) { return indirectFast(traceFastHardware_, *encodedFastHw, 1u, cmd); }});
        }
        stages.insert(stages.end(), {
            {"Resolve active reflection tiles", fastResolveUses,
                [&](CommandBuffer& cmd) { return indirectFast(resolve_, *encodedResolveTiled, 0u, cmd); }},
            {"Reproject and accumulate reflections", fastTemporalUses,
                [&](CommandBuffer& cmd) { return indirectFast(temporal_, *encodedTemporalTiled, 0u, cmd); }},
            {"Bilateral filter reflections", fastBilateralUses,
                [&](CommandBuffer& cmd) { return indirectFast(bilateral_, *encodedBilateralTiled, 0u, cmd); }},
        });
        result = context.executeStages(stages, bufferImports, textures);
        if (!result) {
            spdlog::error("LumenReflectionPass fastHardwarePath executeStages failed (stages={}, historyValid={}, screenHistoryFromGraph={}, needFastInit={}): {}",
                stages.size(), historyValid, screenHistoryFromGraph, needFastInit, resultToString(result));
        }
        if (result && needFastInit) {
            fastCtrl->zeroed = true;
        }
    } else if (optionEnabled("classifiedTracing")) {
        const auto work = [&](const char* name) { return writer.buffer(context.outputBuffer(name).buffer()); };
        const char* traceActiveTiles = half ? "reflectionTraceActiveTiles" : "reflectionActiveTiles";
        const char* traceClearTiles = half ? "reflectionTraceClearTiles" : "reflectionClearTiles";
        const char* traceWorkCounts = half ? "reflectionTraceWorkCounts" : "reflectionWorkCounts";
        const char* traceArguments = half ? "reflectionTraceDispatchArgs" : "reflectionDispatchArgs";
        const LumenReflectionTiledParams tiledParams{parameters, work("reflectionActiveTiles"),
            work("reflectionClearTiles"), work("reflectionWorkCounts"), work("reflectionRayList"), kReflectionMaxDispatchX,
            temporalParams.temporalReflections, temporalParams.temporalState, temporalParams.currentLighting,
            temporalParams.currentDepth, temporalParams.currentAge, bilateralParams.bilateralReflections, ShaderBuffer{}};
        const auto tiled = writer.encode(tiledParams, kLumenReflectionTiledABI);
        if (!tiled) { return makeError(tiled.error()); }
        const auto makeSchedule = [&](const LumenReflectionTiledParams& tiles, const char* arguments) {
            return writer.encode(LumenReflectionScheduleParams{
                parameters.position, parameters.specular, parameters.rayData, parameters.rayHitDistance, ShaderSampledImage{},
                work("reflectionTileMask"), tiles.activeTiles, tiles.clearTiles, tiles.workCounts,
                tiles.rayList, work(arguments), parameters.width, parameters.height, kReflectionMaxDispatchX,
                parameters.maxRoughness, meshSDFTraceDistance_, kLumenCardTraceEndDistance, parameters.maxTraceDistance,
                parameters.traceDepth, parameters.sceneDepth, useSceneDepth ? 1u : 0u, 0u, 0u,
                ShaderBuffer{}, ShaderBuffer{}, ShaderStorageImage{}, ShaderStorageImage{}, ShaderStorageImage{}},
                kLumenReflectionScheduleABI);
        };
        const auto schedule = makeSchedule(tiledParams, "reflectionDispatchArgs");
        if (!schedule) { return makeError(schedule.error()); }
        const LumenReflectionTiledParams traceParams = half ? LumenReflectionTiledParams{parameters, work(traceActiveTiles),
            work(traceClearTiles), work(traceWorkCounts), tiledParams.rayList, kReflectionMaxDispatchX,
            temporalParams.temporalReflections, temporalParams.temporalState, temporalParams.currentLighting,
            temporalParams.currentDepth, temporalParams.currentAge, bilateralParams.bilateralReflections, ShaderBuffer{}} : tiledParams;
        const auto traceTiled = half ? writer.encode(traceParams, kLumenReflectionTiledABI) : tiled;
        if (!traceTiled) { return makeError(traceTiled.error()); }
        std::optional<EncodedParameters> traceTiledHardware;
        if (hardwareRayTracing_) {
            const auto encodedHw = hwMaterial
                ? writer.encode(LumenReflectionTiledHardwareMaterialParams{
                        *hwScene, sky, *hwMaterial, hitLightingRoughnessThreshold_, 0u, 0u, 0u, traceParams},
                    kLumenReflectionTiledHardwareMaterialABI)
                : writer.encode(LumenReflectionTiledHardwareParams{*hwScene, sky, traceParams},
                    kLumenReflectionTiledHardwareABI);
            if (!encodedHw) { return makeError(encodedHw.error()); }
            traceTiledHardware.emplace(*encodedHw);
        }
        const auto traceSchedule = half ? makeSchedule(traceParams, traceArguments) : schedule;
        if (!traceSchedule) { return makeError(traceSchedule.error()); }
        const auto indirect = [&](ComputeKernel& kernel, const EncodedParameters& args, ReflectionDispatch kind,
                                  CommandBuffer& cmd, const char* arguments = "reflectionDispatchArgs") -> Result<> {
            const auto dispatch = context.outputBuffer(arguments).buffer()->slice(
                {uint32_t(kind) * kReflectionDispatchBytes, kReflectionDispatchBytes});
            if (!dispatch) { return makeError(dispatch.error()); }
            return kernel.dispatchIndirect(cmd, args, *dispatch);
        };

        constexpr Access read = Access::BufferStorageRead;
        constexpr Access write = Access::BufferStorageWrite;
        constexpr Access readWrite = Access::BufferStorageReadWrite;
        constexpr Access sample = Access::TextureSampleRead;
        constexpr Access store = Access::TextureStorageWrite;
        constexpr RenderGraphStageUse dispatchArgs{"reflectionDispatchArgs", Access::BufferIndirectRead};
        constexpr RenderGraphStageUse workCounts{"reflectionWorkCounts", read};
        constexpr RenderGraphStageUse activeTiles{"reflectionActiveTiles", read};
        const RenderGraphStageUse traceArgs{traceArguments, Access::BufferIndirectRead};
        const RenderGraphStageUse traceCounts{traceWorkCounts, read};
        const RenderGraphStageUse traceTiles{traceActiveTiles, read};
        const RenderGraphStageUse initUses[]{{"reflectionWorkCounts", write}};
        const RenderGraphStageUse traceInitUses[]{{traceWorkCounts, write}};
        const RenderGraphStageUse markUses[]{{posResourceName, sample}, {"specular", sample}, {"reflectionTileMask", write}};
        const RenderGraphStageUse listUses[]{{"reflectionTileMask", read}, {"reflectionWorkCounts", readWrite},
            {"reflectionActiveTiles", write}, {"reflectionClearTiles", write}};
        const RenderGraphStageUse traceListBuildUses[]{{"reflectionTileMask", read}, {traceWorkCounts, readWrite},
            {traceActiveTiles, write}, {traceClearTiles, write}};
        const RenderGraphStageUse setupUses[]{workCounts, {"reflectionDispatchArgs", write}};
        const RenderGraphStageUse traceSetupUses[]{traceCounts, {traceArguments, write}};
        const RenderGraphStageUse generateUses[]{traceArgs, traceCounts, traceTiles,
            {posResourceName, sample}, {"normal", sample}, {"specular", sample},
            {"reflections", store}, {"trace", store}, {"rayData", store}, {"rayHitDistance", store}, {"traceDepth", store}};
        std::vector<RenderGraphStageUse> clearUses{traceArgs, traceCounts, {traceClearTiles, read},
            {"reflections", store}, {"trace", store}, {"rayData", store}, {"rayHitDistance", store}};
        std::vector<RenderGraphStageUse> clearResolveUses{dispatchArgs, workCounts, {"reflectionClearTiles", read},
            {"resolvedReflections", store}, {"resolvedHitDistance", store},
            {"temporalReflections", store}, {"temporalState", store},
            {"currentLighting", store}, {"currentDepth", store}, {"currentAge", store},
            {"bilateralReflections", store}};
        if (exportDedicatedReflectionRays_) {
            clearResolveUses.insert(clearResolveUses.end(), {
                {posResourceName, sample}, {"normal", sample}, {"specular", sample},
                {"dedicatedReflectionRays", store},
            });
        }
        if (half) { clearUses.push_back({"traceDepth", store}); }
        else { clearUses.insert(clearUses.end(), clearResolveUses.begin() + 3, clearResolveUses.end()); }
        std::vector<RenderGraphStageUse> screenUses{traceArgs, traceCounts, traceTiles,
            {posResourceName, sample}, {"normal", sample}, {"specular", sample}, {"rayData", sample},
            {"closestHZB", sample}, {"traceView", read},
            {"reflections", store}, {"trace", store}, {"rayHitDistance", store}};
        if (screenHistoryWired) {
            screenUses.insert(screenUses.end(), {{"previousDepth", sample}, {"previousColor", sample}});
        } else if (screenHistoryFromGraph) {
            screenUses.insert(screenUses.end(), {{"historyScreenDepth", sample}, {"historyScreenColor", sample}});
        }
        if (screenSceneDepthBound && !useSceneDepth) {
            screenUses.push_back({"sceneDepth", sample});
        }
        const RenderGraphStageUse compactUses[]{traceArgs, traceTiles, {traceWorkCounts, readWrite},
            {half ? "traceDepth" : posResourceName, sample}, {"rayData", sample}, {"rayHitDistance", sample},
            {"reflectionRayList", write}};
        std::vector<RenderGraphStageUse> traceListUses{traceArgs, traceCounts, {"reflectionRayList", read},
            {posResourceName, sample}, {"specular", sample}, {"rayData", sample},
            {"reflections", store}, {"trace", store}, {"rayHitDistance", Access::TextureStorageReadWrite},
            {"cards", read}, {"cardScene", read}, {"cardDepth", sample}, {"cardLighting", sample}};
        if (hardwareRayTracing_) {
            traceListUses.insert(traceListUses.end(), {
                {"normal", sample},
                {"accelerationStructure", Access::AccelerationStructureShaderRead},
            });
        } else {
            traceListUses.insert(traceListUses.end(), {
                {"pageTable", sample}, {"pageAtlas", sample}, {"coarseMip", sample}, {"domain", read},
                {"objectGrid", read}, {"objectGridScene", read},
            });
        }
        std::vector<RenderGraphStageUse> detailUses(traceListUses.begin(), traceListUses.end());
        std::vector<RenderGraphStageUse> tiledResolveUses(std::begin(resolveUses), std::end(resolveUses));
        tiledResolveUses.insert(tiledResolveUses.end(), {dispatchArgs, workCounts, activeTiles});
        if (half) { tiledResolveUses.push_back({"traceDepth", sample}); }
        const auto encodedTemporalTiled = writer.encode(LumenReflectionTemporalTiledParams{
            temporalParams, tiledParams.activeTiles, tiledParams.workCounts, kReflectionMaxDispatchX, 0u,
        }, kLumenReflectionTemporalTiledABI);
        if (!encodedTemporalTiled) { return makeError(encodedTemporalTiled.error()); }
        const auto encodedBilateralTiled = writer.encode(LumenReflectionBilateralTiledParams{
            bilateralParams, tiledParams.activeTiles, tiledParams.workCounts, kReflectionMaxDispatchX, 0u,
        }, kLumenReflectionBilateralTiledABI);
        if (!encodedBilateralTiled) { return makeError(encodedBilateralTiled.error()); }
        std::vector<RenderGraphStageUse> tiledTemporalUses(temporalUses.begin(), temporalUses.end());
        tiledTemporalUses.insert(tiledTemporalUses.end(), {dispatchArgs, workCounts, activeTiles});
        std::vector<RenderGraphStageUse> tiledBilateralUses(std::begin(bilateralUses), std::end(bilateralUses));
        tiledBilateralUses.insert(tiledBilateralUses.end(), {dispatchArgs, workCounts, activeTiles});
        stages.insert(stages.end(), {
            {"Initialize reflection work counts", initUses, [&](CommandBuffer& cmd) {
                return initWork_.dispatch(cmd, *schedule, 1, 1);
            }},
            {"Mark reflection tiles", markUses, [&](CommandBuffer& cmd) {
                return markTiles_.dispatch(cmd, *schedule, groupsX, groupsY);
            }},
            {"Build active and clear reflection tile lists", listUses, [&](CommandBuffer& cmd) {
                return buildTileLists_.dispatch(cmd, *schedule, reflectionTileCount(groupsX), reflectionTileCount(groupsY));
            }},
            {"Set up reflection tile dispatches", setupUses, [&](CommandBuffer& cmd) {
                return setupTileArgs_.dispatch(cmd, *schedule, 1, 1);
            }},
        });
        if (half) {
            // Clear unused full-resolution resolve + denoised tiles right after SetupTileArgs
            // so the pre-barrier naturally combines dispatch-args memory sync with Frame-0 history transitions.
            stages.insert(stages.end(), {
                {"Clear unused full-resolution resolve tiles", clearResolveUses, [&](CommandBuffer& cmd) {
                    return indirect(clearResolveTiles_, *tiled, ReflectionDispatch::ClearTiles, cmd);
                }},
                {"Initialize half-resolution trace work counts", traceInitUses, [&](CommandBuffer& cmd) {
                    return initWork_.dispatch(cmd, *traceSchedule, 1, 1);
                }},
                {"Build half-resolution reflection trace lists", traceListBuildUses, [&](CommandBuffer& cmd) {
                    return buildTraceTileLists_.dispatch(cmd, *traceSchedule,
                        reflectionTileCount((groupsX + 1u) / 2u), reflectionTileCount((groupsY + 1u) / 2u));
                }},
                {"Set up half-resolution reflection trace dispatches", traceSetupUses, [&](CommandBuffer& cmd) {
                    return setupTileArgs_.dispatch(cmd, *traceSchedule, 1, 1);
                }},
            });
        }
        stages.insert(stages.end(), {
            {"Generate reflection rays in active tiles", std::span(generateUses).first(half ? 11u : 10u), [&](CommandBuffer& cmd) {
                return indirect(generateTiledRays_, *traceTiled, ReflectionDispatch::ActiveTiles, cmd, traceArguments);
            }},
            {"Clear unused reflection tiles", clearUses, [&](CommandBuffer& cmd) {
                return indirect(clearTiles_, *traceTiled, ReflectionDispatch::ClearTiles, cmd, traceArguments);
            }},
        });
        if (screenTraces) {
            stages.push_back({"Trace screen reflections in active tiles", screenUses, [&](CommandBuffer& cmd) {
                return indirect(traceScreenTiles_, *traceTiled, ReflectionDispatch::ActiveTiles, cmd, traceArguments);
            }});
        }
        if (meshGridFrame) {
            LumenMeshSDFGrid::appendTraceUses(detailUses);
            meshGrid_.appendStages(stages, *meshGridFrame);
            stages.insert(stages.end(), {
                {"Compact unfinished reflections for Mesh SDF", compactUses, [&](CommandBuffer& cmd) {
                    return indirect(compactDetailRays_, *traceSchedule, ReflectionDispatch::CompactRays, cmd, traceArguments);
                }},
                {"Set up reflection Mesh SDF dispatch", traceSetupUses, [&](CommandBuffer& cmd) {
                    return setupDetailArgs_.dispatch(cmd, *traceSchedule, 1, 1);
                }},
                {"Trace compacted reflections through Mesh SDF", detailUses, [&](CommandBuffer& cmd) {
                    return indirect(traceDetailRays_, *traceTiled, ReflectionDispatch::DetailRays, cmd, traceArguments);
                }},
            });
        }
        stages.insert(stages.end(), {
            {hardwareRayTracing_ ? "Compact remaining reflections for HWRT" : "Compact remaining reflections for GDF",
                compactUses, [&](CommandBuffer& cmd) {
                return indirect(compactGDFRays_, *traceSchedule, ReflectionDispatch::CompactRays, cmd, traceArguments);
            }},
            {hardwareRayTracing_ ? "Set up reflection HWRT dispatch" : "Set up reflection GDF dispatch",
                traceSetupUses, [&](CommandBuffer& cmd) {
                return setupGDFArgs_.dispatch(cmd, *traceSchedule, 1, 1);
            }},
            {hardwareRayTracing_ ? "Trace compacted reflections through HWRT" : "Trace compacted reflections through GDF",
                traceListUses, [&](CommandBuffer& cmd) {
                return indirect(traceGDFRays_, hardwareRayTracing_ ? *traceTiledHardware : *traceTiled,
                    ReflectionDispatch::GDFRays, cmd, traceArguments);
            }},
            {"Resolve active reflection tiles", tiledResolveUses, [&](CommandBuffer& cmd) {
                return indirect(resolve_, *tiled, ReflectionDispatch::ActiveTiles, cmd);
            }},
            {"Reproject and accumulate reflections", tiledTemporalUses, [&](CommandBuffer& cmd) {
                return indirect(temporal_, *encodedTemporalTiled, ReflectionDispatch::ActiveTiles, cmd);
            }},
            {"Bilateral filter reflections", tiledBilateralUses, [&](CommandBuffer& cmd) {
                return indirect(bilateral_, *encodedBilateralTiled, ReflectionDispatch::ActiveTiles, cmd);
            }},
        });
        if (encodedComposite) {
            stages.push_back({"Composite reflections", std::span(compositeUses).first(roughSpecular ? 6u : 4u), [&](CommandBuffer& cmd) {
                return composite_.dispatch(cmd, *encodedComposite, groupsX, groupsY);
            }});
        }
        result = context.executeStages(stages, {}, textures);
    } else {
        if (meshGridFrame) {
            LumenMeshSDFGrid::appendTraceUses(traceUses);
            meshGrid_.appendStages(stages, *meshGridFrame);
        }
        stages.insert(stages.end(), {
            {hardwareRayTracing_ ? "Trace hardware reflections" : "Trace software reflections",
                traceUses, [&](CommandBuffer& cmd) {
                return trace_.dispatch(cmd, hardwareRayTracing_ ? *encodedHardwareTrace : *encoded, groupsX, groupsY);
            }},
            {"Resolve reflections", resolveUses, [&](CommandBuffer& cmd) {
                return resolve_.dispatch(cmd, *encoded, groupsX, groupsY);
            }},
        });
        result = executeWithDenoising();
    }
    if (!result) { return result; }
    for (const auto* name : kHistoryNames) {
        result = history_.publishTextureState(commands, name, HistorySlot::Current, ResourceState::ShaderRead, true);
        if (!result) { return result; }
    }
    if (screenHistoryFromGraph) {
        auto& graphHistory = context.graphHistoryResources();
        for (const auto& name : screenTraceHistoryNames_) {
            result = graphHistory.publishTextureState(commands, name, HistorySlot::Previous, ResourceState::ShaderRead);
            if (!result) { return result; }
        }
    }
    lastContent_ = content;
    lastFrame_ = frameIndex;
    previousSunIrradianceMax_ = sunIrradianceMax;
    return {};
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenReflectionPass()
{
    return std::make_unique<LumenReflectionPass>();
}

std::unique_ptr<RenderGraphPass> createLumenReflectionCompositePass()
{
    return std::make_unique<LumenReflectionCompositePass>();
}

} // namespace metallic::render::builtin_pass
