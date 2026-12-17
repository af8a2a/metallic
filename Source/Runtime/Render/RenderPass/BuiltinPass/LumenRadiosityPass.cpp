#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenBlueNoise.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenGlobalTraceBindings.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenHardwareRayTracing.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenLightingHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenSky.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/GAPI/CommandSubmission.h"
#include "Runtime/Render/Subsystem/GPUSceneLightFrustum.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/Scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

constexpr uint64_t kRadiosityABI = 0x4c554d454e04000aull;
constexpr uint64_t kRadiosityPersistentABI = 0x4c554d454e04000bull;
constexpr uint64_t kRadiosityHardwareABI = 0x4c554d454e04000cull;
constexpr uint64_t kRadiosityPersistentHardwareABI = 0x4c554d454e04000dull;
constexpr uint64_t kRadiosityHardwareMaterialABI = 0x4c554d454e04000eull;
constexpr uint64_t kRadiosityPersistentHardwareMaterialABI = 0x4c554d454e04000full;
constexpr uint64_t kRadiosityScheduleABI = 0x4c554d454e040003ull;
constexpr uint32_t kProbeSpacing = 4;
constexpr uint32_t kScheduleStateWords = 24;
constexpr uint32_t kRadiosityIndirectDispatchCount = 3;
constexpr uint32_t kDefaultRadiosityUpdateFactor = 64;
constexpr float kRadiosityDefaultMaxRayIntensity = 40.0f;
constexpr float kMaxHalfFloat = 65504.0f;
constexpr std::array kSHNames{"probeSHRed", "probeSHGreen", "probeSHBlue"};
constexpr std::array kRadiosityHistoryNames{"indirectIrradiance", "lighting"};

struct LumenRadiosityParams {
    ShaderLumenGlobalTraceBindings scene;
    ShaderSampledImage cardNormal, cardAlbedo, cardEmissive, cardDirectLighting, previousIndirect;
    ShaderSampledImage traceRadiance, filteredRadiance, blueNoiseVec2;
    ShaderBuffer probeSHRed, probeSHGreen, probeSHBlue;
    ShaderStorageImage outputTrace, outputFiltered;
    ShaderBuffer outputSHRed, outputSHGreen, outputSHBlue;
    ShaderStorageImage outputIndirect, finalLighting, currentIndirect, currentLighting;
    uint32_t atlasSize, tileResolution, clipmapCount, historyValid, temporalIndex;
    float maxTraceDistance;
    uint32_t viewFrameIndex, traceValid;
    float maxRayIntensity;
    LumenSkyParameters sky;
    float fastUpdateAmount;
};
static_assert(sizeof(LumenRadiosityParams) == 180 && offsetof(LumenRadiosityParams, atlasSize) == 124 &&
    offsetof(LumenRadiosityParams, sky) == 160 && offsetof(LumenRadiosityParams, fastUpdateAmount) == 176);

struct PersistentRadiosityParams {
    LumenRadiosityParams lighting;
    ShaderBuffer scheduledCards, refreshCards, updateState;
};
static_assert(sizeof(PersistentRadiosityParams) == 192 &&
    offsetof(PersistentRadiosityParams, scheduledCards) == 180);

struct HardwareRadiosityTraceParams {
    ShaderLumenHardwareTraceBindings hwScene;
    LumenRadiosityParams lighting;
    uint32_t pad0 = 0;
};
static_assert(sizeof(HardwareRadiosityTraceParams) == 248 &&
    alignof(HardwareRadiosityTraceParams) == 8 &&
    offsetof(HardwareRadiosityTraceParams, hwScene) == 0 &&
    offsetof(HardwareRadiosityTraceParams, lighting) == 64);

struct PersistentHardwareRadiosityTraceParams {
    ShaderLumenHardwareTraceBindings hwScene;
    PersistentRadiosityParams lighting;
};
static_assert(sizeof(PersistentHardwareRadiosityTraceParams) == 256 &&
    alignof(PersistentHardwareRadiosityTraceParams) == 8 &&
    offsetof(PersistentHardwareRadiosityTraceParams, hwScene) == 0 &&
    offsetof(PersistentHardwareRadiosityTraceParams, lighting) == 64);

struct HardwareMaterialRadiosityTraceParams {
    ShaderLumenHardwareTraceBindings hwScene;
    ShaderLumenHardwareMaterialBindings hwMaterial;
    LumenRadiosityParams lighting;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t pad2 = 0;
};
static_assert(sizeof(HardwareMaterialRadiosityTraceParams) == 336 &&
    alignof(HardwareMaterialRadiosityTraceParams) == 16 &&
    offsetof(HardwareMaterialRadiosityTraceParams, hwScene) == 0 &&
    offsetof(HardwareMaterialRadiosityTraceParams, hwMaterial) == 64 &&
    offsetof(HardwareMaterialRadiosityTraceParams, lighting) == 144);

struct PersistentHardwareMaterialRadiosityTraceParams {
    ShaderLumenHardwareTraceBindings hwScene;
    ShaderLumenHardwareMaterialBindings hwMaterial;
    PersistentRadiosityParams lighting;
};
static_assert(sizeof(PersistentHardwareMaterialRadiosityTraceParams) == 336 &&
    alignof(PersistentHardwareMaterialRadiosityTraceParams) == 16 &&
    offsetof(PersistentHardwareMaterialRadiosityTraceParams, hwScene) == 0 &&
    offsetof(PersistentHardwareMaterialRadiosityTraceParams, hwMaterial) == 64 &&
    offsetof(PersistentHardwareMaterialRadiosityTraceParams, lighting) == 144);

struct RadiosityScheduleParams {
    ShaderBuffer cards, cardScene, domains, cardUpdates;
    ShaderBuffer cardState, scheduledCards, refreshCards, updateState, indirectArgs, updateStatistics;
    uint32_t capacity, maxCardsPerFrame, tileResolution, cacheInitialized, frameIndex, hasCamera;
    std::array<float, 4> cameraEye;
    std::array<std::array<float, 4>, 6> cameraPlanes;
};
static_assert(sizeof(RadiosityScheduleParams) == 176 && offsetof(RadiosityScheduleParams, cameraEye) == 64);

struct RadiosityLayout {
    uint32_t atlasSize = 256;
    uint32_t tileResolution = 32;
    float maxTraceDistance = 200.0f;
    float maxRayIntensity = kRadiosityDefaultMaxRayIntensity;
    bool persistentCards = false;
    bool surfaceCachePreCombinedIndirect = false;
    bool hardwareRayTracing = false;
    bool hardwareAlphaTest = false;
    bool hardwarePositionFetch = true;
    LumenHardwareTraceGeometryBackend hardwareRayTracingBackend = LumenHardwareTraceGeometryBackend::Auto;
    uint32_t maxCardsPerFrame = 1;
    uint32_t lightingBurstMaxCardsPerFrame = 0;
    bool asyncCompute = false;

    uint32_t capacity() const
    {
        const uint32_t tiles = atlasSize / tileResolution;
        return tiles * tiles;
    }
};

std::optional<RadiosityLayout> readRadiosityLayout(const RenderGraphProperties& properties)
{
    try {
        for (const char* flag : {"persistentCards", "surfaceCachePreCombinedIndirect", "hardwareRayTracing", "hardwareAlphaTest", "asyncCompute"}) {
            const auto value = properties.find(flag);
            if (value != properties.end() && !value->is_boolean()) {
                return std::nullopt;
            }
        }
        RadiosityLayout layout{properties.value("atlasSize", 256u), properties.value("tileResolution", 32u),
            properties.value("maxTraceDistance", 200.0f), properties.value("maxRayIntensity", kRadiosityDefaultMaxRayIntensity),
            properties.value("persistentCards", false), properties.value("surfaceCachePreCombinedIndirect", false),
            properties.value("hardwareRayTracing", false), properties.value("hardwareAlphaTest", false)};
        layout.asyncCompute = properties.value("asyncCompute", false);
        if (layout.hardwareAlphaTest && !layout.hardwareRayTracing) {
            return std::nullopt;
        }
        if (layout.tileResolution < kProbeSpacing || layout.tileResolution % kProbeSpacing != 0 ||
            layout.atlasSize < layout.tileResolution || layout.atlasSize > 2048 ||
            layout.atlasSize % layout.tileResolution != 0 || !std::isfinite(layout.maxTraceDistance) ||
            layout.maxTraceDistance <= 0.1f || !std::isfinite(layout.maxRayIntensity) ||
            layout.maxRayIntensity <= 0.0f || layout.maxRayIntensity > kMaxHalfFloat) {
            return std::nullopt;
        }
        // UE LumenSceneLighting.cpp SetLightingUpdateAtlasSize, with one tile per physical page.
        const float scale = 1.0f / std::sqrt(float(kDefaultRadiosityUpdateFactor));
        const uint32_t updateAtlasSize = uint32_t(float(layout.atlasSize) * scale + 0.5f);
        const uint32_t updateTiles = std::max(1u, (updateAtlasSize + layout.tileResolution - 1u) / layout.tileResolution);
        const auto budget = properties.find("maxCardsPerFrame");
        if (budget != properties.end() && (!budget->is_number_integer() ||
            budget->get<uint64_t>() == 0 || budget->get<uint64_t>() > layout.capacity())) {
            return std::nullopt;
        }
        layout.maxCardsPerFrame = properties.value("maxCardsPerFrame", updateTiles * updateTiles);
        const auto burstBudget = properties.find("lightingBurstMaxCardsPerFrame");
        if (burstBudget != properties.end() && (!burstBudget->is_number_integer() ||
            burstBudget->get<int64_t>() < 0 || burstBudget->get<uint64_t>() > layout.capacity())) {
            return std::nullopt;
        }
        layout.lightingBurstMaxCardsPerFrame = properties.value("lightingBurstMaxCardsPerFrame", 0u);
        return layout;
    } catch (const RenderGraphProperties::exception&) {
        return std::nullopt;
    }
}

struct RadiositySkyVersion {
    environment::EnvironmentSource source{};
    uint64_t resourceRevision{};
    float intensity{}, rotation{};
    bool operator==(const RadiositySkyVersion&) const = default;
};

RadiositySkyVersion skyVersion(const EnvironmentLightingSnapshot& sky)
{
    if (!sky.settings.enabled || sky.settings.intensity <= 0.0f) { return {}; }
    // The physical sky is republished for observer motion and animated weather.
    // Trace the latest map on scheduled updates, preserving the previous bounce.
    const uint64_t mapRevision = sky.source == environment::EnvironmentSource::HDRI ? sky.resourceRevision : 0;
    return {sky.source, mapRevision, sky.settings.intensity, sky.settings.rotationDegrees};
}

struct PersistentRadiosityAtlas {
    uint64_t allocation{};
    RadiositySkyVersion sky;
    bool operator==(const PersistentRadiosityAtlas&) const = default;
};

struct RadiosityContent {
    uint64_t sceneIdentity, sceneContent, transform, visibility, lighting, environment;
    RadiositySkyVersion sky;
    bool operator==(const RadiosityContent&) const = default;
};

class LumenRadiosityPass final : public ComputePass {
public:
    bool supportsAsyncQueue() const override { return asyncComputeEnabled(); }
    QueueType queueType() const override { return asyncComputeEnabled() ? QueueType::Compute : QueueType::Graphics; }
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        if (hardwareRayTracingEnabled()) {
            static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId,
                GPUSceneSubsystem::kSubsystemId};
            return required;
        }
        static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }
    RenderGraphSceneDependency sceneDependency() const override
    {
        return lumenHardwareTraceSceneDependency(hardwareRayTracingEnabled());
    }
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        return lumenHardwareTraceSceneResourcesRequired(hardwareRayTracingEnabled() && hardwareAlphaTestEnabled());
    }
    Result<> declareResourceRequests(const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder, std::string& log) override
    {
        return declareLumenSky(context, builder, log);
    }
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override;
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> execute(RenderGraphExecutionContext& context) override;
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }

private:
    bool hardwareRayTracingEnabled() const
    {
        const auto prop = properties().find("hardwareRayTracing");
        return prop != properties().end() && prop->is_boolean() && prop->get<bool>();
    }
    bool hardwareAlphaTestEnabled() const
    {
        const auto prop = properties().find("hardwareAlphaTest");
        return prop != properties().end() && prop->is_boolean() && prop->get<bool>();
    }
    bool asyncComputeEnabled() const
    {
        const auto prop = properties().find("asyncCompute");
        return prop != properties().end() && prop->is_boolean() && prop->get<bool>();
    }
    LumenRadiosityParams bindParams(RenderGraphExecutionContext& context, ParameterWriter& writer,
        uint32_t clipmapCount) const;
    Result<> executePersistent(RenderGraphExecutionContext& context, ParameterWriter& writer, uint32_t clipmapCount,
        RadiositySkyVersion sky);

    Device* device_ = nullptr;
    std::unique_ptr<TextureView> blueNoiseVec2_;
    std::unique_ptr<Buffer> hwrtScheduleDomain_;
    RadiosityLayout layout_;
    LumenHardwareTraceBindingMode hardwareBindingMode_ = LumenHardwareTraceBindingMode::Any;
    ComputeKernel refreshDenseLighting_, trace_, filter_, convertToSH_, integrate_;
    ComputeKernel clearSchedule_, buildPriority_, selectPriority_, buildCardLists_, finishSchedule_, refreshCards_;
    std::shared_ptr<PersistentRadiosityAtlas> initializedAtlas_;
    HistoryResourceManager history_;
    std::optional<RadiosityContent> lastContent_;
    uint64_t lastFrame_ = 0;
    uint64_t lastLightingRevision_ = 0;
    uint32_t lastTemporalIndex_ = 0;
    uint64_t lastPersistentFrame_ = 0;
    float previousSunIrradianceMax_ = 0.0f;
    uint32_t sunJumpSweepRemaining_ = 0;
    LumenCelestialFastUpdateTracker celestialMotion_;
};

RenderPassReflection LumenRadiosityPass::reflect(const RenderGraphCompileContext&) const
{
    RenderPassReflection reflection;
    const auto layout = readRadiosityLayout(properties()).value_or(RadiosityLayout{});
    const uint32_t edge = layout.atlasSize;
    if (layout.hardwareRayTracing) {
        reflectLumenHardwareTraceInputs(reflection);
    } else {
        reflectLumenGlobalTraceInputs(reflection);
    }
    for (std::string_view name : {"cardNormal", "cardAlbedo", "cardEmissive", "cardDirectLighting"}) {
        auto& input = reflection.addTextureInput(std::string(name), "Surface Cache input for radiosity")
            .texture2D(edge, edge).sampledRead();
        input.matchOutputExtent = false;
        input.format = name == "cardDirectLighting" ? Format::RGBA32Sfloat :
            (name == "cardEmissive" ? Format::RGBA16Sfloat : Format::RGBA8Unorm);
    }
    for (auto name : {"traceRadiance", "filteredRadiance"}) {
        auto& output = reflection.addTextureOutput(name, "Hemisphere trace radiance")
            .texture2D(edge, edge).storageWrite().stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        output.format = Format::RGBA16Sfloat;
        if (!layout.persistentCards) { output.transient(RenderGraphInitialization::FullOverwrite); }
    }
    const uint32_t probesPerAxis = edge / kProbeSpacing;
    constexpr uint32_t packedSHStride = 2u * sizeof(uint32_t);
    for (auto name : kSHNames) {
        auto& output = reflection.addBufferOutput(name, "Two-band spherical harmonics per card probe packed as four half floats")
            .buffer(uint64_t(probesPerAxis) * probesPerAxis * packedSHStride, packedSHStride).storageReadWrite();
        if (!layout.persistentCards) { output.transient(RenderGraphInitialization::FullOverwrite); }
    }
    for (auto name : kRadiosityHistoryNames) {
        auto& output = reflection.addTextureOutput(name, "Scene-linear Surface Cache lighting")
            .texture2D(edge, edge).storageWrite();
        output.format = Format::RGBA16Sfloat;
        output.colorEncoding = DisplayColorEncoding::SceneLinear;
        if (!layout.persistentCards) {
            output.transient(RenderGraphInitialization::FullOverwrite);
        } else if (name == kRadiosityHistoryNames[0]) {
            output.storageReadWrite().stageAccess(RenderGraphResourceAccess::TextureSampleRead);
            if (layout.surfaceCachePreCombinedIndirect) {
                output.stageAccess(RenderGraphResourceAccess::TextureTransferRead);
            }
        } else {
            output.stageAccess(RenderGraphResourceAccess::TextureSampleRead);
        }
    }
    if (layout.persistentCards) {
        reflection.addBufferInput("cardUpdates", "Surface Cache capture and direct-light flags per slot")
            .buffer(uint64_t(layout.capacity()) * sizeof(uint32_t), sizeof(uint32_t)).storageRead();
        const auto listSize = uint64_t(layout.capacity()) * 2u * sizeof(uint32_t);
        for (const auto name : {"cardState", "scheduledCards", "refreshCards"}) {
            reflection.addBufferOutput(name, "Fixed-atlas radiosity slot state or compacted slot list")
                .buffer(listSize, 2u * sizeof(uint32_t)).storageReadWrite();
        }
        reflection.addBufferOutput("updateState", "Radiosity update counters and priority histogram")
            .buffer(kScheduleStateWords * sizeof(uint32_t), sizeof(uint32_t)).storageReadWrite().bufferLayout("u32");
        reflection.addBufferOutput("indirectArgs", "Refresh, trace and SH work group counts")
            .buffer(kRadiosityIndirectDispatchCount * 3u * sizeof(uint32_t), sizeof(uint32_t)).storageWrite()
            .stageAccess(RenderGraphResourceAccess::BufferIndirectRead);
        reflection.addBufferOutput("updateStatistics", "Updated resident, reset or retired, resident, budget")
            .buffer(4u * sizeof(uint32_t), sizeof(uint32_t)).storageWrite().bufferLayout("u32");
    }
    return reflection;
}

Result<> LumenRadiosityPass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    const auto layout = readRadiosityLayout(properties());
    if (!layout || !context.runtimeScene) {
        log = "Lumen Radiosity requires a world scene, a tile divisible by four, a matching Surface Cache atlas, "
            "maxRayIntensity in (0, 65504], and any maxCardsPerFrame setting within the atlas capacity";
        return makeError(Error::InvalidArgument);
    }
    if (!context.graphicsQueue) {
        log = "Lumen Radiosity requires a graphics queue to upload blue noise";
        return makeError(Error::InvalidArgument);
    }
    auto resolvedLayout = *layout;
    const auto hwBackend = parseLumenHardwareTraceBackendProperty(properties(), log);
    if (!hwBackend) { return makeError(hwBackend.error()); }
    const auto hwPosFetch = parseLumenHardwarePositionFetchProperty(properties(), log);
    if (!hwPosFetch) { return makeError(hwPosFetch.error()); }
    resolvedLayout.hardwareRayTracingBackend = *hwBackend;
    resolvedLayout.hardwarePositionFetch = *hwPosFetch;
    if (resolvedLayout.hardwareRayTracing) {
        if (auto r = validateLumenHardwareTraceCapabilities(context.device, log, resolvedLayout.hardwareRayTracingBackend); !r) {
            return r;
        }
    }
    layout_ = resolvedLayout;
    device_ = context.device;
    hardwareBindingMode_ = layout_.hardwareRayTracing
        ? resolveLumenHardwareTraceBindingMode(*device_, layout_.hardwareRayTracingBackend,
            layout_.hardwarePositionFetch, layout_.hardwareAlphaTest, false)
        : LumenHardwareTraceBindingMode::Any;
    hwrtScheduleDomain_.reset();
    if (layout_.hardwareRayTracing && layout_.persistentCards) {
        // Default 50 m first-clipmap extent (UE6 priority distance falloff) without requiring a GDF domain input.
        const std::array<float, 8> defaultDomain{-25.0f, -25.0f, -25.0f, 0.25f, 25.0f, 25.0f, 25.0f, 0.0f};
        auto domainBuf = device_->createBuffer({
            .size = sizeof(defaultDomain),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!domainBuf) {
            log = "Failed to allocate HWRT Radiosity schedule domain buffer";
            return makeError(domainBuf.error());
        }
        void* mapped = (*domainBuf)->map();
        if (!mapped) {
            log = "Failed to map HWRT Radiosity schedule domain buffer";
            return makeError(Error::Failure);
        }
        std::memcpy(mapped, defaultDomain.data(), sizeof(defaultDomain));
        (*domainBuf)->flush({0, sizeof(defaultDomain)});
        (*domainBuf)->unmap();
        hwrtScheduleDomain_ = std::move(*domainBuf);
    }
    Queue* const computeConsumer = layout_.asyncCompute ? device_->getQueue(QueueType::Compute) : nullptr;
    auto blueNoise = loadLumenBlueNoise(*device_, *context.graphicsQueue, LumenBlueNoise::Vec2, log, computeConsumer);
    if (!blueNoise) { return makeError(blueNoise.error()); }
    blueNoiseVec2_ = std::move(*blueNoise);
    lastContent_.reset();
    celestialMotion_.reset();
    lastPersistentFrame_ = 0;
    previousSunIrradianceMax_ = 0.0f;
    sunJumpSweepRemaining_ = 0;
    if (layout_.persistentCards) {
        if (!initializedAtlas_) { initializedAtlas_ = std::make_shared<PersistentRadiosityAtlas>(); }
    } else {
        initializedAtlas_.reset();
        if (auto result = history_.initialize(*device_); !result) { return result; }
    }
    const auto compileKernel = [&](const char* module, const char* entry, ComputeKernel& kernel,
        bool preCombinedRefresh = false, bool hardwareTrace = false) {
        std::vector<SlangMacroDefine> defines;
        std::vector<const char*> capabilities;
        if (layout_.persistentCards) { defines.push_back({"METALLIC_LUMEN_PERSISTENT_CARDS", "1"}); }
        if (preCombinedRefresh) { defines.push_back({"METALLIC_LUMEN_SURFACE_CACHE_PRECOMBINED_INDIRECT", "1"}); }
        if (hardwareTrace) {
            defines.push_back({"METALLIC_LUMEN_RADIOSITY_HWRT", "1"});
            appendLumenHardwareTraceShaderOptions(*device_, defines, capabilities,
                layout_.hardwarePositionFetch, layout_.hardwareAlphaTest, false, layout_.hardwareRayTracingBackend);
        }
        const auto abi = hardwareTrace
            ? (layout_.hardwareAlphaTest
                ? (layout_.persistentCards
                    ? parameterAbi<PersistentHardwareMaterialRadiosityTraceParams>(kRadiosityPersistentHardwareMaterialABI)
                    : parameterAbi<HardwareMaterialRadiosityTraceParams>(kRadiosityHardwareMaterialABI))
                : (layout_.persistentCards
                    ? parameterAbi<PersistentHardwareRadiosityTraceParams>(kRadiosityPersistentHardwareABI)
                    : parameterAbi<HardwareRadiosityTraceParams>(kRadiosityHardwareABI)))
            : (layout_.persistentCards ? parameterAbi<PersistentRadiosityParams>(kRadiosityPersistentABI)
                                       : parameterAbi<LumenRadiosityParams>(kRadiosityABI));
        return ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = module, .entryPointName = entry, .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                .capabilities = capabilities, .macroDefines = defines},
            {.parameters = abi, .debugName = entry}, kernel, log);
    };
    constexpr char traceModule[] = "Features/DistanceField/LumenRadiosityTrace";
    constexpr char integrateModule[] = "Features/DistanceField/LumenRadiosityIntegrate";
    if (auto result = compileKernel(traceModule, "lumenTraceRadiosityMain", trace_, false, layout_.hardwareRayTracing); !result) {
        return result;
    }
    if (auto result = compileKernel(traceModule, "lumenFilterRadiosityMain", filter_); !result) { return result; }
    if (auto result = compileKernel(integrateModule, "lumenRadiosityConvertToSHMain", convertToSH_); !result) { return result; }
    if (auto result = compileKernel(integrateModule, "lumenRadiosityIntegrateMain", integrate_); !result) { return result; }
    if (!layout_.persistentCards) {
        if (layout_.surfaceCachePreCombinedIndirect) {
            refreshDenseLighting_.clear();
            return {};
        }
        return compileKernel(integrateModule, "lumenRadiosityRefreshDenseLightingMain", refreshDenseLighting_);
    }
    if (auto result = compileKernel(integrateModule, "lumenRadiosityRefreshCardsMain", refreshCards_,
            layout_.surfaceCachePreCombinedIndirect); !result) { return result; }
    constexpr char scheduleModule[] = "Features/DistanceField/LumenRadiositySchedule";
    const std::pair<const char*, ComputeKernel*> entries[]{
        {"lumenRadiosityClearScheduleMain", &clearSchedule_},
        {"lumenRadiosityBuildPriorityMain", &buildPriority_},
        {"lumenRadiositySelectPriorityMain", &selectPriority_},
        {"lumenRadiosityBuildCardListsMain", &buildCardLists_},
        {"lumenRadiosityFinishScheduleMain", &finishSchedule_},
    };
    for (const auto& [entry, kernel] : entries) {
        if (auto result = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = scheduleModule, .entryPointName = entry, .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<RadiosityScheduleParams>(kRadiosityScheduleABI), .debugName = entry},
                *kernel, log); !result) {
            return result;
        }
    }
    return {};
}

Result<> LumenRadiosityPass::execute(RenderGraphExecutionContext& context)
{
    uint32_t clipmapCount = 0;
    if (!layout_.hardwareRayTracing) {
        const auto resolvedClipmaps = lumenGlobalTraceClipmapCount(context);
        if (!resolvedClipmaps) { return makeError(Error::InvalidArgument); }
        clipmapCount = *resolvedClipmaps;
    }

    const auto edge = layout_.atlasSize;
    for (auto name : {"cardDepth", "cardLighting", "cardNormal", "cardAlbedo", "cardEmissive", "cardDirectLighting"}) {
        const auto& desc = context.inputTexture(name).desc();
        if (desc.width != edge || desc.height != edge) {
            spdlog::error("Lumen Radiosity input {} must match atlasSize {}", name, edge);
            return makeError(Error::InvalidArgument);
        }
    }
    if (context.inputBuffer("cards").desc().size != uint64_t(layout_.capacity()) * kLumenGlobalTraceCardStride) {
        spdlog::error("Lumen Radiosity tileResolution must match Surface Cache card capacity");
        return makeError(Error::InvalidArgument);
    }

    const auto* world = context.world();
    const auto* scene = world ? world->scene() : context.runtimeScene();
    const auto sky = skyVersion(context.resources<EnvironmentResourceSet>()->lighting);
    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    auto& commands = context.commandBuffer();
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
    if (layout_.persistentCards) {
        return executePersistent(context, writer, clipmapCount, sky);
    }

    // Card history is world-space. Camera cuts affect the screen histories only.
    const RadiosityContent content{scene->resourceIdentity(), scene->contentRevision(),
        scene->geometryTransformRevision(), scene->visibilityRevision(), world ? world->nonSunLightingRevision() : 0,
        world ? world->environmentRevision() : 0, sky};
    const uint64_t lightingRevision = world ? world->lightingRevision() : 0;
    const bool preCombined = layout_.surfaceCachePreCombinedIndirect;
    auto& graphHistory = context.graphHistoryResources();
    const std::string indirectHistoryKey = context.passName() + "." + std::string(kRadiosityHistoryNames[0]);
    history_.beginFrame(context.frameIndex());
    // Match UE's direct-only bootstrap. Later feedback invalidation can still
    // trace the freshly relit Surface Cache supplied by the graph.
    const bool traceValid = history_.texture(kRadiosityHistoryNames[1], HistorySlot::Previous).valid;
    if (lastContent_ != content || lastFrame_ + 1 != context.frameIndex()) {
        history_.invalidateAll();
        if (preCombined) { graphHistory.invalidate(indirectHistoryKey); }
    }
    const TextureDesc historyDesc{
        .type = TextureType::Texture2D,
        .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage | TextureUsageBits::TransferDestination,
        .format = Format::RGBA16Sfloat, .width = edge, .height = edge, .depth = 1, .mipCount = 1, .layerCount = 1,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy};
    if (preCombined) {
        if (auto result = graphHistory.ensureTexture(indirectHistoryKey, historyDesc, TextureViewDesc{.format = historyDesc.format}); !result) {
            return result;
        }
        if (auto result = history_.ensureTexture(kRadiosityHistoryNames[1], historyDesc, TextureViewDesc{.format = historyDesc.format}); !result) {
            return result;
        }
    } else {
        for (const auto name : kRadiosityHistoryNames) {
            if (auto result = history_.ensureTexture(name, historyDesc, TextureViewDesc{.format = historyDesc.format}); !result) {
                return result;
            }
        }
    }
    const auto previousIndirect = preCombined
        ? graphHistory.texture(indirectHistoryKey, HistorySlot::Previous)
        : history_.texture(kRadiosityHistoryNames[0], HistorySlot::Previous);
    const auto previousLighting = history_.texture(kRadiosityHistoryNames[1], HistorySlot::Previous);
    const auto currentIndirect = preCombined
        ? graphHistory.texture(indirectHistoryKey, HistorySlot::Current)
        : history_.texture(kRadiosityHistoryNames[0], HistorySlot::Current);
    const auto currentLighting = history_.texture(kRadiosityHistoryNames[1], HistorySlot::Current);
    const bool historyValid = previousIndirect.valid && previousLighting.valid;
    const bool refreshLighting = historyValid && lastLightingRevision_ != lightingRevision;
    const bool runRefreshDense = refreshLighting && !preCombined;
    const uint32_t temporalIndex = historyValid ? lastTemporalIndex_ + 1u : 1u;
    const float sunIrradianceMax = world ? world->sunIrradianceMax() : 0.0f;
    const bool denseSunJump = historyValid && lumenGlobalSunLightingChanged(previousSunIrradianceMax_, sunIrradianceMax);
    const LumenCelestialMotionSample denseCelestialSample = world
        ? sampleLumenCelestialMotion(world->environmentSnapshot(), sunIrradianceMax)
        : LumenCelestialMotionSample{};
    float denseFastUpdate = celestialMotion_.update(denseCelestialSample, historyValid, 0.70f);
    if (denseSunJump) {
        celestialMotion_.triggerBurst();
        denseFastUpdate = 2.0f;
    }
    previousSunIrradianceMax_ = sunIrradianceMax;

    auto params = bindParams(context, writer, clipmapCount);
    if (historyValid) {
        if (runRefreshDense) {
            params.scene.cardLighting = writer.sampledImageHandle(currentLighting.view);
        } else if (!refreshLighting) {
            params.scene.cardLighting = writer.sampledImageHandle(previousLighting.view);
        }
        // When preCombined && refreshLighting, SurfaceCache already folded previousIndirect into input cardLighting.
        params.previousIndirect = writer.sampledImageHandle(previousIndirect.view);
    }
    params.currentIndirect = writer.storageImageHandle(currentIndirect.view);
    params.currentLighting = writer.storageImageHandle(currentLighting.view);
    params.historyValid = historyValid;
    params.traceValid = traceValid;
    params.temporalIndex = temporalIndex;
    params.fastUpdateAmount = denseFastUpdate;
    const auto encoded = writer.encode(params, kRadiosityABI);
    if (!encoded) { return makeError(encoded.error()); }
    EncodedParameters traceEncoded = *encoded;
    if (layout_.hardwareRayTracing) {
        auto hwScene = bindLumenHardwareTrace(context, writer, 0.05f, 0.01f, 0.10f, hardwareBindingMode_);
        if (!hwScene) { return makeError(hwScene.error()); }
        // Multi-bounce feedback: trace against the same feedback lighting atlas selected above.
        hwScene->cardLighting = params.scene.cardLighting;
        if (layout_.hardwareAlphaTest) {
            auto hwMaterial = bindLumenHardwareMaterial(context, writer, &params.sky, hardwareBindingMode_);
            if (!hwMaterial) { return makeError(hwMaterial.error()); }
            const auto encodedHw = writer.encode(
                HardwareMaterialRadiosityTraceParams{*hwScene, *hwMaterial, params, 0u, 0u, 0u},
                kRadiosityHardwareMaterialABI);
            if (!encodedHw) { return makeError(encodedHw.error()); }
            traceEncoded = *encodedHw;
        } else {
            const auto encodedHw = writer.encode(HardwareRadiosityTraceParams{*hwScene, params, 0u}, kRadiosityHardwareABI);
            if (!encodedHw) { return makeError(encodedHw.error()); }
            traceEncoded = *encodedHw;
        }
    }

    using Access = RenderGraphResourceAccess;
    const RenderGraphStageUse refreshUses[]{{"cardDepth", Access::TextureSampleRead},
        {"cardAlbedo", Access::TextureSampleRead}, {"cardEmissive", Access::TextureSampleRead},
        {"cardDirectLighting", Access::TextureSampleRead}, {"previousIndirect", Access::TextureSampleRead},
        {"currentLighting", Access::TextureStorageWrite}};
    const char* traceSource = runRefreshDense ? "currentLighting" :
        (historyValid && !refreshLighting) ? "previousLighting" : "cardLighting";
    std::vector<RenderGraphStageUse> traceUses;
    if (layout_.hardwareRayTracing) {
        traceUses = {{"accelerationStructure", Access::AccelerationStructureShaderRead},
            {"cardScene", Access::BufferStorageRead}, {"cards", Access::BufferStorageRead},
            {"cardDepth", Access::TextureSampleRead}, {"cardNormal", Access::TextureSampleRead},
            {"traceRadiance", Access::TextureStorageWrite},
            {traceSource, Access::TextureSampleRead}};
    } else {
        traceUses = {{"pageTable", Access::TextureSampleRead}, {"pageAtlas", Access::TextureSampleRead},
            {"coarseMip", Access::TextureSampleRead}, {"domain", Access::BufferStorageRead}, {"objectGrid", Access::BufferStorageRead},
            {"objectGridScene", Access::BufferStorageRead}, {"cardScene", Access::BufferStorageRead}, {"cards", Access::BufferStorageRead},
            {"cardDepth", Access::TextureSampleRead}, {"cardNormal", Access::TextureSampleRead},
            {"traceRadiance", Access::TextureStorageWrite},
            {traceSource, Access::TextureSampleRead}};
    }
    const RenderGraphStageUse filterUses[] = {{"cards", Access::BufferStorageRead},
        {"cardDepth", Access::TextureSampleRead}, {"cardNormal", Access::TextureSampleRead},
        {"traceRadiance", Access::TextureSampleRead}, {"filteredRadiance", Access::TextureStorageWrite}};
    const RenderGraphStageUse shUses[] = {{"cards", Access::BufferStorageRead}, {"cardDepth", Access::TextureSampleRead},
        {"cardNormal", Access::TextureSampleRead}, {"filteredRadiance", Access::TextureSampleRead},
        {"probeSHRed", Access::BufferStorageWrite}, {"probeSHGreen", Access::BufferStorageWrite},
        {"probeSHBlue", Access::BufferStorageWrite}};
    const RenderGraphStageUse integrateUses[] = {{"cards", Access::BufferStorageRead}, {"cardDepth", Access::TextureSampleRead},
        {"cardNormal", Access::TextureSampleRead}, {"cardAlbedo", Access::TextureSampleRead},
        {"cardEmissive", Access::TextureSampleRead}, {"cardDirectLighting", Access::TextureSampleRead},
        {"probeSHRed", Access::BufferStorageRead}, {"probeSHGreen", Access::BufferStorageRead}, {"probeSHBlue", Access::BufferStorageRead},
        {"indirectIrradiance", Access::TextureStorageWrite}, {"lighting", Access::TextureStorageWrite},
        {"currentIndirect", Access::TextureStorageWrite}, {"currentLighting", Access::TextureStorageWrite},
        {"previousIndirect", Access::TextureSampleRead}};
    const auto import = [](std::string_view name, const HistoryTextureRef& texture) {
        return RenderGraphTextureImport{name, texture.texture, texture.view, texture.state, ResourceState::ShaderRead};
    };
    const RenderGraphTextureImport imports[] = {import("currentIndirect", currentIndirect), import("currentLighting", currentLighting),
        import("previousIndirect", previousIndirect), import("previousLighting", previousLighting)};
    const uint32_t groups = (edge + 7u) / 8u;
    const uint32_t probeGroups = (edge / kProbeSpacing + 7u) / 8u;
    const RenderGraphStage stages[] = {
        {"Combine fresh card direct lighting with retained irradiance", refreshUses,
            [&](CommandBuffer& cmd) { return refreshDenseLighting_.dispatch(cmd, *encoded, groups, groups, 1); }},
        {"Trace card probes", traceUses, [&](CommandBuffer& cmd) { return trace_.dispatch(cmd, traceEncoded, groups, groups, 1); }},
        {"Filter card probes", filterUses, [&](CommandBuffer& cmd) { return filter_.dispatch(cmd, *encoded, groups, groups, 1); }},
        {"Convert card probes to SH", shUses,
            [&](CommandBuffer& cmd) { return convertToSH_.dispatch(cmd, *encoded, probeGroups, probeGroups, 1); }},
        {"Accumulate card irradiance and combine outgoing lighting",
            std::span{integrateUses}.first(std::size(integrateUses) - (historyValid ? 0u : 1u)),
            [&](CommandBuffer& cmd) { return integrate_.dispatch(cmd, *encoded, groups, groups, 1); }},
    };
    const size_t importCount = historyValid ? (refreshLighting ? 3u : 4u) : 2u;
    if (auto result = context.executeStages(std::span{stages}.subspan(runRefreshDense ? 0u : 1u), {},
            std::span{imports}.first(importCount)); !result) {
        return result;
    }
    if (preCombined) {
        if (auto result = graphHistory.publishTextureState(commands, indirectHistoryKey, HistorySlot::Current,
                ResourceState::ShaderRead, true); !result) {
            return result;
        }
        if (auto result = history_.publishTextureState(commands, kRadiosityHistoryNames[1], HistorySlot::Current,
                ResourceState::ShaderRead, true); !result) {
            return result;
        }
    } else {
        for (const auto name : kRadiosityHistoryNames) {
            auto result = history_.publishTextureState(commands, name, HistorySlot::Current, ResourceState::ShaderRead, true);
            if (!result) { return result; }
        }
    }
    lastContent_ = content;
    lastFrame_ = context.frameIndex();
    lastLightingRevision_ = lightingRevision;
    lastTemporalIndex_ = temporalIndex;
    return {};
}

LumenRadiosityParams LumenRadiosityPass::bindParams(RenderGraphExecutionContext& context, ParameterWriter& writer,
    uint32_t clipmapCount) const
{
    const auto sampled = [&](const char* name) { return writer.sampledImageHandle(context.inputTexture(name).view()); };
    const auto readOutput = [&](const char* name) { return writer.sampledImageHandle(context.outputTexture(name).view()); };
    const auto writeOutput = [&](const char* name) { return writer.storageImageHandle(context.outputTexture(name).view()); };
    const auto outputBuffer = [&](const char* name) { return writer.buffer(context.outputBuffer(name).buffer()); };
    LumenRadiosityParams params{};
    if (layout_.hardwareRayTracing) {
        params.scene.cards = writer.buffer(context.inputBuffer("cards").buffer());
        params.scene.cardScene = writer.buffer(context.inputBuffer("cardScene").buffer());
        params.scene.cardDepth = sampled("cardDepth");
        params.scene.cardLighting = sampled("cardLighting");
        params.scene.sampler = writer.samplerHandle({});
    } else {
        params.scene = bindLumenGlobalTrace(context, writer);
    }
    params.sky = bindLumenSky(context, writer);
    params.cardNormal = sampled("cardNormal");
    params.cardAlbedo = sampled("cardAlbedo");
    params.cardEmissive = sampled("cardEmissive");
    params.cardDirectLighting = sampled("cardDirectLighting");
    params.traceRadiance = readOutput("traceRadiance");
    params.filteredRadiance = readOutput("filteredRadiance");
    params.blueNoiseVec2 = writer.sampledImageHandle(blueNoiseVec2_.get());
    params.probeSHRed = outputBuffer(kSHNames[0]);
    params.probeSHGreen = outputBuffer(kSHNames[1]);
    params.probeSHBlue = outputBuffer(kSHNames[2]);
    params.outputTrace = writeOutput("traceRadiance");
    params.outputFiltered = writeOutput("filteredRadiance");
    params.outputSHRed = params.probeSHRed;
    params.outputSHGreen = params.probeSHGreen;
    params.outputSHBlue = params.probeSHBlue;
    params.outputIndirect = writeOutput(kRadiosityHistoryNames[0]);
    params.finalLighting = writeOutput(kRadiosityHistoryNames[1]);
    params.atlasSize = layout_.atlasSize;
    params.tileResolution = layout_.tileResolution;
    params.clipmapCount = clipmapCount;
    params.maxTraceDistance = layout_.maxTraceDistance;
    params.viewFrameIndex = static_cast<uint32_t>(context.frameIndex());
    params.maxRayIntensity = layout_.maxRayIntensity;
    return params;
}

Result<> LumenRadiosityPass::executePersistent(RenderGraphExecutionContext& context, ParameterWriter& writer,
    uint32_t clipmapCount, RadiositySkyVersion sky)
{
    auto& commands = context.commandBuffer();
    if (!RenderFrameContext::from(commands)) {
        spdlog::error("Persistent Lumen Radiosity requires a tracked render frame");
        return makeError(Error::Unsupported);
    }

    const auto outputBuffer = [&](const char* name) { return writer.buffer(context.outputBuffer(name).buffer()); };
    const PersistentRadiosityAtlas atlas{context.outputTexture("indirectIrradiance").texture()->memoryInfo().allocationId, sky};
    const bool cacheInitialized = *initializedAtlas_ == atlas;
    const auto* world = context.world();
    const float sunIrradianceMax = world ? world->sunIrradianceMax() : 0.0f;
    const bool consecutive = cacheInitialized && lastPersistentFrame_ + 1 == context.frameIndex();
    const bool sunJump = consecutive && lumenGlobalSunLightingChanged(previousSunIrradianceMax_, sunIrradianceMax);
    const LumenCelestialMotionSample celestialSample = world
        ? sampleLumenCelestialMotion(world->environmentSnapshot(), sunIrradianceMax)
        : LumenCelestialMotionSample{};
    float fastUpdate = celestialMotion_.update(celestialSample, consecutive, 0.85f);
    const uint32_t burstBudget = std::max(layout_.maxCardsPerFrame, layout_.lightingBurstMaxCardsPerFrame);
    if (sunJump) {
        celestialMotion_.triggerBurst();
        sunJumpSweepRemaining_ = std::min(8u, std::max(1u, (layout_.capacity() + burstBudget - 1u) / burstBudget));
    } else if (!consecutive) {
        sunJumpSweepRemaining_ = 0u;
    }
    if (sunJumpSweepRemaining_ > 0u) {
        fastUpdate = 2.0f;
        --sunJumpSweepRemaining_;
    }
    const uint32_t effectiveMaxCardsPerFrame = fastUpdate >= 0.25f && layout_.lightingBurstMaxCardsPerFrame > layout_.maxCardsPerFrame
        ? layout_.lightingBurstMaxCardsPerFrame
        : layout_.maxCardsPerFrame;
    lastPersistentFrame_ = context.frameIndex();
    previousSunIrradianceMax_ = sunIrradianceMax;

    PersistentRadiosityParams params{
        .lighting = bindParams(context, writer, clipmapCount),
        .scheduledCards = outputBuffer("scheduledCards"),
        .refreshCards = outputBuffer("refreshCards"),
        .updateState = outputBuffer("updateState"),
    };
    params.lighting.scene.cardLighting = writer.sampledImageHandle(context.outputTexture("lighting").view());
    if (layout_.surfaceCachePreCombinedIndirect) {
        // Carry Surface Cache's pre-combined lighting on the otherwise unused persistent previousIndirect slot.
        params.lighting.previousIndirect = writer.sampledImageHandle(context.inputTexture("cardLighting").view());
    }
    // Fresh/reset cards use the direct-only prepass until they have a valid phase.
    params.lighting.historyValid = 1u;
    params.lighting.traceValid = 1u;
    params.lighting.fastUpdateAmount = fastUpdate;
    RadiosityScheduleParams schedule{
        .cards = params.lighting.scene.cards,
        .cardScene = params.lighting.scene.cardScene,
        .domains = layout_.hardwareRayTracing ? writer.buffer(hwrtScheduleDomain_.get()) : params.lighting.scene.domains,
        .cardUpdates = writer.buffer(context.inputBuffer("cardUpdates").buffer()),
        .cardState = outputBuffer("cardState"),
        .scheduledCards = params.scheduledCards,
        .refreshCards = params.refreshCards,
        .updateState = params.updateState,
        .indirectArgs = outputBuffer("indirectArgs"),
        .updateStatistics = outputBuffer("updateStatistics"),
        .capacity = layout_.capacity(),
        .maxCardsPerFrame = effectiveMaxCardsPerFrame,
        .tileResolution = layout_.tileResolution,
        .cacheInitialized = cacheInitialized,
        // UE reserves zero for a card that has never received lighting.
        .frameIndex = static_cast<uint32_t>(context.frameIndex() % UINT32_MAX) + 1u,
    };
    if (const auto* view = context.viewConstants()) {
        schedule.hasCamera = 1u;
        std::ranges::copy(view->current.eye, schedule.cameraEye.begin());
        const auto asVector = [](const float (&xyz)[4]) { return float3(xyz[0], xyz[1], xyz[2]); };
        const auto& camera = view->current;
        const auto planes = gpuSceneLightFrustumPlanes(asVector(camera.eye), asVector(camera.center),
            asVector(camera.upProjection), camera.viewport[0], camera.viewport[3],
            camera.clipOrtho[0], camera.clipOrtho[1], camera.upProjection[3] > 0.5f ? camera.clipOrtho[2] : 0.0f);
        for (size_t i = 0; i < planes.size(); ++i) {
            const auto& plane = planes[i];
            const float length = std::sqrt(plane.x * plane.x + plane.y * plane.y + plane.z * plane.z);
            const float scale = length > 0.0f ? -1.0f / length : 0.0f;
            schedule.cameraPlanes[i] = {plane.x * scale, plane.y * scale, plane.z * scale, plane.w * scale};
        }
    }

    const auto encodedSchedule = writer.encode(schedule, kRadiosityScheduleABI);
    if (!encodedSchedule) { return makeError(encodedSchedule.error()); }
    const auto encodedLighting = writer.encode(params, kRadiosityPersistentABI);
    if (!encodedLighting) { return makeError(encodedLighting.error()); }
    EncodedParameters encodedTrace = *encodedLighting;
    if (layout_.hardwareRayTracing) {
        auto hwScene = bindLumenHardwareTrace(context, writer, 0.05f, 0.01f, 0.10f, hardwareBindingMode_);
        if (!hwScene) { return makeError(hwScene.error()); }
        // Multi-bounce feedback: persistent probes trace against the persistent outgoing lighting atlas.
        hwScene->cardLighting = params.lighting.scene.cardLighting;
        if (layout_.hardwareAlphaTest) {
            auto hwMaterial = bindLumenHardwareMaterial(context, writer, &params.lighting.sky, hardwareBindingMode_);
            if (!hwMaterial) { return makeError(hwMaterial.error()); }
            const auto encodedHw = writer.encode(
                PersistentHardwareMaterialRadiosityTraceParams{*hwScene, *hwMaterial, params},
                kRadiosityPersistentHardwareMaterialABI);
            if (!encodedHw) { return makeError(encodedHw.error()); }
            encodedTrace = *encodedHw;
        } else {
            const auto encodedHw = writer.encode(
                PersistentHardwareRadiosityTraceParams{*hwScene, params}, kRadiosityPersistentHardwareABI);
            if (!encodedHw) { return makeError(encodedHw.error()); }
            encodedTrace = *encodedHw;
        }
    }
    const auto indirect = [&](ComputeKernel& kernel, const EncodedParameters& encodedParams,
        uint32_t argumentIndex, CommandBuffer& cmd) -> Result<> {
        constexpr uint32_t stride = 3u * sizeof(uint32_t);
        const auto args = context.outputBuffer("indirectArgs").buffer()->slice({argumentIndex * stride, stride});
        if (!args) { return makeError(args.error()); }
        return kernel.dispatchIndirect(cmd, encodedParams, *args);
    };

    using Access = RenderGraphResourceAccess;
    using Use = RenderGraphStageUse;
    constexpr Access read = Access::BufferStorageRead;
    constexpr Access write = Access::BufferStorageWrite;
    constexpr Access rw = Access::BufferStorageReadWrite;
    constexpr Access sample = Access::TextureSampleRead;
    constexpr Access imageWrite = Access::TextureStorageWrite;
    constexpr Access imageRW = Access::TextureStorageReadWrite;
    constexpr Access args = Access::BufferIndirectRead;
    const Use clearUses[]{{"updateState", write}};
    std::vector<Use> buildPriorityUses{{"cards", read}, {"cardScene", read}, {"cardUpdates", read},
        {"cardState", read}, {"updateState", rw}};
    if (!layout_.hardwareRayTracing) { buildPriorityUses.push_back({"domain", read}); }
    const Use selectPriorityUses[]{{"updateState", rw}};
    std::vector<Use> listUses{{"cards", read}, {"cardScene", read}, {"cardUpdates", read},
        {"cardState", rw}, {"updateState", rw}, {"scheduledCards", write}, {"refreshCards", write}};
    if (!layout_.hardwareRayTracing) { listUses.push_back({"domain", read}); }
    const Use finishUses[]{{"cardScene", read}, {"updateState", read}, {"indirectArgs", write}, {"updateStatistics", write}};
    std::vector<Use> refreshUses{{"indirectArgs", args}, {"updateState", read}, {"refreshCards", read},
        {"cardDepth", sample}, {"cardAlbedo", sample}, {"cardEmissive", sample}, {"cardDirectLighting", sample},
        {"traceRadiance", imageWrite}, {"filteredRadiance", imageWrite},
        {"probeSHRed", write}, {"probeSHGreen", write}, {"probeSHBlue", write},
        {"indirectIrradiance", layout_.surfaceCachePreCombinedIndirect ? imageWrite : imageRW},
        {"lighting", imageWrite}};
    if (layout_.surfaceCachePreCombinedIndirect) {
        refreshUses.push_back({"cardLighting", sample});
    }
    std::vector<Use> traceUses;
    if (layout_.hardwareRayTracing) {
        traceUses = {{"indirectArgs", args}, {"updateState", read}, {"scheduledCards", read},
            {"accelerationStructure", Access::AccelerationStructureShaderRead},
            {"cardScene", read}, {"cards", read}, {"cardDepth", sample}, {"cardNormal", sample},
            {"lighting", sample}, {"traceRadiance", imageWrite}};
    } else {
        traceUses = {{"indirectArgs", args}, {"updateState", read}, {"scheduledCards", read},
            {"pageTable", sample}, {"pageAtlas", sample}, {"coarseMip", sample}, {"domain", read}, {"objectGrid", read},
            {"objectGridScene", read}, {"cardScene", read}, {"cards", read}, {"cardDepth", sample}, {"cardNormal", sample},
            {"lighting", sample}, {"traceRadiance", imageWrite}};
    }
    const Use filterUses[]{{"indirectArgs", args}, {"updateState", read}, {"scheduledCards", read},
        {"cards", read}, {"cardDepth", sample}, {"cardNormal", sample},
        {"traceRadiance", sample}, {"filteredRadiance", imageWrite}};
    const Use shUses[]{{"indirectArgs", args}, {"updateState", read}, {"scheduledCards", read},
        {"cards", read}, {"cardDepth", sample}, {"cardNormal", sample}, {"filteredRadiance", sample},
        {"probeSHRed", write}, {"probeSHGreen", write}, {"probeSHBlue", write}};
    const Use integrateUses[]{{"indirectArgs", args}, {"updateState", read}, {"scheduledCards", read},
        {"cards", read}, {"cardDepth", sample}, {"cardNormal", sample}, {"cardAlbedo", sample}, {"cardEmissive", sample},
        {"cardDirectLighting", sample}, {"probeSHRed", read}, {"probeSHGreen", read}, {"probeSHBlue", read},
        {"indirectIrradiance", imageRW}, {"lighting", imageWrite}};
    const Use publishIndirectUses[]{{"indirectIrradiance", Access::TextureTransferRead},
        {"publishedIndirect", Access::TextureTransferWrite}};
    const uint32_t slotGroups = (schedule.capacity + 63u) / 64u;
    std::vector<RenderGraphStage> stages{
        {"Clear card update counters", clearUses,
            [&](CommandBuffer& cmd) { return clearSchedule_.dispatch(cmd, *encodedSchedule, 1); }},
        {"Build card update priority histogram", buildPriorityUses,
            [&](CommandBuffer& cmd) { return buildPriority_.dispatch(cmd, *encodedSchedule, slotGroups); }},
        {"Select card priority budget", selectPriorityUses,
            [&](CommandBuffer& cmd) { return selectPriority_.dispatch(cmd, *encodedSchedule, 1); }},
        {"Compact card update lists", listUses,
            [&](CommandBuffer& cmd) { return buildCardLists_.dispatch(cmd, *encodedSchedule, slotGroups); }},
        {"Publish card update dispatches and statistics", finishUses,
            [&](CommandBuffer& cmd) { return finishSchedule_.dispatch(cmd, *encodedSchedule, 1); }},
        {layout_.surfaceCachePreCombinedIndirect ? "Clear reset cards and publish pre-combined lighting" :
            "Refresh invalidated and directly relit card lighting", refreshUses,
            [&](CommandBuffer& cmd) { return indirect(refreshCards_, *encodedLighting, 0, cmd); }},
        {"Trace selected card probes", traceUses, [&](CommandBuffer& cmd) { return indirect(trace_, encodedTrace, 1, cmd); }},
        {"Filter selected card probes", filterUses, [&](CommandBuffer& cmd) { return indirect(filter_, *encodedLighting, 1, cmd); }},
        {"Convert selected card probes to SH", shUses, [&](CommandBuffer& cmd) { return indirect(convertToSH_, *encodedLighting, 2, cmd); }},
        {"Accumulate selected card irradiance and combine outgoing lighting", integrateUses,
            [&](CommandBuffer& cmd) { return indirect(integrate_, *encodedLighting, 1, cmd); }},
    };
    std::vector<RenderGraphTextureImport> importedTextures;
    std::string indirectHistoryKey;
    HistoryTextureRef currentHistory{};
    if (layout_.surfaceCachePreCombinedIndirect) {
        auto& graphHistory = context.graphHistoryResources();
        indirectHistoryKey = context.passName() + "." + std::string(kRadiosityHistoryNames[0]);
        const uint32_t edge = layout_.atlasSize;
        const TextureDesc historyDesc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage | TextureUsageBits::TransferDestination,
            .format = Format::RGBA16Sfloat, .width = edge, .height = edge, .depth = 1, .mipCount = 1, .layerCount = 1,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy};
        if (auto result = graphHistory.ensureTexture(indirectHistoryKey, historyDesc,
                TextureViewDesc{.format = historyDesc.format}); !result) {
            return result;
        }
        currentHistory = graphHistory.texture(indirectHistoryKey, HistorySlot::Current);
        importedTextures.push_back({"publishedIndirect", currentHistory.texture, currentHistory.view,
            currentHistory.state, ResourceState::ShaderRead});
        stages.push_back({"Publish indirect irradiance history", publishIndirectUses,
            [&, edge](CommandBuffer& cmd) {
                return cmd.copyTexture(TextureCopyDesc{
                    .source = context.outputTexture("indirectIrradiance").texture(),
                    .destination = currentHistory.texture,
                    .width = edge,
                    .height = edge,
                    .depth = 1,
                });
            }});
    }
    if (auto result = context.executeStages(stages, {}, importedTextures); !result) { return result; }
    if (layout_.surfaceCachePreCombinedIndirect) {
        if (auto result = context.graphHistoryResources().publishTextureState(commands, indirectHistoryKey,
                HistorySlot::Current, ResourceState::ShaderRead, true); !result) {
            return result;
        }
    }
    if (cacheInitialized) { return {}; }
    return commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
        [initialized = initializedAtlas_, atlas]() { *initialized = atlas; }, [] {}));
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenRadiosityPass()
{
    return std::make_unique<LumenRadiosityPass>();
}

} // namespace metallic::render::builtin_pass
