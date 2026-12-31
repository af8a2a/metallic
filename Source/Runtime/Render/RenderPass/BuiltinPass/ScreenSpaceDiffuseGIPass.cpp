#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenBlueNoise.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenLightingHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/ScreenSpaceDiffuseGIParameters.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/Scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

namespace metallic::render::builtin_pass {
namespace {

struct ScreenSpaceGIHistoryState {
    uint64_t reprojectionRevision = 0;
    uint64_t sceneIdentity = 0;
    uint64_t sceneLifetimeRevision = 0;
    uint64_t sceneStructuralRevision = 0;
    uint64_t sceneContentRevision = 0;
    uint64_t visibilityRevision = 0;
    uint64_t nonSunLightingRevision = 0;
    uint64_t environmentRevision = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t halfWidth = 0;
    uint32_t halfHeight = 0;
    uint32_t cameraCutSerial = 0;
    uint32_t resetSerial = 0;
    bool preExposedHdr = false;
    bool hasShortRangeAO = false;
    bool operator==(const ScreenSpaceGIHistoryState&) const = default;
};

float readSsgiFloatProperty(const RenderGraphProperties& props, const char* key, float fallback, float lo, float hi)
{
    if (!props.is_object()) { return fallback; }
    const auto it = props.find(key);
    if (it == props.end() || !it->is_number()) { return fallback; }
    const float value = it->get<float>();
    return std::clamp(std::isfinite(value) ? value : fallback, lo, hi);
}

uint32_t readSsgiUIntProperty(const RenderGraphProperties& props, const char* key, uint32_t fallback, uint32_t lo, uint32_t hi)
{
    if (!props.is_object()) { return fallback; }
    const auto it = props.find(key);
    if (it == props.end() || !it->is_number()) { return fallback; }
    const int64_t raw = it->is_number_integer() ? it->get<int64_t>() : static_cast<int64_t>(it->get<float>());
    const uint32_t clamped = raw <= 0 ? 0u : static_cast<uint32_t>(std::min<int64_t>(raw, hi));
    return std::clamp(clamped, lo, hi);
}

class ScreenSpaceDiffuseGIPass final : public ComputePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }
    bool supportsAsyncQueue() const override { return true; }
    QueueType queueType() const override { return QueueType::Graphics; }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }

    Result<> declareResourceRequests(
        const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder,
        std::string& log) override
    {
        if (!enabledProperty()) {
            return {};
        }
        auto* environmentSubsystem = context.subsystem<EnvironmentLightingSubsystem>();
        const scene::Scene* scene = context.runtimeScene();
        if (environmentSubsystem == nullptr || (scene == nullptr && context.world() == nullptr) ||
            context.subsystems() == nullptr) {
            return {};
        }
        const auto worldEnvironment = resolveWorldEnvironment(scene, context.world());
        std::array<double, 3> observer{0.0, 0.0, 0.0};
        if (const auto* view = context.viewConstants()) {
            observer = {view->current.eye[0], view->current.eye[1], view->current.eye[2]};
        }
        auto declared = environmentSubsystem->declareEnvironmentRequest(
            context,
            builder,
            EnvironmentRequest{
                .environment = worldEnvironment,
                .observerWorldMetres = observer,
                .viewId = context.viewKey(),
                .needCelestial = false,
                .needAerialBuffer = false,
                .observerHysteresisMetres = 100.0,
            },
            log);
        return declared ? Result<>{} : makeError(declared.error());
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        using Access = RenderGraphResourceAccess;
        RenderPassReflection reflection;
        const Format hdrFormat = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;

        auto& sceneColor = reflection.addTextureInput("sceneColor", "Linear HDR scene color from Deferred")
            .sampledRead();
        sceneColor.format = hdrFormat;
        sceneColor.usage = sceneColor.usage | TextureUsageBits::TransferSource;
        sceneColor.stageAccess(Access::TextureTransferRead);

        auto& depth = reflection.addTextureInput("depth", "Current full-resolution reversed-Z depth")
            .sampledRead();
        depth.format = Format::D32Sfloat;

        auto& normal = reflection.addTextureInput("normal", "Current receiver world shading normal")
            .sampledRead();
        // Accept both RGBA16Sfloat (default) and RGBA8Snorm (compactLumenReceivers).
        normal.format = Format::Unknown;

        auto& diffuseAlbedo = reflection.addTextureInput("diffuseAlbedo", "Unoccluded diffuse receiver albedo and validity")
            .sampledRead();
        // Accept both RGBA16Sfloat (default) and RGBA8Unorm (compactLumenReceivers).
        diffuseAlbedo.format = Format::Unknown;

        auto& motionVectors = reflection.addTextureInput("motionVectors", "Optional UV-space motion vectors to previous frame")
            .sampledRead()
            .setOptional();
        motionVectors.format = Format::RG16Sfloat;

        auto& aoRaw = reflection.addTextureInput("shortRangeAORaw", "Optional half-resolution packed world-space bent normal from LumenShortRangeAOPass")
            .sampledRead()
            .setOptional();
        aoRaw.format = Format::R32Uint;
        aoRaw.matchOutputExtent = false;

        reflection.addBufferInput("skyIrradianceSH", "Optional override 9-band Sky SH irradiance buffer (uses EnvironmentLightingSubsystem when unbound)")
            .buffer(0, 16u)
            .shaderRead()
            .setOptional();

        auto& halfColorDepth = reflection.addTextureOutput("halfColorDepth", "Half-resolution pre-exposed radiance and closest linear depth")
            .storageWrite()
            .stageAccess(Access::TextureSampleRead)
            .transient(RenderGraphInitialization::FullOverwrite);
        halfColorDepth.format = Format::RGBA16Sfloat;
        halfColorDepth.matchOutputExtent = false;
        halfColorDepth.extentSourceInput = "depth";
        halfColorDepth.extentDivisor = 2u;

        auto& rawGI = reflection.addTextureOutput("rawGI", "Half-resolution unfiltered 1-bounce screen-space diffuse GI")
            .storageWrite()
            .stageAccess(Access::TextureSampleRead)
            .transient(RenderGraphInitialization::FullOverwrite);
        rawGI.format = Format::RGBA16Sfloat;
        rawGI.colorEncoding = DisplayColorEncoding::SceneLinear;
        rawGI.matchOutputExtent = false;
        rawGI.extentSourceInput = "depth";
        rawGI.extentDivisor = 2u;

        auto& color = reflection.addTextureOutput("color", "Linear HDR scene color with Short-Range AO and 1-bounce Screen-Space Diffuse GI")
            .storageWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        color.format = hdrFormat;
        color.colorEncoding = DisplayColorEncoding::SceneLinear;
        color.usage = color.usage | TextureUsageBits::TransferDestination;
        color.stageAccess(Access::TextureTransferWrite);

        return reflection;
    }

    std::vector<RenderGraphPassThrough> passThroughOutputs(const RenderGraphCompileContext&) const override
    {
        if (enabledProperty()) { return {}; }
        return {{"sceneColor", "color"}};
    }

    std::vector<std::string> unusedInputs(const RenderGraphCompileContext&) const override
    {
        if (enabledProperty()) { return {}; }
        return {"depth", "normal", "diffuseAlbedo", "motionVectors", "shortRangeAORaw", "skyIrradianceSH"};
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        const auto* source = context.input("sceneColor");
        auto* color = context.output("color");
        if (source != nullptr && color != nullptr && source != color) {
            color->colorEncoding = source->colorEncoding;
            color->hdrPreExposure = preExposedHdrEnabled() ? source->hdrPreExposure : 1.0f;
        }
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeBoolSetting("enabled", "Enable Screen-Space Diffuse GI & Short-Range AO", true, true),
            runtimeBoolSetting("enableGI", "Enable 1-Bounce Diffuse GI", true, true),
            runtimeFloatSetting("giIntensity", "1-Bounce GI Intensity", 1.0f, 0.0f, 3.0f),
            runtimeFloatSetting("aoStrength", "Short-Range AO Strength", 1.0f, 0.0f, 1.0f),
            runtimeIntSetting("rayCount", "Rays Per Half-Res Pixel", 4, 2, 8),
            runtimeIntSetting("stepsPerRay", "March Steps Per Ray", 8, 4, 16),
            runtimeFloatSetting("maxTraceDistance", "Max World Trace Distance (m)", 24.0f, 2.0f, 80.0f),
            runtimeFloatSetting("maxScreenFraction", "Max Screen Trace Fraction", 0.22f, 0.05f, 0.50f),
            runtimeFloatSetting("thicknessMeters", "Min Surface Thickness (m)", 0.25f, 0.05f, 4.0f),
            runtimeFloatSetting("relativeThickness", "Relative Depth Thickness", 0.08f, 0.01f, 0.30f),
            runtimeFloatSetting("maxRayLuminance", "Firefly Clamp Luminance", 4.0f, 0.5f, 32.0f),
            runtimeFloatSetting("maxHistoryFrames", "Temporal History Frames", 12.0f, 2.0f, 32.0f),
            runtimeFloatSetting("fadeStartDistance", "Distance Fade Start (m)", 140.0f, 10.0f, 2000.0f),
            runtimeFloatSetting("fadeEndDistance", "Distance Fade End (m)", 240.0f, 20.0f, 4000.0f),
            runtimeActionCounterSetting("resetSerial", "Reset GI History", true),
        };
    }

    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        const bool preExposed = preExposedHdrEnabled();
        const bool enabled = enabledProperty();
        if (device_ == nullptr || preExposed != compiledPreExposedHdr_ || (enabled && !downsampleKernel_.valid())) {
            return compile(context, log);
        }
        return {};
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        const auto preExposedIt = properties().find("preExposedHdr");
        if (preExposedIt != properties().end() && !preExposedIt->is_boolean()) {
            log = "ScreenSpaceDiffuseGIPass preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        if (context.device == nullptr || context.graphicsQueue == nullptr) {
            log = "ScreenSpaceDiffuseGIPass requires a device and graphics queue";
            return makeError(Error::InvalidArgument);
        }

        device_ = context.device;
        compiledPreExposedHdr_ = preExposedHdrEnabled();
        lastHistoryState_.reset();
        lastFrame_ = 0;
        lastHdrPreExposure_ = 1.0f;
        previousSunIrradianceMax_ = 0.0f;

        if (!enabledProperty()) {
            downsampleKernel_.clear();
            traceKernel_.clear();
            temporalKernel_.clear();
            compositeKernel_.clear();
            blueNoiseVec2_.reset();
            return {};
        }

        auto blueNoise = loadLumenBlueNoise(*device_, *context.graphicsQueue, LumenBlueNoise::Vec2, log);
        if (!blueNoise) { return makeError(blueNoise.error()); }
        blueNoiseVec2_ = std::move(*blueNoise);

        if (auto r = history_.initialize(*device_); !r) { return r; }

        const auto paramsAbi = parameterAbi<ScreenSpaceDiffuseGIParams>(kScreenSpaceDiffuseGIABI);
        const auto compileStage = [&](const char* entry, const char* debugName, ComputeKernel& outKernel) {
            return ShaderRegistry::instance().getComputeKernel(
                *device_,
                {.moduleName = "Features/Lighting/ScreenSpaceDiffuseGI",
                 .entryPointName = entry,
                 .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = paramsAbi, .debugName = debugName},
                outKernel,
                log);
        };
        if (auto r = compileStage("ssgiDownsampleMain", "ScreenSpaceGIDownsample", downsampleKernel_); !r) { return r; }
        if (auto r = compileStage("ssgiTraceMain", "ScreenSpaceGITrace", traceKernel_); !r) { return r; }
        if (auto r = compileStage("ssgiTemporalMain", "ScreenSpaceGITemporal", temporalKernel_); !r) { return r; }
        return compileStage("ssgiCompositeMain", "ScreenSpaceGIComposite", compositeKernel_);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        const auto sceneColor = context.inputTexture("sceneColor");
        const auto colorOut = context.outputTexture("color");
        if (!sceneColor.valid() || !colorOut.valid()) {
            return makeError(Error::InvalidArgument);
        }

        const bool enabled = boolProperty(&context.properties(), "enabled", true);
        const auto* sceneColorRes = context.input("sceneColor");
        const bool isSceneLinear = sceneColorRes != nullptr &&
            (sceneColorRes->colorEncoding == DisplayColorEncoding::SceneLinear ||
             sceneColorRes->colorEncoding == DisplayColorEncoding::ExposedLinear);

        if (!enabled || !isSceneLinear || !downsampleKernel_.valid()) {
            history_.invalidateAll();
            lastHistoryState_.reset();
            if (context.isOutputPassThrough("color")) {
                return {};
            }
            const std::array copyUses{
                RenderGraphStageUse{"sceneColor", RenderGraphResourceAccess::TextureTransferRead},
                RenderGraphStageUse{"color", RenderGraphResourceAccess::TextureTransferWrite},
            };
            const RenderGraphStage stages[]{
                {"ScreenSpaceGI bypass copy", copyUses, [&](CommandBuffer& cmd) {
                    return cmd.copyTexture(TextureCopyDesc{
                        .source = sceneColor.texture(),
                        .destination = colorOut.texture(),
                        .width = colorOut.desc().width,
                        .height = colorOut.desc().height,
                        .depth = 1u,
                    });
                }},
            };
            return context.executeStages(stages);
        }

        auto* viewBuf = context.viewConstantsBuffer();
        const auto* view = context.viewConstants();
        if (viewBuf == nullptr || view == nullptr) {
            spdlog::error("ScreenSpaceDiffuseGIPass requires graph view constants");
            return makeError(Error::InvalidArgument);
        }

        const auto depth = context.inputTexture("depth");
        const auto normal = context.inputTexture("normal");
        const auto diffuseAlbedo = context.inputTexture("diffuseAlbedo");
        const auto motionVectors = context.inputTexture("motionVectors");
        const auto shortRangeAORaw = context.inputTexture("shortRangeAORaw");
        const auto skySHOverride = context.inputBuffer("skyIrradianceSH");
        const auto halfColorDepth = context.outputTexture("halfColorDepth");
        const auto rawGI = context.outputTexture("rawGI");

        const uint32_t fullWidth = colorOut.desc().width;
        const uint32_t fullHeight = colorOut.desc().height;
        const uint32_t halfWidth = halfColorDepth.desc().width;
        const uint32_t halfHeight = halfColorDepth.desc().height;
        if (fullWidth == 0u || fullHeight == 0u || halfWidth == 0u || halfHeight == 0u ||
            depth.desc().width != fullWidth || depth.desc().height != fullHeight ||
            normal.desc().width != fullWidth || normal.desc().height != fullHeight ||
            diffuseAlbedo.desc().width != fullWidth || diffuseAlbedo.desc().height != fullHeight) {
            return makeError(Error::InvalidArgument);
        }

        const bool hasMotion = motionVectors.valid() && motionVectors.view() != nullptr &&
            motionVectors.desc().width == fullWidth && motionVectors.desc().height == fullHeight;
        const bool hasShortRangeAO = shortRangeAORaw.valid() && shortRangeAORaw.view() != nullptr &&
            shortRangeAORaw.desc().width == halfWidth && shortRangeAORaw.desc().height == halfHeight;

        const auto* world = context.world();
        const auto* scene = world != nullptr ? world->scene() : context.runtimeScene();
        const auto* globalHistory = context.historyResources();
        const float sunIrradianceMax = world != nullptr ? world->sunIrradianceMax() : 0.0f;
        const uint32_t resetSerial = readSsgiUIntProperty(context.properties(), "resetSerial", 0u, 0u, UINT32_MAX);

        const ScreenSpaceGIHistoryState currentState{
            .reprojectionRevision = globalHistory != nullptr
                ? globalHistory->motionReprojectionInvalidationRevision() : 0u,
            .sceneIdentity = scene != nullptr ? scene->resourceIdentity() : 0u,
            .sceneLifetimeRevision = scene != nullptr ? scene->sceneGraph().lifetimeRevision() : 0u,
            .sceneStructuralRevision = scene != nullptr ? scene->sceneGraph().structuralRevision() : 0u,
            .sceneContentRevision = scene != nullptr ? scene->contentRevision() : 0u,
            .visibilityRevision = scene != nullptr ? scene->visibilityRevision() : 0u,
            .nonSunLightingRevision = world != nullptr ? world->nonSunLightingRevision() : 0u,
            .environmentRevision = world != nullptr ? world->environmentRevision() : 0u,
            .width = fullWidth,
            .height = fullHeight,
            .halfWidth = halfWidth,
            .halfHeight = halfHeight,
            .cameraCutSerial = view->frame[3],
            .resetSerial = resetSerial,
            .preExposedHdr = compiledPreExposedHdr_,
            .hasShortRangeAO = hasShortRangeAO,
        };

        const bool historyReset = !lastHistoryState_.has_value() ||
            *lastHistoryState_ != currentState ||
            lastFrame_ + 1u != context.frameIndex() ||
            view->frame[1] == 0u ||
            (world != nullptr && lumenGlobalSunLightingChanged(previousSunIrradianceMax_, sunIrradianceMax));

        history_.beginFrame(context.frameIndex());
        if (historyReset) {
            history_.invalidateAll();
        }

        const std::string historyPrefix = "ScreenSpaceDiffuseGI." + context.passName() + ".";
        const std::string giKey = historyPrefix + "gi";
        const std::string aoKey = historyPrefix + "ao";
        const std::string geomKey = historyPrefix + "geometry";
        const std::array<std::string, 3> historyKeys{giKey, aoKey, geomKey};
        const std::array<Format, 3> historyFormats{Format::RGBA16Sfloat, Format::R32Uint, Format::R32Uint};

        for (size_t i = 0; i < historyKeys.size(); ++i) {
            const TextureDesc histDesc{
                .type = TextureType::Texture2D,
                .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
                .format = historyFormats[i],
                .width = halfWidth,
                .height = halfHeight,
                .depth = 1u,
                .mipCount = 1u,
                .layerCount = 1u,
                .memoryLocation = MemoryLocation::Device,
            };
            if (auto r = history_.ensureTexture(historyKeys[i], histDesc, TextureViewDesc{.format = historyFormats[i]}); !r) {
                return r;
            }
        }

        const auto currGI = history_.texture(giKey, HistorySlot::Current);
        const auto currAO = history_.texture(aoKey, HistorySlot::Current);
        const auto currGeom = history_.texture(geomKey, HistorySlot::Current);
        const auto prevGI = history_.texture(giKey, HistorySlot::Previous);
        const auto prevAO = history_.texture(aoKey, HistorySlot::Previous);
        const auto prevGeom = history_.texture(geomKey, HistorySlot::Previous);
        if (currGI.texture == nullptr || currGI.view == nullptr ||
            currAO.texture == nullptr || currAO.view == nullptr ||
            currGeom.texture == nullptr || currGeom.view == nullptr) {
            return makeError(Error::Failure);
        }

        const bool historyValid = !historyReset &&
            prevGI.valid && prevGI.texture != nullptr && prevGI.view != nullptr &&
            prevGI.writtenFrameIndex + 1u == context.frameIndex() &&
            prevAO.valid && prevAO.texture != nullptr && prevAO.view != nullptr &&
            prevAO.writtenFrameIndex + 1u == context.frameIndex() &&
            prevGeom.valid && prevGeom.texture != nullptr && prevGeom.view != nullptr &&
            prevGeom.writtenFrameIndex + 1u == context.frameIndex();

        Buffer* skySHBuffer = nullptr;
        float envIntensity = 1.0f;
        float envRotationRad = 0.0f;
        if (skySHOverride.valid() && skySHOverride.buffer() != nullptr && skySHOverride.desc().size >= 9u * 16u) {
            skySHBuffer = skySHOverride.buffer();
            envIntensity = readSsgiFloatProperty(context.properties(), "environmentIntensity", 1.0f, 0.0f, 1e6f);
        } else if (const auto* envResources = context.resources<EnvironmentResourceSet>()) {
            const auto& lighting = envResources->lighting;
            if (lighting.settings.enabled && lighting.sphericalHarmonicsBuffer != nullptr && lighting.settings.intensity > 0.0f) {
                skySHBuffer = lighting.sphericalHarmonicsBuffer;
                envIntensity = lighting.settings.intensity;
                envRotationRad = lighting.settings.rotationDegrees * (std::numbers::pi_v<float> / 180.0f);
            }
        }

        const float safePreExposure = (compiledPreExposedHdr_ && sceneColorRes != nullptr &&
            std::isfinite(sceneColorRes->hdrPreExposure) && sceneColorRes->hdrPreExposure > 0.0f)
            ? sceneColorRes->hdrPreExposure : 1.0f;
        const float prevToCurrExposureScale = (compiledPreExposedHdr_ && !historyReset && lastHdrPreExposure_ > 0.0f)
            ? (safePreExposure / lastHdrPreExposure_) : 1.0f;

        const float maxRayLuminance = readSsgiFloatProperty(context.properties(), "maxRayLuminance", 4.0f, 0.5f, 32.0f);
        float fireflyMaxLuminance = maxRayLuminance;
        if (!compiledPreExposedHdr_) {
            const float refPreExp = computeSceneHdrPreExposure(world, scene);
            if (std::isfinite(refPreExp) && refPreExp > 1e-6f) {
                fireflyMaxLuminance = maxRayLuminance / refPreExp;
            }
        }

        const bool enableGI = boolProperty(&context.properties(), "enableGI", true);
        const float fadeStart = readSsgiFloatProperty(context.properties(), "fadeStartDistance", 140.0f, 1.0f, 5000.0f);
        const float fadeEnd = std::max(
            readSsgiFloatProperty(context.properties(), "fadeEndDistance", 240.0f, 2.0f, 10000.0f),
            fadeStart + 1.0f);

        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) { return makeError(registry.error()); }
        auto& commands = context.commandBuffer();
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));

        const ShaderSampledImage dummySampled = writer.sampledImageHandle(sceneColor.view());
        ScreenSpaceDiffuseGIParams params{};
        params.sceneColor = writer.sampledImageHandle(sceneColor.view());
        params.depth = writer.sampledImageHandle(depth.view());
        params.normal = writer.sampledImageHandle(normal.view());
        params.diffuseAlbedo = writer.sampledImageHandle(diffuseAlbedo.view());
        params.motionVectors = hasMotion ? writer.sampledImageHandle(motionVectors.view()) : dummySampled;
        params.shortRangeAORaw = hasShortRangeAO ? writer.sampledImageHandle(shortRangeAORaw.view()) : dummySampled;
        params.blueNoiseVec2 = writer.sampledImageHandle(blueNoiseVec2_.get());
        params.halfColorDepthRead = writer.sampledImageHandle(halfColorDepth.view());
        params.rawGIRead = writer.sampledImageHandle(rawGI.view());
        params.prevGI = historyValid ? writer.sampledImageHandle(prevGI.view) : params.rawGIRead;
        params.prevAO = historyValid ? writer.sampledImageHandle(prevAO.view) : params.shortRangeAORaw;
        params.prevGeometry = historyValid ? writer.sampledImageHandle(prevGeom.view) : params.shortRangeAORaw;
        params.filteredGIRead = writer.sampledImageHandle(currGI.view);
        params.filteredAORead = writer.sampledImageHandle(currAO.view);
        params.filteredGeomRead = writer.sampledImageHandle(currGeom.view);
        params.halfColorDepthWrite = writer.storageImageHandle(halfColorDepth.view());
        params.rawGIWrite = writer.storageImageHandle(rawGI.view());
        params.currGIWrite = writer.storageImageHandle(currGI.view);
        params.currAOWrite = writer.storageImageHandle(currAO.view);
        params.currGeomWrite = writer.storageImageHandle(currGeom.view);
        params.colorOut = writer.storageImageHandle(colorOut.view());
        params.view = writer.buffer(viewBuf);
        params.skySH = skySHBuffer != nullptr ? writer.buffer(skySHBuffer) : params.view;
        params.fullWidth = fullWidth;
        params.fullHeight = fullHeight;
        params.halfWidth = halfWidth;
        params.halfHeight = halfHeight;
        params.flags =
            (historyValid ? kSSGIFlagHistoryValid : 0u) |
            (compiledPreExposedHdr_ ? kSSGIFlagPreExposedHdr : 0u) |
            (hasMotion ? kSSGIFlagHasMotion : 0u) |
            (hasShortRangeAO ? kSSGIFlagHasShortRangeAO : 0u) |
            (skySHBuffer != nullptr ? kSSGIFlagHasSkySH : 0u) |
            (enableGI ? kSSGIFlagEnableGI : 0u);
        params.rayCount = readSsgiUIntProperty(context.properties(), "rayCount", 4u, 2u, 8u);
        params.stepsPerRay = readSsgiUIntProperty(context.properties(), "stepsPerRay", 8u, 4u, 16u);
        params.frameIndex = view->frame[0];
        params.hdrPreExposure = safePreExposure;
        params.prevToCurrExposureScale = std::isfinite(prevToCurrExposureScale) && prevToCurrExposureScale > 0.0f
            ? prevToCurrExposureScale : 1.0f;
        params.fireflyMaxLuminance = fireflyMaxLuminance;
        params.giIntensity = readSsgiFloatProperty(context.properties(), "giIntensity", 1.0f, 0.0f, 3.0f);
        params.aoStrength = readSsgiFloatProperty(context.properties(), "aoStrength", 1.0f, 0.0f, 1.0f);
        params.maxTraceDistance = readSsgiFloatProperty(context.properties(), "maxTraceDistance", 24.0f, 2.0f, 80.0f);
        params.maxScreenFraction = readSsgiFloatProperty(context.properties(), "maxScreenFraction", 0.22f, 0.05f, 0.50f);
        params.thicknessMeters = readSsgiFloatProperty(context.properties(), "thicknessMeters", 0.25f, 0.05f, 4.0f);
        params.relativeThickness = readSsgiFloatProperty(context.properties(), "relativeThickness", 0.08f, 0.01f, 0.30f);
        params.maxHistoryFrames = readSsgiFloatProperty(context.properties(), "maxHistoryFrames", 12.0f, 1.0f, 32.0f);
        params.fadeStartDistance = fadeStart;
        params.fadeEndDistance = fadeEnd;
        params.envIntensity = envIntensity;
        params.envCosYaw = std::cos(envRotationRad);
        params.envSinYaw = std::sin(envRotationRad);

        const auto encoded = writer.encode(params, kScreenSpaceDiffuseGIABI);
        if (!encoded) { return makeError(encoded.error()); }

        using Access = RenderGraphResourceAccess;
        std::vector<RenderGraphTextureImport> imports{
            {"ssgiCurrGI", currGI.texture, currGI.view, currGI.state, ResourceState::ShaderRead},
            {"ssgiCurrAO", currAO.texture, currAO.view, currAO.state, ResourceState::ShaderRead},
            {"ssgiCurrGeom", currGeom.texture, currGeom.view, currGeom.state, ResourceState::ShaderRead},
        };
        if (historyValid) {
            imports.push_back({"ssgiPrevGI", prevGI.texture, prevGI.view, prevGI.state, ResourceState::ShaderRead});
            imports.push_back({"ssgiPrevAO", prevAO.texture, prevAO.view, prevAO.state, ResourceState::ShaderRead});
            imports.push_back({"ssgiPrevGeom", prevGeom.texture, prevGeom.view, prevGeom.state, ResourceState::ShaderRead});
        }

        const std::array downsampleUses{
            RenderGraphStageUse{"sceneColor", Access::TextureSampleRead},
            RenderGraphStageUse{"depth", Access::TextureSampleRead},
            RenderGraphStageUse{"halfColorDepth", Access::TextureStorageWrite},
        };
        const std::array traceUses{
            RenderGraphStageUse{"depth", Access::TextureSampleRead},
            RenderGraphStageUse{"normal", Access::TextureSampleRead},
            RenderGraphStageUse{"halfColorDepth", Access::TextureSampleRead},
            RenderGraphStageUse{"rawGI", Access::TextureStorageWrite},
        };
        std::vector<RenderGraphStageUse> temporalUses{
            {"depth", Access::TextureSampleRead},
            {"normal", Access::TextureSampleRead},
            {"halfColorDepth", Access::TextureSampleRead},
            {"rawGI", Access::TextureSampleRead},
            {"ssgiCurrGI", Access::TextureStorageWrite},
            {"ssgiCurrAO", Access::TextureStorageWrite},
            {"ssgiCurrGeom", Access::TextureStorageWrite},
        };
        if (hasMotion) {
            temporalUses.push_back({"motionVectors", Access::TextureSampleRead});
        }
        if (hasShortRangeAO) {
            temporalUses.push_back({"shortRangeAORaw", Access::TextureSampleRead});
        }
        if (historyValid) {
            temporalUses.push_back({"ssgiPrevGI", Access::TextureSampleRead});
            temporalUses.push_back({"ssgiPrevAO", Access::TextureSampleRead});
            temporalUses.push_back({"ssgiPrevGeom", Access::TextureSampleRead});
        }

        std::vector<RenderGraphStageUse> compositeUses{
            {"sceneColor", Access::TextureSampleRead},
            {"depth", Access::TextureSampleRead},
            {"normal", Access::TextureSampleRead},
            {"diffuseAlbedo", Access::TextureSampleRead},
            {"ssgiCurrGI", Access::TextureSampleRead},
            {"ssgiCurrAO", Access::TextureSampleRead},
            {"ssgiCurrGeom", Access::TextureSampleRead},
            {"color", Access::TextureStorageWrite},
        };
        if (skySHOverride.valid()) {
            compositeUses.push_back({"skyIrradianceSH", Access::BufferShaderRead});
        }

        const uint32_t halfGroupsX = (halfWidth + 7u) / 8u;
        const uint32_t halfGroupsY = (halfHeight + 7u) / 8u;
        const uint32_t fullGroupsX = (fullWidth + 7u) / 8u;
        const uint32_t fullGroupsY = (fullHeight + 7u) / 8u;

        const std::array<RenderGraphStage, 4> stages{
            RenderGraphStage{"SSGI downsample", downsampleUses, [&](CommandBuffer& cmd) {
                auto scope = context.profileScope(cmd, "SSGI downsample");
                return downsampleKernel_.dispatch(cmd, *encoded, halfGroupsX, halfGroupsY, 1u);
            }},
            RenderGraphStage{"SSGI 1-bounce trace", traceUses, [&](CommandBuffer& cmd) {
                auto scope = context.profileScope(cmd, "SSGI 1-bounce trace");
                return traceKernel_.dispatch(cmd, *encoded, halfGroupsX, halfGroupsY, 1u);
            }},
            RenderGraphStage{"SSGI temporal filter", temporalUses, [&](CommandBuffer& cmd) {
                auto scope = context.profileScope(cmd, "SSGI temporal filter");
                return temporalKernel_.dispatch(cmd, *encoded, halfGroupsX, halfGroupsY, 1u);
            }},
            RenderGraphStage{"SSGI AO/GI composite", compositeUses, [&](CommandBuffer& cmd) {
                auto scope = context.profileScope(cmd, "SSGI AO/GI composite");
                return compositeKernel_.dispatch(cmd, *encoded, fullGroupsX, fullGroupsY, 1u);
            }},
        };

        if (auto r = context.executeStages(stages, {}, imports); !r) {
            return r;
        }
        for (const auto& key : historyKeys) {
            if (auto r = history_.publishTextureState(commands, key, HistorySlot::Current, ResourceState::ShaderRead, true); !r) {
                return r;
            }
        }

        lastHistoryState_ = currentState;
        lastFrame_ = context.frameIndex();
        lastHdrPreExposure_ = safePreExposure;
        previousSunIrradianceMax_ = sunIrradianceMax;
        return {};
    }

private:
    bool enabledProperty() const
    {
        return boolProperty(&properties(), "enabled", true);
    }

    bool preExposedHdrEnabled() const
    {
        return boolProperty(&properties(), "preExposedHdr", false);
    }

    Device* device_ = nullptr;
    ComputeKernel downsampleKernel_;
    ComputeKernel traceKernel_;
    ComputeKernel temporalKernel_;
    ComputeKernel compositeKernel_;
    std::unique_ptr<TextureView> blueNoiseVec2_;
    HistoryResourceManager history_;
    std::optional<ScreenSpaceGIHistoryState> lastHistoryState_;
    uint64_t lastFrame_ = 0;
    float lastHdrPreExposure_ = 1.0f;
    float previousSunIrradianceMax_ = 0.0f;
    bool compiledPreExposedHdr_ = false;
};

} // namespace

std::unique_ptr<RenderGraphPass> createScreenSpaceDiffuseGIPass()
{
    return std::make_unique<ScreenSpaceDiffuseGIPass>();
}

} // namespace metallic::render::builtin_pass
