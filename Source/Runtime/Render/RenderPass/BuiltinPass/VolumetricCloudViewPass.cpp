#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/Environment/VolumetricCloudViewParameters.h"
#include "Runtime/Render/GAPI/CommandSubmission.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenBlueNoise.h"
#include "Runtime/Render/Shadow/VirtualShadowMapWorld.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"

#include <bit>

namespace metallic::render::builtin_pass {
namespace {

using Access = RenderGraphResourceAccess;
using StageUse = RenderGraphStageUse;
constexpr char kStaticCount[] = "cloudStaticSampleCount";
constexpr char kPreviousStaticCount[] = "previousCloudStaticSampleCount";
constexpr char kFarShadowVoxels[] = "farShadowVoxels";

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
    bool cachedFarShadow;
    environment::WeatherState weather;
    std::array<environment::CelestialLight, environment::kCelestialLightCount> authoredLights;
    environment::EnvironmentTimeState authoredTime;
    environment::AstronomyState astronomy;
    bool operator==(const CloudHistoryContent&) const = default;
};

struct CloudFarShadowContent {
    uint64_t scene;
    std::array<double, 3> planetCenter;
    float bottomRadiusKm, extinctionPerKm;
    CloudViewFloat4 gridMinKm, gridInvExtentKm, layer, shape, detail;
    std::array<uint32_t, 4> advection; // The seed is packed into the last float's bits.
    std::array<float, 3> sunDirection, moonDirection;
    uint32_t sampleCount;
    bool operator==(const CloudFarShadowContent&) const = default;
};

struct CloudFarShadowGrid {
    std::unique_ptr<Texture> texture;
    std::unique_ptr<TextureView> view;
    std::shared_ptr<SubmissionTransaction> build;
    CloudFarShadowContent content{};
};

struct CloudViewStages {
    std::vector<RenderGraphStage> stages;
    std::vector<RenderGraphTextureImport> imports;
    std::optional<CloudFarShadowContent> newFarShadow;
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
        auto shadowCache = runtimeBoolSetting("farShadowVoxelCache", "Cache distant cloud self-shadow", false, true);
        shadowCache.rebuildGraph = true;
        return {std::move(setting),
            std::move(farResolution),
            std::move(shadowCache),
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
        return {.source = RenderGraphSceneSource::Input, .inputs = {"depth", "rasterInfo"}, .recompileOnTransform = false};
    }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        r.addTextureInput("sceneColor", "Scene-linear HDR with the clear camera sky and aerial perspective")
            .sampledRead().format = Format::RGBA32Sfloat;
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
            Format::RGBA32Sfloat).colorEncoding = DisplayColorEncoding::SceneLinear;
        output("transmittance", "Cloud transmittance along the visible segment", Format::R32Sfloat);
        output("cloudDepth", "Representative cloud distance along the camera ray in metres, zero on a miss",
            Format::R32Sfloat);
        output("color", "Scene-linear HDR after cloud compositing", Format::RGBA32Sfloat).colorEncoding = DisplayColorEncoding::SceneLinear;
        if (temporalEnabled()) {
            for (const auto& channel : kCloudChannels) {
                auto& field = output(channel.trace, "Interleaved cloud ray samples", channel.format);
                field.matchOutputExtent = false;
                field.extentSourceInput = "depth";
                field.extentDivisor = highResolutionFarClouds() ? 2 : 4;
                field.stageAccess(Access::TextureSampleRead).stageAccess(Access::TextureTransferWrite);
            }
        }
        return r;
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
            {.environment = world, .observerWorldMetres = *observer, .viewId = context.viewKey(), .needCelestial = false}, log);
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
        const auto distance = properties().find("distanceToSampleMaxCountKm");
        if (distance != properties().end() && (!distance->is_number() || !std::isfinite(distance->get<float>()) ||
            distance->get<float>() < 0.0f)) {
            log = "VolumetricCloudViewPass distanceToSampleMaxCountKm must be a finite non-negative distance";
            return makeError(Error::InvalidArgument);
        }
        CloudParams sampling{};
        if (!readSampleCounts(sampling, log)) { return makeError(Error::InvalidArgument); }
        device_ = context.device;
        const auto compileKernel = [&](const char* entry, ComputeKernel& kernel) {
            return ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = "Features/Environment/VolumetricCloudView", .entryPointName = entry,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<VolumetricCloudViewParams>(kVolumetricCloudViewABI), .debugName = entry}, kernel, log);
        };
        auto result = compileKernel("volumetricCloudViewMain", kernel_);
        if (!result) { return result; }
        result = compileKernel("clearCloudViewMain", clearKernel_);
        if (!result) { return result; }
        if (temporalEnabled()) {
            if (!(result = compileKernel("cloudTraceTemporalMain", trace_))) { return result; }
            if (!(result = compileKernel("cloudReconstructMain", reconstruct_))) { return result; }
            if (!(result = compileKernel("cloudComposeMain", compose_))) { return result; }
        }
        if (farShadowCacheEnabled()) {
            if (!(result = compileKernel("cloudFarShadowCacheMain", farShadowKernel_))) { return result; }
        }
        farShadowGrid_ = {};
        auto noise = loadLumenBlueNoise(*device_, *context.graphicsQueue, LumenBlueNoise::Scalar, log);
        if (!noise) { return makeError(noise.error()); }
        blueNoise_ = std::move(*noise);
        lastContent_.reset();
        return history_.initialize(*device_);
    }

    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        const bool missingTrace = temporalEnabled() && !trace_.valid();
        const bool missingCache = farShadowCacheEnabled() && !farShadowKernel_.valid();
        return kernel_.valid() && (missingTrace || missingCache) ? compile(context, log) : Result<>{};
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
        CloudViewStages work;
        const auto* set = context.resources<EnvironmentResourceSet>();
        const bool voxelCloud = set && set->atmosphereParameters->voxelCloudMinKm[3] != 0.0f;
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
            if (!voxelCloud && farShadowCacheEnabled() && p.shadowViewRaySampleMaxCount > 2u) {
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
                const auto world = resolveWorldEnvironment(context.runtimeScene(), context.world());
                for (uint32_t slot = 0; slot < world.celestial.size(); ++slot) {
                    if (world.celestial[slot].enabled && world.celestial[slot].castShadowsOnAtmosphere) {
                        p.shadowMask |= 1u << slot;
                    }
                }
                p.worldShadowFaces = writer.buffer(faces.buffer());
            }
        }
        if (set && !voxelCloud && temporalEnabled() && p.camera.upProjection[3] == 0.0f) {
            return executeTemporal(context, raster, p, writer, work);
        }
        lastContent_.reset();
        auto packet = writer.encode(p, kVolumetricCloudViewABI);
        if (!packet) { return makeError(packet.error()); }
        auto& kernel = set ? kernel_ : clearKernel_;
        const auto trace = [&](CommandBuffer& cmd) {
            return kernel.dispatch(cmd, *packet, (raster.width + 7u) / 8u, (raster.height + 7u) / 8u, 1u);
        };
        std::vector<StageUse> fullUses;
        if (voxelCloud || p.farShadowCache.index != UINT32_MAX) {
            fullUses = {{"sceneColor", Access::TextureSampleRead}, {"depth", Access::TextureSampleRead},
                {"color", Access::TextureStorageWrite}, {"scattering", Access::TextureStorageWrite},
                {"transmittance", Access::TextureStorageWrite}, {"cloudDepth", Access::TextureStorageWrite}};
            if (p.farShadowCache.index != UINT32_MAX) { fullUses.push_back({kFarShadowVoxels, Access::TextureSampleRead}); }
            if (context.inputBuffer("cameraAerial").valid()) { fullUses.push_back({"cameraAerial", Access::BufferStorageRead}); }
            if (context.inputBuffer("worldShadowFaces").valid()) { fullUses.push_back({"worldShadowFaces", Access::BufferStorageRead}); }
            work.stages.push_back({"Cloud full-resolution trace", fullUses, trace});
        } else if (auto r = trace(commands); !r) {
            return r;
        }
        std::array<StageUse, kCloudChannels.size()> clearUses;
        if (temporalEnabled()) {
            // The diagnostic trace outputs are public even for an empty or orthographic view.
            for (size_t i = 0; i < kCloudChannels.size(); ++i) { clearUses[i] = {kCloudChannels[i].trace, Access::TextureTransferWrite}; }
            work.stages.push_back({"Clear cloud trace", clearUses, [&](CommandBuffer& cmd) -> Result<> {
                for (const auto& channel : kCloudChannels) {
                    if (auto r = cmd.clearColorTexture(*context.outputTexture(channel.trace).texture(),
                        TextureLayout::TransferDestination, channel.clear); !r) { return r; }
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

    bool farShadowCacheEnabled() const
    {
        const auto it = properties().find("farShadowVoxelCache");
        return it != properties().end() && *it == true;
    }

    Result<> executeTemporal(RenderGraphExecutionContext& context, const VisibilityBufferFrameInfo& raster,
        CloudParams& p, ParameterWriter& writer, CloudViewStages& work);
    Result<> prepareFarShadow(RenderGraphExecutionContext& context, const GPUAtmosphereParameters& atmosphere,
        const VisibilityBufferFrameInfo& raster, CloudParams& p, ParameterWriter& writer, CloudViewStages& work);
    Result<> recordStages(RenderGraphExecutionContext& context, const CloudViewStages& work);

    Device* device_ = nullptr;
    ComputeKernel kernel_, clearKernel_;
    ComputeKernel trace_, reconstruct_, compose_;
    ComputeKernel farShadowKernel_;
    CloudFarShadowGrid farShadowGrid_;
    std::unique_ptr<TextureView> blueNoise_;
    HistoryResourceManager history_;
    std::optional<CloudHistoryContent> lastContent_;
    ViewCameraConstants previousCamera_{};
    uint64_t previousCelestialRevision_ = 0;
    uint32_t frameId_ = 0;
    uint32_t staticFrameId_ = 0;
};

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
    const CloudFarShadowContent content{raster.sceneIdentity, center, a.observerPlanetBottom[3], a.cloudOptics[0],
        p.farShadowGridMinKm, p.farShadowGridInvExtentKm, a.cloudLayer, a.cloudShapeTransform, a.cloudDetailSampling,
        std::bit_cast<std::array<uint32_t, 4>>(a.cloudAdvection), sun, moon, p.shadowViewRaySampleMaxCount};

    // Only an accepted build has a known ShaderRead layout. A pending command retains
    // its own allocation if a second recording starts or the first one is cancelled.
    const bool accepted = farShadowGrid_.build && farShadowGrid_.build->resolved() && !farShadowGrid_.build->cancelled();
    if (!accepted) {
        auto texture = device_->createTexture({.type = TextureType::Texture3D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage, .format = Format::RG16Sfloat,
            .width = kCloudFarShadowWidth, .height = kCloudFarShadowHeight, .depth = kCloudFarShadowWidth});
        if (!texture) { return makeError(texture.error()); }
        auto view = device_->createTextureView(**texture, {});
        if (!view) { return makeError(view.error()); }
        farShadowGrid_ = {.texture = std::move(*texture), .view = std::move(*view)};
    }
    work.imports.push_back({kFarShadowVoxels, farShadowGrid_.texture.get(), farShadowGrid_.view.get(),
        accepted ? ResourceState::ShaderRead : ResourceState::Undefined, ResourceState::ShaderRead});
    if (!accepted || farShadowGrid_.content != content) {
        CloudParams buildParams = p;
        buildParams.writeFarShadowCache = writer.storageImageHandle(farShadowGrid_.view.get());
        auto packet = writer.encode(buildParams, kVolumetricCloudViewABI);
        if (!packet) { return makeError(packet.error()); }
        static constexpr StageUse writes[]{{kFarShadowVoxels, Access::TextureStorageWrite}};
        work.stages.push_back({"Build cloud far-shadow voxels", writes, [this, packet = std::move(*packet)](CommandBuffer& commands) {
            return farShadowKernel_.dispatch(commands, packet, kCloudFarShadowWidth / 8u,
                kCloudFarShadowHeight / 4u, kCloudFarShadowWidth / 8u);
        }});
        work.newFarShadow = content;
    }
    p.farShadowCache = writer.sampledImageHandle(farShadowGrid_.view.get());
    p.farShadowSampler = writer.samplerHandle({});
    return {};
}

Result<> VolumetricCloudViewPass::recordStages(RenderGraphExecutionContext& context, const CloudViewStages& work)
{
    if (auto r = context.executeStages(work.stages, {}, work.imports); !r) { return r; }
    if (work.newFarShadow) {
        auto submission = std::make_shared<SubmissionTransaction>([] {}, [] {});
        if (auto r = context.commandBuffer().addSubmissionTransaction(submission); !r) { return r; }
        farShadowGrid_.content = *work.newFarShadow;
        farShadowGrid_.build = std::move(submission);
    }
    return {};
}

Result<> VolumetricCloudViewPass::executeTemporal(RenderGraphExecutionContext& context, const VisibilityBufferFrameInfo& raster,
    CloudParams& p, ParameterWriter& writer, CloudViewStages& work)
{
    const auto environment = resolveWorldEnvironment(context.runtimeScene(), context.world());
    const auto* view = context.viewConstants();
    const auto* shared = context.historyResources();
    const bool adaptiveResolution = highResolutionFarClouds();
    p.historyDivisor = 2u;
    if (adaptiveResolution) {
        const auto& center = environment.atmosphere.planetCenter;
        const double altitudeKm = std::hypot(raster.eye[0] - center[0], raster.eye[1] - center[1],
            raster.eye[2] - center[2]) * 0.001 - environment.atmosphere.bottomRadiusKm;
        const double clearanceKm = std::max(environment.weather.cloudBaseAltitudeKm - altitudeKm,
            altitudeKm - environment.weather.cloudTopAltitudeKm);
        // This lower bound applies to every perspective ray. Hysteresis avoids reallocating
        // history repeatedly while flying along the edge of the distance band.
        const bool wasFar = lastContent_ && lastContent_->historyDivisor == 1u &&
            lastContent_->scene == raster.sceneIdentity && lastContent_->cutSerial == (view ? view->frame[3] : 0u);
        if (clearanceKm >= (wasFar ? 0.20 : 0.25)) { p.historyDivisor = 1u; }
    }
    // With the option enabled the public trace outputs always have half-resolution capacity.
    p.traceStorageStride = adaptiveResolution ? p.historyDivisor : 1u;
    // Weather revision advances with wind and celestial revision advances with time of day.
    // Compare the authored controls so ordinary playback can reuse the last cloud image.
    const CloudHistoryContent content{raster.sceneIdentity,
        (shared ? *shared : context.graphHistoryResources()).geometryReprojectionInvalidationRevision(),
        environment.atmosphereRevision, raster.rasterSettingsRevision, raster.lightGridViewIndex, raster.lightGridViewGeneration,
        view ? view->frame[3] : 0u, raster.width, raster.height, p.skyVisible, p.invDistanceToSampleCountMax,
        p.viewRaySampleMaxCount, p.shadowViewRaySampleMaxCount, p.historyDivisor,
        p.farShadowCache.index != UINT32_MAX,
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
        stationary = valid && previousStaticCount.valid && previousStaticCount.writtenFrameIndex + 1 == context.frameIndex() &&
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
    p.previousCamera = valid ? previousCamera_ : p.camera;
    auto reconstruction = p, composite = p;
    composite.skySpatialFilter = properties().value("skySpatialFilter", false);
    const auto import = [&](const char* name, const HistoryTextureRef& h) {
        work.imports.push_back({name, h.texture, h.view, h.state, ResourceState::ShaderRead});
        return h.view;
    };
    std::vector<StageUse> traceUses{{"depth", Access::TextureSampleRead}};
    if (p.farShadowCache.index != UINT32_MAX) { traceUses.push_back({kFarShadowVoxels, Access::TextureSampleRead}); }
    if (context.inputBuffer("cameraAerial").valid()) { traceUses.push_back({"cameraAerial", Access::BufferStorageRead}); }
    if (context.inputBuffer("worldShadowFaces").valid()) { traceUses.push_back({"worldShadowFaces", Access::BufferStorageRead}); }
    std::vector<StageUse> reconstructUses;
    std::vector<StageUse> composeUses{{"sceneColor", Access::TextureSampleRead}, {"depth", Access::TextureSampleRead},
        {"color", Access::TextureStorageWrite}, {"scattering", Access::TextureStorageWrite},
        {"transmittance", Access::TextureStorageWrite}, {"cloudDepth", Access::TextureStorageWrite}};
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
        if (valid) {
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
    work.stages.insert(work.stages.end(), {
        {p.historyDivisor == 1u ? "Cloud half-resolution trace" : "Cloud quarter-resolution trace", traceUses, [&](CommandBuffer& cmd) {
            return trace_.dispatch(cmd, *tracePacket, (traceWidth + 7u) / 8u, (traceHeight + 7u) / 8u, 1u);
        }},
        {stationary ? "Cloud static accumulation" : valid ? "Cloud temporal reconstruction" : "Cloud spatial reconstruction",
            reconstructUses, [&](CommandBuffer& cmd) {
            return reconstruct_.dispatch(cmd, *reconstructionPacket, (historyWidth + 7u) / 8u, (historyHeight + 7u) / 8u, 1u);
        }},
        {"Cloud full-resolution composite", composeUses, [&](CommandBuffer& cmd) {
            return compose_.dispatch(cmd, *composePacket, (raster.width + 7u) / 8u, (raster.height + 7u) / 8u, 1u);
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
    staticFrameId_ = stationary ? (staticFrameId_ + 1u) % (uint32_t(orderDithering.size()) * kCloudStaticSampleCount) : 0u;
    return {};
}

} // namespace

std::unique_ptr<RenderGraphPass> createVolumetricCloudViewPass()
{
    return std::make_unique<VolumetricCloudViewPass>();
}

} // namespace metallic::render::builtin_pass
