#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenBlueNoise.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenTranslucencyVolumeParameters.h"
#include "Runtime/Render/GPUDrivenRaster.h"

#include <cmath>
#include <cstring>

namespace metallic::render::builtin_pass {
namespace {

using Access = RenderGraphResourceAccess;
using Use = RenderGraphStageUse;
constexpr uint32_t kRadianceCacheClipmapStride = 48u;

uint32_t gridSliceCount(float nearMetres, float farMetres)
{
    const float range = (farMetres * 100.0f - nearMetres * 100.0f) * 0.01f;
    return range > 1.0f ? static_cast<uint32_t>(std::log2(range) * 4.0f) + 1u : 1u;
}

class LumenTranslucencyVolumePass final : public ComputePass {
public:
    bool supportsAsyncQueue() const override { return optionEnabled("asyncCompute"); }
    QueueType queueType() const override { return optionEnabled("asyncCompute") ? QueueType::Compute : QueueType::Graphics; }
    RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = RenderGraphSceneSource::Input, .inputs = {"depth", "rasterInfo"},
            .recompileOnTransform = false, .materialParameters = MaterialParameterUpdate::Refresh};
    }
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        return lumenHardwareTraceSceneResourcesRequired(
            optionEnabled("hardwareRayTracing") && optionEnabled("hardwareAlphaTest"));
    }
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        if (optionEnabled("hardwareRayTracing")) {
            static constexpr std::array required{
                EnvironmentLightingSubsystem::kSubsystemId,
                GPUSceneSubsystem::kSubsystemId,
            };
            return required;
        }
        static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }
    Result<> declareResourceRequests(const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder, std::string& log) override
    {
        return declareLumenSky(context, builder, log);
    }
    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        auto temporalSetting = runtimeBoolSetting("temporalReprojection", "Temporal reprojection", false);
        temporalSetting.rebuildGraph = true;
        auto amortizationSetting = runtimeIntSetting("directionAmortization", "Temporal direction amortization (1 or 3)", 1, 1, 3, true);
        amortizationSetting.rebuildGraph = true;
        auto hwrtSetting = runtimeBoolSetting("hardwareRayTracing", "Hardware ray tracing", false, true);
        hwrtSetting.rebuildGraph = true;
        auto alphaTestSetting = runtimeBoolSetting("hardwareAlphaTest", "HWRT alpha test", false, true);
        alphaTestSetting.rebuildGraph = true;
        auto asyncSetting = runtimeBoolSetting("asyncCompute", "Async compute queue", false, true);
        asyncSetting.rebuildGraph = true;
        return {runtimeIntSetting("gridPixelSize", "Pixels per GI cell", 32, 1, 128),
            runtimeFloatSetting("endDistanceMeters", "GI volume distance (m)", 80.0f, 0.01f, 1000.0f),
            runtimeFloatSetting("maxTraceDistance", "Maximum trace distance (m)", 200.0f, 0.01f, 1000.0f),
            runtimeFloatSetting("maxRayIntensity", "Maximum ray intensity", 20.0f, 0.0f, 65504.0f),
            runtimeBoolSetting("spatialFilter", "Spatial filter", true),
            runtimeBoolSetting("jitter", "Jitter probe positions and directions", true),
            runtimeIntSetting("radianceCacheClipmapBias", "Shared WRC clipmap bias", 2, 0, 5, true),
            runtimeFloatSetting("skylightLeaking", "Skylight leaking", 0.0f, 0.0f, 1.0f, true),
            runtimeFloatSetting("fullSkylightLeakingDistanceMeters", "Full skylight leaking distance (m)", 20.0f, 0.01f, 1000.0f, true),
            temporalSetting,
            runtimeFloatSetting("historyWeight", "Temporal history weight", 0.9f, 0.0f, 0.99f, true),
            amortizationSetting,
            hwrtSetting,
            alphaTestSetting,
            asyncSetting};
    }
    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override;
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override;
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> execute(RenderGraphExecutionContext& context) override;

private:
    bool optionEnabled(const char* name, bool fallback = false) const
    {
        const auto it = properties().find(name);
        return it != properties().end() && it->is_boolean() ? it->get<bool>() : fallback;
    }
    uint32_t directionAmortization() const
    {
        const auto it = properties().find("directionAmortization");
        if (it != properties().end() && it->is_number_integer()) {
            const auto value = it->get<int64_t>();
            if (value == 3) { return 3u; }
        }
        return 1u;
    }

    Device* device_ = nullptr;
    ComputeKernel depth_, trace_, filterX_, filterY_, filterZ_, integrate_;
    std::unique_ptr<TextureView> blueNoise_;
    HistoryResourceManager history_;
    bool hardwareRayTracing_ = false;
    bool hardwareAlphaTest_ = false;
    bool hardwarePositionFetch_ = true;
    LumenHardwareTraceGeometryBackend hardwareRayTracingBackend_ = LumenHardwareTraceGeometryBackend::Auto;
    LumenHardwareTraceBindingMode hardwareBindingMode_ = LumenHardwareTraceBindingMode::Any;
    struct Previous {
        ViewCameraConstants camera{};
        uint64_t frame = UINT64_MAX;
        uint64_t sceneIdentity = 0;
        uint64_t reprojectionRevision = 0;
        uint32_t cutSerial = 0;
        uint32_t activeSlices = 0;
        uint32_t extentWidth = 0;
        uint32_t extentHeight = 0;
        uint32_t extentDepth = 0;
    } previous_;
};

Result<> LumenTranslucencyVolumePass::prepare(const RenderGraphCompileContext& context, std::string& log)
{
    const auto validateBool = [&](const char* name) -> bool {
        const auto it = properties().find(name);
        return it == properties().end() || it->is_boolean();
    };
    const auto validateInt = [&](const char* name, int64_t minValue, int64_t maxValue) -> bool {
        const auto it = properties().find(name);
        if (it == properties().end()) { return true; }
        return it->is_number_integer() && it->get<int64_t>() >= minValue && it->get<int64_t>() <= maxValue;
    };
    const auto validateFloat = [&](const char* name, double minValue, double maxValue) -> bool {
        const auto it = properties().find(name);
        if (it == properties().end()) { return true; }
        return it->is_number() && std::isfinite(it->get<double>()) &&
            it->get<double>() >= minValue && it->get<double>() <= maxValue;
    };
    const auto validateAmortization = [&]() -> bool {
        const auto it = properties().find("directionAmortization");
        if (it == properties().end()) { return true; }
        if (!it->is_number_integer()) { return false; }
        const int64_t v = it->get<int64_t>();
        return v == 1 || v == 3;
    };
    if (!context.device || !context.graphicsQueue ||
        !validateInt("gridPixelSize", 1, 128) ||
        !validateFloat("endDistanceMeters", 0.01, 1000.0) ||
        !validateFloat("maxTraceDistance", 0.01, 1000.0) ||
        !validateFloat("maxRayIntensity", 0.0, 65504.0) ||
        !validateBool("spatialFilter") ||
        !validateBool("jitter") ||
        !validateInt("radianceCacheClipmapBias", 0, 5) ||
        !validateFloat("skylightLeaking", 0.0, 1.0) ||
        !validateFloat("fullSkylightLeakingDistanceMeters", 0.01, 1000.0) ||
        !validateBool("temporalReprojection") ||
        !validateFloat("historyWeight", 0.0, 0.99) ||
        !validateAmortization() ||
        !validateBool("hardwareRayTracing") ||
        !validateBool("hardwareAlphaTest") ||
        !validateBool("asyncCompute")) {
        log = "LumenTranslucencyVolumePass requires a device, graphics queue, gridPixelSize in [1,128], "
            "endDistanceMeters/maxTraceDistance in [0.01,1000], maxRayIntensity in [0,65504], radianceCacheClipmapBias in [0,5], "
            "skylightLeaking in [0,1], fullSkylightLeakingDistanceMeters in [0.01,1000], historyWeight in [0,0.99], "
            "directionAmortization in {1,3}, and boolean hardwareRayTracing/hardwareAlphaTest/asyncCompute";
        return makeError(Error::InvalidArgument);
    }
    if (directionAmortization() > 1u && !optionEnabled("temporalReprojection")) {
        log = "LumenTranslucencyVolumePass directionAmortization > 1 requires temporalReprojection=true";
        return makeError(Error::InvalidArgument);
    }
    const bool hwrt = optionEnabled("hardwareRayTracing");
    const bool hwAlphaTest = optionEnabled("hardwareAlphaTest");
    if (hwAlphaTest && !hwrt) {
        log = "LumenTranslucencyVolumePass hardwareAlphaTest requires hardwareRayTracing=true";
        return makeError(Error::InvalidArgument);
    }
    const auto hwBackend = parseLumenHardwareTraceBackendProperty(properties(), log);
    if (!hwBackend) { return makeError(hwBackend.error()); }
    const auto hwPosFetch = parseLumenHardwarePositionFetchProperty(properties(), log);
    if (!hwPosFetch) { return makeError(hwPosFetch.error()); }
    if (hwrt) {
        if (auto r = validateLumenHardwareTraceCapabilities(context.device, log, *hwBackend); !r) { return r; }
    }
    if (trace_.valid() && (hwrt != hardwareRayTracing_ || hwAlphaTest != hardwareAlphaTest_ ||
            *hwPosFetch != hardwarePositionFetch_ || *hwBackend != hardwareRayTracingBackend_)) {
        return compile(context, log);
    }
    return {};
}

RenderPassReflection LumenTranslucencyVolumePass::reflect(const RenderGraphCompileContext&) const
{
    RenderPassReflection r;
    auto& depth = r.addTextureInput("depth", "Reversed-Z depth from the raster view").sampledRead();
    depth.format = Format::D32Sfloat;
    depth.matchOutputExtent = false;
    auto& raster = r.addBufferInput("rasterInfo", "Camera that produced depth")
        .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
    raster.memoryLocation = MemoryLocation::HostUpload;
    if (optionEnabled("hardwareRayTracing")) {
        reflectLumenHardwareTraceInputs(r);
    } else {
        reflectLumenGlobalTraceInputs(r);
    }
    r.addBufferInput("cacheIndirection", "Optional shared Lumen Radiance Cache cell indirection")
        .buffer(0, sizeof(uint32_t)).storageRead().setOptional();
    r.addBufferInput("cacheClipmaps", "Optional shared Lumen Radiance Cache clipmap descriptors")
        .buffer(0, kRadianceCacheClipmapStride).storageRead().setOptional();
    auto& cacheRadiance = r.addTextureInput("cacheRadiance", "Optional shared Lumen Radiance Cache directional atlas")
        .sampledRead().setOptional();
    cacheRadiance.format = Format::RGBA16Sfloat;
    cacheRadiance.matchOutputExtent = false;
    auto& grid = r.addBufferOutput("giGrid", "GI log-depth mapping (B, O, S, active slices)").buffer(16, 16).shaderRead();
    grid.memoryLocation = MemoryLocation::HostUpload;
    const auto tile = properties().value("gridPixelSize", 32u);
    const auto slices = gridSliceCount(0.0f, properties().value("endDistanceMeters", 80.0f));
    const auto output = [&](const char* name, Format format, uint32_t depthSlices) {
        auto& field = r.addTextureOutput(name);
        if (depthSlices) { field.texture3D(0, 0, depthSlices); }
        field.format = format;
        field.matchOutputExtent = false;
        field.extentSourceInput = "depth";
        field.extentDivisor = tile;
        field.storageWrite().stageAccess(Access::TextureSampleRead).transient(RenderGraphInitialization::FullOverwrite);
    };
    const uint32_t raysPerFroxel = 9u / directionAmortization();
    output("maxVisibleDepth", Format::R32Sfloat, 0);
    output("traceRadiance", Format::RGBA16Sfloat, slices * raysPerFroxel);
    if (properties().value("spatialFilter", true)) { output("filteredRadiance", Format::RGBA16Sfloat, slices * raysPerFroxel); }
    output("giAmbient", Format::RGBA16Sfloat, slices);
    output("giDirectional", Format::RGBA16Sfloat, slices);
    if (properties().value("temporalReprojection", RenderGraphProperties(false)) == true) {
        output("giAmbientUnfiltered", Format::RGBA16Sfloat, slices);
        output("giDirectionalUnfiltered", Format::RGBA16Sfloat, slices);
    }
    return r;
}

Result<> LumenTranslucencyVolumePass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    if (auto r = prepare(context, log); !r) { return r; }
    const auto hwBackend = parseLumenHardwareTraceBackendProperty(properties(), log);
    if (!hwBackend) { return makeError(hwBackend.error()); }
    const auto hwPosFetch = parseLumenHardwarePositionFetchProperty(properties(), log);
    if (!hwPosFetch) { return makeError(hwPosFetch.error()); }
    hardwareRayTracing_ = optionEnabled("hardwareRayTracing");
    hardwareAlphaTest_ = optionEnabled("hardwareAlphaTest");
    hardwarePositionFetch_ = *hwPosFetch;
    hardwareRayTracingBackend_ = *hwBackend;
    device_ = context.device;
    hardwareBindingMode_ = hardwareRayTracing_
        ? resolveLumenHardwareTraceBindingMode(
              *device_, hardwareRayTracingBackend_, hardwarePositionFetch_, hardwareAlphaTest_, false)
        : LumenHardwareTraceBindingMode::Any;

    const auto kernel = [&](const char* name, ComputeKernel& result) {
        return ShaderRegistry::instance().getComputeKernel(*device_,
            {.moduleName = "Features/DistanceField/LumenTranslucencyVolume", .entryPointName = name,
                .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<LumenTranslucencyVolumeParameters>(kLumenTranslucencyVolumeABI), .debugName = name},
            result, log);
    };
    if (auto r = kernel("reduceVisibleDepth", depth_); !r) { return r; }
    if (hardwareRayTracing_) {
        std::vector<SlangMacroDefine> defines{{"METALLIC_LUMEN_TRANSLUCENCY_HWRT", "1"}};
        std::vector<const char*> capabilities;
        appendLumenHardwareTraceShaderOptions(
            *device_, defines, capabilities, hardwarePositionFetch_, hardwareAlphaTest_, false,
            hardwareRayTracingBackend_);
        const ParameterABI traceAbi = hardwareAlphaTest_
            ? parameterAbi<LumenTranslucencyVolumeHardwareMaterialParameters>(kLumenTranslucencyVolumeHardwareMaterialABI)
            : parameterAbi<LumenTranslucencyVolumeHardwareParameters>(kLumenTranslucencyVolumeHardwareABI);
        if (auto r = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = "Features/DistanceField/LumenTranslucencyVolume", .entryPointName = "traceVolume",
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                    .capabilities = capabilities,
                    .macroDefines = defines},
                {.parameters = traceAbi, .debugName = hardwareAlphaTest_ ? "traceVolumeHWRTAlpha" : "traceVolumeHWRT"},
                trace_, log); !r) { return r; }
    } else {
        if (auto r = kernel("traceVolume", trace_); !r) { return r; }
    }
    if (auto r = kernel("filterX", filterX_); !r) { return r; }
    if (auto r = kernel("filterY", filterY_); !r) { return r; }
    if (auto r = kernel("filterZ", filterZ_); !r) { return r; }
    if (auto r = kernel("integrateVolume", integrate_); !r) { return r; }
    Queue* computeConsumer = optionEnabled("asyncCompute") ? device_->getQueue(QueueType::Compute) : nullptr;
    auto noise = loadLumenBlueNoise(*device_, *context.graphicsQueue, LumenBlueNoise::Vec2, log, computeConsumer);
    if (!noise) { return makeError(noise.error()); }
    blueNoise_ = std::move(*noise);
    if (auto r = history_.initialize(*device_); !r) { return r; }
    previous_ = {};
    return {};
}

Result<> LumenTranslucencyVolumePass::execute(RenderGraphExecutionContext& context)
{
    auto rasterInfo = context.inputBuffer("rasterInfo");
    const auto depth = context.inputTexture("depth");
    const auto ambient = context.outputTexture("giAmbient");
    VisibilityBufferFrameInfo raster{};
    auto* mapped = rasterInfo.buffer()->map();
    if (!mapped) { return makeError(Error::Failure); }
    std::memcpy(&raster, mapped, sizeof(raster));
    rasterInfo.buffer()->unmap();
    if (!context.runtimeScene() || raster.sceneIdentity != context.runtimeScene()->resourceIdentity() ||
        raster.frameIndex != context.frameIndex() || raster.width != depth.desc().width || raster.height != depth.desc().height) {
        spdlog::error("LumenTranslucencyVolumePass requires depth and raster metadata for its current scene and frame");
        return makeError(Error::InvalidArgument);
    }
    uint32_t clipmapCount = 0u;
    if (!hardwareRayTracing_) {
        const auto clipmaps = lumenGlobalTraceClipmapCount(context);
        if (!clipmaps) { return makeError(Error::InvalidArgument); }
        clipmapCount = *clipmaps;
    }
    const auto cacheIndirection = context.inputBuffer("cacheIndirection");
    const auto cacheClipmaps = context.inputBuffer("cacheClipmaps");
    const auto cacheRadiance = context.inputTexture("cacheRadiance");
    if (cacheIndirection.valid() != cacheClipmaps.valid() || cacheIndirection.valid() != cacheRadiance.valid()) {
        spdlog::error("LumenTranslucencyVolumePass requires cacheIndirection, cacheClipmaps, and cacheRadiance together");
        return makeError(Error::InvalidArgument);
    }
    const bool wrcEnabled = cacheIndirection.valid();
    if (wrcEnabled && (cacheClipmaps.desc().size < kRadianceCacheClipmapStride ||
        cacheClipmaps.desc().size % kRadianceCacheClipmapStride != 0 ||
        cacheIndirection.desc().size < sizeof(uint32_t))) {
        spdlog::error("LumenTranslucencyVolumePass shared radiance cache buffers have invalid layout");
        return makeError(Error::InvalidArgument);
    }
    const auto& extent = ambient.desc();
    const uint32_t activeSlices = std::min(gridSliceCount(raster.clipOrtho[0], properties().value("endDistanceMeters", 80.0f)),
        extent.depth);
    const std::array gridZ{0.01f, 1.0f, 4.0f, static_cast<float>(activeSlices)};
    auto* grid = context.outputBuffer("giGrid").buffer();
    mapped = grid->map();
    if (!mapped) { return makeError(Error::Failure); }
    std::memcpy(mapped, gridZ.data(), sizeof(gridZ));
    grid->flush({0, sizeof(gridZ)});
    grid->unmap();

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    auto& commands = context.commandBuffer();
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
    const bool jitter = properties().value("jitter", true);
    const bool spatialFilter = properties().value("spatialFilter", true);
    const bool temporal = properties().value("temporalReprojection", false);
    const uint32_t clipmapBias = uint32_t(properties().value("radianceCacheClipmapBias", 2));
    const float skylightLeaking = properties().value("skylightLeaking", 0.0f);
    const float fullSkylightLeakingDistance = properties().value("fullSkylightLeakingDistanceMeters", 20.0f);
    const float historyWeight = properties().value("historyWeight", 0.9f);
    const float maxTraceDistance = properties().value("maxTraceDistance", 200.0f);
    const uint32_t amortization = directionAmortization();
    const uint32_t raysPerFroxel = 9u / amortization;
    const uint32_t frame = uint32_t(context.frameIndex());
    const uint32_t directionPhase = amortization > 1u ? (frame % amortization) : 0u;
    LumenTranslucencyVolumeParameters p{};
    std::copy_n(raster.eye, 4, p.camera.eye);
    std::copy_n(raster.center, 4, p.camera.center);
    std::copy_n(raster.upProjection, 4, p.camera.upProjection);
    std::copy_n(raster.viewport, 4, p.camera.viewport);
    std::copy_n(raster.clipOrtho, 4, p.camera.clipOrtho);
    p.previousCamera = p.camera;
    p.grid = {extent.width, extent.height, activeSlices, properties().value("gridPixelSize", 32u)};
    p.tracing = {clipmapCount, jitter ? frame % 8u : 0u, extent.depth, spatialFilter};
    const uint32_t sequence = frame & 1023u;
    p.frameJitter = jitter ? VolumeFloat3{radicalInverse(sequence, 2), radicalInverse(sequence, 3),
        radicalInverse(sequence, 5)} : VolumeFloat3{0.5f, 0.5f, 0.5f};
    p.maxRayIntensity = properties().value("maxRayIntensity", 20.0f);
    p.wrcConfig = {wrcEnabled ? 1u : 0u, clipmapBias, temporal ? 1u : 0u, 0u};
    p.lightingTemporal = {skylightLeaking, 1.0f / fullSkylightLeakingDistance, 0.0f, static_cast<float>(activeSlices)};
    p.traceAmortization = {raysPerFroxel, directionPhase, 0u, 0u};
    p.traceBounds = {maxTraceDistance, 0.0f, 0.0f, 0.0f};
    p.sky = bindLumenSky(context, writer);

    ShaderLumenHardwareTraceBindings hwScene{};
    ShaderLumenHardwareMaterialBindings hwMaterial{};
    std::vector<Use> traceUses;
    if (hardwareRayTracing_) {
        auto hwTrace = bindLumenHardwareTrace(context, writer, 0.05f, 0.01f, 0.10f, hardwareBindingMode_);
        if (!hwTrace) { return makeError(hwTrace.error()); }
        hwScene = *hwTrace;
        if (hardwareAlphaTest_) {
            auto mat = bindLumenHardwareMaterial(context, writer, &p.sky, hardwareBindingMode_);
            if (!mat) { return makeError(mat.error()); }
            hwMaterial = *mat;
        }
        traceUses = {{"depth", Access::TextureSampleRead}, {"maxVisibleDepth", Access::TextureSampleRead},
            {"accelerationStructure", Access::AccelerationStructureShaderRead},
            {"cards", Access::BufferStorageRead}, {"cardScene", Access::BufferStorageRead},
            {"cardDepth", Access::TextureSampleRead}, {"cardLighting", Access::TextureSampleRead},
            {"traceRadiance", Access::TextureStorageWrite}};
    } else {
        p.scene = bindLumenGlobalTrace(context, writer);
        traceUses = {{"depth", Access::TextureSampleRead}, {"maxVisibleDepth", Access::TextureSampleRead},
            {"pageTable", Access::TextureSampleRead}, {"pageAtlas", Access::TextureSampleRead}, {"coarseMip", Access::TextureSampleRead},
            {"domain", Access::BufferStorageRead}, {"objectGrid", Access::BufferStorageRead}, {"objectGridScene", Access::BufferStorageRead},
            {"cards", Access::BufferStorageRead}, {"cardScene", Access::BufferStorageRead}, {"cardDepth", Access::TextureSampleRead},
            {"cardLighting", Access::TextureSampleRead}, {"traceRadiance", Access::TextureStorageWrite}};
    }
    p.blueNoise = writer.sampledImageHandle(blueNoise_.get());
    p.depth = writer.sampledImageHandle(depth.view());
    p.maxVisibleDepth = writer.sampledImageHandle(context.outputTexture("maxVisibleDepth").view());
    p.maxVisibleDepthOut = writer.storageImageHandle(context.outputTexture("maxVisibleDepth").view());
    p.trace = writer.sampledImageHandle(context.outputTexture("traceRadiance").view());
    p.traceOut = writer.storageImageHandle(context.outputTexture("traceRadiance").view());
    if (spatialFilter) {
        p.filtered = writer.sampledImageHandle(context.outputTexture("filteredRadiance").view());
        p.filteredOut = writer.storageImageHandle(context.outputTexture("filteredRadiance").view());
    }
    p.ambientOut = writer.storageImageHandle(ambient.view());
    p.directionalOut = writer.storageImageHandle(context.outputTexture("giDirectional").view());

    if (wrcEnabled) {
        p.cacheIndirection = writer.buffer(cacheIndirection.buffer());
        p.cacheClipmaps = writer.buffer(cacheClipmaps.buffer());
        p.cacheRadiance = writer.sampledImageHandle(cacheRadiance.view());
        p.cacheSampler = writer.samplerHandle({});
        traceUses.push_back({"cacheIndirection", Access::BufferStorageRead});
        traceUses.push_back({"cacheClipmaps", Access::BufferStorageRead});
        traceUses.push_back({"cacheRadiance", Access::TextureSampleRead});
    }
    std::vector<Use> integrateUses{{spatialFilter ? "filteredRadiance" : "traceRadiance", Access::TextureSampleRead},
        {"maxVisibleDepth", Access::TextureSampleRead}, {"giAmbient", Access::TextureStorageWrite},
        {"giDirectional", Access::TextureStorageWrite}};

    const auto* globalHistory = context.historyResources();
    const auto revision = (globalHistory ? *globalHistory : context.graphHistoryResources())
        .sunLightingReprojectionInvalidationRevision();
    const auto* view = context.viewConstants();
    const uint32_t cut = view ? view->frame[3] : 0u;
    std::vector<RenderGraphTextureImport> imports;
    if (temporal) {
        p.ambientUnfilteredOut = writer.storageImageHandle(context.outputTexture("giAmbientUnfiltered").view());
        p.directionalUnfilteredOut = writer.storageImageHandle(context.outputTexture("giDirectionalUnfiltered").view());
        integrateUses.push_back({"giAmbientUnfiltered", Access::TextureStorageWrite});
        integrateUses.push_back({"giDirectionalUnfiltered", Access::TextureStorageWrite});

        history_.beginFrame(context.frameIndex());
        if (previous_.frame + 1 != context.frameIndex() || previous_.sceneIdentity != raster.sceneIdentity ||
            previous_.activeSlices != activeSlices || previous_.extentWidth != extent.width ||
            previous_.extentHeight != extent.height || previous_.extentDepth != extent.depth ||
            previous_.reprojectionRevision != revision ||
            previous_.camera.viewport[1] != p.camera.viewport[1] || previous_.camera.viewport[2] != p.camera.viewport[2] ||
            previous_.cutSerial != cut || (view && !view->frame[1])) {
            history_.invalidateAll();
        }
        const auto prepareHistory = [&](const char* name) {
            auto desc = extent;
            desc.usage = TextureUsageBits::Storage | TextureUsageBits::Sampled;
            desc.queueAccess = optionEnabled("asyncCompute")
                ? (QueueAccessBits::Graphics | QueueAccessBits::Compute)
                : QueueAccessBits::Graphics;
            return history_.ensureTexture(name, desc, {.format = desc.format});
        };
        if (auto r = prepareHistory("ambient"); !r) { return r; }
        if (auto r = prepareHistory("directional"); !r) { return r; }
        const auto importTexture = [&](const char* name, HistoryTextureRef h) {
            imports.push_back({name, h.texture, h.view, h.state, ResourceState::ShaderRead});
            return h.view;
        };
        p.ambientHistoryOut = writer.storageImageHandle(importTexture("currentAmbientHistory",
            history_.texture("ambient", HistorySlot::Current)));
        p.directionalHistoryOut = writer.storageImageHandle(importTexture("currentDirectionalHistory",
            history_.texture("directional", HistorySlot::Current)));
        integrateUses.push_back({"currentAmbientHistory", Access::TextureStorageWrite});
        integrateUses.push_back({"currentDirectionalHistory", Access::TextureStorageWrite});

        auto prevAmbient = history_.texture("ambient", HistorySlot::Previous);
        auto prevDirectional = history_.texture("directional", HistorySlot::Previous);
        if (prevAmbient.valid && prevDirectional.valid &&
            prevAmbient.writtenFrameIndex + 1 == context.frameIndex() &&
            prevDirectional.writtenFrameIndex == prevAmbient.writtenFrameIndex &&
            historyWeight > 0.0f) {
            p.previousCamera = previous_.camera;
            p.wrcConfig[3] = 1u;
            p.lightingTemporal[2] = historyWeight;
            p.lightingTemporal[3] = static_cast<float>(previous_.activeSlices);
            p.ambientHistory = writer.sampledImageHandle(importTexture("previousAmbientHistory", prevAmbient));
            p.directionalHistory = writer.sampledImageHandle(importTexture("previousDirectionalHistory", prevDirectional));
            p.historySampler = writer.samplerHandle({});
            integrateUses.push_back({"previousAmbientHistory", Access::TextureSampleRead});
            integrateUses.push_back({"previousDirectionalHistory", Access::TextureSampleRead});
        }
    }

    auto packet = writer.encode(p, kLumenTranslucencyVolumeABI);
    if (!packet) { return makeError(packet.error()); }
    EncodedParameters tracePacket = *packet;
    if (hardwareRayTracing_) {
        auto hwEncoded = hardwareAlphaTest_
            ? writer.encode(LumenTranslucencyVolumeHardwareMaterialParameters{hwScene, hwMaterial, p},
                  kLumenTranslucencyVolumeHardwareMaterialABI)
            : writer.encode(LumenTranslucencyVolumeHardwareParameters{hwScene, p},
                  kLumenTranslucencyVolumeHardwareABI);
        if (!hwEncoded) { return makeError(hwEncoded.error()); }
        tracePacket = *hwEncoded;
    }

    const Use depthUses[]{{"depth", Access::TextureSampleRead}, {"maxVisibleDepth", Access::TextureStorageWrite}};
    const Use filterForward[]{{"traceRadiance", Access::TextureSampleRead}, {"filteredRadiance", Access::TextureStorageWrite}};
    const Use filterBackward[]{{"filteredRadiance", Access::TextureSampleRead}, {"traceRadiance", Access::TextureStorageWrite}};
    std::vector<RenderGraphStage> stages;
    const auto add = [&](const char* label, const ComputeKernel& kernel, const EncodedParameters& encoded,
                         std::span<const Use> uses, uint32_t groupXY, uint32_t groupsZ) {
        uint32_t groupsX = (extent.width + groupXY - 1u) / groupXY;
        uint32_t groupsY = (extent.height + groupXY - 1u) / groupXY;
        stages.push_back({label, uses, [&kernel, encoded, groupsX, groupsY, groupsZ](CommandBuffer& cmd) {
            return kernel.dispatch(cmd, encoded, groupsX, groupsY, groupsZ);
        }});
    };
    const uint32_t traceGroupsZ = (extent.depth * raysPerFroxel + 3u) / 4u;
    add("Lumen volume furthest depth", depth_, *packet, depthUses, 8, 1);
    add(hardwareRayTracing_ ? "Trace Lumen volume (HWRT)" : "Trace Lumen volume",
        trace_, tracePacket, traceUses, 4, traceGroupsZ);
    if (spatialFilter) {
        add("Filter Lumen volume X", filterX_, *packet, filterForward, 4, traceGroupsZ);
        add("Filter Lumen volume Y", filterY_, *packet, filterBackward, 4, traceGroupsZ);
        add("Filter Lumen volume Z", filterZ_, *packet, filterForward, 4, traceGroupsZ);
    }
    add("Integrate Lumen volume SH", integrate_, *packet, integrateUses, 4, (extent.depth + 3u) / 4u);
    if (auto r = context.executeStages(stages, {}, imports); !r) { return r; }
    if (temporal) {
        if (auto r = history_.publishTextureState(commands, "ambient", HistorySlot::Current, ResourceState::ShaderRead, true); !r) {
            return r;
        }
        if (auto r = history_.publishTextureState(commands, "directional", HistorySlot::Current, ResourceState::ShaderRead, true); !r) {
            return r;
        }
        previous_ = {p.camera, context.frameIndex(), raster.sceneIdentity, revision, cut,
            activeSlices, extent.width, extent.height, extent.depth};
    }
    return {};
}

} // namespace

std::unique_ptr<RenderGraphPass> createLumenTranslucencyVolumePass()
{
    return std::make_unique<LumenTranslucencyVolumePass>();
}
} // namespace metallic::render::builtin_pass
