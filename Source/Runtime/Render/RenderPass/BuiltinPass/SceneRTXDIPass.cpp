#include "Runtime/Render/Core/MaterialCoverageShader.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "StreamRayTracingBindings.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"

#include <spdlog/spdlog.h>
#include "Runtime/Render/RenderGraph/NRDRuntime.h"
#include "Runtime/Render/SceneLightResources.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"

namespace metallic::render::builtin_pass {
namespace {

struct SceneRTXDIHistoryViews {
    TextureView* current = nullptr;
    TextureView* previous = nullptr;
    bool previousValid = false;
    HistoryTextureRef currentResource;
    HistoryTextureRef previousResource;
};

class SceneRTXDIPass final : public ComputePass {
public:
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        return {.features = SceneResourceFeatureBits::Geometry | SceneResourceFeatureBits::Materials |
            SceneResourceFeatureBits::MaterialTextures | SceneResourceFeatureBits::AccelerationStructure, .geometry = true, .textureFeedback = true};
    }

    void describeSceneView(const RenderGraphExecutionContext& context, MeshletStreamFrameDesc& view) const override
    {
        ViewCameraConstants camera{};
        if (const ViewConstants* contextView = context.viewConstants()) {
            camera = contextView->current;
        } else {
            buildCamera(context.width(), context.height(), context.properties(), sceneResources_.bounds(), camera);
        }
        describeStreamRayView(camera, context.width(), context.height(), context.displayHeight(), context.properties(), view);
    }

    RenderGraphSceneDependency sceneDependency() const override { return {.source = RenderGraphSceneSource::World, .materialParameters = MaterialParameterUpdate::Refresh}; }

    ~SceneRTXDIPass() override = default;

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            EnvironmentLightingSubsystem::kSubsystemId, GPUSceneSubsystem::kSubsystemId,
        };
        return required;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        auto& color = reflection.addTextureOutput("color", "ReSTIR DI many-light direct illumination")
            .storageWrite();
        color.format = Format::RGBA32Sfloat;
        color.colorEncoding = DisplayColorEncoding::SceneLinear;
        reflection.addTextureOutput("noisyDiffuse", "RELAX diffuse radiance and hit distance")
            .storageWrite()
            .format = Format::RGBA16Sfloat;
        reflection.addTextureOutput("noisySpecular", "RELAX specular radiance and hit distance")
            .storageWrite()
            .format = Format::RGBA16Sfloat;
        reflection.addTextureOutput("normalRoughness", "NRD packed world normal and roughness")
            .storageWrite()
            .format = nrdNormalRoughnessFormat();
        reflection.addTextureOutput("motionVectors", "NRD previous-minus-current UV motion")
            .storageWrite()
            .format = Format::RGBA16Sfloat;
        reflection.addTextureOutput("viewZ", "NRD linear view depth")
            .storageWrite()
            .format = Format::R16Sfloat;
        reflection.addTextureOutput("baseColorMetalness", "NRD base color and metalness")
            .storageWrite()
            .format = Format::RGBA8Unorm;
        reflection.addTextureOutput("emissive", "Emissive and background radiance")
            .storageWrite()
            .format = Format::RGBA32Sfloat;
        return reflection;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        if (auto* color = context.output("color")) {
            color->colorEncoding = visualizationModeFromProperties(context.properties()) == kRTXDIVisualizationShaded
                ? DisplayColorEncoding::SceneLinear : DisplayColorEncoding::sRGB;
        }
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        std::vector<RenderGraphRuntimeSetting> settings{
            runtimeFloatSetting("lodPixelError", "LOD Error (display px)", 1.5f, 0.05f, 16.0f),
            runtimeFloatSetting("lodBias", "LOD Bias", 0.0f, -4.0f, 4.0f),
            runtimeEnumSetting("lightSource", "Light Source", "scene",
                {{"Scene / Virtual Lights", "scene"}, {"Synthetic Benchmark", "bench"}}, true),
            runtimeIntSetting(
                "lightCount",
                "Benchmark Lights",
                static_cast<int32_t>(kDefaultRTXDILightCount),
                1,
                static_cast<int32_t>(kMaxRTXDILightCount),
                true),
            runtimeIntSetting(
                "initialSamples",
                "Initial Candidates",
                static_cast<int32_t>(kDefaultRTXDIInitialSamples),
                1,
                static_cast<int32_t>(kMaxRTXDIInitialSamples),
                true),
            runtimeBoolSetting(
                "localLightImportanceSampling",
                "Local Light PDF",
                true,
                true),
            runtimeBoolSetting("regirEnabled", "ReGIR Selector", true, true),
            runtimeIntSetting(
                "regirGridSize",
                "ReGIR Grid Resolution",
                static_cast<int32_t>(kDefaultReGIRGridSize),
                4,
                static_cast<int32_t>(kMaxReGIRGridSize),
                true),
            runtimeIntSetting(
                "regirLightsPerCell",
                "ReGIR Lights per Cell",
                static_cast<int32_t>(kDefaultReGIRLightsPerCell),
                8,
                static_cast<int32_t>(kMaxReGIRLightsPerCell),
                true),
            runtimeIntSetting(
                "regirBuildSamples",
                "ReGIR Build Samples",
                static_cast<int32_t>(kDefaultReGIRBuildSamples),
                1,
                static_cast<int32_t>(kMaxReGIRBuildSamples),
                true),
            runtimeFloatSetting(
                "regirSamplingJitter",
                "ReGIR Sampling Jitter",
                1.0f,
                0.0f,
                2.0f,
                true),
            runtimeIntSetting(
                "environmentSamples",
                "Environment Candidates",
                4,
                0,
                16,
                true),
            runtimeBoolSetting(
                "environmentImportanceSampling",
                "Environment PDF",
                true,
                true),
            runtimeIntSetting(
                "spatialSamples",
                "Spatial Neighbors",
                static_cast<int32_t>(kDefaultRTXDISpatialSamples),
                0,
                static_cast<int32_t>(kMaxRTXDISpatialSamples),
                true),
            runtimeIntSetting("maxHistoryLength", "History Length", 20, 1, 64, true),
            runtimeBoolSetting("temporalReuse", "Temporal Reuse", true, true),
            runtimeBoolSetting("spatialReuse", "Spatial Reuse", true, true),
            runtimeBoolSetting("initialVisibility", "Initial Visibility", true, true),
            runtimeBoolSetting("animateLights", "Animate Lights", true, true),
            runtimeFloatSetting("lightIntensity", "Light Intensity", 12.0f, 0.0f, 100.0f, true),
            runtimeFloatSetting("exposure", "Exposure", 1.0f, 0.05f, 8.0f),
            runtimeEnumSetting(
                "visualization",
                "Visualization",
                "shaded",
                {
                    {"Shaded", "shaded"},
                    {"Selected Light", "lightId"},
                    {"Reservoir History", "history"},
                    {"ReGIR Cells", "regirCells"},
                }),
            runtimeBoolSetting("flipBitangent", "Flip Bitangent", false, true),
        };
        appendStreamRayLODRuntimeSettings(settings);
        appendCameraRuntimeSettings(
            settings,
            std::array<float, 3>{0.0f, 0.25f, 3.0f},
            std::array<float, 3>{0.0f, 0.15f, 0.0f},
            50.0f,
            true);
        return settings;
    }

    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.preparedScene && context.preparedScene->snapshot &&
            context.preparedScene->snapshot->pathTraceResources) {
            if (const auto binding = context.preparedScene->snapshot->pathTraceResources->materialBinding()) {
                SceneShaderOptions coverageOptions;
                if (!prepareMaterialCoverageShader(binding->values().get(), coverageOptions, log)) {
                    return makeError(Error::Failure);
                }
            }
        }
        return {};
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr || context.graphicsQueue == nullptr) {
            log = "SceneRTXDIPass requires a device and graphics queue";
            return makeError(Error::InvalidArgument);
        }
        if (!context.device->capabilities().rayTracingAccelerationStructure ||
            !context.device->capabilities().rayQuery) {
            log = "SceneRTXDIPass requires rayTracingAccelerationStructure and rayQuery capabilities";
            return makeError(Error::Unsupported);
        }
        device_ = context.device;
        graphicsQueue_ = context.graphicsQueue;
        if (!context.preparedScene || !context.preparedScene->snapshot ||
            !context.preparedScene->snapshot->pathTraceResources) {
            log = "Scene resources were not prepared by StreamerSubsystem";
            return makeError(Error::InvalidArgument);
        }
        sceneResources_ = *context.preparedScene->snapshot->pathTraceResources;
        if (hasSlabMaterials()) {
            log = "Slab Closure programs require ScenePathTracePass or resident VBuffer lighting; RTXDI is not supported";
            return makeError(Error::Unsupported);
        }
        Result<> result;
        const uint64_t resourceRevision = sceneResources_.revision();
        if (resourceRevision != sceneResourceRevision_) {
            sceneResourceRevision_ = resourceRevision;
            resetHistory_ = true;
            hasPreviousCamera_ = false;
        }
        const auto valuePrograms = sceneResources_.materialBinding()->values();
        const uint64_t coverageKey = materialCoverageShaderKey(valuePrograms.get());
        if (rayQueryProgram_.valid() && compiledCoverageKey_ == coverageKey &&
            compiledTextureCount_ == sceneResources_.materialTextureCount()) {
            return {};
        }
        rayQueryProgram_.clear();
        rayQueryProgramEncoder_.clear();

        ShaderCompileResult computeCompile;
        SceneShaderOptions shaderOptions;
        if (!prepareMaterialCoverageShader(valuePrograms.get(), shaderOptions, log)) {
            return makeError(Error::Failure);
        }
        const auto request = makeSceneRayQueryRequest(SceneRayQueryProgram::RTXDI, shaderOptions);
        const ShaderRequestView source(request);
        result = ShaderRegistry::instance().getShader(source.desc(), computeCompile.diagnostics)
            .transform([&](auto value) { computeCompile = std::move(value); });
        if (!result) {
            log += "compileSlangShaderToSpirv(SceneRTXDI.sceneRtxdiMain) returned ";
            log += resultToString(result);
            if (!computeCompile.diagnostics.empty()) {
                log += ": ";
                log += computeCompile.diagnostics;
            }
            log += '\n';
            rayQueryProgram_.clear();
            rayQueryProgramEncoder_.clear();
            return result;
        }

        std::vector<ComputeResourceBindingDesc> bindings{
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene), .kind = ComputeResourceBindingKind::AccelerationStructure},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, output), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials), .kind = ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialValues), .kind = ComputeResourceBindingKind::StorageBuffer},
            {
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures),
                .kind = ComputeResourceBindingKind::SampledImage,
                .descriptorCount = sceneResources_.materialTextureCount(),
            },
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, reservoirCurrent), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, reservoirPrevious), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, positionCurrent), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, positionPrevious), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, normalCurrent), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, normalPrevious), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, noisyDiffuse), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, noisySpecular), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, nrdNormalRoughness), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, nrdMotion), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, nrdViewZ), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, baseColorMetalness), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, emissive), .kind = ComputeResourceBindingKind::StorageImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentMap), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentPdf), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lights), .kind = ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.celestialLights), .kind = ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.atmosphereParameters), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.transmittance), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.multiScattering), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.skyView), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.aerialPerspective), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.cloudShadow), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, regirGrid), .kind = ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightsPdf), .kind = ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, view), .kind = ComputeResourceBindingKind::StorageBuffer},
        };
        appendStreamRayLayout(bindings);
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .kind = ComputeResourceBindingKind::StorageBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandMip), .kind = ComputeResourceBindingKind::StorageBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandHits), .kind = ComputeResourceBindingKind::StorageBuffer});
        std::string programLog;
        result = initializeResourceKernel(
            *context.device,
            ResourceComputeKernelDesc{
                .spirv = computeCompile.spirv,
                .pushConstantSize = sizeof(SceneRTXDIPush),
                .bindings = bindings,
                .debugName = "SceneRTXDIPass",
                .resourceParameterSize = sizeof(SceneResourceParameters),
            }, rayQueryProgram_, rayQueryProgramEncoder_,
            programLog);
        if (!programLog.empty()) {
            if (!log.empty() && log.back() != '\n') {
                log += '\n';
            }
            log += programLog;
        }
        if (!result) {
            rayQueryProgram_.clear();
            rayQueryProgramEncoder_.clear();
        } else {
            compiledTextureCount_ = sceneResources_.materialTextureCount();
            compiledCoverageKey_ = coverageKey;
        }
        return result;
    }

    Result<> declareResourceRequests(
        const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder,
        std::string& log) override
    {
        EnvironmentLightingSubsystem* environmentSubsystem =
            context.subsystem<EnvironmentLightingSubsystem>();
        const scene::Scene* lightScene = context.runtimeScene();
        if (environmentSubsystem == nullptr || lightScene == nullptr || context.subsystems() == nullptr) {
            return {};
        }
        const auto worldEnvironment = resolveWorldEnvironment(lightScene, context.world());
        std::array<double, 3> observer{0.0, 0.0, 0.0};
        if (worldEnvironment.source == environment::EnvironmentSource::PhysicalAtmosphere) {
            ViewCameraConstants observerCamera{};
            if (const ViewConstants* contextView = context.viewConstants()) {
                observerCamera = contextView->current;
            } else {
                buildCamera(context.width(), context.height(), context.properties(), sceneResources_.bounds(), observerCamera);
            }
            observer = {observerCamera.eye[0], observerCamera.eye[1], observerCamera.eye[2]};
        }
        auto declared = environmentSubsystem->declareEnvironmentRequest(
            context,
            builder,
            EnvironmentRequest{
                .environment = worldEnvironment,
                .observerWorldMetres = observer,
                .viewId = context.viewKey(),
                .needCelestial = true,
            },
            log);
        if (!declared) {
            spdlog::error("Physical environment: {}", log);
            return makeError(declared.error());
        }
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        if (hasSlabMaterials()) { return makeError(Error::Unsupported); }
        std::string syncLog;
        if (sceneResources_.revision() != sceneResourceRevision_) {
            sceneResourceRevision_ = sceneResources_.revision();
            resetHistory_ = true;
            hasPreviousCamera_ = false;
        }
        if (device_ == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        const EnvironmentResourceSet* environmentResources = context.resources<EnvironmentResourceSet>();
        if (environmentResources == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        const EnvironmentLightingSnapshot& environment = environmentResources->lighting;
        const scene::Scene* lightScene = context.runtimeScene();
        if (!lightScene || !context.subsystems()) { return makeError(Error::InvalidArgument); }
        if (!environment.valid()) { return {}; }
        const auto& celestialRecords = environmentResources->celestialRecords;
        const CelestialLightingResources& celestial = environmentResources->celestial;
        if (celestial.buffer == nullptr) { return makeError(Error::InvalidArgument); }
        if (!celestialRecordsInitialized_ ||
            std::memcmp(celestialRecords.data(), celestialRecords_.data(), sizeof(celestialRecords)) != 0) {
            celestialRecords_ = celestialRecords;
            celestialRecordsInitialized_ = true;
            resetHistory_ = true;
        }
        Result<> lightResult;
        auto lighting = resolveSceneLighting(lightScene, context.world());
        const bool benchmark = context.properties().value("lightSource", std::string("scene")) == "bench";
        if (benchmark) {
            lighting.lights = benchmarkLights(context.properties(), sceneResources_.bounds(), frameIndex_);
        }
        const uint64_t previousLightRevision = lights_.revision();
        const uint32_t previousLightCount = lights_.lightCount();
        lightResult = lights_.update(*device_, context.commandBuffer(), *context.subsystems(),
            benchmark ? nullptr : lightScene, lighting);
        if (!lightResult) { return lightResult; }
        const float benchmarkIntensity = floatProperty(context.properties(), "lightIntensity", 12.0f);
        const bool benchmarkAnimated = boolProperty(&context.properties(), "animateLights", true);
        if (previousLightRevision != lights_.revision() &&
            (!benchmark || !wasBenchmark_ || previousLightCount != lights_.lightCount() ||
                benchmarkIntensity != previousBenchmarkIntensity_ || benchmarkAnimated != previousBenchmarkAnimated_)) {
            resetHistory_ = true;
        }
        wasBenchmark_ = benchmark;
        previousBenchmarkIntensity_ = benchmarkIntensity;
        previousBenchmarkAnimated_ = benchmarkAnimated;
        if (environment.resourceRevision != environmentResourceRevision_ ||
            environment.settingsRevision != environmentSettingsRevision_) {
            environmentResourceRevision_ = environment.resourceRevision;
            environmentSettingsRevision_ = environment.settingsRevision;
            resetHistory_ = true;
            hasPreviousCamera_ = false;
        }
        TextureHandle color = context.outputTexture("color");
        TextureHandle noisyDiffuse = context.outputTexture("noisyDiffuse");
        TextureHandle noisySpecular = context.outputTexture("noisySpecular");
        TextureHandle normalRoughness = context.outputTexture("normalRoughness");
        TextureHandle motionVectors = context.outputTexture("motionVectors");
        TextureHandle viewZ = context.outputTexture("viewZ");
        TextureHandle baseColorMetalness = context.outputTexture("baseColorMetalness");
        TextureHandle emissive = context.outputTexture("emissive");
        const auto& materialTextureViews = sceneResources_.materialTextureViews();
        TextureView* environmentTextureView = environment.radianceView;
        TextureView* environmentImportanceTextureView = environment.pdfView;
        if (!validTexture(color) ||
            !validTexture(noisyDiffuse) ||
            !validTexture(noisySpecular) ||
            !validTexture(normalRoughness) ||
            !validTexture(motionVectors) ||
            !validTexture(viewZ) ||
            !validTexture(baseColorMetalness) ||
            !validTexture(emissive) ||
            !rayQueryProgram_.valid() ||
            !sceneResources_.valid() ||
            materialTextureViews[0] == nullptr ||
            environmentTextureView == nullptr ||
            environmentImportanceTextureView == nullptr ||
            context.historyResources() == nullptr) {
            return makeError(Error::InvalidArgument);
        }

        SceneRTXDIHistoryViews reservoirHistory;
        SceneRTXDIHistoryViews positionHistory;
        SceneRTXDIHistoryViews normalHistory;
        Result<> result = prepareHistoryTexture(
            context,
            "reservoir",
            Format::RGBA32Uint,
            reservoirHistory);
        if (!result) {
            return result;
        }
        result = prepareHistoryTexture(
            context,
            "position",
            Format::RGBA32Sfloat,
            positionHistory);
        if (!result) {
            return result;
        }
        result = prepareHistoryTexture(
            context,
            "normal",
            Format::RGBA16Sfloat,
            normalHistory);
        if (!result) {
            return result;
        }

        SceneRTXDIPush push;
        buildPush(
            context.width(),
            context.height(),
            context.properties(),
            sceneResources_.bounds(),
            environment.settings,
            push);
        push.materialTextureCount = sceneResources_.materialTextureCount();
        push.lightCount = lights_.lightCount();
        if (!environment.mapAvailable) {
            push.behaviorFlags &= ~kRTXDIBehaviorEnvironmentEnabled;
        }
        push.frameIndex = frameIndex_++;

        ViewConstants view{};
        if (const ViewConstants* contextView = context.viewConstants()) {
            view = *contextView;
        } else {
            buildCamera(context.width(), context.height(), context.properties(), sceneResources_.bounds(), view.current);
        }
        const ViewCameraConstants currentCamera = view.current;
        const bool cameraHistoryValid =
            hasPreviousCamera_ &&
            previousCameraWidth_ == context.width() &&
            previousCameraHeight_ == context.height();
        const bool historyValid =
            !resetHistory_ &&
            cameraHistoryValid &&
            reservoirHistory.previousValid &&
            positionHistory.previousValid &&
            normalHistory.previousValid;
        if (context.viewConstants() == nullptr) {
            view.previous = historyValid ? previousCamera_ : currentCamera;
        } else if (!historyValid) {
            view.previous = currentCamera;
        }
        push.hasHistory = historyValid ? 1u : 0u;
        auto viewBuffer = localViewBuffer_.resolve(*device_, context, view, context.width(), context.height(), historyValid);
        if (!viewBuffer) { return makeError(viewBuffer.error()); }

        {
            ReGIRBuildParameters reGIRBuild;
            reGIRBuild.lightCount = push.lightCount;
            reGIRBuild.buildSamples = uintProperty(
                context.properties(),
                "regirBuildSamples",
                kDefaultReGIRBuildSamples,
                1,
                kMaxReGIRBuildSamples);
            reGIRBuild.frameIndex = push.frameIndex;
            reGIRBuild.sceneCenter[0] = push.sceneCenterRadius[0];
            reGIRBuild.sceneCenter[1] = push.sceneCenterRadius[1];
            reGIRBuild.sceneCenter[2] = push.sceneCenterRadius[2];
            reGIRBuild.sceneRadius = push.sceneCenterRadius[3];
            reGIRBuild.samplingJitter = std::max(
                floatProperty(context.properties(), "regirSamplingJitter", 1.0f),
                0.0f);
            result = lights_.buildSampling(*device_, context.commandBuffer(), *context.subsystems(),
                reGIRBuild,
                uintProperty(context.properties(), "regirGridSize", kDefaultReGIRGridSize, 4, kMaxReGIRGridSize),
                uintProperty(context.properties(), "regirLightsPerCell", kDefaultReGIRLightsPerCell, 8, kMaxReGIRLightsPerCell),
                (push.behaviorFlags & kRTXDIBehaviorReGIR) != 0u ||
                    visualizationModeFromProperties(context.properties()) == kRTXDIVisualizationReGIRCells, syncLog);
            if (!result) {
                return result;
            }
        }

        TextureView* const environmentTextureViews[] = {environmentTextureView};
        TextureView* const atmosphereTransmittanceViews[]{environment.transmittanceView};
        TextureView* const atmosphereMultiScatteringViews[]{environment.multiScatteringView};
        TextureView* const atmosphereSkyViews[]{environment.skyView};
        TextureView* const atmosphereCloudShadowViews[] = {environment.cloudShadowView};
        TextureView* const localLightPdfViews[] = {lights_.lightPdfView()};
        TextureView* const environmentImportanceTextureViews[] = {environmentImportanceTextureView};
        const auto* prepared = context.preparedScene();
        if (!prepared || !prepared->geometry) { return makeError(Error::InvalidArgument); }
        const auto streamGeometry = prepared->geometry->deferredGpuResources();
        if (!streamGeometry.valid() || !streamGeometry.accelerationStructure) { return makeError(Error::InvalidArgument); }
        std::vector<ComputeDispatchBinding> bindings{
            {
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene),
                .accelerationStructure =
                    streamGeometry.accelerationStructure,
            },
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, output), .textureView = color.view()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials), .buffer = sceneResources_.materialBuffer()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialValues), .buffer = sceneResources_.materialBinding()->valueBuffer()
                ? sceneResources_.materialBinding()->valueBuffer() : sceneResources_.materialBuffer()},
            {
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures),
                .textureViews = materialTextureViews,
                .sampledImages = sceneResources_.materialTextureSnapshot(),
            },
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, reservoirCurrent), .textureView = reservoirHistory.current},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, reservoirPrevious), .textureView = reservoirHistory.previous},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, positionCurrent), .textureView = positionHistory.current},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, positionPrevious), .textureView = positionHistory.previous},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, normalCurrent), .textureView = normalHistory.current},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, normalPrevious), .textureView = normalHistory.previous},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, noisyDiffuse), .textureView = noisyDiffuse.view()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, noisySpecular), .textureView = noisySpecular.view()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, nrdNormalRoughness), .textureView = normalRoughness.view()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, nrdMotion), .textureView = motionVectors.view()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, nrdViewZ), .textureView = viewZ.view()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, baseColorMetalness), .textureView = baseColorMetalness.view()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, emissive), .textureView = emissive.view()},
            {
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentMap),
                .textureViews = {environmentTextureViews, static_cast<uint32_t>(std::size(environmentTextureViews))},
            },
            {
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightsPdf),
                .textureViews = {localLightPdfViews, static_cast<uint32_t>(std::size(localLightPdfViews))},
            },
            {
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentPdf),
                .textureViews = {environmentImportanceTextureViews, static_cast<uint32_t>(std::size(environmentImportanceTextureViews))},
            },
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lights), .buffer = lights_.buffer()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.celestialLights), .buffer = celestial.buffer.get()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, regirGrid), .buffer = lights_.reGIRBuffer()},
            {.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, view), .buffer = *viewBuffer},
        };
        appendStreamRayBindings(bindings, streamGeometry, prepared->geometry->shadingChangeBuffer());
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .buffer = prepared->textureFeedback.samplingMetadata});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandMip), .buffer = prepared->textureFeedback.demandMip});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandHits), .buffer = prepared->textureFeedback.demandHits});
        if (environment.atmosphereParametersBuffer != nullptr) {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.atmosphereParameters), .buffer = environment.atmosphereParametersBuffer});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.transmittance), .textureViews = {atmosphereTransmittanceViews, 1}});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.multiScattering), .textureViews = {atmosphereMultiScatteringViews, 1}});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.skyView), .textureViews = {atmosphereSkyViews, 1}});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.aerialPerspective), .buffer = environment.aerialPerspectiveBuffer});
            if (environment.cloudShadowView != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.cloudShadow), .textureViews = {atmosphereCloudShadowViews, 1}});
            }
        }
        using Access = RenderGraphResourceAccess;
        const RenderGraphStageUse uses[] = {
            {"color", Access::TextureStorageWrite},
            {"noisyDiffuse", Access::TextureStorageWrite},
            {"noisySpecular", Access::TextureStorageWrite},
            {"normalRoughness", Access::TextureStorageWrite},
            {"motionVectors", Access::TextureStorageWrite},
            {"viewZ", Access::TextureStorageWrite},
            {"baseColorMetalness", Access::TextureStorageWrite},
            {"emissive", Access::TextureStorageWrite},
            {"reservoirCurrent", Access::TextureStorageWrite},
            {"reservoirPrevious", Access::TextureStorageRead},
            {"positionCurrent", Access::TextureStorageWrite},
            {"positionPrevious", Access::TextureStorageRead},
            {"normalCurrent", Access::TextureStorageWrite},
            {"normalPrevious", Access::TextureStorageRead},
        };
        const auto import = [](std::string_view name, const HistoryTextureRef& texture) {
            return RenderGraphTextureImport{name, texture.texture, texture.view,
                texture.state, ResourceState::General};
        };
        const RenderGraphTextureImport textures[] = {
            import("reservoirCurrent", reservoirHistory.currentResource),
            import("reservoirPrevious", reservoirHistory.previousResource),
            import("positionCurrent", positionHistory.currentResource),
            import("positionPrevious", positionHistory.previousResource),
            import("normalCurrent", normalHistory.currentResource),
            import("normalPrevious", normalHistory.previousResource),
        };
        const RenderGraphStage stages[] = {
            {"ReSTIR", uses, [&](CommandBuffer& commands) {
                return dispatchResources(rayQueryProgram_, rayQueryProgramEncoder_, ComputeDispatchDesc{
                    .commandBuffer = &commands,
                    .bindings = bindings,
                    .pushData = &push,
                    .pushDataSize = sizeof(push),
                    .groupCountX = (context.width() + 7) / 8,
                    .groupCountY = (context.height() + 7) / 8,
                    .groupCountZ = 1,
                });
            }},
        };
        result = context.executeStages(stages, {}, textures);
        if (!result) {
            return result;
        }

        HistoryResourceManager& history = *context.historyResources();
        for (const auto suffix : {"reservoir", "position", "normal"}) {
            const auto name = historyNameForContext(context, suffix);
            result = history.publishTextureState(context.commandBuffer(), name,
                HistorySlot::Current, ResourceState::General, true);
            if (!result) { return result; }
            result = history.publishTextureState(context.commandBuffer(), name,
                HistorySlot::Previous, ResourceState::General);
            if (!result) { return result; }
        }
        previousCamera_ = currentCamera;
        previousCameraWidth_ = context.width();
        previousCameraHeight_ = context.height();
        hasPreviousCamera_ = true;
        resetHistory_ = false;
        return {};
    }

private:
    bool hasSlabMaterials() const
    {
        const auto generation = sceneResources_.materialGeneration();
        if (!generation) { return false; }
        for (const auto& instance : generation->instances()) {
            const auto id = instance.program->definition->id;
            if (id == MaterialProgramId::SingleSlab || id == MaterialProgramId::DualSlab) { return true; }
        }
        return false;
    }

    static std::vector<scene::PunctualLight> benchmarkLights(
        const RenderGraphProperties& properties, const scene::Bounds& bounds, uint32_t frameIndex)
    {
        // The optional test bench now authors ordinary physical lights. Neither
        // the PDF builder nor the transport shaders synthesize a separate light type.
        const uint32_t count = uintProperty(properties, "lightCount", kDefaultRTXDILightCount, 1, kMaxRTXDILightCount);
        const float radius = bounds.valid ? std::max(bounds.radius(), 0.01f) : 1.0f;
        const float3 center = bounds.valid ? bounds.center() : float3(0.0f);
        const bool animate = boolProperty(&properties, "animateLights", true);
        const float animation = animate ? static_cast<float>(frameIndex) * 0.0125f : 0.0f;
        const double intensity = std::max(floatProperty(properties, "lightIntensity", 12.0f), 0.0f) *
            double(radius) * radius / count;
        const auto random = [](uint32_t value) {
            value ^= value >> 16u;
            value *= 0x7feb352du;
            value ^= value >> 15u;
            value *= 0x846ca68bu;
            value ^= value >> 16u;
            return float(value & 0x00ffffffu) / 16777216.0f;
        };
        std::vector<scene::PunctualLight> result(count);
        for (uint32_t index = 0; index < count; ++index) {
            const float layer = (float(index / 16u) + 0.5f) / float((count + 15u) / 16u);
            const float angle = float(index) * 2.39996322973f + animation * (0.55f + random(index + 19u));
            const float distance = radius * (0.55f + random(index * 11u + 7u) * 0.5f);
            const float wobble = animate
                ? std::sin(animation * (0.7f + random(index + 31u)) + float(index % 16u)) * radius * 0.08f : 0.0f;
            auto& light = result[index];
            light.name = "Benchmark " + std::to_string(index);
            light.position = center + float3(std::cos(angle) * distance,
                radius * (-0.2f + 1.6f * layer) + wobble, std::sin(angle) * distance);
            light.properties.color = float3(0.2f + 0.8f * random((index + 1u) * 3u),
                0.2f + 0.8f * random((index + 1u) * 3u + 1u),
                0.2f + 0.8f * random((index + 1u) * 3u + 2u));
            light.properties.intensity = intensity * (0.65f + random(index * 17u + 3u) * 0.7f);
            light.properties.intensityUnit = scene::LightUnit::Candela;
        }
        return result;
    }

    static bool validTexture(TextureHandle texture)
    {
        return texture.valid() && texture.texture() != nullptr && texture.view() != nullptr;
    }

    static Result<> prepareHistoryTexture(
        RenderGraphExecutionContext& context,
        std::string_view suffix,
        Format format,
        SceneRTXDIHistoryViews& outViews)
    {
        HistoryResourceManager* history = context.historyResources();
        if (history == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        const TextureDesc desc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Storage | TextureUsageBits::TransferSource,
            .format = format,
            .width = context.width(),
            .height = context.height(),
            .depth = 1,
            .mipCount = 1,
            .layerCount = 1,
            .memoryLocation = MemoryLocation::Device,
        };
        const std::string name = historyNameForContext(context, suffix);
        Result<> result = history->ensureTexture(name, desc, TextureViewDesc{.format = format});
        if (!result) {
            return result;
        }

        const HistoryTextureRef current = history->texture(name, HistorySlot::Current);
        const HistoryTextureRef previous = history->texture(name, HistorySlot::Previous);
        if (current.texture == nullptr || current.view == nullptr ||
            previous.texture == nullptr || previous.view == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        outViews.current = current.view;
        outViews.previous = previous.view;
        outViews.previousValid = previous.valid;
        outViews.currentResource = current;
        outViews.previousResource = previous;
        return {};
    }

    static std::string historyNameForContext(
        const RenderGraphExecutionContext& context,
        std::string_view suffix)
    {
        std::string name("SceneRTXDIPass.");
        name += context.passName();
        name += '.';
        name += suffix;
        return name;
    }

    static uint32_t uintProperty(
        const RenderGraphProperties& properties,
        const char* key,
        uint32_t fallback,
        uint32_t minimum,
        uint32_t maximum)
    {
        if (!properties.is_object()) {
            return fallback;
        }
        auto iter = properties.find(key);
        if (iter == properties.end() || !iter->is_number()) {
            return fallback;
        }
        int64_t value = static_cast<int64_t>(fallback);
        if (iter->is_number_integer()) {
            value = iter->get<int64_t>();
        } else {
            value = static_cast<int64_t>(iter->get<double>());
        }
        return static_cast<uint32_t>(std::clamp<int64_t>(value, minimum, maximum));
    }

    static float finiteOr(float value, float fallback)
    {
        return std::isfinite(value) ? value : fallback;
    }

    static float floatProperty(
        const RenderGraphProperties& properties,
        const char* key,
        float fallback)
    {
        if (!properties.is_object()) {
            return fallback;
        }
        auto iter = properties.find(key);
        if (iter == properties.end() || !iter->is_number()) {
            return fallback;
        }
        return finiteOr(iter->get<float>(), fallback);
    }

    static const RenderGraphProperties* cameraPropertiesFrom(const RenderGraphProperties& properties)
    {
        if (!properties.is_object()) {
            return nullptr;
        }
        auto iter = properties.find("camera");
        return iter != properties.end() && iter->is_object() ? &(*iter) : nullptr;
    }

    static float cameraFloat(const RenderGraphProperties* camera, const char* key, float fallback)
    {
        if (camera == nullptr) {
            return fallback;
        }
        auto iter = camera->find(key);
        return iter != camera->end() && iter->is_number()
            ? finiteOr(iter->get<float>(), fallback)
            : fallback;
    }

    static float3 cameraVec3(
        const RenderGraphProperties* camera,
        const char* key,
        const float3& fallback)
    {
        if (camera == nullptr) {
            return fallback;
        }
        auto iter = camera->find(key);
        if (iter == camera->end() || !iter->is_array() || iter->size() < 3) {
            return fallback;
        }
        float values[3] = {fallback.x, fallback.y, fallback.z};
        for (size_t index = 0; index < 3; ++index) {
            if ((*iter)[index].is_number()) {
                values[index] = finiteOr((*iter)[index].get<float>(), values[index]);
            }
        }
        return float3(values[0], values[1], values[2]);
    }

    static bool cameraIsOrthographic(const RenderGraphProperties* camera)
    {
        if (camera == nullptr) {
            return false;
        }
        auto iter = camera->find("projection");
        if (iter == camera->end() || !iter->is_string()) {
            return false;
        }
        const std::string projection = iter->get<std::string>();
        return projection == "orthographic" || projection == "ortho";
    }

    static uint32_t visualizationModeFromProperties(const RenderGraphProperties& properties)
    {
        if (!properties.is_object()) {
            return kRTXDIVisualizationShaded;
        }
        auto iter = properties.find("visualization");
        if (iter == properties.end() || !iter->is_string()) {
            return kRTXDIVisualizationShaded;
        }
        const std::string mode = iter->get<std::string>();
        if (mode == "lightId" || mode == "light" || mode == "selectedLight") {
            return kRTXDIVisualizationLightId;
        }
        if (mode == "history" || mode == "reservoirHistory") {
            return kRTXDIVisualizationHistory;
        }
        if (mode == "regirCells" || mode == "regir") {
            return kRTXDIVisualizationReGIRCells;
        }
        return kRTXDIVisualizationShaded;
    }

    static void writeParamVec3(const float3& value, float out[4], float w)
    {
        out[0] = value.x;
        out[1] = value.y;
        out[2] = value.z;
        out[3] = w;
    }

    static void buildCamera(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties,
        const scene::Bounds& drawBounds,
        ViewCameraConstants& outCamera)
    {
        outCamera = ViewCameraConstants{};
        const float3 center = drawBounds.center();
        const float3 halfExtent = (drawBounds.max - drawBounds.min) * 0.5f;
        const float radius = std::max(drawBounds.radius(), 0.01f);
        const float aspect = height == 0 ? 1.0f : static_cast<float>(width) / static_cast<float>(height);
        const float frameHalfHeight = std::max(halfExtent.y, halfExtent.x / std::max(aspect, 0.001f));
        const RenderGraphProperties* camera = cameraPropertiesFrom(properties);
        constexpr float kPi = 3.14159265358979323846f;
        const float fovDegrees = std::clamp(cameraFloat(camera, "fovDegrees", 50.0f), 1.0f, 179.0f);
        const float fovRadians = fovDegrees * (kPi / 180.0f);
        const float defaultDistance = std::max(
            frameHalfHeight > 0.000001f
                ? frameHalfHeight / (0.72f * std::tan(fovRadians * 0.5f)) + radius
                : radius * 2.5f,
            0.05f);
        const float3 defaultEye(center.x, center.y + radius * 0.45f, center.z + defaultDistance);
        const float3 eye = cameraVec3(camera, "eye", defaultEye);
        const float3 target = cameraVec3(camera, "center", center);
        const float3 up = cameraVec3(camera, "up", float3(0.0f, 1.0f, 0.0f));
        const float zNear = std::max(cameraFloat(camera, "znear", 0.001f), 0.0001f);
        const float zFar = std::max(
            cameraFloat(camera, "zfar", defaultDistance + radius * 4.0f),
            zNear + 0.001f);
        const float cameraDistance = std::max(length(eye - target), 0.001f);
        const float defaultOrthoHeight = std::max(2.0f * cameraDistance * std::tan(fovRadians * 0.5f), 0.0001f);
        const float orthoHeight = std::max(cameraFloat(camera, "orthoHeight", defaultOrthoHeight), 0.0001f);

        writeParamVec3(eye, outCamera.eye, 0.0f);
        writeParamVec3(target, outCamera.center, 0.0f);
        writeParamVec3(up, outCamera.upProjection, cameraIsOrthographic(camera) ? 1.0f : 0.0f);
        outCamera.viewport[0] = aspect;
        outCamera.viewport[1] = static_cast<float>(width);
        outCamera.viewport[2] = static_cast<float>(height);
        outCamera.viewport[3] = fovRadians;
        outCamera.clipOrtho[0] = zNear;
        outCamera.clipOrtho[1] = zFar;
        outCamera.clipOrtho[2] = orthoHeight;
        outCamera.clipOrtho[3] = 1.0f;
    }

    static void buildPush(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties,
        const scene::Bounds& drawBounds,
        const EnvironmentSettings& environment,
        SceneRTXDIPush& outPush)
    {
        outPush = SceneRTXDIPush{};
        constexpr float kPi = 3.14159265358979323846f;
        const float3 center = drawBounds.center();
        const float radius = std::max(drawBounds.radius(), 0.01f);
        writeParamVec3(center, outPush.sceneCenterRadius, radius);
        outPush.width = width;
        outPush.height = height;
        outPush.lightCount = uintProperty(properties, "lightCount", kDefaultRTXDILightCount, 1, kMaxRTXDILightCount);
        outPush.initialSampleCount = uintProperty(
            properties,
            "initialSamples",
            kDefaultRTXDIInitialSamples,
            1,
            kMaxRTXDIInitialSamples);
        outPush.spatialSampleCount = uintProperty(
            properties,
            "spatialSamples",
            kDefaultRTXDISpatialSamples,
            0,
            kMaxRTXDISpatialSamples);
        outPush.maxHistoryLength = uintProperty(properties, "maxHistoryLength", 20, 1, 64);
        outPush.behaviorFlags = 0u;
        auto setBehavior = [&outPush](uint32_t flag, bool enabled) {
            if (enabled) {
                outPush.behaviorFlags |= flag;
            }
        };
        setBehavior(kRTXDIBehaviorTemporalReuse, boolProperty(&properties, "temporalReuse", true));
        setBehavior(kRTXDIBehaviorSpatialReuse, boolProperty(&properties, "spatialReuse", true));
        setBehavior(kRTXDIBehaviorInitialVisibility, boolProperty(&properties, "initialVisibility", true));
        setBehavior(kRTXDIBehaviorAnimateLights, boolProperty(&properties, "animateLights", true));
        outPush.behaviorFlags |=
            visualizationModeFromProperties(properties) << kRTXDIBehaviorVisualizationShift;
        outPush.bitangentFlip = boolProperty(&properties, "flipBitangent", false) ? -1.0f : 1.0f;
        outPush.lightIntensity = std::max(floatProperty(properties, "lightIntensity", 12.0f), 0.0f);
        outPush.exposure = std::max(floatProperty(properties, "exposure", 1.0f), 0.001f);
        outPush.outputLinear = 1u;
        setBehavior(
            kRTXDIBehaviorLocalLightImportance,
            boolProperty(&properties, "localLightImportanceSampling", true));
        setBehavior(kRTXDIBehaviorReGIR, boolProperty(&properties, "regirEnabled", true));
        outPush.environmentSampleCount = uintProperty(properties, "environmentSamples", 4, 0, 16);
        setBehavior(
            kRTXDIBehaviorEnvironmentImportance,
            boolProperty(&properties, "environmentImportanceSampling", true));
        setBehavior(
            kRTXDIBehaviorEnvironmentEnabled,
            environment.enabled);
        setBehavior(
            kRTXDIBehaviorEnvironmentVisible,
            environment.visible);
        outPush.environmentIntensity = std::max(environment.intensity, 0.0f);
        outPush.environmentRotationRadians = environment.rotationDegrees * (kPi / 180.0f);
    }

    ScenePathTraceResources sceneResources_;
    ComputeKernel rayQueryProgram_;
    ComputeResourceEncoder rayQueryProgramEncoder_;
    LocalViewBufferPool localViewBuffer_;
    uint32_t compiledTextureCount_ = 0;
    uint64_t compiledCoverageKey_ = 0;
    Device* device_ = nullptr;
    Queue* graphicsQueue_ = nullptr;
    SceneLightResources lights_;
    bool wasBenchmark_ = false;
    bool previousBenchmarkAnimated_ = false;
    float previousBenchmarkIntensity_ = 0.0f;
    uint64_t sceneResourceRevision_ = 0;
    uint64_t environmentResourceRevision_ = 0;
    GPUCelestialLightRecords celestialRecords_{};
    bool celestialRecordsInitialized_ = false;
    uint64_t environmentSettingsRevision_ = 0;
    uint32_t frameIndex_ = 0;
    ViewCameraConstants previousCamera_;
    uint32_t previousCameraWidth_ = 0;
    uint32_t previousCameraHeight_ = 0;
    bool hasPreviousCamera_ = false;
    bool resetHistory_ = true;
};

} // namespace

std::unique_ptr<RenderGraphPass> createSceneRtxdiPass()
{
    return std::make_unique<SceneRTXDIPass>();
}

} // namespace metallic::render::builtin_pass
