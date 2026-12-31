#include "Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassInternal.h"
#include "Runtime/Render/Environment/CloudNeuralResources.h"
#include "Runtime/Render/Material/RectLightLTCData.h"

#include <utility>

namespace metallic::render::builtin_pass {

using namespace openpbr;
using namespace scene_path_trace_detail;

Result<> ScenePathTracePass::declareResourceRequests(
    const RenderGraphResourceRequestContext& context,
    RenderGraphResourceRequestBuilder& builder,
    std::string& log)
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
        if ((visibilityDeferred_ || diagnosticUsesVisibilityStream())) {
            if (const auto upstreamObserver = context.inputObserver("rasterInfo")) {
                observer = *upstreamObserver;
            } else {
                const ViewCameraConstants camera = buildCameraConstants(
                    context.width(), context.height(), context.properties(), sceneResources_.bounds());
                observer = {camera.eye[0], camera.eye[1], camera.eye[2]};
            }
        } else {
            const ViewCameraConstants camera = buildCameraConstants(
                context.width(), context.height(), context.properties(), sceneResources_.bounds());
            observer = {camera.eye[0], camera.eye[1], camera.eye[2]};
        }
    }
    const bool needAerialBuffer =
        !(visibilityDeferred_ && boolProperty(context.properties(), "independentViewClouds", false));
    auto declared = environmentSubsystem->declareEnvironmentRequest(
        context,
        builder,
        EnvironmentRequest{
            .environment = worldEnvironment,
            .observerWorldMetres = observer,
            .viewId = context.viewKey(),
            .needCelestial = true,
            .needAerialBuffer = needAerialBuffer,
            .observerHysteresisMetres = visibilityDeferred_ ? 100.0 : 0.0,
        },
        log);
    if (!declared) {
        spdlog::error("Physical environment: {}", log);
        return makeError(declared.error());
    }
    return {};
}

Result<> ScenePathTracePass::execute(RenderGraphExecutionContext& context)
{
    std::string log;
    const auto options = PathTracePlan::parse(context.properties(), planMode(), context.width(), context.height(), log);
    if (!options) {
        spdlog::error("ScenePathTracePass: {}", log);
        return makeError(options.error());
    }
    if (*options != compiledPlan_.options) {
        spdlog::error("ScenePathTracePass path configuration changed without recompiling the graph");
        return makeError(Error::InvalidArgument);
    }
    if (compiledPlan_.options.rayMaterialQueue() && pendingRayMaterialStatus_.statusBuffer != nullptr &&
        (!pendingRayMaterialStatus_.completion.valid() || pendingRayMaterialStatus_.completion.isComplete())) {
        Buffer* prevStatusBuffer = pendingRayMaterialStatus_.statusBuffer;
        pendingRayMaterialStatus_ = {};
        RayMaterialQueueFrameStatus prevStatus{};
        std::string statusLog;
        const Result<> statusResult = readAndValidateRayMaterialQueueStatus(*prevStatusBuffer, prevStatus, statusLog, true);
        if (!statusResult && prevStatus.validatedByHost == 0u) {
            spdlog::error("[ScenePathTracePass] {}", statusLog);
            return statusResult;
        }
    }
    if (errorProgram_.valid()) {
        for (const char* name : {"color", "albedo", "specularAlbedo", "normalRoughness",
                "motionVectors", "deviceDepth", "alphaBlendMask", "linearDepth", "specularHitDistance", "depth"}) {
            auto output = context.outputTexture(name);
            if (!output.valid()) { continue; }
            const uint32_t color = std::string_view(name) == "color";
            const ComputeDispatchBinding binding{.binding = METALLIC_RESOURCE_MEMBER(OutputImageResourceParameters, output), .textureView = output.view()};
            auto result = dispatchResources(errorProgram_, errorEncoder_, {.commandBuffer = &context.commandBuffer(),
                .bindings = {&binding, 1}, .pushData = &color, .pushDataSize = sizeof(color),
                .groupCountX = (context.width() + 7) / 8, .groupCountY = (context.height() + 7) / 8});
            if (!result) { return result; }
        }
        return {};
    }
    CPUProfileRecorder profiler;
    const auto result = executeProfiled(context, visibilityDeferred_ ? &profiler : nullptr);
    context.publishCpuProfile(profiler.sections);
    return result;
}

Result<> ScenePathTracePass::executeProfiled(RenderGraphExecutionContext& context, CPUProfileRecorder* profiler)
{
    CPUProfileScope profile(profiler, "Validate scene and environment");
    std::string syncLog;
    // RenderGraph prepares a single scene generation before recording any pass.
    // StreamerSubsystem publishes geometry, material tables and RTAS together;
    // a pass never resolves an authored path midway through this frame.
    if (sceneResources_.revision() != sceneResourceRevision_) {
        if (auto result = compiledPlan_.options.validateMaterialTarget(sceneResources_.materialBinding().get(), syncLog); !result) {
            spdlog::error("{}", syncLog);
            return result;
        }
        sceneResourceRevision_ = sceneResources_.revision();
        resetAccumulation_ = true;
        hasPreviousCamera_ = false;
        sharcClearPending_ = true;
    }
    const EnvironmentResourceSet* environmentResources = context.resources<EnvironmentResourceSet>();
    if (environmentResources == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    const EnvironmentLightingSnapshot& environment = environmentResources->lighting;
    const scene::Scene* lightScene = context.runtimeScene();
    if (lightScene == nullptr || context.subsystems() == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    MeshletStreamDeferredGPUResourcesView diagnosticStream;
    VisibilityBufferFrameInfo diagnosticInfo{};
    if (compiledPlan_.options.diagnosticVisibilityStream) {
        const auto metadata = context.inputBuffer("rasterInfo");
        const auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
        auto* accelerationStructure = context.inputAccelerationStructure("accelerationStructure");
        if (!metadata.valid() || metadata.desc().size != sizeof(diagnosticInfo) ||
            metadata.desc().memoryLocation != MemoryLocation::HostUpload || gpuScene == nullptr ||
            accelerationStructure == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        const void* mapped = metadata.buffer()->map();
        if (mapped == nullptr) { return makeError(Error::Failure); }
        std::memcpy(&diagnosticInfo, mapped, sizeof(diagnosticInfo));
        metadata.buffer()->unmap();
        const auto* stream = gpuScene->visibilityStream(
            {diagnosticInfo.lightGridViewIndex, diagnosticInfo.lightGridViewGeneration},
            diagnosticInfo.frameIndex, diagnosticInfo.sceneIdentity);
        if (diagnosticInfo.width != context.width() || diagnosticInfo.height != context.height() ||
            diagnosticInfo.frameIndex != context.frameIndex() ||
            diagnosticInfo.sceneIdentity != lightScene->resourceIdentity() || stream == nullptr ||
            stream->accelerationStructure != accelerationStructure || stream->shadingChangeBuffer == nullptr) {
            spdlog::error("Path-trace diagnostic requires the current visibility producer's scene, view and CLAS publication");
            return makeError(Error::InvalidArgument);
        }
        diagnosticStream = *stream;
    }
    if (!environment.valid()) {
        if (compiledPlan_.options.rayMaterialQueue()) {
            if (const auto statusOut = context.outputBuffer("rayMaterialQueueStatus"); statusOut.valid()) {
                if (void* mapped = statusOut.buffer()->map()) {
                    const RayMaterialQueueFrameStatus empty{};
                    std::memcpy(mapped, &empty, sizeof(empty));
                    statusOut.buffer()->flush({0, sizeof(empty)});
                    statusOut.buffer()->unmap();
                }
            }
        }
        return {};
    }
    if (!compiledPlan_.physicalAtmosphere &&
        environment.source == environment::EnvironmentSource::PhysicalAtmosphere &&
        device_ != nullptr && graphicsQueue_ != nullptr) {
        if (auto idleResult = device_->waitIdle(); !idleResult) {
            spdlog::error("[ScenePathTracePass] Wait idle before physical atmosphere recompile failed");
            return idleResult;
        }
        RenderGraphCompileContext recompileContext{};
        recompileContext.device = device_;
        recompileContext.graphicsQueue = graphicsQueue_;
        recompileContext.runtimeScene = lightScene;
        recompileContext.preparedScene = preparedScene_;
        recompileContext.dynamicMaterialParameters = dynamicMaterialParameters_;
        recompileContext.renderWorld = context.world();
        recompileContext.subsystemHost = context.subsystems();
        recompileContext.width = context.width();
        recompileContext.height = context.height();
        std::string recompileLog;
        if (auto recompileResult = compile(recompileContext, recompileLog); !recompileResult) {
            spdlog::error("[ScenePathTracePass] Physical atmosphere recompile failed: {}", recompileLog);
            return recompileResult;
        }
    }
    const auto& celestialRecords = environmentResources->celestialRecords;
    const CelestialLightingResources& celestial = environmentResources->celestial;
    if (celestial.buffer == nullptr) { return makeError(Error::InvalidArgument); }
    if (!celestialRecordsInitialized_ ||
        std::memcmp(celestialRecords.data(), celestialRecords_.data(), sizeof(celestialRecords)) != 0) {
        celestialRecords_ = celestialRecords;
        celestialRecordsInitialized_ = true;
        resetAccumulation_ = true;
        sharcClearPending_ = true;
    }
    profile.next("Prepare lights and sampling");
    const uint64_t previousLightRevision = lights_.revision();
    const auto resolvedLighting = resolveSceneLighting(lightScene, context.world());
    Result<> lightResult = lights_.update(*device_, context.commandBuffer(), *context.subsystems(),
        lightScene, resolvedLighting);
    if (!lightResult) { return lightResult; }
    if (previousLightRevision != lights_.revision()) {
        resetAccumulation_ = true;
        // Invalidate radiance caches as well as the displayed accumulation.
        sharcClearPending_ = true;
    }
    if (!realtime_) {
        const auto& bounds = sceneResources_.bounds();
        const float3 center = bounds.valid ? bounds.center() : float3(0.0f);
        ReGIRBuildParameters sampling;
        sampling.lightCount = lights_.lightCount();
        sampling.frameIndex = static_cast<uint32_t>(context.frameIndex());
        sampling.sceneCenter[0] = center.x;
        sampling.sceneCenter[1] = center.y;
        sampling.sceneCenter[2] = center.z;
        sampling.sceneRadius = bounds.valid ? std::max(bounds.radius(), 0.01f) : 1.0f;
        lightResult = lights_.buildSampling(*device_, context.commandBuffer(), *context.subsystems(),
            sampling, 16, 16, true, syncLog);
        if (!lightResult) {
            spdlog::warn("[ScenePathTracePass] Physical light ReGIR build failed: {}", syncLog);
            return lightResult;
        }
    }
    if (environment.resourceRevision != environmentResourceRevision_ ||
        environment.settingsRevision != environmentSettingsRevision_) {
        environmentResourceRevision_ = environment.resourceRevision;
        environmentSettingsRevision_ = environment.settingsRevision;
        resetAccumulation_ = true;
        hasPreviousCamera_ = false;
        sharcClearPending_ = true;
    }
    TextureHandle color = context.outputTexture("color");
    const auto textureFeedback = context.preparedScene() ? context.preparedScene()->textureFeedback : TextureFeedbackResources{};
    profile.next("Prepare output and shading parameters");
    const auto& materialTextureViews = sceneResources_.materialTextureViews();
    const auto textureSnapshot = sceneResources_.materialTextureSnapshot();
    const auto* frameScene = context.preparedScene();
    // CPU revisions cover scene edits only. Streaming cut changes are
    // consumed on the GPU by PT and SHaRC in their producing frame; physical
    // AS relocation and delayed readback must not trigger another reset.
    const uint64_t geometryRevision = frameScene && frameScene->geometry ? frameScene->geometry->shadingRevision() : 0;
    if (textureSnapshot != previousTextureSnapshot_ || geometryRevision != geometryShadingRevision_) {
        resetAccumulation_ = true;
        sharcClearPending_ = true;
        previousTextureSnapshot_ = textureSnapshot;
        geometryShadingRevision_ = geometryRevision;
    }
    TextureView* environmentTextureView = environment.radianceView;
    TextureView* environmentImportancePdfView = environment.pdfView;
    TextureView* const environmentTextureViews[] = {environmentTextureView};
    TextureView* const environmentImportancePdfViews[] = {environmentImportancePdfView};
    TextureView* const punctualPdfViews[] = {lights_.lightPdfView()};
    const bool useOpenPBR = compiledPlan_.options.openPBR();
    const bool exportGuides = compiledPlan_.options.exportGuides;
    TextureHandle albedo = exportGuides ? context.outputTexture("albedo") : TextureHandle{};
    TextureHandle specularAlbedo = exportGuides ? context.outputTexture("specularAlbedo") : TextureHandle{};
    TextureHandle normalRoughness = exportGuides ? context.outputTexture("normalRoughness") : TextureHandle{};
    TextureHandle motionVectors = exportGuides ? context.outputTexture("motionVectors") : TextureHandle{};
    TextureHandle linearDepth = exportGuides ? context.outputTexture("linearDepth") : TextureHandle{};
    TextureHandle specularHitDistance = exportGuides ? context.outputTexture("specularHitDistance") : TextureHandle{};
    TextureHandle depth = exportGuides ? context.outputTexture("depth") : TextureHandle{};

    uint32_t cacheMode = compiledPlan_.options.sharc ? kScenePathTraceCacheModeSharc : kScenePathTraceCacheModeOff;
    ComputeKernel* renderProgram = &programs_[static_cast<size_t>(PathTracePermutation::Base)];
    bool wavefrontValid = false;
    bool rayMaterialValid = false;
    if (compiledPlan_.options.wavefront()) {
        if (cacheMode == kScenePathTraceCacheModeSharc &&
            (!wavefrontShadeOpaquePrograms_[1].valid() ||
             !wavefrontShadeComplexPrograms_[1].valid() ||
             !programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)].valid() ||
             !sharcClearProgram_.valid() ||
             !sharcResolveProgram_.valid())) {
            cacheMode = kScenePathTraceCacheModeOff;
        }
        const size_t activeSlot = cacheMode == kScenePathTraceCacheModeSharc ? 1u : 0u;
        wavefrontValid = wavefrontPrimaryProgram_.valid() && wavefrontIntersectProgram_.valid() &&
            wavefrontShadeOpaquePrograms_[activeSlot].valid() &&
            wavefrontShadeComplexPrograms_[activeSlot].valid();
        renderProgram = &wavefrontShadeOpaquePrograms_[activeSlot];
    } else if (compiledPlan_.options.rayMaterialQueue()) {
        rayMaterialValid = rayMaterialQueue_.valid() &&
            std::all_of(rayMaterialPrograms_.begin(), rayMaterialPrograms_.end(),
                [](const ComputeKernel& program) { return program.valid(); });
        renderProgram = &rayMaterialPrograms_[0];
    } else if (cacheMode == kScenePathTraceCacheModeSharc) {
        if (!programs_[static_cast<size_t>(PathTracePermutation::SharcQuery)].valid() ||
            !programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)].valid() ||
            !sharcClearProgram_.valid() ||
            !sharcResolveProgram_.valid()) {
            cacheMode = kScenePathTraceCacheModeOff;
            renderProgram = &programs_[static_cast<size_t>(PathTracePermutation::Base)];
        } else {
            renderProgram = &programs_[static_cast<size_t>(PathTracePermutation::SharcQuery)];
        }
    }

    if (!color.valid() ||
        color.view() == nullptr ||
        renderProgram == nullptr ||
        !(compiledPlan_.options.wavefront() ? wavefrontValid :
            (compiledPlan_.options.rayMaterialQueue() ? rayMaterialValid :
                (compiledPlan_.options.rayPipeline() ? rayProgram_.valid() : renderProgram->valid()))) ||
        !sceneResources_.valid() ||
        materialTextureViews[0] == nullptr ||
        environmentTextureView == nullptr ||
        environmentImportancePdfView == nullptr ||
        (useOpenPBR && !openPBRLuts_.valid()) ||
        (exportGuides &&
            (!validTexture(albedo) ||
                !validTexture(specularAlbedo) ||
                !validTexture(normalRoughness) ||
                !validTexture(motionVectors) ||
                !validTexture(linearDepth) ||
                !validTexture(specularHitDistance) ||
                !validTexture(depth)))) {
        return makeError(Error::InvalidArgument);
    }

    ScenePathTracePush push;
    buildPush(
        context.width(),
        context.height(),
        context.properties(),
        environment.settings,
        environment.mapAvailable,
        push);
    ViewConstants viewConstants{};
    viewConstants.current = buildCameraConstants(
        context.width(),
        context.height(),
        context.properties(),
        sceneResources_.bounds());
    const float outputW = static_cast<float>(std::max(push.width, 1u));
    const float outputH = static_cast<float>(std::max(push.height, 1u));
    viewConstants.outputSize[0] = outputW;
    viewConstants.outputSize[1] = outputH;
    viewConstants.outputSize[2] = 1.0f / outputW;
    viewConstants.outputSize[3] = 1.0f / outputH;
    viewConstants.frame[0] = static_cast<uint32_t>(context.frameIndex());
    if (realtime_) {
        push.samples = uintProperty(context.properties(), "samples", kDefaultRealtimeEnvironmentSamples,
            1, kMaxRealtimeEnvironmentSamples);
    }
    push.materialTextureCount = sceneResources_.materialTextureCount();
    push.textureFeedbackEnabled = context.preparedScene() && context.preparedScene()->textureFeedbackEnabled ? 1u : 0u;
    push.cacheMode = cacheMode;
    push.outputLinear = 1u;
    TextureView* visibilityView = nullptr;
    TextureView* visibilityDepthView = nullptr;
    TextureView* domainView = nullptr;
    const GPUSceneGlobalBufferViews* deferredViews = nullptr;
    const ClusterLightGridSnapshot* lightGrid = nullptr;
    const MeshletStreamDeferredGPUResourcesView* deferredStream = nullptr;
    Buffer* deferredFrameInfo = nullptr;
    VisibilityBufferFrameInfo info;
    profile.next("Prepare visibility resources");
    if (visibilityDeferred_) {
        const auto visibility = context.inputTexture("visibility");
        const auto visibilityDepth = context.inputTexture("depth");
        const auto rasterInfo = context.inputBuffer("rasterInfo");
        auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
        if (!visibility.valid() || !visibilityDepth.valid() || !rasterInfo.valid() || gpuScene == nullptr ||
            rasterInfo.desc().size != sizeof(VisibilityBufferFrameInfo) ||
            rasterInfo.desc().memoryLocation != MemoryLocation::HostUpload) {
            return makeError(Error::InvalidArgument);
        }
        const void* mapped = rasterInfo.buffer()->map();
        if (mapped == nullptr) { return makeError(Error::Failure); }
        std::memcpy(&info, mapped, sizeof(info));
        rasterInfo.buffer()->unmap();
        const auto domain = context.inputTexture("domain");
        if ((info.reserved & 1u) != 0u && (!domain.valid() || domain.texture()->desc().format != Format::RGBA32Sfloat)) {
            spdlog::error("Displaced VBuffer requires the matching domain graph input");
            return makeError(Error::InvalidArgument);
        }
        domainView = domain.valid() ? domain.view() : visibilityDepth.view();
        deferredFrameInfo = rasterInfo.buffer();
        if (auto* frame = metallic::render::RenderFrameContext::from(context.commandBuffer())) {
            // rasterInfo is also CPU metadata for downstream passes. Bind an
            // immutable snapshot so the next recording cannot overwrite it
            // while this frame's material classification/decode reads it.
            auto free = std::find_if(deferredFrameInfoPool_.begin(), deferredFrameInfoPool_.end(),
                [](const auto& buffer) { return buffer.use_count() == 1; });
            if (free == deferredFrameInfoPool_.end()) {
                std::unique_ptr<Buffer> buffer;
                auto allocated = device_->createBuffer(rasterInfo.buffer()->desc()).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
                if (!allocated) { return allocated; }
                deferredFrameInfoPool_.emplace_back(std::move(buffer));
                free = std::prev(deferredFrameInfoPool_.end());
            }
            void* destination = (*free)->map();
            if (!destination) { return makeError(Error::Failure); }
            std::memcpy(destination, &info, sizeof(info));
            (*free)->flush({0, sizeof(info)});
            (*free)->unmap();
            deferredFrameInfo = free->get();
            frame->retain(*free);
        }
        deferredStream = gpuScene->visibilityStream({info.lightGridViewIndex, info.lightGridViewGeneration},
            info.frameIndex, info.sceneIdentity);
        if (!deferredStream) { return makeError(Error::InvalidArgument); }
        if (info.width != context.width() || info.height != context.height() || info.frameIndex != context.frameIndex() ||
            lightScene == nullptr || info.sceneIdentity != lightScene->resourceIdentity()) {
            spdlog::error("[VisibilityBufferDeferredPass] Raster scene/view mismatch: raster={}x{} scene={}, deferred={}x{} scene={}",
                info.width, info.height, info.sceneIdentity, context.width(), context.height(),
                lightScene != nullptr ? lightScene->resourceIdentity() : 0);
            return makeError(Error::InvalidArgument);
        }
        lightGrid = gpuScene->lightGrid({info.lightGridViewIndex, info.lightGridViewGeneration}, info.lightGridFrameSlot);
        if (lightGrid == nullptr || !lightGrid->valid()) {
            spdlog::error("Deferred lighting requires the current raster view LightGrid");
            return makeError(Error::InvalidArgument);
        }
        deferredViews = &gpuScene->globalBufferViews();
        if (!deferredViews->validFor(gpuScene->drawSet().generation, gpuScene->drawSet().revision)) {
            return makeError(Error::InvalidArgument);
        }
        std::memcpy(viewConstants.current.eye, info.eye, sizeof(info.eye));
        std::memcpy(viewConstants.current.center, info.center, sizeof(info.center));
        std::memcpy(viewConstants.current.upProjection, info.upProjection, sizeof(info.upProjection));
        std::memcpy(viewConstants.current.viewport, info.viewport, sizeof(info.viewport));
        std::memcpy(viewConstants.current.clipOrtho, info.clipOrtho, sizeof(info.clipOrtho));
        // Jitter is metadata, not part of the unjittered camera history.
        viewConstants.current.eye[3] = 0.0f;
        viewConstants.current.center[3] = 0.0f;
        push.deferredSettings = 0;
        if (visibilityDeferred_ && boolProperty(context.properties(), "halfPrecision", true)) {
            push.deferredSettings |= kScenePathTraceUseFP16Precision;
        }
        if (visibilityDeferred_ && boolProperty(context.properties(), "preExposedHdr", false) &&
            push.debugView == kScenePathTraceDebugViewFinal) {
            const int32_t preExposureExp = computeSceneHdrPreExposureExponent(context.world(), lightScene);
            const uint32_t biasedExp = static_cast<uint32_t>(preExposureExp + kSceneDeferredPreExposureExpBias) &
                kSceneDeferredPreExposureExpMask;
            push.deferredSettings |= kSceneDeferredPreExposedHdr |
                (biasedExp << kSceneDeferredPreExposureExpShift);
        }
        visibilityView = visibility.view();
        visibilityDepthView = visibilityDepth.view();
    }
    profile.next("Prepare camera and history");
    push.sampleFrame = static_cast<uint32_t>(context.frameIndex());
    // Opt-in diagnostic captures compare the same transport samples even
    // when asynchronous scene warmup finishes on different editor frames.
    if (context.properties().contains("diagnosticSampleFrame")) {
        push.sampleFrame = uintProperty(context.properties(), "diagnosticSampleFrame", 0u, 0u, UINT32_MAX);
    }
    push.sampleFrame += uintProperty(context.properties(), "diagnosticSampleOffset", 0u, 0u, UINT32_MAX);
    viewConstants.frame[2] = exportGuides ? 1u : 0u;
    if (exportGuides) {
        const std::array<float, 2> jitter = dlssTemporalJitter(context.frameIndex());
        viewConstants.jitter[0] = jitter[0];
        viewConstants.jitter[1] = jitter[1];
    }
    if (visibilityDeferred_) {
        viewConstants.frame[2] = info.temporalJitter;
        viewConstants.jitter[0] = info.jitter[0];
        viewConstants.jitter[1] = info.jitter[1];
    }
    if (const auto* view = context.viewConstants()) {
        viewConstants.current = view->current;
        viewConstants.frame[2] = view->frame[2];
        viewConstants.jitter[0] = view->jitter[0];
        viewConstants.jitter[1] = view->jitter[1];
    }
    if (compiledPlan_.options.diagnosticVisibilityStream) {
        std::memcpy(viewConstants.current.eye, diagnosticInfo.eye, sizeof(viewConstants.current.eye));
        std::memcpy(viewConstants.current.center, diagnosticInfo.center, sizeof(viewConstants.current.center));
        std::memcpy(viewConstants.current.upProjection, diagnosticInfo.upProjection, sizeof(viewConstants.current.upProjection));
        std::memcpy(viewConstants.current.viewport, diagnosticInfo.viewport, sizeof(viewConstants.current.viewport));
        std::memcpy(viewConstants.current.clipOrtho, diagnosticInfo.clipOrtho, sizeof(viewConstants.current.clipOrtho));
        viewConstants.current.eye[3] = viewConstants.current.center[3] = 0.0f;
        viewConstants.frame[2] = diagnosticInfo.temporalJitter;
        viewConstants.jitter[0] = diagnosticInfo.jitter[0];
        viewConstants.jitter[1] = diagnosticInfo.jitter[1];
    }
    if (realtime_ && !visibilityDeferred_) {
        profile.next("Build ray-query light grid");
        auto grid = buildRayQueryLightGrid(context, *lightScene, resolvedLighting, viewConstants, push.width, push.height);
        if (!grid) { return makeError(grid.error()); }
        lightGrid = *grid;
    }
    const ScenePathTraceCameraSnapshot currentCamera = cameraSnapshotFromView(viewConstants.current);
    const bool previousCameraValid =
        hasPreviousCamera_ &&
        previousCameraWidth_ == context.width() &&
        previousCameraHeight_ == context.height();
    applyCameraSnapshot(previousCameraValid ? previousCamera_ : currentCamera, viewConstants.previous);
    viewConstants.frame[1] = previousCameraValid ? 1u : 0u;
    if (const auto* view = context.viewConstants()) {
        viewConstants.previous = view->previous;
        viewConstants.frame[1] = view->frame[1];
    }

    TextureView* historyCurrentView = color.view();
    TextureView* historyPreviousView = color.view();
    Result<> result = prepareHistoryTextures(
        context,
        *color.view(),
        push,
        historyCurrentView,
        historyPreviousView);
    if (!result) {
        return result;
    }
    if (context.detailedDebugSnapshots()) {
        context.debugCheckpoint("PathSampling", {}, {
            {"sampleFrame", push.sampleFrame}, {"samples", push.samples}, {"maxDepth", push.maxDepth},
            {"hasHistory", push.hasHistory}, {"accumulationFrame", push.accumulationFrame},
            {"accumulationEnabled", push.enableAccumulation}, {"previousCameraValid", viewConstants.frame[1]},
            {"jitter", {viewConstants.jitter[0], viewConstants.jitter[1]}}, {"debugView", push.debugView}});
    }
    if (historyCurrentView == nullptr || historyPreviousView == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    profile.next("Prepare material textures and LUTs");
    if (useOpenPBR) {
        result = openPBRLuts_.upload(context.commandBuffer());
        if (!result) {
            return result;
        }
    }
    if (lightGrid && lightGrid->rectLightCount() != 0) {
        result = rectLTCs_.prepare(*device_, kRectLTCTextures, syncLog);
        if (!result) {
            spdlog::error("[ScenePathTracePass] Rect Light LTC: {}", syncLog);
            return result;
        }
        result = rectLTCs_.upload(context.commandBuffer());
        if (!result) { return result; }
    }

    profile.next("Prepare dispatch bindings");
    TextureView* const atmosphereTransmittanceViews[]{environment.transmittanceView};
    TextureView* const atmosphereMultiScatteringViews[]{environment.multiScatteringView};
    TextureView* atmosphereSkyViews[]{environment.skyView};
    TextureView* const atmosphereCloudShadowViews[] = {environment.cloudShadowView};
    const auto* prepared = context.preparedScene();
    const auto streamGeometry = compiledPlan_.options.diagnosticVisibilityStream ? diagnosticStream :
        (prepared && prepared->geometry ? prepared->geometry->deferredGpuResources() : MeshletStreamDeferredGPUResourcesView{});
    RayTracingAccelerationStructure* boundAccelerationStructure = nullptr;
    if (!visibilityDeferred_) {
        boundAccelerationStructure = context.inputAccelerationStructure("accelerationStructure");
        if (!boundAccelerationStructure) {
            boundAccelerationStructure = streamGeometry.accelerationStructure;
        }
        if (!streamGeometry.valid() || !boundAccelerationStructure) {
            return makeError(Error::InvalidArgument);
        }
    }
    std::vector<ComputeDispatchBinding> bindings{
        ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lights), .buffer = lights_.buffer()},
        ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.celestialLights), .buffer = celestial.buffer.get()},
        ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene),
            .accelerationStructure = boundAccelerationStructure,
        },
        ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, output),
            .textureView = color.view(),
        },
        ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials),
            .buffer = sceneResources_.materialBuffer(),
        },
        ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, accumulationCurrent),
            .textureView = historyCurrentView,
        },
        ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, accumulationPrevious),
            .textureView = historyPreviousView,
        },
        ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures),
            .textureViews = materialTextureViews,
            // Streaming publishes a new immutable snapshot after mip changes;
            // completed descriptor tables reuse unchanged image bindings.
            .sampledImages = sceneResources_.materialTextureSnapshot(),
        },
        ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentMap),
            .textureViews = {environmentTextureViews, static_cast<uint32_t>(std::size(environmentTextureViews))},
        },
        ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentPdf),
            .textureViews = {environmentImportancePdfViews, static_cast<uint32_t>(std::size(environmentImportancePdfViews))},
        },
    };
    auto viewBuffer = resolveViewBuffer(context, viewConstants, push.width, push.height);
    if (!viewBuffer) {
        return makeError(viewBuffer.error());
    }
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, view), .buffer = *viewBuffer});
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .buffer = textureFeedback.samplingMetadata});
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandMip), .buffer = textureFeedback.demandMip});
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandHits), .buffer = textureFeedback.demandHits});
    if (!visibilityDeferred_) { appendStreamRayBindings(bindings, streamGeometry, streamGeometry.shadingChangeBuffer); }
    const bool separateViewClouds = visibilityDeferred_ && boolProperty(context.properties(), "independentViewClouds", false);
    CameraAtmosphereView* cameraView = nullptr;
    Buffer* cameraAerial = separateViewClouds ? context.outputBuffer("cameraAerial").buffer() : nullptr;
    uint32_t atmosphereShadowMask = 0;
    Buffer* worldShadowFaces = nullptr;
    if (environment.atmosphereParametersBuffer != nullptr && visibilityDeferred_ &&
        boolProperty(context.properties(), "directionalAtmosphereShadows", false)) {
        const auto world = resolveWorldEnvironment(lightScene, context.world());
        for (uint32_t slot = 0; slot < world.celestial.size(); ++slot) {
            if (world.celestial[slot].enabled && world.celestial[slot].castShadowsOnAtmosphere) {
                atmosphereShadowMask |= 1u << slot;
            }
        }
        if (atmosphereShadowMask) {
            worldShadowFaces = context.inputBuffer("worldShadowFaces").buffer();
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, atmosphereWorldShadowFaces),
                .buffer = worldShadowFaces});
        }
    }
    if (separateViewClouds) { push.deferredSettings |= kSceneDeferredIndependentViewClouds; }
    Texture* cameraAerialVolumeTex = separateViewClouds ? cameraAerialVolume_.get() : nullptr;
    TextureView* cameraAerialVolumeView = separateViewClouds ? cameraAerialVolumeView_.get() : nullptr;
    if (environment.atmosphereParametersBuffer && (atmosphereShadowMask || separateViewClouds)) {
        auto view = acquireCameraAtmosphereView(context.commandBuffer(), !separateViewClouds);
        if (!view) { return makeError(view.error()); }
        cameraView = *view;
        atmosphereSkyViews[0] = cameraView->skyView.get();
        if (!separateViewClouds) {
            cameraAerial = cameraView->aerial.get();
            cameraAerialVolumeTex = cameraView->aerialVolume.get();
            cameraAerialVolumeView = cameraView->aerialVolumeView.get();
        }
    }
    TextureView* effectiveAerialVolumeView = (cameraAerial && cameraAerialVolumeView)
        ? cameraAerialVolumeView : environment.aerialPerspectiveVolumeView;
    if (environment.atmosphereParametersBuffer != nullptr) {
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.atmosphereParameters), .buffer = environment.atmosphereParametersBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.transmittance), .textureViews = {atmosphereTransmittanceViews, 1}});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.multiScattering), .textureViews = {atmosphereMultiScatteringViews, 1}});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.skyView), .textureViews = {atmosphereSkyViews, 1}});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.aerialPerspective),
            .buffer = cameraView ? cameraAerial : environment.aerialPerspectiveBuffer});
        if (effectiveAerialVolumeView != nullptr) {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, cameraAerialVolume),
                .textureView = effectiveAerialVolumeView});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, cameraAerialSampler),
                .sampler = &aerialSampler_});
        }
        if (environment.cloudShadowView != nullptr) {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.cloudShadow), .textureViews = {atmosphereCloudShadowViews, 1}});
        }
    }
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialValues), .buffer = sceneResources_.materialBinding()->valueBuffer()
        ? sceneResources_.materialBinding()->valueBuffer() : sceneResources_.materialBuffer()});
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler), .sampler = &materialSampler_});
    if (compiledPlan_.options.pathDiagnostics()) {
        auto diagnostic = context.outputTexture("pathDiagnostics");
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePathDiagnosticResourceParameters, pathDiagnostics),
            .textureView = diagnostic.view()});
    }
    if (compiledPlan_.groomRayTracing) {
        const auto* groomSub = context.subsystem<GroomSubsystem>();
        const auto simSegments = context.inputBuffer("simulatedSegments");
        Buffer* groomSegBuf = sceneResources_.materialBuffer();
        Buffer* groomMatBuf = sceneResources_.materialBuffer();
        if (groomSub != nullptr && groomSub->snapshot().valid()) {
            const GroomSnapshot& gsnap = groomSub->snapshot();
            if (gsnap.revision != lastGroomRevision_ || simSegments.valid()) {
                lastGroomRevision_ = gsnap.revision;
                resetAccumulation_ = true;
            }
            if (simSegments.valid()) {
                groomSegBuf = simSegments.buffer();
            } else {
                groomSegBuf = gsnap.segmentsBuffer.get();
                if (auto r = context.commandBuffer().retainResource(gsnap.segmentsBuffer); !r) { return r; }
            }
            groomMatBuf = gsnap.materialsBuffer.get();
            if (auto r = context.commandBuffer().retainResource(gsnap.materialsBuffer); !r) { return r; }
        }
        const auto layout = compiledPlan_.resourceLayout();
        bindings.push_back({.binding = layout.groomSegments, .buffer = groomSegBuf});
        bindings.push_back({.binding = layout.groomMaterials, .buffer = groomMatBuf});
    }
    if (visibilityDeferred_) {
        std::erase_if(bindings, [](const auto& binding) {
            return binding.binding == METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene);
        });
    }
    if (realtime_) {
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentIrradianceSH), .buffer = environment.sphericalHarmonicsBuffer,
        });
        if (lightGrid->iesProfiles) {
            if (auto retained = context.commandBuffer().retainResource(lightGrid->iesProfiles); !retained) { return retained; }
        }
        const std::array gridBuffers{lightGrid->parameters, lightGrid->lights, lightGrid->candidates,
            lightGrid->cells, lightGrid->lightIndices};
        for (uint32_t i = 0; i < gridBuffers.size(); ++i) {
            bindings.push_back({.binding = kLightGridMembers[i], .buffer = gridBuffers[i]});
        }
    }
    if (!realtime_) {
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, regirGrid), .buffer = lights_.reGIRBuffer()});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightsPdf), .textureViews = {punctualPdfViews, 1}});
    }
    if (sceneResources_.materialBinding()->strictlyOpaqueShadows() && !compiledPlan_.groomRayTracing) {
        push.deferredSettings |= kScenePathTraceStrictOpaqueShadows;
    }
    MaterialBinningResult materialBins;
    std::array<ScreenSpaceShadowResult, 2> shadows;
    bool virtualShadowsBound = false;
    bool legacyShadowParametersZero = false;
    bool fastPathEligiblePreBinning = false;
    bool splitVoxelMaterialBins = false;
    if (visibilityDeferred_) {
        const auto virtualShadows = context.inputTexture("virtualShadows");
        const auto virtualLights = context.inputBuffer("virtualShadowLights");
        virtualShadowsBound = virtualShadows.valid();
        if (virtualShadows.valid() != virtualLights.valid()) {
            spdlog::error("Deferred VSM requires both virtualShadows and virtualShadowLights");
            return makeError(Error::InvalidArgument);
        }
        if (virtualShadows.valid()) {
            const auto layerCount = virtualShadows.desc().layerCount;
            const auto tableBytes = virtualLights.desc().size;
            const bool faceLayers = layerCount % kVirtualShadowMapLightFaceCapacity == 0 &&
                tableBytes == sizeof(VirtualShadowMapLightsHeader) +
                    uint64_t(layerCount / kVirtualShadowMapLightFaceCapacity) * sizeof(VirtualShadowMapLightEntry);
            const bool compactLayers = tableBytes == sizeof(VirtualShadowMapLightsHeader) +
                uint64_t(layerCount) * sizeof(VirtualShadowMapLightEntry);
            if (virtualShadows.desc().width != context.width() || virtualShadows.desc().height != context.height() ||
                layerCount == 0 || (!faceLayers && !compactLayers)) {
                return makeError(Error::InvalidArgument);
            }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, virtualShadows),
                .textureView = virtualShadows.view()});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, virtualShadowLights),
                .buffer = virtualLights.buffer()});
        }
        {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, previousEnvironmentIrradianceSH), .buffer = environment.prefilteredSpecularBuffer});
            if (environment.prefilteredSpecularView != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentSpecularTexture),
                    .textureViews = {&environment.prefilteredSpecularView, 1}});
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentSpecularSampler),
                    .sampler = environment.prefilteredSpecularSampler});
            }
            constexpr std::array shadowInputs{"shadow", "moonShadow"};
            constexpr std::array parameterInputs{"shadowParameters", "moonShadowParameters"};
            constexpr std::array shadowMembers{METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowVisibility),
                METALLIC_RESOURCE_MEMBER(SceneResourceParameters, moonShadowVisibility)};
            constexpr std::array parameterMembers{METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowParameters),
                METALLIC_RESOURCE_MEMBER(SceneResourceParameters, moonShadowParameters)};
            for (size_t index = 0; index < shadows.size(); ++index) {
                auto& shadow = shadows[index];
                const auto externalShadow = context.inputTexture(shadowInputs[index]);
                const auto externalParameters = context.inputBuffer(parameterInputs[index]);
                if (externalShadow.valid() != externalParameters.valid()) {
                    spdlog::error("Deferred shadows require both {} and {} inputs", shadowInputs[index], parameterInputs[index]);
                    return makeError(Error::InvalidArgument);
                }
                if (externalShadow.valid()) {
                    if (externalShadow.desc().width != context.width() || externalShadow.desc().height != context.height() ||
                        externalParameters.desc().size != sizeof(ScreenSpaceShadowParameters)) {
                        return makeError(Error::InvalidArgument);
                    }
                    shadow = {.texture = externalShadow.texture(), .shadow = externalShadow.view(),
                        .parameters = externalParameters.buffer()};
                } else {
                    // A zero control buffer disables sampling for each absent light.
                    if (!unshadowedParameters_) {
                        std::unique_ptr<Buffer> parameters;
                        result = device_->createBuffer({.size = sizeof(ScreenSpaceShadowParameters),
                            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload})
                            .transform([&](auto value) { parameters = std::move(value); });
                        if (!result) { return result; }
                        void* mapped = parameters->map();
                        if (!mapped) { return makeError(Error::Failure); }
                        std::memset(mapped, 0, sizeof(ScreenSpaceShadowParameters));
                        parameters->flush({0, sizeof(ScreenSpaceShadowParameters)});
                        parameters->unmap();
                        unshadowedParameters_ = std::move(parameters);
                    }
                    shadow = {.shadow = visibilityDepthView, .parameters = unshadowedParameters_.get()};
                }
                bindings.push_back({.binding = shadowMembers[index], .textureView = shadow.shadow});
                bindings.push_back({.binding = parameterMembers[index], .buffer = shadow.parameters});
            }
            legacyShadowParametersZero = shadows[0].parameters == unshadowedParameters_.get();
        }
        const bool writeUpscalerGuides = boolProperty(context.properties(), "exportUpscalerGuides", false) &&
            (context.isOutputConsumed("motionVectors") || context.isOutputConsumed("deviceDepth"));
        if (writeUpscalerGuides) {
            const auto motion = context.outputTexture("motionVectors");
            const auto depth = context.outputTexture("deviceDepth");
            if (!motion.valid() || !depth.valid() || motion.view() == nullptr || depth.view() == nullptr ||
                motion.texture()->desc().format != Format::RG16Sfloat || depth.texture()->desc().format != Format::R32Sfloat) {
                return makeError(Error::InvalidArgument);
            }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, upscalerMotion), .textureView = motion.view()});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, upscalerDepth), .textureView = depth.view()});
            push.deferredSettings |= kScenePathTraceExportUpscalerGuides;
        }
        const bool writeAlphaBlendMask = boolProperty(context.properties(), "exportAlphaBlendMask", false) &&
            context.isOutputConsumed("alphaBlendMask");
        if (writeAlphaBlendMask) {
            const auto alphaMask = context.outputTexture("alphaBlendMask");
            if (!alphaMask.valid() || alphaMask.view() == nullptr ||
                alphaMask.texture()->desc().format != Format::R8Unorm) {
                return makeError(Error::InvalidArgument);
            }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, upscalerAlphaBlendMask),
                .textureView = alphaMask.view()});
        }
        if (compiledExportToonSurfaceMask_) {
            const auto toonMask = context.outputTexture("toonSurfaceMask");
            if (!toonMask.valid() || toonMask.view() == nullptr ||
                toonMask.texture()->desc().format != Format::R8Uint) {
                return makeError(Error::InvalidArgument);
            }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, toonSurfaceMask),
                .textureView = toonMask.view()});
        }
        if (compiledExportLumenReceivers_) {
            for (const auto& receiver : lumenReceiverOutputs(properties())) {
                bindings.push_back({.binding = receiver.member, .textureView = context.outputTexture(receiver.name).view()});
            }
        }
        if (compiledExportSubsurfaceBuffers_) {
            const auto sssDiff = context.outputTexture("subsurfaceDiffuse");
            const auto sssNorm = context.outputTexture("subsurfaceNormalDepth");
            if (!sssDiff.valid() || !sssNorm.valid() || sssDiff.view() == nullptr || sssNorm.view() == nullptr) {
                return makeError(Error::InvalidArgument);
            }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, emissive), .textureView = sssDiff.view()});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, normalPrevious), .textureView = sssNorm.view()});
        }
        if (compiledShadeOitAlphaBlend_) {
            const auto oitHead = context.inputBuffer("oitHead");
            const auto oitNodes = context.inputBuffer("oitNodes");
            const auto transparentLayer = context.outputTexture("transparentLayer");
            const auto transparentDepth = context.outputTexture("transparentDepth");
            if (!transparentLayer.valid() || !transparentDepth.valid() ||
                transparentLayer.view() == nullptr || transparentDepth.view() == nullptr) {
                return makeError(Error::InvalidArgument);
            }
            if (oitHead.valid() && oitNodes.valid()) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, oitHead), .buffer = oitHead.buffer()});
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, oitNodes), .buffer = oitNodes.buffer()});
            }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, oitTransparentLayer), .textureView = transparentLayer.view()});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, oitTransparentDepth), .textureView = transparentDepth.view()});
        }
        if (compiledShadeToonOverlay_) {
            const auto overlayVis = context.inputTexture("toonOverlayVisibility");
            const auto overlayDepth = context.inputTexture("toonOverlayDepth");
            const auto overlayLayer = context.outputTexture("toonOverlayLayer");
            if (!overlayLayer.valid() || overlayLayer.view() == nullptr) {
                return makeError(Error::InvalidArgument);
            }
            if (overlayVis.valid() && overlayVis.view() != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, toonOverlayVisibility), .textureView = overlayVis.view()});
            }
            if (overlayDepth.valid() && overlayDepth.view() != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, toonOverlayDepth), .textureView = overlayDepth.view()});
            }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, toonOverlayLayer), .textureView = overlayLayer.view()});
        }
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, visibility), .textureViews = {&visibilityView, 1}});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, visibilityDepth), .textureViews = {&visibilityDepthView, 1}});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rasterDomain), .textureViews = {&domainView, 1}});
        const GPUSceneBufferView* views[] = {&deferredViews->instances, &deferredViews->materials};
        for (uint32_t i = 0; i < std::size(views); ++i) {
            const auto& view = *views[i];
            bindings.push_back({
                .binding = kRasterGeometryMembers[i],
                .buffer = view.buffer,
                .range = {.offset = view.offset, .size = view.size},
            });
        }
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamPageCount), .buffer = deferredStream->paramsBuffer});
        {
            CPUProfileScope decalProfile(profiler, "Prepare decal tiles");
            result = prepareDecals(*lightScene, viewConstants, push.width, push.height, boolProperty(context.properties(), "decalFullScan", false), profiler);
            if (!result) { return result; }
        }
        if (decalBuffers_[0]) {
            push.deferredSettings |= kScenePathTraceHasDecals;
            for (size_t i = 0; i < kDecalBuffers.size(); ++i) {
                if (decalBuffers_[i]) {
                    bindings.push_back({.binding = kDecalBuffers[i], .buffer = decalBuffers_[i].get()});
                }
            }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, decals.sampler),
                .sampler = &decalSampler_});
        }
        const std::array streamBuffers{
            deferredStream->visibleClusterBuffer,
            deferredStream->activeGroupBuffer,
            deferredStream->pageBuffer,
            deferredStream->pageTableBuffer, deferredFrameInfo};
        for (uint32_t i = 0; i < streamBuffers.size(); ++i) {
            bindings.push_back({.binding = kStreamGeometryMembers[i], .buffer = streamBuffers[i]});
        }
        if (deferredStream->skinning.valid()) {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamSkinInstances),
                .buffer = deferredStream->skinning.instances});
            if (deferredStream->skinning.bones != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamSkinBones),
                    .buffer = deferredStream->skinning.bones});
            }
            if (deferredStream->skinning.weights != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamSkinWeights),
                    .buffer = deferredStream->skinning.weights});
            }
            if (deferredStream->skinning.pageTable != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamSkinPageTable),
                    .buffer = deferredStream->skinning.pageTable});
            }
        }
        if (deferredStream->assemblyTransformsBuffer != nullptr) {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamAssemblyTransforms),
                .buffer = deferredStream->assemblyTransformsBuffer});
        }
        if (deferredStream->voxelVisibleBricksBuffer != nullptr && deferredStream->voxel.hasDefinitions()) {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelVisibleBricks),
                .buffer = deferredStream->voxelVisibleBricksBuffer});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelClusters),
                .buffer = deferredStream->voxel.clusters});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelBricks),
                .buffer = deferredStream->voxel.bricks});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelAttributes),
                .buffer = deferredStream->voxel.attributes});
            if (deferredStream->voxel.instances != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelInstances),
                    .buffer = deferredStream->voxel.instances});
            }
            if (deferredStream->voxelDynamicInstancesBuffer != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelDynamicInstances),
                    .buffer = deferredStream->voxelDynamicInstancesBuffer});
            }
        }
        if (deferredStream->recomputeClusterOffsetsBuffer != nullptr &&
            deferredStream->recomputeNormalsBuffer != nullptr) {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamRecomputeClusterOffsets),
                .buffer = deferredStream->recomputeClusterOffsetsBuffer});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamRecomputeNormals),
                .buffer = deferredStream->recomputeNormalsBuffer});
        }
        bool hasActiveCharacterRig = false;
        if (const auto* rigSub = context.subsystem<CharacterRigSubsystem>();
            rigSub != nullptr && rigSub->hasActiveRigForScene(lightScene)) {
            hasActiveCharacterRig = true;
            if (Buffer* prevPos = rigSub->prevStreamPositionsBuffer(lightScene); prevPos != nullptr) {
                if (Buffer* prevPageTbl = rigSub->prevStreamPageTableBuffer(lightScene); prevPageTbl != nullptr) {
                    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamPrevPositions), .buffer = prevPos});
                    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamPrevPageTable), .buffer = prevPageTbl});
                }
            }
            if (Buffer* wrinkleBuf = rigSub->dynamicWrinklesBuffer(lightScene); wrinkleBuf != nullptr) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, characterWrinkles), .buffer = wrinkleBuf});
            }
        }
        const bool hasFastPathPrograms = terrainFastPathProgram_.valid() ||
            std::any_of(fastPathClassifiedPrograms_.begin(), fastPathClassifiedPrograms_.end(),
                [](const ComputeKernel& program) { return program.valid(); });
        const bool lightGridFastPathCompatible = lightGrid != nullptr &&
            (virtualShadowsBound
                ? (lightGrid->params.counts[0] == 0u && lightGrid->params.counts[2] == 0u &&
                    lightGrid->rectLightCount() == 0u && lightGrid->params.counts[1] <= 4u)
                : (lightGrid->params.counts[3] <= 4u && lightGrid->rectLightCount() == 0u &&
                    lightGrid->iesProfiles == nullptr));
        bool fastPathAtmosphereCovers = false;
        if (hasFastPathPrograms && materialBinningEnabled(context.properties()) && !hasValuePrograms() &&
            !compiledPlan_.options.pathDiagnostics() &&
            push.debugView == kScenePathTraceDebugViewFinal && push.debugFlags == 0u &&
            decalBuffers_[0] == nullptr &&
            !writeAlphaBlendMask &&
            !compiledExportToonSurfaceMask_ &&
            !compiledExportSubsurfaceBuffers_ &&
            (info.reserved & 1u) == 0u &&
            !deferredStream->skinning.valid() &&
            !hasActiveCharacterRig &&
            lightGridFastPathCompatible &&
            (!virtualShadowsBound || legacyShadowParametersZero) &&
            viewConstants.current.upProjection[3] <= 0.5f &&
            environment.atmosphereParametersBuffer != nullptr &&
            environment.source == environment::EnvironmentSource::PhysicalAtmosphere &&
            effectiveAerialVolumeView != nullptr) {
            const auto worldEnv = resolveWorldEnvironment(lightScene, context.world());
            const std::array<double, 3> observer{viewConstants.current.eye[0], viewConstants.current.eye[1], viewConstants.current.eye[2]};
            const GPUAtmosphereParameters atmos = buildGPUAtmosphereParameters(worldEnv, observer);
            fastPathAtmosphereCovers = deferredAtmosphereFastPathCoversScene(atmos, sceneResources_.bounds(),
                environment.cloudShadowView != nullptr);
            fastPathEligiblePreBinning = fastPathAtmosphereCovers;
        }
        if (materialBinningEnabled(context.properties()) && !fastPathEligiblePreBinning && !loggedDeferredFastPathDiagnostic_) {
            loggedDeferredFastPathDiagnostic_ = true;
            spdlog::info("[ScenePathTracePass] Deferred fast-path inactive: progs={} custom={} debug={}/{} decals={} domain={} skin={} rig={} lights={}/{}/ies={} vsm={}/zero={} ortho={} atmos={} aerialVol={} covers={}",
                hasFastPathPrograms, hasValuePrograms(), push.debugView, push.debugFlags,
                decalBuffers_[0] != nullptr, (info.reserved & 1u) != 0u,
                deferredStream->skinning.valid(), hasActiveCharacterRig,
                lightGrid ? lightGrid->params.counts[3] : 999u, lightGrid ? lightGrid->rectLightCount() : 999u,
                lightGrid && lightGrid->iesProfiles != nullptr,
                virtualShadowsBound, legacyShadowParametersZero,
                viewConstants.current.upProjection[3] > 0.5f,
                environment.source == environment::EnvironmentSource::PhysicalAtmosphere,
                effectiveAerialVolumeView != nullptr, fastPathAtmosphereCovers);
        }
        const auto materialGen = sceneResources_.materialGeneration();
        const auto preBinningBinding = sceneResources_.materialBinding();
        const auto materialValues = preBinningBinding
            ? preBinningBinding->values()
            : std::shared_ptr<const MaterialValueProgramSet>{};
        const bool sparseProgramsPreBinning = boolProperty(context.properties(), "programBinning", true);
        const bool preBinningHasTerrainLayers = materialGen != nullptr &&
            anyMaterialsHaveTerrainLayers(materialGen->parameters());
        const bool preBinningTerrainIsolated = !preBinningHasTerrainLayers ||
            (sparseProgramsPreBinning && terrainFastPathProgram_.valid() &&
                allTerrainLayerMaterialsUseTerrainOnlyBin(*materialGen, materialValues.get()));
        const bool preBinningTerrainOnlyScene = terrainFastPathProgram_.valid() &&
            materialGen != nullptr && allMaterialsTerrainOnly(materialGen->parameters());
        const bool fastPathTerrainLayersCompatible = !compiledFastPathNoTerrainLayers_ ||
            preBinningTerrainIsolated || preBinningTerrainOnlyScene;
        if (materialBinningEnabled(context.properties())) {
            CPUProfileScope binningProfile(profiler, "Record material binning");
            auto classificationProfile = context.profileScope("Material classification");
            std::string binningLog;
            const bool sparsePrograms = sparseProgramsPreBinning;
            if (sparsePrograms) { updateMaterialProgramBins(); }
            const std::string binningModeName = stringProperty(context.properties(), "materialBinningMode", "auto");
            const MaterialBinningMode binningMode = binningModeName == "pixel"
                ? MaterialBinningMode::ScalarizedPixel
                : (binningModeName == "tile" ? MaterialBinningMode::Tile : MaterialBinningMode::Auto);
            // Keep Auto and Tile modes on non-split 8x4 wave-tile binning (lowest classification cost,
            // 2D L1 cache locality, and minimal PSO/dispatch count for Forest's 2 foreground classes).
            // Explicit ScalarizedPixel mode ("pixel") opts into 2-way voxel/triangle pixel compaction (Mode 7/8 + Mode 4).
            splitVoxelMaterialBins = false;
            const bool splitVoxelTile3Way = false;
            const bool hasVoxelProxies = deferredStream->voxelVisibleBricksBuffer != nullptr &&
                deferredStream->voxel.hasDefinitions();
            const bool terrainOnlyScene = preBinningTerrainOnlyScene;
            const uint32_t baseBinCount = sparsePrograms ? uint32_t(materialProgramBins_.size()) : 0u;
            const uint32_t baseFgCount = baseBinCount > 1u ? (baseBinCount - 1u) : 0u;
            uint32_t programBinCapacity = sparsePrograms && dynamicMaterialParameters_
                ? static_cast<uint32_t>(std::max<size_t>(baseBinCount, std::min<size_t>(materialInstanceProgramBins_.size() + 1,
                    kMaterialClassCount + 1u + sceneResources_.materialBinding()->values()->programCount())))
                : 0u;
            if (hasVoxelProxies && sparsePrograms && fastPathEligiblePreBinning &&
                fastPathTerrainLayersCompatible && !terrainOnlyScene && !preBinningHasTerrainLayers &&
                !compiledTerrainVirtualTexture_ &&
                binningMode == MaterialBinningMode::ScalarizedPixel &&
                push.width <= 65535u && push.height <= 65535u && baseFgCount >= 1u) {
                uint32_t splitClassMask = 0u;
                for (size_t i = 1; i < materialProgramBins_.size(); ++i) {
                    for (uint32_t cls = 1u; cls < classifiedPrograms_.size(); ++cls) {
                        if (materialProgramBins_[i].program == &classifiedPrograms_[cls] &&
                            fastPathClassifiedPrograms_[cls - 1u].valid()) {
                            splitClassMask |= (1u << cls);
                            break;
                        }
                    }
                }
                if (splitClassMask != 0u) {
                    std::string splitLog;
                    if (auto splitReady = ensureSplitVoxelFastPathPrograms(splitClassMask, splitLog); !splitReady) {
                        spdlog::error("Split voxel fast-path shader compilation failed: {}", splitLog);
                        return splitReady;
                    }
                    splitVoxelMaterialBins = true;
                }
            }
            const uint32_t requestedBinCount = sparsePrograms
                ? (splitVoxelMaterialBins
                    ? (splitVoxelTile3Way ? (1u + 3u * baseFgCount) : (1u + 2u * baseFgCount))
                    : baseBinCount)
                : 0u;
            if (splitVoxelMaterialBins && programBinCapacity != 0u) {
                programBinCapacity = std::max(programBinCapacity, requestedBinCount);
            }
            // The frame/view/scene checks above bind the matching VBuffer and
            // GPUScene publication, whose producer guarantees valid hit records.
            result = materialBinning_.record(*device_, context.commandBuffer(), {
                .visibility = visibilityView,
                .streamRecords = deferredStream->visibleClusterBuffer,
                .streamGroups = deferredStream->activeGroupBuffer,
                .voxelVisibleBricks = deferredStream->voxelVisibleBricksBuffer,
                .instances = deferredViews->instances.buffer, .materials = deferredViews->materials.buffer,
                .shadingMaterials = sceneResources_.materialBuffer(),
                .shadingMaterialCount = static_cast<uint32_t>(sceneResources_.materialGeneration()->parameters().size()),
                .width = push.width, .height = push.height,
                .materialProgramBins = sparsePrograms ? std::span<const uint32_t>(materialInstanceProgramBins_) : std::span<const uint32_t>{},
                .programBinCount = requestedBinCount,
                .programBinCapacity = programBinCapacity,
                .trustVisibilityHits = true,
                .splitVoxelBins = splitVoxelMaterialBins,
                .mode = binningMode},
                binningLog).transform([&](auto value) { materialBins = std::move(value); });
            if (!result) { spdlog::error("Material binning: {}", binningLog); return result; }
            if (materialBins.pixelMode) {
                push.deferredSettings |= kSceneDeferredPixelBinning;
            }
            bindings.push_back({.binding = METALLIC_DATA_MEMBER(SceneResourceParameters, materialBins), .buffer = materialBins.bins});
            bindings.push_back({.binding = METALLIC_DATA_MEMBER(SceneResourceParameters, materialTiles), .buffer = materialBins.tiles});
        }
    }
    if (useOpenPBR || realtime_) {
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, openPBRLutSampler), .sampler = &openPBRLutSampler_});
    }
    if (lightGrid && lightGrid->rectLightCount() != 0) {
        const auto& ltcViews = rectLTCs_.lut2DViews();
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, rectLights.lights),
            .buffer = lightGrid->rectLights});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, rectLights.matrixLUT),
            .textureView = ltcViews[0]});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, rectLights.amplitudeLUT),
            .textureView = ltcViews[1]});
    }
    if (useOpenPBR) {
        const auto& lut2DViews = openPBRLuts_.lut2DViews();
        const auto& lut3DViews = openPBRLuts_.lut3DViews();
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, openPBRLut2D),
            .textureViews = lut2DViews,
        });
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, openPBRLut3D),
            .textureViews = lut3DViews,
        });
    }
    if (exportGuides) {
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideAlbedo),
            .textureView = albedo.view(),
        });
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideSpecularAlbedo),
            .textureView = specularAlbedo.view(),
        });
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideNormalRoughness),
            .textureView = normalRoughness.view(),
        });
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideMotion),
            .textureView = motionVectors.view(),
        });
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideLinearDepth),
            .textureView = linearDepth.view(),
        });
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideSpecularHitDistance),
            .textureView = specularHitDistance.view(),
        });
        bindings.push_back(ComputeDispatchBinding{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideDepth),
            .textureView = depth.view(),
        });
    }

    profile.next("Prepare radiance cache parameters");
    if (cacheMode != kScenePathTraceCacheModeOff) {
        result = ensureCacheParamsBuffer(*device_);
        if (!result) {
            return result;
        }
    }

    profile.next("Record shading dispatch");
    if (compiledPlan_.options.mode == PathTracePlan::Mode::PathTrace) {
        result = executePathTraceFrame(context, push, viewConstants, bindings, *renderProgram, profiler);
        if (!result) { return result; }
    } else {
        auto resources = stageResources(context, push);
        constexpr std::array decalNames{"decalRecords", "decalTileRanges", "decalTileIndices", "decalMaterials", "decalReceiverMasks"};
        for (size_t i = 0; i < decalBuffers_.size(); ++i) {
            if (decalBuffers_[i]) {
                result = importBuffer(resources, decalNames[i], decalBuffers_[i].get());
                if (!result) { return result; }
                resources.uses.push_back({decalNames[i], RenderGraphResourceAccess::BufferShaderRead});
            }
        }
        MaterialDGCMode dgcMode = MaterialDGCMode::Auto;
        if (context.properties().is_object()) {
            if (const auto iter = context.properties().find("deviceGeneratedCommands"); iter != context.properties().end()) {
                if (iter->is_boolean()) {
                    dgcMode = iter->get<bool>() ? MaterialDGCMode::On : MaterialDGCMode::Off;
                } else if (iter->is_string()) {
                    const std::string modeStr = iter->get<std::string>();
                    if (modeStr == "on") { dgcMode = MaterialDGCMode::On; }
                    else if (modeStr == "off") { dgcMode = MaterialDGCMode::Off; }
                }
            }
        }
        const bool useDeferredDgc = materialBins.arguments != nullptr &&
            shouldUseMaterialBinningDGC(
                materialBins.binCapacity,
                dgcMode,
                MaterialBinning::supportsDeviceGeneratedCommands(*device_));
        if (materialBins.arguments != nullptr) {
            const std::array buffers{materialBins.bins, materialBins.tiles, materialBins.arguments};
            const std::array names{"materialBins", "materialTiles", "materialArguments"};
            for (size_t i = 0; i < buffers.size(); ++i) {
                result = importBuffer(resources, names[i], buffers[i]);
                if (!result) { return result; }
                resources.uses.push_back({names[i], (i == 2 && !useDeferredDgc)
                    ? RenderGraphResourceAccess::BufferIndirectRead
                    : RenderGraphResourceAccess::BufferShaderRead});
            }
        }
        using Access = RenderGraphResourceAccess;
        const std::string_view aerialName = separateViewClouds ? "output.cameraAerial" : "localCameraAerial";
        constexpr std::array skyDispatchUses{
            RenderGraphStageUse{"materialBins", Access::BufferShaderRead},
            RenderGraphStageUse{"cameraSkyDispatch", Access::BufferStorageWrite},
        };
        std::array<RenderGraphStageUse, 3> skyUses{{{"cameraSky", Access::TextureStorageWrite}}};
        size_t skyUseCount = 1;
        const RenderGraphStageUse aerialCacheUses[]{{"worldShadowFaces", Access::BufferStorageRead},
            {"output.cameraAerialCache", Access::BufferStorageReadWrite}};
        std::array<RenderGraphStageUse, 4> aerialUses{{{aerialName, Access::BufferStorageWrite}}};
        size_t aerialUseCount = 1;
        std::array<RenderGraphStage, 14> stages{};
        size_t stageCount = 0;
        std::vector<ComputeDispatchBinding> bakeBindings;
        const bool compressTerrain = compiledTerrainVirtualTextureCompression_;
        constexpr std::array blockNames{"terrainVTColorBlocks", "terrainVTNormalRoughnessBlocks"};
        std::array<std::unique_ptr<Buffer>, 2> terrainBlockBuffers;
        std::array<BufferSlice, 2> terrainBlockSlices;
        const std::array terrainBakeUses{
            RenderGraphStageUse{"terrainVTHeightfield", Access::BufferShaderRead},
            RenderGraphStageUse{"terrainVTTable", Access::BufferShaderRead},
            RenderGraphStageUse{compressTerrain ? blockNames[0] : "terrainVTColor",
                compressTerrain ? Access::BufferStorageWrite : Access::TextureStorageWrite},
            RenderGraphStageUse{compressTerrain ? blockNames[1] : "terrainVTNormalRoughness",
                compressTerrain ? Access::BufferStorageWrite : Access::TextureStorageWrite},
        };
        const std::array terrainUploadUses{
            RenderGraphStageUse{blockNames[0], Access::BufferTransferRead},
            RenderGraphStageUse{blockNames[1], Access::BufferTransferRead},
            RenderGraphStageUse{"terrainVTColor", Access::TextureTransferWrite},
            RenderGraphStageUse{"terrainVTNormalRoughness", Access::TextureTransferWrite},
        };
        constexpr std::array terrainFeedbackResetUses{
            RenderGraphStageUse{"terrainVTFeedbackZero", Access::BufferTransferRead},
            RenderGraphStageUse{"terrainVTFeedback", Access::BufferTransferWrite},
        };
        using TerrainCache = TerrainVirtualTextureCache;
        std::shared_ptr<TerrainCache> terrainVT;
        std::shared_ptr<Buffer> terrainTable;
        std::optional<TerrainVirtualTextureUpdate> terrainUpdate;
        TerrainVirtualTextureSubsystem* terrainSubsystem = nullptr;
        TerrainCache::FeedbackSlot* terrainFeedbackSlot = nullptr;
        GPUCompletionPoint terrainCompletion;
        BufferSlice terrainFeedbackZero, terrainFeedbackGPU;
        if (compiledTerrainVirtualTexture_ && sceneResources_.textureUploadsReady()) {
            auto acquired = acquireTerrainVirtualTexture(*lightScene, push);
            if (!acquired) { return makeError(acquired.error()); }
            terrainVT = *acquired;
        }
        if (terrainVT) {
            terrainSubsystem = context.subsystem<TerrainVirtualTextureSubsystem>();
            assert(terrainSubsystem != nullptr);
            terrainSubsystem->trackCache(terrainVT);
            if (const auto* frame = RenderFrameContext::from(context.commandBuffer())) {
                terrainCompletion = frame->completion();
            }
            const uint32_t pageBudget = uintProperty(context.properties(), "terrainVTPageBudget",
                TerrainCache::kPageBudget, 0, TerrainCache::kPageBudget);
            auto update = terrainVT->takePageUpdate(pageBudget);
            if (!update) { return makeError(update.error()); }
            terrainUpdate = std::move(*update);
            const bool bake = terrainUpdate && terrainUpdate->writeCount != 0;
            terrainTable = terrainVT->table;
            if (terrainUpdate) {
                auto table = makeTerrainVirtualTextureTable(*device_, *terrainVT, *terrainUpdate);
                if (!table) { return makeError(table.error()); }
                terrainTable = std::move(*table);
            }
            if (bake) {
                result = importBuffer(resources, "terrainVTHeightfield", terrainVT->heightfield.get());
                if (!result) { return result; }
            }
            result = importBuffer(resources, "terrainVTTable", terrainTable.get());
            if (!result) { return result; }
            const auto initial = terrainVT->initialized ? ResourceState::ShaderRead : ResourceState::Undefined;
            resources.textures.push_back({"terrainVTColor", terrainVT->color.get(), terrainVT->colorView.get(),
                initial, ResourceState::ShaderRead});
            resources.textures.push_back({"terrainVTNormalRoughness", terrainVT->normalRoughness.get(),
                terrainVT->normalRoughnessView.get(), initial, ResourceState::ShaderRead});
            resources.uses.push_back({"terrainVTTable", Access::BufferShaderRead});
            resources.uses.push_back({"terrainVTColor", Access::TextureSampleRead});
            resources.uses.push_back({"terrainVTNormalRoughness", Access::TextureSampleRead});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTTable),
                .buffer = terrainTable.get()});
            if (pageBudget != 0 && terrainCompletion.valid()) {
                const auto slot = std::ranges::find_if(terrainVT->feedbackSlots,
                    [](const auto& candidate) { return !candidate.submission; });
                if (slot != terrainVT->feedbackSlots.end()) {
                    terrainFeedbackSlot = &*slot;
                    auto zero = terrainVT->zeroFeedback->slice();
                    auto feedback = terrainVT->feedback->slice();
                    if (!zero) { return makeError(zero.error()); }
                    if (!feedback) { return makeError(feedback.error()); }
                    terrainFeedbackZero = *zero;
                    terrainFeedbackGPU = *feedback;
                    resources.buffers.push_back({"terrainVTFeedbackZero", *zero, Access::BufferTransferRead});
                    resources.buffers.push_back({"terrainVTFeedback", *feedback, Access::BufferStorageWrite});
                    resources.uses.push_back({"terrainVTFeedback", Access::BufferStorageReadWrite});
                    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedback),
                        .buffer = terrainVT->feedback.get()});
                    stages[stageCount++] = {"Terrain VT feedback reset", terrainFeedbackResetUses, [&](CommandBuffer& commands) {
                        return commands.copyBuffer(terrainFeedbackZero, terrainFeedbackGPU);
                    }, RenderGraphPassKind::Unsafe};
                }
            }
            if (bake) {
                bakeBindings = {
                    {.binding = METALLIC_DATA_MEMBER(SceneRealtimeResourceParameters, terrainVTHeightfield),
                        .buffer = terrainVT->heightfield.get()},
                };
                if (compressTerrain) {
                    constexpr std::array formats{Format::BC1sRGB, Format::BC3Unorm};
                    constexpr std::array blockMembers{
                        METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTColorBlocks),
                        METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTNormalRoughnessBlocks),
                    };
                    for (size_t layer = 0; layer < formats.size(); ++layer) {
                        auto buffer = device_->createBuffer({
                            .size = bcMipBytes(formats[layer], TerrainCache::kSlotSize, TerrainCache::kSlotSize) * terrainUpdate->writeCount,
                            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                        });
                        if (!buffer) { return makeError(buffer.error()); }
                        auto slice = (*buffer)->slice();
                        if (!slice) { return makeError(slice.error()); }
                        terrainBlockSlices[layer] = *slice;
                        resources.buffers.push_back({blockNames[layer], *slice, Access::BufferStorageWrite});
                        bakeBindings.push_back({.binding = blockMembers[layer], .buffer = buffer->get()});
                        terrainBlockBuffers[layer] = std::move(*buffer);
                    }
                } else {
                    bakeBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTColorWrite),
                        .textureView = terrainVT->colorView.get()});
                    bakeBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTNormalRoughnessWrite),
                        .textureView = terrainVT->normalRoughnessView.get()});
                }
                for (const auto member : {METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler),
                        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures),
                        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials),
                        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata),
                        METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTTable)}) {
                    const auto entry = std::ranges::find(bindings, member, &ComputeDispatchBinding::binding);
                    assert(entry != bindings.end());
                    bakeBindings.push_back(*entry);
                }
                stages[stageCount++] = {"Terrain VT page update", terrainBakeUses, [&](CommandBuffer& commands) {
                    auto bakePush = push;
                    bakePush.textureFeedbackEnabled = 0;
                    return dispatchResources(terrainVTBakeKernel_, terrainVTBakeEncoder_, {
                        .commandBuffer = &commands, .bindings = bakeBindings,
                        .pushData = &bakePush, .pushDataSize = sizeof(bakePush),
                        .groupCountX = TerrainVirtualTextureCache::kSlotSize / 8,
                        .groupCountY = TerrainVirtualTextureCache::kSlotSize / 8,
                        .groupCountZ = terrainUpdate->writeCount, .profiler = profiler,
                    });
                }};
                if (compressTerrain) {
                    stages[stageCount++] = {"Upload terrain VT blocks", terrainUploadUses, [&](CommandBuffer& commands) -> Result<> {
                        const std::array textures{terrainVT->color.get(), terrainVT->normalRoughness.get()};
                        for (size_t layer = 0; layer < textures.size(); ++layer) {
                            const uint64_t pageBytes = bcMipBytes(textures[layer]->desc().format,
                                TerrainCache::kSlotSize, TerrainCache::kSlotSize);
                            for (uint32_t i = 0; i < terrainUpdate->writeCount; ++i) {
                                const uint32_t slot = terrainUpdate->writes[i].physicalSlot;
                                auto blocks = terrainBlockSlices[layer].subslice({i * pageBytes, pageBytes});
                                if (!blocks) { return makeError(blocks.error()); }
                                auto copied = commands.copyBufferToTexture({.texture = textures[layer], .buffer = *blocks,
                                    .textureOffsetX = int32_t((slot % TerrainCache::kAtlasColumns) * TerrainCache::kSlotSize),
                                    .textureOffsetY = int32_t((slot / TerrainCache::kAtlasColumns) * TerrainCache::kSlotSize),
                                    .width = TerrainCache::kSlotSize, .height = TerrainCache::kSlotSize});
                                if (!copied) { return copied; }
                            }
                        }
                        return {};
                    }, RenderGraphPassKind::Unsafe};
                }
            }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTColor),
                .textureView = terrainVT->colorView.get()});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTNormalRoughness),
                .textureView = terrainVT->normalRoughnessView.get()});
        }
        BufferSlice skyDispatch;
        BufferSlice aerialDispatch;
        uint64_t aerialCacheAllocation = 0;
        bool initializeAerialCache = false;
        if (cameraView) {
            if (!separateViewClouds) {
                result = importBuffer(resources, aerialName, cameraAerial);
                if (!result) { return result; }
            }
            resources.textures.push_back({"cameraSky", cameraView->sky.get(), cameraView->skyView.get()});
            resources.uses.push_back({"cameraSky", Access::TextureSampleRead});
            resources.uses.push_back({aerialName, Access::BufferShaderRead});
            if (worldShadowFaces) {
                resources.uses.push_back({"worldShadowFaces", Access::BufferStorageRead});
                skyUses[skyUseCount++] = {"worldShadowFaces", Access::BufferStorageRead};
            }
            // In binned deferred shading, bin 0 is the sole consumer of cameraSky.
            // Gate the shadowed sky-view dispatch on bin 0 having visible tiles.
            if (materialBins.arguments != nullptr && materialBins.bins != nullptr) {
                result = importBuffer(resources, "cameraSkyDispatch", cameraView->skyDispatch.get());
                if (!result) { return result; }
                const auto slice = cameraView->skyDispatch->slice({0, 3 * sizeof(uint32_t)});
                if (!slice) { return makeError(slice.error()); }
                skyDispatch = *slice;
                stages[stageCount++] = {"Camera sky dispatch", skyDispatchUses, [&](CommandBuffer& commands) {
                    return dispatchSkyViewGate(commands, materialBins.bins, cameraView->skyDispatch.get());
                }};
                skyUses[skyUseCount++] = {"cameraSkyDispatch", Access::BufferIndirectRead};
            }
            stages[stageCount++] = {"Camera sky view", std::span(skyUses).first(skyUseCount), [&](CommandBuffer& commands) {
                return dispatchCameraAtmosphere(commands, environment, cameraView->skyView.get(), nullptr,
                    worldShadowFaces, atmosphereShadowMask, separateViewClouds, skyDispatch);
            }};
        }
        bool markAerialVolumeInitialized = false;
        if (cameraAerial) {
            if (cameraAerialVolumeTex && cameraAerialVolumeView) {
                const bool persistentVolume = separateViewClouds && cameraAerialVolumeInitialized_ != nullptr;
                const bool volumeReady = persistentVolume && *cameraAerialVolumeInitialized_;
                const auto initialVolState = volumeReady ? ResourceState::ShaderRead : ResourceState::Undefined;
                resources.textures.push_back({"cameraAerialVolume", cameraAerialVolumeTex, cameraAerialVolumeView,
                    initialVolState, ResourceState::ShaderRead});
                resources.uses.push_back({"cameraAerialVolume", Access::TextureSampleRead});
                aerialUses[aerialUseCount++] = {"cameraAerialVolume", Access::TextureStorageWrite};
                if (persistentVolume && !volumeReady) { markAerialVolumeInitialized = true; }
            }
            if (worldShadowFaces) { aerialUses[aerialUseCount++] = {"worldShadowFaces", Access::BufferStorageRead}; }
            if (aerialCacheInitializedAllocation_) {
                auto* cache = context.outputBuffer("cameraAerialCache").buffer();
                const auto slice = cache->slice({0, 3 * sizeof(uint32_t)});
                if (!slice) { return makeError(slice.error()); }
                aerialDispatch = *slice;
                aerialCacheAllocation = cache->memoryInfo().allocationId;
                initializeAerialCache = (*aerialCacheInitializedAllocation_ != aerialCacheAllocation) || markAerialVolumeInitialized;
                const uint64_t environmentAllocation = environment.atmosphereParametersBuffer
                    ? environmentResources->version.allocationGeneration : 0;
                stages[stageCount++] = {"Camera aerial cache",
                    std::span(aerialCacheUses).subspan(worldShadowFaces ? 0u : 1u),
                    [&, cache, environmentAllocation](CommandBuffer& commands) {
                        return dispatchAerialCache(commands, cache, worldShadowFaces, atmosphereShadowMask,
                            environmentAllocation, cameraAerial->memoryInfo().allocationId, !initializeAerialCache);
                    }};
                aerialUses[aerialUseCount++] = {"output.cameraAerialCache", Access::BufferIndirectRead};
            }
            stages[stageCount++] = {"Camera aerial perspective", std::span(aerialUses).first(aerialUseCount), [&](CommandBuffer& commands) {
                return dispatchCameraAtmosphere(commands, environment, nullptr, cameraAerial,
                    worldShadowFaces, atmosphereShadowMask, separateViewClouds, aerialDispatch, cameraAerialVolumeView);
            }};
        }
        bool useFastPath = false;
        bool useTerrainOnlyFastPath = false;
        bool useTerrainBinFastPath = false;
        const auto postBinningMaterialGen = sceneResources_.materialGeneration();
        const auto postBinningBinding = sceneResources_.materialBinding();
        const auto postBinningValues = postBinningBinding
            ? postBinningBinding->values()
            : std::shared_ptr<const MaterialValueProgramSet>{};
        const bool postBinningSparsePrograms = boolProperty(context.properties(), "programBinning", true);
        const bool postBinningHasTerrainLayers = postBinningMaterialGen != nullptr &&
            anyMaterialsHaveTerrainLayers(postBinningMaterialGen->parameters());
        const bool postBinningTerrainIsolated = !postBinningHasTerrainLayers ||
            (postBinningSparsePrograms && terrainFastPathProgram_.valid() && !splitVoxelMaterialBins &&
                allTerrainLayerMaterialsUseTerrainOnlyBin(*postBinningMaterialGen, postBinningValues.get()));
        const bool postBinningTerrainOnlyScene = terrainFastPathProgram_.valid() && !splitVoxelMaterialBins &&
            postBinningMaterialGen != nullptr && allMaterialsTerrainOnly(postBinningMaterialGen->parameters());
        const bool postBinningTerrainLayersCompatible = !compiledFastPathNoTerrainLayers_ ||
            postBinningTerrainIsolated || postBinningTerrainOnlyScene;
        if (visibilityDeferred_ && fastPathEligiblePreBinning && postBinningTerrainLayersCompatible &&
            materialBins.arguments != nullptr &&
            (!compiledTerrainVirtualTexture_ || (terrainVT != nullptr && (terrainVT->initialized || terrainUpdate.has_value())))) {
            useFastPath = true;
            if (terrainFastPathProgram_.valid() && !splitVoxelMaterialBins) {
                useTerrainOnlyFastPath = postBinningTerrainOnlyScene;
                useTerrainBinFastPath = postBinningSparsePrograms && std::any_of(
                    materialProgramBins_.begin(), materialProgramBins_.end(),
                    [](const ActiveMaterialProgramBin& bin) { return bin.terrainOnly; });
            }
        }
        const bool fuseAerialInDeferred = useFastPath &&
            (!compiledExportLumenReceivers_ || (!compiledExportLumenDiffuse_ && !compiledExportLumenSpecular_));
        const uint32_t fastPathMode = useTerrainOnlyFastPath ? 2u
            : (useFastPath ? (splitVoxelMaterialBins ? 3u : (useTerrainBinFastPath ? 4u : 1u)) : 0u);
        if (fastPathMode != lastDeferredFastPathMode_) {
            lastDeferredFastPathMode_ = fastPathMode;
            spdlog::info("[ScenePathTracePass] Deferred fast-path specialization active={} terrainOnly={} terrainBin={} noTerrainFast={} voxelSplit={} pixelMode={} fusedAerial={} bins={}",
                useFastPath, useTerrainOnlyFastPath, useTerrainBinFastPath, compiledFastPathNoTerrainLayers_,
                splitVoxelMaterialBins, materialBins.pixelMode, fuseAerialInDeferred, materialBins.binCount);
        }
        const bool useDeferredDebugView = visibilityDeferred_ && push.debugView != kScenePathTraceDebugViewFinal;
        if (useDeferredDebugView) {
            std::string debugLog;
            if (auto debugReady = ensureDeferredDebugProgram(debugLog); !debugReady) {
                spdlog::error("Deferred debug view shader compilation failed: {}", debugLog);
                return debugReady;
            }
            stages[stageCount++] = {"Deferred debug view", resources.uses,
                [&](CommandBuffer& commands) -> Result<> {
                    return dispatchResources(deferredDebugProgram_, encoderFor(deferredDebugProgram_), {
                        .commandBuffer = &commands,
                        .bindings = bindings,
                        .pushData = &push,
                        .pushDataSize = sizeof(push),
                        .groupCountX = (context.width() + 7) / 8,
                        .groupCountY = (context.height() + 7) / 8,
                        .groupCountZ = 1,
                        .profiler = profiler,
                    });
                }, RenderGraphPassKind::Compute};
        } else {
            stages[stageCount++] = {visibilityDeferred_ ? "Deferred shading" : "Path trace shading", resources.uses,
                [&](CommandBuffer& commands) -> Result<> {
                    if (materialBins.arguments != nullptr) {
                        // Mixed tiles carry disjoint masks. Permutations share one immutable
                        // descriptor table, avoiding repeated scene texture writes per class.
                        std::vector<ScenePathTracePush> binPushes(materialBins.binCount);
                        std::vector<ComputeIndirectDispatch> dispatches(materialBins.binCount);
                        const bool sparsePrograms = boolProperty(context.properties(), "programBinning", true);
                        const bool splitVoxelThreeWay = splitVoxelMaterialBins && !materialBins.pixelMode;
                        const uint32_t baseBinCount = static_cast<uint32_t>(materialProgramBins_.size());
                        const uint32_t fgCount = baseBinCount > 1u ? baseBinCount - 1u : 0u;
                        for (uint32_t slot = 0; slot < materialBins.binCount; ++slot) {
                            const uint32_t bin = (sparsePrograms && !splitVoxelMaterialBins)
                                ? materialClosureClassification_.programOrder[slot] : slot;
                            binPushes[bin] = push;
                            binPushes[bin].deferredSettings = (push.deferredSettings & 0xffff0000u) | bin;
                            const bool isVoxelSplitBin = splitVoxelMaterialBins && bin >= baseBinCount &&
                                (!splitVoxelThreeWay || bin < baseBinCount + fgCount);
                            const bool isMixedSplitBin = splitVoxelThreeWay && bin >= baseBinCount + fgCount;
                            const uint32_t sourceBin = isMixedSplitBin ? (bin - fgCount * 2u)
                                : (isVoxelSplitBin ? (bin - fgCount) : bin);
                            const bool isTerrainOnlyBin = sparsePrograms && materialProgramBins_[sourceBin].terrainOnly;
                            ComputeKernel* executable = sparsePrograms
                                ? materialProgramBins_[sourceBin].program
                                : sourceBin < classifiedPrograms_.size() ? &classifiedPrograms_[sourceBin] : renderProgram;
                            if (useFastPath) {
                                if ((useTerrainOnlyFastPath || isTerrainOnlyBin) && executable == &classifiedPrograms_[1] &&
                                    terrainFastPathProgram_.valid()) {
                                    executable = &terrainFastPathProgram_;
                                } else {
                                    for (uint32_t cls = 1; cls < classifiedPrograms_.size(); ++cls) {
                                        if (executable == &classifiedPrograms_[cls]) {
                                            if (splitVoxelMaterialBins && !isMixedSplitBin) {
                                                auto& splitKernel = isVoxelSplitBin
                                                    ? fastPathVoxelPrograms_[cls - 1]
                                                    : fastPathTriPrograms_[cls - 1];
                                                if (splitKernel.valid()) { executable = &splitKernel; }
                                            } else if (fastPathClassifiedPrograms_[cls - 1].valid()) {
                                                executable = &fastPathClassifiedPrograms_[cls - 1];
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            dispatches[slot] = {.pushData = &binPushes[bin], .argumentOffset = uint64_t(bin) * 12,
                                .kernel = executable, .encoder = &encoderFor(*executable)};
                        }
                        const ComputeDispatchDesc binnedDesc{
                            .commandBuffer = &commands,
                            .bindings = bindings,
                            .pushDataSize = sizeof(push),
                            .indirectArguments = materialBins.arguments,
                            .profiler = profiler,
                        };
                        if (useDeferredDgc) {
                            std::string dgcLog;
                            auto dgcResult = materialBinning_.dispatchGenerated(
                                *device_, commands, *renderProgram, encoderFor(*renderProgram),
                                binnedDesc, dispatches, dgcLog);
                            if (dgcResult) {
                                if (!lastDeferredDgcActive_) {
                                    lastDeferredDgcActive_ = true;
                                    spdlog::info("[ScenePathTracePass] Deferred DGC active (bins={} pixelMode={})",
                                        materialBins.binCount, materialBins.pixelMode);
                                }
                                return {};
                            }
                            if (!hasError(dgcResult, Error::Unsupported)) {
                                spdlog::error("Deferred DGC dispatch failed: {}", dgcLog);
                                return dgcResult;
                            }
                        }
                        if (lastDeferredDgcActive_) {
                            lastDeferredDgcActive_ = false;
                            spdlog::info("[ScenePathTracePass] Deferred DGC inactive (using indirect dispatch batch)");
                        }
                        return dispatchResources(*renderProgram, encoderFor(*renderProgram), binnedDesc, dispatches);
                    }
                    return dispatchResources(*renderProgram, encoderFor(*renderProgram), {
                        .commandBuffer = &commands,
                        .bindings = bindings,
                        .pushData = &push,
                        .pushDataSize = sizeof(push),
                        .groupCountX = (context.width() + 7) / 8,
                        .groupCountY = (context.height() + 7) / 8,
                        .groupCountZ = 1,
                        .profiler = profiler,
                    });
                }, RenderGraphPassKind::Compute};
            if (visibilityDeferred_ && materialBins.arguments == nullptr && skyFlatProgram_.valid()) {
                stages[stageCount++] = {"Deferred sky", resources.uses,
                    [&](CommandBuffer& commands) -> Result<> {
                        return dispatchResources(skyFlatProgram_, encoderFor(skyFlatProgram_), {
                            .commandBuffer = &commands,
                            .bindings = bindings,
                            .pushData = &push,
                            .pushDataSize = sizeof(push),
                            .groupCountX = (context.width() + 7) / 8,
                            .groupCountY = (context.height() + 7) / 8,
                            .groupCountZ = 1,
                            .profiler = profiler,
                        });
                    }, RenderGraphPassKind::Compute};
            }
            if (visibilityDeferred_ && aerialCompositeProgram_.valid() && !fuseAerialInDeferred &&
                (environment.source == environment::EnvironmentSource::PhysicalAtmosphere || !legacyShadowParametersZero)) {
                ComputeKernel* aerialKernel = (useFastPath && aerialCompositeFastProgram_.valid())
                    ? &aerialCompositeFastProgram_ : &aerialCompositeProgram_;
                stages[stageCount++] = {"Deferred aerial composite", resources.uses,
                    [&, aerialKernel](CommandBuffer& commands) -> Result<> {
                        return dispatchResources(*aerialKernel, encoderFor(*aerialKernel), {
                            .commandBuffer = &commands,
                            .bindings = bindings,
                            .pushData = &push,
                            .pushDataSize = sizeof(push),
                            .groupCountX = (context.width() + 7) / 8,
                            .groupCountY = (context.height() + 7) / 8,
                            .groupCountZ = 1,
                            .profiler = profiler,
                        });
                    }, RenderGraphPassKind::Compute};
            }
        }
        if (visibilityDeferred_ && compiledShadeOitAlphaBlend_ && oitShadeProgram_.valid()) {
            stages[stageCount++] = {"Deferred OIT shade", resources.uses,
                [&](CommandBuffer& commands) -> Result<> {
                    return dispatchResources(oitShadeProgram_, encoderFor(oitShadeProgram_), {
                        .commandBuffer = &commands,
                        .bindings = bindings,
                        .pushData = &push,
                        .pushDataSize = sizeof(push),
                        .groupCountX = (context.width() + 7) / 8,
                        .groupCountY = (context.height() + 7) / 8,
                        .groupCountZ = 1,
                        .profiler = profiler,
                    });
                }, RenderGraphPassKind::Compute};
        }
        if (visibilityDeferred_ && compiledShadeToonOverlay_ && toonOverlayShadeProgram_.valid()) {
            stages[stageCount++] = {"Deferred Toon Overlay shade", resources.uses,
                [&](CommandBuffer& commands) -> Result<> {
                    return dispatchResources(toonOverlayShadeProgram_, encoderFor(toonOverlayShadeProgram_), {
                        .commandBuffer = &commands,
                        .bindings = bindings,
                        .pushData = &push,
                        .pushDataSize = sizeof(push),
                        .groupCountX = (context.width() + 7) / 8,
                        .groupCountY = (context.height() + 7) / 8,
                        .groupCountZ = 1,
                        .profiler = profiler,
                    });
                }, RenderGraphPassKind::Compute};
        }
        result = context.executeStages(std::span(stages).first(stageCount),
            resources.buffers, resources.textures);
        if (!result) { return result; }
        if (terrainVT && (!terrainVT->initialized || terrainUpdate)) {
            const auto& residency = terrainUpdate ? terrainUpdate->residency : terrainVT->residency;
            const auto evictedSlots = terrainUpdate ? terrainUpdate->evictedSlots : TerrainVirtualTextureProtectedSlots{};
            terrainVT->reserveSlotRetirement(evictedSlots);
            if (spdlog::should_log(spdlog::level::debug)) {
                const auto resident = std::ranges::count_if(residency.virtualToSlot,
                    [](uint32_t slot) { return slot != 0; });
                spdlog::debug("[Terrain VT] frame={} latestFeedbackFrame={} updated={} resident={} requested={} unmapped={}",
                    context.frameIndex(), terrainVT->lastFeedbackFrame, terrainUpdate ? terrainUpdate->writeCount : 0u,
                    resident, terrainVT->demandCount, evictedSlots.count());
            }
            // The recorded stages write both atlas layers and transition them before shading.
            result = context.commandBuffer().addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                [terrainVT, table = std::move(terrainTable), residency, evictedSlots, terrainCompletion]() mutable {
                    terrainVT->acceptPageTable(std::move(table), residency, evictedSlots, terrainCompletion);
                }, nullptr));
            if (!result) { return result; }
        } else if (terrainVT && terrainCompletion.valid()) {
            result = context.commandBuffer().addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                [terrainVT, terrainCompletion]() { terrainVT->acceptTableReader(terrainCompletion); }, nullptr));
            if (!result) { return result; }
        }
        if (initializeAerialCache || markAerialVolumeInitialized) {
            // Only an accepted submission can initialize these backings.
            result = context.commandBuffer().addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                [initialized = aerialCacheInitializedAllocation_, aerialCacheAllocation, initializeAerialCache,
                 volInit = cameraAerialVolumeInitialized_, markAerialVolumeInitialized]() {
                    if (initializeAerialCache && initialized) { *initialized = aerialCacheAllocation; }
                    if (markAerialVolumeInitialized && volInit) { *volInit = true; }
                }, [] {}));
            if (!result) { return result; }
        }
        if (terrainFeedbackSlot) {
            terrainSubsystem->enqueueFeedback([this, terrainVT, terrainFeedbackSlot,
                    completion = std::move(terrainCompletion), frame = context.frameIndex()](CommandBuffer& commands) {
                return recordTerrainVirtualTextureFeedback(commands, *terrainVT, *terrainFeedbackSlot, completion, frame);
            });
        }
    }

    if (context.debugEnabled()) { context.debugTextureCheckpoint(colorCheckpoint(), "color"); }
    previousCamera_ = currentCamera;
    previousCameraWidth_ = context.width();
    previousCameraHeight_ = context.height();
    hasPreviousCamera_ = true;
    return {};
}

Result<CameraAtmosphereView*> ScenePathTracePass::acquireCameraAtmosphereView(CommandBuffer& commands, bool privateAerial)
{
    auto free = std::find_if(cameraAtmosphereViews_.begin(), cameraAtmosphereViews_.end(),
        [privateAerial](const auto& view) { return view.use_count() == 1 && bool(view->aerial) == privateAerial; });
    if (free == cameraAtmosphereViews_.end()) {
        auto view = std::make_shared<CameraAtmosphereView>();
        if (auto r = view->initialize(*device_, privateAerial); !r) { return makeError(r.error()); }
        cameraAtmosphereViews_.push_back(std::move(view));
        free = std::prev(cameraAtmosphereViews_.end());
    }
    if (auto r = commands.retainResource(*free); !r) { return makeError(r.error()); }
    return free->get();
}

Result<> ScenePathTracePass::dispatchSkyViewGate(CommandBuffer& commands, Buffer* materialBins, Buffer* indirect)
{
    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
    using Atmosphere = AtmosphereResourcesGPU;
    const SkyViewDispatchParams params{
        .materialBins = writer.buffer(materialBins).index,
        .indirect = writer.buffer(indirect).index,
        .groups = {(Atmosphere::kSkyViewWidth + 7u) / 8u, (Atmosphere::kSkyViewHeight + 7u) / 8u, 1u, 0u},
    };
    auto packet = writer.encode(params, kSkyViewDispatchABI, ParameterTransport::InlinePush);
    if (!packet) { return makeError(packet.error()); }
    return skyDispatchKernel_.dispatch(commands, *packet, 1u);
}

Result<> ScenePathTracePass::dispatchAerialCache(CommandBuffer& commands, Buffer* cache, Buffer* faces, uint32_t mask,
    uint64_t environmentAllocation, uint64_t outputAllocation, bool hasHistory)
{
    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
    constexpr uint32_t size = AtmosphereResourcesGPU::kAerialSize;
    const AerialPerspectiveCacheParams params{
        .state = writer.buffer(cache).index,
        .worldShadowFaces = faces ? writer.buffer(faces).index : UINT32_MAX,
        .hasHistory = uint32_t(hasHistory),
        .padding = 0,
        .groupsAndLightMask = {(size + 7u) / 8u, (size + 7u) / 8u, size, mask},
        .environmentAndOutput = {uint32_t(environmentAllocation), uint32_t(environmentAllocation >> 32),
            uint32_t(outputAllocation), uint32_t(outputAllocation >> 32)},
    };
    auto packet = writer.encode(params, kAerialPerspectiveCacheABI, ParameterTransport::InlinePush);
    if (!packet) { return makeError(packet.error()); }
    return aerialCacheKernel_.dispatch(commands, *packet, 1u);
}

Result<> ScenePathTracePass::dispatchCameraAtmosphere(CommandBuffer& commands, const EnvironmentLightingSnapshot& environment,
    TextureView* sky, Buffer* aerial, Buffer* faces, uint32_t mask, bool separateViewClouds,
    const BufferSlice& indirect, TextureView* aerialVolume)
{
    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
    AtmospherePrecomputeParams p{};
    if (environment.atmosphereParametersBuffer) {
        p.parameters = writer.bufferSpan(environment.atmosphereParametersBuffer, 16, 16);
        p.transmittance = writer.sampledImage(environment.transmittanceView);
        p.multiScattering = writer.sampledImage(environment.multiScatteringView);
    }
    p.worldShadowFaces = faces ? writer.buffer(faces).index : UINT32_MAX;
    const uint32_t flags = mask | (separateViewClouds ? kAtmosphereSeparateViewClouds : 0u);
    using Atmosphere = AtmosphereResourcesGPU;
    ComputeKernel neuralSkyKernel;
    const ComputeKernel* activeSkyKernel = &shadowedSkyKernel_;
    if (sky) {
        p.dimensions = {Atmosphere::kSkyViewWidth, Atmosphere::kSkyViewHeight, 1u, flags};
        p.output = writer.storageImage(sky);
        if (!separateViewClouds && environment.cloudNeuralEnvLutView != nullptr) {
            std::string neuralLog;
            const auto profile = static_cast<CloudNeuralProfile>(std::min(environment.cloudNeuralProfile, 2u));
            auto neural = cloudNeuralResources(*device_, **registry, profile, neuralLog);
            if (!neural) {
                spdlog::error("[ScenePathTracePass] Cloud neural resources for shadowed SkyView: {}", neuralLog);
                return makeError(neural.error());
            }
            const bool useCoopVec = device_->capabilities().cooperativeVector &&
                (*neural)->coopVec.valid() && (*neural)->coopVecBindingsBuffer != nullptr &&
                (*neural)->coopVecBindingsLease.valid();
            const auto& backend = useCoopVec ? (*neural)->coopVec : (*neural)->portable;
            const auto& bindingsLease = useCoopVec ? (*neural)->coopVecBindingsLease : (*neural)->portableBindingsLease;
            if (!backend.valid() || !bindingsLease.valid()) {
                spdlog::error("[ScenePathTracePass] Cloud neural bindings unavailable for shadowed SkyView");
                return makeError(Error::Failure);
            }
            auto kernelResult = atmosphereNeuralSkyViewKernel(*device_, true,
                (*neural)->spec.hiddenDim, (*neural)->spec.hiddenLayerCount, useCoopVec, neuralLog);
            if (!kernelResult) {
                spdlog::error("[ScenePathTracePass] Neural shadowed SkyView kernel: {}", neuralLog);
                return makeError(kernelResult.error());
            }
            neuralSkyKernel = std::move(*kernelResult);
            activeSkyKernel = &neuralSkyKernel;
            writer.retain(std::const_pointer_cast<CloudNeuralResources>(*neural));
            if (auto r = writer.use(backend.lease); !r) { return r; }
            if (auto r = writer.use(bindingsLease); !r) { return r; }
            p.cloudNeuralEnvLut = writer.sampledImage(environment.cloudNeuralEnvLutView);
            p.cloudNeuralBindings = bindingsLease.shaderIndex();
        }
    } else {
        p.dimensions = {Atmosphere::kAerialSize, Atmosphere::kAerialSize, Atmosphere::kAerialSize, flags};
        p.aerial = writer.bufferSpan(aerial, 16, 16);
        if (aerialVolume) { p.aerialVolume = writer.storageImage(aerialVolume); }
    }
    auto packet = writer.encode(p, kAtmospherePrecomputeABI, ParameterTransport::InlinePush);
    if (!packet) { return makeError(packet.error()); }
    const ComputeKernel& kernel = sky ? *activeSkyKernel : shadowedAerialKernel_;
    if (indirect.valid()) { return kernel.dispatchIndirect(commands, *packet, indirect); }
    return kernel.dispatch(commands, *packet,
        (p.dimensions[0] + 7u) / 8u, (p.dimensions[1] + 7u) / 8u, p.dimensions[2]);
}

ScenePathTracePass::StageResources ScenePathTracePass::stageResources(RenderGraphExecutionContext& context, const ScenePathTracePush& push) const
{
    using Access = RenderGraphResourceAccess;
    StageResources resources;
    resources.uses.push_back({"output.color", Access::TextureStorageReadWrite});
    if (visibilityDeferred_) {
        for (const char* name : {"visibility", "depth", "domain", "shadow", "moonShadow", "virtualShadows"}) {
            if (context.inputTexture(name).valid()) { resources.uses.push_back({name, Access::TextureSampleRead}); }
        }
        for (const char* name : {"shadowParameters", "moonShadowParameters", "virtualShadowLights"}) {
            if (context.inputBuffer(name).valid()) { resources.uses.push_back({name, Access::BufferShaderRead}); }
        }
        if ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) {
            resources.uses.push_back({"output.motionVectors", Access::TextureStorageWrite});
            resources.uses.push_back({"deviceDepth", Access::TextureStorageWrite});
        }
        if (boolProperty(context.properties(), "exportAlphaBlendMask", false) &&
            context.isOutputConsumed("alphaBlendMask")) {
            resources.uses.push_back({"alphaBlendMask", Access::TextureStorageWrite});
        }
        if (compiledExportToonSurfaceMask_) {
            resources.uses.push_back({"toonSurfaceMask", Access::TextureStorageReadWrite});
        }
        if (compiledExportLumenReceivers_) {
            for (const auto& receiver : lumenReceiverOutputs(properties())) {
                resources.uses.push_back({receiver.name, Access::TextureStorageWrite});
            }
        }
        if (compiledExportSubsurfaceBuffers_) {
            resources.uses.push_back({"subsurfaceDiffuse", Access::TextureStorageWrite});
            resources.uses.push_back({"subsurfaceNormalDepth", Access::TextureStorageWrite});
        }
        if (compiledShadeOitAlphaBlend_) {
            if (context.inputBuffer("oitHead").valid()) { resources.uses.push_back({"oitHead", Access::BufferShaderRead}); }
            if (context.inputBuffer("oitNodes").valid()) { resources.uses.push_back({"oitNodes", Access::BufferShaderRead}); }
            resources.uses.push_back({"transparentLayer", Access::TextureStorageWrite});
            resources.uses.push_back({"transparentDepth", Access::TextureStorageWrite});
        }
        if (compiledShadeToonOverlay_) {
            if (context.inputTexture("toonOverlayVisibility").valid()) { resources.uses.push_back({"toonOverlayVisibility", Access::TextureSampleRead}); }
            if (context.inputTexture("toonOverlayDepth").valid()) { resources.uses.push_back({"toonOverlayDepth", Access::TextureSampleRead}); }
            resources.uses.push_back({"toonOverlayLayer", Access::TextureStorageWrite});
        }
    }
    if (compiledPlan_.options.exportGuides) {
        for (const char* name : {"albedo", "specularAlbedo", "normalRoughness", "motionVectors",
            "linearDepth", "specularHitDistance", "depth"}) {
            resources.uses.push_back({name, Access::TextureStorageWrite});
        }
    }
    if (push.enableAccumulation != 0) {
        resources.uses.push_back({"historyCurrent", Access::TextureStorageReadWrite});
        resources.uses.push_back({"historyPrevious", Access::TextureStorageRead});
    }
    // With accumulation disabled both shader history bindings alias color.
    // Its graph declaration already covers them; a private import would
    // incorrectly grant a second ownership contract to the same allocation.
    return resources;
}

Result<> ScenePathTracePass::importBuffer(StageResources& resources, std::string_view name, Buffer* buffer)
{
    if (!buffer) { return makeError(Error::InvalidArgument); }
    auto slice = buffer->slice({0, buffer->desc().size});
    if (!slice) { return makeError(slice.error()); }
    resources.buffers.push_back({name, *slice});
    return {};
}

Result<> ScenePathTracePass::prepareHistoryTextures(
    RenderGraphExecutionContext& context,
    TextureView& fallbackView,
    ScenePathTracePush& push,
    TextureView*& outCurrentView,
    TextureView*& outPreviousView)
{
    const TextureHandle current = context.temporalTexture("historyCurrent").texture;
    const TextureHandle previous = context.temporalTexture("historyPrevious").texture;
    const bool debugViewEnabled =
        compiledPlan_.options.openPBR() && push.debugView != kScenePathTraceDebugViewFinal;
    const bool accumulationEnabled = !realtime_ && !debugViewEnabled &&
        boolProperty(context.properties(), "accumulate", true);
    push.enableAccumulation = accumulationEnabled && current.valid() && previous.valid() ? 1u : 0u;
    context.setTemporalWritten("historyCurrent", push.enableAccumulation != 0);
    push.hasHistory = 0;
    push.accumulationFrame = 0;
    outCurrentView = &fallbackView;
    outPreviousView = &fallbackView;
    if (push.enableAccumulation == 0) {
        accumulationFrame_ = 0;
        resetAccumulation_ = true;
        return {};
    }

    outCurrentView = current.view();
    outPreviousView = previous.view();

    if (context.temporalValid("historyPrevious") && !resetAccumulation_) {
        ++accumulationFrame_;
        push.hasHistory = 1;
    } else {
        accumulationFrame_ = 0;
        push.hasHistory = 0;
    }
    resetAccumulation_ = false;
    push.accumulationFrame = accumulationFrame_;
    return {};
}

// Stage callbacks borrow this frame's storage until executeStages returns. The
// image schedule finishes the update bindings before any callback is recorded.
struct ScenePathTracePass::SharcFrame {
    ScenePathTracePush updatePush;
    SceneSharcMaintenancePush clearPush{};
    SceneSharcMaintenancePush resolvePush{};
    std::vector<ComputeDispatchBinding> updateBindings;
    std::vector<ComputeDispatchBinding> queryBindings;
    std::vector<RenderGraphStageUse> maintenanceUses;
};

Result<> ScenePathTracePass::appendSharcStages(
    RenderGraphExecutionContext& context,
    const ScenePathTracePush& push,
    const ViewConstants& viewConstants,
    const std::vector<ComputeDispatchBinding>& baseBindings,
    SharcFrame& frame,
    StageResources& resources,
    std::vector<RenderGraphStage>& stages)
{
    const uint32_t entriesLog2 = uintProperty(
        context.properties(),
        "sharc.entriesLog2",
        kSharcDefaultEntriesLog2,
        kSharcMinEntriesLog2,
        kSharcMaxEntriesLog2);
    const uint32_t entryCount = 1u << entriesLog2;

    Result<> result = ensureSharcBuffers(*device_, entryCount);
    if (!result) {
        return result;
    }

    // Rebuild the cache whenever the scene, environment or capacity
    // changes; SHaRC handles camera movement through level blending.
    const uint64_t sharcRevision = sceneResourceRevision_ ^
        (environmentResourceRevision_ * 0x9e3779b97f4a7c15ull) ^
        (environmentSettingsRevision_ * 0xbf58476d1ce4e5b9ull) ^
        (static_cast<uint64_t>(entryCount) << 8u);
    if (sharcRevision != sharcResourcesRevision_) {
        sharcResourcesRevision_ = sharcRevision;
        sharcClearPending_ = true;
    }

    CommandBuffer& commandBuffer = context.commandBuffer();

    ScenePathTraceCacheParams params;
    copyFloat4(viewConstants.current.eye, params.sharcCameraPosition);
    copyFloat4(viewConstants.previous.eye, params.sharcCameraPositionPrev);
    params.sharcEntriesNum = sharcEntryCount_;
    params.frameIndex = push.sampleFrame;
    params.cacheMode = kScenePathTraceCacheModeSharc;
    params.width = push.width;
    params.height = push.height;
    const float sceneScaleSetting = floatProperty(context.properties(), "sharc.sceneScale", 0.0f);
    const float autoSceneScale = std::clamp(sceneResources_.bounds().radius() * 10.0f, 5.0f, 200.0f);
    params.sharcSceneScale = sceneScaleSetting > 0.0f ? sceneScaleSetting : autoSceneScale;
    params.sharcUpdateStride = uintProperty(
        context.properties(), "sharc.updateStride", kSharcDefaultUpdateStride, 1, 16);
    params.sharcQueryMinDepth = uintProperty(context.properties(), "sharc.queryMinDepth", kDefaultSharcQueryMinDepth, 1, 32);
    params.sharcMinRoughness = std::clamp(floatProperty(context.properties(), "sharc.minRoughness", 0.25f), 0.2f, 1.0f);
    params.sharcLobeMask = uintProperty(context.properties(), "sharc.lobeMask", 3, 1, 3);
    auto& updatePush = frame.updatePush;
    updatePush = push;
    // Training estimates complete multi-bounce suffixes independently of
    // the full-resolution path's query point and fallback limit.
    updatePush.maxDepth = uintProperty(context.properties(), "sharc.updateMaxDepth", kDefaultSharcUpdateMaxDepth, 1, 32);
    if (compiledPlan_.options.openPBR()) {
        updatePush.debugView = kScenePathTraceDebugViewFinal;
        updatePush.enableAccumulation = 0;
    }
    if (sharcSceneScale_ != params.sharcSceneScale || sharcMinRoughness_ != params.sharcMinRoughness ||
        sharcLobeMask_ != params.sharcLobeMask || sharcUpdateDepth_ != updatePush.maxDepth || sharcDebugFlags_ != push.debugFlags ||
        sharcBitangentFlip_ != push.bitangentFlip) {
        sharcClearPending_ = true;
        sharcSceneScale_ = params.sharcSceneScale;
        sharcMinRoughness_ = params.sharcMinRoughness;
        sharcLobeMask_ = params.sharcLobeMask;
        sharcUpdateDepth_ = updatePush.maxDepth;
        sharcDebugFlags_ = push.debugFlags;
        sharcBitangentFlip_ = push.bitangentFlip;
    }

    params.sharcAccumulationFrameNum = uintProperty(
        context.properties(),
        "sharc.maxAccumulatedFrames",
        kSharcDefaultMaxAccumulatedFrames,
        1,
        1024);
    params.sharcStaleFrameNumMax = uintProperty(
        context.properties(),
        "sharc.staleFrameNum",
        kSharcDefaultStaleFrameNum,
        8,
        1024);

    result = writeCacheParamsBuffer(commandBuffer, params);
    if (!result) {
        return result;
    }

    // SHaRC update: sparse tracing over a stride x stride pixel block.
    frame.updateBindings = baseBindings;
    appendSharcDispatchBindings(frame.updateBindings);
    frame.queryBindings = frame.updateBindings;
    const uint32_t stride = std::max(params.sharcUpdateStride, 1u);
    const uint32_t updateWidth = (push.width + stride - 1u) / stride;
    const uint32_t updateHeight = (push.height + stride - 1u) / stride;
    // SHaRC resolve: combine per-frame accumulation with previous data.
    auto& resolvePush = frame.resolvePush;
    copyFloat4(viewConstants.current.eye, resolvePush.cameraPosition);
    copyFloat4(viewConstants.previous.eye, resolvePush.cameraPositionPrev);
    resolvePush.sceneScale = params.sharcSceneScale;
    resolvePush.entriesNum = sharcEntryCount_;
    resolvePush.accumulationFrameNum = params.sharcAccumulationFrameNum;
    resolvePush.staleFrameNumMax = params.sharcStaleFrameNumMax;
    resolvePush.frameIndex = push.sampleFrame;

    const std::array buffers{cacheParamsBuffer_.get(), sharcHashEntriesBuffer_.get(),
        sharcAccumulationBuffer_.get(), sharcResolvedBuffer_.get()};
    const std::array names{"cacheParams", "sharcHash", "sharcAccumulation", "sharcResolved"};
    auto& maintenanceUses = frame.maintenanceUses;
    for (size_t i = 0; i < buffers.size(); ++i) {
        result = importBuffer(resources, names[i], buffers[i]);
        if (!result) { return result; }
        const auto access = i == 0 ? RenderGraphResourceAccess::BufferShaderRead
            : RenderGraphResourceAccess::BufferStorageReadWrite;
        if (i != 0) { maintenanceUses.push_back({names[i], access}); }
        resources.uses.push_back({names[i], access});
    }
    auto& clearPush = frame.clearPush;
    clearPush.entriesNum = sharcEntryCount_;
    clearPush.forceClear = sharcClearPending_ || *sharcDiscarded_;
    Buffer* geometryChanges = context.preparedScene()->geometry->shadingChangeBuffer();
    result = importBuffer(resources, "streamGeometryChanges", geometryChanges);
    if (!result) { return result; }
    maintenanceUses.push_back({"streamGeometryChanges", RenderGraphResourceAccess::BufferShaderRead});
    const uint32_t maintenanceGroups = (sharcEntryCount_ + kSharcMaintenanceBlockSize - 1u) / kSharcMaintenanceBlockSize;
    stages.push_back({clearPush.forceClear ? "SHaRC clear" : "SHaRC stream invalidation", maintenanceUses,
        [this, &frame, maintenanceGroups, geometryChanges](CommandBuffer& commands) {
            return dispatchSharcMaintenance(commands, sharcClearProgram_, frame.clearPush, maintenanceGroups, geometryChanges);
        }});
    stages.push_back({"SHaRC update", resources.uses,
        [this, &frame, updateWidth, updateHeight](CommandBuffer& commands) {
            auto& program = programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)];
            return dispatchResources(program, encoderFor(program), {
                .commandBuffer = &commands,
                .bindings = frame.updateBindings,
                .pushData = &frame.updatePush,
                .pushDataSize = sizeof(frame.updatePush),
                .groupCountX = (updateWidth + 7) / 8,
                .groupCountY = (updateHeight + 7) / 8,
                .groupCountZ = 1,
            });
        }});
    stages.push_back({"SHaRC resolve", maintenanceUses,
        [this, &frame, maintenanceGroups, geometryChanges](CommandBuffer& commands) {
            return dispatchSharcMaintenance(commands, sharcResolveProgram_, frame.resolvePush, maintenanceGroups, geometryChanges);
        }});
    return {};
}

Result<> ScenePathTracePass::executePathTraceFrame(
    RenderGraphExecutionContext& context,
    const ScenePathTracePush& push,
    const ViewConstants& viewConstants,
    std::vector<ComputeDispatchBinding>& bindings,
    ComputeKernel& imageProgram,
    CPUProfileRecorder* profiler)
{
    auto resources = stageResources(context, push);
    std::vector<RenderGraphStage> stages;
    std::optional<SharcFrame> sharc;
    if (push.cacheMode == kScenePathTraceCacheModeSharc) {
        auto result = appendSharcStages(context, push, viewConstants, bindings, sharc.emplace(), resources, stages);
        if (!result) { return result; }
    }

    // Each schedule owns its binding arrays and use spans through this call.
    // Register cancellation only after all stages were successfully prepared.
    const auto execute = [&](std::span<const RenderGraphStage> batch) -> Result<> {
        if (sharc) {
            const auto discarded = sharcDiscarded_;
            auto result = context.commandBuffer().addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                [] {}, [discarded] { *discarded = true; }));
            if (!result) { return result; }
        }
        auto result = context.executeStages(batch, resources.buffers, resources.textures);
        if (result && sharc) {
            sharcClearPending_ = false;
            *sharcDiscarded_ = false;
        }
        return result;
    };

    const auto& imageBindings = sharc ? sharc->queryBindings : bindings;
    using Schedule = PathTracePlan::Schedule;
    switch (compiledPlan_.options.schedule) {
    case Schedule::Fused: {
        const bool rayPipeline = compiledPlan_.options.rayPipeline();
        RenderGraphStage shading{sharc ? "SHaRC query" : "Path trace shading", resources.uses,
            [&](CommandBuffer& commands) -> Result<> {
                if (rayPipeline) {
                    return dispatchResources(rayProgram_, rayEncoder_, RayTracingDispatchDesc{
                        .commandBuffer = &commands, .bindings = imageBindings,
                        .pushData = &push, .pushDataSize = sizeof(push),
                        .width = push.width, .height = push.height, .depth = 1,
                        .profiler = profiler,
                    });
                }
                return dispatchResources(imageProgram, encoderFor(imageProgram), {
                    .commandBuffer = &commands, .bindings = imageBindings,
                    .pushData = &push, .pushDataSize = sizeof(push),
                    .groupCountX = (push.width + 7) / 8,
                    .groupCountY = (push.height + 7) / 8,
                    .groupCountZ = 1, .profiler = profiler,
                });
            }, rayPipeline ? RenderGraphPassKind::RayTracing : RenderGraphPassKind::Compute};
        // Keep the ordinary single dispatch on the stack.
        if (stages.empty()) { return execute({&shading, 1}); }
        stages.push_back(std::move(shading));
        return execute(stages);
    }
    case Schedule::SplitPrimaryGuides: {
        auto primaryHits = acquirePrimaryHitsBuffer(context.commandBuffer(), context.width(), context.height());
        if (!primaryHits) { return makeError(primaryHits.error()); }
        const ComputeDispatchBinding hits{.binding = METALLIC_RESOURCE_MEMBER(ScenePrimarySplitResourceParameters, primaryHits),
            .buffer = *primaryHits};
        bindings.push_back(hits);
        if (sharc) {
            sharc->updateBindings.push_back(hits);
            sharc->queryBindings.push_back(hits);
        }
        std::vector<RenderGraphStageUse> primaryUses;
        std::vector<RenderGraphStageUse> continuationUses;
        auto result = appendSplitPrimaryStages(context, push, bindings, imageBindings, imageProgram, *primaryHits,
            resources, stages, primaryUses, continuationUses, profiler);
        if (!result) { return result; }
        return execute(stages);
    }
    case Schedule::Wavefront: {
        auto wfBuffers = acquireWavefrontBuffers(context.commandBuffer(), context.width(), context.height());
        if (!wfBuffers) { return makeError(wfBuffers.error()); }
        if (sharc) { appendWavefrontBindings(sharc->updateBindings, **wfBuffers, 1u, 0u); }
        std::vector<std::vector<RenderGraphStageUse>> stageUsesStorage;
        std::array<std::vector<ComputeDispatchBinding>, 2> wfPrimaryBindings;
        std::array<std::vector<ComputeDispatchBinding>, 2> wfBindings;
        auto result = appendWavefrontStages(context, push, bindings, imageBindings,
            imageProgram, wavefrontShadeComplexPrograms_[sharc ? 1u : 0u],
            **wfBuffers, resources, stages, stageUsesStorage, wfPrimaryBindings, wfBindings, profiler);
        if (!result) { return result; }
        return execute(stages);
    }
    case Schedule::RayMaterialQueue: {
        const auto statusOut = context.outputBuffer("rayMaterialQueueStatus");
        const auto binding = sceneResources_.materialBinding();
        if (!statusOut.valid() || statusOut.buffer() == nullptr || !binding || !binding->generation()) {
            return makeError(Error::InvalidArgument);
        }
        const uint64_t pixelCount = uint64_t(context.width()) * uint64_t(context.height());
        if (pixelCount == 0u || pixelCount > 65535ull * 64ull) {
            spdlog::error("[ScenePathTracePass] rayMaterialQueue extent {}x{} exceeds bounded hit count (4194240)",
                context.width(), context.height());
            return makeError(Error::Unsupported);
        }
        const uint32_t hitCount = static_cast<uint32_t>(pixelCount);
        uint32_t capacity = hitCount;
        if (context.properties().is_object()) {
            if (const auto iter = context.properties().find("rayMaterialQueueCapacity"); iter != context.properties().end()) {
                capacity = static_cast<uint32_t>(iter->get<uint64_t>());
            }
        }
        if (auto retained = context.commandBuffer().retainResource(binding); !retained) {
            return retained;
        }
        auto rmBuffers = acquireRayMaterialBuffers(context.commandBuffer(), context.width(), context.height(), capacity, *binding);
        if (!rmBuffers) { return makeError(rmBuffers.error()); }
        std::vector<std::vector<RenderGraphStageUse>> stageUsesStorage;
        std::vector<ComputeDispatchBinding> rmBindings;
        auto result = appendRayMaterialStages(context, push, bindings, **rmBuffers, statusOut.buffer(),
            hitCount, binding->generation()->serial(),
            resources, stages, stageUsesStorage, rmBindings, profiler);
        if (!result) { return result; }
        result = execute(stages);
        if (!result) { return result; }
        const BufferBarrierDesc hostReady{
            .buffer = statusOut.buffer(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::Host, AccessBits::HostRead},
        };
        result = context.commandBuffer().synchronize({.buffers = {&hostReady, 1}});
        if (!result) { return result; }
        GPUCompletionPoint completion;
        if (const auto* frame = RenderFrameContext::from(context.commandBuffer())) {
            completion = frame->completion();
        }
        pendingRayMaterialStatus_ = {.statusBuffer = statusOut.buffer(), .completion = completion};
        return {};
    }
    }
    std::unreachable();
}


Result<> ScenePathTracePass::dispatchSharcMaintenance(
    CommandBuffer& commandBuffer,
    ComputeKernel& program,
    const SceneSharcMaintenancePush& maintenancePush,
    uint32_t groupCount, Buffer* geometryChanges)
{
    auto registry = metallic::render::ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    ParameterWriter writer(*device_, **registry, metallic::render::RenderFrameContext::from(commandBuffer));
    const SharcMaintenanceParams params{
        .hashEntries = writer.buffer(sharcHashEntriesBuffer_.get()),
        .accumulation = writer.buffer(sharcAccumulationBuffer_.get()),
        .resolved = writer.buffer(sharcResolvedBuffer_.get()),
        .geometryChanges = writer.buffer(geometryChanges),
        .settings = maintenancePush,
    };
    auto encoded = writer.encode(params, kSharcMaintenanceABI, ParameterTransport::InlinePush);
    if (!encoded) { return makeError(encoded.error()); }
    return program.dispatch(commandBuffer, *encoded, std::max(groupCount, 1u));
}

void ScenePathTracePass::appendSharcDispatchBindings(std::vector<ComputeDispatchBinding>& bindings) const
{
    bindings.push_back(ComputeDispatchBinding{
        .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, cacheParams),
        .buffer = cacheParamsBuffer_.get(),
    });
    bindings.push_back(ComputeDispatchBinding{
        .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, sharcHashEntries),
        .buffer = sharcHashEntriesBuffer_.get(),
    });
    bindings.push_back(ComputeDispatchBinding{
        .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, sharcAccumulation),
        .buffer = sharcAccumulationBuffer_.get(),
    });
    bindings.push_back(ComputeDispatchBinding{
        .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, sharcResolved),
        .buffer = sharcResolvedBuffer_.get(),
    });
}

Result<Buffer*> ScenePathTracePass::resolveViewBuffer(RenderGraphExecutionContext& context, const ViewConstants& view,
    uint32_t width, uint32_t height)
{
    if (!compiledPlan_.options.diagnosticVisibilityStream &&
        context.viewConstants() != nullptr &&
        context.viewConstantsBuffer() != nullptr &&
        context.viewConstantsBuffer()->desc().size >= sizeof(ViewConstants) &&
        static_cast<uint32_t>(context.viewConstants()->current.viewport[1]) == width &&
        static_cast<uint32_t>(context.viewConstants()->current.viewport[2]) == height) {
        return context.viewConstantsBuffer();
    }
    if (device_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    const BufferDesc viewDesc{
        .size = sizeof(ViewConstants),
        .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::HostUpload,
    };
    std::shared_ptr<Buffer> target;
    if (RenderFrameContext* frame = metallic::render::RenderFrameContext::from(context.commandBuffer())) {
        auto allocation = std::find_if(localViewAllocations_.begin(), localViewAllocations_.end(),
            [](const auto& candidate) { return candidate.completion.isComplete(); });
        if (allocation == localViewAllocations_.end()) {
            std::unique_ptr<Buffer> buffer;
            Result<> created = device_->createBuffer(viewDesc).transform([&](auto value) { buffer = std::move(value); });
            if (!created) { return makeError(created.error()); }
            localViewAllocations_.push_back({std::move(buffer), frame->completion()});
            allocation = std::prev(localViewAllocations_.end());
        }
        allocation->completion = frame->completion();
        target = allocation->buffer;
        frame->retain(target);
    } else {
        if (!localViewBuffer_) {
            std::unique_ptr<Buffer> buffer;
            Result<> created = device_->createBuffer(viewDesc).transform([&](auto value) { buffer = std::move(value); });
            if (!created) { return makeError(created.error()); }
            localViewBuffer_ = std::move(buffer);
        }
        target = localViewBuffer_;
    }
    ViewConstants uploadView = view;
    populateViewConstantsBases(uploadView);
    void* mapped = target->map();
    if (mapped == nullptr) { return makeError(Error::Failure); }
    std::memcpy(mapped, &uploadView, sizeof(uploadView));
    target->flush({0, sizeof(uploadView)});
    target->unmap();
    return target.get();
}

} // namespace metallic::render::builtin_pass
