#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/ScreenSpaceShadowPassCommon.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Debug/RenderDebug.h"

namespace metallic::render::builtin_pass {
namespace {

class RayTracedShadowPass final : public UnsafePass {
public:
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        // Geometry and its CLAS publication belong to the visibility producer.
        // Preparing geometry here would create an unrelated streaming session.
        return {.features = SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures,
            .textureFeedback = true};
    }

    bool supportsFrameOverlap() const override
    {
        return !METALLIC_HAS_NRD || !boolProperty(&properties(), "sigmaDenoise", true);
    }
    bool supportsExternalFrameOverlap() const override
    {
        return !boolProperty(&properties(), "sigmaDenoise", true);
    }
    std::vector<std::string> debugCheckpoints() const override { return {"ShadowRayCapture", "AfterPass"}; }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{GPUSceneSubsystem::kSubsystemId};
        return required;
    }

    RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = RenderGraphSceneSource::Input, .inputs = {"depth", "rasterInfo", "accelerationStructure"},
            .materialParameters = MaterialParameterUpdate::Refresh};
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        reflection.addAccelerationStructureInput("accelerationStructure", "CLAS TLAS from the matching visibility producer")
            .accelerationStructureRead()
            .triangleOnly(!boolProperty(&properties(), "diagnosticCaptureRays", false));
        reflection.addTextureInput("depth", "Hardware depth from the visibility raster")
            .sampledRead().format = Format::D32Sfloat;
        auto& info = reflection.addBufferInput("rasterInfo", "Matching raster camera and scene identity")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
        info.memoryLocation = MemoryLocation::HostUpload;
        reflection.addTextureOutput("shadow", "SIGMA-encoded visibility for deferred direct lighting")
            .storageWrite().stageAccess(RenderGraphResourceAccess::TextureTransferWrite)
            .transient(RenderGraphInitialization::FullOverwrite).format = Format::R8Unorm;
        reflection.addBufferOutput("parameters", "Selected light and shadow settings")
            .buffer(sizeof(ScreenSpaceShadowParameters), sizeof(ScreenSpaceShadowParameters)).transferWrite();
        return reflection;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return screenSpaceShadowRuntimeSettings(properties());
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr) { return makeError(Error::InvalidArgument); }
        device_ = context.device;
        if (!device_->capabilities().rayQuery || !device_->capabilities().rayTracingAccelerationStructure || !device_->capabilities().clusterAccelerationStructure) {
            log = "RayTracedShadowPass requires ray queries and a scene acceleration structure";
            return makeError(Error::Unsupported);
        }
        if (!context.preparedScene || !context.preparedScene->snapshot ||
            !context.preparedScene->snapshot->pathTraceResources) {
            log = "Scene resources were not prepared by StreamerSubsystem";
            return makeError(Error::InvalidArgument);
        }
        geometry_ = *context.preparedScene->snapshot->pathTraceResources;
        dynamicMaterialParameters_ = context.dynamicMaterialParameters;
        Result<> result;
        history_ = std::make_shared<History>();
        shadows_.clear();
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        CPUProfileRecorder profiler;
        const auto result = executeProfiled(context, profiler);
        context.publishCpuProfile(profiler.sections);
        return result;
    }

    Result<> executeProfiled(RenderGraphExecutionContext& context, CPUProfileRecorder& profiler)
    {
        CPUProfileScope profile(&profiler, "Validate inputs and camera");
        const auto depth = context.inputTexture("depth");
        const auto metadata = context.inputBuffer("rasterInfo");
        const auto output = context.outputTexture("shadow");
        const auto parameters = context.outputBuffer("parameters");
        const auto* scene = context.runtimeScene();
        if (device_ == nullptr || history_ == nullptr || context.streamer() == nullptr || scene == nullptr ||
            !depth.valid() || depth.view() == nullptr || !metadata.valid() || !output.valid() || !parameters.valid() ||
            metadata.desc().size != sizeof(VisibilityBufferFrameInfo) ||
            metadata.desc().memoryLocation != MemoryLocation::HostUpload ||
            depth.desc().width != context.width() || depth.desc().height != context.height()) {
            return makeError(Error::InvalidArgument);
        }
        VisibilityBufferFrameInfo info;
        const void* mapped = metadata.buffer()->map();
        if (mapped == nullptr) { return makeError(Error::Failure); }
        std::memcpy(&info, mapped, sizeof(info));
        metadata.buffer()->unmap();
        if (info.width != context.width() || info.height != context.height() ||
            info.frameIndex != context.frameIndex() || info.sceneIdentity != scene->resourceIdentity()) {
            spdlog::error("RayTracedShadowPass requires depth and camera metadata from the current raster scene/view");
            return makeError(Error::InvalidArgument);
        }

        ViewConstants view{};
        const auto* sharedView = context.viewConstants();
        const bool previousValid = history_->valid && history_->sceneIdentity == info.sceneIdentity &&
            history_->view.current.viewport[1] == float(info.width) &&
            history_->view.current.viewport[2] == float(info.height) &&
            (sharedView == nullptr || (sharedView->frame[1] != 0 &&
                sharedView->frame[3] == history_->view.frame[3]));
        static_assert(offsetof(VisibilityBufferFrameInfo, width) == sizeof(ViewCameraConstants));
        std::memcpy(&view.current, info.eye, sizeof(ViewCameraConstants));
        // Raster eye.w and center.w carry jitter, not camera coordinates.
        view.current.eye[3] = view.current.center[3] = 0.0f;
        view.previous = previousValid ? history_->view.current : view.current;
        view.jitter[0] = info.jitter[0];
        view.jitter[1] = info.jitter[1];
        view.jitter[2] = previousValid ? history_->view.jitter[0] : info.jitter[0];
        view.jitter[3] = previousValid ? history_->view.jitter[1] : info.jitter[1];
        view.frame[0] = static_cast<uint32_t>(info.frameIndex);
        if (context.properties().contains("diagnosticSampleFrame")) {
            view.frame[0] = context.properties().at("diagnosticSampleFrame").get<uint32_t>();
        }
        view.frame[0] += context.properties().value("diagnosticSampleOffset", 0u);
        if (context.detailedDebugSnapshots()) {
            context.debugCheckpoint("ShadowSampling", {}, {
                {"sampleFrame", view.frame[0]}, {"previousValid", previousValid},
                {"jitter", {view.jitter[0], view.jitter[1]}}, {"previousJitter", {view.jitter[2], view.jitter[3]}}});
        }
        view.frame[1] = previousValid ? 1u : 0u;
        view.frame[2] = sharedView != nullptr ? sharedView->frame[2] : info.temporalJitter;
        view.frame[3] = sharedView != nullptr ? sharedView->frame[3] : 0u;
        auto& commands = context.commandBuffer();
        auto result = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
            [] {}, [history = history_] { history->valid = false; }));
        if (!result) { return result; }
        profile.next("Build light records");
        const auto lights = buildScreenSpaceShadowLightRecords(scene, resolveSceneLighting(scene, context.world()),
            resolveWorldEnvironment(scene, context.world()));
        profile.next("Resolve stream resources");
        auto* accelerationStructure = context.inputAccelerationStructure("accelerationStructure");
        const MeshletStreamDeferredGPUResourcesView* stream = nullptr;
        {
            const auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
            if (gpuScene != nullptr) {
                stream = gpuScene->visibilityStream({info.lightGridViewIndex, info.lightGridViewGeneration},
                    info.frameIndex, info.sceneIdentity);
            }
            if (stream == nullptr || accelerationStructure == nullptr) {
                spdlog::error("RayTracedShadowPass requires the visibility producer's ready CLAS publication");
                return makeError(Error::InvalidArgument);
            }
        }
        ScreenSpaceShadowResult shadow;
        std::string log;
        profile.next("Prepare and record shadows");
        auto shadowProfile = context.profileScope("Shadow setup");
        const auto checkpoint = [&](std::string_view point) {
            if (point == "BeforeShadowTrace") { shadowProfile.next("Shadow trace"); }
            else if (point == "BeforeShadowDenoise") { shadowProfile.next("Shadow denoise"); }
            else if (point == "BeforeShadowFinalize") { shadowProfile.next("Shadow finalize"); }
            else { shadowProfile.end(); }
        };
        auto settings = screenSpaceShadowSettings(context.properties());
        settings.dynamicMaterialParameters = dynamicMaterialParameters_;
        settings.diagnosticCaptureRays = context.properties().value("diagnosticCaptureRays", false);
        result = shadows_.record(*device_, commands, *context.streamer(), *depth.view(), view, lights, scene->contentRevision(), scene->transformRevision(), settings, log, *context.preparedScene()->textureFeedback.samplingMetadata,
            &geometry_, stream, &profiler, accelerationStructure, checkpoint, output.texture(), output.view()).transform([&](auto value) { shadow = std::move(value); });
        shadowProfile.end();
        if (!result) {
            spdlog::error("RayTracedShadowPass: {} ({})", log, resultToString(result));
            return result;
        }
        if (shadow.rayCapture) {
            const std::array resources{
                DebugResourceBinding{.id = "shadowRays", .buffer = shadow.rayCapture,
                    .state = ResourceState::General, .layout = "ShadowRayCaptureRecord"},
                DebugResourceBinding{.id = "shadowParameters", .buffer = shadow.parameters,
                    .state = ResourceState::ShaderRead, .layout = "ScreenSpaceShadowParameters"}};
            context.debugCheckpoint("ShadowRayCapture", resources, {{"width", context.width()}, {"height", context.height()},
                {"frame", info.frameIndex}, {"sampleFrame", view.frame[0]},
                {"captureShaderSha256", shadow.captureShaderSha256}, {"ordinaryShaderSha256", shadow.ordinaryShaderSha256},
                {"queryFlags", 0}, {"queryMask", 255}});
        }

        profile.next("Publish shadow image");
        if (!shadow.wroteDirectOutput) {
            // Keep SIGMA's private output for the next history copy; publish a graph-owned snapshot.
            const std::array imports{RenderGraphTextureImport{"privateShadow", shadow.texture, shadow.shadow,
                ResourceState::ShaderRead, ResourceState::ShaderRead}};
            const std::array uses{
                RenderGraphStageUse{"privateShadow", RenderGraphResourceAccess::TextureTransferRead},
                RenderGraphStageUse{"shadow", RenderGraphResourceAccess::TextureTransferWrite}};
            const std::array stages{RenderGraphStage{"Publish shadow", uses, [&](CommandBuffer& stageCommands) -> Result<> {
                if (auto commandResult = stageCommands.copyTexture({.source = shadow.texture, .destination = output.texture(),
                    .width = context.width(), .height = context.height(), .depth = 1}); !commandResult) { return commandResult; }
                return {};
            }}};
            result = context.executeStages(stages, {}, imports);
            if (!result) { return result; }
        }
        profile.next("Publish shadow parameters");
        auto copyBatch = context.streamer()->beginCopyBatch();
        if (!copyBatch) { return std::unexpected(copyBatch.error()); }
        mapped = shadow.parameters->map();
        if (mapped == nullptr) {
            (void)context.streamer()->cancelCopyBatch(*copyBatch);
            return makeError(Error::Failure);
        }
        const StreamDataChunk chunk{mapped, sizeof(ScreenSpaceShadowParameters)};
        const auto uploaded = context.streamer()->streamBufferData({
            .dataChunks = {&chunk, 1},
            .placementAlignment = 16,
            .dstBuffer = parameters.buffer(),
            .copyBatch = *copyBatch,
        });
        shadow.parameters->unmap();
        if (!uploaded.valid()) {
            (void)context.streamer()->cancelCopyBatch(*copyBatch);
            return makeError(Error::OutOfMemory);
        }
        if (auto commandResult = context.streamer()->copyStreamedData(commands, *copyBatch); !commandResult) { return commandResult; }
        profile.next("Publish camera history");
        history_->view = view;
        history_->sceneIdentity = info.sceneIdentity;
        history_->valid = true;
        return {};
    }

private:
    struct History {
        ViewConstants view;
        uint64_t sceneIdentity = 0;
        bool valid = false;
    };
    Device* device_ = nullptr;
    ScreenSpaceShadows shadows_;
    bool dynamicMaterialParameters_ = false;
    ScenePathTraceResources geometry_;
    std::shared_ptr<History> history_;
};

} // namespace

std::unique_ptr<RenderGraphPass> createScreenSpaceShadowPass()
{
    return std::make_unique<RayTracedShadowPass>();
}

} // namespace metallic::render::builtin_pass
