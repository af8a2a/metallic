#include "Runtime/IO/Utf8Path.h"
#include "Runtime/Render/Core/MaterialCoverageShader.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "StreamLODSettings.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Profiling/NvPerf.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/Profiling/WorkControlReplay.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/GAPI/TextureFormat.h"

#include <spdlog/spdlog.h>
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/VisibilityHybridRasterizer.h"
#include "Runtime/Render/HZBSPD.h"
#include "Runtime/Render/GPUDrivenTessellation.h"
#include "Runtime/Render/ClusterLightGrid.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneLightFrustum.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <map>

namespace metallic::render::builtin_pass {
namespace {

using GPUDrivenCompileClock = std::chrono::steady_clock;

// Keep descriptor indices unchanged. Append one bit per slot for views
// returning linear samples, matching the format stamp on deferred materials.
constexpr size_t rasterRemapWords(size_t slots)
{
    return slots + (slots + 31) / 32;
}

bool supportsStreamRasterWave32(const Device& device)
{
    const auto& caps = device.capabilities();
    return caps.subgroupSize == 32 && caps.minSubgroupSize == 32 && caps.maxSubgroupSize == 32 &&
        caps.computeSubgroupBallotArithmetic;
}

struct PrivateBufferComputeStage {
    RenderGraphResourceAccess access;
    std::function<Result<>()> record;
};

// A private helper operation can still describe its local dispatch dependencies
// with the graph planner. Other inputs retain the enclosing helper's contract.
Result<> recordPrivateBufferComputeStages(CommandBuffer& commands, Buffer& buffer,
    std::span<const PrivateBufferComputeStage> stages)
{
    auto slice = buffer.slice();
    if (!slice) { return makeError(slice.error()); }
    const detail::GraphAccessResource resources[] = {{
        .type = RenderGraphResourceType::Buffer,
        .state = ResourceState::General,
        .scope = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}}};
    const detail::GraphAccessBinding bindings[] = {{.buffer = *slice}};
    std::vector<detail::GraphAccessPass> accesses;
    accesses.reserve(stages.size());
    for (const auto& stage : stages) {
        if (!stage.record || (stage.access != RenderGraphResourceAccess::BufferStorageWrite &&
            stage.access != RenderGraphResourceAccess::BufferStorageReadWrite)) {
            return makeError(Error::InvalidArgument);
        }
        accesses.push_back({.uses = {detail::declaredGraphAccess(0, stage.access, RenderGraphPassKind::Compute)}});
    }
    auto plan = detail::buildGraphAccessPlan(resources, accesses);
    if (!plan) { return makeError(plan.error()); }
    for (size_t index = 0; index < stages.size(); ++index) {
        auto result = detail::recordGraphAccessBarriers(commands, plan->passes[index], bindings);
        if (!result) { return result; }
        result = stages[index].record();
        if (!result) { return result; }
    }
    return {};
}

void logGPUDrivenCompileStage(
    std::string_view stage,
    GPUDrivenCompileClock::time_point begin)
{
    const double elapsedMilliseconds = std::chrono::duration<double, std::milli>(
        GPUDrivenCompileClock::now() - begin).count();
    spdlog::info(
        "[VisibilityBufferPass] Compile stage '{}' completed in {:.2f} ms",
        stage,
        elapsedMilliseconds);
}

constexpr uint32_t kVisibilityModeTriangle = 3;
constexpr uint32_t kVisibilityModeDepth = 4;
constexpr uint32_t kVisibilityModeCoverage = 5;
constexpr uint32_t kVisibilityModeNone = 6;
constexpr uint32_t kVisibilityModeTessellatedTriangle = 7;
constexpr uint32_t kGPUDrivenInvalidBindlessIndex =
    std::numeric_limits<uint32_t>::max();


struct GPUDrivenPreviewCullingTargets {
    std::unique_ptr<Texture> visibility;
    std::unique_ptr<TextureView> visibilityView;
    std::unique_ptr<Texture> depth;
    std::unique_ptr<TextureView> depthView;
};

struct GPUDrivenPreviewFrameSlotResources {
    std::shared_ptr<Buffer> candidateInstanceIdsBuffer;
    ResourceLease candidateInstanceIdsHandle;
    uint32_t candidateInstanceCount = 0;
    uint32_t uploadedCandidateDrawSetGeneration = 0;
    uint64_t uploadedCandidateVisibilityVersion = 0;
    uint64_t uploadedCandidateStreamMaskVersion = 0;
    bool uploadedCandidateStreamEnabled = false;
    std::unique_ptr<Buffer> paramsBuffer;
    Buffer* instanceVisibilityBuffer = nullptr;
    Buffer* visibleInstanceIdsBuffer = nullptr;
    Buffer* visibleInstanceCounterBuffer = nullptr;
    std::array<Buffer*, 2> visibleMeshletBuffers{};
    std::array<Buffer*, 2> indirectBuffers{};
    ResourceLease paramsHandle;
    ResourceLease instanceVisibilityHandle;
    ResourceLease visibleInstanceIdsHandle;
    ResourceLease visibleInstanceCounterHandle;
    std::array<ResourceLease, 2> visibleMeshletHandles;
    std::array<ResourceLease, 2> indirectHandles;
};

struct GPUDrivenPreviewFrameSlotBindings {
    std::shared_ptr<Buffer> candidateInstanceIdsBuffer;
    ResourceLease candidateInstanceIdsHandle;
    ResourceLease paramsHandle;
    ResourceLease instanceVisibilityHandle;
    ResourceLease visibleInstanceIdsHandle;
    ResourceLease visibleInstanceCounterHandle;
    std::array<ResourceLease, 2> visibleMeshletHandles;
    std::array<ResourceLease, 2> indirectHandles;
};

struct GPUDrivenPreviewBindingBundle {
    std::shared_ptr<VisibilityHybridRasterizer> hybridRasterizer;
    ResourceLease hybridQueueHandle;
    ResourceLease hybridClusterHandle;
    ResourceLease hybridPixelHandle;
    std::unique_ptr<Buffer> materialTextureRemapBuffer;
    std::unique_ptr<Buffer> tessellationBuffer;
    std::unique_ptr<Buffer> streamOwnerMaskBuffer;
    std::unique_ptr<Buffer> hzbSpdCounterBuffer;
    std::unique_ptr<Buffer> hzbSpdResetBuffer;
    ResourceLease hzbSpdCounterHandle;
    std::shared_ptr<ResourceRegistry> registry;
    GPUSceneConsumerBindings gpuSceneBindings;
    ResourceLease materialTextureRemapHandle;
    ResourceLease tessellationHandle;
    std::vector<GPUDrivenPreviewFrameSlotBindings> frameSlots;
    std::array<ResourceLease, 2> hzbHandles;
    ResourceLease depthImageHandle;
    ResourceLease visibilityImageHandle;
    ResourceLease cullingDepthImageHandle;
    std::vector<ResourceLease> materialTextureHandles;
    ResourceLease streamOwnerMaskHandle;
    ResourceLease streamDebugRecordsHandle;
    ResourceLease streamDebugGroupsHandle;
    MeshletStreamDeferredGPUResourcesView streamDebugResources;
};

struct GPUDrivenPreviewRetiredViewResources {
    std::shared_ptr<VisibilityHybridRasterizer> hybridRasterizer;
    GPUDrivenPreviewCullingTargets cullingTargets;
    std::unique_ptr<Buffer> materialTextureRemapBuffer;
    std::unique_ptr<Buffer> tessellationBuffer;
    std::unique_ptr<Buffer> streamOwnerMaskBuffer;
    std::unique_ptr<Buffer> hzbSpdCounterBuffer;
    std::unique_ptr<Buffer> hzbSpdResetBuffer;
    std::shared_ptr<ResourceRegistry> registry;
};

class VisibilityBufferPass final : public UnsafePass {
public:
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        return {.features = SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures,
            .geometry = true,
            // Semantic capture consumes the current sampling metadata in scene
            // end, so its producer must publish it before raster execution.
            .textureFeedback = properties().value("benchmarkCaptureSemanticSource", false)};
    }

    bool supportsFrameOverlap() const override
    {
        return streamEnabled_ && properties().value("compactClas", true) && streamRuntime_ &&
            streamRuntime_->sceneReady();
    }
    RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = RenderGraphSceneSource::World, .recompileOnTransform = false,
            .materialParameters = tessellationEnabled() ? MaterialParameterUpdate::Refresh : MaterialParameterUpdate::PerFrame};
    }

    ~VisibilityBufferPass() override
    {
        resetStreamIntegration();
        releaseGPUSceneSourceLease();
        if (gpuSceneSubsystem_ != nullptr && gpuSceneView_.valid()) {
            gpuSceneSubsystem_->destroyView(gpuSceneView_);
        }
    }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            GPUSceneSubsystem::kSubsystemId,
            StreamerSubsystem::kSubsystemId,
        };
        return required;
    }

    std::vector<std::string> debugCheckpoints() const override
    {
        std::vector<std::string> points{"AfterEarlyCull", "AfterLateCull", "AfterPass"};
        if (streamEnabled_) { points.insert(points.end(), {"AfterStreamEarlyCandidates", "AfterStreamEarlyClusterCull", "AfterStreamEarlyClassify", "AfterStreamEarlyBins", "AfterStreamEarlyRaster", "AfterStreamEarlyResolve",
            "AfterStreamLateCandidates", "AfterStreamLateClusterCull", "AfterStreamLateClassify", "AfterStreamLateBins", "AfterStreamLateRaster", "AfterStreamLateResolve"}); }
        if (streamEnabled_) { points.insert(points.begin(), {"BeforeStreamUpdates", "AfterStreamUpdates",
            "AfterStreamPriorityClear", "AfterStreamStateClear", "AfterStreamDemand", "AfterStreamFrontier", "AfterStreamMask", "AfterStreamPrefix", "AfterStreamEmit", "AfterStreamPrefetch", "AfterTraversal"}); }
        if (streamEnabled_ && clusterPrebinEnabled()) {
            if (boolProperty(&properties(), "softwareRasterWorkload", false)) {
                points.insert(points.end(), {"StreamEarlyWorkload", "StreamLateWorkload"});
            }
            if (hybridRasterEnabled()) {
                points.insert(points.end(), {"BeforeStreamEarlySoftware", "BeforeStreamLateSoftware"});
            }
        }
        return points;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        RenderPassReflection reflection;
        // Initialization applies to successful invocations. The executor keeps
        // scene-dependent outputs out of aliases because streaming can skip them.
        reflection.addAccelerationStructureOutput("accelerationStructure", "Stream TLAS for ray-query consumers")
            .buildWrite().setOptional();
        reflection.addTextureOutput("color", "Optional visibility-buffer diagnostic display (no material shading)")
            .transient(RenderGraphInitialization::Clear)
            .format = Format::RGBA8Unorm;
        RenderGraphField& visibility = reflection.addTextureOutput(
            "visibility",
            "Hybrid hardware / software visibility buffer");
        visibility.colorWrite().transient(RenderGraphInitialization::Clear);
        visibility.format = Format::R32Uint;
        visibility.stageAccess(RenderGraphResourceAccess::TextureSampleRead, RenderGraphPassKind::Raster);
        RenderGraphField& depth = reflection.addTextureOutput(
            "depth",
            "Visibility pass depth and HZB source");
        depth.depthStencilWrite().transient(RenderGraphInitialization::Clear);
        depth.stageAccess(RenderGraphResourceAccess::TextureSampleRead)
            .stageAccess(RenderGraphResourceAccess::TextureSampleRead, RenderGraphPassKind::Raster);
        auto& domain = reflection.addTextureOutput("domain", "Displaced domain barycentrics and geometric normal");
        domain.colorWrite();
        // Active attachments are cleared by the first raster, including empty
        // empty geometry. The inactive dummy domain is never initialized.
        if (tessellationEnabled()) { domain.transient(RenderGraphInitialization::Clear); }
        // Inactive consumers are gated by rasterInfo; keep the graph port cheap
        // without changing the viewport extent shared by this pass's outputs.
        domain.format = tessellationEnabled() ? Format::RGBA32Sfloat : Format::R8Unorm;
        domain.usage = domain.usage | TextureUsageBits::Sampled;
        if (oitAlphaBlendEnabled()) {
            const uint64_t pixelCount = uint64_t(std::max(context.width, 1u)) * std::max(context.height, 1u);
            const uint64_t oitBudget = oitNodeBudget();
            reflection.addBufferOutput("oitHead", "ALPHA_BLEND OIT allocator counter [0] + per-pixel linked-list heads [1..W*H]")
                .buffer((pixelCount + 1ull) * sizeof(uint32_t), sizeof(uint32_t))
                .storageReadWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            reflection.addBufferOutput("oitNodes", "ALPHA_BLEND OIT per-pixel linked-list fragment nodes (16 B/node)")
                .buffer(oitBudget * 16ull, 16u)
                .storageReadWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
        }
        if (toonFeatureOverlayEnabled()) {
            auto& overlayVis = reflection.addTextureOutput(
                "toonOverlayVisibility", "Nearest eye/eyebrow/eyelash visibility ID for stylized see-through behind bangs");
            overlayVis.colorWrite().transient(RenderGraphInitialization::Clear);
            overlayVis.format = Format::R32Uint;
            overlayVis.usage = overlayVis.usage | TextureUsageBits::Sampled;
            auto& overlayDepth = reflection.addTextureOutput(
                "toonOverlayDepth", "Reversed-Z depth of nearest toon overlay feature");
            overlayDepth.depthStencilWrite().transient(RenderGraphInitialization::Clear);
            overlayDepth.format = Format::D32Sfloat;
            overlayDepth.usage = overlayDepth.usage | TextureUsageBits::Sampled;
        }
        auto& rasterInfo = reflection.addBufferOutput("rasterInfo", "Raster camera and GPUScene identity")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
        rasterInfo.memoryLocation = MemoryLocation::HostUpload;
        return reflection;
    }

    Result<> declareResourceRequests(
        const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder,
        std::string&) override
    {
        GPUDrivenPreviewGPUParams camera{};
        buildParams(
            context.width(),
            context.height(),
            context.properties(),
            drawBounds_,
            instanceCount_,
            hzbMipCount_,
            frameIndex_,
            hzbValid_,
            nullptr,
            camera);
        if (const ViewConstants* view = context.viewConstants()) {
            camera.culling = view->current;
            camera.render = view->current;
        }
        builder.publishOutputObserver(
            "rasterInfo",
            {double(camera.render.eye[0]), double(camera.render.eye[1]), double(camera.render.eye[2])});
        return {};
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        std::vector<RenderGraphRuntimeSetting> settings{
            runtimeEnumSetting(
                "visualization",
                "Visualization",
                "meshlet",
                {{"Meshlet ID", "meshlet"},
                 {"Triangle ID", "triangle"},
                 {"Tessellated Triangle ID", "tessellatedTriangle"},
                 {"Depth", "depth"},
                 {"Coverage", "coverage"},
                 {"LOD Level", "lod"},
                 {"Off (VBuffer Only)", "none"}}),
            runtimeBoolSetting("shadedDebugColors", "Shaded ID Colors", true),
            runtimeBoolSetting("hybridRaster", "Hybrid Software Rasterization", true),
            runtimeBoolSetting("clusterPrebin", "Cluster Prebinning", true),
            runtimeBoolSetting("asyncSoftwareRaster", "Async Software Rasterization", true),
            {.key = "AsyncComputePreferred", .label = "Async RTAS Build",
                .type = RenderGraphRuntimeSettingType::Bool, .defaultValue = true, .rebuildGraph = true},
            {.key = "asyncFeedbackReadback", .label = "Async Meshlet Feedback Readback",
                .type = RenderGraphRuntimeSettingType::Bool, .defaultValue = false, .rebuildGraph = true},
            runtimeBoolSetting("asyncLateRaster", "Async Late Software Rasterization", false),
            runtimeFloatSetting("softwareRasterMaxPixels", "Software Triangle Size (px)", 8.0f, 1.0f, 32.0f),
            runtimeBoolSetting("softwareRasterSharedScreenVertices", "Shared SW Screen Vertices", true),
            runtimeBoolSetting("softwareRasterWorkBins", "Local SW Work Bins", false),
            runtimeBoolSetting("autoLod", "Auto Meshlet LOD", autoLodFromProperties(properties())),
            runtimeFloatSetting("lodPixelError", "LOD Error (display px)", 1.5f, 0.05f, 16.0f),
            runtimeFloatSetting("lodBias", "LOD Bias", 0.0f, -4.0f, 4.0f),
            runtimeIntSetting("lodLevel", "Manual LOD (Auto Off)", static_cast<int32_t>(lodLevelFromProperties(properties())), 0, 31),
            runtimeBoolSetting("instanceFrustumCull", "Instance Frustum Cull", true),
            runtimeBoolSetting("instanceHzbCull", "Instance HZB Cull", true),
            runtimeBoolSetting("meshletFrustumCull", "Meshlet Sphere / Frustum Cull", true),
            runtimeBoolSetting("meshletNormalConeCull", "Meshlet Normal Cone Cull", true),
            runtimeBoolSetting("meshletHzbCull", "Meshlet Two-Pass HZB Cull", true),
            runtimeBoolSetting("hzbSpd", "SPD HZB Generation", true),
            runtimeBoolSetting("hzbSpdWaveOps", "SPD Wave Operations", true),
            runtimeBoolSetting("freezeCullingCamera", "Freeze Culling Camera", false),
            runtimeBoolSetting("temporalJitter", "DLSS Temporal Jitter", false, true),
        };
        auto oitAlphaBlend = runtimeBoolSetting("oitAlphaBlend", "Analytical PPLL OIT for ALPHA_BLEND", false, true);
        oitAlphaBlend.rebuildGraph = true;
        settings.push_back(std::move(oitAlphaBlend));
        auto toonFeatureOverlay = runtimeBoolSetting("toonFeatureOverlay", "Toon Eye/Eyebrow/Eyelash Overlay Capture", false, true);
        toonFeatureOverlay.rebuildGraph = true;
        settings.push_back(std::move(toonFeatureOverlay));
        auto tessellation = runtimeBoolSetting("tessellation", "Material Displacement Tessellation", false, true);
        auto edgePixels = runtimeFloatSetting("tessellationEdgePixels", "Tessellation Edge (render px)", 8.0f, 1.0f, 256.0f, true);
        auto factor = runtimeIntSetting("tessellationMaxFactor", "Tessellation Leaf Edge Factor", 4, 1, 8, true);
        auto splitDepth = runtimeIntSetting("tessellationMaxSplitDepth", "Tessellation Split Depth", 2, 0, 3, true);
        auto adaptiveSplit = runtimeBoolSetting("adaptivePatchSplit", "GPU Recursive Patch Split Queue", false, true);
        auto adaptiveRaster = runtimeBoolSetting("adaptivePatchRaster", "GPU Adaptive Micropoly SW/HW Raster", false, true);
        auto adaptiveTwoPass = runtimeBoolSetting("adaptivePatchTwoPassHzb", "Adaptive Patch 2-Pass Late HZB Recovery", false, true);
        auto adaptiveDepth = runtimeIntSetting("adaptivePatchMaxSplitDepth", "Adaptive Patch Split Depth", 5, 0, 8, true);
        auto adaptiveFrustum = runtimeBoolSetting("adaptivePatchEnableFrustumCull", "Adaptive Patch Frustum Cull", true, true);
        auto adaptiveHzb = runtimeBoolSetting("adaptivePatchEnableHzbCull", "Adaptive Patch HZB Cull", true, true);
        auto adaptiveCone = runtimeBoolSetting("adaptivePatchApplyConeBounds", "Adaptive Patch Cone Bounds", true, true);
        auto adaptiveSwPx = runtimeFloatSetting("adaptivePatchSoftwareMaxPixels", "Adaptive Patch SW Dice Max (px)", 32.0f, 1.0f, 1024.0f, true);
        tessellation.rebuildGraph = true;
        for (const auto* setting : {&tessellation, &edgePixels, &factor, &splitDepth,
             &adaptiveSplit, &adaptiveRaster, &adaptiveTwoPass, &adaptiveDepth, &adaptiveFrustum, &adaptiveHzb, &adaptiveCone, &adaptiveSwPx}) {
            settings.push_back(*setting);
        }
        for (auto setting : {
                 runtimeBoolSetting("predictivePrefetch", "Predictive Geometry Prefetch", true),
                 runtimeBoolSetting("adaptivePageRetention", "Adaptive Page Retention", true),
                 runtimeBoolSetting("enableLodTransitionTelemetry", "LOD Transition Diagnostics (Extra GPU Memory)", false)}) {
            setting.rebuildGraph = true;
            settings.push_back(std::move(setting));
        }
        if (properties().value("enableClusterRtx", false)) { appendStreamRayLODRuntimeSettings(settings); }
        appendCameraRuntimeSettings(
            settings,
            std::array<float, 3>{0.0f, 2.0f, 8.0f},
            std::array<float, 3>{0.0f, 1.0f, 0.0f},
            60.0f);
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
        // Resource-only graph rebuilds may hand off a path-resolved fallback
        // scene to the asynchronously loaded editor document. Recheck the source
        // lease, identity and geometry revisions before publishing rasterInfo.
        // compile() keeps scene resources and streaming progress across viewport
        // resizes; execute() updates screen resources at the actual render extent.
        return streamVisibilityPipeline_ != nullptr ? compile(context, log) : Result<>{};
    }
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        // Slang 2026.1.2 lowers fragment SV_PrimitiveID to the SPIR-V Geometry
        // capability even when it is sourced by a mesh shader primitive output.
        const DeviceCapabilities& capabilities = context.device->capabilities();
        if (!capabilities.taskShader ||
            !capabilities.meshShader ||
            !capabilities.geometryShader ||
            !capabilities.bindlessDescriptorHeap) {
            log = "VisibilityBufferPass requires taskShader, meshShader, geometryShader, and bindlessDescriptorHeap capabilities";
            return makeError(Error::Unsupported);
        }
        amplificationWaveOps_ = capabilities.taskShaderSubgroupBallot &&
            (!tessellationEnabled() || capabilities.computeSubgroupBallotArithmetic);
        amplificationWave32_ =
            amplificationWaveOps_ &&
            capabilities.subgroupSizeControl &&
            capabilities.computeFullSubgroups &&
            capabilities.taskShaderSubgroupSizeControl &&
            capabilities.minSubgroupSize <=
                kGPUDrivenPreviewAmplificationGroupSize &&
            capabilities.maxSubgroupSize >=
                kGPUDrivenPreviewAmplificationGroupSize;
        spdlog::info(
            "[VisibilityBufferPass] Amplification subgroup mode={} native={} range={}..{}",
            amplificationWave32_
                ? "required Wave32"
                : (amplificationWaveOps_
                    ? "wave-aggregated variable subgroup"
                    : "groupshared atomic fallback"),
            capabilities.subgroupSize,
            capabilities.minSubgroupSize,
            capabilities.maxSubgroupSize);
        GPUSceneSubsystem* gpuSceneSubsystem = context.subsystem<GPUSceneSubsystem>();
        if (gpuSceneSubsystem == nullptr) {
            log = "VisibilityBufferPass requires GPUSceneSubsystem";
            return makeError(Error::InvalidArgument);
        }
        if (gpuSceneSubsystem_ != gpuSceneSubsystem) {
            releaseGPUSceneSourceLease();
            if (gpuSceneSubsystem_ != nullptr && gpuSceneView_.valid()) {
                gpuSceneSubsystem_->destroyView(gpuSceneView_);
            }
            gpuSceneSubsystem_ = gpuSceneSubsystem;
            gpuSceneView_ = {};
            gpuSceneSource_ = nullptr;
            compiledScene_ = nullptr;
        }
        const uint32_t requestedFrameSlotCount = std::max(
            gpuSceneSubsystem_->frameSlotCount(),
            1u);
        if (gpuSceneView_.valid() &&
            frameSlotCount_ != 0 &&
            frameSlotCount_ != requestedFrameSlotCount) {
            gpuSceneSubsystem_->destroyView(gpuSceneView_);
            gpuSceneView_ = {};
        }
        if (!gpuSceneView_.valid()) {
            auto view = gpuSceneSubsystem_->createView(GPUSceneViewDesc{
                .frameSlotCount = requestedFrameSlotCount,
            }, log);
            if (!view) { return makeError(view.error()); }
            gpuSceneView_ = *view;
        }
        device_ = context.device;
        const scene::Scene* runtimeScene = runtimeSceneForPath(
            context.runtimeScene,
            scenePathFromProperties(properties()));
        preparedScene_ = context.preparedScene;
        if (!preparedScene_ || !preparedScene_->geometry) { return makeError(Error::InvalidArgument); }
        const bool requestedStreamEnabled = bool(preparedScene_->geometry);
        const auto& requestedStreamAssetPath = preparedScene_->streamAssetPath;
        if (gpuSceneSource_ != runtimeScene) {
            releaseGPUSceneSourceLease();
            gpuSceneSource_ = runtimeScene;
            if (gpuSceneSource_ != nullptr) {
                Result<> leaseResult = gpuSceneSubsystem_->acquireSourceOverride(gpuSceneSource_, log).transform([&](auto value) { gpuSceneSourceToken_ = std::move(value); });
                if (!leaseResult) {
                    gpuSceneSource_ = nullptr;
                    return leaseResult;
                }
            }
        }
        const uint64_t runtimeResourceIdentity = runtimeScene != nullptr
            ? runtimeScene->resourceIdentity()
            : 0;
        const uint64_t runtimeRevision = runtimeScene != nullptr ? runtimeScene->transformRevision() : 0;
        const uint64_t runtimeLifetimeRevision = runtimeScene != nullptr
            ? runtimeScene->sceneGraph().lifetimeRevision()
            : 0;
        const uint64_t runtimeStructuralRevision = runtimeScene != nullptr
            ? runtimeScene->sceneGraph().structuralRevision()
            : 0;
        const uint64_t runtimeContentRevision = runtimeScene != nullptr
            ? runtimeScene->sceneGraph().contentRevision()
            : 0;
        if (!preparedScene_->snapshot || !preparedScene_->snapshot->pathTraceResources) {
            return makeError(Error::InvalidArgument);
        }
        const auto coveragePrograms = preparedScene_->snapshot->pathTraceResources->materialBinding()->values();
        const uint64_t coverageKey = materialCoverageShaderKey(coveragePrograms.get());
        if (!prepareMaterialCoverageShader(coveragePrograms.get(), coverageShaderOptions_, log)) {
            return makeError(Error::Failure);
        }
        // Graph dimensions are display dimensions and can differ from the DLSS
        // render extent in frameWidth_/frameHeight_. Neither a layout resize nor
        // a resource-only rebuild should reopen the asset and discard residency.
        // ensureFrameResources() resizes the raster/HZB resources in execute().
        // Material revisions are consumed by syncRuntimeGeometry/GPUScene. They
        // must not reopen Streamer and discard the currently resident safe cut.
        if (streamVisibilityPipeline_ != nullptr &&
            streamEnabled_ &&
            compiledTessellationKey_ == tessellationKey() &&
            compiledOitAlphaBlend_ == oitAlphaBlendEnabled() &&
            compiledToonFeatureOverlay_ == toonFeatureOverlayEnabled() &&
            compiledTextureMaxDimension_ == properties().value("materialTextureMaxDimension", 512) &&
            compiledTextureBudgetMiB_ == properties().value("materialTextureBudgetMiB", 2048) &&
            compiledTextureRefineDimension_ == properties().value("materialTextureRefineDimension", 512) &&
            compiledTextureColdFrames_ == properties().value("materialTextureColdFrames", 180) &&
            compiledTextureMaskMaxDimension_ == properties().value("materialTextureMaskMaxDimension", 0) &&
            compiledScene_ == runtimeScene &&
            sceneResourceIdentity_ == runtimeResourceIdentity &&
            sceneLifetimeRevision_ == runtimeLifetimeRevision &&
            sceneStructuralRevision_ == runtimeStructuralRevision &&
            sceneContentRevision_ == runtimeContentRevision &&
            frameSlotResources_.size() == requestedFrameSlotCount &&
            streamEnabled_ == requestedStreamEnabled &&
            streamRuntime_ == preparedScene_->geometry &&
            (!requestedStreamEnabled ||
                (compiledStreamAssetPath_ == requestedStreamAssetPath &&
                    compiledStreamSourcePath_ == preparedScene_->streamSourcePath))) {
            if (compiledCoverageKey_ != coverageKey) {
                // A Coverage-only edit replaces the raster shaders without resetting
                // the stream runtime or discarding its resident geometry.
                auto result = createPipelines(*context.device, log);
                if (!result) { return result; }
                compiledCoverageKey_ = coverageKey;
            }
            return {};
        }

        auto compileStageBegin = GPUDrivenCompileClock::now();
        if (!runtimeScene || !runtimeScene->bounds().valid) {
            log = "VisibilityBufferPass requires scene metadata and bounds";
            return makeError(Error::InvalidArgument);
        }
        drawBounds_ = runtimeScene->bounds();
        instanceCount_ = static_cast<uint32_t>(runtimeScene->renderNodes().size());
        if (requestedStreamEnabled) {
            resetStreamIntegration();
            streamRuntime_ = preparedScene_->geometry;
            streamEnabled_ = true;
            compiledStreamAssetPath_ = requestedStreamAssetPath;
            compiledStreamSourcePath_ = preparedScene_->streamSourcePath;
        } else {
            resetStreamIntegration();
        }
        compileStageBegin = GPUDrivenCompileClock::now();
        if (!preparedScene_->snapshot) { return makeError(Error::InvalidArgument); }
        sharedTextureResources_ = preparedScene_->snapshot->pathTraceResources;
        Result<> result = prepareAlphaTestResources(
            *context.device,
            *runtimeScene,
            log);
        if (!result) {
            return result;
        }
        logGPUDrivenCompileStage("alpha-test resources", compileStageBegin);
        materialCount_ = static_cast<uint32_t>(std::max<size_t>(runtimeScene->materials().size(), 1u));
        materialTextureCount_ = materialCount_ * kGPUSceneMaterialTextureSlotCount;

        if (!streamEnabled_ || instanceCount_ == 0) {
            log = "VisibilityBufferPass found no streamed instances";
            return makeError(Error::Failure);
        }
        streamOwnerMask_.assign(std::max(instanceCount_, 1u), 0u);
        streamOwnerMaskRevision_ = 0;
        ++streamOwnerMaskVersion_;
        uploadedStreamOwnerMaskVersion_ = 0;
        cachedCandidateValid_ = false;
        if (streamEnabled_ && !visibilityRecordRangeFitsId(
                0u,
                streamRuntime_->visibleClusterCapacity())) {
            log = "VisibilityBufferPass stream records exceed the visibility ID range";
            return makeError(Error::InvalidArgument);
        }

        frameWidth_ = std::max(context.width, 1u);
        frameHeight_ = std::max(context.height, 1u);
        hzbMipCount_ = computeHzbMipCount(frameWidth_, frameHeight_);
        hzbElementCount_ = computeHzbElementCount(frameWidth_, frameHeight_, hzbMipCount_);
        frameIndex_ = 0;
        invalidateHzbHistory();
        adaptivePatchPrevHzbPopulated_ = false;
        previousCameraValid_ = false;
        cullingTargetsInitialized_ = std::make_shared<bool>(false);
        freezeCullingCamera_ = false;
        frozenCullingCameraValid_ = false;
        frameSlotCount_ = requestedFrameSlotCount;
        activeFrameSlot_ = 0;
        frameSlotResources_.clear();
        frameSlotResources_.resize(frameSlotCount_);

        GPUDrivenPreviewGPUParams params;
        buildParams(
            context.width,
            context.height,
            properties(),
            drawBounds_,
            instanceCount_,
            hzbMipCount_,
            frameIndex_,
            false,
            nullptr,
            params);

        compileStageBegin = GPUDrivenCompileClock::now();
        for (uint32_t frameSlot = 0; frameSlot < frameSlotCount_; ++frameSlot) {
            result = uploadStorageBuffer(
                *context.device,
                &params,
                sizeof(params),
                frameSlotResources_[frameSlot].paramsBuffer,
                log,
                "VisibilityBufferPass frame-slot params");
            if (!result) {
                return result;
            }
        }
        result = ensureGPUSceneViewResources(frameWidth_, frameHeight_, log);
        if (!result) {
            return result;
        }
        result = createCullingTargets(
            *context.device,
            frameWidth_,
            frameHeight_,
            cullingTargets_,
            log);
        if (!result) {
            return result;
        }

        const bool willUseHybridRaster =
            device_->capabilities().shaderBufferInt64Atomics &&
            device_->capabilities().subPixelPrecisionBits >= 1 &&
            device_->capabilities().subPixelPrecisionBits <= 8;
        GPUDrivenPreviewBindingBundle initialBindings;
        Result<> bundleResult;
        std::string bundleLog;
        auto* inheritedDependencyTracker = ScopedShaderDependencyCapture::current();
        const auto* inheritedPreparedShaders = ScopedPreparedHotReloadShaders::current();
        {
            std::jthread bundleThread([&] {
                ScopedPreparedHotReloadShaders preparedScope(inheritedPreparedShaders);
                ScopedShaderDependencyCapture dependencyScope(inheritedDependencyTracker);
                bundleResult = createBindingBundle(
                    *cullingTargets_.depthView,
                    false,
                    initialBindings,
                    bundleLog);
            });
            result = createPipelines(*context.device, log, willUseHybridRaster);
        }
        if (!bundleLog.empty()) { log += bundleLog; }
        if (!bundleResult) {
            return bundleResult;
        }
        if (!result) {
            return result;
        }
        installBindingBundle(std::move(initialBindings));
        logGPUDrivenCompileStage("GPU resources, shaders and compute pipelines", compileStageBegin);
        compileStageBegin = GPUDrivenCompileClock::now();
        result = ShaderRegistry::instance().getGraphicsPipeline(*context.device, GraphicsPipelineDesc{
            .vertexShader = {compositeVertexShader_.get()},
            .fragmentShader = {compositeFragmentShader_.get()},
            .colorFormats = {Format::RGBA8Unorm}, .colorAttachmentCount = 1,
            .topology = PrimitiveTopology::TriangleList,
            .usesBindlessHeap = true,
        }).transform([&](auto rhiValue) { compositePipeline_ = std::move(rhiValue); });
        if (!result || compositePipeline_ == nullptr) {
            log += resultMessage("createGraphicsPipeline(VisibilityBufferPass composite)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        logGPUDrivenCompileStage("graphics pipelines", compileStageBegin);

        compiledTessellationKey_ = tessellationKey();
        compiledOitAlphaBlend_ = oitAlphaBlendEnabled();
        compiledToonFeatureOverlay_ = toonFeatureOverlayEnabled();
        compiledCoverageKey_ = coverageKey;
        compiledTextureMaxDimension_ = properties().value("materialTextureMaxDimension", 512);
        compiledTextureBudgetMiB_ = properties().value("materialTextureBudgetMiB", 2048);
        compiledTextureRefineDimension_ = properties().value("materialTextureRefineDimension", 512);
        compiledTextureColdFrames_ = properties().value("materialTextureColdFrames", 180);
        compiledTextureMaskMaxDimension_ = properties().value("materialTextureMaskMaxDimension", 0);
        sceneResourceIdentity_ = runtimeResourceIdentity;
        sceneRevision_ = runtimeRevision;
        sceneVisibilityRevision_ = runtimeScene != nullptr ? runtimeScene->visibilityRevision() : 0;
        sceneLifetimeRevision_ = runtimeLifetimeRevision;
        sceneStructuralRevision_ = runtimeStructuralRevision;
        sceneContentRevision_ = runtimeContentRevision;
        sceneMaterialRevision_ = runtimeScene != nullptr ? runtimeScene->materialRevision() : 0;
        compiledScene_ = runtimeScene;
        observedReprojectionInvalidationRevision_ = 0;
        previousParams_ = params;
        debugColorCleared_ = false;
        clearedDebugColorTexture_ = nullptr;
        clearedDebugColorWidth_ = 0;
        clearedDebugColorHeight_ = 0;
        return {};
    }

    Result<> prepareExecution(RenderGraphExecutionContext& context) override
    {
        auto profile = context.profileScope("Visibility prepare");
        const bool profilePrepare = context.properties().value("benchmarkPrepareProfile", false);
        CPUProfileRecorder prepareRecorder;
        prepareRecorder.threadDiagnostics = context.properties().value("benchmarkCPUThreadDiagnostics", false);
        CPUProfileScope preparePhase(profilePrepare ? &prepareRecorder : nullptr, "Visibility geometry sync");
        CPUProfileScope* prepareWork = profilePrepare ? &preparePhase : nullptr;
        preparedBindings_.reset();
        if (const auto* prepared = context.preparedScene(); prepared && prepared->snapshot) {
            sharedTextureResources_ = prepared->snapshot->pathTraceResources;
        }
        Result<> syncResult = syncRuntimeGeometry(profilePrepare ? &prepareRecorder : nullptr);
        if (!syncResult) {
            return syncResult;
        }
        GPUSceneSubsystem* gpuSceneSubsystem = context.subsystem<GPUSceneSubsystem>();
        if (gpuSceneSubsystem == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        if (gpuSceneSubsystem != gpuSceneSubsystem_ || !gpuSceneView_.valid()) {
            return makeError(Error::InvalidArgument);
        }
        TextureHandle color = context.outputTexture("color");
        TextureHandle visibility = context.outputTexture("visibility");
        TextureHandle depth = context.outputTexture("depth");
        if (!color.valid() ||
            !visibility.valid() ||
            !depth.valid() ||
            registry_ == nullptr ||
            streamVisibilityPipeline_ == nullptr ||
            compositePipeline_ == nullptr ||
            cullingTargets_.visibilityView == nullptr ||
            cullingTargets_.depthView == nullptr ||
            !streamEnabled_ ||
            (streamEnabled_ &&
                (context.streamer() == nullptr ||
                    !(streamRuntime_ && streamRuntime_->ready()) ||
                    streamVisibilityPipeline_ == nullptr ||
                    streamCullResetPipeline_ == nullptr ||
                    streamInstanceCullPipeline_ == nullptr))) {
            return makeError(Error::InvalidArgument);
        }

        std::string gpuSceneLog;
        preparePhase.next("Visibility raster state sync");
        Result<> result = syncGPUSceneRasterState(
            *gpuSceneSubsystem,
            gpuSceneLog, prepareWork);
        if (!result) {
            spdlog::error("[VisibilityBufferPass] {}", gpuSceneLog);
            return result;
        }
        preparePhase.next("Visibility frame resources");
        result = ensureFrameResources(
            context.width(),
            context.height(),
            context.subsystems());
        if (!result) {
            return result;
        }
        const uint32_t frameSlot = gpuSceneSubsystem->currentFrameSlot();
        if (frameSlot >= frameSlotResources_.size()) {
            return makeError(Error::InvalidArgument);
        }
        activeFrameSlot_ = frameSlot;
        if (streamEnabled_) {
            const auto* prepared = context.preparedScene();
            if (!prepared) { return makeError(Error::InvalidArgument); }
            const bool revisionMatches = prepared->geometryOwnerMaskRevision != 0 &&
                streamOwnerMaskRevision_ == prepared->geometryOwnerMaskRevision &&
                streamOwnerMask_.size() == prepared->geometryOwnerMask.size();
            const bool maskChanged = !revisionMatches && (
                streamOwnerMask_.size() != prepared->geometryOwnerMask.size() ||
                (!streamOwnerMask_.empty() &&
                    std::memcmp(streamOwnerMask_.data(), prepared->geometryOwnerMask.data(),
                        streamOwnerMask_.size() * sizeof(uint32_t)) != 0));
            if (maskChanged) {
                streamOwnerMask_ = prepared->geometryOwnerMask;
                ++streamOwnerMaskVersion_;
                cachedCandidateValid_ = false;
            }
            streamOwnerMaskRevision_ = prepared->geometryOwnerMaskRevision;
            streamMappedInstanceCount_ = prepared->mappedInstanceCount;
            // Both producer families must select the same HZB history index.
            frameIndex_ = streamRuntime_->frameIndex();
        }
        bool cameraCut = false;
        if (HistoryResourceManager* historyResources = context.historyResources()) {
            // CameraMotion and pure lighting changes do not move or replace
            // geometry, so the previous camera still projects into the previous
            // HZB. Only geometry changes or discontinuities invalidate it.
            const uint64_t invalidationRevision =
                historyResources->geometryReprojectionInvalidationRevision();
            cameraCut = observedReprojectionInvalidationRevision_ != 0 &&
                observedReprojectionInvalidationRevision_ != invalidationRevision;
            observedReprojectionInvalidationRevision_ = invalidationRevision;
        }
        preparePhase.next("Visibility view prepare");
        result = prepareGPUSceneView(*gpuSceneSubsystem, cameraCut, context.properties(), context.viewConstants(), prepareWork);
        if (!result) {
            return result;
        }
        if (context.subsystems() == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        preparePhase.next("Visibility bindings validation");
        gpuSceneLog.clear();
        result = ensureGPUSceneBindings(
            *gpuSceneSubsystem,
            *context.subsystems(),
            gpuSceneLog);
        if (!result) {
            spdlog::error("[VisibilityBufferPass] {}", gpuSceneLog);
            return result;
        }
        preparePhase.next("Visibility candidate upload");
        // prepareView filters scene visibility while retaining stable GPUScene IDs.
        // Cache the filtered non-streamed list across frames while GPUScene visibility
        // and stream ownership remain unchanged.
        const auto* visibleDrawSet = gpuSceneSubsystem->visibleDrawSet(gpuSceneView_, activeFrameSlot_);
        const auto& candidates = visibleDrawSet->instances;
        const uint32_t visibleGeneration = visibleDrawSet->stats.sourceDrawSetGeneration;
        const uint64_t visibleVersion = visibleDrawSet->stats.visibilityVersion;
        if (!cachedCandidateValid_ ||
            visibleVersion == 0u ||
            cachedCandidateDrawSetGeneration_ != visibleGeneration ||
            cachedCandidateVisibilityVersion_ != visibleVersion ||
            cachedCandidateStreamMaskVersion_ != streamOwnerMaskVersion_ ||
            cachedCandidateStreamEnabled_ != streamEnabled_) {
            cachedCandidateIds_.clear();
            cachedCandidateIds_.reserve(candidates.size());
            for (GPUSceneInstanceId id : candidates) {
                if (streamEnabled_ && id.index < streamOwnerMask_.size() && streamOwnerMask_[id.index] != 0u) {
                    continue;
                }
                cachedCandidateIds_.push_back(id.index);
            }
            cachedCandidateDrawSetGeneration_ = visibleGeneration;
            cachedCandidateVisibilityVersion_ = visibleVersion;
            cachedCandidateStreamMaskVersion_ = streamOwnerMaskVersion_;
            cachedCandidateStreamEnabled_ = streamEnabled_;
            cachedCandidateValid_ = visibleVersion != 0u;
        }
        auto& candidateSlot = activeFrameResources();
        candidateSlot.candidateInstanceCount = static_cast<uint32_t>(cachedCandidateIds_.size());
        preparePhase.work("candidateInstances", cachedCandidateIds_.size());
        preparePhase.work("uploadBytes", cachedCandidateIds_.size() * sizeof(uint32_t));
        if (!cachedCandidateIds_.empty()) {
            const bool uploadNeeded = visibleVersion == 0u ||
                candidateSlot.uploadedCandidateDrawSetGeneration != visibleGeneration ||
                candidateSlot.uploadedCandidateVisibilityVersion != visibleVersion ||
                candidateSlot.uploadedCandidateStreamMaskVersion != streamOwnerMaskVersion_ ||
                candidateSlot.uploadedCandidateStreamEnabled != streamEnabled_;
            if (uploadNeeded) {
                result = updateHostStorageBuffer(*candidateSlot.candidateInstanceIdsBuffer,
                    cachedCandidateIds_.data(), cachedCandidateIds_.size() * sizeof(uint32_t));
                if (!result) { return result; }
                candidateSlot.uploadedCandidateDrawSetGeneration = visibleGeneration;
                candidateSlot.uploadedCandidateVisibilityVersion = visibleVersion;
                candidateSlot.uploadedCandidateStreamMaskVersion = streamOwnerMaskVersion_;
                candidateSlot.uploadedCandidateStreamEnabled = streamEnabled_;
            }
        }
        preparePhase.next("Visibility raster input bindings");
        // Streaming can render geometry before its material snapshot is ready.
        coverageBinding_ = sharedTextureResources_ ? sharedTextureResources_->materialBinding() : nullptr;
        coverageHandle_ = {};
        if (coverageBinding_ && coverageBinding_->valueBuffer()) {
            result = registry_->storageBuffer(*coverageBinding_->valueBuffer()).transform([&](auto value) { coverageHandle_ = std::move(value); });
            if (!result) { return result; }
        }
        result = registry_->sampledImage(*depth.view(), TextureLayout::ShaderRead).transform([&](auto value) { depthImageHandle_ = std::move(value); });
        if (result) { result = registry_->sampledImage(*visibility.view(), TextureLayout::ShaderRead).transform([&](auto value) { visibilityImageHandle_ = std::move(value); }); }
        std::shared_ptr<PreparedBindings> bindings;
        // Includes task dispatch/join, unlike the existing two task-body samples.
        preparePhase.next("Visibility frame packet inclusive");
        preparePhase.work("joinedTasks", 2);
        preparePhase.work("instanceCount", instanceCount_);
        preparePhase.work("materialCount", materialCount_);
        if (result) { result = prepareFrame(context, bindings); }
        if (!result) { return result; }
        preparePhase.next("Visibility raster metadata upload");
        const auto rasterInfo = context.outputBuffer("rasterInfo");
        if (!rasterInfo.valid()) { return makeError(Error::InvalidArgument); }
        VisibilityBufferFrameInfo info;
        applyViewCamera(previousParams_.render, info);
        info.width = context.width();
        info.height = context.height();
        info.sceneIdentity = sceneResourceIdentity_;
        info.reserved = tessellationEnabled() ? 1u : 0u;
        info.lightGridViewIndex = gpuSceneView_.index;
        info.lightGridViewGeneration = gpuSceneView_.generation;
        info.lightGridFrameSlot = activeFrameSlot_;
        info.temporalJitter = boolProperty(&context.properties(), "temporalJitter", false) ? 1u : 0u;
        info.jitter[0] = previousParams_.render.eye[3];
        info.jitter[1] = previousParams_.render.center[3];
        info.frameIndex = context.frameIndex();
        auto rasterProperties = context.properties();
        // The actual camera is published above. Normal camera motion must not
        // masquerade as a change to geometry/LOD/displacement configuration.
        rasterProperties.erase("camera");
        if (rasterSettingsRevision_ == 0 || rasterHistoryProperties_ != rasterProperties) {
            rasterHistoryProperties_ = std::move(rasterProperties);
            ++rasterSettingsRevision_;
        }
        info.rasterSettingsRevision = rasterSettingsRevision_;
        void* mappedInfo = rasterInfo.buffer()->map();
        if (mappedInfo == nullptr) { return makeError(Error::Failure); }
        std::memcpy(mappedInfo, &info, sizeof(info));
        rasterInfo.buffer()->flush({0, sizeof(info)});
        rasterInfo.buffer()->unmap();
        preparePhase.next("Visibility stream view bindings");
        if (streamEnabled_) {
            const auto oitHead = oitAlphaBlendEnabled() ? context.outputBuffer("oitHead") : BufferHandle{};
            const auto oitNodes = oitAlphaBlendEnabled() ? context.outputBuffer("oitNodes") : BufferHandle{};
            result = bindStreamViewResources(
                *gpuSceneSubsystem,
                visibility,
                depth,
                context.viewConstantsBuffer(),
                oitHead,
                oitNodes,
                splitHardwareBinsEnabled(context.debugEnabled()));
            if (!result) {
                return result;
            }
        }
        for (const auto& lease : {streamWorkloadHandle_, streamHybridClusterHandle_, streamHybridPixelHandle_,
             streamCandidateArgumentsHandle_, streamHybridQueueHandle_, streamTessellationHandle_,
             streamGPUSceneInstanceHandle_, streamViewConstantsHandle_, streamMaterialHandle_, streamMaterialTextureRemapHandle_, streamCoverageHandle_,
             streamVisibilityImageHandle_, streamDepthImageHandle_, streamInstanceVisibilityHandle_,
             streamVisibleInstanceIdsHandle_, streamVisibleInstanceCounterHandle_, streamHzbHandles_[0], streamHzbHandles_[1],
             streamOitHeadHandle_, streamOitNodesHandle_,
             streamSkinInstancesHandle_, streamSkinBonesHandle_, streamSkinWeightsHandle_, streamSkinPageTableHandle_}) {
            if (lease.valid()) {
                if (!bindings->registry->owns(lease)) { return makeError(Error::InvalidArgument); }
                bindings->leases.push_back(lease);
            }
        }
        preparedBindings_ = std::move(bindings);
        preparePhase.end();
        if (!prepareRecorder.sections.empty()) { context.publishCpuProfile(prepareRecorder.sections); }
        return {};
    }

    void describeSceneView(const RenderGraphExecutionContext& context, MeshletStreamFrameDesc& view) const override
    {
        view = streamFrameDesc(context);
    }

    void sceneTraversalCheckpoint(RenderGraphExecutionContext& context, std::string_view checkpoint) const override
    {
        gpuDrivenDebugCheckpoint(context, checkpoint, gpuSceneSubsystem_, gpuSceneView_, activeFrameSlot_,
            streamRuntime_.get(), UINT32_MAX, 0u);
    }

    struct PreparedBindings {
        std::shared_ptr<ResourceRegistry> registry;
        std::vector<ResourceLease> leases;
        std::vector<std::shared_ptr<void>> owners;
    };
    Result<> prepareBindings(PreparedBindings& packet) const
    {
        if (!registry_) { return makeError(Error::InvalidArgument); }
        packet.registry = registry_;
        packet.owners.push_back(streamRuntime_);
        packet.owners.push_back(hybridRasterizer_);
        packet.owners.push_back(coverageBinding_);
        auto retain = [&](const ResourceLease& lease) {
            if (lease.valid()) { packet.leases.push_back(lease); }
        };
        for (const auto& lease : {
            hybridQueueHandle_, hybridClusterHandle_, hybridPixelHandle_,
            tessellationHandle_, hzbSpdCounterHandle_, materialTextureRemapHandle_, coverageHandle_,
            depthImageHandle_, visibilityImageHandle_, cullingDepthImageHandle_,
            streamOwnerMaskHandle_, streamDebugRecordsHandle_, streamDebugGroupsHandle_}) {
            retain(lease);
        }
        for (const auto& lease : hzbHandles_) {
            retain(lease);
        }
        for (const auto& lease : materialTextureHandles_) {
            retain(lease);
        }
        for (const auto& lease : gpuSceneBindings_.buffers) {
            retain(lease);
        }
        const auto& slot = frameSlotResources_[activeFrameSlot_];
        packet.owners.push_back(slot.candidateInstanceIdsBuffer);
        for (const auto& lease : {slot.candidateInstanceIdsHandle, slot.paramsHandle, slot.instanceVisibilityHandle, slot.visibleInstanceIdsHandle,
             slot.visibleInstanceCounterHandle, slot.visibleMeshletHandles[0], slot.visibleMeshletHandles[1],
             slot.indirectHandles[0], slot.indirectHandles[1]}) {
            retain(lease);
        }
        for (const auto& lease : packet.leases) {
            if (!packet.registry->owns(lease)) { return makeError(Error::InvalidArgument); }
        }
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        const auto result = executeRaster(context);
        if (!result) { return result; }
        return context.publishAccelerationStructure("accelerationStructure",
            streamEnabled_ && streamRuntime_->tlasReady() ? streamRuntime_->accelerationStructure() : nullptr);
    }

    Result<> executeRaster(RenderGraphExecutionContext& context)
    {
        // The graph node also owns streaming/traversal work. Keep the actual
        // visibility rendering separately identifiable in GPU traces.
        auto visibilityProfile = context.profileScope("Visibility raster");
        auto* gpuSceneSubsystem = context.subsystem<GPUSceneSubsystem>();
        const auto color = context.outputTexture("color");
        const auto visibility = context.outputTexture("visibility");
        const auto depth = context.outputTexture("depth");
        Result<> result;
        if (!preparedBindings_) { return makeError(Error::InvalidArgument); }
        result = context.commandBuffer().retainResource(std::const_pointer_cast<PreparedBindings>(preparedBindings_));
        if (result) { result = preparedBindings_->registry->bind(context.commandBuffer()); }
        if (!result) { return result; }
        using Access = RenderGraphResourceAccess;
        const bool oitActive = streamEnabled_ && oitAlphaBlendEnabled() &&
            streamOitClearPipeline_ != nullptr && streamOitPipeline_ != nullptr &&
            context.outputBuffer("oitHead").valid() && context.outputBuffer("oitNodes").valid();
        const bool toonOverlayActive = streamEnabled_ && toonFeatureOverlayEnabled() &&
            streamToonOverlayPipeline_ != nullptr &&
            context.outputTexture("toonOverlayVisibility").valid() &&
            context.outputTexture("toonOverlayDepth").valid();
        hasToonOverlayMaterials_ = false;
        hasAlphaBlendMaterials_ = (compiledScene_ == nullptr);
        if (compiledScene_ != nullptr) {
            for (const auto& mat : compiledScene_->materials()) {
                if (toonOverlayActive) {
                    const uint32_t cls = mat.toonSurfaceMask & 0x7u;
                    if (cls >= 3u && cls <= 5u) {
                        hasToonOverlayMaterials_ = true;
                    }
                }
                if (mat.alphaMode == "BLEND") {
                    hasAlphaBlendMaterials_ = true;
                }
            }
        }
        std::vector<RenderGraphStageUse> rasterUses{
            {"visibility", Access::TextureColorWrite}, {"depth", Access::TextureDepthStencilWrite}};
        if (tessellationEnabled()) {
            rasterUses.push_back({"domain", Access::TextureColorWrite});
            rasterUses.push_back({"color", Access::TextureColorWrite});
        }
        if (oitActive) {
            rasterUses.push_back({"oitHead", Access::BufferStorageReadWrite});
            rasterUses.push_back({"oitNodes", Access::BufferStorageWrite});
        }
        if (toonOverlayActive) {
            rasterUses.push_back({"toonOverlayVisibility", Access::TextureColorWrite});
            rasterUses.push_back({"toonOverlayDepth", Access::TextureDepthStencilWrite});
        }
        const RenderGraphStageUse oitClearUses[] = {
            {"oitHead", Access::BufferStorageWrite}};
        const RenderGraphStageUse frozenRasterUses[] = {
            {"cullingVisibility", Access::TextureColorWrite}, {"cullingDepth", Access::TextureDepthStencilWrite}};
        const RenderGraphStageUse hzbUses[] = {
            {freezeCullingCamera_ ? "cullingDepth" : "depth", Access::TextureSampleRead}};
        const RenderGraphStageUse compositeUses[] = {
            {"visibility", Access::TextureSampleRead}, {"depth", Access::TextureSampleRead},
            {"color", Access::TextureColorWrite}};
        std::vector<RenderGraphStage> stages;
        stages.reserve(18);
        stages.push_back({"Initialize / light grid", {}, [&](CommandBuffer& commands) {
            return initializeInternalBuffers(commands);
        }});
        if (oitActive) {
            stages.push_back({"Clear OIT", oitClearUses, [&](CommandBuffer& commands) -> Result<> {
                auto profile = context.profileScope(commands, "OIT clear");
                if (auto r = commands.bindBindlessHeap(*streamRuntime_->bindlessHeap()); !r) { return r; }
                MeshletStreamUserPush clearPush = streamRuntime_->userPush();
                if (auto r = commands.bindExecution(streamOitClearPipeline_->execution(), &clearPush, sizeof(clearPush)); !r) { return r; }
                return commands.dispatch(std::max(divideRoundUp(frameWidth_ * frameHeight_, 256u), 1u), 1u, 1u);
            }, RenderGraphPassKind::Compute});
        }
        const auto addHzb = [&](std::string_view name, bool isLate) {
            stages.push_back({name, hzbUses, [&, isLate](CommandBuffer& commands) { return buildHzb(commands, isLate); }});
        };
        const auto addClearRaster = [&](uint32_t passIndex, bool frozen) {
            stages.push_back({frozen ? "Clear frozen visibility" : "Clear visibility",
                frozen ? std::span<const RenderGraphStageUse>(frozenRasterUses)
                       : std::span<const RenderGraphStageUse>(rasterUses),
                [&, passIndex, frozen](CommandBuffer&) {
                    return frozen
                        ? drawVisibility(context, *cullingTargets_.visibility, *cullingTargets_.visibilityView,
                            *cullingTargets_.depth, *cullingTargets_.depthView, passIndex,
                            passIndex == 0 ? LoadOp::Clear : LoadOp::Load, true)
                        : drawVisibility(context, *visibility.texture(), *visibility.view(),
                            *depth.texture(), *depth.view(), passIndex,
                            passIndex == 0 ? LoadOp::Clear : LoadOp::Load);
                }, RenderGraphPassKind::Unsafe, true});
        };
        const bool prebin = clusterPrebinEnabled();
        const bool earlyForceHardware = prebin && !tessellationEnabled() &&
            boolProperty(&properties(), "benchmarkForceHardwareRaster", false);
        const bool earlyAsyncSw = !earlyForceHardware && !tessellationEnabled() && prebin &&
            boolProperty(&properties(), "asyncSoftwareRaster", true) &&
            context.supportsParallelCompute();
        const bool earlySinglePassMergeHw = streamEnabled_ && prebin && !tessellationEnabled() &&
            !earlyForceHardware && !earlyAsyncSw && !freezeCullingCamera_ && !context.debugEnabled();
        const bool deferTlasToEarlyStream = earlySinglePassMergeHw &&
            context.supportsParallelCompute() &&
            streamRuntime_->topLevelBuildPending();
        const bool skipQuiescentLate = earlySinglePassMergeHw &&
            streamRuntime_->quiescentCutReused() &&
            hzbValid_ &&
            previousCullingCameraUnchanged_ &&
            !materialChangedThisFrame_ &&
            !adaptivePatchRasterEnabled() &&
            !oitActive &&
            !toonOverlayActive;
        const uint32_t passCount = skipQuiescentLate ? 1u : 2u;
        for (uint32_t passIndex = 0; passIndex < passCount; ++passIndex) {
            stages.push_back({passIndex == 0 ? "Early instance cull" : "Late instance cull", {},
                [&, passIndex, deferTlasToEarlyStream, prebin](CommandBuffer& commands) -> Result<> {
                    const auto cull = [&](CommandBuffer& cullCommands) {
                        auto cullResult = dispatchCulling(cullCommands, passIndex);
                        if (cullResult && streamEnabled_) {
                            cullResult = dispatchStreamCulling(cullCommands,
                                passIndex == 0 ? GPUSceneCullPhase::Early : GPUSceneCullPhase::Late);
                        }
                        if (cullResult && passIndex == 1 && streamEnabled_) {
                            cullResult = streamRuntime_->cmdExpandAssembliesLate(cullCommands, !prebin);
                        }
                        return cullResult;
                    };
                    // Overlap Async TLAS build against Early Merge + HW raster (after SW & Voxel)
                    // when earlySinglePassMergeHw is active so TLAS does not contend with SW raster SMs.
                    auto cullResult = passIndex == 0 && streamEnabled_ &&
                        streamRuntime_->topLevelBuildPending() && !deferTlasToEarlyStream
                        ? context.parallelCompute([&](CommandBuffer& buildCommands) {
                            auto profile = context.profileScope(buildCommands, "Async TLAS build");
                            return streamRuntime_->cmdBuildTopLevelAccelerationStructure(buildCommands);
                        }, cull) : cull(commands);
                    if (!cullResult) { return cullResult; }
                    gpuDrivenDebugCheckpoint(context, passIndex == 0 ? "AfterEarlyCull" : "AfterLateCull",
                        gpuSceneSubsystem, gpuSceneView_, activeFrameSlot_,
                        streamEnabled_ ? streamRuntime_.get() : nullptr, passIndex, 0u);
                    return {};
                }, RenderGraphPassKind::Unsafe, true});
            if (freezeCullingCamera_) {
                addClearRaster(passIndex, true);
                if (passIndex == 0) { addHzb("Early HZB", false); }
            }
            if (!(passIndex == 0 && earlySinglePassMergeHw)) {
                addClearRaster(passIndex, false);
            }
            if (streamEnabled_) {
                stages.push_back({passIndex == 0 ? "Stream early" : "Stream late", rasterUses,
                    [&, passIndex](CommandBuffer&) {
                        return drawStreamVisibility(context, *visibility.texture(), *visibility.view(),
                            *depth.texture(), *depth.view(),
                            passIndex == 0 ? GPUSceneCullPhase::Early : GPUSceneCullPhase::Late, LoadOp::Load);
                    }, RenderGraphPassKind::Unsafe, true});
            }
            if (passIndex == 0 && !freezeCullingCamera_) { addHzb("Early HZB", false); }
        }
        // The early HZB remains immutable through both late raster views. Only
        // their completed visibility/depth becomes next frame's HZB history.
        // When Late is skipped on a quiescent frame, Early HZB is already final.
        if (!skipQuiescentLate) {
            addHzb("Late HZB", true);
        }
        if (streamEnabled_ && adaptivePatchRasterEnabled() && tessellationBuffer_ != nullptr) {
            const auto domain = context.outputTexture("domain");
            stages.push_back({"Adaptive patch split & dice", rasterUses,
                [&, domain](CommandBuffer& commands) -> Result<> {
                    auto splitProfile = context.profileScope(commands, "Nanite Adaptive Patch Split + Dice");
                    Buffer* currentHzb = hzbBuffers_[frameIndex_ & 1u];
                    Buffer* previousHzb = hzbBuffers_[(frameIndex_ ^ 1u) & 1u];
                    Buffer* gpuInstances = gpuSceneSubsystem != nullptr
                        ? gpuSceneSubsystem->globalBufferViews().instances.buffer
                        : nullptr;
                    const bool twoPassActive = adaptivePatchTwoPassHzbEnabled() &&
                        adaptivePatchEnableHzbCull() && adaptivePatchPrevHzbPopulated_ &&
                        previousHzb != nullptr && currentHzb != nullptr;
                    Buffer* pass1Hzb = twoPassActive ? previousHzb : currentHzb;

                    const auto runSplitAndDice = [&](Buffer* hzbBuf, bool seedOccluded, bool recordOcc, bool isLate) -> Result<> {
                        if (auto r = streamRuntime_->cmdSplitAdaptivePatches(commands, {
                            .gpuSceneInstances = gpuInstances,
                            .tessellationBuffer = tessellationBuffer_.get(),
                            .viewConstants = context.viewConstantsBuffer(),
                            .hzbBuffer = hzbBuf,
                            .width = frameWidth_,
                            .height = frameHeight_,
                            .hzbMipCount = hzbBuf != nullptr ? hzbMipCount_ : 0u,
                            .maxSplitDepth = adaptivePatchMaxSplitDepth(),
                            .maxTessFactor = tessellationMaxFactor(),
                            .targetEdgePixels = tessellationEdgePixels(),
                            .softwareDiceMaxPatchPixels = adaptivePatchSoftwareMaxPixels(),
                            .enableFrustumCull = adaptivePatchEnableFrustumCull(),
                            .enableHzbCull = adaptivePatchEnableHzbCull() && hzbBuf != nullptr,
                            .recordOccluded = recordOcc,
                            .applyConeBounds = adaptivePatchApplyConeBounds(),
                            .seedFromOccluded = seedOccluded,
                        }); !r) {
                            return r;
                        }
                        const MemoryBarrierDesc splitToDice{
                            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader,
                                      AccessBits::ShaderRead | AccessBits::ShaderWrite},
                        };
                        if (auto r = commands.synchronize({.memory = {&splitToDice, 1}}); !r) {
                            return r;
                        }
                        return streamRuntime_->cmdRasterizeAdaptivePatches(commands, {
                            .gpuSceneInstances = gpuInstances,
                            .tessellationBuffer = tessellationBuffer_.get(),
                            .viewConstants = context.viewConstantsBuffer(),
                            .visibilityTexture = visibility.texture(),
                            .visibilityView = visibility.view(),
                            .domainTexture = domain.texture(),
                            .domainView = domain.view(),
                            .colorTexture = color.texture(),
                            .colorView = color.view(),
                            .depthTexture = depth.texture(),
                            .depthView = depth.view(),
                            .width = frameWidth_,
                            .height = frameHeight_,
                            .latePass = isLate,
                        });
                    };

                    // Pass 1 (Main): against previous-frame HZB in 2-pass mode, or current HZB in 1-pass mode.
                    if (auto r = runSplitAndDice(pass1Hzb, false, true, false); !r) {
                        return r;
                    }
                    // Pass 2 (Late Recovery): re-seed occludedPatches against current-frame HZB for zero-pop-in disocclusion.
                    if (twoPassActive) {
                        const MemoryBarrierDesc earlyToLate{
                            .before = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader | PipelineStageBits::DepthStencil | PipelineStageBits::ColorAttachment,
                                       AccessBits::ShaderWrite | AccessBits::DepthStencilWrite | AccessBits::ColorWrite},
                            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
                        };
                        if (auto r = commands.synchronize({.memory = {&earlyToLate, 1}}); !r) {
                            return r;
                        }
                        if (auto r = runSplitAndDice(currentHzb, true, false, true); !r) {
                            return r;
                        }
                    }
                    return {};
                }, RenderGraphPassKind::Unsafe, true});
            addHzb("Adaptive patch HZB", true);
        }
        const RenderGraphStageUse colorOnlyUses[] = {
            {"color", Access::TextureColorWrite}};
        const bool debugColorAlreadyClear =
            previousParams_.mode == kVisibilityModeNone &&
            !tessellationEnabled() &&
            debugColorCleared_ &&
            clearedDebugColorTexture_ == color.texture() &&
            clearedDebugColorWidth_ == frameWidth_ &&
            clearedDebugColorHeight_ == frameHeight_;
        if (previousParams_.mode != kVisibilityModeNone || tessellationEnabled()) {
            debugColorCleared_ = false;
            clearedDebugColorTexture_ = nullptr;
            stages.push_back({"Debug composite", compositeUses, [&](CommandBuffer& commands) -> Result<> {
                if (streamEnabled_) {
                    auto deferredResult = streamRuntime_->cmdPrepareDeferred(commands);
                    if (!deferredResult) { return deferredResult; }
                }
                return drawComposite(commands, color);
            }, RenderGraphPassKind::Raster});
        } else if (!debugColorAlreadyClear) {
            stages.push_back({"Debug composite", colorOnlyUses, [&, color](CommandBuffer& commands) -> Result<> {
                if (streamEnabled_) {
                    auto deferredResult = streamRuntime_->cmdPrepareDeferred(commands);
                    if (!deferredResult) { return deferredResult; }
                }
                auto cleared = drawComposite(commands, color);
                if (cleared) {
                    debugColorCleared_ = true;
                    clearedDebugColorTexture_ = color.texture();
                    clearedDebugColorWidth_ = frameWidth_;
                    clearedDebugColorHeight_ = frameHeight_;
                }
                return cleared;
            }, RenderGraphPassKind::Raster});
        } else if (streamEnabled_) {
            stages.push_back({"Prepare deferred", {}, [&](CommandBuffer& commands) -> Result<> {
                return streamRuntime_->cmdPrepareDeferred(commands);
            }, RenderGraphPassKind::Compute});
        }
        std::vector<RenderGraphTextureImport> imports;
        std::shared_ptr<SubmissionTransaction> cullingTransaction;
        if (freezeCullingCamera_) {
            imports = {
                {"cullingVisibility", cullingTargets_.visibility.get(), cullingTargets_.visibilityView.get(),
                    *cullingTargetsInitialized_ ? ResourceState::ColorAttachment : ResourceState::Undefined,
                    ResourceState::ColorAttachment},
                {"cullingDepth", cullingTargets_.depth.get(), cullingTargets_.depthView.get(),
                    *cullingTargetsInitialized_ ? ResourceState::DepthStencilAttachment : ResourceState::Undefined,
                    ResourceState::DepthStencilAttachment},
            };
            // Cancellation can leave a submitted prefix in a temporary layout.
            // The graph failure lifecycle orders that work before reuse; discard
            // these private targets on retry. Old allocations own distinct tokens.
            cullingTransaction = std::make_shared<SubmissionTransaction>(std::function<void()>{},
                [initialized = cullingTargetsInitialized_] { *initialized = false; });
        }
        result = context.executeStages(stages, {}, imports);
        if (!result) { return result; }
        if (streamEnabled_ && streamRuntime_->streamSkinningView().valid() &&
            streamRuntime_->streamSkinningView().hasRecomputeTangents) {
            auto recomputeProfile = context.profileScope("Nanite Recompute Tangents");
            if (auto r = streamRuntime_->cmdRecomputeTangents(context.commandBuffer()); !r) {
                return r;
            }
        }
        if (streamEnabled_ && adaptivePatchSplitEnabled() && !adaptivePatchRasterEnabled() &&
            tessellationBuffer_ != nullptr) {
            auto splitProfile = context.profileScope("Nanite Adaptive Patch Split");
            Buffer* currentHzb = hzbBuffers_[frameIndex_ & 1u];
            Buffer* gpuInstances = gpuSceneSubsystem != nullptr
                ? gpuSceneSubsystem->globalBufferViews().instances.buffer
                : nullptr;
            if (auto r = streamRuntime_->cmdSplitAdaptivePatches(context.commandBuffer(), {
                .gpuSceneInstances = gpuInstances,
                .tessellationBuffer = tessellationBuffer_.get(),
                .viewConstants = context.viewConstantsBuffer(),
                .hzbBuffer = currentHzb,
                .width = frameWidth_,
                .height = frameHeight_,
                .hzbMipCount = currentHzb != nullptr ? hzbMipCount_ : 0u,
                .maxSplitDepth = adaptivePatchMaxSplitDepth(),
                .maxTessFactor = tessellationMaxFactor(),
                .targetEdgePixels = tessellationEdgePixels(),
                .softwareDiceMaxPatchPixels = adaptivePatchSoftwareMaxPixels(),
                .enableFrustumCull = adaptivePatchEnableFrustumCull(),
                .enableHzbCull = adaptivePatchEnableHzbCull() && currentHzb != nullptr,
                .recordOccluded = true,
                .applyConeBounds = adaptivePatchApplyConeBounds(),
                .seedFromOccluded = false,
            }); !r) {
                return r;
            }
        }
        if (cullingTransaction) {
            result = context.commandBuffer().addSubmissionTransaction(cullingTransaction);
            if (!result) { return result; }
            *cullingTargetsInitialized_ = true;
        }
        hzbValid_ = true;
        if (streamEnabled_ && adaptivePatchRasterEnabled() && tessellationBuffer_ != nullptr) {
            adaptivePatchPrevHzbPopulated_ = true;
        }
        if (!gpuSceneSubsystem->markViewHzbValid(
                gpuSceneView_,
                activeFrameSlot_,
                true)) {
            return makeError(Error::Failure);
        }
        if (streamEnabled_) {
            preparedScene_->softwareRasterIdentity = softwareRasterIdentity().dump();
        }
        gpuSceneSubsystem->publishVisibilityStream(gpuSceneView_, context.frameIndex(), sceneResourceIdentity_,
            streamEnabled_ ? streamRuntime_->deferredGpuResources() : MeshletStreamDeferredGPUResourcesView{});
        if (streamEnabled_ && streamRuntime_->tlasReady()) {
            gpuSceneSubsystem->publishRayTracingStream(streamRuntime_->accelerationStructure(),
                context.frameIndex(), sceneResourceIdentity_, streamRuntime_->rayTracingStreamView(false));
        }
        auto shadowGeometry = streamEnabled_ ? streamRuntime_->shadowGeometryResources() : MeshletStreamShadowGeometryView{};
        shadowGeometry.owner = streamEnabled_ ? streamRuntime_ : nullptr;
        gpuSceneSubsystem->publishShadowGeometry(gpuSceneView_, context.frameIndex(), sceneResourceIdentity_,
            std::move(shadowGeometry));
        ++frameIndex_;
        gpuDrivenDebugCheckpoint(context, "AfterPass", gpuSceneSubsystem, gpuSceneView_, activeFrameSlot_, streamEnabled_ ? streamRuntime_.get() : nullptr, 1, 0u);
        return {};
    }

private:
    bool tessellationEnabled() const { return boolProperty(&properties(), "tessellation", false); }
    bool adaptivePatchRasterEnabled() const
    {
        return tessellationEnabled() && boolProperty(&properties(), "adaptivePatchRaster", false);
    }
    bool adaptivePatchTwoPassHzbEnabled() const
    {
        return boolProperty(&properties(), "adaptivePatchTwoPassHzb", false);
    }
    bool adaptivePatchSplitEnabled() const
    {
        return tessellationEnabled() &&
            (boolProperty(&properties(), "adaptivePatchSplit", false) ||
             boolProperty(&properties(), "adaptivePatchRaster", false));
    }
    uint32_t adaptivePatchMaxSplitDepth() const
    {
        return uint32_t(std::clamp(properties().value("adaptivePatchMaxSplitDepth", 5), 0, 8));
    }
    bool adaptivePatchEnableFrustumCull() const
    {
        return boolProperty(&properties(), "adaptivePatchEnableFrustumCull", true);
    }
    bool adaptivePatchEnableHzbCull() const
    {
        return boolProperty(&properties(), "adaptivePatchEnableHzbCull", true);
    }
    bool adaptivePatchApplyConeBounds() const
    {
        return boolProperty(&properties(), "adaptivePatchApplyConeBounds", true);
    }
    float adaptivePatchSoftwareMaxPixels() const
    {
        return std::clamp(finiteOr(properties().value("adaptivePatchSoftwareMaxPixels", 32.0f), 32.0f), 1.0f, 1024.0f);
    }
    bool oitAlphaBlendEnabled() const { return boolProperty(&properties(), "oitAlphaBlend", false); }
    bool toonFeatureOverlayEnabled() const { return boolProperty(&properties(), "toonFeatureOverlay", false); }
    uint32_t oitNodeBudget() const
    {
        return uint32_t(std::clamp(properties().value("oitNodeBudget", 8388608), 65536, 33554432));
    }
    float tessellationEdgePixels() const
    {
        return std::clamp(finiteOr(properties().value("tessellationEdgePixels", 8.0f), 8.0f), 1.0f, 256.0f);
    }
    uint32_t tessellationMaxFactor() const
    {
        return uint32_t(std::clamp(properties().value("tessellationMaxFactor", 4), 1, 8));
    }
    uint32_t tessellationMaxSplitDepth() const
    {
        return uint32_t(std::clamp(properties().value("tessellationMaxSplitDepth", 2), 0, 3));
    }
    std::string tessellationKey() const
    {
        return tessellationEnabled() ? "enabled" : "disabled";
    }
    bool hybridRasterEnabled() const
    {
        return hybridRasterizer_ && !tessellationEnabled() && boolProperty(&properties(), "hybridRaster", true);
    }

    bool clusterPrebinEnabled() const
    {
        return hybridRasterizer_ && (hybridRasterEnabled() || tessellationEnabled()) && boolProperty(&properties(), "clusterPrebin", true);
    }

    bool fusedClusterClassificationEnabled() const
    {
        return boolProperty(&properties(), "metadataFastClassification", true) &&
            boolProperty(&properties(), "fusedClusterClassification", true);
    }

    std::optional<uint32_t> requestedSoftwareRasterFastPath() const
    {
        const auto found = properties().find("softwareRasterFastPath");
        if (found == properties().end() || found->is_null()) { return 0u; }
        if (!found->is_string()) { return std::nullopt; }
        const std::string& value = found->get_ref<const std::string&>();
        if (value.empty() || value == "off" || value == "reference") { return 0u; }
        if (value == "micro") { return 1u; }
        if (value == "scanline") { return 2u; }
        if (value == "adaptive") { return 3u; }
        return std::nullopt;
    }

    bool splitHardwareBinsEnabled(bool debugEnabled) const
    {
        return clusterPrebinEnabled() &&
            !tessellationEnabled() &&
            !oitAlphaBlendEnabled() &&
            !toonFeatureOverlayEnabled() &&
            !boolProperty(&properties(), "benchmarkForceHardwareRaster", false) &&
            boolProperty(&properties(), "splitHardwareBins", true) &&
            !debugEnabled &&
            streamOpaqueVisibilityPipeline_ != nullptr &&
            streamOpaqueTwoSidedVisibilityPipeline_ != nullptr &&
            streamAlphaVisibilityPipeline_ != nullptr;
    }

    size_t softwareRasterMode() const
    {
        if (const auto fastPath = requestedSoftwareRasterFastPath(); fastPath && *fastPath != 0u) {
            return 8u + *fastPath; // 9 = micro, 10 = scanline, 11 = adaptive
        }
        const auto group = properties().find("benchmarkSoftwareGroupSize");
        if (group != properties().end() && group->is_number_unsigned()) {
            const auto size = group->get<uint32_t>();
            if (size == 32 || size == 64 || size == 128) { return size == 32 ? 6u : size == 64 ? 7u : 8u; }
        }
        const size_t mode = !boolProperty(&properties(), "softwareRasterPreparedVertices", false) ?
            (boolProperty(&properties(), "softwareRasterCooperativeLoad", true) ?
                (boolProperty(&properties(), "softwareRasterWorkBins", false) ? 4u :
                    boolProperty(&properties(), "softwareRasterSharedScreenVertices", true) ? 5u : 3u) : 1u) :
            boolProperty(&properties(), "softwareRasterIncrementalDepth", false) ? 2u : 0u;
        // Promote only the shared-screen-vertex production path. Explicit legacy
        // experiments and WorkControl capture/replay retain their original entry.
        if (mode == 5 && device_ && supportsStreamRasterWave32(*device_) &&
            !boolProperty(&properties(), "benchmarkSoftwareReference128", false)) {
            return boolProperty(&properties(), "benchmarkSoftwareDualWave32", true) ? 12u : 6u;
        }
        return mode;
    }
    RenderGraphProperties softwareRasterIdentity() const
    {
        const size_t mode = softwareRasterMode();
        const char* entries[] = {"streamClusterRasterMain", "streamClusterRasterLegacyMain", "streamClusterRasterPlaneMain",
            "streamClusterRasterCooperativeMain", "streamClusterRasterWorkBinsMain", "streamClusterRasterWorkControlMain",
            "streamClusterRasterGroup32Main", "streamClusterRasterGroup64Main", "streamClusterRasterGroup128Main",
            "streamClusterRasterGroup32MicroMain", "streamClusterRasterGroup32ScanlineMain", "streamClusterRasterGroup32AdaptiveMain",
            "streamClusterRasterGroup32x2Main", "streamClusterRasterGroup32x2FastMain"};
        const std::string module = mode >= 6 ? "Features/GPUDriven/GPUDrivenStreamGroupRaster" : mode >= 4 ? "Features/GPUDriven/GPUDrivenStreamWorkRaster" : kMeshletStreamShaderModuleName;
        const auto hash = shaderHashes_.find(module + "." + entries[mode]);
        const char* fastPathName = mode == 9 ? "micro" : mode == 10 ? "scanline" : mode == 11 ? "adaptive" : (mode == 12 || mode == 13) ? "dual32" : "off";
        const uint32_t groupSize = (mode == 6 || (mode >= 9 && mode <= 11)) ? 32u : (mode == 7 || mode >= 12) ? 64u : 128u;
        return {{"mode", mode}, {"groupSize", groupSize}, {"fastPath", fastPathName}, {"subgroupSize", device_ ? device_->capabilities().subgroupSize : 0u}, {"module", module}, {"entryPoint", entries[mode]},
            {"spirvFnv1a64", hash == shaderHashes_.end() ? "" : hash->second},
            {"thresholdPixels", softwareRasterMaxPixels()}, {"prebin", clusterPrebinEnabled()},
            {"candidateCapacity", hybridRasterizer_ ? hybridRasterizer_->clusterCapacity() : 0u},
            {"candidateBufferBytes", hybridRasterizer_ ? hybridRasterizer_->clusterBuffer().desc().size : 0ull},
            {"cullHardwareClassification", boolProperty(&properties(), "cullHardwareClassification", false)},
            {"forceHardware", boolProperty(&properties(), "benchmarkForceHardwareRaster", false)},
            {"asyncRequested", boolProperty(&properties(), "asyncSoftwareRaster", true)},
            {"workloadEnabled", boolProperty(&properties(), "softwareRasterWorkload", false)},
            {"hzbValid", hzbValid_}, {"paramsHzbValid", (previousParams_.cullingFlags & kGPUDrivenPreviewCullHZBValid) != 0u ? 1u : 0u},
            {"snapshotFrozen", boolProperty(&properties(), "benchmarkFreezeStreaming", false)}};
    }

    float softwareRasterMaxPixels() const
    {
        const auto value = properties().find("softwareRasterMaxPixels");
        return value != properties().end() && value->is_number() ? value->get<float>() : 8.0f;
    }

    Result<> beginHybridRaster(CommandBuffer& commandBuffer)
    {
        if (auto commandResult = hybridRasterizer_->begin(commandBuffer, softwareRasterMaxPixels()); !commandResult) { return commandResult; }
        return {};
    }

    void debugClusterBins(RenderGraphExecutionContext& context, std::string_view checkpoint, ResourceState state = ResourceState::ShaderRead)
    {
        if (!context.debugEnabled()) { return; }
        const std::string prefix = "hybrid." + context.passName() + ".";
        const DebugResourceBinding resources[] = {
            {.id = prefix + "clusters", .buffer = &hybridRasterizer_->clusterBuffer(),
                .state = state, .size = hybridRasterizer_->clusterBuffer().desc().size,
                .metadata = state == ResourceState::General
                    ? RenderGraphProperties{{"headerWords", 16}, {"exactWord", 0}, {"fastSoftwareWord", 1}, {"fastHardwareWord", 2},
                        {"validity", "Post-cull counters; stable bin lists are not built yet"}}
                    : RenderGraphProperties{{"capacity", hybridRasterizer_->clusterCapacity()}, {"headerWords", 16},
                        {"binCount", 5}, {"softwareBin", 4}, {"overflowWord", 14},
                        {"validity", "Normal: lists at 16 + bin * capacity. Stream overflow: HW scans group masks at 16; no live bin lists."}}},
            {.id = prefix + "arguments", .buffer = &hybridRasterizer_->clusterArguments(),
                .state = ResourceState::IndirectArgument, .size = hybridRasterizer_->clusterArguments().desc().size}};
        RenderGraphProperties values = RenderGraphProperties::object();
        if (state == ResourceState::ShaderRead && !tessellationEnabled()) {
            auto identity = softwareRasterIdentity();
            identity["freezeEpoch"] = streamRuntime_->frozenRasterEpoch();
            values[prefix + std::string(checkpoint)] = std::move(identity);
        }
        // Before binning, the draw arguments are not ready for indirect use.
        context.debugCheckpoint(checkpoint, std::span<const DebugResourceBinding>(
            resources, state == ResourceState::General ? 1u : 2u), values);
    }


    void resetStreamIntegration()
    {
        preparedBindings_.reset();
        streamRuntime_.reset();
        streamMeshShader_.reset();
        streamFragmentShader_.reset();
        streamOpaqueMeshShader_.reset();
        streamOpaqueTwoSidedMeshShader_.reset();
        streamAlphaMeshShader_.reset();
        streamMaskedMeshShader_.reset();
        streamOpaqueFragmentShader_.reset();
        streamMaskedFragmentShader_.reset();
        streamOitClearShader_.reset();
        streamOitMeshShader_.reset();
        streamOitFragmentShader_.reset();
        streamToonOverlayMeshShader_.reset();
        streamToonOverlayFragmentShader_.reset();
        streamCullResetShader_.reset();
        streamInstanceCullShader_.reset();
        streamVisibilityPipeline_.reset();
        streamOpaqueVisibilityPipeline_.reset();
        streamOpaqueTwoSidedVisibilityPipeline_.reset();
        streamAlphaVisibilityPipeline_.reset();
        streamMaskedVisibilityPipeline_.reset();
        streamOitClearPipeline_.reset();
        streamOitPipeline_.reset();
        streamToonOverlayPipeline_.reset();
        streamOitHeadHandle_ = {};
        streamOitNodesHandle_ = {};
        streamSkinInstancesHandle_ = {};
        streamSkinBonesHandle_ = {};
        streamSkinWeightsHandle_ = {};
        streamSkinPageTableHandle_ = {};
        streamCullResetPipeline_.reset();
        streamInstanceCullPipeline_.reset();
        streamHybridQueueHandle_ = {};
        streamTessellationHandle_ = {};
        streamHybridClusterHandle_ = {};
        streamWorkloadHandle_ = {};
        for (auto& pipeline : streamWorkloadPipelines_) { pipeline.reset(); }
        for (auto& shader : streamWorkloadShaders_) { shader.reset(); }
        streamHybridPixelHandle_ = {};
        streamCandidateArgumentsHandle_ = {};
        streamClusterPrepareShader_.reset();
        streamClusterPreparePipeline_.reset();
        streamClusterBinShader_.reset();
        streamClusterBinP0Shader_.reset();
        streamClusterCullShader_.reset();
        streamClusterCullP0Shader_.reset();
        for (auto& shader : streamClusterRasterShaders_) { shader.reset(); }
        streamClusterBinPipeline_.reset();
        streamClusterBinP0Pipeline_.reset();
        streamClusterCullPipeline_.reset();
        streamClusterCullP0Pipeline_.reset();
        for (auto& pipeline : streamClusterRasterPipelines_) { pipeline.reset(); }
        streamVisibilityImageHandle_ = {};
        streamDepthImageHandle_ = {};
        streamInstanceVisibilityHandle_ = {};
        streamGPUSceneInstanceHandle_ = {};
        streamViewConstantsHandle_ = {};
        streamMaterialHandle_ = {};
        streamMaterialTextureRemapHandle_ = {};
        streamVisibleInstanceIdsHandle_ = {};
        streamVisibleInstanceCounterHandle_ = {};
        streamHzbHandles_ = {};
        streamOwnerMaskHandle_ = {};
        streamDebugRecordsHandle_ = {};
        streamDebugGroupsHandle_ = {};
        streamDebugResources_ = {};
        streamOwnerMaskBuffer_.reset();
        streamEnabled_ = false;
        compiledStreamAssetPath_.clear();
        compiledStreamSourcePath_.clear();
        streamOwnerMask_.clear();
        streamOwnerMaskRevision_ = 0;
        ++streamOwnerMaskVersion_;
        uploadedStreamOwnerMaskVersion_ = 0;
        cachedCandidateValid_ = false;
        cachedCandidateIds_.clear();
        streamMappedInstanceCount_ = 0;
    }

    void invalidateHzbHistory()
    {
        hzbValid_ = false;
        ++hzbHistoryEpoch_;
        if (hzbHistoryEpoch_ == 0) {
            hzbHistoryEpoch_ = 1;
        }
    }

    void releaseGPUSceneSourceLease()
    {
        if (gpuSceneSubsystem_ != nullptr && gpuSceneSourceToken_.valid()) {
            (void)gpuSceneSubsystem_->releaseSourceOverride(gpuSceneSourceToken_);
        }
        gpuSceneSourceToken_ = {};
        gpuSceneSource_ = nullptr;
    }

    static uint32_t divideRoundUp(uint32_t value, uint32_t divisor)
    {
        return (value + divisor - 1u) / divisor;
    }

    static uint32_t computeHzbMipCount(uint32_t width, uint32_t height)
    {
        uint32_t mipCount = 1;
        while (width > 1 || height > 1) {
            width = std::max(1u, (width + 1u) / 2u);
            height = std::max(1u, (height + 1u) / 2u);
            ++mipCount;
        }
        return mipCount;
    }

    static uint64_t computeHzbElementCount(uint32_t width, uint32_t height, uint32_t mipCount)
    {
        uint64_t elementCount = 0;
        for (uint32_t mipLevel = 0; mipLevel < mipCount; ++mipLevel) {
            elementCount += static_cast<uint64_t>(width) * height;
            width = std::max(1u, (width + 1u) / 2u);
            height = std::max(1u, (height + 1u) / 2u);
        }
        return elementCount;
    }

    static Result<> createDeviceStorageBuffer(
        Device& device,
        uint64_t byteSize,
        BufferUsageBits usage,
        std::unique_ptr<Buffer>& outBuffer,
        std::string& log,
        std::string_view label)
    {
        if (byteSize == 0) {
            log = std::string("VisibilityBufferPass ") + std::string(label) + " buffer size is zero";
            return makeError(Error::InvalidArgument);
        }
        Result<> result = device.createBuffer(BufferDesc{
                .size = byteSize,
                .structureStride = 0,
                .usage = usage,
                .memoryLocation = MemoryLocation::Device,
            }).transform([&](auto rhiValue) { outBuffer = std::move(rhiValue); });
        if (!result || outBuffer == nullptr) {
            log += resultMessage(std::string("createBuffer(VisibilityBufferPass ") + std::string(label) + ")", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        return {};
    }

    static Result<> createCullingTargets(
        Device& device,
        uint32_t width,
        uint32_t height,
        GPUDrivenPreviewCullingTargets& outTargets,
        std::string& log)
    {
        GPUDrivenPreviewCullingTargets targets;
        Result<> result = device.createTexture(TextureDesc{
                .type = TextureType::Texture2D,
                .usage = TextureUsageBits::ColorAttachment,
                .format = Format::R32Uint,
                .width = std::max(width, 1u),
                .height = std::max(height, 1u),
                .depth = 1,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = MemoryLocation::Device,
            }).transform([&](auto rhiValue) { targets.visibility = std::move(rhiValue); });
        if (!result || targets.visibility == nullptr) {
            log += resultMessage("createTexture(VisibilityBufferPass culling visibility)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        result = device.createTextureView(*targets.visibility,
            TextureViewDesc{.format = Format::R32Uint}).transform([&](auto rhiValue) { targets.visibilityView = std::move(rhiValue); });
        if (!result || targets.visibilityView == nullptr) {
            log += resultMessage("createTextureView(VisibilityBufferPass culling visibility)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }

        result = device.createTexture(TextureDesc{
                .type = TextureType::Texture2D,
                .usage = TextureUsageBits::DepthStencilAttachment | TextureUsageBits::Sampled,
                .format = Format::D32Sfloat,
                .width = std::max(width, 1u),
                .height = std::max(height, 1u),
                .depth = 1,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = MemoryLocation::Device,
            }).transform([&](auto rhiValue) { targets.depth = std::move(rhiValue); });
        if (!result || targets.depth == nullptr) {
            log += resultMessage("createTexture(VisibilityBufferPass culling depth)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        result = device.createTextureView(*targets.depth,
            TextureViewDesc{.format = Format::D32Sfloat}).transform([&](auto rhiValue) { targets.depthView = std::move(rhiValue); });
        if (!result || targets.depthView == nullptr) {
            log += resultMessage("createTextureView(VisibilityBufferPass culling depth)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        outTargets = std::move(targets);
        return {};
    }

    Result<> createShader(
        Device& device,
        const char* moduleName,
        const char* entryPoint,
        bool meshShadingShader,
        std::unique_ptr<ShaderModule>& outShader,
        std::string& log,
        const SlangMacroDefine* macroDefines = nullptr,
        uint32_t macroDefineCount = 0)
    {
        ShaderCompileResult compileResult;
        const char* capabilities[] = {
            "spvMeshShadingEXT",
            "spvGroupNonUniformBallot",
        };
        std::vector<SlangMacroDefine> defines;
        for (uint32_t i = 0; i < macroDefineCount; ++i) { defines.push_back(macroDefines[i]); }
        std::vector<const char*> searchPaths;
        if (coverageShaderOptions_.customCoverage && std::string_view(moduleName) == kMeshletStreamShaderModuleName) {
            defines.push_back({"METALLIC_CUSTOM_COVERAGE", "1"});
            searchPaths.push_back(coverageShaderOptions_.coverageInclude.c_str());
        }
        Result<> result = ShaderRegistry::instance().getShader(SlangShaderDesc{
            .moduleName = moduleName,
            .entryPointName = entryPoint,
            .searchPath = kTriangleShaderSearchPath,
            .additionalSearchPaths = searchPaths,
            .capabilities = {meshShadingShader ? capabilities : nullptr, meshShadingShader
                    ? static_cast<uint32_t>(std::size(capabilities))
                    : 0u},
            .macroDefines = defines,
        }, compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
        if (!result) {
            log += "compileSlangShaderToSpirv(";
            log += moduleName;
            log += ".";
            log += entryPoint;
            log += ") returned ";
            log += resultToString(result);
            if (!compileResult.diagnostics.empty()) {
                log += ": ";
                log += compileResult.diagnostics;
            }
            log += '\n';
            return result;
        }
        const std::string shaderDebugName = std::string(moduleName) + "." + entryPoint;
        result = ShaderRegistry::instance().getShaderModule(device, ShaderModuleDesc{
            .spirv = compileResult.spirv,
            .debugName = shaderDebugName.c_str(),
        }).transform([&](auto rhiValue) {
            shaderHashes_[shaderDebugName] = std::to_string(rhiValue->inputSpirvHash());
            outShader = std::move(rhiValue);
        });
        if (!result) {
            log += resultMessage(
                std::string("createShaderModule(VisibilityBufferPass ") + entryPoint + ")",
                result);
            log += '\n';
        }
        return result;
    }

    Result<> createPipelines(Device& device, std::string& log, std::optional<bool> hybridRasterOverride = std::nullopt)
    {
        const bool useHybridRaster = hybridRasterOverride.value_or(hybridRasterizer_ != nullptr);
        struct ShaderJob {
            const char* moduleName = kMeshletStreamShaderModuleName;
            const char* entryPoint = nullptr;
            bool meshShadingShader = false;
            std::unique_ptr<ShaderModule>* shader = nullptr;
            const SlangMacroDefine* macroDefine = nullptr;
            bool logStage = true;
            Result<> result;
            std::string diagnostics;
            std::string debugName;
            std::unique_ptr<ShaderModule> compiledModule;
            double elapsedMs = 0.0;
        };
        const SlangMacroDefine amplificationDefine{
            "GPU_DRIVEN_AMPLIFICATION_WAVE_OPS",
            amplificationWaveOps_ ? "1" : "0",
        };
        const SlangMacroDefine spdLdsDefine{kHZBSPDWaveOpsDefine, "0"};
        const SlangMacroDefine spdWaveDefine{kHZBSPDWaveOpsDefine, "1"};

        std::vector<ShaderJob> shaderJobs;
        shaderJobs.reserve(12);
        shaderJobs.push_back({kGPUDrivenCullingShaderModuleName, kGPUDrivenPreviewResetEntryPoint, false, &resetShader_});
        shaderJobs.push_back({kGPUDrivenCullingShaderModuleName, kGPUDrivenPreviewInstanceCullEntryPoint, false, &instanceCullShader_});
        shaderJobs.push_back({kGPUDrivenCullingShaderModuleName, kGPUDrivenPreviewHZBEntryPoint, false, &hzbShader_});
        shaderJobs.push_back({kHZBSPDModule, kHZBSPDEntryPoint, false, &hzbSpdShader_, &spdLdsDefine});
        shaderJobs.push_back({kVisibilityBufferCompositeShaderModuleName, kVisibilityBufferCompositeVertexEntryPoint, false, &compositeVertexShader_});
        shaderJobs.push_back({kVisibilityBufferCompositeShaderModuleName, kVisibilityBufferCompositeFragmentEntryPoint, false, &compositeFragmentShader_});
        if (streamEnabled_) {
            if (tessellationEnabled()) {
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "streamTessellationTask", true, &streamTaskShader_, &amplificationDefine, false});
            } else {
                streamTaskShader_.reset();
            }
            shaderJobs.push_back({kMeshletStreamShaderModuleName, tessellationEnabled() ? "streamTessellationMesh" : kMeshletStreamMeshEntryPoint, true, &streamMeshShader_});
            shaderJobs.push_back({kMeshletStreamShaderModuleName, tessellationEnabled() ? "streamTessellationFragment" : kMeshletStreamFragmentEntryPoint, false, &streamFragmentShader_});
            if (!tessellationEnabled()) {
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetOpaqueMeshMain", true, &streamOpaqueMeshShader_, nullptr, false});
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetOpaqueTwoSidedMeshMain", true, &streamOpaqueTwoSidedMeshShader_, nullptr, false});
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetAlphaMeshMain", true, &streamAlphaMeshShader_, nullptr, false});
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetMaskedMeshMain", true, &streamMaskedMeshShader_, nullptr, false});
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetOpaqueFragmentMain", false, &streamOpaqueFragmentShader_, nullptr, false});
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetMaskedFragmentMain", false, &streamMaskedFragmentShader_, nullptr, false});
            } else {
                streamOpaqueMeshShader_.reset();
                streamOpaqueTwoSidedMeshShader_.reset();
                streamAlphaMeshShader_.reset();
                streamMaskedMeshShader_.reset();
                streamOpaqueFragmentShader_.reset();
                streamMaskedFragmentShader_.reset();
                streamOpaqueVisibilityPipeline_.reset();
                streamOpaqueTwoSidedVisibilityPipeline_.reset();
                streamAlphaVisibilityPipeline_.reset();
                streamMaskedVisibilityPipeline_.reset();
            }
            if (oitAlphaBlendEnabled()) {
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetOitClearMain", false, &streamOitClearShader_, nullptr, false});
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetOitMeshMain", true, &streamOitMeshShader_, nullptr, false});
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetOitFragmentMain", false, &streamOitFragmentShader_, nullptr, false});
            } else {
                streamOitClearShader_.reset();
                streamOitMeshShader_.reset();
                streamOitFragmentShader_.reset();
                streamOitClearPipeline_.reset();
                streamOitPipeline_.reset();
            }
            if (toonFeatureOverlayEnabled()) {
                shaderJobs.push_back({kMeshletStreamShaderModuleName, "gpuDrivenStreamAssetToonOverlayMeshMain", true, &streamToonOverlayMeshShader_, nullptr, false});
                if (tessellationEnabled()) {
                    shaderJobs.push_back({kMeshletStreamShaderModuleName, kMeshletStreamFragmentEntryPoint, false, &streamToonOverlayFragmentShader_, nullptr, false});
                } else {
                    streamToonOverlayFragmentShader_.reset();
                }
            } else {
                streamToonOverlayMeshShader_.reset();
                streamToonOverlayFragmentShader_.reset();
                streamToonOverlayPipeline_.reset();
            }
            shaderJobs.push_back({kMeshletStreamShaderModuleName, kMeshletStreamCullResetEntryPoint, false, &streamCullResetShader_});
            shaderJobs.push_back({kMeshletStreamShaderModuleName, kMeshletStreamInstanceCullEntryPoint, false, &streamInstanceCullShader_});
        }
        hzbSpdWaveShader_.reset();
        hzbSpdWavePipeline_.reset();
        if (supportsHzbSpdWaveOps(device.capabilities())) {
            shaderJobs.push_back({kHZBSPDModule, kHZBSPDEntryPoint, false, &hzbSpdWaveShader_, &spdWaveDefine, false});
        }
        static constexpr std::array<const char*, 14> kStreamClusterRasterEntries = {
            "streamClusterRasterMain", "streamClusterRasterLegacyMain", "streamClusterRasterPlaneMain",
            "streamClusterRasterCooperativeMain", "streamClusterRasterWorkBinsMain", "streamClusterRasterWorkControlMain",
            "streamClusterRasterGroup32Main", "streamClusterRasterGroup64Main", "streamClusterRasterGroup128Main",
            "streamClusterRasterGroup32MicroMain", "streamClusterRasterGroup32ScanlineMain", "streamClusterRasterGroup32AdaptiveMain",
            "streamClusterRasterGroup32x2Main", "streamClusterRasterGroup32x2FastMain",
        };
        static constexpr std::array<const char*, 2> kStreamWorkloadEntries = {
            "streamWorkloadResetMain", "streamWorkloadMain",
        };
        std::array<bool, 14> enabledStreamRasterEntries{};
        if (useHybridRaster) {
            const auto fastPath = requestedSoftwareRasterFastPath();
            if (!fastPath) {
                log = "VisibilityBufferPass: unknown softwareRasterFastPath (expected off, micro, scanline, or adaptive)";
                return makeError(Error::InvalidArgument);
            }
            shaderJobs.push_back({kMeshletStreamShaderModuleName, "streamClusterPrepareMain", false, &streamClusterPrepareShader_, nullptr, false});
            shaderJobs.push_back({kMeshletStreamShaderModuleName, "streamClusterCullMain", false, &streamClusterCullShader_, nullptr, false});
            shaderJobs.push_back({kMeshletStreamShaderModuleName, "streamClusterBinMain", false, &streamClusterBinShader_, nullptr, false});
            shaderJobs.push_back({kMeshletStreamShaderModuleName, "streamClusterCullP0Main", false, &streamClusterCullP0Shader_, nullptr, false});
            shaderJobs.push_back({kMeshletStreamShaderModuleName, "streamClusterBinP0Main", false, &streamClusterBinP0Shader_, nullptr, false});
            const char* experiment = std::getenv("METALLIC_SW_GROUP_EXPERIMENT");
            const bool experiments = experiment && std::strcmp(experiment, "1") == 0;
            const bool compileFastPaths = experiments || *fastPath != 0u ||
                boolProperty(&properties(), "softwareRasterCompileFastPathVariants", false);
            const bool supportsWave32 = supportsStreamRasterWave32(device);
            if (*fastPath != 0u && !supportsWave32) {
                log = "softwareRasterFastPath requires fixed wave32";
                return makeError(Error::Unsupported);
            }
            for (size_t i = 0; i < streamClusterRasterShaders_.size(); ++i) {
                if (i >= 6) {
                    if (!supportsWave32) {
                        if (experiments) {
                            log = "SW group experiment requires fixed wave32";
                            return makeError(Error::Unsupported);
                        }
                        continue; // Production falls back to the 128-thread path.
                    }
                    if (i >= 9 && i < 12) {
                        if (!compileFastPaths) { continue; }
                    } else if (i != 6 && i < 12 && !experiments) {
                        continue;
                    }
                }
                enabledStreamRasterEntries[i] = true;
                shaderJobs.push_back({
                    i >= 6 ? "Features/GPUDriven/GPUDrivenStreamGroupRaster"
                        : i >= 4 ? "Features/GPUDriven/GPUDrivenStreamWorkRaster"
                        : kMeshletStreamShaderModuleName,
                    kStreamClusterRasterEntries[i], false, &streamClusterRasterShaders_[i], nullptr, false});
            }
            for (size_t i = 0; i < kStreamWorkloadEntries.size(); ++i) {
                shaderJobs.push_back({"Features/GPUDriven/GPUDrivenStreamWorkload", kStreamWorkloadEntries[i], false, &streamWorkloadShaders_[i], nullptr, false});
            }
        }

        auto* inheritedDependencyTracker = ScopedShaderDependencyCapture::current();
        const auto* inheritedPreparedShaders = ScopedPreparedHotReloadShaders::current();
        const auto runShaderJob = [&](ShaderJob& job) {
            ScopedPreparedHotReloadShaders preparedScope(inheritedPreparedShaders);
            ScopedShaderDependencyCapture dependencyScope(inheritedDependencyTracker);
            const auto shaderCompileBegin = GPUDrivenCompileClock::now();
            ShaderCompileResult compileResult;
            const char* capabilities[] = {
                "spvMeshShadingEXT",
                "spvGroupNonUniformBallot",
            };
            std::vector<SlangMacroDefine> defines;
            if (job.macroDefine) { defines.push_back(*job.macroDefine); }
            std::vector<const char*> searchPaths;
            if (coverageShaderOptions_.customCoverage && std::string_view(job.moduleName) == kMeshletStreamShaderModuleName) {
                defines.push_back({"METALLIC_CUSTOM_COVERAGE", "1"});
                searchPaths.push_back(coverageShaderOptions_.coverageInclude.c_str());
            }
            job.result = ShaderRegistry::instance().getShader(SlangShaderDesc{
                .moduleName = job.moduleName,
                .entryPointName = job.entryPoint,
                .searchPath = kTriangleShaderSearchPath,
                .additionalSearchPaths = searchPaths,
                .capabilities = {job.meshShadingShader ? capabilities : nullptr, job.meshShadingShader
                        ? static_cast<uint32_t>(std::size(capabilities))
                        : 0u},
                .macroDefines = defines,
            }, compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
            if (!job.result) {
                job.diagnostics += "compileSlangShaderToSpirv(";
                job.diagnostics += job.moduleName;
                job.diagnostics += ".";
                job.diagnostics += job.entryPoint;
                job.diagnostics += ") returned ";
                job.diagnostics += resultToString(job.result);
                if (!compileResult.diagnostics.empty()) {
                    job.diagnostics += ": ";
                    job.diagnostics += compileResult.diagnostics;
                }
                job.diagnostics += '\n';
                return;
            }
            job.debugName = std::string(job.moduleName) + "." + job.entryPoint;
            job.result = ShaderRegistry::instance().getShaderModule(device, ShaderModuleDesc{
                .spirv = compileResult.spirv,
                .debugName = job.debugName.c_str(),
            }).transform([&](auto rhiValue) {
                job.compiledModule = std::move(rhiValue);
            });
            if (!job.result) {
                job.diagnostics += resultMessage(
                    std::string("createShaderModule(VisibilityBufferPass ") + job.entryPoint + ")",
                    job.result);
                job.diagnostics += '\n';
                return;
            }
            job.elapsedMs = std::chrono::duration<double, std::milli>(GPUDrivenCompileClock::now() - shaderCompileBegin).count();
        };

        const size_t hardwareThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t shaderWorkers = std::min<size_t>(shaderJobs.size(), std::clamp<size_t>(hardwareThreads, 1, 8));
        if (inheritedPreparedShaders == nullptr && shaderJobs.size() > 1) {
            const auto batchBegin = GPUDrivenCompileClock::now();
            static constexpr const char* kMeshCapabilities[] = {
                "spvMeshShadingEXT",
                "spvGroupNonUniformBallot",
            };
            std::vector<std::vector<SlangMacroDefine>> jobDefines(shaderJobs.size());
            std::vector<std::vector<const char*>> jobSearchPaths(shaderJobs.size());
            std::vector<SlangShaderDesc> descs;
            descs.reserve(shaderJobs.size());
            for (size_t i = 0; i < shaderJobs.size(); ++i) {
                const auto& job = shaderJobs[i];
                if (job.macroDefine) { jobDefines[i].push_back(*job.macroDefine); }
                if (coverageShaderOptions_.customCoverage && std::string_view(job.moduleName) == kMeshletStreamShaderModuleName) {
                    jobDefines[i].push_back({"METALLIC_CUSTOM_COVERAGE", "1"});
                    jobSearchPaths[i].push_back(coverageShaderOptions_.coverageInclude.c_str());
                }
                descs.push_back(SlangShaderDesc{
                    .moduleName = job.moduleName,
                    .entryPointName = job.entryPoint,
                    .searchPath = kTriangleShaderSearchPath,
                    .additionalSearchPaths = jobSearchPaths[i],
                    .capabilities = {job.meshShadingShader ? kMeshCapabilities : nullptr,
                        job.meshShadingShader ? static_cast<uint32_t>(std::size(kMeshCapabilities)) : 0u},
                    .macroDefines = jobDefines[i],
                });
            }
            std::string batchLog;
            auto batch = ShaderRegistry::instance().getWarmupShaders(
                descs, {.jobs = shaderWorkers, .shareSessions = true}, batchLog);
            if (!batch) {
                log += batchLog;
                return makeError(batch.error());
            }
            const double batchMs = std::chrono::duration<double, std::milli>(
                GPUDrivenCompileClock::now() - batchBegin).count();
            for (size_t i = 0; i < shaderJobs.size(); ++i) {
                auto& job = shaderJobs[i];
                job.debugName = std::string(job.moduleName) + "." + job.entryPoint;
                job.result = ShaderRegistry::instance().getShaderModule(device, ShaderModuleDesc{
                    .spirv = batch->shaders[i].spirv,
                    .debugName = job.debugName.c_str(),
                }).transform([&](auto rhiValue) {
                    job.compiledModule = std::move(rhiValue);
                });
                if (!job.result) {
                    job.diagnostics += resultMessage(
                        std::string("createShaderModule(VisibilityBufferPass ") + job.entryPoint + ")",
                        job.result);
                    job.diagnostics += '\n';
                }
                job.elapsedMs = batchMs;
            }
        } else if (shaderWorkers > 1) {
            std::atomic<size_t> nextJob{0};
            std::vector<std::jthread> workers;
            workers.reserve(shaderWorkers);
            for (size_t worker = 0; worker < shaderWorkers; ++worker) {
                workers.emplace_back([&] {
                    for (;;) {
                        const size_t slot = nextJob.fetch_add(1, std::memory_order_relaxed);
                        if (slot >= shaderJobs.size()) { return; }
                        runShaderJob(shaderJobs[slot]);
                    }
                });
            }
        } else {
            for (auto& job : shaderJobs) {
                runShaderJob(job);
            }
        }
        for (auto& job : shaderJobs) {
            if (!job.diagnostics.empty()) { log += job.diagnostics; }
            if (!job.result) { return job.result; }
            shaderHashes_[job.debugName] = std::to_string(job.compiledModule->inputSpirvHash());
            *job.shader = std::move(job.compiledModule);
            if (job.logStage) {
                spdlog::info("[VisibilityBufferPass] Compile stage 'Slang {}' completed in {:.2f} ms",
                    job.entryPoint, job.elapsedMs);
            }
        }

        auto createCompute = [&](ShaderModule& shader, std::unique_ptr<ComputePipeline>& pipeline, const char* label) {
            const auto pipelineBegin = GPUDrivenCompileClock::now();
            Result<> result = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
                .computeShader = {&shader, "main"},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(GPUDrivenPreviewUserPush),
            }).transform([&](auto rhiValue) { pipeline = std::move(rhiValue); });
            if (!result || pipeline == nullptr) {
                log += resultMessage(std::string("createComputePipeline(VisibilityBufferPass ") + label + ")", result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }
            logGPUDrivenCompileStage(std::string("compute pipeline ") + label, pipelineBegin);
            return result;
        };

        Result<> result = createCompute(*resetShader_, resetPipeline_, "reset");
        if (!result) {
            return result;
        }
        result = createCompute(*instanceCullShader_, instanceCullPipeline_, "instance cull");
        if (!result) {
            return result;
        }
        result = createCompute(*hzbShader_, hzbPipeline_, "HZB");
        if (!result) {
            return result;
        }
        result = createCompute(*hzbSpdShader_, hzbSpdPipeline_, "SPD HZB");
        if (!result) { return result; }
        if (hzbSpdWaveShader_) {
            result = createCompute(*hzbSpdWaveShader_, hzbSpdWavePipeline_, "SPD HZB wave ops");
            if (!result) { return result; }
        }
        auto createStreamCompute = [&](ShaderModule& shader,
                                       std::unique_ptr<ComputePipeline>& pipeline,
                                       const char* label) -> Result<> {
            Result<> streamResult = ShaderRegistry::instance().getComputePipeline(device, ComputePipelineDesc{
                .computeShader = {&shader, "main"},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(MeshletStreamUserPush),
            }).transform([&](auto rhiValue) { pipeline = std::move(rhiValue); });
            if (!streamResult || pipeline == nullptr) {
                log += resultMessage(
                    std::string("createComputePipeline(VisibilityBufferPass stream ") +
                        label + ")",
                    streamResult);
                log += '\n';
                return streamResult ? makeError(Error::Failure) : streamResult;
            }
            return {};
        };
        if (useHybridRaster) {
            result = createStreamCompute(*streamClusterPrepareShader_, streamClusterPreparePipeline_, "cluster candidates");
            if (!result) { return result; }
            result = createStreamCompute(*streamClusterCullShader_, streamClusterCullPipeline_, "cluster cull");
            if (!result) { return result; }
            result = createStreamCompute(*streamClusterBinShader_, streamClusterBinPipeline_, "cluster bin");
            if (!result) { return result; }
            result = createStreamCompute(*streamClusterCullP0Shader_, streamClusterCullP0Pipeline_, "P0 cluster cull");
            if (!result) { return result; }
            result = createStreamCompute(*streamClusterBinP0Shader_, streamClusterBinP0Pipeline_, "P0 cluster bin");
            if (!result) { return result; }
            for (size_t i = 0; result && i < streamClusterRasterShaders_.size(); ++i) {
                if (!enabledStreamRasterEntries[i]) { continue; }
                result = createStreamCompute(*streamClusterRasterShaders_[i], streamClusterRasterPipelines_[i], kStreamClusterRasterEntries[i]);
            }
            for (size_t i = 0; result && i < kStreamWorkloadEntries.size(); ++i) {
                result = createStreamCompute(*streamWorkloadShaders_[i], streamWorkloadPipelines_[i], kStreamWorkloadEntries[i]);
            }
            if (!result) { return result; }
        }
        result = createStreamCompute(
            *streamCullResetShader_,
            streamCullResetPipeline_,
            "cull reset");
        if (result) {
            result = createStreamCompute(
                *streamInstanceCullShader_,
                streamInstanceCullPipeline_,
                "instance cull");
        }
        if (!result) {
            return result;
        }
        GraphicsPipelineDesc pipelineDesc{
            .taskShader = {streamTaskShader_.get()},
            .meshShader = {streamMeshShader_.get()},
            .fragmentShader = {streamFragmentShader_.get()},
            .colorFormats = {Format::R32Uint, Format::RGBA32Sfloat, Format::RGBA8Unorm},
            .colorAttachmentCount = tessellationEnabled() ? 3u : 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = RasterizationState{
                .cullMode = CullMode::None,
                .frontFace = FrontFace::CounterClockwise,
            },
            .depthStencil = DepthStencilState{
                .depthTestEnable = true,
                .depthWriteEnable = true,
                .depthCompareOp = depthCompareOp(),
            },
            .usesBindlessHeap = true,
        };
        result = ShaderRegistry::instance().getGraphicsPipeline(device, pipelineDesc).transform([&](auto rhiValue) { streamVisibilityPipeline_ = std::move(rhiValue); });
        if (!result || streamVisibilityPipeline_ == nullptr) {
            log += resultMessage(
                "createGraphicsPipeline(VisibilityBufferPass stream visibility)",
                result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        if (streamEnabled_ && !tessellationEnabled() &&
            streamOpaqueMeshShader_ && streamOpaqueTwoSidedMeshShader_ &&
            streamAlphaMeshShader_ && streamOpaqueFragmentShader_) {
            GraphicsPipelineDesc opaqueDesc{
                .meshShader = {streamOpaqueMeshShader_.get()},
                .fragmentShader = {streamOpaqueFragmentShader_.get()},
                .colorFormats = {Format::R32Uint},
                .colorAttachmentCount = 1u,
                .depthStencilFormat = Format::D32Sfloat,
                .rasterization = RasterizationState{
                    .cullMode = CullMode::Back,
                    .frontFace = FrontFace::CounterClockwise,
                },
                .depthStencil = DepthStencilState{
                    .depthTestEnable = true,
                    .depthWriteEnable = true,
                    .depthCompareOp = depthCompareOp(),
                },
                .usesBindlessHeap = true,
            };
            result = ShaderRegistry::instance().getGraphicsPipeline(device, opaqueDesc).transform(
                [&](auto rhiValue) { streamOpaqueVisibilityPipeline_ = std::move(rhiValue); });
            if (!result || streamOpaqueVisibilityPipeline_ == nullptr) {
                log += resultMessage("createGraphicsPipeline(VisibilityBufferPass stream opaque visibility)", result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }
            GraphicsPipelineDesc opaqueTwoSidedDesc = opaqueDesc;
            opaqueTwoSidedDesc.meshShader = {streamOpaqueTwoSidedMeshShader_.get()};
            opaqueTwoSidedDesc.rasterization.cullMode = CullMode::None;
            result = ShaderRegistry::instance().getGraphicsPipeline(device, opaqueTwoSidedDesc).transform(
                [&](auto rhiValue) { streamOpaqueTwoSidedVisibilityPipeline_ = std::move(rhiValue); });
            if (!result || streamOpaqueTwoSidedVisibilityPipeline_ == nullptr) {
                log += resultMessage("createGraphicsPipeline(VisibilityBufferPass stream opaque 2-sided visibility)", result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }
            GraphicsPipelineDesc alphaDesc = pipelineDesc;
            alphaDesc.meshShader = {streamAlphaMeshShader_.get()};
            result = ShaderRegistry::instance().getGraphicsPipeline(device, alphaDesc).transform(
                [&](auto rhiValue) { streamAlphaVisibilityPipeline_ = std::move(rhiValue); });
            if (!result || streamAlphaVisibilityPipeline_ == nullptr) {
                log += resultMessage("createGraphicsPipeline(VisibilityBufferPass stream alpha visibility)", result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }
            if (streamMaskedMeshShader_ && streamMaskedFragmentShader_) {
                GraphicsPipelineDesc maskedDesc = opaqueTwoSidedDesc;
                maskedDesc.meshShader = {streamMaskedMeshShader_.get()};
                maskedDesc.fragmentShader = {streamMaskedFragmentShader_.get()};
                result = ShaderRegistry::instance().getGraphicsPipeline(device, maskedDesc).transform(
                    [&](auto rhiValue) { streamMaskedVisibilityPipeline_ = std::move(rhiValue); });
                if (!result || streamMaskedVisibilityPipeline_ == nullptr) {
                    log += resultMessage("createGraphicsPipeline(VisibilityBufferPass stream masked visibility)", result);
                    log += '\n';
                    return result ? makeError(Error::Failure) : result;
                }
            }
        }
        if (streamEnabled_ && oitAlphaBlendEnabled()) {
            result = createStreamCompute(*streamOitClearShader_, streamOitClearPipeline_, "OIT clear");
            if (!result) { return result; }
            GraphicsPipelineDesc oitPipelineDesc{
                .meshShader = {streamOitMeshShader_.get()},
                .fragmentShader = {streamOitFragmentShader_.get()},
                .colorAttachmentCount = 0u,
                .depthStencilFormat = Format::D32Sfloat,
                .rasterization = RasterizationState{
                    .cullMode = CullMode::None,
                    .frontFace = FrontFace::CounterClockwise,
                },
                .depthStencil = DepthStencilState{
                    .depthTestEnable = true,
                    .depthWriteEnable = false,
                    .depthCompareOp = depthCompareOp(),
                },
                .usesBindlessHeap = true,
            };
            result = ShaderRegistry::instance().getGraphicsPipeline(device, oitPipelineDesc).transform([&](auto rhiValue) { streamOitPipeline_ = std::move(rhiValue); });
            if (!result || streamOitPipeline_ == nullptr) {
                log += resultMessage(
                    "createGraphicsPipeline(VisibilityBufferPass stream OIT)",
                    result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }
        }
        if (streamEnabled_ && toonFeatureOverlayEnabled()) {
            ShaderModule* overlayFrag = streamToonOverlayFragmentShader_ != nullptr
                ? streamToonOverlayFragmentShader_.get()
                : streamFragmentShader_.get();
            GraphicsPipelineDesc overlayPipelineDesc{
                .meshShader = {streamToonOverlayMeshShader_.get()},
                .fragmentShader = {overlayFrag},
                .colorFormats = {Format::R32Uint},
                .colorAttachmentCount = 1u,
                .depthStencilFormat = Format::D32Sfloat,
                .rasterization = RasterizationState{
                    .cullMode = CullMode::None,
                    .frontFace = FrontFace::CounterClockwise,
                },
                .depthStencil = DepthStencilState{
                    .depthTestEnable = true,
                    .depthWriteEnable = true,
                    .depthCompareOp = depthCompareOp(),
                },
                .usesBindlessHeap = true,
            };
            result = ShaderRegistry::instance().getGraphicsPipeline(device, overlayPipelineDesc).transform([&](auto rhiValue) { streamToonOverlayPipeline_ = std::move(rhiValue); });
            if (!result || streamToonOverlayPipeline_ == nullptr) {
                log += resultMessage("createGraphicsPipeline(VisibilityBufferPass stream toon overlay)", result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }
        }
        return {};
    }

    GPUDrivenPreviewFrameSlotResources& activeFrameResources()
    {
        return frameSlotResources_[activeFrameSlot_];
    }

    const GPUDrivenPreviewFrameSlotResources& activeFrameResources() const
    {
        return frameSlotResources_[activeFrameSlot_];
    }

    GPUSceneViewDesc gpuSceneViewResourceDesc(
        uint32_t width,
        uint32_t height) const
    {
        constexpr uint32_t visibleMeshletCapacity = 1u;
        GPUSceneViewDesc desc{
            .frameSlotCount = std::max(frameSlotCount_, 1u),
            .instanceCapacity = std::max(instanceCount_, 1u),
            .hzbWidth = std::max(width, 1u),
            .hzbHeight = std::max(height, 1u),
            .hzbMipCount = hzbMipCount_,
            .hzbElementCount = hzbElementCount_,
        };
        desc.visibleMeshletCapacity.fill(visibleMeshletCapacity);
        return desc;
    }

    Result<> refreshGPUSceneViewResources(std::string& log)
    {
        if (gpuSceneSubsystem_ == nullptr ||
            !gpuSceneView_.valid() ||
            frameSlotResources_.size() != frameSlotCount_) {
            log = "VisibilityBufferPass has no GPUScene View allocation to refresh";
            return makeError(Error::InvalidArgument);
        }

        uint64_t allocationId = 0;
        for (uint32_t frameSlot = 0; frameSlot < frameSlotCount_; ++frameSlot) {
            GPUSceneViewGPUResourcesView resources;
            if (!gpuSceneSubsystem_->viewGpuResources(
                    gpuSceneView_,
                    frameSlot,
                    resources)) {
                log = "VisibilityBufferPass failed to query GPUScene View resources";
                return makeError(Error::Failure);
            }
            if (allocationId == 0) {
                allocationId = resources.allocationId;
                hzbBuffers_[0] = resources.hzbHistory[0].buffer;
                hzbBuffers_[1] = resources.hzbHistory[1].buffer;
            } else if (allocationId != resources.allocationId ||
                       hzbBuffers_[0] != resources.hzbHistory[0].buffer ||
                       hzbBuffers_[1] != resources.hzbHistory[1].buffer) {
                log = "VisibilityBufferPass received inconsistent GPUScene frame-slot resources";
                return makeError(Error::Failure);
            }

            GPUDrivenPreviewFrameSlotResources& slot = frameSlotResources_[frameSlot];
            slot.instanceVisibilityBuffer = resources.instanceVisibilityStates.buffer;
            slot.visibleInstanceIdsBuffer = resources.visibleInstanceIds.buffer;
            slot.visibleInstanceCounterBuffer = resources.visibleInstanceCounter.buffer;
            for (uint32_t phaseIndex = 0;
                 phaseIndex < kGPUSceneCullPhaseCount;
                 ++phaseIndex) {
                const GPUSceneCullPhaseGPUView& phase = resources.phases[phaseIndex];
                slot.visibleMeshletBuffers[phaseIndex] = phase.visibleMeshletIds.buffer;
                slot.indirectBuffers[phaseIndex] =
                    phase.buckets.front().indirectArguments.buffer;
                for (uint32_t bucketIndex = 0;
                     bucketIndex < kGPUSceneRasterDrawBucketCount;
                     ++bucketIndex) {
                    const GPUSceneBucketGPUView& bucket = phase.buckets[bucketIndex];
                    if (bucket.indirectArguments.buffer != slot.indirectBuffers[phaseIndex] ||
                        bucket.overflow.buffer != slot.indirectBuffers[phaseIndex] ||
                        bucket.visibleMeshletCapacity !=
                            resources.desc.visibleMeshletCapacity[bucketIndex] ||
                        bucket.visibleMeshletOffset !=
                            bucketIndex * resources.desc.visibleMeshletCapacity[bucketIndex]) {
                        log = "VisibilityBufferPass received an incompatible GPUScene bucket layout";
                        return makeError(Error::Failure);
                    }
                }
            }
        }
        if (allocationId == 0 || hzbBuffers_[0] == nullptr || hzbBuffers_[1] == nullptr) {
            log = "VisibilityBufferPass received an empty GPUScene View allocation";
            return makeError(Error::Failure);
        }
        gpuSceneViewAllocationId_ = allocationId;
        return {};
    }

    Result<> ensureGPUSceneViewResources(
        uint32_t width,
        uint32_t height,
        std::string& log)
    {
        if (gpuSceneSubsystem_ == nullptr || !gpuSceneView_.valid()) {
            log = "VisibilityBufferPass requires a live GPUScene View";
            return makeError(Error::InvalidArgument);
        }
        Result<> result = gpuSceneSubsystem_->ensureViewGpuResources(
            gpuSceneView_,
            gpuSceneViewResourceDesc(width, height),
            log);
        return result ? refreshGPUSceneViewResources(log) : result;
    }

    Result<> syncGPUSceneRasterState(
        GPUSceneSubsystem& subsystem,
        std::string& log, CPUProfileScope* profile)
    {
        const GPUSceneDrawSet& drawSet = subsystem.drawSet();
        const GPUSceneGlobalBufferViews& views = subsystem.globalBufferViews();
        if (drawSet.generation == 0 || drawSet.revision == 0 ||
            !views.validFor(drawSet.generation, drawSet.revision)) {
            log = "VisibilityBufferPass requires current GPUScene metadata buffers";
            return makeError(Error::InvalidArgument);
        }
        if (!streamEnabled_ || subsystem.instances().empty() ||
            subsystem.materials().empty()) {
            log = "VisibilityBufferPass GPUScene has no drawable streamed instances";
            return makeError(Error::Failure);
        }
        if (!visibilityRecordCapacityFitsId(streamRuntime_->visibleClusterCapacity())) {
            log = "VisibilityBufferPass stream records exceed the visibility ID range";
            return makeError(Error::Failure);
        }
        if (subsystem.materials().size() >
            std::numeric_limits<uint32_t>::max() /
                kGPUSceneMaterialTextureSlotCount) {
            log = "VisibilityBufferPass GPUScene material remap is too large";
            return makeError(Error::Failure);
        }

        instanceCount_ = static_cast<uint32_t>(subsystem.instances().size());
        if (streamOwnerMask_.size() != std::max(instanceCount_, 1u)) {
            streamOwnerMask_.assign(std::max(instanceCount_, 1u), 0u);
            streamOwnerMaskRevision_ = 0;
            ++streamOwnerMaskVersion_;
            uploadedStreamOwnerMaskVersion_ = 0;
            cachedCandidateValid_ = false;
        }
        materialCount_ = static_cast<uint32_t>(subsystem.materials().size());
        materialTextureCount_ = materialCount_ * kGPUSceneMaterialTextureSlotCount;

        GPUSceneViewGPUResourcesView currentViewResources;
        if (!subsystem.viewGpuResources(gpuSceneView_, 0, currentViewResources)) {
            log = "VisibilityBufferPass could not query its GPUScene View allocation";
            return makeError(Error::Failure);
        }
        constexpr uint32_t requiredVisibleMeshletCapacity = 1u;
        bool capacityGrowth =
            instanceCount_ > currentViewResources.desc.instanceCapacity;
        for (uint32_t bucketIndex = 0;
             bucketIndex < kGPUSceneRasterDrawBucketCount;
             ++bucketIndex) {
            capacityGrowth = capacityGrowth ||
                requiredVisibleMeshletCapacity >
                    currentViewResources.desc.visibleMeshletCapacity[bucketIndex];
        }
        if (profile) {
            profile->work("instanceCount", instanceCount_);
            profile->work("materialCount", materialCount_);
            profile->work("capacityGrowth", capacityGrowth);
            profile->work("sourceDrawSetRevision", drawSet.revision);
        }
        if (capacityGrowth) {
            GPUSceneViewDesc grown = currentViewResources.desc;
            grown.instanceCapacity = std::max(
                grown.instanceCapacity,
                std::max(instanceCount_, 1u));
            for (uint32_t bucketIndex = 0;
                 bucketIndex < kGPUSceneRasterDrawBucketCount;
                 ++bucketIndex) {
                grown.visibleMeshletCapacity[bucketIndex] = std::max(
                    grown.visibleMeshletCapacity[bucketIndex],
                    requiredVisibleMeshletCapacity);
            }
            Result<> result = subsystem.ensureViewGpuResources(
                gpuSceneView_,
                grown,
                log);
            if (!result) {
                return result;
            }
            result = refreshGPUSceneViewResources(log);
            if (!result) {
                return result;
            }
        }
        return {};
    }

    Result<> ensureGPUSceneBindings(
        GPUSceneSubsystem& subsystem,
        RenderSubsystemHost& subsystemHost,
        std::string& log)
    {
        if (registry_ == nullptr || materialTextureRemapBuffer_ == nullptr ||
            cullingTargets_.depthView == nullptr) {
            log = "VisibilityBufferPass cannot bind GPUScene before consumer resources exist";
            return makeError(Error::InvalidArgument);
        }
        const GPUSceneGlobalBufferViews& views = subsystem.globalBufferViews();
        if (!views.validFor(subsystem.drawSet().generation,
                            subsystem.drawSet().revision)) {
            log = "VisibilityBufferPass cannot bind stale GPUScene global buffers";
            return makeError(Error::InvalidArgument);
        }
        const uint64_t expectedRemapBytes = rasterRemapWords(materialTextureCount_) * sizeof(uint32_t);
        const bool remapLayoutChanged =
            materialTextureRemapBuffer_->desc().size != expectedRemapBytes;
        const uint64_t expectedOwnerMaskBytes = static_cast<uint64_t>(
            std::max(instanceCount_, 1u)) * sizeof(uint32_t);
        const bool ownerMaskLayoutChanged = streamEnabled_ &&
            (streamOwnerMaskBuffer_ == nullptr ||
                streamOwnerMaskBuffer_->desc().size != expectedOwnerMaskBytes);
        const bool clusterCapacityChanged = (hybridRasterizer_ && hybridRasterizer_->clusterCapacity() !=
            std::max(1u, streamRuntime_->rasterCandidateCapacity()));
        if (!gpuSceneBindings_.drawSetGeneration &&
            !materialBindingsDirty_ &&
            bindingViewAllocationId_ == gpuSceneViewAllocationId_ &&
            !clusterCapacityChanged &&
            !remapLayoutChanged &&
            !streamEnabled_ &&
            !ownerMaskLayoutChanged) {
            return subsystem.createBindings(log).transform([&](auto value) { gpuSceneBindings_ = std::move(value); });
        }
        const auto streamDebugResources = streamEnabled_
            ? streamRuntime_->deferredGpuResources() : MeshletStreamDeferredGPUResourcesView{};
        const bool streamDebugBindingsChanged =
            streamDebugResources.visibleClusterBuffer != streamDebugResources_.visibleClusterBuffer ||
            streamDebugResources.activeGroupBuffer != streamDebugResources_.activeGroupBuffer;
        if (!clusterCapacityChanged && !remapLayoutChanged && !streamDebugBindingsChanged &&
            !materialBindingsDirty_ && bindingViewAllocationId_ == gpuSceneViewAllocationId_ &&
            !ownerMaskLayoutChanged &&
            gpuSceneBindings_.validFor(views)) {
            return {};
        }

        GPUDrivenPreviewBindingBundle replacement;
        Result<> result = createBindingBundle(
            *cullingTargets_.depthView,
            true,
            replacement,
            log);
        if (!result) {
            return result;
        }
        // A replaced GPUScene allocation contains new HZB buffers, but the
        // pass-owned screen targets still match the current extent.
        if (bindingViewAllocationId_ != gpuSceneViewAllocationId_) {
            invalidateHzbHistory();
        }
        auto retired = std::make_shared<GPUDrivenPreviewRetiredViewResources>();
        retired->hybridRasterizer = hybridRasterizer_;
        retired->registry = std::move(registry_);
        retired->tessellationBuffer = std::move(tessellationBuffer_);
        retired->materialTextureRemapBuffer =
            std::move(materialTextureRemapBuffer_);
        retired->streamOwnerMaskBuffer = std::move(streamOwnerMaskBuffer_);
        retired->hzbSpdCounterBuffer = std::move(hzbSpdCounterBuffer_);
        retired->hzbSpdResetBuffer = std::move(hzbSpdResetBuffer_);
        installBindingBundle(std::move(replacement));
        subsystemHost.retire(std::static_pointer_cast<void>(retired));
        return {};
    }

    GPUDrivenPreviewUserPush makePush(
        uint32_t passIndex = 0,
        uint32_t mipLevel = 0,
        bool projectWithCullingCamera = false) const
    {
        const GPUDrivenPreviewFrameSlotResources& slot = activeFrameResources();
        return GPUDrivenPreviewUserPush{
            .paramsBuffer = slot.paramsHandle.shaderIndex(),
            .transformBuffer = gpuSceneBindings_[GPUSceneGlobalBufferKind::Geometries].shaderIndex(),
            .instanceBuffer = gpuSceneBindings_[GPUSceneGlobalBufferKind::Instances].shaderIndex(),
            .instanceVisibilityBuffer = slot.instanceVisibilityHandle.shaderIndex(),
            .visibleInstanceIdsBuffer = slot.visibleInstanceIdsHandle.shaderIndex(),
            .visibleInstanceCounterBuffer = slot.visibleInstanceCounterHandle.shaderIndex(),
            .visibleMeshletBuffer0 = slot.visibleMeshletHandles[0].shaderIndex(),
            .visibleMeshletBuffer1 = slot.visibleMeshletHandles[1].shaderIndex(),
            .indirectBuffer0 = slot.indirectHandles[0].shaderIndex(),
            .indirectBuffer1 = slot.indirectHandles[1].shaderIndex(),
            .hzbBuffer0 = hzbHandles_[0].shaderIndex(),
            .hzbBuffer1 = hzbHandles_[1].shaderIndex(),
            // Reuse the raster-only unused color slot for the hybrid queue.
            .deferredColorBuffer = hybridRasterEnabled() && !clusterPrebinEnabled()
                ? hybridQueueHandle_.shaderIndex() : kGPUDrivenInvalidBindlessIndex,
            .depthImage = freezeCullingCamera_
                ? cullingDepthImageHandle_.shaderIndex()
                : depthImageHandle_.shaderIndex(),
            .visibilityImage = visibilityImageHandle_.shaderIndex(),
            .passIndex = passIndex,
            .mipLevel = mipLevel,
            .projectWithCullingCamera = projectWithCullingCamera ? 1u : 0u,
            .materialBuffer = gpuSceneBindings_[GPUSceneGlobalBufferKind::Materials].shaderIndex(),
            .materialTextureRemapBuffer = materialTextureRemapHandle_.shaderIndex(),
            .environmentImage = kGPUDrivenInvalidBindlessIndex,
            .environmentSHBuffer = clusterPrebinEnabled()
                ? hybridClusterHandle_.shaderIndex() : kGPUDrivenInvalidBindlessIndex,
            .streamDeferredBindingsBuffer = kGPUDrivenInvalidBindlessIndex,

            .streamOwnerMaskBuffer =
                streamEnabled_ && streamOwnerMaskHandle_.valid()
                ? streamOwnerMaskHandle_.shaderIndex()
                : kGPUDrivenInvalidBindlessIndex,
            .tessellationEdgePixels = tessellationEdgePixels(),
            .tessellationMaxFactor = tessellationMaxFactor(),
            .tessellationMaxSplitDepth = tessellationMaxSplitDepth(),
            .coverageInputs = coverageHandle_.valid() ? coverageHandle_.shaderIndex() : UINT32_MAX,
            .candidateInstanceIdsBuffer = slot.candidateInstanceIdsHandle.shaderIndex(),
            .candidateInstanceCount = slot.candidateInstanceCount,
        };
    }

    Result<> initializeInternalBuffers(CommandBuffer& commandBuffer)
    {
        if (gpuSceneSubsystem_ == nullptr || !gpuSceneView_.valid()) {
            return makeError(Error::InvalidArgument);
        }
        std::string log;
        Result<> result = gpuSceneSubsystem_->recordInitialize(
            commandBuffer,
            gpuSceneView_,
            activeFrameSlot_,
            log);
        if (!result) {
            spdlog::error("[VisibilityBufferPass] {}", log);
            return result;
        }

        // Rebuild every prepared view, including zero-light frames, before any
        // raster consumer can observe a cluster list from a previous frame.
        result = gpuSceneSubsystem_->recordLightGrid(
            commandBuffer,
            gpuSceneView_,
            activeFrameSlot_,
            lightGridDesc_,
            log);
        if (!result) {
            spdlog::error("[VisibilityBufferPass] {}", log);
            return result;
        }

        return {};
    }

    Result<> dispatchCulling(CommandBuffer& commandBuffer, uint32_t passIndex)
    {
        if (gpuSceneSubsystem_ == nullptr || passIndex >= kGPUSceneCullPhaseCount) {
            return makeError(Error::InvalidArgument);
        }
        const uint32_t instanceGroups = divideRoundUp(activeFrameResources().candidateInstanceCount, 64u);
        // gpuDrivenPreviewResetMain is an Early-only reset; Late has nothing to do
        // when no non-streamed candidate instances remain.
        const uint32_t resetGroups = passIndex == 0 ? std::max(divideRoundUp(instanceCount_, 64u), 1u) : 0u;
        if (resetGroups == 0 && instanceGroups == 0) {
            return {};
        }
        GPUDrivenPreviewUserPush push = makePush(passIndex);
        const GPUSceneInstanceCullRecordDesc desc{
            .phase = passIndex == 0
                ? GPUSceneCullPhase::Early
                : GPUSceneCullPhase::Late,
            .bindlessHeap = registry_->heap(),
            .resetPipeline = resetPipeline_.get(),
            .instanceCullPipeline = instanceCullPipeline_.get(),
            .pushData = &push,
            .pushDataSize = sizeof(push),
            .instanceGroupCountX = instanceGroups,
            .resetGroupCountX = resetGroups,
        };
        std::string log;
        Result<> result = gpuSceneSubsystem_->recordInstanceCull(
            commandBuffer,
            gpuSceneView_,
            activeFrameSlot_,
            desc,
            log);
        if (!result) {
            spdlog::error("[VisibilityBufferPass] {}", log);
        }
        return result;
    }

    Result<> drawVisibility(
        RenderGraphExecutionContext& context,
        Texture& visibilityTexture,
        TextureView& visibility,
        Texture& depthTexture,
        TextureView& depth,
        uint32_t passIndex,
        LoadOp loadOp,
        bool projectWithCullingCamera = false)
    {
        if (loadOp == LoadOp::Load) { return {}; }
        auto rasterProfile = context.profileScope(projectWithCullingCamera ? "Clear frozen visibility" : "Clear visibility");
        CommandBuffer& commandBuffer = context.commandBuffer();
        const Rect renderArea{
            .x = 0,
            .y = 0,
            .width = frameWidth_,
            .height = frameHeight_,
        };
        const RenderingAttachmentDesc visibilityAttachment{
            .view = &visibility,
            .layout = TextureLayout::ColorAttachment,
            .loadOp = loadOp,
            .storeOp = StoreOp::Store,
            .clearColor = ColorValue{0.0f, 0.0f, 0.0f, 0.0f},
        };
        TextureHandle domain = context.outputTexture("domain");
        TextureHandle debugColor = context.outputTexture("color");
        const RenderingAttachmentDesc colors[] = {visibilityAttachment, {
            .view = domain.view(), .layout = TextureLayout::ColorAttachment,
            .loadOp = loadOp, .storeOp = StoreOp::Store, .clearColor = ColorValue{-1.0f, -1.0f, 0.0f, 0.0f}}, {
            .view = debugColor.view(), .layout = TextureLayout::ColorAttachment,
            .loadOp = loadOp, .storeOp = StoreOp::Store, .clearColor = ColorValue{0.015f, 0.018f, 0.024f, 1.0f}}};
        const RenderingAttachmentDesc depthAttachment{
            .view = &depth,
            .layout = TextureLayout::DepthStencilAttachment,
            .loadOp = loadOp,
            .storeOp = StoreOp::Store,
            .clearDepth = depthClearValue(),
        };
        if (auto rendering = commandBuffer.beginRendering(RenderingDesc{
            .renderArea = renderArea,
            .colorAttachments = {colors, tessellationEnabled() && !projectWithCullingCamera ? 3u : 1u},
            .depthStencilAttachment = &depthAttachment,
        }); !rendering) { return rendering; }
        commandBuffer.endRendering();
        return {};
    }

    Result<> buildHzb(CommandBuffer& commandBuffer, bool isLate)
    {
        if (gpuSceneSubsystem_ == nullptr || hzbMipCount_ == 0) {
            return makeError(Error::InvalidArgument);
        }
        if (boolProperty(&properties(), "hzbSpd", true) &&
            frameWidth_ <= kHZBSPDMaxDimension && frameHeight_ <= kHZBSPDMaxDimension) {
            const HZBSPDUserPush push{
                .depthImage = freezeCullingCamera_ ? cullingDepthImageHandle_.shaderIndex() : depthImageHandle_.shaderIndex(),
                .hzbBuffer = hzbHandles_[frameIndex_ & 1u].shaderIndex(),
                .counterBuffer = hzbSpdCounterHandle_.shaderIndex(),
                .width = frameWidth_, .height = frameHeight_, .mipCount = hzbMipCount_};
            const GPUSceneComputeDispatchDesc dispatch{
                .pushData = &push, .pushDataSize = sizeof(push),
                .groupCountX = divideRoundUp(frameWidth_, kHZBSPDTileSize),
                .groupCountY = divideRoundUp(frameHeight_, kHZBSPDTileSize)};
            std::optional<BufferSlice> indirectArgs;
            const bool forceHardware = clusterPrebinEnabled() && !tessellationEnabled() &&
                boolProperty(&properties(), "benchmarkForceHardwareRaster", false);
            // When Late stream raster skips empty work, Early HZB already holds
            // the identical depth pyramid unless Late actually rasterized clusters.
            if (isLate && !freezeCullingCamera_ && streamEnabled_ && clusterPrebinEnabled() &&
                !tessellationEnabled() && !forceHardware && hybridRasterizer_ != nullptr) {
                auto slice = hybridRasterizer_->clusterArguments().slice(
                    {VisibilityHybridRasterizer::kLateHzbArgumentsOffset, 12});
                if (!slice) { return makeError(slice.error()); }
                indirectArgs = std::move(*slice);
            }
            const GPUSceneHZBRecordDesc desc{
                .bindlessHeap = registry_->heap(),
                .pipeline = hzbSpdWavePipeline_ && boolProperty(&properties(), "hzbSpdWaveOps", true)
                    ? hzbSpdWavePipeline_.get() : hzbSpdPipeline_.get(),
                .dispatches = std::span(&dispatch, 1), .singleDispatch = true,
                .counterBuffer = hzbSpdCounterBuffer_.get(), .counterResetSource = hzbSpdResetBuffer_.get(),
                .indirectDispatchArguments = std::move(indirectArgs)};
            std::string log;
            const Result<> result = gpuSceneSubsystem_->recordBuildHzb(
                commandBuffer, gpuSceneView_, activeFrameSlot_, desc, log);
            if (!result) { spdlog::error("[VisibilityBufferPass] {}", log); }
            return result;
        }
        std::vector<GPUDrivenPreviewUserPush> pushes;
        pushes.reserve(hzbMipCount_);
        for (uint32_t mipLevel = 0; mipLevel < hzbMipCount_; ++mipLevel) {
            pushes.push_back(makePush(0, mipLevel));
        }
        std::vector<GPUSceneComputeDispatchDesc> dispatches;
        dispatches.reserve(hzbMipCount_);
        uint32_t mipWidth = frameWidth_;
        uint32_t mipHeight = frameHeight_;
        for (uint32_t mipLevel = 0; mipLevel < hzbMipCount_; ++mipLevel) {
            dispatches.push_back(GPUSceneComputeDispatchDesc{
                .pushData = &pushes[mipLevel],
                .pushDataSize = sizeof(pushes[mipLevel]),
                .groupCountX = divideRoundUp(mipWidth, 8u),
                .groupCountY = divideRoundUp(mipHeight, 8u),
                .groupCountZ = 1,
            });
            mipWidth = std::max(1u, (mipWidth + 1u) / 2u);
            mipHeight = std::max(1u, (mipHeight + 1u) / 2u);
        }
        const GPUSceneHZBRecordDesc desc{
            .bindlessHeap = registry_->heap(),
            .pipeline = hzbPipeline_.get(),
            .dispatches = dispatches,
        };
        std::string log;
        Result<> result = gpuSceneSubsystem_->recordBuildHzb(
            commandBuffer,
            gpuSceneView_,
            activeFrameSlot_,
            desc,
            log);
        if (!result) {
            spdlog::error("[VisibilityBufferPass] {}", log);
        }
        return result;
    }

    Result<> drawComposite(CommandBuffer& commandBuffer, TextureHandle color)
    {
        // Tessellation raster writes individual generated-triangle colors into
        // the existing diagnostic target, with exactly the visibility depth test.
        if (tessellationEnabled() && previousParams_.mode == kVisibilityModeTessellatedTriangle) { return {}; }
        const Rect renderArea{
            .x = 0,
            .y = 0,
            .width = frameWidth_,
            .height = frameHeight_,
        };
        const RenderingAttachmentDesc attachment{
            .view = color.view(),
            .layout = TextureLayout::ColorAttachment,
            .loadOp = LoadOp::Clear,
            .storeOp = StoreOp::Store,
            .clearColor = ColorValue{0.015f, 0.018f, 0.024f, 1.0f},
        };
        if (auto rendering = commandBuffer.beginRendering(RenderingDesc{
            .renderArea = renderArea,
            .colorAttachments = {&attachment, 1},
        }); !rendering) { return rendering; }
        if (previousParams_.mode != kVisibilityModeNone) {
            if (auto commandResult = commandBuffer.setViewport(Viewport{
                .x = 0.0f,
                .y = 0.0f,
                .width = static_cast<float>(frameWidth_),
                .height = static_cast<float>(frameHeight_),
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
            }); !commandResult) { return commandResult; }
            commandBuffer.setScissor(renderArea);
            // Stream rasterization binds its own heap; the frozen-camera path does
            // not run a final viewport HZB dispatch to restore this pass's heap.
            if (auto commandResult = commandBuffer.bindBindlessHeap(*registry_->heap()); !commandResult) { return commandResult; }
            if (auto commandResult = commandBuffer.bindExecution((compositePipeline_)->execution()); !commandResult) { return commandResult; }
            const VisibilityBufferCompositeUserPush push{
                .paramsBuffer = activeFrameResources().paramsHandle.shaderIndex(),
                .visibilityImage = visibilityImageHandle_.shaderIndex(),
                // Frozen HZB depth belongs to the culling camera, not the debug viewport.
                .depthImage = depthImageHandle_.shaderIndex(),
                .streamRecords = streamEnabled_ ? streamDebugRecordsHandle_.shaderIndex() : kGPUDrivenInvalidBindlessIndex,
                .streamGroups = streamEnabled_ ? streamDebugGroupsHandle_.shaderIndex() : kGPUDrivenInvalidBindlessIndex,
                .shadedColors = boolProperty(&properties(), "shadedDebugColors", true) ? 1u : 0u,
            };
            if (auto commandResult = commandBuffer.pushBindlessData(&push, sizeof(push)); !commandResult) { return commandResult; }
            if (auto commandResult = commandBuffer.draw(3); !commandResult) { return commandResult; }
        }
        commandBuffer.endRendering();
        return {};
    }

    Result<> prepareGPUSceneView(
        GPUSceneSubsystem& subsystem,
        bool cameraCut,
        const RenderGraphProperties& frameProperties,
        const ViewConstants* view, CPUProfileScope* profile)
    {
        GPUSceneViewPrepareInfo prepareInfo{
            .width = frameWidth_,
            .height = frameHeight_,
            .cameraCut = cameraCut || (view != nullptr && view->frame[1] == 0),
            .freezeCullingCamera = boolProperty(
                &frameProperties,
                "freezeCullingCamera",
                false),
        };
        GPUDrivenPreviewGPUParams camera;
        // Light visibility follows the render camera even while geometry culling is frozen.
        buildParams(frameWidth_, frameHeight_, frameProperties, drawBounds_,
            instanceCount_, hzbMipCount_,
            frameIndex_, hzbValid_, nullptr, camera);
        if (view != nullptr) { camera.culling = view->current; }
        lightGridDesc_ = ClusterLightGridDesc{
            .width = frameWidth_,
            .height = frameHeight_,
            .eye = float3(camera.culling.eye[0], camera.culling.eye[1], camera.culling.eye[2]),
            .center = float3(camera.culling.center[0], camera.culling.center[1], camera.culling.center[2]),
            .up = float3(camera.culling.upProjection[0], camera.culling.upProjection[1], camera.culling.upProjection[2]),
            // Light coverage always uses the current render aspect.
            .aspect = std::max(camera.culling.viewport[0], 0.001f),
            .fovRadians = std::clamp(camera.culling.viewport[3], 0.017453292f, 3.12413936f),
            .zNear = std::max(camera.culling.clipOrtho[0], 0.0001f),
            .zFar = std::max(camera.culling.clipOrtho[1], std::max(camera.culling.clipOrtho[0], 0.0001f) + 0.0001f),
            .orthoHeight = camera.culling.upProjection[3] > 0.5f
                ? std::max(camera.culling.clipOrtho[2], 0.0002f) : 0.0f,
            .jitterGuardPixels = boolProperty(&frameProperties, "temporalJitter", false) ? 1.0f : 0.0f,
        };
        const float guardX = 1.0f + 2.0f * lightGridDesc_.jitterGuardPixels / frameWidth_;
        const float guardY = 1.0f + 2.0f * lightGridDesc_.jitterGuardPixels / frameHeight_;
        prepareInfo.lightFrustumPlanes = gpuSceneLightFrustumPlanes(
            lightGridDesc_.eye, lightGridDesc_.center, lightGridDesc_.up,
            lightGridDesc_.aspect * guardX / guardY,
            2.0f * std::atan(std::tan(lightGridDesc_.fovRadians * 0.5f) * guardY),
            lightGridDesc_.zNear, lightGridDesc_.zFar, lightGridDesc_.orthoHeight * guardY);
        uint32_t prepareCalls = 1;
        if (!subsystem.prepareView(gpuSceneView_, prepareInfo)) {
            return makeError(Error::InvalidArgument);
        }
        const GPUSceneVisibleDrawSet* visibleDrawSet =
            subsystem.visibleDrawSet(gpuSceneView_, activeFrameSlot_);
        if (visibleDrawSet == nullptr) {
            return makeError(Error::Failure);
        }
        if (!visibleDrawSet->stats.hzbValid) {
            hzbValid_ = false;
        } else if (!hzbValid_) {
            ++prepareCalls;
            if (!subsystem.markViewHzbValid(gpuSceneView_, activeFrameSlot_, false) ||
                !subsystem.prepareView(gpuSceneView_, prepareInfo)) {
                return makeError(Error::Failure);
            }
            visibleDrawSet = subsystem.visibleDrawSet(gpuSceneView_, activeFrameSlot_);
            if (visibleDrawSet == nullptr) {
                return makeError(Error::Failure);
            }
        }
        if (profile) {
            profile->work("prepareViewCalls", prepareCalls);
            profile->work("instanceRecordsVisited", uint64_t(prepareCalls) * visibleDrawSet->stats.sourceInstanceCount);
            profile->work("lightRecordsVisited", uint64_t(prepareCalls) * visibleDrawSet->lights.sourceLightCount);
            profile->work("visibleInstances", visibleDrawSet->instances.size());
            profile->work("visibleLights", visibleDrawSet->lights.localLights.size() + visibleDrawSet->lights.unboundedLocalLights.size());
            profile->work("cameraCut", prepareInfo.cameraCut);
        }
        const uint32_t drawSetGeneration = subsystem.drawSet().generation;
        const uint64_t drawSetRevision = subsystem.drawSet().revision;
        if (drawSetRevision == 0 ||
            activeFrameResources().instanceVisibilityBuffer == nullptr ||
            activeFrameResources().indirectBuffers[0] == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        if (drawSetGeneration != gpuSceneDrawSetGeneration_) {
            gpuSceneDrawSetGeneration_ = drawSetGeneration;
            invalidateHzbHistory();
        }
        gpuSceneDrawSetRevision_ = drawSetRevision;
        std::string log;
        Result<> result = subsystem.publishViewGpuResources(
            gpuSceneView_,
            activeFrameSlot_,
            (streamEnabled_ ? streamRuntime_->frameIndex() : frameIndex_) & 1u,
            log);
        if (!result) {
            spdlog::error("[VisibilityBufferPass] {}", log);
        }
        return result;
    }

    Result<> syncRuntimeGeometry(CPUProfileRecorder* profiler)
    {
        // The graph keeps this pass alive across parameter and transform edits.
        assert(compiledScene_ != nullptr);
        const scene::Scene& runtimeScene = *compiledScene_;
        CPUProfileScope revisionProfile(profiler, "Visibility geometry revisions");
        const bool refreshMaterial = runtimeScene.materialRevision() != sceneMaterialRevision_ ||
            (sharedTextureResources_ && sharedTextureResources_->materialTextureSnapshot() != materialSnapshot_);
        materialChangedThisFrame_ = refreshMaterial;
        revisionProfile.work("materialRefresh", refreshMaterial);
        revisionProfile.work("transformRevision", runtimeScene.transformRevision());
        revisionProfile.work("visibilityRevision", runtimeScene.visibilityRevision());
        revisionProfile.work("materialRevision", runtimeScene.materialRevision());
        if (refreshMaterial) {
            if (device_ == nullptr) { return makeError(Error::InvalidArgument); }
            std::string log;
            const bool materialChanged = runtimeScene.materialRevision() != sceneMaterialRevision_;
            const auto previousViews = materialViews_;
            const auto previousTextureIndices = logicalTextureToMaterialTexture_;
            const auto result = prepareAlphaTestResources(*device_, runtimeScene, log);
            if (!result) {
                spdlog::error("[VisibilityBufferPass] Runtime material snapshot update failed: {}", log);
                return result;
            }
            // The current GPUScene and Coverage tables are bound every frame.
            // Only texture layout and tessellation data live in the binding bundle.
            const bool bindingsChanged = previousViews != materialViews_ ||
                previousTextureIndices != logicalTextureToMaterialTexture_ ||
                (materialChanged && (tessellationEnabled() ||
                    !runtimeScene.onlyMaterialParametersChangedSince(sceneMaterialRevision_)));
            if (bindingsChanged) { materialBindingsDirty_ = true; }
            if (materialChanged || bindingsChanged) { invalidateHzbHistory(); }
            sceneMaterialRevision_ = runtimeScene.materialRevision();
        }
        const bool transformsChanged = runtimeScene.transformRevision() != sceneRevision_;
        const bool visibilityChanged =
            runtimeScene.visibilityRevision() != sceneVisibilityRevision_;
        revisionProfile.work("transformRefresh", transformsChanged);
        revisionProfile.work("visibilityRefresh", visibilityChanged);
        if (!transformsChanged && !visibilityChanged) {
            return {};
        }

        if (transformsChanged) {
            drawBounds_ = runtimeScene.bounds();
            sceneRevision_ = runtimeScene.transformRevision();
        }

        if (visibilityChanged) {
            sceneVisibilityRevision_ = runtimeScene.visibilityRevision();
        }
        invalidateHzbHistory();
        return {};
    }

    uint32_t streamCullingFlags() const
    {
        uint32_t flags = 0;
        if (boolProperty(&properties(), "instanceFrustumCull", true)) {
            flags |= 1u << 0u;
        }
        if (boolProperty(&properties(), "instanceHzbCull", true)) {
            flags |= 1u << 1u;
        }
        if (boolProperty(&properties(), "meshletFrustumCull", true)) {
            flags |= 1u << 2u;
        }
        if (boolProperty(&properties(), "meshletNormalConeCull", true)) {
            flags |= 1u << 3u;
        }
        if (boolProperty(&properties(), "meshletHzbCull", true)) {
            flags |= 1u << 4u;
        }
        // Stream raster does not render into the frozen culling target. Its live
        // render camera depth cannot prove occlusion for the frozen camera.
        if (freezeCullingCamera_) {
            flags &= ~((1u << 1u) | (1u << 4u));
        }
        return flags;
    }

    Result<> bindStreamViewResources(
        GPUSceneSubsystem& subsystem,
        TextureHandle visibility,
        TextureHandle depth,
        Buffer* viewConstantsBuffer,
        BufferHandle oitHead,
        BufferHandle oitNodes,
        bool splitHardwareBins)
    {
        if (!streamEnabled_ || streamRuntime_->bindlessHeap() == nullptr ||
            !visibility.valid() || !depth.valid()) {
            return makeError(Error::InvalidArgument);
        }
        GPUSceneViewGPUResourcesView resources;
        if (!subsystem.viewGpuResources(
                gpuSceneView_,
                activeFrameSlot_,
                resources) ||
            resources.instanceVisibilityStates.buffer == nullptr ||
            resources.visibleInstanceIds.buffer == nullptr ||
            resources.visibleInstanceCounter.buffer == nullptr ||
            resources.hzbHistory[0].buffer == nullptr ||
            resources.hzbHistory[1].buffer == nullptr) {
            return makeError(Error::InvalidArgument);
        }

        ResourceRegistry& heap = *streamRuntime_->resourceRegistry();
        streamOitHeadHandle_ = {};
        streamOitNodesHandle_ = {};
        streamSkinInstancesHandle_ = {};
        streamSkinBonesHandle_ = {};
        streamSkinWeightsHandle_ = {};
        streamSkinPageTableHandle_ = {};
        uint32_t oitNodeCap = 0u;
        uint32_t oitHeadCap = 0u;
        if (oitAlphaBlendEnabled() && oitHead.valid() && oitNodes.valid()) {
            auto oitResult = heap.storageBuffer(*oitHead.buffer()).transform([&](auto value) { streamOitHeadHandle_ = std::move(value); });
            if (oitResult) {
                oitResult = heap.storageBuffer(*oitNodes.buffer()).transform([&](auto value) { streamOitNodesHandle_ = std::move(value); });
            }
            if (!oitResult) { return oitResult; }
            oitHeadCap = static_cast<uint32_t>(oitHead.desc().size / sizeof(uint32_t));
            oitNodeCap = static_cast<uint32_t>(oitNodes.desc().size / 16ull);
        }
        streamCoverageHandle_ = {};
        if (coverageBinding_ && coverageBinding_->valueBuffer()) {
            auto coverageResult = heap.storageBuffer(*coverageBinding_->valueBuffer()).transform([&](auto value) { streamCoverageHandle_ = std::move(value); });
            if (!coverageResult) { return coverageResult; }
        }
        streamSkinInstancesHandle_ = {};
        streamSkinBonesHandle_ = {};
        streamSkinWeightsHandle_ = {};
        streamSkinPageTableHandle_ = {};
        if (const auto& skinning = streamRuntime_->streamSkinningView(); skinning.valid()) {
            auto bindSkin = [&](Buffer* buf, ResourceLease& out) -> Result<> {
                if (buf == nullptr) { return {}; }
                return heap.storageBuffer(*buf).transform([&](auto value) { out = std::move(value); });
            };
            if (auto r = bindSkin(skinning.instances, streamSkinInstancesHandle_); !r) { return r; }
            if (auto r = bindSkin(skinning.bones, streamSkinBonesHandle_); !r) { return r; }
            if (auto r = bindSkin(skinning.weights, streamSkinWeightsHandle_); !r) { return r; }
            if (auto r = bindSkin(skinning.pageTable, streamSkinPageTableHandle_); !r) { return r; }
        }
        streamViewConstantsHandle_ = {};
        if (viewConstantsBuffer != nullptr) {
            auto viewResult = heap.storageBuffer(*viewConstantsBuffer).transform([&](auto value) { streamViewConstantsHandle_ = std::move(value); });
            if (!viewResult) { return viewResult; }
        }
        Result<> instanceBinding = heap.storageBuffer(*subsystem.globalBufferViews().instances.buffer).transform([&](auto value) { streamGPUSceneInstanceHandle_ = std::move(value); });
        if (!instanceBinding) { return instanceBinding; }
        instanceBinding = heap.storageBuffer(*subsystem.globalBufferViews().materials.buffer).transform([&](auto value) { streamMaterialHandle_ = std::move(value); });
        if (instanceBinding && materialTextureRemapBuffer_) {
            instanceBinding = heap.storageBuffer(*materialTextureRemapBuffer_).transform([&](auto value) { streamMaterialTextureRemapHandle_ = std::move(value); });
        }
        if (!instanceBinding) { return instanceBinding; }
        if (hybridRasterizer_) {
            Result<> hybridResult = heap.storageBuffer(hybridRasterizer_->queueBuffer()).transform([&](auto value) { streamHybridQueueHandle_ = std::move(value); });
            if (hybridResult) { hybridResult = heap.storageBuffer(hybridRasterizer_->clusterBuffer()).transform([&](auto value) { streamHybridClusterHandle_ = std::move(value); }); }
            if (hybridResult) { hybridResult = heap.storageBuffer(hybridRasterizer_->workloadBuffer()).transform([&](auto value) { streamWorkloadHandle_ = std::move(value); }); }
            if (hybridResult) { hybridResult = heap.storageBuffer(hybridRasterizer_->pixelBuffer()).transform([&](auto value) { streamHybridPixelHandle_ = std::move(value); }); }
            if (hybridResult) { hybridResult = heap.storageBuffer(hybridRasterizer_->candidateArguments()).transform([&](auto value) { streamCandidateArgumentsHandle_ = std::move(value); }); }
            if (!hybridResult) { return hybridResult; }
        }
        if (tessellationEnabled()) {
            Result<> tessResult = heap.storageBuffer(*tessellationBuffer_).transform([&](auto value) { streamTessellationHandle_ = std::move(value); });
            if (!tessResult) { return tessResult; }
        }
        Result<> result = heap.sampledImage(*visibility.view(), TextureLayout::ShaderRead).transform([&](auto value) { streamVisibilityImageHandle_ = std::move(value); });
        if (result) {
            result = heap.sampledImage(*depth.view(), TextureLayout::ShaderRead).transform([&](auto value) { streamDepthImageHandle_ = std::move(value); });
        }
        if (result) {
            result = heap.storageBuffer(*resources.instanceVisibilityStates.buffer).transform([&](auto value) { streamInstanceVisibilityHandle_ = std::move(value); });
        }
        if (result) {
            result = heap.storageBuffer(*resources.visibleInstanceIds.buffer).transform([&](auto value) { streamVisibleInstanceIdsHandle_ = std::move(value); });
        }
        if (result) {
            result = heap.storageBuffer(*resources.visibleInstanceCounter.buffer).transform([&](auto value) { streamVisibleInstanceCounterHandle_ = std::move(value); });
        }
        for (uint32_t historyIndex = 0;
             historyIndex < streamHzbHandles_.size() && result;
             ++historyIndex) {
            result = heap.storageBuffer(*resources.hzbHistory[historyIndex].buffer).transform([&](auto value) { streamHzbHandles_[historyIndex] = std::move(value); });
        }
        if (!result) {
            return result;
        }

        const uint32_t streamRecordCapacity =
            streamRuntime_->visibleClusterCapacity();
        if (!visibilityRecordRangeFitsId(
                0u,
                streamRecordCapacity)) {
            return makeError(Error::InvalidArgument);
        }
        const bool metadataFast = boolProperty(&properties(), "metadataFastClassification", true);
        const bool fusedClassify = metadataFast && boolProperty(&properties(), "fusedClusterClassification", true);
        result = streamRuntime_->updateRasterBindings(
            MeshletStreamGPURasterBindings{
                .instanceVisibilityBuffer =
                    streamInstanceVisibilityHandle_.shaderIndex(),
                .hzbBuffer0 = streamHzbHandles_[0].shaderIndex(),
                .hzbBuffer1 = streamHzbHandles_[1].shaderIndex(),
                .depthImage = streamDepthImageHandle_.shaderIndex(),
                .visibilityImage = streamVisibilityImageHandle_.shaderIndex(),
                .visibleInstanceIdsBuffer =
                    streamVisibleInstanceIdsHandle_.shaderIndex(),
                .visibleRecordBase = 0u,
                .visibleRecordCapacity = streamRecordCapacity,
                .hzbMipCount = hzbMipCount_,
                .hzbValid = hzbValid_ ? 1u : 0u,
                .cullingFlags = streamCullingFlags(),
                .width = frameWidth_,
                .height = frameHeight_,
                .visibleInstanceCounterBuffer =
                    streamVisibleInstanceCounterHandle_.shaderIndex(),
                .gpuSceneInstanceBuffer = streamGPUSceneInstanceHandle_.shaderIndex(),
                .tessellationBuffer = tessellationEnabled() ? streamTessellationHandle_.shaderIndex() : UINT32_MAX,
                .displacementBound = tessellationDisplacementBound_,
                .classificationFlags = (!metadataFast ? 1u : 0u) | (fusedClassify ? 2u : 0u) | (splitHardwareBins ? 4u : 0u),
                .materialBuffer = streamMaterialHandle_.shaderIndex(),
                .materialTextureRemapBuffer = streamMaterialTextureRemapHandle_.shaderIndex(),
                .materialTextureCount = materialTextureCount_,
                .coverageInputs = streamCoverageHandle_.valid() ? streamCoverageHandle_.shaderIndex() : UINT32_MAX,
                .viewConstantsBuffer = streamViewConstantsHandle_.valid() ? streamViewConstantsHandle_.shaderIndex() : UINT32_MAX,
                .oitHeadBuffer = streamOitHeadHandle_.valid() ? streamOitHeadHandle_.shaderIndex() : UINT32_MAX,
                .oitNodeBuffer = streamOitNodesHandle_.valid() ? streamOitNodesHandle_.shaderIndex() : UINT32_MAX,
                .oitNodeCapacity = oitNodeCap,
                .oitHeadCapacity = oitHeadCap,
                .skinInstancesBuffer = streamSkinInstancesHandle_.valid() ? streamSkinInstancesHandle_.shaderIndex() : UINT32_MAX,
                .skinBonesBuffer = streamSkinBonesHandle_.valid() ? streamSkinBonesHandle_.shaderIndex() : UINT32_MAX,
                .skinWeightsBuffer = streamSkinWeightsHandle_.valid() ? streamSkinWeightsHandle_.shaderIndex() : UINT32_MAX,
                .skinPageTableBuffer = streamSkinPageTableHandle_.valid() ? streamSkinPageTableHandle_.shaderIndex() : UINT32_MAX,
            });
        if (!result || streamOwnerMaskBuffer_ == nullptr) {
            return result ? makeError(Error::InvalidArgument) : result;
        }
        if (uploadedStreamOwnerMaskVersion_ != streamOwnerMaskVersion_) {
            result = updateHostStorageBuffer(
                *streamOwnerMaskBuffer_,
                streamOwnerMask_.data(),
                static_cast<uint64_t>(streamOwnerMask_.size()) * sizeof(uint32_t));
            if (result) {
                uploadedStreamOwnerMaskVersion_ = streamOwnerMaskVersion_;
            }
        }
        return result;
    }

    MeshletStreamFrameDesc streamFrameDesc(
        const RenderGraphExecutionContext& context) const
    {
        const bool gpuLod = autoLodFromProperties(context.properties());
        const auto& camera = previousParams_;
        uint32_t debugMode = kMeshletStreamDebugShaded;
        switch (previewModeFromProperties(context.properties())) {
        case kGPUDrivenPreviewModeMeshlet:
            debugMode = kMeshletStreamDebugMeshlet;
            break;
        case kGPUDrivenPreviewModePrimitive:
            debugMode = kMeshletStreamDebugPrimitive;
            break;
        case kGPUDrivenPreviewModeLOD:
            debugMode = kMeshletStreamDebugLOD;
            break;
        default:
            break;
        }
        MeshletStreamFrameDesc frame{
            .width = frameWidth_,
            .height = frameHeight_,
            .displayHeight = context.displayHeight(),
            .selectedLodLevel = gpuLod
                ? kMeshletStreamNoDebugLODOverride
                : lodLevelFromProperties(context.properties()),
            .enableGpuLodSelection = gpuLod,
            .lodPixelError = cameraFloat(&context.properties(), "lodPixelError", 1.5f),
            .lodBias = cameraFloat(&context.properties(), "lodBias", 0.0f),
            .debugColorMode = debugMode,
            .camera = MeshletStreamCameraDesc{
                .eye = float3(camera.culling.eye[0], camera.culling.eye[1], camera.culling.eye[2]),
                .center = float3(camera.culling.center[0], camera.culling.center[1], camera.culling.center[2]),
                .up = float3(camera.culling.upProjection[0], camera.culling.upProjection[1], camera.culling.upProjection[2]),
                .fovDegrees = camera.culling.viewport[3] * (180.0f / 3.14159265359f),
                .znear = camera.culling.clipOrtho[0],
                .zfar = camera.culling.clipOrtho[1],
                .orthographic = camera.culling.upProjection[3] > 0.5f,
                .orthoHeight = camera.culling.clipOrtho[2],
            },
        };
        frame.renderCamera = MeshletStreamCameraDesc{
            .eye = float3(camera.render.eye[0], camera.render.eye[1], camera.render.eye[2]),
            .center = float3(camera.render.center[0], camera.render.center[1], camera.render.center[2]),
            .up = float3(camera.render.upProjection[0], camera.render.upProjection[1], camera.render.upProjection[2]),
            .fovDegrees = camera.render.viewport[3] * (180.0f / 3.14159265359f),
            .znear = camera.render.clipOrtho[0],
            .zfar = camera.render.clipOrtho[1],
            .orthographic = camera.render.upProjection[3] > 0.5f,
            .orthoHeight = camera.render.clipOrtho[2],
        };
        frame.useSeparateRenderCamera = true;
        frame.jitterX = camera.render.eye[3];
        frame.jitterY = camera.render.center[3];
        applyStreamRayLODSettings(context.properties(), frame, true);
        return frame;
    }

    Result<> dispatchStreamCulling(
        CommandBuffer& commandBuffer,
        GPUSceneCullPhase phase)
    {
        if (!streamEnabled_ || gpuSceneSubsystem_ == nullptr ||
            streamCullResetPipeline_ == nullptr ||
            streamInstanceCullPipeline_ == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        MeshletStreamUserPush push = streamRuntime_->userPush();
        push.traversalPhase = phase == GPUSceneCullPhase::Early ? 0u : 1u;
        const GPUSceneInstanceCullRecordDesc desc{
            .phase = phase,
            .bindlessHeap = streamRuntime_->bindlessHeap(),
            .resetPipeline = streamCullResetPipeline_.get(),
            .instanceCullPipeline = streamInstanceCullPipeline_.get(),
            .pushData = &push,
            .pushDataSize = sizeof(push),
            .instanceGroupCountX = divideRoundUp(streamRuntime_->rasterInstanceCandidateCount(), 64u),
            // VisibilityBufferPass leaves instanceVisibilityResetCount == 0;
            // dispatchCulling owns the Early visibility/counter reset.
            .resetGroupCountX = 0u,
        };
        std::string log;
        Result<> result = gpuSceneSubsystem_->recordInstanceCull(
            commandBuffer,
            gpuSceneView_,
            activeFrameSlot_,
            desc,
            log);
        if (!result) {
            spdlog::error("[VisibilityBufferPass] {}", log);
        }
        return result;
    }

    Result<> drawStreamVisibility(
        RenderGraphExecutionContext& context,
        Texture& visibilityTexture,
        TextureView& visibility,
        Texture& depthTexture,
        TextureView& depth,
        GPUSceneCullPhase phase,
        LoadOp loadOp)
    {
        auto rasterProfile = context.profileScope(phase == GPUSceneCullPhase::Early ? "Stream early" : "Stream late");
        CommandBuffer& commandBuffer = context.commandBuffer();
        if (!streamEnabled_ || streamVisibilityPipeline_ == nullptr ||
            streamRuntime_->bindlessHeap() == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        Result<> result = streamRuntime_->cmdPrepareVisibility(commandBuffer);
        if (!result) {
            return result;
        }
        const Rect renderArea{
            .x = 0,
            .y = 0,
            .width = frameWidth_,
            .height = frameHeight_,
        };
        const RenderingAttachmentDesc visibilityAttachment{
            .view = &visibility,
            .layout = TextureLayout::ColorAttachment,
            .loadOp = loadOp,
            .storeOp = StoreOp::Store,
            .clearColor = ColorValue{0.0f, 0.0f, 0.0f, 0.0f},
        };
        TextureHandle domain = context.outputTexture("domain");
        TextureHandle debugColor = context.outputTexture("color");
        const RenderingAttachmentDesc colors[] = {visibilityAttachment, {
            .view = domain.view(), .layout = TextureLayout::ColorAttachment,
            .loadOp = loadOp, .storeOp = StoreOp::Store, .clearColor = ColorValue{-1.0f, -1.0f, 0.0f, 0.0f}}, {
            .view = debugColor.view(), .layout = TextureLayout::ColorAttachment,
            .loadOp = loadOp, .storeOp = StoreOp::Store, .clearColor = ColorValue{0.015f, 0.018f, 0.024f, 1.0f}}};
        const RenderingAttachmentDesc depthAttachment{
            .view = &depth,
            .layout = TextureLayout::DepthStencilAttachment,
            .loadOp = loadOp,
            .storeOp = StoreOp::Store,
            .clearDepth = depthClearValue(),
        };
        const bool prebin = clusterPrebinEnabled();
        MeshletStreamUserPush push = streamRuntime_->userPush();
        const bool forceHardware = prebin && !tessellationEnabled() &&
            boolProperty(&properties(), "benchmarkForceHardwareRaster", false);
        const bool fusedClassify = prebin && !forceHardware && fusedClusterClassificationEnabled();
        const bool divertHardware = fusedClassify || boolProperty(&properties(), "cullHardwareClassification", false);
        const bool skipCullFinalize = fusedClassify && phase == GPUSceneCullPhase::Early;
        push.hybridQueueBuffer = hybridRasterEnabled() && !prebin ? streamHybridQueueHandle_.shaderIndex() : UINT32_MAX;
        push.hybridClusterBuffer = prebin ? streamHybridClusterHandle_.shaderIndex() : UINT32_MAX;
        push.traversalPhase = phase == GPUSceneCullPhase::Early ? 0u : 1u;
        push.tessellationEdgePixels = tessellationEdgePixels();
        push.tessellationMaxFactor = tessellationMaxFactor();
        push.tessellationMaxSplitDepth = tessellationMaxSplitDepth() |
            (adaptivePatchRasterEnabled() ? METALLIC_STREAM_PATCH_DEFER_LEGACY_FLAG : 0u);
        const bool async = !forceHardware && !tessellationEnabled() && prebin && boolProperty(&properties(), "asyncSoftwareRaster", true) &&
            (phase == GPUSceneCullPhase::Early || boolProperty(&properties(), "asyncLateRaster", false)) &&
            context.supportsParallelCompute();
        const bool singlePassMergeHw = (phase == GPUSceneCullPhase::Early) && prebin &&
            !tessellationEnabled() && !forceHardware && !async &&
            !freezeCullingCamera_ && !context.debugEnabled();
        const bool splitHardwareBins = splitHardwareBinsEnabled(context.debugEnabled());
        const bool overlapTlas = singlePassMergeHw &&
            context.supportsParallelCompute() &&
            streamRuntime_->topLevelBuildPending();
        auto* replay = profiling::WorkControlReplay::selected(phase == GPUSceneCullPhase::Early ? "early" : "late");
        const size_t activeRasterMode = (softwareRasterMode() == 12u && replay != nullptr) ? 6u : softwareRasterMode();
        const bool useDualWave32 = prebin && !tessellationEnabled() && !forceHardware && activeRasterMode == 12u;

        const auto runPrebin = [&](CommandBuffer& prepCommands) -> Result<> {
            auto binProfile = context.profileScope(prepCommands, "Candidates");
            const uint32_t count = streamRuntime_->visibleClusterCapacity();
            auto prepResult = hybridRasterizer_->beginClusters(prepCommands,
                forceHardware ? 0.0f : softwareRasterMaxPixels(), streamHybridPixelHandle_.shaderIndex(), count, true, true, tessellationEnabled(),
                phase == GPUSceneCullPhase::Late && !tessellationEnabled() && !forceHardware,
                splitHardwareBins, useDualWave32);
            if (!prepResult) { return prepResult; }
            if (auto commandResult = prepCommands.bindBindlessHeap(*streamRuntime_->bindlessHeap()); !commandResult) { return commandResult; }
            prepCommands.beginDebugLabel({.name = "Hybrid raster: compact stream candidates"});
            // The prepare entry uses this otherwise unused handle for its
            // indirect dispatches; raster entries retain the queue contract.
            MeshletStreamUserPush prepPush = push;
            prepPush.hybridQueueBuffer = streamCandidateArgumentsHandle_.shaderIndex();
            prepResult = hybridRasterizer_->prepareStreamClusterCandidates(prepCommands, *streamClusterPreparePipeline_, prepPush,
                streamRuntime_->activeGroupCapacity());
            prepCommands.endDebugLabel();
            if (!prepResult) { return prepResult; }
            context.debugCheckpoint(phase == GPUSceneCullPhase::Early ? "AfterStreamEarlyCandidates" : "AfterStreamLateCandidates");
            binProfile.next("Cluster cull");
            prepCommands.beginDebugLabel({.name = "Hybrid raster: cull stream clusters"});
            // Always select the matching producer and consumer; P1's classifier
            // depends on the cull stage removing all semantically forced HW.
            prepResult = hybridRasterizer_->cullStreamClusters(prepCommands,
                divertHardware ? *streamClusterCullPipeline_ : *streamClusterCullP0Pipeline_, prepPush, skipCullFinalize);
            prepPush.hybridQueueBuffer = UINT32_MAX;
            prepCommands.endDebugLabel();
            if (!prepResult) { return prepResult; }
            debugClusterBins(context, phase == GPUSceneCullPhase::Early ? "AfterStreamEarlyClusterCull" : "AfterStreamLateClusterCull", ResourceState::General);
            if (!forceHardware && !fusedClassify) {
                binProfile.next("Soft/hard classification");
                prepCommands.beginDebugLabel({.name = "Hybrid raster: classify stream clusters"});
                if (auto commandResult = prepCommands.bindExecution((divertHardware ? *streamClusterBinPipeline_ : *streamClusterBinP0Pipeline_).execution(), &prepPush, sizeof(prepPush)); !commandResult) { return commandResult; }
                prepResult = (hybridRasterizer_->candidateArguments()).slice({0, 12}).and_then([&](const auto& bufferSlice) { return prepCommands.dispatchIndirect(bufferSlice); });
                prepCommands.endDebugLabel();
                if (!prepResult) { return prepResult; }
                context.debugCheckpoint(phase == GPUSceneCullPhase::Early ? "AfterStreamEarlyClassify" : "AfterStreamLateClassify");
            }
            binProfile.next("Stable bins");
            prepResult = hybridRasterizer_->finishClusterBins(prepCommands);
            if (!prepResult) { return prepResult; }
            debugClusterBins(context, phase == GPUSceneCullPhase::Early ? "AfterStreamEarlyBins" : "AfterStreamLateBins");
            if (context.debugEnabled() && boolProperty(&properties(), "softwareRasterWorkload", false)) {
                auto diagnostic = context.profileScope(prepCommands, "SW workload replay (diagnostic)");
                if (auto commandResult = prepCommands.bindBindlessHeap(*streamRuntime_->bindlessHeap()); !commandResult) { return commandResult; }
                auto counterPush = push;
                counterPush.hybridQueueBuffer = streamWorkloadHandle_.shaderIndex();
                const PrivateBufferComputeStage workload[] = {
                    {RenderGraphResourceAccess::BufferStorageWrite, [&]() -> Result<> {
                        if (auto commandResult = prepCommands.bindExecution((streamWorkloadPipelines_[0])->execution(), &counterPush, sizeof(counterPush)); !commandResult) { return commandResult; }
                        if (auto commandResult = prepCommands.dispatch(1, 1, 1); !commandResult) { return commandResult; }
                        return {};
                    }},
                    {RenderGraphResourceAccess::BufferStorageReadWrite, [&]() {
                        if (auto commandResult = prepCommands.bindExecution((streamWorkloadPipelines_[1])->execution()); !commandResult) { return commandResult; }
                        return (hybridRasterizer_->clusterArguments()).slice({VisibilityHybridRasterizer::kSoftwareBin * 3u * sizeof(uint32_t), 12}).and_then([&](const auto& bufferSlice) { return prepCommands.dispatchIndirect(bufferSlice); });
                    }},
                };
                prepResult = recordPrivateBufferComputeStages(prepCommands, hybridRasterizer_->workloadBuffer(), workload);
                if (!prepResult) { return prepResult; }
                const DebugResourceBinding resource{.id = "hybrid." + context.passName() + ".workload",
                    .buffer = &hybridRasterizer_->workloadBuffer(), .state = ResourceState::General,
                    .size = VisibilityHybridRasterizer::kWorkloadBufferBytes};
                auto identity = softwareRasterIdentity();
                identity["counterSemantics"] = "Coverage replay; atomic attempts, not winning writes; diagnostic timings excluded";
                identity["exactCoverageSupported"] = softwareRasterMode() >= 4;
                context.debugCheckpoint(phase == GPUSceneCullPhase::Early ? "StreamEarlyWorkload" : "StreamLateWorkload",
                    std::span<const DebugResourceBinding>(&resource, 1), identity);
            }
            return {};
        };

        const auto software = [&](CommandBuffer& commands) -> Result<> {
            if (!prebin || tessellationEnabled() || forceHardware) { return {}; }
            auto profile = context.profileScope(commands, "Software raster");
            // The fork semaphore supplies availability and visibility for the
            // producer's private cluster/argument and pixel resources.
            commands.beginDebugLabel({.name = "Hybrid raster: stream software clusters"});
            // Fixed wave32 devices use the validated 32-thread strided kernel.
            // WorkControl 128 and the other comparison kernels remain explicit references.
            if (!requestedSoftwareRasterFastPath()) { return makeError(Error::InvalidArgument); }
            size_t rasterMode = activeRasterMode;
            if (rasterMode == 12u && !streamSkinInstancesHandle_.valid() &&
                previousParams_.render.upProjection[3] <= 0.5f &&
                streamClusterRasterPipelines_[13] != nullptr) {
                rasterMode = 13u; // Unskinned perspective Dual-Wave32 fast specialization.
            }
            if (!streamClusterRasterPipelines_[rasterMode]) { return makeError(Error::Unsupported); }
            const uint32_t swArgsOffset = useDualWave32
                ? VisibilityHybridRasterizer::kSoftwareDualArgsSlot * 3u * sizeof(uint32_t)
                : VisibilityHybridRasterizer::kSoftwareBin * 3u * sizeof(uint32_t);

            Result<> result;
            if (replay) {
                std::vector<profiling::WorkControlReplayBinding> bindings;
                streamRuntime_->appendReplayBindings(bindings);
                bindings.push_back({"bins", &hybridRasterizer_->clusterBuffer(), streamHybridClusterHandle_.shaderIndex()});
                bindings.push_back({"pixels", &hybridRasterizer_->pixelBuffer(), streamHybridPixelHandle_.shaderIndex()});
                bindings.push_back({"instances", gpuSceneSubsystem_->globalBufferViews().instances.buffer,
                    streamGPUSceneInstanceHandle_.shaderIndex()});
                if (streamViewConstantsHandle_.valid() && context.viewConstantsBuffer() != nullptr) {
                    bindings.push_back({"viewConstants", context.viewConstantsBuffer(),
                        streamViewConstantsHandle_.shaderIndex()});
                }
                GPUSceneViewGPUResourcesView guards;
                if (!gpuSceneSubsystem_->viewGpuResources(gpuSceneView_, activeFrameSlot_, guards)) {
                    return makeError(Error::InvalidArgument);
                }
                bindings.push_back({"hzb0", guards.hzbHistory[0].buffer, UINT32_MAX});
                bindings.push_back({"hzb1", guards.hzbHistory[1].buffer, UINT32_MAX});
                bindings.push_back({"instanceVisibility", guards.instanceVisibilityStates.buffer, UINT32_MAX});
                bindings.push_back({"visibleInstanceIds", guards.visibleInstanceIds.buffer, UINT32_MAX});
                bindings.push_back({"visibleInstanceCounter", guards.visibleInstanceCounter.buffer, UINT32_MAX});
                replay->before(commands, *streamClusterRasterPipelines_[rasterMode], *streamRuntime_->bindlessHeap(),
                    bindings, hybridRasterizer_->clusterArguments(), &push, sizeof(push), softwareRasterIdentity());
            }
            {
                profiling::NvPerfRange range(commands, phase == GPUSceneCullPhase::Early ? "WorkControl/early" : "WorkControl/late");
                if (auto commandResult = commands.bindBindlessHeap(*streamRuntime_->bindlessHeap()); !commandResult) { return commandResult; }
                if (auto commandResult = commands.bindExecution((streamClusterRasterPipelines_[rasterMode])->execution()); !commandResult) { return commandResult; }
                if (context.debugEnabled()) {
                    auto identity = softwareRasterIdentity();
                    identity["phase"] = phase == GPUSceneCullPhase::Early ? "early" : "late";
                    identity["queue"] = async ? "compute" : "graphics";
                    identity["dispatch"] = "indirect";
                    identity["argumentOffsetBytes"] = swArgsOffset;
                    identity["scope"] = "production-dispatch";
                    // Metadata only: resources on the parallel branch must not be
                    // copied through the context's graphics command buffer.
                    context.debugCheckpoint(phase == GPUSceneCullPhase::Early ? "BeforeStreamEarlySoftware" : "BeforeStreamLateSoftware",
                        {}, identity);
                }
                if (auto commandResult = commands.pushBindlessData(&push, sizeof(push)); !commandResult) { return commandResult; }
                result = (hybridRasterizer_->clusterArguments()).slice({swArgsOffset, 12}).and_then([&](const auto& bufferSlice) { return commands.dispatchIndirect(bufferSlice); });
            }
            if (replay && result) { replay->after(commands); }
            commands.endDebugLabel();
            return result;
        };
        const auto recordHardwareDraws = [&](CommandBuffer& gfxCommands) -> Result<> {
            if (!prebin) {
                if (auto r = gfxCommands.bindExecution(streamVisibilityPipeline_->execution(), &push, sizeof(push)); !r) { return r; }
                return streamRuntime_->cmdDrawMeshTasks(gfxCommands, tessellationEnabled());
            }
            if (!splitHardwareBins) {
                if (auto r = gfxCommands.bindExecution(streamVisibilityPipeline_->execution(), &push, sizeof(push)); !r) { return r; }
                return (hybridRasterizer_->clusterArguments()).slice({0, 12}).and_then(
                    [&](const auto& bufferSlice) { return gfxCommands.drawMeshTasksIndirect(bufferSlice); });
            }
            // 3-way split HW bins inside one render pass (opaque first to populate depth for alpha foliage):
            //   Bin 0: Opaque single-sided (16 B vertex, zero-discard, CullMode::Back -> 100% HW Early-Z)
            //   Bin 2: Opaque double-sided (16 B vertex, zero-discard, CullMode::None -> 100% HW Early-Z)
            //   Bin 1: Alpha-coverage + overflow fallback (Lane-0 fast alpha, CullMode::None)
            if (auto r = gfxCommands.bindExecution(streamOpaqueVisibilityPipeline_->execution(), &push, sizeof(push)); !r) { return r; }
            if (auto r = (hybridRasterizer_->clusterArguments()).slice({VisibilityHybridRasterizer::kHardwareBin * 3u * sizeof(uint32_t), 12}).and_then(
                    [&](const auto& bufferSlice) { return gfxCommands.drawMeshTasksIndirect(bufferSlice); }); !r) { return r; }
            if (auto r = gfxCommands.bindExecution(streamOpaqueTwoSidedVisibilityPipeline_->execution(), &push, sizeof(push)); !r) { return r; }
            if (auto r = (hybridRasterizer_->clusterArguments()).slice({VisibilityHybridRasterizer::kHardwareTwoSidedBin * 3u * sizeof(uint32_t), 12}).and_then(
                    [&](const auto& bufferSlice) { return gfxCommands.drawMeshTasksIndirect(bufferSlice); }); !r) { return r; }
            const bool useLeanMasked = !hasAlphaBlendMaterials_ && !coverageShaderOptions_.customCoverage &&
                streamMaskedVisibilityPipeline_ != nullptr;
            GraphicsPipeline* alphaBinPipeline = useLeanMasked
                ? streamMaskedVisibilityPipeline_.get()
                : streamAlphaVisibilityPipeline_.get();
            if (auto r = gfxCommands.bindExecution(alphaBinPipeline->execution(), &push, sizeof(push)); !r) { return r; }
            if (auto r = (hybridRasterizer_->clusterArguments()).slice({VisibilityHybridRasterizer::kHardwareAlphaBin * 3u * sizeof(uint32_t), 12}).and_then(
                    [&](const auto& bufferSlice) { return gfxCommands.drawMeshTasksIndirect(bufferSlice); }); !r) { return r; }
            // Dedicated overflow fallback slot (0 workgroups on normal frames; full culling/alpha/retry on overflow).
            if (auto r = gfxCommands.bindExecution(streamAlphaVisibilityPipeline_->execution(), &push, sizeof(push)); !r) { return r; }
            return (hybridRasterizer_->clusterArguments()).slice({VisibilityHybridRasterizer::kOverflowHardwareArgsOffset, 12}).and_then(
                [&](const auto& bufferSlice) { return gfxCommands.drawMeshTasksIndirect(bufferSlice); });
        };
        const auto hardware = [&](CommandBuffer& commands) -> Result<> {
            auto profile = context.profileScope(commands, "Hardware raster");
            commands.beginDebugLabel({.name = "Hybrid raster: stream hardware clusters"});
            if (auto rendering = commands.beginRendering(RenderingDesc{
                .renderArea = renderArea,
                .colorAttachments = {colors, tessellationEnabled() ? 3u : 1u},
                .depthStencilAttachment = &depthAttachment,
            }); !rendering) { return rendering; }
            if (auto commandResult = commands.setViewport(Viewport{
                .x = 0.0f,
                .y = 0.0f,
                .width = static_cast<float>(frameWidth_),
                .height = static_cast<float>(frameHeight_),
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
            }); !commandResult) { return commandResult; }
            commands.setScissor(renderArea);
            if (auto commandResult = commands.bindBindlessHeap(*streamRuntime_->bindlessHeap()); !commandResult) { return commandResult; }
            if (auto commandResult = recordHardwareDraws(commands); !commandResult) { return commandResult; }
            commands.endRendering();
            commands.endDebugLabel();
            return {};
        };

        const auto runVoxelRaster = [&](CommandBuffer& cmds) -> Result<> {
            if (phase != GPUSceneCullPhase::Early || !hybridRasterEnabled() ||
                !streamRuntime_->streamVoxelView().hasDefinitions()) {
                return {};
            }
            auto voxelProfile = context.profileScope(cmds, "Nanite Voxel DDA raster");
            const BufferBarrierDesc swToVoxel{
                .buffer = &hybridRasterizer_->pixelBuffer(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
            };
            if (auto r = cmds.synchronize({.buffers = {&swToVoxel, 1}}); !r) { return r; }
            // Use previous frame's completed Late HZB (which includes both triangles AND front-layer voxels)
            // so Early Voxel DDA culls occluded back-layer trees/bricks AND populates Early HZB cleanly.
            Buffer* prevHzb = hzbValid_ ? hzbBuffers_[(frameIndex_ ^ 1u) & 1u] : nullptr;
            const uint32_t prevHzbMips = prevHzb != nullptr ? hzbMipCount_ : 0u;
            return streamRuntime_->cmdRasterizeVoxels(
                cmds,
                hybridRasterizer_->pixelBuffer(),
                context.viewConstantsBuffer(),
                frameWidth_,
                frameHeight_,
                prevHzb,
                prevHzbMips);
        };
        const auto recordSinglePassMergeHw = [&](CommandBuffer& gfxCommands) -> Result<> {
            const RenderingAttachmentDesc dontCareVis{
                .view = &visibility,
                .layout = TextureLayout::ColorAttachment,
                .loadOp = LoadOp::DontCare,
                .storeOp = StoreOp::Store,
            };
            const RenderingAttachmentDesc dontCareDepth{
                .view = &depth,
                .layout = TextureLayout::DepthStencilAttachment,
                .loadOp = LoadOp::DontCare,
                .storeOp = StoreOp::Store,
            };
            {
                auto mergeProfile = context.profileScope(gfxCommands, "Raster merge");
                if (auto r = hybridRasterizer_->prepareUnconditionalResolve(gfxCommands); !r) { return r; }
                if (auto rendering = gfxCommands.beginRendering(RenderingDesc{
                    .renderArea = renderArea,
                    .colorAttachments = {&dontCareVis, 1u},
                    .depthStencilAttachment = &dontCareDepth,
                }); !rendering) { return rendering; }
                if (auto r = gfxCommands.setViewport(Viewport{
                    .x = 0.0f,
                    .y = 0.0f,
                    .width = static_cast<float>(frameWidth_),
                    .height = static_cast<float>(frameHeight_),
                    .minDepth = 0.0f,
                    .maxDepth = 1.0f,
                }); !r) { return r; }
                gfxCommands.setScissor(renderArea);
                if (auto r = hybridRasterizer_->drawUnconditionalResolve(gfxCommands); !r) { return r; }
            }
            {
                auto hwProfile = context.profileScope(gfxCommands, "Hardware raster");
                gfxCommands.beginDebugLabel({.name = "Hybrid raster: stream hardware clusters"});
                if (auto r = gfxCommands.bindBindlessHeap(*streamRuntime_->bindlessHeap()); !r) { return r; }
                if (auto r = recordHardwareDraws(gfxCommands); !r) { return r; }
                gfxCommands.endDebugLabel();
                gfxCommands.endRendering();
            }
            return {};
        };

        Result<> rasterResult;
        const bool overlapTlasEarlyAll = overlapTlas && prebin && !async && singlePassMergeHw;
        if (overlapTlasEarlyAll) {
            // Overlap Async TLAS build (which only reads read-only dynamicInstances &
            // disjoint proxyStatsBuffer, never statsBuffer) across ALL Early graphics work:
            // Candidates + Cluster cull + SW raster + Nanite Voxel DDA + Raster merge + HW raster.
            rasterResult = context.parallelCompute(
                [&](CommandBuffer& buildCommands) {
                    auto profile = context.profileScope(buildCommands, "Async TLAS build");
                    return streamRuntime_->cmdBuildTopLevelAccelerationStructure(buildCommands);
                },
                [&](CommandBuffer& gfxCommands) -> Result<> {
                    if (auto r = runPrebin(gfxCommands); !r) { return r; }
                    if (auto r = software(gfxCommands); !r) { return r; }
                    if (auto r = runVoxelRaster(gfxCommands); !r) { return r; }
                    return recordSinglePassMergeHw(gfxCommands);
                });
        } else {
            if (prebin) {
                result = runPrebin(commandBuffer);
                if (!result) { return result; }
            } else if (hybridRasterEnabled()) {
                if (auto commandResult = beginHybridRaster(commandBuffer); !commandResult) { return commandResult; }
            }
            if (async) {
                rasterResult = context.parallelCompute(software, hardware);
            } else {
                rasterResult = software(commandBuffer);
                if (rasterResult && !singlePassMergeHw) {
                    rasterResult = hardware(commandBuffer);
                }
            }
            if (rasterResult && !forceHardware) {
                CommandBuffer& postCommands = context.commandBuffer();
                if (auto r = runVoxelRaster(postCommands); !r) { return r; }
                if (singlePassMergeHw) {
                    if (overlapTlas) {
                        rasterResult = context.parallelCompute(
                            [&](CommandBuffer& buildCommands) {
                                auto profile = context.profileScope(buildCommands, "Async TLAS build");
                                return streamRuntime_->cmdBuildTopLevelAccelerationStructure(buildCommands);
                            },
                            recordSinglePassMergeHw);
                    } else {
                        rasterResult = recordSinglePassMergeHw(postCommands);
                    }
                } else {
                    auto mergeProfile = context.profileScope(postCommands, "Raster merge");
                    context.debugCheckpoint(phase == GPUSceneCullPhase::Early ? "AfterStreamEarlyRaster" : "AfterStreamLateRaster");
                    rasterResult = hybridRasterEnabled() ? hybridRasterizer_->resolve(postCommands, visibilityTexture, visibility, depthTexture, depth, prebin) : Result<>{};
                    context.debugCheckpoint(phase == GPUSceneCullPhase::Early ? "AfterStreamEarlyResolve" : "AfterStreamLateResolve");
                }
            }
        }
        if (!rasterResult) { return rasterResult; }
        if (oitAlphaBlendEnabled() && streamOitPipeline_ != nullptr && streamOitHeadHandle_.valid() && streamOitNodesHandle_.valid()) {
            CommandBuffer& oitCommands = context.commandBuffer();
            auto oitProfile = context.profileScope(oitCommands, phase == GPUSceneCullPhase::Early ? "OIT early" : "OIT late");
            oitCommands.beginDebugLabel({.name = "Visibility OIT: ALPHA_BLEND PPLL capture"});
            const TextureBarrierDesc depthReady{
                .texture = &depthTexture,
                .oldLayout = TextureLayout::DepthStencilAttachment,
                .newLayout = TextureLayout::DepthStencilAttachment,
                .before = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite},
                .after = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead},
            };
            if (auto r = oitCommands.synchronize({.textures = {&depthReady, 1}}); !r) { return r; }
            const RenderingAttachmentDesc oitDepthAttachment{
                .view = &depth,
                .layout = TextureLayout::DepthStencilAttachment,
                .loadOp = LoadOp::Load,
                .storeOp = StoreOp::Store,
            };
            if (auto rendering = oitCommands.beginRendering(RenderingDesc{
                .renderArea = renderArea,
                .colorAttachments = {},
                .depthStencilAttachment = &oitDepthAttachment,
            }); !rendering) { return rendering; }
            if (auto r = oitCommands.setViewport(Viewport{
                .x = 0.0f,
                .y = 0.0f,
                .width = static_cast<float>(frameWidth_),
                .height = static_cast<float>(frameHeight_),
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
            }); !r) { return r; }
            oitCommands.setScissor(renderArea);
            if (auto r = oitCommands.bindBindlessHeap(*streamRuntime_->bindlessHeap()); !r) { return r; }
            if (auto r = oitCommands.bindExecution(streamOitPipeline_->execution(), &push, sizeof(push)); !r) { return r; }
            if (prebin) {
                if (auto r = (hybridRasterizer_->clusterArguments()).slice({0, 12}).and_then([&](const auto& bufferSlice) { return oitCommands.drawMeshTasksIndirect(bufferSlice); }); !r) { return r; }
            } else {
                if (auto r = streamRuntime_->cmdDrawMeshTasks(oitCommands, false); !r) { return r; }
            }
            oitCommands.endRendering();
            oitCommands.endDebugLabel();
        }
        if (toonFeatureOverlayEnabled() && streamToonOverlayPipeline_ != nullptr) {
            const auto overlayVis = context.outputTexture("toonOverlayVisibility");
            const auto overlayDepth = context.outputTexture("toonOverlayDepth");
            if (overlayVis.valid() && overlayDepth.valid() &&
                overlayVis.view() != nullptr && overlayDepth.view() != nullptr) {
                CommandBuffer& overlayCommands = context.commandBuffer();
                auto overlayProfile = context.profileScope(
                    overlayCommands, phase == GPUSceneCullPhase::Early ? "ToonOverlay early" : "ToonOverlay late");
                overlayCommands.beginDebugLabel({.name = "Visibility Toon Overlay: eye/brow/lash capture"});
                const LoadOp overlayLoad = (phase == GPUSceneCullPhase::Early) ? LoadOp::Clear : LoadOp::Load;
                const RenderingAttachmentDesc overlayColorAttachment{
                    .view = overlayVis.view(),
                    .layout = TextureLayout::ColorAttachment,
                    .loadOp = overlayLoad,
                    .storeOp = StoreOp::Store,
                    .clearColor = ColorValue{0.0f, 0.0f, 0.0f, 0.0f},
                };
                const RenderingAttachmentDesc overlayDepthAttachment{
                    .view = overlayDepth.view(),
                    .layout = TextureLayout::DepthStencilAttachment,
                    .loadOp = overlayLoad,
                    .storeOp = StoreOp::Store,
                    .clearDepth = depthClearValue(),
                };
                if (auto rendering = overlayCommands.beginRendering(RenderingDesc{
                    .renderArea = renderArea,
                    .colorAttachments = {&overlayColorAttachment, 1},
                    .depthStencilAttachment = &overlayDepthAttachment,
                }); !rendering) { return rendering; }
                if (hasToonOverlayMaterials_) {
                    if (auto r = overlayCommands.setViewport(Viewport{
                        .x = 0.0f,
                        .y = 0.0f,
                        .width = static_cast<float>(frameWidth_),
                        .height = static_cast<float>(frameHeight_),
                        .minDepth = 0.0f,
                        .maxDepth = 1.0f,
                    }); !r) { return r; }
                    overlayCommands.setScissor(renderArea);
                    if (auto r = overlayCommands.bindBindlessHeap(*streamRuntime_->bindlessHeap()); !r) { return r; }
                    if (auto r = overlayCommands.bindExecution(streamToonOverlayPipeline_->execution(), &push, sizeof(push)); !r) { return r; }
                    if (prebin) {
                        if (auto r = (hybridRasterizer_->clusterArguments()).slice({0, 12}).and_then([&](const auto& bufferSlice) { return overlayCommands.drawMeshTasksIndirect(bufferSlice); }); !r) { return r; }
                    } else {
                        if (auto r = streamRuntime_->cmdDrawMeshTasks(overlayCommands, false); !r) { return r; }
                    }
                }
                overlayCommands.endRendering();
                overlayCommands.endDebugLabel();
            }
        }
        return {};
    }

    Result<> prepareAlphaTestResources(
        Device& device,
        const scene::Scene& loadedScene,
        std::string& log)
    {
        materialViews_.clear();
        logicalTextureToMaterialTexture_.clear();

        if (!sharedTextureResources_) { return makeError(Error::InvalidArgument); }
        materialSnapshot_ = sharedTextureResources_->materialTextureSnapshot();
        if (!materialSnapshot_) { return makeError(Error::InvalidArgument); }
        materialViews_.reserve(materialSnapshot_->views.size());
        for (const auto& view : materialSnapshot_->views) { materialViews_.push_back(view.get()); }
        const auto indices = sharedTextureResources_->logicalTextureIndices();
        logicalTextureToMaterialTexture_.assign(indices.begin(), indices.end());
        {
            // Raster descriptors only sample coverage and displacement. Never leave an
            // unused descriptor pointing at a reclaimable shading texture.
            std::vector<bool> pinned(materialViews_.size());
            for (const auto& material : loadedScene.materials()) {
                const auto pin = [&](int32_t logical) {
                    if (logical >= 0 && size_t(logical) < logicalTextureToMaterialTexture_.size()) {
                        const auto slot = logicalTextureToMaterialTexture_[logical];
                        if (slot < pinned.size()) { pinned[slot] = true; }
                    }
                };
                if (material.alphaMode != "OPAQUE") { pin(material.baseColorTexture.textureIndex); }
                if (material.displacementMagnitude != 0) { pin(material.displacementTexture.textureIndex); }
            }
            for (size_t i = 1; i < materialViews_.size(); ++i) {
                if (!pinned[i]) { materialViews_[i] = materialViews_[0]; }
            }
        }
        return {};
    }

    static Result<> uploadStorageBuffer(
        Device& device,
        const void* data,
        uint64_t byteSize,
        std::unique_ptr<Buffer>& outBuffer,
        std::string& log,
        std::string_view label)
    {
        if (data == nullptr || byteSize == 0) {
            log = std::string(label) + " upload data is empty";
            return makeError(Error::InvalidArgument);
        }

        Result<> result = device.createBuffer(BufferDesc{
                .size = byteSize,
                .structureStride = 0,
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            }).transform([&](auto rhiValue) { outBuffer = std::move(rhiValue); });
        if (!result || outBuffer == nullptr) {
            log += resultMessage(std::string("createBuffer(") + std::string(label) + ")", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }

        void* mapped = outBuffer->map();
        if (mapped == nullptr) {
            log = std::string(label) + " failed to map upload buffer";
            return makeError(Error::Failure);
        }
        std::memcpy(mapped, data, static_cast<size_t>(byteSize));
        outBuffer->flush({0, byteSize});
        outBuffer->unmap();
        return {};
    }

    static Result<> updateHostStorageBuffer(
        Buffer& buffer,
        const void* data,
        uint64_t byteSize)
    {
        if (data == nullptr || byteSize == 0 || byteSize > buffer.desc().size) {
            return makeError(Error::InvalidArgument);
        }
        void* mapped = buffer.map();
        if (mapped == nullptr) {
            return makeError(Error::Failure);
        }
        std::memcpy(mapped, data, static_cast<size_t>(byteSize));
        buffer.flush({0, byteSize});
        buffer.unmap();
        return {};
    }

    static Result<> allocateAndWriteBuffer(
        ResourceRegistry& heap,
        Buffer& buffer,
        ResourceLease& outHandle,
        std::string& log,
        std::string_view label)
    {
        Result<> result = heap.storageBuffer(buffer).transform([&](auto value) { outHandle = std::move(value); });
        if (!result) {
            log += resultMessage(std::string("writeStorageBuffer(VisibilityBufferPass ") +
                                     std::string(label) + ")",
                                 result);
            log += '\n';
        }
        return result;
    }

    Result<> createBindingBundle(
        TextureView& cullingDepthView,
        bool includeGPUSceneBindings,
        GPUDrivenPreviewBindingBundle& outBundle,
        std::string& log, uint32_t width = 0, uint32_t height = 0)
    {
        if (device_ == nullptr || gpuSceneSubsystem_ == nullptr ||
            frameSlotResources_.size() != frameSlotCount_ || hzbBuffers_[0] == nullptr ||
            hzbBuffers_[1] == nullptr) {
            log = "VisibilityBufferPass cannot build bindings before GPU resources "
                  "are ready";
            return makeError(Error::InvalidArgument);
        }

        width = width != 0 ? width : frameWidth_;
        height = height != 0 ? height : frameHeight_;
        GPUDrivenPreviewBindingBundle bundle;
        const uint32_t clusterCapacity = std::max({1u, 0u,
            streamEnabled_ ? streamRuntime_->rasterCandidateCapacity() : 0u});
        if (device_->capabilities().shaderBufferInt64Atomics &&
            device_->capabilities().subPixelPrecisionBits >= 1 &&
            device_->capabilities().subPixelPrecisionBits <= 8) {
            if (includeGPUSceneBindings && hybridRasterizer_ && hybridRasterizer_->supportsRenderExtent(width, height) &&
                hybridRasterizer_->clusterCapacity() == clusterCapacity) {
                bundle.hybridRasterizer = hybridRasterizer_;
            } else {
                bundle.hybridRasterizer = std::make_shared<VisibilityHybridRasterizer>();
                const Result<> hybridResult = bundle.hybridRasterizer->initialize(*device_, width, height, log, 262144, clusterCapacity);
                if (!hybridResult) { return hybridResult; }
            }
        }
        Result<> result = metallic::render::ResourceRegistry::forDevice(*device_).transform([&](auto rhiValue) { bundle.registry = std::move(rhiValue); });
        if (!result) { return result; }

        auto bindBuffer = [&](Buffer& buffer, ResourceLease& handle,
                              std::string_view label) -> Result<> {
            return allocateAndWriteBuffer(*bundle.registry, buffer, handle, log, label);
        };
        auto writeImage = [&](ResourceLease& handle, TextureView& view,
                              std::string_view label) -> Result<> {
            Result<> writeResult =
                bundle.registry->sampledImage(view, TextureLayout::ShaderRead).transform([&](auto value) { handle = std::move(value); });
            if (!writeResult) {
                log += resultMessage(std::string("writeSampledImage(VisibilityBufferPass ") +
                                         std::string(label) + ")",
                                     writeResult);
                log += '\n';
            }
            return writeResult;
        };

        if (bundle.hybridRasterizer) {
            result = bindBuffer(bundle.hybridRasterizer->queueBuffer(), bundle.hybridQueueHandle, "hybrid queue");
            if (result) { result = bindBuffer(bundle.hybridRasterizer->clusterBuffer(), bundle.hybridClusterHandle, "hybrid clusters"); }
            if (result) { result = bindBuffer(bundle.hybridRasterizer->pixelBuffer(), bundle.hybridPixelHandle, "hybrid pixels"); }
            if (!result) { return result; }
        }
        bundle.frameSlots.resize(frameSlotResources_.size());
        for (size_t frameSlot = 0; frameSlot < frameSlotResources_.size(); ++frameSlot) {
            const GPUDrivenPreviewFrameSlotResources& resources = frameSlotResources_[frameSlot];
            GPUDrivenPreviewFrameSlotBindings& bindings = bundle.frameSlots[frameSlot];
            if (resources.paramsBuffer == nullptr ||
                resources.instanceVisibilityBuffer == nullptr ||
                resources.visibleInstanceIdsBuffer == nullptr ||
                resources.visibleInstanceCounterBuffer == nullptr) {
                log = "VisibilityBufferPass frame-slot binding resource is null";
                return makeError(Error::InvalidArgument);
            }
            std::vector<uint32_t> candidateStorage(std::max(instanceCount_, 1u));
            std::unique_ptr<Buffer> candidateBuffer;
            result = uploadStorageBuffer(*device_, candidateStorage.data(),
                candidateStorage.size() * sizeof(uint32_t), candidateBuffer, log,
                "frame-slot instance candidates");
            if (!result) { return result; }
            bindings.candidateInstanceIdsBuffer = std::move(candidateBuffer);
            result = bindBuffer(*bindings.candidateInstanceIdsBuffer,
                bindings.candidateInstanceIdsHandle, "frame-slot instance candidates");
            if (!result) { return result; }
            result =
                bindBuffer(*resources.paramsBuffer, bindings.paramsHandle, "frame-slot params");
            if (!result) {
                return result;
            }
            result =
                bindBuffer(*resources.instanceVisibilityBuffer, bindings.instanceVisibilityHandle,
                           "frame-slot instance visibility");
            if (!result) {
                return result;
            }
            result =
                bindBuffer(*resources.visibleInstanceIdsBuffer, bindings.visibleInstanceIdsHandle,
                           "frame-slot visible instance IDs");
            if (!result) {
                return result;
            }
            result = bindBuffer(*resources.visibleInstanceCounterBuffer,
                                bindings.visibleInstanceCounterHandle,
                                "frame-slot visible instance counter");
            if (!result) {
                return result;
            }
            for (uint32_t phaseIndex = 0; phaseIndex < kGPUSceneCullPhaseCount; ++phaseIndex) {
                if (resources.visibleMeshletBuffers[phaseIndex] == nullptr ||
                    resources.indirectBuffers[phaseIndex] == nullptr) {
                    log = "VisibilityBufferPass cull-phase binding resource is null";
                    return makeError(Error::InvalidArgument);
                }
                result = bindBuffer(*resources.visibleMeshletBuffers[phaseIndex],
                                    bindings.visibleMeshletHandles[phaseIndex],
                                    "frame-slot visible meshlets");
                if (!result) {
                    return result;
                }
                result = bindBuffer(*resources.indirectBuffers[phaseIndex],
                                    bindings.indirectHandles[phaseIndex],
                                    "frame-slot indirect arguments");
                if (!result) {
                    return result;
                }
            }
        }

        for (uint32_t bufferIndex = 0; bufferIndex < hzbBuffers_.size(); ++bufferIndex) {
            result = bindBuffer(*hzbBuffers_[bufferIndex], bundle.hzbHandles[bufferIndex], "HZB");
            if (!result) {
                return result;
            }
        }
        result = device_->createBuffer({.size = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::Device}).transform([&](auto rhiValue) { bundle.hzbSpdCounterBuffer = std::move(rhiValue); });
        if (!result) { return result; }
        result = device_->createBuffer({.size = sizeof(uint32_t),
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload}).transform([&](auto rhiValue) { bundle.hzbSpdResetBuffer = std::move(rhiValue); });
        if (!result) { return result; }
        const uint32_t zero = 0;
        result = updateHostStorageBuffer(*bundle.hzbSpdResetBuffer, &zero, sizeof(zero));
        if (!result) { return result; }
        result = bindBuffer(*bundle.hzbSpdCounterBuffer, bundle.hzbSpdCounterHandle, "SPD HZB counter");
        if (!result) { return result; }
        if (streamEnabled_) {
            bundle.streamDebugResources = streamRuntime_->deferredGpuResources();
            if (!bundle.streamDebugResources.valid()) {
                log = "VisibilityBufferPass stream debug resources are unavailable";
                return makeError(Error::InvalidArgument);
            }
            result = bindBuffer(*bundle.streamDebugResources.visibleClusterBuffer,
                bundle.streamDebugRecordsHandle, "stream debug records");
            if (result) {
                result = bindBuffer(*bundle.streamDebugResources.activeGroupBuffer,
                    bundle.streamDebugGroupsHandle, "stream debug groups");
            }
            if (!result) { return result; }
            if (streamOwnerMask_.empty()) {
                log = "VisibilityBufferPass stream ownership mask is empty";
                return makeError(Error::InvalidArgument);
            }
            result = uploadStorageBuffer(
                *device_,
                streamOwnerMask_.data(),
                static_cast<uint64_t>(streamOwnerMask_.size()) * sizeof(uint32_t),
                bundle.streamOwnerMaskBuffer,
                log,
                "VisibilityBufferPass stream owner mask");
            if (!result) {
                return result;
            }
            result = bindBuffer(
                *bundle.streamOwnerMaskBuffer,
                bundle.streamOwnerMaskHandle,
                "stream owner mask");
            if (!result) {
                return result;
            }
        }
        result = writeImage(bundle.cullingDepthImageHandle, cullingDepthView, "culling depth");
        if (!result) {
            return result;
        }

        bundle.materialTextureHandles.resize(materialViews_.size());
        for (size_t textureIndex = 0; textureIndex < materialViews_.size(); ++textureIndex) {
            auto* textureView = materialViews_[textureIndex];
            if (textureView == nullptr) {
                log = "VisibilityBufferPass material texture view is null";
                return makeError(Error::InvalidArgument);
            }
            result =
                writeImage(bundle.materialTextureHandles[textureIndex], *textureView, "material");
            if (!result) {
                return result;
            }
        }
        if (bundle.materialTextureHandles.empty()) {
            log = "VisibilityBufferPass material texture descriptor remap is empty";
            return makeError(Error::InvalidArgument);
        }
        if (materialTextureCount_ == 0 ||
            materialTextureCount_ % kGPUSceneMaterialTextureSlotCount != 0) {
            log = "VisibilityBufferPass canonical material texture remap size is invalid";
            return makeError(Error::InvalidArgument);
        }
        std::vector<uint32_t> materialTextureRemap(
            materialTextureCount_,
            bundle.materialTextureHandles.front().shaderIndex());
        materialTextureRemap.resize(rasterRemapWords(materialTextureCount_), 0u);
        const auto textureForSlot = [](const scene::RenderMaterial& material,
                                       uint32_t slot) -> const scene::RenderTextureInfo* {
            const std::array<const scene::RenderTextureInfo*,
                             kGPUSceneMaterialTextureSlotCount> textures{
                &material.baseColorTexture,
                &material.metallicRoughnessTexture,
                &material.normalTexture,
                &material.occlusionTexture,
                &material.emissiveTexture,
                &material.transmissionTexture,
            };
            return textures[slot];
        };
        std::span<const scene::RenderMaterial> sourceMaterials;
        if (gpuSceneSource_ != nullptr) {
            sourceMaterials = gpuSceneSource_->materials();
        }
        for (uint32_t remapIndex = 0; remapIndex < materialTextureCount_; ++remapIndex) {
            const uint32_t materialIndex =
                remapIndex / kGPUSceneMaterialTextureSlotCount;
            const uint32_t textureSlot =
                remapIndex % kGPUSceneMaterialTextureSlotCount;
            if (materialIndex >= sourceMaterials.size()) {
                continue;
            }
            const int32_t logicalTextureId =
                textureForSlot(sourceMaterials[materialIndex], textureSlot)->textureIndex;
            if (logicalTextureId < 0 ||
                static_cast<size_t>(logicalTextureId) >=
                    logicalTextureToMaterialTexture_.size()) {
                continue;
            }
            const uint32_t consumerTextureIndex =
                logicalTextureToMaterialTexture_[logicalTextureId];
            if (consumerTextureIndex >= bundle.materialTextureHandles.size()) {
                continue;
            }
            materialTextureRemap[remapIndex] =
                bundle.materialTextureHandles[consumerTextureIndex].shaderIndex();
            // KTX2 sRGB is decoded by the view. KTX2 UNORM and OpenEXR RGBA32Sfloat are already linear.
            const Format viewFormat = materialViews_[consumerTextureIndex]->desc().format;
            if (compressedBlockBytes(viewFormat) != 0 || viewFormat == Format::RGBA32Sfloat) {
                materialTextureRemap[materialTextureCount_ + remapIndex / 32] |= 1u << (remapIndex % 32);
            }
        }
        result = uploadStorageBuffer(
            *device_, materialTextureRemap.data(),
            static_cast<uint64_t>(materialTextureRemap.size() * sizeof(uint32_t)),
            bundle.materialTextureRemapBuffer, log,
            "VisibilityBufferPass material texture descriptor remap");
        if (!result) {
            return result;
        }
        result = bindBuffer(*bundle.materialTextureRemapBuffer, bundle.materialTextureRemapHandle,
                            "material texture descriptor remap");
        if (!result) {
            return result;
        }

        if (includeGPUSceneBindings) {
            result = gpuSceneSubsystem_->createBindings(log).transform([&](auto value) { bundle.gpuSceneBindings = std::move(value); });
            if (!result) {
                return result;
            }
        }

        if (tessellationEnabled()) {
            result = createTessellationBuffers(bundle, log);
            if (!result) { return result; }
        }
        // Commit the logical extent only after all fallible bundle preparation.
        // DLSS downsizing must not duplicate the resolution-independent cluster pool.
        if (bundle.hybridRasterizer) {
            result = bundle.hybridRasterizer->setRenderExtent(width, height);
            if (!result) { return result; }
        }
        outBundle = std::move(bundle);
        return {};
    }

    Result<> createTessellationBuffers(GPUDrivenPreviewBindingBundle& bundle, std::string& log)
    {
        if (!gpuSceneSource_) { return makeError(Error::InvalidArgument); }
        const auto& materials = gpuSceneSource_->materials();
        const auto makeData = [&](const std::vector<ResourceLease>& handles) {
            std::vector<uint32_t> descriptors(logicalTextureToMaterialTexture_.size(), UINT32_MAX);
            for (size_t i = 0; i < descriptors.size(); ++i) {
                const uint32_t mapped = logicalTextureToMaterialTexture_[i];
                if (mapped < handles.size()) { descriptors[i] = handles[mapped].shaderIndex(); }
            }
            return buildTessellationData(materials, descriptors);
        };
        auto data = makeData(bundle.materialTextureHandles);
        for (size_t i = 0; i < materials.size(); ++i) {
            const auto& material = materials[i];
            if (material.displacementMagnitude == 0.0f || material.displacementTexture.textureIndex < 0) { continue; }
            if (streamEnabled_ && material.alphaMode != "OPAQUE") {
                log = "Streamed displacement currently requires OPAQUE materials";
                return makeError(Error::Unsupported);
            }
            if (data[16 + i * 16 + 3] == 0u) {
                log = "Displacement material " + std::to_string(i) +
                    " requires a decoded height texture within the texture budget and TEXCOORD_0";
                return makeError(Error::InvalidArgument);
            }
        }
        Result<> result = uploadStorageBuffer(*device_, data.data(), data.size() * sizeof(uint32_t),
            bundle.tessellationBuffer, log, "Tessellation patterns and materials");
        if (!result) { return result; }
        result = allocateAndWriteBuffer(*bundle.registry, *bundle.tessellationBuffer,
            bundle.tessellationHandle, log, "tessellation");
        return result;
    }

    void installBindingBundle(GPUDrivenPreviewBindingBundle&& bundle)
    {
        hybridRasterizer_ = std::move(bundle.hybridRasterizer);
        hybridQueueHandle_ = bundle.hybridQueueHandle;
        hybridClusterHandle_ = bundle.hybridClusterHandle;
        hybridPixelHandle_ = bundle.hybridPixelHandle;
        registry_ = std::move(bundle.registry);
        materialTextureRemapBuffer_ = std::move(bundle.materialTextureRemapBuffer);
        tessellationBuffer_ = std::move(bundle.tessellationBuffer);
        tessellationHandle_ = bundle.tessellationHandle;
        streamOwnerMaskBuffer_ = std::move(bundle.streamOwnerMaskBuffer);
        uploadedStreamOwnerMaskVersion_ = streamOwnerMaskBuffer_ != nullptr ? streamOwnerMaskVersion_ : 0;
        hzbSpdCounterBuffer_ = std::move(bundle.hzbSpdCounterBuffer);
        hzbSpdResetBuffer_ = std::move(bundle.hzbSpdResetBuffer);
        hzbSpdCounterHandle_ = bundle.hzbSpdCounterHandle;
        gpuSceneBindings_ = bundle.gpuSceneBindings;
        materialTextureRemapHandle_ = bundle.materialTextureRemapHandle;
        hzbHandles_ = bundle.hzbHandles;
        depthImageHandle_ = bundle.depthImageHandle;
        visibilityImageHandle_ = bundle.visibilityImageHandle;
        cullingDepthImageHandle_ = bundle.cullingDepthImageHandle;
        materialTextureHandles_ = std::move(bundle.materialTextureHandles);
        streamOwnerMaskHandle_ = bundle.streamOwnerMaskHandle;
        streamDebugRecordsHandle_ = bundle.streamDebugRecordsHandle;
        streamDebugGroupsHandle_ = bundle.streamDebugGroupsHandle;
        streamDebugResources_ = bundle.streamDebugResources;
        for (size_t frameSlot = 0; frameSlot < bundle.frameSlots.size(); ++frameSlot) {
            GPUDrivenPreviewFrameSlotResources& resources = frameSlotResources_[frameSlot];
            const GPUDrivenPreviewFrameSlotBindings& bindings = bundle.frameSlots[frameSlot];
            resources.candidateInstanceIdsBuffer = bindings.candidateInstanceIdsBuffer;
            resources.candidateInstanceIdsHandle = bindings.candidateInstanceIdsHandle;
            resources.uploadedCandidateDrawSetGeneration = 0;
            resources.uploadedCandidateVisibilityVersion = 0;
            resources.uploadedCandidateStreamMaskVersion = 0;
            resources.uploadedCandidateStreamEnabled = false;
            resources.paramsHandle = bindings.paramsHandle;
            resources.instanceVisibilityHandle = bindings.instanceVisibilityHandle;
            resources.visibleInstanceIdsHandle = bindings.visibleInstanceIdsHandle;
            resources.visibleInstanceCounterHandle = bindings.visibleInstanceCounterHandle;
            resources.visibleMeshletHandles = bindings.visibleMeshletHandles;
            resources.indirectHandles = bindings.indirectHandles;
        }
        bindingViewAllocationId_ = gpuSceneViewAllocationId_;
        materialBindingsDirty_ = false;
    }

    Result<> ensureFrameResources(
        uint32_t width,
        uint32_t height,
        RenderSubsystemHost* subsystemHost)
    {
        width = std::max(width, 1u);
        height = std::max(height, 1u);
        if (frameWidth_ == width && frameHeight_ == height) {
            return {};
        }
        if (device_ == nullptr || registry_ == nullptr || subsystemHost == nullptr) {
            return makeError(Error::InvalidArgument);
        }

        const uint32_t mipCount = computeHzbMipCount(width, height);
        const uint64_t elementCount = computeHzbElementCount(width, height, mipCount);
        GPUDrivenPreviewCullingTargets resizedCullingTargets;
        std::string log;
        Result<> result = createCullingTargets(
            *device_,
            width,
            height,
            resizedCullingTargets,
            log);
        if (!result) {
            spdlog::error("[VisibilityBufferPass] {}", log);
            return result;
        }

        const uint32_t previousHzbMipCount = hzbMipCount_;
        const uint64_t previousHzbElementCount = hzbElementCount_;
        hzbMipCount_ = mipCount;
        hzbElementCount_ = elementCount;
        result = ensureGPUSceneViewResources(width, height, log);
        if (!result) {
            hzbMipCount_ = previousHzbMipCount;
            hzbElementCount_ = previousHzbElementCount;
            spdlog::error("[VisibilityBufferPass] {}", log);
            return result;
        }

        GPUDrivenPreviewBindingBundle resizedBindings;
        result = createBindingBundle(
            *resizedCullingTargets.depthView,
            true,
            resizedBindings,
            log, width, height);
        if (!result) {
            hzbMipCount_ = previousHzbMipCount;
            hzbElementCount_ = previousHzbElementCount;
            spdlog::error("[VisibilityBufferPass] {}", log);
            return result;
        }

        auto retired = std::make_shared<GPUDrivenPreviewRetiredViewResources>();
        retired->hybridRasterizer = hybridRasterizer_;
        retired->cullingTargets = std::move(cullingTargets_);
        retired->registry = std::move(registry_);
        retired->tessellationBuffer = std::move(tessellationBuffer_);
        retired->materialTextureRemapBuffer = std::move(materialTextureRemapBuffer_);
        retired->streamOwnerMaskBuffer = std::move(streamOwnerMaskBuffer_);
        retired->hzbSpdCounterBuffer = std::move(hzbSpdCounterBuffer_);
        retired->hzbSpdResetBuffer = std::move(hzbSpdResetBuffer_);
        cullingTargets_ = std::move(resizedCullingTargets);
        installBindingBundle(std::move(resizedBindings));
        subsystemHost->retire(std::static_pointer_cast<void>(retired));

        spdlog::info(
            "[VisibilityBufferPass] Resized frame resources {}x{} -> {}x{}",
            frameWidth_,
            frameHeight_,
            width,
            height);
        frameWidth_ = width;
        frameHeight_ = height;
        frameIndex_ = 0;
        invalidateHzbHistory();
        adaptivePatchPrevHzbPopulated_ = false;
        previousCameraValid_ = false;
        // Recapture a frozen camera at the new viewport dimensions so raster
        // and streamed LOD use the same aspect ratio and pixel-error scale.
        frozenCullingCameraValid_ = false;
        cullingTargetsInitialized_ = std::make_shared<bool>(false);
        return {};
    }

    static std::filesystem::path scenePathFromProperties(const RenderGraphProperties& props)
    {
        if (props.contains("path") && props["path"].is_string()) {
            auto path = io::pathFromUtf8(props["path"].get_ref<const std::string&>());
            if (path.is_relative()) {
                path = std::filesystem::path(PROJECT_SOURCE_DIR) / path;
            }
            return path;
        }
        return kDefaultGPUDrivenScenePath;
    }

    static float finiteOr(float value, float fallback)
    {
        return std::isfinite(value) ? value : fallback;
    }

    static const RenderGraphProperties* cameraPropertiesFrom(const RenderGraphProperties& properties)
    {
        if (!properties.is_object()) {
            return nullptr;
        }
        auto iter = properties.find("camera");
        if (iter == properties.end() || !iter->is_object()) {
            return nullptr;
        }
        return &(*iter);
    }

    static float cameraFloat(
        const RenderGraphProperties* camera,
        const char* key,
        float fallback)
    {
        if (camera == nullptr) {
            return fallback;
        }
        auto iter = camera->find(key);
        if (iter == camera->end() || !iter->is_number()) {
            return fallback;
        }
        return finiteOr(iter->get<float>(), fallback);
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
            const RenderGraphProperties& component = (*iter)[index];
            if (component.is_number()) {
                values[index] = finiteOr(component.get<float>(), values[index]);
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

    static uint32_t previewModeFromProperties(const RenderGraphProperties& properties)
    {
        if (!properties.is_object()) {
            return kGPUDrivenPreviewModeMeshlet;
        }
        auto iter = properties.find("visualization");
        if (iter == properties.end()) {
            iter = properties.find("mode"); // Compatibility with saved preview settings.
        }
        if (iter == properties.end() || !iter->is_string()) {
            return kGPUDrivenPreviewModeMeshlet;
        }
        const std::string value = iter->get<std::string>();
        if (value == "primitive" || value == "perPrimitive" || value == "per primitive") {
            return kGPUDrivenPreviewModePrimitive;
        }
        if (value == "lod" || value == "lodLevel" || value == "lod level" || value == "LOD") {
            return kGPUDrivenPreviewModeLOD;
        }
        if (value == "triangle") {
            return kVisibilityModeTriangle;
        }
        if (value == "tessellatedTriangle") {
            return kVisibilityModeTessellatedTriangle;
        }
        if (value == "depth") {
            return kVisibilityModeDepth;
        }
        if (value == "coverage") {
            return kVisibilityModeCoverage;
        }
        if (value == "none" || value == "off") {
            return kVisibilityModeNone;
        }
        // Old shading modes now fall back to raw meshlet-ID visualization.
        return kGPUDrivenPreviewModeMeshlet;
    }

    static bool autoLodFromProperties(const RenderGraphProperties& properties)
    {
        return boolProperty(&properties, "autoLod",
            boolProperty(&properties, "enableGpuLodSelection", true));
    }

    static uint32_t lodLevelFromProperties(const RenderGraphProperties& properties)
    {
        if (!properties.is_object()) {
            return 0;
        }
        auto iter = properties.find("lodLevel");
        if (iter == properties.end() || !iter->is_number_integer()) {
            iter = properties.find("selectedLodLevel");
        }
        if (iter == properties.end() || !iter->is_number_integer()) {
            return 0;
        }
        return static_cast<uint32_t>(std::clamp<int64_t>(iter->get<int64_t>(), 0, 31));
    }

    static void writeParamVec3(const float3& value, float out[4], float w)
    {
        out[0] = value.x;
        out[1] = value.y;
        out[2] = value.z;
        out[3] = w;
    }

    static void buildParams(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties,
        const scene::Bounds& drawBounds,
        uint32_t instanceCount,
        uint32_t hzbMipCount,
        uint32_t frameIndex,
        bool hzbValid,
        const ViewCameraConstants* previousCullingCamera,
        GPUDrivenPreviewGPUParams& outParams)
    {
        outParams = GPUDrivenPreviewGPUParams{};
        const float3 center = drawBounds.center();
        const float3 halfExtent = (drawBounds.max - drawBounds.min) * 0.5f;
        const float radius = std::max(drawBounds.radius(), 0.01f);
        const float aspect = height == 0 ? 1.0f : static_cast<float>(width) / static_cast<float>(height);
        const float frameHalfHeight = std::max(halfExtent.y, halfExtent.x / std::max(aspect, 0.001f));
        const RenderGraphProperties* cameraProperties = cameraPropertiesFrom(properties);
        constexpr float kPi = 3.14159265358979323846f;
        const float fovDegrees = std::clamp(
            cameraFloat(cameraProperties, "fovDegrees", 60.0f),
            1.0f,
            179.0f);
        const float fovRadians = fovDegrees * (kPi / 180.0f);
        const float defaultDistance = std::max(
            frameHalfHeight > 0.000001f
                ? frameHalfHeight / (0.72f * std::tan(fovRadians * 0.5f)) + radius
                : radius * 2.5f,
            0.05f);
        const float3 defaultEye(center.x, center.y, center.z + defaultDistance);
        const float3 eye = cameraVec3(cameraProperties, "eye", defaultEye);
        const float3 target = cameraVec3(cameraProperties, "center", center);
        const float3 up = cameraVec3(cameraProperties, "up", float3(0.0f, 1.0f, 0.0f));
        const float zNear = std::max(cameraFloat(cameraProperties, "znear", 0.1f), 0.0001f);
        const float zFar = std::max(
            cameraFloat(cameraProperties, "zfar", defaultDistance + radius * 3.0f),
            zNear + 0.001f);
        const float cameraDistance = std::max(length(eye - target), 0.001f);
        const float defaultOrthoHeight = std::max(2.0f * cameraDistance * std::tan(fovRadians * 0.5f), 0.0001f);
        const float orthoHeight = std::max(
            cameraFloat(cameraProperties, "orthoHeight", defaultOrthoHeight),
            0.0001f);

        writeParamVec3(eye, outParams.culling.eye, 0.0f);
        writeParamVec3(target, outParams.culling.center, 0.0f);
        writeParamVec3(up, outParams.culling.upProjection, cameraIsOrthographic(cameraProperties) ? 1.0f : 0.0f);
        outParams.culling.viewport[0] = aspect;
        outParams.culling.viewport[1] = static_cast<float>(width);
        outParams.culling.viewport[2] = static_cast<float>(height);
        outParams.culling.viewport[3] = fovRadians;
        outParams.culling.clipOrtho[0] = zNear;
        outParams.culling.clipOrtho[1] = zFar;
        outParams.culling.clipOrtho[2] = orthoHeight;
        outParams.culling.clipOrtho[3] = 1.0f;
        outParams.render = outParams.culling;
        outParams.previous = previousCullingCamera != nullptr ? *previousCullingCamera : outParams.culling;
        outParams.clearColor[0] = 0.015f;
        outParams.clearColor[1] = 0.018f;
        outParams.clearColor[2] = 0.024f;
        outParams.clearColor[3] = 1.0f;
        outParams.mode = previewModeFromProperties(properties);
        outParams.instanceCount = instanceCount;
        outParams.width = std::max(width, 1u);
        outParams.height = std::max(height, 1u);
        outParams.hzbMipCount = std::max(hzbMipCount, 1u);
        outParams.frameIndex = frameIndex;
        outParams.cullingFlags = 0;
        if (boolProperty(&properties, "instanceFrustumCull", true)) {
            outParams.cullingFlags |= kGPUDrivenPreviewCullInstanceFrustum;
        }
        if (boolProperty(&properties, "instanceHzbCull", true)) {
            outParams.cullingFlags |= kGPUDrivenPreviewCullInstanceHZB;
        }
        if (boolProperty(&properties, "meshletFrustumCull", true)) {
            outParams.cullingFlags |= kGPUDrivenPreviewCullMeshletFrustum;
        }
        if (boolProperty(&properties, "meshletNormalConeCull", true)) {
            outParams.cullingFlags |= kGPUDrivenPreviewCullMeshletNormalCone;
        }
        if (boolProperty(&properties, "meshletHzbCull", true)) {
            outParams.cullingFlags |= kGPUDrivenPreviewCullMeshletHZB;
        }
        if (hzbValid) {
            outParams.cullingFlags |= kGPUDrivenPreviewCullHZBValid;
        }
    }

    struct CameraPreparationInput {
        RenderGraphProperties properties;
        ViewConstants view;
        scene::Bounds bounds;
        ViewCameraConstants previous, frozen;
        uint64_t temporalFrameIndex = 0;
        uint32_t width = 1, height = 1, instanceCount = 0, hzbMipCount = 1, frameIndex = 0;
        float displacementBound = 0;
        bool hasView = false, hzbValid = false, previousValid = false, frozenValid = false;
        bool freeze = false, freezeChanged = false;
    };
    struct CameraPreparationOutput {
        GPUDrivenPreviewGPUParams params;
        ViewCameraConstants frozen;
        bool frozenValid = false;
    };
    static Result<> prepareCamera(const CameraPreparationInput& input, CameraPreparationOutput& output)
    {
        const ViewConstants* view = input.hasView ? &input.view : nullptr;
        output.frozen = input.frozen;
        output.frozenValid = input.frozenValid;
        GPUDrivenPreviewGPUParams params;
        buildParams(
            input.width,
            input.height,
            input.properties,
            input.bounds,
            input.instanceCount,
            input.hzbMipCount,
            input.frameIndex,
            input.hzbValid,
            input.previousValid ? &input.previous : nullptr,
            params);

        if (view != nullptr) {
            params.culling = view->current;
            params.render = view->current;
            if (view->frame[1] == 0) { params.cullingFlags &= ~kGPUDrivenPreviewCullHZBValid; }
        }

        if (input.freeze &&
            (!output.frozenValid || input.freezeChanged)) {
            output.frozen = params.culling;
            output.frozenValid = true;
        }
        if (input.freeze) {
            params.culling = output.frozen;
        }

        params.previous = input.previousValid ? input.previous : params.culling;

        // The unused render camera w components carry pixel jitter. Culling and
        // HZB cameras remain unjittered; consumers receive the same sample offset.
        const auto jitter = view != nullptr ? std::array<float, 2>{view->jitter[0], view->jitter[1]} :
            boolProperty(&input.properties, "temporalJitter", false) ? dlssTemporalJitter(input.temporalFrameIndex) : std::array<float, 2>{};
        params.render.eye[3] = jitter[0];
        params.render.center[3] = jitter[1];

        params.displacementBound = input.displacementBound;
        output.params = params;
        return {};
    }

    Result<> prepareFrame(RenderGraphExecutionContext& context, std::shared_ptr<PreparedBindings>& outBindings)
    {
        auto& slot = activeFrameResources();
        if (!slot.paramsBuffer || !drawBounds_.valid) { return makeError(Error::InvalidArgument); }
        if (streamRuntime_ != nullptr && gpuSceneSource_ != nullptr) {
            if (auto* rig = context.subsystem<CharacterRigSubsystem>();
                rig != nullptr && rig->hasActiveRigForScene(gpuSceneSource_) &&
                rig->controls().usePipelineNativeSkinning) {
                std::string rigLog;
                if (auto r = rig->preparePipelineNativeSkinning(*gpuSceneSource_, *streamRuntime_, rigLog); !r) {
                    spdlog::warn("[VisibilityBufferPass] Pipeline-native character skinning prepare failed: {}", rigLog);
                }
            }
            if (const auto* streamer = context.subsystem<StreamerSubsystem>()) {
                const auto skinView = streamer->sceneStreamSkinningView(gpuSceneSource_);
                if (skinView.valid()) {
                    streamRuntime_->setStreamSkinningView(skinView);
                }
                const auto assemblyView = streamer->sceneStreamAssemblyView(gpuSceneSource_);
                if (assemblyView.valid()) {
                    streamRuntime_->setStreamAssemblyView(assemblyView);
                }
                const auto voxelView = streamer->sceneStreamVoxelView(gpuSceneSource_);
                streamRuntime_->setStreamVoxelView(voxelView);
            }
        }
        CameraPreparationInput input;
        input.properties = context.properties();
        input.hasView = context.viewConstants() != nullptr;
        if (input.hasView) { input.view = *context.viewConstants(); }
        input.width = context.width(); input.height = context.height();
        input.temporalFrameIndex = context.frameIndex();
        input.bounds = drawBounds_;
        input.instanceCount = instanceCount_; input.hzbMipCount = hzbMipCount_; input.frameIndex = frameIndex_;
        input.previous = previousParams_.culling; input.frozen = frozenCullingCamera_;
        input.freeze = boolProperty(&input.properties, "freezeCullingCamera", false);
        input.freezeChanged = input.freeze != freezeCullingCamera_;
        input.hzbValid = hzbValid_ && !input.freezeChanged;
        input.previousValid = previousCameraValid_ && !input.freezeChanged;
        input.frozenValid = frozenCullingCameraValid_ && !(input.freezeChanged && !input.freeze);

        tessellationDisplacementBound_ = tessellationEnabled() && gpuSceneSource_
            ? tessellationDisplacementBound(gpuSceneSource_->materials()) : 0.0f;
        const float skinInstancePad = streamRuntime_ ? streamRuntime_->streamSkinningView().maxBoundsPadding : 0.0f;
        input.displacementBound = std::max(tessellationDisplacementBound_, skinInstancePad);
        CameraPreparationOutput camera;
        auto bindings = std::make_shared<PreparedBindings>();
        // Lease sources are frozen until the joined call returns. Jobs read them
        // but never mutate the pass, frame, GPUScene or the streaming runtime.
        const VisibilityBufferPass& frozen = *this;
        const RenderPreparationTask tasks[] = {
            {.name = "Visibility camera parameters", .prepare = [&input, &camera] { return prepareCamera(input, camera); }},
            {.name = "Visibility resource packet", .prepare = [&frozen, &bindings] { return frozen.prepareBindings(*bindings); }},
        };
        auto result = context.prepareJoined(tasks);
        if (!result) { return result; }
        // Publish only after both independent results succeeded.
        result = updateHostStorageBuffer(*slot.paramsBuffer, &camera.params, sizeof(camera.params));
        if (!result) { return result; }
        if (input.freezeChanged) { invalidateHzbHistory(); }
        if (input.hasView && input.view.frame[1] == 0) { invalidateHzbHistory(); }
        const auto sameCameraPose = [](const ViewCameraConstants& a, const ViewCameraConstants& b) {
            return std::memcmp(a.eye, b.eye, 3u * sizeof(float)) == 0 &&
                std::memcmp(a.center, b.center, 3u * sizeof(float)) == 0 &&
                std::memcmp(a.upProjection, b.upProjection, sizeof(a.upProjection)) == 0 &&
                std::memcmp(a.viewport, b.viewport, sizeof(a.viewport)) == 0 &&
                std::memcmp(a.clipOrtho, b.clipOrtho, sizeof(a.clipOrtho)) == 0;
        };
        previousCullingCameraUnchanged_ = previousCameraValid_ && !input.freezeChanged &&
            !(input.hasView && input.view.frame[1] == 0) &&
            sameCameraPose(previousParams_.culling, camera.params.culling) &&
            sameCameraPose(previousParams_.render, camera.params.render);
        previousParams_ = camera.params;
        previousCameraValid_ = true;
        frozenCullingCamera_ = camera.frozen;
        frozenCullingCameraValid_ = camera.frozenValid;
        freezeCullingCamera_ = input.freeze;
        outBindings = std::move(bindings);
        return {};
    }

    std::shared_ptr<const PreparedBindings> preparedBindings_;
    std::shared_ptr<VisibilityHybridRasterizer> hybridRasterizer_;
    ResourceLease hybridQueueHandle_;
    ResourceLease hybridClusterHandle_;
    ResourceLease hybridPixelHandle_;
    ResourceLease streamWorkloadHandle_;
    std::array<std::unique_ptr<ShaderModule>, 2> streamWorkloadShaders_;
    std::array<std::unique_ptr<ComputePipeline>, 2> streamWorkloadPipelines_;
    std::map<std::string, std::string> shaderHashes_;
    ResourceLease streamHybridClusterHandle_;
    ResourceLease streamHybridPixelHandle_;
    ResourceLease streamCandidateArgumentsHandle_;
    std::unique_ptr<ShaderModule> streamClusterPrepareShader_;
    std::unique_ptr<ComputePipeline> streamClusterPreparePipeline_;
    std::unique_ptr<ShaderModule> streamClusterBinShader_;
    std::unique_ptr<ShaderModule> streamClusterBinP0Shader_;
    std::unique_ptr<ShaderModule> streamClusterCullShader_;
    std::unique_ptr<ShaderModule> streamClusterCullP0Shader_;
    std::array<std::unique_ptr<ShaderModule>, 14> streamClusterRasterShaders_;
    std::unique_ptr<ComputePipeline> streamClusterBinPipeline_;
    std::unique_ptr<ComputePipeline> streamClusterBinP0Pipeline_;
    std::unique_ptr<ComputePipeline> streamClusterCullPipeline_;
    std::unique_ptr<ComputePipeline> streamClusterCullP0Pipeline_;
    std::array<std::unique_ptr<ComputePipeline>, 14> streamClusterRasterPipelines_;
    ResourceLease streamHybridQueueHandle_;
    std::unique_ptr<Buffer> materialTextureRemapBuffer_;
    std::unique_ptr<Buffer> tessellationBuffer_;
    ResourceLease tessellationHandle_;
    ResourceLease streamTessellationHandle_;
    std::unique_ptr<ShaderModule> streamTaskShader_;
    std::string compiledTessellationKey_;
    bool compiledOitAlphaBlend_ = false;
    SceneShaderOptions coverageShaderOptions_;
    uint64_t compiledCoverageKey_ = 0;
    int compiledTextureMaxDimension_ = 512;
    int compiledTextureBudgetMiB_ = 2048;
    int compiledTextureRefineDimension_ = 512, compiledTextureColdFrames_ = 180;
    int compiledTextureMaskMaxDimension_ = 0;
    std::unique_ptr<Buffer> streamOwnerMaskBuffer_;
    std::vector<GPUDrivenPreviewFrameSlotResources> frameSlotResources_;
    std::array<Buffer*, 2> hzbBuffers_{};
    std::unique_ptr<Buffer> hzbSpdCounterBuffer_;
    std::unique_ptr<Buffer> hzbSpdResetBuffer_;
    ResourceLease hzbSpdCounterHandle_;
    GPUDrivenPreviewCullingTargets cullingTargets_;
    std::shared_ptr<PreparedSceneResources> preparedScene_;
    std::shared_ptr<MeshletStreamRuntime> streamRuntime_;
    std::vector<TextureView*> materialViews_;
    std::shared_ptr<ScenePathTraceResources> sharedTextureResources_;
    std::shared_ptr<MaterialBindingGeneration> coverageBinding_;
    ResourceLease coverageHandle_;
    ResourceLease streamCoverageHandle_;
    std::shared_ptr<const ComputeSampledImageSnapshot> materialSnapshot_;
    Device* device_ = nullptr;
    GPUSceneSubsystem* gpuSceneSubsystem_ = nullptr;
    const scene::Scene* gpuSceneSource_ = nullptr;
    const scene::Scene* compiledScene_ = nullptr;
    GPUSceneSourceOverrideToken gpuSceneSourceToken_;
    GPUSceneViewId gpuSceneView_;
    std::shared_ptr<ResourceRegistry> registry_;
    GPUSceneConsumerBindings gpuSceneBindings_;
    ResourceLease materialTextureRemapHandle_;
    std::array<ResourceLease, 2> hzbHandles_;
    ResourceLease depthImageHandle_;
    ResourceLease visibilityImageHandle_;
    ResourceLease cullingDepthImageHandle_;
    std::vector<ResourceLease> materialTextureHandles_;
    ResourceLease streamOwnerMaskHandle_;
    ResourceLease streamDebugRecordsHandle_;
    ResourceLease streamDebugGroupsHandle_;
    MeshletStreamDeferredGPUResourcesView streamDebugResources_;
    ResourceLease streamGPUSceneInstanceHandle_;
    ResourceLease streamViewConstantsHandle_;
    ResourceLease streamMaterialHandle_;
    ResourceLease streamMaterialTextureRemapHandle_;
    ResourceLease streamVisibilityImageHandle_;
    ResourceLease streamDepthImageHandle_;
    ResourceLease streamInstanceVisibilityHandle_;
    ResourceLease streamVisibleInstanceIdsHandle_;
    ResourceLease streamVisibleInstanceCounterHandle_;
    std::array<ResourceLease, 2> streamHzbHandles_;
    std::unique_ptr<ShaderModule> resetShader_;
    std::unique_ptr<ShaderModule> instanceCullShader_;
    std::unique_ptr<ShaderModule> hzbShader_;
    std::unique_ptr<ShaderModule> hzbSpdShader_;
    std::unique_ptr<ShaderModule> hzbSpdWaveShader_;
    std::unique_ptr<ShaderModule> compositeVertexShader_;
    std::unique_ptr<ShaderModule> compositeFragmentShader_;
    std::unique_ptr<ShaderModule> streamMeshShader_;
    std::unique_ptr<ShaderModule> streamFragmentShader_;
    std::unique_ptr<ShaderModule> streamOpaqueMeshShader_;
    std::unique_ptr<ShaderModule> streamOpaqueTwoSidedMeshShader_;
    std::unique_ptr<ShaderModule> streamAlphaMeshShader_;
    std::unique_ptr<ShaderModule> streamMaskedMeshShader_;
    std::unique_ptr<ShaderModule> streamOpaqueFragmentShader_;
    std::unique_ptr<ShaderModule> streamMaskedFragmentShader_;
    std::unique_ptr<ShaderModule> streamOitClearShader_;
    std::unique_ptr<ShaderModule> streamOitMeshShader_;
    std::unique_ptr<ShaderModule> streamOitFragmentShader_;
    std::unique_ptr<ShaderModule> streamToonOverlayMeshShader_;
    std::unique_ptr<ShaderModule> streamToonOverlayFragmentShader_;
    std::unique_ptr<ShaderModule> streamCullResetShader_;
    std::unique_ptr<ShaderModule> streamInstanceCullShader_;
    std::unique_ptr<GraphicsPipeline> compositePipeline_;
    std::unique_ptr<ComputePipeline> resetPipeline_;
    std::unique_ptr<ComputePipeline> instanceCullPipeline_;
    std::unique_ptr<ComputePipeline> hzbPipeline_;
    std::unique_ptr<ComputePipeline> hzbSpdPipeline_;
    std::unique_ptr<ComputePipeline> hzbSpdWavePipeline_;
    std::unique_ptr<GraphicsPipeline> streamVisibilityPipeline_;
    std::unique_ptr<GraphicsPipeline> streamOpaqueVisibilityPipeline_;
    std::unique_ptr<GraphicsPipeline> streamOpaqueTwoSidedVisibilityPipeline_;
    std::unique_ptr<GraphicsPipeline> streamAlphaVisibilityPipeline_;
    std::unique_ptr<GraphicsPipeline> streamMaskedVisibilityPipeline_;
    std::unique_ptr<ComputePipeline> streamOitClearPipeline_;
    std::unique_ptr<GraphicsPipeline> streamOitPipeline_;
    std::unique_ptr<GraphicsPipeline> streamToonOverlayPipeline_;
    bool compiledToonFeatureOverlay_ = false;
    bool hasToonOverlayMaterials_ = false;
    bool hasAlphaBlendMaterials_ = true;
    ResourceLease streamOitHeadHandle_;
    ResourceLease streamOitNodesHandle_;
    ResourceLease streamSkinInstancesHandle_;
    ResourceLease streamSkinBonesHandle_;
    ResourceLease streamSkinWeightsHandle_;
    ResourceLease streamSkinPageTableHandle_;
    float tessellationDisplacementBound_ = 0.0f;
    std::unique_ptr<ComputePipeline> streamCullResetPipeline_;
    std::unique_ptr<ComputePipeline> streamInstanceCullPipeline_;
    scene::Bounds drawBounds_;
    uint64_t sceneResourceIdentity_ = 0;
    uint64_t sceneRevision_ = 0;
    uint64_t sceneVisibilityRevision_ = 0;
    uint64_t sceneLifetimeRevision_ = 0;
    uint64_t sceneStructuralRevision_ = 0;
    uint64_t sceneContentRevision_ = 0;
    uint64_t sceneMaterialRevision_ = 0;
    uint64_t observedReprojectionInvalidationRevision_ = 0;
    uint64_t gpuSceneDrawSetRevision_ = 0;
    uint64_t gpuSceneViewAllocationId_ = 0;
    uint64_t bindingViewAllocationId_ = 0;
    bool materialBindingsDirty_ = false;
    uint32_t gpuSceneDrawSetGeneration_ = 0;
    std::vector<uint32_t> logicalTextureToMaterialTexture_;
    std::vector<uint32_t> streamOwnerMask_;
    uint64_t streamOwnerMaskRevision_ = 0;
    uint64_t streamOwnerMaskVersion_ = 1;
    uint64_t uploadedStreamOwnerMaskVersion_ = 0;
    std::vector<uint32_t> cachedCandidateIds_;
    uint32_t cachedCandidateDrawSetGeneration_ = 0;
    uint64_t cachedCandidateVisibilityVersion_ = 0;
    uint64_t cachedCandidateStreamMaskVersion_ = 0;
    bool cachedCandidateStreamEnabled_ = false;
    bool cachedCandidateValid_ = false;
    std::filesystem::path compiledStreamAssetPath_;
    std::filesystem::path compiledStreamSourcePath_;
    GPUDrivenPreviewGPUParams previousParams_;
    RenderGraphProperties rasterHistoryProperties_;
    uint64_t rasterSettingsRevision_ = 0;
    ViewCameraConstants frozenCullingCamera_;
    ClusterLightGridDesc lightGridDesc_;
    uint32_t instanceCount_ = 0;
    uint32_t materialCount_ = 1;
    uint32_t materialTextureCount_ = 1;
    uint32_t streamMappedInstanceCount_ = 0;
    uint32_t frameWidth_ = 1;
    uint32_t frameHeight_ = 1;
    uint32_t hzbMipCount_ = 1;
    uint64_t hzbElementCount_ = 1;
    uint32_t frameIndex_ = 0;
    uint64_t hzbHistoryEpoch_ = 0;
    uint32_t frameSlotCount_ = 0;
    uint32_t activeFrameSlot_ = 0;
    bool hzbValid_ = false;
    bool adaptivePatchPrevHzbPopulated_ = false;
    bool previousCameraValid_ = false;
    bool previousCullingCameraUnchanged_ = false;
    bool materialChangedThisFrame_ = false;
    bool debugColorCleared_ = false;
    const Texture* clearedDebugColorTexture_ = nullptr;
    uint32_t clearedDebugColorWidth_ = 0;
    uint32_t clearedDebugColorHeight_ = 0;
    std::shared_ptr<bool> cullingTargetsInitialized_ = std::make_shared<bool>(false);
    bool freezeCullingCamera_ = false;
    bool frozenCullingCameraValid_ = false;
    bool streamEnabled_ = false;
    bool amplificationWaveOps_ = false;
    bool amplificationWave32_ = false;
};

} // namespace

std::unique_ptr<RenderGraphPass> createVisibilityBufferPass()
{
    return std::make_unique<VisibilityBufferPass>();
}

} // namespace metallic::render::builtin_pass
