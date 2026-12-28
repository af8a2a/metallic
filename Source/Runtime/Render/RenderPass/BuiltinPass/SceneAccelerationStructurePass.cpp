#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "StreamLODSettings.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/GroomRayTracingParameters.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

class SceneAccelerationStructurePass final : public ComputePass {
public:
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext& context) const override
    {
        if (resolveTrianglesBackendForRequirements(context)) {
            return {};
        }
        const auto features = properties().value("rtTessellation", false)
            ? SceneResourceFeatureBits::AccelerationStructure | SceneResourceFeatureBits::Materials |
                SceneResourceFeatureBits::MaterialTextures
            : SceneResourceFeatureBits::AccelerationStructure;
        return {.features = features, .geometry = true};
    }

    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{GPUSceneSubsystem::kSubsystemId, GroomSubsystem::kSubsystemId};
        return required;
    }
    RenderGraphSceneDependency sceneDependency() const override
    {
        const auto it = properties().find("accelerationStructureBackend");
        const bool explicitTriangles = it != properties().end() && it->is_string() &&
            it->get_ref<const std::string&>() == "triangles";
        return {
            .source = RenderGraphSceneSource::World,
            .recompileOnTransform = false,
            .requireCpuGeometry = explicitTriangles,
            .materialParameters = MaterialParameterUpdate::Refresh,
        };
    }
    QueueType queueType() const override
    {
        return properties().value("AsyncComputePreferred", true) ? QueueType::Compute : QueueType::Graphics;
    }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        std::vector<RenderGraphRuntimeSetting> settings{{.key = "AsyncComputePreferred", .label = "Async Compute Preferred",
            .type = RenderGraphRuntimeSettingType::Bool, .defaultValue = true, .rebuildGraph = true}};
        settings.push_back(runtimeEnumSetting(
            "accelerationStructureBackend",
            "Acceleration Structure Backend",
            "auto",
            {{"auto", "Auto (NV CLAS if supported, else Standard Triangles)"},
             {"clas", "NVIDIA Cluster Acceleration Structure (CLAS)"},
             {"triangles", "Standard Khronos Triangles BLAS"}},
            true));
        settings.push_back(runtimeEnumSetting(
            "groomCurveMode",
            "Groom Curve BLAS Mode",
            "auto",
            {{"auto", "Auto (LSS if supported, else AABB)"},
             {"lss", "Hardware LSS (VK_NV_ray_tracing_linear_swept_spheres)"},
             {"aabb", "Procedural AABB Curve BLAS"},
             {"off", "Disabled"}},
            true));
        settings.push_back(runtimeBoolSetting(
            "groomBlasRefit",
            "Refit Dynamic Groom BLAS (Update)",
            true));
        appendStreamRayLODRuntimeSettings(settings);
        return settings;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        reflection.addBufferInput("simulatedSegments", "Optional GPU-simulated StrandSegmentHot/Cold buffer")
            .buffer(0, 0).shaderRead().setOptional();
        reflection.addAccelerationStructureOutput("accelerationStructure",
            "Scene TLAS (NV CLAS or Standard Triangles + optional Groom Curve BLAS)")
            .buildReadWrite();
        return reflection;
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device) {
            log = "SceneAccelerationStructurePass requires a valid RHI device.";
            return makeError(Error::Unsupported);
        }

        const auto backendIt = properties().find("accelerationStructureBackend");
        std::string backendMode = "auto";
        if (backendIt != properties().end()) {
            if (!backendIt->is_string()) {
                log = "SceneAccelerationStructurePass accelerationStructureBackend must be \"auto\", \"clas\", or \"triangles\".";
                return makeError(Error::InvalidArgument);
            }
            backendMode = backendIt->get<std::string>();
        }
        if (backendMode != "auto" && backendMode != "clas" && backendMode != "triangles") {
            log = "SceneAccelerationStructurePass invalid accelerationStructureBackend: " + backendMode;
            return makeError(Error::InvalidArgument);
        }

        const Device* previousDevice = device_;
        const bool previousTrianglesBackend = usesTrianglesBackend_;

        const auto& caps = context.device->capabilities();
        const bool wantTriangles = (backendMode == "triangles") ||
            (backendMode == "auto" && !caps.clusterAccelerationStructure);
        if (wantTriangles) {
            if (!caps.rayTracingAccelerationStructure || !caps.rayQuery) {
                log = "SceneAccelerationStructurePass standard triangles backend requires VK_KHR_acceleration_structure and VK_KHR_ray_query.";
                return makeError(Error::Unsupported);
            }
            usesTrianglesBackend_ = true;
            device_ = context.device;
            geometry_.reset();
        } else {
            if (!caps.clusterAccelerationStructure || !context.preparedScene ||
                !context.preparedScene->geometry || !context.preparedScene->geometry->ready()) {
                log = "SceneAccelerationStructurePass requires a prepared CLAS geometry stream.";
                return makeError(Error::Unsupported);
            }
            usesTrianglesBackend_ = false;
            device_ = context.device;
            geometry_ = context.preparedScene->geometry;
        }

        groomCurveMode_ = properties().value("groomCurveMode", std::string("auto"));
        if (groomCurveMode_ != "auto" && groomCurveMode_ != "lss" &&
            groomCurveMode_ != "aabb" && groomCurveMode_ != "off") {
            log = "SceneAccelerationStructurePass invalid groomCurveMode: " + groomCurveMode_;
            return makeError(Error::InvalidArgument);
        }
        if (groomCurveMode_ == "lss" && !device_->capabilities().rayTracingLinearSweptSpheres) {
            log = "SceneAccelerationStructurePass groomCurveMode='lss' requires VK_NV_ray_tracing_linear_swept_spheres.";
            return makeError(Error::Unsupported);
        }
        useLss_ = (groomCurveMode_ == "lss") ||
            (groomCurveMode_ == "auto" && device_->capabilities().rayTracingLinearSweptSpheres);

        resetGroomResources();
        if (!usesTrianglesBackend_ || !previousTrianglesBackend || previousDevice != device_) {
            resetTrianglesResources();
        }

        const scene::Scene* compileScene =
            context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
        const bool mayUseGroom = groomCurveMode_ != "off" &&
            GroomSubsystem::peekSceneSegmentCount(compileScene) > 0u;
        if (mayUseGroom) {
            if (auto r = ShaderRegistry::instance().getComputeKernel(
                    *device_,
                    {.moduleName = "Features/Strands/GroomCurveBLAS",
                     .entryPointName = "groomBuildCurveBlasInputMain",
                     .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    {.parameters = parameterAbi<GroomCurveBLASParams>(kGroomCurveBlasABI),
                     .debugName = "GroomBuildCurveBlasInput"},
                    groomCurveInputKernel_,
                    log);
                !r) {
                return r;
            }
            groomKernelCompiled_ = true;
        }
        return {};
    }

    void describeSceneView(const RenderGraphExecutionContext& context, MeshletStreamFrameDesc& view) const override
    {
        if (!geometry_) { return; }
        view.width = context.width();
        view.height = context.height();
        view.displayHeight = context.displayHeight();
        const auto& bounds = geometry_->bounds();
        const auto& properties = context.properties();
        const auto camera = properties.value("camera", RenderGraphProperties::object());
        const float radius = std::max(bounds.radius(), 0.01f);
        const float aspect = float(std::max(view.width, 1u)) / float(std::max(view.height, 1u));
        const auto halfExtent = (bounds.max - bounds.min) * 0.5f;
        view.camera.fovDegrees = std::clamp(camera.value("fovDegrees", 60.0f), 1.0f, 179.0f);
        const float distance = std::max(std::max(halfExtent.y, halfExtent.x / aspect) /
            (0.72f * std::tan(view.camera.fovDegrees * 3.14159265359f / 360.0f)) + radius, 0.05f);
        const auto vector = [&](const char* name, float3 fallback) {
            const auto found = camera.find(name);
            if (found == camera.end() || !found->is_array() || found->size() < 3) { return fallback; }
            return float3((*found)[0].get<float>(), (*found)[1].get<float>(), (*found)[2].get<float>());
        };
        view.camera.center = vector("center", bounds.center());
        view.camera.eye = vector("eye", bounds.center() + float3(0, 0, distance));
        view.camera.up = vector("up", float3(0, 1, 0));
        view.camera.znear = camera.value("znear", 0.001f);
        view.camera.zfar = camera.value("zfar", distance + radius * 3.0f);
        const auto projection = camera.value("projection", std::string("perspective"));
        view.camera.orthographic = projection == "orthographic" || projection == "ortho";
        view.camera.orthoHeight = camera.value("orthoHeight", 2.0f * distance *
            std::tan(view.camera.fovDegrees * 3.14159265359f / 360.0f));
        view.lodPixelError = properties.value("lodPixelError", 1.5f);
        view.lodBias = properties.value("lodBias", 0.0f);
        applyStreamRayLODSettings(properties, view);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        if (!device_) { return makeError(Error::InvalidArgument); }
        if (usesTrianglesBackend_) {
            return executeTrianglesBackend(context);
        }
        if (!geometry_) { return makeError(Error::InvalidArgument); }
        CommandBuffer& commands = context.commandBuffer();

        const bool sceneTlasWasPending = geometry_->topLevelBuildPending();
        if (sceneTlasWasPending) {
            const auto result = geometry_->cmdBuildTopLevelAccelerationStructure(commands);
            if (!result) { return result; }
        }

        const scene::Scene* activeScene =
            (context.preparedScene() && context.preparedScene()->sourceScene)
                ? context.preparedScene()->sourceScene
                : (context.world() ? context.world()->scene() : context.runtimeScene());
        const uint64_t sceneIdentity = activeScene ? activeScene->resourceIdentity() : 0;
        const auto publishStream = [&](RayTracingAccelerationStructure* publishedTlas, bool groomMerged) {
            if (auto* gpuScene = context.subsystem<GPUSceneSubsystem>()) {
                gpuScene->publishRayTracingStream(publishedTlas, context.frameIndex(), sceneIdentity,
                    geometry_->rayTracingStreamView(groomMerged));
            }
        };

        const auto* groomSubsystem = context.subsystem<GroomSubsystem>();
        const bool hasGroom = groomCurveMode_ != "off" &&
            groomSubsystem != nullptr &&
            groomSubsystem->snapshot().valid() &&
            geometry_->tlasInstanceBuffer() != nullptr &&
            geometry_->tlasInstanceCount() > 0u;
        if (!hasGroom) {
            publishStream(geometry_->accelerationStructure(), false);
            return context.publishAccelerationStructure("accelerationStructure", geometry_->accelerationStructure());
        }

        bool groomBlasUpdated = false;
        if (auto r = ensureAndBuildGroomBlas(context, groomSubsystem->snapshot(), groomBlasUpdated); !r) {
            return r;
        }

        const uint32_t sceneInstCount = geometry_->tlasInstanceCount();
        const uint32_t totalInstCount = sceneInstCount + 1u;
        if (auto r = ensureMergedTlasResources(context, totalInstCount); !r) {
            return r;
        }

        // StreamerSubsystem may update geometry_->tlasInstanceBuffer() in-place during CLAS page residency
        // swaps even when topLevelBuildPending() was already cleared pre-graph. Re-merging N+1 instances
        // takes ~0.03 ms and guarantees 100% live CLAS + Groom TLAS coherence every frame.
        {
            const uint32_t slot = stagingSlot_++ % kStagingRingCount;
            auto& staging = groomInstanceStaging_[slot];
            if (auto r = commands.retainResource(staging); !r) { return r; }
            if (auto r = commands.retainResource(mergedTlasInstanceBuffer_); !r) { return r; }

            RayTracingGPUInstance groomInstance = buildGroomTlasInstance();
            if (auto r = uploadHostBuffer(*staging, &groomInstance, sizeof(groomInstance)); !r) {
                return r;
            }

            commands.hostWriteBarrier();
            const MemoryBarrierDesc sceneInstancesToCopy{
                .before = {PipelineStageBits::ComputeShader | PipelineStageBits::AccelerationStructureBuild,
                           AccessBits::ShaderWrite | AccessBits::AccelerationStructureRead},
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
            };
            if (auto r = commands.synchronize({.memory = {&sceneInstancesToCopy, 1}}); !r) {
                return r;
            }

            const uint64_t sceneBytes = uint64_t(sceneInstCount) * sizeof(RayTracingGPUInstance);
            auto srcSceneSlice = geometry_->tlasInstanceBuffer()->slice({0u, sceneBytes});
            auto dstSceneSlice = mergedTlasInstanceBuffer_->slice({0u, sceneBytes});
            auto srcGroomSlice = staging->slice({0u, sizeof(RayTracingGPUInstance)});
            auto dstGroomSlice = mergedTlasInstanceBuffer_->slice({sceneBytes, sizeof(RayTracingGPUInstance)});
            if (!srcSceneSlice || !dstSceneSlice || !srcGroomSlice || !dstGroomSlice) {
                return makeError(Error::InvalidArgument);
            }
            if (auto r = commands.copyBuffer(*srcSceneSlice, *dstSceneSlice); !r) { return r; }
            if (auto r = commands.copyBuffer(*srcGroomSlice, *dstGroomSlice); !r) { return r; }

            const MemoryBarrierDesc copyToTlasBuild{
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::AccelerationStructureBuild, AccessBits::ShaderRead | AccessBits::AccelerationStructureRead},
            };
            if (auto r = commands.synchronize({.memory = {&copyToTlasBuild, 1}}); !r) {
                return r;
            }

            auto mergedInstSlice = mergedTlasInstanceBuffer_->slice();
            auto mergedScratchSlice = mergedTlasScratchBuffer_->slice();
            if (!mergedInstSlice || !mergedScratchSlice) { return makeError(Error::InvalidArgument); }
            {
                auto scope = context.profileScope(commands, "GroomMergedTlasBuild");
                if (auto r = commands.buildRayTracingAccelerationStructure({
                        .destination = mergedTlas_.get(),
                        .mode = RayTracingAccelerationStructureBuildMode::Build,
                        .instanceBuffer = *mergedInstSlice,
                        .instanceCount = totalInstCount,
                        .scratchBuffer = *mergedScratchSlice,
                        .graphManagedSynchronization = true,
                    });
                    !r) {
                    return r;
                }
            }

            const PipelineStageBits dstStages =
                (device_->capabilities().rayQuery ? PipelineStageBits::ComputeShader : PipelineStageBits::None) |
                (device_->capabilities().rayTracingPipeline ? PipelineStageBits::RayTracingShader : PipelineStageBits::None);
            const MemoryBarrierDesc tlasToReaders{
                .before = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite},
                .after = {dstStages == PipelineStageBits::None ? PipelineStageBits::AllCommands : dstStages,
                          AccessBits::AccelerationStructureRead | AccessBits::ShaderRead},
            };
            if (auto r = commands.synchronize({.memory = {&tlasToReaders, 1}}); !r) {
                return r;
            }
            mergedTlasBuilt_ = true;
            mergedTlasSceneInstCount_ = sceneInstCount;
        }

        publishStream(mergedTlas_.get(), true);
        return context.publishAccelerationStructure("accelerationStructure", mergedTlas_.get());
    }

private:
    static constexpr uint32_t kStagingRingCount = 3u;

    struct PrimitiveBLASEntry {
        uint32_t vertexOffset = 0u;
        uint32_t indexOffset = 0u;
        uint32_t vertexCount = 0u;
        uint32_t triangleCount = 0u;
        std::shared_ptr<RayTracingAccelerationStructure> blas;
    };

    bool resolveTrianglesBackendForRequirements(const RenderGraphCompileContext& context) const
    {
        const auto it = properties().find("accelerationStructureBackend");
        if (it == properties().end()) {
            return context.device != nullptr && !context.device->capabilities().clusterAccelerationStructure;
        }
        if (!it->is_string()) {
            // Defer type validation error to compile() without starting a CLAS stream build.
            return true;
        }
        const std::string_view mode = it->get_ref<const std::string&>();
        if (mode == "clas") {
            return context.device != nullptr && !context.device->capabilities().clusterAccelerationStructure;
        }
        if (mode == "auto") {
            return context.device != nullptr && !context.device->capabilities().clusterAccelerationStructure;
        }
        // "triangles" or invalid string (deferred to compile() error check).
        return true;
    }

    static Result<> uploadHostBuffer(Buffer& buffer, const void* data, uint64_t bytes)
    {
        if (bytes == 0u) { return {}; }
        void* mapped = buffer.map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(mapped, data, bytes);
        buffer.flush({0u, bytes});
        buffer.unmap();
        return {};
    }

    RayTracingGPUInstance buildGroomTlasInstance() const
    {
        RayTracingGPUInstance groomInstance{};
        groomInstance.transform[0][0] = 1.0f;
        groomInstance.transform[1][1] = 1.0f;
        groomInstance.transform[2][2] = 1.0f;
        groomInstance.customIndexAndMask = (kGroomRayInstanceIdBit & 0x00ffffffu) | (kMeshletStreamTLASMaskGroom << 24u);
        // VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR (0x1) |
        // (useLss_ ? FORCE_OPAQUE (0x4) : FORCE_NO_OPAQUE (0x8))
        const uint32_t instanceFlags = 0x1u | (useLss_ ? 0x4u : 0x8u);
        groomInstance.shaderBindingTableRecordOffsetAndFlags = instanceFlags << 24u;
        groomInstance.accelerationStructureReference = groomBlas_->deviceAddress();
        return groomInstance;
    }

    Result<> ensureAndBuildGroomBlas(
        RenderGraphExecutionContext& context,
        const GroomSnapshot& snap,
        bool& outUpdated)
    {
        outUpdated = false;
        CommandBuffer& commands = context.commandBuffer();
        if (!groomKernelCompiled_) {
            std::string compileLog;
            if (auto r = ShaderRegistry::instance().getComputeKernel(
                    *device_,
                    {.moduleName = "Features/Strands/GroomCurveBLAS",
                     .entryPointName = "groomBuildCurveBlasInputMain",
                     .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    {.parameters = parameterAbi<GroomCurveBLASParams>(kGroomCurveBlasABI),
                     .debugName = "GroomBuildCurveBlasInput"},
                    groomCurveInputKernel_,
                    compileLog);
                !r) {
                return r;
            }
            groomKernelCompiled_ = true;
        }

        auto simSegments = context.inputBuffer("simulatedSegments");
        const bool dynamicSegments = simSegments.valid();
        Buffer* segBuffer = dynamicSegments ? simSegments.buffer() : snap.segmentsBuffer.get();
        if (!segBuffer) {
            return makeError(Error::InvalidArgument);
        }
        const uint32_t segCount = snap.segmentCount;
        const uint64_t geomRev = snap.geometryRevision;
        const bool allowRefit = context.properties().value("groomBlasRefit", true);
        const RayTracingAccelerationStructureBuildFlags desiredBuildFlags = dynamicSegments
            ? (allowRefit
                ? (RayTracingAccelerationStructureBuildFlags::PreferFastBuild |
                   RayTracingAccelerationStructureBuildFlags::AllowUpdate)
                : RayTracingAccelerationStructureBuildFlags::PreferFastBuild)
            : RayTracingAccelerationStructureBuildFlags::PreferFastTrace;

        if (auto r = ensureGroomBlasResources(context, segCount, desiredBuildFlags); !r) {
            return r;
        }

        if (dynamicSegments || !groomBlasBuilt_ || groomBlasRevision_ != geomRev || groomBlasSegmentCount_ != segCount) {
            const bool doRefit = dynamicSegments && allowRefit && groomBlasBuilt_ &&
                hasFlag(groomBlasBuildFlags_, RayTracingAccelerationStructureBuildFlags::AllowUpdate) &&
                groomBlasRevision_ == geomRev && groomBlasSegmentCount_ == segCount;

            auto registry = ResourceRegistry::forDevice(*device_);
            if (!registry) { return makeError(registry.error()); }
            if (!dynamicSegments) {
                if (auto r = commands.retainResource(snap.segmentsBuffer); !r) { return r; }
            }
            if (auto r = commands.retainResource(groomInputBuffer_); !r) { return r; }

            if (groomBlasBuilt_) {
                const MemoryBarrierDesc prevBuildToInput{
                    .before = {PipelineStageBits::AccelerationStructureBuild,
                               AccessBits::ShaderRead | AccessBits::AccelerationStructureRead},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                };
                if (auto r = commands.synchronize({.memory = {&prevBuildToInput, 1}}); !r) {
                    return r;
                }
            }

            ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
            GroomCurveBLASParams p{};
            p.segmentsHot = writer.bufferSpan<StrandSegmentHot>(segBuffer);
            p.outLssVertices = writer.bufferSpan<float[4]>(groomInputBuffer_.get());
            p.outAabbs = writer.bufferSpan<float>(groomInputBuffer_.get());
            p.segmentCount = segCount;
            p.buildLss = useLss_ ? 1u : 0u;
            auto encoded = writer.encode(p, kGroomCurveBlasABI);
            if (!encoded) { return makeError(encoded.error()); }

            {
                auto scope = context.profileScope(commands, useLss_ ? "GroomLssBlasInput" : "GroomAabbBlasInput");
                const uint32_t groups = (segCount + 255u) / 256u;
                if (auto r = groomCurveInputKernel_.dispatch(commands, *encoded, groups, 1u, 1u); !r) {
                    return r;
                }
            }

            const PipelineStageBits prevBlasStages =
                PipelineStageBits::ComputeShader |
                PipelineStageBits::AccelerationStructureBuild |
                (device_->capabilities().rayTracingPipeline ? PipelineStageBits::RayTracingShader : PipelineStageBits::None);
            const MemoryBarrierDesc inputToBuild{
                .before = {prevBlasStages,
                           AccessBits::ShaderWrite | AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite},
                .after = {PipelineStageBits::AccelerationStructureBuild,
                          AccessBits::ShaderRead | AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite},
            };
            if (auto r = commands.synchronize({.memory = {&inputToBuild, 1}}); !r) {
                return r;
            }

            auto inputSlice = groomInputBuffer_->slice();
            auto scratchSlice = groomBlasScratchBuffer_->slice();
            if (!inputSlice || !scratchSlice) { return makeError(Error::InvalidArgument); }

            RayTracingAccelerationStructureBuildDesc blasBuild{
                .destination = groomBlas_.get(),
                .source = doRefit ? groomBlas_.get() : nullptr,
                .mode = doRefit ? RayTracingAccelerationStructureBuildMode::Update
                                : RayTracingAccelerationStructureBuildMode::Build,
                .bottomLevelGeometryKind = useLss_
                    ? RayTracingBottomLevelGeometryKind::LinearSweptSpheres
                    : RayTracingBottomLevelGeometryKind::Aabbs,
                .primitiveCount = segCount,
                .aabbBuffer = useLss_ ? BufferSlice{} : *inputSlice,
                .aabbStride = 24u,
                .lssVertexBuffer = useLss_ ? *inputSlice : BufferSlice{},
                .lssVertexStride = 16u,
                .lssRadiusOffset = 12u,
                .lssChainedEndCaps = false,
                .geometryOpaque = useLss_,
                .scratchBuffer = *scratchSlice,
                .graphManagedSynchronization = true,
            };
            {
                const char* scopeName = doRefit
                    ? (useLss_ ? "GroomLssBlasUpdate" : "GroomAabbBlasUpdate")
                    : (useLss_ ? "GroomLssBlasBuild" : "GroomAabbBlasBuild");
                auto scope = context.profileScope(commands, scopeName);
                if (auto r = commands.buildRayTracingAccelerationStructure(blasBuild); !r) {
                    return r;
                }
            }

            const MemoryBarrierDesc blasToTlas{
                .before = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite},
                .after = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureRead},
            };
            if (auto r = commands.synchronize({.memory = {&blasToTlas, 1}}); !r) {
                return r;
            }
            groomBlasBuilt_ = true;
            groomBlasRevision_ = geomRev;
            groomBlasSegmentCount_ = segCount;
            outUpdated = true;
        }
        return {};
    }

    Result<> ensureTrianglesGeometryAndBlas(
        RenderGraphExecutionContext& context,
        const scene::Scene& scene,
        bool& outRebuilt)
    {
        outRebuilt = false;
        const uint64_t sceneIdentity = scene.resourceIdentity();
        const uint64_t geometryContentRev = scene.contentRevision() - scene.materialRevision();
        const auto& renderPrimitives = scene.renderPrimitives();
        const size_t primitiveCount = renderPrimitives.size();

        if (triGeometryBuilt_ &&
            triSceneIdentity_ == sceneIdentity &&
            triGeometryContentRevision_ == geometryContentRev &&
            triPrimitiveCount_ == primitiveCount) {
            return {};
        }

        std::vector<LumenHWRTTriangleVertex> packedVertices;
        std::vector<uint32_t> packedIndices;
        std::vector<PrimitiveBLASEntry> entries(primitiveCount);

        for (size_t p = 0; p < primitiveCount; ++p) {
            const scene::RenderPrimitive& prim = renderPrimitives[p];
            if (prim.mode != 4 || prim.positions.empty()) {
                continue;
            }
            if (prim.positions.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                return makeError(Error::InvalidArgument);
            }
            const uint32_t vertCount = static_cast<uint32_t>(prim.positions.size());
            const bool hasIndices = !prim.indices.empty();
            const size_t rawTriCount = hasIndices ? (prim.indices.size() / 3u) : (prim.positions.size() / 3u);
            if (rawTriCount == 0u) {
                continue;
            }
            if (rawTriCount > static_cast<size_t>(std::numeric_limits<uint32_t>::max() / 3u)) {
                return makeError(Error::InvalidArgument);
            }
            const uint32_t triCount = static_cast<uint32_t>(rawTriCount);
            const uint32_t idxCount = triCount * 3u;
            if (hasIndices) {
                for (uint32_t i = 0; i < idxCount; ++i) {
                    if (prim.indices[i] >= vertCount) {
                        return makeError(Error::InvalidArgument);
                    }
                }
            }
            if (packedVertices.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - vertCount ||
                packedIndices.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - idxCount) {
                return makeError(Error::InvalidArgument);
            }

            PrimitiveBLASEntry& entry = entries[p];
            entry.vertexOffset = static_cast<uint32_t>(packedVertices.size());
            entry.indexOffset = static_cast<uint32_t>(packedIndices.size());
            entry.vertexCount = vertCount;
            entry.triangleCount = triCount;

            const bool hasNormals = prim.normals.size() == prim.positions.size();
            const bool hasUvs = prim.texcoords0.size() == prim.positions.size();
            std::vector<float3> computedNormals;
            if (!hasNormals) {
                computedNormals.assign(vertCount, float3(0.0f, 0.0f, 0.0f));
                for (uint32_t t = 0; t < triCount; ++t) {
                    const uint32_t i0 = hasIndices ? prim.indices[t * 3u + 0u] : (t * 3u + 0u);
                    const uint32_t i1 = hasIndices ? prim.indices[t * 3u + 1u] : (t * 3u + 1u);
                    const uint32_t i2 = hasIndices ? prim.indices[t * 3u + 2u] : (t * 3u + 2u);
                    const float3 e1 = prim.positions[i1] - prim.positions[i0];
                    const float3 e2 = prim.positions[i2] - prim.positions[i0];
                    const float3 fn(
                        e1.y * e2.z - e1.z * e2.y,
                        e1.z * e2.x - e1.x * e2.z,
                        e1.x * e2.y - e1.y * e2.x);
                    computedNormals[i0] = computedNormals[i0] + fn;
                    computedNormals[i1] = computedNormals[i1] + fn;
                    computedNormals[i2] = computedNormals[i2] + fn;
                }
                for (uint32_t v = 0; v < vertCount; ++v) {
                    const float3& n = computedNormals[v];
                    const float len2 = n.x * n.x + n.y * n.y + n.z * n.z;
                    if (len2 > 1e-12f) {
                        const float invLen = 1.0f / std::sqrt(len2);
                        computedNormals[v] = float3(n.x * invLen, n.y * invLen, n.z * invLen);
                    } else {
                        computedNormals[v] = float3(0.0f, 1.0f, 0.0f);
                    }
                }
            }

            packedVertices.reserve(packedVertices.size() + vertCount);
            for (uint32_t v = 0; v < vertCount; ++v) {
                const float3& pos = prim.positions[v];
                const float3& nrm = hasNormals ? prim.normals[v] : computedNormals[v];
                const float2 uv = hasUvs ? prim.texcoords0[v] : float2(0.0f, 0.0f);
                LumenHWRTTriangleVertex vert{};
                vert.positionAndU = {pos.x, pos.y, pos.z, uv.x};
                vert.normalAndV = {nrm.x, nrm.y, nrm.z, uv.y};
                packedVertices.push_back(vert);
            }

            packedIndices.reserve(packedIndices.size() + idxCount);
            if (hasIndices) {
                packedIndices.insert(packedIndices.end(), prim.indices.begin(), prim.indices.begin() + idxCount);
            } else {
                for (uint32_t i = 0; i < idxCount; ++i) {
                    packedIndices.push_back(i);
                }
            }
        }

        if (packedVertices.empty() || packedIndices.empty()) {
            retireTrianglesGeometryResources(context);
            triPrimitives_.clear();
            triGeometryBuilt_ = true;
            triSceneIdentity_ = sceneIdentity;
            triGeometryContentRevision_ = geometryContentRev;
            triPrimitiveCount_ = primitiveCount;
            outRebuilt = true;
            return {};
        }

        const uint64_t vertexBytes = uint64_t(packedVertices.size()) * sizeof(LumenHWRTTriangleVertex);
        const uint64_t indexBytes = uint64_t(packedIndices.size()) * sizeof(uint32_t);

        auto vertexBufRes = device_->createBuffer({
            .size = vertexBytes,
            .structureStride = sizeof(LumenHWRTTriangleVertex),
            .usage = BufferUsageBits::Storage |
                BufferUsageBits::TransferDestination |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!vertexBufRes) { return makeError(vertexBufRes.error()); }
        auto vertexBuf = std::shared_ptr<Buffer>(std::move(*vertexBufRes));

        auto indexBufRes = device_->createBuffer({
            .size = indexBytes,
            .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage |
                BufferUsageBits::TransferDestination |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!indexBufRes) { return makeError(indexBufRes.error()); }
        auto indexBuf = std::shared_ptr<Buffer>(std::move(*indexBufRes));

        auto vertexStagingRes = device_->createBuffer({
            .size = vertexBytes,
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!vertexStagingRes) { return makeError(vertexStagingRes.error()); }
        auto vertexStaging = std::shared_ptr<Buffer>(std::move(*vertexStagingRes));

        auto indexStagingRes = device_->createBuffer({
            .size = indexBytes,
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!indexStagingRes) { return makeError(indexStagingRes.error()); }
        auto indexStaging = std::shared_ptr<Buffer>(std::move(*indexStagingRes));

        if (auto r = uploadHostBuffer(*vertexStaging, packedVertices.data(), vertexBytes); !r) { return r; }
        if (auto r = uploadHostBuffer(*indexStaging, packedIndices.data(), indexBytes); !r) { return r; }

        const auto rtProps = device_->queryRayTracingAccelerationStructureProperties();
        if (!rtProps) { return makeError(rtProps.error()); }

        const RayTracingAccelerationStructureBuildFlags blasFlags =
            RayTracingAccelerationStructureBuildFlags::PreferFastTrace |
            (device_->capabilities().rayTracingPositionFetch
                ? RayTracingAccelerationStructureBuildFlags::AllowDataAccess
                : RayTracingAccelerationStructureBuildFlags::None);

        uint64_t maxScratchSize = 0u;
        for (PrimitiveBLASEntry& entry : entries) {
            if (entry.triangleCount == 0u) { continue; }
            const auto sizes = device_->queryRayTracingAccelerationStructureBuildSizes({
                .type = RayTracingAccelerationStructureType::BottomLevel,
                .flags = blasFlags,
                .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                .primitiveCount = entry.triangleCount,
                .triangleVertexFormat = Format::RGB32Sfloat,
                .triangleMaxVertex = entry.vertexCount - 1u,
                .triangleIndexType = RayTracingTriangleIndexType::UInt32,
                .triangleHasTransform = false,
            });
            if (!sizes) { return makeError(sizes.error()); }
            maxScratchSize = std::max(maxScratchSize, sizes->buildScratchSize);

            auto blasRes = device_->createRayTracingAccelerationStructure({
                .type = RayTracingAccelerationStructureType::BottomLevel,
                .buildFlags = blasFlags,
                .size = sizes->accelerationStructureSize,
                .topLevelBackend = RayTracingTopLevelBackend::Standard,
            });
            if (!blasRes) { return makeError(blasRes.error()); }
            entry.blas = std::shared_ptr<RayTracingAccelerationStructure>(std::move(*blasRes));
        }

        auto scratchRes = device_->createBuffer({
            .size = maxScratchSize + rtProps->scratchAlignment,
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!scratchRes) { return makeError(scratchRes.error()); }
        auto blasScratch = std::shared_ptr<Buffer>(std::move(*scratchRes));

        CommandBuffer& commands = context.commandBuffer();
        if (auto r = commands.retainResource(vertexStaging); !r) { return r; }
        if (auto r = commands.retainResource(indexStaging); !r) { return r; }
        if (auto r = commands.retainResource(vertexBuf); !r) { return r; }
        if (auto r = commands.retainResource(indexBuf); !r) { return r; }
        if (auto r = commands.retainResource(blasScratch); !r) { return r; }

        commands.hostWriteBarrier();
        auto srcVertSlice = vertexStaging->slice();
        auto dstVertSlice = vertexBuf->slice();
        auto srcIdxSlice = indexStaging->slice();
        auto dstIdxSlice = indexBuf->slice();
        if (!srcVertSlice || !dstVertSlice || !srcIdxSlice || !dstIdxSlice) {
            return makeError(Error::InvalidArgument);
        }
        if (auto r = commands.copyBuffer(*srcVertSlice, *dstVertSlice); !r) { return r; }
        if (auto r = commands.copyBuffer(*srcIdxSlice, *dstIdxSlice); !r) { return r; }

        const MemoryBarrierDesc copyToBlasBuild{
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::AccelerationStructureBuild | PipelineStageBits::ComputeShader,
                      AccessBits::ShaderRead | AccessBits::AccelerationStructureRead},
        };
        if (auto r = commands.synchronize({.memory = {&copyToBlasBuild, 1}}); !r) { return r; }

        auto scratchSlice = blasScratch->slice();
        if (!scratchSlice) { return makeError(Error::InvalidArgument); }

        bool builtAnyBlas = false;
        {
            auto scope = context.profileScope(commands, "StandardTrianglesBlasBuild");
            for (const PrimitiveBLASEntry& entry : entries) {
                if (!entry.blas || entry.triangleCount == 0u) { continue; }
                if (builtAnyBlas) {
                    const MemoryBarrierDesc scratchReuse{
                        .before = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite},
                        .after = {PipelineStageBits::AccelerationStructureBuild,
                                  AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite},
                    };
                    if (auto r = commands.synchronize({.memory = {&scratchReuse, 1}}); !r) { return r; }
                }

                auto primVertSlice = vertexBuf->slice({
                    uint64_t(entry.vertexOffset) * sizeof(LumenHWRTTriangleVertex),
                    uint64_t(entry.vertexCount) * sizeof(LumenHWRTTriangleVertex),
                });
                auto primIdxSlice = indexBuf->slice({
                    uint64_t(entry.indexOffset) * sizeof(uint32_t),
                    uint64_t(entry.triangleCount) * 3ull * sizeof(uint32_t),
                });
                if (!primVertSlice || !primIdxSlice) { return makeError(Error::InvalidArgument); }

                if (auto r = commands.buildRayTracingAccelerationStructure({
                        .destination = entry.blas.get(),
                        .mode = RayTracingAccelerationStructureBuildMode::Build,
                        .bottomLevelGeometryKind = RayTracingBottomLevelGeometryKind::Triangles,
                        .primitiveCount = entry.triangleCount,
                        .geometryOpaque = false,
                        .scratchBuffer = *scratchSlice,
                        .graphManagedSynchronization = true,
                        .triangleVertexBuffer = *primVertSlice,
                        .triangleVertexStride = sizeof(LumenHWRTTriangleVertex),
                        .triangleMaxVertex = entry.vertexCount - 1u,
                        .triangleVertexFormat = Format::RGB32Sfloat,
                        .triangleIndexBuffer = *primIdxSlice,
                        .triangleIndexType = RayTracingTriangleIndexType::UInt32,
                        .triangleFirstVertex = 0u,
                    });
                    !r) {
                    return r;
                }
                builtAnyBlas = true;
            }
        }

        if (builtAnyBlas) {
            const MemoryBarrierDesc blasToTlas{
                .before = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite},
                .after = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureRead},
            };
            if (auto r = commands.synchronize({.memory = {&blasToTlas, 1}}); !r) { return r; }
        }

        retireTrianglesGeometryResources(context);
        triVertexBuffer_ = std::move(vertexBuf);
        triIndexBuffer_ = std::move(indexBuf);
        triPrimitives_ = std::move(entries);
        triGeometryBuilt_ = true;
        triSceneIdentity_ = sceneIdentity;
        triGeometryContentRevision_ = geometryContentRev;
        triPrimitiveCount_ = primitiveCount;
        outRebuilt = true;
        return {};
    }

    Result<> ensureTrianglesTlasResources(
        RenderGraphExecutionContext& context,
        uint32_t sceneInstanceCount,
        uint32_t totalInstanceCount)
    {
        const uint32_t requiredInstCap = std::max(sceneInstanceCount, 1u);
        const uint32_t requiredTlasCap = std::max(totalInstanceCount, 1u);
        if (triTlas_ && triTlasScratchBuffer_ &&
            triInstanceMetaBuffers_[0] && triGeometryTableBuffers_[0] && triTlasInstanceBuffers_[0] &&
            triInstanceCapacity_ >= requiredInstCap && triTlasCapacity_ >= requiredTlasCap) {
            return {};
        }

        const uint32_t newInstCap = std::max(requiredInstCap, 16u);
        const uint32_t newTlasCap = std::max(requiredTlasCap, newInstCap + 1u);
        const auto rtProps = device_->queryRayTracingAccelerationStructureProperties();
        if (!rtProps) { return makeError(rtProps.error()); }

        const auto sizes = device_->queryRayTracingAccelerationStructureBuildSizes({
            .type = RayTracingAccelerationStructureType::TopLevel,
            .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .instanceCount = newTlasCap,
        });
        if (!sizes) { return makeError(sizes.error()); }

        std::array<std::shared_ptr<Buffer>, kStagingRingCount> newMeta;
        std::array<std::shared_ptr<Buffer>, kStagingRingCount> newTable;
        std::array<std::shared_ptr<Buffer>, kStagingRingCount> newTlasInst;
        for (uint32_t i = 0; i < kStagingRingCount; ++i) {
            auto metaBuf = device_->createBuffer({
                .size = uint64_t(newInstCap) * sizeof(MeshletStreamInstanceMeta),
                .structureStride = sizeof(MeshletStreamInstanceMeta),
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            });
            if (!metaBuf) { return makeError(metaBuf.error()); }
            newMeta[i] = std::shared_ptr<Buffer>(std::move(*metaBuf));

            auto tableBuf = device_->createBuffer({
                .size = uint64_t(newInstCap) * sizeof(LumenHWRTTriangleInstanceDesc),
                .structureStride = sizeof(LumenHWRTTriangleInstanceDesc),
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            });
            if (!tableBuf) { return makeError(tableBuf.error()); }
            newTable[i] = std::shared_ptr<Buffer>(std::move(*tableBuf));

            auto instBuf = device_->createBuffer({
                .size = uint64_t(newTlasCap) * sizeof(RayTracingGPUInstance),
                .structureStride = sizeof(RayTracingGPUInstance),
                .usage = BufferUsageBits::AccelerationStructureBuildInput |
                    BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            });
            if (!instBuf) { return makeError(instBuf.error()); }
            newTlasInst[i] = std::shared_ptr<Buffer>(std::move(*instBuf));
        }

        auto scratchBuf = device_->createBuffer({
            .size = sizes->buildScratchSize + rtProps->scratchAlignment,
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!scratchBuf) { return makeError(scratchBuf.error()); }

        auto tlas = device_->createRayTracingAccelerationStructure({
            .type = RayTracingAccelerationStructureType::TopLevel,
            .buildFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .size = sizes->accelerationStructureSize,
            .topLevelBackend = RayTracingTopLevelBackend::Standard,
        });
        if (!tlas) { return makeError(tlas.error()); }

        retireTrianglesTlasResources(context);
        triInstanceMetaBuffers_ = std::move(newMeta);
        triGeometryTableBuffers_ = std::move(newTable);
        triTlasInstanceBuffers_ = std::move(newTlasInst);
        triTlasScratchBuffer_ = std::shared_ptr<Buffer>(std::move(*scratchBuf));
        triTlas_ = std::shared_ptr<RayTracingAccelerationStructure>(std::move(*tlas));
        triInstanceCapacity_ = newInstCap;
        triTlasCapacity_ = newTlasCap;
        triMetaSlot_ = 0u;
        triTableSlot_ = 0u;
        triTlasInstSlot_ = 0u;
        triTlasBuilt_ = false;
        return {};
    }

    Result<> executeTrianglesBackend(RenderGraphExecutionContext& context)
    {
        const scene::Scene* activeScene =
            (context.preparedScene() && context.preparedScene()->sourceScene)
                ? context.preparedScene()->sourceScene
                : (context.world() ? context.world()->scene() : context.runtimeScene());
        if (!activeScene) {
            return makeError(Error::InvalidArgument);
        }

        bool geometryRebuilt = false;
        if (auto r = ensureTrianglesGeometryAndBlas(context, *activeScene, geometryRebuilt); !r) {
            return r;
        }

        const auto* groomSubsystem = context.subsystem<GroomSubsystem>();
        const bool hasGroom = groomCurveMode_ != "off" &&
            groomSubsystem != nullptr &&
            groomSubsystem->snapshot().valid();
        bool groomBlasUpdated = false;
        if (hasGroom) {
            if (auto r = ensureAndBuildGroomBlas(context, groomSubsystem->snapshot(), groomBlasUpdated); !r) {
                return r;
            }
        }

        const auto& renderNodes = activeScene->renderNodes();
        const auto& renderPrimitives = activeScene->renderPrimitives();
        const auto& materials = activeScene->materials();
        if (renderNodes.size() >= kGroomRayInstanceIdBit) {
            return makeError(Error::InvalidArgument);
        }
        const uint32_t sceneInstCount = static_cast<uint32_t>(renderNodes.size());
        const bool hasTriangleGeometry = triVertexBuffer_ != nullptr && triIndexBuffer_ != nullptr && sceneInstCount > 0u;
        if (!hasTriangleGeometry && !hasGroom) {
            return context.publishAccelerationStructure("accelerationStructure", nullptr);
        }

        const uint32_t totalInstCount = sceneInstCount + (hasGroom ? 1u : 0u);
        if (auto r = ensureTrianglesTlasResources(context, sceneInstCount, totalInstCount); !r) {
            return r;
        }

        const uint64_t sceneIdentity = activeScene->resourceIdentity();
        const uint64_t geometryContentRev = activeScene->contentRevision() - activeScene->materialRevision();
        const uint64_t materialRev = activeScene->materialRevision();
        const uint64_t transformRev = activeScene->geometryTransformRevision();
        const uint64_t visibilityRev = activeScene->visibilityRevision();
        const uint64_t groomAddr = hasGroom ? groomBlas_->deviceAddress() : 0ull;

        const bool sameInputs = triTlasBuilt_ &&
            !geometryRebuilt &&
            !groomBlasUpdated &&
            triInstanceSceneIdentity_ == sceneIdentity &&
            triInstanceGeometryRev_ == geometryContentRev &&
            triInstanceMaterialRev_ == materialRev &&
            triInstanceTransformRev_ == transformRev &&
            triInstanceVisibilityRev_ == visibilityRev &&
            triLastGroomBlasAddress_ == groomAddr &&
            triInstanceCount_ == sceneInstCount;

        const bool needTlasRebuild = !sameInputs;
        const bool needMetaRefresh = needTlasRebuild ||
            (context.frameIndex() != triLastFrameIndex_ && triHadMoving_);

        CommandBuffer& commands = context.commandBuffer();

        if (needMetaRefresh) {
            const bool comparePreviousMotion = triTlasBuilt_ &&
                !geometryRebuilt &&
                triInstanceSceneIdentity_ == sceneIdentity &&
                triInstanceGeometryRev_ == geometryContentRev &&
                triTransformRevisions_.size() == sceneInstCount &&
                context.frameIndex() != triLastFrameIndex_;

            std::vector<MeshletStreamInstanceMeta> metaRecords(sceneInstCount);
            std::vector<uint64_t> nextTransformRevisions(sceneInstCount, 0u);
            std::vector<LumenHWRTTriangleInstanceDesc> tableRecords;
            std::vector<RayTracingGPUInstance> tlasInstances;
            if (needTlasRebuild) {
                tableRecords.resize(sceneInstCount);
                tlasInstances.reserve(totalInstCount);
            }
            bool anyMoving = false;

            for (uint32_t idx = 0; idx < sceneInstCount; ++idx) {
                const scene::RenderNode& renderNode = renderNodes[idx];
                nextTransformRevisions[idx] = renderNode.transformRevision;

                int32_t materialIndex = renderNode.materialIndex;
                if (materialIndex < 0 && renderNode.renderPrimitiveIndex >= 0 &&
                    static_cast<size_t>(renderNode.renderPrimitiveIndex) < renderPrimitives.size()) {
                    materialIndex = renderPrimitives[static_cast<size_t>(renderNode.renderPrimitiveIndex)].materialIndex;
                }

                uint32_t flags = 0u;
                if (renderNode.visible) {
                    flags |= kMeshletStreamInstanceVisible;
                }
                bool isMasked = false;
                bool isBlend = false;
                if (materialIndex >= 0 && static_cast<size_t>(materialIndex) < materials.size()) {
                    const scene::RenderMaterial& material = materials[static_cast<size_t>(materialIndex)];
                    if (material.doubleSided) {
                        flags |= kMeshletStreamInstanceDoubleSided;
                    }
                    if (material.alphaMode == "MASK") {
                        flags |= kMeshletStreamInstanceAlphaMasked;
                        isMasked = true;
                    } else if (material.alphaMode == "BLEND") {
                        flags |= kMeshletStreamInstanceAlphaBlend;
                        isBlend = true;
                    }
                }
                if (renderNode.visible && !isBlend) {
                    flags |= kMeshletStreamInstanceCastShadow;
                }
                if (comparePreviousMotion && renderNode.transformRevision != triTransformRevisions_[idx]) {
                    flags |= kMeshletStreamInstanceMoving;
                    anyMoving = true;
                }

                metaRecords[idx] = MeshletStreamInstanceMeta{
                    .objectId = static_cast<uint32_t>(renderNode.object),
                    .flags = flags,
                };

                if (needTlasRebuild) {
                    const uint32_t resolvedMatIdx =
                        (materialIndex >= 0 && static_cast<size_t>(materialIndex) < materials.size())
                            ? static_cast<uint32_t>(materialIndex)
                            : 0u;
                    const bool validPrim = renderNode.renderPrimitiveIndex >= 0 &&
                        static_cast<size_t>(renderNode.renderPrimitiveIndex) < triPrimitives_.size();
                    const PrimitiveBLASEntry* primEntry = validPrim
                        ? &triPrimitives_[static_cast<size_t>(renderNode.renderPrimitiveIndex)]
                        : nullptr;
                    const uint64_t blasAddr = (primEntry && primEntry->blas && primEntry->triangleCount > 0u)
                        ? primEntry->blas->deviceAddress()
                        : 0ull;

                    tableRecords[idx] = LumenHWRTTriangleInstanceDesc{
                        .vertexOffset = (primEntry && blasAddr != 0ull) ? primEntry->vertexOffset : 0u,
                        .indexOffset = (primEntry && blasAddr != 0ull) ? primEntry->indexOffset : 0u,
                        .materialIndex = resolvedMatIdx,
                        .triangleCount = (primEntry && blasAddr != 0ull) ? primEntry->triangleCount : 0u,
                    };

                    RayTracingGPUInstance tlasInst{};
                    for (uint32_t row = 0; row < 3u; ++row) {
                        tlasInst.transform[row][0] = renderNode.worldMatrix.a[0u + row];
                        tlasInst.transform[row][1] = renderNode.worldMatrix.a[4u + row];
                        tlasInst.transform[row][2] = renderNode.worldMatrix.a[8u + row];
                        tlasInst.transform[row][3] = renderNode.worldMatrix.a[12u + row];
                    }
                    uint32_t visibilityMask = 0u;
                    if (renderNode.visible && blasAddr != 0ull) {
                        if (isBlend) {
                            visibilityMask = kMeshletStreamTLASMaskAlphaBlend;
                        } else if (isMasked) {
                            visibilityMask = kMeshletStreamTLASMaskAlphaMasked | kMeshletStreamTLASMaskCastShadow;
                        } else {
                            visibilityMask = kMeshletStreamTLASMaskOpaque | kMeshletStreamTLASMaskCastShadow;
                        }
                        if ((flags & kMeshletStreamInstanceDoubleSided) != 0u) {
                            visibilityMask |= kMeshletStreamTLASMaskDoubleSided;
                        }
                    }
                    tlasInst.customIndexAndMask = (idx & 0x00ffffffu) | (visibilityMask << 24u);
                    const uint32_t opacityFlags = (isMasked || isBlend) ? 8u : 4u;
                    tlasInst.shaderBindingTableRecordOffsetAndFlags = opacityFlags << 24u;
                    tlasInst.accelerationStructureReference = blasAddr;
                    tlasInstances.push_back(tlasInst);
                }
            }

            if (needTlasRebuild && hasGroom) {
                tlasInstances.push_back(buildGroomTlasInstance());
            }

            const uint32_t nextMetaSlot = triTlasBuilt_ ? (triMetaSlot_ + 1u) % kStagingRingCount : 0u;
            if (!metaRecords.empty()) {
                if (auto r = uploadHostBuffer(*triInstanceMetaBuffers_[nextMetaSlot], metaRecords.data(),
                        uint64_t(metaRecords.size()) * sizeof(MeshletStreamInstanceMeta));
                    !r) {
                    return r;
                }
            }
            triMetaSlot_ = nextMetaSlot;

            if (needTlasRebuild) {
                const uint32_t nextTableSlot = triTlasBuilt_ ? (triTableSlot_ + 1u) % kStagingRingCount : 0u;
                const uint32_t nextTlasInstSlot = triTlasBuilt_ ? (triTlasInstSlot_ + 1u) % kStagingRingCount : 0u;
                if (!tableRecords.empty()) {
                    if (auto r = uploadHostBuffer(*triGeometryTableBuffers_[nextTableSlot], tableRecords.data(),
                            uint64_t(tableRecords.size()) * sizeof(LumenHWRTTriangleInstanceDesc));
                        !r) {
                        return r;
                    }
                }
                if (!tlasInstances.empty()) {
                    if (auto r = uploadHostBuffer(*triTlasInstanceBuffers_[nextTlasInstSlot], tlasInstances.data(),
                            uint64_t(tlasInstances.size()) * sizeof(RayTracingGPUInstance));
                        !r) {
                        return r;
                    }
                }
                triTableSlot_ = nextTableSlot;
                triTlasInstSlot_ = nextTlasInstSlot;
            }

            commands.hostWriteBarrier();

            if (needTlasRebuild) {
                if (triTlasBuilt_) {
                    const PipelineStageBits prevStages =
                        PipelineStageBits::ComputeShader |
                        PipelineStageBits::AccelerationStructureBuild |
                        (device_->capabilities().rayTracingPipeline ? PipelineStageBits::RayTracingShader : PipelineStageBits::None);
                    const MemoryBarrierDesc prevTlasToBuild{
                        .before = {prevStages, AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite},
                        .after = {PipelineStageBits::AccelerationStructureBuild,
                                  AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite},
                    };
                    if (auto r = commands.synchronize({.memory = {&prevTlasToBuild, 1}}); !r) { return r; }
                }

                auto instSlice = triTlasInstanceBuffers_[triTlasInstSlot_]->slice(
                    {0u, uint64_t(totalInstCount) * sizeof(RayTracingGPUInstance)});
                auto scratchSlice = triTlasScratchBuffer_->slice();
                if (!instSlice || !scratchSlice) { return makeError(Error::InvalidArgument); }

                {
                    auto scope = context.profileScope(commands, "StandardTrianglesTlasBuild");
                    if (auto r = commands.buildRayTracingAccelerationStructure({
                            .destination = triTlas_.get(),
                            .mode = RayTracingAccelerationStructureBuildMode::Build,
                            .instanceBuffer = *instSlice,
                            .instanceCount = totalInstCount,
                            .scratchBuffer = *scratchSlice,
                            .graphManagedSynchronization = true,
                        });
                        !r) {
                        return r;
                    }
                }

                const PipelineStageBits dstStages =
                    (device_->capabilities().rayQuery ? PipelineStageBits::ComputeShader : PipelineStageBits::None) |
                    (device_->capabilities().rayTracingPipeline ? PipelineStageBits::RayTracingShader : PipelineStageBits::None);
                const MemoryBarrierDesc tlasToReaders{
                    .before = {PipelineStageBits::AccelerationStructureBuild, AccessBits::AccelerationStructureWrite},
                    .after = {dstStages == PipelineStageBits::None ? PipelineStageBits::AllCommands : dstStages,
                              AccessBits::AccelerationStructureRead | AccessBits::ShaderRead},
                };
                if (auto r = commands.synchronize({.memory = {&tlasToReaders, 1}}); !r) { return r; }

                triTlasBuilt_ = true;
                triInstanceSceneIdentity_ = sceneIdentity;
                triInstanceGeometryRev_ = geometryContentRev;
                triInstanceMaterialRev_ = materialRev;
                triInstanceTransformRev_ = transformRev;
                triInstanceVisibilityRev_ = visibilityRev;
                triLastGroomBlasAddress_ = groomAddr;
                triInstanceCount_ = sceneInstCount;
            }

            triTransformRevisions_ = std::move(nextTransformRevisions);
            triHadMoving_ = anyMoving;
        }
        triLastFrameIndex_ = context.frameIndex();

        // Retain all live geometry, BLASes, metadata, and TLAS resources for downstream RayQuery passes.
        if (triVertexBuffer_) {
            if (auto r = commands.retainResource(triVertexBuffer_); !r) { return r; }
        }
        if (triIndexBuffer_) {
            if (auto r = commands.retainResource(triIndexBuffer_); !r) { return r; }
        }
        for (const PrimitiveBLASEntry& entry : triPrimitives_) {
            if (entry.blas) {
                if (auto r = commands.retainResource(entry.blas->retainAllocation()); !r) { return r; }
            }
        }
        if (hasGroom && groomBlas_) {
            if (auto r = commands.retainResource(groomBlas_->retainAllocation()); !r) { return r; }
        }
        if (auto r = commands.retainResource(triInstanceMetaBuffers_[triMetaSlot_]); !r) { return r; }
        if (auto r = commands.retainResource(triGeometryTableBuffers_[triTableSlot_]); !r) { return r; }
        if (auto r = commands.retainResource(triTlas_->retainAllocation()); !r) { return r; }

        if (auto* gpuScene = context.subsystem<GPUSceneSubsystem>()) {
            LumenHardwareRayTracingStreamView view{};
            view.instanceMetaBuffer = triInstanceMetaBuffers_[triMetaSlot_].get();
            view.instanceMetaCount = sceneInstCount;
            view.gpuSceneOpaqueClassified = true;
            view.hasTessellationSidecar = false;
            view.hasSkinningSidecar = false;
            view.hasGroomInstance = hasGroom;
            view.usesStandardTriangles = true;
            view.triangleGeometryTable = triGeometryTableBuffers_[triTableSlot_].get();
            view.triangleVertices = triVertexBuffer_.get();
            view.triangleIndices = triIndexBuffer_.get();
            view.triangleGeometryCount = sceneInstCount;
            gpuScene->publishRayTracingStream(triTlas_.get(), context.frameIndex(), sceneIdentity, view);
        }

        return context.publishAccelerationStructure("accelerationStructure", triTlas_.get());
    }

    void retireTrianglesGeometryResources(RenderGraphExecutionContext& context)
    {
        if (context.subsystems() != nullptr) {
            if (triVertexBuffer_) { context.subsystems()->retire(triVertexBuffer_); }
            if (triIndexBuffer_) { context.subsystems()->retire(triIndexBuffer_); }
            for (auto& entry : triPrimitives_) {
                if (entry.blas) { context.subsystems()->retire(entry.blas); }
            }
        }
        triVertexBuffer_.reset();
        triIndexBuffer_.reset();
        triPrimitives_.clear();
    }

    void retireTrianglesTlasResources(RenderGraphExecutionContext& context)
    {
        if (context.subsystems() != nullptr) {
            for (auto& b : triInstanceMetaBuffers_) { if (b) { context.subsystems()->retire(b); } }
            for (auto& b : triGeometryTableBuffers_) { if (b) { context.subsystems()->retire(b); } }
            for (auto& b : triTlasInstanceBuffers_) { if (b) { context.subsystems()->retire(b); } }
            if (triTlasScratchBuffer_) { context.subsystems()->retire(triTlasScratchBuffer_); }
            if (triTlas_) { context.subsystems()->retire(triTlas_); }
        }
        for (auto& b : triInstanceMetaBuffers_) { b.reset(); }
        for (auto& b : triGeometryTableBuffers_) { b.reset(); }
        for (auto& b : triTlasInstanceBuffers_) { b.reset(); }
        triTlasScratchBuffer_.reset();
        triTlas_.reset();
    }

    void resetTrianglesResources()
    {
        triVertexBuffer_.reset();
        triIndexBuffer_.reset();
        triPrimitives_.clear();
        triGeometryBuilt_ = false;
        triSceneIdentity_ = 0u;
        triGeometryContentRevision_ = 0u;
        triPrimitiveCount_ = 0u;

        for (auto& b : triInstanceMetaBuffers_) { b.reset(); }
        for (auto& b : triGeometryTableBuffers_) { b.reset(); }
        for (auto& b : triTlasInstanceBuffers_) { b.reset(); }
        triTlasScratchBuffer_.reset();
        triTlas_.reset();
        triInstanceCapacity_ = 0u;
        triTlasCapacity_ = 0u;
        triMetaSlot_ = 0u;
        triTableSlot_ = 0u;
        triTlasInstSlot_ = 0u;
        triTlasBuilt_ = false;
        triInstanceSceneIdentity_ = 0u;
        triInstanceGeometryRev_ = 0u;
        triInstanceMaterialRev_ = 0u;
        triInstanceTransformRev_ = 0u;
        triInstanceVisibilityRev_ = 0u;
        triLastGroomBlasAddress_ = 0u;
        triInstanceCount_ = 0u;
        triLastFrameIndex_ = 0u;
        triHadMoving_ = false;
        triTransformRevisions_.clear();
    }

    void resetGroomResources()
    {
        groomInputBuffer_.reset();
        groomBlasScratchBuffer_.reset();
        groomBlas_.reset();
        mergedTlasInstanceBuffer_.reset();
        mergedTlasScratchBuffer_.reset();
        mergedTlas_.reset();
        for (auto& s : groomInstanceStaging_) { s.reset(); }
        groomBlasCapacity_ = 0u;
        groomBlasSegmentCount_ = 0u;
        groomBlasRevision_ = 0u;
        groomBlasBuildFlags_ = RayTracingAccelerationStructureBuildFlags::None;
        groomBlasBuilt_ = false;
        mergedTlasCapacity_ = 0u;
        mergedTlasSceneInstCount_ = 0u;
        mergedTlasBuilt_ = false;
        stagingSlot_ = 0u;
    }

    Result<> ensureGroomBlasResources(
        RenderGraphExecutionContext& context,
        uint32_t segmentCount,
        RayTracingAccelerationStructureBuildFlags buildFlags)
    {
        if (groomBlas_ && groomInputBuffer_ && groomBlasScratchBuffer_ &&
            groomBlasCapacity_ >= segmentCount && groomBlasBuildFlags_ == buildFlags) {
            return {};
        }
        const uint32_t newCap = std::max(segmentCount, 1024u);
        const auto rtProps = device_->queryRayTracingAccelerationStructureProperties();
        if (!rtProps) { return makeError(rtProps.error()); }

        const auto sizes = device_->queryRayTracingAccelerationStructureBuildSizes({
            .type = RayTracingAccelerationStructureType::BottomLevel,
            .flags = buildFlags,
            .bottomLevelGeometryKind = useLss_
                ? RayTracingBottomLevelGeometryKind::LinearSweptSpheres
                : RayTracingBottomLevelGeometryKind::Aabbs,
            .primitiveCount = newCap,
            .lssChainedEndCaps = false,
        });
        if (!sizes) { return makeError(sizes.error()); }

        const uint64_t rawInputBytes = useLss_
            ? (uint64_t(newCap) * 2ull * 16ull)
            : (uint64_t(newCap) * 24ull);
        const uint64_t inputBytes = (rawInputBytes + 15ull) & ~15ull;
        auto inputBuf = device_->createBuffer({
            .size = inputBytes,
            .usage = BufferUsageBits::Storage |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!inputBuf) { return makeError(inputBuf.error()); }

        const uint64_t scratchSize = std::max(sizes->buildScratchSize, sizes->updateScratchSize) + rtProps->scratchAlignment;
        auto scratchBuf = device_->createBuffer({
            .size = scratchSize,
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!scratchBuf) { return makeError(scratchBuf.error()); }

        auto blas = device_->createRayTracingAccelerationStructure({
            .type = RayTracingAccelerationStructureType::BottomLevel,
            .buildFlags = buildFlags,
            .size = sizes->accelerationStructureSize,
            .topLevelBackend = RayTracingTopLevelBackend::Standard,
        });
        if (!blas) { return makeError(blas.error()); }

        if (context.subsystems() != nullptr) {
            if (groomInputBuffer_) { context.subsystems()->retire(groomInputBuffer_); }
            if (groomBlasScratchBuffer_) { context.subsystems()->retire(groomBlasScratchBuffer_); }
            if (groomBlas_) { context.subsystems()->retire(groomBlas_); }
        }
        groomInputBuffer_ = std::shared_ptr<Buffer>(std::move(*inputBuf));
        groomBlasScratchBuffer_ = std::shared_ptr<Buffer>(std::move(*scratchBuf));
        groomBlas_ = std::shared_ptr<RayTracingAccelerationStructure>(std::move(*blas));
        groomBlasCapacity_ = newCap;
        groomBlasBuildFlags_ = buildFlags;
        groomBlasBuilt_ = false;
        return {};
    }

    Result<> ensureMergedTlasResources(RenderGraphExecutionContext& context, uint32_t totalInstanceCount)
    {
        if (mergedTlas_ && mergedTlasInstanceBuffer_ && mergedTlasScratchBuffer_ &&
            groomInstanceStaging_[0] && mergedTlasCapacity_ >= totalInstanceCount) {
            return {};
        }
        const uint32_t newCap = std::max(totalInstanceCount, 16u);
        const auto rtProps = device_->queryRayTracingAccelerationStructureProperties();
        if (!rtProps) { return makeError(rtProps.error()); }

        const auto sizes = device_->queryRayTracingAccelerationStructureBuildSizes({
            .type = RayTracingAccelerationStructureType::TopLevel,
            .flags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .instanceCount = newCap,
        });
        if (!sizes) { return makeError(sizes.error()); }

        auto instBuf = device_->createBuffer({
            .size = uint64_t(newCap) * sizeof(RayTracingGPUInstance),
            .structureStride = sizeof(RayTracingGPUInstance),
            .usage = BufferUsageBits::TransferDestination |
                BufferUsageBits::AccelerationStructureBuildInput |
                BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!instBuf) { return makeError(instBuf.error()); }

        const uint64_t scratchSize = sizes->buildScratchSize + rtProps->scratchAlignment;
        auto scratchBuf = device_->createBuffer({
            .size = scratchSize,
            .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!scratchBuf) { return makeError(scratchBuf.error()); }

        auto tlas = device_->createRayTracingAccelerationStructure({
            .type = RayTracingAccelerationStructureType::TopLevel,
            .buildFlags = RayTracingAccelerationStructureBuildFlags::PreferFastTrace,
            .size = sizes->accelerationStructureSize,
            .topLevelBackend = RayTracingTopLevelBackend::Standard,
        });
        if (!tlas) { return makeError(tlas.error()); }

        std::array<std::shared_ptr<Buffer>, kStagingRingCount> newStaging;
        for (uint32_t i = 0; i < kStagingRingCount; ++i) {
            auto st = device_->createBuffer({
                .size = sizeof(RayTracingGPUInstance),
                .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            });
            if (!st) { return makeError(st.error()); }
            newStaging[i] = std::shared_ptr<Buffer>(std::move(*st));
        }

        if (context.subsystems() != nullptr) {
            if (mergedTlasInstanceBuffer_) { context.subsystems()->retire(mergedTlasInstanceBuffer_); }
            if (mergedTlasScratchBuffer_) { context.subsystems()->retire(mergedTlasScratchBuffer_); }
            if (mergedTlas_) { context.subsystems()->retire(mergedTlas_); }
            for (auto& s : groomInstanceStaging_) {
                if (s) { context.subsystems()->retire(s); }
            }
        }
        mergedTlasInstanceBuffer_ = std::shared_ptr<Buffer>(std::move(*instBuf));
        mergedTlasScratchBuffer_ = std::shared_ptr<Buffer>(std::move(*scratchBuf));
        mergedTlas_ = std::shared_ptr<RayTracingAccelerationStructure>(std::move(*tlas));
        groomInstanceStaging_ = std::move(newStaging);
        mergedTlasCapacity_ = newCap;
        mergedTlasBuilt_ = false;
        return {};
    }

    Device* device_ = nullptr;
    std::shared_ptr<MeshletStreamRuntime> geometry_;
    bool usesTrianglesBackend_ = false;
    std::string groomCurveMode_ = "auto";
    bool useLss_ = false;
    bool groomKernelCompiled_ = false;
    ComputeKernel groomCurveInputKernel_;

    std::shared_ptr<Buffer> groomInputBuffer_;
    std::shared_ptr<Buffer> groomBlasScratchBuffer_;
    std::shared_ptr<RayTracingAccelerationStructure> groomBlas_;
    uint32_t groomBlasCapacity_ = 0u;
    uint32_t groomBlasSegmentCount_ = 0u;
    uint64_t groomBlasRevision_ = 0u;
    RayTracingAccelerationStructureBuildFlags groomBlasBuildFlags_ = RayTracingAccelerationStructureBuildFlags::None;
    bool groomBlasBuilt_ = false;

    std::shared_ptr<Buffer> mergedTlasInstanceBuffer_;
    std::shared_ptr<Buffer> mergedTlasScratchBuffer_;
    std::shared_ptr<RayTracingAccelerationStructure> mergedTlas_;
    std::array<std::shared_ptr<Buffer>, kStagingRingCount> groomInstanceStaging_;
    uint32_t mergedTlasCapacity_ = 0u;
    uint32_t mergedTlasSceneInstCount_ = 0u;
    bool mergedTlasBuilt_ = false;
    uint32_t stagingSlot_ = 0u;

    std::shared_ptr<Buffer> triVertexBuffer_;
    std::shared_ptr<Buffer> triIndexBuffer_;
    std::vector<PrimitiveBLASEntry> triPrimitives_;
    bool triGeometryBuilt_ = false;
    uint64_t triSceneIdentity_ = 0u;
    uint64_t triGeometryContentRevision_ = 0u;
    size_t triPrimitiveCount_ = 0u;

    std::array<std::shared_ptr<Buffer>, kStagingRingCount> triInstanceMetaBuffers_;
    std::array<std::shared_ptr<Buffer>, kStagingRingCount> triGeometryTableBuffers_;
    std::array<std::shared_ptr<Buffer>, kStagingRingCount> triTlasInstanceBuffers_;
    std::shared_ptr<Buffer> triTlasScratchBuffer_;
    std::shared_ptr<RayTracingAccelerationStructure> triTlas_;
    uint32_t triInstanceCapacity_ = 0u;
    uint32_t triTlasCapacity_ = 0u;
    uint32_t triMetaSlot_ = 0u;
    uint32_t triTableSlot_ = 0u;
    uint32_t triTlasInstSlot_ = 0u;
    bool triTlasBuilt_ = false;
    uint64_t triInstanceSceneIdentity_ = 0u;
    uint64_t triInstanceGeometryRev_ = 0u;
    uint64_t triInstanceMaterialRev_ = 0u;
    uint64_t triInstanceTransformRev_ = 0u;
    uint64_t triInstanceVisibilityRev_ = 0u;
    uint64_t triLastGroomBlasAddress_ = 0u;
    uint32_t triInstanceCount_ = 0u;
    uint64_t triLastFrameIndex_ = 0u;
    bool triHadMoving_ = false;
    std::vector<uint64_t> triTransformRevisions_;
};

} // namespace

std::unique_ptr<RenderGraphPass> createSceneAccelerationStructurePass()
{
    return std::make_unique<SceneAccelerationStructurePass>();
}

} // namespace metallic::render::builtin_pass
