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
#include <memory>
#include <string>

namespace metallic::render::builtin_pass {
namespace {

class SceneAccelerationStructurePass final : public ComputePass {
public:
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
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
    RenderGraphSceneDependency sceneDependency() const override { return {RenderGraphSceneSource::World}; }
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
        reflection.addAccelerationStructureOutput("accelerationStructure", "Streamed CLAS (+ optional Groom Curve BLAS) scene TLAS")
            .buildReadWrite();
        return reflection;
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device || !context.preparedScene || !context.preparedScene->geometry ||
            !context.preparedScene->geometry->ready()) {
            log = "SceneAccelerationStructurePass requires a prepared CLAS geometry stream.";
            return makeError(Error::Unsupported);
        }
        device_ = context.device;
        geometry_ = context.preparedScene->geometry;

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
        if (!geometry_ || !device_) { return makeError(Error::InvalidArgument); }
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

        const GroomSnapshot& snap = groomSubsystem->snapshot();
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

            RayTracingGPUInstance groomInstance{};
            groomInstance.transform[0][0] = 1.0f;
            groomInstance.transform[1][1] = 1.0f;
            groomInstance.transform[2][2] = 1.0f;
            groomInstance.customIndexAndMask = (kGroomRayInstanceIdBit & 0x00ffffffu) | (0xffu << 24u);
            // VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR (0x1) |
            // (useLss_ ? FORCE_OPAQUE (0x4) : FORCE_NO_OPAQUE (0x8))
            const uint32_t instanceFlags = 0x1u | (useLss_ ? 0x4u : 0x8u);
            groomInstance.shaderBindingTableRecordOffsetAndFlags = instanceFlags << 24u;
            groomInstance.accelerationStructureReference = groomBlas_->deviceAddress();

            void* mapped = staging->map();
            if (!mapped) { return makeError(Error::Failure); }
            std::memcpy(mapped, &groomInstance, sizeof(groomInstance));
            staging->flush({0u, sizeof(groomInstance)});
            staging->unmap();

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
};

} // namespace

std::unique_ptr<RenderGraphPass> createSceneAccelerationStructurePass()
{
    return std::make_unique<SceneAccelerationStructurePass>();
}

} // namespace metallic::render::builtin_pass
