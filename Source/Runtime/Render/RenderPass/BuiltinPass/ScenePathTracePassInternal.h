#pragma once

#include "Runtime/Material/MaterialClosureClassification.h"
#include "Runtime/Render/ClusterLightGrid.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/MaterialCoverageShader.h"
#include "Runtime/Render/Core/PathTraceShaderPolicy.h"
#include "Runtime/Render/Core/PathTraceStageParameters.h"
#include "Runtime/Render/Core/RayTracingKernel.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/GAPI/CommandSubmission.h"
#include "Runtime/Render/GAPI/TextureFormat.h"
#include "Runtime/Render/Material/MaterialExecutable.h"
#include "Runtime/Render/Material/OpenPBRLutData.h"
#include "Runtime/Render/Material/RayMaterialQueue.h"
#include "Runtime/Render/MaterialBinning.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/RealtimeDecals.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/SceneLightResources.h"
#include "Runtime/Render/ScreenSpaceShadows.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLights.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Shadow/VirtualShadowMapWorld.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneLightFrustum.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/Subsystem/TerrainVirtualTextureSubsystem.h"
#include "Runtime/Scene/SceneLighting.h"
#include "StreamRayTracingBindings.h"
#include "TerrainVirtualTextureCache.h"

#include <spdlog/spdlog.h>

#include <array>
#include <atomic>
#include <chrono>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef METALLIC_HAS_RTXCR
#define METALLIC_HAS_RTXCR 0
#endif

#ifndef METALLIC_RTXCR_SHADER_INCLUDE_DIR
#define METALLIC_RTXCR_SHADER_INCLUDE_DIR ""
#endif

namespace metallic::render::builtin_pass {

namespace scene_path_trace_detail {

// Single-frame quadrature for closures that cannot use the split-sum IBL path.
// This budget is independent of the path tracer's samples per frame.
constexpr uint32_t kDefaultRealtimeEnvironmentSamples = 64;
constexpr uint32_t kMaxRealtimeEnvironmentSamples = 1024;

// Radiance-cache related constants for RTXGI SHaRC.
constexpr uint32_t kSharcDefaultEntriesLog2 = 22;
constexpr uint32_t kSharcMinEntriesLog2 = 16;
constexpr uint32_t kSharcMaxEntriesLog2 = 24;
constexpr uint32_t kSharcMaintenanceBlockSize = 256;
constexpr uint32_t kSharcDefaultMaxAccumulatedFrames = 20;
constexpr uint32_t kSharcDefaultStaleFrameNum = 60;
constexpr uint32_t kSharcDefaultUpdateStride = 5;

enum class PathTracePermutation : uint32_t {
    Base = 0,
    SharcUpdate,
    SharcQuery,
    Count
};

constexpr const char* toString(PathTracePermutation permutation)
{
    switch (permutation) {
    case PathTracePermutation::Base:
        return "base";
    case PathTracePermutation::SharcUpdate:
        return "sharc-update";
    case PathTracePermutation::SharcQuery:
        return "sharc-query";
    default:
        return "?";
    }
}

constexpr ComputeResourceMember kLightGridMembers[] = {
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightGridParams),
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightGridLights),
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightGridCandidates),
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightGridCells),
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightGridIndices)
};
constexpr ComputeResourceMember kRasterGeometryMembers[] = {
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rasterInstances),
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rasterMaterials)
};
constexpr std::array kDecalBuffers{
    METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, decals.records),
    METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, decals.tileRanges),
    METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, decals.tileIndices),
    METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, decals.materials),
    METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, decals.receiverMasks)
};
constexpr ComputeResourceMember kStreamGeometryMembers[] = {
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamRecords),
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamGroups),
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamPages),
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamPageTable),
    METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rasterFrameInfo)
};
// Deferred shading can reuse these scene packet slots. RTXDI owns them in its own pass.
struct LumenReceiverOutput {
    const char* name;
    const char* description;
    Format format;
    ComputeResourceMember member;
    const char* optIn = nullptr;
    bool defaultEnabled = true;
};
constexpr LumenReceiverOutput kLumenReceiverOutputs[] = {
    {"lumenPosition", "World position and positive linear view depth", Format::RGBA32Sfloat,
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, positionCurrent), "exportLumenPosition", true},
    {"lumenNormal", "World shading normal", Format::RGBA16Sfloat,
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, normalCurrent)},
    {"lumenDiffuse", "Diffuse response including material occlusion and view transmittance", Format::RGBA16Sfloat,
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, baseColorMetalness), "exportLumenDiffuse", true},
    {"lumenDiffuseAlbedo", "Unoccluded diffuse response and receiver validity", Format::RGBA16Sfloat,
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, noisyDiffuse), "exportLumenDiffuseAlbedo", false},
    {"lumenPreviousPosition", "Previous world position of the current receiver and validity",
        Format::RGBA32Sfloat, METALLIC_RESOURCE_MEMBER(SceneResourceParameters, positionPrevious), "exportLumenPreviousPosition", false},
    {"lumenSpecular", "Integrated single-lobe specular response and perceptual roughness",
        Format::RGBA16Sfloat, METALLIC_RESOURCE_MEMBER(SceneResourceParameters, noisySpecular), "exportLumenSpecular", false},
};

auto lumenReceiverOutputs(const RenderGraphProperties& properties)
{
    return std::span{kLumenReceiverOutputs} | std::views::filter([&properties](const LumenReceiverOutput& output) {
        return output.optIn == nullptr || boolProperty(&properties, output.optIn, output.defaultEnabled);
    });
}
constexpr uint32_t kOpenPBRLut2DCount = 6;
constexpr uint32_t kOpenPBRLut3DCount = 2;
struct LutTexture {
    struct UploadState {
        ResourceState state = ResourceState::Undefined;
        bool uploaded = false;
    };
    std::unique_ptr<Buffer> uploadBuffer;
    std::unique_ptr<Texture> texture;
    std::unique_ptr<TextureView> view;
    std::shared_ptr<UploadState> uploadState = std::make_shared<UploadState>();
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
};

template<size_t Num2D, size_t Num3D>
class LutResources final {
public:
    Result<> prepare(Device& device, std::span<const openpbr::LutPayload, Num2D + Num3D> payloads, std::string& log)
    {
        if (valid()) {
            return {};
        }

        clear();
        // Stable Adobe LUT IDs: the shader stores 2D and 3D views separately.
        uint32_t next2D = 0, next3D = 0;
        for (const auto& payload : payloads) {
            auto& texture = payload.depth > 1 ? lut3D_[next3D++] : lut2D_[next2D++];
            auto result = createLutTexture(device, payload.pixels, payload.byteSize, payload.format,
                payload.width, payload.height, payload.depth, payload.label, texture, log);
            if (!result) {
                clear();
                return result;
            }
        }

        refreshViews();
        return {};
    }

    Result<> upload(CommandBuffer& commandBuffer)
    {
        for (LutTexture& texture : lut2D_) {
            Result<> result = uploadTexture(commandBuffer, texture);
            if (!result) {
                return result;
            }
        }
        for (LutTexture& texture : lut3D_) {
            Result<> result = uploadTexture(commandBuffer, texture);
            if (!result) {
                return result;
            }
        }
        return {};
    }

    bool valid() const
    {
        return std::all_of(
            lut2D_.begin(),
            lut2D_.end(),
            [](const LutTexture& texture) {
                return texture.texture != nullptr && texture.view != nullptr;
            }) &&
            std::all_of(
                lut3D_.begin(),
                lut3D_.end(),
                [](const LutTexture& texture) {
                    return texture.texture != nullptr && texture.view != nullptr;
                });
    }

    const std::array<TextureView*, Num2D>& lut2DViews() const
    {
        return lut2DViews_;
    }

    const std::array<TextureView*, Num3D>& lut3DViews() const
    {
        return lut3DViews_;
    }

private:
    void clear()
    {
        for (LutTexture& texture : lut2D_) {
            texture = LutTexture{};
        }
        for (LutTexture& texture : lut3D_) {
            texture = LutTexture{};
        }
        lut2DViews_.fill(nullptr);
        lut3DViews_.fill(nullptr);
    }

    void refreshViews()
    {
        for (size_t index = 0; index < lut2D_.size(); ++index) {
            lut2DViews_[index] = lut2D_[index].view.get();
        }
        for (size_t index = 0; index < lut3D_.size(); ++index) {
            lut3DViews_[index] = lut3D_[index].view.get();
        }
    }

    static Result<> createLutTexture(
        Device& device,
        const void* pixels,
        uint64_t byteSize,
        Format format,
        uint32_t width,
        uint32_t height,
        uint32_t depth,
        std::string_view label,
        LutTexture& outTexture,
        std::string& log)
    {
        if (pixels == nullptr || width == 0 || height == 0 || depth == 0) {
            return makeError(Error::InvalidArgument);
        }

        outTexture = LutTexture{};
        outTexture.width = width;
        outTexture.height = height;
        outTexture.depth = depth;
        Result<> result = device.createBuffer(BufferDesc{
                .size = byteSize,
                .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
            }).transform([&](auto rhiValue) { outTexture.uploadBuffer = std::move(rhiValue); });
        if (!result || outTexture.uploadBuffer == nullptr) {
            log += resultMessage(std::string("createBuffer(") + std::string(label) + " upload)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }

        void* mapped = outTexture.uploadBuffer->map();
        if (mapped == nullptr) {
            log += "LUT upload buffer map failed: ";
            log += label;
            log += '\n';
            return makeError(Error::Failure);
        }
        std::memcpy(mapped, pixels, static_cast<size_t>(byteSize));
        outTexture.uploadBuffer->flush({0, byteSize});
        outTexture.uploadBuffer->unmap();

        result = device.createTexture(TextureDesc{
                .type = depth > 1 ? TextureType::Texture3D : TextureType::Texture2D,
                .usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
                .format = format,
                .width = width,
                .height = height,
                .depth = depth,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = MemoryLocation::Device,
            }).transform([&](auto rhiValue) { outTexture.texture = std::move(rhiValue); });
        if (!result || outTexture.texture == nullptr) {
            log += resultMessage(std::string("createTexture(") + std::string(label) + ")", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }

        result = device.createTextureView(*outTexture.texture,
            TextureViewDesc{
                .format = format,
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            }).transform([&](auto rhiValue) { outTexture.view = std::move(rhiValue); });
        if (!result || outTexture.view == nullptr) {
            log += resultMessage(std::string("createTextureView(") + std::string(label) + ")", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }
        return {};
    }

    static Result<> uploadTexture(CommandBuffer& commandBuffer, LutTexture& texture)
    {
        if (texture.uploadState->uploaded) {
            return {};
        }
        if (texture.uploadBuffer == nullptr || texture.texture == nullptr) {
            return makeError(Error::InvalidArgument);
        }

        using namespace detail;
        auto upload = texture.uploadBuffer->slice({0, texture.uploadBuffer->desc().size});
        if (!upload) { return makeError(upload.error()); }
        const std::array resources{
            GraphAccessResource{RenderGraphResourceType::Texture2D, texture.uploadState->state},
            GraphAccessResource{RenderGraphResourceType::Buffer, ResourceState::General,
                {PipelineStageBits::Host, AccessBits::HostWrite}}};
        const std::array bindings{GraphAccessBinding{.texture = texture.texture.get()},
            GraphAccessBinding{.buffer = *upload}};
        const std::array accesses{
            GraphAccessPass{.uses = {{0, ResourceState::TransferDestination,
                {PipelineStageBits::Transfer, AccessBits::TransferWrite}, true},
                {1, ResourceState::TransferSource, {PipelineStageBits::Transfer, AccessBits::TransferRead}, false}}},
            GraphAccessPass{.uses = {{0, ResourceState::ShaderRead,
                // Device-shared LUTs can subsequently serve either compute or
                // ray-generation shading, including after a backend switch.
                {PipelineStageBits::AllCommands, AccessBits::ShaderRead}, false}}}};
        auto plan = buildGraphAccessPlan(resources, accesses);
        if (!plan) { return makeError(plan.error()); }
        auto result = commandBuffer.retainResource(texture.view->retainTexture());
        if (!result) { return result; }
        const auto state = texture.uploadState;
        result = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>([] {}, [state] {
            state->state = ResourceState::Undefined;
            state->uploaded = false;
        }));
        if (!result) { return result; }
        result = recordGraphAccessBarriers(commandBuffer, plan->passes[0], bindings);
        if (!result) { return result; }

        if (auto commandResult = (texture.uploadBuffer.get())->slice().and_then([&](const auto& bufferSlice) { return commandBuffer.copyBufferToTexture(BufferTextureRegion{
            .texture = texture.texture.get(),
            .buffer = bufferSlice,
            .width = texture.width,
            .height = texture.height,
            .depth = texture.depth,
            .mipLevel = 0,
            .baseLayer = 0,
        }); }); !commandResult) { return commandResult; }

        result = recordGraphAccessBarriers(commandBuffer, plan->passes[1], bindings);
        if (!result) { return result; }
        state->state = ResourceState::ShaderRead;
        state->uploaded = true;
        return {};
    }

    std::array<LutTexture, Num2D> lut2D_;
    std::array<LutTexture, Num3D> lut3D_;
    std::array<TextureView*, Num2D> lut2DViews_{};
    std::array<TextureView*, Num3D> lut3DViews_{};
};

struct ScenePathTraceCameraSnapshot {
    float eye[4] = {};
    float center[4] = {};
    float upProjection[4] = {};
    float viewport[4] = {};
    float clipOrtho[4] = {};
    bool operator==(const ScenePathTraceCameraSnapshot&) const = default;
};

// Bit 31 is reserved for the Deferred primary ray. PT keeps its cloudy environment.
constexpr uint32_t kSceneDeferredIndependentViewClouds = 1u << 31u;
// Bits 16..22 are unused by Deferred (PT stores transmission samples/depth there);
// Deferred packs pre-exposed RGBA16F HDR mode + biased power-of-two exponent here.
constexpr uint32_t kSceneDeferredPreExposedHdr = 1u << 16u;
constexpr uint32_t kSceneDeferredPreExposureExpShift = 17u;
constexpr uint32_t kSceneDeferredPreExposureExpMask = 0x3fu;
constexpr int32_t kSceneDeferredPreExposureExpBias = 32;
constexpr uint32_t kSceneDeferredPixelBinning = 1u << 23u;

struct CameraAtmosphereView {
    std::unique_ptr<Buffer> aerial;
    std::unique_ptr<Texture> aerialVolume;
    std::unique_ptr<TextureView> aerialVolumeView;
    std::unique_ptr<Buffer> skyDispatch;
    std::unique_ptr<Texture> sky;
    std::unique_ptr<TextureView> skyView;

    Result<> initialize(Device& device, bool privateAerial)
    {
        using Atmosphere = AtmosphereResourcesGPU;
        constexpr uint32_t size = Atmosphere::kAerialSize;
        if (privateAerial) {
            auto buffer = device.createBuffer({.size = uint64_t(size) * size * size * 2 * 16,
                .structureStride = 16, .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::Device});
            if (!buffer) { return makeError(buffer.error()); }
            aerial = std::move(*buffer);
            auto volume = device.createTexture({.type = TextureType::Texture3D,
                .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled, .format = Format::RGBA16Sfloat,
                .width = size, .height = size, .depth = size * 2u, .mipCount = 1, .layerCount = 1,
                .memoryLocation = MemoryLocation::Device});
            if (!volume) { return makeError(volume.error()); }
            aerialVolume = std::move(*volume);
            auto volumeView = device.createTextureView(*aerialVolume, {.format = Format::RGBA16Sfloat,
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}});
            if (!volumeView) { return makeError(volumeView.error()); }
            aerialVolumeView = std::move(*volumeView);
        }
        auto dispatchBuffer = device.createBuffer({.size = 3 * sizeof(uint32_t), .structureStride = sizeof(uint32_t),
            .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect, .memoryLocation = MemoryLocation::Device});
        if (!dispatchBuffer) { return makeError(dispatchBuffer.error()); }
        skyDispatch = std::move(*dispatchBuffer);
        auto texture = device.createTexture({.type = TextureType::Texture2D,
            .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled, .format = Format::RGBA32Sfloat,
            .width = Atmosphere::kSkyViewWidth, .height = Atmosphere::kSkyViewHeight,
            .depth = 1, .mipCount = 1, .layerCount = 1, .memoryLocation = MemoryLocation::Device});
        if (!texture) { return makeError(texture.error()); }
        sky = std::move(*texture);
        auto view = device.createTextureView(*sky, {.format = Format::RGBA32Sfloat,
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}});
        if (!view) { return makeError(view.error()); }
        skyView = std::move(*view);
        return {};
    }
};

struct DecalViewKey {
    ScenePathTraceCameraSnapshot camera;
    uint64_t sceneIdentity, decalRevision, resourceRevision;
    uint32_t width, height;
    bool jittered, fullScan;
    bool operator==(const DecalViewKey&) const = default;
};


bool deferredAtmosphereFastPathCoversScene(
    const GPUAtmosphereParameters& p,
    const scene::Bounds& bounds,
    bool hasCloudShadowView);

bool allMaterialsTerrainOnly(std::span<const SceneMaterialData> materials);
bool anyMaterialsHaveTerrainLayers(std::span<const SceneMaterialData> materials);

} // namespace scene_path_trace_detail

class ScenePathTracePass final : public ComputePass {
public:
    bool diagnosticUsesVisibilityStream() const
    {
        return boolProperty(properties(), "diagnosticUseVisibilityStream", false);
    }
    bool pathDiagnosticsEnabled() const
    {
        return properties().contains("diagnosticPixels");
    }
    SceneStreamingRequirements sceneResourcesRequired(const RenderGraphCompileContext&) const override
    {
        const bool ownsGeometry = !visibilityDeferred_ && !diagnosticUsesVisibilityStream();
        return {.features = SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures |
            (ownsGeometry ? SceneResourceFeatureBits::AccelerationStructure : SceneResourceFeatureBits::None),
            .geometry = ownsGeometry, .textureFeedback = true};
    }
    void describeSceneView(const RenderGraphExecutionContext& context, MeshletStreamFrameDesc& view) const override
    {
        const ViewCameraConstants camera = buildCameraConstants(
            context.width(), context.height(), context.properties(), sceneResources_.bounds());
        describeStreamRayView(camera, context.width(), context.height(), context.displayHeight(), context.properties(), view);
    }
    RenderGraphSceneDependency sceneDependency() const override
    {
        if (diagnosticUsesVisibilityStream()) {
            return {.source = RenderGraphSceneSource::Input, .inputs = {"rasterInfo", "accelerationStructure"},
                .materialParameters = MaterialParameterUpdate::Refresh};
        }
        const auto update = boolProperty(properties(), "rtTessellation", false) || usesTerrainVirtualTexture()
            ? MaterialParameterUpdate::Refresh : MaterialParameterUpdate::PerFrame;
        return visibilityDeferred_
            ? RenderGraphSceneDependency{.source = RenderGraphSceneSource::Input, .inputs = {"visibility", "depth", "rasterInfo"},
                .recompileOnTransform = false, .materialParameters = update}
            : RenderGraphSceneDependency{.source = RenderGraphSceneSource::World, .materialParameters = update};
    }
    explicit ScenePathTracePass(bool realtime = false, bool visibilityDeferred = false)
        : realtime_(realtime), visibilityDeferred_(visibilityDeferred) {}
    RenderGraphPassKind kind() const override
    {
        return rayPipelineEnabled(properties()) ? RenderGraphPassKind::RayTracing : RenderGraphPassKind::Compute;
    }
    bool supportsAsyncQueue() const override
    {
        return visibilityDeferred_ && boolProperty(properties(), "asyncOverlap", false);
    }
    QueueType queueType() const override
    {
        // The VSM face table and terrain atlas share graphics-queue backing across frames.
        return visibilityDeferred_ && (usesTerrainVirtualTexture() ||
            boolProperty(properties(), "directionalAtmosphereShadows", false) ||
            boolProperty(properties(), "asyncOverlap", false))
            ? QueueType::Graphics : ComputePass::queueType();
    }
    bool supportsFrameOverlap() const override
    {
        return cacheMode_ == kScenePathTraceCacheModeOff && !compiledRayMaterialQueue_;
    }
    bool supportsExternalFrameOverlap() const override
    {
        // The atlas residency and initial layout are published at queue acceptance.
        // The self-submit path accepts each execution before recording the next one.
        return supportsFrameOverlap() && !aerialCacheInitializedAllocation_ && !usesTerrainVirtualTexture();
    }
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            EnvironmentLightingSubsystem::kSubsystemId, GPUSceneSubsystem::kSubsystemId,
            GroomSubsystem::kSubsystemId, CharacterRigSubsystem::kSubsystemId,
        };
        static constexpr std::array terrainRequired{
            EnvironmentLightingSubsystem::kSubsystemId, GPUSceneSubsystem::kSubsystemId,
            GroomSubsystem::kSubsystemId, CharacterRigSubsystem::kSubsystemId,
            TerrainVirtualTextureSubsystem::kSubsystemId,
        };
        if (usesTerrainVirtualTexture()) { return terrainRequired; }
        return required;
    }
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override;
    bool shouldAllocateTemporalField(
        const RenderGraphProperties& properties,
        std::string_view fieldName) const override;
    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override;
    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override;
    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override;
    Result<> declareResourceRequests(
        const RenderGraphResourceRequestContext& context,
        RenderGraphResourceRequestBuilder& builder,
        std::string& log) override;
    std::string_view colorCheckpoint() const
    {
        if (visibilityDeferred_) { return "DeferredLighting"; }
        return realtime_ ? "RealtimeLighting" : "PathTraceOutput";
    }
    std::vector<std::string> debugCheckpoints() const override { return {std::string(colorCheckpoint()), "AfterPass"}; }
    Result<> execute(RenderGraphExecutionContext& context) override;
    Result<> executeProfiled(RenderGraphExecutionContext& context, CPUProfileRecorder* profiler);
private:
    bool usesTerrainVirtualTexture() const
    {
        return visibilityDeferred_ && boolProperty(properties(), "terrainVirtualTexture", false) &&
            !boolProperty(properties(), "stochasticTextureFiltering", false);
    }
    bool usesTerrainVirtualTextureCompression() const
    {
        return usesTerrainVirtualTexture() && boolProperty(properties(), "terrainVirtualTextureCompression", false);
    }
    Result<> compileTerrainVirtualTextureBake(std::string& log);
    Result<> compileTerrainVirtualTextureFeedback(std::string& log);
    Result<> materializeMaterialIncludes(const MaterialValueProgramSet& valuePrograms, std::string& log) const;
    Result<> recordTerrainVirtualTextureFeedback(CommandBuffer& commands, TerrainVirtualTextureCache& cache,
        TerrainVirtualTextureCache::FeedbackSlot& slot, const GPUCompletionPoint& completion, uint64_t frame);
    Result<std::shared_ptr<TerrainVirtualTextureCache>> acquireTerrainVirtualTexture(const scene::Scene& scene,
        const ScenePathTracePush& push);
    Result<> prepareDecals(const scene::Scene& scene, const ViewConstants& viewConstants, uint32_t width, uint32_t height,
        bool fullScan, CPUProfileRecorder* profiler);
    Result<const ClusterLightGridSnapshot*> buildRayQueryLightGrid(RenderGraphExecutionContext& context,
        const scene::Scene& scene, const scene::LightingSettings& lighting, const ViewConstants& viewConstants,
        uint32_t width, uint32_t height);
    bool supportsInlineComputeRoot(const RenderGraphProperties& properties) const
    {
        return (visibilityDeferred_ || !realtime_) && !rayPipelineEnabled(properties);
    }
    bool inlineComputeRootEnabled(const RenderGraphProperties& properties) const
    {
        // Keep authored graphs from the experiment readable. Supported compute
        // paths use the direct root by default, with an explicit legacy opt-out.
        return boolProperty(properties, "inlineComputeRoot",
            boolProperty(properties, "experimentalInlineComputeRoot", supportsInlineComputeRoot(properties)));
    }
    bool validateInlineComputeRoot(const RenderGraphProperties& properties, std::string& log) const;
    bool trustedSceneParametersEnabled(const RenderGraphProperties& properties) const
    {
        return boolProperty(properties, "trustedSceneParameters",
            !properties.contains("diagnosticPixels") &&
                supportsInlineComputeRoot(properties) && inlineComputeRootEnabled(properties));
    }
    bool validateTrustedSceneParameters(const RenderGraphProperties& properties, std::string& log) const;
    bool validateTextureFeedbackWaveHistogram(const RenderGraphProperties& properties, std::string& log) const;
    bool validatePrimaryGuideSplit(const RenderGraphProperties& properties, std::string& log) const;
    bool validateWavefrontPathTrace(const RenderGraphProperties& properties, std::string& log) const;
    bool validateRayMaterialQueue(const RenderGraphProperties& properties, std::string& log) const;
    struct RayMaterialBufferSet
    {
        std::shared_ptr<Buffer> hits;
        std::shared_ptr<Buffer> rawHits;
        std::shared_ptr<Buffer> rays;
        std::shared_ptr<Buffer> pathStates;
        std::shared_ptr<Buffer> interiorStacks;
        std::shared_ptr<Buffer> sampleAccum;
        std::shared_ptr<Buffer> bins;
        std::shared_ptr<Buffer> indices;
        std::shared_ptr<Buffer> cursors;
        std::shared_ptr<Buffer> status;
        std::shared_ptr<Buffer> params;
        std::shared_ptr<Buffer> materialPrograms;
        uint64_t programTableGeneration = 0;
        uint32_t materialCount = 0;
        uint32_t programCount = 0;
        uint32_t capacity = 0;

        bool freeForReuse() const
        {
            return hits && hits.use_count() == 1 &&
                rawHits && rawHits.use_count() == 1 &&
                rays && rays.use_count() == 1 &&
                pathStates && pathStates.use_count() == 1 &&
                interiorStacks && interiorStacks.use_count() == 1 &&
                sampleAccum && sampleAccum.use_count() == 1 &&
                bins && bins.use_count() == 1 &&
                indices && indices.use_count() == 1 &&
                cursors && cursors.use_count() == 1 &&
                status && status.use_count() == 1 &&
                params && params.use_count() == 1 &&
                materialPrograms && materialPrograms.use_count() == 1;
        }
    };
    struct PendingRayMaterialStatus
    {
        Buffer* statusBuffer = nullptr;
        GPUCompletionPoint completion;
    };
    struct WavefrontBufferSet
    {
        std::array<std::shared_ptr<Buffer>, 2> rayQueues;
        std::shared_ptr<Buffer> opaqueHits;
        std::shared_ptr<Buffer> complexHits;
        std::shared_ptr<Buffer> pathStates;
        std::shared_ptr<Buffer> interiorStacks;
        uint32_t stackCapacity = 0;

        bool freeForReuse() const
        {
            return rayQueues[0] && rayQueues[0].use_count() == 1 &&
                rayQueues[1] && rayQueues[1].use_count() == 1 &&
                opaqueHits && opaqueHits.use_count() == 1 &&
                complexHits && complexHits.use_count() == 1 &&
                pathStates && pathStates.use_count() == 1 &&
                interiorStacks && interiorStacks.use_count() == 1;
        }
    };
    void registerMaterialExecutable(ComputeKernel* kernel, std::shared_ptr<const MaterialExecutableArtifact> artifact);
    const ComputeResourceEncoder& encoderFor(const ComputeKernel& kernel) const;
    std::vector<std::shared_ptr<Buffer>> deferredFrameInfoPool_;
    std::vector<std::shared_ptr<Buffer>> primaryHitPool_;
    std::unique_ptr<Buffer> primaryHitHeaderInit_;
    std::vector<WavefrontBufferSet> wavefrontBufferPool_;
    std::unique_ptr<Buffer> wavefrontHeaderInit_;
    uint32_t wavefrontHeaderInitStackCapacity_ = 0;
    RayMaterialQueue rayMaterialQueue_;
    std::vector<RayMaterialBufferSet> rayMaterialBufferPool_;
    PendingRayMaterialStatus pendingRayMaterialStatus_;
    ComputeKernel shadowedAerialKernel_, shadowedSkyKernel_, skyDispatchKernel_, aerialCacheKernel_;
    std::vector<std::shared_ptr<scene_path_trace_detail::CameraAtmosphereView>> cameraAtmosphereViews_;
    std::shared_ptr<uint64_t> aerialCacheInitializedAllocation_;
    std::unique_ptr<Texture> cameraAerialVolume_;
    std::unique_ptr<TextureView> cameraAerialVolumeView_;
    std::shared_ptr<bool> cameraAerialVolumeInitialized_;
    bool reusesCameraAerial() const
    {
        return visibilityDeferred_ && boolProperty(properties(), "independentViewClouds", false) &&
            boolProperty(properties(), "reuseCameraAerial", true);
    }
    bool usesCameraAtmosphere() const
    {
        return visibilityDeferred_ && (boolProperty(properties(), "directionalAtmosphereShadows", false) ||
            boolProperty(properties(), "independentViewClouds", false));
    }
    Result<scene_path_trace_detail::CameraAtmosphereView*> acquireCameraAtmosphereView(CommandBuffer& commands, bool privateAerial);
    Result<> dispatchSkyViewGate(CommandBuffer& commands, Buffer* materialBins, Buffer* indirect);
    Result<> dispatchAerialCache(CommandBuffer& commands, Buffer* cache, Buffer* faces, uint32_t mask,
        uint64_t environmentAllocation, uint64_t outputAllocation, bool hasHistory);
    Result<> dispatchCameraAtmosphere(CommandBuffer& commands, const EnvironmentLightingSnapshot& environment,
        TextureView* sky, Buffer* aerial, Buffer* faces, uint32_t mask, bool separateViewClouds,
        const BufferSlice& indirect = {}, TextureView* aerialVolume = nullptr);
    struct StageResources {
        std::vector<RenderGraphStageUse> uses;
        std::vector<RenderGraphTextureImport> textures;
        std::vector<RenderGraphBufferImport> buffers;
    };
    StageResources stageResources(RenderGraphExecutionContext& context, const ScenePathTracePush& push) const;
    static Result<> importBuffer(StageResources& resources, std::string_view name, Buffer* buffer);
    Result<Buffer*> acquirePrimaryHitsBuffer(CommandBuffer& commands, uint32_t width, uint32_t height);
    Result<> appendSplitPrimaryStages(
        RenderGraphExecutionContext& context,
        const ScenePathTracePush& push,
        std::span<const ComputeDispatchBinding> primaryBindings,
        std::span<const ComputeDispatchBinding> continuationBindings,
        ComputeKernel& continuationProgram,
        Buffer* primaryHits,
        StageResources& resources,
        std::vector<RenderGraphStage>& stages,
        std::vector<RenderGraphStageUse>& primaryUses,
        std::vector<RenderGraphStageUse>& continuationUses,
        CPUProfileRecorder* profiler);
    Result<WavefrontBufferSet*> acquireWavefrontBuffers(CommandBuffer& commands, uint32_t width, uint32_t height);
    static void appendWavefrontBindings(std::vector<ComputeDispatchBinding>& dst,
        const WavefrontBufferSet& wf, uint32_t inQueueIndex, uint32_t outQueueIndex);
    Result<> appendWavefrontStages(
        RenderGraphExecutionContext& context,
        const ScenePathTracePush& push,
        const std::vector<ComputeDispatchBinding>& primaryBaseBindings,
        const std::vector<ComputeDispatchBinding>& shadeBaseBindings,
        ComputeKernel& opaqueProgram,
        ComputeKernel& complexProgram,
        const WavefrontBufferSet& wf,
        StageResources& resources,
        std::vector<RenderGraphStage>& stages,
        std::vector<std::vector<RenderGraphStageUse>>& stageUsesStorage,
        std::array<std::vector<ComputeDispatchBinding>, 2>& wfPrimaryBindings,
        std::array<std::vector<ComputeDispatchBinding>, 2>& wfShadeBindings,
        CPUProfileRecorder* profiler);
    Result<RayMaterialBufferSet*> acquireRayMaterialBuffers(CommandBuffer& commands, uint32_t width, uint32_t height,
        uint32_t capacity, const MaterialBindingGeneration& binding);
    static void appendRayMaterialBindings(std::vector<ComputeDispatchBinding>& dst,
        const RayMaterialBufferSet& rm, Buffer* frameStatusBuffer);
    Result<> appendRayMaterialStages(
        RenderGraphExecutionContext& context,
        const ScenePathTracePush& push,
        const std::vector<ComputeDispatchBinding>& baseBindings,
        const RayMaterialBufferSet& rm,
        Buffer* frameStatusBuffer,
        uint32_t hitCount,
        uint64_t generation,
        StageResources& resources,
        std::vector<RenderGraphStage>& stages,
        std::vector<std::vector<RenderGraphStageUse>>& stageUsesStorage,
        std::vector<ComputeDispatchBinding>& rmBindings,
        CPUProfileRecorder* profiler);
    static bool validTexture(TextureHandle texture)
    {
        return texture.valid() && texture.texture() != nullptr && texture.view() != nullptr;
    }
    bool exportDenoiserGuides(const RenderGraphProperties& properties) const
    {
        return !realtime_ && boolProperty(properties, "exportDenoiserGuides", false);
    }
    Result<> prepareHistoryTextures(
        RenderGraphExecutionContext& context,
        TextureView& fallbackView,
        ScenePathTracePush& push,
        TextureView*& outCurrentView,
        TextureView*& outPreviousView);
    static uint32_t cacheModeFromProperties(const RenderGraphProperties& properties)
    {
        const std::string mode = stringProperty(properties, "cacheMode", "sharc");
        if (mode == "sharc" || mode == "SHaRC") {
            return kScenePathTraceCacheModeSharc;
        }
        return kScenePathTraceCacheModeOff;
    }
    bool rayPipelineEnabled(const RenderGraphProperties& properties) const
    {
        return !realtime_ && !visibilityDeferred_ && stringProperty(properties, "traversalBackend", "rayQuery") == "rayPipeline";
    }
    bool validateTraversalBackend(const RenderGraphProperties& properties, std::string& log) const;
    void clearPrograms();
    Result<> ensureCacheParamsBuffer(Device& device);
    Result<> writeCacheParamsBuffer(CommandBuffer& commandBuffer, const ScenePathTraceCacheParams& params);
    Result<> ensureSharcBuffers(Device& device, uint32_t entryCount);
    Result<> executeSharcFrame(
        RenderGraphExecutionContext& context,
        ScenePathTracePush& push,
        const ViewConstants& viewConstants,
        const std::vector<ComputeDispatchBinding>& baseBindings,
        ComputeKernel& queryProgram,
        ComputeKernel& updateProgram);
    Result<> dispatchSharcMaintenance(
        CommandBuffer& commandBuffer,
        ComputeKernel& program,
        const SceneSharcMaintenancePush& maintenancePush,
        uint32_t groupCount, Buffer* geometryChanges);
    void appendSharcDispatchBindings(std::vector<ComputeDispatchBinding>& bindings) const;
    static const RenderGraphProperties* numericProperty(const RenderGraphProperties& properties, const char* key);
    static uint32_t uintProperty(
        const RenderGraphProperties& properties,
        const char* key,
        uint32_t fallback,
        uint32_t minimum,
        uint32_t maximum);
    static bool boolProperty(const RenderGraphProperties& properties, const char* key, bool fallback);
    static float floatProperty(const RenderGraphProperties& properties, const char* key, float fallback);
    static std::string stringProperty(
        const RenderGraphProperties& properties,
        const char* key,
        std::string_view fallback);
    bool useOpenPBRBsdf(const RenderGraphProperties& properties) const
    {
        const std::string bsdf = stringProperty(properties, "bsdf", "standard");
        return realtime_ || bsdf == "openpbr" || bsdf == "OpenPBR";
    }
    bool useVkGltfBsdf(const RenderGraphProperties& properties) const
    {
        return stringProperty(properties, "bsdf", "standard") == "vkGltf";
    }
    bool useSimpleBSDF(const RenderGraphProperties& properties) const
    {
        return stringProperty(properties, "bsdf", "standard") == "simple";
    }
    bool useGltfExperimentBsdf(const RenderGraphProperties& properties) const
    {
        return useVkGltfBsdf(properties) || useSimpleBSDF(properties);
    }
    bool hasValuePrograms() const
    {
        const auto binding = sceneResources_.materialBinding();
        return binding && binding->values() && binding->values()->programCount() != 0;
    }
    bool materialBinningEnabled(const RenderGraphProperties& settings) const
    {
        // Custom per-hit values cannot use legacy factor-only bins. Sparse bins
        // dispatch the actual compiled program (including Slab specialization).
        return boolProperty(settings, "materialBinning", true) &&
            (!hasValuePrograms() || boolProperty(settings, "programBinning", true));
    }
    void updateMaterialProgramBins();
    bool validateMaterialTarget(std::string& log) const;
    static uint32_t debugViewFromProperties(const RenderGraphProperties& properties);
    static float finiteOr(float value, float fallback)
    {
        return std::isfinite(value) ? value : fallback;
    }
    static const RenderGraphProperties* cameraPropertiesFrom(const RenderGraphProperties& properties);
    static float cameraFloat(const RenderGraphProperties* camera, const char* key, float fallback);
    static float3 cameraVec3(
        const RenderGraphProperties* camera,
        const char* key,
        const float3& fallback);
    static bool cameraIsOrthographic(const RenderGraphProperties* camera);
    static void writeParamVec3(const float3& value, float out[4], float w)
    {
        out[0] = value.x;
        out[1] = value.y;
        out[2] = value.z;
        out[3] = w;
    }
    static void copyFloat4(const float source[4], float target[4])
    {
        std::copy(source, source + 4, target);
    }
    static scene_path_trace_detail::ScenePathTraceCameraSnapshot cameraSnapshotFromView(const ViewCameraConstants& camera);
    static void applyCameraSnapshot(
        const scene_path_trace_detail::ScenePathTraceCameraSnapshot& snapshot,
        ViewCameraConstants& camera);
    static ViewCameraConstants buildCameraConstants(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties,
        const scene::Bounds& drawBounds);
    static void buildPush(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties,
        const EnvironmentSettings& environment,
        bool environmentMapAvailable,
        ScenePathTracePush& outPush);
    ComputeKernel errorProgram_;
    ComputeResourceEncoder errorEncoder_;
    ComputeKernel terrainVTBakeKernel_;
    ComputeResourceEncoder terrainVTBakeEncoder_;
    ComputeKernel terrainVTFeedbackKernel_;
    ComputeResourceEncoder terrainVTFeedbackEncoder_;
    std::shared_ptr<TerrainVirtualTextureCache> terrainVT_;
    float terrainVTBitangentFlip_ = 0.0f;
    struct RegisteredMaterialExecutable
    {
        ComputeKernel* kernel = nullptr;
        MaterialProgramKey key{};
        std::shared_ptr<const MaterialExecutableArtifact> artifact;
    };
    std::vector<RegisteredMaterialExecutable> materialExecutables_;
    bool realtime_ = false;
    bool visibilityDeferred_ = false;
    MaterialBinning materialBinning_;
    struct ActiveMaterialProgramBin
    {
        MaterialProgramKey key;
        ComputeKernel* program;
        std::optional<MaterialClosureFamily> family;
    };
    MaterialClosureClassification materialClosureClassification_;
    std::vector<ActiveMaterialProgramBin> materialProgramBins_;
    std::vector<uint32_t> materialInstanceProgramBins_;
    uint64_t materialProgramBinGeneration_ = 0;
    std::unique_ptr<Buffer> unshadowedParameters_;
    Result<> ensureDeferredDebugProgram(std::string& log);
    Result<> ensureDeferredOitProgram(std::string& log);
    Result<> ensureDeferredToonOverlayProgram(std::string& log);
    std::array<ComputeKernel, kMaterialClassCount - 1> classifiedPrograms_;
    std::array<ComputeKernel, kMaterialClassCount - 2> fastPathClassifiedPrograms_;
    std::array<ComputeKernel, kMaterialClassCount - 2> fastPathTriPrograms_;
    std::array<ComputeKernel, kMaterialClassCount - 2> fastPathVoxelPrograms_;
    ComputeKernel terrainFastPathProgram_;
    ComputeKernel skyFlatProgram_;
    ComputeKernel aerialCompositeProgram_;
    ComputeKernel aerialCompositeFastProgram_;
    ComputeKernel deferredDebugProgram_;
    ComputeKernel oitShadeProgram_;
    ComputeKernel toonOverlayShadeProgram_;
    SceneShaderOptions compiledShaderOptions_;
    std::vector<ComputeResourceBindingDesc> compiledBaseBindings_;
    uint32_t lastDeferredFastPathMode_ = 0u;
    bool loggedDeferredFastPathDiagnostic_ = false;
    struct CachedClosureProgram {
        ComputeKernel kernel;
        std::shared_ptr<const MaterialExecutableArtifact> artifact;
    };
    std::vector<ComputeKernel> closurePrograms_;
    std::unordered_map<uint64_t, CachedClosureProgram> closureProgramCache_;
    uint64_t compiledClosureValueKey_ = 0;
    bool compiledMaterialBinning_ = true;
    bool compiledProgramBinning_ = true;
    bool compiledCharacterWrinkles_ = false;
    bool lastDeferredDgcActive_ = false;
    bool compiledSingleSampleGuides_ = false;
    bool compiledInlineComputeRoot_ = false;
    bool compiledTrustedSceneParameters_ = false;
    bool compiledTextureFeedbackWaveRequested_ = false;
    bool compiledTextureFeedbackWaveHistogramRequested_ = false;
    bool compiledSplitPrimaryGuides_ = false;
    bool compiledWavefrontPathTrace_ = false;
    bool compiledRayMaterialQueue_ = false;
    bool compiledRayPipeline_ = false;
    bool compiledVkGltf_ = false;
    bool compiledSimpleBSDF_ = false;
    bool compiledInvocationReorder_ = false;
    bool compiledInvocationReorderShadow_ = true;
    bool compiledHalfPrecision_ = true;
    bool compiledStochasticFiltering_ = false;
    bool compiledTerrainVirtualTexture_ = false;
    bool compiledTerrainVirtualTextureCompression_ = false;
    bool compiledFastPathNoTerrainLayers_ = false;
    bool compiledExportUpscalerGuides_ = false;
    bool compiledExportLumenReceivers_ = false;
    bool compiledExportLumenPosition_ = true;
    bool compiledExportLumenDiffuse_ = true;
    bool compiledExportSubsurfaceBuffers_ = false;
    bool compiledShadeOitAlphaBlend_ = false;
    bool compiledExportToonSurfaceMask_ = false;
    bool compiledShadeToonOverlay_ = false;
    bool compiledRetainEnvironmentDiffuse_ = false;
    bool compiledExportLumenPreviousPosition_ = false;
    bool compiledExportLumenSpecular_ = false;
    bool compiledExportLumenDiffuseAlbedo_ = false;
    bool compiledPhysicalAtmosphere_ = true;
    bool compiledSceneHasFiber_ = true;
    bool compiledSceneStrictlyOpaque_ = false;
    bool dynamicMaterialParameters_ = false;
    bool compiledSceneHasAlphaCoverage_ = true;
    bool compiledGroomRayTracing_ = false;
    uint64_t lastGroomRevision_ = 0u;
    Result<Buffer*> resolveViewBuffer(RenderGraphExecutionContext& context, const ViewConstants& view,
        uint32_t width, uint32_t height);
    SceneLightResources lights_;
    std::shared_ptr<PreparedSceneResources> preparedScene_;
    ScenePathTraceResources sceneResources_;
    std::optional<scene_path_trace_detail::DecalViewKey> decalViewKey_;
    std::array<std::unique_ptr<Buffer>, scene_path_trace_detail::kDecalBuffers.size()> decalBuffers_;
    SamplerDesc decalSampler_{
        .minFilter = SamplerFilter::Linear, .magFilter = SamplerFilter::Linear, .mipFilter = SamplerFilter::Linear,
        .addressU = SamplerAddressMode::ClampToEdge, .addressV = SamplerAddressMode::ClampToEdge,
        .addressW = SamplerAddressMode::ClampToEdge,
    };
    std::shared_ptr<const ComputeSampledImageSnapshot> previousTextureSnapshot_;
    uint64_t geometryShadingRevision_ = 0;
    SamplerDesc materialSampler_{
        .minFilter = SamplerFilter::Linear,
        .magFilter = SamplerFilter::Linear,
        .mipFilter = SamplerFilter::Linear,
        .addressU = SamplerAddressMode::Repeat,
        .addressV = SamplerAddressMode::Repeat,
        .addressW = SamplerAddressMode::Repeat,
    };
    Device* device_ = nullptr;
    Queue* graphicsQueue_ = nullptr;
    SamplerDesc openPBRLutSampler_{
        .minFilter = SamplerFilter::Linear,
        .magFilter = SamplerFilter::Linear,
        .mipFilter = SamplerFilter::Nearest,
        .addressU = SamplerAddressMode::ClampToEdge,
        .addressV = SamplerAddressMode::ClampToEdge,
        .addressW = SamplerAddressMode::ClampToEdge,
    };
    SamplerDesc aerialSampler_{
        .minFilter = SamplerFilter::Linear,
        .magFilter = SamplerFilter::Linear,
        .mipFilter = SamplerFilter::Nearest,
        .addressU = SamplerAddressMode::Repeat,
        .addressV = SamplerAddressMode::ClampToEdge,
        .addressW = SamplerAddressMode::ClampToEdge,
    };
    scene_path_trace_detail::LutResources<scene_path_trace_detail::kOpenPBRLut2DCount, scene_path_trace_detail::kOpenPBRLut3DCount> openPBRLuts_;
    scene_path_trace_detail::LutResources<2, 0> rectLTCs_;
    GPUScene rayLightScene_;
    GPUSceneViewId rayLightView_;
    ClusterLightGrid rayLightGrid_;
    std::array<ComputeKernel, static_cast<size_t>(scene_path_trace_detail::PathTracePermutation::Count)> programs_;
    ComputeKernel primaryGuidesProgram_;
    ComputeKernel wavefrontPrimaryProgram_;
    ComputeKernel wavefrontIntersectProgram_;
    std::array<ComputeKernel, 2> wavefrontShadeOpaquePrograms_;
    std::array<ComputeKernel, 2> wavefrontShadeComplexPrograms_;
    std::array<ComputeKernel, 4> rayMaterialPrograms_;
    RayTracingKernel rayProgram_;
    ComputeResourceEncoder rayEncoder_;
    ComputeKernel sharcClearProgram_;
    ComputeKernel sharcResolveProgram_;
    std::string compiledShaderKey_;
    uint32_t cacheMode_ = kScenePathTraceCacheModeOff;
    struct CacheParamsAllocation {
        std::shared_ptr<Buffer> buffer;
        GPUCompletionPoint completion;
    };
    std::vector<CacheParamsAllocation> cacheParamsAllocations_;
    std::shared_ptr<Buffer> cacheParamsBuffer_;
    std::vector<CacheParamsAllocation> localViewAllocations_;
    std::shared_ptr<Buffer> localViewBuffer_;
    std::unique_ptr<Buffer> sharcHashEntriesBuffer_;
    std::unique_ptr<Buffer> sharcAccumulationBuffer_;
    std::unique_ptr<Buffer> sharcResolvedBuffer_;
    uint32_t sharcEntryCount_ = 0;
    uint64_t sharcResourcesRevision_ = 0;
    float sharcSceneScale_ = 0.0f;
    float sharcMinRoughness_ = 0.0f;
    uint32_t sharcLobeMask_ = 0;
    float sharcBitangentFlip_ = 0.0f;
    uint32_t sharcUpdateDepth_ = 0;
    uint32_t sharcDebugFlags_ = 0;
    bool sharcClearPending_ = false;
    std::shared_ptr<bool> sharcDiscarded_ = std::make_shared<bool>(false);
    uint64_t sceneResourceRevision_ = 0;
    uint64_t environmentResourceRevision_ = 0;
    GPUCelestialLightRecords celestialRecords_{};
    bool celestialRecordsInitialized_ = false;
    uint64_t environmentSettingsRevision_ = 0;
    uint32_t accumulationFrame_ = 0;
    scene_path_trace_detail::ScenePathTraceCameraSnapshot previousCamera_;
    uint32_t previousCameraWidth_ = 0;
    uint32_t previousCameraHeight_ = 0;
    bool hasPreviousCamera_ = false;
    bool resetAccumulation_ = false;
};

} // namespace metallic::render::builtin_pass
