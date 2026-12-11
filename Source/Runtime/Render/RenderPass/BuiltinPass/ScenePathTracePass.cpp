#include "Runtime/Render/Core/MaterialCoverageShader.h"
#include "Runtime/Scene/SceneLighting.h"
#include "StreamRayTracingBindings.h"
#include "TerrainVirtualTextureCache.h"
#include "Runtime/Render/GAPI/TextureFormat.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneLightFrustum.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Core/PathTraceShaderPolicy.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/RayTracingKernel.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/PathTraceStageParameters.h"
#include "Runtime/Render/GAPI/CommandSubmission.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"

#include <spdlog/spdlog.h>
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/SceneLightResources.h"
#include "Runtime/Render/MaterialBinning.h"
#include "Runtime/Material/MaterialClosureClassification.h"
#include "Runtime/Render/Material/MaterialExecutable.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/ScreenSpaceShadows.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLights.h"
#include "Runtime/Render/Shadow/VirtualShadowMapWorld.h"
#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/ClusterLightGrid.h"
#include "Runtime/Render/RealtimeDecals.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/Subsystem/TerrainVirtualTextureSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"

#include "Runtime/Render/Material/OpenPBRLutData.h"
#include "Runtime/Render/Material/RectLightLTCData.h"

#include <atomic>
#include <chrono>
#include <limits>
#include <ranges>
#include <thread>

#ifndef METALLIC_HAS_RTXCR
#define METALLIC_HAS_RTXCR 0
#endif

#ifndef METALLIC_RTXCR_SHADER_INCLUDE_DIR
#define METALLIC_RTXCR_SHADER_INCLUDE_DIR ""
#endif

namespace metallic::render::builtin_pass {
namespace {

using namespace openpbr;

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
};
constexpr LumenReceiverOutput kLumenReceiverOutputs[] = {
    {"lumenPosition", "World position and positive linear view depth", Format::RGBA32Sfloat,
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, positionCurrent)},
    {"lumenNormal", "World shading normal", Format::RGBA16Sfloat,
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, normalCurrent)},
    {"lumenDiffuse", "Diffuse response including material occlusion and view transmittance", Format::RGBA16Sfloat,
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, baseColorMetalness)},
    {"lumenDiffuseAlbedo", "Unoccluded diffuse response and receiver validity", Format::RGBA16Sfloat,
        METALLIC_RESOURCE_MEMBER(SceneResourceParameters, noisyDiffuse), "exportLumenDiffuseAlbedo"},
    {"lumenPreviousPosition", "Previous world position of the current receiver and validity",
        Format::RGBA32Sfloat, METALLIC_RESOURCE_MEMBER(SceneResourceParameters, positionPrevious), "exportLumenPreviousPosition"},
    {"lumenSpecular", "Integrated single-lobe specular response and perceptual roughness",
        Format::RGBA16Sfloat, METALLIC_RESOURCE_MEMBER(SceneResourceParameters, noisySpecular), "exportLumenSpecular"},
};

auto lumenReceiverOutputs(const RenderGraphProperties& properties)
{
    return std::span{kLumenReceiverOutputs} | std::views::filter([&properties](const LumenReceiverOutput& output) {
        return output.optIn == nullptr || boolProperty(&properties, output.optIn, false);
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
    Result<> prepare(Device& device, std::span<const LutPayload, Num2D + Num3D> payloads, std::string& log)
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
    bool hasCloudShadowView)
{
    if (!bounds.valid || p.settings[1] <= 0.5f) { return false; }
    const float maxAerialKm = p.settings[0];
    const float topRadiusKm = p.observerWorldTop[3];
    if (maxAerialKm <= 0.1f || topRadiusKm <= 0.1f) { return false; }

    // Verify all 8 scene AABB corners are strictly within aerial volume range and below atmosphere top.
    for (uint32_t corner = 0; corner < 8u; ++corner) {
        const float wx = (corner & 1u) ? bounds.max.x : bounds.min.x;
        const float wy = (corner & 2u) ? bounds.max.y : bounds.min.y;
        const float wz = (corner & 4u) ? bounds.max.z : bounds.min.z;
        const float dxKm = (wx - p.observerWorldTop[0]) * 0.001f;
        const float dyKm = (wy - p.observerWorldTop[1]) * 0.001f;
        const float dzKm = (wz - p.observerWorldTop[2]) * 0.001f;
        const float distKm = std::sqrt(dxKm * dxKm + dyKm * dyKm + dzKm * dzKm);
        if (distKm >= maxAerialKm - 0.1f) { return false; }
        const float pxKm = p.observerPlanetBottom[0] + dxKm;
        const float pyKm = p.observerPlanetBottom[1] + dyKm;
        const float pzKm = p.observerPlanetBottom[2] + dzKm;
        const float radiusKm = std::sqrt(pxKm * pxKm + pyKm * pyKm + pzKm * pzKm);
        if (radiusKm >= topRadiusKm - 0.1f) { return false; }
    }

    // When clouds are active, verify the cloud shadow map covers every scene AABB corner for each active light.
    const bool cloudsActive = p.cloudOptics[3] > 0.5f && p.cloudLayer[2] > 0.0f &&
        p.cloudLayer[3] > 0.0f && p.cloudOptics[0] > 0.0f;
    if (!cloudsActive) { return true; }
    if (!hasCloudShadowView) { return false; }
    const uint32_t shadowMask = static_cast<uint32_t>(p.cloudShadowBudget[2]);
    const float halfWidthKm = p.cloudShadowCentre[3];
    if (halfWidthKm <= 0.0f) { return false; }
    for (uint32_t slot = 0; slot < 2u; ++slot) {
        const auto& source = slot == 0u ? p.sunIrradianceEnabled : p.moonIrradianceEnabled;
        if (source[3] <= 0.0f || (source[0] <= 0.0f && source[1] <= 0.0f && source[2] <= 0.0f)) { continue; }
        if ((shadowMask & (1u << slot)) == 0u) { return false; }
        const auto& dir = slot == 0u ? p.sunDirectionRadius : p.moonDirectionRadius;
        const auto& anchor = slot == 0u ? p.cloudShadowCentre : p.cloudShadowMoonAnchor;
        const float3 forward{-dir[0], -dir[1], -dir[2]};
        const float3 upRef = std::abs(forward.y) > 0.99f ? float3{1.0f, 0.0f, 0.0f} : float3{0.0f, 1.0f, 0.0f};
        const float3 right = normalize(cross(forward, upRef));
        const float3 up = cross(right, forward);
        const float nearExt = p.cloudShadowNearExtensionKm[slot];
        const float farKm = 2.0f * halfWidthKm + nearExt;
        for (uint32_t corner = 0; corner < 8u; ++corner) {
            const float wx = (corner & 1u) ? bounds.max.x : bounds.min.x;
            const float wy = (corner & 2u) ? bounds.max.y : bounds.min.y;
            const float wz = (corner & 4u) ? bounds.max.z : bounds.min.z;
            const float3 posKm{
                p.observerPlanetBottom[0] + (wx - p.observerWorldTop[0]) * 0.001f,
                p.observerPlanetBottom[1] + (wy - p.observerWorldTop[1]) * 0.001f,
                p.observerPlanetBottom[2] + (wz - p.observerWorldTop[2]) * 0.001f,
            };
            const float3 delta{posKm.x - anchor[0], posKm.y - anchor[1], posKm.z - anchor[2]};
            const float u = 0.5f + dot(delta, right) * (0.5f / halfWidthKm);
            const float v = 0.5f - dot(delta, up) * (0.5f / halfWidthKm);
            const float z = dot(delta, forward) + halfWidthKm + nearExt;
            if (u <= 0.005f || u >= 0.995f || v <= 0.005f || v >= 0.995f || z <= 0.0f || z >= farKm) {
                return false;
            }
        }
    }
    return true;
}

bool allMaterialsTerrainOnly(std::span<const SceneMaterialData> materials)
{
    if (materials.empty()) { return false; }
    return std::ranges::all_of(materials, [](const SceneMaterialData& material) {
        return material.terrainLayerBinding[0] != 0u &&
            material.baseColorTexture.textureIndex == UINT32_MAX &&
            material.metallicRoughnessTexture.textureIndex == UINT32_MAX &&
            material.normalTexture.textureIndex == UINT32_MAX &&
            material.occlusionTexture.textureIndex == UINT32_MAX &&
            material.emissiveTexture.textureIndex == UINT32_MAX &&
            material.specularTexture.textureIndex == UINT32_MAX &&
            material.specularColorTexture.textureIndex == UINT32_MAX;
    });
}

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
            return {RenderGraphSceneSource::Input, {"rasterInfo", "accelerationStructure"}};
        }
        return visibilityDeferred_
            ? RenderGraphSceneDependency{.source = RenderGraphSceneSource::Input, .inputs = {"visibility", "depth", "rasterInfo"},
                .recompileOnTransform = false}
            : RenderGraphSceneDependency{RenderGraphSceneSource::World};
    }

    explicit ScenePathTracePass(bool realtime = false, bool visibilityDeferred = false)
        : realtime_(realtime), visibilityDeferred_(visibilityDeferred) {}

    RenderGraphPassKind kind() const override
    {
        return rayPipelineEnabled(properties()) ? RenderGraphPassKind::RayTracing : RenderGraphPassKind::Compute;
    }

    QueueType queueType() const override
    {
        // The VSM face table and terrain atlas share graphics-queue backing across frames.
        return visibilityDeferred_ && (usesTerrainVirtualTexture() ||
            boolProperty(properties(), "directionalAtmosphereShadows", false))
            ? QueueType::Graphics : ComputePass::queueType();
    }

    bool supportsFrameOverlap() const override
    {
        return cacheMode_ == kScenePathTraceCacheModeOff;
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
            GroomSubsystem::kSubsystemId,
        };
        static constexpr std::array terrainRequired{
            EnvironmentLightingSubsystem::kSubsystemId, GPUSceneSubsystem::kSubsystemId,
            GroomSubsystem::kSubsystemId, TerrainVirtualTextureSubsystem::kSubsystemId,
        };
        if (usesTerrainVirtualTexture()) { return terrainRequired; }
        return required;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        const bool exportGuides = exportDenoiserGuides(properties());
        RenderPassReflection reflection;
        if (diagnosticUsesVisibilityStream()) {
            reflection.addAccelerationStructureInput("accelerationStructure", "Visibility producer's current CLAS TLAS")
                .accelerationStructureRead();
            auto& info = reflection.addBufferInput("rasterInfo", "Visibility producer's camera and scene identity")
                .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
            info.memoryLocation = MemoryLocation::HostUpload;
        } else if (!visibilityDeferred_) {
            reflection.addAccelerationStructureInput("accelerationStructure", "Optional external scene TLAS (e.g. SceneAccelerationStructurePass with Groom Curve BLAS)")
                .accelerationStructureRead().setOptional();
        }
        if (!visibilityDeferred_) {
            reflection.addBufferInput("simulatedSegments", "Optional GPU-simulated StrandSegmentHot/Cold buffer for Groom ray tracing")
                .buffer(0, 0).shaderRead().setOptional();
        }
        if (visibilityDeferred_) {
            reflection.addTextureInput("visibility", "Streamed GPUScene visibility IDs").sampledRead().format = Format::R32Uint;
            if (boolProperty(properties(), "independentViewClouds", false)) {
                constexpr uint32_t size = AtmosphereResourcesGPU::kAerialSize;
                reflection.addBufferOutput("cameraAerial", "Camera gas radiance and transmittance for view cloud compositing")
                    .buffer(uint64_t(size) * size * size * 2 * 16, 16).storageReadWrite();
                if (reusesCameraAerial()) {
                    reflection.addBufferOutput("cameraAerialCache", "Aerial LUT indirect dispatch and last sampled shadow versions")
                        .buffer(kAerialPerspectiveCacheStateBytes, sizeof(uint32_t)).storageReadWrite()
                        .stageAccess(RenderGraphResourceAccess::BufferIndirectRead);
                }
            }
            reflection.addTextureInput("depth", "Depth from the same visibility raster").sampledRead().format = Format::D32Sfloat;
            auto& domain = reflection.addTextureInput("domain", "Optional displaced barycentrics and geometric normal").sampledRead().setOptional();
            domain.format = Format::Unknown; // R32G32B32A32 when active, inexpensive dummy when disabled.
            reflection.addBufferInput("rasterInfo", "CPU-authored raster camera and scene identity")
                .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
            reflection.addTextureInput("shadow", "Optional SIGMA-encoded light visibility")
                .sampledRead().setOptional().format = Format::R8Unorm;
            reflection.addBufferInput("shadowParameters", "Matching shadow light and visibility metadata")
                .buffer(sizeof(ScreenSpaceShadowParameters), sizeof(ScreenSpaceShadowParameters)).shaderRead().setOptional();
            reflection.addTextureInput("moonShadow", "Optional Moon visibility")
                .sampledRead().setOptional().format = Format::R8Unorm;
            reflection.addBufferInput("moonShadowParameters", "Matching Moon identity and visibility metadata")
                .buffer(sizeof(ScreenSpaceShadowParameters), sizeof(ScreenSpaceShadowParameters)).shaderRead().setOptional();
            auto& virtualShadows = reflection.addTextureInput("virtualShadows", "Optional per-light linear VSM visibility array")
                .sampledRead().setOptional();
            virtualShadows.format = Format::R8Unorm;
            virtualShadows.layerCount = 0;
            reflection.addBufferInput("virtualShadowLights", "Matching VSM source identities, layers and admission")
                .buffer(0, 0).shaderRead().setOptional();
            if (boolProperty(properties(), "directionalAtmosphereShadows", false)) {
                reflection.addBufferInput("worldShadowFaces", "VSM pages for directional atmosphere shadows")
                    .buffer(0, sizeof(VirtualShadowMapWorldFace)).bufferLayout("VirtualShadowMapWorldFace")
                    .storageRead().sharedProducerInput = "rasterInfo";
            }
        }
        auto& color = reflection.addTextureOutput("color", visibilityDeferred_ ? "OpenPBR deferred physical HDR" :
            (realtime_ ? "Real-time physical lighting and SH GI" : "Path-traced glTF scene"))
            .storageReadWrite();
        color.colorEncoding = DisplayColorEncoding::SceneLinear;
        // Preserve absolute solar disk radiance before exposure (~1e9 cd/m2),
        // including when exporting denoiser or upscaler guides.
        color.format = Format::RGBA32Sfloat;
        if (pathDiagnosticsEnabled()) {
            auto& diagnostic = reflection.addTextureOutput("pathDiagnostics", "Selected path samples; uint fields bitcast into RGBA32float")
                .texture2D().storageWrite();
            diagnostic.format = Format::RGBA32Sfloat;
        }
        if (visibilityDeferred_ && boolProperty(properties(), "exportUpscalerGuides", false)) {
            reflection.addTextureOutput("motionVectors", "Unjittered current-to-previous UV motion")
                .storageReadWrite().format = Format::RG16Sfloat;
            reflection.addTextureOutput("deviceDepth", "Raster hardware depth for DLSS-SR")
                .storageReadWrite().format = Format::R32Sfloat;
        }
        if (visibilityDeferred_ && boolProperty(properties(), "exportLumenReceivers", false)) {
            for (const auto& receiver : lumenReceiverOutputs(properties())) {
                reflection.addTextureOutput(receiver.name, receiver.description).storageWrite().format = receiver.format;
            }
        }
        if (visibilityDeferred_ && boolProperty(properties(), "exportSubsurfaceBuffers", false)) {
            auto& sssDiffuse = reflection.addTextureOutput("subsurfaceDiffuse", "Split skin diffuse HDR radiance (RGB) and SSSS radius (A)")
                .storageWrite();
            sssDiffuse.format = Format::RGBA16Sfloat;
            sssDiffuse.colorEncoding = DisplayColorEncoding::SceneLinear;
            reflection.addTextureOutput("subsurfaceNormalDepth", "World shading normal (XYZ) and linear view depth (W) for SSSS")
                .storageWrite().format = Format::RGBA16Sfloat;
        }
        if (exportGuides) {
            reflection.addTextureOutput("albedo", "DLSS-RR diffuse albedo guide")
                .storageReadWrite()
                .format = Format::RGBA16Sfloat;
            reflection.addTextureOutput("specularAlbedo", "DLSS-RR specular albedo guide")
                .storageReadWrite()
                .format = Format::RGBA16Sfloat;
            reflection.addTextureOutput("normalRoughness", "DLSS-RR packed normal and roughness guide")
                .storageReadWrite()
                .format = Format::RGBA16Sfloat;
            reflection.addTextureOutput("motionVectors", "DLSS-RR motion vector guide")
                .storageReadWrite()
                .format = Format::RG16Sfloat;
            reflection.addTextureOutput("linearDepth", "DLSS-RR linear depth guide")
                .storageReadWrite()
                .format = Format::R32Sfloat;
            reflection.addTextureOutput("specularHitDistance", "DLSS-RR specular hit distance guide")
                .storageReadWrite()
                .format = Format::R32Sfloat;
            reflection.addTextureOutput("depth", "DLSS normalized hardware depth")
                .storageReadWrite()
                .format = Format::R32Sfloat;
        }
        if (!realtime_) {
            auto& historyPrevious = reflection.addTextureInput("historyPrevious", "Previous frame path-trace accumulation")
                .storageRead().setOptional().temporalRead("accumulation", -1);
            historyPrevious.format = Format::RGBA32Sfloat;
            auto& historyCurrent = reflection.addTextureOutput("historyCurrent", "Current frame path-trace accumulation")
                .storageReadWrite().setOptional().temporalWrite("accumulation");
            historyCurrent.format = Format::RGBA32Sfloat;
        }
        return reflection;
    }

    bool shouldAllocateTemporalField(
        const RenderGraphProperties& properties,
        std::string_view fieldName) const override
    {
        if (fieldName == "historyPrevious" || fieldName == "historyCurrent") {
            const bool debugViewEnabled = useOpenPBRBsdf(properties) &&
                debugViewFromProperties(properties) != kScenePathTraceDebugViewFinal;
            return !realtime_ && !debugViewEnabled && boolProperty(properties, "accumulate", true);
        }
        return true;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        if (auto* color = context.output("color")) {
            const auto debug = debugViewFromProperties(context.properties());
            const bool displayDebug = useOpenPBRBsdf(context.properties()) &&
                debug != kScenePathTraceDebugViewFinal;
            color->colorEncoding = !displayDebug ? DisplayColorEncoding::SceneLinear :
                (debug == kScenePathTraceDebugViewBaseColor || debug == kScenePathTraceDebugViewShadowTransmittance
                    ? DisplayColorEncoding::DisplayLinearRec709 : DisplayColorEncoding::sRGB);
        }
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        if (realtime_) {
            std::vector<RenderGraphRuntimeSetting> settings{
                runtimeBoolSetting("flipBitangent", "Flip Bitangent", false, true),
                runtimeBoolSetting("debugDisableShadows", "Disable Shadows", false, true),
                runtimeIntSetting("samples", "Advanced IBL Samples", kDefaultRealtimeEnvironmentSamples,
                    1, kMaxRealtimeEnvironmentSamples, true),
            };
            if (visibilityDeferred_) {
                settings.erase(settings.begin()); // Deferred resolve always exports physical HDR.
                auto guides = runtimeBoolSetting("exportUpscalerGuides", "Export DLSS-SR Guides", false, true);
                guides.rebuildGraph = true;
                settings.push_back(guides);
                auto sssBuffers = runtimeBoolSetting("exportSubsurfaceBuffers", "Export Split Skin Subsurface Buffers", false, true);
                sssBuffers.rebuildGraph = true;
                settings.push_back(sssBuffers);
                auto binning = runtimeBoolSetting("materialBinning", "Wave32 Material Tile Classification", true, true);
                binning.rebuildGraph = true;
                settings.push_back(binning);
                settings.push_back(runtimeBoolSetting("decalFullScan", "Decals: Full List Reference", false));
                settings.push_back(runtimeBoolSetting("programBinning", "Sparse Material Program Bins", true, true));
                auto halfPrecision = runtimeBoolSetting("halfPrecision", "FP16 Material Weights", true, true);
                halfPrecision.rebuildGraph = true;
                settings.push_back(halfPrecision);
                settings.push_back(runtimeBoolSetting("debugDisableTransmission", "Disable Transmission", false, true));
                auto stochasticTextureFiltering = runtimeBoolSetting("stochasticTextureFiltering", "Stochastic Texture Filtering", false, true);
                stochasticTextureFiltering.rebuildGraph = true;
                settings.push_back(stochasticTextureFiltering);
                if (usesTerrainVirtualTexture()) {
                    constexpr auto budget = TerrainVirtualTextureCache::kPageBudget;
                    settings.push_back(runtimeIntSetting("terrainVTPageBudget", "Terrain VT Pages per Frame",
                        budget, 0, budget));
                }
                settings.push_back(runtimeEnumSetting("debugView", "Surface Debug", "final",
                    {{"Final", "final"}, {"Base Color", "baseColor"}, {"Roughness", "roughness"},
                        {"Geometry Normal", "geometryNormal"}, {"Shading Normal", "shadingNormal"},
                        {"Normal Mapped", "mappedNormal"}, {"Tangent", "tangent"}, {"Material ID", "material"}}));
                return settings; // Camera is supplied by rasterInfo, not a second editable camera.
            }
            settings.push_back(runtimeFloatSetting("lodPixelError", "LOD Error (display px)", 1.5f, 0.05f, 16.0f));
            settings.push_back(runtimeFloatSetting("lodBias", "LOD Bias", 0.0f, -4.0f, 4.0f));
            appendStreamRayLODRuntimeSettings(settings);
            appendCameraRuntimeSettings(settings, {0.0f, 0.2f, 2.5f}, {0.0f, 0.0f, 0.0f}, 50.0f, true);
            return settings;
        }
        std::vector<RenderGraphRuntimeSetting> settings{
            runtimeEnumSetting("bsdf", "Path Tracing BSDF", "standard",
                {{"Standard", "standard"}, {"OpenPBR", "openpbr"}, {"vk_glTF (Experimental)", "vkGltf"},
                    {"SimpleBSDF (Generic Experiment)", "simple"}}, true, true),
            runtimeEnumSetting("traversalBackend", "Path Tracing Backend", "rayQuery",
                {{"Ray Query", "rayQuery"}, {"Ray Pipeline (Experimental, Cache Off)", "rayPipeline"}}, true, true),
            runtimeBoolSetting("shaderExecutionReorder", "EXT Shader Execution Reordering (glTF Experiments)", false, true),
            runtimeIntSetting(
                "maxDepth",
                "Path Depth Limit (Including Fallback)",
                static_cast<int32_t>(kDefaultPathTraceMaxDepth),
                1,
                static_cast<int32_t>(kMaxPathTraceMaxDepth),
                true),
            runtimeIntSetting(
                "samples",
                "Camera Rays Per Pixel",
                static_cast<int32_t>(kDefaultPathTraceSamples),
                1,
                static_cast<int32_t>(kMaxPathTraceSamples),
                true),
            runtimeBoolSetting("accumulate", "Accumulate", true, true),
            runtimeBoolSetting("flipBitangent", "Flip Bitangent", false, true),
            runtimeEnumSetting(
                "debugView",
                "OpenPBR Debug View",
                "final",
                {
                    {"Final", "final"},
                    {"Geometry Normal", "geometryNormal"},
                    {"Shading Normal", "shadingNormal"},
                    {"Normal Mapped", "mappedNormal"},
                    {"Tangent", "tangent"},
                    {"Bitangent", "bitangent"},
                    {"Tangent Handedness", "tangentHandedness"},
                    {"Texcoord", "texcoord"},
                    {"Front Face", "frontFace"},
                    {"Material ID", "material"},
                    {"Instance ID", "instance"},
                    {"Triangle ID", "triangle"},
                    {"Base Color", "baseColor"},
                    {"Roughness", "roughness"},
                    {"Normal Texture", "normalTexture"},
                    {"Shadow Transmittance", "shadowTransmittance"},
                    {"Shading Side", "shadingSide"},
                },
                true),
            runtimeBoolSetting("debugDisableNormalMap", "Debug: Disable Normal Map", false, true),
            runtimeBoolSetting("debugForceGeometryNormal", "Debug: Force Geometry Normal", false, true),
            runtimeBoolSetting("debugDisableMaterialTextures", "Debug: Disable Material Textures", false, true),
            runtimeBoolSetting("debugDisableDirectLighting", "Debug: Disable Direct Lighting", false, true),
            runtimeBoolSetting("debugUseOpaqueShadows", "Debug: Use Opaque Shadows", false, true),
            runtimeBoolSetting("debugDisableShadows", "Debug: Disable Shadows", false, true),
            runtimeBoolSetting("debugDisableVolumeAttenuation", "Debug: Disable Volume Attenuation", false, true),
            runtimeBoolSetting("debugDisableTransmission", "Debug: Disable Transmission", false, true),
            runtimeEnumSetting(
                "cacheMode",
                "Radiance Cache",
                "sharc",
                {
                    {"Off", "off"},
                    {"SHaRC (RTXGI)", "sharc"},
                },
                true,
                true),
            runtimeIntSetting(
                "sharc.entriesLog2",
                "SHaRC Entries (log2)",
                static_cast<int32_t>(kSharcDefaultEntriesLog2),
                static_cast<int32_t>(kSharcMinEntriesLog2),
                static_cast<int32_t>(kSharcMaxEntriesLog2),
                true),
            runtimeFloatSetting("sharc.sceneScale", "SHaRC Scene Scale", 0.0f, 0.0f, 1000.0f, true),
            runtimeIntSetting("sharc.updateMaxDepth", "SHaRC Training Depth Limit", kDefaultSharcUpdateMaxDepth, 1, 32, true),
            runtimeIntSetting("sharc.queryMinDepth", "SHaRC First Indirect Query", kDefaultSharcQueryMinDepth, 1, 32, true),
            runtimeFloatSetting("sharc.minRoughness", "SHaRC Specular Minimum Roughness", 0.25f, 0.2f, 1.0f, true),
            runtimeIntSetting("sharc.lobeMask", "SHaRC Components (1 Diffuse, 2 Specular, 3 Both)", 3, 1, 3, true),
            runtimeIntSetting(
                "sharc.maxAccumulatedFrames",
                "SHaRC Max Accumulated Frames",
                static_cast<int32_t>(kSharcDefaultMaxAccumulatedFrames),
                1,
                1024,
                false),
            runtimeIntSetting(
                "sharc.staleFrameNum",
                "SHaRC Stale Frame Num",
                static_cast<int32_t>(kSharcDefaultStaleFrameNum),
                8,
                1024,
                false),
            runtimeIntSetting(
                "sharc.updateStride",
                "SHaRC Update Stride",
                static_cast<int32_t>(kSharcDefaultUpdateStride),
                1,
                16,
                false),
        };
        // Sample count selects the one-ray or general OpenPBR guide program.
        for (auto& setting : settings) {
            if (setting.key == "shaderExecutionReorder") { setting.rebuildGraph = true; }
        }
        if ((useOpenPBRBsdf(properties()) || useGltfExperimentBsdf(properties())) && exportDenoiserGuides(properties())) {
            for (auto& setting : settings) {
                if (setting.key == "samples") { setting.rebuildGraph = true; }
            }
        }
        settings.push_back(runtimeFloatSetting("lodPixelError", "LOD Error (display px)", 1.5f, 0.05f, 16.0f));
        settings.push_back(runtimeFloatSetting("lodBias", "LOD Bias", 0.0f, -4.0f, 4.0f));
        appendStreamRayLODRuntimeSettings(settings);
        appendCameraRuntimeSettings(
            settings,
            std::array<float, 3>{0.0f, 0.2f, 2.5f},
            std::array<float, 3>{0.0f, 0.0f, 0.0f},
            50.0f,
            true);
        return settings;
    }
    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (!validateTraversalBackend(properties(), log)) { return makeError(Error::Unsupported); }
        if (!validateInlineComputeRoot(properties(), log)) { return makeError(Error::Unsupported); }
        if (!validateTrustedSceneParameters(properties(), log)) { return makeError(Error::Unsupported); }
        if (!validatePrimaryGuideSplit(properties(), log)) { return makeError(Error::Unsupported); }
        // Brand-new passes have not compiled yet; let RenderGraphExecutor run
        // compile() in its parallel TaskGraph + deferPipelineCacheSaves scope.
        if (compiledShaderKey_.empty()) { return {}; }
        if (usesCameraAtmosphere() && (!shadowedSkyKernel_.valid() || !skyDispatchKernel_.valid())) { return compile(context, log); }
        if (inlineComputeRootEnabled(properties()) != compiledInlineComputeRoot_ ||
            trustedSceneParametersEnabled(properties()) != compiledTrustedSceneParameters_ ||
            boolProperty(properties(), "textureFeedbackWave", false) != compiledTextureFeedbackWaveRequested_) {
            return compile(context, log);
        }
        if (rayPipelineEnabled(properties()) != compiledRayPipeline_ ||
            useVkGltfBsdf(properties()) != compiledVkGltf_ ||
            useSimpleBSDF(properties()) != compiledSimpleBSDF_ ||
            boolProperty(properties(), "shaderExecutionReorder", false) != compiledInvocationReorder_) { return compile(context, log); }
        if (boolProperty(properties(), "splitPrimaryGuides", false) != compiledSplitPrimaryGuides_ ||
            boolProperty(properties(), "wavefrontPathTrace", false) != compiledWavefrontPathTrace_) {
            return compile(context, log);
        }
        uint32_t requestedCache = realtime_ ? kScenePathTraceCacheModeOff : cacheModeFromProperties(properties());
        if (exportDenoiserGuides(properties()) && !useOpenPBRBsdf(properties())) {
            requestedCache = kScenePathTraceCacheModeOff;
        }
        if (requestedCache != cacheMode_) { return compile(context, log); }
        const bool singleSampleGuides = !realtime_ && !visibilityDeferred_ &&
            (useOpenPBRBsdf(properties()) || useGltfExperimentBsdf(properties())) && exportDenoiserGuides(properties()) &&
            uintProperty(properties(), "samples", kDefaultPathTraceSamples, 1, kMaxPathTraceSamples) == 1;
        if (singleSampleGuides != compiledSingleSampleGuides_) { return compile(context, log); }
        const bool currentPhysicalAtmosphere =
            (context.runtimeScene == nullptr && context.world() == nullptr) ||
            resolveWorldEnvironment(context.runtimeScene, context.world()).source ==
                environment::EnvironmentSource::PhysicalAtmosphere;
        if (currentPhysicalAtmosphere != compiledPhysicalAtmosphere_) { return compile(context, log); }
        const scene::Scene* recompileScene =
            context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
        const bool currentGroomRT = !visibilityDeferred_ && !realtime_ &&
            !boolProperty(properties(), "rayTracingPipeline", false) &&
            !pathDiagnosticsEnabled() &&
            !boolProperty(properties(), "splitPrimaryGuides", false) &&
            GroomSubsystem::peekSceneSegmentCount(recompileScene) > 0u;
        if (currentGroomRT != compiledGroomRayTracing_) { return compile(context, log); }
        if (const auto binding = sceneResources_.materialBinding()) {
            if ((binding->hasFiberMaterials() || currentGroomRT) != compiledSceneHasFiber_ ||
                (binding->strictlyOpaqueSurface() && !currentGroomRT) != compiledSceneStrictlyOpaque_ ||
                binding->hasAlphaCoverage() != compiledSceneHasAlphaCoverage_) {
                return compile(context, log);
            }
        }
        // Resource-only graph rebuilds reuse compiled passes. Deferred compile-time
        // settings must rebuild their matching shader and descriptor variants.
        if (visibilityDeferred_ && programs_[static_cast<size_t>(PathTracePermutation::Base)].valid() &&
            (compiledMaterialBinning_ != boolProperty(properties(), "materialBinning", true) ||
                compiledProgramBinning_ != boolProperty(properties(), "programBinning", true) ||
                compiledHalfPrecision_ != boolProperty(properties(), "halfPrecision", true) ||
                compiledStochasticFiltering_ != boolProperty(properties(), "stochasticTextureFiltering", false) ||
                compiledTerrainVirtualTexture_ != usesTerrainVirtualTexture() ||
                compiledTerrainVirtualTextureCompression_ != usesTerrainVirtualTextureCompression() ||
                compiledExportUpscalerGuides_ != boolProperty(properties(), "exportUpscalerGuides", false) ||
                compiledExportLumenReceivers_ != boolProperty(properties(), "exportLumenReceivers", false) ||
                compiledExportSubsurfaceBuffers_ != boolProperty(properties(), "exportSubsurfaceBuffers", false) ||
                compiledRetainEnvironmentDiffuse_ != boolProperty(properties(), "retainEnvironmentDiffuse", false) ||
                compiledExportLumenPreviousPosition_ != boolProperty(properties(), "exportLumenPreviousPosition", false) ||
                compiledExportLumenDiffuseAlbedo_ != boolProperty(properties(), "exportLumenDiffuseAlbedo", false) ||
                compiledExportLumenSpecular_ != boolProperty(properties(), "exportLumenSpecular", false))) {
            return compile(context, log);
        }
        return {};
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (pathDiagnosticsEnabled()) {
            const auto& pixels = properties().at("diagnosticPixels");
            if (!diagnosticUsesVisibilityStream() || !useOpenPBRBsdf(properties()) || rayPipelineEnabled(properties()) ||
                properties().value("maxDepth", 3u) > 3u || !pixels.is_array() || pixels.empty() || pixels.size() > 8u ||
                context.width < 104u || context.height < 16u * pixels.size()) {
                log = "Path diagnostics require visibility-stream OpenPBR ray-query, <=3 vertices and 1..8 pixels";
                return makeError(Error::InvalidArgument);
            }
            for (const auto& pixel : pixels) {
                if (!pixel.is_array() || pixel.size() != 2u || !pixel[0].is_number_unsigned() || !pixel[1].is_number_unsigned() ||
                    pixel[0].get<uint32_t>() >= context.width || pixel[1].get<uint32_t>() >= context.height) {
                    log = "Path diagnostic pixel is outside the render extent";
                    return makeError(Error::InvalidArgument);
                }
                if (std::count(pixels.begin(), pixels.end(), pixel) != 1) {
                    log = "Path diagnostic pixels must be unique";
                    return makeError(Error::InvalidArgument);
                }
            }
        }
        if (diagnosticUsesVisibilityStream() && (visibilityDeferred_ || realtime_ ||
                cacheModeFromProperties(properties()) != kScenePathTraceCacheModeOff ||
                boolProperty(properties(), "accumulate", true) || exportDenoiserGuides(properties()))) {
            log = "Visibility-stream diagnostics require standalone path tracing with cache, accumulation and guides disabled";
            return makeError(Error::InvalidArgument);
        }
        if (!validateTraversalBackend(properties(), log)) { return makeError(Error::Unsupported); }
        if (!validateInlineComputeRoot(properties(), log)) { return makeError(Error::Unsupported); }
        if (!validateTrustedSceneParameters(properties(), log)) { return makeError(Error::Unsupported); }
        const bool inlineComputeRoot = inlineComputeRootEnabled(properties());
        const bool trustedSceneParameters = trustedSceneParametersEnabled(properties());
        const bool rayPipeline = rayPipelineEnabled(properties());
        const bool vkGltf = useVkGltfBsdf(properties());
        const bool simpleBSDF = useSimpleBSDF(properties());
        const bool gltfExperiment = vkGltf || simpleBSDF;
        const bool invocationReorder = boolProperty(properties(), "shaderExecutionReorder", false);
        if (!validatePrimaryGuideSplit(properties(), log)) { return makeError(Error::Unsupported); }
        if (!validateWavefrontPathTrace(properties(), log)) { return makeError(Error::Unsupported); }
        const bool splitPrimaryGuides = boolProperty(properties(), "splitPrimaryGuides", false);
        const bool wavefrontPathTrace = boolProperty(properties(), "wavefrontPathTrace", false);
        if (wavefrontPathTrace && !context.device->capabilities().computeSubgroupBallotArithmetic) {
            log = "wavefrontPathTrace requires computeSubgroupBallotArithmetic capability";
            return makeError(Error::Unsupported);
        }
        if (context.device == nullptr || context.graphicsQueue == nullptr) {
            log = "ScenePathTracePass requires a device and graphics queue";
            return makeError(Error::InvalidArgument);
        }
        const bool textureFeedbackWave = boolProperty(properties(), "textureFeedbackWave", false) &&
            !visibilityDeferred_ && supportsInlineComputeRoot(properties()) && context.device->capabilities().shaderMaximalReconvergence &&
            context.device->capabilities().computeSubgroupBallotArithmetic;
        if (!visibilityDeferred_ && (!context.device->capabilities().rayTracingAccelerationStructure ||
            !context.device->capabilities().rayQuery)) {
            log = "ScenePathTracePass requires rayTracingAccelerationStructure and rayQuery capabilities";
            return makeError(Error::Unsupported);
        }
        device_ = context.device;
        graphicsQueue_ = context.graphicsQueue;
        aerialCacheInitializedAllocation_.reset();
        cameraAerialVolume_.reset();
        cameraAerialVolumeView_.reset();
        cameraAerialVolumeInitialized_.reset();
        if (usesCameraAtmosphere()) {
            const auto compileShadowKernel = [&](const char* module, const char* entry, ComputeKernel& kernel) {
                return ShaderRegistry::instance().getComputeKernel(*device_,
                    {.moduleName = module, .entryPointName = entry, .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    {.parameters = parameterAbi<AtmospherePrecomputeParams>(kAtmospherePrecomputeABI, ParameterTransport::InlinePush),
                        .debugName = entry}, kernel, log);
            };
            if (auto r = compileShadowKernel("Features/Environment/AerialPerspective", "shadowedAerialPerspectiveMain",
                    shadowedAerialKernel_); !r) { return r; }
            if (auto r = compileShadowKernel("Features/Environment/SkyView", "shadowedSkyViewMain",
                    shadowedSkyKernel_); !r) { return r; }
            if (auto r = ShaderRegistry::instance().getComputeKernel(*device_,
                    {.moduleName = "Features/Environment/SkyViewDispatch",
                        .entryPointName = "skyViewDispatchMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    {.parameters = parameterAbi<SkyViewDispatchParams>(kSkyViewDispatchABI, ParameterTransport::InlinePush),
                        .debugName = "skyViewDispatchMain"}, skyDispatchKernel_, log); !r) { return r; }
            if (boolProperty(properties(), "independentViewClouds", false)) {
                constexpr uint32_t size = AtmosphereResourcesGPU::kAerialSize;
                auto volume = device_->createTexture({.type = TextureType::Texture3D,
                    .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled, .format = Format::RGBA16Sfloat,
                    .width = size, .height = size, .depth = size * 2u, .mipCount = 1, .layerCount = 1,
                    .memoryLocation = MemoryLocation::Device});
                if (!volume) { return makeError(volume.error()); }
                cameraAerialVolume_ = std::move(*volume);
                auto volumeView = device_->createTextureView(*cameraAerialVolume_, {.format = Format::RGBA16Sfloat,
                    .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}});
                if (!volumeView) { return makeError(volumeView.error()); }
                cameraAerialVolumeView_ = std::move(*volumeView);
                cameraAerialVolumeInitialized_ = std::make_shared<bool>(false);
            }
            if (reusesCameraAerial()) {
                if (auto r = ShaderRegistry::instance().getComputeKernel(*device_,
                        {.moduleName = "Features/Environment/AerialPerspectiveCache",
                            .entryPointName = "aerialPerspectiveCacheMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                        {.parameters = parameterAbi<AerialPerspectiveCacheParams>(kAerialPerspectiveCacheABI, ParameterTransport::InlinePush),
                            .debugName = "aerialPerspectiveCacheMain"}, aerialCacheKernel_, log); !r) { return r; }
                aerialCacheInitializedAllocation_ = std::make_shared<uint64_t>(0);
            }
        }
        if (rayPipeline && !context.device->capabilities().rayTracingPipeline) {
            log += "Ray-pipeline path tracing requires the rayTracingPipeline capability\n";
            return makeError(Error::Unsupported);
        }
        if (invocationReorder && !context.device->capabilities().rayTracingInvocationReorder) {
            log += "SER requires enabled VK_EXT_ray_tracing_invocation_reorder\n";
            return makeError(Error::Unsupported);
        }
        if (!context.preparedScene || !context.preparedScene->snapshot ||
            !context.preparedScene->snapshot->pathTraceResources) {
            log = "Scene resources were not prepared by StreamerSubsystem";
            return makeError(Error::InvalidArgument);
        }
        sceneResources_ = *context.preparedScene->snapshot->pathTraceResources;
        if (!validateMaterialTarget(log)) { return makeError(Error::Unsupported); }
        const auto valuePrograms = sceneResources_.materialBinding()->values();
        const bool classified = visibilityDeferred_ && materialBinningEnabled(properties());
        const bool programBinning = classified && boolProperty(properties(), "programBinning", true);
        const bool baseUsesCustomMaterials = programBinning
            ? (valuePrograms->openPBRValueProgramCount() > 0)
            : hasValuePrograms();
        const uint64_t baseValueKey = programBinning
            ? valuePrograms->openPBRValueKey()
            : (hasValuePrograms() ? valuePrograms->key() : 0ull);
        std::filesystem::path valueDirectory;
        if (baseUsesCustomMaterials && !valuePrograms->writeInclude(
                PROJECT_SOURCE_DIR "/.cache/materials", valueDirectory, log)) {
            return makeError(Error::Failure);
        }
        const std::string valueSearchPath = valueDirectory.string();
        Result<> result;
        const uint64_t resourceRevision = sceneResources_.revision();
        if (resourceRevision != sceneResourceRevision_) {
            sceneResourceRevision_ = resourceRevision;
            resetAccumulation_ = true;
            hasPreviousCamera_ = false;
        }
        const bool useOpenPBR = useOpenPBRBsdf(properties());
        const bool exportGuides = exportDenoiserGuides(properties());
        const bool singleSampleGuides = !realtime_ && !visibilityDeferred_ && (useOpenPBR || gltfExperiment) && exportGuides &&
            uintProperty(properties(), "samples", kDefaultPathTraceSamples, 1, kMaxPathTraceSamples) == 1;
        SceneShaderProgram shaderProgram;
        if (visibilityDeferred_) {
            shaderProgram = materialBinningEnabled(properties())
                ? SceneShaderProgram::DeferredBinned : SceneShaderProgram::Deferred;
        } else if (realtime_) {
            shaderProgram = SceneShaderProgram::RealtimeLighting;
        } else if (useOpenPBR) {
            shaderProgram = exportGuides
                ? SceneShaderProgram::OpenPBRPathTraceGuides : SceneShaderProgram::OpenPBRPathTrace;
        } else {
            shaderProgram = exportGuides ? SceneShaderProgram::PathTraceGuides : SceneShaderProgram::PathTrace;
        }
        const auto shaderIdentity = sceneShaderIdentity(shaderProgram);
        const char* moduleName = shaderIdentity.module;
        const char* entryPointName = shaderIdentity.entry;
        const uint32_t requestedCacheMode = realtime_ ? kScenePathTraceCacheModeOff : cacheModeFromProperties(properties());
        uint32_t cacheMode = requestedCacheMode;
        std::string cacheWarning;
        if (cacheMode != kScenePathTraceCacheModeOff) {
            if (exportGuides && !useOpenPBR) {
                cacheMode = kScenePathTraceCacheModeOff;
                cacheWarning =
                    "ScenePathTracePass radiance cache with denoiser guides requires OpenPBR; cache disabled\n";
            }
        }
        cacheMode_ = cacheMode;
        if (!cacheWarning.empty()) {
            log += cacheWarning;
        }

        const bool exportLumenReceivers = visibilityDeferred_ && boolProperty(properties(), "exportLumenReceivers", false);
        const bool exportSubsurfaceBuffers = visibilityDeferred_ && boolProperty(properties(), "exportSubsurfaceBuffers", false);
        const bool retainEnvironmentDiffuse = visibilityDeferred_ && boolProperty(properties(), "retainEnvironmentDiffuse", false);
        const bool exportLumenPreviousPosition = visibilityDeferred_ && boolProperty(properties(), "exportLumenPreviousPosition", false);
        const bool exportLumenSpecular = visibilityDeferred_ && boolProperty(properties(), "exportLumenSpecular", false);
        const bool exportLumenDiffuseAlbedo = visibilityDeferred_ && boolProperty(properties(), "exportLumenDiffuseAlbedo", false);
        if ((exportLumenPreviousPosition || exportLumenSpecular || exportLumenDiffuseAlbedo) && !exportLumenReceivers) {
            log = "Deferred Lumen previous position, specular and diffuse albedo outputs require exportLumenReceivers";
            return makeError(Error::InvalidArgument);
        }
        const scene::Scene* compileScene =
            context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
        const bool groomRayTracing = !visibilityDeferred_ && !realtime_ && !rayPipeline &&
            !pathDiagnosticsEnabled() && !splitPrimaryGuides &&
            GroomSubsystem::peekSceneSegmentCount(compileScene) > 0u;
        const bool sceneHasFiber = sceneResources_.materialBinding()->hasFiberMaterials() || groomRayTracing;
        const bool sceneStrictlyOpaque = sceneResources_.materialBinding()->strictlyOpaqueSurface() && !groomRayTracing;
        const bool sceneHasAlphaCoverage = sceneResources_.materialBinding()->hasAlphaCoverage();
        const bool physicalAtmosphere =
            (context.runtimeScene == nullptr && context.world() == nullptr) ||
            resolveWorldEnvironment(context.runtimeScene, context.world()).source ==
                environment::EnvironmentSource::PhysicalAtmosphere;
        const std::string shaderKey = std::string(moduleName) + "." + entryPointName +
            "|pathDiagnostics=" + (pathDiagnosticsEnabled() ? properties().at("diagnosticPixels").dump() : "off") +
            "|valuePrograms=" + std::to_string(baseValueKey) +
            "|programBinning=" + (programBinning ? "1" : "0") +
            "|coveragePrograms=" + std::to_string(materialCoverageShaderKey(valuePrograms.get())) +
            "|hasFiber=" + (sceneHasFiber ? "1" : "0") +
            "|groomRT=" + (groomRayTracing ? "1" : "0") +
            "|strictOpaque=" + (sceneStrictlyOpaque ? "1" : "0") +
            "|alphaCoverage=" + (sceneHasAlphaCoverage ? "1" : "0") +
            "|physicalAtmosphere=" + (physicalAtmosphere ? "1" : "0") +
            "|textureCount=" + std::to_string(sceneResources_.materialTextureCount()) +
            "|cache=" + std::to_string(cacheMode_) +
            "|singleSampleGuides=" + (singleSampleGuides ? "1" : "0") +
            "|rayPipeline=" + (rayPipeline ? "1" : "0") +
            "|vkGltf=" + (vkGltf ? "1" : "0") +
            "|simpleBSDF=" + (simpleBSDF ? "1" : "0") +
            "|invocationReorder=" + (invocationReorder ? "1" : "0") +
            "|splitPrimaryGuides=" + (splitPrimaryGuides ? "1" : "0") +
            "|wavefrontPathTrace=" + (wavefrontPathTrace ? "1" : "0") +
            "|inlineComputeRoot=" + (inlineComputeRoot ? "1" : "0") +
            "|trustedSceneParameters=" + (trustedSceneParameters ? "1" : "0") +
            "|textureFeedbackWave=" + (textureFeedbackWave ? "1" : "0") +
            "|halfPrecision=" + (boolProperty(properties(), "halfPrecision", true) ? "1" : "0") +
            "|stochasticTextureFiltering=" + (visibilityDeferred_ && boolProperty(properties(), "stochasticTextureFiltering", false) ? "1" : "0") +
            "|terrainVirtualTexture=" + (usesTerrainVirtualTexture() ? "1" : "0") +
            "|terrainVirtualTextureCompression=" + (usesTerrainVirtualTextureCompression() ? "1" : "0") +
            "|upscalerGuides=" + (boolProperty(properties(), "exportUpscalerGuides", false) ? "1" : "0") +
            (exportLumenReceivers ? "|lumenReceivers=1" : "") +
            (exportSubsurfaceBuffers ? "|subsurfaceBuffers=1" : "") +
            (retainEnvironmentDiffuse ? "|retainEnvironmentDiffuse=1" : "") +
            (exportLumenPreviousPosition ? "|lumenPreviousPosition=1" : "") +
            (exportLumenSpecular ? "|lumenSpecular=1" : "") +
            (exportLumenDiffuseAlbedo ? "|lumenDiffuseAlbedo=1" : "");
        if (useOpenPBR) {
            result = openPBRLuts_.prepare(*context.device, kLutPayloads, log);
            if (!result) {
                clearPrograms();
                compiledShaderKey_.clear();
                return result;
            }
        }
        if (compiledShaderKey_ != shaderKey) {
            clearPrograms();
            compiledShaderKey_.clear();
            resetAccumulation_ = true;
            hasPreviousCamera_ = false;
            sharcResourcesRevision_ = 0;
        }

        // Skip optional fast-path specialization variants during interactive shader
        // hot-reload: execute() falls back cleanly to classifiedPrograms_ with
        // identical shading while cutting VisibilityBufferDeferred reload work nearly in half.
        const bool compileFastPath = classified && !baseUsesCustomMaterials && !pathDiagnosticsEnabled() && !context.shaderReload;
        const bool compileTerrainFastPath = compileFastPath;
        if (context.shaderReload) {
            for (auto& program : fastPathClassifiedPrograms_) { program.clear(); }
            terrainFastPathProgram_.clear();
            aerialCompositeFastProgram_.clear();
        }
        if (classified && (!context.device->capabilities().computeSubgroupBallotArithmetic ||
            context.device->capabilities().subgroupSize != 32)) {
            log += "Deferred material classification requires native wave32; disable materialBinning on this device\n";
            return makeError(Error::Unsupported);
        }
        const bool closureProgramsReady = !classified ||
            (compiledClosureValueKey_ == valuePrograms->key() &&
                std::all_of(valuePrograms->manifests().begin(), valuePrograms->manifests().end(),
                    [&](const MaterialValueManifest& manifest) {
                        return manifest.closureFamily == MaterialClosureFamily::OpenPBRCompositeClosure ||
                            (manifest.programId < closurePrograms_.size() && closurePrograms_[manifest.programId].valid());
                    }));
        const size_t wavefrontCacheSlot = cacheMode_ == kScenePathTraceCacheModeSharc ? 1u : 0u;
        const bool wavefrontReady = !wavefrontPathTrace ||
            (wavefrontPrimaryProgram_.valid() && wavefrontIntersectProgram_.valid() &&
                wavefrontShadeOpaquePrograms_[wavefrontCacheSlot].valid() &&
                wavefrontShadeComplexPrograms_[wavefrontCacheSlot].valid());
        const bool baseReady = closureProgramsReady && wavefrontReady &&
            (wavefrontPathTrace ? true : (rayPipeline ? rayProgram_.valid() : programs_[static_cast<size_t>(PathTracePermutation::Base)].valid())) &&
            (!splitPrimaryGuides || primaryGuidesProgram_.valid()) &&
            (!classified || std::all_of(classifiedPrograms_.begin(), classifiedPrograms_.end(),
                [](const ComputeKernel& program) { return program.valid(); })) &&
            (!compileFastPath || std::all_of(fastPathClassifiedPrograms_.begin(), fastPathClassifiedPrograms_.end(),
                [](const ComputeKernel& program) { return program.valid(); })) &&
            (!compileTerrainFastPath || terrainFastPathProgram_.valid()) &&
            (!visibilityDeferred_ || aerialCompositeProgram_.valid()) &&
            (!visibilityDeferred_ || classified || skyFlatProgram_.valid()) &&
            (!visibilityDeferred_ || !compileFastPath || aerialCompositeFastProgram_.valid());
        const bool sharcReady = cacheMode_ != kScenePathTraceCacheModeSharc ||
            (programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)].valid() &&
                (wavefrontPathTrace ? wavefrontReady : programs_[static_cast<size_t>(PathTracePermutation::SharcQuery)].valid()) &&
                sharcClearProgram_.valid() && sharcResolveProgram_.valid());
        if (baseReady && sharcReady) {
            // Legacy fixed/sparse schedules can reuse identical shaders.
            compiledProgramBinning_ = boolProperty(properties(), "programBinning", true);
            compiledTextureFeedbackWaveRequested_ = boolProperty(properties(), "textureFeedbackWave", false);
            return {};
        }

        SceneShaderOptions shaderOptions{
            .customMaterials = baseUsesCustomMaterials,
            .hasRTXCR = METALLIC_HAS_RTXCR != 0,
            .deferredFloat16 = boolProperty(properties(), "halfPrecision", true),
            .deferredStochasticFiltering = visibilityDeferred_ && boolProperty(properties(), "stochasticTextureFiltering", false),
            .terrainVirtualTexture = usesTerrainVirtualTexture(),
            .upscalerGuides = visibilityDeferred_ && boolProperty(properties(), "exportUpscalerGuides", false),
            .materialInclude = valueSearchPath,
            .rtxcrInclude = METALLIC_RTXCR_SHADER_INCLUDE_DIR,
        };

        if (!prepareMaterialCoverageShader(valuePrograms.get(), shaderOptions, log)) {
            return makeError(Error::Failure);
        }

        std::vector<ComputeResourceBindingDesc> baseBindings{
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lights), .kind = ComputeResourceBindingKind::StorageBuffer},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.celestialLights), .kind = ComputeResourceBindingKind::StorageBuffer},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.atmosphereParameters), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.transmittance), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.multiScattering), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.skyView), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.aerialPerspective), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.cloudShadow), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene),
                .kind = ComputeResourceBindingKind::AccelerationStructure,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, output),
                .kind = ComputeResourceBindingKind::StorageImage,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials),
                .kind = ComputeResourceBindingKind::StorageBuffer,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, accumulationCurrent),
                .kind = ComputeResourceBindingKind::StorageImage,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, accumulationPrevious),
                .kind = ComputeResourceBindingKind::StorageImage,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures),
                .kind = ComputeResourceBindingKind::SampledImage,
                .descriptorCount = sceneResources_.materialTextureCount(),
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler),
                .kind = ComputeResourceBindingKind::Sampler,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentMap),
                .kind = ComputeResourceBindingKind::SampledImage,
            },
            ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentPdf),
                .kind = ComputeResourceBindingKind::SampledImage,
            },
        };
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandMip), .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandHits), .kind = ComputeResourceBindingKind::StorageBuffer});
        if (!visibilityDeferred_) { appendStreamRayLayout(baseBindings); }
        if (realtime_) {
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentIrradianceSH), .kind = ComputeResourceBindingKind::StorageBuffer,
            });
            baseBindings.push_back({
                .binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, rectLights.lights),
                .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true,
            });
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, rectLights.matrixLUT),
                .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, rectLights.amplitudeLUT),
                .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
            for (const auto binding : kLightGridMembers) {
                baseBindings.push_back({.binding = binding, .kind = ComputeResourceBindingKind::StorageBuffer});
            }
        }
        if (!realtime_) {
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, regirGrid), .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightsPdf), .kind = ComputeResourceBindingKind::SampledImage});
        }
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, view), .kind = ComputeResourceBindingKind::StorageBuffer});
        if (visibilityDeferred_) {
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, previousEnvironmentIrradianceSH), .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentSpecularTexture), .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentSpecularSampler), .kind = ComputeResourceBindingKind::Sampler, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowVisibility), .kind = ComputeResourceBindingKind::SampledImage});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowParameters), .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, moonShadowVisibility), .kind = ComputeResourceBindingKind::SampledImage});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, moonShadowParameters), .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, virtualShadows), .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, virtualShadowLights), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, atmosphereWorldShadowFaces), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, cameraAerialVolume), .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, cameraAerialSampler), .kind = ComputeResourceBindingKind::Sampler, .optional = true});
            // One shader/encoder layout serves both output policies.
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, upscalerMotion), .kind = ComputeResourceBindingKind::StorageImage, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, upscalerDepth), .kind = ComputeResourceBindingKind::StorageImage, .optional = true});
            if (exportLumenReceivers) {
                for (const auto& receiver : lumenReceiverOutputs(properties())) {
                    baseBindings.push_back({.binding = receiver.member, .kind = ComputeResourceBindingKind::StorageImage});
                }
            }
            if (exportSubsurfaceBuffers) {
                // Dedicated storage slots that never collide with Lumen receiver outputs
                // (positionCurrent, normalCurrent, baseColorMetalness, noisyDiffuse, noisySpecular, positionPrevious).
                baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, emissive), .kind = ComputeResourceBindingKind::StorageImage});
                baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, normalPrevious), .kind = ComputeResourceBindingKind::StorageImage});
            }
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, visibility), .kind = ComputeResourceBindingKind::SampledImage});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, visibilityDepth), .kind = ComputeResourceBindingKind::SampledImage});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rasterDomain), .kind = ComputeResourceBindingKind::SampledImage});
            for (const auto binding : kRasterGeometryMembers) {
                baseBindings.push_back({.binding = binding, .kind = ComputeResourceBindingKind::StorageBuffer});
            }
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamPageCount), .kind = ComputeResourceBindingKind::StorageBuffer});
            for (const auto member : kDecalBuffers) {
                baseBindings.push_back({.binding = member, .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
            }
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, decals.sampler),
                .kind = ComputeResourceBindingKind::Sampler, .optional = true});
            for (const auto binding : kStreamGeometryMembers) {
                baseBindings.push_back({.binding = binding, .kind = ComputeResourceBindingKind::StorageBuffer});
            }
            if (materialBinningEnabled(properties())) {
                baseBindings.push_back({.binding = METALLIC_DATA_MEMBER(SceneResourceParameters, materialBins), .kind = ComputeResourceBindingKind::DataBuffer, .dataStride = 8, .dataAlignment = 8});
                baseBindings.push_back({.binding = METALLIC_DATA_MEMBER(SceneResourceParameters, materialTiles), .kind = ComputeResourceBindingKind::DataBuffer, .dataStride = 8, .dataAlignment = 8});
            }
        }
        if (useOpenPBR || realtime_) {
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, openPBRLutSampler), .kind = ComputeResourceBindingKind::Sampler});
        }
        if (useOpenPBR) {
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, openPBRLut2D),
                .kind = ComputeResourceBindingKind::SampledImage,
                .descriptorCount = kOpenPBRLut2DCount,
            });
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, openPBRLut3D),
                .kind = ComputeResourceBindingKind::SampledImage,
                .descriptorCount = kOpenPBRLut3DCount,
            });
        }
        if (exportGuides) {
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideAlbedo),
                .kind = ComputeResourceBindingKind::StorageImage,
            });
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideSpecularAlbedo),
                .kind = ComputeResourceBindingKind::StorageImage,
            });
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideNormalRoughness),
                .kind = ComputeResourceBindingKind::StorageImage,
            });
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideMotion),
                .kind = ComputeResourceBindingKind::StorageImage,
            });
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideLinearDepth),
                .kind = ComputeResourceBindingKind::StorageImage,
            });
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideSpecularHitDistance),
                .kind = ComputeResourceBindingKind::StorageImage,
            });
            baseBindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideDepth),
                .kind = ComputeResourceBindingKind::StorageImage,
            });
        }

        if (visibilityDeferred_) {
            std::erase_if(baseBindings, [](const auto& binding) {
                return binding.binding == METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene);
            });
        }
        if (usesTerrainVirtualTexture()) {
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTTable),
                .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTColor),
                .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTNormalRoughness),
                .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedback),
                .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
            if (auto result = compileTerrainVirtualTextureBake(log); !result) { return result; }
            if (auto result = compileTerrainVirtualTextureFeedback(log); !result) { return result; }
        }
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialValues), .kind = ComputeResourceBindingKind::StorageBuffer});
        if (pathDiagnosticsEnabled()) {
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePathDiagnosticResourceParameters, pathDiagnostics),
                .kind = ComputeResourceBindingKind::StorageImage});
        }
        if (splitPrimaryGuides) {
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePrimarySplitResourceParameters, primaryHits),
                .kind = ComputeResourceBindingKind::StorageBuffer});
        }
        if (wavefrontPathTrace) {
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, rayQueueIn),
                .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, rayQueueOut),
                .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, opaqueHits),
                .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, complexHits),
                .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, pathStates),
                .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, interiorStacks),
                .kind = ComputeResourceBindingKind::StorageBuffer});
            if (groomRayTracing) {
                baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, groomSegments),
                    .kind = ComputeResourceBindingKind::StorageBuffer});
                baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, groomMaterials),
                    .kind = ComputeResourceBindingKind::StorageBuffer});
            }
        } else if (groomRayTracing) {
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomSegments),
                .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomMaterials),
                .kind = ComputeResourceBindingKind::StorageBuffer});
        }
        if (rayPipeline) {
            std::vector<SlangMacroDefine> defines;
            if (singleSampleGuides) { defines.push_back({"METALLIC_PT_SINGLE_SAMPLE", "1"}); }
            std::array<ShaderCompileResult, 4> stages;
            constexpr std::array stageKinds{OpenPBRRayPipelineStage::RayGeneration, OpenPBRRayPipelineStage::Miss,
                OpenPBRRayPipelineStage::ClosestHit, OpenPBRRayPipelineStage::AnyHit};
            for (size_t index = 0; index < stages.size(); ++index) {
                auto request = simpleBSDF ? makeSimpleBSDFRayPipelineShaderRequest(exportGuides, singleSampleGuides,
                    invocationReorder, stageKinds[index]) : vkGltf ? makeVkGltfRayPipelineShaderRequest(exportGuides, singleSampleGuides,
                    invocationReorder, stageKinds[index]) : makeOpenPBRRayPipelineShaderRequest(shaderProgram, shaderOptions, defines, stageKinds[index]);
                if (gltfExperiment) { appendMaterialCoverageShaderRequest(request, shaderOptions); }
                const ShaderRequestView source(request);
                std::string diagnostics;
                auto compiled = ShaderRegistry::instance().getShader(source.desc(), diagnostics);
                if (!diagnostics.empty()) { log += diagnostics + '\n'; }
                if (!compiled) { return makeError(compiled.error()); }
                stages[index] = std::move(*compiled);
            }
            result = initializeResourceKernel(*context.device, ResourceRayTracingKernelDesc{
                .rayGenerationSpirv = stages[0].spirv, .missSpirv = stages[1].spirv,
                .closestHitSpirv = stages[2].spirv, .anyHitSpirv = stages[3].spirv,
                .pushConstantSize = sizeof(ScenePathTracePush), .bindings = baseBindings,
                .debugName = "ScenePathTracePass.ray-pipeline",
                .resourceParameterSize = sizeof(SceneResourceParameters),
                .specializationConstants = gltfExperiment ? std::span<const ShaderSpecializationConstant>{}
                    : sceneShaderSpecializationConstants(shaderProgram, shaderOptions, defines),
                .enableInvocationReorder = invocationReorder},
                rayProgram_, rayEncoder_, log);
            if (!result) { return result; }
            compiledShaderKey_ = shaderKey;
            compiledClosureValueKey_ = valuePrograms->key();
            compiledPhysicalAtmosphere_ = physicalAtmosphere;
            compiledSceneHasFiber_ = sceneHasFiber;
            compiledSceneStrictlyOpaque_ = sceneStrictlyOpaque;
            compiledSceneHasAlphaCoverage_ = sceneHasAlphaCoverage;
            compiledSingleSampleGuides_ = singleSampleGuides;
            compiledInlineComputeRoot_ = false;
            compiledTrustedSceneParameters_ = false;
            compiledTextureFeedbackWaveRequested_ = boolProperty(properties(), "textureFeedbackWave", false);
            compiledSplitPrimaryGuides_ = false;
            compiledWavefrontPathTrace_ = false;
            compiledRayPipeline_ = true;
            compiledVkGltf_ = vkGltf;
            compiledSimpleBSDF_ = simpleBSDF;
            compiledInvocationReorder_ = invocationReorder;
            return {};
        }
        const std::vector<ComputeResourceBindingDesc> cacheBindings = [baseBindings]() {
            std::vector<ComputeResourceBindingDesc> bindings = baseBindings;
            bindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, cacheParams),
                .kind = ComputeResourceBindingKind::StorageBuffer,
            });
            return bindings;
        }();

        uint32_t closureCacheHits = 0;
        uint32_t closureCacheMisses = 0;
        if (classified && (closurePrograms_.empty() || compiledClosureValueKey_ != valuePrograms->key())) {
            if (!closurePrograms_.empty()) {
                const ComputeKernel* oldBegin = closurePrograms_.data();
                const ComputeKernel* oldEnd = oldBegin + closurePrograms_.size();
                std::erase_if(materialExecutables_, [&](const auto& entry) {
                    return entry.kernel >= oldBegin && entry.kernel < oldEnd;
                });
            }
            materialProgramBinGeneration_ = 0;
            // Resize once before retaining element addresses in executable keys.
            closurePrograms_.assign(valuePrograms->programCount() + 1, ComputeKernel{});
            if (programBinning) {
                for (const auto& manifest : valuePrograms->manifests()) {
                    if (manifest.closureFamily == MaterialClosureFamily::OpenPBRCompositeClosure) { continue; }
                    if (const auto cached = closureProgramCache_.find(manifest.programKey);
                        cached != closureProgramCache_.end() && cached->second.kernel.valid()) {
                        closurePrograms_[manifest.programId] = cached->second.kernel;
                        registerMaterialExecutable(&closurePrograms_[manifest.programId], cached->second.artifact);
                        ++closureCacheHits;
                    }
                }
            }
        }

        struct PendingPermutationJob {
            PathTracePermutation permutation = PathTracePermutation::Base;
            std::vector<std::pair<std::string, std::string>> extraDefines;
            const std::vector<ComputeResourceBindingDesc>* bindings = nullptr;
            ComputeKernel* target = nullptr;
            MaterialProgramId definition = MaterialProgramId::OpenPBRComposite;
            std::string overrideModule;
            std::string overrideEntry;
            std::string overrideMaterialInclude;
            uint64_t closureProgramKey = 0;
            bool standaloneDeferredStage = false;
            bool isBaseJob = false;
            std::optional<OpenPBRWavefrontStage> wavefrontStage;
            Result<> result;
            std::string diagnostics;
            std::shared_ptr<const MaterialExecutableArtifact> artifact;
        };
        std::vector<PendingPermutationJob> pendingJobs;
        const bool queueBaseJob = !wavefrontPathTrace && !programs_[static_cast<size_t>(PathTracePermutation::Base)].valid();
        if (queueBaseJob) {
            PendingPermutationJob baseJob{
                .permutation = PathTracePermutation::Base,
                .bindings = &baseBindings,
                .target = &programs_[static_cast<size_t>(PathTracePermutation::Base)],
                .isBaseJob = true,
            };
            if (classified) {
                baseJob.extraDefines.emplace_back("MATERIAL_CLASS", "4");
            }
            pendingJobs.push_back(std::move(baseJob));
        }
        const bool aliasClassifiedTransmissionFromBase = queueBaseJob && classified && !classifiedPrograms_[4].valid();
        if (classified) {
            for (uint32_t type = 0; type < classifiedPrograms_.size(); ++type) {
                if (classifiedPrograms_[type].valid()) { continue; }
                if (type == 4 && aliasClassifiedTransmissionFromBase) { continue; }
                if (type == 0) {
                    pendingJobs.push_back(PendingPermutationJob{
                        .permutation = PathTracePermutation::Base,
                        .bindings = &baseBindings,
                        .target = &classifiedPrograms_[0],
                        .overrideModule = "Features/VisibilityBuffer/VisibilityBufferSky",
                        .overrideEntry = "visibilityBufferSkyBinnedMain",
                        .standaloneDeferredStage = true,
                    });
                } else {
                    pendingJobs.push_back(PendingPermutationJob{
                        .permutation = PathTracePermutation::Base,
                        .extraDefines = {{"MATERIAL_CLASS", std::to_string(type)}},
                        .bindings = &baseBindings,
                        .target = &classifiedPrograms_[type],
                    });
                }
            }
        } else if (visibilityDeferred_ && !skyFlatProgram_.valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = PathTracePermutation::Base,
                .bindings = &baseBindings,
                .target = &skyFlatProgram_,
                .overrideModule = "Features/VisibilityBuffer/VisibilityBufferSky",
                .overrideEntry = "visibilityBufferSkyMain",
                .standaloneDeferredStage = true,
            });
        }
        if (visibilityDeferred_ && !aerialCompositeProgram_.valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = PathTracePermutation::Base,
                .bindings = &baseBindings,
                .target = &aerialCompositeProgram_,
                .overrideModule = "Features/VisibilityBuffer/VisibilityBufferAerialComposite",
                .overrideEntry = "visibilityBufferAerialCompositeMain",
                .standaloneDeferredStage = true,
            });
        }
        if (visibilityDeferred_ && compileFastPath && !aerialCompositeFastProgram_.valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = PathTracePermutation::Base,
                .extraDefines = {{"METALLIC_DEFERRED_FAST_PATH", "1"}},
                .bindings = &baseBindings,
                .target = &aerialCompositeFastProgram_,
                .overrideModule = "Features/VisibilityBuffer/VisibilityBufferAerialComposite",
                .overrideEntry = "visibilityBufferAerialCompositeMain",
                .standaloneDeferredStage = true,
            });
        }
        if (compileFastPath) {
            for (uint32_t type = 1; type < classifiedPrograms_.size(); ++type) {
                auto& fastProgram = fastPathClassifiedPrograms_[type - 1];
                if (fastProgram.valid()) { continue; }
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = PathTracePermutation::Base,
                    .extraDefines = {{"MATERIAL_CLASS", std::to_string(type)}, {"METALLIC_DEFERRED_FAST_PATH", "1"}},
                    .bindings = &baseBindings,
                    .target = &fastProgram,
                });
            }
        }
        if (compileTerrainFastPath && !terrainFastPathProgram_.valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = PathTracePermutation::Base,
                .extraDefines = {{"MATERIAL_CLASS", "1"}, {"METALLIC_DEFERRED_FAST_PATH", "1"}, {"METALLIC_DEFERRED_TERRAIN_ONLY", "1"}},
                .bindings = &baseBindings,
                .target = &terrainFastPathProgram_,
            });
        }
        if (classified) {
            for (const auto& manifest : valuePrograms->manifests()) {
                if (manifest.closureFamily == MaterialClosureFamily::OpenPBRCompositeClosure) { continue; }
                auto& program = closurePrograms_[manifest.programId];
                if (program.valid()) { continue; }
                ++closureCacheMisses;
                PendingPermutationJob closureJob{
                    .permutation = PathTracePermutation::Base,
                    .extraDefines = {
                        {"MATERIAL_CLASS", "4"},
                        {"MATERIAL_PROGRAM_ID", programBinning ? "1" : std::to_string(manifest.programId)},
                        {"MATERIAL_CLOSURE_FAMILY", manifest.closureFamily == MaterialClosureFamily::SingleSlabClosure ? "1" : "2"},
                        {"METALLIC_OPENPBR_CUSTOM_LAYERS", "0"},
                    },
                    .bindings = &baseBindings,
                    .target = &program,
                    .definition = manifest.closureFamily == MaterialClosureFamily::SingleSlabClosure
                        ? MaterialProgramId::SingleSlab : MaterialProgramId::DualSlab,
                };
                if (programBinning) {
                    std::filesystem::path programDir;
                    if (!valuePrograms->writeProgramInclude(PROJECT_SOURCE_DIR "/.cache/materials", manifest.programId, programDir, log)) {
                        return makeError(Error::Failure);
                    }
                    closureJob.overrideMaterialInclude = programDir.string();
                    closureJob.closureProgramKey = manifest.programKey;
                }
                pendingJobs.push_back(std::move(closureJob));
            }
            if (programBinning && (closureCacheHits > 0 || closureCacheMisses > 0)) {
                spdlog::info("[MaterialClosureCache] hits={} misses={} cached={}",
                    closureCacheHits, closureCacheMisses, closureProgramCache_.size());
            }
        }
        const std::vector<ComputeResourceBindingDesc> sharcBindings = [cacheBindings]() {
            std::vector<ComputeResourceBindingDesc> bindings = cacheBindings;
            bindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, sharcHashEntries),
                .kind = ComputeResourceBindingKind::StorageBuffer,
            });
            bindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, sharcAccumulation),
                .kind = ComputeResourceBindingKind::StorageBuffer,
            });
            bindings.push_back(ComputeResourceBindingDesc{
                .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, sharcResolved),
                .kind = ComputeResourceBindingKind::StorageBuffer,
            });
            return bindings;
        }();
        if (cacheMode_ == kScenePathTraceCacheModeSharc) {
            if (!programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)].valid()) {
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = PathTracePermutation::SharcUpdate,
                    .extraDefines = {{"SHARC_UPDATE", "1"}},
                    .bindings = &sharcBindings,
                    .target = &programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)],
                });
            }
            if (!wavefrontPathTrace && !programs_[static_cast<size_t>(PathTracePermutation::SharcQuery)].valid()) {
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = PathTracePermutation::SharcQuery,
                    .extraDefines = {{"SHARC_QUERY", "1"}},
                    .bindings = &sharcBindings,
                    .target = &programs_[static_cast<size_t>(PathTracePermutation::SharcQuery)],
                });
            }
        }
        if (wavefrontPathTrace) {
            const bool wfSharc = cacheMode_ == kScenePathTraceCacheModeSharc;
            const auto* shadeBindings = wfSharc ? &sharcBindings : &baseBindings;
            std::vector<std::pair<std::string, std::string>> shadeDefines;
            if (wfSharc) { shadeDefines.emplace_back("SHARC_QUERY", "1"); }
            if (!wavefrontPrimaryProgram_.valid()) {
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = PathTracePermutation::Base,
                    .bindings = &baseBindings,
                    .target = &wavefrontPrimaryProgram_,
                    .wavefrontStage = OpenPBRWavefrontStage::Primary,
                });
            }
            if (!wavefrontIntersectProgram_.valid()) {
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = PathTracePermutation::Base,
                    .bindings = &baseBindings,
                    .target = &wavefrontIntersectProgram_,
                    .wavefrontStage = OpenPBRWavefrontStage::Intersect,
                });
            }
            if (!wavefrontShadeOpaquePrograms_[wavefrontCacheSlot].valid()) {
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = wfSharc ? PathTracePermutation::SharcQuery : PathTracePermutation::Base,
                    .extraDefines = shadeDefines,
                    .bindings = shadeBindings,
                    .target = &wavefrontShadeOpaquePrograms_[wavefrontCacheSlot],
                    .wavefrontStage = OpenPBRWavefrontStage::ShadeOpaque,
                });
            }
            if (!wavefrontShadeComplexPrograms_[wavefrontCacheSlot].valid()) {
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = wfSharc ? PathTracePermutation::SharcQuery : PathTracePermutation::Base,
                    .extraDefines = shadeDefines,
                    .bindings = shadeBindings,
                    .target = &wavefrontShadeComplexPrograms_[wavefrontCacheSlot],
                    .wavefrontStage = OpenPBRWavefrontStage::ShadeComplex,
                });
            }
        }

        if (!pendingJobs.empty()) {
            auto* inheritedDependencyTracker = ScopedShaderDependencyCapture::current();
            const auto* inheritedPreparedShaders = ScopedPreparedHotReloadShaders::current();
            auto runJob = [&](PendingPermutationJob& job) {
                ScopedPreparedHotReloadShaders preparedScope(inheritedPreparedShaders);
                ScopedShaderDependencyCapture dependencyScope(inheritedDependencyTracker);
                std::vector<SlangMacroDefine> defines;
                defines.reserve(job.extraDefines.size() + 24);
                bool hasOpenPBRCustomLayersDefine = false;
                for (const auto& [name, value] : job.extraDefines) {
                    if (name == "METALLIC_OPENPBR_CUSTOM_LAYERS") { hasOpenPBRCustomLayersDefine = true; }
                    defines.push_back({name.c_str(), value.c_str()});
                }
                if (exportLumenReceivers) { defines.push_back({"METALLIC_DEFERRED_LUMEN_RECEIVERS", "1"}); }
                if (exportSubsurfaceBuffers) { defines.push_back({"METALLIC_DEFERRED_SUBSURFACE_BUFFERS", "1"}); }
                if (retainEnvironmentDiffuse) { defines.push_back({"METALLIC_DEFERRED_RETAIN_ENVIRONMENT_DIFFUSE", "1"}); }
                if (exportLumenPreviousPosition) { defines.push_back({"METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION", "1"}); }
                if (exportLumenSpecular) { defines.push_back({"METALLIC_DEFERRED_LUMEN_SPECULAR", "1"}); }
                if (exportLumenDiffuseAlbedo) { defines.push_back({"METALLIC_DEFERRED_LUMEN_AO_ALBEDO", "1"}); }
                std::array<std::pair<std::string, std::string>, 17> diagnosticDefines;
                if (pathDiagnosticsEnabled()) {
                    const auto& pixels = properties().at("diagnosticPixels");
                    defines.push_back({"METALLIC_PT_PATH_DIAGNOSTICS", "1"});
                    diagnosticDefines[0] = {"METALLIC_PT_DIAGNOSTIC_COUNT", std::to_string(pixels.size())};
                    for (size_t i = 0; i < 8u; ++i) {
                        diagnosticDefines[1 + i * 2] = {"METALLIC_PT_DIAGNOSTIC_X" + std::to_string(i), std::to_string(i < pixels.size() ? pixels[i][0].get<uint32_t>() : 0u)};
                        diagnosticDefines[2 + i * 2] = {"METALLIC_PT_DIAGNOSTIC_Y" + std::to_string(i), std::to_string(i < pixels.size() ? pixels[i][1].get<uint32_t>() : 0u)};
                    }
                    for (const auto& [name, value] : diagnosticDefines) {
                        defines.push_back({name.c_str(), value.c_str()});
                    }
                }
                if (singleSampleGuides && job.permutation != PathTracePermutation::SharcUpdate) {
                    defines.push_back({"METALLIC_PT_SINGLE_SAMPLE", "1"});
                }
                ShaderRequest request;
                std::span<const ShaderSpecializationConstant> specializationConstants{};
                if (job.wavefrontStage.has_value()) {
                    request = makeOpenPBRWavefrontShaderRequest(shaderOptions, defines, *job.wavefrontStage);
                    if (*job.wavefrontStage == OpenPBRWavefrontStage::ShadeOpaque ||
                        *job.wavefrontStage == OpenPBRWavefrontStage::ShadeComplex) {
                        specializationConstants = sceneShaderSpecializationConstants(shaderProgram, shaderOptions, defines);
                    }
                } else if (job.standaloneDeferredStage) {
                    request = ShaderRequest{
                        .module = job.overrideModule,
                        .entry = job.overrideEntry,
                        .capabilities = {"spvGroupNonUniformBallot"},
                    };
                    for (const auto& define : defines) {
                        request.defines.emplace_back(define.name, define.value);
                    }
                } else {
                    SceneShaderOptions jobShaderOptions = shaderOptions;
                    if (!job.overrideMaterialInclude.empty()) {
                        jobShaderOptions.customMaterials = true;
                        jobShaderOptions.materialInclude = job.overrideMaterialInclude;
                    }
                    const bool useSplitRequest = splitPrimaryGuides && job.permutation != PathTracePermutation::SharcUpdate;
                    request = useSplitRequest
                        ? makeOpenPBRPrimarySplitShaderRequest(jobShaderOptions, defines, false)
                        : makeSceneShaderRequest(shaderProgram, jobShaderOptions, defines);
                    specializationConstants = sceneShaderSpecializationConstants(shaderProgram, jobShaderOptions, defines);
                }
                const PathTraceShaderPolicy sourcePolicy{inlineComputeRoot, trustedSceneParameters, textureFeedbackWave};
                applyPathTraceShaderPolicy(request, sourcePolicy);
                if (!job.standaloneDeferredStage) {
                    if (!visibilityDeferred_ &&
                        shaderProgram == SceneShaderProgram::OpenPBRPathTrace &&
                        job.permutation == PathTracePermutation::Base &&
                        cacheMode_ == kScenePathTraceCacheModeOff &&
                        !exportGuides &&
                        !specializationConstants.empty()) {
                        // When neither SHaRC nor DLSS-RR guides are active on this pass, drop
                        // the four-way cache/guide specialization wrapper so Slang eliminates
                        // dead guide and SHaRC IR before Vulkan PSO compilation.
                        std::erase_if(request.defines, [](const auto& entry) {
                            return entry.first == "SHARC_QUERY" ||
                                entry.first == "METALLIC_PT_CACHE_QUERY_SPECIALIZATION" ||
                                entry.first == "METALLIC_PT_GUIDE_SPECIALIZATION";
                        });
                        specializationConstants = {};
                    }
                    const bool jobHasCustomMaterials = !job.overrideMaterialInclude.empty() || shaderOptions.customMaterials;
                    const auto hasDefine = [&](std::string_view key) {
                        return std::any_of(request.defines.begin(), request.defines.end(),
                            [&](const auto& entry) { return entry.first == key; });
                    };
                    if (jobHasCustomMaterials && !hasOpenPBRCustomLayersDefine &&
                        valuePrograms->openPBRValueProgramCount() == 0 &&
                        !hasDefine("METALLIC_OPENPBR_CUSTOM_LAYERS")) {
                        request.defines.emplace_back("METALLIC_OPENPBR_CUSTOM_LAYERS", "0");
                    }
                    if (!visibilityDeferred_ && !sceneHasFiber && !hasDefine("METALLIC_SCENE_HAS_FIBER")) {
                        request.defines.emplace_back("METALLIC_SCENE_HAS_FIBER", "0");
                    }
                    if (groomRayTracing) {
                        if (!hasDefine("METALLIC_GROOM_RAY_TRACING")) {
                            request.defines.emplace_back("METALLIC_GROOM_RAY_TRACING", "1");
                        }
                        if (!hasDefine("METALLIC_GROOM_SEGMENTS_OFFSET")) {
                            request.defines.emplace_back("METALLIC_GROOM_SEGMENTS_OFFSET",
                                wavefrontPathTrace ? "440" : "416");
                        }
                        if (!hasDefine("METALLIC_GROOM_MATERIALS_OFFSET")) {
                            request.defines.emplace_back("METALLIC_GROOM_MATERIALS_OFFSET",
                                wavefrontPathTrace ? "444" : "420");
                        }
                    }
                    if (!visibilityDeferred_ && useOpenPBR && !rayPipeline && !sceneHasAlphaCoverage && !groomRayTracing &&
                        !hasDefine("METALLIC_SCENE_NO_ALPHA_COVERAGE")) {
                        request.defines.emplace_back("METALLIC_SCENE_NO_ALPHA_COVERAGE", "1");
                    }
                    if (!visibilityDeferred_ && useOpenPBR && !rayPipeline && sceneStrictlyOpaque) {
                        if (!hasDefine("METALLIC_SCENE_STRICT_OPAQUE_SHADOWS")) {
                            request.defines.emplace_back("METALLIC_SCENE_STRICT_OPAQUE_SHADOWS", "1");
                        }
                        if (!hasDefine("METALLIC_PT_OPAQUE_ONLY")) {
                            request.defines.emplace_back("METALLIC_PT_OPAQUE_ONLY", "1");
                        }
                    }
                    if (!physicalAtmosphere && !hasDefine("METALLIC_PHYSICAL_ATMOSPHERE")) {
                        request.defines.emplace_back("METALLIC_PHYSICAL_ATMOSPHERE", "0");
                    }
                }
                const ShaderRequestView source(request);
                std::string debugName;
                if (job.wavefrontStage.has_value()) {
                    switch (*job.wavefrontStage) {
                    case OpenPBRWavefrontStage::Primary: debugName = "ScenePathTracePass.WavefrontPrimary"; break;
                    case OpenPBRWavefrontStage::Intersect: debugName = "ScenePathTracePass.WavefrontIntersect"; break;
                    case OpenPBRWavefrontStage::ShadeOpaque:
                        debugName = std::string("ScenePathTracePass.WavefrontShadeOpaque.") + toString(job.permutation); break;
                    case OpenPBRWavefrontStage::ShadeComplex:
                        debugName = std::string("ScenePathTracePass.WavefrontShadeComplex.") + toString(job.permutation); break;
                    }
                } else if (job.standaloneDeferredStage) {
                    debugName = std::string("ScenePathTracePass.") + job.overrideEntry;
                } else {
                    debugName = std::string("ScenePathTracePass.") + toString(job.permutation);
                }
                job.result = compileMaterialExecutable(*context.device,
                    source.desc(),
                    {.pushConstantSize = sizeof(ScenePathTracePush), .bindings = *job.bindings,
                        .debugName = debugName.c_str(),
                        .requiresRayQuery = !visibilityDeferred_,
                        .resourceParameterSize = pathDiagnosticsEnabled() ? sizeof(ScenePathDiagnosticResourceParameters) :
                            wavefrontPathTrace ? sizeof(SceneWavefrontResourceParameters) :
                            splitPrimaryGuides ? sizeof(ScenePrimarySplitResourceParameters) :
                            groomRayTracing ? sizeof(SceneGroomResourceParameters) :
                            realtime_ ? sizeof(SceneRealtimeResourceParameters) : sizeof(SceneResourceParameters),
                        .specializationConstants = specializationConstants,
                        .rootTransport = sourcePolicy.rootTransport()},
                    *job.target, job.artifact, job.diagnostics,
                    {.definitionHash = useOpenPBR ? findMaterialProgram(job.definition)->key.definitionHash : 0,
                        .qualityProfile = visibilityDeferred_ && shaderOptions.deferredFloat16 ? 1u : 0u});
            };

            const size_t hardwareThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
            const size_t workerCount = std::min<size_t>(pendingJobs.size(), std::clamp<size_t>(hardwareThreads, 1, 8));
            if (workerCount > 1) {
                std::atomic<size_t> nextJob{0};
                std::vector<std::jthread> workers;
                workers.reserve(workerCount);
                for (size_t worker = 0; worker < workerCount; ++worker) {
                    workers.emplace_back([&] {
                        for (;;) {
                            const size_t idx = nextJob.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= pendingJobs.size()) { return; }
                            runJob(pendingJobs[idx]);
                        }
                    });
                }
            } else {
                for (auto& job : pendingJobs) { runJob(job); }
            }

            for (auto& job : pendingJobs) {
                if (!job.diagnostics.empty()) { log += job.diagnostics + '\n'; }
                if (!job.result) {
                    if (splitPrimaryGuides || wavefrontPathTrace || inlineComputeRoot || pathDiagnosticsEnabled() || exportLumenReceivers || exportSubsurfaceBuffers) {
                        clearPrograms();
                        compiledShaderKey_.clear();
                        return job.result;
                    }
                    if (job.isBaseJob && !context.shaderReload) {
                        clearPrograms();
                        log += "Initial material compilation failed; displaying the error material.\n";
                        std::string errorLog;
                        auto fallback = initializeMaterialErrorProgram(*context.device, errorProgram_, errorEncoder_, errorLog);
                        if (!fallback) { log += errorLog; return fallback; }
                        return {};
                    }
                    return job.result;
                }
                if (job.closureProgramKey != 0) {
                    closureProgramCache_[job.closureProgramKey] = {*job.target, job.artifact};
                }
                const auto artifact = std::move(job.artifact);
                registerMaterialExecutable(job.target, artifact);
                if (job.isBaseJob && aliasClassifiedTransmissionFromBase) {
                    classifiedPrograms_[4] = *job.target;
                    registerMaterialExecutable(&classifiedPrograms_[4], artifact);
                }
            }
        }

        if (errorProgram_.valid()) { return {}; }
        if (splitPrimaryGuides && !primaryGuidesProgram_.valid()) {
            const SlangMacroDefine defines[] = {{"METALLIC_PT_SINGLE_SAMPLE", "1"}};
            auto request = makeOpenPBRPrimarySplitShaderRequest(shaderOptions, defines, true);
            const PathTraceShaderPolicy sourcePolicy{inlineComputeRoot, trustedSceneParameters, textureFeedbackWave};
            applyPathTraceShaderPolicy(request, sourcePolicy);
            const ShaderRequestView source(request);
            std::shared_ptr<const MaterialExecutableArtifact> artifact;
            std::string diagnostics;
            result = compileMaterialExecutable(*context.device, source.desc(),
                {.pushConstantSize = sizeof(ScenePathTracePush), .bindings = baseBindings,
                    .debugName = "ScenePathTracePass.PrimaryGuides",
                    .resourceParameterSize = sizeof(ScenePrimarySplitResourceParameters),
                    .rootTransport = sourcePolicy.rootTransport()},
                primaryGuidesProgram_, artifact, diagnostics,
                {.definitionHash = findMaterialProgram(MaterialProgramId::OpenPBRComposite)->key.definitionHash});
            if (!diagnostics.empty()) { log += diagnostics + '\n'; }
            if (!result) {
                clearPrograms();
                compiledShaderKey_.clear();
                return result;
            }
            registerMaterialExecutable(&primaryGuidesProgram_, std::move(artifact));
        }

        if (cacheMode_ == kScenePathTraceCacheModeSharc) {

            // SHaRC maintenance programs (clear + resolve).
            auto compileMaintenance =
                [&](SceneShaderProgram program, ComputeKernel& outProgram) -> Result<> {
                const auto request = makeSceneShaderRequest(program, shaderOptions);
                const ShaderRequestView source(request);
                const char* entryPointName = request.entry.c_str();
                ShaderCompileResult maintenanceCompile;
                Result<> maintenanceResult = ShaderRegistry::instance().getShader(source.desc(), maintenanceCompile.diagnostics).transform([&](auto value) { maintenanceCompile = std::move(value); });
                if (!maintenanceResult) {
                    log += "compileSlangShaderToSpirv(";
                    log += kSceneSharcMaintenanceShaderModuleName;
                    log += ".";
                    log += entryPointName;
                    log += ") returned ";
                    log += resultToString(maintenanceResult);
                    if (!maintenanceCompile.diagnostics.empty()) {
                        log += ": ";
                        log += maintenanceCompile.diagnostics;
                    }
                    log += '\n';
                    outProgram.clear();
                    return maintenanceResult;
                }
                std::string programLog;
                const std::string maintenanceDebugName =
                    std::string("ScenePathTracePass.") + entryPointName;
                maintenanceResult = outProgram.initialize(
                    *context.device,
                    ComputeKernelDesc{
                        .spirv = maintenanceCompile.spirv,
                        .parameters = parameterAbi<SharcMaintenanceParams>(kSharcMaintenanceABI, ParameterTransport::InlinePush),
                        .debugName = maintenanceDebugName.c_str(),
                    },
                    programLog);
                if (!programLog.empty()) {
                    if (!log.empty() && log.back() != '\n') {
                        log += '\n';
                    }
                    log += programLog;
                }
                if (!maintenanceResult) {
                    outProgram.clear();
                }
                return maintenanceResult;
            };
            if (!sharcClearProgram_.valid()) {
                result = compileMaintenance(SceneShaderProgram::SharcClear, sharcClearProgram_);
                if (!result) {
                    return result;
                }
            }
            if (!sharcResolveProgram_.valid()) {
                result = compileMaintenance(useOpenPBRBsdf(properties()) ? SceneShaderProgram::OpenPBRSharcResolve : SceneShaderProgram::SharcResolve, sharcResolveProgram_);
                if (!result) {
                    return result;
                }
            }
        }

        compiledShaderKey_ = shaderKey;
        compiledClosureValueKey_ = valuePrograms->key();
        compiledPhysicalAtmosphere_ = physicalAtmosphere;
        compiledSceneHasFiber_ = sceneHasFiber;
        compiledSceneStrictlyOpaque_ = sceneStrictlyOpaque;
        compiledSceneHasAlphaCoverage_ = sceneHasAlphaCoverage;
        compiledGroomRayTracing_ = groomRayTracing;
        compiledSingleSampleGuides_ = singleSampleGuides;
        compiledInlineComputeRoot_ = inlineComputeRoot;
        compiledTrustedSceneParameters_ = trustedSceneParameters;
        compiledTextureFeedbackWaveRequested_ = boolProperty(properties(), "textureFeedbackWave", false);
        compiledSplitPrimaryGuides_ = splitPrimaryGuides;
        compiledWavefrontPathTrace_ = wavefrontPathTrace;
        compiledRayPipeline_ = false;
        compiledVkGltf_ = false;
        compiledSimpleBSDF_ = false;
        compiledInvocationReorder_ = false;
        compiledHalfPrecision_ = boolProperty(properties(), "halfPrecision", true);
        compiledStochasticFiltering_ = boolProperty(properties(), "stochasticTextureFiltering", false);
        compiledTerrainVirtualTexture_ = usesTerrainVirtualTexture();
        compiledTerrainVirtualTextureCompression_ = usesTerrainVirtualTextureCompression();
        compiledMaterialBinning_ = boolProperty(properties(), "materialBinning", true);
        compiledProgramBinning_ = boolProperty(properties(), "programBinning", true);
        compiledExportUpscalerGuides_ = visibilityDeferred_ && boolProperty(properties(), "exportUpscalerGuides", false);
        compiledExportLumenReceivers_ = exportLumenReceivers;
        compiledExportSubsurfaceBuffers_ = exportSubsurfaceBuffers;
        compiledRetainEnvironmentDiffuse_ = retainEnvironmentDiffuse;
        compiledExportLumenPreviousPosition_ = exportLumenPreviousPosition;
        compiledExportLumenSpecular_ = exportLumenSpecular;
        compiledExportLumenDiffuseAlbedo_ = exportLumenDiffuseAlbedo;
        compiledShaderOptions_ = shaderOptions;
        compiledBaseBindings_ = baseBindings;
        return {};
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
        std::string splitLog;
        if (!validateTraversalBackend(context.properties(), splitLog) ||
            rayPipelineEnabled(context.properties()) != compiledRayPipeline_ ||
            useVkGltfBsdf(context.properties()) != compiledVkGltf_ ||
            useSimpleBSDF(context.properties()) != compiledSimpleBSDF_ ||
            boolProperty(context.properties(), "shaderExecutionReorder", false) != compiledInvocationReorder_) {
            spdlog::error("ScenePathTracePass traversal backend changed without a valid graph recompile: {}", splitLog);
            return makeError(Error::InvalidArgument);
        }
        if (!validatePrimaryGuideSplit(context.properties(), splitLog)) {
            spdlog::error("{}", splitLog);
            return makeError(Error::Unsupported);
        }
        if (boolProperty(context.properties(), "splitPrimaryGuides", false) != compiledSplitPrimaryGuides_) {
            spdlog::error("ScenePathTracePass splitPrimaryGuides changed without recompiling the graph");
            return makeError(Error::InvalidArgument);
        }
        if (!validateWavefrontPathTrace(context.properties(), splitLog)) {
            spdlog::error("{}", splitLog);
            return makeError(Error::Unsupported);
        }
        if (boolProperty(context.properties(), "wavefrontPathTrace", false) != compiledWavefrontPathTrace_) {
            spdlog::error("ScenePathTracePass wavefrontPathTrace changed without recompiling the graph");
            return makeError(Error::InvalidArgument);
        }
        if (!validateInlineComputeRoot(context.properties(), splitLog)) {
            spdlog::error("{}", splitLog);
            return makeError(Error::Unsupported);
        }
        if (inlineComputeRootEnabled(context.properties()) != compiledInlineComputeRoot_) {
            spdlog::error("ScenePathTracePass inlineComputeRoot changed without recompiling the graph");
            return makeError(Error::InvalidArgument);
        }
        if (!validateTrustedSceneParameters(context.properties(), splitLog)) {
            spdlog::error("{}", splitLog);
            return makeError(Error::Unsupported);
        }
        if (trustedSceneParametersEnabled(context.properties()) != compiledTrustedSceneParameters_) {
            spdlog::error("ScenePathTracePass trustedSceneParameters changed without recompiling the graph");
            return makeError(Error::InvalidArgument);
        }
        if (boolProperty(context.properties(), "textureFeedbackWave", false) != compiledTextureFeedbackWaveRequested_) {
            spdlog::error("ScenePathTracePass textureFeedbackWave changed without recompiling the graph");
            return makeError(Error::InvalidArgument);
        }
        if (errorProgram_.valid()) {
            for (const char* name : {"color", "albedo", "specularAlbedo", "normalRoughness",
                    "motionVectors", "deviceDepth", "linearDepth", "specularHitDistance", "depth"}) {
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

    Result<> executeProfiled(RenderGraphExecutionContext& context, CPUProfileRecorder* profiler)
    {
        CPUProfileScope profile(profiler, "Validate scene and environment");
        std::string syncLog;
        // RenderGraph prepares a single scene generation before recording any pass.
        // StreamerSubsystem publishes geometry, material tables and RTAS together;
        // a pass never resolves an authored path midway through this frame.
        if (sceneResources_.revision() != sceneResourceRevision_) {
            if (!validateMaterialTarget(syncLog)) {
                spdlog::error("{}", syncLog);
                return makeError(Error::Unsupported);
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
        if (diagnosticUsesVisibilityStream()) {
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
        if (!environment.valid()) { return {}; }
        if (!compiledPhysicalAtmosphere_ &&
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
        const bool useOpenPBR = useOpenPBRBsdf(properties());
        const bool exportGuides = exportDenoiserGuides(properties());
        TextureHandle albedo = exportGuides ? context.outputTexture("albedo") : TextureHandle{};
        TextureHandle specularAlbedo = exportGuides ? context.outputTexture("specularAlbedo") : TextureHandle{};
        TextureHandle normalRoughness = exportGuides ? context.outputTexture("normalRoughness") : TextureHandle{};
        TextureHandle motionVectors = exportGuides ? context.outputTexture("motionVectors") : TextureHandle{};
        TextureHandle linearDepth = exportGuides ? context.outputTexture("linearDepth") : TextureHandle{};
        TextureHandle specularHitDistance = exportGuides ? context.outputTexture("specularHitDistance") : TextureHandle{};
        TextureHandle depth = exportGuides ? context.outputTexture("depth") : TextureHandle{};

        uint32_t cacheMode = cacheMode_;
        ComputeKernel* renderProgram = &programs_[static_cast<size_t>(PathTracePermutation::Base)];
        bool wavefrontValid = false;
        if (compiledWavefrontPathTrace_) {
            const size_t wfSlot = cacheMode == kScenePathTraceCacheModeSharc ? 1u : 0u;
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
        cacheMode_ = cacheMode;

        if (!color.valid() ||
            color.view() == nullptr ||
            renderProgram == nullptr ||
            !(compiledWavefrontPathTrace_ ? wavefrontValid : (compiledRayPipeline_ ? rayProgram_.valid() : renderProgram->valid())) ||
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
        if (diagnosticUsesVisibilityStream()) {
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
        const auto streamGeometry = diagnosticUsesVisibilityStream() ? diagnosticStream :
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
        if (environment.atmosphereParametersBuffer != nullptr) {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.atmosphereParameters), .buffer = environment.atmosphereParametersBuffer});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.transmittance), .textureViews = {atmosphereTransmittanceViews, 1}});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.multiScattering), .textureViews = {atmosphereMultiScatteringViews, 1}});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.skyView), .textureViews = {atmosphereSkyViews, 1}});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.aerialPerspective),
                .buffer = cameraView ? cameraAerial : environment.aerialPerspectiveBuffer});
            if (cameraAerial && cameraAerialVolumeView) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, cameraAerialVolume),
                    .textureView = cameraAerialVolumeView});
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
        if (pathDiagnosticsEnabled()) {
            auto diagnostic = context.outputTexture("pathDiagnostics");
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePathDiagnosticResourceParameters, pathDiagnostics),
                .textureView = diagnostic.view()});
        }
        if (compiledGroomRayTracing_) {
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
            if (compiledWavefrontPathTrace_) {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, groomSegments), .buffer = groomSegBuf});
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, groomMaterials), .buffer = groomMatBuf});
            } else {
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomSegments), .buffer = groomSegBuf});
                bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomMaterials), .buffer = groomMatBuf});
            }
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
        if (sceneResources_.materialBinding()->strictlyOpaqueShadows() && !compiledGroomRayTracing_) {
            push.deferredSettings |= kScenePathTraceStrictOpaqueShadows;
        }
        MaterialBinningResult materialBins;
        std::array<ScreenSpaceShadowResult, 2> shadows;
        bool virtualShadowsBound = false;
        bool legacyShadowParametersZero = false;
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
            if (boolProperty(context.properties(), "exportUpscalerGuides", false)) {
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
            if (materialBinningEnabled(context.properties())) {
                CPUProfileScope binningProfile(profiler, "Record material binning");
                auto classificationProfile = context.profileScope("Material classification");
                std::string binningLog;
                const bool sparsePrograms = boolProperty(context.properties(), "programBinning", true);
                if (sparsePrograms) { updateMaterialProgramBins(); }
                // The frame/view/scene checks above bind the matching VBuffer and
                // GPUScene publication, whose producer guarantees valid hit records.
                result = materialBinning_.record(*device_, context.commandBuffer(), {
                    .visibility = visibilityView,
                    .streamRecords = deferredStream->visibleClusterBuffer,
                    .streamGroups = deferredStream->activeGroupBuffer,
                    .instances = deferredViews->instances.buffer, .materials = deferredViews->materials.buffer,
                    .shadingMaterials = sceneResources_.materialBuffer(),
                    .shadingMaterialCount = static_cast<uint32_t>(sceneResources_.materialGeneration()->parameters().size()),
                    .width = push.width, .height = push.height,
                    .materialProgramBins = sparsePrograms ? std::span<const uint32_t>(materialInstanceProgramBins_) : std::span<const uint32_t>{},
                    .programBinCount = sparsePrograms ? uint32_t(materialProgramBins_.size()) : 0u,
                    .trustVisibilityHits = true},
                    binningLog).transform([&](auto value) { materialBins = std::move(value); });
                if (!result) { spdlog::error("Material binning: {}", binningLog); return result; }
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
        if (cacheMode == kScenePathTraceCacheModeSharc) {
            result = executeSharcFrame(
                context,
                push,
                viewConstants,
                bindings,
                *renderProgram,
                programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)]);
            if (!result) {
                return result;
            }
        } else if (compiledWavefrontPathTrace_) {
            auto wfBuffers = acquireWavefrontBuffers(context.commandBuffer(), context.width(), context.height());
            if (!wfBuffers) { return makeError(wfBuffers.error()); }
            auto resources = stageResources(context, push);
            std::vector<RenderGraphStage> stages;
            std::vector<std::vector<RenderGraphStageUse>> stageUsesStorage;
            std::array<std::vector<ComputeDispatchBinding>, 2> wfPrimaryBindings;
            std::array<std::vector<ComputeDispatchBinding>, 2> wfBindings;
            result = appendWavefrontStages(context, push, bindings, bindings,
                wavefrontShadeOpaquePrograms_[0], wavefrontShadeComplexPrograms_[0],
                **wfBuffers, resources, stages, stageUsesStorage, wfPrimaryBindings, wfBindings, profiler);
            if (!result) { return result; }
            result = context.executeStages(stages, resources.buffers, resources.textures);
            if (!result) { return result; }
        } else if (compiledSplitPrimaryGuides_) {
            auto primaryHits = acquirePrimaryHitsBuffer(context.commandBuffer(), context.width(), context.height());
            if (!primaryHits) { return makeError(primaryHits.error()); }
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePrimarySplitResourceParameters, primaryHits),
                .buffer = *primaryHits});

            auto resources = stageResources(context, push);
            std::vector<RenderGraphStage> stages;
            std::vector<RenderGraphStageUse> primaryUses;
            std::vector<RenderGraphStageUse> continuationUses;
            result = appendSplitPrimaryStages(context, push, bindings, bindings, *renderProgram, *primaryHits,
                resources, stages, primaryUses, continuationUses, profiler);
            if (!result) { return result; }
            result = context.executeStages(stages, resources.buffers, resources.textures);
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
            if (materialBins.arguments != nullptr) {
                const std::array buffers{materialBins.bins, materialBins.tiles, materialBins.arguments};
                const std::array names{"materialBins", "materialTiles", "materialArguments"};
                for (size_t i = 0; i < buffers.size(); ++i) {
                    result = importBuffer(resources, names[i], buffers[i]);
                    if (!result) { return result; }
                    resources.uses.push_back({names[i], i == 2 ? RenderGraphResourceAccess::BufferIndirectRead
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
            std::array<RenderGraphStage, 10> stages{};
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
            const bool hasFastPathPrograms = terrainFastPathProgram_.valid() ||
                std::any_of(fastPathClassifiedPrograms_.begin(), fastPathClassifiedPrograms_.end(),
                    [](const ComputeKernel& program) { return program.valid(); });
            if (visibilityDeferred_ && hasFastPathPrograms && materialBins.arguments != nullptr && !hasValuePrograms() &&
                !pathDiagnosticsEnabled() &&
                push.debugView == kScenePathTraceDebugViewFinal && push.debugFlags == 0u &&
                decalBuffers_[0] == nullptr &&
                lightGrid != nullptr && lightGrid->params.counts[3] == 0u &&
                virtualShadowsBound && legacyShadowParametersZero &&
                viewConstants.current.upProjection[3] <= 0.5f &&
                environment.atmosphereParametersBuffer != nullptr &&
                environment.source == environment::EnvironmentSource::PhysicalAtmosphere &&
                cameraAerial != nullptr && cameraAerialVolumeView != nullptr &&
                (!compiledTerrainVirtualTexture_ || (terrainVT != nullptr && (terrainVT->initialized || terrainUpdate.has_value())))) {
                const auto worldEnv = resolveWorldEnvironment(lightScene, context.world());
                const std::array<double, 3> observer{viewConstants.current.eye[0], viewConstants.current.eye[1], viewConstants.current.eye[2]};
                const GPUAtmosphereParameters atmos = buildGPUAtmosphereParameters(worldEnv, observer);
                useFastPath = deferredAtmosphereFastPathCoversScene(atmos, sceneResources_.bounds(),
                    environment.cloudShadowView != nullptr);
                if (useFastPath && terrainFastPathProgram_.valid()) {
                    const auto generation = sceneResources_.materialGeneration();
                    useTerrainOnlyFastPath = generation != nullptr &&
                        allMaterialsTerrainOnly(generation->parameters());
                }
            }
            const uint32_t fastPathMode = useTerrainOnlyFastPath ? 2u : (useFastPath ? 1u : 0u);
            if (fastPathMode != lastDeferredFastPathMode_) {
                lastDeferredFastPathMode_ = fastPathMode;
                spdlog::info("[ScenePathTracePass] Deferred fast-path specialization active={} terrainOnly={}",
                    useFastPath, useTerrainOnlyFastPath);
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
                        if (compiledRayPipeline_) {
                            return dispatchResources(rayProgram_, rayEncoder_, RayTracingDispatchDesc{
                                .commandBuffer = &commands, .bindings = bindings,
                                .pushData = &push, .pushDataSize = sizeof(push),
                                .width = context.width(), .height = context.height(), .depth = 1,
                                .profiler = profiler,
                            });
                        }
                        if (materialBins.arguments != nullptr) {
                            // Mixed tiles carry disjoint masks. Permutations share one immutable
                            // descriptor table, avoiding repeated scene texture writes per class.
                            std::vector<ScenePathTracePush> binPushes(materialBins.binCount);
                            std::vector<ComputeIndirectDispatch> dispatches(materialBins.binCount);
                            const bool sparsePrograms = boolProperty(context.properties(), "programBinning", true);
                            for (uint32_t slot = 0; slot < materialBins.binCount; ++slot) {
                                const uint32_t bin = sparsePrograms ? materialClosureClassification_.programOrder[slot] : slot;
                                binPushes[bin] = push;
                                binPushes[bin].deferredSettings = (push.deferredSettings & 0xffff0000u) | bin;
                                ComputeKernel* executable = sparsePrograms
                                    ? materialProgramBins_[bin].program
                                    : bin < classifiedPrograms_.size() ? &classifiedPrograms_[bin] : renderProgram;
                                if (useFastPath) {
                                    if (useTerrainOnlyFastPath && executable == &classifiedPrograms_[1] &&
                                        terrainFastPathProgram_.valid()) {
                                        executable = &terrainFastPathProgram_;
                                    } else {
                                        for (uint32_t cls = 1; cls < classifiedPrograms_.size(); ++cls) {
                                            if (executable == &classifiedPrograms_[cls] && fastPathClassifiedPrograms_[cls - 1].valid()) {
                                                executable = &fastPathClassifiedPrograms_[cls - 1];
                                                break;
                                            }
                                        }
                                    }
                                }
                                dispatches[slot] = {.pushData = &binPushes[bin], .argumentOffset = uint64_t(bin) * 12,
                                    .kernel = executable, .encoder = &encoderFor(*executable)};
                            }
                            return dispatchResources(*renderProgram, encoderFor(*renderProgram), {
                                .commandBuffer = &commands,
                                .bindings = bindings,
                                .pushDataSize = sizeof(push),
                                .indirectArguments = materialBins.arguments,
                                .profiler = profiler,
                            }, dispatches);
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
                    }, compiledRayPipeline_ ? RenderGraphPassKind::RayTracing : RenderGraphPassKind::Compute};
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
                if (visibilityDeferred_ && aerialCompositeProgram_.valid() &&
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

        previousCamera_ = currentCamera;
        previousCameraWidth_ = context.width();
        previousCameraHeight_ = context.height();
        hasPreviousCamera_ = true;
        return {};
    }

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

    Result<> compileTerrainVirtualTextureBake(std::string& log)
    {
        const bool compress = usesTerrainVirtualTextureCompression();
        if (compress && !device_->capabilities().textureCompressionBC) {
            log += "Terrain VT compression requires Vulkan textureCompressionBC\n";
            return makeError(Error::Unsupported);
        }
        auto request = makeSceneShaderRequest(SceneShaderProgram::Deferred, {});
        request.module = "Features/VisibilityBuffer/TerrainVirtualTextureBake";
        request.entry = "terrainVirtualTextureBakeMain";
        if (compress) { request.defines.emplace_back("METALLIC_TERRAIN_VT_BC", "1"); }
        auto shader = ShaderRegistry::instance().getShader(ShaderRequestView(request).desc(), log);
        if (!shader) { return makeError(shader.error()); }
        using Kind = ComputeResourceBindingKind;
        std::vector<ComputeResourceBindingDesc> bindings{
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials), .kind = Kind::StorageBuffer},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler), .kind = Kind::Sampler},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures), .kind = Kind::SampledImage,
                .descriptorCount = sceneResources_.materialTextureCount()},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .kind = Kind::StorageBuffer},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTTable), .kind = Kind::StorageBuffer},
            ComputeResourceBindingDesc{.binding = METALLIC_DATA_MEMBER(SceneRealtimeResourceParameters, terrainVTHeightfield),
                .kind = Kind::DataBuffer, .dataStride = 16, .dataAlignment = 16},
        };
        if (compress) {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTColorBlocks), .kind = Kind::StorageBuffer});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTNormalRoughnessBlocks), .kind = Kind::StorageBuffer});
        } else {
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTColorWrite), .kind = Kind::StorageImage});
            bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTNormalRoughnessWrite), .kind = Kind::StorageImage});
        }
        terrainVT_.reset();
        return initializeResourceKernel(*device_, ResourceComputeKernelDesc{.spirv = shader->spirv,
            .pushConstantSize = sizeof(ScenePathTracePush), .bindings = bindings, .debugName = "Terrain VT page update",
            .requiresRayQuery = false, .resourceParameterSize = sizeof(SceneRealtimeResourceParameters)},
            terrainVTBakeKernel_, terrainVTBakeEncoder_, log);
    }

    Result<> compileTerrainVirtualTextureFeedback(std::string& log)
    {
        const ShaderRequest request{
            .module = "Features/VisibilityBuffer/TerrainVirtualTextureFeedback",
            .entry = "terrainVirtualTextureFeedbackCompactMain",
        };
        auto shader = ShaderRegistry::instance().getShader(ShaderRequestView(request).desc(), log);
        if (!shader) { return makeError(shader.error()); }
        const std::array bindings{
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedback),
                .kind = ComputeResourceBindingKind::StorageBuffer},
            ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedbackReadback),
                .kind = ComputeResourceBindingKind::StorageBuffer},
        };
        return initializeResourceKernel(*device_, {.spirv = shader->spirv, .bindings = bindings,
            .debugName = "Terrain VT feedback compaction", .requiresRayQuery = false,
            .resourceParameterSize = sizeof(SceneRealtimeResourceParameters)},
            terrainVTFeedbackKernel_, terrainVTFeedbackEncoder_, log);
    }

    Result<> recordTerrainVirtualTextureFeedback(CommandBuffer& commands, TerrainVirtualTextureCache& cache,
        TerrainVirtualTextureCache::FeedbackSlot& slot, const GPUCompletionPoint& completion, uint64_t frame)
    {
        const BufferBarrierDesc countersReady{.buffer = cache.feedback.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
        auto result = commands.synchronize({.buffers = {&countersReady, 1}});
        if (!result) { return result; }
        const std::array bindings{
            ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedback),
                .buffer = cache.feedback.get()},
            ComputeDispatchBinding{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedbackReadback),
                .buffer = slot.readback.get()},
        };
        commands.beginDebugLabel({.name = "Terrain VT feedback compaction"});
        result = dispatchResources(terrainVTFeedbackKernel_, terrainVTFeedbackEncoder_, {
            .commandBuffer = &commands, .bindings = bindings,
        });
        commands.endDebugLabel();
        if (!result) { return result; }
        const BufferBarrierDesc hostReady{.buffer = slot.readback.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::Host, AccessBits::HostRead}};
        result = commands.synchronize({.buffers = {&hostReady, 1}});
        if (!result) { return result; }

        // The parent frame can accept a prefix even if the epilogue fails.
        auto submission = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
        result = commands.addSubmissionTransaction(submission);
        if (!result) { return result; }
        slot.completion = completion;
        slot.frame = frame;
        slot.submission = std::move(submission);
        spdlog::debug("[Terrain VT] feedback tail frame={}", frame);
        return {};
    }

    Result<std::shared_ptr<TerrainVirtualTextureCache>> acquireTerrainVirtualTexture(const scene::Scene& scene,
        const ScenePathTracePush& push)
    {
        if (terrainVT_ && terrainVT_->sceneIdentity == scene.resourceIdentity() &&
            terrainVT_->materialRevision == scene.materialRevision() &&
            terrainVT_->textureRevision == sceneResources_.materialTexturePublicationRevision() &&
            terrainVTBitangentFlip_ == push.bitangentFlip) { return terrainVT_; }

        const auto& materials = scene.materials();
        const auto source = std::ranges::find_if(materials, [](const auto& material) { return bool(material.terrainLayers); });
        if (source == materials.end() || std::ranges::any_of(materials, [&](const auto& material) {
                return material.terrainLayers && *material.terrainLayers != *source->terrainLayers;
            })) { return std::shared_ptr<TerrainVirtualTextureCache>{}; }
        const auto materialIndex = static_cast<uint32_t>(source - materials.begin());
        const auto generation = sceneResources_.materialGeneration();
        if (materialIndex >= generation->parameters().size() ||
            generation->parameters()[materialIndex].terrainLayerBinding[0] == 0) {
            return std::shared_ptr<TerrainVirtualTextureCache>{};
        }

        const auto path = properties().value("terrainVTHeightfield", std::string{});
        std::string error;
        auto heightfield = scene::TerrainHeightField::load(path, error);
        if (!heightfield) {
            spdlog::error("[Terrain VT] {}", error);
            return makeError(Error::InvalidArgument);
        }
        auto cache = std::make_shared<TerrainVirtualTextureCache>();
        auto result = initializeTerrainVirtualTexture(*device_, *heightfield, materialIndex,
            compiledTerrainVirtualTextureCompression_, *cache);
        if (!result) { return makeError(result.error()); }
        cache->sceneIdentity = scene.resourceIdentity();
        cache->materialRevision = scene.materialRevision();
        cache->textureRevision = sceneResources_.materialTexturePublicationRevision();
        terrainVTBitangentFlip_ = push.bitangentFlip;
        terrainVT_ = cache;
        spdlog::info("[Terrain VT] Allocated {} physical slots for {} virtual pages, source material {} ({})",
            TerrainVirtualTextureCache::kPageCount, TerrainVirtualTextureCache::kVirtualPageCount, materialIndex,
            compiledTerrainVirtualTextureCompression_ ? "BC1 + BC3" : "RGBA16F");
        return cache;
    }

    Result<> prepareDecals(const scene::Scene& scene, const ViewConstants& viewConstants, uint32_t width, uint32_t height,
        bool fullScan, CPUProfileRecorder* profiler)
    {
        if (scene.decals().empty()) {
            decalViewKey_.reset();
            decalBuffers_ = {};
            return {};
        }
        const DecalViewKey key{cameraSnapshotFromView(viewConstants.current), scene.resourceIdentity(), scene.decalRevision(),
            sceneResources_.revision(), width, height, viewConstants.frame[2] != 0u, fullScan};
        if (decalViewKey_ == key) { return {}; }

        CPUProfileScope buildProfile(profiler, "Build decal candidates");
        const auto view = buildRealtimeDecalView(scene.decals(), viewConstants, sceneResources_, fullScan);
        buildProfile.end();
        std::vector<uint32_t> receiverMasks;
        if (!view.records.empty() && std::ranges::any_of(scene.materials(),
                [](const scene::RenderMaterial& material) { return material.decalReceiverMask != 1u; })) {
            receiverMasks.reserve(scene.materials().size());
            for (const auto& material : scene.materials()) { receiverMasks.push_back(material.decalReceiverMask); }
        }
        const std::array data{std::as_bytes(std::span(view.records)), std::as_bytes(std::span(view.tileRanges)),
            std::as_bytes(std::span(view.tileIndices)), std::as_bytes(std::span(view.materials)),
            std::as_bytes(std::span(receiverMasks))};
        const std::array strides{sizeof(view.records.front()), sizeof(view.tileRanges.front()), sizeof(uint32_t),
            sizeof(view.materials.front()), sizeof(uint32_t)};
        decltype(decalBuffers_) buffers;
        for (size_t i = 0; i < data.size(); ++i) {
            if (data[i].empty()) { continue; }
            auto buffer = device_->createBuffer({.size = data[i].size(), .structureStride = uint32_t(strides[i]),
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
            if (!buffer) { return makeError(buffer.error()); }
            void* mapped = (*buffer)->map();
            if (!mapped) { return makeError(Error::Failure); }
            std::memcpy(mapped, data[i].data(), data[i].size());
            (*buffer)->flush();
            (*buffer)->unmap();
            buffers[i] = std::move(*buffer);
        }
        // Recorded frames retain their buffer allocations through the stage and resource encoder.
        decalBuffers_ = std::move(buffers);
        decalViewKey_ = key;
        return {};
    }

    Result<const ClusterLightGridSnapshot*> buildRayQueryLightGrid(RenderGraphExecutionContext& context,
        const scene::Scene& scene, const scene::LightingSettings& lighting, const ViewConstants& viewConstants,
        uint32_t width, uint32_t height)
    {
        const auto rectLights = buildRectLightRecords(lighting.rectLights);
        if (!rectLights) { return makeError(rectLights.error()); }
        // This pass owns its camera and source. Its view has no geometry DrawSet.
        rayLightScene_.syncLights(scene.lights(), lighting.lights);
        if (!rayLightView_.valid()) { rayLightView_ = rayLightScene_.createView(); }
        const ViewCameraConstants& cam = viewConstants.current;
        const ClusterLightGridDesc desc{
            .width = width,
            .height = height,
            .eye = {cam.eye[0], cam.eye[1], cam.eye[2]},
            .center = {cam.center[0], cam.center[1], cam.center[2]},
            .up = {cam.upProjection[0], cam.upProjection[1], cam.upProjection[2]},
            .aspect = cam.viewport[0],
            .fovRadians = cam.viewport[3],
            .zNear = cam.clipOrtho[0],
            .zFar = cam.clipOrtho[1],
            .orthoHeight = cam.upProjection[3] > 0.5f ? cam.clipOrtho[2] : 0.0f,
            .jitterGuardPixels = viewConstants.frame[2] != 0u ? 1.0f : 0.0f,
        };
        const float guardX = 1.0f + 2.0f * desc.jitterGuardPixels / desc.width;
        const float guardY = 1.0f + 2.0f * desc.jitterGuardPixels / desc.height;
        if (!rayLightScene_.prepareView(rayLightView_, 0, {
            .width = desc.width, .height = desc.height,
            .lightFrustumPlanes = gpuSceneLightFrustumPlanes(desc.eye, desc.center, desc.up,
                desc.aspect * guardX / guardY, 2.0f * std::atan(std::tan(desc.fovRadians * 0.5f) * guardY),
                desc.zNear, desc.zFar, desc.orthoHeight * guardY)})) {
            return makeError(Error::Failure);
        }
        std::string log;
        auto result = rayLightGrid_.record(*device_, context.commandBuffer(), *context.subsystems(),
            rayLightScene_, rayLightView_, 0, desc, log, *rectLights);
        if (!result) {
            spdlog::error("[SceneRealtimeLightingPass] {}", log);
            return makeError(result.error());
        }
        return rayLightGrid_.snapshot(rayLightScene_);
    }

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

    bool validateInlineComputeRoot(const RenderGraphProperties& properties, std::string& log) const
    {
        if (inlineComputeRootEnabled(properties) && !supportsInlineComputeRoot(properties)) {
            log += "inlineComputeRoot requires the compute path tracer or visibility-buffer Deferred\n";
            return false;
        }
        return true;
    }

    bool trustedSceneParametersEnabled(const RenderGraphProperties& properties) const
    {
        return boolProperty(properties, "trustedSceneParameters",
            !properties.contains("diagnosticPixels") &&
                supportsInlineComputeRoot(properties) && inlineComputeRootEnabled(properties));
    }

    bool validateTrustedSceneParameters(const RenderGraphProperties& properties, std::string& log) const
    {
        if (trustedSceneParametersEnabled(properties) &&
            (properties.contains("diagnosticPixels") ||
                !supportsInlineComputeRoot(properties) || !inlineComputeRootEnabled(properties))) {
            log += "trustedSceneParameters requires inlineComputeRoot on the compute path tracer or visibility-buffer Deferred without path diagnostics\n";
            return false;
        }
        return true;
    }

    bool validatePrimaryGuideSplit(const RenderGraphProperties& properties, std::string& log) const
    {
        if (!boolProperty(properties, "splitPrimaryGuides", false)) { return true; }
        const std::string cacheMode = stringProperty(properties, "cacheMode", "sharc");
        if (realtime_ || visibilityDeferred_ || !useOpenPBRBsdf(properties) ||
            !exportDenoiserGuides(properties) ||
            uintProperty(properties, "samples", kDefaultPathTraceSamples, 1, kMaxPathTraceSamples) != 1 ||
            (cacheMode != "off" && cacheMode != "sharc")) {
            log += "splitPrimaryGuides requires OpenPBR path tracing, exportDenoiserGuides=true, samples=1 and cacheMode=off|sharc\n";
            return false;
        }
        return true;
    }

    bool validateWavefrontPathTrace(const RenderGraphProperties& properties, std::string& log) const
    {
        if (!boolProperty(properties, "wavefrontPathTrace", false)) { return true; }
        const std::string cacheMode = stringProperty(properties, "cacheMode", "sharc");
        if (realtime_ || visibilityDeferred_ || !useOpenPBRBsdf(properties) ||
            !exportDenoiserGuides(properties) ||
            boolProperty(properties, "splitPrimaryGuides", false) ||
            uintProperty(properties, "samples", kDefaultPathTraceSamples, 1, kMaxPathTraceSamples) != 1 ||
            (cacheMode != "off" && cacheMode != "sharc")) {
            log += "wavefrontPathTrace requires OpenPBR path tracing, exportDenoiserGuides=true, samples=1, splitPrimaryGuides=false and cacheMode=off|sharc\n";
            return false;
        }
        return true;
    }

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

    void registerMaterialExecutable(ComputeKernel* kernel, std::shared_ptr<const MaterialExecutableArtifact> artifact)
    {
        if (kernel == nullptr || artifact == nullptr) { return; }
        const MaterialProgramKey key = artifact->programKey;
        for (auto& entry : materialExecutables_) {
            if (entry.kernel == kernel) {
                entry.key = key;
                entry.artifact = std::move(artifact);
                return;
            }
        }
        materialExecutables_.push_back({kernel, key, std::move(artifact)});
    }

    const ComputeResourceEncoder& encoderFor(const ComputeKernel& kernel) const
    {
        for (const auto& entry : materialExecutables_) {
            if (entry.kernel == &kernel) { return entry.artifact->encoder; }
        }
        // An unregistered executable fails resource encoding without recording work.
        static const ComputeResourceEncoder invalid;
        return invalid;
    }

    std::vector<std::shared_ptr<Buffer>> deferredFrameInfoPool_;
    std::vector<std::shared_ptr<Buffer>> primaryHitPool_;
    std::unique_ptr<Buffer> primaryHitHeaderInit_;
    std::vector<WavefrontBufferSet> wavefrontBufferPool_;
    std::unique_ptr<Buffer> wavefrontHeaderInit_;
    uint32_t wavefrontHeaderInitStackCapacity_ = 0;
    ComputeKernel shadowedAerialKernel_, shadowedSkyKernel_, skyDispatchKernel_, aerialCacheKernel_;
    std::vector<std::shared_ptr<CameraAtmosphereView>> cameraAtmosphereViews_;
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

    Result<CameraAtmosphereView*> acquireCameraAtmosphereView(CommandBuffer& commands, bool privateAerial)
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

    Result<> dispatchSkyViewGate(CommandBuffer& commands, Buffer* materialBins, Buffer* indirect)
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

    Result<> dispatchAerialCache(CommandBuffer& commands, Buffer* cache, Buffer* faces, uint32_t mask,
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

    Result<> dispatchCameraAtmosphere(CommandBuffer& commands, const EnvironmentLightingSnapshot& environment,
        TextureView* sky, Buffer* aerial, Buffer* faces, uint32_t mask, bool separateViewClouds,
        const BufferSlice& indirect = {}, TextureView* aerialVolume = nullptr)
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
        if (sky) {
            p.dimensions = {Atmosphere::kSkyViewWidth, Atmosphere::kSkyViewHeight, 1u, flags};
            p.output = writer.storageImage(sky);
        } else {
            p.dimensions = {Atmosphere::kAerialSize, Atmosphere::kAerialSize, Atmosphere::kAerialSize, flags};
            p.aerial = writer.bufferSpan(aerial, 16, 16);
            if (aerialVolume) { p.aerialVolume = writer.storageImage(aerialVolume); }
        }
        auto packet = writer.encode(p, kAtmospherePrecomputeABI, ParameterTransport::InlinePush);
        if (!packet) { return makeError(packet.error()); }
        if (indirect.valid()) { return (sky ? shadowedSkyKernel_ : shadowedAerialKernel_).dispatchIndirect(commands, *packet, indirect); }
        return (sky ? shadowedSkyKernel_ : shadowedAerialKernel_).dispatch(commands, *packet,
            (p.dimensions[0] + 7u) / 8u, (p.dimensions[1] + 7u) / 8u, p.dimensions[2]);
    }

    struct StageResources {
        std::vector<RenderGraphStageUse> uses;
        std::vector<RenderGraphTextureImport> textures;
        std::vector<RenderGraphBufferImport> buffers;
    };

    StageResources stageResources(RenderGraphExecutionContext& context, const ScenePathTracePush& push) const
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
            if (boolProperty(context.properties(), "exportUpscalerGuides", false)) {
                resources.uses.push_back({"output.motionVectors", Access::TextureStorageWrite});
                resources.uses.push_back({"deviceDepth", Access::TextureStorageWrite});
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
        }
        if (exportDenoiserGuides(context.properties())) {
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

    static Result<> importBuffer(StageResources& resources, std::string_view name, Buffer* buffer)
    {
        if (!buffer) { return makeError(Error::InvalidArgument); }
        auto slice = buffer->slice({0, buffer->desc().size});
        if (!slice) { return makeError(slice.error()); }
        resources.buffers.push_back({name, *slice});
        return {};
    }

    Result<Buffer*> acquirePrimaryHitsBuffer(CommandBuffer& commands, uint32_t width, uint32_t height)
    {
        const uint64_t pixels = uint64_t(width) * height;
        if (pixels == 0 || pixels > (std::numeric_limits<uint32_t>::max() - kOpenPBRPrimaryHitHeaderBytes) / kOpenPBRPrimaryHitStride) {
            return makeError(Error::InvalidArgument);
        }
        if (!primaryHitHeaderInit_) {
            std::unique_ptr<Buffer> header;
            auto created = device_->createBuffer(BufferDesc{
                .size = kOpenPBRPrimaryHitHeaderBytes,
                .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
            }).transform([&](auto buffer) { header = std::move(buffer); });
            if (!created || !header) { return makeError(created ? Error::Failure : created.error()); }
            void* mapped = header->map();
            if (!mapped) { return makeError(Error::Failure); }
            const std::array<uint32_t, 4> initialHeader{0u, 1u, 1u, 0u};
            std::memcpy(mapped, initialHeader.data(), sizeof(initialHeader));
            header->flush({0, sizeof(initialHeader)});
            header->unmap();
            primaryHitHeaderInit_ = std::move(header);
        }
        const uint64_t requiredBytes = kOpenPBRPrimaryHitHeaderBytes + pixels * kOpenPBRPrimaryHitStride;
        auto freeSlot = std::find_if(primaryHitPool_.begin(), primaryHitPool_.end(),
            [](const auto& buffer) { return buffer.use_count() == 1; });
        if (freeSlot == primaryHitPool_.end() || (*freeSlot)->desc().size < requiredBytes) {
            std::unique_ptr<Buffer> buffer;
            auto created = device_->createBuffer(BufferDesc{
                .size = requiredBytes,
                .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
            }).transform([&](auto allocated) { buffer = std::move(allocated); });
            if (!created || !buffer) { return makeError(created ? Error::Failure : created.error()); }
            if (freeSlot == primaryHitPool_.end()) {
                primaryHitPool_.emplace_back(std::move(buffer));
                freeSlot = std::prev(primaryHitPool_.end());
            } else {
                *freeSlot = std::shared_ptr<Buffer>(std::move(buffer));
            }
        }
        if (auto retained = commands.retainResource(*freeSlot); !retained) { return makeError(retained.error()); }
        if (auto retained = commands.retainResource(primaryHitHeaderInit_->retainAllocation()); !retained) { return makeError(retained.error()); }
        return freeSlot->get();
    }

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
        CPUProfileRecorder* profiler)
    {
        using Access = RenderGraphResourceAccess;
        auto headerSlice = primaryHitHeaderInit_->slice({0, kOpenPBRPrimaryHitHeaderBytes});
        if (!headerSlice) { return makeError(headerSlice.error()); }
        resources.buffers.push_back({"primaryHitHeaderInit", *headerSlice, Access::BufferTransferRead});
        if (auto result = importBuffer(resources, "primaryHits", primaryHits); !result) { return result; }

        static constexpr std::array resetUses{
            RenderGraphStageUse{"primaryHitHeaderInit", Access::BufferTransferRead},
            RenderGraphStageUse{"primaryHits", Access::BufferTransferWrite},
        };
        primaryUses = {
            {"primaryHits", Access::BufferStorageReadWrite},
            {"output.color", Access::TextureStorageReadWrite},
            {"albedo", Access::TextureStorageWrite},
            {"specularAlbedo", Access::TextureStorageWrite},
            {"normalRoughness", Access::TextureStorageWrite},
            {"motionVectors", Access::TextureStorageWrite},
            {"linearDepth", Access::TextureStorageWrite},
            {"specularHitDistance", Access::TextureStorageWrite},
            {"depth", Access::TextureStorageWrite},
        };
        if (push.enableAccumulation != 0) {
            primaryUses.push_back({"historyCurrent", Access::TextureStorageReadWrite});
            primaryUses.push_back({"historyPrevious", Access::TextureStorageRead});
        }
        continuationUses = resources.uses;
        std::erase_if(continuationUses, [](const RenderGraphStageUse& use) {
            return use.resource == "albedo" || use.resource == "specularAlbedo" ||
                use.resource == "normalRoughness" || use.resource == "motionVectors" ||
                use.resource == "linearDepth" || use.resource == "depth";
        });
        continuationUses.push_back({"primaryHits", Access::BufferIndirectRead});
        continuationUses.push_back({"primaryHits", Access::BufferShaderRead});

        auto dstHeaderSlice = primaryHits->slice({0, kOpenPBRPrimaryHitHeaderBytes});
        if (!dstHeaderSlice) { return makeError(dstHeaderSlice.error()); }
        stages.push_back({"Reset primary hits", resetUses,
            [src = *headerSlice, dst = *dstHeaderSlice](CommandBuffer& commands) {
                return commands.copyBuffer(src, dst);
            }});
        stages.push_back({"Primary guides", primaryUses,
            [this, primaryBindings, &push, width = context.width(), height = context.height(), profiler](CommandBuffer& commands) {
                return dispatchResources(primaryGuidesProgram_, encoderFor(primaryGuidesProgram_), {
                    .commandBuffer = &commands, .bindings = primaryBindings,
                    .pushData = &push, .pushDataSize = sizeof(push),
                    .groupCountX = (width + 7) / 8,
                    .groupCountY = (height + 7) / 8,
                    .groupCountZ = 1, .profiler = profiler,
                });
            }});
        stages.push_back({"Path continuation", continuationUses,
            [this, &continuationProgram, continuationBindings, &push, primaryHits, profiler](CommandBuffer& commands) {
                return dispatchResources(continuationProgram, encoderFor(continuationProgram), {
                    .commandBuffer = &commands, .bindings = continuationBindings,
                    .pushData = &push, .pushDataSize = sizeof(push),
                    .indirectArguments = primaryHits,
                    .indirectOffset = 0, .profiler = profiler,
                });
            }});
        return {};
    }

    Result<WavefrontBufferSet*> acquireWavefrontBuffers(CommandBuffer& commands, uint32_t width, uint32_t height)
    {
        const uint64_t pixels = uint64_t(width) * height;
        if (pixels == 0 || pixels > (std::numeric_limits<uint32_t>::max() - kOpenPBRWavefrontQueueHeaderBytes) / kOpenPBRWavefrontPathStateStride) {
            return makeError(Error::InvalidArgument);
        }
        const uint64_t rayQueueBytes = kOpenPBRWavefrontQueueHeaderBytes + pixels * kOpenPBRWavefrontRayStride;
        const uint64_t hitQueueBytes = kOpenPBRWavefrontQueueHeaderBytes + pixels * kOpenPBRWavefrontHitStride;
        const uint64_t pathStateBytes = pixels * kOpenPBRWavefrontPathStateStride;
        const uint32_t stackCapacity = static_cast<uint32_t>(std::max<uint64_t>(pixels / 4u, 4096u));
        const uint64_t stackBytes = kOpenPBRWavefrontInteriorStackHeaderBytes + uint64_t(stackCapacity) * kOpenPBRWavefrontInteriorStackStride;

        if (!wavefrontHeaderInit_ || wavefrontHeaderInitStackCapacity_ != stackCapacity) {
            std::unique_ptr<Buffer> header;
            auto created = device_->createBuffer(BufferDesc{
                .size = 32,
                .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
            }).transform([&](auto buffer) { header = std::move(buffer); });
            if (!created || !header) { return makeError(created ? Error::Failure : created.error()); }
            void* mapped = header->map();
            if (!mapped) { return makeError(Error::Failure); }
            const std::array<uint32_t, 8> initialHeaders{0u, 1u, 1u, 0u, 0u, stackCapacity, 0u, 0u};
            std::memcpy(mapped, initialHeaders.data(), sizeof(initialHeaders));
            header->flush({0, sizeof(initialHeaders)});
            header->unmap();
            wavefrontHeaderInit_ = std::move(header);
            wavefrontHeaderInitStackCapacity_ = stackCapacity;
        }

        auto freeSlot = std::find_if(wavefrontBufferPool_.begin(), wavefrontBufferPool_.end(),
            [](const WavefrontBufferSet& set) { return set.freeForReuse(); });
        const bool needsAlloc = freeSlot == wavefrontBufferPool_.end() ||
            freeSlot->rayQueues[0]->desc().size < rayQueueBytes ||
            freeSlot->opaqueHits->desc().size < hitQueueBytes ||
            freeSlot->pathStates->desc().size < pathStateBytes ||
            freeSlot->interiorStacks->desc().size < stackBytes;
        if (needsAlloc) {
            auto makeDeviceBuf = [&](uint64_t size, BufferUsageBits usage) -> Result<std::shared_ptr<Buffer>> {
                std::unique_ptr<Buffer> buf;
                auto res = device_->createBuffer(BufferDesc{
                    .size = size, .usage = usage, .memoryLocation = MemoryLocation::Device,
                }).transform([&](auto allocated) { buf = std::move(allocated); });
                if (!res || !buf) { return makeError(res ? Error::Failure : res.error()); }
                return std::shared_ptr<Buffer>(std::move(buf));
            };
            const auto queueUsage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::TransferDestination;
            WavefrontBufferSet set;
            if (auto r = makeDeviceBuf(rayQueueBytes, queueUsage)) { set.rayQueues[0] = std::move(*r); } else { return makeError(r.error()); }
            if (auto r = makeDeviceBuf(rayQueueBytes, queueUsage)) { set.rayQueues[1] = std::move(*r); } else { return makeError(r.error()); }
            if (auto r = makeDeviceBuf(hitQueueBytes, queueUsage)) { set.opaqueHits = std::move(*r); } else { return makeError(r.error()); }
            if (auto r = makeDeviceBuf(hitQueueBytes, queueUsage)) { set.complexHits = std::move(*r); } else { return makeError(r.error()); }
            if (auto r = makeDeviceBuf(pathStateBytes, BufferUsageBits::Storage)) { set.pathStates = std::move(*r); } else { return makeError(r.error()); }
            if (auto r = makeDeviceBuf(stackBytes, BufferUsageBits::Storage | BufferUsageBits::TransferDestination)) { set.interiorStacks = std::move(*r); } else { return makeError(r.error()); }
            set.stackCapacity = stackCapacity;
            if (freeSlot == wavefrontBufferPool_.end()) {
                wavefrontBufferPool_.push_back(std::move(set));
                freeSlot = std::prev(wavefrontBufferPool_.end());
            } else {
                *freeSlot = std::move(set);
            }
        }
        for (auto* ptr : {&freeSlot->rayQueues[0], &freeSlot->rayQueues[1], &freeSlot->opaqueHits,
                          &freeSlot->complexHits, &freeSlot->pathStates, &freeSlot->interiorStacks}) {
            if (auto r = commands.retainResource(*ptr); !r) { return makeError(r.error()); }
        }
        if (auto r = commands.retainResource(wavefrontHeaderInit_->retainAllocation()); !r) { return makeError(r.error()); }
        return &(*freeSlot);
    }

    static void appendWavefrontBindings(std::vector<ComputeDispatchBinding>& dst,
        const WavefrontBufferSet& wf, uint32_t inQueueIndex, uint32_t outQueueIndex)
    {
        dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, rayQueueIn),
            .buffer = wf.rayQueues[inQueueIndex].get()});
        dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, rayQueueOut),
            .buffer = wf.rayQueues[outQueueIndex].get()});
        dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, opaqueHits),
            .buffer = wf.opaqueHits.get()});
        dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, complexHits),
            .buffer = wf.complexHits.get()});
        dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, pathStates),
            .buffer = wf.pathStates.get()});
        dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, interiorStacks),
            .buffer = wf.interiorStacks.get()});
    }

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
        CPUProfileRecorder* profiler)
    {
        using Access = RenderGraphResourceAccess;
        const uint32_t maxDepth = std::clamp(push.maxDepth, 1u, 32u);
        auto queueHeaderSrc = wavefrontHeaderInit_->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
        auto stackHeaderSrc = wavefrontHeaderInit_->slice({16, kOpenPBRWavefrontInteriorStackHeaderBytes});
        if (!queueHeaderSrc || !stackHeaderSrc) { return makeError(Error::InvalidArgument); }

        resources.buffers.push_back({"wfHeaderInit", *wavefrontHeaderInit_->slice({0, 32}), Access::BufferTransferRead});
        if (auto r = importBuffer(resources, "wfRayQueue0", wf.rayQueues[0].get()); !r) { return r; }
        if (auto r = importBuffer(resources, "wfRayQueue1", wf.rayQueues[1].get()); !r) { return r; }
        if (auto r = importBuffer(resources, "wfOpaqueHits", wf.opaqueHits.get()); !r) { return r; }
        if (auto r = importBuffer(resources, "wfComplexHits", wf.complexHits.get()); !r) { return r; }
        if (auto r = importBuffer(resources, "wfPathStates", wf.pathStates.get()); !r) { return r; }
        if (auto r = importBuffer(resources, "wfInteriorStacks", wf.interiorStacks.get()); !r) { return r; }

        // Build parity-0 (in=q1, out=q0) and parity-1 (in=q0, out=q1) binding vectors.
        wfPrimaryBindings[0] = primaryBaseBindings;
        appendWavefrontBindings(wfPrimaryBindings[0], wf, 1u, 0u);
        wfPrimaryBindings[1] = primaryBaseBindings;
        appendWavefrontBindings(wfPrimaryBindings[1], wf, 0u, 1u);
        wfShadeBindings[0] = shadeBaseBindings;
        appendWavefrontBindings(wfShadeBindings[0], wf, 1u, 0u);
        wfShadeBindings[1] = shadeBaseBindings;
        appendWavefrontBindings(wfShadeBindings[1], wf, 0u, 1u);

        // Pre-reserve stageUsesStorage so spans handed to RenderGraphStage never dangle.
        stageUsesStorage.reserve(stageUsesStorage.size() + size_t(maxDepth) * 4u + 4u);
        const auto addUses = [&](std::vector<RenderGraphStageUse> uses) -> std::span<const RenderGraphStageUse> {
            stageUsesStorage.push_back(std::move(uses));
            return stageUsesStorage.back();
        };

        // Base shading uses (everything in resources.uses except primary-only guide textures).
        std::vector<RenderGraphStageUse> baseShadeUses = resources.uses;
        std::erase_if(baseShadeUses, [](const RenderGraphStageUse& use) {
            return use.resource == "albedo" || use.resource == "specularAlbedo" ||
                use.resource == "normalRoughness" || use.resource == "motionVectors" ||
                use.resource == "linearDepth" || use.resource == "depth";
        });

        auto dstRay0Hdr = wf.rayQueues[0]->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
        auto dstRay1Hdr = wf.rayQueues[1]->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
        auto dstOpaqueHdr = wf.opaqueHits->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
        auto dstComplexHdr = wf.complexHits->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
        auto dstStackHdr = wf.interiorStacks->slice({0, kOpenPBRWavefrontInteriorStackHeaderBytes});
        if (!dstRay0Hdr || !dstRay1Hdr || !dstOpaqueHdr || !dstComplexHdr || !dstStackHdr) {
            return makeError(Error::InvalidArgument);
        }

        // Initial reset of all queue headers + interior stack allocator header.
        stages.push_back({"Wavefront reset init",
            addUses({
                {"wfHeaderInit", Access::BufferTransferRead},
                {"wfRayQueue0", Access::BufferTransferWrite},
                {"wfRayQueue1", Access::BufferTransferWrite},
                {"wfOpaqueHits", Access::BufferTransferWrite},
                {"wfComplexHits", Access::BufferTransferWrite},
                {"wfInteriorStacks", Access::BufferTransferWrite},
            }),
            [qSrc = *queueHeaderSrc, sSrc = *stackHeaderSrc,
             r0 = *dstRay0Hdr, r1 = *dstRay1Hdr, op = *dstOpaqueHdr, cx = *dstComplexHdr, st = *dstStackHdr](CommandBuffer& commands) -> Result<> {
                if (auto r = commands.copyBuffer(qSrc, r0); !r) { return r; }
                if (auto r = commands.copyBuffer(qSrc, r1); !r) { return r; }
                if (auto r = commands.copyBuffer(qSrc, op); !r) { return r; }
                if (auto r = commands.copyBuffer(qSrc, cx); !r) { return r; }
                return commands.copyBuffer(sSrc, st);
            }});

        // Bounce 0: Primary guides + sky miss writeout + 2-bin material classification.
        std::vector<RenderGraphStageUse> primaryUses{
            {"wfOpaqueHits", Access::BufferStorageReadWrite},
            {"wfComplexHits", Access::BufferStorageReadWrite},
            {"output.color", Access::TextureStorageReadWrite},
            {"albedo", Access::TextureStorageWrite},
            {"specularAlbedo", Access::TextureStorageWrite},
            {"normalRoughness", Access::TextureStorageWrite},
            {"motionVectors", Access::TextureStorageWrite},
            {"linearDepth", Access::TextureStorageWrite},
            {"specularHitDistance", Access::TextureStorageWrite},
            {"depth", Access::TextureStorageWrite},
        };
        if (push.enableAccumulation != 0) {
            primaryUses.push_back({"historyCurrent", Access::TextureStorageReadWrite});
            primaryUses.push_back({"historyPrevious", Access::TextureStorageRead});
        }
        stages.push_back({"Wavefront primary guides", addUses(std::move(primaryUses)),
            [this, &b = wfPrimaryBindings[0], &push, width = context.width(), height = context.height(), profiler](CommandBuffer& commands) {
                return dispatchResources(wavefrontPrimaryProgram_, encoderFor(wavefrontPrimaryProgram_), {
                    .commandBuffer = &commands, .bindings = b,
                    .pushData = &push, .pushDataSize = sizeof(push),
                    .groupCountX = (width + 7) / 8,
                    .groupCountY = (height + 7) / 8,
                    .groupCountZ = 1, .profiler = profiler,
                });
            }});

        // Emit Bounce 0..maxDepth-1 material-sorted shade + intersect wavefront loop.
        for (uint32_t bounce = 0u; bounce < maxDepth; ++bounce) {
            const uint32_t parity = bounce & 1u; // b0: in=q1, out=q0 (parity 0); b1: in=q0, out=q1 (parity 1)
            const char* inRayName = parity == 0u ? "wfRayQueue1" : "wfRayQueue0";
            const char* outRayName = parity == 0u ? "wfRayQueue0" : "wfRayQueue1";
            const bool emitsNextRay = (bounce + 1u) < maxDepth;

            if (bounce > 0u) {
                std::vector<RenderGraphStageUse> resetUses{
                    {"wfHeaderInit", Access::BufferTransferRead},
                    {"wfOpaqueHits", Access::BufferTransferWrite},
                    {"wfComplexHits", Access::BufferTransferWrite},
                };
                if (emitsNextRay) {
                    resetUses.push_back({outRayName, Access::BufferTransferWrite});
                }
                const auto outHdr = parity == 0u ? *dstRay0Hdr : *dstRay1Hdr;
                stages.push_back({"Wavefront reset", addUses(std::move(resetUses)),
                    [qSrc = *queueHeaderSrc, op = *dstOpaqueHdr, cx = *dstComplexHdr, outHdr, emitsNextRay](CommandBuffer& commands) -> Result<> {
                        if (auto r = commands.copyBuffer(qSrc, op); !r) { return r; }
                        if (auto r = commands.copyBuffer(qSrc, cx); !r) { return r; }
                        if (emitsNextRay) {
                            if (auto r = commands.copyBuffer(qSrc, outHdr); !r) { return r; }
                        }
                        return {};
                    }});

                std::vector<RenderGraphStageUse> intersectUses{
                    {inRayName, Access::BufferIndirectRead},
                    {inRayName, Access::BufferShaderRead},
                    {"wfPathStates", Access::BufferShaderRead},
                    {"wfOpaqueHits", Access::BufferStorageReadWrite},
                    {"wfComplexHits", Access::BufferStorageReadWrite},
                    {"output.color", Access::TextureStorageReadWrite},
                    {"specularHitDistance", Access::TextureStorageWrite},
                };
                if (push.enableAccumulation != 0) {
                    intersectUses.push_back({"historyCurrent", Access::TextureStorageReadWrite});
                    intersectUses.push_back({"historyPrevious", Access::TextureStorageRead});
                }
                Buffer* inRayBuf = wf.rayQueues[parity == 0u ? 1u : 0u].get();
                stages.push_back({"Wavefront intersect", addUses(std::move(intersectUses)),
                    [this, &b = wfPrimaryBindings[parity], &push, inRayBuf, profiler](CommandBuffer& commands) {
                        return dispatchResources(wavefrontIntersectProgram_, encoderFor(wavefrontIntersectProgram_), {
                            .commandBuffer = &commands, .bindings = b,
                            .pushData = &push, .pushDataSize = sizeof(push),
                            .indirectArguments = inRayBuf, .indirectOffset = 0, .profiler = profiler,
                        });
                    }});
            }

            // Material-sorted shade stage: ShadeOpaque and ShadeComplex process
            // strictly disjoint pixels (disjoint hit queues, disjoint pathStates
            // slots, disjoint output pixels) and append to outRayName atomically,
            // so dispatching both inside one RenderGraphStage overlaps them on
            // the GPU without an artificial full-pipeline barrier per bounce.
            std::vector<RenderGraphStageUse> shadeUses = baseShadeUses;
            shadeUses.push_back({"wfOpaqueHits", Access::BufferIndirectRead});
            shadeUses.push_back({"wfOpaqueHits", Access::BufferShaderRead});
            shadeUses.push_back({"wfComplexHits", Access::BufferIndirectRead});
            shadeUses.push_back({"wfComplexHits", Access::BufferShaderRead});
            if (bounce > 0u) { shadeUses.push_back({inRayName, Access::BufferShaderRead}); }
            shadeUses.push_back({"wfPathStates", Access::BufferStorageReadWrite});
            shadeUses.push_back({"wfInteriorStacks", Access::BufferStorageReadWrite});
            if (emitsNextRay) { shadeUses.push_back({outRayName, Access::BufferStorageReadWrite}); }
            stages.push_back({"Wavefront shade", addUses(std::move(shadeUses)),
                [this, &opaqueProgram, &complexProgram, &b = wfShadeBindings[parity], &push,
                 opaqueHits = wf.opaqueHits.get(), complexHits = wf.complexHits.get(), profiler](CommandBuffer& commands) -> Result<> {
                    if (auto r = dispatchResources(opaqueProgram, encoderFor(opaqueProgram), {
                        .commandBuffer = &commands, .bindings = b,
                        .pushData = &push, .pushDataSize = sizeof(push),
                        .indirectArguments = opaqueHits, .indirectOffset = 0, .profiler = profiler,
                    }); !r) { return r; }
                    return dispatchResources(complexProgram, encoderFor(complexProgram), {
                        .commandBuffer = &commands, .bindings = b,
                        .pushData = &push, .pushDataSize = sizeof(push),
                        .indirectArguments = complexHits, .indirectOffset = 0, .profiler = profiler,
                    });
                }});
        }
        return {};
    }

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
        TextureView*& outPreviousView)
    {
        const TextureHandle current = context.temporalTexture("historyCurrent").texture;
        const TextureHandle previous = context.temporalTexture("historyPrevious").texture;
        const bool debugViewEnabled =
            useOpenPBRBsdf(context.properties()) && push.debugView != kScenePathTraceDebugViewFinal;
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

    bool validateTraversalBackend(const RenderGraphProperties& properties, std::string& log) const
    {
        const std::string backend = stringProperty(properties, "traversalBackend", "rayQuery");
        const bool gltfExperiment = useGltfExperimentBsdf(properties);
        const bool reorder = boolProperty(properties, "shaderExecutionReorder", false);
        if ((gltfExperiment || reorder) && (backend != "rayPipeline" || (reorder && !gltfExperiment))) {
            log += "vkGltf/simple BSDF and SER require the experimental rayPipeline backend; SER requires vkGltf or simple\n";
            return false;
        }
        if (gltfExperiment && stringProperty(properties, "debugView", "final") != "final") {
            log += "vkGltf/simple experiments currently support debugView=final only\n";
            return false;
        }
        if (backend == "rayQuery") { return true; }
        if (backend != "rayPipeline" || realtime_ || visibilityDeferred_ || (!useOpenPBRBsdf(properties) && !gltfExperiment) ||
            cacheModeFromProperties(properties) != kScenePathTraceCacheModeOff ||
            boolProperty(properties, "splitPrimaryGuides", false) ||
            boolProperty(properties, "wavefrontPathTrace", false)) {
            log += "traversalBackend=rayPipeline requires OpenPBR, vkGltf or simple path tracing, cacheMode=off, splitPrimaryGuides=false and wavefrontPathTrace=false\n";
            return false;
        }
        return true;
    }

    void clearPrograms()
    {
        materialExecutables_.clear();
        materialProgramBins_.clear();
        materialInstanceProgramBins_.clear();
        materialClosureClassification_ = {};
        materialProgramBinGeneration_ = 0;
        errorProgram_.clear();
        errorEncoder_.clear();
        for (ComputeKernel& program : classifiedPrograms_) { program.clear(); }
        for (ComputeKernel& program : fastPathClassifiedPrograms_) { program.clear(); }
        terrainFastPathProgram_.clear();
        skyFlatProgram_.clear();
        aerialCompositeProgram_.clear();
        aerialCompositeFastProgram_.clear();
        deferredDebugProgram_.clear();
        compiledBaseBindings_.clear();
        lastDeferredFastPathMode_ = 0u;
        closurePrograms_.clear();
        closureProgramCache_.clear();
        compiledClosureValueKey_ = 0;
        for (ComputeKernel& program : programs_) {
            program.clear();
        }
        primaryGuidesProgram_.clear();
        wavefrontPrimaryProgram_.clear();
        wavefrontIntersectProgram_.clear();
        for (ComputeKernel& program : wavefrontShadeOpaquePrograms_) { program.clear(); }
        for (ComputeKernel& program : wavefrontShadeComplexPrograms_) { program.clear(); }
        rayProgram_.clear();
        rayEncoder_.clear();
        sharcClearProgram_.clear();
        sharcResolveProgram_.clear();
        materialBinning_.clear();
    }

    Result<> ensureCacheParamsBuffer(Device& device)
    {
        if (cacheParamsBuffer_ != nullptr) {
            return {};
        }
        BufferDesc desc{
            .size = sizeof(ScenePathTraceCacheParams),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostUpload,
        };
        std::unique_ptr<Buffer> buffer;
        Result<> result = device.createBuffer(desc).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
        if (!result || buffer == nullptr) {
            spdlog::warn("[ScenePathTracePass] failed to create cache parameter buffer: {}",
                result ? "null buffer" : resultToString(result));
            return result ? makeError(Error::Failure) : result;
        }
        cacheParamsBuffer_ = std::move(buffer);
        return {};
    }

    Result<> writeCacheParamsBuffer(CommandBuffer& commandBuffer, const ScenePathTraceCacheParams& params)
    {
        if (cacheParamsBuffer_ == nullptr) {
            return makeError(Error::Failure);
        }
        if (RenderFrameContext* frame = metallic::render::RenderFrameContext::from(commandBuffer)) {
            auto allocation = std::find_if(cacheParamsAllocations_.begin(), cacheParamsAllocations_.end(),
                [](const auto& candidate) { return candidate.completion.isComplete(); });
            if (allocation == cacheParamsAllocations_.end()) {
                std::unique_ptr<Buffer> buffer;
                Result<> result = device_->createBuffer(cacheParamsBuffer_->desc()).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
                if (!result) {
                    return result;
                }
                cacheParamsAllocations_.push_back({std::move(buffer), frame->completion()});
                allocation = std::prev(cacheParamsAllocations_.end());
            }
            allocation->completion = frame->completion();
            cacheParamsBuffer_ = allocation->buffer;
            frame->retain(cacheParamsBuffer_);
        }
        void* mapped = cacheParamsBuffer_->map();
        if (mapped == nullptr) {
            return makeError(Error::Failure);
        }
        std::memcpy(mapped, &params, sizeof(params));
        cacheParamsBuffer_->flush({0, sizeof(params)});
        cacheParamsBuffer_->unmap();
        return {};
    }

    Result<> ensureSharcBuffers(Device& device, uint32_t entryCount)
    {
        if (sharcHashEntriesBuffer_ != nullptr && sharcAccumulationBuffer_ != nullptr &&
            sharcResolvedBuffer_ != nullptr && entryCount == sharcEntryCount_) {
            return {};
        }

        struct SharcBufferDesc {
            uint64_t elementSize;
            std::unique_ptr<Buffer>* target;
            const char* label;
        };
        const std::array<SharcBufferDesc, 3> descs{
            SharcBufferDesc{sizeof(uint64_t), &sharcHashEntriesBuffer_, "hash entries"},
            SharcBufferDesc{sizeof(uint32_t) * 4, &sharcAccumulationBuffer_, "accumulation"},
            SharcBufferDesc{sizeof(uint32_t) * 4, &sharcResolvedBuffer_, "resolved"},
        };
        for (const SharcBufferDesc& desc : descs) {
            BufferDesc bufferDesc{
                .size = static_cast<uint64_t>(entryCount) * desc.elementSize,
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
            };
            std::unique_ptr<Buffer> buffer;
            Result<> result = device.createBuffer(bufferDesc).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
            if (!result || buffer == nullptr) {
                spdlog::warn("[ScenePathTracePass] failed to create SHaRC {} buffer: {}",
                    desc.label,
                    result ? "null buffer" : resultToString(result));
                for (const SharcBufferDesc& cleanup : descs) {
                    cleanup.target->reset();
                }
                sharcEntryCount_ = 0;
                return result ? makeError(Error::Failure) : result;
            }
            *desc.target = std::move(buffer);
        }
        sharcEntryCount_ = entryCount;
        sharcClearPending_ = true;
        return {};
    }

    Result<> executeSharcFrame(
        RenderGraphExecutionContext& context,
        ScenePathTracePush& push,
        const ViewConstants& viewConstants,
        const std::vector<ComputeDispatchBinding>& baseBindings,
        ComputeKernel& queryProgram,
        ComputeKernel& updateProgram)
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
        ScenePathTracePush updatePush = push;
        // Training estimates complete multi-bounce suffixes independently of
        // the full-resolution path's query point and fallback limit.
        updatePush.maxDepth = uintProperty(context.properties(), "sharc.updateMaxDepth", kDefaultSharcUpdateMaxDepth, 1, 32);
        if (useOpenPBRBsdf(context.properties())) {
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
        std::vector<ComputeDispatchBinding> updateBindings = baseBindings;
        appendSharcDispatchBindings(updateBindings);
        const uint32_t stride = std::max(params.sharcUpdateStride, 1u);
        const uint32_t updateWidth = (push.width + stride - 1u) / stride;
        const uint32_t updateHeight = (push.height + stride - 1u) / stride;
        // SHaRC resolve: combine per-frame accumulation with previous data.
        SceneSharcMaintenancePush resolvePush{};
        copyFloat4(viewConstants.current.eye, resolvePush.cameraPosition);
        copyFloat4(viewConstants.previous.eye, resolvePush.cameraPositionPrev);
        resolvePush.sceneScale = params.sharcSceneScale;
        resolvePush.entriesNum = sharcEntryCount_;
        resolvePush.accumulationFrameNum = params.sharcAccumulationFrameNum;
        resolvePush.staleFrameNumMax = params.sharcStaleFrameNumMax;
        resolvePush.frameIndex = push.sampleFrame;
        // SHaRC render/query at full resolution with early termination.
        std::vector<ComputeDispatchBinding> primaryBindings;
        std::vector<ComputeDispatchBinding> queryBindings = baseBindings;
        appendSharcDispatchBindings(queryBindings);
        Buffer* primaryHits = nullptr;
        WavefrontBufferSet* wfBuffers = nullptr;
        if (compiledWavefrontPathTrace_) {
            auto acquired = acquireWavefrontBuffers(commandBuffer, context.width(), context.height());
            if (!acquired) { return makeError(acquired.error()); }
            wfBuffers = *acquired;
            appendWavefrontBindings(updateBindings, *wfBuffers, 1u, 0u);
        } else if (compiledSplitPrimaryGuides_) {
            auto acquired = acquirePrimaryHitsBuffer(commandBuffer, context.width(), context.height());
            if (!acquired) { return makeError(acquired.error()); }
            primaryHits = *acquired;
            primaryBindings = baseBindings;
            primaryBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePrimarySplitResourceParameters, primaryHits),
                .buffer = primaryHits});
            updateBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePrimarySplitResourceParameters, primaryHits),
                .buffer = primaryHits});
            queryBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePrimarySplitResourceParameters, primaryHits),
                .buffer = primaryHits});
        }
        auto resources = stageResources(context, push);
        const std::array buffers{cacheParamsBuffer_.get(), sharcHashEntriesBuffer_.get(),
            sharcAccumulationBuffer_.get(), sharcResolvedBuffer_.get()};
        const std::array names{"cacheParams", "sharcHash", "sharcAccumulation", "sharcResolved"};
        std::vector<RenderGraphStageUse> maintenanceUses;
        for (size_t i = 0; i < buffers.size(); ++i) {
            result = importBuffer(resources, names[i], buffers[i]);
            if (!result) { return result; }
            const auto access = i == 0 ? RenderGraphResourceAccess::BufferShaderRead
                : RenderGraphResourceAccess::BufferStorageReadWrite;
            if (i != 0) { maintenanceUses.push_back({names[i], access}); }
            resources.uses.push_back({names[i], access});
        }
        SceneSharcMaintenancePush clearPush{};
        clearPush.entriesNum = sharcEntryCount_;
        clearPush.forceClear = sharcClearPending_ || *sharcDiscarded_;
        Buffer* geometryChanges = context.preparedScene()->geometry->shadingChangeBuffer();
        result = importBuffer(resources, "streamGeometryChanges", geometryChanges);
        if (!result) { return result; }
        maintenanceUses.push_back({"streamGeometryChanges", RenderGraphResourceAccess::BufferShaderRead});
        const uint32_t maintenanceGroups = (sharcEntryCount_ + kSharcMaintenanceBlockSize - 1u) / kSharcMaintenanceBlockSize;
        std::vector<RenderGraphStage> stages;
        stages.push_back({clearPush.forceClear ? "SHaRC clear" : "SHaRC stream invalidation", maintenanceUses, [&](CommandBuffer& commands) {
            return dispatchSharcMaintenance(commands, sharcClearProgram_, clearPush, maintenanceGroups, geometryChanges);
        }});
        stages.push_back({"SHaRC update", resources.uses, [&](CommandBuffer& commands) {
            return dispatchResources(updateProgram, encoderFor(updateProgram), {
                .commandBuffer = &commands,
                .bindings = updateBindings,
                .pushData = &updatePush,
                .pushDataSize = sizeof(updatePush),
                .groupCountX = (updateWidth + 7) / 8,
                .groupCountY = (updateHeight + 7) / 8,
                .groupCountZ = 1,
            });
        }});
        stages.push_back({"SHaRC resolve", maintenanceUses, [&](CommandBuffer& commands) {
            return dispatchSharcMaintenance(commands, sharcResolveProgram_, resolvePush, maintenanceGroups, geometryChanges);
        }});
        std::vector<RenderGraphStageUse> primaryUses;
        std::vector<RenderGraphStageUse> continuationUses;
        std::vector<std::vector<RenderGraphStageUse>> wfStageUsesStorage;
        std::array<std::vector<ComputeDispatchBinding>, 2> wfPrimaryBindings;
        std::array<std::vector<ComputeDispatchBinding>, 2> wfBindings;
        if (compiledWavefrontPathTrace_) {
            result = appendWavefrontStages(context, push, baseBindings, queryBindings,
                wavefrontShadeOpaquePrograms_[1], wavefrontShadeComplexPrograms_[1],
                *wfBuffers, resources, stages, wfStageUsesStorage, wfPrimaryBindings, wfBindings, nullptr);
            if (!result) { return result; }
        } else if (compiledSplitPrimaryGuides_) {
            result = appendSplitPrimaryStages(context, push, primaryBindings, queryBindings, queryProgram, primaryHits,
                resources, stages, primaryUses, continuationUses, nullptr);
            if (!result) { return result; }
        } else {
            stages.push_back({"SHaRC query", resources.uses, [&](CommandBuffer& commands) {
                return dispatchResources(queryProgram, encoderFor(queryProgram), {
                    .commandBuffer = &commands,
                    .bindings = queryBindings,
                    .pushData = &push,
                    .pushDataSize = sizeof(push),
                    .groupCountX = (push.width + 7) / 8,
                    .groupCountY = (push.height + 7) / 8,
                    .groupCountZ = 1,
                });
            }});
        }
        const auto discarded = sharcDiscarded_;
        result = commandBuffer.addSubmissionTransaction(std::make_shared<SubmissionTransaction>([] {},
            [discarded] { *discarded = true; }));
        if (!result) { return result; }
        result = context.executeStages(stages, resources.buffers, resources.textures);
        if (result) { sharcClearPending_ = false; *sharcDiscarded_ = false; }
        return result;
    }

    Result<> dispatchSharcMaintenance(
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

    void appendSharcDispatchBindings(std::vector<ComputeDispatchBinding>& bindings) const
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

    static const RenderGraphProperties* numericProperty(const RenderGraphProperties& properties, const char* key)
    {
        if (!properties.is_object()) { return nullptr; }
        // Runtime dotted settings are nested objects; old graph assets may use
        // literal dotted keys. A runtime override takes precedence.
        const std::string_view path(key);
        const auto dot = path.find('.');
        if (dot != std::string_view::npos) {
            const auto group = properties.find(std::string(path.substr(0, dot)));
            if (group != properties.end() && group->is_object()) {
                const auto value = group->find(std::string(path.substr(dot + 1)));
                if (value != group->end() && value->is_number()) { return &*value; }
            }
        }
        const auto value = properties.find(key);
        return value != properties.end() && value->is_number() ? &*value : nullptr;
    }

    static uint32_t uintProperty(
        const RenderGraphProperties& properties,
        const char* key,
        uint32_t fallback,
        uint32_t minimum,
        uint32_t maximum)
    {
        const auto* iter = numericProperty(properties, key);
        if (iter == nullptr) {
            return fallback;
        }
        uint32_t value = fallback;
        if (iter->is_number_unsigned()) {
            value = iter->get<uint32_t>();
        } else if (iter->is_number_integer()) {
            const int64_t signedValue = iter->get<int64_t>();
            value = signedValue > 0 ? static_cast<uint32_t>(signedValue) : minimum;
        } else {
            value = static_cast<uint32_t>(std::max(iter->get<float>(), static_cast<float>(minimum)));
        }
        return std::clamp(value, minimum, maximum);
    }

    static bool boolProperty(const RenderGraphProperties& properties, const char* key, bool fallback)
    {
        if (!properties.is_object()) {
            return fallback;
        }
        auto iter = properties.find(key);
        if (iter == properties.end() || !iter->is_boolean()) {
            return fallback;
        }
        return iter->get<bool>();
    }

    static float floatProperty(const RenderGraphProperties& properties, const char* key, float fallback)
    {
        const auto* iter = numericProperty(properties, key);
        if (iter == nullptr) {
            return fallback;
        }
        return finiteOr(iter->get<float>(), fallback);
    }

    static std::string stringProperty(
        const RenderGraphProperties& properties,
        const char* key,
        std::string_view fallback)
    {
        if (!properties.is_object()) {
            return std::string(fallback);
        }
        auto iter = properties.find(key);
        if (iter == properties.end() || !iter->is_string()) {
            return std::string(fallback);
        }
        return iter->get<std::string>();
    }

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

    void updateMaterialProgramBins()
    {
        const auto generation = sceneResources_.materialGeneration();
        if (materialProgramBinGeneration_ == generation->serial()) { return; }
        // The current built-in compiler selects conservative OpenPBR variants.
        // Binning/dispatch use their complete compiled ProgramKey and handle,
        // not a BSDF class or a source instance number.
        const auto executableKey = [&](ComputeKernel* program) {
            return std::find_if(materialExecutables_.begin(), materialExecutables_.end(),
                [program](const auto& entry) { return entry.kernel == program; })->key;
        };
        materialProgramBins_.clear();
        materialProgramBins_.push_back({executableKey(&classifiedPrograms_[0]), &classifiedPrograms_[0], std::nullopt});
        materialInstanceProgramBins_.resize(generation->instances().size());
        for (size_t index = 0; index < generation->instances().size(); ++index) {
            const auto& instance = generation->instances()[index];
            const auto& features = generation->features()[instance.parameterIndex];
            const auto permutation = static_cast<uint32_t>(features.surfaceProgram);
            auto* program = permutation < classifiedPrograms_.size() ? &classifiedPrograms_[permutation]
                : &programs_[static_cast<size_t>(PathTracePermutation::Base)];
            auto family = MaterialClosureFamily::OpenPBRCompositeClosure;
            const auto& values = sceneResources_.materialBinding()->values();
            const auto valueId = values->instances()[index].programId;
            if (valueId != 0) {
                family = values->manifests()[valueId - 1].closureFamily;
                if (family != MaterialClosureFamily::OpenPBRCompositeClosure) { program = &closurePrograms_[valueId]; }
            }
            const auto key = executableKey(program);
            auto found = std::find_if(materialProgramBins_.begin() + 1, materialProgramBins_.end(),
                [&](const auto& bin) { return bin.key == key; });
            if (found == materialProgramBins_.end()) {
                materialInstanceProgramBins_[index] = uint32_t(materialProgramBins_.size());
                materialProgramBins_.push_back({key, program, family});
            } else { materialInstanceProgramBins_[index] = uint32_t(found - materialProgramBins_.begin()); }
        }
        std::vector<std::optional<MaterialClosureFamily>> families;
        for (const auto& bin : materialProgramBins_) { families.push_back(bin.family); }
        materialClosureClassification_ = MaterialClosureClassification::create(families);
        spdlog::info("[MaterialClosureClassification] generation={} programs={} families={} backgroundPrograms=1 mode=fused",
            generation->serial(), materialClosureClassification_.programCount, materialClosureClassification_.closureFamilyCount);
        materialProgramBinGeneration_ = generation->serial();
    }

    bool validateMaterialTarget(std::string& log) const
    {
        if (hasValuePrograms() && !useOpenPBRBsdf(properties())) {
            log = "Custom Value programs currently require OpenPBR PT or VBuffer shading";
            return false;
        }
        const auto generation = sceneResources_.materialGeneration();
        if (!generation) { log = "Missing material generation"; return false; }
        if (useGltfExperimentBsdf(properties()) && std::any_of(generation->parameters().begin(), generation->parameters().end(),
                [](const SceneMaterialData& material) { return uint32_t(material.textureParams[2]) != uint32_t(MaterialProgramId::OpenPBRComposite); })) {
            log = "vkGltf/simple experiments require builtin surface materials; Fiber and custom closures are unsupported";
            return false;
        }
        const auto target = visibilityDeferred_ ? MaterialEvaluationTarget::VisibilityBuffer :
            MaterialEvaluationTarget::RayHitWithFiber;
        return generation->supports(target, log);
    }

    static uint32_t debugViewFromProperties(const RenderGraphProperties& properties)
    {
        const std::string view = stringProperty(properties, "debugView", "final");
        if (view == "geometryNormal") {
            return kScenePathTraceDebugViewGeometryNormal;
        }
        if (view == "shadingNormal") {
            return kScenePathTraceDebugViewShadingNormal;
        }
        if (view == "mappedNormal") {
            return kScenePathTraceDebugViewMappedNormal;
        }
        if (view == "tangent") {
            return kScenePathTraceDebugViewTangent;
        }
        if (view == "bitangent") {
            return kScenePathTraceDebugViewBitangent;
        }
        if (view == "tangentHandedness") {
            return kScenePathTraceDebugViewTangentHandedness;
        }
        if (view == "texcoord") {
            return kScenePathTraceDebugViewTexcoord;
        }
        if (view == "frontFace") {
            return kScenePathTraceDebugViewFrontFace;
        }
        if (view == "material") {
            return kScenePathTraceDebugViewMaterial;
        }
        if (view == "instance") {
            return kScenePathTraceDebugViewInstance;
        }
        if (view == "triangle") {
            return kScenePathTraceDebugViewTriangle;
        }
        if (view == "baseColor") {
            return kScenePathTraceDebugViewBaseColor;
        }
        if (view == "normalTexture") {
            return kScenePathTraceDebugViewNormalTexture;
        }
        if (view == "shadowTransmittance") {
            return kScenePathTraceDebugViewShadowTransmittance;
        }
        if (view == "shadingSide") {
            return kScenePathTraceDebugViewShadingSide;
        }
        if (view == "roughness") {
            return kScenePathTraceDebugViewRoughness;
        }
        return kScenePathTraceDebugViewFinal;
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

    static float cameraFloat(const RenderGraphProperties* camera, const char* key, float fallback)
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

    static ScenePathTraceCameraSnapshot cameraSnapshotFromView(const ViewCameraConstants& camera)
    {
        ScenePathTraceCameraSnapshot snapshot;
        copyFloat4(camera.eye, snapshot.eye);
        copyFloat4(camera.center, snapshot.center);
        copyFloat4(camera.upProjection, snapshot.upProjection);
        copyFloat4(camera.viewport, snapshot.viewport);
        copyFloat4(camera.clipOrtho, snapshot.clipOrtho);
        return snapshot;
    }

    static void applyCameraSnapshot(
        const ScenePathTraceCameraSnapshot& snapshot,
        ViewCameraConstants& camera)
    {
        copyFloat4(snapshot.eye, camera.eye);
        copyFloat4(snapshot.center, camera.center);
        copyFloat4(snapshot.upProjection, camera.upProjection);
        copyFloat4(snapshot.viewport, camera.viewport);
        copyFloat4(snapshot.clipOrtho, camera.clipOrtho);
    }

    static ViewCameraConstants buildCameraConstants(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties,
        const scene::Bounds& drawBounds)
    {
        ViewCameraConstants camera{};
        const float3 center = drawBounds.center();
        const float3 halfExtent = (drawBounds.max - drawBounds.min) * 0.5f;
        const float radius = std::max(drawBounds.radius(), 0.01f);
        const float aspect = height == 0 ? 1.0f : static_cast<float>(width) / static_cast<float>(height);
        const float frameHalfHeight = std::max(halfExtent.y, halfExtent.x / std::max(aspect, 0.001f));
        const RenderGraphProperties* cameraProperties = cameraPropertiesFrom(properties);
        constexpr float kPi = 3.14159265358979323846f;
        const float fovDegrees = std::clamp(
            cameraFloat(cameraProperties, "fovDegrees", 50.0f),
            1.0f,
            179.0f);
        const float fovRadians = fovDegrees * (kPi / 180.0f);
        const float defaultDistance = std::max(
            frameHalfHeight > 0.000001f
                ? frameHalfHeight / (0.72f * std::tan(fovRadians * 0.5f)) + radius
                : radius * 2.5f,
            0.05f);
        const float3 defaultEye(center.x, center.y + radius * 0.12f, center.z + defaultDistance);
        const float3 eye = cameraVec3(cameraProperties, "eye", defaultEye);
        const float3 target = cameraVec3(cameraProperties, "center", center);
        const float3 up = cameraVec3(cameraProperties, "up", float3(0.0f, 1.0f, 0.0f));
        const float zNear = std::max(cameraFloat(cameraProperties, "znear", 0.001f), 0.0001f);
        const float zFar = std::max(
            cameraFloat(cameraProperties, "zfar", defaultDistance + radius * 4.0f),
            zNear + 0.001f);
        const float cameraDistance = std::max(length(eye - target), 0.001f);
        const float defaultOrthoHeight = std::max(2.0f * cameraDistance * std::tan(fovRadians * 0.5f), 0.0001f);
        const float orthoHeight = std::max(
            cameraFloat(cameraProperties, "orthoHeight", defaultOrthoHeight),
            0.0001f);

        writeParamVec3(eye, camera.eye, 0.0f);
        writeParamVec3(target, camera.center, 0.0f);
        writeParamVec3(up, camera.upProjection, cameraIsOrthographic(cameraProperties) ? 1.0f : 0.0f);
        camera.viewport[0] = aspect;
        camera.viewport[1] = static_cast<float>(width);
        camera.viewport[2] = static_cast<float>(height);
        camera.viewport[3] = fovRadians;
        camera.clipOrtho[0] = zNear;
        camera.clipOrtho[1] = zFar;
        camera.clipOrtho[2] = orthoHeight;
        camera.clipOrtho[3] = 1.0f;
        return camera;
    }

    static void buildPush(
        uint32_t width,
        uint32_t height,
        const RenderGraphProperties& properties,
        const EnvironmentSettings& environment,
        bool environmentMapAvailable,
        ScenePathTracePush& outPush)
    {
        outPush = ScenePathTracePush{};
        constexpr float kPi = 3.14159265358979323846f;
        outPush.width = width;
        outPush.height = height;
        outPush.maxDepth = uintProperty(properties, "maxDepth", kDefaultPathTraceMaxDepth, 1, kMaxPathTraceMaxDepth);
        outPush.samples = uintProperty(properties, "samples", kDefaultPathTraceSamples, 1, kMaxPathTraceSamples);
        outPush.bitangentFlip = metallic::render::builtin_pass::boolProperty(&properties, "flipBitangent", false)
            ? -1.0f
            : 1.0f;
        outPush.debugView = debugViewFromProperties(properties);
        if (boolProperty(properties, "debugDisableNormalMap", false)) {
            outPush.debugFlags |= kScenePathTraceDebugDisableNormalMap;
        }
        if (boolProperty(properties, "debugForceGeometryNormal", false)) {
            outPush.debugFlags |= kScenePathTraceDebugForceGeometryNormal;
        }
        if (boolProperty(properties, "debugDisableMaterialTextures", false)) {
            outPush.debugFlags |= kScenePathTraceDebugDisableMaterialTextures;
        }
        if (boolProperty(properties, "debugDisableDirectLighting", false)) {
            outPush.debugFlags |= kScenePathTraceDebugDisableDirectLighting;
        }
        if (boolProperty(properties, "debugUseOpaqueShadows", false)) {
            outPush.debugFlags |= kScenePathTraceDebugUseOpaqueShadows;
        }
        if (boolProperty(properties, "debugDisableShadows", false)) {
            outPush.debugFlags |= kScenePathTraceDebugDisableShadows;
        }
        if (boolProperty(properties, "debugDisableVolumeAttenuation", false)) {
            outPush.debugFlags |= kScenePathTraceDebugDisableVolumeAttenuation;
        }
        if (boolProperty(properties, "debugDisableTransmission", false)) {
            outPush.debugFlags |= kScenePathTraceDebugDisableTransmission;
        }
        if (boolProperty(properties, "stochasticTextureFiltering", false)) {
            outPush.debugFlags |= kScenePathTraceDebugStochasticTextureFiltering;
        }

        outPush.environmentIntensity = std::max(environment.intensity, 0.0f);
        outPush.environmentRotationRadians = environment.rotationDegrees * (kPi / 180.0f);
        outPush.environmentMode = kScenePathTraceEnvironmentModeProcedural;
        outPush.environmentVisible = environment.visible ? 1u : 0u;
        if (!environment.enabled) {
            outPush.environmentMode = kScenePathTraceEnvironmentModeDisabled;
        } else if (environmentMapAvailable) {
            outPush.environmentMode = kScenePathTraceEnvironmentModeMap;
        }
    }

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
    Result<> ensureDeferredDebugProgram(std::string& log)
    {
        if (deferredDebugProgram_.valid()) { return {}; }
        if (device_ == nullptr) { return makeError(Error::InvalidArgument); }
        ShaderRequest request{
            .module = "Features/VisibilityBuffer/VisibilityBufferDebug",
            .entry = "visibilityBufferDebugMain",
            .capabilities = {"spvGroupNonUniformBallot"},
        };
        const auto flag = [](bool value) { return value ? "1" : "0"; };
        request.defines = {
            {"METALLIC_CUSTOM_MATERIALS", flag(compiledShaderOptions_.customMaterials)},
            {"METALLIC_HAS_RTXCR", "0"},
            {"METALLIC_DEFERRED_LIGHT_GRID", "1"},
            {"METALLIC_REALTIME_DEFERRED", "1"},
        };
        if (compiledTerrainVirtualTexture_ && !compiledStochasticFiltering_) {
            request.defines.emplace_back("METALLIC_TERRAIN_VT", "1");
        }
        if (compiledStochasticFiltering_) {
            request.defines.emplace_back("METALLIC_DEFERRED_STOCHASTIC_FILTERING", "1");
        }
        if (compiledExportLumenReceivers_) { request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_RECEIVERS", "1"); }
        if (compiledExportSubsurfaceBuffers_) { request.defines.emplace_back("METALLIC_DEFERRED_SUBSURFACE_BUFFERS", "1"); }
        if (compiledExportLumenPreviousPosition_) { request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION", "1"); }
        if (compiledExportLumenSpecular_) { request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_SPECULAR", "1"); }
        if (compiledExportLumenDiffuseAlbedo_) { request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_AO_ALBEDO", "1"); }
        if (compiledShaderOptions_.customMaterials) {
            request.searchPaths.push_back(compiledShaderOptions_.materialInclude);
        }
        appendMaterialCoverageShaderRequest(request, compiledShaderOptions_);
        const PathTraceShaderPolicy sourcePolicy{
            compiledInlineComputeRoot_, compiledTrustedSceneParameters_, compiledTextureFeedbackWaveRequested_};
        applyPathTraceShaderPolicy(request, sourcePolicy);
        const ShaderRequestView source(request);
        std::shared_ptr<const MaterialExecutableArtifact> artifact;
        std::string diagnostics;
        auto compiled = compileMaterialExecutable(*device_,
            source.desc(),
            {.pushConstantSize = sizeof(ScenePathTracePush), .bindings = compiledBaseBindings_,
                .debugName = "ScenePathTracePass.DeferredDebug",
                .requiresRayQuery = false,
                .resourceParameterSize = sizeof(SceneRealtimeResourceParameters),
                .rootTransport = sourcePolicy.rootTransport()},
            deferredDebugProgram_, artifact, diagnostics,
            {.definitionHash = findMaterialProgram(MaterialProgramId::OpenPBRComposite)->key.definitionHash});
        if (!diagnostics.empty()) { log += diagnostics + '\n'; }
        if (compiled && artifact) { registerMaterialExecutable(&deferredDebugProgram_, std::move(artifact)); }
        return compiled;
    }

    std::array<ComputeKernel, kMaterialClassCount - 1> classifiedPrograms_;
    std::array<ComputeKernel, kMaterialClassCount - 2> fastPathClassifiedPrograms_;
    ComputeKernel terrainFastPathProgram_;
    ComputeKernel skyFlatProgram_;
    ComputeKernel aerialCompositeProgram_;
    ComputeKernel aerialCompositeFastProgram_;
    ComputeKernel deferredDebugProgram_;
    SceneShaderOptions compiledShaderOptions_;
    std::vector<ComputeResourceBindingDesc> compiledBaseBindings_;
    uint32_t lastDeferredFastPathMode_ = 0u;
    struct CachedClosureProgram {
        ComputeKernel kernel;
        std::shared_ptr<const MaterialExecutableArtifact> artifact;
    };
    std::vector<ComputeKernel> closurePrograms_;
    std::unordered_map<uint64_t, CachedClosureProgram> closureProgramCache_;
    uint64_t compiledClosureValueKey_ = 0;
    bool compiledMaterialBinning_ = true;
    bool compiledProgramBinning_ = true;
    bool compiledSingleSampleGuides_ = false;
    bool compiledInlineComputeRoot_ = false;
    bool compiledTrustedSceneParameters_ = false;
    bool compiledTextureFeedbackWaveRequested_ = false;
    bool compiledSplitPrimaryGuides_ = false;
    bool compiledWavefrontPathTrace_ = false;
    bool compiledRayPipeline_ = false;
    bool compiledVkGltf_ = false;
    bool compiledSimpleBSDF_ = false;
    bool compiledInvocationReorder_ = false;
    bool compiledHalfPrecision_ = true;
    bool compiledStochasticFiltering_ = false;
    bool compiledTerrainVirtualTexture_ = false;
    bool compiledTerrainVirtualTextureCompression_ = false;
    bool compiledExportUpscalerGuides_ = false;
    bool compiledExportLumenReceivers_ = false;
    bool compiledExportSubsurfaceBuffers_ = false;
    bool compiledRetainEnvironmentDiffuse_ = false;
    bool compiledExportLumenPreviousPosition_ = false;
    bool compiledExportLumenSpecular_ = false;
    bool compiledExportLumenDiffuseAlbedo_ = false;
    bool compiledPhysicalAtmosphere_ = true;
    bool compiledSceneHasFiber_ = true;
    bool compiledSceneStrictlyOpaque_ = false;
    bool compiledSceneHasAlphaCoverage_ = true;
    bool compiledGroomRayTracing_ = false;
    uint64_t lastGroomRevision_ = 0u;
    Result<Buffer*> resolveViewBuffer(RenderGraphExecutionContext& context, const ViewConstants& view,
        uint32_t width, uint32_t height)
    {
        if (!diagnosticUsesVisibilityStream() &&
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
    SceneLightResources lights_;
    ScenePathTraceResources sceneResources_;
    std::optional<DecalViewKey> decalViewKey_;
    std::array<std::unique_ptr<Buffer>, kDecalBuffers.size()> decalBuffers_;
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
    LutResources<kOpenPBRLut2DCount, kOpenPBRLut3DCount> openPBRLuts_;
    LutResources<2, 0> rectLTCs_;
    GPUScene rayLightScene_;
    GPUSceneViewId rayLightView_;
    ClusterLightGrid rayLightGrid_;
    std::array<ComputeKernel, static_cast<size_t>(PathTracePermutation::Count)> programs_;
    ComputeKernel primaryGuidesProgram_;
    ComputeKernel wavefrontPrimaryProgram_;
    ComputeKernel wavefrontIntersectProgram_;
    std::array<ComputeKernel, 2> wavefrontShadeOpaquePrograms_;
    std::array<ComputeKernel, 2> wavefrontShadeComplexPrograms_;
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
    ScenePathTraceCameraSnapshot previousCamera_;
    uint32_t previousCameraWidth_ = 0;
    uint32_t previousCameraHeight_ = 0;
    bool hasPreviousCamera_ = false;
    bool resetAccumulation_ = false;
};

} // namespace

std::unique_ptr<RenderGraphPass> createScenePathTracePass()
{
    return std::make_unique<ScenePathTracePass>();
}

std::unique_ptr<RenderGraphPass> createSceneRealtimeLightingPass()
{
    return std::make_unique<ScenePathTracePass>(true);
}

std::unique_ptr<RenderGraphPass> createVisibilityBufferDeferredPass()
{
    // Share material resources with the reference renderer; resolve raster
    // surfaces with direct lights, filtered IBL and optional graph shadow inputs.
    return std::make_unique<ScenePathTracePass>(true, true);
}

} // namespace metallic::render::builtin_pass
