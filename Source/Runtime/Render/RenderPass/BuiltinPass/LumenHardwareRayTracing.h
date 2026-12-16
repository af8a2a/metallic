#pragma once

#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/SlangCompilerApi.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenGlobalTraceBindings.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/SceneStreamingTypes.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/Scene.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <spdlog/spdlog.h>
#include <vector>

namespace metallic::render::builtin_pass {

constexpr uint32_t kLumenHWRTCardStride = kLumenGlobalTraceCardStride;
constexpr uint32_t kLumenHWRTInstanceMetaStride = sizeof(MeshletStreamInstanceMeta);
constexpr uint32_t kLumenHWRTGroomInstanceIdBit = 0x00800000u;

enum LumenHWRTInstanceFlags : uint32_t {
    kLumenHWRTInstanceDoubleSided = 1u << 0,
    kLumenHWRTInstanceAlphaMasked = 1u << 1,
    kLumenHWRTInstanceAlphaBlend  = 1u << 2,
    kLumenHWRTInstanceVisible     = 1u << 3,
    kLumenHWRTInstanceCastShadow  = 1u << 4,
    kLumenHWRTInstanceMoving      = 1u << 5,
};
static_assert(kLumenHWRTInstanceDoubleSided == kMeshletStreamInstanceDoubleSided &&
    kLumenHWRTInstanceAlphaMasked == kMeshletStreamInstanceAlphaMasked &&
    kLumenHWRTInstanceAlphaBlend == kMeshletStreamInstanceAlphaBlend &&
    kLumenHWRTInstanceVisible == kMeshletStreamInstanceVisible &&
    kLumenHWRTInstanceCastShadow == kMeshletStreamInstanceCastShadow &&
    kLumenHWRTInstanceMoving == kMeshletStreamInstanceMoving);

struct LumenHWRTInstanceMeta {
    uint32_t objectId = UINT32_MAX;
    uint32_t flags = 0;
};
static_assert(sizeof(LumenHWRTInstanceMeta) == 8 &&
    sizeof(LumenHWRTInstanceMeta) == sizeof(MeshletStreamInstanceMeta) &&
    offsetof(LumenHWRTInstanceMeta, objectId) == offsetof(MeshletStreamInstanceMeta, objectId) &&
    offsetof(LumenHWRTInstanceMeta, flags) == offsetof(MeshletStreamInstanceMeta, flags));

enum LumenHWRTSceneFlags : uint32_t {
    kLumenHWRTFlagGpuSceneOpaque = 1u << 0,
    kLumenHWRTFlagHasTessSidecar = 1u << 1,
    kLumenHWRTFlagAllowGroomHits = 1u << 2,
};

// 64-byte, 8-byte-aligned shared bindless parameter block matching
// Metallic.Lumen.LumenHardwareTraceBindings in Shaders/Modules/LumenHardwareRayTracing.slang.
struct ShaderLumenHardwareTraceBindings {
    ShaderAccelerationStructure tlas;
    ShaderBuffer instanceMeta;
    ShaderBuffer streamPages;
    ShaderBuffer streamPageTable;
    ShaderBuffer streamChanges;
    ShaderBuffer cards;
    ShaderBuffer cardScene;
    ShaderSampledImage cardDepth;
    ShaderSampledImage cardLighting;
    ShaderSampler sampler;
    uint32_t instanceMetaCount = 0;
    uint32_t flags = 0;
    float skipBackFaceHitDistance = 0.05f;
    float skipTwoSidedHitDistance = 0.01f;
    float defaultSurfaceCacheBias = 0.10f;
};
static_assert(sizeof(ShaderLumenHardwareTraceBindings) == 64 &&
    alignof(ShaderLumenHardwareTraceBindings) == 8 &&
    offsetof(ShaderLumenHardwareTraceBindings, tlas) == 0 &&
    offsetof(ShaderLumenHardwareTraceBindings, instanceMeta) == 8 &&
    offsetof(ShaderLumenHardwareTraceBindings, streamPages) == 12 &&
    offsetof(ShaderLumenHardwareTraceBindings, streamPageTable) == 16 &&
    offsetof(ShaderLumenHardwareTraceBindings, streamChanges) == 20 &&
    offsetof(ShaderLumenHardwareTraceBindings, cards) == 24 &&
    offsetof(ShaderLumenHardwareTraceBindings, cardScene) == 28 &&
    offsetof(ShaderLumenHardwareTraceBindings, cardDepth) == 32 &&
    offsetof(ShaderLumenHardwareTraceBindings, cardLighting) == 36 &&
    offsetof(ShaderLumenHardwareTraceBindings, sampler) == 40 &&
    offsetof(ShaderLumenHardwareTraceBindings, instanceMetaCount) == 44 &&
    offsetof(ShaderLumenHardwareTraceBindings, flags) == 48 &&
    offsetof(ShaderLumenHardwareTraceBindings, skipBackFaceHitDistance) == 52 &&
    offsetof(ShaderLumenHardwareTraceBindings, skipTwoSidedHitDistance) == 56 &&
    offsetof(ShaderLumenHardwareTraceBindings, defaultSurfaceCacheBias) == 60);

inline RenderGraphSceneDependency lumenHardwareTraceSceneDependency(bool hardwareRayTracing)
{
    if (hardwareRayTracing) {
        return {.source = RenderGraphSceneSource::Input,
                .inputs = {"accelerationStructure"},
                .recompileOnTransform = false};
    }
    return {.source = RenderGraphSceneSource::World, .recompileOnTransform = false};
}

inline void reflectLumenHardwareTraceInputs(RenderPassReflection& reflection)
{
    reflection.addAccelerationStructureInput("accelerationStructure",
        "Scene TLAS for inline RayQuery Lumen hardware ray tracing").accelerationStructureRead();
    reflectLumenSurfaceCacheInputs(reflection);
}

inline constexpr std::array<const char*, 3> kLumenHardwareTraceShaderCapabilities{
    "spvRayQueryKHR",
    "SPV_NV_cluster_acceleration_structure",
    "spvRayTracingClusterAccelerationStructureNV",
};

inline constexpr std::array<const char*, 2> kLumenHardwareTracePositionFetchCapabilities{
    "SPV_KHR_ray_tracing_position_fetch",
    "spvRayQueryPositionFetchKHR",
};

inline bool lumenHardwareTraceSupportsPositionFetch(const Device& device)
{
    const auto& caps = device.capabilities();
    return caps.rayQuery &&
        caps.rayTracingAccelerationStructure &&
        caps.clusterAccelerationStructure &&
        caps.rayTracingPositionFetch;
}

inline void appendLumenHardwareTraceShaderOptions(
    const Device& device,
    std::vector<SlangMacroDefine>& defines,
    std::vector<const char*>& capabilities,
    bool allowPositionFetch = true)
{
    for (const char* cap : kLumenHardwareTraceShaderCapabilities) {
        capabilities.push_back(cap);
    }
    if (allowPositionFetch && lumenHardwareTraceSupportsPositionFetch(device)) {
        defines.push_back({"METALLIC_LUMEN_HWRT_POSITION_FETCH", "1"});
        for (const char* cap : kLumenHardwareTracePositionFetchCapabilities) {
            capabilities.push_back(cap);
        }
    }
}

inline Result<> validateLumenHardwareTraceCapabilities(const Device* device, std::string& log)
{
    if (!device || !device->capabilities().rayQuery ||
        !device->capabilities().rayTracingAccelerationStructure ||
        !device->capabilities().clusterAccelerationStructure) {
        log = "Lumen Hardware Ray Tracing requires VK_KHR_ray_query, VK_KHR_acceleration_structure, and VK_NV_cluster_acceleration_structure";
        return makeError(Error::Unsupported);
    }
    return {};
}

inline Result<ShaderLumenHardwareTraceBindings> bindLumenHardwareTrace(
    const RenderGraphExecutionContext& context,
    ParameterWriter& writer,
    float skipBackFaceHitDistance = 0.05f,
    float skipTwoSidedHitDistance = 0.01f,
    float defaultSurfaceCacheBias = 0.10f)
{
    auto* tlas = context.inputAccelerationStructure("accelerationStructure");
    if (tlas == nullptr) {
        spdlog::error("Lumen Hardware Ray Tracing requires a published accelerationStructure input");
        return makeError(Error::InvalidArgument);
    }

    const auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
    if (gpuScene == nullptr) {
        spdlog::error("Lumen Hardware Ray Tracing requires GPUSceneSubsystem to resolve stream geometry");
        return makeError(Error::InvalidArgument);
    }

    const scene::Scene* scene =
        (context.preparedScene() && context.preparedScene()->sourceScene)
            ? context.preparedScene()->sourceScene
            : (context.world() ? context.world()->scene() : context.runtimeScene());
    const uint64_t sceneIdentity = scene ? scene->resourceIdentity() : 0;
    const MeshletStreamRayTracingView* rtView =
        gpuScene->rayTracingStreamForAccelerationStructure(tlas, context.frameIndex(), sceneIdentity);
    if (rtView == nullptr || !rtView->valid()) {
        spdlog::error("Lumen Hardware Ray Tracing could not find a published ray tracing stream view for the bound TLAS");
        return makeError(Error::InvalidArgument);
    }

    const auto cards = context.inputBuffer("cards");
    const auto cardScene = context.inputBuffer("cardScene");
    const auto cardDepth = context.inputTexture("cardDepth");
    const auto cardLighting = context.inputTexture("cardLighting");
    if (!cards.valid() || !cardScene.valid() || !cardDepth.valid() || !cardLighting.valid()) {
        spdlog::error("Lumen Hardware Ray Tracing requires valid Surface Cache inputs (cards, cardScene, cardDepth, cardLighting)");
        return makeError(Error::InvalidArgument);
    }

    ShaderLumenHardwareTraceBindings bindings{};
    bindings.tlas = writer.accelerationStructure(tlas);
    bindings.instanceMeta = writer.buffer(rtView->instanceMetaBuffer);
    bindings.streamPages = writer.buffer(rtView->stream.pageBuffer);
    bindings.streamPageTable = writer.buffer(rtView->stream.pageTableBuffer);
    if (rtView->hasTessellationSidecar && rtView->stream.shadingChangeBuffer != nullptr) {
        bindings.streamChanges = writer.buffer(rtView->stream.shadingChangeBuffer);
        bindings.flags |= kLumenHWRTFlagHasTessSidecar;
    }
    if (rtView->gpuSceneOpaqueClassified) {
        bindings.flags |= kLumenHWRTFlagGpuSceneOpaque;
    }
    bindings.cards = writer.buffer(cards.buffer());
    bindings.cardScene = writer.buffer(cardScene.buffer());
    bindings.cardDepth = writer.sampledImageHandle(cardDepth.view());
    bindings.cardLighting = writer.sampledImageHandle(cardLighting.view());
    bindings.sampler = writer.samplerHandle({});
    bindings.instanceMetaCount = rtView->instanceMetaCount;
    bindings.skipBackFaceHitDistance = skipBackFaceHitDistance;
    bindings.skipTwoSidedHitDistance = skipTwoSidedHitDistance;
    bindings.defaultSurfaceCacheBias = defaultSurfaceCacheBias;
    if (!writer.status()) {
        spdlog::error("Lumen Hardware Ray Tracing failed to encode bindless descriptors");
        return makeError(writer.status().error());
    }
    return bindings;
}

} // namespace metallic::render::builtin_pass
