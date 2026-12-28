#pragma once

#include "Runtime/Render/Core/ComputeResourceEncoder.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/SlangCompilerApi.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/Material/SceneMaterialData.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenGlobalTraceBindings.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenSky.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Streamer/SceneStreamingTypes.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/Scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <spdlog/spdlog.h>
#include <string>
#include <string_view>
#include <vector>

namespace metallic::render::builtin_pass {

constexpr uint32_t kLumenHWRTCardStride = kLumenGlobalTraceCardStride;
constexpr uint32_t kLumenHWRTInstanceMetaStride = sizeof(MeshletStreamInstanceMeta);
constexpr uint32_t kLumenHWRTGroomInstanceIdBit = 0x00800000u;
constexpr uint32_t kLumenHWRTVoxelInstanceIdBit = 0x00400000u;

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

enum LumenHWRTInstanceMask : uint32_t {
    kLumenHWRTMaskOpaque          = 1u << 0,
    kLumenHWRTMaskAlphaMasked     = 1u << 1,
    kLumenHWRTMaskAlphaBlend      = 1u << 2,
    kLumenHWRTMaskCastShadow      = 1u << 3,
    kLumenHWRTMaskGroom           = 1u << 4,
    kLumenHWRTMaskDoubleSided     = 1u << 5,
    kLumenHWRTMaskOpaqueAndMasked = kLumenHWRTMaskOpaque | kLumenHWRTMaskAlphaMasked,
};
static_assert(kLumenHWRTMaskOpaque == kMeshletStreamTLASMaskOpaque &&
    kLumenHWRTMaskAlphaMasked == kMeshletStreamTLASMaskAlphaMasked &&
    kLumenHWRTMaskAlphaBlend == kMeshletStreamTLASMaskAlphaBlend &&
    kLumenHWRTMaskCastShadow == kMeshletStreamTLASMaskCastShadow &&
    kLumenHWRTMaskGroom == kMeshletStreamTLASMaskGroom &&
    kLumenHWRTMaskDoubleSided == kMeshletStreamTLASMaskDoubleSided);

struct LumenHWRTInstanceMeta {
    uint32_t objectId = UINT32_MAX;
    uint32_t flags = 0;
};
static_assert(sizeof(LumenHWRTInstanceMeta) == 8 &&
    sizeof(LumenHWRTInstanceMeta) == sizeof(MeshletStreamInstanceMeta) &&
    offsetof(LumenHWRTInstanceMeta, objectId) == offsetof(MeshletStreamInstanceMeta, objectId) &&
    offsetof(LumenHWRTInstanceMeta, flags) == offsetof(MeshletStreamInstanceMeta, flags));

enum LumenHWRTSceneFlags : uint32_t {
    kLumenHWRTFlagGpuSceneOpaque    = 1u << 0,
    kLumenHWRTFlagHasTessSidecar    = 1u << 1,
    kLumenHWRTFlagAllowGroomHits    = 1u << 2,
    kLumenHWRTFlagStandardTriangles = 1u << 3,
    kLumenHWRTFlagHasSkinSidecar    = 1u << 4,
    kLumenHWRTFlagHasVoxelSidecar   = 1u << 5,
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

// 80-byte, 16-byte-aligned additive material & lighting parameter block
// matching Metallic.Lumen.LumenHardwareMaterialBindings in Shaders/Modules/LumenHardwareRayTracing.slang.
struct alignas(16) ShaderLumenHardwareMaterialBindings {
    ShaderBuffer streamInstances;
    ShaderBuffer materials;
    GPUBufferSpan materialTextures;
    ShaderSampler materialSampler;
    uint32_t streamInstanceCount = 0;
    uint32_t materialCount = 0;
    // xyz = unit direction TO sun; w = sun casts shadow (1.0 / 0.0).
    std::array<float, 4> sunDirection{};
    // xyz = working-color sun illuminance; w = reserved (0.0).
    std::array<float, 4> sunRadiance{};
    LumenSkyParameters sky{};
};
static_assert(sizeof(ShaderLumenHardwareMaterialBindings) == 80 &&
    alignof(ShaderLumenHardwareMaterialBindings) == 16 &&
    offsetof(ShaderLumenHardwareMaterialBindings, streamInstances) == 0 &&
    offsetof(ShaderLumenHardwareMaterialBindings, materials) == 4 &&
    offsetof(ShaderLumenHardwareMaterialBindings, materialTextures) == 8 &&
    offsetof(ShaderLumenHardwareMaterialBindings, materialSampler) == 20 &&
    offsetof(ShaderLumenHardwareMaterialBindings, streamInstanceCount) == 24 &&
    offsetof(ShaderLumenHardwareMaterialBindings, materialCount) == 28 &&
    offsetof(ShaderLumenHardwareMaterialBindings, sunDirection) == 32 &&
    offsetof(ShaderLumenHardwareMaterialBindings, sunRadiance) == 48 &&
    offsetof(ShaderLumenHardwareMaterialBindings, sky) == 64);

inline SceneStreamingRequirements lumenHardwareTraceSceneResourcesRequired(bool needsMaterials)
{
    if (!needsMaterials) {
        return {};
    }
    return {.features = SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures};
}

inline RenderGraphSceneDependency lumenHardwareTraceSceneDependency(bool hardwareRayTracing)
{
    if (hardwareRayTracing) {
        return {.source = RenderGraphSceneSource::Input,
                .inputs = {"accelerationStructure"},
                .recompileOnTransform = false, .materialParameters = MaterialParameterUpdate::Refresh};
    }
    return {.source = RenderGraphSceneSource::World, .recompileOnTransform = false, .materialParameters = MaterialParameterUpdate::Refresh};
}

inline void reflectLumenHardwareTraceInputs(RenderPassReflection& reflection)
{
    reflection.addAccelerationStructureInput("accelerationStructure",
        "Scene TLAS for inline RayQuery Lumen hardware ray tracing").accelerationStructureRead();
    reflectLumenSurfaceCacheInputs(reflection);
}

enum class LumenHardwareTraceGeometryBackend : uint32_t {
    Auto = 0,
    ClusterAS = 1,
    StandardTriangles = 2,
};

enum class LumenHardwareTraceBindingMode : uint32_t {
    Any = 0,
    ClusterAS = 1,
    StandardTriangles = 2,
};

inline Result<LumenHardwareTraceGeometryBackend> parseLumenHardwareTraceBackendProperty(
    const RenderGraphProperties& properties,
    std::string& log,
    std::string_view key = "hardwareRayTracingBackend")
{
    const auto it = properties.find(key);
    if (it == properties.end()) {
        return LumenHardwareTraceGeometryBackend::Auto;
    }
    if (!it->is_string()) {
        log = "Property '" + std::string(key) + "' must be one of \"auto\", \"clas\", or \"triangles\"";
        return makeError(Error::InvalidArgument);
    }
    const std::string_view value = it->get_ref<const std::string&>();
    if (value == "auto") {
        return LumenHardwareTraceGeometryBackend::Auto;
    }
    if (value == "clas") {
        return LumenHardwareTraceGeometryBackend::ClusterAS;
    }
    if (value == "triangles") {
        return LumenHardwareTraceGeometryBackend::StandardTriangles;
    }
    log = "Property '" + std::string(key) + "' must be one of \"auto\", \"clas\", or \"triangles\"";
    return makeError(Error::InvalidArgument);
}

inline Result<bool> parseLumenHardwarePositionFetchProperty(
    const RenderGraphProperties& properties,
    std::string& log,
    std::string_view key = "hardwarePositionFetch")
{
    const auto it = properties.find(key);
    if (it == properties.end()) {
        return true;
    }
    if (!it->is_boolean()) {
        log = "Property '" + std::string(key) + "' must be a boolean";
        return makeError(Error::InvalidArgument);
    }
    return it->get<bool>();
}

inline LumenHardwareTraceGeometryBackend resolveLumenHardwareTraceBackend(
    const Device& device,
    LumenHardwareTraceGeometryBackend requested)
{
    if (requested != LumenHardwareTraceGeometryBackend::Auto) {
        return requested;
    }
    return device.capabilities().clusterAccelerationStructure
        ? LumenHardwareTraceGeometryBackend::ClusterAS
        : LumenHardwareTraceGeometryBackend::StandardTriangles;
}

inline constexpr std::array<const char*, 1> kLumenHardwareTraceBaseCapabilities{
    "spvRayQueryKHR",
};

inline constexpr std::array<const char*, 2> kLumenHardwareTraceClusterCapabilities{
    "SPV_NV_cluster_acceleration_structure",
    "spvRayTracingClusterAccelerationStructureNV",
};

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
        caps.rayTracingPositionFetch;
}

inline bool lumenHardwareTraceShaderUsesClusterAS(
    const Device& device,
    LumenHardwareTraceGeometryBackend requestedBackend = LumenHardwareTraceGeometryBackend::Auto,
    bool allowPositionFetch = true,
    bool allowAlphaMask = false,
    bool allowHitLighting = false)
{
    const auto resolved = resolveLumenHardwareTraceBackend(device, requestedBackend);
    if (resolved != LumenHardwareTraceGeometryBackend::ClusterAS) {
        return false;
    }
    const bool usesPositionFetch = allowPositionFetch && lumenHardwareTraceSupportsPositionFetch(device);
    // Pure-Khronos Tier A / Tier 1 with position_fetch never calls CommittedClusterID().
    return !usesPositionFetch || allowAlphaMask || allowHitLighting;
}

inline LumenHardwareTraceBindingMode resolveLumenHardwareTraceBindingMode(
    const Device& device,
    LumenHardwareTraceGeometryBackend requestedBackend = LumenHardwareTraceGeometryBackend::Auto,
    bool allowPositionFetch = true,
    bool allowAlphaMask = false,
    bool allowHitLighting = false)
{
    const bool usesPositionFetch = allowPositionFetch && lumenHardwareTraceSupportsPositionFetch(device);
    if (usesPositionFetch && !allowAlphaMask && !allowHitLighting) {
        return LumenHardwareTraceBindingMode::Any;
    }
    const auto resolved = resolveLumenHardwareTraceBackend(device, requestedBackend);
    return resolved == LumenHardwareTraceGeometryBackend::ClusterAS
        ? LumenHardwareTraceBindingMode::ClusterAS
        : LumenHardwareTraceBindingMode::StandardTriangles;
}

inline void appendLumenHardwareTraceShaderOptions(
    const Device& device,
    std::vector<SlangMacroDefine>& defines,
    std::vector<const char*>& capabilities,
    bool allowPositionFetch = true,
    bool allowAlphaMask = false,
    bool allowHitLighting = false,
    LumenHardwareTraceGeometryBackend requestedBackend = LumenHardwareTraceGeometryBackend::Auto)
{
    for (const char* cap : kLumenHardwareTraceBaseCapabilities) {
        capabilities.push_back(cap);
    }
    const bool usesPositionFetch = allowPositionFetch && lumenHardwareTraceSupportsPositionFetch(device);
    const bool usesClusterAS = lumenHardwareTraceShaderUsesClusterAS(
        device, requestedBackend, allowPositionFetch, allowAlphaMask, allowHitLighting);
    if (usesClusterAS) {
        defines.push_back({"METALLIC_LUMEN_HWRT_CLUSTER_AS", "1"});
        for (const char* cap : kLumenHardwareTraceClusterCapabilities) {
            capabilities.push_back(cap);
        }
    } else {
        defines.push_back({"METALLIC_LUMEN_HWRT_CLUSTER_AS", "0"});
    }
    if (usesPositionFetch) {
        defines.push_back({"METALLIC_LUMEN_HWRT_POSITION_FETCH", "1"});
        for (const char* cap : kLumenHardwareTracePositionFetchCapabilities) {
            capabilities.push_back(cap);
        }
    }
    if (allowAlphaMask) {
        defines.push_back({"METALLIC_LUMEN_HWRT_ALPHA_MASK", "1"});
    }
    if (allowHitLighting) {
        defines.push_back({"METALLIC_LUMEN_HWRT_HIT_LIGHTING", "1"});
    }
}

inline Result<> validateLumenHardwareTraceCapabilities(
    const Device* device,
    std::string& log,
    LumenHardwareTraceGeometryBackend requestedBackend = LumenHardwareTraceGeometryBackend::Auto)
{
    if (!device || !device->capabilities().rayQuery ||
        !device->capabilities().rayTracingAccelerationStructure) {
        log = "Lumen Hardware Ray Tracing requires VK_KHR_ray_query and VK_KHR_acceleration_structure";
        return makeError(Error::Unsupported);
    }
    if (requestedBackend == LumenHardwareTraceGeometryBackend::ClusterAS &&
        !device->capabilities().clusterAccelerationStructure) {
        log = "Lumen Hardware Ray Tracing backend 'clas' requires VK_NV_cluster_acceleration_structure";
        return makeError(Error::Unsupported);
    }
    return {};
}

inline Result<ShaderLumenHardwareTraceBindings> bindLumenHardwareTrace(
    const RenderGraphExecutionContext& context,
    ParameterWriter& writer,
    float skipBackFaceHitDistance = 0.05f,
    float skipTwoSidedHitDistance = 0.01f,
    float defaultSurfaceCacheBias = 0.10f,
    LumenHardwareTraceBindingMode expectedMode = LumenHardwareTraceBindingMode::Any)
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
    const LumenHardwareRayTracingStreamView* rtView =
        gpuScene->rayTracingStreamForAccelerationStructure(tlas, context.frameIndex(), sceneIdentity);
    if (rtView == nullptr || !rtView->valid()) {
        spdlog::error("Lumen Hardware Ray Tracing could not find a published ray tracing stream view for the bound TLAS");
        return makeError(Error::InvalidArgument);
    }
    if (expectedMode == LumenHardwareTraceBindingMode::ClusterAS && rtView->usesStandardTriangles) {
        spdlog::error("Lumen Hardware Ray Tracing shader compiled for CLAS cannot bind a Standard Triangles TLAS "
            "(set hardwareRayTracingBackend='triangles' or match producer accelerationStructureBackend)");
        return makeError(Error::InvalidArgument);
    }
    if (expectedMode == LumenHardwareTraceBindingMode::StandardTriangles && !rtView->usesStandardTriangles) {
        spdlog::error("Lumen Hardware Ray Tracing shader compiled for Standard Triangles cannot bind a CLAS TLAS "
            "(set SceneAccelerationStructurePass accelerationStructureBackend='triangles' or match hardwareRayTracingBackend)");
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
    if (rtView->usesStandardTriangles) {
        bindings.streamPages = writer.buffer(rtView->triangleVertices);
        bindings.streamPageTable = writer.buffer(rtView->triangleIndices);
        bindings.streamChanges = writer.buffer(rtView->triangleGeometryTable);
        bindings.flags |= kLumenHWRTFlagStandardTriangles;
        bindings.instanceMetaCount = std::min(rtView->instanceMetaCount, rtView->triangleGeometryCount);
    } else {
        bindings.streamPages = writer.buffer(rtView->stream.pageBuffer);
        bindings.streamPageTable = writer.buffer(rtView->stream.pageTableBuffer);
        if ((rtView->hasTessellationSidecar || rtView->hasSkinningSidecar || rtView->hasVoxelSidecar) &&
            rtView->stream.shadingChangeBuffer != nullptr) {
            bindings.streamChanges = writer.buffer(rtView->stream.shadingChangeBuffer);
            if (rtView->hasTessellationSidecar) {
                bindings.flags |= kLumenHWRTFlagHasTessSidecar;
            }
            if (rtView->hasSkinningSidecar) {
                bindings.flags |= kLumenHWRTFlagHasSkinSidecar;
            }
            if (rtView->hasVoxelSidecar) {
                bindings.flags |= kLumenHWRTFlagHasVoxelSidecar;
            }
        }
        bindings.instanceMetaCount = rtView->instanceMetaCount;
    }
    if (rtView->gpuSceneOpaqueClassified) {
        bindings.flags |= kLumenHWRTFlagGpuSceneOpaque;
    }
    bindings.cards = writer.buffer(cards.buffer());
    bindings.cardScene = writer.buffer(cardScene.buffer());
    bindings.cardDepth = writer.sampledImageHandle(cardDepth.view());
    bindings.cardLighting = writer.sampledImageHandle(cardLighting.view());
    bindings.sampler = writer.samplerHandle({});
    bindings.skipBackFaceHitDistance = skipBackFaceHitDistance;
    bindings.skipTwoSidedHitDistance = skipTwoSidedHitDistance;
    bindings.defaultSurfaceCacheBias = defaultSurfaceCacheBias;
    if (!writer.status()) {
        spdlog::error("Lumen Hardware Ray Tracing failed to encode bindless descriptors");
        return makeError(writer.status().error());
    }
    return bindings;
}

inline Result<ShaderLumenHardwareMaterialBindings> bindLumenHardwareMaterial(
    const RenderGraphExecutionContext& context,
    ParameterWriter& writer,
    const LumenSkyParameters* skyOverride = nullptr,
    LumenHardwareTraceBindingMode expectedMode = LumenHardwareTraceBindingMode::Any)
{
    auto* tlas = context.inputAccelerationStructure("accelerationStructure");
    if (tlas == nullptr) {
        spdlog::error("Lumen Hardware Material bindings require a published accelerationStructure input");
        return makeError(Error::InvalidArgument);
    }

    const auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
    if (gpuScene == nullptr) {
        spdlog::error("Lumen Hardware Material bindings require GPUSceneSubsystem");
        return makeError(Error::InvalidArgument);
    }

    const scene::Scene* scene =
        (context.preparedScene() && context.preparedScene()->sourceScene)
            ? context.preparedScene()->sourceScene
            : (context.world() ? context.world()->scene() : context.runtimeScene());
    const uint64_t sceneIdentity = scene ? scene->resourceIdentity() : 0;
    const LumenHardwareRayTracingStreamView* rtView =
        gpuScene->rayTracingStreamForAccelerationStructure(tlas, context.frameIndex(), sceneIdentity);
    if (rtView == nullptr || !rtView->valid()) {
        spdlog::error("Lumen Hardware Material bindings require a valid ray tracing stream view for the bound TLAS");
        return makeError(Error::InvalidArgument);
    }
    if (expectedMode == LumenHardwareTraceBindingMode::ClusterAS && rtView->usesStandardTriangles) {
        spdlog::error("Lumen Hardware Material shader compiled for CLAS cannot bind a Standard Triangles TLAS");
        return makeError(Error::InvalidArgument);
    }
    if (expectedMode == LumenHardwareTraceBindingMode::StandardTriangles && !rtView->usesStandardTriangles) {
        spdlog::error("Lumen Hardware Material shader compiled for Standard Triangles cannot bind a CLAS TLAS");
        return makeError(Error::InvalidArgument);
    }
    if (!rtView->usesStandardTriangles && rtView->stream.instanceBuffer == nullptr) {
        spdlog::error("Lumen Hardware Material bindings require a valid stream instanceBuffer for the bound CLAS TLAS");
        return makeError(Error::InvalidArgument);
    }

    const auto* prepared = context.preparedScene();
    if (prepared == nullptr || !prepared->snapshot || !prepared->snapshot->pathTraceResources ||
        !prepared->snapshot->pathTraceResources->valid()) {
        spdlog::error("Lumen Hardware Material bindings require SceneResourceFeatureBits::Materials | MaterialTextures "
            "(override sceneResourcesRequired via lumenHardwareTraceSceneResourcesRequired)");
        return makeError(Error::InvalidArgument);
    }
    const auto& pt = *prepared->snapshot->pathTraceResources;
    Buffer* materialBuf = pt.materialBuffer();
    if (materialBuf == nullptr || materialBuf->desc().size < sizeof(SceneMaterialData)) {
        spdlog::error("Lumen Hardware Material bindings found an invalid material buffer");
        return makeError(Error::InvalidArgument);
    }

    const uint32_t maxMaterialRecords = static_cast<uint32_t>(
        std::min<uint64_t>(materialBuf->desc().size / sizeof(SceneMaterialData), UINT32_MAX));
    uint32_t materialCount = maxMaterialRecords;
    if (scene != nullptr && !scene->materials().empty()) {
        materialCount = std::min<uint32_t>(static_cast<uint32_t>(scene->materials().size()), maxMaterialRecords);
    }

    std::vector<TextureView*> textureViews;
    if (auto snapshot = pt.materialTextureSnapshot(); snapshot && !snapshot->views.empty()) {
        TextureView* fallbackView = nullptr;
        for (const auto& v : snapshot->views) {
            if (v) { fallbackView = v.get(); break; }
        }
        if (fallbackView != nullptr) {
            textureViews.reserve(snapshot->views.size());
            for (const auto& v : snapshot->views) {
                textureViews.push_back(v ? v.get() : fallbackView);
            }
            writer.retain(std::const_pointer_cast<void>(std::static_pointer_cast<const void>(snapshot)));
        }
    }
    if (textureViews.empty()) {
        const auto& views = pt.materialTextureViews();
        TextureView* fallbackView = nullptr;
        for (TextureView* v : views) {
            if (v) { fallbackView = v; break; }
        }
        if (fallbackView != nullptr) {
            textureViews.reserve(views.size());
            for (TextureView* v : views) {
                textureViews.push_back(v ? v : fallbackView);
            }
        }
    }
    if (textureViews.empty()) {
        spdlog::error("Lumen Hardware Material bindings found no valid material texture views");
        return makeError(Error::InvalidArgument);
    }

    ShaderLumenHardwareMaterialBindings bindings{};
    if (rtView->usesStandardTriangles) {
        const uint32_t maxGeomDescs = static_cast<uint32_t>(
            std::min<uint64_t>(rtView->triangleGeometryTable->desc().size / sizeof(LumenHWRTTriangleInstanceDesc), UINT32_MAX));
        bindings.streamInstances = writer.buffer(rtView->triangleGeometryTable);
        bindings.streamInstanceCount = std::min(rtView->triangleGeometryCount, maxGeomDescs);
    } else {
        const uint32_t maxStreamInstances = static_cast<uint32_t>(
            std::min<uint64_t>(rtView->stream.instanceBuffer->desc().size / sizeof(MeshletStreamGPUInstance), UINT32_MAX));
        bindings.streamInstances = writer.buffer(rtView->stream.instanceBuffer);
        bindings.streamInstanceCount = std::min(rtView->instanceMetaCount, maxStreamInstances);
    }
    bindings.materials = writer.buffer(materialBuf);
    bindings.materialTextures = writer.sampledImages(textureViews);
    bindings.materialSampler = writer.samplerHandle({
        .minFilter = SamplerFilter::Linear,
        .magFilter = SamplerFilter::Linear,
        .mipFilter = SamplerFilter::Linear,
        .addressU = SamplerAddressMode::Repeat,
        .addressV = SamplerAddressMode::Repeat,
        .addressW = SamplerAddressMode::Repeat,
    });
    bindings.materialCount = materialCount;

    const auto worldEnvironment = resolveWorldEnvironment(scene, context.world());
    const auto sun = buildCelestialLightRecords(worldEnvironment)[0];
    if ((sun.flags & kGPUCelestialLightEnabled) != 0u) {
        const float toSunX = -sun.direction[0];
        const float toSunY = -sun.direction[1];
        const float toSunZ = -sun.direction[2];
        const float len2 = toSunX * toSunX + toSunY * toSunY + toSunZ * toSunZ;
        if (len2 > 1e-12f) {
            const float invLen = 1.0f / std::sqrt(len2);
            bindings.sunDirection = {
                toSunX * invLen,
                toSunY * invLen,
                toSunZ * invLen,
                (sun.flags & kGPUCelestialLightCastsShadow) != 0u ? 1.0f : 0.0f,
            };
            // Approximate ground-level atmospheric transmittance for PhysicalAtmosphere
            // since buildCelestialLightRecords stores top-of-atmosphere irradiance.
            const float transmittance = worldEnvironment.source == environment::EnvironmentSource::PhysicalAtmosphere
                ? std::exp(-0.22f / std::max(bindings.sunDirection[1], 0.1f))
                : 1.0f;
            bindings.sunRadiance = {
                std::max(sun.irradiance[0] * transmittance, 0.0f),
                std::max(sun.irradiance[1] * transmittance, 0.0f),
                std::max(sun.irradiance[2] * transmittance, 0.0f),
                0.0f,
            };
        }
    }

    if (skyOverride != nullptr) {
        bindings.sky = *skyOverride;
    } else if (const auto* envRes = context.resources<EnvironmentResourceSet>(); envRes != nullptr) {
        const auto& lighting = envRes->lighting;
        if (lighting.settings.enabled) {
            bindings.sky.intensity = lighting.settings.intensity;
            bindings.sky.rotationRadians = lighting.settings.rotationDegrees * (std::numbers::pi_v<float> / 180.0f);
            if (lighting.mapAvailable && lighting.radianceView != nullptr) {
                bindings.sky.radiance = writer.sampledImageHandle(lighting.radianceView);
                bindings.sky.sampler = writer.samplerHandle({
                    .mipFilter = SamplerFilter::Linear,
                    .addressU = SamplerAddressMode::Repeat,
                });
            }
        }
    }

    if (!writer.status()) {
        spdlog::error("Lumen Hardware Material bindings failed to encode bindless descriptors");
        return makeError(writer.status().error());
    }
    return bindings;
}

} // namespace metallic::render::builtin_pass
