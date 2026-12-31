#include "Runtime/Material/MaterialAsset.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ScreenSpaceSubsurfaceParameters.h"
#include "Runtime/Render/Core/ToonFaceCompositeParameters.h"
#include "Runtime/Render/Core/StylizedOutlineParameters.h"
#include "Runtime/Render/Core/StrandLssShadowParameters.h"
#include "Runtime/Render/Core/StrandMeshRasterParameters.h"
#include "Runtime/Render/Core/StrandOpticalContextParameters.h"
#include "Runtime/Render/Core/StrandParameters.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/HairNeuralResources.h"
#include "Runtime/Render/StrandNeuralOnlineTrainer.h"
#include "Runtime/Render/Material/MaterialRuntime.h"
#include "Runtime/Render/Material/SceneMaterialData.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenScreenTraceHistory.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenSky.h"
#include "Runtime/Render/SceneLightResources.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/StrandAsset.h"
#include <fstream>
#include <limits>
#include <numbers>
#include <unordered_map>

namespace metallic::render::builtin_pass {
namespace {
constexpr uint32_t kMaxMaterials = 64u;
constexpr uint32_t kDefaultSegmentCapacity = 4096u;
constexpr uint32_t kMaxStrandSceneLights = 32u;

uint32_t resolveOpaqueDepthMode(const RenderGraphProperties& p, Format format)
{
    const std::string depthMode = p.value("opaqueDepthMode", std::string("auto"));
    if (depthMode == "reversedZ") {
        return 1u;
    }
    if (depthMode == "linear") {
        return 0u;
    }
    return format == Format::D32Sfloat ? 1u : 0u;
}

struct OpaqueShadowPrimitiveRange
{
    uint32_t firstVertex = 0;
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    bool useIndices = false;
    bool valid = false;
    float3 localMin{0.0f, 0.0f, 0.0f};
    float3 localMax{0.0f, 0.0f, 0.0f};
};

void buildOpaqueShadowMeshData(const scene::Scene& scene,
                               std::vector<std::array<float, 4>>& outVertices,
                               std::vector<uint32_t>& outIndices,
                               std::vector<OpaqueShadowPrimitiveRange>& outRanges)
{
    outVertices.clear();
    outIndices.clear();
    const auto& primitives = scene.renderPrimitives();
    outRanges.assign(primitives.size(), {});
    for (size_t primIdx = 0; primIdx < primitives.size(); ++primIdx) {
        const scene::RenderPrimitive& prim = primitives[primIdx];
        if (prim.mode != 4 || prim.positions.empty()) {
            continue;
        }
        const bool indexed = !prim.indices.empty();
        const uint32_t count = indexed ? uint32_t((prim.indices.size() / 3u) * 3u)
                                       : uint32_t((prim.positions.size() / 3u) * 3u);
        if (count == 0u) {
            continue;
        }
        OpaqueShadowPrimitiveRange range{};
        range.firstVertex = uint32_t(outVertices.size());
        range.firstIndex = uint32_t(outIndices.size());
        range.indexCount = count;
        range.useIndices = indexed;
        range.localMin = float3(std::numeric_limits<float>::max());
        range.localMax = float3(std::numeric_limits<float>::lowest());
        for (const float3& pos : prim.positions) {
            range.localMin.x = std::min(range.localMin.x, pos.x);
            range.localMin.y = std::min(range.localMin.y, pos.y);
            range.localMin.z = std::min(range.localMin.z, pos.z);
            range.localMax.x = std::max(range.localMax.x, pos.x);
            range.localMax.y = std::max(range.localMax.y, pos.y);
            range.localMax.z = std::max(range.localMax.z, pos.z);
            outVertices.push_back({pos.x, pos.y, pos.z, 1.0f});
        }
        if (indexed) {
            outIndices.reserve(outIndices.size() + count);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t idx = prim.indices[i];
                outIndices.push_back(idx < prim.positions.size() ? idx : 0u);
            }
        }
        range.valid = true;
        outRanges[primIdx] = range;
    }
}

void computeOpaqueDepthClipRows(const StrandDomView& dv, const float4x4& m,
                                float (&row0)[4], float (&row1)[4], float (&row2)[4])
{
    const float4 col0 = m * float4(1.0f, 0.0f, 0.0f, 0.0f);
    const float4 col1 = m * float4(0.0f, 1.0f, 0.0f, 0.0f);
    const float4 col2 = m * float4(0.0f, 0.0f, 1.0f, 0.0f);
    const float4 col3 = m * float4(0.0f, 0.0f, 0.0f, 1.0f);
    const float3 c0{col0.x, col0.y, col0.z};
    const float3 c1{col1.x, col1.y, col1.z};
    const float3 c2{col2.x, col2.y, col2.z};
    const float3 c3{col3.x, col3.y, col3.z};

    const float3 origin{dv.originSlab[0], dv.originSlab[1], dv.originSlab[2]};
    const float3 right{dv.rightHalfX[0], dv.rightHalfX[1], dv.rightHalfX[2]};
    const float3 up{dv.upHalfY[0], dv.upHalfY[1], dv.upHalfY[2]};
    const float3 fwd{dv.fwdHalfZ[0], dv.fwdHalfZ[1], dv.fwdHalfZ[2]};
    const float invHalfX = 1.0f / std::max(dv.rightHalfX[3], 1e-6f);
    const float invHalfY = 1.0f / std::max(dv.upHalfY[3], 1e-6f);
    const float zSpan = std::max(dv.fwdHalfZ[3] * kStrandOpaqueDomZSpanScale, kStrandOpaqueDomZSpanMin);
    const float invTwoZSpan = 0.5f / zSpan;
    const float3 relOrigin = c3 - origin;

    row0[0] = dot(right, c0) * invHalfX;
    row0[1] = dot(right, c1) * invHalfX;
    row0[2] = dot(right, c2) * invHalfX;
    row0[3] = dot(right, relOrigin) * invHalfX;

    row1[0] = dot(up, c0) * invHalfY;
    row1[1] = dot(up, c1) * invHalfY;
    row1[2] = dot(up, c2) * invHalfY;
    row1[3] = dot(up, relOrigin) * invHalfY;

    row2[0] = dot(fwd, c0) * invTwoZSpan;
    row2[1] = dot(fwd, c1) * invTwoZSpan;
    row2[2] = dot(fwd, c2) * invTwoZSpan;
    row2[3] = (dot(fwd, relOrigin) + zSpan) * invTwoZSpan;
}

bool worldBoundsOverlap(const float4x4& m, float3 localMin, float3 localMax, float3 qMin, float3 qMax)
{
    const float3 lCenter = (localMin + localMax) * 0.5f;
    const float3 lExt = (localMax - localMin) * 0.5f;
    const float4 cW = m * float4(lCenter.x, lCenter.y, lCenter.z, 1.0f);
    const float4 ax = m * float4(1.0f, 0.0f, 0.0f, 0.0f);
    const float4 ay = m * float4(0.0f, 1.0f, 0.0f, 0.0f);
    const float4 az = m * float4(0.0f, 0.0f, 1.0f, 0.0f);
    const float3 wExt{
        std::abs(ax.x) * lExt.x + std::abs(ay.x) * lExt.y + std::abs(az.x) * lExt.z,
        std::abs(ax.y) * lExt.x + std::abs(ay.y) * lExt.y + std::abs(az.y) * lExt.z,
        std::abs(ax.z) * lExt.x + std::abs(ay.z) * lExt.y + std::abs(az.z) * lExt.z,
    };
    return (cW.x + wExt.x >= qMin.x && cW.x - wExt.x <= qMax.x) &&
           (cW.y + wExt.y >= qMin.y && cW.y - wExt.y <= qMax.y) &&
           (cW.z + wExt.z >= qMin.z && cW.z - wExt.z <= qMax.z);
}

float strandNumber(const RenderGraphProperties& p, const char* key, float fallback, float lo, float hi)
{
    const float v = p.value(key, fallback);
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}
uint32_t capacity(const RenderGraphProperties& p)
{
    return uint32_t(std::clamp(p.value("capacity", 4), 1, 8));
}
void store3(float* dest, float3 value)
{
    dest[0] = value.x;
    dest[1] = value.y;
    dest[2] = value.z;
}
std::filesystem::path resolveStrandPath(const RenderGraphProperties& p)
{
    auto path = std::filesystem::path(
        p.value("path", std::string(PROJECT_SOURCE_DIR "/Asset/Strands/NativeGroom.strands.json")));
    if (path.is_relative()) {
        path = std::filesystem::path(PROJECT_SOURCE_DIR) / path;
    }
    return path;
}
uint32_t peekStrandSegmentCapacity(const RenderGraphProperties& p)
{
    uint32_t requested = uint32_t(std::clamp(p.value("maxSegments", int(kDefaultSegmentCapacity)),
                                             int(kDefaultSegmentCapacity), int(scene::kMaxStrandSegments)));
    try {
        const auto path = resolveStrandPath(p);
        std::ifstream stream(path);
        if (!stream.good()) {
            return requested;
        }
        const auto json = nlohmann::json::parse(stream);
        if (json.contains("binaryData") && json.at("binaryData").is_string()) {
            const auto binPath = path.parent_path() / json.at("binaryData").get<std::string>();
            std::ifstream bin(binPath, std::ios::binary);
            uint32_t header[4]{};
            bin.read(reinterpret_cast<char*>(header), sizeof(header));
            if (bin.good() && header[0] == scene::kStrandBinaryMagic &&
                (header[1] == scene::kStrandBinaryVersion || header[1] == scene::kStrandBinaryVersionV2) &&
                header[3] > header[2]) {
                const uint32_t segs = std::min(header[3] - header[2], scene::kMaxStrandSegments);
                requested = std::max(requested, segs);
            }
        }
    }
    catch (...) {
    }
    return std::clamp(requested, kDefaultSegmentCapacity, scene::kMaxStrandSegments);
}
uint32_t tileGridDim(uint32_t pixels)
{
    return std::max(1u, (pixels + kStrandTileSize - 1u) / kStrandTileSize);
}
uint32_t tileEntryBudget(uint32_t width, uint32_t height, uint32_t segmentCap)
{
    const uint64_t tiles = uint64_t(tileGridDim(width)) * tileGridDim(height);
    const uint64_t scaled = segmentCap > kDefaultSegmentCapacity ? tiles * 512ull : tiles * 128ull;
    return uint32_t(std::clamp<uint64_t>(scaled, 65536ull, kStrandMaxTileEntries));
}
StrandCamera strandCamera(const RenderGraphProperties& p, uint32_t width, uint32_t height)
{
    auto camera = p.value("camera", nlohmann::json::object());
    auto eye = camera.value("eye", std::array<float, 3>{0, 0, 2.4f});
    auto center = camera.value("center", std::array<float, 3>{0, 0, 0});
    auto up = camera.value("up", std::array<float, 3>{0, 1, 0});
    const auto unit = [](float3 v, float3 fallback) { return dot(v, v) > 1e-12f ? normalize(v) : fallback; };
    float3 e{eye[0], eye[1], eye[2]}, target{center[0], center[1], center[2]};
    float3 forward = unit(target - e, {0, 0, -1});
    float3 right = unit(cross(forward, float3{up[0], up[1], up[2]}), {1, 0, 0});
    StrandCamera result{};
    store3(result.eyeNear, e);
    store3(result.rightTan, right);
    store3(result.upAspect, unit(cross(right, forward), {0, 1, 0}));
    store3(result.forwardFar, forward);
    result.eyeNear[3] = strandNumber(camera, "znear", 0.01f, 0.0001f, 1000);
    result.forwardFar[3] = std::max(result.eyeNear[3] + 0.01f, strandNumber(camera, "zfar", 100, 0.02f, 100000));
    result.rightTan[3] = std::tan(strandNumber(camera, "fovDegrees", 45, 1, 170) * 0.00872664626f);
    if (camera.value("projection", std::string("perspective")) == "orthographic") {
        result.rightTan[3] = -0.5f * strandNumber(camera, "orthoHeight", 2, 0.0001f, 100000);
    }
    result.upAspect[3] = float(width) / float(height);
    return result;
}
StrandCamera strandCameraFromView(const ViewCameraConstants& cam, uint32_t width, uint32_t height)
{
    const auto unit = [](float3 v, float3 fallback) { return dot(v, v) > 1e-12f ? normalize(v) : fallback; };
    const float3 e{cam.eye[0], cam.eye[1], cam.eye[2]};
    const float3 target{cam.center[0], cam.center[1], cam.center[2]};
    const float3 up{cam.upProjection[0], cam.upProjection[1], cam.upProjection[2]};
    const float3 forward = unit(target - e, {0, 0, -1});
    const float3 right = unit(cross(forward, up), {1, 0, 0});
    StrandCamera result{};
    store3(result.eyeNear, e);
    store3(result.rightTan, right);
    store3(result.upAspect, unit(cross(right, forward), {0, 1, 0}));
    store3(result.forwardFar, forward);
    result.eyeNear[3] = std::max(cam.clipOrtho[0], 0.0001f);
    result.forwardFar[3] = std::max(result.eyeNear[3] + 0.01f, cam.clipOrtho[1]);
    const bool ortho = cam.upProjection[3] > 0.5f;
    if (ortho) {
        result.rightTan[3] = -0.5f * std::max(cam.clipOrtho[2], 0.0001f);
    }
    else {
        const float fovRad = std::clamp(cam.viewport[3], 0.01f, 3.05f);
        result.rightTan[3] = std::tan(fovRad * 0.5f);
    }
    result.upAspect[3] = height > 0 ? float(width) / float(height) : 1.0f;
    return result;
}
struct StrandDomLightCandidate
{
    float3 toLight{0.0f, 1.0f, 0.0f};
    float weight = 0.0f;
};
StrandDomView buildStrandDomView(float3 center, float3 ext, float3 toLight)
{
    const auto unit = [](float3 v, float3 fallback) { return dot(v, v) > 1e-12f ? normalize(v) : fallback; };
    const float3 lightFwd = -unit(toLight, {0.0f, 0.0f, 1.0f});
    const float3 refUp = std::abs(lightFwd.y) < 0.95f ? float3{0.0f, 1.0f, 0.0f} : float3{1.0f, 0.0f, 0.0f};
    const float3 lightRight = unit(cross(refUp, lightFwd), {1.0f, 0.0f, 0.0f});
    const float3 lightUp = unit(cross(lightFwd, lightRight), {0.0f, 1.0f, 0.0f});
    const float halfX = std::max(0.05f, std::abs(lightRight.x) * ext.x + std::abs(lightRight.y) * ext.y + std::abs(lightRight.z) * ext.z);
    const float halfY = std::max(0.05f, std::abs(lightUp.x) * ext.x + std::abs(lightUp.y) * ext.y + std::abs(lightUp.z) * ext.z);
    const float halfZ = std::max(0.05f, std::abs(lightFwd.x) * ext.x + std::abs(lightFwd.y) * ext.y + std::abs(lightFwd.z) * ext.z);
    const float halfSquare = std::max(halfX, halfY);
    StrandDomView view{};
    store3(view.originSlab, center);
    // 4 exponential DOM strata cover [0, 1, 2, 4, 8] * dzSlab (= 80% of full light-space depth),
    // concentrating 1.67x higher resolution in the frontmost 3-7 cm of overlapping curls.
    view.originSlab[3] = std::max((2.0f * halfZ) / 10.0f, 0.004f);
    store3(view.rightHalfX, lightRight);
    view.rightHalfX[3] = halfSquare;
    store3(view.upHalfY, lightUp);
    view.upHalfY[3] = halfSquare;
    store3(view.fwdHalfZ, lightFwd);
    view.fwdHalfZ[3] = halfZ;
    return view;
}

constexpr uint32_t kStrandSkyProbeResolution = 64u;
constexpr uint32_t kStrandSkyProbeViewCount = 4u;

void transformLocalAabbToWorld(const float4x4& m, float3 localMin, float3 localMax,
                               float3& outWorldMin, float3& outWorldMax)
{
    const float3 lCenter = (localMin + localMax) * 0.5f;
    const float3 lExt = (localMax - localMin) * 0.5f;
    const float4 cW = m * float4(lCenter.x, lCenter.y, lCenter.z, 1.0f);
    const float4 ax = m * float4(1.0f, 0.0f, 0.0f, 0.0f);
    const float4 ay = m * float4(0.0f, 1.0f, 0.0f, 0.0f);
    const float4 az = m * float4(0.0f, 0.0f, 1.0f, 0.0f);
    const float3 wExt{
        std::abs(ax.x) * lExt.x + std::abs(ay.x) * lExt.y + std::abs(az.x) * lExt.z,
        std::abs(ax.y) * lExt.x + std::abs(ay.y) * lExt.y + std::abs(az.y) * lExt.z,
        std::abs(ax.z) * lExt.x + std::abs(ay.z) * lExt.y + std::abs(az.z) * lExt.z,
    };
    const float3 center{cW.x, cW.y, cW.z};
    outWorldMin = center - wExt;
    outWorldMax = center + wExt;
}

bool bakeExternalSkyProbeDepths(const scene::Scene& scene, float3 optMin, float3 optMax, uint32_t tileRes,
                                StrandDomView (&outViews)[kStrandSkyProbeViewCount],
                                std::vector<float>& outDepths)
{
    outDepths.clear();
    const auto& primitives = scene.renderPrimitives();
    const auto& materials = scene.materials();
    const float3 optSpan{
        std::max(optMax.x - optMin.x, 0.05f),
        std::max(optMax.y - optMin.y, 0.05f),
        std::max(optMax.z - optMin.z, 0.05f),
    };
    const float3 optCenter = (optMin + optMax) * 0.5f;
    const float3 optExt = optSpan * 0.5f;
    const float aboveThresholdY = optMax.y + std::max(0.02f, 0.04f * optSpan.y);
    const float tallWallMinTopY = optMin.y + 0.75f * optSpan.y;

    struct ExternalCandidate
    {
        const scene::RenderNode* node = nullptr;
        const scene::RenderPrimitive* prim = nullptr;
        float3 worldMin{0.0f};
        float3 worldMax{0.0f};
    };
    std::vector<ExternalCandidate> candidates;
    float maxArchRadius = length(optExt);

    for (const scene::RenderNode& node : scene.renderNodes()) {
        if (!node.visible || node.renderPrimitiveIndex < 0 ||
            static_cast<size_t>(node.renderPrimitiveIndex) >= primitives.size()) {
            continue;
        }
        const scene::RenderPrimitive& prim = primitives[node.renderPrimitiveIndex];
        if (prim.mode != 4 || prim.positions.empty()) {
            continue;
        }
        const int32_t matIdx = node.materialIndex >= 0 ? node.materialIndex : prim.materialIndex;
        if (matIdx >= 0 && static_cast<size_t>(matIdx) < materials.size()) {
            const scene::RenderMaterial& mat = materials[matIdx];
            if (mat.alphaMode == "BLEND" || mat.transmissionFactor > 0.25f) {
                continue;
            }
        }
        float3 localMin{0.0f};
        float3 localMax{0.0f};
        if (prim.localBounds.valid) {
            localMin = prim.localBounds.min;
            localMax = prim.localBounds.max;
        } else {
            localMin = float3(std::numeric_limits<float>::max());
            localMax = float3(std::numeric_limits<float>::lowest());
            for (const float3& pos : prim.positions) {
                localMin.x = std::min(localMin.x, pos.x);
                localMin.y = std::min(localMin.y, pos.y);
                localMin.z = std::min(localMin.z, pos.z);
                localMax.x = std::max(localMax.x, pos.x);
                localMax.y = std::max(localMax.y, pos.y);
                localMax.z = std::max(localMax.z, pos.z);
            }
        }
        float3 wMin{0.0f};
        float3 wMax{0.0f};
        transformLocalAabbToWorld(node.worldMatrix, localMin, localMax, wMin, wMax);
        const bool aboveGroom = wMax.y > aboveThresholdY;
        const bool wideTallWall =
            (wMax.y > tallWallMinTopY) &&
            (wMin.x < optMin.x - optSpan.x || wMax.x > optMax.x + optSpan.x ||
             wMin.z < optMin.z - optSpan.z || wMax.z > optMax.z + optSpan.z);
        if (!aboveGroom && !wideTallWall) {
            continue;
        }
        const float3 cornerDelta{
            std::max(std::abs(wMin.x - optCenter.x), std::abs(wMax.x - optCenter.x)),
            std::max(std::abs(wMin.y - optCenter.y), std::abs(wMax.y - optCenter.y)),
            std::max(std::abs(wMin.z - optCenter.z), std::abs(wMax.z - optCenter.z)),
        };
        maxArchRadius = std::max(maxArchRadius, length(cornerDelta));
        candidates.push_back({&node, &prim, wMin, wMax});
    }

    if (candidates.empty()) {
        return false;
    }

    const float3 skyDirs[kStrandSkyProbeViewCount] = {
        float3{0.0f, 1.0f, 0.0f},
        normalize(float3{-0.75f, 0.50f, -0.4330127f}),
        normalize(float3{0.75f, 0.50f, -0.4330127f}),
        normalize(float3{0.0f, 0.50f, 0.8660254f}),
    };
    const float3 probeExt = optExt * 1.15f;
    const float minHalfZForArch = (maxArchRadius + 0.5f) / kStrandOpaqueDomZSpanScale;
    for (uint32_t v = 0u; v < kStrandSkyProbeViewCount; ++v) {
        outViews[v] = buildStrandDomView(optCenter, probeExt, skyDirs[v]);
        outViews[v].fwdHalfZ[3] = std::max(outViews[v].fwdHalfZ[3], minHalfZForArch);
    }

    const uint32_t tilePixels = tileRes * tileRes;
    outDepths.assign(size_t(kStrandSkyProbeViewCount) * tilePixels, 1.0f);
    const float resF = float(tileRes);
    const int maxCoord = int(tileRes) - 1;

    for (uint32_t v = 0u; v < kStrandSkyProbeViewCount; ++v) {
        float* tile = outDepths.data() + size_t(v) * tilePixels;
        const StrandDomView& dv = outViews[v];
        const float3 dvOrigin{dv.originSlab[0], dv.originSlab[1], dv.originSlab[2]};
        const float3 dvRight{dv.rightHalfX[0], dv.rightHalfX[1], dv.rightHalfX[2]};
        const float3 dvUp{dv.upHalfY[0], dv.upHalfY[1], dv.upHalfY[2]};
        const float3 dvFwd{dv.fwdHalfZ[0], dv.fwdHalfZ[1], dv.fwdHalfZ[2]};
        const float halfX = std::max(dv.rightHalfX[3], 1e-6f);
        const float halfY = std::max(dv.upHalfY[3], 1e-6f);
        const float zSpan = std::max(dv.fwdHalfZ[3] * kStrandOpaqueDomZSpanScale, kStrandOpaqueDomZSpanMin);

        for (const ExternalCandidate& cand : candidates) {
            const float3 wCenter = (cand.worldMin + cand.worldMax) * 0.5f;
            const float3 wExt = (cand.worldMax - cand.worldMin) * 0.5f;
            const float3 relC = wCenter - dvOrigin;
            const float radX = std::abs(dvRight.x) * wExt.x + std::abs(dvRight.y) * wExt.y + std::abs(dvRight.z) * wExt.z;
            const float radY = std::abs(dvUp.x) * wExt.x + std::abs(dvUp.y) * wExt.y + std::abs(dvUp.z) * wExt.z;
            const float radZ = std::abs(dvFwd.x) * wExt.x + std::abs(dvFwd.y) * wExt.y + std::abs(dvFwd.z) * wExt.z;
            if (std::abs(dot(relC, dvRight)) > halfX + radX ||
                std::abs(dot(relC, dvUp)) > halfY + radY ||
                dot(relC, dvFwd) - radZ >= zSpan) {
                continue;
            }

            float row0[4]{}, row1[4]{}, row2[4]{};
            computeOpaqueDepthClipRows(dv, cand.node->worldMatrix, row0, row1, row2);
            const auto projectVert = [&](const float3& pos) -> float3 {
                const float x = row0[0] * pos.x + row0[1] * pos.y + row0[2] * pos.z + row0[3];
                const float y = row1[0] * pos.x + row1[1] * pos.y + row1[2] * pos.z + row1[3];
                const float z = row2[0] * pos.x + row2[1] * pos.y + row2[2] * pos.z + row2[3];
                return {(x * 0.5f + 0.5f) * resF, (y * 0.5f + 0.5f) * resF, z};
            };

            const auto& positions = cand.prim->positions;
            const auto& indices = cand.prim->indices;
            const bool indexed = !indices.empty();
            const size_t triCount = indexed ? (indices.size() / 3u) : (positions.size() / 3u);
            for (size_t t = 0u; t < triCount; ++t) {
                const uint32_t i0 = indexed ? indices[t * 3u + 0u] : uint32_t(t * 3u + 0u);
                const uint32_t i1 = indexed ? indices[t * 3u + 1u] : uint32_t(t * 3u + 1u);
                const uint32_t i2 = indexed ? indices[t * 3u + 2u] : uint32_t(t * 3u + 2u);
                if (i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size()) {
                    continue;
                }
                float3 p0 = projectVert(positions[i0]);
                float3 p1 = projectVert(positions[i1]);
                float3 p2 = projectVert(positions[i2]);
                if (std::min({p0.z, p1.z, p2.z}) >= 1.0f) {
                    continue;
                }
                const int minX = std::max(0, int(std::floor(std::min({p0.x, p1.x, p2.x}))));
                const int maxX = std::min(maxCoord, int(std::ceil(std::max({p0.x, p1.x, p2.x}))));
                if (minX > maxX) {
                    continue;
                }
                const int minY = std::max(0, int(std::floor(std::min({p0.y, p1.y, p2.y}))));
                const int maxY = std::min(maxCoord, int(std::ceil(std::max({p0.y, p1.y, p2.y}))));
                if (minY > maxY) {
                    continue;
                }
                double area = (double(p1.x) - double(p0.x)) * (double(p2.y) - double(p0.y)) -
                              (double(p1.y) - double(p0.y)) * (double(p2.x) - double(p0.x));
                if (std::abs(area) < 1e-8) {
                    continue;
                }
                if (area < 0.0) {
                    std::swap(p1, p2);
                    area = -area;
                }
                const double invArea = 1.0 / area;
                for (int py = minY; py <= maxY; ++py) {
                    const double cy = double(py) + 0.5;
                    float* rowPtr = tile + size_t(py) * tileRes;
                    for (int px = minX; px <= maxX; ++px) {
                        const double cx = double(px) + 0.5;
                        const double w0 = (double(p2.x) - double(p1.x)) * (cy - double(p1.y)) -
                                          (double(p2.y) - double(p1.y)) * (cx - double(p1.x));
                        if (w0 < -1e-6) { continue; }
                        const double w1 = (double(p0.x) - double(p2.x)) * (cy - double(p2.y)) -
                                          (double(p0.y) - double(p2.y)) * (cx - double(p2.x));
                        if (w1 < -1e-6) { continue; }
                        const double w2 = (double(p1.x) - double(p0.x)) * (cy - double(p0.y)) -
                                          (double(p1.y) - double(p0.y)) * (cx - double(p0.x));
                        if (w2 < -1e-6) { continue; }
                        const float z = std::max(
                            0.0f, float((w0 * double(p0.z) + w1 * double(p1.z) + w2 * double(p2.z)) * invArea));
                        if (z < rowPtr[px]) {
                            rowPtr[px] = z;
                        }
                    }
                }
            }
        }
    }
    return true;
}
void collectStrandSceneLights(const RenderWorld* world, float3 groomCenter, uint32_t maxDomViews,
                              std::vector<StrandSceneLight>& outLights,
                              std::vector<StrandDomLightCandidate>* outDomViews = nullptr)
{
    outLights.clear();
    if (outDomViews) {
        outDomViews->clear();
    }
    if (!world) {
        return;
    }
    const auto unit = [](float3 v, float3 fallback) { return dot(v, v) > 1e-12f ? normalize(v) : fallback; };
    struct ScoredLight
    {
        size_t outIndex = 0;
        float score = 0.0f;
        float3 toLight{0.4f, 0.5f, 1.0f};
    };
    std::vector<ScoredLight> scored;

    // 1. Celestial directional lights (sun / moon)
    const auto celestials = buildCelestialLightRecords(world->environmentSnapshot());
    for (const GPUCelestialLight& c : celestials) {
        if ((c.flags & kGPUCelestialLightEnabled) == 0u || outLights.size() >= kMaxStrandSceneLights) {
            continue;
        }
        const float lum = color::luminance({c.irradiance[0], c.irradiance[1], c.irradiance[2]});
        if (!std::isfinite(lum) || lum <= 0.0f) {
            continue;
        }
        StrandSceneLight l{};
        l.directionType[0] = c.direction[0];
        l.directionType[1] = c.direction[1];
        l.directionType[2] = c.direction[2];
        l.directionType[3] = 0.0f; // directional
        l.colorShadow[0] = c.irradiance[0];
        l.colorShadow[1] = c.irradiance[1];
        l.colorShadow[2] = c.irradiance[2];
        l.colorShadow[3] = 0.35f;
        const size_t idx = outLights.size();
        outLights.push_back(l);
        scored.push_back({idx, lum, unit({-c.direction[0], -c.direction[1], -c.direction[2]}, {0.0f, 1.0f, 0.0f})});
    }

    // 2. Scene punctual lights (point & spot) and studio area rect lights
    const scene::LightingSettings lighting = resolveSceneLighting(world->scene(), world);
    const auto punctuals = buildPunctualLightRecords(world->scene(), lighting);
    for (size_t i = 1; i < punctuals.size() && outLights.size() < kMaxStrandSceneLights; ++i) {
        const GPUPunctualLight& pl = punctuals[i];
        if (pl.directionType[3] < 0.5f) {
            continue;
        }
        const float3 pos{pl.positionRange[0], pl.positionRange[1], pl.positionRange[2]};
        const float3 dir{pl.directionType[0], pl.directionType[1], pl.directionType[2]};
        const float3 rgb{pl.colorIntensity[0] * pl.colorIntensity[3],
                         pl.colorIntensity[1] * pl.colorIntensity[3],
                         pl.colorIntensity[2] * pl.colorIntensity[3]};
        const float lum = color::luminance({rgb.x, rgb.y, rgb.z});
        if (!std::isfinite(lum) || lum <= 0.0f) {
            continue;
        }
        const float3 delta = pos - groomCenter;
        const float distSq = std::max(dot(delta, delta), 0.16f);
        const float3 toLight = unit(delta, {0.0f, 1.0f, 0.0f});
        float score = lum / distSq;
        if (pl.directionType[3] > 1.5f) {
            const float cosTheta = dot(-toLight, dir);
            const float cone = std::clamp((cosTheta - pl.spot[1]) / std::max(pl.spot[0] - pl.spot[1], 1e-5f), 0.0f, 1.0f);
            score *= cone * cone;
        }
        StrandSceneLight l{};
        std::memcpy(l.positionRange, pl.positionRange, sizeof(l.positionRange));
        std::memcpy(l.directionType, pl.directionType, sizeof(l.directionType));
        l.colorShadow[0] = rgb.x;
        l.colorShadow[1] = rgb.y;
        l.colorShadow[2] = rgb.z;
        l.colorShadow[3] = 0.35f;
        l.spotOrHalfWidth[0] = pl.spot[0];
        l.spotOrHalfWidth[1] = pl.spot[1];
        const size_t idx = outLights.size();
        outLights.push_back(l);
        scored.push_back({idx, score, toLight});
    }

    if (auto rects = buildRectLightRecords(lighting.rectLights); rects) {
        for (const GPURectLight& rl : *rects) {
            if (outLights.size() >= kMaxStrandSceneLights) {
                break;
            }
            const float3 pos{rl.positionRange[0], rl.positionRange[1], rl.positionRange[2]};
            const float3 dir{rl.direction[0], rl.direction[1], rl.direction[2]};
            const float3 hw{rl.halfWidth[0], rl.halfWidth[1], rl.halfWidth[2]};
            const float3 hh{rl.halfHeight[0], rl.halfHeight[1], rl.halfHeight[2]};
            const float area = (2.0f * std::sqrt(dot(hw, hw))) * (2.0f * std::sqrt(dot(hh, hh)));
            const float lum = color::luminance({rl.radiance[0], rl.radiance[1], rl.radiance[2]});
            if (!std::isfinite(lum) || lum <= 0.0f || area <= 0.0f) {
                continue;
            }
            const float3 delta = pos - groomCenter;
            const float distSq = std::max(dot(delta, delta), 0.16f);
            const float3 toLight = unit(delta, {0.0f, 1.0f, 0.0f});
            const float facing = std::max(dot(-toLight, dir), 0.05f);
            const float score = lum * area * facing / (distSq + area / std::numbers::pi_v<float>);
            StrandSceneLight l{};
            std::memcpy(l.positionRange, rl.positionRange, sizeof(l.positionRange));
            l.directionType[0] = dir.x;
            l.directionType[1] = dir.y;
            l.directionType[2] = dir.z;
            l.directionType[3] = 3.0f; // rect area light
            l.colorShadow[0] = rl.radiance[0];
            l.colorShadow[1] = rl.radiance[1];
            l.colorShadow[2] = rl.radiance[2];
            l.colorShadow[3] = 0.35f;
            std::memcpy(l.spotOrHalfWidth, rl.halfWidth, sizeof(l.spotOrHalfWidth));
            std::memcpy(l.halfHeight, rl.halfHeight, sizeof(l.halfHeight));
            l.spotOrHalfWidth[3] = 0.0f;
            l.halfHeight[3] = 0.0f;
            const size_t idx = outLights.size();
            outLights.push_back(l);
            scored.push_back({idx, score, toLight});
        }
    }

    if (!scored.empty()) {
        std::stable_sort(scored.begin(), scored.end(), [](const ScoredLight& a, const ScoredLight& b) {
            return a.score > b.score;
        });
        const uint32_t domSlots =
            std::min<uint32_t>(std::clamp(maxDomViews, 1u, kStrandMaxDomViews), uint32_t(scored.size()));
        float totalScore = 0.0f;
        for (uint32_t v = 0; v < domSlots; ++v) {
            totalScore += std::max(scored[v].score, 0.0f);
        }
        for (uint32_t v = 0; v < domSlots; ++v) {
            const float w = totalScore > 1e-8f ? (std::max(scored[v].score, 0.0f) / totalScore)
                                               : (1.0f / float(domSlots));
            StrandSceneLight& target = outLights[scored[v].outIndex];
            target.colorShadow[3] = 1.0f;
            target.spotOrHalfWidth[3] = float(v + 1u); // 1-based DOM Atlas view index
            target.halfHeight[3] = w;
            if (outDomViews) {
                outDomViews->push_back({scored[v].toLight, w});
            }
        }
    }
}
void readFloat3(const RenderGraphProperties& p, const char* key, float3 fallback, float* out3)
{
    if (p.contains(key) && p.at(key).is_array() && p.at(key).size() >= 3) {
        for (size_t i = 0; i < 3; ++i) {
            const float v = p.at(key)[i].get<float>();
            out3[i] = std::isfinite(v) ? v : (i == 0 ? fallback.x : (i == 1 ? fallback.y : fallback.z));
        }
        return;
    }
    store3(out3, fallback);
}
bool upload(Buffer* buffer, const void* data, size_t size)
{
    if (size == 0) {
        return true;
    }
    void* mapped = buffer->map();
    if (!mapped) {
        return false;
    }
    std::memcpy(mapped, data, size);
    buffer->flush({0, size});
    buffer->unmap();
    return true;
}
bool readBuffer(Buffer* buffer, void* data, size_t size)
{
    if (size == 0) {
        return true;
    }
    void* mapped = buffer->map();
    if (!mapped) {
        return false;
    }
    buffer->invalidate({0, size});
    std::memcpy(data, mapped, size);
    buffer->unmap();
    return true;
}
uint64_t strandHiZTotalElements(uint32_t width, uint32_t height)
{
    uint64_t total = 0;
    uint32_t w = std::max(1u, (width + 3u) / 4u);
    uint32_t h = std::max(1u, (height + 3u) / 4u);
    for (uint32_t mip = 0; mip < 6u; ++mip) {
        total += uint64_t(w) * h;
        w = std::max(1u, (w + 1u) >> 1u);
        h = std::max(1u, (h + 1u) >> 1u);
    }
    return total;
}
Result<> computeBarrier(CommandBuffer& commands)
{
    const MemoryBarrierDesc memory{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
    return commands.synchronize({.memory = {&memory, 1}});
}
Result<> computeToIndirectBarrier(CommandBuffer& commands)
{
    const MemoryBarrierDesc memory{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::DrawIndirect | PipelineStageBits::ComputeShader,
                  AccessBits::IndirectRead | AccessBits::ShaderRead | AccessBits::ShaderWrite}};
    return commands.synchronize({.memory = {&memory, 1}});
}
Result<> transferToShadersBarrier(CommandBuffer& commands)
{
    const MemoryBarrierDesc memory{
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader |
                      PipelineStageBits::ComputeShader,
                  AccessBits::ShaderRead}};
    return commands.synchronize({.memory = {&memory, 1}});
}
Result<> computeToMeshGraphicsBarrier(CommandBuffer& commands)
{
    const MemoryBarrierDesc memory{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader |
                      PipelineStageBits::ComputeShader,
                  AccessBits::ShaderRead | AccessBits::ShaderWrite}};
    return commands.synchronize({.memory = {&memory, 1}});
}
Result<> fragmentToComputeBarrier(CommandBuffer& commands)
{
    const MemoryBarrierDesc memory{
        .before = {PipelineStageBits::FragmentShader | PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
    return commands.synchronize({.memory = {&memory, 1}});
}
Result<> depthWriteToReadBarrier(CommandBuffer& commands)
{
    const MemoryBarrierDesc memory{
        .before = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite},
        .after = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead}};
    return commands.synchronize({.memory = {&memory, 1}});
}
bool shouldUseMeshShaderRaster(const RenderGraphProperties& p, uint32_t segCap)
{
    const std::string mode = p.value("rasterMode", std::string("compute"));
    if (mode == "meshShader") {
        return true;
    }
    if (mode == "auto") {
        return segCap > 262144u;
    }
    return false;
}
uint32_t resolvePpllNodeBudget(const RenderGraphProperties& p)
{
    return uint32_t(std::clamp(
        p.value("ppllNodeBudget", int(kStrandDefaultPpllNodes)), 65536, int(kStrandMaxPpllNodes)));
}
Result<> stageAndCopy(Device& device, CommandBuffer& commands, Buffer* dst, uint64_t dstOffset, const void* data,
                      size_t size, bool& wroteTransfer)
{
    if (size == 0) {
        return {};
    }
    auto stagingResult = device.createBuffer(BufferDesc{
        .size = size,
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
    });
    if (!stagingResult || !*stagingResult) {
        return makeError(stagingResult ? Error::Failure : stagingResult.error());
    }
    std::shared_ptr<Buffer> staging(std::move(*stagingResult));
    if (!upload(staging.get(), data, size)) {
        return makeError(Error::Failure);
    }
    if (auto retained = commands.retainResource(staging); !retained) {
        return retained;
    }
    commands.hostWriteBarrier();
    const auto srcSlice = staging->slice({0, size});
    const auto dstSlice = dst->slice({dstOffset, size});
    if (!srcSlice || !dstSlice) {
        return makeError(Error::InvalidArgument);
    }
    if (auto copied = commands.copyBuffer(*srcSlice, *dstSlice); !copied) {
        return copied;
    }
    wroteTransfer = true;
    return {};
}

class StrandPass final : public RenderGraphPass
{
public:
    explicit StrandPass(bool lighting) : lighting_(lighting) {}
    RenderGraphPassKind kind() const override
    {
        return lighting_ ? RenderGraphPassKind::Compute : RenderGraphPassKind::Unsafe;
    }
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        if (!lighting_) {
            if (properties().value("useSceneGrooms", false)) {
                static constexpr std::array required{GroomSubsystem::kSubsystemId};
                return required;
            }
            return {};
        }
        static constexpr std::array required{EnvironmentLightingSubsystem::kSubsystemId};
        return required;
    }
    Result<> declareResourceRequests(const RenderGraphResourceRequestContext& context,
                                     RenderGraphResourceRequestBuilder& builder, std::string& log) override
    {
        if (!lighting_ || !properties().value("useEnvironmentLighting", false)) {
            return {};
        }
        return declareLumenSky(context, builder, log);
    }
    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        RenderPassReflection r;
        if (!lighting_) {
            uint32_t segCap = 0u;
            if (properties().value("useSceneGrooms", false)) {
                const scene::Scene* scene =
                    context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
                const uint32_t requested = uint32_t(std::clamp(
                    properties().value("maxSegments", 65536),
                    int(kDefaultSegmentCapacity),
                    int(scene::kMaxStrandSegments)));
                const uint32_t sceneCount = GroomSubsystem::peekSceneSegmentCount(scene);
                segCap = std::clamp(std::max(requested, sceneCount), kDefaultSegmentCapacity, scene::kMaxStrandSegments);
            }
            else {
                segCap = peekStrandSegmentCapacity(properties());
            }
            const bool meshMode = shouldUseMeshShaderRaster(properties(), segCap);
            const uint32_t tileX = tileGridDim(context.width);
            const uint32_t tileY = tileGridDim(context.height);
            const uint64_t tileTotal = uint64_t(tileX) * tileY;
            const uint64_t prefixBlocks = (tileTotal + 255ull) / 256ull;
            const uint64_t tileMetaWords = tileTotal * 3ull + 1ull + prefixBlocks;
            const uint32_t tileEntries = meshMode ? 64u : tileEntryBudget(context.width, context.height, segCap);
            const uint64_t domPixels = uint64_t(kStrandDomResolution) * kStrandDomResolution * kStrandMaxDomViews;

            const bool zeroCopySim = properties().value("zeroCopySimulatedSegments", false);
            r.addBufferOutput("segments")
                .buffer((zeroCopySim ? 1ull : uint64_t(segCap)) * kStrandSegmentTotalStride, 16u)
                .transferWrite()
                .stageAccess(RenderGraphResourceAccess::BufferStorageRead);
            r.addBufferOutput("materials")
                .buffer(kMaxMaterials * sizeof(SceneMaterialData), sizeof(SceneMaterialData))
                .transferWrite()
                .stageAccess(RenderGraphResourceAccess::BufferStorageRead);
            auto& frame = r.addBufferOutput("frame").buffer(sizeof(StrandFrame), sizeof(StrandFrame)).shaderRead();
            frame.memoryLocation = MemoryLocation::HostUpload;
            r.addBufferOutput("projectedSegments")
                .buffer((meshMode ? 1ull : uint64_t(segCap)) * sizeof(StrandProjectedSegment), sizeof(StrandProjectedSegment))
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            r.addBufferOutput("records")
                .buffer(uint64_t(context.width) * context.height * capacity(properties()) *
                            sizeof(StrandVisibilityRecord),
                        sizeof(StrandVisibilityRecord))
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            r.addBufferOutput("tileMeta")
                .buffer((meshMode ? 16ull : tileMetaWords) * sizeof(uint32_t), sizeof(uint32_t))
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            r.addBufferOutput("tileSegments")
                .buffer(uint64_t(tileEntries) * sizeof(uint32_t), sizeof(uint32_t))
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            if (meshMode) {
                const uint64_t headWords =
                    uint64_t(context.width) * context.height * 2ull +
                    uint64_t(kStrandPpllShardCount + 1u) * kStrandPpllShardStride;
                const uint32_t ppllBudget = resolvePpllNodeBudget(properties());
                r.addBufferOutput("ppllHeads", "Interleaved per-pixel PPLL {head|count, minDepth} + 128-shard padded allocator/overflow counters")
                    .buffer(headWords * sizeof(uint32_t), sizeof(uint32_t))
                    .storageWrite()
                    .transient(RenderGraphInitialization::FullOverwrite);
                r.addBufferOutput("ppllNodes", "Per-pixel linked-list hair visibility fragments (16 B/node)")
                    .buffer(uint64_t(ppllBudget) * sizeof(StrandPpllNode), 16u)
                    .storageWrite()
                    .transient(RenderGraphInitialization::FullOverwrite);
                auto& ppllDepth = r.addTextureOutput("ppllDepth", "Attachment target for hardware Mesh Shader PPLL raster")
                                      .depthStencilWrite()
                                      .transient(RenderGraphInitialization::FullOverwrite);
                ppllDepth.format = Format::D32Sfloat;
            }
            r.addBufferOutput("domDepth")
                .buffer(domPixels * sizeof(uint32_t), sizeof(uint32_t))
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            r.addBufferOutput("domOpacity")
                .buffer(domPixels * 16ull, 16u)
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            auto& opaqueDom = r.addTextureOutput("opaqueDomDepth", "Multi-view 2x2 hardware depth-only opaque shadow atlas")
                                  .texture2D(kStrandDomResolution * 2u, kStrandDomResolution * 2u)
                                  .depthStencilWrite()
                                  .transient(RenderGraphInitialization::FullOverwrite);
            opaqueDom.format = Format::D32Sfloat;
            opaqueDom.matchOutputExtent = false;
            r.addBufferOutput("opaqueHiZ")
                .buffer(strandHiZTotalElements(context.width, context.height) * 2ull * sizeof(float), sizeof(float))
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            r.addBufferOutput("sortIndirectArgs")
                .buffer(9ull * sizeof(uint32_t), sizeof(uint32_t))
                .storageWrite()
                .stageAccess(RenderGraphResourceAccess::BufferIndirectRead)
                .transient(RenderGraphInitialization::FullOverwrite);
            r.addBufferOutput("sortTiles")
                .buffer(std::max<uint64_t>(tileTotal, 1ull) * 3ull * sizeof(uint32_t), sizeof(uint32_t))
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
            auto& counts =
                r.addTextureOutput("counts", "retained, overflow, candidate count, history valid").storageWrite();
            counts.format = Format::RGBA32Uint;
            if (properties().value("exportFrontPosition", false)) {
                auto& frontPos =
                    r.addTextureOutput("frontPosition", "Front-most strand world position (xyz, w=1 valid) for Lumen probes")
                        .storageWrite()
                        .transient(RenderGraphInitialization::FullOverwrite);
                frontPos.format = Format::RGBA32Sfloat;
                frontPos.usage = frontPos.usage | TextureUsageBits::Sampled;
            }
            if (properties().value("exportStrandDepth", false)) {
                auto& strandDepth =
                    r.addTextureOutput("strandDepth", "Reversed-Z dense strand depth for LumenScreenTrace closestHZB")
                        .storageWrite()
                        .transient(RenderGraphInitialization::FullOverwrite);
                strandDepth.format = Format::R32Sfloat;
                strandDepth.usage = strandDepth.usage | TextureUsageBits::Sampled;
            }
            r.addTextureInput("opaqueDepth", "Optional positive linear view-space Z, same camera/extent")
                .sampledRead()
                .setOptional();
            r.addBufferInput("rasterInfo", "Optional VBuffer frame camera & Halton jitter")
                .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
                .shaderRead()
                .setOptional();
            r.addBufferInput("simulatedSegments", "Optional GPU-simulated Hot+Cold strand segments from GroomInterpolateStrandsPass")
                .storageRead()
                .stageAccess(RenderGraphResourceAccess::BufferTransferRead)
                .setOptional();
        }
        else {
            for (const char* name : {"segments", "materials", "frame", "records"}) {
                r.addBufferInput(name).storageRead();
            }
            r.addBufferInput("domDepth").storageRead().setOptional();
            r.addBufferInput("domOpacity").storageRead().setOptional();
            r.addTextureInput("opaqueDomDepth").sampledRead().setOptional().matchOutputExtent = false;
            r.addAccelerationStructureInput(
                 "accelerationStructure",
                 "Optional Scene TLAS (with Groom Curve BLAS) for Blackwell LSS RayQuery soft shadows & online fine-tuning")
                .accelerationStructureRead()
                .setOptional();
            auto& optContextIn = r.addTextureInput(
                                      "opticalContextLut",
                                      "Optional external 48^3 RGBA16F Lebedev-14 optical context LUT")
                                     .texture3D(0, 0, 0)
                                     .sampledRead()
                                     .setOptional();
            optContextIn.format = Format::RGBA16Sfloat;
            optContextIn.matchOutputExtent = false;
            r.addTextureInput("counts").storageRead().format = Format::RGBA32Uint;
            r.addTextureInput("opaqueColor", "Scene-linear opaque background").sampledRead().setOptional();
            r.addTextureInput("opaqueDepth", "Optional opaque depth for Hair->Opaque contact shadow")
                .sampledRead()
                .setOptional();
            r.addTextureInput("opaqueMotion", "Optional unjittered current-to-previous UV motion from Deferred")
                .sampledRead()
                .setOptional();
            for (const char* name : {"giAmbient", "giDirectional"}) {
                auto& field = r.addTextureInput(name, "Optional LumenTranslucencyVolume 3D SH1 GI volume")
                                  .texture3D(0, 0, 0)
                                  .sampledRead()
                                  .setOptional();
                field.format = Format::RGBA16Sfloat;
                field.matchOutputExtent = false;
            }
            auto& giGrid = r.addBufferInput("giGrid", "Optional LumenTranslucencyVolume log-depth mapping (B, O, S, activeSlices)")
                               .buffer(16, 16)
                               .shaderRead()
                               .setOptional();
            giGrid.memoryLocation = MemoryLocation::HostUpload;
            r.addBufferInput("cacheIndirection", "Optional LumenRadianceCache clipmap cell-to-probe indirection")
                .buffer(0, sizeof(uint32_t))
                .storageRead()
                .setOptional();
            r.addBufferInput("cacheClipmaps", "Optional LumenRadianceCache clipmap geometry and atlas layout")
                .buffer(0, 48u)
                .storageRead()
                .setOptional();
            auto& cacheRadiance =
                r.addTextureInput("cacheRadiance", "Optional LumenRadianceCache bordered octahedral radiance atlas")
                    .sampledRead()
                    .setOptional();
            cacheRadiance.format = Format::RGBA16Sfloat;
            cacheRadiance.matchOutputExtent = false;
            const Format hdrFormat = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
            auto& colorOut =
                r.addTextureOutput("color").storageWrite().transient(RenderGraphInitialization::FullOverwrite);
            colorOut.format = hdrFormat;
            colorOut.colorEncoding = DisplayColorEncoding::SceneLinear;
            auto& motionOut =
                r.addTextureOutput("motion").storageWrite().transient(RenderGraphInitialization::FullOverwrite);
            motionOut.format = Format::RGBA32Sfloat;
            motionOut.colorEncoding = DisplayColorEncoding::SceneLinear;
            r.addTextureOutput("identity", "uint strand ID, segment ID, float bits: root-to-tip, coverage")
                .storageWrite()
                .format = Format::RGBA32Uint;
            if (properties().value("exportTemporalLayers", false)) {
                auto& baseColor = r.addTextureOutput(
                                       "baseColor", "Scene-linear HDR core hair + opaque background for TAA/DLSS-SR")
                                      .storageReadWrite()
                                      .transient(RenderGraphInitialization::FullOverwrite);
                baseColor.format = hdrFormat;
                baseColor.colorEncoding = DisplayColorEncoding::SceneLinear;
                baseColor.usage = baseColor.usage | TextureUsageBits::Sampled | TextureUsageBits::TransferSource;

                auto& fringeColor = r.addTextureOutput(
                                         "fringeColor", "Premultiplied low-opacity flyaway fringe for post-TAA/DLSS composite")
                                        .storageWrite()
                                        .transient(RenderGraphInitialization::FullOverwrite);
                fringeColor.format = Format::RGBA16Sfloat;
                fringeColor.colorEncoding = DisplayColorEncoding::SceneLinear;

                auto& primaryDepth = r.addTextureOutput(
                                          "depth", "Standard [0,1] hardware depth (core hair / opaque) for TAA/DLSS-SR")
                                         .storageReadWrite()
                                         .transient(RenderGraphInitialization::FullOverwrite);
                primaryDepth.format = Format::R32Sfloat;
                primaryDepth.usage = primaryDepth.usage | TextureUsageBits::Sampled;

                auto& motionVectors = r.addTextureOutput(
                                           "motionVectors", "Unjittered current-to-previous UV motion for TAA/DLSS-SR")
                                          .storageReadWrite()
                                          .transient(RenderGraphInitialization::FullOverwrite);
                motionVectors.format = Format::RG16Sfloat;
                motionVectors.usage = motionVectors.usage | TextureUsageBits::Sampled;
            }
            const uint64_t tile8Total =
                uint64_t(std::max(1u, (context.width + 7u) / 8u)) * std::max(1u, (context.height + 7u) / 8u);
            r.addBufferOutput("lightingIndirectArgs")
                .buffer(12ull * sizeof(uint32_t), sizeof(uint32_t))
                .storageWrite()
                .stageAccess(RenderGraphResourceAccess::BufferIndirectRead)
                .transient(RenderGraphInitialization::FullOverwrite);
            r.addBufferOutput("lightingTiles")
                .buffer(tile8Total * 4ull * sizeof(uint32_t), sizeof(uint32_t))
                .storageWrite()
                .transient(RenderGraphInitialization::FullOverwrite);
        }
        return r;
    }
    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        if (!lighting_) { return; }
        float preExposure = 1.0f;
        if (preExposedHdrEnabled()) {
            if (const auto* opaque = context.input("opaqueColor");
                opaque != nullptr && std::isfinite(opaque->hdrPreExposure) && opaque->hdrPreExposure > 0.0f) {
                preExposure = opaque->hdrPreExposure;
            } else {
                preExposure = computeSceneHdrPreExposure(context.world(), context.runtimeScene());
            }
        }
        if (auto* color = context.output("color")) {
            color->hdrPreExposure = preExposure;
        }
        if (auto* baseColor = context.output("baseColor")) {
            baseColor->hdrPreExposure = preExposure;
        }
        if (auto* fringeColor = context.output("fringeColor")) {
            fringeColor->hdrPreExposure = preExposure;
        }
    }
    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        if (lighting_) {
            return {runtimeEnumSetting("overflowPolicy", "Overflow Policy", "diagnostic",
                                       {{"Magenta + counts", "diagnostic"}, {"Nearest layers + counts", "nearest"}}),
                    runtimeBoolSetting("shadows", "Strand Shadows", true, true),
                    runtimeEnumSetting("shadowMode", "Shadow Mode", "auto",
                                       {{"Auto (DOM > 64 segs)", "auto"},
                                        {"Deep Opacity Map (DOM)", "deepOpacityMap"},
                                        {"Analytic Ray-Cylinder", "analytic"},
                                        {"Blackwell LSS RayQuery (Soft-Sun ST)", "lssRayQuery"}}),
                    runtimeEnumSetting("lssFilterMode", "LSS Shadow Filter", "spatiotemporal",
                                       {{"Off (Raw 1-Ray)", "off"},
                                        {"Spatial 3x3 Bilateral", "spatial"},
                                        {"Temporal Reprojection", "temporal"},
                                        {"Spatio-Temporal (Recommended)", "spatiotemporal"}}),
                    runtimeBoolSetting("lssSunAngleAuto", "LSS Auto Soft-Sun Cone from HDRI", true, true),
                    runtimeFloatSetting("lssSunAngleDeg", "LSS Manual Soft-Sun Half-Angle (deg)", 1.5f, 0.0f, 8.0f),
                    runtimeIntSetting("lssMaxHistLen", "LSS Temporal Max History Frames", 32, 1, 63),
                    runtimeEnumSetting("bcsdfMode", "Hair BCSDF Mode", "adaptive",
                                       {{"Adaptive (FarField subpixel)", "adaptive"},
                                        {"Near-Field Chiang (4-pt)", "chiang"},
                                        {"Far-Field BCSDF (1-pt)", "farField"}}),
                    runtimeBoolSetting("useEnvironmentLighting", "Use Scene HDRI IBL", false, true),
                    runtimeBoolSetting("envBackground", "Show HDRI Sky Background", true, true),
                    runtimeBoolSetting("useSceneLights", "Use Real-Time Scene Lights", false, true),
                    runtimeFloatSetting("sceneLightScale", "Scene Lights Scale", 1.0f, 0.0f, 10.0f),
                    runtimeFloatSetting("envIntensity", "HDRI IBL Intensity", 1.0f, 0.0f, 10.0f),
                    runtimeFloatSetting("envSpecularScale", "HDRI Specular (R/TRT) Scale", 1.0f, 0.0f, 5.0f),
                    runtimeFloatSetting("envTransmissionScale", "HDRI Backlit (TT) Scale", 1.0f, 0.0f, 5.0f),
                    runtimeFloatSetting("envMultiScatterScale", "HDRI Multi-Scatter SH Scale", 1.0f, 0.0f, 5.0f),
                    runtimeFloatSetting("lumenGiIntensity", "Lumen GI Intensity", 1.0f, 0.0f, 5.0f),
                    runtimeFloatSetting("lightIntensity", "Key Light Intensity", 3.0f, 0.0f, 30.0f),
                    runtimeFloatSetting("rimIntensity", "Rim Backlight Intensity", 0.0f, 0.0f, 20.0f),
                    runtimeFloatSetting("multiScatter", "Dual-Scattering Multi-Scatter", 0.55f, 0.0f, 1.0f),
                    runtimeFloatSetting("shadowDensity", "DOM Shadow Density", 1.25f, 0.1f, 6.0f),
                    runtimeFloatSetting("opaqueHeadShadow", "Opaque Head->Hair Shadow", 0.0f, 0.0f, 1.0f),
                    runtimeFloatSetting("hairOnOpaqueShadow", "Hair->Head Contact Shadow", 0.0f, 0.0f, 1.0f),
                    runtimeFloatSetting("hairOnOpaqueShadowFloor", "Hair->Head Shadow Ambient Floor", 0.36f, 0.0f, 0.9f),
                    runtimeFloatSetting("scalpContactAO", "Scalp & Cheek Contact AO", 0.0f, 0.0f, 1.0f),
                    runtimeFloatSetting("opaqueShadowBias", "Opaque Shadow Bias (m)", 0.016f, 0.002f, 0.08f),
                    runtimeFloatSetting("rootAO", "Root-to-Tip AO", 0.0f, 0.0f, 0.9f),
                    runtimeFloatSetting("strandVariation", "Per-Strand Variation", 0.0f, 0.0f, 1.0f),
                    [] {
                        auto s = runtimeBoolSetting("exportTemporalLayers", "Export Core/Fringe TAA & DLSS Layers", false, true);
                        s.rebuildGraph = true;
                        return s;
                    }(),
                    runtimeBoolSetting("publishScreenTraceHistory", "Publish Lumen ScreenTrace History", false, true),
                    runtimeFloatSetting("strandDepthOpacityThreshold", "ScreenTrace Hair Opacity Threshold", 0.35f, 0.05f, 0.95f),
                    runtimeFloatSetting("coreOpacityThreshold", "Core Hair Opacity Threshold", 0.50f, 0.0f, 0.95f),
                    runtimeFloatSetting("coreTransitionBand", "Core/Fringe Transition Band", 0.08f, 0.0f, 0.25f),
                    runtimeEnumSetting("multiScatterMode", "Multiple Scattering Mode", "dualScattering",
                                       {{"Dual-Scattering (Zinke 2008)", "dualScattering"},
                                        {"Neural Hair MS (64-Bounce MC MLP)", "neural"},
                                        {"Split Compare (Dual | Neural)", "splitCompare"}}),
                    runtimeEnumSetting("neuralProfile", "Neural Hair MLP Profile", "balanced",
                                       {{"Perf (2x16)", "perf"},
                                        {"Balanced (2x32)", "balanced"},
                                        {"Quality (4x64)", "quality"}}),
                    runtimeEnumSetting("neuralBackend", "Neural Hair Backend", "auto",
                                       {{"Auto (CoopVec if supported)", "auto"},
                                        {"CoopVec (VK_NV_cooperative_vector)", "coopVec"},
                                        {"Portable (Packed FP16 HFMA2)", "portable"}}),
                    runtimeEnumSetting("neuralLayerStrategy", "Neural Multi-Layer Strategy", "cached",
                                       {{"Cached (8mm / Tangent Coherent)", "cached"},
                                        {"All Layers (Reference)", "allLayers"},
                                        {"Front Layer Only (Fastest)", "frontOnly"}}),
                    runtimeEnumSetting("neuralDebugView", "Neural Hair Debug View", "none",
                                       {{"None", "none"},
                                        {"DOM Tau Light", "tauLight"},
                                        {"DOM Tau Near", "tauNear"},
                                        {"3D LUT Tau Avg", "tauAvg"},
                                        {"Neural Phi MS (RGB)", "phiMs"},
                                        {"Neural Psi Env (RGB)", "psiEnv"},
                                        {"Diff Heatmap (Neural vs Dual)", "diffHeatmap"},
                                        {"Signed Back Transmittance (-wo)", "signedBack"},
                                        {"LSS Shadow & Penumbra", "lssShadow"}}),
                    runtimeBoolSetting("neuralRimMs", "Neural 2nd Pass for Rim/Secondary Light", false, true),
                    runtimeBoolSetting("neuralOnlineTrain", "Online GPU Fine-Tuning (CoopVec + LSS PT)", false, true),
                    runtimeBoolSetting("neuralOnlinePaused", "Online Fine-Tuning Pause", false, true),
                    runtimeBoolSetting("neuralOnlineUseAdapted", "Use Adapted Weights (Base vs Adapted A/B)", true, true),
                    runtimeIntSetting("neuralOnlineSamples", "Online PT Samples / Step", 4096, 1024, 8192),
                    runtimeIntSetting("neuralOnlineMaxBounces", "Online PT Max Bounces", 20, 8, 32),
                    runtimeIntSetting("neuralOnlineSteps", "Online Step Budget (0 = Continuous)", 0, 0, 10000),
                    runtimeFloatSetting("neuralOnlineLearningRate", "Online AdamW Base LR", 3e-4f, 1e-5f, 1e-2f),
                    runtimeFloatSetting("neuralOnlineAnchorLambda", "Online Base Anchor Lambda", 1e-3f, 0.0f, 0.1f),
                    runtimeActionCounterSetting("neuralOnlineResetSerial", "Reset Adapted Weights to Base", true),
                    runtimeFloatSetting("neuralSplitPos", "Neural Split Position", 0.50f, 0.0f, 1.0f),
                    runtimeFloatSetting("neuralDomTauScale", "Neural DOM Tau Scale", 1.0f, 0.1f, 4.0f),
                    runtimeFloatSetting("neuralContextDensityScale", "Neural 3D Context Scale", 1.0f, 0.1f, 4.0f),
                    runtimeFloatSetting("neuralMsScale", "Neural Direct MS Scale", 1.0f, 0.0f, 3.0f),
                    runtimeFloatSetting("neuralEnvScale", "Neural Env Scatter Scale", 1.0f, 0.0f, 3.0f),
                    runtimeFloatSetting("neuralDiffGain", "Neural Diff Heatmap Gain", 4.0f, 0.5f, 32.0f)};
        }
        auto cap = runtimeIntSetting("capacity", "Layers per Pixel", 4, 1, 8, true);
        cap.rebuildGraph = true;
        auto useSceneGrooms = runtimeBoolSetting("useSceneGrooms", "Use Scene GroomSubsystem Instances", false, true);
        useSceneGrooms.rebuildGraph = true;
        auto rasterMode = runtimeEnumSetting("rasterMode", "Rasterizer Backend", "compute",
                                             {{"Compute 8x8 Tile Binning", "compute"},
                                              {"Hardware Task+Mesh Shader + PPLL (1M+ Segs)", "meshShader"},
                                              {"Auto (Mesh Shader > 256K Segs)", "auto"}});
        rasterMode.rebuildGraph = true;
        auto ppllBudget = runtimeIntSetting("ppllNodeBudget", "PPLL Fragment Pool Size",
                                            int(kStrandDefaultPpllNodes), 65536, int(kStrandMaxPpllNodes));
        ppllBudget.rebuildGraph = true;
        auto exportFrontPos = runtimeBoolSetting("exportFrontPosition", "Export Front Strand World Position", false, true);
        exportFrontPos.rebuildGraph = true;
        auto exportStrandDepth = runtimeBoolSetting("exportStrandDepth", "Export Dense Strand Depth (Lumen HZB)", false, true);
        exportStrandDepth.rebuildGraph = true;
        std::vector<RenderGraphRuntimeSetting> settings{
            cap, useSceneGrooms, rasterMode, ppllBudget, exportFrontPos, exportStrandDepth,
            runtimeFloatSetting("strandDepthOpacityThreshold", "ScreenTrace Hair Opacity Threshold", 0.35f, 0.05f, 0.95f),
            runtimeFloatSetting("phase", "Groom Phase", 0, -6.2832f, 6.2832f),
            runtimeFloatSetting("density", "Strand LOD Density", 1, 0, 1),
            runtimeFloatSetting("amplitude", "Motion Amplitude", 0.15f, 0, 1),
            runtimeBoolSetting("temporalJitter", "Sub-Pixel Temporal Jitter (TAA/DLSS)", false, true),
            runtimeBoolSetting("useSceneLights", "Track Top Scene Lights for DOM Atlas", false, true),
            runtimeIntSetting("maxDomLights", "Multi-Light DOM Atlas Views", 4, 1, int(kStrandMaxDomViews)),
            runtimeBoolSetting("castOpaqueShadows", "Rasterize Opaque Head Shadow Map", false, true),
            runtimeBoolSetting("enableHiZ", "Hi-Z Opaque Back-Face Culling", true, true),
            runtimeBoolSetting("autoLod", "Screen-Coverage Distance LOD", false, true),
            runtimeFloatSetting("lodBias", "Distance LOD Coverage Bias", 1.0f, 0.25f, 4.0f),
            runtimeFloatSetting("lodMinDensity", "Distance LOD Min Density", 0.15f, 0.05f, 1.0f),
            runtimeEnumSetting("opaqueDepthMode", "Opaque Depth Format", "auto",
                               {{"Auto (D32=Reversed-Z, Color=Linear)", "auto"},
                                {"Linear View-Space Z", "linear"},
                                {"Hardware Reversed-Z NDC", "reversedZ"}})};
        appendCameraRuntimeSettings(settings, {0, 0, 2.4f}, {0, 0, 0}, 45, true);
        return settings;
    }
    uint32_t resolveSegmentCapacity(const RenderGraphCompileContext& context) const
    {
        if (properties().value("useSceneGrooms", false)) {
            const scene::Scene* scene =
                context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
            const uint32_t requested = uint32_t(std::clamp(
                properties().value("maxSegments", 65536),
                int(kDefaultSegmentCapacity),
                int(scene::kMaxStrandSegments)));
            const uint32_t sceneCount = GroomSubsystem::peekSceneSegmentCount(scene);
            return std::clamp(std::max(requested, sceneCount), kDefaultSegmentCapacity, scene::kMaxStrandSegments);
        }
        return peekStrandSegmentCapacity(properties());
    }
    Result<> ensureRasterBackendCompiled(bool meshMode, std::string& log)
    {
        if (!device_) {
            return makeError(Error::InvalidArgument);
        }
        if (meshMode) {
            if (meshBackendCompiled_) {
                return {};
            }
            const DeviceCapabilities& caps = device_->capabilities();
            if (!caps.taskShader || !caps.meshShader || !caps.bindlessDescriptorHeap) {
                log = "StrandVisibilityPass(rasterMode=meshShader) requires taskShader, meshShader, and bindlessDescriptorHeap";
                return makeError(Error::Unsupported);
            }
            const auto compileMeshKernel = [&](const char* entry, const char* debugName, ComputeKernel& out) -> Result<> {
                return ShaderRegistry::instance().getComputeKernel(
                    *device_,
                    {.moduleName = "Features/Strands/StrandMeshRaster",
                     .entryPointName = entry,
                     .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    {.parameters = parameterAbi<StrandMeshRasterParams>(kStrandMeshRasterABI), .debugName = debugName},
                    out, log);
            };
            if (auto r = compileMeshKernel("strandMeshClearMain", "StrandMeshClear", meshClearProgram_); !r) { return r; }
            if (auto r = compileMeshKernel("strandMeshDomDepthMain", "StrandMeshDomDepth", meshDomDepthProgram_); !r) { return r; }
            if (auto r = compileMeshKernel("strandMeshDomOpacityMain", "StrandMeshDomOpacity", meshDomOpacityProgram_); !r) { return r; }
            if (auto r = compileMeshKernel("strandMeshResolvePpllMain", "StrandMeshResolvePpll", meshResolvePpllProgram_); !r) { return r; }

            static constexpr const char* kMeshCaps[] = {"spvMeshShadingEXT", "spvGroupNonUniformBallot"};
            static constexpr const char* kFragCaps[] = {"spvGroupNonUniformBallot"};
            const auto compileMeshStage = [&](const char* entry, bool meshStage, std::unique_ptr<ShaderModule>& outMod) -> Result<> {
                SlangShaderDesc sd{
                    .moduleName = "Features/Strands/StrandMeshRaster",
                    .entryPointName = entry,
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders",
                };
                if (meshStage) {
                    sd.capabilities = {kMeshCaps, uint32_t(std::size(kMeshCaps))};
                } else {
                    sd.capabilities = {kFragCaps, uint32_t(std::size(kFragCaps))};
                }
                auto compiled = ShaderRegistry::instance().getShader(sd, log);
                if (!compiled) {
                    return makeError(compiled.error());
                }
                auto mod = ShaderRegistry::instance().getShaderModule(*device_, {.spirv = compiled->spirv, .debugName = entry});
                if (!mod) {
                    return makeError(mod.error());
                }
                outMod = std::move(*mod);
                return {};
            };
            if (auto r = compileMeshStage("strandMeshTaskMain", true, meshTaskShader_); !r) { return r; }
            if (auto r = compileMeshStage("strandMeshMain", true, meshShader_); !r) { return r; }
            if (auto r = compileMeshStage("strandMeshFragmentMain", false, meshFragmentShader_); !r) { return r; }
            if (auto r = compileMeshStage("strandMeshDepthSeedVertMain", false, meshDepthSeedVS_); !r) { return r; }
            if (auto r = compileMeshStage("strandMeshDepthSeedFragMain", false, meshDepthSeedFS_); !r) { return r; }

            auto seedPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, {
                .vertexShader = {meshDepthSeedVS_.get()},
                .fragmentShader = {meshDepthSeedFS_.get()},
                .colorAttachmentCount = 0u,
                .depthStencilFormat = Format::D32Sfloat,
                .rasterization = {.cullMode = CullMode::None},
                .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::Always},
                .usesBindlessHeap = true,
            });
            if (!seedPipe) {
                log += resultMessage("createGraphicsPipeline(StrandMeshDepthSeed)", makeError(seedPipe.error()));
                log += '\n';
                return makeError(seedPipe.error());
            }
            meshDepthSeedPipeline_ = std::move(*seedPipe);

            auto pipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, {
                .taskShader = {meshTaskShader_.get()},
                .meshShader = {meshShader_.get()},
                .fragmentShader = {meshFragmentShader_.get()},
                .colorAttachmentCount = 0u,
                .depthStencilFormat = Format::D32Sfloat,
                .rasterization = {.cullMode = CullMode::None},
                .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::GreaterEqual},
                .usesBindlessHeap = true,
            });
            if (!pipe) {
                log += resultMessage("createGraphicsPipeline(StrandMeshRaster)", makeError(pipe.error()));
                log += '\n';
                return makeError(pipe.error());
            }
            meshRasterPipeline_ = std::move(*pipe);
            meshBackendCompiled_ = true;
            return {};
        }

        if (computeBackendCompiled_) {
            return {};
        }
        const auto compileKernel = [&](const char* entry, const char* debugName, ComputeKernel& out) -> Result<> {
            return ShaderRegistry::instance().getComputeKernel(
                *device_,
                {.moduleName = "Features/Strands/NativeStrands",
                 .entryPointName = entry,
                 .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<StrandParameters>(kStrandABI), .debugName = debugName},
                out, log);
        };
        if (auto r = compileKernel("strandClearMain", "StrandClear", clearProgram_); !r) { return r; }
        if (auto r = compileKernel("strandBinCountMain", "StrandBinCount", binCountProgram_); !r) { return r; }
        if (auto r = compileKernel("strandDomDepthExtraMain", "StrandDomDepthExtra", domDepthExtraProgram_); !r) { return r; }
        if (auto r = compileKernel("strandBinPrefixLocalMain", "StrandBinPrefixLocal", binPrefixLocalProgram_); !r) { return r; }
        if (auto r = compileKernel("strandBinPrefixBlocksMain", "StrandBinPrefixBlocks", binPrefixBlocksProgram_); !r) { return r; }
        if (auto r = compileKernel("strandBinPrefixAddMain", "StrandBinPrefixAdd", binPrefixAddProgram_); !r) { return r; }
        if (auto r = compileKernel("strandBinScatterMain", "StrandBinScatter", binScatterProgram_); !r) { return r; }
        if (auto r = compileKernel("strandDomOpacityExtraMain", "StrandDomOpacityExtra", domOpacityExtraProgram_); !r) { return r; }
        if (auto r = compileKernel("strandTileSortMain", "StrandTileSort", tileSortProgram_); !r) { return r; }
        if (auto r = compileKernel("strandVisibilityEmptyMain", "StrandVisibilityEmpty", visibilityEmptyProgram_); !r) { return r; }
        if (auto r = compileKernel("strandVisibilityMain", "StrandVisibility", program_); !r) { return r; }
        computeBackendCompiled_ = true;
        return {};
    }
    Result<> prepare(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (!lighting_) {
            if (uint64_t(context.width) * context.height * capacity(properties()) * sizeof(StrandVisibilityRecord) >
                512ull * 1024 * 1024) {
                log = "Strand record allocation exceeds 512 MiB; reduce capacity or render extent";
                return makeError(Error::InvalidArgument);
            }
            if (device_ != nullptr) {
                const bool meshMode = shouldUseMeshShaderRaster(properties(), resolveSegmentCapacity(context));
                if (auto r = ensureRasterBackendCompiled(meshMode, log); !r) {
                    return r;
                }
            }
            if (properties().value("useSceneGrooms", false)) {
                segmentsHot_.clear();
                segmentsCold_.clear();
                generation_.reset();
                uploadedSegmentsBuffer_ = nullptr;
                uploadedMaterialsBuffer_ = nullptr;
                uploadedGroomGeometryRevision_ = 0;
                uploadedGroomMaterialRevision_ = 0;
                return {};
            }
            scene::StrandAsset asset;
            const auto path = resolveStrandPath(properties());
            if (!scene::loadStrandAsset(path, asset, log)) {
                return makeError(Error::InvalidArgument);
            }
            std::vector<SceneMaterialData> payloads;
            std::vector<scene::RenderMaterial> authored;
            material::MaterialAssetLibrary library(asset.materialRoot);
            for (const auto& uri : asset.materials) {
                material::ResolvedMaterialInstance instance;
                scene::RenderMaterial semantic;
                if (!library.resolve(uri, instance, log) ||
                    !material::lowerMaterialInstance(instance, {}, semantic, log) || !semantic.rtxcrHair) {
                    log += " Strand geometry requires a Fiber material asset";
                    return makeError(Error::InvalidArgument);
                }
                SceneMaterialData p;
                p.textureParams[2] = float(semantic.rtxcrHairFarField
                    ? MaterialProgramId::RTXCRFarField : MaterialProgramId::RTXCRChiang);
                p.rtxcrHairBaseColor[0] = semantic.rtxcrHairBaseColor.x;
                p.rtxcrHairBaseColor[1] = semantic.rtxcrHairBaseColor.y;
                p.rtxcrHairBaseColor[2] = semantic.rtxcrHairBaseColor.z;
                p.rtxcrHairBaseColor[3] = semantic.rtxcrHairFarField ? 2.0f : 1.0f;
                p.rtxcrHairParams0[0] = semantic.rtxcrHairLongitudinalRoughness;
                p.rtxcrHairParams0[1] = semantic.rtxcrHairAzimuthalRoughness;
                p.rtxcrHairParams0[2] = semantic.rtxcrHairIor;
                p.rtxcrHairParams0[3] = semantic.rtxcrHairCuticleAngleDegrees;
                p.rtxcrHairParams1[0] = semantic.rtxcrHairMelanin;
                p.rtxcrHairParams1[1] = semantic.rtxcrHairMelaninRedness;
                p.rtxcrHairParams1[2] = semantic.rtxcrHairDiffuseReflectionWeight;
                p.rtxcrHairParams1[3] =
                    semantic.rtxcrHairAbsorptionModel == scene::RenderMaterial::HairAbsorptionModel::PhysicsMelanin ? 2.0f : 0.0f;
                p.rtxcrHairDiffuseTint[0] = semantic.rtxcrHairDiffuseReflectionTint.x;
                p.rtxcrHairDiffuseTint[1] = semantic.rtxcrHairDiffuseReflectionTint.y;
                p.rtxcrHairDiffuseTint[2] = semantic.rtxcrHairDiffuseReflectionTint.z;
                p.rtxcrHairDiffuseTint[3] =
                    semantic.rtxcrHairAbsorptionModel == scene::RenderMaterial::HairAbsorptionModel::Color ? 1.0f : 0.0f;
                payloads.push_back(p);
                authored.push_back(semantic);
            }
            auto generation = MaterialGeneration::create(payloads, 0, log, authored);
            if (!generation || !generation->supports(MaterialEvaluationTarget::StrandVisibility, log)) {
                return makeError(Error::InvalidArgument);
            }
            std::vector<StrandSegmentHot> segmentsHot;
            std::vector<StrandSegmentCold> segmentsCold;
            segmentsHot.reserve(asset.segmentCount);
            segmentsCold.reserve(asset.segmentCount);
            float3 boundsMin(std::numeric_limits<float>::max());
            float3 boundsMax(std::numeric_limits<float>::lowest());
            float maxRadius = 0.001f;
            for (const auto& strand : asset.strands) {
                std::vector<float> lengths(strand.points.size(), 0);
                for (size_t i = 0; i < strand.points.size(); ++i) {
                    const auto& pt = strand.points[i];
                    boundsMin.x = std::min(boundsMin.x, pt.position[0]);
                    boundsMin.y = std::min(boundsMin.y, pt.position[1]);
                    boundsMin.z = std::min(boundsMin.z, pt.position[2]);
                    boundsMax.x = std::max(boundsMax.x, pt.position[0]);
                    boundsMax.y = std::max(boundsMax.y, pt.position[1]);
                    boundsMax.z = std::max(boundsMax.z, pt.position[2]);
                    maxRadius = std::max(maxRadius, pt.radius);
                    if (i > 0) {
                        float distance = 0;
                        for (size_t c = 0; c < 3; ++c) {
                            const float d = pt.position[c] - strand.points[i - 1].position[c];
                            distance += d * d;
                        }
                        lengths[i] = lengths[i - 1] + std::sqrt(distance);
                    }
                }
                const float invTotalLen = lengths.back() > 1e-12f ? 1.0f / lengths.back() : 1.0f;
                uint32_t hash = strand.id * 747796405u + 2891336453u;
                hash = ((hash >> ((hash >> 28) + 4)) ^ hash) * 277803737u;
                hash = (hash >> 22) ^ hash;
                const float lodRank = float(hash & 0xffffffu) / float(0x1000000u) * 0.96875f;
                for (uint32_t i = 0; i + 1 < strand.points.size(); ++i) {
                    StrandSegmentHot hot{};
                    StrandSegmentCold cold{};
                    for (size_t c = 0; c < 3; ++c) {
                        hot.a[c] = strand.points[i].position[c];
                        hot.b[c] = strand.points[i + 1].position[c];
                        cold.normal[c] = strand.normal[c];
                        cold.previousA[c] = strand.points[i].previousPosition[c];
                        cold.previousB[c] = strand.points[i + 1].previousPosition[c];
                    }
                    hot.a[3] = strand.points[i].radius;
                    hot.b[3] = strand.points[i + 1].radius;
                    hot.params[0] = lengths[i] * invTotalLen;
                    hot.params[1] = lengths[i + 1] * invTotalLen;
                    hot.params[2] = strand.opacity;
                    hot.params[3] = lodRank;
                    hot.identity[0] = strand.id;
                    hot.identity[1] = i;
                    hot.identity[2] = strand.material;
                    hot.identity[3] = packStrandOctNormal(strand.normal[0], strand.normal[1], strand.normal[2]);
                    segmentsHot.push_back(hot);
                    segmentsCold.push_back(cold);
                }
            }
            if (segmentsHot.size() != segmentsHot_.size() ||
                std::memcmp(segmentsHot.data(), segmentsHot_.data(), segmentsHot.size() * sizeof(StrandSegmentHot)) != 0 ||
                std::memcmp(segmentsCold.data(), segmentsCold_.data(), segmentsCold.size() * sizeof(StrandSegmentCold)) != 0) {
                history_->valid = false;
                uploadedSegmentsBuffer_ = nullptr;
            }
            uploadedMaterialsBuffer_ = nullptr;
            boundsMin_ = boundsMin;
            boundsMax_ = boundsMax;
            maxRadius_ = maxRadius;
            segmentsHot_ = std::move(segmentsHot);
            segmentsCold_ = std::move(segmentsCold);
            generation_ = std::move(generation);
        }
        return {};
    }
    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (device_ != context.device) {
            device_ = context.device;
            computeBackendCompiled_ = false;
            meshBackendCompiled_ = false;
            lightingVariants_.clear();
            domDepthTex_.reset();
            domDepthTexView_.reset();
            domOpacityTex_.reset();
            domOpacityTexView_.reset();
            domTexResolution_ = 0u;
            resetLssResources();
            onlineTrainer_.reset();
        }
        if (!device_) {
            return makeError(Error::InvalidArgument);
        }
        const auto compileKernel = [&](const char* entry, const char* debugName, ComputeKernel& out) -> Result<> {
            return ShaderRegistry::instance().getComputeKernel(
                *device_,
                {.moduleName = "Features/Strands/NativeStrands",
                 .entryPointName = entry,
                 .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<StrandParameters>(kStrandABI), .debugName = debugName},
                out, log);
        };
        if (lighting_) {
            const auto preExposedHdr = properties().find("preExposedHdr");
            if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
                log = "StrandLightingPass preExposedHdr must be a boolean";
                return makeError(Error::InvalidArgument);
            }
            if (auto r = ShaderRegistry::instance().getComputeKernel(
                    *device_,
                    {.moduleName = "Features/Strands/NativeStrands",
                     .entryPointName = "strandDomResolveMain",
                     .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    {.parameters = parameterAbi<StrandDomResolveParams>(kStrandDomResolveABI),
                     .debugName = "StrandDomResolve"},
                    domResolveProgram_, log);
                !r) {
                return r;
            }
            if (auto r = compileKernel("strandLightingClearArgsMain", "StrandLightingClearArgs", lightingClearArgsProgram_); !r) { return r; }
            if (auto r = compileKernel("strandLightingClassifyMain", "StrandLightingClassify", lightingClassifyProgram_); !r) { return r; }
            if (auto r = compileKernel("strandLightingShadowOnlyMain", "StrandLightingShadowOnly", lightingShadowOnlyProgram_); !r) { return r; }
            return compileKernel("strandLightingBackgroundMain", "StrandLightingBackground", lightingBgProgram_);
        }
        {
            const auto compileStage = [&](const char* entry, std::unique_ptr<ShaderModule>& outMod) -> Result<> {
                auto compiled = ShaderRegistry::instance().getShader(
                    {.moduleName = "Features/Strands/NativeStrands",
                     .entryPointName = entry,
                     .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    log);
                if (!compiled) {
                    return makeError(compiled.error());
                }
                auto mod = ShaderRegistry::instance().getShaderModule(*device_, {.spirv = compiled->spirv, .debugName = entry});
                if (!mod) {
                    return makeError(mod.error());
                }
                outMod = std::move(*mod);
                return {};
            };
            if (auto r = compileStage("strandOpaqueDepthVertexMain", opaqueDepthVS_); !r) { return r; }
            if (auto r = compileStage("strandOpaqueDepthFragmentMain", opaqueDepthFS_); !r) { return r; }
            auto pipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, {
                .vertexShader = {opaqueDepthVS_.get()},
                .fragmentShader = {opaqueDepthFS_.get()},
                .colorAttachmentCount = 0u,
                .depthStencilFormat = Format::D32Sfloat,
                .topology = PrimitiveTopology::TriangleList,
                .rasterization = {.cullMode = CullMode::None},
                .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::LessEqual},
                .usesBindlessHeap = true,
            });
            if (!pipe) {
                log += resultMessage("createGraphicsPipeline(StrandOpaqueDepth)", makeError(pipe.error()));
                log += '\n';
                return makeError(pipe.error());
            }
            opaqueDepthPipeline_ = std::move(*pipe);
        }
        if (auto r = compileKernel("strandBuildHiZ0Main", "StrandBuildHiZ0", buildHiZ0Program_); !r) { return r; }
        if (auto r = compileKernel("strandBuildHiZ1Main", "StrandBuildHiZ1", buildHiZ1Program_); !r) { return r; }

        const bool meshMode = shouldUseMeshShaderRaster(properties(), resolveSegmentCapacity(context));
        return ensureRasterBackendCompiled(meshMode, log);
    }
    Result<> execute(RenderGraphExecutionContext& context) override
    {
        const auto buffer = [&](const char* name) {
            return lighting_ ? context.inputBuffer(name) : context.outputBuffer(name);
        };
        auto segments = buffer("segments"), materials = buffer("materials"), frame = buffer("frame"),
             records = buffer("records");
        if (!segments.valid() || !materials.valid() || !frame.valid() || !records.valid()) {
            return makeError(Error::InvalidArgument);
        }

        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(registry.error());
        }
        auto& commands = context.commandBuffer();
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));

        if (segments.desc().size < kStrandSegmentTotalStride ||
            (segments.desc().size % kStrandSegmentTotalStride) != 0) {
            return makeError(Error::InvalidArgument);
        }
        const uint64_t segmentCapacity = segments.desc().size / kStrandSegmentTotalStride;
        const uint64_t hotRegionBytes = segmentCapacity * sizeof(StrandSegmentHot);
        const uint64_t coldRegionBytes = segmentCapacity * sizeof(StrandSegmentCold);

        StrandParameters p{};
        p.segmentsHot = writer.bufferSpan<StrandSegmentHot>(segments.buffer(), BufferRange{0, hotRegionBytes});
        p.segmentsCold = writer.bufferSpan<StrandSegmentCold>(segments.buffer(), BufferRange{hotRegionBytes, coldRegionBytes});
        p.materials = writer.bufferSpan<SceneMaterialData>(materials.buffer());
        p.frame = writer.bufferSpan<StrandFrame>(frame.buffer());
        p.records = writer.bufferSpan<StrandVisibilityRecord>(records.buffer());
        p.counts = writer.storageImageHandle(
            (lighting_ ? context.inputTexture("counts") : context.outputTexture("counts")).view());

        if (!lighting_) {
            const bool useSceneGrooms = context.properties().value("useSceneGrooms", false);
            const GroomSnapshot* groomSnapshot = nullptr;
            uint32_t activeSegmentCount = 0u;
            float effectiveLodBias = 1.0f;
            if (useSceneGrooms) {
                const auto* groomSubsystem = context.subsystem<GroomSubsystem>();
                if (groomSubsystem == nullptr) {
                    return makeError(Error::InvalidArgument);
                }
                groomSnapshot = &groomSubsystem->snapshot();
                activeSegmentCount = groomSnapshot->segmentCount;
                if (activeSegmentCount > 0u) {
                    if (!groomSnapshot->valid()) {
                        return makeError(Error::InvalidArgument);
                    }
                    boundsMin_ = groomSnapshot->boundsMin;
                    boundsMax_ = groomSnapshot->boundsMax;
                    const scene::Scene* activeScene =
                        context.world() != nullptr ? context.world()->scene() : context.runtimeScene();
                    if (const auto* rigSub = context.subsystem<CharacterRigSubsystem>();
                        rigSub != nullptr && rigSub->hasActiveRigForScene(activeScene)) {
                        const float3 rootShift = rigSub->liveRootWorldOffset();
                        boundsMin_ += rootShift;
                        boundsMax_ += rootShift;
                    }
                    maxRadius_ = groomSnapshot->maxRadius;
                    effectiveLodBias = groomSnapshot->effectiveLodBias;
                }
                else {
                    boundsMin_ = float3(-0.5f, -0.5f, -0.5f);
                    boundsMax_ = float3(0.5f, 0.5f, 0.5f);
                    maxRadius_ = 0.001f;
                    effectiveLodBias = 1.0f;
                }
            }
            else {
                if (!generation_ || segmentsHot_.empty() || segmentsHot_.size() != segmentsCold_.size()) {
                    return makeError(Error::InvalidArgument);
                }
                activeSegmentCount = uint32_t(segmentsHot_.size());
            }
            auto projectedSegments = context.outputBuffer("projectedSegments");
            auto tileMeta = context.outputBuffer("tileMeta");
            auto tileSegments = context.outputBuffer("tileSegments");
            auto domDepth = context.outputBuffer("domDepth");
            auto domOpacity = context.outputBuffer("domOpacity");
            auto opaqueDomDepth = context.outputTexture("opaqueDomDepth");
            if (!projectedSegments.valid() || !tileMeta.valid() || !tileSegments.valid() || !domDepth.valid() ||
                !domOpacity.valid() || !opaqueDomDepth.valid()) {
                return makeError(Error::InvalidArgument);
            }

            const uint32_t tileX = tileGridDim(context.width());
            const uint32_t tileY = tileGridDim(context.height());
            const uint32_t tileTotal = tileX * tileY;
            const uint32_t prefixBlocks = (tileTotal + 255u) / 256u;
            const uint32_t maxTileEntries = uint32_t(tileSegments.desc().size / sizeof(uint32_t));

            StrandFrame f{};
            f.camera = context.viewConstants() != nullptr
                ? strandCameraFromView(context.viewConstants()->current, context.width(), context.height())
                : strandCamera(context.properties(), context.width(), context.height());
            f.phase = strandNumber(context.properties(), "phase", 0, -10000, 10000);
            const bool valid = history_->valid && history_->width == context.width() &&
                               history_->height == context.height() &&
                               (context.viewConstants() == nullptr || context.viewConstants()->frame[1] != 0);
            f.previousPhase = valid ? history_->phase : f.phase;
            f.previousCamera = valid ? history_->camera : f.camera;
            f.width = context.width();
            f.height = context.height();
            f.capacity = capacity(context.properties());
            f.segmentCount = activeSegmentCount;
            f.density = strandNumber(context.properties(), "density", 1, 0, 1);
            f.amplitude = strandNumber(context.properties(), "amplitude", 0.15f, 0, 1);
            f.previousAmplitude = valid ? history_->amplitude : f.amplitude;
            f.historyValid = valid ? 1u : 0u;
            f.tileGridX = tileX;
            f.tileGridY = tileY;
            f.maxTileEntries = maxTileEntries;
            f.domResolution = kStrandDomResolution;
            f.hasDom = 1u;

            std::array<float, 2> jitter{0.0f, 0.0f};
            if (context.viewConstants() != nullptr &&
                (context.viewConstants()->jitter[0] != 0.0f || context.viewConstants()->jitter[1] != 0.0f)) {
                jitter = {context.viewConstants()->jitter[0], context.viewConstants()->jitter[1]};
            }
            else if (auto rasterInfo = context.inputBuffer("rasterInfo");
                     rasterInfo.valid() && rasterInfo.desc().size >= sizeof(VisibilityBufferFrameInfo) &&
                     rasterInfo.desc().memoryLocation == MemoryLocation::HostUpload) {
                VisibilityBufferFrameInfo info{};
                if (readBuffer(rasterInfo.buffer(), &info, sizeof(info))) {
                    jitter = {info.jitter[0], info.jitter[1]};
                }
            }
            else if (context.properties().value("temporalJitter", false)) {
                jitter = dlssTemporalJitter(context.frameIndex());
            }
            f.jitter[0] = jitter[0];
            f.jitter[1] = jitter[1];
            f.jitter[2] = valid ? history_->jitter[0] : jitter[0];
            f.jitter[3] = valid ? history_->jitter[1] : jitter[1];

            auto simSegments = context.inputBuffer("simulatedSegments");
            const bool hasSimulatedSegments = simSegments.valid();
            if (hasSimulatedSegments) {
                f.amplitude = 0.0f;
                f.previousAmplitude = 0.0f;
            }
            // Fit multi-light orthographic Deep Opacity Map Atlas frustums tightly around Groom AABB.
            // Scale default simulation/base padding proportionally to groom extent so 1:1m metric
            // characters do not waste DOM resolution on oversized portrait-scale fixed margins.
            const float3 rawExt = (boundsMax_ - boundsMin_) * 0.5f;
            const float maxRawExt = std::max({rawExt.x, rawExt.y, rawExt.z, 0.05f});
            const float defaultSimPad = std::clamp(maxRawExt * 0.35f, 0.025f, 0.35f);
            const float simPad = hasSimulatedSegments
                ? strandNumber(context.properties(), "simBoundsPad", defaultSimPad, 0.0f, 2.0f)
                : 0.0f;
            const float basePad = std::clamp(maxRawExt * 0.05f, 0.005f, 0.04f);
            const float pad = f.amplitude + simPad + maxRadius_ * 4.0f + basePad;
            const float3 bMin = boundsMin_ - float3(pad);
            const float3 bMax = boundsMax_ + float3(pad);
            const float3 center = (bMin + bMax) * 0.5f;
            const float3 ext = (bMax - bMin) * 0.5f;

            float keyDirRaw[3]{0.4f, 0.5f, 1.0f};
            readFloat3(context.properties(), "lightDirection", {0.4f, 0.5f, 1.0f}, keyDirRaw);
            const auto unit = [](float3 v, float3 fallback) { return dot(v, v) > 1e-12f ? normalize(v) : fallback; };
            const float3 fallbackToLight = unit({keyDirRaw[0], keyDirRaw[1], keyDirRaw[2]}, {0.0f, 0.0f, 1.0f});
            const uint32_t maxDomLights =
                uint32_t(std::clamp(context.properties().value("maxDomLights", int(kStrandMaxDomViews)), 1, int(kStrandMaxDomViews)));
            std::vector<StrandDomLightCandidate> domLights;
            if (context.properties().value("useSceneLights", false) && context.world() != nullptr) {
                std::vector<StrandSceneLight> sceneLights;
                collectStrandSceneLights(context.world(), center, maxDomLights, sceneLights, &domLights);
            }
            if (domLights.empty()) {
                domLights.push_back({fallbackToLight, 1.0f});
            }
            f.domViewCount = uint32_t(std::min<size_t>(domLights.size(), kStrandMaxDomViews));
            for (uint32_t v = 0u; v < f.domViewCount; ++v) {
                f.domViews[v] = buildStrandDomView(center, ext, domLights[v].toLight);
                f.domViewWeights[v] = domLights[v].weight;
            }
            for (uint32_t v = f.domViewCount; v < kStrandMaxDomViews; ++v) {
                f.domViews[v] = f.domViews[0];
                f.domViewWeights[v] = 0.0f;
            }

            // Screen-coverage-driven Distance LOD with area- & transmittance-conserving radius/DOM compensation.
            const float userDensity = strandNumber(context.properties(), "density", 1, 0, 1);
            const float boundRadius = std::max(length(boundsMax_ - boundsMin_) * 0.5f, 1e-4f);
            const float3 camEye{f.camera.eyeNear[0], f.camera.eyeNear[1], f.camera.eyeNear[2]};
            const float3 camFwd{f.camera.forwardFar[0], f.camera.forwardFar[1], f.camera.forwardFar[2]};
            const float viewDist = std::max(dot(center - camEye, camFwd), std::max(f.camera.eyeNear[3], 1e-4f));
            const float halfHeightAtDist = f.camera.rightTan[3] > 0.0f
                ? (viewDist * f.camera.rightTan[3])
                : std::max(-f.camera.rightTan[3], 1e-4f);
            const float screenCoverage = boundRadius / std::max(halfHeightAtDist, 1e-5f);
            float lodDensityFactor = 1.0f;
            float lodRadiusScale = 1.0f;
            float lodOpacityScale = 1.0f;
            float lodDomScale = 1.0f;
            if (context.properties().value("autoLod", false)) {
                const float lodBias = std::clamp(
                    strandNumber(context.properties(), "lodBias", 1.0f, 0.25f, 4.0f) * effectiveLodBias, 0.25f, 4.0f);
                const float lodMinDensity = strandNumber(context.properties(), "lodMinDensity", 0.15f, 0.05f, 1.0f);
                // boundRadius is 3D AABB half-diagonal (~1.5x vertical half-height); 0.90 starts LOD below ~60% screen height.
                constexpr float kFullCoverage = 0.90f;
                const float normCov = std::clamp((screenCoverage * lodBias) / kFullCoverage, 0.0f, 1.0f);
                if (normCov < 1.0f) {
                    lodDensityFactor = std::clamp(std::pow(normCov, 1.15f), lodMinDensity, 1.0f);
                    lodRadiusScale = std::clamp(std::pow(1.0f / lodDensityFactor, 0.78f), 1.0f, 2.75f);
                    const float areaProduct = std::max(lodDensityFactor * lodRadiusScale, 0.15f);
                    lodOpacityScale = std::clamp(std::pow(1.0f / areaProduct, 0.5f), 1.0f, 1.35f);
                    lodDomScale = std::clamp(1.0f / areaProduct, 1.0f, 3.0f);
                }
            }
            f.density = userDensity * lodDensityFactor;
            f.lodParams[0] = lodRadiusScale;
            f.lodParams[1] = lodOpacityScale;
            f.lodParams[2] = lodDomScale;
            f.lodParams[3] = screenCoverage;

            auto ppllHeads = context.outputBuffer("ppllHeads");
            auto ppllNodes = context.outputBuffer("ppllNodes");
            auto ppllDepth = context.outputTexture("ppllDepth");
            const bool useMeshRaster =
                ppllHeads.valid() && ppllNodes.valid() && ppllDepth.valid() && meshRasterPipeline_ != nullptr;

            const bool zeroCopySim =
                context.properties().value("zeroCopySimulatedSegments", false) && hasSimulatedSegments;
            if (records.desc().size != uint64_t(f.width) * f.height * f.capacity * sizeof(StrandVisibilityRecord) ||
                (!zeroCopySim && segmentCapacity < activeSegmentCount) ||
                (!useMeshRaster &&
                 projectedSegments.desc().size < uint64_t(activeSegmentCount) * sizeof(StrandProjectedSegment))) {
                return makeError(Error::InvalidArgument);
            }
            Buffer* activeSegBuf = segments.buffer();
            uint64_t activeHotRegionBytes = hotRegionBytes;
            uint64_t activeColdRegionBytes = coldRegionBytes;
            bool wroteTransfer = false;
            if (useSceneGrooms) {
                if (activeSegmentCount > 0u) {
                    if (hasSimulatedSegments) {
                        if (simSegments.desc().size < kStrandSegmentTotalStride ||
                            (simSegments.desc().size % kStrandSegmentTotalStride) != 0u) {
                            return makeError(Error::InvalidArgument);
                        }
                        const uint64_t simCap = simSegments.desc().size / kStrandSegmentTotalStride;
                        if (simCap < activeSegmentCount) {
                            return makeError(Error::InvalidArgument);
                        }
                        const uint64_t simHotRegionBytes = simCap * sizeof(StrandSegmentHot);
                        const uint64_t simColdRegionBytes = simCap * sizeof(StrandSegmentCold);
                        activeSegBuf = simSegments.buffer();
                        activeHotRegionBytes = simHotRegionBytes;
                        activeColdRegionBytes = simColdRegionBytes;
                        p.segmentsHot = writer.bufferSpan<StrandSegmentHot>(activeSegBuf, BufferRange{0u, activeHotRegionBytes});
                        p.segmentsCold = writer.bufferSpan<StrandSegmentCold>(
                            activeSegBuf, BufferRange{activeHotRegionBytes, activeColdRegionBytes});
                        if (!zeroCopySim) {
                            const uint64_t hotCopyBytes = uint64_t(activeSegmentCount) * sizeof(StrandSegmentHot);
                            const uint64_t coldCopyBytes = uint64_t(activeSegmentCount) * sizeof(StrandSegmentCold);
                            const auto srcHot = simSegments.buffer()->slice({0u, hotCopyBytes});
                            const auto dstHot = segments.buffer()->slice({0u, hotCopyBytes});
                            const auto srcCold = simSegments.buffer()->slice({simHotRegionBytes, coldCopyBytes});
                            const auto dstCold = segments.buffer()->slice({hotRegionBytes, coldCopyBytes});
                            if (!srcHot || !dstHot || !srcCold || !dstCold) {
                                return makeError(Error::InvalidArgument);
                            }
                            if (auto r = commands.copyBuffer(*srcHot, *dstHot); !r) {
                                return r;
                            }
                            if (auto r = commands.copyBuffer(*srcCold, *dstCold); !r) {
                                return r;
                            }
                            wroteTransfer = true;
                        }
                        uploadedSegmentsBuffer_ = nullptr;
                    }
                    else if (uploadedSegmentsBuffer_ != segments.buffer() ||
                             uploadedGroomGeometryRevision_ != groomSnapshot->geometryRevision) {
                        const uint64_t hotCopyBytes = uint64_t(activeSegmentCount) * sizeof(StrandSegmentHot);
                        const uint64_t coldCopyBytes = uint64_t(activeSegmentCount) * sizeof(StrandSegmentCold);
                        const auto srcHot = groomSnapshot->segmentsBuffer->slice({0u, hotCopyBytes});
                        const auto dstHot = segments.buffer()->slice({0u, hotCopyBytes});
                        const auto srcCold =
                            groomSnapshot->segmentsBuffer->slice({groomSnapshot->hotRegionBytes, coldCopyBytes});
                        const auto dstCold = segments.buffer()->slice({hotRegionBytes, coldCopyBytes});
                        if (!srcHot || !dstHot || !srcCold || !dstCold) {
                            return makeError(Error::InvalidArgument);
                        }
                        if (auto r = commands.retainResource(groomSnapshot->segmentsBuffer); !r) {
                            return r;
                        }
                        if (auto r = commands.copyBuffer(*srcHot, *dstHot); !r) {
                            return r;
                        }
                        if (auto r = commands.copyBuffer(*srcCold, *dstCold); !r) {
                            return r;
                        }
                        wroteTransfer = true;
                        uploadedSegmentsBuffer_ = segments.buffer();
                        uploadedGroomGeometryRevision_ = groomSnapshot->geometryRevision;
                    }
                    if (uploadedMaterialsBuffer_ != materials.buffer() ||
                        uploadedGroomMaterialRevision_ != groomSnapshot->materialRevision) {
                        const uint64_t matCopyBytes = uint64_t(groomSnapshot->materialCount) * sizeof(SceneMaterialData);
                        if (matCopyBytes > 0u) {
                            const auto srcMat = groomSnapshot->materialsBuffer->slice({0u, matCopyBytes});
                            const auto dstMat = materials.buffer()->slice({0u, matCopyBytes});
                            if (!srcMat || !dstMat) {
                                return makeError(Error::InvalidArgument);
                            }
                            if (auto r = commands.retainResource(groomSnapshot->materialsBuffer); !r) {
                                return r;
                            }
                            if (auto r = commands.copyBuffer(*srcMat, *dstMat); !r) {
                                return r;
                            }
                            wroteTransfer = true;
                        }
                        uploadedMaterialsBuffer_ = materials.buffer();
                        uploadedGroomMaterialRevision_ = groomSnapshot->materialRevision;
                    }
                }
            }
            else {
                if (uploadedSegmentsBuffer_ != segments.buffer()) {
                    if (auto r = stageAndCopy(*device_, commands, segments.buffer(), 0, segmentsHot_.data(),
                                              segmentsHot_.size() * sizeof(StrandSegmentHot), wroteTransfer);
                        !r) {
                        return r;
                    }
                    if (auto r = stageAndCopy(*device_, commands, segments.buffer(), hotRegionBytes, segmentsCold_.data(),
                                              segmentsCold_.size() * sizeof(StrandSegmentCold), wroteTransfer);
                        !r) {
                        return r;
                    }
                    uploadedSegmentsBuffer_ = segments.buffer();
                }
                if (uploadedMaterialsBuffer_ != materials.buffer()) {
                    if (auto r = stageAndCopy(*device_, commands, materials.buffer(), 0, generation_->parameters().data(),
                                              generation_->parameters().size_bytes(), wroteTransfer);
                        !r) {
                        return r;
                    }
                    uploadedMaterialsBuffer_ = materials.buffer();
                }
            }
            {
                const float3 rawBoundsSpan = boundsMax_ - boundsMin_;
                const float3 optSpan{
                    std::max(rawBoundsSpan.x, 0.05f),
                    std::max(rawBoundsSpan.y, 0.05f),
                    std::max(rawBoundsSpan.z, 0.05f),
                };
                const float3 optMargin{
                    std::max(optSpan.x * 0.04f, 0.015f),
                    std::max(optSpan.y * 0.04f, 0.015f),
                    std::max(optSpan.z * 0.04f, 0.015f),
                };
                const float3 optMin = boundsMin_ - optMargin;
                const float3 optMax = boundsMax_ + optMargin;
                const float charD = std::max(length(optSpan) * 0.577350269f, 0.05f);
                f.optBoundsMinCharD[0] = optMin.x;
                f.optBoundsMinCharD[1] = optMin.y;
                f.optBoundsMinCharD[2] = optMin.z;
                f.optBoundsMinCharD[3] = charD;
                f.optBoundsInvExtentFlag[0] = 1.0f / std::max(optMax.x - optMin.x, 1e-4f);
                f.optBoundsInvExtentFlag[1] = 1.0f / std::max(optMax.y - optMin.y, 1e-4f);
                f.optBoundsInvExtentFlag[2] = 1.0f / std::max(optMax.z - optMin.z, 1e-4f);
                f.optBoundsInvExtentFlag[3] = activeSegmentCount > 0u ? 1.0f : 0.0f;
            }
            if (!upload(frame.buffer(), &f, sizeof(f))) {
                return makeError(Error::InvalidArgument);
            }
            commands.hostWriteBarrier();

            auto transaction = context.commandBuffer().addSubmissionTransaction(
                std::make_shared<SubmissionTransaction>([] {}, [history = history_] { history->valid = false; }));
            if (!transaction) {
                return transaction;
            }
            history_->camera = f.camera;
            history_->phase = f.phase;
            history_->amplitude = f.amplitude;
            history_->jitter = {f.jitter[0], f.jitter[1]};
            history_->width = f.width;
            history_->height = f.height;
            history_->valid = true;

            p.projectedSegments = writer.bufferSpan<StrandProjectedSegment>(projectedSegments.buffer());
            p.tileMeta = writer.bufferSpan<uint32_t>(tileMeta.buffer());
            p.tileSegments = writer.bufferSpan<uint32_t>(tileSegments.buffer());
            p.domDepth = writer.bufferSpan<uint32_t>(domDepth.buffer());
            p.domOpacity = writer.bufferSpan<uint32_t[4]>(domOpacity.buffer());

            const bool castOpaqueShadows =
                context.properties().value("castOpaqueShadows", false) && context.world() != nullptr &&
                context.world()->scene() != nullptr;
            if (castOpaqueShadows) {
                const scene::Scene& scene = *context.world()->scene();
                const uint64_t sceneId = scene.resourceIdentity();
                if (!opaqueMeshVertices_ || opaqueMeshSceneId_ != sceneId) {
                    std::vector<std::array<float, 4>> vertices;
                    std::vector<uint32_t> indices;
                    buildOpaqueShadowMeshData(scene, vertices, indices, opaqueMeshRanges_);
                    opaqueMeshVertices_.reset();
                    opaqueMeshIndices_.reset();
                    if (!vertices.empty()) {
                        const uint64_t vBytes = vertices.size() * sizeof(std::array<float, 4>);
                        auto vBuf = device_->createBuffer(BufferDesc{
                            .size = vBytes,
                            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                            .memoryLocation = MemoryLocation::Device,
                        });
                        if (!vBuf || !*vBuf) {
                            return makeError(vBuf ? Error::Failure : vBuf.error());
                        }
                        if (auto r = stageAndCopy(*device_, commands, vBuf->get(), 0, vertices.data(),
                                                  static_cast<size_t>(vBytes), wroteTransfer);
                            !r) {
                            return r;
                        }
                        opaqueMeshVertices_ = std::move(*vBuf);
                    }
                    if (!indices.empty()) {
                        const uint64_t iBytes = indices.size() * sizeof(uint32_t);
                        auto iBuf = device_->createBuffer(BufferDesc{
                            .size = iBytes,
                            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                            .memoryLocation = MemoryLocation::Device,
                        });
                        if (!iBuf || !*iBuf) {
                            return makeError(iBuf ? Error::Failure : iBuf.error());
                        }
                        if (auto r = stageAndCopy(*device_, commands, iBuf->get(), 0, indices.data(),
                                                  static_cast<size_t>(iBytes), wroteTransfer);
                            !r) {
                            return r;
                        }
                        opaqueMeshIndices_ = std::move(*iBuf);
                    }
                    opaqueMeshSceneId_ = sceneId;
                }
                if (auto* frameCtx = RenderFrameContext::from(commands)) {
                    if (opaqueMeshVertices_) { frameCtx->retain(opaqueMeshVertices_); }
                    if (opaqueMeshIndices_) { frameCtx->retain(opaqueMeshIndices_); }
                }
            }

            if (wroteTransfer) {
                if (auto r = transferToShadersBarrier(commands); !r) {
                    return r;
                }
            }

            auto depth = context.inputTexture("opaqueDepth");
            auto opaqueHiZ = context.outputBuffer("opaqueHiZ");
            auto sortIndirectArgs = context.outputBuffer("sortIndirectArgs");
            auto sortTiles = context.outputBuffer("sortTiles");
            if (!opaqueHiZ.valid() || !sortIndirectArgs.valid() || !sortTiles.valid()) {
                return makeError(Error::InvalidArgument);
            }
            p.opaqueHiZ = writer.bufferSpan<float>(opaqueHiZ.buffer());
            p.indirectArgs = writer.bufferSpan<uint32_t>(sortIndirectArgs.buffer());
            p.tileList = writer.bufferSpan<uint32_t>(sortTiles.buffer());
            if (depth.valid()) {
                p.opaqueDepth = writer.sampledImageHandle(depth.view());
                p.hasOpaqueDepth = 1u;
                p.hasOpaqueHiZ = context.properties().value("enableHiZ", true) ? 1u : 0u;
                p.opaqueDepthMode = resolveOpaqueDepthMode(context.properties(), depth.desc().format);
            }
            if (context.properties().value("exportFrontPosition", false)) {
                auto frontPos = context.outputTexture("frontPosition");
                if (!frontPos.valid()) {
                    return makeError(Error::InvalidArgument);
                }
                p.frontPosition = writer.storageImageHandle(frontPos.view());
                p.exportFrontPosition = 1u;
            }
            if (context.properties().value("exportStrandDepth", false)) {
                auto strandDepth = context.outputTexture("strandDepth");
                if (!strandDepth.valid()) {
                    return makeError(Error::InvalidArgument);
                }
                p.strandDepth = writer.storageImageHandle(strandDepth.view());
                p.exportStrandDepth = 1u;
                p.lumenGiParams[2] =
                    strandNumber(context.properties(), "strandDepthOpacityThreshold", 0.35f, 0.05f, 0.95f);
            }

            auto encoded = writer.encode(p, kStrandABI);
            if (!encoded) {
                return makeError(encoded.error());
            }

            const uint32_t clearCount = std::max(
                tileTotal * 3u + 1u + prefixBlocks, kStrandDomResolution * kStrandDomResolution * f.domViewCount);
            const uint32_t segGroups = (f.segmentCount + 63u) / 64u;
            if (useMeshRaster) {
                const uint32_t totalNodes = uint32_t(ppllNodes.desc().size / sizeof(StrandPpllNode));
                const uint32_t shardCapacity = totalNodes / kStrandPpllShardCount;
                const uint32_t maxResolveNodes =
                    uint32_t(std::clamp(context.properties().value("maxResolveNodes", 128), 8, 512));
                const auto encodeMeshParams = [&](CommandBuffer& cmd) -> Result<EncodedParameters> {
                    ParameterWriter meshWriter(*device_, **registry, RenderFrameContext::from(cmd));
                    StrandMeshRasterParams mp{};
                    mp.segmentsHot = meshWriter.bufferSpan<StrandSegmentHot>(
                        activeSegBuf, BufferRange{0u, activeHotRegionBytes});
                    mp.frame = meshWriter.bufferSpan<StrandFrame>(frame.buffer());
                    mp.opaqueHiZ = meshWriter.bufferSpan<float>(opaqueHiZ.buffer());
                    mp.ppllHeads = meshWriter.bufferSpan<uint32_t>(ppllHeads.buffer());
                    mp.ppllNodes = meshWriter.bufferSpan<StrandPpllNode>(ppllNodes.buffer());
                    mp.records = meshWriter.bufferSpan<StrandVisibilityRecord>(records.buffer());
                    mp.domDepth = meshWriter.bufferSpan<uint32_t>(domDepth.buffer());
                    mp.domOpacity = meshWriter.bufferSpan<uint32_t[4]>(domOpacity.buffer());
                    if (depth.valid()) {
                        mp.opaqueDepth = meshWriter.sampledImageHandle(depth.view());
                        mp.hasOpaqueDepth = 1u;
                        mp.opaqueDepthMode = p.opaqueDepthMode;
                        mp.hasOpaqueHiZ = p.hasOpaqueHiZ;
                    }
                    mp.counts = meshWriter.storageImageHandle(context.outputTexture("counts").view());
                    if (p.exportFrontPosition != 0u) {
                        mp.frontPosition = meshWriter.storageImageHandle(context.outputTexture("frontPosition").view());
                        mp.exportFrontPosition = 1u;
                    }
                    if (p.exportStrandDepth != 0u) {
                        mp.strandDepth = meshWriter.storageImageHandle(context.outputTexture("strandDepth").view());
                        mp.exportStrandDepth = 1u;
                        mp.strandDepthOpacityThreshold = p.lumenGiParams[2];
                    }
                    mp.shardCapacity = shardCapacity;
                    mp.maxPpllNodes = shardCapacity * kStrandPpllShardCount;
                    mp.maxResolveNodes = maxResolveNodes;
                    mp.width = f.width;
                    mp.height = f.height;
                    mp.capacity = f.capacity;
                    mp.historyValid = f.historyValid;
                    mp.jitterX = f.jitter[0];
                    mp.jitterY = f.jitter[1];
                    mp.cameraNear = f.camera.eyeNear[3];
                    mp.cameraFar = f.camera.forwardFar[3];
                    mp.cameraRightTan = f.camera.rightTan[3];
                    mp.lodOpacityScale = std::max(f.lodParams[1], 1.0f);
                    return meshWriter.encode(mp, kStrandMeshRasterABI);
                };

                auto mpClearEncoded = encodeMeshParams(commands);
                if (!mpClearEncoded) {
                    return makeError(mpClearEncoded.error());
                }

                // Pre-fork Compute: MeshClear + HiZ.
                // Fork via Async Compute: [Compute] DomDepth -> DomOpacity || [Graphics] OpaqueShadow -> DepthSeed -> MeshRaster -> ResolvePpll.
                const uint32_t pixelTotal = f.width * f.height;
                const uint32_t headClearCount = std::max(
                    pixelTotal, (kStrandPpllShardCount + 1u) * kStrandPpllShardStride);
                const uint32_t domTotal = kStrandDomResolution * kStrandDomResolution * f.domViewCount;
                const uint32_t meshClearCount = std::max(headClearCount, domTotal);
                {
                    auto scope = context.profileScope(commands, "StrandMeshClear");
                    if (auto r = meshClearProgram_.dispatch(commands, *mpClearEncoded, (meshClearCount + 255u) / 256u, 1u);
                        !r) {
                        return r;
                    }
                }
                if (p.hasOpaqueHiZ != 0u) {
                    auto scope = context.profileScope(commands, "StrandHiZ");
                    const uint32_t hizW0 = std::max(1u, (context.width() + 3u) / 4u);
                    const uint32_t hizH0 = std::max(1u, (context.height() + 3u) / 4u);
                    const uint32_t hizW3 = std::max(1u, (hizW0 + 7u) / 8u);
                    const uint32_t hizH3 = std::max(1u, (hizH0 + 7u) / 8u);
                    if (auto r = buildHiZ0Program_.dispatch(commands, *encoded, hizW3, hizH3); !r) { return r; }
                    if (auto r = computeBarrier(commands); !r) { return r; }
                    if (auto r = buildHiZ1Program_.dispatch(commands, *encoded, (hizW3 + 7u) / 8u, (hizH3 + 7u) / 8u); !r) {
                        return r;
                    }
                }
                if (auto r = computeToMeshGraphicsBarrier(commands); !r) { return r; }

                const auto recordDomCompute = [&](CommandBuffer& computeCmd) -> Result<> {
                    auto mpDom = encodeMeshParams(computeCmd);
                    if (!mpDom) {
                        return makeError(mpDom.error());
                    }
                    {
                        auto scope = context.profileScope(computeCmd, "StrandMeshDomDepth");
                        if (auto r = meshDomDepthProgram_.dispatch(computeCmd, *mpDom, segGroups, 1u); !r) {
                            return r;
                        }
                    }
                    if (auto r = computeBarrier(computeCmd); !r) { return r; }
                    {
                        auto scope = context.profileScope(computeCmd, "StrandMeshDomOpacity");
                        return meshDomOpacityProgram_.dispatch(computeCmd, *mpDom, segGroups, 1u);
                    }
                };

                const bool hasOpaqueDepthInput = depth.valid();
                const auto recordMeshGraphics = [&](CommandBuffer& gfxCmd) -> Result<> {
                    auto mpGfx = encodeMeshParams(gfxCmd);
                    if (!mpGfx) {
                        return makeError(mpGfx.error());
                    }
                    if (opaqueMeshVertices_) {
                        if (auto r = gfxCmd.retainResource(opaqueMeshVertices_); !r) { return r; }
                    }
                    if (opaqueMeshIndices_) {
                        if (auto r = gfxCmd.retainResource(opaqueMeshIndices_); !r) { return r; }
                    }

                    // Graphics block: OpaqueShadow + DepthSeed + MeshRaster back-to-back.
                    {
                        auto scope = context.profileScope(gfxCmd, "StrandOpaqueShadow");
                        struct OpaqueDepthDraw {
                            Rect rect{};
                            uint32_t vertexCount = 0;
                            EncodedParameters params;
                        };
                        std::vector<OpaqueDepthDraw> opaqueDraws;
                        if (castOpaqueShadows && opaqueMeshVertices_ && opaqueDepthPipeline_) {
                            const scene::Scene& scene = *context.world()->scene();
                            const float3 qMin = bMin - float3(1.5f);
                            const float3 qMax = bMax + float3(1.5f);
                            for (uint32_t v = 0u; v < f.domViewCount; ++v) {
                                const uint32_t tileX = (v & 1u) * kStrandDomResolution;
                                const uint32_t tileY = (v >> 1u) * kStrandDomResolution;
                                const Rect tileRect{
                                    int32_t(tileX), int32_t(tileY), kStrandDomResolution, kStrandDomResolution};
                                for (const scene::RenderNode& node : scene.renderNodes()) {
                                    if (!node.visible || node.renderPrimitiveIndex < 0 ||
                                        static_cast<size_t>(node.renderPrimitiveIndex) >= opaqueMeshRanges_.size()) {
                                        continue;
                                    }
                                    const OpaqueShadowPrimitiveRange& range =
                                        opaqueMeshRanges_[node.renderPrimitiveIndex];
                                    if (!range.valid ||
                                        !worldBoundsOverlap(node.worldMatrix, range.localMin, range.localMax, qMin, qMax)) {
                                        continue;
                                    }
                                    ParameterWriter drawWriter(*device_, **registry, RenderFrameContext::from(gfxCmd));
                                    StrandOpaqueDepthParams dp{};
                                    dp.vertices = drawWriter.bufferSpan<float[4]>(opaqueMeshVertices_.get());
                                    dp.firstVertex = range.firstVertex;
                                    dp.indices = opaqueMeshIndices_
                                        ? drawWriter.bufferSpan<uint32_t>(opaqueMeshIndices_.get())
                                        : GPUBufferSpan{};
                                    dp.firstIndex = range.firstIndex;
                                    dp.indexCount = range.indexCount;
                                    dp.useIndices = range.useIndices ? 1u : 0u;
                                    computeOpaqueDepthClipRows(
                                        f.domViews[v], node.worldMatrix, dp.clipRow0, dp.clipRow1, dp.clipRow2);
                                    auto dpEncoded = drawWriter.encode(dp, kStrandOpaqueDepthABI);
                                    if (!dpEncoded) {
                                        return makeError(dpEncoded.error());
                                    }
                                    opaqueDraws.push_back({tileRect, range.indexCount, std::move(*dpEncoded)});
                                }
                            }
                        }
                        const uint32_t atlasDim = kStrandDomResolution * 2u;
                        const RenderingAttachmentDesc depthAttachment{
                            .view = opaqueDomDepth.view(),
                            .layout = TextureLayout::DepthStencilAttachment,
                            .loadOp = LoadOp::Clear,
                            .storeOp = StoreOp::Store,
                            .clearDepth = 1.0f,
                        };
                        if (auto r = gfxCmd.beginRendering(RenderingDesc{
                                .renderArea = {0, 0, atlasDim, atlasDim},
                                .depthStencilAttachment = &depthAttachment,
                            });
                            !r) {
                            return r;
                        }
                        Result<> drawResult;
                        if (!opaqueDraws.empty() && opaqueDepthPipeline_) {
                            const auto execution = opaqueDepthPipeline_->execution();
                            for (const OpaqueDepthDraw& draw : opaqueDraws) {
                                if (drawResult = gfxCmd.setViewport({float(draw.rect.x), float(draw.rect.y),
                                                                     float(draw.rect.width), float(draw.rect.height),
                                                                     0.0f, 1.0f});
                                    !drawResult) {
                                    break;
                                }
                                gfxCmd.setScissor(draw.rect);
                                if (drawResult = draw.params.bindResources(gfxCmd); !drawResult) {
                                    break;
                                }
                                const auto root = draw.params.root();
                                if (drawResult = gfxCmd.bindExecution(execution, &root, sizeof(root)); !drawResult) {
                                    break;
                                }
                                if (drawResult = gfxCmd.draw(draw.vertexCount); !drawResult) {
                                    break;
                                }
                            }
                        }
                        gfxCmd.endRendering();
                        if (!drawResult) {
                            return drawResult;
                        }
                    }

                    if (segGroups > 0u) {
                        const uint32_t taskGroups =
                            (f.segmentCount + kStrandMeshTaskGroupSize - 1u) / kStrandMeshTaskGroupSize;
                        if (hasOpaqueDepthInput && meshDepthSeedPipeline_) {
                            auto scope = context.profileScope(gfxCmd, "StrandMeshDepthSeed");
                            const RenderingAttachmentDesc seedDepthAttachment{
                                .view = ppllDepth.view(),
                                .layout = TextureLayout::DepthStencilAttachment,
                                .loadOp = LoadOp::DontCare,
                                .storeOp = StoreOp::Store,
                                .clearDepth = 0.0f,
                            };
                            if (auto r = gfxCmd.beginRendering(RenderingDesc{
                                    .renderArea = {0, 0, f.width, f.height},
                                    .depthStencilAttachment = &seedDepthAttachment,
                                });
                                !r) {
                                return r;
                            }
                            Result<> seedDrawResult;
                            do {
                                if (seedDrawResult = gfxCmd.setViewport(
                                        {0.0f, 0.0f, float(f.width), float(f.height), 0.0f, 1.0f});
                                    !seedDrawResult) {
                                    break;
                                }
                                gfxCmd.setScissor({0, 0, f.width, f.height});
                                if (seedDrawResult = mpGfx->bindResources(gfxCmd); !seedDrawResult) {
                                    break;
                                }
                                const auto root = mpGfx->root();
                                if (seedDrawResult = gfxCmd.bindExecution(
                                        meshDepthSeedPipeline_->execution(), &root, sizeof(root));
                                    !seedDrawResult) {
                                    break;
                                }
                                seedDrawResult = gfxCmd.draw(3u);
                            } while (false);
                            gfxCmd.endRendering();
                            if (!seedDrawResult) {
                                return seedDrawResult;
                            }
                            if (auto r = depthWriteToReadBarrier(gfxCmd); !r) { return r; }
                        }
                        {
                            auto scope = context.profileScope(gfxCmd, "StrandMeshRaster");
                            const RenderingAttachmentDesc ppllDepthAttachment{
                                .view = ppllDepth.view(),
                                .layout = TextureLayout::DepthStencilAttachment,
                                .loadOp = (hasOpaqueDepthInput && meshDepthSeedPipeline_) ? LoadOp::Load : LoadOp::Clear,
                                .storeOp = StoreOp::DontCare,
                                .clearDepth = 0.0f,
                            };
                            if (auto r = gfxCmd.beginRendering(RenderingDesc{
                                    .renderArea = {0, 0, f.width, f.height},
                                    .depthStencilAttachment = &ppllDepthAttachment,
                                });
                                !r) {
                                return r;
                            }
                            Result<> meshDrawResult;
                            do {
                                if (meshDrawResult = gfxCmd.setViewport(
                                        {0.0f, 0.0f, float(f.width), float(f.height), 0.0f, 1.0f});
                                    !meshDrawResult) {
                                    break;
                                }
                                gfxCmd.setScissor({0, 0, f.width, f.height});
                                if (meshDrawResult = mpGfx->bindResources(gfxCmd); !meshDrawResult) {
                                    break;
                                }
                                const auto root = mpGfx->root();
                                if (meshDrawResult = gfxCmd.bindExecution(
                                        meshRasterPipeline_->execution(), &root, sizeof(root));
                                    !meshDrawResult) {
                                    break;
                                }
                                meshDrawResult = gfxCmd.drawMeshTasks(taskGroups, 1u, 1u);
                            } while (false);
                            gfxCmd.endRendering();
                            if (!meshDrawResult) {
                                return meshDrawResult;
                            }
                        }
                        if (auto r = fragmentToComputeBarrier(gfxCmd); !r) { return r; }
                    }

                    {
                        auto scope = context.profileScope(gfxCmd, "StrandMeshResolvePpll");
                        return meshResolvePpllProgram_.dispatch(
                            gfxCmd, *mpGfx, (f.width + 7u) / 8u, (f.height + 3u) / 4u);
                    }
                };

                const bool runAsyncDom = segGroups > 0u && f.hasDom != 0u &&
                    context.supportsParallelCompute() && context.properties().value("asyncDomCompute", false);
                if (runAsyncDom) {
                    return context.parallelCompute(recordDomCompute, recordMeshGraphics);
                }
                if (auto r = recordMeshGraphics(commands); !r) {
                    return r;
                }
                if (segGroups > 0u && f.hasDom != 0u) {
                    return recordDomCompute(commands);
                }
                return {};
            }
            {
                auto scope = context.profileScope(commands, "StrandClear");
                if (auto r = clearProgram_.dispatch(commands, *encoded, (clearCount + 255u) / 256u, 1u); !r) { return r; }
            }
            if (p.hasOpaqueHiZ != 0u) {
                auto scope = context.profileScope(commands, "StrandHiZ");
                const uint32_t hizW0 = std::max(1u, (context.width() + 3u) / 4u);
                const uint32_t hizH0 = std::max(1u, (context.height() + 3u) / 4u);
                const uint32_t hizW3 = std::max(1u, (hizW0 + 7u) / 8u);
                const uint32_t hizH3 = std::max(1u, (hizH0 + 7u) / 8u);
                if (auto r = buildHiZ0Program_.dispatch(commands, *encoded, hizW3, hizH3); !r) { return r; }
                if (auto r = computeBarrier(commands); !r) { return r; }
                if (auto r = buildHiZ1Program_.dispatch(commands, *encoded, (hizW3 + 7u) / 8u, (hizH3 + 7u) / 8u); !r) { return r; }
                if (auto r = computeBarrier(commands); !r) { return r; }
            }
            else {
                if (auto r = computeBarrier(commands); !r) { return r; }
            }
            {
                auto scope = context.profileScope(commands, "StrandOpaqueShadow");
                struct OpaqueDepthDraw {
                    Rect rect{};
                    uint32_t vertexCount = 0;
                    EncodedParameters params;
                };
                std::vector<OpaqueDepthDraw> opaqueDraws;
                if (castOpaqueShadows && opaqueMeshVertices_ && opaqueDepthPipeline_) {
                    const scene::Scene& scene = *context.world()->scene();
                    const float3 qMin = bMin - float3(1.5f);
                    const float3 qMax = bMax + float3(1.5f);
                    for (uint32_t v = 0u; v < f.domViewCount; ++v) {
                        const uint32_t tileX = (v & 1u) * kStrandDomResolution;
                        const uint32_t tileY = (v >> 1u) * kStrandDomResolution;
                        const Rect tileRect{int32_t(tileX), int32_t(tileY), kStrandDomResolution, kStrandDomResolution};
                        for (const scene::RenderNode& node : scene.renderNodes()) {
                            if (!node.visible || node.renderPrimitiveIndex < 0 ||
                                static_cast<size_t>(node.renderPrimitiveIndex) >= opaqueMeshRanges_.size()) {
                                continue;
                            }
                            const OpaqueShadowPrimitiveRange& range = opaqueMeshRanges_[node.renderPrimitiveIndex];
                            if (!range.valid ||
                                !worldBoundsOverlap(node.worldMatrix, range.localMin, range.localMax, qMin, qMax)) {
                                continue;
                            }
                            ParameterWriter drawWriter(*device_, **registry, RenderFrameContext::from(commands));
                            StrandOpaqueDepthParams dp{};
                            dp.vertices = drawWriter.bufferSpan<float[4]>(opaqueMeshVertices_.get());
                            dp.firstVertex = range.firstVertex;
                            dp.indices = opaqueMeshIndices_
                                ? drawWriter.bufferSpan<uint32_t>(opaqueMeshIndices_.get())
                                : GPUBufferSpan{};
                            dp.firstIndex = range.firstIndex;
                            dp.indexCount = range.indexCount;
                            dp.useIndices = range.useIndices ? 1u : 0u;
                            computeOpaqueDepthClipRows(f.domViews[v], node.worldMatrix, dp.clipRow0, dp.clipRow1, dp.clipRow2);
                            auto dpEncoded = drawWriter.encode(dp, kStrandOpaqueDepthABI);
                            if (!dpEncoded) {
                                return makeError(dpEncoded.error());
                            }
                            opaqueDraws.push_back({tileRect, range.indexCount, std::move(*dpEncoded)});
                        }
                    }
                }
                const uint32_t atlasDim = kStrandDomResolution * 2u;
                const RenderingAttachmentDesc depthAttachment{
                    .view = opaqueDomDepth.view(),
                    .layout = TextureLayout::DepthStencilAttachment,
                    .loadOp = LoadOp::Clear,
                    .storeOp = StoreOp::Store,
                    .clearDepth = 1.0f,
                };
                if (auto r = commands.beginRendering(RenderingDesc{
                        .renderArea = {0, 0, atlasDim, atlasDim},
                        .depthStencilAttachment = &depthAttachment,
                    });
                    !r) {
                    return r;
                }
                Result<> drawResult;
                if (!opaqueDraws.empty() && opaqueDepthPipeline_) {
                    const auto execution = opaqueDepthPipeline_->execution();
                    for (const OpaqueDepthDraw& draw : opaqueDraws) {
                        if (drawResult = commands.setViewport({float(draw.rect.x), float(draw.rect.y),
                                                               float(draw.rect.width), float(draw.rect.height),
                                                               0.0f, 1.0f});
                            !drawResult) {
                            break;
                        }
                        commands.setScissor(draw.rect);
                        if (drawResult = draw.params.bindResources(commands); !drawResult) {
                            break;
                        }
                        const auto root = draw.params.root();
                        if (drawResult = commands.bindExecution(execution, &root, sizeof(root)); !drawResult) {
                            break;
                        }
                        if (drawResult = commands.draw(draw.vertexCount); !drawResult) {
                            break;
                        }
                    }
                }
                commands.endRendering();
                if (!drawResult) {
                    return drawResult;
                }
            }
            if (segGroups > 0u) {
                {
                    auto scope = context.profileScope(commands, "StrandBinCount");
                    if (auto r = binCountProgram_.dispatch(commands, *encoded, segGroups, 1u); !r) { return r; }
                }
                if (f.domViewCount > 1u) {
                    auto scope = context.profileScope(commands, "StrandDomDepthExtra");
                    if (auto r = domDepthExtraProgram_.dispatch(commands, *encoded, segGroups, f.domViewCount - 1u); !r) { return r; }
                }
            }
            if (auto r = computeBarrier(commands); !r) { return r; }
            {
                auto scope = context.profileScope(commands, "StrandPrefix");
                if (auto r = binPrefixLocalProgram_.dispatch(commands, *encoded, prefixBlocks, 1u); !r) { return r; }
                if (auto r = computeBarrier(commands); !r) { return r; }
                if (auto r = binPrefixBlocksProgram_.dispatch(commands, *encoded, 1u, 1u); !r) { return r; }
                if (auto r = computeBarrier(commands); !r) { return r; }
                if (auto r = binPrefixAddProgram_.dispatch(commands, *encoded, prefixBlocks, 1u); !r) { return r; }
                if (auto r = computeBarrier(commands); !r) { return r; }
            }
            const auto sortArgsSlice = sortIndirectArgs.buffer()->slice({0, 3u * sizeof(uint32_t)});
            const auto activeVisArgsSlice = sortIndirectArgs.buffer()->slice({3u * sizeof(uint32_t), 3u * sizeof(uint32_t)});
            const auto emptyVisArgsSlice = sortIndirectArgs.buffer()->slice({6u * sizeof(uint32_t), 3u * sizeof(uint32_t)});
            if (!sortArgsSlice || !activeVisArgsSlice || !emptyVisArgsSlice) {
                return makeError(Error::InvalidArgument);
            }
            if (segGroups > 0u) {
                {
                    auto scope = context.profileScope(commands, "StrandBinScatter");
                    if (auto r = binScatterProgram_.dispatch(commands, *encoded, segGroups, 1u); !r) { return r; }
                }
                if (f.domViewCount > 1u) {
                    auto scope = context.profileScope(commands, "StrandDomOpacityExtra");
                    if (auto r = domOpacityExtraProgram_.dispatch(commands, *encoded, segGroups, f.domViewCount - 1u); !r) { return r; }
                }
            }
            if (auto r = computeToIndirectBarrier(commands); !r) { return r; }
            {
                auto scope = context.profileScope(commands, "StrandTileSort");
                if (auto r = tileSortProgram_.dispatchIndirect(commands, *encoded, *sortArgsSlice); !r) { return r; }
                if (auto r = computeToIndirectBarrier(commands); !r) { return r; }
            }
            {
                auto scope = context.profileScope(commands, "StrandVisibilityActive");
                if (auto r = program_.dispatchIndirect(commands, *encoded, *activeVisArgsSlice); !r) { return r; }
            }
            {
                auto scope = context.profileScope(commands, "StrandVisibilityEmpty");
                return visibilityEmptyProgram_.dispatchIndirect(commands, *encoded, *emptyVisArgsSlice);
            }
        }

        // StrandLightingPass
        auto lightingIndirectArgs = context.outputBuffer("lightingIndirectArgs");
        auto lightingTiles = context.outputBuffer("lightingTiles");
        if (!lightingIndirectArgs.valid() || !lightingTiles.valid()) {
            return makeError(Error::InvalidArgument);
        }
        p.indirectArgs = writer.bufferSpan<uint32_t>(lightingIndirectArgs.buffer());
        p.tileList = writer.bufferSpan<uint32_t>(lightingTiles.buffer());
        p.color = writer.storageImageHandle(context.outputTexture("color").view());
        p.motion = writer.storageImageHandle(context.outputTexture("motion").view());
        p.identity = writer.storageImageHandle(context.outputTexture("identity").view());
        auto domDepth = context.inputBuffer("domDepth");
        auto domOpacity = context.inputBuffer("domOpacity");
        if (domDepth.valid() && domOpacity.valid()) {
            p.domDepth = writer.bufferSpan<uint32_t>(domDepth.buffer());
            p.domOpacity = writer.bufferSpan<uint32_t[4]>(domOpacity.buffer());
            p.hasDomInputs = 1u;
        }
        auto opaqueDomDepth = context.inputTexture("opaqueDomDepth");
        if (opaqueDomDepth.valid()) {
            p.opaqueDomDepth = writer.sampledImageHandle(opaqueDomDepth.view());
            p.opaqueDomSampler = writer.samplerHandle(
                {.minFilter = SamplerFilter::Nearest, .magFilter = SamplerFilter::Nearest});
            p.hasOpaqueDom = 1u;
        }
        auto opaque = context.inputTexture("opaqueColor");
        if (opaque.valid()) {
            p.opaqueColor = writer.sampledImageHandle(opaque.view());
            p.hasOpaqueColor = 1u;
        }
        const bool preExposedHdr = preExposedHdrEnabled();
        float hdrPreExposure = 1.0f;
        if (preExposedHdr) {
            if (const auto* opaqueRes = context.input("opaqueColor");
                opaqueRes != nullptr && std::isfinite(opaqueRes->hdrPreExposure) && opaqueRes->hdrPreExposure > 0.0f) {
                hdrPreExposure = opaqueRes->hdrPreExposure;
            } else {
                hdrPreExposure = computeSceneHdrPreExposure(context.world(), context.runtimeScene());
            }
        }
        p.preExposedHdr = preExposedHdr ? 1u : 0u;
        p.hdrPreExposure = hdrPreExposure;
        auto lightingOpaqueDepth = context.inputTexture("opaqueDepth");
        if (lightingOpaqueDepth.valid()) {
            p.opaqueDepth = writer.sampledImageHandle(lightingOpaqueDepth.view());
            p.hasOpaqueDepth = 1u;
            p.opaqueDepthMode = resolveOpaqueDepthMode(context.properties(), lightingOpaqueDepth.desc().format);
        }
        auto opaqueMotion = context.inputTexture("opaqueMotion");
        if (opaqueMotion.valid()) {
            p.opaqueMotion = writer.sampledImageHandle(opaqueMotion.view());
            p.hasOpaqueMotion = 1u;
        }
        if (context.properties().value("exportTemporalLayers", false)) {
            auto baseColor = context.outputTexture("baseColor");
            auto fringeColor = context.outputTexture("fringeColor");
            auto primaryDepth = context.outputTexture("depth");
            auto motionVectors = context.outputTexture("motionVectors");
            if (!baseColor.valid() || !fringeColor.valid() || !primaryDepth.valid() || !motionVectors.valid()) {
                return makeError(Error::InvalidArgument);
            }
            p.baseColor = writer.storageImageHandle(baseColor.view());
            p.fringeColor = writer.storageImageHandle(fringeColor.view());
            p.primaryDepth = writer.storageImageHandle(primaryDepth.view());
            p.motionVectors = writer.storageImageHandle(motionVectors.view());
            p.exportTemporalLayers = 1u;
            p.temporalLayerParams[0] = strandNumber(context.properties(), "coreOpacityThreshold", 0.50f, 0.0f, 0.95f);
            p.temporalLayerParams[1] = strandNumber(context.properties(), "coreTransitionBand", 0.08f, 0.0f, 0.25f);
        }
        p.overflowPolicy =
            context.properties().value("overflowPolicy", std::string("diagnostic")) == "nearest" ? 1u : 0u;
        p.shadows = context.properties().value("shadows", true) ? 1u : 0u;
        const std::string shadowModeStr = context.properties().value("shadowMode", std::string("auto"));
        p.shadowMode = shadowModeStr == "deepOpacityMap"
            ? 1u
            : (shadowModeStr == "analytic" ? 2u : (shadowModeStr == "lssRayQuery" ? 3u : 0u));
        const std::string bcsdfModeStr = context.properties().value("bcsdfMode", std::string("adaptive"));
        p.bcsdfMode = bcsdfModeStr == "chiang" ? 1u : (bcsdfModeStr == "farField" ? 2u : 0u);

        readFloat3(context.properties(), "lightDirection", {0.4f, 0.5f, 1.0f}, p.light);
        p.light[3] = strandNumber(context.properties(), "lightIntensity", 3.0f, 0.0f, 30.0f);
        readFloat3(context.properties(), "rimDirection", {-0.55f, 0.45f, -0.70f}, p.rimLight);
        p.rimLight[3] = strandNumber(context.properties(), "rimIntensity", 0.0f, 0.0f, 20.0f);
        readFloat3(context.properties(), "background", {0.025f, 0.025f, 0.025f}, p.background);

        p.groomShading[0] = strandNumber(context.properties(), "multiScatter", 0.55f, 0.0f, 1.0f);
        p.groomShading[1] = strandNumber(context.properties(), "rootAO", 0.0f, 0.0f, 0.9f);
        p.groomShading[2] = strandNumber(context.properties(), "strandVariation", 0.0f, 0.0f, 1.0f);
        p.groomShading[3] = strandNumber(context.properties(), "shadowDensity", 1.25f, 0.1f, 6.0f);
        p.contactShadowParams[0] = strandNumber(context.properties(), "opaqueHeadShadow", 0.0f, 0.0f, 1.0f);
        p.contactShadowParams[1] = strandNumber(context.properties(), "hairOnOpaqueShadow", 0.0f, 0.0f, 1.0f);
        p.contactShadowParams[2] = strandNumber(context.properties(), "scalpContactAO", 0.0f, 0.0f, 1.0f);
        p.contactShadowParams[3] = strandNumber(context.properties(), "opaqueShadowBias", 0.016f, 0.002f, 0.08f);
        readFloat3(context.properties(), "hairOnOpaqueShadowTint", {1.0f, 1.0f, 1.0f}, p.opaqueShadowTint);
        p.opaqueShadowTint[3] = strandNumber(context.properties(), "hairOnOpaqueShadowFloor", 0.36f, 0.0f, 0.9f);

        readFloat3(context.properties(), "ambientTop", {1.0f, 1.0f, 1.0f}, p.ambientTop);
        p.ambientTop[3] = strandNumber(context.properties(), "ambientIntensity", 0.30f, 0.0f, 5.0f);
        readFloat3(context.properties(), "ambientBottom", {0.0f, 0.0f, 0.0f}, p.ambientBottom);

        p.envParams[2] = strandNumber(context.properties(), "envSpecularScale", 1.0f, 0.0f, 5.0f);
        p.envParams[3] = strandNumber(context.properties(), "envTransmissionScale", 1.0f, 0.0f, 5.0f);
        p.envScatterParams[0] = strandNumber(context.properties(), "envMultiScatterScale", 1.0f, 0.0f, 5.0f);
        p.envScatterParams[1] = strandNumber(context.properties(), "sceneLightScale", 1.0f, 0.0f, 10.0f);
        p.envScatterParams[2] = strandNumber(context.properties(), "neuralMsScale", 1.0f, 0.0f, 3.0f);
        p.envScatterParams[3] = strandNumber(context.properties(), "neuralEnvScale", 1.0f, 0.0f, 3.0f);

        const auto giAmbient = context.inputTexture("giAmbient");
        const auto giDirectional = context.inputTexture("giDirectional");
        const auto giGrid = context.inputBuffer("giGrid");
        if (giAmbient.valid() != giDirectional.valid() || giAmbient.valid() != giGrid.valid()) {
            return makeError(Error::InvalidArgument);
        }
        if (giAmbient.valid()) {
            const auto& ambDesc = giAmbient.desc();
            const auto& dirDesc = giDirectional.desc();
            if (ambDesc.width != dirDesc.width || ambDesc.height != dirDesc.height || ambDesc.depth != dirDesc.depth ||
                ambDesc.depth == 0u || giGrid.desc().size < sizeof(p.lumenGiGridZ)) {
                return makeError(Error::InvalidArgument);
            }
            if (!readBuffer(giGrid.buffer(), p.lumenGiGridZ, sizeof(p.lumenGiGridZ))) {
                return makeError(Error::InvalidArgument);
            }
            p.lumenGiAmbient = writer.sampledImageHandle(giAmbient.view());
            p.lumenGiDirectional = writer.sampledImageHandle(giDirectional.view());
            p.lumenGiSampler = writer.samplerHandle({});
            p.hasLumenGi = 1u;
            p.lumenGiParams[0] = float(ambDesc.depth);
            p.lumenGiParams[1] = strandNumber(context.properties(), "lumenGiIntensity", 1.0f, 0.0f, 5.0f);
        }
        const auto rcIndirection = context.inputBuffer("cacheIndirection");
        const auto rcClipmaps = context.inputBuffer("cacheClipmaps");
        const auto rcRadiance = context.inputTexture("cacheRadiance");
        if (rcIndirection.valid() != rcClipmaps.valid() || rcIndirection.valid() != rcRadiance.valid()) {
            return makeError(Error::InvalidArgument);
        }
        if (rcIndirection.valid()) {
            if (rcIndirection.desc().size < sizeof(uint32_t) || rcClipmaps.desc().size < 48u) {
                return makeError(Error::InvalidArgument);
            }
            p.lumenRcIndirection = writer.buffer(rcIndirection.buffer());
            p.lumenRcClipmaps = writer.buffer(rcClipmaps.buffer());
            p.lumenRcRadiance = writer.sampledImageHandle(rcRadiance.view());
            if (p.hasLumenGi == 0u) {
                p.lumenGiSampler = writer.samplerHandle({});
                p.lumenGiParams[1] = strandNumber(context.properties(), "lumenGiIntensity", 1.0f, 0.0f, 5.0f);
            }
            p.hasLumenRc = 1u;
        }
        StrandFrame publishedFrame{};
        bool hasPublishedFrame = false;
        if (frame.desc().size >= sizeof(StrandFrame)) {
            hasPublishedFrame = readBuffer(frame.buffer(), &publishedFrame, sizeof(publishedFrame));
        }
        if (context.properties().value("useSceneLights", false) && context.world() != nullptr) {
            if (!hasPublishedFrame) {
                return makeError(Error::InvalidArgument);
            }
            const float3 groomCenter{
                publishedFrame.domViews[0].originSlab[0],
                publishedFrame.domViews[0].originSlab[1],
                publishedFrame.domViews[0].originSlab[2],
            };
            const uint32_t activeDomViews = std::clamp(publishedFrame.domViewCount, 1u, kStrandMaxDomViews);
            std::vector<StrandSceneLight> sceneLights;
            collectStrandSceneLights(context.world(), groomCenter, activeDomViews, sceneLights);
            p.useSceneLights = 1u;
            if (!sceneLights.empty()) {
                const bool changed = sceneLights.size() != uploadedSceneLights_.size() || !sceneLightsBuffer_ ||
                    std::memcmp(sceneLights.data(), uploadedSceneLights_.data(),
                                sceneLights.size() * sizeof(StrandSceneLight)) != 0;
                if (changed) {
                    const uint64_t bytes = sceneLights.size() * sizeof(StrandSceneLight);
                    auto created = device_->createBuffer(BufferDesc{
                        .size = bytes,
                        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                        .memoryLocation = MemoryLocation::Device,
                    });
                    if (!created || !*created) {
                        return makeError(created ? Error::Failure : created.error());
                    }
                    bool wroteLightsTransfer = false;
                    if (auto r = stageAndCopy(*device_, commands, created->get(), 0, sceneLights.data(),
                                              static_cast<size_t>(bytes), wroteLightsTransfer);
                        !r) {
                        return r;
                    }
                    if (wroteLightsTransfer) {
                        if (auto r = transferToShadersBarrier(commands); !r) {
                            return r;
                        }
                    }
                    sceneLightsBuffer_ = std::move(*created);
                    uploadedSceneLights_ = std::move(sceneLights);
                }
                if (auto* frameCtx = RenderFrameContext::from(commands)) {
                    frameCtx->retain(sceneLightsBuffer_);
                }
                p.sceneLights = writer.bufferSpan<StrandSceneLight>(sceneLightsBuffer_.get());
                p.sceneLightCount = uint32_t(uploadedSceneLights_.size());
            }
        }

        float hdriSunCoreRmsDeg = 1.5f;
        Buffer* activeEnvShBuf = nullptr;
        Buffer* activeEnvPrefilteredBuf = nullptr;
        TextureView* activeEnvRadianceView = nullptr;
        TextureView* activeEnvPrefilteredView = nullptr;
        SamplerDesc activeEnvPrefilteredSampler{};
        bool hasActiveEnvPrefilteredSampler = false;
        if (context.properties().value("useEnvironmentLighting", false)) {
            if (const auto* envRes = context.resources<EnvironmentResourceSet>()) {
                const auto& env = envRes->lighting;
                if (env.settings.enabled) {
                    const float envScale = strandNumber(context.properties(), "envIntensity", 1.0f, 0.0f, 10.0f);
                    p.envParams[0] = env.settings.intensity * envScale;
                    p.envParams[1] = env.settings.rotationDegrees * (std::numbers::pi_v<float> / 180.0f);
                    p.envParams[2] = strandNumber(context.properties(), "envSpecularScale", 1.0f, 0.0f, 5.0f);
                    p.envParams[3] = strandNumber(context.properties(), "envTransmissionScale", 1.0f, 0.0f, 5.0f);
                    p.envScatterParams[0] = strandNumber(context.properties(), "envMultiScatterScale", 1.0f, 0.0f, 5.0f);
                    if (env.sphericalHarmonicsBuffer && env.prefilteredSpecularBuffer) {
                        p.envIrradianceSH = writer.bufferSpan<float[4]>(env.sphericalHarmonicsBuffer);
                        p.envPrefiltered = writer.bufferSpan<float[4]>(env.prefilteredSpecularBuffer);
                        activeEnvShBuf = env.sphericalHarmonicsBuffer;
                        activeEnvPrefilteredBuf = env.prefilteredSpecularBuffer;
                        p.hasEnvIBL = 1u;
                        if (env.prefilteredSpecularView != nullptr && env.prefilteredSpecularSampler != nullptr) {
                            p.envPrefilteredTex = writer.sampledImageHandle(env.prefilteredSpecularView);
                            p.envPrefilteredSampler = writer.samplerHandle(*env.prefilteredSpecularSampler);
                            activeEnvPrefilteredView = env.prefilteredSpecularView;
                            activeEnvPrefilteredSampler = *env.prefilteredSpecularSampler;
                            hasActiveEnvPrefilteredSampler = true;
                            p.hasEnvPrefilteredTex = 1u;
                        }
                    }
                    if (env.mapAvailable && env.radianceView) {
                        p.envRadiance = writer.sampledImageHandle(env.radianceView);
                        p.envSampler = writer.samplerHandle({.addressU = SamplerAddressMode::Repeat});
                        activeEnvRadianceView = env.radianceView;
                        p.hasEnvRadiance = 1u;
                        p.envBackground =
                            (env.settings.visible && context.properties().value("envBackground", true)) ? 1u : 0u;
                    }
                    if (env.dominantPeak.hasSunPeak) {
                        const float rotRad = p.envParams[1];
                        const float c = std::cos(rotRad);
                        const float s = std::sin(rotRad);
                        const auto& d = env.dominantPeak.dominantDir;
                        // Inverse of strandRotateEnvDir(worldDir, rotRad) maps HDRI local -> world.
                        p.hdriSunDirPeak[0] = c * d[0] + s * d[2];
                        p.hdriSunDirPeak[1] = d[1];
                        p.hdriSunDirPeak[2] = -s * d[0] + c * d[2];
                        p.hdriSunDirPeak[3] = 1.0f;
                        p.hdriSunIrradianceCap[0] = env.dominantPeak.sunIrradiance[0] * p.envParams[0];
                        p.hdriSunIrradianceCap[1] = env.dominantPeak.sunIrradiance[1] * p.envParams[0];
                        p.hdriSunIrradianceCap[2] = env.dominantPeak.sunIrradiance[2] * p.envParams[0];
                        p.hdriSunIrradianceCap[3] = env.dominantPeak.peakCap;
                        hdriSunCoreRmsDeg = std::clamp(env.dominantPeak.sunCoreRmsDeg, 0.35f, 8.0f);
                    }
                }
            }
        }

        const bool publishScreenTraceHistory = context.properties().value("publishScreenTraceHistory", false);
        std::array<std::string, 2> screenHistoryNames{};
        if (publishScreenTraceHistory) {
            screenHistoryNames = lumenScreenTraceHistoryNames(context.passName());
            auto& graphHistory = context.graphHistoryResources();
            if (auto r = ensureLumenScreenTraceHistory(
                    graphHistory, screenHistoryNames, context.width(), context.height(), false);
                !r) {
                return r;
            }
            for (const auto& name : screenHistoryNames) {
                if (auto r = graphHistory.transitionTexture(
                        commands, name, HistorySlot::Current, ResourceState::General, true);
                    !r) {
                    return r;
                }
            }
            const auto currentHistDepth = graphHistory.texture(screenHistoryNames[0], HistorySlot::Current);
            const auto currentHistColor = graphHistory.texture(screenHistoryNames[1], HistorySlot::Current);
            if (!currentHistDepth.view || !currentHistColor.view) {
                return makeError(Error::InvalidArgument);
            }
            p.screenHistoryDepth = writer.storageImageHandle(currentHistDepth.view);
            p.screenHistoryColor = writer.storageImageHandle(currentHistColor.view);
            p.publishScreenTraceHistory = 1u;
            p.lumenGiParams[2] =
                strandNumber(context.properties(), "strandDepthOpacityThreshold", 0.35f, 0.05f, 0.95f);
        }

        const std::string msModeStr = context.properties().value("multiScatterMode", std::string("dualScattering"));
        uint32_t neuralModeVal = 0u;
        if (msModeStr == "neural") { neuralModeVal = 1u; }
        else if (msModeStr == "splitCompare") { neuralModeVal = 2u; }

        const std::string debugViewStr = context.properties().value("neuralDebugView", std::string("none"));
        uint32_t neuralDebugViewVal = 0u;
        if (debugViewStr == "tauLight") { neuralDebugViewVal = 1u; }
        else if (debugViewStr == "tauNear") { neuralDebugViewVal = 2u; }
        else if (debugViewStr == "tauAvg") { neuralDebugViewVal = 3u; }
        else if (debugViewStr == "phiMs") { neuralDebugViewVal = 4u; }
        else if (debugViewStr == "psiEnv") { neuralDebugViewVal = 5u; }
        else if (debugViewStr == "diffHeatmap") { neuralDebugViewVal = 6u; }
        else if (debugViewStr == "signedBack") { neuralDebugViewVal = 7u; }
        else if (debugViewStr == "lssShadow") { neuralDebugViewVal = 8u; }

        const std::string layerStrategyStr = context.properties().value("neuralLayerStrategy", std::string("cached"));
        uint32_t neuralLayerStrategyVal = 0u;
        if (layerStrategyStr == "allLayers") { neuralLayerStrategyVal = 1u; }
        else if (layerStrategyStr == "frontOnly") { neuralLayerStrategyVal = 2u; }

        const bool neuralEnabled = (neuralModeVal != 0u) || (neuralDebugViewVal != 0u);
        bool neuralUseCoopVec = false;
        uint32_t neuralHiddenDim = 32u;
        uint32_t neuralHiddenLayers = 2u;
        std::shared_ptr<const HairNeuralResources> activeNeuralResources;
        TextureView* activeOptContextView = nullptr;
        TextureView* activeOptVolumeMaskView = nullptr;
        TextureView* activeLssKeyView = nullptr;
        TextureView* activeLssAuxView = nullptr;
        p.neuralMode = neuralModeVal;
        p.neuralLayerStrategy = neuralLayerStrategyVal;
        p.neuralDebugView = neuralDebugViewVal;
        p.neuralParams[0] = strandNumber(context.properties(), "neuralSplitPos", 0.50f, 0.0f, 1.0f);
        p.neuralParams[1] = strandNumber(context.properties(), "neuralDomTauScale", 1.0f, 0.1f, 4.0f);
        p.neuralParams[2] = strandNumber(context.properties(), "neuralContextDensityScale", 1.0f, 0.1f, 4.0f);
        p.neuralParams[3] = strandNumber(context.properties(), "neuralDiffGain", 4.0f, 0.5f, 32.0f);

        if (neuralEnabled) {
            const std::string profileStr = context.properties().value("neuralProfile", std::string("balanced"));
            HairNeuralProfile profile = HairNeuralProfile::Balanced;
            if (profileStr == "perf") { profile = HairNeuralProfile::Performance; }
            else if (profileStr == "quality") { profile = HairNeuralProfile::Quality; }

            std::string neuralLog;
            const std::string modelPathOverride = context.properties().value("neuralModelPath", std::string{});
            auto neuralRes = !modelPathOverride.empty()
                ? hairNeuralResourcesFromPath(*device_, **registry, std::filesystem::path(modelPathOverride), neuralLog)
                : hairNeuralResources(*device_, **registry, profile, neuralLog);
            if (!neuralRes) {
                spdlog::error("[StrandLightingPass] {}", neuralLog);
                return makeError(neuralRes.error());
            }
            activeNeuralResources = *neuralRes;
            const auto& res = *activeNeuralResources;
            const std::string backendStr = context.properties().value("neuralBackend", std::string("auto"));
            if (backendStr == "coopVec") {
                if (!device_->capabilities().cooperativeVector || !res.coopVec.valid()) {
                    spdlog::error("[StrandLightingPass] Requested neuralBackend=coopVec but device lacks VK_NV_cooperative_vector");
                    return makeError(Error::Unsupported);
                }
                neuralUseCoopVec = true;
            } else if (backendStr == "portable") {
                neuralUseCoopVec = false;
            } else {
                neuralUseCoopVec = device_->capabilities().cooperativeVector && res.coopVec.valid();
            }

            const HairNeuralBackendResources& activeWeights = neuralUseCoopVec ? res.coopVec : res.portable;
            if (!activeWeights.valid()) {
                return makeError(Error::Failure);
            }
            neuralHiddenDim = res.spec.hiddenDim;
            neuralHiddenLayers = res.spec.hiddenLayerCount;
            p.neuralWeightBuffer = writer.buffer(activeWeights.buffer.get());
            for (uint32_t i = 0u; i < 4u; ++i) {
                p.neuralWeightOffsets0[i] = activeWeights.weightOffsets0[i];
                p.neuralWeightOffsets1[i] = activeWeights.weightOffsets1[i];
                p.neuralBiasOffsets0[i] = activeWeights.biasOffsets0[i];
                p.neuralBiasOffsets1[i] = activeWeights.biasOffsets1[i];
            }
            p.neuralDecodeParams[0] = res.metadata.logitMin;
            p.neuralDecodeParams[1] = res.metadata.logitMax;
            p.neuralDecodeParams[2] = res.metadata.outputBias;
            p.neuralDecodeParams[3] = res.metadata.outputScale;
            const bool neuralFullGamut = (res.metadata.flags & kHairNeuralFlagFullGamut) != 0u;
            const bool neuralRimMs = context.properties().value("neuralRimMs", false);
            const uint32_t schemaVer = std::clamp(res.spec.featureSchemaVersion, kHairNeuralFeatureSchemaV2, kHairNeuralFeatureSchemaV4);
            p.neuralFlags = 1u | (neuralUseCoopVec ? 2u : 0u) | (neuralFullGamut ? 4u : 0u) |
                            (neuralRimMs ? 8u : 0u) | ((schemaVer & 0xFu) << 4u);

            auto externalOptLut = context.inputTexture("opticalContextLut");
            if (externalOptLut.valid()) {
                p.opticalContextLut = writer.sampledImageHandle(externalOptLut.view());
                p.opticalContextSampler = writer.samplerHandle({});
                activeOptContextView = externalOptLut.view();
                p.hasOpticalContext = 1u;
            } else if (hasPublishedFrame && publishedFrame.segmentCount > 0u &&
                       publishedFrame.optBoundsInvExtentFlag[3] > 0.5f) {
                if (!optContextClearProgram_.valid() || !optContextSplatProgram_.valid() ||
                    !optContextIntegrateProgram_.valid()) {
                    const auto compileOptKernel = [&](const char* entry, const char* dbg, ComputeKernel& out) -> Result<> {
                        std::string optLog;
                        return ShaderRegistry::instance().getComputeKernel(
                            *device_,
                            {.moduleName = "Features/Strands/StrandOpticalContext",
                             .entryPointName = entry,
                             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                            {.parameters = parameterAbi<StrandOpticalContextParams>(kStrandOpticalContextABI),
                             .debugName = dbg},
                            out, optLog);
                    };
                    if (auto r = compileOptKernel("strandOpticalContextClearMain", "StrandOptContextClear", optContextClearProgram_); !r) { return r; }
                    if (auto r = compileOptKernel("strandOpticalContextSplatMain", "StrandOptContextSplat", optContextSplatProgram_); !r) { return r; }
                    if (auto r = compileOptKernel("strandOpticalContextIntegrateMain", "StrandOptContextIntegrate", optContextIntegrateProgram_); !r) { return r; }
                }
                if (!opticalDensityBuffer_) {
                    auto created = device_->createBuffer(BufferDesc{
                        .size = uint64_t(kStrandOpticalContextVoxels) * sizeof(uint32_t),
                        .usage = BufferUsageBits::Storage,
                        .memoryLocation = MemoryLocation::Device,
                    });
                    if (!created || !*created) {
                        return makeError(created ? Error::Failure : created.error());
                    }
                    opticalDensityBuffer_ = std::move(*created);
                }
                if (!opticalContextTexture_ || !opticalContextView_ ||
                    !opticalVolumeMaskTexture_ || !opticalVolumeMaskView_) {
                    auto createdTex = device_->createTexture(TextureDesc{
                        .type = TextureType::Texture3D,
                        .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
                        .format = Format::RGBA16Sfloat,
                        .width = kStrandOpticalContextDim,
                        .height = kStrandOpticalContextDim,
                        .depth = kStrandOpticalContextDim,
                    });
                    if (!createdTex || !*createdTex) {
                        return makeError(createdTex ? Error::Failure : createdTex.error());
                    }
                    auto createdView = device_->createTextureView(**createdTex, {});
                    if (!createdView || !*createdView) {
                        return makeError(createdView ? Error::Failure : createdView.error());
                    }
                    auto createdVolMask = device_->createTexture(TextureDesc{
                        .type = TextureType::Texture3D,
                        .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
                        .format = Format::RGBA16Sfloat,
                        .width = kStrandOpticalContextDim,
                        .height = kStrandOpticalContextDim,
                        .depth = kStrandOpticalContextDim,
                    });
                    if (!createdVolMask || !*createdVolMask) {
                        return makeError(createdVolMask ? Error::Failure : createdVolMask.error());
                    }
                    auto createdVolMaskView = device_->createTextureView(**createdVolMask, {});
                    if (!createdVolMaskView || !*createdVolMaskView) {
                        return makeError(createdVolMaskView ? Error::Failure : createdVolMaskView.error());
                    }
                    opticalContextTexture_ = std::move(*createdTex);
                    opticalContextView_ = std::move(*createdView);
                    opticalVolumeMaskTexture_ = std::move(*createdVolMask);
                    opticalVolumeMaskView_ = std::move(*createdVolMaskView);
                    opticalContextLayout_ = TextureLayout::Undefined;
                    opticalContextBaked_ = false;
                }
                if (auto* frameCtx = RenderFrameContext::from(commands)) {
                    frameCtx->retain(opticalDensityBuffer_);
                    frameCtx->retain(opticalContextTexture_);
                    frameCtx->retain(opticalContextView_);
                    frameCtx->retain(opticalVolumeMaskTexture_);
                    frameCtx->retain(opticalVolumeMaskView_);
                }

                const scene::Scene* activeScene =
                    context.world() != nullptr ? context.world()->scene() : context.runtimeScene();
                const uint64_t activeSceneId = activeScene != nullptr ? activeScene->resourceIdentity() : 0ull;
                const auto* groomSub = context.subsystem<GroomSubsystem>();
                const bool hasDynamicSim = (groomSub != nullptr) &&
                    (groomSub->snapshot().hasSimulationData() || groomSub->snapshot().hasScalpDeformData());
                const uint64_t groomGeomRev = (groomSub != nullptr) ? groomSub->snapshot().geometryRevision : 0u;
                const bool boundsChanged =
                    std::memcmp(lastOptBoundsMin_, publishedFrame.optBoundsMinCharD, sizeof(lastOptBoundsMin_)) != 0 ||
                    std::memcmp(lastOptInvExtent_, publishedFrame.optBoundsInvExtentFlag, sizeof(lastOptInvExtent_)) != 0;
                const bool skyProbeChanged =
                    !skyProbeBaked_ || skyProbeSceneId_ != activeSceneId || boundsChanged;
                const bool needsBake = !opticalContextBaked_ || hasDynamicSim || boundsChanged || skyProbeChanged ||
                    lastOptSegmentsBuffer_ != segments.buffer() ||
                    lastOptSegmentCount_ != publishedFrame.segmentCount ||
                    lastOptGroomRevision_ != groomGeomRev ||
                    lastOptPhase_ != publishedFrame.phase ||
                    lastOptAmplitude_ != publishedFrame.amplitude ||
                    lastOptDensity_ != publishedFrame.density;

                if (needsBake) {
                    ParameterWriter optWriter(*device_, **registry, RenderFrameContext::from(commands));
                    StrandOpticalContextParams op{};
                    op.segmentsHot = optWriter.bufferSpan<StrandSegmentHot>(segments.buffer(), BufferRange{0, hotRegionBytes});
                    op.frame = optWriter.bufferSpan<StrandFrame>(frame.buffer());
                    op.densityGrid = optWriter.bufferSpan<uint32_t>(opticalDensityBuffer_.get());
                    op.outOpticalContextLut = optWriter.storageImageHandle(opticalContextView_.get());
                    op.outOpticalVolumeMask = optWriter.storageImageHandle(opticalVolumeMaskView_.get());
                    op.hasVolumeMask = 1u;
                    op.segmentCount = publishedFrame.segmentCount;

                    const float3 optMin{
                        publishedFrame.optBoundsMinCharD[0],
                        publishedFrame.optBoundsMinCharD[1],
                        publishedFrame.optBoundsMinCharD[2],
                    };
                    const float3 optInvExt{
                        publishedFrame.optBoundsInvExtentFlag[0],
                        publishedFrame.optBoundsInvExtentFlag[1],
                        publishedFrame.optBoundsInvExtentFlag[2],
                    };
                    const float3 optExtent{
                        1.0f / std::max(optInvExt.x, 1e-5f),
                        1.0f / std::max(optInvExt.y, 1e-5f),
                        1.0f / std::max(optInvExt.z, 1e-5f),
                    };
                    const float dimF = float(kStrandOpticalContextDim);
                    const float dx = optExtent.x / dimF;
                    const float dy = optExtent.y / dimF;
                    const float dz = optExtent.z / dimF;
                    op.boundsMinScale[0] = optMin.x;
                    op.boundsMinScale[1] = optMin.y;
                    op.boundsMinScale[2] = optMin.z;
                    op.boundsMinScale[3] = 1.0f;
                    op.invExtentCharD[0] = optInvExt.x;
                    op.invExtentCharD[1] = optInvExt.y;
                    op.invExtentCharD[2] = optInvExt.z;
                    op.invExtentCharD[3] = publishedFrame.optBoundsMinCharD[3];
                    op.voxelSizeAndInvVol[0] = dx;
                    op.voxelSizeAndInvVol[1] = dy;
                    op.voxelSizeAndInvVol[2] = dz;
                    op.voxelSizeAndInvVol[3] = 1.0f / std::max(dx * dy * dz, 1e-12f);

                    uint32_t colliderCount = 0u;
                    const bool useAutoHeadColliders = context.properties().value("useAutoHeadColliders", true);
                    if (useAutoHeadColliders && groomSub != nullptr && groomSub->snapshot().autoColliderCount > 0u) {
                        float3 rootShift{0.0f, 0.0f, 0.0f};
                        if (const auto* rigSub = context.subsystem<CharacterRigSubsystem>();
                            rigSub != nullptr && rigSub->hasActiveRigForScene(activeScene)) {
                            rootShift = rigSub->liveRootWorldOffset();
                        }
                        colliderCount = std::min(groomSub->snapshot().autoColliderCount, kGroomMaxColliders);
                        for (uint32_t ci = 0u; ci < colliderCount; ++ci) {
                            op.colliders[ci] = groomSub->snapshot().autoColliders[ci];
                            op.colliders[ci].p0Radius[0] += rootShift.x;
                            op.colliders[ci].p0Radius[1] += rootShift.y;
                            op.colliders[ci].p0Radius[2] += rootShift.z;
                            if (op.colliders[ci].p0Radius[3] >= 0.0f) {
                                op.colliders[ci].p1Radius[0] += rootShift.x;
                                op.colliders[ci].p1Radius[1] += rootShift.y;
                                op.colliders[ci].p1Radius[2] += rootShift.z;
                            }
                        }
                    }
                    op.colliderCount = colliderCount;

                    // Generic multi-view opaque-DOM visual-hull solid body carving when analytical
                    // head colliders are absent (animal fur bodies, multi-sphere/bust libraries, props).
                    uint32_t useOpaqueDomHull = 0u;
                    if (colliderCount == 0u && opaqueDomDepth.valid() && publishedFrame.hasDom != 0u &&
                        publishedFrame.domViewCount >= 2u && publishedFrame.domResolution > 0u) {
                        const uint32_t views = std::min(publishedFrame.domViewCount, kStrandMaxDomViews);
                        float minFwdDot = 1.0f;
                        for (uint32_t a = 0u; a < views; ++a) {
                            const float* fa = publishedFrame.domViews[a].fwdHalfZ;
                            for (uint32_t b = a + 1u; b < views; ++b) {
                                const float* fb = publishedFrame.domViews[b].fwdHalfZ;
                                minFwdDot = std::min(minFwdDot, fa[0] * fb[0] + fa[1] * fb[1] + fa[2] * fb[2]);
                            }
                        }
                        if (minFwdDot <= 0.25f) {
                            op.opaqueDomDepth = optWriter.sampledImageHandle(opaqueDomDepth.view());
                            useOpaqueDomHull = 1u;
                        }
                    }
                    op.useOpaqueDomHull = useOpaqueDomHull;

                    if (skyProbeChanged) {
                        std::vector<float> skyDepths;
                        const float3 optMax = optMin + optExtent;
                        skyProbeActive_ = (activeScene != nullptr) &&
                            bakeExternalSkyProbeDepths(*activeScene, optMin, optMax, kStrandSkyProbeResolution,
                                                       cachedSkyViews_, skyDepths);
                        if (skyProbeActive_) {
                            const uint64_t skyBytes = uint64_t(skyDepths.size()) * sizeof(float);
                            if (!skyProbeDepthBuffer_ || skyProbeDepthBuffer_->desc().size != skyBytes) {
                                auto createdSky = device_->createBuffer(BufferDesc{
                                    .size = skyBytes,
                                    .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                                    .memoryLocation = MemoryLocation::Device,
                                });
                                if (!createdSky || !*createdSky) {
                                    return makeError(createdSky ? Error::Failure : createdSky.error());
                                }
                                skyProbeDepthBuffer_ = std::move(*createdSky);
                            }
                            bool wroteSkyTransfer = false;
                            if (auto r = stageAndCopy(*device_, commands, skyProbeDepthBuffer_.get(), 0,
                                                      skyDepths.data(), static_cast<size_t>(skyBytes),
                                                      wroteSkyTransfer);
                                !r) {
                                return r;
                            }
                            if (wroteSkyTransfer) {
                                if (auto r = transferToShadersBarrier(commands); !r) {
                                    return r;
                                }
                            }
                        }
                        skyProbeSceneId_ = activeSceneId;
                        skyProbeBaked_ = true;
                    }
                    if (skyProbeActive_ && skyProbeDepthBuffer_) {
                        if (auto* frameCtx = RenderFrameContext::from(commands)) {
                            frameCtx->retain(skyProbeDepthBuffer_);
                        }
                        op.skyProbeDepth = optWriter.bufferSpan<float>(skyProbeDepthBuffer_.get());
                        op.skyProbeResolution = kStrandSkyProbeResolution;
                        std::memcpy(op.skyViews, cachedSkyViews_, sizeof(op.skyViews));
                    } else {
                        op.skyProbeResolution = 0u;
                    }

                    auto opEncoded = optWriter.encode(op, kStrandOpticalContextABI);
                    if (!opEncoded) {
                        return makeError(opEncoded.error());
                    }

                    auto scope = context.profileScope(commands, "StrandOpticalContextBake");
                    if (auto r = optContextClearProgram_.dispatch(
                            commands, *opEncoded, (kStrandOpticalContextVoxels + 255u) / 256u, 1u);
                        !r) {
                        return r;
                    }
                    if (auto r = computeBarrier(commands); !r) { return r; }
                    if (auto r = optContextSplatProgram_.dispatch(
                            commands, *opEncoded, (publishedFrame.segmentCount + 127u) / 128u, 1u);
                        !r) {
                        return r;
                    }
                    if (auto r = computeBarrier(commands); !r) { return r; }

                    TextureBarrierDesc toGeneral[2]{
                        {
                            .texture = opticalContextTexture_.get(),
                            .oldLayout = opticalContextLayout_,
                            .newLayout = TextureLayout::General,
                            .before = {PipelineStageBits::ComputeShader,
                                       opticalContextLayout_ == TextureLayout::Undefined
                                           ? AccessBits::None : AccessBits::ShaderRead},
                            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        },
                        {
                            .texture = opticalVolumeMaskTexture_.get(),
                            .oldLayout = opticalContextLayout_,
                            .newLayout = TextureLayout::General,
                            .before = {PipelineStageBits::ComputeShader,
                                       opticalContextLayout_ == TextureLayout::Undefined
                                           ? AccessBits::None : AccessBits::ShaderRead},
                            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        },
                    };
                    if (auto r = commands.synchronize(BarrierDesc{.textures = {toGeneral, 2}}); !r) { return r; }

                    const uint32_t lutGroups = (kStrandOpticalContextDim + 7u) / 8u;
                    if (auto r = optContextIntegrateProgram_.dispatch(
                            commands, *opEncoded, lutGroups, lutGroups, lutGroups);
                        !r) {
                        return r;
                    }

                    TextureBarrierDesc toRead[2]{
                        {
                            .texture = opticalContextTexture_.get(),
                            .oldLayout = TextureLayout::General,
                            .newLayout = TextureLayout::ShaderRead,
                            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
                        },
                        {
                            .texture = opticalVolumeMaskTexture_.get(),
                            .oldLayout = TextureLayout::General,
                            .newLayout = TextureLayout::ShaderRead,
                            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
                        },
                    };
                    if (auto r = commands.synchronize(BarrierDesc{.textures = {toRead, 2}}); !r) { return r; }
                    opticalContextLayout_ = TextureLayout::ShaderRead;
                    opticalContextBaked_ = true;
                    lastOptSegmentsBuffer_ = segments.buffer();
                    lastOptSegmentCount_ = publishedFrame.segmentCount;
                    lastOptGroomRevision_ = groomGeomRev;
                    lastOptPhase_ = publishedFrame.phase;
                    lastOptAmplitude_ = publishedFrame.amplitude;
                    lastOptDensity_ = publishedFrame.density;
                    std::memcpy(lastOptBoundsMin_, publishedFrame.optBoundsMinCharD, sizeof(lastOptBoundsMin_));
                    std::memcpy(lastOptInvExtent_, publishedFrame.optBoundsInvExtentFlag, sizeof(lastOptInvExtent_));
                }

                p.opticalContextLut = writer.sampledImageHandle(opticalContextView_.get());
                p.opticalVolumeMask = writer.sampledImageHandle(opticalVolumeMaskView_.get());
                p.opticalContextSampler = writer.samplerHandle({});
                activeOptContextView = opticalContextView_.get();
                activeOptVolumeMaskView = opticalVolumeMaskView_.get();
                p.hasOpticalContext = 1u;
                p.neuralFlags |= 256u;
            }
        }

        const bool specHasLumenRc = (p.hasLumenRc != 0u) && (p.lumenGiParams[1] > 0.0f);
        const bool specHasLumenGi = (p.hasLumenGi != 0u) && (p.lumenGiParams[1] > 0.0f);
        bool specHasNearField = (p.bcsdfMode != 2u);
        uint32_t activeMaterialCount = uint32_t(std::min<uint64_t>(
            materials.desc().size / sizeof(SceneMaterialData), kMaxMaterials));
        if (hasPublishedFrame) {
            if (const auto* groomSubsystem = context.subsystem<GroomSubsystem>();
                groomSubsystem != nullptr && groomSubsystem->snapshot().valid() &&
                groomSubsystem->snapshot().segmentCount == publishedFrame.segmentCount) {
                const GroomSnapshot& snap = groomSubsystem->snapshot();
                if (snap.materialCount > 0u) {
                    activeMaterialCount = std::min(snap.materialCount, kMaxMaterials);
                }
                if (p.bcsdfMode == 0u) {
                    if (!snap.hasNearFieldMaterial) {
                        specHasNearField = false;
                    } else if (publishedFrame.hasDom != 0u && snap.maxRadius > 0.0f) {
                        const auto& dv0 = publishedFrame.domViews[0];
                        const float3 center{dv0.originSlab[0], dv0.originSlab[1], dv0.originSlab[2]};
                        const float halfDiag = length(float3{dv0.rightHalfX[3], dv0.upHalfY[3], dv0.fwdHalfZ[3]});
                        const float3 camEye{
                            publishedFrame.camera.eyeNear[0], publishedFrame.camera.eyeNear[1], publishedFrame.camera.eyeNear[2]};
                        const float3 camFwd{
                            publishedFrame.camera.forwardFar[0], publishedFrame.camera.forwardFar[1], publishedFrame.camera.forwardFar[2]};
                        const float minViewZ = std::max(dot(center - camEye, camFwd) - halfDiag,
                                                        std::max(publishedFrame.camera.eyeNear[3], 1e-4f));
                        const float rightTan = publishedFrame.camera.rightTan[3];
                        const float camScaleMin = rightTan > 0.0f ? (minViewZ * rightTan) : std::max(-rightTan, 1e-4f);
                        const float lodRadiusScale = std::max(publishedFrame.lodParams[0], 1.0f);
                        const float maxPixelRadiusBound =
                            (snap.maxRadius * lodRadiusScale) * float(publishedFrame.height) * 0.5f /
                            std::max(camScaleMin, 1e-8f);
                        if (maxPixelRadiusBound < 0.84f) {
                            specHasNearField = false;
                        }
                    }
                }
            }
        }
        p.materialCount = activeMaterialCount;
        // P1-4B Real-Time Blackwell LSS RayQuery Soft-Sun Shadows + Decoupled Spatio-Temporal Filter.
        // Strictly lazy-allocated ONLY when shadowMode == "lssRayQuery" and Scene TLAS is bound (0 MB / 0 ms in DOM mode).
        auto* sceneTlas = context.inputAccelerationStructure("accelerationStructure");
        const bool useLssRayQuery = (p.shadows != 0u) && (p.shadowMode == 3u) &&
            (sceneTlas != nullptr) && device_->capabilities().rayQuery &&
            hasPublishedFrame && (publishedFrame.segmentCount > 0u);
        if (useLssRayQuery) {
            const uint32_t width = context.width();
            const uint32_t height = context.height();
            const std::string lssFilterStr = context.properties().value("lssFilterMode", std::string("spatiotemporal"));
            uint32_t lssFilterMode = kStrandLssFilterSpatiotemporal;
            if (lssFilterStr == "off") { lssFilterMode = kStrandLssFilterOff; }
            else if (lssFilterStr == "spatial") { lssFilterMode = kStrandLssFilterSpatial; }
            else if (lssFilterStr == "temporal") { lssFilterMode = kStrandLssFilterTemporal; }

            // Resolve primary key, secondary/rim, and optional unaligned HDRI sun directions matching NativeStrands.slang.
            auto normalizeVec3 = [](float x, float y, float z, float3 fallback) {
                const float l2 = x * x + y * y + z * z;
                if (l2 <= 1e-12f) { return fallback; }
                const float inv = 1.0f / std::sqrt(l2);
                return float3{x * inv, y * inv, z * inv};
            };
            const float3 groomCenter{
                publishedFrame.domViews[0].originSlab[0],
                publishedFrame.domViews[0].originSlab[1],
                publishedFrame.domViews[0].originSlab[2],
            };
            auto resolveSceneLightDir = [&](const StrandSceneLight& sl) -> float3 {
                if (sl.directionType[3] < 0.5f) {
                    return normalizeVec3(-sl.directionType[0], -sl.directionType[1], -sl.directionType[2], {0.0f, 1.0f, 0.0f});
                }
                return normalizeVec3(
                    sl.positionRange[0] - groomCenter.x,
                    sl.positionRange[1] - groomCenter.y,
                    sl.positionRange[2] - groomCenter.z,
                    {0.0f, 1.0f, 0.0f});
            };

            float3 wiKey = normalizeVec3(p.light[0], p.light[1], p.light[2], {0.0f, 0.0f, 1.0f});
            float3 wiRim = normalizeVec3(p.rimLight[0], p.rimLight[1], p.rimLight[2], {-0.55f, 0.45f, -0.70f});
            bool hasKeyLight = (p.light[3] > 1e-4f);
            bool hasRimLight = (p.rimLight[3] > 1e-4f);
            if (p.useSceneLights != 0u && !uploadedSceneLights_.empty() && p.envScatterParams[1] > 0.0f) {
                uint32_t primaryIdx = UINT32_MAX;
                uint32_t secondaryIdx = UINT32_MAX;
                for (uint32_t li = 0u; li < uint32_t(uploadedSceneLights_.size()); ++li) {
                    const uint32_t slot = uint32_t(std::lround(uploadedSceneLights_[li].spotOrHalfWidth[3]));
                    if (slot == 1u && primaryIdx == UINT32_MAX) { primaryIdx = li; }
                    else if (slot == 2u && secondaryIdx == UINT32_MAX) { secondaryIdx = li; }
                }
                if (primaryIdx == UINT32_MAX) { primaryIdx = 0u; }
                if (secondaryIdx == UINT32_MAX && uploadedSceneLights_.size() > 1u) {
                    for (uint32_t li = 0u; li < uint32_t(uploadedSceneLights_.size()); ++li) {
                        if (li != primaryIdx) { secondaryIdx = li; break; }
                    }
                }
                if (primaryIdx < uploadedSceneLights_.size()) {
                    const auto& sl = uploadedSceneLights_[primaryIdx];
                    wiKey = resolveSceneLightDir(sl);
                    hasKeyLight = (sl.colorShadow[0] + sl.colorShadow[1] + sl.colorShadow[2]) > 1e-4f;
                }
                if (secondaryIdx < uploadedSceneLights_.size()) {
                    const auto& sl = uploadedSceneLights_[secondaryIdx];
                    wiRim = resolveSceneLightDir(sl);
                    hasRimLight = (sl.colorShadow[0] + sl.colorShadow[1] + sl.colorShadow[2]) > 1e-4f;
                } else {
                    hasRimLight = false;
                }
            }

            const bool hasHdriSun = (p.hdriSunDirPeak[3] >= 0.5f) &&
                ((p.hdriSunIrradianceCap[0] + p.hdriSunIrradianceCap[1] + p.hdriSunIrradianceCap[2]) > 1e-4f);
            const float3 wiSun = hasHdriSun
                ? normalizeVec3(p.hdriSunDirPeak[0], p.hdriSunDirPeak[1], p.hdriSunDirPeak[2], {0.0f, 1.0f, 0.0f})
                : float3{0.0f, 1.0f, 0.0f};
            const bool hasSeparateSun = hasHdriSun && (dot(wiKey, wiSun) < 0.985f);
            const uint32_t auxLayers = hasSeparateSun ? 2u : (hasRimLight ? 1u : 0u);

            // Lazy compile LSS kernels
            if (!lssTraceProgram_.valid() || !lssTemporalProgram_.valid() || !lssSpatialProgram_.valid()) {
                auto compileLss = [&](const ShaderRequest& req, const char* dbg, ComputeKernel& out) -> Result<> {
                    ShaderRequestView view(req);
                    std::string lssLog;
                    auto r = ShaderRegistry::instance().getComputeKernel(
                        *device_, view.desc(),
                        {.parameters = parameterAbi<StrandLssShadowParams>(kStrandLssShadowABI), .debugName = dbg},
                        out, lssLog);
                    if (!r) {
                        spdlog::error("[StrandLightingPass] Failed to compile {}: {}", dbg, lssLog);
                    }
                    return r;
                };
                if (auto r = compileLss(makeStrandLssShadowTraceShaderRequest(), "StrandLssShadowTrace", lssTraceProgram_); !r) { return r; }
                if (auto r = compileLss(makeStrandLssTemporalShaderRequest(), "StrandLssTemporal", lssTemporalProgram_); !r) { return r; }
                if (auto r = compileLss(makeStrandLssSpatialShaderRequest(), "StrandLssSpatial", lssSpatialProgram_); !r) { return r; }
            }

            if (auto r = ensureLssTextures(width, height, auxLayers); !r) {
                return r;
            }
            if (auto* frameCtx = RenderFrameContext::from(commands)) {
                frameCtx->retain(lssKeyRawTex_);
                frameCtx->retain(lssKeyRawView_);
                frameCtx->retain(lssKeyFilteredTex_);
                frameCtx->retain(lssKeyFilteredView_);
                for (uint32_t s = 0u; s < 2u; ++s) {
                    frameCtx->retain(lssHistKeyTex_[s]);
                    frameCtx->retain(lssHistKeyView_[s]);
                    frameCtx->retain(lssHistMetaTex_[s]);
                    frameCtx->retain(lssHistMetaView_[s]);
                }
                if (auxLayers > 0u) {
                    frameCtx->retain(lssAuxRawTex_);
                    frameCtx->retain(lssAuxRawView_);
                    frameCtx->retain(lssAuxFilteredTex_);
                    frameCtx->retain(lssAuxFilteredView_);
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        frameCtx->retain(lssHistAuxTex_[s]);
                        frameCtx->retain(lssHistAuxView_[s]);
                    }
                }
            }

            const float3 curEye{publishedFrame.camera.eyeNear[0], publishedFrame.camera.eyeNear[1], publishedFrame.camera.eyeNear[2]};
            const float3 prevEye{publishedFrame.previousCamera.eyeNear[0], publishedFrame.previousCamera.eyeNear[1], publishedFrame.previousCamera.eyeNear[2]};
            const float3 curFwd{publishedFrame.camera.forwardFar[0], publishedFrame.camera.forwardFar[1], publishedFrame.camera.forwardFar[2]};
            const float3 prevFwd{publishedFrame.previousCamera.forwardFar[0], publishedFrame.previousCamera.forwardFar[1], publishedFrame.previousCamera.forwardFar[2]};
            const float eyeDelta = length(curEye - prevEye);
            const float fwdDot = std::clamp(dot(curFwd, prevFwd), -1.0f, 1.0f);
            const bool cameraMoved = (eyeDelta > 1e-4f) || (fwdDot < 0.99998f);
            const float charD = std::max(publishedFrame.optBoundsMinCharD[3], 0.1f);
            const float camMotion = std::clamp(eyeDelta / std::max(0.05f * charD, 1e-3f) + (1.0f - fwdDot) * 500.0f, 0.0f, 1.0f);

            const auto* groomSub = context.subsystem<GroomSubsystem>();
            const bool hasDynamicSim = (groomSub != nullptr) &&
                (groomSub->snapshot().hasSimulationData() || groomSub->snapshot().hasScalpDeformData());
            const float phaseDelta = std::abs(publishedFrame.phase - publishedFrame.previousPhase);
            const float windMotion = hasDynamicSim
                ? 0.015f
                : (phaseDelta * std::max(publishedFrame.amplitude, 0.0f));

            const bool lightChanged = !lssHistoryValid_ ||
                dot(wiKey, lssLastKeyDir_) < 0.9998f ||
                (hasRimLight && dot(wiRim, lssLastRimDir_) < 0.9998f) ||
                (hasSeparateSun && dot(wiSun, lssLastSunDir_) < 0.9998f);
            const bool historyReset = !lssHistoryValid_ || lightChanged ||
                (publishedFrame.historyValid == 0u) || (lssLastFilterMode_ != lssFilterMode) ||
                (lssLastSegmentCount_ != publishedFrame.segmentCount);

            const bool sunAuto = context.properties().value("lssSunAngleAuto", true);
            const float manualDeg = strandNumber(context.properties(), "lssSunAngleDeg", 1.5f, 0.0f, 8.0f);
            const float keyAngleDeg = sunAuto ? (hasHdriSun ? hdriSunCoreRmsDeg : 1.5f) : manualDeg;
            const float rimAngleDeg = std::clamp(keyAngleDeg * 1.25f, 0.75f, 8.0f);
            const float extraSunDeg = hasHdriSun ? hdriSunCoreRmsDeg : keyAngleDeg;
            constexpr float kDegToRad = std::numbers::pi_v<float> / 180.0f;
            const uint32_t maxHistLen = uint32_t(std::clamp(context.properties().value("lssMaxHistLen", 32), 1, 63));
            const uint32_t prevSlot = lssHistParity_ & 1u;
            const uint32_t currSlot = (lssHistParity_ ^ 1u) & 1u;

            uint32_t dynFlags = 0u;
            if (historyReset) { dynFlags |= kStrandLssDynFlagHistoryReset; }
            if (cameraMoved) { dynFlags |= kStrandLssDynFlagCameraMoved; }
            if (p.hasOpaqueDepth != 0u) { dynFlags |= kStrandLssDynFlagHasOpaqueDepth; }
            if ((p.neuralFlags & 256u) != 0u && opticalVolumeMaskView_) { dynFlags |= kStrandLssDynFlagHasVolumeMask; }
            if ((p.neuralFlags & 8u) != 0u) { dynFlags |= kStrandLssDynFlagEnableRimNeural; }
            if (device_->capabilities().rayTracingLinearSweptSpheres) { dynFlags |= kStrandLssDynFlagUseLssHardware; }
            if (hasRimLight) { dynFlags |= kStrandLssDynFlagHasSecondary; }
            if (hasSeparateSun) { dynFlags |= kStrandLssDynFlagHasSeparateSun; }
            if (p.opaqueDepthMode == 0u) { dynFlags |= kStrandLssDynFlagOpaqueDepthLinear; }

            const uint32_t gx = (width + 7u) / 8u;
            const uint32_t gy = (height + 7u) / 8u;

            auto fillLssBase = [&](ParameterWriter& w) {
                StrandLssShadowParams lp{};
                lp.segmentsHot = w.bufferSpan<StrandSegmentHot>(segments.buffer(), BufferRange{0, hotRegionBytes});
                lp.frame = w.bufferSpan<StrandFrame>(frame.buffer());
                lp.records = w.bufferSpan<StrandVisibilityRecord>(records.buffer());
                lp.counts = w.storageImageHandle(context.inputTexture("counts").view());
                lp.sceneTlas = w.accelerationStructure(sceneTlas).value;
                if (p.hasOpaqueDepth != 0u && lightingOpaqueDepth.valid()) {
                    lp.opaqueDepth = w.sampledImageHandle(lightingOpaqueDepth.view());
                }
                if ((dynFlags & kStrandLssDynFlagHasVolumeMask) != 0u && opticalVolumeMaskView_) {
                    lp.opticalVolumeMask = w.sampledImageHandle(opticalVolumeMaskView_.get());
                }
                lp.linearSampler = w.samplerHandle({});
                lp.keyDirIntensity[0] = wiKey.x;
                lp.keyDirIntensity[1] = wiKey.y;
                lp.keyDirIntensity[2] = wiKey.z;
                lp.keyDirIntensity[3] = hasKeyLight ? 1.0f : 0.0f;
                lp.rimDirIntensity[0] = wiRim.x;
                lp.rimDirIntensity[1] = wiRim.y;
                lp.rimDirIntensity[2] = wiRim.z;
                lp.rimDirIntensity[3] = hasRimLight ? 1.0f : 0.0f;
                lp.sunDirIntensity[0] = wiSun.x;
                lp.sunDirIntensity[1] = wiSun.y;
                lp.sunDirIntensity[2] = wiSun.z;
                lp.sunDirIntensity[3] = hasSeparateSun ? 1.0f : 0.0f;
                lp.sunAngleParams[0] = keyAngleDeg * kDegToRad;
                lp.sunAngleParams[1] = rimAngleDeg * kDegToRad;
                lp.sunAngleParams[2] = extraSunDeg * kDegToRad;
                lp.sunAngleParams[3] = windMotion;
                lp.filterParams[0] = camMotion;
                lp.filterParams[1] = std::max(p.neuralParams[1], 0.05f);
                lp.filterParams[2] = 8.0f;
                lp.filterParams[3] = p.contactShadowParams[1];
                lp.flags[0] = uint32_t(context.frameIndex());
                lp.flags[1] = lssFilterMode;
                lp.flags[2] = dynFlags;
                lp.flags[3] = (maxHistLen & 0xFFu) | ((auxLayers & 3u) << 8u);
                return lp;
            };

            auto transitionLssTex = [&](Texture* tex, TextureLayout& layout, uint32_t layers, TextureLayout target,
                                        AccessBits dstAccess) -> Result<> {
                if (!tex) { return {}; }
                const AccessBits srcAccess =
                    layout == TextureLayout::Undefined ? AccessBits::None
                    : (layout == TextureLayout::General ? AccessBits::ShaderWrite : AccessBits::ShaderRead);
                TextureBarrierDesc b{
                    .texture = tex,
                    .oldLayout = layout,
                    .newLayout = target,
                    .before = {PipelineStageBits::ComputeShader, srcAccess},
                    .after = {PipelineStageBits::ComputeShader, dstAccess},
                    .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = layers},
                };
                if (auto r = commands.synchronize(BarrierDesc{.textures = {&b, 1}}); !r) { return r; }
                layout = target;
                return {};
            };

            // Pass 1: StrandLssShadowTrace -> lssKeyRaw (+ lssAuxRaw)
            if (auto r = transitionLssTex(lssKeyRawTex_.get(), lssKeyRawLayout_, 3u, TextureLayout::General, AccessBits::ShaderWrite); !r) { return r; }
            if (auxLayers > 0u) {
                if (auto r = transitionLssTex(lssAuxRawTex_.get(), lssAuxRawLayout_, 2u, TextureLayout::General, AccessBits::ShaderWrite); !r) { return r; }
            }
            {
                auto scope = context.profileScope(commands, "StrandLssShadowTrace");
                ParameterWriter tw(*device_, **registry, RenderFrameContext::from(commands));
                StrandLssShadowParams tp = fillLssBase(tw);
                tp.outLssKey = tw.storageImageHandle(lssKeyRawView_.get());
                if (auxLayers > 0u) {
                    tp.outLssAux = tw.storageImageHandle(lssAuxRawView_.get());
                }
                auto tEnc = tw.encode(tp, kStrandLssShadowABI);
                if (!tEnc) { return makeError(tEnc.error()); }
                if (auto r = lssTraceProgram_.dispatch(commands, *tEnc, gx, gy, 1u); !r) { return r; }
            }

            TextureView* finalKeyView = lssKeyRawView_.get();
            TextureView* finalAuxView = (auxLayers > 0u) ? lssAuxRawView_.get() : nullptr;

            if (lssFilterMode == kStrandLssFilterOff) {
                if (auto r = transitionLssTex(lssKeyRawTex_.get(), lssKeyRawLayout_, 3u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                if (auxLayers > 0u) {
                    if (auto r = transitionLssTex(lssAuxRawTex_.get(), lssAuxRawLayout_, 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                }
                lssHistoryValid_ = false;
            } else {
                // Pass 2: StrandLssTemporal -> lssKeyFiltered (+ lssAuxFiltered) & lssHist*Curr
                if (auto r = transitionLssTex(lssKeyRawTex_.get(), lssKeyRawLayout_, 3u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                if (auto r = transitionLssTex(lssKeyFilteredTex_.get(), lssKeyFilteredLayout_, 3u, TextureLayout::General, AccessBits::ShaderWrite); !r) { return r; }
                if (auto r = transitionLssTex(lssHistKeyTex_[currSlot].get(), lssHistKeyLayout_[currSlot], 2u, TextureLayout::General, AccessBits::ShaderWrite); !r) { return r; }
                if (auto r = transitionLssTex(lssHistMetaTex_[currSlot].get(), lssHistMetaLayout_[currSlot], 2u, TextureLayout::General, AccessBits::ShaderWrite); !r) { return r; }
                if (lssHistKeyLayout_[prevSlot] != TextureLayout::ShaderRead) {
                    if (auto r = transitionLssTex(lssHistKeyTex_[prevSlot].get(), lssHistKeyLayout_[prevSlot], 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                }
                if (lssHistMetaLayout_[prevSlot] != TextureLayout::ShaderRead) {
                    if (auto r = transitionLssTex(lssHistMetaTex_[prevSlot].get(), lssHistMetaLayout_[prevSlot], 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                }
                if (auxLayers > 0u) {
                    if (auto r = transitionLssTex(lssAuxRawTex_.get(), lssAuxRawLayout_, 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                    if (auto r = transitionLssTex(lssAuxFilteredTex_.get(), lssAuxFilteredLayout_, 2u, TextureLayout::General, AccessBits::ShaderWrite); !r) { return r; }
                    if (auto r = transitionLssTex(lssHistAuxTex_[currSlot].get(), lssHistAuxLayout_[currSlot], 2u, TextureLayout::General, AccessBits::ShaderWrite); !r) { return r; }
                    if (lssHistAuxLayout_[prevSlot] != TextureLayout::ShaderRead) {
                        if (auto r = transitionLssTex(lssHistAuxTex_[prevSlot].get(), lssHistAuxLayout_[prevSlot], 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                    }
                }
                {
                    auto scope = context.profileScope(commands, "StrandLssTemporal");
                    ParameterWriter mw(*device_, **registry, RenderFrameContext::from(commands));
                    StrandLssShadowParams mp = fillLssBase(mw);
                    mp.lssKeyIn = mw.sampledImageHandle(lssKeyRawView_.get());
                    mp.lssHistKeyPrev = mw.sampledImageHandle(lssHistKeyView_[prevSlot].get());
                    mp.lssHistMetaPrev = mw.sampledImageHandle(lssHistMetaView_[prevSlot].get());
                    mp.outLssKey = mw.storageImageHandle(lssKeyFilteredView_.get());
                    mp.outLssHistKeyCurr = mw.storageImageHandle(lssHistKeyView_[currSlot].get());
                    mp.outLssHistMetaCurr = mw.storageImageHandle(lssHistMetaView_[currSlot].get());
                    if (auxLayers > 0u) {
                        mp.lssAuxIn = mw.sampledImageHandle(lssAuxRawView_.get());
                        mp.lssHistAuxPrev = mw.sampledImageHandle(lssHistAuxView_[prevSlot].get());
                        mp.outLssAux = mw.storageImageHandle(lssAuxFilteredView_.get());
                        mp.outLssHistAuxCurr = mw.storageImageHandle(lssHistAuxView_[currSlot].get());
                    }
                    auto mEnc = mw.encode(mp, kStrandLssShadowABI);
                    if (!mEnc) { return makeError(mEnc.error()); }
                    if (auto r = lssTemporalProgram_.dispatch(commands, *mEnc, gx, gy, 1u); !r) { return r; }
                }

                if (auto r = transitionLssTex(lssKeyFilteredTex_.get(), lssKeyFilteredLayout_, 3u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                if (auto r = transitionLssTex(lssHistKeyTex_[currSlot].get(), lssHistKeyLayout_[currSlot], 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                if (auto r = transitionLssTex(lssHistMetaTex_[currSlot].get(), lssHistMetaLayout_[currSlot], 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                if (auxLayers > 0u) {
                    if (auto r = transitionLssTex(lssAuxFilteredTex_.get(), lssAuxFilteredLayout_, 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                    if (auto r = transitionLssTex(lssHistAuxTex_[currSlot].get(), lssHistAuxLayout_[currSlot], 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                }

                finalKeyView = lssKeyFilteredView_.get();
                finalAuxView = (auxLayers > 0u) ? lssAuxFilteredView_.get() : nullptr;

                // Pass 3 (Spatial / Spatiotemporal): 3x3 edge-stopping bilateral filter reading lssKeyFiltered + lssHist*Curr -> writing lssKeyRaw (zero extra VRAM!)
                if (lssFilterMode == kStrandLssFilterSpatial || lssFilterMode == kStrandLssFilterSpatiotemporal) {
                    if (auto r = transitionLssTex(lssKeyRawTex_.get(), lssKeyRawLayout_, 3u, TextureLayout::General, AccessBits::ShaderWrite); !r) { return r; }
                    if (auxLayers > 0u) {
                        if (auto r = transitionLssTex(lssAuxRawTex_.get(), lssAuxRawLayout_, 2u, TextureLayout::General, AccessBits::ShaderWrite); !r) { return r; }
                    }
                    {
                        auto scope = context.profileScope(commands, "StrandLssSpatial");
                        ParameterWriter sw(*device_, **registry, RenderFrameContext::from(commands));
                        StrandLssShadowParams sp = fillLssBase(sw);
                        sp.lssKeyIn = sw.sampledImageHandle(lssKeyFilteredView_.get());
                        sp.lssHistKeyPrev = sw.sampledImageHandle(lssHistKeyView_[currSlot].get());
                        sp.lssHistMetaPrev = sw.sampledImageHandle(lssHistMetaView_[currSlot].get());
                        sp.outLssKey = sw.storageImageHandle(lssKeyRawView_.get());
                        if (auxLayers > 0u) {
                            sp.lssAuxIn = sw.sampledImageHandle(lssAuxFilteredView_.get());
                            sp.lssHistAuxPrev = sw.sampledImageHandle(lssHistAuxView_[currSlot].get());
                            sp.outLssAux = sw.storageImageHandle(lssAuxRawView_.get());
                        }
                        auto sEnc = sw.encode(sp, kStrandLssShadowABI);
                        if (!sEnc) { return makeError(sEnc.error()); }
                        if (auto r = lssSpatialProgram_.dispatch(commands, *sEnc, gx, gy, 1u); !r) { return r; }
                    }
                    if (auto r = transitionLssTex(lssKeyRawTex_.get(), lssKeyRawLayout_, 3u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                    if (auxLayers > 0u) {
                        if (auto r = transitionLssTex(lssAuxRawTex_.get(), lssAuxRawLayout_, 2u, TextureLayout::ShaderRead, AccessBits::ShaderRead); !r) { return r; }
                    }
                    finalKeyView = lssKeyRawView_.get();
                    finalAuxView = (auxLayers > 0u) ? lssAuxRawView_.get() : nullptr;
                }

                lssHistParity_ = currSlot;
                lssHistoryValid_ = (lssFilterMode == kStrandLssFilterTemporal || lssFilterMode == kStrandLssFilterSpatiotemporal);
            }

            lssLastKeyDir_ = wiKey;
            lssLastRimDir_ = wiRim;
            lssLastSunDir_ = wiSun;
            lssLastFilterMode_ = lssFilterMode;
            lssLastSegmentCount_ = publishedFrame.segmentCount;

            p.lssKeyTex = writer.sampledImageHandle(finalKeyView);
            activeLssKeyView = finalKeyView;
            p.neuralFlags |= 512u;
            if (auxLayers >= 1u && finalAuxView != nullptr) {
                p.lssAuxTex = writer.sampledImageHandle(finalAuxView);
                activeLssAuxView = finalAuxView;
                p.neuralFlags |= 1024u;
                if (auxLayers >= 2u) {
                    p.neuralFlags |= 2048u;
                }
            }
        } else {
            lssHistoryValid_ = false;
        }

        const bool specUseDom = !useLssRayQuery && (p.hasDomInputs != 0u) && hasPublishedFrame && (publishedFrame.hasDom != 0u) &&
            (p.shadowMode == 1u || (p.shadowMode == 0u && publishedFrame.segmentCount > 64u));
        const bool specHasFixedLights = (p.light[3] > 0.0f) || (p.ambientTop[3] > 0.0f) || (p.rimLight[3] > 0.0f);
        const bool specHasSceneLights = (p.useSceneLights != 0u) && (p.envScatterParams[1] > 0.0f) && (p.sceneLightCount > 0u);

        // Resolve DOM depth/opacity buffers into hardware-filterable Texture2DArray (R32F + RGBA16F)
        // for 1-op GatherRed + bilinear SampleLevel sampling in StrandLightingActive & ShadowOnly.
        if (specUseDom && domResolveProgram_.valid() && publishedFrame.domResolution > 0u) {
            const uint32_t domRes = publishedFrame.domResolution;
            const uint32_t domViews = std::clamp(publishedFrame.domViewCount, 1u, kStrandMaxDomViews);
            if (!domDepthTex_ || !domOpacityTex_ || domTexResolution_ != domRes) {
                domDepthTex_.reset();
                domDepthTexView_.reset();
                domOpacityTex_.reset();
                domOpacityTexView_.reset();
                domTexResolution_ = 0u;
                auto depthTexRes = device_->createTexture(TextureDesc{
                    .type = TextureType::Texture2D,
                    .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
                    .format = Format::R32Sfloat,
                    .width = domRes,
                    .height = domRes,
                    .depth = 1u,
                    .mipCount = 1u,
                    .layerCount = kStrandMaxDomViews,
                    .memoryLocation = MemoryLocation::Device,
                    .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
                });
                auto opacTexRes = device_->createTexture(TextureDesc{
                    .type = TextureType::Texture2D,
                    .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
                    .format = Format::RGBA16Sfloat,
                    .width = domRes,
                    .height = domRes,
                    .depth = 1u,
                    .mipCount = 1u,
                    .layerCount = kStrandMaxDomViews,
                    .memoryLocation = MemoryLocation::Device,
                    .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
                });
                if (!depthTexRes || !*depthTexRes || !opacTexRes || !*opacTexRes) {
                    return makeError(!depthTexRes ? depthTexRes.error()
                                                  : (!opacTexRes ? opacTexRes.error() : Error::Failure));
                }
                auto depthViewRes = device_->createTextureView(**depthTexRes, TextureViewDesc{
                    .format = Format::R32Sfloat,
                    .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = kStrandMaxDomViews},
                    .forceArray = true,
                });
                auto opacViewRes = device_->createTextureView(**opacTexRes, TextureViewDesc{
                    .format = Format::RGBA16Sfloat,
                    .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = kStrandMaxDomViews},
                    .forceArray = true,
                });
                if (!depthViewRes || !*depthViewRes || !opacViewRes || !*opacViewRes) {
                    return makeError(!depthViewRes ? depthViewRes.error()
                                                   : (!opacViewRes ? opacViewRes.error() : Error::Failure));
                }
                domDepthTex_ = std::shared_ptr<Texture>(std::move(*depthTexRes));
                domDepthTexView_ = std::shared_ptr<TextureView>(std::move(*depthViewRes));
                domOpacityTex_ = std::shared_ptr<Texture>(std::move(*opacTexRes));
                domOpacityTexView_ = std::shared_ptr<TextureView>(std::move(*opacViewRes));
                domTexResolution_ = domRes;
            }
            if (auto* frameCtx = RenderFrameContext::from(commands)) {
                frameCtx->retain(domDepthTex_);
                frameCtx->retain(domDepthTexView_);
                frameCtx->retain(domOpacityTex_);
                frameCtx->retain(domOpacityTexView_);
            }
            const TextureBarrierDesc toGeneral[2]{
                {.texture = domDepthTex_.get(),
                 .oldLayout = TextureLayout::Undefined,
                 .newLayout = TextureLayout::General,
                 .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
                 .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                 .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = kStrandMaxDomViews}},
                {.texture = domOpacityTex_.get(),
                 .oldLayout = TextureLayout::Undefined,
                 .newLayout = TextureLayout::General,
                 .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
                 .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                 .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = kStrandMaxDomViews}},
            };
            if (auto r = commands.synchronize(BarrierDesc{.textures = {toGeneral, 2}}); !r) {
                return r;
            }
            {
                auto scope = context.profileScope(commands, "StrandDomResolve");
                ParameterWriter resolveWriter(*device_, **registry, RenderFrameContext::from(commands));
                StrandDomResolveParams rp{};
                rp.domDepth = resolveWriter.bufferSpan<uint32_t>(domDepth.buffer());
                rp.domOpacity = resolveWriter.bufferSpan<uint32_t[4]>(domOpacity.buffer());
                rp.frame = resolveWriter.bufferSpan<StrandFrame>(frame.buffer());
                rp.outDomDepthTex = resolveWriter.storageImageHandle(domDepthTexView_.get());
                rp.outDomOpacityTex = resolveWriter.storageImageHandle(domOpacityTexView_.get());
                rp.domViewCount = domViews;
                auto rpEncoded = resolveWriter.encode(rp, kStrandDomResolveABI);
                if (!rpEncoded) {
                    return makeError(rpEncoded.error());
                }
                const uint32_t domGroups = (domRes + 7u) / 8u;
                if (auto r = domResolveProgram_.dispatch(commands, *rpEncoded, domGroups, domGroups, domViews); !r) {
                    return r;
                }
            }
            const TextureBarrierDesc toShaderRead[2]{
                {.texture = domDepthTex_.get(),
                 .oldLayout = TextureLayout::General,
                 .newLayout = TextureLayout::ShaderRead,
                 .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                 .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
                 .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = kStrandMaxDomViews}},
                {.texture = domOpacityTex_.get(),
                 .oldLayout = TextureLayout::General,
                 .newLayout = TextureLayout::ShaderRead,
                 .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                 .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
                 .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = kStrandMaxDomViews}},
            };
            if (auto r = commands.synchronize(BarrierDesc{.textures = {toShaderRead, 2}}); !r) {
                return r;
            }
            p.domDepthTex = writer.sampledImageHandle(domDepthTexView_.get());
            p.domOpacityTex = writer.sampledImageHandle(domOpacityTexView_.get());
            p.domLinearSampler = writer.samplerHandle({
                .minFilter = SamplerFilter::Linear,
                .magFilter = SamplerFilter::Linear,
                .mipFilter = SamplerFilter::Nearest,
                .addressU = SamplerAddressMode::ClampToEdge,
                .addressV = SamplerAddressMode::ClampToEdge,
                .addressW = SamplerAddressMode::ClampToEdge,
            });
            p.hasDomTex = 1u;
        }

        // §11 Full-GPU Zero-Readback Online Fine-Tuning (CoopVec Training + Stratified LSS PT Sampler).
        // Strictly lazy-allocated: 0 MB VRAM / 0.000 ms GPU time when neuralOnlineTrain == false.
        const bool wantOnlineTrain = context.properties().value("neuralOnlineTrain", false);
        if (!wantOnlineTrain) {
            if (onlineTrainer_) {
                onlineTrainer_.reset();
                onlineResetSerial_ = 0;
            }
        } else if (neuralEnabled && activeNeuralResources && sceneTlas != nullptr &&
                   hasPublishedFrame && publishedFrame.segmentCount > 0u &&
                   device_->capabilities().cooperativeVectorTraining && device_->capabilities().rayQuery) {
            if (!onlineTrainer_) {
                onlineTrainer_ = std::make_unique<StrandNeuralOnlineTrainer>();
            }
            const int curResetSerial = context.properties().value("neuralOnlineResetSerial", 0);
            const bool resetRequested = (curResetSerial != onlineResetSerial_);
            onlineResetSerial_ = curResetSerial;

            StrandNeuralOnlineTrainConfig trainCfg{};
            trainCfg.enabled = true;
            trainCfg.paused = context.properties().value("neuralOnlinePaused", false);
            trainCfg.useAdaptedWeights = context.properties().value("neuralOnlineUseAdapted", true);
            trainCfg.resetRequested = resetRequested;
            trainCfg.samplesPerStep = uint32_t(std::clamp(context.properties().value("neuralOnlineSamples", 4096), 1024, 8192));
            trainCfg.maxBounces = uint32_t(std::clamp(context.properties().value("neuralOnlineMaxBounces", 20), 8, 32));
            trainCfg.targetSteps = uint32_t(std::max(context.properties().value("neuralOnlineSteps", 0), 0));
            trainCfg.learningRate = strandNumber(context.properties(), "neuralOnlineLearningRate", 3e-4f, 1e-5f, 1e-2f);
            trainCfg.anchorLambda = strandNumber(context.properties(), "neuralOnlineAnchorLambda", 1e-3f, 0.0f, 0.1f);
            trainCfg.exportPath = context.properties().value("neuralOnlineExportPath", std::string{});

            auto normalizeV3 = [](float x, float y, float z, float3 fb) {
                const float l2 = x * x + y * y + z * z;
                if (l2 <= 1e-12f) { return fb; }
                const float inv = 1.0f / std::sqrt(l2);
                return float3{x * inv, y * inv, z * inv};
            };
            float3 trWiKey = normalizeV3(p.light[0], p.light[1], p.light[2], {0.0f, 0.0f, 1.0f});
            float3 trKeyRad{p.light[3], p.light[3], p.light[3]};
            float3 trWiRim = normalizeV3(p.rimLight[0], p.rimLight[1], p.rimLight[2], {-0.55f, 0.45f, -0.70f});
            float3 trRimRad{p.rimLight[3], p.rimLight[3], p.rimLight[3]};
            bool trHasKey = (p.light[3] > 1e-4f);
            bool trHasRim = (p.rimLight[3] > 1e-4f);
            if (p.useSceneLights != 0u && !uploadedSceneLights_.empty() && p.envScatterParams[1] > 0.0f) {
                const float3 groomCenter{
                    publishedFrame.domViews[0].originSlab[0],
                    publishedFrame.domViews[0].originSlab[1],
                    publishedFrame.domViews[0].originSlab[2],
                };
                uint32_t primaryIdx = UINT32_MAX;
                uint32_t secondaryIdx = UINT32_MAX;
                for (uint32_t li = 0u; li < uint32_t(uploadedSceneLights_.size()); ++li) {
                    const uint32_t slot = uint32_t(std::lround(uploadedSceneLights_[li].spotOrHalfWidth[3]));
                    if (slot == 1u && primaryIdx == UINT32_MAX) { primaryIdx = li; }
                    else if (slot == 2u && secondaryIdx == UINT32_MAX) { secondaryIdx = li; }
                }
                if (primaryIdx == UINT32_MAX) { primaryIdx = 0u; }
                if (secondaryIdx == UINT32_MAX && uploadedSceneLights_.size() > 1u) {
                    for (uint32_t li = 0u; li < uint32_t(uploadedSceneLights_.size()); ++li) {
                        if (li != primaryIdx) { secondaryIdx = li; break; }
                    }
                }
                const float slScale = p.envScatterParams[1];
                auto resolveSl = [&](const StrandSceneLight& sl, float3& outDir, float3& outRad) {
                    if (sl.directionType[3] < 0.5f) {
                        outDir = normalizeV3(-sl.directionType[0], -sl.directionType[1], -sl.directionType[2], {0.0f, 1.0f, 0.0f});
                        outRad = {sl.colorShadow[0] * slScale, sl.colorShadow[1] * slScale, sl.colorShadow[2] * slScale};
                    } else {
                        const float3 d{sl.positionRange[0] - groomCenter.x, sl.positionRange[1] - groomCenter.y, sl.positionRange[2] - groomCenter.z};
                        const float d2 = std::max(dot(d, d), 1e-4f);
                        outDir = normalizeV3(d.x, d.y, d.z, {0.0f, 1.0f, 0.0f});
                        const float att = 1.0f / d2;
                        outRad = {sl.colorShadow[0] * slScale * att, sl.colorShadow[1] * slScale * att, sl.colorShadow[2] * slScale * att};
                    }
                };
                if (primaryIdx < uploadedSceneLights_.size()) {
                    resolveSl(uploadedSceneLights_[primaryIdx], trWiKey, trKeyRad);
                    trHasKey = (trKeyRad.x + trKeyRad.y + trKeyRad.z) > 1e-4f;
                }
                if (secondaryIdx < uploadedSceneLights_.size()) {
                    resolveSl(uploadedSceneLights_[secondaryIdx], trWiRim, trRimRad);
                    trHasRim = (trRimRad.x + trRimRad.y + trRimRad.z) > 1e-4f;
                } else {
                    trHasRim = false;
                    trRimRad = {0.0f, 0.0f, 0.0f};
                }
            }

            uint32_t ptFlags = kStrandPtTrainFlagEmitSecondary;
            if (device_->capabilities().rayTracingLinearSweptSpheres) { ptFlags |= kStrandPtTrainFlagUseHwLss; }
            if (p.hasEnvRadiance != 0u) { ptFlags |= kStrandPtTrainFlagHasEnvRadiance; }
            if ((p.neuralFlags & 512u) != 0u) { ptFlags |= kStrandPtTrainFlagUseLssShadow; }
            if (p.hasDomInputs != 0u) { ptFlags |= kStrandPtTrainFlagHasDom; }
            if (p.hasOpaqueDom != 0u) { ptFlags |= kStrandPtTrainFlagHasOpaqueDom; }
            if (p.hasOpticalContext != 0u) { ptFlags |= kStrandPtTrainFlagHasOptContext; }
            if ((p.neuralFlags & 256u) != 0u) { ptFlags |= kStrandPtTrainFlagHasVolumeMask; }
            if (p.hasEnvIBL != 0u) { ptFlags |= kStrandPtTrainFlagHasEnvIBL; }
            if (p.hasEnvPrefilteredTex != 0u) { ptFlags |= kStrandPtTrainFlagHasEnvPrefilteredTex; }
            if ((p.neuralFlags & 8u) != 0u) { ptFlags |= kStrandPtTrainFlagEnableRimNeural; }
            if ((p.neuralFlags & 1024u) != 0u) { ptFlags |= kStrandPtTrainFlagHasLssAuxRim; }
            if ((p.neuralFlags & 2048u) != 0u) { ptFlags |= kStrandPtTrainFlagHasLssAuxSun; }

            StrandNeuralPtSampleParams ptUniforms{};
            ptUniforms.keyDirFlag[0] = trWiKey.x; ptUniforms.keyDirFlag[1] = trWiKey.y; ptUniforms.keyDirFlag[2] = trWiKey.z;
            ptUniforms.keyDirFlag[3] = trHasKey ? 1.0f : 0.0f;
            ptUniforms.keyRad[0] = trKeyRad.x; ptUniforms.keyRad[1] = trKeyRad.y; ptUniforms.keyRad[2] = trKeyRad.z;
            ptUniforms.rimDirFlag[0] = trWiRim.x; ptUniforms.rimDirFlag[1] = trWiRim.y; ptUniforms.rimDirFlag[2] = trWiRim.z;
            ptUniforms.rimDirFlag[3] = trHasRim ? 1.0f : 0.0f;
            ptUniforms.rimRad[0] = trRimRad.x; ptUniforms.rimRad[1] = trRimRad.y; ptUniforms.rimRad[2] = trRimRad.z;
            for (int k = 0; k < 4; ++k) {
                ptUniforms.sunDirPeak[k] = p.hdriSunDirPeak[k];
                ptUniforms.sunRadCap[k] = p.hdriSunIrradianceCap[k];
            }
            ptUniforms.envParams[0] = p.envParams[0];
            ptUniforms.envParams[1] = p.envParams[1];
            ptUniforms.envParams[2] = p.envParams[2];
            ptUniforms.envParams[3] = p.envScatterParams[0];
            ptUniforms.shadingParams[0] = p.groomShading[3];
            ptUniforms.shadingParams[1] = p.neuralParams[1];
            ptUniforms.shadingParams[2] = p.neuralParams[2];
            ptUniforms.shadingParams[3] = p.contactShadowParams[0];
            ptUniforms.miscParams[0] = p.contactShadowParams[3];
            ptUniforms.miscParams[1] = p.groomShading[2];
            ptUniforms.miscParams[2] = (p.ambientTop[0] + p.ambientTop[1] + p.ambientTop[2]) * (p.ambientTop[3] / 3.0f);
            ptUniforms.miscParams[3] = (p.ambientBottom[0] + p.ambientBottom[1] + p.ambientBottom[2]) * (1.0f / 3.0f);
            ptUniforms.ptCounts[3] = ptFlags;
            ptUniforms.ptMeta[2] = (p.neuralFlags >> 4u) & 0xFu;
            ptUniforms.ptMeta[3] = activeMaterialCount;

            auto hashMix = [](uint64_t h, uint64_t v) {
                h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
                return h;
            };
            const auto* groomSubTr = context.subsystem<GroomSubsystem>();
            uint64_t resetSig = hashMix(publishedFrame.segmentCount, activeNeuralResources->spec.hiddenDim);
            resetSig = hashMix(resetSig, activeNeuralResources->spec.hiddenLayerCount);
            resetSig = hashMix(resetSig, activeNeuralResources->spec.featureSchemaVersion);
            if (groomSubTr != nullptr) {
                resetSig = hashMix(resetSig, groomSubTr->snapshot().materialRevision);
            }
            auto quantF = [](float v) { return static_cast<uint64_t>(std::llround(v * 1000.0f)); };
            uint64_t lightSig = hashMix(quantF(trWiKey.x), quantF(trWiKey.y));
            lightSig = hashMix(lightSig, quantF(trWiKey.z));
            lightSig = hashMix(lightSig, quantF(trKeyRad.x + trKeyRad.y + trKeyRad.z));
            lightSig = hashMix(lightSig, quantF(p.envParams[0]));
            lightSig = hashMix(lightSig, quantF(p.envParams[1]));

            StrandNeuralOnlineTrainFrameInputs trainInputs{};
            trainInputs.device = device_;
            trainInputs.registry = registry->get();
            trainInputs.commands = &commands;
            trainInputs.baseResources = activeNeuralResources.get();
            trainInputs.resetSignature = resetSig;
            trainInputs.lightingSignature = lightSig;
            trainInputs.cameraForward = {
                publishedFrame.camera.forwardFar[0],
                publishedFrame.camera.forwardFar[1],
                publishedFrame.camera.forwardFar[2],
            };
            trainInputs.keyLightDir = {trWiKey.x, trWiKey.y, trWiKey.z};
            trainInputs.frameIndex = uint32_t(context.frameIndex());
            trainInputs.segmentsBuf = segments.buffer();
            trainInputs.hotRegionBytes = hotRegionBytes;
            trainInputs.materialsBuf = materials.buffer();
            trainInputs.frameBuf = frame.buffer();
            trainInputs.recordsBuf = records.buffer();
            trainInputs.domDepthBuf = domDepth.valid() ? domDepth.buffer() : nullptr;
            trainInputs.domOpacityBuf = domOpacity.valid() ? domOpacity.buffer() : nullptr;
            trainInputs.envIrradianceShBuf = activeEnvShBuf;
            trainInputs.envPrefilteredBuf = activeEnvPrefilteredBuf;
            trainInputs.sceneTlas = sceneTlas;
            trainInputs.countsView = context.inputTexture("counts").view();
            trainInputs.lssKeyView = activeLssKeyView;
            trainInputs.lssAuxView = activeLssAuxView;
            trainInputs.opaqueDomDepthView = opaqueDomDepth.valid() ? opaqueDomDepth.view() : nullptr;
            trainInputs.opticalContextView = activeOptContextView;
            trainInputs.opticalVolumeMaskView = activeOptVolumeMaskView;
            trainInputs.envRadianceView = activeEnvRadianceView;
            trainInputs.envPrefilteredView = activeEnvPrefilteredView;
            trainInputs.envPrefilteredSampler = activeEnvPrefilteredSampler;
            trainInputs.hasEnvPrefilteredSampler = hasActiveEnvPrefilteredSampler;
            trainInputs.ptUniforms = ptUniforms;

            std::string trainLog;
            {
                auto scope = context.profileScope(commands, "StrandNeuralOnlineTrain");
                if (auto r = onlineTrainer_->execute(trainCfg, trainInputs, trainLog); !r) {
                    spdlog::error("[StrandLightingPass] Online fine-tuning failed: {}", trainLog);
                    return r;
                }
            }
            if (trainCfg.useAdaptedWeights && neuralUseCoopVec && onlineTrainer_->hasAdaptedWeights()) {
                p.neuralWeightBuffer = writer.buffer(onlineTrainer_->adaptedInferWeightBuffer());
                const auto& w0 = onlineTrainer_->inferWeightOffsets0();
                const auto& w1 = onlineTrainer_->inferWeightOffsets1();
                const auto& b0 = onlineTrainer_->inferBiasOffsets0();
                const auto& b1 = onlineTrainer_->inferBiasOffsets1();
                for (uint32_t i = 0u; i < 4u; ++i) {
                    p.neuralWeightOffsets0[i] = w0[i];
                    p.neuralWeightOffsets1[i] = w1[i];
                    p.neuralBiasOffsets0[i] = b0[i];
                    p.neuralBiasOffsets1[i] = b1[i];
                }
            }
        }

        auto encoded = writer.encode(p, kStrandABI);
        if (!encoded) {
            return makeError(encoded.error());
        }
        const auto activeArgsSlice = lightingIndirectArgs.buffer()->slice({0, 3u * sizeof(uint32_t)});
        const auto shadowOnlyArgsSlice = lightingIndirectArgs.buffer()->slice({3u * sizeof(uint32_t), 3u * sizeof(uint32_t)});
        const auto bgArgsSlice = lightingIndirectArgs.buffer()->slice({6u * sizeof(uint32_t), 3u * sizeof(uint32_t)});
        const auto shallowArgsSlice = lightingIndirectArgs.buffer()->slice({9u * sizeof(uint32_t), 3u * sizeof(uint32_t)});
        if (!activeArgsSlice || !shadowOnlyArgsSlice || !bgArgsSlice || !shallowArgsSlice) {
            return makeError(Error::InvalidArgument);
        }

        const uint32_t baseSpecMask =
            (specHasLumenRc ? 1u : 0u) |
            (specHasLumenGi ? 2u : 0u) |
            (specHasNearField ? 4u : 0u) |
            (specUseDom ? 8u : 0u) |
            (specHasFixedLights ? 16u : 0u) |
            (specHasSceneLights ? 32u : 0u);

        const uint32_t neuralKeyBits = neuralEnabled
            ? (1u | (neuralUseCoopVec ? 2u : 0u) | ((neuralHiddenDim & 0xFFu) << 2u) | ((neuralHiddenLayers & 0xFu) << 10u))
            : 0u;

        const auto getLightingVariant = [&](bool shallowTile, ComputeKernel*& outKernel) -> Result<> {
            const uint32_t specMask = baseSpecMask | (shallowTile ? 64u : 0u);
            const uint32_t variantKey = specMask | (neuralKeyBits << 8u);
            auto& variant = lightingVariants_[variantKey];
            if (!variant.valid()) {
                const std::array<ShaderSpecializationConstant, 7> specs{
                    ShaderSpecializationConstant{0u, ShaderSpecializationType::Bool32, specHasLumenRc ? 1u : 0u},
                    ShaderSpecializationConstant{1u, ShaderSpecializationType::Bool32, specHasLumenGi ? 1u : 0u},
                    ShaderSpecializationConstant{2u, ShaderSpecializationType::Bool32, specHasNearField ? 1u : 0u},
                    ShaderSpecializationConstant{3u, ShaderSpecializationType::Bool32, specUseDom ? 1u : 0u},
                    ShaderSpecializationConstant{4u, ShaderSpecializationType::Bool32, specHasFixedLights ? 1u : 0u},
                    ShaderSpecializationConstant{5u, ShaderSpecializationType::Bool32, specHasSceneLights ? 1u : 0u},
                    ShaderSpecializationConstant{6u, ShaderSpecializationType::Bool32, shallowTile ? 1u : 0u},
                };
                const ShaderRequest req = makeStrandLightingShaderRequest({
                    .neural = neuralEnabled,
                    .coopVec = neuralUseCoopVec,
                    .hiddenDim = neuralHiddenDim,
                    .hiddenLayers = neuralHiddenLayers,
                });
                ShaderRequestView reqView(req);
                std::string variantLog;
                if (auto r = ShaderRegistry::instance().getComputeKernel(
                        *device_,
                        reqView.desc(),
                        {.parameters = parameterAbi<StrandParameters>(kStrandABI),
                         .debugName = neuralEnabled
                             ? (shallowTile ? "StrandLightingNeuralShallow" : "StrandLightingNeuralDense")
                             : (shallowTile ? "StrandLightingShallow" : "StrandLightingDense"),
                         .specializationConstants = specs},
                        variant, variantLog);
                    !r) {
                    spdlog::error("[StrandLightingPass] Failed to compile lighting variant: {}", variantLog);
                    return r;
                }
            }
            outKernel = &variant;
            return {};
        };

        ComputeKernel* activeLightingKernel = nullptr;
        ComputeKernel* shallowLightingKernel = nullptr;
        if (auto r = getLightingVariant(false, activeLightingKernel); !r) { return r; }
        if (auto r = getLightingVariant(true, shallowLightingKernel); !r) { return r; }

        const uint32_t tile8X = (context.width() + 7u) / 8u;
        const uint32_t tile8Y = (context.height() + 7u) / 8u;
        {
            auto scope = context.profileScope(commands, "StrandLightingClassify");
            if (auto r = lightingClearArgsProgram_.dispatch(commands, *encoded, 1u, 1u); !r) { return r; }
            if (auto r = computeBarrier(commands); !r) { return r; }
            if (auto r = lightingClassifyProgram_.dispatch(commands, *encoded, tile8X, tile8Y); !r) { return r; }
            if (auto r = computeToIndirectBarrier(commands); !r) { return r; }
        }
        {
            auto scope = context.profileScope(commands, "StrandLightingActive");
            if (auto r = activeLightingKernel->dispatchIndirect(commands, *encoded, *activeArgsSlice); !r) { return r; }
        }
        {
            auto scope = context.profileScope(commands, "StrandLightingShallow");
            if (auto r = shallowLightingKernel->dispatchIndirect(commands, *encoded, *shallowArgsSlice); !r) { return r; }
        }
        {
            auto scope = context.profileScope(commands, "StrandLightingShadowOnly");
            if (auto r = lightingShadowOnlyProgram_.dispatchIndirect(commands, *encoded, *shadowOnlyArgsSlice); !r) { return r; }
        }
        {
            auto scope = context.profileScope(commands, "StrandLightingBackground");
            if (auto r = lightingBgProgram_.dispatchIndirect(commands, *encoded, *bgArgsSlice); !r) { return r; }
        }
        if (publishScreenTraceHistory) {
            auto& graphHistory = context.graphHistoryResources();
            for (const auto& name : screenHistoryNames) {
                if (auto r = graphHistory.transitionTexture(
                        commands, name, HistorySlot::Current, ResourceState::ShaderRead, true);
                    !r) {
                    return r;
                }
                if (auto r = graphHistory.publishTextureState(
                        commands, name, HistorySlot::Current, ResourceState::ShaderRead, true);
                    !r) {
                    return r;
                }
            }
        }
        return {};
    }

private:
    bool preExposedHdrEnabled() const
    {
        const auto it = properties().find("preExposedHdr");
        return it != properties().end() && *it == true;
    }
    void resetLssResources()
    {
        lssTraceProgram_ = {};
        lssTemporalProgram_ = {};
        lssSpatialProgram_ = {};
        lssKeyRawTex_.reset();
        lssKeyRawView_.reset();
        lssKeyFilteredTex_.reset();
        lssKeyFilteredView_.reset();
        lssAuxRawTex_.reset();
        lssAuxRawView_.reset();
        lssAuxFilteredTex_.reset();
        lssAuxFilteredView_.reset();
        for (uint32_t s = 0u; s < 2u; ++s) {
            lssHistKeyTex_[s].reset();
            lssHistKeyView_[s].reset();
            lssHistAuxTex_[s].reset();
            lssHistAuxView_[s].reset();
            lssHistMetaTex_[s].reset();
            lssHistMetaView_[s].reset();
            lssHistKeyLayout_[s] = TextureLayout::Undefined;
            lssHistAuxLayout_[s] = TextureLayout::Undefined;
            lssHistMetaLayout_[s] = TextureLayout::Undefined;
        }
        lssKeyRawLayout_ = TextureLayout::Undefined;
        lssKeyFilteredLayout_ = TextureLayout::Undefined;
        lssAuxRawLayout_ = TextureLayout::Undefined;
        lssAuxFilteredLayout_ = TextureLayout::Undefined;
        lssWidth_ = 0u;
        lssHeight_ = 0u;
        lssAuxAllocated_ = false;
        lssHistoryValid_ = false;
        lssHistParity_ = 0u;
    }
    Result<> ensureLssTextures(uint32_t width, uint32_t height, uint32_t auxLayers)
    {
        const bool needAux = (auxLayers > 0u);
        if (lssKeyRawTex_ && lssWidth_ == width && lssHeight_ == height && (!needAux || lssAuxAllocated_)) {
            return {};
        }
        auto createArr = [&](Format fmt, uint32_t layers, std::shared_ptr<Texture>& outTex,
                             std::shared_ptr<TextureView>& outView, TextureLayout& outLayout) -> Result<> {
            auto texRes = device_->createTexture(TextureDesc{
                .type = TextureType::Texture2D,
                .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled,
                .format = fmt,
                .width = width,
                .height = height,
                .depth = 1u,
                .mipCount = 1u,
                .layerCount = layers,
                .memoryLocation = MemoryLocation::Device,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            });
            if (!texRes || !*texRes) {
                return makeError(texRes ? Error::Failure : texRes.error());
            }
            auto viewRes = device_->createTextureView(**texRes, TextureViewDesc{
                .format = fmt,
                .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = layers},
                .forceArray = true,
            });
            if (!viewRes || !*viewRes) {
                return makeError(viewRes ? Error::Failure : viewRes.error());
            }
            outTex = std::shared_ptr<Texture>(std::move(*texRes));
            outView = std::shared_ptr<TextureView>(std::move(*viewRes));
            outLayout = TextureLayout::Undefined;
            return {};
        };

        const bool sizeChanged = (!lssKeyRawTex_ || lssWidth_ != width || lssHeight_ != height);
        if (sizeChanged) {
            if (auto r = createArr(Format::RGBA8Unorm, 3u, lssKeyRawTex_, lssKeyRawView_, lssKeyRawLayout_); !r) { return r; }
            if (auto r = createArr(Format::RGBA8Unorm, 3u, lssKeyFilteredTex_, lssKeyFilteredView_, lssKeyFilteredLayout_); !r) { return r; }
            for (uint32_t s = 0u; s < 2u; ++s) {
                if (auto r = createArr(Format::RGBA8Unorm, 2u, lssHistKeyTex_[s], lssHistKeyView_[s], lssHistKeyLayout_[s]); !r) { return r; }
                if (auto r = createArr(Format::RG32Uint, 2u, lssHistMetaTex_[s], lssHistMetaView_[s], lssHistMetaLayout_[s]); !r) { return r; }
            }
            lssAuxAllocated_ = false;
            lssHistoryValid_ = false;
            lssWidth_ = width;
            lssHeight_ = height;
        }
        if (needAux && !lssAuxAllocated_) {
            if (auto r = createArr(Format::RGBA8Unorm, 2u, lssAuxRawTex_, lssAuxRawView_, lssAuxRawLayout_); !r) { return r; }
            if (auto r = createArr(Format::RGBA8Unorm, 2u, lssAuxFilteredTex_, lssAuxFilteredView_, lssAuxFilteredLayout_); !r) { return r; }
            for (uint32_t s = 0u; s < 2u; ++s) {
                if (auto r = createArr(Format::RGBA8Unorm, 2u, lssHistAuxTex_[s], lssHistAuxView_[s], lssHistAuxLayout_[s]); !r) { return r; }
            }
            lssAuxAllocated_ = true;
            lssHistoryValid_ = false;
        }
        return {};
    }
    struct History
    {
        StrandCamera camera{};
        float phase = 0, amplitude = 0;
        std::array<float, 2> jitter{0.0f, 0.0f};
        uint32_t width = 0, height = 0;
        bool valid = false;
    };
    bool lighting_;
    std::shared_ptr<History> history_ = std::make_shared<History>();
    Device* device_ = nullptr;
    bool computeBackendCompiled_ = false;
    bool meshBackendCompiled_ = false;
    ComputeKernel clearProgram_;
    std::unique_ptr<ShaderModule> opaqueDepthVS_;
    std::unique_ptr<ShaderModule> opaqueDepthFS_;
    std::unique_ptr<GraphicsPipeline> opaqueDepthPipeline_;
    ComputeKernel meshClearProgram_;
    ComputeKernel meshDomDepthProgram_;
    ComputeKernel meshDomOpacityProgram_;
    ComputeKernel meshResolvePpllProgram_;
    std::unique_ptr<ShaderModule> meshTaskShader_;
    std::unique_ptr<ShaderModule> meshShader_;
    std::unique_ptr<ShaderModule> meshFragmentShader_;
    std::unique_ptr<ShaderModule> meshDepthSeedVS_;
    std::unique_ptr<ShaderModule> meshDepthSeedFS_;
    std::unique_ptr<GraphicsPipeline> meshDepthSeedPipeline_;
    std::unique_ptr<GraphicsPipeline> meshRasterPipeline_;
    ComputeKernel buildHiZ0Program_;
    ComputeKernel buildHiZ1Program_;
    ComputeKernel binCountProgram_;
    ComputeKernel domDepthExtraProgram_;
    ComputeKernel binPrefixLocalProgram_;
    ComputeKernel binPrefixBlocksProgram_;
    ComputeKernel binPrefixAddProgram_;
    ComputeKernel binScatterProgram_;
    ComputeKernel domOpacityExtraProgram_;
    ComputeKernel tileSortProgram_;
    ComputeKernel visibilityEmptyProgram_;
    ComputeKernel domResolveProgram_;
    ComputeKernel lightingClearArgsProgram_;
    ComputeKernel lightingClassifyProgram_;
    ComputeKernel lightingShadowOnlyProgram_;
    ComputeKernel lightingBgProgram_;
    ComputeKernel optContextClearProgram_;
    ComputeKernel optContextSplatProgram_;
    ComputeKernel optContextIntegrateProgram_;
    ComputeKernel lssTraceProgram_;
    ComputeKernel lssTemporalProgram_;
    ComputeKernel lssSpatialProgram_;
    ComputeKernel program_;
    std::unordered_map<uint32_t, ComputeKernel> lightingVariants_;
    std::shared_ptr<Texture> lssKeyRawTex_;
    std::shared_ptr<TextureView> lssKeyRawView_;
    TextureLayout lssKeyRawLayout_ = TextureLayout::Undefined;
    std::shared_ptr<Texture> lssKeyFilteredTex_;
    std::shared_ptr<TextureView> lssKeyFilteredView_;
    TextureLayout lssKeyFilteredLayout_ = TextureLayout::Undefined;
    std::shared_ptr<Texture> lssAuxRawTex_;
    std::shared_ptr<TextureView> lssAuxRawView_;
    TextureLayout lssAuxRawLayout_ = TextureLayout::Undefined;
    std::shared_ptr<Texture> lssAuxFilteredTex_;
    std::shared_ptr<TextureView> lssAuxFilteredView_;
    TextureLayout lssAuxFilteredLayout_ = TextureLayout::Undefined;
    std::shared_ptr<Texture> lssHistKeyTex_[2];
    std::shared_ptr<TextureView> lssHistKeyView_[2];
    TextureLayout lssHistKeyLayout_[2]{TextureLayout::Undefined, TextureLayout::Undefined};
    std::shared_ptr<Texture> lssHistAuxTex_[2];
    std::shared_ptr<TextureView> lssHistAuxView_[2];
    TextureLayout lssHistAuxLayout_[2]{TextureLayout::Undefined, TextureLayout::Undefined};
    std::shared_ptr<Texture> lssHistMetaTex_[2];
    std::shared_ptr<TextureView> lssHistMetaView_[2];
    TextureLayout lssHistMetaLayout_[2]{TextureLayout::Undefined, TextureLayout::Undefined};
    uint32_t lssWidth_ = 0u;
    uint32_t lssHeight_ = 0u;
    bool lssAuxAllocated_ = false;
    bool lssHistoryValid_ = false;
    uint32_t lssHistParity_ = 0u;
    float3 lssLastKeyDir_{0.0f, 1.0f, 0.0f};
    float3 lssLastRimDir_{0.0f, 1.0f, 0.0f};
    float3 lssLastSunDir_{0.0f, 1.0f, 0.0f};
    uint32_t lssLastFilterMode_ = kStrandLssFilterSpatiotemporal;
    uint32_t lssLastSegmentCount_ = 0u;
    std::unique_ptr<StrandNeuralOnlineTrainer> onlineTrainer_;
    int onlineResetSerial_ = 0;
    std::shared_ptr<Texture> domDepthTex_;
    std::shared_ptr<TextureView> domDepthTexView_;
    std::shared_ptr<Texture> domOpacityTex_;
    std::shared_ptr<TextureView> domOpacityTexView_;
    uint32_t domTexResolution_ = 0u;
    std::shared_ptr<Buffer> opticalDensityBuffer_;
    std::shared_ptr<Texture> opticalContextTexture_;
    std::shared_ptr<TextureView> opticalContextView_;
    std::shared_ptr<Texture> opticalVolumeMaskTexture_;
    std::shared_ptr<TextureView> opticalVolumeMaskView_;
    TextureLayout opticalContextLayout_ = TextureLayout::Undefined;
    bool opticalContextBaked_ = false;
    Buffer* lastOptSegmentsBuffer_ = nullptr;
    uint32_t lastOptSegmentCount_ = 0;
    uint64_t lastOptGroomRevision_ = 0;
    float lastOptPhase_ = 0.0f;
    float lastOptAmplitude_ = 0.0f;
    float lastOptDensity_ = 1.0f;
    float lastOptBoundsMin_[4]{};
    float lastOptInvExtent_[4]{};
    std::shared_ptr<Buffer> skyProbeDepthBuffer_;
    uint64_t skyProbeSceneId_ = 0;
    bool skyProbeBaked_ = false;
    bool skyProbeActive_ = false;
    StrandDomView cachedSkyViews_[kStrandSkyProbeViewCount]{};
    std::vector<StrandSegmentHot> segmentsHot_;
    std::vector<StrandSegmentCold> segmentsCold_;
    float3 boundsMin_{0.0f, 0.0f, 0.0f};
    float3 boundsMax_{0.0f, 0.0f, 0.0f};
    float maxRadius_ = 0.001f;
    Buffer* uploadedSegmentsBuffer_ = nullptr;
    Buffer* uploadedMaterialsBuffer_ = nullptr;
    uint64_t uploadedGroomGeometryRevision_ = 0;
    uint64_t uploadedGroomMaterialRevision_ = 0;
    std::shared_ptr<Buffer> sceneLightsBuffer_;
    std::vector<StrandSceneLight> uploadedSceneLights_;
    std::shared_ptr<Buffer> opaqueMeshVertices_;
    std::shared_ptr<Buffer> opaqueMeshIndices_;
    std::vector<OpaqueShadowPrimitiveRange> opaqueMeshRanges_;
    uint64_t opaqueMeshSceneId_ = 0;
    std::shared_ptr<const MaterialGeneration> generation_;
};
class StrandTemporalResolvePass final : public ComputePass
{
public:
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        const Format hdrFormat = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
        auto& baseColor = r.addTextureInput(
                               "baseColor", "Scene-linear HDR core hair + opaque background (or DLSS-SR output)")
                              .sampledRead();
        baseColor.format = hdrFormat;
        auto& fringeColor = r.addTextureInput("fringeColor", "Optional premultiplied low-opacity flyaway fringe")
                                .sampledRead()
                                .setOptional();
        fringeColor.matchOutputExtent = false;
        r.addTextureInput("depth", "Optional standard [0,1] hardware depth for velocity dilation")
            .sampledRead()
            .setOptional();
        r.addTextureInput("motionVectors", "Optional unjittered current-to-previous UV motion")
            .sampledRead()
            .setOptional();
        r.addTextureInput("strandMotion", "Optional per-pixel front-strand pixel motion (Fiber.motion) for dual-velocity fringe AA")
            .sampledRead()
            .setOptional();
        r.addTextureInput("strandIdentity", "Optional per-pixel front-strand identity (Fiber.identity) for occlusion-aware temporal reprojection")
            .sampledRead()
            .setOptional();
        auto& transparentLayer = r.addTextureInput("transparentLayer", "Optional analytical OIT premultiplied HDR radiance (RGB) + transmittance (A)")
                                     .sampledRead()
                                     .setOptional();
        transparentLayer.matchOutputExtent = false;
        auto& transparentDepth = r.addTextureInput("transparentDepth", "Optional nearest analytical OIT reversed-Z depth")
                                     .sampledRead()
                                     .setOptional();
        transparentDepth.matchOutputExtent = false;
        auto& strandDepth = r.addTextureInput("strandDepth", "Optional reversed-Z dense hair depth for hair-over-sheer ordering")
                                .sampledRead()
                                .setOptional();
        strandDepth.matchOutputExtent = false;
        auto& opaqueDepth = r.addTextureInput("opaqueDepth", "Optional reversed-Z VBuffer opaque depth for foreground-safe bilateral OIT unjittering")
                                .sampledRead()
                                .setOptional();
        opaqueDepth.matchOutputExtent = false;
        r.addBufferInput("rasterInfo", "Optional VBuffer frame info for Halton jitter unjittering")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead()
            .setOptional();
        auto& outColor = r.addTextureOutput("color", "Temporally resolved HDR scene + post-TAA/DLSS hair fringe")
                             .storageWrite()
                             .transient(RenderGraphInitialization::FullOverwrite);
        outColor.format = hdrFormat;
        outColor.colorEncoding = DisplayColorEncoding::SceneLinear;
        return r;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        const auto* baseColor = context.input("baseColor");
        if (auto* color = context.output("color")) {
            color->hdrPreExposure = (preExposedHdrEnabled() && baseColor != nullptr)
                ? baseColor->hdrPreExposure : 1.0f;
        }
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeBoolSetting("temporalAA", "Hair-Aware Temporal AA (Off = Post-DLSS Fringe Composite)", true, true),
            runtimeFloatSetting("blendAlpha", "TAA History Blend Alpha", 0.10f, 0.02f, 1.0f),
            runtimeFloatSetting("varianceGamma", "YCoCg Variance Clamp Gamma", 1.25f, 0.50f, 3.0f),
            runtimeFloatSetting("motionWeight", "Velocity Clamp Tightening", 0.35f, 0.0f, 1.0f),
            runtimeFloatSetting("fringeStrength", "Post-TAA Fringe Composite Weight", 1.0f, 0.0f, 2.0f),
            runtimeActionCounterSetting("resetSerial", "Reset TAA History", true),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device) {
            log = "StrandTemporalResolvePass requires an RHI device";
            return makeError(Error::InvalidArgument);
        }
        const auto preExposedHdr = properties().find("preExposedHdr");
        if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
            log = "StrandTemporalResolvePass preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        device_ = context.device;
        hasHistoryState_ = false;
        if (auto r = history_.initialize(*device_); !r) {
            return r;
        }
        return ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Strands/NativeStrands",
             .entryPointName = "strandTemporalResolveMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<StrandTemporalResolveParams>(kStrandTemporalResolveABI),
             .debugName = "StrandTemporalResolve"},
            resolveKernel_,
            log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto baseColor = context.inputTexture("baseColor");
        auto outColor = context.outputTexture("color");
        if (!baseColor.valid() || !outColor.valid()) {
            return makeError(Error::InvalidArgument);
        }
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(registry.error());
        }
        auto& commands = context.commandBuffer();
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));

        const uint32_t width = context.width();
        const uint32_t height = context.height();
        const bool temporalAA = context.properties().value("temporalAA", true);
        const int resetSerial = context.properties().value("resetSerial", 0);
        const uint32_t cameraCutSerial = context.viewConstants() != nullptr ? context.viewConstants()->frame[3] : 0u;
        const bool viewHistoryReset = context.viewConstants() != nullptr && context.viewConstants()->frame[1] == 0u;

        auto fringeColor = context.inputTexture("fringeColor");
        auto depth = context.inputTexture("depth");
        auto motionVectors = context.inputTexture("motionVectors");
        auto strandMotion = context.inputTexture("strandMotion");
        auto strandIdentity = context.inputTexture("strandIdentity");
        auto transparentLayer = context.inputTexture("transparentLayer");
        auto transparentDepth = context.inputTexture("transparentDepth");
        auto strandDepth = context.inputTexture("strandDepth");
        auto opaqueDepth = context.inputTexture("opaqueDepth");
        auto rasterInfo = context.inputBuffer("rasterInfo");

        float jitterX = 0.0f;
        float jitterY = 0.0f;
        if (const ViewConstants* view = context.viewConstants(); view != nullptr && view->frame[2] != 0u) {
            jitterX = view->jitter[0];
            jitterY = view->jitter[1];
        } else if (rasterInfo.valid() && rasterInfo.desc().size == sizeof(VisibilityBufferFrameInfo) &&
                   rasterInfo.desc().memoryLocation == MemoryLocation::HostUpload) {
            if (const void* mapped = rasterInfo.buffer()->map(); mapped != nullptr) {
                VisibilityBufferFrameInfo info{};
                std::memcpy(&info, mapped, sizeof(info));
                rasterInfo.buffer()->unmap();
                if (info.temporalJitter != 0u) {
                    jitterX = info.jitter[0];
                    jitterY = info.jitter[1];
                }
            }
        }
        const uint32_t transW = transparentLayer.valid() ? std::max(transparentLayer.desc().width, 1u) : std::max(width, 1u);
        const uint32_t transH = transparentLayer.valid() ? std::max(transparentLayer.desc().height, 1u) : std::max(height, 1u);

        StrandTemporalResolveParams p{};
        p.baseColor = writer.sampledImageHandle(baseColor.view());
        p.fringeColor = fringeColor.valid() ? writer.sampledImageHandle(fringeColor.view()) : p.baseColor;
        p.depth = depth.valid() ? writer.sampledImageHandle(depth.view()) : p.baseColor;
        p.motionVectors = motionVectors.valid() ? writer.sampledImageHandle(motionVectors.view()) : p.baseColor;
        p.strandMotion = strandMotion.valid() ? writer.sampledImageHandle(strandMotion.view()) : p.baseColor;
        p.transparentLayer = transparentLayer.valid() ? writer.sampledImageHandle(transparentLayer.view()) : p.baseColor;
        p.transparentDepth = transparentDepth.valid() ? writer.sampledImageHandle(transparentDepth.view()) : p.baseColor;
        p.strandDepth = strandDepth.valid() ? writer.sampledImageHandle(strandDepth.view()) : p.baseColor;
        p.linearSampler = writer.samplerHandle(SamplerDesc{
            .minFilter = SamplerFilter::Linear,
            .magFilter = SamplerFilter::Linear,
            .addressU = SamplerAddressMode::ClampToEdge,
            .addressV = SamplerAddressMode::ClampToEdge,
        });
        p.outColor = writer.storageImageHandle(outColor.view());
        p.outHistory = p.outColor;
        p.outHistoryFringe = p.outColor;
        p.historyColor = p.baseColor;
        p.historyFringe = p.fringeColor;
        p.width = width;
        p.height = height;
        p.temporalAA = temporalAA ? 1u : 0u;
        p.hasFringe = fringeColor.valid() ? 1u : 0u;
        p.hasDepth = depth.valid() ? 1u : 0u;
        p.hasMotion = motionVectors.valid() ? 1u : 0u;
        p.hasStrandMotion = strandMotion.valid() ? 1u : 0u;
        p.fringeUpscale =
            (fringeColor.valid() && (fringeColor.desc().width != width || fringeColor.desc().height != height)) ? 1u : 0u;
        p.hasTransparent = transparentLayer.valid() ? 1u : 0u;
        p.hasTransparentDepth = transparentDepth.valid() ? 1u : 0u;
        p.hasStrandDepth = strandDepth.valid() ? 1u : 0u;
        p.opaqueDepth = opaqueDepth.valid() ? writer.sampledImageHandle(opaqueDepth.view()) : p.baseColor;
        p.hasOpaqueDepth = opaqueDepth.valid() ? 1u : 0u;
        p.params[0] = strandNumber(context.properties(), "blendAlpha", 0.10f, 0.02f, 1.0f);
        p.params[1] = strandNumber(context.properties(), "varianceGamma", 1.25f, 0.50f, 3.0f);
        p.params[2] = strandNumber(context.properties(), "motionWeight", 0.35f, 0.0f, 1.0f);
        p.params[3] = strandNumber(context.properties(), "fringeStrength", 1.0f, 0.0f, 2.0f);
        p.transparentUvParams[0] = jitterX;
        p.transparentUvParams[1] = jitterY;
        p.transparentUvParams[2] = 1.0f / float(transW);
        p.transparentUvParams[3] = 1.0f / float(transH);
        const bool preExposed = preExposedHdrEnabled();
        const auto* baseColorResource = context.input("baseColor");
        const float hdrPreExposure = (preExposed && baseColorResource != nullptr &&
            std::isfinite(baseColorResource->hdrPreExposure) && baseColorResource->hdrPreExposure > 0.0f)
            ? baseColorResource->hdrPreExposure : 1.0f;
        p.preExposedHdr = preExposed ? 1u : 0u;
        p.hdrPreExposure = hdrPreExposure;
        p.prevToCurrExposureScale = (preExposed && hasHistoryState_ && lastPreExposedHdr_ &&
            std::isfinite(lastHdrPreExposure_) && lastHdrPreExposure_ > 0.0f)
            ? (hdrPreExposure / lastHdrPreExposure_) : 1.0f;

        using Access = RenderGraphResourceAccess;
        std::vector<RenderGraphStageUse> uses{
            {"baseColor", Access::TextureSampleRead},
            {"color", Access::TextureStorageWrite},
        };
        if (fringeColor.valid()) { uses.push_back({"fringeColor", Access::TextureSampleRead}); }
        if (depth.valid()) { uses.push_back({"depth", Access::TextureSampleRead}); }
        if (motionVectors.valid()) { uses.push_back({"motionVectors", Access::TextureSampleRead}); }
        if (strandMotion.valid()) { uses.push_back({"strandMotion", Access::TextureSampleRead}); }
        const bool trackIdentityHistory =
            temporalAA && strandIdentity.valid() && strandIdentity.desc().width == width &&
            strandIdentity.desc().height == height;
        if (trackIdentityHistory) {
            p.strandIdentity = writer.sampledImageHandle(strandIdentity.view());
            p.hasStrandIdentity = 1u;
            uses.push_back({"strandIdentity", Access::TextureSampleRead});
        }
        if (transparentLayer.valid()) { uses.push_back({"transparentLayer", Access::TextureSampleRead}); }
        if (transparentDepth.valid()) { uses.push_back({"transparentDepth", Access::TextureSampleRead}); }
        if (strandDepth.valid()) { uses.push_back({"strandDepth", Access::TextureSampleRead}); }
        if (opaqueDepth.valid()) { uses.push_back({"opaqueDepth", Access::TextureSampleRead}); }

        std::vector<RenderGraphTextureImport> imports;
        const std::string historyName = "StrandTemporalResolve." + context.passName() + ".color";
        const std::string fringeHistoryName = "StrandTemporalResolve." + context.passName() + ".fringe";
        const std::string identityHistoryName = "StrandTemporalResolve." + context.passName() + ".identity";
        const bool trackFringeHistory = temporalAA && fringeColor.valid() && p.fringeUpscale == 0u;
        if (temporalAA) {
            history_.beginFrame(context.frameIndex());
            if (!hasHistoryState_ || lastWidth_ != width || lastHeight_ != height ||
                lastFrame_ + 1 != context.frameIndex() || lastResetSerial_ != resetSerial ||
                lastCameraCutSerial_ != cameraCutSerial || !lastTemporalAA_ || lastPreExposedHdr_ != preExposed ||
                viewHistoryReset) {
                history_.invalidateAll();
            }
            const TextureDesc desc{
                .type = TextureType::Texture2D,
                .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
                .format = preExposed ? Format::RGBA16Sfloat : Format::RGBA32Sfloat,
                .width = width,
                .height = height,
                .depth = 1,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = MemoryLocation::Device,
            };
            if (auto r = history_.ensureTexture(historyName, desc, TextureViewDesc{.format = desc.format}); !r) {
                return r;
            }
            const auto currentHistory = history_.texture(historyName, HistorySlot::Current);
            const auto previousHistory = history_.texture(historyName, HistorySlot::Previous);
            bool historyValid = previousHistory.valid && previousHistory.texture != nullptr && previousHistory.view != nullptr;
            p.outHistory = writer.storageImageHandle(currentHistory.view);
            p.historyColor = historyValid ? writer.sampledImageHandle(previousHistory.view) : p.baseColor;
            uses.push_back({"currentHistory", Access::TextureStorageWrite});
            imports.push_back({"currentHistory", currentHistory.texture, currentHistory.view, currentHistory.state,
                               ResourceState::ShaderRead});
            if (historyValid) {
                uses.push_back({"previousHistory", Access::TextureSampleRead});
                imports.push_back({"previousHistory", previousHistory.texture, previousHistory.view,
                                   previousHistory.state, ResourceState::ShaderRead});
            }
            if (trackFringeHistory) {
                TextureDesc fringeDesc = desc;
                fringeDesc.format = Format::RGBA16Sfloat;
                if (auto r = history_.ensureTexture(fringeHistoryName, fringeDesc,
                                                    TextureViewDesc{.format = fringeDesc.format});
                    !r) {
                    return r;
                }
                const auto currentFringeHist = history_.texture(fringeHistoryName, HistorySlot::Current);
                const auto previousFringeHist = history_.texture(fringeHistoryName, HistorySlot::Previous);
                const bool fringeHistValid =
                    historyValid && previousFringeHist.valid && previousFringeHist.texture != nullptr &&
                    previousFringeHist.view != nullptr;
                historyValid = fringeHistValid;
                p.outHistoryFringe = writer.storageImageHandle(currentFringeHist.view);
                p.historyFringe = fringeHistValid ? writer.sampledImageHandle(previousFringeHist.view) : p.fringeColor;
                uses.push_back({"currentFringeHistory", Access::TextureStorageWrite});
                imports.push_back({"currentFringeHistory", currentFringeHist.texture, currentFringeHist.view,
                                   currentFringeHist.state, ResourceState::ShaderRead});
                if (fringeHistValid) {
                    uses.push_back({"previousFringeHistory", Access::TextureSampleRead});
                    imports.push_back({"previousFringeHistory", previousFringeHist.texture, previousFringeHist.view,
                                       previousFringeHist.state, ResourceState::ShaderRead});
                }
            }
            if (trackIdentityHistory) {
                TextureDesc identityDesc = desc;
                identityDesc.format = Format::RGBA32Uint;
                if (auto r = history_.ensureTexture(identityHistoryName, identityDesc,
                                                    TextureViewDesc{.format = identityDesc.format});
                    !r) {
                    return r;
                }
                const auto currentIdHist = history_.texture(identityHistoryName, HistorySlot::Current);
                const auto previousIdHist = history_.texture(identityHistoryName, HistorySlot::Previous);
                const bool idHistValid =
                    historyValid && previousIdHist.valid && previousIdHist.texture != nullptr &&
                    previousIdHist.view != nullptr;
                p.outHistoryIdentity = writer.storageImageHandle(currentIdHist.view);
                if (idHistValid) {
                    p.historyIdentity = writer.sampledImageHandle(previousIdHist.view);
                    p.hasStrandIdentity |= 2u;
                    uses.push_back({"previousIdentityHistory", Access::TextureSampleRead});
                    imports.push_back({"previousIdentityHistory", previousIdHist.texture, previousIdHist.view,
                                       previousIdHist.state, ResourceState::ShaderRead});
                }
                uses.push_back({"currentIdentityHistory", Access::TextureStorageWrite});
                imports.push_back({"currentIdentityHistory", currentIdHist.texture, currentIdHist.view,
                                   currentIdHist.state, ResourceState::ShaderRead});
            }
            p.historyValid = historyValid ? 1u : 0u;
        }

        const auto encoded = writer.encode(p, kStrandTemporalResolveABI);
        if (!encoded) {
            return makeError(encoded.error());
        }
        const RenderGraphStage stages[] = {
            {"StrandTemporalResolve",
             uses,
             [&](CommandBuffer& cmd) {
                 auto scope = context.profileScope(cmd, "StrandTemporalResolve");
                 return resolveKernel_.dispatch(cmd, *encoded, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
             }},
        };
        if (auto r = context.executeStages(stages, {}, imports); !r) {
            return r;
        }
        if (temporalAA) {
            if (auto r = history_.publishTextureState(commands, historyName, HistorySlot::Current,
                                                      ResourceState::ShaderRead, true);
                !r) {
                return r;
            }
            if (trackFringeHistory) {
                if (auto r = history_.publishTextureState(commands, fringeHistoryName, HistorySlot::Current,
                                                          ResourceState::ShaderRead, true);
                    !r) {
                    return r;
                }
            }
            if (trackIdentityHistory) {
                if (auto r = history_.publishTextureState(commands, identityHistoryName, HistorySlot::Current,
                                                          ResourceState::ShaderRead, true);
                    !r) {
                    return r;
                }
            }
        }
        hasHistoryState_ = true;
        lastWidth_ = width;
        lastHeight_ = height;
        lastFrame_ = context.frameIndex();
        lastResetSerial_ = resetSerial;
        lastCameraCutSerial_ = cameraCutSerial;
        lastTemporalAA_ = temporalAA;
        lastPreExposedHdr_ = preExposed;
        lastHdrPreExposure_ = hdrPreExposure;
        return {};
    }

private:
    bool preExposedHdrEnabled() const
    {
        const auto it = properties().find("preExposedHdr");
        return it != properties().end() && *it == true;
    }
    Device* device_ = nullptr;
    ComputeKernel resolveKernel_;
    HistoryResourceManager history_;
    bool hasHistoryState_ = false;
    bool lastTemporalAA_ = false;
    bool lastPreExposedHdr_ = false;
    float lastHdrPreExposure_ = 1.0f;
    uint32_t lastWidth_ = 0;
    uint32_t lastHeight_ = 0;
    uint64_t lastFrame_ = 0;
    int lastResetSerial_ = 0;
    uint32_t lastCameraCutSerial_ = 0;
};

class ScreenSpaceSubsurfacePass final : public ComputePass
{
public:
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        const Format hdrFormat = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
        auto& opaqueColor = r.addTextureInput(
                                 "opaqueColor", "Deferred specular + non-SSS HDR scene color")
                                .sampledRead();
        opaqueColor.format = hdrFormat;
        auto& sssDiff = r.addTextureInput(
                             "subsurfaceDiffuse", "Split skin diffuse HDR radiance (RGB) and SSSS radius (A)")
                            .sampledRead();
        sssDiff.format = Format::RGBA16Sfloat;
        auto& sssND = r.addTextureInput(
                           "subsurfaceNormalDepth", "World shading normal (XYZ) and linear view depth (W)")
                          .sampledRead();
        sssND.format = Format::RGBA16Sfloat;

        r.addBufferInput("strandFrame", "Optional StrandFrame buffer for DOM shadow & camera projection")
            .storageRead()
            .setOptional();
        r.addBufferInput("domDepth", "Optional StrandVisibilityPass hair DOM front-depth buffer")
            .storageRead()
            .setOptional();
        r.addBufferInput("domOpacity", "Optional StrandVisibilityPass hair DOM 4-stratum opacity buffer")
            .storageRead()
            .setOptional();
        r.addTextureInput("opaqueDomDepth", "Optional StrandVisibilityPass 2x2 hardware opaque head depth atlas for self-shadow and backlit thickness")
            .sampledRead()
            .setOptional()
            .matchOutputExtent = false;
        auto& lumenIndirect = r.addTextureInput("lumenIndirectDiffuse", "Optional Lumen Temporal indirect diffuse folded into pre-SSS skin and non-SSS composite")
                                  .sampledRead()
                                  .setOptional();
        lumenIndirect.format = Format::RGBA16Sfloat;
        auto& srao = r.addTextureInput("shortRangeAO", "Optional Lumen Temporal packed world-space bent normal for specular occlusion")
                         .sampledRead()
                         .setOptional();
        srao.format = Format::R32Uint;
        auto& sceneDepth = r.addTextureInput("sceneDepth", "Optional VBuffer reversed-Z depth for screen-space millimeter contact shadows")
                               .sampledRead()
                               .setOptional();
        sceneDepth.format = Format::D32Sfloat;
        auto& diffuseAlbedo = r.addTextureInput("diffuseAlbedo", "Optional unoccluded diffuse albedo (Deferred.lumenDiffuseAlbedo) for Split-Albedo Burley SSS")
                                  .sampledRead()
                                  .setOptional();
        diffuseAlbedo.format = Format::RGBA16Sfloat;
        auto& strandDepth = r.addTextureInput("strandDepth", "Optional Strands reversed-Z front depth for hairline/eyebrow/eyelash micro-contact AO")
                                .sampledRead()
                                .setOptional();
        strandDepth.format = Format::R32Sfloat;
        auto& toonMask = r.addTextureInput("toonSurfaceMask", "Optional packed 8-bit stylized toon surface mask to bypass coarse opaque DOM shadow on stylized characters")
                             .sampledRead()
                             .setOptional();
        toonMask.format = Format::R8Uint;

        auto& outColor = r.addTextureOutput("color", "HDR opaque scene with Separable Burley SSS, hair-shadow bleed, and backlit translucency")
                             .storageReadWrite()
                             .transient(RenderGraphInitialization::FullOverwrite);
        outColor.format = hdrFormat;
        outColor.colorEncoding = DisplayColorEncoding::SceneLinear;
        return r;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        const auto* opaqueColor = context.input("opaqueColor");
        if (auto* color = context.output("color")) {
            color->hdrPreExposure = (preExposedHdrEnabled() && opaqueColor != nullptr)
                ? opaqueColor->hdrPreExposure : 1.0f;
        }
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        return {
            runtimeFloatSetting("sssStrength", "Burley SSS Strength", 0.88f, 0.0f, 1.0f),
            runtimeFloatSetting("worldRadius", "World Scatter Radius (scene units)", 0.017f, 0.002f, 0.08f),
            runtimeFloatSetting("maxKernelPixels", "Max Screen Blur Radius (px)", 22.0f, 4.0f, 48.0f),
            runtimeFloatSetting("depthFalloff", "Bilateral Depth Edge-Stop", 4.5f, 0.5f, 20.0f),
            runtimeFloatSetting("normalFalloff", "Bilateral Normal Edge-Stop", 3.0f, 0.5f, 12.0f),
            runtimeFloatSetting("hairOnOpaqueShadow", "Pre-SSS Hair-on-Skin DOM Shadow", 0.80f, 0.0f, 1.0f),
            runtimeFloatSetting("shadowDensity", "Hair DOM Shadow Density", 2.2f, 0.1f, 8.0f),
            runtimeFloatSetting("shadowFloor", "Hair Shadow Ambient Floor", 0.20f, 0.0f, 0.8f),
            runtimeFloatSetting("specularShadowScale", "Hair Shadow Specular Attenuation", 0.55f, 0.0f, 1.0f),
            runtimeFloatSetting("backlitStrength", "Backlit Ear/Nose Translucency", 0.85f, 0.0f, 3.0f),
            runtimeFloatSetting("backlitThicknessScale", "Backlit Tissue Thickness Scale", 0.085f, 0.02f, 0.25f),
            runtimeFloatSetting("backlitPower", "Backlit Forward Scatter Power", 2.5f, 0.5f, 8.0f),
            runtimeFloatSetting("headSelfShadow", "Opaque Head Self-Shadow Strength", 0.78f, 0.0f, 1.0f),
            runtimeFloatSetting("headShadowFloor", "Non-Lumen Head Self-Shadow Ambient Floor", 0.30f, 0.0f, 0.8f),
            runtimeFloatSetting("contactShadowStrength", "Screen-Space Micro Contact Shadow", 0.72f, 0.0f, 1.0f),
            runtimeFloatSetting("contactShadowDistance", "Contact Shadow Distance (scene units)", 0.032f, 0.005f, 0.10f),
            runtimeFloatSetting("specularOcclusionStrength", "Short-Range AO Specular Occlusion", 0.85f, 0.0f, 1.0f),
            runtimeFloatSetting("splitAlbedoStrength", "Split-Albedo (sqrt) Burley Sharpness", 0.85f, 0.0f, 1.0f),
            runtimeFloatSetting("hairlineContactAO", "Hairline & Brow Screen-Space Contact AO", 0.34f, 0.0f, 1.0f),
            runtimeFloatSetting("hairlineContactDistance", "Hairline Contact AO Distance (scene units)", 0.026f, 0.004f, 0.08f),
            runtimeFloatSetting("lumenIndirectScale", "Lumen Indirect Diffuse Scale", 1.0f, 0.0f, 2.0f),
        };
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device) {
            log = "ScreenSpaceSubsurfacePass requires an RHI device";
            return makeError(Error::InvalidArgument);
        }
        const auto preExposedHdr = properties().find("preExposedHdr");
        if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
            log = "ScreenSpaceSubsurfacePass preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        device_ = context.device;
        if (auto r = history_.initialize(*device_); !r) {
            return r;
        }
        const auto abi = parameterAbi<ScreenSpaceSubsurfaceParams>(kScreenSpaceSubsurfaceABI);
        if (auto r = ShaderRegistry::instance().getComputeKernel(
                *device_,
                {.moduleName = "Features/Subsurface/ScreenSpaceSubsurface",
                 .entryPointName = "sssPrepareMain",
                 .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = abi, .debugName = "ScreenSpaceSubsurface.Prepare"},
                prepareKernel_,
                log);
            !r) {
            return r;
        }
        if (auto r = ShaderRegistry::instance().getComputeKernel(
                *device_,
                {.moduleName = "Features/Subsurface/ScreenSpaceSubsurface",
                 .entryPointName = "sssBurleyHMain",
                 .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = abi, .debugName = "ScreenSpaceSubsurface.BurleyH"},
                burleyHKernel_,
                log);
            !r) {
            return r;
        }
        return ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Subsurface/ScreenSpaceSubsurface",
             .entryPointName = "sssBurleyVCompositeMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = abi, .debugName = "ScreenSpaceSubsurface.BurleyVComposite"},
            burleyVCompositeKernel_,
            log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto opaqueColor = context.inputTexture("opaqueColor");
        auto sssDiff = context.inputTexture("subsurfaceDiffuse");
        auto sssND = context.inputTexture("subsurfaceNormalDepth");
        auto outColor = context.outputTexture("color");
        if (!opaqueColor.valid() || !sssDiff.valid() || !sssND.valid() || !outColor.valid()) {
            return makeError(Error::InvalidArgument);
        }
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(registry.error());
        }
        auto& commands = context.commandBuffer();
        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));

        const uint32_t width = context.width();
        const uint32_t height = context.height();

        const uint32_t gx = (width + 7u) / 8u;
        const uint32_t gy = (height + 7u) / 8u;
        const TextureDesc diffDesc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
            .format = Format::RGBA16Sfloat,
            .width = width,
            .height = height,
            .depth = 1,
            .mipCount = 1,
            .layerCount = 1,
            .memoryLocation = MemoryLocation::Device,
        };
        const BufferDesc tileMaskDesc{
            .size = uint64_t(std::max(gx * gy, 1u)) * sizeof(uint32_t),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
        };

        constexpr const char* kDiffAName = "sssTempDiffA";
        constexpr const char* kDiffBName = "sssTempDiffB";
        constexpr const char* kTileMaskName = "sssTileMask";
        history_.beginFrame(context.frameIndex());
        if (auto r = history_.ensureTexture(kDiffAName, diffDesc, TextureViewDesc{.format = diffDesc.format}); !r) { return r; }
        if (auto r = history_.ensureTexture(kDiffBName, diffDesc, TextureViewDesc{.format = diffDesc.format}); !r) { return r; }
        if (auto r = history_.ensureBuffer(kTileMaskName, tileMaskDesc); !r) { return r; }

        const auto diffA = history_.texture(kDiffAName, HistorySlot::Current);
        const auto diffB = history_.texture(kDiffBName, HistorySlot::Current);
        const auto tileMask = history_.buffer(kTileMaskName, HistorySlot::Current);
        auto tileMaskSlice = tileMask.buffer ? tileMask.buffer->slice() : Result<BufferSlice>(makeError(Error::InvalidArgument));
        if (!tileMaskSlice) { return makeError(tileMaskSlice.error()); }

        auto strandFrame = context.inputBuffer("strandFrame");
        auto domDepth = context.inputBuffer("domDepth");
        auto domOpacity = context.inputBuffer("domOpacity");
        auto opaqueDomDepth = context.inputTexture("opaqueDomDepth");
        auto lumenIndirectDiffuse = context.inputTexture("lumenIndirectDiffuse");
        auto shortRangeAO = context.inputTexture("shortRangeAO");
        auto sceneDepth = context.inputTexture("sceneDepth");
        auto diffuseAlbedo = context.inputTexture("diffuseAlbedo");
        auto strandDepth = context.inputTexture("strandDepth");
        auto toonSurfaceMask = context.inputTexture("toonSurfaceMask");

        const bool hasHairDom = strandFrame.valid() && domDepth.valid() && domOpacity.valid();
        const bool hasOpaqueDom = strandFrame.valid() && opaqueDomDepth.valid();
        const bool hasLumenIndirect = lumenIndirectDiffuse.valid();
        const bool hasShortRangeAO = shortRangeAO.valid();
        const bool hasSceneDepth = strandFrame.valid() && sceneDepth.valid();
        const bool hasDiffuseAlbedo = diffuseAlbedo.valid();
        const bool hasStrandDepth = strandFrame.valid() && strandDepth.valid();
        const bool hasToonSurfaceMask = toonSurfaceMask.valid() && toonSurfaceMask.view() != nullptr;

        // Compute vertical focal length in pixels from active camera projection (fallback to 38 deg vertical FOV)
        float projScale = 0.5f * float(height) / std::tan(38.0f * 0.5f * std::numbers::pi_v<float> / 180.0f);
        if (const auto* view = context.viewConstants()) {
            const float upLen = std::sqrt(
                view->currentBasis.upHalfFov[0] * view->currentBasis.upHalfFov[0] +
                view->currentBasis.upHalfFov[1] * view->currentBasis.upHalfFov[1] +
                view->currentBasis.upHalfFov[2] * view->currentBasis.upHalfFov[2]);
            if (upLen > 1e-4f && std::isfinite(upLen)) {
                projScale = 0.5f * float(height) / upLen;
            }
        }

        const auto& props = context.properties();
        ScreenSpaceSubsurfaceParams base{};
        base.opaqueColor = writer.sampledImageHandle(opaqueColor.view());
        base.subsurfaceDiffuse = writer.sampledImageHandle(sssDiff.view());
        base.subsurfaceNormalDepth = writer.sampledImageHandle(sssND.view());
        base.width = width;
        base.height = height;
        const bool preExposed = preExposedHdrEnabled();
        const auto* opaqueColorResource = context.input("opaqueColor");
        const float hdrPreExposure = (preExposed && opaqueColorResource != nullptr &&
            std::isfinite(opaqueColorResource->hdrPreExposure) && opaqueColorResource->hdrPreExposure > 0.0f)
            ? opaqueColorResource->hdrPreExposure : 1.0f;
        base.flags = (hasHairDom ? kSSSFlagHasHairDom : 0u) |
                     (hasOpaqueDom ? kSSSFlagHasOpaqueDom : 0u) |
                     (hasLumenIndirect ? kSSSFlagHasLumenIndirect : 0u) |
                     (hasShortRangeAO ? kSSSFlagHasShortRangeAO : 0u) |
                     (hasSceneDepth ? kSSSFlagHasSceneDepth : 0u) |
                     (hasDiffuseAlbedo ? kSSSFlagHasDiffuseAlbedo : 0u) |
                     (hasStrandDepth ? kSSSFlagHasStrandDepth : 0u) |
                     (hasToonSurfaceMask ? kSSSFlagHasToonSurfaceMask : 0u) |
                     (preExposed ? kSSSFlagPreExposedHdr : 0u);
        base.hdrPreExposure = hdrPreExposure;

        if (strandFrame.valid()) {
            base.strandFrame = writer.bufferSpan<StrandFrame>(strandFrame.buffer());
        }
        if (hasHairDom) {
            base.domDepth = writer.bufferSpan<uint32_t>(domDepth.buffer());
            base.domOpacity = writer.bufferSpan<uint32_t[4]>(domOpacity.buffer());
        }
        if (hasOpaqueDom) {
            base.opaqueDomDepth = writer.sampledImageHandle(opaqueDomDepth.view());
            base.opaqueDomSampler = writer.samplerHandle(
                {.minFilter = SamplerFilter::Nearest, .magFilter = SamplerFilter::Nearest});
        }
        if (hasLumenIndirect) {
            base.lumenIndirectDiffuse = writer.sampledImageHandle(lumenIndirectDiffuse.view());
        }
        if (hasShortRangeAO) {
            base.shortRangeAO = writer.sampledImageHandle(shortRangeAO.view());
        }
        if (hasSceneDepth) {
            base.sceneDepth = writer.sampledImageHandle(sceneDepth.view());
        }
        if (hasDiffuseAlbedo) {
            base.diffuseAlbedo = writer.sampledImageHandle(diffuseAlbedo.view());
        }
        if (hasStrandDepth) {
            base.strandDepth = writer.sampledImageHandle(strandDepth.view());
        }
        if (hasToonSurfaceMask) {
            base.toonSurfaceMask = writer.sampledImageHandle(toonSurfaceMask.view());
        }
        base.tileMask = writer.bufferSpan<uint32_t>(tileMask.buffer);

        base.worldRadiusAndProj[0] = props.value("worldRadius", 0.017f);
        base.worldRadiusAndProj[1] = projScale;
        base.worldRadiusAndProj[2] = props.value("maxKernelPixels", 22.0f);
        base.worldRadiusAndProj[3] = props.value("depthFalloff", 4.5f);

        base.meanFreePathAndStrength[0] = 1.00f;
        base.meanFreePathAndStrength[1] = 0.37f;
        base.meanFreePathAndStrength[2] = 0.18f;
        base.meanFreePathAndStrength[3] = props.value("sssStrength", 0.88f);

        base.hairShadowParams[0] = props.value("hairOnOpaqueShadow", 0.80f);
        base.hairShadowParams[1] = props.value("shadowDensity", 2.2f);
        base.hairShadowParams[2] = props.value("shadowFloor", 0.20f);
        base.hairShadowParams[3] = props.value("specularShadowScale", 0.55f);

        base.backlitParams[0] = props.value("backlitStrength", 0.85f);
        base.backlitParams[1] = props.value("backlitThicknessScale", 0.085f);
        base.backlitParams[2] = props.value("backlitPower", 2.5f);
        base.backlitParams[3] = props.value("normalFalloff", 3.0f);

        const auto tintWorking = color::fromLinearRec709({1.0f, 0.24f, 0.08f});
        base.backlitTint[0] = tintWorking[0];
        base.backlitTint[1] = tintWorking[1];
        base.backlitTint[2] = tintWorking[2];
        base.backlitTint[3] = props.value("specularOcclusionStrength", 0.85f);

        base.headShadowParams[0] = props.value("headSelfShadow", 0.78f);
        base.headShadowParams[1] = props.value("headShadowFloor", 0.30f);
        base.headShadowParams[2] = props.value("contactShadowStrength", 0.72f);
        base.headShadowParams[3] = props.value("contactShadowDistance", 0.032f);

        base.detailParams[0] = props.value("splitAlbedoStrength", 0.85f);
        base.detailParams[1] = props.value("hairlineContactAO", 0.34f);
        base.detailParams[2] = props.value("hairlineContactDistance", 0.026f);
        base.detailParams[3] = std::clamp(props.value("lumenIndirectScale", 1.0f), 0.0f, 2.0f);

        ScreenSpaceSubsurfaceParams pPrep = base;
        pPrep.tempDiffuseIn = base.subsurfaceDiffuse;
        pPrep.outDiffuse = writer.storageImageHandle(diffA.view);
        pPrep.outSpecularOrFinal = writer.storageImageHandle(outColor.view());

        ScreenSpaceSubsurfaceParams pBlurH = base;
        pBlurH.tempDiffuseIn = writer.sampledImageHandle(diffA.view);
        pBlurH.outDiffuse = writer.storageImageHandle(diffB.view);
        pBlurH.outSpecularOrFinal = writer.storageImageHandle(outColor.view());

        ScreenSpaceSubsurfaceParams pBlurV = base;
        pBlurV.tempDiffuseIn = writer.sampledImageHandle(diffB.view);
        pBlurV.outDiffuse = writer.storageImageHandle(diffA.view);
        pBlurV.outSpecularOrFinal = writer.storageImageHandle(outColor.view());

        const auto encPrep = writer.encode(pPrep, kScreenSpaceSubsurfaceABI);
        const auto encBlurH = writer.encode(pBlurH, kScreenSpaceSubsurfaceABI);
        const auto encBlurV = writer.encode(pBlurV, kScreenSpaceSubsurfaceABI);
        if (!encPrep || !encBlurH || !encBlurV) {
            return makeError(Error::InvalidArgument);
        }

        using Access = RenderGraphResourceAccess;
        const std::vector<RenderGraphBufferImport> bufferImports{
            {kTileMaskName, *tileMaskSlice, Access::BufferStorageReadWrite},
        };
        const std::vector<RenderGraphTextureImport> imports{
            {kDiffAName, diffA.texture, diffA.view, diffA.state, ResourceState::ShaderRead},
            {kDiffBName, diffB.texture, diffB.view, diffB.state, ResourceState::ShaderRead},
        };

        std::vector<RenderGraphStageUse> prepUses{
            {"opaqueColor", Access::TextureSampleRead},
            {"subsurfaceDiffuse", Access::TextureSampleRead},
            {"subsurfaceNormalDepth", Access::TextureSampleRead},
            {kDiffAName, Access::TextureStorageWrite},
            {kTileMaskName, Access::BufferStorageWrite},
            {"color", Access::TextureStorageWrite},
        };
        if (strandFrame.valid()) { prepUses.push_back({"strandFrame", Access::BufferStorageRead}); }
        if (hasHairDom) {
            prepUses.push_back({"domDepth", Access::BufferStorageRead});
            prepUses.push_back({"domOpacity", Access::BufferStorageRead});
        }
        if (hasOpaqueDom) {
            prepUses.push_back({"opaqueDomDepth", Access::TextureSampleRead});
        }
        if (hasLumenIndirect) {
            prepUses.push_back({"lumenIndirectDiffuse", Access::TextureSampleRead});
        }
        if (hasShortRangeAO) {
            prepUses.push_back({"shortRangeAO", Access::TextureSampleRead});
        }
        if (hasSceneDepth) {
            prepUses.push_back({"sceneDepth", Access::TextureSampleRead});
        }
        if (hasDiffuseAlbedo) {
            prepUses.push_back({"diffuseAlbedo", Access::TextureSampleRead});
        }
        if (hasStrandDepth) {
            prepUses.push_back({"strandDepth", Access::TextureSampleRead});
        }
        if (hasToonSurfaceMask) {
            prepUses.push_back({"toonSurfaceMask", Access::TextureSampleRead});
        }

        const std::vector<RenderGraphStageUse> blurHUses{
            {kDiffAName, Access::TextureSampleRead},
            {"subsurfaceNormalDepth", Access::TextureSampleRead},
            {kTileMaskName, Access::BufferStorageRead},
            {kDiffBName, Access::TextureStorageWrite},
        };
        std::vector<RenderGraphStageUse> blurVUses{
            {kDiffBName, Access::TextureSampleRead},
            {"subsurfaceNormalDepth", Access::TextureSampleRead},
            {kTileMaskName, Access::BufferStorageRead},
            {"color", Access::TextureStorageReadWrite},
        };
        if (hasDiffuseAlbedo) {
            blurVUses.push_back({"diffuseAlbedo", Access::TextureSampleRead});
        }

        const RenderGraphStage stages[] = {
            {"SSSPrepareHairAndBacklit",
             prepUses,
             [&](CommandBuffer& cmd) {
                 auto scope = context.profileScope(cmd, "SSSPrepareHairAndBacklit");
                 return prepareKernel_.dispatch(cmd, *encPrep, gx, gy, 1u);
             }},
            {"SSSBurleyH",
             blurHUses,
             [&](CommandBuffer& cmd) {
                 auto scope = context.profileScope(cmd, "SSSBurleyH");
                 return burleyHKernel_.dispatch(cmd, *encBlurH, gx, gy, 1u);
             }},
            {"SSSBurleyVComposite",
             blurVUses,
             [&](CommandBuffer& cmd) {
                 auto scope = context.profileScope(cmd, "SSSBurleyVComposite");
                 return burleyVCompositeKernel_.dispatch(cmd, *encBlurV, gx, gy, 1u);
             }},
        };

        if (auto r = context.executeStages(stages, bufferImports, imports); !r) {
            return r;
        }
        if (auto r = history_.publishTextureState(commands, kDiffAName, HistorySlot::Current, ResourceState::ShaderRead, false); !r) { return r; }
        if (auto r = history_.publishTextureState(commands, kDiffBName, HistorySlot::Current, ResourceState::ShaderRead, false); !r) { return r; }
        if (auto r = history_.publishBufferState(commands, kTileMaskName, HistorySlot::Current, ResourceState::ShaderRead, false); !r) { return r; }
        return {};
    }

private:
    bool preExposedHdrEnabled() const
    {
        const auto it = properties().find("preExposedHdr");
        return it != properties().end() && *it == true;
    }
    Device* device_ = nullptr;
    ComputeKernel prepareKernel_;
    ComputeKernel burleyHKernel_;
    ComputeKernel burleyVCompositeKernel_;
    HistoryResourceManager history_;
};
#include "ToonFaceCompositePass.inl"
#include "StylizedOutlinePass.inl"
} // namespace
std::unique_ptr<RenderGraphPass> createStrandVisibilityPass()
{
    return std::make_unique<StrandPass>(false);
}
std::unique_ptr<RenderGraphPass> createStrandLightingPass()
{
    return std::make_unique<StrandPass>(true);
}
std::unique_ptr<RenderGraphPass> createStrandTemporalResolvePass()
{
    return std::make_unique<StrandTemporalResolvePass>();
}
std::unique_ptr<RenderGraphPass> createScreenSpaceSubsurfacePass()
{
    return std::make_unique<ScreenSpaceSubsurfacePass>();
}
std::unique_ptr<RenderGraphPass> createToonFaceCompositePass()
{
    return std::make_unique<ToonFaceCompositePass>();
}
std::unique_ptr<RenderGraphPass> createStylizedOutlinePass()
{
    return std::make_unique<StylizedOutlinePass>();
}
} // namespace metallic::render::builtin_pass
