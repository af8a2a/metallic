#include "Runtime/Render/Subsystem/ShellFurSubsystem.h"
#include "Runtime/Render/GAPI/RHI.h"

#include "Runtime/Render/Subsystem/RenderWorld.h"

#include <meshoptimizer.h>
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace metallic::render {
namespace {

struct QuantizedPositionKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;
    bool operator==(const QuantizedPositionKey&) const = default;
    bool operator<(const QuantizedPositionKey& o) const noexcept
    {
        if (x != o.x) { return x < o.x; }
        if (y != o.y) { return y < o.y; }
        return z < o.z;
    }
};

struct QuantizedPositionKeyHash {
    size_t operator()(const QuantizedPositionKey& k) const noexcept
    {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(static_cast<uint64_t>(k.x));
        mix(static_cast<uint64_t>(k.y));
        mix(static_cast<uint64_t>(k.z));
        return static_cast<size_t>(h);
    }
};

struct QuantizedEdgeKey {
    QuantizedPositionKey a;
    QuantizedPositionKey b;
    bool operator==(const QuantizedEdgeKey&) const = default;
};

struct QuantizedEdgeKeyHash {
    size_t operator()(const QuantizedEdgeKey& e) const noexcept
    {
        const QuantizedPositionKeyHash ph;
        const size_t ha = ph(e.a);
        const size_t hb = ph(e.b);
        return ha ^ (hb * 0x9e3779b97f4a7c15ull + 0x9e3779b9u + (ha << 6u) + (ha >> 2u));
    }
};

float3 cross3(const float3& a, const float3& b)
{
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

float length3(const float3& v)
{
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

// Compute conservative normal cone (unit axis, halfAngle in radians; >= 2.0 disables backface culling).
void computeNormalCone(const std::vector<float3>& unitNormals, float outCone[4])
{
    if (unitNormals.empty()) {
        outCone[0] = 0.0f; outCone[1] = 1.0f; outCone[2] = 0.0f; outCone[3] = 2.0f;
        return;
    }
    float3 sum(0.0f, 0.0f, 0.0f);
    for (const auto& n : unitNormals) {
        sum.x += n.x; sum.y += n.y; sum.z += n.z;
    }
    const float sumLen = length3(sum);
    if (sumLen <= 1e-5f) {
        outCone[0] = 0.0f; outCone[1] = 1.0f; outCone[2] = 0.0f; outCone[3] = 2.0f;
        return;
    }
    const float3 axis(sum.x / sumLen, sum.y / sumLen, sum.z / sumLen);
    float minDot = 1.0f;
    for (const auto& n : unitNormals) {
        const float d = n.x * axis.x + n.y * axis.y + n.z * axis.z;
        minDot = std::min(minDot, d);
    }
    outCone[0] = axis.x;
    outCone[1] = axis.y;
    outCone[2] = axis.z;
    outCone[3] = (minDot <= 0.05f) ? 2.0f : std::acos(std::clamp(minDot, 0.0f, 1.0f));
}

float3 safeNormalize3(const float3& v, const float3& fallback)
{
    const float lenSq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (lenSq <= 1e-12f || !std::isfinite(lenSq)) {
        return fallback;
    }
    const float invLen = 1.0f / std::sqrt(lenSq);
    return float3(v.x * invLen, v.y * invLen, v.z * invLen);
}

void storeMatrixRows(const float4x4& m, float r0[4], float r1[4], float r2[4], float r3[4])
{
    // MathLib float4x4 stores columns in a00..a33; row r, col c is m.a[c * 4 + r]
    // Let's access via explicit row/col components to match Metallic's convention.
    r0[0] = m.a00; r0[1] = m.a01; r0[2] = m.a02; r0[3] = m.a03;
    r1[0] = m.a10; r1[1] = m.a11; r1[2] = m.a12; r1[3] = m.a13;
    r2[0] = m.a20; r2[1] = m.a21; r2[2] = m.a22; r2[3] = m.a23;
    r3[0] = m.a30; r3[1] = m.a31; r3[2] = m.a32; r3[3] = m.a33;
}

int32_t selectPrimaryRenderNode(const scene::Scene& scene, int32_t preferredNode)
{
    const auto& nodes = scene.renderNodes();
    const auto& prims = scene.renderPrimitives();
    if (preferredNode >= 0 && static_cast<size_t>(preferredNode) < nodes.size()) {
        const auto& n = nodes[static_cast<size_t>(preferredNode)];
        if (n.visible && n.renderPrimitiveIndex >= 0 &&
            static_cast<size_t>(n.renderPrimitiveIndex) < prims.size() &&
            !prims[static_cast<size_t>(n.renderPrimitiveIndex)].positions.empty()) {
            return preferredNode;
        }
    }
    int32_t bestNode = scene::kInvalidSceneIndex;
    uint64_t bestTriCount = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        if (!n.visible || n.renderPrimitiveIndex < 0 ||
            static_cast<size_t>(n.renderPrimitiveIndex) >= prims.size()) {
            continue;
        }
        const auto& p = prims[static_cast<size_t>(n.renderPrimitiveIndex)];
        if (p.positions.empty()) { continue; }
        const uint64_t triCount = !p.indices.empty() ? (p.indices.size() / 3u) : (p.positions.size() / 3u);
        // Skip tiny helper cards/planes (<= 16 triangles) if a richer hero mesh exists.
        const bool isFloorLike = (triCount <= 16u);
        const uint64_t score = isFloorLike ? triCount : (triCount + 1000000ull);
        if (score > bestTriCount) {
            bestTriCount = score;
            bestNode = static_cast<int32_t>(i);
        }
    }
    return bestNode;
}

Result<> stageAndCopyBuffer(
    Device& device,
    CommandBuffer& commands,
    Buffer* destination,
    uint64_t dstOffset,
    const void* data,
    uint64_t sizeBytes,
    bool& wroteTransfer)
{
    if (destination == nullptr || data == nullptr || sizeBytes == 0u) {
        return {};
    }
    auto stagingResult = device.createBuffer(BufferDesc{
        .size = sizeBytes,
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
    });
    if (!stagingResult || !*stagingResult) {
        return makeError(stagingResult ? Error::Failure : stagingResult.error());
    }
    std::shared_ptr<Buffer> staging(std::move(*stagingResult));
    void* mapped = staging->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    std::memcpy(mapped, data, static_cast<size_t>(sizeBytes));
    staging->flush({.offset = 0u, .size = sizeBytes});
    staging->unmap();

    auto srcSlice = staging->slice({.offset = 0u, .size = sizeBytes});
    auto dstSlice = destination->slice({.offset = dstOffset, .size = sizeBytes});
    if (!srcSlice || !dstSlice) {
        return makeError(Error::InvalidArgument);
    }
    if (auto r = commands.retainResource(staging); !r) {
        return r;
    }
    if (auto r = commands.copyBuffer(*srcSlice, *dstSlice); !r) {
        return r;
    }
    wroteTransfer = true;
    return {};
}

std::filesystem::path resolveFurTexturePath(const std::filesystem::path& rawPath)
{
    if (rawPath.empty()) {
        return {};
    }
    std::error_code ec;
    if (rawPath.is_absolute() || std::filesystem::exists(rawPath, ec)) {
        return rawPath.lexically_normal();
    }
    const auto projRelative = (std::filesystem::path(PROJECT_SOURCE_DIR) / rawPath).lexically_normal();
    if (std::filesystem::exists(projRelative, ec)) {
        return projRelative;
    }
    return rawPath.lexically_normal();
}

} // namespace

std::vector<float3> ShellFurSubsystem::computePositionWeldedSmoothNormals(
    const std::vector<float3>& positions,
    const std::vector<float3>& shadingNormals,
    const std::vector<uint32_t>& indices)
{
    const size_t vertexCount = positions.size();
    std::vector<float3> result(vertexCount, float3(0.0f, 1.0f, 0.0f));
    if (vertexCount == 0u) {
        return result;
    }

    // Compute a scale-aware weld tolerance (~1e-4 of bounding box diagonal).
    float3 bmin = positions[0];
    float3 bmax = positions[0];
    for (const auto& p : positions) {
        bmin.x = std::min(bmin.x, p.x); bmin.y = std::min(bmin.y, p.y); bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x); bmax.y = std::max(bmax.y, p.y); bmax.z = std::max(bmax.z, p.z);
    }
    const float dx = bmax.x - bmin.x;
    const float dy = bmax.y - bmin.y;
    const float dz = bmax.z - bmin.z;
    const float diag = std::sqrt(dx * dx + dy * dy + dz * dz);
    const float cellSize = std::max(diag * 1e-4f, 1e-5f);
    const float invCell = 1.0f / cellSize;

    auto quantize = [invCell](const float3& p) -> QuantizedPositionKey {
        return {
            static_cast<int64_t>(std::llround(static_cast<double>(p.x) * invCell)),
            static_cast<int64_t>(std::llround(static_cast<double>(p.y) * invCell)),
            static_cast<int64_t>(std::llround(static_cast<double>(p.z) * invCell)),
        };
    };

    std::unordered_map<QuantizedPositionKey, float3, QuantizedPositionKeyHash> weldedAccum;
    weldedAccum.reserve(vertexCount);

    // Accumulate area-weighted face normals per welded position so hard edges and UV seams stay airtight.
    const size_t triCount = !indices.empty() ? (indices.size() / 3u) : (vertexCount / 3u);
    for (size_t t = 0; t < triCount; ++t) {
        const uint32_t i0 = !indices.empty() ? indices[t * 3u + 0u] : static_cast<uint32_t>(t * 3u + 0u);
        const uint32_t i1 = !indices.empty() ? indices[t * 3u + 1u] : static_cast<uint32_t>(t * 3u + 1u);
        const uint32_t i2 = !indices.empty() ? indices[t * 3u + 2u] : static_cast<uint32_t>(t * 3u + 2u);
        if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) {
            continue;
        }
        const float3& p0 = positions[i0];
        const float3& p1 = positions[i1];
        const float3& p2 = positions[i2];
        const float3 e1(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
        const float3 e2(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
        const float3 faceN(
            e1.y * e2.z - e1.z * e2.y,
            e1.z * e2.x - e1.x * e2.z,
            e1.x * e2.y - e1.y * e2.x);
        const auto addTo = [&](uint32_t idx) {
            auto& acc = weldedAccum[quantize(positions[idx])];
            acc.x += faceN.x;
            acc.y += faceN.y;
            acc.z += faceN.z;
        };
        addTo(i0);
        addTo(i1);
        addTo(i2);
    }

    for (size_t i = 0; i < vertexCount; ++i) {
        const float3 fallback = (i < shadingNormals.size())
            ? safeNormalize3(shadingNormals[i], float3(0.0f, 1.0f, 0.0f))
            : float3(0.0f, 1.0f, 0.0f);
        const auto it = weldedAccum.find(quantize(positions[i]));
        if (it != weldedAccum.end()) {
            result[i] = safeNormalize3(it->second, fallback);
        } else {
            result[i] = fallback;
        }
    }
    return result;
}

Result<> ShellFurSubsystem::initialize(const RenderSubsystemInitContext& context, std::string& log)
{
    device_ = &context.device;
    log.clear();
    return {};
}

void ShellFurSubsystem::onWorldChanged(RenderWorld* world)
{
    world_ = world;
    observedScene_ = nullptr;
    observedSceneIdentity_ = 0;
    observedShellFurRevision_ = 0;
    observedShellFurGeometryRevision_ = 0;
    observedTransformRevision_ = 0;
    hasBuiltGeometry_ = false;
    dynamicsStates_.clear();
    instanceProxyBiasLocal_.clear();
}

const ShellFurDynamicsState* ShellFurSubsystem::dynamicsState(uint32_t instanceId) const
{
    const auto it = dynamicsStates_.find(instanceId);
    return it != dynamicsStates_.end() ? &it->second : nullptr;
}

ShellFurGPUStats ShellFurSubsystem::readLastGpuStats() const
{
    ShellFurGPUStats stats{};
    if (!snapshot_.gpuStatsReadbackBuffer) {
        return stats;
    }
    snapshot_.gpuStatsReadbackBuffer->invalidate({.offset = 0u, .size = sizeof(ShellFurGPUStats)});
    void* mapped = snapshot_.gpuStatsReadbackBuffer->map();
    if (mapped != nullptr) {
        std::memcpy(&stats, mapped, sizeof(ShellFurGPUStats));
        snapshot_.gpuStatsReadbackBuffer->unmap();
    }
    return stats;
}

void ShellFurSubsystem::setLookDevOverride(const ShellFurOverrideConfig& config)
{
    const bool oldActive = overrideConfig_.autoAttachPrimaryMesh || overrideConfig_.overrideParameters;
    const bool newActive = config.autoAttachPrimaryMesh || config.overrideParameters;
    if (!oldActive && !newActive) {
        // Neither old nor new config applies LookDev overrides (authored world.shellFurs are authoritative);
        // avoid spurious proxy rebuilds / VSM cache invalidation when sibling passes carry distinct default presets.
        overrideConfig_ = config;
        return;
    }
    const bool geomChanged =
        overrideConfig_.autoAttachPrimaryMesh != config.autoAttachPrimaryMesh ||
        overrideConfig_.targetRenderNode != config.targetRenderNode ||
        overrideConfig_.defaults.enableProxySimplification != config.defaults.enableProxySimplification ||
        overrideConfig_.defaults.proxyTargetTriangles != config.defaults.proxyTargetTriangles ||
        overrideConfig_.defaults.proxyMaxError != config.defaults.proxyMaxError;
    const bool changed = geomChanged ||
        overrideConfig_.overrideParameters != config.overrideParameters ||
        overrideConfig_.defaults != config.defaults;
    if (changed) {
        overrideConfig_ = config;
        overrideDirty_ = true;
        if (geomChanged) {
            geometryOverrideDirty_ = true;
        }
    }
}

void ShellFurSubsystem::clearSnapshot(RenderSubsystemHost* host)
{
    if (host != nullptr) {
        if (snapshot_.verticesBuffer) { host->retire(snapshot_.verticesBuffer); }
        if (snapshot_.meshletVerticesBuffer) { host->retire(snapshot_.meshletVerticesBuffer); }
        if (snapshot_.meshletTrianglesBuffer) { host->retire(snapshot_.meshletTrianglesBuffer); }
        if (snapshot_.clustersBuffer) { host->retire(snapshot_.clustersBuffer); }
        if (snapshot_.finEdgesBuffer) { host->retire(snapshot_.finEdgesBuffer); }
        if (snapshot_.finClustersBuffer) { host->retire(snapshot_.finClustersBuffer); }
        if (snapshot_.instancesBuffer) { host->retire(snapshot_.instancesBuffer); }
        if (snapshot_.gpuStatsBuffer) { host->retire(snapshot_.gpuStatsBuffer); }
        if (snapshot_.gpuStatsReadbackBuffer) { host->retire(snapshot_.gpuStatsReadbackBuffer); }
    }
    snapshot_.verticesBuffer.reset();
    snapshot_.meshletVerticesBuffer.reset();
    snapshot_.meshletTrianglesBuffer.reset();
    snapshot_.clustersBuffer.reset();
    snapshot_.finEdgesBuffer.reset();
    snapshot_.finClustersBuffer.reset();
    snapshot_.instancesBuffer.reset();
    snapshot_.gpuStatsBuffer.reset();
    snapshot_.gpuStatsReadbackBuffer.reset();
    snapshot_.textureViews.clear();
    snapshot_.textures.clear();
    snapshot_.vertexCount = 0;
    snapshot_.meshletVertexCount = 0;
    snapshot_.meshletTriangleCount = 0;
    snapshot_.sourceTriangleCount = 0;
    snapshot_.proxyTriangleCount = 0;
    snapshot_.clusterCount = 0;
    snapshot_.finEdgeCount = 0;
    snapshot_.finClusterCount = 0;
    snapshot_.instanceCount = 0;
    snapshot_.maxShellCount = 0;
    snapshot_.usingAutoFallback = false;
    activeTextureKeys_.clear();
    pendingVertices_.clear();
    pendingMeshletVertices_.clear();
    pendingMeshletTriangles_.clear();
    pendingClusters_.clear();
    pendingFinEdges_.clear();
    pendingFinClusters_.clear();
    pendingInstances_.clear();
    pendingSourceTriangles_ = 0;
    pendingProxyTriangles_ = 0;
    pendingGeometryUpload_ = false;
    pendingInstanceUpload_ = false;
    pendingTextureUpload_ = false;
}

Result<std::string> ShellFurSubsystem::loadOrCacheTextureKey(
    const std::filesystem::path& rawPath,
    bool srgb,
    std::string& log)
{
    if (rawPath.empty()) {
        return std::string{};
    }
    const std::filesystem::path resolved = resolveFurTexturePath(rawPath);
    const std::string key = resolved.generic_string() + (srgb ? "|srgb" : "|linear");

    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(resolved, ec);
    const bool hasMtime = !ec;

    if (const auto it = textureCache_.find(key); it != textureCache_.end()) {
        if (!hasMtime || (it->second.hasWriteTime && it->second.lastWriteTime == mtime)) {
            if (it->second.needsUpload) {
                pendingTextureUpload_ = true;
            }
            return key;
        }
    }

    int w = 0, h = 0, comp = 0;
    stbi_uc* pixels = stbi_load(resolved.string().c_str(), &w, &h, &comp, 4);
    if (pixels == nullptr || w <= 0 || h <= 0) {
        log = "ShellFurSubsystem failed to decode fur texture: " + resolved.string();
        lastLog_ = log;
        return makeError(Error::InvalidArgument);
    }

    CachedFurTexture entry;
    entry.lastWriteTime = mtime;
    entry.hasWriteTime = hasMtime;
    entry.srgb = srgb;
    entry.width = static_cast<uint32_t>(w);
    entry.height = static_cast<uint32_t>(h);
    const size_t byteCount = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
    entry.pendingRgba8.assign(pixels, pixels + byteCount);
    if (!srgb) {
        const size_t texelCount = static_cast<size_t>(w) * static_cast<size_t>(h);
        entry.cpuLenCovRG.resize(texelCount * 2u);
        for (size_t i = 0; i < texelCount; ++i) {
            entry.cpuLenCovRG[i * 2u + 0u] = pixels[i * 4u + 0u];
            entry.cpuLenCovRG[i * 2u + 1u] = pixels[i * 4u + 3u];
        }
    }
    entry.needsUpload = true;
    stbi_image_free(pixels);

    textureCache_.insert_or_assign(key, std::move(entry));
    pendingTextureUpload_ = true;
    return key;
}

Result<> ShellFurSubsystem::rebuildFromScene(
    const scene::Scene& scene,
    double timeSeconds,
    std::string& log)
{
    std::vector<scene::ShellFurInstance> activeList;
    bool usingFallback = false;

    if (!scene.shellFurInstances().empty()) {
        activeList = scene.shellFurInstances();
        if (overrideConfig_.overrideParameters) {
            for (auto& inst : activeList) {
                const uint32_t keepId = inst.id;
                const int32_t keepNode = inst.attachedRenderNode;
                const std::string keepName = inst.name;
                const auto keepLenMap = inst.lengthDensityMap;
                const auto keepCombMap = inst.combFlowMap;
                const auto keepColorMap = inst.colorTintMap;
                inst = overrideConfig_.defaults;
                inst.id = keepId;
                inst.attachedRenderNode = keepNode;
                inst.name = keepName;
                if (inst.lengthDensityMap.empty()) { inst.lengthDensityMap = keepLenMap; }
                if (inst.combFlowMap.empty()) { inst.combFlowMap = keepCombMap; }
                if (inst.colorTintMap.empty()) { inst.colorTintMap = keepColorMap; }
            }
        }
    } else if (overrideConfig_.autoAttachPrimaryMesh) {
        const int32_t primaryNode = selectPrimaryRenderNode(scene, overrideConfig_.targetRenderNode);
        if (primaryNode != scene::kInvalidSceneIndex) {
            scene::ShellFurInstance autoInst = overrideConfig_.defaults;
            autoInst.id = 1u;
            autoInst.name = "AutoPrimaryShellFur";
            autoInst.attachedRenderNode = primaryNode;
            autoInst.visible = true;
            activeList.push_back(std::move(autoInst));
            usingFallback = true;
        }
    }

    const bool needGeometryRebuild =
        !hasBuiltGeometry_ ||
        snapshot_.usingAutoFallback != usingFallback ||
        observedShellFurGeometryRevision_ != scene.shellFurGeometryRevision() ||
        geometryOverrideDirty_;

    const auto& renderNodes = scene.renderNodes();
    const auto& renderPrims = scene.renderPrimitives();

    if (needGeometryRebuild) {
        pendingVertices_.clear();
        pendingMeshletVertices_.clear();
        pendingMeshletTriangles_.clear();
        pendingClusters_.clear();
        pendingFinEdges_.clear();
        pendingFinClusters_.clear();
        instanceProxyBiasLocal_.clear();
        pendingSourceTriangles_ = 0u;
        pendingProxyTriangles_ = 0u;
    }
    pendingInstances_.clear();
    activeTextureKeys_.clear();
    std::unordered_map<std::string, uint32_t> keyToSlot;

    auto registerTexture = [&](const std::filesystem::path& path, bool srgb, uint32_t& outSlot) -> Result<> {
        outSlot = kShellFurInvalidTextureSlot;
        if (path.empty()) {
            return {};
        }
        auto keyRes = loadOrCacheTextureKey(path, srgb, log);
        if (!keyRes) {
            return makeError(keyRes.error());
        }
        const std::string& key = *keyRes;
        if (const auto it = keyToSlot.find(key); it != keyToSlot.end()) {
            outSlot = it->second;
            return {};
        }
        const uint32_t slot = static_cast<uint32_t>(activeTextureKeys_.size());
        keyToSlot.emplace(key, slot);
        activeTextureKeys_.push_back(key);
        outSlot = slot;
        return {};
    };

    uint32_t maxShells = 0u;
    uint32_t gpuInstanceIndex = 0u;
    uint32_t runningClusterOffset = 0u;

    for (const auto& inst : activeList) {
        if (!inst.visible || inst.attachedRenderNode < 0 ||
            static_cast<size_t>(inst.attachedRenderNode) >= renderNodes.size()) {
            continue;
        }
        const auto& node = renderNodes[static_cast<size_t>(inst.attachedRenderNode)];
        if (!node.visible || node.renderPrimitiveIndex < 0 ||
            static_cast<size_t>(node.renderPrimitiveIndex) >= renderPrims.size()) {
            continue;
        }
        const auto& prim = renderPrims[static_cast<size_t>(node.renderPrimitiveIndex)];
        if (prim.positions.empty()) {
            continue;
        }

        const uint32_t clusterOffset = runningClusterOffset;
        uint32_t instanceClusterCount = 0u;

        uint32_t lenSlot = kShellFurInvalidTextureSlot;
        uint32_t combSlot = kShellFurInvalidTextureSlot;
        uint32_t colorSlot = kShellFurInvalidTextureSlot;
        if (auto r = registerTexture(inst.lengthDensityMap, false, lenSlot); !r) { return r; }
        if (auto r = registerTexture(inst.combFlowMap, false, combSlot); !r) { return r; }
        if (auto r = registerTexture(inst.colorTintMap, true, colorSlot); !r) { return r; }

        const CachedFurTexture* lenTex = nullptr;
        if (lenSlot != kShellFurInvalidTextureSlot && lenSlot < activeTextureKeys_.size()) {
            if (const auto it = textureCache_.find(activeTextureKeys_[lenSlot]);
                it != textureCache_.end() && !it->second.cpuLenCovRG.empty() &&
                it->second.width > 0u && it->second.height > 0u) {
                lenTex = &it->second;
            }
        }

        auto packLenCov = [](float maxLen, float maxCov) -> uint32_t {
            const uint32_t l16 = static_cast<uint32_t>(std::lround(std::clamp(maxLen, 0.0f, 1.0f) * 65535.0f)) & 0xFFFFu;
            const uint32_t c16 = static_cast<uint32_t>(std::lround(std::clamp(maxCov, 0.0f, 1.0f) * 65535.0f)) & 0xFFFFu;
            return l16 | (c16 << 16u);
        };
        auto sampleLenCovTexel = [&](int32_t tx, int32_t ty, float& maxLen, float& maxCov) {
            const int32_t w = static_cast<int32_t>(lenTex->width);
            const int32_t h = static_cast<int32_t>(lenTex->height);
            int32_t wx = tx % w;
            if (wx < 0) { wx += w; }
            int32_t wy = ty % h;
            if (wy < 0) { wy += h; }
            const size_t base = (static_cast<size_t>(wy) * lenTex->width + static_cast<size_t>(wx)) * 2u;
            maxLen = std::max(maxLen, static_cast<float>(lenTex->cpuLenCovRG[base + 0u]) / 255.0f);
            maxCov = std::max(maxCov, static_cast<float>(lenTex->cpuLenCovRG[base + 1u]) / 255.0f);
        };
        auto sampleLenCovUV = [&](float2 uv, float& maxLen, float& maxCov) {
            const float fu = uv.x - std::floor(uv.x);
            const float fv = uv.y - std::floor(uv.y);
            const int32_t tx = static_cast<int32_t>(std::floor(fu * static_cast<float>(lenTex->width)));
            const int32_t ty = static_cast<int32_t>(std::floor(fv * static_cast<float>(lenTex->height)));
            // 2x2 neighborhood conservatively bounds bilinear filtering footprint.
            sampleLenCovTexel(tx, ty, maxLen, maxCov);
            sampleLenCovTexel(tx + 1, ty, maxLen, maxCov);
            sampleLenCovTexel(tx, ty + 1, maxLen, maxCov);
            sampleLenCovTexel(tx + 1, ty + 1, maxLen, maxCov);
        };
        auto accumulateTriangleLenCov = [&](float2 uv0, float2 uv1, float2 uv2, float& maxLen, float& maxCov) {
            sampleLenCovUV(uv0, maxLen, maxCov);
            sampleLenCovUV(uv1, maxLen, maxCov);
            sampleLenCovUV(uv2, maxLen, maxCov);
            sampleLenCovUV(float2(0.5f * (uv0.x + uv1.x), 0.5f * (uv0.y + uv1.y)), maxLen, maxCov);
            sampleLenCovUV(float2(0.5f * (uv1.x + uv2.x), 0.5f * (uv1.y + uv2.y)), maxLen, maxCov);
            sampleLenCovUV(float2(0.5f * (uv2.x + uv0.x), 0.5f * (uv2.y + uv0.y)), maxLen, maxCov);
            sampleLenCovUV(float2((uv0.x + uv1.x + uv2.x) / 3.0f, (uv0.y + uv1.y + uv2.y) / 3.0f), maxLen, maxCov);

            const float minU = std::min({uv0.x, uv1.x, uv2.x});
            const float maxU = std::max({uv0.x, uv1.x, uv2.x});
            const float minV = std::min({uv0.y, uv1.y, uv2.y});
            const float maxV = std::max({uv0.y, uv1.y, uv2.y});
            if ((maxU - minU) < 0.25f && (maxV - minV) < 0.25f) {
                const int32_t x0 = static_cast<int32_t>(std::floor(minU * static_cast<float>(lenTex->width)));
                const int32_t x1 = static_cast<int32_t>(std::ceil(maxU * static_cast<float>(lenTex->width)));
                const int32_t y0 = static_cast<int32_t>(std::floor(minV * static_cast<float>(lenTex->height)));
                const int32_t y1 = static_cast<int32_t>(std::ceil(maxV * static_cast<float>(lenTex->height)));
                const int32_t stepX = std::max(1, (x1 - x0) / 8);
                const int32_t stepY = std::max(1, (y1 - y0) / 8);
                for (int32_t ty = y0; ty <= y1; ty += stepY) {
                    for (int32_t tx = x0; tx <= x1; tx += stepX) {
                        sampleLenCovTexel(tx, ty, maxLen, maxCov);
                    }
                }
            }
        };

        if (needGeometryRebuild) {
            const uint32_t vertexBase = static_cast<uint32_t>(pendingVertices_.size());
            const size_t vCount = prim.positions.size();
            const size_t sourceTris = !prim.indices.empty() ? (prim.indices.size() / 3u) : (vCount / 3u);
            pendingSourceTriangles_ += static_cast<uint32_t>(sourceTris);

            std::vector<uint32_t> sourceIndices;
            sourceIndices.reserve(sourceTris * 3u);
            for (size_t t = 0; t < sourceTris; ++t) {
                const uint32_t i0 = !prim.indices.empty() ? prim.indices[t * 3u + 0u] : static_cast<uint32_t>(t * 3u + 0u);
                const uint32_t i1 = !prim.indices.empty() ? prim.indices[t * 3u + 1u] : static_cast<uint32_t>(t * 3u + 1u);
                const uint32_t i2 = !prim.indices.empty() ? prim.indices[t * 3u + 2u] : static_cast<uint32_t>(t * 3u + 2u);
                if (i0 < vCount && i1 < vCount && i2 < vCount) {
                    sourceIndices.push_back(i0);
                    sourceIndices.push_back(i1);
                    sourceIndices.push_back(i2);
                }
            }

            // Optional high-density base-mesh proxy simplification using meshoptimizer (preserving UVs & normals).
            std::vector<uint32_t> activeIndices = sourceIndices;
            float achievedProxyError = 0.0f;
            bool proxyApplied = false;
            if (inst.enableProxySimplification && sourceTris > inst.proxyTargetTriangles && !sourceIndices.empty()) {
                const size_t targetIndexCount = size_t(std::max(inst.proxyTargetTriangles, 64u)) * 3u;
                std::vector<float> attrs(vCount * 5u, 0.0f);
                for (size_t i = 0; i < vCount; ++i) {
                    const float2 uv = (i < prim.texcoords0.size()) ? prim.texcoords0[i] : float2(0.0f, 0.0f);
                    const float3 n = (i < prim.normals.size())
                        ? safeNormalize3(prim.normals[i], float3(0.0f, 1.0f, 0.0f))
                        : float3(0.0f, 1.0f, 0.0f);
                    attrs[i * 5u + 0u] = uv.x;
                    attrs[i * 5u + 1u] = uv.y;
                    attrs[i * 5u + 2u] = n.x;
                    attrs[i * 5u + 3u] = n.y;
                    attrs[i * 5u + 4u] = n.z;
                }
                const float attrWeights[5] = {0.5f, 0.5f, 0.25f, 0.25f, 0.25f};
                std::vector<uint32_t> simplified(sourceIndices.size());
                float resultError = 0.0f;
                size_t newCount = meshopt_simplifyWithAttributes(
                    simplified.data(),
                    sourceIndices.data(),
                    sourceIndices.size(),
                    reinterpret_cast<const float*>(prim.positions.data()),
                    vCount,
                    sizeof(float3),
                    attrs.data(),
                    sizeof(float) * 5u,
                    attrWeights,
                    5u,
                    nullptr,
                    targetIndexCount,
                    std::clamp(inst.proxyMaxError, 1e-4f, 0.5f),
                    0u,
                    &resultError);
                // If attribute seams prevented reaching target, retry with geometric simplifier at gentle error.
                if (newCount > (targetIndexCount * 3u) / 2u) {
                    float geomError = 0.0f;
                    const size_t geomCount = meshopt_simplify(
                        simplified.data(),
                        sourceIndices.data(),
                        sourceIndices.size(),
                        reinterpret_cast<const float*>(prim.positions.data()),
                        vCount,
                        sizeof(float3),
                        targetIndexCount,
                        std::clamp(inst.proxyMaxError * 2.0f, 1e-4f, 0.5f),
                        0u,
                        &geomError);
                    if (geomCount >= 12u && geomCount < newCount) {
                        newCount = geomCount;
                        resultError = geomError;
                    }
                }
                if (newCount >= 12u && newCount < sourceIndices.size()) {
                    simplified.resize(newCount);
                    activeIndices = std::move(simplified);
                    achievedProxyError = std::isfinite(resultError) ? std::max(resultError, 0.0f) : 0.0f;
                    proxyApplied = true;
                }
            }

            float proxyBiasLocal = 0.0f;
            if (proxyApplied) {
                const float simplifyScale = meshopt_simplifyScale(
                    reinterpret_cast<const float*>(prim.positions.data()), vCount, sizeof(float3));
                const float clampedMaxErr = std::clamp(inst.proxyMaxError, 1e-4f, 0.5f);
                // Outward anti-penetration bias calibrated to achieved geometric chord sag (~1.45x achievedErr)
                // and bounded/scaled by proxyMaxError so convex chords clear opaqueDepth without eye-rim lift.
                const float effectiveErr = std::min(
                    std::max(achievedProxyError * 1.45f, clampedMaxErr * 0.03f),
                    clampedMaxErr);
                const float rawBias = effectiveErr * simplifyScale;
                proxyBiasLocal = std::min(rawBias, std::max(inst.furLength * 0.15f, 1e-5f));
                spdlog::info(
                    "[ShellFurProxy] id={} tris={}->{} scale={:.4f} maxErr={:.4f} achievedErr={:.5f} biasLocal={:.4f}m ({:.2f}mm)",
                    inst.id, sourceTris, activeIndices.size() / 3u, simplifyScale, clampedMaxErr,
                    achievedProxyError, proxyBiasLocal, proxyBiasLocal * 1000.0f);
            }
            instanceProxyBiasLocal_[inst.id] = proxyBiasLocal;

            const size_t proxyTris = activeIndices.size() / 3u;
            pendingProxyTriangles_ += static_cast<uint32_t>(proxyTris);

            const auto smoothNormals = computePositionWeldedSmoothNormals(
                prim.positions, prim.normals, activeIndices);
            pendingVertices_.reserve(pendingVertices_.size() + vCount);
            for (size_t i = 0; i < vCount; ++i) {
                ShellFurVertex v{};
                const float3& p = prim.positions[i];
                const float3 sn = (i < prim.normals.size())
                    ? safeNormalize3(prim.normals[i], smoothNormals[i])
                    : smoothNormals[i];
                const float3 sm = smoothNormals[i];
                const float2 uv = (i < prim.texcoords0.size()) ? prim.texcoords0[i] : float2(0.0f, 0.0f);
                float4 tan(1.0f, 0.0f, 0.0f, 1.0f);
                if (i < prim.tangents.size()) {
                    const float3 tDir = safeNormalize3(
                        float3(prim.tangents[i].x, prim.tangents[i].y, prim.tangents[i].z),
                        float3(1.0f, 0.0f, 0.0f));
                    tan = float4(tDir.x, tDir.y, tDir.z, prim.tangents[i].w >= 0.0f ? 1.0f : -1.0f);
                } else {
                    const float3 up = std::abs(sm.y) < 0.99f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
                    const float3 tDir = safeNormalize3(
                        cross3(up, sm),
                        float3(1.0f, 0.0f, 0.0f));
                    tan = float4(tDir.x, tDir.y, tDir.z, 1.0f);
                }
                v.positionLength[0] = p.x;
                v.positionLength[1] = p.y;
                v.positionLength[2] = p.z;
                v.positionLength[3] = 1.0f;
                v.shadingNormalU[0] = sn.x;
                v.shadingNormalU[1] = sn.y;
                v.shadingNormalU[2] = sn.z;
                v.shadingNormalU[3] = uv.x;
                v.smoothNormalV[0] = sm.x;
                v.smoothNormalV[1] = sm.y;
                v.smoothNormalV[2] = sm.z;
                v.smoothNormalV[3] = uv.y;
                v.tangent[0] = tan.x;
                v.tangent[1] = tan.y;
                v.tangent[2] = tan.z;
                v.tangent[3] = tan.w;
                pendingVertices_.push_back(v);
            }

            // Build normal-cone-coherent indexed spatial meshlets (<=64 unique vertices, <=64 triangles each).
            const size_t maxMeshlets = meshopt_buildMeshletsBound(
                activeIndices.size(), kShellFurClusterMaxVertices, kShellFurClusterMaxTriangles);
            std::vector<meshopt_Meshlet> meshlets(maxMeshlets);
            std::vector<uint32_t> mVerts(maxMeshlets * kShellFurClusterMaxVertices);
            std::vector<uint8_t> mTris(maxMeshlets * kShellFurClusterMaxTriangles * 3u);
            const size_t meshletCount = meshopt_buildMeshlets(
                meshlets.data(),
                mVerts.data(),
                mTris.data(),
                activeIndices.data(),
                activeIndices.size(),
                reinterpret_cast<const float*>(prim.positions.data()),
                vCount,
                sizeof(float3),
                kShellFurClusterMaxVertices,
                kShellFurClusterMaxTriangles,
                0.5f); // cone_weight = 0.5 produces tight normal cones for backface culling
            meshlets.resize(meshletCount);

            // Track meshlet-ordered triangles so Fin Edges inherit spatial & normal-cone locality.
            std::vector<uint32_t> meshletOrderedTris;
            meshletOrderedTris.reserve(activeIndices.size());
            std::vector<float3> clusterFaceNormals;
            clusterFaceNormals.reserve(kShellFurClusterMaxTriangles);

            for (const meshopt_Meshlet& ml : meshlets) {
                if (ml.vertex_count == 0u || ml.triangle_count == 0u) { continue; }
                uint32_t* const vPtr = mVerts.data() + ml.vertex_offset;
                uint8_t* const tPtr = mTris.data() + ml.triangle_offset;
                meshopt_optimizeMeshlet(vPtr, tPtr, ml.triangle_count, ml.vertex_count);

                const uint32_t firstMeshVert = static_cast<uint32_t>(pendingMeshletVertices_.size());
                const uint32_t firstMeshTri = static_cast<uint32_t>(pendingMeshletTriangles_.size());

                float3 cmin(std::numeric_limits<float>::max());
                float3 cmax(std::numeric_limits<float>::lowest());
                for (uint32_t vi = 0; vi < ml.vertex_count; ++vi) {
                    const uint32_t localIdx = vPtr[vi];
                    pendingMeshletVertices_.push_back(vertexBase + localIdx);
                    const float3& pp = prim.positions[localIdx];
                    cmin.x = std::min(cmin.x, pp.x); cmin.y = std::min(cmin.y, pp.y); cmin.z = std::min(cmin.z, pp.z);
                    cmax.x = std::max(cmax.x, pp.x); cmax.y = std::max(cmax.y, pp.y); cmax.z = std::max(cmax.z, pp.z);
                }
                const float3 center(0.5f * (cmin.x + cmax.x), 0.5f * (cmin.y + cmax.y), 0.5f * (cmin.z + cmax.z));
                float maxDistSq = 0.0f;
                for (uint32_t vi = 0; vi < ml.vertex_count; ++vi) {
                    const float3& pp = prim.positions[vPtr[vi]];
                    const float dx = pp.x - center.x;
                    const float dy = pp.y - center.y;
                    const float dz = pp.z - center.z;
                    maxDistSq = std::max(maxDistSq, dx * dx + dy * dy + dz * dz);
                }

                clusterFaceNormals.clear();
                float clusterMaxLen = (lenTex != nullptr && !prim.texcoords0.empty()) ? 0.0f : 1.0f;
                float clusterMaxCov = (lenTex != nullptr && !prim.texcoords0.empty()) ? 0.0f : 1.0f;
                for (uint32_t ti = 0; ti < ml.triangle_count; ++ti) {
                    const uint8_t l0 = tPtr[ti * 3u + 0u];
                    const uint8_t l1 = tPtr[ti * 3u + 1u];
                    const uint8_t l2 = tPtr[ti * 3u + 2u];
                    const uint32_t packed = uint32_t(l0) | (uint32_t(l1) << 8u) | (uint32_t(l2) << 16u);
                    pendingMeshletTriangles_.push_back(packed);

                    const uint32_t g0 = vPtr[l0];
                    const uint32_t g1 = vPtr[l1];
                    const uint32_t g2 = vPtr[l2];
                    meshletOrderedTris.push_back(g0);
                    meshletOrderedTris.push_back(g1);
                    meshletOrderedTris.push_back(g2);

                    if (lenTex != nullptr && g0 < prim.texcoords0.size() &&
                        g1 < prim.texcoords0.size() && g2 < prim.texcoords0.size()) {
                        accumulateTriangleLenCov(
                            prim.texcoords0[g0], prim.texcoords0[g1], prim.texcoords0[g2],
                            clusterMaxLen, clusterMaxCov);
                    }

                    const float3& p0 = prim.positions[g0];
                    const float3& p1 = prim.positions[g1];
                    const float3& p2 = prim.positions[g2];
                    const float3 rawN = cross3(
                        float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z),
                        float3(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z));
                    const float rawLenSq = rawN.x * rawN.x + rawN.y * rawN.y + rawN.z * rawN.z;
                    if (rawLenSq > 1e-14f && std::isfinite(rawLenSq)) {
                        const float invLen = 1.0f / std::sqrt(rawLenSq);
                        clusterFaceNormals.emplace_back(rawN.x * invLen, rawN.y * invLen, rawN.z * invLen);
                    }
                }

                ShellFurCluster cluster{};
                cluster.localBoundingSphere[0] = center.x;
                cluster.localBoundingSphere[1] = center.y;
                cluster.localBoundingSphere[2] = center.z;
                cluster.localBoundingSphere[3] = std::sqrt(maxDistSq);
                computeNormalCone(clusterFaceNormals, cluster.normalCone);
                cluster.ranges[0] = firstMeshVert;
                cluster.ranges[1] = ml.vertex_count;
                cluster.ranges[2] = firstMeshTri;
                cluster.ranges[3] = ml.triangle_count;
                cluster.meta[0] = gpuInstanceIndex;
                cluster.meta[1] = packLenCov(clusterMaxLen, clusterMaxCov);
                pendingClusters_.push_back(cluster);
                ++instanceClusterCount;
            }
            runningClusterOffset += instanceClusterCount;

            // Build position-welded deduplicated Silhouette Fin Edges + 16-edge spatial Fin Clusters with Normal Cones.
            float3 meshMin = prim.positions[0];
            float3 meshMax = prim.positions[0];
            for (const auto& p : prim.positions) {
                meshMin.x = std::min(meshMin.x, p.x); meshMin.y = std::min(meshMin.y, p.y); meshMin.z = std::min(meshMin.z, p.z);
                meshMax.x = std::max(meshMax.x, p.x); meshMax.y = std::max(meshMax.y, p.y); meshMax.z = std::max(meshMax.z, p.z);
            }
            const float meshDiag = length3(float3(meshMax.x - meshMin.x, meshMax.y - meshMin.y, meshMax.z - meshMin.z));
            const float invEdgeCell = 1.0f / std::max(meshDiag * 1e-4f, 1e-5f);
            auto quantPos = [invEdgeCell](const float3& p) -> QuantizedPositionKey {
                return {
                    static_cast<int64_t>(std::llround(static_cast<double>(p.x) * invEdgeCell)),
                    static_cast<int64_t>(std::llround(static_cast<double>(p.y) * invEdgeCell)),
                    static_cast<int64_t>(std::llround(static_cast<double>(p.z) * invEdgeCell)),
                };
            };

            const size_t firstFinEdgeGlobal = pendingFinEdges_.size();
            const size_t orderedTriCount = meshletOrderedTris.size() / 3u;
            std::unordered_map<QuantizedEdgeKey, size_t, QuantizedEdgeKeyHash> edgeMap;
            edgeMap.reserve(orderedTriCount * 2u);
            for (size_t t = 0; t < orderedTriCount; ++t) {
                const uint32_t triIdx[3] = {
                    meshletOrderedTris[t * 3u + 0u],
                    meshletOrderedTris[t * 3u + 1u],
                    meshletOrderedTris[t * 3u + 2u],
                };
                if (triIdx[0] >= vCount || triIdx[1] >= vCount || triIdx[2] >= vCount) { continue; }
                const float3& p0 = prim.positions[triIdx[0]];
                const float3& p1 = prim.positions[triIdx[1]];
                const float3& p2 = prim.positions[triIdx[2]];
                const float3 faceN = safeNormalize3(
                    cross3(float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z),
                           float3(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z)),
                    float3(0.0f, 1.0f, 0.0f));

                const uint32_t edgePairs[3][2] = {{triIdx[0], triIdx[1]}, {triIdx[1], triIdx[2]}, {triIdx[2], triIdx[0]}};
                for (int e = 0; e < 3; ++e) {
                    const uint32_t ea = edgePairs[e][0];
                    const uint32_t eb = edgePairs[e][1];
                    const float3& pa = prim.positions[ea];
                    const float3& pb = prim.positions[eb];
                    const float eLen = length3(float3(pb.x - pa.x, pb.y - pa.y, pb.z - pa.z));
                    if (eLen <= 1e-6f) { continue; }
                    QuantizedPositionKey qa = quantPos(pa);
                    QuantizedPositionKey qb = quantPos(pb);
                    if (qb < qa) { std::swap(qa, qb); }
                    const QuantizedEdgeKey key{qa, qb};
                    const auto [it, inserted] = edgeMap.emplace(key, pendingFinEdges_.size());
                    if (inserted) {
                        ShellFurFinEdge fe{};
                        fe.vertexInstanceFlags[0] = vertexBase + ea;
                        fe.vertexInstanceFlags[1] = vertexBase + eb;
                        fe.vertexInstanceFlags[2] = gpuInstanceIndex;
                        fe.vertexInstanceFlags[3] = kShellFurFinEdgeFlagBoundary;
                        fe.faceNormal0Length[0] = faceN.x;
                        fe.faceNormal0Length[1] = faceN.y;
                        fe.faceNormal0Length[2] = faceN.z;
                        fe.faceNormal0Length[3] = eLen;
                        fe.faceNormal1Coord[0] = faceN.x;
                        fe.faceNormal1Coord[1] = faceN.y;
                        fe.faceNormal1Coord[2] = faceN.z;
                        fe.faceNormal1Coord[3] = static_cast<float>((pendingFinEdges_.size() * 37u) & 255u) / 255.0f;
                        pendingFinEdges_.push_back(fe);
                    } else {
                        ShellFurFinEdge& existing = pendingFinEdges_[it->second];
                        existing.faceNormal1Coord[0] = faceN.x;
                        existing.faceNormal1Coord[1] = faceN.y;
                        existing.faceNormal1Coord[2] = faceN.z;
                        existing.vertexInstanceFlags[3] &= ~kShellFurFinEdgeFlagBoundary;
                    }
                }
            }

            const size_t instanceFinEdges = pendingFinEdges_.size() - firstFinEdgeGlobal;
            std::vector<float3> finClusterNormals;
            finClusterNormals.reserve(kShellFurFinClusterMaxEdges * 2u);
            for (size_t eStart = 0; eStart < instanceFinEdges; eStart += kShellFurFinClusterMaxEdges) {
                const uint32_t eCount = static_cast<uint32_t>(
                    std::min<size_t>(kShellFurFinClusterMaxEdges, instanceFinEdges - eStart));
                const uint32_t firstEdge = static_cast<uint32_t>(firstFinEdgeGlobal + eStart);
                float3 fmin(std::numeric_limits<float>::max());
                float3 fmax(std::numeric_limits<float>::lowest());
                finClusterNormals.clear();
                float finMaxLen = (lenTex != nullptr && !prim.texcoords0.empty()) ? 0.0f : 1.0f;
                float finMaxCov = (lenTex != nullptr && !prim.texcoords0.empty()) ? 0.0f : 1.0f;
                for (uint32_t k = 0; k < eCount; ++k) {
                    const auto& fe = pendingFinEdges_[firstEdge + k];
                    const auto& va = pendingVertices_[fe.vertexInstanceFlags[0]];
                    const auto& vb = pendingVertices_[fe.vertexInstanceFlags[1]];
                    fmin.x = std::min({fmin.x, va.positionLength[0], vb.positionLength[0]});
                    fmin.y = std::min({fmin.y, va.positionLength[1], vb.positionLength[1]});
                    fmin.z = std::min({fmin.z, va.positionLength[2], vb.positionLength[2]});
                    fmax.x = std::max({fmax.x, va.positionLength[0], vb.positionLength[0]});
                    fmax.y = std::max({fmax.y, va.positionLength[1], vb.positionLength[1]});
                    fmax.z = std::max({fmax.z, va.positionLength[2], vb.positionLength[2]});
                    finClusterNormals.emplace_back(fe.faceNormal0Length[0], fe.faceNormal0Length[1], fe.faceNormal0Length[2]);
                    finClusterNormals.emplace_back(fe.faceNormal1Coord[0], fe.faceNormal1Coord[1], fe.faceNormal1Coord[2]);
                    if (lenTex != nullptr) {
                        const float2 uva(va.shadingNormalU[3], va.smoothNormalV[3]);
                        const float2 uvb(vb.shadingNormalU[3], vb.smoothNormalV[3]);
                        sampleLenCovUV(uva, finMaxLen, finMaxCov);
                        sampleLenCovUV(uvb, finMaxLen, finMaxCov);
                        sampleLenCovUV(float2(0.5f * (uva.x + uvb.x), 0.5f * (uva.y + uvb.y)), finMaxLen, finMaxCov);
                    }
                }
                const float3 fc(0.5f * (fmin.x + fmax.x), 0.5f * (fmin.y + fmax.y), 0.5f * (fmin.z + fmax.z));
                float fMaxDistSq = 0.0f;
                for (uint32_t k = 0; k < eCount; ++k) {
                    const auto& fe = pendingFinEdges_[firstEdge + k];
                    for (uint32_t ep = 0; ep < 2u; ++ep) {
                        const auto& vv = pendingVertices_[fe.vertexInstanceFlags[ep]];
                        const float dx = vv.positionLength[0] - fc.x;
                        const float dy = vv.positionLength[1] - fc.y;
                        const float dz = vv.positionLength[2] - fc.z;
                        fMaxDistSq = std::max(fMaxDistSq, dx * dx + dy * dy + dz * dz);
                    }
                }
                ShellFurFinCluster fcluster{};
                fcluster.localBoundingSphere[0] = fc.x;
                fcluster.localBoundingSphere[1] = fc.y;
                fcluster.localBoundingSphere[2] = fc.z;
                fcluster.localBoundingSphere[3] = std::sqrt(fMaxDistSq);
                computeNormalCone(finClusterNormals, fcluster.normalCone);
                fcluster.ranges[0] = firstEdge;
                fcluster.ranges[1] = eCount;
                fcluster.ranges[2] = gpuInstanceIndex;
                fcluster.ranges[3] = packLenCov(finMaxLen, finMaxCov);
                pendingFinClusters_.push_back(fcluster);
            }
        } else {
            instanceClusterCount = snapshot_.clusterCount;
            runningClusterOffset += instanceClusterCount;
        }

        // Advance per-instance 4-substep damped-spring inertial lag + multi-harmonic gusting wind ODE.
        const float4x4 worldMat = node.worldMatrix;
        const float3 currOrigin(worldMat.a03, worldMat.a13, worldMat.a23);
        const float3 currBasisX = safeNormalize3(float3(worldMat.a00, worldMat.a10, worldMat.a20), float3(1.0f, 0.0f, 0.0f));
        const float3 currBasisY = safeNormalize3(float3(worldMat.a01, worldMat.a11, worldMat.a21), float3(0.0f, 1.0f, 0.0f));
        const float3 windDir = safeNormalize3(inst.windDirection, float3(1.0f, 0.08f, 0.35f));

        ShellFurDynamicsState& dyn = dynamicsStates_[inst.id];
        float4x4 prevWorldMat = worldMat;
        float3 prevForce = inst.gravity;
        float3 currentForce = inst.gravity;
        if (!dyn.initialized) {
            dyn.initialized = true;
            dyn.prevWorldMatrix = worldMat;
            dyn.prevWorldOrigin = currOrigin;
            dyn.prevWorldBasisX = currBasisX;
            dyn.prevWorldBasisY = currBasisY;
            dyn.prevVelocity = float3(0.0f, 0.0f, 0.0f);
            dyn.springOffset = float3(0.0f, 0.0f, 0.0f);
            dyn.springVelocity = float3(0.0f, 0.0f, 0.0f);
            dyn.prevTotalForce = inst.gravity;
            dyn.currTotalForce = inst.gravity;
            currentForce = inst.gravity;
            prevForce = inst.gravity;
        } else {
            prevWorldMat = dyn.prevWorldMatrix;
            prevForce = dyn.currTotalForce;
            const float dt = std::clamp(static_cast<float>(timeSeconds - previousTimeSeconds_), 1.0f / 240.0f, 1.0f / 20.0f);
            const float3 vel(
                (currOrigin.x - dyn.prevWorldOrigin.x) / dt,
                (currOrigin.y - dyn.prevWorldOrigin.y) / dt,
                (currOrigin.z - dyn.prevWorldOrigin.z) / dt);
            float3 linearAccel(
                (vel.x - dyn.prevVelocity.x) / dt,
                (vel.y - dyn.prevVelocity.y) / dt,
                (vel.z - dyn.prevVelocity.z) / dt);
            // Clamp extreme single-frame teleport / hard-stop accelerations (~3.5G) for physical stability.
            constexpr float kMaxLinearAccel = 35.0f;
            const float linAccelMag = length3(linearAccel);
            if (linAccelMag > kMaxLinearAccel) {
                const float s = kMaxLinearAccel / linAccelMag;
                linearAccel.x *= s; linearAccel.y *= s; linearAccel.z *= s;
            }
            const float3 rotVelX(
                (currBasisX.x - dyn.prevWorldBasisX.x) / dt,
                (currBasisX.y - dyn.prevWorldBasisX.y) / dt,
                (currBasisX.z - dyn.prevWorldBasisX.z) / dt);
            const float3 rotVelY(
                (currBasisY.x - dyn.prevWorldBasisY.x) / dt,
                (currBasisY.y - dyn.prevWorldBasisY.y) / dt,
                (currBasisY.z - dyn.prevWorldBasisY.z) / dt);

            const float t = static_cast<float>(timeSeconds);
            const float freq = std::max(inst.windFrequency, 0.0f);
            const float gust = 1.0f +
                0.55f * std::sin(t * freq * 1.37f) +
                0.30f * std::sin(t * freq * 2.91f + 1.1f);
            const float3 sideDir = safeNormalize3(cross3(windDir, float3(0.0f, 1.0f, 0.0f)), float3(0.0f, 0.0f, 1.0f));
            const float lateralGust = std::cos(t * freq * 1.93f + 0.4f) * inst.windTurbulence * 0.35f;
            const float3 windTarget(
                windDir.x * (inst.windStrength * gust) + sideDir.x * (inst.windStrength * lateralGust),
                windDir.y * (inst.windStrength * gust) + sideDir.y * (inst.windStrength * lateralGust),
                windDir.z * (inst.windStrength * gust) + sideDir.z * (inst.windStrength * lateralGust));

            const float kStiff = std::clamp(inst.stiffness, 1.0f, 500.0f);
            const float cDamp = std::clamp(inst.damping, 0.0f, 100.0f);
            const float inertia = std::clamp(inst.inertiaScale, 0.0f, 10.0f);
            // Scale rigid-body acceleration into physical tip-lag acceleration; windTarget has equilibrium displacement = windTarget.
            const float3 extAccel(
                (-linearAccel.x * 0.08f - (rotVelX.x + rotVelY.x) * 0.15f) * inertia + windTarget.x * kStiff,
                (-linearAccel.y * 0.08f - (rotVelX.y + rotVelY.y) * 0.15f) * inertia + windTarget.y * kStiff,
                (-linearAccel.z * 0.08f - (rotVelX.z + rotVelY.z) * 0.15f) * inertia + windTarget.z * kStiff);

            float3 x = dyn.springOffset;
            float3 v = dyn.springVelocity;
            constexpr int kSubsteps = 4;
            const float subDt = dt / float(kSubsteps);
            for (int s = 0; s < kSubsteps; ++s) {
                const float3 aSpring(
                    extAccel.x - kStiff * x.x - cDamp * v.x,
                    extAccel.y - kStiff * x.y - cDamp * v.y,
                    extAccel.z - kStiff * x.z - cDamp * v.z);
                v.x += aSpring.x * subDt;
                v.y += aSpring.y * subDt;
                v.z += aSpring.z * subDt;
                x.x += v.x * subDt;
                x.y += v.y * subDt;
                x.z += v.z * subDt;
            }

            const float maxDisp = std::max(inst.maxDisplacement * inst.furLength, 1e-4f);
            const float dispLen = length3(x);
            if (dispLen > maxDisp) {
                const float scale = maxDisp / dispLen;
                x.x *= scale; x.y *= scale; x.z *= scale;
                const float3 dir(x.x / maxDisp, x.y / maxDisp, x.z / maxDisp);
                const float vOut = v.x * dir.x + v.y * dir.y + v.z * dir.z;
                if (vOut > 0.0f) {
                    v.x -= dir.x * vOut;
                    v.y -= dir.y * vOut;
                    v.z -= dir.z * vOut;
                }
            }

            dyn.prevWorldMatrix = worldMat;
            dyn.prevWorldOrigin = currOrigin;
            dyn.prevWorldBasisX = currBasisX;
            dyn.prevWorldBasisY = currBasisY;
            dyn.prevVelocity = vel;
            dyn.springOffset = x;
            dyn.springVelocity = v;
            dyn.prevTotalForce = prevForce;
            currentForce = float3(inst.gravity.x + x.x, inst.gravity.y + x.y, inst.gravity.z + x.z);
            dyn.currTotalForce = currentForce;
        }

        ShellFurInstanceGPU gpu{};
        storeMatrixRows(worldMat, gpu.worldRow0, gpu.worldRow1, gpu.worldRow2, gpu.worldRow3);
        storeMatrixRows(prevWorldMat, gpu.prevWorldRow0, gpu.prevWorldRow1, gpu.prevWorldRow2, gpu.prevWorldRow3);

        gpu.shellParams0[0] = inst.furLength;
        gpu.shellParams0[1] = inst.shellDistributionPower;
        gpu.shellParams0[2] = inst.strandDensity;
        gpu.shellParams0[3] = inst.strandRadius;

        gpu.shellParams1[0] = inst.taperPower;
        gpu.shellParams1[1] = inst.clumpScale;
        gpu.shellParams1[2] = inst.clumpStrength;
        gpu.shellParams1[3] = inst.curlAmplitude;

        gpu.shellParams2[0] = inst.curlFrequency;
        gpu.shellParams2[1] = inst.combStrength;
        gpu.shellParams2[2] = inst.microParallaxSteps;
        gpu.shellParams2[3] = inst.windStrength;

        const float3 combDir = safeNormalize3(inst.combDirection, float3(0.0f, -1.0f, 0.0f));
        gpu.combDirWindFreq[0] = combDir.x;
        gpu.combDirWindFreq[1] = combDir.y;
        gpu.combDirWindFreq[2] = combDir.z;
        gpu.combDirWindFreq[3] = inst.windFrequency;

        gpu.gravityTime[0] = currentForce.x;
        gpu.gravityTime[1] = currentForce.y;
        gpu.gravityTime[2] = currentForce.z;
        gpu.gravityTime[3] = static_cast<float>(timeSeconds);

        gpu.prevForcePrevTime[0] = prevForce.x;
        gpu.prevForcePrevTime[1] = prevForce.y;
        gpu.prevForcePrevTime[2] = prevForce.z;
        gpu.prevForcePrevTime[3] = static_cast<float>(previousTimeSeconds_);

        gpu.windDirTurbulence[0] = windDir.x;
        gpu.windDirTurbulence[1] = windDir.y;
        gpu.windDirTurbulence[2] = windDir.z;
        gpu.windDirTurbulence[3] = inst.windTurbulence;

        gpu.finLodParams[0] = inst.enableFins ? inst.finOpacity : 0.0f;
        gpu.finLodParams[1] = inst.finGrazingThreshold;
        gpu.finLodParams[2] = inst.lodFullScreenPixels;
        gpu.finLodParams[3] = inst.lodCullScreenPixels;

        gpu.rootColorCurve[0] = inst.rootColor.x;
        gpu.rootColorCurve[1] = inst.rootColor.y;
        gpu.rootColorCurve[2] = inst.rootColor.z;
        gpu.rootColorCurve[3] = inst.colorCurve;

        gpu.tipColorVariation[0] = inst.tipColor.x;
        gpu.tipColorVariation[1] = inst.tipColor.y;
        gpu.tipColorVariation[2] = inst.tipColor.z;
        gpu.tipColorVariation[3] = inst.colorVariation;

        gpu.shadingParams0[0] = inst.roughness;
        gpu.shadingParams0[1] = inst.azimuthalRoughness;
        gpu.shadingParams0[2] = inst.aoRoot;
        gpu.shadingParams0[3] = inst.aoPower;

        gpu.shadingParams1[0] = inst.selfShadowDensity;
        gpu.shadingParams1[1] = inst.backscatterStrength;
        gpu.shadingParams1[2] = inst.colorMapStrength;
        gpu.shadingParams1[3] = inst.maxDisplacement;

        gpu.guardFilterParams[0] = std::clamp(inst.guardHairStrength, 0.0f, 1.0f);
        gpu.guardFilterParams[1] = std::clamp(inst.guardHairDensityRatio, 0.15f, 0.85f);
        gpu.guardFilterParams[2] = std::clamp(inst.guardHairTipBoost, 0.0f, 1.0f);
        gpu.guardFilterParams[3] = std::clamp(inst.uvFilterStrength, 0.0f, 2.0f);

        uint32_t texFlags = 0u;
        if (lenSlot != kShellFurInvalidTextureSlot) { texFlags |= kShellFurTexFlagLengthDensity; }
        if (combSlot != kShellFurInvalidTextureSlot) { texFlags |= kShellFurTexFlagCombFlow; }
        if (colorSlot != kShellFurInvalidTextureSlot) { texFlags |= kShellFurTexFlagColorTint; }

        const uint32_t clampedShells = std::clamp(inst.shellCount, 1u, kShellFurMaxShellCount);
        gpu.modeFlags[0] = clampedShells;
        gpu.modeFlags[1] = static_cast<uint32_t>(inst.renderMode);
        gpu.modeFlags[2] = static_cast<uint32_t>(inst.shadingModel);
        gpu.modeFlags[3] = 1u;

        gpu.ranges[0] = clusterOffset;
        gpu.ranges[1] = instanceClusterCount;
        gpu.ranges[2] = inst.id;
        float proxyBiasWorld = 0.0f;
        if (const auto bit = instanceProxyBiasLocal_.find(inst.id); bit != instanceProxyBiasLocal_.end() && bit->second > 0.0f) {
            const float sx = length3(float3(worldMat.a00, worldMat.a10, worldMat.a20));
            const float sy = length3(float3(worldMat.a01, worldMat.a11, worldMat.a21));
            const float sz = length3(float3(worldMat.a02, worldMat.a12, worldMat.a22));
            const float worldScale = std::max({sx, sy, sz, 1e-4f});
            proxyBiasWorld = bit->second * worldScale;
        }
        gpu.ranges[3] = std::bit_cast<uint32_t>(proxyBiasWorld);

        gpu.textureSlots[0] = lenSlot;
        gpu.textureSlots[1] = combSlot;
        gpu.textureSlots[2] = colorSlot;
        gpu.textureSlots[3] = texFlags;

        pendingInstances_.push_back(gpu);
        maxShells = std::max(maxShells, clampedShells);
        ++gpuInstanceIndex;
    }

    snapshot_.usingAutoFallback = usingFallback;
    snapshot_.maxShellCount = maxShells;
    snapshot_.instanceCount = static_cast<uint32_t>(pendingInstances_.size());

    if (needGeometryRebuild) {
        snapshot_.vertexCount = static_cast<uint32_t>(pendingVertices_.size());
        snapshot_.meshletVertexCount = static_cast<uint32_t>(pendingMeshletVertices_.size());
        snapshot_.meshletTriangleCount = static_cast<uint32_t>(pendingMeshletTriangles_.size());
        snapshot_.sourceTriangleCount = pendingSourceTriangles_;
        snapshot_.proxyTriangleCount = pendingProxyTriangles_;
        snapshot_.clusterCount = static_cast<uint32_t>(pendingClusters_.size());
        snapshot_.finEdgeCount = static_cast<uint32_t>(pendingFinEdges_.size());
        snapshot_.finClusterCount = static_cast<uint32_t>(pendingFinClusters_.size());
        pendingGeometryUpload_ = !pendingClusters_.empty();
        ++snapshot_.geometryRevision;
        hasBuiltGeometry_ = true;
        geometryOverrideDirty_ = false;
    }
    pendingInstanceUpload_ = !pendingInstances_.empty();
    ++snapshot_.revision;
    previousTimeSeconds_ = timeSeconds;
    log.clear();
    return {};
}

Result<> ShellFurSubsystem::beginFrame(
    const RenderSubsystemFrameContext& context,
    RenderChangeBits& changes,
    std::string& log)
{
    const scene::Scene* scene = world_ != nullptr ? world_->scene() : nullptr;
    const uint64_t sceneIdentity = world_ != nullptr ? world_->sceneRevision() : 0u;

    if (scene == nullptr || (scene->shellFurInstances().empty() && !overrideConfig_.autoAttachPrimaryMesh)) {
        if (snapshot_.valid()) {
            clearSnapshot(&context.host);
            changes = changes | RenderChangeBits::Geometry;
        }
        observedScene_ = scene;
        observedSceneIdentity_ = sceneIdentity;
        observedShellFurRevision_ = 0;
        observedShellFurGeometryRevision_ = 0;
        observedTransformRevision_ = 0;
        hasBuiltGeometry_ = false;
        overrideDirty_ = false;
        return {};
    }

    const bool sceneChanged = (scene != observedScene_) || (sceneIdentity != observedSceneIdentity_);
    if (sceneChanged) {
        clearSnapshot(&context.host);
        dynamicsStates_.clear();
        hasBuiltGeometry_ = false;
    }

    const bool anyWind = overrideConfig_.defaults.windStrength > 0.0f ||
        std::ranges::any_of(scene->shellFurInstances(), [](const auto& f) { return f.visible && f.windStrength > 0.0f; });
    const bool anyActiveSpring = std::ranges::any_of(dynamicsStates_, [](const auto& kv) {
        const auto& s = kv.second;
        return s.initialized && (length3(s.springOffset) > 1e-5f || length3(s.springVelocity) > 1e-5f ||
            length3(s.prevVelocity) > 1e-5f);
    });

    const bool needsUpdate =
        sceneChanged ||
        !hasBuiltGeometry_ ||
        overrideDirty_ ||
        observedShellFurRevision_ != scene->shellFurRevision() ||
        observedShellFurGeometryRevision_ != scene->shellFurGeometryRevision() ||
        observedTransformRevision_ != scene->geometryTransformRevision() ||
        anyWind ||
        anyActiveSpring;

    if (needsUpdate) {
        const double timeSeconds = static_cast<double>(frameCounter_) * (1.0 / 60.0);
        if (auto r = rebuildFromScene(*scene, timeSeconds, log); !r) {
            return r;
        }
        observedScene_ = scene;
        observedSceneIdentity_ = sceneIdentity;
        observedShellFurRevision_ = scene->shellFurRevision();
        observedShellFurGeometryRevision_ = scene->shellFurGeometryRevision();
        observedTransformRevision_ = scene->geometryTransformRevision();
        overrideDirty_ = false;
        changes = changes | RenderChangeBits::Geometry;
    }
    ++frameCounter_;
    return {};
}

Result<> ShellFurSubsystem::recordPreGraph(const RenderSubsystemFrameContext& context, std::string& log)
{
    if (device_ == nullptr || context.commandBuffer == nullptr) {
        return {};
    }
    if (!pendingGeometryUpload_ && !pendingInstanceUpload_ && !pendingTextureUpload_) {
        return {};
    }
    CommandBuffer& commands = *context.commandBuffer;
    bool wroteTransfer = false;

    auto ensureAndUpload = [&](std::shared_ptr<Buffer>& buf, const void* data, uint64_t bytes, const char* label) -> Result<> {
        if (bytes == 0u || data == nullptr) {
            return {};
        }
        if (!buf || buf->desc().size < bytes) {
            if (buf) {
                context.host.retire(buf);
            }
            const uint64_t allocBytes = std::max<uint64_t>(bytes, 256u);
            auto res = device_->createBuffer(BufferDesc{
                .size = allocBytes,
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!res || !*res) {
                log = std::string("ShellFurSubsystem failed to allocate ") + label;
                lastLog_ = log;
                return makeError(res ? Error::Failure : res.error());
            }
            buf = std::shared_ptr<Buffer>(std::move(*res));
        }
        if (auto r = stageAndCopyBuffer(*device_, commands, buf.get(), 0u, data, bytes, wroteTransfer); !r) {
            log = std::string("ShellFurSubsystem failed to upload ") + label;
            lastLog_ = log;
            return r;
        }
        return {};
    };

    if (pendingGeometryUpload_) {
        if (auto r = ensureAndUpload(snapshot_.verticesBuffer, pendingVertices_.data(),
                                     pendingVertices_.size() * sizeof(ShellFurVertex), "verticesBuffer"); !r) {
            return r;
        }
        if (auto r = ensureAndUpload(snapshot_.meshletVerticesBuffer, pendingMeshletVertices_.data(),
                                     pendingMeshletVertices_.size() * sizeof(uint32_t), "meshletVerticesBuffer"); !r) {
            return r;
        }
        if (auto r = ensureAndUpload(snapshot_.meshletTrianglesBuffer, pendingMeshletTriangles_.data(),
                                     pendingMeshletTriangles_.size() * sizeof(uint32_t), "meshletTrianglesBuffer"); !r) {
            return r;
        }
        if (auto r = ensureAndUpload(snapshot_.clustersBuffer, pendingClusters_.data(),
                                     pendingClusters_.size() * sizeof(ShellFurCluster), "clustersBuffer"); !r) {
            return r;
        }
        if (!pendingFinEdges_.empty()) {
            if (auto r = ensureAndUpload(snapshot_.finEdgesBuffer, pendingFinEdges_.data(),
                                         pendingFinEdges_.size() * sizeof(ShellFurFinEdge), "finEdgesBuffer"); !r) {
                return r;
            }
        }
        if (!pendingFinClusters_.empty()) {
            if (auto r = ensureAndUpload(snapshot_.finClustersBuffer, pendingFinClusters_.data(),
                                         pendingFinClusters_.size() * sizeof(ShellFurFinCluster), "finClustersBuffer"); !r) {
                return r;
            }
        }
        if (!snapshot_.gpuStatsBuffer) {
            auto statsRes = device_->createBuffer(BufferDesc{
                .size = sizeof(ShellFurGPUStats),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!statsRes || !*statsRes) {
                log = "ShellFurSubsystem failed to allocate gpuStatsBuffer";
                lastLog_ = log;
                return makeError(statsRes ? Error::Failure : statsRes.error());
            }
            snapshot_.gpuStatsBuffer = std::shared_ptr<Buffer>(std::move(*statsRes));
        }
        if (!snapshot_.gpuStatsReadbackBuffer) {
            auto rbRes = device_->createBuffer(BufferDesc{
                .size = sizeof(ShellFurGPUStats),
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
            });
            if (!rbRes || !*rbRes) {
                log = "ShellFurSubsystem failed to allocate gpuStatsReadbackBuffer";
                lastLog_ = log;
                return makeError(rbRes ? Error::Failure : rbRes.error());
            }
            snapshot_.gpuStatsReadbackBuffer = std::shared_ptr<Buffer>(std::move(*rbRes));
        }
        pendingVertices_.clear();
        pendingMeshletVertices_.clear();
        pendingMeshletTriangles_.clear();
        pendingClusters_.clear();
        pendingFinEdges_.clear();
        pendingFinClusters_.clear();
        pendingGeometryUpload_ = false;
    }

    if (pendingInstanceUpload_) {
        if (auto r = ensureAndUpload(snapshot_.instancesBuffer, pendingInstances_.data(),
                                     pendingInstances_.size() * sizeof(ShellFurInstanceGPU), "instancesBuffer"); !r) {
            return r;
        }
        pendingInstances_.clear();
        pendingInstanceUpload_ = false;
    }

    if (pendingTextureUpload_ || snapshot_.textureViews.size() != activeTextureKeys_.size()) {
        std::vector<std::shared_ptr<Texture>> activeTextures;
        std::vector<std::shared_ptr<TextureView>> activeViews;
        activeTextures.reserve(activeTextureKeys_.size());
        activeViews.reserve(activeTextureKeys_.size());

        for (const std::string& key : activeTextureKeys_) {
            auto it = textureCache_.find(key);
            if (it == textureCache_.end()) {
                log = "ShellFurSubsystem missing cached texture entry for key: " + key;
                lastLog_ = log;
                return makeError(Error::Failure);
            }
            CachedFurTexture& entry = it->second;
            if (entry.needsUpload) {
                if (entry.texture) { context.host.retire(entry.texture); }
                if (entry.view) { context.host.retire(entry.view); }
                const Format fmt = entry.srgb ? Format::RGBA8sRGB : Format::RGBA8Unorm;
                auto texRes = device_->createTexture(TextureDesc{
                    .type = TextureType::Texture2D,
                    .usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
                    .format = fmt,
                    .width = entry.width,
                    .height = entry.height,
                    .depth = 1u,
                    .mipCount = 1u,
                    .layerCount = 1u,
                    .memoryLocation = MemoryLocation::Device,
                });
                if (!texRes || !*texRes) {
                    log = "ShellFurSubsystem failed to create fur texture: " + key;
                    lastLog_ = log;
                    return makeError(texRes ? Error::Failure : texRes.error());
                }
                entry.texture = std::shared_ptr<Texture>(std::move(*texRes));

                auto viewRes = device_->createTextureView(*entry.texture, TextureViewDesc{
                    .format = fmt,
                    .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = 1u},
                });
                if (!viewRes || !*viewRes) {
                    log = "ShellFurSubsystem failed to create fur texture view: " + key;
                    lastLog_ = log;
                    return makeError(viewRes ? Error::Failure : viewRes.error());
                }
                entry.view = std::shared_ptr<TextureView>(std::move(*viewRes));

                const uint64_t uploadBytes = static_cast<uint64_t>(entry.pendingRgba8.size());
                auto stagingRes = device_->createBuffer(BufferDesc{
                    .size = uploadBytes,
                    .usage = BufferUsageBits::TransferSource,
                    .memoryLocation = MemoryLocation::HostUpload,
                });
                if (!stagingRes || !*stagingRes) {
                    log = "ShellFurSubsystem failed to allocate texture staging buffer";
                    lastLog_ = log;
                    return makeError(stagingRes ? Error::Failure : stagingRes.error());
                }
                std::shared_ptr<Buffer> staging(std::move(*stagingRes));
                void* mapped = staging->map();
                if (mapped == nullptr) {
                    return makeError(Error::Failure);
                }
                std::memcpy(mapped, entry.pendingRgba8.data(), static_cast<size_t>(uploadBytes));
                staging->flush({.offset = 0u, .size = uploadBytes});
                staging->unmap();

                auto stagingSlice = staging->slice({.offset = 0u, .size = uploadBytes});
                if (!stagingSlice) {
                    return makeError(Error::InvalidArgument);
                }
                if (auto r = commands.retainResource(staging); !r) { return r; }
                if (auto r = commands.retainResource(entry.texture); !r) { return r; }

                TextureBarrierDesc toDst{
                    .texture = entry.texture.get(),
                    .oldLayout = TextureLayout::Undefined,
                    .newLayout = TextureLayout::TransferDestination,
                    .before = {},
                    .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = 1u},
                };
                if (auto r = commands.synchronize({.textures = {&toDst, 1}}); !r) { return r; }

                if (auto r = commands.copyBufferToTexture(BufferTextureRegion{
                        .texture = entry.texture.get(),
                        .buffer = *stagingSlice,
                        .bufferRowPitch = entry.width * 4u,
                        .bufferSlicePitch = entry.width * entry.height * 4u,
                        .width = entry.width,
                        .height = entry.height,
                        .depth = 1u,
                        .mipLevel = 0u,
                        .baseLayer = 0u,
                        .layerCount = 1u,
                    }); !r) {
                    return r;
                }

                TextureBarrierDesc toSample{
                    .texture = entry.texture.get(),
                    .oldLayout = TextureLayout::TransferDestination,
                    .newLayout = TextureLayout::ShaderRead,
                    .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader |
                                  PipelineStageBits::ComputeShader,
                              AccessBits::ShaderRead},
                    .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = 1u},
                };
                if (auto r = commands.synchronize({.textures = {&toSample, 1}}); !r) { return r; }

                entry.pendingRgba8.clear();
                entry.needsUpload = false;
                wroteTransfer = true;
            }
            activeTextures.push_back(entry.texture);
            activeViews.push_back(entry.view);
        }
        snapshot_.textures = std::move(activeTextures);
        snapshot_.textureViews = std::move(activeViews);
        pendingTextureUpload_ = false;
    }

    if (wroteTransfer) {
        if (snapshot_.verticesBuffer) { if (auto r = commands.retainResource(snapshot_.verticesBuffer); !r) { return r; } }
        if (snapshot_.meshletVerticesBuffer) { if (auto r = commands.retainResource(snapshot_.meshletVerticesBuffer); !r) { return r; } }
        if (snapshot_.meshletTrianglesBuffer) { if (auto r = commands.retainResource(snapshot_.meshletTrianglesBuffer); !r) { return r; } }
        if (snapshot_.clustersBuffer) { if (auto r = commands.retainResource(snapshot_.clustersBuffer); !r) { return r; } }
        if (snapshot_.finEdgesBuffer) { if (auto r = commands.retainResource(snapshot_.finEdgesBuffer); !r) { return r; } }
        if (snapshot_.finClustersBuffer) { if (auto r = commands.retainResource(snapshot_.finClustersBuffer); !r) { return r; } }
        if (snapshot_.instancesBuffer) { if (auto r = commands.retainResource(snapshot_.instancesBuffer); !r) { return r; } }
        if (snapshot_.gpuStatsBuffer) { if (auto r = commands.retainResource(snapshot_.gpuStatsBuffer); !r) { return r; } }
        const MemoryBarrierDesc memory{
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::PreRasterization | PipelineStageBits::FragmentShader |
                          PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                      AccessBits::ShaderRead | AccessBits::TransferRead},
        };
        if (auto r = commands.synchronize({.memory = {&memory, 1}}); !r) {
            log = "ShellFurSubsystem failed to record post-upload transfer barrier";
            lastLog_ = log;
            return r;
        }
        ++snapshot_.uploadCount;
    }
    return {};
}

void ShellFurSubsystem::shutdown()
{
    clearSnapshot(nullptr);
    deferredOverdrawBuffer_.reset();
    deferredOverdrawWidth_ = 0;
    deferredOverdrawHeight_ = 0;
    lastDeferredOverdrawStats_ = {};
    lastBlendOverdrawStats_ = {};
    textureCache_.clear();
    dynamicsStates_.clear();
    instanceProxyBiasLocal_.clear();
    observedScene_ = nullptr;
    observedSceneIdentity_ = 0;
    observedShellFurRevision_ = 0;
    observedShellFurGeometryRevision_ = 0;
    observedTransformRevision_ = 0;
    hasBuiltGeometry_ = false;
    overrideDirty_ = false;
    geometryOverrideDirty_ = false;
    device_ = nullptr;
    world_ = nullptr;
    lastLog_.clear();
}

} // namespace metallic::render
