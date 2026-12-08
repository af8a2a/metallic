#include "Runtime/Scene/GroomBuilder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace metallic::scene {
namespace {

float3 toFloat3(const std::array<float, 3>& a)
{
    return float3(a[0], a[1], a[2]);
}

std::array<float, 3> toArray3(const float3& v)
{
    return {v.x, v.y, v.z};
}

float3 transformPoint(const float4x4& m, const float3& p)
{
    const float4 v = m * float4(p.x, p.y, p.z, 1.0f);
    return float3(v.x, v.y, v.z);
}

float3 safeNormalize(const float3& v, const float3& fallback)
{
    const float len2 = dot(v, v);
    return (std::isfinite(len2) && len2 > 1e-12f) ? (v * (1.0f / std::sqrt(len2))) : fallback;
}

struct ClosestPointOnTriangle {
    float3 point{0.0f, 0.0f, 0.0f};
    float u = 0.0f; // weight on B (v1)
    float v = 0.0f; // weight on C (v2); weight on A (v0) is 1 - u - v
    float distSq = std::numeric_limits<float>::max();
};

// Exact Ericson (Real-Time Collision Detection) closest point on triangle ABC with barycentrics (u -> B, v -> C).
ClosestPointOnTriangle closestPointOnTriangle(const float3& p, const float3& a, const float3& b, const float3& c)
{
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        const float3 d = p - a;
        return {a, 0.0f, 0.0f, dot(d, d)};
    }

    const float3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        const float3 d = p - b;
        return {b, 1.0f, 0.0f, dot(d, d)};
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float denom = d1 - d3;
        const float u = denom > 1e-12f ? (d1 / denom) : 0.0f;
        const float3 q = a + ab * u;
        const float3 d = p - q;
        return {q, u, 0.0f, dot(d, d)};
    }

    const float3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        const float3 d = p - c;
        return {c, 0.0f, 1.0f, dot(d, d)};
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float denom = d2 - d6;
        const float v = denom > 1e-12f ? (d2 / denom) : 0.0f;
        const float3 q = a + ac * v;
        const float3 d = p - q;
        return {q, 0.0f, v, dot(d, d)};
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float denom = (d4 - d3) + (d5 - d6);
        const float w = denom > 1e-12f ? ((d4 - d3) / denom) : 0.0f;
        const float3 q = b + (c - b) * w;
        const float3 d = p - q;
        return {q, 1.0f - w, w, dot(d, d)};
    }

    const float denom = 1.0f / std::max(va + vb + vc, 1e-12f);
    const float u = vb * denom;
    const float v = vc * denom;
    const float3 q = a + ab * u + ac * v;
    const float3 d = p - q;
    return {q, u, v, dot(d, d)};
}

struct TriangleFrame {
    float3 position{0.0f, 0.0f, 0.0f};
    float3 normal{0.0f, 1.0f, 0.0f};
    float3 tangent{1.0f, 0.0f, 0.0f};
    float3 bitangent{0.0f, 0.0f, 1.0f};
    bool valid = false;
};

TriangleFrame computeTriangleFrame(const float3& a, const float3& b, const float3& c, float u, float v)
{
    TriangleFrame frame{};
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 nRaw = cross(ab, ac);
    if (dot(nRaw, nRaw) <= 1e-14f) {
        return frame;
    }
    frame.normal = safeNormalize(nRaw, float3(0.0f, 1.0f, 0.0f));
    float3 tRaw = ab - frame.normal * dot(ab, frame.normal);
    if (dot(tRaw, tRaw) <= 1e-14f) {
        tRaw = ac - frame.normal * dot(ac, frame.normal);
    }
    if (dot(tRaw, tRaw) <= 1e-14f) {
        const float3 axis = std::abs(frame.normal.x) < 0.9f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
        tRaw = cross(axis, frame.normal);
    }
    frame.tangent = safeNormalize(tRaw, float3(1.0f, 0.0f, 0.0f));
    frame.bitangent = safeNormalize(cross(frame.normal, frame.tangent), float3(0.0f, 0.0f, 1.0f));
    const float w0 = 1.0f - u - v;
    frame.position = a * w0 + b * u + c * v;
    frame.valid = true;
    return frame;
}

std::vector<float3> extractTransformedMeshPositions(const ScalpMeshView& mesh)
{
    std::vector<float3> out;
    out.reserve(mesh.positions.size());
    for (const float3& p : mesh.positions) {
        out.push_back(transformPoint(mesh.transform, p));
    }
    return out;
}

bool bindRootToTriangles(
    const float3& rootPos,
    const std::vector<float3>& meshPositions,
    std::span<const uint32_t> indices,
    StrandScalpBinding& outBinding)
{
    const uint32_t triCount = uint32_t(indices.size() / 3u);
    float bestDistSq = std::numeric_limits<float>::max();
    uint32_t bestTri = StrandScalpBinding::kInvalidTriangle;
    ClosestPointOnTriangle bestClosest{};
    TriangleFrame bestFrame{};

    for (uint32_t t = 0u; t < triCount; ++t) {
        const uint32_t i0 = indices[size_t(t) * 3u + 0u];
        const uint32_t i1 = indices[size_t(t) * 3u + 1u];
        const uint32_t i2 = indices[size_t(t) * 3u + 2u];
        if (i0 >= meshPositions.size() || i1 >= meshPositions.size() || i2 >= meshPositions.size()) {
            continue;
        }
        const float3& a = meshPositions[i0];
        const float3& b = meshPositions[i1];
        const float3& c = meshPositions[i2];
        const TriangleFrame frame = computeTriangleFrame(a, b, c, 0.0f, 0.0f);
        if (!frame.valid) {
            continue;
        }
        const ClosestPointOnTriangle cp = closestPointOnTriangle(rootPos, a, b, c);
        if (cp.distSq < bestDistSq) {
            bestDistSq = cp.distSq;
            bestTri = t;
            bestClosest = cp;
            bestFrame = computeTriangleFrame(a, b, c, cp.u, cp.v);
        }
    }

    if (bestTri == StrandScalpBinding::kInvalidTriangle || !bestFrame.valid) {
        return false;
    }

    outBinding.triangleIndex = bestTri;
    outBinding.barycentricUV = {
        std::clamp(bestClosest.u, 0.0f, 1.0f),
        std::clamp(bestClosest.v, 0.0f, 1.0f),
    };
    const float uvSum = outBinding.barycentricUV[0] + outBinding.barycentricUV[1];
    if (uvSum > 1.0f) {
        outBinding.barycentricUV[0] /= uvSum;
        outBinding.barycentricUV[1] /= uvSum;
    }
    outBinding.rootOffset = dot(rootPos - bestClosest.point, bestFrame.normal);
    outBinding.restPosition = toArray3(bestClosest.point);
    outBinding.restNormal = toArray3(bestFrame.normal);
    outBinding.restTangent = toArray3(bestFrame.tangent);
    return true;
}

float3 midpointOf(const std::vector<StrandPoint>& pts)
{
    return toFloat3(pts[pts.size() / 2u].position);
}

void deformPointsWithBinding(
    const std::vector<StrandPoint>& restPoints,
    const std::array<float, 3>& restStrandNormal,
    std::vector<StrandPoint>& dstPoints,
    std::array<float, 3>& dstNormal,
    const StrandScalpBinding& binding,
    const std::vector<float3>& deformedPositions,
    std::span<const uint32_t> indices)
{
    if (!binding.bound() || restPoints.size() != dstPoints.size()) {
        return;
    }
    const size_t base = size_t(binding.triangleIndex) * 3u;
    if (base + 2u >= indices.size()) {
        return;
    }
    const uint32_t i0 = indices[base + 0u];
    const uint32_t i1 = indices[base + 1u];
    const uint32_t i2 = indices[base + 2u];
    if (i0 >= deformedPositions.size() || i1 >= deformedPositions.size() || i2 >= deformedPositions.size()) {
        return;
    }

    const TriangleFrame curFrame = computeTriangleFrame(
        deformedPositions[i0],
        deformedPositions[i1],
        deformedPositions[i2],
        binding.barycentricUV[0],
        binding.barycentricUV[1]);
    if (!curFrame.valid) {
        return;
    }

    const float3 restPos = toFloat3(binding.restPosition);
    const float3 restN = safeNormalize(toFloat3(binding.restNormal), float3(0.0f, 1.0f, 0.0f));
    const float3 restT = safeNormalize(toFloat3(binding.restTangent), float3(1.0f, 0.0f, 0.0f));
    const float3 restB = safeNormalize(cross(restN, restT), float3(0.0f, 0.0f, 1.0f));

    for (size_t i = 0; i < restPoints.size(); ++i) {
        dstPoints[i].previousPosition = dstPoints[i].position;
        const float3 rel = toFloat3(restPoints[i].position) - restPos;
        const float lt = dot(rel, restT);
        const float lb = dot(rel, restB);
        const float ln = dot(rel, restN);
        const float3 moved = curFrame.position + curFrame.tangent * lt + curFrame.bitangent * lb + curFrame.normal * ln;
        dstPoints[i].position = toArray3(moved);
        dstPoints[i].radius = restPoints[i].radius;
    }

    const float3 oldNormal = toFloat3(restStrandNormal);
    const float3 newNormal = safeNormalize(
        curFrame.tangent * dot(oldNormal, restT) +
            curFrame.bitangent * dot(oldNormal, restB) +
            curFrame.normal * dot(oldNormal, restN),
        curFrame.normal);
    dstNormal = toArray3(newNormal);
}

} // namespace

bool buildGroomGuides(
    StrandAsset& asset,
    const GroomGuideBuildOptions& options,
    std::string& error)
{
    if (asset.strands.empty()) {
        error = "buildGroomGuides: StrandAsset has no render strands";
        return false;
    }
    if (!std::isfinite(options.guideRatio) || options.guideRatio <= 0.0f || options.guideRatio > 1.0f) {
        error = "buildGroomGuides: guideRatio must be in (0, 1]";
        return false;
    }

    if (asset.guides.empty()) {
        const size_t strandCount = asset.strands.size();
        const uint32_t rawTarget = uint32_t(std::lround(double(strandCount) * double(options.guideRatio)));
        const uint32_t minG = std::max(1u, std::min<uint32_t>(options.minGuides, uint32_t(strandCount)));
        const uint32_t maxG = std::max(minG, std::min<uint32_t>(options.maxGuides, uint32_t(strandCount)));
        const uint32_t targetGuides = std::clamp(rawTarget, minG, maxG);

        // Deterministic farthest-point sampling on strand root positions for uniform scalp coverage.
        std::vector<float3> roots(strandCount);
        for (size_t i = 0; i < strandCount; ++i) {
            roots[i] = toFloat3(asset.strands[i].points.front().position);
        }
        std::vector<float> minDistSq(strandCount, std::numeric_limits<float>::max());
        std::vector<uint8_t> chosen(strandCount, 0u);
        std::vector<size_t> guideSourceIndices;
        guideSourceIndices.reserve(targetGuides);

        size_t nextIdx = 0u;
        for (uint32_t g = 0u; g < targetGuides; ++g) {
            chosen[nextIdx] = 1u;
            guideSourceIndices.push_back(nextIdx);
            const float3 pickedRoot = roots[nextIdx];
            size_t farthestIdx = nextIdx;
            float farthestDistSq = -1.0f;
            for (size_t i = 0; i < strandCount; ++i) {
                if (chosen[i] != 0u) {
                    continue;
                }
                const float3 d = roots[i] - pickedRoot;
                const float d2 = dot(d, d);
                if (d2 < minDistSq[i]) {
                    minDistSq[i] = d2;
                }
                if (minDistSq[i] > farthestDistSq) {
                    farthestDistSq = minDistSq[i];
                    farthestIdx = i;
                }
            }
            nextIdx = farthestIdx;
        }

        asset.guides.clear();
        asset.guides.reserve(guideSourceIndices.size());
        asset.guideSegmentCount = 0u;
        for (size_t gi = 0; gi < guideSourceIndices.size(); ++gi) {
            const NativeStrand& src = asset.strands[guideSourceIndices[gi]];
            StrandGuide guide;
            guide.id = uint32_t(gi);
            guide.rootNormal = src.normal;
            guide.points = src.points;
            asset.guideSegmentCount += uint32_t(guide.points.size() - 1u);
            asset.guides.push_back(std::move(guide));
        }
    }
    else {
        asset.guideSegmentCount = 0u;
        for (const StrandGuide& g : asset.guides) {
            if (g.points.size() < 2u) {
                error = "buildGroomGuides: authored guide has fewer than 2 control points";
                return false;
            }
            asset.guideSegmentCount += uint32_t(g.points.size() - 1u);
        }
    }

    const size_t guideCount = asset.guides.size();
    std::vector<float3> guideRoots(guideCount);
    std::vector<float3> guideMids(guideCount);
    for (size_t g = 0; g < guideCount; ++g) {
        guideRoots[g] = toFloat3(asset.guides[g].points.front().position);
        guideMids[g] = midpointOf(asset.guides[g].points);
    }

    asset.guideBindings.clear();
    asset.guideBindings.resize(asset.strands.size());
    for (size_t s = 0; s < asset.strands.size(); ++s) {
        const float3 sRoot = toFloat3(asset.strands[s].points.front().position);
        const float3 sMid = midpointOf(asset.strands[s].points);

        std::array<uint32_t, kMaxStrandGuidesPerStrand> bestIdx{0u, 0u, 0u};
        std::array<float, kMaxStrandGuidesPerStrand> bestDist{
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
        };

        const uint32_t kCount = uint32_t(std::min<size_t>(kMaxStrandGuidesPerStrand, guideCount));
        for (size_t g = 0; g < guideCount; ++g) {
            const float3 dr = sRoot - guideRoots[g];
            const float3 dm = sMid - guideMids[g];
            // Weight root proximity heavily (4x) plus mid-strand shape similarity (1x).
            const float dist = std::sqrt(4.0f * dot(dr, dr) + dot(dm, dm));
            for (uint32_t k = 0; k < kCount; ++k) {
                if (dist < bestDist[k]) {
                    for (uint32_t j = kCount - 1u; j > k; --j) {
                        bestDist[j] = bestDist[j - 1u];
                        bestIdx[j] = bestIdx[j - 1u];
                    }
                    bestDist[k] = dist;
                    bestIdx[k] = uint32_t(g);
                    break;
                }
            }
        }

        StrandGuideBinding binding{};
        binding.clumpWeight = std::clamp(options.defaultClumpWeight, 0.0f, 1.0f);
        binding.frizzAmplitude = std::max(options.defaultFrizzAmplitude, 0.0f);
        binding.curlAmplitude = std::max(options.defaultCurlAmplitude, 0.0f);
        binding.curlFrequency = std::max(options.defaultCurlFrequency, 0.0f);

        if (bestDist[0] <= 1e-6f || kCount == 1u) {
            binding.guideIndices = {bestIdx[0], bestIdx[0], bestIdx[0]};
            binding.guideWeights = {1.0f, 0.0f, 0.0f};
        }
        else {
            std::array<float, kMaxStrandGuidesPerStrand> rawWeights{0.0f, 0.0f, 0.0f};
            float sum = 0.0f;
            const float eps = std::max(bestDist[0] * 0.1f, 1e-5f);
            for (uint32_t k = 0; k < kCount; ++k) {
                binding.guideIndices[k] = bestIdx[k];
                rawWeights[k] = 1.0f / (bestDist[k] + eps);
                sum += rawWeights[k];
            }
            for (uint32_t k = kCount; k < kMaxStrandGuidesPerStrand; ++k) {
                binding.guideIndices[k] = bestIdx[0];
                rawWeights[k] = 0.0f;
            }
            const float invSum = sum > 1e-12f ? (1.0f / sum) : 1.0f;
            for (uint32_t k = 0; k < kMaxStrandGuidesPerStrand; ++k) {
                binding.guideWeights[k] = rawWeights[k] * invSum;
            }
        }
        asset.guideBindings[s] = binding;
    }

    asset.binaryVersion = kStrandBinaryVersionV2;
    error.clear();
    return true;
}

bool bindGroomToScalpMesh(
    StrandAsset& asset,
    const ScalpMeshView& scalpMesh,
    std::string& error)
{
    if (asset.strands.empty()) {
        error = "bindGroomToScalpMesh: StrandAsset has no render strands";
        return false;
    }
    if (!scalpMesh.valid()) {
        error = "bindGroomToScalpMesh: scalpMesh is empty or has no triangles";
        return false;
    }

    const std::vector<float3> meshPositions = extractTransformedMeshPositions(scalpMesh);
    std::vector<StrandScalpBinding> renderBindings(asset.strands.size());
    for (size_t s = 0; s < asset.strands.size(); ++s) {
        if (!bindRootToTriangles(
                toFloat3(asset.strands[s].points.front().position),
                meshPositions,
                scalpMesh.indices,
                renderBindings[s])) {
            error = "bindGroomToScalpMesh: failed to project render strand root onto valid scalp triangle";
            return false;
        }
    }

    std::vector<StrandScalpBinding> guideBindings;
    if (!asset.guides.empty()) {
        guideBindings.resize(asset.guides.size());
        for (size_t g = 0; g < asset.guides.size(); ++g) {
            if (!bindRootToTriangles(
                    toFloat3(asset.guides[g].points.front().position),
                    meshPositions,
                    scalpMesh.indices,
                    guideBindings[g])) {
                error = "bindGroomToScalpMesh: failed to project guide root onto valid scalp triangle";
                return false;
            }
        }
    }

    asset.scalpBindings = std::move(renderBindings);
    asset.guideScalpBindings = std::move(guideBindings);
    asset.binaryVersion = kStrandBinaryVersionV2;
    error.clear();
    return true;
}

bool deformStrandAssetWithScalp(
    const StrandAsset& restAsset,
    const ScalpMeshView& deformedScalpMesh,
    StrandAsset& outDeformedAsset,
    std::string& error)
{
    if (!restAsset.hasScalpBindings()) {
        error = "deformStrandAssetWithScalp: restAsset does not contain scalp bindings";
        return false;
    }
    if (!deformedScalpMesh.valid()) {
        error = "deformStrandAssetWithScalp: deformedScalpMesh is empty";
        return false;
    }

    if (outDeformedAsset.strands.size() != restAsset.strands.size() ||
        outDeformedAsset.guides.size() != restAsset.guides.size()) {
        outDeformedAsset = restAsset;
    }

    const std::vector<float3> deformedPositions = extractTransformedMeshPositions(deformedScalpMesh);
    for (size_t s = 0; s < restAsset.strands.size(); ++s) {
        deformPointsWithBinding(
            restAsset.strands[s].points,
            restAsset.strands[s].normal,
            outDeformedAsset.strands[s].points,
            outDeformedAsset.strands[s].normal,
            restAsset.scalpBindings[s],
            deformedPositions,
            deformedScalpMesh.indices);
    }
    if (restAsset.guideScalpBindings.size() == restAsset.guides.size()) {
        for (size_t g = 0; g < restAsset.guides.size(); ++g) {
            deformPointsWithBinding(
                restAsset.guides[g].points,
                restAsset.guides[g].rootNormal,
                outDeformedAsset.guides[g].points,
                outDeformedAsset.guides[g].rootNormal,
                restAsset.guideScalpBindings[g],
                deformedPositions,
                deformedScalpMesh.indices);
        }
    }
    error.clear();
    return true;
}

} // namespace metallic::scene
