#pragma once

#include "Runtime/Scene/StrandAsset.h"
#include "ml.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace metallic::scene {

struct ScalpMeshView {
    std::span<const float3> positions;
    std::span<const uint32_t> indices; // triangle list (3 indices per triangle)
    float4x4 transform = float4x4::Identity();

    uint32_t triangleCount() const { return uint32_t(indices.size() / 3u); }
    bool valid() const { return !positions.empty() && indices.size() >= 3u; }
};

struct GroomGuideBuildOptions {
    // Fraction of render strands selected as guides when asset.guides is empty (typically 2%..5%).
    float guideRatio = 0.05f;
    uint32_t minGuides = 1u;
    uint32_t maxGuides = 1024u;
    float defaultClumpWeight = 0.0f;
    float defaultFrizzAmplitude = 0.0f;
    float defaultCurlAmplitude = 0.0f;
    float defaultCurlFrequency = 0.0f;
};

// Populates asset.guides (via farthest-point root sampling if asset.guides is empty)
// and computes 3-nearest guide bindings & normalized weights for every render strand.
bool buildGroomGuides(
    StrandAsset& asset,
    const GroomGuideBuildOptions& options,
    std::string& error);

// Projects every render strand root (and guide root, if guides exist) onto the closest
// triangle of the scalp mesh, storing (triangleIndex, barycentricUV, rootOffset, rest frame).
bool bindGroomToScalpMesh(
    StrandAsset& asset,
    const ScalpMeshView& scalpMesh,
    std::string& error);

// Evaluates current scalp-frame deformation from immutable restAsset into outDeformedAsset,
// preserving prior frame positions in points[].previousPosition for accurate motion vectors.
bool deformStrandAssetWithScalp(
    const StrandAsset& restAsset,
    const ScalpMeshView& deformedScalpMesh,
    StrandAsset& outDeformedAsset,
    std::string& error);

} // namespace metallic::scene
