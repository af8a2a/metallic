#pragma once

#include "Runtime/Scene/PositionEncoding.h"
#include <cstddef>
#include <string>
#include <vector>

namespace metallic::scene {

// Lossy plans require every cluster and LOD in the coordinate space.
// Exact positions can also be planned independently per page.
// IDs are stable asset IDs, not residency slots. Positions are never welded.
struct PositionEncodingClusterInput
{
    uint64_t                              clusterId       = 0;
    uint64_t                              coordinateSpace = 0;
    uint32_t                              lod             = 0;
    std::span<const std::array<float, 3>> positions;
    std::span<const uint32_t>             indices;
};

struct PositionEncodingBoundaryLink
{
    uint64_t firstCluster  = 0;
    uint64_t secondCluster = 0;
};

struct AdaptivePositionEncodingOptions
{
    int32_t coarsestExponent      = -14;
    int32_t finestExponent        = -24;
    // Zero requires bitwise recovery, including signed zero, even at interior vertices.
    double  maxPositionError      = 2e-5;
    double  maxNormalAngleDegrees = 1.0;
    double  maxRelativeAreaError  = 0.02;
    // Opt in to a separate lossless representation for protected vertices.
    // A cluster must still save space after its masks, grid and literals.
    bool allowLiterals = false;
};

enum class PositionEncodingRejection : uint32_t
{
    None            = 0,
    Range           = 1,
    Boundary        = 2,
    PositionError   = 4,
    Topology        = 8,
    Normal          = 16,
    Area            = 32,
    CoordinateSpace = 64,
    NoSavings       = 128,
};

struct PositionEncodingClusterPlan
{
    uint64_t                      domainId = 0;
    bool                          packed   = false;
    PositionGrid                  grid;
    std::vector<PackedPosition64> vertices;
    // Optional per-32-vertex masks. For a set bit the corresponding pair
    // stores the original X/Y bit patterns. Z words follow in vertex order.
    std::vector<uint32_t> literalMasks;
    std::vector<uint32_t> literalZ;
    // Open edges, pre-existing degenerate faces and, for literal grids,
    // every occurrence of a duplicated position within the coordinate space.
    std::vector<uint8_t> protectedVertices;
    double               measuredPositionError = 0;
    // Add this object-space bound to conservative bounds/LOD error; transform
    // with a conservative instance scale. Do not reuse a changed normal cone.
    double positionErrorBound = 0;
    bool   rebuildNormalCone  = false;

    // Applies only to an admitted cluster. Excludes page metadata and alignment.
    std::size_t payloadBytes() const
    {
        return sizeof(grid) + vertices.size() * sizeof(PackedPosition64) + (literalMasks.size() + literalZ.size()) * sizeof(uint32_t);
    }
};

struct PositionEncodingDomainPlan
{
    uint64_t domainId           = 0;
    uint32_t clusterCount       = 0;
    bool     packed             = false;
    int32_t  exponent           = 0;
    uint32_t attemptedExponents = 0;
    // Union of failed tests across attempted grids, not just the last attempt.
    uint32_t rejectionReasons = 0;
};

struct AdaptivePositionEncodingPlan
{
    // Cluster results retain input order; domains are ordered by stable ID.
    std::vector<PositionEncodingClusterPlan> clusters;
    std::vector<PositionEncodingDomainPlan>  domains;
};

// Boundary edges remain EXACT authored FP32 coordinates (signed zero is
// canonicalized for matching). This also preserves unmatched T-junctions and
// independently transformed primitive boundaries, without epsilon welding.
// By default, shared exact-position keys join transitive domains on a common
// grid. With literals, all occurrences of those keys stay exact and grids may
// vary between clusters. Explicit links still join domains in either mode.
// Incompatible spaces force FP32.
// Invalid input fails transactionally. FP32 fallback is a successful decision.
[[nodiscard]] bool planAdaptivePositionEncoding(std::span<const PositionEncodingClusterInput> clusters,
                                                std::span<const PositionEncodingBoundaryLink> links,
                                                const AdaptivePositionEncodingOptions&        options,
                                                AdaptivePositionEncodingPlan&                 output,
                                                std::string&                                  reason);

}  // namespace metallic::scene
