#include "Runtime/Scene/GeometryAttributes.h"
#include "Runtime/Scene/AdaptivePositionEncoding.h"
#include "meshoptimizer.h"
#include "tiny_gltf.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace metallic::scene {

bool readMeshletLODBoundaryLock(const tinygltf::Value& extras)
{
    if (!extras.Has(kMeshletLODBoundaryLockExtra)) { return false; }
    const auto& value = extras.Get(kMeshletLODBoundaryLockExtra);
    return value.IsBool() && value.Get<bool>();
}

uint32_t repairZeroGeometryNormals(RenderPrimitive& primitive)
{
    if (primitive.mode != 4 || primitive.normals.size() != primitive.positions.size()) { return 0; }
    struct Recovery {
        std::array<double, 3> sum{}, first{};
    };
    std::unordered_map<uint32_t, Recovery> invalid;
    for (uint32_t i = 0; i < primitive.normals.size(); ++i) {
        const float lengthSquared = dot(primitive.normals[i], primitive.normals[i]);
        if (std::isfinite(lengthSquared) && lengthSquared < 1e-12f) { invalid.emplace(i, Recovery{}); }
    }
    if (invalid.empty()) { return 0; }
    const size_t cornerCount = primitive.indices.empty() ? primitive.positions.size() : primitive.indices.size();
    for (size_t i = 0; i + 2 < cornerCount; i += 3) {
        uint32_t ids[3];
        for (uint32_t c = 0; c < 3; ++c) {
            ids[c] = primitive.indices.empty() ? uint32_t(i + c) : primitive.indices[i + c];
        }
        if (ids[0] >= primitive.positions.size() || ids[1] >= primitive.positions.size() ||
            ids[2] >= primitive.positions.size()) { continue; }
        if (!invalid.contains(ids[0]) && !invalid.contains(ids[1]) && !invalid.contains(ids[2])) { continue; }
        const auto& a = primitive.positions[ids[0]];
        const auto& b = primitive.positions[ids[1]];
        const auto& c = primitive.positions[ids[2]];
        const double ux = double(b.x)-a.x, uy = double(b.y)-a.y, uz = double(b.z)-a.z;
        const double vx = double(c.x)-a.x, vy = double(c.y)-a.y, vz = double(c.z)-a.z;
        const std::array<double, 3> n{uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx};
        const double length = n[0]*n[0]+n[1]*n[1]+n[2]*n[2];
        if (!std::isfinite(length) || length == 0) { continue; }
        for (uint32_t id : ids) {
            if (auto entry = invalid.find(id); entry != invalid.end()) {
                for (uint32_t axis = 0; axis < 3; ++axis) { entry->second.sum[axis] += n[axis]; }
                if (entry->second.first == std::array<double, 3>{}) { entry->second.first = n; }
            }
        }
    }
    for (const auto& [id, recovery] : invalid) {
        auto n = recovery.sum;
        double length = std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        if (length == 0) {
            n = recovery.first;
            length = std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
        }
        // Unreferenced vertices and exclusively degenerate triangles have no
        // surface orientation. Give them a deterministic finite tangent frame.
        primitive.normals[id] = length > 0 ? float3(float(n[0]/length), float(n[1]/length), float(n[2]/length))
            : float3(0, 1, 0);
    }
    return static_cast<uint32_t>(invalid.size());
}

bool validateGeometryAttributes(const RenderPrimitive& primitive, std::string& reason)
{
    const size_t count = primitive.positions.size();
    if (primitive.mode == 4 && primitive.indices.size() % 3 != 0) {
        reason = "Triangle index count is not divisible by three"; return false;
    }
    if ((!primitive.normals.empty() && primitive.normals.size() != count) ||
        (!primitive.texcoords0.empty() && primitive.texcoords0.size() != count) ||
        (!primitive.tangents.empty() && primitive.tangents.size() != count)) {
        reason = "Geometry attribute count differs from POSITION";
        return false;
    }
    for (const auto& p : primitive.positions) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            reason = "Non-finite POSITION"; return false;
        }
    }
    for (const auto& n : primitive.normals) {
        if (!std::isfinite(dot(n, n)) || dot(n, n) < 1e-12f) {
            reason = "Invalid NORMAL"; return false;
        }
    }
    for (const auto& uv : primitive.texcoords0) {
        if (!std::isfinite(uv.x) || !std::isfinite(uv.y)) {
            reason = "Non-finite TEXCOORD_0"; return false;
        }
    }
    for (const auto& t : primitive.tangents) {
        const float lengthSquared = t.x*t.x + t.y*t.y + t.z*t.z;
        if (!std::isfinite(lengthSquared) || lengthSquared < 1e-12f ||
            (t.w != -1.0f && t.w != 1.0f)) {
            reason = "Invalid TANGENT or handedness"; return false;
        }
    }
    for (uint32_t index : primitive.indices) {
        if (index >= count) { reason = "Geometry index exceeds POSITION count"; return false; }
    }
    return true;
}

void generateMissingTangents(RenderPrimitive& primitive)
{
    if (!primitive.tangents.empty() || primitive.mode != 4 || primitive.positions.empty() ||
        primitive.normals.size() != primitive.positions.size() ||
        primitive.texcoords0.size() != primitive.positions.size()) { return; }
    std::string reason;
    if (!validateGeometryAttributes(primitive, reason)) { return; }
    if (primitive.indices.empty()) {
        primitive.indices.resize(primitive.positions.size() / 3 * 3);
        std::iota(primitive.indices.begin(), primitive.indices.end(), 0u);
    }
    if (primitive.indices.size() % 3 != 0 || primitive.indices.empty()) { return; }

    // Normalize a temporary stream for the generator; authored normals remain
    // bit-identical in the payload, including meshopt quantization roundoff.
    std::vector<float3> normals;
    normals.reserve(primitive.normals.size());
    for (const auto& n : primitive.normals) { normals.push_back(n / std::sqrt(dot(n, n))); }
    std::vector<float4> corners(primitive.indices.size());
    meshopt_generateTangents(&corners.front().x, primitive.indices.data(), primitive.indices.size(),
        &primitive.positions.front().x, primitive.positions.size(), sizeof(float3),
        &normals.front().x, sizeof(float3), &primitive.texcoords0.front().x, sizeof(float2),
        meshopt_TangentCompatible);

    // Keep original vertex IDs whenever possible. A mirror seam can have two
    // different tangent frames even when position, normal and UV are identical.
    constexpr uint32_t invalid = UINT32_MAX;
    std::vector<uint32_t> heads(primitive.positions.size(), invalid);
    std::vector<uint32_t> next(primitive.positions.size(), invalid);
    primitive.tangents.resize(primitive.positions.size(), float4(1, 0, 0, 1));
    for (size_t corner = 0; corner < primitive.indices.size(); ++corner) {
        const uint32_t original = primitive.indices[corner];
        uint32_t vertex = heads[original];
        while (vertex != invalid && std::memcmp(&primitive.tangents[vertex], &corners[corner], sizeof(float4)) != 0) {
            vertex = next[vertex];
        }
        if (vertex == invalid) {
            if (heads[original] == invalid) { vertex = original; }
            else {
                if (primitive.positions.size() >= UINT32_MAX) { throw std::runtime_error("Tangent splits exceed uint32 vertices"); }
                vertex = static_cast<uint32_t>(primitive.positions.size());
                primitive.positions.push_back(primitive.positions[original]);
                primitive.normals.push_back(primitive.normals[original]);
                primitive.texcoords0.push_back(primitive.texcoords0[original]);
                primitive.tangents.emplace_back();
                next.push_back(invalid);
            }
            primitive.tangents[vertex] = corners[corner];
            next[vertex] = heads[original];
            heads[original] = vertex;
        }
        primitive.indices[corner] = vertex;
    }
    primitive.vertexCount = primitive.positions.size();
    primitive.indexCount = primitive.indices.size();
}

} // namespace metallic::scene

namespace metallic::scene {
namespace {
namespace position_encoding {
using Position = std::array<float, 3>;
using Vector   = std::array<double, 3>;
struct PositionKey
{
    uint64_t                space;
    std::array<uint32_t, 3> bits;
    bool                    operator==(const PositionKey&) const = default;
};
struct PositionHash
{
    size_t operator()(const PositionKey& key) const
    {
        uint64_t hash = key.space;
        for(uint32_t bits : key.bits) {
            hash = (hash ^ bits) * 1099511628211ull;
        }
        return size_t(hash);
    }
};
Vector triangleNormal(const Position& a, const Position& b, const Position& c)
{
    const Vector u{double(b[0]) - a[0], double(b[1]) - a[1], double(b[2]) - a[2]};
    const Vector v{double(c[0]) - a[0], double(c[1]) - a[1], double(c[2]) - a[2]};
    return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
}
double dot(const Vector& a, const Vector& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double positionDistance(const Position& a, const Position& b)
{
    const Vector d{double(a[0]) - b[0], double(a[1]) - b[1], double(a[2]) - b[2]};
    return std::sqrt(dot(d, d));
}

uint32_t faceRejections(const Vector& before, const Vector& after, double angleLimit, double areaLimit)
{
    if(before == after) {
        return 0;
    }
    const double projection = dot(before, after);
    if(projection <= 0) {
        return uint32_t(PositionEncodingRejection::Topology);
    }
    const double area = std::sqrt(dot(before, before)), newArea = std::sqrt(dot(after, after));
    uint32_t     rejected = 0;
    // atan2 keeps the zero-angle policy exact for unchanged non-unit normals.
    const Vector cross{before[1] * after[2] - before[2] * after[1], before[2] * after[0] - before[0] * after[2],
                       before[0] * after[1] - before[1] * after[0]};
    if(std::atan2(std::sqrt(dot(cross, cross)), projection) > angleLimit) {
        rejected |= uint32_t(PositionEncodingRejection::Normal);
    }
    if(std::abs(newArea - area) > areaLimit * area) {
        rejected |= uint32_t(PositionEncodingRejection::Area);
    }
    return rejected;
}

uint32_t tryCluster(const PositionEncodingClusterInput&    input,
                    int32_t                                exponent,
                    const AdaptivePositionEncodingOptions& options,
                    PositionEncodingClusterPlan&           plan)
{
    const auto            positions = input.positions;
    const size_t          count     = positions.size();
    std::vector<Position> decoded(count);
    std::vector<uint8_t>  literal(count, 0);
    uint32_t              rejected = 0;
    for(size_t i = 0; i < count; ++i) {
        uint32_t vertexRejection = 0;
        for(uint32_t axis = 0; axis < 3; ++axis) {
            int32_t q;
            if(!quantizePositionCoordinate(positions[i][axis], exponent, q)) {
                vertexRejection = uint32_t(PositionEncodingRejection::Range);
                break;
            }
            decoded[i][axis] = std::ldexp(static_cast<float>(q), exponent);
        }
        if(!vertexRejection) {
            if(plan.protectedVertices[i] && decoded[i] != positions[i]) {
                vertexRejection |= uint32_t(PositionEncodingRejection::Boundary);
            }
            if((options.maxPositionError == 0 && std::memcmp(positions[i].data(), decoded[i].data(), 3 * sizeof(float)) != 0)
               || positionDistance(positions[i], decoded[i]) > options.maxPositionError) {
                vertexRejection |= uint32_t(PositionEncodingRejection::PositionError);
            }
        }
        if(vertexRejection) {
            if(!options.allowLiterals) {
                rejected |= vertexRejection;
            }
            literal[i] = 1;
            decoded[i] = positions[i];
        }
    }
    if(rejected) {
        return rejected;
    }

    const double angleLimit = options.maxNormalAngleDegrees * std::numbers::pi / 180.0;
    // Repair a whole round before the next validation. A moved corner becoming
    // exact can make a previously acceptable neighbouring face fail. Each round
    // either succeeds or makes at least one more vertex exact.
    for(;;) {
        bool repair = false;
        for(size_t i = 0; i < input.indices.size(); i += 3) {
            const auto     a = input.indices[i], b = input.indices[i + 1], c = input.indices[i + 2];
            const uint32_t reasons = faceRejections(triangleNormal(positions[a], positions[b], positions[c]),
                                                    triangleNormal(decoded[a], decoded[b], decoded[c]), angleLimit,
                                                    options.maxRelativeAreaError);
            if(!reasons) {
                continue;
            }
            if(!options.allowLiterals) {
                return reasons;
            }
            for(uint32_t v : {a, b, c}) {
                if(decoded[v] != positions[v]) {
                    literal[v] = 1;
                }
            }
            repair = true;
        }
        if(!repair) {
            break;
        }
        for(size_t i = 0; i < count; ++i) {
            if(literal[i]) {
                decoded[i] = positions[i];
            }
        }
    }

    const size_t masks      = options.allowLiterals ? (count + 31) / 32 : 0;
    const size_t exceptions = std::count(literal.begin(), literal.end(), uint8_t(1));
    if(sizeof(PositionGrid) + count * sizeof(PackedPosition64) + (masks + exceptions) * sizeof(uint32_t) >= positions.size_bytes()) {
        return uint32_t(PositionEncodingRejection::NoSavings);
    }
    // Literal outliers must not constrain the origin or the 21-bit extent.
    std::vector<Position> gridPoints;
    if(exceptions) {
        gridPoints.reserve(count - exceptions);
        for(size_t i = 0; i < count; ++i) {
            if(!literal[i]) {
                gridPoints.push_back(positions[i]);
            }
        }
    }
    if(!makePositionGrid(exceptions ? std::span<const Position>{gridPoints} : positions, exponent, plan.grid)) {
        return uint32_t(PositionEncodingRejection::Range);
    }
    plan.vertices.resize(count);
    plan.literalMasks.assign(masks, 0u);
    plan.literalZ.clear();
    plan.measuredPositionError = 0;
    for(size_t i = 0; i < count; ++i) {
        const auto& value = positions[i];
        if(literal[i]) {
            plan.literalMasks[i / 32] |= 1u << (i % 32);
            plan.vertices[i] = {std::bit_cast<uint32_t>(value[0]), std::bit_cast<uint32_t>(value[1])};
            plan.literalZ.push_back(std::bit_cast<uint32_t>(value[2]));
        } else if(!packPosition64(value, plan.grid, plan.vertices[i])) {
            return uint32_t(PositionEncodingRejection::Range);
        }
        plan.measuredPositionError = std::max(plan.measuredPositionError, positionDistance(value, decoded[i]));
    }
    // Measured maximum covers every supplied vertex and linear interpolation.
    // Round upward for consumers storing the bound as FP32.
    plan.positionErrorBound =
        plan.measuredPositionError == 0 ?
            0 :
            double(std::nextafter(float(plan.measuredPositionError), std::numeric_limits<float>::infinity()));
    plan.rebuildNormalCone = plan.measuredPositionError != 0;
    return 0;
}
}  // namespace position_encoding
}  // namespace

bool planAdaptivePositionEncoding(std::span<const PositionEncodingClusterInput> inputs,
                                  std::span<const PositionEncodingBoundaryLink> links,
                                  const AdaptivePositionEncodingOptions&        options,
                                  AdaptivePositionEncodingPlan&                 output,
                                  std::string&                                  reason)
{
    using namespace position_encoding;
    reason.clear();
    if(inputs.empty() || inputs.size() > std::numeric_limits<uint32_t>::max()) {
        reason = "Invalid adaptive position cluster count";
        return false;
    }
    if(options.coarsestExponent > 30 || options.finestExponent < -30 || options.coarsestExponent < options.finestExponent
       || !std::isfinite(options.maxPositionError) || options.maxPositionError < 0 || !std::isfinite(options.maxNormalAngleDegrees)
       || options.maxNormalAngleDegrees < 0 || options.maxNormalAngleDegrees >= 90
       || !std::isfinite(options.maxRelativeAreaError) || options.maxRelativeAreaError < 0) {
        reason = "Invalid adaptive position precision/error policy";
        return false;
    }
    AdaptivePositionEncodingPlan result;
    result.clusters.resize(inputs.size());
    std::vector<size_t> parent(inputs.size());
    std::iota(parent.begin(), parent.end(), size_t{0});
    const auto find = [&](size_t i) {
        while(parent[i] != i) {
            parent[i] = parent[parent[i]];
            i         = parent[i];
        }
        return i;
    };
    const auto join = [&](size_t a, size_t b) {
        a = find(a);
        b = find(b);
        if(inputs[a].clusterId > inputs[b].clusterId) {
            std::swap(a, b);
        }
        parent[b] = a;
    };
    std::unordered_map<uint64_t, size_t> ids;
    struct Owner
    {
        size_t cluster, vertex;
    };
    std::unordered_map<PositionKey, Owner, PositionHash> owners;
    for(size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        if(!ids.emplace(input.clusterId, i).second || input.positions.empty() || input.indices.empty()
           || input.indices.size() % 3 != 0 || input.indices.size() > std::numeric_limits<uint32_t>::max()
           || input.positions.size() > std::numeric_limits<uint32_t>::max()) {
            reason = "Duplicate cluster ID or invalid position/triangle array";
            return false;
        }
        auto& protectedVertices = result.clusters[i].protectedVertices;
        protectedVertices.assign(input.positions.size(), 0);
        for(size_t vertex = 0; vertex < input.positions.size(); ++vertex) {
            const Position& p = input.positions[vertex];
            PositionKey     key{input.coordinateSpace, {}};
            for(uint32_t axis = 0; axis < 3; ++axis) {
                if(!std::isfinite(p[axis])) {
                    reason = "Non-finite position";
                    return false;
                }
                key.bits[axis] = p[axis] == 0 ? 0u : std::bit_cast<uint32_t>(p[axis]);
            }
            auto [it, inserted] = owners.emplace(key, Owner{i, vertex});
            if(!inserted) {
                const auto prior = it->second;
                if(options.allowLiterals) {
                    // Preserve *both* sides, including a duplicate that is an
                    // interior vertex here but a boundary at another LOD.
                    result.clusters[prior.cluster].protectedVertices[prior.vertex] = 1;
                    protectedVertices[vertex]                                      = 1;
                } else {
                    join(i, prior.cluster);
                }
            }
        }
        struct Edge
        {
            uint32_t count       = 0;
            int64_t  orientation = 0;
        };
        std::unordered_map<uint64_t, Edge> edges;
        for(size_t t = 0; t < input.indices.size(); t += 3) {
            for(uint32_t corner = 0; corner < 3; ++corner) {
                if(input.indices[t + corner] >= input.positions.size()) {
                    reason = "Triangle index out of range";
                    return false;
                }
            }
            const uint32_t a = input.indices[t], b = input.indices[t + 1], c = input.indices[t + 2];
            const auto     n = triangleNormal(input.positions[a], input.positions[b], input.positions[c]);
            if(dot(n, n) == 0) {
                protectedVertices[a] = protectedVertices[b] = protectedVertices[c] = 1;
            }
            for(uint32_t corner = 0; corner < 3; ++corner) {
                const uint32_t u = input.indices[t + corner], v = input.indices[t + (corner + 1) % 3];
                const uint64_t key  = (uint64_t(std::min(u, v)) << 32) | std::max(u, v);
                auto&          edge = edges[key];
                ++edge.count;
                edge.orientation += u < v ? 1 : -1;
            }
        }
        for(const auto& [key, edge] : edges) {
            if(edge.count != 2 || edge.orientation != 0) {
                protectedVertices[uint32_t(key >> 32)] = protectedVertices[uint32_t(key)] = 1;
            }
        }
    }
    for(const auto& link : links) {
        const auto a = ids.find(link.firstCluster), b = ids.find(link.secondCluster);
        if(a == ids.end() || b == ids.end()) {
            reason = "Boundary link references an unknown cluster";
            return false;
        }
        join(a->second, b->second);
    }
    std::map<uint64_t, std::vector<size_t>> domains;
    for(size_t i = 0; i < inputs.size(); ++i) {
        domains[inputs[find(i)].clusterId].push_back(i);
    }
    for(const auto& [id, members] : domains) {
        PositionEncodingDomainPlan domain;
        domain.domainId     = id;
        domain.clusterCount = uint32_t(members.size());
        const auto space    = inputs[members.front()].coordinateSpace;
        for(size_t i : members) {
            result.clusters[i].domainId = id;
            if(inputs[i].coordinateSpace != space) {
                domain.rejectionReasons |= uint32_t(PositionEncodingRejection::CoordinateSpace);
            }
        }
        if(domain.rejectionReasons == 0) {
            std::vector<PositionEncodingClusterPlan> trial(members.size());
            uint64_t                                 best = std::numeric_limits<uint64_t>::max();
            // Strict domains choose the coarsest passing grid. Literal cost
            // varies in both directions. Minimize the total across all linked
            // clusters, preferring finer grids at equal size.
            for(int32_t exponent = options.coarsestExponent; exponent >= options.finestExponent; --exponent) {
                ++domain.attemptedExponents;
                uint32_t rejected = 0;
                uint64_t bytes    = 0;
                for(size_t j = 0; j < members.size(); ++j) {
                    const size_t i              = members[j];
                    auto&        candidate      = trial[j];
                    candidate.domainId          = id;
                    candidate.protectedVertices = result.clusters[i].protectedVertices;
                    rejected |= tryCluster(inputs[i], exponent, options, candidate);
                    if(!rejected) {
                        bytes += candidate.payloadBytes();
                    }
                }
                if(rejected) {
                    domain.rejectionReasons |= rejected;
                    continue;
                }
                if(bytes > best) {
                    continue;
                }
                domain.packed   = true;
                domain.exponent = exponent;
                best            = bytes;
                for(size_t j = 0; j < members.size(); ++j) {
                    trial[j].packed             = true;
                    result.clusters[members[j]] = std::move(trial[j]);
                }
                if(!options.allowLiterals) {
                    break;
                }
            }
        }
        result.domains.push_back(domain);
    }
    output = std::move(result);
    return true;
}
}  // namespace metallic::scene
