#include "Runtime/Scene/GeometryAttributes.h"
#include "../PositionEncodingFixture.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/MeshletStreamReferenceCodec.h"
#include "json.hpp"
#include "meshoptimizer.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <cstdlib>
#include <bit>
#include <map>
#include <numbers>
#include <random>

namespace {
using namespace metallic::scene;
using Json = nlohmann::json;

RenderPrimitive mirroredQuad()
{
    RenderPrimitive p;
    p.positions = {{0,0,0}, {1,0,0}, {0,1,0}, {-1,0,0}};
    p.normals.assign(4, float3(0,0,1));
    p.texcoords0 = {{0,0}, {1,0}, {0,1}, {1,0}};
    p.indices = {0,1,2, 0,2,3};
    p.vertexCount = 4; p.indexCount = 6; p.triangleCount = 2;
    p.hasAuthoredNormals = true;
    for (const auto& v : p.positions) { p.localBounds.include(v); }
    return p;
}

TEST(GeometryAttributes, SplitsMirroredUVCornersAndPreservesAuthoredData)
{
    auto p = mirroredQuad();
    const auto original = p;
    generateMissingTangents(p);
    EXPECT_EQ(p.positions.size(), 6u);
    EXPECT_FALSE(p.hasAuthoredTangents);
    for (size_t i = 0; i < 6; ++i) {
        const auto v = p.indices[i];
        const auto& t = p.tangents[v];
        EXPECT_NEAR(t.x, i < 3 ? 1.f : -1.f, 1e-6f);
        EXPECT_NEAR(t.y, 0.f, 1e-6f); EXPECT_NEAR(t.z, 0.f, 1e-6f);
        EXPECT_EQ(t.w, i < 3 ? 1.f : -1.f);
        EXPECT_FLOAT_EQ(p.positions[v].x, original.positions[original.indices[i]].x);
        EXPECT_FLOAT_EQ(p.texcoords0[v].x, original.texcoords0[original.indices[i]].x);
    }
    const auto tangents = p.tangents;
    generateMissingTangents(p);
    EXPECT_EQ(p.positions.size(), 6u);
    EXPECT_EQ(std::memcmp(tangents.data(), p.tangents.data(), tangents.size() * sizeof(float4)), 0);
    p = original; p.texcoords0.clear(); generateMissingTangents(p);
    EXPECT_TRUE(p.tangents.empty());
}

TEST(GeometryAttributes, RepairsZeroNormalsWithoutChangingValidAuthoredValues)
{
    auto p = mirroredQuad();
    p.normals[0] = float3(0, 0, 0);
    p.normals[1] = float3(0, 0, .9997f);
    // Tiny but nondegenerate source triangles must retain their orientation.
    for (auto& v : p.positions) { v *= 1e-5f; }
    EXPECT_EQ(repairZeroGeometryNormals(p), 1u);
    EXPECT_FLOAT_EQ(p.normals[0].x, 0); EXPECT_FLOAT_EQ(p.normals[0].y, 0); EXPECT_FLOAT_EQ(p.normals[0].z, 1);
    EXPECT_FLOAT_EQ(p.normals[1].x, 0); EXPECT_FLOAT_EQ(p.normals[1].y, 0); EXPECT_FLOAT_EQ(p.normals[1].z, .9997f);
    EXPECT_EQ(repairZeroGeometryNormals(p), 0u);
    generateMissingTangents(p);
    std::string reason;
    EXPECT_TRUE(validateGeometryAttributes(p, reason)) << reason;
    p.normals[0].x = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(repairZeroGeometryNormals(p), 0u);
    EXPECT_FALSE(validateGeometryAttributes(p, reason));
    p = mirroredQuad(); p.indices = {0, 0, 0}; p.normals[0] = float3(0.0f);
    EXPECT_EQ(repairZeroGeometryNormals(p), 1u);
    EXPECT_FLOAT_EQ(p.normals[0].x, 0); EXPECT_FLOAT_EQ(p.normals[0].y, 1); EXPECT_FLOAT_EQ(p.normals[0].z, 0);
}

TEST(GeometryAttributes, CoarseLodsPreserveChartsAndUseUVError)
{
    RenderPrimitive p;
    constexpr uint32_t n = 24;
    for (uint32_t chart = 0; chart < 2; ++chart) {
        const uint32_t base = static_cast<uint32_t>(p.positions.size());
        for (uint32_t y = 0; y <= n; ++y) {
            for (uint32_t x = 0; x <= n; ++x) {
                const float u = float(x) / n, v = float(y) / n;
                p.positions.emplace_back(float(chart) + u - 1, v, 0.f);
                p.normals.emplace_back(0.f,0.f,1.f);
                const float wave = 0.08f * std::sin(u * 6.2831853f) * std::sin(v * 6.2831853f);
                p.texcoords0.emplace_back(chart == 0 ? u + wave : 5 - u - wave, v);
            }
        }
        for (uint32_t y = 0; y < n; ++y) {
            for (uint32_t x = 0; x < n; ++x) {
                const uint32_t a = base + y * (n + 1) + x, b = a + 1, c = a + n + 1, d = c + 1;
                p.indices.insert(p.indices.end(), {a,b,c, b,d,c});
            }
        }
    }
    p.vertexCount = p.positions.size(); p.indexCount = p.indices.size(); p.triangleCount = p.indices.size() / 3;
    generateMissingTangents(p);
    ASSERT_TRUE(buildStreamMeshletsForPrimitive(p, {.maxWorkers = 2}));
    ASSERT_GT(p.meshletLodLevels.size(), 1u);
    uint64_t coarseTriangles = 0;
    bool uvError = false;
    for (const auto& group : p.meshletLodGroups) {
        uvError |= group.maxQuadricError > 1e-4f && group.maxQuadricError < 1e10f;
    }
    EXPECT_TRUE(uvError); // A flat, constant-normal surface has zero geometric error.
    for (const auto& cluster : p.meshletLodClusters) {
        if (cluster.lodLevel == 0) { continue; }
        coarseTriangles += cluster.triangleCount;
        for (uint32_t t = 0; t < cluster.triangleCount; ++t) {
            float minU = 10, maxU = -10, sign = 0;
            for (uint32_t c = 0; c < 3; ++c) {
                const auto v = p.meshletLodVertices[cluster.vertexOffset + p.meshletLodTriangles[cluster.triangleOffset + t*3+c]];
                minU = std::min(minU, p.texcoords0[v].x); maxU = std::max(maxU, p.texcoords0[v].x);
                if (c == 0) { sign = p.tangents[v].w; }
                EXPECT_EQ(p.tangents[v].w, sign);
                // A constant tangent-space normal map remains in the authored
                // hemisphere on both mirrored charts, including coarse faces.
                const auto& t = p.tangents[v];
                const float3 tangent(t.x, t.y, t.z);
                const float3 bitangent = cross(p.normals[v], tangent) * t.w;
                const float3 mapped = tangent * 0.2f + bitangent * 0.3f + p.normals[v] * std::sqrt(0.87f);
                EXPECT_NEAR(mapped.x, p.texcoords0[v].x < 2.f ? 0.2f : -0.2f, 1e-4f);
                EXPECT_NEAR(mapped.y, 0.3f, 1e-4f);
                EXPECT_GT(mapped.z, 0.9f);
            }
            EXPECT_TRUE(maxU <= 1.1f || minU >= 3.9f) << minU << ", " << maxU;
        }
    }
    EXPECT_GT(coarseTriangles, 0u);
}

using AttributeVertexKey = std::array<uint32_t, 12>;
using OrientedAttributeTriangle = std::array<AttributeVertexKey, 3>;

AttributeVertexKey attributeVertexKey(const RenderPrimitive& primitive, uint32_t vertex)
{
    AttributeVertexKey key{};
    std::memcpy(key.data(), &primitive.positions[vertex].x, 3 * sizeof(float));
    if (!primitive.normals.empty()) { std::memcpy(key.data() + 3, &primitive.normals[vertex].x, 3 * sizeof(float)); }
    if (!primitive.texcoords0.empty()) { std::memcpy(key.data() + 6, &primitive.texcoords0[vertex].x, 2 * sizeof(float)); }
    if (!primitive.tangents.empty()) { std::memcpy(key.data() + 8, &primitive.tangents[vertex].x, 4 * sizeof(float)); }
    return key;
}

OrientedAttributeTriangle orientedAttributeTriangle(OrientedAttributeTriangle triangle)
{
    // Cyclic rotations have the same winding; reversing two corners does not.
    const OrientedAttributeTriangle second{triangle[1], triangle[2], triangle[0]};
    const OrientedAttributeTriangle third{triangle[2], triangle[0], triangle[1]};
    return std::min(triangle, std::min(second, third));
}

void expectLodAttributePreservation(const RenderPrimitive& source, const RenderPrimitive& built)
{
    ASSERT_EQ(built.positions.size(), source.positions.size());
    ASSERT_EQ(built.normals.size(), source.normals.size());
    ASSERT_EQ(built.texcoords0.size(), source.texcoords0.size());
    ASSERT_EQ(built.tangents.size(), source.tangents.size());
    EXPECT_EQ(built.indices, source.indices);
    EXPECT_EQ(built.vertexCount, source.vertexCount);
    EXPECT_EQ(built.indexCount, source.indexCount);
    EXPECT_EQ(built.triangleCount, source.triangleCount);
    EXPECT_EQ(built.hasAuthoredNormals, source.hasAuthoredNormals);
    EXPECT_EQ(built.hasAuthoredTangents, source.hasAuthoredTangents);
    std::set<AttributeVertexKey> sourceTuples;
    for (uint32_t vertex = 0; vertex < source.positions.size(); ++vertex) {
        const auto key = attributeVertexKey(source, vertex);
        EXPECT_EQ(attributeVertexKey(built, vertex), key) << "source vertex " << vertex;
        sourceTuples.insert(key);
    }
    for (uint32_t vertex : built.meshletLodVertices) {
        ASSERT_LT(vertex, built.positions.size());
        EXPECT_TRUE(sourceTuples.contains(attributeVertexKey(built, vertex)));
    }
    std::multiset<OrientedAttributeTriangle> sourceTriangles, lod0Triangles;
    ASSERT_EQ(source.indices.size() % 3, 0u);
    for (size_t index = 0; index < source.indices.size(); index += 3) {
        OrientedAttributeTriangle triangle;
        for (uint32_t corner = 0; corner < 3; ++corner) {
            ASSERT_LT(source.indices[index + corner], source.positions.size());
            triangle[corner] = attributeVertexKey(source, source.indices[index + corner]);
        }
        sourceTriangles.insert(orientedAttributeTriangle(triangle));
    }
    for (const auto& cluster : built.meshletLodClusters) {
        if (cluster.lodLevel != 0) { continue; }
        for (uint32_t triangleIndex = 0; triangleIndex < cluster.triangleCount; ++triangleIndex) {
            OrientedAttributeTriangle triangle;
            for (uint32_t corner = 0; corner < 3; ++corner) {
                const size_t index = size_t(cluster.triangleOffset) + triangleIndex * 3 + corner;
                ASSERT_LT(index, built.meshletLodTriangles.size());
                const uint32_t localVertex = built.meshletLodTriangles[index];
                ASSERT_LT(localVertex, cluster.vertexCount);
                const size_t vertexIndex = size_t(cluster.vertexOffset) + localVertex;
                ASSERT_LT(vertexIndex, built.meshletLodVertices.size());
                const uint32_t vertex = built.meshletLodVertices[vertexIndex];
                ASSERT_LT(vertex, built.positions.size());
                triangle[corner] = attributeVertexKey(built, vertex);
            }
            lod0Triangles.insert(orientedAttributeTriangle(triangle));
        }
    }
    EXPECT_EQ(lod0Triangles, sourceTriangles);
}

RenderPrimitive attributedGrid(bool triangleSoup)
{
    RenderPrimitive grid;
    constexpr uint32_t cells = 32;
    for (uint32_t y = 0; y <= cells; ++y) {
        for (uint32_t x = 0; x <= cells; ++x) {
            const float u = float(x) / cells, v = float(y) / cells;
            grid.positions.emplace_back(u, v, 0.0f);
            grid.normals.emplace_back(0.0f, 0.0f, 1.0f);
            grid.texcoords0.emplace_back(u, v);
            grid.tangents.emplace_back(1.0f, 0.0f, 0.0f, 1.0f);
        }
    }
    for (uint32_t y = 0; y < cells; ++y) {
        for (uint32_t x = 0; x < cells; ++x) {
            const uint32_t a = y * (cells + 1) + x, b = a + 1, c = a + cells + 1, d = c + 1;
            grid.indices.insert(grid.indices.end(), {a, b, c, b, d, c});
        }
    }
    RenderPrimitive result;
    if (triangleSoup) {
        for (uint32_t vertex : grid.indices) {
            result.indices.push_back(static_cast<uint32_t>(result.positions.size()));
            result.positions.push_back(grid.positions[vertex]);
            result.normals.push_back(grid.normals[vertex]);
            result.texcoords0.push_back(grid.texcoords0[vertex]);
            result.tangents.push_back(grid.tangents[vertex]);
        }
    } else {
        result = std::move(grid);
    }
    result.vertexCount = result.positions.size();
    result.indexCount = result.indices.size();
    result.triangleCount = result.indices.size() / 3;
    result.hasAuthoredNormals = true;
    result.hasAuthoredTangents = true;
    for (const auto& position : result.positions) { result.localBounds.include(position); }
    return result;
}

std::array<uint64_t, 3> rootCutSize(const RenderPrimitive& primitive)
{
    std::vector<bool> refined(primitive.meshletLodGroups.size(), false);
    for (const auto& cluster : primitive.meshletLodClusters) {
        if (cluster.refinedGroupIndex >= 0) {
            refined.at(static_cast<size_t>(cluster.refinedGroupIndex)) = true;
        }
    }
    std::array<uint64_t, 3> result{};
    for (size_t groupIndex = 0; groupIndex < refined.size(); ++groupIndex) {
        if (refined[groupIndex]) { continue; }
        const auto& group = primitive.meshletLodGroups[groupIndex];
        ++result[0];
        result[1] += group.clusterCount;
        for (uint32_t cluster = 0; cluster < group.clusterCount; ++cluster) {
            result[2] += primitive.meshletLodClusters.at(size_t(group.clusterOffset) + cluster).triangleCount;
        }
    }
    return result;
}

TEST(GeometryAttributes, ExactAttributeDuplicatesRecoverEquivalentCoarseRootCut)
{
    auto welded = attributedGrid(false);
    auto soup = attributedGrid(true);
    const auto originalWelded = welded, originalSoup = soup;
    MeshletLODBuildStats weldedStats, soupStats;
    ASSERT_TRUE(buildStreamMeshletsForPrimitive(welded, {.maxWorkers = 1, .lodStats = &weldedStats}));
    ASSERT_TRUE(buildStreamMeshletsForPrimitive(soup, {.maxWorkers = 1, .lodStats = &soupStats}));
    EXPECT_EQ(weldedStats.referencedSourceVertexCount, originalWelded.positions.size());
    EXPECT_EQ(weldedStats.uniqueAttributeVertexCount, originalWelded.positions.size());
    EXPECT_EQ(soupStats.referencedSourceVertexCount, originalSoup.positions.size());
    EXPECT_EQ(soupStats.uniqueAttributeVertexCount, originalWelded.positions.size());
    EXPECT_GT(soupStats.referencedSourceVertexCount, soupStats.uniqueAttributeVertexCount * 4);
    ASSERT_GT(welded.meshletLodLevels.size(), 1u);
    ASSERT_GT(soup.meshletLodLevels.size(), 1u);
    const auto weldedRoots = rootCutSize(welded), soupRoots = rootCutSize(soup);
    EXPECT_EQ(soupRoots, weldedRoots);
    EXPECT_GT(soupRoots[0], 0u);
    EXPECT_GT(soupRoots[2], 0u);
    EXPECT_LT(soupRoots[2], originalSoup.triangleCount / 4);
    expectLodAttributePreservation(originalWelded, welded);
    expectLodAttributePreservation(originalSoup, soup);
}

TEST(GeometryAttributes, ExactAttributeWeldingRetainsNormalUVAndTangentSeams)
{
    for (uint32_t seam = 0; seam < 10; ++seam) {
        // Exact duplicate, normal, UV, tangent sign/direction/signed zero,
        // normal below/above the direction tolerance, tiny UV, and short normals.
        SCOPED_TRACE(seam);
        RenderPrimitive primitive;
        primitive.positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {9, 9, 9}};
        primitive.normals.assign(7, float3(0, 0, 1));
        primitive.texcoords0 = {{0, 0}, {1, 0}, {0, 1}, {0, 0}, {1, 0}, {0, 1}, {9, 9}};
        primitive.tangents.assign(7, float4(1, 0, 0, 1));
        primitive.indices = {0, 1, 2, 3, 4, 5};
        primitive.vertexCount = 7; primitive.indexCount = 6; primitive.triangleCount = 2;
        primitive.hasAuthoredNormals = true;
        primitive.hasAuthoredTangents = true;
        if (seam == 9) { primitive.normals.assign(7, float3(0, 0, 1e-4f)); }
        for (uint32_t vertex = 3; vertex < 6; ++vertex) {
            if (seam == 1) { primitive.normals[vertex].z = -1.0f; }
            if (seam == 2) { primitive.texcoords0[vertex].x += 2.0f; }
            if (seam == 3) { primitive.tangents[vertex].w = -1.0f; }
            if (seam == 4) { primitive.tangents[vertex] = float4(0, 1, 0, 1); }
            if (seam == 5) { primitive.tangents[vertex].y = -0.0f; }
            if (seam == 6) { primitive.normals[vertex].y = 0.999e-3f; }
            if (seam == 7) { primitive.normals[vertex].y = 1.001e-3f; }
            if (seam == 8) { primitive.texcoords0[vertex].x += 1e-7f; }
            if (seam == 9) { primitive.normals[vertex] = float3(0, 1e-4f, 0); }
        }
        for (const auto& position : primitive.positions) { primitive.localBounds.include(position); }
        std::string reason;
        ASSERT_TRUE(validateGeometryAttributes(primitive, reason)) << reason;
        const auto original = primitive;
        MeshletLODBuildStats stats;
        ASSERT_TRUE(buildStreamMeshletsForPrimitive(primitive, {.maxWorkers = 1, .lodStats = &stats}));
        EXPECT_EQ(stats.sourceVertexCount, 7u);
        EXPECT_EQ(stats.referencedSourceVertexCount, 6u);
        EXPECT_EQ(stats.uniqueAttributeVertexCount, seam == 0 ? 3u : 6u);
        const bool protectedSeam = seam == 1 || seam == 2 || seam == 3 || seam == 7 || seam == 8 || seam == 9;
        EXPECT_EQ(stats.protectedVertexCount, protectedSeam ? 3u : 0u);
        expectLodAttributePreservation(original, primitive);
    }
}

TEST(GeometryAttributes, TinyPerCornerNormalDifferencesAllowCoarseRootReduction)
{
    auto primitive = attributedGrid(true);
    for (uint32_t vertex = 0; vertex < primitive.positions.size(); ++vertex) {
        // Every corner has a different normal tuple. Exact vertex welding alone
        // cannot reconnect this soup, while all differences remain below 1e-3.
        const float jitter = 5e-4f * float(vertex + 1) / float(primitive.positions.size());
        primitive.normals[vertex] = float3(0, jitter, std::sqrt(1.0f - jitter * jitter));
    }
    const auto original = primitive;
    MeshletLODBuildStats stats;
    ASSERT_TRUE(buildStreamMeshletsForPrimitive(primitive, {.maxWorkers = 1, .lodStats = &stats}));
    EXPECT_EQ(stats.uniqueAttributeVertexCount, original.positions.size());
    EXPECT_EQ(stats.referencedSourceVertexCount, original.positions.size());
    EXPECT_GT(stats.normalDifferences.differentVertexCount, 0u);
    EXPECT_GT(stats.normalDifferences.maxComponentAbsoluteDifference, 0.0);
    EXPECT_LE(stats.normalDifferences.maxComponentAbsoluteDifference, 1e-3);
    EXPECT_EQ(stats.uvDifferences.differentVertexCount, 0u);
    EXPECT_EQ(stats.tangentSignDifferentVertexCount, 0u);
    EXPECT_EQ(stats.protectedVertexCount, 0u);
    ASSERT_GT(primitive.meshletLodLevels.size(), 1u);
    const auto roots = rootCutSize(primitive);
    EXPECT_GT(roots[0], 0u);
    EXPECT_GT(roots[2], 0u);
    EXPECT_LT(roots[2], original.triangleCount / 4);
    expectLodAttributePreservation(original, primitive);
}

TEST(GeometryAttributes, NormalMagnitudeDifferencesDoNotCreateHardSeams)
{
    auto primitive = attributedGrid(true);
    for (uint32_t vertex = 0; vertex < primitive.positions.size(); ++vertex) {
        // Authored lengths differ at every corner, but all shading directions
        // agree. Keep these original values while relaxing only seam protection.
        const float magnitude = 0.5f + float(vertex + 1) / float(primitive.positions.size());
        primitive.normals[vertex] = float3(0, 0, magnitude);
    }
    std::string reason;
    ASSERT_TRUE(validateGeometryAttributes(primitive, reason)) << reason;
    const auto original = primitive;
    MeshletLODBuildStats stats;
    ASSERT_TRUE(buildStreamMeshletsForPrimitive(primitive, {.maxWorkers = 1, .lodStats = &stats}));
    EXPECT_EQ(stats.uniqueAttributeVertexCount, original.positions.size());
    EXPECT_EQ(stats.referencedSourceVertexCount, original.positions.size());
    EXPECT_GT(stats.normalDifferences.differentVertexCount, 0u);
    EXPECT_GT(stats.normalDifferences.maxComponentAbsoluteDifference, 1e-3);
    EXPECT_EQ(stats.protectedVertexCount, 0u);
    ASSERT_GT(primitive.meshletLodLevels.size(), 1u);
    const auto roots = rootCutSize(primitive);
    EXPECT_GT(roots[0], 0u);
    EXPECT_GT(roots[2], 0u);
    EXPECT_LT(roots[2], original.triangleCount / 4);
    expectLodAttributePreservation(original, primitive);
}

struct AttributeFixture {
    std::filesystem::path directory = std::filesystem::temp_directory_path() /
        ("MetallicAttributes-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Json root;
    explicit AttributeFixture(RenderPrimitive p = mirroredQuad())
    {
        std::filesystem::create_directories(directory);
        std::ofstream binary(directory / "mesh.bin", std::ios::binary);
        for (const auto& v : p.positions) { binary.write(reinterpret_cast<const char*>(&v.x), 12); }
        for (const auto& v : p.normals) { binary.write(reinterpret_cast<const char*>(&v.x), 12); }
        for (const auto& v : p.texcoords0) { binary.write(reinterpret_cast<const char*>(&v.x), 8); }
        binary.write(reinterpret_cast<const char*>(p.indices.data()), p.indices.size() * 4);
        root = Json::parse(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1,2,3]}],
            "nodes":[{"mesh":0},{"mesh":1},{"mesh":2},{"mesh":3}],
            "buffers":[{"uri":"mesh.bin","byteLength":152}],
            "bufferViews":[{"buffer":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":48},
                           {"buffer":0,"byteOffset":96,"byteLength":32},{"buffer":0,"byteOffset":128,"byteLength":24}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-1,0,0],"max":[1,1,0]},
                         {"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},
                         {"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"},
                         {"bufferView":3,"componentType":5125,"count":6,"type":"SCALAR"}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]}],
            "materials":[{"name":"first"},{"name":"second"}]})");
        const auto mesh = root["meshes"][0];
        for (int i = 1; i < 4; ++i) { root["meshes"].push_back(mesh); }
        root["meshes"][2]["primitives"][0]["material"] = 1;
        root["accessors"].push_back(root["accessors"][2]);
        root["meshes"][3]["primitives"][0]["attributes"]["TEXCOORD_0"] = 4;
    }
    std::filesystem::path save()
    {
        const auto path = directory / "scene.gltf";
        std::ofstream file(path); file << root.dump(); return path;
    }
};

// Match the precision of the page under test, without decoding the source
// through the meshlet builder. The reference cook computes missing tangents
// from quantized positions and UVs, then encodes the normal/tangent pair.
RenderPrimitive referenceAttributes(const RenderPrimitive& source)
{
    RenderPrimitive p;
    p.mode = source.mode;
    p.positions = source.positions;
    p.normals = source.normals;
    p.texcoords0 = source.texcoords0;
    for (auto& position : p.positions) {
        canonicalizeMeshletStreamReferenceVertex(&position.x, nullptr, nullptr, nullptr);
    }
    for (auto& uv : p.texcoords0) {
        canonicalizeMeshletStreamReferenceVertex(nullptr, nullptr, &uv.x, nullptr);
    }
    if (source.hasAuthoredTangents) {
        p.tangents = source.tangents;
    } else {
        p.indices = source.indices;
        generateMissingTangents(p);
    }
    for (size_t v = 0; v < p.positions.size(); ++v) {
        canonicalizeMeshletStreamReferenceVertex(nullptr, p.normals.empty() ? nullptr : &p.normals[v].x,
            nullptr, p.tangents.empty() ? nullptr : &p.tangents[v].x);
    }
    return p;
}

std::set<AttributeVertexKey> residentVertexKeys(const RenderPrimitive& source)
{
    std::set<AttributeVertexKey> vertices;
    for (uint32_t v = 0; v < source.positions.size(); ++v) {
        vertices.insert(attributeVertexKey(source, v));
    }
    return vertices;
}

void expectResidentVertexTuples(const Scene& resident, const MeshletStreamAsset& asset)
{
    std::string reason;
    ASSERT_GT(asset.primitiveCount(), 0u);
    for (uint32_t geometry = 0; geometry < asset.primitiveCount(); ++geometry) {
        SCOPED_TRACE(geometry);
        const auto instance = std::find_if(asset.instances().begin(), asset.instances().end(),
            [&](const auto& i) { return i.primitiveIndex == geometry; });
        ASSERT_NE(instance, asset.instances().end());
        const auto& source = resident.renderPrimitives()[resident.renderNodes()[instance->renderNodeIndex].renderPrimitiveIndex];
        std::set<AttributeVertexKey> rawVertices, referenceVertices;
        const auto& primitive = asset.primitives()[geometry];
        ASSERT_GT(primitive.pageCount, 0u);
        for (uint32_t page = primitive.pageOffset; page < primitive.pageOffset + primitive.pageCount; ++page) {
            const bool reference = asset.pages()[page].compressionMode ==
                static_cast<uint32_t>(MeshletStreamPayloadCompression::Reference);
            auto& vertices = reference ? referenceVertices : rawVertices;
            if (vertices.empty()) {
                vertices = reference ? residentVertexKeys(referenceAttributes(source)) : residentVertexKeys(source);
            }
            std::vector<uint8_t> scratch; std::span<const uint8_t> bytes;
            ASSERT_TRUE(decodeMeshletStreamPayloadForDevice(asset.pages()[page], asset.pagePayload(page), scratch, bytes, reason)) << reason;
            MeshletStreamPayloadHeader h; std::memcpy(&h, bytes.data(), sizeof(h));
            ASSERT_EQ(bool(h.attributeFlags & kMeshletStreamPayloadAttributeNormal), !source.normals.empty());
            ASSERT_EQ(bool(h.attributeFlags & kMeshletStreamPayloadAttributeTexcoord0), !source.texcoords0.empty());
            ASSERT_EQ(bool(h.attributeFlags & kMeshletStreamPayloadAttributeTangent), !source.tangents.empty());
            for (uint32_t v = 0; v < h.vertexCount; ++v) {
                AttributeVertexKey key{}; std::memcpy(key.data(), bytes.data() + h.positionOffsetBytes + v * 12, 12);
                if (h.attributeFlags & kMeshletStreamPayloadAttributeNormal) { std::memcpy(key.data()+3, bytes.data()+h.normalOffsetBytes+v*16, 12); }
                if (h.attributeFlags & kMeshletStreamPayloadAttributeTexcoord0) { std::memcpy(key.data()+6, bytes.data()+h.texcoord0OffsetBytes+v*8, 8); }
                if (h.attributeFlags & kMeshletStreamPayloadAttributeTangent) { std::memcpy(key.data()+8, bytes.data()+h.tangentOffsetBytes+v*16, 16); }
                ASSERT_TRUE(vertices.contains(key)) << "Resident and stream attribute tuple differ, page " << page << " vertex " << v;
            }
        }
    }
}

TEST(GeometryAttributes, CompactUploadPreservesGeometryUVAndDiskPayload)
{
    // Quantizing this slope moves the generated tangent across an angular
    // bin. Encoding the original tangent directly would miss that change.
    auto quad = mirroredQuad();
    quad.positions[1].y = 0.949064f;
    quad.texcoords0[1].x = 0.859175f;
    auto raw = quad;
    generateMissingTangents(raw);
    auto tangent = raw.tangents[1];
    canonicalizeMeshletStreamReferenceVertex(nullptr, &raw.normals[1].x, nullptr, &tangent.x);
    const auto quantized = referenceAttributes(quad);
    ASSERT_NE(std::memcmp(&tangent.x, &quantized.tangents[1].x, 3 * sizeof(float)), 0);
    for (auto compression : {MeshletStreamPayloadCompression::None,
            MeshletStreamPayloadCompression::ByteRle, MeshletStreamPayloadCompression::Reference}) {
        SCOPED_TRACE(uint32_t(compression));
        AttributeFixture fixture(quad);
        const auto source = fixture.save();
        const auto cache = fixture.directory / "compact.bin";
        std::string reason;
        ASSERT_TRUE(buildMeshletStreamAssetOffline({.sourcePath=source,.outputPath=cache,
            .compressionMode=compression},reason)) << reason;
        MeshletStreamAsset original, compact;
        ASSERT_TRUE(original.open(cache,reason)) << reason;
        Scene resident;
        ASSERT_TRUE(resident.load(source)) << resident.lastLoadResult().error;
        ASSERT_NO_FATAL_FAILURE(expectResidentVertexTuples(resident, original));
        ASSERT_TRUE(compact.open(cache,reason)) << reason;
        ASSERT_TRUE(compact.compactShadingForDevice(reason)) << reason;
        uint64_t saved = 0;
        for (uint32_t page=0; page<original.pageCount(); ++page) {
            std::vector<uint8_t> aStorage,bStorage;
            std::span<const uint8_t> a,b;
            ASSERT_TRUE(decodeMeshletStreamPayloadForDevice(original.pages()[page],original.pagePayload(page),aStorage,a,reason)) << reason;
            ASSERT_TRUE(decodeMeshletStreamPayloadForDevice(compact.pages()[page],compact.pagePayload(page),bStorage,b,reason)) << reason;
            MeshletStreamPayloadHeader ah,bh;
            std::memcpy(&ah,a.data(),sizeof(ah)); std::memcpy(&bh,b.data(),sizeof(bh));
            ASSERT_EQ(b.size(),meshletStreamDevicePayloadSize(compact.pages()[page]));
            EXPECT_TRUE(validateMeshletStreamDeviceHeader(bh,compact.pages()[page],reason)) << reason;
            ASSERT_LT(b.size(),a.size()); saved += a.size()-b.size();
            EXPECT_EQ(bh.normalFormat,uint32_t(MeshletStreamPayloadFormat::OctahedralNormal));
            EXPECT_EQ(bh.tangentFormat,uint32_t(MeshletStreamPayloadFormat::OctahedralTangent));
            EXPECT_EQ(std::memcmp(a.data()+ah.positionOffsetBytes,b.data()+bh.positionOffsetBytes,ah.vertexCount*12u),0);
            EXPECT_EQ(std::memcmp(a.data()+ah.texcoord0OffsetBytes,b.data()+bh.texcoord0OffsetBytes,ah.vertexCount*8u),0);
            EXPECT_EQ(std::memcmp(a.data()+ah.clusterOffsetBytes,b.data()+bh.clusterOffsetBytes,ah.clusterCount*sizeof(MeshletStreamPayloadCluster)),0);
            EXPECT_EQ(std::memcmp(a.data()+ah.triangleOffsetBytes,b.data()+bh.triangleOffsetBytes,ah.triangleIndexCount),0);
            for (uint32_t v=0; v<ah.vertexCount; ++v) {
                float w; uint32_t packed;
                std::memcpy(&w,a.data()+ah.tangentOffsetBytes+v*16u+12u,4);
                std::memcpy(&packed,b.data()+bh.tangentOffsetBytes+v*4u,4);
                EXPECT_EQ((packed & 0x40000000u)!=0,w<0);
            }
            MeshletStreamPayloadHeader disk;
            std::memcpy(&disk,compact.pagePayload(page).data(),sizeof(disk));
            EXPECT_EQ(disk.normalFormat,uint32_t(MeshletStreamPayloadFormat::Float32x4));
            if (compression == MeshletStreamPayloadCompression::None) {
                std::vector<uint8_t> damaged(compact.pagePayload(page).begin(),compact.pagePayload(page).end());
                disk.normalOffsetBytes=disk.positionOffsetBytes; std::memcpy(damaged.data(),&disk,sizeof(disk));
                EXPECT_FALSE(decodeMeshletStreamPayloadForDevice(compact.pages()[page],damaged,bStorage,b,reason));
                EXPECT_NE(reason.find("overlap"),std::string::npos) << reason;
            }
        }
        EXPECT_GT(saved,0u);
    }
}

TEST(GeometryAttributes, CookAttributesReuseAndResume)
{
    for (auto compression : {MeshletStreamPayloadCompression::None,
            MeshletStreamPayloadCompression::Reference}) {
        AttributeFixture fixture;
        auto source = fixture.save();
        const auto output = fixture.directory / "test.meshstream.bin";
        std::string reason;
        MeshletStreamAssetOfflineBuildDesc desc{.sourcePath = source, .outputPath = output,
            .compressionMode = compression, .maxNewGeometriesPerInvocation = 1};
        ASSERT_FALSE(buildMeshletStreamAssetOffline(desc, reason));
        EXPECT_NE(reason.find("paused"), std::string::npos) << reason;
        desc.maxNewGeometriesPerInvocation = 0;
        ASSERT_TRUE(buildMeshletStreamAssetOffline(desc, reason)) << reason;
        MeshletStreamAsset asset;
        ASSERT_TRUE(asset.open(output, reason)) << reason;
        EXPECT_TRUE(asset.isCurrentForSource(source));
        EXPECT_TRUE(asset.isRuntimeCompatibleForSource(source, reason)) << reason;
        ASSERT_EQ(asset.instances().size(), 4u);
        EXPECT_EQ(asset.primitiveCount(), 2u); // Geometry attributes define identity; material stays on each instance.
        EXPECT_EQ(asset.instances()[0].primitiveIndex, asset.instances()[1].primitiveIndex);
        EXPECT_EQ(asset.instances()[0].primitiveIndex, asset.instances()[2].primitiveIndex);
        EXPECT_NE(asset.instances()[0].materialIndex, asset.instances()[2].materialIndex);
        EXPECT_NE(asset.instances()[0].primitiveIndex, asset.instances()[3].primitiveIndex);
        std::vector<MeshletStreamAttributeValidation> validation;
        ASSERT_TRUE(validateMeshletStreamAttributes(asset, source, validation, reason)) << reason;
        for (const auto& result : validation) {
            EXPECT_EQ(result.sourceVertices, 4u); EXPECT_EQ(result.preparedVertices, 6u);
            EXPECT_EQ(result.lod0Triangles, 2u); EXPECT_GT(result.negativeTangentVertices, 0u);
        }
        // Validator must detect attribute corruption even when sizes, topology and
        // payload decoding remain valid. Mutate source UV without changing its shape.
        std::fstream binary(fixture.directory / "mesh.bin", std::ios::in | std::ios::out | std::ios::binary);
        binary.seekp(96); const float changed = 0.125f; binary.write(reinterpret_cast<const char*>(&changed), 4); binary.close();
        EXPECT_FALSE(validateMeshletStreamAttributes(asset, source, validation, reason));
    }
}

void setCookRevision(const std::filesystem::path& path, uint32_t revision)
{
    // Container v9 retains the cook revision in its final reserved header word.
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(file.is_open());
    file.seekp(212);
    file.write(reinterpret_cast<const char*>(&revision), sizeof(revision));
    ASSERT_TRUE(file.good());
}

TEST(GeometryAttributes, PreviousExactAttributeCookRequiresRecooking)
{
    AttributeFixture fixture;
    const auto source = fixture.save();
    const auto output = fixture.directory / "previous.meshstream.bin";
    std::string reason;
    ASSERT_GT(kGeometryCookRevision, 2u);
    ASSERT_TRUE(buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = output}, reason)) << reason;
    setCookRevision(output, 2);
    MeshletStreamAsset asset;
    ASSERT_TRUE(asset.open(output, reason)) << reason;
    EXPECT_FALSE(asset.isCurrentForSource(source));
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("cook revision"), std::string::npos) << reason;
    std::vector<MeshletStreamAttributeValidation> validation;
    EXPECT_TRUE(validateMeshletStreamAttributes(asset, source, validation, reason)) << reason;
    const auto binary = fixture.directory / "mesh.bin";
    const auto oldWriteTime = std::filesystem::last_write_time(binary);
    std::filesystem::last_write_time(binary, oldWriteTime + std::chrono::seconds(2));
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("dependencies"), std::string::npos) << reason;
    std::filesystem::last_write_time(binary, oldWriteTime);
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("cook revision"), std::string::npos) << reason;
    asset.close();

    setCookRevision(output, 1);
    ASSERT_TRUE(asset.open(output, reason)) << reason;
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("cook revision"), std::string::npos) << reason;
}

TEST(GeometryAttributes, StalePartialCookRevisionRestartsAllGeometries)
{
    // A matching checkpoint is the control: it must resume, while revisions
    // before exact attribute welding must rebuild even the completed geometry.
    for (uint32_t revision : {0u, 2u, kGeometryCookRevision}) {
        SCOPED_TRACE(revision);
        AttributeFixture fixture;
        const auto source = fixture.save();
        const auto output = fixture.directory / "partial.meshstream.bin";
        auto partial = output;
        partial += ".partial";
        std::string reason;
        MeshletStreamAssetOfflineBuildDesc desc{
            .sourcePath = source, .outputPath = output, .maxNewGeometriesPerInvocation = 1};
        ASSERT_FALSE(buildMeshletStreamAssetOffline(desc, reason));
        EXPECT_NE(reason.find("paused"), std::string::npos) << reason;
        ASSERT_TRUE(std::filesystem::exists(partial));
        {
            // Partial container v10 stores the cook revision in its final word.
            std::fstream checkpoint(partial, std::ios::binary | std::ios::in | std::ios::out);
            ASSERT_TRUE(checkpoint.is_open());
            checkpoint.seekg(132);
            uint32_t savedRevision = 0;
            checkpoint.read(reinterpret_cast<char*>(&savedRevision), sizeof(savedRevision));
            ASSERT_TRUE(checkpoint.good());
            ASSERT_EQ(savedRevision, kGeometryCookRevision);
            checkpoint.seekp(132);
            checkpoint.write(reinterpret_cast<const char*>(&revision), sizeof(revision));
            ASSERT_TRUE(checkpoint.good());
        }
        std::vector<uint32_t> decodedPrimitives;
        desc.maxNewGeometriesPerInvocation = 0;
        desc.progress = [&](const MeshletStreamCookProgress& progress) {
            if (std::strcmp(progress.phase, "decode") == 0) {
                decodedPrimitives.push_back(progress.sourcePrimitiveIndex);
            }
        };
        ASSERT_TRUE(buildMeshletStreamAssetOffline(desc, reason)) << reason;
        const std::vector<uint32_t> expected = revision == kGeometryCookRevision ?
            std::vector<uint32_t>{3} : std::vector<uint32_t>{0, 3};
        EXPECT_EQ(decodedPrimitives, expected);
        EXPECT_FALSE(std::filesystem::exists(partial));
        MeshletStreamAsset asset;
        ASSERT_TRUE(asset.open(output, reason)) << reason;
        EXPECT_TRUE(asset.isCurrentForSource(source));
        EXPECT_EQ(asset.primitiveCount(), 2u);
        std::vector<MeshletStreamAttributeValidation> validation;
        EXPECT_TRUE(validateMeshletStreamAttributes(asset, source, validation, reason)) << reason;
    }
}

void usePositionOnly(AttributeFixture& fixture)
{
    for (auto& mesh : fixture.root["meshes"]) {
        mesh["primitives"][0]["attributes"] = {{"POSITION", 0}};
    }
}

TEST(GeometryAttributes, LegacyPositionOnlyCookRequiresRecooking)
{
    AttributeFixture fixture;
    usePositionOnly(fixture);
    const auto source = fixture.save();
    const auto output = fixture.directory / "legacy.meshstream.bin";
    std::string reason;
    ASSERT_TRUE(buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = output}, reason)) << reason;
    setCookRevision(output, 0);
    MeshletStreamAsset asset;
    ASSERT_TRUE(asset.open(output, reason)) << reason;
    EXPECT_FALSE(asset.isCurrentForSource(source));
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("cook revision"), std::string::npos) << reason;
    asset.close();

    setCookRevision(output, kGeometryCookRevision + 1);
    ASSERT_TRUE(asset.open(output, reason)) << reason;
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("cook revision"), std::string::npos) << reason;
    asset.close();

    setCookRevision(output, kGeometryCookRevision);
    ASSERT_TRUE(asset.open(output, reason)) << reason;
    EXPECT_TRUE(asset.isCurrentForSource(source));
    EXPECT_TRUE(asset.isRuntimeCompatibleForSource(source, reason)) << reason;
    EXPECT_TRUE(reason.empty());
    const auto binary = fixture.directory / "mesh.bin";
    const auto oldWriteTime = std::filesystem::last_write_time(binary);
    std::filesystem::last_write_time(binary, oldWriteTime + std::chrono::seconds(2));
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("dependencies"), std::string::npos) << reason;
    std::filesystem::last_write_time(binary, oldWriteTime);
    EXPECT_TRUE(asset.isRuntimeCompatibleForSource(source, reason)) << reason;
    std::filesystem::last_write_time(source, std::filesystem::last_write_time(source) + std::chrono::seconds(2));
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("dependencies"), std::string::npos) << reason;
}

TEST(GeometryAttributes, LegacyAttributedCookStillRequiresRecooking)
{
    AttributeFixture fixture;
    const auto source = fixture.save();
    const auto output = fixture.directory / "legacy.meshstream.bin";
    std::string reason;
    ASSERT_TRUE(buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = output}, reason)) << reason;
    setCookRevision(output, 0);
    MeshletStreamAsset asset;
    ASSERT_TRUE(asset.open(output, reason)) << reason;
    EXPECT_FALSE(asset.isCurrentForSource(source));
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("cook revision"), std::string::npos) << reason;
}

TEST(GeometryAttributes, LegacyGPUInstancingRequiresRecookingEvenWithoutAttributes)
{
    AttributeFixture fixture;
    usePositionOnly(fixture);
    fixture.root["nodes"][0]["extensions"]["EXT_mesh_gpu_instancing"]["attributes"] = {{"TRANSLATION", 0}};
    const auto source = fixture.save();
    const auto output = fixture.directory / "legacy.meshstream.bin";
    std::string reason;
    ASSERT_TRUE(buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = output}, reason)) << reason;
    setCookRevision(output, 0);
    MeshletStreamAsset asset;
    ASSERT_TRUE(asset.open(output, reason)) << reason;
    EXPECT_FALSE(asset.isRuntimeCompatibleForSource(source, reason));
    EXPECT_NE(reason.find("cook revision"), std::string::npos) << reason;
}

TEST(GeometryAttributes, RejectsBrokenAttributesInsteadOfDroppingThem)
{
    AttributeFixture fixture;
    fixture.root["accessors"][1]["count"] = 3;
    std::string reason;
    EXPECT_FALSE(buildMeshletStreamAssetOffline({.sourcePath = fixture.save(), .outputPath = fixture.directory / "broken.bin"}, reason));
    EXPECT_NE(reason.find("NORMAL accessor"), std::string::npos) << reason;
    auto p = mirroredQuad(); p.texcoords0[0].x = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(validateGeometryAttributes(p, reason));
    AttributeFixture morph;
    morph.root["meshes"][1]["primitives"][0]["targets"] = {{{"POSITION", 0}}};
    EXPECT_FALSE(buildMeshletStreamAssetOffline({.sourcePath = morph.save(), .outputPath = morph.directory / "morph.bin"}, reason));
    EXPECT_NE(reason.find("static attributes"), std::string::npos) << reason;
}

TEST(GeometryAttributes, SourceUVEditsInvalidateResidentCache)
{
    AttributeFixture fixture;
    const auto path = fixture.save();
    Scene first;
    ASSERT_TRUE(first.load(path)) << first.lastLoadResult().error;
    ASSERT_TRUE(first.lastLoadResult().meshletCacheSaved);
    Scene repeat;
    ASSERT_TRUE(repeat.load(path));
    EXPECT_TRUE(repeat.lastLoadResult().meshletCacheLoaded);
    std::fstream binary(fixture.directory / "mesh.bin", std::ios::in | std::ios::out | std::ios::binary);
    binary.seekp(96); const float uv = 0.05f; binary.write(reinterpret_cast<const char*>(&uv), 4); binary.close();
    Scene changed;
    ASSERT_TRUE(changed.load(path));
    EXPECT_FALSE(changed.lastLoadResult().meshletCacheLoaded);
}

TEST(GeometryAttributes, ZorahProbesMatchIndependentResidentImport)
{
    const char* manifestPath = std::getenv("METALLIC_ZORAH_Z2_PROBES");
    if (!manifestPath) { GTEST_SKIP() << "Set METALLIC_ZORAH_Z2_PROBES to cooked probes.json"; }
    std::ifstream manifestFile(manifestPath);
    const auto manifest = Json::parse(manifestFile);
    AttributeFixture fixture;
    uint32_t compared = 0;
    for (const auto& probe : manifest["probes"]) {
        if (!probe["cookRecommended"].get<bool>()) { continue; }
        SCOPED_TRACE(probe["name"].get<std::string>());
        const std::filesystem::path sourcePath(probe["path"].get<std::string>());
        std::ifstream input(sourcePath); auto root = Json::parse(input);
        std::vector<uint8_t> decoded;
        // Independent reference path: decode raw views, then let the ordinary
        // TinyGLTF resident reader interpret accessors and normalized values.
        for (auto& view : root["bufferViews"]) {
            const auto ext = view.value("extensions", Json::object()).value("EXT_meshopt_compression", Json());
            const auto& stored = ext.is_null() ? view : ext;
            const auto bufferPath = sourcePath.parent_path() / root["buffers"][stored["buffer"].get<size_t>()]["uri"].get<std::string>();
            std::ifstream file(bufferPath, std::ios::binary);
            ASSERT_TRUE(file.good());
            std::vector<uint8_t> bytes(stored["byteLength"].get<size_t>());
            file.seekg(stored.value("byteOffset", uint64_t(0)));
            ASSERT_TRUE(file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()));
            decoded.resize((decoded.size() + 15) & ~size_t(15));
            const size_t offset = decoded.size(), size = view["byteLength"].get<size_t>();
            decoded.resize(offset + size);
            auto* destination = decoded.data() + offset;
            if (ext.is_null()) { ASSERT_EQ(bytes.size(), size); std::memcpy(destination, bytes.data(), size); }
            else {
                const size_t count = ext["count"], stride = ext["byteStride"];
                const std::string mode = ext["mode"], filter = ext.value("filter", "NONE");
                ASSERT_EQ(count * stride, size);
                int result = -1;
                if (mode == "ATTRIBUTES") { result = meshopt_decodeVertexBuffer(destination, count, stride, bytes.data(), bytes.size()); }
                if (mode == "TRIANGLES") { result = meshopt_decodeIndexBuffer(destination, count, stride, bytes.data(), bytes.size()); }
                if (mode == "INDICES") { result = meshopt_decodeIndexSequence(destination, count, stride, bytes.data(), bytes.size()); }
                ASSERT_EQ(result, 0);
                if (filter == "OCTAHEDRAL") { meshopt_decodeFilterOct(destination, count, stride); }
                else if (filter == "QUATERNION") { meshopt_decodeFilterQuat(destination, count, stride); }
                else if (filter == "EXPONENTIAL") { meshopt_decodeFilterExp(destination, count, stride); }
                else { ASSERT_EQ(filter, "NONE"); }
            }
            view["buffer"] = 0; view["byteOffset"] = offset; view.erase("extensions");
        }
        const auto name = probe["name"].get<std::string>();
        root["buffers"] = {{{"uri", name + ".bin"}, {"byteLength", decoded.size()}}};
        for (const char* field : {"extensionsUsed", "extensionsRequired"}) {
            auto& list = root[field];
            list.erase(std::remove(list.begin(), list.end(), Json("EXT_meshopt_compression")), list.end());
        }
        { std::ofstream file(fixture.directory / (name + ".bin"), std::ios::binary); file.write(reinterpret_cast<const char*>(decoded.data()), decoded.size()); }
        const auto referencePath = fixture.directory / (name + ".gltf");
        { std::ofstream file(referencePath); file << root.dump(); }
        Scene resident;
        ASSERT_TRUE(resident.load(referencePath)) << resident.lastLoadResult().error;
        auto assetPath = sourcePath; assetPath.replace_extension("meshstream.bin");
        MeshletStreamAsset asset; std::string reason;
        ASSERT_TRUE(asset.open(assetPath, reason)) << reason;
        ASSERT_NO_FATAL_FAILURE(expectResidentVertexTuples(resident, asset));
        ++compared;
    }
    EXPECT_GT(compared, 0u) << "No cooked geometry selected by the Zorah probe manifest";
}
} // namespace

namespace {
using namespace metallic::scene;

TEST(PositionEncoding, SharedGridPreservesSeamsAcrossOriginsAndLods)
{
    const std::array<float, 3>                seam{0.1234567f, -0.7654321f, 3.1415927f};
    const std::array<std::array<float, 3>, 2> a{seam, {-3.f, -2.f, -1.f}};
    const std::array<std::array<float, 3>, 2> b{seam, {-7.f, -4.f, -9.f}};
    for(int exponent : {-16, -17}) {
        PositionGrid ga, gb;
        ASSERT_TRUE(makePositionGrid(a, exponent, ga));
        ASSERT_TRUE(makePositionGrid(b, exponent, gb));
        EXPECT_NE(ga.origin[0], gb.origin[0]);
        PackedPosition64 pa, pb;
        ASSERT_TRUE(packPosition64(seam, ga, pa));
        ASSERT_TRUE(packPosition64(seam, gb, pb));
        std::array<float, 3> da, db;
        ASSERT_TRUE(unpackPosition64(pa, ga, da));
        ASSERT_TRUE(unpackPosition64(pb, gb, db));
        EXPECT_EQ(std::memcmp(da.data(), db.data(), sizeof(da)), 0);
        EXPECT_NE(std::memcmp(da.data(), seam.data(), sizeof(da)), 0);
        // A raw-FP32 fallback at only one side WOULD open this seam.
    }
}

TEST(PositionEncoding, RandomRoundTripHasBoundedErrorAndExactIntegerEndpoints)
{
    std::mt19937                          random(20260929);
    std::uniform_real_distribution<float> distribution(-7.f, 7.f);
    for(int exponent : {-16, -17}) {
        PositionGrid grid{{int32_t(-7 / std::ldexp(1.f, exponent)), int32_t(-7 / std::ldexp(1.f, exponent)),
                           int32_t(-7 / std::ldexp(1.f, exponent))},
                          exponent};
        for(uint32_t i = 0; i < 100000; ++i) {
            std::array<float, 3> p{distribution(random), distribution(random), distribution(random)}, d;
            PackedPosition64     packed;
            ASSERT_TRUE(packPosition64(p, grid, packed));
            ASSERT_TRUE(unpackPosition64(packed, grid, d));
            double squared = 0;
            for(uint32_t axis = 0; axis < 3; ++axis) {
                squared += std::pow(double(p[axis]) - d[axis], 2);
            }
            EXPECT_LE(std::sqrt(squared), positionGridErrorBound(exponent));
        }
    }
    for(int exponent : {-30, 30}) {
        for(int32_t q : {-kPositionGridIntegerLimit, kPositionGridIntegerLimit}) {
            PositionGrid grid{{q, q, q}, exponent};
            std::array<float, 3> p{std::ldexp(float(q), exponent), std::ldexp(float(q), exponent), std::ldexp(float(q), exponent)}, d;
            PackedPosition64 packed;
            ASSERT_TRUE(packPosition64(p, grid, packed));
            ASSERT_TRUE(unpackPosition64(packed, grid, d));
            EXPECT_EQ(p, d);
        }
    }
    PositionGrid         grid{{-1048576, -1048576, -1048576}, -16};
    std::array<float, 3> p{1048575.f / 65536, 1048575.f / 65536, 1048575.f / 65536}, d;
    PackedPosition64     packed;
    ASSERT_TRUE(packPosition64(p, grid, packed));
    EXPECT_EQ(packed.low, 0xffffffffu);
    EXPECT_EQ(packed.high, 0x7fffffffu);
    ASSERT_TRUE(unpackPosition64(packed, grid, d));
    EXPECT_EQ(p, d);
}

TEST(PositionEncoding, RejectsInvalidInputsWithoutPublishingPartialResults)
{
    PositionGrid     grid{{0, 0, 0}, -16};
    PackedPosition64 packed{42, 43};
    EXPECT_FALSE(packPosition64({std::numeric_limits<float>::quiet_NaN(), 0, 0}, grid, packed));
    EXPECT_FALSE(packPosition64({std::numeric_limits<float>::infinity(), 0, 0}, grid, packed));
    EXPECT_FALSE(packPosition64({-1, 0, 0}, grid, packed));
    EXPECT_FALSE(packPosition64({32, 0, 0}, grid, packed));
    EXPECT_EQ(packed.low, 42u);
    EXPECT_EQ(packed.high, 43u);
    grid.exponent = 31;
    EXPECT_FALSE(packPosition64({0, 0, 0}, grid, packed));
    grid.exponent = -16;
    std::array<float, 3> decoded{1, 2, 3};
    EXPECT_FALSE(unpackPosition64({0, 0x80000000u}, grid, decoded));
    grid.origin[0] = kPositionGridIntegerLimit;
    EXPECT_FALSE(unpackPosition64({1, 0}, grid, decoded));
    EXPECT_EQ(decoded, (std::array<float, 3>{1, 2, 3}));
    EXPECT_FALSE(makePositionGrid({}, -16, grid));
    std::array<std::array<float, 3>, 2> tooWide{{{0, 0, 0}, {32, 0, 0}}};
    EXPECT_FALSE(makePositionGrid(tooWide, -16, grid));
}

TEST(PositionEncoding, ThinTrianglesNeedTopologyAdmissionBeyondVertexError)
{
    PositionGrid                              grid{{0, 0, 0}, -16};
    const std::array<std::array<float, 3>, 3> triangle{{{0, 0, 0}, {1, 0, 0}, {0, 1e-6f, 0}}};
    std::array<std::array<float, 3>, 3>       decoded;
    for(uint32_t i = 0; i < 3; ++i) {
        PackedPosition64 packed;
        ASSERT_TRUE(packPosition64(triangle[i], grid, packed));
        ASSERT_TRUE(unpackPosition64(packed, grid, decoded[i]));
    }
    EXPECT_NE(triangle[0], triangle[2]);
    EXPECT_EQ(decoded[0], decoded[2]);  // A bounded position error alone cannot accept a codec.
}
}  // namespace

namespace {
struct EncodingMesh
{
    std::vector<std::array<float, 3>> positions{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {.41234567f, .53456789f, 0}};
    std::vector<uint32_t>        indices{0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4};
    PositionEncodingClusterInput input(uint64_t id, uint64_t space = 0, uint32_t lod = 0) const
    {
        return {id, space, lod, positions, indices};
    }
};
TEST(AdaptivePositionEncoding, RefinesSharedDomainAcrossLodsAndPreservesBoundary)
{
    EncodingMesh a, b;
    b.positions[4] = {.61234567f, .73456789f, 0};
    // Keep the requested precision representable by 21-bit local offsets.
    for(auto* mesh : {&a, &b}) {
        for(auto& p : mesh->positions) {
            for(auto& v : p) {
                v *= .125f;
            }
        }
    }
    const std::array                inputs{a.input(40, 0, 0), b.input(20, 0, 3)};
    AdaptivePositionEncodingOptions options;
    options.maxPositionError = 1e-7;
    AdaptivePositionEncodingPlan plan;
    std::string                  reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason)) << reason;
    ASSERT_EQ(plan.domains.size(), 1u);
    ASSERT_TRUE(plan.domains[0].packed);
    EXPECT_EQ(plan.domains[0].domainId, 20u);
    EXPECT_LT(plan.domains[0].exponent, -14);
    EXPECT_EQ(plan.clusters[0].grid.exponent, plan.clusters[1].grid.exponent);
    for(size_t c = 0; c < inputs.size(); ++c) {
        const auto& result = plan.clusters[c];
        EXPECT_LE(result.measuredPositionError, options.maxPositionError);
        EXPECT_GE(result.positionErrorBound, result.measuredPositionError);
        for(size_t v = 0; v < 4; ++v) {
            std::array<float, 3> decoded;
            ASSERT_TRUE(unpackPosition64(result.vertices[v], result.grid, decoded));
            EXPECT_EQ(decoded, inputs[c].positions[v]);
            EXPECT_TRUE(result.protectedVertices[v]);
        }
        EXPECT_FALSE(result.protectedVertices[4]);
    }
}
TEST(AdaptivePositionEncoding, TransitiveFallbackIsIndependentOfInputOrder)
{
    EncodingMesh a, b, c, isolated;
    // a--b--c; exact coordinate keys connect even across different LODs.
    for(auto& p : b.positions) {
        p[0] += 1;
    }
    for(auto& p : c.positions) {
        p[0] += 2;
    }
    c.positions[2][0] = 3.1415927f;  // Cannot preserve this boundary under this policy.
    for(auto& p : isolated.positions) {
        p[0] += 8;
    }
    std::array                      inputs{a.input(9), b.input(7, 0, 1), c.input(3, 0, 2), isolated.input(11)};
    AdaptivePositionEncodingOptions options;
    options.finestExponent = -18;
    AdaptivePositionEncodingPlan plan;
    std::string                  reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason));
    ASSERT_EQ(plan.domains.size(), 2u);
    for(size_t i = 0; i < 3; ++i) {
        EXPECT_FALSE(plan.clusters[i].packed);
        EXPECT_EQ(plan.clusters[i].domainId, 3u);
        EXPECT_TRUE(plan.clusters[i].vertices.empty());
        EXPECT_EQ(plan.clusters[i].positionErrorBound, 0);
    }
    EXPECT_TRUE(plan.clusters[3].packed);
    std::reverse(inputs.begin(), inputs.end());
    AdaptivePositionEncodingPlan reverse;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, reverse, reason));
    for(size_t i = 0; i < inputs.size(); ++i) {
        EXPECT_EQ(plan.clusters[i].domainId, reverse.clusters[inputs.size() - 1 - i].domainId);
        EXPECT_EQ(plan.clusters[i].packed, reverse.clusters[inputs.size() - 1 - i].packed);
        EXPECT_EQ(plan.clusters[i].grid.exponent, reverse.clusters[inputs.size() - 1 - i].grid.exponent);
    }
}
TEST(AdaptivePositionEncoding, UnmatchedTJunctionAndDifferentSpacesStayAuthored)
{
    EncodingMesh a, b;
    // A point on a different tessellation of the same edge must not drift.
    b.positions = {{0, 0, 0}, {.1234567f, 0, 0}, {1, 0, 0}, {1, -1, 0}, {0, -1, 0}};
    b.indices   = {0, 4, 1, 1, 4, 3, 1, 3, 2};
    std::array                      inputs{a.input(1, 0), b.input(2, 0)};
    AdaptivePositionEncodingOptions options;
    options.finestExponent = -18;
    AdaptivePositionEncodingPlan plan;
    std::string                  reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason));
    EXPECT_FALSE(plan.clusters[0].packed);
    EXPECT_FALSE(plan.clusters[1].packed);
    inputs[1].coordinateSpace = 99;
    const std::array links{PositionEncodingBoundaryLink{1, 2}};
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, links, {}, plan, reason));
    ASSERT_EQ(plan.domains.size(), 1u);
    EXPECT_FALSE(plan.domains[0].packed);
    EXPECT_TRUE(plan.domains[0].rejectionReasons & uint32_t(PositionEncodingRejection::CoordinateSpace));
}
TEST(AdaptivePositionEncoding, InvalidInputDoesNotPublishAndSignedZeroJoins)
{
    EncodingMesh a, b;
    b.positions[0][0] = -0.f;
    std::array                   inputs{a.input(8), b.input(4)};
    AdaptivePositionEncodingPlan plan;
    std::string                  reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, {}, plan, reason));
    ASSERT_EQ(plan.domains.size(), 1u);
    EXPECT_EQ(plan.domains[0].domainId, 4u);
    const auto previousCount = plan.clusters.size();
    b.indices[0]             = 1000;
    EXPECT_FALSE(planAdaptivePositionEncoding(inputs, {}, {}, plan, reason));
    EXPECT_FALSE(reason.empty());
    EXPECT_EQ(plan.clusters.size(), previousCount);
    b.indices[0]        = 0;
    inputs[1].clusterId = inputs[0].clusterId;
    EXPECT_FALSE(planAdaptivePositionEncoding(inputs, {}, {}, plan, reason));
    inputs[1].clusterId = 4;
    const std::array badLink{PositionEncodingBoundaryLink{4, 100}};
    EXPECT_FALSE(planAdaptivePositionEncoding(inputs, badLink, {}, plan, reason));
    AdaptivePositionEncodingOptions invalid;
    invalid.maxPositionError = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(planAdaptivePositionEncoding(inputs, {}, invalid, plan, reason));
}
TEST(AdaptivePositionEncoding, DegenerateAndNonManifoldEdgesAreProtected)
{
    EncodingMesh mesh;
    mesh.positions.push_back({.3333333f, .3333333f, 0});
    mesh.indices.insert(mesh.indices.end(), {5, 5, 5, 0, 1, 4});
    const std::array                inputs{mesh.input(1)};
    AdaptivePositionEncodingOptions options;
    options.finestExponent = -18;
    AdaptivePositionEncodingPlan plan;
    std::string                  reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason));
    EXPECT_TRUE(plan.clusters[0].protectedVertices[5]);
    EXPECT_TRUE(plan.clusters[0].protectedVertices[4]);
    EXPECT_FALSE(plan.clusters[0].packed);
}
TEST(AdaptivePositionEncoding, ThinInteriorTriangleCannotCollapseOrReverse)
{
    EncodingMesh mesh;
    // Four exact outer corners, with a tiny interior fan. Coarse grids flatten
    // its Z displacement and alter face normals; candidate must refine/fallback.
    mesh.positions[4] = {.5f, 1e-6f, 1e-7f};
    const std::array                inputs{mesh.input(1)};
    AdaptivePositionEncodingOptions options;
    options.finestExponent = -16;
    AdaptivePositionEncodingPlan plan;
    std::string                  reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason));
    EXPECT_FALSE(plan.clusters[0].packed);
    EXPECT_TRUE(plan.domains[0].rejectionReasons
                & (uint32_t(PositionEncodingRejection::Topology) | uint32_t(PositionEncodingRejection::Normal)));
}

TEST(AdaptivePositionEncoding, PreservesDuplicatedInteriorAndOpenEdgesAcrossIndependentGrids)
{
    namespace fixture = metallic::tests::positions;
    auto fine         = fixture::makePatch(42, 0);
    auto other        = fixture::makePatch(17, 1);
    // Same position is shared *inside* both clusters. Make the second cluster
    // large enough to require a different exponent.
    other.positions[40] = fine.positions[40];
    for(auto& p : other.positions) {
        if(p[0] > 0.5f) {
            p[0] = 0.5f + (p[0] - 0.5f) * 5.0f;
        }
    }
    const std::vector<fixture::Cluster> clusters{std::move(fine), std::move(other)};
    const auto                          inputs = fixture::inputs(clusters);
    AdaptivePositionEncodingPlan        plan;
    std::string                         reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, {}, plan, reason)) << reason;
    ASSERT_EQ(plan.domains.size(), 1u);
    EXPECT_FALSE(plan.domains.front().packed);
    EXPECT_NE(plan.domains.front().rejectionReasons & uint32_t(PositionEncodingRejection::Boundary), 0u);

    const AdaptivePositionEncodingOptions allow{.allowLiterals = true};
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, allow, plan, reason)) << reason;
    ASSERT_EQ(plan.domains.size(), 2u);
    for(size_t i = 0; i < inputs.size(); ++i) {
        const auto& encoded = plan.clusters[i];
        ASSERT_TRUE(encoded.packed);
        ASSERT_EQ(encoded.literalMasks.size(), 3u);
        ASSERT_TRUE(encoded.protectedVertices[40]);
        EXPECT_NE(encoded.literalMasks[1] & (1u << 8), 0u);
        EXPECT_LT(encoded.payloadBytes(), inputs[i].positions.size_bytes());
        const auto decoded = fixture::decode(encoded);
        EXPECT_EQ(decoded[40], inputs[i].positions[40]);
        EXPECT_TRUE(encoded.rebuildNormalCone);
        for(size_t v = 0; v < decoded.size(); ++v) {
            if(encoded.protectedVertices[v]) {
                EXPECT_EQ(decoded[v], inputs[i].positions[v]);
            }
        }
    }
    EXPECT_NE(plan.clusters[0].grid.exponent, plan.clusters[1].grid.exponent);
    const std::array links{PositionEncodingBoundaryLink{42, 17}};
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, links, allow, plan, reason));
    ASSERT_EQ(plan.domains.size(), 1u);
    ASSERT_TRUE(plan.domains[0].packed);
    EXPECT_EQ(plan.clusters[0].grid.exponent, plan.clusters[1].grid.exponent);
}

TEST(AdaptivePositionEncoding, ChargesMasksAndLiteralsBeforePublishing)
{
    EncodingMesh                 mesh;
    const std::array             input{mesh.input(1)};
    AdaptivePositionEncodingPlan plan;
    std::string                  reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(input, {}, {.allowLiterals = true}, plan, reason)) << reason;
    // Five vertices: 16 byte grid + one mask + 40 packed bytes equals 60 FP32 bytes.
    ASSERT_EQ(plan.domains.size(), 1u);
    EXPECT_FALSE(plan.domains[0].packed);
    EXPECT_NE(plan.domains[0].rejectionReasons & uint32_t(PositionEncodingRejection::NoSavings), 0u);
    EXPECT_TRUE(plan.clusters[0].vertices.empty());
    EXPECT_TRUE(plan.clusters[0].literalMasks.empty());
    EXPECT_TRUE(plan.clusters[0].literalZ.empty());
    EXPECT_EQ(plan.clusters[0].measuredPositionError, 0.);
    EXPECT_FALSE(plan.clusters[0].rebuildNormalCone);
}

TEST(AdaptivePositionEncoding, ExactNonUnitFacesMeetZeroAnglePolicy)
{
    EncodingMesh mesh;
    mesh.positions[4] = {0.5f, 0.5f, 0.5f};
    AdaptivePositionEncodingOptions exact{.maxPositionError = 0, .maxNormalAngleDegrees = 0, .maxRelativeAreaError = 0};
    const std::array                input{mesh.input(13)};
    AdaptivePositionEncodingPlan    plan;
    std::string                     reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(input, {}, exact, plan, reason)) << reason;
    ASSERT_TRUE(plan.clusters.front().packed);
    EXPECT_FALSE(plan.clusters.front().rebuildNormalCone);
    EXPECT_FALSE(planAdaptivePositionEncoding({}, {}, exact, plan, reason));
    EXPECT_EQ(plan.clusters.front().domainId, 13u);
    mesh.positions[4][1] = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(planAdaptivePositionEncoding(input, {}, exact, plan, reason));
    EXPECT_EQ(plan.clusters.front().domainId, 13u);
}

TEST(AdaptivePositionEncoding, LiteralRepairsRecheckNeighbouringTriangles)
{
    namespace fixture = metallic::tests::positions;
    auto patch        = fixture::makePatch(4, 0);
    for(auto& p : patch.positions) {
        p[2] = 0;
    }
    // 39 and 40 move by the same amount. Their shared edge initially keeps
    // its length. Restoring 39 to fix the area of the 38-39 fan shortens the
    // next edge by about 10%, requiring a second validation round.
    const float step       = std::ldexp(1.f, -16);
    patch.positions[38][0] = .375f - step;
    patch.positions[39][0] = .375f + .1f * step;
    patch.positions[40][0] = patch.positions[39][0] + step;
    const std::vector<fixture::Cluster> owned{std::move(patch)};
    const auto                          inputs = fixture::inputs(owned);
    AdaptivePositionEncodingOptions     options{.coarsestExponent = -16, .finestExponent = -16};
    AdaptivePositionEncodingPlan        plan;
    std::string                         reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason)) << reason;
    EXPECT_FALSE(plan.domains[0].packed);
    EXPECT_NE(plan.domains[0].rejectionReasons & uint32_t(PositionEncodingRejection::Area), 0u);
    options.allowLiterals = true;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason)) << reason;
    const auto& encoded = plan.clusters[0];
    ASSERT_TRUE(encoded.packed);
    EXPECT_EQ(encoded.literalZ.size(), 2u);
    EXPECT_EQ(encoded.literalMasks[1], (1u << 7) | (1u << 8));
    EXPECT_EQ(fixture::decode(encoded), owned[0].positions);
    EXPECT_FALSE(encoded.rebuildNormalCone);
}

TEST(AdaptivePositionEncoding, LiteralOutliersDoNotShiftTheOriginOrCollapseFaces)
{
    namespace fixture = metallic::tests::positions;
    auto patch        = fixture::makePatch(4, 0);
    for(auto& p : patch.positions) {
        p[2] = 0;
    }
    patch.positions[40][1] = patch.positions[31][1] + 1e-6f;
    patch.positions[70][2] = 100000.f;
    const std::vector<fixture::Cluster> owned{std::move(patch)};
    const auto                          inputs = fixture::inputs(owned);
    AdaptivePositionEncodingPlan        plan;
    const AdaptivePositionEncodingOptions options{.coarsestExponent = -16, .finestExponent = -16, .allowLiterals = true};
    std::string reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason)) << reason;
    const auto& encoded = plan.clusters.front();
    ASSERT_TRUE(encoded.packed);
    EXPECT_EQ(encoded.literalZ.size(), 2u);
    EXPECT_EQ(encoded.literalMasks[1], 1u << 8);
    EXPECT_EQ(encoded.literalMasks[2], 1u << 6);
    EXPECT_EQ(fixture::decode(encoded), owned[0].positions);
}

TEST(AdaptivePositionEncoding, ZeroErrorBudgetPreservesEveryBitIncludingSignedZero)
{
    namespace fixture = metallic::tests::positions;
    auto patch        = fixture::makePatch(1, 0);
    for(auto& p : patch.positions) {
        p[2] = 0.25f;
    }
    patch.positions.front()[0] = -0.f;
    patch.positions[43][2]     = 0.1234567f;
    patch.positions.back()[1]  = 123456.f;
    std::vector<fixture::Cluster> owned{std::move(patch)};
    const auto                    inputs = fixture::inputs(owned);
    AdaptivePositionEncodingPlan  plan;
    std::string                   reason;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, {.maxPositionError = 0., .allowLiterals = true}, plan, reason)) << reason;
    const auto& item = plan.clusters.front();
    ASSERT_TRUE(item.packed);
    ASSERT_EQ(item.literalZ.size(), 3u);
    const auto decoded = fixture::decode(item);
    ASSERT_EQ(decoded.size(), inputs[0].positions.size());
    EXPECT_EQ(std::memcmp(decoded.data(), inputs[0].positions.data(), inputs[0].positions.size_bytes()), 0);
    EXPECT_EQ(item.positionErrorBound, 0.);
    EXPECT_FALSE(item.rebuildNormalCone);

    // Without literals signed zero alone still prevents a bitwise round trip.
    owned.front().positions[43][2]    = 0.25f;
    owned.front().positions.back()[1] = 1.f;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, {.maxPositionError = 0.}, plan, reason)) << reason;
    EXPECT_FALSE(plan.clusters.front().packed);
    owned.front().positions.front()[0] = 0.f;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, {.maxPositionError = 0.}, plan, reason)) << reason;
    EXPECT_TRUE(plan.clusters.front().packed);
}

TEST(AdaptivePositionEncoding, ChoosesSmallestPayloadBeforeFinestPrecision)
{
    namespace fixture = metallic::tests::positions;
    auto patch        = fixture::makePatch(4, 0);
    for(auto& p : patch.positions) {
        p[2] = 200.f;
    }
    patch.positions[40][2] = 260.f;
    const std::vector<fixture::Cluster> owned{std::move(patch)};
    const auto                          inputs = fixture::inputs(owned);
    AdaptivePositionEncodingPlan        plan;
    std::string                         reason;
    AdaptivePositionEncodingOptions     options{.coarsestExponent = -14, .finestExponent = -16, .allowLiterals = true};
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason)) << reason;
    ASSERT_TRUE(plan.domains[0].packed);
    // -14 and -15 both need zero literals. -16 would force one.
    EXPECT_EQ(plan.domains[0].exponent, -15);
    EXPECT_EQ(plan.domains[0].attemptedExponents, 3u);
    EXPECT_TRUE(plan.clusters[0].literalZ.empty());
    const auto bytes         = plan.clusters[0].payloadBytes();
    options.coarsestExponent = -16;
    ASSERT_TRUE(planAdaptivePositionEncoding(inputs, {}, options, plan, reason)) << reason;
    ASSERT_TRUE(plan.domains[0].packed);
    EXPECT_EQ(plan.clusters[0].literalZ.size(), 1u);
    EXPECT_EQ(plan.clusters[0].payloadBytes(), bytes + 4u);
    EXPECT_EQ(fixture::decode(plan.clusters[0]), owned[0].positions);
}
}  // namespace

namespace {
using namespace metallic::scene;
namespace fixture = metallic::tests::positions;
struct SharedVertex
{
    std::array<uint32_t, 5> key;
    fixture::Position       decoded;
};
using AreaVector = std::array<double, 3>;

AreaVector faceNormal(const fixture::Position& a, const fixture::Position& b, const fixture::Position& c)
{
    double x = double(b[0]) - a[0], y = double(b[1]) - a[1], z = double(b[2]) - a[2];
    double u = double(c[0]) - a[0], v = double(c[1]) - a[1], w = double(c[2]) - a[2];
    return {y * w - z * v, z * u - x * w, x * v - y * u};
}

double product(const AreaVector& a, const AreaVector& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void verifyAdaptiveFixture(const std::vector<fixture::Cluster>& owned, bool literals, const std::filesystem::path& directory)
{
    const auto                            clusters = fixture::inputs(owned);
    AdaptivePositionEncodingPlan          plan;
    std::string                           reason;
    const AdaptivePositionEncodingOptions options{.allowLiterals = literals};
    const auto                            start = std::chrono::steady_clock::now();
    ASSERT_TRUE(planAdaptivePositionEncoding(clusters, {}, options, plan, reason)) << reason;
    const double planningMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::ofstream gpu;
    uint64_t      gpuCount = 0;
    if(!directory.empty()) {
        ASSERT_TRUE(std::filesystem::create_directories(directory)) << directory;
        // POS8GPU1 contains only ordinary packed vertices. The GPU mixed
        // test consumes the source clusters and the actual masks + Z stream.
        if(!literals) {
            gpu.open(directory / "GpuInputs.bin", std::ios::binary);
            gpu.write("POS8GPU1", 8);
            gpu.write(reinterpret_cast<const char*>(&gpuCount), 8);
            ASSERT_TRUE(gpu.good());
        }
    }
    uint64_t vertices = 0, triangles = 0, packedClusters = 0, packedVertices = 0, protectedCount = 0, literalCount = 0;
    uint64_t sharedOccurrences = 0, payload = 0, moved = 0, degenerate = 0;
    double   maxError = 0, maxAngle = 0, maxArea = 0;
    std::vector<SharedVertex>   shared;
    std::map<int32_t, uint64_t> histogram;
    nlohmann::json              domains = nlohmann::json::array();
    for(const auto& domain : plan.domains) {
        domains.push_back({{"domainId", domain.domainId},
                           {"clusters", domain.clusterCount},
                           {"packed", domain.packed},
                           {"exponent", domain.exponent},
                           {"attempts", domain.attemptedExponents},
                           {"rejections", domain.rejectionReasons}});
    }
    for(size_t ci = 0; ci < clusters.size(); ++ci) {
        const auto& source   = clusters[ci];
        const auto& encoding = plan.clusters[ci];
        const auto  decoded  = encoding.packed ? fixture::decode(encoding) : owned[ci].positions;
        SCOPED_TRACE(source.clusterId);
        ASSERT_EQ(decoded.size(), source.positions.size());
        vertices += decoded.size();
        triangles += source.indices.size() / 3;
        if(encoding.packed) {
            ++packedClusters;
            packedVertices += decoded.size();
            ++histogram[encoding.grid.exponent];
            literalCount += encoding.literalZ.size();
            payload += encoding.payloadBytes();
            if(literals) {
                ASSERT_LT(encoding.payloadBytes(), source.positions.size_bytes());
            }
        } else {
            payload += source.positions.size_bytes();
        }
        for(size_t v = 0; v < decoded.size(); ++v) {
            if(gpu.is_open() && encoding.packed) {
                gpu.write(reinterpret_cast<const char*>(&source.positions[v]), 12);
                gpu.write(reinterpret_cast<const char*>(&encoding.grid), 16);
                gpu.write(reinterpret_cast<const char*>(&encoding.vertices[v]), 8);
                ++gpuCount;
            }
            if(encoding.protectedVertices[v]) {
                ++protectedCount;
                ASSERT_EQ(decoded[v], source.positions[v]);
            }
            moved += decoded[v] != source.positions[v];
            double squared = 0;
            SharedVertex sample{{uint32_t(source.coordinateSpace), uint32_t(source.coordinateSpace >> 32), 0, 0, 0}, decoded[v]};
            for(uint32_t axis = 0; axis < 3; ++axis) {
                const float p        = source.positions[v][axis];
                sample.key[axis + 2] = p == 0.f ? 0u : std::bit_cast<uint32_t>(p);
                const double diff    = double(decoded[v][axis]) - p;
                squared += diff * diff;
            }
            const double distance = std::sqrt(squared);
            maxError              = std::max(maxError, distance);
            ASSERT_LE(distance, encoding.positionErrorBound);
            ASSERT_LE(distance, options.maxPositionError);
            shared.push_back(sample);
        }
        for(size_t t = 0; t < source.indices.size(); t += 3) {
            const auto   a = source.indices[t], b = source.indices[t + 1], c = source.indices[t + 2];
            const auto   before    = faceNormal(source.positions[a], source.positions[b], source.positions[c]);
            const auto   after     = faceNormal(decoded[a], decoded[b], decoded[c]);
            const double oldLength = std::sqrt(product(before, before));
            const double newLength = std::sqrt(product(after, after));
            if(oldLength == 0) {
                ++degenerate;
                ASSERT_EQ(newLength, 0.);
                continue;
            }
            ASSERT_GT(newLength, 0.);
            ASSERT_GT(product(before, after), 0.);
            if(before != after) {
                const double cosine = product(before, after) / (oldLength * newLength);
                maxAngle = std::max(maxAngle, std::acos(std::clamp(cosine, -1., 1.)) * 180 / std::numbers::pi);
                maxArea  = std::max(maxArea, std::abs(newLength - oldLength) / oldLength);
            }
        }
    }
    ASSERT_LE(maxAngle, options.maxNormalAngleDegrees);
    ASSERT_LE(maxArea, options.maxRelativeAreaError);
    std::ranges::sort(shared, {}, &SharedVertex::key);
    for(size_t i = 1; i < shared.size(); ++i) {
        if(shared[i].key == shared[i - 1].key) {
            ++sharedOccurrences;
            ASSERT_EQ(shared[i].decoded, shared[i - 1].decoded);
        }
    }
    if(directory.empty()) {
        EXPECT_GT(sharedOccurrences, 0u);
        EXPECT_EQ(packedClusters, literals ? clusters.size() : 0u);
        EXPECT_EQ(literals, moved > 0);
        EXPECT_EQ(literals, literalCount > 0);
        return;
    }
    if(gpu.is_open()) {
        gpu.seekp(8);
        gpu.write(reinterpret_cast<const char*>(&gpuCount), 8);
        gpu.close();
        ASSERT_TRUE(gpu.good());
    }
    nlohmann::json exponents = nlohmann::json::object();
    for(auto [e, n] : histogram) {
        exponents[std::to_string(e)] = n;
    }
    const nlohmann::json report{{"clusters", clusters.size()},
                                {"vertices", vertices},
                                {"triangles", triangles},
                                {"domains", plan.domains.size()},
                                {"packedClusters", packedClusters},
                                {"fallbackClusters", clusters.size() - packedClusters},
                                {"packedVertices", packedVertices},
                                {"protectedVertexOccurrences", protectedCount},
                                {"literalVertices", literalCount},
                                {"movedVertices", moved},
                                {"sharedOccurrences", sharedOccurrences},
                                {"originalDegenerateTriangles", degenerate},
                                {"maxPositionError", maxError},
                                {"maxNormalAngleDegrees", maxAngle},
                                {"maxRelativeAreaError", maxArea},
                                {"positionPayloadBytes", payload},
                                {"positionPayloadSavingsBeforePageAlignment", int64_t(vertices) * 12 - int64_t(payload)},
                                {"exponentClusters", exponents},
                                {"planningMs", planningMs},
                                {"gpuRecords", gpuCount},
                                {"domainDetails", domains},
                                {"options",
                                 {{"coarsestExponent", options.coarsestExponent},
                                  {"finestExponent", options.finestExponent},
                                  {"maxPositionError", options.maxPositionError},
                                  {"maxNormalAngleDegrees", options.maxNormalAngleDegrees},
                                  {"maxRelativeAreaError", options.maxRelativeAreaError},
                                  {"allowLiterals", options.allowLiterals}}},
                                {"scope", "Offline admission only. Excludes page alignment, residency and acceleration structures."}};
    std::ofstream out(directory / "Report.json");
    out << report.dump(2);
    out.close();
    ASSERT_TRUE(out.good());
}

TEST(AdaptivePositionFixture, PayloadAdmissionAndBoundaryReadback)
{
    const char* input  = std::getenv("METALLIC_ADAPTIVE_POSITION8_FIXTURE");
    const char* output = std::getenv("METALLIC_ADAPTIVE_POSITION8_OUTPUT");
    ASSERT_EQ(input != nullptr, output != nullptr) << "Set both adaptive fixture paths";
    if(input) {
        ASSERT_NE(*input, '\0');
        ASSERT_NE(*output, '\0');
        const auto clusters = fixture::readClusters(input);
        ASSERT_NO_FATAL_FAILURE(verifyAdaptiveFixture(clusters, false, output));
        ASSERT_NO_FATAL_FAILURE(verifyAdaptiveFixture(clusters, true, std::filesystem::path(output) / "Literals"));
    } else {
        const std::vector<fixture::Cluster> clusters{fixture::makePatch(1, 0), fixture::makePatch(2, 1)};
        ASSERT_NO_FATAL_FAILURE(verifyAdaptiveFixture(clusters, false, {}));
        ASSERT_NO_FATAL_FAILURE(verifyAdaptiveFixture(clusters, true, {}));
    }
}

}  // namespace
