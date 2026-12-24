#include "SceneTestsInternal.h"
#include "Runtime/Scene/MeshletStreamGPUCodec.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef DeviceCapabilities
#undef DeviceCapabilities
#endif
#endif

namespace metallic::scene_tests_detail {

void expectMeshletPrimitiveExact(
    const metallic::scene::RenderPrimitive& actual,
    const metallic::scene::RenderPrimitive& expected)
{
    const auto scalar = [](float a, float b) {
        EXPECT_EQ(std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b));
    };
    const auto vector3 = [&](const float3& a, const float3& b) {
        scalar(a.x, b.x); scalar(a.y, b.y); scalar(a.z, b.z);
    };
    const auto bounds = [&](const metallic::scene::Bounds& a, const metallic::scene::Bounds& b) {
        EXPECT_EQ(a.valid, b.valid);
        vector3(a.min, b.min); vector3(a.max, b.max);
    };
    const auto cluster = [&](const metallic::scene::MeshletCluster& a,
        const metallic::scene::MeshletCluster& b) {
        EXPECT_EQ(a.vertexOffset, b.vertexOffset); EXPECT_EQ(a.vertexCount, b.vertexCount);
        EXPECT_EQ(a.triangleOffset, b.triangleOffset); EXPECT_EQ(a.triangleCount, b.triangleCount);
        EXPECT_EQ(a.lodLevel, b.lodLevel); EXPECT_EQ(a.lodGroupChildIndex, b.lodGroupChildIndex);
        EXPECT_EQ(a.lodGroupIndex, b.lodGroupIndex); EXPECT_EQ(a.refinedGroupIndex, b.refinedGroupIndex);
        scalar(a.lodError, b.lodError); bounds(a.bounds, b.bounds);
        vector3(a.boundingSphereCenter, b.boundingSphereCenter);
        scalar(a.boundingSphereRadius, b.boundingSphereRadius);
        vector3(a.coneApex, b.coneApex); vector3(a.coneAxis, b.coneAxis);
        scalar(a.coneCutoff, b.coneCutoff); EXPECT_EQ(a.packedCone, b.packedCone);
    };
    EXPECT_EQ(actual.name, expected.name);
    EXPECT_EQ(actual.meshIndex, expected.meshIndex);
    EXPECT_EQ(actual.primitiveIndex, expected.primitiveIndex);
    EXPECT_EQ(actual.materialIndex, expected.materialIndex);
    EXPECT_EQ(actual.mode, expected.mode);
    EXPECT_EQ(actual.vertexCount, expected.vertexCount);
    EXPECT_EQ(actual.indexCount, expected.indexCount);
    EXPECT_EQ(actual.triangleCount, expected.triangleCount);
    EXPECT_EQ(actual.hasAuthoredNormals, expected.hasAuthoredNormals);
    EXPECT_EQ(actual.hasAuthoredTangents, expected.hasAuthoredTangents);
    bounds(actual.localBounds, expected.localBounds);
    ASSERT_EQ(actual.positions.size(), expected.positions.size());
    ASSERT_EQ(actual.normals.size(), expected.normals.size());
    ASSERT_EQ(actual.tangents.size(), expected.tangents.size());
    ASSERT_EQ(actual.texcoords0.size(), expected.texcoords0.size());
    for (size_t index = 0; index < actual.positions.size(); ++index) {
        vector3(actual.positions[index], expected.positions[index]);
    }
    for (size_t index = 0; index < actual.normals.size(); ++index) {
        vector3(actual.normals[index], expected.normals[index]);
    }
    for (size_t index = 0; index < actual.tangents.size(); ++index) {
        const auto& a = actual.tangents[index]; const auto& b = expected.tangents[index];
        scalar(a.x, b.x); scalar(a.y, b.y); scalar(a.z, b.z); scalar(a.w, b.w);
    }
    for (size_t index = 0; index < actual.texcoords0.size(); ++index) {
        scalar(actual.texcoords0[index].x, expected.texcoords0[index].x);
        scalar(actual.texcoords0[index].y, expected.texcoords0[index].y);
    }
    EXPECT_EQ(actual.indices, expected.indices);
    EXPECT_EQ(actual.meshletVertices, expected.meshletVertices);
    EXPECT_EQ(actual.meshletTriangles, expected.meshletTriangles);
    EXPECT_EQ(actual.meshletLodVertices, expected.meshletLodVertices);
    EXPECT_EQ(actual.meshletLodTriangles, expected.meshletLodTriangles);
    ASSERT_EQ(actual.meshletClusters.size(), expected.meshletClusters.size());
    ASSERT_EQ(actual.meshletLodClusters.size(), expected.meshletLodClusters.size());
    ASSERT_EQ(actual.meshletLodLevels.size(), expected.meshletLodLevels.size());
    ASSERT_EQ(actual.meshletLodGroups.size(), expected.meshletLodGroups.size());
    for (size_t index = 0; index < actual.meshletClusters.size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "base cluster " << index);
        cluster(actual.meshletClusters[index], expected.meshletClusters[index]);
    }
    for (size_t index = 0; index < actual.meshletLodClusters.size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "LOD cluster " << index);
        cluster(actual.meshletLodClusters[index], expected.meshletLodClusters[index]);
    }
    for (size_t index = 0; index < actual.meshletLodLevels.size(); ++index) {
        const auto& a = actual.meshletLodLevels[index]; const auto& b = expected.meshletLodLevels[index];
        EXPECT_EQ(a.groupOffset, b.groupOffset); EXPECT_EQ(a.groupCount, b.groupCount);
        EXPECT_EQ(a.clusterOffset, b.clusterOffset); EXPECT_EQ(a.clusterCount, b.clusterCount);
        scalar(a.minBoundingSphereRadius, b.minBoundingSphereRadius);
        scalar(a.minMaxQuadricError, b.minMaxQuadricError);
    }
    for (size_t index = 0; index < actual.meshletLodGroups.size(); ++index) {
        const auto& a = actual.meshletLodGroups[index]; const auto& b = expected.meshletLodGroups[index];
        EXPECT_EQ(a.clusterOffset, b.clusterOffset); EXPECT_EQ(a.clusterCount, b.clusterCount);
        EXPECT_EQ(a.lodLevel, b.lodLevel); bounds(a.bounds, b.bounds);
        vector3(a.boundingSphereCenter, b.boundingSphereCenter);
        scalar(a.boundingSphereRadius, b.boundingSphereRadius); scalar(a.maxQuadricError, b.maxQuadricError);
    }
}

} // namespace metallic::scene_tests_detail

namespace {
namespace scene_meshlet_tests {
using namespace metallic::scene_tests_detail;

void testMeshletLodPartition(const std::filesystem::path& directory)
{
    metallic::scene::Scene scene;
    const std::filesystem::path gltfPath = writeMeshletLodGridScene(directory);
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    ASSERT_EQ(scene.renderPrimitives().size(), 1u);

    const metallic::scene::RenderPrimitive& primitive = scene.renderPrimitives().front();
    EXPECT_GT(primitive.meshletClusters.size(), 1u);
    EXPECT_GT(primitive.meshletLodLevels.size(), 1u);
    EXPECT_GT(primitive.meshletLodGroups.size(), 1u);
    EXPECT_GT(primitive.meshletLodClusters.size(), primitive.meshletClusters.size());
    EXPECT_EQ(scene.stats().meshletLodLevelCount, primitive.meshletLodLevels.size());
    EXPECT_EQ(scene.stats().meshletLodGroupCount, primitive.meshletLodGroups.size());
    EXPECT_EQ(scene.stats().meshletLodClusterCount, primitive.meshletLodClusters.size());
    EXPECT_EQ(scene.stats().meshletLodVertexReferenceCount, primitive.meshletLodVertices.size());
    EXPECT_EQ(scene.stats().meshletLodTriangleIndexCount, primitive.meshletLodTriangles.size());

    uint32_t expectedGroupOffset = 0;
    uint32_t expectedClusterOffset = 0;
    for (size_t levelIndex = 0; levelIndex < primitive.meshletLodLevels.size(); ++levelIndex) {
        const metallic::scene::MeshletLODLevel& level = primitive.meshletLodLevels[levelIndex];
        EXPECT_EQ(level.groupOffset, expectedGroupOffset);
        EXPECT_EQ(level.clusterOffset, expectedClusterOffset);
        EXPECT_GT(level.groupCount, 0u);
        EXPECT_GT(level.clusterCount, 0u);
        EXPECT_GT(level.minBoundingSphereRadius, 0.0f);
        expectedGroupOffset += level.groupCount;
        expectedClusterOffset += level.clusterCount;
    }
    EXPECT_EQ(expectedGroupOffset, primitive.meshletLodGroups.size());
    EXPECT_EQ(expectedClusterOffset, primitive.meshletLodClusters.size());

    for (size_t groupIndex = 0; groupIndex < primitive.meshletLodGroups.size(); ++groupIndex) {
        const metallic::scene::MeshletLODGroup& group = primitive.meshletLodGroups[groupIndex];
        ASSERT_LT(group.lodLevel, primitive.meshletLodLevels.size());
        EXPECT_TRUE(group.bounds.valid);
        EXPECT_GT(group.boundingSphereRadius, 0.0f);
        ASSERT_LE(
            static_cast<size_t>(group.clusterOffset) + group.clusterCount,
            primitive.meshletLodClusters.size());

        const metallic::scene::MeshletLODLevel& level = primitive.meshletLodLevels[group.lodLevel];
        EXPECT_GE(groupIndex, level.groupOffset);
        EXPECT_LT(groupIndex, static_cast<size_t>(level.groupOffset) + level.groupCount);

        for (uint32_t childIndex = 0; childIndex < group.clusterCount; ++childIndex) {
            const metallic::scene::MeshletCluster& cluster =
                primitive.meshletLodClusters[static_cast<size_t>(group.clusterOffset) + childIndex];
            EXPECT_EQ(cluster.lodLevel, group.lodLevel);
            EXPECT_EQ(cluster.lodGroupIndex, static_cast<int32_t>(groupIndex));
            EXPECT_EQ(cluster.lodGroupChildIndex, childIndex);
            EXPECT_GT(cluster.vertexCount, 0u);
            EXPECT_GT(cluster.triangleCount, 0u);
            EXPECT_LE(cluster.vertexCount, 128u);
            EXPECT_LE(cluster.triangleCount, 128u);
            EXPECT_TRUE(cluster.bounds.valid);
            EXPECT_TRUE(
                cluster.refinedGroupIndex == metallic::scene::kInvalidSceneIndex ||
                static_cast<size_t>(cluster.refinedGroupIndex) < primitive.meshletLodGroups.size());
            ASSERT_LE(
                static_cast<size_t>(cluster.vertexOffset) + cluster.vertexCount,
                primitive.meshletLodVertices.size());
            ASSERT_LE(
                static_cast<size_t>(cluster.triangleOffset) + static_cast<size_t>(cluster.triangleCount) * 3u,
                primitive.meshletLodTriangles.size());
            for (uint32_t vertex = 0; vertex < cluster.vertexCount; ++vertex) {
                EXPECT_LT(
                    primitive.meshletLodVertices[static_cast<size_t>(cluster.vertexOffset) + vertex],
                    primitive.positions.size());
            }
            for (uint32_t index = 0; index < cluster.triangleCount * 3u; ++index) {
                EXPECT_LT(
                    primitive.meshletLodTriangles[static_cast<size_t>(cluster.triangleOffset) + index],
                    cluster.vertexCount);
            }
        }
    }
}

void expectClusterMetadataEqual(
    const metallic::scene::MeshletCluster& actual,
    const metallic::scene::MeshletCluster& expected,
    const std::string& label)
{
    EXPECT_EQ(actual.vertexOffset, expected.vertexOffset) << label;
    EXPECT_EQ(actual.vertexCount, expected.vertexCount) << label;
    EXPECT_EQ(actual.triangleOffset, expected.triangleOffset) << label;
    EXPECT_EQ(actual.triangleCount, expected.triangleCount) << label;
    EXPECT_EQ(actual.lodLevel, expected.lodLevel) << label;
    EXPECT_EQ(actual.lodGroupChildIndex, expected.lodGroupChildIndex) << label;
    EXPECT_EQ(actual.lodGroupIndex, expected.lodGroupIndex) << label;
    EXPECT_EQ(actual.refinedGroupIndex, expected.refinedGroupIndex) << label;
    EXPECT_TRUE(nearlyEqual(actual.lodError, expected.lodError)) << label;
    EXPECT_TRUE(actual.bounds.valid == expected.bounds.valid) << label;
    expectVec3(actual.bounds.min, expected.bounds.min, label + " bounds min");
    expectVec3(actual.bounds.max, expected.bounds.max, label + " bounds max");
    expectVec3(actual.boundingSphereCenter, expected.boundingSphereCenter, label + " center");
    EXPECT_TRUE(nearlyEqual(actual.boundingSphereRadius, expected.boundingSphereRadius)) << label;
    expectVec3(actual.coneApex, expected.coneApex, label + " cone apex");
    expectVec3(actual.coneAxis, expected.coneAxis, label + " cone axis");
    EXPECT_TRUE(nearlyEqual(actual.coneCutoff, expected.coneCutoff)) << label;
    EXPECT_EQ(actual.packedCone, expected.packedCone) << label;
}

void testMeshletPersistence(const std::filesystem::path& directory)
{
    const std::filesystem::path persistenceDirectory = directory / "meshlet_persistence";
    std::filesystem::create_directories(persistenceDirectory);
    const std::filesystem::path gltfPath = writeMeshletLodGridScene(persistenceDirectory);
    std::filesystem::path cachePath = gltfPath;
    cachePath += ".meshlets.bin";
    std::filesystem::remove(cachePath);

    metallic::scene::Scene generatedScene;
    ASSERT_TRUE(generatedScene.load(gltfPath)) << generatedScene.lastLoadResult().error;
    EXPECT_FALSE(generatedScene.lastLoadResult().meshletCacheLoaded);
    EXPECT_TRUE(generatedScene.lastLoadResult().meshletCacheSaved);
    EXPECT_EQ(generatedScene.lastLoadResult().meshletCachePath, cachePath);
    ASSERT_TRUE(std::filesystem::exists(cachePath));
    EXPECT_GT(std::filesystem::file_size(cachePath), 0u);

    metallic::scene::Scene cachedScene;
    ASSERT_TRUE(cachedScene.load(gltfPath)) << cachedScene.lastLoadResult().error;
    EXPECT_TRUE(cachedScene.lastLoadResult().meshletCacheLoaded);
    EXPECT_FALSE(cachedScene.lastLoadResult().meshletCacheSaved);
    EXPECT_EQ(cachedScene.lastLoadResult().meshletCachePath, cachePath);

    EXPECT_EQ(cachedScene.stats().meshletClusterCount, generatedScene.stats().meshletClusterCount);
    EXPECT_EQ(cachedScene.stats().meshletVertexReferenceCount, generatedScene.stats().meshletVertexReferenceCount);
    EXPECT_EQ(cachedScene.stats().meshletTriangleIndexCount, generatedScene.stats().meshletTriangleIndexCount);
    EXPECT_EQ(cachedScene.stats().meshletLodLevelCount, generatedScene.stats().meshletLodLevelCount);
    EXPECT_EQ(cachedScene.stats().meshletLodGroupCount, generatedScene.stats().meshletLodGroupCount);
    EXPECT_EQ(cachedScene.stats().meshletLodClusterCount, generatedScene.stats().meshletLodClusterCount);
    ASSERT_EQ(cachedScene.renderPrimitives().size(), generatedScene.renderPrimitives().size());

    const metallic::scene::RenderPrimitive& generated = generatedScene.renderPrimitives().front();
    const metallic::scene::RenderPrimitive& cached = cachedScene.renderPrimitives().front();
    EXPECT_EQ(cached.meshletVertices, generated.meshletVertices);
    EXPECT_EQ(cached.meshletTriangles, generated.meshletTriangles);
    EXPECT_EQ(cached.meshletLodVertices, generated.meshletLodVertices);
    EXPECT_EQ(cached.meshletLodTriangles, generated.meshletLodTriangles);
    ASSERT_EQ(cached.meshletClusters.size(), generated.meshletClusters.size());
    ASSERT_EQ(cached.meshletLodClusters.size(), generated.meshletLodClusters.size());
    expectClusterMetadataEqual(cached.meshletClusters.front(), generated.meshletClusters.front(), "first meshlet");
    expectClusterMetadataEqual(cached.meshletLodClusters.back(), generated.meshletLodClusters.back(), "last LOD meshlet");
}

// Recovery fixtures need two actual cook jobs. Exact accessor/material aliases
// are now reused; give each job its own accessor identity while sharing bytes.
void makeCookJobsDistinct(const std::filesystem::path& path)
{
    std::ifstream input(path);
    auto root = nlohmann::json::parse(input);
    input.close();
    for (size_t m = 1; m < root["meshes"].size(); ++m) {
        for (auto& primitive : root["meshes"][m]["primitives"]) {
            const auto accessor = root["accessors"][primitive["indices"].get<size_t>()];
            primitive["indices"] = root["accessors"].size();
            root["accessors"].push_back(accessor);
        }
    }
    std::ofstream output(path); output << root.dump();
}

void testMeshletStreamAsset(const std::filesystem::path& directory)
{
    const std::filesystem::path streamDirectory = directory / "meshlet_streamasset";
    std::filesystem::create_directories(streamDirectory);
    const std::filesystem::path gltfPath = writeMeshletLodGridScene(streamDirectory);
    const std::filesystem::path streamAssetPath = metallic::scene::meshletStreamAssetPathFor(gltfPath);
    std::filesystem::remove(streamAssetPath);

    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    ASSERT_GT(scene.stats().meshletLodGroupCount, 0u);

    std::string reason;
    ASSERT_TRUE(metallic::scene::buildMeshletStreamAsset(
        metallic::scene::MeshletStreamAssetBuildDesc{
            .scene = &scene,
            .sourcePath = gltfPath,
            .outputPath = streamAssetPath,
        },
        reason)) << reason;
    ASSERT_TRUE(std::filesystem::exists(streamAssetPath));
    EXPECT_GT(std::filesystem::file_size(streamAssetPath), 0u);

    metallic::scene::MeshletStreamAsset asset;
    ASSERT_TRUE(asset.open(streamAssetPath, reason)) << reason;
    EXPECT_TRUE(asset.isCurrentForSource(gltfPath));
    ASSERT_EQ(asset.primitiveCount(), 1u);
    ASSERT_GE(asset.instanceCount(), 1u);
    ASSERT_EQ(asset.geometryCount(), 1u);
    ASSERT_GT(asset.lodLevelCount(), 1u);
    ASSERT_GT(asset.pageCount(), 1u);
    ASSERT_EQ(asset.groupCount(), asset.pageCount());
    ASSERT_GT(asset.nodeCount(), asset.groupCount());
    ASSERT_GT(asset.maxPagePayloadBytes(), 0u);
    ASSERT_EQ(asset.pagePayloadOffsets().size(), asset.pageCount());

    const metallic::scene::MeshletStreamPrimitiveInfo& primitive = asset.primitives().front();
    EXPECT_EQ(primitive.renderPrimitiveIndex, 0u);
    EXPECT_GT(primitive.fallbackPageCount, 0u);
    EXPECT_EQ(primitive.groupCount, primitive.pageCount);
    EXPECT_EQ(primitive.fallbackGroupCount, primitive.fallbackPageCount);
    EXPECT_EQ(primitive.groupOffset, primitive.pageOffset);
    EXPECT_EQ(primitive.fallbackGroupOffset, primitive.fallbackPageOffset);
    EXPECT_EQ(primitive.nodeOffset, 0u);
    EXPECT_EQ(primitive.nodeCount, asset.nodeCount());
    const metallic::scene::MeshletStreamGeometryInfo& geometry = asset.geometries().front();
    EXPECT_EQ(geometry.primitiveIndex, 0u);
    EXPECT_EQ(geometry.renderPrimitiveIndex, primitive.renderPrimitiveIndex);
    EXPECT_EQ(geometry.pageOffset, primitive.pageOffset);
    EXPECT_EQ(geometry.pageCount, primitive.pageCount);
    EXPECT_EQ(geometry.pagePayloadOffsetTableOffset, primitive.pageOffset);
    EXPECT_EQ(geometry.pagePayloadOffsetTableCount, primitive.pageCount);
    ASSERT_EQ(asset.geometryPagePayloadOffsets(0).size(), primitive.pageCount);
    uint32_t minLodPageCount = std::numeric_limits<uint32_t>::max();
    for (uint32_t lod = 0; lod < primitive.lodLevelCount; ++lod) {
        const metallic::scene::MeshletStreamLODLevelInfo& level =
            asset.lodLevels()[primitive.lodLevelOffset + lod];
        minLodPageCount = std::min(minLodPageCount, level.pageCount);
    }
    EXPECT_EQ(primitive.fallbackPageCount, minLodPageCount);

    bool foundOriginalCluster = false;
    bool foundRefinedCluster = false;
    bool foundTerminalGroup = false;
    for (uint32_t groupIndex = 0; groupIndex < asset.groupCount(); ++groupIndex) {
        const metallic::scene::MeshletStreamGroupInfo& group = asset.groups()[groupIndex];
        foundTerminalGroup = foundTerminalGroup ||
            group.maxQuadricError == metallic::scene::kMeshletStreamTerminalGroupError;
        ASSERT_LT(group.pageIndex, asset.pageCount());
        const metallic::scene::MeshletStreamPageInfo& groupPage = asset.pages()[group.pageIndex];
        EXPECT_EQ(group.primitiveIndex, groupPage.primitiveIndex);
        EXPECT_EQ(group.lodLevel, groupPage.lodLevel);
        EXPECT_EQ(group.clusterCount, groupPage.clusterCount);
        EXPECT_EQ(groupPage.lodGroupIndex, groupIndex);
        EXPECT_EQ(groupPage.primitiveGroupOffset, primitive.groupOffset);
        std::vector<uint8_t> groupDecodeStorage;
        std::span<const uint8_t> groupPayload;
        ASSERT_TRUE(metallic::scene::decodeMeshletStreamPayloadForDevice(
            groupPage,
            asset.pagePayload(group.pageIndex),
            groupDecodeStorage,
            groupPayload,
            reason)) << reason;
        metallic::scene::MeshletStreamPayloadHeader groupHeader;
        std::memcpy(&groupHeader, groupPayload.data(), sizeof(groupHeader));
        ASSERT_EQ(groupHeader.clusterCount, group.clusterCount);
        const auto* groupClusters =
            reinterpret_cast<const metallic::scene::MeshletStreamPayloadCluster*>(
                groupPayload.data() + groupHeader.clusterOffsetBytes);
        for (uint32_t clusterIndex = 0; clusterIndex < group.clusterCount; ++clusterIndex) {
            const uint32_t refinedGroupIndex = groupClusters[clusterIndex].refinedGroupIndex;
            ASSERT_LT(group.clusterRefinedOffset + clusterIndex, asset.refinedGroups().size());
            EXPECT_EQ(asset.refinedGroups()[group.clusterRefinedOffset + clusterIndex], refinedGroupIndex);
            if (refinedGroupIndex == metallic::scene::kMeshletStreamInvalidGroupIndex) {
                foundOriginalCluster = true;
                continue;
            }
            foundRefinedCluster = true;
            EXPECT_GE(refinedGroupIndex, primitive.groupOffset);
            EXPECT_LT(refinedGroupIndex, groupIndex);
        }
    }
    EXPECT_TRUE(foundOriginalCluster);
    EXPECT_TRUE(foundRefinedCluster);
    EXPECT_TRUE(foundTerminalGroup);

    // Terminal groups are the complete DAG root set, not a single coarsest LOD range.
    std::vector<uint8_t> hasParent(asset.groupCount(), 0);
    for (uint32_t refined : asset.refinedGroups()) {
        if (refined != metallic::scene::kMeshletStreamInvalidGroupIndex) {
            ASSERT_LT(refined, hasParent.size());
            hasParent[refined] = 1;
        }
    }
    std::vector<uint32_t> expectedTerminals;
    for (uint32_t groupIndex = 0; groupIndex < asset.groupCount(); ++groupIndex) {
        const bool terminal = hasParent[groupIndex] == 0;
        EXPECT_EQ((asset.groups()[groupIndex].flags & metallic::scene::kMeshletStreamGroupTerminal) != 0, terminal);
        if (terminal) {
            expectedTerminals.push_back(groupIndex);
        }
    }
    EXPECT_EQ(std::vector<uint32_t>(asset.terminalGroups().begin(), asset.terminalGroups().end()), expectedTerminals);
    EXPECT_EQ(std::vector<uint32_t>(asset.primitiveTerminalGroups(0).begin(),
        asset.primitiveTerminalGroups(0).end()), expectedTerminals);
    EXPECT_TRUE(asset.primitiveTerminalGroups(asset.primitiveCount()).empty());

    ASSERT_LT(primitive.nodeOffset, asset.nodeCount());
    const metallic::scene::MeshletStreamNodeInfo& hierarchyRoot = asset.nodes()[primitive.nodeOffset];
    EXPECT_EQ(hierarchyRoot.primitiveIndex, 0u);
    EXPECT_EQ(hierarchyRoot.groupIndex, metallic::scene::kMeshletStreamInvalidGroupIndex);
    EXPECT_EQ(hierarchyRoot.childCount, primitive.lodLevelCount);
    EXPECT_EQ(hierarchyRoot.lodLevel, metallic::scene::kMeshletStreamInvalidNodeIndex);
    std::vector<uint8_t> visitedNodes(asset.nodeCount(), 0);
    std::vector<uint32_t> pendingNodes{primitive.nodeOffset};
    uint32_t hierarchyLeafCount = 0;
    while (!pendingNodes.empty()) {
        const uint32_t nodeIndex = pendingNodes.back();
        pendingNodes.pop_back();
        ASSERT_GE(nodeIndex, primitive.nodeOffset);
        ASSERT_LT(nodeIndex, primitive.nodeOffset + primitive.nodeCount);
        ASSERT_EQ(visitedNodes[nodeIndex], 0u);
        visitedNodes[nodeIndex] = 1;
        const metallic::scene::MeshletStreamNodeInfo& node = asset.nodes()[nodeIndex];
        EXPECT_EQ(node.primitiveIndex, 0u);
        EXPECT_GE(node.boundsCenterRadius[3], 0.0f);
        EXPECT_GE(node.maxQuadricError, 0.0f);
        if (node.childCount == 0) {
            ++hierarchyLeafCount;
            ASSERT_LT(node.groupIndex, asset.groupCount());
            EXPECT_EQ(asset.groups()[node.groupIndex].lodLevel, node.lodLevel);
            continue;
        }
        EXPECT_EQ(node.groupIndex, metallic::scene::kMeshletStreamInvalidGroupIndex);
        ASSERT_LE(node.childCount, 32u);
        ASSERT_GE(node.childOffset, primitive.nodeOffset);
        ASSERT_LE(node.childOffset + node.childCount, primitive.nodeOffset + primitive.nodeCount);
        for (uint32_t child = 0; child < node.childCount; ++child) {
            pendingNodes.push_back(node.childOffset + child);
        }
    }
    EXPECT_EQ(
        std::count(visitedNodes.begin(), visitedNodes.end(), static_cast<uint8_t>(1)),
        primitive.nodeCount);
    EXPECT_EQ(hierarchyLeafCount, primitive.groupCount);

    for (uint32_t pageIndex = 0; pageIndex < asset.pageCount(); ++pageIndex) {
        const metallic::scene::MeshletStreamPageInfo& page = asset.pages()[pageIndex];
        EXPECT_EQ(page.payloadOffset, asset.pagePayloadOffsets()[pageIndex]);
        EXPECT_EQ(page.payloadOffset % 16u, 0u);
        EXPECT_GT(page.payloadSize, sizeof(metallic::scene::MeshletStreamPayloadHeader));
        EXPECT_EQ(page.payloadSize, page.uncompressedSize);
        EXPECT_LE(page.payloadSize, asset.maxPagePayloadBytes());
        EXPECT_EQ(
            page.compressionMode,
            static_cast<uint32_t>(metallic::scene::MeshletStreamPayloadCompression::None));
        EXPECT_TRUE((page.attributeFlags & metallic::scene::kMeshletStreamPayloadAttributePosition) != 0u);
        EXPECT_TRUE((page.attributeFlags & metallic::scene::kMeshletStreamPayloadAttributeNormal) != 0u);
        EXPECT_TRUE((page.attributeFlags & metallic::scene::kMeshletStreamPayloadAttributeTexcoord0) != 0u);
        EXPECT_TRUE((page.attributeFlags & metallic::scene::kMeshletStreamPayloadAttributeMaterial) != 0u);
        EXPECT_TRUE((page.attributeFlags & metallic::scene::kMeshletStreamPayloadAttributeTangent) != 0u);
    }

    const metallic::scene::MeshletStreamPageInfo& page = asset.pages().front();
    const std::span<const uint8_t> payload = asset.pagePayload(0);
    ASSERT_EQ(payload.size(), page.payloadSize);
    metallic::scene::MeshletStreamPayloadHeader header;
    std::memcpy(&header, payload.data(), sizeof(header));
    EXPECT_EQ(header.version, 4u);
    EXPECT_EQ(header.clusterCount, page.clusterCount);
    EXPECT_EQ(header.vertexCount, page.vertexCount);
    EXPECT_EQ(header.triangleIndexCount, page.triangleIndexCount);
    EXPECT_EQ(header.payloadByteSize, page.payloadSize);
    EXPECT_EQ(header.uncompressedPayloadByteSize, page.uncompressedSize);
    EXPECT_EQ(header.attributeFlags, page.attributeFlags);
    EXPECT_EQ(header.compressionMode, page.compressionMode);
    EXPECT_EQ(
        header.positionFormat,
        static_cast<uint32_t>(metallic::scene::MeshletStreamPayloadFormat::Float32x3));
    EXPECT_EQ(
        header.normalFormat,
        static_cast<uint32_t>(metallic::scene::MeshletStreamPayloadFormat::Float32x4));
    EXPECT_EQ(
        header.texcoord0Format,
        static_cast<uint32_t>(metallic::scene::MeshletStreamPayloadFormat::Float32x2));
    EXPECT_EQ(
        header.tangentFormat,
        static_cast<uint32_t>(metallic::scene::MeshletStreamPayloadFormat::Float32x4));
    EXPECT_EQ(
        header.materialFormat,
        static_cast<uint32_t>(metallic::scene::MeshletStreamPayloadFormat::Uint32));
    EXPECT_EQ(header.materialCount, header.clusterCount);

    ASSERT_LE(
        header.clusterOffsetBytes + header.clusterCount * sizeof(metallic::scene::MeshletStreamPayloadCluster),
        payload.size());
    ASSERT_LE(header.positionOffsetBytes + header.vertexCount * sizeof(float) * 3u, payload.size());
    ASSERT_LE(header.normalOffsetBytes + header.vertexCount * sizeof(float) * 4u, payload.size());
    ASSERT_EQ(header.tangentOffsetBytes % 16u, 0u);
    ASSERT_LE(header.tangentOffsetBytes + header.vertexCount * sizeof(float) * 4u, payload.size());
    ASSERT_LE(header.texcoord0OffsetBytes + header.vertexCount * sizeof(float) * 2u, payload.size());
    ASSERT_LE(header.materialOffsetBytes + header.materialCount * sizeof(uint32_t), payload.size());
    const auto* clusters = reinterpret_cast<const metallic::scene::MeshletStreamPayloadCluster*>(
        payload.data() + header.clusterOffsetBytes);
    const auto* materialIds = reinterpret_cast<const uint32_t*>(payload.data() + header.materialOffsetBytes);
    const metallic::scene::RenderPrimitive& sourcePrimitive = scene.renderPrimitives().front();
    ASSERT_GE(page.lodGroupIndex, primitive.groupOffset);
    const uint32_t sourceGroupIndex = page.lodGroupIndex - primitive.groupOffset;
    ASSERT_LT(sourceGroupIndex, sourcePrimitive.meshletLodGroups.size());
    const metallic::scene::MeshletLODGroup& sourceGroup =
        sourcePrimitive.meshletLodGroups[sourceGroupIndex];
    ASSERT_EQ(sourceGroup.clusterCount, header.clusterCount);
    for (uint32_t clusterIndex = 0; clusterIndex < header.clusterCount; ++clusterIndex) {
        const metallic::scene::MeshletStreamPayloadCluster& cluster = clusters[clusterIndex];
        const metallic::scene::MeshletCluster& sourceCluster =
            sourcePrimitive.meshletLodClusters[sourceGroup.clusterOffset + clusterIndex];
        ASSERT_LE(cluster.vertexOffset + cluster.vertexCount, header.vertexCount);
        ASSERT_LE(cluster.triangleOffset + cluster.triangleCount * 3u, header.triangleIndexCount);
        EXPECT_EQ(materialIds[clusterIndex], page.materialIndex);
        expectVec3(
            float3(cluster.boundingSphere[0], cluster.boundingSphere[1], cluster.boundingSphere[2]),
            sourceCluster.boundingSphereCenter,
            "stream cluster sphere center");
        EXPECT_TRUE(nearlyEqual(cluster.boundingSphere[3], sourceCluster.boundingSphereRadius));
        expectVec3(
            float3(cluster.coneApexCutoff[0], cluster.coneApexCutoff[1], cluster.coneApexCutoff[2]),
            sourceCluster.coneApex,
            "stream cluster cone apex");
        EXPECT_TRUE(nearlyEqual(cluster.coneApexCutoff[3], sourceCluster.coneCutoff));
        expectVec3(
            float3(cluster.coneAxisLodError[0], cluster.coneAxisLodError[1], cluster.coneAxisLodError[2]),
            sourceCluster.coneAxis,
            "stream cluster cone axis");
        EXPECT_TRUE(nearlyEqual(cluster.coneAxisLodError[3], sourceCluster.lodError));
        if (cluster.refinedGroupIndex != metallic::scene::kMeshletStreamInvalidGroupIndex) {
            EXPECT_GE(cluster.refinedGroupIndex, page.primitiveGroupOffset);
            EXPECT_LT(cluster.refinedGroupIndex, page.lodGroupIndex);
        }
        for (uint32_t index = 0; index < cluster.triangleCount * 3u; ++index) {
            const uint8_t localIndex = payload[header.triangleOffsetBytes + cluster.triangleOffset + index];
            EXPECT_LT(localIndex, cluster.vertexCount);
        }
    }

    const auto expectCorruptedPayloadRejected = [&asset, &reason](
                                                    uint32_t pageIndex,
                                                    const auto& corrupt,
                                                    std::string_view expectedReason) {
        ASSERT_LT(pageIndex, asset.pageCount());
        const metallic::scene::MeshletStreamPageInfo& corruptPage = asset.pages()[pageIndex];
        const std::span<const uint8_t> sourcePayload = asset.pagePayload(pageIndex);
        std::vector<uint8_t> corruptedPayload(sourcePayload.begin(), sourcePayload.end());
        metallic::scene::MeshletStreamPayloadHeader corruptHeader;
        std::memcpy(&corruptHeader, corruptedPayload.data(), sizeof(corruptHeader));
        ASSERT_GT(corruptHeader.clusterCount, 0u);
        metallic::scene::MeshletStreamPayloadCluster corruptCluster;
        std::memcpy(
            &corruptCluster,
            corruptedPayload.data() + corruptHeader.clusterOffsetBytes,
            sizeof(corruptCluster));
        corrupt(corruptedPayload, corruptHeader, corruptCluster);
        std::memcpy(
            corruptedPayload.data() + corruptHeader.clusterOffsetBytes,
            &corruptCluster,
            sizeof(corruptCluster));

        std::vector<uint8_t> decodeStorage;
        std::span<const uint8_t> decoded;
        reason.clear();
        EXPECT_FALSE(metallic::scene::decodeMeshletStreamPayloadForDevice(
            corruptPage,
            corruptedPayload,
            decodeStorage,
            decoded,
            reason));
        EXPECT_TRUE(decoded.empty());
        EXPECT_NE(reason.find(expectedReason), std::string::npos) << reason;
    };

    constexpr uint32_t kRejectedMeshletCount = 129u;
    uint32_t oversizedVertexPage = metallic::scene::kInvalidSceneIndex;
    uint32_t oversizedTrianglePage = metallic::scene::kInvalidSceneIndex;
    for (uint32_t pageIndex = 0; pageIndex < asset.pageCount(); ++pageIndex) {
        const std::span<const uint8_t> candidatePayload = asset.pagePayload(pageIndex);
        metallic::scene::MeshletStreamPayloadHeader candidateHeader;
        std::memcpy(&candidateHeader, candidatePayload.data(), sizeof(candidateHeader));
        if (candidateHeader.clusterCount == 0) {
            continue;
        }
        metallic::scene::MeshletStreamPayloadCluster candidateCluster;
        std::memcpy(
            &candidateCluster,
            candidatePayload.data() + candidateHeader.clusterOffsetBytes,
            sizeof(candidateCluster));
        if (oversizedVertexPage == metallic::scene::kInvalidSceneIndex &&
            candidateCluster.vertexOffset <= candidateHeader.vertexCount &&
            kRejectedMeshletCount <=
                candidateHeader.vertexCount - candidateCluster.vertexOffset) {
            oversizedVertexPage = pageIndex;
        }
        if (oversizedTrianglePage == metallic::scene::kInvalidSceneIndex &&
            candidateCluster.triangleOffset <= candidateHeader.triangleIndexCount &&
            static_cast<uint64_t>(kRejectedMeshletCount) * 3u <=
                candidateHeader.triangleIndexCount - candidateCluster.triangleOffset) {
            oversizedTrianglePage = pageIndex;
        }
    }
    ASSERT_NE(oversizedVertexPage, metallic::scene::kInvalidSceneIndex);
    ASSERT_NE(oversizedTrianglePage, metallic::scene::kInvalidSceneIndex);
    expectCorruptedPayloadRejected(
        oversizedVertexPage,
        [](std::vector<uint8_t>&,
           const metallic::scene::MeshletStreamPayloadHeader&,
           metallic::scene::MeshletStreamPayloadCluster& cluster) {
            cluster.vertexCount = kRejectedMeshletCount;
        },
        "cluster metadata");
    expectCorruptedPayloadRejected(
        oversizedTrianglePage,
        [](std::vector<uint8_t>&,
           const metallic::scene::MeshletStreamPayloadHeader&,
           metallic::scene::MeshletStreamPayloadCluster& cluster) {
            cluster.triangleCount = kRejectedMeshletCount;
        },
        "cluster metadata");
    expectCorruptedPayloadRejected(
        0u,
        [](std::vector<uint8_t>& corruptedPayload,
           const metallic::scene::MeshletStreamPayloadHeader& corruptHeader,
           metallic::scene::MeshletStreamPayloadCluster& cluster) {
            corruptedPayload[
                static_cast<size_t>(corruptHeader.triangleOffsetBytes) +
                cluster.triangleOffset] = static_cast<uint8_t>(cluster.vertexCount);
        },
        "triangle index");

    const auto* normals = reinterpret_cast<const float*>(payload.data() + header.normalOffsetBytes);
    const auto* tangents = reinterpret_cast<const float*>(payload.data() + header.tangentOffsetBytes);
    const auto* texcoords = reinterpret_cast<const float*>(payload.data() + header.texcoord0OffsetBytes);
    EXPECT_TRUE(nearlyEqual(normals[2], 1.0f));
    EXPECT_TRUE(nearlyEqual(normals[3], 0.0f));
    EXPECT_TRUE(std::isfinite(tangents[0]));
    EXPECT_TRUE(std::isfinite(tangents[1]));
    EXPECT_TRUE(std::isfinite(tangents[2]));
    EXPECT_TRUE(nearlyEqual(std::abs(tangents[3]), 1.0f));
    const metallic::scene::MeshletCluster& firstSourceCluster =
        sourcePrimitive.meshletLodClusters[sourceGroup.clusterOffset];
    const uint32_t firstSourceVertex =
        sourcePrimitive.meshletLodVertices[firstSourceCluster.vertexOffset];
    ASSERT_LT(firstSourceVertex, sourcePrimitive.tangents.size());
    const float4& firstSourceTangent = sourcePrimitive.tangents[firstSourceVertex];
    EXPECT_TRUE(nearlyEqual(tangents[0], firstSourceTangent.x));
    EXPECT_TRUE(nearlyEqual(tangents[1], firstSourceTangent.y));
    EXPECT_TRUE(nearlyEqual(tangents[2], firstSourceTangent.z));
    EXPECT_TRUE(nearlyEqual(tangents[3], firstSourceTangent.w));
    EXPECT_GE(texcoords[0], 0.0f);
    EXPECT_LE(texcoords[0], 1.0f);
    EXPECT_GE(texcoords[1], 0.0f);
    EXPECT_LE(texcoords[1], 1.0f);

    const std::filesystem::path compressedStreamAssetPath =
        streamDirectory / "meshlet_lod_grid.byte_rle.meshstream.bin";
    std::filesystem::remove(compressedStreamAssetPath);
    ASSERT_TRUE(metallic::scene::buildMeshletStreamAsset(
        metallic::scene::MeshletStreamAssetBuildDesc{
            .scene = &scene,
            .sourcePath = gltfPath,
            .outputPath = compressedStreamAssetPath,
            .compressionMode = metallic::scene::MeshletStreamPayloadCompression::ByteRle,
        },
        reason)) << reason;

    metallic::scene::MeshletStreamAsset compressedAsset;
    ASSERT_TRUE(compressedAsset.open(compressedStreamAssetPath, reason)) << reason;
    ASSERT_EQ(compressedAsset.pageCount(), asset.pageCount());
    ASSERT_EQ(compressedAsset.groupCount(), asset.groupCount());
    ASSERT_EQ(compressedAsset.nodeCount(), asset.nodeCount());
    const metallic::scene::MeshletStreamPageInfo& compressedPage = compressedAsset.pages().front();
    EXPECT_EQ(
        compressedPage.compressionMode,
        static_cast<uint32_t>(metallic::scene::MeshletStreamPayloadCompression::ByteRle));
    EXPECT_NE(compressedPage.payloadSize, compressedPage.uncompressedSize);
    EXPECT_EQ(compressedPage.uncompressedSize, page.uncompressedSize);

    const std::span<const uint8_t> storedCompressedPayload = compressedAsset.pagePayload(0);
    ASSERT_EQ(storedCompressedPayload.size(), compressedPage.payloadSize);
    metallic::scene::MeshletStreamPayloadHeader storedCompressedHeader;
    std::memcpy(&storedCompressedHeader, storedCompressedPayload.data(), sizeof(storedCompressedHeader));
    EXPECT_EQ(storedCompressedHeader.payloadByteSize, compressedPage.payloadSize);
    EXPECT_EQ(storedCompressedHeader.uncompressedPayloadByteSize, compressedPage.uncompressedSize);
    EXPECT_EQ(storedCompressedHeader.compressionMode, compressedPage.compressionMode);

    std::vector<uint8_t> decodedPayloadStorage;
    std::span<const uint8_t> decodedPayload;
    ASSERT_TRUE(metallic::scene::decodeMeshletStreamPayloadForDevice(
        compressedPage,
        storedCompressedPayload,
        decodedPayloadStorage,
        decodedPayload,
        reason)) << reason;
    ASSERT_EQ(decodedPayload.size(), compressedPage.uncompressedSize);
    metallic::scene::MeshletStreamPayloadHeader decodedHeader;
    std::memcpy(&decodedHeader, decodedPayload.data(), sizeof(decodedHeader));
    EXPECT_EQ(decodedHeader.payloadByteSize, compressedPage.uncompressedSize);
    EXPECT_EQ(decodedHeader.uncompressedPayloadByteSize, compressedPage.uncompressedSize);
    EXPECT_EQ(
        decodedHeader.compressionMode,
        static_cast<uint32_t>(metallic::scene::MeshletStreamPayloadCompression::None));
    ASSERT_LE(
        decodedHeader.clusterOffsetBytes +
            decodedHeader.clusterCount * sizeof(metallic::scene::MeshletStreamPayloadCluster),
        decodedPayload.size());
    ASSERT_LE(decodedHeader.positionOffsetBytes + decodedHeader.vertexCount * sizeof(float) * 3u, decodedPayload.size());
    ASSERT_LE(decodedHeader.normalOffsetBytes + decodedHeader.vertexCount * sizeof(float) * 4u, decodedPayload.size());
    ASSERT_LE(decodedHeader.tangentOffsetBytes + decodedHeader.vertexCount * sizeof(float) * 4u, decodedPayload.size());
    ASSERT_LE(decodedHeader.texcoord0OffsetBytes + decodedHeader.vertexCount * sizeof(float) * 2u, decodedPayload.size());

    // Expand a current page to the old float4 disk layout, then normalize it.
    // XYZ and every authored attribute/index must round-trip bit for bit.
    {
        auto legacyPage = page;
        auto legacyHeader = header;
        const uint32_t extra = (header.vertexCount * 4u) & ~15u;
        const uint32_t compactEnd = header.positionOffsetBytes + ((header.vertexCount * 12u + 15u) & ~15u);
        std::vector<uint8_t> legacy(payload.size() + extra, 0);
        std::memcpy(legacy.data(), payload.data(), header.positionOffsetBytes);
        for (uint32_t i = 0; i < header.vertexCount; ++i) {
            std::memcpy(legacy.data() + header.positionOffsetBytes + i * 16u,
                payload.data() + header.positionOffsetBytes + i * 12u, 12u);
        }
        std::memcpy(legacy.data() + compactEnd + extra, payload.data() + compactEnd, payload.size() - compactEnd);
        for (uint32_t* offset : {&legacyHeader.normalOffsetBytes, &legacyHeader.tangentOffsetBytes,
                 &legacyHeader.texcoord0OffsetBytes, &legacyHeader.materialOffsetBytes, &legacyHeader.triangleOffsetBytes}) {
            if (*offset != 0u) { *offset += extra; }
        }
        legacyHeader.positionFormat = static_cast<uint32_t>(metallic::scene::MeshletStreamPayloadFormat::Float32x4);
        legacyHeader.payloadByteSize = legacyHeader.uncompressedPayloadByteSize = uint32_t(legacy.size());
        std::memcpy(legacy.data(), &legacyHeader, sizeof(legacyHeader));
        legacyPage.payloadFlags = 0;
        legacyPage.payloadSize = legacyPage.uncompressedSize = legacy.size();
        std::vector<uint8_t> normalized;
        std::span<const uint8_t> output;
        ASSERT_TRUE(metallic::scene::decodeMeshletStreamPayloadForDevice(legacyPage, legacy, normalized, output, reason)) << reason;
        ASSERT_EQ(output.size(), payload.size());
        // Alignment padding has no semantic content; compare all live sections.
        EXPECT_EQ(std::memcmp(output.data(), payload.data(), header.positionOffsetBytes + header.vertexCount * 12u), 0);
        EXPECT_EQ(std::memcmp(output.data() + compactEnd, payload.data() + compactEnd, payload.size() - compactEnd), 0);
        EXPECT_EQ(metallic::scene::meshletStreamDevicePayloadSize(legacyPage), output.size());
        legacyHeader.normalOffsetBytes = legacyHeader.positionOffsetBytes;
        std::memcpy(legacy.data(), &legacyHeader, sizeof(legacyHeader));
        EXPECT_FALSE(metallic::scene::decodeMeshletStreamPayloadForDevice(legacyPage, legacy, normalized, output, reason));
    }

    const std::filesystem::path lazyValidationPath =
        streamDirectory / "meshlet_lod_grid.lazy_validation.meshstream.bin";
    std::filesystem::copy_file(
        streamAssetPath,
        lazyValidationPath,
        std::filesystem::copy_options::overwrite_existing);
    {
        std::fstream corrupted(lazyValidationPath, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(corrupted);
        corrupted.seekp(static_cast<std::streamoff>(page.payloadOffset));
        const uint32_t invalidMagic = 0;
        corrupted.write(reinterpret_cast<const char*>(&invalidMagic), sizeof(invalidMagic));
        ASSERT_TRUE(corrupted);
    }
    metallic::scene::MeshletStreamAsset lazyValidationAsset;
    ASSERT_TRUE(lazyValidationAsset.open(lazyValidationPath, reason)) << reason;
    std::vector<uint8_t> lazyDecodeStorage;
    std::span<const uint8_t> lazyDecodedPayload;
    EXPECT_FALSE(metallic::scene::decodeMeshletStreamPayloadForDevice(
        lazyValidationAsset.pages().front(),
        lazyValidationAsset.pagePayload(0),
        lazyDecodeStorage,
        lazyDecodedPayload,
        reason));
    EXPECT_NE(reason.find("header"), std::string::npos) << reason;
    lazyValidationAsset.close();
    std::filesystem::remove(lazyValidationPath);

    // V8 used a 36-byte group directory and carried refinement edges only in page payloads.
    // Keep directory offsets fixed while repacking the prefix so both uncompressed and
    // compressed legacy assets exercise the one-time topology reconstruction path.
    const auto readAssetBytes = [](const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        std::vector<uint8_t> bytes(static_cast<size_t>(file.tellg()));
        file.seekg(0);
        file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        return bytes;
    };
    const auto writeAssetBytes = [](const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        return file.good();
    };
    constexpr size_t kGroupDirectoryOffsetField = 152;
    constexpr size_t kRefinedDirectoryOffsetField = 160;
    for (const std::filesystem::path& sourcePath : {streamAssetPath, compressedStreamAssetPath}) {
        std::vector<uint8_t> bytes = readAssetBytes(sourcePath);
        uint64_t groupOffset = 0;
        std::memcpy(&groupOffset, bytes.data() + kGroupDirectoryOffsetField, sizeof(groupOffset));
        const uint32_t legacyVersion = 8;
        const uint32_t noRefinedCount = 0;
        const uint64_t noRefinedOffset = 0;
        std::memcpy(bytes.data() + 8, &legacyVersion, sizeof(legacyVersion));
        std::memcpy(bytes.data() + 80, &noRefinedCount, sizeof(noRefinedCount));
        std::memcpy(bytes.data() + kRefinedDirectoryOffsetField, &noRefinedOffset, sizeof(noRefinedOffset));
        for (uint32_t groupIndex = 0; groupIndex < asset.groupCount(); ++groupIndex) {
            std::memcpy(bytes.data() + groupOffset + groupIndex * 36u, &asset.groups()[groupIndex], 36u);
        }
        const auto legacyPath = streamDirectory / "legacy_v8.meshstream.bin";
        ASSERT_TRUE(writeAssetBytes(legacyPath, bytes));
        metallic::scene::MeshletStreamAsset legacy;
        ASSERT_TRUE(legacy.open(legacyPath, reason)) << reason;
        EXPECT_TRUE(legacy.isCurrentForSource(gltfPath));
        EXPECT_EQ(std::vector<uint32_t>(legacy.refinedGroups().begin(), legacy.refinedGroups().end()),
            std::vector<uint32_t>(asset.refinedGroups().begin(), asset.refinedGroups().end()));
        EXPECT_EQ(std::vector<uint32_t>(legacy.terminalGroups().begin(), legacy.terminalGroups().end()), expectedTerminals);
        for (uint32_t groupIndex = 0; groupIndex < asset.groupCount(); ++groupIndex) {
            EXPECT_EQ(legacy.groups()[groupIndex].clusterRefinedOffset, asset.groups()[groupIndex].clusterRefinedOffset);
            EXPECT_EQ(legacy.groups()[groupIndex].flags, asset.groups()[groupIndex].flags);
        }
        legacy.close();
        std::filesystem::remove(legacyPath);
    }

    // Invalid resident metadata must be rejected before any page is requested.
    const std::vector<uint8_t> originalBytes = readAssetBytes(streamAssetPath);
    uint64_t groupDirectoryOffset = 0;
    uint64_t refinedDirectoryOffset = 0;
    std::memcpy(&groupDirectoryOffset, originalBytes.data() + kGroupDirectoryOffsetField, sizeof(uint64_t));
    std::memcpy(&refinedDirectoryOffset, originalBytes.data() + kRefinedDirectoryOffsetField, sizeof(uint64_t));
    const auto rejectTopology = [&](size_t offset, uint32_t value) {
        std::vector<uint8_t> bytes = originalBytes;
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
        const auto corruptPath = streamDirectory / "invalid_topology.meshstream.bin";
        ASSERT_TRUE(writeAssetBytes(corruptPath, bytes));
        metallic::scene::MeshletStreamAsset corrupt;
        EXPECT_FALSE(corrupt.open(corruptPath, reason));
        EXPECT_FALSE(reason.empty());
        corrupt.close();
        std::filesystem::remove(corruptPath);
    };
    rejectTopology(refinedDirectoryOffset, 0u); // Self-reference, hence a cycle.
    rejectTopology(groupDirectoryOffset + offsetof(metallic::scene::MeshletStreamGroupInfo, clusterRefinedOffset), 1u);
    rejectTopology(groupDirectoryOffset + offsetof(metallic::scene::MeshletStreamGroupInfo, flags),
        asset.groups().front().flags ^ metallic::scene::kMeshletStreamGroupTerminal);
    rejectTopology(groupDirectoryOffset + offsetof(metallic::scene::MeshletStreamGroupInfo, clusterCount),
        asset.groups().front().clusterCount + 1u);

    if constexpr (sizeof(void*) >= 8) {
        const std::filesystem::path largeSparsePath =
            streamDirectory / "meshlet_lod_grid.large_sparse.meshstream.bin";
        std::filesystem::copy_file(
            streamAssetPath,
            largeSparsePath,
            std::filesystem::copy_options::overwrite_existing);
        constexpr uint64_t kZorahScaleSparseSize = uint64_t{26} << 30u;
        ASSERT_TRUE(resizeSparseFile(largeSparsePath, kZorahScaleSparseSize));
        {
            std::fstream largeSparse(
                largeSparsePath,
                std::ios::binary | std::ios::in | std::ios::out);
            ASSERT_TRUE(largeSparse);
            constexpr std::streamoff kFileSizeHeaderOffset = 16;
            largeSparse.seekp(kFileSizeHeaderOffset);
            largeSparse.write(
                reinterpret_cast<const char*>(&kZorahScaleSparseSize),
                sizeof(kZorahScaleSparseSize));
            ASSERT_TRUE(largeSparse);
        }
        metallic::scene::MeshletStreamAsset largeSparseAsset;
        ASSERT_TRUE(largeSparseAsset.open(largeSparsePath, reason)) << reason;
        EXPECT_EQ(std::filesystem::file_size(largeSparsePath), kZorahScaleSparseSize);
        largeSparseAsset.close();
        std::filesystem::remove(largeSparsePath);
    }

    const std::filesystem::path offlineDirectory = directory / "meshlet_streamasset_offline";
    std::filesystem::create_directories(offlineDirectory);
    const std::filesystem::path offlineGltfPath = writeMeshletLodGridScene(offlineDirectory, 1, true);
    const std::filesystem::path offlineStreamAssetPath =
        offlineDirectory / "meshlet_lod_grid.offline.meshstream.bin";
    std::filesystem::path offlineMeshletCachePath = offlineGltfPath;
    offlineMeshletCachePath += ".meshlets.bin";
    std::filesystem::remove(offlineStreamAssetPath);
    std::filesystem::remove(offlineMeshletCachePath);
    metallic::scene::MeshletStreamAssetOfflineBuildStats offlineBuildStats;
    ASSERT_TRUE(metallic::scene::buildMeshletStreamAssetOffline(
        metallic::scene::MeshletStreamAssetOfflineBuildDesc{
            .sourcePath = offlineGltfPath,
            .outputPath = offlineStreamAssetPath,
            .stats = &offlineBuildStats,
        },
        reason)) << reason;
    EXPECT_FALSE(std::filesystem::exists(offlineMeshletCachePath));
    EXPECT_EQ(offlineBuildStats.usedExternalBufferRangeReads, 1u);
    EXPECT_GT(offlineBuildStats.externalBufferDeclaredBytes, 0u);
    EXPECT_GT(offlineBuildStats.accessorRangeReadCount, 0u);
    EXPECT_GT(offlineBuildStats.accessorRangeReadBytes, 0u);
    EXPECT_GT(offlineBuildStats.maxAccessorRangeReadBytes, 0u);
    EXPECT_EQ(offlineBuildStats.partialCheckpointCount, 1u);
    EXPECT_LT(
        offlineBuildStats.maxAccessorRangeReadBytes,
        offlineBuildStats.externalBufferDeclaredBytes);

    metallic::scene::MeshletStreamAsset offlineAsset;
    ASSERT_TRUE(offlineAsset.open(offlineStreamAssetPath, reason)) << reason;
    EXPECT_TRUE(offlineAsset.isCurrentForSource(offlineGltfPath));
    EXPECT_EQ(offlineAsset.primitiveCount(), asset.primitiveCount());
    EXPECT_EQ(offlineAsset.geometryCount(), asset.geometryCount());
    EXPECT_EQ(offlineAsset.instanceCount(), asset.instanceCount());
    EXPECT_EQ(offlineAsset.lodLevelCount(), asset.lodLevelCount());
    EXPECT_EQ(offlineAsset.groupCount(), asset.groupCount());
    EXPECT_EQ(offlineAsset.nodeCount(), asset.nodeCount());
    EXPECT_EQ(offlineAsset.pageCount(), asset.pageCount());
    EXPECT_EQ(offlineAsset.pages().front().attributeFlags, asset.pages().front().attributeFlags);
    {
        std::ofstream externalBuffer(
            offlineDirectory / "meshlet lod grid.bin",
            std::ios::binary | std::ios::app);
        externalBuffer.put('\0');
    }
    EXPECT_FALSE(offlineAsset.isCurrentForSource(offlineGltfPath));
    offlineAsset.close();
    ASSERT_TRUE(metallic::scene::buildMeshletStreamAssetOffline(
        metallic::scene::MeshletStreamAssetOfflineBuildDesc{
            .sourcePath = offlineGltfPath,
            .outputPath = offlineStreamAssetPath,
        },
        reason)) << reason;
    ASSERT_TRUE(offlineAsset.open(offlineStreamAssetPath, reason)) << reason;
    EXPECT_TRUE(offlineAsset.isCurrentForSource(offlineGltfPath));

    const std::filesystem::path partialDirectory = directory / "meshlet_streamasset_partial";
    std::filesystem::create_directories(partialDirectory);
    const std::filesystem::path partialGltfPath = writeMeshletLodGridScene(partialDirectory, 2);
    makeCookJobsDistinct(partialGltfPath);
    const std::filesystem::path partialStreamAssetPath =
        partialDirectory / "meshlet_lod_grid.partial.meshstream.bin";
    std::filesystem::path partialCachePath = partialStreamAssetPath;
    partialCachePath += ".partial";
    std::filesystem::remove(partialStreamAssetPath);
    std::filesystem::remove(partialCachePath);
    ASSERT_FALSE(metallic::scene::buildMeshletStreamAssetOffline(
        metallic::scene::MeshletStreamAssetOfflineBuildDesc{
            .sourcePath = partialGltfPath,
            .outputPath = partialStreamAssetPath,
            .maxNewGeometriesPerInvocation = 1,
        },
        reason));
    EXPECT_NE(reason.find("paused"), std::string::npos) << reason;
    EXPECT_TRUE(std::filesystem::exists(partialStreamAssetPath));
    EXPECT_TRUE(std::filesystem::exists(partialCachePath));

    {
        std::ofstream externalBuffer(
            partialDirectory / "meshlet_lod_grid.bin",
            std::ios::binary | std::ios::app);
        externalBuffer.put('\0');
    }

    metallic::scene::MeshletStreamAssetOfflineBuildStats restartedBuildStats;
    ASSERT_TRUE(metallic::scene::buildMeshletStreamAssetOffline(
        metallic::scene::MeshletStreamAssetOfflineBuildDesc{
            .sourcePath = partialGltfPath,
            .outputPath = partialStreamAssetPath,
            .stats = &restartedBuildStats,
        },
        reason)) << reason;
    EXPECT_FALSE(std::filesystem::exists(partialCachePath));
    EXPECT_EQ(
        restartedBuildStats.accessorRangeReadCount,
        offlineBuildStats.accessorRangeReadCount * 2u);
    EXPECT_EQ(restartedBuildStats.partialCheckpointCount, 1u);

    metallic::scene::MeshletStreamAsset resumedAsset;
    ASSERT_TRUE(resumedAsset.open(partialStreamAssetPath, reason)) << reason;
    EXPECT_TRUE(resumedAsset.isCurrentForSource(partialGltfPath));
    EXPECT_EQ(resumedAsset.primitiveCount(), 2u);
    EXPECT_EQ(resumedAsset.geometryCount(), 2u);
    EXPECT_EQ(resumedAsset.instanceCount(), 2u);
    EXPECT_EQ(resumedAsset.lodLevelCount(), offlineAsset.lodLevelCount() * 2u);
    EXPECT_EQ(resumedAsset.groupCount(), offlineAsset.groupCount() * 2u);
    EXPECT_EQ(resumedAsset.nodeCount(), offlineAsset.nodeCount() * 2u);
    EXPECT_EQ(resumedAsset.pageCount(), offlineAsset.pageCount() * 2u);

    asset.close();
    {
        std::ofstream source(gltfPath, std::ios::app);
        source << "\n";
    }
    ASSERT_TRUE(asset.open(streamAssetPath, reason)) << reason;
    EXPECT_FALSE(asset.isCurrentForSource(gltfPath));
}

void testMeshoptCompressedMeshletStreamAsset(const std::filesystem::path& directory)
{
    const std::filesystem::path compressedDirectory = directory / "meshopt_compressed_streamasset";
    std::filesystem::create_directories(compressedDirectory);
    const std::filesystem::path gltfPath = writeMeshoptCompressedScene(
        compressedDirectory,
        sizeof(uint16_t) * 4u,
        2u);
    makeCookJobsDistinct(gltfPath);
    const std::filesystem::path streamAssetPath =
        compressedDirectory / "meshopt_compressed.meshstream.bin";
    std::filesystem::path partialPath = streamAssetPath;
    partialPath += ".partial";
    std::filesystem::path meshoptCachePath = streamAssetPath;
    meshoptCachePath += ".meshopt-cache";
    std::filesystem::remove(streamAssetPath);
    std::filesystem::remove(partialPath);
    std::filesystem::remove_all(meshoptCachePath);

    std::string reason;
    metallic::scene::MeshletStreamAssetOfflineBuildStats pausedBuildStats;
    ASSERT_FALSE(metallic::scene::buildMeshletStreamAssetOffline(
        metallic::scene::MeshletStreamAssetOfflineBuildDesc{
            .sourcePath = gltfPath,
            .outputPath = streamAssetPath,
            .maxNewGeometriesPerInvocation = 1,
            .stats = &pausedBuildStats,
        },
        reason));
    EXPECT_NE(reason.find("paused"), std::string::npos) << reason;
    EXPECT_EQ(pausedBuildStats.usedExternalBufferRangeReads, 1u);
    EXPECT_EQ(pausedBuildStats.accessorRangeReadCount, 4u);
    EXPECT_GT(pausedBuildStats.accessorRangeReadBytes, 0u);
    EXPECT_LE(
        pausedBuildStats.accessorRangeReadBytes,
        pausedBuildStats.externalBufferDeclaredBytes);
    EXPECT_GT(pausedBuildStats.maxAccessorRangeReadBytes, 0u);
    EXPECT_LT(
        pausedBuildStats.maxAccessorRangeReadBytes,
        pausedBuildStats.externalBufferDeclaredBytes);
    EXPECT_EQ(pausedBuildStats.partialCheckpointCount, 1u);
    EXPECT_TRUE(std::filesystem::exists(partialPath));
    EXPECT_TRUE(std::filesystem::exists(meshoptCachePath));

#ifdef _WIN32
    HANDLE lockedPartial = CreateFileW(
        partialPath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    ASSERT_NE(lockedPartial, INVALID_HANDLE_VALUE);
    std::thread unlockPartial([lockedPartial]() {
        Sleep(500);
        CloseHandle(lockedPartial);
    });
#endif
    metallic::scene::MeshletStreamAssetOfflineBuildStats resumedBuildStats;
    const bool resumed = metallic::scene::buildMeshletStreamAssetOffline(
        metallic::scene::MeshletStreamAssetOfflineBuildDesc{
            .sourcePath = gltfPath,
            .outputPath = streamAssetPath,
            .stats = &resumedBuildStats,
        },
        reason);
#ifdef _WIN32
    unlockPartial.join();
#endif
    ASSERT_TRUE(resumed) << reason;
    EXPECT_EQ(resumedBuildStats.usedExternalBufferRangeReads, 1u);
    EXPECT_EQ(resumedBuildStats.accessorRangeReadCount, 0u);
    EXPECT_EQ(resumedBuildStats.accessorRangeReadBytes, 0u);
    EXPECT_EQ(resumedBuildStats.maxAccessorRangeReadBytes, 0u);
    EXPECT_EQ(resumedBuildStats.partialCheckpointCount, 1u);
    EXPECT_FALSE(std::filesystem::exists(partialPath));
    EXPECT_FALSE(std::filesystem::exists(meshoptCachePath));

    metallic::scene::MeshletStreamAsset asset;
    ASSERT_TRUE(asset.open(streamAssetPath, reason)) << reason;
    EXPECT_TRUE(asset.isCurrentForSource(gltfPath));
    ASSERT_EQ(asset.primitiveCount(), 2u);
    ASSERT_EQ(asset.geometryCount(), 2u);
    ASSERT_EQ(asset.instanceCount(), 2u);
    ASSERT_GT(asset.pageCount(), 0u);
    const metallic::scene::MeshletStreamBounds& primitiveBounds = asset.primitives().front().bounds;
    ASSERT_EQ(primitiveBounds.valid, 1u);
    EXPECT_TRUE(nearlyEqual(primitiveBounds.min[0], 0.0f));
    EXPECT_TRUE(nearlyEqual(primitiveBounds.min[1], 0.0f));
    EXPECT_TRUE(nearlyEqual(primitiveBounds.min[2], 0.0f));
    EXPECT_TRUE(nearlyEqual(primitiveBounds.max[0], 1.0f));
    EXPECT_TRUE(nearlyEqual(primitiveBounds.max[1], 1.0f));
    EXPECT_TRUE(nearlyEqual(primitiveBounds.max[2], 0.0f));

    constexpr std::array<std::array<float, 3>, 3> kExpectedPositions{
        std::array<float, 3>{0.0f, 0.0f, 0.0f},
        std::array<float, 3>{1.0f, 0.0f, 0.0f},
        std::array<float, 3>{0.0f, 1.0f, 0.0f},
    };
    constexpr std::array<std::array<float, 2>, 3> kExpectedTexcoords{
        std::array<float, 2>{0.0f, 0.0f},
        std::array<float, 2>{1.0f, 0.0f},
        std::array<float, 2>{0.0f, 1.0f},
    };
    std::array<bool, 3> foundPositions{};
    uint32_t decodedTriangleCount = 0;
    for (uint32_t pageIndex = 0; pageIndex < asset.pageCount(); ++pageIndex) {
        const metallic::scene::MeshletStreamPageInfo& page = asset.pages()[pageIndex];
        const std::span<const uint8_t> payload = asset.pagePayload(pageIndex);
        ASSERT_GE(payload.size(), sizeof(metallic::scene::MeshletStreamPayloadHeader));
        metallic::scene::MeshletStreamPayloadHeader header;
        std::memcpy(&header, payload.data(), sizeof(header));
        ASSERT_TRUE(
            (header.attributeFlags & metallic::scene::kMeshletStreamPayloadAttributeNormal) != 0u);
        ASSERT_TRUE(
            (header.attributeFlags & metallic::scene::kMeshletStreamPayloadAttributeTexcoord0) != 0u);
        ASSERT_LE(header.positionOffsetBytes + header.vertexCount * sizeof(float) * 3u, payload.size());
        ASSERT_LE(header.normalOffsetBytes + header.vertexCount * sizeof(float) * 4u, payload.size());
        ASSERT_LE(header.texcoord0OffsetBytes + header.vertexCount * sizeof(float) * 2u, payload.size());
        ASSERT_LE(
            header.clusterOffsetBytes +
                header.clusterCount * sizeof(metallic::scene::MeshletStreamPayloadCluster),
            payload.size());

        const auto* positions = reinterpret_cast<const float*>(payload.data() + header.positionOffsetBytes);
        const auto* normals = reinterpret_cast<const float*>(payload.data() + header.normalOffsetBytes);
        const auto* texcoords = reinterpret_cast<const float*>(payload.data() + header.texcoord0OffsetBytes);
        for (uint32_t vertexIndex = 0; vertexIndex < header.vertexCount; ++vertexIndex) {
            size_t expectedIndex = kExpectedPositions.size();
            for (size_t candidate = 0; candidate < kExpectedPositions.size(); ++candidate) {
                if (nearlyEqual(positions[vertexIndex * 3u], kExpectedPositions[candidate][0]) &&
                    nearlyEqual(positions[vertexIndex * 3u + 1u], kExpectedPositions[candidate][1]) &&
                    nearlyEqual(positions[vertexIndex * 3u + 2u], kExpectedPositions[candidate][2])) {
                    expectedIndex = candidate;
                    break;
                }
            }
            ASSERT_LT(expectedIndex, kExpectedPositions.size());
            foundPositions[expectedIndex] = true;
            EXPECT_TRUE(nearlyEqual(normals[vertexIndex * 4u], 0.0f));
            EXPECT_TRUE(nearlyEqual(normals[vertexIndex * 4u + 1u], 0.0f));
            EXPECT_TRUE(nearlyEqual(normals[vertexIndex * 4u + 2u], 1.0f));
            EXPECT_TRUE(nearlyEqual(normals[vertexIndex * 4u + 3u], 0.0f));
            EXPECT_TRUE(nearlyEqual(
                texcoords[vertexIndex * 2u],
                kExpectedTexcoords[expectedIndex][0]));
            EXPECT_TRUE(nearlyEqual(
                texcoords[vertexIndex * 2u + 1u],
                kExpectedTexcoords[expectedIndex][1]));
        }

        const auto* clusters = reinterpret_cast<const metallic::scene::MeshletStreamPayloadCluster*>(
            payload.data() + header.clusterOffsetBytes);
        for (uint32_t clusterIndex = 0; clusterIndex < header.clusterCount; ++clusterIndex) {
            const metallic::scene::MeshletStreamPayloadCluster& cluster = clusters[clusterIndex];
            decodedTriangleCount += cluster.triangleCount;
            ASSERT_LE(cluster.vertexOffset + cluster.vertexCount, header.vertexCount);
            ASSERT_LE(cluster.triangleOffset + cluster.triangleCount * 3u, header.triangleIndexCount);
            for (uint32_t index = 0; index < cluster.triangleCount * 3u; ++index) {
                EXPECT_LT(
                    payload[header.triangleOffsetBytes + cluster.triangleOffset + index],
                    cluster.vertexCount);
            }
        }
    }
    EXPECT_TRUE(std::ranges::all_of(foundPositions, [](bool found) { return found; }));
    EXPECT_GE(decodedTriangleCount, 1u);

    asset.close();
    const std::filesystem::path invalidDirectory =
        directory / "meshopt_invalid_stride_streamasset";
    std::filesystem::create_directories(invalidDirectory);
    const std::filesystem::path invalidGltfPath = writeMeshoptCompressedScene(invalidDirectory, 10u);
    const std::filesystem::path invalidStreamAssetPath =
        invalidDirectory / "meshopt_invalid_stride.meshstream.bin";
    std::filesystem::remove(invalidStreamAssetPath);
    ASSERT_FALSE(metallic::scene::buildMeshletStreamAssetOffline(
        metallic::scene::MeshletStreamAssetOfflineBuildDesc{
            .sourcePath = invalidGltfPath,
            .outputPath = invalidStreamAssetPath,
        },
        reason));
    EXPECT_NE(reason.find("meshopt bufferView stride is invalid"), std::string::npos) << reason;
}


} // namespace scene_meshlet_tests
} // namespace

TEST(SceneImport, MeshletLODPartition)
{
    using namespace metallic::scene_tests_detail;
    scene_meshlet_tests::testMeshletLodPartition(prepareOutputDirectory());
}

TEST(SceneImport, MeshletPersistence)
{
    using namespace metallic::scene_tests_detail;
    scene_meshlet_tests::testMeshletPersistence(prepareOutputDirectory());
}

TEST(SceneImport, MeshletStreamAsset)
{
    using namespace metallic::scene_tests_detail;
    scene_meshlet_tests::testMeshletStreamAsset(prepareOutputDirectory());
}

TEST(SceneImport, MeshoptCompressedMeshletStreamAsset)
{
    using namespace metallic::scene_tests_detail;
    scene_meshlet_tests::testMeshoptCompressedMeshletStreamAsset(prepareOutputDirectory());
}

TEST(SceneImport, MeshletStreamCookWorkersProgressAndRecovery)
{
    using namespace metallic::scene_tests_detail;
    namespace scene = metallic::scene;
    const auto directory = prepareOutputDirectory() / "cook_workers_recovery";
    std::filesystem::create_directories(directory);
    const auto source = writeMeshletLodGridScene(directory, 2);
    scene_meshlet_tests::makeCookJobsDistinct(source);
    const auto referencePath = directory / "reference.meshstream.bin";
    const auto resumedPath = directory / "resumed.meshstream.bin";
    for (const auto& path : {referencePath, resumedPath}) {
        std::filesystem::remove(path);
        std::filesystem::remove(path.string() + ".partial");
    }
    std::string reason;
    scene::MeshletStreamAssetOfflineBuildDesc desc{
        .sourcePath = source,
        .outputPath = referencePath,
        .partialCheckpointGeometryInterval = 1,
        .meshletOptions = {.maxWorkers = 1},
    };
    ASSERT_TRUE(scene::buildMeshletStreamAssetOffline(desc, reason)) << reason;

    desc.outputPath = resumedPath;
    desc.meshletOptions.maxWorkers = 4;
    std::vector<std::string> phases;
    desc.progress = [&](const scene::MeshletStreamCookProgress& progress) {
        phases.emplace_back(progress.phase);
        EXPECT_EQ(progress.sourcePrimitiveIndex, 0u);
        if (phases.back() == "complete") {
            EXPECT_EQ(progress.completedGeometries, 1u);
            EXPECT_EQ(progress.triangles, 2048u);
            EXPECT_GT(progress.groups, 1u);
            EXPECT_GT(progress.payloadBytes, 0u);
            EXPECT_GE(progress.decodeSeconds, 0.0);
            EXPECT_GE(progress.buildSeconds, 0.0);
            throw std::runtime_error("Simulated interruption after durable checkpoint");
        }
    };
    EXPECT_THROW(scene::buildMeshletStreamAssetOffline(desc, reason), std::runtime_error);
    EXPECT_EQ(phases, (std::vector<std::string>{"decode", "build", "encode", "complete"}));
    ASSERT_TRUE(std::filesystem::exists(resumedPath.string() + ".partial"));
    desc.progress = [&](const scene::MeshletStreamCookProgress& progress) {
        EXPECT_EQ(progress.sourcePrimitiveIndex, 1u);
    };
    ASSERT_TRUE(scene::buildMeshletStreamAssetOffline(desc, reason)) << reason;
    EXPECT_FALSE(std::filesystem::exists(resumedPath.string() + ".partial"));
    const auto bytes = [](const std::filesystem::path& path) {
        std::ifstream input(path, std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(input), {});
    };
    EXPECT_EQ(bytes(referencePath), bytes(resumedPath));
    scene::MeshletStreamAsset asset;
    ASSERT_TRUE(asset.open(resumedPath, reason)) << reason;
    EXPECT_EQ(asset.geometryCount(), 2u);
    EXPECT_EQ(asset.instanceCount(), 2u);
}

TEST(SceneMeshletTest, StreamAssemblyCookAndTranscodeRoundTrip)
{
    namespace fs = std::filesystem;
    namespace scene = metallic::scene;
    const fs::path dir = fs::temp_directory_path() / "metallic_stream_assembly_cook_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    ASSERT_FALSE(ec);

    // Build a binary buffer containing 3 simple quad meshes: Trunk (0), Branch (1), Boulder (2).
    std::vector<uint8_t> bin;
    struct MeshBuf { size_t posOff, posBytes, normOff, normBytes, idxOff, idxBytes; float mn[3], mx[3]; };
    auto appendQuad = [&](float w, float h) -> MeshBuf {
        const float hw = w * 0.5f;
        const float pos[12] = {-hw, 0.0f, 0.0f, hw, 0.0f, 0.0f, hw, h, 0.0f, -hw, h, 0.0f};
        const float norm[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
        const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
        auto align4 = [&]() { while (bin.size() & 3u) bin.push_back(0u); };
        auto append = [&](const void* p, size_t n) {
            align4();
            const size_t off = bin.size();
            const auto* b = static_cast<const uint8_t*>(p);
            bin.insert(bin.end(), b, b + n);
            return off;
        };
        MeshBuf mb{};
        mb.posOff = append(pos, sizeof(pos)); mb.posBytes = sizeof(pos);
        mb.normOff = append(norm, sizeof(norm)); mb.normBytes = sizeof(norm);
        mb.idxOff = append(idx, sizeof(idx)); mb.idxBytes = sizeof(idx);
        mb.mn[0] = -hw; mb.mn[1] = 0.0f; mb.mn[2] = 0.0f;
        mb.mx[0] = hw; mb.mx[1] = h; mb.mx[2] = 0.0f;
        return mb;
    };
    const MeshBuf trunk = appendQuad(0.24f, 1.2f);
    const MeshBuf branch = appendQuad(0.42f, 0.52f);
    const MeshBuf boulder = appendQuad(0.6f, 0.5f);

    const fs::path binPath = dir / "ForestAssembly.bin";
    {
        std::ofstream out(binPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    constexpr uint32_t kTrees = 8u;
    constexpr uint32_t kBranchesPerTree = 6u;
    std::ostringstream nodesJson;
    std::ostringstream rootNodesJson;
    uint32_t nextNode = 0u;
    bool firstNode = true;
    bool firstRoot = true;
    auto pushNode = [&](const std::string& body) -> uint32_t {
        if (!firstNode) { nodesJson << ",\n"; }
        firstNode = false;
        nodesJson << "    " << body;
        return nextNode++;
    };

    for (uint32_t t = 0u; t < kTrees; ++t) {
        const uint32_t rootIdx = nextNode;
        if (!firstRoot) { rootNodesJson << ", "; }
        firstRoot = false;
        rootNodesJson << rootIdx;

        std::ostringstream children;
        for (uint32_t b = 0u; b < kBranchesPerTree; ++b) {
            if (b > 0u) { children << ", "; }
            children << (rootIdx + 1u + b);
        }
        const float tx = (float(t % 4u) - 1.5f) * 2.0f;
        const float tz = -float(t / 4u) * 2.5f;
        pushNode("{\"name\":\"Tree_" + std::to_string(t) + "\",\"mesh\":0,\"translation\":[" +
            std::to_string(tx) + ",0.0," + std::to_string(tz) + "],\"children\":[" + children.str() + "]}");
        for (uint32_t b = 0u; b < kBranchesPerTree; ++b) {
            const float bx = (b & 1u) ? 0.35f : -0.35f;
            const float by = 0.25f + float(b) * 0.16f;
            pushNode("{\"name\":\"Branch_" + std::to_string(t) + "_" + std::to_string(b) +
                "\",\"mesh\":1,\"translation\":[" + std::to_string(bx) + "," + std::to_string(by) + ",0.0]}");
        }
    }
    const uint32_t boulderNode = pushNode("{\"name\":\"Boulder_0\",\"mesh\":2,\"translation\":[0.0,0.0,1.5]}");
    rootNodesJson << ", " << boulderNode;

    const fs::path gltfPath = dir / "ForestAssembly.gltf";
    {
        std::ofstream out(gltfPath, std::ios::binary | std::ios::trunc);
        out << "{\n"
            << "  \"asset\": {\"version\": \"2.0\"},\n"
            << "  \"scene\": 0,\n"
            << "  \"scenes\": [{\"nodes\": [" << rootNodesJson.str() << "]}],\n"
            << "  \"nodes\": [\n" << nodesJson.str() << "\n  ],\n"
            << "  \"materials\": [\n"
            << "    {\"name\":\"Bark\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.45,0.28,0.16,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.8}},\n"
            << "    {\"name\":\"Foliage\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.14,0.72,0.20,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.6}},\n"
            << "    {\"name\":\"Rock\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.48,0.48,0.52,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.9}}\n"
            << "  ],\n"
            << "  \"meshes\": [\n"
            << "    {\"name\":\"TrunkMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1},\"indices\":2,\"material\":0}]},\n"
            << "    {\"name\":\"BranchMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":3,\"NORMAL\":4},\"indices\":5,\"material\":1}]},\n"
            << "    {\"name\":\"BoulderMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":6,\"NORMAL\":7},\"indices\":8,\"material\":2}]}\n"
            << "  ],\n"
            << "  \"buffers\": [{\"uri\":\"ForestAssembly.bin\",\"byteLength\":" << bin.size() << "}],\n"
            << "  \"bufferViews\": [\n"
            << "    {\"buffer\":0,\"byteOffset\":" << trunk.posOff << ",\"byteLength\":" << trunk.posBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << trunk.normOff << ",\"byteLength\":" << trunk.normBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << trunk.idxOff << ",\"byteLength\":" << trunk.idxBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << branch.posOff << ",\"byteLength\":" << branch.posBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << branch.normOff << ",\"byteLength\":" << branch.normBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << branch.idxOff << ",\"byteLength\":" << branch.idxBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << boulder.posOff << ",\"byteLength\":" << boulder.posBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << boulder.normOff << ",\"byteLength\":" << boulder.normBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << boulder.idxOff << ",\"byteLength\":" << boulder.idxBytes << "}\n"
            << "  ],\n"
            << "  \"accessors\": [\n"
            << "    {\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[" << trunk.mn[0] << "," << trunk.mn[1] << "," << trunk.mn[2] << "],\"max\":[" << trunk.mx[0] << "," << trunk.mx[1] << "," << trunk.mx[2] << "]},\n"
            << "    {\"bufferView\":1,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},\n"
            << "    {\"bufferView\":2,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"},\n"
            << "    {\"bufferView\":3,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[" << branch.mn[0] << "," << branch.mn[1] << "," << branch.mn[2] << "],\"max\":[" << branch.mx[0] << "," << branch.mx[1] << "," << branch.mx[2] << "]},\n"
            << "    {\"bufferView\":4,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},\n"
            << "    {\"bufferView\":5,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"},\n"
            << "    {\"bufferView\":6,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[" << boulder.mn[0] << "," << boulder.mn[1] << "," << boulder.mn[2] << "],\"max\":[" << boulder.mx[0] << "," << boulder.mx[1] << "," << boulder.mx[2] << "]},\n"
            << "    {\"bufferView\":7,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},\n"
            << "    {\"bufferView\":8,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"}\n"
            << "  ]\n"
            << "}\n";
    }

    std::string reason;
    // 1. Default cook (autoExtract = false) must NOT attach an Assembly directory.
    const fs::path plainPath = dir / "plain.meshstream.bin";
    ASSERT_TRUE(scene::buildMeshletStreamAssetOffline({.sourcePath = gltfPath, .outputPath = plainPath}, reason)) << reason;
    {
        scene::MeshletStreamAsset plainAsset;
        ASSERT_TRUE(plainAsset.open(plainPath, reason)) << reason;
        EXPECT_FALSE(plainAsset.hasAssemblies());
        EXPECT_EQ(plainAsset.assemblyCount(), 0u);
        EXPECT_EQ(plainAsset.instanceCount(), kTrees * (1u + kBranchesPerTree) + 1u);
    }

    // 2. Auto-extract Assembly cook must cluster all 8 identical trees into 1 Assembly + 6 shared parts + 8 instances.
    const fs::path asmPath = dir / "assembly.meshstream.bin";
    scene::MeshletStreamAssetOfflineBuildDesc asmDesc{
        .sourcePath = gltfPath,
        .outputPath = asmPath,
        .assemblyOptions = {.autoExtract = true, .minAssemblyInstances = 2, .minPartsPerAssembly = 2},
    };
    ASSERT_TRUE(scene::buildMeshletStreamAssetOffline(asmDesc, reason)) << reason;

    scene::MeshletStreamAsset asmAsset;
    ASSERT_TRUE(asmAsset.open(asmPath, reason)) << reason;
    ASSERT_TRUE(asmAsset.hasAssemblies());
    EXPECT_EQ(asmAsset.assemblyCount(), 1u);
    EXPECT_EQ(asmAsset.assemblyPartCount(), kBranchesPerTree);
    EXPECT_EQ(asmAsset.assemblyInstanceCount(), kTrees);
    const auto& desc0 = asmAsset.assemblies()[0];
    EXPECT_NE(desc0.basePrimitiveIndex, scene::kMeshletStreamAssemblyInvalidIndex);
    EXPECT_EQ(desc0.partCount, kBranchesPerTree);
    EXPECT_NE(desc0.flags & scene::kMeshletStreamAssemblyFlagKeepBaseWhenExpanded, 0u);
    EXPECT_GT(desc0.boundsRadius, 0.5f);

    uint32_t assemblyOwnedCount = 0u;
    uint32_t staticVisibleCount = 0u;
    for (const auto& inst : asmAsset.instances()) {
        if ((inst.visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u) {
            ++assemblyOwnedCount;
        } else if ((inst.visible & scene::kMeshletStreamInstanceVisible) != 0u) {
            ++staticVisibleCount;
        }
    }
    EXPECT_EQ(assemblyOwnedCount, kTrees * (1u + kBranchesPerTree));
    EXPECT_EQ(staticVisibleCount, 1u); // Standalone Boulder remains static!

    // 3. Transcode to GPUTiles must preserve the baked Assembly directory bit-for-bit.
    const fs::path transcodedPath = dir / "assembly_transcoded.meshstream.bin";
    ASSERT_TRUE(scene::transcodeMeshletStreamAsset(asmPath, transcodedPath, true, reason)) << reason;
    scene::MeshletStreamAsset transcodedAsset;
    ASSERT_TRUE(transcodedAsset.open(transcodedPath, reason)) << reason;
    ASSERT_TRUE(transcodedAsset.hasAssemblies());
    EXPECT_EQ(transcodedAsset.assemblyCount(), asmAsset.assemblyCount());
    EXPECT_EQ(transcodedAsset.assemblyPartCount(), asmAsset.assemblyPartCount());
    EXPECT_EQ(transcodedAsset.assemblyInstanceCount(), asmAsset.assemblyInstanceCount());
    EXPECT_EQ(std::memcmp(transcodedAsset.assemblies().data(), asmAsset.assemblies().data(),
        asmAsset.assemblies().size_bytes()), 0);
    EXPECT_EQ(std::memcmp(transcodedAsset.assemblyParts().data(), asmAsset.assemblyParts().data(),
        asmAsset.assemblyParts().size_bytes()), 0);
    EXPECT_EQ(std::memcmp(transcodedAsset.assemblyInstances().data(), asmAsset.assemblyInstances().data(),
        asmAsset.assemblyInstances().size_bytes()), 0);

    asmAsset.close();
    transcodedAsset.close();

    // 4. Combined Assembly + Voxel auto-bake cook must persist BOTH trailing footers and link Assembly -> VoxelCluster 0.
    const fs::path asmVoxPath = dir / "assembly_voxel.meshstream.bin";
    scene::MeshletStreamAssetOfflineBuildDesc asmVoxDesc{
        .sourcePath = gltfPath,
        .outputPath = asmVoxPath,
        .assemblyOptions = {.autoExtract = true, .minAssemblyInstances = 2, .minPartsPerAssembly = 2},
        .voxelOptions = {.autoBakeForAssemblies = true, .targetResolution = 20, .defaultCoarseSwitchError = 0.01f},
    };
    ASSERT_TRUE(scene::buildMeshletStreamAssetOffline(asmVoxDesc, reason)) << reason;
    scene::MeshletStreamAsset asmVoxAsset;
    ASSERT_TRUE(asmVoxAsset.open(asmVoxPath, reason)) << reason;
    ASSERT_TRUE(asmVoxAsset.hasAssemblies());
    ASSERT_TRUE(asmVoxAsset.hasVoxels());
    EXPECT_EQ(asmVoxAsset.assemblyCount(), 1u);
    EXPECT_EQ(asmVoxAsset.assemblyInstanceCount(), kTrees);
    EXPECT_EQ(asmVoxAsset.voxelClusterCount(), 1u);
    EXPECT_GE(asmVoxAsset.voxelBrickCount(), 4u);
    EXPECT_GE(asmVoxAsset.voxelAttributeCount(), 16u);
    EXPECT_EQ(asmVoxAsset.voxelInstanceCount(), 0u);
    EXPECT_EQ(asmVoxAsset.assemblies()[0].voxelClusterIndex, 0u);
    EXPECT_NE(asmVoxAsset.assemblies()[0].flags & scene::kMeshletStreamAssemblyFlagVoxelCoarseProxy, 0u);
    EXPECT_NEAR(asmVoxAsset.assemblies()[0].coarseSwitchError, 0.01f, 1e-5f);

    // 4b. Default auto-bake (without explicit defaultCoarseSwitchError) must clamp coarseSwitchError >= voxelSize
    // even if assemblyOptions requested a tiny sub-voxel switch error (UE6 subpixel voxel transition invariant).
    const fs::path autoSubpixelPath = dir / "assembly_voxel_subpixel.meshstream.bin";
    scene::MeshletStreamAssetOfflineBuildDesc autoSubpixelDesc{
        .sourcePath = gltfPath,
        .outputPath = autoSubpixelPath,
        .assemblyOptions = {.autoExtract = true, .minAssemblyInstances = 2, .minPartsPerAssembly = 2, .defaultCoarseSwitchError = 0.005f},
        .voxelOptions = {.autoBakeForAssemblies = true, .targetResolution = 20},
    };
    ASSERT_TRUE(scene::buildMeshletStreamAssetOffline(autoSubpixelDesc, reason)) << reason;
    scene::MeshletStreamAsset autoSubpixelAsset;
    ASSERT_TRUE(autoSubpixelAsset.open(autoSubpixelPath, reason)) << reason;
    ASSERT_TRUE(autoSubpixelAsset.hasAssemblies() && autoSubpixelAsset.hasVoxels());
    EXPECT_GE(autoSubpixelAsset.assemblies()[0].coarseSwitchError,
        autoSubpixelAsset.voxelClusters()[0].voxelSize * 0.999f);
    autoSubpixelAsset.close();

    // 5. Transcode must preserve BOTH Assembly and Voxel trailing directories bit-for-bit.
    const fs::path asmVoxTransPath = dir / "assembly_voxel_transcoded.meshstream.bin";
    ASSERT_TRUE(scene::transcodeMeshletStreamAsset(asmVoxPath, asmVoxTransPath, true, reason)) << reason;
    scene::MeshletStreamAsset asmVoxTransAsset;
    ASSERT_TRUE(asmVoxTransAsset.open(asmVoxTransPath, reason)) << reason;
    ASSERT_TRUE(asmVoxTransAsset.hasAssemblies());
    ASSERT_TRUE(asmVoxTransAsset.hasVoxels());
    EXPECT_EQ(asmVoxTransAsset.voxelClusterCount(), asmVoxAsset.voxelClusterCount());
    EXPECT_EQ(asmVoxTransAsset.voxelBrickCount(), asmVoxAsset.voxelBrickCount());
    EXPECT_EQ(asmVoxTransAsset.voxelAttributeCount(), asmVoxAsset.voxelAttributeCount());
    EXPECT_EQ(std::memcmp(asmVoxTransAsset.voxelClusters().data(), asmVoxAsset.voxelClusters().data(),
        asmVoxAsset.voxelClusters().size_bytes()), 0);
    EXPECT_EQ(std::memcmp(asmVoxTransAsset.voxelBricks().data(), asmVoxAsset.voxelBricks().data(),
        asmVoxAsset.voxelBricks().size_bytes()), 0);
    EXPECT_EQ(std::memcmp(asmVoxTransAsset.voxelAttributes().data(), asmVoxAsset.voxelAttributes().data(),
        asmVoxAsset.voxelAttributes().size_bytes()), 0);
    asmVoxAsset.close();
    asmVoxTransAsset.close();

    // 6. Voxels-only standalone cook (no Assemblies) must persist Voxel footer & standalone instances.
    const fs::path voxOnlyPath = dir / "voxel_only.meshstream.bin";
    scene::MeshletStreamAssetOfflineBuildDesc voxOnlyDesc{
        .sourcePath = gltfPath,
        .outputPath = voxOnlyPath,
        .voxelOptions = {.autoBakeForAssemblies = false, .autoBakeStandalonePrimitives = true, .targetResolution = 16},
    };
    ASSERT_TRUE(scene::buildMeshletStreamAssetOffline(voxOnlyDesc, reason)) << reason;
    scene::MeshletStreamAsset voxOnlyAsset;
    ASSERT_TRUE(voxOnlyAsset.open(voxOnlyPath, reason)) << reason;
    EXPECT_FALSE(voxOnlyAsset.hasAssemblies());
    ASSERT_TRUE(voxOnlyAsset.hasVoxels());
    EXPECT_EQ(voxOnlyAsset.voxelClusterCount(), 3u);
    EXPECT_EQ(voxOnlyAsset.voxelInstanceCount(), voxOnlyAsset.instanceCount());
    voxOnlyAsset.close();

    fs::remove_all(dir, ec);
}

TEST(SceneMeshletTests, AutoExtractAssembliesFarFromOriginRotatedScaled)
{
    namespace fs = std::filesystem;
    namespace scene = metallic::scene;
    const fs::path dir = fs::temp_directory_path() / "metallic_assembly_far_origin_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    std::vector<uint8_t> bin;
    auto appendBytes = [&](const void* data, size_t bytes) -> size_t {
        while ((bin.size() & 3u) != 0u) { bin.push_back(0u); }
        const size_t off = bin.size();
        const auto* ptr = static_cast<const uint8_t*>(data);
        bin.insert(bin.end(), ptr, ptr + bytes);
        return off;
    };

    struct PrimBuf { size_t posOff, posBytes, normOff, normBytes, idxOff, idxBytes; float mn[3], mx[3]; };
    auto writeQuad = [&](float w, float h) -> PrimBuf {
        const float pos[12] = { -w, 0.0f, 0.0f, w, 0.0f, 0.0f, w, h, 0.0f, -w, h, 0.0f };
        const float nrm[12] = { 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1 };
        const uint16_t idx[6] = { 0, 1, 2, 0, 2, 3 };
        return PrimBuf{
            appendBytes(pos, sizeof(pos)), sizeof(pos),
            appendBytes(nrm, sizeof(nrm)), sizeof(nrm),
            appendBytes(idx, sizeof(idx)), sizeof(idx),
            {-w, 0.0f, 0.0f}, {w, h, 0.0f},
        };
    };

    const PrimBuf trunk = writeQuad(0.25f, 3.0f);
    const PrimBuf branch = writeQuad(0.45f, 0.45f);
    {
        std::ofstream out(dir / "FarForest.bin", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    // Place 8 identical trees ~150m from the origin with varied yaw rotations and uniform scales
    // so float32 parent*child + invRoot*child would otherwise suffer quantization bin splits.
    constexpr uint32_t kTrees = 8u;
    constexpr uint32_t kBranchesPerTree = 6u;
    std::ostringstream nodesJson;
    std::ostringstream rootNodesJson;
    uint32_t nextNode = 0u;
    bool firstNode = true;
    auto pushNode = [&](const std::string& body) -> uint32_t {
        if (!firstNode) { nodesJson << ",\n"; }
        firstNode = false;
        nodesJson << "    " << body;
        return nextNode++;
    };

    for (uint32_t t = 0u; t < kTrees; ++t) {
        const uint32_t rootIdx = nextNode;
        if (t > 0u) { rootNodesJson << ", "; }
        rootNodesJson << rootIdx;

        std::ostringstream children;
        for (uint32_t b = 0u; b < kBranchesPerTree; ++b) {
            if (b > 0u) { children << ", "; }
            children << (rootIdx + 1u + b);
        }
        const double tx = 142.37 + double(t) * 13.81;
        const double tz = -158.91 + double(t % 3u) * 21.47;
        const double yaw = 0.41 + double(t) * 0.79;
        const double qy = std::sin(yaw * 0.5);
        const double qw = std::cos(yaw * 0.5);
        const double sc = 0.83 + double(t) * 0.06;
        pushNode("{\"name\":\"FarTree_" + std::to_string(t) + "\",\"mesh\":0,"
            "\"translation\":[" + std::to_string(tx) + ",1.75," + std::to_string(tz) + "],"
            "\"rotation\":[0.0," + std::to_string(qy) + ",0.0," + std::to_string(qw) + "],"
            "\"scale\":[" + std::to_string(sc) + "," + std::to_string(sc) + "," + std::to_string(sc) + "],"
            "\"children\":[" + children.str() + "]}");
        for (uint32_t b = 0u; b < kBranchesPerTree; ++b) {
            const double bx = (b & 1u) ? 0.62 : -0.58;
            const double by = 0.85 + double(b) * 0.31;
            const double bz = (b % 3u == 0u) ? 0.27 : -0.19;
            const double byaw = 0.23 + double(b) * 0.52;
            pushNode("{\"name\":\"FarBranch_" + std::to_string(t) + "_" + std::to_string(b) + "\",\"mesh\":1,"
                "\"translation\":[" + std::to_string(bx) + "," + std::to_string(by) + "," + std::to_string(bz) + "],"
                "\"rotation\":[0.0," + std::to_string(std::sin(byaw * 0.5)) + ",0.0," +
                std::to_string(std::cos(byaw * 0.5)) + "]}");
        }
    }

    const fs::path gltfPath = dir / "FarForest.gltf";
    {
        std::ofstream out(gltfPath, std::ios::binary | std::ios::trunc);
        out << "{\n"
            << "  \"asset\": {\"version\": \"2.0\"},\n"
            << "  \"scene\": 0,\n"
            << "  \"scenes\": [{\"nodes\": [" << rootNodesJson.str() << "]}],\n"
            << "  \"nodes\": [\n" << nodesJson.str() << "\n  ],\n"
            << "  \"materials\": [\n"
            << "    {\"name\":\"Bark\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.45,0.28,0.16,1.0]}},\n"
            << "    {\"name\":\"Foliage\",\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.14,0.72,0.20,1.0]}}\n"
            << "  ],\n"
            << "  \"meshes\": [\n"
            << "    {\"name\":\"TrunkMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1},\"indices\":2,\"material\":0}]},\n"
            << "    {\"name\":\"BranchMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":3,\"NORMAL\":4},\"indices\":5,\"material\":1}]}\n"
            << "  ],\n"
            << "  \"buffers\": [{\"uri\":\"FarForest.bin\",\"byteLength\":" << bin.size() << "}],\n"
            << "  \"bufferViews\": [\n"
            << "    {\"buffer\":0,\"byteOffset\":" << trunk.posOff << ",\"byteLength\":" << trunk.posBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << trunk.normOff << ",\"byteLength\":" << trunk.normBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << trunk.idxOff << ",\"byteLength\":" << trunk.idxBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << branch.posOff << ",\"byteLength\":" << branch.posBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << branch.normOff << ",\"byteLength\":" << branch.normBytes << "},\n"
            << "    {\"buffer\":0,\"byteOffset\":" << branch.idxOff << ",\"byteLength\":" << branch.idxBytes << "}\n"
            << "  ],\n"
            << "  \"accessors\": [\n"
            << "    {\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[" << trunk.mn[0] << "," << trunk.mn[1] << "," << trunk.mn[2] << "],\"max\":[" << trunk.mx[0] << "," << trunk.mx[1] << "," << trunk.mx[2] << "]},\n"
            << "    {\"bufferView\":1,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},\n"
            << "    {\"bufferView\":2,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"},\n"
            << "    {\"bufferView\":3,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[" << branch.mn[0] << "," << branch.mn[1] << "," << branch.mn[2] << "],\"max\":[" << branch.mx[0] << "," << branch.mx[1] << "," << branch.mx[2] << "]},\n"
            << "    {\"bufferView\":4,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},\n"
            << "    {\"bufferView\":5,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"}\n"
            << "  ]\n"
            << "}\n";
    }

    std::string reason;
    const fs::path asmPath = dir / "far_assembly.meshstream.bin";
    scene::MeshletStreamAssetOfflineBuildDesc asmDesc{
        .sourcePath = gltfPath,
        .outputPath = asmPath,
        .assemblyOptions = {.autoExtract = true, .minAssemblyInstances = 2, .minPartsPerAssembly = 2},
    };
    ASSERT_TRUE(scene::buildMeshletStreamAssetOffline(asmDesc, reason)) << reason;

    scene::MeshletStreamAsset asmAsset;
    ASSERT_TRUE(asmAsset.open(asmPath, reason)) << reason;
    ASSERT_TRUE(asmAsset.hasAssemblies());
    EXPECT_EQ(asmAsset.assemblyCount(), 1u);
    EXPECT_EQ(asmAsset.assemblyPartCount(), kBranchesPerTree);
    EXPECT_EQ(asmAsset.assemblyInstanceCount(), kTrees);
    asmAsset.close();

    fs::remove_all(dir, ec);
}

