#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/SceneColorConversion.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "RHITest.h"
#include "harness/Fixtures.h"

#include "Runtime/Render/Subsystem/BuiltinRenderSubsystems.h"
#include "Runtime/Render/Subsystem/GPUSceneLightFrustum.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace metallic::tests {
namespace {

static_assert(sizeof(render::VisibleClusterRecord) == 16u);
static_assert(alignof(render::VisibleClusterRecord) == 16u);
static_assert(std::is_same_v<
    render::GPUSceneGPUMeshletDrawRecord,
    render::VisibleClusterRecord>);

class GPUDrivenRasterVisibilityIdContractTest final : public RHITest {
public:
    GPUDrivenRasterVisibilityIdContractTest()
    {
        type = RHITestType::Validation;
        name = "gpu_driven_raster_visibility_id_contract";
    }

    RHITestResult run(RHITestContext&) override
    {
        const uint32_t highestVisibilityId =
            ((render::kVisibilityMaxRecordIndex + 1u) <<
                render::kVisibilityTriangleBits) |
            render::kVisibilityTriangleMask;
        const uint32_t firstInvalidVisibilityId =
            (render::kVisibilityMaxRecordCount + 1u) <<
            render::kVisibilityTriangleBits;
        if (highestVisibilityId != std::numeric_limits<uint32_t>::max() ||
            firstInvalidVisibilityId != 0u ||
            !render::visibilityRecordCapacityFitsId(
                render::kVisibilityMaxRecordCount) ||
            render::visibilityRecordCapacityFitsId(
                static_cast<uint64_t>(render::kVisibilityMaxRecordCount) + 1u)) {
            return RHITestResult::fail(
                "common visibility ID record capacity contract is incorrect");
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(GPUDrivenRasterVisibilityIdContractTest);

scene::RenderPrimitive makeTrianglePrimitive(float firstVertexX = 0.0f)
{
    scene::RenderPrimitive primitive;
    primitive.name = "triangle";
    primitive.meshIndex = 7;
    primitive.primitiveIndex = 3;
    primitive.materialIndex = 0;
    primitive.mode = 4;
    primitive.vertexCount = 3;
    primitive.indexCount = 3;
    primitive.triangleCount = 1;
    primitive.positions = {
        float3(firstVertexX, 0.0f, 0.0f),
        float3(1.0f, 0.0f, 0.0f),
        float3(0.0f, 1.0f, 0.0f),
    };
    primitive.indices = {0, 1, 2};
    primitive.localBounds.min = float3(firstVertexX, 0.0f, 0.0f);
    primitive.localBounds.max = float3(1.0f, 1.0f, 0.0f);
    primitive.localBounds.valid = true;
    return primitive;
}

scene::RenderPrimitive makeCanonicalRasterPrimitive()
{
    scene::RenderPrimitive primitive = makeTrianglePrimitive();
    primitive.normals = {
        float3(0.0f, 0.0f, 1.0f),
        float3(0.0f, 0.0f, 1.0f),
        float3(0.0f, 0.0f, 1.0f),
    };
    primitive.tangents = {
        float4(1.0f, 0.0f, 0.0f, 1.0f),
        float4(1.0f, 0.0f, 0.0f, 1.0f),
        float4(1.0f, 0.0f, 0.0f, 1.0f),
    };
    primitive.texcoords0 = {
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f),
    };
    primitive.hasAuthoredNormals = true;
    primitive.hasAuthoredTangents = true;

    const auto cluster = [](uint32_t lodLevel,
                            int32_t lodGroupIndex,
                            uint32_t vertexOffset,
                            uint32_t triangleOffset) {
        scene::MeshletCluster result;
        result.vertexOffset = vertexOffset;
        result.vertexCount = 3;
        result.triangleOffset = triangleOffset;
        result.triangleCount = 1;
        result.lodLevel = lodLevel;
        result.lodGroupIndex = lodGroupIndex;
        result.lodError = static_cast<float>(lodLevel) * 0.25f;
        result.boundingSphereCenter = float3(0.5f, 0.5f, 0.0f);
        result.boundingSphereRadius = std::sqrt(0.5f);
        result.coneApex = float3(0.0f, 0.0f, 0.0f);
        result.coneAxis = float3(0.0f, 0.0f, 1.0f);
        result.coneCutoff = 0.75f;
        return result;
    };

    primitive.meshletClusters = {cluster(0, 0, 0, 0)};
    primitive.meshletVertices = {0, 1, 2};
    primitive.meshletTriangles = {0, 1, 2};
    primitive.meshletLodLevels = {
        scene::MeshletLODLevel{
            .groupOffset = 0,
            .groupCount = 1,
            .clusterOffset = 0,
            .clusterCount = 1,
        },
        scene::MeshletLODLevel{
            .groupOffset = 1,
            .groupCount = 1,
            .clusterOffset = 1,
            .clusterCount = 1,
        },
    };
    primitive.meshletLodGroups.resize(2);
    primitive.meshletLodGroups[0].clusterOffset = 0;
    primitive.meshletLodGroups[0].clusterCount = 1;
    primitive.meshletLodGroups[0].lodLevel = 0;
    primitive.meshletLodGroups[1].clusterOffset = 1;
    primitive.meshletLodGroups[1].clusterCount = 1;
    primitive.meshletLodGroups[1].lodLevel = 1;
    primitive.meshletLodClusters = {
        cluster(0, 0, 0, 0),
        cluster(1, 1, 3, 3),
    };
    primitive.meshletLodClusters[1].refinedGroupIndex = 0;
    primitive.meshletLodGroups[0].maxQuadricError = 0.25f;
    primitive.meshletLodGroups[1].maxQuadricError = std::numeric_limits<float>::max();
    primitive.meshletLodVertices = {0, 1, 2, 0, 1, 2};
    primitive.meshletLodTriangles = {0, 1, 2, 0, 1, 2};
    return primitive;
}

float4x4 translationMatrix(const float3& translation)
{
    float4x4 matrix;
    matrix.SetupByTranslation(translation);
    return matrix;
}

bool sameMatrix(const float4x4& lhs, const float4x4& rhs)
{
    return std::memcmp(&lhs, &rhs, sizeof(float4x4)) == 0;
}

render::GPUSceneSourceView makeSourceView(
    const std::vector<scene::RenderPrimitive>& primitives,
    const std::vector<scene::RenderNode>& nodes,
    const std::vector<scene::RenderMaterial>& materials,
    uint64_t transformRevision,
    uint64_t visibilityRevision,
    uint64_t contentRevision)
{
    return render::GPUSceneSourceView{
        .renderPrimitives = primitives,
        .renderNodes = nodes,
        .materials = materials,
        .lifetimeRevision = 1,
        .structuralRevision = 1,
        .contentRevision = contentRevision,
        .transformRevision = transformRevision,
        .visibilityRevision = visibilityRevision,
        .externalRevision = contentRevision,
    };
}

class GPUSceneCPUCoreTest final : public RHITest {
public:
    GPUSceneCPUCoreTest()
    {
        type = RHITestType::Resource;
        name = "gpu_scene_cpu_core";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::vector<scene::RenderPrimitive> primitives{
            makeTrianglePrimitive(),
            makeTrianglePrimitive(),
            makeTrianglePrimitive(0.25f),
        };

        std::vector<scene::RenderMaterial> materials(5);
        materials[0].name = "opaque single";
        materials[1].name = "opaque double";
        materials[1].doubleSided = true;
        materials[2].name = "masked single";
        materials[2].alphaMode = "MASK";
        materials[3].name = "masked double";
        materials[3].alphaMode = "MASK";
        materials[3].doubleSided = true;
        materials[4].name = "blend";
        materials[4].alphaMode = "BLEND";
        materials[4].doubleSided = true;

        const scene::SceneEntity objectA = static_cast<scene::SceneEntity>(1);
        const scene::SceneEntity objectB = static_cast<scene::SceneEntity>(2);
        std::vector<scene::RenderNode> nodes(6);
        for (uint32_t index = 0; index < 5; ++index) {
            nodes[index].object = index < 2 ? objectA : objectB;
            nodes[index].nodeIndex = static_cast<int32_t>(index);
            nodes[index].renderPrimitiveIndex = static_cast<int32_t>(index < 3 ? index : 0);
            nodes[index].materialIndex = static_cast<int32_t>(index);
            nodes[index].transformRevision = 1;
        }
        nodes[4].visible = false;
        nodes[5].renderPrimitiveIndex = scene::kInvalidSceneIndex;

        render::GPUScene gpuScene;
        gpuScene.setDefaultFrameSlotCount(2);
        std::string log;
        render::Result<> result = gpuScene.rebuild(
            makeSourceView(primitives, nodes, materials, 1, 1, 1),
            log);
        if (!result) {
            return RHITestResult::fail("GPUScene rebuild failed: " + log);
        }

        const render::GPUSceneStats& stats = gpuScene.stats();
        if (stats.geometryCount != 2 || stats.materialCount != 5 ||
            stats.instanceCount != 5 || stats.deduplicatedGeometryCount != 1 ||
            stats.geometryPayloadConflictCount != 1 || stats.skippedRenderNodeCount != 1) {
            return RHITestResult::fail("GPUScene build/deduplication stats are incorrect");
        }
        for (uint32_t count : stats.bucketInstanceCounts) {
            if (count != 1) {
                return RHITestResult::fail("GPUScene did not classify one instance into every draw bucket");
            }
        }

        const render::GPUSceneGeometryId geometry0 = gpuScene.geometryForRenderPrimitive(0);
        const render::GPUSceneGeometryId geometry1 = gpuScene.geometryForRenderPrimitive(1);
        const render::GPUSceneGeometryId geometry2 = gpuScene.geometryForRenderPrimitive(2);
        const render::GPUSceneMaterialId material0 = gpuScene.materialForSourceMaterial(0);
        const render::GPUSceneInstanceId instance0 = gpuScene.instanceForRenderNode(0);
        if (!geometry0 || geometry0 != geometry1 || geometry0 == geometry2 ||
            !material0 || !instance0 || gpuScene.instanceForRenderNode(5) ||
            gpuScene.instancesForObject(objectA).size() != 2) {
            return RHITestResult::fail("GPUScene source mappings are incorrect");
        }
        const uint32_t initialDrawSetGeneration = gpuScene.drawSet().generation;
        const uint64_t initialDrawSetRevision = gpuScene.drawSet().revision;
        const render::GPUSceneInstanceRecord* initialInstance = gpuScene.instance(instance0);
        if (initialDrawSetGeneration == 0 || initialDrawSetRevision == 0 ||
            stats.drawSetGeneration != initialDrawSetGeneration ||
            initialInstance == nullptr ||
            !sameMatrix(initialInstance->worldMatrix, initialInstance->previousWorldMatrix) ||
            std::abs(initialInstance->localBoundingSphere.x - 0.5f) > 0.00001f ||
            std::abs(initialInstance->localBoundingSphere.y - 0.5f) > 0.00001f ||
            std::abs(initialInstance->localBoundingSphere.z) > 0.00001f ||
            std::abs(initialInstance->localBoundingSphere.w - std::sqrt(0.5f)) > 0.00001f) {
            return RHITestResult::fail("GPUScene generation, transform history, or local bounds sphere is incorrect");
        }

        const render::GPUSceneViewId view = gpuScene.createView();
        if (!view || !gpuScene.prepareView(view, 0, [](const render::GPUSceneInstanceRecord& instance) {
                return instance.sourceNodeIndex < 3;
            })) {
            return RHITestResult::fail("GPUScene failed to create or prepare a View");
        }
        const render::GPUSceneVisibleDrawSet* visible = gpuScene.visibleDrawSet(view, 0);
        if (visible == nullptr || visible->instances.size() != 3 ||
            visible->stats.sourceInstanceCount != 5 || visible->stats.prepareCount != 1) {
            return RHITestResult::fail("GPUScene View predicate or VisibleDrawSet stats are incorrect");
        }
        if (!gpuScene.prepareView(view, 1) ||
            gpuScene.visibleDrawSet(view, 1)->instances.size() != 4) {
            return RHITestResult::fail("GPUScene visibility filtering is incorrect");
        }

        const render::GPUSceneViewId secondView = gpuScene.createView();
        const render::GPUSceneViewPrepareInfo initialViewInfo{
            .width = 640,
            .height = 480,
        };
        if (!secondView ||
            !gpuScene.prepareView(view, 0, initialViewInfo) ||
            !gpuScene.prepareView(secondView, 0, initialViewInfo)) {
            return RHITestResult::fail("GPUScene failed to prepare two isolated View histories");
        }
        const uint64_t initialHzbEpoch =
            gpuScene.visibleDrawSet(view, 0)->stats.hzbHistoryEpoch;
        if (!gpuScene.markViewHzbValid(view, 0) ||
            !gpuScene.prepareView(view, 0, initialViewInfo) ||
            !gpuScene.visibleDrawSet(view, 0)->stats.hzbValid ||
            gpuScene.visibleDrawSet(secondView, 0)->stats.hzbValid) {
            return RHITestResult::fail("GPUScene View HZB validity leaked between Views");
        }
        const render::GPUSceneViewPrepareInfo resizedViewInfo{
            .width = 800,
            .height = 600,
        };
        if (!gpuScene.prepareView(view, 0, resizedViewInfo) ||
            gpuScene.visibleDrawSet(view, 0)->stats.hzbValid ||
            gpuScene.visibleDrawSet(view, 0)->stats.hzbHistoryEpoch <= initialHzbEpoch) {
            return RHITestResult::fail("GPUScene resize did not invalidate the View HZB history");
        }
        if (!gpuScene.markViewHzbValid(view, 0) ||
            !gpuScene.prepareView(
                view,
                0,
                render::GPUSceneViewPrepareInfo{
                    .width = 800,
                    .height = 600,
                    .freezeCullingCamera = true,
                }) ||
            gpuScene.visibleDrawSet(view, 0)->stats.hzbValid ||
            !gpuScene.markViewHzbValid(view, 0) ||
            !gpuScene.prepareView(
                view,
                0,
                render::GPUSceneViewPrepareInfo{
                    .width = 800,
                    .height = 600,
                    .cameraCut = true,
                    .freezeCullingCamera = true,
                }) ||
            gpuScene.visibleDrawSet(view, 0)->stats.hzbValid) {
            return RHITestResult::fail(
                "GPUScene freeze toggle or camera cut did not invalidate HZB history");
        }
        if (!gpuScene.destroyView(secondView)) {
            return RHITestResult::fail("GPUScene failed to destroy the second isolated View");
        }

        const float4x4 initialWorldMatrix = nodes[0].worldMatrix;
        const float4x4 updatedWorldMatrix = translationMatrix(float3(4.0f, 5.0f, 6.0f));
        nodes[0].worldMatrix = updatedWorldMatrix;
        nodes[0].transformRevision = 2;
        nodes[4].visible = true;
        const render::GPUSceneSyncResult syncResult = gpuScene.sync(
            makeSourceView(primitives, nodes, materials, 2, 2, 1));
        if (syncResult != render::GPUSceneSyncResult::Updated ||
            gpuScene.drawSet().generation != initialDrawSetGeneration ||
            gpuScene.drawSet().revision == initialDrawSetRevision ||
            gpuScene.instanceForRenderNode(0) != instance0 ||
            gpuScene.instance(instance0) == nullptr ||
            gpuScene.instance(instance0)->transformRevision != 2 ||
            !sameMatrix(gpuScene.instance(instance0)->worldMatrix, updatedWorldMatrix) ||
            !sameMatrix(gpuScene.instance(instance0)->previousWorldMatrix, initialWorldMatrix) ||
            gpuScene.visibleDrawSet(view, 0) != nullptr ||
            gpuScene.visibleDrawSet(view, 1) != nullptr) {
            return RHITestResult::fail("GPUScene incremental transform/visibility sync is incorrect");
        }
        const uint64_t updatedDrawSetRevision = gpuScene.drawSet().revision;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 2, 1)) !=
                render::GPUSceneSyncResult::HistoryUpdated ||
            gpuScene.drawSet().generation != initialDrawSetGeneration ||
            gpuScene.drawSet().revision == updatedDrawSetRevision ||
            !sameMatrix(
                gpuScene.instance(instance0)->previousWorldMatrix,
                updatedWorldMatrix)) {
            return RHITestResult::fail("GPUScene previous transform did not converge on the next frame");
        }
        const uint64_t convergedDrawSetRevision = gpuScene.drawSet().revision;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 2, 1)) !=
                render::GPUSceneSyncResult::Unchanged ||
            gpuScene.drawSet().revision != convergedDrawSetRevision) {
            return RHITestResult::fail("GPUScene transform history did not settle after convergence");
        }
        if (!gpuScene.prepareView(view, 0) ||
            gpuScene.visibleDrawSet(view, 0)->instances.size() != 5) {
            return RHITestResult::fail("GPUScene did not refresh VisibleDrawSet after incremental sync");
        }

        std::unique_ptr<render::Buffer> gpuViewBuffer;
        result = context.device.createBuffer(render::BufferDesc{
                .size = 256,
                .structureStride = sizeof(uint32_t),
                .usage = render::BufferUsageBits::Storage |
                    render::BufferUsageBits::Indirect,
            }).transform([&](auto rhiValue) { gpuViewBuffer = std::move(rhiValue); });
        if (!result || gpuViewBuffer == nullptr) {
            return RHITestResult::fail("GPUScene buffer-view test buffer creation failed");
        }
        const uint32_t currentGeneration = gpuScene.drawSet().generation;
        const uint64_t currentRevision = gpuScene.drawSet().revision;
        auto makeVisibleGpuResources = [&]() {
            render::GPUSceneVisibleGPUResources resources;
            resources.instanceVisibilityStates = render::GPUSceneBufferView{
                .buffer = gpuViewBuffer.get(),
                .offset = 0,
                .size = 64,
                .structureStride = sizeof(uint32_t),
            };
            for (uint32_t phaseIndex = 0;
                 phaseIndex < render::kGPUSceneCullPhaseCount;
                 ++phaseIndex) {
                render::GPUSceneCullPhaseGPUView& phase = resources.phases[phaseIndex];
                phase.visibleMeshletIds = render::GPUSceneBufferView{
                    .buffer = gpuViewBuffer.get(),
                    .offset = 0,
                    .size = 64,
                    .structureStride = sizeof(uint32_t),
                };
                for (uint32_t bucket = 0;
                     bucket < render::kGPUSceneRasterDrawBucketCount;
                     ++bucket) {
                    const uint64_t bucketOffset = 64u +
                        static_cast<uint64_t>(phaseIndex) * 64u +
                        static_cast<uint64_t>(bucket) * 16u;
                    phase.buckets[bucket].indirectArguments = render::GPUSceneBufferView{
                        .buffer = gpuViewBuffer.get(),
                        .offset = bucketOffset,
                        .size = 12,
                        .structureStride = sizeof(uint32_t),
                    };
                    phase.buckets[bucket].overflow = render::GPUSceneBufferView{
                        .buffer = gpuViewBuffer.get(),
                        .offset = bucketOffset + 12u,
                        .size = sizeof(uint32_t),
                        .structureStride = sizeof(uint32_t),
                    };
                    phase.buckets[bucket].visibleMeshletCapacity = 16;
                }
            }
            resources.hzb.history[0] = render::GPUSceneBufferView{
                .buffer = gpuViewBuffer.get(),
                .offset = 192,
                .size = 32,
                .structureStride = sizeof(float),
            };
            resources.hzb.history[1] = render::GPUSceneBufferView{
                .buffer = gpuViewBuffer.get(),
                .offset = 224,
                .size = 32,
                .structureStride = sizeof(float),
            };
            resources.hzb.width = 4;
            resources.hzb.height = 4;
            resources.hzb.mipCount = 3;
            const render::GPUSceneVisibleDrawSet* prepared =
                gpuScene.visibleDrawSet(view, 0);
            resources.hzb.historyEpoch = prepared != nullptr
                ? prepared->stats.hzbHistoryEpoch
                : 0;
            resources.hzb.valid = prepared != nullptr && prepared->stats.hzbValid;
            return resources;
        };
        if (!gpuScene.setVisibleGpuResources(view, 0, makeVisibleGpuResources()) ||
            !gpuScene.visibleDrawSet(view, 0)->gpu.validFor(
                currentGeneration,
                currentRevision)) {
            return RHITestResult::fail("GPUScene rejected valid visible GPU buffer views");
        }
        render::GPUSceneVisibleGPUResources staleVisible = makeVisibleGpuResources();
        staleVisible.sourceDrawSetGeneration = currentGeneration;
        staleVisible.sourceDrawSetRevision = currentRevision;
        staleVisible.instanceVisibilityStates.generation = currentGeneration + 1;
        staleVisible.instanceVisibilityStates.revision = currentRevision;
        if (gpuScene.setVisibleGpuResources(view, 0, std::move(staleVisible))) {
            return RHITestResult::fail("GPUScene accepted a stale visible GPU buffer view");
        }
        render::GPUSceneVisibleGPUResources outOfRangeVisible = makeVisibleGpuResources();
        outOfRangeVisible.instanceVisibilityStates.offset = 252;
        outOfRangeVisible.instanceVisibilityStates.size = 8;
        if (gpuScene.setVisibleGpuResources(view, 0, std::move(outOfRangeVisible))) {
            return RHITestResult::fail("GPUScene accepted an out-of-range visible GPU buffer view");
        }
        render::GPUSceneVisibleGPUResources invalidStrideVisible = makeVisibleGpuResources();
        invalidStrideVisible.instanceVisibilityStates.structureStride = 3;
        if (gpuScene.setVisibleGpuResources(view, 0, std::move(invalidStrideVisible))) {
            return RHITestResult::fail("GPUScene accepted an invalid visible GPU buffer stride");
        }

        render::GPUSceneGlobalBufferViews globalViews;
        globalViews.geometries = render::GPUSceneBufferView{
            .buffer = gpuViewBuffer.get(),
            .offset = 0,
            .size = 16,
            .structureStride = sizeof(uint32_t),
        };
        globalViews.materials = render::GPUSceneBufferView{
            .buffer = gpuViewBuffer.get(),
            .offset = 16,
            .size = 16,
            .structureStride = sizeof(uint32_t),
        };
        globalViews.instances = render::GPUSceneBufferView{
            .buffer = gpuViewBuffer.get(),
            .offset = 32,
            .size = 16,
            .structureStride = sizeof(uint32_t),
        };
        globalViews.drawKeys = render::GPUSceneBufferView{
            .buffer = gpuViewBuffer.get(),
            .offset = 48,
            .size = 16,
            .structureStride = sizeof(uint32_t),
        };
        if (!gpuScene.setGlobalBufferViews(globalViews) ||
            !gpuScene.globalBufferViews().validFor(currentGeneration, currentRevision)) {
            return RHITestResult::fail("GPUScene rejected valid global GPU buffer views");
        }
        render::GPUSceneGlobalBufferViews staleGlobal = gpuScene.globalBufferViews();
        staleGlobal.geometries.generation = currentGeneration + 1;
        if (gpuScene.setGlobalBufferViews(std::move(staleGlobal)) ||
            !gpuScene.globalBufferViews().validFor(currentGeneration, currentRevision)) {
            return RHITestResult::fail("GPUScene accepted a stale global GPU buffer view");
        }
        render::GPUSceneGlobalBufferViews outOfRangeGlobal = gpuScene.globalBufferViews();
        outOfRangeGlobal.geometries.offset = 252;
        outOfRangeGlobal.geometries.size = 8;
        if (gpuScene.setGlobalBufferViews(std::move(outOfRangeGlobal)) ||
            !gpuScene.globalBufferViews().validFor(currentGeneration, currentRevision)) {
            return RHITestResult::fail("GPUScene accepted an out-of-range global GPU buffer view");
        }

        const auto tables = gpuScene.drawSet().tableRevisions;
        const auto fingerprint = gpuScene.material(material0)->payloadFingerprint;
        materials[0].baseColorFactor.x = .25f;
        materials[0].emissiveFactor.y = .5f;
        materials[0].roughnessFactor = .38f;
        materials[0].metallicFactor = .7f;
        materials[0].baseColorFactor.w = .75f;
        auto colorSource = makeSourceView(primitives, nodes, materials, 2, 2, 1);
        colorSource.materialRevision = 1;
        if (gpuScene.sync(colorSource) != render::GPUSceneSyncResult::Updated ||
            gpuScene.drawSet().generation != currentGeneration ||
            gpuScene.drawSet().tableRevisions.instances != tables.instances ||
            gpuScene.drawSet().tableRevisions.materials == tables.materials ||
            gpuScene.instanceForRenderNode(0) != instance0 || !gpuScene.material(material0) ||
            gpuScene.material(material0)->material.baseColorFactor.x != .25f ||
            gpuScene.material(material0)->material.emissiveFactor.y != .5f ||
            gpuScene.material(material0)->material.roughnessFactor != .38f ||
            gpuScene.material(material0)->material.metallicFactor != .7f ||
            gpuScene.material(material0)->material.baseColorFactor.w != .75f ||
            gpuScene.material(material0)->payloadFingerprint == fingerprint ||
            gpuScene.sync(colorSource) != render::GPUSceneSyncResult::Unchanged) {
            return RHITestResult::fail("GPUScene did not isolate parameter edits from geometry and instances");
        }

        // A later incompatible edit must leave the already-inspected material untouched.
        materials[0].baseColorFactor.x = .75f;
        materials[1].baseColorFactor.w = .5f;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 2, 3)) !=
                render::GPUSceneSyncResult::RebuildRequired ||
            gpuScene.material(material0)->material.baseColorFactor.x != .25f) {
            return RHITestResult::fail("GPUScene partially applied an incompatible material edit");
        }
        materials[1].baseColorFactor.w = 1.f;
        materials[0].alphaMode = "MASK";
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 2, 3)) !=
            render::GPUSceneSyncResult::RebuildRequired) {
            return RHITestResult::fail("GPUScene did not request rebuild after a material change");
        }
        result = gpuScene.rebuild(makeSourceView(primitives, nodes, materials, 2, 2, 3), log);
        if (!result || gpuScene.geometry(geometry0) != nullptr ||
            gpuScene.material(material0) != nullptr || gpuScene.instance(instance0) != nullptr ||
            gpuScene.drawSet().generation == initialDrawSetGeneration ||
            gpuScene.stats().drawSetGeneration != gpuScene.drawSet().generation) {
            return RHITestResult::fail("GPUScene generational source IDs survived a full rebuild");
        }
        if (!gpuScene.prepareView(view, 0)) {
            return RHITestResult::fail("GPUScene View did not survive a source rebuild");
        }

        if (!gpuScene.destroyView(view) || gpuScene.prepareView(view, 0)) {
            return RHITestResult::fail("GPUScene accepted a destroyed View ID");
        }
        const render::GPUSceneViewId replacementView = gpuScene.createView();
        if (replacementView.index != view.index || replacementView.generation == view.generation) {
            return RHITestResult::fail("GPUScene did not increment the reused View generation");
        }

        std::vector<scene::RenderPrimitive> invalidPrimitives{
            makeTrianglePrimitive(),
            makeTrianglePrimitive(),
        };
        invalidPrimitives[0].indexCount = 4;
        invalidPrimitives[1].indices[2] = 9;
        std::vector<scene::RenderNode> invalidNodes(2);
        for (uint32_t index = 0; index < invalidNodes.size(); ++index) {
            invalidNodes[index].object = objectA;
            invalidNodes[index].nodeIndex = static_cast<int32_t>(index);
            invalidNodes[index].renderPrimitiveIndex = static_cast<int32_t>(index);
            invalidNodes[index].materialIndex = 0;
        }
        std::vector<scene::RenderMaterial> invalidMaterials(1);
        render::GPUScene invalidGpuScene;
        std::string invalidLog;
        result = invalidGpuScene.rebuild(
            makeSourceView(
                invalidPrimitives,
                invalidNodes,
                invalidMaterials,
                1,
                1,
                1),
            invalidLog);
        const std::span<const render::GPUSceneInvalidPrimitiveDiagnostic> diagnostics =
            invalidGpuScene.invalidPrimitiveDiagnostics();
        if (!result || invalidGpuScene.stats().invalidPrimitiveCount != 2 ||
            invalidGpuScene.stats().invalidIndexCountPrimitiveCount != 1 ||
            invalidGpuScene.stats().outOfRangeIndexPrimitiveCount != 1 ||
            invalidGpuScene.stats().skippedRenderNodeCount != 2 ||
            invalidGpuScene.stats().instanceCount != 0 || diagnostics.size() != 2 ||
            diagnostics[0].reason !=
                render::GPUSceneInvalidPrimitiveReason::IndexCountNotMultipleOfThree ||
            diagnostics[1].reason != render::GPUSceneInvalidPrimitiveReason::IndexOutOfRange ||
            diagnostics[1].indexOffset != 2 || diagnostics[1].vertexIndex != 9 ||
            invalidLog.find("invalid triangle primitive") == std::string::npos) {
            return RHITestResult::fail("GPUScene invalid triangle diagnostics are incorrect");
        }

        const uint32_t generationBeforeClear = gpuScene.drawSet().generation;
        gpuScene.clearSource();
        if (gpuScene.drawSet().generation == generationBeforeClear ||
            gpuScene.drawSet().generation == 0 ||
            gpuScene.stats().drawSetGeneration != gpuScene.drawSet().generation ||
            gpuScene.stats().instanceCount != 0) {
            return RHITestResult::fail("GPUScene clearSource did not advance DrawSet generation");
        }

        render::RenderSubsystemHost host;
        if (!render::registerBuiltInRenderSubsystems(host, log) ||
            !host.isRegistered(render::GPUSceneSubsystem::kSubsystemId)) {
            return RHITestResult::fail("GPUSceneSubsystem was not registered as a built-in subsystem: " + log);
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneCPUCoreTest);

class GPUSceneCompositeFlatSourceTest final : public RHITest {
public:
    GPUSceneCompositeFlatSourceTest()
    {
        type = RHITestType::Resource;
        name = "gpu_scene_composite_flat_source";
    }

    RHITestResult run(RHITestContext&) override
    {
        std::vector<scene::RenderPrimitive> primitives{
            makeTrianglePrimitive(),
            makeTrianglePrimitive(0.25f),
        };
        primitives[0].name = "source A triangle";
        primitives[0].meshIndex = 0;
        primitives[0].primitiveIndex = 0;
        primitives[0].materialIndex = 0;
        primitives[1].name = "source B triangle";
        primitives[1].meshIndex = 0;
        primitives[1].primitiveIndex = 0;
        primitives[1].materialIndex = 1;

        std::vector<scene::RenderMaterial> materials(2);
        materials[0].name = "source A material";
        materials[1].name = "source B material";
        materials[1].baseColorFactor = float4(0.25f, 0.5f, 0.75f, 1.0f);

        const scene::SceneEntity objectA = static_cast<scene::SceneEntity>(101);
        const scene::SceneEntity objectB = static_cast<scene::SceneEntity>(202);
        std::vector<scene::RenderNode> nodes(2);
        nodes[0].object = objectA;
        nodes[0].nodeIndex = 0;
        nodes[0].renderPrimitiveIndex = 0;
        nodes[0].materialIndex = 0;
        nodes[0].worldMatrix = translationMatrix(float3(1.0f, 0.0f, 0.0f));
        nodes[0].transformRevision = 1;
        nodes[1].object = objectB;
        nodes[1].nodeIndex = 1;
        nodes[1].renderPrimitiveIndex = 1;
        nodes[1].materialIndex = 1;
        nodes[1].worldMatrix = translationMatrix(float3(-2.0f, 0.0f, 0.0f));
        nodes[1].transformRevision = 1;

        render::GPUScene gpuScene;
        std::string log;
        render::Result<> result = gpuScene.rebuild(
            makeSourceView(primitives, nodes, materials, 1, 1, 1),
            log);
        if (!result) {
            return RHITestResult::fail(
                "GPUScene failed to build a flattened composite source: " + log);
        }

        const render::GPUSceneGeometryId geometryA =
            gpuScene.geometryForRenderPrimitive(0);
        const render::GPUSceneGeometryId geometryB =
            gpuScene.geometryForRenderPrimitive(1);
        const render::GPUSceneMaterialId materialA =
            gpuScene.materialForSourceMaterial(0);
        const render::GPUSceneInstanceId instanceA =
            gpuScene.instanceForRenderNode(0);
        const render::GPUSceneInstanceId instanceB =
            gpuScene.instanceForRenderNode(1);
        const render::GPUSceneGeometryRecord* geometrySourceA =
            gpuScene.geometry(geometryA);
        const render::GPUSceneGeometryRecord* geometrySourceB =
            gpuScene.geometry(geometryB);
        if (gpuScene.stats().geometryCount != 2 ||
            gpuScene.stats().materialCount != 2 ||
            gpuScene.stats().instanceCount != 2 ||
            gpuScene.stats().geometryPayloadConflictCount != 1 ||
            !geometryA || !geometryB || geometryA == geometryB ||
            !materialA || !instanceA || !instanceB ||
            geometrySourceA == nullptr || geometrySourceB == nullptr ||
            geometrySourceA->meshIndex != 0 || geometrySourceB->meshIndex != 0 ||
            geometrySourceA->primitiveIndex != 0 ||
            geometrySourceB->primitiveIndex != 0 ||
            geometrySourceA->payloadFingerprint == geometrySourceB->payloadFingerprint ||
            gpuScene.instancesForObject(objectA).size() != 1 ||
            gpuScene.instancesForObject(objectB).size() != 1 ||
            gpuScene.instance(instanceA) == nullptr ||
            gpuScene.instance(instanceA)->sourceObject != objectA ||
            gpuScene.instance(instanceB) == nullptr ||
            gpuScene.instance(instanceB)->sourceObject != objectB) {
            return RHITestResult::fail(
                "GPUScene flattened composite identity or duplicate local primitive handling is incorrect");
        }

        const uint32_t initialGeneration = gpuScene.drawSet().generation;
        const uint64_t initialRevision = gpuScene.drawSet().revision;
        const float4x4 previousWorldB = nodes[1].worldMatrix;
        const float4x4 updatedWorldB =
            translationMatrix(float3(-2.0f, 3.0f, 4.0f));
        nodes[1].worldMatrix = updatedWorldB;
        nodes[1].transformRevision = 2;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 1, 1)) !=
                render::GPUSceneSyncResult::Updated ||
            gpuScene.drawSet().generation != initialGeneration ||
            gpuScene.drawSet().revision == initialRevision ||
            gpuScene.instanceForRenderNode(0) != instanceA ||
            gpuScene.instanceForRenderNode(1) != instanceB ||
            gpuScene.instance(instanceB) == nullptr ||
            !sameMatrix(gpuScene.instance(instanceB)->worldMatrix, updatedWorldB) ||
            !sameMatrix(gpuScene.instance(instanceB)->previousWorldMatrix, previousWorldB)) {
            return RHITestResult::fail(
                "GPUScene composite transform sync did not preserve IDs and transform history");
        }

        const uint64_t updatedRevision = gpuScene.drawSet().revision;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 1, 1)) !=
                render::GPUSceneSyncResult::HistoryUpdated ||
            gpuScene.drawSet().generation != initialGeneration ||
            gpuScene.drawSet().revision == updatedRevision ||
            gpuScene.instance(instanceB) == nullptr ||
            !sameMatrix(
                gpuScene.instance(instanceB)->previousWorldMatrix,
                updatedWorldB)) {
            return RHITestResult::fail(
                "GPUScene composite transform history did not converge on the next sync");
        }

        const uint64_t convergedRevision = gpuScene.drawSet().revision;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 1, 1)) !=
                render::GPUSceneSyncResult::Unchanged ||
            gpuScene.drawSet().generation != initialGeneration ||
            gpuScene.drawSet().revision != convergedRevision) {
            return RHITestResult::fail(
                "GPUScene composite transform history did not settle after convergence");
        }

        nodes[0].visible = false;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 2, 1)) !=
                render::GPUSceneSyncResult::Updated ||
            gpuScene.drawSet().generation != initialGeneration ||
            gpuScene.instanceForRenderNode(0) != instanceA ||
            gpuScene.instance(instanceA) == nullptr ||
            gpuScene.instance(instanceA)->visible ||
            gpuScene.instance(instanceB) == nullptr ||
            !gpuScene.instance(instanceB)->visible) {
            return RHITestResult::fail(
                "GPUScene composite visibility update did not remain incremental");
        }
        const render::GPUSceneViewId view = gpuScene.createView();
        if (!view || !gpuScene.prepareView(view, 0) ||
            gpuScene.visibleDrawSet(view, 0) == nullptr ||
            gpuScene.visibleDrawSet(view, 0)->instances.size() != 1 ||
            gpuScene.visibleDrawSet(view, 0)->instances.front() != instanceB) {
            return RHITestResult::fail(
                "GPUScene composite visibility did not refresh the visible DrawSet");
        }

        nodes[1].visible = false;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 3, 1)) !=
                render::GPUSceneSyncResult::Updated ||
            !gpuScene.prepareView(view, 0) ||
            !gpuScene.visibleDrawSet(view, 0)->instances.empty() ||
            gpuScene.instances().size() != 2 ||
            gpuScene.instanceForRenderNode(0) != instanceA ||
            gpuScene.instanceForRenderNode(1) != instanceB) {
            return RHITestResult::fail(
                "All-disabled GPUScene must have no candidates and preserve global instance IDs");
        }
        nodes[0].visible = true;
        nodes[1].visible = true;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 4, 1)) !=
                render::GPUSceneSyncResult::Updated ||
            !gpuScene.prepareView(view, 0) ||
            gpuScene.visibleDrawSet(view, 0)->instances !=
                std::vector<render::GPUSceneInstanceId>{instanceA, instanceB}) {
            return RHITestResult::fail(
                "Re-enabled GPUScene candidates must retain their original global instance IDs");
        }

        primitives.push_back(makeTrianglePrimitive(-0.25f));
        primitives.back().name = "source C triangle";
        primitives.back().meshIndex = 0;
        primitives.back().primitiveIndex = 0;
        primitives.back().materialIndex = 2;
        materials.emplace_back();
        materials.back().name = "source C material";
        const scene::SceneEntity objectC = static_cast<scene::SceneEntity>(303);
        scene::RenderNode nodeC;
        nodeC.object = objectC;
        nodeC.nodeIndex = 2;
        nodeC.renderPrimitiveIndex = 2;
        nodeC.materialIndex = 2;
        nodeC.worldMatrix = translationMatrix(float3(0.0f, 5.0f, 0.0f));
        nodeC.transformRevision = 2;
        nodes.push_back(nodeC);
        render::GPUSceneSourceView expandedSource =
            makeSourceView(primitives, nodes, materials, 2, 4, 2);
        expandedSource.structuralRevision = 2;
        if (gpuScene.sync(expandedSource) !=
            render::GPUSceneSyncResult::RebuildRequired) {
            return RHITestResult::fail(
                "GPUScene did not request a rebuild after adding a composite source");
        }

        result = gpuScene.rebuild(expandedSource, log);
        const render::GPUSceneInstanceId instanceC =
            gpuScene.instanceForRenderNode(2);
        if (!result || gpuScene.drawSet().generation == initialGeneration ||
            gpuScene.geometry(geometryA) != nullptr ||
            gpuScene.material(materialA) != nullptr ||
            gpuScene.instance(instanceA) != nullptr ||
            gpuScene.stats().geometryCount != 3 ||
            gpuScene.stats().materialCount != 3 ||
            gpuScene.stats().instanceCount != 3 ||
            !instanceC || gpuScene.instance(instanceC) == nullptr ||
            gpuScene.instance(instanceC)->sourceObject != objectC ||
            gpuScene.instancesForObject(objectC).size() != 1 ||
            !gpuScene.prepareView(view, 0)) {
            return RHITestResult::fail(
                "GPUScene composite topology rebuild did not replace generations and mappings");
        }

        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneCompositeFlatSourceTest);

class GPUSceneSourceOverrideLeaseTest final : public RHITest {
public:
    GPUSceneSourceOverrideLeaseTest()
    {
        type = RHITestType::Resource;
        name = "gpu_scene_source_override_lease";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::GPUSceneSubsystem subsystem;
        scene::Scene sceneA;
        scene::Scene sceneB;
        std::string log;
        render::GPUSceneSourceOverrideToken first;
        render::GPUSceneSourceOverrideToken second;
        render::GPUSceneSourceOverrideToken conflict;

        if (!subsystem.acquireSourceOverride(&sceneA, log).transform([&](auto value) { first = std::move(value); }) || !first ||
            subsystem.sourceOverride() != &sceneA) {
            return RHITestResult::fail("GPUScene failed to acquire the first source override lease: " + log);
        }
        if (!subsystem.acquireSourceOverride(&sceneA, log).transform([&](auto value) { second = std::move(value); }) || !second ||
            second == first) {
            return RHITestResult::fail("GPUScene failed to share a source override lease for the same Scene: " + log);
        }
        if (subsystem.acquireSourceOverride(&sceneB, log).transform([&](auto value) { conflict = std::move(value); }) || conflict ||
            subsystem.sourceOverride() != &sceneA) {
            return RHITestResult::fail("GPUScene accepted concurrent source override leases for different Scenes");
        }

        subsystem.setSourceOverride(&sceneB);
        if (subsystem.sourceOverride() != &sceneA) {
            return RHITestResult::fail("Legacy source override replaced an active lease");
        }
        if (!subsystem.releaseSourceOverride(first) ||
            subsystem.sourceOverride() != &sceneA) {
            return RHITestResult::fail("Releasing one shared lease cleared another consumer's lease");
        }
        if (subsystem.releaseSourceOverride(first)) {
            return RHITestResult::fail("GPUScene accepted a stale source override lease token");
        }
        if (!subsystem.releaseSourceOverride(second) ||
            subsystem.sourceOverride() != &sceneB) {
            return RHITestResult::fail("GPUScene did not restore the compatible legacy override after the last lease");
        }
        if (!subsystem.clearSourceOverride(&sceneB) || subsystem.sourceOverride() != nullptr) {
            return RHITestResult::fail("GPUScene failed to clear the legacy source override after lease release");
        }
        if (subsystem.releaseSourceOverride({}) ||
            subsystem.releaseSourceOverride(second)) {
            return RHITestResult::fail("GPUScene accepted an invalid or stale source override lease token");
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneSourceOverrideLeaseTest);

class GPUSceneGPUResourcesTest final : public RHITest {
public:
    GPUSceneGPUResourcesTest()
    {
        type = RHITestType::Command;
        name = "gpu_scene_global_gpu_resources";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic GPUScene GPU Resources Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            return render::hasError(result, render::Error::Unsupported)
                ? RHITestResult::skip(std::string("createDevice returned ") + toString(result))
                : RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        if (!device->capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("GPUScene binding test requires bindless buffers");
        }
        render::Queue* queue = device->getQueue(render::QueueType::Graphics);
        if (queue == nullptr) {
            return RHITestResult::skip("GPUScene GPU resources test requires a graphics queue");
        }

        std::string log;
        render::RenderSubsystemHost host;
        if (!render::registerBuiltInRenderSubsystems(host, log)) {
            return RHITestResult::fail("GPUScene built-in registration failed: " + log);
        }
        result = host.initialize(*device, 3, log);
        if (!result || !host.activate(render::GPUSceneSubsystem::kSubsystemId, log)) {
            return RHITestResult::fail("GPUScene subsystem activation failed: " + log);
        }
        auto* subsystem = host.get<render::GPUSceneSubsystem>();
        if (subsystem == nullptr) {
            return RHITestResult::fail("GPUScene subsystem lookup failed after activation");
        }

        std::shared_ptr<render::ResourceRegistry> registry;
        result = metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto rhiValue) { registry = std::move(rhiValue); });
        if (!result) { return RHITestResult::fail("Device registry unavailable"); }

        std::vector<scene::RenderPrimitive> primitives{
            makeCanonicalRasterPrimitive(),
            makeTrianglePrimitive(0.25f),
        };
        std::vector<scene::RenderMaterial> materials(2);
        materials[0].name = "GPUScene GPU material";
        materials[0].baseColorTexture.textureIndex = 7;
        materials[0].baseColorTexture.texCoord = 1;
        materials[0].baseColorTexture.uvTransform = {
            2.0f, 0.0f, 0.25f,
            0.0f, 3.0f, 0.5f,
        };
        materials[0].metallicRoughnessTexture.textureIndex = 8;
        materials[0].normalTexture.textureIndex = 9;
        materials[0].occlusionTexture.textureIndex = 10;
        materials[0].emissiveTexture.textureIndex = 11;
        materials[0].transmissionTexture.textureIndex = 12;
        materials[0].thicknessTexture.textureIndex = 13;
        materials[0].diffuseTransmissionTexture.textureIndex = 14;
        materials[0].diffuseTransmissionColorTexture.textureIndex = 15;
        materials[1].name = "GPUScene retained blend material";
        materials[1].alphaMode = "BLEND";
        std::vector<scene::RenderNode> nodes(4);
        for (uint32_t nodeIndex = 0; nodeIndex < 3; ++nodeIndex) {
            nodes[nodeIndex].object = static_cast<scene::SceneEntity>(nodeIndex + 1);
            nodes[nodeIndex].nodeIndex = static_cast<int32_t>(nodeIndex);
            nodes[nodeIndex].renderPrimitiveIndex = nodeIndex < 2 ? 0 : 1;
            nodes[nodeIndex].materialIndex = nodeIndex == 1 ? 1 : 0;
            nodes[nodeIndex].transformRevision = 1;
        }
        nodes[3].object = static_cast<scene::SceneEntity>(4);
        nodes[3].nodeIndex = 3;
        nodes[3].renderPrimitiveIndex = scene::kInvalidSceneIndex;

        std::unique_ptr<render::CommandPool> commandPool;
        result = device->createCommandPool(*queue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
        if (!result || commandPool == nullptr) {
            return RHITestResult::fail(
                std::string("createCommandPool returned ") + toString(result));
        }

        auto submitFrame = [&]<typename Check>(
                               uint64_t frameIndex,
                               uint32_t frameSlot,
                               Check&& check) -> RHITestResult {
            log.clear();
            render::Result<> frameResult = host.beginFrame(frameIndex, frameSlot, nullptr, log);
            if (!frameResult) {
                return RHITestResult::fail("GPUScene beginFrame failed: " + log);
            }
            std::unique_ptr<render::CommandBuffer> commandBuffer;
            frameResult = commandPool->createCommandBuffer().transform([&](auto rhiValue) { commandBuffer = std::move(rhiValue); });
            if (!frameResult || commandBuffer == nullptr || !commandBuffer->begin()) {
                host.endFrame();
                return RHITestResult::fail("GPUScene command-buffer creation/begin failed");
            }
            constexpr std::array<render::RenderSubsystemId, 1> kRequired{
                render::GPUSceneSubsystem::kSubsystemId,
            };
            frameResult = host.recordPreGraph(
                *commandBuffer,
                nullptr,
                kRequired,
                log);
            if (!frameResult) {
                host.endFrame();
                return RHITestResult::fail("GPUScene recordPreGraph failed: " + log);
            }
            RHITestResult checkResult = [&]() {
                if constexpr (requires { check(*commandBuffer); }) {
                    return check(*commandBuffer);
                } else {
                    return check();
                }
            }();
            if (!checkResult.passed) {
                host.endFrame();
                return checkResult;
            }
            frameResult = host.recordPostGraph(
                *commandBuffer,
                nullptr,
                kRequired,
                log);
            if (!frameResult || !commandBuffer->end()) {
                host.endFrame();
                return RHITestResult::fail("GPUScene command recording failed: " + log);
            }
            std::unique_ptr<render::Fence> fence;
            frameResult = device->createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
            if (!frameResult || fence == nullptr) {
                host.endFrame();
                return RHITestResult::fail("GPUScene fence creation failed");
            }
            render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
            frameResult = queue->submit(render::QueueSubmitDesc{
                .commandBuffers = {commandBuffers, 1},
                .signalFence = fence.get(),
            });
            if (frameResult) {
                frameResult = fence->wait(5'000'000'000ull);
            }
            host.endFrame();
            return frameResult
                ? RHITestResult::pass()
                : RHITestResult::fail(
                    std::string("GPUScene submit/wait returned ") + toString(frameResult));
        };

        // A newly activated subsystem with no World/Scene must remain a valid
        // no-op until a non-zero DrawSet generation exists.
        RHITestResult emptyFrameResult = submitFrame(0, 0, [&]() {
            if (subsystem->globalBufferViews().validFor(0, 0) ||
                subsystem->gpuUploadStats().fullUploadCount != 0) {
                return RHITestResult::fail("GPUScene uploaded invalid generation-zero resources");
            }
            return RHITestResult::pass();
        });
        if (!emptyFrameResult.passed) {
            return emptyFrameResult;
        }
        result = subsystem->scene().rebuild(
            makeSourceView(primitives, nodes, materials, 1, 1, 1),
            log);
        if (!result) {
            return RHITestResult::fail("GPUScene test DrawSet rebuild failed: " + log);
        }
        if (subsystem->instances().size() != 3 ||
            subsystem->instanceForRenderNode(3) ||
            subsystem->stats().skippedRenderNodeCount != 1) {
            return RHITestResult::fail(
                "GPUScene did not skip the invalid RenderNode without creating an instance hole");
        }
        for (uint32_t instanceIndex = 0;
             instanceIndex < subsystem->instances().size();
             ++instanceIndex) {
            if (subsystem->instances()[instanceIndex].id.index != instanceIndex) {
                return RHITestResult::fail(
                    "GPUScene global instance IDs are not dense after skipped nodes");
            }
        }

        render::GPUSceneConsumerBindings bindings;
        render::Buffer* firstGeometry = nullptr;
        render::Buffer* firstMaterial = nullptr;
        render::Buffer* firstInstance = nullptr;
        render::Buffer* firstDrawKeys = nullptr;
        std::unique_ptr<render::Buffer> canonicalReadback;
        constexpr uint64_t kGeometryReadbackOffset = 0;
        constexpr uint64_t kOpenPBRMaterialReadbackOffset = 2u * sizeof(render::GPUSceneGPUGeometryRecord);
        constexpr uint64_t kDescriptorRemapReadbackOffset =
            kOpenPBRMaterialReadbackOffset + 2u * sizeof(render::GPUSceneGPUMaterialRecord);
        constexpr uint64_t kCanonicalReadbackSize = kDescriptorRemapReadbackOffset +
            2u * render::kGPUSceneMaterialTextureSlotCount * sizeof(render::GPUSceneGPUDescriptorRemapRecord);
        uint32_t firstGeneration = 0;
        uint64_t firstRevision = 0;
        RHITestResult frameResult = submitFrame(1, 1, [&](render::CommandBuffer& commandBuffer) {
            const render::GPUSceneGlobalBufferViews& views = subsystem->globalBufferViews();
            firstGeneration = subsystem->drawSet().generation;
            firstRevision = subsystem->drawSet().revision;
            if (!views.validFor(firstGeneration, firstRevision) ||
                !views.geometries.valid() || !views.materials.valid() ||
                !views.instances.valid() || !views.drawKeys.valid() ||
                !views.drawInstanceIds.valid() ||
                !views.descriptorRemap.valid()) {
                return RHITestResult::fail("GPUScene did not publish all mandatory global buffer views");
            }
            const std::array mandatory{
                views.geometries.buffer,
                views.materials.buffer,
                views.instances.buffer,
                views.drawKeys.buffer,
                views.drawInstanceIds.buffer,
                views.descriptorRemap.buffer,
            };
            for (render::Buffer* buffer : mandatory) {
                if (buffer == nullptr ||
                    buffer->desc().memoryLocation != render::MemoryLocation::Device ||
                    !render::hasFlag(buffer->desc().usage, render::BufferUsageBits::Storage) ||
                    !render::hasFlag(
                        buffer->desc().usage,
                        render::BufferUsageBits::TransferDestination)) {
                    return RHITestResult::fail("GPUScene global buffer is not device-local Storage|TransferDestination");
                }
            }
            if (views.geometries.size != 2u * sizeof(render::GPUSceneGPUGeometryRecord) ||
                views.materials.size !=
                    2u * sizeof(render::GPUSceneGPUMaterialRecord) ||
                views.descriptorRemap.size !=
                    2u * render::kGPUSceneMaterialTextureSlotCount *
                        sizeof(render::GPUSceneGPUDescriptorRemapRecord)) {
                return RHITestResult::fail(
                    "GPUScene metadata ABI is invalid or standalone geometry payload was allocated");
            }
            firstGeometry = views.geometries.buffer;
            firstMaterial = views.materials.buffer;
            firstInstance = views.instances.buffer;
            firstDrawKeys = views.drawKeys.buffer;
            log.clear();
            render::Result<> bindingResult =
                subsystem->createBindings(log).transform([&](auto value) { bindings = std::move(value); });
            if (!bindingResult || !bindings.validFor(views) ||
                !bindings[render::GPUSceneGlobalBufferKind::Geometries].valid() ||
                !bindings[render::GPUSceneGlobalBufferKind::Instances].valid() ||
                !bindings[render::GPUSceneGlobalBufferKind::DescriptorRemap].valid()) {
                return RHITestResult::fail("GPUScene consumer binding creation failed: " + log);
            }
            const auto writesBeforeConsumer = registry->stats().descriptorWrites;
            render::GPUSceneConsumerBindings secondConsumer;
            if (!subsystem->createBindings(log).transform([&](auto value) { secondConsumer = std::move(value); }) ||
                registry->stats().descriptorWrites != writesBeforeConsumer ||
                secondConsumer[render::GPUSceneGlobalBufferKind::Instances].shaderValue() != views.instances.resource.shaderValue()) {
                return RHITestResult::fail("GPUScene consumers duplicated the producer's descriptor identity");
            }
            if (subsystem->gpuUploadStats().fullUploadCount != 1 ||
                subsystem->gpuUploadStats().instanceUploadCount != 0) {
                return RHITestResult::fail("GPUScene full-upload statistics are incorrect");
            }

            render::Result<> readbackResult = device->createBuffer(render::BufferDesc{
                    .size = kCanonicalReadbackSize,
                    .usage = render::BufferUsageBits::TransferDestination,
                    .memoryLocation = render::MemoryLocation::HostReadback,
                    .queueAccess = render::QueueAccessBits::Graphics,
                }).transform([&](auto rhiValue) { canonicalReadback = std::move(rhiValue); });
            if (!readbackResult || canonicalReadback == nullptr) {
                return RHITestResult::fail(
                    "GPUScene canonical payload readback allocation failed");
            }

            const std::array sourceViews{
                &views.geometries,
                &views.materials,
                &views.descriptorRemap,
            };
            std::array<render::BufferBarrierDesc, sourceViews.size()> toCopy{};
            std::array<render::BufferBarrierDesc, sourceViews.size()> toRead{};
            for (size_t index = 0; index < sourceViews.size(); ++index) {
                toCopy[index] = render::BufferBarrierDesc{
                    .buffer = sourceViews[index]->buffer,
                    .before = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
                    .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                    .range = {.offset = 0, .size = sourceViews[index]->size},
                };
                toRead[index] = render::BufferBarrierDesc{
                    .buffer = sourceViews[index]->buffer,
                    .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                    .after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
                    .range = {.offset = 0, .size = sourceViews[index]->size},
                };
            }
            render::BufferBarrierDesc readbackDestination{
                .buffer = canonicalReadback.get(),
                .before = {},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
                .range = {.offset = 0, .size = kCanonicalReadbackSize},
            };
            if (auto commandResult = commandBuffer.synchronize(render::BarrierDesc{
                .buffers = {&readbackDestination, 1},
            }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            if (auto commandResult = commandBuffer.synchronize(render::BarrierDesc{
                .buffers = toCopy,
            }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            const std::array destinationOffsets{
                kGeometryReadbackOffset,
                kOpenPBRMaterialReadbackOffset,
                kDescriptorRemapReadbackOffset,
            };
            for (size_t index = 0; index < sourceViews.size(); ++index) {
                {
                    auto sourceSlice = (sourceViews[index]->buffer)->slice({0, sourceViews[index]->size});
                    if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
                    auto destinationSlice = canonicalReadback.get()->slice({destinationOffsets[index], sourceViews[index]->size});
                    if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
                    if (auto commandResult = commandBuffer.copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
                }
            }
            if (auto commandResult = commandBuffer.synchronize(render::BarrierDesc{
                .buffers = toRead,
            }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
            return RHITestResult::pass();
        });
        if (!frameResult.passed) {
            return frameResult;
        }

        canonicalReadback->invalidate({0, kCanonicalReadbackSize});
        const void* canonicalMapped = canonicalReadback->map();
        if (canonicalMapped == nullptr) {
            return RHITestResult::fail("GPUScene canonical payload readback did not map");
        }
        const auto* canonicalBytes = static_cast<const uint8_t*>(canonicalMapped);
        std::array<render::GPUSceneGPUGeometryRecord, 2> geometryRecords;
        std::array<render::GPUSceneGPUMaterialRecord, 2> materialRecords;
        std::array<
            render::GPUSceneGPUDescriptorRemapRecord,
            2u * render::kGPUSceneMaterialTextureSlotCount>
            descriptorRemapRecords;
        std::memcpy(
            geometryRecords.data(),
            canonicalBytes + kGeometryReadbackOffset,
            sizeof(geometryRecords));
        std::memcpy(
            materialRecords.data(),
            canonicalBytes + kOpenPBRMaterialReadbackOffset,
            sizeof(materialRecords));
        std::memcpy(
            descriptorRemapRecords.data(),
            canonicalBytes + kDescriptorRemapReadbackOffset,
            sizeof(descriptorRemapRecords));
        canonicalReadback->unmap();

        for (const auto& geometry : geometryRecords) {
            if (geometry.payload != std::array<uint32_t, 4>{UINT32_MAX, UINT32_MAX, UINT32_MAX, 0} ||
                geometry.counts[3] != 0 || geometry.counts[0] != 3 || geometry.identity[1] == 0) {
                return RHITestResult::fail("GPUScene geometry metadata contains standalone raster payload or lost identity/counts");
            }
        }
        if (materialRecords[0].baseColorTexture.textureIndex != 0 ||
            materialRecords[0].baseColorTexture.texCoord != 1 ||
            std::to_array(materialRecords[0].baseColorTexture.transform0) !=
                std::array<float, 4>{2.0f, 0.0f, 0.25f, 0.0f} ||
            std::to_array(materialRecords[0].baseColorTexture.transform1) !=
                std::array<float, 4>{0.0f, 3.0f, 0.5f, 0.0f} ||
            materialRecords[0].transmissionTexture.textureIndex != 5 ||
            materialRecords[0].identity[0] != 0 ||
            materialRecords[1].baseColorTexture.textureIndex != 6 ||
            materialRecords[1].identity[0] != 1) {
            return RHITestResult::fail(
                "GPUScene OpenPBR material ABI or texture-remap indices are incorrect");
        }
        for (uint32_t textureSlot = 0;
             textureSlot < render::kGPUSceneMaterialTextureSlotCount;
             ++textureSlot) {
            const render::GPUSceneGPUDescriptorRemapRecord& remap =
                descriptorRemapRecords[textureSlot];
            if (remap.logicalTextureId != static_cast<int32_t>(7 + textureSlot) ||
                remap.descriptorIndex != std::numeric_limits<uint32_t>::max() ||
                remap.materialIndex != 0 || remap.textureSlot != textureSlot) {
                return RHITestResult::fail(
                    "GPUScene descriptor remap lost a logical material texture reference");
            }
        }
        if (descriptorRemapRecords[render::kGPUSceneMaterialTextureSlotCount].logicalTextureId != scene::kInvalidSceneIndex ||
            descriptorRemapRecords[render::kGPUSceneMaterialTextureSlotCount].descriptorIndex !=
                std::numeric_limits<uint32_t>::max() ||
            descriptorRemapRecords[render::kGPUSceneMaterialTextureSlotCount].materialIndex != 1 ||
            descriptorRemapRecords[render::kGPUSceneMaterialTextureSlotCount].textureSlot != 0) {
            return RHITestResult::fail(
                "GPUScene invalid logical textures were written back as consumer descriptors");
        }

        nodes[0].worldMatrix = translationMatrix(float3(2.0f, 3.0f, 4.0f));
        nodes[0].transformRevision = 2;
        if (subsystem->scene().sync(
                makeSourceView(primitives, nodes, materials, 2, 1, 1)) !=
            render::GPUSceneSyncResult::Updated) {
            return RHITestResult::fail("GPUScene incremental test did not update the CPU instance");
        }
        frameResult = submitFrame(2, 2, [&]() {
            const render::GPUSceneGlobalBufferViews& views = subsystem->globalBufferViews();
            if (!views.validFor(subsystem->drawSet().generation, subsystem->drawSet().revision) ||
                views.geometries.buffer != firstGeometry ||
                views.materials.buffer != firstMaterial ||
                views.instances.buffer != firstInstance ||
                views.drawKeys.buffer != firstDrawKeys) {
                return RHITestResult::fail("GPUScene incremental sync recreated a global device buffer");
            }
            if (!bindings.validFor(views)) {
                return RHITestResult::fail(
                    "GPUScene invalidated generation-scoped bindings after an in-place instance update");
            }
            if (subsystem->gpuUploadStats().fullUploadCount != 1 ||
                subsystem->gpuUploadStats().instanceUploadCount != 1) {
                return RHITestResult::fail("GPUScene instance-only upload statistics are incorrect");
            }
            return RHITestResult::pass();
        });
        if (!frameResult.passed) {
            return frameResult;
        }

        if (subsystem->scene().sync(
                makeSourceView(primitives, nodes, materials, 2, 1, 1)) !=
            render::GPUSceneSyncResult::HistoryUpdated) {
            return RHITestResult::fail("GPUScene incremental test did not advance transform history");
        }
        frameResult = submitFrame(3, 0, [&]() {
            const render::GPUSceneGlobalBufferViews& views = subsystem->globalBufferViews();
            if (views.instances.buffer != firstInstance ||
                subsystem->gpuUploadStats().instanceUploadCount != 2) {
                return RHITestResult::fail("GPUScene history-only upload did not reuse the instance buffer");
            }
            if (!bindings.validFor(views)) {
                return RHITestResult::fail(
                    "GPUScene invalidated generation-scoped bindings after a history-only update");
            }
            return RHITestResult::pass();
        });
        if (!frameResult.passed) {
            return frameResult;
        }

        materials[0].alphaMode = "MASK";
        result = subsystem->scene().rebuild(
            makeSourceView(primitives, nodes, materials, 2, 1, 2),
            log);
        if (!result || subsystem->drawSet().generation == firstGeneration) {
            return RHITestResult::fail("GPUScene full rebuild did not advance generation");
        }
        frameResult = submitFrame(4, 1, [&]() {
            const render::GPUSceneGlobalBufferViews& views = subsystem->globalBufferViews();
            if (!views.validFor(subsystem->drawSet().generation, subsystem->drawSet().revision) ||
                views.geometries.buffer == firstGeometry ||
                views.materials.buffer == firstMaterial ||
                views.instances.buffer == firstInstance ||
                views.drawKeys.buffer == firstDrawKeys ||
                bindings.validFor(views)) {
                return RHITestResult::fail("GPUScene full rebuild did not replace resources and stale bindings");
            }
            if (subsystem->gpuUploadStats().fullUploadCount != 2) {
                return RHITestResult::fail("GPUScene rebuild upload statistics are incorrect");
            }
            subsystem->releaseBindings(bindings);
            log.clear();
            if (!subsystem->createBindings(log).transform([&](auto value) { bindings = std::move(value); }) ||
                !bindings.validFor(views)) {
                return RHITestResult::fail("GPUScene rebuild binding creation failed: " + log);
            }
            return RHITestResult::pass();
        });
        if (!frameResult.passed) {
            return frameResult;
        }

        subsystem->releaseBindings(bindings);
        host.shutdown();
        result = device->waitIdle();
        return result
            ? RHITestResult::pass()
            : RHITestResult::fail(std::string("GPUScene device waitIdle returned ") + toString(result));
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneGPUResourcesTest);

class GPUSceneViewGPUResourcesTest final : public RHITest {
public:
    GPUSceneViewGPUResourcesTest()
    {
        type = RHITestType::Command;
        name = "gpu_scene_view_gpu_resources";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic GPUScene View GPU Resources Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            return render::hasError(result, render::Error::Unsupported)
                ? RHITestResult::skip(std::string("createDevice returned ") + toString(result))
                : RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        render::Queue* queue = device->getQueue(render::QueueType::Graphics);
        if (queue == nullptr) {
            return RHITestResult::skip(
                "GPUScene View resource test requires a graphics queue");
        }

        std::string log;
        render::RenderSubsystemHost host;
        if (!render::registerBuiltInRenderSubsystems(host, log)) {
            return RHITestResult::fail(
                "GPUScene View resource registration failed: " + log);
        }
        result = host.initialize(*device, 3, log);
        if (!result || !host.activate(render::GPUSceneSubsystem::kSubsystemId, log)) {
            return RHITestResult::fail(
                "GPUScene View resource subsystem activation failed: " + log);
        }
        auto* subsystem = host.get<render::GPUSceneSubsystem>();
        if (subsystem == nullptr) {
            return RHITestResult::fail(
                "GPUScene View resource subsystem lookup failed");
        }
        result = host.beginFrame(0, 0, nullptr, log);
        if (!result) {
            return RHITestResult::fail(
                "GPUScene View resource warm-up beginFrame failed: " + log);
        }
        host.endFrame();

        std::vector<scene::RenderPrimitive> primitives{makeTrianglePrimitive()};
        std::vector<scene::RenderMaterial> materials(1);
        std::vector<scene::RenderNode> nodes(1);
        nodes[0].object = static_cast<scene::SceneEntity>(1);
        nodes[0].nodeIndex = 0;
        nodes[0].renderPrimitiveIndex = 0;
        nodes[0].materialIndex = 0;
        nodes[0].transformRevision = 1;
        result = subsystem->scene().rebuild(
            makeSourceView(primitives, nodes, materials, 1, 1, 1),
            log);
        if (!result) {
            return RHITestResult::fail(
                "GPUScene View resource DrawSet rebuild failed: " + log);
        }

        const render::GPUSceneViewDesc viewDesc{
            .frameSlotCount = 3,
            .instanceCapacity = 8,
            .visibleMeshletCapacity = {11, 13, 17, 19},
            .hzbWidth = 8,
            .hzbHeight = 4,
            .hzbMipCount = 4,
            .hzbElementCount = 43,
        };
        render::GPUSceneViewId firstView;
        render::GPUSceneViewId secondView;
        result = subsystem->createView(viewDesc, log).transform([&](auto value) { firstView = std::move(value); });
        if (result) {
            result = subsystem->createView(viewDesc, log).transform([&](auto value) { secondView = std::move(value); });
        }
        if (!result || !firstView || !secondView) {
            return RHITestResult::fail(
                "GPUScene failed to allocate two GPU-backed Views: " + log);
        }

        std::array<render::GPUSceneViewGPUResourcesView, 3> firstSlots;
        for (uint32_t frameSlot = 0; frameSlot < firstSlots.size(); ++frameSlot) {
            if (!subsystem->viewGpuResources(
                    firstView,
                    frameSlot,
                    firstSlots[frameSlot])) {
                return RHITestResult::fail(
                    "GPUScene did not expose all three View frame-slot bundles");
            }
        }
        render::GPUSceneViewGPUResourcesView secondSlot;
        if (!subsystem->viewGpuResources(secondView, 0, secondSlot)) {
            return RHITestResult::fail(
                "GPUScene did not expose the second View GPU bundle");
        }
        constexpr std::array<uint32_t, 4> kExpectedOffsets{0, 11, 24, 41};
        for (uint32_t frameSlot = 0; frameSlot < firstSlots.size(); ++frameSlot) {
            const render::GPUSceneViewGPUResourcesView& slot = firstSlots[frameSlot];
            if (slot.instanceVisibilityStates.buffer == nullptr ||
                !slot.instanceVisibilityStates.resource.valid() ||
                slot.instanceVisibilityStates.size != 8u * sizeof(uint32_t) ||
                slot.visibleInstanceIds.buffer == nullptr ||
                slot.visibleInstanceIds.size != 8u * sizeof(uint32_t) ||
                slot.visibleInstanceCounter.buffer == nullptr ||
                slot.visibleInstanceCounter.size != sizeof(uint32_t) ||
                slot.hzbHistory[0].buffer != firstSlots[0].hzbHistory[0].buffer ||
                slot.hzbHistory[1].buffer != firstSlots[0].hzbHistory[1].buffer ||
                slot.hzbHistory[0].size != 43u * sizeof(float)) {
                return RHITestResult::fail(
                    "GPUScene View resource sizes or per-View HZB sharing are incorrect");
            }
            for (uint32_t phaseIndex = 0;
                 phaseIndex < render::kGPUSceneCullPhaseCount;
                 ++phaseIndex) {
                const render::GPUSceneCullPhaseGPUView& phase =
                    slot.phases[phaseIndex];
                if (phase.visibleMeshletIds.buffer == nullptr ||
                    phase.visibleMeshletIds.size != 60u * sizeof(uint32_t)) {
                    return RHITestResult::fail(
                        "GPUScene visible-meshlet worklist size is incorrect");
                }
                for (uint32_t bucketIndex = 0;
                     bucketIndex < render::kGPUSceneRasterDrawBucketCount;
                     ++bucketIndex) {
                    const render::GPUSceneBucketGPUView& bucket =
                        phase.buckets[bucketIndex];
                    if (bucket.visibleMeshletOffset != kExpectedOffsets[bucketIndex] ||
                        bucket.visibleMeshletCapacity !=
                            viewDesc.visibleMeshletCapacity[bucketIndex] ||
                        bucket.indirectArguments.offset != bucketIndex * 16u ||
                        bucket.indirectArguments.size != 12u ||
                        bucket.overflow.offset != bucketIndex * 16u + 12u ||
                        bucket.overflow.size != 4u ||
                        bucket.indirectArguments.buffer != bucket.overflow.buffer ||
                        !render::hasFlag(
                            bucket.indirectArguments.buffer->desc().usage,
                            render::BufferUsageBits::Indirect)) {
                        return RHITestResult::fail(
                            "GPUScene bucket worklist or 16-byte indirect layout is incorrect");
                    }
                }
            }
        }
        for (uint32_t lhs = 0; lhs < firstSlots.size(); ++lhs) {
            for (uint32_t rhs = lhs + 1; rhs < firstSlots.size(); ++rhs) {
                if (firstSlots[lhs].instanceVisibilityStates.buffer !=
                        firstSlots[rhs].instanceVisibilityStates.buffer ||
                    firstSlots[lhs].visibleInstanceIds.buffer !=
                        firstSlots[rhs].visibleInstanceIds.buffer ||
                    firstSlots[lhs].visibleInstanceCounter.buffer !=
                        firstSlots[rhs].visibleInstanceCounter.buffer ||
                    firstSlots[lhs].phases[0].visibleMeshletIds.buffer !=
                        firstSlots[rhs].phases[0].visibleMeshletIds.buffer ||
                    firstSlots[lhs].phases[1].buckets[0].indirectArguments.buffer !=
                        firstSlots[rhs].phases[1].buckets[0].indirectArguments.buffer) {
                    return RHITestResult::fail(
                        "GPUScene frame-slot Device resources did not share a single per-View backing");
                }
            }
        }
        if (firstSlots[0].instanceVisibilityStates.buffer ==
                secondSlot.instanceVisibilityStates.buffer ||
            firstSlots[0].hzbHistory[0].buffer == secondSlot.hzbHistory[0].buffer ||
            firstSlots[0].allocationId == secondSlot.allocationId) {
            return RHITestResult::fail(
                "GPUScene resources alias between two independent Views");
        }

        const render::GPUSceneViewPrepareInfo prepareInfo{
            .width = viewDesc.hzbWidth,
            .height = viewDesc.hzbHeight,
        };
        for (uint32_t frameSlot = 0; frameSlot < firstSlots.size(); ++frameSlot) {
            if (!subsystem->prepareView(firstView, frameSlot, prepareInfo)) {
                return RHITestResult::fail(
                    "GPUScene failed to prepare a GPU-backed View frame slot");
            }
        }

        std::unique_ptr<render::CommandPool> commandPool;
        result = device->createCommandPool(*queue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
        if (!result || commandPool == nullptr) {
            return RHITestResult::fail(
                "GPUScene View resource command-pool creation failed");
        }
        result = host.beginFrame(1, 0, nullptr, log);
        if (!result) {
            return RHITestResult::fail(
                "GPUScene View resource beginFrame failed: " + log);
        }
        std::unique_ptr<render::CommandBuffer> commandBuffer;
        result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { commandBuffer = std::move(rhiValue); });
        if (!result || commandBuffer == nullptr || !commandBuffer->begin()) {
            host.endFrame();
            return RHITestResult::fail(
                "GPUScene View resource command-buffer begin failed");
        }

        for (uint32_t frameSlot = 0; frameSlot < firstSlots.size(); ++frameSlot) {
            log.clear();
            result = subsystem->recordInitialize(
                *commandBuffer,
                firstView,
                frameSlot,
                log);
            if (!result) {
                host.endFrame();
                return RHITestResult::fail(
                    "GPUScene View resource initialization failed: " + log);
            }
            // The second call must be a state-tracked no-op, not another
            // Undefined transition.
            result = subsystem->recordInitialize(
                *commandBuffer,
                firstView,
                frameSlot,
                log);
            render::GPUSceneViewGPUResourcesView initialized;
            if (!result || !subsystem->viewGpuResources(
                    firstView,
                    frameSlot,
                    initialized) ||
                !initialized.frameSlotInitialized ||
                !initialized.hzbInitialized) {
                host.endFrame();
                return RHITestResult::fail(
                    "GPUScene did not track initialized slot/HZB resources");
            }
            result = subsystem->publishViewGpuResources(
                firstView,
                frameSlot,
                frameSlot & 1u,
                log);
            const render::GPUSceneVisibleDrawSet* visible =
                subsystem->visibleDrawSet(firstView, frameSlot);
            if (!result || visible == nullptr ||
                !visible->gpu.validFor(
                    subsystem->drawSet().generation,
                    subsystem->drawSet().revision) ||
                visible->gpu.visibleInstanceIds.buffer !=
                    initialized.visibleInstanceIds.buffer ||
                visible->gpu.visibleInstanceCounter.buffer !=
                    initialized.visibleInstanceCounter.buffer ||
                visible->gpu.hzb.writeIndex != (frameSlot & 1u)) {
                host.endFrame();
                return RHITestResult::fail(
                    "GPUScene failed to publish its owned View GPU resources: " + log);
            }
        }

        render::Buffer* retiredInstance =
            firstSlots[0].instanceVisibilityStates.buffer;
        render::Buffer* retiredHzb = firstSlots[0].hzbHistory[0].buffer;
        const uint64_t retiredAllocationId = firstSlots[0].allocationId;
        render::GPUSceneViewDesc grownDesc = viewDesc;
        grownDesc.instanceCapacity = 16;
        grownDesc.visibleMeshletCapacity[2] = 25;
        grownDesc.hzbWidth = 16;
        grownDesc.hzbHeight = 8;
        grownDesc.hzbMipCount = 5;
        grownDesc.hzbElementCount = 171;
        result = subsystem->ensureViewGpuResources(firstView, grownDesc, log);
        render::GPUSceneViewGPUResourcesView grown;
        const render::GPUSceneVisibleDrawSet* invalidatedVisible =
            subsystem->visibleDrawSet(firstView, 0);
        if (!result || !subsystem->viewGpuResources(firstView, 0, grown) ||
            grown.allocationId == retiredAllocationId ||
            grown.instanceVisibilityStates.buffer == retiredInstance ||
            grown.hzbHistory[0].buffer == retiredHzb ||
            grown.instanceVisibilityStates.size != 16u * sizeof(uint32_t) ||
            grown.phases[0].buckets[2].visibleMeshletCapacity != 25 ||
            grown.hzbHistory[0].size != 171u * sizeof(float) ||
            invalidatedVisible == nullptr || invalidatedVisible->gpu.sourceView.valid() ||
            invalidatedVisible->stats.hzbValid) {
            host.endFrame();
            return RHITestResult::fail(
                "GPUScene View resize/growth did not replace and invalidate the stale bundle: " +
                log);
        }
        // These non-owning pointers remain live because ensure retired the old
        // shared allocation into the active host frame slot.
        if (retiredInstance->desc().size != 8u * sizeof(uint32_t) ||
            retiredHzb->desc().size != 43u * sizeof(float)) {
            host.endFrame();
            return RHITestResult::fail(
                "GPUScene destroyed a resized View bundle before deferred retirement");
        }

        result = subsystem->recordInitialize(*commandBuffer, firstView, 0, log);
        if (!result || !subsystem->prepareView(
                firstView,
                0,
                render::GPUSceneViewPrepareInfo{
                    .width = grownDesc.hzbWidth,
                    .height = grownDesc.hzbHeight,
                }) ||
            !subsystem->publishViewGpuResources(firstView, 0, 1, log)) {
            host.endFrame();
            return RHITestResult::fail(
                "GPUScene failed to initialize/publish resized View resources: " + log);
        }

        render::Buffer* destroyedInstance = grown.instanceVisibilityStates.buffer;
        const uint64_t destroyedInstanceSize = destroyedInstance->desc().size;
        if (!subsystem->destroyView(firstView) ||
            !subsystem->destroyView(secondView) ||
            subsystem->viewGpuResources(firstView, 0, grown) ||
            subsystem->visibleDrawSet(firstView, 0) != nullptr ||
            destroyedInstance->desc().size != destroyedInstanceSize) {
            host.endFrame();
            return RHITestResult::fail(
                "GPUScene destroyView did not invalidate and defer-retire its GPU bundle");
        }

        if (!commandBuffer->end()) {
            host.endFrame();
            return RHITestResult::fail(
                "GPUScene View resource command-buffer end failed");
        }
        std::unique_ptr<render::Fence> fence;
        result = device->createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
        if (!result || fence == nullptr) {
            host.endFrame();
            return RHITestResult::fail(
                "GPUScene View resource fence creation failed");
        }
        render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
        result = queue->submit(render::QueueSubmitDesc{
            .commandBuffers = {commandBuffers, 1},
            .signalFence = fence.get(),
        });
        if (result) {
            result = fence->wait(5'000'000'000ull);
        }
        host.endFrame();
        if (!result) {
            return RHITestResult::fail(
                std::string("GPUScene View resource submit/wait returned ") +
                toString(result));
        }

        host.shutdown();
        result = device->waitIdle();
        return result
            ? RHITestResult::pass()
            : RHITestResult::fail(
                std::string("GPUScene View resource waitIdle returned ") +
                toString(result));
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneViewGPUResourcesTest);

#define SUBMISSION_CHECK(expression) do { \
    if (!(expression)) { return RHITestResult::fail(#expression); } \
} while (false)

class GPUSceneSubmissionRecoveryTest final : public RHITest {
public:
    GPUSceneSubmissionRecoveryTest()
    {
        type = RHITestType::Command;
        name = "gpu_scene_submission_recovery";
    }
    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        const auto result = bench::createTestDevice(context, {.applicationName = "GPUScene submission recovery",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (render::hasError(result, render::Error::Unsupported)) { return RHITestResult::skip("requires bindless buffers"); }
        SUBMISSION_CHECK(result);
        auto* queue = device->getQueue(render::QueueType::Graphics);
        if (queue == nullptr) { return RHITestResult::skip("requires a graphics queue"); }
        std::string log;
        render::RenderSubsystemHost host;
        SUBMISSION_CHECK(host.registerSubsystem<render::GPUSceneSubsystem>(log));
        SUBMISSION_CHECK(host.initialize(*device, 2, log));
        SUBMISSION_CHECK(host.activate(render::GPUSceneSubsystem::kSubsystemId, log));
        SUBMISSION_CHECK(host.beginFrame(0, 0, nullptr, log));
        host.endFrame();
        auto* subsystem = host.get<render::GPUSceneSubsystem>();
        std::vector<scene::RenderPrimitive> primitives{makeTrianglePrimitive()};
        std::vector<scene::RenderMaterial> materials(1);
        std::vector<scene::RenderNode> nodes(1);
        nodes[0].object = static_cast<scene::SceneEntity>(1);
        nodes[0].nodeIndex = 0;
        nodes[0].renderPrimitiveIndex = 0;
        nodes[0].materialIndex = 0;
        nodes[0].transformRevision = 1;
        SUBMISSION_CHECK(subsystem->scene().rebuild(makeSourceView(primitives, nodes, materials, 1, 1, 1), log));
        render::GPUSceneViewId view;
        const render::GPUSceneViewDesc viewDesc{
            .frameSlotCount = 2, .instanceCapacity = 1, .visibleMeshletCapacity = {1, 1, 1, 1},
            .hzbWidth = 1, .hzbHeight = 1, .hzbMipCount = 1, .hzbElementCount = 1};
        SUBMISSION_CHECK(subsystem->createView(viewDesc, log).transform([&](auto value) { view = std::move(value); }));
        render::RenderFrameContext frame;
        render::QueueSubmissionTracker tracker;
        SUBMISSION_CHECK(tracker.initialize(*device, *queue));
        std::unique_ptr<render::CommandPool> pool;
        std::unique_ptr<render::CommandBuffer> commands;
        std::unique_ptr<render::Buffer> readback;
        SUBMISSION_CHECK(device->createCommandPool(*queue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }));
        SUBMISSION_CHECK(pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }));
        constexpr uint64_t instanceBytes = sizeof(render::GPUSceneGPUInstanceRecord);
        constexpr uint64_t materialBytes = sizeof(render::GPUSceneGPUMaterialRecord);
        SUBMISSION_CHECK(device->createBuffer({.size = instanceBytes + materialBytes,
            .usage = render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { readback = std::move(rhiValue); }));
        struct Drain {
            render::Queue& queue;
            ~Drain() { (void)queue.waitIdle(); }
        } drain{*queue};
        constexpr std::array required{render::GPUSceneSubsystem::kSubsystemId};
        render::Buffer* committedInstances = nullptr;
        render::Buffer* committedMaterials = nullptr;
        for (uint64_t index = 0; index < 4; ++index) {
            if (index == 2) {
                // A second sync before submission must not hide the pending color upload.
                materials[0].baseColorFactor = float4(.25f, .25f, .25f, 1.f);
                SUBMISSION_CHECK(subsystem->scene().sync(makeSourceView(primitives, nodes, materials, 1, 1, 2)) ==
                    render::GPUSceneSyncResult::Updated);
                nodes[0].worldMatrix = translationMatrix(float3(2.0f, 3.0f, 4.0f));
                nodes[0].transformRevision = 2;
                SUBMISSION_CHECK(subsystem->scene().sync(makeSourceView(primitives, nodes, materials, 2, 1, 2)) ==
                    render::GPUSceneSyncResult::Updated);
            }
            SUBMISSION_CHECK(frame.begin(index + 1));
            SUBMISSION_CHECK(pool->reset());
            SUBMISSION_CHECK(commands->begin(frame.submissionContext()));
            SUBMISSION_CHECK(host.beginFrame(index + 1, 0, nullptr, log, &frame));
            const auto previousStats = subsystem->gpuUploadStats();
            SUBMISSION_CHECK(host.recordPreGraph(*commands, nullptr, required, log));
            SUBMISSION_CHECK(subsystem->prepareView(view, 0, {.width = 1, .height = 1}));
            SUBMISSION_CHECK(subsystem->recordInitialize(*commands, view, 0, log));
            SUBMISSION_CHECK(subsystem->markViewHzbValid(view, 0, true));
            auto* instances = subsystem->globalBufferViews().instances.buffer;
            auto* materialTable = subsystem->globalBufferViews().materials.buffer;
            SUBMISSION_CHECK(instances && materialTable);
            if (index >= 2) {
                SUBMISSION_CHECK(instances == committedInstances && materialTable == committedMaterials);
            }
            const auto toTransfer = [](render::Buffer* table) {
                return render::BufferBarrierDesc{
                    .buffer = table,
                    .before = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead},
                    .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead}};
            };
            std::array barriers{
                toTransfer(instances), toTransfer(materialTable),
                render::BufferBarrierDesc{
                    .buffer = readback.get(),
                    .before = {},
                    .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
                }};
            SUBMISSION_CHECK(commands->synchronize({.buffers = {barriers.data(), 3}}));
            const auto copy = [&](render::Buffer* table, uint64_t offset, uint64_t bytes) -> render::Result<> {
                auto src = table->slice({0, bytes});
                if (!src) { return std::unexpected(src.error()); }
                auto dst = readback->slice({offset, bytes});
                if (!dst) { return std::unexpected(dst.error()); }
                return commands->copyBuffer(*src, *dst);
            };
            SUBMISSION_CHECK(copy(instances, 0, instanceBytes));
            SUBMISSION_CHECK(copy(materialTable, instanceBytes, materialBytes));
            for (size_t i = 0; i < 2; ++i) { std::swap(barriers[i].before, barriers[i].after); }
            SUBMISSION_CHECK(commands->synchronize({.buffers = {barriers.data(), 2}}));
            SUBMISSION_CHECK(host.recordPostGraph(*commands, nullptr, required, log));
            SUBMISSION_CHECK(commands->end());
            host.endFrame();
            render::CommandBuffer* buffers[] = {commands.get()};
            if (index % 2 == 0) {
                // Exercise both explicit frame cancellation and external pool reset.
                if (index == 0) { frame.cancel(); }
                else { SUBMISSION_CHECK(pool->reset()); frame.cancel(); }
                SUBMISSION_CHECK(subsystem->gpuUploadStats().fullUploadCount == previousStats.fullUploadCount);
                SUBMISSION_CHECK(subsystem->gpuUploadStats().instanceUploadCount == previousStats.instanceUploadCount);
                SUBMISSION_CHECK(subsystem->gpuUploadStats().materialUploadCount == previousStats.materialUploadCount);
                SUBMISSION_CHECK(subsystem->gpuUploadStats().uploadedByteCount == previousStats.uploadedByteCount);
                SUBMISSION_CHECK(!subsystem->globalBufferViews().validFor(
                    subsystem->drawSet().generation, subsystem->drawSet().revision));
                render::GPUSceneViewGPUResourcesView resources;
                SUBMISSION_CHECK(subsystem->viewGpuResources(view, 0, resources));
                SUBMISSION_CHECK(resources.frameSlotInitialized == (index != 0));
                SUBMISSION_CHECK(resources.hzbInitialized == (index != 0));
                SUBMISSION_CHECK(subsystem->prepareView(view, 0, {.width = 1, .height = 1}));
                SUBMISSION_CHECK(!subsystem->visibleDrawSet(view, 0)->stats.hzbValid);
                SUBMISSION_CHECK(!queue->submit({.commandBuffers = {buffers, 1}}));
                continue;
            }
            SUBMISSION_CHECK(tracker.submit({.commandBuffers = {buffers, 1}}, frame));
            SUBMISSION_CHECK(frame.wait(5'000'000'000ull));
            committedInstances = instances;
            committedMaterials = materialTable;
            SUBMISSION_CHECK(subsystem->gpuUploadStats().fullUploadCount == 1);
            SUBMISSION_CHECK(subsystem->gpuUploadStats().instanceUploadCount == (index == 3 ? 1u : 0u));
            SUBMISSION_CHECK(subsystem->gpuUploadStats().materialUploadCount == (index == 3 ? 1u : 0u));
            readback->invalidate();
            const void* mapped = readback->map();
            SUBMISSION_CHECK(mapped != nullptr);
            render::GPUSceneGPUInstanceRecord instance;
            std::memcpy(&instance, mapped, sizeof(instance));
            render::GPUSceneGPUMaterialRecord material;
            std::memcpy(&material, static_cast<const std::byte*>(mapped) + instanceBytes, sizeof(material));
            readback->unmap();
            const auto expected = render::resolveWorkingMaterial(materials[0]).baseColorFactor;
            SUBMISSION_CHECK(material.baseColor[0] == expected.x && material.baseColor[1] == expected.y &&
                material.baseColor[2] == expected.z && material.baseColor[3] == expected.w);
            SUBMISSION_CHECK(std::memcmp(instance.worldMatrix.data(), nodes[0].worldMatrix.a, sizeof(float) * 16) == 0);
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneSubmissionRecoveryTest);
#undef SUBMISSION_CHECK

scene::PunctualLight makeCullingTestLight(
    std::string type,
    const float3& position,
    double range)
{
    scene::PunctualLight light;
    light.properties.type = std::move(type);
    light.properties.intensity = 100.0;
    light.properties.range = range;
    light.position = position;
    light.direction = float3(0.0f, 0.0f, -1.0f);
    return light;
}

bool containsLight(
    const std::vector<render::GPUSceneLightId>& lights,
    render::GPUSceneLightId id)
{
    return std::find(lights.begin(), lights.end(), id) != lights.end();
}

class GPUSceneLightCollectionTest final : public RHITest {
public:
    GPUSceneLightCollectionTest()
    {
        type = RHITestType::Validation;
        name = "gpu_scene_light_collection";
    }

    RHITestResult run(RHITestContext&) override
    {
        std::vector<scene::RenderPrimitive> primitives{makeTrianglePrimitive()};
        std::vector<scene::RenderNode> nodes(1);
        nodes[0].renderPrimitiveIndex = 0;
        nodes[0].materialIndex = 0;
        std::vector<scene::RenderMaterial> materials(1);
        std::vector<scene::RenderLight> imported(2);
        imported[0].type = "point";
        imported[0].intensity = 4.0;
        imported[0].sourceRadius = 0.125;
        imported[0].intensityUnit = scene::LightUnit::Candela;
        imported[0].object = static_cast<scene::SceneEntity>(42);
        imported[1].type = "point";
        imported[1].range = 2.0;
        imported[1].visible = false;
        std::vector<scene::PunctualLight> virtualLights{
            makeCullingTestLight("point", float3(0.0f, 0.0f, 0.0f), 2.0),
            makeCullingTestLight("spot", float3(0.0f, 0.0f, 0.0f), 0.0),
            makeCullingTestLight("point", float3(0.0f, 0.0f, 0.0f), 2.0),
        };
        virtualLights[0].properties.intensity = 25.0;
        virtualLights[0].properties.sourceRadius = 0.25;
        virtualLights[0].properties.volumetricScatteringIntensity = 0.75;
        virtualLights[0].properties.intensityUnit = scene::LightUnit::Candela;
        virtualLights[1].properties.intensity = 0.0;
        virtualLights[2].enabled = false;
        auto source = makeSourceView(primitives, nodes, materials, 1, 1, 1);
        source.renderLights = imported;
        source.virtualLights = virtualLights;

        render::GPUScene gpuScene;
        gpuScene.setDefaultFrameSlotCount(2);
        std::string log;
        if (!gpuScene.rebuild(source, log)) {
            return RHITestResult::fail("light collection rebuild failed: " + log);
        }
        const auto records = gpuScene.lights();
        if (records.size() != 5 || gpuScene.drawSet().lights.size() != 2 ||
            records[0].source.sourceRenderLightIndex != 0 ||
            records[0].source.sourceVirtualLightIndex != scene::kInvalidSceneIndex ||
            records[0].source.sourceObject != imported[0].object ||
            records[2].source.sourceRenderLightIndex != scene::kInvalidSceneIndex ||
            records[2].source.sourceVirtualLightIndex != 0 ||
            records[0].source.gpu.colorIntensity[3] != 4.0f ||
            records[0].source.gpu.spot[2] != 0.125f || records[2].source.gpu.spot[2] != 0.25f ||
            records[0].source.gpu.spot[3] != 1.0f || records[2].source.gpu.spot[3] != 0.75f ||
            records[2].source.gpu.colorIntensity[3] != 25.0f ||
            records[1].source.enabled || records[3].source.enabled ||
            records[4].source.enabled) {
            return RHITestResult::fail("light source provenance, SI intensity or inactive slots are incorrect");
        }
        const auto unboundedId = records[0].id;
        const auto pointId = records[2].id;
        const uint32_t lightGeneration = gpuScene.drawSet().lightGeneration;
        const uint64_t lightRevision = gpuScene.drawSet().lightRevision;
        const uint32_t geometryGeneration = gpuScene.drawSet().generation;
        const uint64_t geometryRevision = gpuScene.drawSet().revision;
        if (lightGeneration == 0 || lightRevision == 0 ||
            gpuScene.light(unboundedId) == nullptr || gpuScene.light(pointId) == nullptr) {
            return RHITestResult::fail("light collection did not establish generational source IDs");
        }
        const auto firstView = gpuScene.createView();
        const auto secondView = gpuScene.createView();
        const render::GPUSceneViewPrepareInfo info{.width = 64, .height = 64};
        if (!gpuScene.prepareView(firstView, 0, info,
                [](const render::GPUSceneInstanceRecord&) { return false; }) ||
            !gpuScene.prepareView(firstView, 1, info) ||
            !gpuScene.prepareView(secondView, 0, info) ||
            !gpuScene.markViewHzbValid(firstView, 0)) {
            return RHITestResult::fail("light collection could not prepare isolated views and frame slots");
        }
        const auto* visible = gpuScene.visibleLights(firstView, 0);
        const auto* drawSet = gpuScene.visibleDrawSet(firstView, 0);
        if (visible == nullptr || drawSet == nullptr || !drawSet->instances.empty() ||
            !visible->validFor(lightGeneration, lightRevision) ||
            visible->sourceLightCount != 2 ||
            visible->unboundedLocalLights != std::vector{unboundedId} ||
            visible->localLights != std::vector{pointId}) {
            return RHITestResult::fail("mesh predicate incorrectly affected independent light collection");
        }
        const uint64_t hzbEpoch = drawSet->stats.hzbHistoryEpoch;
        virtualLights[0].properties.intensity = 50.0;
        virtualLights[0].position = float3(3.0f, 0.0f, 0.0f);
        imported[1].visible = true;
        if (gpuScene.sync(source) != render::GPUSceneSyncResult::LightingUpdated ||
            gpuScene.drawSet().generation != geometryGeneration ||
            gpuScene.drawSet().revision != geometryRevision ||
            gpuScene.drawSet().lightGeneration != lightGeneration ||
            gpuScene.drawSet().lightRevision == lightRevision ||
            gpuScene.light(pointId) == nullptr ||
            gpuScene.light(pointId)->source.gpu.colorIntensity[3] != 50.0f ||
            gpuScene.light(pointId)->source.gpu.positionRange[0] != 3.0f ||
            gpuScene.visibleLights(firstView, 0) != nullptr ||
            gpuScene.visibleLights(firstView, 1) != nullptr ||
            gpuScene.visibleLights(secondView, 0) != nullptr) {
            return RHITestResult::fail("light-only sync lost stable IDs or failed to invalidate light snapshots");
        }
        drawSet = gpuScene.visibleDrawSet(firstView, 0);
        if (drawSet == nullptr || !drawSet->stats.hzbValid ||
            drawSet->stats.hzbHistoryEpoch != hzbEpoch) {
            return RHITestResult::fail("light-only sync invalidated geometry visibility or HZB history");
        }
        const uint64_t updatedLightRevision = gpuScene.drawSet().lightRevision;
        if (gpuScene.sync(source) != render::GPUSceneSyncResult::Unchanged ||
            gpuScene.syncLights(imported, virtualLights) ||
            gpuScene.drawSet().lightRevision != updatedLightRevision ||
            !gpuScene.prepareView(firstView, 0, info)) {
            return RHITestResult::fail("unchanged light sources advanced revisions or could not be recollected");
        }
        visible = gpuScene.visibleLights(firstView, 0);
        if (visible == nullptr || visible->localLights.size() != 2 ||
            visible->sourceLightCount != 3 ||
            gpuScene.visibleLights(firstView, 1) != nullptr ||
            gpuScene.visibleLights(secondView, 0) != nullptr ||
            !gpuScene.visibleDrawSet(firstView, 0)->stats.hzbValid) {
            return RHITestResult::fail("light collection refresh leaked across frame slots or views");
        }
        auto legacyDirectional = makeCullingTestLight("point", float3(0.0f), 0.0);
        legacyDirectional.properties.type = "directional";
        virtualLights.push_back(legacyDirectional);
        if (gpuScene.syncLights(imported, virtualLights) ||
            gpuScene.drawSet().lightRevision != updatedLightRevision ||
            gpuScene.light(pointId) == nullptr) {
            return RHITestResult::fail("legacy distant sources entered the local GPUScene collection");
        }
        virtualLights.back().enabled = false;
        if (gpuScene.syncLights(imported, virtualLights)) {
            return RHITestResult::fail("inactive legacy distant sources retained local slots");
        }
        virtualLights.push_back(makeCullingTestLight(
            "point", float3(0.0f, 0.0f, 0.0f), 0.0));
        if (!gpuScene.syncLights(imported, virtualLights) ||
            gpuScene.drawSet().lightGeneration == lightGeneration ||
            gpuScene.light(pointId) != nullptr || gpuScene.light(unboundedId) != nullptr ||
            gpuScene.drawSet().generation != geometryGeneration ||
            gpuScene.drawSet().revision != geometryRevision ||
            !gpuScene.prepareView(firstView, 0, info)) {
            return RHITestResult::fail("light source topology did not invalidate only light IDs");
        }
        const auto lastId = gpuScene.lights().back().id;
        visible = gpuScene.visibleLights(firstView, 0);
        if (visible == nullptr || visible->unboundedLocalLights.size() != 2 ||
            visible->sourceLightCount != 4) {
            return RHITestResult::fail("added light was not included in the next view collection");
        }
        gpuScene.clearSource();
        if (!gpuScene.lights().empty() || !gpuScene.drawSet().lights.empty() ||
            gpuScene.light(lastId) != nullptr ||
            gpuScene.visibleLights(firstView, 0) != nullptr ||
            gpuScene.visibleLights(firstView, 1) != nullptr ||
            gpuScene.visibleLights(secondView, 0) != nullptr) {
            return RHITestResult::fail("clearSource retained stale light records or view collections");
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneLightCollectionTest);

class GPUSceneLightFrustumTest final : public RHITest {
public:
    GPUSceneLightFrustumTest()
    {
        type = RHITestType::Validation;
        name = "gpu_scene_light_frustum";
    }

    RHITestResult run(RHITestContext&) override
    {
        std::vector<scene::PunctualLight> lights{
            makeCullingTestLight("point", float3(1000.0f, 0.0f, 0.0f), 0.0),
            makeCullingTestLight("point", float3(1000.0f, 0.0f, 0.0f), 0.0),
            makeCullingTestLight("spot", float3(1000.0f, 0.0f, 0.0f), 0.0),
            makeCullingTestLight("point", float3(0.0f, 0.0f, 0.0f), 1.0),
            makeCullingTestLight("point", float3(3.0f, 0.0f, 0.0f), 1.0),
            makeCullingTestLight("point", float3(2.0f, 0.0f, 0.0f), 1.0),
            makeCullingTestLight("point", float3(1.5f, 0.0f, 0.0f), 1.0),
            makeCullingTestLight("point", float3(-5.0f, 0.0f, 0.0f), 1.0),
            makeCullingTestLight("spot", float3(5.0f, 0.0f, 0.0f), 2.0),
            makeCullingTestLight("spot", float3(1.5f, 0.0f, 0.0f), 2.0),
            makeCullingTestLight("spot", float3(0.0f, 0.0f, 0.0f), 2.0),
            makeCullingTestLight("point", float3(0.0f, 0.0f, 0.0f), 1.0),
            makeCullingTestLight("point", float3(0.0f, 0.0f, 0.0f), 1.0),
            makeCullingTestLight("point", float3(0.0f, 0.0f, 0.0f), 1.0),
        };
        const double pi = std::acos(-1.0);
        lights[8].direction = float3(1.0f, 0.0f, 0.0f);
        lights[8].properties.outerConeAngle = pi / 6.0;
        lights[9].direction = float3(-1.0f, 0.0f, 0.0f);
        lights[9].properties.outerConeAngle = pi / 6.0;
        lights[10].direction = float3(0.0f, 0.0f, 1.0f);
        lights[10].properties.outerConeAngle = pi / 3.0;
        lights[11].properties.intensity = 0.0;
        lights[12].properties.color = float3(0.0f, 0.0f, 0.0f);
        lights[13].enabled = false;
        lights.push_back(makeCullingTestLight("point", float3(
            std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f), 1.0));
        lights.push_back(makeCullingTestLight("point", float3(0.0f, 0.0f, 0.0f),
            std::numeric_limits<double>::max()));
        lights.push_back(makeCullingTestLight("point", float3(0.0f, 0.0f, 0.0f),
            std::numeric_limits<double>::min()));
        lights.push_back(makeCullingTestLight("spot", float3(0.0f, 0.0f, 0.0f), 1.0));
        lights.back().direction = float3(0.0f, std::numeric_limits<float>::infinity(), 0.0f);

        render::GPUScene gpuScene;
        gpuScene.setDefaultFrameSlotCount(2);
        if (!gpuScene.syncLights({}, lights) || gpuScene.lights().size() != lights.size() ||
            gpuScene.drawSet().lights.size() != 11) {
            return RHITestResult::fail("standalone light collection did not filter inactive sources");
        }
        const auto records = gpuScene.lights();
        const auto near = [](float actual, double expected) {
            return std::abs(actual - expected) < 0.00002;
        };
        if (!records[0].unbounded || !records[1].unbounded || !records[2].unbounded ||
            records[9].unbounded || records[10].unbounded ||
            !near(records[9].boundingSphere.x, 1.5 - 2.0 / std::sqrt(3.0)) ||
            !near(records[9].boundingSphere.y, 0.0) ||
            !near(records[9].boundingSphere.z, 0.0) ||
            !near(records[9].boundingSphere.w, 2.0 / std::sqrt(3.0)) ||
            !near(records[10].boundingSphere.z, 1.0) ||
            !near(records[10].boundingSphere.w, std::sqrt(3.0))) {
            return RHITestResult::fail("finite spot light spherical-sector bounds are incorrect");
        }
        render::GPUSceneViewPrepareInfo firstInfo;
        // A box [-1,1]^3; intentionally non-unit normals test plane scaling.
        firstInfo.lightFrustumPlanes = {
            float4(2.0f, 0.0f, 0.0f, 2.0f),
            float4(-3.0f, 0.0f, 0.0f, 3.0f),
            float4(0.0f, 1.0f, 0.0f, 1.0f),
            float4(0.0f, -1.0f, 0.0f, 1.0f),
            float4(0.0f, 0.0f, 1.0f, 1.0f),
            float4(0.0f, 0.0f, -1.0f, 1.0f),
        };
        const auto firstView = gpuScene.createView();
        const auto secondView = gpuScene.createView();
        if (!gpuScene.prepareView(firstView, 0, firstInfo)) {
            return RHITestResult::fail("standalone light frustum view preparation failed");
        }
        const auto* visible = gpuScene.visibleLights(firstView, 0);
        if (visible == nullptr || visible->sourceLightCount != 11 ||
            visible->unboundedLocalLights != std::vector{records[0].id, records[1].id, records[2].id} ||
            visible->localLights != std::vector{
                records[3].id, records[5].id, records[6].id, records[9].id, records[10].id}) {
            return RHITestResult::fail("light frustum lost tangent/intersecting bounds or retained outside spheres");
        }
        const auto firstLocalIds = visible->localLights;
        auto secondInfo = firstInfo;
        secondInfo.lightFrustumPlanes[0] = float4(1.0f, 0.0f, 0.0f, -4.0f);
        secondInfo.lightFrustumPlanes[1] = float4(-1.0f, 0.0f, 0.0f, 6.0f);
        if (!gpuScene.prepareView(firstView, 1, secondInfo) ||
            !gpuScene.prepareView(secondView, 0, secondInfo)) {
            return RHITestResult::fail("alternate light frusta could not be prepared");
        }
        visible = gpuScene.visibleLights(firstView, 1);
        const auto* secondVisible = gpuScene.visibleLights(secondView, 0);
        if (visible == nullptr || secondVisible == nullptr ||
            !containsLight(visible->localLights, records[4].id) ||
            !containsLight(visible->localLights, records[8].id) ||
            containsLight(visible->localLights, records[3].id) ||
            visible->localLights != secondVisible->localLights ||
            gpuScene.visibleLights(firstView, 0)->localLights != firstLocalIds ||
            visible->unboundedLocalLights.size() != 3) {
            return RHITestResult::fail("light frustum collection leaked between cameras or frame slots");
        }
        if (!gpuScene.prepareView(secondView, 1) ||
            gpuScene.visibleLights(secondView, 1) == nullptr ||
            gpuScene.visibleLights(secondView, 1)->localLights.size() != 8) {
            return RHITestResult::fail("default zero planes should retain every bounded light");
        }
        render::GPUSceneViewPrepareInfo invalidPlanes;
        invalidPlanes.lightFrustumPlanes[0] = float4(
            std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, -1000.0f);
        invalidPlanes.lightFrustumPlanes[1] = float4(
            1.0f, 0.0f, 0.0f, -std::numeric_limits<float>::infinity());
        if (!gpuScene.prepareView(secondView, 1, invalidPlanes) ||
            gpuScene.visibleLights(secondView, 1) == nullptr ||
            gpuScene.visibleLights(secondView, 1)->localLights.size() != 8 ||
            gpuScene.visibleLights(firstView, 0)->localLights != firstLocalIds ||
            gpuScene.prepareView(firstView, 2) || gpuScene.visibleLights(firstView, 2) != nullptr) {
            return RHITestResult::fail("invalid frustum planes or invalid frame slots violated conservative collection");
        }
        if (!gpuScene.destroyView(secondView) ||
            gpuScene.visibleLights(secondView, 0) != nullptr ||
            gpuScene.prepareView(secondView, 0)) {
            return RHITestResult::fail("destroyed view retained a visible light collection");
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneLightFrustumTest);

class GPUSceneLightCameraFrustumTest final : public RHITest {
public:
    GPUSceneLightCameraFrustumTest()
    {
        type = RHITestType::Validation;
        name = "gpu_scene_light_camera_frustum";
    }

    RHITestResult run(RHITestContext&) override
    {
        const float3 eye(10.0f, 5.0f, 3.0f);
        const std::array positions{
            float3(0.0f, 0.0f, -2.0f),
            float3(0.0f, 0.0f, -0.2f),
            float3(0.0f, 0.0f, -12.0f),
            float3(3.0f, 0.0f, -2.0f),
            float3(0.0f, 3.0f, -2.0f),
            float3(1.5f, 0.0f, -2.0f),
            float3(0.0f, 0.0f, 2.0f),
            float3(0.0f, 0.0f, -0.9f),
            float3(0.0f, 0.0f, -10.1f),
        };
        std::vector<scene::PunctualLight> lights;
        for (const float3& position : positions) {
            lights.push_back(makeCullingTestLight("point", eye + position, 0.1));
        }
        render::GPUScene gpuScene;
        gpuScene.syncLights({}, lights);
        const auto records = gpuScene.lights();
        const auto view = gpuScene.createView();
        render::GPUSceneViewPrepareInfo info;
        info.lightFrustumPlanes = render::gpuSceneLightFrustumPlanes(
            eye, eye + float3(0.0f, 0.0f, -1.0f), float3(0.0f, 1.0f, 0.0f),
            1.0f, float(std::acos(-1.0) * 0.5), 1.0f, 10.0f);
        if (!gpuScene.prepareView(view, 0, info)) {
            return RHITestResult::fail("perspective light camera could not be prepared");
        }
        const auto* visible = gpuScene.visibleLights(view, 0);
        if (visible == nullptr || visible->localLights != std::vector{
                records[0].id, records[5].id, records[7].id, records[8].id}) {
            return RHITestResult::fail("translated perspective camera planes lost clip tangencies or accepted outside lights");
        }
        info.lightFrustumPlanes = render::gpuSceneLightFrustumPlanes(
            eye, eye + float3(0.0f, 0.0f, -1.0f), float3(0.0f, 1.0f, 0.0f),
            1.0f, float(std::acos(-1.0) * 0.5), 1.0f, 10.0f, 2.0f);
        if (!gpuScene.prepareView(view, 0, info)) {
            return RHITestResult::fail("orthographic light camera could not be prepared");
        }
        visible = gpuScene.visibleLights(view, 0);
        if (visible == nullptr || visible->localLights != std::vector{
                records[0].id, records[7].id, records[8].id}) {
            return RHITestResult::fail("orthographic light camera did not use a fixed-width clip volume");
        }
        info.lightFrustumPlanes = render::gpuSceneLightFrustumPlanes(
            float3(std::numeric_limits<float>::quiet_NaN(), eye.y, eye.z),
            eye + float3(0.0f, 0.0f, -1.0f), float3(0.0f, 1.0f, 0.0f),
            1.0f, 1.0f, 1.0f, 10.0f);
        if (!gpuScene.prepareView(view, 0, info) ||
            gpuScene.visibleLights(view, 0) == nullptr ||
            gpuScene.visibleLights(view, 0)->localLights.size() != lights.size()) {
            return RHITestResult::fail("invalid camera input should conservatively disable light frustum culling");
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneLightCameraFrustumTest);

class GPUSceneWorldLightSyncTest final : public RHITest {
public:
    GPUSceneWorldLightSyncTest()
    {
        type = RHITestType::Validation;
        name = "gpu_scene_world_light_sync";
    }

    RHITestResult run(RHITestContext& context) override
    {
        // beginFrame performs only source synchronization: no GPU initialization
        // or command recording is needed to validate this integration boundary.
        render::GPUSceneSubsystem subsystem;
        render::RenderSubsystemHost host;
        render::RenderWorld world;
        scene::LightingSettings settings;
        settings.lights.push_back(makeCullingTestLight(
            "point", float3(1.0f, 2.0f, 3.0f), 5.0));
        if (!world.setLighting(settings)) {
            return RHITestResult::fail("world light fixture was rejected");
        }
        render::RenderSubsystemFrameContext frame{
            .device = context.device,
            .host = host,
            .world = &world,
        };
        render::RenderChangeBits changes = render::RenderChangeBits::None;
        const auto lightingOnly = [&]() {
            return render::hasRenderChange(changes, render::RenderChangeBits::Lighting) &&
                !render::hasRenderChange(changes, render::RenderChangeBits::Geometry) &&
                !render::hasRenderChange(changes, render::RenderChangeBits::Material);
        };
        std::string log;
        subsystem.onWorldChanged(&world);
        if (!subsystem.beginFrame(frame, changes, log) || !lightingOnly() ||
            subsystem.lights().size() != 1 || subsystem.drawSet().lights.size() != 1 ||
            subsystem.scene().stats().geometryCount != 0 ||
            subsystem.scene().stats().instanceCount != 0) {
            return RHITestResult::fail("GPUScene beginFrame did not collect virtual lights without a scene: " + log);
        }
        const auto lightId = subsystem.lights().front().id;
        const uint32_t geometryGeneration = subsystem.drawSet().generation;
        const uint64_t geometryRevision = subsystem.drawSet().revision;
        const uint32_t lightGeneration = subsystem.drawSet().lightGeneration;
        const uint64_t lightRevision = subsystem.drawSet().lightRevision;
        const auto view = subsystem.scene().createView();
        if (!subsystem.prepareView(view, 0) || subsystem.visibleLights(view, 0) == nullptr) {
            return RHITestResult::fail("GPUScene could not prepare a light-only world view");
        }
        settings.lights[0].properties.intensity *= 2.0;
        world.setLighting(settings);
        changes = render::RenderChangeBits::None;
        ++frame.frameIndex;
        if (!subsystem.beginFrame(frame, changes, log) || !lightingOnly() ||
            subsystem.drawSet().generation != geometryGeneration ||
            subsystem.drawSet().revision != geometryRevision ||
            subsystem.drawSet().lightGeneration != lightGeneration ||
            subsystem.drawSet().lightRevision == lightRevision ||
            subsystem.scene().light(lightId) == nullptr ||
            subsystem.scene().light(lightId)->source.gpu.colorIntensity[3] != 200.0f ||
            subsystem.visibleLights(view, 0) != nullptr ||
            subsystem.visibleDrawSet(view, 0) == nullptr ||
            subsystem.gpuUploadStats().fullUploadCount != 0 ||
            subsystem.gpuUploadStats().instanceUploadCount != 0) {
            return RHITestResult::fail("world lighting-only update churned geometry state or missed light invalidation");
        }
        const uint64_t updatedRevision = subsystem.drawSet().lightRevision;
        changes = render::RenderChangeBits::None;
        ++frame.frameIndex;
        if (!subsystem.beginFrame(frame, changes, log) ||
            changes != render::RenderChangeBits::None ||
            subsystem.drawSet().lightRevision != updatedRevision) {
            return RHITestResult::fail("unchanged world lights published repeated subsystem changes");
        }

        render::RenderWorld replacement;
        settings.lights.clear();
        settings.lights.push_back(makeCullingTestLight(
            "spot", float3(9.0f, 0.0f, 0.0f), 3.0));
        replacement.setLighting(settings);
        frame.world = &replacement;
        subsystem.onWorldChanged(&replacement);
        changes = render::RenderChangeBits::None;
        ++frame.frameIndex;
        if (!subsystem.beginFrame(frame, changes, log) || !lightingOnly() ||
            subsystem.lights().size() != 1 || subsystem.drawSet().lights.size() != 1 ||
            subsystem.drawSet().generation != geometryGeneration ||
            subsystem.drawSet().revision != geometryRevision ||
            subsystem.scene().light(lightId) != nullptr ||
            subsystem.lights().front().source.gpu.directionType[3] != 2.0f ||
            subsystem.lights().front().source.gpu.positionRange[0] != 9.0f ||
            subsystem.visibleLights(view, 0) != nullptr) {
            return RHITestResult::fail("world replacement kept the previous world's virtual light snapshot");
        }
        const auto replacementId = subsystem.lights().front().id;
        frame.world = nullptr;
        subsystem.onWorldChanged(nullptr);
        changes = render::RenderChangeBits::None;
        ++frame.frameIndex;
        if (!subsystem.beginFrame(frame, changes, log) || !lightingOnly() ||
            !subsystem.lights().empty() || !subsystem.drawSet().lights.empty() ||
            subsystem.drawSet().generation != geometryGeneration ||
            subsystem.drawSet().revision != geometryRevision ||
            subsystem.scene().light(replacementId) != nullptr) {
            return RHITestResult::fail("removing a world retained its virtual lights");
        }

        // A scene override chooses imported geometry/lights, but must retain the
        // active world's independent virtual lights.
        scene::Scene overrideScene;
        render::GPUSceneSourceOverrideToken token;
        if (!subsystem.acquireSourceOverride(&overrideScene, log).transform([&](auto value) { token = std::move(value); })) {
            return RHITestResult::fail("light sync could not acquire a source override: " + log);
        }
        frame.world = &replacement;
        subsystem.onWorldChanged(&replacement);
        changes = render::RenderChangeBits::None;
        ++frame.frameIndex;
        if (!subsystem.beginFrame(frame, changes, log) ||
            subsystem.lights().size() != 1 ||
            subsystem.lights().front().source.sourceVirtualLightIndex != 0 ||
            subsystem.lights().front().source.gpu.positionRange[0] != 9.0f ||
            !subsystem.releaseSourceOverride(token)) {
            return RHITestResult::fail("source override dropped the active world's virtual lights");
        }
        changes = render::RenderChangeBits::None;
        ++frame.frameIndex;
        if (!subsystem.beginFrame(frame, changes, log) ||
            subsystem.sourceOverride() != nullptr || subsystem.lights().size() != 1 ||
            subsystem.drawSet().lights.size() != 1 ||
            subsystem.lights().front().source.sourceVirtualLightIndex != 0 ||
            subsystem.lights().front().source.gpu.positionRange[0] != 9.0f) {
            return RHITestResult::fail("releasing the source override did not retain the active world's virtual lights");
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneWorldLightSyncTest);

class RenderWorldScopedSceneChangesTest final : public RHITest {
public:
    RenderWorldScopedSceneChangesTest()
    {
        type = RHITestType::Validation;
        name = "render_world_scoped_scene_changes";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::RenderWorld world;
        const uint64_t revision = world.sceneRevision();
        const uint64_t contentRevision = world.sceneContentRevision();
        const auto lightingChanges = render::RenderChangeBits::Lighting |
            render::RenderChangeBits::InvalidateTemporalHistory;
        world.notifySceneChanged(lightingChanges);
        if (world.sceneRevision() != revision + 1 ||
            world.sceneContentRevision() != contentRevision || world.consumeChanges() != lightingChanges ||
            world.consumeChanges() != render::RenderChangeBits::None) {
            return RHITestResult::fail("light/camera transform notification dirtied geometry or material");
        }
        world.notifySceneMaterialsChanged();
        if (world.sceneRevision() != revision + 2 || world.sceneContentRevision() != contentRevision ||
            world.consumeChanges() != (render::RenderChangeBits::Material | render::RenderChangeBits::InvalidateTemporalHistory)) {
            return RHITestResult::fail("Authored material changes must invalidate shading without dirtying geometry");
        }
        world.notifySceneChanged(lightingChanges);
        world.notifySceneChanged(render::RenderChangeBits::Geometry);
        if (world.sceneContentRevision() != contentRevision + 1 ||
            world.consumeChanges() != (lightingChanges | render::RenderChangeBits::Geometry)) {
            return RHITestResult::fail("scoped notifications did not accumulate changes within a frame");
        }
        world.notifySceneChanged();
        if (world.sceneContentRevision() != contentRevision + 2 ||
            world.consumeChanges() != (lightingChanges | render::RenderChangeBits::Geometry |
                render::RenderChangeBits::Material)) {
            return RHITestResult::fail("default scene notification lost its full invalidation contract");
        }
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(RenderWorldScopedSceneChangesTest);

class GPUSceneSteadyStateCachingTest final : public RHITest {
public:
    GPUSceneSteadyStateCachingTest()
    {
        type = RHITestType::Validation;
        name = "gpu_scene_steady_state_caching";
    }

    RHITestResult run(RHITestContext&) override
    {
        std::vector<scene::RenderPrimitive> primitives{makeTrianglePrimitive(0.0f)};
        std::vector<scene::RenderMaterial> materials(1);
        std::vector<scene::RenderNode> nodes(4);
        for (uint32_t i = 0; i < nodes.size(); ++i) {
            nodes[i].object = static_cast<scene::SceneEntity>(i + 1u);
            nodes[i].nodeIndex = static_cast<int32_t>(i);
            nodes[i].renderPrimitiveIndex = 0;
            nodes[i].materialIndex = 0;
            nodes[i].worldMatrix = translationMatrix(float3(float(i), 0.0f, 0.0f));
            nodes[i].transformRevision = 1;
            nodes[i].visible = true;
        }

        render::GPUScene gpuScene;
        std::string log;
        if (!gpuScene.rebuild(makeSourceView(primitives, nodes, materials, 1, 1, 1), log)) {
            return RHITestResult::fail("rebuild failed: " + log);
        }
        const render::GPUSceneViewId view = gpuScene.createView({.frameSlotCount = 2});
        if (!view.valid() || !gpuScene.prepareView(view, 0)) {
            return RHITestResult::fail("initial prepareView failed");
        }
        const auto* slot0First = gpuScene.visibleDrawSet(view, 0);
        if (!slot0First || slot0First->instances.size() != 4 || slot0First->stats.visibilityVersion == 0) {
            return RHITestResult::fail("initial unfiltered visibleDrawSet missing visibilityVersion or instances");
        }
        const uint64_t initialVisVersion = slot0First->stats.visibilityVersion;
        const auto* slot0DataPtr = slot0First->instances.data();

        // Repeated unfiltered prepareView must reuse slot vector storage in-place without reallocating.
        if (!gpuScene.prepareView(view, 0) || !gpuScene.prepareView(view, 1)) {
            return RHITestResult::fail("cached prepareView failed");
        }
        const auto* slot0Second = gpuScene.visibleDrawSet(view, 0);
        const auto* slot1 = gpuScene.visibleDrawSet(view, 1);
        if (!slot0Second || slot0Second->instances.data() != slot0DataPtr ||
            slot0Second->stats.visibilityVersion != initialVisVersion ||
            !slot1 || slot1->instances.size() != 4 || slot1->stats.visibilityVersion != initialVisVersion) {
            return RHITestResult::fail("unfiltered prepareView did not reuse cached visibility state");
        }

        // Predicate call must filter accurately, emit visibilityVersion=0, and not poison subsequent unfiltered calls.
        if (!gpuScene.prepareView(view, 0, [](const render::GPUSceneInstanceRecord& rec) {
                return rec.sourceRenderNodeIndex < 2;
            })) {
            return RHITestResult::fail("predicate prepareView failed");
        }
        const auto* filtered = gpuScene.visibleDrawSet(view, 0);
        if (!filtered || filtered->instances.size() != 2 || filtered->stats.visibilityVersion != 0) {
            return RHITestResult::fail("predicate prepareView returned wrong count or non-zero visibilityVersion");
        }
        if (!gpuScene.prepareView(view, 0) ||
            gpuScene.visibleDrawSet(view, 0)->instances.size() != 4 ||
            gpuScene.visibleDrawSet(view, 0)->stats.visibilityVersion != initialVisVersion) {
            return RHITestResult::fail("unfiltered prepareView after predicate did not restore full visible set");
        }

        // Transform edit followed immediately by visibility-only edit must both converge previousWorldMatrix
        // and advance visibilityVersion.
        const float4x4 movedMatrix = translationMatrix(float3(10.0f, 0.0f, 0.0f));
        nodes[0].worldMatrix = movedMatrix;
        nodes[0].transformRevision = 2;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 1, 1)) != render::GPUSceneSyncResult::Updated) {
            return RHITestResult::fail("transform edit did not return Updated");
        }
        nodes[3].visible = false;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 2, 1)) != render::GPUSceneSyncResult::Updated) {
            return RHITestResult::fail("visibility-only edit after transform did not return Updated");
        }
        const auto id0 = gpuScene.instanceForRenderNode(0);
        if (!sameMatrix(gpuScene.instance(id0)->previousWorldMatrix, movedMatrix)) {
            return RHITestResult::fail("visibility-only sync failed to converge pending transform history");
        }
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 2, 2, 1)) != render::GPUSceneSyncResult::Unchanged) {
            return RHITestResult::fail("steady sync after transform+visibility convergence did not return Unchanged");
        }
        if (!gpuScene.prepareView(view, 0)) {
            return RHITestResult::fail("prepareView after visibility edit failed");
        }
        const auto* afterHide = gpuScene.visibleDrawSet(view, 0);
        if (!afterHide || afterHide->instances.size() != 3 ||
            afterHide->stats.visibilityVersion == initialVisVersion) {
            return RHITestResult::fail("visibility edit did not invalidate prepareView cache");
        }

        // Transform-only edit followed by steady frame must converge via pendingHistoryInstances_ -> HistoryUpdated -> Unchanged.
        const float4x4 movedAgain = translationMatrix(float3(20.0f, 0.0f, 0.0f));
        nodes[1].worldMatrix = movedAgain;
        nodes[1].transformRevision = 3;
        if (gpuScene.sync(makeSourceView(primitives, nodes, materials, 3, 2, 1)) != render::GPUSceneSyncResult::Updated ||
            gpuScene.sync(makeSourceView(primitives, nodes, materials, 3, 2, 1)) != render::GPUSceneSyncResult::HistoryUpdated ||
            gpuScene.sync(makeSourceView(primitives, nodes, materials, 3, 2, 1)) != render::GPUSceneSyncResult::Unchanged) {
            return RHITestResult::fail("pendingHistoryInstances_ convergence sequence failed");
        }
        const auto id1 = gpuScene.instanceForRenderNode(1);
        if (!sameMatrix(gpuScene.instance(id1)->previousWorldMatrix, movedAgain)) {
            return RHITestResult::fail("pendingHistoryInstances_ did not settle previousWorldMatrix");
        }

        // Dynamic transform override toggling visibility must invalidate prepareView cache.
        const uint64_t beforeDynVis = afterHide->stats.visibilityVersion;
        if (!gpuScene.setDynamicInstanceTransform(2, nodes[2].worldMatrix, nodes[2].worldMatrix, false) ||
            !gpuScene.prepareView(view, 0) ||
            gpuScene.visibleDrawSet(view, 0)->instances.size() != 2 ||
            gpuScene.visibleDrawSet(view, 0)->stats.visibilityVersion == beforeDynVis) {
            return RHITestResult::fail("setDynamicInstanceTransform visibility toggle did not invalidate prepareView cache");
        }
        if (!gpuScene.clearDynamicInstanceTransforms() ||
            !gpuScene.prepareView(view, 0) ||
            gpuScene.visibleDrawSet(view, 0)->instances.size() != 2) {
            return RHITestResult::fail("clearDynamicInstanceTransforms without restore behaved unexpectedly");
        }
        return RHITestResult::pass("GPUScene sync revision guards, pendingHistoryInstances_ convergence, and prepareView caching verified");
    }
};

METALLIC_REGISTER_RHI_TEST(GPUSceneSteadyStateCachingTest);

} // namespace
} // namespace metallic::tests
