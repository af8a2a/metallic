#include "Runtime/Render/Shadow/VirtualShadowMapCasters.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Profiling/CPUProfile.h"

#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCacheDiagnostics.h"
#include "Runtime/Render/Shadow/VirtualShadowMapPrototype.h"
#include "Runtime/Render/Subsystem/GPUScene.h"
#include "Runtime/Render/Material/MaterialCoverageProgram.h"
#include "Runtime/Render/GPUDrivenTessellation.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <type_traits>

namespace metallic::render {

struct VirtualShadowMapLODMetadataCache
{
    uint64_t sceneIdentity = 0;
    uint64_t structuralRevision = 0;
    uint64_t geometryRevision = 0;
    bool streamed = false;
    std::vector<std::unique_ptr<VirtualShadowMapLODHierarchy>> primitives;
};

namespace {

constexpr uint32_t kStreamTrianglesPerCluster = 1u << kVSMLODStreamClusterShift;
// VirtualShadowMapGeometry.slang borrows this exact stream instance ABI.
static_assert(sizeof(MeshletStreamGPUInstance) == 96);
static_assert(offsetof(MeshletStreamGPUInstance, world0) == 16);
static_assert(offsetof(MeshletStreamGPUInstance, world3) == 64);
static_assert(offsetof(MeshletStreamGPUInstance, boundsCenterRadius) == 80);

struct GeometryParameters
{
    uint32_t streamed = 0, triangles = 0, candidates = 0, instances = 0;
    uint32_t pages = 0, pageTable = 0, pageWordCount = 0, triangleCapacity = 0;
    uint32_t normals = UINT32_MAX, tessellation = UINT32_MAX, tessellationFactor = 1, subdivisionDepth = 0;
    uint32_t residentClusterBounds = UINT32_MAX, casterLayerMask = UINT32_MAX, casterLayer = 0, streamTriangleLocators = UINT32_MAX;
    uint32_t skinInstances = UINT32_MAX, skinBones = UINT32_MAX, skinWeights = UINT32_MAX, skinPageTable = UINT32_MAX;
};
static_assert(sizeof(GeometryParameters) == 80);
static_assert(offsetof(GeometryParameters, subdivisionDepth) == 44);
static_assert(offsetof(GeometryParameters, residentClusterBounds) == 48);
static_assert(offsetof(GeometryParameters, streamTriangleLocators) == 60);
static_assert(offsetof(GeometryParameters, skinInstances) == 64);

struct CasterClusterBounds
{
    std::array<float, 4> minimum, maximum;
};
static_assert(sizeof(CasterClusterBounds) == 32);

struct StreamTriangleLocator
{
    uint32_t triangleByteBase, positionWordBase, uvWordBase, packedInfo;
    uint32_t instanceIndex, materialIndex, reserved0, reserved1;
};
static_assert(sizeof(StreamTriangleLocator) == 32);

struct StreamCandidatePreparePush
{
    uint32_t geometry, outBounds, outLocators, candidateCount, candidateBase;
};
static_assert(sizeof(StreamCandidatePreparePush) == 20);

struct StreamCandidateGatePush
{
    uint32_t stateBuffer, statisticsBuffer, pagesBuffer, coarsePage;
    uint32_t dirtyBitMask, requiredSerial, groupsX, resetArgs;
};
static_assert(sizeof(StreamCandidateGatePush) == 32);

struct CasterHierarchyNode
{
    std::array<float, 3> minimum;
    uint32_t escapeIndex;
    std::array<float, 3> maximum;
    uint32_t instanceIndex;
};
static_assert(sizeof(CasterHierarchyNode) == 32);
static_assert(offsetof(CasterHierarchyNode, maximum) == 16);

struct CasterHierarchyLeaf
{
    scene::Bounds bounds;
    std::array<float, 3> center;
    uint32_t instanceIndex;
};

void splitCasterHierarchy(std::span<CasterHierarchyLeaf> leaves)
{
    scene::Bounds centers;
    for (const auto& leaf : leaves) {
        centers.include(float3{leaf.center[0], leaf.center[1], leaf.center[2]});
    }
    const auto extent = centers.max - centers.min;
    size_t axis = extent.x < extent.y ? 1u : 0u;
    if (extent.z > std::max(extent.x, extent.y)) { axis = 2u; }
    std::nth_element(leaves.begin(), leaves.begin() + leaves.size() / 2u, leaves.end(),
        [axis](const CasterHierarchyLeaf& a, const CasterHierarchyLeaf& b) {
            if (a.center[axis] != b.center[axis]) { return a.center[axis] < b.center[axis]; }
            return a.instanceIndex < b.instanceIndex;
        });
}

void appendCasterHierarchyTree(std::span<CasterHierarchyLeaf> leaves,
    std::span<CasterHierarchyNode> nodes, uint32_t& next)
{
    auto& node = nodes[next++];
    scene::Bounds bounds;
    for (const auto& leaf : leaves) {
        if (!leaf.bounds.valid) {
            // An unknown child must also prevent its ancestors from hiding the range.
            bounds.reset();
            break;
        }
        bounds.include(leaf.bounds);
    }
    node.minimum = {bounds.valid ? bounds.min.x : 1.0f, bounds.min.y, bounds.min.z};
    node.maximum = {bounds.valid ? bounds.max.x : 0.0f, bounds.max.y, bounds.max.z};
    node.instanceIndex = UINT32_MAX;
    if (leaves.size() == 1u) {
        node.instanceIndex = leaves.front().instanceIndex;
    } else {
        splitCasterHierarchy(leaves);
        const size_t firstCount = leaves.size() / 2u;
        appendCasterHierarchyTree(leaves.first(firstCount), nodes, next);
        appendCasterHierarchyTree(leaves.subspan(firstCount), nodes, next);
    }
    node.escapeIndex = next;
}

std::vector<CasterHierarchyNode> buildCasterHierarchy(std::span<const VirtualShadowMapCasterState> states,
    std::span<const scene::Bounds> streamedBounds)
{
    assert(streamedBounds.empty() || streamedBounds.size() == states.size());
    std::vector<CasterHierarchyLeaf> leaves;
    leaves.reserve(states.size());
    for (uint32_t index = 0; index < states.size(); ++index) {
        const auto& state = states[index];
        if (state.triangleCount == 0) { continue; }
        auto bounds = streamedBounds.empty() ? state.bounds : streamedBounds[index];
        bounds.valid = bounds.valid && std::isfinite(bounds.min.x) && std::isfinite(bounds.min.y) &&
            std::isfinite(bounds.min.z) && std::isfinite(bounds.max.x) && std::isfinite(bounds.max.y) &&
            std::isfinite(bounds.max.z);
        const auto center = bounds.valid ? bounds.min * 0.5f + bounds.max * 0.5f : float3(0.0f);
        leaves.push_back({bounds, {center.x, center.y, center.z}, index});
    }
    std::vector<CasterHierarchyNode> nodes;
    const auto append = [&](auto&& self, std::span<CasterHierarchyLeaf> remaining) -> void {
        constexpr uint32_t leavesPerTree = (kVSMHierarchyHZBTreeStride + 1u) / 2u;
        if (remaining.size() > leavesPerTree) {
            splitCasterHierarchy(remaining);
            const size_t firstCount = remaining.size() / 2u;
            self(self, remaining.first(firstCount));
            self(self, remaining.subspan(firstCount));
            return;
        }
        uint32_t next = uint32_t(nodes.size());
        nodes.resize(nodes.size() + kVSMHierarchyHZBTreeStride);
        appendCasterHierarchyTree(remaining, nodes, next);
    };
    if (!leaves.empty()) { append(append, leaves); }
    return nodes;
}

struct CasterUploads
{
    std::vector<std::unique_ptr<Buffer>> buffers;
    std::shared_ptr<MeshletStreamRuntime> stream;
    std::shared_ptr<void> sourceOwner;
    GeometryParameters parameters;
};

struct ShadowCasterSelection
{
    bool replaceResident = false;
    bool replaceStream = false;
    bool includeBase = false;
    std::vector<uint32_t> residentClusters;
    std::vector<std::array<uint32_t, 2>> streamClusters; // Global group, local cluster.
    uint64_t lodKey = 0;
};

std::shared_ptr<VirtualShadowMapLODMetadataCache> makeLODMetadataCache(
    const scene::Scene& scene, const MeshletStreamShadowGeometryView* stream)
{
    auto cache = std::make_shared<VirtualShadowMapLODMetadataCache>();
    cache->sceneIdentity = scene.resourceIdentity();
    cache->structuralRevision = scene.sceneGraph().structuralRevision();
    cache->geometryRevision = stream ? stream->geometryRevision : 0;
    cache->streamed = stream != nullptr;
    return cache;
}

struct ContentHash
{
    uint64_t value = 14695981039346656037ull;

    void append(const void* data, size_t bytes)
    {
        const auto* source = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < bytes; ++i) { value = (value ^ source[i]) * 1099511628211ull; }
    }

    template<class T> void append(const T& data)
    {
        append(&data, sizeof(data));
    }
};

struct ShadowMaterialKeys
{
    uint64_t material = 0, texture = 0, tessellation = 0, displacementMaterial = 0;
};

Result<std::vector<ShadowMaterialKeys>> gatherMaterialKeys(const scene::Scene& scene,
    const VirtualShadowMapCasterSettings& settings, std::string& log)
{
    std::vector<ShadowMaterialKeys> keys;
    const scene::RenderMaterial defaultMaterial;
    const bool scoped = !settings.materialTextureRevisions.empty();
    try {
        for (size_t i = 0; i < std::max<size_t>(scene.materials().size(), 1); ++i) {
            const auto& material = scene.materials().empty() ? defaultMaterial : scene.materials()[i];
            ShadowMaterialKeys key;
            ContentHash hash;
            hash.append(material.doubleSided);
            const bool alphaCoverage = material.alphaMode == "MASK" || material.alphaMode == "BLEND";
            hash.append(material.alphaMode);
            if (alphaCoverage) {
                hash.append(material.alphaCutoff);
                hash.append(material.thinFabricDenier);
                bool usesBaseAlpha = true;
                if (!material.valueProgram.empty()) {
                    const auto coverage = MaterialValueIR::parse(material.valueProgram).slice(true);
                    if (!coverage.outputs().empty()) {
                        const auto slice = compileMaterialCoverageSlice(coverage);
                        hash.append(coverage.canonical().data(), coverage.canonical().size());
                        usesBaseAlpha = slice.usesBaseAlpha;
                        for (uint32_t parameter = 0; parameter < 4; ++parameter) {
                            if ((slice.parameterMask & (1u << parameter)) != 0) {
                                hash.append(material.valueParameters.data() + parameter * 4, sizeof(float) * 4);
                            }
                        }
                    }
                }
                if (usesBaseAlpha) {
                    hash.append(material.baseColorFactor.w);
                    hash.append(material.baseColorTexture.textureIndex);
                    hash.append(material.baseColorTexture.uvTransform);
                    if (scoped && material.baseColorTexture.textureIndex >= 0) {
                        key.texture = settings.materialTextureRevisions[i].alpha;
                    }
                }
            }
            const bool displaced = material.displacementMagnitude != 0 && material.displacementTexture.textureIndex >= 0;
            if (!scoped) { hash.append(displaced); }
            if (displaced) {
                ContentHash heightMaterial;
                auto& target = scoped ? heightMaterial : hash;
                target.append(material.displacementMagnitude);
                target.append(material.displacementCenter);
                target.append(material.displacementTexture.textureIndex);
                target.append(material.displacementTexture.uvTransform);
                if (scoped) {
                    key.displacementMaterial = heightMaterial.value;
                    if (settings.tessellationEnabled) {
                        ContentHash tessellation;
                        tessellation.append(settings.tessellationFactor);
                        tessellation.append(settings.subdivisionDepth);
                        key.tessellation = tessellation.value;
                        key.texture = settings.materialTextureRevisions[i].height;
                    }
                }
            }
            key.material = hash.value;
            keys.push_back(key);
        }
    } catch (const std::exception& error) {
        log = std::string("VSM caster Coverage: ") + error.what();
        return makeError(Error::InvalidArgument);
    }
    return keys;
}

float displacementBound(const scene::RenderMaterial& material)
{
    return material.displacementTexture.textureIndex >= 0 ? std::abs(material.displacementMagnitude) *
        std::max(material.displacementCenter, 1.0f - material.displacementCenter) : 0.0f;
}

void expandDisplacedBounds(scene::Bounds& bounds, float displacement)
{
    if (bounds.valid && displacement != 0) {
        bounds.min -= float3(displacement);
        bounds.max += float3(displacement);
    }
}

scene::Bounds transformedBounds(const scene::MeshletStreamBounds& local, const float4x4& world)
{
    scene::Bounds result;
    if (local.valid == 0) { return result; }
    for (uint32_t corner = 0; corner < 8; ++corner) {
        result.include(world * float3((corner & 1u) ? local.max[0] : local.min[0],
            (corner & 2u) ? local.max[1] : local.min[1], (corner & 4u) ? local.max[2] : local.min[2]));
    }
    return result;
}

scene::Bounds streamedCasterHierarchyBounds(scene::Bounds bounds, const scene::MeshletStreamBounds& local,
    const float4x4& world)
{
    if (!bounds.valid) { return bounds; }
    // The shader adds translation after the vertex products. MathLib includes
    // it in the first FMA. Bound both evaluations by the untransformed operand
    // magnitudes so that cancellation cannot underestimate an occlusion bound.
    const float x = std::max(std::abs(local.min[0]), std::abs(local.max[0]));
    const float y = std::max(std::abs(local.min[1]), std::abs(local.max[1]));
    const float z = std::max(std::abs(local.min[2]), std::abs(local.max[2]));
    float3 padding;
    for (uint32_t row = 0; row < 3; ++row) {
        const float magnitude = std::abs(world.a[row]) * x + std::abs(world.a[4u + row]) * y +
            std::abs(world.a[8u + row]) * z + std::abs(world.a[12u + row]);
        padding.a[row] = std::max(magnitude, 1.0f) * 1e-6f;
    }
    bounds.min -= padding;
    bounds.max += padding;
    return bounds;
}

Result<uint32_t> upload(Device& device, ResourceRegistry& registry, CasterUploads& owner,
    std::vector<ResourceLease>& leases, const void* data, uint64_t bytes, uint32_t stride)
{
    auto buffer = device.createBuffer({.size = std::max<uint64_t>(bytes, stride), .structureStride = stride,
        .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload});
    if (!buffer) { return std::unexpected(buffer.error()); }
    if (bytes != 0) {
        void* destination = (*buffer)->map();
        if (!destination) { return makeError(Error::Failure); }
        std::memcpy(destination, data, static_cast<size_t>(bytes));
        (*buffer)->flush();
        (*buffer)->unmap();
    }
    auto lease = registry.storageBuffer(**buffer);
    if (!lease) { return std::unexpected(lease.error()); }
    const uint32_t index = lease->shaderIndex();
    leases.push_back(*lease);
    owner.buffers.push_back(std::move(*buffer));
    return index;
}

Result<> gatherResidentTriangles(const scene::Scene& scene,
    std::span<const ShadowMaterialKeys> materialKeys, std::vector<VirtualShadowMapPrototypeTriangle>& triangles,
    std::vector<std::array<float, 4>>& normals, std::vector<std::array<uint32_t, 2>>& candidates,
    std::vector<scene::Bounds>& clusterBounds, uint32_t patchTriangleCount,
    VirtualShadowMapCasterResources& resources, std::string& log,
    std::span<const ShadowCasterSelection> selections = {})
{
    for (size_t nodeIndex = 0; nodeIndex < scene.renderNodes().size(); ++nodeIndex) {
        const auto& node = scene.renderNodes()[nodeIndex];
        if (!node.visible || node.renderPrimitiveIndex == scene::kInvalidSceneIndex) { continue; }
        if (node.renderPrimitiveIndex < 0 || size_t(node.renderPrimitiveIndex) >= scene.renderPrimitives().size()) {
            log = "VSM resident caster references an invalid scene primitive";
            return makeError(Error::InvalidArgument);
        }
        const auto& primitive = scene.renderPrimitives()[node.renderPrimitiveIndex];
        if (primitive.mode != 4) { continue; }
        if (primitive.positions.empty() && primitive.triangleCount != 0) {
            log = "VSM requires the published StreamAsset geometry for a metadata-only scene";
            return makeError(Error::InvalidArgument);
        }
        const ShadowCasterSelection* selection = selections.empty() ? nullptr : &selections[nodeIndex];
        const bool replace = selection && selection->replaceResident;
        const bool indexed = !primitive.indices.empty();
        std::vector<uint32_t> vertices;
        if (replace) {
            if (selection->includeBase) {
                if (indexed) { vertices = primitive.indices; }
                else {
                    vertices.resize(primitive.positions.size());
                    for (uint32_t vertex = 0; vertex < vertices.size(); ++vertex) { vertices[vertex] = vertex; }
                }
            }
            for (const uint32_t clusterIndex : selection->residentClusters) {
                const auto& cluster = primitive.meshletLodClusters[clusterIndex];
                for (uint32_t vertex = 0; vertex < cluster.triangleCount * 3u; ++vertex) {
                    const uint32_t local = primitive.meshletLodTriangles[cluster.triangleOffset + vertex];
                    vertices.push_back(primitive.meshletLodVertices[cluster.vertexOffset + local]);
                }
            }
        }
        const size_t count = replace ? vertices.size() :
            (indexed ? primitive.indices.size() : primitive.positions.size());
        if (count % 3 != 0 || triangles.size() + count / 3 > UINT32_MAX) {
            log = "VSM resident triangle list has an invalid or unsupported size";
            return makeError(Error::InvalidArgument);
        }
        if (count == 0) { continue; }
        const scene::RenderMaterial defaultMaterial;
        const auto& material = scene.materials().empty() ? defaultMaterial : scene.materials()[std::max(node.materialIndex, 0)];
        const bool displaced = resources.displacedGeometry && displacementBound(material) != 0;
        if (displaced && (primitive.normals.size() != primitive.positions.size() ||
            primitive.texcoords0.size() != primitive.positions.size())) {
            log = "VSM displacement requires complete NORMAL and TEXCOORD_0 vertex streams";
            return makeError(Error::Unsupported);
        }
        const uint32_t expandedCount = displaced ? patchTriangleCount : 1;
        if (count / 3 > (UINT32_MAX - candidates.size()) / expandedCount) {
            log = "VSM displaced resident triangle capacity exceeds the GPU index range";
            return makeError(Error::Unsupported);
        }
        const float3 column0(node.worldMatrix.a[0], node.worldMatrix.a[1], node.worldMatrix.a[2]);
        const float3 column1(node.worldMatrix.a[4], node.worldMatrix.a[5], node.worldMatrix.a[6]);
        const float3 column2(node.worldMatrix.a[8], node.worldMatrix.a[9], node.worldMatrix.a[10]);
        const std::array cofactors{cross(column1, column2), cross(column2, column0), cross(column0, column1)};
        const bool reflected = dot(column0, cofactors[0]) < 0;
        VirtualShadowMapCasterState state{.id = nodeIndex};
        ContentHash transform;
        transform.append(node.worldMatrix.a, sizeof(node.worldMatrix.a));
        state.transformKey = transform.value;
        const auto& keys = materialKeys[static_cast<size_t>(std::max(node.materialIndex, 0))];
        state.materialKey = keys.material;
        state.textureKey = keys.texture;
        state.tessellationKey = keys.tessellation;
        ContentHash heightMaterial{keys.displacementMaterial};
        state.triangleFirst = static_cast<uint32_t>(resources.displacedGeometry ? candidates.size() : triangles.size());
        ContentHash hash;
        hash.append(node.worldMatrix.a, sizeof(node.worldMatrix.a));
        hash.append(state.materialKey);
        hash.append(count);
        for (size_t triangleIndex = 0; triangleIndex < count; triangleIndex += 3) {
            VirtualShadowMapPrototypeTriangle triangle;
            scene::Bounds triangleBounds;
            triangle.materialIndex = static_cast<uint32_t>(std::max(node.materialIndex, 0));
            triangle.reserved[0] = reflected ? 1u : 0u;
            for (uint32_t vertex = 0; vertex < 3; ++vertex) {
                const size_t index = replace ? vertices[triangleIndex + vertex] :
                    (indexed ? primitive.indices[triangleIndex + vertex] : triangleIndex + vertex);
                if (index >= primitive.positions.size()) {
                    log = "VSM resident triangle references an invalid vertex";
                    return makeError(Error::InvalidArgument);
                }
                const float3 position = node.worldMatrix * primitive.positions[index];
                triangle.vertices[vertex].position = {position.x, position.y, position.z, 1};
                if (index < primitive.texcoords0.size()) {
                    const float2 uv = primitive.texcoords0[index];
                    triangle.vertices[vertex].uv = {uv.x, uv.y, 0, 0};
                }
                state.bounds.include(position);
                triangleBounds.include(position);
                hash.append(triangle.vertices[vertex].position);
                hash.append(triangle.vertices[vertex].uv);
                if (keys.displacementMaterial != 0 && index < primitive.normals.size()) {
                    const auto local = primitive.normals[index];
                    heightMaterial.append(local.x); heightMaterial.append(local.y); heightMaterial.append(local.z);
                }
                if (resources.displacedGeometry) {
                    float3 normal(0, 1, 0);
                    if (index < primitive.normals.size()) {
                        const auto local = primitive.normals[index];
                        normal = cofactors[0] * local.x + cofactors[1] * local.y + cofactors[2] * local.z;
                        const float normSquared = dot(normal, normal);
                        normal = normSquared > 1e-20f ? normal / std::sqrt(normSquared) : float3(0, 1, 0);
                        normal *= reflected ? -1.0f : 1.0f;
                    }
                    normals.push_back({normal.x, normal.y, normal.z, 0});
                    if (displaced && keys.displacementMaterial == 0) { hash.append(normals.back()); }
                }
            }
            // Microtriangles stay inside the base triangle plus the maximum
            // height excursion. Accumulate once per touched 64-slot group,
            // without evaluating or storing displaced vertices on the CPU.
            expandDisplacedBounds(triangleBounds, displaced ? displacementBound(material) : 0.0f);
            const size_t firstSlot = resources.displacedGeometry ? candidates.size() : triangles.size();
            const size_t firstCluster = firstSlot / kVirtualShadowMapCasterClusterSize;
            const size_t lastCluster = (firstSlot + expandedCount - 1) / kVirtualShadowMapCasterClusterSize;
            clusterBounds.resize(lastCluster + 1);
            for (size_t cluster = firstCluster; cluster <= lastCluster; ++cluster) { clusterBounds[cluster].include(triangleBounds); }
            if (resources.displacedGeometry) {
                for (uint32_t patchTriangle = 0; patchTriangle < expandedCount; ++patchTriangle) {
                    candidates.push_back({static_cast<uint32_t>(triangles.size()), patchTriangle});
                }
            }
            triangles.push_back(triangle);
        }
        expandDisplacedBounds(state.bounds, displaced ? displacementBound(material) : 0.0f);
        state.contentKey = hash.value;
        state.displacementMaterialKey = heightMaterial.value;
        state.triangleCount = static_cast<uint32_t>(resources.displacedGeometry ? candidates.size() : triangles.size()) - state.triangleFirst;
        resources.bounds.include(state.bounds);
        resources.states.push_back(state);
    }
    return {};
}

} // namespace

static Result<VirtualShadowMapCasterResources> prepareCasterGeometry(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, std::string& log,
    const VirtualShadowMapCasterSettings& settings, std::span<const ShadowCasterSelection> selections = {},
    std::shared_ptr<VirtualShadowMapLODMetadataCache> lodMetadata = {})
{
    if (settings.tessellationFactor == 0 || settings.tessellationFactor > kTessellationMaxFactor || settings.subdivisionDepth > 2 ||
        (!settings.displacementTextures.empty() && settings.displacementTextures.size() != scene.materials().size()) ||
        (!settings.materialTextureRevisions.empty() && settings.materialTextureRevisions.size() != scene.materials().size())) {
        log = "VSM caster settings require tessellationFactor 1..8, subdivisionDepth 0..2 and matching material slot counts";
        return makeError(Error::InvalidArgument);
    }
    for (const auto& node : scene.renderNodes()) {
        if (!node.visible || node.renderPrimitiveIndex == scene::kInvalidSceneIndex) { continue; }
        // -1 is the renderer's existing material-zero binding. Other indices
        // enter a GPU material array and must be valid before uploading casters.
        if (node.materialIndex < scene::kInvalidSceneIndex ||
            (node.materialIndex >= 0 && size_t(node.materialIndex) >= std::max<size_t>(scene.materials().size(), 1))) {
            log = "VSM caster references an invalid scene material";
            return makeError(Error::InvalidArgument);
        }
    }
    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return std::unexpected(registry.error()); }
    auto owner = std::make_shared<CasterUploads>();
    VirtualShadowMapCasterResources resources;
    std::vector<scene::Bounds> hierarchyStreamBounds;
    resources.owner = owner;
    resources.sceneIdentity = scene.resourceIdentity();
    resources.structuralRevision = scene.sceneGraph().structuralRevision();
    const bool scoped = !settings.materialTextureRevisions.empty();
    resources.texturePublicationRevision = scoped ? 0 : settings.texturePublicationRevision;
    auto materialKeys = gatherMaterialKeys(scene, settings, log);
    if (!materialKeys) { return std::unexpected(materialKeys.error()); }
    GeometryParameters parameters;
    uint32_t patchTriangleCount = 1;
    Buffer* tessellationBufferPtr = nullptr;
    std::vector<uint32_t> textureDescriptors;
    for (size_t materialIndex = 0; materialIndex < scene.materials().size(); ++materialIndex) {
        const auto& material = scene.materials()[materialIndex];
        const auto& texture = material.displacementTexture;
        if (!settings.tessellationEnabled || material.displacementMagnitude == 0 || texture.textureIndex < 0) { continue; }
        if (material.alphaMode != "OPAQUE" || texture.texCoord != 0) {
            log = "VSM displacement requires OPAQUE materials and TEXCOORD_0, matching streamed raster displacement";
            return makeError(Error::Unsupported);
        }
        if (!std::isfinite(material.displacementMagnitude) || !std::isfinite(material.displacementCenter) ||
            material.displacementCenter < 0 || material.displacementCenter > 1 ||
            settings.displacementTextures.empty() || !settings.displacementTextures[materialIndex] ||
            settings.texturePublicationRevision == 0) {
            log = "VSM displacement requires finite parameters and a published height texture generation";
            return makeError(Error::InvalidArgument);
        }
        auto lease = (*registry)->sampledImage(*settings.displacementTextures[materialIndex]);
        if (!lease) { return std::unexpected(lease.error()); }
        resources.leases.push_back(*lease);
        if (textureDescriptors.size() <= size_t(texture.textureIndex)) {
            textureDescriptors.resize(size_t(texture.textureIndex) + 1, UINT32_MAX);
        }
        textureDescriptors[texture.textureIndex] = lease->shaderIndex();
        resources.displacedGeometry = true;
    }
    if (resources.displacedGeometry) {
        auto data = buildTessellationData(scene.materials(), textureDescriptors);
        auto tessellationIndex = upload(device, **registry, *owner, resources.leases,
            data.data(), data.size() * sizeof(uint32_t), sizeof(uint32_t));
        if (!tessellationIndex) { return std::unexpected(tessellationIndex.error()); }
        tessellationBufferPtr = owner->buffers.back().get();
        parameters.tessellation = *tessellationIndex;
        parameters.tessellationFactor = settings.tessellationFactor;
        if (settings.adaptivePatchShadows && stream != nullptr) {
            parameters.subdivisionDepth = METALLIC_VSM_SKIP_DISPLACED_STREAM_FLAG;
            patchTriangleCount = 1u;
        } else {
            parameters.subdivisionDepth = settings.subdivisionDepth;
            patchTriangleCount = static_cast<uint32_t>(makeTessellationPattern(
                {settings.tessellationFactor, settings.tessellationFactor, settings.tessellationFactor}).triangles.size()) *
                (1u << (settings.subdivisionDepth * 2));
        }
    }
    if (stream) {
        if (!stream->valid()) { return makeError(Error::InvalidArgument); }
        // The coarse projection must cover every terminal branch. Lazy loading
        // cannot make an absent caster page equivalent to empty shadow depth.
        if (!stream->owner->sceneReady()) {
            log = "VSM requires completed initial terminal-page load (initialLoad=true)";
            return makeError(Error::InvalidArgument);
        }
        const auto& asset = *stream->asset;
        if (stream->runtimeRenderNodeIndices.size() != asset.instances().size()) {
            log = "VSM requires the published runtime scene instance mapping";
            return makeError(Error::InvalidArgument);
        }
        if (asset.maxClusterTriangles() > kStreamTrianglesPerCluster) {
            log = "VSM StreamAsset exceeds the supported 128 triangles per cluster";
            return makeError(Error::Unsupported);
        }
        owner->stream = stream->owner;
        std::vector<std::array<uint32_t, 4>> candidates;
        for (uint32_t instanceIndex = 0; instanceIndex < asset.instances().size(); ++instanceIndex) {
            if (!stream->publishedRegionInstances.empty() && !stream->publishedRegionInstances[instanceIndex]) {
                continue;
            }
            const auto& instance = asset.instances()[instanceIndex];
            if ((instance.visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u) {
                continue;
            }
            const uint32_t nodeIndex = stream->runtimeRenderNodeIndices[instanceIndex];
            const auto& node = scene.renderNodes()[nodeIndex];
            const scene::RenderMaterial defaultMaterial;
            const auto& material = scene.materials().empty() ? defaultMaterial : scene.materials()[std::max(node.materialIndex, 0)];
            const float displacement = resources.displacedGeometry ? displacementBound(material) : 0.0f;
            const bool maskAlpha = material.alphaMode == "MASK" || material.alphaMode == "BLEND";
            const uint32_t firstTriangle = static_cast<uint32_t>(candidates.size()) * kStreamTrianglesPerCluster;
            if (node.visible) {
                ContentHash transform;
                transform.append(node.worldMatrix.a, sizeof(node.worldMatrix.a));
                ContentHash hash;
                hash.append(instance.primitiveIndex);
                hash.append(node.worldMatrix.a, sizeof(node.worldMatrix.a));
                const auto& keys = (*materialKeys)[static_cast<size_t>(std::max(node.materialIndex, 0))];
                hash.append(keys.material);
                if (stream->skinning.valid()) {
                    hash.append(stream->skinningRevision);
                }
                const auto& localBounds = asset.primitives()[instance.primitiveIndex].bounds;
                resources.states.push_back({.id = nodeIndex,
                    .bounds = transformedBounds(localBounds, node.worldMatrix),
                    .contentKey = hash.value,
                    .transformKey = transform.value,
                    .materialKey = keys.material,
                    .textureKey = keys.texture, .tessellationKey = keys.tessellation,
                    .displacementMaterialKey = keys.displacementMaterial,
                    .triangleFirst = firstTriangle});
                expandDisplacedBounds(resources.states.back().bounds, displacement);
                if (stream->skinning.valid() && stream->skinning.maxBoundsPadding > 0.0f) {
                    const float sx = length(float3(node.worldMatrix.a[0], node.worldMatrix.a[1], node.worldMatrix.a[2]));
                    const float sy = length(float3(node.worldMatrix.a[4], node.worldMatrix.a[5], node.worldMatrix.a[6]));
                    const float sz = length(float3(node.worldMatrix.a[8], node.worldMatrix.a[9], node.worldMatrix.a[10]));
                    const float worldScale = std::max({sx, sy, sz, 0.0f});
                    expandDisplacedBounds(resources.states.back().bounds, stream->skinning.maxBoundsPadding * worldScale);
                }
                resources.bounds.include(resources.states.back().bounds);
                if (settings.hierarchyHZB && !resources.displacedGeometry) {
                    scene::MeshletStreamBounds paddedLocal = localBounds;
                    if (paddedLocal.valid != 0u && stream->skinning.valid() && stream->skinning.maxBoundsPadding > 0.0f) {
                        for (uint32_t axis = 0u; axis < 3u; ++axis) {
                            paddedLocal.min[axis] -= stream->skinning.maxBoundsPadding;
                            paddedLocal.max[axis] += stream->skinning.maxBoundsPadding;
                        }
                    }
                    hierarchyStreamBounds.push_back(streamedCasterHierarchyBounds(resources.states.back().bounds,
                        paddedLocal, node.worldMatrix));
                }
            }
            // Each replacement cut is complete, including branches that
            // terminate early. The base path retains every terminal cluster.
            std::vector<std::array<uint32_t, 2>> terminalClusters;
            const ShadowCasterSelection* selection = selections.empty() ? nullptr : &selections[nodeIndex];
            if (!selection || !selection->replaceStream) {
                for (uint32_t groupIndex : asset.primitiveTerminalGroups(instance.primitiveIndex)) {
                    for (uint32_t cluster = 0; cluster < asset.groups()[groupIndex].clusterCount; ++cluster) {
                        terminalClusters.push_back({groupIndex, cluster});
                    }
                }
            }
            const auto& selected = selection && selection->replaceStream ? selection->streamClusters : terminalClusters;
            for (const auto& cluster : selected) {
                const auto& group = asset.groups()[cluster[0]];
                constexpr uint32_t requiredAttributes = scene::kMeshletStreamPayloadAttributeNormal |
                    scene::kMeshletStreamPayloadAttributeTexcoord0;
                if (displacement != 0 && (asset.pages()[group.pageIndex].attributeFlags & requiredAttributes) != requiredAttributes) {
                    log = "VSM displacement requires terminal pages with NORMAL and TEXCOORD_0 streams";
                    return makeError(Error::Unsupported);
                }
                const uint32_t expandedCount = displacement != 0 ? patchTriangleCount : 1;
                if (uint64_t(candidates.size()) + expandedCount > UINT32_MAX / kStreamTrianglesPerCluster) {
                    log = "VSM caster triangle capacity exceeds the GPU index range";
                    return makeError(Error::Unsupported);
                }
                for (uint32_t patchTriangle = 0; patchTriangle < expandedCount; ++patchTriangle) {
                    const uint32_t candidateAux = resources.displacedGeometry ? patchTriangle : (maskAlpha ? 1u : 0u);
                    candidates.push_back({instanceIndex, group.pageIndex, cluster[1], candidateAux});
                }
            }
            if (node.visible) {
                resources.states.back().triangleCount = static_cast<uint32_t>(candidates.size()) * kStreamTrianglesPerCluster - firstTriangle;
            }
        }
        // Register GPU-expanded Nanite Assembly base & part slots as VSM shadow casters.
        // Static rigid assemblies stay cached in VSM static pages; moving/skinned/wind
        // assemblies fold assemblyRevision into contentKey so VSM dynamically redraws them.
        // Voxel-backed Assemblies (with baked 4x4x4 voxel clusters) cast shadows via
        // StreamVoxelVSMRasterizer instead of expanding millions of leaf-card triangles.
        bool hasAnyVoxelBackedAssembly = false;
        if (stream->assembly.valid() && !stream->assembly.cpuShadowSlots.empty()) {
            constexpr uint32_t kVSMAssemblyCasterIdBase = 0x40000000u;
            constexpr uint32_t kVSMAssemblyVoxelCasterIdBase = 0x50000000u;
            const uint32_t staticInstanceCount = static_cast<uint32_t>(asset.instances().size());
            const bool voxelDefinitionsReady = stream->voxel.hasDefinitions() &&
                stream->assembly.assemblies != nullptr && stream->assembly.instances != nullptr &&
                stream->assembly.assemblyCount > 0u && stream->assembly.instanceCount > 0u;
            struct VoxelBackedAssemblyBounds {
                scene::Bounds bounds;
                bool visible = false;
                bool dynamic = false;
                bool present = false;
            };
            std::vector<VoxelBackedAssemblyBounds> voxelAssemblies;
            if (voxelDefinitionsReady) {
                voxelAssemblies.resize(stream->assembly.instanceCount);
            }
            const scene::RenderMaterial defaultMaterial;
            for (const StreamAssemblyShadowSlot& slot : stream->assembly.cpuShadowSlots) {
                if (voxelDefinitionsReady && slot.hasVoxelProxy &&
                    slot.assemblyInstanceIndex < voxelAssemblies.size()) {
                    hasAnyVoxelBackedAssembly = true;
                    auto& acc = voxelAssemblies[slot.assemblyInstanceIndex];
                    acc.present = true;
                    acc.visible = acc.visible || slot.visible;
                    acc.dynamic = acc.dynamic || slot.dynamic;
                    if (slot.visible) {
                        scene::Bounds sb;
                        sb.min = float3(slot.boundsMin[0], slot.boundsMin[1], slot.boundsMin[2]);
                        sb.max = float3(slot.boundsMax[0], slot.boundsMax[1], slot.boundsMax[2]);
                        sb.valid = true;
                        acc.bounds.include(sb);
                    }
                    continue;
                }
                if (slot.primitiveIndex >= asset.primitives().size()) { continue; }
                const uint32_t virtualInstanceIndex = staticInstanceCount + slot.slotIndex;
                const uint32_t resolvedMat = slot.materialIndex != METALLIC_STREAM_ASSEMBLY_INVALID_INDEX
                    ? slot.materialIndex
                    : asset.primitives()[slot.primitiveIndex].materialIndex;
                const size_t clampedMat = scene.materials().empty()
                    ? 0u
                    : std::min<size_t>(resolvedMat, scene.materials().size() - 1u);
                const auto& material = scene.materials().empty() ? defaultMaterial : scene.materials()[clampedMat];
                const float displacement = resources.displacedGeometry ? displacementBound(material) : 0.0f;
                const bool maskAlpha = material.alphaMode == "MASK" || material.alphaMode == "BLEND";
                const uint32_t firstTriangle = static_cast<uint32_t>(candidates.size()) * kStreamTrianglesPerCluster;
                if (slot.visible) {
                    scene::Bounds slotBounds;
                    slotBounds.min = float3(slot.boundsMin[0], slot.boundsMin[1], slot.boundsMin[2]);
                    slotBounds.max = float3(slot.boundsMax[0], slot.boundsMax[1], slot.boundsMax[2]);
                    slotBounds.valid = true;
                    expandDisplacedBounds(slotBounds, displacement);
                    const auto& keys = (*materialKeys)[clampedMat];
                    ContentHash transform;
                    transform.append(slotBounds.min);
                    transform.append(slotBounds.max);
                    if (slot.dynamic) {
                        transform.append(stream->assemblyRevision);
                        transform.append(stream->skinningRevision);
                    }
                    ContentHash hash;
                    hash.append(slot.primitiveIndex);
                    hash.append(slot.slotIndex);
                    hash.append(transform.value);
                    hash.append(keys.material);
                    resources.states.push_back({
                        .id = kVSMAssemblyCasterIdBase + slot.slotIndex,
                        .bounds = slotBounds,
                        .contentKey = hash.value,
                        .transformKey = transform.value,
                        .materialKey = keys.material,
                        .textureKey = keys.texture,
                        .tessellationKey = keys.tessellation,
                        .displacementMaterialKey = keys.displacementMaterial,
                        .triangleFirst = firstTriangle,
                    });
                    resources.bounds.include(slotBounds);
                    if (settings.hierarchyHZB && !resources.displacedGeometry) {
                        hierarchyStreamBounds.push_back(slotBounds);
                    }
                }
                for (uint32_t groupIndex : asset.primitiveTerminalGroups(slot.primitiveIndex)) {
                    const auto& group = asset.groups()[groupIndex];
                    const uint32_t expandedCount = displacement != 0 ? patchTriangleCount : 1u;
                    for (uint32_t cluster = 0u; cluster < group.clusterCount; ++cluster) {
                        if (uint64_t(candidates.size()) + expandedCount > UINT32_MAX / kStreamTrianglesPerCluster) {
                            log = "VSM assembly caster triangle capacity exceeds GPU index range";
                            return makeError(Error::Unsupported);
                        }
                        for (uint32_t patchTriangle = 0u; patchTriangle < expandedCount; ++patchTriangle) {
                            const uint32_t candidateAux = resources.displacedGeometry ? patchTriangle : (maskAlpha ? 1u : 0u);
                            candidates.push_back({virtualInstanceIndex, group.pageIndex, cluster, candidateAux});
                        }
                    }
                }
                if (slot.visible) {
                    resources.states.back().triangleCount =
                        static_cast<uint32_t>(candidates.size()) * kStreamTrianglesPerCluster - firstTriangle;
                }
            }
            if (hasAnyVoxelBackedAssembly) {
                for (uint32_t asmInstIdx = 0u; asmInstIdx < voxelAssemblies.size(); ++asmInstIdx) {
                    const auto& acc = voxelAssemblies[asmInstIdx];
                    if (!acc.present || !acc.visible || !acc.bounds.valid) { continue; }
                    ContentHash transform;
                    transform.append(acc.bounds.min);
                    transform.append(acc.bounds.max);
                    if (acc.dynamic) {
                        transform.append(stream->assemblyRevision);
                        transform.append(stream->skinningRevision);
                    }
                    ContentHash hash;
                    hash.append(asmInstIdx);
                    hash.append(transform.value);
                    hash.append(stream->voxelRevision);
                    resources.states.push_back({
                        .id = kVSMAssemblyVoxelCasterIdBase + asmInstIdx,
                        .bounds = acc.bounds,
                        .contentKey = hash.value,
                        .transformKey = transform.value,
                        .materialKey = 0u,
                        .textureKey = 0u,
                        .tessellationKey = 0u,
                        .displacementMaterialKey = 0u,
                        .triangleFirst = 0u,
                        .triangleCount = 0u,
                    });
                    resources.bounds.include(acc.bounds);
                    if (settings.hierarchyHZB && !resources.displacedGeometry) {
                        hierarchyStreamBounds.push_back(acc.bounds);
                    }
                }
            }
        }
        if (auto result = stream->owner->cmdPrepareShadowGeometry(commands); !result) {
            return std::unexpected(result.error());
        }
        parameters.streamed = 1;
        parameters.triangleCapacity = static_cast<uint32_t>(candidates.size()) * kStreamTrianglesPerCluster;
        parameters.pageWordCount = stream->pageBufferBytes / sizeof(uint32_t);
        auto candidateIndex = upload(device, **registry, *owner, resources.leases,
            candidates.data(), candidates.size() * sizeof(candidates[0]), sizeof(candidates[0]));
        if (!candidateIndex) { return std::unexpected(candidateIndex.error()); }
        Buffer* candidateBufferPtr = owner->buffers.back().get();
        parameters.candidates = *candidateIndex;
        const uint32_t assetPageCount = stream->asset->pageCount();
        auto observedPages = std::make_shared<std::vector<uint8_t>>(assetPageCount, 0u);
        for (const auto& candidate : candidates) {
            if (candidate[1] < assetPageCount) { (*observedPages)[candidate[1]] = 1u; }
        }
        resources.observedStreamPages = std::move(observedPages);
        if (settings.adaptivePatchShadows && resources.displacedGeometry &&
            tessellationBufferPtr != nullptr && !candidates.empty()) {
            resources.adaptivePatchCasters = VirtualShadowMapAdaptivePatchCasters{
                .candidates = candidateBufferPtr,
                .instances = stream->instanceBuffer,
                .pages = stream->pageBuffer,
                .pageTable = stream->pageTableBuffer,
                .tessellation = tessellationBufferPtr,
                .skinning = stream->skinning,
                .candidateCount = static_cast<uint32_t>(candidates.size()),
                .pageWordCount = parameters.pageWordCount,
                .maxSplitDepth = std::clamp(settings.adaptiveShadowMaxSplitDepth, 0u, 5u),
                .maxFactor = settings.tessellationFactor,
                .targetShadowTexels = std::clamp(settings.adaptiveShadowTexels, 1.0f, 64.0f),
            };
        }
        Buffer* buffers[] = {stream->instanceBuffer, stream->pageBuffer, stream->pageTableBuffer};
        uint32_t* indices[] = {&parameters.instances, &parameters.pages, &parameters.pageTable};
        for (size_t i = 0; i < std::size(buffers); ++i) {
            auto lease = (*registry)->storageBuffer(*buffers[i]);
            if (!lease) { return std::unexpected(lease.error()); }
            *indices[i] = lease->shaderIndex();
            resources.leases.push_back(*lease);
        }
        if (stream->skinning.valid()) {
            Buffer* skinBuffers[] = {
                stream->skinning.instances, stream->skinning.bones,
                stream->skinning.weights, stream->skinning.pageTable};
            uint32_t* skinIndices[] = {
                &parameters.skinInstances, &parameters.skinBones,
                &parameters.skinWeights, &parameters.skinPageTable};
            for (size_t i = 0; i < std::size(skinBuffers); ++i) {
                if (skinBuffers[i] == nullptr) { continue; }
                auto lease = (*registry)->storageBuffer(*skinBuffers[i]);
                if (!lease) { return std::unexpected(lease.error()); }
                *skinIndices[i] = lease->shaderIndex();
                resources.leases.push_back(*lease);
            }
        }
        // Scene::refreshTransforms maintains complete bounds after node/mount
        // edits, independently of the producer's camera-visible geometry cut.
        resources.streamed = true;
        resources.dependencyKey = stream->geometryRevision;
        if (stream->skinning.valid()) {
            ContentHash skinDep;
            skinDep.append(resources.dependencyKey);
            skinDep.append(stream->skinningRevision);
            resources.dependencyKey = skinDep.value;
        }
        if (stream->assembly.valid()) {
            ContentHash asmDep;
            asmDep.append(resources.dependencyKey);
            asmDep.append(stream->assemblyRevision);
            asmDep.append(stream->assembly.slotCount);
            resources.dependencyKey = asmDep.value;
        }
        if (stream->voxel.hasDefinitions()) {
            const bool hasStaticVoxels = stream->voxel.valid();
            const bool hasAssemblyVoxels = hasAnyVoxelBackedAssembly && stream->assembly.valid() &&
                stream->assembly.assemblies != nullptr && stream->assembly.instances != nullptr &&
                stream->assembly.assemblyCount > 0u && stream->assembly.instanceCount > 0u;
            const bool hasDynamicVoxels = !hasAssemblyVoxels && stream->assembly.valid() &&
                stream->voxelDynamicInstancesBuffer != nullptr &&
                stream->voxelStatsBuffer != nullptr;
            if (hasStaticVoxels || hasAssemblyVoxels || hasDynamicVoxels) {
                resources.voxelCasters = VirtualShadowMapVoxelCasters{
                    .clusters = stream->voxel.clusters,
                    .bricks = stream->voxel.bricks,
                    .instances = hasStaticVoxels ? stream->voxel.instances : nullptr,
                    .dynamicInstances = hasDynamicVoxels ? stream->voxelDynamicInstancesBuffer : nullptr,
                    .stats = hasDynamicVoxels ? stream->voxelStatsBuffer : nullptr,
                    .assemblies = hasAssemblyVoxels ? stream->assembly.assemblies : nullptr,
                    .assemblyInstances = hasAssemblyVoxels ? stream->assembly.instances : nullptr,
                    .clusterCount = stream->voxel.clusterCount,
                    .brickCount = stream->voxel.brickCount,
                    .staticInstanceCount = hasStaticVoxels ? stream->voxel.instanceCount : 0u,
                    .dynamicInstanceCapacity = hasDynamicVoxels
                        ? static_cast<uint32_t>(stream->voxelDynamicInstancesBuffer->desc().size / sizeof(StreamVoxelInstance))
                        : 0u,
                    .assemblyCount = hasAssemblyVoxels ? stream->assembly.assemblyCount : 0u,
                    .assemblyInstanceCount = hasAssemblyVoxels ? stream->assembly.instanceCount : 0u,
                    .hasAssemblyProxies = hasDynamicVoxels,
                    .revision = stream->voxelRevision,
                };
                for (Buffer* vBuf : {resources.voxelCasters.clusters, resources.voxelCasters.bricks,
                         resources.voxelCasters.instances, resources.voxelCasters.dynamicInstances,
                         resources.voxelCasters.stats, resources.voxelCasters.assemblies,
                         resources.voxelCasters.assemblyInstances}) {
                    if (vBuf != nullptr) {
                        if (auto r = commands.retainResource(vBuf->retainAllocation()); !r) {
                            return std::unexpected(r.error());
                        }
                    }
                }
                ContentHash voxDep;
                voxDep.append(resources.dependencyKey);
                voxDep.append(stream->voxelRevision);
                voxDep.append(stream->voxel.instanceCount);
                voxDep.append(stream->voxel.brickCount);
                resources.dependencyKey = voxDep.value;
                if (stream->voxel.boundsValid) {
                    scene::Bounds voxBounds;
                    voxBounds.min = float3(stream->voxel.boundsMin[0], stream->voxel.boundsMin[1], stream->voxel.boundsMin[2]);
                    voxBounds.max = float3(stream->voxel.boundsMax[0], stream->voxel.boundsMax[1], stream->voxel.boundsMax[2]);
                    voxBounds.valid = true;
                    resources.bounds.include(voxBounds);
                    ContentHash voxStateHash;
                    voxStateHash.append(stream->voxelRevision);
                    voxStateHash.append(voxBounds.min);
                    voxStateHash.append(voxBounds.max);
                    constexpr uint32_t kVSMVoxelCasterId = 0x60000000u;
                    resources.states.push_back({
                        .id = kVSMVoxelCasterId,
                        .bounds = voxBounds,
                        .contentKey = voxStateHash.value,
                        .transformKey = voxStateHash.value,
                        .materialKey = 0u,
                        .textureKey = 0u,
                        .tessellationKey = 0u,
                        .displacementMaterialKey = 0u,
                        .triangleFirst = 0u,
                        .triangleCount = 0u,
                    });
                    if (settings.hierarchyHZB && !resources.displacedGeometry) {
                        hierarchyStreamBounds.push_back(voxBounds);
                    }
                }
            }
        }
        resources.geometryRevision = stream->geometryRevision;
        std::ranges::sort(resources.states, {}, &VirtualShadowMapCasterState::id);
    } else {
        std::vector<VirtualShadowMapPrototypeTriangle> triangles;
        std::vector<std::array<float, 4>> normals;
        std::vector<std::array<uint32_t, 2>> candidates;
        std::vector<scene::Bounds> clusterBounds;
        if (auto result = gatherResidentTriangles(scene, *materialKeys, triangles, normals, candidates,
            clusterBounds, patchTriangleCount, resources, log, selections); !result) {
            return std::unexpected(result.error());
        }
        auto triangleIndex = upload(device, **registry, *owner, resources.leases,
            triangles.data(), triangles.size() * sizeof(triangles[0]), sizeof(triangles[0]));
        if (!triangleIndex) { return std::unexpected(triangleIndex.error()); }
        parameters.triangles = *triangleIndex;
        parameters.triangleCapacity = static_cast<uint32_t>(triangles.size());
        if (resources.displacedGeometry) {
            auto normalIndex = upload(device, **registry, *owner, resources.leases,
                normals.data(), normals.size() * sizeof(normals[0]), sizeof(normals[0]));
            if (!normalIndex) { return std::unexpected(normalIndex.error()); }
            parameters.normals = *normalIndex;
            auto candidateIndex = upload(device, **registry, *owner, resources.leases,
                candidates.data(), candidates.size() * sizeof(candidates[0]), sizeof(candidates[0]));
            if (!candidateIndex) { return std::unexpected(candidateIndex.error()); }
            parameters.candidates = *candidateIndex;
            parameters.triangleCapacity = static_cast<uint32_t>(candidates.size());
        }
        std::vector<CasterClusterBounds> packedBounds;
        packedBounds.reserve(clusterBounds.size());
        for (const auto& bounds : clusterBounds) {
            packedBounds.push_back({{bounds.min.x, bounds.min.y, bounds.min.z, 0},
                {bounds.max.x, bounds.max.y, bounds.max.z, 0}});
        }
        auto boundsIndex = upload(device, **registry, *owner, resources.leases,
            packedBounds.data(), packedBounds.size() * sizeof(packedBounds[0]), sizeof(packedBounds[0]));
        if (!boundsIndex) { return std::unexpected(boundsIndex.error()); }
        parameters.residentClusterBounds = *boundsIndex;
    }
    ContentHash tessellation;
    // Match the existing dependency key: textured publications include the
    // tessellation mode even when no material currently displaces geometry.
    const bool tessellationDependency = settings.tessellationEnabled &&
        (settings.texturePublicationRevision != 0 || resources.displacedGeometry);
    tessellation.append(tessellationDependency);
    if (resources.displacedGeometry) {
        tessellation.append(settings.tessellationFactor);
        tessellation.append(settings.subdivisionDepth);
        tessellation.append(settings.adaptivePatchShadows);
        if (settings.adaptivePatchShadows) {
            tessellation.append(settings.adaptiveShadowMaxSplitDepth);
            tessellation.append(settings.adaptiveShadowTexels);
        }
    }
    resources.tessellationKey = scoped ? 0 : tessellation.value;
    if (!scoped && (settings.texturePublicationRevision != 0 || resources.displacedGeometry)) {
        ContentHash dependency;
        dependency.append(resources.dependencyKey);
        dependency.append(settings.texturePublicationRevision);
        dependency.append(settings.tessellationEnabled);
        if (resources.displacedGeometry) {
            dependency.append(settings.tessellationFactor);
            dependency.append(settings.subdivisionDepth);
            dependency.append(settings.adaptivePatchShadows);
            if (settings.adaptivePatchShadows) {
                dependency.append(settings.adaptiveShadowMaxSplitDepth);
                dependency.append(settings.adaptiveShadowTexels);
            }
        }
        resources.dependencyKey = dependency.value;
    }
    if ((settings.instanceBuild || settings.hierarchyHZB) && !resources.states.empty()) {
        struct InstanceRange {
            std::array<float, 3> minimum;
            uint32_t first;
            std::array<float, 3> maximum;
            uint32_t count;
        };
        static_assert(sizeof(InstanceRange) == 32);
        std::vector<InstanceRange> instances;
        instances.reserve(resources.states.size());
        for (const auto& state : resources.states) {
            const auto& b = state.bounds;
            instances.push_back({{b.valid ? b.min.x : 1.f, b.min.y, b.min.z}, state.triangleFirst,
                {b.valid ? b.max.x : 0.f, b.max.y, b.max.z}, state.triangleCount});
        }
        auto index = upload(device, **registry, *owner, resources.leases, instances.data(),
            instances.size() * sizeof(InstanceRange), sizeof(InstanceRange));
        if (!index) { return std::unexpected(index.error()); }
        resources.instanceTable = *index;
    }
    if (settings.hierarchyHZB && !resources.displacedGeometry) {
        const auto nodes = buildCasterHierarchy(resources.states, hierarchyStreamBounds);
        if (!nodes.empty()) {
            auto index = upload(device, **registry, *owner, resources.leases,
                nodes.data(), nodes.size() * sizeof(nodes[0]), sizeof(nodes[0]));
            if (!index) { return std::unexpected(index.error()); }
            resources.hierarchyNodes = *index;
            resources.hierarchyRootCount = uint32_t(nodes.size()) / kVSMHierarchyHZBTreeStride;
        }
    }
    owner->parameters = parameters;
    auto parameterIndex = upload(device, **registry, *owner, resources.leases,
        &parameters, sizeof(parameters), sizeof(parameters));
    if (!parameterIndex) { return std::unexpected(parameterIndex.error()); }
    resources.parameters = owner->buffers.back().get();
    resources.triangleCapacity = parameters.triangleCapacity;
    resources.lodMetadata = lodMetadata ? std::move(lodMetadata) : makeLODMetadataCache(scene, stream);
    if (auto result = commands.retainResource(owner); !result) { return std::unexpected(result.error()); }
    for (const auto& lease : resources.leases) {
        if (auto result = (*registry)->retain(commands, lease); !result) { return std::unexpected(result.error()); }
    }
    return resources;
}

Result<VirtualShadowMapCasterResources> prepareVirtualShadowMapCasters(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, std::string& log,
    const VirtualShadowMapCasterSettings& settings)
{
    return prepareCasterGeometry(device, commands, scene, stream, log, settings);
}

static Result<VirtualShadowMapCasterResources> selectShadowLOD(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
    const VirtualShadowMapCasterSettings& settings,
    std::span<const VirtualShadowMapLODProjection> projections, float maxErrorTexels, std::string& log,
    float maxWorldError, const VirtualShadowMapCasterResources* previous)
{
    if (!std::isfinite(maxErrorTexels) || maxErrorTexels < 0 || !std::isfinite(maxWorldError) || maxWorldError < 0) {
        log = "VSM shadow LOD errors must be finite and nonnegative";
        return makeError(Error::InvalidArgument);
    }
    if (stream) {
        // Register this recording before requests can schedule any eviction;
        // the selected pool ranges remain alive through GPU completion.
        if (auto prepared = stream->owner->cmdPrepareShadowGeometry(commands); !prepared) {
            return std::unexpected(prepared.error());
        }
    }
    // Base preparation owns the scene/stream validation and metadata identity.
    // Allocate primitive slots only when this snapshot first consumes LOD.
    if (base.lodMetadata->primitives.empty()) {
        base.lodMetadata->primitives.resize(stream ? stream->asset->primitives().size() : scene.renderPrimitives().size());
    }
    std::vector<ShadowCasterSelection> selections(scene.renderNodes().size());
    VirtualShadowMapShadowLODDiagnostics diagnostics;
    std::vector<uint32_t> pages;
    bool replacement = false;
    const auto addSelected = [&](uint32_t node, uint32_t group, uint32_t cluster, uint32_t level) {
        diagnostics.selectedClusterIDs.push_back({node, group, cluster});
        ++diagnostics.selectedClusters;
        diagnostics.selectedLevels.resize(std::max<size_t>(diagnostics.selectedLevels.size(), size_t(level) + 1));
        ++diagnostics.selectedLevels[level];
    };
    const auto select = [&](const VirtualShadowMapLODHierarchy& hierarchy,
        const std::vector<uint8_t>& drawable, const auto& node) {
        GPUSceneGPUInstanceRecord instance;
        std::copy_n(node.worldMatrix.a, 16, instance.worldMatrix.begin());
        instance.identity[3] = GPUSceneGPUInstanceVisible;
        auto selected = selectVirtualShadowMapLOD(hierarchy, drawable, instance, projections, maxErrorTexels, maxWorldError);
        diagnostics.metricGroups += selected.metricGroups;
        diagnostics.hierarchyNodes += selected.hierarchyNodes;
        diagnostics.prunedGroups += selected.prunedGroups;
        diagnostics.topologyGroups += selected.topologyGroups;
        return std::move(selected.cut);
    };
    if (stream) {
        const auto& asset = *stream->asset;
        for (uint32_t instanceIndex = 0; instanceIndex < asset.instances().size(); ++instanceIndex) {
            if (!stream->publishedRegionInstances.empty() && !stream->publishedRegionInstances[instanceIndex]) {
                continue;
            }
            const auto& sourceInstance = asset.instances()[instanceIndex];
            if ((sourceInstance.visible & scene::kMeshletStreamInstanceAssemblyOwned) != 0u) {
                continue;
            }
            const auto& primitive = asset.primitives()[sourceInstance.primitiveIndex];
            const uint32_t nodeIndex = stream->runtimeRenderNodeIndices[instanceIndex];
            const auto& node = scene.renderNodes()[nodeIndex];
            if (!node.visible) { continue; }
            auto& selection = selections[nodeIndex];
            const scene::RenderMaterial defaultMaterial;
            const auto& material = scene.materials().empty() ? defaultMaterial : scene.materials()[std::max(node.materialIndex, 0)];
            if (material.alphaMode == "MASK" || material.alphaMode == "BLEND" || displacementBound(material) != 0) {
                ++diagnostics.protectedCasters;
                for (const uint32_t globalGroup : asset.primitiveTerminalGroups(sourceInstance.primitiveIndex)) {
                    const auto& group = asset.groups()[globalGroup];
                    pages.push_back(group.pageIndex);
                    for (uint32_t cluster = 0; cluster < group.clusterCount; ++cluster) {
                        addSelected(nodeIndex, globalGroup - primitive.groupOffset, cluster, group.lodLevel);
                    }
                }
                continue;
            }
            auto& metadata = base.lodMetadata->primitives[sourceInstance.primitiveIndex];
            if (!metadata) {
                std::vector<MeshletLODGroupRecord> groups;
                std::vector<MeshletLODGroupRange> ranges;
                std::vector<uint32_t> refined;
                for (uint32_t local = 0; local < primitive.groupCount; ++local) {
                    const auto& source = asset.groups()[primitive.groupOffset + local];
                    MeshletLODGroupRecord group;
                    std::copy_n(source.boundsCenterRadius, 4, group.sphere.begin());
                    group.error = source.maxQuadricError;
                    group.level = source.lodLevel;
                    group.flags = source.flags;
                    groups.push_back(group);
                    ranges.push_back({static_cast<uint32_t>(refined.size()), source.clusterCount});
                    for (uint32_t cluster = 0; cluster < source.clusterCount; ++cluster) {
                        const uint32_t child = asset.refinedGroups()[source.clusterRefinedOffset + cluster];
                        refined.push_back(child == UINT32_MAX ? child : child - primitive.groupOffset);
                    }
                }
                auto built = std::make_unique<VirtualShadowMapLODHierarchy>();
                if (!buildVirtualShadowMapLODHierarchy(groups, ranges, refined, *built, log)) {
                    log = "VSM shadow LOD stream metadata: " + log;
                    return makeError(Error::InvalidArgument);
                }
                metadata = std::move(built);
                ++diagnostics.metadataBuilds;
            } else {
                ++diagnostics.metadataCacheHits;
            }
            std::vector<uint8_t> drawable;
            drawable.reserve(primitive.groupCount);
            for (uint32_t group = 0; group < primitive.groupCount; ++group) {
                drawable.push_back(stream->owner->residency().pageResident(asset.groups()[primitive.groupOffset + group].pageIndex) ? 1u : 0u);
            }
            const auto cut = select(*metadata, drawable, node);
            if (!cut.valid) {
                log = "VSM shadow LOD stream cut: " + cut.reason;
                return makeError(Error::InvalidArgument);
            }
            diagnostics.testedGroups += cut.testedGroups;
            diagnostics.fallbackCasters += cut.requestedGroups.empty() ? 0u : 1u;
            for (uint32_t group : cut.requestedGroups) { pages.push_back(asset.groups()[primitive.groupOffset + group].pageIndex); }
            ContentHash hash;
            bool terminalOnly = true;
            // Selector output is sorted in immutable cluster order, matching
            // the original group-major packing and persistent cut identity.
            for (const uint32_t clusterIndex : cut.selectedClusters) {
                const uint32_t group = metadata->clusterGroups[clusterIndex];
                const uint32_t cluster = clusterIndex - metadata->ranges[group].clusterOffset;
                selection.streamClusters.push_back({primitive.groupOffset + group, cluster});
                pages.push_back(asset.groups()[primitive.groupOffset + group].pageIndex);
                addSelected(nodeIndex, group, cluster, metadata->groups[group].level);
                hash.append(group);
                hash.append(cluster);
                terminalOnly &= (metadata->groups[group].flags & kMeshletLODTerminalGroup) != 0;
            }
            // An unrefined complete terminal cut is the original producer ABI.
            selection.replaceStream = !terminalOnly;
            selection.lodKey = terminalOnly ? 0 : hash.value;
            replacement |= selection.replaceStream;
        }
        std::ranges::sort(pages);
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        const auto requests = stream->owner->requestShadowPages(pages);
        diagnostics.requestedPages = requests.requestedPages;
        diagnostics.blockedPages = requests.blockedPages;
    } else {
        for (const auto& state : base.states) {
            const uint32_t nodeIndex = static_cast<uint32_t>(state.id);
            const auto& node = scene.renderNodes()[nodeIndex];
            const auto& primitive = scene.renderPrimitives()[node.renderPrimitiveIndex];
            const scene::RenderMaterial defaultMaterial;
            const auto& material = scene.materials().empty() ? defaultMaterial : scene.materials()[std::max(node.materialIndex, 0)];
            if (material.alphaMode == "MASK" || material.alphaMode == "BLEND" || displacementBound(material) != 0) {
                ++diagnostics.protectedCasters;
                continue;
            }
            if (primitive.meshletLodGroups.empty() || primitive.meshletLodClusters.empty()) {
                ++diagnostics.fallbackCasters;
                continue;
            }
            auto& metadata = base.lodMetadata->primitives[node.renderPrimitiveIndex];
            if (!metadata) {
                std::vector<MeshletLODGroupRecord> groups;
                if (!buildMeshletLodMetadata(primitive, groups, log)) {
                    log = "VSM shadow LOD resident metadata: " + log;
                    return makeError(Error::InvalidArgument);
                }
                std::vector<MeshletLODGroupRange> ranges;
                std::vector<uint32_t> refined;
                for (const auto& group : primitive.meshletLodGroups) { ranges.push_back({group.clusterOffset, group.clusterCount}); }
                for (const auto& cluster : primitive.meshletLodClusters) {
                    refined.push_back(cluster.refinedGroupIndex < 0 ? UINT32_MAX : uint32_t(cluster.refinedGroupIndex));
                }
                auto built = std::make_unique<VirtualShadowMapLODHierarchy>();
                if (!buildVirtualShadowMapLODHierarchy(groups, ranges, refined, *built, log)) {
                    log = "VSM shadow LOD resident hierarchy: " + log;
                    return makeError(Error::InvalidArgument);
                }
                metadata = std::move(built);
                ++diagnostics.metadataBuilds;
            } else {
                ++diagnostics.metadataCacheHits;
            }
            const std::vector<uint8_t> drawable(metadata->groups.size(), 1);
            auto cut = select(*metadata, drawable, node);
            if (!cut.valid) {
                log = "VSM shadow LOD resident cut: " + cut.reason;
                return makeError(Error::InvalidArgument);
            }
            diagnostics.testedGroups += cut.testedGroups;
            auto& selection = selections[nodeIndex];
            ContentHash hash;
            bool finest = true;
            for (const uint32_t clusterIndex : cut.selectedClusters) {
                const auto& cluster = primitive.meshletLodClusters[clusterIndex];
                addSelected(nodeIndex, uint32_t(cluster.lodGroupIndex), cluster.lodGroupChildIndex, cluster.lodLevel);
                finest &= cluster.lodLevel == 0;
                hash.append(clusterIndex);
            }
            // Preserve authored triangle ordering for exact finest/base A/Bs.
            selection.replaceResident = !finest && maxErrorTexels != 0;
            if (selection.replaceResident) {
                selection.residentClusters = std::move(cut.selectedClusters);
            }
            selection.lodKey = selection.replaceResident ? hash.value : 0;
            replacement |= selection.replaceResident;
        }
    }
    // The cache supplies a previous geometry only for the exact same immutable
    // resident base. Ordered node/group/cluster identities uniquely name the cut.
    const bool sameGeometry = replacement && previous && previous->owner != base.owner &&
        diagnostics.selectedClusterIDs == previous->shadowLOD.selectedClusterIDs;
    auto result = sameGeometry ? Result<VirtualShadowMapCasterResources>(*previous) :
        replacement ? prepareCasterGeometry(device, commands, scene, stream, log, settings, selections, base.lodMetadata) :
        Result<VirtualShadowMapCasterResources>(base);
    if (!result) { return std::unexpected(result.error()); }
    if (!replacement || sameGeometry) {
        auto registry = ResourceRegistry::forDevice(device);
        if (!registry) { return std::unexpected(registry.error()); }
        if (auto retained = commands.retainResource(result->owner); !retained) { return std::unexpected(retained.error()); }
        for (const auto& lease : result->leases) {
            if (auto retained = (*registry)->retain(commands, lease); !retained) { return std::unexpected(retained.error()); }
        }
    }
    // These identities and bounds describe the full authored scene, never the
    // selected approximation. Only the contiguous slot ranges follow the cut.
    result->lodMetadata = base.lodMetadata;
    result->bounds = base.bounds;
    result->dependencyKey = base.dependencyKey;
    result->geometryRevision = base.geometryRevision;
    result->texturePublicationRevision = base.texturePublicationRevision;
    result->tessellationKey = base.tessellationKey;
    result->adaptivePatchCasters = base.adaptivePatchCasters;
    for (auto& state : result->states) {
        const auto source = std::ranges::lower_bound(base.states, state.id, {}, &VirtualShadowMapCasterState::id);
        const uint32_t first = state.triangleFirst, count = state.triangleCount;
        state = *source;
        state.triangleFirst = first;
        state.triangleCount = count;
        state.lodKey = selections[state.id].lodKey;
    }
    diagnostics.selectedTriangleSlots = result->triangleCapacity;
    result->shadowLOD = std::move(diagnostics);
    return result;
}

Result<VirtualShadowMapCasterResources> prepareVirtualShadowMapShadowLOD(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
    const VirtualShadowMapCasterSettings& settings,
    std::span<const VirtualShadowMapLODProjection> projections, float maxErrorTexels, std::string& log,
    float maxWorldError)
{
    return selectShadowLOD(device, commands, scene, stream, base, settings, projections, maxErrorTexels, log,
        maxWorldError, nullptr);
}

static Result<VirtualShadowMapCasterResources> buildGPUShadowLOD(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
    const VirtualShadowMapCasterSettings& settings, std::string& log, CPUProfileRecorder* profiler)
{
    CPUProfileScope phase(profiler, "VSM LOD prepare all candidates");
    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return std::unexpected(registry.error()); }
    auto& metadata = base.lodMetadata->primitives;
    if (metadata.empty()) {
        metadata.resize(stream ? stream->asset->primitives().size() : scene.renderPrimitives().size());
    }
    std::vector<uint32_t> streamInstances(scene.renderNodes().size(), UINT32_MAX);
    if (stream) {
        for (uint32_t instance = 0; instance < stream->asset->instances().size(); ++instance) {
            streamInstances[stream->runtimeRenderNodeIndices[instance]] = instance;
        }
    }
    std::vector<ShadowCasterSelection> selections(scene.renderNodes().size());
    std::vector<const VirtualShadowMapLODHierarchy*> hierarchies;
    std::vector<bool> protectedCasters;
    VirtualShadowMapShadowLODDiagnostics diagnostics;
    for (const auto& state : base.states) {
        if (state.id >= scene.renderNodes().size()) {
            protectedCasters.push_back(true);
            ++diagnostics.protectedCasters;
            hierarchies.push_back(nullptr);
            continue;
        }
        const auto& node = scene.renderNodes()[state.id];
        const scene::RenderMaterial defaultMaterial;
        const auto& material = scene.materials().empty() ? defaultMaterial : scene.materials()[std::max(node.materialIndex, 0)];
        const bool protectedCaster = (!settings.shadowLODAllowMask && material.alphaMode == "MASK") ||
            material.alphaMode == "BLEND" || displacementBound(material) != 0;
        protectedCasters.push_back(protectedCaster);
        if (protectedCaster) {
            ++diagnostics.protectedCasters;
            hierarchies.push_back(nullptr);
            continue;
        }
        const uint32_t primitiveIndex = stream ? stream->asset->instances()[streamInstances[state.id]].primitiveIndex :
            uint32_t(node.renderPrimitiveIndex);
        if (!stream && (scene.renderPrimitives()[primitiveIndex].meshletLodGroups.empty() ||
            scene.renderPrimitives()[primitiveIndex].meshletLodClusters.empty())) {
            ++diagnostics.fallbackCasters;
            hierarchies.push_back(nullptr);
            continue;
        }
        if (!metadata[primitiveIndex]) {
            std::vector<MeshletLODGroupRecord> groups;
            std::vector<MeshletLODGroupRange> ranges;
            std::vector<uint32_t> refined;
            if (stream) {
                const auto& asset = *stream->asset;
                const auto& primitive = asset.primitives()[primitiveIndex];
                for (uint32_t local = 0; local < primitive.groupCount; ++local) {
                    const auto& source = asset.groups()[primitive.groupOffset + local];
                    MeshletLODGroupRecord group;
                    std::copy_n(source.boundsCenterRadius, 4, group.sphere.begin());
                    group.error = source.maxQuadricError; group.level = source.lodLevel; group.flags = source.flags;
                    groups.push_back(group);
                    ranges.push_back({uint32_t(refined.size()), source.clusterCount});
                    for (uint32_t cluster = 0; cluster < source.clusterCount; ++cluster) {
                        const uint32_t child = asset.refinedGroups()[source.clusterRefinedOffset + cluster];
                        refined.push_back(child == UINT32_MAX ? child : child - primitive.groupOffset);
                    }
                }
            } else {
                const auto& primitive = scene.renderPrimitives()[primitiveIndex];
                if (!buildMeshletLodMetadata(primitive, groups, log)) { return makeError(Error::InvalidArgument); }
                for (const auto& group : primitive.meshletLodGroups) { ranges.push_back({group.clusterOffset, group.clusterCount}); }
                for (const auto& cluster : primitive.meshletLodClusters) {
                    refined.push_back(cluster.refinedGroupIndex < 0 ? UINT32_MAX : uint32_t(cluster.refinedGroupIndex));
                }
            }
            auto hierarchy = std::make_unique<VirtualShadowMapLODHierarchy>();
            if (!buildVirtualShadowMapLODHierarchy(groups, ranges, refined, *hierarchy, log)) {
                return makeError(Error::InvalidArgument);
            }
            metadata[primitiveIndex] = std::move(hierarchy);
            ++diagnostics.metadataBuilds;
        } else { ++diagnostics.metadataCacheHits; }
        const auto& hierarchy = *metadata[primitiveIndex];
        hierarchies.push_back(&hierarchy);
        auto& selection = selections[state.id];
        if (stream) {
            selection.replaceStream = true;
            const auto& primitive = stream->asset->primitives()[primitiveIndex];
            for (uint32_t group = 0; group < hierarchy.groups.size(); ++group) {
                for (uint32_t cluster = 0; cluster < hierarchy.ranges[group].clusterCount; ++cluster) {
                    selection.streamClusters.push_back({primitive.groupOffset + group, cluster});
                }
            }
        } else {
            selection.replaceResident = selection.includeBase = true;
            selection.residentClusters.resize(hierarchy.clusterGroups.size());
            for (uint32_t cluster = 0; cluster < selection.residentClusters.size(); ++cluster) {
                selection.residentClusters[cluster] = cluster;
            }
        }
    }
    phase.next("VSM LOD prepare caster geometry");
    auto result = prepareCasterGeometry(device, commands, scene, stream, log, settings, selections, base.lodMetadata);
    if (!result) { return std::unexpected(result.error()); }
    result->bounds = base.bounds;
    result->dependencyKey = base.dependencyKey;
    result->geometryRevision = base.geometryRevision;
    result->texturePublicationRevision = base.texturePublicationRevision;
    result->tessellationKey = base.tessellationKey;
    result->adaptivePatchCasters = base.adaptivePatchCasters;
    phase.next("VSM LOD flatten hierarchy");
    auto owner = std::make_shared<CasterUploads>();
    owner->sourceOwner = result->owner;
    auto gpu = std::make_shared<VirtualShadowMapGPUHierarchy>();
    gpu->owner = owner;
    auto& context = gpu->context;
    context.pageTable = context.pageRequests = context.groupStates = context.selected = context.previous = UINT32_MAX;
    context.changed = context.statistics = UINT32_MAX;
    const uint32_t triangleClusterShift = stream ? kVSMLODStreamClusterShift : 0u;
    context.triangleClusterShift = triangleClusterShift;
    std::vector<VirtualShadowMapLODGroupGPU> groups;
    std::vector<VirtualShadowMapLODNodeGPU> nodes;
    std::vector<VirtualShadowMapLODClusterGPU> clusters;
    std::vector<VirtualShadowMapLODInstanceGPU> instances;
    std::vector<uint32_t> parents, metrics;
    // Every streamed candidate owns 128 padded slots, including protected
    // casters and unused slots belonging to hidden instances.
    assert(!stream || result->triangleCapacity % kStreamTrianglesPerCluster == 0);
    std::vector<uint32_t> triangleClusters(result->triangleCapacity >> triangleClusterShift, UINT32_MAX);
    ContentHash layout;
    layout.append(triangleClusterShift);
    std::vector<uint32_t> dynamicOrder;
    std::vector<uint32_t> constantBaseOrder;
    dynamicOrder.reserve(result->states.size());
    for (uint32_t instanceIndex = 0; instanceIndex < result->states.size(); ++instanceIndex) {
        auto& state = result->states[instanceIndex];
        assert(state.id == base.states[instanceIndex].id);
        const uint32_t triangleFirst = state.triangleFirst, triangleCount = state.triangleCount;
        state = base.states[instanceIndex];
        state.triangleFirst = triangleFirst; state.triangleCount = triangleCount;
        const bool isAssemblyCaster = state.id >= scene.renderNodes().size();
        const auto* hierarchy = hierarchies[instanceIndex];
        // Voxel-backed Assembly trees carry zero triangle slots and no triangle
        // LOD hierarchy; omit them from GPU triangle-LOD selection.
        if (isAssemblyCaster && state.triangleCount == 0u && !hierarchy) { continue; }
        // Partition dynamic LOD instances ahead of constant streamed base-only
        // casters (e.g. MASK protectedCasters) so warm frames without LOD stats
        // dispatch only the dynamic prefix while trailing clusters stay always-selected.
        if (stream && !hierarchy) {
            constantBaseOrder.push_back(instanceIndex);
        } else {
            dynamicOrder.push_back(instanceIndex);
        }
    }
    const auto appendLODInstance = [&](uint32_t instanceIndex) {
        const auto& state = result->states[instanceIndex];
        const bool isAssemblyCaster = state.id >= scene.renderNodes().size();
        const auto* hierarchy = hierarchies[instanceIndex];
        const uint32_t lodInstanceIndex = uint32_t(instances.size());
        VirtualShadowMapLODInstanceGPU instance{};
        if (isAssemblyCaster) {
            instance.world0 = {1.0f, 0.0f, 0.0f, 0.0f};
            instance.world1 = {0.0f, 1.0f, 0.0f, 0.0f};
            instance.world2 = {0.0f, 0.0f, 1.0f, 0.0f};
            instance.world3 = {0.0f, 0.0f, 0.0f, 1.0f};
        } else {
            const auto& node = scene.renderNodes()[state.id];
            std::copy_n(node.worldMatrix.a, 4, instance.world0.begin());
            std::copy_n(node.worldMatrix.a + 4, 4, instance.world1.begin());
            std::copy_n(node.worldMatrix.a + 8, 4, instance.world2.begin());
            std::copy_n(node.worldMatrix.a + 12, 4, instance.world3.begin());
        }
        instance.boundsMin = {state.bounds.min.x, state.bounds.min.y, state.bounds.min.z, 0};
        instance.boundsMax = {state.bounds.max.x, state.bounds.max.y, state.bounds.max.z, 0};
        instance.groupOffset = uint32_t(groups.size()); instance.nodeOffset = uint32_t(nodes.size());
        instance.metricOffset = uint32_t(metrics.size()); instance.clusterOffset = uint32_t(clusters.size());
        instance.stateOffset = context.groupStateCount;
        instance.baseTriangleCount = base.states[instanceIndex].triangleCount;
        instance.flags = (stream ? 0u : kVirtualShadowMapLODInstanceResident) |
            (protectedCasters[instanceIndex] ? kVirtualShadowMapLODInstanceProtected : 0u);
        uint32_t nextTriangle = state.triangleFirst;
        const auto addCluster = [&](uint32_t group, uint32_t refined, uint32_t count, uint32_t level, uint32_t flags) {
            const uint32_t id = uint32_t(clusters.size());
            clusters.push_back({group, refined, nextTriangle, count, level, lodInstanceIndex, flags, 0});
            assert(!stream || (nextTriangle % kStreamTrianglesPerCluster == 0 && count % kStreamTrianglesPerCluster == 0));
            std::fill_n(triangleClusters.begin() + (nextTriangle >> triangleClusterShift), count >> triangleClusterShift, id);
            nextTriangle += count;
        };
        if (!stream || !hierarchy) {
            const uint32_t baseCount = hierarchy ? base.states[instanceIndex].triangleCount : state.triangleCount;
            addCluster(UINT32_MAX, UINT32_MAX, baseCount, 0, kVirtualShadowMapLODClusterBase);
            instance.baseClusterCount = 1;
        }
        if (hierarchy) {
            instance.groupCount = uint32_t(hierarchy->groups.size());
            instance.nodeCount = uint32_t(hierarchy->bvh.size());
            instance.metricGroupCount = uint32_t(hierarchy->metricGroupIDs.size());
            context.groupStateCount += instance.groupCount;
            for (uint32_t groupIndex = 0; groupIndex < hierarchy->groups.size(); ++groupIndex) {
                const auto& group = hierarchy->groups[groupIndex];
                const auto& range = hierarchy->ranges[groupIndex];
                uint32_t page = UINT32_MAX;
                if (stream) {
                    const auto& primitive = stream->asset->primitives()[stream->asset->instances()[streamInstances[state.id]].primitiveIndex];
                    page = stream->asset->groups()[primitive.groupOffset + groupIndex].pageIndex;
                }
                groups.push_back({group.sphere, group.error, group.level, group.flags, uint32_t(parents.size()),
                    uint32_t(hierarchy->parents[groupIndex].size()), instance.clusterOffset + instance.baseClusterCount + range.clusterOffset,
                    range.clusterCount, page});
                parents.insert(parents.end(), hierarchy->parents[groupIndex].begin(), hierarchy->parents[groupIndex].end());
            }
            for (const auto& source : hierarchy->bvh) {
                nodes.push_back({source.sphere, source.maxError, source.escapeIndex, source.groupOffset, source.groupCount});
            }
            metrics.insert(metrics.end(), hierarchy->metricGroupIDs.begin(), hierarchy->metricGroupIDs.end());
            for (uint32_t cluster = 0; cluster < hierarchy->clusterGroups.size(); ++cluster) {
                const uint32_t group = hierarchy->clusterGroups[cluster];
                const uint32_t count = stream ? kStreamTrianglesPerCluster :
                    scene.renderPrimitives()[scene.renderNodes()[state.id].renderPrimitiveIndex].meshletLodClusters[cluster].triangleCount;
                addCluster(group, hierarchy->refinedGroups[cluster], count, hierarchy->groups[group].level, 0);
            }
        }
        assert(nextTriangle == state.triangleFirst + state.triangleCount);
        instance.clusterCount = uint32_t(clusters.size()) - instance.clusterOffset;
        const int32_t layoutPrimIndex = isAssemblyCaster ? -1 : scene.renderNodes()[state.id].renderPrimitiveIndex;
        layout.append(state.id); layout.append(layoutPrimIndex);
        layout.append(&instance.groupOffset, 12 * sizeof(uint32_t));
        instances.push_back(instance);
    };
    uint32_t maxGroupCount = 0u;
    for (uint32_t instanceIndex : dynamicOrder) {
        appendLODInstance(instanceIndex);
        maxGroupCount = std::max(maxGroupCount, instances.back().groupCount);
    }
    const uint32_t dynamicInstanceCount = uint32_t(instances.size());
    const uint32_t dynamicClusterCount = uint32_t(clusters.size());
    for (uint32_t instanceIndex : constantBaseOrder) {
        appendLODInstance(instanceIndex);
        maxGroupCount = std::max(maxGroupCount, instances.back().groupCount);
    }
    context.instanceCount = uint32_t(instances.size()); context.clusterCount = uint32_t(clusters.size());
    context.dispatchInstanceCount = context.instanceCount;
    context.alwaysSelectedClusterBase = dynamicClusterCount;
    context.packedViewMask = 0u;
    gpu->dynamicInstanceCount = dynamicInstanceCount;
    gpu->dynamicClusterCount = dynamicClusterCount;
    gpu->maxGroupCount = maxGroupCount;
    phase.next("VSM LOD hash and upload hierarchy");
    auto uploadRecords = [&](const auto& records, uint32_t& handle, size_t bufferIndex) -> Result<> {
        using Record = typename std::decay_t<decltype(records)>::value_type;
        layout.append(records.data(), records.size() * sizeof(Record));
        auto uploaded = upload(device, **registry, *owner, gpu->leases, records.data(), records.size() * sizeof(Record), sizeof(Record));
        if (!uploaded) { return std::unexpected(uploaded.error()); }
        handle = *uploaded;
        gpu->metadataBuffers[bufferIndex] = owner->buffers.back().get();
        return {};
    };
    if (auto r = uploadRecords(groups, context.groups, 0); !r) { return std::unexpected(r.error()); }
    if (auto r = uploadRecords(parents, context.parents, 1); !r) { return std::unexpected(r.error()); }
    if (auto r = uploadRecords(nodes, context.nodes, 2); !r) { return std::unexpected(r.error()); }
    if (auto r = uploadRecords(metrics, context.metrics, 3); !r) { return std::unexpected(r.error()); }
    if (auto r = uploadRecords(clusters, context.clusters, 5); !r) { return std::unexpected(r.error()); }
    if (auto r = uploadRecords(triangleClusters, context.triangleClusters, 6); !r) { return std::unexpected(r.error()); }
    // Transforms and bounds affect selection, but do not rename previous slots.
    auto instanceHandle = upload(device, **registry, *owner, gpu->leases, instances.data(),
        instances.size() * sizeof(instances[0]), sizeof(instances[0]));
    if (!instanceHandle) { return std::unexpected(instanceHandle.error()); }
    context.instances = *instanceHandle;
    gpu->metadataBuffers[4] = owner->buffers.back().get();
    gpu->layoutKey = layout.value;
    if (stream) {
        gpu->stream = stream->owner;
        gpu->pageCount = uint32_t(stream->asset->pages().size());
    }
    result->leases.insert(result->leases.end(), gpu->leases.begin(), gpu->leases.end());
    result->gpuLOD = std::move(gpu);
    result->shadowLOD = std::move(diagnostics);
    return result;
}

struct VirtualShadowMapCasterCache::PageRequestPool
{
    struct Slot
    {
        std::shared_ptr<Buffer> buffer;
        GPUCompletionPoint completion;
        std::shared_ptr<SubmissionTransaction> submission;
    };
    const Device* device = nullptr;
    uint32_t pageCount = 0;
    std::shared_ptr<Buffer> zeroStaging;
    std::vector<Slot> slots;
};

static Result<VirtualShadowMapCasterResources> recordGPUShadowLOD(Device& device, CommandBuffer& commands,
    const MeshletStreamShadowGeometryView* stream, VirtualShadowMapCasterResources result, std::string& log,
    CPUProfileRecorder* profiler, VirtualShadowMapCasterCache::PageRequestPool* requestPool = nullptr)
{
    CPUProfileScope phase(profiler, "VSM LOD prepare frame feedback");
    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return std::unexpected(registry.error()); }
    if (stream) {
        // Each recording owns a fresh Device-local feedback buffer so GPU LOD
        // atomics stay in VRAM (never PCIe HostUpload) and hierarchy uploads
        // remain immutable across in-flight or cancelled recordings.
        auto gpu = std::make_shared<VirtualShadowMapGPUHierarchy>(*result.gpuLOD);
        auto owner = std::make_shared<CasterUploads>();
        owner->sourceOwner = gpu->owner;
        gpu->owner = owner;
        auto& context = gpu->context;
        context.requestsEnabled = stream->owner->shadowPageRequestsEnabled();
        gpu->pageTableMutationSerial = stream->pageTableMutationSerial;
        auto pageTable = (*registry)->storageBuffer(*stream->pageTableBuffer);
        if (!pageTable) { return std::unexpected(pageTable.error()); }
        context.pageTable = pageTable->shaderIndex(); gpu->leases.push_back(*pageTable);
        result.leases.push_back(*pageTable);

        const uint64_t requestBytes = std::max<uint64_t>(gpu->pageCount, 1u) * sizeof(uint32_t);
        std::shared_ptr<Buffer> zeroStaging;
        std::shared_ptr<Buffer> requestsBuffer;
        auto* frame = RenderFrameContext::from(commands);
        const GPUCompletionPoint completion = frame && frame->recording() ? frame->completion() : GPUCompletionPoint{};
        if (requestPool) {
            if (requestPool->device != &device || requestPool->pageCount != gpu->pageCount) {
                requestPool->device = &device;
                requestPool->pageCount = gpu->pageCount;
                requestPool->zeroStaging.reset();
                requestPool->slots.clear();
            }
            if (!requestPool->zeroStaging) {
                auto staging = device.createBuffer({.size = requestBytes, .structureStride = sizeof(uint32_t),
                    .usage = BufferUsageBits::TransferSource, .memoryLocation = MemoryLocation::HostUpload});
                if (!staging) { return std::unexpected(staging.error()); }
                void* destination = (*staging)->map();
                if (!destination) { log += "Unable to map VSM LOD zero staging buffer.\n"; return makeError(Error::Failure); }
                std::memset(destination, 0, size_t(requestBytes));
                (*staging)->flush(); (*staging)->unmap();
                requestPool->zeroStaging = std::move(*staging);
            }
            zeroStaging = requestPool->zeroStaging;
            for (auto& slot : requestPool->slots) {
                if (slot.submission && (slot.submission->cancelled() || slot.submission->resolved())) {
                    if (slot.submission->cancelled()) { slot.completion = {}; }
                    slot.submission.reset();
                }
            }
            for (auto& slot : requestPool->slots) {
                if (!slot.submission && slot.buffer.use_count() == 1 &&
                    (!slot.completion.valid() || slot.completion.isComplete() || slot.completion.isCancelled())) {
                    requestsBuffer = slot.buffer;
                    if (completion.valid()) {
                        auto tx = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
                        if (auto r = commands.addSubmissionTransaction(tx); !r) { return std::unexpected(r.error()); }
                        slot.completion = completion;
                        slot.submission = std::move(tx);
                    }
                    break;
                }
            }
            if (!requestsBuffer) {
                auto created = device.createBuffer({.size = requestBytes, .structureStride = sizeof(uint32_t),
                    .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
                    .memoryLocation = MemoryLocation::Device});
                if (!created) { return std::unexpected(created.error()); }
                requestsBuffer = std::move(*created);
                VirtualShadowMapCasterCache::PageRequestPool::Slot nextSlot{.buffer = requestsBuffer};
                if (completion.valid()) {
                    auto tx = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
                    if (auto r = commands.addSubmissionTransaction(tx); !r) { return std::unexpected(r.error()); }
                    nextSlot.completion = completion;
                    nextSlot.submission = std::move(tx);
                }
                requestPool->slots.push_back(std::move(nextSlot));
            }
        } else {
            auto staging = device.createBuffer({.size = requestBytes, .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::TransferSource, .memoryLocation = MemoryLocation::HostUpload});
            if (!staging) { return std::unexpected(staging.error()); }
            void* destination = (*staging)->map();
            if (!destination) { log += "Unable to map VSM LOD page requests.\n"; return makeError(Error::Failure); }
            std::memset(destination, 0, size_t(requestBytes));
            (*staging)->flush(); (*staging)->unmap();
            zeroStaging = std::move(*staging);
            auto created = device.createBuffer({.size = requestBytes, .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device});
            if (!created) { return std::unexpected(created.error()); }
            requestsBuffer = std::move(*created);
        }
        auto srcSlice = zeroStaging->slice({0, requestBytes});
        auto dstSlice = requestsBuffer->slice({0, requestBytes});
        if (!srcSlice || !dstSlice) { return makeError(Error::Failure); }
        commands.hostWriteBarrier();
        const BufferBarrierDesc toTransfer{.buffer = requestsBuffer.get(),
            .before = {PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferRead | AccessBits::TransferWrite},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {0, requestBytes}};
        if (auto r = commands.synchronize({.buffers = {&toTransfer, 1}}); !r) { return std::unexpected(r.error()); }
        if (auto r = commands.copyBuffer(*srcSlice, *dstSlice); !r) { return std::unexpected(r.error()); }
        const BufferBarrierDesc ready{.buffer = requestsBuffer.get(),
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
            .range = {0, requestBytes}};
        if (auto r = commands.synchronize({.buffers = {&ready, 1}}); !r) { return std::unexpected(r.error()); }
        gpu->pageRequests = requestsBuffer.get();
        auto lease = (*registry)->storageBuffer(*requestsBuffer);
        if (!lease) { return std::unexpected(lease.error()); }
        context.pageRequests = lease->shaderIndex(); gpu->leases.push_back(*lease);
        result.leases.push_back(*lease);
        if (auto r = commands.retainResource(zeroStaging); !r) { return std::unexpected(r.error()); }
        // Retain the shared_ptr so requestPool observes use_count > 1 while any
        // VSM cache snapshot or in-flight recording owns this feedback buffer.
        struct RetainedRequestBuffer {
            std::shared_ptr<Buffer> buffer;
            std::shared_ptr<CasterUploads> baseOwner;
        };
        auto holder = std::make_shared<RetainedRequestBuffer>(RetainedRequestBuffer{
            .buffer = std::move(requestsBuffer), .baseOwner = owner});
        gpu->owner = std::move(holder);
        result.gpuLOD = std::move(gpu);
    }
    if (auto r = commands.retainResource(result.gpuLOD->owner); !r) { return std::unexpected(r.error()); }
    for (const auto& lease : result.leases) {
        if (auto r = (*registry)->retain(commands, lease); !r) { return std::unexpected(r.error()); }
    }
    commands.hostWriteBarrier();
    return result;
}

Result<VirtualShadowMapCasterResources> prepareVirtualShadowMapGPUShadowLOD(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
    const VirtualShadowMapCasterSettings& settings, std::string& log, CPUProfileRecorder* profiler)
{
    auto geometry = buildGPUShadowLOD(device, commands, scene, stream, base, settings, log, profiler);
    if (!geometry) { return std::unexpected(geometry.error()); }
    return recordGPUShadowLOD(device, commands, stream, std::move(*geometry), log, profiler);
}

Result<std::shared_ptr<const VirtualShadowMapCasterLayerBindings>> VirtualShadowMapCasterLayerCache::prepare(
    ResourceRegistry& registry, const VirtualShadowMapCasterResources& source,
    std::span<const uint64_t> dynamicCasterIds, bool merge, const AcquireBuffer& acquireBuffer)
{
    std::vector<std::array<uint32_t, 2>> ranges;
    if (!dynamicCasterIds.empty()) {
        ranges.reserve(dynamicCasterIds.size());
        for (const auto& caster : source.states) {
            if (caster.triangleCount != 0 && std::ranges::binary_search(dynamicCasterIds, caster.id)) {
                ranges.push_back({caster.triangleFirst, caster.triangleCount});
            }
        }
    }
    const bool reuseMask = bindings_ && triangleCapacity_ == source.triangleCapacity && ranges_ == ranges;
    if (reuseMask && bindings_->sourceOwner == source.owner) { return bindings_; }

    auto bindings = std::make_shared<VirtualShadowMapCasterLayerBindings>();
    bindings->sourceOwner = source.owner;
    const auto uploadLayer = [&](size_t index, const void* data, uint64_t bytes, uint32_t stride) -> Result<> {
        auto buffer = acquireBuffer(index, {.size = std::max<uint64_t>(bytes, stride), .structureStride = stride,
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload});
        if (!buffer) { return std::unexpected(buffer.error()); }
        if (bytes != 0) {
            auto* destination = (*buffer)->map();
            if (!destination) { return makeError(Error::Failure); }
            std::memcpy(destination, data, static_cast<size_t>(bytes));
            (*buffer)->flush({0, bytes});
            (*buffer)->unmap();
        }
        auto lease = registry.storageBuffer(**buffer);
        if (!lease) { return std::unexpected(lease.error()); }
        bindings->buffers[index] = std::move(*buffer);
        bindings->leases[index] = std::move(*lease);
        return {};
    };
    if (reuseMask) {
        bindings->buffers[0] = bindings_->buffers[0];
        bindings->leases[0] = bindings_->leases[0];
    } else {
        std::vector<uint32_t> dynamicMask((uint64_t(source.triangleCapacity) + 31u) / 32u, 0u);
        for (const auto& range : ranges) {
            uint32_t first = range[0];
            const uint32_t end = first + range[1];
            while (first < end) {
                const uint32_t bit = first & 31u;
                const uint32_t count = std::min(32u - bit, end - first);
                dynamicMask[first / 32u] |= (UINT32_MAX >> (32u - count)) << bit;
                first += count;
            }
        }
        if (auto r = uploadLayer(0, dynamicMask.data(), dynamicMask.size() * sizeof(uint32_t), sizeof(uint32_t)); !r) {
            return std::unexpected(r.error());
        }
    }
    auto parameters = std::static_pointer_cast<CasterUploads>(source.owner)->parameters;
    parameters.casterLayerMask = bindings->leases[0].shaderIndex();
    parameters.casterLayer = merge ? 2u : 1u;
    if (auto r = uploadLayer(1, &parameters, sizeof(parameters), sizeof(GeometryParameters)); !r) {
        return std::unexpected(r.error());
    }
    if (!merge) {
        parameters.casterLayer = 2u;
        if (auto r = uploadLayer(2, &parameters, sizeof(parameters), sizeof(GeometryParameters)); !r) {
            return std::unexpected(r.error());
        }
    }
    triangleCapacity_ = source.triangleCapacity;
    ranges_ = std::move(ranges);
    bindings_ = std::move(bindings);
    return bindings_;
}

struct VirtualShadowMapCasterCache::Resident
{
    struct Key
    {
        const Device* device = nullptr;
        uint64_t sceneIdentity = 0;
        uint64_t structuralRevision = 0;
        uint64_t geometryTransformRevision = 0;
        uint64_t visibilityRevision = 0;
        uint64_t materialRevision = 0;
        uint64_t texturePublicationRevision = 0;
        bool tessellationEnabled = false;
        bool adaptivePatchShadows = false;
        bool instanceBuild = false;
        bool hierarchyHZB = false;
        bool shadowLODAllowMask = false;
        uint32_t tessellationFactor = 0;
        uint32_t subdivisionDepth = 0;
        uint32_t adaptiveShadowMaxSplitDepth = 0;
        uint32_t adaptiveShadowTexelsBits = 0;

        bool operator==(const Key&) const = default;
    };

    static Key makeKey(const Device& device, const scene::Scene& scene, const VirtualShadowMapCasterSettings& settings)
    {
        uint32_t texelBits = 0u;
        std::memcpy(&texelBits, &settings.adaptiveShadowTexels, sizeof(texelBits));
        return {
            .device = &device,
            .sceneIdentity = scene.resourceIdentity(),
            .structuralRevision = scene.sceneGraph().structuralRevision(),
            .geometryTransformRevision = scene.geometryTransformRevision(),
            .visibilityRevision = scene.visibilityRevision(),
            .materialRevision = scene.materialRevision(),
            .texturePublicationRevision = settings.materialTextureRevisions.empty() ? settings.texturePublicationRevision :
                uint64_t(settings.texturePublicationRevision != 0),
            .tessellationEnabled = settings.tessellationEnabled,
            .adaptivePatchShadows = settings.adaptivePatchShadows,
            .instanceBuild = settings.instanceBuild,
            .hierarchyHZB = settings.hierarchyHZB,
            .shadowLODAllowMask = settings.shadowLODAllowMask,
            .tessellationFactor = settings.tessellationFactor,
            .subdivisionDepth = settings.subdivisionDepth,
            .adaptiveShadowMaxSplitDepth = settings.adaptiveShadowMaxSplitDepth,
            .adaptiveShadowTexelsBits = texelBits};
    }

    Key key;
    std::vector<TextureView*> displacementTextures;
    std::vector<VirtualShadowMapMaterialTextureRevisions> materialTextureRevisions;
    VirtualShadowMapCasterResources resources;
    struct Cut
    {
        std::vector<VirtualShadowMapLODProjection> projections;
        float maxErrorTexels, maxWorldError;
        VirtualShadowMapCasterResources geometry;
    };
    std::optional<Cut> cut;
    struct GPUHierarchy
    {
        std::shared_ptr<void> baseOwner;
        VirtualShadowMapCasterResources geometry;
    };
    std::optional<GPUHierarchy> gpuHierarchy;
};

struct VirtualShadowMapCasterCache::StreamedBase
{
    Resident::Key key;
    const scene::MeshletStreamAsset* asset = nullptr;
    std::shared_ptr<MeshletStreamRuntime> streamOwner;
    std::array<Buffer*, 3> bindings{};
    std::array<Buffer*, 4> skinBindings{};
    std::array<Buffer*, 7> voxelBindings{};
    uint32_t pageBufferBytes = 0;
    uint64_t geometryRevision = 0;
    uint64_t skinningRevision = 0;
    uint32_t skinningPaddingBits = 0;
    uint64_t assemblyRevision = 0;
    uint32_t assemblySlotCount = 0;
    uint32_t assemblyInstanceCount = 0;
    uint64_t voxelRevision = 0;
    uint32_t voxelInstanceCount = 0;
    uint32_t voxelBrickCount = 0;
    bool voxelBoundsValid = false;
    uint64_t runtimeRenderNodeRevision = 0;
    uint64_t publishedRegionRevision = 0;
    std::vector<uint32_t> renderNodes;
    std::vector<uint8_t> publishedRegionInstances;
    std::vector<TextureView*> displacementTextures;
    std::vector<VirtualShadowMapMaterialTextureRevisions> materialTextureRevisions;
    VirtualShadowMapCasterResources resources;
};

struct VirtualShadowMapCasterCache::StreamedHierarchy
{
    Resident::Key key;
    const scene::MeshletStreamAsset* asset;
    std::array<Buffer*, 3> bindings;
    uint32_t pageBufferBytes;
    uint64_t runtimeRenderNodeRevision = 0;
    std::vector<uint32_t> renderNodes;
    std::vector<TextureView*> displacementTextures;
    std::vector<VirtualShadowMapMaterialTextureRevisions> materialTextureRevisions;
    uint64_t assemblyRevision = 0;
    uint32_t assemblySlotCount = 0;
    uint64_t voxelRevision = 0;
    VirtualShadowMapCasterResources geometry;
};

Result<VirtualShadowMapCasterResources> VirtualShadowMapCasterCache::prepareGPUShadowLOD(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
    const VirtualShadowMapCasterSettings& settings, std::string& log, CPUProfileRecorder* profiler)
{
    if (stream) {
        if (!pageRequestPool_) { pageRequestPool_ = std::make_shared<PageRequestPool>(); }
        CPUProfileScope lookup(profiler, "VSM LOD look up streamed snapshot");
        const auto key = Resident::makeKey(device, scene, settings);
        const std::array bindings{stream->instanceBuffer, stream->pageBuffer, stream->pageTableBuffer};
        // The base metadata generation covers region publication and cooked topology.
        // The runtime scene can rebase its node mapping independently.
        const auto& cached = streamedHierarchy_;
        const bool sameRenderNodes = cached &&
            ((stream->runtimeRenderNodeRevision != 0 &&
              cached->runtimeRenderNodeRevision == stream->runtimeRenderNodeRevision &&
              cached->renderNodes.size() == stream->runtimeRenderNodeIndices.size()) ||
             std::ranges::equal(cached->renderNodes, stream->runtimeRenderNodeIndices));
        const bool hit = cached && cached->key == key && cached->asset == stream->asset &&
            cached->bindings == bindings && cached->pageBufferBytes == stream->pageBufferBytes &&
            cached->assemblyRevision == stream->assemblyRevision &&
            cached->assemblySlotCount == stream->assembly.slotCount &&
            cached->voxelRevision == stream->voxelRevision &&
            cached->geometry.gpuLOD->stream == stream->owner && cached->geometry.lodMetadata == base.lodMetadata &&
            sameRenderNodes &&
            std::ranges::equal(cached->materialTextureRevisions, settings.materialTextureRevisions) &&
            std::ranges::equal(cached->displacementTextures, settings.displacementTextures);
        lookup.work("cacheHit", hit);
        lookup.end();
        if (hit) {
            if (!stream->owner->sceneReady()) {
                log = "VSM requires completed initial terminal-page load (initialLoad=true)";
                return makeError(Error::InvalidArgument);
            }
            if (auto r = stream->owner->cmdPrepareShadowGeometry(commands); !r) { return std::unexpected(r.error()); }
            auto geometry = cached->geometry;
            geometry.shadowLOD.metadataCacheHits += geometry.shadowLOD.metadataBuilds;
            geometry.shadowLOD.metadataBuilds = 0;
            return recordGPUShadowLOD(device, commands, stream, std::move(geometry), log, profiler, pageRequestPool_.get());
        }

        auto geometry = buildGPUShadowLOD(device, commands, scene, stream, base, settings, log, profiler);
        if (!geometry) { return std::unexpected(geometry.error()); }
        auto recorded = recordGPUShadowLOD(device, commands, stream, *geometry, log, profiler, pageRequestPool_.get());
        if (!recorded) { return recorded; }
        streamedHierarchy_ = std::make_shared<StreamedHierarchy>(StreamedHierarchy{
            .key = key, .asset = stream->asset, .bindings = bindings, .pageBufferBytes = stream->pageBufferBytes,
            .runtimeRenderNodeRevision = stream->runtimeRenderNodeRevision,
            .renderNodes = {stream->runtimeRenderNodeIndices.begin(), stream->runtimeRenderNodeIndices.end()},
            .displacementTextures = {settings.displacementTextures.begin(), settings.displacementTextures.end()},
            .materialTextureRevisions = {settings.materialTextureRevisions.begin(), settings.materialTextureRevisions.end()},
            .assemblyRevision = stream->assemblyRevision,
            .assemblySlotCount = stream->assembly.slotCount,
            .voxelRevision = stream->voxelRevision,
            .geometry = std::move(*geometry)});
        return recorded;
    }
    // prepare() owns the complete resident settings/texture-publication key.
    // GPU metadata can be reused only with that exact immutable base upload.
    auto& cached = resident_->gpuHierarchy;
    if (cached && cached->baseOwner == base.owner) {
        const auto& geometry = cached->geometry;
        auto registry = ResourceRegistry::forDevice(device);
        if (!registry) { return std::unexpected(registry.error()); }
        if (auto r = commands.retainResource(geometry.owner); !r) { return std::unexpected(r.error()); }
        if (auto r = commands.retainResource(geometry.gpuLOD->owner); !r) { return std::unexpected(r.error()); }
        for (const auto& lease : geometry.leases) {
            if (auto r = (*registry)->retain(commands, lease); !r) { return std::unexpected(r.error()); }
        }
        auto result = geometry;
        result.shadowLOD.metadataCacheHits += result.shadowLOD.metadataBuilds;
        result.shadowLOD.metadataBuilds = 0;
        return result;
    }
    auto geometry = prepareVirtualShadowMapGPUShadowLOD(device, commands, scene, nullptr, base, settings, log, profiler);
    if (!geometry) { return std::unexpected(geometry.error()); }
    cached.emplace(Resident::GPUHierarchy{base.owner, *geometry});
    return geometry;
}

Result<VirtualShadowMapCasterResources> VirtualShadowMapCasterCache::prepareShadowLOD(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, const VirtualShadowMapCasterResources& base,
    const VirtualShadowMapCasterSettings& settings, std::span<const VirtualShadowMapLODProjection> projections,
    float maxErrorTexels, std::string& log, float maxWorldError)
{
    // Stream cuts must re-evaluate residency and submit page requests on every recording.
    if (stream) {
        return prepareVirtualShadowMapShadowLOD(device, commands, scene, stream, base, settings, projections,
            maxErrorTexels, log, maxWorldError);
    }
    auto& cut = resident_->cut;
    if (cut && cut->maxErrorTexels == maxErrorTexels && cut->maxWorldError == maxWorldError &&
        std::ranges::equal(cut->projections, projections)) {
        const auto& geometry = cut->geometry;
        auto registry = ResourceRegistry::forDevice(device);
        if (!registry) { return std::unexpected(registry.error()); }
        if (auto retained = commands.retainResource(geometry.owner); !retained) { return std::unexpected(retained.error()); }
        for (const auto& lease : geometry.leases) {
            if (auto retained = (*registry)->retain(commands, lease); !retained) { return std::unexpected(retained.error()); }
        }
        return geometry;
    }
    const auto* previous = cut ? &cut->geometry : nullptr;
    auto selected = selectShadowLOD(device, commands, scene, nullptr, base, settings, projections,
        maxErrorTexels, log, maxWorldError, previous);
    if (!selected) { return std::unexpected(selected.error()); }
    // The immutable host uploads are ready before submission. Replacing this entry
    // (or cancelling its first recording) does not affect per-command retention.
    cut.emplace(Resident::Cut{{projections.begin(), projections.end()}, maxErrorTexels, maxWorldError, *selected});
    auto& diagnostics = cut->geometry.shadowLOD;
    diagnostics.reusedResidentCut = true;
    diagnostics.testedGroups = diagnostics.metricGroups = diagnostics.hierarchyNodes = diagnostics.prunedGroups = 0;
    diagnostics.topologyGroups = diagnostics.metadataBuilds = diagnostics.metadataCacheHits = 0;
    return selected;
}

Result<VirtualShadowMapCasterResources> VirtualShadowMapCasterCache::prepare(
    Device& device, CommandBuffer& commands, const scene::Scene& scene,
    const MeshletStreamShadowGeometryView* stream, std::string& log,
    const VirtualShadowMapCasterSettings& settings)
{
    // SceneLoader finalizes deferred meshlet jobs before takeResult publishes
    // the scene. Primitive geometry then stays read-only. Scene load and
    // composition replace resourceIdentity; graph edits change structuralRevision.
    // Transform/material changes do not alter these object-space hierarchies.
    const uint64_t geometryRevision = stream ? stream->geometryRevision : 0;
    if (!lodMetadata_ || lodMetadata_->sceneIdentity != scene.resourceIdentity() ||
        lodMetadata_->structuralRevision != scene.sceneGraph().structuralRevision() ||
        lodMetadata_->geometryRevision != geometryRevision || lodMetadata_->streamed != (stream != nullptr)) {
        lodMetadata_ = makeLODMetadataCache(scene, stream);
    }
    if (stream) {
        resident_.reset();
        if (!stream->valid()) { return makeError(Error::InvalidArgument); }
        const auto key = Resident::makeKey(device, scene, settings);
        const std::array bindings{stream->instanceBuffer, stream->pageBuffer, stream->pageTableBuffer};
        const std::array skinBindings{
            stream->skinning.instances, stream->skinning.bones,
            stream->skinning.weights, stream->skinning.pageTable};
        const std::array voxelBindings{
            stream->voxel.clusters, stream->voxel.bricks, stream->voxel.instances,
            stream->voxelDynamicInstancesBuffer, stream->voxelStatsBuffer,
            stream->assembly.assemblies, stream->assembly.instances};
        uint32_t skinPadBits = 0u;
        std::memcpy(&skinPadBits, &stream->skinning.maxBoundsPadding, sizeof(skinPadBits));
        const auto& cached = streamedBase_;
        const bool sameRenderNodes = cached &&
            ((stream->runtimeRenderNodeRevision != 0 &&
              cached->runtimeRenderNodeRevision == stream->runtimeRenderNodeRevision &&
              cached->renderNodes.size() == stream->runtimeRenderNodeIndices.size()) ||
             std::ranges::equal(cached->renderNodes, stream->runtimeRenderNodeIndices));
        const bool samePublishedRegions = cached &&
            ((stream->publishedRegionRevision != 0 &&
              cached->publishedRegionRevision == stream->publishedRegionRevision &&
              cached->publishedRegionInstances.size() == stream->publishedRegionInstances.size()) ||
             std::ranges::equal(cached->publishedRegionInstances, stream->publishedRegionInstances));
        const bool hit = cached && cached->key == key &&
            cached->asset == stream->asset &&
            cached->streamOwner == stream->owner &&
            cached->bindings == bindings &&
            cached->skinBindings == skinBindings &&
            cached->voxelBindings == voxelBindings &&
            cached->pageBufferBytes == stream->pageBufferBytes &&
            cached->geometryRevision == stream->geometryRevision &&
            cached->skinningRevision == stream->skinningRevision &&
            cached->skinningPaddingBits == skinPadBits &&
            cached->assemblyRevision == stream->assemblyRevision &&
            cached->assemblySlotCount == stream->assembly.slotCount &&
            cached->assemblyInstanceCount == stream->assembly.instanceCount &&
            cached->voxelRevision == stream->voxelRevision &&
            cached->voxelInstanceCount == stream->voxel.instanceCount &&
            cached->voxelBrickCount == stream->voxel.brickCount &&
            cached->voxelBoundsValid == stream->voxel.boundsValid &&
            cached->resources.lodMetadata == lodMetadata_ &&
            sameRenderNodes &&
            samePublishedRegions &&
            std::ranges::equal(cached->materialTextureRevisions, settings.materialTextureRevisions) &&
            std::ranges::equal(cached->displacementTextures, settings.displacementTextures);
        if (hit) {
            if (!stream->owner->sceneReady()) {
                log = "VSM requires completed initial terminal-page load (initialLoad=true)";
                return makeError(Error::InvalidArgument);
            }
            if (auto r = stream->owner->cmdPrepareShadowGeometry(commands); !r) {
                return std::unexpected(r.error());
            }
            auto registry = ResourceRegistry::forDevice(device);
            if (!registry) { return std::unexpected(registry.error()); }
            const auto& resources = cached->resources;
            if (auto r = commands.retainResource(resources.owner); !r) { return std::unexpected(r.error()); }
            for (const auto& lease : resources.leases) {
                if (auto r = (*registry)->retain(commands, lease); !r) { return std::unexpected(r.error()); }
            }
            for (Buffer* vBuf : {resources.voxelCasters.clusters, resources.voxelCasters.bricks,
                     resources.voxelCasters.instances, resources.voxelCasters.dynamicInstances,
                     resources.voxelCasters.stats, resources.voxelCasters.assemblies,
                     resources.voxelCasters.assemblyInstances}) {
                if (vBuf != nullptr) {
                    if (auto r = commands.retainResource(vBuf->retainAllocation()); !r) {
                        return std::unexpected(r.error());
                    }
                }
            }
            return resources;
        }
        auto resources = prepareCasterGeometry(device, commands, scene, stream, log, settings, {}, lodMetadata_);
        if (!resources) { return std::unexpected(resources.error()); }
        streamedBase_ = std::make_shared<StreamedBase>(StreamedBase{
            .key = key,
            .asset = stream->asset,
            .streamOwner = stream->owner,
            .bindings = bindings,
            .skinBindings = skinBindings,
            .voxelBindings = voxelBindings,
            .pageBufferBytes = stream->pageBufferBytes,
            .geometryRevision = stream->geometryRevision,
            .skinningRevision = stream->skinningRevision,
            .skinningPaddingBits = skinPadBits,
            .assemblyRevision = stream->assemblyRevision,
            .assemblySlotCount = stream->assembly.slotCount,
            .assemblyInstanceCount = stream->assembly.instanceCount,
            .voxelRevision = stream->voxelRevision,
            .voxelInstanceCount = stream->voxel.instanceCount,
            .voxelBrickCount = stream->voxel.brickCount,
            .voxelBoundsValid = stream->voxel.boundsValid,
            .runtimeRenderNodeRevision = stream->runtimeRenderNodeRevision,
            .publishedRegionRevision = stream->publishedRegionRevision,
            .renderNodes = {stream->runtimeRenderNodeIndices.begin(), stream->runtimeRenderNodeIndices.end()},
            .publishedRegionInstances = {stream->publishedRegionInstances.begin(), stream->publishedRegionInstances.end()},
            .displacementTextures = {settings.displacementTextures.begin(), settings.displacementTextures.end()},
            .materialTextureRevisions = {settings.materialTextureRevisions.begin(), settings.materialTextureRevisions.end()},
            .resources = *resources});
        return resources;
    }

    // Scene exposes resident geometry/materials read-only. Its mutation APIs
    // publish these revisions; camera/light-only edits leave geometry unchanged.
    streamedBase_.reset();
    streamedHierarchy_.reset();
    streamCandidateCache_.reset();
    const auto key = Resident::makeKey(device, scene, settings);
    if (resident_ && resident_->key == key &&
        std::ranges::equal(resident_->materialTextureRevisions, settings.materialTextureRevisions) &&
        std::ranges::equal(resident_->displacementTextures, settings.displacementTextures)) {
        auto registry = ResourceRegistry::forDevice(device);
        if (!registry) { return std::unexpected(registry.error()); }
        const auto& resources = resident_->resources;
        if (auto result = commands.retainResource(resources.owner); !result) { return std::unexpected(result.error()); }
        for (const auto& lease : resources.leases) {
            if (auto result = (*registry)->retain(commands, lease); !result) { return std::unexpected(result.error()); }
        }
        return resources;
    }

    auto resources = prepareCasterGeometry(device, commands, scene, nullptr, log, settings, {}, lodMetadata_);
    if (!resources) { return std::unexpected(resources.error()); }
    // Keep the original shadow-specific hashes. A material RGB edit rebuilds
    // this upload snapshot without invalidating otherwise unchanged shadow pages.
    resident_ = std::make_shared<Resident>(Resident{
        .key = key,
        .displacementTextures = {settings.displacementTextures.begin(), settings.displacementTextures.end()},
        .materialTextureRevisions = {settings.materialTextureRevisions.begin(), settings.materialTextureRevisions.end()},
        .resources = *resources});
    return resources;
}

struct VirtualShadowMapCasterCache::StreamCandidateCache
{
    struct Key
    {
        const Device* device = nullptr;
        std::shared_ptr<void> sourceOwner;
        uint32_t candidateCount = 0;
        std::array<Buffer*, 3> bindings{};
        std::array<Buffer*, 4> skinBindings{};
        uint32_t pageBufferBytes = 0;
        uint32_t pageTableMutationSerial = 0;
        uint64_t instanceStateRevision = 0;
        uint64_t skinningRevision = 0;
        uint64_t assemblyRevision = 0;
        uint32_t assemblySlotCount = 0;
        uint64_t voxelRevision = 0;

        bool operator==(const Key&) const = default;
    };

    struct SlotRetainer
    {
        std::shared_ptr<void> sourceOwner;
        std::shared_ptr<Buffer> bounds, locators, params;
    };

    struct Slot
    {
        std::shared_ptr<Buffer> bounds, locators, params;
        uint32_t capacity = 0;
        std::shared_ptr<CasterUploads> owner;
        std::vector<ResourceLease> leases;
        std::vector<GPUCompletionPoint> completions;
    };

    struct PersistentRetainer
    {
        std::shared_ptr<void> sourceOwner;
        std::shared_ptr<Buffer> bounds, locators, params, state;
    };

    struct PersistentSlot
    {
        const Device* device = nullptr;
        std::shared_ptr<void> sourceOwner;
        Buffer* sourceParams = nullptr;
        uint32_t capacity = 0;
        std::array<Buffer*, 3> bindings{};
        std::array<Buffer*, 4> skinBindings{};
        uint32_t pageBufferBytes = 0;
        std::shared_ptr<Buffer> bounds, locators, params, state;
        std::shared_ptr<CasterUploads> owner;
        std::vector<ResourceLease> leases;
        std::vector<ResourceLease> jobLeases;
        uint32_t sourceParamsHandle = UINT32_MAX;
        uint32_t boundsHandle = UINT32_MAX;
        uint32_t locatorsHandle = UINT32_MAX;
        uint32_t stateHandle = UINT32_MAX;
        uint32_t requiredSerial = 0;
        Key lastKey;
    };

    const Device* pipelineDevice = nullptr;
    std::unique_ptr<ComputePipeline> pipeline;
    std::unique_ptr<ComputePipeline> gatePipeline;
    std::shared_ptr<Buffer> zeroStateStaging;
    PersistentSlot persistent;
    std::vector<Slot> slots;
    size_t activeSlot = SIZE_MAX;
    Key key;
    std::shared_ptr<bool> valid;
};

Result<> recordVirtualShadowMapStreamCandidateJob(
    CommandBuffer& commands,
    ResourceRegistry& registry,
    const VirtualShadowMapStreamCandidateJob& job,
    std::span<const VirtualShadowMapStreamCandidateFaceGate> faces,
    RenderGraphExecutionContext* gpuProfiler)
{
    if (!job.valid() || faces.empty()) { return {}; }
    constexpr uint32_t kPrepareThreads = 64u;
    const uint32_t groupsX = (job.candidateCount + kPrepareThreads - 1u) / kPrepareThreads;
    if (auto r = commands.retainResource(job.retainer); !r) { return r; }
    if (auto r = registry.bind(commands, job.leases); !r) { return r; }

    auto gpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM prepare stream candidates") :
        RenderGraphExecutionContext::ProfileScope{};

    const BufferBarrierDesc stateToGate{
        .buffer = job.stateBuffer,
        .before = {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect | PipelineStageBits::Transfer,
            AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead | AccessBits::TransferWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
    if (auto r = commands.synchronize({.buffers = {&stateToGate, 1}}); !r) { return r; }

    for (size_t i = 0; i < faces.size(); ++i) {
        const auto& face = faces[i];
        const StreamCandidateGatePush gatePush{
            job.stateHandle, face.statisticsHandle, face.pagesHandle, face.coarsePage,
            face.dirtyBitMask, job.requiredSerial, groupsX, i == 0u ? 1u : 0u};
        if (auto r = commands.bindExecution(job.gatePipeline->execution(), &gatePush, sizeof(gatePush)); !r) { return r; }
        if (auto r = commands.dispatch(1u, 1u, 1u); !r) { return r; }
        if (i + 1u < faces.size()) {
            const BufferBarrierDesc betweenGates{
                .buffer = job.stateBuffer,
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
            if (auto r = commands.synchronize({.buffers = {&betweenGates, 1}}); !r) { return r; }
        }
    }

    const std::array<BufferBarrierDesc, 3> beforePrepare{
        BufferBarrierDesc{.buffer = job.stateBuffer,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::DrawIndirect, AccessBits::IndirectRead}},
        BufferBarrierDesc{.buffer = job.bounds,
            .before = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization,
                AccessBits::ShaderRead | AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
        BufferBarrierDesc{.buffer = job.locators,
            .before = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization,
                AccessBits::ShaderRead | AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}}};
    if (auto r = commands.synchronize({.buffers = beforePrepare}); !r) { return r; }

    const StreamCandidatePreparePush prepPush{
        job.sourceParamsHandle, job.boundsHandle, job.locatorsHandle, job.candidateCount, 0u};
    if (auto r = commands.bindExecution(job.preparePipeline->execution(), &prepPush, sizeof(prepPush)); !r) { return r; }
    auto argsSlice = job.stateBuffer->slice({0u, 12u});
    if (!argsSlice) { return std::unexpected(argsSlice.error()); }
    if (auto r = commands.dispatchIndirect(*argsSlice); !r) { return r; }

    const std::array<BufferBarrierDesc, 2> afterPrepare{
        BufferBarrierDesc{.buffer = job.bounds,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderRead}},
        BufferBarrierDesc{.buffer = job.locators,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderRead}}};
    return commands.synchronize({.buffers = afterPrepare});
}

Result<> VirtualShadowMapCasterCache::prepareStreamCandidateCache(
    Device& device, CommandBuffer& commands, const MeshletStreamShadowGeometryView& stream,
    VirtualShadowMapCasterResources& casters, std::string& log, RenderGraphExecutionContext* gpuProfiler)
{
    casters.hasStreamCandidateCache = false;
    casters.streamCandidateJob = {};
    if (!casters.streamed || casters.displacedGeometry || casters.triangleCapacity == 0 || !stream.valid()) {
        return {};
    }
    assert((casters.triangleCapacity & (kStreamTrianglesPerCluster - 1u)) == 0u);
    const uint32_t candidateCount = casters.triangleCapacity >> kVSMLODStreamClusterShift;
    if (candidateCount == 0u) { return {}; }

    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return std::unexpected(registry.error()); }

    if (!streamCandidateCache_) { streamCandidateCache_ = std::make_shared<StreamCandidateCache>(); }
    auto& cache = *streamCandidateCache_;
    if (cache.pipelineDevice != &device || !cache.pipeline || !cache.gatePipeline) {
        if (cache.pipelineDevice != &device) {
            cache.slots.clear();
            cache.activeSlot = SIZE_MAX;
            cache.key = {};
            cache.valid.reset();
            cache.persistent = {};
            cache.zeroStateStaging.reset();
        }
        constexpr const char* entry = "vsmPrepareStreamCandidatesMain";
        auto shader = ShaderRegistry::instance().getShader({
            .moduleName = "Features/VirtualShadowMaps/VirtualShadowMapStreamCandidates",
            .entryPointName = entry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, {.logCacheHitsAtInfo = false}, log);
        if (!shader) { return std::unexpected(shader.error()); }
        auto module = ShaderRegistry::instance().getShaderModule(device, {.spirv = shader->spirv, .debugName = entry});
        if (!module) { return std::unexpected(module.error()); }
        auto pipeline = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {module->get()}, .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamCandidatePreparePush)});
        if (!pipeline) { return std::unexpected(pipeline.error()); }
        constexpr const char* gateEntry = "vsmGateStreamCandidatesMain";
        auto gateShader = ShaderRegistry::instance().getShader({
            .moduleName = "Features/VirtualShadowMaps/VirtualShadowMapStreamCandidates",
            .entryPointName = gateEntry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, {.logCacheHitsAtInfo = false}, log);
        if (!gateShader) { return std::unexpected(gateShader.error()); }
        auto gateModule = ShaderRegistry::instance().getShaderModule(device, {.spirv = gateShader->spirv, .debugName = gateEntry});
        if (!gateModule) { return std::unexpected(gateModule.error()); }
        auto gatePipeline = ShaderRegistry::instance().getComputePipeline(device, {
            .computeShader = {gateModule->get()}, .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(StreamCandidateGatePush)});
        if (!gatePipeline) { return std::unexpected(gatePipeline.error()); }
        cache.pipeline = std::move(*pipeline);
        cache.gatePipeline = std::move(*gatePipeline);
        cache.pipelineDevice = &device;
    }

    auto* frame = RenderFrameContext::from(commands);
    const GPUCompletionPoint completion = frame && frame->recording() ? frame->completion() : GPUCompletionPoint{};
    const StreamCandidateCache::Key key{
        .device = &device,
        .sourceOwner = casters.owner,
        .candidateCount = candidateCount,
        .bindings = {stream.instanceBuffer, stream.pageBuffer, stream.pageTableBuffer},
        .skinBindings = {stream.skinning.instances, stream.skinning.bones, stream.skinning.weights, stream.skinning.pageTable},
        .pageBufferBytes = stream.pageBufferBytes,
        .pageTableMutationSerial = stream.pageTableMutationSerial,
        .instanceStateRevision = stream.instanceStateRevision,
        .skinningRevision = stream.skinningRevision,
        .assemblyRevision = stream.assemblyRevision,
        .assemblySlotCount = stream.assembly.slotCount,
        .voxelRevision = stream.voxelRevision};

    // Fast GPU-gated persistent path: avoids eagerly rebuilding all candidates on
    // frames with zero dirty shadow pages, while guaranteeing fresh bounds/locators
    // whenever any shadow face actually builds/rasterizes after a page mutation.
    constexpr uint32_t kMaxSingleIndirectCandidates = 65535u * 64u;
    if (candidateCount <= kMaxSingleIndirectCandidates) {
        auto& persistent = cache.persistent;
        const bool sameStructure = persistent.device == &device &&
            persistent.sourceOwner == casters.owner &&
            persistent.sourceParams == casters.parameters &&
            persistent.capacity >= candidateCount &&
            persistent.bindings == key.bindings &&
            persistent.skinBindings == key.skinBindings &&
            persistent.pageBufferBytes == key.pageBufferBytes &&
            persistent.bounds && persistent.locators && persistent.params && persistent.state && persistent.owner;
        if (!sameStructure) {
            auto bounds = device.createBuffer({
                .size = uint64_t(candidateCount) * sizeof(CasterClusterBounds),
                .structureStride = sizeof(CasterClusterBounds),
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::Device});
            if (!bounds) { return std::unexpected(bounds.error()); }
            auto locators = device.createBuffer({
                .size = uint64_t(candidateCount) * sizeof(StreamTriangleLocator),
                .structureStride = sizeof(StreamTriangleLocator),
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::Device});
            if (!locators) { return std::unexpected(locators.error()); }
            auto params = device.createBuffer({
                .size = sizeof(GeometryParameters),
                .structureStride = sizeof(GeometryParameters),
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload});
            if (!params) { return std::unexpected(params.error()); }
            auto stateBuf = device.createBuffer({
                .size = 5u * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device});
            if (!stateBuf) { return std::unexpected(stateBuf.error()); }
            if (!cache.zeroStateStaging) {
                auto staging = device.createBuffer({
                    .size = 5u * sizeof(uint32_t),
                    .structureStride = sizeof(uint32_t),
                    .usage = BufferUsageBits::TransferSource,
                    .memoryLocation = MemoryLocation::HostUpload});
                if (!staging) { return std::unexpected(staging.error()); }
                auto* dst = static_cast<uint32_t*>((*staging)->map());
                if (!dst) { return makeError(Error::Failure); }
                dst[0] = 0u; dst[1] = 1u; dst[2] = 1u; dst[3] = 0u; dst[4] = 0u;
                (*staging)->flush(); (*staging)->unmap();
                cache.zeroStateStaging = std::move(*staging);
            }
            std::shared_ptr<Buffer> boundsBuf = std::move(*bounds);
            std::shared_ptr<Buffer> locatorsBuf = std::move(*locators);
            std::shared_ptr<Buffer> paramsBuf = std::move(*params);
            std::shared_ptr<Buffer> stateShared = std::move(*stateBuf);
            auto srcSlice = cache.zeroStateStaging->slice({0u, 5u * sizeof(uint32_t)});
            auto dstSlice = stateShared->slice({0u, 5u * sizeof(uint32_t)});
            if (!srcSlice || !dstSlice) { return makeError(Error::Failure); }
            commands.hostWriteBarrier();
            if (auto r = commands.copyBuffer(*srcSlice, *dstSlice); !r) { return r; }
            if (auto r = commands.retainResource(cache.zeroStateStaging); !r) { return r; }

            auto sourceParamsLease = (*registry)->storageBuffer(*casters.parameters);
            if (!sourceParamsLease) { return std::unexpected(sourceParamsLease.error()); }
            auto boundsLease = (*registry)->storageBuffer(*boundsBuf);
            if (!boundsLease) { return std::unexpected(boundsLease.error()); }
            auto locatorsLease = (*registry)->storageBuffer(*locatorsBuf);
            if (!locatorsLease) { return std::unexpected(locatorsLease.error()); }
            auto paramsLease = (*registry)->storageBuffer(*paramsBuf);
            if (!paramsLease) { return std::unexpected(paramsLease.error()); }
            auto stateLease = (*registry)->storageBuffer(*stateShared);
            if (!stateLease) { return std::unexpected(stateLease.error()); }

            auto updatedParams = std::static_pointer_cast<CasterUploads>(casters.owner)->parameters;
            updatedParams.residentClusterBounds = boundsLease->shaderIndex();
            updatedParams.streamTriangleLocators = locatorsLease->shaderIndex();
            void* mapped = paramsBuf->map();
            if (!mapped) {
                log += "Unable to map VSM stream candidate cache parameters.\n";
                return makeError(Error::Failure);
            }
            std::memcpy(mapped, &updatedParams, sizeof(updatedParams));
            paramsBuf->flush({0, sizeof(updatedParams)});
            paramsBuf->unmap();

            auto owner = std::make_shared<CasterUploads>();
            owner->parameters = updatedParams;
            owner->sourceOwner = std::make_shared<StreamCandidateCache::PersistentRetainer>(
                StreamCandidateCache::PersistentRetainer{
                    .sourceOwner = casters.owner,
                    .bounds = boundsBuf,
                    .locators = locatorsBuf,
                    .params = paramsBuf,
                    .state = stateShared});

            persistent = StreamCandidateCache::PersistentSlot{
                .device = &device,
                .sourceOwner = casters.owner,
                .sourceParams = casters.parameters,
                .capacity = candidateCount,
                .bindings = key.bindings,
                .skinBindings = key.skinBindings,
                .pageBufferBytes = key.pageBufferBytes,
                .bounds = std::move(boundsBuf),
                .locators = std::move(locatorsBuf),
                .params = std::move(paramsBuf),
                .state = std::move(stateShared),
                .owner = std::move(owner),
                .leases = casters.leases,
                .jobLeases = casters.leases,
                .sourceParamsHandle = sourceParamsLease->shaderIndex(),
                .boundsHandle = boundsLease->shaderIndex(),
                .locatorsHandle = locatorsLease->shaderIndex(),
                .stateHandle = stateLease->shaderIndex(),
                .requiredSerial = 1u,
                .lastKey = key};
            persistent.leases.push_back(*boundsLease);
            persistent.leases.push_back(*locatorsLease);
            persistent.leases.push_back(*paramsLease);
            persistent.jobLeases.push_back(*boundsLease);
            persistent.jobLeases.push_back(*locatorsLease);
            persistent.jobLeases.push_back(*paramsLease);
            persistent.jobLeases.push_back(*sourceParamsLease);
            persistent.jobLeases.push_back(*stateLease);
        } else if (!(persistent.lastKey == key)) {
            if (++persistent.requiredSerial == 0u) { persistent.requiredSerial = 1u; }
            persistent.lastKey = key;
        }

        if (auto r = commands.retainResource(persistent.owner); !r) { return r; }
        for (const auto& lease : persistent.leases) {
            if (auto r = (*registry)->retain(commands, lease); !r) { return r; }
        }
        casters.parameters = persistent.params.get();
        casters.owner = persistent.owner;
        casters.leases = persistent.leases;
        casters.hasStreamCandidateCache = true;
        casters.streamCandidateJob = VirtualShadowMapStreamCandidateJob{
            .gatePipeline = cache.gatePipeline.get(),
            .preparePipeline = cache.pipeline.get(),
            .bounds = persistent.bounds.get(),
            .locators = persistent.locators.get(),
            .stateBuffer = persistent.state.get(),
            .sourceParamsHandle = persistent.sourceParamsHandle,
            .boundsHandle = persistent.boundsHandle,
            .locatorsHandle = persistent.locatorsHandle,
            .stateHandle = persistent.stateHandle,
            .candidateCount = candidateCount,
            .requiredSerial = persistent.requiredSerial,
            .retainer = persistent.owner,
            .leases = persistent.jobLeases};
        return {};
    }

    for (auto& slot : cache.slots) {
        std::erase_if(slot.completions, [](const GPUCompletionPoint& point) {
            return !point.valid() || point.isComplete() || point.isCancelled();
        });
    }

    if (completion.valid() && cache.activeSlot < cache.slots.size() && cache.valid && *cache.valid && cache.key == key) {
        auto& slot = cache.slots[cache.activeSlot];
        if (auto r = commands.retainResource(slot.owner); !r) { return r; }
        for (const auto& lease : slot.leases) {
            if (auto r = (*registry)->retain(commands, lease); !r) { return r; }
        }
        if (slot.completions.empty() || !slot.completions.back().sameSubmission(completion)) {
            slot.completions.push_back(completion);
        }
        casters.parameters = slot.params.get();
        casters.owner = slot.owner;
        casters.leases = slot.leases;
        casters.hasStreamCandidateCache = true;
        return {};
    }

    StreamCandidateCache::Slot ephemeralSlot;
    StreamCandidateCache::Slot* targetSlot = &ephemeralSlot;
    size_t targetIndex = SIZE_MAX;
    if (completion.valid()) {
        size_t reusableIndex = SIZE_MAX;
        size_t freeIndex = SIZE_MAX;
        for (size_t i = 0; i < cache.slots.size(); ++i) {
            if (!cache.slots[i].completions.empty()) { continue; }
            if (cache.slots[i].bounds && cache.slots[i].locators && cache.slots[i].params &&
                cache.slots[i].capacity >= candidateCount) {
                reusableIndex = i;
                break;
            }
            if (freeIndex == SIZE_MAX) { freeIndex = i; }
        }
        if (reusableIndex != SIZE_MAX) {
            targetIndex = reusableIndex;
        } else if (freeIndex != SIZE_MAX) {
            targetIndex = freeIndex;
        } else {
            targetIndex = cache.slots.size();
            cache.slots.emplace_back();
        }
        targetSlot = &cache.slots[targetIndex];
    }

    const bool reused = targetSlot->bounds && targetSlot->locators && targetSlot->params &&
        targetSlot->capacity >= candidateCount;
    if (!reused) {
        targetSlot->owner.reset();
        auto bounds = device.createBuffer({
            .size = uint64_t(candidateCount) * sizeof(CasterClusterBounds),
            .structureStride = sizeof(CasterClusterBounds),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device});
        if (!bounds) { return std::unexpected(bounds.error()); }
        auto locators = device.createBuffer({
            .size = uint64_t(candidateCount) * sizeof(StreamTriangleLocator),
            .structureStride = sizeof(StreamTriangleLocator),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device});
        if (!locators) { return std::unexpected(locators.error()); }
        auto params = device.createBuffer({
            .size = sizeof(GeometryParameters),
            .structureStride = sizeof(GeometryParameters),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostUpload});
        if (!params) { return std::unexpected(params.error()); }
        targetSlot->bounds = std::move(*bounds);
        targetSlot->locators = std::move(*locators);
        targetSlot->params = std::move(*params);
        targetSlot->capacity = candidateCount;
    }

    auto sourceParamsLease = (*registry)->storageBuffer(*casters.parameters);
    if (!sourceParamsLease) { return std::unexpected(sourceParamsLease.error()); }
    auto boundsLease = (*registry)->storageBuffer(*targetSlot->bounds);
    if (!boundsLease) { return std::unexpected(boundsLease.error()); }
    auto locatorsLease = (*registry)->storageBuffer(*targetSlot->locators);
    if (!locatorsLease) { return std::unexpected(locatorsLease.error()); }
    auto paramsLease = (*registry)->storageBuffer(*targetSlot->params);
    if (!paramsLease) { return std::unexpected(paramsLease.error()); }

    auto updatedParams = std::static_pointer_cast<CasterUploads>(casters.owner)->parameters;
    updatedParams.residentClusterBounds = boundsLease->shaderIndex();
    updatedParams.streamTriangleLocators = locatorsLease->shaderIndex();
    void* mapped = targetSlot->params->map();
    if (!mapped) {
        log += "Unable to map VSM stream candidate cache parameters.\n";
        return makeError(Error::Failure);
    }
    std::memcpy(mapped, &updatedParams, sizeof(updatedParams));
    targetSlot->params->flush({0, sizeof(updatedParams)});
    targetSlot->params->unmap();

    auto owner = std::make_shared<CasterUploads>();
    owner->parameters = updatedParams;
    owner->sourceOwner = std::make_shared<StreamCandidateCache::SlotRetainer>(StreamCandidateCache::SlotRetainer{
        .sourceOwner = casters.owner,
        .bounds = targetSlot->bounds,
        .locators = targetSlot->locators,
        .params = targetSlot->params});
    targetSlot->owner = owner;
    targetSlot->leases = casters.leases;
    targetSlot->leases.push_back(*boundsLease);
    targetSlot->leases.push_back(*locatorsLease);
    targetSlot->leases.push_back(*paramsLease);

    std::vector<ResourceLease> bindLeases = targetSlot->leases;
    bindLeases.push_back(*sourceParamsLease);
    if (auto r = commands.retainResource(targetSlot->owner); !r) { return r; }
    if (auto r = (*registry)->bind(commands, bindLeases); !r) { return r; }
    commands.hostWriteBarrier();

    if (reused) {
        const std::array<BufferBarrierDesc, 2> beforeWrite{
            BufferBarrierDesc{.buffer = targetSlot->bounds.get(),
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
            BufferBarrierDesc{.buffer = targetSlot->locators.get(),
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}}};
        if (auto r = commands.synchronize({.buffers = beforeWrite}); !r) { return r; }
    }

    {
        auto gpu = gpuProfiler ? gpuProfiler->profileScope(commands, "VSM prepare stream candidates") :
            RenderGraphExecutionContext::ProfileScope{};
        constexpr uint32_t kPrepareThreads = 64u;
        constexpr uint32_t kMaxPrepareGroups = 65535u;
        constexpr uint32_t kMaxPrepareChunk = kMaxPrepareGroups * kPrepareThreads;
        for (uint32_t candidateBase = 0u; candidateBase < candidateCount; candidateBase += kMaxPrepareChunk) {
            const uint32_t count = std::min(candidateCount - candidateBase, kMaxPrepareChunk);
            const uint32_t groups = (count + kPrepareThreads - 1u) / kPrepareThreads;
            const StreamCandidatePreparePush push{
                sourceParamsLease->shaderIndex(), boundsLease->shaderIndex(), locatorsLease->shaderIndex(),
                candidateCount, candidateBase};
            if (auto r = commands.bindExecution(cache.pipeline->execution(), &push, sizeof(push)); !r) { return r; }
            if (auto r = commands.dispatch(groups); !r) { return r; }
        }
    }

    const std::array<BufferBarrierDesc, 2> afterWrite{
        BufferBarrierDesc{.buffer = targetSlot->bounds.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderRead}},
        BufferBarrierDesc{.buffer = targetSlot->locators.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderRead}}};
    if (auto r = commands.synchronize({.buffers = afterWrite}); !r) { return r; }

    if (completion.valid()) {
        auto validityToken = std::make_shared<bool>(true);
        if (auto r = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(
                [] {}, [validityToken]() { *validityToken = false; })); !r) {
            return r;
        }
        targetSlot->completions.push_back(completion);
        cache.activeSlot = targetIndex;
        cache.key = key;
        cache.valid = std::move(validityToken);
    }

    casters.parameters = targetSlot->params.get();
    casters.owner = targetSlot->owner;
    casters.leases = targetSlot->leases;
    casters.hasStreamCandidateCache = true;
    return {};
}

} // namespace metallic::render
