#include "Runtime/Render/Subsystem/GPUScene.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <algorithm>
#include <bit>
#include <concepts>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace metallic::render {
namespace {

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

float4 lightBoundingSphere(const SceneLightRecord& record)
{
    const GPUPunctualLight& light = record.gpu;
    float4 sphere(light.positionRange[0], light.positionRange[1],
        light.positionRange[2], light.positionRange[3]);
    if (!record.enabled || light.directionType[3] != 2.0f || sphere.w <= 0.0f) {
        return sphere;
    }
    // UE FSphere::FromCone: range is radial attenuation distance, not cone
    // height. Bound the spherical sector while retaining the original GPU data.
    const double cosine = std::clamp(double(light.spot[1]), 0.0, 1.0);
    const double sine = std::sqrt(std::max(0.0, 1.0 - cosine * cosine));
    const double offset = cosine >= std::sqrt(0.5)
        ? double(sphere.w) / (2.0 * cosine) : double(sphere.w) * cosine;
    const double radius = cosine >= std::sqrt(0.5) ? offset : double(sphere.w) * sine;
    const double x = double(sphere.x) + light.directionType[0] * offset;
    const double y = double(sphere.y) + light.directionType[1] * offset;
    const double z = double(sphere.z) + light.directionType[2] * offset;
    const double maxFloat = std::numeric_limits<float>::max();
    if (std::abs(x) > maxFloat || std::abs(y) > maxFloat || std::abs(z) > maxFloat) {
        return sphere;
    }
    float4 result(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z), 0.0f);
    const double rounding = std::hypot(x - result.x, y - result.y, z - result.z);
    const double paddedRadius = radius + rounding +
        8.0 * std::numeric_limits<float>::epsilon() * sphere.w;
    if (paddedRadius > maxFloat) {
        return sphere;
    }
    result.w = std::nextafter(static_cast<float>(paddedRadius),
        std::numeric_limits<float>::infinity());
    return result;
}

bool lightIntersectsFrustum(const float4& sphere, const std::array<float4, 6>& planes)
{
    for (const float4& plane : planes) {
        const double length = std::hypot(double(plane.x), double(plane.y), double(plane.z));
        if (!std::isfinite(length) || length == 0.0 || !std::isfinite(plane.w)) {
            continue;
        }
        const double x = double(plane.x) * sphere.x;
        const double y = double(plane.y) * sphere.y;
        const double z = double(plane.z) * sphere.z;
        const double radius = double(sphere.w) * length;
        const double tolerance = 8.0 * std::numeric_limits<float>::epsilon() *
            (std::abs(x) + std::abs(y) + std::abs(z) + std::abs(plane.w) + radius);
        if (x + y + z + plane.w < -radius - tolerance) {
            return false;
        }
    }
    return true;
}

size_t bucketIndex(GPUSceneDrawBucket bucket)
{
    return static_cast<size_t>(bucket);
}

void hashBytes(uint64_t& hash, const void* data, size_t byteSize)
{
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t index = 0; index < byteSize; ++index) {
        hash ^= bytes[index];
        hash *= kFnvPrime;
    }
}

template <typename T>
void hashValue(uint64_t& hash, const T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    hashBytes(hash, &value, sizeof(value));
}

void hashValue(uint64_t& hash, const float2& value)
{
    hashValue(hash, value.x);
    hashValue(hash, value.y);
}

void hashValue(uint64_t& hash, const float3& value)
{
    hashValue(hash, value.x);
    hashValue(hash, value.y);
    hashValue(hash, value.z);
}

void hashValue(uint64_t& hash, const float4& value)
{
    hashValue(hash, value.x);
    hashValue(hash, value.y);
    hashValue(hash, value.z);
    hashValue(hash, value.w);
}

void hashString(uint64_t& hash, const std::string& value)
{
    hashValue(hash, value.size());
    hashBytes(hash, value.data(), value.size());
}

template <typename T>
void hashVector(uint64_t& hash, const std::vector<T>& values)
{
    hashValue(hash, values.size());
    if constexpr (
        std::same_as<T, float2> || std::same_as<T, float3> || std::same_as<T, float4>) {
        for (const T& value : values) {
            hashValue(hash, value);
        }
    } else {
        hashBytes(hash, values.data(), values.size() * sizeof(T));
    }
}

void hashBounds(uint64_t& hash, const scene::Bounds& bounds)
{
    hashValue(hash, bounds.min);
    hashValue(hash, bounds.max);
    hashValue(hash, bounds.valid);
}

void hashTextureInfo(uint64_t& hash, const scene::RenderTextureInfo& texture)
{
    hashValue(hash, texture.textureIndex);
    hashValue(hash, texture.texCoord);
    hashValue(hash, texture.uvTransform);
    hashValue(hash, texture.colorMetadata.semantic);
    hashValue(hash, texture.colorMetadata.source.primaries);
    hashValue(hash, texture.colorMetadata.source.whitePoint);
    hashValue(hash, texture.colorMetadata.source.transfer);
}

uint64_t geometryFingerprint(const scene::RenderPrimitive& primitive)
{
    uint64_t hash = kFnvOffsetBasis;
    hashValue(hash, primitive.mode);
    hashValue(hash, primitive.vertexCount);
    hashValue(hash, primitive.indexCount);
    hashValue(hash, primitive.triangleCount);
    hashBounds(hash, primitive.localBounds);
    hashVector(hash, primitive.positions);
    hashVector(hash, primitive.normals);
    hashVector(hash, primitive.tangents);
    hashVector(hash, primitive.texcoords0);
    hashValue(hash, primitive.hasAuthoredNormals);
    hashValue(hash, primitive.hasAuthoredTangents);
    hashVector(hash, primitive.indices);
    hashVector(hash, primitive.meshletClusters);
    hashVector(hash, primitive.meshletVertices);
    hashVector(hash, primitive.meshletTriangles);
    hashVector(hash, primitive.meshletLodLevels);
    hashVector(hash, primitive.meshletLodGroups);
    hashVector(hash, primitive.meshletLodClusters);
    hashVector(hash, primitive.meshletLodVertices);
    hashVector(hash, primitive.meshletLodTriangles);
    return hash;
}

uint64_t sourcePrimitiveFingerprint(const scene::RenderPrimitive& primitive)
{
    uint64_t hash = geometryFingerprint(primitive);
    hashValue(hash, primitive.meshIndex);
    hashValue(hash, primitive.primitiveIndex);
    hashValue(hash, primitive.materialIndex);
    return hash;
}

template <typename T>
bool sameVectorBytes(const std::vector<T>& lhs, const std::vector<T>& rhs)
{
    return lhs.size() == rhs.size() &&
        (lhs.empty() || std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(T)) == 0);
}

bool sameBounds(const scene::Bounds& lhs, const scene::Bounds& rhs)
{
    return std::memcmp(&lhs.min, &rhs.min, sizeof(lhs.min)) == 0 &&
        std::memcmp(&lhs.max, &rhs.max, sizeof(lhs.max)) == 0 &&
        lhs.valid == rhs.valid;
}

bool sameGeometryPayload(
    const scene::RenderPrimitive& lhs,
    const scene::RenderPrimitive& rhs)
{
    return lhs.mode == rhs.mode &&
        lhs.vertexCount == rhs.vertexCount &&
        lhs.indexCount == rhs.indexCount &&
        lhs.triangleCount == rhs.triangleCount &&
        sameBounds(lhs.localBounds, rhs.localBounds) &&
        sameVectorBytes(lhs.positions, rhs.positions) &&
        sameVectorBytes(lhs.normals, rhs.normals) &&
        sameVectorBytes(lhs.tangents, rhs.tangents) &&
        sameVectorBytes(lhs.texcoords0, rhs.texcoords0) &&
        lhs.hasAuthoredNormals == rhs.hasAuthoredNormals &&
        lhs.hasAuthoredTangents == rhs.hasAuthoredTangents &&
        sameVectorBytes(lhs.indices, rhs.indices) &&
        sameVectorBytes(lhs.meshletClusters, rhs.meshletClusters) &&
        sameVectorBytes(lhs.meshletVertices, rhs.meshletVertices) &&
        sameVectorBytes(lhs.meshletTriangles, rhs.meshletTriangles) &&
        sameVectorBytes(lhs.meshletLodLevels, rhs.meshletLodLevels) &&
        sameVectorBytes(lhs.meshletLodGroups, rhs.meshletLodGroups) &&
        sameVectorBytes(lhs.meshletLodClusters, rhs.meshletLodClusters) &&
        sameVectorBytes(lhs.meshletLodVertices, rhs.meshletLodVertices) &&
        sameVectorBytes(lhs.meshletLodTriangles, rhs.meshletLodTriangles);
}

uint64_t materialFingerprint(const scene::RenderMaterial& material, const scene::RenderMaterial& colors)
{
    uint64_t hash = kFnvOffsetBasis;
    hashString(hash, material.name);
    hashValue(hash, colors.baseColorFactor);
    hashValue(hash, material.metallicFactor);
    hashValue(hash, material.roughnessFactor);
    hashValue(hash, colors.emissiveFactor);
    hashValue(hash, material.alphaCutoff);
    hashString(hash, material.alphaMode);
    hashValue(hash, material.thinFabricGrazing);
    hashValue(hash, material.thinFabricDenier);
    hashValue(hash, material.toonSurfaceMask);
    // Presence affects opaque promotion. Parameter edits and replacements of an
    // existing program retain the bucket and do not require geometry rebuilds.
    hashValue(hash, !material.valueProgram.empty());
    hashValue(hash, material.doubleSided);
    hashValue(hash, material.normalTextureScale);
    hashValue(hash, material.displacementMagnitude);
    hashValue(hash, material.displacementCenter);
    hashTextureInfo(hash, material.displacementTexture);
    hashValue(hash, material.occlusionTextureStrength);
    hashValue(hash, material.specularFactor);
    hashValue(hash, material.specularColorFactor);
    hashValue(hash, material.unlit);
    hashTextureInfo(hash, material.specularTexture);
    hashTextureInfo(hash, material.specularColorTexture);
    hashValue(hash, material.transmissionFactor);
    hashValue(hash, material.ior);
    hashValue(hash, material.thicknessFactor);
    hashValue(hash, material.attenuationDistance);
    hashValue(hash, colors.attenuationColor);
    hashValue(hash, material.diffuseTransmissionFactor);
    hashValue(hash, colors.diffuseTransmissionColor);
    hashValue(hash, material.rtxcrHair);
    hashValue(hash, material.rtxcrHairFarField);
    hashValue(hash, static_cast<uint32_t>(material.rtxcrHairAbsorptionModel));
    hashValue(hash, material.rtxcrHairBaseColor);
    hashValue(hash, material.rtxcrHairMelanin);
    hashValue(hash, material.rtxcrHairMelaninRedness);
    hashValue(hash, material.rtxcrHairLongitudinalRoughness);
    hashValue(hash, material.rtxcrHairAzimuthalRoughness);
    hashValue(hash, material.rtxcrHairIor);
    hashValue(hash, material.rtxcrHairCuticleAngleDegrees);
    hashValue(hash, material.rtxcrHairDiffuseReflectionWeight);
    hashValue(hash, material.rtxcrHairDiffuseReflectionTint);
    hashTextureInfo(hash, material.baseColorTexture);
    hashTextureInfo(hash, material.metallicRoughnessTexture);
    hashTextureInfo(hash, material.normalTexture);
    hashTextureInfo(hash, material.occlusionTexture);
    hashTextureInfo(hash, material.emissiveTexture);
    hashTextureInfo(hash, material.transmissionTexture);
    hashTextureInfo(hash, material.thicknessTexture);
    hashTextureInfo(hash, material.diffuseTransmissionTexture);
    hashTextureInfo(hash, material.diffuseTransmissionColorTexture);
    return hash;
}

uint64_t renderNodeTopologyFingerprint(const scene::RenderNode& node)
{
    uint64_t hash = kFnvOffsetBasis;
    const uint32_t object = static_cast<uint32_t>(node.object);
    hashValue(hash, object);
    hashValue(hash, node.nodeIndex);
    hashValue(hash, node.renderPrimitiveIndex);
    hashValue(hash, node.materialIndex);
    return hash;
}

bool validateDrawablePrimitive(
    const scene::RenderPrimitive& primitive,
    uint32_t sourceRenderPrimitiveIndex,
    GPUSceneInvalidPrimitiveDiagnostic& diagnostic)
{
    diagnostic = GPUSceneInvalidPrimitiveDiagnostic{
        .sourceRenderPrimitiveIndex = sourceRenderPrimitiveIndex,
    };
    if (primitive.mode != 4) {
        diagnostic.reason = GPUSceneInvalidPrimitiveReason::UnsupportedMode;
        return false;
    }
    if (primitive.positions.empty()) {
        if (primitive.vertexCount < 3 || !primitive.localBounds.valid || !primitive.positions.empty()) {
            diagnostic.reason = GPUSceneInvalidPrimitiveReason::InsufficientVertices;
            return false;
        }
        if (primitive.indexCount < 3 || primitive.indexCount % 3 != 0 || !primitive.indices.empty()) {
            diagnostic.reason = GPUSceneInvalidPrimitiveReason::IndexCountNotMultipleOfThree;
            return false;
        }
        return true;
    }
    if (primitive.positions.size() < 3) {
        diagnostic.reason = GPUSceneInvalidPrimitiveReason::InsufficientVertices;
        return false;
    }
    if (primitive.indexCount % 3 != 0 || primitive.indices.size() % 3 != 0) {
        diagnostic.reason = GPUSceneInvalidPrimitiveReason::IndexCountNotMultipleOfThree;
        return false;
    }
    for (uint64_t indexOffset = 0; indexOffset < primitive.indices.size(); ++indexOffset) {
        const uint32_t vertexIndex = primitive.indices[static_cast<size_t>(indexOffset)];
        if (vertexIndex >= primitive.positions.size()) {
            diagnostic.reason = GPUSceneInvalidPrimitiveReason::IndexOutOfRange;
            diagnostic.indexOffset = indexOffset;
            diagnostic.vertexIndex = vertexIndex;
            return false;
        }
    }
    return primitive.indices.empty() || primitive.indices.size() >= 3;
}

float4 localBoundingSphere(const scene::Bounds& bounds)
{
    if (!bounds.valid) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float3 center = bounds.center();
    return float4(center.x, center.y, center.z, std::max(bounds.radius(), 0.0f));
}

uint64_t geometrySourceKey(const scene::RenderPrimitive& primitive)
{
    return (static_cast<uint64_t>(static_cast<uint32_t>(primitive.meshIndex)) << 32u) |
        static_cast<uint32_t>(primitive.primitiveIndex);
}

bool hasDeduplicationKey(const scene::RenderPrimitive& primitive)
{
    return primitive.meshIndex >= 0 && primitive.primitiveIndex >= 0;
}

template <typename Id>
Id mappedId(const std::vector<Id>& mapping, uint32_t index)
{
    return index < mapping.size() ? mapping[index] : Id{};
}

bool normalizeBufferView(
    GPUSceneBufferView& view,
    uint32_t generation,
    uint64_t revision)
{
    if (view.generation == 0) {
        view.generation = generation;
    }
    if (view.revision == 0) {
        view.revision = revision;
    }
    return view.validFor(generation, revision);
}

bool emptyBufferView(const GPUSceneBufferView& view)
{
    return view.buffer == nullptr && view.size == 0;
}

bool normalizeOptionalBufferView(
    GPUSceneBufferView& view,
    uint32_t generation,
    uint64_t revision)
{
    return emptyBufferView(view) || normalizeBufferView(view, generation, revision);
}

bool optionalBufferViewValidFor(
    const GPUSceneBufferView& view,
    uint32_t generation,
    uint64_t revision)
{
    return emptyBufferView(view) || view.validFor(generation, revision);
}

} // namespace

const char* gpuSceneDrawBucketName(GPUSceneDrawBucket bucket)
{
    switch (bucket) {
    case GPUSceneDrawBucket::OpaqueSingleSided:
        return "opaque-single-sided";
    case GPUSceneDrawBucket::OpaqueDoubleSided:
        return "opaque-double-sided";
    case GPUSceneDrawBucket::MaskedSingleSided:
        return "masked-single-sided";
    case GPUSceneDrawBucket::MaskedDoubleSided:
        return "masked-double-sided";
    case GPUSceneDrawBucket::Blend:
        return "blend";
    case GPUSceneDrawBucket::Count:
        break;
    }
    return "invalid";
}

GPUSceneDrawBucket classifyGPUSceneMaterial(const scene::RenderMaterial& material, bool constantAlphaOpaque)
{
    const bool effectiveOpaque = constantAlphaOpaque &&
        material.baseColorTexture.textureIndex < 0 && material.baseColorFactor.w >= 1.0f &&
        material.valueProgram.empty();
    // A custom program can reject coverage even with constant base alpha one.
    // Conservatively retain MASK/BLEND for Surface-only programs too; this layer
    // does not parse Value IR and must not bypass authored coverage semantics.
    if (material.alphaMode == "BLEND" && !effectiveOpaque) {
        return GPUSceneDrawBucket::Blend;
    }
    if (material.alphaMode == "MASK" && !(effectiveOpaque && material.alphaCutoff <= 1.0f)) {
        return material.doubleSided
            ? GPUSceneDrawBucket::MaskedDoubleSided
            : GPUSceneDrawBucket::MaskedSingleSided;
    }
    return material.doubleSided
        ? GPUSceneDrawBucket::OpaqueDoubleSided
        : GPUSceneDrawBucket::OpaqueSingleSided;
}

GPUSceneSourceView GPUSceneSourceView::fromScene(
    const scene::Scene& scene,
    uint64_t externalRevision,
    std::span<const scene::PunctualLight> virtualLights)
{
    const scene::SceneGraph& graph = scene.sceneGraph();
    return GPUSceneSourceView{
        .renderPrimitives = scene.renderPrimitives(),
        .renderNodes = scene.renderNodes(),
        .materials = scene.materials(),
        .lifetimeRevision = graph.lifetimeRevision(),
        .structuralRevision = graph.structuralRevision(),
        .contentRevision = graph.contentRevision(),
        .transformRevision = scene.transformRevision(),
        .visibilityRevision = scene.visibilityRevision(),
        .externalRevision = externalRevision,
        .renderLights = scene.lights(),
        .virtualLights = virtualLights,
        .constantAlphaOpaque = true,
        .materialRevision = scene.materialRevision(),
        .materialProgramRevision = scene.materialProgramRevision(),
    };
}

std::span<const GPUSceneInstanceId> GPUSceneDrawSet::instancesForBucket(
    GPUSceneDrawBucket bucket) const
{
    const size_t index = bucketIndex(bucket);
    return index < buckets.size() ? std::span<const GPUSceneInstanceId>(buckets[index])
                                  : std::span<const GPUSceneInstanceId>();
}

bool GPUSceneBufferView::valid() const
{
    if (buffer == nullptr || size == 0 || structureStride == 0 ||
        generation == 0 || revision == 0) {
        return false;
    }
    const BufferDesc& bufferDesc = buffer->desc();
    if (offset > bufferDesc.size || size > bufferDesc.size - offset ||
        size % structureStride != 0 ||
        (bufferDesc.structureStride != 0 &&
            bufferDesc.structureStride != structureStride)) {
        return false;
    }
    return true;
}

bool GPUSceneBufferView::validFor(
    uint32_t expectedGeneration,
    uint64_t expectedRevision) const
{
    return generation == expectedGeneration && revision == expectedRevision && valid();
}

bool GPUSceneGlobalBufferViews::validFor(
    uint32_t generation,
    uint64_t revision) const
{
    return drawSetGeneration == generation && drawSetRevision == revision &&
        geometries.validFor(generation, revision) &&
        materials.validFor(generation, revision) &&
        instances.validFor(generation, revision) &&
        drawKeys.validFor(generation, revision) &&
        optionalBufferViewValidFor(drawInstanceIds, generation, revision) &&
        optionalBufferViewValidFor(descriptorRemap, generation, revision);
}

bool GPUSceneConsumerBindings::validFor(const GPUSceneGlobalBufferViews& views) const
{
    if (drawSetGeneration == 0 ||
        drawSetGeneration != views.drawSetGeneration ||
        !views.validFor(views.drawSetGeneration, views.drawSetRevision)) {
        return false;
    }

    const std::array<const GPUSceneBufferView*, kGPUSceneGlobalBufferKindCount> bufferViews{
        &views.geometries,
        &views.materials,
        &views.instances,
        &views.drawKeys,
        &views.drawInstanceIds,
        &views.descriptorRemap,
    };
    for (size_t index = 0; index < bufferViews.size(); ++index) {
        const bool required = !emptyBufferView(*bufferViews[index]);
        if (required != buffers[index].valid()) {
            return false;
        }
    }
    return true;
}

bool GPUSceneVisibleGPUResources::validFor(
    uint32_t generation,
    uint64_t revision) const
{
    if (sourceDrawSetGeneration != generation ||
        sourceDrawSetRevision != revision ||
        !sourceView.valid() ||
        !instanceVisibilityStates.validFor(generation, revision) ||
        !optionalBufferViewValidFor(visibleInstanceIds, generation, revision) ||
        !optionalBufferViewValidFor(visibleInstanceCounter, generation, revision) ||
        hzb.width == 0 || hzb.height == 0 || hzb.mipCount == 0 ||
        hzb.writeIndex >= hzb.history.size()) {
        return false;
    }
    for (const GPUSceneCullPhaseGPUView& phase : phases) {
        if (!phase.visibleMeshletIds.validFor(generation, revision)) {
            return false;
        }
        const uint64_t visibleMeshletElementCount =
            phase.visibleMeshletIds.size / phase.visibleMeshletIds.structureStride;
        for (const GPUSceneBucketGPUView& bucket : phase.buckets) {
            if (bucket.visibleMeshletCapacity == 0 ||
                bucket.visibleMeshletOffset > visibleMeshletElementCount ||
                bucket.visibleMeshletCapacity >
                    visibleMeshletElementCount - bucket.visibleMeshletOffset ||
                !bucket.indirectArguments.validFor(generation, revision) ||
                !bucket.overflow.validFor(generation, revision)) {
                return false;
            }
        }
    }
    return std::ranges::all_of(
        hzb.history,
        [generation, revision](const GPUSceneBufferView& history) {
            return history.validFor(generation, revision);
        });
}

std::span<const GPUSceneInstanceId> GPUSceneVisibleDrawSet::instancesForBucket(
    GPUSceneDrawBucket bucket) const
{
    const size_t index = bucketIndex(bucket);
    return index < buckets.size() ? std::span<const GPUSceneInstanceId>(buckets[index])
                                  : std::span<const GPUSceneInstanceId>();
}

void GPUScene::setDefaultFrameSlotCount(uint32_t frameSlotCount)
{
    defaultFrameSlotCount_ = std::max(frameSlotCount, 1u);
}

uint32_t GPUScene::advanceGeneration(uint32_t generation)
{
    ++generation;
    return generation == 0 ? 1 : generation;
}

void GPUScene::advanceVisibilityVersion()
{
    ++visibilityVersion_;
    if (visibilityVersion_ == 0) {
        visibilityVersion_ = 1;
    }
    unfilteredCacheGeneration_ = 0;
    unfilteredCacheVisibilityVersion_ = 0;
}

void GPUScene::invalidateSourceIds()
{
    geometryGeneration_ = advanceGeneration(geometryGeneration_);
    materialGeneration_ = advanceGeneration(materialGeneration_);
    instanceGeneration_ = advanceGeneration(instanceGeneration_);
    lightGeneration_ = advanceGeneration(lightGeneration_);
    drawSetGeneration_ = advanceGeneration(drawSetGeneration_);
    advanceVisibilityVersion();
    geometries_.clear();
    materials_.clear();
    instances_.clear();
    lights_.clear();
    pendingHistoryInstances_.clear();
    unfilteredVisibleInstances_.clear();
    for (auto& bucket : unfilteredVisibleBuckets_) {
        bucket.clear();
    }
    drawSet_.lights.clear();
    drawSet_.lightGeneration = 0;
    drawSet_.lightRevision = 0;
    invalidateVisibleLights();
    geometryForRenderPrimitive_.clear();
    materialForSourceMaterial_.clear();
    instanceForRenderNode_.clear();
    instancesForObject_.clear();
    invalidPrimitiveDiagnostics_.clear();
    fallbackMaterial_ = {};
}

Result<> GPUScene::rebuild(const GPUSceneSourceView& source, std::string& log)
{
    if (source.renderPrimitives.size() > std::numeric_limits<uint32_t>::max() ||
        source.renderNodes.size() > std::numeric_limits<uint32_t>::max() ||
        source.materials.size() > std::numeric_limits<uint32_t>::max()) {
        log = "GPUScene source exceeds 32-bit generational ID capacity";
        return makeError(Error::OutOfMemory);
    }

    const uint64_t fullRebuildCount = stats_.fullRebuildCount + 1;
    const uint64_t incrementalSyncCount = stats_.incrementalSyncCount;
    const uint64_t unchangedSyncCount = stats_.unchangedSyncCount;
    const uint32_t viewCount = stats_.viewCount;
    invalidateSourceIds();
    stats_ = {};
    stats_.fullRebuildCount = fullRebuildCount;
    stats_.incrementalSyncCount = incrementalSyncCount;
    stats_.unchangedSyncCount = unchangedSyncCount;
    stats_.viewCount = viewCount;

    geometryForRenderPrimitive_.resize(source.renderPrimitives.size());
    materialForSourceMaterial_.resize(source.materials.size());
    instanceForRenderNode_.resize(source.renderNodes.size());
    primitiveFingerprints_.resize(source.renderPrimitives.size());
    materialFingerprints_.resize(source.materials.size());
    renderNodeTopologyFingerprints_.resize(source.renderNodes.size());

    std::vector<bool> drawablePrimitives(source.renderPrimitives.size(), false);
    for (uint32_t index = 0; index < source.renderPrimitives.size(); ++index) {
        GPUSceneInvalidPrimitiveDiagnostic diagnostic;
        drawablePrimitives[index] = validateDrawablePrimitive(
            source.renderPrimitives[index],
            index,
            diagnostic);
        if (drawablePrimitives[index]) {
            continue;
        }
        ++stats_.invalidPrimitiveCount;
        if (diagnostic.reason ==
            GPUSceneInvalidPrimitiveReason::IndexCountNotMultipleOfThree) {
            ++stats_.invalidIndexCountPrimitiveCount;
        } else if (diagnostic.reason == GPUSceneInvalidPrimitiveReason::IndexOutOfRange) {
            ++stats_.outOfRangeIndexPrimitiveCount;
        }
        invalidPrimitiveDiagnostics_.push_back(diagnostic);
    }

    materials_.reserve(source.materials.size() + 1);
    for (uint32_t index = 0; index < source.materials.size(); ++index) {
        const scene::RenderMaterial& material = source.materials[index];
        const GPUSceneMaterialId id{
            .index = static_cast<uint32_t>(materials_.size()),
            .generation = materialGeneration_,
        };
        const uint64_t fingerprint = materialFingerprint(material, material);
        materials_.push_back(GPUSceneMaterialRecord{
            .id = id,
            .sourceMaterialIndex = static_cast<int32_t>(index),
            .material = material,
            .bucket = classifyGPUSceneMaterial(material, source.constantAlphaOpaque),
            .payloadFingerprint = fingerprint,
        });
        materialForSourceMaterial_[index] = id;
        materialFingerprints_[index] = fingerprint;
    }

    auto ensureFallbackMaterial = [&]() {
        if (fallbackMaterial_) {
            return fallbackMaterial_;
        }
        scene::RenderMaterial fallback;
        fallback.name = "GPUScene fallback material";
        const GPUSceneMaterialId id{
            .index = static_cast<uint32_t>(materials_.size()),
            .generation = materialGeneration_,
        };
        materials_.push_back(GPUSceneMaterialRecord{
            .id = id,
            .material = fallback,
            .bucket = classifyGPUSceneMaterial(fallback),
            .payloadFingerprint = materialFingerprint(fallback, fallback),
            .fallback = true,
        });
        fallbackMaterial_ = id;
        return id;
    };

    for (uint32_t index = 0; index < source.renderPrimitives.size(); ++index) {
        primitiveFingerprints_[index] = sourcePrimitiveFingerprint(source.renderPrimitives[index]);
    }
    for (uint32_t index = 0; index < source.renderNodes.size(); ++index) {
        renderNodeTopologyFingerprints_[index] =
            renderNodeTopologyFingerprint(source.renderNodes[index]);
    }

    std::unordered_map<uint64_t, std::vector<GPUSceneGeometryId>> geometryCandidates;
    geometries_.reserve(source.renderPrimitives.size());
    instances_.reserve(source.renderNodes.size());

    auto geometryForPrimitive = [&](uint32_t sourceIndex) {
        GPUSceneGeometryId& mapped = geometryForRenderPrimitive_[sourceIndex];
        if (mapped) {
            return mapped;
        }
        const scene::RenderPrimitive& primitive = source.renderPrimitives[sourceIndex];
        const uint64_t fingerprint = geometryFingerprint(primitive);
        std::vector<GPUSceneGeometryId>* candidates = nullptr;
        if (hasDeduplicationKey(primitive)) {
            candidates = &geometryCandidates[geometrySourceKey(primitive)];
            for (GPUSceneGeometryId candidateId : *candidates) {
                const GPUSceneGeometryRecord& candidate = geometries_[candidateId.index];
                const scene::RenderPrimitive& canonical =
                    source.renderPrimitives[static_cast<uint32_t>(candidate.sourceRenderPrimitiveIndex)];
                if (candidate.payloadFingerprint == fingerprint &&
                    sameGeometryPayload(canonical, primitive)) {
                    mapped = candidateId;
                    ++stats_.deduplicatedGeometryCount;
                    return mapped;
                }
            }
            if (!candidates->empty()) {
                ++stats_.geometryPayloadConflictCount;
            }
        }

        mapped = GPUSceneGeometryId{
            .index = static_cast<uint32_t>(geometries_.size()),
            .generation = geometryGeneration_,
        };
        geometries_.push_back(GPUSceneGeometryRecord{
            .id = mapped,
            .sourceRenderPrimitiveIndex = static_cast<int32_t>(sourceIndex),
            .meshIndex = primitive.meshIndex,
            .primitiveIndex = primitive.primitiveIndex,
            .mode = primitive.mode,
            .vertexCount = primitive.vertexCount,
            .indexCount = primitive.indexCount,
            .triangleCount = primitive.triangleCount,
            .localBounds = primitive.localBounds,
            .payloadFingerprint = fingerprint,
        });
        if (candidates != nullptr) {
            candidates->push_back(mapped);
        }
        return mapped;
    };

    for (uint32_t renderNodeIndex = 0; renderNodeIndex < source.renderNodes.size(); ++renderNodeIndex) {
        const scene::RenderNode& node = source.renderNodes[renderNodeIndex];
        if (node.renderPrimitiveIndex < 0 ||
            static_cast<size_t>(node.renderPrimitiveIndex) >= source.renderPrimitives.size()) {
            ++stats_.skippedRenderNodeCount;
            continue;
        }
        const uint32_t primitiveIndex = static_cast<uint32_t>(node.renderPrimitiveIndex);
        const scene::RenderPrimitive& primitive = source.renderPrimitives[primitiveIndex];
        if (!drawablePrimitives[primitiveIndex]) {
            ++stats_.skippedRenderNodeCount;
            continue;
        }

        GPUSceneMaterialId materialId;
        int32_t sourceMaterialIndex = node.materialIndex;
        if (sourceMaterialIndex < 0) {
            sourceMaterialIndex = primitive.materialIndex;
        }
        if (sourceMaterialIndex >= 0 &&
            static_cast<size_t>(sourceMaterialIndex) < materialForSourceMaterial_.size()) {
            materialId = materialForSourceMaterial_[static_cast<size_t>(sourceMaterialIndex)];
        } else {
            sourceMaterialIndex = scene::kInvalidSceneIndex;
            materialId = ensureFallbackMaterial();
        }

        const GPUSceneGeometryId geometryId = geometryForPrimitive(primitiveIndex);
        const GPUSceneDrawBucket bucket = materials_[materialId.index].bucket;
        const GPUSceneInstanceId id{
            .index = static_cast<uint32_t>(instances_.size()),
            .generation = instanceGeneration_,
        };
        instances_.push_back(GPUSceneInstanceRecord{
            .id = id,
            .sourceRenderNodeIndex = static_cast<int32_t>(renderNodeIndex),
            .sourceObject = node.object,
            .sourceNodeIndex = node.nodeIndex,
            .sourceRenderPrimitiveIndex = node.renderPrimitiveIndex,
            .sourceMaterialIndex = sourceMaterialIndex,
            .geometry = geometryId,
            .material = materialId,
            .drawKey = GPUSceneDrawKey{
                .bucket = bucket,
                .material = materialId,
                .geometry = geometryId,
            },
            .worldMatrix = node.worldMatrix,
            .previousWorldMatrix = node.worldMatrix,
            .localBoundingSphere = localBoundingSphere(
                geometries_[geometryId.index].localBounds),
            .transformRevision = node.transformRevision,
            .visible = node.visible,
        });
        instanceForRenderNode_[renderNodeIndex] = id;
        instancesForObject_[static_cast<uint32_t>(node.object)].push_back(id);
    }

    sourceLifetimeRevision_ = source.lifetimeRevision;
    sourceStructuralRevision_ = source.structuralRevision;
    sourceContentRevision_ = source.contentRevision;
    sourceMaterialRevision_ = source.materialRevision;
    sourceTransformRevision_ = source.transformRevision;
    sourceVisibilityRevision_ = source.visibilityRevision;
    sourceExternalRevision_ = source.externalRevision;
    hasSource_ = true;
    sourceConstantAlphaOpaque_ = source.constantAlphaOpaque;
    syncLights(source.renderLights, source.virtualLights);
    rebuildDrawSet();
    invalidateGpuResources();
    if (!invalidPrimitiveDiagnostics_.empty()) {
        if (!log.empty() && log.back() != '\n') {
            log.push_back('\n');
        }
        log += "GPUScene skipped " +
            std::to_string(invalidPrimitiveDiagnostics_.size()) +
            " invalid triangle primitive payload(s)";
    }
    return {};
}

GPUSceneSyncResult GPUScene::sync(const GPUSceneSourceView& source)
{
    if (!hasSource_ || source.constantAlphaOpaque != sourceConstantAlphaOpaque_ ||
        source.renderPrimitives.size() != primitiveFingerprints_.size() ||
        source.materials.size() != materialFingerprints_.size() ||
        source.renderNodes.size() != renderNodeTopologyFingerprints_.size() ||
        source.lifetimeRevision != sourceLifetimeRevision_) {
        return GPUSceneSyncResult::RebuildRequired;
    }

    const bool validateContent =
        source.structuralRevision != sourceStructuralRevision_ ||
        source.contentRevision != sourceContentRevision_ ||
        source.externalRevision != sourceExternalRevision_;
    struct MaterialEdit { uint32_t index; uint64_t fingerprint; };
    std::vector<MaterialEdit> materialEdits;
    if (validateContent) {
        for (uint32_t index = 0; index < source.renderPrimitives.size(); ++index) {
            if (sourcePrimitiveFingerprint(source.renderPrimitives[index]) !=
                primitiveFingerprints_[index]) {
                return GPUSceneSyncResult::RebuildRequired;
            }
        }
        for (uint32_t index = 0; index < source.renderNodes.size(); ++index) {
            if (renderNodeTopologyFingerprint(source.renderNodes[index]) !=
                renderNodeTopologyFingerprints_[index]) {
                return GPUSceneSyncResult::RebuildRequired;
            }
        }
    }
    if (validateContent || source.materialRevision != sourceMaterialRevision_) {
        const bool parametersOnly = !validateContent && source.materialProgramRevision <= sourceMaterialRevision_ &&
            sourceMaterialRevision_ < source.materialRevision;
        for (uint32_t index = 0; index < source.materials.size(); ++index) {
            const auto& material = source.materials[index];
            const uint64_t fingerprint = materialFingerprint(material, material);
            if (fingerprint == materialFingerprints_[index]) { continue; }
            // An alpha edit can promote a draw to opaque. Culling and toon flags
            // are also carried by instance records. Validate before publication.
            const auto& previous = materials_[materialForSourceMaterial_[index].index];
            if (parametersOnly) {
                if (classifyGPUSceneMaterial(material, source.constantAlphaOpaque) != previous.bucket ||
                    material.toonSurfaceMask != previous.material.toonSurfaceMask) {
                    return GPUSceneSyncResult::RebuildRequired;
                }
            } else if (material.baseColorFactor.w != previous.material.baseColorFactor.w ||
                materialFingerprint(material, previous.material) != materialFingerprints_[index]) {
                return GPUSceneSyncResult::RebuildRequired;
            }
            materialEdits.push_back({index, fingerprint});
        }
    }

    for (const auto& edit : materialEdits) {
        auto& record = materials_[materialForSourceMaterial_[edit.index].index];
        record.material = source.materials[edit.index];
        record.payloadFingerprint = edit.fingerprint;
        materialFingerprints_[edit.index] = edit.fingerprint;
    }
    const bool transformsChanged = validateContent ||
        source.transformRevision != sourceTransformRevision_;
    const bool visibilityChanged = validateContent ||
        source.visibilityRevision != sourceVisibilityRevision_;
    bool updated = false;
    bool historyUpdated = false;
    bool instanceVisibilityChanged = false;
    if (transformsChanged) {
        pendingHistoryInstances_.clear();
        for (uint32_t renderNodeIndex = 0; renderNodeIndex < source.renderNodes.size(); ++renderNodeIndex) {
            const GPUSceneInstanceId id = instanceForRenderNode_[renderNodeIndex];
            if (!id) {
                continue;
            }
            GPUSceneInstanceRecord& instance = instances_[id.index];
            if (instance.hasDynamicTransformOverride) {
                continue;
            }
            const scene::RenderNode& node = source.renderNodes[renderNodeIndex];
            if (instance.transformRevision != node.transformRevision ||
                std::memcmp(&instance.worldMatrix, &node.worldMatrix, sizeof(float4x4)) != 0) {
                instance.previousWorldMatrix = instance.worldMatrix;
                instance.worldMatrix = node.worldMatrix;
                instance.transformRevision = node.transformRevision;
                updated = true;
                if (std::memcmp(
                        &instance.previousWorldMatrix,
                        &instance.worldMatrix,
                        sizeof(float4x4)) != 0) {
                    pendingHistoryInstances_.push_back(id.index);
                }
            } else if (std::memcmp(
                           &instance.previousWorldMatrix,
                           &instance.worldMatrix,
                           sizeof(float4x4)) != 0) {
                instance.previousWorldMatrix = instance.worldMatrix;
                historyUpdated = true;
            }
            if (visibilityChanged && instance.visible != node.visible) {
                instance.visible = node.visible;
                instanceVisibilityChanged = true;
                updated = true;
            }
        }
    } else {
        if (!pendingHistoryInstances_.empty()) {
            for (uint32_t instanceIndex : pendingHistoryInstances_) {
                if (instanceIndex >= instances_.size()) {
                    continue;
                }
                GPUSceneInstanceRecord& instance = instances_[instanceIndex];
                if (instance.hasDynamicTransformOverride) {
                    continue;
                }
                if (std::memcmp(
                        &instance.previousWorldMatrix,
                        &instance.worldMatrix,
                        sizeof(float4x4)) != 0) {
                    instance.previousWorldMatrix = instance.worldMatrix;
                    historyUpdated = true;
                }
            }
            pendingHistoryInstances_.clear();
        }
        if (visibilityChanged) {
            for (uint32_t renderNodeIndex = 0; renderNodeIndex < source.renderNodes.size(); ++renderNodeIndex) {
                const GPUSceneInstanceId id = instanceForRenderNode_[renderNodeIndex];
                if (!id) {
                    continue;
                }
                GPUSceneInstanceRecord& instance = instances_[id.index];
                if (instance.hasDynamicTransformOverride) {
                    continue;
                }
                const scene::RenderNode& node = source.renderNodes[renderNodeIndex];
                if (instance.visible != node.visible) {
                    instance.visible = node.visible;
                    instanceVisibilityChanged = true;
                    updated = true;
                }
            }
        }
    }
    if (instanceVisibilityChanged) {
        advanceVisibilityVersion();
    }

    sourceLifetimeRevision_ = source.lifetimeRevision;
    sourceStructuralRevision_ = source.structuralRevision;
    sourceContentRevision_ = source.contentRevision;
    sourceMaterialRevision_ = source.materialRevision;
    sourceTransformRevision_ = source.transformRevision;
    sourceVisibilityRevision_ = source.visibilityRevision;
    sourceExternalRevision_ = source.externalRevision;
    const bool lightingUpdated = syncLights(source.renderLights, source.virtualLights);
    if (!updated && !historyUpdated && materialEdits.empty()) {
        if (lightingUpdated) {
            return GPUSceneSyncResult::LightingUpdated;
        }
        ++stats_.unchangedSyncCount;
        return GPUSceneSyncResult::Unchanged;
    }

    drawSet_.revision = nextDrawSetRevision_++;
    if (nextDrawSetRevision_ == 0) {
        nextDrawSetRevision_ = 1;
    }
    if (updated || historyUpdated) { drawSet_.tableRevisions.instances = drawSet_.revision; }
    if (!materialEdits.empty()) { drawSet_.tableRevisions.materials = drawSet_.revision; }
    stats_.drawSetRevision = drawSet_.revision;
    ++stats_.incrementalSyncCount;
    if (updated || !materialEdits.empty()) {
        ++temporalHistoryEpoch_;
        if (temporalHistoryEpoch_ == 0) {
            temporalHistoryEpoch_ = 1;
        }
    }
    invalidateVisibleDrawSets();
    invalidateGpuResources();
    return updated || !materialEdits.empty() ? GPUSceneSyncResult::Updated : GPUSceneSyncResult::HistoryUpdated;
}

bool GPUScene::setDynamicInstanceTransform(
    uint32_t renderNodeIndex,
    const float4x4& worldMatrix,
    const float4x4& previousWorldMatrix,
    bool visible)
{
    if (renderNodeIndex >= instanceForRenderNode_.size()) {
        return false;
    }
    const GPUSceneInstanceId id = instanceForRenderNode_[renderNodeIndex];
    if (!id || id.index >= instances_.size()) {
        return false;
    }
    GPUSceneInstanceRecord& instance = instances_[id.index];
    const bool changed = !instance.hasDynamicTransformOverride ||
        instance.visible != visible ||
        std::memcmp(&instance.worldMatrix, &worldMatrix, sizeof(float4x4)) != 0 ||
        std::memcmp(&instance.previousWorldMatrix, &previousWorldMatrix, sizeof(float4x4)) != 0;
    if (!changed) {
        return false;
    }
    const bool visibilityChanged = instance.visible != visible;
    instance.worldMatrix = worldMatrix;
    instance.previousWorldMatrix = previousWorldMatrix;
    instance.visible = visible;
    instance.hasDynamicTransformOverride = true;
    if (visibilityChanged) {
        advanceVisibilityVersion();
    }

    drawSet_.revision = nextDrawSetRevision_++;
    if (nextDrawSetRevision_ == 0) {
        nextDrawSetRevision_ = 1;
    }
    drawSet_.tableRevisions.instances = drawSet_.revision;
    stats_.drawSetRevision = drawSet_.revision;
    ++stats_.incrementalSyncCount;
    invalidateVisibleDrawSets();
    invalidateGpuResources();
    return true;
}

bool GPUScene::clearDynamicInstanceTransforms(const scene::Scene* restoreFromScene)
{
    bool anyCleared = false;
    for (GPUSceneInstanceRecord& instance : instances_) {
        if (!instance.hasDynamicTransformOverride) {
            continue;
        }
        instance.hasDynamicTransformOverride = false;
        if (restoreFromScene != nullptr &&
            instance.sourceRenderNodeIndex >= 0 &&
            static_cast<size_t>(instance.sourceRenderNodeIndex) < restoreFromScene->renderNodes().size()) {
            const auto& node = restoreFromScene->renderNodes()[static_cast<size_t>(instance.sourceRenderNodeIndex)];
            instance.worldMatrix = node.worldMatrix;
            instance.previousWorldMatrix = node.worldMatrix;
            instance.visible = node.visible;
            instance.transformRevision = node.transformRevision;
        }
        anyCleared = true;
    }
    if (!anyCleared) {
        return false;
    }
    advanceVisibilityVersion();
    drawSet_.revision = nextDrawSetRevision_++;
    if (nextDrawSetRevision_ == 0) {
        nextDrawSetRevision_ = 1;
    }
    drawSet_.tableRevisions.instances = drawSet_.revision;
    stats_.drawSetRevision = drawSet_.revision;
    ++stats_.incrementalSyncCount;
    invalidateVisibleDrawSets();
    invalidateGpuResources();
    return true;
}

bool GPUScene::syncLights(std::span<const scene::RenderLight> renderLights,
    std::span<const scene::PunctualLight> virtualLights)
{
    const auto sources = buildSceneLightRecords(renderLights, virtualLights);
    bool topologyChanged = sources.size() != lights_.size();
    bool changed = topologyChanged || drawSet_.lightRevision == 0;
    if (!topologyChanged) {
        for (size_t index = 0; index < sources.size(); ++index) {
            const SceneLightRecord& previous = lights_[index].source;
            const SceneLightRecord& current = sources[index];
            topologyChanged |= previous.stableId != current.stableId ||
                previous.sourceRenderLightIndex != current.sourceRenderLightIndex ||
                previous.sourceVirtualLightIndex != current.sourceVirtualLightIndex ||
                previous.sourceObject != current.sourceObject;
            changed |= topologyChanged || previous.enabled != current.enabled ||
                previous.castVolumetricShadow != current.castVolumetricShadow ||
                previous.iesProfile != current.iesProfile ||
                std::memcmp(&previous.gpu, &current.gpu, sizeof(GPUPunctualLight)) != 0;
        }
    }
    if (!changed) {
        return false;
    }
    if (topologyChanged) {
        lightGeneration_ = advanceGeneration(lightGeneration_);
    }
    lights_.resize(sources.size());
    drawSet_.lights.clear();
    drawSet_.lights.reserve(sources.size());
    for (size_t index = 0; index < sources.size(); ++index) {
        const SceneLightRecord& source = sources[index];
        const GPUSceneLightId id{static_cast<uint32_t>(index), lightGeneration_};
        lights_[index] = GPUSceneLightRecord{
            .id = id,
            .source = source,
            .boundingSphere = lightBoundingSphere(source),
            .unbounded = source.enabled && source.gpu.positionRange[3] == 0.0f,
        };
        if (source.enabled) {
            drawSet_.lights.push_back(id);
        }
    }
    drawSet_.lightGeneration = lightGeneration_;
    drawSet_.lightRevision = nextLightRevision_++;
    if (nextLightRevision_ == 0) {
        nextLightRevision_ = 1;
    }
    invalidateVisibleLights();
    return true;
}

const GPUSceneLightRecord* GPUScene::light(GPUSceneLightId id) const
{
    return id.generation == lightGeneration_ && id.index < lights_.size() && lights_[id.index].id == id
        ? &lights_[id.index] : nullptr;
}

bool GPUSceneVisibleLightSet::validFor(uint32_t generation, uint64_t revision) const
{
    return generation != 0 && revision != 0 &&
        sourceLightGeneration == generation && sourceLightRevision == revision;
}

void GPUScene::ensureDrawSet()
{
    if (drawSet_.generation == 0 || drawSet_.revision == 0) {
        if (drawSetGeneration_ == 0) {
            drawSetGeneration_ = advanceGeneration(drawSetGeneration_);
        }
        rebuildDrawSet();
    }
}

void GPUScene::rebuildDrawSet()
{
    ++temporalHistoryEpoch_;
    if (temporalHistoryEpoch_ == 0) {
        temporalHistoryEpoch_ = 1;
    }
    drawSet_.generation = drawSetGeneration_;
    drawSet_.instances.clear();
    for (auto& bucket : drawSet_.buckets) {
        bucket.clear();
    }
    drawSet_.instances.reserve(instances_.size());
    for (const GPUSceneInstanceRecord& instance : instances_) {
        drawSet_.instances.push_back(instance.id);
    }
    std::ranges::sort(drawSet_.instances, [&](GPUSceneInstanceId lhs, GPUSceneInstanceId rhs) {
        const GPUSceneInstanceRecord& lhsInstance = instances_[lhs.index];
        const GPUSceneInstanceRecord& rhsInstance = instances_[rhs.index];
        if (lhsInstance.drawKey != rhsInstance.drawKey) {
            return lhsInstance.drawKey < rhsInstance.drawKey;
        }
        return lhs < rhs;
    });
    for (GPUSceneInstanceId id : drawSet_.instances) {
        const size_t index = bucketIndex(instances_[id.index].drawKey.bucket);
        drawSet_.buckets[index].push_back(id);
    }
    drawSet_.revision = nextDrawSetRevision_++;
    drawSet_.tableRevisions = {drawSet_.revision, drawSet_.revision};
    if (nextDrawSetRevision_ == 0) {
        nextDrawSetRevision_ = 1;
    }

    stats_.geometryCount = static_cast<uint32_t>(geometries_.size());
    stats_.materialCount = static_cast<uint32_t>(materials_.size());
    stats_.instanceCount = static_cast<uint32_t>(instances_.size());
    stats_.drawSetGeneration = drawSet_.generation;
    stats_.drawSetRevision = drawSet_.revision;
    for (size_t index = 0; index < drawSet_.buckets.size(); ++index) {
        stats_.bucketInstanceCounts[index] =
            static_cast<uint32_t>(drawSet_.buckets[index].size());
    }
    invalidateVisibleDrawSets();
}

void GPUScene::clearSource()
{
    if (!hasSource_ && geometries_.empty() && materials_.empty() && instances_.empty()) {
        // A virtual-light-only world never owned mesh resources. Clearing it
        // must not create a mesh generation and schedule an empty GPU upload.
        if (!lights_.empty()) {
            lightGeneration_ = advanceGeneration(lightGeneration_);
            lights_.clear();
            drawSet_.lightRevision = 0;
            syncLights({}, {});
        }
        return;
    }
    const uint64_t fullRebuildCount = stats_.fullRebuildCount;
    const uint64_t incrementalSyncCount = stats_.incrementalSyncCount;
    const uint64_t unchangedSyncCount = stats_.unchangedSyncCount;
    const uint32_t viewCount = stats_.viewCount;
    invalidateSourceIds();
    primitiveFingerprints_.clear();
    materialFingerprints_.clear();
    renderNodeTopologyFingerprints_.clear();
    sourceLifetimeRevision_ = 0;
    sourceStructuralRevision_ = 0;
    sourceContentRevision_ = 0;
    sourceMaterialRevision_ = 0;
    sourceTransformRevision_ = 0;
    sourceVisibilityRevision_ = 0;
    sourceExternalRevision_ = 0;
    hasSource_ = false;
    stats_ = {};
    stats_.fullRebuildCount = fullRebuildCount;
    stats_.incrementalSyncCount = incrementalSyncCount;
    stats_.unchangedSyncCount = unchangedSyncCount;
    stats_.viewCount = viewCount;
    syncLights({}, {});
    rebuildDrawSet();
    invalidateGpuResources();
}

void GPUScene::shutdown()
{
    clearSource();
    views_.clear();
    freeViews_.clear();
    stats_ = {};
    globalBufferViews_ = {};
}

const GPUSceneGeometryRecord* GPUScene::geometry(GPUSceneGeometryId id) const
{
    return id.generation == geometryGeneration_ && id.index < geometries_.size() &&
            geometries_[id.index].id == id
        ? &geometries_[id.index]
        : nullptr;
}

const GPUSceneMaterialRecord* GPUScene::material(GPUSceneMaterialId id) const
{
    return id.generation == materialGeneration_ && id.index < materials_.size() &&
            materials_[id.index].id == id
        ? &materials_[id.index]
        : nullptr;
}

const GPUSceneInstanceRecord* GPUScene::instance(GPUSceneInstanceId id) const
{
    return id.generation == instanceGeneration_ && id.index < instances_.size() &&
            instances_[id.index].id == id
        ? &instances_[id.index]
        : nullptr;
}

GPUSceneGeometryId GPUScene::geometryForRenderPrimitive(uint32_t renderPrimitiveIndex) const
{
    return mappedId(geometryForRenderPrimitive_, renderPrimitiveIndex);
}

GPUSceneMaterialId GPUScene::materialForSourceMaterial(uint32_t materialIndex) const
{
    return mappedId(materialForSourceMaterial_, materialIndex);
}

GPUSceneInstanceId GPUScene::instanceForRenderNode(uint32_t renderNodeIndex) const
{
    return mappedId(instanceForRenderNode_, renderNodeIndex);
}

std::span<const GPUSceneInstanceId> GPUScene::instancesForObject(scene::SceneEntity object) const
{
    const auto iter = instancesForObject_.find(static_cast<uint32_t>(object));
    return iter == instancesForObject_.end()
        ? std::span<const GPUSceneInstanceId>()
        : std::span<const GPUSceneInstanceId>(iter->second);
}

GPUSceneViewId GPUScene::createView(const GPUSceneViewDesc& desc)
{
    uint32_t index = 0;
    if (freeViews_.empty()) {
        index = static_cast<uint32_t>(views_.size());
        views_.emplace_back();
    } else {
        index = freeViews_.back();
        freeViews_.pop_back();
    }
    ViewSlot& slot = views_[index];
    slot.occupied = true;
    slot.desc = desc;
    slot.desc.frameSlotCount = desc.frameSlotCount == 0
        ? defaultFrameSlotCount_
        : desc.frameSlotCount;
    slot.frameSlots.clear();
    slot.frameSlots.resize(slot.desc.frameSlotCount);
    slot.slotCaches.assign(slot.desc.frameSlotCount, ViewFrameSlotCache{});
    slot.width = 0;
    slot.height = 0;
    slot.temporalHistoryEpoch = 0;
    slot.hzbHistoryEpoch = 1;
    slot.freezeCullingCamera = false;
    slot.freezeStateValid = false;
    slot.hzbValid = false;
    ++stats_.viewCount;
    return GPUSceneViewId{.index = index, .generation = slot.generation};
}

bool GPUScene::validView(GPUSceneViewId view) const
{
    return view.generation != 0 && view.index < views_.size() &&
        views_[view.index].occupied && views_[view.index].generation == view.generation;
}

bool GPUScene::destroyView(GPUSceneViewId view)
{
    if (!validView(view)) {
        return false;
    }
    ViewSlot& slot = views_[view.index];
    slot.occupied = false;
    slot.desc = {};
    slot.frameSlots.clear();
    slot.slotCaches.clear();
    slot.width = 0;
    slot.height = 0;
    slot.temporalHistoryEpoch = 0;
    slot.hzbHistoryEpoch = 1;
    slot.freezeCullingCamera = false;
    slot.freezeStateValid = false;
    slot.hzbValid = false;
    slot.generation = advanceGeneration(slot.generation);
    freeViews_.push_back(view.index);
    --stats_.viewCount;
    return true;
}

uint32_t GPUScene::viewFrameSlotCount(GPUSceneViewId view) const
{
    return validView(view)
        ? static_cast<uint32_t>(views_[view.index].frameSlots.size())
        : 0;
}

bool GPUScene::invalidateViewGpuResources(
    GPUSceneViewId view,
    bool invalidateHzbHistory)
{
    if (!validView(view)) {
        return false;
    }
    ViewSlot& viewSlot = views_[view.index];
    if (invalidateHzbHistory) {
        viewSlot.hzbValid = false;
        ++viewSlot.hzbHistoryEpoch;
        if (viewSlot.hzbHistoryEpoch == 0) {
            viewSlot.hzbHistoryEpoch = 1;
        }
    }
    for (GPUSceneVisibleDrawSet& visible : viewSlot.frameSlots) {
        visible.gpu = {};
        if (invalidateHzbHistory &&
            visible.stats.sourceDrawSetGeneration == drawSet_.generation &&
            visible.stats.sourceDrawSetRevision == drawSet_.revision) {
            visible.stats.hzbHistoryEpoch = viewSlot.hzbHistoryEpoch;
            visible.stats.hzbValid = false;
        }
    }
    return true;
}

bool GPUScene::prepareView(
    GPUSceneViewId view,
    uint32_t frameSlot,
    const VisibilityPredicate& predicate)
{
    return prepareView(view, frameSlot, GPUSceneViewPrepareInfo{}, predicate);
}

bool GPUScene::prepareView(
    GPUSceneViewId view,
    uint32_t frameSlot,
    const GPUSceneViewPrepareInfo& info,
    const VisibilityPredicate& predicate)
{
    if (!validView(view) || frameSlot >= views_[view.index].frameSlots.size()) {
        return false;
    }
    ViewSlot& viewSlot = views_[view.index];
    bool invalidateHistory = viewSlot.temporalHistoryEpoch != temporalHistoryEpoch_ ||
        info.cameraCut;
    if (info.width != 0 && info.height != 0 &&
        (viewSlot.width != info.width || viewSlot.height != info.height)) {
        viewSlot.width = info.width;
        viewSlot.height = info.height;
        invalidateHistory = true;
    }
    if (viewSlot.freezeStateValid &&
        viewSlot.freezeCullingCamera != info.freezeCullingCamera) {
        invalidateHistory = true;
    }
    viewSlot.freezeCullingCamera = info.freezeCullingCamera;
    viewSlot.freezeStateValid = true;
    viewSlot.temporalHistoryEpoch = temporalHistoryEpoch_;
    if (invalidateHistory) {
        viewSlot.hzbValid = false;
        ++viewSlot.hzbHistoryEpoch;
        if (viewSlot.hzbHistoryEpoch == 0) {
            viewSlot.hzbHistoryEpoch = 1;
        }
    }

    GPUSceneVisibleDrawSet& visible = viewSlot.frameSlots[frameSlot];
    ViewFrameSlotCache& slotCache = viewSlot.slotCaches[frameSlot];
    const uint64_t prepareCount = visible.stats.prepareCount + 1;
    visible.gpu = {};
    visible.lights.localLights.clear();
    visible.lights.unboundedLocalLights.clear();
    const bool reuseUnfilteredSlot = !predicate &&
        slotCache.unfiltered &&
        slotCache.generation == drawSet_.generation &&
        slotCache.visibilityVersion == visibilityVersion_;
    if (!reuseUnfilteredSlot) {
        visible.instances.clear();
        for (auto& bucket : visible.buckets) {
            bucket.clear();
        }
        if (!predicate) {
            if (unfilteredCacheGeneration_ != drawSet_.generation ||
                unfilteredCacheVisibilityVersion_ != visibilityVersion_) {
                unfilteredVisibleInstances_.clear();
                unfilteredVisibleInstances_.reserve(drawSet_.instances.size());
                for (auto& bucket : unfilteredVisibleBuckets_) {
                    bucket.clear();
                }
                for (GPUSceneInstanceId id : drawSet_.instances) {
                    const GPUSceneInstanceRecord& record = instances_[id.index];
                    if (!record.visible) {
                        continue;
                    }
                    unfilteredVisibleInstances_.push_back(id);
                    unfilteredVisibleBuckets_[bucketIndex(record.drawKey.bucket)].push_back(id);
                }
                unfilteredCacheGeneration_ = drawSet_.generation;
                unfilteredCacheVisibilityVersion_ = visibilityVersion_;
            }
            visible.instances = unfilteredVisibleInstances_;
            visible.buckets = unfilteredVisibleBuckets_;
            slotCache = {
                .generation = drawSet_.generation,
                .visibilityVersion = visibilityVersion_,
                .unfiltered = true,
            };
        } else {
            visible.instances.reserve(drawSet_.instances.size());
            for (GPUSceneInstanceId id : drawSet_.instances) {
                const GPUSceneInstanceRecord& record = instances_[id.index];
                if (!record.visible || !predicate(record)) {
                    continue;
                }
                visible.instances.push_back(id);
                visible.buckets[bucketIndex(record.drawKey.bucket)].push_back(id);
            }
            slotCache = {};
        }
    }
    for (GPUSceneLightId id : drawSet_.lights) {
        const GPUSceneLightRecord& record = lights_[id.index];
        if (record.unbounded) {
            visible.lights.unboundedLocalLights.push_back(id);
        } else if (lightIntersectsFrustum(record.boundingSphere, info.lightFrustumPlanes)) {
            visible.lights.localLights.push_back(id);
        }
    }
    visible.lights.sourceLightGeneration = drawSet_.lightGeneration;
    visible.lights.sourceLightRevision = drawSet_.lightRevision;
    visible.lights.sourceLightCount = static_cast<uint32_t>(drawSet_.lights.size());
    visible.stats.sourceInstanceCount = static_cast<uint32_t>(drawSet_.instances.size());
    visible.stats.visibleInstanceCount = static_cast<uint32_t>(visible.instances.size());
    for (size_t index = 0; index < visible.buckets.size(); ++index) {
        visible.stats.bucketInstanceCounts[index] =
            static_cast<uint32_t>(visible.buckets[index].size());
    }
    visible.stats.sourceDrawSetGeneration = drawSet_.generation;
    visible.stats.sourceDrawSetRevision = drawSet_.revision;
    visible.stats.visibilityVersion = predicate ? 0u : visibilityVersion_;
    visible.stats.prepareCount = prepareCount;
    visible.stats.hzbHistoryEpoch = viewSlot.hzbHistoryEpoch;
    visible.stats.hzbValid = viewSlot.hzbValid;
    return true;
}

bool GPUScene::markViewHzbValid(
    GPUSceneViewId view,
    uint32_t frameSlot,
    bool valid)
{
    if (!validView(view) || frameSlot >= views_[view.index].frameSlots.size()) {
        return false;
    }
    ViewSlot& viewSlot = views_[view.index];
    GPUSceneVisibleDrawSet& visible = viewSlot.frameSlots[frameSlot];
    if (visible.stats.sourceDrawSetGeneration != drawSet_.generation ||
        visible.stats.sourceDrawSetRevision != drawSet_.revision) {
        return false;
    }
    viewSlot.hzbValid = valid;
    visible.stats.hzbValid = valid;
    return true;
}

const GPUSceneVisibleDrawSet* GPUScene::visibleDrawSet(
    GPUSceneViewId view,
    uint32_t frameSlot) const
{
    if (!validView(view) || frameSlot >= views_[view.index].frameSlots.size()) {
        return nullptr;
    }
    const GPUSceneVisibleDrawSet& visible = views_[view.index].frameSlots[frameSlot];
    return visible.stats.sourceDrawSetGeneration == drawSet_.generation &&
            visible.stats.sourceDrawSetRevision == drawSet_.revision
        ? &visible
        : nullptr;
}

const GPUSceneVisibleLightSet* GPUScene::visibleLights(
    GPUSceneViewId view, uint32_t frameSlot) const
{
    const GPUSceneVisibleDrawSet* visible = visibleDrawSet(view, frameSlot);
    return visible != nullptr && visible->lights.validFor(drawSet_.lightGeneration, drawSet_.lightRevision)
        ? &visible->lights : nullptr;
}

GPUSceneVisibleDrawSet* GPUScene::visibleDrawSetForUpdate(
    GPUSceneViewId view,
    uint32_t frameSlot)
{
    return const_cast<GPUSceneVisibleDrawSet*>(
        std::as_const(*this).visibleDrawSet(view, frameSlot));
}

bool GPUScene::setVisibleGpuResources(
    GPUSceneViewId view,
    uint32_t frameSlot,
    GPUSceneVisibleGPUResources resources)
{
    GPUSceneVisibleDrawSet* visible = visibleDrawSetForUpdate(view, frameSlot);
    if (visible == nullptr) {
        return false;
    }
    if (resources.sourceDrawSetRevision == 0) {
        resources.sourceDrawSetRevision = drawSet_.revision;
    }
    if (resources.sourceDrawSetGeneration == 0) {
        resources.sourceDrawSetGeneration = drawSet_.generation;
    }
    if (!resources.sourceView.valid()) {
        resources.sourceView = view;
        resources.frameSlot = frameSlot;
    }
    if (resources.sourceDrawSetGeneration != drawSet_.generation ||
        resources.sourceDrawSetRevision != drawSet_.revision ||
        resources.sourceView != view || resources.frameSlot != frameSlot ||
        !normalizeBufferView(
            resources.instanceVisibilityStates,
            drawSet_.generation,
            drawSet_.revision) ||
        !normalizeOptionalBufferView(
            resources.visibleInstanceIds,
            drawSet_.generation,
            drawSet_.revision) ||
        !normalizeOptionalBufferView(
            resources.visibleInstanceCounter,
            drawSet_.generation,
            drawSet_.revision)) {
        return false;
    }
    for (GPUSceneCullPhaseGPUView& phase : resources.phases) {
        if (!normalizeBufferView(
                phase.visibleMeshletIds,
                drawSet_.generation,
                drawSet_.revision)) {
            return false;
        }
        const uint64_t visibleMeshletElementCount =
            phase.visibleMeshletIds.size / phase.visibleMeshletIds.structureStride;
        for (GPUSceneBucketGPUView& bucket : phase.buckets) {
            if (bucket.visibleMeshletCapacity == 0 ||
                bucket.visibleMeshletOffset > visibleMeshletElementCount ||
                bucket.visibleMeshletCapacity >
                    visibleMeshletElementCount - bucket.visibleMeshletOffset ||
                !normalizeBufferView(
                    bucket.indirectArguments,
                    drawSet_.generation,
                    drawSet_.revision) ||
                !normalizeBufferView(
                    bucket.overflow,
                    drawSet_.generation,
                    drawSet_.revision)) {
                return false;
            }
        }
    }
    if (resources.hzb.width == 0 || resources.hzb.height == 0 ||
        resources.hzb.mipCount == 0 ||
        resources.hzb.writeIndex >= resources.hzb.history.size() ||
        resources.hzb.historyEpoch != visible->stats.hzbHistoryEpoch ||
        resources.hzb.valid != visible->stats.hzbValid) {
        return false;
    }
    for (GPUSceneBufferView& history : resources.hzb.history) {
        if (!normalizeBufferView(history, drawSet_.generation, drawSet_.revision)) {
            return false;
        }
    }
    visible->gpu = std::move(resources);
    return true;
}

bool GPUScene::setGlobalBufferViews(GPUSceneGlobalBufferViews views)
{
    if (views.drawSetRevision == 0) {
        views.drawSetRevision = drawSet_.revision;
    }
    if (views.drawSetGeneration == 0) {
        views.drawSetGeneration = drawSet_.generation;
    }
    if (views.drawSetGeneration != drawSet_.generation ||
        views.drawSetRevision != drawSet_.revision ||
        !normalizeBufferView(views.geometries, drawSet_.generation, drawSet_.revision) ||
        !normalizeBufferView(views.materials, drawSet_.generation, drawSet_.revision) ||
        !normalizeBufferView(views.instances, drawSet_.generation, drawSet_.revision) ||
        !normalizeBufferView(views.drawKeys, drawSet_.generation, drawSet_.revision) ||
        !normalizeOptionalBufferView(views.drawInstanceIds, drawSet_.generation, drawSet_.revision) ||
        !normalizeOptionalBufferView(views.descriptorRemap, drawSet_.generation, drawSet_.revision)) {
        return false;
    }
    globalBufferViews_ = std::move(views);
    return true;
}

void GPUScene::invalidateVisibleDrawSets()
{
    invalidateVisibleLights();
    for (ViewSlot& view : views_) {
        if (!view.occupied) {
            continue;
        }
        for (GPUSceneVisibleDrawSet& visible : view.frameSlots) {
            visible.stats.sourceDrawSetGeneration = 0;
            visible.stats.sourceDrawSetRevision = 0;
            visible.gpu.sourceDrawSetGeneration = 0;
            visible.gpu.sourceDrawSetRevision = 0;
        }
    }
}

void GPUScene::invalidateVisibleLights()
{
    for (ViewSlot& view : views_) {
        for (GPUSceneVisibleDrawSet& visible : view.frameSlots) {
            visible.lights.sourceLightGeneration = 0;
            visible.lights.sourceLightRevision = 0;
        }
    }
}

void GPUScene::invalidateGpuResources()
{
    globalBufferViews_.drawSetGeneration = 0;
    globalBufferViews_.drawSetRevision = 0;
    for (ViewSlot& view : views_) {
        if (!view.occupied) {
            continue;
        }
        for (GPUSceneVisibleDrawSet& visible : view.frameSlots) {
            visible.gpu.sourceDrawSetGeneration = 0;
            visible.gpu.sourceDrawSetRevision = 0;
        }
    }
}

} // namespace metallic::render
