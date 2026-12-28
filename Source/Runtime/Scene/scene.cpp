/*
 * CPU scene import and traversal code.
 *
 * Portions are adapted from NVIDIA nvpro_core2 nvvkgltf scene traversal ideas.
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026 NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Runtime/Scene/Scene.h"
#include "Runtime/IO/Utf8Path.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Material/MaterialAsset.h"
#include "Runtime/Material/MaterialAssetFields.h"
#include "Runtime/Scene/GeometryAttributes.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Scene/glTFGPUInstancing.h"
#include "Runtime/Scene/MeshletBuildParallel.h"
#include "Runtime/Scene/DeferredMeshletBuild.h"
#include "Runtime/Task/ParallelFor.h"
#include "Runtime/Scene/USDColorManagement.h"
#include "Runtime/Scene/USDSceneImporter.h"

#include "meshoptimizer.h"
#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"
#undef CLUSTERLOD_IMPLEMENTATION
#include "json.hpp"
#include "tiny_gltf.h"

#ifndef METALLIC_HAS_RTXCR_GEOMETRY
#define METALLIC_HAS_RTXCR_GEOMETRY 0
#endif

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

#ifndef METALLIC_RTXCR_ASSETS_ROOT
#define METALLIC_RTXCR_ASSETS_ROOT ""
#endif

#if METALLIC_HAS_RTXCR_GEOMETRY
#include "CurveTessellation.h"
#endif

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <cassert>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <functional>
#include <ios>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>

#if defined(_WIN32)
#include <Windows.h>
#endif

namespace metallic::scene {
namespace {

constexpr const char* kExtensionLightsPunctual = "KHR_lights_punctual";
constexpr const char* kExtensionMaterialsDiffuseTransmission = "KHR_materials_diffuse_transmission";
constexpr const char* kExtensionMaterialsClearcoat = "KHR_materials_clearcoat";
constexpr const char* kExtensionMaterialsEmissiveStrength = "KHR_materials_emissive_strength";
constexpr const char* kExtensionMaterialsIOR = "KHR_materials_ior";
constexpr const char* kExtensionMaterialsTransmission = "KHR_materials_transmission";
constexpr const char* kExtensionMaterialsVolume = "KHR_materials_volume";
constexpr const char* kExtensionMaterialsRTXCRHair = "NV_materials_hair";
constexpr const char* kExtensionNodeVisibility = "KHR_node_visibility";
constexpr const char* kExtensionTextureTransform = "KHR_texture_transform";
constexpr double kFallbackCameraYFov = 0.7853981633974483;
constexpr size_t kMeshletClusterMaxVertices = 128;
constexpr size_t kMeshletClusterMinTriangles = 32;
constexpr size_t kMeshletClusterMaxTriangles = 128;
constexpr size_t kMeshletLODGroupSize = 32;
constexpr float kMeshletClusterFillWeight = 0.5f;
constexpr float kMeshletLODErrorMergePrevious = 1.5f;
constexpr float kMeshletLODErrorMergeAdditive = 0.0f;
constexpr std::array<char, 8> kMeshletCacheMagic{'M', 'T', 'L', 'M', 'S', 'H', 'L', 'T'};
constexpr uint32_t kMeshletCacheVersion = 4;
constexpr uint32_t kMeshletCacheEndian = 0x01020304;
constexpr const char* kMeshletCacheSuffix = ".meshlets.bin";
constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

using SceneLoadClock = std::chrono::steady_clock;

uint64_t nextSceneResourceIdentity()
{
    static std::atomic<uint64_t> identity{0};
    uint64_t next = identity.fetch_add(1, std::memory_order_relaxed) + 1;
    if (next == 0) {
        next = identity.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    return next;
}

double sceneLoadElapsedMilliseconds(SceneLoadClock::time_point begin)
{
    return std::chrono::duration<double, std::milli>(SceneLoadClock::now() - begin).count();
}

void logSceneLoadStep(std::string_view label, SceneLoadClock::time_point begin)
{
    spdlog::info("[SceneLoad] Step {} completed in {:.2f} ms", label, sceneLoadElapsedMilliseconds(begin));
}

bool reportSceneLoadProgress(
    const SceneLoadProgressCallback& callback,
    SceneLoadPhase phase,
    float fraction,
    uint64_t completedUnits,
    uint64_t totalUnits,
    std::string currentItem = {})
{
    if (!callback) {
        return true;
    }
    return callback(SceneLoadProgress{
        .status = SceneLoadStatus::Running,
        .phase = phase,
        .fraction = clampSceneLoadFraction(fraction),
        .completedUnits = completedUnits,
        .totalUnits = totalUnits,
        .currentItem = std::move(currentItem),
    });
}

class SceneLoadScope {
public:
    explicit SceneLoadScope(std::filesystem::path filename)
        : filename_(std::move(filename))
    {
        spdlog::info("[SceneLoad] Begin load '{}'", io::pathUtf8(filename_));
    }

    ~SceneLoadScope()
    {
        spdlog::info(
            "[SceneLoad] End load '{}' status={} in {:.2f} ms",
            io::pathUtf8(filename_),
            success_ ? "success" : "failed",
            sceneLoadElapsedMilliseconds(begin_));
    }

    void markSuccess()
    {
        success_ = true;
    }

private:
    std::filesystem::path filename_;
    SceneLoadClock::time_point begin_ = SceneLoadClock::now();
    bool success_ = false;
};

struct MeshletCacheHeader {
    char magic[8]{};
    uint32_t version = 0;
    uint32_t endian = 0;
    uint64_t sourceFileSize = 0;
    int64_t sourceWriteTime = 0;
    uint32_t primitiveCount = 0;
    uint32_t maxVertices = 0;
    uint32_t minTriangles = 0;
    uint32_t maxTriangles = 0;
    uint32_t lodGroupSize = 0;
    float fillWeight = 0.0f;
    float lodErrorMergePrevious = 0.0f;
    float lodErrorMergeAdditive = 0.0f;
    uint32_t reserved = 0;
};

struct MeshletCachePrimitiveHeader {
    int32_t meshIndex = kInvalidSceneIndex;
    int32_t primitiveIndex = kInvalidSceneIndex;
    int32_t materialIndex = kInvalidSceneIndex;
    int32_t mode = 0;
    uint64_t vertexCount = 0;
    uint64_t indexCount = 0;
    uint64_t triangleCount = 0;
    uint64_t geometryHash = 0;
    uint64_t meshletClusterCount = 0;
    uint64_t meshletVertexCount = 0;
    uint64_t meshletTriangleCount = 0;
    uint64_t meshletLodLevelCount = 0;
    uint64_t meshletLodGroupCount = 0;
    uint64_t meshletLodClusterCount = 0;
    uint64_t meshletLodVertexCount = 0;
    uint64_t meshletLodTriangleCount = 0;
};

struct CachedBounds {
    float min[3]{};
    float max[3]{};
    uint32_t valid = 0;
};

struct CachedMeshletCluster {
    uint32_t vertexOffset = 0;
    uint32_t vertexCount = 0;
    uint32_t triangleOffset = 0;
    uint32_t triangleCount = 0;
    uint32_t lodLevel = 0;
    uint32_t lodGroupChildIndex = 0;
    int32_t lodGroupIndex = kInvalidSceneIndex;
    int32_t refinedGroupIndex = kInvalidSceneIndex;
    float lodError = 0.0f;
    CachedBounds bounds;
    float boundingSphereCenter[3]{};
    float boundingSphereRadius = 0.0f;
    float coneApex[3]{};
    float coneAxis[3]{};
    float coneCutoff = 1.0f;
    int8_t packedCone[4]{0, 0, 127, 127};
};

struct CachedMeshletLODGroup {
    uint32_t clusterOffset = 0;
    uint32_t clusterCount = 0;
    uint32_t lodLevel = 0;
    CachedBounds bounds;
    float boundingSphereCenter[3]{};
    float boundingSphereRadius = 0.0f;
    float maxQuadricError = 0.0f;
};

struct CachedMeshletLODLevel {
    uint32_t groupOffset = 0;
    uint32_t groupCount = 0;
    uint32_t clusterOffset = 0;
    uint32_t clusterCount = 0;
    float minBoundingSphereRadius = 0.0f;
    float minMaxQuadricError = 0.0f;
};

static_assert(std::is_trivially_copyable_v<MeshletCacheHeader>);
static_assert(std::is_trivially_copyable_v<MeshletCachePrimitiveHeader>);
static_assert(std::is_trivially_copyable_v<CachedBounds>);
static_assert(std::is_trivially_copyable_v<CachedMeshletCluster>);
static_assert(std::is_trivially_copyable_v<CachedMeshletLODGroup>);
static_assert(std::is_trivially_copyable_v<CachedMeshletLODLevel>);

const std::unordered_set<std::string>& supportedRequiredExtensions()
{
    static const std::unordered_set<std::string> kExtensions{
        kExtensionLightsPunctual,
        kExtensionNodeVisibility,
        kExtensionMaterialsDiffuseTransmission,
        kExtensionMaterialsEmissiveStrength,
        kExtensionMaterialsIOR,
        kExtensionMaterialsTransmission,
        kExtensionMaterialsVolume,
        "KHR_materials_specular",
        "KHR_materials_unlit",
        "KHR_mesh_quantization",
        kExtensionTextureTransform,
    };
    return kExtensions;
}

bool toleratesUnusedRtxcrRequiredExtension(
    const tinygltf::Model& model,
    const std::string& extension)
{
    if (extension != kExtensionMaterialsClearcoat) {
        return false;
    }

    bool hasRtxcrHairMaterial = false;
    for (const tinygltf::Material& material : model.materials) {
        if (material.extensions.contains(kExtensionMaterialsClearcoat)) {
            return false;
        }
        hasRtxcrHairMaterial = hasRtxcrHairMaterial ||
            material.extensions.contains(kExtensionMaterialsRTXCRHair);
    }
    return hasRtxcrHairMaterial;
}

std::string lowerExtension(const std::filesystem::path& path)
{
    std::string extension = path.extension().string();
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    return extension;
}

std::string defaultName(std::string name, std::string_view prefix, int32_t index)
{
    if (!name.empty()) {
        return name;
    }
    std::string result(prefix);
    result += ' ';
    result += std::to_string(index);
    return result;
}

float3 makeFloat3(const std::vector<double>& values, const float3& fallback)
{
    if (values.size() < 3) {
        return fallback;
    }
    return float3(
        static_cast<float>(values[0]),
        static_cast<float>(values[1]),
        static_cast<float>(values[2]));
}

float4 makeFloat4(const std::vector<double>& values, const float4& fallback)
{
    if (values.size() < 4) {
        return fallback;
    }
    return float4(
        static_cast<float>(values[0]),
        static_cast<float>(values[1]),
        static_cast<float>(values[2]),
        static_cast<float>(values[3]));
}

float4 makeQuaternion(const std::vector<double>& values)
{
    if (values.size() < 4) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    return float4(
        static_cast<float>(values[0]),
        static_cast<float>(values[1]),
        static_cast<float>(values[2]),
        static_cast<float>(values[3]));
}

float4x4 makeMatrixFromGltf(const std::vector<double>& values)
{
    if (values.size() != 16) {
        return float4x4::Identity();
    }

    float4x4 matrix;
    for (size_t index = 0; index < values.size(); ++index) {
        matrix.a[index] = static_cast<float>(values[index]);
    }
    return matrix;
}

float4x4 makeNodeLocalMatrix(const tinygltf::Node& node)
{
    if (node.matrix.size() == 16) {
        return makeMatrixFromGltf(node.matrix);
    }

    float4x4 translation;
    translation.SetupByTranslation(makeFloat3(node.translation, float3(0.0f, 0.0f, 0.0f)));

    float4x4 rotation;
    rotation.SetupByQuaternion(makeQuaternion(node.rotation));

    float4x4 scale;
    scale.SetupByScale(makeFloat3(node.scale, float3(1.0f, 1.0f, 1.0f)));

    return translation * rotation * scale;
}

float3 transformPoint(const float4x4& matrix, const float3& point)
{
    return matrix * point;
}

float3 transformVector(const float4x4& matrix, const float3& vector)
{
    const float4 transformed = matrix * float4(vector, 0.0f);
    return float3(transformed.x, transformed.y, transformed.z);
}

float3 normalizedOr(const float3& value, const float3& fallback)
{
    const float len = length(value);
    if (len <= 0.000001f || !std::isfinite(len)) {
        return fallback;
    }
    return value / len;
}

float3 matrixTranslation(const float4x4& matrix)
{
    return float3(matrix.a03, matrix.a13, matrix.a23);
}

bool matrixIsAffine(const float4x4& matrix)
{
    return matrix.a30 == 0.0f && matrix.a31 == 0.0f && matrix.a32 == 0.0f && matrix.a33 == 1.0f;
}

bool matrixIsFinite(const float4x4& matrix)
{
    return std::ranges::all_of(matrix.a, [](float value) { return std::isfinite(value); });
}

float4x4 renderNodeWorldMatrix(const float4x4& ownerWorldMatrix, const float4x4& localTransform)
{
    return localTransform == float4x4::Identity() ? ownerWorldMatrix : ownerWorldMatrix * localTransform;
}

Bounds transformBounds(const Bounds& bounds, const float4x4& matrix)
{
    Bounds result;
    if (!bounds.valid) {
        return result;
    }

    const std::array<float3, 8> corners{
        float3(bounds.min.x, bounds.min.y, bounds.min.z),
        float3(bounds.max.x, bounds.min.y, bounds.min.z),
        float3(bounds.min.x, bounds.max.y, bounds.min.z),
        float3(bounds.max.x, bounds.max.y, bounds.min.z),
        float3(bounds.min.x, bounds.min.y, bounds.max.z),
        float3(bounds.max.x, bounds.min.y, bounds.max.z),
        float3(bounds.min.x, bounds.max.y, bounds.max.z),
        float3(bounds.max.x, bounds.max.y, bounds.max.z),
    };

    for (const float3& corner : corners) {
        result.include(transformPoint(matrix, corner));
    }
    return result;
}

uint64_t triangleCountForPrimitive(int32_t mode, uint64_t elementCount)
{
    switch (mode) {
    case TINYGLTF_MODE_TRIANGLES:
        return elementCount / 3;
    case TINYGLTF_MODE_TRIANGLE_STRIP:
    case TINYGLTF_MODE_TRIANGLE_FAN:
        return elementCount >= 3 ? elementCount - 2 : 0;
    default:
        return 0;
    }
}

bool readVec3Value(const tinygltf::Value& object, const std::string& key, float3& value)
{
    if (!object.IsObject() || !object.Has(key)) {
        return false;
    }

    const tinygltf::Value& array = object.Get(key);
    if (!array.IsArray() || array.ArrayLen() < 3) {
        return false;
    }

    for (size_t index = 0; index < 3; ++index) {
        if (!array.Get(index).IsNumber()) {
            return false;
        }
    }

    value = float3(
        static_cast<float>(array.Get(0).GetNumberAsDouble()),
        static_cast<float>(array.Get(1).GetNumberAsDouble()),
        static_cast<float>(array.Get(2).GetNumberAsDouble()));
    return true;
}

float readFloatValue(const tinygltf::Value& object, const char* key, float fallback)
{
    if (!object.IsObject() || !object.Has(key)) {
        return fallback;
    }

    const tinygltf::Value& value = object.Get(key);
    if (!value.IsNumber()) {
        return fallback;
    }
    return static_cast<float>(value.GetNumberAsDouble());
}

int32_t readIntValue(const tinygltf::Value& object, const char* key, int32_t fallback)
{
    if (!object.IsObject() || !object.Has(key)) {
        return fallback;
    }

    const tinygltf::Value& value = object.Get(key);
    if (value.IsInt()) {
        return value.Get<int>();
    }
    if (value.IsNumber()) {
        return static_cast<int32_t>(value.GetNumberAsDouble());
    }
    return fallback;
}

bool readNodeVisibility(const tinygltf::Node& node)
{
    const auto extension = node.extensions.find(kExtensionNodeVisibility);
    if (extension == node.extensions.end()) {
        return true;
    }

    const tinygltf::Value& value = extension->second;
    if (!value.IsObject() || !value.Has("visible") || !value.Get("visible").IsBool()) {
        return true;
    }
    return value.Get("visible").Get<bool>();
}

bool validIndex(int32_t index, size_t size);

Bounds accessorBounds(const tinygltf::Accessor& accessor)
{
    Bounds bounds;
    if (accessor.minValues.size() < 3 || accessor.maxValues.size() < 3) {
        return bounds;
    }

    bounds.include(makeFloat3(accessor.minValues, float3(0.0f, 0.0f, 0.0f)));
    bounds.include(makeFloat3(accessor.maxValues, float3(0.0f, 0.0f, 0.0f)));
    return bounds;
}

const uint8_t* accessorData(
    const tinygltf::Model& model,
    const tinygltf::Accessor& accessor,
    const tinygltf::BufferView*& outBufferView,
    int& outStride)
{
    outBufferView = nullptr;
    outStride = 0;
    if (accessor.sparse.isSparse || !validIndex(accessor.bufferView, model.bufferViews.size())) {
        return nullptr;
    }

    const tinygltf::BufferView& bufferView = model.bufferViews[static_cast<size_t>(accessor.bufferView)];
    if (!validIndex(bufferView.buffer, model.buffers.size())) {
        return nullptr;
    }

    const tinygltf::Buffer& buffer = model.buffers[static_cast<size_t>(bufferView.buffer)];
    const size_t byteOffset = bufferView.byteOffset + accessor.byteOffset;
    if (byteOffset >= buffer.data.size()) {
        return nullptr;
    }

    const int stride = accessor.ByteStride(bufferView);
    if (stride <= 0) {
        return nullptr;
    }

    outBufferView = &bufferView;
    outStride = stride;
    return buffer.data.data() + byteOffset;
}

std::vector<float3> readPositionAccessor(const tinygltf::Model& model, const tinygltf::Accessor& accessor)
{
    std::vector<float3> positions;
    if (accessor.type != TINYGLTF_TYPE_VEC3 || accessor.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT) {
        return positions;
    }

    const tinygltf::BufferView* bufferView = nullptr;
    int stride = 0;
    const uint8_t* data = accessorData(model, accessor, bufferView, stride);
    if (data == nullptr || bufferView == nullptr) {
        return positions;
    }

    positions.reserve(accessor.count);
    for (size_t index = 0; index < accessor.count; ++index) {
        const size_t elementOffset = static_cast<size_t>(stride) * index;
        if (bufferView->byteOffset + accessor.byteOffset + elementOffset + sizeof(float) * 3 >
            model.buffers[static_cast<size_t>(bufferView->buffer)].data.size()) {
            positions.clear();
            return positions;
        }

        float values[3] = {};
        std::memcpy(values, data + elementOffset, sizeof(values));
        positions.emplace_back(values[0], values[1], values[2]);
    }
    return positions;
}

std::vector<float2> readFloat2Accessor(const tinygltf::Model& model, const tinygltf::Accessor& accessor)
{
    std::vector<float2> values;
    if (accessor.type != TINYGLTF_TYPE_VEC2 || accessor.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT) {
        return values;
    }

    const tinygltf::BufferView* bufferView = nullptr;
    int stride = 0;
    const uint8_t* data = accessorData(model, accessor, bufferView, stride);
    if (data == nullptr || bufferView == nullptr) {
        return values;
    }

    values.reserve(accessor.count);
    const tinygltf::Buffer& buffer = model.buffers[static_cast<size_t>(bufferView->buffer)];
    for (size_t index = 0; index < accessor.count; ++index) {
        const size_t elementOffset = static_cast<size_t>(stride) * index;
        if (bufferView->byteOffset + accessor.byteOffset + elementOffset + sizeof(float) * 2 > buffer.data.size()) {
            values.clear();
            return values;
        }

        float components[2] = {};
        std::memcpy(components, data + elementOffset, sizeof(components));
        values.emplace_back(components[0], components[1]);
    }
    return values;
}

std::vector<float> readFloatAccessor(const tinygltf::Model& model, const tinygltf::Accessor& accessor)
{
    std::vector<float> values;
    if (accessor.type != TINYGLTF_TYPE_SCALAR ||
        accessor.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT) {
        return values;
    }

    const tinygltf::BufferView* bufferView = nullptr;
    int stride = 0;
    const uint8_t* data = accessorData(model, accessor, bufferView, stride);
    if (data == nullptr || bufferView == nullptr) {
        return values;
    }

    values.reserve(accessor.count);
    const tinygltf::Buffer& buffer = model.buffers[static_cast<size_t>(bufferView->buffer)];
    for (size_t index = 0; index < accessor.count; ++index) {
        const size_t elementOffset = static_cast<size_t>(stride) * index;
        if (bufferView->byteOffset + accessor.byteOffset + elementOffset + sizeof(float) >
            buffer.data.size()) {
            values.clear();
            return values;
        }

        float value = 0.0f;
        std::memcpy(&value, data + elementOffset, sizeof(value));
        values.push_back(value);
    }
    return values;
}

std::vector<float4> readFloat4Accessor(const tinygltf::Model& model, const tinygltf::Accessor& accessor)
{
    std::vector<float4> values;
    if (accessor.type != TINYGLTF_TYPE_VEC4 || accessor.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT) {
        return values;
    }

    const tinygltf::BufferView* bufferView = nullptr;
    int stride = 0;
    const uint8_t* data = accessorData(model, accessor, bufferView, stride);
    if (data == nullptr || bufferView == nullptr) {
        return values;
    }

    values.reserve(accessor.count);
    const tinygltf::Buffer& buffer = model.buffers[static_cast<size_t>(bufferView->buffer)];
    for (size_t index = 0; index < accessor.count; ++index) {
        const size_t elementOffset = static_cast<size_t>(stride) * index;
        if (bufferView->byteOffset + accessor.byteOffset + elementOffset + sizeof(float) * 4 > buffer.data.size()) {
            values.clear();
            return values;
        }

        float components[4] = {};
        std::memcpy(components, data + elementOffset, sizeof(components));
        values.emplace_back(components[0], components[1], components[2], components[3]);
    }
    return values;
}

std::vector<uint32_t> readIndexAccessor(const tinygltf::Model& model, const tinygltf::Accessor& accessor)
{
    std::vector<uint32_t> indices;
    if (accessor.type != TINYGLTF_TYPE_SCALAR) {
        return indices;
    }

    const tinygltf::BufferView* bufferView = nullptr;
    int stride = 0;
    const uint8_t* data = accessorData(model, accessor, bufferView, stride);
    if (data == nullptr || bufferView == nullptr) {
        return indices;
    }

    size_t componentSize = 0;
    switch (accessor.componentType) {
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
        componentSize = sizeof(uint8_t);
        break;
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
        componentSize = sizeof(uint16_t);
        break;
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:
        componentSize = sizeof(uint32_t);
        break;
    default:
        return indices;
    }

    indices.reserve(accessor.count);
    const tinygltf::Buffer& buffer = model.buffers[static_cast<size_t>(bufferView->buffer)];
    for (size_t index = 0; index < accessor.count; ++index) {
        const size_t elementOffset = static_cast<size_t>(stride) * index;
        if (bufferView->byteOffset + accessor.byteOffset + elementOffset + componentSize > buffer.data.size()) {
            indices.clear();
            return indices;
        }

        switch (accessor.componentType) {
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
            indices.push_back(*(data + elementOffset));
            break;
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT: {
            uint16_t value = 0;
            std::memcpy(&value, data + elementOffset, sizeof(value));
            indices.push_back(value);
            break;
        }
        case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT: {
            uint32_t value = 0;
            std::memcpy(&value, data + elementOffset, sizeof(value));
            indices.push_back(value);
            break;
        }
        default:
            break;
        }
    }
    return indices;
}

#if METALLIC_HAS_RTXCR_GEOMETRY
float3 unpackRtxcrSnorm8(uint32_t packed)
{
    const auto component = [packed](uint32_t shift) {
        return static_cast<float>(static_cast<int8_t>((packed >> shift) & 0xffu)) / 127.0f;
    };
    return normalizedOr(
        float3(component(0), component(8), component(16)),
        float3(0.0f, 1.0f, 0.0f));
}

bool convertRtxcrLinePrimitiveToDots(
    RenderPrimitive& primitive,
    const std::vector<float>& radii)
{
    if (primitive.mode != TINYGLTF_MODE_LINE ||
        primitive.positions.size() != radii.size() ||
        primitive.indices.size() < 2) {
        return false;
    }

    std::vector<rtxcr::geometry::LineSegment> lineSegments;
    lineSegments.reserve(primitive.indices.size() / 2);
    for (size_t index = 0; index + 1 < primitive.indices.size(); index += 2) {
        const uint32_t vertexIndices[2] = {
            primitive.indices[index],
            primitive.indices[index + 1],
        };
        if (vertexIndices[0] >= primitive.positions.size() ||
            vertexIndices[1] >= primitive.positions.size()) {
            continue;
        }
        const float3 delta = primitive.positions[vertexIndices[1]] - primitive.positions[vertexIndices[0]];
        if (dot(delta, delta) <= 0.000000000001f) {
            continue;
        }

        rtxcr::geometry::LineSegment segment;
        for (uint32_t endpoint = 0; endpoint < 2; ++endpoint) {
            const uint32_t vertexIndex = vertexIndices[endpoint];
            const float3& position = primitive.positions[vertexIndex];
            segment.vertices[endpoint].position[0] = position.x;
            segment.vertices[endpoint].position[1] = position.y;
            segment.vertices[endpoint].position[2] = position.z;
            segment.vertices[endpoint].radius = std::max(radii[vertexIndex], 0.001f);
            if (vertexIndex < primitive.texcoords0.size()) {
                segment.vertices[endpoint].texCoord[0] = primitive.texcoords0[vertexIndex].x;
                segment.vertices[endpoint].texCoord[1] = primitive.texcoords0[vertexIndex].y;
            }
        }
        lineSegments.push_back(segment);
    }

    constexpr size_t kDotsVerticesPerSegment = 12;
    if (lineSegments.empty() ||
        lineSegments.size() > std::numeric_limits<uint32_t>::max() / kDotsVerticesPerSegment) {
        return false;
    }

    const size_t vertexCount = lineSegments.size() * kDotsVerticesPerSegment;
    std::vector<uint32_t> indices(vertexCount);
    std::vector<float> positions(vertexCount * 3u);
    std::vector<uint32_t> normals(vertexCount);
    std::vector<uint32_t> tangents(vertexCount);
    std::vector<float> texcoords(vertexCount * 2u);
    std::vector<float> expandedRadii(vertexCount);
    rtxcr::geometry::convertToDisjointOrthogonalTriangleStrips(
        lineSegments,
        static_cast<uint32_t>(lineSegments.size()),
        indices.data(),
        positions.data(),
        normals.data(),
        tangents.data(),
        texcoords.data(),
        expandedRadii.data());

    primitive.positions.clear();
    primitive.normals.clear();
    primitive.tangents.clear();
    primitive.texcoords0.clear();
    primitive.positions.reserve(vertexCount);
    primitive.normals.reserve(vertexCount);
    primitive.tangents.reserve(vertexCount);
    primitive.texcoords0.reserve(vertexCount);
    primitive.localBounds.reset();
    for (size_t vertexIndex = 0; vertexIndex < vertexCount; ++vertexIndex) {
        const float3 position(
            positions[vertexIndex * 3u],
            positions[vertexIndex * 3u + 1u],
            positions[vertexIndex * 3u + 2u]);
        primitive.positions.push_back(position);
        primitive.localBounds.include(position);
        primitive.normals.push_back(unpackRtxcrSnorm8(normals[vertexIndex]));
        const float3 tangent = unpackRtxcrSnorm8(tangents[vertexIndex]);
        primitive.tangents.emplace_back(tangent.x, tangent.y, tangent.z, 1.0f);
        primitive.texcoords0.emplace_back(
            expandedRadii[vertexIndex],
            texcoords[vertexIndex * 2u + 1u]);
    }

    primitive.indices = std::move(indices);
    primitive.mode = TINYGLTF_MODE_TRIANGLES;
    primitive.vertexCount = primitive.positions.size();
    primitive.indexCount = primitive.indices.size();
    primitive.triangleCount = primitive.indices.size() / 3u;
    primitive.hasAuthoredNormals = true;
    primitive.hasAuthoredTangents = true;
    return true;
}
#endif

bool readFloatArray2(const tinygltf::Value& value, const char* key, float out[2])
{
    if (!value.IsObject() || !value.Has(key)) {
        return false;
    }
    const tinygltf::Value& array = value.Get(key);
    if (!array.IsArray() || array.ArrayLen() < 2) {
        return false;
    }
    for (size_t index = 0; index < 2; ++index) {
        if (!array.Get(index).IsNumber()) {
            return false;
        }
        out[index] = static_cast<float>(array.Get(index).GetNumberAsDouble());
    }
    return true;
}

void setUvTransform(
    RenderTextureInfo& textureInfo,
    const float offset[2],
    const float scale[2],
    float rotation)
{
    const float cosRotation = std::cos(rotation);
    const float sinRotation = std::sin(rotation);
    textureInfo.uvTransform = {
        cosRotation * scale[0],
        -sinRotation * scale[1],
        offset[0],
        sinRotation * scale[0],
        cosRotation * scale[1],
        offset[1],
    };
}

template <typename TextureInfoT>
RenderTextureInfo makeRenderTextureInfo(const TextureInfoT& gltfTextureInfo)
{
    RenderTextureInfo textureInfo;
    textureInfo.textureIndex = gltfTextureInfo.index >= 0 ? gltfTextureInfo.index : kInvalidSceneIndex;
    textureInfo.texCoord = std::max(gltfTextureInfo.texCoord, 0);

    const auto extension = gltfTextureInfo.extensions.find(kExtensionTextureTransform);
    if (extension == gltfTextureInfo.extensions.end()) {
        return textureInfo;
    }

    const tinygltf::Value& transform = extension->second;
    float offset[2] = {0.0f, 0.0f};
    float scale[2] = {1.0f, 1.0f};
    float rotation = 0.0f;
    readFloatArray2(transform, "offset", offset);
    readFloatArray2(transform, "scale", scale);
    if (transform.IsObject() && transform.Has("rotation") && transform.Get("rotation").IsNumber()) {
        rotation = static_cast<float>(transform.Get("rotation").GetNumberAsDouble());
    }
    if (transform.IsObject() && transform.Has("texCoord") && transform.Get("texCoord").IsInt()) {
        textureInfo.texCoord = std::max(transform.Get("texCoord").Get<int>(), 0);
    }
    setUvTransform(textureInfo, offset, scale, rotation);
    return textureInfo;
}

RenderTextureInfo makeRenderTextureInfo(const tinygltf::Value& gltfTextureInfo)
{
    RenderTextureInfo textureInfo;
    if (!gltfTextureInfo.IsObject()) {
        return textureInfo;
    }

    textureInfo.textureIndex = readIntValue(gltfTextureInfo, "index", kInvalidSceneIndex);
    textureInfo.texCoord = std::max(readIntValue(gltfTextureInfo, "texCoord", 0), 0);

    if (!gltfTextureInfo.Has("extensions")) {
        return textureInfo;
    }

    const tinygltf::Value& extensions = gltfTextureInfo.Get("extensions");
    if (!extensions.IsObject() || !extensions.Has(kExtensionTextureTransform)) {
        return textureInfo;
    }

    const tinygltf::Value& transform = extensions.Get(kExtensionTextureTransform);
    float offset[2] = {0.0f, 0.0f};
    float scale[2] = {1.0f, 1.0f};
    float rotation = 0.0f;
    readFloatArray2(transform, "offset", offset);
    readFloatArray2(transform, "scale", scale);
    rotation = readFloatValue(transform, "rotation", 0.0f);
    textureInfo.texCoord = std::max(readIntValue(transform, "texCoord", textureInfo.texCoord), 0);
    setUvTransform(textureInfo, offset, scale, rotation);
    return textureInfo;
}

void readExtensionTextureInfo(
    const tinygltf::Value& object,
    const char* key,
    RenderTextureInfo& textureInfo)
{
    if (!object.IsObject() || !object.Has(key)) {
        return;
    }
    textureInfo = makeRenderTextureInfo(object.Get(key));
}

void clearMeshletClusters(RenderPrimitive& primitive)
{
    primitive.meshletClusters.clear();
    primitive.meshletVertices.clear();
    primitive.meshletTriangles.clear();
}

void clearMeshletLods(RenderPrimitive& primitive)
{
    primitive.meshletLodLevels.clear();
    primitive.meshletLodGroups.clear();
    primitive.meshletLodClusters.clear();
    primitive.meshletLodVertices.clear();
    primitive.meshletLodTriangles.clear();
}

bool buildTriangleIndexBuffer(const RenderPrimitive& primitive, std::vector<uint32_t>& outIndices)
{
    outIndices.clear();
    if (primitive.mode != TINYGLTF_MODE_TRIANGLES ||
        primitive.positions.size() < 3 ||
        primitive.positions.size() > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    const size_t indexCount = primitive.indices.empty()
        ? (primitive.positions.size() / 3) * 3
        : (primitive.indices.size() / 3) * 3;
    if (indexCount < 3) {
        return false;
    }

    outIndices.reserve(indexCount);
    if (primitive.indices.empty()) {
        for (uint32_t index = 0; index < static_cast<uint32_t>(indexCount); ++index) {
            outIndices.push_back(index);
        }
    } else {
        for (size_t index = 0; index < indexCount; ++index) {
            const uint32_t vertexIndex = primitive.indices[index];
            if (vertexIndex >= primitive.positions.size()) {
                outIndices.clear();
                return false;
            }
            outIndices.push_back(vertexIndex);
        }
    }

    return true;
}

bool prepareMeshletCluster(
    const RenderPrimitive& primitive,
    MeshletCluster& cluster,
    const uint32_t* vertices,
    uint32_t vertexCount,
    const uint8_t* triangles,
    uint32_t triangleCount,
    uint32_t lodLevel,
    int32_t lodGroupIndex,
    uint32_t lodGroupChildIndex,
    int32_t refinedGroupIndex,
    float lodError)
{
    if (vertexCount == 0 ||
        triangleCount == 0 ||
        vertexCount > kMeshletClusterMaxVertices ||
        triangleCount > kMeshletClusterMaxTriangles) {
        return false;
    }

    for (uint32_t vertexIndex = 0; vertexIndex < vertexCount; ++vertexIndex) {
        if (vertices[vertexIndex] >= primitive.positions.size()) {
            return false;
        }
    }
    for (uint32_t index = 0; index < triangleCount * 3u; ++index) {
        if (triangles[index] >= vertexCount) {
            return false;
        }
    }

    cluster.vertexCount = vertexCount;
    cluster.triangleCount = triangleCount;
    cluster.lodLevel = lodLevel;
    cluster.lodGroupChildIndex = lodGroupChildIndex;
    cluster.lodGroupIndex = lodGroupIndex;
    cluster.refinedGroupIndex = refinedGroupIndex;
    cluster.lodError = lodError;

    const float* positions = reinterpret_cast<const float*>(primitive.positions.data());
    const meshopt_Bounds bounds = meshopt_computeMeshletBounds(
        vertices,
        triangles,
        triangleCount,
        positions,
        primitive.positions.size(),
        sizeof(float3));
    cluster.boundingSphereCenter = float3(bounds.center[0], bounds.center[1], bounds.center[2]);
    cluster.boundingSphereRadius = bounds.radius;
    cluster.coneApex = float3(bounds.cone_apex[0], bounds.cone_apex[1], bounds.cone_apex[2]);
    cluster.coneAxis = float3(bounds.cone_axis[0], bounds.cone_axis[1], bounds.cone_axis[2]);
    cluster.coneCutoff = bounds.cone_cutoff;
    cluster.packedCone = {
        bounds.cone_axis_s8[0],
        bounds.cone_axis_s8[1],
        bounds.cone_axis_s8[2],
        bounds.cone_cutoff_s8,
    };

    for (uint32_t localVertexIndex = 0; localVertexIndex < vertexCount; ++localVertexIndex) {
        cluster.bounds.include(primitive.positions[vertices[localVertexIndex]]);
    }

    return true;
}

bool appendMeshletCluster(
    const RenderPrimitive& primitive,
    std::vector<MeshletCluster>& outClusters,
    std::vector<uint32_t>& outVertices,
    std::vector<uint8_t>& outTriangles,
    const uint32_t* vertices,
    uint32_t vertexCount,
    const uint8_t* triangles,
    uint32_t triangleCount,
    uint32_t lodLevel,
    int32_t lodGroupIndex,
    uint32_t lodGroupChildIndex,
    int32_t refinedGroupIndex,
    float lodError)
{
    if (outVertices.size() + vertexCount > std::numeric_limits<uint32_t>::max() ||
        outTriangles.size() + static_cast<size_t>(triangleCount) * 3u > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    MeshletCluster cluster;
    if (!prepareMeshletCluster(primitive, cluster, vertices, vertexCount, triangles, triangleCount,
            lodLevel, lodGroupIndex, lodGroupChildIndex, refinedGroupIndex, lodError)) {
        return false;
    }
    cluster.vertexOffset = static_cast<uint32_t>(outVertices.size());
    cluster.triangleOffset = static_cast<uint32_t>(outTriangles.size());
    outVertices.insert(outVertices.end(), vertices, vertices + vertexCount);
    outTriangles.insert(outTriangles.end(), triangles, triangles + static_cast<size_t>(triangleCount) * 3u);
    outClusters.push_back(cluster);
    return true;
}

clodConfig makeMeshletLodConfig()
{
    clodConfig config = clodDefaultConfigRT(kMeshletClusterMaxTriangles);
    config.max_vertices = kMeshletClusterMaxVertices;
    config.partition_size = kMeshletLODGroupSize;
    config.partition_spatial = true;
    config.partition_sort = true;
    config.cluster_fill_weight = kMeshletClusterFillWeight;
    config.optimize_clusters = true;
    config.optimize_clusters_level = 1;
    config.simplify_error_merge_previous = kMeshletLODErrorMergePrevious;
    config.simplify_error_merge_additive = kMeshletLODErrorMergeAdditive;

    while (config.partition_size > 1 &&
        config.partition_size + config.partition_size / 3u > kMeshletLODGroupSize) {
        --config.partition_size;
    }
    return config;
}

bool meshletLodNormalsHaveSeam(const float* a, const float* b)
{
    const double aLength = std::sqrt(double(a[0]) * a[0] + double(a[1]) * a[1] + double(a[2]) * a[2]);
    const double bLength = std::sqrt(double(b[0]) * b[0] + double(b[1]) * b[1] + double(b[2]) * b[2]);
    if (!(aLength > 0.0) || !(bLength > 0.0) || !std::isfinite(aLength) || !std::isfinite(bLength)) {
        return a[0] != b[0] || a[1] != b[1] || a[2] != b[2];
    }
    // Authored normals need not be unit length. Compare their directions so a
    // small-magnitude hard edge cannot be mistaken for harmless normal noise.
    for (size_t component = 0; component < 3; ++component) {
        if (std::abs(a[component] / aLength - b[component] / bLength) > kMeshletLODNormalSeamTolerance) {
            return true;
        }
    }
    return false;
}

struct PreparedMeshletLODGroup {
    MeshletLODGroup group;
    std::vector<MeshletCluster> clusters;
    std::vector<uint32_t> vertices;
    std::vector<uint8_t> triangles;
    bool valid = true;
};

struct MeshletLODWorkerScratch {
    std::vector<unsigned int> merged;
    std::array<uint32_t, kMeshletClusterMaxTriangles * 3u> localVertices{};
    std::array<uint8_t, kMeshletClusterMaxTriangles * 3u> localTriangles{};
    PreparedMeshletLODGroup output;
};

void prepareClusterLodGroup(
    const RenderPrimitive& primitive,
    const std::vector<clod::Cluster>& clusters,
    const std::vector<int>& group,
    const clodBounds& simplified,
    int depth,
    MeshletLODWorkerScratch& scratch)
{
    PreparedMeshletLODGroup& output = scratch.output;
    output.group = {};
    output.clusters.clear();
    output.vertices.clear();
    output.triangles.clear();
    output.valid = depth >= 0 && !group.empty();
    if (!output.valid) { return; }
    output.group.clusterCount = static_cast<uint32_t>(group.size());
    output.group.lodLevel = static_cast<uint32_t>(depth);
    output.group.boundingSphereCenter = float3(simplified.center[0], simplified.center[1], simplified.center[2]);
    output.group.boundingSphereRadius = simplified.radius;
    output.group.maxQuadricError = simplified.error;
    output.clusters.reserve(group.size());
    output.vertices.reserve(group.size() * kMeshletClusterMaxVertices);
    output.triangles.reserve(group.size() * kMeshletClusterMaxTriangles * 3u);
    for (size_t groupIndex = 0; groupIndex < group.size(); ++groupIndex) {
        const clod::Cluster& cluster = clusters[group[groupIndex]];
        if (cluster.indices.empty() || cluster.indices.size() % 3u != 0 ||
            cluster.indices.size() > scratch.localTriangles.size() ||
            cluster.vertices > kMeshletClusterMaxVertices) {
            output.valid = false;
            return;
        }
        const size_t vertexCount = clodLocalIndices(scratch.localVertices.data(), scratch.localTriangles.data(),
            cluster.indices.data(), cluster.indices.size());
        if (vertexCount == 0 || vertexCount > kMeshletClusterMaxVertices || vertexCount != cluster.vertices) {
            output.valid = false;
            return;
        }
        const uint32_t triangleCount = static_cast<uint32_t>(cluster.indices.size() / 3u);
        meshopt_optimizeMeshlet(scratch.localVertices.data(), scratch.localTriangles.data(),
            triangleCount, vertexCount);
        MeshletCluster prepared;
        if (!prepareMeshletCluster(primitive, prepared, scratch.localVertices.data(),
                static_cast<uint32_t>(vertexCount), scratch.localTriangles.data(), triangleCount,
                output.group.lodLevel, kInvalidSceneIndex, static_cast<uint32_t>(groupIndex),
                cluster.refined, cluster.bounds.error)) {
            output.valid = false;
            return;
        }
        prepared.vertexOffset = static_cast<uint32_t>(output.vertices.size());
        prepared.triangleOffset = static_cast<uint32_t>(output.triangles.size());
        output.vertices.insert(output.vertices.end(), scratch.localVertices.begin(),
            scratch.localVertices.begin() + vertexCount);
        output.triangles.insert(output.triangles.end(), scratch.localTriangles.begin(),
            scratch.localTriangles.begin() + cluster.indices.size());
        output.group.bounds.include(prepared.bounds);
        output.clusters.push_back(prepared);
    }
}

struct MeshletLODGroupResult {
    clodBounds bounds{};
    std::vector<clod::Cluster> split;
    uint64_t inputTriangleCount = 0;
    uint64_t targetTriangleCount = 0;
    uint64_t simplifiedTriangleCount = 0;
    int refined = kInvalidSceneIndex;
    bool terminal = false;
    bool emptyResult = false;
    bool noReduction = false;
};

// Own one CLOD level's immutable inputs, result records and bounded scratch.
// Both the joined cooker and the asynchronous SceneLoader use these operations.
struct ClusterLODWork {
    ClusterLODWork(const RenderPrimitive& source, clodConfig settings, clodMesh input,
        bool hasNormals, MeshletBuildOptions buildOptions, size_t workerCount)
        : primitive(source), config(settings), mesh(input), options(buildOptions),
          workerScratch(workerCount), locks(mesh.vertex_count), remap(mesh.vertex_count)
    {
        assert(mesh.vertex_attributes_stride % sizeof(float) == 0);
        assert(mesh.attribute_count * sizeof(float) <= mesh.vertex_attributes_stride);
        assert(mesh.attribute_protect_mask <
            (1u << (mesh.vertex_attributes_stride / sizeof(float))));

        meshopt_generatePositionRemap(
            remap.data(),
            mesh.vertex_positions,
            mesh.vertex_count,
            mesh.vertex_positions_stride);

        if (primitive.lockMeshletLODBoundary) {
            std::vector<unsigned int> adjacency(mesh.index_count * 2);
            meshopt_generateAdjacencyIndexBuffer(adjacency.data(), mesh.indices, mesh.index_count,
                mesh.vertex_positions, mesh.vertex_count, mesh.vertex_positions_stride);
            boundaryLocks.resize(mesh.vertex_count);
            for (size_t triangle = 0; triangle < adjacency.size(); triangle += 6) {
                for (size_t edge = 0; edge < 6; edge += 2) {
                    const auto start = adjacency[triangle + edge];
                    // meshoptimizer repeats the starting vertex when the opposite edge is absent.
                    if (adjacency[triangle + edge + 1] != start) { continue; }
                    const auto end = adjacency[triangle + (edge + 2) % 6];
                    boundaryLocks[remap[start]] = meshopt_SimplifyVertex_Lock;
                    boundaryLocks[remap[end]] = meshopt_SimplifyVertex_Lock;
                }
            }
            for (size_t vertex = 0; vertex < boundaryLocks.size(); ++vertex) {
                boundaryLocks[vertex] = boundaryLocks[remap[vertex]];
            }
            mesh.vertex_lock = boundaryLocks.data();
        }

        if (mesh.attribute_protect_mask != 0) {
            const size_t maxAttributes = mesh.vertex_attributes_stride / sizeof(float);
            for (size_t vertexIndex = 0; vertexIndex < mesh.vertex_count; ++vertexIndex) {
                const unsigned int remappedVertex = remap[vertexIndex];
                if (remappedVertex == vertexIndex) { continue; }
                const bool normalSeam = hasNormals && meshletLodNormalsHaveSeam(
                    mesh.vertex_attributes + vertexIndex * maxAttributes,
                    mesh.vertex_attributes + remappedVertex * maxAttributes);
                for (size_t attributeIndex = 0; attributeIndex < maxAttributes; ++attributeIndex) {
                    // Quantized/imported normals often differ slightly at every
                    // triangle corner. Keep those differences in the weighted
                    // attribute error instead of turning them into hard seams.
                    // UVs and tangent handedness remain protected exactly; no
                    // source attribute is modified or welded by this threshold.
                    const float value = mesh.vertex_attributes[vertexIndex * maxAttributes + attributeIndex];
                    const float canonical = mesh.vertex_attributes[remappedVertex * maxAttributes + attributeIndex];
                    const bool different = hasNormals && attributeIndex < 3
                        ? normalSeam
                        : value != canonical;
                    if ((mesh.attribute_protect_mask & (1u << attributeIndex)) != 0 &&
                        different) {
                        locks[vertexIndex] |= meshopt_SimplifyVertex_Protect;
                    }
                }
            }
        }

        if (options.lodStats) {
            options.lodStats->protectedVertexCount = static_cast<uint64_t>(std::count_if(
                locks.begin(), locks.end(), [](unsigned char lock) {
                    return (lock & meshopt_SimplifyVertex_Protect) != 0;
                }));
        }
        clusters = clod::clusterize(config, mesh, mesh.indices, mesh.index_count);
    }

    void computeBounds(size_t clusterIndex)
    {
        clod::Cluster& cluster = clusters[clusterIndex];
        cluster.bounds = clod::boundsCompute(mesh, cluster.indices, 0.0f);
    }

    void initializePending()
    {
        pending.resize(clusters.size());
        for (size_t index = 0; index < clusters.size(); ++index) {
            pending[index] = static_cast<int>(index);
        }
    }

    void partitionLevel()
    {
        groups = clod::partition(config, mesh, clusters, pending, remap);
        clod::lockBoundary(locks, groups, clusters, remap, mesh.vertex_lock);
        results.clear();
        results.resize(groups.size());
    }

    void prepareGroup(size_t taskIndex, size_t workerIndex)
    {
        const std::vector<int>& group = groups[taskIndex];
        MeshletLODWorkerScratch& scratch = workerScratch[workerIndex];
        std::vector<unsigned int>& merged = scratch.merged;
        merged.clear();
        merged.reserve(group.size() * config.max_triangles * 3u);
        for (const int clusterIndex : group) {
            merged.insert(merged.end(), clusters[clusterIndex].indices.begin(),
                clusters[clusterIndex].indices.end());
        }

        const size_t targetSize =
            static_cast<size_t>((merged.size() / 3u) * config.simplify_ratio) * 3u;
        MeshletLODGroupResult& result = results[taskIndex];
#if MESHOPTIMIZER_VERSION >= 1020
        result.bounds = clod::mergeGroups(clusters, group);
#else
        result.bounds = clod::boundsMerge(clusters, group);
#endif
        float error = 0.0f;
        std::vector<unsigned int> simplified =
            clod::simplify(config, mesh, merged, locks, targetSize, &error);
        if (options.lodStats) {
            result.inputTriangleCount = merged.size() / 3u;
            result.targetTriangleCount = targetSize / 3u;
            result.simplifiedTriangleCount = simplified.size() / 3u;
        }
        result.emptyResult = simplified.empty();
        result.noReduction = simplified.size() > merged.size() * config.simplify_threshold;
        if (result.emptyResult || result.noReduction) {
            result.bounds.error = FLT_MAX;
            result.terminal = true;
        } else {
            result.bounds.error = std::max(
                result.bounds.error * config.simplify_error_merge_previous,
                error) + error * config.simplify_error_merge_additive;
            result.split = clod::clusterize(config, mesh, simplified.data(), simplified.size());
        }

        prepareClusterLodGroup(primitive, clusters, group, result.bounds, depth, scratch);
    }

    template <typename Output>
    void publishGroup(size_t taskIndex, size_t workerIndex, Output& output)
    {
        const std::vector<int>& group = groups[taskIndex];
        MeshletLODWorkerScratch& scratch = workerScratch[workerIndex];
        MeshletLODGroupResult& result = results[taskIndex];
        result.refined = output(scratch.output);
        // Partitioned groups own disjoint input index vectors. Their
        // storage can be released after output without retaining old LODs.
        for (const int clusterIndex : group) {
            std::vector<unsigned int>().swap(clusters[clusterIndex].indices);
        }
    }

    void mergeLevel()
    {
        MeshletLODDepthBuildStats* depthStats = nullptr;
        if (options.lodStats) {
            depthStats = &options.lodStats->depths.emplace_back();
            depthStats->depth = static_cast<uint32_t>(depth);
        }
        pending.clear();
        for (size_t taskIndex = 0; taskIndex < groups.size(); ++taskIndex) {
            MeshletLODGroupResult& result = results[taskIndex];
            if (depthStats) {
                ++depthStats->inputGroupCount;
                depthStats->inputClusterCount += groups[taskIndex].size();
                depthStats->inputTriangleCount += result.inputTriangleCount;
                ++depthStats->simplificationAttemptCount;
                depthStats->targetTriangleCount += result.targetTriangleCount;
                depthStats->simplifiedTriangleCount += result.simplifiedTriangleCount;
                if (result.terminal) {
                    ++depthStats->terminalGroupCount;
                    depthStats->terminalClusterCount += groups[taskIndex].size();
                    depthStats->terminalTriangleCount += result.inputTriangleCount;
                }
                depthStats->emptyResultGroupCount += result.emptyResult ? 1u : 0u;
                depthStats->noReductionGroupCount += result.noReduction ? 1u : 0u;
            }
            if (result.terminal) {
                continue;
            }
            for (clod::Cluster& cluster : result.split) {
                cluster.refined = result.refined;
                cluster.bounds = result.bounds;
                clusters.push_back(std::move(cluster));
                pending.push_back(static_cast<int>(clusters.size() - 1u));
            }
        }
        ++depth;
        // Match the joined loop's per-level lifetime before partitioning again.
        std::vector<MeshletLODGroupResult>().swap(results);
        std::vector<std::vector<int>>().swap(groups);
    }

    template <typename Output>
    void finishRoot(Output& output)
    {
        if (!pending.empty()) {
            assert(pending.size() == 1);
            if (options.lodStats) {
                MeshletLODDepthBuildStats& depthStats = options.lodStats->depths.emplace_back();
                depthStats.depth = static_cast<uint32_t>(depth);
                depthStats.inputGroupCount = 1;
                depthStats.inputClusterCount = 1;
                depthStats.inputTriangleCount = clusters[pending.front()].indices.size() / 3u;
                depthStats.terminalGroupCount = 1;
                depthStats.terminalClusterCount = 1;
                depthStats.terminalTriangleCount = depthStats.inputTriangleCount;
            }
            clodBounds bounds = clusters[pending.front()].bounds;
            bounds.error = FLT_MAX;
            prepareClusterLodGroup(primitive, clusters, pending, bounds, depth, workerScratch.front());
            output(workerScratch.front().output);
        }
    }

    const RenderPrimitive& primitive;
    clodConfig config;
    clodMesh mesh;
    MeshletBuildOptions options;
    std::vector<MeshletLODWorkerScratch> workerScratch;
    std::vector<unsigned char> locks;
    std::vector<unsigned char> boundaryLocks;
    std::vector<unsigned int> remap;
    std::vector<clod::Cluster> clusters;
    std::vector<int> pending;
    std::vector<std::vector<int>> groups;
    std::vector<MeshletLODGroupResult> results;
    int depth = 0;
};

template <typename Output>
size_t buildClusterLodParallel(const RenderPrimitive& primitive, clodConfig config, clodMesh mesh,
    bool hasNormals, Output& output, const MeshletBuildOptions& options)
{
    // The external joined cooker retains its original bounded ordered append.
    const size_t hardwareThreads = std::max<size_t>(1u, std::thread::hardware_concurrency());
    const size_t workerCount = options.maxWorkers != 0 ?
        std::min<size_t>(options.maxWorkers, hardwareThreads) :
        std::max<size_t>(1u, hardwareThreads / 2u);
    MeshletBuildParallel& parallel = MeshletBuildParallel::shared(workerCount);
    ClusterLODWork work(primitive, config, mesh, hasNormals, options, parallel.workerCount());
    parallel.forEach(work.clusters.size(), [&](size_t index, size_t) { work.computeBounds(index); });
    work.initializePending();
    while (work.pending.size() > 1) {
        work.partitionLevel();
        std::mutex outputMutex;
        std::condition_variable outputReady;
        size_t nextOutput = 0;
        bool outputCancelled = false;
        parallel.forEach(work.groups.size(), [&](size_t index, size_t worker) {
            try {
                work.prepareGroup(index, worker);
                std::unique_lock lock(outputMutex);
                outputReady.wait(lock, [&] { return outputCancelled || nextOutput == index; });
                if (outputCancelled) { return; }
                work.publishGroup(index, worker, output);
                ++nextOutput;
                lock.unlock();
                outputReady.notify_all();
            } catch (...) {
                {
                    std::lock_guard lock(outputMutex);
                    outputCancelled = true;
                }
                outputReady.notify_all();
                throw;
            }
        });
        work.mergeLevel();
    }
    work.finishRoot(output);
    return work.clusters.size();
}

bool buildMeshletClusters(RenderPrimitive& primitive)
{
    clearMeshletClusters(primitive);

    std::vector<uint32_t> clusterIndices;
    if (!buildTriangleIndexBuffer(primitive, clusterIndices)) {
        return false;
    }

    const size_t meshletBound =
        meshopt_buildMeshletsBound(clusterIndices.size(), kMeshletClusterMaxVertices, kMeshletClusterMinTriangles);
    if (meshletBound == 0) {
        return false;
    }

    std::vector<meshopt_Meshlet> meshlets(meshletBound);
    std::vector<uint32_t> meshletVertices(clusterIndices.size());
    std::vector<uint8_t> meshletTriangles(clusterIndices.size());

    const float* positions = reinterpret_cast<const float*>(primitive.positions.data());
    const size_t meshletCount = meshopt_buildMeshletsSpatial(
        meshlets.data(),
        meshletVertices.data(),
        meshletTriangles.data(),
        clusterIndices.data(),
        clusterIndices.size(),
        positions,
        primitive.positions.size(),
        sizeof(float3),
        kMeshletClusterMaxVertices,
        kMeshletClusterMinTriangles,
        kMeshletClusterMaxTriangles,
        kMeshletClusterFillWeight);

    meshlets.resize(meshletCount);
    primitive.meshletClusters.reserve(meshletCount);
    primitive.meshletVertices.reserve(clusterIndices.size());
    primitive.meshletTriangles.reserve(clusterIndices.size());

    for (const meshopt_Meshlet& meshlet : meshlets) {
        if (meshlet.vertex_count == 0 || meshlet.triangle_count == 0) {
            continue;
        }

        uint32_t* const vertices = meshletVertices.data() + meshlet.vertex_offset;
        uint8_t* const triangles = meshletTriangles.data() + meshlet.triangle_offset;
        meshopt_optimizeMeshlet(vertices, triangles, meshlet.triangle_count, meshlet.vertex_count);

        if (!appendMeshletCluster(
                primitive,
                primitive.meshletClusters,
                primitive.meshletVertices,
                primitive.meshletTriangles,
                vertices,
                meshlet.vertex_count,
                triangles,
                meshlet.triangle_count,
                0,
                kInvalidSceneIndex,
                0,
                kInvalidSceneIndex,
                0.0f)) {
            clearMeshletClusters(primitive);
            return false;
        }
    }

    if (primitive.meshletClusters.empty()) {
        clearMeshletClusters(primitive);
        return false;
    }
    return true;
}

void canonicalizeMeshletLodIndices(
    const RenderPrimitive& primitive,
    bool hasNormals,
    bool hasUv,
    bool hasTangents,
    std::vector<uint32_t>& indices,
    MeshletLODBuildStats* stats)
{
    // Tangent generation can leave identical tuples at different source IDs.
    // Compare only attribute bytes, excluding float3 storage padding, so these
    // duplicates do not become artificial topology seams in the simplifier.
    std::array<meshopt_Stream, 4> streams{};
    size_t streamCount = 0;
    streams[streamCount++] = {primitive.positions.data(), 3 * sizeof(float), sizeof(float3)};
    if (hasNormals) {
        streams[streamCount++] = {primitive.normals.data(), 3 * sizeof(float), sizeof(float3)};
    }
    if (hasUv) {
        streams[streamCount++] = {primitive.texcoords0.data(), 2 * sizeof(float), sizeof(float2)};
    }
    if (hasTangents) {
        streams[streamCount++] = {primitive.tangents.data(), 4 * sizeof(float), sizeof(float4)};
    }

    std::vector<unsigned int> remap(primitive.positions.size());
    const size_t uniqueVertexCount = meshopt_generateVertexRemapMulti(
        remap.data(),
        indices.data(),
        indices.size(),
        primitive.positions.size(),
        streams.data(),
        streamCount);
    constexpr unsigned int invalidVertex = ~0u;
    if (stats) {
        stats->referencedSourceVertexCount = static_cast<uint64_t>(std::count_if(
            remap.begin(), remap.end(), [](unsigned int vertex) {
                return vertex != invalidVertex;
            }));
        stats->uniqueAttributeVertexCount = uniqueVertexCount;
    }

    // Convert compact remap IDs back to existing, exactly equivalent source IDs.
    // Only this local index copy changes; source streams, indices and triangle
    // order/count/winding remain intact, including any pre-existing degenerates.
    std::vector<unsigned int> representatives(uniqueVertexCount, invalidVertex);
    for (uint32_t& index : indices) {
        unsigned int& representative = representatives[remap[index]];
        if (representative == invalidVertex) {
            representative = index;
        }
        index = representative;
    }
}

void recordMeshletLodAttributeDifference(
    MeshletLODAttributeDifferenceStats& stats,
    const float* values,
    const float* remappedValues,
    size_t componentCount)
{
    bool different = false;
    bool finite = true;
    double maxDifference = 0.0;
    for (size_t component = 0; component < componentCount; ++component) {
        different |= values[component] != remappedValues[component];
        const double difference = std::abs(
            double(values[component]) - double(remappedValues[component]));
        finite &= std::isfinite(difference);
        if (std::isfinite(difference)) {
            maxDifference = std::max(maxDifference, difference);
        }
    }
    if (!different) {
        return;
    }
    ++stats.differentVertexCount;
    if (!finite) {
        ++stats.nonFiniteDifferenceVertexCount;
        return;
    }
    stats.maxComponentAbsoluteDifference = std::max(
        stats.maxComponentAbsoluteDifference, maxDifference);
    for (size_t threshold = 0; threshold < stats.kThresholds.size(); ++threshold) {
        if (maxDifference <= stats.kThresholds[threshold]) {
            ++stats.atOrBelowThresholdCounts[threshold];
        }
    }
}

void collectMeshletLodAttributeStats(
    const RenderPrimitive& primitive,
    bool hasNormals,
    bool hasUv,
    bool hasTangents,
    MeshletLODBuildStats& stats)
{
    std::vector<unsigned int> remap(primitive.positions.size());
    meshopt_generatePositionRemap(
        remap.data(),
        reinterpret_cast<const float*>(primitive.positions.data()),
        primitive.positions.size(),
        sizeof(float3));
    for (size_t vertex = 0; vertex < primitive.positions.size(); ++vertex) {
        const unsigned int remappedVertex = remap[vertex];
        if (remappedVertex == vertex) {
            ++stats.uniquePositionCount;
            continue;
        }
        ++stats.remappedVertexCount;
        if (hasNormals) {
            recordMeshletLodAttributeDifference(
                stats.normalDifferences,
                &primitive.normals[vertex].x,
                &primitive.normals[remappedVertex].x,
                3);
        }
        if (hasUv) {
            recordMeshletLodAttributeDifference(
                stats.uvDifferences,
                &primitive.texcoords0[vertex].x,
                &primitive.texcoords0[remappedVertex].x,
                2);
        }
        if (hasTangents && primitive.tangents[vertex].w != primitive.tangents[remappedVertex].w) {
            ++stats.tangentSignDifferentVertexCount;
        }
    }
}

struct MeshletLODInput {
    MeshletLODInput(RenderPrimitive& primitive, const MeshletBuildOptions& options)
    {
        clearMeshletLods(primitive);
        if (options.lodStats) {
            *options.lodStats = {};
            options.lodStats->sourceVertexCount = primitive.positions.size();
        }

        if (!buildTriangleIndexBuffer(primitive, clusterIndices)) {
            return;
        }
        if (options.lodStats) {
            options.lodStats->sourceTriangleCount = clusterIndices.size() / 3u;
        }

        config = makeMeshletLodConfig();
        // Keep the source streams untouched: CLOD emits indices into these vertices.
        // UVs contribute error in tile units; their discontinuities, significant
        // normal seams and tangent handedness are protected in permissive simplification.
        // Do not use the sloppy fallback for attributed meshes: it ignores seams.
        hasNormals = primitive.normals.size() == primitive.positions.size();
        const bool hasUv = primitive.texcoords0.size() == primitive.positions.size();
        const bool hasTangents = primitive.tangents.size() == primitive.positions.size();
        canonicalizeMeshletLodIndices(
            primitive, hasNormals, hasUv, hasTangents, clusterIndices, options.lodStats);
        if (options.lodStats) {
            collectMeshletLodAttributeStats(primitive, hasNormals, hasUv, hasTangents, *options.lodStats);
        }
        const size_t attributeCount = (hasNormals ? 3 : 0) + (hasUv ? 2 : 0) + (hasTangents ? 4 : 0);
        attributes.resize(primitive.positions.size() * attributeCount);
        uint32_t protectMask = 0;
        if (hasNormals) { protectMask |= 7u; weights.insert(weights.end(), 3, 0.5f); }
        if (hasUv) {
            protectMask |= 3u << weights.size();
            weights.insert(weights.end(), 2, 0.5f);
        }
        if (hasTangents) {
            weights.insert(weights.end(), 3, 0.0f);
            protectMask |= 1u << weights.size();
            weights.push_back(0.0f);
        }
        for (size_t v = 0; v < primitive.positions.size(); ++v) {
            size_t a = v * attributeCount;
            if (hasNormals) { std::memcpy(attributes.data() + a, &primitive.normals[v].x, 3 * sizeof(float)); a += 3; }
            if (hasUv) { attributes[a++] = primitive.texcoords0[v].x; attributes[a++] = primitive.texcoords0[v].y; }
            if (hasTangents) { std::memcpy(attributes.data() + a, &primitive.tangents[v].x, 4 * sizeof(float)); }
        }
        if (attributeCount != 0) { config.simplify_fallback_sloppy = false; }

        mesh.indices = clusterIndices.data();
        mesh.index_count = clusterIndices.size();
        mesh.vertex_count = primitive.positions.size();
        mesh.vertex_positions = reinterpret_cast<const float*>(primitive.positions.data());
        mesh.vertex_positions_stride = sizeof(float3);
        if (attributeCount != 0) {
            mesh.vertex_attributes = attributes.data();
            mesh.vertex_attributes_stride = sizeof(float) * attributeCount;
            mesh.attribute_weights = weights.data();
            mesh.attribute_count = attributeCount;
            mesh.attribute_protect_mask = protectMask;
        }

        primitive.meshletLodLevels.reserve(16);
        primitive.meshletLodGroups.reserve(std::max<size_t>(1, primitive.meshletClusters.size()));
        primitive.meshletLodClusters.reserve(std::max<size_t>(1, primitive.meshletClusters.size() * 2u));
        primitive.meshletLodVertices.reserve(std::max<size_t>(clusterIndices.size(), primitive.meshletVertices.size() * 2u));
        primitive.meshletLodTriangles.reserve(std::max<size_t>(clusterIndices.size(), primitive.meshletTriangles.size() * 2u));
        valid = true;
    }

    std::vector<uint32_t> clusterIndices;
    std::vector<float> attributes;
    std::vector<float> weights;
    clodConfig config{};
    clodMesh mesh{};
    bool hasNormals = false;
    bool valid = false;
};

class MeshletLODOutput {
public:
    explicit MeshletLODOutput(RenderPrimitive& primitive) : primitive_(primitive)
    {
    }

    int operator()(const PreparedMeshletLODGroup& prepared)
    {
        if (!success_ || !prepared.valid || prepared.clusters.empty() ||
            primitive_.meshletLodGroups.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
            primitive_.meshletLodClusters.size() + prepared.clusters.size() > std::numeric_limits<uint32_t>::max() ||
            primitive_.meshletLodVertices.size() + prepared.vertices.size() > std::numeric_limits<uint32_t>::max() ||
            primitive_.meshletLodTriangles.size() + prepared.triangles.size() > std::numeric_limits<uint32_t>::max()) {
            success_ = false;
            return kInvalidSceneIndex;
        }

        const uint32_t lodLevel = prepared.group.lodLevel;
        while (primitive_.meshletLodLevels.size() <= lodLevel) {
            MeshletLODLevel level;
            level.groupOffset = static_cast<uint32_t>(primitive_.meshletLodGroups.size());
            level.clusterOffset = static_cast<uint32_t>(primitive_.meshletLodClusters.size());
            level.minBoundingSphereRadius = std::numeric_limits<float>::max();
            level.minMaxQuadricError = std::numeric_limits<float>::max();
            primitive_.meshletLodLevels.push_back(level);
        }

        const int32_t groupIndex = static_cast<int32_t>(primitive_.meshletLodGroups.size());
        MeshletLODGroup lodGroup = prepared.group;
        lodGroup.clusterOffset = static_cast<uint32_t>(primitive_.meshletLodClusters.size());
        const uint32_t vertexOffset = static_cast<uint32_t>(primitive_.meshletLodVertices.size());
        const uint32_t triangleOffset = static_cast<uint32_t>(primitive_.meshletLodTriangles.size());
        primitive_.meshletLodVertices.insert(primitive_.meshletLodVertices.end(),
            prepared.vertices.begin(), prepared.vertices.end());
        primitive_.meshletLodTriangles.insert(primitive_.meshletLodTriangles.end(),
            prepared.triangles.begin(), prepared.triangles.end());
        for (MeshletCluster cluster : prepared.clusters) {
            cluster.vertexOffset += vertexOffset;
            cluster.triangleOffset += triangleOffset;
            cluster.lodGroupIndex = groupIndex;
            primitive_.meshletLodClusters.push_back(cluster);
        }

        MeshletLODLevel& level = primitive_.meshletLodLevels[lodLevel];
        ++level.groupCount;
        level.clusterCount += lodGroup.clusterCount;
        level.minBoundingSphereRadius = std::min(level.minBoundingSphereRadius, lodGroup.boundingSphereRadius);
        level.minMaxQuadricError = std::min(level.minMaxQuadricError, lodGroup.maxQuadricError);

        primitive_.meshletLodGroups.push_back(lodGroup);
        return groupIndex;
    }

    bool finish()
    {
        if (!success_ || primitive_.meshletLodLevels.empty() ||
            primitive_.meshletLodGroups.empty() || primitive_.meshletLodClusters.empty()) {
            clearMeshletLods(primitive_);
            return false;
        }
        return true;
    }

private:
    RenderPrimitive& primitive_;
    bool success_ = true;
};

bool buildMeshletLods(RenderPrimitive& primitive, const MeshletBuildOptions& options = {})
{
    MeshletLODInput input(primitive, options);
    if (!input.valid) { return false; }
    MeshletLODOutput output(primitive);
    buildClusterLodParallel(primitive, input.config, input.mesh, input.hasNormals, output, options);
    return output.finish();
}

class DeferredMeshletBuildImpl final : public DeferredMeshletBuild {
public:
    DeferredMeshletBuildImpl(RenderPrimitive& primitive, uint32_t workerCount)
        : input_(primitive, {}), output_(primitive)
    {
        if (input_.valid) {
            work_ = std::make_unique<ClusterLODWork>(primitive, input_.config, input_.mesh,
                input_.hasNormals, MeshletBuildOptions{}, workerCount);
        } else {
            stage_ = Stage::Complete;
        }
    }

    bool complete() const override
    {
        return stage_ == Stage::Complete;
    }

    std::expected<task::TaskNodeHandle, task::TaskError> addStage(
        task::TaskGraph& graph, task::TaskDesc desc) override
    {
        assert(!complete());
        if (stage_ == Stage::Bounds) {
            assert(work_->clusters.size() <= UINT32_MAX);
            desc.name += ".Bounds";
            const auto nodes = task::addParallelFor(graph, std::move(desc), 0,
                static_cast<uint32_t>(work_->clusters.size()),
                {.minGrain = 1, .maxWorkers = static_cast<uint32_t>(work_->workerScratch.size()),
                    .strategy = task::PartitionStrategy::Dynamic},
                [this](uint32_t begin, uint32_t end, task::WorkerContext&) {
                    for (uint32_t index = begin; index < end; ++index) { work_->computeBounds(index); }
                });
            if (!nodes) { return std::unexpected(nodes.error()); }
            return nodes->completion;
        }

        assert(!work_->groups.empty());
        const size_t slotCount = std::min(work_->groups.size(), work_->workerScratch.size());
        std::vector<task::TaskNodeHandle> prepare, publish;
        prepare.reserve(work_->groups.size());
        publish.reserve(work_->groups.size());
        for (size_t index = 0; index < work_->groups.size(); ++index) {
            desc.name = "PrepareMeshletLODGroup";
            prepare.push_back(graph.addTask(desc, [this, index, slotCount] {
                work_->prepareGroup(index, index % slotCount);
            }));
        }
        for (size_t index = 0; index < work_->groups.size(); ++index) {
            desc.name = "PublishMeshletLODGroup";
            publish.push_back(graph.addTask(desc, [this, index, slotCount] {
                work_->publishGroup(index, index % slotCount, output_);
            }));
        }
        for (size_t index = 0; index < work_->groups.size(); ++index) {
            if (auto edge = graph.addDependency(prepare[index], publish[index]); !edge) {
                return std::unexpected(edge.error());
            }
            if (index > 0) {
                if (auto edge = graph.addDependency(publish[index - 1], publish[index]); !edge) {
                    return std::unexpected(edge.error());
                }
            }
            if (index >= slotCount) {
                // Each slot is reused only after its earlier ordered publish.
                // This bounds prepared outputs without occupying waiting workers.
                if (auto edge = graph.addDependency(publish[index - slotCount], prepare[index]); !edge) {
                    return std::unexpected(edge.error());
                }
            }
        }
        return publish.back();
    }

    void advance() override
    {
        assert(!complete());
        if (stage_ == Stage::Bounds) {
            work_->initializePending();
        } else {
            work_->mergeLevel();
        }
        if (work_->pending.size() > 1) {
            work_->partitionLevel();
            stage_ = Stage::Groups;
        } else {
            work_->finishRoot(output_);
            (void)output_.finish();
            stage_ = Stage::Complete;
        }
    }

private:
    enum class Stage { Bounds, Groups, Complete };
    MeshletLODInput input_;
    MeshletLODOutput output_;
    std::unique_ptr<ClusterLODWork> work_;
    Stage stage_ = Stage::Bounds;
};

std::filesystem::path meshletCachePathFor(const std::filesystem::path& sourcePath)
{
#if METALLIC_HAS_RTXCR_GEOMETRY
    if (std::string_view(METALLIC_RTXCR_ASSETS_ROOT).size() > 0) {
        std::error_code canonicalError;
        const std::filesystem::path assetsRoot =
            std::filesystem::weakly_canonical(METALLIC_RTXCR_ASSETS_ROOT, canonicalError);
        const std::filesystem::path canonicalSource = canonicalError
            ? std::filesystem::path{}
            : std::filesystem::weakly_canonical(sourcePath, canonicalError);
        if (!canonicalError) {
            const std::filesystem::path relativeSource = canonicalSource.lexically_relative(assetsRoot);
            bool isAssetPath = !relativeSource.empty() && !relativeSource.is_absolute();
            for (const std::filesystem::path& component : relativeSource) {
                if (component == "..") {
                    isAssetPath = false;
                    break;
                }
            }
            if (isAssetPath) {
                std::filesystem::path cachePath =
                    std::filesystem::path(PROJECT_SOURCE_DIR) /
                    ".cache/scenes/rtxcr-assets" /
                    relativeSource;
                cachePath += kMeshletCacheSuffix;
                return cachePath;
            }
        }
    }
#endif
    std::filesystem::path cachePath = sourcePath;
    cachePath += kMeshletCacheSuffix;
    return cachePath;
}

uint64_t sourceFileSize(const std::filesystem::path& path)
{
    std::error_code error;
    const uint64_t size = std::filesystem::file_size(path, error);
    return error ? 0 : size;
}

int64_t sourceWriteTime(const std::filesystem::path& path)
{
    std::error_code error;
    const auto writeTime = std::filesystem::last_write_time(path, error);
    if (error) {
        return 0;
    }
    return static_cast<int64_t>(writeTime.time_since_epoch().count());
}

uint64_t hashBytes(uint64_t hash, const void* data, size_t byteSize)
{
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t byteIndex = 0; byteIndex < byteSize; ++byteIndex) {
        hash ^= bytes[byteIndex];
        hash *= kFnvPrime;
    }
    return hash;
}

template <typename T>
uint64_t hashValue(uint64_t hash, const T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    return hashBytes(hash, &value, sizeof(T));
}

uint64_t hashFloat3Vector(uint64_t hash, const std::vector<float3>& values)
{
    hash = hashValue(hash, static_cast<uint64_t>(values.size()));
    for (const float3& value : values) {
        hash = hashValue(hash, value.x);
        hash = hashValue(hash, value.y);
        hash = hashValue(hash, value.z);
    }
    return hash;
}

uint64_t hashIndexVector(uint64_t hash, const std::vector<uint32_t>& values)
{
    hash = hashValue(hash, static_cast<uint64_t>(values.size()));
    if (!values.empty()) {
        hash = hashBytes(hash, values.data(), values.size() * sizeof(uint32_t));
    }
    return hash;
}

uint64_t hashPrimitiveGeometry(
    const RenderPrimitive& primitive,
    int32_t meshIndex)
{
    uint64_t hash = kFnvOffset;
    hash = hashValue(hash, meshIndex);
    hash = hashValue(hash, primitive.primitiveIndex);
    hash = hashValue(hash, primitive.mode);
    hash = hashValue(hash, primitive.vertexCount);
    hash = hashValue(hash, primitive.indexCount);
    hash = hashValue(hash, primitive.triangleCount);
    hash = hashFloat3Vector(hash, primitive.positions);
    hash = hashFloat3Vector(hash, primitive.normals);
    hash = hashValue(hash, static_cast<uint64_t>(primitive.texcoords0.size()));
    for (const auto& uv : primitive.texcoords0) { hash = hashValue(hash, uv.x); hash = hashValue(hash, uv.y); }
    hash = hashValue(hash, static_cast<uint64_t>(primitive.tangents.size()));
    for (const auto& tangent : primitive.tangents) {
        hash = hashValue(hash, tangent.x); hash = hashValue(hash, tangent.y);
        hash = hashValue(hash, tangent.z); hash = hashValue(hash, tangent.w);
    }
    hash = hashIndexVector(hash, primitive.indices);
    return hash;
}

uint64_t hashPrimitiveGeometry(const RenderPrimitive& primitive)
{
    return hashPrimitiveGeometry(primitive, primitive.meshIndex);
}

CachedBounds makeCachedBounds(const Bounds& bounds)
{
    CachedBounds cached;
    cached.min[0] = bounds.min.x;
    cached.min[1] = bounds.min.y;
    cached.min[2] = bounds.min.z;
    cached.max[0] = bounds.max.x;
    cached.max[1] = bounds.max.y;
    cached.max[2] = bounds.max.z;
    cached.valid = bounds.valid ? 1u : 0u;
    return cached;
}

Bounds makeBounds(const CachedBounds& cached)
{
    Bounds bounds;
    bounds.min = float3(cached.min[0], cached.min[1], cached.min[2]);
    bounds.max = float3(cached.max[0], cached.max[1], cached.max[2]);
    bounds.valid = cached.valid != 0;
    return bounds;
}

CachedMeshletCluster makeCachedCluster(const MeshletCluster& cluster)
{
    CachedMeshletCluster cached;
    cached.vertexOffset = cluster.vertexOffset;
    cached.vertexCount = cluster.vertexCount;
    cached.triangleOffset = cluster.triangleOffset;
    cached.triangleCount = cluster.triangleCount;
    cached.lodLevel = cluster.lodLevel;
    cached.lodGroupChildIndex = cluster.lodGroupChildIndex;
    cached.lodGroupIndex = cluster.lodGroupIndex;
    cached.refinedGroupIndex = cluster.refinedGroupIndex;
    cached.lodError = cluster.lodError;
    cached.bounds = makeCachedBounds(cluster.bounds);
    cached.boundingSphereCenter[0] = cluster.boundingSphereCenter.x;
    cached.boundingSphereCenter[1] = cluster.boundingSphereCenter.y;
    cached.boundingSphereCenter[2] = cluster.boundingSphereCenter.z;
    cached.boundingSphereRadius = cluster.boundingSphereRadius;
    cached.coneApex[0] = cluster.coneApex.x;
    cached.coneApex[1] = cluster.coneApex.y;
    cached.coneApex[2] = cluster.coneApex.z;
    cached.coneAxis[0] = cluster.coneAxis.x;
    cached.coneAxis[1] = cluster.coneAxis.y;
    cached.coneAxis[2] = cluster.coneAxis.z;
    cached.coneCutoff = cluster.coneCutoff;
    for (size_t index = 0; index < 4; ++index) {
        cached.packedCone[index] = cluster.packedCone[index];
    }
    return cached;
}

MeshletCluster makeCluster(const CachedMeshletCluster& cached)
{
    MeshletCluster cluster;
    cluster.vertexOffset = cached.vertexOffset;
    cluster.vertexCount = cached.vertexCount;
    cluster.triangleOffset = cached.triangleOffset;
    cluster.triangleCount = cached.triangleCount;
    cluster.lodLevel = cached.lodLevel;
    cluster.lodGroupChildIndex = cached.lodGroupChildIndex;
    cluster.lodGroupIndex = cached.lodGroupIndex;
    cluster.refinedGroupIndex = cached.refinedGroupIndex;
    cluster.lodError = cached.lodError;
    cluster.bounds = makeBounds(cached.bounds);
    cluster.boundingSphereCenter = float3(
        cached.boundingSphereCenter[0],
        cached.boundingSphereCenter[1],
        cached.boundingSphereCenter[2]);
    cluster.boundingSphereRadius = cached.boundingSphereRadius;
    cluster.coneApex = float3(cached.coneApex[0], cached.coneApex[1], cached.coneApex[2]);
    cluster.coneAxis = float3(cached.coneAxis[0], cached.coneAxis[1], cached.coneAxis[2]);
    cluster.coneCutoff = cached.coneCutoff;
    for (size_t index = 0; index < cluster.packedCone.size(); ++index) {
        cluster.packedCone[index] = cached.packedCone[index];
    }
    return cluster;
}

CachedMeshletLODGroup makeCachedLodGroup(const MeshletLODGroup& group)
{
    CachedMeshletLODGroup cached;
    cached.clusterOffset = group.clusterOffset;
    cached.clusterCount = group.clusterCount;
    cached.lodLevel = group.lodLevel;
    cached.bounds = makeCachedBounds(group.bounds);
    cached.boundingSphereCenter[0] = group.boundingSphereCenter.x;
    cached.boundingSphereCenter[1] = group.boundingSphereCenter.y;
    cached.boundingSphereCenter[2] = group.boundingSphereCenter.z;
    cached.boundingSphereRadius = group.boundingSphereRadius;
    cached.maxQuadricError = group.maxQuadricError;
    return cached;
}

MeshletLODGroup makeLodGroup(const CachedMeshletLODGroup& cached)
{
    MeshletLODGroup group;
    group.clusterOffset = cached.clusterOffset;
    group.clusterCount = cached.clusterCount;
    group.lodLevel = cached.lodLevel;
    group.bounds = makeBounds(cached.bounds);
    group.boundingSphereCenter = float3(
        cached.boundingSphereCenter[0],
        cached.boundingSphereCenter[1],
        cached.boundingSphereCenter[2]);
    group.boundingSphereRadius = cached.boundingSphereRadius;
    group.maxQuadricError = cached.maxQuadricError;
    return group;
}

CachedMeshletLODLevel makeCachedLodLevel(const MeshletLODLevel& level)
{
    CachedMeshletLODLevel cached;
    cached.groupOffset = level.groupOffset;
    cached.groupCount = level.groupCount;
    cached.clusterOffset = level.clusterOffset;
    cached.clusterCount = level.clusterCount;
    cached.minBoundingSphereRadius = level.minBoundingSphereRadius;
    cached.minMaxQuadricError = level.minMaxQuadricError;
    return cached;
}

MeshletLODLevel makeLodLevel(const CachedMeshletLODLevel& cached)
{
    MeshletLODLevel level;
    level.groupOffset = cached.groupOffset;
    level.groupCount = cached.groupCount;
    level.clusterOffset = cached.clusterOffset;
    level.clusterCount = cached.clusterCount;
    level.minBoundingSphereRadius = cached.minBoundingSphereRadius;
    level.minMaxQuadricError = cached.minMaxQuadricError;
    return level;
}

bool readExact(std::istream& stream, void* data, uint64_t byteSize)
{
    if (byteSize == 0) {
        return true;
    }
    if (byteSize > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    stream.read(static_cast<char*>(data), static_cast<std::streamsize>(byteSize));
    return static_cast<uint64_t>(stream.gcount()) == byteSize;
}

bool writeExact(std::ostream& stream, const void* data, uint64_t byteSize)
{
    if (byteSize == 0) {
        return true;
    }
    if (byteSize > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max())) {
        return false;
    }
    stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(byteSize));
    return stream.good();
}

template <typename T>
bool readPod(std::istream& stream, T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    return readExact(stream, &value, sizeof(T));
}

template <typename T>
bool writePod(std::ostream& stream, const T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    return writeExact(stream, &value, sizeof(T));
}

template <typename T>
bool readArray(std::istream& stream, uint64_t count, std::vector<T>& values)
{
    static_assert(std::is_trivially_copyable_v<T>);
    if (count > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    const size_t size = static_cast<size_t>(count);
    if (size > std::numeric_limits<size_t>::max() / sizeof(T)) {
        return false;
    }

    values.resize(size);
    return values.empty() || readExact(stream, values.data(), values.size() * sizeof(T));
}

template <typename T>
bool writeArray(std::ostream& stream, const std::vector<T>& values)
{
    static_assert(std::is_trivially_copyable_v<T>);
    return values.empty() || writeExact(stream, values.data(), values.size() * sizeof(T));
}

bool addArrayByteSize(uint64_t& total, uint64_t count, uint64_t elementSize)
{
    if (count > std::numeric_limits<uint64_t>::max() / elementSize) {
        return false;
    }
    const uint64_t byteSize = count * elementSize;
    if (byteSize > std::numeric_limits<uint64_t>::max() - total) {
        return false;
    }
    total += byteSize;
    return true;
}

bool meshletCachePrimitivePayloadByteSize(const MeshletCachePrimitiveHeader& header, uint64_t& byteSize)
{
    byteSize = 0;
    return addArrayByteSize(byteSize, header.meshletClusterCount, sizeof(CachedMeshletCluster)) &&
        addArrayByteSize(byteSize, header.meshletVertexCount, sizeof(uint32_t)) &&
        addArrayByteSize(byteSize, header.meshletTriangleCount, sizeof(uint8_t)) &&
        addArrayByteSize(byteSize, header.meshletLodLevelCount, sizeof(CachedMeshletLODLevel)) &&
        addArrayByteSize(byteSize, header.meshletLodGroupCount, sizeof(CachedMeshletLODGroup)) &&
        addArrayByteSize(byteSize, header.meshletLodClusterCount, sizeof(CachedMeshletCluster)) &&
        addArrayByteSize(byteSize, header.meshletLodVertexCount, sizeof(uint32_t)) &&
        addArrayByteSize(byteSize, header.meshletLodTriangleCount, sizeof(uint8_t));
}

bool rangeWithin(uint64_t offset, uint64_t count, size_t size)
{
    return offset <= size && count <= size - static_cast<size_t>(offset);
}

bool validateClusterData(
    const RenderPrimitive& primitive,
    const std::vector<MeshletCluster>& clusters,
    const std::vector<uint32_t>& vertices,
    const std::vector<uint8_t>& triangles,
    size_t lodGroupCount)
{
    if (clusters.empty()) {
        return vertices.empty() && triangles.empty();
    }

    for (const MeshletCluster& cluster : clusters) {
        if (cluster.vertexCount == 0 ||
            cluster.triangleCount == 0 ||
            cluster.vertexCount > kMeshletClusterMaxVertices ||
            cluster.triangleCount > kMeshletClusterMaxTriangles ||
            !rangeWithin(cluster.vertexOffset, cluster.vertexCount, vertices.size()) ||
            !rangeWithin(
                cluster.triangleOffset,
                static_cast<uint64_t>(cluster.triangleCount) * 3u,
                triangles.size())) {
            return false;
        }

        if (cluster.lodGroupIndex != kInvalidSceneIndex &&
            (cluster.lodGroupIndex < 0 || static_cast<size_t>(cluster.lodGroupIndex) >= lodGroupCount)) {
            return false;
        }
        if (cluster.refinedGroupIndex != kInvalidSceneIndex &&
            (cluster.refinedGroupIndex < 0 || static_cast<size_t>(cluster.refinedGroupIndex) >= lodGroupCount)) {
            return false;
        }

        for (uint32_t vertex = 0; vertex < cluster.vertexCount; ++vertex) {
            const size_t index = static_cast<size_t>(cluster.vertexOffset) + vertex;
            if (vertices[index] >= primitive.positions.size()) {
                return false;
            }
        }

        for (uint32_t index = 0; index < cluster.triangleCount * 3u; ++index) {
            const size_t triangleIndex = static_cast<size_t>(cluster.triangleOffset) + index;
            if (triangles[triangleIndex] >= cluster.vertexCount) {
                return false;
            }
        }
    }

    return true;
}

bool validateLodData(
    const RenderPrimitive& primitive,
    const std::vector<MeshletLODLevel>& levels,
    const std::vector<MeshletLODGroup>& groups,
    const std::vector<MeshletCluster>& clusters,
    const std::vector<uint32_t>& vertices,
    const std::vector<uint8_t>& triangles)
{
    if (levels.empty()) {
        return groups.empty() && clusters.empty() && vertices.empty() && triangles.empty();
    }
    if (groups.empty() || clusters.empty()) {
        return false;
    }

    for (const MeshletLODLevel& level : levels) {
        if (level.groupCount == 0 ||
            level.clusterCount == 0 ||
            !rangeWithin(level.groupOffset, level.groupCount, groups.size()) ||
            !rangeWithin(level.clusterOffset, level.clusterCount, clusters.size())) {
            return false;
        }
    }

    for (size_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
        const MeshletLODGroup& group = groups[groupIndex];
        if (group.clusterCount == 0 ||
            group.lodLevel >= levels.size() ||
            !rangeWithin(group.clusterOffset, group.clusterCount, clusters.size())) {
            return false;
        }

        const MeshletLODLevel& level = levels[group.lodLevel];
        if (groupIndex < level.groupOffset ||
            groupIndex >= static_cast<size_t>(level.groupOffset) + level.groupCount) {
            return false;
        }
    }

    return validateClusterData(primitive, clusters, vertices, triangles, groups.size());
}

bool validateMeshletData(
    const RenderPrimitive& primitive,
    const std::vector<MeshletCluster>& clusters,
    const std::vector<uint32_t>& vertices,
    const std::vector<uint8_t>& triangles,
    const std::vector<MeshletLODLevel>& lodLevels,
    const std::vector<MeshletLODGroup>& lodGroups,
    const std::vector<MeshletCluster>& lodClusters,
    const std::vector<uint32_t>& lodVertices,
    const std::vector<uint8_t>& lodTriangles)
{
    return validateClusterData(primitive, clusters, vertices, triangles, lodGroups.size()) &&
        validateLodData(primitive, lodLevels, lodGroups, lodClusters, lodVertices, lodTriangles);
}

MeshletCacheHeader makeMeshletCacheHeader(
    const std::filesystem::path& sourcePath,
    size_t primitiveCount)
{
    MeshletCacheHeader header;
    std::memcpy(header.magic, kMeshletCacheMagic.data(), kMeshletCacheMagic.size());
    header.version = kMeshletCacheVersion;
    header.endian = kMeshletCacheEndian;
    header.sourceFileSize = sourceFileSize(sourcePath);
    header.sourceWriteTime = sourceWriteTime(sourcePath);
    header.primitiveCount = static_cast<uint32_t>(primitiveCount);
    header.maxVertices = static_cast<uint32_t>(kMeshletClusterMaxVertices);
    header.minTriangles = static_cast<uint32_t>(kMeshletClusterMinTriangles);
    header.maxTriangles = static_cast<uint32_t>(kMeshletClusterMaxTriangles);
    header.lodGroupSize = static_cast<uint32_t>(kMeshletLODGroupSize);
    header.fillWeight = kMeshletClusterFillWeight;
    header.lodErrorMergePrevious = kMeshletLODErrorMergePrevious;
    header.lodErrorMergeAdditive = kMeshletLODErrorMergeAdditive;
    return header;
}

MeshletCacheHeader makeMeshletCacheHeader(
    const std::filesystem::path& sourcePath,
    const std::vector<RenderPrimitive>& primitives)
{
    return makeMeshletCacheHeader(sourcePath, primitives.size());
}

bool meshletCacheHeaderMatches(const MeshletCacheHeader& header, const MeshletCacheHeader& expected)
{
    return std::memcmp(header.magic, kMeshletCacheMagic.data(), kMeshletCacheMagic.size()) == 0 &&
        header.version == expected.version &&
        header.endian == expected.endian &&
        header.sourceFileSize == expected.sourceFileSize &&
        header.sourceWriteTime == expected.sourceWriteTime &&
        header.primitiveCount == expected.primitiveCount &&
        header.maxVertices == expected.maxVertices &&
        header.minTriangles == expected.minTriangles &&
        header.maxTriangles == expected.maxTriangles &&
        header.lodGroupSize == expected.lodGroupSize &&
        header.fillWeight == expected.fillWeight &&
        header.lodErrorMergePrevious == expected.lodErrorMergePrevious &&
        header.lodErrorMergeAdditive == expected.lodErrorMergeAdditive;
}

MeshletCachePrimitiveHeader makeMeshletCachePrimitiveHeader(
    const RenderPrimitive& primitive,
    int32_t meshIndex,
    int32_t materialIndex)
{
    MeshletCachePrimitiveHeader header;
    header.meshIndex = meshIndex;
    header.primitiveIndex = primitive.primitiveIndex;
    header.materialIndex = materialIndex;
    header.mode = primitive.mode;
    header.vertexCount = primitive.vertexCount;
    header.indexCount = primitive.indexCount;
    header.triangleCount = primitive.triangleCount;
    header.geometryHash = hashPrimitiveGeometry(primitive, meshIndex);
    header.meshletClusterCount = primitive.meshletClusters.size();
    header.meshletVertexCount = primitive.meshletVertices.size();
    header.meshletTriangleCount = primitive.meshletTriangles.size();
    header.meshletLodLevelCount = primitive.meshletLodLevels.size();
    header.meshletLodGroupCount = primitive.meshletLodGroups.size();
    header.meshletLodClusterCount = primitive.meshletLodClusters.size();
    header.meshletLodVertexCount = primitive.meshletLodVertices.size();
    header.meshletLodTriangleCount = primitive.meshletLodTriangles.size();
    return header;
}

bool meshletCachePrimitiveHeaderMatches(
    const MeshletCachePrimitiveHeader& header,
    const RenderPrimitive& primitive)
{
    return header.meshIndex == primitive.meshIndex &&
        header.primitiveIndex == primitive.primitiveIndex &&
        header.materialIndex == primitive.materialIndex &&
        header.mode == primitive.mode &&
        header.vertexCount == primitive.vertexCount &&
        header.indexCount == primitive.indexCount &&
        header.triangleCount == primitive.triangleCount &&
        header.geometryHash == hashPrimitiveGeometry(primitive);
}

template <typename SourceT, typename CachedT, typename ConvertT>
bool writeConvertedArray(std::ostream& stream, const std::vector<SourceT>& values, ConvertT convert)
{
    std::vector<CachedT> cached;
    cached.reserve(values.size());
    for (const SourceT& value : values) {
        cached.push_back(convert(value));
    }
    return writeArray(stream, cached);
}

template <typename RuntimeT, typename CachedT, typename ConvertT>
bool readConvertedArray(
    std::istream& stream,
    uint64_t count,
    std::vector<RuntimeT>& values,
    ConvertT convert)
{
    std::vector<CachedT> cached;
    if (!readArray(stream, count, cached)) {
        return false;
    }

    values.clear();
    values.reserve(cached.size());
    for (const CachedT& value : cached) {
        values.push_back(convert(value));
    }
    return true;
}

struct MeshletCachePrimitiveData {
    std::vector<MeshletCluster> meshletClusters;
    std::vector<uint32_t> meshletVertices;
    std::vector<uint8_t> meshletTriangles;
    std::vector<MeshletLODLevel> meshletLodLevels;
    std::vector<MeshletLODGroup> meshletLodGroups;
    std::vector<MeshletCluster> meshletLodClusters;
    std::vector<uint32_t> meshletLodVertices;
    std::vector<uint8_t> meshletLodTriangles;
};

bool readMeshletCachePrimitive(
    std::istream& stream,
    const RenderPrimitive& primitive,
    MeshletCachePrimitiveData& data,
    uint64_t cacheByteSize,
    std::string& reason)
{
    MeshletCachePrimitiveHeader header;
    if (!readPod(stream, header)) {
        reason = "primitive header is truncated";
        return false;
    }

    if (!meshletCachePrimitiveHeaderMatches(header, primitive)) {
        reason = "primitive geometry metadata changed";
        return false;
    }

    uint64_t payloadByteSize = 0;
    if (!meshletCachePrimitivePayloadByteSize(header, payloadByteSize)) {
        reason = "primitive payload size overflows";
        return false;
    }

    const std::streampos payloadStart = stream.tellg();
    if (payloadStart == std::streampos(-1)) {
        reason = "primitive payload offset is invalid";
        return false;
    }
    const uint64_t payloadOffset = static_cast<uint64_t>(payloadStart);
    if (payloadOffset > cacheByteSize || payloadByteSize > cacheByteSize - payloadOffset) {
        reason = "primitive payload exceeds cache file";
        return false;
    }

    if (!readConvertedArray<MeshletCluster, CachedMeshletCluster>(
            stream,
            header.meshletClusterCount,
            data.meshletClusters,
            makeCluster) ||
        !readArray(stream, header.meshletVertexCount, data.meshletVertices) ||
        !readArray(stream, header.meshletTriangleCount, data.meshletTriangles) ||
        !readConvertedArray<MeshletLODLevel, CachedMeshletLODLevel>(
            stream,
            header.meshletLodLevelCount,
            data.meshletLodLevels,
            makeLodLevel) ||
        !readConvertedArray<MeshletLODGroup, CachedMeshletLODGroup>(
            stream,
            header.meshletLodGroupCount,
            data.meshletLodGroups,
            makeLodGroup) ||
        !readConvertedArray<MeshletCluster, CachedMeshletCluster>(
            stream,
            header.meshletLodClusterCount,
            data.meshletLodClusters,
            makeCluster) ||
        !readArray(stream, header.meshletLodVertexCount, data.meshletLodVertices) ||
        !readArray(stream, header.meshletLodTriangleCount, data.meshletLodTriangles)) {
        reason = "primitive payload is truncated";
        return false;
    }

    if (!validateMeshletData(
            primitive,
            data.meshletClusters,
            data.meshletVertices,
            data.meshletTriangles,
            data.meshletLodLevels,
            data.meshletLodGroups,
            data.meshletLodClusters,
            data.meshletLodVertices,
            data.meshletLodTriangles)) {
        reason = "primitive payload failed validation";
        return false;
    }

    return true;
}

bool writeMeshletCachePrimitive(
    std::ostream& stream,
    const RenderPrimitive& primitive,
    int32_t meshIndex,
    int32_t materialIndex)
{
    const MeshletCachePrimitiveHeader header = makeMeshletCachePrimitiveHeader(
        primitive,
        meshIndex,
        materialIndex);
    return writePod(stream, header) &&
        writeConvertedArray<MeshletCluster, CachedMeshletCluster>(
            stream,
            primitive.meshletClusters,
            makeCachedCluster) &&
        writeArray(stream, primitive.meshletVertices) &&
        writeArray(stream, primitive.meshletTriangles) &&
        writeConvertedArray<MeshletLODLevel, CachedMeshletLODLevel>(
            stream,
            primitive.meshletLodLevels,
            makeCachedLodLevel) &&
        writeConvertedArray<MeshletLODGroup, CachedMeshletLODGroup>(
            stream,
            primitive.meshletLodGroups,
            makeCachedLodGroup) &&
        writeConvertedArray<MeshletCluster, CachedMeshletCluster>(
            stream,
            primitive.meshletLodClusters,
            makeCachedCluster) &&
        writeArray(stream, primitive.meshletLodVertices) &&
        writeArray(stream, primitive.meshletLodTriangles);
}

bool loadMeshletCache(
    const std::filesystem::path& cachePath,
    const std::filesystem::path& sourcePath,
    std::vector<RenderPrimitive>& primitives,
    std::string& reason)
{
    reason.clear();

    std::error_code existsError;
    if (!std::filesystem::exists(cachePath, existsError)) {
        return false;
    }

    std::ifstream stream(cachePath, std::ios::binary);
    if (!stream) {
        reason = "cache file cannot be opened";
        return false;
    }

    MeshletCacheHeader header;
    if (!readPod(stream, header)) {
        reason = "cache header is truncated";
        return false;
    }

    const MeshletCacheHeader expectedHeader = makeMeshletCacheHeader(sourcePath, primitives);
    if (!meshletCacheHeaderMatches(header, expectedHeader)) {
        reason = "cache header does not match source or meshlet settings";
        return false;
    }

    const uint64_t cacheByteSize = sourceFileSize(cachePath);
    std::vector<MeshletCachePrimitiveData> cachedPrimitives(primitives.size());
    for (size_t primitiveIndex = 0; primitiveIndex < primitives.size(); ++primitiveIndex) {
        if (!readMeshletCachePrimitive(
                stream,
                primitives[primitiveIndex],
                cachedPrimitives[primitiveIndex],
                cacheByteSize,
                reason)) {
            return false;
        }
    }

    for (size_t primitiveIndex = 0; primitiveIndex < primitives.size(); ++primitiveIndex) {
        MeshletCachePrimitiveData& cached = cachedPrimitives[primitiveIndex];
        RenderPrimitive& primitive = primitives[primitiveIndex];
        primitive.meshletClusters = std::move(cached.meshletClusters);
        primitive.meshletVertices = std::move(cached.meshletVertices);
        primitive.meshletTriangles = std::move(cached.meshletTriangles);
        primitive.meshletLodLevels = std::move(cached.meshletLodLevels);
        primitive.meshletLodGroups = std::move(cached.meshletLodGroups);
        primitive.meshletLodClusters = std::move(cached.meshletLodClusters);
        primitive.meshletLodVertices = std::move(cached.meshletLodVertices);
        primitive.meshletLodTriangles = std::move(cached.meshletLodTriangles);
    }

    return true;
}

bool saveMeshletCacheRange(
    const std::filesystem::path& cachePath,
    const std::filesystem::path& sourcePath,
    const std::vector<RenderPrimitive>& primitives,
    size_t primitiveOffset,
    size_t primitiveCount,
    int32_t meshBase,
    int32_t materialBase,
    std::string& reason)
{
    reason.clear();

    if (primitiveOffset > primitives.size() ||
        primitiveCount > primitives.size() - primitiveOffset) {
        reason = "primitive range is out of bounds";
        return false;
    }

    std::error_code directoryError;
    const std::filesystem::path cacheDirectory = cachePath.parent_path();
    if (!cacheDirectory.empty()) {
        std::filesystem::create_directories(cacheDirectory, directoryError);
        if (directoryError) {
            reason = "cache directory cannot be created: " + directoryError.message();
            return false;
        }
    }

    if (primitiveCount > std::numeric_limits<uint32_t>::max()) {
        reason = "too many render primitives";
        return false;
    }

    std::filesystem::path temporaryPath = cachePath;
    temporaryPath += ".tmp.";
    temporaryPath += std::to_string(
        static_cast<uint64_t>(SceneLoadClock::now().time_since_epoch().count()));
    temporaryPath += ".";
    temporaryPath += std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));

    const auto removeTemporary = [&temporaryPath]() {
        std::error_code removeError;
        (void)std::filesystem::remove(temporaryPath, removeError);
    };

    {
        std::ofstream stream(temporaryPath, std::ios::binary | std::ios::trunc);
        if (!stream) {
            reason = "temporary cache file cannot be opened for writing";
            return false;
        }

        const MeshletCacheHeader header = makeMeshletCacheHeader(
            sourcePath,
            primitiveCount);
        if (!writePod(stream, header)) {
            reason = "cache header write failed";
            stream.close();
            removeTemporary();
            return false;
        }

        for (size_t primitiveIndex = 0;
             primitiveIndex < primitiveCount;
             ++primitiveIndex) {
            const RenderPrimitive& primitive =
                primitives[primitiveOffset + primitiveIndex];
            if ((primitive.meshIndex >= 0 && primitive.meshIndex < meshBase) ||
                (primitive.materialIndex >= 0 &&
                 primitive.materialIndex < materialBase)) {
                reason = "flattened primitive index precedes its source base";
                stream.close();
                removeTemporary();
                return false;
            }
            const int32_t localMeshIndex = primitive.meshIndex < 0
                ? primitive.meshIndex
                : primitive.meshIndex - meshBase;
            const int32_t localMaterialIndex = primitive.materialIndex < 0
                ? primitive.materialIndex
                : primitive.materialIndex - materialBase;
            if (!writeMeshletCachePrimitive(
                    stream,
                    primitive,
                    localMeshIndex,
                    localMaterialIndex)) {
                reason = "primitive payload write failed";
                stream.close();
                removeTemporary();
                return false;
            }
        }
        stream.flush();
        if (!stream) {
            reason = "cache flush failed";
            stream.close();
            removeTemporary();
            return false;
        }
    }

#if defined(_WIN32)
    if (!MoveFileExW(
            temporaryPath.c_str(),
            cachePath.c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        reason = "cache atomic replace failed with Win32 error " + std::to_string(GetLastError());
        removeTemporary();
        return false;
    }
#else
    std::error_code renameError;
    std::filesystem::rename(temporaryPath, cachePath, renameError);
    if (renameError) {
        reason = "cache atomic replace failed: " + renameError.message();
        removeTemporary();
        return false;
    }
#endif
    return true;
}

void buildMeshletsForPrimitives(std::vector<RenderPrimitive>& primitives)
{
    for (RenderPrimitive& primitive : primitives) {
        buildMeshletClusters(primitive);
        buildMeshletLods(primitive);
    }
}

void accumulateMeshletStats(const std::vector<RenderPrimitive>& primitives, SceneStats& stats)
{
    for (const RenderPrimitive& primitive : primitives) {
        stats.meshletClusterCount += primitive.meshletClusters.size();
        stats.meshletVertexReferenceCount += primitive.meshletVertices.size();
        stats.meshletTriangleIndexCount += primitive.meshletTriangles.size();
        stats.meshletLodLevelCount += primitive.meshletLodLevels.size();
        stats.meshletLodGroupCount += primitive.meshletLodGroups.size();
        stats.meshletLodClusterCount += primitive.meshletLodClusters.size();
        stats.meshletLodVertexReferenceCount += primitive.meshletLodVertices.size();
        stats.meshletLodTriangleIndexCount += primitive.meshletLodTriangles.size();
    }
}

CameraProperties makeCameraProperties(const tinygltf::Camera& camera)
{
    CameraProperties properties;
    if (camera.type == "orthographic") {
        properties.type = CameraType::Orthographic;
        properties.xmag = camera.orthographic.xmag;
        properties.ymag = camera.orthographic.ymag;
        properties.znear = camera.orthographic.znear;
        properties.zfar = camera.orthographic.zfar;
    } else {
        properties.type = CameraType::Perspective;
        properties.yfov = camera.perspective.yfov;
        properties.aspectRatio = camera.perspective.aspectRatio;
        properties.znear = camera.perspective.znear;
        properties.zfar = camera.perspective.zfar;
    }
    return properties;
}

LightProperties makeLightProperties(const tinygltf::Light& light)
{
    return LightProperties{
        .type = light.type,
        .color = makeFloat3(light.color, float3(1.0f, 1.0f, 1.0f)),
        .intensity = light.intensity,
        .range = light.range,
        .innerConeAngle = light.spot.innerConeAngle,
        .outerConeAngle = light.spot.outerConeAngle,
        .intensityUnit = light.type == "directional" ? LightUnit::Lux : LightUnit::Candela,
    };
}

void applyCameraProperties(RenderCamera& camera, const CameraProperties& properties)
{
    camera.type = properties.type;
    camera.yfov = properties.yfov;
    camera.aspectRatio = properties.aspectRatio;
    camera.xmag = properties.xmag;
    camera.ymag = properties.ymag;
    camera.znear = properties.znear;
    camera.zfar = properties.zfar;
}

void applyLightProperties(RenderLight& light, const LightProperties& properties)
{
    light.type = properties.type;
    light.color = properties.color;
    light.intensity = properties.intensity;
    light.intensityUnit = properties.intensityUnit;
    light.range = properties.range;
    light.innerConeAngle = properties.innerConeAngle;
    light.outerConeAngle = properties.outerConeAngle;
    light.sourceRadius = properties.sourceRadius;
    light.volumetricScatteringIntensity = properties.volumetricScatteringIntensity;
    light.castVolumetricShadow = properties.castVolumetricShadow;
}

RenderCamera makeRenderCamera(
    const tinygltf::Camera& camera,
    const CameraProperties& properties,
    const tinygltf::Node& node,
    int32_t nodeIndex,
    int32_t cameraIndex,
    const float4x4& worldMatrix)
{
    RenderCamera renderCamera;
    renderCamera.name = defaultName(camera.name.empty() ? node.name : camera.name, "Camera", cameraIndex);
    renderCamera.nodeIndex = nodeIndex;
    renderCamera.cameraIndex = cameraIndex;

    applyCameraProperties(renderCamera, properties);

    renderCamera.eye = matrixTranslation(worldMatrix);
    const float3 forward = normalizedOr(
        transformVector(worldMatrix, float3(0.0f, 0.0f, -1.0f)),
        float3(0.0f, 0.0f, -1.0f));
    renderCamera.center = renderCamera.eye + forward;
    renderCamera.up = normalizedOr(
        transformVector(worldMatrix, float3(0.0f, 1.0f, 0.0f)),
        float3(0.0f, 1.0f, 0.0f));

    readVec3Value(node.extras, "camera::eye", renderCamera.eye);
    readVec3Value(node.extras, "camera::center", renderCamera.center);
    readVec3Value(node.extras, "camera::up", renderCamera.up);
    renderCamera.up = normalizedOr(renderCamera.up, float3(0.0f, 1.0f, 0.0f));

    return renderCamera;
}

RenderLight makeRenderLight(
    const tinygltf::Light& light,
    const LightProperties& properties,
    int32_t nodeIndex,
    int32_t lightIndex,
    const float4x4& worldMatrix)
{
    RenderLight renderLight;
    renderLight.name = defaultName(light.name, "Light", lightIndex);
    renderLight.nodeIndex = nodeIndex;
    renderLight.lightIndex = lightIndex;
    applyLightProperties(renderLight, properties);
    renderLight.worldMatrix = worldMatrix;
    return renderLight;
}

RenderCamera makeFallbackCamera(const Bounds& bounds)
{
    const float radius = std::max(bounds.radius(), 1.0f);
    const float3 center = bounds.valid ? bounds.center() : float3(0.0f, 0.0f, 0.0f);
    const float distance = radius * 2.41421356f;

    RenderCamera camera;
    camera.name = "Fallback Camera";
    camera.type = CameraType::Perspective;
    camera.eye = center + float3(0.0f, 0.0f, distance);
    camera.center = center;
    camera.up = float3(0.0f, 1.0f, 0.0f);
    camera.yfov = kFallbackCameraYFov;
    camera.aspectRatio = 16.0 / 9.0;
    camera.znear = std::max(0.001, static_cast<double>(radius) * 0.001);
    camera.zfar = std::max(camera.znear * 2.0, static_cast<double>(radius) * 100.0);
    camera.fallback = true;
    return camera;
}

nlohmann::json parseGltfMetadataJson(const std::filesystem::path& filename)
{
    const std::string ext = lowerExtension(filename);
    if (ext == ".gltf") {
        std::ifstream input(filename, std::ios::binary);
        if (!input) {
            throw std::runtime_error("Cannot open glTF scene: " + io::pathUtf8(filename));
        }
        return nlohmann::json::parse(input);
    }
    if (ext == ".glb") {
        std::ifstream input(filename, std::ios::binary);
        if (!input) {
            throw std::runtime_error("Cannot open GLB scene: " + io::pathUtf8(filename));
        }
        std::error_code sizeError;
        const uint64_t fileSize = std::filesystem::file_size(filename, sizeError);
        if (sizeError || fileSize < 20u) {
            throw std::runtime_error("Invalid GLB header in " + io::pathUtf8(filename));
        }
        uint32_t header[5]{};
        if (!input.read(reinterpret_cast<char*>(header), sizeof(header))) {
            throw std::runtime_error("Failed to read GLB header in " + io::pathUtf8(filename));
        }
        constexpr uint32_t kGlbMagic = 0x46546C67u;     // "glTF"
        constexpr uint32_t kGlbVersion = 2u;
        constexpr uint32_t kGlbChunkJson = 0x4E4F534Au; // "JSON"
        if (header[0] != kGlbMagic || header[1] != kGlbVersion ||
            header[2] < 20u || static_cast<uint64_t>(header[2]) > fileSize ||
            header[4] != kGlbChunkJson || header[3] == 0u ||
            static_cast<uint64_t>(header[3]) > static_cast<uint64_t>(header[2]) - 20u) {
            throw std::runtime_error("Invalid GLB JSON chunk header in " + io::pathUtf8(filename));
        }
        std::string jsonBytes(header[3], '\0');
        if (!input.read(jsonBytes.data(), static_cast<std::streamsize>(header[3]))) {
            throw std::runtime_error("Failed to read GLB JSON chunk in " + io::pathUtf8(filename));
        }
        return nlohmann::json::parse(jsonBytes);
    }
    throw std::runtime_error("Stream metadata requires a .gltf or .glb scene");
}

// TINYGLTF_NO_EXTERNAL_IMAGE preserves a URI but drops its authored MIME
// type. Keep the same metadata in resident and stream imports without opening
// external textures. Image decoding still has to verify the payload.
void restoreExternalImageTypes(tinygltf::Model& model, const nlohmann::json& root)
{
    for (size_t i = 0; i < model.images.size(); ++i) {
        auto& image = model.images[i];
        if (image.uri.empty()) { continue; }
        const auto& source = root.at("images").at(i);
        if (source.at("uri") != image.uri) { throw std::runtime_error("glTF image URI changed during import"); }
        image.mimeType = source.value("mimeType", "");
    }
}

bool loadModel(
    const std::filesystem::path& filename,
    tinygltf::Model& model,
    LoadResult& loadResult,
    bool streamMetadata = false)
{
    tinygltf::TinyGLTF loader;
    loader.SetImagesAsIs(true);
    loader.SetMaxExternalFileSize(static_cast<size_t>(-1));

    std::string error;
    std::string warning;
    const std::string filenameString = io::pathUtf8(filename);
    if (streamMetadata) {
        // Preserve the authored scene metadata through the normal glTF parser,
        // Only instance accessor ranges may be read. External image descriptors
        // are preserved by TINYGLTF_NO_EXTERNAL_IMAGE in TinyGLTFImpl.cpp.
        try {
            auto metadata = parseGltfMetadataJson(filename);
            for (const char* field : {"skins", "animations"}) {
                if (metadata.contains(field) && !metadata[field].empty()) {
                    throw std::runtime_error(std::string("Stream metadata does not yet support ") + field);
                }
            }
            for (const auto& image : metadata.value("images", nlohmann::json::array())) {
                const std::string uri = image.value("uri", "");
                if (uri.empty() || uri.starts_with("data:") || image.contains("bufferView")) {
                    throw std::runtime_error("Stream metadata requires external image URIs");
                }
            }
            if (!detail::expandGltfGpuInstances(metadata, filename.parent_path(), loadResult.gpuInstancing, error)) {
                throw std::runtime_error(error);
            }
            for (const auto& mesh : metadata.value("meshes", nlohmann::json::array())) {
                for (const auto& primitive : mesh.at("primitives")) {
                    if (primitive.value("mode", 4) != 4 || primitive.contains("targets")) {
                        throw std::runtime_error("Stream metadata requires static triangle primitives");
                    }
                    const auto& position = metadata.at("accessors").at(
                        primitive.at("attributes").at("POSITION").get<size_t>());
                    const auto& indices = primitive.contains("indices")
                        ? metadata.at("accessors").at(primitive.at("indices").get<size_t>()) : position;
                    const uint64_t vertexCount = position.at("count").get<uint64_t>();
                    const uint64_t indexCount = indices.at("count").get<uint64_t>();
                    if (vertexCount < 3 || vertexCount > UINT32_MAX || indexCount < 3 ||
                        indexCount > UINT32_MAX || indexCount % 3 != 0 ||
                        position.at("min").size() != 3 || position.at("max").size() != 3) {
                        throw std::runtime_error("Invalid stream primitive counts or POSITION bounds");
                    }
                    for (size_t axis = 0; axis < 3; ++axis) {
                        const float lo = position.at("min").at(axis).get<float>();
                        const float hi = position.at("max").at(axis).get<float>();
                        if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) {
                            throw std::runtime_error("Invalid stream primitive POSITION bounds");
                        }
                    }
                }
            }
            metadata.erase("buffers");
            metadata.erase("bufferViews");
            // Compression only governs the bufferViews removed above. Geometry
            // is already cooked; the metadata projection has no compressed data.
            for (const char* field : {"extensionsRequired", "extensionsUsed"}) {
                if (metadata.contains(field)) {
                    auto& extensions = metadata[field];
                    extensions.erase(std::remove(extensions.begin(), extensions.end(),
                        nlohmann::json("EXT_meshopt_compression")), extensions.end());
                }
            }
            for (auto& accessor : metadata["accessors"]) {
                accessor.erase("bufferView");
                accessor.erase("byteOffset");
                accessor.erase("sparse");
            }
            const std::string json = metadata.dump();
            const bool ok = loader.LoadASCIIFromString(&model, &error, &warning,
                json.data(), static_cast<unsigned int>(json.size()), io::pathUtf8(filename.parent_path()));
            if (ok) {
                for (const auto& material : metadata.value("materials", nlohmann::json::array())) {
                    loadResult.gltfMaterialDescriptions.push_back(material.dump());
                }
                restoreExternalImageTypes(model, metadata);
            }
            loadResult.error = std::move(error);
            loadResult.warning = std::move(warning);
            return ok;
        } catch (const std::exception& exception) {
            loadResult.error = exception.what();
            return false;
        }
    }
    const auto hasExternalImages = [&] {
        return std::ranges::any_of(model.images, [](const auto& image) { return !image.uri.empty(); });
    };
    bool ok = false;
    if (lowerExtension(filename) == ".glb") {
        ok = loader.LoadBinaryFromFile(&model, &error, &warning, filenameString);
        if (ok && hasExternalImages()) {
            try {
                restoreExternalImageTypes(model, parseGltfMetadataJson(filename));
            } catch (const std::exception& exception) {
                loadResult.error = exception.what();
                return false;
            }
        }
    } else {
        try {
            std::ifstream input(filename, std::ios::binary);
            if (!input) { throw std::runtime_error("Cannot open glTF file: " + filenameString); }
            std::string json{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
            // Keep the single-parser path for ordinary glTF without MIME hints.
            if (json.find("EXT_mesh_gpu_instancing") != std::string::npos ||
                json.find("EXT_meshopt_compression") != std::string::npos) {
                auto root = nlohmann::json::parse(json);
                const auto required = root.value("extensionsRequired", nlohmann::json::array());
                if (std::find(required.begin(), required.end(), "EXT_meshopt_compression") != required.end()) {
                    throw std::runtime_error("Required extension unsupported: EXT_meshopt_compression in resident import. "
                        "Open this scene through GPUDriven streaming with a cooked .meshstream.bin; "
                        "use MetallicMeshletCook to prepare the geometry cache.");
                }
                if (!detail::expandGltfGpuInstances(root, filename.parent_path(), loadResult.gpuInstancing, error)) {
                    throw std::runtime_error(error);
                }
                json = root.dump();
            }
            ok = loader.LoadASCIIFromString(&model, &error, &warning, json.data(),
                static_cast<unsigned int>(json.size()), io::pathUtf8(filename.parent_path()));
            if (ok && hasExternalImages() &&
                (json.find("mimeType") != std::string::npos || json.find("\\u") != std::string::npos)) {
                restoreExternalImageTypes(model, nlohmann::json::parse(json));
            }
        } catch (const std::exception& exception) {
            error = exception.what();
            ok = false;
        }
    }

    loadResult.warning = std::move(warning);
    loadResult.error = std::move(error);
    return ok;
}

void appendWarning(std::string& warning, std::string message)
{
    if (!warning.empty() && warning.back() != '\n') {
        warning += '\n';
    }
    warning += std::move(message);
}

bool validateRequiredExtensions(const tinygltf::Model& model, LoadResult& loadResult)
{
    for (const std::string& extension : model.extensionsRequired) {
        if (!supportedRequiredExtensions().contains(extension) &&
            !toleratesUnusedRtxcrRequiredExtension(model, extension)) {
            loadResult.error = "Required extension unsupported: " + extension;
            return false;
        }
    }

    for (const std::string& extension : model.extensionsUsed) {
        if (!supportedRequiredExtensions().contains(extension) &&
            !toleratesUnusedRtxcrRequiredExtension(model, extension)) {
            appendWarning(loadResult.warning, "Used extension ignored: " + extension);
        }
    }

    return true;
}

bool validIndex(int32_t index, size_t size)
{
    return index >= 0 && static_cast<size_t>(index) < size;
}

bool validateBaseColorSources(const tinygltf::Model& model, LoadResult& result)
{
    const auto matches = [](std::string_view value, std::string_view lower) {
        return std::ranges::equal(value, lower, [](unsigned char a, unsigned char b) { return std::tolower(a) == b; });
    };
    for (size_t i = 0; i < model.materials.size(); ++i) {
        const auto index = model.materials[i].pbrMetallicRoughness.baseColorTexture.index;
        if (index == -1) { continue; }
        const auto reject = [&](const char* reason) {
            result.error = "Material " + std::to_string(i) + " baseColorTexture " + std::to_string(index) + ": " + reason;
            return false;
        };
        if (!validIndex(index, model.textures.size())) { return reject("texture index out of range"); }
        const auto& texture = model.textures[index];
        // Optional alternatives are ignored. Both visibility paths must use
        // the selected conventional image, even after a later alpha-mode edit.
        if (!validIndex(texture.source, model.images.size())) {
            if (texture.extensions.contains("NV_texture_swizzle")) {
                return reject("NV_texture_swizzle has no conventional image source. NTC alpha is unsupported");
            }
            return reject("image source index out of range");
        }
        const auto& image = model.images[texture.source];
        const auto uri = std::string_view(image.uri).substr(0, image.uri.find_first_of("?#"));
        if (matches(image.mimeType, "image/vnd-nvidia.ntc") ||
            matches(uri.substr(0, uri.find_first_of(";,")), "data:image/vnd-nvidia.ntc") ||
            (uri.size() >= 4 && matches(uri.substr(uri.size() - 4), ".ntc"))) {
            return reject("NTC alpha is unsupported. Provide a conventional base color image");
        }
    }
    return true;
}

} // namespace

bool buildMeshletsForPrimitive(RenderPrimitive& primitive)
{
    const bool builtBaseMeshlets = buildMeshletClusters(primitive);
    const bool builtLodMeshlets = buildMeshletLods(primitive);
    return builtBaseMeshlets || builtLodMeshlets;
}

bool buildStreamMeshletsForPrimitive(RenderPrimitive& primitive, const MeshletBuildOptions& options)
{
    if (buildMeshletLods(primitive, options)) {
        return true;
    }
    return buildMeshletClusters(primitive);
}

void Bounds::reset()
{
    min = float3(0.0f, 0.0f, 0.0f);
    max = float3(0.0f, 0.0f, 0.0f);
    valid = false;
}

void Bounds::include(const float3& point)
{
    if (!valid) {
        min = point;
        max = point;
        valid = true;
        return;
    }

    min = float3(
        std::min(min.x, point.x),
        std::min(min.y, point.y),
        std::min(min.z, point.z));
    max = float3(
        std::max(max.x, point.x),
        std::max(max.y, point.y),
        std::max(max.z, point.z));
}

void Bounds::include(const Bounds& bounds)
{
    if (!bounds.valid) {
        return;
    }
    include(bounds.min);
    include(bounds.max);
}

float3 Bounds::center() const
{
    if (!valid) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    return (min + max) * 0.5f;
}

float Bounds::radius() const
{
    if (!valid) {
        return 0.0f;
    }
    return length((max - min) * 0.5f);
}

Scene::Scene()
    : lighting_(std::make_unique<LightingSettings>())
    , worldEnvironment_(std::make_unique<environment::WorldEnvironment>())
    , resourceIdentity_(nextSceneResourceIdentity())
{
}

Scene::~Scene() = default;
Scene::Scene(Scene&&) noexcept = default;
Scene& Scene::operator=(Scene&&) noexcept = default;

const LightingSettings& Scene::authoredLighting() const
{
    return *lighting_;
}

const environment::WorldEnvironment& Scene::worldEnvironment() const
{
    return *worldEnvironment_;
}

environment::EnvironmentSnapshot Scene::environmentSnapshot() const
{
    return worldEnvironment_->snapshot(celestialRevision_, environmentLightingRevision_, atmosphereRevision_,
        weatherRevision_, astronomyRevision_);
}

void Scene::clear()
{
    clearParsedData();
    lastLoadResult_ = {};
    resourceIdentity_ = nextSceneResourceIdentity();
}

bool Scene::load(const std::filesystem::path& filename)
{
    return loadInternal(filename, {}, false);
}

bool Scene::load(
    const std::filesystem::path& filename,
    const SceneLoadProgressCallback& progressCallback)
{
    return loadInternal(filename, progressCallback, false);
}

bool Scene::loadDeferredMeshlets(
    const std::filesystem::path& filename,
    const SceneLoadProgressCallback& progressCallback)
{
    return loadInternal(filename, progressCallback, true);
}

bool Scene::compose(
    std::vector<SceneSourceDesc> sources,
    std::string& error,
    const std::filesystem::path& resourcePath,
    const SceneLoadProgressCallback& progressCallback,
    bool deferMeshletBuild)
{
    error.clear();
    if (sources.empty()) {
        error = "A composed scene requires at least one source.";
        return false;
    }

    std::unordered_set<std::string> sourceIds;
    for (SceneSourceDesc& source : sources) {
        if (source.id.empty() || source.path.empty()) {
            error = "Every composed scene source requires a non-empty id and path.";
            return false;
        }
        if (!sourceIds.emplace(source.id).second) {
            error = "A composed scene contains duplicate source id '" + source.id + "'.";
            return false;
        }
        for (const float value : source.mountMatrix.a) {
            if (!std::isfinite(value)) {
                error = "Composed scene source '" + source.id +
                    "' has a non-finite mount matrix.";
                return false;
            }
        }
        std::error_code pathError;
        std::filesystem::path normalized = std::filesystem::weakly_canonical(
            source.path,
            pathError);
        if (pathError) {
            normalized = std::filesystem::absolute(source.path, pathError);
        }
        source.path = (pathError ? source.path : normalized).lexically_normal();
    }

    Scene composed;
    composed.sources_ = sources;
    composed.sourceMountObjects_.reserve(sources.size());
    composed.filename_ = resourcePath.empty() ? sources.front().path : resourcePath;
    composed.sceneName_ = resourcePath.empty()
        ? std::string("Composed Scene")
        : io::pathUtf8(resourcePath.stem());
    if (composed.sceneName_.empty()) {
        composed.sceneName_ = "Composed Scene";
    }
    composed.lastLoadResult_.filename = composed.filename_;

    const auto rebaseIndex = [](
                                 size_t base,
                                 int32_t local,
                                 size_t localCount) {
        if (local < 0 || static_cast<size_t>(local) >= localCount ||
            base > static_cast<size_t>(std::numeric_limits<int32_t>::max()) -
                static_cast<size_t>(local)) {
            return kInvalidSceneIndex;
        }
        return static_cast<int32_t>(base + static_cast<size_t>(local));
    };
    const auto rebaseResourceIndex = [](
                                         int32_t base,
                                         int32_t local,
                                         int32_t localCount) {
        if (local < 0 || local >= localCount ||
            base > std::numeric_limits<int32_t>::max() - local) {
            return kInvalidSceneIndex;
        }
        return base + local;
    };

    int32_t cameraResourceBase = 0;
    int32_t lightResourceBase = 0;
    bool allSourceMeshletCachesLoaded = true;
    for (size_t sourceIndex = 0; sourceIndex < sources.size(); ++sourceIndex) {
        const SceneSourceDesc& sourceDesc = sources[sourceIndex];
        Scene source;
        const SceneLoadProgressCallback sourceProgress = progressCallback
            ? SceneLoadProgressCallback(
                  [&progressCallback,
                   sourceIndex,
                   sourceCount = sources.size(),
                   sourceId = sourceDesc.id](
                      const SceneLoadProgress& sourceUpdate) {
                      SceneLoadProgress update = sourceUpdate;
                      update.status = SceneLoadStatus::Running;
                      if (update.phase == SceneLoadPhase::Completed) {
                          update.phase = SceneLoadPhase::Finalizing;
                      }
                      update.fraction = (
                          static_cast<float>(sourceIndex) + sourceUpdate.fraction) /
                          static_cast<float>(sourceCount);
                      update.completedUnits = sourceIndex;
                      update.totalUnits = sourceCount;
                      update.currentItem = sourceId + ": " + sourceUpdate.currentItem;
                      return progressCallback(update);
                  })
            : SceneLoadProgressCallback{};
        const bool sourceLoaded = deferMeshletBuild
            ? source.loadDeferredMeshlets(sourceDesc.path, sourceProgress)
            : source.load(sourceDesc.path, sourceProgress);
        if (!sourceLoaded) {
            if (source.lastLoadResult().error == "Scene load cancelled.") {
                error = source.lastLoadResult().error;
                return false;
            }
            error = "Failed to load composed scene source '" + sourceDesc.id + "': " +
                (source.lastLoadResult().error.empty()
                        ? std::string("unknown scene load failure")
                        : source.lastLoadResult().error);
            return false;
        }
        if (!source.lastLoadResult().warning.empty()) {
            appendWarning(
                composed.lastLoadResult_.warning,
                "Source '" + sourceDesc.id + "': " + source.lastLoadResult().warning);
        }
        allSourceMeshletCachesLoaded =
            allSourceMeshletCachesLoaded &&
            source.lastLoadResult().meshletCacheLoaded;
        if (composed.assetInfo_.version.empty()) {
            composed.assetInfo_ = source.assetInfo();
        }

        const size_t nodeBase = composed.sceneGraph_.sourceNodeCount();
        const size_t meshBase = composed.meshes_.size();
        const size_t primitiveBase = composed.renderPrimitives_.size();
        const size_t renderNodeBase = composed.renderNodes_.size();
        const size_t imageBase = composed.images_.size();
        const size_t textureBase = composed.textures_.size();
        const size_t materialBase = composed.materials_.size();
        const size_t maximumIndex = static_cast<size_t>(
            std::numeric_limits<int32_t>::max());
        const auto exceedsIndexCapacity = [maximumIndex](size_t base, size_t count) {
            return count > maximumIndex || base > maximumIndex - count;
        };
        if (exceedsIndexCapacity(nodeBase, source.nodes().size()) ||
            exceedsIndexCapacity(meshBase, source.meshes().size()) ||
            exceedsIndexCapacity(primitiveBase, source.renderPrimitives().size()) ||
            exceedsIndexCapacity(renderNodeBase, source.renderNodes().size()) ||
            exceedsIndexCapacity(imageBase, source.images().size()) ||
            exceedsIndexCapacity(textureBase, source.textures().size()) ||
            exceedsIndexCapacity(materialBase, source.materials().size())) {
            error = "Composed scene source '" + sourceDesc.id +
                "' exceeds 32-bit flattened scene index capacity.";
            return false;
        }
        composed.sourceRenderNodeRanges_.push_back(SourceRenderNodeRange{
            .sourceId = sourceDesc.id,
            .offset = renderNodeBase,
            .count = source.renderNodes().size(),
        });
        composed.sourceMaterialRanges_.push_back(SourceMaterialRange{
            .sourceId = sourceDesc.id,
            .offset = materialBase,
            .count = source.materials().size(),
        });

        int32_t sourceCameraResourceCount = 0;
        int32_t sourceLightResourceCount = 0;
        for (size_t nodeIndex = 0; nodeIndex < source.nodes().size(); ++nodeIndex) {
            const ConstSceneObject object = source.objectForNode(
                static_cast<int32_t>(nodeIndex));
            if (const CameraComponent* camera = object.tryGetComponent<CameraComponent>();
                camera != nullptr && camera->cameraIndex >= 0 &&
                camera->cameraIndex < std::numeric_limits<int32_t>::max()) {
                sourceCameraResourceCount = std::max(
                    sourceCameraResourceCount,
                    camera->cameraIndex + 1);
            }
            if (const LightComponent* light = object.tryGetComponent<LightComponent>();
                light != nullptr && light->lightIndex >= 0 &&
                light->lightIndex < std::numeric_limits<int32_t>::max()) {
                sourceLightResourceCount = std::max(
                    sourceLightResourceCount,
                    light->lightIndex + 1);
            }
        }
        if (cameraResourceBase > std::numeric_limits<int32_t>::max() -
                sourceCameraResourceCount ||
            lightResourceBase > std::numeric_limits<int32_t>::max() -
                sourceLightResourceCount) {
            error = "Composed scene camera or light index capacity was exceeded.";
            return false;
        }

        SceneObject mount = composed.sceneGraph_.createObject(
            sourceDesc.id,
            kInvalidSceneIndex,
            sourceDesc.mountMatrix,
            sourceDesc.enabled);
        if (!mount) {
            error = "Failed to create mount object for source '" + sourceDesc.id + "'.";
            return false;
        }
        mount.addComponent<GeneratedComponent>();
        mount.addComponent<SceneSourceComponent>(sourceDesc.id);
        composed.sourceMountObjects_.push_back(mount.entity());

        composed.meshes_.insert(
            composed.meshes_.end(),
            source.meshes().begin(),
            source.meshes().end());
        for (RenderImage image : source.images()) {
            if (!image.uri.empty() && image.uri.rfind("data:", 0) != 0) {
                auto imagePath = io::pathFromUtf8(image.uri);
                if (imagePath.is_relative()) {
                    imagePath = source.filename().parent_path() / imagePath;
                }
                std::error_code imageError;
                std::filesystem::path absoluteImage =
                    std::filesystem::weakly_canonical(imagePath, imageError);
                if (imageError) {
                    absoluteImage = std::filesystem::absolute(imagePath, imageError);
                }
                image.uri = io::pathUtf8((imageError ? imagePath : absoluteImage).lexically_normal());
            }
            composed.images_.push_back(std::move(image));
        }
        for (RenderTexture texture : source.textures()) {
            texture.imageIndex = rebaseIndex(
                imageBase,
                texture.imageIndex,
                source.images().size());
            composed.textures_.push_back(std::move(texture));
        }
        const auto rebaseTexture = [&](RenderTextureInfo& info) {
            info.textureIndex = rebaseIndex(
                textureBase,
                info.textureIndex,
                source.textures().size());
        };
        for (RenderMaterial material : source.materials()) {
            rebaseTexture(material.baseColorTexture);
            rebaseTexture(material.metallicRoughnessTexture);
            rebaseTexture(material.normalTexture);
            rebaseTexture(material.occlusionTexture);
            rebaseTexture(material.emissiveTexture);
            rebaseTexture(material.transmissionTexture);
            rebaseTexture(material.thicknessTexture);
            rebaseTexture(material.diffuseTransmissionTexture);
            rebaseTexture(material.diffuseTransmissionColorTexture);
            rebaseTexture(material.specularTexture);
            rebaseTexture(material.specularColorTexture);
            rebaseTexture(material.displacementTexture);
            if (material.terrainLayers) {
                auto bindings = std::make_shared<RenderTerrainLayerBindings>(*material.terrainLayers);
                for (auto& map : bindings->weightMaps) { rebaseTexture(map); }
                for (auto& layer : bindings->layers) {
                    rebaseTexture(layer.baseColor);
                    rebaseTexture(layer.normal);
                    rebaseTexture(layer.roughness);
                }
                material.terrainLayers = std::move(bindings);
            }
            composed.materials_.push_back(std::move(material));
        }
        for (RenderPrimitive primitive : source.renderPrimitives()) {
            primitive.meshIndex = rebaseIndex(
                meshBase,
                primitive.meshIndex,
                source.meshes().size());
            primitive.materialIndex = rebaseIndex(
                materialBase,
                primitive.materialIndex,
                source.materials().size());
            composed.renderPrimitives_.push_back(std::move(primitive));
        }
        const bool sourceNeedsDeferredMeshlets = source.hasDeferredMeshlets();
        composed.deferredMeshletBuildMask_.insert(
            composed.deferredMeshletBuildMask_.end(),
            source.renderPrimitives().size(),
            sourceNeedsDeferredMeshlets ? uint8_t{1} : uint8_t{0});
        if (sourceNeedsDeferredMeshlets) {
            composed.deferredMeshletCacheTargets_.push_back(
                DeferredMeshletCacheTarget{
                    .sourceId = sourceDesc.id,
                    .sourcePath = source.filename(),
                    .cachePath = source.lastLoadResult().meshletCachePath,
                    .primitiveOffset = primitiveBase,
                    .primitiveCount = source.renderPrimitives().size(),
                    .meshBase = static_cast<int32_t>(meshBase),
                    .materialBase = static_cast<int32_t>(materialBase),
                });
        }
        composed.deferredMeshletBuild_ =
            composed.deferredMeshletBuild_ || sourceNeedsDeferredMeshlets;

        std::vector<SceneEntity> objects(source.nodes().size(), kNullSceneEntity);
        for (size_t localNodeIndex = 0;
             localNodeIndex < source.nodes().size();
             ++localNodeIndex) {
            const ConstSceneObject sourceObject = source.objectForNode(
                static_cast<int32_t>(localNodeIndex));
            const TransformComponent* transform =
                sourceObject.tryGetComponent<TransformComponent>();
            const VisibilityComponent* visibility =
                sourceObject.tryGetComponent<VisibilityComponent>();
            SceneObject object = composed.sceneGraph_.createObject(
                source.nodes()[localNodeIndex].name,
                static_cast<int32_t>(nodeBase + localNodeIndex),
                transform != nullptr
                    ? transform->authoredLocalMatrix
                    : source.nodes()[localNodeIndex].authoredLocalMatrix,
                visibility != nullptr
                    ? visibility->localVisible
                    : source.nodes()[localNodeIndex].visible,
                sourceDesc.id,
                static_cast<int32_t>(localNodeIndex));
            if (!object) {
                error = "Failed to clone node " + std::to_string(localNodeIndex) +
                    " from source '" + sourceDesc.id + "'.";
                return false;
            }
            objects[localNodeIndex] = object.entity();
            if (transform != nullptr && !matrixNearlyEqual(
                    transform->localMatrix,
                    transform->authoredLocalMatrix)) {
                (void)composed.sceneGraph_.setLocalMatrix(
                    object.entity(),
                    transform->localMatrix);
            }
            if (const MeshComponent* value =
                    sourceObject.tryGetComponent<MeshComponent>()) {
                MeshComponent component = *value;
                component.meshIndex = rebaseIndex(
                    meshBase,
                    component.meshIndex,
                    source.meshes().size());
                for (int32_t& renderNodeIndex : component.renderNodeIndices) {
                    renderNodeIndex = rebaseIndex(
                        renderNodeBase,
                        renderNodeIndex,
                        source.renderNodes().size());
                }
                object.addComponent<MeshComponent>(std::move(component));
            }
            if (const CameraComponent* value =
                    sourceObject.tryGetComponent<CameraComponent>()) {
                CameraComponent component = *value;
                component.cameraIndex = rebaseResourceIndex(
                    cameraResourceBase,
                    component.cameraIndex,
                    sourceCameraResourceCount);
                component.renderCameraIndex = kInvalidSceneIndex;
                object.addComponent<CameraComponent>(std::move(component));
            }
            if (const LightComponent* value =
                    sourceObject.tryGetComponent<LightComponent>()) {
                LightComponent component = *value;
                component.lightIndex = rebaseResourceIndex(
                    lightResourceBase,
                    component.lightIndex,
                    sourceLightResourceCount);
                component.renderLightIndex = kInvalidSceneIndex;
                object.addComponent<LightComponent>(std::move(component));
            }
        }

        for (size_t localNodeIndex = 0;
             localNodeIndex < source.nodes().size();
             ++localNodeIndex) {
            const int32_t parent = source.nodes()[localNodeIndex].parent;
            if (parent >= 0 &&
                (static_cast<size_t>(parent) >= objects.size() ||
                    !composed.sceneGraph_.setParent(
                        objects[localNodeIndex],
                        objects[static_cast<size_t>(parent)]))) {
                error = "Failed to clone hierarchy for source '" + sourceDesc.id + "'.";
                return false;
            }
        }
        for (const int32_t sourceRoot : source.rootNodeIndices()) {
            if (sourceRoot < 0 || static_cast<size_t>(sourceRoot) >= objects.size() ||
                !composed.sceneGraph_.setParent(
                    objects[static_cast<size_t>(sourceRoot)],
                    mount.entity())) {
                error = "Failed to mount a root for source '" + sourceDesc.id + "'.";
                return false;
            }
        }

        for (const RenderNode& value : source.renderNodes()) {
            RenderNode node = value;
            node.nodeIndex = rebaseIndex(
                nodeBase,
                value.nodeIndex,
                source.nodes().size());
            node.renderPrimitiveIndex = rebaseIndex(
                primitiveBase,
                value.renderPrimitiveIndex,
                source.renderPrimitives().size());
            node.materialIndex = rebaseIndex(
                materialBase,
                value.materialIndex,
                source.materials().size());
            node.object = value.nodeIndex >= 0 &&
                    static_cast<size_t>(value.nodeIndex) < objects.size()
                ? objects[static_cast<size_t>(value.nodeIndex)]
                : kNullSceneEntity;
            composed.renderNodes_.push_back(std::move(node));
        }

        for (const RenderCamera& value : source.cameras()) {
            if (value.fallback || value.nodeIndex < 0 ||
                static_cast<size_t>(value.nodeIndex) >= objects.size()) {
                continue;
            }
            RenderCamera camera = value;
            camera.object = objects[static_cast<size_t>(value.nodeIndex)];
            camera.nodeIndex = static_cast<int32_t>(nodeBase) + value.nodeIndex;
            camera.cameraIndex = rebaseResourceIndex(
                cameraResourceBase,
                value.cameraIndex,
                sourceCameraResourceCount);
            camera.contentRevision = 0;
            const int32_t renderCameraIndex = static_cast<int32_t>(
                composed.cameras_.size());
            composed.cameras_.push_back(std::move(camera));
            SceneObject object = composed.sceneGraph_.object(
                objects[static_cast<size_t>(value.nodeIndex)]);
            if (const CameraComponent* current =
                    object.tryGetComponent<CameraComponent>()) {
                CameraComponent component = *current;
                component.cameraIndex = composed.cameras_.back().cameraIndex;
                component.renderCameraIndex = renderCameraIndex;
                object.addOrReplaceComponent<CameraComponent>(std::move(component));
            }
        }
        for (const RenderLight& value : source.lights()) {
            if (value.nodeIndex < 0 ||
                static_cast<size_t>(value.nodeIndex) >= objects.size()) {
                continue;
            }
            RenderLight light = value;
            light.object = objects[static_cast<size_t>(value.nodeIndex)];
            light.nodeIndex = static_cast<int32_t>(nodeBase) + value.nodeIndex;
            light.lightIndex = rebaseResourceIndex(
                lightResourceBase,
                value.lightIndex,
                sourceLightResourceCount);
            light.contentRevision = 0;
            const int32_t renderLightIndex = static_cast<int32_t>(
                composed.lights_.size());
            composed.lights_.push_back(std::move(light));
            SceneObject object = composed.sceneGraph_.object(
                objects[static_cast<size_t>(value.nodeIndex)]);
            if (const LightComponent* current =
                    object.tryGetComponent<LightComponent>()) {
                LightComponent component = *current;
                component.lightIndex = composed.lights_.back().lightIndex;
                component.renderLightIndex = renderLightIndex;
                object.addOrReplaceComponent<LightComponent>(std::move(component));
            }
        }
        cameraResourceBase += sourceCameraResourceCount;
        lightResourceBase += sourceLightResourceCount;
    }

    if (!composed.sceneGraph_.setRoots(composed.sourceMountObjects_) &&
        composed.sceneGraph_.roots() != composed.sourceMountObjects_) {
        error = "Failed to install composed scene source mounts as roots.";
        return false;
    }
    composed.refreshTransforms();
    if (composed.cameras_.empty()) {
        SceneObject fallback = composed.sceneGraph_.createObject("Fallback Camera");
        if (!fallback) {
            error = "Failed to create the composed scene fallback camera.";
            return false;
        }
        fallback.addComponent<GeneratedComponent>();
        RenderCamera camera = makeFallbackCamera(composed.bounds_);
        const CameraProperties properties{
            .type = camera.type,
            .yfov = camera.yfov,
            .aspectRatio = camera.aspectRatio,
            .xmag = camera.xmag,
            .ymag = camera.ymag,
            .znear = camera.znear,
            .zfar = camera.zfar,
        };
        fallback.addComponent<CameraComponent>(CameraComponent{
            .cameraIndex = kInvalidSceneIndex,
            .renderCameraIndex = 0,
            .authoredProperties = properties,
            .properties = properties,
        });
        camera.object = fallback.entity();
        composed.cameras_.push_back(std::move(camera));
        // createObject keeps the global fallback active as an additional
        // generated runtime root. Compatibility rootNodeIndices deliberately
        // exposes only authored roots beneath source mount objects.
        composed.sceneGraph_.updateTransforms();
        composed.syncSceneNodeProjection();
    }

    composed.stats_.meshCount = composed.meshes_.size();
    composed.stats_.materialCount = composed.materials_.size();
    composed.stats_.textureCount = composed.textures_.size();
    composed.stats_.imageCount = composed.images_.size();
    composed.stats_.primitiveCount = composed.renderPrimitives_.size();
    composed.stats_.renderNodeCount = composed.renderNodes_.size();
    composed.stats_.triangleCount = 0;
    for (const RenderPrimitive& primitive : composed.renderPrimitives_) {
        composed.stats_.triangleCount += primitive.triangleCount;
    }
    accumulateMeshletStats(composed.renderPrimitives_, composed.stats_);
    composed.lastLoadResult_.meshletCacheLoaded =
        allSourceMeshletCachesLoaded;
    if (composed.deferredMeshletBuild_) {
        composed.lastLoadResult_.meshletCachePath.clear();
    } else {
        composed.deferredMeshletBuildMask_.clear();
    }
    composed.resourceIdentity_ = nextSceneResourceIdentity();
    composed.sceneGraph_.resetRevisions();
    composed.syncSceneNodeProjection();
    for (RenderNode& renderNode : composed.renderNodes_) {
        renderNode.transformRevision = 0;
    }
    composed.lastLoadResult_.success = true;
    if (progressCallback) {
        (void)progressCallback(SceneLoadProgress{
            .status = SceneLoadStatus::Succeeded,
            .phase = SceneLoadPhase::Completed,
            .fraction = 1.0f,
            .completedUnits = sources.size(),
            .totalUnits = sources.size(),
            .currentItem = io::pathUtf8(composed.filename_),
        });
    }
    *this = std::move(composed);
    return true;
}


bool saveMeshletCache(
    const std::filesystem::path& cachePath,
    const std::filesystem::path& sourcePath,
    const std::vector<RenderPrimitive>& primitives,
    std::string& reason)
{
    return saveMeshletCacheRange(
        cachePath,
        sourcePath,
        primitives,
        0,
        primitives.size(),
        0,
        0,
        reason);
}

bool Scene::loadUsdInternal(
    const std::filesystem::path& filename,
    const SceneLoadProgressCallback& progressCallback,
    bool deferMeshletBuild)
{
    resourceIdentity_ = nextSceneResourceIdentity();
    clearParsedData();
    lastLoadResult_ = {};
    lastLoadResult_.filename = filename;
    SceneLoadScope loadScope(filename);

    const auto cancelLoad = [this]() {
        lastLoadResult_.error = "Scene load cancelled.";
        clearParsedData();
        return false;
    };

    if (!reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Parsing,
            0.01f,
            0,
            1,
            io::pathUtf8(filename))) {
        return cancelLoad();
    }

    std::error_code existsError;
    if (!std::filesystem::exists(filename, existsError)) {
        lastLoadResult_.error = "Scene file does not exist: " + io::pathUtf8(filename);
        return false;
    }

    detail::USDImportedScene imported;
    const auto usdImportBegin = SceneLoadClock::now();
    if (!detail::importUsdScene(filename, imported)) {
        lastLoadResult_.warning = std::move(imported.warning);
        lastLoadResult_.error = imported.error.empty()
            ? "OpenUSD failed to import the USD scene"
            : std::move(imported.error);
        logSceneLoadStep("OpenUSD file import failed", usdImportBegin);
        return false;
    }
    logSceneLoadStep("OpenUSD file import", usdImportBegin);
    lastLoadResult_.warning = std::move(imported.warning);
    if (!reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Parsing,
            0.10f,
            1,
            1,
            io::pathUtf8(filename.filename()))) {
        return cancelLoad();
    }

    filename_ = filename;
    sources_.push_back(SceneSourceDesc{
        .id = "main",
        .path = filename,
        .mountMatrix = float4x4::Identity(),
        .enabled = true,
    });
    sceneIndex_ = 0;
    lastLoadResult_.sceneIndex = sceneIndex_;
    sceneName_ = imported.name.empty() ? io::pathUtf8(filename.stem()) : imported.name;
    assetInfo_ = std::move(imported.assetInfo);
    meshes_ = std::move(imported.meshes);
    images_ = std::move(imported.images);
    textures_ = std::move(imported.textures);
    materials_ = std::move(imported.materials);
    stats_.meshCount = meshes_.size();
    stats_.materialCount = materials_.size();
    stats_.textureCount = textures_.size();
    stats_.imageCount = images_.size();
    if (!reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Images,
            0.15f,
            images_.size(),
            images_.size())) {
        return cancelLoad();
    }

    const auto sceneGraphBegin = SceneLoadClock::now();
    for (size_t nodeIndex = 0; nodeIndex < imported.nodes.size(); ++nodeIndex) {
        const detail::USDImportedNode& importedNode = imported.nodes[nodeIndex];
        if (importedNode.meshIndex != kInvalidSceneIndex &&
            !validIndex(importedNode.meshIndex, meshes_.size())) {
            lastLoadResult_.error = "USD node references an out-of-range mesh";
            clearParsedData();
            return false;
        }
        if (importedNode.cameraIndex != kInvalidSceneIndex &&
            !validIndex(importedNode.cameraIndex, imported.cameras.size())) {
            lastLoadResult_.error = "USD node references an out-of-range camera";
            clearParsedData();
            return false;
        }

        SceneObject object = sceneGraph_.createObject(
            importedNode.name,
            static_cast<int32_t>(nodeIndex),
            importedNode.localMatrix,
            importedNode.visible,
            "main",
            static_cast<int32_t>(nodeIndex));
        if (!object) {
            lastLoadResult_.error = "USD node contains a non-finite local transform";
            clearParsedData();
            return false;
        }
        if (importedNode.meshIndex != kInvalidSceneIndex) {
            object.addComponent<MeshComponent>(importedNode.meshIndex);
        }
        if (importedNode.cameraIndex != kInvalidSceneIndex) {
            const CameraProperties& properties =
                imported.cameras[static_cast<size_t>(importedNode.cameraIndex)].properties;
            object.addComponent<CameraComponent>(CameraComponent{
                .cameraIndex = importedNode.cameraIndex,
                .authoredProperties = properties,
                .properties = properties,
            });
        }
    }

    for (size_t nodeIndex = 0; nodeIndex < imported.nodes.size(); ++nodeIndex) {
        const int32_t parentIndex = imported.nodes[nodeIndex].parent;
        if (parentIndex == kInvalidSceneIndex) {
            continue;
        }
        if (!validIndex(parentIndex, imported.nodes.size()) ||
            !sceneGraph_.setParent(
                sceneGraph_.objectFromSourceNode(static_cast<int32_t>(nodeIndex)).entity(),
                sceneGraph_.objectFromSourceNode(parentIndex).entity())) {
            lastLoadResult_.error = "USD node hierarchy is invalid or cyclic";
            clearParsedData();
            return false;
        }
    }

    std::vector<SceneEntity> rootObjects;
    rootObjects.reserve(imported.rootNodeIndices.size());
    for (const int32_t rootNodeIndex : imported.rootNodeIndices) {
        if (!validIndex(rootNodeIndex, imported.nodes.size())) {
            lastLoadResult_.error = "USD stage references an out-of-range root node";
            clearParsedData();
            return false;
        }
        rootObjects.push_back(sceneGraph_.objectFromSourceNode(rootNodeIndex).entity());
    }
    if (!sceneGraph_.setRoots(rootObjects) && rootObjects != sceneGraph_.roots()) {
        lastLoadResult_.error = "USD roots must be valid, unique, and hierarchy-disjoint";
        clearParsedData();
        return false;
    }
    sceneGraph_.updateTransforms();
    sceneGraph_.resetRevisions();
    syncSceneNodeProjection();

    std::vector<uint32_t> remainingMeshUses(meshes_.size(), 0u);
    for (const detail::USDImportedNode& node : imported.nodes) {
        if (validIndex(node.meshIndex, remainingMeshUses.size())) {
            ++remainingMeshUses[static_cast<size_t>(node.meshIndex)];
        }
    }

    std::function<void(int32_t)> traverseNode;
    uint64_t traversedNodeCount = 0;
    bool traversalCancelled = false;
    traverseNode = [&](int32_t nodeIndex) {
        if (traversalCancelled) {
            return;
        }
        const SceneNode& node = nodes_[static_cast<size_t>(nodeIndex)];
        const detail::USDImportedNode& importedNode = imported.nodes[static_cast<size_t>(nodeIndex)];
        SceneObject object = sceneGraph_.objectFromSourceNode(nodeIndex);

        if (validIndex(importedNode.cameraIndex, imported.cameras.size())) {
            const detail::USDImportedCamera& importedCamera =
                imported.cameras[static_cast<size_t>(importedNode.cameraIndex)];
            const CameraComponent& cameraComponent = object.getComponent<CameraComponent>();
            RenderCamera camera;
            camera.name = importedCamera.name;
            camera.nodeIndex = nodeIndex;
            camera.cameraIndex = importedNode.cameraIndex;
            applyCameraProperties(camera, cameraComponent.properties);
            camera.eye = matrixTranslation(node.worldMatrix);
            const float3 forward = normalizedOr(
                transformVector(node.worldMatrix, float3(0.0f, 0.0f, -1.0f)),
                float3(0.0f, 0.0f, -1.0f));
            camera.center = camera.eye + forward;
            camera.up = normalizedOr(
                transformVector(node.worldMatrix, float3(0.0f, 1.0f, 0.0f)),
                float3(0.0f, 1.0f, 0.0f));
            camera.object = object.entity();
            camera.visible = node.visible;
            CameraComponent boundCameraComponent = cameraComponent;
            boundCameraComponent.renderCameraIndex = static_cast<int32_t>(cameras_.size());
            object.addOrReplaceComponent<CameraComponent>(std::move(boundCameraComponent));
            cameras_.push_back(std::move(camera));
        }

        if (validIndex(importedNode.meshIndex, imported.meshPrimitives.size())) {
            const size_t meshIndex = static_cast<size_t>(importedNode.meshIndex);
            const bool movePrimitives = remainingMeshUses[meshIndex] <= 1u;
            if (remainingMeshUses[meshIndex] != 0u) {
                --remainingMeshUses[meshIndex];
            }
            std::vector<RenderPrimitive>& prototypes = imported.meshPrimitives[meshIndex];
            for (size_t primitiveIndex = 0; primitiveIndex < prototypes.size(); ++primitiveIndex) {
                RenderPrimitive primitive;
                if (movePrimitives) {
                    primitive = std::move(prototypes[primitiveIndex]);
                } else {
                    primitive = prototypes[primitiveIndex];
                }
                repairZeroGeometryNormals(primitive);
                if (primitive.tangents.empty()) {
                    generateMissingTangents(primitive);
                }

                RenderNode renderNode;
                renderNode.object = object.entity();
                renderNode.nodeIndex = nodeIndex;
                renderNode.renderPrimitiveIndex = static_cast<int32_t>(renderPrimitives_.size());
                renderNode.materialIndex = primitive.materialIndex;
                renderNode.worldMatrix = node.worldMatrix;
                renderNode.transformRevision = transformRevision();
                renderNode.visible = node.visible;

                bounds_.include(transformBounds(primitive.localBounds, node.worldMatrix));
                stats_.triangleCount += primitive.triangleCount;
                renderPrimitives_.push_back(std::move(primitive));
                if (MeshComponent* mesh = object.tryGetComponent<MeshComponent>()) {
                    mesh->renderNodeIndices.push_back(static_cast<int32_t>(renderNodes_.size()));
                }
                renderNodes_.push_back(std::move(renderNode));
            }
        }

        for (const int32_t child : importedNode.children) {
            if (validIndex(child, imported.nodes.size())) {
                traverseNode(child);
            }
        }

        ++traversedNodeCount;
        const float fraction = 0.15f + 0.10f * static_cast<float>(traversedNodeCount) /
            static_cast<float>(std::max<size_t>(imported.nodes.size(), 1u));
        traversalCancelled = !reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Geometry,
            fraction,
            traversedNodeCount,
            imported.nodes.size(),
            node.name);
    };

    for (const int32_t rootNodeIndex : rootNodeIndices_) {
        traverseNode(rootNodeIndex);
        if (traversalCancelled) {
            return cancelLoad();
        }
    }
    logSceneLoadStep("USD scene graph traversal and primitive extraction", sceneGraphBegin);

    const std::filesystem::path meshletCachePath = meshletCachePathFor(filename_);
    lastLoadResult_.meshletCachePath = meshletCachePath;
    std::string meshletCacheReason;
    const auto meshletCacheBegin = SceneLoadClock::now();
    if (loadMeshletCache(meshletCachePath, filename_, renderPrimitives_, meshletCacheReason)) {
        deferredMeshletBuild_ = false;
        lastLoadResult_.meshletCacheLoaded = true;
        spdlog::info(
            "[SceneLoad] Meshlet cache loaded '{}' in {:.2f} ms",
            io::pathUtf8(meshletCachePath),
            sceneLoadElapsedMilliseconds(meshletCacheBegin));
        if (!reportSceneLoadProgress(
                progressCallback,
                SceneLoadPhase::Geometry,
                0.40f,
                renderPrimitives_.size(),
                renderPrimitives_.size(),
                "Meshlet cache")) {
            return cancelLoad();
        }
    } else {
        spdlog::info(
            "[SceneLoad] Meshlet cache unavailable '{}' reason='{}' checked in {:.2f} ms",
            io::pathUtf8(meshletCachePath),
            meshletCacheReason,
            sceneLoadElapsedMilliseconds(meshletCacheBegin));
        if (!meshletCacheReason.empty()) {
            appendWarning(lastLoadResult_.warning, "Meshlet cache ignored: " + meshletCacheReason);
        }

        if (deferMeshletBuild) {
            deferredMeshletBuild_ = true;
            if (!reportSceneLoadProgress(
                    progressCallback,
                    SceneLoadPhase::Geometry,
                    0.25f,
                    0,
                    renderPrimitives_.size(),
                    "Meshlets queued")) {
                return cancelLoad();
            }
        } else {
            const auto meshletBuildBegin = SceneLoadClock::now();
            for (size_t primitiveIndex = 0; primitiveIndex < renderPrimitives_.size(); ++primitiveIndex) {
                RenderPrimitive& primitive = renderPrimitives_[primitiveIndex];
                buildMeshletClusters(primitive);
                buildMeshletLods(primitive);
                const float fraction = 0.25f + 0.15f * static_cast<float>(primitiveIndex + 1u) /
                    static_cast<float>(std::max<size_t>(renderPrimitives_.size(), 1u));
                if (!reportSceneLoadProgress(
                        progressCallback,
                        SceneLoadPhase::Geometry,
                        fraction,
                        primitiveIndex + 1u,
                        renderPrimitives_.size(),
                        primitive.name)) {
                    return cancelLoad();
                }
            }
            logSceneLoadStep("meshlet build", meshletBuildBegin);

            const auto meshletSaveBegin = SceneLoadClock::now();
            if (saveMeshletCache(meshletCachePath, filename_, renderPrimitives_, meshletCacheReason)) {
                lastLoadResult_.meshletCacheSaved = true;
                spdlog::info(
                    "[SceneLoad] Meshlet cache saved '{}' in {:.2f} ms",
                    io::pathUtf8(meshletCachePath),
                    sceneLoadElapsedMilliseconds(meshletSaveBegin));
            } else if (!meshletCacheReason.empty()) {
                spdlog::warn(
                    "[SceneLoad] Meshlet cache save failed '{}' reason='{}' in {:.2f} ms",
                    io::pathUtf8(meshletCachePath),
                    meshletCacheReason,
                    sceneLoadElapsedMilliseconds(meshletSaveBegin));
                appendWarning(lastLoadResult_.warning, "Meshlet cache save failed: " + meshletCacheReason);
            }
        }
    }
    accumulateMeshletStats(renderPrimitives_, stats_);

    if (cameras_.empty()) {
        SceneObject fallbackCamera = sceneGraph_.createObject("Fallback Camera");
        fallbackCamera.addComponent<GeneratedComponent>();
        RenderCamera camera = makeFallbackCamera(bounds_);
        const CameraProperties properties{
            .type = camera.type,
            .yfov = camera.yfov,
            .aspectRatio = camera.aspectRatio,
            .xmag = camera.xmag,
            .ymag = camera.ymag,
            .znear = camera.znear,
            .zfar = camera.zfar,
        };
        fallbackCamera.addComponent<CameraComponent>(CameraComponent{
            .cameraIndex = kInvalidSceneIndex,
            .renderCameraIndex = 0,
            .authoredProperties = properties,
            .properties = properties,
        });
        camera.object = fallbackCamera.entity();
        cameras_.push_back(std::move(camera));
    }
    sceneGraph_.resetRevisions();

    stats_.primitiveCount = renderPrimitives_.size();
    stats_.renderNodeCount = renderNodes_.size();
    sourceRenderNodeRanges_.push_back(SourceRenderNodeRange{
        .sourceId = "main",
        .offset = 0,
        .count = renderNodes_.size(),
    });
    if (!reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Finalizing,
            0.97f,
            1,
            1,
            sceneName_)) {
        return cancelLoad();
    }
    lastLoadResult_.success = true;
    loadScope.markSuccess();
    spdlog::info(
        "[SceneLoad] Summary format=USD scene='{}' nodes={} renderNodes={} primitives={} triangles={} meshes={} materials={} textures={} images={} meshletCacheLoaded={} meshletCacheSaved={}",
        sceneName_,
        nodes_.size(),
        stats_.renderNodeCount,
        stats_.primitiveCount,
        stats_.triangleCount,
        stats_.meshCount,
        stats_.materialCount,
        stats_.textureCount,
        stats_.imageCount,
        lastLoadResult_.meshletCacheLoaded,
        lastLoadResult_.meshletCacheSaved);
    (void)reportSceneLoadProgress(
        progressCallback,
        SceneLoadPhase::Completed,
        1.0f,
        1,
        1,
        sceneName_);
    return true;
}

bool Scene::loadStreamMetadata(const std::filesystem::path& filename,
    const SceneLoadProgressCallback& progressCallback)
{
    return loadInternal(filename, progressCallback, false, true);
}

bool Scene::loadInternal(
    const std::filesystem::path& filename,
    const SceneLoadProgressCallback& progressCallback,
    bool deferMeshletBuild,
    bool streamMetadata)
{
    if (isMaterialXDocumentPath(filename)) {
        resourceIdentity_ = nextSceneResourceIdentity();
        clearParsedData();
        lastLoadResult_ = {};
        lastLoadResult_.filename = filename;
        lastLoadResult_.error = formatUnsupportedMaterialXFileDiagnostic(filename);
        return false;
    }

    if (!streamMetadata && detail::isUsdScenePath(filename)) {
        return loadUsdInternal(filename, progressCallback, deferMeshletBuild);
    }

    resourceIdentity_ = nextSceneResourceIdentity();
    clearParsedData();
    lastLoadResult_ = {};
    lastLoadResult_.filename = filename;
    SceneLoadScope loadScope(filename);

    const auto cancelLoad = [this]() {
        lastLoadResult_.error = "Scene load cancelled.";
        clearParsedData();
        return false;
    };

    if (!reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Parsing,
            0.01f,
            0,
            1,
            io::pathUtf8(filename))) {
        return cancelLoad();
    }

    std::error_code existsError;
    if (!std::filesystem::exists(filename, existsError)) {
        lastLoadResult_.error = "Scene file does not exist: " + io::pathUtf8(filename);
        return false;
    }

    tinygltf::Model model;
    const auto tinyGltfBegin = SceneLoadClock::now();
    if (!loadModel(filename, model, lastLoadResult_, streamMetadata)) {
        logSceneLoadStep("tinygltf file import failed", tinyGltfBegin);
        if (lastLoadResult_.error.empty()) {
            lastLoadResult_.error = "tinygltf failed to load scene";
        }
        return false;
    }
    logSceneLoadStep("tinygltf file import", tinyGltfBegin);
    streamGeometry_ = streamMetadata;
    if (!reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Parsing,
            0.10f,
            1,
            1,
            io::pathUtf8(filename.filename()))) {
        return cancelLoad();
    }

    if (!validateRequiredExtensions(model, lastLoadResult_) || !validateBaseColorSources(model, lastLoadResult_)) {
        return false;
    }

    if (model.scenes.empty()) {
        lastLoadResult_.error = "glTF model contains no scenes";
        return false;
    }

    const int32_t sceneIndex = model.defaultScene >= 0 ? model.defaultScene : 0;
    if (!validIndex(sceneIndex, model.scenes.size())) {
        lastLoadResult_.error = "glTF default scene index is out of range";
        return false;
    }

    const auto metadataBegin = SceneLoadClock::now();
    filename_ = filename;
    sources_.push_back(SceneSourceDesc{
        .id = "main",
        .path = filename,
        .mountMatrix = float4x4::Identity(),
        .enabled = true,
    });
    sceneIndex_ = sceneIndex;
    lastLoadResult_.sceneIndex = sceneIndex;
    sceneName_ = defaultName(model.scenes[static_cast<size_t>(sceneIndex)].name, io::pathUtf8(filename.stem()), sceneIndex);
    assetInfo_ = SceneAssetInfo{
        .version = model.asset.version,
        .generator = model.asset.generator,
        .copyright = model.asset.copyright,
        .minVersion = model.asset.minVersion,
    };
    stats_.meshCount = model.meshes.size();
    stats_.materialCount = model.materials.size();
    stats_.textureCount = model.textures.size();
    stats_.imageCount = model.images.size();

    meshes_.reserve(model.meshes.size());
    for (size_t meshIndex = 0; meshIndex < model.meshes.size(); ++meshIndex) {
        const tinygltf::Mesh& gltfMesh = model.meshes[meshIndex];
        meshes_.push_back(SceneMesh{
            .name = defaultName(gltfMesh.name, "Mesh", static_cast<int32_t>(meshIndex)),
            .primitiveCount = gltfMesh.primitives.size(),
        });
    }

    images_.reserve(model.images.size());
    for (size_t imageIndex = 0; imageIndex < model.images.size(); ++imageIndex) {
        const tinygltf::Image& gltfImage = model.images[imageIndex];
        RenderImage image;
        image.name = defaultName(gltfImage.name, "Image", static_cast<int32_t>(imageIndex));
        image.uri = gltfImage.uri;
        image.mimeType = gltfImage.mimeType;
        image.bufferView = gltfImage.bufferView;
        if (validIndex(gltfImage.bufferView, model.bufferViews.size())) {
            const tinygltf::BufferView& bufferView = model.bufferViews[static_cast<size_t>(gltfImage.bufferView)];
            if (validIndex(bufferView.buffer, model.buffers.size())) {
                const tinygltf::Buffer& buffer = model.buffers[static_cast<size_t>(bufferView.buffer)];
                if (bufferView.byteOffset <= buffer.data.size() &&
                    bufferView.byteLength <= buffer.data.size() - bufferView.byteOffset) {
                    const uint8_t* begin = buffer.data.data() + bufferView.byteOffset;
                    image.encodedData.assign(begin, begin + bufferView.byteLength);
                }
            }
        }
        images_.push_back(std::move(image));
    }

    textures_.reserve(model.textures.size());
    for (size_t textureIndex = 0; textureIndex < model.textures.size(); ++textureIndex) {
        const tinygltf::Texture& gltfTexture = model.textures[textureIndex];
        RenderTexture texture;
        texture.name = defaultName(gltfTexture.name, "Texture", static_cast<int32_t>(textureIndex));
        texture.imageIndex = gltfTexture.source;
        texture.samplerIndex = gltfTexture.sampler;
        textures_.push_back(std::move(texture));
    }

    materials_.reserve(model.materials.size());
    for (size_t materialIndex = 0; materialIndex < model.materials.size(); ++materialIndex) {
        const tinygltf::Material& gltfMaterial = model.materials[materialIndex];
        RenderMaterial material;
        material.name = defaultName(gltfMaterial.name, "Material", static_cast<int32_t>(materialIndex));
        material.baseColorFactor = makeFloat4(
            gltfMaterial.pbrMetallicRoughness.baseColorFactor,
            float4(1.0f, 1.0f, 1.0f, 1.0f));
        material.metallicFactor = static_cast<float>(gltfMaterial.pbrMetallicRoughness.metallicFactor);
        material.roughnessFactor = static_cast<float>(gltfMaterial.pbrMetallicRoughness.roughnessFactor);
        material.emissiveFactor = makeFloat3(gltfMaterial.emissiveFactor, float3(0.0f, 0.0f, 0.0f));
        const auto emissiveStrengthExtension = gltfMaterial.extensions.find(kExtensionMaterialsEmissiveStrength);
        if (emissiveStrengthExtension != gltfMaterial.extensions.end()) {
            const float emissiveStrength = std::max(
                readFloatValue(emissiveStrengthExtension->second, "emissiveStrength", 1.0f),
                0.0f);
            material.emissiveFactor = material.emissiveFactor * emissiveStrength;
        }
        material.alphaCutoff = static_cast<float>(gltfMaterial.alphaCutoff);
        material.alphaMode = gltfMaterial.alphaMode.empty() ? "OPAQUE" : gltfMaterial.alphaMode;
        material.doubleSided = gltfMaterial.doubleSided;
        material.normalTextureScale = static_cast<float>(gltfMaterial.normalTexture.scale);
        // Project-authored extras, deliberately not a claimed glTF extension.
        if (gltfMaterial.extras.Has("METALLIC_displacement")) {
            const auto& displacement = gltfMaterial.extras.Get("METALLIC_displacement");
            material.displacementMagnitude = readFloatValue(displacement, "magnitude", 0.0f);
            if (!std::isfinite(material.displacementMagnitude)) { material.displacementMagnitude = 0.0f; }
            material.displacementCenter = std::clamp(readFloatValue(displacement, "center", 0.5f), 0.0f, 1.0f);
            if (!std::isfinite(material.displacementCenter)) { material.displacementCenter = 0.5f; }
            readExtensionTextureInfo(displacement, "texture", material.displacementTexture);
        }
        material.occlusionTextureStrength = static_cast<float>(gltfMaterial.occlusionTexture.strength);
        material.baseColorTexture = makeRenderTextureInfo(gltfMaterial.pbrMetallicRoughness.baseColorTexture);
        material.metallicRoughnessTexture = makeRenderTextureInfo(
            gltfMaterial.pbrMetallicRoughness.metallicRoughnessTexture);
        material.normalTexture = makeRenderTextureInfo(gltfMaterial.normalTexture);
        material.occlusionTexture = makeRenderTextureInfo(gltfMaterial.occlusionTexture);
        material.emissiveTexture = makeRenderTextureInfo(gltfMaterial.emissiveTexture);

        material.unlit = gltfMaterial.extensions.contains("KHR_materials_unlit");
        const auto specularExtension = gltfMaterial.extensions.find("KHR_materials_specular");
        if (specularExtension != gltfMaterial.extensions.end()) {
            const auto& specular = specularExtension->second;
            material.specularFactor = std::clamp(readFloatValue(specular, "specularFactor", 1.0f), 0.0f, 1.0f);
            readVec3Value(specular, "specularColorFactor", material.specularColorFactor);
            readExtensionTextureInfo(specular, "specularTexture", material.specularTexture);
            readExtensionTextureInfo(specular, "specularColorTexture", material.specularColorTexture);
        }

        const auto transmissionExtension = gltfMaterial.extensions.find(kExtensionMaterialsTransmission);
        if (transmissionExtension != gltfMaterial.extensions.end()) {
            const tinygltf::Value& transmission = transmissionExtension->second;
            material.transmissionFactor = std::clamp(
                readFloatValue(transmission, "transmissionFactor", material.transmissionFactor),
                0.0f,
                1.0f);
            readExtensionTextureInfo(transmission, "transmissionTexture", material.transmissionTexture);
        }

        const auto iorExtension = gltfMaterial.extensions.find(kExtensionMaterialsIOR);
        if (iorExtension != gltfMaterial.extensions.end()) {
            material.ior = std::clamp(readFloatValue(iorExtension->second, "ior", material.ior), 1.0f, 3.0f);
        }

        const auto volumeExtension = gltfMaterial.extensions.find(kExtensionMaterialsVolume);
        if (volumeExtension != gltfMaterial.extensions.end()) {
            const tinygltf::Value& volume = volumeExtension->second;
            material.thicknessFactor = std::max(
                readFloatValue(volume, "thicknessFactor", material.thicknessFactor),
                0.0f);
            material.attenuationDistance = std::max(
                readFloatValue(volume, "attenuationDistance", material.attenuationDistance),
                0.0f);
            readVec3Value(volume, "attenuationColor", material.attenuationColor);
            readExtensionTextureInfo(volume, "thicknessTexture", material.thicknessTexture);
        }

        const auto diffuseTransmissionExtension =
            gltfMaterial.extensions.find(kExtensionMaterialsDiffuseTransmission);
        if (diffuseTransmissionExtension != gltfMaterial.extensions.end()) {
            const tinygltf::Value& diffuseTransmission = diffuseTransmissionExtension->second;
            material.diffuseTransmissionFactor = std::clamp(
                readFloatValue(
                    diffuseTransmission,
                    "diffuseTransmissionFactor",
                    material.diffuseTransmissionFactor),
                0.0f,
                1.0f);
            readVec3Value(
                diffuseTransmission,
                "diffuseTransmissionColor",
                material.diffuseTransmissionColor);
            readExtensionTextureInfo(
                diffuseTransmission,
                "diffuseTransmissionTexture",
                material.diffuseTransmissionTexture);
            readExtensionTextureInfo(
                diffuseTransmission,
                "diffuseTransmissionColorTexture",
                material.diffuseTransmissionColorTexture);
        }

        const auto rtxcrHairExtension = gltfMaterial.extensions.find(kExtensionMaterialsRTXCRHair);
        if (rtxcrHairExtension != gltfMaterial.extensions.end()) {
            const tinygltf::Value& hair = rtxcrHairExtension->second;
            material.rtxcrHair = true;
            readVec3Value(hair, "baseColor", material.rtxcrHairBaseColor);
            material.rtxcrHairMelanin = std::clamp(
                readFloatValue(hair, "melanin", material.rtxcrHairMelanin),
                0.0f,
                1.0f);
            material.rtxcrHairMelaninRedness = std::clamp(
                readFloatValue(hair, "melaninRedness", material.rtxcrHairMelaninRedness),
                0.0f,
                1.0f);
            material.rtxcrHairLongitudinalRoughness = std::clamp(
                readFloatValue(
                    hair,
                    "longitudinalRoughness",
                    material.rtxcrHairLongitudinalRoughness),
                0.02f,
                1.0f);
            material.rtxcrHairAzimuthalRoughness = std::clamp(
                readFloatValue(
                    hair,
                    "azimuthalRoughness",
                    material.rtxcrHairAzimuthalRoughness),
                0.02f,
                1.0f);
            material.rtxcrHairIor = std::clamp(
                readFloatValue(hair, "ior", material.rtxcrHairIor),
                1.01f,
                3.0f);
            material.rtxcrHairCuticleAngleDegrees = std::clamp(
                readFloatValue(
                    hair,
                    "cuticleAngle",
                    material.rtxcrHairCuticleAngleDegrees),
                -10.0f,
                10.0f);
            material.rtxcrHairDiffuseReflectionWeight = std::clamp(
                readFloatValue(
                    hair,
                    "diffuseReflectionWeight",
                    material.rtxcrHairDiffuseReflectionWeight),
                0.0f,
                1.0f);
            readVec3Value(
                hair,
                "diffuseReflectionTint",
                material.rtxcrHairDiffuseReflectionTint);
        }
        for (auto* colorTexture : {&material.baseColorTexture, &material.emissiveTexture,
                &material.specularColorTexture, &material.diffuseTransmissionColorTexture}) {
            colorTexture->colorMetadata = render::ksRGBColorTexture;
        }
        materials_.push_back(material);
    }
    logSceneLoadStep("asset metadata, images, textures, and materials", metadataBegin);
    if (!reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Images,
            0.15f,
            model.images.size(),
            model.images.size())) {
        return cancelLoad();
    }

    const auto sceneGraphBegin = SceneLoadClock::now();
    for (size_t nodeIndex = 0; nodeIndex < model.nodes.size(); ++nodeIndex) {
        const tinygltf::Node& gltfNode = model.nodes[nodeIndex];
        const float4x4 authoredLocalMatrix = makeNodeLocalMatrix(gltfNode);
        SceneObject object = sceneGraph_.createObject(
            defaultName(gltfNode.name, "Node", static_cast<int32_t>(nodeIndex)),
            static_cast<int32_t>(nodeIndex),
            authoredLocalMatrix,
            readNodeVisibility(gltfNode),
            "main",
            static_cast<int32_t>(nodeIndex));
        if (!object) {
            lastLoadResult_.error = "glTF node contains a non-finite local transform";
            clearParsedData();
            return false;
        }
        if (gltfNode.mesh != kInvalidSceneIndex) {
            object.addComponent<MeshComponent>(gltfNode.mesh);
        }
        if (gltfNode.camera != kInvalidSceneIndex) {
            const CameraProperties properties = validIndex(gltfNode.camera, model.cameras.size())
                ? makeCameraProperties(model.cameras[static_cast<size_t>(gltfNode.camera)])
                : CameraProperties{};
            object.addComponent<CameraComponent>(CameraComponent{
                .cameraIndex = gltfNode.camera,
                .authoredProperties = properties,
                .properties = properties,
            });
        }
        if (gltfNode.light != kInvalidSceneIndex) {
            const LightProperties properties = validIndex(gltfNode.light, model.lights.size())
                ? makeLightProperties(model.lights[static_cast<size_t>(gltfNode.light)])
                : LightProperties{};
            if (properties.type == "directional") {
                appendWarning(lastLoadResult_.warning,
                    "Ignored glTF directional light on node '" + gltfNode.name +
                    "'; author Sun/Moon in world.environment explicitly.");
                continue;
            }
            object.addComponent<LightComponent>(LightComponent{
                .lightIndex = gltfNode.light,
                .authoredProperties = properties,
                .properties = properties,
            });
        }
    }

    std::vector<int32_t> parentAssignments(model.nodes.size(), kInvalidSceneIndex);
    for (size_t nodeIndex = 0; nodeIndex < model.nodes.size(); ++nodeIndex) {
        for (const int32_t child : model.nodes[nodeIndex].children) {
            if (!validIndex(child, model.nodes.size())) {
                lastLoadResult_.error = "glTF node references an out-of-range child";
                clearParsedData();
                return false;
            }
            if (parentAssignments[static_cast<size_t>(child)] != kInvalidSceneIndex) {
                lastLoadResult_.error =
                    "glTF node hierarchy contains a duplicate or multiply-parented child";
                clearParsedData();
                return false;
            }
            if (!sceneGraph_.setParent(
                    sceneGraph_.objectFromSourceNode(child).entity(),
                    sceneGraph_.objectFromSourceNode(static_cast<int32_t>(nodeIndex)).entity())) {
                lastLoadResult_.error = "glTF node hierarchy contains a self-reference or cycle";
                clearParsedData();
                return false;
            }
            parentAssignments[static_cast<size_t>(child)] = static_cast<int32_t>(nodeIndex);
        }
    }

    const tinygltf::Scene& gltfScene = model.scenes[static_cast<size_t>(sceneIndex)];
    std::vector<SceneEntity> rootObjects;
    rootObjects.reserve(gltfScene.nodes.size());
    for (const int32_t nodeIndex : gltfScene.nodes) {
        if (!validIndex(nodeIndex, model.nodes.size())) {
            lastLoadResult_.error = "glTF scene references an out-of-range root node";
            clearParsedData();
            return false;
        }
        rootObjects.push_back(sceneGraph_.objectFromSourceNode(nodeIndex).entity());
    }
    if (!sceneGraph_.setRoots(rootObjects) && rootObjects != sceneGraph_.roots()) {
        lastLoadResult_.error =
            "glTF scene roots must be valid, unique, and hierarchy-disjoint";
        clearParsedData();
        return false;
    }
    sceneGraph_.updateTransforms();
    sceneGraph_.resetRevisions();
    syncSceneNodeProjection();

    std::function<void(int32_t)> traverseNode;
    uint64_t traversedNodeCount = 0;
    bool traversalCancelled = false;
    traverseNode = [&](int32_t nodeIndex) {
        if (traversalCancelled) {
            return;
        }
        const SceneNode& node = nodes_[static_cast<size_t>(nodeIndex)];
        SceneObject object = sceneGraph_.objectFromSourceNode(nodeIndex);

        const tinygltf::Node& gltfNode = model.nodes[static_cast<size_t>(nodeIndex)];
        if (validIndex(gltfNode.camera, model.cameras.size())) {
            const CameraComponent& cameraComponent =
                object.getComponent<CameraComponent>();
            RenderCamera camera = makeRenderCamera(
                model.cameras[static_cast<size_t>(gltfNode.camera)],
                cameraComponent.properties,
                gltfNode,
                nodeIndex,
                gltfNode.camera,
                node.worldMatrix);
            camera.object = object.entity();
            camera.visible = node.visible;
            CameraComponent boundCameraComponent = cameraComponent;
            boundCameraComponent.renderCameraIndex = static_cast<int32_t>(cameras_.size());
            object.addOrReplaceComponent<CameraComponent>(std::move(boundCameraComponent));
            cameras_.push_back(std::move(camera));
        }
        if (validIndex(gltfNode.light, model.lights.size()) && object.hasComponent<LightComponent>()) {
            const LightComponent& lightComponent = object.getComponent<LightComponent>();
            RenderLight light = makeRenderLight(
                model.lights[static_cast<size_t>(gltfNode.light)],
                lightComponent.properties,
                nodeIndex,
                gltfNode.light,
                node.worldMatrix);
            light.object = object.entity();
            light.visible = node.visible;
            LightComponent boundLightComponent = lightComponent;
            boundLightComponent.renderLightIndex = static_cast<int32_t>(lights_.size());
            object.addOrReplaceComponent<LightComponent>(std::move(boundLightComponent));
            lights_.push_back(std::move(light));
        }
        if (validIndex(gltfNode.mesh, model.meshes.size())) {
            const tinygltf::Mesh& mesh = model.meshes[static_cast<size_t>(gltfNode.mesh)];
            for (size_t primitiveIndex = 0; primitiveIndex < mesh.primitives.size(); ++primitiveIndex) {
                const tinygltf::Primitive& gltfPrimitive = mesh.primitives[primitiveIndex];
                RenderPrimitive primitive;
                primitive.name = defaultName(mesh.name, "Primitive", static_cast<int32_t>(renderPrimitives_.size()));
                primitive.meshIndex = gltfNode.mesh;
                primitive.primitiveIndex = static_cast<int32_t>(primitiveIndex);
                primitive.materialIndex = gltfPrimitive.material;
                primitive.mode = gltfPrimitive.mode;
                primitive.lockMeshletLODBoundary = readMeshletLODBoundaryLock(gltfPrimitive.extras);

                if (streamMetadata) {
                    const auto& position = model.accessors.at(gltfPrimitive.attributes.at("POSITION"));
                    primitive.vertexCount = position.count;
                    primitive.localBounds = accessorBounds(position);
                    primitive.indexCount = gltfPrimitive.indices >= 0
                        ? model.accessors.at(gltfPrimitive.indices).count : position.count;
                    primitive.triangleCount = primitive.indexCount / 3;
                    primitive.hasAuthoredNormals = gltfPrimitive.attributes.contains("NORMAL");
                    primitive.hasAuthoredTangents = gltfPrimitive.attributes.contains("TANGENT");
                } else {

                    const auto positionAccessorIter = gltfPrimitive.attributes.find("POSITION");
                    if (positionAccessorIter != gltfPrimitive.attributes.end() &&
                        validIndex(positionAccessorIter->second, model.accessors.size())) {
                        const tinygltf::Accessor& positionAccessor =
                            model.accessors[static_cast<size_t>(positionAccessorIter->second)];
                        primitive.vertexCount = positionAccessor.count;
                        primitive.localBounds = accessorBounds(positionAccessor);
                        primitive.positions = readPositionAccessor(model, positionAccessor);
                    }

                    const auto normalAccessorIter = gltfPrimitive.attributes.find("NORMAL");
                    if (normalAccessorIter != gltfPrimitive.attributes.end() &&
                        validIndex(normalAccessorIter->second, model.accessors.size())) {
                        primitive.normals = readPositionAccessor(
                            model,
                            model.accessors[static_cast<size_t>(normalAccessorIter->second)]);
                        if (primitive.normals.size() != primitive.positions.size()) {
                            primitive.normals.clear();
                        } else {
                            primitive.hasAuthoredNormals = true;
                        }
                    }

                    const auto tangentAccessorIter = gltfPrimitive.attributes.find("TANGENT");
                    if (tangentAccessorIter != gltfPrimitive.attributes.end() &&
                        validIndex(tangentAccessorIter->second, model.accessors.size())) {
                        primitive.tangents = readFloat4Accessor(
                            model,
                            model.accessors[static_cast<size_t>(tangentAccessorIter->second)]);
                        if (primitive.tangents.size() != primitive.positions.size()) {
                            primitive.tangents.clear();
                        } else {
                            primitive.hasAuthoredTangents = true;
                        }
                    }

                    const auto texcoordAccessorIter = gltfPrimitive.attributes.find("TEXCOORD_0");
                    if (texcoordAccessorIter != gltfPrimitive.attributes.end() &&
                        validIndex(texcoordAccessorIter->second, model.accessors.size())) {
                        primitive.texcoords0 = readFloat2Accessor(
                            model,
                            model.accessors[static_cast<size_t>(texcoordAccessorIter->second)]);
                        if (primitive.texcoords0.size() != primitive.positions.size()) {
                            primitive.texcoords0.clear();
                        }
                    }

                    std::vector<float> rtxcrCurveRadii;
                    const auto radiusAccessorIter = gltfPrimitive.attributes.find("_RADIUS");
                    if (radiusAccessorIter != gltfPrimitive.attributes.end() &&
                        validIndex(radiusAccessorIter->second, model.accessors.size())) {
                        rtxcrCurveRadii = readFloatAccessor(
                            model,
                            model.accessors[static_cast<size_t>(radiusAccessorIter->second)]);
                        if (rtxcrCurveRadii.size() != primitive.positions.size()) {
                            rtxcrCurveRadii.clear();
                        }
                    }

                    if (validIndex(gltfPrimitive.indices, model.accessors.size())) {
                        const tinygltf::Accessor& indexAccessor =
                            model.accessors[static_cast<size_t>(gltfPrimitive.indices)];
                        primitive.indexCount = indexAccessor.count;
                        primitive.indices = readIndexAccessor(model, indexAccessor);
                    } else {
                        primitive.indexCount = primitive.vertexCount;
                        primitive.indices.reserve(static_cast<size_t>(primitive.vertexCount));
                        for (uint64_t index = 0; index < primitive.vertexCount; ++index) {
                            primitive.indices.push_back(static_cast<uint32_t>(index));
                        }
                    }
                    bool convertedRtxcrCurve = false;
    #if METALLIC_HAS_RTXCR_GEOMETRY
                    if (validIndex(primitive.materialIndex, materials_.size()) &&
                        materials_[static_cast<size_t>(primitive.materialIndex)].rtxcrHair &&
                        !rtxcrCurveRadii.empty()) {
                        convertedRtxcrCurve = convertRtxcrLinePrimitiveToDots(
                            primitive,
                            rtxcrCurveRadii);
                    }
    #endif
                    if (!convertedRtxcrCurve) {
                        primitive.triangleCount = triangleCountForPrimitive(
                            primitive.mode,
                            primitive.indexCount);
                        if (primitive.mode == TINYGLTF_MODE_LINE && !rtxcrCurveRadii.empty()) {
                            appendWarning(
                                lastLoadResult_.warning,
                                "RTXCR curve primitive '" + primitive.name +
                                    "' could not be converted to DOTS geometry");
                        }
                    }
                    repairZeroGeometryNormals(primitive);
                    if (primitive.tangents.empty()) {
                        generateMissingTangents(primitive);
                    }
                }

                RenderNode renderNode;
                renderNode.object = object.entity();
                renderNode.nodeIndex = nodeIndex;
                renderNode.renderPrimitiveIndex = static_cast<int32_t>(renderPrimitives_.size());
                renderNode.materialIndex = primitive.materialIndex;
                renderNode.worldMatrix = node.worldMatrix;
                renderNode.transformRevision = transformRevision();
                renderNode.visible = node.visible;

                bounds_.include(transformBounds(primitive.localBounds, node.worldMatrix));
                stats_.triangleCount += primitive.triangleCount;
                renderPrimitives_.push_back(primitive);
                if (MeshComponent* mesh = object.tryGetComponent<MeshComponent>()) {
                    mesh->renderNodeIndices.push_back(static_cast<int32_t>(renderNodes_.size()));
                }
                renderNodes_.push_back(renderNode);
            }
        }

        for (const int32_t child : node.children) {
            if (validIndex(child, nodes_.size())) {
                traverseNode(child);
            }
        }

        ++traversedNodeCount;
        const float fraction = 0.15f + 0.10f * static_cast<float>(traversedNodeCount) /
            static_cast<float>(std::max<size_t>(nodes_.size(), 1u));
        traversalCancelled = !reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Geometry,
            fraction,
            traversedNodeCount,
            nodes_.size(),
            node.name);
    };

    for (const int32_t rootNodeIndex : rootNodeIndices_) {
        traverseNode(rootNodeIndex);
        if (traversalCancelled) {
            return cancelLoad();
        }
    }
    logSceneLoadStep("scene graph traversal and primitive extraction", sceneGraphBegin);

    if (!streamMetadata) {
        const std::filesystem::path meshletCachePath = meshletCachePathFor(filename_);
        lastLoadResult_.meshletCachePath = meshletCachePath;

        std::string meshletCacheReason;
        const auto meshletCacheBegin = SceneLoadClock::now();
        if (loadMeshletCache(meshletCachePath, filename_, renderPrimitives_, meshletCacheReason)) {
            deferredMeshletBuild_ = false;
            lastLoadResult_.meshletCacheLoaded = true;
            spdlog::info(
                "[SceneLoad] Meshlet cache loaded '{}' in {:.2f} ms",
                io::pathUtf8(meshletCachePath),
                sceneLoadElapsedMilliseconds(meshletCacheBegin));
            if (!reportSceneLoadProgress(
                    progressCallback,
                    SceneLoadPhase::Geometry,
                    0.40f,
                    renderPrimitives_.size(),
                    renderPrimitives_.size(),
                    "Meshlet cache")) {
                return cancelLoad();
            }
        } else {
            spdlog::info(
                "[SceneLoad] Meshlet cache unavailable '{}' reason='{}' checked in {:.2f} ms",
                io::pathUtf8(meshletCachePath),
                meshletCacheReason,
                sceneLoadElapsedMilliseconds(meshletCacheBegin));
            if (!meshletCacheReason.empty()) {
                appendWarning(lastLoadResult_.warning, "Meshlet cache ignored: " + meshletCacheReason);
            }

            if (deferMeshletBuild) {
                deferredMeshletBuild_ = true;
                if (!reportSceneLoadProgress(
                        progressCallback,
                        SceneLoadPhase::Geometry,
                        0.25f,
                        0,
                        renderPrimitives_.size(),
                        "Meshlets queued")) {
                    return cancelLoad();
                }
            } else {
                const auto meshletBuildBegin = SceneLoadClock::now();
                for (size_t primitiveIndex = 0; primitiveIndex < renderPrimitives_.size(); ++primitiveIndex) {
                    RenderPrimitive& primitive = renderPrimitives_[primitiveIndex];
                    buildMeshletClusters(primitive);
                    buildMeshletLods(primitive);
                    const float fraction = 0.25f + 0.15f * static_cast<float>(primitiveIndex + 1u) /
                        static_cast<float>(std::max<size_t>(renderPrimitives_.size(), 1u));
                    if (!reportSceneLoadProgress(
                            progressCallback,
                            SceneLoadPhase::Geometry,
                            fraction,
                            primitiveIndex + 1u,
                            renderPrimitives_.size(),
                            primitive.name)) {
                        return cancelLoad();
                    }
                }
                logSceneLoadStep("meshlet build", meshletBuildBegin);

                const auto meshletSaveBegin = SceneLoadClock::now();
                if (saveMeshletCache(meshletCachePath, filename_, renderPrimitives_, meshletCacheReason)) {
                    lastLoadResult_.meshletCacheSaved = true;
                    spdlog::info(
                        "[SceneLoad] Meshlet cache saved '{}' in {:.2f} ms",
                        io::pathUtf8(meshletCachePath),
                        sceneLoadElapsedMilliseconds(meshletSaveBegin));
                } else if (!meshletCacheReason.empty()) {
                    spdlog::warn(
                        "[SceneLoad] Meshlet cache save failed '{}' reason='{}' in {:.2f} ms",
                        io::pathUtf8(meshletCachePath),
                        meshletCacheReason,
                        sceneLoadElapsedMilliseconds(meshletSaveBegin));
                    appendWarning(lastLoadResult_.warning, "Meshlet cache save failed: " + meshletCacheReason);
                }
            }
        }
        accumulateMeshletStats(renderPrimitives_, stats_);
    }

    if (cameras_.empty()) {
        SceneObject fallbackCamera = sceneGraph_.createObject("Fallback Camera");
        fallbackCamera.addComponent<GeneratedComponent>();
        RenderCamera camera = makeFallbackCamera(bounds_);
        const CameraProperties properties{
            .type = camera.type,
            .yfov = camera.yfov,
            .aspectRatio = camera.aspectRatio,
            .xmag = camera.xmag,
            .ymag = camera.ymag,
            .znear = camera.znear,
            .zfar = camera.zfar,
        };
        fallbackCamera.addComponent<CameraComponent>(CameraComponent{
            .cameraIndex = kInvalidSceneIndex,
            .renderCameraIndex = 0,
            .authoredProperties = properties,
            .properties = properties,
        });
        camera.object = fallbackCamera.entity();
        cameras_.push_back(std::move(camera));
    }
    sceneGraph_.resetRevisions();

    stats_.primitiveCount = renderPrimitives_.size();
    stats_.renderNodeCount = renderNodes_.size();
    sourceRenderNodeRanges_.push_back(SourceRenderNodeRange{
        .sourceId = "main",
        .offset = 0,
        .count = renderNodes_.size(),
    });
    if (!reportSceneLoadProgress(
            progressCallback,
            SceneLoadPhase::Finalizing,
            0.97f,
            1,
            1,
            sceneName_)) {
        return cancelLoad();
    }
    lastLoadResult_.success = true;
    loadScope.markSuccess();
    spdlog::info(
        "[SceneLoad] Summary scene='{}' nodes={} renderNodes={} primitives={} triangles={} meshes={} materials={} textures={} images={} meshletCacheLoaded={} meshletCacheSaved={}",
        sceneName_,
        nodes_.size(),
        stats_.renderNodeCount,
        stats_.primitiveCount,
        stats_.triangleCount,
        stats_.meshCount,
        stats_.materialCount,
        stats_.textureCount,
        stats_.imageCount,
        lastLoadResult_.meshletCacheLoaded,
        lastLoadResult_.meshletCacheSaved);
    (void)reportSceneLoadProgress(
        progressCallback,
        SceneLoadPhase::Completed,
        1.0f,
        1,
        1,
        sceneName_);
    return true;
}

bool Scene::buildDeferredMeshlet(size_t primitiveIndex)
{
    if (!deferredMeshletBuild_ || primitiveIndex >= renderPrimitives_.size()) {
        return false;
    }
    if (!deferredMeshletBuildMask_.empty() &&
        (primitiveIndex >= deferredMeshletBuildMask_.size() ||
         deferredMeshletBuildMask_[primitiveIndex] == 0)) {
        return true;
    }
    RenderPrimitive& primitive = renderPrimitives_[primitiveIndex];
    buildMeshletClusters(primitive);
    buildMeshletLods(primitive);
    return true;
}

std::unique_ptr<DeferredMeshletBuild> Scene::createDeferredMeshletBuild(
    size_t primitiveIndex, uint32_t workerCount)
{
    if (!deferredMeshletBuild_ || primitiveIndex >= renderPrimitives_.size()) {
        return {};
    }
    if (!deferredMeshletBuildMask_.empty() &&
        (primitiveIndex >= deferredMeshletBuildMask_.size() ||
         deferredMeshletBuildMask_[primitiveIndex] == 0)) {
        return {};
    }
    assert(workerCount > 0);
    RenderPrimitive& primitive = renderPrimitives_[primitiveIndex];
    buildMeshletClusters(primitive);
    return std::make_unique<DeferredMeshletBuildImpl>(primitive, workerCount);
}

bool Scene::finalizeDeferredMeshlets()
{
    if (!deferredMeshletBuild_) {
        return true;
    }

    finalizeDeferredMeshletStats();
    if (!deferredMeshletCacheTargets_.empty()) {
        bool allCachesSaved = true;
        for (const DeferredMeshletCacheTarget& target : deferredMeshletCacheTargets_) {
            std::string cacheReason;
            const auto saveBegin = SceneLoadClock::now();
            if (saveMeshletCacheRange(
                    target.cachePath,
                    target.sourcePath,
                    renderPrimitives_,
                    target.primitiveOffset,
                    target.primitiveCount,
                    target.meshBase,
                    target.materialBase,
                    cacheReason)) {
                spdlog::info(
                    "[SceneLoad] Meshlet cache for source '{}' saved '{}' in {:.2f} ms",
                    target.sourceId,
                    io::pathUtf8(target.cachePath),
                    sceneLoadElapsedMilliseconds(saveBegin));
            } else {
                allCachesSaved = false;
                if (!cacheReason.empty()) {
                    appendWarning(
                        lastLoadResult_.warning,
                        "Source '" + target.sourceId +
                            "' meshlet cache save failed: " + cacheReason);
                }
            }
        }
        lastLoadResult_.meshletCacheSaved = allCachesSaved;
    } else if (!lastLoadResult_.meshletCachePath.empty()) {
        std::string cacheReason;
        const auto saveBegin = SceneLoadClock::now();
        if (saveMeshletCache(
                lastLoadResult_.meshletCachePath,
                filename_,
                renderPrimitives_,
                cacheReason)) {
            lastLoadResult_.meshletCacheSaved = true;
            spdlog::info(
                "[SceneLoad] Meshlet cache saved '{}' in {:.2f} ms",
                io::pathUtf8(lastLoadResult_.meshletCachePath),
                sceneLoadElapsedMilliseconds(saveBegin));
        } else if (!cacheReason.empty()) {
            appendWarning(lastLoadResult_.warning, "Meshlet cache save failed: " + cacheReason);
        }
    }
    deferredMeshletCacheTargets_.clear();
    deferredMeshletBuildMask_.clear();
    deferredMeshletBuild_ = false;
    return true;
}

void Scene::finalizeDeferredMeshletStats()
{
    stats_.meshletClusterCount = 0;
    stats_.meshletVertexReferenceCount = 0;
    stats_.meshletTriangleIndexCount = 0;
    stats_.meshletLodLevelCount = 0;
    stats_.meshletLodGroupCount = 0;
    stats_.meshletLodClusterCount = 0;
    stats_.meshletLodVertexReferenceCount = 0;
    stats_.meshletLodTriangleIndexCount = 0;
    accumulateMeshletStats(renderPrimitives_, stats_);
}

ConstSceneObject Scene::objectForNode(int32_t nodeIndex) const
{
    return sceneGraph_.objectFromSourceNode(nodeIndex);
}

ConstSceneObject Scene::objectForSourceNode(
    std::string_view sourceId,
    int32_t sourceNodeIndex) const
{
    if (sourceNodeIndex < 0) {
        return {};
    }
    for (size_t nodeIndex = 0; nodeIndex < sceneGraph_.sourceNodeCount(); ++nodeIndex) {
        const ConstSceneObject object = sceneGraph_.objectFromSourceNode(
            static_cast<int32_t>(nodeIndex));
        const SourceNodeComponent* source =
            object.tryGetComponent<SourceNodeComponent>();
        if (source != nullptr && source->sourceId == sourceId &&
            source->sourceNodeIndex == sourceNodeIndex) {
            return object;
        }
    }
    return {};
}

int32_t Scene::renderNodeIndexForSource(
    std::string_view sourceId,
    int32_t sourceRenderNodeIndex) const
{
    if (sourceRenderNodeIndex < 0) {
        return kInvalidSceneIndex;
    }
    for (const SourceRenderNodeRange& range : sourceRenderNodeRanges_) {
        if (range.sourceId != sourceId ||
            static_cast<size_t>(sourceRenderNodeIndex) >= range.count ||
            range.offset > static_cast<size_t>(std::numeric_limits<int32_t>::max()) -
                static_cast<size_t>(sourceRenderNodeIndex)) {
            continue;
        }
        return static_cast<int32_t>(
            range.offset + static_cast<size_t>(sourceRenderNodeIndex));
    }
    return kInvalidSceneIndex;
}

SceneMaterialSource Scene::materialSource(int32_t materialIndex) const
{
    if (materialIndex < 0 || static_cast<size_t>(materialIndex) >= materials_.size()) { return {}; }
    if (sourceMaterialRanges_.empty() && sources_.size() == 1u) {
        return {sources_.front().id, materialIndex};
    }
    for (const SourceMaterialRange& range : sourceMaterialRanges_) {
        const size_t index = static_cast<size_t>(materialIndex);
        if (index >= range.offset && index - range.offset < range.count) {
            return {range.sourceId, static_cast<int32_t>(index - range.offset)};
        }
    }
    return {};
}

int32_t Scene::materialIndexForSource(std::string_view sourceId, int32_t sourceMaterialIndex) const
{
    if (sourceMaterialIndex < 0) { return kInvalidSceneIndex; }
    if (sourceMaterialRanges_.empty() && sources_.size() == 1u && sources_.front().id == sourceId) {
        return static_cast<size_t>(sourceMaterialIndex) < materials_.size() ? sourceMaterialIndex : kInvalidSceneIndex;
    }
    for (const SourceMaterialRange& range : sourceMaterialRanges_) {
        if (range.sourceId == sourceId && static_cast<size_t>(sourceMaterialIndex) < range.count) {
            return static_cast<int32_t>(range.offset + static_cast<size_t>(sourceMaterialIndex));
        }
    }
    return kInvalidSceneIndex;
}

static bool sameMaterialProgram(const RenderMaterial& lhs, const RenderMaterial& rhs)
{
    // The raster buckets and compiled shading classes already exist. Factors,
    // value slots and culling select among them at execution. Changing the
    // coverage mode also changes texture pinning and the ray traversal contract.
    return lhs.rtxcrHair == rhs.rtxcrHair && lhs.rtxcrHairFarField == rhs.rtxcrHairFarField &&
        lhs.alphaMode == rhs.alphaMode && lhs.unlit == rhs.unlit &&
        lhs.featurePolicies == rhs.featurePolicies && lhs.valueProgram == rhs.valueProgram &&
        lhs.customTextures == rhs.customTextures;
}

void Scene::advanceMaterialRevision(bool parametersOnly)
{
    ++materialRevision_;
    if (materialRevision_ == 0) { ++materialRevision_; }
    if (!parametersOnly) { lastMaterialProgramRevision_ = materialRevision_; }
}

bool materialPropertiesEqual(const RenderMaterial& lhs, const RenderMaterial& rhs)
{
    const auto sameColor = [](const float3& a, const float3& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    };
    const bool sameFiber = lhs.rtxcrHair == rhs.rtxcrHair &&
        lhs.rtxcrHairFarField == rhs.rtxcrHairFarField &&
        lhs.rtxcrHairAbsorptionModel == rhs.rtxcrHairAbsorptionModel &&
        sameColor(lhs.rtxcrHairBaseColor, rhs.rtxcrHairBaseColor) &&
        lhs.rtxcrHairDiffuseReflectionWeight == rhs.rtxcrHairDiffuseReflectionWeight &&
        sameColor(lhs.rtxcrHairDiffuseReflectionTint, rhs.rtxcrHairDiffuseReflectionTint) &&
        std::all_of(material::detail::kFiberScalars.begin(), material::detail::kFiberScalars.end(),
            [&](const auto& field) { return lhs.*field.member == rhs.*field.member; });
    return sameFiber && lhs.featurePolicies == rhs.featurePolicies &&
        lhs.valueProgram == rhs.valueProgram && lhs.materialGraphSource == rhs.materialGraphSource &&
        lhs.valueParameters == rhs.valueParameters &&
        lhs.valueParameterMetadata == rhs.valueParameterMetadata &&
        lhs.baseColorFactor.x == rhs.baseColorFactor.x && lhs.baseColorFactor.y == rhs.baseColorFactor.y &&
        lhs.baseColorFactor.z == rhs.baseColorFactor.z && lhs.baseColorFactor.w == rhs.baseColorFactor.w &&
        lhs.metallicFactor == rhs.metallicFactor && lhs.roughnessFactor == rhs.roughnessFactor &&
        sameColor(lhs.emissiveFactor, rhs.emissiveFactor) && lhs.alphaCutoff == rhs.alphaCutoff &&
        lhs.alphaMode == rhs.alphaMode &&
        lhs.thinFabricGrazing == rhs.thinFabricGrazing && lhs.thinFabricDenier == rhs.thinFabricDenier &&
        lhs.doubleSided == rhs.doubleSided &&
        lhs.decalReceiverMask == rhs.decalReceiverMask &&
        lhs.toonSurfaceMask == rhs.toonSurfaceMask &&
        lhs.normalTextureScale == rhs.normalTextureScale && lhs.occlusionTextureStrength == rhs.occlusionTextureStrength &&
        lhs.specularFactor == rhs.specularFactor && sameColor(lhs.specularColorFactor, rhs.specularColorFactor) &&
        lhs.unlit == rhs.unlit &&
        lhs.displacementMagnitude == rhs.displacementMagnitude && lhs.displacementCenter == rhs.displacementCenter &&
        lhs.transmissionFactor == rhs.transmissionFactor && lhs.ior == rhs.ior &&
        lhs.thicknessFactor == rhs.thicknessFactor && lhs.attenuationDistance == rhs.attenuationDistance &&
        sameColor(lhs.attenuationColor, rhs.attenuationColor) &&
        lhs.diffuseTransmissionFactor == rhs.diffuseTransmissionFactor &&
        sameColor(lhs.diffuseTransmissionColor, rhs.diffuseTransmissionColor);
}

bool validMaterialProperties(const RenderMaterial& properties)
{
    const auto unit = [](float value) { return std::isfinite(value) && value >= 0.0f && value <= 1.0f; };
    const auto positive = [](float value) { return std::isfinite(value) && value >= 0.0f; };
    const auto color = [&](const float3& value) { return unit(value.x) && unit(value.y) && unit(value.z); };
    if (properties.terrainLayers && (properties.rtxcrHair || properties.unlit || properties.alphaMode != "OPAQUE" ||
        properties.transmissionFactor != 0.0f || properties.diffuseTransmissionFactor != 0.0f ||
        !properties.valueProgram.empty())) {
        return false;
    }
    if (!properties.rtxcrHair && (properties.rtxcrHairFarField ||
        properties.rtxcrHairAbsorptionModel != RenderMaterial::HairAbsorptionModel::NormalizedMelanin)) {
        return false;
    }
    if (properties.rtxcrHair && (!properties.valueProgram.empty() ||
        properties.rtxcrHairAbsorptionModel > RenderMaterial::HairAbsorptionModel::PhysicsMelanin ||
        !color(properties.rtxcrHairBaseColor) || !unit(properties.rtxcrHairDiffuseReflectionWeight) ||
        !color(properties.rtxcrHairDiffuseReflectionTint) ||
        !std::all_of(material::detail::kFiberScalars.begin(), material::detail::kFiberScalars.end(), [&](const auto& field) {
            const auto value = properties.*field.member;
            return std::isfinite(value) && value >= field.minimum && value <= field.maximum;
        }))) { return false; }
    const auto validParameterMetadata = [](const std::vector<RenderMaterialValueParameterDesc>& metadata) {
        uint32_t seenSlots = 0;
        for (const auto& entry : metadata) {
            if (entry.slot >= kMaterialValueParameterSlots || entry.name.size() > 64) { return false; }
            if (entry.type != "scalar" && entry.type != "color" && entry.type != "vector") { return false; }
            if (!std::isfinite(entry.minimum) || !std::isfinite(entry.maximum) || entry.minimum > entry.maximum) { return false; }
            const uint32_t bit = 1u << entry.slot;
            if ((seenSlots & bit) != 0) { return false; }
            seenSlots |= bit;
        }
        return true;
    };
    return material::validFeaturePolicies(properties.featurePolicies) && properties.valueProgram.size() <= 16384 &&
        properties.materialGraphSource.size() <= 262144 &&
        std::all_of(properties.valueParameters.begin(), properties.valueParameters.end(),
            [](float v) { return std::isfinite(v) && std::abs(v) <= 1e6f; }) &&
        validParameterMetadata(properties.valueParameterMetadata) &&
        unit(properties.baseColorFactor.x) && unit(properties.baseColorFactor.y) &&
        unit(properties.baseColorFactor.z) && unit(properties.baseColorFactor.w) &&
        unit(properties.metallicFactor) && unit(properties.roughnessFactor) &&
        positive(properties.emissiveFactor.x) && positive(properties.emissiveFactor.y) && positive(properties.emissiveFactor.z) &&
        unit(properties.alphaCutoff) &&
        (properties.alphaMode == "OPAQUE" || properties.alphaMode == "MASK" || properties.alphaMode == "BLEND") &&
        std::isfinite(properties.thinFabricGrazing) && properties.thinFabricGrazing >= 0.0f && properties.thinFabricGrazing <= 4.0f &&
        std::isfinite(properties.thinFabricDenier) && properties.thinFabricDenier >= 0.0f && properties.thinFabricDenier <= 120.0f &&
        properties.toonSurfaceMask <= 255u &&
        std::isfinite(properties.normalTextureScale) && unit(properties.occlusionTextureStrength) &&
        unit(properties.specularFactor) && color(properties.specularColorFactor) &&
        std::isfinite(properties.displacementMagnitude) && unit(properties.displacementCenter) &&
        unit(properties.transmissionFactor) && std::isfinite(properties.ior) && properties.ior >= 1.0f &&
        positive(properties.thicknessFactor) && positive(properties.attenuationDistance) &&
        color(properties.attenuationColor) && unit(properties.diffuseTransmissionFactor) &&
        color(properties.diffuseTransmissionColor);
}

bool Scene::setMaterialProperties(int32_t materialIndex, const RenderMaterial& properties)
{
    if (!valid() || materialIndex < 0 || static_cast<size_t>(materialIndex) >= materials_.size() ||
        !validMaterialProperties(properties)) { return false; }
    for (const auto& customTex : properties.customTextures) {
        if (customTex.textureIndex != kInvalidSceneIndex && !validIndex(customTex.textureIndex, textures_.size())) {
            return false;
        }
    }
    RenderMaterial& current = materials_[static_cast<size_t>(materialIndex)];
    if (materialPropertiesEqual(current, properties) && current.customTextures == properties.customTextures) { return false; }
    const bool parametersOnly = sameMaterialProgram(current, properties);
    bool changedCustomTextureBindings = false;
    for (size_t i = 0; i < current.customTextures.size(); ++i) {
        changedCustomTextureBindings |= current.customTextures[i].textureIndex != properties.customTextures[i].textureIndex;
    }
    current.rtxcrHair = properties.rtxcrHair;
    current.rtxcrHairFarField = properties.rtxcrHairFarField;
    current.rtxcrHairAbsorptionModel = properties.rtxcrHairAbsorptionModel;
    current.rtxcrHairBaseColor = properties.rtxcrHairBaseColor;
    current.rtxcrHairDiffuseReflectionWeight = properties.rtxcrHairDiffuseReflectionWeight;
    current.rtxcrHairDiffuseReflectionTint = properties.rtxcrHairDiffuseReflectionTint;
    for (const auto& field : material::detail::kFiberScalars) { current.*field.member = properties.*field.member; }
    current.valueProgram = properties.valueProgram;
    current.materialGraphSource = properties.materialGraphSource;
    current.featurePolicies = properties.featurePolicies;
    current.valueParameters = properties.valueParameters;
    current.valueParameterMetadata = properties.valueParameterMetadata;
    current.customTextures = properties.customTextures;
    current.baseColorFactor = properties.baseColorFactor;
    current.metallicFactor = properties.metallicFactor;
    current.roughnessFactor = properties.roughnessFactor;
    current.emissiveFactor = properties.emissiveFactor;
    current.alphaCutoff = properties.alphaCutoff;
    current.alphaMode = properties.alphaMode;
    current.thinFabricGrazing = properties.thinFabricGrazing;
    current.thinFabricDenier = properties.thinFabricDenier;
    current.doubleSided = properties.doubleSided;
    current.decalReceiverMask = properties.decalReceiverMask;
    current.toonSurfaceMask = properties.toonSurfaceMask;
    current.normalTextureScale = properties.normalTextureScale;
    current.displacementMagnitude = properties.displacementMagnitude;
    current.displacementCenter = properties.displacementCenter;
    current.occlusionTextureStrength = properties.occlusionTextureStrength;
    current.specularFactor = properties.specularFactor;
    current.specularColorFactor = properties.specularColorFactor;
    current.unlit = properties.unlit;
    current.transmissionFactor = properties.transmissionFactor;
    current.ior = properties.ior;
    current.thicknessFactor = properties.thicknessFactor;
    current.attenuationDistance = properties.attenuationDistance;
    current.attenuationColor = properties.attenuationColor;
    current.diffuseTransmissionFactor = properties.diffuseTransmissionFactor;
    current.diffuseTransmissionColor = properties.diffuseTransmissionColor;
    advanceMaterialRevision(parametersOnly);
    if (changedCustomTextureBindings) { resourceIdentity_ = nextSceneResourceIdentity(); }
    return true;
}

namespace {

// Stage new image/texture pairs until every binding for an authored object has resolved.
struct PendingSceneTextures {
    std::vector<RenderImage> images;
    std::vector<RenderTexture> textures;

    int32_t resolve(const Scene& scene, const std::filesystem::path& path, std::string_view name)
    {
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error)) { return kInvalidSceneIndex; }
        const auto text = io::pathUtf8(path);
        for (size_t index = 0; index < scene.textures().size(); ++index) {
            const auto image = scene.textures()[index].imageIndex;
            if (image >= 0 && size_t(image) < scene.images().size() && scene.images()[image].uri == text) {
                return static_cast<int32_t>(index);
            }
        }
        for (size_t index = 0; index < images.size(); ++index) {
            if (images[index].uri == text) { return static_cast<int32_t>(scene.textures().size() + index); }
        }
        if (scene.textures().size() + textures.size() >= INT32_MAX ||
            scene.images().size() + images.size() >= INT32_MAX) { return kInvalidSceneIndex; }
        const auto imageIndex = static_cast<int32_t>(scene.images().size() + images.size());
        images.push_back({.name = io::pathUtf8(path.filename()), .uri = text});
        textures.push_back({.name = std::string(name), .imageIndex = imageIndex});
        return static_cast<int32_t>(scene.textures().size() + textures.size() - 1);
    }

    void publish(std::vector<RenderImage>& destinationImages, std::vector<RenderTexture>& destinationTextures)
    {
        destinationImages.reserve(destinationImages.size() + images.size());
        destinationTextures.reserve(destinationTextures.size() + textures.size());
        for (auto& image : images) { destinationImages.push_back(std::move(image)); }
        for (auto& texture : textures) { destinationTextures.push_back(std::move(texture)); }
    }
};

} // namespace

bool Scene::setDecal(RenderDecal decal, const std::filesystem::path& baseColorFile,
    const std::filesystem::path& roughnessFile)
{
    const auto unit = [](float v) { return std::isfinite(v) && v >= 0.0f && v <= 1.0f; };
    const auto& matrix = decal.worldFromDecal;
    if (!valid() || !unit(decal.baseColor.x) || !unit(decal.baseColor.y) || !unit(decal.baseColor.z) ||
        !unit(decal.baseColor.w) || !unit(decal.roughness) || !unit(decal.roughnessOpacity) ||
        matrix.a30 != 0.0f || matrix.a31 != 0.0f || matrix.a32 != 0.0f || matrix.a33 != 1.0f) { return false; }
    auto inverse = matrix;
    inverse.Invert();
    if (!std::ranges::all_of(inverse.a, [](float value) { return std::isfinite(value); })) { return false; }

    PendingSceneTextures pending;
    const auto resolve = [&](const std::filesystem::path& file, int32_t& index) {
        if (file.empty()) {
            if (index == kInvalidSceneIndex) { return true; }
            if (!validIndex(index, textures_.size())) { return false; }
            return validIndex(textures_[index].imageIndex, images_.size());
        }
        std::error_code error;
        auto path = std::filesystem::absolute(file, error).lexically_normal();
        if (error) { return false; }
        index = pending.resolve(*this, path, io::pathUtf8(path.filename()));
        return index != kInvalidSceneIndex;
    };
    if (!resolve(baseColorFile, decal.baseColorTexture) || !resolve(roughnessFile, decal.roughnessTexture)) {
        return false;
    }
    auto current = std::ranges::find(decals_, decal.id, &RenderDecal::id);
    const bool changedBindings = current == decals_.end()
        ? decal.baseColorTexture >= 0 || decal.roughnessTexture >= 0
        : current->baseColorTexture != decal.baseColorTexture || current->roughnessTexture != decal.roughnessTexture;
    pending.publish(images_, textures_);
    if (current == decals_.end()) { decals_.push_back(decal); }
    else { *current = decal; }
    if (changedBindings) { resourceIdentity_ = nextSceneResourceIdentity(); }
    stats_.textureCount = textures_.size();
    stats_.imageCount = images_.size();
    ++decalRevision_;
    return true;
}

bool Scene::removeDecal(uint32_t id)
{
    const auto current = std::ranges::find(decals_, id, &RenderDecal::id);
    if (current == decals_.end()) { return false; }
    if (current->baseColorTexture >= 0 || current->roughnessTexture >= 0) {
        resourceIdentity_ = nextSceneResourceIdentity();
    }
    decals_.erase(current);
    ++decalRevision_;
    return true;
}

bool Scene::setGroomInstance(GroomInstance instance)
{
    if (instance.id == 0u || instance.assetPath.empty() ||
        !std::isfinite(instance.lodBias) || instance.lodBias <= 0.0f ||
        !std::isfinite(instance.densityScale) || instance.densityScale < 0.0f || instance.densityScale > 1.0f ||
        !std::ranges::all_of(instance.localTransform.a, [](float v) { return std::isfinite(v); }) ||
        instance.localTransform.a30 != 0.0f || instance.localTransform.a31 != 0.0f ||
        instance.localTransform.a32 != 0.0f || instance.localTransform.a33 != 1.0f) {
        return false;
    }
    if (instance.attachedRenderNode != kInvalidSceneIndex &&
        !validIndex(instance.attachedRenderNode, renderNodes_.size())) {
        return false;
    }
    auto current = std::ranges::find(groomInstances_, instance.id, &GroomInstance::id);
    if (current == groomInstances_.end()) {
        groomInstances_.push_back(std::move(instance));
        ++groomRevision_;
        ++groomGeometryRevision_;
        ++groomMaterialRevision_;
        return true;
    }
    if (*current == instance) {
        return true;
    }
    const bool geometryChanged =
        current->assetPath != instance.assetPath ||
        current->localTransform != instance.localTransform ||
        current->attachedRenderNode != instance.attachedRenderNode ||
        current->lodBias != instance.lodBias ||
        current->densityScale != instance.densityScale ||
        current->visible != instance.visible;
    const bool materialChanged =
        current->materialOverrides != instance.materialOverrides ||
        current->assetPath != instance.assetPath;
    *current = std::move(instance);
    ++groomRevision_;
    if (geometryChanged) { ++groomGeometryRevision_; }
    if (materialChanged) { ++groomMaterialRevision_; }
    return true;
}

bool Scene::removeGroomInstance(uint32_t id)
{
    const auto current = std::ranges::find(groomInstances_, id, &GroomInstance::id);
    if (current == groomInstances_.end()) { return false; }
    groomInstances_.erase(current);
    ++groomRevision_;
    ++groomGeometryRevision_;
    ++groomMaterialRevision_;
    return true;
}

bool Scene::setGroomInstanceTransform(uint32_t id, const float4x4& localTransform)
{
    if (!std::ranges::all_of(localTransform.a, [](float v) { return std::isfinite(v); }) ||
        localTransform.a30 != 0.0f || localTransform.a31 != 0.0f ||
        localTransform.a32 != 0.0f || localTransform.a33 != 1.0f) {
        return false;
    }
    const auto current = std::ranges::find(groomInstances_, id, &GroomInstance::id);
    if (current == groomInstances_.end()) { return false; }
    if (current->localTransform == localTransform) { return true; }
    current->localTransform = localTransform;
    ++groomRevision_;
    ++groomGeometryRevision_;
    return true;
}

bool Scene::setGroomInstanceVisible(uint32_t id, bool visible)
{
    const auto current = std::ranges::find(groomInstances_, id, &GroomInstance::id);
    if (current == groomInstances_.end()) { return false; }
    if (current->visible == visible) { return true; }
    current->visible = visible;
    ++groomRevision_;
    ++groomGeometryRevision_;
    return true;
}

float4x4 Scene::groomInstanceWorldMatrix(const GroomInstance& instance) const
{
    if (validIndex(instance.attachedRenderNode, renderNodes_.size())) {
        return renderNodes_[static_cast<size_t>(instance.attachedRenderNode)].worldMatrix * instance.localTransform;
    }
    return instance.localTransform;
}

bool Scene::setShellFurInstance(ShellFurInstance instance)
{
    auto finiteVec3 = [](const float3& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    if (instance.id == 0u ||
        instance.shellCount == 0u || instance.shellCount > 64u ||
        !std::isfinite(instance.furLength) || instance.furLength < 0.0f ||
        !std::isfinite(instance.shellDistributionPower) || instance.shellDistributionPower <= 0.0f ||
        !std::isfinite(instance.strandDensity) || instance.strandDensity <= 0.0f ||
        !std::isfinite(instance.strandRadius) || instance.strandRadius <= 0.0f || instance.strandRadius > 1.0f ||
        !std::isfinite(instance.taperPower) || instance.taperPower <= 0.0f ||
        !std::isfinite(instance.clumpScale) || instance.clumpScale <= 0.0f ||
        !std::isfinite(instance.clumpStrength) || instance.clumpStrength < 0.0f || instance.clumpStrength > 1.0f ||
        !std::isfinite(instance.curlAmplitude) || instance.curlAmplitude < 0.0f ||
        !std::isfinite(instance.curlFrequency) || instance.curlFrequency < 0.0f ||
        !std::isfinite(instance.combStrength) || instance.combStrength < 0.0f ||
        !finiteVec3(instance.combDirection) || !finiteVec3(instance.gravity) ||
        !std::isfinite(instance.windStrength) || instance.windStrength < 0.0f ||
        !std::isfinite(instance.windFrequency) || instance.windFrequency < 0.0f ||
        !finiteVec3(instance.rootColor) || !finiteVec3(instance.tipColor) ||
        !std::isfinite(instance.colorCurve) || instance.colorCurve <= 0.0f ||
        !std::isfinite(instance.colorVariation) || instance.colorVariation < 0.0f ||
        !std::isfinite(instance.roughness) || instance.roughness < 0.02f || instance.roughness > 1.0f ||
        !std::isfinite(instance.azimuthalRoughness) || instance.azimuthalRoughness < 0.02f || instance.azimuthalRoughness > 1.0f ||
        !std::isfinite(instance.aoRoot) || instance.aoRoot < 0.0f || instance.aoRoot > 1.0f ||
        !std::isfinite(instance.aoPower) || instance.aoPower <= 0.0f ||
        !std::isfinite(instance.selfShadowDensity) || instance.selfShadowDensity < 0.0f ||
        !std::isfinite(instance.backscatterStrength) || instance.backscatterStrength < 0.0f ||
        !std::isfinite(instance.microParallaxSteps) || instance.microParallaxSteps < 0.0f || instance.microParallaxSteps > 8.0f ||
        !std::isfinite(instance.colorMapStrength) || instance.colorMapStrength < 0.0f || instance.colorMapStrength > 1.0f ||
        !finiteVec3(instance.windDirection) ||
        !std::isfinite(instance.windTurbulence) || instance.windTurbulence < 0.0f || instance.windTurbulence > 4.0f ||
        !std::isfinite(instance.stiffness) || instance.stiffness <= 0.0f || instance.stiffness > 500.0f ||
        !std::isfinite(instance.damping) || instance.damping < 0.0f || instance.damping > 100.0f ||
        !std::isfinite(instance.inertiaScale) || instance.inertiaScale < 0.0f || instance.inertiaScale > 10.0f ||
        !std::isfinite(instance.maxDisplacement) || instance.maxDisplacement < 0.0f || instance.maxDisplacement > 3.0f ||
        !std::isfinite(instance.finGrazingThreshold) || instance.finGrazingThreshold <= 0.0f || instance.finGrazingThreshold > 1.0f ||
        !std::isfinite(instance.finOpacity) || instance.finOpacity < 0.0f || instance.finOpacity > 2.0f ||
        !std::isfinite(instance.lodFullScreenPixels) || instance.lodFullScreenPixels <= 0.0f ||
        !std::isfinite(instance.lodCullScreenPixels) || instance.lodCullScreenPixels < 0.0f ||
        instance.proxyTargetTriangles < 64u ||
        !std::isfinite(instance.proxyMaxError) || instance.proxyMaxError <= 0.0f || instance.proxyMaxError > 1.0f ||
        !std::isfinite(instance.guardHairStrength) || instance.guardHairStrength < 0.0f || instance.guardHairStrength > 1.0f ||
        !std::isfinite(instance.guardHairDensityRatio) || instance.guardHairDensityRatio < 0.1f || instance.guardHairDensityRatio > 1.0f ||
        !std::isfinite(instance.guardHairTipBoost) || instance.guardHairTipBoost < 0.0f || instance.guardHairTipBoost > 1.0f ||
        !std::isfinite(instance.uvFilterStrength) || instance.uvFilterStrength < 0.0f || instance.uvFilterStrength > 2.0f) {
        return false;
    }
    if (instance.attachedRenderNode != kInvalidSceneIndex &&
        !validIndex(instance.attachedRenderNode, renderNodes_.size())) {
        return false;
    }
    auto current = std::ranges::find(shellFurInstances_, instance.id, &ShellFurInstance::id);
    if (current == shellFurInstances_.end()) {
        shellFurInstances_.push_back(std::move(instance));
        ++shellFurRevision_;
        ++shellFurGeometryRevision_;
        return true;
    }
    if (*current == instance) {
        return true;
    }
    const bool geometryChanged =
        current->attachedRenderNode != instance.attachedRenderNode ||
        current->visible != instance.visible ||
        current->enableProxySimplification != instance.enableProxySimplification ||
        current->proxyTargetTriangles != instance.proxyTargetTriangles ||
        current->proxyMaxError != instance.proxyMaxError;
    *current = std::move(instance);
    ++shellFurRevision_;
    if (geometryChanged) { ++shellFurGeometryRevision_; }
    return true;
}

bool Scene::removeShellFurInstance(uint32_t id)
{
    const auto current = std::ranges::find(shellFurInstances_, id, &ShellFurInstance::id);
    if (current == shellFurInstances_.end()) { return false; }
    shellFurInstances_.erase(current);
    ++shellFurRevision_;
    ++shellFurGeometryRevision_;
    return true;
}

bool Scene::setShellFurInstanceVisible(uint32_t id, bool visible)
{
    const auto current = std::ranges::find(shellFurInstances_, id, &ShellFurInstance::id);
    if (current == shellFurInstances_.end()) { return false; }
    if (current->visible == visible) { return true; }
    current->visible = visible;
    ++shellFurRevision_;
    ++shellFurGeometryRevision_;
    return true;
}

bool Scene::applyMaterialInstance(int32_t materialIndex, const material::ResolvedMaterialInstance& instance,
    const material::MaterialAssetLibrary& library, const RenderMaterial& imported, std::string& error,
    bool replaceOwnedValueProgram)
{
    error.clear();
    if (!valid() || materialIndex < 0 || size_t(materialIndex) >= materials_.size()) {
        error = "Invalid scene material index";
        return false;
    }
    auto candidate = materials_[materialIndex];
    if (replaceOwnedValueProgram) {
        candidate.valueProgram.clear();
        candidate.materialGraphSource.clear();
        candidate.valueParameters = {};
        candidate.valueParameterMetadata.clear();
    }
    PendingSceneTextures pending;
    const auto resolver = [&](std::string_view uri) -> int32_t {
        if (uri.starts_with("imported://")) {
            const auto slot = uri.substr(11);
            for (const auto& [name, member] : material::detail::kTextures) {
                if (slot == name) { return (imported.*member).textureIndex; }
            }
            for (size_t i = 0; i < material::detail::kCustomTextureNames.size(); ++i) {
                if (slot == material::detail::kCustomTextureNames[i]) { return imported.customTextures[i].textureIndex; }
            }
            return kInvalidSceneIndex;
        }
        return pending.resolve(*this, library.pathFor(uri), uri);
    };
    if (!material::lowerMaterialInstance(instance, resolver, candidate, error)) { return false; }
    const auto validTextureIndex = [&](int32_t index) {
        return index >= -1 && (index < 0 || size_t(index) < textures_.size() + pending.textures.size());
    };
    bool changedTextures = false;
    for (const auto& [name, member] : material::detail::kTextures) {
        const auto& a = materials_[materialIndex].*member;
        const auto& b = candidate.*member;
        if (!validTextureIndex(b.textureIndex)) {
            error = "Material texture does not belong to this scene";
            return false;
        }
        changedTextures |= a.textureIndex != b.textureIndex;
    }
    for (size_t i = 0; i < candidate.customTextures.size(); ++i) {
        const auto& a = materials_[materialIndex].customTextures[i];
        const auto& b = candidate.customTextures[i];
        if (!validTextureIndex(b.textureIndex)) {
            error = "Material custom texture does not belong to this scene";
            return false;
        }
        changedTextures |= a.textureIndex != b.textureIndex;
    }
    const auto& previousTerrain = materials_[materialIndex].terrainLayers;
    const auto& nextTerrain = candidate.terrainLayers;
    const bool changedTerrain = previousTerrain != nextTerrain &&
        (!previousTerrain || !nextTerrain || *previousTerrain != *nextTerrain);
    if (changedTerrain) {
        const auto terrainTextureIndices = [](const auto& bindings) {
            std::vector<int32_t> indices;
            if (bindings) {
                indices.reserve(bindings->weightMaps.size() + 3 * bindings->layers.size());
                for (const auto& map : bindings->weightMaps) { indices.push_back(map.textureIndex); }
                for (const auto& layer : bindings->layers) {
                    indices.insert(indices.end(), {layer.baseColor.textureIndex, layer.normal.textureIndex, layer.roughness.textureIndex});
                }
            }
            return indices;
        };
        const auto nextIndices = terrainTextureIndices(nextTerrain);
        if (!std::ranges::all_of(nextIndices, validTextureIndex)) {
            error = "Terrain material texture does not belong to this scene";
            return false;
        }
        changedTextures |= terrainTextureIndices(previousTerrain) != nextIndices;
    }
    pending.publish(images_, textures_);
    bool changedBindings = changedTerrain || materials_[materialIndex].customTextures != candidate.customTextures;
    for (const auto& [name, member] : material::detail::kTextures) {
        const auto& a = materials_[materialIndex].*member;
        const auto& b = candidate.*member;
        changedBindings |= a != b;
    }
    if (changedBindings || !materialPropertiesEqual(materials_[materialIndex], candidate)) {
        const bool parametersOnly = !changedBindings && sameMaterialProgram(materials_[materialIndex], candidate);
        materials_[materialIndex] = std::move(candidate);
        advanceMaterialRevision(parametersOnly);
    }
    if (changedTextures) { resourceIdentity_ = nextSceneResourceIdentity(); }
    stats_.textureCount = textures_.size();
    stats_.imageCount = images_.size();
    return true;
}

bool Scene::setNodeLocalMatrix(int32_t nodeIndex, const float4x4& localMatrix)
{
    if (!valid()) {
        return false;
    }

    const SceneObject object = sceneGraph_.objectFromSourceNode(nodeIndex);
    return object && setObjectLocalMatrix(object.entity(), localMatrix);
}

bool Scene::setObjectLocalMatrix(SceneEntity object, const float4x4& localMatrix)
{
    const ConstSceneObject sceneObject =
        static_cast<const SceneGraph&>(sceneGraph_).object(object);
    if (!valid() || !sceneObject ||
        sceneObject.hasComponent<GeneratedComponent>() ||
        !sceneGraph_.setLocalMatrix(object, localMatrix)) {
        return false;
    }
    refreshTransforms();
    return true;
}

bool Scene::setObjectWorldMatrix(SceneEntity object, const float4x4& worldMatrix)
{
    const ConstSceneObject sceneObject =
        static_cast<const SceneGraph&>(sceneGraph_).object(object);
    if (!valid() || !sceneObject ||
        sceneObject.hasComponent<GeneratedComponent>() ||
        !sceneGraph_.setWorldMatrix(object, worldMatrix)) {
        return false;
    }
    refreshTransforms();
    return true;
}

SceneEntity Scene::instantiateMesh(SceneEntity prototype, std::string name, const float4x4& worldMatrix)
{
    const auto source = std::as_const(sceneGraph_).object(prototype);
    const auto* mesh = source.tryGetComponent<MeshComponent>();
    if (!valid() || mesh == nullptr || mesh->renderNodeIndices.empty() ||
        nodes_.size() >= INT32_MAX || renderNodes_.size() + mesh->renderNodeIndices.size() >= INT32_MAX) {
        return kNullSceneEntity;
    }
    const int32_t nodeIndex = static_cast<int32_t>(nodes_.size());
    const auto sourceRenderNodes = mesh->renderNodeIndices;
    MeshComponent instance{.meshIndex = mesh->meshIndex};
    auto object = sceneGraph_.createObject(std::move(name), nodeIndex, worldMatrix, true);
    if (!object) {
        return kNullSceneEntity;
    }
    instance.renderNodeIndices.reserve(sourceRenderNodes.size());
    for (const int32_t index : sourceRenderNodes) {
        RenderNode renderNode = renderNodes_[static_cast<size_t>(index)];
        renderNode.object = object.entity();
        renderNode.nodeIndex = nodeIndex;
        renderNode.visible = true;
        renderNode.localTransform = float4x4::Identity();
        renderNode.localOffset = float3(0.0f);
        stats_.triangleCount += renderPrimitives_[static_cast<size_t>(renderNode.renderPrimitiveIndex)].triangleCount;
        instance.renderNodeIndices.push_back(static_cast<int32_t>(renderNodes_.size()));
        renderNodes_.push_back(renderNode);
    }
    object.addOrReplaceComponent<MeshComponent>(std::move(instance));
    refreshTransforms();
    return object.entity();
}

bool Scene::setRenderNodeLocalTransform(int32_t renderNodeIndex, const float4x4& localTransform)
{
    if (!validIndex(renderNodeIndex, renderNodes_.size()) ||
        !matrixIsAffine(localTransform) || !matrixIsFinite(localTransform)) {
        return false;
    }
    RenderNode& renderNode = renderNodes_[static_cast<size_t>(renderNodeIndex)];
    if (renderNode.localTransform == localTransform) {
        return false;
    }
    float4x4 inverse = localTransform;
    inverse.Invert();
    if (!matrixIsFinite(inverse) || inverse.a33 == 0.0f) {
        return false;
    }
    const float4x4 worldMatrix = renderNodeWorldMatrix(
        nodes_[static_cast<size_t>(renderNode.nodeIndex)].worldMatrix, localTransform);
    if (!matrixIsFinite(worldMatrix)) {
        return false;
    }
    sceneGraph_.advanceRenderNodeTransformRevision();
    renderNode.localTransform = localTransform;
    renderNode.localOffset = matrixTranslation(localTransform);
    renderNode.worldMatrix = worldMatrix;
    renderNode.transformRevision = transformRevision();
    refreshTransforms();
    return true;
}

bool Scene::setRenderNodeWorldTransform(int32_t renderNodeIndex, const float4x4& worldTransform)
{
    if (!validIndex(renderNodeIndex, renderNodes_.size()) ||
        !matrixIsAffine(worldTransform) || !matrixIsFinite(worldTransform)) {
        return false;
    }
    const RenderNode& renderNode = renderNodes_[static_cast<size_t>(renderNodeIndex)];
    if (renderNode.worldMatrix == worldTransform) {
        return false;
    }
    float4x4 worldToOwner = nodes_[static_cast<size_t>(renderNode.nodeIndex)].worldMatrix;
    if (!matrixIsAffine(worldToOwner) || !SceneGraph::tryInvertAffineMatrix(worldToOwner)) {
        return false;
    }
    // The general inverse can round the homogeneous component away from one.
    worldToOwner.a33 = 1.0f;
    return setRenderNodeLocalTransform(renderNodeIndex, worldToOwner * worldTransform);
}

bool Scene::setRenderNodeLocalOffset(int32_t renderNodeIndex, const float3& localOffset)
{
    if (!validIndex(renderNodeIndex, renderNodes_.size())) {
        return false;
    }
    float4x4 localTransform = renderNodes_[static_cast<size_t>(renderNodeIndex)].localTransform;
    localTransform.a03 = localOffset.x;
    localTransform.a13 = localOffset.y;
    localTransform.a23 = localOffset.z;
    return setRenderNodeLocalTransform(renderNodeIndex, localTransform);
}

bool Scene::setRenderNodeWorldPosition(int32_t renderNodeIndex, const float3& worldPosition)
{
    if (!validIndex(renderNodeIndex, renderNodes_.size())) {
        return false;
    }
    const RenderNode& renderNode = renderNodes_[static_cast<size_t>(renderNodeIndex)];
    float4x4 worldToOwner = nodes_[static_cast<size_t>(renderNode.nodeIndex)].worldMatrix;
    if (!SceneGraph::tryInvertAffineMatrix(worldToOwner)) {
        return false;
    }
    return setRenderNodeLocalOffset(renderNodeIndex, transformPoint(worldToOwner, worldPosition));
}

bool Scene::setObjectVisible(SceneEntity object, bool visible)
{
    if (!valid() || !sceneGraph_.setVisible(object, visible)) {
        return false;
    }
    refreshTransforms();
    return true;
}

bool Scene::setObjectCameraProperties(
    SceneEntity object,
    const CameraProperties& properties)
{
    const ConstSceneObject sceneObject =
        static_cast<const SceneGraph&>(sceneGraph_).object(object);
    const CameraComponent* cameraComponent =
        sceneObject.tryGetComponent<CameraComponent>();
    if (!valid() || !sceneObject ||
        sceneObject.hasComponent<GeneratedComponent>() ||
        cameraComponent == nullptr || cameraComponent->renderCameraIndex < 0 ||
        static_cast<size_t>(cameraComponent->renderCameraIndex) >= cameras_.size()) {
        return false;
    }
    RenderCamera& camera = cameras_[static_cast<size_t>(cameraComponent->renderCameraIndex)];
    if (camera.object != object || camera.cameraIndex != cameraComponent->cameraIndex ||
        !sceneGraph_.setCameraProperties(object, properties)) {
        return false;
    }

    const CameraComponent& updated =
        sceneGraph_.object(object).getComponent<CameraComponent>();
    applyCameraProperties(camera, updated.properties);
    camera.contentRevision = contentRevision();
    return true;
}

bool Scene::setObjectLightProperties(
    SceneEntity object,
    const LightProperties& properties)
{
    const ConstSceneObject sceneObject =
        static_cast<const SceneGraph&>(sceneGraph_).object(object);
    const LightComponent* lightComponent =
        sceneObject.tryGetComponent<LightComponent>();
    if ((properties.type != "point" && properties.type != "spot") || !valid() || !sceneObject ||
        sceneObject.hasComponent<GeneratedComponent>() ||
        lightComponent == nullptr || lightComponent->renderLightIndex < 0 ||
        static_cast<size_t>(lightComponent->renderLightIndex) >= lights_.size()) {
        return false;
    }
    RenderLight& light = lights_[static_cast<size_t>(lightComponent->renderLightIndex)];
    if (light.object != object || light.lightIndex != lightComponent->lightIndex ||
        !sceneGraph_.setLightProperties(object, properties)) {
        return false;
    }

    const LightComponent& updated =
        sceneGraph_.object(object).getComponent<LightComponent>();
    applyLightProperties(light, updated.properties);
    light.contentRevision = contentRevision();
    return true;
}

bool Scene::virtualizeImportedLight(SceneEntity object)
{
    for (RenderLight& light : lights_) {
        if (light.object == object) {
            light.virtualLightSceneIdentity = resourceIdentity_;
            return true;
        }
    }
    return false;
}

bool Scene::setSourceMountMatrix(
    std::string_view sourceId,
    const float4x4& mountMatrix)
{
    if (!valid()) {
        return false;
    }
    for (size_t sourceIndex = 0; sourceIndex < sources_.size(); ++sourceIndex) {
        if (sources_[sourceIndex].id != sourceId ||
            sourceIndex >= sourceMountObjects_.size()) {
            continue;
        }
        if (!sceneGraph_.setLocalMatrix(
                sourceMountObjects_[sourceIndex],
                mountMatrix)) {
            return false;
        }
        sources_[sourceIndex].mountMatrix = mountMatrix;
        refreshTransforms();
        return true;
    }
    return false;
}

bool Scene::setSourceEnabled(std::string_view sourceId, bool enabled)
{
    if (!valid()) {
        return false;
    }
    for (size_t sourceIndex = 0; sourceIndex < sources_.size(); ++sourceIndex) {
        if (sources_[sourceIndex].id != sourceId ||
            sourceIndex >= sourceMountObjects_.size()) {
            continue;
        }
        if (!sceneGraph_.setVisible(sourceMountObjects_[sourceIndex], enabled)) {
            return false;
        }
        sources_[sourceIndex].enabled = enabled;
        refreshTransforms();
        return true;
    }
    return false;
}

bool Scene::setImageDecodeResult(
    size_t imageIndex,
    std::vector<RenderImage::Mip> mips,
    std::string warning,
    RenderImage::PixelFormat format,
    RenderImage::EXRDecodeMetadata exrMetadata)
{
    if (imageIndex >= images_.size()) {
        return false;
    }
    RenderImage& image = images_[imageIndex];
    image.decodedMips = std::move(mips);
    image.decodedFormat = format;
    image.exrMetadata = std::move(exrMetadata);
    image.decodeWarning = std::move(warning);
    image.decodeAttempted = true;
    return true;
}

uint64_t Scene::geometryTransformRevision() const
{
    uint64_t revision = 0;
    for (const RenderNode& renderNode : renderNodes_) {
        revision = std::max(revision, renderNode.transformRevision);
    }
    return revision;
}

void Scene::refreshTransforms()
{
    sceneGraph_.updateTransforms();
    syncSceneNodeProjection();
    const uint64_t revision = transformRevision();

    bounds_.reset();
    for (RenderNode& renderNode : renderNodes_) {
        if (!validIndex(renderNode.nodeIndex, nodes_.size()) ||
            !validIndex(renderNode.renderPrimitiveIndex, renderPrimitives_.size())) {
            continue;
        }
        const SceneNode& node = nodes_[static_cast<size_t>(renderNode.nodeIndex)];
        const float4x4 worldMatrix = renderNodeWorldMatrix(node.worldMatrix, renderNode.localTransform);
        if (!matrixNearlyEqual(renderNode.worldMatrix, worldMatrix)) {
            renderNode.worldMatrix = worldMatrix;
            renderNode.transformRevision = revision;
        }
        renderNode.visible = node.visible;
        bounds_.include(transformBounds(
            renderPrimitives_[static_cast<size_t>(renderNode.renderPrimitiveIndex)].localBounds,
            renderNode.worldMatrix));
    }

    for (RenderCamera& camera : cameras_) {
        if (camera.fallback) {
            const SceneEntity object = camera.object;
            camera = makeFallbackCamera(bounds_);
            camera.object = object;
            continue;
        }
        if (!validIndex(camera.nodeIndex, nodes_.size())) {
            continue;
        }
        const SceneNode& node = nodes_[static_cast<size_t>(camera.nodeIndex)];
        camera.visible = node.visible;
        if (node.transformRevision != revision) {
            continue;
        }
        camera.eye = matrixTranslation(node.worldMatrix);
        const float3 forward = normalizedOr(
            transformVector(node.worldMatrix, float3(0.0f, 0.0f, -1.0f)),
            float3(0.0f, 0.0f, -1.0f));
        camera.center = camera.eye + forward;
        camera.up = normalizedOr(
            transformVector(node.worldMatrix, float3(0.0f, 1.0f, 0.0f)),
            float3(0.0f, 1.0f, 0.0f));
    }

    for (RenderLight& light : lights_) {
        if (!validIndex(light.nodeIndex, nodes_.size())) {
            continue;
        }
        const SceneNode& node = nodes_[static_cast<size_t>(light.nodeIndex)];
        light.visible = node.visible;
        if (node.transformRevision == revision) {
            light.worldMatrix = node.worldMatrix;
        }
    }
}

void Scene::syncSceneNodeProjection()
{
    rootNodeIndices_.clear();
    rootNodeIndices_.reserve(sceneGraph_.roots().size() + sources_.size());
    for (const SceneEntity entity : sceneGraph_.roots()) {
        const ConstSceneObject object = sceneGraph_.object(entity);
        const SourceNodeComponent* source = object.tryGetComponent<SourceNodeComponent>();
        if (source != nullptr) {
            rootNodeIndices_.push_back(source->nodeIndex);
            continue;
        }
        if (!object.hasComponent<SceneSourceComponent>()) {
            continue;
        }
        const RelationshipComponent* relationship =
            object.tryGetComponent<RelationshipComponent>();
        if (relationship == nullptr) {
            continue;
        }
        for (const SceneEntity childEntity : relationship->children) {
            const ConstSceneObject child = sceneGraph_.object(childEntity);
            if (const SourceNodeComponent* childSource =
                    child.tryGetComponent<SourceNodeComponent>()) {
                rootNodeIndices_.push_back(childSource->nodeIndex);
            }
        }
    }

    nodes_.clear();
    nodes_.resize(sceneGraph_.sourceNodeCount());
    for (size_t nodeIndex = 0; nodeIndex < nodes_.size(); ++nodeIndex) {
        const ConstSceneObject object = sceneGraph_.objectFromSourceNode(
            static_cast<int32_t>(nodeIndex));
        if (!object) {
            continue;
        }

        SceneNode node;
        if (const TagComponent* tag = object.tryGetComponent<TagComponent>()) {
            node.name = tag->name;
        }
        if (const TransformComponent* transform = object.tryGetComponent<TransformComponent>()) {
            node.authoredLocalMatrix = transform->authoredLocalMatrix;
            node.localMatrix = transform->localMatrix;
            node.worldMatrix = transform->worldMatrix;
            node.transformRevision = transform->transformRevision;
        }
        if (const VisibilityComponent* visibility = object.tryGetComponent<VisibilityComponent>()) {
            node.visible = visibility->worldVisible;
        }
        if (const MeshComponent* mesh = object.tryGetComponent<MeshComponent>()) {
            node.meshIndex = mesh->meshIndex;
        }
        if (const CameraComponent* camera = object.tryGetComponent<CameraComponent>()) {
            node.cameraIndex = camera->cameraIndex;
        }
        if (const LightComponent* light = object.tryGetComponent<LightComponent>()) {
            node.lightIndex = light->lightIndex;
        }
        if (const RelationshipComponent* relationship =
                object.tryGetComponent<RelationshipComponent>()) {
            if (relationship->parent != kNullSceneEntity) {
                const ConstSceneObject parent = sceneGraph_.object(relationship->parent);
                if (const SourceNodeComponent* source =
                        parent.tryGetComponent<SourceNodeComponent>()) {
                    node.parent = source->nodeIndex;
                }
            }
            node.children.reserve(relationship->children.size());
            for (const SceneEntity childEntity : relationship->children) {
                const ConstSceneObject child = sceneGraph_.object(childEntity);
                if (const SourceNodeComponent* source =
                        child.tryGetComponent<SourceNodeComponent>()) {
                    node.children.push_back(source->nodeIndex);
                }
            }
        }
        nodes_[nodeIndex] = std::move(node);
    }
}

void Scene::clearParsedData()
{
    streamGeometry_ = false;
    *lighting_ = LightingSettings{};
    realtimeGI_.reset();
    *worldEnvironment_ = environment::WorldEnvironment{};
    celestialRevision_ = 1;
    atmosphereRevision_ = 0;
    weatherRevision_ = 0;
    astronomyRevision_ = 0;
    environmentLightingRevision_ = 1;
    filename_.clear();
    sceneName_.clear();
    sceneIndex_ = kInvalidSceneIndex;
    assetInfo_ = {};
    stats_ = {};
    bounds_.reset();
    sceneGraph_.clear();
    rootNodeIndices_.clear();
    nodes_.clear();
    meshes_.clear();
    renderPrimitives_.clear();
    renderNodes_.clear();
    images_.clear();
    textures_.clear();
    materials_.clear();
    cameras_.clear();
    lights_.clear();
    decals_.clear();
    decalRevision_ = 0;
    groomInstances_.clear();
    groomRevision_ = 0;
    groomGeometryRevision_ = 0;
    groomMaterialRevision_ = 0;
    shellFurInstances_.clear();
    shellFurRevision_ = 0;
    shellFurGeometryRevision_ = 0;
    sources_.clear();
    sourceMountObjects_.clear();
    sourceRenderNodeRanges_.clear();
    sourceMaterialRanges_.clear();
    materialRevision_ = 0;
    lastMaterialProgramRevision_ = 0;
    deferredMeshletCacheTargets_.clear();
    deferredMeshletBuildMask_.clear();
    deferredMeshletBuild_ = false;
}

bool matrixNearlyEqual(const float4x4& lhs, const float4x4& rhs, float epsilon)
{
    for (size_t index = 0; index < 16; ++index) {
        if (!std::isfinite(lhs.a[index]) || !std::isfinite(rhs.a[index])) {
            return false;
        }
        if (std::abs(lhs.a[index] - rhs.a[index]) > epsilon) {
            return false;
        }
    }
    return true;
}

const char* cameraTypeName(CameraType type)
{
    switch (type) {
    case CameraType::Perspective:
        return "Perspective";
    case CameraType::Orthographic:
        return "Orthographic";
    }

    return "Unknown";
}

std::string formatVec3(const float3& value)
{
    std::ostringstream stream;
    stream << value.x << ", " << value.y << ", " << value.z;
    return stream.str();
}

} // namespace metallic::scene
