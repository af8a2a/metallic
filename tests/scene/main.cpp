#include "Runtime/Scene/Scene.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/SceneLoader.h"
#include "Runtime/Scene/ScenePicker.h"
#include "Runtime/Scene/IESProfile.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/USDSceneImporter.h"
#include "Runtime/Task/TaskSystem.h"
#include "meshoptimizer.h"

#include "json.hpp"
#include "tiny_gltf.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <winioctl.h>
#endif

namespace {

bool resizeSparseFile(const std::filesystem::path& path, uint64_t size)
{
#ifdef _WIN32
    HANDLE file = CreateFileW(
        path.wstring().c_str(),
        GENERIC_READ | GENERIC_WRITE,
        0,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        return false;
    }
    DWORD returnedBytes = 0;
    const BOOL sparse = DeviceIoControl(
        file,
        FSCTL_SET_SPARSE,
        nullptr,
        0,
        nullptr,
        0,
        &returnedBytes,
        nullptr);
    LARGE_INTEGER end{};
    end.QuadPart = static_cast<LONGLONG>(size);
    const BOOL resized = sparse && SetFilePointerEx(file, end, nullptr, FILE_BEGIN) && SetEndOfFile(file);
    CloseHandle(file);
    return resized != FALSE;
#else
    std::error_code error;
    std::filesystem::resize_file(path, size, error);
    return !error;
#endif
}

void expect(bool condition, const std::string& message)
{
    EXPECT_TRUE(condition) << message;
}
bool nearlyEqual(float lhs, float rhs, float epsilon = 0.0001f)
{
    return std::fabs(lhs - rhs) <= epsilon;
}

void expectVec3(
    const float3& actual,
    const float3& expected,
    const std::string& label)
{
    expect(
        nearlyEqual(actual.x, expected.x) &&
            nearlyEqual(actual.y, expected.y) &&
            nearlyEqual(actual.z, expected.z),
        label + " expected [" + metallic::scene::formatVec3(expected) + "] got [" +
            metallic::scene::formatVec3(actual) + "]");
}

void expectVec4(
    const float4& actual,
    const float4& expected,
    const std::string& label)
{
    expect(
        nearlyEqual(actual.x, expected.x) &&
            nearlyEqual(actual.y, expected.y) &&
            nearlyEqual(actual.z, expected.z) &&
            nearlyEqual(actual.w, expected.w),
        label);
}

void expectCameraProperties(
    const metallic::scene::CameraProperties& actual,
    const metallic::scene::CameraProperties& expected,
    const std::string& label)
{
    EXPECT_EQ(actual.type, expected.type) << label << " type";
    EXPECT_NEAR(actual.yfov, expected.yfov, 0.000000001) << label << " yfov";
    EXPECT_NEAR(actual.aspectRatio, expected.aspectRatio, 0.000000001)
        << label << " aspectRatio";
    EXPECT_NEAR(actual.xmag, expected.xmag, 0.000000001) << label << " xmag";
    EXPECT_NEAR(actual.ymag, expected.ymag, 0.000000001) << label << " ymag";
    EXPECT_NEAR(actual.znear, expected.znear, 0.000000001) << label << " znear";
    EXPECT_NEAR(actual.zfar, expected.zfar, 0.000000001) << label << " zfar";
}

void expectLightProperties(
    const metallic::scene::LightProperties& actual,
    const metallic::scene::LightProperties& expected,
    const std::string& label)
{
    EXPECT_EQ(actual.type, expected.type) << label << " type";
    expectVec3(actual.color, expected.color, label + " color");
    EXPECT_EQ(actual.intensityUnit, expected.intensityUnit) << label << " intensityUnit";
    EXPECT_NEAR(actual.intensity, expected.intensity, 0.000000001)
        << label << " intensity";
    EXPECT_NEAR(actual.range, expected.range, 0.000000001) << label << " range";
    EXPECT_NEAR(actual.innerConeAngle, expected.innerConeAngle, 0.000000001)
        << label << " innerConeAngle";
    EXPECT_NEAR(actual.outerConeAngle, expected.outerConeAngle, 0.000000001)
        << label << " outerConeAngle";
    EXPECT_DOUBLE_EQ(actual.sourceRadius, expected.sourceRadius) << label << " sourceRadius";
    EXPECT_DOUBLE_EQ(actual.volumetricScatteringIntensity, expected.volumetricScatteringIntensity);
    EXPECT_EQ(actual.castVolumetricShadow, expected.castVolumetricShadow) << label;
}

void expectCameraSnapshot(
    const metallic::scene::RenderCamera& actual,
    const metallic::scene::CameraProperties& expected,
    const std::string& label)
{
    EXPECT_EQ(actual.type, expected.type) << label << " type";
    EXPECT_NEAR(actual.yfov, expected.yfov, 0.000000001) << label << " yfov";
    EXPECT_NEAR(actual.aspectRatio, expected.aspectRatio, 0.000000001)
        << label << " aspectRatio";
    EXPECT_NEAR(actual.xmag, expected.xmag, 0.000000001) << label << " xmag";
    EXPECT_NEAR(actual.ymag, expected.ymag, 0.000000001) << label << " ymag";
    EXPECT_NEAR(actual.znear, expected.znear, 0.000000001) << label << " znear";
    EXPECT_NEAR(actual.zfar, expected.zfar, 0.000000001) << label << " zfar";
}

void expectLightSnapshot(
    const metallic::scene::RenderLight& actual,
    const metallic::scene::LightProperties& expected,
    const std::string& label)
{
    EXPECT_EQ(actual.type, expected.type) << label << " type";
    expectVec3(actual.color, expected.color, label + " color");
    EXPECT_EQ(actual.intensityUnit, expected.intensityUnit) << label << " intensityUnit";
    EXPECT_NEAR(actual.intensity, expected.intensity, 0.000000001)
        << label << " intensity";
    EXPECT_NEAR(actual.range, expected.range, 0.000000001) << label << " range";
    EXPECT_NEAR(actual.innerConeAngle, expected.innerConeAngle, 0.000000001)
        << label << " innerConeAngle";
    EXPECT_NEAR(actual.outerConeAngle, expected.outerConeAngle, 0.000000001)
        << label << " outerConeAngle";
    EXPECT_DOUBLE_EQ(actual.sourceRadius, expected.sourceRadius) << label << " sourceRadius";
    EXPECT_DOUBLE_EQ(actual.volumetricScatteringIntensity, expected.volumetricScatteringIntensity);
    EXPECT_EQ(actual.castVolumetricShadow, expected.castVolumetricShadow) << label;
}

void expectTextureInfo(
    const metallic::scene::RenderTextureInfo& actual,
    int32_t expectedTextureIndex,
    int32_t expectedTexCoord,
    const std::array<float, 6>& expectedUvTransform,
    const std::string& label)
{
    expect(actual.textureIndex == expectedTextureIndex, label + " texture index");
    expect(actual.texCoord == expectedTexCoord, label + " texcoord");
    for (size_t index = 0; index < expectedUvTransform.size(); ++index) {
        expect(
            nearlyEqual(actual.uvTransform[index], expectedUvTransform[index]),
            label + " uvTransform[" + std::to_string(index) + "]");
    }
}

void writeTextFile(const std::filesystem::path& path, const std::string& text)
{
    std::ofstream file(path, std::ios::binary);
    file << text;
}

void writeRgbTestImage(
    const std::filesystem::path& path,
    const std::array<uint8_t, 3>& color)
{
    std::ofstream file(path, std::ios::binary);
    file << "P6\n1 1\n255\n";
    file.write(reinterpret_cast<const char*>(color.data()), color.size());
}

void writeSceneBinary(const std::filesystem::path& path)
{
    constexpr std::array<float, 9> kPositions{
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        1.0f, 1.0f, 0.0f,
    };
    constexpr std::array<uint16_t, 3> kIndices{0, 1, 2};

    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(kPositions.data()), sizeof(float) * kPositions.size());
    file.write(reinterpret_cast<const char*>(kIndices.data()), sizeof(uint16_t) * kIndices.size());
}

void writeGeneratedTangentSceneBinary(const std::filesystem::path& path)
{
    constexpr std::array<float, 9> kPositions{
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };
    constexpr std::array<float, 9> kNormals{
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    constexpr std::array<float, 6> kTexcoords{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f};
    constexpr std::array<uint16_t, 3> kIndices{0, 1, 2};

    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(kPositions.data()), sizeof(float) * kPositions.size());
    file.write(reinterpret_cast<const char*>(kNormals.data()), sizeof(float) * kNormals.size());
    file.write(reinterpret_cast<const char*>(kTexcoords.data()), sizeof(float) * kTexcoords.size());
    file.write(reinterpret_cast<const char*>(kIndices.data()), sizeof(uint16_t) * kIndices.size());
}

std::filesystem::path writeMeshoptCompressedScene(
    const std::filesystem::path& directory,
    size_t positionCompressionStride = sizeof(uint16_t) * 4u,
    uint32_t meshCount = 1u)
{
    constexpr std::array<uint16_t, 12> kPositions{
        0, 0, 0, 0,
        65535, 0, 0, 0,
        0, 65535, 0, 0,
    };
    constexpr std::array<float, 12> kNormalSources{
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
    };
    std::array<int8_t, 12> normals{};
    meshopt_encodeFilterOct(
        normals.data(),
        3,
        sizeof(int8_t) * 4u,
        8,
        kNormalSources.data());
    constexpr std::array<uint16_t, 6> kTexcoords{
        0, 0,
        65535, 0,
        0, 65535,
    };
    constexpr std::array<uint32_t, 3> kIndices{0, 1, 2};

    const auto encodeAttributes = [](const void* data, size_t count, size_t stride) {
        std::vector<uint8_t> encoded(meshopt_encodeVertexBufferBound(count, stride));
        const size_t encodedSize = meshopt_encodeVertexBufferLevel(
            encoded.data(),
            encoded.size(),
            data,
            count,
            stride,
            2,
            0);
        EXPECT_GT(encodedSize, 0u);
        encoded.resize(encodedSize);
        EXPECT_EQ(meshopt_decodeVertexVersion(encoded.data(), encoded.size()), 0);
        return encoded;
    };
    const auto encodeTriangles = [](const uint32_t* indices, size_t count, size_t vertexCount) {
        std::vector<uint8_t> encoded(meshopt_encodeIndexBufferBound(count, vertexCount));
        const size_t encodedSize = meshopt_encodeIndexBuffer(
            encoded.data(),
            encoded.size(),
            indices,
            count);
        EXPECT_GT(encodedSize, 0u);
        encoded.resize(encodedSize);
        EXPECT_EQ(meshopt_decodeIndexVersion(encoded.data(), encoded.size()), 1);
        return encoded;
    };

    const std::array<std::vector<uint8_t>, 4> encodedViews{
        encodeAttributes(kPositions.data(), 3, sizeof(uint16_t) * 4u),
        encodeAttributes(normals.data(), 3, sizeof(int8_t) * 4u),
        encodeAttributes(kTexcoords.data(), 3, sizeof(uint16_t) * 2u),
        encodeTriangles(kIndices.data(), kIndices.size(), 3),
    };
    std::array<size_t, 4> encodedOffsets{};
    std::vector<uint8_t> binary;
    for (size_t viewIndex = 0; viewIndex < encodedViews.size(); ++viewIndex) {
        encodedOffsets[viewIndex] = binary.size();
        binary.insert(binary.end(), encodedViews[viewIndex].begin(), encodedViews[viewIndex].end());
        binary.resize((binary.size() + 3u) & ~size_t{3});
    }

    const std::filesystem::path binaryPath = directory / "meshopt_compressed.bin";
    std::ofstream binaryFile(binaryPath, std::ios::binary);
    binaryFile.write(
        reinterpret_cast<const char*>(binary.data()),
        static_cast<std::streamsize>(binary.size()));

    constexpr std::array<size_t, 4> kDecodedByteSizes{
        sizeof(kPositions),
        sizeof(normals),
        sizeof(kTexcoords),
        sizeof(uint16_t) * kIndices.size(),
    };
    constexpr std::array<size_t, 4> kStrides{
        sizeof(uint16_t) * 4u,
        sizeof(int8_t) * 4u,
        sizeof(uint16_t) * 2u,
        sizeof(uint16_t),
    };
    std::array<size_t, 4> fallbackOffsets{};
    for (size_t viewIndex = 1; viewIndex < fallbackOffsets.size(); ++viewIndex) {
        fallbackOffsets[viewIndex] =
            fallbackOffsets[viewIndex - 1] + kDecodedByteSizes[viewIndex - 1];
    }
    const size_t decodedBufferSize =
        fallbackOffsets.back() + kDecodedByteSizes.back();

    const std::filesystem::path gltfPath = directory / "meshopt_compressed.gltf";
    std::ostringstream gltf;
    gltf << R"json({
  "asset": { "version": "2.0" },
  "extensionsUsed": ["EXT_meshopt_compression", "KHR_mesh_quantization"],
  "extensionsRequired": ["EXT_meshopt_compression", "KHR_mesh_quantization"],
  "buffers": [
    { "uri": "meshopt_compressed.bin", "byteLength": )json"
         << binary.size() << R"json( },
    { "byteLength": )json" << decodedBufferSize << R"json( }
  ],
  "bufferViews": [
)json";
    constexpr std::array<const char*, 4> kModes{
        "ATTRIBUTES",
        "ATTRIBUTES",
        "ATTRIBUTES",
        "TRIANGLES",
    };
    constexpr std::array<const char*, 4> kFilters{
        "NONE",
        "OCTAHEDRAL",
        "NONE",
        "NONE",
    };
    for (size_t viewIndex = 0; viewIndex < encodedViews.size(); ++viewIndex) {
        gltf << R"json(    { "buffer": 1, "byteOffset": )json"
             << fallbackOffsets[viewIndex] << R"json(, "byteLength": )json"
             << kDecodedByteSizes[viewIndex];
        if (viewIndex != 3) {
            gltf << R"json(, "byteStride": )json" << kStrides[viewIndex];
        }
        const size_t compressionStride = viewIndex == 0
            ? positionCompressionStride
            : kStrides[viewIndex];
        gltf << R"json(, "target": )json" << (viewIndex == 3 ? 34963 : 34962)
             << R"json(, "extensions": { "EXT_meshopt_compression": {
      "buffer": 0, "byteOffset": )json"
             << encodedOffsets[viewIndex] << R"json(, "byteLength": )json"
             << encodedViews[viewIndex].size() << R"json(, "byteStride": )json"
             << compressionStride << R"json(, "count": 3, "mode": ")json"
             << kModes[viewIndex] << R"json(", "filter": ")json"
             << kFilters[viewIndex] << R"json("
    } } })json";
        if (viewIndex + 1 != encodedViews.size()) {
            gltf << ',';
        }
        gltf << '\n';
    }
    gltf << R"json(  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5123, "normalized": true, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [65535, 65535, 0] },
    { "bufferView": 1, "componentType": 5120, "normalized": true, "count": 3, "type": "VEC3" },
    { "bufferView": 2, "componentType": 5123, "normalized": true, "count": 3, "type": "VEC2" },
    { "bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR" }
  ],
  "meshes": [
)json";
    meshCount = std::max(meshCount, 1u);
    for (uint32_t meshIndex = 0; meshIndex < meshCount; ++meshIndex) {
        if (meshIndex != 0) {
            gltf << ",\n";
        }
        gltf << R"json(    { "name": "Meshopt Triangle )json" << meshIndex << R"json(", "primitives": [
      { "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }, "indices": 3, "mode": 4 }
    ] })json";
    }
    gltf << R"json(
  ],
  "nodes": [
)json";
    for (uint32_t meshIndex = 0; meshIndex < meshCount; ++meshIndex) {
        if (meshIndex != 0) {
            gltf << ",\n";
        }
        gltf << R"json(    { "name": "Meshopt Triangle )json" << meshIndex
             << R"json(", "mesh": )json" << meshIndex << " }";
    }
    gltf << R"json(
  ],
  "scenes": [ { "name": "Meshopt Scene", "nodes": [)json";
    for (uint32_t meshIndex = 0; meshIndex < meshCount; ++meshIndex) {
        if (meshIndex != 0) {
            gltf << ", ";
        }
        gltf << meshIndex;
    }
    gltf << R"json(] } ],
  "scene": 0
})json";
    writeTextFile(gltfPath, gltf.str());
    return gltfPath;
}

std::filesystem::path writeMeshletLodGridScene(
    const std::filesystem::path& directory,
    uint32_t meshCount = 1,
    bool percentEncodedBufferUri = false,
    uint32_t gridCells = 32)
{
    const uint32_t gridVertices = (gridCells + 1) * (gridCells + 1);
    const uint32_t gridTriangles = gridCells * gridCells * 2;

    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> texcoords;
    std::vector<uint32_t> indices;
    positions.reserve(static_cast<size_t>(gridVertices) * 3u);
    normals.reserve(static_cast<size_t>(gridVertices) * 3u);
    texcoords.reserve(static_cast<size_t>(gridVertices) * 2u);
    indices.reserve(static_cast<size_t>(gridTriangles) * 3u);

    float3 minBounds(std::numeric_limits<float>::max());
    float3 maxBounds(-std::numeric_limits<float>::max());
    for (uint32_t y = 0; y <= gridCells; ++y) {
        for (uint32_t x = 0; x <= gridCells; ++x) {
            const float fx = static_cast<float>(x);
            const float fy = static_cast<float>(y);
            const float fz = std::sin(fx * 0.35f) * std::cos(fy * 0.27f) * 0.08f;
            positions.insert(positions.end(), {fx, fy, fz});
            normals.insert(normals.end(), {0.0f, 0.0f, 1.0f});
            texcoords.insert(
                texcoords.end(),
                {fx / static_cast<float>(gridCells), fy / static_cast<float>(gridCells)});
            minBounds.x = std::min(minBounds.x, fx);
            minBounds.y = std::min(minBounds.y, fy);
            minBounds.z = std::min(minBounds.z, fz);
            maxBounds.x = std::max(maxBounds.x, fx);
            maxBounds.y = std::max(maxBounds.y, fy);
            maxBounds.z = std::max(maxBounds.z, fz);
        }
    }

    const auto vertexIndex = [=](uint32_t x, uint32_t y) {
        return y * (gridCells + 1) + x;
    };
    for (uint32_t y = 0; y < gridCells; ++y) {
        for (uint32_t x = 0; x < gridCells; ++x) {
            const uint32_t i0 = vertexIndex(x, y);
            const uint32_t i1 = vertexIndex(x + 1, y);
            const uint32_t i2 = vertexIndex(x, y + 1);
            const uint32_t i3 = vertexIndex(x + 1, y + 1);
            indices.insert(indices.end(), {i0, i1, i2, i2, i1, i3});
        }
    }

    const std::filesystem::path binaryPath = directory /
        (percentEncodedBufferUri ? "meshlet lod grid.bin" : "meshlet_lod_grid.bin");
    std::ofstream binary(binaryPath, std::ios::binary);
    binary.write(
        reinterpret_cast<const char*>(positions.data()),
        static_cast<std::streamsize>(positions.size() * sizeof(float)));
    binary.write(
        reinterpret_cast<const char*>(normals.data()),
        static_cast<std::streamsize>(normals.size() * sizeof(float)));
    binary.write(
        reinterpret_cast<const char*>(texcoords.data()),
        static_cast<std::streamsize>(texcoords.size() * sizeof(float)));
    binary.write(
        reinterpret_cast<const char*>(indices.data()),
        static_cast<std::streamsize>(indices.size() * sizeof(uint32_t)));

    const size_t positionBytes = positions.size() * sizeof(float);
    const size_t normalBytes = normals.size() * sizeof(float);
    const size_t texcoordBytes = texcoords.size() * sizeof(float);
    const size_t indexBytes = indices.size() * sizeof(uint32_t);
    const std::filesystem::path gltfPath = directory / "meshlet_lod_grid.gltf";
    std::ostringstream gltf;
    gltf << R"json({
  "asset": { "version": "2.0" },
  "buffers": [
    { "uri": ")json"
         << (percentEncodedBufferUri ? "meshlet%20lod%20grid.bin" : "meshlet_lod_grid.bin")
         << R"json(", "byteLength": )json"
         << (positionBytes + normalBytes + texcoordBytes + indexBytes) << R"json( }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": )json"
         << positionBytes << R"json(, "target": 34962 },
    { "buffer": 0, "byteOffset": )json"
         << positionBytes << R"json(, "byteLength": )json" << normalBytes << R"json(, "target": 34962 },
    { "buffer": 0, "byteOffset": )json"
         << (positionBytes + normalBytes) << R"json(, "byteLength": )json" << texcoordBytes << R"json(, "target": 34962 },
    { "buffer": 0, "byteOffset": )json"
         << (positionBytes + normalBytes + texcoordBytes) << R"json(, "byteLength": )json" << indexBytes << R"json(, "target": 34963 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": )json"
         << gridVertices << R"json(, "type": "VEC3", "min": [)json"
         << minBounds.x << ", " << minBounds.y << ", " << minBounds.z << R"json(], "max": [)json"
         << maxBounds.x << ", " << maxBounds.y << ", " << maxBounds.z << R"json(] },
    { "bufferView": 1, "componentType": 5126, "count": )json"
         << gridVertices << R"json(, "type": "VEC3" },
    { "bufferView": 2, "componentType": 5126, "count": )json"
         << gridVertices << R"json(, "type": "VEC2" },
    { "bufferView": 3, "componentType": 5125, "count": )json"
         << indices.size() << R"json(, "type": "SCALAR" }
  ],
)json";
    meshCount = std::max(meshCount, 1u);
    gltf << R"json(  "meshes": [
)json";
    for (uint32_t meshIndex = 0; meshIndex < meshCount; ++meshIndex) {
        if (meshIndex != 0) {
            gltf << ",\n";
        }
        gltf << R"json(    { "name": "Meshlet LOD Grid )json" << meshIndex << R"json(", "primitives": [
      { "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }, "indices": 3, "mode": 4 }
    ] })json";
    }
    gltf << R"json(
  ],
  "nodes": [
)json";
    for (uint32_t meshIndex = 0; meshIndex < meshCount; ++meshIndex) {
        if (meshIndex != 0) {
            gltf << ",\n";
        }
        gltf << R"json(    { "name": "Grid )json" << meshIndex << R"json(", "mesh": )json" << meshIndex;
        if (meshIndex != 0) {
            gltf << R"json(, "translation": [)json" << (static_cast<float>(meshIndex) * 40.0f) << R"json(, 0.0, 0.0])json";
        }
        gltf << " }";
    }
    gltf << R"json(
  ],
  "scenes": [ { "name": "Grid Scene", "nodes": [)json";
    for (uint32_t meshIndex = 0; meshIndex < meshCount; ++meshIndex) {
        if (meshIndex != 0) {
            gltf << ", ";
        }
        gltf << meshIndex;
    }
    gltf << R"json(] } ],
  "scene": 0
})json";
    writeTextFile(gltfPath, gltf.str());
    return gltfPath;
}

void writeUint32(std::ofstream& file, uint32_t value)
{
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

std::filesystem::path prepareOutputDirectory()
{
    const std::filesystem::path outputDirectory = std::filesystem::current_path() / "scene-test-output";
    std::filesystem::create_directories(outputDirectory);
    return outputDirectory;
}

std::filesystem::path writeFullScene(const std::filesystem::path& directory)
{
    writeSceneBinary(directory / "scene.bin");
    const std::filesystem::path gltfPath = directory / "scene.gltf";
    writeTextFile(gltfPath, R"json(
{
  "asset": { "version": "2.0" },
  "scene": 0,
  "extensionsUsed": ["KHR_lights_punctual", "KHR_materials_diffuse_transmission"],
  "extensions": {
    "KHR_lights_punctual": {
      "lights": [
        {
          "name": "Key Light",
          "type": "point",
          "color": [1.0, 0.8, 0.6],
          "intensity": 3.0
        }
      ]
    }
  },
  "buffers": [
    { "uri": "scene.bin", "byteLength": 42 }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 6, "target": 34963 }
  ],
  "accessors": [
    {
      "bufferView": 0,
      "componentType": 5126,
      "count": 3,
      "type": "VEC3",
      "min": [0.0, 0.0, 0.0],
      "max": [1.0, 1.0, 0.0]
    },
    {
      "bufferView": 1,
      "componentType": 5123,
      "count": 3,
      "type": "SCALAR"
    }
  ],
  "materials": [
    { "name": "Test Material" },
    {
      "name": "Tinted Material",
      "pbrMetallicRoughness": {
        "baseColorFactor": [0.25, 0.5, 0.75, 0.8],
        "metallicFactor": 0.35,
        "roughnessFactor": 0.6
      },
      "emissiveFactor": [0.05, 0.1, 0.2],
      "doubleSided": true,
      "extensions": {
        "KHR_materials_diffuse_transmission": {
          "diffuseTransmissionFactor": 0.45,
          "diffuseTransmissionColor": [0.4, 0.9, 0.55]
        }
      }
    }
  ],
  "meshes": [
    {
      "name": "Triangle Mesh",
      "primitives": [
        {
          "attributes": { "POSITION": 0 },
          "indices": 1,
          "material": 0,
          "mode": 4
        }
      ]
    }
  ],
  "cameras": [
    {
      "name": "Main Camera",
      "type": "perspective",
      "perspective": {
        "aspectRatio": 1.7777778,
        "yfov": 0.75,
        "znear": 0.1,
        "zfar": 100.0
      }
    },
    {
      "name": "Ortho Camera",
      "type": "orthographic",
      "orthographic": {
        "xmag": 4.0,
        "ymag": 3.0,
        "znear": 0.01,
        "zfar": 50.0
      }
    }
  ],
  "nodes": [
    {
      "name": "Root",
      "translation": [1.0, 2.0, 3.0],
      "children": [1, 2, 3, 4]
    },
    {
      "name": "Mesh Node",
      "matrix": [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        4.0, 0.0, 0.0, 1.0
      ],
      "mesh": 0
    },
    {
      "name": "Perspective Node",
      "translation": [0.0, 0.0, 10.0],
      "camera": 0
    },
    {
      "name": "Orthographic Node",
      "translation": [2.0, 0.0, 0.0],
      "camera": 1
    },
    {
      "name": "Light Node",
      "extensions": {
        "KHR_lights_punctual": {
          "light": 0
        }
      }
    }
  ],
  "scenes": [
    { "name": "Default Scene", "nodes": [0] }
  ]
}
)json");
    return gltfPath;
}

std::filesystem::path writeEditablePropertiesScene(const std::filesystem::path& directory)
{
    const std::filesystem::path gltfPath = directory / "editable_properties.gltf";
    writeTextFile(gltfPath, R"json(
{
  "asset": { "version": "2.0" },
  "scene": 0,
  "extensionsUsed": ["KHR_lights_punctual"],
  "extensions": {
    "KHR_lights_punctual": {
      "lights": [
        {
          "name": "Editable Spot Light",
          "type": "spot",
          "color": [1.0, 0.8, 0.6],
          "intensity": 3.0,
          "range": 12.0,
          "spot": {
            "innerConeAngle": 0.1,
            "outerConeAngle": 0.5
          }
        }
      ]
    }
  },
  "cameras": [
    {
      "name": "Editable Perspective Camera",
      "type": "perspective",
      "perspective": {
        "aspectRatio": 1.7777778,
        "yfov": 0.75,
        "znear": 0.1,
        "zfar": 100.0
      }
    },
    {
      "name": "Editable Orthographic Camera",
      "type": "orthographic",
      "orthographic": {
        "xmag": 4.0,
        "ymag": 3.0,
        "znear": 0.01,
        "zfar": 50.0
      }
    }
  ],
  "nodes": [
    { "name": "Perspective Properties Node", "camera": 0 },
    { "name": "Orthographic Properties Node", "camera": 1 },
    {
      "name": "Spot Light Properties Node",
      "extensions": {
        "KHR_lights_punctual": { "light": 0 }
      }
    }
  ],
  "scenes": [
    { "name": "Editable Properties Scene", "nodes": [0, 1, 2] }
  ]
}
)json");
    return gltfPath;
}

std::filesystem::path writeNativePunctualScene(const std::filesystem::path& directory)
{
    std::filesystem::create_directories(directory);
    const auto path = directory / "native_lights.gltf";
    writeTextFile(path, R"json(
{
  "asset": { "version": "2.0" },
  "scene": 0,
  "extensionsUsed": ["KHR_lights_punctual"],
  "extensions": {
    "KHR_lights_punctual": {
      "lights": [
        { "name": "Imported Fill", "type": "point", "color": [1, 0.8, 0.6], "intensity": 12 },
        { "name": "Shared Point", "type": "point", "color": [0.2, 0.4, 0.8], "intensity": 100, "range": 7 },
        { "name": "Imported Spot", "type": "spot", "color": [0.7, 0.5, 0.3], "intensity": 40, "range": 9,
          "spot": { "innerConeAngle": 0.1, "outerConeAngle": 0.6 } },
        { "name": "Unused Definition", "type": "point", "intensity": 999 }
      ]
    }
  },
  "nodes": [
    { "name": "Imported Root", "matrix": [0, 0, -2, 0, 0, 3, 0, 0, 4, 0, 0, 0, 10, 20, 30, 1],
      "children": [1, 2, 3, 4] },
    { "name": "Sun Node", "translation": [1, 0, 0], "extensions": { "KHR_lights_punctual": { "light": 0 } } },
    { "name": "Point Node A", "translation": [0, 1, 0], "extensions": { "KHR_lights_punctual": { "light": 1 } } },
    { "name": "Spot Node", "translation": [0, 0, 1], "extensions": { "KHR_lights_punctual": { "light": 2 } } },
    { "name": "Point Node B", "translation": [-1, 0, 0], "extensions": { "KHR_lights_punctual": { "light": 1 } } }
  ],
  "scenes": [{ "nodes": [0] }]
}
)json");
    return path;
}

const metallic::scene::PunctualLight* findImportedLight(
    const metallic::scene::LightingSettings& settings, std::string_view sourceId, int32_t nodeIndex)
{
    const auto found = std::ranges::find_if(settings.lights, [&](const auto& light) {
        return light.imported.has_value() && light.imported->sourceId == sourceId &&
            light.imported->sourceNodeIndex == nodeIndex;
    });
    return found != settings.lights.end() ? &*found : nullptr;
}

std::filesystem::path writeGeneratedTangentScene(const std::filesystem::path& directory)
{
    writeGeneratedTangentSceneBinary(directory / "generated_tangent.bin");
    const std::filesystem::path gltfPath = directory / "generated_tangent.gltf";
    writeTextFile(gltfPath, R"json(
{
  "asset": { "version": "2.0" },
  "scene": 0,
  "buffers": [
    { "uri": "generated_tangent.bin", "byteLength": 102 }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 72, "byteLength": 24, "target": 34962 },
    { "buffer": 0, "byteOffset": 96, "byteLength": 6, "target": 34963 }
  ],
  "accessors": [
    {
      "bufferView": 0,
      "componentType": 5126,
      "count": 3,
      "type": "VEC3",
      "min": [0.0, 0.0, 0.0],
      "max": [1.0, 1.0, 0.0]
    },
    {
      "bufferView": 1,
      "componentType": 5126,
      "count": 3,
      "type": "VEC3"
    },
    {
      "bufferView": 2,
      "componentType": 5126,
      "count": 3,
      "type": "VEC2"
    },
    {
      "bufferView": 3,
      "componentType": 5123,
      "count": 3,
      "type": "SCALAR"
    }
  ],
  "meshes": [
    {
      "name": "Generated Tangent Mesh",
      "primitives": [
        {
          "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
          "indices": 3,
          "mode": 4
        }
      ]
    }
  ],
  "nodes": [
    { "name": "Mesh Node", "mesh": 0 }
  ],
  "scenes": [
    { "name": "Generated Tangent Scene", "nodes": [0] }
  ]
}
)json");
    return gltfPath;
}

std::filesystem::path writeJsonGlbScene(const std::filesystem::path& directory, std::string json)
{
    while ((json.size() % 4) != 0) {
        json.push_back(' ');
    }

    const std::filesystem::path glbPath = directory / "minimal.glb";
    std::ofstream file(glbPath, std::ios::binary);

    constexpr uint32_t kGlbMagic = 0x46546C67;
    constexpr uint32_t kGlbVersion = 2;
    constexpr uint32_t kJsonChunkType = 0x4E4F534A;
    const uint32_t jsonByteLength = static_cast<uint32_t>(json.size());
    const uint32_t glbLength = 12 + 8 + jsonByteLength;

    writeUint32(file, kGlbMagic);
    writeUint32(file, kGlbVersion);
    writeUint32(file, glbLength);
    writeUint32(file, jsonByteLength);
    writeUint32(file, kJsonChunkType);
    file.write(json.data(), json.size());
    return glbPath;
}

std::filesystem::path writeFallbackScene(const std::filesystem::path& directory)
{
    writeSceneBinary(directory / "fallback.bin");
    const std::filesystem::path gltfPath = directory / "fallback.gltf";
    writeTextFile(gltfPath, R"json(
{
  "asset": { "version": "2.0" },
  "buffers": [
    { "uri": "fallback.bin", "byteLength": 42 }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
    { "buffer": 0, "byteOffset": 36, "byteLength": 6, "target": 34963 }
  ],
  "accessors": [
    {
      "bufferView": 0,
      "componentType": 5126,
      "count": 3,
      "type": "VEC3",
      "min": [0.0, 0.0, 0.0],
      "max": [1.0, 1.0, 0.0]
    },
    {
      "bufferView": 1,
      "componentType": 5123,
      "count": 3,
      "type": "SCALAR"
    }
  ],
  "meshes": [
    {
      "name": "Fallback Mesh",
      "primitives": [
        {
          "attributes": { "POSITION": 0 },
          "indices": 1,
          "mode": 4
        }
      ]
    }
  ],
  "nodes": [
    { "name": "Fallback Mesh Node", "mesh": 0 }
  ],
  "scenes": [
    { "name": "Implicit Default Scene", "nodes": [0] }
  ]
}
)json");
    return gltfPath;
}

std::filesystem::path writeUnsupportedRequiredExtensionScene(
    const std::filesystem::path& directory,
    const std::string& extension)
{
    const std::filesystem::path gltfPath = directory / "unsupported_required.gltf";
    writeTextFile(
        gltfPath,
        std::string(R"json(
{
  "asset": { "version": "2.0" },
  "scene": 0,
  "extensionsRequired": [")json") + extension + R"json("],
  "extensionsUsed": [")json" + extension + R"json("],
  "nodes": [
    { "name": "Node" }
  ],
  "scenes": [
    { "name": "Scene", "nodes": [0] }
  ]
}
)json");
    return gltfPath;
}

std::filesystem::path writeMaterialFeatureScene(const std::filesystem::path& directory)
{
    const std::filesystem::path gltfPath = directory / "materials.gltf";
    writeTextFile(gltfPath, R"json(
{
  "asset": { "version": "2.0" },
  "scene": 0,
  "extensionsRequired": [
    "KHR_materials_emissive_strength"
  ],
  "extensionsUsed": [
    "KHR_texture_transform",
    "KHR_materials_emissive_strength",
    "KHR_materials_transmission",
    "KHR_materials_ior",
    "KHR_materials_volume",
    "KHR_materials_diffuse_transmission"
  ],
  "samplers": [
    { "magFilter": 9729, "minFilter": 9729 },
    { "magFilter": 9728, "minFilter": 9728 }
  ],
  "images": [
    { "name": "Base Color Image", "uri": "base_color.png" },
    { "name": "Metallic Roughness Image", "uri": "metallic_roughness.png" },
    { "name": "Normal Image", "uri": "normal.png" },
    { "name": "Occlusion Image", "uri": "occlusion.png" },
    { "name": "Emissive Image", "uri": "emissive.png" },
    { "name": "Transmission Image", "uri": "transmission.png" },
    { "name": "Thickness Image", "uri": "thickness.png" },
    { "name": "Diffuse Transmission Image", "uri": "diffuse_transmission.png" },
    { "name": "Diffuse Transmission Color Image", "uri": "diffuse_transmission_color.png" }
  ],
  "textures": [
    { "name": "Base Color Texture", "sampler": 0, "source": 0 },
    { "name": "Metallic Roughness Texture", "sampler": 0, "source": 1 },
    { "name": "Normal Texture", "sampler": 1, "source": 2 },
    { "name": "Occlusion Texture", "sampler": 1, "source": 3 },
    { "name": "Emissive Texture", "sampler": 0, "source": 4 },
    { "name": "Transmission Texture", "sampler": 0, "source": 5 },
    { "name": "Thickness Texture", "sampler": 1, "source": 6 },
    { "name": "Diffuse Transmission Texture", "sampler": 0, "source": 7 },
    { "name": "Diffuse Transmission Color Texture", "sampler": 1, "source": 8 }
  ],
  "materials": [
    {
      "name": "Default Material"
    },
    {
      "name": "Full Material",
      "pbrMetallicRoughness": {
        "baseColorFactor": [0.2, 0.3, 0.4, 0.5],
        "metallicFactor": 0.25,
        "roughnessFactor": 0.75,
        "baseColorTexture": {
          "index": 0,
          "texCoord": 1,
          "extensions": {
            "KHR_texture_transform": {
              "offset": [0.1, 0.2],
              "scale": [2.0, 3.0],
              "rotation": 1.5707963267948966,
              "texCoord": 2
            }
          }
        },
        "metallicRoughnessTexture": { "index": 1, "texCoord": 0 }
      },
      "normalTexture": {
        "index": 2,
        "texCoord": 0,
        "scale": 0.42,
        "extensions": {
          "KHR_texture_transform": {
            "offset": [0.05, 0.15],
            "scale": [0.5, 0.25]
          }
        }
      },
      "occlusionTexture": {
        "index": 3,
        "texCoord": 1,
        "strength": 0.66,
        "extensions": {
          "KHR_texture_transform": {
            "offset": [0.3, 0.4],
            "scale": [1.25, 0.75],
            "texCoord": 3
          }
        }
      },
      "emissiveTexture": { "index": 4, "texCoord": 0 },
      "emissiveFactor": [0.1, 0.2, 0.3],
      "alphaMode": "MASK",
      "alphaCutoff": 0.37,
      "doubleSided": true,
      "extensions": {
        "KHR_materials_emissive_strength": { "emissiveStrength": 4.0 },
        "KHR_materials_transmission": {
          "transmissionFactor": 0.8,
          "transmissionTexture": {
            "index": 5,
            "texCoord": 1,
            "extensions": {
              "KHR_texture_transform": {
                "offset": [0.25, 0.75],
                "scale": [0.5, 0.25],
                "texCoord": 0
              }
            }
          }
        },
        "KHR_materials_ior": { "ior": 2.2 },
        "KHR_materials_volume": {
          "thicknessFactor": 0.6,
          "attenuationDistance": 12.5,
          "attenuationColor": [0.7, 0.8, 0.9],
          "thicknessTexture": { "index": 6, "texCoord": 0 }
        },
        "KHR_materials_diffuse_transmission": {
          "diffuseTransmissionFactor": 0.55,
          "diffuseTransmissionColor": [0.4, 0.5, 0.6],
          "diffuseTransmissionTexture": { "index": 7, "texCoord": 0 },
          "diffuseTransmissionColorTexture": { "index": 8, "texCoord": 1 }
        }
      }
    },
    {
      "name": "Low Clamp Material",
      "extensions": {
        "KHR_materials_transmission": { "transmissionFactor": -0.5 },
        "KHR_materials_ior": { "ior": 0.5 },
        "KHR_materials_volume": {
          "thicknessFactor": -1.0,
          "attenuationDistance": -2.0
        },
        "KHR_materials_diffuse_transmission": {
          "diffuseTransmissionFactor": -0.25
        }
      }
    },
    {
      "name": "High Clamp Material",
      "extensions": {
        "KHR_materials_transmission": { "transmissionFactor": 1.5 },
        "KHR_materials_ior": { "ior": 4.5 },
        "KHR_materials_diffuse_transmission": {
          "diffuseTransmissionFactor": 1.25
        }
      }
    }
  ],
  "nodes": [
    { "name": "Material Test Node" }
  ],
  "scenes": [
    { "name": "Material Test Scene", "nodes": [0] }
  ]
}
)json");
    return gltfPath;
}

std::filesystem::path writeUsdFeatureScene(const std::filesystem::path& directory)
{
    const std::filesystem::path usdPath = directory / "features.usda";
    writeRgbTestImage(directory / "metallic.png", {32, 0, 0});
    writeRgbTestImage(directory / "roughness.png", {192, 0, 0});
    writeTextFile(usdPath, R"usda(#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 0.01
    upAxis = "Z"
)

def Xform "World"
{
    double3 xformOp:translate = (100, 200, 300)
    uniform token[] xformOpOrder = ["xformOp:translate"]

    def Mesh "Panel" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (
            interpolation = "vertex"
        )
        point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (
            interpolation = "vertex"
        )
        rel material:binding = </World/Looks/Red>

        def GeomSubset "BlueFace" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [1]
            rel material:binding = </World/Looks/Blue>
        }
    }

    def Camera "Camera"
    {
        float2 clippingRange = (1, 10000)
        float focalLength = 50
        float horizontalAperture = 20
        token projection = "perspective"
        float verticalAperture = 10
        double3 xformOp:translate = (0, -500, 200)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Scope "Looks"
    {
        def Material "Red"
        {
            token outputs:surface.connect = </World/Looks/Red/Preview.outputs:surface>

            def Shader "Preview"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.8, 0.1, 0.05)
                float inputs:metallic.connect = </World/Looks/Red/MetallicGraph.outputs:rgb>
                float inputs:opacity = 0.75
                float inputs:roughness.connect = </World/Looks/Red/RoughnessGraph.outputs:rgb>
                token outputs:surface
            }

            def NodeGraph "MetallicGraph" (
                prepend references = </World/Looks/Red/MetallicGraphSource>
            )
            {
            }

            def NodeGraph "MetallicGraphSource"
            {
                float3 outputs:rgb.connect = </World/Looks/Red/Metallic.outputs:rgb>
            }

            def NodeGraph "RoughnessGraph" (
                prepend references = </World/Looks/Red/RoughnessGraphSource>
            )
            {
            }

            def NodeGraph "RoughnessGraphSource"
            {
                float3 outputs:rgb.connect = </World/Looks/Red/Roughness.outputs:rgb>
            }

            def Shader "Metallic"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @metallic.png@
                token inputs:sourceColorSpace = "raw"
                float2 inputs:st.connect = </World/Looks/Red/PrimvarReader_st.outputs:result>
                float3 outputs:rgb
            }

            def Shader "Roughness"
            {
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @roughness.png@
                token inputs:sourceColorSpace = "raw"
                float2 inputs:st.connect = </World/Looks/Red/PrimvarReader_st.outputs:result>
                float3 outputs:rgb
            }

            def Shader "PrimvarReader_st"
            {
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }
        }

        def Material "Blue"
        {
            token outputs:surface.connect = </World/Looks/Blue/Preview.outputs:surface>

            def Shader "Preview"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.05, 0.1, 0.8)
                float inputs:metallic = 0
                float inputs:roughness = 0.6
                token outputs:surface
            }
        }
    }
}
)usda");
    return usdPath;
}

void testUsdFeatureScene(const std::filesystem::path& directory)
{
    metallic::scene::Scene scene;
    const std::filesystem::path usdPath = writeUsdFeatureScene(directory);
    ASSERT_TRUE(scene.load(usdPath))
        << scene.lastLoadResult().error << "\n" << scene.lastLoadResult().warning;

    EXPECT_TRUE(scene.valid());
    EXPECT_EQ(scene.sceneIndex(), 0);
    EXPECT_EQ(scene.assetInfo().version, "USD 1.0");
    EXPECT_EQ(scene.assetInfo().generator, "OpenUSD 26.08");
    ASSERT_EQ(scene.sources().size(), 1u);
    EXPECT_EQ(scene.sources().front().path, usdPath);
    ASSERT_EQ(scene.rootNodeIndices().size(), 1u);

    const metallic::scene::SceneStats& stats = scene.stats();
    EXPECT_EQ(stats.meshCount, 1u);
    EXPECT_EQ(stats.materialCount, 2u);
    EXPECT_EQ(stats.primitiveCount, 2u);
    EXPECT_EQ(stats.renderNodeCount, 2u);
    EXPECT_EQ(stats.triangleCount, 2u);

    ASSERT_EQ(scene.renderPrimitives().size(), 2u);
    std::vector<int32_t> materialIndices;
    for (const metallic::scene::RenderPrimitive& primitive : scene.renderPrimitives()) {
        EXPECT_EQ(primitive.mode, 4);
        EXPECT_EQ(primitive.triangleCount, 1u);
        EXPECT_EQ(primitive.indexCount, 3u);
        EXPECT_TRUE(primitive.hasAuthoredNormals);
        EXPECT_EQ(primitive.normals.size(), primitive.positions.size());
        EXPECT_EQ(primitive.texcoords0.size(), primitive.positions.size());
        EXPECT_EQ(primitive.tangents.size(), primitive.positions.size());
        materialIndices.push_back(primitive.materialIndex);
    }
    std::sort(materialIndices.begin(), materialIndices.end());
    EXPECT_EQ(materialIndices, (std::vector<int32_t>{0, 1}));

    ASSERT_TRUE(scene.bounds().valid);
    expectVec3(scene.bounds().min, float3(1.0f, 3.0f, -3.0f), "USD stage bounds min");
    expectVec3(scene.bounds().max, float3(2.0f, 3.0f, -2.0f), "USD stage bounds max");

    ASSERT_EQ(scene.cameras().size(), 1u);
    const metallic::scene::RenderCamera& camera = scene.cameras().front();
    EXPECT_FALSE(camera.fallback);
    EXPECT_EQ(camera.type, metallic::scene::CameraType::Perspective);
    EXPECT_NEAR(camera.aspectRatio, 2.0, 0.000001);
    EXPECT_NEAR(camera.znear, 0.01, 0.000001);
    EXPECT_NEAR(camera.zfar, 100.0, 0.000001);
    expectVec3(camera.eye, float3(1.0f, 5.0f, 3.0f), "USD camera eye");

    ASSERT_EQ(scene.materials().size(), 2u);
    const auto red = std::find_if(
        scene.materials().begin(),
        scene.materials().end(),
        [](const metallic::scene::RenderMaterial& material) { return material.name == "Red"; });
    ASSERT_NE(red, scene.materials().end());
    for (const auto& material : scene.materials()) {
        EXPECT_EQ(material.baseColorTexture.colorMetadata, metallic::render::ksRGBColorTexture);
        EXPECT_EQ(material.emissiveTexture.colorMetadata, metallic::render::ksRGBColorTexture);
        EXPECT_EQ(material.metallicRoughnessTexture.colorMetadata.semantic, metallic::render::TextureSemantic::Data);
        EXPECT_EQ(material.normalTexture.colorMetadata.semantic, metallic::render::TextureSemantic::Data);
        EXPECT_EQ(material.occlusionTexture.colorMetadata.semantic, metallic::render::TextureSemantic::Data);
    }
    expectVec4(red->baseColorFactor, float4(0.8f, 0.1f, 0.05f, 0.75f), "USD red material");
    EXPECT_EQ(red->alphaMode, "BLEND");
    ASSERT_GE(red->metallicRoughnessTexture.textureIndex, 0);
    ASSERT_LT(
        static_cast<size_t>(red->metallicRoughnessTexture.textureIndex),
        scene.textures().size());
    const int32_t imageIndex = scene.textures()[
        static_cast<size_t>(red->metallicRoughnessTexture.textureIndex)].imageIndex;
    ASSERT_GE(imageIndex, 0);
    ASSERT_LT(static_cast<size_t>(imageIndex), scene.images().size());
    const metallic::scene::RenderImage& packedImage = scene.images()[static_cast<size_t>(imageIndex)];
    ASSERT_TRUE(packedImage.channelComposition.has_value());
    EXPECT_EQ(packedImage.channelComposition->sources.size(), 2u);
    EXPECT_GE(packedImage.channelComposition->sourceIndices[1], 0);
    EXPECT_GE(packedImage.channelComposition->sourceIndices[2], 0);
    EXPECT_EQ(packedImage.channelComposition->sourceChannels[1], 0u);
    EXPECT_EQ(packedImage.channelComposition->sourceChannels[2], 0u);
    for (const metallic::scene::RenderImage::ChannelSource& source :
         packedImage.channelComposition->sources) {
        EXPECT_TRUE(std::filesystem::path(source.uri).is_absolute());
    }
}

void testFullSceneImport(const std::filesystem::path& directory)
{
    metallic::scene::Scene scene;
    const std::filesystem::path gltfPath = writeFullScene(directory);
    expect(scene.load(gltfPath), scene.lastLoadResult().error);

    expect(scene.valid(), "loaded scene should be valid");
    ASSERT_EQ(scene.sources().size(), 1u);
    EXPECT_EQ(scene.sources().front().id, "main");
    EXPECT_EQ(scene.sources().front().path, gltfPath);
    EXPECT_TRUE(scene.sources().front().enabled);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        scene.sources().front().mountMatrix,
        float4x4::Identity()));
    expect(scene.sceneIndex() == 0, "default scene index should be 0");
    expect(scene.sceneName() == "Default Scene", "scene name should come from glTF scene");
    expect(scene.assetInfo().version == "2.0", "asset version should be preserved");
    expect(scene.rootNodeIndices().size() == 1, "scene should expose one root node");
    expect(scene.rootNodeIndices().front() == 0, "root node index should be 0");
    expect(scene.nodes().size() == 5, "scene should load all nodes");
    expect(scene.nodes()[1].parent == 0, "child parent index should be assigned");
    expect(scene.nodes()[0].children.size() == 4, "root children should be preserved");

    const metallic::scene::SceneGraph& sceneGraph = scene.sceneGraph();
    expect(sceneGraph.size() == 5, "scene graph should own one entity per source node");
    expect(sceneGraph.sourceNodeCount() == 5, "scene graph source mapping count");
    expect(sceneGraph.roots().size() == 1, "scene graph active root count");
    const metallic::scene::ConstSceneObject rootObject = scene.objectForNode(0);
    const metallic::scene::ConstSceneObject meshObject = scene.objectForNode(1);
    EXPECT_EQ(scene.objectForSourceNode("main", 0), rootObject);
    EXPECT_EQ(scene.objectForSourceNode("main", 1), meshObject);
    EXPECT_FALSE(scene.objectForSourceNode("unknown", 0));
    expect(static_cast<bool>(rootObject), "root scene object should resolve from its stable node index");
    expect(static_cast<bool>(meshObject), "mesh scene object should resolve from its stable node index");
    expect(rootObject.hasComponent<metallic::scene::RootComponent>(), "root component");
    expect(rootObject.hasComponent<metallic::scene::ActiveSceneComponent>(), "active root component");
    const metallic::scene::SourceNodeComponent& rootSource =
        rootObject.getComponent<metallic::scene::SourceNodeComponent>();
    EXPECT_EQ(rootSource.nodeIndex, 0);
    EXPECT_EQ(rootSource.sourceId, "main");
    EXPECT_EQ(rootSource.sourceNodeIndex, 0);
    expect(
        rootObject.getComponent<metallic::scene::RelationshipComponent>().children.size() == 4,
        "relationship component children");
    expect(meshObject.hasComponent<metallic::scene::MeshComponent>(), "mesh component");
    expect(
        meshObject.getComponent<metallic::scene::MeshComponent>().renderNodeIndices ==
            std::vector<int32_t>{0},
        "mesh component stable render-node mapping");
    expect(
        scene.renderNodes().front().object == meshObject.entity(),
        "render node should retain its source scene object");
    EXPECT_EQ(scene.renderNodeIndexForSource("main", 0), 0);
    EXPECT_EQ(
        scene.renderNodeIndexForSource("main", 1),
        metallic::scene::kInvalidSceneIndex);

    const float3 meshWorldTranslation(
        scene.nodes()[1].worldMatrix.a03,
        scene.nodes()[1].worldMatrix.a13,
        scene.nodes()[1].worldMatrix.a23);
    expectVec3(meshWorldTranslation, float3(5.0f, 2.0f, 3.0f), "mesh node world translation");

    const metallic::scene::SceneStats& stats = scene.stats();
    expect(stats.meshCount == 1, "mesh count");
    expect(stats.materialCount == 2, "material count");
    expect(stats.textureCount == 0, "texture count");
    expect(stats.imageCount == 0, "image count");
    expect(stats.primitiveCount == 1, "primitive count");
    expect(stats.renderNodeCount == 1, "render node count");
    expect(stats.triangleCount == 1, "triangle count");
    expect(stats.meshletClusterCount == 1, "meshlet cluster count");
    expect(stats.meshletVertexReferenceCount == 3, "meshlet vertex reference count");
    expect(stats.meshletTriangleIndexCount == 3, "meshlet triangle index count");
    expect(stats.meshletLodLevelCount == 1, "meshlet lod level count");
    expect(stats.meshletLodGroupCount == 1, "meshlet lod group count");
    expect(stats.meshletLodClusterCount == 1, "meshlet lod cluster count");
    expect(stats.meshletLodVertexReferenceCount == 3, "meshlet lod vertex reference count");
    expect(stats.meshletLodTriangleIndexCount == 3, "meshlet lod triangle index count");

    expect(scene.meshes().size() == 1, "mesh info vector size");
    expect(scene.meshes()[0].name == "Triangle Mesh", "mesh info name");
    expect(scene.meshes()[0].primitiveCount == 1, "mesh info primitive count");

    expect(scene.renderPrimitives().size() == 1, "primitive vector size");
    const metallic::scene::RenderPrimitive& primitive = scene.renderPrimitives().front();
    expect(primitive.vertexCount == 3, "primitive vertex count");
    expect(primitive.indexCount == 3, "primitive index count");
    expect(primitive.materialIndex == 0, "primitive material index");
    expect(primitive.positions.size() == 3, "primitive position data count");
    expect(primitive.indices.size() == 3, "primitive index data count");
    expectVec3(primitive.positions[2], float3(1.0f, 1.0f, 0.0f), "primitive position data");
    expect(primitive.indices[2] == 2, "primitive index data");
    expect(primitive.meshletClusters.size() == 1, "primitive meshlet cluster count");
    expect(primitive.meshletVertices.size() == 3, "primitive meshlet vertex reference count");
    expect(primitive.meshletTriangles.size() == 3, "primitive meshlet triangle index count");
    const metallic::scene::MeshletCluster& meshletCluster = primitive.meshletClusters.front();
    expect(meshletCluster.vertexOffset == 0, "meshlet vertex offset");
    expect(meshletCluster.vertexCount == 3, "meshlet vertex count");
    expect(meshletCluster.triangleOffset == 0, "meshlet triangle offset");
    expect(meshletCluster.triangleCount == 1, "meshlet triangle count");
    expect(meshletCluster.bounds.valid, "meshlet bounds valid");
    expectVec3(meshletCluster.bounds.min, float3(0.0f, 0.0f, 0.0f), "meshlet bounds min");
    expectVec3(meshletCluster.bounds.max, float3(1.0f, 1.0f, 0.0f), "meshlet bounds max");
    expect(meshletCluster.boundingSphereRadius > 0.0f, "meshlet sphere radius");
    for (const uint32_t vertexIndex : primitive.meshletVertices) {
        expect(vertexIndex < primitive.positions.size(), "meshlet vertex reference range");
    }
    for (const uint8_t localVertexIndex : primitive.meshletTriangles) {
        expect(localVertexIndex < meshletCluster.vertexCount, "meshlet triangle local index range");
    }
    expect(primitive.meshletLodLevels.size() == 1, "primitive meshlet lod level count");
    expect(primitive.meshletLodGroups.size() == 1, "primitive meshlet lod group count");
    expect(primitive.meshletLodClusters.size() == 1, "primitive meshlet lod cluster count");
    expect(primitive.meshletLodVertices.size() == 3, "primitive meshlet lod vertex reference count");
    expect(primitive.meshletLodTriangles.size() == 3, "primitive meshlet lod triangle index count");
    const metallic::scene::MeshletLODLevel& meshletLodLevel = primitive.meshletLodLevels.front();
    expect(meshletLodLevel.groupOffset == 0, "meshlet lod level group offset");
    expect(meshletLodLevel.groupCount == 1, "meshlet lod level group count");
    expect(meshletLodLevel.clusterOffset == 0, "meshlet lod level cluster offset");
    expect(meshletLodLevel.clusterCount == 1, "meshlet lod level cluster count");
    const metallic::scene::MeshletLODGroup& meshletLodGroup = primitive.meshletLodGroups.front();
    expect(meshletLodGroup.clusterOffset == 0, "meshlet lod group cluster offset");
    expect(meshletLodGroup.clusterCount == 1, "meshlet lod group cluster count");
    expect(meshletLodGroup.lodLevel == 0, "meshlet lod group level");
    expect(meshletLodGroup.bounds.valid, "meshlet lod group bounds valid");
    const metallic::scene::MeshletCluster& meshletLodCluster = primitive.meshletLodClusters.front();
    expect(meshletLodCluster.lodLevel == 0, "meshlet lod cluster level");
    expect(meshletLodCluster.lodGroupIndex == 0, "meshlet lod cluster group index");
    expect(meshletLodCluster.lodGroupChildIndex == 0, "meshlet lod cluster group child index");
    expect(meshletLodCluster.refinedGroupIndex == metallic::scene::kInvalidSceneIndex, "meshlet lod cluster refined group");
    expect(meshletLodCluster.vertexCount == 3, "meshlet lod cluster vertex count");
    expect(meshletLodCluster.triangleCount == 1, "meshlet lod cluster triangle count");
    for (const uint32_t vertexIndex : primitive.meshletLodVertices) {
        expect(vertexIndex < primitive.positions.size(), "meshlet lod vertex reference range");
    }
    for (const uint8_t localVertexIndex : primitive.meshletLodTriangles) {
        expect(localVertexIndex < meshletLodCluster.vertexCount, "meshlet lod triangle local index range");
    }

    expect(scene.materials().size() == 2, "material vector size");
    expect(scene.materials()[0].name == "Test Material", "default material name");
    expectVec4(
        scene.materials()[0].baseColorFactor,
        float4(1.0f, 1.0f, 1.0f, 1.0f),
        "default baseColorFactor");
    expect(scene.materials()[1].name == "Tinted Material", "tinted material name");
    expectVec4(
        scene.materials()[1].baseColorFactor,
        float4(0.25f, 0.5f, 0.75f, 0.8f),
        "explicit baseColorFactor");
    expect(std::abs(scene.materials()[1].metallicFactor - 0.35f) < 0.0001f, "explicit metallicFactor");
    expect(std::abs(scene.materials()[1].roughnessFactor - 0.6f) < 0.0001f, "explicit roughnessFactor");
    expectVec3(
        scene.materials()[1].emissiveFactor,
        float3(0.05f, 0.1f, 0.2f),
        "explicit emissiveFactor");
    expect(scene.materials()[1].doubleSided, "explicit doubleSided");
    expect(
        std::abs(scene.materials()[1].diffuseTransmissionFactor - 0.45f) < 0.0001f,
        "explicit diffuseTransmissionFactor");
    expectVec3(
        scene.materials()[1].diffuseTransmissionColor,
        float3(0.4f, 0.9f, 0.55f),
        "explicit diffuseTransmissionColor");

    expect(scene.bounds().valid, "bounds should be valid");
    expectVec3(scene.bounds().min, float3(5.0f, 2.0f, 3.0f), "scene bounds min");
    expectVec3(scene.bounds().max, float3(6.0f, 3.0f, 3.0f), "scene bounds max");

    expect(scene.cameras().size() == 2, "camera count");
    const metallic::scene::RenderCamera& perspectiveCamera = scene.cameras()[0];
    expect(
        perspectiveCamera.object == scene.objectForNode(2).entity(),
        "perspective camera object mapping");
    expect(
        perspectiveCamera.type == metallic::scene::CameraType::Perspective,
        "first camera should be perspective");
    expect(nearlyEqual(static_cast<float>(perspectiveCamera.yfov), 0.75f), "perspective yfov");
    expect(nearlyEqual(static_cast<float>(perspectiveCamera.aspectRatio), 1.7777778f), "perspective aspect");
    expectVec3(perspectiveCamera.eye, float3(1.0f, 2.0f, 13.0f), "perspective camera eye");
    expectVec3(perspectiveCamera.center, float3(1.0f, 2.0f, 12.0f), "perspective camera center");

    const metallic::scene::RenderCamera& orthoCamera = scene.cameras()[1];
    expect(
        orthoCamera.object == scene.objectForNode(3).entity(),
        "orthographic camera object mapping");
    expect(
        orthoCamera.type == metallic::scene::CameraType::Orthographic,
        "second camera should be orthographic");
    expect(nearlyEqual(static_cast<float>(orthoCamera.xmag), 4.0f), "orthographic xmag");
    expect(nearlyEqual(static_cast<float>(orthoCamera.ymag), 3.0f), "orthographic ymag");

    expect(scene.lights().size() == 1, "punctual light count");
    expect(scene.lights().front().type == "point", "punctual light type");
    expect(
        scene.lights().front().object == scene.objectForNode(4).entity(),
        "light object mapping");
}

void testCompositeSceneImport(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory = baseDirectory / "composition";
    const std::filesystem::path sourceADirectory = directory / "source_a";
    const std::filesystem::path sourceBDirectory = directory / "source_b";
    std::filesystem::create_directories(sourceADirectory);
    std::filesystem::create_directories(sourceBDirectory);

    const std::filesystem::path sourceAPath = writeFullScene(sourceADirectory);
    const std::filesystem::path sourceBPath = writeFullScene(sourceBDirectory);
    nlohmann::json sourceBJson;
    {
        std::ifstream stream(sourceBPath, std::ios::binary);
        ASSERT_TRUE(stream.good());
        stream >> sourceBJson;
    }
    sourceBJson["scenes"][0]["name"] = "Source B Scene";
    sourceBJson["nodes"][0]["name"] = "Source B Root";
    sourceBJson["nodes"][1]["name"] = "Source B Mesh Node";
    sourceBJson["meshes"][0]["name"] = "Source B Triangle Mesh";
    sourceBJson["materials"][0]["name"] = "Source B Material";
    writeTextFile(sourceBPath, sourceBJson.dump(2));

    float4x4 sourceBMount = float4x4::Identity();
    sourceBMount.SetupByTranslation(float3(20.0f, 0.0f, 0.0f));
    std::vector<metallic::scene::SceneSourceDesc> sources{
        metallic::scene::SceneSourceDesc{
            .id = "source-a",
            .path = sourceAPath,
            .mountMatrix = float4x4::Identity(),
            .enabled = true,
        },
        metallic::scene::SceneSourceDesc{
            .id = "source-b",
            .path = sourceBPath,
            .mountMatrix = sourceBMount,
            .enabled = true,
        },
    };

    metallic::scene::Scene scene;
    const uint64_t lifetimeBeforeCompose = scene.sceneGraph().lifetimeRevision();
    std::string error;
    ASSERT_TRUE(scene.compose(sources, error)) << error;
    EXPECT_TRUE(scene.valid());
    EXPECT_EQ(scene.geometryTransformRevision(), 0u);
    ASSERT_EQ(scene.sources().size(), 2u);
    EXPECT_EQ(scene.sources()[0].id, "source-a");
    EXPECT_EQ(scene.sources()[1].id, "source-b");
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        scene.sources()[1].mountMatrix,
        sourceBMount));
    EXPECT_TRUE(scene.sources()[0].enabled);
    EXPECT_TRUE(scene.sources()[1].enabled);
    EXPECT_NE(scene.sceneGraph().lifetimeRevision(), lifetimeBeforeCompose);

    const metallic::scene::ConstSceneObject sourceARoot =
        scene.objectForSourceNode("source-a", 0);
    const metallic::scene::ConstSceneObject sourceBRoot =
        scene.objectForSourceNode("source-b", 0);
    const metallic::scene::ConstSceneObject sourceAMesh =
        scene.objectForSourceNode("source-a", 1);
    const metallic::scene::ConstSceneObject sourceBMesh =
        scene.objectForSourceNode("source-b", 1);
    ASSERT_TRUE(sourceARoot);
    ASSERT_TRUE(sourceBRoot);
    ASSERT_TRUE(sourceAMesh);
    ASSERT_TRUE(sourceBMesh);
    EXPECT_NE(sourceARoot.entity(), sourceBRoot.entity());
    EXPECT_NE(sourceAMesh.entity(), sourceBMesh.entity());
    const metallic::scene::SourceNodeComponent& sourceARootIdentity =
        sourceARoot.getComponent<metallic::scene::SourceNodeComponent>();
    const metallic::scene::SourceNodeComponent& sourceBRootIdentity =
        sourceBRoot.getComponent<metallic::scene::SourceNodeComponent>();
    EXPECT_EQ(sourceARootIdentity.nodeIndex, 0);
    EXPECT_EQ(sourceARootIdentity.sourceId, "source-a");
    EXPECT_EQ(sourceARootIdentity.sourceNodeIndex, 0);
    EXPECT_EQ(sourceBRootIdentity.nodeIndex, 5);
    EXPECT_EQ(sourceBRootIdentity.sourceId, "source-b");
    EXPECT_EQ(sourceBRootIdentity.sourceNodeIndex, 0);
    EXPECT_EQ(
        sourceARoot.getComponent<metallic::scene::TagComponent>().name,
        "Root");
    EXPECT_EQ(
        sourceBRoot.getComponent<metallic::scene::TagComponent>().name,
        "Source B Root");

    ASSERT_EQ(scene.nodes().size(), 10u);
    ASSERT_EQ(scene.meshes().size(), 2u);
    ASSERT_EQ(scene.renderPrimitives().size(), 2u);
    ASSERT_EQ(scene.renderNodes().size(), 2u);
    ASSERT_EQ(scene.materials().size(), 4u);
    ASSERT_EQ(scene.cameras().size(), 4u);
    ASSERT_EQ(scene.lights().size(), 2u);
    ASSERT_EQ(scene.rootNodeIndices(), std::vector<int32_t>({0, 5}));
    EXPECT_EQ(scene.nodes()[0].name, "Root");
    EXPECT_EQ(scene.nodes()[5].name, "Source B Root");
    EXPECT_EQ(scene.meshes()[0].name, "Triangle Mesh");
    EXPECT_EQ(scene.meshes()[1].name, "Source B Triangle Mesh");
    EXPECT_EQ(scene.materials()[0].name, "Test Material");
    EXPECT_EQ(scene.materials()[2].name, "Source B Material");

    const metallic::scene::MeshComponent& sourceAMeshComponent =
        sourceAMesh.getComponent<metallic::scene::MeshComponent>();
    const metallic::scene::MeshComponent& sourceBMeshComponent =
        sourceBMesh.getComponent<metallic::scene::MeshComponent>();
    EXPECT_EQ(sourceAMeshComponent.meshIndex, 0);
    EXPECT_EQ(sourceBMeshComponent.meshIndex, 1);
    ASSERT_EQ(sourceAMeshComponent.renderNodeIndices, std::vector<int32_t>{0});
    ASSERT_EQ(sourceBMeshComponent.renderNodeIndices, std::vector<int32_t>{1});
    EXPECT_EQ(scene.renderNodeIndexForSource("source-a", 0), 0);
    EXPECT_EQ(scene.renderNodeIndexForSource("source-b", 0), 1);
    EXPECT_EQ(
        scene.renderNodeIndexForSource("source-a", 1),
        metallic::scene::kInvalidSceneIndex);
    EXPECT_EQ(
        scene.renderNodeIndexForSource("unknown", 0),
        metallic::scene::kInvalidSceneIndex);
    const metallic::scene::RenderNode& sourceARenderNode = scene.renderNodes()[0];
    const metallic::scene::RenderNode& sourceBRenderNode = scene.renderNodes()[1];
    EXPECT_EQ(sourceARenderNode.object, sourceAMesh.entity());
    EXPECT_EQ(sourceBRenderNode.object, sourceBMesh.entity());
    EXPECT_EQ(sourceARenderNode.nodeIndex, 1);
    EXPECT_EQ(sourceBRenderNode.nodeIndex, 6);
    EXPECT_EQ(sourceARenderNode.renderPrimitiveIndex, 0);
    EXPECT_EQ(sourceBRenderNode.renderPrimitiveIndex, 1);
    EXPECT_EQ(sourceARenderNode.materialIndex, 0);
    EXPECT_EQ(sourceBRenderNode.materialIndex, 2);
    EXPECT_EQ(scene.renderPrimitives()[0].meshIndex, 0);
    EXPECT_EQ(scene.renderPrimitives()[1].meshIndex, 1);
    EXPECT_EQ(scene.renderPrimitives()[0].materialIndex, 0);
    EXPECT_EQ(scene.renderPrimitives()[1].materialIndex, 2);

    const metallic::scene::CameraComponent& sourceACamera =
        scene.objectForSourceNode("source-a", 2)
            .getComponent<metallic::scene::CameraComponent>();
    const metallic::scene::CameraComponent& sourceBCamera =
        scene.objectForSourceNode("source-b", 2)
            .getComponent<metallic::scene::CameraComponent>();
    const metallic::scene::LightComponent& sourceALight =
        scene.objectForSourceNode("source-a", 4)
            .getComponent<metallic::scene::LightComponent>();
    const metallic::scene::LightComponent& sourceBLight =
        scene.objectForSourceNode("source-b", 4)
            .getComponent<metallic::scene::LightComponent>();
    EXPECT_EQ(sourceACamera.cameraIndex, 0);
    EXPECT_EQ(sourceACamera.renderCameraIndex, 0);
    EXPECT_EQ(sourceBCamera.cameraIndex, 2);
    EXPECT_EQ(sourceBCamera.renderCameraIndex, 2);
    EXPECT_EQ(sourceALight.lightIndex, 0);
    EXPECT_EQ(sourceALight.renderLightIndex, 0);
    EXPECT_EQ(sourceBLight.lightIndex, 1);
    EXPECT_EQ(sourceBLight.renderLightIndex, 1);

    EXPECT_EQ(scene.stats().meshCount, 2u);
    EXPECT_EQ(scene.stats().materialCount, 4u);
    EXPECT_EQ(scene.stats().primitiveCount, 2u);
    EXPECT_EQ(scene.stats().renderNodeCount, 2u);
    EXPECT_EQ(scene.stats().triangleCount, 2u);
    ASSERT_TRUE(scene.bounds().valid);
    expectVec3(scene.bounds().min, float3(5.0f, 2.0f, 3.0f), "composite bounds min");
    expectVec3(scene.bounds().max, float3(26.0f, 3.0f, 3.0f), "composite bounds max");
    expectVec3(
        float3(
            sourceARenderNode.worldMatrix.a03,
            sourceARenderNode.worldMatrix.a13,
            sourceARenderNode.worldMatrix.a23),
        float3(5.0f, 2.0f, 3.0f),
        "source A render transform");
    expectVec3(
        float3(
            sourceBRenderNode.worldMatrix.a03,
            sourceBRenderNode.worldMatrix.a13,
            sourceBRenderNode.worldMatrix.a23),
        float3(25.0f, 2.0f, 3.0f),
        "source B mounted render transform");

    const uint64_t structuralRevision = scene.sceneGraph().structuralRevision();
    const uint64_t lifetimeRevision = scene.sceneGraph().lifetimeRevision();
    const uint64_t contentRevision = scene.contentRevision();
    const uint64_t transformRevision = scene.transformRevision();
    const uint64_t geometryTransformRevision = scene.geometryTransformRevision();
    const uint64_t visibilityRevision = scene.visibilityRevision();
    const float4x4 sourceAWorldBeforeEdit = scene.renderNodes()[0].worldMatrix;
    const float4x4 sourceBWorldBeforeEdit = scene.renderNodes()[1].worldMatrix;
    float4x4 editedSourceBMount = sourceBMount;
    editedSourceBMount.a13 += 4.0f;
    ASSERT_TRUE(scene.setSourceMountMatrix("source-b", editedSourceBMount));
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        scene.sources()[1].mountMatrix,
        editedSourceBMount));
    EXPECT_GT(scene.transformRevision(), transformRevision);
    EXPECT_GT(scene.geometryTransformRevision(), geometryTransformRevision);
    EXPECT_EQ(scene.geometryTransformRevision(), scene.transformRevision());
    EXPECT_EQ(scene.visibilityRevision(), visibilityRevision);
    EXPECT_EQ(scene.contentRevision(), contentRevision);
    EXPECT_EQ(scene.sceneGraph().structuralRevision(), structuralRevision);
    EXPECT_EQ(scene.sceneGraph().lifetimeRevision(), lifetimeRevision);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        scene.renderNodes()[0].worldMatrix,
        sourceAWorldBeforeEdit));
    EXPECT_NEAR(
        scene.renderNodes()[1].worldMatrix.a13,
        sourceBWorldBeforeEdit.a13 + 4.0f,
        0.0001f);

    const uint64_t transformAfterEdit = scene.transformRevision();
    ASSERT_TRUE(scene.setSourceEnabled("source-b", false));
    EXPECT_FALSE(scene.sources()[1].enabled);
    EXPECT_EQ(scene.transformRevision(), transformAfterEdit);
    EXPECT_EQ(scene.geometryTransformRevision(), transformAfterEdit);
    EXPECT_GT(scene.visibilityRevision(), visibilityRevision);
    EXPECT_EQ(scene.contentRevision(), contentRevision);
    EXPECT_EQ(scene.sceneGraph().structuralRevision(), structuralRevision);
    EXPECT_EQ(scene.sceneGraph().lifetimeRevision(), lifetimeRevision);
    EXPECT_TRUE(scene.renderNodes()[0].visible);
    EXPECT_FALSE(scene.renderNodes()[1].visible);
    EXPECT_TRUE(scene.nodes()[0].visible);
    EXPECT_FALSE(scene.nodes()[5].visible);
    EXPECT_TRUE(scene.cameras()[0].visible);
    EXPECT_TRUE(scene.cameras()[1].visible);
    EXPECT_FALSE(scene.cameras()[2].visible);
    EXPECT_FALSE(scene.cameras()[3].visible);
    EXPECT_TRUE(scene.lights()[0].visible);
    EXPECT_FALSE(scene.lights()[1].visible);

    const uint64_t visibilityAfterDisable = scene.visibilityRevision();
    EXPECT_FALSE(scene.setSourceEnabled("source-b", false));
    EXPECT_FALSE(scene.setSourceEnabled("unknown", true));
    EXPECT_EQ(scene.visibilityRevision(), visibilityAfterDisable);
    float4x4 invalidMount = sourceBMount;
    invalidMount.a00 = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(scene.setSourceMountMatrix("source-b", invalidMount));
    EXPECT_FALSE(scene.setSourceMountMatrix("unknown", sourceBMount));
    EXPECT_EQ(scene.transformRevision(), transformAfterEdit);

    const uint64_t lifetimeBeforeFailedCompose =
        scene.sceneGraph().lifetimeRevision();
    const metallic::scene::SceneEntity sourceBRootEntity = sourceBRoot.entity();
    const size_t renderNodeCountBeforeFailedCompose = scene.renderNodes().size();
    std::vector<metallic::scene::SceneSourceDesc> invalidSources{
        sources.front(),
        metallic::scene::SceneSourceDesc{
            .id = "missing-source",
            .path = directory / "missing.gltf",
            .mountMatrix = float4x4::Identity(),
            .enabled = true,
        },
    };
    error.clear();
    EXPECT_FALSE(scene.compose(std::move(invalidSources), error));
    EXPECT_FALSE(error.empty());
    EXPECT_EQ(scene.sceneGraph().lifetimeRevision(), lifetimeBeforeFailedCompose);
    EXPECT_EQ(scene.renderNodes().size(), renderNodeCountBeforeFailedCompose);
    ASSERT_EQ(scene.sources().size(), 2u);
    EXPECT_EQ(scene.sources()[1].id, "source-b");
    EXPECT_EQ(
        scene.objectForSourceNode("source-b", 0).entity(),
        sourceBRootEntity);
    EXPECT_EQ(scene.renderNodeIndexForSource("source-b", 0), 1);

    metallic::scene::Scene movedScene = std::move(scene);
    EXPECT_EQ(movedScene.renderNodeIndexForSource("source-a", 0), 0);
    EXPECT_EQ(movedScene.renderNodeIndexForSource("source-b", 0), 1);
    movedScene.clear();
    EXPECT_EQ(
        movedScene.renderNodeIndexForSource("source-a", 0),
        metallic::scene::kInvalidSceneIndex);
    ASSERT_TRUE(movedScene.compose(sources, error)) << error;
    EXPECT_EQ(movedScene.renderNodeIndexForSource("source-b", 0), 1);
    ASSERT_TRUE(movedScene.load(sourceAPath));
    EXPECT_EQ(
        movedScene.renderNodeIndexForSource("source-b", 0),
        metallic::scene::kInvalidSceneIndex);
}

void testCompositeFallbackCamera(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory = baseDirectory / "composite_fallback";
    const std::filesystem::path sourceADirectory = directory / "source_a";
    const std::filesystem::path sourceBDirectory = directory / "source_b";
    std::filesystem::create_directories(sourceADirectory);
    std::filesystem::create_directories(sourceBDirectory);

    const std::filesystem::path sourceAPath = writeFallbackScene(sourceADirectory);
    const std::filesystem::path sourceBPath = writeFallbackScene(sourceBDirectory);
    float4x4 sourceBMount = float4x4::Identity();
    sourceBMount.SetupByTranslation(float3(10.0f, 0.0f, 0.0f));
    metallic::scene::Scene scene;
    std::string error;
    ASSERT_TRUE(scene.compose(
        {
            metallic::scene::SceneSourceDesc{
                .id = "source-a",
                .path = sourceAPath,
            },
            metallic::scene::SceneSourceDesc{
                .id = "source-b",
                .path = sourceBPath,
                .mountMatrix = sourceBMount,
                .enabled = false,
            },
        },
        error)) << error;

    ASSERT_EQ(scene.sources().size(), 2u);
    EXPECT_TRUE(scene.sources()[0].enabled);
    EXPECT_FALSE(scene.sources()[1].enabled);
    ASSERT_EQ(scene.nodes().size(), 2u);
    ASSERT_EQ(scene.renderNodes().size(), 2u);
    EXPECT_TRUE(scene.renderNodes()[0].visible);
    EXPECT_FALSE(scene.renderNodes()[1].visible);
    ASSERT_EQ(scene.cameras().size(), 1u);
    const metallic::scene::RenderCamera& fallback = scene.cameras().front();
    EXPECT_TRUE(fallback.fallback);
    EXPECT_EQ(fallback.nodeIndex, metallic::scene::kInvalidSceneIndex);
    EXPECT_EQ(fallback.cameraIndex, metallic::scene::kInvalidSceneIndex);
    const metallic::scene::ConstSceneObject fallbackObject =
        scene.sceneGraph().object(fallback.object);
    ASSERT_TRUE(fallbackObject);
    EXPECT_TRUE(fallbackObject.hasComponent<metallic::scene::GeneratedComponent>());
    EXPECT_FALSE(fallbackObject.hasComponent<metallic::scene::SourceNodeComponent>());
    EXPECT_FALSE(fallbackObject.hasComponent<metallic::scene::SceneSourceComponent>());
    EXPECT_EQ(
        scene.objectForSourceNode("source-a", 0)
            .getComponent<metallic::scene::TagComponent>().name,
        "Fallback Mesh Node");
    EXPECT_EQ(
        scene.objectForSourceNode("source-b", 0)
            .getComponent<metallic::scene::TagComponent>().name,
        "Fallback Mesh Node");

    const uint64_t visibilityRevision = scene.visibilityRevision();
    ASSERT_TRUE(scene.setSourceEnabled("source-b", true));
    EXPECT_GT(scene.visibilityRevision(), visibilityRevision);
    EXPECT_TRUE(scene.renderNodes()[1].visible);
    EXPECT_EQ(scene.cameras().size(), 1u);
    EXPECT_EQ(scene.cameras().front().object, fallback.object);
}

void testCompositeSceneDocumentValidation(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory =
        baseDirectory / "composite_scene_document_validation";
    const std::filesystem::path sourceADirectory = directory / "source_a";
    const std::filesystem::path sourceBDirectory = directory / "source_b";
    std::filesystem::create_directories(sourceADirectory);
    std::filesystem::create_directories(sourceBDirectory);
    writeFullScene(sourceADirectory);
    writeFullScene(sourceBDirectory);
    const std::filesystem::path documentPath =
        directory / "invalid.metallic_scene.json";

    const auto serializeMatrix = [](const float4x4& matrix) {
        nlohmann::json value = nlohmann::json::array();
        for (const float component : matrix.a) {
            value.push_back(component);
        }
        return value;
    };
    const auto source = [&](std::string id, std::string path) {
        return nlohmann::json{
            {"id", std::move(id)},
            {"path", std::move(path)},
            {"mountMatrix", serializeMatrix(float4x4::Identity())},
            {"enabled", true},
        };
    };
    const auto manifest = [&](nlohmann::json sources, nlohmann::json nodes) {
        return nlohmann::json{
            {"version", 4},
            {"sources", std::move(sources)},
            {"nodes", std::move(nodes)},
        };
    };
    const auto expectRejected =
        [&](nlohmann::json document,
            const std::string& warningFragment) {
            writeTextFile(documentPath, document.dump(2));
            metallic::scene::SceneDocument rejected;
            EXPECT_FALSE(rejected.load(documentPath));
            EXPECT_NE(
                rejected.documentWarning().find(warningFragment),
                std::string::npos) << rejected.documentWarning();
            EXPECT_FALSE(rejected.valid());
            EXPECT_TRUE(rejected.sources().empty());
        };

    expectRejected(
        manifest(
            nlohmann::json::array({
                source("duplicate", "source_a/scene.gltf"),
                source("duplicate", "source_b/scene.gltf"),
            }),
            nlohmann::json::array()),
        "duplicate source id");

    nlohmann::json invalidMount = source("source-a", "source_a/scene.gltf");
    invalidMount["mountMatrix"] = nlohmann::json::array({1.0f, 0.0f});
    expectRejected(
        manifest(
            nlohmann::json::array({std::move(invalidMount)}),
            nlohmann::json::array()),
        "mountMatrix is invalid");

    nlohmann::json invalidEnabled = source("source-a", "source_a/scene.gltf");
    invalidEnabled["enabled"] = "yes";
    expectRejected(
        manifest(
            nlohmann::json::array({std::move(invalidEnabled)}),
            nlohmann::json::array()),
        "enabled must be a boolean");

    nlohmann::json invalidEnvironment = manifest(
        nlohmann::json::array({source("source-a", "source_a/scene.gltf")}),
        nlohmann::json::array());
    invalidEnvironment["world"] = {
        {"environment", {
            {"enabled", "yes"},
            {"intensity", nlohmann::json::object()},
        }},
    };
    expectRejected(
        std::move(invalidEnvironment),
        "world.environment fields have invalid types");

    expectRejected(
        manifest(
            nlohmann::json::array({source("missing", "missing.gltf")}),
            nlohmann::json::array()),
        "Failed to load composed scene source 'missing'");

    float4x4 ignoredOverride = float4x4::Identity();
    ignoredOverride.a03 = 42.0f;
    writeTextFile(
        documentPath,
        manifest(
            nlohmann::json::array({
                source("source-a", "source_a/scene.gltf"),
                source("source-b", "source_b/scene.gltf"),
            }),
            nlohmann::json::array({
                {
                    {"sourceId", "unknown"},
                    {"nodeIndex", 1},
                    {"sourceName", "Mesh Node"},
                    {"localMatrix", serializeMatrix(ignoredOverride)},
                },
            })).dump(2));
    metallic::scene::SceneDocument partiallyApplied;
    ASSERT_TRUE(partiallyApplied.load(documentPath))
        << partiallyApplied.documentWarning();
    EXPECT_NE(
        partiallyApplied.documentWarning().find(
            "out-of-range source 'unknown' node 1 override"),
        std::string::npos) << partiallyApplied.documentWarning();
    ASSERT_EQ(partiallyApplied.sources().size(), 2u);
    const metallic::scene::ConstSceneObject sourceAMesh =
        partiallyApplied.objectForSourceNode("source-a", 1);
    const metallic::scene::ConstSceneObject sourceBMesh =
        partiallyApplied.objectForSourceNode("source-b", 1);
    ASSERT_TRUE(sourceAMesh);
    ASSERT_TRUE(sourceBMesh);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        sourceAMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceAMesh.getComponent<metallic::scene::TransformComponent>().authoredLocalMatrix));
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        sourceBMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceBMesh.getComponent<metallic::scene::TransformComponent>().authoredLocalMatrix));
}

void testInvalidSceneHierarchy(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory = baseDirectory / "invalid_hierarchy";
    std::filesystem::create_directories(directory);
    const std::filesystem::path gltfPath = writeFullScene(directory);

    nlohmann::json gltf;
    {
        std::ifstream stream(gltfPath, std::ios::binary);
        stream >> gltf;
    }
    gltf["nodes"][1]["children"] = nlohmann::json::array({0});
    writeTextFile(gltfPath, gltf.dump(2));

    metallic::scene::Scene cyclic;
    EXPECT_FALSE(cyclic.load(gltfPath));
    EXPECT_NE(cyclic.lastLoadResult().error.find("hierarchy"), std::string::npos);

    writeFullScene(directory);
    {
        std::ifstream stream(gltfPath, std::ios::binary);
        stream >> gltf;
    }
    gltf["nodes"][2]["children"] = nlohmann::json::array({1});
    writeTextFile(gltfPath, gltf.dump(2));

    metallic::scene::Scene multiplyParented;
    EXPECT_FALSE(multiplyParented.load(gltfPath));
    EXPECT_NE(
        multiplyParented.lastLoadResult().error.find("multiply-parented"),
        std::string::npos);
}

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

void testMaterialImport(const std::filesystem::path& directory)
{
    metallic::scene::Scene scene;
    const std::filesystem::path gltfPath = writeMaterialFeatureScene(directory);
    expect(scene.load(gltfPath), scene.lastLoadResult().error);

    expect(scene.stats().materialCount == 4, "material feature scene material count");
    expect(scene.images().size() == 9, "material feature scene image count");
    expect(scene.images()[0].name == "Base Color Image", "base color image name");
    expect(scene.images()[0].uri == "base_color.png", "base color image uri");
    expect(scene.textures().size() == 9, "material feature scene texture count");
    expect(scene.textures()[2].imageIndex == 2, "normal texture image index");
    expect(scene.textures()[2].samplerIndex == 1, "normal texture sampler index");

    const std::array<float, 6> identityUv{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const metallic::scene::RenderMaterial& defaultMaterial = scene.materials()[0];
    expectVec4(
        defaultMaterial.baseColorFactor,
        float4(1.0f, 1.0f, 1.0f, 1.0f),
        "material default baseColorFactor");
    expect(nearlyEqual(defaultMaterial.metallicFactor, 1.0f), "material default metallicFactor");
    expect(nearlyEqual(defaultMaterial.roughnessFactor, 1.0f), "material default roughnessFactor");
    expectVec3(
        defaultMaterial.emissiveFactor,
        float3(0.0f, 0.0f, 0.0f),
        "material default emissiveFactor");
    expect(defaultMaterial.alphaMode == "OPAQUE", "material default alphaMode");
    expect(nearlyEqual(defaultMaterial.alphaCutoff, 0.5f), "material default alphaCutoff");
    expect(!defaultMaterial.doubleSided, "material default doubleSided");
    expect(nearlyEqual(defaultMaterial.normalTextureScale, 1.0f), "material default normal scale");
    expect(nearlyEqual(defaultMaterial.occlusionTextureStrength, 1.0f), "material default occlusion strength");
    expect(nearlyEqual(defaultMaterial.transmissionFactor, 0.0f), "material default transmissionFactor");
    expect(nearlyEqual(defaultMaterial.ior, 1.5f), "material default ior");
    expect(nearlyEqual(defaultMaterial.thicknessFactor, 0.0f), "material default thicknessFactor");
    expect(nearlyEqual(defaultMaterial.attenuationDistance, 0.0f), "material default attenuationDistance");
    expectVec3(
        defaultMaterial.attenuationColor,
        float3(1.0f, 1.0f, 1.0f),
        "material default attenuationColor");
    expect(
        nearlyEqual(defaultMaterial.diffuseTransmissionFactor, 0.0f),
        "material default diffuseTransmissionFactor");
    expectVec3(
        defaultMaterial.diffuseTransmissionColor,
        float3(1.0f, 1.0f, 1.0f),
        "material default diffuseTransmissionColor");
    expectTextureInfo(
        defaultMaterial.baseColorTexture,
        metallic::scene::kInvalidSceneIndex,
        0,
        identityUv,
        "material default baseColorTexture");
    expectTextureInfo(
        defaultMaterial.diffuseTransmissionColorTexture,
        metallic::scene::kInvalidSceneIndex,
        0,
        identityUv,
        "material default diffuseTransmissionColorTexture");

    const metallic::scene::RenderMaterial& fullMaterial = scene.materials()[1];
    expectVec4(
        fullMaterial.baseColorFactor,
        float4(0.2f, 0.3f, 0.4f, 0.5f),
        "full material baseColorFactor");
    expect(nearlyEqual(fullMaterial.metallicFactor, 0.25f), "full material metallicFactor");
    expect(nearlyEqual(fullMaterial.roughnessFactor, 0.75f), "full material roughnessFactor");
    expectVec3(fullMaterial.emissiveFactor, float3(0.4f, 0.8f, 1.2f), "full material emissiveFactor");
    expect(fullMaterial.alphaMode == "MASK", "full material alphaMode");
    expect(nearlyEqual(fullMaterial.alphaCutoff, 0.37f), "full material alphaCutoff");
    expect(fullMaterial.doubleSided, "full material doubleSided");
    expect(nearlyEqual(fullMaterial.normalTextureScale, 0.42f), "full material normal scale");
    expect(nearlyEqual(fullMaterial.occlusionTextureStrength, 0.66f), "full material occlusion strength");
    expectTextureInfo(
        fullMaterial.baseColorTexture,
        0,
        2,
        {0.0f, -3.0f, 0.1f, 2.0f, 0.0f, 0.2f},
        "full material baseColorTexture");
    expectTextureInfo(fullMaterial.metallicRoughnessTexture, 1, 0, identityUv, "full material metallicRoughnessTexture");
    expectTextureInfo(
        fullMaterial.normalTexture,
        2,
        0,
        {0.5f, 0.0f, 0.05f, 0.0f, 0.25f, 0.15f},
        "full material normalTexture");
    expectTextureInfo(
        fullMaterial.occlusionTexture,
        3,
        3,
        {1.25f, 0.0f, 0.3f, 0.0f, 0.75f, 0.4f},
        "full material occlusionTexture");
    expectTextureInfo(fullMaterial.emissiveTexture, 4, 0, identityUv, "full material emissiveTexture");

    expect(nearlyEqual(fullMaterial.transmissionFactor, 0.8f), "full material transmissionFactor");
    expect(nearlyEqual(fullMaterial.ior, 2.2f), "full material ior");
    expect(nearlyEqual(fullMaterial.thicknessFactor, 0.6f), "full material thicknessFactor");
    expect(nearlyEqual(fullMaterial.attenuationDistance, 12.5f), "full material attenuationDistance");
    expectVec3(fullMaterial.attenuationColor, float3(0.7f, 0.8f, 0.9f), "full material attenuationColor");
    expect(
        nearlyEqual(fullMaterial.diffuseTransmissionFactor, 0.55f),
        "full material diffuseTransmissionFactor");
    expectVec3(
        fullMaterial.diffuseTransmissionColor,
        float3(0.4f, 0.5f, 0.6f),
        "full material diffuseTransmissionColor");
    expectTextureInfo(
        fullMaterial.transmissionTexture,
        5,
        0,
        {0.5f, 0.0f, 0.25f, 0.0f, 0.25f, 0.75f},
        "full material transmissionTexture");
    expectTextureInfo(fullMaterial.thicknessTexture, 6, 0, identityUv, "full material thicknessTexture");
    expectTextureInfo(
        fullMaterial.diffuseTransmissionTexture,
        7,
        0,
        identityUv,
        "full material diffuseTransmissionTexture");
    expectTextureInfo(
        fullMaterial.diffuseTransmissionColorTexture,
        8,
        1,
        identityUv,
        "full material diffuseTransmissionColorTexture");

    const metallic::scene::RenderMaterial& lowClampMaterial = scene.materials()[2];
    expect(nearlyEqual(lowClampMaterial.transmissionFactor, 0.0f), "low clamp transmissionFactor");
    expect(nearlyEqual(lowClampMaterial.ior, 1.0f), "low clamp ior");
    expect(nearlyEqual(lowClampMaterial.thicknessFactor, 0.0f), "low clamp thicknessFactor");
    expect(nearlyEqual(lowClampMaterial.attenuationDistance, 0.0f), "low clamp attenuationDistance");
    expect(
        nearlyEqual(lowClampMaterial.diffuseTransmissionFactor, 0.0f),
        "low clamp diffuseTransmissionFactor");

    const metallic::scene::RenderMaterial& highClampMaterial = scene.materials()[3];
    expect(nearlyEqual(highClampMaterial.transmissionFactor, 1.0f), "high clamp transmissionFactor");
    expect(nearlyEqual(highClampMaterial.ior, 3.0f), "high clamp ior");
    expect(
        nearlyEqual(highClampMaterial.diffuseTransmissionFactor, 1.0f),
        "high clamp diffuseTransmissionFactor");
}

void testABeautifulGameMaterialImport()
{
    const std::array<float, 6> identityUv{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const std::filesystem::path scenePath =
        std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf";

    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(scenePath)) << scene.lastLoadResult().error;

    EXPECT_EQ(scene.sceneName(), "Scene");
    EXPECT_EQ(scene.stats().meshCount, 15u);
    EXPECT_EQ(scene.stats().materialCount, 15u);
    EXPECT_EQ(scene.materials().size(), 15u);
    EXPECT_EQ(scene.textures().size(), 43u);
    EXPECT_EQ(scene.images().size(), 33u);
    EXPECT_FALSE(scene.renderPrimitives().empty());

    for (const metallic::scene::RenderPrimitive& primitive : scene.renderPrimitives()) {
        EXPECT_FALSE(primitive.hasAuthoredTangents) << primitive.name;
        EXPECT_EQ(primitive.tangents.size(), primitive.positions.size()) << primitive.name;
        EXPECT_GE(primitive.materialIndex, 0) << primitive.name;
        EXPECT_LT(static_cast<size_t>(primitive.materialIndex), scene.materials().size()) << primitive.name;
    }

    const metallic::scene::RenderMaterial& kingBlack = scene.materials()[0];
    EXPECT_EQ(kingBlack.name, "King_Black");
    expectTextureInfo(kingBlack.normalTexture, 0, 0, identityUv, "King_Black normalTexture");
    expectTextureInfo(kingBlack.occlusionTexture, 1, 0, identityUv, "King_Black occlusionTexture");
    expectTextureInfo(kingBlack.baseColorTexture, 2, 0, identityUv, "King_Black baseColorTexture");
    expectTextureInfo(
        kingBlack.metallicRoughnessTexture,
        1,
        0,
        identityUv,
        "King_Black metallicRoughnessTexture");
    EXPECT_EQ(scene.textures()[1].imageIndex, 1);
    EXPECT_EQ(scene.textures()[2].imageIndex, 2);
    EXPECT_EQ(scene.images()[1].name, "King_black_ORM");
    EXPECT_EQ(scene.images()[1].uri, "King_black_ORM.jpg");
    EXPECT_EQ(scene.images()[2].name, "king_black_base_color");
    EXPECT_EQ(scene.images()[2].uri, "king_black_base_color.jpg");

    const metallic::scene::RenderMaterial& pawnTopWhite = scene.materials()[5];
    EXPECT_EQ(pawnTopWhite.name, "Pawn_Top_White");
    expectVec4(
        pawnTopWhite.baseColorFactor,
        float4(1.0f, 1.0f, 0.828000009f, 1.0f),
        "Pawn_Top_White baseColorFactor");
    expectTextureInfo(
        pawnTopWhite.baseColorTexture,
        metallic::scene::kInvalidSceneIndex,
        0,
        identityUv,
        "Pawn_Top_White baseColorTexture");
    expectTextureInfo(pawnTopWhite.normalTexture, 15, 0, identityUv, "Pawn_Top_White normalTexture");
    expectTextureInfo(
        pawnTopWhite.metallicRoughnessTexture,
        16,
        0,
        identityUv,
        "Pawn_Top_White metallicRoughnessTexture");
    expectTextureInfo(
        pawnTopWhite.occlusionTexture,
        metallic::scene::kInvalidSceneIndex,
        0,
        identityUv,
        "Pawn_Top_White occlusionTexture");
    EXPECT_TRUE(nearlyEqual(pawnTopWhite.transmissionFactor, 1.0f));
    EXPECT_TRUE(nearlyEqual(pawnTopWhite.thicknessFactor, 0.219999999f));
    EXPECT_TRUE(nearlyEqual(pawnTopWhite.attenuationDistance, 0.0f));
    expectVec3(
        pawnTopWhite.attenuationColor,
        float3(0.800000012f, 0.800000012f, 0.800000012f),
        "Pawn_Top_White attenuationColor");
    EXPECT_EQ(scene.textures()[15].imageIndex, 15);
    EXPECT_EQ(scene.images()[15].uri, "Pawn_normal.jpg");
    EXPECT_EQ(scene.textures()[16].imageIndex, 16);
    EXPECT_EQ(scene.images()[16].uri, "Pawn_ORM.jpg");

    const metallic::scene::RenderMaterial& bishopWhite = scene.materials()[14];
    EXPECT_EQ(bishopWhite.name, "Bishop_White");
    expectTextureInfo(bishopWhite.normalTexture, 40, 0, identityUv, "Bishop_White normalTexture");
    expectTextureInfo(bishopWhite.occlusionTexture, 41, 0, identityUv, "Bishop_White occlusionTexture");
    expectTextureInfo(
        bishopWhite.metallicRoughnessTexture,
        41,
        0,
        identityUv,
        "Bishop_White metallicRoughnessTexture");
    expectTextureInfo(bishopWhite.baseColorTexture, 42, 0, identityUv, "Bishop_White baseColorTexture");
    EXPECT_EQ(scene.textures()[41].imageIndex, 31);
    EXPECT_EQ(scene.images()[31].uri, "Bishop_white_ORM.jpg");
    EXPECT_EQ(scene.textures()[42].imageIndex, 32);
    EXPECT_EQ(scene.images()[32].uri, "bishop_white_base_color.jpg");
}

float vectorLength(const float3& value)
{
    return std::sqrt(value.x * value.x + value.y * value.y + value.z * value.z);
}

float normalAngleDegrees(const float3& lhs, const float3& rhs)
{
    const float lhsLength = std::max(vectorLength(lhs), 0.000001f);
    const float rhsLength = std::max(vectorLength(rhs), 0.000001f);
    const float normalDot = std::clamp(
        (lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z) / (lhsLength * rhsLength),
        -1.0f,
        1.0f);
    constexpr float kRadiansToDegrees = 57.29577951308232f;
    return std::acos(normalDot) * kRadiansToDegrees;
}

std::string quantizedPositionKey(const float3& position)
{
    constexpr double kScale = 1000000.0;
    return std::to_string(static_cast<int64_t>(std::llround(static_cast<double>(position.x) * kScale))) + "," +
        std::to_string(static_cast<int64_t>(std::llround(static_cast<double>(position.y) * kScale))) + "," +
        std::to_string(static_cast<int64_t>(std::llround(static_cast<double>(position.z) * kScale)));
}

float maxDuplicatePositionNormalAngle(const metallic::scene::RenderPrimitive& primitive)
{
    std::unordered_map<std::string, std::vector<size_t>> positionGroups;
    positionGroups.reserve(primitive.positions.size());
    for (size_t vertexIndex = 0; vertexIndex < primitive.positions.size(); ++vertexIndex) {
        positionGroups[quantizedPositionKey(primitive.positions[vertexIndex])].push_back(vertexIndex);
    }

    float maxAngle = 0.0f;
    for (const auto& [_, indices] : positionGroups) {
        for (size_t first = 0; first < indices.size(); ++first) {
            for (size_t second = first + 1; second < indices.size(); ++second) {
                maxAngle = std::max(
                    maxAngle,
                    normalAngleDegrees(
                        primitive.normals[indices[first]],
                        primitive.normals[indices[second]]));
            }
        }
    }
    return maxAngle;
}

void testABeautifulGameNormalData()
{
    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"))
        << scene.lastLoadResult().error;

    ASSERT_FALSE(scene.renderPrimitives().empty());
    size_t authoredNormalPrimitiveCount = 0;
    size_t pawnBodyPrimitiveCount = 0;
    float pawnBodyMaxDuplicateNormalAngle = 0.0f;
    for (const metallic::scene::RenderPrimitive& primitive : scene.renderPrimitives()) {
        EXPECT_TRUE(primitive.hasAuthoredNormals) << primitive.name;
        ASSERT_EQ(primitive.normals.size(), primitive.positions.size()) << primitive.name;
        for (const float3& normal : primitive.normals) {
            EXPECT_TRUE(nearlyEqual(vectorLength(normal), 1.0f, 0.001f)) << primitive.name;
        }
        if (primitive.hasAuthoredNormals) {
            ++authoredNormalPrimitiveCount;
        }
        if (primitive.name == "Pawn_Body_Shared") {
            ++pawnBodyPrimitiveCount;
            pawnBodyMaxDuplicateNormalAngle = std::max(
                pawnBodyMaxDuplicateNormalAngle,
                maxDuplicatePositionNormalAngle(primitive));
        }
    }

    EXPECT_EQ(authoredNormalPrimitiveCount, scene.renderPrimitives().size());
    EXPECT_GT(pawnBodyPrimitiveCount, 0u);
    EXPECT_LT(pawnBodyMaxDuplicateNormalAngle, 0.25f)
        << "Pawn body duplicate-position normals should be continuous across authored smoothing splits";
}

void testGlbImport(const std::filesystem::path& directory)
{
    metallic::scene::Scene scene;
    const std::filesystem::path glbPath = writeJsonGlbScene(directory,
        R"json({"asset":{"version":"2.0"},"scene":0,"nodes":[{"name":"GLB Node"}],"scenes":[{"name":"GLB Scene","nodes":[0]}]})json");
    expect(scene.load(glbPath), scene.lastLoadResult().error);

    expect(scene.sceneName() == "GLB Scene", "GLB scene name");
    expect(scene.nodes().size() == 1, "GLB node count");
    expect(scene.nodes().front().name == "GLB Node", "GLB node name");
    expect(scene.cameras().size() == 1, "GLB scene should get fallback camera");
}

void testFallbackCamera(const std::filesystem::path& directory)
{
    metallic::scene::Scene scene;
    const std::filesystem::path gltfPath = writeFallbackScene(directory);
    expect(scene.load(gltfPath), scene.lastLoadResult().error);

    expect(scene.sceneIndex() == 0, "missing default scene should fall back to scene 0");
    expect(scene.cameras().size() == 1, "fallback scene should expose one camera");
    expect(scene.cameras().front().fallback, "camera should be marked as fallback");
    const metallic::scene::ConstSceneObject fallbackObject =
        scene.sceneGraph().object(scene.cameras().front().object);
    expect(static_cast<bool>(fallbackObject), "fallback camera should be a scene object");
    expect(
        fallbackObject.hasComponent<metallic::scene::GeneratedComponent>(),
        "fallback camera generated component");
    expect(
        fallbackObject.hasComponent<metallic::scene::CameraComponent>(),
        "fallback camera component");
    expect(
        !fallbackObject.hasComponent<metallic::scene::SourceNodeComponent>(),
        "fallback camera should not consume a stable source-node slot");
    expect(
        scene.cameras().front().type == metallic::scene::CameraType::Perspective,
        "fallback camera should be perspective");
}

void testUnsupportedRequiredExtension(const std::filesystem::path& directory)
{
    auto expectUnsupportedRequired = [&](const std::string& extension) {
        metallic::scene::Scene scene;
        const std::filesystem::path gltfPath = writeUnsupportedRequiredExtensionScene(directory, extension);
        expect(!scene.load(gltfPath), "unsupported required extension should fail: " + extension);
        expect(!scene.valid(), "failed scene should not be valid: " + extension);
        expect(
            scene.lastLoadResult().error.find(extension) != std::string::npos,
            "unsupported extension error should mention extension name: " + extension);
    };

    expectUnsupportedRequired("EXT_meshopt_compression");
    expectUnsupportedRequired("NV_texture_swizzle");
    const std::vector<std::string> unsupportedMaterialExtensions{
        "KHR_materials_anisotropy",
        "KHR_materials_clearcoat",
        "KHR_materials_dispersion",
        "KHR_materials_iridescence",
        "KHR_materials_pbrSpecularGlossiness",
        "KHR_materials_sheen",
        "KHR_materials_volume_scatter",
    };
    for (const std::string& extension : unsupportedMaterialExtensions) {
        expectUnsupportedRequired(extension);
    }
    for (const std::string extension : {"KHR_materials_specular", "KHR_materials_unlit"}) {
        metallic::scene::Scene scene;
        const auto gltfPath = writeUnsupportedRequiredExtensionScene(directory, extension);
        EXPECT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    }
}

void testGeneratedTangentHandedness(const std::filesystem::path& directory)
{
    metallic::scene::Scene scene;
    const std::filesystem::path gltfPath = writeGeneratedTangentScene(directory);
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;

    ASSERT_EQ(scene.renderPrimitives().size(), 1u);
    const metallic::scene::RenderPrimitive& primitive = scene.renderPrimitives().front();
    EXPECT_FALSE(primitive.hasAuthoredTangents);
    ASSERT_EQ(primitive.tangents.size(), 3u);

    for (const float4& tangent : primitive.tangents) {
        expectVec3(
            float3(tangent.x, tangent.y, tangent.z),
            float3(0.0f, 1.0f, 0.0f),
            "generated tangent direction");
        EXPECT_LT(tangent.w, 0.0f) << "generated tangent handedness";
    }
}

void testMutableSceneTransforms(const std::filesystem::path& directory)
{
    const std::filesystem::path gltfPath = writeFullScene(directory);
    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    ASSERT_EQ(scene.nodes().size(), 5u);
    ASSERT_EQ(scene.renderNodes().size(), 1u);
    ASSERT_EQ(scene.cameras().size(), 2u);
    ASSERT_EQ(scene.lights().size(), 1u);

    const float4x4 authoredRoot = scene.nodes()[0].authoredLocalMatrix;
    float4x4 editedRoot = float4x4::Identity();
    editedRoot.SetupByTranslation(float3(2.0f, 3.0f, 4.0f));
    EXPECT_TRUE(scene.setNodeLocalMatrix(0, editedRoot));
    EXPECT_EQ(scene.transformRevision(), 1u);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(scene.nodes()[0].authoredLocalMatrix, authoredRoot));
    EXPECT_EQ(scene.nodes()[0].transformRevision, 1u);
    EXPECT_EQ(scene.nodes()[1].transformRevision, 1u);
    EXPECT_EQ(scene.renderNodes()[0].transformRevision, 1u);
    const metallic::scene::TransformComponent& rootTransform =
        scene.objectForNode(0).getComponent<metallic::scene::TransformComponent>();
    const metallic::scene::TransformComponent& meshTransform =
        scene.objectForNode(1).getComponent<metallic::scene::TransformComponent>();
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(rootTransform.localMatrix, editedRoot));
    EXPECT_EQ(rootTransform.transformRevision, 1u);
    EXPECT_EQ(meshTransform.transformRevision, 1u);
    expectVec3(
        float3(
            scene.nodes()[1].worldMatrix.a03,
            scene.nodes()[1].worldMatrix.a13,
            scene.nodes()[1].worldMatrix.a23),
        float3(6.0f, 3.0f, 4.0f),
        "child world transform propagated");
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        scene.renderNodes()[0].worldMatrix,
        scene.nodes()[1].worldMatrix));
    expectVec3(scene.cameras()[0].eye, float3(2.0f, 3.0f, 14.0f), "camera transform propagated");
    expectVec3(
        float3(
            scene.lights()[0].worldMatrix.a03,
            scene.lights()[0].worldMatrix.a13,
            scene.lights()[0].worldMatrix.a23),
        float3(2.0f, 3.0f, 4.0f),
        "light transform propagated");
    ASSERT_TRUE(scene.bounds().valid);
    expectVec3(scene.bounds().min, float3(6.0f, 3.0f, 4.0f), "scene bounds min updated");
    expectVec3(scene.bounds().max, float3(7.0f, 4.0f, 4.0f), "scene bounds max updated");

    float4x4 editedMeshWorld = scene.nodes()[1].worldMatrix;
    editedMeshWorld.a03 += 2.0f;
    editedMeshWorld.a13 += 1.0f;
    const metallic::scene::SceneEntity meshObject = scene.objectForNode(1).entity();
    ASSERT_TRUE(scene.setObjectWorldMatrix(meshObject, editedMeshWorld));
    EXPECT_EQ(scene.transformRevision(), 2u);
    expectVec3(
        float3(
            scene.objectForNode(1).getComponent<metallic::scene::TransformComponent>().localMatrix.a03,
            scene.objectForNode(1).getComponent<metallic::scene::TransformComponent>().localMatrix.a13,
            scene.objectForNode(1).getComponent<metallic::scene::TransformComponent>().localMatrix.a23),
        float3(6.0f, 1.0f, 0.0f),
        "object world edit converted to parent-relative local transform");
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        scene.renderNodes()[0].worldMatrix,
        editedMeshWorld));

    EXPECT_FALSE(scene.setNodeLocalMatrix(0, editedRoot));
    EXPECT_EQ(scene.transformRevision(), 2u);
    EXPECT_FALSE(scene.setNodeLocalMatrix(-1, editedRoot));
}

void testGeometryTransformRevision(const std::filesystem::path& directory)
{
    using namespace metallic::scene;
    const std::filesystem::path gltfPath = writeFullScene(directory);
    Scene scene;
    EXPECT_EQ(scene.geometryTransformRevision(), 0u);
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    ASSERT_EQ(scene.renderNodes().size(), 1u);
    EXPECT_EQ(scene.geometryTransformRevision(), 0u);
    const float4x4 meshWorld = scene.renderNodes()[0].worldMatrix;
    const Bounds originalBounds = scene.bounds();

    // A light or camera transform is still observable by its own consumers,
    // but neither may invalidate unchanged mesh instances or ray tracing data.
    for (const int32_t nodeIndex : {4, 2, 3}) {
        const float4x4 originalLocal = scene.nodes()[nodeIndex].localMatrix;
        float4x4 editedLocal = originalLocal;
        editedLocal.a03 += 2.0f;
        const uint64_t before = scene.transformRevision();
        ASSERT_TRUE(scene.setNodeLocalMatrix(nodeIndex, editedLocal));
        EXPECT_GT(scene.transformRevision(), before);
        EXPECT_EQ(scene.nodes()[nodeIndex].transformRevision, scene.transformRevision());
        EXPECT_EQ(scene.geometryTransformRevision(), 0u);
        EXPECT_EQ(scene.renderNodes()[0].transformRevision, 0u);
        EXPECT_TRUE(matrixNearlyEqual(scene.renderNodes()[0].worldMatrix, meshWorld));
        expectVec3(scene.bounds().min, originalBounds.min, "non-geometry edit preserves bounds min");
        expectVec3(scene.bounds().max, originalBounds.max, "non-geometry edit preserves bounds max");
        if (nodeIndex == 4) {
            EXPECT_TRUE(matrixNearlyEqual(scene.lights()[0].worldMatrix, scene.nodes()[4].worldMatrix));
        } else {
            EXPECT_FLOAT_EQ(scene.cameras()[nodeIndex - 2].eye.x, scene.nodes()[nodeIndex].worldMatrix.a03);
        }
        ASSERT_TRUE(scene.setNodeLocalMatrix(nodeIndex, originalLocal));
        EXPECT_EQ(scene.geometryTransformRevision(), 0u);
    }

    const float4x4 originalRoot = scene.nodes()[0].localMatrix;
    float4x4 editedRoot = originalRoot;
    editedRoot.a13 += 3.0f;
    ASSERT_TRUE(scene.setNodeLocalMatrix(0, editedRoot));
    const uint64_t movedRevision = scene.geometryTransformRevision();
    EXPECT_EQ(movedRevision, scene.transformRevision());
    EXPECT_GT(movedRevision, 0u);
    EXPECT_FALSE(matrixNearlyEqual(scene.renderNodes()[0].worldMatrix, meshWorld));

    // Undo changes the actual geometry again even though it restores an older pose.
    ASSERT_TRUE(scene.setNodeLocalMatrix(0, originalRoot));
    EXPECT_GT(scene.geometryTransformRevision(), movedRevision);
    EXPECT_EQ(scene.geometryTransformRevision(), scene.transformRevision());
    EXPECT_TRUE(matrixNearlyEqual(scene.renderNodes()[0].worldMatrix, meshWorld));
    const uint64_t restoredRevision = scene.geometryTransformRevision();
    EXPECT_FALSE(scene.setNodeLocalMatrix(0, originalRoot));
    EXPECT_EQ(scene.geometryTransformRevision(), restoredRevision);
    float4x4 editedLight = scene.nodes()[4].localMatrix;
    editedLight.a23 += 4.0f;
    ASSERT_TRUE(scene.setNodeLocalMatrix(4, editedLight));
    EXPECT_GT(scene.transformRevision(), restoredRevision);
    EXPECT_EQ(scene.geometryTransformRevision(), restoredRevision);

    ASSERT_TRUE(scene.setObjectVisible(scene.objectForNode(1).entity(), false));
    EXPECT_EQ(scene.geometryTransformRevision(), restoredRevision);
    EXPECT_GT(scene.visibilityRevision(), 0u);
    scene.clear();
    EXPECT_EQ(scene.geometryTransformRevision(), 0u);
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    EXPECT_EQ(scene.geometryTransformRevision(), 0u);
}

void testGeometryTransformRevisionWithLightAndCameraAncestors(const std::filesystem::path& directory)
{
    using namespace metallic::scene;
    const std::filesystem::path gltfPath = writeFullScene(directory);
    nlohmann::json original;
    {
        std::ifstream stream(gltfPath, std::ios::binary);
        ASSERT_TRUE(stream.good());
        stream >> original;
    }
    for (const int32_t parentIndex : {2, 4}) {
        SCOPED_TRACE(parentIndex);
        nlohmann::json nested = original;
        nested["nodes"][0]["children"] = nlohmann::json::array({2, 3, 4});
        nested["nodes"][parentIndex]["children"] = nlohmann::json::array({1});
        const auto nestedPath = directory / ("geometry_ancestor_" + std::to_string(parentIndex) + ".gltf");
        writeTextFile(nestedPath, nested.dump(2));

        Scene scene;
        ASSERT_TRUE(scene.load(nestedPath)) << scene.lastLoadResult().error;
        ASSERT_EQ(scene.renderNodes().size(), 1u);
        EXPECT_EQ(scene.geometryTransformRevision(), 0u);
        const float4x4 originalWorld = scene.renderNodes()[0].worldMatrix;
        const float4x4 originalParent = scene.nodes()[parentIndex].localMatrix;
        float4x4 movedParent = originalParent;
        movedParent.a03 += 5.0f;
        ASSERT_TRUE(scene.setNodeLocalMatrix(parentIndex, movedParent));
        EXPECT_EQ(scene.geometryTransformRevision(), scene.transformRevision());
        EXPECT_GT(scene.geometryTransformRevision(), 0u);
        EXPECT_FLOAT_EQ(scene.renderNodes()[0].worldMatrix.a03, originalWorld.a03 + 5.0f);
        const uint64_t movedRevision = scene.geometryTransformRevision();
        ASSERT_TRUE(scene.setNodeLocalMatrix(parentIndex, originalParent));
        EXPECT_GT(scene.geometryTransformRevision(), movedRevision);
        EXPECT_TRUE(matrixNearlyEqual(scene.renderNodes()[0].worldMatrix, originalWorld));
    }
}

void testMutableSceneVisibility(const std::filesystem::path& directory)
{
    const std::filesystem::path gltfPath = writeFullScene(directory);
    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(gltfPath)) << scene.lastLoadResult().error;
    ASSERT_EQ(scene.nodes().size(), 5u);
    ASSERT_EQ(scene.renderNodes().size(), 1u);

    const metallic::scene::SceneEntity rootObject = scene.objectForNode(0).entity();
    const metallic::scene::SceneEntity meshObject = scene.objectForNode(1).entity();
    const uint64_t initialVisibilityRevision = scene.visibilityRevision();
    const uint64_t initialStructuralRevision = scene.sceneGraph().structuralRevision();
    const uint64_t initialTransformRevision = scene.transformRevision();

    ASSERT_TRUE(scene.setObjectVisible(rootObject, false));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 1u);
    EXPECT_EQ(scene.sceneGraph().structuralRevision(), initialStructuralRevision);
    EXPECT_EQ(scene.transformRevision(), initialTransformRevision);
    EXPECT_FALSE(scene.nodes()[0].visible);
    EXPECT_FALSE(scene.nodes()[1].visible);
    EXPECT_FALSE(scene.renderNodes()[0].visible);
    EXPECT_FALSE(
        scene.objectForNode(0).getComponent<metallic::scene::VisibilityComponent>().worldVisible);
    EXPECT_FALSE(
        scene.objectForNode(1).getComponent<metallic::scene::VisibilityComponent>().worldVisible);

    EXPECT_FALSE(scene.setObjectVisible(rootObject, false));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 1u);

    ASSERT_TRUE(scene.setObjectVisible(rootObject, true));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 2u);
    EXPECT_TRUE(scene.nodes()[0].visible);
    EXPECT_TRUE(scene.nodes()[1].visible);
    EXPECT_TRUE(scene.renderNodes()[0].visible);

    ASSERT_TRUE(scene.setObjectVisible(meshObject, false));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 3u);
    EXPECT_TRUE(scene.nodes()[0].visible);
    EXPECT_FALSE(scene.nodes()[1].visible);
    EXPECT_FALSE(scene.renderNodes()[0].visible);
    EXPECT_TRUE(
        scene.objectForNode(0).getComponent<metallic::scene::VisibilityComponent>().localVisible);
    EXPECT_FALSE(
        scene.objectForNode(1).getComponent<metallic::scene::VisibilityComponent>().localVisible);
    EXPECT_EQ(scene.sceneGraph().structuralRevision(), initialStructuralRevision);
    EXPECT_EQ(scene.transformRevision(), initialTransformRevision);

    EXPECT_FALSE(scene.setObjectVisible(metallic::scene::kNullSceneEntity, true));
    EXPECT_EQ(scene.visibilityRevision(), initialVisibilityRevision + 3u);
}

void testSceneDocumentRoundTrip(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory = baseDirectory / "scene_document";
    std::filesystem::create_directories(directory);
    const std::filesystem::path gltfPath = writeFullScene(directory);
    const std::filesystem::path sidecarPath =
        metallic::scene::SceneDocument::sidecarPathForSource(gltfPath);
    std::error_code cleanupError;
    std::filesystem::remove(sidecarPath, cleanupError);
    std::filesystem::remove(sidecarPath.string() + ".tmp", cleanupError);

    metallic::scene::SceneDocument unsavedDocument;
    ASSERT_TRUE(unsavedDocument.load(gltfPath)) << unsavedDocument.lastLoadResult().error;
    float4x4 discarded = unsavedDocument.nodes()[1].localMatrix;
    discarded.a03 += 25.0f;
    ASSERT_TRUE(unsavedDocument.setObjectLocalMatrix(
        unsavedDocument.objectForNode(1).entity(),
        discarded));
    ASSERT_TRUE(unsavedDocument.dirty());
    std::string revertMessage;
    ASSERT_TRUE(unsavedDocument.revert(revertMessage)) << revertMessage;
    EXPECT_FALSE(unsavedDocument.dirty());
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        unsavedDocument.nodes()[1].localMatrix,
        unsavedDocument.nodes()[1].authoredLocalMatrix));

    const std::filesystem::path failedRevertDirectory = baseDirectory / "failed_scene_revert";
    std::filesystem::create_directories(failedRevertDirectory);
    const std::filesystem::path failedRevertSource = writeFullScene(failedRevertDirectory);
    metallic::scene::SceneDocument preservedDocument;
    ASSERT_TRUE(preservedDocument.load(failedRevertSource))
        << preservedDocument.lastLoadResult().error;
    float4x4 preservedEdit = preservedDocument.nodes()[1].localMatrix;
    preservedEdit.a13 += 17.0f;
    ASSERT_TRUE(preservedDocument.setObjectLocalMatrix(
        preservedDocument.objectForNode(1).entity(),
        preservedEdit));
    ASSERT_TRUE(std::filesystem::remove(failedRevertSource));
    std::string failedRevertMessage;
    EXPECT_FALSE(preservedDocument.revert(failedRevertMessage));
    EXPECT_TRUE(preservedDocument.valid());
    EXPECT_TRUE(preservedDocument.dirty());
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        preservedDocument.nodes()[1].localMatrix,
        preservedEdit));

    metallic::scene::SceneDocument document;
    ASSERT_TRUE(document.load(gltfPath)) << document.lastLoadResult().error;
    EXPECT_FALSE(document.dirty());
    float4x4 edited = document.nodes()[1].localMatrix;
    edited.a03 = 9.0f;
    const metallic::scene::ConstSceneObject editedObject = document.objectForNode(1);
    const metallic::scene::RelationshipComponent& relationship =
        editedObject.getComponent<metallic::scene::RelationshipComponent>();
    ASSERT_NE(relationship.parent, metallic::scene::kNullSceneEntity);
    const float4x4 editedWorld =
        document.sceneGraph().object(relationship.parent)
            .getComponent<metallic::scene::TransformComponent>().worldMatrix * edited;
    EXPECT_TRUE(document.setObjectWorldMatrix(editedObject.entity(), editedWorld));
    EXPECT_TRUE(document.dirty());
    const std::filesystem::path environmentPath = directory / "lighting" / "studio.hdr";
    std::filesystem::create_directories(environmentPath.parent_path());
    writeTextFile(environmentPath, "test environment placeholder");
    EXPECT_TRUE(document.setEnvironment(metallic::scene::EnvironmentSettings{
        .enabled = true,
        .path = environmentPath,
        .intensity = 2.5f,
        .rotationDegrees = 37.0f,
        .visible = false,
        .sourceColorSpace = metallic::render::kACEScg,
    }));
    EXPECT_TRUE(document.dirty());
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    EXPECT_FALSE(document.dirty());
    EXPECT_TRUE(std::filesystem::exists(sidecarPath));

    nlohmann::json saved;
    {
        std::ifstream stream(sidecarPath, std::ios::binary);
        stream >> saved;
    }
    ASSERT_EQ(saved.value("version", 0), 3);
    ASSERT_TRUE(saved.contains("nodes"));
    ASSERT_EQ(saved["nodes"].size(), 1u);
    EXPECT_EQ(saved["nodes"][0].value("nodeIndex", -1), 1);
    EXPECT_EQ(saved["nodes"][0].value("sourceName", std::string{}), "Mesh Node");
    ASSERT_TRUE(saved.contains("world"));
    ASSERT_TRUE(saved["world"].contains("environment"));
    const nlohmann::json& savedEnvironment = saved["world"]["environment"];
    EXPECT_EQ(savedEnvironment.value("path", std::string{}), "lighting/studio.hdr");
    EXPECT_FLOAT_EQ(savedEnvironment.value("intensity", 0.0f), 2.5f);
    EXPECT_FLOAT_EQ(savedEnvironment.value("rotationDegrees", 0.0f), 37.0f);
    EXPECT_FALSE(savedEnvironment.value("visible", true));
    EXPECT_EQ(savedEnvironment.value("colorSpace", std::string{}), "acescg");

    metallic::scene::SceneDocument autoDiscovered;
    ASSERT_TRUE(autoDiscovered.load(gltfPath)) << autoDiscovered.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(autoDiscovered.nodes()[1].localMatrix, edited));
    EXPECT_FALSE(autoDiscovered.dirty());
    EXPECT_TRUE(autoDiscovered.hasEnvironmentSettings());
    EXPECT_EQ(
        std::filesystem::weakly_canonical(autoDiscovered.environment().path),
        std::filesystem::weakly_canonical(environmentPath));
    EXPECT_FLOAT_EQ(autoDiscovered.environment().intensity, 2.5f);
    EXPECT_FLOAT_EQ(autoDiscovered.environment().rotationDegrees, 37.0f);
    EXPECT_FALSE(autoDiscovered.environment().visible);
    EXPECT_EQ(autoDiscovered.environment().sourceColorSpace, metallic::render::kACEScg);
    EXPECT_TRUE(autoDiscovered.environment().sourceColorSpaceExplicit);

    metallic::scene::SceneDocument directlyOpened;
    ASSERT_TRUE(directlyOpened.load(sidecarPath)) << directlyOpened.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(directlyOpened.nodes()[1].localMatrix, edited));
    EXPECT_EQ(
        std::filesystem::weakly_canonical(directlyOpened.sourcePath()),
        std::filesystem::weakly_canonical(gltfPath));

    const nlohmann::json validSaved = saved;
    nlohmann::json versionTwo = validSaved;
    versionTwo["version"] = 2;
    writeTextFile(sidecarPath, versionTwo.dump(2));
    metallic::scene::SceneDocument versionTwoDocument;
    ASSERT_TRUE(versionTwoDocument.load(gltfPath)) << versionTwoDocument.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        versionTwoDocument.nodes()[1].localMatrix,
        edited));
    EXPECT_TRUE(versionTwoDocument.hasEnvironmentSettings());

    nlohmann::json versionOne = validSaved;
    versionOne["version"] = 1;
    versionOne.erase("world");
    writeTextFile(sidecarPath, versionOne.dump(2));
    metallic::scene::SceneDocument versionOneDocument;
    ASSERT_TRUE(versionOneDocument.load(gltfPath)) << versionOneDocument.lastLoadResult().error;
    EXPECT_FALSE(versionOneDocument.hasEnvironmentSettings());
    EXPECT_TRUE(versionOneDocument.environment().path.empty());

    saved = validSaved;
    nlohmann::json outOfRangeOverride = saved["nodes"][0];
    outOfRangeOverride["nodeIndex"] = 9999;
    saved["nodes"].push_back(std::move(outOfRangeOverride));
    writeTextFile(sidecarPath, saved.dump(2));
    metallic::scene::SceneDocument partiallyApplied;
    ASSERT_TRUE(partiallyApplied.load(gltfPath)) << partiallyApplied.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(partiallyApplied.nodes()[1].localMatrix, edited));
    EXPECT_NE(partiallyApplied.documentWarning().find("out-of-range"), std::string::npos);

    saved = validSaved;
    saved["source"] = "other.gltf";
    writeTextFile(sidecarPath, saved.dump(2));
    metallic::scene::SceneDocument wrongSource;
    EXPECT_FALSE(wrongSource.load(gltfPath));
    EXPECT_NE(wrongSource.documentWarning().find("does not match"), std::string::npos);

    saved = validSaved;
    saved["nodes"][0]["sourceName"] = "Renamed In Source";
    writeTextFile(sidecarPath, saved.dump(2));
    metallic::scene::SceneDocument mismatched;
    ASSERT_TRUE(mismatched.load(gltfPath)) << mismatched.lastLoadResult().error;
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        mismatched.nodes()[1].localMatrix,
        mismatched.nodes()[1].authoredLocalMatrix));
    EXPECT_NE(mismatched.documentWarning().find("sourceName"), std::string::npos);
}

void testSceneDocumentPropertyRoundTrip(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory = baseDirectory / "scene_property_document";
    std::filesystem::create_directories(directory);
    const std::filesystem::path gltfPath = writeEditablePropertiesScene(directory);
    const std::filesystem::path sidecarPath =
        metallic::scene::SceneDocument::sidecarPathForSource(gltfPath);
    std::error_code cleanupError;
    std::filesystem::remove(sidecarPath, cleanupError);
    std::filesystem::remove(sidecarPath.string() + ".tmp", cleanupError);

    metallic::scene::SceneDocument document;
    ASSERT_TRUE(document.load(gltfPath)) << document.lastLoadResult().error;
    ASSERT_EQ(document.cameras().size(), 2u);
    ASSERT_EQ(document.lights().size(), 1u);

    constexpr int32_t kPerspectiveNodeIndex = 0;
    constexpr int32_t kOrthographicNodeIndex = 1;
    constexpr int32_t kLightNodeIndex = 2;
    const metallic::scene::ConstSceneObject perspectiveObject =
        document.objectForNode(kPerspectiveNodeIndex);
    const metallic::scene::ConstSceneObject orthographicObject =
        document.objectForNode(kOrthographicNodeIndex);
    const metallic::scene::ConstSceneObject lightObject =
        document.objectForNode(kLightNodeIndex);
    ASSERT_TRUE(perspectiveObject);
    ASSERT_TRUE(orthographicObject);
    ASSERT_TRUE(lightObject);

    const metallic::scene::CameraComponent& perspectiveComponent =
        perspectiveObject.getComponent<metallic::scene::CameraComponent>();
    const metallic::scene::CameraComponent& orthographicComponent =
        orthographicObject.getComponent<metallic::scene::CameraComponent>();
    const metallic::scene::LightComponent& lightComponent =
        lightObject.getComponent<metallic::scene::LightComponent>();
    const metallic::scene::CameraProperties authoredPerspective =
        perspectiveComponent.authoredProperties;
    const metallic::scene::CameraProperties authoredOrthographic =
        orthographicComponent.authoredProperties;
    const metallic::scene::LightProperties authoredLight = lightComponent.authoredProperties;
    expectCameraProperties(
        perspectiveComponent.properties,
        authoredPerspective,
        "initial perspective component");
    expectCameraProperties(
        orthographicComponent.properties,
        authoredOrthographic,
        "initial orthographic component");
    expectLightProperties(lightComponent.properties, authoredLight, "initial light component");

    const uint64_t initialContentRevision = document.sceneGraph().contentRevision();
    const uint64_t initialTransformRevision = document.transformRevision();

    metallic::scene::CameraProperties invalidPerspective = authoredPerspective;
    invalidPerspective.znear = 0.0;
    EXPECT_FALSE(document.setObjectCameraProperties(
        perspectiveObject.entity(),
        invalidPerspective));
    metallic::scene::CameraProperties unsupportedPerspective = authoredPerspective;
    unsupportedPerspective.yfov += 0.1;
    unsupportedPerspective.xmag += 0.0000005;
    EXPECT_FALSE(document.setObjectCameraProperties(
        perspectiveObject.entity(),
        unsupportedPerspective));
    metallic::scene::LightProperties invalidLight = authoredLight;
    invalidLight.innerConeAngle = invalidLight.outerConeAngle;
    EXPECT_FALSE(document.setObjectLightProperties(lightObject.entity(), invalidLight));
    EXPECT_FALSE(document.setObjectCameraProperties(lightObject.entity(), authoredPerspective));
    EXPECT_FALSE(document.setObjectLightProperties(
        perspectiveObject.entity(),
        authoredLight));
    EXPECT_FALSE(document.dirty());
    EXPECT_EQ(document.sceneGraph().contentRevision(), initialContentRevision);
    EXPECT_EQ(document.transformRevision(), initialTransformRevision);
    expectCameraProperties(
        perspectiveComponent.properties,
        authoredPerspective,
        "rejected perspective component");
    expectLightProperties(lightComponent.properties, authoredLight, "rejected light component");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(perspectiveComponent.renderCameraIndex)],
        authoredPerspective,
        "rejected perspective snapshot");
    expectLightSnapshot(
        document.lights()[static_cast<size_t>(lightComponent.renderLightIndex)],
        authoredLight,
        "rejected light snapshot");

    metallic::scene::CameraProperties editedPerspective = authoredPerspective;
    editedPerspective.yfov = 1.1;
    editedPerspective.aspectRatio = 1.5;
    editedPerspective.znear = 0.25;
    editedPerspective.zfar = 500.0;
    metallic::scene::CameraProperties editedOrthographic = authoredOrthographic;
    editedOrthographic.xmag = 8.0;
    editedOrthographic.ymag = 6.0;
    editedOrthographic.znear = 0.05;
    editedOrthographic.zfar = 90.0;
    metallic::scene::LightProperties editedLight = authoredLight;
    editedLight.color = float3(0.2f, 0.4f, 0.8f);
    editedLight.intensity = 12.5;
    editedLight.range = 25.0;
    editedLight.innerConeAngle = 0.2;
    editedLight.outerConeAngle = 1.57079632679489661923;
    editedLight.sourceRadius = 0.125;
    EXPECT_DOUBLE_EQ(authoredLight.volumetricScatteringIntensity, 1.0);
    EXPECT_FALSE(authoredLight.castVolumetricShadow);
    editedLight.volumetricScatteringIntensity = 2.5;
    editedLight.castVolumetricShadow = true;

    ASSERT_TRUE(document.setObjectCameraProperties(
        perspectiveObject.entity(),
        editedPerspective));
    EXPECT_EQ(
        document.sceneGraph().contentRevision(),
        initialContentRevision + 1u);
    expectCameraProperties(
        perspectiveComponent.properties,
        editedPerspective,
        "immediate perspective component");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(perspectiveComponent.renderCameraIndex)],
        editedPerspective,
        "immediate perspective snapshot");
    ASSERT_TRUE(document.setObjectCameraProperties(
        orthographicObject.entity(),
        editedOrthographic));
    EXPECT_EQ(
        document.sceneGraph().contentRevision(),
        initialContentRevision + 2u);
    expectCameraProperties(
        orthographicComponent.properties,
        editedOrthographic,
        "immediate orthographic component");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(orthographicComponent.renderCameraIndex)],
        editedOrthographic,
        "immediate orthographic snapshot");
    ASSERT_TRUE(document.setObjectLightProperties(lightObject.entity(), editedLight));
    EXPECT_EQ(
        document.sceneGraph().contentRevision(),
        initialContentRevision + 3u);
    expectLightProperties(
        lightComponent.properties,
        editedLight,
        "immediate light component");
    expectLightSnapshot(
        document.lights()[static_cast<size_t>(lightComponent.renderLightIndex)],
        editedLight,
        "immediate light snapshot");
    EXPECT_TRUE(document.dirty());
    EXPECT_EQ(document.transformRevision(), initialTransformRevision);
    EXPECT_EQ(
        document.sceneGraph().contentRevision(),
        initialContentRevision + 3u);
    expectCameraProperties(
        perspectiveComponent.properties,
        editedPerspective,
        "edited perspective component");
    expectCameraProperties(
        orthographicComponent.properties,
        editedOrthographic,
        "edited orthographic component");
    expectLightProperties(lightComponent.properties, editedLight, "edited light component");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(perspectiveComponent.renderCameraIndex)],
        editedPerspective,
        "edited perspective snapshot");
    expectCameraSnapshot(
        document.cameras()[static_cast<size_t>(orthographicComponent.renderCameraIndex)],
        editedOrthographic,
        "edited orthographic snapshot");
    expectLightSnapshot(
        document.lights()[static_cast<size_t>(lightComponent.renderLightIndex)],
        editedLight,
        "edited light snapshot");
    expectCameraProperties(
        perspectiveComponent.authoredProperties,
        authoredPerspective,
        "preserved authored perspective");
    expectCameraProperties(
        orthographicComponent.authoredProperties,
        authoredOrthographic,
        "preserved authored orthographic");
    expectLightProperties(
        lightComponent.authoredProperties,
        authoredLight,
        "preserved authored light");

    std::string saveMessage;
    ASSERT_TRUE(document.save(saveMessage)) << saveMessage;
    EXPECT_FALSE(document.dirty());
    ASSERT_TRUE(std::filesystem::exists(sidecarPath));

    nlohmann::json saved;
    {
        std::ifstream stream(sidecarPath, std::ios::binary);
        stream >> saved;
    }
    ASSERT_EQ(saved.value("version", 0), 3);
    ASSERT_TRUE(saved.contains("nodes"));
    ASSERT_TRUE(saved["nodes"].is_array());
    ASSERT_EQ(saved["nodes"].size(), 3u);
    const auto findOverride = [&](int32_t nodeIndex) -> const nlohmann::json* {
        for (const nlohmann::json& value : saved["nodes"]) {
            if (value.is_object() && value.value("nodeIndex", -1) == nodeIndex) {
                return &value;
            }
        }
        return nullptr;
    };

    const nlohmann::json* savedPerspective = findOverride(kPerspectiveNodeIndex);
    const nlohmann::json* savedOrthographic = findOverride(kOrthographicNodeIndex);
    const nlohmann::json* savedLight = findOverride(kLightNodeIndex);
    ASSERT_NE(savedPerspective, nullptr);
    ASSERT_NE(savedOrthographic, nullptr);
    ASSERT_NE(savedLight, nullptr);
    EXPECT_FALSE(savedPerspective->contains("localMatrix"));
    EXPECT_FALSE(savedOrthographic->contains("localMatrix"));
    EXPECT_FALSE(savedLight->contains("localMatrix"));
    ASSERT_TRUE(savedPerspective->contains("camera"));
    ASSERT_TRUE(savedOrthographic->contains("camera"));
    ASSERT_TRUE(savedLight->contains("light"));
    const nlohmann::json& savedPerspectiveCamera = (*savedPerspective)["camera"];
    EXPECT_EQ(savedPerspectiveCamera.value("type", std::string{}), "perspective");
    EXPECT_DOUBLE_EQ(savedPerspectiveCamera.value("yfov", 0.0), editedPerspective.yfov);
    EXPECT_DOUBLE_EQ(
        savedPerspectiveCamera.value("aspectRatio", 0.0),
        editedPerspective.aspectRatio);
    EXPECT_DOUBLE_EQ(savedPerspectiveCamera.value("znear", 0.0), editedPerspective.znear);
    EXPECT_DOUBLE_EQ(savedPerspectiveCamera.value("zfar", 0.0), editedPerspective.zfar);
    EXPECT_FALSE(savedPerspectiveCamera.contains("xmag"));
    EXPECT_FALSE(savedPerspectiveCamera.contains("ymag"));
    const nlohmann::json& savedOrthographicCamera = (*savedOrthographic)["camera"];
    EXPECT_EQ(savedOrthographicCamera.value("type", std::string{}), "orthographic");
    EXPECT_DOUBLE_EQ(savedOrthographicCamera.value("xmag", 0.0), editedOrthographic.xmag);
    EXPECT_DOUBLE_EQ(savedOrthographicCamera.value("ymag", 0.0), editedOrthographic.ymag);
    EXPECT_DOUBLE_EQ(
        savedOrthographicCamera.value("znear", 0.0),
        editedOrthographic.znear);
    EXPECT_DOUBLE_EQ(savedOrthographicCamera.value("zfar", 0.0), editedOrthographic.zfar);
    EXPECT_FALSE(savedOrthographicCamera.contains("yfov"));
    EXPECT_FALSE(savedOrthographicCamera.contains("aspectRatio"));
    const nlohmann::json& savedLightProperties = (*savedLight)["light"];
    EXPECT_EQ(savedLightProperties.value("type", std::string{}), "spot");
    ASSERT_TRUE(savedLightProperties.contains("color"));
    ASSERT_EQ(savedLightProperties["color"].size(), 3u);
    EXPECT_FLOAT_EQ(savedLightProperties["color"][0].get<float>(), editedLight.color.x);
    EXPECT_FLOAT_EQ(savedLightProperties["color"][1].get<float>(), editedLight.color.y);
    EXPECT_FLOAT_EQ(savedLightProperties["color"][2].get<float>(), editedLight.color.z);
    EXPECT_DOUBLE_EQ(savedLightProperties.value("intensity", 0.0), editedLight.intensity);
    EXPECT_DOUBLE_EQ(savedLightProperties.value("range", 0.0), editedLight.range);
    EXPECT_DOUBLE_EQ(savedLightProperties.value("sourceRadius", 0.0), editedLight.sourceRadius);
    EXPECT_DOUBLE_EQ(savedLightProperties.at("volumetricScatteringIntensity").get<double>(),
        editedLight.volumetricScatteringIntensity);
    EXPECT_TRUE(savedLightProperties.at("castVolumetricShadow").get<bool>());
    EXPECT_DOUBLE_EQ(
        savedLightProperties.value("innerConeAngle", 0.0),
        editedLight.innerConeAngle);
    EXPECT_DOUBLE_EQ(
        savedLightProperties.value("outerConeAngle", 0.0),
        editedLight.outerConeAngle);

    const auto expectPersistedProperties = [&](const metallic::scene::SceneDocument& loaded) {
        const metallic::scene::ConstSceneObject loadedPerspective =
            loaded.objectForNode(kPerspectiveNodeIndex);
        const metallic::scene::ConstSceneObject loadedOrthographic =
            loaded.objectForNode(kOrthographicNodeIndex);
        const metallic::scene::ConstSceneObject loadedLight =
            loaded.objectForNode(kLightNodeIndex);
        ASSERT_TRUE(loadedPerspective);
        ASSERT_TRUE(loadedOrthographic);
        ASSERT_TRUE(loadedLight);
        const metallic::scene::CameraComponent& loadedPerspectiveComponent =
            loadedPerspective.getComponent<metallic::scene::CameraComponent>();
        const metallic::scene::CameraComponent& loadedOrthographicComponent =
            loadedOrthographic.getComponent<metallic::scene::CameraComponent>();
        const metallic::scene::LightComponent& loadedLightComponent =
            loadedLight.getComponent<metallic::scene::LightComponent>();
        expectCameraProperties(
            loadedPerspectiveComponent.properties,
            editedPerspective,
            "reloaded perspective component");
        expectCameraProperties(
            loadedOrthographicComponent.properties,
            editedOrthographic,
            "reloaded orthographic component");
        expectLightProperties(
            loadedLightComponent.properties,
            editedLight,
            "reloaded light component");
        expectCameraSnapshot(
            loaded.cameras()[static_cast<size_t>(
                loadedPerspectiveComponent.renderCameraIndex)],
            editedPerspective,
            "reloaded perspective snapshot");
        expectCameraSnapshot(
            loaded.cameras()[static_cast<size_t>(
                loadedOrthographicComponent.renderCameraIndex)],
            editedOrthographic,
            "reloaded orthographic snapshot");
        expectLightSnapshot(
            loaded.lights()[static_cast<size_t>(loadedLightComponent.renderLightIndex)],
            editedLight,
            "reloaded light snapshot");
        EXPECT_FALSE(loaded.dirty());
    };

    metallic::scene::SceneDocument autoDiscovered;
    ASSERT_TRUE(autoDiscovered.load(gltfPath)) << autoDiscovered.lastLoadResult().error;
    expectPersistedProperties(autoDiscovered);

    metallic::scene::SceneDocument directlyOpened;
    ASSERT_TRUE(directlyOpened.load(sidecarPath)) << directlyOpened.lastLoadResult().error;
    expectPersistedProperties(directlyOpened);
    auto shadowOnlyEdit = editedLight;
    shadowOnlyEdit.castVolumetricShadow = false;
    const auto loadedLight = directlyOpened.objectForNode(kLightNodeIndex);
    ASSERT_TRUE(directlyOpened.setObjectLightProperties(loadedLight.entity(), shadowOnlyEdit));
    EXPECT_FALSE(directlyOpened.lights()[loadedLight.getComponent<metallic::scene::LightComponent>().renderLightIndex]
        .castVolumetricShadow);

    metallic::scene::CameraProperties unsavedPerspective = editedPerspective;
    unsavedPerspective.yfov = 0.9;
    const metallic::scene::SceneEntity autoPerspectiveObject =
        autoDiscovered.objectForNode(kPerspectiveNodeIndex).entity();
    ASSERT_TRUE(autoDiscovered.setObjectCameraProperties(
        autoPerspectiveObject,
        unsavedPerspective));
    EXPECT_TRUE(autoDiscovered.dirty());
    std::string revertMessage;
    ASSERT_TRUE(autoDiscovered.revert(revertMessage)) << revertMessage;
    expectPersistedProperties(autoDiscovered);

    const std::filesystem::path fallbackDirectory = directory / "fallback";
    std::filesystem::create_directories(fallbackDirectory);
    const std::filesystem::path fallbackPath = writeFallbackScene(fallbackDirectory);
    const std::filesystem::path fallbackSidecar =
        metallic::scene::SceneDocument::sidecarPathForSource(fallbackPath);
    std::filesystem::remove(fallbackSidecar, cleanupError);
    std::filesystem::remove(fallbackSidecar.string() + ".tmp", cleanupError);
    metallic::scene::SceneDocument fallbackDocument;
    ASSERT_TRUE(fallbackDocument.load(fallbackPath))
        << fallbackDocument.lastLoadResult().error;
    ASSERT_EQ(fallbackDocument.cameras().size(), 1u);
    const metallic::scene::RenderCamera fallbackSnapshot = fallbackDocument.cameras().front();
    const metallic::scene::ConstSceneObject fallbackObject =
        fallbackDocument.sceneGraph().object(fallbackSnapshot.object);
    ASSERT_TRUE(fallbackObject);
    EXPECT_TRUE(fallbackObject.hasComponent<metallic::scene::GeneratedComponent>());
    EXPECT_FALSE(fallbackObject.hasComponent<metallic::scene::SourceNodeComponent>());
    const metallic::scene::CameraComponent& fallbackComponent =
        fallbackObject.getComponent<metallic::scene::CameraComponent>();
    const metallic::scene::CameraProperties fallbackOriginal = fallbackComponent.properties;
    metallic::scene::CameraProperties fallbackEdit = fallbackComponent.properties;
    fallbackEdit.yfov *= 0.8;
    const uint64_t fallbackContentRevision =
        fallbackDocument.sceneGraph().contentRevision();
    const uint64_t fallbackTransformRevision = fallbackDocument.transformRevision();
    EXPECT_FALSE(fallbackDocument.setObjectCameraProperties(
        fallbackObject.entity(),
        fallbackEdit));
    EXPECT_FALSE(fallbackDocument.dirty());
    EXPECT_EQ(
        fallbackDocument.sceneGraph().contentRevision(),
        fallbackContentRevision);
    EXPECT_EQ(fallbackDocument.transformRevision(), fallbackTransformRevision);
    expectCameraProperties(
        fallbackComponent.properties,
        fallbackOriginal,
        "generated fallback component");
    expectCameraSnapshot(
        fallbackDocument.cameras().front(),
        fallbackComponent.properties,
        "generated fallback snapshot");
}

void testCompositeSceneDocumentRoundTrip(const std::filesystem::path& baseDirectory)
{
    const std::filesystem::path directory = baseDirectory / "composite_scene_document";
    const std::filesystem::path sourceADirectory = directory / "source_a";
    const std::filesystem::path sourceBDirectory = directory / "source_b";
    std::filesystem::create_directories(sourceADirectory);
    std::filesystem::create_directories(sourceBDirectory);
    const std::filesystem::path sourceAPath = writeFullScene(sourceADirectory);
    const std::filesystem::path sourceBPath = writeFullScene(sourceBDirectory);
    const std::filesystem::path documentPath = directory / "world.metallic_scene.json";

    const auto serializeMatrix = [](const float4x4& matrix) {
        nlohmann::json value = nlohmann::json::array();
        for (const float component : matrix.a) {
            value.push_back(component);
        }
        return value;
    };
    float4x4 sourceBMount = float4x4::Identity();
    sourceBMount.SetupByTranslation(float3(20.0f, 0.0f, 0.0f));
    float4x4 sourceBMeshOverride = float4x4::Identity();
    sourceBMeshOverride.SetupByTranslation(float3(8.0f, 4.0f, 0.0f));
    nlohmann::json manifest{
        {"version", 4},
        {"sources", {
            {
                {"id", "source-a"},
                {"path", "source_a/scene.gltf"},
                {"mountMatrix", serializeMatrix(float4x4::Identity())},
                {"enabled", true},
            },
            {
                {"id", "source-b"},
                {"path", "source_b/scene.gltf"},
                {"mountMatrix", serializeMatrix(sourceBMount)},
                {"enabled", true},
            },
        }},
        {"nodes", {
            {
                {"sourceId", "source-b"},
                {"nodeIndex", 1},
                {"sourceName", "Mesh Node"},
                {"localMatrix", serializeMatrix(sourceBMeshOverride)},
            },
        }},
        {"world", {
            {"environment", {
                {"enabled", true},
                {"path", ""},
                {"intensity", 1.5f},
                {"rotationDegrees", 15.0f},
                {"visible", true},
            }},
        }},
    };
    writeTextFile(documentPath, manifest.dump(2));

    metallic::scene::SceneDocument document;
    ASSERT_TRUE(document.load(documentPath))
        << (document.documentWarning().empty()
                ? document.lastLoadResult().error
                : document.documentWarning());
    EXPECT_TRUE(document.sidecarLoaded());
    EXPECT_FALSE(document.dirty());
    ASSERT_EQ(document.sources().size(), 2u);
    EXPECT_EQ(document.sources()[0].id, "source-a");
    EXPECT_EQ(document.sources()[1].id, "source-b");
    EXPECT_EQ(
        std::filesystem::weakly_canonical(document.sourcePath()),
        std::filesystem::weakly_canonical(documentPath));
    EXPECT_EQ(
        std::filesystem::weakly_canonical(document.filename()),
        std::filesystem::weakly_canonical(documentPath));

    const metallic::scene::ConstSceneObject sourceAMesh =
        document.objectForSourceNode("source-a", 1);
    const metallic::scene::ConstSceneObject sourceBMesh =
        document.objectForSourceNode("source-b", 1);
    ASSERT_TRUE(sourceAMesh);
    ASSERT_TRUE(sourceBMesh);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        sourceAMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceAMesh.getComponent<metallic::scene::TransformComponent>().authoredLocalMatrix));
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        sourceBMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceBMeshOverride));
    ASSERT_EQ(document.renderNodes().size(), 2u);
    EXPECT_NEAR(document.renderNodes()[0].worldMatrix.a03, 5.0f, 0.0001f);
    EXPECT_NEAR(document.renderNodes()[1].worldMatrix.a03, 29.0f, 0.0001f);
    EXPECT_NEAR(document.renderNodes()[1].worldMatrix.a13, 6.0f, 0.0001f);
    const uint64_t visibilityRevision = document.visibilityRevision();
    ASSERT_TRUE(document.setSourceEnabled("source-b", false));
    EXPECT_TRUE(document.dirty());
    EXPECT_GT(document.visibilityRevision(), visibilityRevision);
    EXPECT_FALSE(document.renderNodes()[1].visible);

    std::string saveMessage;
    ASSERT_TRUE(document.save(saveMessage)) << saveMessage;
    nlohmann::json saved;
    {
        std::ifstream stream(documentPath, std::ios::binary);
        ASSERT_TRUE(stream.good());
        stream >> saved;
    }
    EXPECT_EQ(saved.value("version", 0), 4);
    EXPECT_FALSE(saved.contains("source"));
    ASSERT_TRUE(saved.contains("sources"));
    ASSERT_EQ(saved["sources"].size(), 2u);
    EXPECT_EQ(saved["sources"][0].value("path", std::string{}), "source_a/scene.gltf");
    EXPECT_EQ(saved["sources"][1].value("path", std::string{}), "source_b/scene.gltf");
    EXPECT_FALSE(saved["sources"][1].value("enabled", true));
    ASSERT_TRUE(saved.contains("nodes"));
    ASSERT_EQ(saved["nodes"].size(), 1u);
    EXPECT_EQ(saved["nodes"][0].value("sourceId", std::string{}), "source-b");
    EXPECT_EQ(saved["nodes"][0].value("nodeIndex", -1), 1);
    EXPECT_EQ(saved["nodes"][0].value("sourceName", std::string{}), "Mesh Node");

    metallic::scene::SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(documentPath))
        << (reloaded.documentWarning().empty()
                ? reloaded.lastLoadResult().error
                : reloaded.documentWarning());
    const metallic::scene::ConstSceneObject reloadedSourceAMesh =
        reloaded.objectForSourceNode("source-a", 1);
    const metallic::scene::ConstSceneObject reloadedSourceBMesh =
        reloaded.objectForSourceNode("source-b", 1);
    ASSERT_TRUE(reloadedSourceAMesh);
    ASSERT_TRUE(reloadedSourceBMesh);
    ASSERT_EQ(reloaded.sources().size(), 2u);
    EXPECT_FALSE(reloaded.sources()[1].enabled);
    ASSERT_EQ(reloaded.renderNodes().size(), 2u);
    EXPECT_FALSE(reloaded.renderNodes()[1].visible);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        reloadedSourceAMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        reloadedSourceAMesh.getComponent<metallic::scene::TransformComponent>().authoredLocalMatrix));
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        reloadedSourceBMesh.getComponent<metallic::scene::TransformComponent>().localMatrix,
        sourceBMeshOverride));

    float4x4 unsavedSourceAMesh =
        reloadedSourceAMesh.getComponent<metallic::scene::TransformComponent>().localMatrix;
    unsavedSourceAMesh.a23 += 3.0f;
    ASSERT_TRUE(reloaded.setObjectLocalMatrix(
        reloadedSourceAMesh.entity(),
        unsavedSourceAMesh));
    ASSERT_TRUE(reloaded.dirty());
    const uint64_t preservedLifetime = reloaded.sceneGraph().lifetimeRevision();
    const metallic::scene::SceneEntity preservedSourceBEntity =
        reloadedSourceBMesh.entity();
    const std::filesystem::path invalidDocumentPath =
        directory / "invalid_world.metallic_scene.json";
    nlohmann::json invalidManifest = saved;
    invalidManifest["sources"][1]["path"] = "missing.gltf";
    writeTextFile(invalidDocumentPath, invalidManifest.dump(2));
    EXPECT_FALSE(reloaded.load(invalidDocumentPath));
    EXPECT_TRUE(reloaded.valid());
    EXPECT_TRUE(reloaded.dirty());
    EXPECT_FALSE(reloaded.documentWarning().empty());
    EXPECT_EQ(reloaded.sceneGraph().lifetimeRevision(), preservedLifetime);
    EXPECT_EQ(
        reloaded.objectForSourceNode("source-b", 1).entity(),
        preservedSourceBEntity);
    EXPECT_TRUE(metallic::scene::matrixNearlyEqual(
        reloaded.objectForSourceNode("source-a", 1)
            .getComponent<metallic::scene::TransformComponent>().localMatrix,
        unsavedSourceAMesh));
}

void testScenePickerBvh(const std::filesystem::path& directory)
{
    const std::filesystem::path scenePath = writeFullScene(directory);
    nlohmann::json gltf;
    {
        std::ifstream stream(scenePath, std::ios::binary);
        stream >> gltf;
    }
    gltf["nodes"].push_back({
        {"name", "Far Mesh Node"},
        {"translation", {4.0f, 0.0f, -5.0f}},
        {"mesh", 0},
    });
    gltf["nodes"][0]["children"].push_back(5);
    writeTextFile(scenePath, gltf.dump(2));

    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(scenePath)) << scene.lastLoadResult().error;
    metallic::scene::ScenePicker picker;
    metallic::scene::ScenePickResult hit = picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(5.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
        });
    ASSERT_TRUE(hit.hit());
    EXPECT_EQ(hit.nodeIndex, 1);
    EXPECT_EQ(hit.object, scene.objectForNode(1).entity());
    EXPECT_EQ(hit.renderPrimitiveIndex, 0);
    EXPECT_EQ(hit.triangleIndex, 0u);
    EXPECT_TRUE(nearlyEqual(hit.distance, 7.0f));

    const metallic::scene::ScenePickResult farHit = picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(5.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
            .minimumDistance = 8.0f,
        });
    ASSERT_TRUE(farHit.hit());
    EXPECT_EQ(farHit.nodeIndex, 5);
    EXPECT_EQ(farHit.object, scene.objectForNode(5).entity());
    EXPECT_TRUE(nearlyEqual(farHit.distance, 12.0f));

    EXPECT_FALSE(picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(5.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
            .maximumDistance = 6.0f,
        }).hit());

    float4x4 movedRoot = scene.nodes()[0].localMatrix;
    movedRoot.a03 += 10.0f;
    ASSERT_TRUE(scene.setNodeLocalMatrix(0, movedRoot));
    EXPECT_FALSE(picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(5.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
        }).hit());
    hit = picker.pick(
        scene,
        metallic::scene::ScenePickRay{
            .origin = float3(15.75f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
        });
    ASSERT_TRUE(hit.hit());
    EXPECT_EQ(hit.nodeIndex, 1);

    metallic::scene::Scene otherScene;
    ASSERT_TRUE(otherScene.load(scene.filename())) << otherScene.lastLoadResult().error;
    float4x4 otherRoot = otherScene.nodes()[0].localMatrix;
    otherRoot.a03 -= 10.0f;
    ASSERT_TRUE(otherScene.setNodeLocalMatrix(0, otherRoot));
    EXPECT_EQ(otherScene.transformRevision(), scene.transformRevision());
    EXPECT_NE(
        otherScene.sceneGraph().lifetimeRevision(),
        scene.sceneGraph().lifetimeRevision());
    hit = picker.pick(
        otherScene,
        metallic::scene::ScenePickRay{
            .origin = float3(-4.25f, 2.25f, 10.0f),
            .direction = float3(0.0f, 0.0f, -1.0f),
        });
    ASSERT_TRUE(hit.hit());
    EXPECT_EQ(hit.nodeIndex, 1);
}

void waitForSceneLoad(metallic::scene::SceneLoadHandle& handle)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    float previousFraction = 0.0f;
    while (!handle.complete() && std::chrono::steady_clock::now() < deadline) {
        const metallic::scene::SceneLoadProgress progress = handle.progress();
        EXPECT_GE(progress.fraction, previousFraction);
        previousFraction = progress.fraction;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(handle.complete());
}

class ImageTaskRecorder final : public metallic::task::ITaskEventSink {
public:
    void onGraphSubmitted(const metallic::task::TaskGraphSnapshot&) override {}

    void onTaskStateChanged(const metallic::task::TaskNodeEvent& event) override
    {
        if (onEvent) {
            onEvent(event);
        }
    }

    void onGraphCompleted(const metallic::task::TaskGraphSnapshot& snapshot) override
    {
        if (snapshot.name == "SceneCPUPayload") {
            std::lock_guard lock(mutex_);
            snapshot_ = snapshot;
            ready_.notify_all();
        }
    }

    metallic::task::TaskGraphSnapshot waitForPayload()
    {
        std::unique_lock lock(mutex_);
        EXPECT_TRUE(ready_.wait_for(lock, std::chrono::seconds(5), [this] {
            return snapshot_.graphId != 0;
        }));
        return snapshot_;
    }

    std::function<void(const metallic::task::TaskNodeEvent&)> onEvent;

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    metallic::task::TaskGraphSnapshot snapshot_;
};

std::filesystem::path writeImagePipelineScene(
    const std::filesystem::path& directory,
    const std::vector<std::array<uint32_t, 2>>& dimensions)
{
    std::filesystem::create_directories(directory);
    const auto path = writeFullScene(directory);
    nlohmann::json source;
    {
        std::ifstream file(path);
        file >> source;
    }
    source["images"] = nlohmann::json::array();
    for (size_t index = 0; index < dimensions.size(); ++index) {
        const auto [width, height] = dimensions[index];
        const std::string uri = std::to_string(index) + ".ppm";
        std::ofstream file(directory / uri, std::ios::binary);
        file << "P6\n" << width << ' ' << height << "\n255\n";
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const std::array<uint8_t, 3> pixel{
                    static_cast<uint8_t>(x * 8u), static_cast<uint8_t>(y * 16u), 64};
                file.write(reinterpret_cast<const char*>(pixel.data()), pixel.size());
            }
        }
        source["images"].push_back({{"uri", uri}});
    }
    writeTextFile(path, source.dump());
    return path;
}

void testAsyncSceneLoad(const std::filesystem::path& directory)
{
    const auto initialization = metallic::task::initializeTaskSystem({.workerCount = 2});
    ASSERT_TRUE(initialization.has_value()) << initialization.error().message;
    struct ShutdownGuard {
        ~ShutdownGuard() { metallic::task::shutdownTaskSystem(); }
    } shutdownGuard;

    const std::filesystem::path path = writeFullScene(directory);
    metallic::scene::SceneDocument synchronous;
    ASSERT_TRUE(synchronous.load(path)) << synchronous.lastLoadResult().error;
    std::error_code cacheRemoveError;
    std::filesystem::remove(
        std::filesystem::path(path.string() + ".meshlets.bin"),
        cacheRemoveError);

    metallic::scene::SceneLoader loader;
    metallic::scene::SceneLoadHandle handle = loader.request(path);
    ASSERT_TRUE(handle.valid());
    waitForSceneLoad(handle);

    const metallic::scene::SceneLoadProgress progress = handle.progress();
    EXPECT_EQ(progress.status, metallic::scene::SceneLoadStatus::Succeeded);
    EXPECT_EQ(progress.phase, metallic::scene::SceneLoadPhase::Completed);
    EXPECT_FLOAT_EQ(progress.fraction, 1.0f);

    std::unique_ptr<metallic::scene::SceneDocument> loaded = handle.takeResult();
    ASSERT_NE(loaded, nullptr);
    EXPECT_EQ(loaded->nodes().size(), synchronous.nodes().size());
    EXPECT_EQ(loaded->sceneGraph().size(), synchronous.sceneGraph().size());
    const metallic::scene::ConstSceneObject loadedMeshObject = loaded->objectForNode(1);
    ASSERT_TRUE(loadedMeshObject);
    EXPECT_EQ(
        loadedMeshObject.getComponent<metallic::scene::TagComponent>().name,
        "Mesh Node");
    EXPECT_EQ(loaded->renderPrimitives().size(), synchronous.renderPrimitives().size());
    EXPECT_EQ(loaded->stats().triangleCount, synchronous.stats().triangleCount);
    EXPECT_EQ(
        loaded->stats().meshletClusterCount,
        synchronous.stats().meshletClusterCount);
    EXPECT_TRUE(loaded->lastLoadResult().meshletCacheSaved);
    EXPECT_EQ(handle.takeResult(), nullptr);

    const std::filesystem::path compositeDirectory = directory / "async_composite";
    const std::filesystem::path sourceADirectory = compositeDirectory / "source_a";
    const std::filesystem::path sourceBDirectory = compositeDirectory / "source_b";
    std::filesystem::create_directories(sourceADirectory);
    std::filesystem::create_directories(sourceBDirectory);
    writeFullScene(sourceADirectory);
    writeFullScene(sourceBDirectory);
    const std::filesystem::path manifestPath =
        compositeDirectory / "world.metallic_scene.json";
    const auto serializeMatrix = [](const float4x4& matrix) {
        nlohmann::json value = nlohmann::json::array();
        for (const float component : matrix.a) {
            value.push_back(component);
        }
        return value;
    };
    writeTextFile(
        manifestPath,
        nlohmann::json{
            {"version", 4},
            {"sources", {
                {
                    {"id", "source-a"},
                    {"path", "source_a/scene.gltf"},
                    {"mountMatrix", serializeMatrix(float4x4::Identity())},
                    {"enabled", true},
                },
                {
                    {"id", "source-b"},
                    {"path", "source_b/scene.gltf"},
                    {"mountMatrix", serializeMatrix(float4x4::Identity())},
                    {"enabled", true},
                },
            }},
            {"nodes", nlohmann::json::array()},
        }.dump(2));
    std::filesystem::remove(
        std::filesystem::path((sourceADirectory / "scene.gltf").string() +
            ".meshlets.bin"),
        cacheRemoveError);
    std::filesystem::remove(
        std::filesystem::path((sourceBDirectory / "scene.gltf").string() +
            ".meshlets.bin"),
        cacheRemoveError);
    metallic::scene::SceneLoadHandle composite = loader.request(manifestPath);
    waitForSceneLoad(composite);
    std::unique_ptr<metallic::scene::SceneDocument> compositeScene =
        composite.takeResult();
    ASSERT_NE(compositeScene, nullptr);
    EXPECT_EQ(compositeScene->sources().size(), 2u);
    EXPECT_EQ(compositeScene->renderPrimitives().size(), 2u);
    EXPECT_FALSE(compositeScene->hasDeferredMeshlets());
    EXPECT_GT(compositeScene->stats().meshletClusterCount, 0u);
    EXPECT_TRUE(compositeScene->lastLoadResult().meshletCacheSaved);
    const std::filesystem::path sourceACache =
        std::filesystem::path((sourceADirectory / "scene.gltf").string() +
            ".meshlets.bin");
    const std::filesystem::path sourceBCache =
        std::filesystem::path((sourceBDirectory / "scene.gltf").string() +
            ".meshlets.bin");
    EXPECT_TRUE(std::filesystem::exists(sourceACache));
    EXPECT_TRUE(std::filesystem::exists(sourceBCache));

    metallic::scene::Scene cachedSourceA;
    ASSERT_TRUE(cachedSourceA.load(sourceADirectory / "scene.gltf"))
        << cachedSourceA.lastLoadResult().error;
    EXPECT_TRUE(cachedSourceA.lastLoadResult().meshletCacheLoaded);
    metallic::scene::Scene cachedSourceB;
    ASSERT_TRUE(cachedSourceB.load(sourceBDirectory / "scene.gltf"))
        << cachedSourceB.lastLoadResult().error;
    EXPECT_TRUE(cachedSourceB.lastLoadResult().meshletCacheLoaded);
    metallic::scene::SceneDocument cachedComposite;
    ASSERT_TRUE(cachedComposite.load(manifestPath))
        << cachedComposite.documentWarning();
    EXPECT_TRUE(cachedComposite.lastLoadResult().meshletCacheLoaded);

    const std::filesystem::path materialPath = writeMaterialFeatureScene(directory);
    metallic::scene::SceneLoadHandle images = loader.request(
        materialPath,
        metallic::scene::SceneLoadOptions{
            .decodeConcurrency = 2,
            .maxDecodedBytesInFlight = 1,
        });
    waitForSceneLoad(images);
    std::unique_ptr<metallic::scene::SceneDocument> imageScene = images.takeResult();
    ASSERT_NE(imageScene, nullptr);
    ASSERT_EQ(imageScene->images().size(), 9u);
    for (const metallic::scene::RenderImage& image : imageScene->images()) {
        EXPECT_TRUE(image.decodeAttempted);
    }

#if METALLIC_HAS_OPENUSD
    const std::filesystem::path usdPath = writeUsdFeatureScene(directory);
    metallic::scene::SceneLoadHandle usdImages = loader.request(
        usdPath,
        metallic::scene::SceneLoadOptions{
            .decodeConcurrency = 2,
            .maxDecodedBytesInFlight = 1,
        });
    waitForSceneLoad(usdImages);
    std::unique_ptr<metallic::scene::SceneDocument> usdImageScene =
        usdImages.takeResult();
    ASSERT_NE(usdImageScene, nullptr);
    ASSERT_EQ(usdImageScene->images().size(), 1u);
    const metallic::scene::RenderImage& usdImage = usdImageScene->images().front();
    EXPECT_TRUE(usdImage.decodeAttempted);
    ASSERT_EQ(usdImage.decodedMips.size(), 1u);
    ASSERT_EQ(usdImage.decodedMips.front().pixels.size(), 4u);
    EXPECT_EQ(usdImage.decodedMips.front().pixels[0], 255u);
    EXPECT_EQ(usdImage.decodedMips.front().pixels[1], 192u);
    EXPECT_EQ(usdImage.decodedMips.front().pixels[2], 32u);
    EXPECT_EQ(usdImage.decodedMips.front().pixels[3], 255u);
#endif

    metallic::scene::SceneLoadHandle cancelled = loader.request(path);
    ASSERT_TRUE(cancelled.cancel());
    waitForSceneLoad(cancelled);
    EXPECT_EQ(cancelled.progress().status, metallic::scene::SceneLoadStatus::Cancelled);
    EXPECT_EQ(cancelled.takeResult(), nullptr);
}

} // namespace

#if defined(METALLIC_HAS_RTXCR_GEOMETRY) && METALLIC_HAS_RTXCR_GEOMETRY
TEST(SceneImport, RTXCRClairePonytailDots)
{
    const std::filesystem::path path =
        std::filesystem::path(PROJECT_SOURCE_DIR) /
        "External/RTXCR-Assets/Claire/ponyTail_15vtx.gltf";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "RTXCR-Assets submodule is not initialized";
    }

    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(path)) << scene.lastLoadResult().error;
    ASSERT_EQ(scene.renderPrimitives().size(), 1u);
    ASSERT_EQ(scene.materials().size(), 1u);

    const metallic::scene::RenderPrimitive& primitive = scene.renderPrimitives().front();
    EXPECT_EQ(primitive.mode, 4);
    EXPECT_EQ(primitive.vertexCount, 180648u);
    EXPECT_EQ(primitive.indexCount, 180648u);
    EXPECT_EQ(primitive.triangleCount, 60216u);
    EXPECT_TRUE(primitive.hasAuthoredNormals);
    EXPECT_TRUE(primitive.hasAuthoredTangents);
    EXPECT_TRUE(primitive.localBounds.valid);
    EXPECT_NE(
        scene.lastLoadResult().meshletCachePath.string().find(".cache"),
        std::string::npos);

    const metallic::scene::RenderMaterial& material = scene.materials().front();
    EXPECT_TRUE(material.rtxcrHair);
    EXPECT_TRUE(nearlyEqual(material.rtxcrHairMelanin, 0.98f));
    EXPECT_TRUE(nearlyEqual(material.rtxcrHairLongitudinalRoughness, 0.15f));
    EXPECT_TRUE(nearlyEqual(material.rtxcrHairAzimuthalRoughness, 0.2f));
    EXPECT_TRUE(nearlyEqual(material.rtxcrHairIor, 1.55f));
}
#endif

TEST(SceneImport, FullScene)
{
    testFullSceneImport(prepareOutputDirectory());
}

TEST(SceneImport, USDFeatures)
{
#if !METALLIC_HAS_OPENUSD
    GTEST_SKIP() << "USD import is disabled in this build";
#endif
    testUsdFeatureScene(prepareOutputDirectory());
}

#if !METALLIC_HAS_OPENUSD
TEST(SceneImport, DisabledUSDReportsHowToEnableImport)
{
    using namespace metallic::scene::detail;
    for (const char* extension : {".usd", ".usda", ".usdc", ".usdz", ".USDZ"}) {
        const auto path = std::filesystem::path("scene").replace_extension(extension);
        EXPECT_TRUE(isUsdScenePath(path));
        USDImportedScene imported;
        imported.nodes.emplace_back();
        EXPECT_FALSE(importUsdScene(path, imported));
        EXPECT_TRUE(imported.nodes.empty());
        EXPECT_NE(imported.error.find("METALLIC_ENABLE_OPENUSD=ON"), std::string::npos);
    }
    EXPECT_FALSE(isUsdScenePath("scene.gltf"));
}
#endif

TEST(SceneImport, UsdcBinary)
{
#if !METALLIC_HAS_OPENUSD
    GTEST_SKIP() << "USD import is disabled in this build";
#endif
    const std::filesystem::path path =
        std::filesystem::path(PROJECT_SOURCE_DIR) /
        "External/OpenUSD/extras/usd/examples/wasmFetchResolver/stages/teapots/meshes/teapot.usdc";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "OpenUSD model fixtures are not available";
    }

    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.loadDeferredMeshlets(path, {}))
        << scene.lastLoadResult().error << "\n" << scene.lastLoadResult().warning;
    EXPECT_GT(scene.stats().meshCount, 0u);
    EXPECT_GT(scene.stats().triangleCount, 0u);
}

TEST(SceneImport, UsdzEmbeddedTexture)
{
#if !METALLIC_HAS_OPENUSD
    GTEST_SKIP() << "USD import is disabled in this build";
#endif
    const std::filesystem::path path =
        std::filesystem::path(PROJECT_SOURCE_DIR) /
        "External/OpenUSD/pxr/usd/usdUtils/testenv/"
        "testUsdUtilsCreateNewUsdzPackage/nestedUsdz/combined.usdz";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "OpenUSD model fixtures are not available";
    }

    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.loadDeferredMeshlets(path, {}))
        << scene.lastLoadResult().error << "\n" << scene.lastLoadResult().warning;
    EXPECT_GT(scene.stats().meshCount, 0u);
    EXPECT_GT(scene.stats().triangleCount, 0u);
    ASSERT_FALSE(scene.images().empty());
    EXPECT_TRUE(std::any_of(
        scene.images().begin(),
        scene.images().end(),
        [](const metallic::scene::RenderImage& image) {
            return !image.encodedData.empty();
        }));
}

TEST(SceneImport, SuperSponzaUSDSmoke)
{
#if !METALLIC_HAS_OPENUSD
    GTEST_SKIP() << "USD import is disabled in this build";
#endif
    if (std::getenv("METALLIC_TEST_SUPER_SPONZA_USD") == nullptr) {
        GTEST_SKIP() << "Set METALLIC_TEST_SUPER_SPONZA_USD=1 to run the 436 MB fixture";
    }
    const std::filesystem::path path =
        std::filesystem::path(PROJECT_SOURCE_DIR) /
        "Asset/SuperSponza/NewSponza_Main_USD_Yup_003.usda";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "Super Sponza USD fixture is not available";
    }

    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.loadDeferredMeshlets(path, {}))
        << scene.lastLoadResult().error << "\n" << scene.lastLoadResult().warning;
    EXPECT_EQ(scene.stats().meshCount, 115u);
    EXPECT_EQ(scene.stats().materialCount, 28u);
    EXPECT_EQ(scene.stats().primitiveCount, 405u);
    // Sum(faceVertexCount - 2) over the 115 authored meshes. OpenUSD exposes
    // all authored faces, including 16,209 triangles omitted by the previous backend.
    EXPECT_EQ(scene.stats().triangleCount, 3747022u);
    // The source has 25 base-color, 24 metallic, 24 roughness, 24 normal, and
    // one opacity connection. Metallic packs scalar channels into runtime images.
    EXPECT_EQ(scene.stats().textureCount, 73u);
    EXPECT_EQ(scene.stats().imageCount, 73u);
    size_t sourceTextureCount = 0;
    const auto expectTextureSource = [&](const std::string& uri) {
        ++sourceTextureCount;
        EXPECT_FALSE(uri.empty());
        EXPECT_TRUE(std::filesystem::exists(path.parent_path() / uri)) << uri;
    };
    for (const metallic::scene::RenderImage& image : scene.images()) {
        if (image.channelComposition.has_value()) {
            for (const metallic::scene::RenderImage::ChannelSource& source :
                 image.channelComposition->sources) {
                expectTextureSource(source.uri);
            }
        } else {
            expectTextureSource(image.uri);
        }
    }
    EXPECT_EQ(sourceTextureCount, 98u);
    EXPECT_EQ(
        scene.lastLoadResult().warning.find("unsupported USD NodeGraph"),
        std::string::npos);
    EXPECT_TRUE(scene.hasDeferredMeshlets());
}

TEST(SceneComposition, LoadsMultipleSourcesAndMaintainsGPUSnapshot)
{
    testCompositeSceneImport(prepareOutputDirectory());
}

TEST(SceneComposition, UsesOneFallbackCameraAndHonorsInitialDisabledSources)
{
    testCompositeFallbackCamera(prepareOutputDirectory());
}

TEST(SceneImport, RejectsInvalidHierarchy)
{
    testInvalidSceneHierarchy(prepareOutputDirectory());
}

TEST(SceneImport, MeshletLODPartition)
{
    testMeshletLodPartition(prepareOutputDirectory());
}

TEST(SceneImport, MeshletPersistence)
{
    testMeshletPersistence(prepareOutputDirectory());
}

TEST(SceneImport, MeshletStreamAsset)
{
    testMeshletStreamAsset(prepareOutputDirectory());
}

TEST(SceneImport, MeshoptCompressedMeshletStreamAsset)
{
    testMeshoptCompressedMeshletStreamAsset(prepareOutputDirectory());
}

TEST(SceneImport, MeshletStreamCookWorkersProgressAndRecovery)
{
    namespace scene = metallic::scene;
    const auto directory = prepareOutputDirectory() / "cook_workers_recovery";
    std::filesystem::create_directories(directory);
    const auto source = writeMeshletLodGridScene(directory, 2);
    makeCookJobsDistinct(source);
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

TEST(SceneImport, Materials)
{
    testMaterialImport(prepareOutputDirectory());
}

TEST(SceneImport, ABeautifulGameMaterials)
{
    testABeautifulGameMaterialImport();
}

TEST(SceneImport, ABeautifulGameNormalData)
{
    testABeautifulGameNormalData();
}

TEST(SceneImport, GeneratedTangentHandedness)
{
    testGeneratedTangentHandedness(prepareOutputDirectory());
}

TEST(SceneImport, Glb)
{
    testGlbImport(prepareOutputDirectory());
}

TEST(SceneImport, FallbackCamera)
{
    testFallbackCamera(prepareOutputDirectory());
}

static nlohmann::json neuralTextureScene(const std::filesystem::path& path)
{
    nlohmann::json root;
    {
        std::ifstream file(path);
        file >> root;
    }
    root["extensionsUsed"] = {"NV_texture_swizzle"};
    root["images"] = nlohmann::json::array({
        {{"uri", "fallback.ktx2"}, {"mimeType", "image/ktx2"}},
        {{"uri", "reserved.ntc"}, {"mimeType", "image/vnd-nvidia.ntc"}},
    });
    root["textures"] = nlohmann::json::array({{
        {"source", 0},
        {"extensions", {{"NV_texture_swizzle", {
            {"options", nlohmann::json::array({{{"source", 1}, {"channels", {0, 1, 2, 3}}}})}
        }}}}
    }});
    root["materials"] = nlohmann::json::array({{
        {"alphaMode", "MASK"},
        {"pbrMetallicRoughness", {{"baseColorTexture", {{"index", 0}}}}},
    }});
    root["meshes"][0]["primitives"][0]["material"] = 0;
    return root;
}

TEST(SceneImport, OptionalNeuralTextureUsesConventionalSource)
{
    const auto path = writeFallbackScene(prepareOutputDirectory());
    auto root = neuralTextureScene(path);
    for (const auto* mode : {"MASK", "BLEND"}) {
        root["materials"][0]["alphaMode"] = mode;
        writeTextFile(path, root.dump());
        for (bool stream : {false, true}) {
            SCOPED_TRACE(testing::Message() << mode << " stream=" << stream);
            metallic::scene::Scene scene;
            ASSERT_TRUE(stream ? scene.loadStreamMetadata(path) : scene.load(path)) << scene.lastLoadResult().error;
            ASSERT_EQ(scene.textures().size(), 1u);
            ASSERT_EQ(scene.materials().size(), 1u);
            ASSERT_EQ(scene.images().size(), 2u);
            EXPECT_EQ(scene.materials()[0].alphaMode, mode);
            EXPECT_EQ(scene.materials()[0].baseColorTexture.textureIndex, 0);
            EXPECT_EQ(scene.textures()[0].imageIndex, 0);
            EXPECT_EQ(scene.images()[0].mimeType, "image/ktx2");
        }
    }
}

TEST(SceneImport, RejectsNeuralBaseColorWithoutConventionalSource)
{
    const auto path = writeFallbackScene(prepareOutputDirectory());
    for (const auto* mode : {"MASK", "BLEND"}) {
        auto root = neuralTextureScene(path);
        root["materials"][0]["alphaMode"] = mode;
        const auto reject = [&](const char* reason, bool binary = false) {
            const auto input = binary ? writeJsonGlbScene(path.parent_path(), root.dump()) : path;
            if (!binary) { writeTextFile(path, root.dump()); }
            for (bool stream : {false, true}) {
                SCOPED_TRACE(testing::Message() << mode << " stream=" << stream << " source=" << reason);
                metallic::scene::Scene scene;
                EXPECT_FALSE(stream ? scene.loadStreamMetadata(input) : scene.load(input));
                const auto& error = scene.lastLoadResult().error;
                EXPECT_NE(error.find("baseColorTexture"), std::string::npos) << error;
                EXPECT_NE(error.find("NTC"), std::string::npos) << error;
            }
        };
        auto& texture = root["textures"][0];
        texture.erase("source");
        reject("extension only");
        texture["source"] = 7;
        reject("missing image");
        texture.erase("extensions");
        root.erase("extensionsUsed");
        texture["source"] = 1;
        root["images"][1] = {{"uri", "direct.NTC"}};
        reject("direct URI");
        root["images"][1] = {{"uri", "opaque.bin"}, {"mimeType", "image/vnd-nvidia.ntc"}};
        reject("MIME only");
        reject("external GLB MIME", true);
        root["images"][1] = {{"uri", "data:image/vnd-nvidia.ntc;base64,AAAA"}};
        writeTextFile(path, root.dump());
        metallic::scene::Scene scene;
        EXPECT_FALSE(scene.load(path));
        EXPECT_NE(scene.lastLoadResult().error.find("NTC"), std::string::npos) << scene.lastLoadResult().error;
    }
}

TEST(SceneImport, UnsupportedRequiredExtension)
{
    testUnsupportedRequiredExtension(prepareOutputDirectory());
}

TEST(SceneEditing, MutableTransforms)
{
    testMutableSceneTransforms(prepareOutputDirectory());
}

TEST(SceneEditing, GeometryTransformRevision)
{
    testGeometryTransformRevision(prepareOutputDirectory());
}

TEST(SceneEditing, GeometryTransformRevisionWithLightAndCameraAncestors)
{
    testGeometryTransformRevisionWithLightAndCameraAncestors(prepareOutputDirectory());
}

TEST(SceneEditing, MutableVisibility)
{
    testMutableSceneVisibility(prepareOutputDirectory());
}

TEST(SceneEditing, DocumentRoundTrip)
{
    testSceneDocumentRoundTrip(prepareOutputDirectory());
}

TEST(SceneEditing, DecalDocumentRoundTrip)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "decal_document";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(source);
    std::filesystem::remove(sidecar);
    SceneDocument document;
    ASSERT_TRUE(document.load(source));
    const auto color = directory / "Decal.png";
    writeRgbTestImage(color, {128, 32, 0});
    const auto initialTextures = document.textures().size();
    RenderDecal decal{.id = 14, .priority = -2, .baseColor = {0.5f, 0.2f, 0.1f, 0.75f},
        .roughness = 0.3f, .roughnessOpacity = 0.4f, .receiverMask = 3};
    decal.worldFromDecal.a03 = 2.0f;
    ASSERT_FALSE(document.setDecal(decal, color, directory / "missing.png"));
    EXPECT_TRUE(document.decals().empty());
    EXPECT_EQ(document.textures().size(), initialTextures);
    ASSERT_TRUE(document.setDecal(decal, color, color));
    ASSERT_TRUE(document.dirty());
    EXPECT_EQ(document.textures().size(), initialTextures + 1);
    EXPECT_TRUE(document.setLighting(document.lighting()));
    const auto identity = document.resourceIdentity();
    const auto revision = document.decalRevision();
    decal.worldFromDecal.a03 = 4.0f;
    ASSERT_TRUE(document.setDecal(decal, color, color));
    EXPECT_EQ(document.resourceIdentity(), identity);
    EXPECT_GT(document.decalRevision(), revision);
    auto receiver = document.materials().front();
    receiver.decalReceiverMask = 0x80000002u;
    ASSERT_TRUE(document.setMaterialProperties(0, receiver));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    std::ifstream stream(sidecar);
    const auto saved = nlohmann::json::parse(stream);
    stream.close();
    EXPECT_EQ(saved["world"]["decals"][0]["baseColorTexture"], "Decal.png");
    SceneDocument loaded;
    ASSERT_TRUE(loaded.load(sidecar)) << loaded.documentWarning();
    ASSERT_EQ(loaded.decals().size(), 1);
    EXPECT_EQ(loaded.materials().front().decalReceiverMask, 0x80000002u);
    const auto& restored = loaded.decals().front();
    EXPECT_EQ(restored.baseColorTexture, restored.roughnessTexture);
    EXPECT_EQ(restored.baseColorTexture, initialTextures);
    EXPECT_EQ(restored.id, 14u);
    EXPECT_EQ(restored.priority, -2);
    EXPECT_EQ(restored.receiverMask, 3u);
    EXPECT_FLOAT_EQ(restored.worldFromDecal.a03, 4.0f);
    EXPECT_FLOAT_EQ(restored.baseColor.w, 0.75f);
    EXPECT_FLOAT_EQ(restored.roughness, 0.3f);
    EXPECT_FLOAT_EQ(restored.roughnessOpacity, 0.4f);
    // Each editor picker replaces just its own slot, retaining the other logical texture.
    const auto roughnessFile = directory / "DecalRoughness.png";
    writeRgbTestImage(roughnessFile, {64, 0, 0});
    ASSERT_TRUE(loaded.setDecal(restored, {}, roughnessFile));
    EXPECT_EQ(loaded.decals().front().baseColorTexture, initialTextures);
    EXPECT_EQ(loaded.decals().front().roughnessTexture, initialTextures + 1);
    const auto boundRevision = loaded.decalRevision();
    EXPECT_FALSE(loaded.setDecal(loaded.decals().front(), directory / "missing.png"));
    EXPECT_EQ(loaded.decalRevision(), boundRevision);
    EXPECT_EQ(loaded.decals().front().baseColorTexture, initialTextures);
    auto rejected = saved;
    rejected["world"]["decals"].push_back(saved["world"]["decals"][0]);
    writeTextFile(sidecar, rejected.dump());
    EXPECT_FALSE(loaded.load(sidecar));
    EXPECT_EQ(loaded.decals().size(), 1);
    decal.worldFromDecal.a00 = 0.0f;
    EXPECT_FALSE(loaded.setDecal(decal));
    ASSERT_TRUE(loaded.removeDecal(14));
    ASSERT_TRUE(loaded.save(message));
    ASSERT_TRUE(loaded.load(sidecar));
    EXPECT_TRUE(loaded.decals().empty());
}

TEST(SceneEditing, DecalSceneGraphParentRoundTrip)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "decal_scene_graph";
    std::filesystem::create_directories(directory);
    writeFullScene(directory);
    const auto manifest = directory / "world.metallic_scene.json";
    writeTextFile(manifest, R"json({
        "version": 4,
        "sources": [
            {"id": "other", "path": "scene.gltf"},
            {"id": "view", "path": "scene.gltf"}
        ],
        "world": {"decals": [
            {"id": 1, "name": "Floor Medallion", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 2}},
            {"id": 2},
            {"id": 3, "name": "Wall Emblem", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 99}}
        ]}
    })json");

    SceneDocument document;
    ASSERT_TRUE(document.load(manifest)) << document.documentWarning();
    ASSERT_EQ(document.decals().size(), 3u);
    const auto view = document.objectForSourceNode("view", 2);
    ASSERT_TRUE(view && view.hasComponent<CameraComponent>());
    EXPECT_EQ(document.decalSceneGraphParent(1), view.entity());
    EXPECT_EQ(document.decalName(1), "Floor Medallion");
    EXPECT_EQ(document.decalSceneGraphParent(2), kNullSceneEntity);
    EXPECT_TRUE(document.decalName(2).empty());
    EXPECT_EQ(document.decalSceneGraphParent(3), kNullSceneEntity);
    EXPECT_EQ(document.decalName(3), "Wall Emblem");
    EXPECT_NE(document.documentWarning().find("Scene Graph parent is unavailable for decal 3"), std::string::npos);

    auto cameraTransform = view.getComponent<TransformComponent>().localMatrix;
    cameraTransform.a03 += 10.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(view.entity(), cameraTransform));
    EXPECT_TRUE(matrixNearlyEqual(document.decals()[0].worldFromDecal, float4x4::Identity()));
    RenderDecal moved = document.decals()[0];
    moved.worldFromDecal.a03 = 2.0f;
    ASSERT_TRUE(document.setDecal(moved));
    EXPECT_EQ(document.decalSceneGraphParent(1), view.entity());

    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(manifest)) << document.documentWarning();
    ASSERT_EQ(document.decals().size(), 3u);
    EXPECT_EQ(document.decalSceneGraphParent(1), document.objectForSourceNode("view", 2).entity());
    EXPECT_EQ(document.decalName(1), "Floor Medallion");
    EXPECT_FLOAT_EQ(document.decals()[0].worldFromDecal.a03, 2.0f);
    EXPECT_NE(document.documentWarning().find("Scene Graph parent is unavailable for decal 3"), std::string::npos);

    ASSERT_TRUE(document.removeDecal(1));
    ASSERT_TRUE(document.setDecal(moved));
    EXPECT_EQ(document.decalSceneGraphParent(1), kNullSceneEntity);
    EXPECT_TRUE(document.decalName(1).empty());
}

TEST(SceneEditing, WorldItemSceneGraphParentRoundTrip)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "world_item_scene_graph";
    std::filesystem::create_directories(directory);
    writeFullScene(directory);
    const auto manifest = directory / "world.metallic_scene.json";
    writeTextFile(manifest, R"json({
        "version": 4,
        "sources": [
            {"id": "other", "path": "scene.gltf"},
            {"id": "view", "path": "scene.gltf"}
        ],
        "world": {
            "environment": {"volumetricFog": {"localVolumes": [
                {"name": "Fog bank", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 2}},
                {}
            ]}},
            "lighting": {
                "lights": [{"type": "point", "name": "Amber lamp", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 2}}],
                "rectLights": [
                    {"name": "Warm wash", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 2}},
                    {"name": "Missing group", "sceneGraphParent": {"sourceId": "view", "nodeIndex": 99}}
                ]
            }
        }
    })json");

    SceneDocument document;
    ASSERT_TRUE(document.load(manifest)) << document.documentWarning();
    const auto view = document.objectForSourceNode("view", 2);
    ASSERT_TRUE(view && view.hasComponent<CameraComponent>());
    const auto& volumes = document.worldEnvironment().volumetricFog.localVolumes;
    const auto& lighting = document.lighting();
    ASSERT_EQ(volumes.size(), 2u);
    ASSERT_EQ(lighting.lights.size(), 3u);
    ASSERT_EQ(lighting.rectLights.size(), 2u);
    ASSERT_FALSE(lighting.lights[0].imported);
    ASSERT_TRUE(lighting.lights[1].imported);
    const WorldItemId fogItem{WorldItemType::LocalFogVolume, volumes[0].stableId};
    const WorldItemId ungroupedFog{WorldItemType::LocalFogVolume, volumes[1].stableId};
    const WorldItemId pointItem{WorldItemType::PunctualLight, lighting.lights[0].stableId};
    const WorldItemId rectItem{WorldItemType::RectLight, lighting.rectLights[0].stableId};
    const WorldItemId missingGroup{WorldItemType::RectLight, lighting.rectLights[1].stableId};
    EXPECT_NE(fogItem.id, 0u);
    EXPECT_NE(ungroupedFog.id, fogItem.id);
    EXPECT_NE(rectItem.id, 0u);
    EXPECT_NE(missingGroup.id, rectItem.id);
    EXPECT_EQ(document.worldItemName(fogItem), "Fog bank");
    EXPECT_EQ(document.worldItemName(pointItem), "Amber lamp");
    EXPECT_EQ(document.worldItemName(rectItem), "Warm wash");
    for (const auto item : {fogItem, pointItem, rectItem}) {
        EXPECT_EQ(document.worldItemSceneGraphParent(item), view.entity());
    }
    EXPECT_EQ(document.worldItemSceneGraphParent(ungroupedFog), kNullSceneEntity);
    EXPECT_EQ(document.worldItemSceneGraphParent(missingGroup), kNullSceneEntity);
    EXPECT_EQ(document.worldItemSceneGraphParent({WorldItemType::PunctualLight, lighting.lights[1].stableId}), kNullSceneEntity);
    EXPECT_NE(document.documentWarning().find("Scene Graph parent is unavailable for rect light"), std::string::npos);

    auto cameraTransform = view.getComponent<TransformComponent>().localMatrix;
    cameraTransform.a03 += 10.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(view.entity(), cameraTransform));
    EXPECT_FLOAT_EQ(volumes[0].centerMeters[0], 0.0f);
    EXPECT_FLOAT_EQ(lighting.lights[0].position.x, 0.0f);
    EXPECT_FLOAT_EQ(lighting.rectLights[0].position.x, 0.0f);

    auto world = document.worldEnvironment();
    auto& editedVolumes = world.volumetricFog.localVolumes;
    std::swap(editedVolumes[0], editedVolumes[1]);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    EXPECT_EQ(volumes[0].stableId, ungroupedFog.id);
    EXPECT_EQ(volumes[1].stableId, fogItem.id);
    editedVolumes[1].centerMeters[0] = 3.0f;
    const auto duplicateFog = editedVolumes[1];
    editedVolumes.push_back(duplicateFog);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    EXPECT_NE(volumes[2].stableId, fogItem.id);
    EXPECT_EQ(document.worldItemSceneGraphParent({WorldItemType::LocalFogVolume, volumes[2].stableId}), kNullSceneEntity);

    auto editedLighting = document.lighting();
    editedLighting.lights[0].position.x = 4.0f;
    std::swap(editedLighting.rectLights[0], editedLighting.rectLights[1]);
    editedLighting.rectLights[1].position.x = 5.0f;
    ASSERT_TRUE(document.setLighting(editedLighting));
    EXPECT_EQ(document.lighting().lights[0].stableId, pointItem.id);
    EXPECT_EQ(document.lighting().rectLights[1].stableId, rectItem.id);

    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(manifest)) << document.documentWarning();
    const auto parent = document.objectForSourceNode("view", 2).entity();
    const auto& reloadedVolumes = document.worldEnvironment().volumetricFog.localVolumes;
    const auto& reloadedLighting = document.lighting();
    ASSERT_EQ(reloadedVolumes.size(), 3u);
    ASSERT_EQ(reloadedLighting.lights.size(), 3u);
    ASSERT_EQ(reloadedLighting.rectLights.size(), 2u);
    const WorldItemId reloadedFog{WorldItemType::LocalFogVolume, reloadedVolumes[1].stableId};
    EXPECT_EQ(document.worldItemName(reloadedFog), "Fog bank");
    EXPECT_EQ(document.worldItemSceneGraphParent(reloadedFog), parent);
    EXPECT_EQ(document.worldItemSceneGraphParent({WorldItemType::PunctualLight, reloadedLighting.lights[0].stableId}), parent);
    EXPECT_EQ(document.worldItemSceneGraphParent({WorldItemType::RectLight, reloadedLighting.rectLights[1].stableId}), parent);
    EXPECT_FLOAT_EQ(reloadedVolumes[1].centerMeters[0], 3.0f);
    EXPECT_FLOAT_EQ(reloadedLighting.lights[0].position.x, 4.0f);
    EXPECT_FLOAT_EQ(reloadedLighting.rectLights[1].position.x, 5.0f);

    auto withoutGroupedFog = document.worldEnvironment();
    auto& remaining = withoutGroupedFog.volumetricFog.localVolumes;
    const auto deleted = remaining[1];
    remaining.erase(remaining.begin() + 1);
    ASSERT_TRUE(document.setWorldEnvironment(withoutGroupedFog));
    remaining.push_back(deleted);
    ASSERT_TRUE(document.setWorldEnvironment(withoutGroupedFog));
    EXPECT_TRUE(document.worldItemName(reloadedFog).empty());
    EXPECT_EQ(document.worldItemSceneGraphParent(reloadedFog), kNullSceneEntity);
}

TEST(SceneEditing, EnvironmentColorSpaceDeclarationRoundTrip)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "environment_color_declaration";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(source);
    std::filesystem::remove(sidecar);
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.lastLoadResult().error;
    const EnvironmentSettings legacy{.enabled = true, .path = directory / "Legacy.png"};
    ASSERT_TRUE(document.setEnvironment(legacy));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json saved;
    {
        std::ifstream stream(sidecar);
        stream >> saved;
    }
    EXPECT_FALSE(saved["world"]["environment"].contains("colorSpace"));
    SceneDocument reloaded;
    ASSERT_TRUE(reloaded.load(source)) << reloaded.lastLoadResult().error;
    EXPECT_FALSE(reloaded.environment().hasExplicitSourceColorSpace());
    auto explicitLinear = reloaded.environment();
    explicitLinear.sourceColorSpaceExplicit = true;
    ASSERT_TRUE(reloaded.setEnvironment(explicitLinear));
    ASSERT_TRUE(reloaded.save(message)) << message;
    {
        std::ifstream stream(sidecar);
        stream >> saved;
    }
    EXPECT_EQ(saved["world"]["environment"].value("colorSpace", std::string{}), "lin_rec709");
    SceneDocument tagged;
    ASSERT_TRUE(tagged.load(source)) << tagged.lastLoadResult().error;
    EXPECT_TRUE(tagged.environment().sourceColorSpaceExplicit);
    EXPECT_EQ(tagged.environment().sourceColorSpace, metallic::render::kLinearRec709);
}

TEST(SceneEditing, MaterialProperties)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "editable_material_properties";
    std::filesystem::create_directories(directory);
    Scene scene;
    ASSERT_TRUE(scene.load(writeMaterialFeatureScene(directory))) << scene.lastLoadResult().error;
    ASSERT_GE(scene.materials().size(), 2u);
    const RenderMaterial original = scene.materials()[1];
    ASSERT_TRUE(validMaterialProperties(original));
    const uint64_t revision = scene.contentRevision();
    const uint64_t materialRevision = scene.materialRevision();
    const uint64_t geometryRevision = scene.geometryTransformRevision();
    const uint64_t resourceIdentity = scene.resourceIdentity();
    EXPECT_FALSE(scene.setMaterialProperties(-1, original));
    EXPECT_FALSE(scene.setMaterialProperties(static_cast<int32_t>(scene.materials().size()), original));
    EXPECT_FALSE(scene.setMaterialProperties(1, original));

    RenderMaterial changed = original;
    changed.baseColorFactor = float4(0.4f, 0.6f, 0.8f, 0.3f);
    changed.metallicFactor = 0.8f;
    changed.roughnessFactor = 0.2f;
    changed.emissiveFactor = float3(2.0f, 4.0f, 6.0f);
    changed.normalTextureScale = -0.2f;
    changed.displacementMagnitude = -0.6f;
    changed.displacementCenter = 0.3f;
    changed.occlusionTextureStrength = 0.3f;
    changed.transmissionFactor = 0.4f;
    changed.ior = 1.7f;
    changed.thicknessFactor = 0.6f;
    changed.attenuationDistance = 12.0f;
    changed.attenuationColor = float3(0.2f, 0.4f, 0.6f);
    changed.diffuseTransmissionFactor = 0.7f;
    changed.diffuseTransmissionColor = float3(0.8f, 0.6f, 0.4f);
    changed.alphaMode = "BLEND";
    changed.alphaCutoff = 0.2f;
    changed.doubleSided = !original.doubleSided;
    changed.name = "Ignored rename";
    changed.baseColorTexture = {};
    changed.normalTexture = {};
    changed.rtxcrHair = !original.rtxcrHair;
    changed.rtxcrHairMelanin = 0.123f;
    ASSERT_TRUE(scene.setMaterialProperties(1, changed));
    EXPECT_TRUE(materialPropertiesEqual(scene.materials()[1], changed));
    EXPECT_EQ(scene.materials()[1].name, original.name);
    EXPECT_EQ(scene.materials()[1].baseColorTexture.textureIndex, original.baseColorTexture.textureIndex);
    EXPECT_EQ(scene.materials()[1].baseColorTexture.texCoord, original.baseColorTexture.texCoord);
    EXPECT_EQ(scene.materials()[1].baseColorTexture.uvTransform, original.baseColorTexture.uvTransform);
    EXPECT_EQ(scene.materials()[1].normalTexture.textureIndex, original.normalTexture.textureIndex);
    // M6 makes Fiber domain and parameters editable through the same scene
    // property transaction; texture identities and imported names remain fixed.
    EXPECT_EQ(scene.materials()[1].rtxcrHair, changed.rtxcrHair);
    EXPECT_EQ(scene.materials()[1].rtxcrHairMelanin, changed.rtxcrHairMelanin);
    EXPECT_EQ(scene.contentRevision(), revision + 1);
    EXPECT_EQ(scene.materialRevision(), materialRevision + 1);
    EXPECT_EQ(scene.geometryTransformRevision(), geometryRevision);
    EXPECT_EQ(scene.resourceIdentity(), resourceIdentity);
    EXPECT_FALSE(scene.setMaterialProperties(1, changed));
    EXPECT_EQ(scene.contentRevision(), revision + 1);
    const auto source = scene.materialSource(1);
    EXPECT_EQ(source.sourceId, "main");
    EXPECT_EQ(source.materialIndex, 1);
    EXPECT_EQ(scene.materialIndexForSource(source.sourceId, source.materialIndex), 1);
    EXPECT_EQ(scene.materialIndexForSource("unknown", 1), kInvalidSceneIndex);

    const auto reject = [&](const RenderMaterial& invalid) {
        EXPECT_FALSE(validMaterialProperties(invalid));
        EXPECT_FALSE(scene.setMaterialProperties(1, invalid));
        EXPECT_TRUE(materialPropertiesEqual(scene.materials()[1], changed));
        EXPECT_EQ(scene.materialRevision(), materialRevision + 1);
    };
    auto invalid = changed;
    invalid.roughnessFactor = std::numeric_limits<float>::quiet_NaN();
    reject(invalid);
    invalid = changed; invalid.metallicFactor = 1.01f; reject(invalid);
    invalid = changed; invalid.displacementMagnitude = std::numeric_limits<float>::infinity(); reject(invalid);
    invalid = changed; invalid.displacementCenter = -0.1f; reject(invalid);
    invalid = changed; invalid.emissiveFactor.x = -1.0f; reject(invalid);
    invalid = changed; invalid.ior = 0.9f; reject(invalid);
    invalid = changed; invalid.thicknessFactor = -1.0f; reject(invalid);
    invalid = changed; invalid.attenuationDistance = std::numeric_limits<float>::infinity(); reject(invalid);
    invalid = changed; invalid.alphaMode = "invalid"; reject(invalid);
    invalid = changed; invalid.baseColorFactor.w = -0.1f; reject(invalid);
    invalid = changed; invalid.diffuseTransmissionColor.y = 1.1f; reject(invalid);
}

TEST(SceneEditing, MaterialDocumentRoundTrip)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "material_document_round_trip";
    std::filesystem::create_directories(directory);
    const auto path = writeMaterialFeatureScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(path);
    std::filesystem::remove(sidecar);
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.lastLoadResult().error;
    const RenderMaterial imported = document.materials()[1];
    EXPECT_FALSE(document.setMaterialProperties(1, imported));
    EXPECT_FALSE(document.dirty());
    RenderMaterial changed = imported;
    changed.baseColorFactor = float4(0.15f, 0.25f, 0.35f, 0.45f);
    changed.metallicFactor = 0.35f;
    changed.roughnessFactor = 0.25f;
    changed.emissiveFactor = float3(2.0f, 4.0f, 8.0f);
    changed.normalTextureScale = 0.75f;
    changed.displacementMagnitude = 0.35f;
    changed.displacementCenter = 0.7f;
    changed.occlusionTextureStrength = 0.45f;
    changed.transmissionFactor = 0.35f;
    changed.ior = 1.8f;
    changed.thicknessFactor = 0.85f;
    changed.attenuationDistance = 15.0f;
    changed.attenuationColor = float3(0.6f, 0.5f, 0.4f);
    changed.diffuseTransmissionFactor = 0.55f;
    changed.diffuseTransmissionColor = float3(0.3f, 0.5f, 0.7f);
    changed.alphaMode = "MASK";
    changed.alphaCutoff = 0.65f;
    changed.doubleSided = !imported.doubleSided;
    ASSERT_TRUE(document.setMaterialProperties(1, changed));
    EXPECT_TRUE(document.dirty());
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    EXPECT_FALSE(document.dirty());
    nlohmann::json saved;
    { std::ifstream stream(sidecar); stream >> saved; }
    ASSERT_EQ(saved["materials"].size(), 1u);
    EXPECT_EQ(saved["materials"][0]["sourceId"], "main");
    EXPECT_EQ(saved["materials"][0]["materialIndex"], 1);
    EXPECT_EQ(saved["materials"][0]["sourceName"], imported.name);
    EXPECT_FALSE(saved["materials"][0]["properties"].contains("baseColorTexture"));

    SceneDocument loaded;
    ASSERT_TRUE(loaded.load(path)) << loaded.documentWarning();
    EXPECT_TRUE(materialPropertiesEqual(loaded.materials()[1], changed));
    EXPECT_EQ(loaded.materials()[1].baseColorTexture.uvTransform, imported.baseColorTexture.uvTransform);
    EXPECT_FALSE(loaded.dirty());
    EXPECT_FALSE(loaded.setMaterialProperties(1, changed));
    EXPECT_FALSE(loaded.dirty());
    RenderMaterial invalid = changed;
    invalid.transmissionFactor = -0.2f;
    EXPECT_FALSE(loaded.setMaterialProperties(1, invalid));
    EXPECT_FALSE(loaded.dirty());
    RenderMaterial unsaved = changed;
    unsaved.roughnessFactor = 0.99f;
    ASSERT_TRUE(loaded.setMaterialProperties(1, unsaved));
    ASSERT_TRUE(loaded.revert(message)) << message;
    EXPECT_FALSE(loaded.dirty());
    EXPECT_TRUE(materialPropertiesEqual(loaded.materials()[1], changed));
    ASSERT_TRUE(loaded.setMaterialProperties(1, imported));
    ASSERT_TRUE(loaded.save(message)) << message;
    { std::ifstream stream(sidecar); stream >> saved; }
    EXPECT_TRUE(saved["materials"].empty());
    ASSERT_TRUE(loaded.load(sidecar)) << loaded.documentWarning();
    EXPECT_TRUE(materialPropertiesEqual(loaded.materials()[1], imported));
}

TEST(SceneEditing, CompositeMaterialOverrides)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "composite_material_overrides";
    std::filesystem::create_directories(directory / "a");
    std::filesystem::create_directories(directory / "b");
    (void)writeFullScene(directory / "a");
    (void)writeFullScene(directory / "b");
    const auto path = directory / "world.metallic_scene.json";
    nlohmann::json manifest{{"version", 4}, {"sources", {
        {{"id", "a"}, {"path", "a/scene.gltf"}},
        {{"id", "b"}, {"path", "b/scene.gltf"}},
    }}};
    writeTextFile(path, manifest.dump(2));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    const int32_t a = document.materialIndexForSource("a", 0);
    const int32_t b = document.materialIndexForSource("b", 0);
    ASSERT_GE(a, 0); ASSERT_GE(b, 0); ASSERT_NE(a, b);
    const RenderMaterial imported = document.materials()[static_cast<size_t>(b)];
    RenderMaterial changed = imported;
    changed.roughnessFactor = 0.123f;
    ASSERT_TRUE(document.setMaterialProperties(b, changed));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    { std::ifstream stream(path); stream >> manifest; }
    ASSERT_EQ(manifest["materials"].size(), 1u);
    EXPECT_EQ(manifest["materials"][0]["sourceId"], "b");
    EXPECT_EQ(manifest["materials"][0]["materialIndex"], 0);
    std::swap(manifest["sources"][0], manifest["sources"][1]);
    writeTextFile(path, manifest.dump(2));
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    EXPECT_EQ(document.materialIndexForSource("b", 0), 0);
    EXPECT_TRUE(materialPropertiesEqual(document.materials()[0], changed));
    EXPECT_TRUE(materialPropertiesEqual(document.materials()[static_cast<size_t>(document.materialIndexForSource("a", 0))], imported));
    EXPECT_FALSE(document.dirty());

    const auto originalOverride = manifest["materials"][0];
    for (const char* invalidCase : {"sourceId", "materialIndex", "sourceName", "properties"}) {
        manifest["materials"][0] = originalOverride;
        if (std::string_view(invalidCase) == "sourceId") { manifest["materials"][0][invalidCase] = "missing"; }
        else if (std::string_view(invalidCase) == "materialIndex") { manifest["materials"][0][invalidCase] = UINT64_MAX; }
        else if (std::string_view(invalidCase) == "sourceName") { manifest["materials"][0][invalidCase] = "renamed source"; }
        else { manifest["materials"][0][invalidCase]["roughnessFactor"] = -1.0f; }
        writeTextFile(path, manifest.dump(2));
        ASSERT_TRUE(document.load(path)) << document.documentWarning();
        EXPECT_FALSE(document.documentWarning().empty());
        EXPECT_TRUE(materialPropertiesEqual(document.materials()[0], imported));
        EXPECT_FALSE(document.dirty());
    }
}

TEST(Photometry, UnitsAndValidation)
{
    using namespace metallic::scene;
    constexpr double pi = 3.14159265358979323846;
    EXPECT_DOUBLE_EQ(lightIntensitySI("directional", LightUnit::Lux, 120000.0), 120000.0);
    EXPECT_DOUBLE_EQ(lightIntensitySI("directional", LightUnit::EV100, 0.0), 2.5);
    EXPECT_DOUBLE_EQ(lightIntensitySI("point", LightUnit::EV100, -2.0), 0.25);
    EXPECT_NEAR(lightIntensitySI("point", LightUnit::Lumens, 4.0 * pi * 100.0), 100.0, 1e-10);
    for (const char* type : {"directional", "point", "spot"}) {
        for (LightUnit unit : {LightUnit::SI, LightUnit::Lux, LightUnit::Candela, LightUnit::Lumens, LightUnit::EV100}) {
            if (!validLightUnit(type, unit)) { continue; }
            double value = lightIntensityFromSI(type, unit, 100.0, 0.1, 0.5);
            EXPECT_NEAR(lightIntensitySI(type, unit, value, 0.1, 0.5), 100.0, 1e-10);
        }
    }
    EXPECT_LT(lightSolidAngle("spot", 0.1, 0.5), 2.0 * pi * (1.0 - std::cos(0.5)));
    LightProperties light{.type = "point", .intensity = -2.0, .intensityUnit = LightUnit::EV100};
    EXPECT_TRUE(validLightProperties(light));
    light.intensityUnit = LightUnit::Candela;
    EXPECT_FALSE(validLightProperties(light));
    light.intensity = 100.0;
    light.intensityUnit = LightUnit::Lux;
    EXPECT_FALSE(validLightProperties(light));
    light.intensityUnit = LightUnit::Candela;
    light.sourceRadius = -0.01;
    EXPECT_FALSE(validLightProperties(light));
    light.sourceRadius = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(validLightProperties(light));
    light.sourceRadius = 0.25;
    EXPECT_TRUE(validLightProperties(light));
    for (double invalid : {-1.0, 65505.0, std::numeric_limits<double>::quiet_NaN()}) {
        light.volumetricScatteringIntensity = invalid;
        EXPECT_FALSE(validLightProperties(light));
    }
    light.volumetricScatteringIntensity = 0.0;
    EXPECT_TRUE(validLightProperties(light));
    LightingSettings settings;
    settings.lights.emplace_back().properties.type = "directional";
    settings.lights[0].direction = float3(0.0f);
    EXPECT_FALSE(validLightingSettings(settings));
}

TEST(IESProfiles, ParsesTypeCAnglesAndPhotometricMultipliers)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "ies_type_c";
    std::filesystem::create_directories(directory);
    const auto path = directory / "directional.ies";
    writeTextFile(path, "\xef\xbb\xbf" "IES:LM-63-2019\r\n[TEST] Asymmetric fixture\r\nTILT=NONE\r\n"
        "1, -1, +2, 3, 3, 1, 2, 0, 0, 0\r\n0.5 1.1 10\r\n0 15.25 90\r\n0 140 360\r\n"
        "100 50 0\r\n100 80 30\r\n100 50 0\r\n");
    std::string reason;
    const auto profile = loadIESProfile(path, reason);
    ASSERT_NE(profile, nullptr) << reason;
    EXPECT_TRUE(reason.empty());
    EXPECT_EQ(profile->sourcePath, std::filesystem::absolute(path).lexically_normal());
    EXPECT_EQ(profile->verticalAngles, (std::vector{0.0f, 15.25f, 90.0f}));
    EXPECT_EQ(profile->horizontalAngles, (std::vector{0.0f, 140.0f, 360.0f}));
    EXPECT_EQ(profile->candela, (std::vector{1.0f, 0.5f, 0.0f, 1.0f, 0.8f, 0.3f, 1.0f, 0.5f, 0.0f}));
    EXPECT_FLOAT_EQ(profile->peakCandela, 100.0f);

    const auto legacyPath = directory / "bilateral.ies";
    writeTextFile(legacyPath, "IESNA91\nTILT=NONE\n1 1000 2 2 2 1 1 0 0 0\n0.5 0.8 10\n90 180\n90 270\n10 0\n20 0\n");
    const auto legacy = loadIESProfile(legacyPath, reason);
    ASSERT_NE(legacy, nullptr) << reason;
    EXPECT_EQ(legacy->verticalAngles, (std::vector{90.0f, 180.0f}));
    EXPECT_EQ(legacy->horizontalAngles, (std::vector{90.0f, 270.0f}));
    EXPECT_FLOAT_EQ(legacy->peakCandela, 16.0f);

    const auto nullPath = directory / "null.ies";
    writeTextFile(nullPath, "IESNA:LM-63-2002\nTILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 180\n0\n0 0\n");
    const auto nullProfile = loadIESProfile(nullPath, reason);
    ASSERT_NE(nullProfile, nullptr) << reason;
    EXPECT_FLOAT_EQ(nullProfile->peakCandela, 0.0f);
    EXPECT_EQ(nullProfile->candela, (std::vector{0.0f, 0.0f}));
}

TEST(IESProfiles, RejectsInvalidOrUnsupportedFiles)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "ies_invalid";
    std::filesystem::create_directories(directory);
    const auto path = directory / "invalid.ies";
    const std::string_view rejected[] = {
        "[TEST] Missing TILT\n",
        "TILT=INCLUDE\n",
        "TILT=NONE\n1 -1 1 2 1 2 2 0 0 0\n1 1 0\n0 180\n0\n100 0\n",
        "TILT=NONE\n1 -1 1 4294967295 4294967295 1 2 0 0 0\n1 1 0\n",
        "TILT=NONE\n1 -1 1 3 1 1 2 0 0 0\n1 1 0\n0 5 5\n0\n100 50 0\n",
        "TILT=NONE\n1 -1 1 2 2 1 2 0 0 0\n1 1 0\n0 90\n0 80\n100 0 100 0\n",
        "TILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 90\n0\n100\n",
        "TILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 90\n0\n100 -1\n",
        "TILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 90\n0\n100 nan\n",
        "TILT=NONE\n1 -1 1 2 1 1 2 0 0 0\n1 1 0\n0 90\n0\n100 0 30\n",
    };
    for (size_t index = 0; index < std::size(rejected); ++index) {
        SCOPED_TRACE(index);
        writeTextFile(path, std::string(rejected[index]));
        std::string reason;
        EXPECT_EQ(loadIESProfile(path, reason), nullptr);
        EXPECT_FALSE(reason.empty());
    }
}

TEST(SceneEditing, IESProfileRoundTrip)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "ies_lighting_roundtrip";
    const auto source = writeNativePunctualScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(source);
    std::filesystem::remove(sidecar);
    const auto profilePath = directory / "profiles" / std::filesystem::path(u8"\u706f\u5149.ies");
    std::filesystem::create_directories(profilePath.parent_path());
    writeTextFile(profilePath, "IESNA:LM-63-2002\nTILT=NONE\n1 -1 5 2 2 1 2 0 0 0\n1 1 0\n0 90\n0 90\n100 0\n100 10\n");

    std::string reason;
    const auto profile = loadIESProfile(profilePath, reason);
    ASSERT_NE(profile, nullptr) << reason;
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    auto lighting = document.lighting();
    auto importedSpot = std::ranges::find_if(lighting.lights, [](const auto& light) {
        return light.imported && light.properties.type == "spot";
    });
    ASSERT_NE(importedSpot, lighting.lights.end());
    importedSpot->iesProfile = profile;
    importedSpot->iesRollDegrees = 45.0f;
    importedSpot->useIESIntensity = true;
    auto& manualPoint = lighting.lights.emplace_back();
    manualPoint.name = "Profiled point light";
    manualPoint.iesProfile = profile;
    ASSERT_TRUE(document.setLighting(lighting));
    auto invalid = lighting;
    invalid.lights.back().direction = float3(0.0f);
    EXPECT_FALSE(document.setLighting(invalid));
    invalid = lighting;
    invalid.lights.back().iesRollDegrees = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(document.setLighting(invalid));
    invalid = lighting;
    invalid.lights.back().iesProfile.reset();
    invalid.lights.back().useIESIntensity = true;
    EXPECT_FALSE(document.setLighting(invalid));
    ASSERT_TRUE(document.save(reason)) << reason;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    const auto& reloaded = document.lighting();
    const auto readSpot = std::ranges::find_if(reloaded.lights, [](const auto& light) {
        return light.imported && light.properties.type == "spot";
    });
    const auto readPoint = std::ranges::find(reloaded.lights, "Profiled point light", &PunctualLight::name);
    ASSERT_NE(readSpot, reloaded.lights.end());
    ASSERT_NE(readPoint, reloaded.lights.end());
    ASSERT_NE(readSpot->iesProfile, nullptr);
    EXPECT_EQ(readSpot->iesProfile, readPoint->iesProfile);
    EXPECT_EQ(readSpot->iesProfile->sourcePath.filename(), profilePath.filename());
    EXPECT_FLOAT_EQ(readSpot->iesProfile->peakCandela, 500.0f);
    EXPECT_FLOAT_EQ(readSpot->iesRollDegrees, 45.0f);
    EXPECT_TRUE(readSpot->useIESIntensity);
    EXPECT_FLOAT_EQ(readPoint->iesRollDegrees, 0.0f);
    EXPECT_FALSE(readPoint->useIESIntensity);

    auto saved = nlohmann::json::parse(std::ifstream(sidecar));
    auto& savedLights = saved["world"]["lighting"]["lights"];
    const auto savedPoint = std::ranges::find_if(savedLights, [](const auto& light) {
        return light.value("name", "") == "Profiled point light";
    });
    ASSERT_NE(savedPoint, savedLights.end());
    const auto uri = std::filesystem::path(u8"profiles/\u706f\u5149.ies").generic_u8string();
    EXPECT_EQ((*savedPoint)["iesProfile"], std::string(reinterpret_cast<const char*>(uri.data()), uri.size()));
    (*savedPoint)["iesProfile"] = "profiles/missing.ies";
    writeTextFile(sidecar, saved.dump(2));
    EXPECT_FALSE(document.load(source));
    EXPECT_NE(document.documentWarning().find("profiles/missing.ies"), std::string::npos);
    EXPECT_EQ(document.lighting().lights.back().name, "Profiled point light");
    EXPECT_NE(document.lighting().lights.back().iesProfile, nullptr);
}

TEST(SceneEditing, PhysicalLightingRoundTrip)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "photometric_lights";
    std::filesystem::create_directories(directory);
    const auto path = writeFullScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    SceneDocument document;
    ASSERT_TRUE(document.load(path));
    LightingSettings lighting = document.lighting();
    ASSERT_EQ(lighting.lights.size(), 1u);
    ASSERT_TRUE(lighting.lights[0].imported.has_value());
    lighting.exposureEV100 = 12.0f;
    lighting.autoExposure = {.enabled = true, .minEV100 = -6.0f, .maxEV100 = 18.0f,
        .compensation = 1.5f, .lowPercent = 60.0f, .highPercent = 95.0f,
        .histogramMinEV100 = -12.0f, .histogramMaxEV100 = 22.0f,
        .speedUp = 4.0f, .speedDown = 0.5f, .transitionDistance = 2.0f};
    ASSERT_TRUE(lighting.rectLights.empty());
    lighting.rectLights.push_back({.name = "Key", .position = {1, 3, -2},
        .direction = {0, -2, 1}, .color = {0.5f, 0.75f, 1.0f}, .width = 2.0f, .height = 0.5f,
        .rollDegrees = 35.0f, .luminance = 1200.0f, .range = 12.0f, .enabled = false});
    auto invalid = lighting;
    invalid.rectLights.front().height = 0.0f;
    EXPECT_FALSE(document.setLighting(invalid));
    invalid = lighting;
    invalid.rectLights.front().direction = float3(0.0f);
    EXPECT_FALSE(document.setLighting(invalid));
    for (const char* type : {"point", "spot"}) {
        PunctualLight light;
        light.name = type;
        light.properties.type = type;
        light.properties.intensityUnit = LightUnit::EV100;
        light.properties.intensity = -1.0;
        light.properties.sourceRadius = type == std::string_view("point") ? 0.25 : 0.5;
        light.properties.volumetricScatteringIntensity = type == std::string_view("point") ? 0.0 : 3.5;
        light.properties.castVolumetricShadow = type == std::string_view("spot");
        light.position = float3(-1.0f, 2.0f, 3.0f);
        light.direction = float3(0.0f, -2.0f, -1.0f);
        light.enabled = light.properties.type != "point";
        lighting.lights.push_back(light);
    }
    ASSERT_TRUE(document.setLighting(lighting));
    ASSERT_FALSE(document.lights().empty());
    const auto entity = document.lights()[0].object;
    auto properties = document.sceneGraph().object(entity).getComponent<LightComponent>().properties;
    properties.intensity = -3.0;
    properties.intensityUnit = LightUnit::EV100;
    ASSERT_TRUE(document.setObjectLightProperties(entity, properties));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    SceneDocument restored;
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.lastLoadResult().error;
    ASSERT_EQ(restored.lighting().lights.size(), 3u);
    ASSERT_EQ(restored.lighting().rectLights.size(), 1u);
    const auto& area = restored.lighting().rectLights.front();
    EXPECT_EQ(area.name, "Key");
    EXPECT_FALSE(area.enabled);
    EXPECT_FLOAT_EQ(area.position.z, -2.0f);
    EXPECT_FLOAT_EQ(area.direction.y, -2.0f);
    EXPECT_FLOAT_EQ(area.color.y, 0.75f);
    EXPECT_FLOAT_EQ(area.width, 2.0f);
    EXPECT_FLOAT_EQ(area.height, 0.5f);
    EXPECT_FLOAT_EQ(area.rollDegrees, 35.0f);
    EXPECT_FLOAT_EQ(area.luminance, 1200.0f);
    EXPECT_FLOAT_EQ(area.range, 12.0f);
    EXPECT_FLOAT_EQ(restored.lighting().exposureEV100, 12.0f);
    const auto& exposure = restored.lighting().autoExposure;
    EXPECT_TRUE(exposure.enabled);
    EXPECT_FLOAT_EQ(exposure.minEV100, -6.0f);
    EXPECT_FLOAT_EQ(exposure.maxEV100, 18.0f);
    EXPECT_FLOAT_EQ(exposure.compensation, 1.5f);
    EXPECT_FLOAT_EQ(exposure.lowPercent, 60.0f);
    EXPECT_FLOAT_EQ(exposure.highPercent, 95.0f);
    EXPECT_FLOAT_EQ(exposure.histogramMinEV100, -12.0f);
    EXPECT_FLOAT_EQ(exposure.histogramMaxEV100, 22.0f);
    EXPECT_FLOAT_EQ(exposure.speedUp, 4.0f);
    EXPECT_FLOAT_EQ(exposure.speedDown, 0.5f);
    EXPECT_FLOAT_EQ(exposure.transitionDistance, 2.0f);
    for (size_t i = 0; i < 2; ++i) {
        const auto& light = restored.lighting().lights[i + 1];
        EXPECT_FALSE(light.imported.has_value());
        EXPECT_EQ(light.properties.type, lighting.lights[i + 1].properties.type);
        EXPECT_EQ(light.properties.intensityUnit, LightUnit::EV100);
        EXPECT_DOUBLE_EQ(light.properties.intensity, -1.0);
        EXPECT_DOUBLE_EQ(light.properties.sourceRadius, lighting.lights[i + 1].properties.sourceRadius);
        EXPECT_DOUBLE_EQ(light.properties.volumetricScatteringIntensity, lighting.lights[i + 1].properties.volumetricScatteringIntensity);
        EXPECT_EQ(light.properties.castVolumetricShadow, lighting.lights[i + 1].properties.castVolumetricShadow);
        EXPECT_FLOAT_EQ(light.position.x, -1.0f);
        EXPECT_FLOAT_EQ(light.direction.y, -2.0f);
        EXPECT_EQ(light.enabled, lighting.lights[i + 1].enabled);
    }
    EXPECT_EQ(restored.lighting().lights[0].properties.intensityUnit, LightUnit::EV100);
    EXPECT_DOUBLE_EQ(restored.lighting().lights[0].properties.intensity, -3.0);
    EXPECT_EQ(restored.lights()[0].intensityUnit, LightUnit::EV100);
    EXPECT_DOUBLE_EQ(restored.lights()[0].intensity, -3.0);
    auto invalidExposure = lighting;
    invalidExposure.exposureEV100 = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(restored.setLighting(invalidExposure));
    ASSERT_TRUE(restored.setLighting({}));
    ASSERT_TRUE(restored.revert(message)) << message;
    EXPECT_EQ(restored.lighting().lights.size(), 3u);
    restored.clear();
    EXPECT_TRUE(restored.lighting().lights.empty());
}

TEST(SceneEditing, AutoExposureValidationAndLegacyLoading)
{
    using namespace metallic::scene;
    LightingSettings lighting;
    EXPECT_TRUE(validLightingSettings(lighting));
    lighting.autoExposure.lowPercent = lighting.autoExposure.highPercent;
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.minEV100 = lighting.autoExposure.maxEV100 + 1.0f;
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.histogramMaxEV100 = lighting.autoExposure.histogramMinEV100;
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.speedDown = -1.0f;
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.compensation = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(validLightingSettings(lighting));
    lighting = {};
    lighting.autoExposure.minEV100 = lighting.autoExposure.maxEV100;
    lighting.autoExposure.speedDown = 0.0f;
    EXPECT_TRUE(validLightingSettings(lighting));

    const auto directory = prepareOutputDirectory() / "auto_exposure";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(source));
    SceneDocument document;
    ASSERT_TRUE(document.load(source));
    EXPECT_TRUE(document.lighting().autoExposure.enabled);
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    const auto path = document.documentPath();
    nlohmann::json saved;
    { std::ifstream stream(path); stream >> saved; }
    saved["world"]["lighting"].erase("autoExposure");
    saved["world"]["lighting"]["exposureEV100"] = 7.0;
    writeTextFile(path, saved.dump(2));
    SceneDocument legacy;
    ASSERT_TRUE(legacy.load(path));
    EXPECT_FALSE(legacy.lighting().autoExposure.enabled);
    EXPECT_FLOAT_EQ(legacy.lighting().exposureEV100, 7.0f);
    for (const auto& invalid : {nlohmann::json{{"speedUp", -1.0}},
             nlohmann::json{{"minEV100", 10.0}, {"maxEV100", 2.0}},
             nlohmann::json{{"enabled", "yes"}}, nlohmann::json{{"compensation", "invalid"}}}) {
        saved["world"]["lighting"]["autoExposure"] = invalid;
        writeTextFile(path, saved.dump(2));
        SceneDocument rejected;
        EXPECT_FALSE(rejected.load(path));
    }
}

TEST(WorldEnvironment, FixedSlotsSnapshotsAndValidation)
{
    using namespace metallic::scene;
    using namespace metallic::environment;
    SceneDocument document;
    const auto initial = document.environmentSnapshot();
    ASSERT_EQ(initial.celestial.size(), 2u);
    EXPECT_FALSE(initial.celestial[static_cast<size_t>(CelestialLightIndex::Sun)].enabled);
    EXPECT_FALSE(initial.celestial[static_cast<size_t>(CelestialLightIndex::Moon)].enabled);
    WorldEnvironment world;
    world.sun = {.direction = float3(0.0f, -2.0f, -1.0f), .color = float3(1.0f, 0.8f, 0.6f),
        .illuminance = 80000.0f, .angularRadius = 0.00465f, .enabled = true};
    world.moon = {.direction = float3(0.0f, -1.0f, 1.0f), .color = float3(0.7f, 0.8f, 1.0f),
        .illuminance = 0.25f, .angularRadius = 0.0045f, .enabled = true};
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto captured = document.environmentSnapshot();
    EXPECT_EQ(captured.celestial[0], world.sun);
    EXPECT_EQ(captured.celestial[1], world.moon);
    EXPECT_GT(captured.celestialRevision, initial.celestialRevision);
    EXPECT_GT(captured.lightingRevision, initial.lightingRevision);
    EXPECT_FALSE(document.setWorldEnvironment(world));
    EXPECT_EQ(document.environmentSnapshot().celestialRevision, captured.celestialRevision);
    world.sun.direction = float3(1.0f, -1.0f, 0.0f);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    EXPECT_FLOAT_EQ(captured.celestial[0].direction.x, 0.0f);
    const auto beforeInvalid = document.worldEnvironment();
    for (int invalidCase = 0; invalidCase < 4; ++invalidCase) {
        auto invalid = beforeInvalid;
        if (invalidCase == 0) { invalid.sun.direction = float3(0.0f); }
        if (invalidCase == 1) { invalid.moon.illuminance = -1.0f; }
        if (invalidCase == 2) { invalid.sun.angularRadius = std::numeric_limits<float>::infinity(); }
        if (invalidCase == 3) { invalid.moon.color.x = -0.1f; }
        EXPECT_FALSE(document.setWorldEnvironment(invalid));
        EXPECT_EQ(document.worldEnvironment(), beforeInvalid);
    }
    LightingSettings invalidProduction;
    invalidProduction.lights.emplace_back().properties.type = "directional";
    EXPECT_FALSE(validLightingSettings(invalidProduction));
    EXPECT_FALSE(document.setLighting(invalidProduction));
    const auto beforeHDRI = document.environmentSnapshot();
    auto hdri = document.environment();
    hdri.intensity = 2.0f;
    ASSERT_TRUE(document.setEnvironment(hdri));
    EXPECT_EQ(document.environmentSnapshot().celestialRevision, beforeHDRI.celestialRevision);
    EXPECT_GT(document.environmentSnapshot().lightingRevision, beforeHDRI.lightingRevision);
}

TEST(WorldEnvironment, glTFDirectionalImportIsIgnoredWithWarning)
{
    using namespace metallic::scene;
    const auto path = writeNativePunctualScene(prepareOutputDirectory() / "ignored_directional");
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    nlohmann::json asset;
    { std::ifstream stream(path); stream >> asset; }
    asset["extensions"]["KHR_lights_punctual"]["lights"][0]["type"] = "directional";
    writeTextFile(path, asset.dump(2));
    Scene scene;
    ASSERT_TRUE(scene.load(path)) << scene.lastLoadResult().error;
    EXPECT_EQ(scene.lights().size(), 3u);
    EXPECT_FALSE(scene.objectForNode(1).hasComponent<LightComponent>());
    EXPECT_NE(scene.lastLoadResult().warning.find("Ignored glTF directional light"), std::string::npos);
    EXPECT_FALSE(scene.worldEnvironment().sun.enabled);
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    EXPECT_EQ(document.lighting().lights.size(), 3u);
    EXPECT_NE(document.documentWarning().find("Ignored glTF directional light"), std::string::npos);
    EXPECT_FALSE(document.worldEnvironment().sun.enabled);
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(document.documentPath())) << document.documentWarning();
    EXPECT_EQ(document.lighting().lights.size(), 3u);
    EXPECT_FALSE(document.worldEnvironment().sun.enabled);
}

TEST(WorldEnvironment, PhysicalAtmosphereSnapshotRevisionDomainsAndValidation)
{
    using namespace metallic::scene;
    using namespace metallic::environment;
    SceneDocument document;
    const auto initial = document.environmentSnapshot();
    EXPECT_EQ(initial.source, EnvironmentSource::HDRI);
    EXPECT_EQ(initial.atmosphereRevision, 0u);
    EXPECT_TRUE(validAtmosphereState(initial.atmosphere));
    auto world = document.worldEnvironment();
    world.source = EnvironmentSource::PhysicalAtmosphere;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto selected = document.environmentSnapshot();
    EXPECT_EQ(selected.source, EnvironmentSource::PhysicalAtmosphere);
    EXPECT_GT(selected.atmosphereRevision, initial.atmosphereRevision);
    EXPECT_EQ(selected.celestialRevision, initial.celestialRevision);
    EXPECT_GT(selected.lightingRevision, initial.lightingRevision);
    world.atmosphere.aerialPerspectiveStartDepthKm = 0.1f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto startChanged = document.environmentSnapshot();
    EXPECT_GT(startChanged.atmosphereRevision, selected.atmosphereRevision);
    EXPECT_EQ(startChanged.celestialRevision, selected.celestialRevision);
    EXPECT_FLOAT_EQ(selected.atmosphere.aerialPerspectiveStartDepthKm, 0.0f);
    EXPECT_FLOAT_EQ(startChanged.atmosphere.aerialPerspectiveStartDepthKm, 0.1f);
    world.atmosphere.mieScaleHeightKm = 2.0f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto atmosphereChanged = document.environmentSnapshot();
    EXPECT_GT(atmosphereChanged.atmosphereRevision, startChanged.atmosphereRevision);
    EXPECT_EQ(atmosphereChanged.celestialRevision, selected.celestialRevision);
    EXPECT_FLOAT_EQ(selected.atmosphere.mieScaleHeightKm, 1.2f);
    world.sun.enabled = true;
    world.sun.topOfAtmosphereIrradiance.x = 1.5f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto celestialChanged = document.environmentSnapshot();
    EXPECT_GT(celestialChanged.celestialRevision, atmosphereChanged.celestialRevision);
    EXPECT_EQ(celestialChanged.atmosphereRevision, atmosphereChanged.atmosphereRevision);
    auto hdri = document.environment();
    hdri.intensity = 4.0f;
    ASSERT_TRUE(document.setEnvironment(hdri));
    const auto hdriChanged = document.environmentSnapshot();
    EXPECT_EQ(hdriChanged.celestialRevision, celestialChanged.celestialRevision);
    EXPECT_EQ(hdriChanged.atmosphereRevision, celestialChanged.atmosphereRevision);
    EXPECT_GT(hdriChanged.lightingRevision, celestialChanged.lightingRevision);
    EXPECT_FALSE(document.setWorldEnvironment(world));
    for (int invalidCase = 0; invalidCase < 16; ++invalidCase) {
        auto invalid = world;
        auto& atmosphere = invalid.atmosphere;
        if (invalidCase == 0) { invalid.source = static_cast<EnvironmentSource>(99); }
        if (invalidCase == 1) { atmosphere.planetCenter[0] = std::numeric_limits<double>::quiet_NaN(); }
        if (invalidCase == 2) { atmosphere.topRadiusKm = atmosphere.bottomRadiusKm; }
        if (invalidCase == 3) { atmosphere.rayleighScattering.x = -1.0f; }
        if (invalidCase == 4) { atmosphere.rayleighScaleHeightKm = 0.0f; }
        if (invalidCase == 5) { atmosphere.mieScattering.y = atmosphere.mieExtinction.y + 1.0f; }
        if (invalidCase == 6) { atmosphere.mieScaleHeightKm = -1.0f; }
        if (invalidCase == 7) { atmosphere.mieAnisotropy = 1.0f; }
        if (invalidCase == 8) { atmosphere.ozoneAbsorption.z = std::numeric_limits<float>::infinity(); }
        if (invalidCase == 9) { atmosphere.ozoneWidthKm = 0.0f; }
        if (invalidCase == 10) { atmosphere.groundAlbedo.y = 1.01f; }
        if (invalidCase == 11) { atmosphere.maxAerialDistanceKm = -1.0f; }
        if (invalidCase == 12) { invalid.sun.topOfAtmosphereIrradiance.z = 100.1f; }
        if (invalidCase == 13) { invalid.moon.topOfAtmosphereIrradiance.x = -0.001f; }
        if (invalidCase == 14) { atmosphere.aerialPerspectiveStartDepthKm = -0.1f; }
        if (invalidCase == 15) { atmosphere.aerialPerspectiveStartDepthKm = std::numeric_limits<float>::infinity(); }
        EXPECT_FALSE(document.setWorldEnvironment(invalid)) << invalidCase;
        EXPECT_EQ(document.worldEnvironment(), world) << invalidCase;
        EXPECT_EQ(document.environmentSnapshot().atmosphereRevision, hdriChanged.atmosphereRevision);
        EXPECT_EQ(document.environmentSnapshot().celestialRevision, hdriChanged.celestialRevision);
    }
}

TEST(WorldEnvironment, PhysicalAtmosphereDocumentRoundTripAndTransactionalRejection)
{
    using namespace metallic::scene;
    using namespace metallic::environment;
    const auto directory = prepareOutputDirectory() / "physical_atmosphere_document";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(source));
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    auto world = document.worldEnvironment();
    world.source = EnvironmentSource::PhysicalAtmosphere;
    world.atmosphere.planetCenter = {123456789012.125, -6360000.0625, -987654321.875};
    EXPECT_FALSE(world.sun.castShadowsOnAtmosphere);
    EXPECT_FALSE(world.moon.castShadowsOnAtmosphere);
    world.sun.castShadowsOnAtmosphere = true;
    world.atmosphere.bottomRadiusKm = 6400.0f;
    world.atmosphere.topRadiusKm = 6550.0f;
    world.atmosphere.rayleighScattering = float3(0.004f, 0.01f, 0.025f);
    world.atmosphere.rayleighScaleHeightKm = 9.5f;
    world.atmosphere.mieScattering = float3(0.002f, 0.003f, 0.004f);
    world.atmosphere.mieExtinction = float3(0.003f, 0.004f, 0.005f);
    world.atmosphere.mieScaleHeightKm = 2.5f;
    world.atmosphere.mieAnisotropy = 0.65f;
    world.atmosphere.ozoneAbsorption = float3(0.001f, 0.002f, 0.003f);
    world.atmosphere.ozoneCenterAltitudeKm = 27.0f;
    world.atmosphere.ozoneWidthKm = 12.0f;
    world.atmosphere.groundAlbedo = float3(0.1f, 0.2f, 0.4f);
    world.atmosphere.maxAerialDistanceKm = 2000.0f;
    world.atmosphere.aerialPerspectiveStartDepthKm = 0.25f;
    auto& fog = world.volumetricFog;
    fog.enabled = true;
    fog.density = 0.47f;
    fog.heightFalloff = 0.18f;
    fog.heightMeters = -3.0f;
    fog.secondDensity = 0.11f;
    fog.secondHeightFalloff = 0.07f;
    fog.secondHeightOffsetMeters = 4.0f;
    fog.albedo = float3(0.6f, 0.8f, 0.9f);
    fog.emissive = float3(0.1f, 0.0f, 0.3f);
    fog.startDistanceMeters = 1.0f;
    fog.distanceMeters = 49.0f;
    fog.nearFadeInDistanceMeters = 2.0f;
    fog.extinctionScale = 1.4f;
    fog.scatteringDistribution = -0.28f;
    fog.directionalScatteringIntensity = 1.6f;
    EXPECT_FLOAT_EQ(fog.skyLightVolumetricScatteringIntensity, 1.0f);
    EXPECT_FLOAT_EQ(fog.skyOcclusionMaxDistanceMeters, 10.0f);
    fog.skyLightVolumetricScatteringIntensity = 0.35f;
    fog.skyOcclusionMaxDistanceMeters = 5.0f;
    fog.localVolumes.push_back({.enabled = false, .centerMeters = {-10.0f, 5.0f, 1.0f},
        .rotationDegrees = {2.0f, 30.0f, 15.0f}, .radiusMeters = 3.0f, .radialExtinction = 0.3f,
        .heightExtinction = 1.5f, .heightFalloff = 58.0f, .heightOffset = -0.25f,
        .albedo = {1.0f, 0.4f, 0.3f}, .emissive = {0.2f, 0.3f, 0.6f}, .sortPriority = -5});
    fog.localVolumes.emplace_back();
    world.sun.enabled = true;
    world.sun.topOfAtmosphereIrradiance = float3(1.4f, 1.8f, 1.9f);
    world.moon.topOfAtmosphereIrradiance = float3(0.00001f, 0.000012f, 0.000009f);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    const auto sidecar = document.documentPath();
    nlohmann::json saved;
    { std::ifstream stream(sidecar); stream >> saved; }
    EXPECT_EQ(saved["world"]["environment"]["source"], "physicalAtmosphere");
    EXPECT_FLOAT_EQ(saved["world"]["environment"]["atmosphere"]["aerialPerspectiveStartDepthKm"].get<float>(), 0.25f);
    EXPECT_DOUBLE_EQ(saved["world"]["environment"]["atmosphere"]["planetCenter"][0].get<double>(),
        world.atmosphere.planetCenter[0]);
    SceneDocument restored;
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment(), world);
    const auto identity = restored.resourceIdentity();
    EXPECT_EQ(restored.environmentSnapshot().volumetricFog, fog);
    const std::array<nlohmann::json, 19> invalidSettings{
        nlohmann::json{{"volumetricFog", {{"skyLightVolumetricScatteringIntensity", -1.0}}}},
        nlohmann::json{{"volumetricFog", {{"skyOcclusionMaxDistanceMeters", -1.0}}}},
        nlohmann::json{{"moon", {{"castShadowsOnAtmosphere", "false"}}}},
        nlohmann::json{{"volumetricFog", {{"localVolumes", "sphere"}}}},
        nlohmann::json{{"volumetricFog", {{"localVolumes", {{{"sortPriority", 1.5}}}}}}},
        nlohmann::json{{"volumetricFog", {{"localVolumes", {{{"radiusMeters", 0.0}}}}}}},
        nlohmann::json{{"volumetricFog", {{"albedo", {0.5, 1.1, 0.8}}}}},
        nlohmann::json{{"volumetricFog", {{"scatteringDistribution", -1.0}}}},
        nlohmann::json{{"volumetricFog", {{"startDistanceMeters", 70.0}, {"distanceMeters", 60.0}}}},
        nlohmann::json{{"source", "weather"}}, nlohmann::json{{"source", 2}},
        nlohmann::json{{"atmosphere", {{"planetCenter", {0.0, 1.0}}}}},
        nlohmann::json{{"atmosphere", {{"topRadiusKm", 10.0}}}},
        nlohmann::json{{"atmosphere", {{"mieAnisotropy", 1.0}}}},
        nlohmann::json{{"atmosphere", {{"aerialPerspectiveStartDepthKm", -0.01}}}},
        nlohmann::json{{"atmosphere", {{"rayleighScattering", {-0.1, 0.1, 0.2}}}}},
        nlohmann::json{{"atmosphere", {{"groundAlbedo", {0.5, 1.1, 0.5}}}}},
        nlohmann::json{{"sun", {{"topOfAtmosphereIrradiance", {1.0, 101.0, 1.0}}}}},
        nlohmann::json{{"moon", {{"topOfAtmosphereIrradiance", "invalid"}}}},
    };
    for (const auto& invalid : invalidSettings) {
        auto rejected = saved;
        rejected["world"]["environment"].update(invalid);
        writeTextFile(sidecar, rejected.dump(2));
        EXPECT_FALSE(restored.load(sidecar)) << invalid.dump();
        EXPECT_EQ(restored.worldEnvironment(), world);
        EXPECT_EQ(restored.resourceIdentity(), identity);
    }
    auto legacy = saved;
    legacy["world"]["environment"]["atmosphere"].erase("aerialPerspectiveStartDepthKm");
    writeTextFile(sidecar, legacy.dump(2));
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment().source, EnvironmentSource::PhysicalAtmosphere);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().atmosphere.aerialPerspectiveStartDepthKm, 0.0f);
    legacy["world"]["environment"].erase("source");
    legacy["world"]["environment"].erase("atmosphere");
    legacy["world"]["environment"].erase("volumetricFog");
    legacy["world"]["environment"]["sun"].erase("topOfAtmosphereIrradiance");
    legacy["world"]["environment"]["moon"].erase("topOfAtmosphereIrradiance");
    writeTextFile(sidecar, legacy.dump(2));
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment().source, EnvironmentSource::HDRI);
    EXPECT_EQ(restored.worldEnvironment().atmosphere, AtmosphereState{});
    EXPECT_EQ(restored.worldEnvironment().volumetricFog, VolumetricFogState{});
    EXPECT_EQ(restored.worldEnvironment().sun.illuminance, world.sun.illuminance);
}

TEST(WorldEnvironment, DynamicAuthoringSnapshotsAndRevisionDomains)
{
    using namespace metallic::scene;
    using namespace metallic::environment;
    SceneDocument document;
    auto world = document.worldEnvironment();
    world.source = EnvironmentSource::PhysicalAtmosphere;
    world.sun.enabled = true;
    world.moon.enabled = true;
    world.time.julianDateUTC = 2460483.0;
    world.astronomy.mode = AstronomyMode::Astronomical;
    world.astronomy.latitudeDegrees = 35.0;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto astronomical = document.environmentSnapshot();
    EXPECT_TRUE(astronomical.evaluatedAstronomy.automatic);
    EXPECT_EQ(astronomical.authoredCelestial[0], world.sun);
    EXPECT_EQ(astronomical.authoredCelestial[1], world.moon);
    EXPECT_EQ(astronomical.time, world.time);
    EXPECT_EQ(astronomical.astronomy, world.astronomy);
    EXPECT_EQ(document.worldEnvironment(), world);
    EXPECT_GE(astronomical.evaluatedAstronomy.moonIlluminatedFraction, 0.0f);
    EXPECT_LE(astronomical.evaluatedAstronomy.moonIlluminatedFraction, 1.0f);

    world.weather.cloudEnabled = true;
    world.weather.cloudCoverage = 0.6f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto cloudy = document.environmentSnapshot();
    EXPECT_GT(cloudy.weatherRevision, astronomical.weatherRevision);
    EXPECT_EQ(cloudy.celestialRevision, astronomical.celestialRevision);
    EXPECT_EQ(cloudy.astronomyRevision, astronomical.astronomyRevision);
    EXPECT_EQ(cloudy.atmosphereRevision, astronomical.atmosphereRevision);
    EXPECT_EQ(cloudy.celestial, astronomical.celestial);
    EXPECT_FLOAT_EQ(astronomical.weather.cloudCoverage, 0.0f);

    world.weather.humidity = 0.5f;
    world.weather.aerosolDensity = 2.0f;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto humid = document.environmentSnapshot();
    EXPECT_GT(humid.weatherRevision, cloudy.weatherRevision);
    EXPECT_GT(humid.atmosphereRevision, cloudy.atmosphereRevision);
    EXPECT_EQ(humid.celestialRevision, cloudy.celestialRevision);
    EXPECT_EQ(humid.authoredAtmosphere, world.atmosphere);
    EXPECT_NEAR(humid.atmosphere.mieScattering.x, world.atmosphere.mieScattering.x * 3.5f, 1e-7f);
    EXPECT_EQ(humid.celestial, cloudy.celestial);
    world.time.julianDateUTC += 0.25;
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto evening = document.environmentSnapshot();
    EXPECT_GT(evening.astronomyRevision, humid.astronomyRevision);
    EXPECT_GT(evening.celestialRevision, humid.celestialRevision);
    EXPECT_EQ(evening.weatherRevision, humid.weatherRevision);
    EXPECT_EQ(evening.atmosphereRevision, humid.atmosphereRevision);
    EXPECT_FALSE(document.setWorldEnvironment(world));

    const auto revisions = document.environmentSnapshot();
    for (int invalidCase = 0; invalidCase < 19; ++invalidCase) {
        auto invalid = world;
        if (invalidCase == 0) { invalid.time.julianDateUTC = std::numeric_limits<double>::quiet_NaN(); }
        if (invalidCase == 1) { invalid.time.timeScale = std::numeric_limits<double>::infinity(); }
        if (invalidCase == 2) { invalid.astronomy.mode = static_cast<AstronomyMode>(99); }
        if (invalidCase == 3) { invalid.astronomy.latitudeDegrees = 90.1; }
        if (invalidCase == 4) { invalid.astronomy.longitudeDegrees = -180.1; }
        if (invalidCase == 5) { invalid.astronomy.moonAlbedo = -0.1f; }
        if (invalidCase == 6) { invalid.weather.cloudCoverage = 1.01f; }
        if (invalidCase == 7) { invalid.weather.cloudDensity = -0.1f; }
        if (invalidCase == 8) { invalid.weather.cloudTopAltitudeKm = invalid.weather.cloudBaseAltitudeKm; }
        if (invalidCase == 9) { invalid.weather.cloudExtinctionPerKm = std::numeric_limits<float>::infinity(); }
        if (invalidCase == 10) { invalid.weather.aerosolDensity = -0.1f; }
        if (invalidCase == 11) { invalid.weather.humidity = 1.1f; }
        if (invalidCase == 12) { invalid.weather.precipitation = -0.1f; }
        if (invalidCase == 13) { invalid.weather.windSpeed = -1.0f; }
        if (invalidCase == 14) { invalid.weather.windDirection = float2(0.0f); }
        if (invalidCase == 15) { invalid.time.julianDateUTC = kMaximumJulianDateUTC + 1.0; }
        if (invalidCase == 16) { invalid.weather.cloudBaseAltitudeKm = -1.0f; }
        if (invalidCase == 17) { invalid.weather.cloudTopAltitudeKm = 101.0f; }
        if (invalidCase == 18) { invalid.atmosphere.topRadiusKm = invalid.atmosphere.bottomRadiusKm + 2.0f; }
        EXPECT_FALSE(document.setWorldEnvironment(invalid)) << invalidCase;
        EXPECT_EQ(document.worldEnvironment(), world);
        EXPECT_EQ(document.environmentSnapshot().weatherRevision, revisions.weatherRevision);
        EXPECT_EQ(document.environmentSnapshot().astronomyRevision, revisions.astronomyRevision);
    }
    auto boundary = world;
    boundary.weather.cloudTopAltitudeKm = boundary.atmosphere.topRadiusKm - boundary.atmosphere.bottomRadiusKm;
    ASSERT_TRUE(document.setWorldEnvironment(boundary));
    auto outside = boundary;
    outside.weather.cloudTopAltitudeKm = std::nextafter(boundary.weather.cloudTopAltitudeKm,
        std::numeric_limits<float>::infinity());
    EXPECT_FALSE(document.setWorldEnvironment(outside));
    EXPECT_EQ(document.worldEnvironment(), boundary);
    for (int inactiveCase = 0; inactiveCase < 5; ++inactiveCase) {
        auto inactive = outside;
        if (inactiveCase == 0) { inactive.source = EnvironmentSource::HDRI; }
        if (inactiveCase == 1) { inactive.weather.cloudEnabled = false; }
        if (inactiveCase == 2) { inactive.weather.cloudCoverage = 0.0f; }
        if (inactiveCase == 3) { inactive.weather.cloudDensity = 0.0f; }
        if (inactiveCase == 4) { inactive.weather.cloudExtinctionPerKm = 0.0f; }
        EXPECT_TRUE(document.setWorldEnvironment(inactive)) << inactiveCase;
        EXPECT_EQ(document.worldEnvironment(), inactive);
    }
}

TEST(WorldEnvironment, DynamicDocumentRoundTripRejectsInvalidStateAndPreservesLegacy)
{
    using namespace metallic::scene;
    using namespace metallic::environment;
    const auto directory = prepareOutputDirectory() / "dynamic_world_document";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(source));
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    auto world = document.worldEnvironment();
    world.source = EnvironmentSource::PhysicalAtmosphere;
    world.sun.enabled = world.moon.enabled = true;
    world.time = {.julianDateUTC = 2460483.123456789, .timeScale = -120.25, .paused = false};
    world.astronomy = {.mode = AstronomyMode::SimplifiedDayCycle, .latitudeDegrees = 35.678901234,
        .longitudeDegrees = -122.345678901, .moonAlbedo = 0.18f};
    world.weather = {.cloudEnabled = true, .cloudCoverage = 0.75f, .cloudDensity = 2.5f,
        .cloudBaseAltitudeKm = 2.0f, .cloudTopAltitudeKm = 6.0f, .cloudExtinctionPerKm = 12.0f,
        .cloudPatternWorldSizeKm = 2.0f, .cloudVerticalNoiseWorldSizeKm = 1.25f,
        .cloudDetailWorldSizeKm = 3.0f, .cloudDetailErosion = 0.4f,
        .cloudWarpStrength = 0.4f, .cloudWarpDetailScale = 1.25f,
        .cloudPatternOffsetKm = float2(-0.02f, 0.06f), .cloudShadowExtentKm = 0.5f,
        .aerosolDensity = 3.0f, .humidity = 0.8f, .precipitation = 0.6f, .windSpeed = 15.5f,
        .windDirection = float2(-2.0f, 1.0f), .noiseSeed = UINT32_MAX,
        .voxelCloud = VoxelCloudBounds{float3(-450, 2800, -510), float3(440, 4400, 510)}};
    ASSERT_TRUE(document.setWorldEnvironment(world));
    const auto voxelRevision = document.environmentSnapshot().weatherRevision;
    auto movedCloud = world;
    movedCloud.weather.voxelCloud->minimumMetres.x += 1.0f;
    ASSERT_TRUE(document.setWorldEnvironment(movedCloud));
    EXPECT_GT(document.environmentSnapshot().weatherRevision, voxelRevision);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    EXPECT_FALSE(document.dirty());
    nlohmann::json saved;
    { std::ifstream stream(document.documentPath()); stream >> saved; }
    EXPECT_EQ(saved["world"]["environment"]["astronomy"]["mode"], "simplifiedDayCycle");
    EXPECT_DOUBLE_EQ(saved["world"]["environment"]["time"]["julianDateUTC"].get<double>(), world.time.julianDateUTC);
    EXPECT_EQ(saved["world"]["environment"]["weather"]["noiseSeed"].get<uint32_t>(), UINT32_MAX);
    EXPECT_FALSE(saved["world"]["environment"].contains("evaluatedAstronomy"));
    EXPECT_FALSE(saved["world"]["environment"].contains("elapsedSeconds"));
    SceneDocument restored;
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment(), world);
    EXPECT_EQ(restored.environmentSnapshot().authoredAtmosphere, world.atmosphere);
    const auto evaluation = world.snapshot(1, 1, 0, 0, 0, 7200.0);
    EXPECT_NE(evaluation.evaluatedAstronomy.julianDateUTC, world.time.julianDateUTC);
    EXPECT_EQ(document.worldEnvironment(), world);
    EXPECT_FALSE(document.dirty());
    const auto identity = restored.resourceIdentity();
    const std::array<nlohmann::json, 33> invalidSettings{
        nlohmann::json{{"time", false}}, nlohmann::json{{"time", {{"julianDateUTC", 0.0}}}},
        nlohmann::json{{"time", {{"paused", "false"}}}}, nlohmann::json{{"time", {{"timeScale", 1e10}}}},
        nlohmann::json{{"astronomy", {{"mode", "ephemeris"}}}}, nlohmann::json{{"astronomy", {{"mode", 2}}}},
        nlohmann::json{{"astronomy", {{"latitudeDegrees", 91.0}}}},
        nlohmann::json{{"astronomy", {{"moonAlbedo", 1.1}}}},
        nlohmann::json{{"weather", {{"cloudEnabled", 1}}}},
        nlohmann::json{{"weather", {{"cloudBaseAltitudeKm", 10.0}, {"cloudTopAltitudeKm", 2.0}}}},
        nlohmann::json{{"weather", {{"cloudPatternWorldSizeKm", 0.0}}}},
        nlohmann::json{{"weather", {{"cloudVerticalNoiseWorldSizeKm", 0.0}}}},
        nlohmann::json{{"weather", {{"cloudDetailWorldSizeKm", -1.0}}}},
        nlohmann::json{{"weather", {{"cloudDetailWorldSizeKm", 0.001}}}},
        nlohmann::json{{"weather", {{"cloudDetailErosion", -0.01}}}},
        nlohmann::json{{"weather", {{"cloudDetailErosion", 1.01}}}},
        nlohmann::json{{"weather", {{"cloudWarpStrength", -0.01}}}},
        nlohmann::json{{"weather", {{"cloudWarpStrength", 1.01}}}},
        nlohmann::json{{"weather", {{"cloudWarpDetailScale", 0.0}}}},
        nlohmann::json{{"weather", {{"cloudWarpDetailScale", 8.01}}}},
        nlohmann::json{{"weather", {{"cloudPatternOffsetKm", {0.0, 100001.0}}}}},
        nlohmann::json{{"weather", {{"cloudPatternOffsetKm", {1.0, 2.0, 3.0}}}}},
        nlohmann::json{{"weather", {{"cloudShadowExtentKm", -1.0}}}},
        nlohmann::json{{"weather", {{"windDirection", {0.0, 0.0}}}}},
        nlohmann::json{{"weather", {{"windDirection", {1.0, 2.0, 3.0}}}}},
        nlohmann::json{{"weather", {{"noiseSeed", -1}}}},
        nlohmann::json{{"weather", {{"noiseSeed", 4294967296.0}}}},
        nlohmann::json{{"weather", {{"cloudTopAltitudeKm", 101.0}}}},
        nlohmann::json{{"weather", {{"voxelCloud", {{"minimumMetres", {-450.0, 2800.0, -510.0}}}}}}},
        nlohmann::json{{"weather", {{"voxelCloud", {{"minimumMetres", {450.0, 2800.0, -510.0}},
            {"maximumMetres", {440.0, 4400.0, 510.0}}}}}}},
        nlohmann::json{{"weather", {{"voxelCloud", {{"minimumMetres", {-450.0, 1950.0, -510.0}},
            {"maximumMetres", {440.0, 4400.0, 510.0}}}}}}},
        nlohmann::json{{"weather", {{"voxelCloud", {{"minimumMetres", {-450.0, 2800.0, -510.0}},
            {"maximumMetres", {440.0, 6000.0, 510.0}}}}}}},
        nlohmann::json{{"atmosphere", {{"topRadiusKm", 6364.0}}}},
    };
    for (const auto& invalid : invalidSettings) {
        auto rejected = saved;
        auto& rejectedEnvironment = rejected["world"]["environment"];
        for (auto setting = invalid.begin(); setting != invalid.end(); ++setting) {
            if (setting.value().is_object() && rejectedEnvironment[setting.key()].is_object()) {
                rejectedEnvironment[setting.key()].update(setting.value());
            } else {
                rejectedEnvironment[setting.key()] = setting.value();
            }
        }
        writeTextFile(document.documentPath(), rejected.dump(2));
        EXPECT_FALSE(restored.load(document.documentPath())) << invalid.dump();
        EXPECT_EQ(restored.worldEnvironment(), world);
        EXPECT_EQ(restored.resourceIdentity(), identity);
    }
    auto boundaryDocument = saved;
    boundaryDocument["world"]["environment"]["weather"]["cloudTopAltitudeKm"] = 100.0;
    writeTextFile(document.documentPath(), boundaryDocument.dump(2));
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudTopAltitudeKm, 100.0f);
    EXPECT_EQ(restored.worldEnvironment().source, EnvironmentSource::PhysicalAtmosphere);
    const auto boundaryIdentity = restored.resourceIdentity();
    auto outsideDocument = boundaryDocument;
    outsideDocument["world"]["environment"]["weather"]["cloudTopAltitudeKm"] =
        std::nextafter(100.0f, std::numeric_limits<float>::infinity());
    writeTextFile(document.documentPath(), outsideDocument.dump(2));
    EXPECT_FALSE(restored.load(document.documentPath()));
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudTopAltitudeKm, 100.0f);
    EXPECT_EQ(restored.resourceIdentity(), boundaryIdentity);
    for (int inactiveCase = 0; inactiveCase < 5; ++inactiveCase) {
        auto inactive = saved;
        auto& settings = inactive["world"]["environment"];
        settings["weather"]["cloudTopAltitudeKm"] = 1000.0;
        if (inactiveCase == 0) { settings["source"] = "hdri"; }
        if (inactiveCase == 1) { settings["weather"]["cloudEnabled"] = false; }
        if (inactiveCase == 2) { settings["weather"]["cloudCoverage"] = 0.0; }
        if (inactiveCase == 3) { settings["weather"]["cloudDensity"] = 0.0; }
        if (inactiveCase == 4) { settings["weather"]["cloudExtinctionPerKm"] = 0.0; }
        writeTextFile(document.documentPath(), inactive.dump(2));
        ASSERT_TRUE(restored.load(document.documentPath())) << inactiveCase << ": " << restored.documentWarning();
        EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudTopAltitudeKm, 1000.0f);
    }
    auto legacy = saved;
    auto& legacyWeather = legacy["world"]["environment"]["weather"];
    legacyWeather.erase("cloudVerticalNoiseWorldSizeKm");
    legacyWeather.erase("cloudPatternOffsetKm");
    legacyWeather.erase("cloudDetailWorldSizeKm");
    legacyWeather.erase("cloudDetailErosion");
    legacyWeather.erase("cloudWarpStrength");
    legacyWeather.erase("cloudWarpDetailScale");
    legacyWeather.erase("voxelCloud");
    writeTextFile(document.documentPath(), legacy.dump(2));
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudPatternWorldSizeKm, 2.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudVerticalNoiseWorldSizeKm, 256.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudDetailWorldSizeKm, 0.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudDetailErosion, WeatherState{}.cloudDetailErosion);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudWarpStrength, 1.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudWarpDetailScale, 1.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudPatternOffsetKm.x, 0.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudPatternOffsetKm.y, 0.0f);
    EXPECT_FALSE(restored.worldEnvironment().weather.voxelCloud.has_value());
    for (const auto* name : {"time", "astronomy", "weather"}) { legacy["world"]["environment"].erase(name); }
    writeTextFile(document.documentPath(), legacy.dump(2));
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment().time, EnvironmentTimeState{});
    EXPECT_EQ(restored.worldEnvironment().astronomy, AstronomyState{});
    EXPECT_EQ(restored.worldEnvironment().weather, WeatherState{});
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudPatternWorldSizeKm, 256.0f);
    EXPECT_FLOAT_EQ(restored.worldEnvironment().weather.cloudShadowExtentKm, 32.0f);
    EXPECT_EQ(restored.environmentSnapshot().celestial[0], world.sun);
    EXPECT_EQ(restored.environmentSnapshot().celestial[1], world.moon);
    EXPECT_EQ(restored.environmentSnapshot().atmosphere, world.atmosphere);
}

TEST(WorldEnvironment, DynamicWorldSampleLoadsAuthoredState)
{
    using namespace metallic::environment;
    metallic::scene::SceneDocument document;
    ASSERT_TRUE(document.load(std::filesystem::path(PROJECT_SOURCE_DIR) /
        "Asset/LookDev/DynamicWorld/DynamicWorld.metallic_scene.json")) << document.documentWarning();
    const auto& authored = document.worldEnvironment();
    EXPECT_EQ(authored.source, EnvironmentSource::PhysicalAtmosphere);
    EXPECT_EQ(authored.astronomy.mode, AstronomyMode::Astronomical);
    EXPECT_FALSE(authored.time.paused);
    EXPECT_TRUE(authored.sun.enabled && authored.moon.enabled);
    EXPECT_TRUE(authored.weather.cloudEnabled);
    EXPECT_GT(authored.weather.windSpeed, 0.0f);
    EXPECT_TRUE(document.environmentSnapshot().evaluatedAstronomy.automatic);
    EXPECT_FALSE(document.dirty());
}

TEST(WorldEnvironment, SponzaShowcaseLoadsCourtyardClouds)
{
    metallic::scene::SceneDocument document;
    const auto path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Sponza/SponzaTechnologyShowcase.metallic_scene.json";
    ASSERT_TRUE(document.load(path)) << document.lastLoadResult().error << " " << document.documentWarning();
    const auto& world = document.worldEnvironment();
    EXPECT_EQ(world.source, metallic::environment::EnvironmentSource::PhysicalAtmosphere);
    EXPECT_TRUE(world.sun.enabled && world.weather.cloudEnabled);
    const auto firstCamera = std::ranges::find_if(document.cameras(), [](const auto& camera) {
        return camera.visible && !camera.fallback;
    });
    ASSERT_NE(firstCamera, document.cameras().end());
    EXPECT_EQ(firstCamera->name, "Courtyard Cloud Shadows");
}

TEST(WorldEnvironment, LegacyDirectionalMigratesToSunAndPersistsCelestialOnly)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "legacy_celestial_migration";
    std::filesystem::create_directories(directory);
    const auto source = writeFullScene(directory);
    const auto sidecar = SceneDocument::sidecarPathForSource(source);
    const nlohmann::json legacyLight{{"name", "Legacy Sun"}, {"type", "directional"},
        {"intensity", 5.0}, {"intensityUnit", "ev100"}, {"color", {1.0, 0.8, 0.6}},
        {"direction", {0.0, -2.0, -1.0}}, {"enabled", true}};
    nlohmann::json legacy{{"version", 3}, {"source", source.filename().generic_string()}, {"sceneIndex", 0},
        {"nodes", nlohmann::json::array()}, {"world", {{"lighting", {{"lights", {legacyLight}}}}}}};
    writeTextFile(sidecar, legacy.dump(2));
    SceneDocument document;
    ASSERT_TRUE(document.load(source)) << document.documentWarning();
    EXPECT_NE(document.documentWarning().find("Migrated legacy directional"), std::string::npos);
    const auto sun = document.worldEnvironment().sun;
    EXPECT_TRUE(sun.enabled);
    EXPECT_FLOAT_EQ(sun.illuminance, 80.0f);
    expectVec3(sun.direction, float3(0.0f, -2.0f, -1.0f), "legacy emitted direction unchanged");
    expectVec3(sun.color, float3(1.0f, 0.8f, 0.6f), "legacy linear color unchanged");
    EXPECT_FALSE(document.worldEnvironment().moon.enabled);
    EXPECT_TRUE(std::ranges::all_of(document.lighting().lights,
        [](const auto& light) { return light.properties.type == "point" || light.properties.type == "spot"; }));
    auto world = document.worldEnvironment();
    world.moon.enabled = true;
    world.moon.illuminance = 0.25f;
    world.moon.direction = float3(0.5f, -1.0f, 0.2f);
    ASSERT_TRUE(document.setWorldEnvironment(world));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json saved;
    { std::ifstream stream(sidecar); stream >> saved; }
    ASSERT_TRUE(saved["world"]["environment"].contains("sun"));
    ASSERT_TRUE(saved["world"]["environment"].contains("moon"));
    EXPECT_FLOAT_EQ(saved["world"]["environment"]["sun"]["illuminance"].get<float>(), 80.0f);
    for (const auto& light : saved["world"]["lighting"]["lights"]) {
        EXPECT_NE(light["type"].get<std::string>(), "directional");
    }
    SceneDocument restored;
    ASSERT_TRUE(restored.load(sidecar)) << restored.documentWarning();
    EXPECT_EQ(restored.worldEnvironment(), world);
    EXPECT_EQ(restored.documentWarning().find("Migrated legacy directional"), std::string::npos);
    const auto identity = restored.resourceIdentity();
    legacy["world"]["lighting"]["lights"].push_back(legacyLight);
    writeTextFile(sidecar, legacy.dump(2));
    EXPECT_FALSE(restored.load(sidecar));
    EXPECT_EQ(restored.worldEnvironment(), world);
    EXPECT_EQ(restored.resourceIdentity(), identity);
    EXPECT_NE(restored.documentWarning().find("Multiple legacy directional"), std::string::npos);
    legacy["world"]["lighting"]["lights"].erase(1);
    legacy["world"]["environment"]["sun"] = saved["world"]["environment"]["sun"];
    writeTextFile(sidecar, legacy.dump(2));
    EXPECT_FALSE(restored.load(sidecar));
    EXPECT_EQ(restored.worldEnvironment(), world);
    EXPECT_NE(restored.documentWarning().find("conflicts"), std::string::npos);
}

TEST(SceneEditing, ImportedglTFLightsBecomeNativeVirtualLights)
{
    using namespace metallic::scene;
    const auto path = writeNativePunctualScene(prepareOutputDirectory() / "native_gltf_import");
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.lastLoadResult().error;
    EXPECT_FALSE(document.dirty());
    ASSERT_EQ(document.lights().size(), 4u);
    const LightingSettings imported = document.lighting();
    ASSERT_EQ(imported.lights.size(), 4u);
    const std::array<float3, 4> positions{float3(10, 20, 28), float3(10, 23, 30),
        float3(14, 20, 30), float3(10, 20, 32)};
    const std::array<const char*, 4> types{"point", "point", "spot", "point"};
    const std::array<double, 4> intensities{12.0, 100.0, 40.0, 100.0};
    const std::array<double, 4> ranges{0.0, 7.0, 9.0, 7.0};
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(imported, "main", node);
        ASSERT_NE(light, nullptr) << node;
        EXPECT_EQ(light->properties.type, types[node - 1]);
        EXPECT_EQ(light->properties.intensityUnit, LightUnit::Candela);
        EXPECT_DOUBLE_EQ(light->properties.intensity, intensities[node - 1]);
        EXPECT_DOUBLE_EQ(light->properties.range, ranges[node - 1]);
        EXPECT_TRUE(light->enabled);
        EXPECT_FALSE(light->name.empty());
        expectVec3(light->position, positions[node - 1], "imported world position");
        expectVec3(light->direction, float3(-1, 0, 0), "imported normalized emission direction");
        EXPECT_EQ(light->imported->object, document.objectForNode(node).entity());
        EXPECT_EQ(light->imported->sceneIdentity, document.resourceIdentity());
        expectVec3(light->imported->localPosition, float3(0.0f), "initial node-relative position");
    }
    const auto* spot = findImportedLight(imported, "main", 3);
    ASSERT_NE(spot, nullptr);
    EXPECT_DOUBLE_EQ(spot->properties.innerConeAngle, 0.1);
    EXPECT_DOUBLE_EQ(spot->properties.outerConeAngle, 0.6);
    expectVec3(spot->properties.color, float3(0.7f, 0.5f, 0.3f), "imported spot color");

    float4x4 root = document.nodes()[0].localMatrix;
    root.a03 += 5.0f;
    root.a13 += 7.0f;
    root.a23 += 9.0f;
    ASSERT_TRUE(document.setNodeLocalMatrix(0, root));
    LightingSettings moved = document.lighting();
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(moved, "main", node);
        ASSERT_NE(light, nullptr);
        expectVec3(light->position, positions[node - 1] + float3(5, 7, 9), "parent translation follows node");
        EXPECT_DOUBLE_EQ(light->properties.intensity, intensities[node - 1]);
        EXPECT_DOUBLE_EQ(light->properties.range, ranges[node - 1]);
    }
    root.a02 *= 2.0f;
    root.a11 *= 2.0f;
    root.a20 *= 2.0f;
    ASSERT_TRUE(document.setNodeLocalMatrix(0, root));
    moved = document.lighting();
    const auto* scaled = findImportedLight(moved, "main", 2);
    ASSERT_NE(scaled, nullptr);
    expectVec3(scaled->position, float3(15, 33, 39), "non-uniform scale changes node pose");
    EXPECT_DOUBLE_EQ(scaled->properties.intensity, 100.0);
    EXPECT_DOUBLE_EQ(scaled->properties.range, 7.0);
    expectVec3(scaled->direction, float3(-1, 0, 0), "scale does not change normalized emission");

    auto edited = document.lighting();
    auto native = std::ranges::find_if(edited.lights, [](const auto& light) {
        return light.imported && light.imported->sourceNodeIndex == 3;
    });
    ASSERT_NE(native, edited.lights.end());
    native->position = float3(21, 28, 33);
    native->direction = float3(0, 0, -1);
    native->properties.intensity = 27.0;
    native->properties.range = 17.0;
    ASSERT_TRUE(document.setLighting(edited));
    const auto sourceObject = document.objectForNode(3);
    const auto& sourceProperties = sourceObject.getComponent<LightComponent>().properties;
    EXPECT_DOUBLE_EQ(sourceProperties.intensity, 27.0);
    EXPECT_DOUBLE_EQ(sourceProperties.range, 17.0);
    auto editedSnapshot = document.lighting();
    const auto* editedSpot = findImportedLight(editedSnapshot, "main", 3);
    ASSERT_NE(editedSpot, nullptr);
    expectVec3(editedSpot->position, float3(21, 28, 33), "native world pose edit");
    expectVec3(editedSpot->direction, float3(0, 0, -1), "native direction edit");
    root.a03 += 3.0f;
    ASSERT_TRUE(document.setNodeLocalMatrix(0, root));
    editedSnapshot = document.lighting();
    editedSpot = findImportedLight(editedSnapshot, "main", 3);
    ASSERT_NE(editedSpot, nullptr);
    expectVec3(editedSpot->position, float3(24, 28, 33), "edited local offset follows later parent transform");
    expectVec3(editedSpot->direction, float3(0, 0, -1), "translation preserves edited emission direction");
}

TEST(SceneEditing, ImportedglTFLightsPersistDeletionAndTransactionalLoads)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "native_gltf_roundtrip";
    const auto path = writeNativePunctualScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.lastLoadResult().error;
    auto settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 4u);
    settings.exposureEV100 = 9.0f;
    for (auto& light : settings.lights) {
        if (light.imported->sourceNodeIndex == 2) {
            light.name = "Edited imported point";
            light.enabled = false;
            light.position = float3(15, 24, 31);
            light.properties.intensity = 225.0;
        }
    }
    PunctualLight manual;
    manual.name = "Hand-authored point";
    manual.properties.intensityUnit = LightUnit::Candela;
    manual.properties.intensity = 18.0;
    settings.lights.push_back(manual);
    ASSERT_TRUE(document.setLighting(settings));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json saved;
    {
        std::ifstream stream(document.documentPath(), std::ios::binary);
        ASSERT_TRUE(stream.good());
        stream >> saved;
    }
    EXPECT_EQ(saved.value("version", 0), 3);
    ASSERT_TRUE(saved["world"]["lighting"].contains("importedSources"));
    EXPECT_EQ(saved["world"]["lighting"]["importedSources"].size(), 4u);
    ASSERT_EQ(saved["world"]["lighting"]["lights"].size(), 5u);
    size_t boundCount = 0;
    for (const auto& light : saved["world"]["lighting"]["lights"]) {
        if (!light.contains("source")) { continue; }
        ++boundCount;
        const auto& source = light["source"];
        EXPECT_EQ(source.value("sourceId", ""), "main");
        EXPECT_GE(source.value("nodeIndex", -1), 1);
        EXPECT_LE(source.value("nodeIndex", -1), 4);
        ASSERT_EQ(source["localPosition"].size(), 3u);
        ASSERT_EQ(source["localDirection"].size(), 3u);
        EXPECT_FALSE(source.contains("object"));
        EXPECT_FALSE(source.contains("sceneIdentity"));
    }
    EXPECT_EQ(boundCount, 4u);

    SceneDocument restored;
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    for (uint32_t repeat = 0; repeat < 2; ++repeat) {
        auto snapshot = restored.lighting();
        ASSERT_EQ(snapshot.lights.size(), 5u);
        EXPECT_FLOAT_EQ(snapshot.exposureEV100, 9.0f);
        const auto* point = findImportedLight(snapshot, "main", 2);
        ASSERT_NE(point, nullptr);
        EXPECT_EQ(point->name, "Edited imported point");
        EXPECT_FALSE(point->enabled);
        EXPECT_DOUBLE_EQ(point->properties.intensity, 225.0);
        EXPECT_EQ(point->properties.intensityUnit, LightUnit::Candela);
        expectVec3(point->position, float3(15, 24, 31), "round-tripped imported world position");
        EXPECT_EQ(point->imported->sceneIdentity, restored.resourceIdentity());
        EXPECT_EQ(point->imported->object, restored.objectForNode(2).entity());
        ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    }
    ASSERT_TRUE(restored.setLighting({}));
    ASSERT_TRUE(restored.revert(message)) << message;
    EXPECT_EQ(restored.lighting().lights.size(), 5u);

    auto unsaved = restored.lighting();
    unsaved.exposureEV100 = 11.0f;
    ASSERT_TRUE(restored.setLighting(unsaved));
    const uint64_t identity = restored.resourceIdentity();
    const auto entity = restored.objectForNode(2).entity();
    EXPECT_FALSE(restored.load(directory / "missing.gltf"));
    EXPECT_TRUE(restored.dirty());
    EXPECT_EQ(restored.resourceIdentity(), identity);
    EXPECT_EQ(restored.objectForNode(2).entity(), entity);
    EXPECT_EQ(restored.lighting().lights.size(), 5u);
    EXPECT_FLOAT_EQ(restored.lighting().exposureEV100, 11.0f);
    bool cancelled = false;
    EXPECT_FALSE(restored.load(path, [&](const SceneLoadProgress& progress) {
        if (progress.phase == SceneLoadPhase::Finalizing) { cancelled = true; return false; }
        return true;
    }));
    EXPECT_TRUE(cancelled);
    EXPECT_TRUE(restored.dirty());
    EXPECT_EQ(restored.resourceIdentity(), identity);
    EXPECT_EQ(restored.objectForNode(2).entity(), entity);
    EXPECT_EQ(restored.lighting().lights.size(), 5u);
    EXPECT_FLOAT_EQ(restored.lighting().exposureEV100, 11.0f);

    auto remaining = restored.lighting();
    std::erase_if(remaining.lights, [](const auto& light) {
        return light.imported && light.imported->sourceNodeIndex == 1;
    });
    ASSERT_EQ(remaining.lights.size(), 4u);
    ASSERT_TRUE(restored.setLighting(remaining));
    ASSERT_TRUE(restored.save(message)) << message;
    ASSERT_TRUE(restored.load(document.documentPath())) << restored.documentWarning();
    EXPECT_EQ(restored.lighting().lights.size(), 4u);
    EXPECT_EQ(findImportedLight(restored.lighting(), "main", 1), nullptr);
    // Imported RenderLight metadata is still present, but cannot resurrect a
    // deleted native light when the document is opened again.
    EXPECT_EQ(restored.lights().size(), 4u);
    ASSERT_TRUE(restored.setLighting({}));
    ASSERT_TRUE(restored.save(message)) << message;
    ASSERT_TRUE(restored.load(path)) << restored.documentWarning();
    EXPECT_TRUE(restored.lighting().lights.empty());
    EXPECT_EQ(restored.lights().size(), 4u);
    restored.clear();
    EXPECT_TRUE(restored.lighting().lights.empty());
}

TEST(SceneEditing, ImportedglTFLightsUpgradeLegacyManualLighting)
{
    using namespace metallic::scene;
    const auto path = writeNativePunctualScene(prepareOutputDirectory() / "native_gltf_legacy");
    const auto sidecar = SceneDocument::sidecarPathForSource(path);
    const nlohmann::json legacy{
        {"version", 3}, {"source", path.filename().generic_string()}, {"sceneIndex", 0},
        {"nodes", nlohmann::json::array()},
        {"world", {{"lighting", {{"exposureEV100", 4.0}, {"lights", {
            {{"name", "Legacy manual"}, {"type", "point"}, {"intensity", 13.0},
                {"intensityUnit", "candela"}, {"position", {1.0, 2.0, 3.0}}}
        }}}}}}};
    writeTextFile(sidecar, legacy.dump(2));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    const auto imported = document.lighting();
    ASSERT_EQ(imported.lights.size(), 5u);
    EXPECT_EQ(std::ranges::count_if(imported.lights,
        [](const auto& light) { return light.imported.has_value(); }), 4);
    const auto manual = std::ranges::find_if(imported.lights,
        [](const auto& light) { return !light.imported.has_value(); });
    ASSERT_NE(manual, imported.lights.end());
    EXPECT_EQ(manual->name, "Legacy manual");
    EXPECT_DOUBLE_EQ(manual->properties.intensity, 13.0);
    EXPECT_FLOAT_EQ(document.lighting().exposureEV100, 4.0f);
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(sidecar)) << document.documentWarning();
    EXPECT_EQ(document.lighting().lights.size(), 5u);
}

TEST(SceneEditing, ImportedglTFLightsKeepCompositeSourceIdentities)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "native_gltf_composite";
    const auto path = writeNativePunctualScene(directory);
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    const auto documentPath = directory / "native_world.metallic_scene.json";
    float4x4 mount = float4x4::Identity();
    mount.a03 = 50.0f;
    nlohmann::json matrix = nlohmann::json::array();
    for (float component : mount.a) { matrix.push_back(component); }
    const nlohmann::json manifest{
        {"version", 4}, {"sources", {
            {{"id", "a"}, {"path", path.filename().generic_string()}, {"enabled", true}},
            {{"id", "b"}, {"path", path.filename().generic_string()}, {"mountMatrix", matrix}, {"enabled", true}}
        }}, {"nodes", nlohmann::json::array()}};
    writeTextFile(documentPath, manifest.dump(2));
    SceneDocument document;
    ASSERT_TRUE(document.load(documentPath)) << document.documentWarning();
    auto settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 8u);
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* a = findImportedLight(settings, "a", node);
        const auto* b = findImportedLight(settings, "b", node);
        ASSERT_NE(a, nullptr);
        ASSERT_NE(b, nullptr);
        EXPECT_NE(a->imported->object, b->imported->object);
        expectVec3(b->position, a->position + float3(50, 0, 0), "mounted same-path source light instance");
    }
    mount.a13 = 8.0f;
    ASSERT_TRUE(document.setSourceMountMatrix("b", mount));
    settings = document.lighting();
    const auto* pointA = findImportedLight(settings, "a", 2);
    const auto* pointB = findImportedLight(settings, "b", 2);
    ASSERT_NE(pointA, nullptr);
    ASSERT_NE(pointB, nullptr);
    expectVec3(pointB->position, pointA->position + float3(50, 8, 0), "source mount edit updates native snapshot");
    ASSERT_TRUE(document.setSourceEnabled("b", false));
    settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 8u);
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(settings, "b", node);
        ASSERT_NE(light, nullptr);
        EXPECT_TRUE(light->enabled) << "source visibility must not overwrite user-enabled state";
        const auto object = document.objectForSourceNode("b", node);
        ASSERT_TRUE(object);
        const auto& component = object.getComponent<LightComponent>();
        EXPECT_FALSE(document.lights()[static_cast<size_t>(component.renderLightIndex)].visible);
    }
    std::erase_if(settings.lights, [](const auto& light) {
        return light.imported && light.imported->sourceId == "a" && light.imported->sourceNodeIndex == 2;
    });
    ASSERT_TRUE(document.setLighting(settings));
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(documentPath)) << document.documentWarning();
    settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 7u);
    EXPECT_EQ(findImportedLight(settings, "a", 2), nullptr);
    ASSERT_NE(findImportedLight(settings, "b", 2), nullptr);
    EXPECT_TRUE(findImportedLight(settings, "b", 2)->enabled);
    ASSERT_TRUE(document.setSourceEnabled("b", true));
    EXPECT_EQ(document.lighting().lights.size(), 7u);
}

TEST(SceneEditing, ImportedglTFLightsRejectStaleSettingsAndAtomicEdits)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "native_gltf_stale_settings";
    const auto firstPath = writeNativePunctualScene(directory / "first");
    const auto secondPath = writeNativePunctualScene(directory / "second");
    std::filesystem::remove(SceneDocument::sidecarPathForSource(firstPath));
    std::filesystem::remove(SceneDocument::sidecarPathForSource(secondPath));
    SceneDocument document;
    ASSERT_TRUE(document.load(firstPath)) << document.documentWarning();
    auto stale = document.lighting();
    ASSERT_EQ(stale.lights.size(), 4u);
    const uint64_t firstIdentity = document.resourceIdentity();
    stale.exposureEV100 = 6.0f;
    stale.lights[0].properties.intensity = 300.0;
    ASSERT_TRUE(document.load(secondPath)) << document.documentWarning();
    ASSERT_NE(document.resourceIdentity(), firstIdentity);
    const auto original = document.lighting();
    const uint64_t contentRevision = document.contentRevision();
    EXPECT_FALSE(document.setLighting(stale));
    EXPECT_FALSE(document.dirty());
    EXPECT_EQ(document.contentRevision(), contentRevision);
    EXPECT_FLOAT_EQ(document.lighting().exposureEV100, original.exposureEV100);
    ASSERT_EQ(document.lighting().lights.size(), original.lights.size());
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(document.lighting(), "main", node);
        const auto* expected = findImportedLight(original, "main", node);
        ASSERT_NE(light, nullptr);
        ASSERT_NE(expected, nullptr);
        expectLightProperties(light->properties, expected->properties, "stale native edit rejected");
        EXPECT_EQ(light->imported->sceneIdentity, document.resourceIdentity());
        const auto object = document.objectForNode(node);
        expectLightProperties(object.getComponent<LightComponent>().properties,
            expected->properties, "stale source component edit rejected");
    }

    auto invalid = original;
    for (auto& light : invalid.lights) {
        if (light.imported->sourceNodeIndex == 1) { light.properties.intensity = 45.0; }
        if (light.imported->sourceNodeIndex == 2) { light.properties.outerConeAngle += 0.1; }
    }
    // A point cone is finite and passes generic photometry validation, but is
    // incompatible with the source component. No earlier valid edit may leak.
    ASSERT_TRUE(validLightingSettings(invalid));
    EXPECT_FALSE(document.setLighting(invalid));
    EXPECT_FALSE(document.dirty());
    EXPECT_EQ(document.contentRevision(), contentRevision);
    const auto after = document.lighting();
    for (int32_t node = 1; node <= 4; ++node) {
        const auto* light = findImportedLight(after, "main", node);
        const auto* expected = findImportedLight(original, "main", node);
        ASSERT_NE(light, nullptr);
        ASSERT_NE(expected, nullptr);
        expectLightProperties(light->properties, expected->properties, "atomic native properties unchanged");
        const auto object = document.objectForNode(node);
        expectLightProperties(object.getComponent<LightComponent>().properties,
            expected->properties, "atomic source component properties unchanged");
    }
}

TEST(SceneEditing, ImportedglTFLightsKeepOrphansEditable)
{
    using namespace metallic::scene;
    const auto path = writeNativePunctualScene(prepareOutputDirectory() / "native_gltf_orphan");
    std::filesystem::remove(SceneDocument::sidecarPathForSource(path));
    SceneDocument document;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    ASSERT_EQ(document.lighting().lights.size(), 4u);
    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json source;
    {
        std::ifstream stream(path, std::ios::binary);
        ASSERT_TRUE(stream.good());
        stream >> source;
    }
    // Remove only the final light node. Earlier source-node identities remain
    // stable, and the shared point definition still belongs to node 2.
    source["nodes"].erase(source["nodes"].size() - 1u);
    source["nodes"][0]["children"] = {1, 2, 3};
    writeTextFile(path, source.dump(2));
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    ASSERT_EQ(document.lights().size(), 3u);
    auto settings = document.lighting();
    ASSERT_EQ(settings.lights.size(), 4u);
    const auto* orphan = findImportedLight(settings, "main", 4);
    ASSERT_NE(orphan, nullptr);
    EXPECT_EQ(orphan->imported->sceneIdentity, 0u);
    EXPECT_EQ(orphan->imported->object, kNullSceneEntity);
    const float3 lastPosition = orphan->position;
    EXPECT_FALSE(document.documentWarning().empty());
    settings.exposureEV100 = 7.0f;
    for (auto& light : settings.lights) {
        if (light.imported->sourceNodeIndex == 2) { light.properties.intensity = 80.0; }
    }
    ASSERT_TRUE(document.setLighting(settings));
    auto edited = document.lighting();
    ASSERT_NE(findImportedLight(edited, "main", 4), nullptr);
    EXPECT_EQ(findImportedLight(edited, "main", 4)->imported->sceneIdentity, 0u);
    expectVec3(findImportedLight(edited, "main", 4)->position, lastPosition, "orphan keeps its last world pose");
    ASSERT_NE(findImportedLight(edited, "main", 2), nullptr);
    EXPECT_DOUBLE_EQ(findImportedLight(edited, "main", 2)->properties.intensity, 80.0);
    EXPECT_FLOAT_EQ(edited.exposureEV100, 7.0f);
    const auto object = document.objectForNode(2);
    EXPECT_DOUBLE_EQ(object.getComponent<LightComponent>().properties.intensity, 80.0);
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(path)) << document.documentWarning();
    EXPECT_EQ(document.lighting().lights.size(), 4u);
    EXPECT_FLOAT_EQ(document.lighting().exposureEV100, 7.0f);
    ASSERT_NE(findImportedLight(document.lighting(), "main", 4), nullptr);
    EXPECT_EQ(findImportedLight(document.lighting(), "main", 4)->imported->sceneIdentity, 0u);
}

TEST(SceneEditing, ComponentPropertyRoundTrip)
{
    testSceneDocumentPropertyRoundTrip(prepareOutputDirectory());
}

TEST(SceneEditing, CompositeDocumentRoundTrip)
{
    testCompositeSceneDocumentRoundTrip(prepareOutputDirectory());
}

TEST(SceneEditing, PrimitiveInstanceTransformRoundTrip)
{
    using namespace metallic::scene;
    const auto directory = prepareOutputDirectory() / "primitive_instance_offset";
    std::filesystem::create_directories(directory);
    const auto sourcePath = writeFullScene(directory);
    nlohmann::json source;
    {
        std::ifstream stream(sourcePath);
        ASSERT_TRUE(stream.good());
        stream >> source;
    }
    auto& primitives = source["meshes"][0]["primitives"];
    const auto sibling = primitives[0];
    primitives.push_back(sibling);
    writeTextFile(sourcePath, source.dump(2));

    const auto manifestPath = directory / "world.metallic_scene.json";
    writeTextFile(manifestPath, nlohmann::json{
        {"version", 4},
        {"sources", {{{"id", "main"}, {"path", "scene.gltf"}}}},
    }.dump(2));

    SceneDocument document;
    ASSERT_TRUE(document.load(manifestPath)) << document.lastLoadResult().error;
    ASSERT_EQ(document.renderNodes().size(), 2u);
    const auto owner = document.objectForSourceNode("main", 1);
    ASSERT_TRUE(owner);
    float4x4 ownerLocal = owner.getComponent<TransformComponent>().localMatrix;
    ownerLocal.a00 = 0.0f;
    ownerLocal.a10 = 2.0f;
    ownerLocal.a01 = -3.0f;
    ownerLocal.a11 = 0.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(owner.entity(), ownerLocal));

    const auto translation = [](const float4x4& matrix) {
        return float3(matrix.a03, matrix.a13, matrix.a23);
    };
    const uint64_t sceneRevision = document.transformRevision();
    const uint64_t siblingRevision = document.renderNodes()[1].transformRevision;
    const float3 targetPosition(8.0f, 6.0f, 3.0f);
    ASSERT_TRUE(document.setRenderNodeWorldPosition(0, targetPosition));
    ASSERT_GT(document.transformRevision(), sceneRevision);
    EXPECT_EQ(document.geometryTransformRevision(), document.transformRevision());
    EXPECT_EQ(document.renderNodes()[1].transformRevision, siblingRevision);
    expectVec3(document.renderNodes()[0].localOffset, float3(2.0f, -1.0f, 0.0f), "local offset");
    expectVec3(translation(document.renderNodes()[0].worldMatrix), targetPosition, "moved primitive");
    expectVec3(translation(document.renderNodes()[1].worldMatrix), float3(5.0f, 2.0f, 3.0f), "sibling");
    expectVec3(translation(owner.getComponent<TransformComponent>().worldMatrix),
        float3(5.0f, 2.0f, 3.0f), "owning node");
    expectVec3(document.bounds().max, float3(8.0f, 8.0f, 3.0f), "scene bounds");

    ownerLocal.a03 += 10.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(owner.entity(), ownerLocal));
    expectVec3(translation(document.renderNodes()[0].worldMatrix),
        float3(18.0f, 6.0f, 3.0f), "primitive follows the owning node");

    std::string message;
    ASSERT_TRUE(document.save(message)) << message;
    nlohmann::json sidecar;
    {
        std::ifstream stream(manifestPath);
        ASSERT_TRUE(stream.good());
        stream >> sidecar;
    }
    ASSERT_EQ(sidecar["nodes"].size(), 1u);
    ASSERT_EQ(sidecar["nodes"][0]["primitiveOffsets"].size(), 1u);
    EXPECT_FALSE(sidecar["nodes"][0].contains("primitiveTransforms"));
    ASSERT_TRUE(document.load(manifestPath)) << document.lastLoadResult().error;
    EXPECT_TRUE(document.documentWarning().empty()) << document.documentWarning();
    EXPECT_FALSE(document.dirty());
    ASSERT_EQ(document.renderNodes().size(), 2u);
    expectVec3(document.renderNodes()[0].localOffset, float3(2.0f, -1.0f, 0.0f), "legacy local offset");
    expectVec3(translation(document.renderNodes()[0].worldMatrix),
        float3(18.0f, 6.0f, 3.0f), "legacy primitive position");
    expectVec3(translation(document.renderNodes()[1].worldMatrix),
        float3(15.0f, 2.0f, 3.0f), "saved sibling position");

    const float4x4 siblingWorld = document.renderNodes()[1].worldMatrix;
    const uint64_t reloadedSiblingRevision = document.renderNodes()[1].transformRevision;
    float4x4 rotation;
    constexpr float angle = 0.5f;
    rotation.SetupByRotationX(angle);
    float4x4 scale;
    scale.SetupByScale(float3(2.0f, 0.5f, 3.0f));
    float4x4 worldTransform = rotation * scale;
    worldTransform.a03 = 18.0f;
    worldTransform.a13 = 6.0f;
    worldTransform.a23 = 3.0f;
    ASSERT_TRUE(document.setRenderNodeWorldTransform(0, worldTransform));
    EXPECT_TRUE(document.dirty());
    EXPECT_TRUE(matrixNearlyEqual(document.renderNodes()[0].worldMatrix, worldTransform, 0.00001f));
    EXPECT_TRUE(document.renderNodes()[1].worldMatrix == siblingWorld);
    EXPECT_EQ(document.renderNodes()[1].transformRevision, reloadedSiblingRevision);
    EXPECT_EQ(document.geometryTransformRevision(), document.transformRevision());
    expectVec3(document.bounds().max, float3(20.0f, 6.0f + 0.5f * std::cos(angle),
        3.0f + 0.5f * std::sin(angle)), "rotated and scaled scene bounds");

    const float4x4 localTransform = document.renderNodes()[0].localTransform;
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(manifestPath)) << document.lastLoadResult().error;
    EXPECT_TRUE(document.documentWarning().empty()) << document.documentWarning();
    EXPECT_FALSE(document.dirty());
    EXPECT_TRUE(document.renderNodes()[0].localTransform == localTransform);
    EXPECT_TRUE(matrixNearlyEqual(document.renderNodes()[0].worldMatrix, worldTransform, 0.00001f));
    EXPECT_TRUE(document.renderNodes()[1].localTransform == float4x4::Identity());

    const uint64_t revertedRevision = document.transformRevision();
    float4x4 rejected = float4x4::Identity();
    rejected.a22 = 0.0f;
    EXPECT_FALSE(document.setRenderNodeLocalTransform(0, rejected));
    rejected = worldTransform;
    rejected.a30 = 0.125f;
    EXPECT_FALSE(document.setRenderNodeWorldTransform(0, rejected));
    EXPECT_FALSE(document.setRenderNodeWorldTransform(0, document.renderNodes()[0].worldMatrix));
    EXPECT_EQ(document.transformRevision(), revertedRevision);
    EXPECT_FALSE(document.dirty());

    ASSERT_TRUE(document.setRenderNodeLocalOffset(0, float3(0.0f, 0.0f, 0.0f)));
    float4x4 localWithoutTranslation = localTransform;
    localWithoutTranslation.a03 = 0.0f;
    localWithoutTranslation.a13 = 0.0f;
    localWithoutTranslation.a23 = 0.0f;
    EXPECT_TRUE(document.renderNodes()[0].localTransform == localWithoutTranslation);
    ASSERT_TRUE(document.setRenderNodeLocalTransform(0, float4x4::Identity()));
    EXPECT_TRUE(document.dirty());
    ASSERT_TRUE(document.save(message)) << message;
    ASSERT_TRUE(document.load(manifestPath)) << document.lastLoadResult().error;
    ASSERT_EQ(document.renderNodes().size(), 2u);
    EXPECT_TRUE(matrixNearlyEqual(document.renderNodes()[0].worldMatrix, document.renderNodes()[1].worldMatrix));

    const auto reloadedOwner = document.objectForSourceNode("main", 1);
    ownerLocal.a10 = 0.0f;
    ASSERT_TRUE(document.setObjectLocalMatrix(reloadedOwner.entity(), ownerLocal));
    const uint64_t singularRevision = document.transformRevision();
    EXPECT_FALSE(document.setRenderNodeWorldPosition(0, targetPosition));
    EXPECT_FALSE(document.setRenderNodeWorldTransform(0, worldTransform));
    EXPECT_EQ(document.transformRevision(), singularRevision);
    expectVec3(document.renderNodes()[0].localOffset,
        float3(0.0f, 0.0f, 0.0f), "offset after rejected singular owner");
}

TEST(SceneEditing, CompositeDocumentValidation)
{
    testCompositeSceneDocumentValidation(prepareOutputDirectory());
}

TEST(SceneEditing, PickerBVH)
{
    testScenePickerBvh(prepareOutputDirectory());
}

TEST(SceneLoading, AsyncProgressAndCancellation)
{
    testAsyncSceneLoad(prepareOutputDirectory());
}

TEST(SceneLoading, FewLargePrimitivesPrepareMeshletLODGroupsConcurrently)
{
    using namespace metallic;
    const uint32_t hardwareBudget = std::max(1u, std::thread::hardware_concurrency() / 2u);
    uint32_t concurrentConfigurations = 0;
    struct PreparationObserver {
        std::mutex mutex;
        std::condition_variable ready;
        uint64_t executionId = 0;
        size_t preparations = 0;
        std::vector<uint64_t> workerThreads;
        bool timedOut = false;
    };
    for (const uint32_t primitiveCount : {1u, 2u}) {
        for (const uint32_t workers : {1u, 4u}) {
            // The first graph can belong to either primitive, so rendezvous
            // only if the hardware cap leaves two scratch lanes for each.
            const bool checkConcurrent = std::min(workers, hardwareBudget) >= 2u * primitiveCount;
            concurrentConfigurations += checkConcurrent;
            SCOPED_TRACE(::testing::Message() << "primitives=" << primitiveCount << " workers=" << workers
                << " rendezvous=" << checkConcurrent);
            const auto directory = prepareOutputDirectory() /
                ("async_meshlet_lod_" + std::to_string(primitiveCount) + "_" + std::to_string(workers));
            std::filesystem::create_directories(directory);
            const auto source = writeMeshletLodGridScene(directory, primitiveCount, false, 128);
            auto cache = source;
            cache += ".meshlets.bin";
            std::filesystem::remove(cache);

            // Build the reference outside the task runtime, then force the
            // loader to execute the same import rather than read its cache.
            ASSERT_EQ(task::tryGetTaskSystem(), nullptr);
            scene::SceneDocument reference;
            ASSERT_TRUE(reference.load(source)) << reference.lastLoadResult().error;
            ASSERT_EQ(reference.renderPrimitives().size(), primitiveCount);
            for (const auto& primitive : reference.renderPrimitives()) {
                ASSERT_GT(primitive.meshletLodLevels.size(), 1u);
                ASSERT_GT(primitive.meshletLodGroups.size(), 1u);
            }
            ASSERT_TRUE(std::filesystem::remove(cache));

            ASSERT_TRUE(task::initializeTaskSystem({.workerCount = workers}));
            struct ShutdownGuard { ~ShutdownGuard() { task::shutdownTaskSystem(); } } shutdownGuard;
            const auto observed = std::make_shared<PreparationObserver>();
            auto recorder = std::make_shared<ImageTaskRecorder>();
            recorder->onEvent = [observed, checkConcurrent](const task::TaskNodeEvent& event) {
                if (event.node.desc.name != "PrepareMeshletLODGroup" ||
                    event.node.state != task::TaskState::Running) { return; }
                std::unique_lock lock(observed->mutex);
                ++observed->preparations;
                if (!checkConcurrent) { return; }
                // One stage of one primitive must admit two preparations on
                // distinct workers. Parallelism across primitives is insufficient.
                if (!observed->executionId) { observed->executionId = event.executionId; }
                if (observed->executionId != event.executionId || observed->timedOut ||
                    observed->workerThreads.size() == 2) { return; }
                const auto thread = event.node.workerThreadId;
                if (std::find(observed->workerThreads.begin(), observed->workerThreads.end(), thread) ==
                    observed->workerThreads.end()) { observed->workerThreads.push_back(thread); }
                if (observed->workerThreads.size() == 2) {
                    observed->ready.notify_all();
                } else if (!observed->ready.wait_for(lock, std::chrono::seconds(5), [&] {
                    return observed->workerThreads.size() == 2 || observed->timedOut;
                })) {
                    // Watchdog for a serialization regression, not a speed assertion.
                    observed->timedOut = true;
                    observed->ready.notify_all();
                }
            };
            const auto subscription = task::taskSystem().subscribe(recorder);
            auto handle = scene::SceneLoader{}.request(source);
            ASSERT_TRUE(handle.valid());
            waitForSceneLoad(handle);
            ASSERT_EQ(handle.progress().status, scene::SceneLoadStatus::Succeeded) << handle.progress().error;
            EXPECT_EQ(recorder->waitForPayload().status, task::TaskGraphStatus::Succeeded);
            EXPECT_TRUE(task::taskSystem().unsubscribe(subscription));
            {
                std::lock_guard lock(observed->mutex);
                EXPECT_GT(observed->preparations, 1u);
                if (checkConcurrent) {
                    EXPECT_FALSE(observed->timedOut);
                    EXPECT_EQ(observed->workerThreads.size(), 2u);
                }
            }

            auto loaded = handle.takeResult();
            ASSERT_NE(loaded, nullptr);
            EXPECT_FALSE(loaded->hasDeferredMeshlets());
            EXPECT_FALSE(loaded->lastLoadResult().meshletCacheLoaded);
            EXPECT_TRUE(loaded->lastLoadResult().meshletCacheSaved);
            EXPECT_TRUE(std::filesystem::exists(cache));
            ASSERT_EQ(loaded->renderPrimitives().size(), reference.renderPrimitives().size());
            for (size_t index = 0; index < loaded->renderPrimitives().size(); ++index) {
                SCOPED_TRACE(::testing::Message() << "primitive=" << index);
                expectMeshletPrimitiveExact(loaded->renderPrimitives()[index], reference.renderPrimitives()[index]);
            }
        }
    }
    RecordProperty("ConcurrentConfigurations", concurrentConfigurations);
    if (!concurrentConfigurations) {
        GTEST_SKIP() << "Output equivalence checked; hardware worker budget does not permit a two-lane rendezvous";
    }
}

TEST(SceneLoading, CancelsDuringMeshletLODGroupWithoutPublishingSceneOrCache)
{
    using namespace metallic;
    const auto directory = prepareOutputDirectory() / "cancel_meshlet_lod_group";
    std::filesystem::create_directories(directory);
    const auto source = writeMeshletLodGridScene(directory, 1, false, 128);
    auto cache = source;
    cache += ".meshlets.bin";
    std::filesystem::remove(cache);

    ASSERT_TRUE(task::initializeTaskSystem({.workerCount = 4}));
    struct ShutdownGuard { ~ShutdownGuard() { task::shutdownTaskSystem(); } } shutdownGuard;
    std::promise<scene::SceneLoadHandle> handlePromise;
    const auto handleFuture = handlePromise.get_future().share();
    auto attempted = std::make_shared<std::atomic_bool>(false);
    auto accepted = std::make_shared<std::atomic_bool>(false);
    auto recorder = std::make_shared<ImageTaskRecorder>();
    recorder->onEvent = [handleFuture, attempted, accepted](const task::TaskNodeEvent& event) {
        if (event.node.desc.name != "PrepareMeshletLODGroup" || event.node.state != task::TaskState::Running ||
            attempted->exchange(true)) { return; }
        if (handleFuture.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
            auto handle = handleFuture.get();
            accepted->store(handle.cancel());
        }
    };
    task::taskSystem().subscribe(recorder);
    auto handle = scene::SceneLoader{}.request(source);
    handlePromise.set_value(handle);
    ASSERT_TRUE(handle.valid());
    waitForSceneLoad(handle);
    // A cancelled handle reports terminal status before the stage has drained.
    task::shutdownTaskSystem();
    EXPECT_TRUE(attempted->load());
    EXPECT_TRUE(accepted->load());
    EXPECT_EQ(handle.progress().status, scene::SceneLoadStatus::Cancelled);
    EXPECT_EQ(handle.takeResult(), nullptr);
    EXPECT_FALSE(std::filesystem::exists(cache));
}

TEST(SceneLoading, StreamedOpenValidatesCookAndSkipsResidentPayloads)
{
    using namespace metallic;
    const auto initialized = task::initializeTaskSystem({.workerCount = 2});
    ASSERT_TRUE(initialized.has_value());
    struct ShutdownGuard { ~ShutdownGuard() { task::shutdownTaskSystem(); } } shutdownGuard;
    const auto directory = prepareOutputDirectory() / "streamed_open";
    std::filesystem::create_directories(directory);
    const auto source = writeMeshoptCompressedScene(directory);
    // A missing external texture must remain a descriptor, not enter STB decode.
    {
        std::ifstream input(source);
        auto json = nlohmann::json::parse(input);
        input.close();
        json["images"] = {{{"uri", "not-resident.ktx2"}, {"mimeType", "image/png"}}};
        json["textures"] = {{{"source", 0}}};
        std::ofstream output(source); output << json.dump();
    }
    const auto cache = directory / "cooked.meshstream.bin";
    scene::SceneLoader loader;
    const auto missingCache = directory / "missing.meshstream.bin";
    auto missing = loader.request(source, {.streamAssetPath = missingCache});
    waitForSceneLoad(missing);
    EXPECT_EQ(missing.progress().status, scene::SceneLoadStatus::Failed);
    // Missing caches fall back to the CPU cook input importer. This compressed
    // fixture has no CPU fallback and must report the actual import limitation.
    EXPECT_NE(missing.progress().error.find("cooked geometry cache"), std::string::npos);
    EXPECT_NE(missing.progress().error.find(missingCache.string()), std::string::npos);
    EXPECT_NE(missing.progress().error.find(source.string()), std::string::npos);
    EXPECT_NE(missing.progress().error.find("EXT_meshopt_compression"), std::string::npos);
    EXPECT_EQ(missing.progress().error.find("'uri' is missing"), std::string::npos);
    EXPECT_EQ(missing.takeResult(), nullptr);

    std::string reason;
    ASSERT_TRUE(scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = cache}, reason)) << reason;
    auto handle = loader.request(source, {.streamAssetPath = cache});
    waitForSceneLoad(handle);
    ASSERT_EQ(handle.progress().status, scene::SceneLoadStatus::Succeeded) << handle.progress().error;
    auto loaded = handle.takeResult();
    ASSERT_NE(loaded, nullptr);
    EXPECT_TRUE(loaded->hasStreamGeometry());
    EXPECT_FALSE(loaded->hasDeferredMeshlets());
    EXPECT_EQ(loaded->sourcePath(), std::filesystem::weakly_canonical(source));
    ASSERT_EQ(loaded->renderPrimitives().size(), 1u);
    EXPECT_TRUE(loaded->renderPrimitives()[0].positions.empty());
    EXPECT_TRUE(loaded->renderPrimitives()[0].indices.empty());
    ASSERT_EQ(loaded->images().size(), 1u);
    EXPECT_FALSE(loaded->images()[0].decodeAttempted);
    EXPECT_TRUE(loaded->images()[0].encodedData.empty());
    EXPECT_TRUE(loaded->images()[0].decodedMips.empty());
    ASSERT_TRUE(loaded->save(reason)) << reason;
    ASSERT_TRUE(loaded->revert(reason)) << reason;
    EXPECT_TRUE(loaded->hasStreamGeometry());

    const auto document = directory / "alternate_lighting.metallic_scene.json";
    const nlohmann::json documentJson = {{"version", 3}, {"source", source.filename().string()},
        {"sceneIndex", loaded->sceneIndex()}};
    writeTextFile(document, documentJson.dump());
    auto documentHandle = loader.request(document, {.streamAssetPath = cache});
    waitForSceneLoad(documentHandle);
    ASSERT_EQ(documentHandle.progress().status, scene::SceneLoadStatus::Succeeded) << documentHandle.progress().error;
    const auto loadedDocument = documentHandle.takeResult();
    ASSERT_NE(loadedDocument, nullptr);
    EXPECT_EQ(loadedDocument->documentPath(), std::filesystem::weakly_canonical(document));
    EXPECT_EQ(loadedDocument->sourcePath(), loaded->sourcePath());
    EXPECT_TRUE(loadedDocument->hasStreamGeometry());

    const auto binary = directory / "meshopt_compressed.bin";
    std::filesystem::last_write_time(binary, std::filesystem::last_write_time(binary) + std::chrono::seconds(2));
    auto stale = loader.request(source, {.streamAssetPath = cache});
    waitForSceneLoad(stale);
    EXPECT_EQ(stale.progress().status, scene::SceneLoadStatus::Failed);
    EXPECT_NE(stale.progress().error.find(cache.string()), std::string::npos);
    EXPECT_NE(stale.progress().error.find("dependencies changed"), std::string::npos);
    EXPECT_NE(stale.progress().error.find("EXT_meshopt_compression"), std::string::npos);
    EXPECT_EQ(stale.takeResult(), nullptr);
    EXPECT_TRUE(loaded->valid());
    EXPECT_EQ(loaded->renderNodes().size(), 1u);

    auto resident = loader.request(source);
    waitForSceneLoad(resident);
    EXPECT_EQ(resident.progress().status, scene::SceneLoadStatus::Failed);
    EXPECT_NE(resident.progress().error.find("EXT_meshopt_compression in resident import"), std::string::npos);
    EXPECT_EQ(resident.progress().error.find("cooked geometry cache"), std::string::npos);

    // Ordinary source geometry remains usable when its cache is absent/stale.
    // Once a required external buffer disappears, reject the source instead of
    // using an obsolete cache or publishing a partial scene.
    const auto cookSource = writeFallbackScene(directory);
    const auto cookCache = directory / "fallback.meshstream.bin";
    auto uncached = loader.request(cookSource, {.streamAssetPath = directory / "missing-fallback.meshstream.bin"});
    waitForSceneLoad(uncached);
    ASSERT_EQ(uncached.progress().status, scene::SceneLoadStatus::Succeeded) << uncached.progress().error;
    EXPECT_TRUE(uncached.progress().error.empty());
    auto cookInput = uncached.takeResult();
    ASSERT_NE(cookInput, nullptr);
    ASSERT_FALSE(cookInput->renderPrimitives().front().positions.empty());
    ASSERT_TRUE(scene::buildMeshletStreamAsset({.scene = cookInput.get(), .sourcePath = cookSource,
        .outputPath = cookCache}, reason)) << reason;

    const auto giDocument = directory / "baked_gi.metallic_scene.json";
    const nlohmann::json bakePaths = {{"distanceFieldPaths", {"terrain.meshdf"}}, {"meshCardPaths", {"terrain.meshcards"}}};
    const nlohmann::json giDocumentJson = {{"version", 3}, {"source", cookSource.filename().string()},
        {"sceneIndex", cookInput->sceneIndex()}, {"world", {{"realtimeGI", bakePaths}}}};
    writeTextFile(giDocument, giDocumentJson.dump());
    auto giHandle = loader.request(giDocument, {.streamAssetPath = cookCache});
    waitForSceneLoad(giHandle);
    ASSERT_EQ(giHandle.progress().status, scene::SceneLoadStatus::Succeeded) << giHandle.progress().error;
    const auto giScene = giHandle.takeResult();
    ASSERT_NE(giScene, nullptr);
    EXPECT_TRUE(giScene->realtimeGI());
    EXPECT_FALSE(giScene->hasStreamGeometry());
    ASSERT_FALSE(giScene->renderPrimitives().empty());
    EXPECT_FALSE(giScene->renderPrimitives().front().positions.empty());

    ASSERT_TRUE(std::filesystem::remove(directory / "fallback.bin"));
    auto missingDependency = loader.request(cookSource, {.streamAssetPath = cookCache});
    waitForSceneLoad(missingDependency);
    EXPECT_EQ(missingDependency.progress().status, scene::SceneLoadStatus::Failed);
    EXPECT_FALSE(missingDependency.progress().error.empty());
    EXPECT_NE(missingDependency.progress().error.find("fallback.bin"), std::string::npos);
    EXPECT_EQ(missingDependency.takeResult(), nullptr);
    EXPECT_TRUE(cookInput->valid());
}

TEST(SceneLoading, ZorahFullOpenReportsMissingCook)
{
    if (!std::getenv("METALLIC_TEST_ZORAH_FULL")) { GTEST_SKIP() << "Set METALLIC_TEST_ZORAH_FULL=1 for the local asset"; }
    using namespace metallic;
    const auto initialized = task::initializeTaskSystem({.workerCount = 2});
    ASSERT_TRUE(initialized.has_value());
    struct ShutdownGuard { ~ShutdownGuard() { task::shutdownTaskSystem(); } } shutdownGuard;
    const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/ZorahFull/zorah_textured_public.v1.gltf";
    scene::SceneLoader loader;
    auto handle = loader.request(source, {.streamAssetPath = prepareOutputDirectory() / "missing-full.meshstream.bin"});
    waitForSceneLoad(handle);
    EXPECT_EQ(handle.progress().status, scene::SceneLoadStatus::Failed);
    EXPECT_NE(handle.progress().error.find("cooked geometry cache"), std::string::npos);
    EXPECT_NE(handle.progress().error.find(source.string()), std::string::npos);
    EXPECT_EQ(handle.progress().error.find("'uri' is missing"), std::string::npos);
    std::printf("[ZorahFullOpen] %s\n", handle.progress().error.c_str());
    EXPECT_EQ(handle.takeResult(), nullptr);
    scene::Scene resident;
    EXPECT_FALSE(resident.load(source));
    EXPECT_NE(resident.lastLoadResult().error.find("EXT_meshopt_compression in resident import"), std::string::npos);
}

TEST(SceneLoading, ImageStageLimitsAndMipContents)
{
    using namespace metallic;
    const std::vector<std::array<uint32_t, 2>> dimensions{
        {4, 4}, {5, 1}, {1, 5}, {1, 1}, {2, 2}, {16, 4}, {4, 16}, {8, 8},
    };
    const auto path = writeImagePipelineScene(prepareOutputDirectory() / "image_pipeline", dimensions);
    struct Configuration {
        uint32_t workers;
        scene::SceneLoadOptions options;
    };
    const std::array configurations{
        Configuration{1, {.decodeConcurrency = 8, .maxDecodedBytesInFlight = 1, .mipConcurrency = 8}},
        Configuration{4, {.decodeConcurrency = 2, .maxDecodedBytesInFlight = 0, .mipConcurrency = 1}},
        Configuration{4, {.decodeConcurrency = 1, .maxDecodedBytesInFlight = 400, .mipConcurrency = 3}},
        Configuration{4, {.decodeConcurrency = 8, .maxDecodedBytesInFlight = 128, .mipConcurrency = 8}},
        Configuration{4, {}},
    };
    for (const auto& configuration : configurations) {
        SCOPED_TRACE(::testing::Message() << "workers=" << configuration.workers
            << " budget=" << configuration.options.maxDecodedBytesInFlight);
        const auto initialization = task::initializeTaskSystem({.workerCount = configuration.workers});
        ASSERT_TRUE(initialization.has_value()) << initialization.error().message;
        struct ShutdownGuard {
            ~ShutdownGuard() { task::shutdownTaskSystem(); }
        } shutdownGuard;
        auto recorder = std::make_shared<ImageTaskRecorder>();
        // Force differently sized jobs to finish out of order, exercising reuse
        // of memory reservations while other images are still in flight.
        recorder->onEvent = [](const task::TaskNodeEvent& event) {
            if (event.node.state == task::TaskState::Running && event.node.desc.name == "DecodeImage" &&
                event.node.desc.userTag % 3 == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        };
        const auto token = task::taskSystem().subscribe(recorder);
        scene::SceneLoader loader;
        auto handle = loader.request(path, configuration.options);
        waitForSceneLoad(handle);
        ASSERT_EQ(handle.progress().status, scene::SceneLoadStatus::Succeeded);
        auto loaded = handle.takeResult();
        ASSERT_NE(loaded, nullptr);
        ASSERT_EQ(loaded->images().size(), dimensions.size());
        for (size_t index = 0; index < dimensions.size(); ++index) {
            const auto& image = loaded->images()[index];
            EXPECT_TRUE(image.decodeAttempted);
            EXPECT_TRUE(image.decodeWarning.empty()) << image.decodeWarning;
            auto [width, height] = dimensions[index];
            size_t expectedLevels = 1;
            while (width > 1 || height > 1) {
                width = std::max(width / 2u, 1u);
                height = std::max(height / 2u, 1u);
                ++expectedLevels;
            }
            ASSERT_EQ(image.decodedMips.size(), expectedLevels);
            EXPECT_EQ(image.decodedMips.front().width, dimensions[index][0]);
            EXPECT_EQ(image.decodedMips.front().height, dimensions[index][1]);
            EXPECT_EQ(image.decodedMips.back().width, 1u);
            EXPECT_EQ(image.decodedMips.back().height, 1u);
        }
        EXPECT_EQ(loaded->images()[0].decodedMips[1].pixels,
            (std::vector<uint8_t>{4, 8, 64, 255, 20, 8, 64, 255, 4, 40, 64, 255, 20, 40, 64, 255}));
        EXPECT_EQ(loaded->images()[0].decodedMips.back().pixels, (std::vector<uint8_t>{12, 24, 64, 255}));
        EXPECT_EQ(loaded->images()[1].decodedMips.back().pixels, (std::vector<uint8_t>{12, 0, 64, 255}));
        EXPECT_EQ(loaded->images()[2].decodedMips.back().pixels, (std::vector<uint8_t>{0, 24, 64, 255}));

        const auto snapshot = recorder->waitForPayload();
        EXPECT_TRUE(task::taskSystem().unsubscribe(token));
        struct Change {
            task::TaskClock::time_point time;
            int decode = 0;
            int mips = 0;
            int64_t bytes = 0;
        };
        std::vector<Change> changes;
        std::vector<const task::TaskNodeSnapshot*> decodes(dimensions.size());
        std::vector<const task::TaskNodeSnapshot*> mips(dimensions.size());
        const uint64_t limit = configuration.options.maxDecodedBytesInFlight;
        for (const auto& node : snapshot.nodes) {
            if (node.desc.name != "DecodeImage" && node.desc.name != "BuildImageMips") {
                continue;
            }
            EXPECT_EQ(node.state, task::TaskState::Succeeded);
            const size_t index = node.desc.userTag;
            ASSERT_LT(index, dimensions.size());
            const uint64_t estimate = uint64_t{8} * dimensions[index][0] * dimensions[index][1];
            const int64_t reserved = static_cast<int64_t>(limit == 0 ? 0 : std::min(estimate, limit));
            if (node.desc.name == "DecodeImage") {
                EXPECT_EQ(decodes[index], nullptr);
                decodes[index] = &node;
                changes.push_back({node.startTime, 1, 0, reserved});
                changes.push_back({node.finishTime, -1, 0, 0});
            } else {
                EXPECT_EQ(mips[index], nullptr);
                mips[index] = &node;
                changes.push_back({node.startTime, 0, 1, 0});
                changes.push_back({node.finishTime, 0, -1, -reserved});
            }
        }
        for (size_t index = 0; index < dimensions.size(); ++index) {
            ASSERT_NE(decodes[index], nullptr);
            ASSERT_NE(mips[index], nullptr);
            EXPECT_LE(decodes[index]->finishTime, mips[index]->startTime);
        }
        std::sort(changes.begin(), changes.end(), [](const Change& left, const Change& right) {
            return left.time != right.time ? left.time < right.time
                : left.decode + left.mips < right.decode + right.mips;
        });
        int activeDecodes = 0;
        int activeMips = 0;
        int64_t bytesInFlight = 0;
        const auto concurrencyLimit = [&configuration](uint32_t requested) {
            return requested != 0 ? std::min(requested, configuration.workers)
                : std::min(8u, std::max(configuration.workers - 1u, 1u));
        };
        for (const auto& change : changes) {
            activeDecodes += change.decode;
            activeMips += change.mips;
            bytesInFlight += change.bytes;
            EXPECT_GE(activeDecodes, 0);
            EXPECT_GE(activeMips, 0);
            EXPECT_GE(bytesInFlight, 0);
            EXPECT_LE(activeDecodes, concurrencyLimit(configuration.options.decodeConcurrency));
            EXPECT_LE(activeMips, concurrencyLimit(configuration.options.mipConcurrency));
            EXPECT_LE(bytesInFlight, limit);
        }
        EXPECT_EQ(activeDecodes, 0);
        EXPECT_EQ(activeMips, 0);
        EXPECT_EQ(bytesInFlight, 0);
    }
}

TEST(SceneLoading, CancelsBetweenImageDecodeAndMips)
{
    using namespace metallic;
    const auto path = writeImagePipelineScene(prepareOutputDirectory() / "cancel_image_mips", {{16, 16}, {8, 8}});
    const auto initialization = task::initializeTaskSystem({.workerCount = 1});
    ASSERT_TRUE(initialization.has_value()) << initialization.error().message;
    struct ShutdownGuard {
        ~ShutdownGuard() { task::shutdownTaskSystem(); }
    } shutdownGuard;
    std::promise<scene::SceneLoadHandle> handlePromise;
    const auto handleFuture = handlePromise.get_future().share();
    auto cancelAccepted = std::make_shared<std::atomic_bool>(false);
    auto recorder = std::make_shared<ImageTaskRecorder>();
    recorder->onEvent = [handleFuture, cancelAccepted](const task::TaskNodeEvent& event) {
        if (event.node.desc.name == "DecodeImage" && event.node.desc.userTag == 0 &&
            event.node.state == task::TaskState::Succeeded) {
            if (handleFuture.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
                auto handle = handleFuture.get();
                cancelAccepted->store(handle.cancel());
            }
        }
    };
    const auto token = task::taskSystem().subscribe(recorder);
    scene::SceneLoader loader;
    auto handle = loader.request(path, {.maxDecodedBytesInFlight = 1});
    const std::weak_ptr<task::TaskSystem> systemLifetime = task::detail::tryAcquireTaskSystem();
    handlePromise.set_value(handle);
    waitForSceneLoad(handle);
    const auto snapshot = recorder->waitForPayload();
    EXPECT_TRUE(task::taskSystem().unsubscribe(token));
    EXPECT_TRUE(cancelAccepted->load());
    EXPECT_EQ(handle.progress().status, scene::SceneLoadStatus::Cancelled);
    EXPECT_EQ(handle.takeResult(), nullptr);
    size_t mipTasks = 0;
    for (const auto& node : snapshot.nodes) {
        if (node.desc.name == "BuildImageMips") {
            ++mipTasks;
            EXPECT_EQ(node.startTime, task::TaskClock::time_point{});
        }
    }
    EXPECT_EQ(mipTasks, 2u);
    task::shutdownTaskSystem();
    // The cancelled handle may remain alive in the editor, but skipped image
    // callbacks must not form a state/run cycle that retains their payloads.
    EXPECT_TRUE(systemLifetime.expired());
}

TEST(SceneLoading, SuperSponzaImagesSmoke)
{
    if (std::getenv("METALLIC_TEST_SUPER_SPONZA_IMAGES") == nullptr) {
        GTEST_SKIP() << "Set METALLIC_TEST_SUPER_SPONZA_IMAGES=1 to decode the 6 GiB image fixture";
    }
    const auto path = std::filesystem::path(PROJECT_SOURCE_DIR) /
        "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf";
    if (!std::filesystem::exists(path)) {
        GTEST_SKIP() << "Super Sponza glTF fixture is not available";
    }
    const auto initialization = metallic::task::initializeTaskSystem();
    ASSERT_TRUE(initialization.has_value()) << initialization.error().message;
    struct ShutdownGuard {
        ~ShutdownGuard() { metallic::task::shutdownTaskSystem(); }
    } shutdownGuard;
    metallic::scene::SceneLoader loader;
    auto handle = loader.request(path);
    waitForSceneLoad(handle);
    EXPECT_EQ(handle.progress().status, metallic::scene::SceneLoadStatus::Succeeded);
    const auto loaded = handle.takeResult();
    ASSERT_NE(loaded, nullptr);
    ASSERT_EQ(loaded->images().size(), 72u);
    for (const auto& image : loaded->images()) {
        EXPECT_TRUE(image.decodeWarning.empty()) << image.name << ": " << image.decodeWarning;
        ASSERT_EQ(image.decodedMips.size(), 13u) << image.name;
        EXPECT_EQ(image.decodedMips.front().width, 4096u);
        EXPECT_EQ(image.decodedMips.front().height, 4096u);
        EXPECT_EQ(image.decodedMips.back().pixels.size(), 4u);
    }
}

TEST(SceneLoading, DefersExternalImagesAndPreservesEmbeddedImages)
{
    const auto directory = prepareOutputDirectory() / "deferred_images";
    std::filesystem::create_directories(directory);
    const auto path = writeFullScene(directory);
    // A one-pixel RGBA PNG with color (32, 64, 128, 255).
    constexpr std::array<uint8_t, 70> kImageBytes{
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
        0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00,
        0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x50, 0x70, 0x68, 0xf8,
        0x0f, 0x00, 0x03, 0x44, 0x01, 0xe0, 0x32, 0xaa, 0xbf, 0x84, 0x00, 0x00,
        0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    };
    const std::string imageData(reinterpret_cast<const char*>(kImageBytes.data()), kImageBytes.size());
    writeTextFile(directory / "external.png", imageData);
    writeTextFile(directory / "embedded.bin", imageData);
    nlohmann::json source;
    {
        std::ifstream file(path, std::ios::binary);
        file >> source;
    }
    source["buffers"].push_back({{"uri", "embedded.bin"}, {"byteLength", kImageBytes.size()}});
    source["bufferViews"].push_back({{"buffer", 1}, {"byteOffset", 0}, {"byteLength", kImageBytes.size()}});
    source["images"] = {
        {{"uri", "external.png"}},
        {{"bufferView", 2}, {"mimeType", "image/png"}},
        {{"uri", "missing.png"}},
    };
    writeTextFile(path, source.dump(2));

    // Observe real file reads in the runtime's tinygltf implementation, including
    // a valid external image that would otherwise be eagerly read and discarded.
    std::vector<std::string> filesRead;
    tinygltf::TinyGLTF importer;
    importer.SetImagesAsIs(true);
    std::string error;
    std::string warning;
    ASSERT_TRUE(importer.SetFsCallbacks(tinygltf::FsCallbacks{
        .FileExists = tinygltf::FileExists,
        .ExpandFilePath = tinygltf::ExpandFilePath,
        .ReadWholeFile = [&](std::vector<unsigned char>* bytes, std::string* message,
                            const std::string& filename, void* userData) {
            filesRead.push_back(std::filesystem::path(filename).filename().string());
            return tinygltf::ReadWholeFile(bytes, message, filename, userData);
        },
        .WriteWholeFile = tinygltf::WriteWholeFile,
        .GetFileSizeInBytes = tinygltf::GetFileSizeInBytes,
        .user_data = nullptr,
    }, &error)) << error;
    tinygltf::Model model;
    ASSERT_TRUE(importer.LoadASCIIFromFile(&model, &error, &warning, path.string())) << error;
    EXPECT_EQ(filesRead, (std::vector<std::string>{"scene.gltf", "scene.bin", "embedded.bin"}));
    EXPECT_TRUE(warning.empty()) << warning;
    ASSERT_EQ(model.images.size(), 3u);
    EXPECT_EQ(model.images[0].uri, "external.png");
    EXPECT_TRUE(model.images[0].image.empty());
    EXPECT_EQ(model.images[1].image, (std::vector<uint8_t>(kImageBytes.begin(), kImageBytes.end())));
    EXPECT_EQ(model.images[2].uri, "missing.png");

    metallic::scene::Scene scene;
    ASSERT_TRUE(scene.load(path)) << scene.lastLoadResult().error;
    ASSERT_EQ(scene.images().size(), 3u);
    EXPECT_TRUE(scene.images()[0].encodedData.empty());
    EXPECT_EQ(scene.images()[1].encodedData, model.images[1].image);

    const auto initialization = metallic::task::initializeTaskSystem({.workerCount = 2});
    ASSERT_TRUE(initialization.has_value()) << initialization.error().message;
    struct ShutdownGuard {
        ~ShutdownGuard() { metallic::task::shutdownTaskSystem(); }
    } shutdownGuard;
    metallic::scene::SceneLoader loader;
    auto handle = loader.request(path);
    waitForSceneLoad(handle);
    EXPECT_EQ(handle.progress().status, metallic::scene::SceneLoadStatus::Succeeded);
    const auto loaded = handle.takeResult();
    ASSERT_NE(loaded, nullptr);
    ASSERT_EQ(loaded->images().size(), 3u);
    for (size_t imageIndex : {0u, 1u}) {
        const auto& image = loaded->images()[imageIndex];
        EXPECT_TRUE(image.decodeAttempted);
        EXPECT_TRUE(image.decodeWarning.empty()) << image.decodeWarning;
        ASSERT_EQ(image.decodedMips.size(), 1u);
        EXPECT_EQ(image.decodedMips[0].width, 1u);
        EXPECT_EQ(image.decodedMips[0].height, 1u);
        EXPECT_EQ(image.decodedMips[0].pixels, (std::vector<uint8_t>{32, 64, 128, 255}));
    }
    const auto& missingImage = loaded->images()[2];
    EXPECT_TRUE(missingImage.decodeAttempted);
    EXPECT_TRUE(missingImage.decodedMips.empty());
    EXPECT_FALSE(missingImage.decodeWarning.empty());
}
