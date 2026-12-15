#include "SceneTestsInternal.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#undef DeviceCapabilities
#include <winioctl.h>
#endif

namespace metallic::scene_tests_detail {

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
bool nearlyEqual(float lhs, float rhs, float epsilon)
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
    size_t positionCompressionStride,
    uint32_t meshCount)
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
    uint32_t meshCount,
    bool percentEncodedBufferUri,
    uint32_t gridCells)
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


} // namespace metallic::scene_tests_detail

namespace {
namespace scene_main_tests {
using namespace metallic::scene_tests_detail;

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


} // namespace scene_main_tests
} // namespace

#if defined(METALLIC_HAS_RTXCR_GEOMETRY) && METALLIC_HAS_RTXCR_GEOMETRY
TEST(SceneImport, RTXCRClairePonytailDots)
{
    using namespace metallic::scene_tests_detail;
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
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testFullSceneImport(prepareOutputDirectory());
}

TEST(SceneImport, USDFeatures)
{
    using namespace metallic::scene_tests_detail;
#if !METALLIC_HAS_OPENUSD
    GTEST_SKIP() << "USD import is disabled in this build";
#endif
    scene_main_tests::testUsdFeatureScene(prepareOutputDirectory());
}

#if !METALLIC_HAS_OPENUSD
TEST(SceneImport, DisabledUSDReportsHowToEnableImport)
{
    using namespace metallic::scene_tests_detail;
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
    using namespace metallic::scene_tests_detail;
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
    using namespace metallic::scene_tests_detail;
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
    using namespace metallic::scene_tests_detail;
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
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testCompositeSceneImport(prepareOutputDirectory());
}

TEST(SceneComposition, UsesOneFallbackCameraAndHonorsInitialDisabledSources)
{
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testCompositeFallbackCamera(prepareOutputDirectory());
}

TEST(SceneImport, RejectsInvalidHierarchy)
{
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testInvalidSceneHierarchy(prepareOutputDirectory());
}


TEST(SceneImport, Materials)
{
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testMaterialImport(prepareOutputDirectory());
}

TEST(SceneImport, ABeautifulGameMaterials)
{
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testABeautifulGameMaterialImport();
}

TEST(SceneImport, ABeautifulGameNormalData)
{
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testABeautifulGameNormalData();
}

TEST(SceneImport, GeneratedTangentHandedness)
{
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testGeneratedTangentHandedness(prepareOutputDirectory());
}

TEST(SceneImport, Glb)
{
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testGlbImport(prepareOutputDirectory());
}

TEST(SceneImport, FallbackCamera)
{
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testFallbackCamera(prepareOutputDirectory());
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
    using namespace metallic::scene_tests_detail;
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
    using namespace metallic::scene_tests_detail;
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
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testUnsupportedRequiredExtension(prepareOutputDirectory());
}


TEST(SceneLoading, AsyncProgressAndCancellation)
{
    using namespace metallic::scene_tests_detail;
    scene_main_tests::testAsyncSceneLoad(prepareOutputDirectory());
}

TEST(SceneLoading, FewLargePrimitivesPrepareMeshletLODGroupsConcurrently)
{
    using namespace metallic::scene_tests_detail;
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
            auto recorder = std::make_shared<scene_main_tests::ImageTaskRecorder>();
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
            scene_main_tests::waitForSceneLoad(handle);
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
    using namespace metallic::scene_tests_detail;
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
    auto recorder = std::make_shared<scene_main_tests::ImageTaskRecorder>();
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
    scene_main_tests::waitForSceneLoad(handle);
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
    using namespace metallic::scene_tests_detail;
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
    scene_main_tests::waitForSceneLoad(missing);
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
    scene_main_tests::waitForSceneLoad(handle);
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
    scene_main_tests::waitForSceneLoad(documentHandle);
    ASSERT_EQ(documentHandle.progress().status, scene::SceneLoadStatus::Succeeded) << documentHandle.progress().error;
    const auto loadedDocument = documentHandle.takeResult();
    ASSERT_NE(loadedDocument, nullptr);
    EXPECT_EQ(loadedDocument->documentPath(), std::filesystem::weakly_canonical(document));
    EXPECT_EQ(loadedDocument->sourcePath(), loaded->sourcePath());
    EXPECT_TRUE(loadedDocument->hasStreamGeometry());

    const auto binary = directory / "meshopt_compressed.bin";
    std::filesystem::last_write_time(binary, std::filesystem::last_write_time(binary) + std::chrono::seconds(2));
    auto stale = loader.request(source, {.streamAssetPath = cache});
    scene_main_tests::waitForSceneLoad(stale);
    EXPECT_EQ(stale.progress().status, scene::SceneLoadStatus::Failed);
    EXPECT_NE(stale.progress().error.find(cache.string()), std::string::npos);
    EXPECT_NE(stale.progress().error.find("dependencies changed"), std::string::npos);
    EXPECT_NE(stale.progress().error.find("EXT_meshopt_compression"), std::string::npos);
    EXPECT_EQ(stale.takeResult(), nullptr);
    EXPECT_TRUE(loaded->valid());
    EXPECT_EQ(loaded->renderNodes().size(), 1u);

    auto resident = loader.request(source);
    scene_main_tests::waitForSceneLoad(resident);
    EXPECT_EQ(resident.progress().status, scene::SceneLoadStatus::Failed);
    EXPECT_NE(resident.progress().error.find("EXT_meshopt_compression in resident import"), std::string::npos);
    EXPECT_EQ(resident.progress().error.find("cooked geometry cache"), std::string::npos);

    // Ordinary source geometry remains usable when its cache is absent/stale.
    // Once a required external buffer disappears, reject the source instead of
    // using an obsolete cache or publishing a partial scene.
    const auto cookSource = writeFallbackScene(directory);
    const auto cookCache = directory / "fallback.meshstream.bin";
    auto uncached = loader.request(cookSource, {.streamAssetPath = directory / "missing-fallback.meshstream.bin"});
    scene_main_tests::waitForSceneLoad(uncached);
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
    scene_main_tests::waitForSceneLoad(giHandle);
    ASSERT_EQ(giHandle.progress().status, scene::SceneLoadStatus::Succeeded) << giHandle.progress().error;
    const auto giScene = giHandle.takeResult();
    ASSERT_NE(giScene, nullptr);
    EXPECT_TRUE(giScene->realtimeGI());
    EXPECT_FALSE(giScene->hasStreamGeometry());
    ASSERT_FALSE(giScene->renderPrimitives().empty());
    EXPECT_FALSE(giScene->renderPrimitives().front().positions.empty());

    ASSERT_TRUE(std::filesystem::remove(directory / "fallback.bin"));
    auto missingDependency = loader.request(cookSource, {.streamAssetPath = cookCache});
    scene_main_tests::waitForSceneLoad(missingDependency);
    EXPECT_EQ(missingDependency.progress().status, scene::SceneLoadStatus::Failed);
    EXPECT_FALSE(missingDependency.progress().error.empty());
    EXPECT_NE(missingDependency.progress().error.find("fallback.bin"), std::string::npos);
    EXPECT_EQ(missingDependency.takeResult(), nullptr);
    EXPECT_TRUE(cookInput->valid());
}

TEST(SceneLoading, ZorahFullOpenReportsMissingCook)
{
    using namespace metallic::scene_tests_detail;
    if (!std::getenv("METALLIC_TEST_ZORAH_FULL")) { GTEST_SKIP() << "Set METALLIC_TEST_ZORAH_FULL=1 for the local asset"; }
    using namespace metallic;
    const auto initialized = task::initializeTaskSystem({.workerCount = 2});
    ASSERT_TRUE(initialized.has_value());
    struct ShutdownGuard { ~ShutdownGuard() { task::shutdownTaskSystem(); } } shutdownGuard;
    const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/ZorahFull/zorah_textured_public.v1.gltf";
    scene::SceneLoader loader;
    auto handle = loader.request(source, {.streamAssetPath = prepareOutputDirectory() / "missing-full.meshstream.bin"});
    scene_main_tests::waitForSceneLoad(handle);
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
    using namespace metallic::scene_tests_detail;
    using namespace metallic;
    const std::vector<std::array<uint32_t, 2>> dimensions{
        {4, 4}, {5, 1}, {1, 5}, {1, 1}, {2, 2}, {16, 4}, {4, 16}, {8, 8},
    };
    const auto path = scene_main_tests::writeImagePipelineScene(prepareOutputDirectory() / "image_pipeline", dimensions);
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
        auto recorder = std::make_shared<scene_main_tests::ImageTaskRecorder>();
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
        scene_main_tests::waitForSceneLoad(handle);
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
    using namespace metallic::scene_tests_detail;
    using namespace metallic;
    const auto path = scene_main_tests::writeImagePipelineScene(prepareOutputDirectory() / "cancel_image_mips", {{16, 16}, {8, 8}});
    const auto initialization = task::initializeTaskSystem({.workerCount = 1});
    ASSERT_TRUE(initialization.has_value()) << initialization.error().message;
    struct ShutdownGuard {
        ~ShutdownGuard() { task::shutdownTaskSystem(); }
    } shutdownGuard;
    std::promise<scene::SceneLoadHandle> handlePromise;
    const auto handleFuture = handlePromise.get_future().share();
    auto cancelAccepted = std::make_shared<std::atomic_bool>(false);
    auto recorder = std::make_shared<scene_main_tests::ImageTaskRecorder>();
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
    scene_main_tests::waitForSceneLoad(handle);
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
    using namespace metallic::scene_tests_detail;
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
    scene_main_tests::waitForSceneLoad(handle);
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
    using namespace metallic::scene_tests_detail;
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
    scene_main_tests::waitForSceneLoad(handle);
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
