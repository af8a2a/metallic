#pragma once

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
#include <chrono>
#include <cmath>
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
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace metallic::scene_tests_detail {

bool resizeSparseFile(const std::filesystem::path& path, uint64_t size);
void expect(bool condition, const std::string& message);
bool nearlyEqual(float lhs, float rhs, float epsilon = 0.0001f);
void expectVec3(const float3& actual, const float3& expected, const std::string& label);
void expectVec4(const float4& actual, const float4& expected, const std::string& label);
void expectCameraProperties(
    const metallic::scene::CameraProperties& actual,
    const metallic::scene::CameraProperties& expected,
    const std::string& label);
void expectLightProperties(
    const metallic::scene::LightProperties& actual,
    const metallic::scene::LightProperties& expected,
    const std::string& label);
void expectCameraSnapshot(
    const metallic::scene::RenderCamera& actual,
    const metallic::scene::CameraProperties& expected,
    const std::string& label);
void expectLightSnapshot(
    const metallic::scene::RenderLight& actual,
    const metallic::scene::LightProperties& expected,
    const std::string& label);
void expectTextureInfo(
    const metallic::scene::RenderTextureInfo& actual,
    int32_t expectedTextureIndex,
    int32_t expectedTexCoord,
    const std::array<float, 6>& expectedUvTransform,
    const std::string& label);
void writeTextFile(const std::filesystem::path& path, const std::string& text);
void writeRgbTestImage(const std::filesystem::path& path, const std::array<uint8_t, 3>& color);
void writeSceneBinary(const std::filesystem::path& path);
void writeGeneratedTangentSceneBinary(const std::filesystem::path& path);
std::filesystem::path writeMeshoptCompressedScene(
    const std::filesystem::path& directory,
    size_t positionCompressionStride = sizeof(uint16_t) * 4u,
    uint32_t meshCount = 1u);
std::filesystem::path writeMeshletLodGridScene(
    const std::filesystem::path& directory,
    uint32_t meshCount = 1,
    bool percentEncodedBufferUri = false,
    uint32_t gridCells = 32);
void writeUint32(std::ofstream& file, uint32_t value);
std::filesystem::path prepareOutputDirectory();
std::filesystem::path writeFullScene(const std::filesystem::path& directory);
std::filesystem::path writeEditablePropertiesScene(const std::filesystem::path& directory);
std::filesystem::path writeNativePunctualScene(const std::filesystem::path& directory);
const metallic::scene::PunctualLight* findImportedLight(
    const metallic::scene::LightingSettings& settings,
    std::string_view sourceId,
    int32_t nodeIndex);
std::filesystem::path writeGeneratedTangentScene(const std::filesystem::path& directory);
std::filesystem::path writeJsonGlbScene(const std::filesystem::path& directory, std::string json);
std::filesystem::path writeFallbackScene(const std::filesystem::path& directory);
std::filesystem::path writeUnsupportedRequiredExtensionScene(
    const std::filesystem::path& directory,
    const std::string& extension);
std::filesystem::path writeMaterialFeatureScene(const std::filesystem::path& directory);
std::filesystem::path writeUsdFeatureScene(const std::filesystem::path& directory);
void expectMeshletPrimitiveExact(
    const metallic::scene::RenderPrimitive& actual,
    const metallic::scene::RenderPrimitive& expected);

} // namespace metallic::scene_tests_detail
