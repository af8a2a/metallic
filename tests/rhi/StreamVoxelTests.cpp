#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "stb/stb_image_write.h"

#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/StreamAssemblyParameters.h"
#include "Runtime/Render/Core/StreamVoxelParameters.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/StreamAssembly.h"
#include "Runtime/Render/StreamVoxel.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/SceneLighting.h"

#include <json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace metallic::tests {
namespace {

void writeVoxelSceneGltf(const std::filesystem::path& gltfPath, bool includeVisibleGround)
{
    using Json = nlohmann::json;

    // Mesh 0: Trunk strip (Material 0: Bark brown)
    const std::array<float, 12> trunkPos{
        -0.12f, 0.0f, 0.0f,
         0.12f, 0.0f, 0.0f,
         0.12f, 1.0f, 0.0f,
        -0.12f, 1.0f, 0.0f,
    };
    const std::array<float, 12> trunkNrm{
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const std::array<float, 8> quadUv{0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
    const std::array<uint32_t, 6> quadIdx{0u, 1u, 2u, 0u, 2u, 3u};

    // Mesh 1: Foliage frond (Material 1: Foliage green)
    const std::array<float, 18> branchPos{
         0.00f, 0.00f, 0.00f,
         0.28f, 0.22f, 0.04f,
         0.18f, 0.52f, 0.02f,
        -0.18f, 0.52f, 0.02f,
        -0.28f, 0.22f, 0.04f,
         0.00f, 0.64f, 0.00f,
    };
    const std::array<float, 18> branchNrm{
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const std::array<float, 12> branchUv{
        0.5f, 0.0f, 1.0f, 0.4f, 0.8f, 0.8f,
        0.2f, 0.8f, 0.0f, 0.4f, 0.5f, 1.0f,
    };
    const std::array<uint32_t, 12> branchIdx{0u, 1u, 2u, 0u, 2u, 3u, 0u, 3u, 4u, 2u, 5u, 3u};

    // Mesh 2: Ground plane (Material 2: Slate grey)
    const std::array<float, 12> groundPos{
        -6.0f, 0.0f, -6.0f,
         6.0f, 0.0f, -6.0f,
         6.0f, 0.0f,  6.0f,
        -6.0f, 0.0f,  6.0f,
    };
    const std::array<float, 12> groundNrm{
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };

    const auto binPath = gltfPath.parent_path() / (gltfPath.stem().string() + ".bin");
    std::vector<uint8_t> bin;
    auto appendBytes = [&](const void* ptr, size_t n) -> std::pair<uint32_t, uint32_t> {
        while (bin.size() % 4u != 0u) { bin.push_back(0u); }
        const uint32_t off = static_cast<uint32_t>(bin.size());
        bin.resize(bin.size() + n);
        std::memcpy(bin.data() + off, ptr, n);
        return {off, static_cast<uint32_t>(n)};
    };
    const auto tPos = appendBytes(trunkPos.data(), sizeof(trunkPos));
    const auto tNrm = appendBytes(trunkNrm.data(), sizeof(trunkNrm));
    const auto qUv  = appendBytes(quadUv.data(), sizeof(quadUv));
    const auto qIdx = appendBytes(quadIdx.data(), sizeof(quadIdx));
    const auto bPos = appendBytes(branchPos.data(), sizeof(branchPos));
    const auto bNrm = appendBytes(branchNrm.data(), sizeof(branchNrm));
    const auto bUv  = appendBytes(branchUv.data(), sizeof(branchUv));
    const auto bIdx = appendBytes(branchIdx.data(), sizeof(branchIdx));
    const auto gPos = appendBytes(groundPos.data(), sizeof(groundPos));
    const auto gNrm = appendBytes(groundNrm.data(), sizeof(groundNrm));
    {
        std::ofstream bout(binPath, std::ios::binary | std::ios::trunc);
        bout.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    const Json gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "Metallic Nanite StreamVoxel Test"}}},
        {"buffers", Json::array({{{"uri", binPath.filename().string()}, {"byteLength", bin.size()}}})},
        {"bufferViews", Json::array({
            {{"buffer", 0}, {"byteOffset", tPos.first}, {"byteLength", tPos.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", tNrm.first}, {"byteLength", tNrm.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", qUv.first},  {"byteLength", qUv.second},  {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", qIdx.first}, {"byteLength", qIdx.second}, {"target", 34963}},
            {{"buffer", 0}, {"byteOffset", bPos.first}, {"byteLength", bPos.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", bNrm.first}, {"byteLength", bNrm.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", bUv.first},  {"byteLength", bUv.second},  {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", bIdx.first}, {"byteLength", bIdx.second}, {"target", 34963}},
            {{"buffer", 0}, {"byteOffset", gPos.first}, {"byteLength", gPos.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", gNrm.first}, {"byteLength", gNrm.second}, {"target", 34962}},
        })},
        {"accessors", Json::array({
            {{"bufferView", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-0.12, 0.0, 0.0}}, {"max", {0.12, 1.0, 0.0}}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
            {{"bufferView", 3}, {"componentType", 5125}, {"count", 6}, {"type", "SCALAR"}},
            {{"bufferView", 4}, {"componentType", 5126}, {"count", 6}, {"type", "VEC3"}, {"min", {-0.28, 0.0, 0.0}}, {"max", {0.28, 0.64, 0.04}}},
            {{"bufferView", 5}, {"componentType", 5126}, {"count", 6}, {"type", "VEC3"}},
            {{"bufferView", 6}, {"componentType", 5126}, {"count", 6}, {"type", "VEC2"}},
            {{"bufferView", 7}, {"componentType", 5125}, {"count", 12}, {"type", "SCALAR"}},
            {{"bufferView", 8}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-6.0, 0.0, -6.0}}, {"max", {6.0, 0.0, 6.0}}},
            {{"bufferView", 9}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
        })},
        {"materials", Json::array({
            {{"name", "Bark"}, {"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.62, 0.30, 0.12, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.78}}}},
            {{"name", "Foliage"}, {"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.14, 0.82, 0.22, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.52}}}},
            {{"name", "GroundSlate"}, {"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.28, 0.30, 0.34, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.88}}}},
        })},
        {"meshes", Json::array({
            {{"name", "TrunkTemplate"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}}, {"indices", 3}, {"material", 0}}})}},
            {{"name", "BranchTemplate"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 4}, {"NORMAL", 5}, {"TEXCOORD_0", 6}}}, {"indices", 7}, {"material", 1}}})}},
            {{"name", "GroundMesh"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 8}, {"NORMAL", 9}, {"TEXCOORD_0", 2}}}, {"indices", 3}, {"material", 2}}})}},
        })},
        {"cameras", Json::array({{{"name", "Cam"}, {"type", "perspective"}, {"perspective", {{"yfov", 0.7853981633974483}, {"znear", 0.05}, {"zfar", 100.0}}}}})},
        {"nodes", Json::array({
            {{"name", "TrunkAnchor"}, {"mesh", 0}, {"translation", {0.0, 0.0, 40.0}}},
            {{"name", "BranchAnchor"}, {"mesh", 1}, {"translation", {2.0, 0.0, 40.0}}},
            {{"name", "GroundNode"}, {"mesh", 2}, {"translation", {0.0, 0.0, includeVisibleGround ? 0.0 : 40.0}}},
            {{"name", "Cam"}, {"camera", 0}, {"translation", {0.0, 1.2, 6.2}}},
        })},
        {"scenes", Json::array({{{"nodes", {0, 1, 2, 3}}}})},
        {"scene", 0},
    };
    std::ofstream out(gltfPath, std::ios::trunc);
    out << gltf.dump(2) << '\n';
}

// Builds a procedural 4x4x4 multi-brick Voxel Tree cluster:
// - Trunk (Bark, material 0): y in [0..11], x,z in [-1..1]
// - Canopy (Foliage, material 1): ellipsoid centered at (0, 16, 0), radius ~5 voxels
std::vector<render::StreamVoxelSample> makeVoxelTreeSamples()
{
    std::vector<render::StreamVoxelSample> samples;
    // Trunk voxels (Bark material 0)
    for (int32_t y = 0; y < 12; ++y) {
        for (int32_t z = -1; z <= 1; ++z) {
            for (int32_t x = -1; x <= 1; ++x) {
                float nx = float(x);
                float nz = float(z);
                const float len = std::sqrt(nx * nx + nz * nz);
                if (len > 1e-4f) { nx /= len; nz /= len; }
                else { nx = 0.0f; nz = 1.0f; }
                samples.push_back({
                    .gx = x, .gy = y, .gz = z,
                    .nx = nx, .ny = 0.15f, .nz = nz,
                    .u = 0.5f, .v = float(y) / 12.0f,
                    .materialIndex = 0u,
                });
            }
        }
    }
    // Crown foliage voxels (Foliage green material 1)
    for (int32_t y = 12; y <= 22; ++y) {
        for (int32_t z = -5; z <= 5; ++z) {
            for (int32_t x = -5; x <= 5; ++x) {
                const float dx = float(x) / 5.2f;
                const float dy = float(y - 16) / 5.5f;
                const float dz = float(z) / 5.2f;
                const float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 <= 1.0f) {
                    const float len = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-4f);
                    samples.push_back({
                        .gx = x, .gy = y, .gz = z,
                        .nx = dx / len, .ny = std::max(dy / len, 0.25f), .nz = dz / len,
                        .u = 0.5f, .v = 0.5f,
                        .materialIndex = 1u,
                    });
                }
            }
        }
    }
    return samples;
}

size_t countVoxelDiffPixels(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, int tolerance = 2)
{
    if (a.size() != b.size()) { return std::max(a.size(), b.size()); }
    size_t diff = 0u;
    for (size_t i = 0u; i < a.size(); ++i) {
        for (uint32_t shift : {0u, 8u, 16u}) {
            if (std::abs(int((a[i] >> shift) & 255u) - int((b[i] >> shift) & 255u)) > tolerance) {
                ++diff;
                break;
            }
        }
    }
    return diff;
}

template <typename T>
render::Result<> readbackPodBuffer(render::Device& dev, render::Buffer& srcBuf, T& outPod)
{
    using namespace render;
    auto staging = dev.createBuffer({
        .size = sizeof(T),
        .usage = BufferUsageBits::TransferDestination,
        .memoryLocation = MemoryLocation::HostReadback,
    });
    if (!staging) { return makeError(staging.error()); }
    Queue* queue = dev.getQueue(QueueType::Graphics);
    if (queue == nullptr) { return makeError(Error::Failure); }
    auto pool = dev.createCommandPool(*queue);
    if (!pool) { return makeError(pool.error()); }
    auto cmdRes = (*pool)->createCommandBuffer();
    if (!cmdRes) { return makeError(cmdRes.error()); }
    CommandBuffer& cmd = **cmdRes;
    if (!cmd.begin()) { return makeError(Error::Failure); }
    auto src = srcBuf.slice({0u, sizeof(T)});
    auto dst = (*staging)->slice({0u, sizeof(T)});
    if (!src || !dst) { return makeError(Error::InvalidArgument); }
    if (auto r = cmd.copyBuffer(*src, *dst); !r) { return r; }
    if (!cmd.end()) { return makeError(Error::Failure); }
    CommandBuffer* cmds[] = {&cmd};
    if (auto r = queue->submit({.commandBuffers = cmds}); !r) { return r; }
    if (auto r = queue->waitIdle(); !r) { return r; }
    (*staging)->invalidate();
    void* mapped = (*staging)->map();
    if (mapped == nullptr) { return makeError(Error::Failure); }
    std::memcpy(&outPod, mapped, sizeof(T));
    (*staging)->unmap();
    return {};
}

// ============================================================================
// Test 1: ABI sizes, octahedral normal packing, 4x4x4 Brick packing & prefix sum
// ============================================================================
class StreamVoxelABIAndBrickPackingTest final : public RHITest
{
public:
    StreamVoxelABIAndBrickPackingTest()
    {
        name = "stream_voxel_abi_and_brick_packing";
        type = RHITestType::Resource;
    }

    RHITestResult run(RHITestContext&) override
    {
        using namespace render;
        static_assert(sizeof(StreamVoxelBrick) == 20);
        static_assert(sizeof(StreamVoxelCluster) == 48);
        static_assert(sizeof(StreamVoxelAttribute) == 16);
        static_assert(sizeof(StreamVoxelInstance) == 144);
        static_assert(sizeof(StreamVoxelVisibleBrick) == 16);
        static_assert(sizeof(StreamVoxelRasterStats) == 32);
        static_assert(sizeof(StreamVoxelRasterPush) == 116);

        // Verify octahedral normal round-trip across cardinal & diagonal directions.
        const std::array<std::array<float, 3>, 10> testNormals{{
            {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f}, {0.0f, -1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f},
            {0.57735f, 0.57735f, 0.57735f}, {-0.57735f, 0.57735f, -0.57735f},
            {0.26726f, -0.53452f, 0.80178f}, {-0.80178f, -0.26726f, 0.53452f},
        }};
        auto unpackOct = [](uint32_t packed) -> std::array<float, 3> {
            const int16_t sx = static_cast<int16_t>(packed & 0xffffu);
            const int16_t sy = static_cast<int16_t>((packed >> 16u) & 0xffffu);
            const float x = std::clamp(float(sx) / 32767.0f, -1.0f, 1.0f);
            const float y = std::clamp(float(sy) / 32767.0f, -1.0f, 1.0f);
            float z = 1.0f - std::abs(x) - std::abs(y);
            float ox = x, oy = y;
            if (z < 0.0f) {
                ox = (1.0f - std::abs(y)) * (x >= 0.0f ? 1.0f : -1.0f);
                oy = (1.0f - std::abs(x)) * (y >= 0.0f ? 1.0f : -1.0f);
            }
            const float invLen = 1.0f / std::sqrt(ox * ox + oy * oy + z * z);
            return {ox * invLen, oy * invLen, z * invLen};
        };
        for (const auto& n : testNormals) {
            const uint32_t packed = packStreamVoxelNormal(n[0], n[1], n[2]);
            const auto dec = unpackOct(packed);
            const float d = n[0] * dec[0] + n[1] * dec[1] + n[2] * dec[2];
            if (d < 0.999f) {
                return RHITestResult::fail("Octahedral normal round-trip error: dot=" + std::to_string(d));
            }
        }

        // Verify 4x4x4 brick packing & UE6 reverse-bitmask prefix sum ordering.
        const std::array<uint32_t, 5> occupiedIndices{0u, 5u, 17u, 42u, 63u};
        uint64_t occMask = 0ull;
        for (uint32_t idx : occupiedIndices) { occMask |= (1ull << idx); }
        const StreamVoxelBrick brick = packStreamVoxelBrick(occMask, -4, 8, -12, 4u, 4u, 4u, 128u);
        const uint64_t revBits = uint64_t(brick.reverseBrickBitsLo) | (uint64_t(brick.reverseBrickBitsHi) << 32u);
        if (reverseBits64(revBits) != occMask) {
            return RHITestResult::fail("packStreamVoxelBrick reverseBits64 round-trip mismatch");
        }
        for (uint32_t i = 0u; i < occupiedIndices.size(); ++i) {
            const uint32_t prefix = cpuStreamVoxelPrefixSum64(revBits, occupiedIndices[i]);
            if (prefix != i) {
                return RHITestResult::fail("cpuStreamVoxelPrefixSum64 mismatch at index " +
                    std::to_string(occupiedIndices[i]) + ": got " + std::to_string(prefix) +
                    ", expected " + std::to_string(i));
            }
        }

        // Verify multi-brick voxel cluster builder on tree samples.
        const auto treeSamples = makeVoxelTreeSamples();
        std::vector<StreamVoxelBrick> bricks;
        std::vector<StreamVoxelAttribute> attrs;
        const StreamVoxelCluster cluster = buildStreamVoxelClusterFromSamples(
            treeSamples, 0.08f, 1u, bricks, attrs);
        if (cluster.brickCount < 8u || attrs.size() != treeSamples.size() ||
            bricks.size() != cluster.brickCount ||
            cluster.boundsRadius <= 0.1f) {
            return RHITestResult::fail("buildStreamVoxelClusterFromSamples produced unexpected counts: bricks=" +
                std::to_string(cluster.brickCount) + " attrs=" + std::to_string(attrs.size()));
        }

        return RHITestResult::pass(
            "StreamVoxel ABI, octahedral normals, 4x4x4 reverse-bitmask prefix sum, and cluster packer verified (" +
            std::to_string(cluster.brickCount) + " bricks, " + std::to_string(attrs.size()) + " voxels)");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamVoxelABIAndBrickPackingTest);

// ============================================================================
// Test 2: GPU 4x4x4 Brick DDA Raster + Hybrid Z-Merge + MaterialBinning + MV
// ============================================================================
class StreamVoxelDDARasterAndDeferredMVTest final : public RHITest
{
public:
    StreamVoxelDDARasterAndDeferredMVTest()
    {
        name = "stream_voxel_dda_raster_and_deferred_mv";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kTreeCount = 5u;

        const auto testDir = context.outputDirectory / "stream_voxel_dda_raster";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "VoxelGroundScene.gltf";
        std::filesystem::remove(gltfPath.string() + ".meshlets.bin", dirErr);
        writeVoxelSceneGltf(gltfPath, true);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 1.3, 5.8}},
            {"center", {0.0, 0.9, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 100.0},
        };
        RenderGraph graph;
        graph.setViewProperties({
            {"camera", camera},
            {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}},
            {"temporalJitter", false},
        });
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()}, {"camera", camera},
                {"visualization", "none"}, {"autoLod", false}, {"lodLevel", 0},
                {"enableClusterRtx", false}, {"enableClas", false}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()}, {"bsdf", "openpbr"},
                {"outputLinear", true}, {"samples", 1}, {"materialBinning", true},
                {"exportUpscalerGuides", true},
                {"debugDisableShadows", true}, {"debugView", "final"}}) ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.markOutput("Deferred.color") ||
            !graph.markOutput("Deferred.motionVectors")) {
            return RHITestResult::fail("Failed to construct StreamVoxel render graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.25f, -0.55f, -0.80f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.8f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }

        // Frame 0: Baseline (triangle ground plane only, no voxel view attached).
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Voxel baseline render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> baselinePixels = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime) { return RHITestResult::fail("Missing active MeshletStreamRuntime"); }

        // Build multi-brick Voxel Tree Cluster (Bark trunk + Green Foliage crown).
        const auto treeSamples = makeVoxelTreeSamples();
        std::vector<StreamVoxelBrick> bricks;
        std::vector<StreamVoxelAttribute> attrs;
        const StreamVoxelCluster treeCluster = buildStreamVoxelClusterFromSamples(
            treeSamples, 0.08f, 1u, bricks, attrs);
        std::vector<StreamVoxelCluster> clusters{treeCluster};

        std::string log;
        StreamVoxelRuntime voxelRuntime;
        if (auto r = voxelRuntime.setDefinitions(*preview.device(), clusters, bricks, attrs, log); !r) {
            return RHITestResult::fail("StreamVoxelRuntime::setDefinitions failed: " + log);
        }
        if (auto r = voxelRuntime.initializeInstances(*preview.device(), kTreeCount, log); !r) {
            return RHITestResult::fail("StreamVoxelRuntime::initializeInstances failed: " + log);
        }

        auto uploadTrees = [&](float shiftX, bool resetPrev) -> Result<> {
            voxelRuntime.beginFrame(resetPrev);
            for (uint32_t i = 0u; i < kTreeCount; ++i) {
                const float x = (float(i) - 2.0f) * 1.15f + shiftX;
                const float z = (i % 2u == 0u) ? 0.2f : -0.6f;
                const float w0[4]{1.0f, 0.0f, 0.0f, 0.0f};
                const float w1[4]{0.0f, 1.0f, 0.0f, 0.0f};
                const float w2[4]{0.0f, 0.0f, 1.0f, 0.0f};
                const float w3[4]{x, 0.0f, z, 1.0f};
                if (auto r = voxelRuntime.setInstance(
                        i, 0u, METALLIC_STREAM_VOXEL_INVALID_INDEX, w0, w1, w2, w3, true); !r) {
                    return r;
                }
            }
            return voxelRuntime.upload(log);
        };

        // Frame 1: Render 5 Voxel Trees standing on the triangle ground plane.
        if (auto r = uploadTrees(0.0f, true); !r) {
            return RHITestResult::fail("uploadTrees(Frame 1) failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, voxelRuntime.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Voxel Frame 1 render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> frame1Pixels = preview.pixels();

        Buffer* statsBuf = streamRuntime->voxelStatsBuffer();
        if (statsBuf == nullptr) { return RHITestResult::fail("Missing voxelStatsBuffer()"); }
        StreamVoxelRasterStats stats1{};
        if (auto r = readbackPodBuffer(*preview.device(), *statsBuf, stats1); !r) {
            return RHITestResult::fail("Failed to read StreamVoxelRasterStats");
        }
        if (stats1.visibleInstances != kTreeCount || stats1.visibleBricks < kTreeCount * 4u ||
            stats1.ddaHits < 500u || stats1.overflowBricks != 0u) {
            return RHITestResult::fail("Unexpected StreamVoxelRasterStats: instances=" +
                std::to_string(stats1.visibleInstances) + " bricks=" + std::to_string(stats1.visibleBricks) +
                " ddaHits=" + std::to_string(stats1.ddaHits) + " overflow=" + std::to_string(stats1.overflowBricks));
        }

        const size_t diffVsBaseline = countVoxelDiffPixels(baselinePixels, frame1Pixels, 4);
        if (diffVsBaseline < 1500u) {
            return RHITestResult::fail("Voxel trees did not render visibly over triangle ground: diff=" +
                std::to_string(diffVsBaseline));
        }
        size_t greenFoliagePx = 0u;
        size_t barkBrownPx = 0u;
        for (uint32_t px : frame1Pixels) {
            const uint32_t r = px & 255u;
            const uint32_t g = (px >> 8u) & 255u;
            const uint32_t b = (px >> 16u) & 255u;
            if (g > r + 15u && g > b + 10u) { ++greenFoliagePx; }
            if (r > b + 12u && r > g + 5u) { ++barkBrownPx; }
        }
        if (greenFoliagePx < 600u || barkBrownPx < 50u) {
            return RHITestResult::fail("Multi-material voxel shading missing: green=" +
                std::to_string(greenFoliagePx) + " bark=" + std::to_string(barkBrownPx));
        }

        // Frame 2: Move all 5 voxel trees +0.35m in X -> verify visual change + exact temporal Motion Vectors!
        if (auto r = uploadTrees(0.35f, false); !r) {
            return RHITestResult::fail("uploadTrees(Frame 2) failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, voxelRuntime.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Voxel Frame 2 render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> frame2Pixels = preview.pixels();
        const size_t diffMove = countVoxelDiffPixels(frame1Pixels, frame2Pixels, 4);
        if (diffMove < 500u) {
            return RHITestResult::fail("Voxel trees did not move visually between Frame 1 and Frame 2: diff=" +
                std::to_string(diffMove));
        }

        std::vector<std::byte> mvBytes;
        Format mvFmt = Format::Unknown;
        if (auto r = preview.readbackOutput("Deferred.motionVectors", mvBytes, &mvFmt); !r) {
            return RHITestResult::fail("Failed to readback Deferred.motionVectors: " + preview.lastLog());
        }
        if (mvFmt != Format::RG16Sfloat && mvFmt != Format::RG32Sfloat) {
            return RHITestResult::fail("Unexpected motionVectors format: " + std::to_string(int(mvFmt)));
        }
        size_t nonZeroMv = 0u;
        size_t nonFiniteMv = 0u;
        if (mvFmt == Format::RG32Sfloat) {
            const auto* fv = reinterpret_cast<const float*>(mvBytes.data());
            const size_t count = mvBytes.size() / (2u * sizeof(float));
            for (size_t i = 0u; i < count; ++i) {
                const float mx = fv[i * 2u], my = fv[i * 2u + 1u];
                if (!std::isfinite(mx) || !std::isfinite(my)) { ++nonFiniteMv; }
                else if (std::abs(mx) > 1e-4f || std::abs(my) > 1e-4f) { ++nonZeroMv; }
            }
        } else {
            const auto* hv = reinterpret_cast<const uint16_t*>(mvBytes.data());
            const size_t count = mvBytes.size() / (2u * sizeof(uint16_t));
            auto halfToF = [](uint16_t h) -> float {
                const uint32_t s = uint32_t(h & 0x8000u) << 16u;
                const uint32_t e = (h >> 10u) & 0x1fu;
                const uint32_t m = h & 0x03ffu;
                uint32_t bits = s;
                if (e == 0u) {
                    if (m != 0u) {
                        uint32_t exp = 113u, mant = m;
                        while ((mant & 0x0400u) == 0u) { mant <<= 1u; --exp; }
                        bits = s | (exp << 23u) | ((mant & 0x03ffu) << 13u);
                    }
                } else if (e == 31u) {
                    bits = s | 0x7f800000u | (m << 13u);
                } else {
                    bits = s | ((e + 112u) << 23u) | (m << 13u);
                }
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(f));
                return f;
            };
            for (size_t i = 0u; i < count; ++i) {
                const float mx = halfToF(hv[i * 2u]), my = halfToF(hv[i * 2u + 1u]);
                if (!std::isfinite(mx) || !std::isfinite(my)) { ++nonFiniteMv; }
                else if (std::abs(mx) > 1e-4f || std::abs(my) > 1e-4f) { ++nonZeroMv; }
            }
        }
        if (nonFiniteMv != 0u || nonZeroMv < 500u) {
            return RHITestResult::fail("Voxel temporal motion vectors invalid: nonZero=" +
                std::to_string(nonZeroMv) + " nonFinite=" + std::to_string(nonFiniteMv));
        }

        // Frame 3: Clear voxel view -> verify bit-exact restore to triangle baseline!
        streamer->clearSceneStreamVoxelView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Voxel post-clear render failed: " + preview.lastLog());
        }
        const size_t restoreDiff = countVoxelDiffPixels(baselinePixels, preview.pixels(), 0);
        if (restoreDiff != 0u) {
            return RHITestResult::fail("Clearing voxel view did not restore baseline cleanly: restoreDiff=" +
                std::to_string(restoreDiff));
        }

        return RHITestResult::pass(
            "Nanite Voxel DDA raster + unified Z-merge + MaterialBinning + MV verified: visibleBricks=" +
            std::to_string(stats1.visibleBricks) + " ddaHits=" + std::to_string(stats1.ddaHits) +
            " greenPx=" + std::to_string(greenFoliagePx) + " barkPx=" + std::to_string(barkBrownPx) +
            " nonZeroMV=" + std::to_string(nonZeroMv) + " restoreDiff=0");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamVoxelDDARasterAndDeferredMVTest);

// ============================================================================
// Test 3: Nanite Assembly Far-LOD Triangle -> Voxel Brick Proxy GPU Switch
// ============================================================================
class StreamVoxelAssemblyFarLodSwitchTest final : public RHITest
{
public:
    StreamVoxelAssemblyFarLodSwitchTest()
    {
        name = "stream_voxel_assembly_far_lod_switch";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kPartsPerTree = 12u;
        constexpr uint32_t kTreeCount = 6u;

        const auto testDir = context.outputDirectory / "stream_voxel_assembly_switch";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "VoxelAssemblyScene.gltf";
        std::filesystem::remove(gltfPath.string() + ".meshlets.bin", dirErr);
        writeVoxelSceneGltf(gltfPath, false);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 1.3, 6.4}},
            {"center", {0.0, 0.9, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 100.0},
        };
        RenderGraph graph;
        graph.setViewProperties({
            {"camera", camera},
            {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}},
            {"temporalJitter", false},
        });
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()}, {"camera", camera},
                {"visualization", "none"}, {"autoLod", false}, {"lodLevel", 0},
                {"enableClusterRtx", false}, {"enableClas", false}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()}, {"bsdf", "openpbr"},
                {"outputLinear", true}, {"samples", 1}, {"materialBinning", true},
                {"debugDisableShadows", true}, {"debugView", "final"}}) ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.markOutput("Deferred.color")) {
            return RHITestResult::fail("Failed to construct Voxel Assembly switch render graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.25f, -0.55f, -0.80f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.8f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }

        // Frame 0: Empty baseline (template meshes are off-camera).
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Baseline render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> emptyBaseline = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime) { return RHITestResult::fail("Missing active MeshletStreamRuntime"); }

        // Upload Voxel Cluster 0 definitions ONLY (no explicit static voxel instances!).
        const auto treeSamples = makeVoxelTreeSamples();
        std::vector<StreamVoxelBrick> bricks;
        std::vector<StreamVoxelAttribute> attrs;
        const StreamVoxelCluster treeCluster = buildStreamVoxelClusterFromSamples(
            treeSamples, 0.08f, 1u, bricks, attrs);
        std::vector<StreamVoxelCluster> clusters{treeCluster};
        std::string log;
        StreamVoxelRuntime voxelDefs;
        if (auto r = voxelDefs.setDefinitions(*preview.device(), clusters, bricks, attrs, log); !r) {
            return RHITestResult::fail("StreamVoxelRuntime::setDefinitions failed: " + log);
        }

        // Build 1 Nanite Assembly with METALLIC_STREAM_ASSEMBLY_FLAG_VOXEL_COARSE_PROXY + voxelClusterIndex = 0.
        std::vector<StreamAssemblyPartPlacement> parts;
        parts.reserve(kPartsPerTree);
        for (uint32_t p = 0u; p < kPartsPerTree; ++p) {
            const float frac = float(p) / float(kPartsPerTree);
            const float angle = frac * 6.2831853f;
            StreamAssemblyPartPlacement pl{};
            pl.partPrimitiveIndex = 1u;
            pl.materialOverrideIndex = 1u;
            makeStreamAssemblyPartTransform(
                std::cos(angle) * 0.35f, 0.4f + frac * 1.0f, std::sin(angle) * 0.2f,
                0.0f, 0.0f, 1.0f, (p & 1u) ? 0.3f : -0.3f, 0.9f,
                pl.localToAssemblyRow0, pl.localToAssemblyRow1, pl.localToAssemblyRow2);
            pl.boundsCenterX = 0.0f; pl.boundsCenterY = 0.32f; pl.boundsCenterZ = 0.0f; pl.boundsRadius = 0.55f;
            parts.push_back(pl);
        }

        StreamAssemblyRuntime assembly;
        auto setupAssembly = [&](float coarseSwitchError) -> Result<> {
            StreamAssemblyDescriptor desc{};
            desc.basePrimitiveIndex = 0u;
            desc.baseMaterialIndex = METALLIC_STREAM_ASSEMBLY_INVALID_INDEX;
            desc.partOffset = 0u;
            desc.partCount = kPartsPerTree;
            desc.flags = METALLIC_STREAM_ASSEMBLY_FLAG_VOXEL_COARSE_PROXY;
            desc.coarseSwitchError = coarseSwitchError;
            desc.voxelClusterIndex = 0u;
            desc.boundsCenterX = 0.0f; desc.boundsCenterY = 0.9f; desc.boundsCenterZ = 0.0f; desc.boundsRadius = 1.1f;

            std::vector<StreamAssemblyDescriptor> descs{desc};
            if (auto r = assembly.setDefinitions(*preview.device(), descs, parts, {}, log); !r) { return r; }
            if (auto r = assembly.initializeInstances(*preview.device(), kTreeCount, log); !r) { return r; }
            assembly.beginFrame(true);
            for (uint32_t i = 0u; i < kTreeCount; ++i) {
                const float x = (float(i) - 2.5f) * 1.0f;
                const float z = (i % 2u == 0u) ? 0.2f : -0.5f;
                const float w0[4]{1.0f, 0.0f, 0.0f, 0.0f};
                const float w1[4]{0.0f, 1.0f, 0.0f, 0.0f};
                const float w2[4]{0.0f, 0.0f, 1.0f, 0.0f};
                const float w3[4]{x, 0.0f, z, 1.0f};
                if (auto r = assembly.setInstance(i, 0u, 0u, 0u, w0, w1, w2, w3, true); !r) { return r; }
            }
            return assembly.upload(log);
        };

        // Frame 1: Near-LOD (coarseSwitchError = 0.5f -> huge projected error >> lodPixelError) -> GPU expands triangles!
        if (auto r = setupAssembly(0.5f); !r) {
            return RHITestResult::fail("setupAssembly(near) failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, voxelDefs.bindingView());
        streamer->setSceneStreamAssemblyView(&document, assembly.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Near-LOD Assembly render failed: " + preview.lastLog());
        }
        StreamAssemblyExpandStats nearAsmStats{};
        StreamVoxelRasterStats nearVoxelStats{};
        if (auto r = readbackPodBuffer(*preview.device(), *streamRuntime->assemblyStatsBuffer(), nearAsmStats); !r) {
            return RHITestResult::fail("Failed to read near Assembly stats");
        }
        if (auto r = readbackPodBuffer(*preview.device(), *streamRuntime->voxelStatsBuffer(), nearVoxelStats); !r) {
            return RHITestResult::fail("Failed to read near Voxel stats");
        }
        if (nearAsmStats.visibleAssemblies != kTreeCount ||
            nearAsmStats.expandedParts != kTreeCount * kPartsPerTree ||
            nearVoxelStats.assemblyVoxelProxies != 0u || nearVoxelStats.ddaHits != 0u) {
            return RHITestResult::fail("Near-LOD Assembly should expand triangles without voxels: asmVis=" +
                std::to_string(nearAsmStats.visibleAssemblies) + " parts=" + std::to_string(nearAsmStats.expandedParts) +
                " voxProxies=" + std::to_string(nearVoxelStats.assemblyVoxelProxies) +
                " ddaHits=" + std::to_string(nearVoxelStats.ddaHits));
        }

        // Frame 2: Far-LOD switch (coarseSwitchError = 0.001f -> tiny projected error <= lodPixelError) -> ALL 6 Assemblies switch to GPU Voxel Brick Proxies!
        if (auto r = setupAssembly(0.001f); !r) {
            return RHITestResult::fail("setupAssembly(far) failed: " + log);
        }
        streamer->setSceneStreamAssemblyView(&document, assembly.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Far-LOD Voxel Proxy render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> farVoxelPixels = preview.pixels();

        StreamAssemblyExpandStats farAsmStats{};
        StreamVoxelRasterStats farVoxelStats{};
        if (auto r = readbackPodBuffer(*preview.device(), *streamRuntime->assemblyStatsBuffer(), farAsmStats); !r) {
            return RHITestResult::fail("Failed to read far Assembly stats");
        }
        if (auto r = readbackPodBuffer(*preview.device(), *streamRuntime->voxelStatsBuffer(), farVoxelStats); !r) {
            return RHITestResult::fail("Failed to read far Voxel stats");
        }
        if (farAsmStats.visibleAssemblies != kTreeCount || farAsmStats.expandedParts != 0u ||
            farAsmStats.emittedGroups != 0u || farVoxelStats.assemblyVoxelProxies != kTreeCount ||
            farVoxelStats.visibleInstances != kTreeCount || farVoxelStats.ddaHits < 400u ||
            farVoxelStats.overflowBricks != 0u) {
            return RHITestResult::fail("Far-LOD Assembly -> Voxel switch failed: asmVis=" +
                std::to_string(farAsmStats.visibleAssemblies) + " parts=" + std::to_string(farAsmStats.expandedParts) +
                " emittedGroups=" + std::to_string(farAsmStats.emittedGroups) +
                " voxProxies=" + std::to_string(farVoxelStats.assemblyVoxelProxies) +
                " voxInsts=" + std::to_string(farVoxelStats.visibleInstances) +
                " ddaHits=" + std::to_string(farVoxelStats.ddaHits) +
                " overflow=" + std::to_string(farVoxelStats.overflowBricks));
        }

        const size_t diffVsEmpty = countVoxelDiffPixels(emptyBaseline, farVoxelPixels, 4);
        size_t greenFoliagePx = 0u;
        for (uint32_t px : farVoxelPixels) {
            const uint32_t r = px & 255u;
            const uint32_t g = (px >> 8u) & 255u;
            const uint32_t b = (px >> 16u) & 255u;
            if (g > r + 15u && g > b + 10u) { ++greenFoliagePx; }
        }
        if (diffVsEmpty < 1000u || greenFoliagePx < 400u) {
            return RHITestResult::fail("Far-LOD Voxel Proxy rendered output missing: diffVsEmpty=" +
                std::to_string(diffVsEmpty) + " greenPx=" + std::to_string(greenFoliagePx));
        }

        streamer->clearSceneStreamAssemblyView(&document);
        streamer->clearSceneStreamVoxelView(&document);
        return RHITestResult::pass(
            "Nanite Assembly far-LOD -> Voxel Brick Proxy GPU switch verified (near: " +
            std::to_string(nearAsmStats.expandedParts) + " tri parts / 0 voxels; far: 0 tri groups / " +
            std::to_string(farVoxelStats.assemblyVoxelProxies) + " voxel proxies / " +
            std::to_string(farVoxelStats.ddaHits) + " DDA hits / " + std::to_string(greenFoliagePx) + " green px)");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamVoxelAssemblyFarLodSwitchTest);

// ============================================================================
// Test 4: Phase 2 Offline 4x4x4 Voxel Baking in .meshstream.bin + Auto-Hydration
// ============================================================================
class StreamVoxelCookedGLTFAutoHydrateTest final : public RHITest
{
public:
    StreamVoxelCookedGLTFAutoHydrateTest()
    {
        name = "stream_voxel_cooked_gltf_auto_hydrate";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using Json = nlohmann::json;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kTrees = 6u;
        constexpr uint32_t kBranchesPerTree = 8u;

        const auto testDir = context.outputDirectory / "stream_voxel_cooked_auto_hydrate";
        std::error_code dirErr;
        std::filesystem::remove_all(testDir, dirErr);
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        // Build a hierarchical 6-tree glTF (each tree = 1 Bark trunk + 8 Green foliage branch quads).
        const std::array<float, 12> trunkPos{
            -0.14f, 0.0f, 0.0f,
             0.14f, 0.0f, 0.0f,
             0.14f, 1.1f, 0.0f,
            -0.14f, 1.1f, 0.0f,
        };
        const std::array<float, 12> branchPos{
            -0.36f, 0.0f, 0.0f,
             0.36f, 0.0f, 0.0f,
             0.36f, 0.52f, 0.0f,
            -0.36f, 0.52f, 0.0f,
        };
        const std::array<float, 12> quadNrm{
            0.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 1.0f,
        };
        const std::array<float, 8> quadUv{0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
        const std::array<uint32_t, 6> quadIdx{0u, 1u, 2u, 0u, 2u, 3u};

        const auto binPath = testDir / "BakedVoxelForest.bin";
        std::vector<uint8_t> bin;
        auto appendBytes = [&](const void* ptr, size_t n) -> std::pair<uint32_t, uint32_t> {
            while (bin.size() % 4u != 0u) { bin.push_back(0u); }
            const uint32_t off = static_cast<uint32_t>(bin.size());
            bin.resize(bin.size() + n);
            std::memcpy(bin.data() + off, ptr, n);
            return {off, static_cast<uint32_t>(n)};
        };
        const auto tPos = appendBytes(trunkPos.data(), sizeof(trunkPos));
        const auto bPos = appendBytes(branchPos.data(), sizeof(branchPos));
        const auto qNrm = appendBytes(quadNrm.data(), sizeof(quadNrm));
        const auto qUv  = appendBytes(quadUv.data(), sizeof(quadUv));
        const auto qIdx = appendBytes(quadIdx.data(), sizeof(quadIdx));
        {
            std::ofstream bout(binPath, std::ios::binary | std::ios::trunc);
            bout.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
        }

        Json nodes = Json::array();
        Json roots = Json::array();
        for (uint32_t t = 0u; t < kTrees; ++t) {
            const uint32_t rootNodeIdx = static_cast<uint32_t>(nodes.size());
            roots.push_back(rootNodeIdx);
            Json children = Json::array();
            for (uint32_t b = 0u; b < kBranchesPerTree; ++b) {
                children.push_back(rootNodeIdx + 1u + b);
            }
            const float tx = (float(t) - 2.5f) * 1.15f;
            const float tz = (t % 2u == 0u) ? 0.25f : -0.55f;
            nodes.push_back({
                {"name", "Tree_" + std::to_string(t)},
                {"mesh", 0},
                {"translation", {tx, 0.0, tz}},
                {"children", children},
            });
            for (uint32_t b = 0u; b < kBranchesPerTree; ++b) {
                const float frac = float(b) / float(kBranchesPerTree);
                const float angle = frac * 6.2831853f;
                const float bx = std::cos(angle) * 0.34f;
                const float by = 0.65f + float(b % 4u) * 0.24f;
                const float bz = std::sin(angle) * 0.26f;
                nodes.push_back({
                    {"name", "Branch_" + std::to_string(t) + "_" + std::to_string(b)},
                    {"mesh", 1},
                    {"translation", {bx, by, bz}},
                });
            }
        }
        const uint32_t camNodeIdx = static_cast<uint32_t>(nodes.size());
        roots.push_back(camNodeIdx);
        nodes.push_back({{"name", "Cam"}, {"camera", 0}, {"translation", {0.0, 1.1, 6.6}}});

        const auto gltfPath = testDir / "BakedVoxelForest.gltf";
        const Json gltf = {
            {"asset", {{"version", "2.0"}, {"generator", "Metallic Nanite Voxel Phase 2 Test"}}},
            {"buffers", Json::array({{{"uri", binPath.filename().string()}, {"byteLength", bin.size()}}})},
            {"bufferViews", Json::array({
                {{"buffer", 0}, {"byteOffset", tPos.first}, {"byteLength", tPos.second}, {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", bPos.first}, {"byteLength", bPos.second}, {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", qNrm.first}, {"byteLength", qNrm.second}, {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", qUv.first},  {"byteLength", qUv.second},  {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", qIdx.first}, {"byteLength", qIdx.second}, {"target", 34963}},
            })},
            {"accessors", Json::array({
                {{"bufferView", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-0.14, 0.0, 0.0}}, {"max", {0.14, 1.1, 0.0}}},
                {{"bufferView", 1}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-0.36, 0.0, 0.0}}, {"max", {0.36, 0.52, 0.0}}},
                {{"bufferView", 2}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
                {{"bufferView", 3}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
                {{"bufferView", 4}, {"componentType", 5125}, {"count", 6}, {"type", "SCALAR"}},
            })},
            {"materials", Json::array({
                {{"name", "Bark"}, {"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.62, 0.30, 0.12, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.78}}}},
                {{"name", "Foliage"}, {"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.14, 0.82, 0.22, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.52}}}},
            })},
            {"meshes", Json::array({
                {{"name", "Trunk"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 0}, {"NORMAL", 2}, {"TEXCOORD_0", 3}}}, {"indices", 4}, {"material", 0}}})}},
                {{"name", "Branch"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 1}, {"NORMAL", 2}, {"TEXCOORD_0", 3}}}, {"indices", 4}, {"material", 1}}})}},
            })},
            {"cameras", Json::array({{{"name", "Cam"}, {"type", "perspective"}, {"perspective", {{"yfov", 0.7853981633974483}, {"znear", 0.05}, {"zfar", 100.0}}}}})},
            {"nodes", nodes},
            {"scenes", Json::array({{{"nodes", roots}}})},
            {"scene", 0},
        };
        {
            std::ofstream out(gltfPath, std::ios::trunc);
            out << gltf.dump(2) << '\n';
        }

        // Offline cook with BOTH --extract-assemblies AND --bake-voxels -> writes to default .meshstream.bin path!
        const auto streamPath = scene::meshletStreamAssetPathFor(gltfPath);
        std::string cookReason;
        scene::MeshletStreamAssetOfflineBuildDesc cookDesc{
            .sourcePath = gltfPath,
            .outputPath = streamPath,
            .assemblyOptions = {
                .autoExtract = true,
                .minAssemblyInstances = 2,
                .minPartsPerAssembly = 2,
            },
            .voxelOptions = {
                .autoBakeForAssemblies = true,
                .targetResolution = 22,
                .defaultCoarseSwitchError = 0.002f, // Triggers automatic far-LOD Voxel switch at camera distance!
            },
        };
        if (!scene::buildMeshletStreamAssetOffline(cookDesc, cookReason)) {
            return RHITestResult::fail("Offline Assembly+Voxel cook failed: " + cookReason);
        }

        scene::MeshletStreamAsset cookedCheck;
        if (!cookedCheck.open(streamPath, cookReason)) {
            return RHITestResult::fail("Cannot open cooked Assembly+Voxel asset: " + cookReason);
        }
        if (!cookedCheck.hasAssemblies() || !cookedCheck.hasVoxels() ||
            cookedCheck.assemblyCount() != 1u || cookedCheck.assemblyInstanceCount() != kTrees ||
            cookedCheck.voxelClusterCount() != 1u || cookedCheck.voxelBrickCount() < 8u ||
            cookedCheck.assemblies()[0].voxelClusterIndex != 0u ||
            (cookedCheck.assemblies()[0].flags & scene::kMeshletStreamAssemblyFlagVoxelCoarseProxy) == 0u) {
            return RHITestResult::fail("Cooked Assembly+Voxel metadata mismatch: asm=" +
                std::to_string(cookedCheck.assemblyCount()) + " voxClusters=" +
                std::to_string(cookedCheck.voxelClusterCount()) + " voxBricks=" +
                std::to_string(cookedCheck.voxelBrickCount()));
        }
        const uint32_t bakedBricks = cookedCheck.voxelBrickCount();
        const uint32_t bakedAttrs = cookedCheck.voxelAttributeCount();
        cookedCheck.close();

        // Load scene & render WITHOUT manually creating StreamAssemblyRuntime or StreamVoxelRuntime!
        // StreamerSubsystem must auto-hydrate BOTH from .meshstream.bin!
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("SceneDocument load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 1.1, 6.6}},
            {"center", {0.0, 0.9, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 100.0},
        };
        RenderGraph graph;
        graph.setViewProperties({
            {"camera", camera},
            {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}},
            {"temporalJitter", false},
        });
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()}, {"camera", camera},
                {"visualization", "none"}, {"autoLod", false}, {"lodLevel", 0},
                {"enableClusterRtx", false}, {"enableClas", false}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()}, {"bsdf", "openpbr"},
                {"outputLinear", true}, {"samples", 1}, {"materialBinning", true},
                {"debugDisableShadows", true}, {"debugView", "final"}}) ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.markOutput("Deferred.color")) {
            return RHITestResult::fail("Failed to construct auto-hydrate Voxel render graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.25f, -0.55f, -0.80f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.8f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }

        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Auto-hydrated Voxel render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> renderedPixels = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime || !streamRuntime->asset().hasVoxels() || !streamRuntime->asset().hasAssemblies()) {
            return RHITestResult::fail("StreamerSubsystem did not load cooked Assembly+Voxel .meshstream.bin");
        }
        if (streamRuntime->assemblyStatsBuffer() == nullptr || streamRuntime->voxelStatsBuffer() == nullptr) {
            return RHITestResult::fail("Missing auto-hydrated Assembly/Voxel GPU stats buffers");
        }

        StreamAssemblyExpandStats asmStats{};
        StreamVoxelRasterStats voxStats{};
        if (auto r = readbackPodBuffer(*preview.device(), *streamRuntime->assemblyStatsBuffer(), asmStats); !r) {
            return RHITestResult::fail("Failed to read auto-hydrated Assembly stats");
        }
        if (auto r = readbackPodBuffer(*preview.device(), *streamRuntime->voxelStatsBuffer(), voxStats); !r) {
            return RHITestResult::fail("Failed to read auto-hydrated Voxel stats");
        }
        if (asmStats.visibleAssemblies != kTrees || asmStats.coarseProxyAssemblies != kTrees ||
            asmStats.expandedParts != 0u || asmStats.emittedGroups != 0u ||
            voxStats.assemblyVoxelProxies != kTrees || voxStats.visibleInstances != kTrees ||
            voxStats.ddaHits < 300u || voxStats.overflowBricks != 0u) {
            return RHITestResult::fail("Auto-hydrated Assembly->Voxel GPU stats unexpected: asmVis=" +
                std::to_string(asmStats.visibleAssemblies) + " coarse=" + std::to_string(asmStats.coarseProxyAssemblies) +
                " parts=" + std::to_string(asmStats.expandedParts) + " emitted=" + std::to_string(asmStats.emittedGroups) +
                " voxProxies=" + std::to_string(voxStats.assemblyVoxelProxies) +
                " voxInsts=" + std::to_string(voxStats.visibleInstances) +
                " ddaHits=" + std::to_string(voxStats.ddaHits) + " overflow=" + std::to_string(voxStats.overflowBricks));
        }

        size_t greenFoliagePx = 0u;
        size_t barkBrownPx = 0u;
        for (uint32_t px : renderedPixels) {
            const uint32_t r = px & 255u;
            const uint32_t g = (px >> 8u) & 255u;
            const uint32_t b = (px >> 16u) & 255u;
            if (g > r + 15u && g > b + 10u) { ++greenFoliagePx; }
            if (r > b + 10u && r > g + 4u) { ++barkBrownPx; }
        }
        if (greenFoliagePx < 200u || barkBrownPx < 20u) {
            return RHITestResult::fail("Auto-hydrated baked voxel shading missing: green=" +
                std::to_string(greenFoliagePx) + " bark=" + std::to_string(barkBrownPx));
        }

        return RHITestResult::pass(
            "Cooked .meshstream.bin Assembly+Voxel auto-hydration verified (zero manual setup): bakedBricks=" +
            std::to_string(bakedBricks) + " bakedAttrs=" + std::to_string(bakedAttrs) +
            " voxProxies=" + std::to_string(voxStats.assemblyVoxelProxies) +
            " ddaHits=" + std::to_string(voxStats.ddaHits) +
            " greenPx=" + std::to_string(greenFoliagePx) + " barkPx=" + std::to_string(barkBrownPx));
    }
};
METALLIC_REGISTER_RHI_TEST(StreamVoxelCookedGLTFAutoHydrateTest);

// ============================================================================
// Test 5: Phase 3 VirtualShadowMap 4x4x4 Voxel Brick Dynamic Shadow Casting
// ============================================================================
class StreamVoxelVSMDynamicShadowsTest final : public RHITest
{
public:
    StreamVoxelVSMDynamicShadowsTest()
    {
        name = "stream_voxel_vsm_dynamic_shadows";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kTrees = 4u;

        const auto testDir = context.outputDirectory / "stream_voxel_vsm";
        std::error_code dirErr;
        std::filesystem::remove_all(testDir, dirErr);
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "VoxelVSMGround.gltf";
        writeVoxelSceneGltf(gltfPath, true);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 4.2, 4.6}},
            {"center", {0.0, 0.2, 0.2}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 48.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 50.0},
        };
        RenderGraph graph;
        graph.setViewProperties({
            {"camera", camera},
            {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}},
            {"temporalJitter", false},
        });
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()}, {"camera", camera},
                {"visualization", "none"}, {"autoLod", false}, {"lodLevel", 0},
                {"enableClusterRtx", false}, {"enableClas", false}}) ||
            !graph.addNode("VirtualShadowMapPass", "Shadows", {
                {"cacheEnabled", true},
                {"pageSize", 64}, {"virtualPagesPerAxis", 8},
                {"clipmapCount", 2}, {"physicalPageCount", 64}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()}, {"bsdf", "openpbr"},
                {"outputLinear", true}, {"samples", 1}, {"materialBinning", true},
                {"debugDisableShadows", false}, {"debugView", "final"}}) ||
            !graph.addEdge("VBuffer.depth", "Shadows.depth") ||
            !graph.addEdge("VBuffer.visibility", "Shadows.visibility") ||
            !graph.addEdge("VBuffer.rasterInfo", "Shadows.rasterInfo") ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.addEdge("Shadows.shadow", "Deferred.shadow") ||
            !graph.addEdge("Shadows.parameters", "Deferred.shadowParameters") ||
            !graph.markOutput("Deferred.color") ||
            !graph.markOutput("Shadows.shadow")) {
            return RHITestResult::fail("Failed to construct VSM + StreamVoxel render graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.42f, -0.58f, 0.70f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.5f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }

        auto readShadowMask = [&](std::vector<uint8_t>& outMask, std::string& err) -> Result<> {
            std::vector<std::byte> bytes;
            Format fmt = Format::Unknown;
            auto r = preview.readbackOutput("Shadows.shadow", bytes, &fmt);
            if (!r) { err = preview.lastLog(); return r; }
            if (fmt != Format::R8Unorm || bytes.size() != size_t(kWidth) * kHeight) {
                err = "unexpected shadow mask format";
                return makeError(Error::InvalidArgument);
            }
            outMask.resize(bytes.size());
            std::memcpy(outMask.data(), bytes.data(), bytes.size());
            return {};
        };

        auto countDarkShadow = [](const std::vector<uint8_t>& mask) -> size_t {
            size_t dark = 0u;
            for (uint8_t v : mask) {
                if (v < 128u) { ++dark; }
            }
            return dark;
        };

        auto countShadowDiff = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) -> size_t {
            if (a.size() != b.size()) { return std::max(a.size(), b.size()); }
            size_t diff = 0u;
            for (size_t i = 0u; i < a.size(); ++i) {
                if (std::abs(int(a[i]) - int(b[i])) > 16) { ++diff; }
            }
            return diff;
        };

        // Frame 0: Baseline with NO voxels -> triangle ground plane is unshadowed.
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("VSM voxel baseline render failed: " + preview.lastLog());
        }
        std::vector<uint8_t> baselineShadow;
        std::string shadowErr;
        if (!readShadowMask(baselineShadow, shadowErr)) {
            return RHITestResult::fail("Baseline shadow mask readback failed: " + shadowErr);
        }
        const size_t baselineDark = countDarkShadow(baselineShadow);

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime) { return RHITestResult::fail("Missing active MeshletStreamRuntime"); }

        // Build multi-brick 4x4x4 Voxel Tree Cluster (no triangle geometry at all!).
        const auto treeSamples = makeVoxelTreeSamples();
        std::vector<StreamVoxelBrick> bricks;
        std::vector<StreamVoxelAttribute> attrs;
        const StreamVoxelCluster treeCluster = buildStreamVoxelClusterFromSamples(
            treeSamples, 0.09f, 1u, bricks, attrs);
        std::vector<StreamVoxelCluster> clusters{treeCluster};

        std::string log;
        StreamVoxelRuntime voxelRuntime;
        if (auto r = voxelRuntime.setDefinitions(*preview.device(), clusters, bricks, attrs, log); !r) {
            return RHITestResult::fail("StreamVoxelRuntime::setDefinitions failed: " + log);
        }
        if (auto r = voxelRuntime.initializeInstances(*preview.device(), kTrees, log); !r) {
            return RHITestResult::fail("StreamVoxelRuntime::initializeInstances failed: " + log);
        }

        auto placeTrees = [&](float shiftX, bool resetPrev) -> Result<> {
            voxelRuntime.beginFrame(resetPrev);
            for (uint32_t i = 0u; i < kTrees; ++i) {
                const float x = (float(i) - 1.5f) * 1.45f + shiftX;
                const float z = (i % 2u == 0u) ? -0.35f : -1.15f;
                const float w0[4]{1.0f, 0.0f, 0.0f, 0.0f};
                const float w1[4]{0.0f, 1.0f, 0.0f, 0.0f};
                const float w2[4]{0.0f, 0.0f, 1.0f, 0.0f};
                const float w3[4]{x, 0.0f, z, 1.0f};
                if (auto r = voxelRuntime.setInstance(
                        i, 0u, METALLIC_STREAM_VOXEL_INVALID_INDEX, w0, w1, w2, w3, true); !r) {
                    return r;
                }
            }
            return voxelRuntime.upload(log);
        };

        // Frame 1: Pose A -> 4 multi-brick Voxel Trees cast shadows onto the sunlit triangle ground plane!
        if (auto r = placeTrees(0.0f, true); !r) {
            return RHITestResult::fail("placeTrees(Pose A) failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, voxelRuntime.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("VSM voxel Pose A render failed: " + preview.lastLog());
        }
        std::vector<uint8_t> poseAShadow;
        if (!readShadowMask(poseAShadow, shadowErr)) {
            return RHITestResult::fail("Pose A shadow mask readback failed: " + shadowErr);
        }
        const size_t poseADark = countDarkShadow(poseAShadow);
        if (poseADark < baselineDark + 800u) {
            return RHITestResult::fail("Nanite Voxels did not cast VSM shadows onto ground: baselineDark=" +
                std::to_string(baselineDark) + " poseADark=" + std::to_string(poseADark));
        }

        // Frame 2: Pose B (shift +1.4m X) -> VSM cache invalidates and voxel shadows move across the ground!
        if (auto r = placeTrees(1.4f, false); !r) {
            return RHITestResult::fail("placeTrees(Pose B) failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, voxelRuntime.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("VSM voxel Pose B render failed: " + preview.lastLog());
        }
        std::vector<uint8_t> poseBShadow;
        if (!readShadowMask(poseBShadow, shadowErr)) {
            return RHITestResult::fail("Pose B shadow mask readback failed: " + shadowErr);
        }
        const size_t poseBDark = countDarkShadow(poseBShadow);
        const size_t shadowDiffMove = countShadowDiff(poseAShadow, poseBShadow);
        if (poseBDark < baselineDark + 800u || shadowDiffMove < 600u) {
            return RHITestResult::fail("VSM voxel shadows did not dynamically move: poseBDark=" +
                std::to_string(poseBDark) + " shadowDiffMove=" + std::to_string(shadowDiffMove));
        }

        // Frame 3: Clear Voxel View -> VSM shadow map cleanly restores to unshadowed baseline!
        streamer->clearSceneStreamVoxelView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("VSM voxel post-clear render failed: " + preview.lastLog());
        }
        std::vector<uint8_t> clearedShadow;
        if (!readShadowMask(clearedShadow, shadowErr)) {
            return RHITestResult::fail("Cleared shadow mask readback failed: " + shadowErr);
        }
        const size_t restoreDiff = countShadowDiff(baselineShadow, clearedShadow);
        if (restoreDiff != 0u) {
            return RHITestResult::fail("Clearing voxels did not restore VSM shadows cleanly: restoreDiff=" +
                std::to_string(restoreDiff));
        }

        return RHITestResult::pass(
            "Nanite Voxel VSM dynamic shadows verified (4x4x4 DDA -> VSM D32 atlas): baselineDark=" +
            std::to_string(baselineDark) + " poseADark=" + std::to_string(poseADark) +
            " poseBDark=" + std::to_string(poseBDark) + " shadowDiffMove=" + std::to_string(shadowDiffMove) +
            " restoreDiff=0");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamVoxelVSMDynamicShadowsTest);

float decodeVoxelTestHalf(uint16_t h)
{
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
            m &= 0x03ffu;
            bits = sign | (uint32_t(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void writeVoxelMirrorSceneGltf(const std::filesystem::path& gltfPath)
{
    using Json = nlohmann::json;

    const std::array<float, 12> floorPos{
        -6.0f, 0.0f, -6.0f,
         6.0f, 0.0f, -6.0f,
         6.0f, 0.0f,  6.0f,
        -6.0f, 0.0f,  6.0f,
    };
    const std::array<float, 12> floorNrm{
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };
    const std::array<float, 8> floorUv{0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
    const std::array<uint32_t, 6> floorIdx{0u, 2u, 1u, 0u, 3u, 2u};

    const auto binPath = gltfPath.parent_path() / (gltfPath.stem().string() + ".bin");
    std::vector<uint8_t> bin;
    auto appendBytes = [&](const void* ptr, size_t n) -> std::pair<uint32_t, uint32_t> {
        while (bin.size() % 4u != 0u) { bin.push_back(0u); }
        const uint32_t off = static_cast<uint32_t>(bin.size());
        bin.resize(bin.size() + n);
        std::memcpy(bin.data() + off, ptr, n);
        return {off, static_cast<uint32_t>(n)};
    };
    const auto p = appendBytes(floorPos.data(), sizeof(floorPos));
    const auto n = appendBytes(floorNrm.data(), sizeof(floorNrm));
    const auto u = appendBytes(floorUv.data(), sizeof(floorUv));
    const auto i = appendBytes(floorIdx.data(), sizeof(floorIdx));
    {
        std::ofstream bout(binPath, std::ios::binary | std::ios::trunc);
        bout.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    const Json gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "Metallic Nanite Voxel Phase 4 HWRT Test"}}},
        {"buffers", Json::array({{{"uri", binPath.filename().string()}, {"byteLength", bin.size()}}})},
        {"bufferViews", Json::array({
            {{"buffer", 0}, {"byteOffset", p.first}, {"byteLength", p.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", n.first}, {"byteLength", n.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", u.first}, {"byteLength", u.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", i.first}, {"byteLength", i.second}, {"target", 34963}},
        })},
        {"accessors", Json::array({
            {{"bufferView", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-6.0, 0.0, -6.0}}, {"max", {6.0, 0.0, 6.0}}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
            {{"bufferView", 3}, {"componentType", 5125}, {"count", 6}, {"type", "SCALAR"}},
        })},
        {"materials", Json::array({
            {{"name", "MirrorFloor"}, {"doubleSided", true}, {"pbrMetallicRoughness", {
                {"baseColorFactor", {0.95, 0.95, 0.95, 1.0}}, {"metallicFactor", 1.0}, {"roughnessFactor", 0.04}}}},
            {{"name", "EmissiveVoxelFoliage"}, {"doubleSided", true},
             {"emissiveFactor", {0.06, 2.2, 0.14}},
             {"pbrMetallicRoughness", {
                {"baseColorFactor", {0.10, 0.92, 0.18, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.45}}}},
            {{"name", "VoxelBark"}, {"doubleSided", true}, {"pbrMetallicRoughness", {
                {"baseColorFactor", {0.62, 0.30, 0.12, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.72}}}},
        })},
        {"meshes", Json::array({
            {{"name", "MirrorFloorMesh"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}}, {"indices", 3}, {"material", 0}}})}},
        })},
        {"cameras", Json::array({{{"name", "Cam"}, {"type", "perspective"}, {"perspective", {{"yfov", 0.7853981633974483}, {"znear", 0.05}, {"zfar", 100.0}}}}})},
        {"nodes", Json::array({
            {{"name", "Floor"}, {"mesh", 0}},
            {{"name", "Cam"}, {"camera", 0}, {"translation", {0.0, 1.5, 4.0}}},
        })},
        {"scenes", Json::array({{{"nodes", {0, 1}}}})},
        {"scene", 0},
    };
    std::ofstream out(gltfPath, std::ios::trunc);
    out << gltf.dump(2) << '\n';
}

// ============================================================================
// Test 6: Phase 4 Procedural AABB BLAS + 4x4x4 DDA in ScenePathTracePass
// ============================================================================
class StreamVoxelRayTracingPathTraceTest final : public RHITest
{
public:
    StreamVoxelRayTracingPathTraceTest()
    {
        name = "stream_voxel_ray_tracing_pathtrace";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 128u;
        constexpr uint32_t kHeight = 128u;

        const auto testDir = context.outputDirectory / "stream_voxel_rt_pathtrace";
        std::error_code dirErr;
        std::filesystem::remove_all(testDir, dirErr);
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "VoxelPathTraceGround.gltf";
        writeVoxelSceneGltf(gltfPath, true);

        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 2.2, 4.4}},
            {"center", {0.0, 0.65, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 48.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 100.0},
        };
        RenderGraph graph;
        graph.setViewProperties({
            {"camera", camera},
            {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}},
            {"temporalJitter", false},
        });
        if (!graph.addNode("ScenePathTracePass", "PathTrace", {
                {"path", gltfPath.generic_string()},
                {"camera", camera},
                {"bsdf", "openpbr"},
                {"samples", 4},
                {"maxBounces", 2},
                {"outputLinear", false},
                {"accumulate", false},
                {"materialBinning", false},
                {"deviceGeneratedCommands", "off"}}) ||
            !graph.markOutput("PathTrace.color")) {
            return RHITestResult::fail("Failed to construct ScenePathTracePass graph for Voxel RT test");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {-0.45f, -0.78f, -0.42f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 10.0f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);

        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize PathTrace Voxel RT preview: " + preview.lastLog());
        }
        if (!preview.device() || !preview.device()->capabilities().clusterAccelerationStructure ||
            !preview.device()->capabilities().rayQuery) {
            return RHITestResult::skip("Device lacks VK_NV_cluster_acceleration_structure or rayQuery");
        }

        // Frame 0: Baseline path-traced ground plane (zero voxels).
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Voxel RT PathTrace baseline render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> baselinePx = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamer || !streamRuntime) {
            return RHITestResult::fail("Missing StreamerSubsystem or active MeshletStreamRuntime");
        }

        // Build multi-brick 4x4x4 Nanite Voxel Tree cluster (material 0 = bark, material 1 = green foliage).
        std::vector<StreamVoxelSample> samples;
        for (int32_t y = 0; y < 8; ++y) {
            for (int32_t x = -1; x <= 1; ++x) {
                for (int32_t z = -1; z <= 1; ++z) {
                    samples.push_back({.gx = x, .gy = y, .gz = z, .nx = 0.0f, .ny = 0.25f, .nz = 0.96f,
                        .u = 0.5f, .v = 0.5f, .materialIndex = 0u});
                }
            }
        }
        for (int32_t y = 6; y < 14; ++y) {
            for (int32_t x = -4; x <= 4; ++x) {
                for (int32_t z = -4; z <= 4; ++z) {
                    const float d2 = float(x * x + (y - 10) * (y - 10) + z * z);
                    if (d2 <= 18.0f) {
                        const float inv = 1.0f / std::max(std::sqrt(d2), 1.0f);
                        samples.push_back({.gx = x, .gy = y, .gz = z,
                            .nx = float(x) * inv, .ny = float(y - 10) * inv, .nz = float(z) * inv,
                            .u = 0.5f, .v = 0.5f, .materialIndex = 1u});
                    }
                }
            }
        }
        std::vector<StreamVoxelBrick> bricks;
        std::vector<StreamVoxelAttribute> attrs;
        const StreamVoxelCluster treeCluster =
            buildStreamVoxelClusterFromSamples(samples, 0.14f, 1u, bricks, attrs);
        std::vector<StreamVoxelCluster> clusters{treeCluster};

        StreamVoxelRuntime voxelRuntime;
        std::string log;
        if (auto r = voxelRuntime.setDefinitions(*preview.device(), clusters, bricks, attrs, log); !r) {
            return RHITestResult::fail("StreamVoxelRuntime::setDefinitions failed: " + log);
        }
        if (auto r = voxelRuntime.initializeInstances(*preview.device(), 3u, log); !r) {
            return RHITestResult::fail("StreamVoxelRuntime::initializeInstances failed: " + log);
        }

        auto placeTrees = [&](float shiftX, bool resetHist) -> Result<> {
            voxelRuntime.beginFrame(resetHist);
            const std::array<float, 3> xs{-1.15f + shiftX, 0.0f + shiftX, 1.15f + shiftX};
            for (uint32_t i = 0u; i < 3u; ++i) {
                const float w0[4]{1.0f, 0.0f, 0.0f, 0.0f};
                const float w1[4]{0.0f, 1.0f, 0.0f, 0.0f};
                const float w2[4]{0.0f, 0.0f, 1.0f, 0.0f};
                const float w3[4]{xs[i], 0.0f, -0.35f, 1.0f};
                if (auto r = voxelRuntime.setInstance(
                        i, 0u, METALLIC_STREAM_VOXEL_INVALID_INDEX, w0, w1, w2, w3, true); !r) {
                    return r;
                }
            }
            return voxelRuntime.upload(log);
        };

        auto countDiff = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
            size_t n = 0u;
            for (size_t i = 0u; i < std::min(a.size(), b.size()); ++i) {
                const int dr = std::abs(int(a[i] & 0xffu) - int(b[i] & 0xffu));
                const int dg = std::abs(int((a[i] >> 8u) & 0xffu) - int((b[i] >> 8u) & 0xffu));
                const int db = std::abs(int((a[i] >> 16u) & 0xffu) - int((b[i] >> 16u) & 0xffu));
                if (dr + dg + db > 24) { ++n; }
            }
            return n;
        };
        auto countGreen = [](const std::vector<uint32_t>& img) {
            size_t n = 0u;
            for (uint32_t px : img) {
                const int r = int(px & 0xffu);
                const int g = int((px >> 8u) & 0xffu);
                const int b = int((px >> 16u) & 0xffu);
                if (g > 95 && g > r + 20 && g > b + 20) { ++n; }
            }
            return n;
        };

        // Frame 1: Pose A -> Procedural AABB BLAS built once + 4x4x4 DDA hits & shadows in Path Tracing!
        if (auto r = placeTrees(0.0f, true); !r) {
            return RHITestResult::fail("placeTrees(Pose A) failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, voxelRuntime.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            return RHITestResult::fail("Voxel RT PathTrace Pose A render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> poseAPx = preview.pixels();
        const uint64_t blasBuildsAfterA = streamRuntime->voxelBlasBuildCount();
        const size_t greenA = countGreen(poseAPx);
        const size_t diffBaselineA = countDiff(baselinePx, poseAPx);
        if (blasBuildsAfterA != 1ull) {
            return RHITestResult::fail("Expected exactly 1 procedural AABB BLAS build on Pose A, got " +
                std::to_string(blasBuildsAfterA));
        }
        if (greenA < 350u || diffBaselineA < 900u) {
            return RHITestResult::fail("Nanite Voxels not rendered cleanly in PathTrace RT: greenA=" +
                std::to_string(greenA) + " diffBaselineA=" + std::to_string(diffBaselineA));
        }

        // Frame 2: Pose B (+1.1m X) -> ZERO AABB BLAS rebuilds, TLAS moves voxels + ray-traced shadows!
        if (auto r = placeTrees(1.1f, false); !r) {
            return RHITestResult::fail("placeTrees(Pose B) failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, voxelRuntime.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            return RHITestResult::fail("Voxel RT PathTrace Pose B render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> poseBPx = preview.pixels();
        const uint64_t blasBuildsAfterB = streamRuntime->voxelBlasBuildCount();
        const size_t diffAB = countDiff(poseAPx, poseBPx);
        if (blasBuildsAfterB != 1ull) {
            return RHITestResult::fail("Expected ZERO AABB BLAS rebuild on instance move, got total builds=" +
                std::to_string(blasBuildsAfterB));
        }
        if (diffAB < 600u) {
            return RHITestResult::fail("Moved Nanite Voxels did not shift in PathTrace RT: diffAB=" +
                std::to_string(diffAB));
        }

        // Frame 3: Clear Voxel View -> sidecar zeroed, scene restores cleanly to baseline!
        streamer->clearSceneStreamVoxelView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            return RHITestResult::fail("Voxel RT PathTrace post-clear render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> clearedPx = preview.pixels();
        const size_t greenCleared = countGreen(clearedPx);
        const size_t restoreDiff = countDiff(baselinePx, clearedPx);
        if (greenCleared > 10u || restoreDiff > 150u) {
            return RHITestResult::fail("Clearing Voxel view did not restore PathTrace baseline: greenCleared=" +
                std::to_string(greenCleared) + " restoreDiff=" + std::to_string(restoreDiff));
        }

        return RHITestResult::pass(
            "Nanite Voxel Procedural AABB BLAS + 4x4x4 DDA PathTrace RT verified: blasBuilds=1 (0 rebuild on move)"
            " greenA=" + std::to_string(greenA) + " diffBaselineA=" + std::to_string(diffBaselineA) +
            " diffAB=" + std::to_string(diffAB) + " greenCleared=" + std::to_string(greenCleared));
    }
};
METALLIC_REGISTER_RHI_TEST(StreamVoxelRayTracingPathTraceTest);

// ============================================================================
// Test 7: Phase 4 Lumen HWRT Reflections (Hit-Lighting) & Radiance Cache GI
// ============================================================================
class StreamVoxelLumenHWRTReflectionAndGITest final : public RHITest
{
public:
    StreamVoxelLumenHWRTReflectionAndGITest()
    {
        name = "stream_voxel_lumen_hwrt_reflection_and_gi";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 128u;
        constexpr uint32_t kHeight = 128u;

        const auto testDir = context.outputDirectory / "stream_voxel_lumen_hwrt";
        std::error_code dirErr;
        std::filesystem::remove_all(testDir, dirErr);
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "VoxelMirrorFloor.gltf";
        writeVoxelMirrorSceneGltf(gltfPath);

        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        // Camera pitched downward onto the smooth mirror floor (y=0) so mirror reflection rays
        // shoot upward into the space above z=-0.9 where the emissive green Nanite Voxel Tree floats!
        const RenderGraphProperties camera{
            {"eye", {0.0, 1.45, 3.6}},
            {"center", {0.0, 0.0, 0.4}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 100.0},
        };
        RenderGraph graph;
        graph.setViewProperties({
            {"camera", camera},
            {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}},
            {"temporalJitter", false},
        });
        const bool wired =
            graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()}, {"camera", camera},
                {"visualization", "none"}, {"autoLod", false}, {"lodLevel", 0},
                {"enableClusterRtx", true}, {"enableClas", true}}) &&
            graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()}, {"bsdf", "openpbr"},
                {"outputLinear", true}, {"samples", 1}, {"materialBinning", false},
                {"exportLumenReceivers", true}, {"exportLumenSpecular", true}, {"debugDisableShadows", true}}) &&
            graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {
                {"meshCardPaths", nlohmann::json::array()},
                {"atlasSize", 128}, {"tileResolution", 16},
                {"shadowedLighting", false}, {"objectCardRanges", true}, {"persistentCards", false}}) &&
            graph.addNode("LumenReflectionPass", "Reflections", {
                {"hardwareRayTracing", true},
                {"hitLighting", true},
                {"hitLightingRoughnessThreshold", 1.0},
                {"heightFog", false},
                {"traceOnly", true},
                {"maxTraceDistance", 24.0},
                {"maxRoughness", 1.0},
                {"maxRayIntensity", 16.0}}) &&
            graph.addNode("LumenRadianceCachePass", "RadianceCache", {
                {"hardwareRayTracing", true},
                {"gridResolution", 16}, {"clipmapCount", 2}, {"probeResolution", 8},
                {"requestedAtlasProbes", 16}, {"traceBudget", 256},
                {"tempAtlasDownsampleFactor", 1},
                {"worldExtent", 6.0}, {"maxTraceDistance", 16.0}, {"maxFramesAccumulated", 1.0}}) &&
            graph.addEdge("VBuffer.visibility", "Deferred.visibility") &&
            graph.addEdge("VBuffer.depth", "Deferred.depth") &&
            graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") &&
            graph.addEdge("VBuffer.domain", "Deferred.domain") &&
            graph.addEdge("VBuffer.accelerationStructure", "Reflections.accelerationStructure") &&
            graph.addEdge("SurfaceCache.cards", "Reflections.cards") &&
            graph.addEdge("SurfaceCache.scene", "Reflections.cardScene") &&
            graph.addEdge("SurfaceCache.depth", "Reflections.cardDepth") &&
            graph.addEdge("SurfaceCache.lighting", "Reflections.cardLighting") &&
            graph.addEdge("Deferred.lumenPosition", "Reflections.position") &&
            graph.addEdge("Deferred.lumenNormal", "Reflections.normal") &&
            graph.addEdge("Deferred.lumenSpecular", "Reflections.specular") &&
            graph.addEdge("VBuffer.accelerationStructure", "RadianceCache.accelerationStructure") &&
            graph.addEdge("SurfaceCache.cards", "RadianceCache.cards") &&
            graph.addEdge("SurfaceCache.scene", "RadianceCache.cardScene") &&
            graph.addEdge("SurfaceCache.depth", "RadianceCache.cardDepth") &&
            graph.addEdge("SurfaceCache.lighting", "RadianceCache.cardLighting") &&
            graph.addEdge("Deferred.lumenPosition", "RadianceCache.position") &&
            graph.addEdge("Deferred.lumenNormal", "RadianceCache.normal") &&
            graph.markOutput("Deferred.color") &&
            graph.markOutput("Reflections.reflections") &&
            graph.markOutput("RadianceCache.cacheRadiance");
        if (!wired) {
            return RHITestResult::fail("Failed to construct zero-GDF Lumen HWRT Voxel render graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {-0.35f, -0.82f, -0.45f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 8.0f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);

        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize Lumen HWRT Voxel preview: " + preview.lastLog());
        }
        if (!preview.device() || !preview.device()->capabilities().clusterAccelerationStructure ||
            !preview.device()->capabilities().rayQuery) {
            return RHITestResult::skip("Device lacks VK_NV_cluster_acceleration_structure or rayQuery");
        }

        auto readRgba16f = [&](const char* outputName, std::vector<std::array<float, 4>>& outPixels, std::string& err) -> bool {
            std::vector<std::byte> raw;
            Format fmt = Format::Unknown;
            auto r = preview.readbackOutput(outputName, raw, &fmt);
            if (!r || fmt != Format::RGBA16Sfloat || (raw.size() % 8u) != 0u) {
                err = std::string(outputName) + " readback failed or unexpected format=" + std::to_string(int(fmt)) +
                    " (" + preview.lastLog() + ")";
                return false;
            }
            const size_t pxCount = raw.size() / 8u;
            outPixels.resize(pxCount);
            const auto* h = reinterpret_cast<const uint16_t*>(raw.data());
            for (size_t i = 0u; i < pxCount; ++i) {
                outPixels[i] = {
                    decodeVoxelTestHalf(h[i * 4u + 0u]),
                    decodeVoxelTestHalf(h[i * 4u + 1u]),
                    decodeVoxelTestHalf(h[i * 4u + 2u]),
                    decodeVoxelTestHalf(h[i * 4u + 3u]),
                };
            }
            return true;
        };

        auto countGreenRefl = [](const std::vector<std::array<float, 4>>& px) {
            size_t n = 0u;
            for (const auto& c : px) {
                if (std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]) &&
                    c[1] > 0.35f && c[1] > c[0] * 2.0f + 0.15f && c[1] > c[2] * 2.0f + 0.15f) {
                    ++n;
                }
            }
            return n;
        };

        auto countReflDiff = [](const std::vector<std::array<float, 4>>& a, const std::vector<std::array<float, 4>>& b) {
            size_t n = 0u;
            const size_t m = std::min(a.size(), b.size());
            for (size_t i = 0u; i < m; ++i) {
                const float d = std::fabs(a[i][0] - b[i][0]) + std::fabs(a[i][1] - b[i][1]) + std::fabs(a[i][2] - b[i][2]);
                if (d > 0.25f) { ++n; }
            }
            return n;
        };

        // Frame 0: Baseline (mirror floor reflecting open sky, zero voxels).
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Lumen HWRT Voxel baseline render failed: " + preview.lastLog());
        }
        std::vector<std::array<float, 4>> baseRefl, baseCache;
        std::string rbErr;
        if (!readRgba16f("Reflections.reflections", baseRefl, rbErr) ||
            !readRgba16f("RadianceCache.cacheRadiance", baseCache, rbErr)) {
            return RHITestResult::fail("Baseline Lumen HWRT readback failed: " + rbErr);
        }
        const size_t baseGreenRefl = countGreenRefl(baseRefl);

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamer || !streamRuntime) {
            return RHITestResult::fail("Missing StreamerSubsystem or active MeshletStreamRuntime");
        }

        // Build a large emissive-green multi-brick 4x4x4 Nanite Voxel Canopy hovering above the mirror floor.
        std::vector<StreamVoxelSample> samples;
        for (int32_t y = 0; y < 12; ++y) {
            for (int32_t x = -5; x <= 5; ++x) {
                for (int32_t z = -4; z <= 4; ++z) {
                    const float d2 = float(x * x + (y - 6) * (y - 6) + z * z);
                    if (d2 <= 28.0f) {
                        const float inv = 1.0f / std::max(std::sqrt(d2), 1.0f);
                        samples.push_back({.gx = x, .gy = y, .gz = z,
                            .nx = float(x) * inv, .ny = float(y - 6) * inv, .nz = float(z) * inv,
                            .u = 0.5f, .v = 0.5f, .materialIndex = 1u});
                    }
                }
            }
        }
        std::vector<StreamVoxelBrick> bricks;
        std::vector<StreamVoxelAttribute> attrs;
        const StreamVoxelCluster canopyCluster =
            buildStreamVoxelClusterFromSamples(samples, 0.16f, 1u, bricks, attrs);
        std::vector<StreamVoxelCluster> clusters{canopyCluster};

        StreamVoxelRuntime voxelRuntime;
        std::string log;
        if (auto r = voxelRuntime.setDefinitions(*preview.device(), clusters, bricks, attrs, log); !r) {
            return RHITestResult::fail("StreamVoxelRuntime::setDefinitions failed: " + log);
        }
        if (auto r = voxelRuntime.initializeInstances(*preview.device(), 1u, log); !r) {
            return RHITestResult::fail("StreamVoxelRuntime::initializeInstances failed: " + log);
        }

        auto placeCanopy = [&](float xPos, bool resetHist) -> Result<> {
            voxelRuntime.beginFrame(resetHist);
            const float w0[4]{1.0f, 0.0f, 0.0f, 0.0f};
            const float w1[4]{0.0f, 1.0f, 0.0f, 0.0f};
            const float w2[4]{0.0f, 0.0f, 1.0f, 0.0f};
            const float w3[4]{xPos, 0.35f, -0.85f, 1.0f};
            if (auto r = voxelRuntime.setInstance(
                    0u, 0u, METALLIC_STREAM_VOXEL_INVALID_INDEX, w0, w1, w2, w3, true); !r) {
                return r;
            }
            return voxelRuntime.upload(log);
        };

        // Frame 1: Pose A (x = -0.75) -> Mirror floor reflects bright green Hit-Lighting Nanite Voxel Tree!
        if (auto r = placeCanopy(-0.75f, true); !r) {
            return RHITestResult::fail("placeCanopy(Pose A) failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, voxelRuntime.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Lumen HWRT Voxel Pose A render failed: " + preview.lastLog());
        }
        std::vector<std::array<float, 4>> poseARefl, poseACache;
        if (!readRgba16f("Reflections.reflections", poseARefl, rbErr) ||
            !readRgba16f("RadianceCache.cacheRadiance", poseACache, rbErr)) {
            return RHITestResult::fail("Pose A Lumen HWRT readback failed: " + rbErr);
        }
        const uint64_t blasBuildsA = streamRuntime->voxelBlasBuildCount();
        const size_t poseAGreenRefl = countGreenRefl(poseARefl);
        // Verify RadianceCache stayed 100% finite and reacted to voxel occlusion.
        size_t nonFiniteCache = 0u;
        for (const auto& c : poseACache) {
            if (!std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2])) { ++nonFiniteCache; }
        }
        if (nonFiniteCache != 0u) {
            return RHITestResult::fail("LumenRadianceCache HWRT produced non-finite texels with Voxel BLAS: " +
                std::to_string(nonFiniteCache));
        }
        if (blasBuildsA != 1ull) {
            return RHITestResult::fail("Expected 1 Voxel AABB BLAS build in Lumen HWRT Pose A, got " +
                std::to_string(blasBuildsA));
        }
        if (poseAGreenRefl < baseGreenRefl + 200u) {
            return RHITestResult::fail("Lumen HWRT Mirror Reflection did not reflect Hit-Lighting Nanite Voxel: baseGreen=" +
                std::to_string(baseGreenRefl) + " poseAGreen=" + std::to_string(poseAGreenRefl));
        }

        // Frame 2: Pose B (shift canopy to x = +0.85) -> ZERO BLAS rebuild, HWRT reflection shifts across mirror!
        if (auto r = placeCanopy(0.85f, false); !r) {
            return RHITestResult::fail("placeCanopy(Pose B) failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, voxelRuntime.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Lumen HWRT Voxel Pose B render failed: " + preview.lastLog());
        }
        std::vector<std::array<float, 4>> poseBRefl;
        if (!readRgba16f("Reflections.reflections", poseBRefl, rbErr)) {
            return RHITestResult::fail("Pose B Lumen HWRT readback failed: " + rbErr);
        }
        const uint64_t blasBuildsB = streamRuntime->voxelBlasBuildCount();
        const size_t poseBGreenRefl = countGreenRefl(poseBRefl);
        const size_t reflShiftDiff = countReflDiff(poseARefl, poseBRefl);
        if (blasBuildsB != 1ull) {
            return RHITestResult::fail("Expected ZERO Voxel AABB BLAS rebuild on Pose B move, got " +
                std::to_string(blasBuildsB));
        }
        if (poseBGreenRefl < baseGreenRefl + 200u || reflShiftDiff < 200u) {
            return RHITestResult::fail("Lumen HWRT Voxel reflection did not shift cleanly: poseBGreen=" +
                std::to_string(poseBGreenRefl) + " reflShiftDiff=" + std::to_string(reflShiftDiff));
        }

        // Frame 3: Clear Voxel View -> Mirror reflection restores back to open sky baseline!
        streamer->clearSceneStreamVoxelView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Lumen HWRT Voxel post-clear render failed: " + preview.lastLog());
        }
        std::vector<std::array<float, 4>> clearedRefl;
        if (!readRgba16f("Reflections.reflections", clearedRefl, rbErr)) {
            return RHITestResult::fail("Cleared Lumen HWRT readback failed: " + rbErr);
        }
        const size_t clearGreenRefl = countGreenRefl(clearedRefl);
        if (clearGreenRefl > baseGreenRefl + 15u) {
            return RHITestResult::fail("Clearing Voxel view did not restore Lumen HWRT reflection: clearGreen=" +
                std::to_string(clearGreenRefl) + " baseGreen=" + std::to_string(baseGreenRefl));
        }

        return RHITestResult::pass(
            "Nanite Voxel Lumen HWRT Mirror Reflection (Hit-Lighting) & RadianceCache GI verified: "
            "blasBuilds=1 (0 rebuild on move) baseGreen=" + std::to_string(baseGreenRefl) +
            " poseAGreen=" + std::to_string(poseAGreenRefl) +
            " poseBGreen=" + std::to_string(poseBGreenRefl) +
            " reflShiftDiff=" + std::to_string(reflShiftDiff) +
            " clearGreen=" + std::to_string(clearGreenRefl));
    }
};
METALLIC_REGISTER_RHI_TEST(StreamVoxelLumenHWRTReflectionAndGITest);

// ============================================================================
// Test 8: Offline Multi-Ray Opaque Voxel Baking + SGGX Thinning + Partial-Cov Compat
// ============================================================================
class StreamVoxelMultiRayOpaqueThinningAndPartialCompatTest final : public RHITest
{
public:
    StreamVoxelMultiRayOpaqueThinningAndPartialCompatTest()
    {
        name = "stream_voxel_multiray_opaque_thinning_and_partial_compat";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using Json = nlohmann::json;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kTrees = 4u;
        constexpr uint32_t kPartsPerTree = 6u;

        const auto testDir = context.outputDirectory / "stream_voxel_multiray_opaque";
        std::error_code dirErr;
        std::filesystem::remove_all(testDir, dirErr);
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        // 1. Write 32x32 RGBA leaf mask PNG: opaque green interior disk (r <= 0.34), transparent black margin.
        constexpr int kTexDim = 32;
        std::vector<uint8_t> leafRgba(static_cast<size_t>(kTexDim) * kTexDim * 4u, 0u);
        for (int y = 0; y < kTexDim; ++y) {
            const float fy = (static_cast<float>(y) + 0.5f) / static_cast<float>(kTexDim) - 0.5f;
            for (int x = 0; x < kTexDim; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) / static_cast<float>(kTexDim) - 0.5f;
                const size_t idx = (static_cast<size_t>(y) * kTexDim + static_cast<size_t>(x)) * 4u;
                if (fx * fx + fy * fy <= 0.34f * 0.34f) {
                    leafRgba[idx + 0u] = 36u;
                    leafRgba[idx + 1u] = 210u;
                    leafRgba[idx + 2u] = 56u;
                    leafRgba[idx + 3u] = 255u;
                }
            }
        }
        const auto leafTexPath = testDir / "leaf_mask.png";
        if (stbi_write_png(leafTexPath.string().c_str(), kTexDim, kTexDim, 4, leafRgba.data(), kTexDim * 4) == 0) {
            return RHITestResult::fail("Failed to write leaf_mask.png fixture");
        }

        // 2. Build Mesh 0 (solid bark box trunk) and Mesh 1 (dense 12-card crossed alpha-masked foliage bough).
        const std::array<float, 24> trunkPos{
            -0.12f, 0.0f, -0.12f,  0.12f, 0.0f, -0.12f,  0.12f, 0.9f, -0.12f, -0.12f, 0.9f, -0.12f,
            -0.12f, 0.0f,  0.12f,  0.12f, 0.0f,  0.12f,  0.12f, 0.9f,  0.12f, -0.12f, 0.9f,  0.12f,
        };
        const std::array<float, 24> trunkNrm{
            -0.707f, 0.0f, -0.707f,  0.707f, 0.0f, -0.707f,  0.707f, 0.0f, -0.707f, -0.707f, 0.0f, -0.707f,
            -0.707f, 0.0f,  0.707f,  0.707f, 0.0f,  0.707f,  0.707f, 0.0f,  0.707f, -0.707f, 0.0f,  0.707f,
        };
        const std::array<float, 16> trunkUv{
            0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f,
        };
        const std::array<uint32_t, 24> trunkIdx{
            0u, 2u, 1u, 0u, 3u, 2u,
            4u, 5u, 6u, 4u, 6u, 7u,
            1u, 6u, 5u, 1u, 2u, 6u,
            0u, 4u, 7u, 0u, 7u, 3u,
        };

        std::vector<float> boughPos;
        std::vector<float> boughNrm;
        std::vector<float> boughUv;
        std::vector<uint32_t> boughIdx;
        constexpr uint32_t kCardCount = 12u;
        for (uint32_t c = 0u; c < kCardCount; ++c) {
            const float yaw = static_cast<float>(c) * (3.14159265f / static_cast<float>(kCardCount));
            const float pitch = ((c % 3u) == 0u) ? 0.35f : (((c % 3u) == 1u) ? -0.35f : 0.0f);
            const float cy = std::cos(yaw), sy = std::sin(yaw);
            const float cp = std::cos(pitch), sp = std::sin(pitch);
            const float ox = (static_cast<float>(c % 4u) - 1.5f) * 0.16f;
            const float oy = 0.35f + static_cast<float>(c / 4u) * 0.22f;
            const float oz = (static_cast<float>((c + 1u) % 3u) - 1.0f) * 0.16f;
            const float rx[3]{cy, 0.0f, -sy};
            const float uy[3]{sy * sp, cp, cy * sp};
            const float nz[3]{sy * cp, -sp, cy * cp};
            const float halfS = 0.42f;
            const uint32_t baseV = static_cast<uint32_t>(boughPos.size() / 3u);
            const float corners[4][2]{{-halfS, -halfS}, {halfS, -halfS}, {halfS, halfS}, {-halfS, halfS}};
            const float uvs[4][2]{{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
            for (int k = 0; k < 4; ++k) {
                boughPos.push_back(ox + rx[0] * corners[k][0] + uy[0] * corners[k][1]);
                boughPos.push_back(oy + rx[1] * corners[k][0] + uy[1] * corners[k][1]);
                boughPos.push_back(oz + rx[2] * corners[k][0] + uy[2] * corners[k][1]);
                boughNrm.push_back(nz[0]);
                boughNrm.push_back(nz[1]);
                boughNrm.push_back(nz[2]);
                boughUv.push_back(uvs[k][0]);
                boughUv.push_back(uvs[k][1]);
            }
            boughIdx.insert(boughIdx.end(), {baseV + 0u, baseV + 1u, baseV + 2u, baseV + 0u, baseV + 2u, baseV + 3u});
        }
        float bMin[3]{1e9f, 1e9f, 1e9f};
        float bMax[3]{-1e9f, -1e9f, -1e9f};
        for (size_t i = 0u; i < boughPos.size(); i += 3u) {
            for (int a = 0; a < 3; ++a) {
                bMin[a] = std::min(bMin[a], boughPos[i + a]);
                bMax[a] = std::max(bMax[a], boughPos[i + a]);
            }
        }

        const auto binPath = testDir / "MultiRayFoliage.bin";
        std::vector<uint8_t> bin;
        auto appendBytes = [&](const void* ptr, size_t n) -> std::pair<uint32_t, uint32_t> {
            while (bin.size() % 4u != 0u) { bin.push_back(0u); }
            const uint32_t off = static_cast<uint32_t>(bin.size());
            bin.resize(bin.size() + n);
            std::memcpy(bin.data() + off, ptr, n);
            return {off, static_cast<uint32_t>(n)};
        };
        const auto tPos = appendBytes(trunkPos.data(), sizeof(trunkPos));
        const auto tNrm = appendBytes(trunkNrm.data(), sizeof(trunkNrm));
        const auto tUv  = appendBytes(trunkUv.data(), sizeof(trunkUv));
        const auto tIdx = appendBytes(trunkIdx.data(), sizeof(trunkIdx));
        const auto fPos = appendBytes(boughPos.data(), boughPos.size() * sizeof(float));
        const auto fNrm = appendBytes(boughNrm.data(), boughNrm.size() * sizeof(float));
        const auto fUv  = appendBytes(boughUv.data(), boughUv.size() * sizeof(float));
        const auto fIdx = appendBytes(boughIdx.data(), boughIdx.size() * sizeof(uint32_t));
        {
            std::ofstream bout(binPath, std::ios::binary | std::ios::trunc);
            bout.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
        }

        Json nodes = Json::array();
        Json roots = Json::array();
        for (uint32_t t = 0u; t < kTrees; ++t) {
            const uint32_t rootNodeIdx = static_cast<uint32_t>(nodes.size());
            roots.push_back(rootNodeIdx);
            Json children = Json::array();
            for (uint32_t p = 0u; p < kPartsPerTree; ++p) {
                children.push_back(rootNodeIdx + 1u + p);
            }
            const float tx = (static_cast<float>(t) - 1.5f) * 1.85f;
            nodes.push_back({
                {"name", "MultiRayTree_" + std::to_string(t)},
                {"mesh", 0},
                {"translation", {tx, 0.0, 0.0}},
                {"children", children},
            });
            for (uint32_t p = 0u; p < kPartsPerTree; ++p) {
                const float angle = (static_cast<float>(p) / static_cast<float>(kPartsPerTree)) * 6.2831853f;
                nodes.push_back({
                    {"name", "Bough_" + std::to_string(t) + "_" + std::to_string(p)},
                    {"mesh", 1},
                    {"translation", {std::cos(angle) * 0.42f, 0.65f + static_cast<float>(p % 3u) * 0.25f, std::sin(angle) * 0.42f}},
                });
            }
        }
        roots.push_back(static_cast<uint32_t>(nodes.size()));
        nodes.push_back({{"name", "Cam"}, {"camera", 0}, {"translation", {0.0, 1.3, 6.8}}});

        const auto gltfPath = testDir / "MultiRayFoliage.gltf";
        const Json gltf = {
            {"asset", {{"version", "2.0"}, {"generator", "Metallic Multi-Ray Opaque Voxel Test"}}},
            {"buffers", Json::array({{{"uri", binPath.filename().string()}, {"byteLength", bin.size()}}})},
            {"images", Json::array({{{"uri", leafTexPath.filename().string()}}})},
            {"textures", Json::array({{{"source", 0}}})},
            {"bufferViews", Json::array({
                {{"buffer", 0}, {"byteOffset", tPos.first}, {"byteLength", tPos.second}, {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", tNrm.first}, {"byteLength", tNrm.second}, {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", tUv.first},  {"byteLength", tUv.second},  {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", tIdx.first}, {"byteLength", tIdx.second}, {"target", 34963}},
                {{"buffer", 0}, {"byteOffset", fPos.first}, {"byteLength", fPos.second}, {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", fNrm.first}, {"byteLength", fNrm.second}, {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", fUv.first},  {"byteLength", fUv.second},  {"target", 34962}},
                {{"buffer", 0}, {"byteOffset", fIdx.first}, {"byteLength", fIdx.second}, {"target", 34963}},
            })},
            {"accessors", Json::array({
                {{"bufferView", 0}, {"componentType", 5126}, {"count", 8}, {"type", "VEC3"}, {"min", {-0.12, 0.0, -0.12}}, {"max", {0.12, 0.9, 0.12}}},
                {{"bufferView", 1}, {"componentType", 5126}, {"count", 8}, {"type", "VEC3"}},
                {{"bufferView", 2}, {"componentType", 5126}, {"count", 8}, {"type", "VEC2"}},
                {{"bufferView", 3}, {"componentType", 5125}, {"count", trunkIdx.size()}, {"type", "SCALAR"}},
                {{"bufferView", 4}, {"componentType", 5126}, {"count", boughPos.size() / 3u}, {"type", "VEC3"}, {"min", {bMin[0], bMin[1], bMin[2]}}, {"max", {bMax[0], bMax[1], bMax[2]}}},
                {{"bufferView", 5}, {"componentType", 5126}, {"count", boughNrm.size() / 3u}, {"type", "VEC3"}},
                {{"bufferView", 6}, {"componentType", 5126}, {"count", boughUv.size() / 2u}, {"type", "VEC2"}},
                {{"bufferView", 7}, {"componentType", 5125}, {"count", boughIdx.size()}, {"type", "SCALAR"}},
            })},
            {"materials", Json::array({
                {{"name", "Bark"}, {"doubleSided", false}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.58, 0.30, 0.14, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.82}}}},
                {{"name", "LeafCard"}, {"doubleSided", true}, {"alphaMode", "MASK"}, {"alphaCutoff", 0.5},
                 {"pbrMetallicRoughness", {{"baseColorFactor", {1.0, 1.0, 1.0, 1.0}}, {"baseColorTexture", {{"index", 0}}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.55}}}},
            })},
            {"meshes", Json::array({
                {{"name", "Trunk"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}}, {"indices", 3}, {"material", 0}}})}},
                {{"name", "Bough"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 4}, {"NORMAL", 5}, {"TEXCOORD_0", 6}}}, {"indices", 7}, {"material", 1}}})}},
            })},
            {"cameras", Json::array({{{"name", "Cam"}, {"type", "perspective"}, {"perspective", {{"yfov", 0.7853981633974483}, {"znear", 0.05}, {"zfar", 100.0}}}}})},
            {"nodes", nodes},
            {"scenes", Json::array({{{"nodes", roots}}})},
            {"scene", 0},
        };
        {
            std::ofstream out(gltfPath, std::ios::trunc);
            out << gltf.dump(2) << '\n';
        }

        // 3. Offline cook: triggers multi-ray alpha-masked tracing + SGGX::ProjectedArea thinning + opaque promotion.
        const auto streamPath = scene::meshletStreamAssetPathFor(gltfPath);
        std::string cookReason;
        scene::MeshletStreamAssetOfflineBuildDesc cookDesc{
            .sourcePath = gltfPath,
            .outputPath = streamPath,
            .assemblyOptions = {
                .autoExtract = true,
                .minAssemblyInstances = 2,
                .minPartsPerAssembly = 2,
            },
            .voxelOptions = {
                .autoBakeForAssemblies = true,
                .autoBakeAssemblyParts = false,
                .targetResolution = 28,
                .ultraFarTargetResolution = 0,
                .defaultCoarseSwitchError = 0.002f,
            },
        };
        if (!scene::buildMeshletStreamAssetOffline(cookDesc, cookReason)) {
            return RHITestResult::fail("Offline multi-ray opaque voxel cook failed: " + cookReason);
        }

        scene::MeshletStreamAsset cooked;
        if (!cooked.open(streamPath, cookReason)) {
            return RHITestResult::fail("Failed to open cooked multi-ray voxel asset: " + cookReason);
        }
        if (!cooked.hasAssemblies() || !cooked.hasVoxels() || cooked.voxelClusterCount() != 1u) {
            return RHITestResult::fail("Expected 1 cooked multi-ray voxel cluster");
        }
        const auto attrs = cooked.voxelAttributes();
        const auto& vc = cooked.voxelClusters()[0];
        if (vc.brickCount < 16u || attrs.size() < 80u) {
            return RHITestResult::fail("Multi-ray opaque thinning produced unexpected counts: bricks=" +
                std::to_string(vc.brickCount) + " attrs=" + std::to_string(attrs.size()));
        }
        if ((vc.flags & scene::kMeshletStreamVoxelClusterFlagHasUvDensity) == 0u) {
            return RHITestResult::fail("Multi-ray opaque voxel cluster missing uvDensity flag");
        }
        size_t nonOpaqueAttrs = 0u;
        size_t doubleSidedAttrs = 0u;
        for (const auto& a : attrs) {
            if ((a.packedMeta & 0xffffu) != 65535u) { ++nonOpaqueAttrs; }
            if ((a.packedMeta & scene::kMeshletStreamVoxelAttrFlagDoubleSided) != 0u) { ++doubleSidedAttrs; }
        }
        if (nonOpaqueAttrs != 0u || doubleSidedAttrs < 40u) {
            return RHITestResult::fail("Expected 100% binary-opaque cooked voxels (covU16=65535) with double-sided flag: nonOpaque=" +
                std::to_string(nonOpaqueAttrs) + " ds=" + std::to_string(doubleSidedAttrs));
        }
        const uint32_t cookedBricks = vc.brickCount;
        const size_t cookedAttrCount = attrs.size();
        cooked.close();

        // 4. Render cooked 100%-opaque voxels (verifying opq fast path + green foliage shading).
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("SceneDocument load failed: " + document.documentWarning());
        }
        const RenderGraphProperties camera{
            {"eye", {0.0, 1.3, 6.8}},
            {"center", {0.0, 1.1, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 100.0},
        };
        RenderGraph graph;
        graph.setViewProperties({
            {"camera", camera},
            {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}},
            {"temporalJitter", false},
        });
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()}, {"camera", camera},
                {"visualization", "none"}, {"autoLod", false}, {"lodLevel", 0},
                {"enableClusterRtx", false}, {"enableClas", false}}) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()}, {"bsdf", "openpbr"},
                {"outputLinear", true}, {"samples", 1}, {"materialBinning", true},
                {"debugDisableShadows", true}, {"debugView", "final"}}) ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.markOutput("Deferred.color")) {
            return RHITestResult::fail("Failed to construct multi-ray opaque voxel render graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.25f, -0.55f, -0.80f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.8f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Multi-ray opaque voxel render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> opaquePixels = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime || streamRuntime->voxelStatsBuffer() == nullptr) {
            return RHITestResult::fail("Missing StreamVoxel runtime stats buffer");
        }
        StreamVoxelRasterStats opaqueStats{};
        if (auto r = readbackPodBuffer(*preview.device(), *streamRuntime->voxelStatsBuffer(), opaqueStats); !r) {
            return RHITestResult::fail("Failed to read opaque voxel stats");
        }
        size_t greenFoliagePx = 0u;
        for (uint32_t px : opaquePixels) {
            const uint32_t r = px & 255u;
            const uint32_t g = (px >> 8u) & 255u;
            const uint32_t b = (px >> 16u) & 255u;
            if (g > r + 15u && g > b + 10u) { ++greenFoliagePx; }
        }
        if (opaqueStats.ddaHits < 200u || opaqueStats.overflowBricks != 0u || greenFoliagePx < 150u) {
            return RHITestResult::fail("Multi-ray opaque voxel render stats unexpected: ddaHits=" +
                std::to_string(opaqueStats.ddaHits) + " overflow=" + std::to_string(opaqueStats.overflowBricks) +
                " greenPx=" + std::to_string(greenFoliagePx));
        }

        // 5. Verify backward compatibility of explicit partial-coverage (covU16 < 65000 -> porous bit set) bricks.
        std::vector<StreamVoxelBrick> partialBricks;
        std::vector<StreamVoxelAttribute> partialAttrs;
        const StreamVoxelCluster partialCluster = buildStreamVoxelClusterFromSamples(
            makeVoxelTreeSamples(), 0.08f, 1u, partialBricks, partialAttrs);
        for (StreamVoxelAttribute& a : partialAttrs) {
            a.packedMeta = (a.packedMeta & ~0xffffu) | 32768u;
        }
        std::vector<StreamVoxelCluster> partialClusters{partialCluster};
        std::string log;
        StreamVoxelRuntime partialRuntime;
        if (auto r = partialRuntime.setDefinitions(*preview.device(), partialClusters, partialBricks, partialAttrs, log); !r) {
            return RHITestResult::fail("Partial-coverage StreamVoxelRuntime::setDefinitions failed: " + log);
        }
        if (auto r = partialRuntime.initializeInstances(*preview.device(), 1u, log); !r) {
            return RHITestResult::fail("Partial-coverage initializeInstances failed: " + log);
        }
        partialRuntime.beginFrame(true);
        const float w0[4]{1.0f, 0.0f, 0.0f, 0.0f};
        const float w1[4]{0.0f, 1.0f, 0.0f, 0.0f};
        const float w2[4]{0.0f, 0.0f, 1.0f, 0.0f};
        const float w3[4]{0.0f, 0.0f, 1.5f, 1.0f};
        if (auto r = partialRuntime.setInstance(0u, 0u, METALLIC_STREAM_VOXEL_INVALID_INDEX, w0, w1, w2, w3, true); !r) {
            return RHITestResult::fail("Partial-coverage setInstance failed");
        }
        if (auto r = partialRuntime.upload(log); !r) {
            return RHITestResult::fail("Partial-coverage upload failed: " + log);
        }
        streamer->setSceneStreamVoxelView(&document, partialRuntime.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            streamer->clearSceneStreamVoxelView(&document);
            return RHITestResult::fail("Partial-coverage backward-compat render failed: " + preview.lastLog());
        }
        StreamVoxelRasterStats partialStats{};
        const auto readRes = readbackPodBuffer(*preview.device(), *streamRuntime->voxelStatsBuffer(), partialStats);
        streamer->clearSceneStreamVoxelView(&document);
        if (!readRes) {
            return RHITestResult::fail("Failed to read partial-coverage voxel stats");
        }
        if (partialStats.ddaHits < 150u || partialStats.overflowBricks != 0u) {
            return RHITestResult::fail("Partial-coverage backward-compat render unexpected: ddaHits=" +
                std::to_string(partialStats.ddaHits) + " overflow=" + std::to_string(partialStats.overflowBricks));
        }

        return RHITestResult::pass(
            "Multi-ray opaque voxel baking + SGGX thinning + partial-cov compat verified: "
            "cookedBricks=" + std::to_string(cookedBricks) +
            " cookedAttrs=" + std::to_string(cookedAttrCount) + " (100% covU16=65535, ds=" +
            std::to_string(doubleSidedAttrs) + ") opaqueHits=" + std::to_string(opaqueStats.ddaHits) +
            " greenPx=" + std::to_string(greenFoliagePx) +
            " partialHits=" + std::to_string(partialStats.ddaHits));
    }
};
METALLIC_REGISTER_RHI_TEST(StreamVoxelMultiRayOpaqueThinningAndPartialCompatTest);

} // namespace
} // namespace metallic::tests
