#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/StreamPatchSplitter.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneDocument.h"
#include "../../Shaders/Interop/StreamPatchSplit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace metallic::tests {
namespace {

using namespace metallic::render;

struct PatchSplitVertex {
    float x, y, z;
    float nx, ny, nz;
    float u, v;
};

std::vector<uint8_t> makeHeightmapRgba8(uint32_t size)
{
    std::vector<uint8_t> pixels(size * size * 4u, 255u);
    for (uint32_t y = 0u; y < size; ++y) {
        for (uint32_t x = 0u; x < size; ++x) {
            const size_t i = (size_t(y) * size + x) * 4u;
            const double fx = double(x) * 6.283185307179586 / double(size);
            const double fy = double(y) * 6.283185307179586 / double(size);
            const uint8_t h = static_cast<uint8_t>(std::lround(127.5 + 110.0 * std::sin(fx) * std::sin(fy)));
            pixels[i + 0u] = h;
            pixels[i + 1u] = h;
            pixels[i + 2u] = h;
            pixels[i + 3u] = 255u;
        }
    }
    return pixels;
}

bool writeAdaptivePatchSplitFixture(const std::filesystem::path& gltfPath)
{
    using Json = nlohmann::json;

    // Mesh 0: Large 2-triangle displaced quad [-3..3] x [-3..3] at z = 0.
    // Mesh 1: Opaque non-displaced occluder quad [-1.1..1.1] x [-1.1..1.1] at z = 0 (moved per frame).
    const std::vector<PatchSplitVertex> vertices = {
        // Mesh 0 (vertices 0..3)
        {-3.0f, -3.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
        { 3.0f, -3.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f},
        { 3.0f,  3.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f},
        {-3.0f,  3.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f},
        // Mesh 1 (vertices 4..7)
        {-1.1f, -1.1f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
        { 1.1f, -1.1f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f},
        { 1.1f,  1.1f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f},
        {-1.1f,  1.1f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f},
    };
    const std::vector<uint32_t> indices = {0u, 1u, 2u, 0u, 2u, 3u};

    auto binPath = gltfPath;
    binPath.replace_extension(".bin");
    std::ofstream bin(binPath, std::ios::binary);
    if (!bin) { return false; }
    bin.write(reinterpret_cast<const char*>(vertices.data()),
        static_cast<std::streamsize>(vertices.size() * sizeof(PatchSplitVertex)));
    bin.write(reinterpret_cast<const char*>(indices.data()),
        static_cast<std::streamsize>(indices.size() * sizeof(uint32_t)));
    bin.close();

    const size_t mesh0Bytes = 4u * sizeof(PatchSplitVertex);
    const size_t mesh1Offset = mesh0Bytes;
    const size_t mesh1Bytes = 4u * sizeof(PatchSplitVertex);
    const size_t indexOffset = mesh0Bytes + mesh1Bytes;
    const size_t indexBytes = indices.size() * sizeof(uint32_t);

    Json displacedMat = {
        {"name", "DisplacedMat"},
        {"doubleSided", true},
        {"pbrMetallicRoughness", {
            {"baseColorFactor", {0.75, 0.75, 0.75, 1.0}},
            {"metallicFactor", 0.0},
            {"roughnessFactor", 0.9},
        }},
        {"extras", {
            {"METALLIC_displacement", {
                {"magnitude", 0.30},
                {"center", 0.5},
                {"texture", {{"index", 0}}},
            }},
        }},
    };
    Json occluderMat = {
        {"name", "OccluderMat"},
        {"doubleSided", true},
        {"pbrMetallicRoughness", {
            {"baseColorFactor", {0.2, 0.4, 0.8, 1.0}},
            {"metallicFactor", 0.0},
            {"roughnessFactor", 0.8},
        }},
    };

    Json doc = {
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", Json::array({{{"nodes", {0, 1}}}})},
        {"nodes", Json::array({
            {{"name", "DisplacedQuad"}, {"mesh", 0}},
            {{"name", "OccluderWall"}, {"mesh", 1}, {"translation", {0.0, 0.0, 50.0}}},
        })},
        {"meshes", Json::array({
            {{"primitives", Json::array({{
                {"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}},
                {"indices", 6},
                {"material", 0},
            }})}},
            {{"primitives", Json::array({{
                {"attributes", {{"POSITION", 3}, {"NORMAL", 4}, {"TEXCOORD_0", 5}}},
                {"indices", 6},
                {"material", 1},
            }})}},
        })},
        {"buffers", Json::array({{
            {"uri", binPath.filename().string()},
            {"byteLength", indexOffset + indexBytes},
        }})},
        {"bufferViews", Json::array({
            {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", mesh0Bytes}, {"byteStride", sizeof(PatchSplitVertex)}},
            {{"buffer", 0}, {"byteOffset", mesh1Offset}, {"byteLength", mesh1Bytes}, {"byteStride", sizeof(PatchSplitVertex)}},
            {{"buffer", 0}, {"byteOffset", indexOffset}, {"byteLength", indexBytes}},
        })},
        {"accessors", Json::array({
            // Mesh 0
            {{"bufferView", 0}, {"byteOffset", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-3.0, -3.0, -0.2}}, {"max", {3.0, 3.0, 0.2}}},
            {{"bufferView", 0}, {"byteOffset", 12}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
            {{"bufferView", 0}, {"byteOffset", 24}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
            // Mesh 1
            {{"bufferView", 1}, {"byteOffset", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-1.1, -1.1, -0.05}}, {"max", {1.1, 1.1, 0.05}}},
            {{"bufferView", 1}, {"byteOffset", 12}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
            {{"bufferView", 1}, {"byteOffset", 24}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
            // Shared quad indices
            {{"bufferView", 2}, {"byteOffset", 0}, {"componentType", 5125}, {"count", 6}, {"type", "SCALAR"}},
        })},
        {"images", Json::array({{{"uri", "Height.png"}}})},
        {"textures", Json::array({{{"source", 0}}})},
        {"materials", Json::array({displacedMat, occluderMat})},
    };

    std::ofstream gltf(gltfPath);
    if (!gltf) { return false; }
    gltf << doc.dump(2);
    gltf.close();
    return bin.good() && gltf.good();
}

// ============================================================================
// Test 1: CPU ABI Layout & Niessner-Loop 2021 Cone Displacement Bounds
// ============================================================================
class StreamPatchSplitABIAndConeBoundsTest final : public RHITest {
public:
    StreamPatchSplitABIAndConeBoundsTest()
    {
        type = RHITestType::Resource;
        name = "stream_patch_split_abi_and_cone_bounds";
    }

    RHITestResult run(RHITestContext&) override
    {
        if (sizeof(StreamSplitPatch) != 16u ||
            sizeof(StreamVisibleLeafPatch) != 24u ||
            sizeof(StreamPatchSplitStats) != 64u ||
            sizeof(StreamPatchSplitPush) != 112u ||
            sizeof(StreamPatchDiceStats) != 32u ||
            sizeof(StreamPatchDicePush) != 96u ||
            sizeof(StreamPatchVSMWorkItem) != 48u ||
            sizeof(StreamPatchVSMStats) != 32u ||
            sizeof(StreamPatchVSMPush) != 128u) {
            return RHITestResult::fail("Unexpected StreamPatchSplit/Dice/VSM ABI struct sizes");
        }

        // Case A: Degenerate flat normal cone (coneCos = 1.0 along +Z) -> zero X/Y bloat!
        {
            const float coneCenter[3] = {0.0f, 0.0f, 1.0f};
            float bMin[3] = {-1.0f, -1.0f, 0.0f};
            float bMax[3] = { 1.0f,  1.0f, 0.0f};
            cpuStreamPatchDisplaceBounds(coneCenter, 1.0f, -0.2f, 0.5f, bMin, bMax);
            if (std::fabs(bMin[0] - (-1.0f)) > 1e-5f || std::fabs(bMax[0] - 1.0f) > 1e-5f ||
                std::fabs(bMin[1] - (-1.0f)) > 1e-5f || std::fabs(bMax[1] - 1.0f) > 1e-5f ||
                std::fabs(bMin[2] - (-0.2f)) > 1e-5f || std::fabs(bMax[2] - 0.5f) > 1e-5f) {
                return RHITestResult::fail("Flat cone displacement bounds bloated X/Y or missed Z");
            }
        }

        // Case B: 45-degree normal cone along +Z -> strictly tighter than naive +-0.5 cube in X/Y,
        // yet conservatively encloses 100% of sampled unit vectors in the cone.
        auto verifyConservativeEnclosure = [](const float (&axis)[3], float halfAngleRad, float dMin, float dMax,
            float (&outMin)[3], float (&outMax)[3], std::string& err) -> bool {
            const float len = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
            const float c[3] = {axis[0] / len, axis[1] / len, axis[2] / len};
            const float coneCos = std::cos(halfAngleRad);
            outMin[0] = outMin[1] = outMin[2] = 0.0f;
            outMax[0] = outMax[1] = outMax[2] = 0.0f;
            cpuStreamPatchDisplaceBounds(c, coneCos, dMin, dMax, outMin, outMax);

            // Fibonacci sphere sampling to verify 100% enclosure over the cone cap.
            constexpr int kSamples = 4096;
            constexpr float kGolden = 2.399963229728653f;
            for (int i = 0; i < kSamples; ++i) {
                const float z = 1.0f - (2.0f * (float(i) + 0.5f)) / float(kSamples);
                const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
                const float phi = float(i) * kGolden;
                const float n[3] = {r * std::cos(phi), r * std::sin(phi), z};
                const float dotVal = n[0] * c[0] + n[1] * c[1] + n[2] * c[2];
                if (dotVal < coneCos + 1e-5f) { continue; }
                for (float d : {dMin, dMax}) {
                    for (int a = 0; a < 3; ++a) {
                        const float p = n[a] * d;
                        if (p < outMin[a] - 1e-4f || p > outMax[a] + 1e-4f) {
                            err = "Sampled displaced point escaped cone bounds on axis " + std::to_string(a);
                            return false;
                        }
                    }
                }
            }
            return true;
        };

        std::string err;
        float bMin[3]{}, bMax[3]{};
        const float axisZ[3] = {0.0f, 0.0f, 1.0f};
        if (!verifyConservativeEnclosure(axisZ, 0.78539816f, -0.2f, 0.5f, bMin, bMax, err)) {
            return RHITestResult::fail("45-deg +Z cone failed: " + err);
        }
        // Tightness check: sin(45 deg) * 0.5 ~= 0.35355 < 0.45 (strictly tighter than naive 0.5 cube).
        if (bMax[0] >= 0.40f || bMax[1] >= 0.40f || bMin[0] <= -0.40f || bMin[1] <= -0.40f) {
            return RHITestResult::fail("45-deg cone bounds were not tighter than naive cube");
        }

        const float axisTilted[3] = {-0.4f, -0.7f, 0.5f};
        if (!verifyConservativeEnclosure(axisTilted, 0.52359878f, -0.35f, 0.25f, bMin, bMax, err)) {
            return RHITestResult::fail("30-deg tilted cone failed: " + err);
        }

        return RHITestResult::pass(
            "ABI verified (16/24/64/112 B) and Niessner-Loop cone displacement bounds are both tight and 100% conservative");
    }
};

// ============================================================================
// Test 2: End-to-End GPU Recursive Ping-Pong Patch Split, Frustum & HZB Culling
// ============================================================================
class StreamPatchSplitGPUTest final : public RHITest {
public:
    StreamPatchSplitGPUTest()
    {
        type = RHITestType::Rendering;
        name = "stream_patch_split_recursive_frustum_and_hzb";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::error_code ec;
        const auto root = std::filesystem::absolute(context.outputDirectory / name, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }
        std::filesystem::create_directories(root, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }

        std::string log;
        constexpr uint32_t kHeightSize = 65u;
        const auto heightPixels = makeHeightmapRgba8(kHeightSize);
        if (!saveRgba8Png(root / "Height.png", heightPixels.data(), kHeightSize, kHeightSize, log)) {
            return RHITestResult::fail("Failed to save Height.png: " + log);
        }

        const auto gltfPath = root / "AdaptivePatchSplit.gltf";
        if (!writeAdaptivePatchSplitFixture(gltfPath)) {
            return RHITestResult::fail("Failed to write AdaptivePatchSplit.gltf fixture");
        }
        if (!scene::buildMeshletStreamAssetOffline({.sourcePath = gltfPath}, log)) {
            return RHITestResult::fail("Failed to build meshlet stream asset: " + log);
        }

        scene::SceneDocument document;
        if (!document.load(gltfPath)) {
            return RHITestResult::fail("Failed to load scene document: " + document.lastLoadResult().error);
        }

        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;

        RenderGraph graph;
        const nlohmann::json camera = {
            {"eye", {0.0, 0.0, 2.2}},
            {"center", {0.0, 0.0, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 60.0},
            {"znear", 0.05},
            {"zfar", 50.0},
            {"temporalJitter", false},
        };
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()},
                {"camera", camera},
                {"visualization", "coverage"},
                {"autoLod", false},
                {"lodLevel", 0},
                {"temporalJitter", false},
                {"hybridRaster", false},
                {"tessellation", true},
                {"tessellationEdgePixels", 4.0},
                {"tessellationMaxFactor", 4},
                {"tessellationMaxSplitDepth", 3},
                {"adaptivePatchSplit", true},
                {"adaptivePatchMaxSplitDepth", 5},
                {"adaptivePatchEnableFrustumCull", true},
                {"adaptivePatchEnableHzbCull", true},
                {"adaptivePatchApplyConeBounds", true},
                {"adaptivePatchSoftwareMaxPixels", 32.0},
                {"enableClusterRtx", false},
                {"enableClas", false},
            }) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()},
                {"lightingMode", "realtime"},
                {"debugView", "baseColor"},
                {"materialBinning", true},
                {"accumulate", false},
            }) ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.markOutput("Deferred.color")) {
            return RHITestResult::fail("Failed to build Adaptive Patch Split render graph");
        }
        const uint32_t vbufferId = graph.findNode("VBuffer")->id;

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.setEnvironment({.enabled = false});
        const auto initResult = metallic::tests::initializeSharedPreview(
            preview, context.enableValidation, true, false, false);
        if (hasError(initResult, Error::Unsupported)) {
            return RHITestResult::skip("Requires mesh shaders and bindless");
        }
        if (!initResult) {
            return RHITestResult::fail("Preview init failed: " + preview.lastLog());
        }

        auto readStats = [&](MeshletStreamRuntime& runtime, StreamPatchSplitStats& outStats) -> bool {
            Buffer* statsBuf = runtime.patchSplitStatsBuffer();
            if (statsBuf == nullptr) { return false; }
            Device* device = preview.device();
            Queue* q = device ? device->getQueue(QueueType::Graphics) : nullptr;
            if (!device || !q) { return false; }
            auto rb = device->createBuffer({
                .size = sizeof(StreamPatchSplitStats),
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
            });
            auto pool = device->createCommandPool(*q);
            if (!rb || !pool) { return false; }
            auto cmdRes = (*pool)->createCommandBuffer();
            if (!cmdRes) { return false; }
            CommandBuffer& cmd = **cmdRes;
            if (!cmd.begin()) { return false; }
            auto src = statsBuf->slice({0u, sizeof(StreamPatchSplitStats)});
            auto dst = (*rb)->slice({0u, sizeof(StreamPatchSplitStats)});
            if (!src || !dst) { return false; }
            if (!cmd.copyBuffer(*src, *dst)) { return false; }
            if (!cmd.end()) { return false; }
            CommandBuffer* cmds[] = {&cmd};
            if (!q->submit({.commandBuffers = cmds}) || !q->waitIdle()) { return false; }
            (*rb)->invalidate();
            void* mapped = (*rb)->map();
            if (!mapped) { return false; }
            std::memcpy(&outStats, mapped, sizeof(StreamPatchSplitStats));
            (*rb)->unmap();
            return true;
        };

        // Phase A: Unoccluded displaced quad (occluder parked behind camera at z = 50.0).
        // Prime 2 frames so stream residency and HZB are ready.
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
                if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
                return RHITestResult::fail("Phase A render failed: " + preview.lastLog());
            }
        }
        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamer || !streamRuntime) {
            return RHITestResult::fail("Missing StreamerSubsystem or active MeshletStreamRuntime");
        }

        StreamPatchSplitStats unoccludedStats{};
        if (!readStats(*streamRuntime, unoccludedStats)) {
            return RHITestResult::fail("Failed to read back Phase A StreamPatchSplitStats");
        }

        if (unoccludedStats.seededRootPatches != 2u) {
            return RHITestResult::fail(
                "Expected 2 seeded root patches for displaced quad, got " +
                std::to_string(unoccludedStats.seededRootPatches));
        }
        if (unoccludedStats.maxDepthReached < 4u) {
            return RHITestResult::fail(
                "Expected GPU Ping-Pong split depth >= 4 (exceeding legacy cap 3), got " +
                std::to_string(unoccludedStats.maxDepthReached));
        }
        if (unoccludedStats.splitInteriorPatches == 0u ||
            unoccludedStats.frustumCulledPatches == 0u ||
            unoccludedStats.visibleLeafPatches < 20u ||
            unoccludedStats.softwareDiceLeaves == 0u ||
            (unoccludedStats.softwareDiceLeaves + unoccludedStats.hardwareMeshLeaves) != unoccludedStats.visibleLeafPatches ||
            unoccludedStats.totalDicedTriangles < 200u ||
            unoccludedStats.queueOverflowCount != 0u) {
            return RHITestResult::fail(
                "Phase A stats invariant failed: seeded=" + std::to_string(unoccludedStats.seededRootPatches) +
                " candidates=" + std::to_string(unoccludedStats.candidatePatches) +
                " frustumCulled=" + std::to_string(unoccludedStats.frustumCulledPatches) +
                " interior=" + std::to_string(unoccludedStats.splitInteriorPatches) +
                " leaves=" + std::to_string(unoccludedStats.visibleLeafPatches) +
                " swDice=" + std::to_string(unoccludedStats.softwareDiceLeaves) +
                " hwMesh=" + std::to_string(unoccludedStats.hardwareMeshLeaves) +
                " dicedTris=" + std::to_string(unoccludedStats.totalDicedTriangles) +
                " maxDepth=" + std::to_string(unoccludedStats.maxDepthReached) +
                " overflow=" + std::to_string(unoccludedStats.queueOverflowCount));
        }

        // Phase B: Move opaque foreground occluder wall to z = 0.85 (in front of the displaced quad center).
        float4x4 occluderTransform = float4x4::Identity();
        occluderTransform.SetupByTranslation(float3(0.0f, 0.0f, 0.85f));
        if (!document.setNodeLocalMatrix(1u, occluderTransform)) {
            return RHITestResult::fail("Failed to move occluder wall in front of displaced quad");
        }
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
                return RHITestResult::fail("Phase B occluded render failed: " + preview.lastLog());
            }
        }
        StreamPatchSplitStats occludedStats{};
        if (!readStats(*streamRuntime, occludedStats)) {
            return RHITestResult::fail("Failed to read back Phase B StreamPatchSplitStats");
        }
        if (occludedStats.seededRootPatches != 2u ||
            occludedStats.hzbOccludedPatches == 0u ||
            occludedStats.occludedQueueCount != occludedStats.hzbOccludedPatches ||
            occludedStats.visibleLeafPatches >= unoccludedStats.visibleLeafPatches ||
            occludedStats.queueOverflowCount != 0u) {
            return RHITestResult::fail(
                "Phase B HZB occlusion check failed: seeded=" + std::to_string(occludedStats.seededRootPatches) +
                " hzbOccluded=" + std::to_string(occludedStats.hzbOccludedPatches) +
                " occludedQueue=" + std::to_string(occludedStats.occludedQueueCount) +
                " leavesOccluded=" + std::to_string(occludedStats.visibleLeafPatches) +
                " leavesUnoccluded=" + std::to_string(unoccludedStats.visibleLeafPatches) +
                " overflow=" + std::to_string(occludedStats.queueOverflowCount));
        }

        // Phase C: Disable per-patch HZB culling with the same foreground occluder -> leaves must recover.
        if (!graph.setNodeRuntimeProperty(vbufferId, "adaptivePatchEnableHzbCull", false)) {
            return RHITestResult::fail("Failed to toggle adaptivePatchEnableHzbCull=false");
        }
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Phase C HZB-off render failed: " + preview.lastLog());
        }
        StreamPatchSplitStats noHzbStats{};
        if (!readStats(*streamRuntime, noHzbStats)) {
            return RHITestResult::fail("Failed to read back Phase C StreamPatchSplitStats");
        }
        if (noHzbStats.hzbOccludedPatches != 0u ||
            noHzbStats.visibleLeafPatches <= occludedStats.visibleLeafPatches) {
            return RHITestResult::fail(
                "Phase C HZB-off recovery check failed: hzbOccluded=" + std::to_string(noHzbStats.hzbOccludedPatches) +
                " leavesNoHzb=" + std::to_string(noHzbStats.visibleLeafPatches) +
                " leavesOccluded=" + std::to_string(occludedStats.visibleLeafPatches));
        }

        return RHITestResult::pass(
            "GPU Ping-Pong Patch Split verified: maxDepth=" + std::to_string(unoccludedStats.maxDepthReached) +
            " frustumCulled=" + std::to_string(unoccludedStats.frustumCulledPatches) +
            " leaves(unoccluded=" + std::to_string(unoccludedStats.visibleLeafPatches) +
            " [sw=" + std::to_string(unoccludedStats.softwareDiceLeaves) +
            ",hw=" + std::to_string(unoccludedStats.hardwareMeshLeaves) +
            "], occluded=" + std::to_string(occludedStats.visibleLeafPatches) +
            ", hzbCulled=" + std::to_string(occludedStats.hzbOccludedPatches) +
            ", noHzb=" + std::to_string(noHzbStats.visibleLeafPatches) +
            ") dicedTris=" + std::to_string(unoccludedStats.totalDicedTriangles));
    }
};

// ============================================================================
// Test 3: Phase 2 SW Micropoly Compute Dice + HW Mesh Hybrid Visual Parity
// ============================================================================
class StreamPatchDiceSWHWVisualParityTest final : public RHITest {
public:
    StreamPatchDiceSWHWVisualParityTest()
    {
        type = RHITestType::Rendering;
        name = "stream_patch_dice_sw_hw_visual_parity";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::error_code ec;
        const auto root = std::filesystem::absolute(context.outputDirectory / name, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }
        std::filesystem::create_directories(root, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }

        std::string log;
        constexpr uint32_t kHeightSize = 65u;
        std::vector<uint8_t> heightPixels(kHeightSize * kHeightSize * 4u, 255u);
        for (uint32_t y = 0u; y < kHeightSize; ++y) {
            for (uint32_t x = 0u; x < kHeightSize; ++x) {
                const size_t i = (size_t(y) * kHeightSize + x) * 4u;
                const double fx = double(x) * 6.283185307179586 / double(kHeightSize);
                const double fy = double(y) * 6.283185307179586 / double(kHeightSize);
                heightPixels[i + 0u] = static_cast<uint8_t>(std::lround(127.5 + 100.0 * std::sin(fx) * std::sin(fy)));
                heightPixels[i + 1u] = static_cast<uint8_t>((x * 255u) / (kHeightSize - 1u));
                heightPixels[i + 2u] = static_cast<uint8_t>((y * 255u) / (kHeightSize - 1u));
                heightPixels[i + 3u] = 255u;
            }
        }
        if (!saveRgba8Png(root / "Height.png", heightPixels.data(), kHeightSize, kHeightSize, log)) {
            return RHITestResult::fail("Failed to save Height.png: " + log);
        }

        // Build displaced undulating surface + movable foreground non-displaced occluder.
        const auto gltfPath = root / "AdaptivePatchDice.gltf";
        {
            using Json = nlohmann::json;
            const std::vector<PatchSplitVertex> vertices = {
                {-1.5f, -1.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
                { 1.5f, -1.5f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f},
                { 1.5f,  1.5f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f},
                {-1.5f,  1.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f},
                {-0.85f, -0.85f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
                { 0.85f, -0.85f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f},
                { 0.85f,  0.85f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f},
                {-0.85f,  0.85f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f},
            };
            const std::vector<uint32_t> indices = {0u, 1u, 2u, 0u, 2u, 3u};
            auto binPath = gltfPath;
            binPath.replace_extension(".bin");
            std::ofstream bin(binPath, std::ios::binary);
            if (!bin) { return RHITestResult::fail("Failed to open binary fixture"); }
            bin.write(reinterpret_cast<const char*>(vertices.data()),
                static_cast<std::streamsize>(vertices.size() * sizeof(PatchSplitVertex)));
            bin.write(reinterpret_cast<const char*>(indices.data()),
                static_cast<std::streamsize>(indices.size() * sizeof(uint32_t)));
            bin.close();

            const size_t meshBytes = 4u * sizeof(PatchSplitVertex);
            const size_t indexOffset = 2u * meshBytes;
            const size_t indexBytes = indices.size() * sizeof(uint32_t);

            Json displacedMat = {
                {"name", "DisplacedSurface"},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {
                    {"baseColorTexture", {{"index", 0}}},
                    {"metallicFactor", 0.0},
                    {"roughnessFactor", 1.0},
                }},
                {"extras", {
                    {"METALLIC_displacement", {
                        {"magnitude", 0.40},
                        {"center", 0.5},
                        {"texture", {{"index", 0}}},
                    }},
                }},
            };
            Json occluderMat = {
                {"name", "BlueOccluder"},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {
                    {"baseColorFactor", {0.05, 0.25, 0.95, 1.0}},
                    {"metallicFactor", 0.0},
                    {"roughnessFactor", 0.9},
                }},
            };
            Json doc = {
                {"asset", {{"version", "2.0"}}},
                {"scene", 0},
                {"scenes", Json::array({{{"nodes", {0, 1}}}})},
                {"nodes", Json::array({
                    {{"name", "DisplacedSurface"}, {"mesh", 0}},
                    {{"name", "BlueOccluder"}, {"mesh", 1}, {"translation", {0.0, 0.0, 50.0}}},
                })},
                {"meshes", Json::array({
                    {{"primitives", Json::array({{
                        {"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}},
                        {"indices", 6}, {"material", 0},
                    }})}},
                    {{"primitives", Json::array({{
                        {"attributes", {{"POSITION", 3}, {"NORMAL", 4}, {"TEXCOORD_0", 5}}},
                        {"indices", 6}, {"material", 1},
                    }})}},
                })},
                {"buffers", Json::array({{{"uri", binPath.filename().string()}, {"byteLength", indexOffset + indexBytes}}})},
                {"bufferViews", Json::array({
                    {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", meshBytes}, {"byteStride", sizeof(PatchSplitVertex)}},
                    {{"buffer", 0}, {"byteOffset", meshBytes}, {"byteLength", meshBytes}, {"byteStride", sizeof(PatchSplitVertex)}},
                    {{"buffer", 0}, {"byteOffset", indexOffset}, {"byteLength", indexBytes}},
                })},
                {"accessors", Json::array({
                    {{"bufferView", 0}, {"byteOffset", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-1.5, -1.5, -0.3}}, {"max", {1.5, 1.5, 0.3}}},
                    {{"bufferView", 0}, {"byteOffset", 12}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
                    {{"bufferView", 0}, {"byteOffset", 24}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
                    {{"bufferView", 1}, {"byteOffset", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-0.85, -0.85, -0.05}}, {"max", {0.85, 0.85, 0.05}}},
                    {{"bufferView", 1}, {"byteOffset", 12}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
                    {{"bufferView", 1}, {"byteOffset", 24}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
                    {{"bufferView", 2}, {"byteOffset", 0}, {"componentType", 5125}, {"count", 6}, {"type", "SCALAR"}},
                })},
                {"images", Json::array({{{"uri", "Height.png"}}})},
                {"textures", Json::array({{{"source", 0}}})},
                {"materials", Json::array({displacedMat, occluderMat})},
            };
            std::ofstream gltf(gltfPath);
            gltf << doc.dump(2);
            gltf.close();
            if (!gltf.good()) { return RHITestResult::fail("Failed to write AdaptivePatchDice.gltf"); }
        }
        if (!scene::buildMeshletStreamAssetOffline({.sourcePath = gltfPath}, log)) {
            return RHITestResult::fail("Failed to build stream asset: " + log);
        }

        scene::SceneDocument document;
        if (!document.load(gltfPath)) {
            return RHITestResult::fail("Failed to load scene document: " + document.lastLoadResult().error);
        }

        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;

        // Angled camera so near patches are larger (HW Mesh) and far patches are smaller (SW Dice),
        // and height displacement strongly alters silhouettes & shading normals.
        const nlohmann::json camera = {
            {"eye", {0.0, -1.65, 2.55}},
            {"center", {0.0, 0.0, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 55.0},
            {"znear", 0.05},
            {"zfar", 40.0},
            {"temporalJitter", false},
        };

        RenderGraph graph;
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()},
                {"camera", camera},
                {"visualization", "coverage"},
                {"autoLod", false},
                {"lodLevel", 0},
                {"temporalJitter", false},
                {"hybridRaster", false},
                {"tessellation", true},
                {"tessellationEdgePixels", 4.0},
                {"tessellationMaxFactor", 4},
                {"tessellationMaxSplitDepth", 3},
                {"adaptivePatchSplit", false},
                {"adaptivePatchRaster", false},
                {"adaptivePatchMaxSplitDepth", 3},
                {"adaptivePatchEnableFrustumCull", true},
                {"adaptivePatchEnableHzbCull", true},
                {"adaptivePatchApplyConeBounds", true},
                {"adaptivePatchSoftwareMaxPixels", 1024.0},
                {"enableClusterRtx", false},
                {"enableClas", false},
            }) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()},
                {"lightingMode", "realtime"},
                {"debugView", "baseColor"},
                {"materialBinning", true},
                {"accumulate", false},
            }) ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.markOutput("Deferred.color")) {
            return RHITestResult::fail("Failed to build Phase 2 render graph");
        }
        const uint32_t vbufferId = graph.findNode("VBuffer")->id;
        const uint32_t deferredId = graph.findNode("Deferred")->id;

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.setEnvironment({.enabled = false});
        const auto initResult = metallic::tests::initializeSharedPreview(
            preview, context.enableValidation, true, false, false);
        if (hasError(initResult, Error::Unsupported)) {
            return RHITestResult::skip("Requires mesh shaders and bindless");
        }
        if (!initResult) {
            return RHITestResult::fail("Preview init failed: " + preview.lastLog());
        }

        auto readBufferStruct = [&]<typename T>(Buffer* buf, T& outVal) -> bool {
            if (buf == nullptr) { return false; }
            Device* device = preview.device();
            Queue* q = device ? device->getQueue(QueueType::Graphics) : nullptr;
            if (!device || !q) { return false; }
            auto rb = device->createBuffer({
                .size = sizeof(T),
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
            });
            auto pool = device->createCommandPool(*q);
            if (!rb || !pool) { return false; }
            auto cmdRes = (*pool)->createCommandBuffer();
            if (!cmdRes) { return false; }
            CommandBuffer& cmd = **cmdRes;
            if (!cmd.begin()) { return false; }
            auto src = buf->slice({0u, sizeof(T)});
            auto dst = (*rb)->slice({0u, sizeof(T)});
            if (!src || !dst || !cmd.copyBuffer(*src, *dst) || !cmd.end()) { return false; }
            CommandBuffer* cmds[] = {&cmd};
            if (!q->submit({.commandBuffers = cmds}) || !q->waitIdle()) { return false; }
            (*rb)->invalidate();
            void* mapped = (*rb)->map();
            if (!mapped) { return false; }
            std::memcpy(&outVal, mapped, sizeof(T));
            (*rb)->unmap();
            return true;
        };

        auto renderView = [&](const char* debugView, std::vector<uint32_t>& outPixels) -> bool {
            if (!graph.setNodeRuntimeProperty(deferredId, "debugView", debugView)) { return false; }
            for (uint32_t i = 0u; i < 2u; ++i) {
                if (!preview.render(graph, kWidth, kHeight, "Deferred.color", true)) { return false; }
            }
            outPixels = preview.pixels();
            return outPixels.size() == size_t(kWidth) * kHeight;
        };

        auto compareFrames = [&](const std::vector<uint32_t>& ref, const std::vector<uint32_t>& actual,
                                 const char* label, std::string& err) -> bool {
            size_t covered = 0u, outliers = 0u;
            uint64_t absDiffSum = 0u;
            for (size_t i = 0u; i < ref.size(); ++i) {
                covered += (ref[i] & 0xffffffu) != 0u;
                int maxCh = 0;
                for (uint32_t shift : {0u, 8u, 16u}) {
                    const int d = std::abs(int((ref[i] >> shift) & 255u) - int((actual[i] >> shift) & 255u));
                    absDiffSum += uint64_t(d);
                    maxCh = std::max(maxCh, d);
                }
                outliers += (maxCh > 12);
            }
            const double meanDiff = double(absDiffSum) / double(ref.size() * 3u);
            if (covered < 10000u || meanDiff > 2.5 || outliers > ref.size() / 40u) {
                err = std::string(label) + " mismatch vs legacy reference: covered=" + std::to_string(covered) +
                    " meanDiff=" + std::to_string(meanDiff) + " outliers=" + std::to_string(outliers);
                return false;
            }
            return true;
        };

        // 1. Capture Legacy Tessellation reference (baseColor + shadingNormal).
        std::vector<uint32_t> refBaseColor, refNormal;
        if (!renderView("baseColor", refBaseColor) || !renderView("shadingNormal", refNormal)) {
            return RHITestResult::fail("Legacy tessellation reference render failed: " + preview.lastLog());
        }

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamer || !streamRuntime) {
            return RHITestResult::fail("Missing StreamerSubsystem or active MeshletStreamRuntime");
        }

        // Enable Phase 2 Adaptive Patch Rasterization (bypasses legacy displaced Task/Mesh!).
        if (!graph.setNodeRuntimeProperty(vbufferId, "adaptivePatchRaster", true)) {
            return RHITestResult::fail("Failed to enable adaptivePatchRaster");
        }

        // 2. Mode A: Pure SW Micropoly Compute Dice (swMaxPx = 1024 -> all leaves SW).
        if (!graph.setNodeRuntimeProperty(vbufferId, "adaptivePatchSoftwareMaxPixels", 1024.0f)) {
            return RHITestResult::fail("Failed to set swMaxPx=1024");
        }
        std::vector<uint32_t> swBaseColor, swNormal;
        if (!renderView("baseColor", swBaseColor) || !renderView("shadingNormal", swNormal)) {
            return RHITestResult::fail("Pure SW Dice render failed: " + preview.lastLog());
        }
        StreamPatchDiceStats swStats{};
        if (!readBufferStruct(streamRuntime->patchDiceStatsBuffer(), swStats)) {
            return RHITestResult::fail("Failed to read SW Dice stats");
        }
        if (swStats.swLeafCount == 0u || swStats.hwLeafCount != 0u ||
            swStats.swDicedTriangles == 0u || swStats.swRasterizedTriangles == 0u ||
            swStats.swResolvedPixels < 5000u) {
            return RHITestResult::fail(
                "Pure SW Dice routing check failed: swLeaves=" + std::to_string(swStats.swLeafCount) +
                " hwLeaves=" + std::to_string(swStats.hwLeafCount) +
                " swDicedTris=" + std::to_string(swStats.swDicedTriangles) +
                " swRasterTris=" + std::to_string(swStats.swRasterizedTriangles) +
                " swResolvedPx=" + std::to_string(swStats.swResolvedPixels));
        }
        std::string cmpErr;
        if (!compareFrames(refBaseColor, swBaseColor, "PureSW/baseColor", cmpErr) ||
            !compareFrames(refNormal, swNormal, "PureSW/shadingNormal", cmpErr)) {
            return RHITestResult::fail(cmpErr);
        }

        // 3. Mode B: Pure HW Mesh Hybrid (swMaxPx = 1 -> all leaves HW Mesh).
        if (!graph.setNodeRuntimeProperty(vbufferId, "adaptivePatchSoftwareMaxPixels", 1.0f)) {
            return RHITestResult::fail("Failed to set swMaxPx=1");
        }
        std::vector<uint32_t> hwBaseColor, hwNormal;
        if (!renderView("baseColor", hwBaseColor) || !renderView("shadingNormal", hwNormal)) {
            return RHITestResult::fail("Pure HW Mesh Hybrid render failed: " + preview.lastLog());
        }
        StreamPatchDiceStats hwStats{};
        if (!readBufferStruct(streamRuntime->patchDiceStatsBuffer(), hwStats)) {
            return RHITestResult::fail("Failed to read HW Mesh stats");
        }
        if (hwStats.hwLeafCount == 0u || hwStats.swLeafCount != 0u ||
            hwStats.hwDicedTriangles == 0u || hwStats.swResolvedPixels != 0u) {
            return RHITestResult::fail(
                "Pure HW Mesh routing check failed: swLeaves=" + std::to_string(hwStats.swLeafCount) +
                " hwLeaves=" + std::to_string(hwStats.hwLeafCount) +
                " hwDicedTris=" + std::to_string(hwStats.hwDicedTriangles) +
                " swResolvedPx=" + std::to_string(hwStats.swResolvedPixels));
        }
        if (!compareFrames(refBaseColor, hwBaseColor, "PureHW/baseColor", cmpErr) ||
            !compareFrames(refNormal, hwNormal, "PureHW/shadingNormal", cmpErr)) {
            return RHITestResult::fail(cmpErr);
        }

        // 4. Mode C: Simultaneous Mixed SW Micropoly Dice + HW Mesh Hybrid (seam parity check!).
        // Pick a threshold splitting near/large patches to HW and far/small patches to SW.
        StreamPatchDiceStats mixedStats{};
        bool foundSplit = false;
        for (float thresh : {24.0f, 32.0f, 40.0f, 48.0f, 64.0f, 96.0f}) {
            if (!graph.setNodeRuntimeProperty(vbufferId, "adaptivePatchSoftwareMaxPixels", thresh)) {
                return RHITestResult::fail("Failed to set mixed swMaxPx");
            }
            std::vector<uint32_t> probe;
            if (!renderView("baseColor", probe)) {
                return RHITestResult::fail("Mixed SW/HW probe render failed: " + preview.lastLog());
            }
            if (!readBufferStruct(streamRuntime->patchDiceStatsBuffer(), mixedStats)) {
                return RHITestResult::fail("Failed to read mixed stats");
            }
            if (mixedStats.swLeafCount > 0u && mixedStats.hwLeafCount > 0u && mixedStats.swResolvedPixels > 500u) {
                foundSplit = true;
                break;
            }
        }
        if (!foundSplit) {
            return RHITestResult::fail(
                "Could not trigger simultaneous SW + HW leaf split: sw=" + std::to_string(mixedStats.swLeafCount) +
                " hw=" + std::to_string(mixedStats.hwLeafCount));
        }
        std::vector<uint32_t> mixedBaseColor, mixedNormal;
        if (!renderView("baseColor", mixedBaseColor) || !renderView("shadingNormal", mixedNormal)) {
            return RHITestResult::fail("Mixed SW+HW render failed: " + preview.lastLog());
        }
        if (!compareFrames(refBaseColor, mixedBaseColor, "MixedSWHW/baseColor", cmpErr) ||
            !compareFrames(refNormal, mixedNormal, "MixedSWHW/shadingNormal", cmpErr)) {
            return RHITestResult::fail(cmpErr);
        }

        // 5. Mode D: Mixed SW + HW merged with foreground non-displaced blue occluder wall (z = 0.85).
        float4x4 occluderTx = float4x4::Identity();
        occluderTx.SetupByTranslation(float3(0.0f, 0.0f, 0.85f));
        if (!document.setNodeLocalMatrix(1u, occluderTx)) {
            return RHITestResult::fail("Failed to move blue occluder wall");
        }
        std::vector<uint32_t> occludedColor;
        if (!renderView("baseColor", occludedColor)) {
            return RHITestResult::fail("Occluded SW+HW render failed: " + preview.lastLog());
        }
        StreamPatchSplitStats occludedSplitStats{};
        if (!readBufferStruct(streamRuntime->patchSplitStatsBuffer(), occludedSplitStats)) {
            return RHITestResult::fail("Failed to read occluded split stats");
        }
        // Center pixel should be the foreground blue occluder (B >> R), winning reverse-Z over displaced SW/HW.
        const uint32_t centerPx = occludedColor[(kHeight / 2u) * kWidth + (kWidth / 2u)];
        const uint32_t cR = (centerPx >> 0u) & 255u;
        const uint32_t cB = (centerPx >> 16u) & 255u;
        if (cB <= cR + 80u || occludedSplitStats.hzbOccludedPatches == 0u) {
            return RHITestResult::fail(
                "Foreground occluder depth/HZB check failed: centerRGB=(" + std::to_string(cR) + "," +
                std::to_string((centerPx >> 8u) & 255u) + "," + std::to_string(cB) + ") hzbOccluded=" +
                std::to_string(occludedSplitStats.hzbOccludedPatches));
        }

        return RHITestResult::pass(
            "Phase 2 SW Micropoly Dice + HW Mesh Hybrid parity verified: pureSW(leaves=" +
            std::to_string(swStats.swLeafCount) + ", resolvedPx=" + std::to_string(swStats.swResolvedPixels) +
            ") pureHW(leaves=" + std::to_string(hwStats.hwLeafCount) + ") mixed(sw=" +
            std::to_string(mixedStats.swLeafCount) + ", hw=" + std::to_string(mixedStats.hwLeafCount) +
            ", resolvedPx=" + std::to_string(mixedStats.swResolvedPixels) + ") hzbOccluded=" +
            std::to_string(occludedSplitStats.hzbOccludedPatches));
    }
};

// ============================================================================
// Test 4: Phase 3 2-Pass Early/Late Per-Patch HZB Occlusion Recovery
// ============================================================================
class StreamPatchTwoPassLateHZBRecoveryTest final : public RHITest {
public:
    StreamPatchTwoPassLateHZBRecoveryTest()
    {
        type = RHITestType::Rendering;
        name = "stream_patch_two_pass_late_hzb_recovery";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::error_code ec;
        const auto root = std::filesystem::absolute(context.outputDirectory / name, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }
        std::filesystem::create_directories(root, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }

        std::string log;
        constexpr uint32_t kHeightSize = 65u;
        const auto heightPixels = makeHeightmapRgba8(kHeightSize);
        if (!saveRgba8Png(root / "Height.png", heightPixels.data(), kHeightSize, kHeightSize, log)) {
            return RHITestResult::fail("Failed to save Height.png: " + log);
        }
        const auto gltfPath = root / "AdaptivePatchTwoPass.gltf";
        if (!writeAdaptivePatchSplitFixture(gltfPath)) {
            return RHITestResult::fail("Failed to write fixture");
        }
        if (!scene::buildMeshletStreamAssetOffline({.sourcePath = gltfPath}, log)) {
            return RHITestResult::fail("Failed to build stream asset: " + log);
        }

        scene::SceneDocument document;
        if (!document.load(gltfPath)) {
            return RHITestResult::fail("Failed to load scene document: " + document.lastLoadResult().error);
        }

        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        const nlohmann::json camera = {
            {"eye", {0.0, 0.0, 2.2}},
            {"center", {0.0, 0.0, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 60.0},
            {"znear", 0.05},
            {"zfar", 50.0},
            {"temporalJitter", false},
        };

        RenderGraph graph;
        if (!graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()},
                {"camera", camera},
                {"visualization", "coverage"},
                {"autoLod", false},
                {"lodLevel", 0},
                {"temporalJitter", false},
                {"hybridRaster", false},
                {"tessellation", true},
                {"tessellationEdgePixels", 4.0},
                {"tessellationMaxFactor", 4},
                {"tessellationMaxSplitDepth", 3},
                {"adaptivePatchRaster", true},
                {"adaptivePatchTwoPassHzb", false},
                {"adaptivePatchMaxSplitDepth", 4},
                {"adaptivePatchEnableFrustumCull", true},
                {"adaptivePatchEnableHzbCull", true},
                {"adaptivePatchApplyConeBounds", true},
                {"adaptivePatchSoftwareMaxPixels", 48.0},
                {"enableClusterRtx", false},
                {"enableClas", false},
            }) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()},
                {"lightingMode", "realtime"},
                {"debugView", "baseColor"},
                {"materialBinning", true},
                {"accumulate", false},
            }) ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.markOutput("Deferred.color")) {
            return RHITestResult::fail("Failed to build 2-Pass Late HZB render graph");
        }
        const uint32_t vbufferId = graph.findNode("VBuffer")->id;

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.setEnvironment({.enabled = false});
        const auto initResult = metallic::tests::initializeSharedPreview(
            preview, context.enableValidation, true, false, false);
        if (hasError(initResult, Error::Unsupported)) {
            return RHITestResult::skip("Requires mesh shaders and bindless");
        }
        if (!initResult) {
            return RHITestResult::fail("Preview init failed: " + preview.lastLog());
        }

        auto readStruct = [&]<typename T>(Buffer* buf, T& outVal) -> bool {
            if (buf == nullptr) { return false; }
            Device* device = preview.device();
            Queue* q = device ? device->getQueue(QueueType::Graphics) : nullptr;
            if (!device || !q) { return false; }
            auto rb = device->createBuffer({
                .size = sizeof(T),
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
            });
            auto pool = device->createCommandPool(*q);
            if (!rb || !pool) { return false; }
            auto cmdRes = (*pool)->createCommandBuffer();
            if (!cmdRes) { return false; }
            CommandBuffer& cmd = **cmdRes;
            if (!cmd.begin()) { return false; }
            auto src = buf->slice({0u, sizeof(T)});
            auto dst = (*rb)->slice({0u, sizeof(T)});
            if (!src || !dst || !cmd.copyBuffer(*src, *dst) || !cmd.end()) { return false; }
            CommandBuffer* cmds[] = {&cmd};
            if (!q->submit({.commandBuffers = cmds}) || !q->waitIdle()) { return false; }
            (*rb)->invalidate();
            void* mapped = (*rb)->map();
            if (!mapped) { return false; }
            std::memcpy(&outVal, mapped, sizeof(T));
            (*rb)->unmap();
            return true;
        };

        // Step A: Unoccluded ground truth (occluder parked behind camera at z = 50.0).
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (!preview.render(graph, kWidth, kHeight, "Deferred.color", true)) {
                return RHITestResult::fail("Unoccluded reference render failed: " + preview.lastLog());
            }
        }
        const std::vector<uint32_t> unoccludedRef = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamer || !streamRuntime) {
            return RHITestResult::fail("Missing active MeshletStreamRuntime");
        }

        // Step B: Move occluder wall in front of the center (z = 0.85) & enable 2-Pass Late HZB.
        // Keep resetFrame=false so frameIndex advances and HZB history stays valid across frames.
        if (!graph.setNodeRuntimeProperty(vbufferId, "adaptivePatchTwoPassHzb", true)) {
            return RHITestResult::fail("Failed to enable adaptivePatchTwoPassHzb");
        }
        float4x4 wallInFront = float4x4::Identity();
        wallInFront.SetupByTranslation(float3(0.0f, 0.0f, 0.85f));
        if (!document.setNodeLocalMatrix(1u, wallInFront)) {
            return RHITestResult::fail("Failed to position occluder wall");
        }
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (!preview.render(graph, kWidth, kHeight, "Deferred.color", true)) {
                return RHITestResult::fail("Occluded priming render failed: " + preview.lastLog());
            }
        }

        // Step C: Sudden Disocclusion Frame! Teleport occluder wall away and render EXACTLY 1 frame.
        // Pass 1 tests against prevHzb (wall still present -> culls center patches into occludedPatches).
        // Pass 2 re-seeds occludedPatches against currHzb (wall gone -> recovers center in SAME frame!).
        float4x4 wallGone = float4x4::Identity();
        wallGone.SetupByTranslation(float3(0.0f, 0.0f, 50.0f));
        if (!document.setNodeLocalMatrix(1u, wallGone)) {
            return RHITestResult::fail("Failed to remove occluder wall");
        }
        if (!preview.render(graph, kWidth, kHeight, "Deferred.color", true)) {
            return RHITestResult::fail("Disocclusion 2-pass render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> recoveredFrame = preview.pixels();

        StreamPatchSplitStats splitStats{};
        StreamPatchDiceStats diceStats{};
        if (!readStruct(streamRuntime->patchSplitStatsBuffer(), splitStats) ||
            !readStruct(streamRuntime->patchDiceStatsBuffer(), diceStats)) {
            return RHITestResult::fail("Failed to read back 2-pass Late HZB stats");
        }
        if (splitStats.hzbOccludedPatches == 0u ||
            splitStats.lateSeededOccluded == 0u ||
            splitStats.lateRecoveredLeaves == 0u ||
            (diceStats.lateSwLeafCount + diceStats.lateHwLeafCount) == 0u) {
            return RHITestResult::fail(
                "2-Pass Late HZB recovery telemetry failed: hzbOccluded=" +
                std::to_string(splitStats.hzbOccludedPatches) +
                " lateSeeded=" + std::to_string(splitStats.lateSeededOccluded) +
                " lateRecoveredLeaves=" + std::to_string(splitStats.lateRecoveredLeaves) +
                " lateSw=" + std::to_string(diceStats.lateSwLeafCount) +
                " lateHw=" + std::to_string(diceStats.lateHwLeafCount));
        }

        // Verify ZERO 1-frame pop-in / black hole in the disoccluded center region [64..192] x [64..192].
        uint64_t centerDiffSum = 0u;
        size_t centerPixels = 0u;
        size_t centerOutliers = 0u;
        for (uint32_t y = 64u; y < 192u; ++y) {
            for (uint32_t x = 64u; x < 192u; ++x) {
                const size_t idx = size_t(y) * kWidth + x;
                int maxCh = 0;
                for (uint32_t shift : {0u, 8u, 16u}) {
                    const int d = std::abs(int((unoccludedRef[idx] >> shift) & 255u) -
                        int((recoveredFrame[idx] >> shift) & 255u));
                    centerDiffSum += uint64_t(d);
                    maxCh = std::max(maxCh, d);
                }
                centerOutliers += (maxCh > 8);
                ++centerPixels;
            }
        }
        const double meanCenterDiff = double(centerDiffSum) / double(centerPixels * 3u);
        if (meanCenterDiff > 2.5 || centerOutliers > centerPixels / 50u) {
            return RHITestResult::fail(
                "Disoccluded center had pop-in/missing pixels: meanCenterDiff=" +
                std::to_string(meanCenterDiff) + " outliers=" + std::to_string(centerOutliers));
        }

        return RHITestResult::pass(
            "2-Pass Late HZB Recovery verified with zero pop-in: pass1Occluded=" +
            std::to_string(splitStats.hzbOccludedPatches) +
            " lateSeeded=" + std::to_string(splitStats.lateSeededOccluded) +
            " lateRecoveredLeaves=" + std::to_string(splitStats.lateRecoveredLeaves) +
            " lateDice(sw=" + std::to_string(diceStats.lateSwLeafCount) +
            ",hw=" + std::to_string(diceStats.lateHwLeafCount) +
            ") meanCenterDiff=" + std::to_string(meanCenterDiff));
    }
};

// ============================================================================
// Test 5: Phase 3 VirtualShadowMap Adaptive Displaced Shadow Casting
// ============================================================================
class StreamPatchVSMAdaptiveDisplacedShadowsTest final : public RHITest {
public:
    StreamPatchVSMAdaptiveDisplacedShadowsTest()
    {
        type = RHITestType::Rendering;
        name = "stream_patch_vsm_adaptive_displaced_shadows";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::error_code ec;
        const auto root = std::filesystem::absolute(context.outputDirectory / name, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }
        std::filesystem::create_directories(root, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }

        std::string log;
        // Uniform full-white (1.0) heightmap -> displaces the vertical caster wall by +0.85 along +X,
        // creating an unambiguous, measurable shadow silhouette shift on the ground plane!
        constexpr uint32_t kHeightSize = 32u;
        std::vector<uint8_t> whiteHeight(kHeightSize * kHeightSize * 4u, 255u);
        if (!saveRgba8Png(root / "HeightWhite.png", whiteHeight.data(), kHeightSize, kHeightSize, log)) {
            return RHITestResult::fail("Failed to save HeightWhite.png: " + log);
        }

        const auto gltfPath = root / "AdaptivePatchVSM.gltf";
        {
            using Json = nlohmann::json;
            // Mesh 0: Vertical displaced caster wall at x = 0, y in [0.15..1.65], z in [-1.2..1.2], normal +X.
            // Mesh 1: Large horizontal non-displaced ground plane at y = 0, x/z in [-4..4], normal +Y.
            const std::vector<PatchSplitVertex> vertices = {
                // Mesh 0 (caster wall, normal = +X)
                {0.0f, 0.15f, -1.2f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                {0.0f, 0.15f,  1.2f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f},
                {0.0f, 1.65f,  1.2f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f},
                {0.0f, 1.65f, -1.2f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f},
                // Mesh 1 (ground receiver, normal = +Y)
                {-4.0f, 0.0f,  4.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f},
                { 4.0f, 0.0f,  4.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
                { 4.0f, 0.0f, -4.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f},
                {-4.0f, 0.0f, -4.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f},
            };
            const std::vector<uint32_t> indices = {0u, 1u, 2u, 0u, 2u, 3u};
            auto binPath = gltfPath;
            binPath.replace_extension(".bin");
            std::ofstream bin(binPath, std::ios::binary);
            if (!bin) { return RHITestResult::fail("Failed to open VSM binary fixture"); }
            bin.write(reinterpret_cast<const char*>(vertices.data()),
                static_cast<std::streamsize>(vertices.size() * sizeof(PatchSplitVertex)));
            bin.write(reinterpret_cast<const char*>(indices.data()),
                static_cast<std::streamsize>(indices.size() * sizeof(uint32_t)));
            bin.close();

            const size_t meshBytes = 4u * sizeof(PatchSplitVertex);
            const size_t indexOffset = 2u * meshBytes;
            const size_t indexBytes = indices.size() * sizeof(uint32_t);

            Json casterMat = {
                {"name", "DisplacedCaster"},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {
                    {"baseColorFactor", {0.7, 0.5, 0.3, 1.0}},
                    {"metallicFactor", 0.0},
                    {"roughnessFactor", 0.9},
                }},
                {"extras", {
                    {"METALLIC_displacement", {
                        {"magnitude", 0.85},
                        {"center", 0.0},
                        {"texture", {{"index", 0}}},
                    }},
                }},
            };
            Json groundMat = {
                {"name", "GroundReceiver"},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {
                    {"baseColorFactor", {0.9, 0.9, 0.9, 1.0}},
                    {"metallicFactor", 0.0},
                    {"roughnessFactor", 0.9},
                }},
            };
            Json doc = {
                {"asset", {{"version", "2.0"}}},
                {"scene", 0},
                {"scenes", Json::array({{{"nodes", {0, 1}}}})},
                {"nodes", Json::array({
                    {{"name", "DisplacedWall"}, {"mesh", 0}},
                    {{"name", "GroundPlane"}, {"mesh", 1}},
                })},
                {"meshes", Json::array({
                    {{"primitives", Json::array({{
                        {"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}},
                        {"indices", 6}, {"material", 0},
                    }})}},
                    {{"primitives", Json::array({{
                        {"attributes", {{"POSITION", 3}, {"NORMAL", 4}, {"TEXCOORD_0", 5}}},
                        {"indices", 6}, {"material", 1},
                    }})}},
                })},
                {"buffers", Json::array({{{"uri", binPath.filename().string()}, {"byteLength", indexOffset + indexBytes}}})},
                {"bufferViews", Json::array({
                    {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", meshBytes}, {"byteStride", sizeof(PatchSplitVertex)}},
                    {{"buffer", 0}, {"byteOffset", meshBytes}, {"byteLength", meshBytes}, {"byteStride", sizeof(PatchSplitVertex)}},
                    {{"buffer", 0}, {"byteOffset", indexOffset}, {"byteLength", indexBytes}},
                })},
                {"accessors", Json::array({
                    {{"bufferView", 0}, {"byteOffset", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-0.1, 0.15, -1.2}}, {"max", {0.1, 1.65, 1.2}}},
                    {{"bufferView", 0}, {"byteOffset", 12}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
                    {{"bufferView", 0}, {"byteOffset", 24}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
                    {{"bufferView", 1}, {"byteOffset", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-4.0, -0.05, -4.0}}, {"max", {4.0, 0.05, 4.0}}},
                    {{"bufferView", 1}, {"byteOffset", 12}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
                    {{"bufferView", 1}, {"byteOffset", 24}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
                    {{"bufferView", 2}, {"byteOffset", 0}, {"componentType", 5125}, {"count", 6}, {"type", "SCALAR"}},
                })},
                {"images", Json::array({{{"uri", "HeightWhite.png"}}})},
                {"textures", Json::array({{{"source", 0}}})},
                {"materials", Json::array({casterMat, groundMat})},
            };
            std::ofstream gltf(gltfPath);
            gltf << doc.dump(2);
            gltf.close();
            if (!gltf.good()) { return RHITestResult::fail("Failed to write AdaptivePatchVSM.gltf"); }
        }
        if (!scene::buildMeshletStreamAssetOffline({.sourcePath = gltfPath}, log)) {
            return RHITestResult::fail("Failed to build VSM stream asset: " + log);
        }

        scene::SceneDocument document;
        if (!document.load(gltfPath)) {
            return RHITestResult::fail("Failed to load VSM scene document: " + document.lastLoadResult().error);
        }

        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        const nlohmann::json camera = {
            {"eye", {1.2, 4.2, 4.0}},
            {"center", {1.0, 0.0, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 52.0},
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
                {"path", gltfPath.generic_string()},
                {"camera", camera},
                {"visualization", "none"},
                {"autoLod", false},
                {"lodLevel", 0},
                {"temporalJitter", false},
                {"hybridRaster", false},
                {"tessellation", true},
                {"tessellationEdgePixels", 4.0},
                {"tessellationMaxFactor", 4},
                {"tessellationMaxSplitDepth", 3},
                {"adaptivePatchRaster", true},
                {"adaptivePatchMaxSplitDepth", 3},
                {"enableClusterRtx", false},
                {"enableClas", false},
            }) ||
            !graph.addNode("VirtualShadowMapPass", "Shadows", {
                {"cacheEnabled", false},
                {"pageSize", 64},
                {"virtualPagesPerAxis", 8},
                {"clipmapCount", 2},
                {"physicalPageCount", 64},
                {"tessellationFactor", 4},
                {"tessellationSubdivisionDepth", 1},
                {"adaptivePatchShadows", true},
                {"adaptiveShadowTexels", 4.0},
                {"adaptiveShadowMaxSplitDepth", 3},
            }) ||
            !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()},
                {"bsdf", "openpbr"},
                {"outputLinear", true},
                {"samples", 1},
                {"materialBinning", true},
                {"debugDisableShadows", false},
                {"debugView", "final"},
            }) ||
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
            return RHITestResult::fail("Failed to construct Adaptive Patch VSM render graph");
        }
        const uint32_t vbufferId = graph.findNode("VBuffer")->id;
        const uint32_t shadowsId = graph.findNode("Shadows")->id;

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.55f, -0.83f, 0.0f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 4.0f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        const auto initResult = metallic::tests::initializeSharedPreview(
            preview, context.enableValidation, true, false, false);
        if (hasError(initResult, Error::Unsupported)) {
            return RHITestResult::skip("Requires mesh shaders and bindless");
        }
        if (!initResult) {
            return RHITestResult::fail("Preview init failed: " + preview.lastLog());
        }

        auto captureShadowMask = [&](std::vector<uint8_t>& outMask) -> bool {
            for (uint32_t i = 0u; i < 2u; ++i) {
                if (!preview.render(graph, kWidth, kHeight, "Deferred.color", true)) { return false; }
            }
            std::vector<std::byte> bytes;
            Format fmt = Format::Unknown;
            if (!preview.readbackOutput("Shadows.shadow", bytes, &fmt)) { return false; }
            if (fmt != Format::R8Unorm || bytes.size() != size_t(kWidth) * kHeight) { return false; }
            outMask.resize(bytes.size());
            std::memcpy(outMask.data(), bytes.data(), bytes.size());
            return true;
        };

        // 1. Capture Phase 3 Adaptive Displaced VSM Shadow mask.
        std::vector<uint8_t> adaptiveMask;
        if (!captureShadowMask(adaptiveMask)) {
            return RHITestResult::fail("Adaptive Patch VSM shadow render failed: " + preview.lastLog());
        }
        size_t adaptiveDark = 0u, adaptiveLit = 0u;
        for (uint8_t v : adaptiveMask) {
            adaptiveDark += (v < 40u);
            adaptiveLit += (v > 220u);
        }
        if (adaptiveDark < 800u || adaptiveLit < 4000u) {
            return RHITestResult::fail(
                "Adaptive Patch VSM did not cast expected displaced shadow: dark=" +
                std::to_string(adaptiveDark) + " lit=" + std::to_string(adaptiveLit));
        }

        // 2. Capture Legacy Uniform Displaced VSM Shadow mask (ground truth for displaced shadow).
        if (!graph.setNodeRuntimeProperty(shadowsId, "adaptivePatchShadows", false)) {
            return RHITestResult::fail("Failed to disable adaptivePatchShadows for reference");
        }
        std::vector<uint8_t> legacyDisplacedMask;
        if (!captureShadowMask(legacyDisplacedMask)) {
            return RHITestResult::fail("Legacy displaced VSM render failed: " + preview.lastLog());
        }
        uint64_t parityDiffSum = 0u;
        for (size_t i = 0u; i < adaptiveMask.size(); ++i) {
            parityDiffSum += uint64_t(std::abs(int(adaptiveMask[i]) - int(legacyDisplacedMask[i])));
        }
        const double meanParityDiff = double(parityDiffSum) / double(adaptiveMask.size());
        if (meanParityDiff > 10.0) {
            return RHITestResult::fail(
                "Adaptive VSM shadow diverged from legacy displaced VSM: meanDiff=" +
                std::to_string(meanParityDiff));
        }

        // 3. Capture Flat Un-displaced Shadow mask -> verify displaced shadow actually shifted!
        if (!graph.setNodeRuntimeProperty(vbufferId, "tessellation", false)) {
            return RHITestResult::fail("Failed to disable tessellation for flat shadow comparison");
        }
        graph.markDirty();
        std::vector<uint8_t> flatMask;
        if (!captureShadowMask(flatMask)) {
            return RHITestResult::fail("Flat VSM shadow render failed: " + preview.lastLog());
        }
        size_t shiftedPixels = 0u;
        for (size_t i = 0u; i < adaptiveMask.size(); ++i) {
            const bool aDark = adaptiveMask[i] < 40u;
            const bool fDark = flatMask[i] < 40u;
            const bool aLit = adaptiveMask[i] > 220u;
            const bool fLit = flatMask[i] > 220u;
            if ((aDark && fLit) || (aLit && fDark)) {
                ++shiftedPixels;
            }
        }
        if (shiftedPixels < 600u) {
            return RHITestResult::fail(
                "Adaptive VSM shadow did not shift relative to flat un-displaced wall: shiftedPixels=" +
                std::to_string(shiftedPixels));
        }

        return RHITestResult::pass(
            "Adaptive Displaced VSM Shadows verified: darkPx=" + std::to_string(adaptiveDark) +
            " litPx=" + std::to_string(adaptiveLit) +
            " parityDiffVsLegacy=" + std::to_string(meanParityDiff) +
            " shiftedVsFlatPx=" + std::to_string(shiftedPixels));
    }
};

METALLIC_REGISTER_RHI_TEST(StreamPatchSplitABIAndConeBoundsTest);
METALLIC_REGISTER_RHI_TEST(StreamPatchSplitGPUTest);
METALLIC_REGISTER_RHI_TEST(StreamPatchDiceSWHWVisualParityTest);
METALLIC_REGISTER_RHI_TEST(StreamPatchTwoPassLateHZBRecoveryTest);
METALLIC_REGISTER_RHI_TEST(StreamPatchVSMAdaptiveDisplacedShadowsTest);

} // namespace
} // namespace metallic::tests
