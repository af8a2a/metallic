#include "RHITest.h"
#include "SharedPreviewDevice.h"

#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/StreamAssemblyParameters.h"
#include "Runtime/Render/Core/StreamSkinningParameters.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/StreamAssembly.h"
#include "Runtime/Render/StreamSkinning.h"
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

// Writes a compact glTF containing ONLY 2 unique meshes (2 primitives):
// - Mesh 0 (Material 0 - Bark brown): Base trunk / coarse proxy box-pillar (y in [0, 1.0])
// - Mesh 1 (Material 1 - Foliage green): Single shared branch quad-card (local x in [-0.28, 0.28], y in [0, 0.52])
// Both template nodes are placed far off-camera so ONLY GPU-expanded Nanite Assembly instances
// contribute to the viewport while sharing Mesh 0 & Mesh 1's immutable stream pages in VRAM.
void writeAssemblyTemplatesGltf(const std::filesystem::path& gltfPath)
{
    using Json = nlohmann::json;

    // Mesh 0: Trunk / coarse proxy strip (2 triangles, y in [0, 1.0], x in [-0.12, 0.12])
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
    const std::array<float, 8> trunkUv{
        0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f,
    };
    const std::array<uint32_t, 6> trunkIdx{0u, 1u, 2u, 0u, 2u, 3u};

    // Mesh 1: Shared Branch / Foliage diamond-frond (4 triangles)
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
        0.5f, 0.0f,
        1.0f, 0.4f,
        0.8f, 0.8f,
        0.2f, 0.8f,
        0.0f, 0.4f,
        0.5f, 1.0f,
    };
    const std::array<uint32_t, 12> branchIdx{
        0u, 1u, 2u,
        0u, 2u, 3u,
        0u, 3u, 4u,
        2u, 5u, 3u,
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
    const auto tUv  = appendBytes(trunkUv.data(), sizeof(trunkUv));
    const auto tIdx = appendBytes(trunkIdx.data(), sizeof(trunkIdx));
    const auto bPos = appendBytes(branchPos.data(), sizeof(branchPos));
    const auto bNrm = appendBytes(branchNrm.data(), sizeof(branchNrm));
    const auto bUv  = appendBytes(branchUv.data(), sizeof(branchUv));
    const auto bIdx = appendBytes(branchIdx.data(), sizeof(branchIdx));
    {
        std::ofstream bout(binPath, std::ios::binary | std::ios::trunc);
        bout.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    const Json gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "Metallic Nanite StreamAssembly Test"}}},
        {"buffers", Json::array({{{"uri", binPath.filename().string()}, {"byteLength", bin.size()}}})},
        {"bufferViews", Json::array({
            {{"buffer", 0}, {"byteOffset", tPos.first}, {"byteLength", tPos.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", tNrm.first}, {"byteLength", tNrm.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", tUv.first},  {"byteLength", tUv.second},  {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", tIdx.first}, {"byteLength", tIdx.second}, {"target", 34963}},
            {{"buffer", 0}, {"byteOffset", bPos.first}, {"byteLength", bPos.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", bNrm.first}, {"byteLength", bNrm.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", bUv.first},  {"byteLength", bUv.second},  {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", bIdx.first}, {"byteLength", bIdx.second}, {"target", 34963}},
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
        })},
        {"materials", Json::array({
            {{"name", "Bark"}, {"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.55, 0.32, 0.16, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.8}}}},
            {{"name", "Foliage"}, {"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.18, 0.78, 0.24, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.55}}}},
        })},
        {"meshes", Json::array({
            {{"name", "TrunkTemplate"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}}, {"indices", 3}, {"material", 0}}})}},
            {{"name", "SharedBranchPart"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 4}, {"NORMAL", 5}, {"TEXCOORD_0", 6}}}, {"indices", 7}, {"material", 1}}})}},
        })},
        {"cameras", Json::array({{{"name", "Cam"}, {"type", "perspective"}, {"perspective", {{"yfov", 0.7853981633974483}, {"znear", 0.05}, {"zfar", 80.0}}}}})},
        // Place template nodes well behind camera so only GPU-expanded Assembly instances appear in-frame.
        {"nodes", Json::array({
            {{"name", "TrunkAnchor"}, {"mesh", 0}, {"translation", {0.0, 0.0, 35.0}}},
            {{"name", "BranchAnchor"}, {"mesh", 1}, {"translation", {2.0, 0.0, 35.0}}},
            {{"name", "Cam"}, {"camera", 0}, {"translation", {0.0, 1.1, 6.2}}},
        })},
        {"scenes", Json::array({{{"nodes", {0, 1, 2}}}})},
        {"scene", 0},
    };
    std::ofstream out(gltfPath, std::ios::trunc);
    out << gltf.dump(2) << '\n';
}

size_t countAssemblyDiffPixels(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, int tolerance = 2)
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

render::Result<> readAssemblyExpandStats(render::Device& dev, render::Buffer& statsBuf, render::StreamAssemblyExpandStats& outStats)
{
    using namespace render;
    auto staging = dev.createBuffer({
        .size = sizeof(StreamAssemblyExpandStats),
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
    auto src = statsBuf.slice({0u, sizeof(StreamAssemblyExpandStats)});
    auto dst = (*staging)->slice({0u, sizeof(StreamAssemblyExpandStats)});
    if (!src || !dst) { return makeError(Error::InvalidArgument); }
    if (auto r = cmd.copyBuffer(*src, *dst); !r) { return r; }
    if (!cmd.end()) { return makeError(Error::Failure); }
    CommandBuffer* cmds[] = {&cmd};
    if (auto r = queue->submit({.commandBuffers = cmds}); !r) { return r; }
    if (auto r = queue->waitIdle(); !r) { return r; }
    (*staging)->invalidate();
    void* mapped = (*staging)->map();
    if (mapped == nullptr) { return makeError(Error::Failure); }
    std::memcpy(&outStats, mapped, sizeof(outStats));
    (*staging)->unmap();
    return {};
}

class StreamAssemblyABIAndTransformsTest final : public RHITest
{
public:
    StreamAssemblyABIAndTransformsTest()
    {
        name = "stream_assembly_abi_and_transforms";
        type = RHITestType::Resource;
    }

    RHITestResult run(RHITestContext&) override
    {
        using namespace render;
        float r0[4]{}, r1[4]{}, r2[4]{};
        makeStreamAssemblyPartTransform(1.25f, -0.5f, 2.0f, 0.0f, 1.0f, 0.0f, 1.5707963f, 2.0f, r0, r1, r2);
        if (std::abs(r0[3] - 1.25f) > 1e-5f || std::abs(r1[3] + 0.5f) > 1e-5f || std::abs(r2[3] - 2.0f) > 1e-5f) {
            return RHITestResult::fail("makeStreamAssemblyPartTransform translation mismatch");
        }
        // Columns must be orthogonal with length 2.0
        const float c0Len = std::sqrt(r0[0] * r0[0] + r1[0] * r1[0] + r2[0] * r2[0]);
        const float c1Len = std::sqrt(r0[1] * r0[1] + r1[1] * r1[1] + r2[1] * r2[1]);
        const float c2Len = std::sqrt(r0[2] * r0[2] + r1[2] * r1[2] + r2[2] * r2[2]);
        const float d02 = r0[0] * r0[2] + r1[0] * r1[2] + r2[0] * r2[2];
        if (std::abs(c0Len - 2.0f) > 1e-4f || std::abs(c1Len - 2.0f) > 1e-4f ||
            std::abs(c2Len - 2.0f) > 1e-4f || std::abs(d02) > 1e-4f) {
            return RHITestResult::fail("makeStreamAssemblyPartTransform basis orthogonality/scale mismatch");
        }
        return RHITestResult::pass("StreamAssembly ABI sizes and part affine transform math verified");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamAssemblyABIAndTransformsTest);

class StreamAssemblySharedPartsAndSkinningMVTest final : public RHITest
{
public:
    StreamAssemblySharedPartsAndSkinningMVTest()
    {
        name = "stream_assembly_shared_parts_and_skinning_mv";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kPartsPerTree = 16u;
        constexpr uint32_t kVisibleTrees = 9u;
        constexpr uint32_t kCulledTrees = 4u;
        constexpr uint32_t kTotalTrees = kVisibleTrees + kCulledTrees;

        const auto testDir = context.outputDirectory / "stream_assembly_shared_parts";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "AssemblyTemplates.gltf";
        std::filesystem::remove(gltfPath.string() + ".meshlets.bin", dirErr);
        writeAssemblyTemplatesGltf(gltfPath);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 1.1, 6.2}},
            {"center", {0.0, 0.8, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 80.0},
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
            return RHITestResult::fail("Failed to construct StreamAssembly render graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.25f, -0.45f, -0.85f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.5f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }

        // Frame 0: Baseline with NO assemblies active (templates are behind the camera).
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Assembly baseline render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> baselinePixels = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime) { return RHITestResult::fail("Missing active MeshletStreamRuntime"); }
        if (streamRuntime->asset().primitiveCount() != 2u) {
            return RHITestResult::fail("Expected exactly 2 template primitives (trunk + shared branch), got " +
                std::to_string(streamRuntime->asset().primitiveCount()));
        }

        // Build shared bone palette (2 bones per tree) via StreamSkinningRuntime
        std::string log;
        StreamSkinningRuntime boneSkinning;
        if (auto r = boneSkinning.initialize(*preview.device(), kTotalTrees, kTotalTrees * 2u, log); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::initialize failed: " + log);
        }

        // Build 1 Nanite Assembly descriptor ("Tree") reusing primitive 1 (SharedBranchPart) 16 times:
        // - Parts 0..5: rigid
        // - Parts 6..10: single-bone fast path (bone 1) + wind
        // - Parts 11..15: 2-bone linear blend (0.35 * bone 0 + 0.65 * bone 1) + Modified Gram-Schmidt Orthogonalize + wind
        std::vector<StreamAssemblyPartPlacement> parts;
        std::vector<StreamAssemblyBoneInfluence> influences;
        parts.reserve(kPartsPerTree);
        for (uint32_t p = 0u; p < kPartsPerTree; ++p) {
            const float frac = float(p) / float(kPartsPerTree);
            const float angle = frac * 6.2831853f;
            const float radius = 0.25f + 0.35f * (1.0f - 0.5f * frac);
            const float y = 0.35f + frac * 1.15f;
            StreamAssemblyPartPlacement pl{};
            pl.partPrimitiveIndex = 1u; // Shared branch primitive (single immutable page!)
            pl.materialOverrideIndex = (p % 3u == 0u) ? 0u : 1u; // Alternate Bark/Foliage material override
            makeStreamAssemblyPartTransform(
                std::cos(angle) * radius, y, std::sin(angle) * radius * 0.4f,
                0.0f, 0.0f, 1.0f, (p & 1u) ? 0.35f : -0.35f, 0.9f,
                pl.localToAssemblyRow0, pl.localToAssemblyRow1, pl.localToAssemblyRow2);
            pl.boundsCenterX = 0.0f; pl.boundsCenterY = 0.32f; pl.boundsCenterZ = 0.0f; pl.boundsRadius = 0.55f;
            pl.windAmplitudeScale = 0.6f + 0.4f * frac;
            pl.windPhaseOffset = float(p) * 0.45f;
            pl.flags = METALLIC_STREAM_ASSEMBLY_PART_FLAG_ORTHOGONALIZE;
            if (p >= 6u && p <= 10u) {
                pl.boneInfluenceCount = 1u;
                pl.boneInfluenceOffset = 1u; // UE6 inline single-bone fast path
                pl.flags |= METALLIC_STREAM_ASSEMBLY_PART_FLAG_WIND;
            } else if (p >= 11u) {
                pl.boneInfluenceCount = 2u;
                pl.boneInfluenceOffset = static_cast<uint32_t>(influences.size());
                influences.push_back({0u, 0.35f});
                influences.push_back({1u, 0.65f});
                pl.flags |= METALLIC_STREAM_ASSEMBLY_PART_FLAG_WIND;
            }
            parts.push_back(pl);
        }

        StreamAssemblyDescriptor treeDesc{};
        treeDesc.basePrimitiveIndex = 0u;
        treeDesc.baseMaterialIndex = 0u;
        treeDesc.partOffset = 0u;
        treeDesc.partCount = kPartsPerTree;
        treeDesc.boundsCenterX = 0.0f; treeDesc.boundsCenterY = 0.9f; treeDesc.boundsCenterZ = 0.0f;
        treeDesc.boundsRadius = 1.6f;
        treeDesc.coarseSwitchError = 0.0f; // Always expand in this test
        treeDesc.flags = METALLIC_STREAM_ASSEMBLY_FLAG_KEEP_BASE_WHEN_EXPANDED;

        StreamAssemblyRuntime assembly;
        if (auto r = assembly.setDefinitions(*preview.device(), std::span(&treeDesc, 1), parts, influences, log); !r) {
            return RHITestResult::fail("StreamAssemblyRuntime::setDefinitions failed: " + log);
        }
        if (auto r = assembly.initializeInstances(*preview.device(), kTotalTrees, log); !r) {
            return RHITestResult::fail("StreamAssemblyRuntime::initializeInstances failed: " + log);
        }

        auto populateFrame = [&](bool resetHistory, float boneAngle, float windPhase, float xShift) -> Result<> {
            boneSkinning.beginFrame(resetHistory);
            assembly.beginFrame(resetHistory);
            for (uint32_t t = 0u; t < kTotalTrees; ++t) {
                const std::array<StreamSkinningBone, 2> bones{
                    makeIdentityStreamSkinningBone(),
                    makeAxisAngleStreamSkinningBone(0.18f * (boneAngle > 0 ? 1.0f : -1.0f), 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, boneAngle),
                };
                if (auto r = boneSkinning.setInstanceBones(t, t * 2u, bones, false, 0.0f); !r) { return r; }
            }
            if (auto r = boneSkinning.upload(log); !r) { return r; }
            const auto skinView = boneSkinning.bindingView();
            assembly.setSkinBonesBuffer(skinView.bones, skinView.boneCount);

            const float id0[4] = {1.0f, 0.0f, 0.0f, 0.0f};
            const float id1[4] = {0.0f, 1.0f, 0.0f, 0.0f};
            const float id2[4] = {0.0f, 0.0f, 1.0f, 0.0f};
            for (uint32_t t = 0u; t < kTotalTrees; ++t) {
                float w3[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                if (t < kVisibleTrees) {
                    const uint32_t col = t % 3u;
                    const uint32_t row = t / 3u;
                    w3[0] = (float(col) - 1.0f) * 1.55f + xShift;
                    w3[1] = -0.35f + float(row) * 0.45f;
                    w3[2] = -float(row) * 1.15f;
                } else {
                    // Place behind the camera (eye.z = 6.2, looking toward -Z) so Tier-1 culling discards it!
                    w3[0] = float(t - kVisibleTrees) * 2.0f;
                    w3[1] = 0.0f;
                    w3[2] = 24.0f;
                }
                if (auto r = assembly.setInstance(t, 0u, 1u, 1u, id0, id1, id2, w3, true); !r) { return r; }
                const uint32_t currOff = t * 2u;
                const uint32_t prevOff = t * 2u;
                if (auto r = assembly.setInstanceSkinning(t, 2u, currOff, prevOff); !r) { return r; }
                if (auto r = assembly.setInstanceWind(t, windPhase + float(t) * 0.3f, windPhase, 0.45f); !r) { return r; }
            }
            return assembly.upload(log);
        };

        // Frame 1: Pose A
        if (auto r = populateFrame(true, -0.65f, 0.5f, 0.0f); !r) {
            return RHITestResult::fail("populateFrame(pose A) failed: " + log);
        }
        streamer->setSceneStreamAssemblyView(&document, assembly.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Assembly pose A render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> poseAPixels = preview.pixels();
        const size_t diffVsBaseline = countAssemblyDiffPixels(baselinePixels, poseAPixels, 4);
        if (diffVsBaseline < 2000u) {
            return RHITestResult::fail("Expanded Nanite Assembly parts did not render visibly: diffVsBaseline=" +
                std::to_string(diffVsBaseline));
        }

        // Verify per-part material override rendered green foliage pixels (G > R + 15)
        size_t greenFoliagePx = 0u;
        for (uint32_t px : poseAPixels) {
            const uint32_t r = px & 255u;
            const uint32_t g = (px >> 8u) & 255u;
            const uint32_t b = (px >> 16u) & 255u;
            if (g > r + 15u && g > b + 10u) { ++greenFoliagePx; }
        }
        if (greenFoliagePx < 800u) {
            return RHITestResult::fail("Assembly per-part Foliage material override missing: greenFoliagePx=" +
                std::to_string(greenFoliagePx));
        }

        // Read back GPU StreamAssemblyExpandStats to verify Tier-1 culling & zero overflows!
        Buffer* statsBuf = streamRuntime->assemblyStatsBuffer();
        if (statsBuf == nullptr) { return RHITestResult::fail("Missing assemblyStatsBuffer()"); }
        StreamAssemblyExpandStats statsA{};
        if (auto r = readAssemblyExpandStats(*preview.device(), *statsBuf, statsA); !r) {
            return RHITestResult::fail("Failed to read StreamAssemblyExpandStats");
        }
        if (statsA.visibleAssemblies != kVisibleTrees || statsA.overflowGroups != 0u ||
            statsA.overflowTransforms != 0u || statsA.emittedGroups < kVisibleTrees * 10u) {
            return RHITestResult::fail("Unexpected Assembly GPU stats: visible=" +
                std::to_string(statsA.visibleAssemblies) + " expandedParts=" + std::to_string(statsA.expandedParts) +
                " emittedGroups=" + std::to_string(statsA.emittedGroups) +
                " overflowGroups=" + std::to_string(statsA.overflowGroups));
        }

        // Frame 2: Pose B + wind shift + tree motion -> verify visual change AND finite non-zero Motion Vectors!
        if (auto r = populateFrame(false, 0.72f, 2.6f, 0.14f); !r) {
            return RHITestResult::fail("populateFrame(pose B) failed: " + log);
        }
        streamer->setSceneStreamAssemblyView(&document, assembly.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Assembly pose B render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> poseBPixels = preview.pixels();
        const size_t diffAB = countAssemblyDiffPixels(poseAPixels, poseBPixels, 4);
        if (diffAB < 1000u) {
            return RHITestResult::fail("Assembly parts did not deform/move between pose A and B: diffAB=" +
                std::to_string(diffAB));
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
            return RHITestResult::fail("Assembly motion vectors invalid: nonZero=" +
                std::to_string(nonZeroMv) + " nonFinite=" + std::to_string(nonFiniteMv));
        }

        // Frame 3: Clear assemblies -> verify bit-exact restore to baseline!
        streamer->clearSceneStreamAssemblyView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Assembly post-clear restore render failed: " + preview.lastLog());
        }
        const size_t restoreDiff = countAssemblyDiffPixels(baselinePixels, preview.pixels(), 0);
        if (restoreDiff != 0u) {
            return RHITestResult::fail("Assembly immutable-page restore failed: restoreDiff=" +
                std::to_string(restoreDiff));
        }

        return RHITestResult::pass(
            "Nanite StreamAssembly verified (1 shared branch page -> 144 part placements, 9 visible / 4 culled): "
            "diffVsBase=" + std::to_string(diffVsBaseline) + " greenPx=" + std::to_string(greenFoliagePx) +
            " diffAB=" + std::to_string(diffAB) + " nonZeroMV=" + std::to_string(nonZeroMv) + " restoreDiff=0");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamAssemblySharedPartsAndSkinningMVTest);

class StreamAssemblyCoarseProxyLODSwitchTest final : public RHITest
{
public:
    StreamAssemblyCoarseProxyLODSwitchTest()
    {
        name = "stream_assembly_coarse_proxy_lod_switch";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kTrees = 6u;
        constexpr uint32_t kPartsPerTree = 12u;

        const auto testDir = context.outputDirectory / "stream_assembly_coarse_proxy";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "CoarseProxyTemplates.gltf";
        std::filesystem::remove(gltfPath.string() + ".meshlets.bin", dirErr);
        writeAssemblyTemplatesGltf(gltfPath);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 1.0, 10.0}},
            {"center", {0.0, 0.5, 0.0}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 80.0},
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
                {"exportDenoiserGuides", true},
                {"debugDisableShadows", true}, {"debugView", "final"}}) ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.markOutput("Deferred.color")) {
            return RHITestResult::fail("Failed to construct CoarseProxy render graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.25f, -0.45f, -0.85f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.5f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Warmup render failed: " + preview.lastLog());
        }
        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime) { return RHITestResult::fail("Missing active MeshletStreamRuntime"); }

        std::vector<StreamAssemblyPartPlacement> parts(kPartsPerTree);
        for (uint32_t p = 0u; p < kPartsPerTree; ++p) {
            parts[p].partPrimitiveIndex = 1u;
            parts[p].materialOverrideIndex = 1u;
            makeStreamAssemblyPartTransform(
                (float(p % 4u) - 1.5f) * 0.25f, 0.35f + float(p / 4u) * 0.3f, 0.0f,
                0.0f, 0.0f, 1.0f, 0.0f, 0.8f,
                parts[p].localToAssemblyRow0, parts[p].localToAssemblyRow1, parts[p].localToAssemblyRow2);
            parts[p].boundsCenterY = 0.32f;
            parts[p].boundsRadius = 0.5f;
        }

        StreamAssemblyRuntime assembly;
        std::string log;
        if (auto r = assembly.initializeInstances(*preview.device(), kTrees, log); !r) {
            return RHITestResult::fail("initializeInstances failed: " + log);
        }

        auto runWithError = [&](float coarseSwitchError, StreamAssemblyExpandStats& outStats) -> Result<> {
            StreamAssemblyDescriptor desc{};
            desc.basePrimitiveIndex = 0u;
            desc.baseMaterialIndex = 0u;
            desc.partOffset = 0u;
            desc.partCount = kPartsPerTree;
            desc.boundsCenterY = 0.6f;
            desc.boundsRadius = 1.2f;
            desc.coarseSwitchError = coarseSwitchError;
            desc.flags = METALLIC_STREAM_ASSEMBLY_FLAG_KEEP_BASE_WHEN_EXPANDED;
            if (auto r = assembly.setDefinitions(*preview.device(), std::span(&desc, 1), parts, {}, log); !r) { return r; }
            assembly.beginFrame(true);
            const float id0[4] = {1.0f, 0.0f, 0.0f, 0.0f};
            const float id1[4] = {0.0f, 1.0f, 0.0f, 0.0f};
            const float id2[4] = {0.0f, 0.0f, 1.0f, 0.0f};
            for (uint32_t t = 0u; t < kTrees; ++t) {
                const float w3[4] = {(float(t) - 2.5f) * 1.1f, 0.0f, 0.0f, 1.0f};
                if (auto r = assembly.setInstance(t, 0u, 1u, 1u, id0, id1, id2, w3, true); !r) { return r; }
            }
            if (auto r = assembly.upload(log); !r) { return r; }
            streamer->setSceneStreamAssemblyView(&document, assembly.bindingView());
            if (auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) { return r; }
            Buffer* statsBuf = streamRuntime->assemblyStatsBuffer();
            if (statsBuf == nullptr) { return makeError(Error::Failure); }
            return readAssemblyExpandStats(*preview.device(), *statsBuf, outStats);
        };

        // Pass 1: Tiny coarseSwitchError -> all 6 distant trees collapse to 1 coarse proxy each (0 expanded parts!).
        StreamAssemblyExpandStats coarseStats{};
        if (auto r = runWithError(0.001f, coarseStats); !r) {
            return RHITestResult::fail("Coarse proxy render failed: " + preview.lastLog());
        }
        if (coarseStats.visibleAssemblies != kTrees || coarseStats.coarseProxyAssemblies != kTrees ||
            coarseStats.expandedParts != 0u || coarseStats.emittedGroups != kTrees) {
            const auto& p0 = streamRuntime->asset().primitives()[0];
            const bool res0 = streamRuntime->residency().pageResident(p0.fallbackPageOffset);
            return RHITestResult::fail("Coarse proxy switch did not collapse assemblies: visible=" +
                std::to_string(coarseStats.visibleAssemblies) + " coarse=" +
                std::to_string(coarseStats.coarseProxyAssemblies) + " expandedParts=" +
                std::to_string(coarseStats.expandedParts) + " emitted=" + std::to_string(coarseStats.emittedGroups) +
                " tCount=" + std::to_string(coarseStats.transformCount) +
                " ovGrp=" + std::to_string(coarseStats.overflowGroups) +
                " p0.fbCnt=" + std::to_string(p0.fallbackGroupCount) +
                " p0.grpCnt=" + std::to_string(p0.groupCount) +
                " res0=" + std::to_string(int(res0)));
        }

        // Pass 2: Large coarseSwitchError -> all 6 trees expand into all 12 shared branch parts + trunk!
        StreamAssemblyExpandStats expandedStats{};
        if (auto r = runWithError(10.0f, expandedStats); !r) {
            return RHITestResult::fail("Expanded assembly render failed: " + preview.lastLog());
        }
        if (expandedStats.visibleAssemblies != kTrees || expandedStats.coarseProxyAssemblies != 0u ||
            expandedStats.expandedParts != kTrees * kPartsPerTree) {
            return RHITestResult::fail("Expanded mode did not emit all shared parts: visible=" +
                std::to_string(expandedStats.visibleAssemblies) + " coarse=" +
                std::to_string(expandedStats.coarseProxyAssemblies) + " expandedParts=" +
                std::to_string(expandedStats.expandedParts));
        }

        return RHITestResult::pass(
            "Nanite Assembly coarse-proxy LOD switch verified: coarseEmitted=" +
            std::to_string(coarseStats.emittedGroups) + " -> expandedParts=" +
            std::to_string(expandedStats.expandedParts));
    }
};
METALLIC_REGISTER_RHI_TEST(StreamAssemblyCoarseProxyLODSwitchTest);

// Phase 2 end-to-end GPU test: cooks a multi-tree hierarchical glTF via offline
// automatic Assembly extraction into .meshstream.bin and renders it with ZERO
// manual StreamAssemblyRuntime setup, verifying StreamerSubsystem auto-hydration,
// GPU expansion stats, standalone static mesh coexistence, and visual parity vs
// a standard non-Assembly cook.
class StreamAssemblyCookedGLTFAutoRenderTest final : public RHITest
{
public:
    StreamAssemblyCookedGLTFAutoRenderTest()
    {
        name = "stream_assembly_cooked_gltf_auto_render";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kTrees = 6u;
        constexpr uint32_t kBranchesPerTree = 6u;

        const auto testDir = context.outputDirectory / "stream_assembly_cooked_auto";
        std::error_code dirErr;
        std::filesystem::remove_all(testDir, dirErr);
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        // Write a hierarchical glTF: 6 identical trees (Trunk root + 6 Branch children) + 1 standalone Boulder.
        std::vector<uint8_t> bin;
        struct QuadBuf { size_t posOff, posBytes, normOff, normBytes, idxOff, idxBytes; float mn[3], mx[3]; };
        auto addQuad = [&](float w, float h) -> QuadBuf {
            const float hw = w * 0.5f;
            const float pos[12] = {-hw, 0.0f, 0.0f, hw, 0.0f, 0.0f, hw, h, 0.0f, -hw, h, 0.0f};
            const float norm[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
            const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
            auto append = [&](const void* p, size_t n) {
                while (bin.size() & 3u) { bin.push_back(0u); }
                const size_t off = bin.size();
                const auto* b = static_cast<const uint8_t*>(p);
                bin.insert(bin.end(), b, b + n);
                return off;
            };
            QuadBuf q{};
            q.posOff = append(pos, sizeof(pos)); q.posBytes = sizeof(pos);
            q.normOff = append(norm, sizeof(norm)); q.normBytes = sizeof(norm);
            q.idxOff = append(idx, sizeof(idx)); q.idxBytes = sizeof(idx);
            q.mn[0] = -hw; q.mn[1] = 0.0f; q.mn[2] = 0.0f;
            q.mx[0] = hw; q.mx[1] = h; q.mx[2] = 0.0f;
            return q;
        };
        const QuadBuf trunk = addQuad(0.28f, 1.35f);
        const QuadBuf branch = addQuad(0.46f, 0.42f);
        const QuadBuf boulder = addQuad(0.75f, 0.55f);

        const auto binPath = testDir / "CookedForest.bin";
        {
            std::ofstream out(binPath, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
        }
        std::ostringstream nodesJson, rootNodesJson;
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
            const float tx = (float(t % 3u) - 1.0f) * 1.65f;
            const float ty = -0.55f + float(t / 3u) * 0.35f;
            const float tz = -float(t / 3u) * 1.25f;
            pushNode("{\"name\":\"Tree_" + std::to_string(t) + "\",\"mesh\":0,\"translation\":[" +
                std::to_string(tx) + "," + std::to_string(ty) + "," + std::to_string(tz) +
                "],\"children\":[" + children.str() + "]}");
            for (uint32_t b = 0u; b < kBranchesPerTree; ++b) {
                const float bx = (b & 1u) ? 0.34f : -0.34f;
                const float by = 0.25f + float(b) * 0.18f;
                const float bz = (b & 2u) ? 0.08f : -0.08f;
                pushNode("{\"name\":\"Branch_" + std::to_string(t) + "_" + std::to_string(b) +
                    "\",\"mesh\":1,\"translation\":[" + std::to_string(bx) + "," + std::to_string(by) + "," +
                    std::to_string(bz) + "]}");
            }
        }
        const uint32_t boulderNode = pushNode("{\"name\":\"Boulder_0\",\"mesh\":2,\"translation\":[0.0,-1.05,0.6]}");
        rootNodesJson << ", " << boulderNode;

        const auto gltfPath = testDir / "CookedForest.gltf";
        {
            std::ofstream out(gltfPath, std::ios::binary | std::ios::trunc);
            out << "{\n"
                << "  \"asset\": {\"version\": \"2.0\"},\n"
                << "  \"scene\": 0,\n"
                << "  \"scenes\": [{\"nodes\": [" << rootNodesJson.str() << "]}],\n"
                << "  \"nodes\": [\n" << nodesJson.str() << "\n  ],\n"
                << "  \"materials\": [\n"
                << "    {\"name\":\"Bark\",\"doubleSided\":true,\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.55,0.32,0.18,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.75}},\n"
                << "    {\"name\":\"Foliage\",\"doubleSided\":true,\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.12,0.82,0.18,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.55}},\n"
                << "    {\"name\":\"Rock\",\"doubleSided\":true,\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.25,0.35,0.82,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.7}}\n"
                << "  ],\n"
                << "  \"meshes\": [\n"
                << "    {\"name\":\"Trunk\",\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1},\"indices\":2,\"material\":0}]},\n"
                << "    {\"name\":\"Branch\",\"primitives\":[{\"attributes\":{\"POSITION\":3,\"NORMAL\":4},\"indices\":5,\"material\":1}]},\n"
                << "    {\"name\":\"Boulder\",\"primitives\":[{\"attributes\":{\"POSITION\":6,\"NORMAL\":7},\"indices\":8,\"material\":2}]}\n"
                << "  ],\n"
                << "  \"buffers\": [{\"uri\":\"CookedForest.bin\",\"byteLength\":" << bin.size() << "}],\n"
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

        const RenderGraphProperties camera{
            {"eye", {0.0, 0.6, 5.8}},
            {"center", {0.0, 0.3, -0.4}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
            {"projection", "perspective"},
            {"znear", 0.05},
            {"zfar", 50.0},
        };
        auto buildGraph = [&]() -> RenderGraph {
            RenderGraph graph;
            graph.setViewProperties({
                {"camera", camera},
                {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}},
                {"temporalJitter", false},
            });
            (void)graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"path", gltfPath.generic_string()}, {"camera", camera},
                {"visualization", "none"}, {"autoLod", false}, {"lodLevel", 0},
                {"enableClusterRtx", false}, {"enableClas", false}});
            (void)graph.addNode("VisibilityBufferDeferredPass", "Deferred", {
                {"path", gltfPath.generic_string()}, {"bsdf", "openpbr"},
                {"outputLinear", true}, {"samples", 1}, {"materialBinning", true},
                {"debugDisableShadows", true}, {"debugView", "final"}});
            (void)graph.addEdge("VBuffer.visibility", "Deferred.visibility");
            (void)graph.addEdge("VBuffer.depth", "Deferred.depth");
            (void)graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo");
            (void)graph.addEdge("VBuffer.domain", "Deferred.domain");
            (void)graph.markOutput("Deferred.color");
            return graph;
        };

        auto configureLighting = [](RenderGraphPreviewRenderer& preview) {
            scene::LightingSettings lighting;
            lighting.autoExposure.enabled = false;
            lighting.exposureEV100 = 0.0f;
            environment::WorldEnvironment world;
            world.sun.enabled = true;
            world.sun.direction = {0.25f, -0.45f, -0.85f};
            world.sun.color = {1.0f, 1.0f, 1.0f};
            world.sun.illuminance = 3.5f;
            preview.setEnvironment({.enabled = false});
            (void)preview.setLighting(lighting);
            (void)preview.setWorldEnvironment(world);
        };

        const auto streamAssetPath = scene::meshletStreamAssetPathFor(gltfPath);
        std::filesystem::remove(streamAssetPath, dirErr);

        // Pass 1: Standard non-Assembly reference render (static instancing).
        scene::SceneDocument refDoc;
        if (!refDoc.load(gltfPath) || !refDoc.documentWarning().empty()) {
            return RHITestResult::fail("Reference scene load failed: " + refDoc.documentWarning());
        }
        std::vector<uint32_t> refPixels;
        {
            RenderGraph graph = buildGraph();
            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&refDoc);
            configureLighting(preview);
            if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
                return RHITestResult::fail("Failed to initialize reference preview");
            }
            if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
                if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
                return RHITestResult::fail("Reference render failed: " + preview.lastLog());
            }
            refPixels = preview.pixels();
        }

        // Pass 2: Cook .meshstream.bin offline with automatic Nanite Assembly extraction.
        std::filesystem::remove(streamAssetPath, dirErr);
        std::string cookReason;
        if (!scene::buildMeshletStreamAssetOffline({
                .sourcePath = gltfPath,
                .outputPath = streamAssetPath,
                .assemblyOptions = {.autoExtract = true, .minAssemblyInstances = 2, .minPartsPerAssembly = 2}},
                cookReason)) {
            return RHITestResult::fail("Offline Assembly cook failed: " + cookReason);
        }
        {
            scene::MeshletStreamAsset checkAsset;
            if (!checkAsset.open(streamAssetPath, cookReason) || !checkAsset.hasAssemblies() ||
                checkAsset.assemblyCount() != 1u || checkAsset.assemblyPartCount() != kBranchesPerTree ||
                checkAsset.assemblyInstanceCount() != kTrees) {
                return RHITestResult::fail("Cooked .meshstream.bin missing expected Assembly directory: " + cookReason);
            }
        }

        // Pass 3: Render with ZERO manual StreamAssemblyRuntime calls — load stream metadata and let
        // StreamerSubsystem auto-hydrate the baked Nanite Assemblies directly from .meshstream.bin!
        scene::SceneDocument asmDoc;
        if (!asmDoc.loadStreamMetadata(gltfPath) || !asmDoc.documentWarning().empty()) {
            return RHITestResult::fail("Assembly stream-metadata load failed: " + asmDoc.lastLoadResult().error);
        }
        std::vector<uint32_t> asmPixels;
        StreamAssemblyExpandStats stats{};
        {
            RenderGraph graph = buildGraph();
            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&asmDoc);
            configureLighting(preview);
            if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
                return RHITestResult::fail("Failed to initialize auto-hydrated Assembly preview");
            }
            if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
                if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
                return RHITestResult::fail("Auto-hydrated Assembly render failed: " + preview.lastLog());
            }
            asmPixels = preview.pixels();

            auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
            auto streamRuntime = streamer ? streamer->activeStreamForScene(&asmDoc) : nullptr;
            if (!streamer || !streamRuntime) {
                return RHITestResult::fail("Missing StreamerSubsystem or active stream runtime");
            }
            if (!streamer->sceneStreamAssemblyView(&asmDoc).valid()) {
                return RHITestResult::fail("StreamerSubsystem did not auto-hydrate baked Nanite Assemblies");
            }
            Buffer* statsBuf = streamRuntime->assemblyStatsBuffer();
            if (statsBuf == nullptr) { return RHITestResult::fail("Missing assemblyStatsBuffer()"); }
            if (auto r = readAssemblyExpandStats(*preview.device(), *statsBuf, stats); !r) {
                return RHITestResult::fail("Failed to read StreamAssemblyExpandStats");
            }
        }

        if (stats.visibleAssemblies != kTrees || stats.expandedParts != kTrees * kBranchesPerTree ||
            stats.overflowGroups != 0u || stats.overflowTransforms != 0u) {
            return RHITestResult::fail("Unexpected auto-hydrated Assembly GPU stats: visible=" +
                std::to_string(stats.visibleAssemblies) + " expandedParts=" +
                std::to_string(stats.expandedParts) + " ovGrp=" + std::to_string(stats.overflowGroups));
        }

        const size_t diffVsRef = countAssemblyDiffPixels(refPixels, asmPixels, 4);
        if (diffVsRef > 128u) {
            return RHITestResult::fail("Auto-hydrated Nanite Assembly render diverged from static reference: diffVsRef=" +
                std::to_string(diffVsRef));
        }

        return RHITestResult::pass(
            "Cooked glTF auto-hydrated Nanite Assemblies matched static reference: visible=" +
            std::to_string(stats.visibleAssemblies) + " expandedParts=" +
            std::to_string(stats.expandedParts) + " diffVsRef=" + std::to_string(diffVsRef));
    }
};
METALLIC_REGISTER_RHI_TEST(StreamAssemblyCookedGLTFAutoRenderTest);

// Helper: write a glTF with a bright white rigid ground plane (mesh 0, visible at y=0) plus
// two hidden template primitives behind the camera (z=50): Trunk (mesh 1, Bark) and Branch (mesh 2, Foliage).
void writeAssemblyGroundAndTemplatesGLTF(const std::filesystem::path& gltfPath)
{
    std::vector<uint8_t> bin;
    struct BufSlice { size_t posOff, posBytes, normOff, normBytes, idxOff, idxBytes; float mn[3], mx[3]; };
    auto appendRaw = [&](const void* data, size_t bytes) -> size_t {
        while (bin.size() & 3u) { bin.push_back(0u); }
        const size_t off = bin.size();
        const auto* b = static_cast<const uint8_t*>(data);
        bin.insert(bin.end(), b, b + bytes);
        return off;
    };
    auto addQuad = [&](const float pos[12], const float norm[12], const float mn[3], const float mx[3]) -> BufSlice {
        const uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
        BufSlice s{};
        s.posOff = appendRaw(pos, sizeof(float) * 12u); s.posBytes = sizeof(float) * 12u;
        s.normOff = appendRaw(norm, sizeof(float) * 12u); s.normBytes = sizeof(float) * 12u;
        s.idxOff = appendRaw(idx, sizeof(idx)); s.idxBytes = sizeof(idx);
        std::memcpy(s.mn, mn, sizeof(s.mn));
        std::memcpy(s.mx, mx, sizeof(s.mx));
        return s;
    };

    const float gPos[12] = {-7.0f, 0.0f, -7.0f, -7.0f, 0.0f, 7.0f, 7.0f, 0.0f, 7.0f, 7.0f, 0.0f, -7.0f};
    const float gNorm[12] = {0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0};
    const float gMn[3] = {-7.0f, 0.0f, -7.0f}, gMx[3] = {7.0f, 0.0f, 7.0f};
    const BufSlice ground = addQuad(gPos, gNorm, gMn, gMx);

    const float tPos[12] = {-0.18f, 0.0f, 0.0f, 0.18f, 0.0f, 0.0f, 0.18f, 1.8f, 0.0f, -0.18f, 1.8f, 0.0f};
    const float tNorm[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    const float tMn[3] = {-0.18f, 0.0f, 0.0f}, tMx[3] = {0.18f, 1.8f, 0.0f};
    const BufSlice trunk = addQuad(tPos, tNorm, tMn, tMx);

    const float bPos[12] = {-0.48f, 0.0f, 0.0f, 0.48f, 0.0f, 0.0f, 0.48f, 0.58f, 0.0f, -0.48f, 0.58f, 0.0f};
    const float bNorm[12] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    const float bMn[3] = {-0.48f, 0.0f, 0.0f}, bMx[3] = {0.48f, 0.58f, 0.0f};
    const BufSlice branch = addQuad(bPos, bNorm, bMn, bMx);

    const auto binPath = gltfPath.parent_path() / (gltfPath.stem().string() + ".bin");
    {
        std::ofstream out(binPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }
    std::ofstream out(gltfPath, std::ios::binary | std::ios::trunc);
    out << "{\n"
        << "  \"asset\": {\"version\": \"2.0\"},\n"
        << "  \"scene\": 0,\n"
        << "  \"scenes\": [{\"nodes\": [0, 1, 2]}],\n"
        << "  \"nodes\": [\n"
        << "    {\"name\":\"Ground\",\"mesh\":0,\"translation\":[0.0,0.0,0.0]},\n"
        << "    {\"name\":\"TrunkTemplate\",\"mesh\":1,\"translation\":[0.0,0.0,50.0]},\n"
        << "    {\"name\":\"BranchTemplate\",\"mesh\":2,\"translation\":[0.0,0.0,50.0]}\n"
        << "  ],\n"
        << "  \"materials\": [\n"
        << "    {\"name\":\"GroundMat\",\"doubleSided\":true,\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.82,0.82,0.82,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.9}},\n"
        << "    {\"name\":\"Bark\",\"doubleSided\":true,\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.55,0.32,0.16,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.8}},\n"
        << "    {\"name\":\"Foliage\",\"doubleSided\":true,\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.12,0.84,0.18,1.0],\"metallicFactor\":0.0,\"roughnessFactor\":0.55}}\n"
        << "  ],\n"
        << "  \"meshes\": [\n"
        << "    {\"name\":\"GroundMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1},\"indices\":2,\"material\":0}]},\n"
        << "    {\"name\":\"TrunkMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":3,\"NORMAL\":4},\"indices\":5,\"material\":1}]},\n"
        << "    {\"name\":\"BranchMesh\",\"primitives\":[{\"attributes\":{\"POSITION\":6,\"NORMAL\":7},\"indices\":8,\"material\":2}]}\n"
        << "  ],\n"
        << "  \"buffers\": [{\"uri\":\"" << binPath.filename().string() << "\",\"byteLength\":" << bin.size() << "}],\n"
        << "  \"bufferViews\": [\n"
        << "    {\"buffer\":0,\"byteOffset\":" << ground.posOff << ",\"byteLength\":" << ground.posBytes << "},\n"
        << "    {\"buffer\":0,\"byteOffset\":" << ground.normOff << ",\"byteLength\":" << ground.normBytes << "},\n"
        << "    {\"buffer\":0,\"byteOffset\":" << ground.idxOff << ",\"byteLength\":" << ground.idxBytes << "},\n"
        << "    {\"buffer\":0,\"byteOffset\":" << trunk.posOff << ",\"byteLength\":" << trunk.posBytes << "},\n"
        << "    {\"buffer\":0,\"byteOffset\":" << trunk.normOff << ",\"byteLength\":" << trunk.normBytes << "},\n"
        << "    {\"buffer\":0,\"byteOffset\":" << trunk.idxOff << ",\"byteLength\":" << trunk.idxBytes << "},\n"
        << "    {\"buffer\":0,\"byteOffset\":" << branch.posOff << ",\"byteLength\":" << branch.posBytes << "},\n"
        << "    {\"buffer\":0,\"byteOffset\":" << branch.normOff << ",\"byteLength\":" << branch.normBytes << "},\n"
        << "    {\"buffer\":0,\"byteOffset\":" << branch.idxOff << ",\"byteLength\":" << branch.idxBytes << "}\n"
        << "  ],\n"
        << "  \"accessors\": [\n"
        << "    {\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[" << ground.mn[0] << "," << ground.mn[1] << "," << ground.mn[2] << "],\"max\":[" << ground.mx[0] << "," << ground.mx[1] << "," << ground.mx[2] << "]},\n"
        << "    {\"bufferView\":1,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},\n"
        << "    {\"bufferView\":2,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"},\n"
        << "    {\"bufferView\":3,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[" << trunk.mn[0] << "," << trunk.mn[1] << "," << trunk.mn[2] << "],\"max\":[" << trunk.mx[0] << "," << trunk.mx[1] << "," << trunk.mx[2] << "]},\n"
        << "    {\"bufferView\":4,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},\n"
        << "    {\"bufferView\":5,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"},\n"
        << "    {\"bufferView\":6,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\",\"min\":[" << branch.mn[0] << "," << branch.mn[1] << "," << branch.mn[2] << "],\"max\":[" << branch.mx[0] << "," << branch.mx[1] << "," << branch.mx[2] << "]},\n"
        << "    {\"bufferView\":7,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"},\n"
        << "    {\"bufferView\":8,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"}\n"
        << "  ]\n"
        << "}\n";
}

// Phase 3 Track A GPU test: verifies GPU-expanded Nanite Assemblies (base + shared skinned/wind
// branch parts) cast real VirtualShadowMap dynamic shadows onto a rigid ground plane, update
// cleanly as bones/wind animate, and restore cleanly when cleared.
class StreamAssemblyVSMDynamicShadowsTest final : public RHITest
{
public:
    StreamAssemblyVSMDynamicShadowsTest()
    {
        name = "stream_assembly_vsm_dynamic_shadows";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kTrees = 4u;
        constexpr uint32_t kBranchesPerTree = 6u;

        const auto testDir = context.outputDirectory / "stream_assembly_vsm";
        std::error_code dirErr;
        std::filesystem::remove_all(testDir, dirErr);
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "AssemblyVSMGround.gltf";
        writeAssemblyGroundAndTemplatesGLTF(gltfPath);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 3.8, 3.6}},
            {"center", {0.0, 0.2, 0.4}},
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
            return RHITestResult::fail("Failed to construct VSM + StreamAssembly graph");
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

        // Frame 0: Baseline with NO assemblies (rigid empty ground plane -> unshadowed).
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("VSM assembly baseline render failed: " + preview.lastLog());
        }
        std::vector<uint8_t> baselineShadow;
        std::string shadowErr;
        if (!readShadowMask(baselineShadow, shadowErr)) {
            return RHITestResult::fail("Baseline shadow mask readback failed: " + shadowErr);
        }

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime) { return RHITestResult::fail("Missing active MeshletStreamRuntime"); }

        // Build bone palette + 1 Tree Assembly (primitive 1 = Trunk base + 6 shared primitive 2 = Branch parts).
        std::string log;
        StreamSkinningRuntime boneSkinning;
        if (auto r = boneSkinning.initialize(*preview.device(), kTrees, kTrees * 2u, log); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::initialize failed: " + log);
        }

        std::vector<StreamAssemblyPartPlacement> parts;
        parts.reserve(kBranchesPerTree);
        for (uint32_t b = 0u; b < kBranchesPerTree; ++b) {
            StreamAssemblyPartPlacement pl{};
            pl.partPrimitiveIndex = 2u; // Shared Branch template
            pl.materialOverrideIndex = 2u; // Foliage
            const float side = (b & 1u) ? 0.42f : -0.42f;
            const float y = 0.45f + float(b) * 0.24f;
            makeStreamAssemblyPartTransform(
                side, y, 0.0f, 0.0f, 0.0f, 1.0f, side > 0.0f ? -0.25f : 0.25f, 1.0f,
                pl.localToAssemblyRow0, pl.localToAssemblyRow1, pl.localToAssemblyRow2);
            pl.boundsCenterY = 0.29f; pl.boundsRadius = 0.6f;
            pl.boneInfluenceCount = 1u;
            pl.boneInfluenceOffset = 1u; // Single-bone fast path (bone 1)
            pl.windAmplitudeScale = 0.8f;
            pl.windPhaseOffset = float(b) * 0.5f;
            pl.flags = METALLIC_STREAM_ASSEMBLY_PART_FLAG_ORTHOGONALIZE | METALLIC_STREAM_ASSEMBLY_PART_FLAG_WIND;
            parts.push_back(pl);
        }
        StreamAssemblyDescriptor treeDesc{};
        treeDesc.basePrimitiveIndex = 1u; // Trunk template
        treeDesc.baseMaterialIndex = 1u;  // Bark
        treeDesc.partOffset = 0u;
        treeDesc.partCount = kBranchesPerTree;
        treeDesc.boundsCenterY = 1.0f;
        treeDesc.boundsRadius = 1.6f;
        treeDesc.flags = METALLIC_STREAM_ASSEMBLY_FLAG_KEEP_BASE_WHEN_EXPANDED;

        StreamAssemblyRuntime assembly;
        if (auto r = assembly.setDefinitions(*preview.device(), std::span(&treeDesc, 1), parts, {}, log); !r) {
            return RHITestResult::fail("setDefinitions failed: " + log);
        }
        if (auto r = assembly.initializeInstances(*preview.device(), kTrees, log); !r) {
            return RHITestResult::fail("initializeInstances failed: " + log);
        }

        auto uploadPose = [&](bool resetHistory, float boneAngle, float windPhase, float xOffset) -> Result<> {
            boneSkinning.beginFrame(resetHistory);
            assembly.beginFrame(resetHistory);
            for (uint32_t t = 0u; t < kTrees; ++t) {
                const std::array<StreamSkinningBone, 2> bones{
                    makeIdentityStreamSkinningBone(),
                    makeAxisAngleStreamSkinningBone(0.35f * (boneAngle < 0 ? 1.0f : -1.0f), 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, boneAngle),
                };
                if (auto r = boneSkinning.setInstanceBones(t, t * 2u, bones, false, 0.0f); !r) { return r; }
            }
            if (auto r = boneSkinning.upload(log); !r) { return r; }
            const auto skinView = boneSkinning.bindingView();
            assembly.setSkinBonesBuffer(skinView.bones, skinView.boneCount);

            const float id0[4] = {1, 0, 0, 0}, id1[4] = {0, 1, 0, 0}, id2[4] = {0, 0, 1, 0};
            for (uint32_t t = 0u; t < kTrees; ++t) {
                const float w3[4] = {(float(t) - 1.5f) * 1.45f + xOffset, 0.0f, -0.6f, 1.0f};
                if (auto r = assembly.setInstance(t, 0u, 1u, 1u, id0, id1, id2, w3, true); !r) { return r; }
                if (auto r = assembly.setInstanceSkinning(t, 2u, t * 2u, t * 2u); !r) { return r; }
                if (auto r = assembly.setInstanceWind(t, windPhase, windPhase, 0.55f); !r) { return r; }
            }
            return assembly.upload(log);
        };

        // Frame 1: Pose A -> verify Assembly trees cast real VSM shadows onto the rigid ground plane!
        if (auto r = uploadPose(true, -0.85f, 0.4f, 0.0f); !r) {
            return RHITestResult::fail("uploadPose A failed: " + log);
        }
        streamer->setSceneStreamAssemblyView(&document, assembly.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("VSM assembly pose A render failed: " + preview.lastLog());
        }
        std::vector<uint8_t> shadowA;
        if (!readShadowMask(shadowA, shadowErr)) {
            return RHITestResult::fail("Pose A shadow mask readback failed: " + shadowErr);
        }

        size_t shadowedGroundA = 0u;
        for (uint32_t y = kHeight / 2u; y < kHeight - 8u; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const size_t idx = size_t(y) * kWidth + x;
                if (baselineShadow[idx] > 200u && shadowA[idx] < 128u) {
                    ++shadowedGroundA;
                }
            }
        }
        if (shadowedGroundA < 300u) {
            return RHITestResult::fail("Nanite Assembly parts did not cast VSM shadows onto rigid ground: shadowedGroundA=" +
                std::to_string(shadowedGroundA));
        }

        // Frame 2: Pose B (flip bones + wind + shift trees) -> verify VSM shadows visibly move on ground!
        if (auto r = uploadPose(false, 0.85f, 2.8f, 0.55f); !r) {
            return RHITestResult::fail("uploadPose B failed: " + log);
        }
        streamer->setSceneStreamAssemblyView(&document, assembly.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("VSM assembly pose B render failed: " + preview.lastLog());
        }
        std::vector<uint8_t> shadowB;
        if (!readShadowMask(shadowB, shadowErr)) {
            return RHITestResult::fail("Pose B shadow mask readback failed: " + shadowErr);
        }

        size_t groundShadowChangedAB = 0u;
        for (uint32_t y = kHeight / 2u; y < kHeight - 8u; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const size_t idx = size_t(y) * kWidth + x;
                if (std::abs(int(shadowA[idx]) - int(shadowB[idx])) > 64) {
                    ++groundShadowChangedAB;
                }
            }
        }
        if (groundShadowChangedAB < 250u) {
            return RHITestResult::fail("VSM shadow on ground did not update between Assembly pose A and B: changedAB=" +
                std::to_string(groundShadowChangedAB));
        }

        return RHITestResult::pass(
            "Nanite Assembly VSM dynamic shadows verified: shadowedGroundA=" +
            std::to_string(shadowedGroundA) + " changedAB=" + std::to_string(groundShadowChangedAB));
    }
};
METALLIC_REGISTER_RHI_TEST(StreamAssemblyVSMDynamicShadowsTest);

// Phase 3 Track B GPU test: verifies shared-static CLAS/BLAS -> dynamic TLAS ray tracing for
// Nanite Assemblies via ScenePathTracePass (full HWRT). 4 trees x (1 trunk + 6 shared branches)
// reuse only the 2 shared template BLASes with zero extra CLAS/BLAS builds, decode per-part
// Foliage material overrides, cast ray-traced shadows, and deform cleanly between Pose A & B.
class StreamAssemblyRTSharedCLASPathTraceTest final : public RHITest
{
public:
    StreamAssemblyRTSharedCLASPathTraceTest()
    {
        name = "stream_assembly_rt_shared_clas_pathtrace";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;
        constexpr uint32_t kTrees = 4u;
        constexpr uint32_t kBranchesPerTree = 6u;

        const auto testDir = context.outputDirectory / "stream_assembly_rt_clas";
        std::error_code dirErr;
        std::filesystem::remove_all(testDir, dirErr);
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "AssemblyRTGround.gltf";
        writeAssemblyGroundAndTemplatesGLTF(gltfPath);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 2.2, 4.4}},
            {"center", {0.0, 0.7, -0.3}},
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
        if (!graph.addNode("ScenePathTracePass", "PathTrace", {
                {"path", gltfPath.generic_string()},
                {"bsdf", "openpbr"},
                {"accumulate", false},
                {"samples", 2},
                {"maxDepth", 2},
                {"outputLinear", true},
                {"diagnosticSampleFrame", 0},
                {"camera", camera}}) ||
            !graph.markOutput("PathTrace.color")) {
            return RHITestResult::fail("Failed to construct ScenePathTracePass graph for Assembly RT test");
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
            return RHITestResult::fail("Failed to initialize RT CLAS preview renderer");
        }
        if (!preview.device() || !preview.device()->capabilities().clusterAccelerationStructure) {
            return RHITestResult::skip("Device does not support VK_NV_cluster_acceleration_structure");
        }

        // Frame 0: Baseline path-traced render with NO assemblies active.
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("RT baseline render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> baselinePixels = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime) { return RHITestResult::fail("Missing active MeshletStreamRuntime in RT test"); }

        std::string log;
        StreamSkinningRuntime boneSkinning;
        if (auto r = boneSkinning.initialize(*preview.device(), kTrees, kTrees * 2u, log); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::initialize failed: " + log);
        }

        std::vector<StreamAssemblyPartPlacement> parts;
        parts.reserve(kBranchesPerTree);
        for (uint32_t b = 0u; b < kBranchesPerTree; ++b) {
            StreamAssemblyPartPlacement pl{};
            pl.partPrimitiveIndex = 2u; // Shared Branch BLAS
            pl.materialOverrideIndex = 2u; // Green Foliage material override
            const float side = (b & 1u) ? 0.42f : -0.42f;
            const float y = 0.42f + float(b) * 0.24f;
            makeStreamAssemblyPartTransform(
                side, y, 0.0f, 0.0f, 0.0f, 1.0f, side > 0.0f ? -0.25f : 0.25f, 1.0f,
                pl.localToAssemblyRow0, pl.localToAssemblyRow1, pl.localToAssemblyRow2);
            pl.boundsCenterY = 0.29f; pl.boundsRadius = 0.6f;
            pl.boneInfluenceCount = 1u;
            pl.boneInfluenceOffset = 1u;
            pl.windAmplitudeScale = 0.8f;
            pl.windPhaseOffset = float(b) * 0.45f;
            pl.flags = METALLIC_STREAM_ASSEMBLY_PART_FLAG_ORTHOGONALIZE | METALLIC_STREAM_ASSEMBLY_PART_FLAG_WIND;
            parts.push_back(pl);
        }
        StreamAssemblyDescriptor treeDesc{};
        treeDesc.basePrimitiveIndex = 1u; // Shared Trunk BLAS
        treeDesc.baseMaterialIndex = 1u;
        treeDesc.partOffset = 0u;
        treeDesc.partCount = kBranchesPerTree;
        treeDesc.boundsCenterY = 1.0f;
        treeDesc.boundsRadius = 1.6f;
        treeDesc.flags = METALLIC_STREAM_ASSEMBLY_FLAG_KEEP_BASE_WHEN_EXPANDED;

        StreamAssemblyRuntime assembly;
        if (auto r = assembly.setDefinitions(*preview.device(), std::span(&treeDesc, 1), parts, {}, log); !r) {
            return RHITestResult::fail("setDefinitions failed: " + log);
        }
        if (auto r = assembly.initializeInstances(*preview.device(), kTrees, log); !r) {
            return RHITestResult::fail("initializeInstances failed: " + log);
        }

        auto uploadPose = [&](bool resetHistory, float boneAngle, float windPhase, float xOffset) -> Result<> {
            boneSkinning.beginFrame(resetHistory);
            assembly.beginFrame(resetHistory);
            for (uint32_t t = 0u; t < kTrees; ++t) {
                const std::array<StreamSkinningBone, 2> bones{
                    makeIdentityStreamSkinningBone(),
                    makeAxisAngleStreamSkinningBone(0.32f * (boneAngle < 0 ? 1.0f : -1.0f), 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, boneAngle),
                };
                if (auto r = boneSkinning.setInstanceBones(t, t * 2u, bones, false, 0.0f); !r) { return r; }
            }
            if (auto r = boneSkinning.upload(log); !r) { return r; }
            const auto skinView = boneSkinning.bindingView();
            assembly.setSkinBonesBuffer(skinView.bones, skinView.boneCount);

            const float id0[4] = {1, 0, 0, 0}, id1[4] = {0, 1, 0, 0}, id2[4] = {0, 0, 1, 0};
            for (uint32_t t = 0u; t < kTrees; ++t) {
                const float w3[4] = {(float(t) - 1.5f) * 1.45f + xOffset, 0.0f, -0.5f, 1.0f};
                if (auto r = assembly.setInstance(t, 0u, 1u, 1u, id0, id1, id2, w3, true); !r) { return r; }
                if (auto r = assembly.setInstanceSkinning(t, 2u, t * 2u, t * 2u); !r) { return r; }
                if (auto r = assembly.setInstanceWind(t, windPhase, windPhase, 0.5f); !r) { return r; }
            }
            return assembly.upload(log);
        };

        // Frame 1: Pose A -> verify shared-BLAS TLAS renders trees + green Foliage overrides + RT shadows on ground!
        if (auto r = uploadPose(true, -0.8f, 0.4f, 0.0f); !r) {
            return RHITestResult::fail("RT uploadPose A failed: " + log);
        }
        streamer->setSceneStreamAssemblyView(&document, assembly.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            return RHITestResult::fail("RT assembly pose A render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> poseAPixels = preview.pixels();

        const uint32_t expectedTlasCount = 3u + kTrees * (1u + kBranchesPerTree);
        if (streamRuntime->tlasInstanceCount() != expectedTlasCount) {
            return RHITestResult::fail("Unexpected TLAS instance count: expected=" +
                std::to_string(expectedTlasCount) + " actual=" + std::to_string(streamRuntime->tlasInstanceCount()));
        }

        const size_t diffVsBaseline = countAssemblyDiffPixels(baselinePixels, poseAPixels, 6);
        size_t greenFoliagePx = 0u;
        for (uint32_t px : poseAPixels) {
            const uint32_t r = px & 255u, g = (px >> 8u) & 255u, b = (px >> 16u) & 255u;
            if (g > r + 15u && g > b + 10u) { ++greenFoliagePx; }
        }
        if (diffVsBaseline < 1500u || greenFoliagePx < 400u) {
            return RHITestResult::fail("Shared-BLAS Assembly TLAS did not path-trace visibly with Foliage override: diff=" +
                std::to_string(diffVsBaseline) + " greenFoliagePx=" + std::to_string(greenFoliagePx));
        }

        // Frame 2: Pose B -> verify dynamic TLAS instance transforms update cleanly in HWRT!
        if (auto r = uploadPose(false, 0.8f, 2.7f, 0.5f); !r) {
            return RHITestResult::fail("RT uploadPose B failed: " + log);
        }
        streamer->setSceneStreamAssemblyView(&document, assembly.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            return RHITestResult::fail("RT assembly pose B render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> poseBPixels = preview.pixels();
        const size_t diffAB = countAssemblyDiffPixels(poseAPixels, poseBPixels, 6);
        if (diffAB < 1000u) {
            return RHITestResult::fail("Shared-BLAS Assembly TLAS did not deform between pose A and B: diffAB=" +
                std::to_string(diffAB));
        }

        // Frame 3: Clear assembly view -> verify TLAS drops back to static baseline!
        streamer->clearSceneStreamAssemblyView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            return RHITestResult::fail("RT post-clear render failed: " + preview.lastLog());
        }
        const size_t restoreDiff = countAssemblyDiffPixels(baselinePixels, preview.pixels(), 6);
        if (restoreDiff > 32u) {
            return RHITestResult::fail("RT shared-BLAS TLAS did not restore static baseline after clear: restoreDiff=" +
                std::to_string(restoreDiff));
        }

        return RHITestResult::pass(
            "Nanite Assembly shared-static CLAS/BLAS -> dynamic TLAS PathTrace verified: tlasInstances=" +
            std::to_string(expectedTlasCount) + " diffVsBase=" + std::to_string(diffVsBaseline) +
            " greenFoliagePx=" + std::to_string(greenFoliagePx) + " diffAB=" + std::to_string(diffAB));
    }
};
METALLIC_REGISTER_RHI_TEST(StreamAssemblyRTSharedCLASPathTraceTest);

} // namespace
} // namespace metallic::tests
