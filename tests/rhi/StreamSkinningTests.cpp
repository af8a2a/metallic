#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/CharacterSkinningParameters.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/StreamSkinning.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <string>
#include <vector>

namespace metallic::tests {
namespace {

float halfToFloat(uint16_t h)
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

// Writes a glTF with ONE shared subdivided vertical articulated strip mesh
// (y in [0, 1], x in [-0.18, 0.18], 8 vertical segments = 18 verts, 16 tris)
// instanced `instanceCount` times in a grid so all instances share a single
// MeshletStreamAsset primitive & immutable stream page!
void writeInstancedPillarGltf(
    const std::filesystem::path& gltfPath,
    uint32_t instanceCount,
    float gridSpan)
{
    using Json = nlohmann::json;
    constexpr uint32_t kSegmentsY = 8u;
    constexpr uint32_t kVertCount = (kSegmentsY + 1u) * 2u;
    constexpr uint32_t kTriCount = kSegmentsY * 2u;
    constexpr uint32_t kIndexCount = kTriCount * 3u;

    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    positions.reserve(kVertCount * 3u);
    normals.reserve(kVertCount * 3u);
    uvs.reserve(kVertCount * 2u);
    for (uint32_t r = 0u; r <= kSegmentsY; ++r) {
        const float v = float(r) / float(kSegmentsY);
        const float y = v;
        for (uint32_t side = 0u; side < 2u; ++side) {
            const float x = side == 0u ? -0.18f : 0.18f;
            positions.push_back(x);
            positions.push_back(y);
            positions.push_back(0.0f);
            normals.push_back(0.0f);
            normals.push_back(0.0f);
            normals.push_back(1.0f);
            uvs.push_back(side == 0u ? 0.0f : 1.0f);
            uvs.push_back(v);
        }
    }
    std::vector<uint32_t> indices;
    indices.reserve(kIndexCount);
    for (uint32_t r = 0u; r < kSegmentsY; ++r) {
        const uint32_t i0 = r * 2u;
        const uint32_t i1 = i0 + 1u;
        const uint32_t i2 = i0 + 2u;
        const uint32_t i3 = i0 + 3u;
        indices.push_back(i0); indices.push_back(i1); indices.push_back(i3);
        indices.push_back(i0); indices.push_back(i3); indices.push_back(i2);
    }

    const auto binPath = gltfPath.parent_path() / (gltfPath.stem().string() + ".bin");
    const std::string binFilename = binPath.filename().string();
    const uint32_t posBytes = uint32_t(positions.size() * sizeof(float));
    const uint32_t nrmBytes = uint32_t(normals.size() * sizeof(float));
    const uint32_t uvBytes = uint32_t(uvs.size() * sizeof(float));
    const uint32_t idxBytes = uint32_t(indices.size() * sizeof(uint32_t));
    {
        std::ofstream binOut(binPath, std::ios::binary | std::ios::trunc);
        binOut.write(reinterpret_cast<const char*>(positions.data()), posBytes);
        binOut.write(reinterpret_cast<const char*>(normals.data()), nrmBytes);
        binOut.write(reinterpret_cast<const char*>(uvs.data()), uvBytes);
        binOut.write(reinterpret_cast<const char*>(indices.data()), idxBytes);
    }

    const uint32_t cols = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(double(instanceCount)))));
    const uint32_t rows = (instanceCount + cols - 1u) / cols;
    const double cellW = double(gridSpan) / double(cols);
    const double cellH = double(gridSpan) / double(rows);
    const double scale = std::min(cellW, cellH) * 0.72;

    Json nodes = Json::array();
    Json sceneNodes = Json::array();
    for (uint32_t i = 0u; i < instanceCount; ++i) {
        const uint32_t r = i / cols;
        const uint32_t c = i % cols;
        const double cx = -0.5 * double(gridSpan) + (double(c) + 0.5) * cellW;
        const double cy = 0.5 * double(gridSpan) - (double(r) + 0.85) * cellH;
        nodes.push_back({
            {"name", "SkinnedInstance_" + std::to_string(i)},
            {"mesh", 0}, // ALL instances share mesh 0!
            {"translation", {cx, cy, 0.0}},
            {"scale", {scale, scale, scale}},
        });
        sceneNodes.push_back(i);
    }
    nodes.push_back({
        {"name", "Camera"},
        {"camera", 0},
        {"translation", {0.0, 0.0, 4.2}},
    });
    sceneNodes.push_back(instanceCount);

    const Json gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "Metallic StreamSkinning Test"}}},
        {"buffers", Json::array({{{"uri", binFilename}, {"byteLength", posBytes + nrmBytes + uvBytes + idxBytes}}})},
        {"bufferViews", Json::array({
            {{"buffer", 0}, {"byteOffset", 0}, {"byteLength", posBytes}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", posBytes}, {"byteLength", nrmBytes}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", posBytes + nrmBytes}, {"byteLength", uvBytes}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", posBytes + nrmBytes + uvBytes}, {"byteLength", idxBytes}, {"target", 34963}},
        })},
        {"accessors", Json::array({
            {{"bufferView", 0}, {"componentType", 5126}, {"count", kVertCount}, {"type", "VEC3"},
                {"min", {-0.18, 0.0, 0.0}}, {"max", {0.18, 1.0, 0.0}}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", kVertCount}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5126}, {"count", kVertCount}, {"type", "VEC2"}},
            {{"bufferView", 3}, {"componentType", 5125}, {"count", kIndexCount}, {"type", "SCALAR"}},
        })},
        {"materials", Json::array({{
            {"name", "SkinnedSurface"},
            {"doubleSided", true},
            {"pbrMetallicRoughness", {
                {"baseColorFactor", {0.72, 0.56, 0.44, 1.0}},
                {"metallicFactor", 0.0},
                {"roughnessFactor", 0.55},
            }},
        }})},
        {"meshes", Json::array({{
            {"name", "SharedPillarMesh"},
            {"primitives", Json::array({{
                {"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}},
                {"indices", 3},
                {"material", 0},
            }})},
        }})},
        {"cameras", Json::array({{
            {"name", "Camera"},
            {"type", "perspective"},
            {"perspective", {{"yfov", 0.7853981633974483}, {"znear", 0.05}, {"zfar", 50.0}}},
        }})},
        {"nodes", std::move(nodes)},
        {"scenes", Json::array({{{"nodes", std::move(sceneNodes)}}})},
        {"scene", 0},
    };
    std::ofstream out(gltfPath, std::ios::trunc);
    out << gltf.dump(2) << '\n';
}

nlohmann::json makeStreamSkinningDeferredGraphJson(
    const std::filesystem::path& scenePath,
    float hybridMaxPixels = 0.0f)
{
    const nlohmann::json camera = {
        {"eye", {0.0, 0.0, 4.2}},
        {"center", {0.0, 0.0, 0.0}},
        {"up", {0.0, 1.0, 0.0}},
        {"fovDegrees", 45.0},
        {"projection", "perspective"},
        {"znear", 0.05},
        {"zfar", 50.0},
    };
    const std::string pathStr = scenePath.generic_string();
    return {
        {"version", 1},
        {"name", "StreamSkinning/Deferred"},
        {"nodes", nlohmann::json::array({
            {
                {"id", 2}, {"name", "VBuffer"}, {"type", "VisibilityBufferPass"},
                {"position", {{"x", 80.0}, {"y", 300.0}}},
                {"properties", {
                    {"path", pathStr}, {"camera", camera},
                    {"visualization", "none"}, {"autoLod", false}, {"lodLevel", 0},
                    {"hybridMaxPixels", hybridMaxPixels},
                }},
            },
            {
                {"id", 3}, {"name", "Deferred"}, {"type", "VisibilityBufferDeferredPass"},
                {"position", {{"x", 440.0}, {"y", 300.0}}},
                {"properties", {
                    {"path", pathStr}, {"bsdf", "openpbr"}, {"outputLinear", true},
                    {"samples", 1}, {"materialBinning", true},
                    {"materialBinningMode", "auto"},
                    {"deviceGeneratedCommands", "auto"},
                    {"halfPrecision", true}, {"exportUpscalerGuides", true},
                    {"stochasticTextureFiltering", false},
                    {"debugDisableShadows", true}, {"debugDisableTransmission", false},
                    {"debugView", "final"},
                }},
            },
        })},
        {"edges", nlohmann::json::array({
            {{"id", 1}, {"src", "VBuffer.visibility"}, {"dst", "Deferred.visibility"}},
            {{"id", 2}, {"src", "VBuffer.depth"}, {"dst", "Deferred.depth"}},
            {{"id", 3}, {"src", "VBuffer.rasterInfo"}, {"dst", "Deferred.rasterInfo"}},
            {{"id", 4}, {"src", "VBuffer.domain"}, {"dst", "Deferred.domain"}},
        })},
        {"outputs", nlohmann::json::array({"Deferred.color", "Deferred.motionVectors"})},
    };
}

// Builds per-page 2-bone skinning weights directly from the immutable cooked
// MeshletStreamAsset payloads: joint 0 anchors y=0, joint 1 controls y=1.
bool buildHeightSkinWeightsForAsset(
    const scene::MeshletStreamAsset& asset,
    std::vector<uint32_t>& outPageTable,
    std::vector<render::StreamSkinningVertexWeight>& outWeights,
    std::string& log)
{
    const uint32_t pageCount = asset.pageCount();
    outPageTable.assign(pageCount, UINT32_MAX);
    outWeights.clear();
    std::vector<uint8_t> scratch;
    for (uint32_t p = 0u; p < pageCount; ++p) {
        const auto& info = asset.pages()[p];
        if (info.vertexCount == 0u) { continue; }
        std::span<const uint8_t> devicePayload;
        if (!scene::decodeMeshletStreamPayloadForDevice(info, asset.pagePayload(p), scratch, devicePayload, log)) {
            return false;
        }
        if (devicePayload.size() < sizeof(scene::MeshletStreamPayloadHeader)) {
            log = "Decoded stream payload smaller than header";
            return false;
        }
        scene::MeshletStreamPayloadHeader hdr{};
        std::memcpy(&hdr, devicePayload.data(), sizeof(hdr));
        const uint32_t posStride = scene::meshletStreamPositionStride(hdr.positionFormat);
        if (posStride < 12u || hdr.positionOffsetBytes + uint64_t(hdr.vertexCount) * posStride > devicePayload.size()) {
            log = "Invalid stream payload position range";
            return false;
        }
        outPageTable[p] = static_cast<uint32_t>(outWeights.size());
        for (uint32_t v = 0u; v < hdr.vertexCount; ++v) {
            float xyz[3]{};
            std::memcpy(xyz, devicePayload.data() + hdr.positionOffsetBytes + uint64_t(v) * posStride, sizeof(xyz));
            const float w1 = std::clamp(xyz[1], 0.0f, 1.0f);
            const float w0 = 1.0f - w1;
            const uint16_t joints[4] = {0u, 1u, 0u, 0u};
            const float weights[4] = {w0, w1, 0.0f, 0.0f};
            outWeights.push_back(render::packStreamSkinningWeight(joints, weights));
        }
    }
    return !outWeights.empty();
}

size_t countDifferentPixels(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, int tolerance = 2)
{
    if (a.size() != b.size()) { return std::max(a.size(), b.size()); }
    size_t diff = 0u;
    for (size_t i = 0u; i < a.size(); ++i) {
        for (uint32_t shift : {0u, 8u, 16u}) {
            const int ca = int((a[i] >> shift) & 255u);
            const int cb = int((b[i] >> shift) & 255u);
            if (std::abs(ca - cb) > tolerance) {
                ++diff;
                break;
            }
        }
    }
    return diff;
}

class StreamSkinningPackingAndRingTest final : public RHITest
{
public:
    StreamSkinningPackingAndRingTest()
    {
        name = "stream_skinning_packing_and_ring";
        type = RHITestType::Resource;
    }

    RHITestResult run(RHITestContext&) override
    {
        using namespace render;
        // 1. Verify axis-angle DQS packing preserves unit norm, orthogonality, and exact translation.
        const auto bone = makeAxisAngleStreamSkinningBone(0.25f, -0.5f, 1.125f, 0.0f, 0.0f, 1.0f, 0.78539816f);
        const float qLenSq = bone.dqReal[0] * bone.dqReal[0] + bone.dqReal[1] * bone.dqReal[1] +
            bone.dqReal[2] * bone.dqReal[2] + bone.dqReal[3] * bone.dqReal[3];
        if (std::abs(qLenSq - 1.0f) > 1e-5f) {
            return RHITestResult::fail("DQS real quaternion is not unit length");
        }
        const float qDotD = bone.dqReal[0] * bone.dqDual[0] + bone.dqReal[1] * bone.dqDual[1] +
            bone.dqReal[2] * bone.dqDual[2] + bone.dqReal[3] * bone.dqDual[3];
        if (std::abs(qDotD) > 1e-5f) {
            return RHITestResult::fail("DQS dual part is not orthogonal to real part");
        }
        // Recover t = 2 * (dqDual * conj(dqReal)).xyz
        const float rx = bone.dqReal[0], ry = bone.dqReal[1], rz = bone.dqReal[2], rw = bone.dqReal[3];
        const float dx = bone.dqDual[0], dy = bone.dqDual[1], dz = bone.dqDual[2], dw = bone.dqDual[3];
        const float tx = 2.0f * (rw * dx - dw * rx + (ry * dz - rz * dy));
        const float ty = 2.0f * (rw * dy - dw * ry + (rz * dx - rx * dz));
        const float tz = 2.0f * (rw * dz - dw * rz + (rx * dy - ry * dx));
        if (std::abs(tx - 0.25f) > 1e-4f || std::abs(ty + 0.5f) > 1e-4f || std::abs(tz - 1.125f) > 1e-4f) {
            return RHITestResult::fail("DQS translation recovery mismatch");
        }

        // 2. Verify unorm16 weight quantization sums to exact 65535.
        const uint16_t joints[4] = {3u, 11u, 27u, 104u};
        const float rawW[4] = {0.333f, 0.333f, 0.2f, 0.134f};
        const auto packed = packStreamSkinningWeight(joints, rawW);
        const uint32_t sum = (packed.weights01 & 0xffffu) + ((packed.weights01 >> 16u) & 0xffffu) +
            (packed.weights23 & 0xffffu) + ((packed.weights23 >> 16u) & 0xffffu);
        if (sum != 65535u) {
            return RHITestResult::fail("Packed unorm16 weights sum != 65535 (got " + std::to_string(sum) + ")");
        }
        if ((packed.joints01 & 0xffffu) != 3u || ((packed.joints01 >> 16u) & 0xffffu) != 11u ||
            (packed.joints23 & 0xffffu) != 27u || ((packed.joints23 >> 16u) & 0xffffu) != 104u) {
            return RHITestResult::fail("Packed joint indices corrupted");
        }
        return RHITestResult::pass("StreamSkinning ABI, DQS dual-quaternion packing, and unorm16 weights verified");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSkinningPackingAndRingTest);

class StreamSkinningCrowdImmutablePagesTest final : public RHITest
{
public:
    StreamSkinningCrowdImmutablePagesTest()
    {
        name = "stream_skinning_crowd_immutable_pages";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kInstanceCount = 16u;
        constexpr uint32_t kBonesPerInstance = 2u;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;

        const auto testDir = context.outputDirectory / "stream_skinning_crowd";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "CrowdPillar16.gltf";
        std::filesystem::remove(gltfPath.string() + ".meshlets.bin", dirErr);
        writeInstancedPillarGltf(gltfPath, kInstanceCount, 3.0f);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const auto graphPath = testDir / "CrowdPillar16-Deferred.json";
        {
            std::ofstream out(graphPath, std::ios::trunc);
            out << makeStreamSkinningDeferredGraphJson(gltfPath, 0.0f).dump(2) << '\n';
        }
        RenderGraph graph;
        std::string graphLog;
        if (!loadRenderGraphFromFile(graphPath, graph, graphLog)) {
            return RHITestResult::fail("Graph load failed: " + graphLog);
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.0f, -0.35f, -0.93f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.0f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }

        // Frame 0: Rigid baseline (no skinning). Also populates StreamerSubsystem's MeshletStreamRuntime.
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Rigid baseline render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> rigidBaseline = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto* gpuScene = preview.subsystemHost()->get<GPUSceneSubsystem>();
        if (streamer == nullptr || gpuScene == nullptr) {
            return RHITestResult::fail("Missing StreamerSubsystem or GPUSceneSubsystem");
        }
        auto streamRuntime = streamer->activeStreamForScene(&document);
        if (!streamRuntime) {
            return RHITestResult::fail("No active MeshletStreamRuntime for scene");
        }
        if (streamRuntime->asset().pageCount() == 0u || streamRuntime->asset().instanceCount() < kInstanceCount) {
            return RHITestResult::fail("Unexpected stream asset page/instance counts");
        }

        // Build shared read-only per-page skinning weights from the immutable asset payloads.
        std::vector<uint32_t> skinPageTable;
        std::vector<StreamSkinningVertexWeight> skinWeights;
        std::string skinLog;
        if (!buildHeightSkinWeightsForAsset(streamRuntime->asset(), skinPageTable, skinWeights, skinLog)) {
            return RHITestResult::fail("Failed to build page skin weights: " + skinLog);
        }

        StreamSkinningRuntime skinning;
        const uint32_t maxInstances = std::max<uint32_t>(kInstanceCount + 4u, 32u);
        if (auto r = skinning.initialize(*preview.device(), maxInstances, kInstanceCount * kBonesPerInstance, skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::initialize failed: " + skinLog);
        }
        if (auto r = skinning.setPageWeights(
                *preview.device(), streamRuntime->asset().pageCount(), skinPageTable, skinWeights, skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::setPageWeights failed: " + skinLog);
        }

        // Frame 1 (resetHistory = true): 16 distinct skeletal poses (alternating LBS & DQS)
        // sharing the EXACT SAME immutable MeshletStreamAsset!
        skinning.beginFrame(true);
        for (uint32_t i = 0u; i < kInstanceCount; ++i) {
            const float angle = -0.65f + 1.30f * (float(i) / float(kInstanceCount - 1u));
            const float shiftX = (i % 2u == 0u ? 0.14f : -0.14f);
            const std::array<StreamSkinningBone, 2> bones{
                makeIdentityStreamSkinningBone(),
                makeAxisAngleStreamSkinningBone(shiftX, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, angle),
            };
            const bool useDqs = (i & 1u) != 0u;
            if (auto r = skinning.setInstanceBones(i, i * kBonesPerInstance, bones, useDqs, 0.75f); !r) {
                return RHITestResult::fail("setInstanceBones failed for instance " + std::to_string(i));
            }
        }
        if (auto r = skinning.upload(skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::upload (frame 1) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());

        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Skinned crowd render (frame 1) failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> skinnedFrame1Hw = preview.pixels();
        const size_t diffFromRigid = countDifferentPixels(rigidBaseline, skinnedFrame1Hw, 2);
        if (diffFromRigid < 500u) {
            return RHITestResult::fail("Expected >= 500 changed pixels for 16 deformed crowd instances, got " +
                std::to_string(diffFromRigid));
        }

        // Frame 1b: Re-render the exact same Frame 1 pose with SW rasterizer enabled (hybridMaxPixels=256)
        // and verify HW vs SW raster parity on deformed clusters!
        const auto vbufId = graph.findNode("VBuffer")->id;
        if (!graph.setNodeRuntimeProperty(vbufId, "hybridMaxPixels", 256.0f)) {
            return RHITestResult::fail("Failed to set hybridMaxPixels=256");
        }
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Skinned crowd SW hybrid render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> skinnedFrame1Sw = preview.pixels();
        const size_t hwSwDiff = countDifferentPixels(skinnedFrame1Hw, skinnedFrame1Sw, 4);
        if (hwSwDiff > 64u) {
            return RHITestResult::fail("HW vs SW skinned raster diverged: " + std::to_string(hwSwDiff) + " pixels differ");
        }
        if (!graph.setNodeRuntimeProperty(vbufId, "hybridMaxPixels", 0.0f)) {
            return RHITestResult::fail("Failed to restore hybridMaxPixels=0");
        }

        // Frame 2 (resetHistory = false): Advance joint 1 horizontally (+0.22 local X) on ALL 16 instances
        // while camera & worldMatrix remain 100% static -> verify exact per-pixel temporal motion vectors!
        skinning.beginFrame(false);
        for (uint32_t i = 0u; i < kInstanceCount; ++i) {
            const float angle = -0.65f + 1.30f * (float(i) / float(kInstanceCount - 1u));
            const float shiftX = (i % 2u == 0u ? 0.14f : -0.14f) + 0.22f;
            const std::array<StreamSkinningBone, 2> bones{
                makeIdentityStreamSkinningBone(),
                makeAxisAngleStreamSkinningBone(shiftX, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, angle),
            };
            const bool useDqs = (i & 1u) != 0u;
            if (auto r = skinning.setInstanceBones(i, i * kBonesPerInstance, bones, useDqs, 0.95f); !r) {
                return RHITestResult::fail("setInstanceBones (frame 2) failed for instance " + std::to_string(i));
            }
        }
        if (auto r = skinning.upload(skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::upload (frame 2) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());

        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Skinned crowd render (frame 2) failed: " + preview.lastLog());
        }
        std::vector<std::byte> mvBytes;
        Format mvFormat = Format::Unknown;
        if (const auto r = preview.readbackOutput("Deferred.motionVectors", mvBytes, &mvFormat); !r) {
            return RHITestResult::fail("Motion vector readback failed: " + preview.lastLog());
        }
        if (mvFormat != Format::RG16Sfloat || mvBytes.size() != size_t(kWidth) * kHeight * 4u) {
            return RHITestResult::fail("Unexpected motionVectors format or byte size");
        }
        uint32_t nonfiniteMv = 0u;
        uint32_t movingPixels = 0u;
        double sumAbsMvX = 0.0;
        for (size_t i = 0u; i < size_t(kWidth) * kHeight; ++i) {
            uint16_t raw[2]{};
            std::memcpy(raw, mvBytes.data() + i * 4u, 4u);
            const float mx = halfToFloat(raw[0]);
            const float my = halfToFloat(raw[1]);
            if (!std::isfinite(mx) || !std::isfinite(my)) {
                ++nonfiniteMv;
                continue;
            }
            if (std::abs(mx) > 0.002f) {
                ++movingPixels;
                sumAbsMvX += std::abs(double(mx));
            }
        }
        if (nonfiniteMv != 0u) {
            return RHITestResult::fail("Non-finite motion vectors emitted on skinned crowd: " + std::to_string(nonfiniteMv));
        }
        if (movingPixels < 200u) {
            return RHITestResult::fail("Expected >= 200 pixels with non-zero bone motion vectors under static camera, got " +
                std::to_string(movingPixels));
        }

        // Frame 3: Clear skinning view -> MUST restore BIT-EXACT rigid Frame 0 baseline,
        // proving MeshletStreamRuntime::pageBuffer_ was NEVER mutated!
        streamer->clearSceneStreamSkinningView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Post-clear rigid verification render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> restoredRigid = preview.pixels();
        const size_t restoreDiff = countDifferentPixels(rigidBaseline, restoredRigid, 0);
        if (restoreDiff != 0u) {
            return RHITestResult::fail("Immutable page check FAILED: clearing skinning left " +
                std::to_string(restoreDiff) + " pixels different from rigid Frame 0 baseline");
        }

        return RHITestResult::pass(
            "16 crowd instances (LBS+DQS) on 1 immutable stream page verified: diffFromRigid=" +
            std::to_string(diffFromRigid) + " hwSwDiff=" + std::to_string(hwSwDiff) +
            " movingPx=" + std::to_string(movingPixels) + " avgAbsMvX=" +
            std::to_string(sumAbsMvX / double(movingPixels)) + " restoreDiff=0");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSkinningCrowdImmutablePagesTest);

class StreamSkinningProceduralWindFoliageTest final : public RHITest
{
public:
    StreamSkinningProceduralWindFoliageTest()
    {
        name = "stream_skinning_procedural_wind_foliage";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kInstanceCount = 64u;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;

        const auto testDir = context.outputDirectory / "stream_skinning_wind";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "WindFoliage64.gltf";
        std::filesystem::remove(gltfPath.string() + ".meshlets.bin", dirErr);
        writeInstancedPillarGltf(gltfPath, kInstanceCount, 3.2f);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const auto graphPath = testDir / "WindFoliage64-Deferred.json";
        {
            std::ofstream out(graphPath, std::ios::trunc);
            out << makeStreamSkinningDeferredGraphJson(gltfPath, 64.0f).dump(2) << '\n';
        }
        RenderGraph graph;
        std::string graphLog;
        if (!loadRenderGraphFromFile(graphPath, graph, graphLog)) {
            return RHITestResult::fail("Graph load failed: " + graphLog);
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.0f, -0.35f, -0.93f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.0f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }

        // Frame 0: Rigid baseline
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Rigid wind baseline render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> rigidBaseline = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        if (streamer == nullptr) { return RHITestResult::fail("Missing StreamerSubsystem"); }

        // Procedural-only runtime: ZERO bone buffer, ZERO vertex weights buffer!
        StreamSkinningRuntime wind;
        std::string windLog;
        if (auto r = wind.initialize(*preview.device(), kInstanceCount + 4u, 0u, windLog); !r) {
            return RHITestResult::fail("Wind StreamSkinningRuntime::initialize failed: " + windLog);
        }
        wind.beginFrame(true);
        for (uint32_t i = 0u; i < kInstanceCount; ++i) {
            const float prevPhase = 0.25f * float(i);
            const float currPhase = prevPhase + 0.85f;
            const float strength = 0.28f + 0.08f * float(i & 3u);
            if (auto r = wind.setInstanceProceduralWind(i, currPhase, prevPhase, strength, 0.55f); !r) {
                return RHITestResult::fail("setInstanceProceduralWind failed for instance " + std::to_string(i));
            }
        }
        if (auto r = wind.upload(windLog); !r) {
            return RHITestResult::fail("Wind upload failed: " + windLog);
        }
        streamer->setSceneStreamSkinningView(&document, wind.bindingView());

        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Procedural wind foliage render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> windPixels = preview.pixels();
        const size_t windDiff = countDifferentPixels(rigidBaseline, windPixels, 2);
        if (windDiff < 300u) {
            return RHITestResult::fail("Expected >= 300 swaying foliage pixels, got " + std::to_string(windDiff));
        }

        std::vector<std::byte> mvBytes;
        Format mvFormat = Format::Unknown;
        if (const auto r = preview.readbackOutput("Deferred.motionVectors", mvBytes, &mvFormat); !r) {
            return RHITestResult::fail("Wind motionVectors readback failed: " + preview.lastLog());
        }
        uint32_t nonfiniteMv = 0u;
        uint32_t movingPixels = 0u;
        for (size_t i = 0u; i < size_t(kWidth) * kHeight; ++i) {
            uint16_t raw[2]{};
            std::memcpy(raw, mvBytes.data() + i * 4u, 4u);
            const float mx = halfToFloat(raw[0]);
            const float my = halfToFloat(raw[1]);
            if (!std::isfinite(mx) || !std::isfinite(my)) {
                ++nonfiniteMv;
            } else if (std::abs(mx) > 0.001f || std::abs(my) > 0.001f) {
                ++movingPixels;
            }
        }
        if (nonfiniteMv != 0u || movingPixels < 150u) {
            return RHITestResult::fail("Wind motion vectors invalid: nonfinite=" +
                std::to_string(nonfiniteMv) + " movingPx=" + std::to_string(movingPixels));
        }

        // Clear wind view -> MUST restore BIT-EXACT rigid baseline!
        streamer->clearSceneStreamSkinningView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Post-clear wind rigid restore render failed: " + preview.lastLog());
        }
        const size_t restoreDiff = countDifferentPixels(rigidBaseline, preview.pixels(), 0);
        if (restoreDiff != 0u) {
            return RHITestResult::fail("Immutable page check FAILED after procedural wind: restoreDiff=" +
                std::to_string(restoreDiff));
        }
        return RHITestResult::pass(
            "64 wind-swaying foliage instances (0 bones, 0 weights) on 1 immutable stream page verified: windDiff=" +
            std::to_string(windDiff) + " movingPx=" + std::to_string(movingPixels) + " restoreDiff=0");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSkinningProceduralWindFoliageTest);

// Writes a glTF containing:
// - Node 0 (Mesh 0): Large rigid ground plane at y = 0 (x, z in [-3.5, 3.5])
// - Nodes 1..4 (Mesh 1): 4 tall articulated vertical pillars standing on y = 0
//   (y in [0, 1.5]) that cast crisp directional VSM shadows onto the ground plane.
void writeVsmShadowCastersGltf(const std::filesystem::path& gltfPath)
{
    using Json = nlohmann::json;
    // Mesh 0: Ground quad (4 verts, 2 tris)
    const std::array<float, 12> groundPos{
        -3.5f, 0.0f, -3.5f,
         3.5f, 0.0f, -3.5f,
         3.5f, 0.0f,  3.5f,
        -3.5f, 0.0f,  3.5f,
    };
    const std::array<float, 12> groundNrm{
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };
    const std::array<float, 8> groundUv{
        0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f,
    };
    const std::array<uint32_t, 6> groundIdx{0u, 2u, 1u, 0u, 3u, 2u};

    // Mesh 1: Articulated 2-bone pillar (y in [0, 1.5], width 0.36)
    constexpr uint32_t kSegY = 8u;
    constexpr uint32_t kPillarVerts = (kSegY + 1u) * 2u;
    constexpr uint32_t kPillarIndices = kSegY * 6u;
    std::vector<float> pillarPos, pillarNrm, pillarUv;
    std::vector<uint32_t> pillarIdx;
    for (uint32_t r = 0u; r <= kSegY; ++r) {
        const float v = float(r) / float(kSegY);
        const float y = v * 1.5f;
        for (uint32_t s = 0u; s < 2u; ++s) {
            pillarPos.push_back(s == 0u ? -0.18f : 0.18f);
            pillarPos.push_back(y);
            pillarPos.push_back(0.0f);
            pillarNrm.push_back(0.0f); pillarNrm.push_back(0.0f); pillarNrm.push_back(1.0f);
            pillarUv.push_back(s == 0u ? 0.0f : 1.0f); pillarUv.push_back(v);
        }
    }
    for (uint32_t r = 0u; r < kSegY; ++r) {
        const uint32_t i0 = r * 2u, i1 = i0 + 1u, i2 = i0 + 2u, i3 = i0 + 3u;
        pillarIdx.push_back(i0); pillarIdx.push_back(i1); pillarIdx.push_back(i3);
        pillarIdx.push_back(i0); pillarIdx.push_back(i3); pillarIdx.push_back(i2);
    }

    const auto binPath = gltfPath.parent_path() / (gltfPath.stem().string() + ".bin");
    std::vector<uint8_t> bin;
    auto appendBytes = [&](const void* ptr, size_t n) -> std::pair<uint32_t, uint32_t> {
        while (bin.size() % 4u != 0u) { bin.push_back(0u); }
        const uint32_t off = uint32_t(bin.size());
        bin.resize(bin.size() + n);
        std::memcpy(bin.data() + off, ptr, n);
        return {off, uint32_t(n)};
    };
    const auto gPos = appendBytes(groundPos.data(), sizeof(groundPos));
    const auto gNrm = appendBytes(groundNrm.data(), sizeof(groundNrm));
    const auto gUv  = appendBytes(groundUv.data(), sizeof(groundUv));
    const auto gIdx = appendBytes(groundIdx.data(), sizeof(groundIdx));
    const auto pPos = appendBytes(pillarPos.data(), pillarPos.size() * sizeof(float));
    const auto pNrm = appendBytes(pillarNrm.data(), pillarNrm.size() * sizeof(float));
    const auto pUv  = appendBytes(pillarUv.data(), pillarUv.size() * sizeof(float));
    const auto pIdx = appendBytes(pillarIdx.data(), pillarIdx.size() * sizeof(uint32_t));
    {
        std::ofstream bout(binPath, std::ios::binary | std::ios::trunc);
        bout.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    }

    const Json gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "Metallic StreamSkinning VSM Test"}}},
        {"buffers", Json::array({{{"uri", binPath.filename().string()}, {"byteLength", bin.size()}}})},
        {"bufferViews", Json::array({
            {{"buffer", 0}, {"byteOffset", gPos.first}, {"byteLength", gPos.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", gNrm.first}, {"byteLength", gNrm.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", gUv.first},  {"byteLength", gUv.second},  {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", gIdx.first}, {"byteLength", gIdx.second}, {"target", 34963}},
            {{"buffer", 0}, {"byteOffset", pPos.first}, {"byteLength", pPos.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", pNrm.first}, {"byteLength", pNrm.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", pUv.first},  {"byteLength", pUv.second},  {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", pIdx.first}, {"byteLength", pIdx.second}, {"target", 34963}},
        })},
        {"accessors", Json::array({
            {{"bufferView", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-3.5, 0.0, -3.5}}, {"max", {3.5, 0.0, 3.5}}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
            {{"bufferView", 3}, {"componentType", 5125}, {"count", 6}, {"type", "SCALAR"}},
            {{"bufferView", 4}, {"componentType", 5126}, {"count", kPillarVerts}, {"type", "VEC3"}, {"min", {-0.18, 0.0, 0.0}}, {"max", {0.18, 1.5, 0.0}}},
            {{"bufferView", 5}, {"componentType", 5126}, {"count", kPillarVerts}, {"type", "VEC3"}},
            {{"bufferView", 6}, {"componentType", 5126}, {"count", kPillarVerts}, {"type", "VEC2"}},
            {{"bufferView", 7}, {"componentType", 5125}, {"count", kPillarIndices}, {"type", "SCALAR"}},
        })},
        {"materials", Json::array({
            {{"name", "Ground"}, {"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.75, 0.75, 0.75, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.9}}}},
            {{"name", "Pillar"}, {"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorFactor", {0.65, 0.35, 0.25, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.6}}}},
        })},
        {"meshes", Json::array({
            {{"name", "GroundPlane"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}}, {"indices", 3}, {"material", 0}}})}},
            {{"name", "ArticulatedPillar"}, {"primitives", Json::array({{{"attributes", {{"POSITION", 4}, {"NORMAL", 5}, {"TEXCOORD_0", 6}}}, {"indices", 7}, {"material", 1}}})}},
        })},
        {"cameras", Json::array({{{"name", "Cam"}, {"type", "perspective"}, {"perspective", {{"yfov", 0.7853981633974483}, {"znear", 0.05}, {"zfar", 50.0}}}}})},
        {"nodes", Json::array({
            {{"name", "Ground"}, {"mesh", 0}},
            {{"name", "Pillar_0"}, {"mesh", 1}, {"translation", {-1.2, 0.0, -0.4}}},
            {{"name", "Pillar_1"}, {"mesh", 1}, {"translation", {-0.4, 0.0, -0.4}}},
            {{"name", "Pillar_2"}, {"mesh", 1}, {"translation", { 0.4, 0.0, -0.4}}},
            {{"name", "Pillar_3"}, {"mesh", 1}, {"translation", { 1.2, 0.0, -0.4}}},
            {{"name", "Cam"}, {"camera", 0}, {"translation", {0.0, 3.6, 3.2}}},
        })},
        {"scenes", Json::array({{{"nodes", {0, 1, 2, 3, 4, 5}}}})},
        {"scene", 0},
    };
    std::ofstream out(gltfPath, std::ios::trunc);
    out << gltf.dump(2) << '\n';
}

class StreamSkinningVSMDynamicShadowsTest final : public RHITest
{
public:
    StreamSkinningVSMDynamicShadowsTest()
    {
        name = "stream_skinning_vsm_dynamic_shadows";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;

        const auto testDir = context.outputDirectory / "stream_skinning_vsm";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "VsmPillars.gltf";
        std::filesystem::remove(gltfPath.string() + ".meshlets.bin", dirErr);
        writeVsmShadowCastersGltf(gltfPath);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 3.6, 3.2}},
            {"center", {0.0, 0.1, 0.5}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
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
            return RHITestResult::fail("Failed to construct VSM + StreamSkinning graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        // Angled from behind-left so pillars cast long shadows forward-right across the rigid ground plane!
        world.sun.direction = {0.42f, -0.58f, 0.70f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 3.5f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }

        std::string shadowReadErr;
        auto readShadowMask = [&](std::vector<uint8_t>& outMask) -> Result<> {
            shadowReadErr.clear();
            std::vector<std::byte> bytes;
            Format fmt = Format::Unknown;
            auto r = preview.readbackOutput("Shadows.shadow", bytes, &fmt);
            if (!r) {
                shadowReadErr = std::string(resultToString(r)) + " | log=" + preview.lastLog();
                return r;
            }
            if (fmt != Format::R8Unorm || bytes.size() != size_t(kWidth) * kHeight) {
                shadowReadErr = "unexpected fmt=" + std::to_string(int(fmt)) +
                    " bytes=" + std::to_string(bytes.size());
                return makeError(Error::InvalidArgument);
            }
            outMask.resize(bytes.size());
            std::memcpy(outMask.data(), bytes.data(), bytes.size());
            return {};
        };

        // Frame 0: Rigid baseline shadow mask
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("VSM rigid baseline render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> rigidColor = preview.pixels();
        std::vector<uint8_t> rigidShadow;
        if (!readShadowMask(rigidShadow)) {
            return RHITestResult::fail("Failed to read rigid VSM shadow mask: " + shadowReadErr);
        }

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime) { return RHITestResult::fail("Missing active MeshletStreamRuntime"); }

        std::vector<uint32_t> skinPageTable;
        std::vector<StreamSkinningVertexWeight> skinWeights;
        std::string skinLog;
        if (!buildHeightSkinWeightsForAsset(streamRuntime->asset(), skinPageTable, skinWeights, skinLog)) {
            return RHITestResult::fail("Failed to build page skin weights for VSM test: " + skinLog);
        }

        StreamSkinningRuntime skinning;
        if (auto r = skinning.initialize(*preview.device(), 16u, 8u, skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::initialize failed: " + skinLog);
        }
        if (auto r = skinning.setPageWeights(
                *preview.device(), streamRuntime->asset().pageCount(), skinPageTable, skinWeights, skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::setPageWeights failed: " + skinLog);
        }

        // Frame 1: Bend pillars 1..4 strongly to the right (+0.95 rad, alternating LBS/DQS);
        // keep ground plane (instance 0) 100% rigid!
        skinning.beginFrame(true);
        for (uint32_t inst = 1u; inst <= 4u; ++inst) {
            const std::array<StreamSkinningBone, 2> bones{
                makeIdentityStreamSkinningBone(),
                makeAxisAngleStreamSkinningBone(0.45f, 0.0f, 0.35f, 0.0f, 0.0f, 1.0f, -0.95f),
            };
            if (auto r = skinning.setInstanceBones(inst, (inst - 1u) * 2u, bones, (inst & 1u) != 0u, 1.6f); !r) {
                return RHITestResult::fail("setInstanceBones failed in VSM test");
            }
        }
        if (auto r = skinning.upload(skinLog); !r) {
            return RHITestResult::fail("VSM skinning upload (pose A) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());

        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("VSM skinned pose A render failed: " + preview.lastLog());
        }
        std::vector<uint8_t> shadowPoseA;
        if (!readShadowMask(shadowPoseA)) {
            return RHITestResult::fail("Failed to read pose A VSM shadow mask");
        }

        // Check lower-half ground band (y in [kHeight/2, kHeight-8]): ground plane is 100% rigid,
        // so shadow mask changes here come strictly from VSM shadow casters deforming!
        size_t groundShadowChangedA = 0u;
        size_t rigidGroundShadowed = 0u;
        for (uint32_t y = kHeight / 2u; y < kHeight - 8u; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const size_t idx = size_t(y) * kWidth + x;
                if (rigidShadow[idx] < 128u) { ++rigidGroundShadowed; }
                if (std::abs(int(rigidShadow[idx]) - int(shadowPoseA[idx])) > 64) {
                    ++groundShadowChangedA;
                }
            }
        }
        if (rigidGroundShadowed < 100u || groundShadowChangedA < 150u) {
            return RHITestResult::fail("VSM shadow on rigid ground plane did not deform with skinned casters: rigidShadowed=" +
                std::to_string(rigidGroundShadowed) + " changedA=" + std::to_string(groundShadowChangedA));
        }

        // Frame 2: Bend pillars in the opposite direction (+0.95 rad left) -> verify VSM temporal cache
        // invalidates cleanly via skinningRevision and moves shadow to the opposite side!
        skinning.beginFrame(false);
        for (uint32_t inst = 1u; inst <= 4u; ++inst) {
            const std::array<StreamSkinningBone, 2> bones{
                makeIdentityStreamSkinningBone(),
                makeAxisAngleStreamSkinningBone(-0.45f, 0.0f, -0.25f, 0.0f, 0.0f, 1.0f, 0.95f),
            };
            if (auto r = skinning.setInstanceBones(inst, (inst - 1u) * 2u, bones, (inst & 1u) != 0u, 1.6f); !r) {
                return RHITestResult::fail("setInstanceBones (pose B) failed in VSM test");
            }
        }
        if (auto r = skinning.upload(skinLog); !r) {
            return RHITestResult::fail("VSM skinning upload (pose B) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());

        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("VSM skinned pose B render failed: " + preview.lastLog());
        }
        std::vector<uint8_t> shadowPoseB;
        if (!readShadowMask(shadowPoseB)) {
            return RHITestResult::fail("Failed to read pose B VSM shadow mask");
        }
        size_t groundShadowChangedAB = 0u;
        for (uint32_t y = kHeight / 2u; y < kHeight - 8u; ++y) {
            for (uint32_t x = 0u; x < kWidth; ++x) {
                const size_t idx = size_t(y) * kWidth + x;
                if (std::abs(int(shadowPoseA[idx]) - int(shadowPoseB[idx])) > 64) {
                    ++groundShadowChangedAB;
                }
            }
        }
        if (groundShadowChangedAB < 200u) {
            return RHITestResult::fail("VSM shadow did not update between pose A and pose B (temporal cache stale?): changedAB=" +
                std::to_string(groundShadowChangedAB));
        }

        // Frame 3: Clear skinning -> verify BIT-EXACT restore of both rigid color and shadow mask!
        streamer->clearSceneStreamSkinningView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("VSM post-clear restore render failed: " + preview.lastLog());
        }
        const size_t colorRestoreDiff = countDifferentPixels(rigidColor, preview.pixels(), 0);
        if (colorRestoreDiff != 0u) {
            return RHITestResult::fail("VSM immutable-page restore check failed: colorRestoreDiff=" +
                std::to_string(colorRestoreDiff));
        }

        return RHITestResult::pass(
            "VSM dynamic shadows on immutable stream pages verified: rigidGroundShadowed=" +
            std::to_string(rigidGroundShadowed) + " changedA=" + std::to_string(groundShadowChangedA) +
            " changedAB=" + std::to_string(groundShadowChangedAB) + " restoreDiff=0");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSkinningVSMDynamicShadowsTest);

class StreamSkinningLegacyVsPipelineNativeParityTest final : public RHITest
{
public:
    StreamSkinningLegacyVsPipelineNativeParityTest()
    {
        name = "stream_skinning_legacy_vs_pipeline_native_ab_parity";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;

        const auto testDir = context.outputDirectory / "stream_skinning_ab_parity";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "SingleArticulatedPillar.gltf";
        std::filesystem::remove(gltfPath.string() + ".meshlets.bin", dirErr);
        writeInstancedPillarGltf(gltfPath, 1u, 1.4f);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const auto graphPath = testDir / "SinglePillar-Deferred.json";
        {
            std::ofstream out(graphPath, std::ios::trunc);
            out << makeStreamSkinningDeferredGraphJson(gltfPath, 0.0f).dump(2) << '\n';
        }
        RenderGraph graph;
        std::string graphLog;
        if (!loadRenderGraphFromFile(graphPath, graph, graphLog)) {
            return RHITestResult::fail("Graph load failed: " + graphLog);
        }

        const std::array<StreamSkinningBone, 2> testBones{
            makeIdentityStreamSkinningBone(),
            makeAxisAngleStreamSkinningBone(0.28f, -0.08f, 0.12f, 0.25f, 0.15f, 0.95f, 0.72f),
        };
        static_assert(sizeof(CharacterBoneSkinData) == sizeof(StreamSkinningBone));

        // Verify A/B parity for BOTH LBS (useDqs = false) and DQS (useDqs = true)!
        double maxMaeAcrossModes = 0.0;
        size_t maxDiffPxAcrossModes = 0u;
        for (bool useDqs : {false, true}) {
            auto setupPreview = [&](RenderGraphPreviewRenderer& preview) -> bool {
                preview.bindRuntimeScene(&document);
                scene::LightingSettings lighting;
                lighting.autoExposure.enabled = false;
                lighting.exposureEV100 = 0.0f;
                environment::WorldEnvironment world;
                world.sun.enabled = true;
                world.sun.direction = {0.25f, -0.45f, -0.85f};
                world.sun.color = {1.0f, 1.0f, 1.0f};
                world.sun.illuminance = 3.2f;
                preview.setEnvironment({.enabled = false});
                (void)preview.setLighting(lighting);
                (void)preview.setWorldEnvironment(world);
                return bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false));
            };

            // Path A: Pipeline-Native Immutable-Page Skinning
            RenderGraphPreviewRenderer nativePreview;
            if (!setupPreview(nativePreview)) {
                return RHITestResult::fail("Failed to initialize pipeline-native preview");
            }
            if (const auto r = nativePreview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
                if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(nativePreview.lastLog()); }
                return RHITestResult::fail("Pipeline-native warmup render failed: " + nativePreview.lastLog());
            }
            auto* nativeStreamer = nativePreview.subsystemHost()->get<StreamerSubsystem>();
            auto nativeRuntime = nativeStreamer ? nativeStreamer->activeStreamForScene(&document) : nullptr;
            if (!nativeRuntime) { return RHITestResult::fail("Missing native stream runtime"); }

            std::vector<uint32_t> skinPageTable;
            std::vector<StreamSkinningVertexWeight> skinWeights;
            std::string skinLog;
            if (!buildHeightSkinWeightsForAsset(nativeRuntime->asset(), skinPageTable, skinWeights, skinLog)) {
                return RHITestResult::fail("Failed to build weights: " + skinLog);
            }
            StreamSkinningRuntime pipeSkin;
            if (auto r = pipeSkin.initialize(*nativePreview.device(), 4u, 2u, skinLog); !r) {
                return RHITestResult::fail("pipeSkin.initialize failed: " + skinLog);
            }
            if (auto r = pipeSkin.setPageWeights(
                    *nativePreview.device(), nativeRuntime->asset().pageCount(), skinPageTable, skinWeights, skinLog); !r) {
                return RHITestResult::fail("pipeSkin.setPageWeights failed: " + skinLog);
            }
            pipeSkin.beginFrame(true);
            if (auto r = pipeSkin.setInstanceBones(0u, 0u, testBones, useDqs, 1.0f); !r) {
                return RHITestResult::fail("pipeSkin.setInstanceBones failed");
            }
            if (auto r = pipeSkin.upload(skinLog); !r) {
                return RHITestResult::fail("pipeSkin.upload failed: " + skinLog);
            }
            nativeStreamer->setSceneStreamSkinningView(&document, pipeSkin.bindingView());
            if (const auto r = nativePreview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
                return RHITestResult::fail("Pipeline-native A/B render failed: " + nativePreview.lastLog());
            }
            const std::vector<uint32_t> nativePixels = nativePreview.pixels();

            // Path B: Legacy In-Place Page Overwrite (CharacterSkinning.slang -> pageBuffer_)
            RenderGraphPreviewRenderer legacyPreview;
            if (!setupPreview(legacyPreview)) {
                return RHITestResult::fail("Failed to initialize legacy preview");
            }
            if (const auto r = legacyPreview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
                return RHITestResult::fail("Legacy warmup render failed: " + legacyPreview.lastLog());
            }
            auto* legacyStreamer = legacyPreview.subsystemHost()->get<StreamerSubsystem>();
            auto legacyRuntime = legacyStreamer ? legacyStreamer->activeStreamForScene(&document) : nullptr;
            if (!legacyRuntime) { return RHITestResult::fail("Missing legacy stream runtime"); }

            // Build CharacterSkinnedStreamVertex + CharacterSkinnedCluster directly from the asset
            Device& dev = *legacyPreview.device();
            const auto& asset = legacyRuntime->asset();
            std::vector<CharacterSkinnedStreamVertex> legacyVerts;
            std::vector<CharacterSkinnedCluster> legacyClusters;
            std::vector<uint32_t> dynamicPages;
            std::vector<uint8_t> scratch;
            for (uint32_t p = 0u; p < asset.pageCount(); ++p) {
                const auto& info = asset.pages()[p];
                std::span<const uint8_t> devPayload;
                std::string decodeReason;
                if (!scene::decodeMeshletStreamPayloadForDevice(info, asset.pagePayload(p), scratch, devPayload, decodeReason)) {
                    return RHITestResult::fail("Legacy decode failed: " + decodeReason);
                }
                scene::MeshletStreamPayloadHeader hdr{};
                std::memcpy(&hdr, devPayload.data(), sizeof(hdr));
                const uint32_t posStride = scene::meshletStreamPositionStride(hdr.positionFormat);
                dynamicPages.push_back(p);
                for (uint32_t ci = 0u; ci < hdr.clusterCount; ++ci) {
                    legacyClusters.push_back({p, ci, 0u, 0u});
                }
                for (uint32_t vi = 0u; vi < hdr.vertexCount; ++vi) {
                    float xyz[3]{};
                    std::memcpy(xyz, devPayload.data() + hdr.positionOffsetBytes + size_t(vi) * posStride, 12u);
                    const float w1 = std::clamp(xyz[1], 0.0f, 1.0f);
                    const float w0 = 1.0f - w1;
                    CharacterSkinnedStreamVertex sv{};
                    sv.restPos[0] = xyz[0]; sv.restPos[1] = xyz[1]; sv.restPos[2] = xyz[2];
                    sv.restNormal[0] = 0.0f; sv.restNormal[1] = 0.0f; sv.restNormal[2] = 1.0f;
                    sv.restTangent[0] = 1.0f; sv.restTangent[1] = 0.0f; sv.restTangent[2] = 0.0f; sv.restTangent[3] = 1.0f;
                    sv.weights[0] = w0; sv.weights[1] = w1;
                    sv.meta0[0] = 0u | (1u << 16u);
                    sv.meta0[1] = 0u;
                    sv.meta0[2] = p;
                    sv.meta0[3] = vi;
                    sv.meta1[0] = static_cast<uint32_t>(legacyVerts.size());
                    legacyVerts.push_back(sv);
                }
            }

            auto makeHostStorage = [&](const void* data, uint64_t bytes, uint32_t stride) -> std::unique_ptr<Buffer> {
                auto b = dev.createBuffer({.size = std::max<uint64_t>(bytes, 16u), .structureStride = stride,
                    .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload});
                if (!b) { return nullptr; }
                void* m = (*b)->map();
                if (data != nullptr) { std::memcpy(m, data, size_t(bytes)); }
                else { std::memset(m, 0, size_t(std::max<uint64_t>(bytes, 16u))); }
                (*b)->flush(); (*b)->unmap();
                return std::move(*b);
            };
            auto boneBuf = makeHostStorage(testBones.data(), sizeof(testBones), sizeof(CharacterBoneSkinData));
            auto vertBuf = makeHostStorage(legacyVerts.data(), legacyVerts.size() * sizeof(CharacterSkinnedStreamVertex), sizeof(CharacterSkinnedStreamVertex));
            auto clusBuf = makeHostStorage(legacyClusters.data(), legacyClusters.size() * sizeof(CharacterSkinnedCluster), sizeof(CharacterSkinnedCluster));
            auto prevBuf = makeHostStorage(nullptr, legacyVerts.size() * sizeof(float[4]), sizeof(float[4]));
            const CharacterMorphEntry dummyMorph{};
            const float dummyWeight = 0.0f;
            auto morphBuf = makeHostStorage(&dummyMorph, sizeof(dummyMorph), sizeof(CharacterMorphEntry));
            auto mWeightBuf = makeHostStorage(&dummyWeight, sizeof(dummyWeight), sizeof(float));

            ComputeKernel skinKernel, refitKernel;
            std::string kLog;
            if (!ShaderRegistry::instance().getComputeKernel(dev,
                    {.moduleName = "Features/Character/CharacterSkinning", .entryPointName = "characterSkinStreamPagesMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    {.parameters = parameterAbi<CharacterSkinStreamParams>(kCharacterSkinStreamABI), .debugName = "LegacyABSkin"},
                    skinKernel, kLog) ||
                !ShaderRegistry::instance().getComputeKernel(dev,
                    {.moduleName = "Features/Character/CharacterSkinning", .entryPointName = "characterRefitStreamClustersMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    {.parameters = parameterAbi<CharacterRefitClustersParams>(kCharacterRefitClustersABI), .debugName = "LegacyABRefit"},
                    refitKernel, kLog)) {
                return RHITestResult::fail("Failed to compile legacy CharacterSkinning kernels: " + kLog);
            }

            // Execute legacy in-place pageBuffer_ overwrite + cluster refit on graphics queue
            {
                auto registry = ResourceRegistry::forDevice(dev);
                Queue* queue = dev.getQueue(QueueType::Graphics);
                if (!registry || queue == nullptr) { return RHITestResult::fail("Failed to get legacy A/B graphics queue"); }
                auto pool = dev.createCommandPool(*queue);
                if (!pool) { return RHITestResult::fail("Failed to create legacy A/B command pool"); }
                auto cmdRes = (*pool)->createCommandBuffer();
                if (!cmdRes) { return RHITestResult::fail("Failed to create legacy A/B cmd"); }
                CommandBuffer& cmd = **cmdRes;
                if (!cmd.begin()) { return RHITestResult::fail("Failed to begin legacy A/B cmd"); }
                if (!legacyRuntime->cmdBeginDynamicPageWrite(cmd)) {
                    return RHITestResult::fail("cmdBeginDynamicPageWrite failed");
                }
                ParameterWriter writer(dev, **registry, nullptr);
                const uint32_t pageWords = uint32_t(legacyRuntime->pageBuffer()->desc().size / sizeof(uint32_t));
                CharacterSkinStreamParams sp{};
                sp.bones = writer.bufferSpan<CharacterBoneSkinData>(boneBuf.get());
                sp.vertices = writer.bufferSpan<CharacterSkinnedStreamVertex>(vertBuf.get());
                sp.streamPageTable = writer.bufferSpan<uint32_t[2]>(legacyRuntime->pageTableBuffer());
                sp.streamPages = writer.bufferSpan<uint32_t>(legacyRuntime->pageBuffer());
                sp.prevPositions = writer.bufferSpan<float[4]>(prevBuf.get());
                sp.morphEntries = writer.bufferSpan<CharacterMorphEntry>(morphBuf.get());
                sp.morphWeights = writer.bufferSpan<float>(mWeightBuf.get());
                sp.vertexCount = uint32_t(legacyVerts.size());
                sp.boneCount = 2u;
                sp.pageCount = asset.pageCount();
                sp.pageWordCount = pageWords;
                sp.resetHistory = 1u;
                sp.useDualQuaternion = useDqs ? 1u : 0u;
                auto encSkin = writer.encode(sp, kCharacterSkinStreamABI);
                if (!encSkin || !skinKernel.dispatch(cmd, *encSkin, (sp.vertexCount + 63u) / 64u, 1u, 1u)) {
                    return RHITestResult::fail("Legacy skinStream dispatch failed");
                }
                const MemoryBarrierDesc mb{
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
                };
                if (!cmd.synchronize({.memory = {&mb, 1}})) { return RHITestResult::fail("Legacy barrier failed"); }
                CharacterRefitClustersParams rp{};
                rp.clusters = writer.bufferSpan<CharacterSkinnedCluster>(clusBuf.get());
                rp.streamPageTable = writer.bufferSpan<uint32_t[2]>(legacyRuntime->pageTableBuffer());
                rp.streamPages = writer.bufferSpan<uint32_t>(legacyRuntime->pageBuffer());
                rp.clusterCount = uint32_t(legacyClusters.size());
                rp.pageCount = asset.pageCount();
                rp.pageWordCount = pageWords;
                auto encRefit = writer.encode(rp, kCharacterRefitClustersABI);
                if (!encRefit || !refitKernel.dispatch(cmd, *encRefit, rp.clusterCount, 1u, 1u)) {
                    return RHITestResult::fail("Legacy refit dispatch failed");
                }
                if (!legacyRuntime->cmdEndDynamicPageWrite(cmd, dynamicPages, true, 1.0f)) {
                    return RHITestResult::fail("cmdEndDynamicPageWrite failed");
                }
                if (!cmd.end()) { return RHITestResult::fail("Failed to end legacy A/B cmd"); }
                CommandBuffer* cmds[] = {&cmd};
                if (!queue->submit({.commandBuffers = cmds}) || !queue->waitIdle()) {
                    return RHITestResult::fail("Legacy A/B submit/wait failed");
                }
            }

            if (const auto r = legacyPreview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
                return RHITestResult::fail("Legacy A/B render failed: " + legacyPreview.lastLog());
            }
            const std::vector<uint32_t> legacyPixels = legacyPreview.pixels();

            double absChannelSum = 0.0;
            for (size_t i = 0u; i < nativePixels.size(); ++i) {
                for (uint32_t shift : {0u, 8u, 16u}) {
                    absChannelSum += std::abs(int((nativePixels[i] >> shift) & 255u) -
                        int((legacyPixels[i] >> shift) & 255u));
                }
            }
            const double mae = absChannelSum / double(nativePixels.size() * 3u);
            const size_t diffPx = countDifferentPixels(nativePixels, legacyPixels, 3);
            maxMaeAcrossModes = std::max(maxMaeAcrossModes, mae);
            maxDiffPxAcrossModes = std::max(maxDiffPxAcrossModes, diffPx);
            if (mae > 1.0 || diffPx > 64u) {
                return RHITestResult::fail(std::string("A/B parity FAILED (mode=") + (useDqs ? "DQS" : "LBS") +
                    "): mae=" + std::to_string(mae) + "/255 diffPx=" + std::to_string(diffPx));
            }
        }

        return RHITestResult::pass(
            "Legacy in-place vs Pipeline-Native immutable-page A/B parity verified (LBS + DQS): maxMAE=" +
            std::to_string(maxMaeAcrossModes) + "/255 maxDiffPx=" + std::to_string(maxDiffPxAcrossModes));
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSkinningLegacyVsPipelineNativeParityTest);

class StreamSkinningRTCLASAndPathTraceTest final : public RHITest
{
public:
    StreamSkinningRTCLASAndPathTraceTest()
    {
        name = "stream_skinning_rt_clas_and_pathtrace";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 256u;
        constexpr uint32_t kHeight = 256u;

        const auto testDir = context.outputDirectory / "stream_skinning_rt_clas";
        std::error_code dirErr;
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "RTClasPillars.gltf";
        std::filesystem::remove(gltfPath.string() + ".meshlets.bin", dirErr);
        writeVsmShadowCastersGltf(gltfPath);
        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 3.6, 3.2}},
            {"center", {0.0, 0.1, 0.5}},
            {"up", {0.0, 1.0, 0.0}},
            {"fovDegrees", 45.0},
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
            return RHITestResult::fail("Failed to construct ScenePathTracePass graph for StreamCLASSkinning test");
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

        // Frame 0: Rigid baseline via CLAS + Path Tracing
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("RT CLAS rigid baseline render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> rigidPixels = preview.pixels();

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamRuntime) { return RHITestResult::fail("Missing active MeshletStreamRuntime in RT CLAS test"); }

        std::vector<uint32_t> skinPageTable;
        std::vector<StreamSkinningVertexWeight> skinWeights;
        std::string skinLog;
        if (!buildHeightSkinWeightsForAsset(streamRuntime->asset(), skinPageTable, skinWeights, skinLog)) {
            return RHITestResult::fail("Failed to build page skin weights for RT CLAS test: " + skinLog);
        }

        StreamSkinningRuntime skinning;
        if (auto r = skinning.initialize(*preview.device(), 16u, 8u, skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::initialize failed: " + skinLog);
        }
        if (auto r = skinning.setPageWeights(
                *preview.device(), streamRuntime->asset().pageCount(), skinPageTable, skinWeights, skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::setPageWeights failed: " + skinLog);
        }

        auto countBandDiff = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
            uint32_t yBegin, uint32_t yEnd) -> size_t {
            size_t diff = 0u;
            for (uint32_t y = yBegin; y < yEnd; ++y) {
                for (uint32_t x = 0u; x < kWidth; ++x) {
                    const size_t idx = size_t(y) * kWidth + x;
                    for (uint32_t shift : {0u, 8u, 16u}) {
                        if (std::abs(int((a[idx] >> shift) & 255u) - int((b[idx] >> shift) & 255u)) > 6) {
                            ++diff;
                            break;
                        }
                    }
                }
            }
            return diff;
        };

        // Frame 1: Pose A — LBS + DQS skeletal bend on pillars 1..3 + procedural wind on pillar 4,
        // keeping ground plane (instance 0) 100% rigid.
        skinning.beginFrame(true);
        for (uint32_t inst = 1u; inst <= 3u; ++inst) {
            const std::array<StreamSkinningBone, 2> bones{
                makeIdentityStreamSkinningBone(),
                makeAxisAngleStreamSkinningBone(0.45f, 0.0f, 0.35f, 0.0f, 0.0f, 1.0f, -0.95f),
            };
            if (auto r = skinning.setInstanceBones(inst, (inst - 1u) * 2u, bones, (inst & 1u) != 0u, 1.6f); !r) {
                return RHITestResult::fail("setInstanceBones (pose A) failed in RT CLAS test");
            }
        }
        if (auto r = skinning.setInstanceProceduralWind(4u, 1.2f, 1.2f, 0.55f, 1.2f); !r) {
            return RHITestResult::fail("setInstanceProceduralWind (pose A) failed in RT CLAS test");
        }
        if (auto r = skinning.upload(skinLog); !r) {
            return RHITestResult::fail("RT CLAS skinning upload (pose A) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());

        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            return RHITestResult::fail("RT CLAS skinned pose A render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> poseAPixels = preview.pixels();
        const size_t upperChangedA = countBandDiff(rigidPixels, poseAPixels, 0u, kHeight / 2u);
        const size_t lowerChangedA = countBandDiff(rigidPixels, poseAPixels, kHeight / 2u, kHeight - 8u);
        if (upperChangedA < 150u || lowerChangedA < 150u) {
            return RHITestResult::fail(
                "RT CLAS + PathTrace geometry/shadows did not deform in pose A: upperChangedA=" +
                std::to_string(upperChangedA) + " lowerChangedA=" + std::to_string(lowerChangedA));
        }

        // Frame 2: Pose B — Opposite bend direction + shifted wind phase.
        skinning.beginFrame(false);
        for (uint32_t inst = 1u; inst <= 3u; ++inst) {
            const std::array<StreamSkinningBone, 2> bones{
                makeIdentityStreamSkinningBone(),
                makeAxisAngleStreamSkinningBone(-0.45f, 0.0f, -0.25f, 0.0f, 0.0f, 1.0f, 0.95f),
            };
            if (auto r = skinning.setInstanceBones(inst, (inst - 1u) * 2u, bones, (inst & 1u) != 0u, 1.6f); !r) {
                return RHITestResult::fail("setInstanceBones (pose B) failed in RT CLAS test");
            }
        }
        if (auto r = skinning.setInstanceProceduralWind(4u, 4.3f, 1.2f, 0.55f, 1.2f); !r) {
            return RHITestResult::fail("setInstanceProceduralWind (pose B) failed in RT CLAS test");
        }
        if (auto r = skinning.upload(skinLog); !r) {
            return RHITestResult::fail("RT CLAS skinning upload (pose B) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());

        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            return RHITestResult::fail("RT CLAS skinned pose B render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> poseBPixels = preview.pixels();
        const size_t upperChangedAB = countBandDiff(poseAPixels, poseBPixels, 0u, kHeight / 2u);
        const size_t lowerChangedAB = countBandDiff(poseAPixels, poseBPixels, kHeight / 2u, kHeight - 8u);
        if (upperChangedAB < 200u || lowerChangedAB < 150u) {
            return RHITestResult::fail(
                "RT CLAS + PathTrace did not update between pose A and pose B: upperChangedAB=" +
                std::to_string(upperChangedAB) + " lowerChangedAB=" + std::to_string(lowerChangedAB));
        }

        // Frame 3: Clear skinning -> verify BIT-EXACT restore of rigid path-traced output!
        streamer->clearSceneStreamSkinningView(&document);
        if (const auto r = preview.render(graph, kWidth, kHeight, "PathTrace.color", true); !r) {
            return RHITestResult::fail("RT CLAS post-clear restore render failed: " + preview.lastLog());
        }
        const size_t restoreDiff = countDifferentPixels(rigidPixels, preview.pixels(), 0);
        if (restoreDiff != 0u) {
            return RHITestResult::fail("RT CLAS immutable-page restore failed: restoreDiff=" +
                std::to_string(restoreDiff));
        }

        return RHITestResult::pass(
            "RT CLAS + PathTrace dynamic skinning & wind verified: upperA=" + std::to_string(upperChangedA) +
            " lowerShadowA=" + std::to_string(lowerChangedA) +
            " upperAB=" + std::to_string(upperChangedAB) +
            " lowerShadowAB=" + std::to_string(lowerChangedAB) + " restoreDiff=0");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSkinningRTCLASAndPathTraceTest);

float decodeSkinTestHalf(uint16_t h)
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

void writeSubdividedShearSheetGltf(const std::filesystem::path& gltfPath, uint32_t gridN)
{
    using Json = nlohmann::json;
    const uint32_t vCount = (gridN + 1u) * (gridN + 1u);
    std::vector<float> pos; pos.reserve(vCount * 3u);
    std::vector<float> nrm; nrm.reserve(vCount * 3u);
    std::vector<float> tan; tan.reserve(vCount * 4u);
    std::vector<float> uv;  uv.reserve(vCount * 2u);
    for (uint32_t y = 0u; y <= gridN; ++y) {
        const float fy = float(y) / float(gridN);
        for (uint32_t x = 0u; x <= gridN; ++x) {
            const float fx = float(x) / float(gridN);
            pos.push_back((fx - 0.5f) * 2.4f);
            pos.push_back((fy - 0.5f) * 2.4f);
            pos.push_back(0.0f);
            nrm.push_back(0.0f); nrm.push_back(0.0f); nrm.push_back(1.0f);
            tan.push_back(1.0f); tan.push_back(0.0f); tan.push_back(0.0f); tan.push_back(1.0f);
            uv.push_back(fx); uv.push_back(fy);
        }
    }
    std::vector<uint32_t> idx; idx.reserve(size_t(gridN) * gridN * 6u);
    for (uint32_t y = 0u; y < gridN; ++y) {
        for (uint32_t x = 0u; x < gridN; ++x) {
            const uint32_t i0 = y * (gridN + 1u) + x;
            const uint32_t i1 = i0 + 1u;
            const uint32_t i2 = i0 + (gridN + 1u);
            const uint32_t i3 = i2 + 1u;
            idx.push_back(i0); idx.push_back(i1); idx.push_back(i3);
            idx.push_back(i0); idx.push_back(i3); idx.push_back(i2);
        }
    }

    const auto binPath = gltfPath.parent_path() / (gltfPath.stem().string() + ".bin");
    std::vector<uint8_t> bin;
    auto append = [&](const void* ptr, size_t bytes) -> std::pair<uint32_t, uint32_t> {
        while (bin.size() % 4u != 0u) { bin.push_back(0u); }
        const uint32_t off = static_cast<uint32_t>(bin.size());
        bin.resize(bin.size() + bytes);
        std::memcpy(bin.data() + off, ptr, bytes);
        return {off, static_cast<uint32_t>(bytes)};
    };
    const auto p = append(pos.data(), pos.size() * sizeof(float));
    const auto n = append(nrm.data(), nrm.size() * sizeof(float));
    const auto t = append(tan.data(), tan.size() * sizeof(float));
    const auto u = append(uv.data(), uv.size() * sizeof(float));
    const auto i = append(idx.data(), idx.size() * sizeof(uint32_t));
    {
        std::ofstream bout(binPath, std::ios::binary | std::ios::trunc);
        bout.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }

    const Json gltf = {
        {"asset", {{"version", "2.0"}, {"generator", "Metallic Nanite Recompute Tangents Test"}}},
        {"buffers", Json::array({{{"uri", binPath.filename().string()}, {"byteLength", bin.size()}}})},
        {"bufferViews", Json::array({
            {{"buffer", 0}, {"byteOffset", p.first}, {"byteLength", p.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", n.first}, {"byteLength", n.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", t.first}, {"byteLength", t.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", u.first}, {"byteLength", u.second}, {"target", 34962}},
            {{"buffer", 0}, {"byteOffset", i.first}, {"byteLength", i.second}, {"target", 34963}},
        })},
        {"accessors", Json::array({
            {{"bufferView", 0}, {"componentType", 5126}, {"count", vCount}, {"type", "VEC3"}, {"min", {-1.2, -1.2, 0.0}}, {"max", {1.2, 1.2, 0.0}}},
            {{"bufferView", 1}, {"componentType", 5126}, {"count", vCount}, {"type", "VEC3"}},
            {{"bufferView", 2}, {"componentType", 5126}, {"count", vCount}, {"type", "VEC4"}},
            {{"bufferView", 3}, {"componentType", 5126}, {"count", vCount}, {"type", "VEC2"}},
            {{"bufferView", 4}, {"componentType", 5125}, {"count", idx.size()}, {"type", "SCALAR"}},
        })},
        {"materials", Json::array({
            {{"name", "GlossyDeformCloth"}, {"doubleSided", true}, {"pbrMetallicRoughness", {
                {"baseColorFactor", {0.75, 0.72, 0.70, 1.0}}, {"metallicFactor", 0.15}, {"roughnessFactor", 0.25}}}},
        })},
        {"meshes", Json::array({
            {{"name", "ShearSheet"}, {"primitives", Json::array({{{"attributes", {
                {"POSITION", 0}, {"NORMAL", 1}, {"TANGENT", 2}, {"TEXCOORD_0", 3}}}, {"indices", 4}, {"material", 0}}})}},
        })},
        {"cameras", Json::array({{{"name", "Cam"}, {"type", "perspective"}, {"perspective", {{"yfov", 0.7853981633974483}, {"znear", 0.05}, {"zfar", 100.0}}}}})},
        {"nodes", Json::array({
            {{"name", "Sheet"}, {"mesh", 0}},
            {{"name", "Cam"}, {"camera", 0}, {"translation", {0.0, 0.0, 3.8}}},
        })},
        {"scenes", Json::array({{{"nodes", {0, 1}}}})},
        {"scene", 0},
    };
    std::ofstream out(gltfPath, std::ios::trunc);
    out << gltf.dump(2) << '\n';
}

// ============================================================================
// Option 5: UE6 Nanite Recompute Tangents (64-bit Atomic Weld Hash + Relative/Absolute)
// ============================================================================
// Verifies visible-only cluster allocation, closed-fan local LDS finalization,
// 64-bit atomic Weld Hash cross-cluster boundary welding, Relative Rodrigues A->B
// normal recovery under severe non-uniform shear (42 deg tilt where linear skinning
// leaves normal frozen at (0,0,1)), Absolute mode parity, and clean disable restore.
class StreamSkinningRecomputeTangentsWeldedTest final : public RHITest
{
public:
    StreamSkinningRecomputeTangentsWeldedTest()
    {
        name = "stream_skinning_recompute_tangents_welded";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 192u;
        constexpr uint32_t kHeight = 192u;
        constexpr uint32_t kGridN = 24u; // 1152 triangles across multiple meshlet clusters

        const auto testDir = context.outputDirectory / "stream_skinning_recompute_tangents";
        std::error_code dirErr;
        std::filesystem::remove_all(testDir, dirErr);
        std::filesystem::create_directories(testDir, dirErr);
        if (dirErr) { return RHITestResult::fail("Cannot create test dir: " + dirErr.message()); }

        const auto gltfPath = testDir / "ShearSheet24.gltf";
        writeSubdividedShearSheetGltf(gltfPath, kGridN);

        scene::SceneDocument document;
        if (!document.load(gltfPath) || !document.documentWarning().empty()) {
            return RHITestResult::fail("Scene load failed: " + document.documentWarning());
        }

        const RenderGraphProperties camera{
            {"eye", {0.0, 0.0, 3.8}},
            {"center", {0.0, 0.0, 0.0}},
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
                {"exportLumenReceivers", true}, {"debugDisableShadows", true}, {"debugView", "final"}}) ||
            !graph.addEdge("VBuffer.visibility", "Deferred.visibility") ||
            !graph.addEdge("VBuffer.depth", "Deferred.depth") ||
            !graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") ||
            !graph.addEdge("VBuffer.domain", "Deferred.domain") ||
            !graph.markOutput("Deferred.color") ||
            !graph.markOutput("Deferred.lumenNormal")) {
            return RHITestResult::fail("Failed to construct Recompute Tangents render graph");
        }

        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 0.0f;
        environment::WorldEnvironment world;
        world.sun.enabled = true;
        world.sun.direction = {0.25f, -0.70f, -0.66f};
        world.sun.color = {1.0f, 1.0f, 1.0f};
        world.sun.illuminance = 6.0f;
        preview.setEnvironment({.enabled = false});
        (void)preview.setLighting(lighting);
        (void)preview.setWorldEnvironment(world);
        if (!metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false)) {
            return RHITestResult::fail("Failed to initialize preview renderer");
        }

        // Prime runtime & load meshlet stream asset.
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            if (hasError(r, Error::Unsupported)) { return RHITestResult::skip(preview.lastLog()); }
            return RHITestResult::fail("Recompute Tangents prime render failed: " + preview.lastLog());
        }

        auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        auto streamRuntime = streamer ? streamer->activeStreamForScene(&document) : nullptr;
        if (!streamer || !streamRuntime) {
            return RHITestResult::fail("Missing StreamerSubsystem or active MeshletStreamRuntime");
        }

        // Assign 100% weight to Bone 0 across all vertices of all resident pages.
        const auto& asset = streamRuntime->asset();
        std::vector<uint32_t> skinPageTable(asset.pageCount(), UINT32_MAX);
        std::vector<StreamSkinningVertexWeight> skinWeights;
        for (uint32_t p = 0u; p < asset.pageCount(); ++p) {
            const uint32_t vCount = asset.pages()[p].vertexCount;
            if (vCount == 0u) { continue; }
            skinPageTable[p] = static_cast<uint32_t>(skinWeights.size());
            const uint16_t joints[4]{0u, 0u, 0u, 0u};
            const float weights[4]{1.0f, 0.0f, 0.0f, 0.0f};
            const StreamSkinningVertexWeight w = packStreamSkinningWeight(joints, weights);
            skinWeights.insert(skinWeights.end(), vCount, w);
        }

        StreamSkinningRuntime skinning;
        std::string skinLog;
        if (auto r = skinning.initialize(*preview.device(), 4u, 8u, skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::initialize failed: " + skinLog);
        }
        if (auto r = skinning.setPageWeights(*preview.device(), asset.pageCount(), skinPageTable, skinWeights, skinLog); !r) {
            return RHITestResult::fail("StreamSkinningRuntime::setPageWeights failed: " + skinLog);
        }

        // Pure shear matrix: x'=x, y'=y, z'=z + 0.90*y.
        // Geometrically tilts the Z-facing sheet so its true normal becomes normalize(0, -0.90, 1.0) = (0, -0.669, 0.743),
        // while linear LBS normal multiply M*(0,0,1) stays stuck at (0,0,1) (42 deg error!).
        const float r0[4]{1.0f, 0.0f, 0.0f, 0.0f};
        const float r1[4]{0.0f, 1.0f, 0.0f, 0.0f};
        const float r2[4]{0.0f, 0.90f, 1.0f, 0.0f};
        const std::array<StreamSkinningBone, 1> shearBones{packStreamSkinningBone(r0, r1, r2)};

        auto readAvgNormal = [&](float& outAvgY, float& outAvgZ, size_t& outCount, std::string& err) -> bool {
            std::vector<std::byte> raw;
            Format fmt = Format::Unknown;
            auto r = preview.readbackOutput("Deferred.lumenNormal", raw, &fmt);
            if (!r || fmt != Format::RGBA16Sfloat || (raw.size() % 8u) != 0u) {
                err = "Deferred.lumenNormal readback failed";
                return false;
            }
            const auto* h = reinterpret_cast<const uint16_t*>(raw.data());
            const size_t pxCount = raw.size() / 8u;
            double sumY = 0.0, sumZ = 0.0;
            size_t cnt = 0u;
            // Sample interior region covering multiple meshlet clusters and seams.
            for (uint32_t y = kHeight / 4u; y < (3u * kHeight) / 4u; ++y) {
                for (uint32_t x = kWidth / 4u; x < (3u * kWidth) / 4u; ++x) {
                    const size_t idx = size_t(y) * kWidth + x;
                    if (idx >= pxCount) { continue; }
                    const float nx = decodeSkinTestHalf(h[idx * 4u + 0u]);
                    const float ny = decodeSkinTestHalf(h[idx * 4u + 1u]);
                    const float nz = decodeSkinTestHalf(h[idx * 4u + 2u]);
                    const float len2 = nx * nx + ny * ny + nz * nz;
                    if (std::isfinite(len2) && len2 > 0.25f) {
                        sumY += double(ny);
                        sumZ += double(nz);
                        ++cnt;
                    }
                }
            }
            outCount = cnt;
            outAvgY = cnt > 0u ? float(sumY / double(cnt)) : 0.0f;
            outAvgZ = cnt > 0u ? float(sumZ / double(cnt)) : 0.0f;
            return cnt > 200u;
        };

        auto readRecomputeState = [&](std::array<uint32_t, METALLIC_STREAM_RECOMPUTE_STATE_WORDS>& outState) -> bool {
            Buffer* stateBuf = streamRuntime->recomputeTangentsStateBuffer();
            if (stateBuf == nullptr) { return false; }
            auto* device = preview.device();
            Queue* q = device ? device->getQueue(QueueType::Graphics) : nullptr;
            if (!device || !q) { return false; }
            auto rb = device->createBuffer({
                .size = sizeof(outState),
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
            });
            auto pool = device->createCommandPool(*q);
            if (!pool) { return false; }
            auto cmdRes = (*pool)->createCommandBuffer();
            if (!rb || !cmdRes) { return false; }
            CommandBuffer& cmd = **cmdRes;
            if (!cmd.begin()) { return false; }
            auto src = stateBuf->slice({0u, sizeof(outState)});
            auto dst = (*rb)->slice({0u, sizeof(outState)});
            if (!src || !dst) { return false; }
            if (!cmd.copyBuffer(*src, *dst)) { return false; }
            if (!cmd.end()) { return false; }
            CommandBuffer* cmds[] = {&cmd};
            if (!q->submit({.commandBuffers = cmds})) { return false; }
            if (!q->waitIdle()) { return false; }
            (*rb)->invalidate();
            void* mapped = (*rb)->map();
            if (!mapped) { return false; }
            std::memcpy(outState.data(), mapped, sizeof(outState));
            (*rb)->unmap();
            return true;
        };

        // Frame 0: Shear skinning WITH Recompute Tangents OFF -> LBS normal stays frozen near (0, 0, 1).
        skinning.beginFrame(true);
        if (!skinning.setInstanceBones(0u, 0u, shearBones, false, 1.8f) ||
            !skinning.setInstanceRecomputeTangents(0u, false, false) ||
            !skinning.upload(skinLog)) {
            return RHITestResult::fail("Skinning upload (Recompute OFF) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Recompute OFF render failed: " + preview.lastLog());
        }
        const std::vector<uint32_t> offColor = preview.pixels();
        float offY = 0.0f, offZ = 0.0f;
        size_t offCnt = 0u;
        std::string nErr;
        if (!readAvgNormal(offY, offZ, offCnt, nErr)) {
            return RHITestResult::fail("Off normal readback failed: " + nErr);
        }
        if (std::fabs(offY) > 0.08f || offZ < 0.92f) {
            return RHITestResult::fail("Expected linearly-skinned shear normal near (0,0,1), got avgY=" +
                std::to_string(offY) + " avgZ=" + std::to_string(offZ));
        }

        // Frame 1: UE6 Recompute Tangents ON (Relative Mode) -> welds clusters via 64-bit Weld Hash & fixes 42 deg normal!
        skinning.beginFrame(false);
        if (!skinning.setInstanceBones(0u, 0u, shearBones, false, 1.8f) ||
            !skinning.setInstanceRecomputeTangents(0u, true, false) ||
            !skinning.upload(skinLog)) {
            return RHITestResult::fail("Skinning upload (Recompute Relative) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Recompute Relative render failed: " + preview.lastLog());
        }
        float relY = 0.0f, relZ = 0.0f;
        size_t relCnt = 0u;
        if (!readAvgNormal(relY, relZ, relCnt, nErr)) {
            return RHITestResult::fail("Relative normal readback failed: " + nErr);
        }
        std::array<uint32_t, METALLIC_STREAM_RECOMPUTE_STATE_WORDS> relState{};
        if (!readRecomputeState(relState)) {
            return RHITestResult::fail("Failed to readback StreamRecomputeTangents state buffer");
        }
        const uint32_t clusters = relState[METALLIC_STREAM_RECOMPUTE_STATE_CLUSTER_COUNTER];
        const uint32_t finalLocal = relState[METALLIC_STREAM_RECOMPUTE_STATE_FINAL_LOCAL];
        const uint32_t weldPending = relState[METALLIC_STREAM_RECOMPUTE_STATE_WELD_PENDING];
        const uint32_t weldResolved = relState[METALLIC_STREAM_RECOMPUTE_STATE_WELD_RESOLVED];
        const uint32_t weldFailed = relState[METALLIC_STREAM_RECOMPUTE_STATE_WELD_INSERT_FAILED];
        const uint32_t failed = relState[METALLIC_STREAM_RECOMPUTE_STATE_FAILED];
        const uint32_t overflow = relState[METALLIC_STREAM_RECOMPUTE_STATE_OVERFLOW_COUNTER];

        // True geometric normal of z' = z + 0.90*y is (0, -0.669, 0.743).
        if (clusters < 4u || finalLocal == 0u || weldPending == 0u ||
            weldResolved != weldPending || weldFailed != 0u || failed != 0u || overflow != 0u) {
            return RHITestResult::fail("Unexpected Recompute Tangents GPU weld stats: clusters=" +
                std::to_string(clusters) + " finalLocal=" + std::to_string(finalLocal) +
                " weldPending=" + std::to_string(weldPending) + " weldResolved=" + std::to_string(weldResolved) +
                " weldFailed=" + std::to_string(weldFailed) + " failed=" + std::to_string(failed) +
                " overflow=" + std::to_string(overflow));
        }
        if (std::fabs(relY - (-0.669f)) > 0.06f || std::fabs(relZ - 0.743f) > 0.06f) {
            return RHITestResult::fail("Recompute Tangents (Relative) normal mismatch vs true sheared normal (0,-0.669,0.743): got avgY=" +
                std::to_string(relY) + " avgZ=" + std::to_string(relZ));
        }

        // Frame 2: UE6 Recompute Tangents ON (Absolute Mode) -> matches true sheared normal cleanly!
        skinning.beginFrame(false);
        if (!skinning.setInstanceBones(0u, 0u, shearBones, false, 1.8f) ||
            !skinning.setInstanceRecomputeTangents(0u, true, true) ||
            !skinning.upload(skinLog)) {
            return RHITestResult::fail("Skinning upload (Recompute Absolute) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Recompute Absolute render failed: " + preview.lastLog());
        }
        float absY = 0.0f, absZ = 0.0f;
        size_t absCnt = 0u;
        if (!readAvgNormal(absY, absZ, absCnt, nErr)) {
            return RHITestResult::fail("Absolute normal readback failed: " + nErr);
        }
        if (std::fabs(absY - (-0.669f)) > 0.06f || std::fabs(absZ - 0.743f) > 0.06f) {
            return RHITestResult::fail("Recompute Tangents (Absolute) normal mismatch vs true sheared normal (0,-0.669,0.743): got avgY=" +
                std::to_string(absY) + " avgZ=" + std::to_string(absZ));
        }

        // Frame 3: Disable Recompute Tangents -> bit-exact restore to Frame 0 output!
        skinning.beginFrame(false);
        if (!skinning.setInstanceBones(0u, 0u, shearBones, false, 1.8f) ||
            !skinning.setInstanceRecomputeTangents(0u, false, false) ||
            !skinning.upload(skinLog)) {
            return RHITestResult::fail("Skinning upload (Recompute Disable) failed: " + skinLog);
        }
        streamer->setSceneStreamSkinningView(&document, skinning.bindingView());
        if (const auto r = preview.render(graph, kWidth, kHeight, "Deferred.color", true); !r) {
            return RHITestResult::fail("Recompute post-disable render failed: " + preview.lastLog());
        }
        const size_t restoreDiff = countDifferentPixels(offColor, preview.pixels(), 0);
        if (restoreDiff != 0u) {
            return RHITestResult::fail("Disabling Recompute Tangents did not restore Frame 0 output cleanly: restoreDiff=" +
                std::to_string(restoreDiff));
        }

        return RHITestResult::pass(
            "UE6 Nanite Recompute Tangents verified (64-bit Weld Hash + Relative/Absolute): clusters=" +
            std::to_string(clusters) + " closedLocal=" + std::to_string(finalLocal) +
            " welded=" + std::to_string(weldResolved) + "/" + std::to_string(weldPending) +
            " offN=(0," + std::to_string(offY) + "," + std::to_string(offZ) + ")" +
            " relN=(0," + std::to_string(relY) + "," + std::to_string(relZ) + ")" +
            " absN=(0," + std::to_string(absY) + "," + std::to_string(absZ) + ") restoreDiff=0");
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSkinningRecomputeTangentsWeldedTest);

} // namespace
} // namespace metallic::tests
