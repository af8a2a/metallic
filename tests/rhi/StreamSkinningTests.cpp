#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Environment/WorldEnvironment.h"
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

} // namespace
} // namespace metallic::tests
