#include "RHITest.h"
#include "harness/Fixtures.h"
#include "TestResourceParameters.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Core/OpenEXRColor.h"
#include "Runtime/Render/Core/SceneColorConversion.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Scene/SceneLoader.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <thread>
#include <vector>

namespace metallic::tests {
using namespace render;
TEST(ColorSpace, RoundTripNeutralAndKnownPrimaries)
{
    using namespace color;
    // Independently calculated reference Rec.709/D65 red -> Bradford AP1/D60.
    const auto red = rec709ToACEScg({1, 0, 0});
    EXPECT_NEAR(red[0], 0.6130974, 2e-6);
    EXPECT_NEAR(red[1], 0.0701937, 2e-6);
    EXPECT_NEAR(red[2], 0.0206156, 2e-6);
    for (auto c : {RGB{0, 0, 0}, RGB{0.18f, 0.18f, 0.18f}, RGB{1, 0, 0}, RGB{0, 1, 0}, RGB{0, 0, 1}, RGB{-0.2f, 4, 100}}) {
        const auto back = ACEScgToRec709(rec709ToACEScg(c));
        for (int i = 0; i < 3; ++i) { EXPECT_NEAR(back[i], c[i], 3e-5); }
    }
    const auto neutral = rec709ToACEScg({0.18f, 0.18f, 0.18f});
    for (float v : neutral) { EXPECT_NEAR(v, 0.18f, 1e-6); }
    const auto white = transform(kD65ToD60, {0.950455927f, 1, 1.089057751f});
    EXPECT_NEAR(white[0], 0.952646075, 1e-6);
    EXPECT_NEAR(white[1], 1.0, 1e-6);
    EXPECT_NEAR(white[2], 1.008825184, 1e-6);
}
TEST(ColorSpace, MetadataAndAuthoringRemainIndependent)
{
    const color::RGB rgb{0.2f, 0.5f, 0.8f};
    EXPECT_EQ(color::fromLinearRec709(rgb, SceneWorkingColorSpace::LinearRec709), rgb);
    EXPECT_EQ(color::fromSource(rgb, kACEScg, SceneWorkingColorSpace::ACEScg), rgb);
    scene::RenderMaterial authored;
    authored.baseColorFactor = float4(1, 0, 0, 0.37f);
    authored.roughnessFactor = 0.23f;
    const auto working = resolveWorkingMaterial(authored);
    EXPECT_EQ(authored.baseColorFactor.x, 1);
    EXPECT_EQ(working.baseColorFactor.w, 0.37f);
    EXPECT_EQ(working.roughnessFactor, 0.23f);
    EXPECT_EQ(authored.normalTexture.colorMetadata.semantic, TextureSemantic::Data);
    EXPECT_EQ(authored.baseColorTexture.colorMetadata.semantic, TextureSemantic::Color);
    EXPECT_EQ(textureColorFlags({TextureSemantic::Data, kACEScg}), 5u);
    EXPECT_THROW(textureColorFlags({TextureSemantic::Color, {ColorPrimaries::ACESAP1, WhitePoint::D65, TransferFunction::Linear}}), std::invalid_argument);
    EXPECT_EQ(parseNRDColorSpaceMode("working"), NRDColorSpaceMode::WorkingSpace);
    EXPECT_EQ(parseNRDColorSpaceMode("rec709"), NRDColorSpaceMode::LinearRec709Adapter);
    EXPECT_THROW((void)parseNRDColorSpaceMode("ap0"), std::invalid_argument);
    EXPECT_TRUE(nrdUsesAP1WorkingColor(SceneWorkingColorSpace::ACEScg, NRDColorSpaceMode::WorkingSpace));
    EXPECT_FALSE(nrdUsesAP1WorkingColor(SceneWorkingColorSpace::ACEScg, NRDColorSpaceMode::LinearRec709Adapter));
    EXPECT_FALSE(nrdUsesAP1WorkingColor(SceneWorkingColorSpace::LinearRec709, NRDColorSpaceMode::WorkingSpace));
    EXPECT_FALSE(nrdUsesAP1WorkingColor(SceneWorkingColorSpace::LinearRec709, NRDColorSpaceMode::LinearRec709Adapter));
}

class WorkingColorGPUTest final : public RHITest {
public:
    WorkingColorGPUTest() { type = RHITestType::Rendering; name = "working_color_cpu_gpu_texture_contract"; }
    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        const auto created = bench::createTestDevice(context, {.applicationName = "Working color probe",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); });
        if (!created) { return RHITestResult::fail("Cannot initialize bindless color-probe device"); }
        auto& gpuDevice = *device;
        auto& graphicsQueue = *device->getQueue(QueueType::Graphics);
        std::string log;
        auto fail = [&](const char* message) { return RHITestResult::fail(std::string(message) + ": " + log); };
        ShaderCompileResult shader;
        const SlangMacroDefine reservedDefine{"METALLIC_WORKING_SPACE_ACESCG", "0"};
        const auto overrideResult = compileSlangShaderToSpirv({.moduleName = "WorkingColorProbe", .entryPointName = "main",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .macroDefines = {&reservedDefine, 1}}, log);
        if (!hasError(overrideResult, Error::InvalidArgument)) { return fail("Per-shader basis override was accepted"); }
        const SlangMacroDefine reservedNrdDefine{"METALLIC_NRD_COLOR_SPACE_WORKING", "0"};
        const auto nrdOverrideResult = compileSlangShaderToSpirv({.moduleName = "WorkingColorProbe", .entryPointName = "main",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .macroDefines = {&reservedNrdDefine, 1}}, log);
        if (!hasError(nrdOverrideResult, Error::InvalidArgument)) { return fail("Per-shader NRD color space override was accepted"); }
        const SlangMacroDefine adapterDefine{"METALLIC_TEST_NRD_ADAPTER", "1"};
        if (!compileSlangShaderToSpirv({.moduleName = "WorkingColorProbe", .entryPointName = "main",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .macroDefines = {&adapterDefine, 1}}, log).transform([&](auto value) { shader = std::move(value); })) { return fail("compile"); }
        const ComputeResourceBindingDesc layout{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::BatchBarrierProbeResources, output), .kind = ComputeResourceBindingKind::StorageBuffer};
        ComputeProgram program;
        if (!program.initialize(gpuDevice, {.spirv = shader.spirv, .bindings = {&layout, 1},
                .requiresRayQuery = false, .resourceParameterSize = sizeof(metallic::tests::BatchBarrierProbeResources)}, log)) { return fail("program"); }
        std::unique_ptr<Buffer> output;
        if (!gpuDevice.createBuffer({.size = 14*16, .structureStride = 16, .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto value) { output = std::move(value); })) { return fail("buffer"); }
        std::unique_ptr<CommandPool> pool;
        std::unique_ptr<CommandBuffer> commands;
        std::unique_ptr<Fence> fence;
        if (!gpuDevice.createCommandPool(graphicsQueue).transform([&](auto value) { pool = std::move(value); }) ||
            !pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); }) ||
            !gpuDevice.createFence({}).transform([&](auto value) { fence = std::move(value); }) || !commands->begin()) { return fail("commands"); }
        const ComputeDispatchBinding binding{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::BatchBarrierProbeResources, output), .buffer = output.get()};
        if (!program.dispatch({.commandBuffer = commands.get(), .bindings = {&binding, 1}}) || !commands->end()) { return fail("dispatch"); }
        CommandBuffer* raw = commands.get();
        if (!graphicsQueue.submit({.commandBuffers = {&raw, 1}, .signalFence = fence.get()}) || !fence->wait()) { return fail("submit"); }
        output->invalidate();
        const auto* actual = static_cast<const float*>(output->map());
        if (!actual) { return fail("map"); }
        const color::RGB sample{0.5f, 0.2f, 0.8f};
        auto linear = sample;
        for (auto& c : linear) { c = color::decodeSRGB(c); }
        const auto red = color::fromLinearRec709({1, 0, 0});
        auto product = linear;
        product[0] *= 0.8f; product[1] *= 0.3f; product[2] *= 0.7f;
        const std::array<color::RGB, 8> expected{red, color::RGB{1, 0, 0}, color::fromLinearRec709(linear),
            sample, color::fromSource(sample, kACEScg), color::fromLinearRec709(product),
            color::rec709ToACEScg({0.18f, 0.18f, 0.18f}), color::RGB{4, -0.2f, 10}};
        bool matches = true;
        for (size_t row = 0; row < expected.size(); ++row) {
            for (size_t channel = 0; channel < 3; ++channel) {
                if (!std::isfinite(actual[row*4 + channel]) || std::abs(actual[row*4 + channel] - expected[row][channel]) > 1e-5f) { matches = false; }
            }
        }
        matches &= std::abs(actual[3] - color::luminance(red)) < 1e-6f;
        const auto expectedNrdPacked = nrdColorSpaceMode() == NRDColorSpaceMode::WorkingSpace
            ? color::fromLinearRec709({0.8f, 0.3f, 0.1f})
            : color::RGB{0.8f, 0.3f, 0.1f};
        for (size_t c = 0; c < 3; ++c) { matches &= std::abs(actual[32 + c] - expectedNrdPacked[c]) < 1e-5f; }
        matches &= std::abs(actual[35] - 2.0f) < 1e-5f;
        auto clampNonNegative = [](color::RGB c) {
            for (float& v : c) { v = std::clamp(v, 0.0f, 65504.0f); }
            return c;
        };
        const auto wideWorking = color::fromSource({0.0f, 1.0f, 0.0f}, kACEScg);
        const auto expectedWideWorking = clampNonNegative(wideWorking);
        const auto expectedWideRec709 = clampNonNegative(color::ACEScgToRec709({0.0f, 1.0f, 0.0f}));
        const auto expectedWideRoundTrip = nrdColorSpaceMode() == NRDColorSpaceMode::WorkingSpace
            ? expectedWideWorking
            : color::fromLinearRec709(expectedWideRec709);
        for (size_t c = 0; c < 3; ++c) {
            matches &= std::abs(actual[44 + c] - expectedWideWorking[c]) < 1e-5f;
            matches &= std::abs(actual[48 + c] - expectedWideRec709[c]) < 1e-5f;
            matches &= std::abs(actual[52 + c] - expectedWideRoundTrip[c]) < 1e-5f;
        }
        matches &= std::abs(actual[47] - 3.0f) < 1e-5f && std::abs(actual[51] - 3.0f) < 1e-5f;
        auto ap1Product = color::rec709ToACEScg({0.8f, 0.3f, 0.7f});
        for (size_t c = 0; c < 3; ++c) { ap1Product[c] *= sample[c]; }
        const auto expectedAP1 = color::fromSource(ap1Product, kACEScg);
        for (size_t c = 0; c < 3; ++c) { matches &= std::abs(actual[36 + c] - expectedAP1[c]) < 1e-5f; }
        const auto expectedKey = color::fromLinearRec709({5.2f, 4.8f, 4.2f});
        for (size_t c = 0; c < 3; ++c) { matches &= std::abs(actual[40 + c] - expectedKey[c]) < 1e-5f; }
        output->unmap();
        return matches ? RHITestResult::pass() : RHITestResult::fail("CPU/GPU matrix, texture Color/Data or factor modulation mismatch");
    }
};
METALLIC_REGISTER_RHI_TEST(WorkingColorGPUTest);

namespace {

std::vector<uint8_t> buildFloatRGBAExrForGPUTest(
    uint32_t width,
    uint32_t height,
    const std::array<float, 4>& rgba,
    const color::EXRChromaticities& chroma)
{
    std::vector<uint8_t> out;
    const auto appendBytes = [&](const void* ptr, size_t len) {
        const auto* b = static_cast<const uint8_t*>(ptr);
        out.insert(out.end(), b, b + len);
    };
    const auto appendI32 = [&](int32_t v) { appendBytes(&v, sizeof(v)); };
    const auto appendU32 = [&](uint32_t v) { appendBytes(&v, sizeof(v)); };
    const auto appendU64 = [&](uint64_t v) { appendBytes(&v, sizeof(v)); };
    const auto appendF32 = [&](float v) { appendBytes(&v, sizeof(v)); };
    const auto appendAttr = [&](const char* name, const char* type, const void* payload, size_t len) {
        appendBytes(name, std::strlen(name) + 1);
        appendBytes(type, std::strlen(type) + 1);
        appendI32(static_cast<int32_t>(len));
        appendBytes(payload, len);
    };

    const uint8_t magic[4] = {0x76u, 0x2fu, 0x31u, 0x01u};
    appendBytes(magic, sizeof(magic));
    appendU32(2u);

    // Channels in alphabetical order: A, B, G, R (FLOAT = 2).
    {
        std::vector<uint8_t> chlist;
        for (const char* chName : {"A", "B", "G", "R"}) {
            chlist.push_back(static_cast<uint8_t>(chName[0]));
            chlist.push_back(0);
            const int32_t pixelType = 2;
            const uint8_t pad[4] = {0, 0, 0, 0};
            const int32_t sampling[2] = {1, 1};
            const auto push = [&](const void* p, size_t n) {
                const auto* b = static_cast<const uint8_t*>(p);
                chlist.insert(chlist.end(), b, b + n);
            };
            push(&pixelType, 4);
            push(pad, 4);
            push(sampling, 8);
        }
        chlist.push_back(0);
        appendAttr("channels", "chlist", chlist.data(), chlist.size());
    }
    const auto chromaVals = color::toChromaticitiesArray(chroma);
    appendAttr("chromaticities", "chromaticities", chromaVals.data(), sizeof(chromaVals));
    const uint8_t zeroByte = 0u;
    appendAttr("compression", "compression", &zeroByte, 1);
    const int32_t box[4] = {0, 0, static_cast<int32_t>(width) - 1, static_cast<int32_t>(height) - 1};
    appendAttr("dataWindow", "box2i", box, sizeof(box));
    appendAttr("displayWindow", "box2i", box, sizeof(box));
    appendAttr("lineOrder", "lineOrder", &zeroByte, 1);
    const float one = 1.0f;
    const float center[2] = {0.0f, 0.0f};
    appendAttr("pixelAspectRatio", "float", &one, sizeof(one));
    appendAttr("screenWindowCenter", "v2f", center, sizeof(center));
    appendAttr("screenWindowWidth", "float", &one, sizeof(one));
    out.push_back(0u);

    const size_t offsetTablePos = out.size();
    for (uint32_t y = 0; y < height; ++y) { appendU64(0u); }
    const int32_t linePayloadBytes = static_cast<int32_t>(width * 16u);
    const float channelOrder[4] = {rgba[3], rgba[2], rgba[1], rgba[0]}; // A, B, G, R
    for (uint32_t y = 0; y < height; ++y) {
        const uint64_t chunkOffset = static_cast<uint64_t>(out.size());
        std::memcpy(out.data() + offsetTablePos + static_cast<size_t>(y) * 8u, &chunkOffset, 8u);
        appendI32(static_cast<int32_t>(y));
        appendI32(linePayloadBytes);
        for (int c = 0; c < 4; ++c) {
            for (uint32_t x = 0; x < width; ++x) { appendF32(channelOrder[c]); }
        }
    }
    return out;
}

bool probeMaterialTextureGPU(
    Device& device,
    Queue& graphicsQueue,
    ScenePathTraceResources& resources,
    uint32_t textureIndex,
    uint32_t mip,
    uint32_t flags,
    std::array<float, 12>& outValues,
    std::string& log)
{
    ShaderCompileResult shader;
    if (!compileSlangShaderToSpirv({
            .moduleName = "Features/Debug/TextureResourceProbe",
            .entryPointName = "main",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, log)
            .transform([&](auto value) { shader = std::move(value); })) {
        return false;
    }
    const ComputeResourceBindingDesc layout[] = {
        {.binding = METALLIC_RESOURCE_MEMBER(TextureProbeResourceParameters, textures),
         .kind = ComputeResourceBindingKind::SampledImage,
         .descriptorCount = resources.materialTextureCount()},
        {.binding = METALLIC_RESOURCE_MEMBER(TextureProbeResourceParameters, output),
         .kind = ComputeResourceBindingKind::StorageBuffer},
    };
    ComputeProgram program;
    if (!program.initialize(device, {
            .spirv = shader.spirv,
            .pushConstantSize = 16,
            .bindings = {layout, 2},
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(TextureProbeResourceParameters)}, log)) {
        return false;
    }
    std::unique_ptr<Buffer> output;
    std::unique_ptr<CommandPool> pool;
    std::unique_ptr<CommandBuffer> commands;
    std::unique_ptr<Fence> fence;
    if (!device.createBuffer({.size = 48, .structureStride = 16, .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto v) { output = std::move(v); }) ||
        !device.createCommandPool(graphicsQueue).transform([&](auto v) { pool = std::move(v); }) ||
        !pool->createCommandBuffer().transform([&](auto v) { commands = std::move(v); }) ||
        !device.createFence({}).transform([&](auto v) { fence = std::move(v); }) ||
        !commands->begin()) {
        log = "Failed to initialize TextureResourceProbe command objects";
        return false;
    }
    const BufferBarrierDesc ready{
        .buffer = output.get(),
        .before = {},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
    };
    if (!commands->synchronize({.buffers = {&ready, 1}})) {
        log = "Failed to synchronize TextureResourceProbe output buffer";
        return false;
    }
    const ComputeDispatchBinding bindings[] = {
        {.binding = METALLIC_RESOURCE_MEMBER(TextureProbeResourceParameters, textures),
         .textureViews = {resources.materialTextureViews().data(), resources.materialTextureCount()}},
        {.binding = METALLIC_RESOURCE_MEMBER(TextureProbeResourceParameters, output), .buffer = output.get()},
    };
    const uint32_t push[4] = {textureIndex, mip, flags, 0u};
    if (!program.dispatch({.commandBuffer = commands.get(), .bindings = {bindings, 2},
            .pushData = push, .pushDataSize = sizeof(push)}) ||
        !commands->end()) {
        log = "Failed to record TextureResourceProbe dispatch";
        return false;
    }
    CommandBuffer* raw = commands.get();
    if (!graphicsQueue.submit({.commandBuffers = {&raw, 1}, .signalFence = fence.get()}) || !fence->wait()) {
        log = "Failed to execute TextureResourceProbe";
        return false;
    }
    output->invalidate();
    const auto* mapped = static_cast<const float*>(output->map());
    if (!mapped) {
        log = "Failed to map TextureResourceProbe readback";
        return false;
    }
    std::memcpy(outValues.data(), mapped, sizeof(outValues));
    output->unmap();
    return true;
}

} // namespace

class OpenEXRMaterialTextureGPUTest final : public RHITest {
public:
    OpenEXRMaterialTextureGPUTest()
    {
        type = RHITestType::Rendering;
        name = "openexr_material_texture_upload_and_color_flags";
    }
    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        const auto created = bench::createTestDevice(context, {
            .applicationName = "OpenEXR material texture probe",
            .enableValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); });
        if (!created) { return RHITestResult::fail("Cannot initialize bindless OpenEXR probe device"); }
        auto& gpuDevice = *device;
        auto& graphicsQueue = *device->getQueue(QueueType::Graphics);

        const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() /
            ("metallic_openexr_gpu_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        struct CleanupGuard {
            std::filesystem::path dir;
            ~CleanupGuard() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
        } cleanup{tmpDir};
        std::filesystem::create_directories(tmpDir);

        const auto writeFile = [](const std::filesystem::path& p, const void* data, size_t len) {
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            if (!f.is_open()) { return false; }
            f.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
            return f.good();
        };

        const auto p3Bytes = buildFloatRGBAExrForGPUTest(2, 2, {1.0f, 0.0f, 0.0f, 0.75f}, color::kDisplayP3Chromaticities);
        const auto acesBytes = buildFloatRGBAExrForGPUTest(2, 2, {2.5f, 0.5f, 0.125f, 1.0f}, color::kACEScgChromaticities);
        const auto dataBytes = buildFloatRGBAExrForGPUTest(2, 2, {0.9f, 0.4f, 0.1f, 1.0f}, color::kDisplayP3Chromaticities);
        std::vector<uint8_t> binBytes(44, 0u);
        const float positions[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
        const uint16_t indices[3] = {0u, 1u, 2u};
        std::memcpy(binBytes.data(), positions, sizeof(positions));
        std::memcpy(binBytes.data() + 36u, indices, sizeof(indices));

        const std::string gltfJson = R"({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "buffers": [{ "uri": "tri.bin", "byteLength": 44 }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 6, "target": 34963 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "images": [
                { "name": "P3Albedo", "uri": "p3_basecolor.exr" },
                { "name": "ACEScgEmissive", "uri": "acescg_emissive.exr" },
                { "name": "DataRoughness", "uri": "data_roughness.exr" }
            ],
            "textures": [{ "source": 0 }, { "source": 1 }, { "source": 2 }],
            "materials": [{
                "name": "EXRGPU",
                "pbrMetallicRoughness": {
                    "baseColorTexture": { "index": 0 },
                    "metallicRoughnessTexture": { "index": 2 }
                },
                "emissiveFactor": [1, 1, 1],
                "emissiveTexture": { "index": 1 }
            }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1, "material": 0 }] }]
        })";
        const std::filesystem::path gltfPath = tmpDir / "exr_gpu.gltf";
        if (!writeFile(tmpDir / "p3_basecolor.exr", p3Bytes.data(), p3Bytes.size()) ||
            !writeFile(tmpDir / "acescg_emissive.exr", acesBytes.data(), acesBytes.size()) ||
            !writeFile(tmpDir / "data_roughness.exr", dataBytes.data(), dataBytes.size()) ||
            !writeFile(tmpDir / "tri.bin", binBytes.data(), binBytes.size()) ||
            !writeFile(gltfPath, gltfJson.data(), gltfJson.size())) {
            return RHITestResult::fail("Failed to write temporary OpenEXR glTF fixture");
        }

        // Test BOTH direct Scene::load (CPUMaterialTexturePrefetch) AND SceneLoader (pre-decoded decodedMips).
        for (int pass = 0; pass < 2; ++pass) {
            scene::Scene directScene;
            std::unique_ptr<scene::SceneDocument> loaderScene;
            const scene::Scene* activeScene = nullptr;
            if (pass == 0) {
                if (!directScene.load(gltfPath)) {
                    return RHITestResult::fail("Scene::load failed: " + directScene.lastLoadResult().error);
                }
                activeScene = &directScene;
            } else {
                auto handle = scene::SceneLoader{}.request(gltfPath);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                while (!handle.complete() && std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                if (!handle.complete() || handle.progress().status != scene::SceneLoadStatus::Succeeded) {
                    return RHITestResult::fail("SceneLoader failed: " + handle.progress().error);
                }
                loaderScene = handle.takeResult();
                activeScene = loaderScene.get();
            }

            std::string log;
            ScenePathTraceResources resources;
            if (!resources.prepare(gpuDevice, graphicsQueue, {{"path", gltfPath.string()}}, activeScene, log) ||
                !graphicsQueue.waitIdle()) {
                return RHITestResult::fail("ScenePathTraceResources::prepare failed: " + log);
            }

#if defined(METALLIC_HAS_OPENEXR_CORE) && METALLIC_HAS_OPENEXR_CORE
            if (resources.materialTextureCount() != 4u) {
                return RHITestResult::fail("Expected fallback + 3 EXR textures, got " +
                    std::to_string(resources.materialTextureCount()) + " (pass=" + std::to_string(pass) + "): " + log);
            }
            const auto& mat = resources.materialGeneration()->parameters()[0];
            const uint32_t baseIdx = mat.baseColorTexture.textureIndex;
            const uint32_t emisIdx = mat.emissiveTexture.textureIndex;
            const uint32_t dataIdx = mat.metallicRoughnessTexture.textureIndex;
            for (uint32_t idx : {baseIdx, emisIdx, dataIdx}) {
                if (idx == 0u || idx >= resources.materialTextureCount()) {
                    return RHITestResult::fail("EXR material texture index invalid");
                }
                if (resources.materialTextureViews()[idx]->desc().format != Format::RGBA32Sfloat) {
                    return RHITestResult::fail("Expected Format::RGBA32Sfloat for OpenEXR material texture");
                }
            }

            const SceneWorkingColorSpace workingSpace = sceneWorkingColorSpace();
            const uint32_t workingPrimaries = static_cast<uint32_t>(
                workingSpace == SceneWorkingColorSpace::ACEScg ? ColorPrimaries::ACESAP1 : ColorPrimaries::Rec709);
            const uint32_t baseFlags = static_cast<uint32_t>(mat.baseColorTexture.transform0[3]);
            const uint32_t emisFlags = static_cast<uint32_t>(mat.emissiveTexture.transform0[3]);
            const uint32_t dataFlags = static_cast<uint32_t>(mat.metallicRoughnessTexture.transform0[3]);
            if (baseFlags != (1u | (workingPrimaries << 3u)) ||
                emisFlags != (1u | (static_cast<uint32_t>(ColorPrimaries::ACESAP1) << 3u)) ||
                dataFlags != 5u) {
                return RHITestResult::fail("Unexpected OpenEXR material transform0.w flags: base=" +
                    std::to_string(baseFlags) + " emis=" + std::to_string(emisFlags) +
                    " data=" + std::to_string(dataFlags));
            }

            // Probe all 3 textures on GPU via TextureResourceProbe.slang (including mip 1 for Display-P3).
            std::array<float, 12> p3Out{};
            std::array<float, 12> p3Mip1Out{};
            std::array<float, 12> acesOut{};
            std::array<float, 12> dataOut{};
            if (!probeMaterialTextureGPU(gpuDevice, graphicsQueue, resources, baseIdx, 0u, baseFlags, p3Out, log) ||
                !probeMaterialTextureGPU(gpuDevice, graphicsQueue, resources, baseIdx, 1u, baseFlags, p3Mip1Out, log) ||
                !probeMaterialTextureGPU(gpuDevice, graphicsQueue, resources, emisIdx, 0u, emisFlags, acesOut, log) ||
                !probeMaterialTextureGPU(gpuDevice, graphicsQueue, resources, dataIdx, 0u, dataFlags, dataOut, log)) {
                return RHITestResult::fail("GPU probe failed: " + log);
            }

            color::Matrix p3ToWorking{};
            if (!color::computeChromaticitiesToWorkingMatrix(color::kDisplayP3Chromaticities, workingSpace, p3ToWorking)) {
                return RHITestResult::fail("Failed to compute Display-P3 reference matrix");
            }
            const color::RGB expectedP3 = color::transform(p3ToWorking, {1.0f, 0.0f, 0.0f});
            const color::RGB expectedAcesWorking = color::fromSource({2.5f, 0.5f, 0.125f}, kACEScg, workingSpace);
            for (int c = 0; c < 3; ++c) {
                // output[0] = raw GPU texel, output[2] = materialTextureColor(sample, flags)
                if (std::abs(p3Out[c] - expectedP3[c]) > 1e-5f ||
                    std::abs(p3Out[8 + c] - expectedP3[c]) > 1e-5f ||
                    std::abs(p3Mip1Out[c] - expectedP3[c]) > 1e-5f) {
                    return RHITestResult::fail("Display-P3 EXR GPU color mismatch on pass " + std::to_string(pass));
                }
                if (std::abs(acesOut[8 + c] - expectedAcesWorking[c]) > 1e-4f) {
                    return RHITestResult::fail("ACEScg EXR GPU working-space color mismatch on pass " + std::to_string(pass));
                }
            }
            if (std::abs(p3Out[3] - 0.75f) > 1e-6f ||
                std::abs(acesOut[0] - 2.5f) > 1e-6f || std::abs(acesOut[1] - 0.5f) > 1e-6f || std::abs(acesOut[2] - 0.125f) > 1e-6f ||
                std::abs(dataOut[0] - 0.9f) > 1e-6f || std::abs(dataOut[1] - 0.4f) > 1e-6f || std::abs(dataOut[2] - 0.1f) > 1e-6f ||
                std::abs(dataOut[8] - 0.9f) > 1e-6f || std::abs(dataOut[9] - 0.4f) > 1e-6f || std::abs(dataOut[10] - 0.1f) > 1e-6f) {
                return RHITestResult::fail("OpenEXR GPU alpha / HDR / Data channel preservation mismatch");
            }
#else
            if (resources.materialTextureCount() != 1u || log.find("unavailable") == std::string::npos) {
                return RHITestResult::fail("Expected unavailable OpenEXR diagnostic when METALLIC_HAS_OPENEXR_CORE=0");
            }
#endif
        }
        return RHITestResult::pass("OpenEXR RGBA32Sfloat material upload, Display-P3 Bradford adaptation, ACEScg GPU flags, and raw Data preservation verified across prefetch and SceneLoader paths");
    }
};
METALLIC_REGISTER_RHI_TEST(OpenEXRMaterialTextureGPUTest);
} // namespace metallic::tests
