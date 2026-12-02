#include "../TestResourceParameters.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Fixtures.h"
#include "TraceRecorder.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/ComputeKernel.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cmath>

namespace metallic::tests {
namespace {
using namespace render;
#define CASE_REQUIRE(expression) do { const auto& checked = (expression); if (!checked) { return RHITestResult::fail(std::string(#expression) + ": " + resultToString(checked)); } } while (false)

bool writeBuffer(Buffer& buffer, std::span<const std::byte> bytes)
{
    auto* mapped = buffer.map();
    if (!mapped) { return false; }
    std::memcpy(mapped, bytes.data(), bytes.size());
    buffer.flush(); buffer.unmap();
    return true;
}

RHITestResult compare(RHITestContext& context, Buffer& buffer, std::span<const std::byte> expected, const std::string& prefix)
{
    const auto* mapped = static_cast<const std::byte*>(buffer.map());
    if (!mapped) { return RHITestResult::fail("readback mapping failed"); }
    buffer.invalidate();
    std::vector<std::byte> actual(mapped, mapped + expected.size());
    buffer.unmap();
    const auto difference = std::mismatch(actual.begin(), actual.end(), expected.begin());
    const bool equal = difference.first == actual.end();
    if (context.evidence) {
        std::string artifact = prefix;
        for (uint32_t index = 1; std::filesystem::exists(context.evidence->root() / (artifact + "-actual.bin")); ++index) {
            artifact = prefix + "-" + std::to_string(index);
        }
        context.evidence->bytes(artifact + "-expected.bin", expected);
        context.evidence->bytes(artifact + "-actual.bin", actual);
        context.evidence->json(artifact + "-diff.json", {{"equal", equal}, {"bytes", actual.size()},
            {"firstMismatch", size_t(difference.first - actual.begin())}});
    }
    return equal ? RHITestResult::pass() : RHITestResult::fail(prefix + " readback mismatch");
}

class TextureSliceLifetimeTest final : public RHITest {
public:
    TextureSliceLifetimeTest() { type = RHITestType::Command; name = "texture_slice_bounds_and_lifetime"; }
    RHITestResult run(RHITestContext& context) override
    {
        auto texture = context.device.createTexture({
            .usage = TextureUsageBits::TransferSource | TextureUsageBits::TransferDestination,
            .format = Format::RGBA8Unorm, .width = 8, .height = 2});
        auto readback = context.device.createBuffer({.size = 256, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback});
        CASE_REQUIRE(texture); CASE_REQUIRE(readback);
        std::vector<std::byte> expected(256, std::byte{0xa7});
        if (!writeBuffer(**readback, expected)) { return RHITestResult::fail("readback initialization failed"); }
        bench::GPUCommands recording(context.graphicsQueue);
        CASE_REQUIRE(recording.initialize(context.device));
        auto& commands = *recording.commands;
        TextureBarrierDesc barrier{.texture = texture->get(), .oldLayout = TextureLayout::Undefined,
            .newLayout = TextureLayout::TransferDestination,
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
        CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
        std::weak_ptr<void> uploadAllocation;
        {
            auto upload = context.device.createBuffer({.size = 256, .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload});
            CASE_REQUIRE(upload);
            std::vector<std::byte> source(256, std::byte{0x33});
            for (uint32_t i = 0; i < 64; ++i) { source[128 + i] = expected[64 + i] = std::byte(i); }
            if (!writeBuffer(**upload, source)) { return RHITestResult::fail("upload initialization failed"); }
            auto slice = (*upload)->slice({128, 64});
            CASE_REQUIRE(slice);
            auto shortSlice = slice->subslice({0, 32});
            CASE_REQUIRE(shortSlice);
            if (!hasError(commands.copyBufferToTexture({.texture = texture->get(), .buffer = *shortSlice,
                    .width = 8, .height = 2}), Error::InvalidArgument) ||
                !hasError(commands.copyTextureToBuffer({.texture = texture->get(), .buffer = *slice,
                    .width = 8, .height = 2}), Error::InvalidArgument)) {
                return RHITestResult::fail("copy ignored slice bounds or transfer usage");
            }
            uploadAllocation = slice->retainAllocation();
            CASE_REQUIRE(commands.copyBufferToTexture({.texture = texture->get(), .buffer = *slice,
                .width = 8, .height = 2}));
        }
        if (uploadAllocation.expired()) { return RHITestResult::fail("recording did not retain upload allocation"); }
        barrier.oldLayout = TextureLayout::TransferDestination;
        barrier.newLayout = TextureLayout::TransferSource;
        barrier.before = barrier.after;
        barrier.after = {PipelineStageBits::Transfer, AccessBits::TransferRead};
        CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
        auto slice = (*readback)->slice({64, 64});
        CASE_REQUIRE(slice);
        auto shortSlice = slice->subslice({0, 32});
        CASE_REQUIRE(shortSlice);
        if (!hasError(commands.copyTextureToBuffer({.texture = texture->get(), .buffer = *shortSlice,
                .width = 8, .height = 2}), Error::InvalidArgument)) {
            return RHITestResult::fail("readback used backing size instead of slice size");
        }
        CASE_REQUIRE(commands.copyTextureToBuffer({.texture = texture->get(), .buffer = *slice,
            .width = 8, .height = 2}));
        CASE_REQUIRE(recording.submitAndWait());
        return compare(context, **readback, expected, "texture-slice");
    }
};
METALLIC_REGISTER_RHI_TEST(TextureSliceLifetimeTest);

class BCTextureBlockSamplingTest final : public RHITest {
public:
    BCTextureBlockSamplingTest() { type = RHITestType::Command; name = "bc_texture_block_sampling"; }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"texture.bc1.upload.sampled", "texture.bc3.upload.sampled"}, bench::Layer::RHI,
            "binding", "binding", {"BC1-actual.bin", "BC1-expected.bin", "BC1-diff.json",
                "BC3-actual.bin", "BC3-expected.bin", "BC3-diff.json"});
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().textureCompressionBC) {
            return RHITestResult::skip("Device has no BC texture compression");
        }
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless");
        }

        std::string log;
        auto shader = compileSlangShaderToSpirv({.moduleName = "FrameEnvironmentProbe", .entryPointName = "readEnvironment",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, log);
        if (!shader) { return RHITestResult::fail(log); }
        const auto imageMember = METALLIC_RESOURCE_MEMBER(FrameEnvironmentProbeResources, environment);
        const auto outputMember = METALLIC_RESOURCE_MEMBER(FrameEnvironmentProbeResources, output);
        const std::array layout{
            ComputeResourceBindingDesc{.binding = imageMember, .kind = ComputeResourceBindingKind::SampledImage},
            ComputeResourceBindingDesc{.binding = outputMember, .kind = ComputeResourceBindingKind::StorageBuffer},
        };
        ComputeKernel kernel;
        ComputeResourceEncoder encoder;
        auto initialized = initializeResourceKernel(context.device, {.spirv = shader->spirv, .bindings = layout,
            .requiresRayQuery = false, .resourceParameterSize = sizeof(FrameEnvironmentProbeResources)}, kernel, encoder, log);
        if (!initialized) { return RHITestResult::fail(log); }

        // Solid 4x4 blocks, with all selectors reading endpoint zero. A BC1
        // RGB block defaults to alpha one, and BC3 decodes its stored alpha.
        constexpr std::array<uint32_t, 8> bc1{0xf800, 0, 0xf800, 0, 0xf800, 0, 0xf800, 0};
        constexpr std::array<uint32_t, 16> bc3{0, 0, 0x07e0, 0, 0, 0, 0x07e0, 0, 0, 0, 0x07e0, 0, 0, 0, 0x07e0, 0};
        struct Layer {
            Format format;
            const char* name;
            std::span<const std::byte> blocks;
            std::array<float, 4> expected;
        };
        const std::array layers{
            Layer{Format::BC1Unorm, "BC1", std::as_bytes(std::span(bc1)), {1, 0, 0, 1}},
            Layer{Format::BC3Unorm, "BC3", std::as_bytes(std::span(bc3)), {0, 1, 0, 0}},
        };
        for (const auto& layer : layers) {
            auto texture = context.device.createTexture({
                .usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
                .format = layer.format, .width = 8, .height = 8});
            CASE_REQUIRE(texture);
            auto view = context.device.createTextureView(**texture, {});
            auto upload = context.device.createBuffer({.size = layer.blocks.size(), .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload});
            auto readback = context.device.createBuffer({.size = sizeof(layer.expected), .structureStride = sizeof(layer.expected),
                .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback});
            CASE_REQUIRE(view); CASE_REQUIRE(upload); CASE_REQUIRE(readback);
            if (!writeBuffer(**upload, layer.blocks)) { return RHITestResult::fail("BC upload initialization failed"); }
            auto uploadSlice = (*upload)->slice();
            CASE_REQUIRE(uploadSlice);

            bench::GPUCommands recording(context.graphicsQueue);
            CASE_REQUIRE(recording.initialize(context.device));
            auto& commands = *recording.commands;
            TextureBarrierDesc barrier{.texture = texture->get(), .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::TransferDestination, .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
            CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
            CASE_REQUIRE(commands.copyBufferToTexture({.texture = texture->get(), .buffer = *uploadSlice, .width = 8, .height = 8}));
            barrier.oldLayout = TextureLayout::TransferDestination;
            barrier.newLayout = TextureLayout::ShaderRead;
            barrier.before = barrier.after;
            barrier.after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead};
            CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
            const std::array bindings{
                ComputeDispatchBinding{.binding = imageMember, .textureView = view->get()},
                ComputeDispatchBinding{.binding = outputMember, .buffer = readback->get()},
            };
            CASE_REQUIRE(dispatchResources(kernel, encoder, {.commandBuffer = &commands, .bindings = bindings}));
            const BufferBarrierDesc complete{.buffer = readback->get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}};
            CASE_REQUIRE(commands.synchronize({.buffers = {&complete, 1}}));
            CASE_REQUIRE(recording.submitAndWait());
            auto verified = compare(context, **readback, std::as_bytes(std::span(layer.expected)), layer.name);
            if (!verified.passed) { return verified; }
        }
        return RHITestResult::pass("BC1 RGB and BC3 RGBA decode after tight block uploads");
    }
};
METALLIC_REGISTER_RHI_TEST(BCTextureBlockSamplingTest);

class TerrainVirtualTextureFeedbackCompactionTest final : public RHITest {
public:
    TerrainVirtualTextureFeedbackCompactionTest()
    {
        type = RHITestType::Command;
        name = "terrain_vt_feedback_compaction";
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless");
        }

        std::string log;
        auto shader = compileSlangShaderToSpirv({.moduleName = "Features/VisibilityBuffer/TerrainVirtualTextureFeedback",
            .entryPointName = "terrainVirtualTextureFeedbackCompactMain",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, log);
        if (!shader) { return RHITestResult::fail(std::string(resultToString(shader)) + ": " + log); }
        constexpr auto inputMember = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedback);
        constexpr auto outputMember = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedbackReadback);
        const std::array layout{
            ComputeResourceBindingDesc{.binding = inputMember, .kind = ComputeResourceBindingKind::StorageBuffer},
            ComputeResourceBindingDesc{.binding = outputMember, .kind = ComputeResourceBindingKind::StorageBuffer},
        };
        ComputeKernel kernel;
        ComputeResourceEncoder encoder;
        auto initialized = initializeResourceKernel(context.device, {.spirv = shader->spirv, .bindings = layout,
            .requiresRayQuery = false, .resourceParameterSize = sizeof(SceneRealtimeResourceParameters)}, kernel, encoder, log);
        if (!initialized) { return RHITestResult::fail(log); }

        constexpr uint32_t pageCount = 1024;
        constexpr uint32_t readbackBytes = (pageCount + 1) * 2 * sizeof(uint32_t);
        auto input = context.device.createBuffer({.size = pageCount * sizeof(uint32_t),
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload});
        auto readback = context.device.createBuffer({.size = readbackBytes,
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback});
        CASE_REQUIRE(input); CASE_REQUIRE(readback);
        const std::array bindings{
            ComputeDispatchBinding{.binding = inputMember, .buffer = input->get()},
            ComputeDispatchBinding{.binding = outputMember, .buffer = readback->get()},
        };

        // Run full first so smaller results reuse a buffer with stale tail records.
        for (const uint32_t selected : {pageCount, 0u, pageCount - 1, pageCount + 1}) {
            std::array<uint32_t, pageCount> expected{};
            if (selected == pageCount) {
                for (uint32_t page = 0; page < pageCount; ++page) { expected[page] = (page + 1) * 65537u; }
            } else if (selected < pageCount) {
                expected[selected] = 0xfedcba98u;
            }
            const auto expectedCount = static_cast<uint32_t>(
                std::ranges::count_if(expected, [](uint32_t count) { return count != 0; }));
            if (!writeBuffer(**input, std::as_bytes(std::span(expected)))) {
                return RHITestResult::fail("Feedback input upload failed");
            }

            bench::GPUCommands recording(context.graphicsQueue);
            CASE_REQUIRE(recording.initialize(context.device));
            auto& commands = *recording.commands;
            const std::array ready{
                BufferBarrierDesc{.buffer = input->get(),
                    .before = {PipelineStageBits::Host, AccessBits::HostWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}},
                BufferBarrierDesc{.buffer = readback->get(),
                    .before = {PipelineStageBits::Host, AccessBits::HostRead},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
            };
            CASE_REQUIRE(commands.synchronize({.buffers = ready}));
            CASE_REQUIRE(dispatchResources(kernel, encoder, {.commandBuffer = &commands, .bindings = bindings}));
            const BufferBarrierDesc hostReady{.buffer = readback->get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}};
            CASE_REQUIRE(commands.synchronize({.buffers = {&hostReady, 1}}));
            CASE_REQUIRE(recording.submitAndWait());

            const auto* words = static_cast<const uint32_t*>((*readback)->map());
            if (!words) { return RHITestResult::fail("Feedback readback map failed"); }
            (*readback)->invalidate();
            const uint32_t count = words[0];
            bool valid = count == expectedCount && words[1] == 0;
            for (uint32_t entry = 0; valid && entry < count; ++entry) {
                const uint32_t page = words[2 + 2 * entry];
                const uint32_t hits = words[3 + 2 * entry];
                valid = page < pageCount && hits != 0 && hits == expected[page];
                if (valid) { expected[page] = 0; }
            }
            (*readback)->unmap();
            if (!valid) {
                return RHITestResult::fail("Unexpected compact feedback header, page or count for input case " +
                    std::to_string(selected));
            }
        }
        return RHITestResult::pass("Compacted empty, boundary and full histograms without duplicate or truncated counts");
    }
};
METALLIC_REGISTER_RHI_TEST(TerrainVirtualTextureFeedbackCompactionTest);

class TextureSubresourceCopyTest final : public RHITest {
public:
    TextureSubresourceCopyTest() { type = RHITestType::Command; name = "texture_odd_mips_layers_volume_readback"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"texture.copy.offset.padding.readback", "texture.copy.mip.layer.readback",
            "texture.copy.volume.preserve.readback"}, bench::Layer::RHI, "core", "core",
            {"array-expected.bin", "array-actual.bin", "array-diff.json", "array-regions.json",
             "volume-expected.bin", "volume-actual.bin", "volume-diff.json", "volume-regions.json"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        for (bool volume : {false, true}) {
            const auto type = volume ? TextureType::Texture3D : TextureType::Texture2D;
            const uint32_t layers = volume ? 1 : 3, depth = volume ? 5 : 1;
            auto texture = context.device.createTexture({.type = type,
                .usage = TextureUsageBits::TransferSource | TextureUsageBits::TransferDestination,
                .format = Format::RGBA8Unorm, .width = 13, .height = 9, .depth = depth, .mipCount = 3, .layerCount = layers});
            CASE_REQUIRE(texture);
            struct Region { uint32_t mip, layer, width, height, depth, row, slice; uint64_t offset; };
            std::vector<Region> regions;
            uint64_t size = 64;
            for (uint32_t layer = 0; layer < layers; ++layer) {
                for (uint32_t mip = 0; mip < 3; ++mip) {
                    const uint32_t w = std::max(1u, 13u >> mip), h = std::max(1u, 9u >> mip), d = std::max(1u, depth >> mip);
                    const uint32_t row = (w + 3) * 4, slice = row * (h + 2);
                    regions.push_back({mip, layer, w, h, d, row, slice, size});
                    size += uint64_t(slice) * d + 64;
                }
            }
            std::vector<std::byte> source(size + 128, std::byte{0x33}), expected(size, std::byte{0xa7});
            const uint64_t seed = context.evidence ? bench::readJson(context.evidence->root() / "input.json").at("seed").get<uint64_t>() : 1;
            bench::Json description = bench::Json::array();
            for (const auto& r : regions) {
                description.push_back({{"mip", r.mip}, {"layer", r.layer}, {"width", r.width}, {"height", r.height},
                    {"depth", r.depth}, {"offset", r.offset}, {"rowPitch", r.row}, {"slicePitch", r.slice}});
                for (uint32_t z = 0; z < r.depth; ++z) {
                    for (uint32_t y = 0; y < r.height; ++y) {
                        for (uint32_t x = 0; x < r.width * 4; ++x) {
                            const auto i = r.offset + z * r.slice + y * r.row + x;
                            source[i] = std::byte((seed + 31 * r.layer + 11 * r.mip + 7 * z + 3 * y + x) & 255);
                            expected[i] = source[i];
                        }
                    }
                }
            }
            // Replace one interior rectangle of one mip/layer/z plane. Every
            // other texel and every host padding byte must retain its value.
            const auto& target = regions[volume ? 1 : 4];
            const uint32_t targetZ = volume ? 1 : 0;
            std::fill(source.begin() + size, source.end(), std::byte{0xde});
            for (uint32_t y = 0; y < 2; ++y) {
                for (uint32_t x = 0; x < 12; ++x) {
                    expected[target.offset + targetZ * target.slice + (y + 1) * target.row + 4 + x] = std::byte{0xde};
                }
            }
            auto upload = context.device.createBuffer({.size = source.size(), .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload});
            auto readback = context.device.createBuffer({.size = size, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback});
            CASE_REQUIRE(upload); CASE_REQUIRE(readback);
            std::vector<std::byte> sentinel(size, std::byte{0xa7});
            if (!writeBuffer(**upload, source) || !writeBuffer(**readback, sentinel)) { return RHITestResult::fail("upload mapping failed"); }
            bench::GPUCommands recording(context.graphicsQueue);
            CASE_REQUIRE(recording.initialize(context.device));
            auto& commands = *recording.commands;
            TextureBarrierDesc barrier{.texture = texture->get(), .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::TransferDestination, .before = {},
                .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}, .range = {0, 3, 0, layers}};
            CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
            for (const auto& r : regions) {
                CASE_REQUIRE((upload->get())->slice({r.offset}).and_then([&](const auto& bufferSlice) { return commands.copyBufferToTexture({.texture = texture->get(), .buffer = bufferSlice,
                    .bufferRowPitch = r.row, .bufferSlicePitch = r.slice, .width = r.width, .height = r.height,
                    .depth = r.depth, .mipLevel = r.mip, .baseLayer = r.layer}); }));
            }
            barrier.oldLayout = TextureLayout::TransferDestination;
            barrier.before = barrier.after;
            CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
            CASE_REQUIRE((upload->get())->slice({size}).and_then([&](const auto& bufferSlice) { return commands.copyBufferToTexture({.texture = texture->get(), .buffer = bufferSlice,
                .textureOffsetX = 1, .textureOffsetY = 1, .textureOffsetZ = int32_t(targetZ),
                .width = 3, .height = 2, .depth = 1, .mipLevel = target.mip, .baseLayer = target.layer}); }));
            barrier.newLayout = TextureLayout::TransferSource;
            barrier.after = {PipelineStageBits::Transfer, AccessBits::TransferRead};
            CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
            for (const auto& r : regions) {
                CASE_REQUIRE((readback->get())->slice({r.offset}).and_then([&](const auto& bufferSlice) { return commands.copyTextureToBuffer({.texture = texture->get(), .buffer = bufferSlice,
                    .bufferRowPitch = r.row, .bufferSlicePitch = r.slice, .width = r.width, .height = r.height,
                    .depth = r.depth, .mipLevel = r.mip, .baseLayer = r.layer}); }));
            }
            CASE_REQUIRE(recording.submitAndWait());
            const std::string prefix = volume ? "volume" : "array";
            if (context.evidence) { context.evidence->json(prefix + "-regions.json", {{"seed", seed}, {"regions", description}}); }
            if (context.evidence) {
                bench::Json visuals = bench::Json::array();
                const auto path = context.evidence->root() / "visuals.json";
                if (std::filesystem::exists(path)) { visuals = bench::readJson(path); }
                for (const auto& region : regions) {
                    if (region.layer > 0 || region.mip > 0) { continue; }
                    visuals.push_back({{"format", "rgba8"}, {"label", prefix + " mip 0 / layer 0 / z 0"},
                        {"actual", prefix + "-actual.bin"}, {"expected", prefix + "-expected.bin"},
                        {"width", region.width}, {"height", region.height}, {"rowPitch", region.row}, {"offset", region.offset}});
                }
                context.evidence->json("visuals.json", visuals);
            }
            auto result = compare(context, **readback, expected, prefix);
            if (!result.passed) { return result; }
            if (context.trace) {
                const auto identity = context.trace->textureId(**texture);
                bool initial = false, toRead = false;
                const bool unified = metallic::render::vulkan::deviceCapabilities(context.device).unifiedImageLayouts;
                const auto snapshot = context.trace->snapshot();
                for (const auto& event : snapshot.at("events")) {
                    if (event.at("kind") != "barrier") { continue; }
                    for (const auto& encoded : event.at("images")) {
                        if (encoded.at("resource").get<uint64_t>() != identity) { continue; }
                        const bench::Json range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 3, 0, layers};
                        if (encoded.at("range") != range ||
                            encoded.at("sourceFamily").get<uint32_t>() != VK_QUEUE_FAMILY_IGNORED ||
                            encoded.at("destinationFamily").get<uint32_t>() != VK_QUEUE_FAMILY_IGNORED) {
                            return RHITestResult::fail("encoded texture barrier changed mip/layer range or queue ownership");
                        }
                        initial |= encoded.at("oldLayout").get<int>() == VK_IMAGE_LAYOUT_UNDEFINED &&
                            encoded.at("newLayout").get<int>() == (unified ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) &&
                            encoded.at("after").at("access").get<uint64_t>() == VK_ACCESS_2_TRANSFER_WRITE_BIT;
                        toRead |= encoded.at("newLayout").get<int>() == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
                            encoded.at("before").at("access").get<uint64_t>() == VK_ACCESS_2_TRANSFER_WRITE_BIT &&
                            encoded.at("after").at("access").get<uint64_t>() == VK_ACCESS_2_TRANSFER_READ_BIT;
                    }
                    if (unified) {
                        for (const auto& requested : event.at("requested")) {
                            if (requested.value("resource", uint64_t(0)) != identity || requested.at("kind") != "image" ||
                                requested.at("newLayout").get<int>() != int(TextureLayout::TransferSource)) { continue; }
                            for (const auto& encoded : event.at("memory")) {
                                toRead |= (encoded.at("before").at("access").get<uint64_t>() & VK_ACCESS_2_TRANSFER_WRITE_BIT) &&
                                    (encoded.at("after").at("access").get<uint64_t>() & VK_ACCESS_2_TRANSFER_READ_BIT);
                            }
                        }
                    }
                }
                if (context.evidence) { context.evidence->json(prefix + "-trace-checks.json", {{"initialTransition", initial}, {"copyReadVisibility", toRead}}); }
                if (!initial || !toRead) { return RHITestResult::fail("encoded texture layout/visibility missing from trace"); }
            }
        }
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(TextureSubresourceCopyTest);

class TextureLayerCopyTest final : public RHITest {
public:
    TextureLayerCopyTest() { type = RHITestType::Command; name = "texture_copy_layer_range_and_mips"; }
    RHITestResult run(RHITestContext& context) override
    {
        constexpr uint32_t layers = 5, mipBytes = 4 * 4 * 4, baseBytes = 8 * 8 * 4;
        const TextureDesc desc{.usage = TextureUsageBits::TransferSource | TextureUsageBits::TransferDestination,
            .format = Format::RGBA8Unorm, .width = 8, .height = 8, .mipCount = 2, .layerCount = layers};
        auto source = context.device.createTexture(desc), destination = context.device.createTexture(desc);
        auto upload = context.device.createBuffer({.size = mipBytes * layers, .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload});
        auto readback = context.device.createBuffer({.size = (baseBytes + mipBytes) * layers,
            .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback});
        CASE_REQUIRE(source); CASE_REQUIRE(destination); CASE_REQUIRE(upload); CASE_REQUIRE(readback);
        std::vector<std::byte> data(mipBytes * layers);
        for (uint32_t layer = 0; layer < layers; ++layer) {
            std::fill_n(data.begin() + layer * mipBytes, mipBytes, std::byte(31 + layer));
        }
        if (!writeBuffer(**upload, data)) { return RHITestResult::fail("array upload failed"); }
        auto uploadSlice = (*upload)->slice();
        auto mipReadback = (*readback)->slice({0, mipBytes * layers});
        auto baseReadback = (*readback)->slice({mipBytes * layers, baseBytes * layers});
        CASE_REQUIRE(uploadSlice); CASE_REQUIRE(mipReadback); CASE_REQUIRE(baseReadback);
        bench::GPUCommands recording(context.graphicsQueue);
        CASE_REQUIRE(recording.initialize(context.device));
        auto& commands = *recording.commands;
        std::array<TextureBarrierDesc, 2> barriers;
        for (size_t i = 0; i < barriers.size(); ++i) {
            barriers[i] = {.texture = i == 0 ? source->get() : destination->get(),
                .oldLayout = TextureLayout::Undefined, .newLayout = TextureLayout::TransferDestination,
                .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}, .range = {0, 2, 0, layers}};
        }
        CASE_REQUIRE(commands.synchronize({.textures = barriers}));
        CASE_REQUIRE(commands.copyBufferToTexture({.texture = source->get(), .buffer = *uploadSlice,
            .width = 4, .height = 4, .mipLevel = 1, .layerCount = layers}));
        CASE_REQUIRE(commands.clearColorTexture(**destination, TextureLayout::TransferDestination, {0, 0, 0, 1}));
        for (const TextureSubresourceRange& invalidRange : {
            TextureSubresourceRange{0, 3, 0, 1},
            TextureSubresourceRange{0, 1, layers, 1},
            TextureSubresourceRange{0, 0, 0, 1},
            TextureSubresourceRange{0, 1, 0, 0},
        }) {
            if (!hasError(commands.clearColorTexture(**destination, TextureLayout::TransferDestination, {1, 0, 0, 1}, invalidRange),
                Error::InvalidArgument)) {
                return RHITestResult::fail("out-of-range clearColorTexture subresource accepted");
            }
        }
        CASE_REQUIRE(commands.clearColorTexture(**destination, TextureLayout::TransferDestination, {1, 0, 0, 1}, {0, 1, 1, 2}));
        for (auto& barrier : barriers) {
            barrier.oldLayout = TextureLayout::TransferDestination; barrier.before = barrier.after;
        }
        barriers[0].newLayout = TextureLayout::TransferSource;
        barriers[0].after = {PipelineStageBits::Transfer, AccessBits::TransferRead};
        CASE_REQUIRE(commands.synchronize({.textures = barriers}));
        TextureCopyDesc copy{.source = source->get(), .destination = destination->get(), .width = 4, .height = 4,
            .sourceMipLevel = 1, .sourceBaseLayer = 1, .destinationMipLevel = 1, .destinationBaseLayer = 2, .layerCount = 2};
        for (uint32_t count : {0u, 4u, UINT32_MAX}) {
            auto invalid = copy; invalid.layerCount = count;
            if (!hasError(commands.copyTexture(invalid), Error::InvalidArgument)) {
                return RHITestResult::fail("out-of-range copy layer count accepted");
            }
        }
        auto invalidSource = copy; invalidSource.sourceBaseLayer = 4;
        auto invalidDestination = copy; invalidDestination.destinationBaseLayer = UINT32_MAX;
        auto invalidMip = copy; invalidMip.sourceMipLevel = 2;
        auto invalidExtent = copy; invalidExtent.width = 8;
        for (const auto& invalid : {invalidSource, invalidDestination, invalidMip, invalidExtent}) {
            if (!hasError(commands.copyTexture(invalid), Error::InvalidArgument)) {
                return RHITestResult::fail("out-of-range copy subresource accepted");
            }
        }
        CASE_REQUIRE(commands.copyTexture(copy));
        barriers[1].newLayout = TextureLayout::TransferSource;
        barriers[1].after = {PipelineStageBits::Transfer, AccessBits::TransferRead};
        CASE_REQUIRE(commands.synchronize({.textures = {&barriers[1], 1}}));
        CASE_REQUIRE(commands.copyTextureToBuffer({.texture = destination->get(), .buffer = *mipReadback,
            .width = 4, .height = 4, .mipLevel = 1, .layerCount = layers}));
        CASE_REQUIRE(commands.copyTextureToBuffer({.texture = destination->get(), .buffer = *baseReadback,
            .width = 8, .height = 8, .layerCount = layers}));
        CASE_REQUIRE(recording.submitAndWait());
        std::vector<std::byte> expected((mipBytes + baseBytes) * layers);
        for (size_t i = 3; i < expected.size(); i += 4) { expected[i] = std::byte{255}; }
        for (uint32_t layer = 1; layer < 3; ++layer) {
            const size_t baseOffset = mipBytes * layers + layer * baseBytes;
            for (size_t i = 0; i < baseBytes; i += 4) { expected[baseOffset + i] = std::byte{255}; }
        }
        for (uint32_t layer = 2; layer < 4; ++layer) {
            std::copy_n(data.begin() + (layer - 1) * mipBytes, mipBytes, expected.begin() + layer * mipBytes);
        }
        return compare(context, **readback, expected, "texture-layer-copy");
    }
};
METALLIC_REGISTER_RHI_TEST(TextureLayerCopyTest);

class MultipleColorAttachmentsTest final : public RHITest {
public:
    MultipleColorAttachmentsTest() { type = RHITestType::Rendering; name = "graphics_four_mrt_readback"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::array<std::unique_ptr<ShaderModule>, 3> modules;
        const char* entries[]{"vertexMain", "fragmentMain", "depthMain"};
        for (size_t i = 0; i < modules.size(); ++i) {
            std::string log;
            auto shader = compileSlangShaderToSpirv({.moduleName = "TestbenchMRT", .entryPointName = entries[i],
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, log);
            if (!shader) { return RHITestResult::fail(log); }
            auto module = context.device.createShaderModule({.spirv = shader->spirv});
            CASE_REQUIRE(module); modules[i] = std::move(*module);
        }
        GraphicsPipelineDesc desc{.vertexShader = {modules[0].get()}, .fragmentShader = {modules[1].get()},
            .colorFormats = {Format::RGBA8Unorm, Format::RGBA8Unorm, Format::RGBA8Unorm, Format::RGBA8Unorm},
            .colorAttachmentCount = 4};
        for (uint32_t count : {0u, 5u, GraphicsPipelineDesc::kMaxColorAttachments + 1}) {
            auto invalid = desc; invalid.colorAttachmentCount = count;
            if (!hasError(context.device.createGraphicsPipeline(invalid), Error::InvalidArgument)) {
                return RHITestResult::fail("invalid color attachment count or Unknown format accepted");
            }
        }
        auto invalid = desc; invalid.colorFormats[3] = Format::D32Sfloat;
        if (!hasError(context.device.createGraphicsPipeline(invalid), Error::InvalidArgument)) {
            return RHITestResult::fail("depth format accepted as color attachment");
        }
        auto pipeline = context.device.createGraphicsPipeline(desc);
        CASE_REQUIRE(pipeline);
        auto depthOnly = desc;
        depthOnly.colorAttachmentCount = 0;
        depthOnly.depthStencilFormat = Format::D32Sfloat;
        depthOnly.fragmentShader.module = modules[2].get();
        CASE_REQUIRE(context.device.createGraphicsPipeline(depthOnly));
        constexpr uint32_t width = 16, height = 8;
        std::array<std::unique_ptr<Texture>, 4> textures;
        std::array<std::unique_ptr<TextureView>, 4> views;
        std::array<std::unique_ptr<Buffer>, 4> readbacks;
        std::array<TextureBarrierDesc, 4> barriers;
        std::array<RenderingAttachmentDesc, 4> attachments;
        for (size_t i = 0; i < textures.size(); ++i) {
            auto texture = context.device.createTexture({.usage = TextureUsageBits::ColorAttachment | TextureUsageBits::TransferSource,
                .format = Format::RGBA8Unorm, .width = width, .height = height});
            CASE_REQUIRE(texture); textures[i] = std::move(*texture);
            auto view = context.device.createTextureView(*textures[i], {});
            CASE_REQUIRE(view); views[i] = std::move(*view);
            auto readback = context.device.createBuffer({.size = width * height * 4,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback});
            CASE_REQUIRE(readback); readbacks[i] = std::move(*readback);
            barriers[i] = {.texture = textures[i].get(), .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::ColorAttachment,
                .after = {PipelineStageBits::ColorAttachment, AccessBits::ColorWrite}};
            attachments[i] = {.view = views[i].get(), .layout = TextureLayout::ColorAttachment,
                .loadOp = LoadOp::Clear, .storeOp = StoreOp::Store};
        }
        bench::GPUCommands recording(context.graphicsQueue);
        CASE_REQUIRE(recording.initialize(context.device));
        auto& commands = *recording.commands;
        CASE_REQUIRE(commands.synchronize({.textures = barriers}));
        CASE_REQUIRE(commands.beginRendering({.renderArea = {0, 0, width, height}, .colorAttachments = attachments}));
        CASE_REQUIRE(commands.bindExecution((*pipeline)->execution()));
        CASE_REQUIRE(commands.setViewport({0, 0, float(width), float(height), 0, 1}));
        commands.setScissor({0, 0, width, height});
        CASE_REQUIRE(commands.draw(3));
        commands.endRendering();
        for (auto& barrier : barriers) {
            barrier.oldLayout = TextureLayout::ColorAttachment; barrier.newLayout = TextureLayout::TransferSource;
            barrier.before = barrier.after; barrier.after = {PipelineStageBits::Transfer, AccessBits::TransferRead};
        }
        CASE_REQUIRE(commands.synchronize({.textures = barriers}));
        for (size_t i = 0; i < textures.size(); ++i) {
            auto slice = readbacks[i]->slice(); CASE_REQUIRE(slice);
            CASE_REQUIRE(commands.copyTextureToBuffer({.texture = textures[i].get(), .buffer = *slice,
                .width = width, .height = height}));
        }
        CASE_REQUIRE(recording.submitAndWait());
        const std::array<std::array<uint8_t, 4>, 4> colors{{{255, 0, 0, 255}, {0, 255, 0, 255},
            {0, 0, 255, 255}, {255, 255, 0, 255}}};
        for (size_t i = 0; i < textures.size(); ++i) {
            std::vector<std::byte> expected(width * height * 4);
            for (size_t j = 0; j < expected.size(); ++j) { expected[j] = std::byte(colors[i][j % 4]); }
            auto result = compare(context, *readbacks[i], expected, "mrt" + std::to_string(i));
            if (!result.passed) { return result; }
        }
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(MultipleColorAttachmentsTest);

class GraphicsExecutionSwitchTest final : public RHITest {
public:
    GraphicsExecutionSwitchTest() { type = RHITestType::Rendering; name = "graphics_pipeline_shader_object_aba_readback"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"graphics.pipeline.shaderObject.aba.readback", "graphics.viewport.scissor.readback", "graphics.stage.contract"},
            bench::Layer::RHI, "core", "core", {"aba-expected.bin", "aba-actual.bin", "aba-diff.json"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        if (!hasError(context.device.createGraphicsPipeline({}), Error::InvalidArgument) ||
            !hasError(context.device.createGraphicsShaderObjectProgram({}), Error::InvalidArgument)) {
            return RHITestResult::fail("empty graphics stages did not return InvalidArgument");
        }
        std::array<std::unique_ptr<ShaderModule>, 3> modules;
        const char* entries[]{"vertexMain", "redMain", "greenMain"};
        for (size_t i = 0; i < modules.size(); ++i) {
            std::string log;
            auto shader = compileSlangShaderToSpirv({.moduleName = "TestbenchState", .entryPointName = entries[i],
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, log);
            if (!shader) { return RHITestResult::fail(log); }
            auto module = context.device.createShaderModule({.spirv = shader->spirv});
            CASE_REQUIRE(module); modules[i] = std::move(*module);
        }
        auto pipeline = context.device.createGraphicsPipeline({.vertexShader = {modules[0].get()},
            .fragmentShader = {modules[1].get()}, .colorFormats = {Format::RGBA8Unorm}, .colorAttachmentCount = 1});
        auto shaders = context.device.createGraphicsShaderObjectProgram({.vertexShader = {modules[0].get()},
            .fragmentShader = {modules[2].get()}});
        CASE_REQUIRE(pipeline); CASE_REQUIRE(shaders);
        constexpr uint32_t width = 39, height = 11;
        auto texture = context.device.createTexture({.usage = TextureUsageBits::ColorAttachment | TextureUsageBits::TransferSource,
            .format = Format::RGBA8Unorm, .width = width, .height = height});
        CASE_REQUIRE(texture);
        auto view = context.device.createTextureView(**texture, {});
        auto readback = context.device.createBuffer({.size = width * height * 4, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback});
        CASE_REQUIRE(view); CASE_REQUIRE(readback);
        bench::GPUCommands recording(context.graphicsQueue);
        CASE_REQUIRE(recording.initialize(context.device));
        auto& commands = *recording.commands;
        TextureBarrierDesc barrier{.texture = texture->get(), .oldLayout = TextureLayout::Undefined,
            .newLayout = TextureLayout::ColorAttachment, .before = {},
            .after = {PipelineStageBits::ColorAttachment, AccessBits::ColorWrite}, .range = {0, 1, 0, 1}};
        CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
        RenderingAttachmentDesc attachment{.view = view->get(), .layout = TextureLayout::ColorAttachment,
            .loadOp = LoadOp::Clear, .storeOp = StoreOp::Store, .clearColor = {0, 0, 0, 1}};
        CASE_REQUIRE(commands.beginRendering({.renderArea = {0, 0, width, height}, .colorAttachments = {&attachment, 1}}));
        for (uint32_t i = 0; i < 3; ++i) {
            CASE_REQUIRE(commands.bindExecution(i == 1 ? (*shaders)->execution() : (*pipeline)->execution()));
            CASE_REQUIRE(commands.setViewport({float(i * 13), 0, 13, float(height), 0, 1}));
            commands.setScissor({int32_t(i * 13 + 1), 1, 11, height - 2});
            CASE_REQUIRE(commands.draw(3));
        }
        commands.endRendering();
        barrier.oldLayout = TextureLayout::ColorAttachment; barrier.newLayout = TextureLayout::TransferSource;
        barrier.before = barrier.after; barrier.after = {PipelineStageBits::Transfer, AccessBits::TransferRead};
        CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
        CASE_REQUIRE((readback->get())->slice().and_then([&](const auto& bufferSlice) { return commands.copyTextureToBuffer({.texture = texture->get(), .buffer = bufferSlice, .width = width, .height = height}); }));
        CASE_REQUIRE(recording.submitAndWait());
        std::vector<std::byte> expected(width * height * 4);
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const auto offset = (y * width + x) * 4;
                expected[offset + 3] = std::byte{255};
                if (y > 0 && y < height - 1 && x % 13 > 0 && x % 13 < 12) {
                    expected[offset + (x / 13 == 1 ? 1 : 0)] = std::byte{255};
                }
            }
        }
        if (context.evidence) {
            context.evidence->json("visuals.json", bench::Json::array({{{"format", "rgba8"}, {"label", "Pipeline / shader object / pipeline"},
                {"actual", "aba-actual.bin"}, {"expected", "aba-expected.bin"}, {"width", width}, {"height", height}}}));
        }
        return compare(context, **readback, expected, "aba");
    }
};
METALLIC_REGISTER_RHI_TEST(GraphicsExecutionSwitchTest);

class CopyTimestampReuseTest final : public RHITest {
public:
    CopyTimestampReuseTest() { type = RHITestType::Command; name = "copy_timestamp_host_reset_reuse_readback"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "sync", .profile = "async",
            .requirements = {.validation = bench::Validation::Synchronization,
                .capabilities = {bench::Capability::TimestampQueries, bench::Capability::IndependentCopy},
                .queues = {QueueType::Graphics, QueueType::Copy}, .timestampQueues = {QueueType::Copy}},
            .coverage = {"query.copyQueue.hostReset.readback", "query.partialReset.contract", "query.completedReuse.readback"},
            .artifacts = {"copy-queries.json", "query-copy-actual.bin", "query-copy-expected.bin", "query-copy-diff.json"}};
    }
    RHITestResult run(RHITestContext& context) override
    {
        auto* queue = context.device.getQueue(QueueType::Copy);
        if (!queue || !queue->timestampValidBits()) { return RHITestResult::skip("copy timestamps unavailable"); }
        auto queries = context.device.createTimestampQueryPool(*queue, {.queryCount = 2});
        auto upload = context.device.createBuffer({.size = 256, .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload, .queueAccess = QueueAccessBits::Copy});
        auto output = context.device.createBuffer({.size = 256, .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback, .queueAccess = QueueAccessBits::Copy});
        CASE_REQUIRE(queries); CASE_REQUIRE(upload); CASE_REQUIRE(output);
        bench::Json records = bench::Json::array();
        for (uint32_t iteration = 0; iteration < 6; ++iteration) {
            std::array<std::byte, 256> expected;
            for (uint32_t i = 0; i < expected.size(); ++i) { expected[i] = std::byte((iteration * 19 + i) & 255); }
            if (!writeBuffer(**upload, expected)) { return RHITestResult::fail("copy query upload failed"); }
            CASE_REQUIRE((*queries)->reset(0, 2));
            bench::GPUCommands recording(*queue);
            CASE_REQUIRE(recording.initialize(context.device));
            CASE_REQUIRE(recording.commands->writeTimestamp(**queries, 0, PipelineStageBits::TopOfPipe));
            auto from = (*upload)->slice(), to = (*output)->slice();
            CASE_REQUIRE(from); CASE_REQUIRE(to);
            CASE_REQUIRE(recording.commands->copyBuffer(*from, *to));
            CASE_REQUIRE(recording.commands->writeTimestamp(**queries, 1, PipelineStageBits::BottomOfPipe));
            CASE_REQUIRE(recording.submitAndWait());
            std::array<TimestampQueryResult, 2> values{};
            CASE_REQUIRE((*queries)->readResults(0, values));
            const auto duration = (*queries)->durationMilliseconds(values[0].value, values[1].value);
            if (!values[0].available || !values[1].available || !std::isfinite(duration) || duration < 0) {
                return RHITestResult::fail("completed copy timestamps unavailable/invalid");
            }
            if (!hasError((*queries)->reset(1, UINT32_MAX), Error::InvalidArgument) ||
                !hasError((*queries)->reset(2, 1), Error::InvalidArgument)) {
                return RHITestResult::fail("query reset range was not rejected");
            }
            std::array<TimestampQueryResult, 2> unchanged{};
            CASE_REQUIRE((*queries)->readResults(0, unchanged));
            if (!unchanged[0].available || !unchanged[1].available || unchanged[0].value != values[0].value || unchanged[1].value != values[1].value) {
                return RHITestResult::fail("rejected reset changed completed query state");
            }
            CASE_REQUIRE((*queries)->reset(0, 1));
            CASE_REQUIRE((*queries)->readResults(0, unchanged));
            records.push_back({{"iteration", iteration}, {"begin", values[0].value}, {"end", values[1].value},
                {"milliseconds", duration}, {"resetAvailable", unchanged[0].available}, {"retainedAvailable", unchanged[1].available}});
            if (context.evidence) { context.evidence->json("copy-queries.json", records); }
            if (unchanged[0].available || !unchanged[1].available || unchanged[1].value != values[1].value) {
                return RHITestResult::fail("partial reset changed the wrong query");
            }
            const auto result = compare(context, **output, expected, "query-copy");
            if (!result.passed) { return result; }
        }
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(CopyTimestampReuseTest);

class NonuniformSampledBindingsTest final : public RHITest {
public:
    NonuniformSampledBindingsTest() { type = RHITestType::Rendering; name = "binding_nonuniform_images_samplers_reuse"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"binding.sampledImage.sampler.nonuniform.readback", "binding.completedReuse.readback"},
            bench::Layer::RHI, "binding", "binding", {"sample0-actual.bin", "sample0-expected.bin", "sample0-diff.json",
                "sample1-actual.bin", "sample1-expected.bin", "sample1-diff.json"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        struct Params { GPUBufferSpan images; ShaderSampler samplers[2]; ShaderBuffer output; };
        static_assert(sizeof(Params) == 24);
        constexpr uint64_t abi = 0x544253414d504c45ull;
        std::string log;
        auto shader = compileSlangShaderToSpirv({.moduleName = "TestbenchBindings", .entryPointName = "main",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders", .descriptorHeapMode = SlangDescriptorHeapMode::Mapped}, log);
        if (!shader) { return RHITestResult::fail(log); }
        ComputeKernel kernel;
        CASE_REQUIRE(kernel.initialize(context.device, {.spirv = shader->spirv, .parameters = parameterAbi<Params>(abi)}, log));
        auto registry = metallic::render::ResourceRegistry::forDevice(context.device);
        CASE_REQUIRE(registry);
        std::array<std::unique_ptr<Texture>, 2> images;
        std::array<std::unique_ptr<TextureView>, 2> views;
        for (uint32_t i = 0; i < 2; ++i) {
            auto image = context.device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
                .format = Format::RGBA8Unorm});
            CASE_REQUIRE(image); images[i] = std::move(*image);
            auto view = context.device.createTextureView(*images[i], {});
            CASE_REQUIRE(view); views[i] = std::move(*view);
        }
        auto output = context.device.createBuffer({.size = 33 * 16, .structureStride = 16, .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::HostReadback});
        CASE_REQUIRE(output);
        ParameterWriter writer(context.device, **registry);
        TextureView* pointers[]{views[0].get(), views[1].get()};
        const Params params{writer.sampledImages(pointers), {writer.sampler({.minFilter = SamplerFilter::Nearest,
            .magFilter = SamplerFilter::Nearest}), writer.sampler({})}, writer.buffer(output->get())};
        auto packet = writer.encode(params, abi);
        CASE_REQUIRE(packet);
        for (uint32_t iteration = 0; iteration < 2; ++iteration) {
            std::array<std::byte, 33 * 16> sentinel;
            sentinel.fill(std::byte{0xa7});
            if (!writeBuffer(**output, sentinel)) { return RHITestResult::fail("binding sentinel map failed"); }
            bench::GPUCommands recording(context.graphicsQueue);
            CASE_REQUIRE(recording.initialize(context.device));
            auto& commands = *recording.commands;
            for (uint32_t i = 0; i < 2; ++i) {
                TextureBarrierDesc barrier{.texture = images[i].get(),
                    .oldLayout = iteration ? TextureLayout::ShaderRead : TextureLayout::Undefined,
                    .newLayout = TextureLayout::TransferDestination,
                    .before = iteration ? SyncScope{PipelineStageBits::ComputeShader, AccessBits::ShaderRead} : SyncScope{},
                    .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}, .range = {0, 1, 0, 1}};
                CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
                CASE_REQUIRE(commands.clearColorTexture(*images[i], TextureLayout::TransferDestination,
                    i == iteration ? ColorValue{1, 0, 0, 1} : ColorValue{0, 1, 0, 1}));
                barrier.oldLayout = TextureLayout::TransferDestination; barrier.newLayout = TextureLayout::ShaderRead;
                barrier.before = barrier.after; barrier.after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead};
                CASE_REQUIRE(commands.synchronize({.textures = {&barrier, 1}}));
            }
            CASE_REQUIRE(kernel.dispatch(commands, *packet, 1));
            CASE_REQUIRE(recording.submitAndWait());
            std::array<uint32_t, 33 * 4> expected;
            expected.fill(0xa7a7a7a7u);
            for (uint32_t lane = 0; lane < 32; ++lane) {
                expected[lane * 4] = (lane & 1) == iteration ? 255 : 0;
                expected[lane * 4 + 1] = (lane & 1) == iteration ? 0 : 255;
                expected[lane * 4 + 2] = 0; expected[lane * 4 + 3] = 255;
            }
            const auto result = compare(context, **output, std::as_bytes(std::span(expected)), "sample" + std::to_string(iteration));
            if (!result.passed) { return result; }
        }
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(NonuniformSampledBindingsTest);
#undef CASE_REQUIRE
} // namespace
} // namespace metallic::tests
