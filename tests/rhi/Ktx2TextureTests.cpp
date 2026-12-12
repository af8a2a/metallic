#include "TestResourceParameters.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "RHITest.h"
#include "harness/Ktx2Fixture.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Streamer/Ktx2Texture.h"
#include "Runtime/Render/Streamer/TextureStreamingResources.h"
#include "Runtime/Render/Streamer/SceneResourceManager.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "json.hpp"
#include <zstd.h>
#include <fstream>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <bit>
#include <thread>

namespace metallic::tests {
namespace {
using namespace render;
using Json = nlohmann::json;
void require(bool okay, const std::string& message)
{
    if (!okay) {
        throw std::runtime_error(message);
    }
}
void require(Result<> result, const std::string& message)
{
    require(bool(result), message + ": " + std::string(resultToString(result)));
}
void requireTextureFeedbackLayout(const TextureFeedbackResources& feedback, uint32_t textureCount)
{
    require(feedback.textureCount == textureCount && feedback.samplingMetadata && feedback.demandMip && feedback.demandHits,
        "Feedback arrays must cover every bound material texture");
    require(feedback.samplingMetadata->desc().size == uint64_t(textureCount) * sizeof(TextureSamplingMetadata) &&
        feedback.demandMip->desc().size == uint64_t(textureCount) * sizeof(uint32_t) &&
        feedback.demandHits->desc().size == uint64_t(textureCount) * sizeof(uint32_t),
        "Immutable metadata and demand arrays must have exact logical texture counts");
}
template <typename T> void put(std::vector<uint8_t>& bytes, size_t offset, T value)
{
    std::memcpy(bytes.data() + offset, &value, sizeof(T));
}
std::vector<uint8_t> constantBlock(uint32_t format)
{
    if (format == 139) {
        return {77, 77, 0, 0, 0, 0, 0, 0};
    }
    if (format == 141) {
        return {64, 64, 0, 0, 0, 0, 0, 0, 192, 192, 0, 0, 0, 0, 0, 0};
    }
    // BC7 mode 6, constant RGBA=(128,64,32,254), both endpoint p-bits zero.
    std::vector<uint8_t> block(16);
    uint32_t bit = 0;
    const auto write = [&](uint32_t value, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i, ++bit) {
            block[bit / 8] |= uint8_t(((value >> i) & 1) << (bit % 8));
        }
    };
    write(64, 7);
    for (uint32_t channel : {64u, 32u, 16u, 127u}) {
        write(channel, 7);
        write(channel, 7);
    }
    write(0, 2);
    write(0, 3);
    for (uint32_t i = 1; i < 16; ++i) {
        write(0, 4);
    }
    require(bit == 128, "BC7 fixture bit count");
    return block;
}
} // namespace

std::filesystem::path bench::makeKtx(const std::filesystem::path& directory, const std::string& name,
                                     uint32_t format, const std::string& swizzle, uint32_t width,
                                     uint32_t height, bool distinctMips)
{
    const std::array<uint8_t, 12> magic{0xab, 0x4b, 0x54, 0x58, 0x20, 0x32,
                                        0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a};
    const uint32_t mipCount = std::bit_width(std::max(width, height));
    const uint32_t dfdOffset = 80 + mipCount * 24;
    std::vector<uint8_t> data(dfdOffset + 28);
    std::copy(magic.begin(), magic.end(), data.begin());
    put(data, 12, format);
    put(data, 16, 1u);
    put(data, 20, width);
    put(data, 24, height);
    put(data, 36, 1u);
    put(data, 40, mipCount);
    put(data, 44, 2u);
    put(data, 48, dfdOffset);
    put(data, 52, 28u);
    put(data, dfdOffset, 28u);
    std::string pair = "KTXswizzle";
    pair.push_back(0);
    pair += swizzle;
    pair.push_back(0);
    const uint32_t kvOffset = uint32_t(data.size()), kvSize = 4 + ((uint32_t(pair.size()) + 3) & ~3u);
    data.resize(data.size() + kvSize);
    put(data, 56, kvOffset);
    put(data, 60, kvSize);
    put(data, kvOffset, uint32_t(pair.size()));
    std::memcpy(data.data() + kvOffset + 4, pair.data(), pair.size());
    auto block = constantBlock(format);
    for (uint32_t mip = 0; mip < mipCount; ++mip) {
        if (distinctMips) {
            require(format == 139, "Distinct mip fixture requires BC4");
            block[0] = block[1] = uint8_t(32 + 16 * mip);
        }
        const auto blocks = ((std::max(width >> mip, 1u) + 3) / 4) * ((std::max(height >> mip, 1u) + 3) / 4);
        std::vector<uint8_t> raw;
        for (uint32_t i = 0; i < blocks; ++i) {
            raw.insert(raw.end(), block.begin(), block.end());
        }
        std::vector<uint8_t> encoded(ZSTD_compressBound(raw.size()));
        const auto size = ZSTD_compress(encoded.data(), encoded.size(), raw.data(), raw.size(), 3);
        require(!ZSTD_isError(size), "Zstd fixture compression");
        encoded.resize(size);
        put(data, 80 + mip * 24, uint64_t(data.size()));
        put(data, 88 + mip * 24, uint64_t(encoded.size()));
        put(data, 96 + mip * 24, uint64_t(raw.size()));
        data.insert(data.end(), encoded.begin(), encoded.end());
    }
    const auto path = directory / name;
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()), data.size());
    file.close();
    require(bool(file), "Cannot write KTX2 fixture " + path.string());
    return path;
}

namespace {
using bench::makeKtx;

std::filesystem::path makeScene(const std::filesystem::path& directory, bool pressure = false)
{
    Json root =
        Json::parse(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
        "buffers":[{"uri":"unused-geometry.bin","byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":299}},"normalTexture":{"index":1}}]})");
    for (uint32_t i = 0; i < 300; ++i) {
        const uint32_t format = i == 0 ? 139 : (i == 1 || i == 2 ? 141 : (i == 4 ? 145 : 146));
        const std::string swizzle = i == 0 ? "111r" : (i == 1 ? "rgba" : (i == 2 ? "1rg1" : "rgba"));
        const auto path = pressure && i < 2
                              ? makeKtx(directory, std::to_string(i) + ".ktx2", format, swizzle, 1024, 1024)
                              : makeKtx(directory, std::to_string(i) + ".ktx2", format, swizzle);
        root["images"].push_back({{"uri", path.filename().string()}, {"mimeType", "image/png"}});
        root["textures"].push_back({{"source", i}});
    }
    const auto path = directory / "fixture.gltf";
    std::ofstream file(path);
    file << root;
    return path;
}

std::array<float, 12> sampleTexture(RHITestContext& context, ScenePathTraceResources& resources,
                                    uint32_t index, uint32_t mip, uint32_t flags)
{
    ShaderCompileResult shader;
    std::string log;
    require(compileSlangShaderToSpirv({.moduleName = "Features/Debug/TextureResourceProbe",
                                       .entryPointName = "main",
                                       .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); }),
            shader.diagnostics);
    const ComputeResourceBindingDesc layout[] = {
        {.binding = METALLIC_RESOURCE_MEMBER(render::TextureProbeResourceParameters, textures),
         .kind = ComputeResourceBindingKind::SampledImage,
         .descriptorCount = resources.materialTextureCount()},
        {.binding = METALLIC_RESOURCE_MEMBER(render::TextureProbeResourceParameters, output), .kind = ComputeResourceBindingKind::StorageBuffer}};
    ComputeProgram program;
    require(program.initialize(context.device,
                               {
                                   .spirv = shader.spirv,
                                   .pushConstantSize = 16,
                                   .bindings = {layout, 2},
                                   .requiresRayQuery = false,
                                   .resourceParameterSize = sizeof(render::TextureProbeResourceParameters),
                               },
                               log),
            log);
    std::unique_ptr<Buffer> output;
    require(context.device.createBuffer({.size = 48,
                                         .structureStride = 16,
                                         .usage = BufferUsageBits::Storage,
                                         .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto rhiValue) { output = std::move(rhiValue); }),
            "sample buffer");
    std::unique_ptr<CommandPool> pool;
    std::unique_ptr<CommandBuffer> commands;
    std::unique_ptr<Fence> fence;
    require(context.device.createCommandPool(context.graphicsQueue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }), "sample pool");
    require(pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }), "sample commands");
    require(context.device.createFence({}).transform([&](auto rhiValue) { fence = std::move(rhiValue); }), "sample fence");
    require(commands->begin(), "sample begin");
    const BufferBarrierDesc ready{
        .buffer = output.get(),
        .before = {},
        .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
    };
    if (auto commandResult = commands->synchronize({.buffers = {&ready, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
    const ComputeDispatchBinding bindings[] = {{
        .binding = METALLIC_RESOURCE_MEMBER(render::TextureProbeResourceParameters, textures),
        .textureViews = {resources.materialTextureViews().data(), resources.materialTextureCount()},
    },
                                               {.binding = METALLIC_RESOURCE_MEMBER(render::TextureProbeResourceParameters, output), .buffer = output.get()}};
    const uint32_t push[] = {index, mip, flags, 0};
    require(program.dispatch({
        .commandBuffer = commands.get(),
        .bindings = {bindings, 2},
        .pushData = push,
        .pushDataSize = 16,
    }),
            log);
    require(commands->end(), "sample end");
    CommandBuffer* command = commands.get();
    require(context.graphicsQueue.submit(
                {.commandBuffers = {&command, 1}, .signalFence = fence.get()}),
            "sample submit");
    require(fence->wait(), "sample wait");
    output->invalidate();
    std::array<float, 12> result;
    auto* mapped = output->map();
    require(mapped != nullptr, "sample map");
    std::memcpy(result.data(), mapped, 48);
    output->unmap();
    if ((flags & 4u) == 0u) {
        const auto source = color::toLinearRec709({result[8], result[9], result[10]});
        std::copy(source.begin(), source.end(), result.begin() + 8);
    }
    return result;
}

std::vector<TextureSamplingMetadata> readEmptyTextureMetadata(RHITestContext& context, ScenePathTraceResources& resources)
{
    std::unique_ptr<CommandPool> pool;
    std::unique_ptr<CommandBuffer> commands;
    require(context.device.createCommandPool(context.graphicsQueue).transform([&](auto value) { pool = std::move(value); }), "Empty feedback pool");
    require(pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); }), "Empty feedback commands");
    // Plain recording deliberately has no RenderFrameContext, exercising the
    // immutable fallback arrays used by diagnostic and legacy consumers.
    require(commands->begin(), "Empty feedback begin");
    TextureFeedbackResources feedback;
    bool captureDemand = true;
    require(resources.beginTextureStreaming(*commands, 1, feedback, nullptr, false, &captureDemand), "Empty feedback resources");
    requireTextureFeedbackLayout(feedback, resources.materialTextureCount());
    require(!captureDemand && feedback.samplingMetadata->desc().memoryLocation == MemoryLocation::HostUpload,
        "No-frame consumers must receive host-upload metadata with demand disabled");
    const auto* mapped = static_cast<const TextureSamplingMetadata*>(feedback.samplingMetadata->map());
    require(mapped != nullptr, "Empty metadata map");
    std::vector<TextureSamplingMetadata> metadata(mapped, mapped + feedback.textureCount);
    feedback.samplingMetadata->unmap();
    for (uint32_t slot = 0; slot < feedback.textureCount; ++slot) {
        const auto& state = metadata[slot];
        require((state.residentFirstMipAndFlags & kTextureDemandEnabled) == 0 && state.samplingFloor == 0 &&
            state.residentWidth > 0 && state.residentHeight > 0 && state.residentMipCount > 0,
            "Empty feedback slot has invalid sampling metadata or allows demand");
        require(state.residentLodTerm == makeTextureLodTerm(state.residentWidth, state.residentHeight),
            "Empty feedback resident LOD term differs");
    }
    for (const auto& [buffer, expected] : {std::pair{feedback.demandMip, UINT32_MAX}, std::pair{feedback.demandHits, 0u}}) {
        const auto* words = static_cast<const uint32_t*>(buffer->map()); require(words != nullptr, "Empty demand map");
        for (uint32_t slot = 0; slot < feedback.textureCount; ++slot) {
            require(words[slot] == expected, "Empty feedback contains uninitialized demand slots");
        }
        buffer->unmap();
    }
    require(commands->end(), "Empty feedback end");
    return metadata;
}

void requireKtxEmptyTextureMetadata(RHITestContext& context, ScenePathTraceResources& resources)
{
    const auto metadata = readEmptyTextureMetadata(context, resources);
    require(metadata.size() == 301 && metadata[0].residentWidth == 1 && metadata[0].residentHeight == 1,
        "KTX empty feedback must cover fallback plus all 300 logical slots");
    for (uint32_t image = 0; image < 300; ++image) {
        const auto& state = metadata[resources.logicalTextureIndices()[image]];
        const uint32_t first = resources.materialTextureFirstMips()[image];
        require(state.residentWidth == std::max(7u >> first, 1u) && state.residentHeight == std::max(5u >> first, 1u) &&
            state.residentMipCount == 3u - first && state.residentFirstMipAndFlags == first,
            "KTX nonzero slot has stale or default-only resident metadata");
    }
}

Json statsJson(const ScenePathTraceResources& resources)
{
    const auto s = resources.textureStats();
    const auto upload = resources.uploadStats();
    Json report{{"logicalTextures", s.logicalTextureCount},
            {"ktxImages", s.ktxImageCount},
            {"mimeMismatches", s.mimeMismatchCount},
            {"residentImagesIncludingFallback", s.residentImageCount},
            {"descriptorCount", resources.materialTextureCount()},
            {"selectedMaxDimension", s.selectedMaxDimension},
            {"maskImageCount", s.maskImageCount}, {"maskMaxDimension", s.maskMaxDimension},
            {"budgetBytes", s.budgetBytes},
            {"configuredBudgetBytes", s.configuredBudgetBytes}, {"sharedAvailableBytes", s.sharedAvailableBytes},
            {"plannedHeapOverheadBytes", s.plannedHeapOverheadBytes},
            {"plannedPayloadBytes", s.plannedPayloadBytes},
            {"plannedAllocationBytes", s.plannedAllocationBytes},
            {"residentPayloadBytes", s.residentPayloadBytes},
            {"residentAllocationBytes", s.residentAllocationBytes},
            {"peakStagingBytes", s.peakStagingBytes},
            {"uploadBatches", upload.submittedBatches},
            {"peakInFlightBatches", upload.peakInFlightBatches}};
    report["uploadProfile"] = {
        {"wallMs", upload.textureWallMs}, {"headerMs", upload.textureHeaderMs}, {"planMs", upload.texturePlanMs},
        {"buildMs", upload.textureBuildMs}, {"openMs", upload.ktx.openMs}, {"readMs", upload.ktx.readMs},
        {"decodeMs", upload.ktx.decodeMs}, {"imageCreateMs", upload.imageCreateMs}, {"stagingMs", upload.stagingMs},
        {"memcpyMs", upload.stagingCopyMs}, {"flushMs", upload.stagingFlushMs},
        {"commandSetupMs", upload.commandSetupMs}, {"recordMs", upload.recordMs},
        {"copySubmitMs", upload.copySubmitMs}, {"acquireSubmitMs", upload.acquireSubmitMs},
        {"backpressureMs", upload.backpressureMs}, {"finalWaitMs", upload.finalWaitMs},
        {"fileOpens", upload.ktx.fileOpens}, {"decodedMips", upload.ktx.decodedMips},
        {"decoderCreations", upload.ktx.decoderCreations}, {"storedBytes", upload.ktx.storedBytes},
        {"decodedBytes", upload.ktx.decodedBytes},
        {"workers", upload.prefetch.workers}, {"prefetchPeakJobs", upload.prefetch.peakJobs},
        {"prefetchByteLimit", upload.prefetch.byteLimit}, {"prefetchPeakBytes", upload.prefetch.peakBytes},
        {"decodeWaitMs", upload.decodeWaitMs},
        {"copyCompletionObservedMs", upload.copyCompletionObservedMs},
        {"acquireCompletionObservedMs", upload.acquireCompletionObservedMs},
        {"copyCompletionSamples", upload.copyCompletionSamples}, {"acquireCompletionSamples", upload.acquireCompletionSamples},
        {"completionTimingMeaning", "Host-observed latency, includes scheduling and polling; not GPU execution time"}};
    report["slowestTextures"] = Json::array();
    for (const auto& t : upload.slowestTextures) {
        report["slowestTextures"].push_back({{"path", t.path}, {"totalMs", t.totalMs},
            {"openMs", t.openMs}, {"readMs", t.readMs}, {"decodeMs", t.decodeMs},
            {"imageMs", t.imageCreateMs}, {"stagingMs", t.stagingMs}, {"copyMs", t.copyMs}, {"flushMs", t.flushMs}});
    }
    return report;
}

class KtxTextureResourcesTest final : public RHITest {
  public:
    KtxTextureResourcesTest()
    {
        type = RHITestType::Rendering;
        name = "ktx2_texture_resources";
    }
    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless, --rhi-realtime or --rhi-streamline");
        }
        const auto directory = context.outputDirectory / "ktx2";
        std::filesystem::create_directories(directory);
        const auto path = makeScene(directory);
        scene::Scene scene;
        require(scene.loadStreamMetadata(path), scene.lastLoadResult().error);
        SceneResourceManager manager;
        std::shared_ptr<SceneResourceSnapshot> first, same, lower;
        const auto features =
            SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures;
        RenderGraphProperties props{
            {"path", path.string()}, {"materialTextureMaxDimension", 512}, {"materialTextureBudgetMiB", 16}};
        std::string log;
        require(manager.acquire(context.device, context.graphicsQueue, props, &scene, features, log).transform([&](auto value) { first = std::move(value); }),
                log);
        auto& r = *first->pathTraceResources;
        requireKtxEmptyTextureMetadata(context, r);
        require(r.materialTextureCount() == 301 && r.logicalTextureIndices().size() == 300,
                "descriptor count capped or logical mapping lost");
        for (uint32_t i = 0; i < 300; ++i) {
            require(r.logicalTextureIndices()[i] == i + 1, "unstable logical mapping");
        }
        require(manager.acquire(context.device, context.graphicsQueue, props, &scene, features, log).transform([&](auto value) { same = std::move(value); }),
                log);
        require(same->pathTraceResources == first->pathTraceResources, "texture owner not shared");
        const auto near = [](float a, float b) { return std::isfinite(a) && std::abs(a - b) < 0.003f; };
        for (uint32_t mip = 0; mip < 3; ++mip) {
            auto bc4 = sampleTexture(context, r, 1, mip, 0);
            require(near(bc4[0], 1) && near(bc4[1], 1) && near(bc4[2], 1) && near(bc4[3], 77.f / 255),
                    "BC4 111r swizzle or tail upload: " + Json(bc4).dump());
            auto normal = sampleTexture(context, r, 2, mip, 2);
            const float x = 64.f / 255 * 2 - 1, y = 192.f / 255 * 2 - 1;
            require(near(normal[4], 64.f / 255) && near(normal[5], 192.f / 255) &&
                        near(normal[6], std::sqrt(1 - x * x - y * y) * 0.5f + 0.5f),
                    "BC5 normal reconstruction");
            auto mr = sampleTexture(context, r, 3, mip, 0);
            require(near(mr[0], 1) && near(mr[1], 64.f / 255) && near(mr[2], 192.f / 255) && near(mr[3], 1),
                    "BC5 1rg1 swizzle");
            auto color = sampleTexture(context, r, 300, mip, 1);
            require(near(color[0], std::pow((128.f / 255 + 0.055f) / 1.055f, 2.4f)) &&
                        near(color[8], color[0]) && near(color[3], 254.f / 255),
                    "BC7 hardware sRGB or descriptor >255");
            auto linear = sampleTexture(context, r, 5, mip, 1);
            require(near(linear[0], 128.f / 255) && near(linear[8], linear[0]),
                    "BC7 linear texture was gamma decoded");
        }
        Ktx2TextureInfo info;
        require(readKtx2TextureInfo(directory / "0.ktx2", info, log), log);
        require(info.firstMipForDimension(4) == 1 && info.tailBytes(1) == 16, "NPOT budget/mip tail");
        std::vector<uint8_t> decoded;
        require(decodeKtx2Mip(info, 2, decoded, log), log);
        require(decoded == constantBlock(139), "Zstd CPU decode differs");
        Ktx2MipReader reader;
        require(reader.open(info, log), log);
        for (uint32_t mip = 0; mip < info.levels.size(); ++mip) {
            require(reader.decode(mip, decoded, log), log);
            const auto block = constantBlock(139);
            require(decoded.size() == info.levels[mip].decodedBytes, "reader decoded length changed");
            for (size_t i = 0; i < decoded.size(); ++i) {
                require(decoded[i] == block[i % block.size()], "reader decoded bytes changed");
            }
        }
        require(!reader.decode(99, decoded, log) && decoded.empty(), "invalid mip retained stale bytes");
        reader.close();
        require(!reader.decode(0, decoded, log), "closed reader accepted decode");
        require(reader.open(info, log) && reader.decode(2, decoded, log), "reader failed to reopen");
        require(reader.stats().fileOpens == 2 && reader.stats().decoderCreations == 1,
                "reader did not reuse decoder across opens");
        reader.close();
        const auto truncatedPath = directory / "truncated.ktx2";
        std::filesystem::copy_file(info.path, truncatedPath, std::filesystem::copy_options::overwrite_existing);
        std::filesystem::resize_file(truncatedPath, std::filesystem::file_size(truncatedPath) - 1);
        auto truncatedInfo = info;
        truncatedInfo.path = truncatedPath;
        require(reader.open(truncatedInfo, log) && !reader.decode(2, decoded, log) && decoded.empty(),
                "payload truncation after header inspection accepted");
        reader.close();
        auto badInfo = info;
        badInfo.path = directory / "missing.ktx2";
        require(!reader.open(badInfo, log) && !reader.decode(0, decoded, log), "failed open reused old file");
        require(reader.open(info, log) && reader.decode(2, decoded, log), "reader did not recover from failure");
        reader.close();
        const auto damagedPath = directory / "damaged.ktx2";
        std::filesystem::copy_file(info.path, damagedPath, std::filesystem::copy_options::overwrite_existing);
        {
            std::fstream damaged(damagedPath, std::ios::binary | std::ios::in | std::ios::out);
            damaged.seekp(info.levels[2].offset);
            std::vector<char> zeros(size_t(info.levels[2].storedBytes), 0);
            damaged.write(zeros.data(), zeros.size());
        }
        auto damagedInfo = info;
        damagedInfo.path = damagedPath;
        require(reader.open(damagedInfo, log) && !reader.decode(2, decoded, log) && decoded.empty(),
                "damaged Zstd payload accepted");
        reader.close();
        require(reader.open(info, log) && reader.decode(2, decoded, log) && decoded == constantBlock(139),
                "reused decoder failed after corrupt frame");
        reader.close();
        auto rawInfo = info;
        rawInfo.path = directory / "raw-payload.bin";
        rawInfo.supercompression = 0;
        const auto rawBytes = constantBlock(139);
        rawInfo.levels = {{0, rawBytes.size(), rawBytes.size()}};
        {
            std::ofstream raw(rawInfo.path, std::ios::binary);
            raw.write(reinterpret_cast<const char*>(rawBytes.data()), rawBytes.size());
        }
        require(reader.open(rawInfo, log) && reader.decode(0, decoded, log) && decoded == rawBytes,
                "reused reader raw payload failed");
        reader.close();
        const auto loadProfile = r.uploadStats();
        require(loadProfile.ktx.fileOpens == r.textureStats().ktxImageCount && loadProfile.ktx.decoderCreations >= 1 &&
                    loadProfile.ktx.decoderCreations <= loadProfile.prefetch.workers,
                "GPU texture preparation reopened files/decoders per mip");
        for (const uint32_t workers : {1u, 2u, 4u, 8u}) {
            std::vector<Ktx2PrefetchRequest> requests;
            for (uint32_t i = 0; i < 17; ++i) { requests.push_back({info, i % 3}); }
            const uint64_t limit = Ktx2TexturePrefetch::requiredBytes(info, 0) * 2;
            Ktx2TexturePrefetch loader(std::move(requests), workers, limit);
            for (uint32_t i = 0; i < 17; ++i) {
                loader.wait();
                const auto* ready = loader.front();
                require(ready && ready->error.empty(), "parallel decode failed");
                for (uint32_t mip = i % 3; mip < info.levels.size(); ++mip) {
                    require(decodeKtx2Mip(info, mip, decoded, log) && ready->mips[mip - i % 3] == decoded,
                        "parallel decode order or bytes changed");
                }
                loader.pop();
            }
            const auto bounded = loader.stats();
            require(bounded.peakBytes <= limit && bounded.peakJobs <= workers * 2,
                "prefetch exceeded byte/job credits");
            // Destruction with completed results and blocked producers must join.
            Ktx2TexturePrefetch cancelled({{info,0},{info,0},{info,0},{info,0}}, workers,
                Ktx2TexturePrefetch::requiredBytes(info,0));
            cancelled.wait();
        }
        {
            Ktx2TexturePrefetch loader({{damagedInfo,0},{info,0}}, 2,
                Ktx2TexturePrefetch::requiredBytes(info,0) * 2);
            loader.wait();
            require(loader.front() && !loader.front()->error.empty(), "parallel corrupt frame accepted");
            loader.pop();
            loader.wait();
            require(loader.front() && loader.front()->error.empty(), "parallel decoder failed after error");
            loader.pop();
        }
        {
            ScenePathTraceResources cancelled;
            require(cancelled.beginPrepareAsync(context.device, context.graphicsQueue, props, scene, log), log);
            bool complete = false;
            scene::SceneLoadProgress progress;
            require(cancelled.pumpPrepareAsync(0.1, progress, log).transform([&](auto value) { complete = std::move(value); }), log);
            cancelled.clear();
            require(cancelled.prepare(context.device, context.graphicsQueue, props, &scene, log), log);
            require(cancelled.logicalTextureIndices().size() == r.logicalTextureIndices().size() &&
                std::equal(cancelled.logicalTextureIndices().begin(), cancelled.logicalTextureIndices().end(),
                    r.logicalTextureIndices().begin()), "cancel/restart changed logical texture mapping");
            cancelled.clear();
            Ktx2TextureInfo lateInfo;
            require(readKtx2TextureInfo(directory / "299.ktx2", lateInfo, log), log);
            require(cancelled.beginPrepareAsync(context.device, context.graphicsQueue, props, scene, log), log);
            // The bounded queue cannot have admitted image 299 before any consumption.
            {
                std::fstream damaged(lateInfo.path, std::ios::binary | std::ios::in | std::ios::out);
                damaged.seekp(lateInfo.levels.back().offset);
                damaged.put(0);
            }
            complete = false;
            Result<> outcome;
            while (outcome && !complete) {
                outcome = cancelled.pumpPrepareAsync(5, progress, log).transform([&](auto value) { complete = std::move(value); });
                std::this_thread::yield();
            }
            makeKtx(directory, "299.ktx2", 146, "rgba");
            require(!outcome && !cancelled.valid() && log.find("Zstd") != std::string::npos,
                "late prefetch failure published an incomplete texture scene");
            cancelled.clear();
            require(cancelled.prepare(context.device, context.graphicsQueue, props, &scene, log), log);
        }
        require(loadProfile.copyCompletionSamples == loadProfile.completedBatches &&
                    loadProfile.textureWallMs > 0 && !loadProfile.slowestTextures.empty(),
                "upload profile missing completed observations");
        if (context.device.capabilities().independentCopyQueue) {
            require(loadProfile.acquireCompletionSamples == loadProfile.completedBatches,
                    "upload profile lost graphics acquire observations");
        }
        {
            std::fstream corrupt(directory / "0.ktx2", std::ios::binary | std::ios::in | std::ios::out);
            corrupt.seekp(96);
            const uint64_t bad = 999;
            corrupt.write(reinterpret_cast<const char*>(&bad), 8);
        }
        require(!readKtx2TextureInfo(directory / "0.ktx2", info, log), "bad block length accepted");
        makeKtx(directory, "0.ktx2", 139, "111r");
        props["materialTextureMaxDimension"] = 1;
        lower = first;
        require(manager.acquire(context.device, context.graphicsQueue, props, &scene, features, log).transform([&](auto value) { lower = std::move(value); }),
                log);
        require(lower != first && lower->pathTraceResources->textureStats().selectedMaxDimension == 1,
                "budget settings reused stale resources");
        require(near(sampleTexture(context, *lower->pathTraceResources, 300, 0, 1)[0],
                     sampleTexture(context, r, 300, 2, 1)[0]),
                "rebased mip sampling differs");
        Json report{{"fullTail", statsJson(r)},
                    {"oneTexelTail", statsJson(*lower->pathTraceResources)},
                    {"gpuSampling", "passed"}};
        const auto pressureDirectory = directory / "budget";
        std::filesystem::create_directories(pressureDirectory);
        const auto pressurePath = makeScene(pressureDirectory, true);
        scene::Scene pressureScene;
        require(pressureScene.loadStreamMetadata(pressurePath), pressureScene.lastLoadResult().error);
        std::shared_ptr<SceneResourceSnapshot> pressure;
        require(manager.acquire(context.device, context.graphicsQueue, {{"path", pressurePath.string()},
                                 {"materialTextureMaxDimension", 1024},
                                 {"materialTextureBudgetMiB", 1}}, &pressureScene, features, log).transform([&](auto value) { pressure = std::move(value); }),
                log);
        const auto pressureStats = pressure->pathTraceResources->textureStats();
        require(pressureStats.selectedMaxDimension < 1024 &&
                    pressureStats.residentAllocationBytes <= 1024 * 1024,
                "allocation budget did not reduce mip tails");
        require(near(sampleTexture(context, *pressure->pathTraceResources, 1, 0, 0)[3], 77.f / 255),
                "budgeted BC tail upload differs");
        report["budgetPressure"] = statsJson(*pressure->pathTraceResources);
        // Same source image can be shared by opaque and MASK consumers. The
        // strongest policy must win, and policy changes must not reuse stale owners.
        Json maskDocument;
        { std::ifstream input(path); input >> maskDocument; }
        maskDocument["materials"][0]["alphaMode"] = "MASK";
        const auto maskPath = directory / "mask.gltf";
        { std::ofstream output(maskPath); output << maskDocument.dump(); }
        scene::Scene maskScene;
        require(maskScene.loadStreamMetadata(maskPath), maskScene.lastLoadResult().error);
        RenderGraphProperties maskProps{{"path", maskPath.string()}, {"materialTextureMaxDimension", 1},
            {"materialTextureMaskMaxDimension", 4}, {"materialTextureBudgetMiB", 16}};
        std::shared_ptr<SceneResourceSnapshot> mask, maskSame, unprotected;
        require(manager.acquire(context.device, context.graphicsQueue, maskProps, &maskScene, features, log).transform([&](auto value) { mask = std::move(value); }), log);
        require(manager.acquire(context.device, context.graphicsQueue, maskProps, &maskScene, features, log).transform([&](auto value) { maskSame = std::move(value); }), log);
        require(mask == maskSame, "MASK policy did not share its owner");
        requireKtxEmptyTextureMetadata(context, *mask->pathTraceResources);
        const auto& tails = mask->pathTraceResources->materialTextureFirstMips();
        require(tails[299] == 1 && tails[0] == 2, "MASK floor or ordinary tail selection failed");
        const auto protectedSample = sampleTexture(context, *mask->pathTraceResources, 300, 0, 1);
        const auto referenceSample = sampleTexture(context, r, 300, 1, 1);
        for (size_t i = 0; i < protectedSample.size(); ++i) {
            require(near(protectedSample[i], referenceSample[i]), "MASK mip rebase changed GPU sampling");
        }
        maskProps["materialTextureMaskMaxDimension"] = 0;
        require(manager.acquire(context.device, context.graphicsQueue, maskProps, &maskScene, features, log).transform([&](auto value) { unprotected = std::move(value); }), log);
        require(mask != unprotected && unprotected->pathTraceResources->materialTextureFirstMips()[299] == 2,
            "MASK floor change reused stale texture resources");
        report["maskFloor"] = statsJson(*mask->pathTraceResources);
        Json tooLarge;
        { std::ifstream input(pressurePath); input >> tooLarge; }
        for (uint32_t i = 0; i < 2; ++i) {
            tooLarge["materials"][i]["alphaMode"] = "MASK";
            tooLarge["materials"][i]["pbrMetallicRoughness"]["baseColorTexture"]["index"] = i;
        }
        const auto impossiblePath = pressureDirectory / "mask-too-large.gltf";
        { std::ofstream output(impossiblePath); output << tooLarge.dump(); }
        scene::Scene impossibleScene;
        require(impossibleScene.loadStreamMetadata(impossiblePath), impossibleScene.lastLoadResult().error);
        ScenePathTraceResources impossibleResources;
        const auto impossible = impossibleResources.prepare(context.device, context.graphicsQueue,
            {{"path", impossiblePath.string()}, {"materialTextureMaxDimension", 1},
             {"materialTextureMaskMaxDimension", 1024}, {"materialTextureBudgetMiB", 1}}, &impossibleScene, log);
        require(hasError(impossible, Error::OutOfMemory) && log.find("MASK quality floor") != std::string::npos &&
            !impossibleResources.valid(), "Insufficient budget silently reduced the MASK quality floor");
        std::ofstream(directory / "validation.json") << report.dump(2);
        return RHITestResult::pass(
            "BC4/5/7, swizzle, sRGB, NPOT/sub-block mips, Zstd, 300 logical textures and shared owners");
    }
};

class TextureFeedbackPngMetadataTest final : public RHITest {
public:
    TextureFeedbackPngMetadataTest() { type = RHITestType::Rendering; name = "texture_feedback_png_metadata"; }
    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless, --rhi-realtime or --rhi-streamline");
        }
        const auto directory = context.outputDirectory / "texture-feedback-png-metadata";
        std::filesystem::create_directories(directory);
        std::string log;
        Json document = Json::parse(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
            "nodes":[{"mesh":0}],"buffers":[{"uri":"geometry.bin","byteLength":36}],
            "bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,
            "count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}]})");
        const std::array<float,9> vertices{0,0,0, 1,0,0, 0,1,0};
        { std::ofstream file(directory / "geometry.bin", std::ios::binary);
          file.write(reinterpret_cast<const char*>(vertices.data()), sizeof(vertices)); }
        constexpr std::array dimensions{std::array{13u,7u}, std::array{1u,19u}, std::array{16u,8u}};
        for (uint32_t index = 0; index < dimensions.size(); ++index) {
            const auto width = dimensions[index][0], height = dimensions[index][1];
            std::vector<uint8_t> pixels(width * height * 4, 255);
            const auto name = "Image" + std::to_string(index) + ".png";
            require(saveRgba8Png(directory / name, pixels.data(), width, height, log), log);
            document["images"].push_back({{"uri", name}, {"mimeType", "image/png"}});
            document["textures"].push_back({{"source", index}});
            document["materials"].push_back({{"pbrMetallicRoughness", {{"baseColorTexture", {{"index", index}}}}},
                {"alphaMode", index == 1 ? "MASK" : "OPAQUE"}});
        }
        const auto path = directory / "Scene.gltf";
        { std::ofstream file(path); file << document; }
        scene::Scene scene;
        require(scene.loadStreamMetadata(path), scene.lastLoadResult().error);
        SceneResourceManager manager;
        std::shared_ptr<SceneResourceSnapshot> snapshot;
        const auto features = SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures;
        require(manager.acquire(context.device, context.graphicsQueue,
            {{"path", path.string()}, {"materialTextureMaxDimension", 512}, {"materialTextureBudgetMiB", 16}},
            &scene, features, log).transform([&](auto value) { snapshot = std::move(value); }), log);
        auto& resources = *snapshot->pathTraceResources;
        require(resources.textureStats().ktxImageCount == 0 && resources.materialTextureCount() == 4,
            "Real PNG fixture must exercise three non-KTX slots plus fallback");
        const auto metadata = readEmptyTextureMetadata(context, resources);
        for (uint32_t image = 0; image < dimensions.size(); ++image) {
            const uint32_t slot = resources.logicalTextureIndices()[image];
            const auto& state = metadata[slot];
            require(slot != 0 && state.residentWidth == dimensions[image][0] && state.residentHeight == dimensions[image][1] &&
                state.residentFirstMipAndFlags == 0,
                "Real PNG nonzero slot has invalid resident dimensions or allows demand");
            const auto sample = sampleTexture(context, resources, slot, 0, 0);
            require(std::isfinite(sample[0]) && std::isfinite(sample[1]) && std::isfinite(sample[2]) && sample[3] == 1.0f,
                "Real PNG texture did not sample normally");
        }
        // Zero authored images must still publish a valid fallback metadata slot.
        document.erase("images"); document.erase("textures");
        document["materials"] = Json::array({Json::object()});
        const auto emptyPath = directory / "Empty.gltf";
        { std::ofstream file(emptyPath); file << document; }
        scene::Scene emptyScene;
        require(emptyScene.loadStreamMetadata(emptyPath), emptyScene.lastLoadResult().error);
        std::shared_ptr<SceneResourceSnapshot> empty;
        require(manager.acquire(context.device, context.graphicsQueue, {{"path", emptyPath.string()}},
            &emptyScene, features, log).transform([&](auto value) { empty = std::move(value); }), log);
        const auto emptyMetadata = readEmptyTextureMetadata(context, *empty->pathTraceResources);
        require(emptyMetadata.size() == 1 && emptyMetadata[0].residentWidth == 1 && emptyMetadata[0].residentHeight == 1,
            "No-texture scene must retain exactly one fallback sampling entry");
        return RHITestResult::pass("Actual PNG NPOT/thin/multi-slot and MASK resources sample normally; no-frame demand is disabled, including zero-image fallback");
    }
};
METALLIC_REGISTER_RHI_TEST(TextureFeedbackPngMetadataTest);

class KtxTextureStreamingTest final : public RHITest {
public:
    KtxTextureStreamingTest() { type=RHITestType::Rendering; name="ktx2_texture_streaming"; }
    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless, --rhi-realtime or --rhi-streamline");
        }
        const auto directory = context.outputDirectory / "texture-streaming";
        std::filesystem::create_directories(directory);
        const auto path = makeScene(directory,true);
        Json sceneJson;
        { std::ifstream input(path); input >> sceneJson; }
        sceneJson["materials"][0]["alphaMode"] = "MASK";
        { std::ofstream output(path); output << sceneJson; }
        scene::Scene scene;
        require(scene.loadStreamMetadata(path),scene.lastLoadResult().error);
        ScenePathTraceResources resources;
        std::string log;
        require(resources.prepare(context.device,context.graphicsQueue,
            {{"path",path.string()},{"materialTextureMaxDimension",128},{"materialTextureMaskMaxDimension",4},
             {"materialTextureBudgetMiB",4},
             {"materialTextureRefineDimension",512},{"materialTextureColdFrames",8}},&scene,log),log);
        const auto baseline = resources.textureStats().residentAllocationBytes;
        const auto initialMips = resources.materialTextureFirstMips();
        const auto logical = std::vector<uint32_t>(resources.logicalTextureIndices().begin(),resources.logicalTextureIndices().end());
        const auto imageSlot = logical[1];
        uint32_t demandImage = 1;
        ShaderCompileResult shader;
        require(compileSlangShaderToSpirv({.moduleName="Features/Debug/TextureResidencyProbe",.entryPointName="main",
            .searchPath=PROJECT_SOURCE_DIR "/Shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); }),shader.diagnostics);
        ComputeProgram program;
        const ComputeResourceBindingDesc binding[]{
            {METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, samplingMetadata)},
            {METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandMip)},
            {METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandHits)}};
        require(program.initialize(context.device,{
            .spirv = shader.spirv,
            .pushConstantSize = 16,
            .bindings = binding,
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(render::TextureFeedbackResourceParameters),
        },log),log);
        std::unique_ptr<CommandPool> pool;
        std::unique_ptr<CommandBuffer> commands;
        QueueSubmissionTracker tracker;
        RenderFrameContext frame;
        require(context.device.createCommandPool(context.graphicsQueue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }),"stream test pool");
        require(pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }),"stream test commands");
        require(tracker.initialize(context.device,context.graphicsQueue),"stream test tracker");
        uint64_t index = 0;
        CPUProfileRecorder textureProfile;
        bool sawTextureSchedule = false;
        const auto tick = [&](bool visible, bool cancel=false, bool frozen=false) {
            require(frame.wait(),"feedback wait");
            require(pool->reset(),"feedback reset");
            require(frame.begin(index++),"feedback frame");
            require(commands->begin(frame.submissionContext()),"feedback begin");
            TextureFeedbackResources feedback;
            textureProfile.reset();
            bool captureDemand = true;
            require(resources.beginTextureStreaming(*commands,index,feedback,&textureProfile,frozen,&captureDemand),"streaming tick");
            requireTextureFeedbackLayout(feedback, resources.materialTextureCount());
            require(captureDemand == !frozen, "Feedback demand enable must follow frame capture policy");
            for (size_t section=0; section<textureProfile.sections.size(); ++section) {
                const auto& timing=textureProfile.sections[section];
                require(timing.parent==UINT32_MAX || timing.parent<section,"Invalid texture profile parent");
                require(timing.cpuOnly && timing.cpuMilliseconds>=0,"Invalid texture CPU scope");
                sawTextureSchedule |= timing.name=="Candidates and allocation queries";
            }
            require(resources.uploadMaterialTextures(*commands),"retain current texture generation");
            const ComputeDispatchBinding view[]{
                {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, samplingMetadata), .buffer = feedback.samplingMetadata},
                {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandMip), .buffer = feedback.demandMip},
                {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandHits), .buffer = feedback.demandHits}};
            const uint32_t push[]{logical[demandImage],0,visible ? 1000u : 0u,0};
            require(program.dispatch({
                .commandBuffer = commands.get(),
                .bindings = view,
                .pushData = push,
                .pushDataSize = 16,
            }),"feedback dispatch");
            require(resources.endTextureStreaming(*commands,index,&textureProfile),"feedback readback");
            require(commands->end(),"feedback end");
            if (cancel) { frame.cancel(); return; }
            auto* command = commands.get();
            require(tracker.submit({.commandBuffers = {&command, 1}},frame),"feedback submit");
        };
        tick(true,true); // An unsubmitted frame must not become a demand sample.
        struct RestorePolicy {
            Device& device; MemoryBudgetPolicy policy;
            ~RestorePolicy() { device.setMemoryBudgetPolicy(policy); }
        } restore{context.device,context.device.memoryBudget().policy};
        // Warm the reusable feedback buffers before forcing an impossible heap cap.
        for (uint32_t i=0;i<4;++i) { tick(false); }
        auto pressure = restore.policy; pressure.enabled = true; pressure.deviceLocalHeapLimitBytes = 1;
        context.device.setMemoryBudgetPolicy(pressure);
        for (uint32_t i=0;i<24;++i) { tick(true); }
        require(resources.textureStats().upgrades==0 && resources.textureStats().residentAllocationBytes==baseline,
            "Refinement ignored shared heap headroom");
        context.device.setMemoryBudgetPolicy(restore.policy);
        for (uint32_t i=0;i<300 && resources.materialTextureFirstMips()[1]!=1;++i) { tick(true); }
        require(resources.materialTextureFirstMips()[1]==1,"Visible texture did not refine from 128 to 512");
        require(resources.materialTextureFirstMips()[0]==initialMips[0],"Unseen texture refined");
        require(resources.materialTextureFirstMips()[299]==initialMips[299],"MASK floor moved");
        const auto hot = resources.textureStats();
        // A frozen raster comparison must neither consume demand nor publish a
        // replacement, even when enough frames pass to make these images cold.
        const auto frozenMips = resources.materialTextureFirstMips();
        const std::vector<uint32_t> frozenMipCopy(frozenMips.begin(),frozenMips.end());
        for (uint32_t i=0;i<120;++i) { tick(false,false,true); }
        require(frame.wait(),"frozen texture wait");
        const auto frozenStats = resources.textureStats();
        require(frozenStats.upgrades==hot.upgrades && frozenStats.downgrades==hot.downgrades &&
            frozenStats.residentAllocationBytes==hot.residentAllocationBytes &&
            std::equal(frozenMipCopy.begin(),frozenMipCopy.end(),resources.materialTextureFirstMips().begin()),
            "Frozen texture publication changed residency");
        require(hot.upgrades==2 && hot.residentAllocationBytes>baseline,"Expected two physical tail upgrades");
        require(hot.peakLiveAllocationBytes<=hot.budgetBytes,"Migration exceeded combined old/new budget");
        require(frame.wait(),"sample refined wait");
        auto sample = sampleTexture(context,resources,imageSlot,0,2);
        require(std::abs(sample[4]-64.f/255)<.003f,"Refined image lost BC5 channels");
        const auto stable = resources.textureStats();
        const auto requireStableResidency = [&] {
            const auto current = resources.textureStats();
            require(current.upgrades == stable.upgrades && current.downgrades == stable.downgrades &&
                current.streamingUploadBytes == stable.streamingUploadBytes &&
                current.lastUpload.sequence == stable.lastUpload.sequence &&
                current.residentAllocationBytes == stable.residentAllocationBytes &&
                resources.materialTextureFirstMips()[1] == 1,
                "Cold or sparsely sampled texture churned without memory pressure");
        };
        // Feedback absence is not proof that a stochastic ray consumer no longer
        // needs this image. Keep its tail across many cold windows while it fits.
        for (uint32_t i = 0; i < 128; ++i) { tick(false); requireStableResidency(); }
        for (uint32_t i = 0; i < 128; ++i) { tick(i % 32 == 0); requireStableResidency(); }
        require(frame.wait(), "stable texture wait");
        const uint64_t reserve = std::min<uint64_t>(16ull * 1024 * 1024, stable.budgetBytes / 8);
        pressure = restore.policy;
        pressure.enabled = true;
        // Admit the small base-tail replacement while keeping shared headroom
        // below the reserve. Refresh the cap as allocations retire.
        for (uint32_t i = 0; i < 120; ++i) {
            const auto memory = context.device.memoryBudget();
            require(memory.primaryDeviceLocalHeap != UINT32_MAX, "Missing local heap for texture pressure test");
            pressure.deviceLocalHeapLimitBytes = memory.heaps[memory.primaryDeviceLocalHeap].usageBytes +
                pressure.safetyBytes + memory.reservedBytes + reserve / 2;
            context.device.setMemoryBudgetPolicy(pressure);
            tick(false);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        context.device.setMemoryBudgetPolicy(restore.policy);
        for (uint32_t i = 0; i < 4; ++i) { tick(false); }
        require(frame.wait(),"cold wait");
        require(resources.materialTextureFirstMips()[1]==initialMips[1],"Cold texture did not return to base tail");
        const auto cold = resources.textureStats();
        require(cold.downgrades==1 && cold.residentAllocationBytes==baseline && cold.retiredAllocationBytes==0,
            "Cold image allocations did not return to baseline after GPU retirement");
        require(std::equal(logical.begin(),logical.end(),resources.logicalTextureIndices().begin()),"Logical texture IDs changed");
        require(cold.feedbackFrames>0 && cold.streamingUploadBytes>0,"No GPU feedback/upload telemetry");
        require(sawTextureSchedule,"Texture scheduling CPU scope missing");
        require(cold.lastUpload.sequence==cold.upgrades+cold.downgrades,"Missing independent upload samples");
        require(cold.lastUpload.requestFrame<=cold.lastUpload.submitFrame &&
            cold.lastUpload.submitFrame<=cold.lastUpload.completionFrame,"Upload frame attribution invalid");
        if (context.graphicsQueue.timestampValidBits()) {
            require(cold.lastUpload.gpuTimingAvailable && cold.lastUpload.gpuMilliseconds>=0,"Upload timestamps missing");
        }
        Json report{{"baseBytes",baseline},{"hotBytes",hot.residentAllocationBytes},{"coldBytes",cold.residentAllocationBytes},
            {"peakLiveBytes",cold.peakLiveAllocationBytes},{"budgetBytes",cold.budgetBytes},{"upgrades",cold.upgrades},
            {"downgrades",cold.downgrades},{"feedbackFrames",cold.feedbackFrames},{"maxRequestFrames",cold.maxRequestLatencyFrames}};
        require(frame.reset(), "pressure fixture frame reset");
        require(pool->reset(), "pressure fixture pool reset");
        resources.clear();
        require(resources.prepare(context.device, context.graphicsQueue,
            {{"path",path.string()}, {"materialTextureMaxDimension",128}, {"materialTextureMaskMaxDimension",4},
             {"materialTextureBudgetMiB",1}, {"materialTextureRefineDimension",512},
             {"materialTextureColdFrames",8}}, &scene, log), log);
        require(std::equal(logical.begin(), logical.end(), resources.logicalTextureIndices().begin()),
            "Reprepared fixture changed logical texture IDs");
        const auto admissionBase = resources.textureStats();
        const auto admissionBaseMips = resources.materialTextureFirstMips();
        const uint64_t steadyBudget = admissionBase.budgetBytes -
            std::min<uint64_t>(16ull * 1024 * 1024, admissionBase.budgetBytes / 8);
        std::array<uint64_t, 2> fineGrowth{};
        for (uint32_t image = 0; image < 2; ++image) {
            Ktx2TextureInfo info;
            require(readKtx2TextureInfo(directory / (std::to_string(image) + ".ktx2"), info, log), log);
            uint64_t baseBytes = 0, fineBytes = 0;
            require(context.device.textureAllocationSize(info.textureDesc(admissionBaseMips[image]))
                .transform([&](auto value) { baseBytes = value; }), "Admission base allocation");
            require(context.device.textureAllocationSize(info.textureDesc(info.firstMipForDimension(512)))
                .transform([&](auto value) { fineBytes = value; }), "Admission fine allocation");
            fineGrowth[image] = fineBytes - baseBytes;
        }
        require(admissionBase.residentAllocationBytes + fineGrowth[1] <= steadyBudget &&
            admissionBase.residentAllocationBytes + fineGrowth[0] <= steadyBudget &&
            admissionBase.residentAllocationBytes + fineGrowth[0] + fineGrowth[1] > steadyBudget,
            "Fixture must fit either hot image but not both within the steady texture budget");
        for (uint32_t attempt = 0; attempt < 300 && resources.materialTextureFirstMips()[1] != 1; ++attempt) {
            tick(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(resources.materialTextureFirstMips()[1] == 1, "First admission image did not refine");
        for (uint32_t step = 0; step < 32; ++step) { tick(false); }
        require(resources.textureStats().downgrades == 0 && resources.textureStats().residentAllocationBytes <= steadyBudget,
            "Cold image should remain cached before another admission needs its budget");
        demandImage = 0;
        for (uint32_t attempt = 0; attempt < 300 && resources.materialTextureFirstMips()[0] != 1; ++attempt) {
            require(resources.textureStats().residentAllocationBytes <= steadyBudget,
                "Admission fixture unexpectedly entered resident budget pressure");
            tick(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(resources.materialTextureFirstMips()[0] == 1 &&
            resources.materialTextureFirstMips()[1] == admissionBaseMips[1] && resources.textureStats().downgrades == 1,
            "A blocked hot upgrade must reclaim a cold image even when current residency fits the steady budget");
        const auto admitted = resources.textureStats();
        for (uint32_t step = 0; step < 96; ++step) { tick(step % 32 == 0); }
        require(frame.wait(), "admission retirement wait");
        const auto admissionStable = resources.textureStats();
        require(admissionStable.upgrades == admitted.upgrades && admissionStable.downgrades == admitted.downgrades &&
            admissionStable.streamingUploadBytes == admitted.streamingUploadBytes &&
            admissionStable.lastUpload.sequence == admitted.lastUpload.sequence && admissionStable.retiredAllocationBytes == 0,
            "Admitted sparse texture did not stabilize after cold reclamation");
        report["admission"] = {{"baseBytes",admissionBase.residentAllocationBytes}, {"steadyBudget",steadyBudget},
            {"fineGrowth",fineGrowth}, {"upgrades",admissionStable.upgrades}, {"downgrades",admissionStable.downgrades},
            {"residentBytes",admissionStable.residentAllocationBytes}};
        { std::ofstream output(directory/"residency.json"); output << report.dump(2); }
        commands.reset(); require(frame.reset(),"final frame reset");
        resources.clear();
        return RHITestResult::pass("Sparse demand converges; shared pressure and blocked hot admission reclaim cold tails, MASK/IDs stable");
    }
};
METALLIC_REGISTER_RHI_TEST(KtxTextureStreamingTest);

class KtxTextureFeedbackSubmissionContractTest final : public RHITest {
public:
    KtxTextureFeedbackSubmissionContractTest()
    {
        type = RHITestType::Rendering;
        name = "ktx2_texture_feedback_submission_contract";
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless, --rhi-realtime or --rhi-streamline");
        }
        const auto directory = context.outputDirectory / "texture-feedback-submission";
        std::filesystem::create_directories(directory);
        const auto path = makeScene(directory, true);
        scene::Scene scene;
        require(scene.loadStreamMetadata(path), scene.lastLoadResult().error);
        ScenePathTraceResources resources;
        std::string log;
        require(resources.prepare(context.device, context.graphicsQueue,
            {{"path",path.string()}, {"materialTextureMaxDimension",128}, {"materialTextureBudgetMiB",4},
              {"materialTextureRefineDimension",512},
             {"materialTextureColdFrames",120}}, &scene, log), log);
        const uint32_t slot = resources.logicalTextureIndices()[1];
        const uint32_t baseMip = resources.materialTextureFirstMips()[1];
        const uint64_t baseline = resources.textureStats().residentAllocationBytes;
        const auto initialRevisions = resources.materialTextureSnapshot()->slotPublicationRevisions;
        require(initialRevisions.size() == resources.materialTextureCount() && initialRevisions.at(slot) != 0,
            "Every published texture view needs its corresponding slot revision");
        ShaderCompileResult shader;
        require(compileSlangShaderToSpirv({.moduleName = "Features/Debug/TextureResidencyProbe", .entryPointName = "main",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, shader.diagnostics)
                .transform([&](auto value) { shader = std::move(value); }), shader.diagnostics);
        ComputeProgram program;
        const ComputeResourceBindingDesc layout[]{
            {METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, samplingMetadata)},
            {METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandMip)},
            {METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandHits)}};
        require(program.initialize(context.device, {.spirv = shader.spirv, .pushConstantSize = 16,
            .bindings = layout, .requiresRayQuery = false, .resourceParameterSize = sizeof(render::TextureFeedbackResourceParameters)}, log), log);
        std::unique_ptr<CommandPool> pool;
        std::array<std::unique_ptr<CommandBuffer>, 3> commands;
        QueueSubmissionTracker tracker;
        RenderFrameContext frame;
        require(context.device.createCommandPool(context.graphicsQueue).transform([&](auto value) { pool = std::move(value); }),
            "feedback contract pool");
        for (auto& command : commands) {
            require(pool->createCommandBuffer().transform([&](auto value) { command = std::move(value); }),
                "feedback contract command");
        }
        require(tracker.initialize(context.device, context.graphicsQueue), "feedback contract tracker");
        struct Drain {
            Queue& queue;
            RenderFrameContext& frame;
            ~Drain() { frame.cancel(); (void)queue.waitIdle(); }
        } drain{context.graphicsQueue,frame};
        uint64_t frameIndex = 0;
        {
            // Keep four recordings pending so no demand readback can retire.
            // The fifth still publishes sampling metadata, but must disable demand.
            const auto expectedMetadata = readEmptyTextureMetadata(context, resources);
            const uint64_t metadataBytes = expectedMetadata.size() * sizeof(TextureSamplingMetadata);
            std::unique_ptr<Buffer> metadataReadback;
            require(context.device.createBuffer({.size = metadataBytes * 6,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback})
                    .transform([&](auto value) { metadataReadback = std::move(value); }), "feedback metadata readback");
            std::array<RenderFrameContext, 6> pendingFrames;
            struct CancelPendingFrames {
                std::array<RenderFrameContext, 6>& frames;
                ~CancelPendingFrames() { for (auto& pending : frames) { pending.cancel(); } }
            } cancelPending{pendingFrames};
            std::array<std::unique_ptr<CommandBuffer>, 6> pendingCommands;
            for (uint32_t index = 0; index < pendingFrames.size(); ++index) {
                if (index == 5) { pendingFrames[0].cancel(); }
                require(pool->createCommandBuffer().transform([&](auto value) {
                    pendingCommands[index] = std::move(value);
                }), "feedback backlog commands");
                require(pendingFrames[index].begin(++frameIndex), "feedback backlog frame");
                require(pendingCommands[index]->begin(pendingFrames[index].submissionContext()), "feedback backlog begin");
                TextureFeedbackResources feedback;
                bool captureDemand = true;
                require(resources.beginTextureStreaming(*pendingCommands[index], frameIndex, feedback,
                    nullptr, false, &captureDemand), "feedback backlog metadata");
                requireTextureFeedbackLayout(feedback, resources.materialTextureCount());
                require(feedback.samplingMetadata != nullptr && feedback.demandMip != nullptr && feedback.demandHits != nullptr &&
                    feedback.demandMip->desc().memoryLocation == MemoryLocation::Device &&
                    feedback.demandHits->desc().memoryLocation == MemoryLocation::Device,
                    "Backpressure must preserve immutable sampling metadata");
                require(captureDemand == (index != 4),
                    "Demand capture must stop at four pending frames and resume after cancellation");
                TextureFeedbackResources repeatedFeedback;
                bool repeatedCapture = !captureDemand;
                require(resources.beginTextureStreaming(*pendingCommands[index], frameIndex, repeatedFeedback,
                    nullptr, false, &repeatedCapture), "feedback backlog repeated consumer");
                require(repeatedFeedback.samplingMetadata == feedback.samplingMetadata && repeatedFeedback.demandMip == feedback.demandMip &&
                    repeatedFeedback.demandHits == feedback.demandHits && repeatedFeedback.textureCount == feedback.textureCount && repeatedCapture == captureDemand,
                    "Repeated consumers must preserve disabled and enabled capture decisions");
                const BufferBarrierDesc copyReady{.buffer = feedback.samplingMetadata,
                    .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::TransferWrite},
                    .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                require(pendingCommands[index]->synchronize({.buffers = {&copyReady, 1}}), "feedback metadata copy ready");
                const auto source = feedback.samplingMetadata->slice({0, metadataBytes});
                const auto destination = metadataReadback->slice({index * metadataBytes, metadataBytes});
                require(bool(source) && bool(destination), "feedback metadata readback slices");
                require(pendingCommands[index]->copyBuffer(*source, *destination), "feedback metadata copy");
                require(pendingCommands[index]->end(), "feedback backlog end");
            }
            // Submit only after the backlog and cancellation decisions are fixed.
            for (uint32_t index = 1; index < pendingFrames.size(); ++index) {
                CommandBuffer* command = pendingCommands[index].get();
                require(tracker.submit({.commandBuffers = {&command, 1}}, pendingFrames[index]), "feedback metadata submit");
            }
            for (uint32_t index = 1; index < pendingFrames.size(); ++index) {
                require(pendingFrames[index].wait(), "feedback metadata completion");
            }
            metadataReadback->invalidate();
            const auto* uploaded = static_cast<const TextureSamplingMetadata*>(metadataReadback->map());
            require(uploaded != nullptr, "feedback metadata map");
            for (uint32_t index = 1; index < pendingFrames.size(); ++index) {
                for (size_t texture = 0; texture < expectedMetadata.size(); ++texture) {
                    auto expected = expectedMetadata[texture];
                    if (texture != 0 && index != 4) { expected.residentFirstMipAndFlags |= kTextureDemandEnabled; }
                    const auto& actual = uploaded[index * expectedMetadata.size() + texture];
                    require(std::memcmp(&actual, &expected, sizeof(expected)) == 0,
                        "Uploaded metadata must preserve every slot and the frame's enabled/disabled demand flag");
                }
            }
            metadataReadback->unmap();
        }
        const auto dispatch = [&](CommandBuffer& command, const TextureFeedbackResources& feedback, uint32_t mip, uint32_t samples) {
            const ComputeDispatchBinding binding[]{
                {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, samplingMetadata), .buffer = feedback.samplingMetadata},
                {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandMip), .buffer = feedback.demandMip},
                {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandHits), .buffer = feedback.demandHits}};
            const uint32_t push[]{slot,mip,samples,0};
            require(program.dispatch({.commandBuffer = &command, .bindings = binding,
                .pushData = push, .pushDataSize = sizeof(push)}), "feedback contract demand");
        };
        const auto tick = [&](bool fineDemand, bool cancelReadback = false) {
            require(frame.wait(), "feedback contract wait");
            require(pool->reset(), "feedback contract reset");
            require(frame.begin(++frameIndex), "feedback contract frame");
            require(commands[0]->begin(frame.submissionContext()), "feedback first consumer begin");
            TextureFeedbackResources first;
            bool firstCaptureDemand = false;
            require(resources.beginTextureStreaming(*commands[0], frameIndex, first, nullptr, false, &firstCaptureDemand),
                "feedback first consumer metadata");
            requireTextureFeedbackLayout(first, resources.materialTextureCount());
            require(firstCaptureDemand, "Available demand collection must be reported to consumers");
            require(first.samplingMetadata != nullptr && first.demandMip != nullptr && first.demandHits != nullptr &&
                first.demandMip->desc().memoryLocation == MemoryLocation::Device && first.demandHits->desc().memoryLocation == MemoryLocation::Device,
                "Texture feedback atomics must target a Device buffer");
            const uint64_t consumedAtBegin = resources.textureStats().feedbackFrames;
            require(resources.uploadMaterialTextures(*commands[0]), "feedback retain generation");
            // The accepted prefix can write fine demand even if its readback tail
            // is cancelled. Frame completion alone must not publish that sample.
            dispatch(*commands[0], first, cancelReadback ? 0u : baseMip, 1000);
            require(commands[0]->end(), "feedback first consumer end");
            require(commands[1]->begin(frame.submissionContext()), "feedback second consumer begin");
            TextureFeedbackResources second;
            bool secondCaptureDemand = false;
            require(resources.beginTextureStreaming(*commands[1], frameIndex, second, nullptr, false, &secondCaptureDemand),
                "feedback second consumer metadata");
            require(second.samplingMetadata == first.samplingMetadata && second.demandMip == first.demandMip && second.demandHits == first.demandHits && second.textureCount == first.textureCount, "Consumers in one frame must share accumulated texture feedback");
            require(secondCaptureDemand == firstCaptureDemand, "Consumers in one frame must share the capture decision");
            dispatch(*commands[1], second, 0, fineDemand ? 1000u : 0u);
            require(commands[1]->end(), "feedback second consumer end");
            require(commands[2]->begin(frame.submissionContext()), "feedback readback tail begin");
            require(resources.endTextureStreaming(*commands[2], frameIndex), "feedback graph-end readback");
            require(commands[2]->end(), "feedback readback tail end");
            if (cancelReadback) {
                CommandBuffer* prefix = commands[0].get();
                require(tracker.submitSegment({.commandBuffers = {&prefix,1}}, frame)
                    .transform([](auto) {}), "feedback accepted prefix");
                frame.cancel();
                require(frame.completion().isSubmitted() && !frame.completion().isCancelled(),
                    "Accepted prefix must preserve submitted aggregate completion");
                require(frame.wait(), "feedback cancelled-tail prefix completion");
            } else {
                const std::array<CommandBuffer*, 3> buffers{commands[0].get(),commands[1].get(),commands[2].get()};
                require(tracker.submit({.commandBuffers = buffers}, frame), "feedback all consumers and readback submit");
            }
            return consumedAtBegin;
        };
        tick(false, true);
        require(tick(false) == 0, "Cancelled readback was consumed because the prefix completed");
        for (uint32_t step = 0; step < 24; ++step) {
            tick(false);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(resources.textureStats().upgrades == 0 &&
            resources.textureStats().residentAllocationBytes == baseline &&
            resources.materialTextureFirstMips()[1] == baseMip,
            "Cancelled readback triggered texture refinement");
        // Only the second consumer requests fine mips. Copying after the first
        // consumer or reinitializing for the second would lose this requirement.
        for (uint32_t attempt = 0; attempt < 300 && resources.materialTextureFirstMips()[1] != 1; ++attempt) {
            tick(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(frame.wait(), "feedback shared-demand completion");
        require(resources.materialTextureFirstMips()[1] == 1 && resources.textureStats().upgrades == 2,
            "Graph-end readback lost the second consumer's fine mip demand");
        const auto& published = resources.materialTextureSnapshot()->slotPublicationRevisions;
        for (size_t index = 0; index < initialRevisions.size(); ++index) {
            require((published.at(index) != initialRevisions[index]) == (index == slot),
                "A mip migration must change only its shadow texture slot revision");
        }
        for (auto& command : commands) { command.reset(); }
        require(frame.reset(), "feedback contract final reset");
        resources.clear();
        return RHITestResult::pass("Cancelled readback tail is ignored after an accepted prefix; independent consumers accumulate before graph-end copy");
    }
};
METALLIC_REGISTER_RHI_TEST(KtxTextureFeedbackSubmissionContractTest);

class KtxTextureStreamingSamplingStabilityTest final : public RHITest {
public:
    KtxTextureStreamingSamplingStabilityTest() { type = RHITestType::Rendering; name = "ktx2_texture_streaming_sampling_stability"; }
    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless, --rhi-realtime or --rhi-streamline");
        }
        const auto directory = context.outputDirectory / "texture-sampling-stability";
        std::filesystem::create_directories(directory);
        makeKtx(directory, "mips.ktx2", 139, "rgba", 1024, 1024, true);
        const auto document = Json::parse(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
            "nodes":[{"mesh":0}],"buffers":[{"uri":"unused.bin","byteLength":36}],
            "bufferViews":[{"buffer":0,"byteLength":36}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
            "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
            "images":[{"uri":"mips.ktx2","mimeType":"image/ktx2"}],"textures":[{"source":0}]})");
        const auto path = directory / "scene.gltf";
        { std::ofstream output(path); output << document; }
        scene::Scene scene;
        require(scene.loadStreamMetadata(path), scene.lastLoadResult().error);
        ScenePathTraceResources resources;
        std::string log;
        require(resources.prepare(context.device, context.graphicsQueue,
            {{"path",path.string()}, {"materialTextureMaxDimension",128}, {"materialTextureBudgetMiB",4},
              {"materialTextureRefineDimension",512},
             {"materialTextureColdFrames",16}}, &scene, log), log);
        const auto baseline = resources.textureStats().residentAllocationBytes;
        const uint32_t imageSlot = resources.logicalTextureIndices()[0];
        require(resources.materialTextureFirstMips()[0] == 3, "Unexpected initial mip tail");
        ShaderCompileResult shader;
        require(compileSlangShaderToSpirv({.moduleName = "TextureStreamingProbe", .entryPointName = "main",
            .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics)
                .transform([&](auto value) { shader = std::move(value); }), shader.diagnostics);
        const ComputeResourceBindingDesc layout[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, textures), .kind = ComputeResourceBindingKind::SampledImage, .descriptorCount = resources.materialTextureCount()},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, samplingMetadata)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, demandMip)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, demandHits)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, output)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, sampler), .kind = ComputeResourceBindingKind::Sampler}};
        ComputeProgram program;
        require(program.initialize(context.device, {.spirv = shader.spirv, .pushConstantSize = 16,
            .bindings = layout, .requiresRayQuery = false, .resourceParameterSize = sizeof(metallic::tests::TextureStreamingProbeResources)}, log), log);
        const SamplerDesc sampler{.mipFilter = SamplerFilter::Linear,
            .addressU = SamplerAddressMode::Repeat, .addressV = SamplerAddressMode::Repeat};
        std::unique_ptr<Buffer> output;
        require(context.device.createBuffer({.size = 32, .structureStride = 16,
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback})
                .transform([&](auto value) { output = std::move(value); }), "stability readback");
        std::unique_ptr<CommandPool> pool;
        std::unique_ptr<CommandBuffer> commands;
        QueueSubmissionTracker tracker;
        RenderFrameContext frame;
        require(context.device.createCommandPool(context.graphicsQueue).transform([&](auto value) { pool = std::move(value); }), "stability pool");
        require(pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); }), "stability commands");
        require(tracker.initialize(context.device, context.graphicsQueue), "stability tracker");
        uint64_t frameIndex = 0;
        Json samples = Json::array();
        struct SampleReport {
            const std::filesystem::path& directory;
            const Json& samples;
            ~SampleReport() { std::ofstream(directory / "samples.json") << samples.dump(2); }
        } report{directory, samples};
        const auto tick = [&](bool visible, bool frozen = false) {
            require(frame.wait(), "stability feedback wait");
            require(pool->reset(), "stability pool reset");
            require(frame.begin(frameIndex++), "stability frame");
            require(commands->begin(frame.submissionContext()), "stability begin");
            TextureFeedbackResources feedback;
            require(resources.beginTextureStreaming(*commands, frameIndex, feedback, nullptr, frozen), "stability stream tick");
            requireTextureFeedbackLayout(feedback, resources.materialTextureCount());
            require(resources.uploadMaterialTextures(*commands), "retain stability texture generation");
            const BufferBarrierDesc ready{.buffer = output.get(), .before = {},
                .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite}};
            require(commands->synchronize({.buffers = {&ready, 1}}), "stability output ready");
            const ComputeDispatchBinding bindings[] = {
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, textures), .sampledImages = resources.materialTextureSnapshot()},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, samplingMetadata), .buffer = feedback.samplingMetadata},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, demandMip), .buffer = feedback.demandMip},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, demandHits), .buffer = feedback.demandHits}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, output), .buffer = output.get()},
                {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::TextureStreamingProbeResources, sampler), .sampler = &sampler}};
            struct Push { uint32_t slot, visible; float nearSourceLod, farSourceLod; };
            const Push push{imageSlot, visible ? 1u : 0u, .25f, 5.25f};
            require(program.dispatch({.commandBuffer = commands.get(), .bindings = bindings,
                .pushData = &push, .pushDataSize = sizeof(push)}), "stability probe dispatch");
            require(resources.endTextureStreaming(*commands, frameIndex), "stability feedback readback");
            require(commands->end(), "stability end");
            auto* command = commands.get();
            require(tracker.submit({.commandBuffers = {&command, 1}}, frame), "stability submit");
            require(frame.wait(), "stability GPU completion");
            output->invalidate();
            auto* mapped = output->map(); require(mapped != nullptr, "stability map");
            std::array<float, 8> value;
            std::memcpy(value.data(), mapped, sizeof(value)); output->unmap();
            for (float component : value) { require(std::isfinite(component), "Non-finite texture transition sample"); }
            require(std::abs(value[1] - 116.f / 255) < .003f,
                "Fixed coarse source footprint changed across a rebased resident tail: " + Json(value).dump());
            const auto stats = resources.textureStats();
            require(stats.peakLiveAllocationBytes <= stats.budgetBytes, "Transition exceeded the combined old/new budget");
            samples.push_back({{"frame",frameIndex}, {"frozen",frozen}, {"visible",visible}, {"gpu",value},
                {"firstMip",resources.materialTextureFirstMips()[0]}, {"upgrades",stats.upgrades}});
            return value;
        };
        auto previous = tick(false);
        require(std::abs(previous[0] - 80.f / 255) < .003f, "Initial fixed footprint did not sample the coarse tail");
        bool published = false;
        for (uint32_t attempt = 0; attempt < 300; ++attempt) {
            auto current = tick(true);
            if (resources.materialTextureFirstMips()[0] < 3) {
                require(std::abs(current[0] - previous[0]) < .003f,
                    "First texture publication visibly jumped to the new top mip");
                require(current[2] > .5f && current[4] == 0.f && current[5] > 0.f,
                    "Sampling transition suppressed finer source-mip demand");
                previous = current; published = true; break;
            }
            previous = current;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(published, "Texture never published an upgraded mip tail");
        const auto beforeFreeze = tick(false, true);
        const auto frozenMip = resources.materialTextureFirstMips()[0];
        for (uint32_t step = 0; step < 3; ++step) {
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            const auto frozen = tick(false, true);
            require(std::abs(frozen[0] - beforeFreeze[0]) < .0001f &&
                resources.materialTextureFirstMips()[0] == frozenMip,
                "Frozen publication advanced the GPU sampling transition");
        }
        previous = tick(true);
        require(std::abs(previous[0] - beforeFreeze[0]) < .003f, "Resume applied frozen wall time to mip refinement");
        uint32_t intermediateSamples = 0;
        for (uint32_t step = 0; step < 24; ++step) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const auto current = tick(true);
            require(current[0] <= previous[0] + .003f, "Stationary refinement moved back toward a coarser source mip");
            if (current[0] > 49.f / 255 && current[0] < 79.f / 255) { ++intermediateSamples; }
            require(current[4] == 0.f && current[5] > 0.f, "Transition reduced source-footprint residency demand");
            previous = current;
        }
        require(resources.materialTextureFirstMips()[0] == 1 && resources.textureStats().upgrades == 2 &&
            std::abs(previous[0] - 48.f / 255) < .003f && intermediateSamples >= 2,
            "Refinement did not converge through intermediate GPU samples to the 512 tail");
        const auto stable = resources.textureStats();
        for (uint32_t step = 0; step < 120; ++step) { (void)tick(false); }
        require(resources.materialTextureFirstMips()[0] == 1 && resources.textureStats().upgrades == stable.upgrades &&
            resources.textureStats().downgrades == stable.downgrades &&
            resources.textureStats().streamingUploadBytes == stable.streamingUploadBytes &&
            resources.textureStats().lastUpload.sequence == stable.lastUpload.sequence,
            "Unpressured sampling transition discarded a cold resident tail");
        struct RestorePolicy {
            Device& device; MemoryBudgetPolicy policy;
            ~RestorePolicy() { device.setMemoryBudgetPolicy(policy); }
        } restore{context.device,context.device.memoryBudget().policy};
        auto pressure = restore.policy;
        pressure.enabled = true;
        const uint64_t reserve = std::min<uint64_t>(16ull * 1024 * 1024, stable.budgetBytes / 8);
        for (uint32_t step = 0; step < 120; ++step) {
            const auto memory = context.device.memoryBudget();
            require(memory.primaryDeviceLocalHeap != UINT32_MAX, "Missing local heap for sampling pressure test");
            pressure.deviceLocalHeapLimitBytes = memory.heaps[memory.primaryDeviceLocalHeap].usageBytes +
                pressure.safetyBytes + memory.reservedBytes + reserve / 2;
            context.device.setMemoryBudgetPolicy(pressure);
            (void)tick(false);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        context.device.setMemoryBudgetPolicy(restore.policy);
        for (uint32_t step = 0; step < 4; ++step) { (void)tick(false); }
        require(resources.materialTextureFirstMips()[0] == 3 && resources.textureStats().downgrades == 1 &&
            resources.textureStats().residentAllocationBytes == baseline && resources.textureStats().retiredAllocationBytes == 0,
            "Sampling transition prevented cold physical retirement");
        commands.reset(); require(frame.reset(), "stability final frame reset");
        resources.clear();
        return RHITestResult::pass("Distinct BC4 mips: fixed-footprint continuity, gradual GPU refinement, uncapped demand, freeze/resume and cold retirement");
    }
};
METALLIC_REGISTER_RHI_TEST(KtxTextureStreamingSamplingStabilityTest);

class ZorahTextureResourcesTest final : public RHITest {
  public:
    ZorahTextureResourcesTest()
    {
        type = RHITestType::Rendering;
        name = "zorah_texture_resources";
    }
    RHITestResult run(RHITestContext& context) override
    {
        if (!std::getenv("METALLIC_ZORAH_Z3_FULL")) {
            return RHITestResult::skip("Set METALLIC_ZORAH_Z3_FULL for Full texture-only upload");
        }
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless, --rhi-realtime or --rhi-streamline");
        }
        const std::filesystem::path path =
            PROJECT_SOURCE_DIR "/Asset/ZorahFull/zorah_textured_public.v1.gltf";
        scene::Scene scene;
        require(scene.loadStreamMetadata(path), scene.lastLoadResult().error);
        ScenePathTraceResources resources;
        const auto initialBudget = context.device.memoryBudget();
        struct RestorePolicy {
            Device& device;
            MemoryBudgetPolicy policy;
            ~RestorePolicy() { device.setMemoryBudgetPolicy(policy); }
        } restore{context.device, initialBudget.policy};
        MemoryBudgetReservation futureResources;
        if (const char* testLimit = std::getenv("METALLIC_TEST_TEXTURE_SHARED_MIB")) {
            auto policy = initialBudget.policy;
            policy.enabled = true;
            policy.safetyBytes = 64ull * 1024 * 1024;
            const auto heap = initialBudget.primaryDeviceLocalHeap;
            require(heap != UINT32_MAX, "No device-local heap for budget test");
            policy.deviceLocalHeapLimitBytes = initialBudget.heaps[heap].usageBytes +
                uint64_t(std::max(1, std::atoi(testLimit))) * 1024 * 1024 + policy.safetyBytes;
            context.device.setMemoryBudgetPolicy(policy);
            require(context.device.reserveMemoryBudget(128ull * 1024 * 1024).transform([&](auto rhiValue) { futureResources = std::move(rhiValue); }), "Cannot reserve future feature budget");
        }
        const bool firstFrame = std::getenv("METALLIC_TEST_FIRST_FRAME_TEXTURES") != nullptr;
        RenderGraphProperties textureProps{{"path", path.string()}, {"materialTextureMaxDimension", 512},
            {"materialTextureBudgetMiB", 2048}};
        if (firstFrame) {
            Json graph;
            std::ifstream input(PROJECT_SOURCE_DIR "/Pipelines/Samples/gpu_driven_zorah_full.metallic_graph.json");
            input >> graph;
            textureProps = graph["nodes"][0]["properties"];
            for (const auto& node : graph["nodes"]) {
                if (node["name"] != "Deferred" && node["name"] != "Shadows") { continue; }
                for (const char* key : {"materialTextureMaxDimension", "materialTextureMaskMaxDimension", "materialTextureBudgetMiB"}) {
                    require(node["properties"][key] == textureProps[key], "Full passes disagree on texture residency");
                }
            }
        }
        textureProps["materialTextureLoadWorkers"] = std::getenv("METALLIC_KTX_LOAD_WORKERS")
            ? std::atoi(std::getenv("METALLIC_KTX_LOAD_WORKERS")) : 4;
        std::string log;
        require(resources.prepare(context.device, context.graphicsQueue, textureProps, &scene, log), log);
        const auto stats = resources.textureStats();
        require(stats.logicalTextureCount == 4418 && stats.ktxImageCount == 4418 &&
                    resources.materialTextureCount() == 4419,
                "Full texture references missing");
        require(resources.uploadStats().ktx.fileOpens == 4418 &&

                    resources.uploadStats().ktx.decoderCreations >= 1 &&
                    resources.uploadStats().ktx.decoderCreations <= resources.uploadStats().prefetch.workers &&
                    resources.uploadStats().ktx.decodedBytes + 4 == stats.residentPayloadBytes,
                "Full mip reader reuse/count/payload mismatch");
        require(resources.uploadStats().prefetch.peakBytes <= resources.uploadStats().prefetch.byteLimit &&
                resources.uploadStats().prefetch.peakJobs <= resources.uploadStats().prefetch.workers * 2,
                "Full prefetch exceeded bounds");
        std::vector<bool> masked(scene.images().size());
        for (const auto& material : scene.materials()) {
            const auto t = material.baseColorTexture.textureIndex;
            if (material.alphaMode == "MASK" && t >= 0) { masked[scene.textures()[t].imageIndex] = true; }
        }
        uint64_t expectedMips = 0;
        for (size_t i = 0; i < scene.images().size(); ++i) {
            Ktx2TextureInfo info;
            require(readKtx2TextureInfo(path.parent_path() / scene.images()[i].uri, info, log), log);
            const uint32_t cap = firstFrame && masked[i] ? std::max(512u, stats.selectedMaxDimension) : stats.selectedMaxDimension;
            const auto first = info.firstMipForDimension(cap);
            require(resources.materialTextureFirstMips()[i] == first, "Full per-image tail policy differs");
            expectedMips += info.levels.size() - first;
        }
        require(resources.uploadStats().ktx.decodedMips == expectedMips, "Full selected mip count differs");
        if (firstFrame) {
            require(stats.maskImageCount == 110 && stats.maskMaxDimension == 512 && stats.selectedMaxDimension <= 256,
                "Full first-frame MASK floor or ordinary cap differs");
        }
        require((firstFrame || stats.selectedMaxDimension == 512 || std::getenv("METALLIC_TEST_TEXTURE_SHARED_MIB")) &&
                    stats.residentAllocationBytes <= stats.budgetBytes,
                "Full 512 mip budget mismatch");
        if (std::getenv("METALLIC_TEST_TEXTURE_SHARED_MIB")) {
            require(stats.selectedMaxDimension < 512 && (firstFrame || stats.budgetBytes < stats.configuredBudgetBytes),
                "Shared budget did not reduce Full texture residency");
        }
        require(resources.uploadStats().submittedBatches == resources.uploadStats().completedBatches,
                "texture publication precedes completion");
        if (context.device.capabilities().independentCopyQueue) {
            require(resources.uploadStats().acquireCompletionSamples == resources.uploadStats().completedBatches,
                    "Full upload profile lost acquire observations");
        }
        for (auto index : resources.logicalTextureIndices()) {
            require(index > 0 && index < resources.materialTextureCount(), "invalid Full logical descriptor");
        }
        const auto pixel = sampleTexture(context, resources, 4418, 0, 0);
        for (float channel : pixel) {
            require(std::isfinite(channel), "invalid last Full descriptor sample");
        }
        auto report = statsJson(resources);
        const auto memory = context.device.memoryBudget();
        if (memory.primaryDeviceLocalHeap != UINT32_MAX) {
            const auto& heap = memory.heaps[memory.primaryDeviceLocalHeap];
            report["localHeap"] = {{"usageBytes", heap.usageBytes}, {"budgetBytes", heap.budgetBytes},
                {"blockBytes", heap.blockBytes}, {"allocationBytes", heap.allocationBytes},
                {"blockCount", heap.blockCount}, {"allocationCount", heap.allocationCount},
                {"reservedBytes", memory.reservedBytes}, {"safetyBytes", memory.policy.safetyBytes},
                {"availableBytes", memory.availableBytes},
                {"uploadLocalBytes", memory.domains[size_t(MemoryBudgetDomain::Upload)].deviceLocalBytes}};
        }
        report["geometryPayloadRead"] = false;
        report["allMipTailsUploaded"] = true;
        report["lastDescriptorSample"] = pixel;
        std::filesystem::create_directories(context.outputDirectory);
        std::ofstream output(context.outputDirectory / "zorah-textures.json");
        output << report.dump(2);
        require(bool(output), "Failed to write Full texture upload evidence");
        return RHITestResult::pass(
            "Full 4418 KTX2 tails uploaded under 2 GiB allocation budget; no geometry cook/render");
    }
};
class BCTextureUploadTest final : public RHITest {
  public:
    BCTextureUploadTest()
    {
        type = RHITestType::Command;
        name = "bc_texture_padded_upload";
    }
    RHITestResult run(RHITestContext& context) override
    {
        for (const auto format : {Format::BC4Unorm, Format::BC5Unorm, Format::BC7sRGB}) {
            for (const uint32_t width : {7u, 1u}) {
                const uint32_t height = width == 7 ? 5 : 1;
                const uint32_t rowBytes = ((width + 3) / 4) * compressedBlockBytes(format);
                const uint32_t rows = (height + 3) / 4;
                std::vector<uint8_t> source(64 * rows), expected(rowBytes * rows);
                for (uint32_t y = 0; y < rows; ++y) {
                    for (uint32_t x = 0; x < rowBytes; ++x) {
                        source[y * 64 + x] = expected[y * rowBytes + x] = uint8_t(x + y * 37);
                    }
                }
                std::unique_ptr<Streamer> streamer;
                require(createStreamer(context.device, {.constantBufferSize = 4096, .dynamicBufferSizePerFrame = 1024}).transform([&](auto rhiValue) { streamer = std::move(rhiValue); }),
                        "BC streamer");
                std::unique_ptr<Texture> texture;
                require(context.device.createTexture({.usage = TextureUsageBits::TransferDestination |
                                                               TextureUsageBits::TransferSource,
                                                      .format = format,
                                                      .width = width,
                                                      .height = height}).transform([&](auto rhiValue) { texture = std::move(rhiValue); }),
                        "BC texture");
                if (width == 7) {
                    require(!streamer
                                 ->streamTextureData({.data = source.data(),
                                                      .dstTexture = texture.get(),
                                                      .dstOffsetX = 1,
                                                      .width = 4,
                                                      .height = 4})
                                 .valid(),
                            "unaligned BC offset accepted");
                    require(!streamer
                                 ->streamTextureData({.data = source.data(),
                                                      .dstTexture = texture.get(),
                                                      .width = 3,
                                                      .height = 4})
                                 .valid(),
                            "partial non-edge BC block accepted");
                }
                require(streamer
                            ->streamTextureData({.data = source.data(),
                                                 .dataRowPitch = 64,
                                                 .dataSlicePitch = 64 * rows,
                                                 .dstTexture = texture.get(),
                                                 .width = width,
                                                 .height = height})
                            .valid(),
                        "padded BC upload rejected");
                std::unique_ptr<Buffer> readback;
                require(context.device.createBuffer({.size = expected.size(),
                                                     .usage = BufferUsageBits::TransferDestination,
                                                     .memoryLocation = MemoryLocation::HostReadback}).transform([&](auto rhiValue) { readback = std::move(rhiValue); }),
                        "BC readback");
                std::unique_ptr<CommandPool> pool;
                std::unique_ptr<CommandBuffer> commands;
                std::unique_ptr<Fence> fence;
                require(context.device.createCommandPool(context.graphicsQueue).transform([&](auto rhiValue) { pool = std::move(rhiValue); }), "BC pool");
                require(pool->createCommandBuffer().transform([&](auto rhiValue) { commands = std::move(rhiValue); }), "BC commands");
                require(context.device.createFence({}).transform([&](auto rhiValue) { fence = std::move(rhiValue); }), "BC fence");
                require(commands->begin(), "BC begin");
                TextureBarrierDesc barrier{
                    .texture = texture.get(),
                    .oldLayout = render::TextureLayout::Undefined,
                    .newLayout = TextureLayout::TransferDestination,
                    .before = {},
                    .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                };
                if (auto commandResult = commands->synchronize({.textures = {&barrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
                if (auto commandResult = streamer->copyStreamedData(*commands); !commandResult) { return RHITestResult::fail(std::string("copyStreamedData failed: ") + render::resultToString(commandResult)); }
                barrier.oldLayout = TextureLayout::TransferDestination; barrier.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite};
                barrier.newLayout = TextureLayout::TransferSource; barrier.after = {PipelineStageBits::Transfer, AccessBits::TransferRead};
                if (auto commandResult = commands->synchronize({.textures = {&barrier, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
                if (auto commandResult = (readback.get())->slice().and_then([&](const auto& bufferSlice) { return commands->copyTextureToBuffer({.texture = texture.get(), .buffer = bufferSlice, .width = width, .height = height}); }); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }
                require(commands->end(), "BC end");
                CommandBuffer* command = commands.get();
                require(
                    context.graphicsQueue.submit(
                        {.commandBuffers = {&command, 1}, .signalFence = fence.get()}),
                    "BC submit");
                require(fence->wait(), "BC wait");
                readback->invalidate();
                const auto* actual = readback->map();
                require(actual && std::memcmp(actual, expected.data(), expected.size()) == 0,
                        "BC block readback differs");
                readback->unmap();
                streamer->endFrame();
            }
        }
        return RHITestResult::pass("BC4/5/7 padded block rows, NPOT and one-texel tails round trip");
    }
};
METALLIC_REGISTER_RHI_TEST(BCTextureUploadTest);
METALLIC_REGISTER_RHI_TEST(KtxTextureResourcesTest);
METALLIC_REGISTER_RHI_TEST(ZorahTextureResourcesTest);
} // namespace
} // namespace metallic::tests
