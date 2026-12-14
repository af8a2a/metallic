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
            {"uploadRegions", upload.submittedRegions},
            {"textureCopyCommands", upload.textureCopyCommands},
            {"textureCopyRegions", upload.textureCopyRegions},
            {"barrierCommands", upload.barrierCommands},
            {"createdBatchSlots", upload.createdBatchSlots},
            {"reusedBatches", upload.reusedBatches},
            {"configuredBatchRegionLimit", upload.configuredBatchRegionLimit},
            {"configuredBatchByteLimit", upload.configuredBatchByteLimit},
            {"mergedMipCopies", upload.mergedMipCopies},
            {"peakInFlightBatches", upload.peakInFlightBatches}};
    report["uploadProfile"] = {
        {"wallMs", upload.textureWallMs},
        {"firstBatchSubmitToReadyMs", upload.firstBatchSubmitToReadyMs},
        {"maxPumpStepMs", upload.maxPumpStepMs},
        {"headerMs", upload.textureHeaderMs}, {"planMs", upload.texturePlanMs},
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
        {"copyCompletionP50Ms", upload.copyCompletionP50Ms},
        {"copyCompletionP95Ms", upload.copyCompletionP95Ms},
        {"copyCompletionMaxMs", upload.maxCopyCompletionObservedMs},
        {"acquireCompletionObservedMs", upload.acquireCompletionObservedMs},
        {"acquireCompletionP50Ms", upload.acquireCompletionP50Ms},
        {"acquireCompletionP95Ms", upload.acquireCompletionP95Ms},
        {"acquireCompletionMaxMs", upload.maxAcquireCompletionObservedMs},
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
        if (const char* regionsEnv = std::getenv("METALLIC_KTX_UPLOAD_BATCH_REGIONS"); regionsEnv && *regionsEnv) {
            textureProps["materialTextureUploadBatchRegions"] = std::atoi(regionsEnv);
        }
        if (const char* mibEnv = std::getenv("METALLIC_KTX_UPLOAD_BATCH_MIB"); mibEnv && *mibEnv) {
            textureProps["materialTextureUploadBatchMiB"] = std::atoi(mibEnv);
        }
        if (const char* mergeEnv = std::getenv("METALLIC_KTX_MERGE_MIP_COPIES"); mergeEnv && *mergeEnv) {
            textureProps["materialTextureMergeMipCopies"] = std::string_view(mergeEnv) != "0";
        }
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

class Ktx2U2BatchMergeReuseAndABTest final : public RHITest {
  public:
    Ktx2U2BatchMergeReuseAndABTest()
    {
        type = RHITestType::Rendering;
        name = "ktx2_u2_batch_merge_reuse_and_ab";
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires --rhi-bindless, --rhi-realtime or --rhi-streamline");
        }
        const auto fnv1a64 = [](const uint8_t* data, size_t size) {
            uint64_t hash = 14695981039346656037ull;
            for (size_t i = 0; i < size; ++i) {
                hash = (hash ^ data[i]) * 1099511628211ull;
            }
            return hash;
        };

        const auto directory = std::filesystem::absolute(context.outputDirectory / "ktx2-u2");
        std::filesystem::create_directories(directory);

        // Part A: Direct CommandBuffer::copyBufferToTextureRegions(span) contract +
        // bit-exact byte hash parity across all mip levels vs single-region copies.
        {
            std::unique_ptr<CommandPool> pool;
            std::unique_ptr<CommandBuffer> commands;
            std::unique_ptr<Fence> fence;
            require(context.device.createCommandPool(context.graphicsQueue).transform([&](auto value) { pool = std::move(value); }), "U2 pool");
            require(pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); }), "U2 commands");
            require(context.device.createFence({}).transform([&](auto value) { fence = std::move(value); }), "U2 fence");

            // Negative contract validation: empty span, mismatched textures, zero extents.
            std::unique_ptr<Texture> texA, texB;
            require(context.device.createTexture({
                .usage = TextureUsageBits::TransferDestination | TextureUsageBits::TransferSource,
                .format = Format::RGBA8Unorm, .width = 4, .height = 4, .mipCount = 2,
            }).transform([&](auto value) { texA = std::move(value); }), "U2 texA");
            require(context.device.createTexture({
                .usage = TextureUsageBits::TransferDestination | TextureUsageBits::TransferSource,
                .format = Format::RGBA8Unorm, .width = 4, .height = 4, .mipCount = 2,
            }).transform([&](auto value) { texB = std::move(value); }), "U2 texB");
            std::unique_ptr<Buffer> smallBuf;
            require(context.device.createBuffer({
                .size = 256, .usage = BufferUsageBits::TransferSource, .memoryLocation = MemoryLocation::HostUpload,
            }).transform([&](auto value) { smallBuf = std::move(value); }), "U2 smallBuf");
            auto smallSlice = smallBuf->slice();
            require(bool(smallSlice), "U2 smallSlice");

            require(commands->begin(), "U2 neg begin");
            require(hasError(commands->copyBufferToTextureRegions(std::span<const BufferTextureRegion>{}), Error::InvalidArgument),
                "Empty multi-region copy span accepted");
            const BufferTextureRegion mismatched[] = {
                {.texture = texA.get(), .buffer = *smallSlice, .width = 4, .height = 4, .mipLevel = 0},
                {.texture = texB.get(), .buffer = *smallSlice, .width = 2, .height = 2, .mipLevel = 1},
            };
            require(hasError(commands->copyBufferToTextureRegions(mismatched), Error::InvalidArgument),
                "Multi-region copy targeting two different textures accepted");
            const BufferTextureRegion zeroExtent[] = {
                {.texture = texA.get(), .buffer = *smallSlice, .width = 4, .height = 4, .mipLevel = 0},
                {.texture = texA.get(), .buffer = *smallSlice, .width = 0, .height = 2, .mipLevel = 1},
            };
            require(hasError(commands->copyBufferToTextureRegions(zeroExtent), Error::InvalidArgument),
                "Multi-region copy with zero width accepted");
            require(commands->end(), "U2 neg end");
            require(pool->reset(), "U2 neg reset");

            struct FormatCase { const char* name; Format format; uint32_t width; uint32_t height; uint32_t blockBytes; bool compressed; };
            const FormatCase cases[] = {
                {"BC4Unorm", Format::BC4Unorm, 131, 73, 8, true},
                {"BC5Unorm", Format::BC5Unorm, 67, 35, 16, true},
                {"BC7sRGB", Format::BC7sRGB, 128, 128, 16, true},
                {"BC7Unorm", Format::BC7Unorm, 7, 5, 16, true},
                {"RGBA8Unorm", Format::RGBA8Unorm, 65, 33, 4, false},
            };
            const auto makeSolidBc7Block = [&](uint8_t r7, uint8_t g7, uint8_t b7, uint8_t a7) {
                std::array<uint8_t, 16> block{};
                uint32_t bit = 0;
                const auto write = [&](uint32_t value, uint32_t count) {
                    for (uint32_t i = 0; i < count; ++i, ++bit) {
                        block[bit / 8] |= static_cast<uint8_t>(((value >> i) & 1u) << (bit % 8));
                    }
                };
                write(64u, 7u); // Mode 6
                for (uint32_t channel : {uint32_t(r7), uint32_t(g7), uint32_t(b7), uint32_t(a7)}) {
                    write(channel, 7u);
                    write(channel, 7u);
                }
                write(0u, 2u); // endpoint p-bits = 0
                write(0u, 3u); // anchor index = 0
                for (uint32_t i = 1; i < 16; ++i) { write(0u, 4u); }
                require(bit == 128u, "U2 BC7 solid block bit count");
                return block;
            };

            ShaderCompileResult probeShader;
            std::string probeLog;
            require(compileSlangShaderToSpirv({
                .moduleName = "Features/Debug/TextureResourceProbe",
                .entryPointName = "main",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            }, probeShader.diagnostics).transform([&](auto value) { probeShader = std::move(value); }),
                probeShader.diagnostics);
            const ComputeResourceBindingDesc probeLayout[] = {
                {.binding = METALLIC_RESOURCE_MEMBER(render::TextureProbeResourceParameters, textures),
                 .kind = ComputeResourceBindingKind::SampledImage,
                 .descriptorCount = 2},
                {.binding = METALLIC_RESOURCE_MEMBER(render::TextureProbeResourceParameters, output),
                 .kind = ComputeResourceBindingKind::StorageBuffer},
            };
            ComputeProgram probeProgram;
            require(probeProgram.initialize(context.device, {
                .spirv = probeShader.spirv,
                .pushConstantSize = 16,
                .bindings = {probeLayout, 2},
                .requiresRayQuery = false,
                .resourceParameterSize = sizeof(render::TextureProbeResourceParameters),
            }, probeLog), probeLog);
            std::unique_ptr<Buffer> probeOutput;
            require(context.device.createBuffer({
                .size = 48,
                .structureStride = 16,
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostReadback,
            }).transform([&](auto value) { probeOutput = std::move(value); }), "U2 probe output");

            const auto sampleViewMip = [&](TextureView* singleView, TextureView* mergedView,
                                           uint32_t texIndex, uint32_t mip) -> std::array<float, 4> {
                TextureView* views[] = {singleView, mergedView};
                require(pool->reset(), "U2 probe pool reset");
                require(fence->reset(), "U2 probe fence reset");
                require(commands->begin(), "U2 probe begin");
                const BufferBarrierDesc toWrite{
                    .buffer = probeOutput.get(),
                    .before = {},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                };
                require(commands->synchronize({.buffers = {&toWrite, 1}}), "U2 probe toWrite");
                const ComputeDispatchBinding bindings[] = {
                    {.binding = METALLIC_RESOURCE_MEMBER(render::TextureProbeResourceParameters, textures),
                     .textureViews = {views, 2}},
                    {.binding = METALLIC_RESOURCE_MEMBER(render::TextureProbeResourceParameters, output),
                     .buffer = probeOutput.get()},
                };
                const uint32_t push[] = {texIndex, mip, 0u, 0u};
                require(probeProgram.dispatch({
                    .commandBuffer = commands.get(),
                    .bindings = {bindings, 2},
                    .pushData = push,
                    .pushDataSize = sizeof(push),
                }), "U2 probe dispatch");
                const BufferBarrierDesc toHost{
                    .buffer = probeOutput.get(),
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::Host, AccessBits::HostRead},
                };
                require(commands->synchronize({.buffers = {&toHost, 1}}), "U2 probe toHost");
                require(commands->end(), "U2 probe end");
                CommandBuffer* cmd = commands.get();
                require(context.graphicsQueue.submit({.commandBuffers = {&cmd, 1}, .signalFence = fence.get()}), "U2 probe submit");
                require(fence->wait(5'000'000'000ull), "U2 probe wait");
                probeOutput->invalidate();
                const auto* mapped = static_cast<const float*>(probeOutput->map());
                require(mapped != nullptr, "U2 probe map");
                std::array<float, 4> rgba{};
                std::memcpy(rgba.data(), mapped, sizeof(rgba));
                probeOutput->unmap();
                return rgba;
            };

            const uint64_t align = std::max<uint64_t>(context.device.capabilities().textureUploadBufferOffsetAlignment, 16ull);
            for (const auto& fc : cases) {
                const uint32_t mipCount = std::bit_width(std::max(fc.width, fc.height));
                std::vector<uint64_t> mipOffsets(mipCount);
                std::vector<uint64_t> mipSizes(mipCount);
                std::vector<uint32_t> mipWidths(mipCount);
                std::vector<uint32_t> mipHeights(mipCount);
                std::vector<std::array<float, 4>> expectedSamples(mipCount);
                uint64_t totalBytes = 0;
                for (uint32_t m = 0; m < mipCount; ++m) {
                    mipWidths[m] = std::max(fc.width >> m, 1u);
                    mipHeights[m] = std::max(fc.height >> m, 1u);
                    const uint64_t units = fc.compressed
                        ? uint64_t((mipWidths[m] + 3u) / 4u) * uint64_t((mipHeights[m] + 3u) / 4u)
                        : uint64_t(mipWidths[m]) * uint64_t(mipHeights[m]);
                    mipSizes[m] = units * fc.blockBytes;
                    totalBytes = ((totalBytes + align - 1ull) / align) * align;
                    mipOffsets[m] = totalBytes;
                    totalBytes += mipSizes[m];
                }
                std::unique_ptr<Buffer> staging, readback;
                require(context.device.createBuffer({
                    .size = totalBytes, .usage = BufferUsageBits::TransferSource, .memoryLocation = MemoryLocation::HostUpload,
                }).transform([&](auto value) { staging = std::move(value); }), "U2 staging");
                require(context.device.createBuffer({
                    .size = totalBytes, .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback,
                }).transform([&](auto value) { readback = std::move(value); }), "U2 readback");
                std::vector<uint64_t> expectedHashes(mipCount);
                std::vector<uint8_t> expectedStorage(size_t(totalBytes), 0u);
                {
                    auto* dst = static_cast<uint8_t*>(staging->map());
                    require(dst != nullptr, "U2 staging map");
                    std::memset(dst, 0, size_t(totalBytes));
                    for (uint32_t m = 0; m < mipCount; ++m) {
                        uint8_t* slicePtr = dst + mipOffsets[m];
                        const uint64_t unitCount = mipSizes[m] / fc.blockBytes;
                        if (fc.format == Format::BC4Unorm) {
                            const uint8_t r = static_cast<uint8_t>(32u + m * 24u);
                            const std::array<uint8_t, 8> blk{r, r, 0, 0, 0, 0, 0, 0};
                            for (uint64_t u = 0; u < unitCount; ++u) {
                                std::memcpy(slicePtr + u * 8u, blk.data(), 8u);
                            }
                            expectedSamples[m] = {float(r) / 255.0f, 0.0f, 0.0f, 1.0f};
                        } else if (fc.format == Format::BC5Unorm) {
                            const uint8_t r = static_cast<uint8_t>(24u + m * 28u);
                            const uint8_t g = static_cast<uint8_t>(240u - m * 24u);
                            const std::array<uint8_t, 16> blk{r, r, 0, 0, 0, 0, 0, 0, g, g, 0, 0, 0, 0, 0, 0};
                            for (uint64_t u = 0; u < unitCount; ++u) {
                                std::memcpy(slicePtr + u * 16u, blk.data(), 16u);
                            }
                            expectedSamples[m] = {float(r) / 255.0f, float(g) / 255.0f, 0.0f, 1.0f};
                        } else if (fc.format == Format::BC7sRGB || fc.format == Format::BC7Unorm) {
                            const uint8_t r7 = static_cast<uint8_t>(16u + m * 14u);
                            const uint8_t g7 = static_cast<uint8_t>(112u - m * 12u);
                            const uint8_t b7 = static_cast<uint8_t>(24u + m * 12u);
                            const uint8_t a7 = 127u;
                            const auto blk = makeSolidBc7Block(r7, g7, b7, a7);
                            for (uint64_t u = 0; u < unitCount; ++u) {
                                std::memcpy(slicePtr + u * 16u, blk.data(), 16u);
                            }
                            const auto srgbToLinear = [](float c) {
                                return c <= 0.04045f ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
                            };
                            const std::array<float, 3> rgb{
                                float(r7 * 2u) / 255.0f, float(g7 * 2u) / 255.0f, float(b7 * 2u) / 255.0f};
                            const std::array<float, 3> decodedRgb = fc.format == Format::BC7sRGB
                                ? std::array<float, 3>{srgbToLinear(rgb[0]), srgbToLinear(rgb[1]), srgbToLinear(rgb[2])}
                                : rgb;
                            expectedSamples[m] = {decodedRgb[0], decodedRgb[1], decodedRgb[2], float(a7 * 2u) / 255.0f};
                        } else {
                            const uint8_t r = static_cast<uint8_t>(20u + m * 30u);
                            const uint8_t g = static_cast<uint8_t>(230u - m * 30u);
                            const uint8_t b = static_cast<uint8_t>(64u + m * 20u);
                            const std::array<uint8_t, 4> px{r, g, b, 255u};
                            for (uint64_t u = 0; u < unitCount; ++u) {
                                std::memcpy(slicePtr + u * 4u, px.data(), 4u);
                            }
                            expectedSamples[m] = {float(r) / 255.0f, float(g) / 255.0f, float(b) / 255.0f, 1.0f};
                        }
                        std::memcpy(expectedStorage.data() + mipOffsets[m], slicePtr, size_t(mipSizes[m]));
                        expectedHashes[m] = fnv1a64(slicePtr, size_t(mipSizes[m]));
                    }
                    staging->flush();
                    staging->unmap();
                }

                struct UploadProbeResult {
                    std::unique_ptr<Texture> texture;
                    std::unique_ptr<TextureView> view;
                    std::vector<uint64_t> hashes;
                    std::vector<uint8_t> bytes;
                };
                const auto runUploadAndHash = [&](bool merged) -> UploadProbeResult {
                    UploadProbeResult out;
                    out.hashes.resize(mipCount);
                    out.bytes.resize(size_t(totalBytes), 0xA5u);
                    {
                        auto* rb = static_cast<uint8_t*>(readback->map());
                        require(rb != nullptr, "U2 readback sentinel map");
                        std::memset(rb, 0xA5, size_t(totalBytes));
                        readback->flush();
                        readback->unmap();
                    }
                    require(context.device.createTexture({
                        .usage = TextureUsageBits::TransferDestination | TextureUsageBits::TransferSource | TextureUsageBits::Sampled,
                        .format = fc.format, .width = fc.width, .height = fc.height, .mipCount = mipCount,
                    }).transform([&](auto value) { out.texture = std::move(value); }), "U2 hash texture");
                    require(context.device.createTextureView(*out.texture, {
                        .format = fc.format,
                        .range = {.baseMip = 0, .mipCount = mipCount, .baseLayer = 0, .layerCount = 1},
                    }).transform([&](auto value) { out.view = std::move(value); }), "U2 hash texture view");
                    require(pool->reset(), "U2 hash pool reset");
                    require(fence->reset(), "U2 hash fence reset");
                    require(commands->begin(), "U2 hash begin");
                    TextureBarrierDesc toDst{
                        .texture = out.texture.get(),
                        .oldLayout = TextureLayout::Undefined,
                        .newLayout = TextureLayout::TransferDestination,
                        .before = {},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                        .range = {.baseMip = 0, .mipCount = mipCount, .baseLayer = 0, .layerCount = 1},
                    };
                    require(commands->synchronize({.textures = {&toDst, 1}}), "U2 toDst barrier");
                    std::vector<BufferTextureRegion> regions;
                    regions.reserve(mipCount);
                    for (uint32_t m = 0; m < mipCount; ++m) {
                        auto slice = staging->slice({mipOffsets[m], mipSizes[m]});
                        require(bool(slice), "U2 mip staging slice");
                        regions.push_back(BufferTextureRegion{
                            .texture = out.texture.get(),
                            .buffer = *slice,
                            .width = mipWidths[m],
                            .height = mipHeights[m],
                            .depth = 1,
                            .mipLevel = m,
                            .baseLayer = 0,
                        });
                    }
                    if (merged) {
                        require(commands->copyBufferToTextureRegions(regions), "U2 merged copyBufferToTextureRegions");
                    } else {
                        for (const auto& region : regions) {
                            require(commands->copyBufferToTexture(region), "U2 single copyBufferToTexture");
                        }
                    }
                    TextureBarrierDesc toSrc{
                        .texture = out.texture.get(),
                        .oldLayout = TextureLayout::TransferDestination,
                        .newLayout = TextureLayout::TransferSource,
                        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                        .range = {.baseMip = 0, .mipCount = mipCount, .baseLayer = 0, .layerCount = 1},
                    };
                    require(commands->synchronize({.textures = {&toSrc, 1}}), "U2 toSrc barrier");
                    for (uint32_t m = 0; m < mipCount; ++m) {
                        auto dstSlice = readback->slice({mipOffsets[m], mipSizes[m]});
                        require(bool(dstSlice), "U2 mip readback slice");
                        require(commands->copyTextureToBuffer(BufferTextureRegion{
                            .texture = out.texture.get(),
                            .buffer = *dstSlice,
                            .width = mipWidths[m],
                            .height = mipHeights[m],
                            .depth = 1,
                            .mipLevel = m,
                            .baseLayer = 0,
                        }), "U2 copyTextureToBuffer");
                    }
                    TextureBarrierDesc toSampled{
                        .texture = out.texture.get(),
                        .oldLayout = TextureLayout::TransferSource,
                        .newLayout = TextureLayout::ShaderRead,
                        .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
                        .range = {.baseMip = 0, .mipCount = mipCount, .baseLayer = 0, .layerCount = 1},
                    };
                    BufferBarrierDesc hostRead{
                        .buffer = readback.get(),
                        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                        .after = {PipelineStageBits::Host, AccessBits::HostRead},
                    };
                    require(commands->synchronize({.textures = {&toSampled, 1}, .buffers = {&hostRead, 1}}), "U2 host/sampled barrier");
                    require(commands->end(), "U2 hash end");
                    CommandBuffer* cmd = commands.get();
                    require(context.graphicsQueue.submit({.commandBuffers = {&cmd, 1}, .signalFence = fence.get()}), "U2 submit");
                    require(fence->wait(5'000'000'000ull), "U2 wait");
                    readback->invalidate();
                    const auto* ptr = static_cast<const uint8_t*>(readback->map());
                    require(ptr != nullptr, "U2 readback map");
                    std::memcpy(out.bytes.data(), ptr, size_t(totalBytes));
                    for (uint32_t m = 0; m < mipCount; ++m) {
                        out.hashes[m] = fnv1a64(ptr + mipOffsets[m], size_t(mipSizes[m]));
                    }
                    readback->unmap();
                    return out;
                };

                auto single = runUploadAndHash(false);
                auto merged = runUploadAndHash(true);

                // 1) Strict multi-region vs single-region copyTextureToBuffer byte-hash parity.
                for (uint32_t m = 0; m < mipCount; ++m) {
                    if (merged.hashes[m] != single.hashes[m]) {
                        size_t diffOffset = 0;
                        while (diffOffset < mipSizes[m] &&
                               merged.bytes[size_t(mipOffsets[m]) + diffOffset] == single.bytes[size_t(mipOffsets[m]) + diffOffset]) {
                            ++diffOffset;
                        }
                        char detail[256];
                        std::snprintf(detail, sizeof(detail),
                            "Merged multi-mip copyBufferToTexture diverged from single-mip copy for %s %ux%u mip=%u (%ux%u): "
                            "expected=0x%016llx single=0x%016llx merged=0x%016llx firstDiff=%zu (single=0x%02x merged=0x%02x)",
                            fc.name, fc.width, fc.height, m, mipWidths[m], mipHeights[m],
                            static_cast<unsigned long long>(expectedHashes[m]),
                            static_cast<unsigned long long>(single.hashes[m]),
                            static_cast<unsigned long long>(merged.hashes[m]),
                            diffOffset,
                            diffOffset < mipSizes[m] ? single.bytes[size_t(mipOffsets[m]) + diffOffset] : 0u,
                            diffOffset < mipSizes[m] ? merged.bytes[size_t(mipOffsets[m]) + diffOffset] : 0u);
                        require(false, detail);
                    }
                    if (single.hashes[m] != expectedHashes[m]) {
                        size_t diffOffset = 0;
                        while (diffOffset < mipSizes[m] &&
                               single.bytes[size_t(mipOffsets[m]) + diffOffset] == expectedStorage[size_t(mipOffsets[m]) + diffOffset]) {
                            ++diffOffset;
                        }
                        std::printf("[Ktx2U2CopyImageToMemoryDiag] %s %ux%u mip=%u (%ux%u): merged==single (0x%016llx) != expected (0x%016llx) firstDiff=%zu (expected=0x%02x actual=0x%02x)\n",
                            fc.name, fc.width, fc.height, m, mipWidths[m], mipHeights[m],
                            static_cast<unsigned long long>(single.hashes[m]),
                            static_cast<unsigned long long>(expectedHashes[m]),
                            diffOffset,
                            diffOffset < mipSizes[m] ? expectedStorage[size_t(mipOffsets[m]) + diffOffset] : 0u,
                            diffOffset < mipSizes[m] ? single.bytes[size_t(mipOffsets[m]) + diffOffset] : 0u);
                        std::fflush(stdout);
                    }
                }

                // 2) Ground-truth GPU shader sampling verification for EVERY mip of both single & merged textures.
                for (uint32_t m = 0; m < mipCount; ++m) {
                    const auto s = sampleViewMip(single.view.get(), merged.view.get(), 0u, m);
                    const auto g = sampleViewMip(single.view.get(), merged.view.get(), 1u, m);
                    const auto& exp = expectedSamples[m];
                    if (std::memcmp(s.data(), g.data(), sizeof(s)) != 0) {
                        char detail[256];
                        std::snprintf(detail, sizeof(detail),
                            "Merged multi-mip GPU sample differed from single-mip sample for %s %ux%u mip=%u: "
                            "single=(%.4f,%.4f,%.4f,%.4f) merged=(%.4f,%.4f,%.4f,%.4f)",
                            fc.name, fc.width, fc.height, m, s[0], s[1], s[2], s[3], g[0], g[1], g[2], g[3]);
                        require(false, detail);
                    }
                    const float tol = fc.format == Format::BC7sRGB ? 0.01f : (1.0f / 255.0f + 1e-4f);
                    for (size_t c = 0; c < 4; ++c) {
                        if (std::abs(s[c] - exp[c]) > tol) {
                            char detail[256];
                            std::snprintf(detail, sizeof(detail),
                                "Uploaded mip sample missed CPU ground truth for %s %ux%u mip=%u ch=%zu: "
                                "actual=%.5f expected=%.5f (single=(%.4f,%.4f,%.4f,%.4f))",
                                fc.name, fc.width, fc.height, m, c, s[c], exp[c], s[0], s[1], s[2], s[3]);
                            require(false, detail);
                        }
                    }
                }
            }
        }

        // Part B: ScenePathTraceResources boundary validation, merged vs unmerged
        // GPU sampling equivalence, slot reuse, and failure/cancel cleanup.
        const auto equivDir = directory / "equiv";
        std::filesystem::create_directories(equivDir);
        const auto equivScenePath = [&]() {
            Json root = Json::parse(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
                "buffers":[{"uri":"unused.bin","byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
                "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
                "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
                "materials":[
                    {"pbrMetallicRoughness":{"baseColorTexture":{"index":0}},"normalTexture":{"index":1}},
                    {"alphaMode":"MASK","pbrMetallicRoughness":{"baseColorTexture":{"index":2}}},
                    {"alphaMode":"BLEND","pbrMetallicRoughness":{"baseColorTexture":{"index":3}}}
                ]})");
            struct Spec { uint32_t format; std::string swizzle; uint32_t w; uint32_t h; bool distinct; };
            std::vector<Spec> specs = {
                {139, "111r", 131, 73, true},   // BC4 distinct NPOT
                {141, "rgba", 67, 35, false},   // BC5 normal NPOT
                {146, "rgba", 64, 64, false},   // BC7 sRGB MASK
                {145, "rgba", 32, 32, false},   // BC7 linear BLEND/glass
                {141, "1rg1", 7, 5, false},     // BC5 MR small NPOT
                {139, "111r", 1, 1, false},     // 1x1 tiny mip
            };
            for (uint32_t i = 0; i < 40; ++i) {
                specs.push_back({i % 3 == 0 ? 139u : (i % 3 == 1 ? 141u : 146u),
                    i % 3 == 0 ? "111r" : "rgba", 64, 64, i % 3 == 0});
            }
            for (uint32_t i = 0; i < specs.size(); ++i) {
                const auto& s = specs[i];
                const auto p = makeKtx(equivDir, "eq_" + std::to_string(i) + ".ktx2", s.format, s.swizzle, s.w, s.h, s.distinct);
                root["images"].push_back({{"uri", p.filename().string()}, {"mimeType", "image/ktx2"}});
                root["textures"].push_back({{"source", i}});
                if (i >= 4) {
                    root["materials"].push_back({{"pbrMetallicRoughness", {{"baseColorTexture", {{"index", i}}}}}});
                }
            }
            const auto p = equivDir / "equiv.gltf";
            std::ofstream out(p);
            out << root;
            return p;
        }();
        scene::Scene equivScene;
        require(equivScene.loadStreamMetadata(equivScenePath), equivScene.lastLoadResult().error);
        {
            std::string log;
            ScenePathTraceResources invalidCheck;
            for (const RenderGraphProperties& badProps : {
                     RenderGraphProperties{{"path", equivScenePath.string()}, {"materialTextureUploadBatchRegions", 0}},
                     RenderGraphProperties{{"path", equivScenePath.string()}, {"materialTextureUploadBatchRegions", 4097}},
                     RenderGraphProperties{{"path", equivScenePath.string()}, {"materialTextureUploadBatchRegions", "128"}},
                     RenderGraphProperties{{"path", equivScenePath.string()}, {"materialTextureUploadBatchMiB", 0}},
                     RenderGraphProperties{{"path", equivScenePath.string()}, {"materialTextureUploadBatchMiB", 65}},
                     RenderGraphProperties{{"path", equivScenePath.string()}, {"materialTextureMergeMipCopies", "true"}},
                 }) {
                require(hasError(invalidCheck.beginPrepareAsync(context.device, context.graphicsQueue, badProps, equivScene, log),
                    Error::InvalidArgument), "Invalid batch configuration accepted: " + badProps.dump());
            }

            ScenePathTraceResources unmerged, merged;
            const RenderGraphProperties unmergedProps{
                {"path", equivScenePath.string()},
                {"materialTextureMaxDimension", 512},
                {"materialTextureBudgetMiB", 128},
                {"materialTextureUploadBatchRegions", 32},
                {"materialTextureUploadBatchMiB", 16},
                {"materialTextureMergeMipCopies", false},
            };
            RenderGraphProperties mergedProps = unmergedProps;
            mergedProps["materialTextureMergeMipCopies"] = true;

            require(unmerged.prepare(context.device, context.graphicsQueue, unmergedProps, &equivScene, log), log);
            require(merged.prepare(context.device, context.graphicsQueue, mergedProps, &equivScene, log), log);

            const auto uStats = unmerged.uploadStats();
            const auto mStats = merged.uploadStats();
            require(uStats.submittedBatches >= 8 && mStats.submittedBatches == uStats.submittedBatches,
                "Expected >= 8 batches for 32-region reuse check");
            require(mStats.submittedBatches == mStats.completedBatches && mStats.inFlightBatches == 0,
                "Merged upload left in-flight batches");
            require(mStats.createdBatchSlots >= 1 && mStats.createdBatchSlots <= 3 &&
                mStats.reusedBatches == mStats.submittedBatches - mStats.createdBatchSlots &&
                mStats.reusedBatches >= 5,
                "Pool/command/timeline reuse did not bound createdBatchSlots <= 3");
            require(mStats.textureCopyCommands == merged.materialTextureCount() &&
                mStats.textureCopyCommands < uStats.textureCopyCommands &&
                mStats.textureCopyRegions == uStats.textureCopyRegions &&
                uStats.textureCopyCommands == uStats.textureCopyRegions,
                "Merged multi-mip copy command count did not collapse per image");
            require(mStats.barrierCommands <= mStats.submittedBatches * 2,
                "Merged per-batch barriers exceeded 2 barriers per batch");
            require(mStats.firstBatchSubmitToReadyMs > 0.0 && mStats.maxPumpStepMs > 0.0,
                "Missing first-batch-to-ready or max pump step telemetry");
            require(mStats.copyCompletionP50Ms <= mStats.copyCompletionP95Ms + 1e-9 &&
                mStats.copyCompletionP95Ms <= mStats.maxCopyCompletionObservedMs + 1e-9,
                "Copy completion latency percentiles out of order");

            // Bit-exact GPU sampling parity across formats, swizzles, NPOT, MASK, BLEND/glass, and all mips.
            const std::array<std::pair<uint32_t, uint32_t>, 6> checks{{
                {1, 0}, {2, 2}, {3, 1}, {4, 1}, {5, 0}, {6, 0},
            }};
            for (const auto& [slot, flags] : checks) {
                const uint32_t mips = slot == 1 ? 8u : (slot == 2 ? 7u : (slot == 5 ? 3u : (slot == 6 ? 1u : 6u)));
                for (uint32_t mip = 0; mip < mips; ++mip) {
                    const auto a = sampleTexture(context, unmerged, slot, mip, flags);
                    const auto b = sampleTexture(context, merged, slot, mip, flags);
                    require(std::memcmp(a.data(), b.data(), sizeof(a)) == 0,
                        "Merged multi-mip GPU sample differed from unmerged at slot=" +
                        std::to_string(slot) + " mip=" + std::to_string(mip));
                }
            }

            // Truncated KTX2 failure paths (both header-time and mid-flight after batches
            // have submitted) must fail cleanly, drain accepted GPU work, and revoke pending uploads.
            const auto victim = equivDir / "eq_45.ktx2";
            const auto origSize = std::filesystem::file_size(victim);
            std::vector<uint8_t> backup(origSize);
            {
                std::ifstream in(victim, std::ios::binary);
                in.read(reinterpret_cast<char*>(backup.data()), std::streamsize(origSize));
            }
            const auto restoreVictim = [&]() {
                std::ofstream restore(victim, std::ios::binary | std::ios::trunc);
                restore.write(reinterpret_cast<const char*>(backup.data()), std::streamsize(backup.size()));
            };
            // 1) Header-time truncation.
            std::filesystem::resize_file(victim, origSize - 1);
            {
                ScenePathTraceResources headerFail;
                const auto r = headerFail.beginPrepareAsync(context.device, context.graphicsQueue, mergedProps, equivScene, log);
                restoreVictim();
                require(!r && !headerFail.valid() && headerFail.gpuWorkComplete() &&
                    headerFail.uploadStats().inFlightBatches == 0,
                    "Header-time truncated KTX2 was accepted or left pending state");
            }
            // 2) Mid-flight payload corruption after earlier batches are submitted.
            Ktx2TextureInfo victimInfo;
            require(readKtx2TextureInfo(victim, victimInfo, log), log);
            ScenePathTraceResources failing;
            Result<> failResult = failing.beginPrepareAsync(context.device, context.graphicsQueue, mergedProps, equivScene, log);
            require(bool(failResult), log);
            {
                std::fstream corrupt(victim, std::ios::binary | std::ios::in | std::ios::out);
                corrupt.seekp(victimInfo.levels.back().offset);
                corrupt.put(0);
            }
            scene::SceneLoadProgress failProgress;
            bool failComplete = false;
            while (failResult && !failComplete) {
                failResult = failing.pumpPrepareAsync(4.0, failProgress, log).transform([&](bool value) { failComplete = value; });
                if (failResult && !failComplete) { std::this_thread::yield(); }
            }
            restoreVictim();
            require(!failResult && !failing.valid() && failing.gpuWorkComplete() &&
                failing.uploadStats().inFlightBatches == 0,
                "Mid-flight corrupt KTX2 failure did not fail cleanly and drain/revoke pending uploads");
            require(failing.prepare(context.device, context.graphicsQueue, mergedProps, &equivScene, log),
                "Failed ScenePathTraceResources did not recover cleanly after restoring corrupt file: " + log);
            failing.clear();
        }

        // Part C: Full 3x3 A/B matrix ({128, 512, 1024} regions x {16, 32, 64} MiB)
        // plus unmerged 128x64 control on a 128-texture (1,280-region, ~38 MiB) KTX2 corpus.
        const auto matrixDir = directory / "matrix";
        std::filesystem::create_directories(matrixDir);
        const auto matrixScenePath = [&]() {
            Json root = Json::parse(R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
                "buffers":[{"uri":"unused.bin","byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],
                "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
                "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
                "materials":[]})");
            constexpr uint32_t kMatrixTextures = 128;
            for (uint32_t i = 0; i < kMatrixTextures; ++i) {
                const uint32_t format = (i % 4u == 0u) ? 139u : ((i % 4u == 1u) ? 141u : 146u);
                const std::string swizzle = format == 139u ? "111r" : "rgba";
                const auto p = makeKtx(matrixDir, "m_" + std::to_string(i) + ".ktx2", format, swizzle, 512, 512, format == 139u);
                root["images"].push_back({{"uri", p.filename().string()}, {"mimeType", "image/ktx2"}});
                root["textures"].push_back({{"source", i}});
                root["materials"].push_back({{"pbrMetallicRoughness", {{"baseColorTexture", {{"index", i}}}}}});
            }
            const auto p = matrixDir / "matrix.gltf";
            std::ofstream out(p);
            out << root;
            return p;
        }();
        scene::Scene matrixScene;
        require(matrixScene.loadStreamMetadata(matrixScenePath), matrixScene.lastLoadResult().error);

        Json matrixReport = Json::array();
        const auto runMatrixCell = [&](uint32_t regionLimit, uint32_t batchMiB, bool mergeCopies) {
            ScenePathTraceResources resources;
            const RenderGraphProperties props{
                {"path", matrixScenePath.string()},
                {"materialTextureMaxDimension", 512},
                {"materialTextureBudgetMiB", 512},
                {"materialTextureLoadWorkers", 4},
                {"materialTextureUploadBatchRegions", regionLimit},
                {"materialTextureUploadBatchMiB", batchMiB},
                {"materialTextureMergeMipCopies", mergeCopies},
            };
            std::string log;
            require(resources.beginPrepareAsync(context.device, context.graphicsQueue, props, matrixScene, log), log);
            scene::SceneLoadProgress progress;
            bool complete = false;
            while (!complete) {
                require(resources.pumpPrepareAsync(8.0, progress, log).transform([&](bool value) { complete = value; }), log);
                if (!complete) { std::this_thread::yield(); }
            }
            const auto tStats = resources.textureStats();
            const auto uStats = resources.uploadStats();
            require(tStats.selectedMaxDimension == 512 && tStats.ktxImageCount == 128 &&
                tStats.residentAllocationBytes <= tStats.budgetBytes,
                "Matrix cell altered mip cap or exceeded allocation budget");
            // Never expand peak staging beyond 3 * configured page size (and never above 3 * 64 MiB).
            const uint64_t maxAllowedStaging = 3ull * uint64_t(batchMiB) * 1024ull * 1024ull;
            require(tStats.peakStagingBytes <= maxAllowedStaging &&
                tStats.peakStagingBytes <= 3ull * 64ull * 1024ull * 1024ull,
                "Matrix cell exceeded staging peak bound: peak=" + std::to_string(tStats.peakStagingBytes) +
                " limit=" + std::to_string(maxAllowedStaging));
            require(uStats.submittedBatches == uStats.completedBatches &&
                uStats.createdBatchSlots <= 3 &&
                uStats.reusedBatches == uStats.submittedBatches - uStats.createdBatchSlots,
                "Matrix cell batch reuse accounting mismatch");
            require(mergeCopies ? (uStats.textureCopyCommands == resources.materialTextureCount())
                                : (uStats.textureCopyCommands == uStats.textureCopyRegions),
                "Matrix cell copy command count mismatch");

            Json cell = statsJson(resources);
            cell["label"] = std::to_string(regionLimit) + "reg_" + std::to_string(batchMiB) + "MiB_" +
                (mergeCopies ? "merged" : "unmerged");
            std::printf("[Ktx2U2Matrix] %-24s batches=%llu regions=%llu copyCmds=%llu barriers=%llu slots=%u reused=%llu wall=%.2fms firstToReady=%.2fms maxPump=%.2fms copyP50/P95/max=%.2f/%.2f/%.2fms acqP50/P95/max=%.2f/%.2f/%.2fms peakStaging=%.1fMiB\n",
                cell["label"].get<std::string>().c_str(),
                static_cast<unsigned long long>(uStats.submittedBatches),
                static_cast<unsigned long long>(uStats.submittedRegions),
                static_cast<unsigned long long>(uStats.textureCopyCommands),
                static_cast<unsigned long long>(uStats.barrierCommands),
                uStats.createdBatchSlots,
                static_cast<unsigned long long>(uStats.reusedBatches),
                uStats.textureWallMs,
                uStats.firstBatchSubmitToReadyMs,
                uStats.maxPumpStepMs,
                uStats.copyCompletionP50Ms, uStats.copyCompletionP95Ms, uStats.maxCopyCompletionObservedMs,
                uStats.acquireCompletionP50Ms, uStats.acquireCompletionP95Ms, uStats.maxAcquireCompletionObservedMs,
                double(tStats.peakStagingBytes) / (1024.0 * 1024.0));
            std::fflush(stdout);
            matrixReport.push_back(std::move(cell));
            resources.clear();
        };

        // Unmerged baseline control + full 3x3 merged A/B matrix.
        runMatrixCell(128, 64, false);
        for (const uint32_t regions : {128u, 512u, 1024u}) {
            for (const uint32_t mib : {16u, 32u, 64u}) {
                runMatrixCell(regions, mib, true);
            }
        }
        std::ofstream(directory / "Ktx2U2BatchMatrix.json") << matrixReport.dump(2) << '\n';
        return RHITestResult::pass("U2 multi-mip copy bit-exact hash parity, pool/command/timeline reuse, failure drain, and 3x3 batch A/B matrix");
    }
};
METALLIC_REGISTER_RHI_TEST(Ktx2U2BatchMergeReuseAndABTest);
} // namespace
} // namespace metallic::tests
