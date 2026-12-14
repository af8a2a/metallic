#include "harness/Fixtures.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/SlangCompiler.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace metallic::tests {
namespace {
using namespace render;
using UInt4 = std::array<uint32_t, 4>;
constexpr uint64_t kWaveFeedbackABI = 0x5445585741564501ull;
constexpr uint32_t kTextureCount = 64;
struct TextureFeedbackWaveParams
{
    GPUBufferSpan inputs, demandMip, demandHits;
    uint32_t laneCount, iterations;
};
static_assert(sizeof(TextureFeedbackWaveParams) == 44);

void requireWaveFeedback(bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}
template<typename T> void requireWaveFeedback(const Result<T>& result, const std::string& message)
{
    requireWaveFeedback(bool(result), message);
}

constexpr std::array kPatternNames{"one-texture", "two-textures", "three-textures", "distinct-lanes",
    "sparse-lanes", "lane-31-only", "empty", "cross-wave-hotspots", "partial-group"};

RHITestResult runWaveFeedback(RHITestContext& context, bool benchmark)
{
    try {
        bench::TestDevice device;
        requireWaveFeedback(bench::createTestDevice(context, {.applicationName = "Texture feedback wave aggregation",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); }), "Device");
        auto* queue = device->getQueue(QueueType::Graphics);
        if (!device->capabilities().shaderMaximalReconvergence || !device->capabilities().computeSubgroupBallotArithmetic) {
            return RHITestResult::skip("Shader maximal reconvergence unavailable for wave feedback aggregation");
        }
        if (benchmark && (!device->capabilities().timestampQueries || !queue->timestampValidBits())) {
            return RHITestResult::skip("GPU timestamps unavailable");
        }
        ResourceRegistry registry;
        requireWaveFeedback(registry.initialize(*device), "Registry");
        constexpr uint32_t kMaximumLanes = 65536;
        constexpr uint64_t kInputBytes = kMaximumLanes * sizeof(UInt4);
        constexpr uint64_t kFeedbackBytes = kTextureCount * sizeof(uint32_t);
        std::unique_ptr<Buffer> inputUpload, feedbackUpload, hitsUpload, inputs, feedback, hitsBuffer, readback, hitsReadback;
        auto allocate = [&](uint64_t bytes, MemoryLocation memory, BufferUsageBits usage, auto& target) {
            requireWaveFeedback(device->createBuffer({.size = bytes, .usage = usage, .memoryLocation = memory})
                .transform([&](auto value) { target = std::move(value); }), "Buffer");
        };
        allocate(kInputBytes, MemoryLocation::HostUpload, BufferUsageBits::TransferSource, inputUpload);
        allocate(kFeedbackBytes, MemoryLocation::HostUpload, BufferUsageBits::TransferSource, feedbackUpload);
        allocate(kFeedbackBytes, MemoryLocation::HostUpload, BufferUsageBits::TransferSource, hitsUpload);
        allocate(kInputBytes, MemoryLocation::Device, BufferUsageBits::Storage | BufferUsageBits::TransferDestination, inputs);
        allocate(kFeedbackBytes, MemoryLocation::Device,
            BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination, feedback);
        allocate(kFeedbackBytes, MemoryLocation::HostReadback, BufferUsageBits::TransferDestination, readback);
        allocate(kFeedbackBytes, MemoryLocation::HostReadback, BufferUsageBits::TransferDestination, hitsReadback);
        allocate(kFeedbackBytes, MemoryLocation::Device,
            BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination, hitsBuffer);
        auto write = [&](Buffer& buffer, const void* data, size_t bytes) {
            auto* mapped = buffer.map(); requireWaveFeedback(mapped != nullptr, "Upload map");
            std::memcpy(mapped, data, bytes); buffer.flush(); buffer.unmap();
        };
        auto inputUploadSlice = inputUpload->slice(), inputSlice = inputs->slice();
        auto hitsUploadSlice = hitsUpload->slice(), hitsSlice = hitsBuffer->slice(), hitsReadbackSlice = hitsReadback->slice();
        requireWaveFeedback(hitsUploadSlice && hitsSlice && hitsReadbackSlice, "Hits slices");
        auto feedbackUploadSlice = feedbackUpload->slice(), feedbackSlice = feedback->slice(), readbackSlice = readback->slice();
        requireWaveFeedback(inputUploadSlice, "Input upload slice"); requireWaveFeedback(inputSlice, "Input slice");
        requireWaveFeedback(feedbackUploadSlice, "Feedback upload slice"); requireWaveFeedback(feedbackSlice, "Feedback slice");
        requireWaveFeedback(readbackSlice, "Readback slice");
        std::filesystem::create_directories(context.outputDirectory);
        std::array<ComputeKernel, 2> kernels;
        constexpr std::array entries{"textureFeedbackWaveReference", "textureFeedbackWaveProduction"};
        for (uint32_t side = 0; side < 2; ++side) {
            std::string log;
            const SlangMacroDefine macros[] = {{"METALLIC_TEXTURE_FEEDBACK_WAVE", side ? "1" : "0"}};
            const char* capabilities[] = {"spvMaximalReconvergenceKHR"};
            const auto shader = compileSlangShaderToSpirv({.moduleName = "TextureFeedbackWaveProbe", .entryPointName = entries[side],
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                .capabilities = side ? std::span<const char* const>(capabilities) : std::span<const char* const>{},
                .macroDefines = macros}, {.enableDiskCache = false}, log);
            requireWaveFeedback(shader, "Compile: " + log);
            requireWaveFeedback(kernels[side].initialize(*device, {.spirv = shader->spirv,
                .parameters = parameterAbi<TextureFeedbackWaveParams>(kWaveFeedbackABI, ParameterTransport::InlinePush)}, log), "Kernel: " + log);
            std::ofstream spirv(context.outputDirectory / (std::string(entries[side]) + ".spv"), std::ios::binary);
            spirv.write(reinterpret_cast<const char*>(shader->spirv.data()), shader->spirv.size() * sizeof(uint32_t));
        }
        std::unique_ptr<TimestampQueryPool> timestamps;
        if (benchmark) {
            requireWaveFeedback(device->createTimestampQueryPool(*queue, {.queryCount = 2})
                .transform([&](auto value) { timestamps = std::move(value); }), "Timestamps");
        }
        bench::Json samples = bench::Json::array();
        for (uint32_t pattern = 0; pattern < kPatternNames.size(); ++pattern) {
            const uint32_t lanes = pattern == 8 ? 37 : (benchmark ? kMaximumLanes : 4093);
            const uint32_t iterations = benchmark ? 8 : 3;
            std::vector<UInt4> inputData(kMaximumLanes);
            std::array<uint32_t, kTextureCount> initial, initialHits;
            for (uint32_t texture = 0; texture < kTextureCount; ++texture) {
                initial[texture] = texture % 5 == 4 ? 0 : UINT32_MAX;
                initialHits[texture] = texture + 7;
            }
            auto expected = initial;
            auto expectedHits = initialHits;
            for (uint32_t lane = 0; lane < lanes; ++lane) {
                uint32_t texture = 0;
                if (pattern == 1) { texture = lane % 2; }
                if (pattern == 2 || pattern == 4 || pattern == 8) { texture = lane % 3; }
                if (pattern == 3) { texture = lane % 64; }
                if (pattern == 7) { texture = ((lane * 1664525u + 1013904223u) >> 16) % 11; }
                const bool active = pattern == 4 ? lane % 5 == 1 : pattern == 5 ? lane % 32 == 31 : pattern != 6;
                const uint32_t mip = (lane * 7 + lane / 32) & 15;
                inputData[lane] = {texture, mip, uint32_t(active), 0};
                if (active) {
                    for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
                        expected[texture] = std::min(expected[texture], (mip + iteration) & 15);
                        ++expectedHits[texture];
                    }
                }
            }
            write(*inputUpload, inputData.data(), kInputBytes);
            write(*feedbackUpload, initial.data(), kFeedbackBytes);
            write(*hitsUpload, initialHits.data(), kFeedbackBytes);
            {
                bench::GPUCommands gpu(*queue); requireWaveFeedback(gpu.initialize(*device), "Input commands");
                gpu.commands->hostWriteBarrier();
                requireWaveFeedback(gpu.commands->copyBuffer(*inputUploadSlice, *inputSlice), "Upload input");
                const MemoryBarrierDesc barrier{.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
                requireWaveFeedback(gpu.commands->synchronize({.memory = {&barrier, 1}}), "Input visibility");
                requireWaveFeedback(gpu.submitAndWait(), "Input completion");
            }
            ParameterWriter writer(*device, registry);
            const TextureFeedbackWaveParams params{writer.bufferSpan<UInt4>(inputs.get()), writer.bufferSpan<uint32_t>(feedback.get()), writer.bufferSpan<uint32_t>(hitsBuffer.get()), lanes, iterations};
            auto encoded = writer.encode(params, kWaveFeedbackABI, ParameterTransport::InlinePush);
            requireWaveFeedback(encoded, "Parameters");
            std::array<PreparedComputeDispatch, 2> dispatches;
            for (uint32_t side = 0; side < 2; ++side) {
                auto prepared = kernels[side].prepareDispatch(*encoded, (lanes + 63) / 64);
                requireWaveFeedback(prepared, "Prepare dispatch"); dispatches[side] = std::move(*prepared);
            }
            constexpr std::array order{0u, 1u, 1u, 0u};
            for (uint32_t batch = 0; batch < (benchmark ? 5u : 1u); ++batch) {
                for (uint32_t position = 0; position < (benchmark ? 4u : 2u); ++position) {
                    const uint32_t side = order[position];
                    if (timestamps) { requireWaveFeedback(timestamps->reset(0, 2), "Reset timestamps"); }
                    bench::GPUCommands gpu(*queue); requireWaveFeedback(gpu.initialize(*device), "Dispatch commands");
                    gpu.commands->hostWriteBarrier();
                    const MemoryBarrierDesc reuse{.before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
                    requireWaveFeedback(gpu.commands->synchronize({.memory = {&reuse, 1}}), "Reset visibility");
                    requireWaveFeedback(gpu.commands->copyBuffer(*feedbackUploadSlice, *feedbackSlice), "Reset feedback");
                    requireWaveFeedback(gpu.commands->copyBuffer(*hitsUploadSlice, *hitsSlice), "Reset hits");
                    const MemoryBarrierDesc compute{.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
                    requireWaveFeedback(gpu.commands->synchronize({.memory = {&compute, 1}}), "Feedback visibility");
                    if (timestamps) { requireWaveFeedback(gpu.commands->writeTimestamp(*timestamps, 0, PipelineStageBits::AllCommands), "Begin timestamp"); }
                    requireWaveFeedback(dispatches[side].record(*gpu.commands), "Dispatch");
                    if (timestamps) { requireWaveFeedback(gpu.commands->writeTimestamp(*timestamps, 1, PipelineStageBits::AllCommands), "End timestamp"); }
                    const MemoryBarrierDesc transfer{.before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                    requireWaveFeedback(gpu.commands->synchronize({.memory = {&transfer, 1}}), "Readback visibility");
                    requireWaveFeedback(gpu.commands->copyBuffer(*feedbackSlice, *readbackSlice), "Readback copy");
                    requireWaveFeedback(gpu.commands->copyBuffer(*hitsSlice, *hitsReadbackSlice), "Hits readback copy");
                    requireWaveFeedback(gpu.submitAndWait(), "Completion");
                    readback->invalidate();
                    const auto* mapped = static_cast<const uint32_t*>(readback->map()); requireWaveFeedback(mapped != nullptr, "Readback map");
                    std::array<uint32_t, kTextureCount> actual, actualHits;
                    std::memcpy(actual.data(), mapped, kFeedbackBytes); readback->unmap();
                    hitsReadback->invalidate();
                    auto* hitsMapped = hitsReadback->map(); requireWaveFeedback(hitsMapped != nullptr, "Hits map");
                    std::memcpy(actualHits.data(), hitsMapped, kFeedbackBytes); hitsReadback->unmap();
                    for (uint32_t word = 0; word < actual.size(); ++word) {
                        requireWaveFeedback(actualHits[word] == expectedHits[word], std::string(kPatternNames[pattern]) + " hit mismatch at texture " + std::to_string(word));
                        requireWaveFeedback(actual[word] == expected[word], std::string(kPatternNames[pattern]) + " " + entries[side] +
                            " mismatch at word " + std::to_string(word) + ": " + std::to_string(actual[word]) + " != " + std::to_string(expected[word]));
                    }
                    if (timestamps) {
                        std::array<TimestampQueryResult, 2> times;
                        requireWaveFeedback(timestamps->readResults(0, times), "Read timestamps");
                        requireWaveFeedback(times[0].available && times[1].available, "Unavailable timestamps");
                        samples.push_back({{"pattern", kPatternNames[pattern]}, {"batch", batch}, {"order", position},
                            {"side", side ? "production" : "reference"}, {"warmup", batch == 0}, {"lanes", lanes},
                            {"iterations", iterations}, {"gpu_ms", timestamps->durationMilliseconds(times[0].value, times[1].value)}, {"correct", true}});
                    }
                }
            }
        }
        if (benchmark) {
            std::ofstream report(context.outputDirectory / "TextureFeedbackWaveTiming.json");
            report << bench::Json{{"scope", "isolated compute feedback dispatch; no texture sampling or ray queries"},
                {"validation", false}, {"warmup_dispatches_per_pattern", 4}, {"measured_abba_batches_per_pattern", 4},
                {"samples", samples}}.dump(2);
        }
        return RHITestResult::pass(benchmark ? "Nine patterns: exact readback for all ABBA dispatches; timings are microbenchmark evidence only" :
            "Nine patterns: per-lane and production min/hit counts match CPU oracle, including sparse/tail lanes and cross-wave contention");
    } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
}

class TextureFeedbackWaveTest final : public RHITest
{
public:
    TextureFeedbackWaveTest() { type = RHITestType::Rendering; name = "texture_feedback_wave"; }
    RHITestResult run(RHITestContext& context) override { return runWaveFeedback(context, false); }
};
METALLIC_REGISTER_RHI_TEST(TextureFeedbackWaveTest);

class TextureFeedbackWaveBenchmark final : public RHITest
{
public:
    TextureFeedbackWaveBenchmark() { type = RHITestType::Rendering; name = "texture_feedback_wave_benchmark"; }
    RHITestResult run(RHITestContext& context) override
    {
        const auto* enabled = std::getenv("METALLIC_RUN_TEXTURE_FEEDBACK_WAVE_BENCHMARK");
        if (!enabled || std::string_view(enabled) != "1" || context.enableValidation) {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_TEXTURE_FEEDBACK_WAVE_BENCHMARK=1 and disable validation");
        }
        return runWaveFeedback(context, true);
    }
};
METALLIC_REGISTER_RHI_TEST(TextureFeedbackWaveBenchmark);

class TextureFeedbackWaveHistogramTest final : public RHITest
{
public:
    TextureFeedbackWaveHistogramTest() { type = RHITestType::Rendering; name = "texture_feedback_wave_histogram"; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            constexpr uint32_t kBuckets = 64u;
            constexpr uint32_t kHistWords = 4u + 2u * kBuckets;
            constexpr uint32_t kTotalHitWords = kTextureCount + kHistWords;
            bench::TestDevice device;
            requireWaveFeedback(bench::createTestDevice(context, {.applicationName = "Texture feedback wave histogram",
                .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
                .transform([&](auto value) { device = std::move(value); }), "Device");
            auto* queue = device->getQueue(QueueType::Graphics);
            if (!device->capabilities().shaderMaximalReconvergence || !device->capabilities().computeSubgroupBallotArithmetic) {
                return RHITestResult::skip("Shader maximal reconvergence unavailable for wave feedback histogram");
            }
            ResourceRegistry registry;
            requireWaveFeedback(registry.initialize(*device), "Registry");
            constexpr uint32_t kMaximumLanes = 4096u;
            constexpr uint64_t kInputBytes = kMaximumLanes * sizeof(UInt4);
            constexpr uint64_t kMipBytes = kTextureCount * sizeof(uint32_t);
            constexpr uint64_t kHitsBytes = kTotalHitWords * sizeof(uint32_t);
            std::unique_ptr<Buffer> inputUpload, mipUpload, hitsUpload, inputs, mipBuf, hitsBuf, mipReadback, hitsReadback;
            auto allocate = [&](uint64_t bytes, MemoryLocation memory, BufferUsageBits usage, auto& target) {
                requireWaveFeedback(device->createBuffer({.size = bytes, .usage = usage, .memoryLocation = memory})
                    .transform([&](auto value) { target = std::move(value); }), "Buffer");
            };
            allocate(kInputBytes, MemoryLocation::HostUpload, BufferUsageBits::TransferSource, inputUpload);
            allocate(kMipBytes, MemoryLocation::HostUpload, BufferUsageBits::TransferSource, mipUpload);
            allocate(kHitsBytes, MemoryLocation::HostUpload, BufferUsageBits::TransferSource, hitsUpload);
            allocate(kInputBytes, MemoryLocation::Device, BufferUsageBits::Storage | BufferUsageBits::TransferDestination, inputs);
            allocate(kMipBytes, MemoryLocation::Device, BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination, mipBuf);
            allocate(kHitsBytes, MemoryLocation::Device, BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination, hitsBuf);
            allocate(kMipBytes, MemoryLocation::HostReadback, BufferUsageBits::TransferDestination, mipReadback);
            allocate(kHitsBytes, MemoryLocation::HostReadback, BufferUsageBits::TransferDestination, hitsReadback);
            auto inputUploadSlice = inputUpload->slice(), inputSlice = inputs->slice();
            auto mipUploadSlice = mipUpload->slice(), mipSlice = mipBuf->slice(), mipReadbackSlice = mipReadback->slice();
            auto hitsUploadSlice = hitsUpload->slice(), hitsSlice = hitsBuf->slice(), hitsReadbackSlice = hitsReadback->slice();
            requireWaveFeedback(inputUploadSlice && inputSlice && mipUploadSlice && mipSlice && mipReadbackSlice &&
                hitsUploadSlice && hitsSlice && hitsReadbackSlice, "Histogram buffer slices");
            auto write = [&](Buffer& buffer, const void* data, size_t bytes) {
                auto* mapped = buffer.map(); requireWaveFeedback(mapped != nullptr, "Upload map");
                std::memcpy(mapped, data, bytes); buffer.flush(); buffer.unmap();
            };
            std::string log;
            const SlangMacroDefine macros[] = {
                {"METALLIC_TEXTURE_FEEDBACK_WAVE", "1"},
                {"METALLIC_TEXTURE_FEEDBACK_WAVE_HISTOGRAM", "1"},
            };
            const char* capabilities[] = {"spvMaximalReconvergenceKHR"};
            const auto shader = compileSlangShaderToSpirv({.moduleName = "TextureFeedbackWaveProbe",
                .entryPointName = "textureFeedbackWaveProduction", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                .capabilities = capabilities, .macroDefines = macros}, {.enableDiskCache = false}, log);
            requireWaveFeedback(shader, "Compile histogram probe: " + log);
            ComputeKernel kernel;
            requireWaveFeedback(kernel.initialize(*device, {.spirv = shader->spirv,
                .parameters = parameterAbi<TextureFeedbackWaveParams>(kWaveFeedbackABI, ParameterTransport::InlinePush)}, log), "Kernel: " + log);

            for (uint32_t pattern = 0; pattern < kPatternNames.size(); ++pattern) {
                const uint32_t lanes = pattern == 8 ? 37u : 4093u;
                const uint32_t iterations = 3u;
                std::vector<UInt4> inputData(kMaximumLanes);
                std::array<uint32_t, kTextureCount> initialMip{};
                std::array<uint32_t, kTotalHitWords> initialHits{};
                for (uint32_t texture = 0; texture < kTextureCount; ++texture) {
                    initialMip[texture] = texture % 5 == 4 ? 0u : UINT32_MAX;
                    initialHits[texture] = texture + 7u;
                }
                auto expectedMip = initialMip;
                auto expectedHits = initialHits;
                for (uint32_t lane = 0; lane < lanes; ++lane) {
                    uint32_t texture = 0;
                    if (pattern == 1) { texture = lane % 2; }
                    if (pattern == 2 || pattern == 4 || pattern == 8) { texture = lane % 3; }
                    if (pattern == 3) { texture = lane % 64; }
                    if (pattern == 7) { texture = ((lane * 1664525u + 1013904223u) >> 16) % 11; }
                    const bool active = pattern == 4 ? lane % 5 == 1 : pattern == 5 ? lane % 32 == 31 : pattern != 6;
                    const uint32_t mip = (lane * 7 + lane / 32) & 15;
                    inputData[lane] = {texture, mip, uint32_t(active), 0};
                    if (active) {
                        for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
                            expectedMip[texture] = std::min(expectedMip[texture], (mip + iteration) & 15);
                            ++expectedHits[texture];
                        }
                    }
                }
                write(*inputUpload, inputData.data(), kInputBytes);
                write(*mipUpload, initialMip.data(), kMipBytes);
                write(*hitsUpload, initialHits.data(), kHitsBytes);
                ParameterWriter writer(*device, registry);
                const TextureFeedbackWaveParams params{
                    writer.bufferSpan<UInt4>(inputs.get()),
                    writer.bufferSpan<uint32_t>(mipBuf.get()),
                    writer.bufferSpan<uint32_t>(hitsBuf.get()),
                    lanes, iterations};
                auto encoded = writer.encode(params, kWaveFeedbackABI, ParameterTransport::InlinePush);
                requireWaveFeedback(encoded, "Parameters");
                auto dispatch = kernel.prepareDispatch(*encoded, (lanes + 63) / 64);
                requireWaveFeedback(dispatch, "Prepare dispatch");
                bench::GPUCommands gpu(*queue); requireWaveFeedback(gpu.initialize(*device), "Commands");
                gpu.commands->hostWriteBarrier();
                requireWaveFeedback(gpu.commands->copyBuffer(*inputUploadSlice, *inputSlice), "Upload input");
                requireWaveFeedback(gpu.commands->copyBuffer(*mipUploadSlice, *mipSlice), "Reset mip");
                requireWaveFeedback(gpu.commands->copyBuffer(*hitsUploadSlice, *hitsSlice), "Reset hits");
                const MemoryBarrierDesc compute{.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
                requireWaveFeedback(gpu.commands->synchronize({.memory = {&compute, 1}}), "Compute visibility");
                requireWaveFeedback(dispatch->record(*gpu.commands), "Dispatch");
                const MemoryBarrierDesc transfer{.before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                requireWaveFeedback(gpu.commands->synchronize({.memory = {&transfer, 1}}), "Readback visibility");
                requireWaveFeedback(gpu.commands->copyBuffer(*mipSlice, *mipReadbackSlice), "Readback mip");
                requireWaveFeedback(gpu.commands->copyBuffer(*hitsSlice, *hitsReadbackSlice), "Readback hits");
                requireWaveFeedback(gpu.submitAndWait(), "Completion");

                mipReadback->invalidate();
                const auto* mipMapped = static_cast<const uint32_t*>(mipReadback->map());
                requireWaveFeedback(mipMapped != nullptr, "Mip map");
                std::array<uint32_t, kTextureCount> actualMip{};
                std::memcpy(actualMip.data(), mipMapped, kMipBytes);
                mipReadback->unmap();
                hitsReadback->invalidate();
                const auto* hitsMapped = static_cast<const uint32_t*>(hitsReadback->map());
                requireWaveFeedback(hitsMapped != nullptr, "Hits map");
                std::array<uint32_t, kTotalHitWords> actualHits{};
                std::memcpy(actualHits.data(), hitsMapped, kHitsBytes);
                hitsReadback->unmap();

                for (uint32_t word = 0; word < kTextureCount; ++word) {
                    requireWaveFeedback(actualMip[word] == expectedMip[word], std::string(kPatternNames[pattern]) + " mip mismatch");
                    requireWaveFeedback(actualHits[word] == expectedHits[word], std::string(kPatternNames[pattern]) + " hit mismatch");
                }
                const uint32_t* hist = actualHits.data() + kTextureCount;
                const uint32_t subgroup = hist[3];
                if (pattern == 6) {
                    requireWaveFeedback(hist[0] == 0 && hist[1] == 0 && hist[2] == 0, "Empty pattern must record zero histogram waves");
                    continue;
                }
                requireWaveFeedback(subgroup > 0 && subgroup <= 64u && (64u % subgroup == 0), "Valid subgroup size");
                uint32_t expWaves = 0, expLanes = 0, expIters = 0;
                std::array<uint32_t, kBuckets> expKeyBuckets{}, expLaneBuckets{};
                const uint32_t numGroups = (lanes + 63u) / 64u;
                for (uint32_t g = 0; g < numGroups; ++g) {
                    for (uint32_t wBase = 0; wBase < 64u; wBase += subgroup) {
                        uint32_t activeCount = 0;
                        uint64_t keyMask = 0;
                        for (uint32_t l = 0; l < subgroup; ++l) {
                            const uint32_t idx = g * 64u + wBase + l;
                            if (idx < lanes && inputData[idx][2] != 0u) {
                                ++activeCount;
                                keyMask |= (uint64_t(1) << inputData[idx][0]);
                            }
                        }
                        if (activeCount > 0) {
                            uint32_t distinct = 0;
                            for (uint64_t m = keyMask; m != 0; m &= m - 1) { ++distinct; }
                            expWaves += iterations;
                            expLanes += activeCount * iterations;
                            expIters += distinct * iterations;
                            expKeyBuckets[std::min(distinct, kBuckets) - 1u] += iterations;
                            expLaneBuckets[std::min(activeCount, kBuckets) - 1u] += iterations;
                        }
                    }
                }
                requireWaveFeedback(hist[0] == expWaves, std::string(kPatternNames[pattern]) + " waveCalls mismatch");
                requireWaveFeedback(hist[1] == expLanes, std::string(kPatternNames[pattern]) + " laneCalls mismatch");
                requireWaveFeedback(hist[2] == expIters, std::string(kPatternNames[pattern]) + " waveIterations mismatch");
                for (uint32_t b = 0; b < kBuckets; ++b) {
                    requireWaveFeedback(hist[4u + b] == expKeyBuckets[b],
                        std::string(kPatternNames[pattern]) + " distinctKeyWaves mismatch at bucket " + std::to_string(b));
                    requireWaveFeedback(hist[4u + kBuckets + b] == expLaneBuckets[b],
                        std::string(kPatternNames[pattern]) + " activeLaneWaves mismatch at bucket " + std::to_string(b));
                }
            }
            return RHITestResult::pass("Nine patterns: per-wave distinct-key and active-lane histogram tail matches exact CPU subgroup oracle");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(TextureFeedbackWaveHistogramTest);
} // namespace
} // namespace metallic::tests
