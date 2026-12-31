#include "RHITest.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace metallic::tests {
namespace {

using namespace render;

constexpr uint32_t kTaaTestWidth = 32;
constexpr uint32_t kTaaTestHeight = 32;

uint16_t floatToHalf(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) { return uint16_t(sign); }
        mant |= 0x800000u;
        const uint32_t shift = uint32_t(14 - exp);
        return uint16_t(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return uint16_t(sign | 0x7c00u);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

float halfToFloat(uint16_t h)
{
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct SyntheticFrameData {
    std::vector<uint16_t> colorRgba16f;   // W * H * 4
    std::vector<uint16_t> motionRg16f;    // W * H * 2
    std::vector<float> depthR32f;         // W * H
    bool motionConsumed = false;
    bool depthConsumed = false;
};

SyntheticFrameData* gActiveSyntheticFrame = nullptr;

class TemporalAASyntheticProducerPass final : public ComputePass {
public:
    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        RenderPassReflection r;
        auto& color = r.addTextureOutput("color")
            .texture2D(context.width, context.height)
            .storageWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        color.format = Format::RGBA16Sfloat;
        color.colorEncoding = DisplayColorEncoding::SceneLinear;
        color.usage = color.usage | TextureUsageBits::TransferDestination | TextureUsageBits::Sampled;
        color.stageAccess(RenderGraphResourceAccess::TextureTransferWrite);

        auto& motion = r.addTextureOutput("motionVectors")
            .texture2D(context.width, context.height)
            .storageWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        motion.format = Format::RG16Sfloat;
        motion.usage = motion.usage | TextureUsageBits::TransferDestination | TextureUsageBits::Sampled;
        motion.stageAccess(RenderGraphResourceAccess::TextureTransferWrite);

        auto& depth = r.addTextureOutput("depth")
            .texture2D(context.width, context.height)
            .storageWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        depth.format = Format::R32Sfloat;
        depth.usage = depth.usage | TextureUsageBits::TransferDestination | TextureUsageBits::Sampled;
        depth.stageAccess(RenderGraphResourceAccess::TextureTransferWrite);
        return r;
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr) {
            log = "TemporalAASyntheticProducerPass requires a device";
            return makeError(Error::InvalidArgument);
        }
        device_ = context.device;
        width_ = context.width;
        height_ = context.height;
        const auto makeUpload = [&](uint64_t bytes, std::unique_ptr<Buffer>& out) {
            return device_->createBuffer({
                .size = bytes,
                .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
            }).transform([&](auto value) { out = std::move(value); });
        };
        if (auto r = makeUpload(uint64_t(width_) * height_ * 8u, colorUpload_); !r) { return r; }
        if (auto r = makeUpload(uint64_t(width_) * height_ * 4u, motionUpload_); !r) { return r; }
        if (auto r = makeUpload(uint64_t(width_) * height_ * 4u, depthUpload_); !r) { return r; }
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        if (gActiveSyntheticFrame == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        gActiveSyntheticFrame->motionConsumed = context.isOutputConsumed("motionVectors");
        gActiveSyntheticFrame->depthConsumed = context.isOutputConsumed("depth");

        const auto uploadToBuffer = [](Buffer& buffer, const void* src, uint64_t bytes) -> Result<> {
            void* mapped = buffer.map();
            if (mapped == nullptr) { return makeError(Error::Failure); }
            std::memcpy(mapped, src, size_t(bytes));
            buffer.flush({0, bytes});
            buffer.unmap();
            return {};
        };
        const uint64_t colorBytes = uint64_t(width_) * height_ * 8u;
        const uint64_t motionBytes = uint64_t(width_) * height_ * 4u;
        const uint64_t depthBytes = uint64_t(width_) * height_ * 4u;
        if (auto r = uploadToBuffer(*colorUpload_, gActiveSyntheticFrame->colorRgba16f.data(), colorBytes); !r) { return r; }
        if (auto r = uploadToBuffer(*motionUpload_, gActiveSyntheticFrame->motionRg16f.data(), motionBytes); !r) { return r; }
        if (auto r = uploadToBuffer(*depthUpload_, gActiveSyntheticFrame->depthR32f.data(), depthBytes); !r) { return r; }

        const auto colorTex = context.outputTexture("color");
        const auto motionTex = context.outputTexture("motionVectors");
        const auto depthTex = context.outputTexture("depth");
        const std::array uses{
            RenderGraphStageUse{"color", RenderGraphResourceAccess::TextureTransferWrite},
            RenderGraphStageUse{"motionVectors", RenderGraphResourceAccess::TextureTransferWrite},
            RenderGraphStageUse{"depth", RenderGraphResourceAccess::TextureTransferWrite},
        };
        const RenderGraphStage stages[] = {
            {"Upload synthetic TAA inputs", uses, [&](CommandBuffer& cmd) -> Result<> {
                auto cSlice = colorUpload_->slice({0, colorBytes});
                auto mSlice = motionUpload_->slice({0, motionBytes});
                auto dSlice = depthUpload_->slice({0, depthBytes});
                if (!cSlice || !mSlice || !dSlice) { return makeError(Error::InvalidArgument); }
                if (auto r = cmd.copyBufferToTexture({.texture = colorTex.texture(), .buffer = *cSlice,
                        .width = width_, .height = height_}); !r) { return r; }
                if (auto r = cmd.copyBufferToTexture({.texture = motionTex.texture(), .buffer = *mSlice,
                        .width = width_, .height = height_}); !r) { return r; }
                return cmd.copyBufferToTexture({.texture = depthTex.texture(), .buffer = *dSlice,
                    .width = width_, .height = height_});
            }},
        };
        return context.executeStages(stages);
    }

private:
    Device* device_ = nullptr;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    std::unique_ptr<Buffer> colorUpload_;
    std::unique_ptr<Buffer> motionUpload_;
    std::unique_ptr<Buffer> depthUpload_;
};

void registerTemporalAATestPass()
{
    static const bool registered = registerRenderGraphPassType(
        "TemporalAASyntheticProducerPass",
        "Synthetic RGBA16F/RG16F/R32F fixture for Temporal AA GPU tests",
        []() { return std::make_unique<TemporalAASyntheticProducerPass>(); });
    (void)registered;
}

Result<std::vector<std::array<float, 4>>> readbackRgba16fOutput(
    RHITestContext& context,
    RenderGraphExecutor& executor,
    const char* outputName,
    uint32_t width,
    uint32_t height)
{
    const auto* res = executor.outputResource(outputName);
    if (res == nullptr || res->texture == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t bytes = uint64_t(width) * height * 8u;
    std::unique_ptr<Buffer> readback;
    if (auto r = context.device.createBuffer({
            .size = bytes,
            .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback,
        }).transform([&](auto v) { readback = std::move(v); }); !r) {
        return makeError(r.error());
    }
    bench::GPUCommands capture(context.graphicsQueue);
    auto slice = readback->slice({0, bytes});
    if (!slice || !capture.initialize(context.device)) {
        return makeError(Error::Failure);
    }
    if (auto r = executor.transitionOutput(*capture.commands, outputName, ResourceState::TransferSource); !r) {
        return makeError(r.error());
    }
    if (auto r = capture.commands->copyTextureToBuffer({
            .texture = res->texture,
            .buffer = *slice,
            .width = width,
            .height = height,
        }); !r) {
        return makeError(r.error());
    }
    const BufferBarrierDesc hostBarrier{
        .buffer = readback.get(),
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::Host, AccessBits::HostRead},
    };
    if (auto r = capture.commands->synchronize({.buffers = {&hostBarrier, 1}}); !r) {
        return makeError(r.error());
    }
    if (auto r = capture.submitAndWait(); !r) {
        return makeError(r.error());
    }
    readback->invalidate();
    const void* mapped = readback->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    const auto* halfs = static_cast<const uint16_t*>(mapped);
    std::vector<std::array<float, 4>> pixels(size_t(width) * height);
    for (size_t i = 0; i < pixels.size(); ++i) {
        for (size_t c = 0; c < 4; ++c) {
            pixels[i][c] = halfToFloat(halfs[i * 4 + c]);
        }
    }
    readback->unmap();
    return pixels;
}

void fillUniformFrame(
    SyntheticFrameData& frame,
    std::array<float, 4> rgba,
    std::array<float, 2> mv = {0.0f, 0.0f},
    float depth = 0.5f)
{
    const size_t count = size_t(kTaaTestWidth) * kTaaTestHeight;
    frame.colorRgba16f.resize(count * 4);
    frame.motionRg16f.resize(count * 2);
    frame.depthR32f.assign(count, depth);
    const std::array<uint16_t, 4> hRgba{
        floatToHalf(rgba[0]), floatToHalf(rgba[1]), floatToHalf(rgba[2]), floatToHalf(rgba[3])};
    const std::array<uint16_t, 2> hMv{floatToHalf(mv[0]), floatToHalf(mv[1])};
    for (size_t i = 0; i < count; ++i) {
        for (size_t c = 0; c < 4; ++c) { frame.colorRgba16f[i * 4 + c] = hRgba[c]; }
        frame.motionRg16f[i * 2 + 0] = hMv[0];
        frame.motionRg16f[i * 2 + 1] = hMv[1];
    }
}

void setPixel(
    SyntheticFrameData& frame,
    uint32_t x,
    uint32_t y,
    std::array<float, 4> rgba,
    std::array<float, 2> mv,
    float depth)
{
    const size_t idx = size_t(y) * kTaaTestWidth + x;
    for (size_t c = 0; c < 4; ++c) { frame.colorRgba16f[idx * 4 + c] = floatToHalf(rgba[c]); }
    frame.motionRg16f[idx * 2 + 0] = floatToHalf(mv[0]);
    frame.motionRg16f[idx * 2 + 1] = floatToHalf(mv[1]);
    frame.depthR32f[idx] = depth;
}

class TemporalAAConvergenceMotionResetTest final : public RHITest {
public:
    TemporalAAConvergenceMotionResetTest()
    {
        type = RHITestType::Rendering;
        name = "temporal_aa_convergence_motion_and_reset";
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires bindlessDescriptorHeap");
        }
        registerTemporalAATestPass();

        RenderGraph graph;
        graph.setName("TemporalAAValidationGraph");
        graph.addNode("TemporalAASyntheticProducerPass", "Producer");
        const auto* taaNode = graph.addNode("TemporalAAPass", "TAA", {
            {"enabled", true},
            {"preExposedHdr", true},
            {"blendAlpha", 0.12},
            {"varianceGamma", 1.25},
            {"motionRejection", 0.65},
            {"resetSerial", 0},
        });
        if (taaNode == nullptr) {
            return RHITestResult::fail("Failed to add TemporalAAPass node");
        }
        const uint32_t taaNodeId = taaNode->id;
        graph.addEdge("Producer.color", "TAA.inputColor");
        graph.addEdge("Producer.motionVectors", "TAA.motionVectors");
        graph.addEdge("Producer.depth", "TAA.depth");
        graph.markOutput("TAA.color");

        RenderGraphExecutor executor;
        std::string log;
        if (!executor.compile(context.device, graph, kTaaTestWidth, kTaaTestHeight, log)) {
            return RHITestResult::fail("TemporalAAPass graph compile failed: " + log);
        }

        SyntheticFrameData frame;
        struct FrameGuard { ~FrameGuard() { gActiveSyntheticFrame = nullptr; } } guard;
        gActiveSyntheticFrame = &frame;
        const RenderGraphSubmitDesc submit{.graphicsQueue = &context.graphicsQueue};
        const size_t centerIdx = size_t(16) * kTaaTestWidth + 16;

        // Phase A: Static subpixel checkerboard alternation (simulates Halton jitter + rotating voxel IGN).
        // Alternating phase on a 1px checkerboard keeps both dark/bright samples inside every 3x3 neighborhood.
        float prevEvenG = 0.0f;
        float lastDelta = 0.0f;
        for (uint32_t f = 0; f < 10; ++f) {
            fillUniformFrame(frame, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}, 0.25f);
            for (uint32_t y = 0; y < kTaaTestHeight; ++y) {
                for (uint32_t x = 0; x < kTaaTestWidth; ++x) {
                    const bool bright = ((x + y + f) & 1u) == 0u;
                    const float g = bright ? 0.80f : 0.20f;
                    setPixel(frame, x, y, {g * 0.5f, g, g * 0.4f, 1.0f}, {0.0f, 0.0f}, 0.25f);
                }
            }
            if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                (void)context.device.waitIdle();
                return RHITestResult::fail("Phase A frame execution failed at frame " + std::to_string(f));
            }
            auto pixels = readbackRgba16fOutput(context, executor, "TAA.color", kTaaTestWidth, kTaaTestHeight);
            if (!pixels) { return RHITestResult::fail("Phase A readback failed"); }
            for (const auto& p : *pixels) {
                if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
                    return RHITestResult::fail("Phase A produced non-finite pixel");
                }
            }
            const float centerG = (*pixels)[centerIdx][1];
            if (f == 0 && std::abs(centerG - 0.80f) > 0.01f) {
                return RHITestResult::fail("Frame 0 did not pass through cleanly: got " + std::to_string(centerG));
            }
            if (f > 0) {
                lastDelta = std::abs(centerG - prevEvenG);
            }
            prevEvenG = centerG;
        }
        // Raw input alternates between 0.20 and 0.80 (delta = 0.60). Temporal AA must converge well below 0.20.
        if (lastDelta >= 0.20f || prevEvenG < 0.30f || prevEvenG > 0.70f) {
            return RHITestResult::fail("Static temporal convergence failed: lastG=" +
                std::to_string(prevEvenG) + ", lastDelta=" + std::to_string(lastDelta));
        }

        // Phase B: Moving foreground bar with 3x3 depth dilation + anti-ghosting on vacated background.
        // Frame N places foreground strip at x in [10..15] (depth 0.1), Frame N+1 moves it to [12..17]
        // with motion = (-2 / W, 0) (prevUv = currUv + mv).
        const auto buildMovingStrip = [&](int stripX, float mvX) {
            fillUniformFrame(frame, {0.05f, 0.05f, 0.05f, 1.0f}, {0.0f, 0.0f}, 0.90f);
            for (uint32_t y = 8; y < 24; ++y) {
                for (int x = stripX; x < stripX + 6; ++x) {
                    setPixel(frame, uint32_t(x), y, {0.20f, 0.90f, 0.20f, 1.0f}, {mvX, 0.0f}, 0.10f);
                }
            }
        };
        buildMovingStrip(10, 0.0f);
        if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
            (void)context.device.waitIdle();
            return RHITestResult::fail("Phase B seed frame failed");
        }
        const float stripMvU = -2.0f / float(kTaaTestWidth);
        buildMovingStrip(12, stripMvU);
        if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
            (void)context.device.waitIdle();
            return RHITestResult::fail("Phase B moved frame failed");
        }
        auto movedPixels = readbackRgba16fOutput(context, executor, "TAA.color", kTaaTestWidth, kTaaTestHeight);
        if (!movedPixels) { return RHITestResult::fail("Phase B readback failed"); }
        // Strip center (x=15, y=16) must retain bright green foliage signal via motion reprojection.
        const float stripCenterG = (*movedPixels)[size_t(16) * kTaaTestWidth + 15][1];
        // Vacated background (x=10, y=16) must immediately clamp away stale bright green history.
        const float vacatedBgG = (*movedPixels)[size_t(16) * kTaaTestWidth + 10][1];
        if (stripCenterG < 0.75f || vacatedBgG > 0.15f) {
            return RHITestResult::fail("Motion reprojection / anti-ghosting check failed: stripG=" +
                std::to_string(stripCenterG) + ", vacatedBgG=" + std::to_string(vacatedBgG));
        }

        // Phase C: History reset via resetSerial must discard stale history on the exact reset frame.
        if (!graph.setNodeRuntimeProperty(taaNodeId, "resetSerial", 1) || !executor.syncRuntimeProperties(graph)) {
            return RHITestResult::fail("Failed to sync resetSerial runtime property");
        }
        fillUniformFrame(frame, {0.90f, 0.10f, 0.10f, 1.0f}, {0.0f, 0.0f}, 0.50f);
        if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
            (void)context.device.waitIdle();
            return RHITestResult::fail("Phase C reset frame failed");
        }
        auto resetPixels = readbackRgba16fOutput(context, executor, "TAA.color", kTaaTestWidth, kTaaTestHeight);
        if (!resetPixels) { return RHITestResult::fail("Phase C readback failed"); }
        const auto& rp = (*resetPixels)[centerIdx];
        if (std::abs(rp[0] - 0.90f) > 0.01f || std::abs(rp[1] - 0.10f) > 0.01f) {
            return RHITestResult::fail("History reset did not snap immediately: got R=" +
                std::to_string(rp[0]) + ", G=" + std::to_string(rp[1]));
        }

        return RHITestResult::pass("TemporalAAPass converged static alternating subpixels (delta=" +
            std::to_string(lastDelta) + "), tracked moving foreground without vacated-background ghosting, and reset history cleanly");
    }
};

class TemporalAADisabledZeroCopyTest final : public RHITest {
public:
    TemporalAADisabledZeroCopyTest()
    {
        type = RHITestType::Rendering;
        name = "temporal_aa_pass_disabled_zero_copy_passthrough";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTemporalAATestPass();

        auto directPass = builtin_pass::createTemporalAAPass();
        if (!directPass || !directPass->supportsFrameOverlap() || directPass->supportsExternalFrameOverlap()) {
            return RHITestResult::fail("TemporalAAPass frame-overlap contract mismatch");
        }

        RenderGraph graph;
        graph.addNode("TemporalAASyntheticProducerPass", "Producer");
        graph.addNode("TemporalAAPass", "TAA", {{"enabled", false}, {"preExposedHdr", true}});
        graph.addEdge("Producer.color", "TAA.inputColor");
        graph.addEdge("Producer.motionVectors", "TAA.motionVectors");
        graph.addEdge("Producer.depth", "TAA.depth");
        graph.markOutput("TAA.color");

        RenderGraphExecutor executor;
        std::string log;
        if (!executor.compile(context.device, graph, kTaaTestWidth, kTaaTestHeight,
                RenderGraphCompileOptions{.enableTextureAliasing = true}, log)) {
            return RHITestResult::fail("Disabled TemporalAAPass compile failed: " + log);
        }
        const auto* prod = executor.outputResource("Producer.color");
        const auto* out = executor.outputResource("TAA.color");
        if (!prod || !out || prod->texture != out->texture) {
            return RHITestResult::fail("Disabled TemporalAAPass did not zero-copy pass-through color");
        }

        SyntheticFrameData frame;
        fillUniformFrame(frame, {0.4f, 0.6f, 0.2f, 1.0f});
        struct FrameGuard { ~FrameGuard() { gActiveSyntheticFrame = nullptr; } } guard;
        gActiveSyntheticFrame = &frame;
        if (!executor.execute({.graphicsQueue = &context.graphicsQueue}) ||
            !executor.waitForSubmittedWork(5'000'000'000ull)) {
            (void)context.device.waitIdle();
            return RHITestResult::fail("Disabled TemporalAAPass execution failed");
        }
        if (frame.motionConsumed || frame.depthConsumed) {
            return RHITestResult::fail("Disabled TemporalAAPass did not prune unused motion/depth inputs");
        }
        return RHITestResult::pass("Disabled TemporalAAPass zero-copy aliased color and pruned motionVectors/depth");
    }
};

class DLSSSRTemporalAAFallbackContractTest final : public RHITest {
public:
    DLSSSRTemporalAAFallbackContractTest()
    {
        type = RHITestType::Rendering;
        name = "dlss_sr_temporal_aa_fallback_contract";
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires bindlessDescriptorHeap");
        }
        const bool dlssSrSupported = vulkan::deviceCapabilities(context.device).streamlineDlssSr;
        if (dlssSrSupported) {
            return RHITestResult::skip("Device supports hardware DLSS-SR; fallback TAA path only activates when DLSS-SR is unavailable");
        }
        registerTemporalAATestPass();

        RenderGraph graph;
        graph.addNode("TemporalAASyntheticProducerPass", "Producer");
        const auto* dlssNode = graph.addNode("StreamlineDLSSSRPass", "DLSSSR", {
            {"mode", "Quality"},
            {"fallbackToInput", true},
            {"temporalAAFallback", true},
            {"preExposedHdr", true},
            {"exportOutputGuides", true},
            {"taaBlendAlpha", 0.10},
        });
        if (dlssNode == nullptr) {
            return RHITestResult::fail("Failed to add StreamlineDLSSSRPass");
        }
        const uint32_t dlssId = dlssNode->id;
        graph.addEdge("Producer.color", "DLSSSR.inputColor");
        graph.addEdge("Producer.motionVectors", "DLSSSR.motionVectors");
        graph.addEdge("Producer.depth", "DLSSSR.depth");
        graph.markOutput("DLSSSR.color");

        RenderGraphExecutor executor;
        std::string log;
        if (!executor.compile(context.device, graph, kTaaTestWidth, kTaaTestHeight,
                RenderGraphCompileOptions{.enableTextureAliasing = true}, log)) {
            return RHITestResult::fail("StreamlineDLSSSRPass TAA fallback compile failed: " + log);
        }
        const auto* prod = executor.outputResource("Producer.color");
        const auto* out = executor.outputResource("DLSSSR.color");
        if (!prod || !out || prod->texture == out->texture) {
            return RHITestResult::fail("Active TAA fallback unexpectedly bypassed color via zero-copy alias");
        }

        SyntheticFrameData frame;
        struct FrameGuard { ~FrameGuard() { gActiveSyntheticFrame = nullptr; } } guard;
        gActiveSyntheticFrame = &frame;
        const RenderGraphSubmitDesc submit{.graphicsQueue = &context.graphicsQueue};
        const size_t centerIdx = size_t(16) * kTaaTestWidth + 16;

        // Frame 0: checkerboard phase 0 (center = 0.80)
        for (uint32_t f = 0; f < 2; ++f) {
            fillUniformFrame(frame, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}, 0.25f);
            for (uint32_t y = 0; y < kTaaTestHeight; ++y) {
                for (uint32_t x = 0; x < kTaaTestWidth; ++x) {
                    const float g = (((x + y + f) & 1u) == 0u) ? 0.80f : 0.20f;
                    setPixel(frame, x, y, {g * 0.5f, g, g * 0.5f, 1.0f}, {0.0f, 0.0f}, 0.25f);
                }
            }
            if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                (void)context.device.waitIdle();
                return RHITestResult::fail("DLSSSR TAA fallback execution failed on frame " + std::to_string(f));
            }
        }
        if (!frame.motionConsumed || !frame.depthConsumed) {
            return RHITestResult::fail("Active DLSSSR TAA fallback did not keep motionVectors/depth alive");
        }
        auto frame1Pixels = readbackRgba16fOutput(context, executor, "DLSSSR.color", kTaaTestWidth, kTaaTestHeight);
        if (!frame1Pixels) { return RHITestResult::fail("DLSSSR TAA fallback readback failed"); }
        // Frame 1 raw center input was 0.20, frame 0 history was 0.80; with blendAlpha=0.10 output must stay well above 0.50.
        const float resolvedG = (*frame1Pixels)[centerIdx][1];
        if (resolvedG < 0.50f || resolvedG > 0.78f) {
            return RHITestResult::fail("DLSSSR TAA fallback did not temporally blend frame 0 history: got G=" +
                std::to_string(resolvedG));
        }

        // Turning temporalAAFallback=false must immediately restore zero-copy passthrough & guide pruning.
        graph.setNodeRuntimeProperty(dlssId, "temporalAAFallback", false);
        if (!executor.compile(context.device, graph, kTaaTestWidth, kTaaTestHeight,
                RenderGraphCompileOptions{.enableTextureAliasing = true}, log)) {
            return RHITestResult::fail("DLSSSR fallback-off recompile failed: " + log);
        }
        const auto* prodOff = executor.outputResource("Producer.color");
        const auto* outOff = executor.outputResource("DLSSSR.color");
        if (!prodOff || !outOff || prodOff->texture != outOff->texture) {
            return RHITestResult::fail("Disabling temporalAAFallback did not restore zero-copy color passthrough");
        }
        fillUniformFrame(frame, {0.3f, 0.7f, 0.3f, 1.0f});
        if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
            (void)context.device.waitIdle();
            return RHITestResult::fail("DLSSSR fallback-off execution failed");
        }
        if (frame.motionConsumed || frame.depthConsumed) {
            return RHITestResult::fail("Disabling temporalAAFallback did not prune unused motion/depth inputs");
        }

        return RHITestResult::pass("StreamlineDLSSSRPass auto-activated TAA fallback (frame1 G=" +
            std::to_string(resolvedG) + ") and restored zero-copy passthrough when temporalAAFallback=false");
    }
};

class TemporalAAFoliageAntiFlickerTest final : public RHITest {
public:
    TemporalAAFoliageAntiFlickerTest()
    {
        type = RHITestType::Rendering;
        name = "temporal_aa_subpixel_foliage_anti_flicker_convergence";
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires bindlessDescriptorHeap");
        }
        registerTemporalAATestPass();

        RenderGraph graph;
        graph.setName("TemporalAAFoliageAntiFlickerGraph");
        graph.addNode("TemporalAASyntheticProducerPass", "Producer");
        if (graph.addNode("TemporalAAPass", "TAA", {
                {"enabled", true},
                {"preExposedHdr", true},
                {"blendAlpha", 0.12},
                {"varianceGamma", 1.25},
                {"motionRejection", 0.65},
                {"resetSerial", 0},
            }) == nullptr) {
            return RHITestResult::fail("Failed to add TemporalAAPass node");
        }
        graph.addEdge("Producer.color", "TAA.inputColor");
        graph.addEdge("Producer.motionVectors", "TAA.motionVectors");
        graph.addEdge("Producer.depth", "TAA.depth");
        graph.markOutput("TAA.color");

        RenderGraphExecutor executor;
        std::string log;
        if (!executor.compile(context.device, graph, kTaaTestWidth, kTaaTestHeight, log)) {
            return RHITestResult::fail("TemporalAAFoliageAntiFlicker compile failed: " + log);
        }

        SyntheticFrameData frame;
        struct FrameGuard { ~FrameGuard() { gActiveSyntheticFrame = nullptr; } } guard;
        gActiveSyntheticFrame = &frame;
        const RenderGraphSubmitDesc submit{.graphicsQueue = &context.graphicsQueue};
        const size_t centerIdx = size_t(16) * kTaaTestWidth + 16;

        // Distant high-frequency foliage silhouette: alternating sub-pixel leaf (dark green,
        // depth 0.990) vs sky gap (bright sky, depth 0.9995) over 20 frames.
        const std::array<float, 4> leafColor{0.10f, 0.28f, 0.08f, 1.0f};
        const std::array<float, 4> skyColor{0.82f, 0.94f, 1.10f, 1.0f};
        constexpr float leafDepth = 0.990f;
        constexpr float skyDepth = 0.9995f;
        auto yccLuma = [](const std::array<float, 4>& c) {
            return 0.25f * c[0] + 0.50f * c[1] + 0.25f * c[2];
        };

        std::vector<float> tailLumas;
        tailLumas.reserve(8);
        float maxTailDelta = 0.0f;
        float prevLuma = 0.0f;
        for (uint32_t f = 0; f < 20; ++f) {
            fillUniformFrame(frame, skyColor, {0.0f, 0.0f}, skyDepth);
            for (uint32_t y = 0; y < kTaaTestHeight; ++y) {
                for (uint32_t x = 0; x < kTaaTestWidth; ++x) {
                    const bool isLeaf = ((x + y + f) & 1u) == 0u;
                    setPixel(frame, x, y, isLeaf ? leafColor : skyColor,
                        {0.0f, 0.0f}, isLeaf ? leafDepth : skyDepth);
                }
            }
            if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                (void)context.device.waitIdle();
                return RHITestResult::fail("Foliage flicker frame failed at frame " + std::to_string(f));
            }
            auto pixels = readbackRgba16fOutput(context, executor, "TAA.color", kTaaTestWidth, kTaaTestHeight);
            if (!pixels) { return RHITestResult::fail("Foliage flicker readback failed"); }
            for (const auto& p : *pixels) {
                if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
                    return RHITestResult::fail("Foliage anti-flicker produced non-finite output");
                }
            }
            const float luma = yccLuma((*pixels)[centerIdx]);
            if (f >= 12) {
                tailLumas.push_back(luma);
                maxTailDelta = std::max(maxTailDelta, std::abs(luma - prevLuma));
            }
            prevLuma = luma;
        }

        float meanLuma = 0.0f;
        for (float v : tailLumas) { meanLuma += v; }
        meanLuma /= float(tailLumas.size());
        float variance = 0.0f;
        for (float v : tailLumas) {
            const float d = v - meanLuma;
            variance += d * d;
        }
        variance /= float(tailLumas.size());

        // Raw peak-to-peak luma swing is ~0.76 (leaf 0.185 vs sky 0.950).
        // Naive alpha=0.12 EMA oscillates by ~0.097/frame (variance ~0.0023).
        // Metadata flicker suppression must hold max frame-to-frame delta well below 0.035
        // and temporal variance well below 0.0004 while converging between leaf and sky.
        if (maxTailDelta >= 0.035f || variance >= 0.0004f || meanLuma < 0.22f || meanLuma > 0.82f) {
            return RHITestResult::fail(
                "Distant foliage anti-flicker failed: meanLuma=" + std::to_string(meanLuma) +
                ", maxTailDelta=" + std::to_string(maxTailDelta) +
                ", variance=" + std::to_string(variance));
        }

        return RHITestResult::pass(
            "Distant foliage anti-flicker converged cleanly (meanLuma=" + std::to_string(meanLuma) +
            ", maxTailDelta=" + std::to_string(maxTailDelta) +
            ", variance=" + std::to_string(variance) + ")");
    }
};

class TemporalAADepthDisocclusionAndStaticStabilityTest final : public RHITest {
public:
    TemporalAADepthDisocclusionAndStaticStabilityTest()
    {
        type = RHITestType::Rendering;
        name = "temporal_aa_depth_disocclusion_and_static_hdr_stability";
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires bindlessDescriptorHeap");
        }
        registerTemporalAATestPass();

        RenderGraph graph;
        graph.setName("TemporalAADisocclusionAndStaticGraph");
        graph.addNode("TemporalAASyntheticProducerPass", "Producer");
        const auto* taaNode = graph.addNode("TemporalAAPass", "TAA", {
            {"enabled", true},
            {"preExposedHdr", true},
            {"blendAlpha", 0.09},
            {"varianceGamma", 1.25},
            {"motionRejection", 0.65},
            {"resetSerial", 0},
        });
        if (taaNode == nullptr) {
            return RHITestResult::fail("Failed to add TemporalAAPass node");
        }
        const uint32_t taaNodeId = taaNode->id;
        graph.addEdge("Producer.color", "TAA.inputColor");
        graph.addEdge("Producer.motionVectors", "TAA.motionVectors");
        graph.addEdge("Producer.depth", "TAA.depth");
        graph.markOutput("TAA.color");

        RenderGraphExecutor executor;
        std::string log;
        if (!executor.compile(context.device, graph, kTaaTestWidth, kTaaTestHeight, log)) {
            return RHITestResult::fail("TemporalAADisocclusionAndStatic compile failed: " + log);
        }

        SyntheticFrameData frame;
        struct FrameGuard { ~FrameGuard() { gActiveSyntheticFrame = nullptr; } } guard;
        gActiveSyntheticFrame = &frame;
        const RenderGraphSubmitDesc submit{.graphicsQueue = &context.graphicsQueue};

        // Part 1: Warm up a bright foreground occluder (depth 0.15) over a high-contrast
        // textured dark background (depth 0.92) for 10 frames so history age matures, then
        // remove the occluder with zero motion vector. Depth metadata must immediately
        // reject the stale bright foreground without ghosting even on textured backgrounds.
        const auto writeTexturedBackground = [&]() {
            fillUniformFrame(frame, {0.04f, 0.12f, 0.04f, 1.0f}, {0.0f, 0.0f}, 0.92f);
            for (uint32_t y = 0; y < kTaaTestHeight; ++y) {
                for (uint32_t x = 0; x < kTaaTestWidth; ++x) {
                    const bool brightPatch = ((x + y) & 1u) == 0u;
                    const std::array<float, 4> c = brightPatch
                        ? std::array<float, 4>{0.08f, 0.24f, 0.07f, 1.0f}
                        : std::array<float, 4>{0.02f, 0.06f, 0.02f, 1.0f};
                    setPixel(frame, x, y, c, {0.0f, 0.0f}, 0.92f);
                }
            }
        };
        for (uint32_t f = 0; f < 10; ++f) {
            writeTexturedBackground();
            for (uint32_t y = 10; y < 22; ++y) {
                for (uint32_t x = 10; x < 22; ++x) {
                    setPixel(frame, x, y, {1.60f, 0.10f, 0.10f, 1.0f}, {0.0f, 0.0f}, 0.15f);
                }
            }
            if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                (void)context.device.waitIdle();
                return RHITestResult::fail("Disocclusion warmup failed at frame " + std::to_string(f));
            }
        }
        // Frame 10: occluder vacates region (10..21, 10..21), exposing textured dark background.
        writeTexturedBackground();
        if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
            (void)context.device.waitIdle();
            return RHITestResult::fail("Disocclusion reveal frame failed");
        }
        auto revealedPixels = readbackRgba16fOutput(context, executor, "TAA.color", kTaaTestWidth, kTaaTestHeight);
        if (!revealedPixels) { return RHITestResult::fail("Disocclusion readback failed"); }
        const auto& centerRev = (*revealedPixels)[size_t(16) * kTaaTestWidth + 16];
        if (!std::isfinite(centerRev[0]) || !std::isfinite(centerRev[1]) || !std::isfinite(centerRev[2]) ||
            centerRev[0] > 0.25f) {
            return RHITestResult::fail(
                "Depth disocclusion failed to reject stale red foreground on textured background: got R=" +
                std::to_string(centerRev[0]) + ", G=" + std::to_string(centerRev[1]));
        }

        // Part 2: Reset and run 12 static HDR frames spanning deep shadow (0.001), midtone,
        // pure zero, and bright solar highlight (48.0). Verify 0 NaN/Inf and stable radiance.
        if (!graph.setNodeRuntimeProperty(taaNodeId, "resetSerial", 1) || !executor.syncRuntimeProperties(graph)) {
            return RHITestResult::fail("Failed to reset history before static HDR check");
        }
        for (uint32_t f = 0; f < 12; ++f) {
            fillUniformFrame(frame, {0.35f, 0.45f, 0.25f, 1.0f}, {0.0f, 0.0f}, 0.60f);
            for (uint32_t y = 4; y < 12; ++y) {
                for (uint32_t x = 4; x < 12; ++x) {
                    setPixel(frame, x, y, {48.0f, 40.0f, 32.0f, 1.0f}, {0.0f, 0.0f}, 0.9999f);
                }
            }
            for (uint32_t y = 20; y < 28; ++y) {
                for (uint32_t x = 20; x < 28; ++x) {
                    setPixel(frame, x, y, {0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}, 0.05f);
                }
            }
            if (!executor.execute(submit) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                (void)context.device.waitIdle();
                return RHITestResult::fail("Static HDR stability frame failed at frame " + std::to_string(f));
            }
        }
        auto staticPixels = readbackRgba16fOutput(context, executor, "TAA.color", kTaaTestWidth, kTaaTestHeight);
        if (!staticPixels) { return RHITestResult::fail("Static HDR readback failed"); }
        for (const auto& p : *staticPixels) {
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
                p[0] < 0.0f || p[1] < 0.0f || p[2] < 0.0f) {
                return RHITestResult::fail("Static HDR history produced non-finite or negative pixel");
            }
        }
        const auto& midPx = (*staticPixels)[size_t(16) * kTaaTestWidth + 16];
        const auto& sunPx = (*staticPixels)[size_t(8) * kTaaTestWidth + 8];
        if (std::abs(midPx[1] - 0.45f) > 0.02f || sunPx[0] < 40.0f || sunPx[0] > 56.0f) {
            return RHITestResult::fail("Static HDR radiance drifted: midG=" +
                std::to_string(midPx[1]) + ", sunR=" + std::to_string(sunPx[0]));
        }

        return RHITestResult::pass(
            "Depth disocclusion snapped cleanly on textured background (revR=" + std::to_string(centerRev[0]) +
            ") and 12 static HDR frames produced 0 NaN/Inf (midG=" + std::to_string(midPx[1]) +
            ", sunR=" + std::to_string(sunPx[0]) + ")");
    }
};

METALLIC_REGISTER_RHI_TEST(TemporalAAConvergenceMotionResetTest);
METALLIC_REGISTER_RHI_TEST(TemporalAADisabledZeroCopyTest);
METALLIC_REGISTER_RHI_TEST(DLSSSRTemporalAAFallbackContractTest);
METALLIC_REGISTER_RHI_TEST(TemporalAAFoliageAntiFlickerTest);
METALLIC_REGISTER_RHI_TEST(TemporalAADepthDisocclusionAndStaticStabilityTest);

} // namespace
} // namespace metallic::tests
