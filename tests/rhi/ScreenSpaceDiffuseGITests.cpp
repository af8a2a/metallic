#include "RHITest.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderView.h"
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

constexpr uint32_t kSsgiTestWidth = 64;
constexpr uint32_t kSsgiTestHeight = 64;
constexpr uint32_t kSsgiTestHalfWidth = (kSsgiTestWidth + 1u) / 2u;
constexpr uint32_t kSsgiTestHalfHeight = (kSsgiTestHeight + 1u) / 2u;

uint16_t ssgiTestFloatToHalf(float value)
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

float ssgiTestHalfToFloat(uint16_t h)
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

uint32_t ssgiTestPackBentNormal(float bx, float by, float bz)
{
    const auto pack11 = [](float v) -> uint32_t {
        const float u = std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f);
        return static_cast<uint32_t>(std::floor(u * 2047.0f + 0.5f));
    };
    const auto pack10 = [](float v) -> uint32_t {
        const float u = std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f);
        return static_cast<uint32_t>(std::floor(u * 1023.0f + 0.5f));
    };
    return (pack11(bx) << 21u) | (pack11(by) << 10u) | pack10(bz);
}

float ssgiTestLinearToReversedDeviceZ(float linearDepth, float zNear, float zFar)
{
    if (linearDepth <= 0.0f) { return 0.0f; }
    return std::clamp((zNear * zFar / linearDepth - zNear) / (zFar - zNear), 0.0f, 1.0f);
}

struct SsgiTestDepthRect {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    float linearDepth = 0.0f; // 0 = sky (deviceZ = 0)
};

struct SsgiTestFrameInput {
    std::vector<uint16_t> colorRgba16f;
    std::vector<uint16_t> normalRgba16f;
    std::vector<uint16_t> albedoRgba16f;
    std::vector<int8_t> normalRgba8Snorm;
    std::vector<uint8_t> albedoRgba8Unorm;
    std::vector<uint16_t> motionRg16f;
    std::vector<uint32_t> aoRawR32u;
    std::array<std::array<float, 4>, 9> skySH{};
    std::vector<SsgiTestDepthRect> depthRects;
    float hdrPreExposure = 1.0f;
};

SsgiTestFrameInput* gActiveSsgiFrame = nullptr;

class ScreenSpaceGISyntheticProducerPass final : public UnsafePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsExternalFrameOverlap() const override { return false; }

    RenderPassReflection reflect(const RenderGraphCompileContext& context) const override
    {
        const bool compactReceivers = compactReceiversEnabled();
        RenderPassReflection r;

        auto& color = r.addTextureOutput("color")
            .texture2D(context.width, context.height)
            .transferWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        color.format = Format::RGBA16Sfloat;
        color.colorEncoding = DisplayColorEncoding::SceneLinear;

        auto& depth = r.addTextureOutput("depth")
            .texture2D(context.width, context.height)
            .depthStencilWrite()
            .transient(RenderGraphInitialization::Clear);
        depth.format = Format::D32Sfloat;

        auto& normal = r.addTextureOutput("normal")
            .texture2D(context.width, context.height)
            .transferWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        normal.format = compactReceivers ? Format::RGBA8Snorm : Format::RGBA16Sfloat;

        auto& albedo = r.addTextureOutput("diffuseAlbedo")
            .texture2D(context.width, context.height)
            .transferWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        albedo.format = compactReceivers ? Format::RGBA8Unorm : Format::RGBA16Sfloat;

        auto& motion = r.addTextureOutput("motionVectors")
            .texture2D(context.width, context.height)
            .transferWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        motion.format = Format::RG16Sfloat;

        auto& aoRaw = r.addTextureOutput("shortRangeAORaw")
            .texture2D((context.width + 1u) / 2u, (context.height + 1u) / 2u)
            .transferWrite()
            .transient(RenderGraphInitialization::FullOverwrite);
        aoRaw.format = Format::R32Uint;
        aoRaw.matchOutputExtent = false;

        auto& shBuf = r.addBufferOutput("skyIrradianceSH")
            .buffer(9u * 16u, 16u)
            .shaderRead()
            .transient(RenderGraphInitialization::FullOverwrite);
        shBuf.memoryLocation = MemoryLocation::HostUpload;

        return r;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        if (auto* color = context.output("color"); color != nullptr && gActiveSsgiFrame != nullptr) {
            color->hdrPreExposure = gActiveSsgiFrame->hdrPreExposure;
            color->colorEncoding = DisplayColorEncoding::SceneLinear;
        }
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr) {
            log = "ScreenSpaceGISyntheticProducerPass requires a device";
            return makeError(Error::InvalidArgument);
        }
        device_ = context.device;
        width_ = context.width;
        height_ = context.height;
        halfWidth_ = (width_ + 1u) / 2u;
        halfHeight_ = (height_ + 1u) / 2u;
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        if (gActiveSsgiFrame == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        const auto* view = context.viewConstants();
        if (view == nullptr) {
            return makeError(Error::InvalidArgument);
        }

        auto& cmd = context.commandBuffer();
        const uint64_t colorBytes = uint64_t(width_) * height_ * 8u;
        const uint64_t motionBytes = uint64_t(width_) * height_ * 4u;
        const uint64_t aoBytes = uint64_t(halfWidth_) * halfHeight_ * 4u;
        const auto uploadTexture = [&](const char* name, const void* src, uint64_t bytes,
            uint32_t w, uint32_t h) -> Result<> {
            const auto tex = context.outputTexture(name);
            if (!tex.valid() || tex.texture() == nullptr) {
                return {};
            }
            std::unique_ptr<Buffer> buf;
            if (auto r = device_->createBuffer({
                    .size = bytes,
                    .usage = BufferUsageBits::TransferSource,
                    .memoryLocation = MemoryLocation::HostUpload,
                }).transform([&](auto v) { buf = std::move(v); }); !r) {
                return r;
            }
            void* mapped = buf->map();
            if (mapped == nullptr) { return makeError(Error::Failure); }
            std::memcpy(mapped, src, size_t(bytes));
            buf->flush({0, bytes});
            buf->unmap();
            std::shared_ptr<Buffer> shared(std::move(buf));
            if (auto r = cmd.retainResource(shared); !r) {
                return r;
            }
            auto slice = shared->slice({0, bytes});
            if (!slice) { return makeError(slice.error()); }
            return cmd.copyBufferToTexture({.texture = tex.texture(), .buffer = *slice, .width = w, .height = h});
        };

        const bool compactReceivers = compactReceiversEnabled();
        const uint64_t compactReceiverBytes = uint64_t(width_) * height_ * 4u;
        if (auto r = uploadTexture("color", gActiveSsgiFrame->colorRgba16f.data(), colorBytes, width_, height_); !r) { return r; }
        if (compactReceivers) {
            if (auto r = uploadTexture("normal", gActiveSsgiFrame->normalRgba8Snorm.data(), compactReceiverBytes, width_, height_); !r) { return r; }
            if (auto r = uploadTexture("diffuseAlbedo", gActiveSsgiFrame->albedoRgba8Unorm.data(), compactReceiverBytes, width_, height_); !r) { return r; }
        } else {
            if (auto r = uploadTexture("normal", gActiveSsgiFrame->normalRgba16f.data(), colorBytes, width_, height_); !r) { return r; }
            if (auto r = uploadTexture("diffuseAlbedo", gActiveSsgiFrame->albedoRgba16f.data(), colorBytes, width_, height_); !r) { return r; }
        }
        if (auto r = uploadTexture("motionVectors", gActiveSsgiFrame->motionRg16f.data(), motionBytes, width_, height_); !r) { return r; }
        if (auto r = uploadTexture("shortRangeAORaw", gActiveSsgiFrame->aoRawR32u.data(), aoBytes, halfWidth_, halfHeight_); !r) { return r; }

        const auto shOut = context.outputBuffer("skyIrradianceSH");
        if (shOut.valid() && shOut.buffer() != nullptr) {
            void* mapped = shOut.buffer()->map();
            if (mapped == nullptr) { return makeError(Error::Failure); }
            std::memcpy(mapped, gActiveSsgiFrame->skySH.data(), sizeof(gActiveSsgiFrame->skySH));
            shOut.buffer()->flush({0, sizeof(gActiveSsgiFrame->skySH)});
            shOut.buffer()->unmap();
        }

        const auto depthTex = context.outputTexture("depth");
        if (depthTex.valid() && depthTex.view() != nullptr) {
            const float zNear = view->current.clipOrtho[0];
            const float zFar = view->current.clipOrtho[1];
            RenderingAttachmentDesc skyClear{
                .view = depthTex.view(),
                .layout = TextureLayout::DepthStencilAttachment,
                .loadOp = LoadOp::Clear,
                .storeOp = StoreOp::Store,
                .clearDepth = 0.0f,
            };
            if (auto r = cmd.beginRendering({
                    .renderArea = {.x = 0, .y = 0, .width = width_, .height = height_},
                    .depthStencilAttachment = &skyClear,
                }); !r) { return r; }
            cmd.endRendering();
            for (const auto& rect : gActiveSsgiFrame->depthRects) {
                if (rect.width == 0u || rect.height == 0u) { continue; }
                RenderingAttachmentDesc rectClear{
                    .view = depthTex.view(),
                    .layout = TextureLayout::DepthStencilAttachment,
                    .loadOp = LoadOp::Clear,
                    .storeOp = StoreOp::Store,
                    .clearDepth = ssgiTestLinearToReversedDeviceZ(rect.linearDepth, zNear, zFar),
                };
                if (auto r = cmd.beginRendering({
                        .renderArea = {.x = int32_t(rect.x), .y = int32_t(rect.y),
                                       .width = rect.width, .height = rect.height},
                        .depthStencilAttachment = &rectClear,
                    }); !r) { return r; }
                cmd.endRendering();
            }
        }
        return {};
    }

private:
    bool compactReceiversEnabled() const
    {
        if (!properties().is_object()) { return false; }
        const auto it = properties().find("compactReceivers");
        return it != properties().end() && it->is_boolean() && it->get<bool>();
    }

    Device* device_ = nullptr;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t halfWidth_ = 0;
    uint32_t halfHeight_ = 0;
};

void registerSsgiTestProducerPass()
{
    static const bool registered = registerRenderGraphPassType(
        "ScreenSpaceGISyntheticProducerPass",
        "Synthetic G-buffer/HDR producer for ScreenSpaceDiffuseGIPass RHI tests",
        []() { return std::make_unique<ScreenSpaceGISyntheticProducerPass>(); });
    (void)registered;
}

void ssgiTestInitFrame(SsgiTestFrameInput& frame)
{
    const size_t fullCount = size_t(kSsgiTestWidth) * kSsgiTestHeight;
    const size_t halfCount = size_t(kSsgiTestHalfWidth) * kSsgiTestHalfHeight;
    frame.colorRgba16f.assign(fullCount * 4u, 0u);
    frame.normalRgba16f.assign(fullCount * 4u, 0u);
    frame.albedoRgba16f.assign(fullCount * 4u, 0u);
    frame.normalRgba8Snorm.assign(fullCount * 4u, 0);
    frame.albedoRgba8Unorm.assign(fullCount * 4u, 0u);
    frame.motionRg16f.assign(fullCount * 2u, 0u);
    frame.aoRawR32u.assign(halfCount, ssgiTestPackBentNormal(0.0f, 1.0f, 0.0f));
    frame.skySH = {};
    frame.depthRects.clear();
    frame.hdrPreExposure = 1.0f;
}

void ssgiTestSetPixel(
    SsgiTestFrameInput& frame,
    uint32_t x,
    uint32_t y,
    std::array<float, 4> color,
    std::array<float, 3> normal,
    std::array<float, 4> albedo,
    std::array<float, 2> motion = {0.0f, 0.0f})
{
    const size_t idx = size_t(y) * kSsgiTestWidth + x;
    for (size_t c = 0; c < 4u; ++c) {
        frame.colorRgba16f[idx * 4u + c] = ssgiTestFloatToHalf(color[c]);
        frame.albedoRgba16f[idx * 4u + c] = ssgiTestFloatToHalf(albedo[c]);
        frame.albedoRgba8Unorm[idx * 4u + c] = static_cast<uint8_t>(
            std::lround(std::clamp(albedo[c], 0.0f, 1.0f) * 255.0f));
    }
    frame.normalRgba16f[idx * 4u + 0u] = ssgiTestFloatToHalf(normal[0]);
    frame.normalRgba16f[idx * 4u + 1u] = ssgiTestFloatToHalf(normal[1]);
    frame.normalRgba16f[idx * 4u + 2u] = ssgiTestFloatToHalf(normal[2]);
    frame.normalRgba16f[idx * 4u + 3u] = ssgiTestFloatToHalf(0.0f);
    frame.normalRgba8Snorm[idx * 4u + 0u] = static_cast<int8_t>(std::lround(std::clamp(normal[0], -1.0f, 1.0f) * 127.0f));
    frame.normalRgba8Snorm[idx * 4u + 1u] = static_cast<int8_t>(std::lround(std::clamp(normal[1], -1.0f, 1.0f) * 127.0f));
    frame.normalRgba8Snorm[idx * 4u + 2u] = static_cast<int8_t>(std::lround(std::clamp(normal[2], -1.0f, 1.0f) * 127.0f));
    frame.normalRgba8Snorm[idx * 4u + 3u] = 0;
    frame.motionRg16f[idx * 2u + 0u] = ssgiTestFloatToHalf(motion[0]);
    frame.motionRg16f[idx * 2u + 1u] = ssgiTestFloatToHalf(motion[1]);
}

Result<std::vector<std::array<float, 4>>> ssgiTestReadbackRgba16f(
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
        for (size_t c = 0; c < 4u; ++c) {
            pixels[i][c] = ssgiTestHalfToFloat(halfs[i * 4u + c]);
        }
    }
    readback->unmap();
    return pixels;
}

// Test 1: Short-Range AO modulates ambient/sky Sky SH diffuse ONLY — direct sunlight is 100% preserved,
// open unoccluded flat surfaces have zero darkening, and materialAO < 1 crevices never go negative.
class ScreenSpaceDiffuseGIDirectSunAndSkySHTest final : public RHITest {
public:
    ScreenSpaceDiffuseGIDirectSunAndSkySHTest()
    {
        type = RHITestType::Rendering;
        name = "screen_space_diffuse_gi_direct_sun_and_sky_sh_ao";
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires bindlessDescriptorHeap");
        }
        registerSsgiTestProducerPass();

        RenderView view;
        view.setRenderResolution(kSsgiTestWidth, kSsgiTestHeight);
        view.setTemporalJitter(false);
        if (!view.setCamera({
                .eye = {0.0f, 1.5f, 6.0f},
                .center = {0.0f, 1.5f, 0.0f},
                .up = {0.0f, 1.0f, 0.0f},
                .fovDegrees = 55.0f,
                .nearPlane = 0.25f,
                .farPlane = 200.0f,
                .orthographic = false,
            })) {
            return RHITestResult::fail("Failed to set test camera");
        }

        RenderGraph graph;
        graph.setName("ScreenSpaceDiffuseGISkySHTestGraph");
        graph.addNode("ScreenSpaceGISyntheticProducerPass", "Producer");
        graph.addNode("ScreenSpaceDiffuseGIPass", "SSGI", {
            {"enabled", true},
            {"enableGI", false},
            {"aoStrength", 1.0},
            {"preExposedHdr", true},
        });
        graph.addEdge("Producer.color", "SSGI.sceneColor");
        graph.addEdge("Producer.depth", "SSGI.depth");
        graph.addEdge("Producer.normal", "SSGI.normal");
        graph.addEdge("Producer.diffuseAlbedo", "SSGI.diffuseAlbedo");
        graph.addEdge("Producer.motionVectors", "SSGI.motionVectors");
        graph.addEdge("Producer.shortRangeAORaw", "SSGI.shortRangeAORaw");
        graph.addEdge("Producer.skyIrradianceSH", "SSGI.skyIrradianceSH");
        graph.markOutput("SSGI.color");

        RenderGraphExecutor executor;
        executor.bindRenderView(&view);
        std::string log;
        if (!executor.compile(context.device, graph, kSsgiTestWidth, kSsgiTestHeight, log)) {
            return RHITestResult::fail("Compile failed: " + log);
        }

        SsgiTestFrameInput frame;
        ssgiTestInitFrame(frame);
        frame.hdrPreExposure = 0.5f;

        // Constant isotropic sky irradiance = (2.0, 2.5, 3.0) via L0 SH band: sh[0] = irr / 0.2820947918.
        constexpr float kY00 = 0.2820947918f;
        constexpr float kPi = 3.14159265358979323846f;
        const std::array<float, 3> skyIrr{2.0f, 2.5f, 3.0f};
        frame.skySH[0] = {skyIrr[0] / kY00, skyIrr[1] / kY00, skyIrr[2] / kY00, 0.0f};

        const std::array<float, 3> albedo{0.5f, 0.5f, 0.5f};
        const std::array<float, 3> skyOrig{
            skyIrr[0] * (albedo[0] / kPi) * frame.hdrPreExposure,
            skyIrr[1] * (albedo[1] / kPi) * frame.hdrPreExposure,
            skyIrr[2] * (albedo[2] / kPi) * frame.hdrPreExposure,
        };
        const std::array<float, 3> directSun{6.0f, 5.0f, 4.0f};
        const float testAO = 0.25f;
        // Analytical UE AOMultiBounce(0.5, 0.25):
        const float a = 2.0404f * 0.5f - 0.3324f;
        const float b = -4.7951f * 0.5f + 0.6417f;
        const float c = 2.7552f * 0.5f + 0.6903f;
        const float multiBounceAO = std::max(testAO, ((testAO * a + b) * testAO + c) * testAO);
        const std::array<float, 3> expectedSkyBent{
            skyOrig[0] * multiBounceAO,
            skyOrig[1] * multiBounceAO,
            skyOrig[2] * multiBounceAO,
        };

        // Top 8 rows: sky (depth = 0). Remaining 56 rows at uniform depth 10m split into 4 quadrants.
        frame.depthRects.push_back({0u, 8u, kSsgiTestWidth, kSsgiTestHeight - 8u, 10.0f});
        for (uint32_t y = 0; y < kSsgiTestHeight; ++y) {
            for (uint32_t x = 0; x < kSsgiTestWidth; ++x) {
                if (y < 8u) {
                    ssgiTestSetPixel(frame, x, y, {0.3f, 0.5f, 0.9f, 1.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f});
                    continue;
                }
                const bool rightHalf = x >= (kSsgiTestWidth / 2u);
                const bool bottomHalf = y >= 36u;
                std::array<float, 4> col{0.0f, 0.0f, 0.0f, 1.0f};
                if (!rightHalf && !bottomHalf) {
                    // Q0: Open sunlit surface (ao = 1.0 -> zero delta).
                    col = {directSun[0] + skyOrig[0], directSun[1] + skyOrig[1], directSun[2] + skyOrig[2], 1.0f};
                } else if (rightHalf && !bottomHalf) {
                    // Q1: Direct sunlit + contact AO (ao = 0.25 -> direct sun untouched, only sky modulated!).
                    col = {directSun[0] + skyOrig[0], directSun[1] + skyOrig[1], directSun[2] + skyOrig[2], 1.0f};
                } else if (!rightHalf && bottomHalf) {
                    // Q2: Shadowed crevice, materialAO = 1.0, ao = 0.25.
                    col = {skyOrig[0], skyOrig[1], skyOrig[2], 1.0f};
                } else {
                    // Q3: Shadowed crevice with baked materialAO = 0.4, ao = 0.25.
                    col = {0.4f * skyOrig[0], 0.4f * skyOrig[1], 0.4f * skyOrig[2], 1.0f};
                }
                ssgiTestSetPixel(frame, x, y, col, {0.0f, 1.0f, 0.0f}, {albedo[0], albedo[1], albedo[2], 1.0f});
            }
        }
        for (uint32_t hy = 0; hy < kSsgiTestHalfHeight; ++hy) {
            for (uint32_t hx = 0; hx < kSsgiTestHalfWidth; ++hx) {
                const bool q0 = (hx < kSsgiTestHalfWidth / 2u) && (hy < 18u);
                const float aoLen = q0 ? 1.0f : testAO;
                frame.aoRawR32u[size_t(hy) * kSsgiTestHalfWidth + hx] = ssgiTestPackBentNormal(0.0f, aoLen, 0.0f);
            }
        }

        struct FrameGuard { ~FrameGuard() { gActiveSsgiFrame = nullptr; } } guard;
        gActiveSsgiFrame = &frame;

        if (!executor.execute({.graphicsQueue = &context.graphicsQueue}) ||
            !executor.waitForSubmittedWork(5'000'000'000ull)) {
            (void)context.device.waitIdle();
            return RHITestResult::fail("Execution failed");
        }

        // Verify pre-exposed metadata propagated cleanly.
        const auto* outRes = executor.outputResource("SSGI.color");
        if (outRes == nullptr || std::abs(outRes->hdrPreExposure - frame.hdrPreExposure) > 1e-5f) {
            return RHITestResult::fail("hdrPreExposure metadata did not propagate cleanly through ScreenSpaceDiffuseGIPass");
        }

        auto pixels = ssgiTestReadbackRgba16f(context, executor, "SSGI.color", kSsgiTestWidth, kSsgiTestHeight);
        if (!pixels) { return RHITestResult::fail("Readback failed"); }

        for (const auto& p : *pixels) {
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
                p[0] < 0.0f || p[1] < 0.0f || p[2] < 0.0f) {
                return RHITestResult::fail("Non-finite or negative pixel in output");
            }
        }

        const auto px = [&](uint32_t x, uint32_t y) { return (*pixels)[size_t(y) * kSsgiTestWidth + x]; };

        // Sky pixel untouched.
        const auto skyPx = px(16, 4);
        if (std::abs(skyPx[0] - 0.3f) > 0.005f || std::abs(skyPx[2] - 0.9f) > 0.005f) {
            return RHITestResult::fail("Sky pixel was modified by SSGI/SRAO");
        }
        // Q0 (open sunlit, ao=1.0): zero darkening.
        const auto q0Px = px(12, 20);
        if (std::abs(q0Px[0] - (directSun[0] + skyOrig[0])) > 0.02f) {
            return RHITestResult::fail("Open sunlit Q0 pixel was unexpectedly darkened: got " + std::to_string(q0Px[0]));
        }
        // Q1 (direct sunlit + ao=0.25): directSun 100% preserved, only sky modulated!
        const auto q1Px = px(48, 20);
        const float expectedQ1R = directSun[0] + expectedSkyBent[0];
        if (q1Px[0] < directSun[0] || std::abs(q1Px[0] - expectedQ1R) > 0.03f) {
            return RHITestResult::fail("Direct sun Q1 darkened or wrong Sky SH delta: got " +
                std::to_string(q1Px[0]) + ", expected " + std::to_string(expectedQ1R));
        }
        // Q2 (shadowed crevice, materialAO=1.0, ao=0.25): exact multi-bounce Sky SH occlusion.
        const auto q2Px = px(12, 50);
        if (q2Px[0] >= skyOrig[0] * 0.85f || std::abs(q2Px[0] - expectedSkyBent[0]) > 0.02f) {
            return RHITestResult::fail("Shadowed crevice Q2 AO mismatch: got " +
                std::to_string(q2Px[0]) + ", expected " + std::to_string(expectedSkyBent[0]));
        }
        // Q3 (shadowed crevice, materialAO=0.4, ao=0.25): exact scaled occlusion, never crushed to 0.
        const auto q3Px = px(48, 50);
        const float expectedQ3R = 0.4f * expectedSkyBent[0];
        if (q3Px[0] <= 0.005f || std::abs(q3Px[0] - expectedQ3R) > 0.02f) {
            return RHITestResult::fail("MaterialAO crevice Q3 mismatch: got " +
                std::to_string(q3Px[0]) + ", expected " + std::to_string(expectedQ3R));
        }

        return RHITestResult::pass(
            "Direct sun 100% preserved, Sky SH bent-normal AO matched exact analytic reference across all 4 regimes");
    }
};

// Test 2: Full LumenShortRangeAOPass -> ScreenSpaceDiffuseGIPass chain with 1-bounce warm sunlit ground
// bounce into shadowed wall, firefly rejection, sky preservation, temporal accumulation, frame overlap (0 drains),
// and disabled zero-copy bypass.
class ScreenSpaceDiffuseGIBounceAndOverlapTest final : public RHITest {
public:
    ScreenSpaceDiffuseGIBounceAndOverlapTest()
    {
        type = RHITestType::Rendering;
        name = "screen_space_diffuse_gi_one_bounce_and_overlap";
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (!context.device.capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("Requires bindlessDescriptorHeap");
        }
        registerSsgiTestProducerPass();

        RenderView view;
        view.setRenderResolution(kSsgiTestWidth, kSsgiTestHeight);
        view.setTemporalJitter(false);
        if (!view.setCamera({
                .eye = {0.0f, 1.5f, 6.0f},
                .center = {0.0f, 1.0f, 0.0f},
                .up = {0.0f, 1.0f, 0.0f},
                .fovDegrees = 55.0f,
                .nearPlane = 0.25f,
                .farPlane = 200.0f,
                .orthographic = false,
            })) {
            return RHITestResult::fail("Failed to set L-corner camera");
        }

        RenderGraph graph;
        graph.setName("ScreenSpaceDiffuseGIBounceGraph");
        graph.addNode("ScreenSpaceGISyntheticProducerPass", "Producer", {
            {"compactReceivers", true},
        });
        graph.addNode("LumenShortRangeAOPass", "ShortRangeAO");
        graph.addNode("ScreenSpaceDiffuseGIPass", "SSGI", {
            {"enabled", true},
            {"enableGI", true},
            {"giIntensity", 1.0},
            {"aoStrength", 1.0},
            {"rayCount", 6},
            {"stepsPerRay", 10},
            {"maxTraceDistance", 24.0},
            {"maxScreenFraction", 0.35},
            {"thicknessMeters", 1.5},
            {"relativeThickness", 0.15},
            {"maxRayLuminance", 4.0},
            {"maxHistoryFrames", 8.0},
            {"preExposedHdr", true},
        });
        graph.addEdge("Producer.depth", "ShortRangeAO.depth");
        graph.addEdge("Producer.normal", "ShortRangeAO.normal");
        graph.addEdge("Producer.color", "SSGI.sceneColor");
        graph.addEdge("Producer.depth", "SSGI.depth");
        graph.addEdge("Producer.normal", "SSGI.normal");
        graph.addEdge("Producer.diffuseAlbedo", "SSGI.diffuseAlbedo");
        graph.addEdge("Producer.motionVectors", "SSGI.motionVectors");
        graph.addEdge("ShortRangeAO.shortRangeAORaw", "SSGI.shortRangeAORaw");
        graph.addEdge("Producer.skyIrradianceSH", "SSGI.skyIrradianceSH");
        graph.markOutput("SSGI.color");

        RenderGraphExecutor executor;
        executor.bindRenderView(&view);
        std::string log;
        if (!executor.compile(context.device, graph, kSsgiTestWidth, kSsgiTestHeight, log)) {
            return RHITestResult::fail("Compile failed: " + log);
        }

        SsgiTestFrameInput frame;
        ssgiTestInitFrame(frame);
        frame.hdrPreExposure = 1.0f;
        // Modest uniform cool sky SH so wall baseline stays dim and warm ground bounce stands out clearly.
        constexpr float kY00 = 0.2820947918f;
        frame.skySH[0] = {0.10f / kY00, 0.12f / kY00, 0.18f / kY00, 0.0f};

        // L-corner depth bands:
        // y in [0..7]: sky (depth 0)
        // y in [8..35]: shadowed vertical wall at 6.0 m
        // y in [36..49]: sunlit ground far band at 5.2 m
        // y in [50..63]: sunlit ground near band at 4.3 m
        frame.depthRects = {
            {0u, 8u, kSsgiTestWidth, 28u, 6.0f},
            {0u, 36u, kSsgiTestWidth, 14u, 5.2f},
            {0u, 50u, kSsgiTestWidth, 14u, 4.3f},
        };
        for (uint32_t y = 0; y < kSsgiTestHeight; ++y) {
            for (uint32_t x = 0; x < kSsgiTestWidth; ++x) {
                if (y < 8u) {
                    ssgiTestSetPixel(frame, x, y, {0.2f, 0.4f, 0.8f, 1.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f});
                } else if (y < 36u) {
                    // Shadowed wall tilted slightly down toward sunlit ground.
                    ssgiTestSetPixel(frame, x, y, {0.03f, 0.04f, 0.06f, 1.0f}, {0.0f, -0.35f, 0.9367f}, {0.65f, 0.65f, 0.65f, 1.0f});
                } else {
                    // Warm sunlit dirt/sand ground + one extreme firefly pixel to verify clamping.
                    const bool isFirefly = (x == 32u && y == 42u);
                    const std::array<float, 4> groundColor = isFirefly
                        ? std::array<float, 4>{400.0f, 400.0f, 400.0f, 1.0f}
                        : std::array<float, 4>{2.2f, 1.2f, 0.30f, 1.0f};
                    ssgiTestSetPixel(frame, x, y, groundColor, {0.0f, 1.0f, 0.0f}, {0.5f, 0.4f, 0.25f, 1.0f});
                }
            }
        }

        struct FrameGuard { ~FrameGuard() { gActiveSsgiFrame = nullptr; } } guard;
        gActiveSsgiFrame = &frame;

        HistoryResourceManager sharedHistory;
        if (!sharedHistory.initialize(context.device)) {
            return RHITestResult::fail("Failed to initialize HistoryResourceManager");
        }

        // Run 8 overlapped frames WITHOUT per-frame waits to prove 0 frame drains + full frame overlap!
        for (uint32_t f = 0; f < 8u; ++f) {
            if (!executor.execute({.graphicsQueue = &context.graphicsQueue, .historyResources = &sharedHistory})) {
                (void)context.device.waitIdle();
                return RHITestResult::fail("Overlapped execution failed at frame " + std::to_string(f));
            }
            const auto& stats = executor.executionStats();
            if (!stats.overlapBlockingPasses.empty()) {
                (void)executor.waitForSubmittedWork(5'000'000'000ull);
                return RHITestResult::fail("SSGI/SRAO graph blocked frame overlap: " + stats.overlapBlockingPasses.front());
            }
            if (f >= 1u && stats.drainReasonMask != 0u) {
                (void)executor.waitForSubmittedWork(5'000'000'000ull);
                return RHITestResult::fail("SSGI/SRAO graph drained prior frame with mask=" +
                    std::to_string(stats.drainReasonMask));
            }
        }
        if (!executor.waitForSubmittedWork(5'000'000'000ull)) {
            (void)context.device.waitIdle();
            return RHITestResult::fail("Final wait failed");
        }

        auto pixels = ssgiTestReadbackRgba16f(context, executor, "SSGI.color", kSsgiTestWidth, kSsgiTestHeight);
        if (!pixels) { return RHITestResult::fail("Readback failed"); }

        for (const auto& p : *pixels) {
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
                p[0] < 0.0f || p[1] < 0.0f || p[2] < 0.0f) {
                return RHITestResult::fail("Non-finite or negative pixel after 8-frame SSGI accumulation");
            }
        }

        // Sky untouched.
        const auto skyPx = (*pixels)[size_t(4) * kSsgiTestWidth + 32];
        if (std::abs(skyPx[0] - 0.2f) > 0.005f || std::abs(skyPx[2] - 0.8f) > 0.005f) {
            return RHITestResult::fail("Sky pixel altered by full SRAO+SSGI chain");
        }

        // Measure shadowed lower wall region directly above the warm sunlit ground.
        double wallSumR = 0.0;
        double wallSumG = 0.0;
        double wallSumB = 0.0;
        float wallMaxR = 0.0f;
        uint32_t wallCount = 0u;
        for (uint32_t y = 24u; y < 35u; ++y) {
            for (uint32_t x = 16u; x < 48u; ++x) {
                const auto& p = (*pixels)[size_t(y) * kSsgiTestWidth + x];
                wallSumR += p[0];
                wallSumG += p[1];
                wallSumB += p[2];
                wallMaxR = std::max(wallMaxR, p[0]);
                ++wallCount;
            }
        }
        const float meanR = float(wallSumR / double(wallCount));
        const float meanG = float(wallSumG / double(wallCount));
        const float meanB = float(wallSumB / double(wallCount));
        const float gainR = meanR - 0.03f;
        const float gainB = meanB - 0.06f;

        if (gainR < 0.02f || gainR <= gainB * 1.5f) {
            return RHITestResult::fail("Expected warm sunlit ground bounce on shadowed wall: meanRGB=(" +
                std::to_string(meanR) + "," + std::to_string(meanG) + "," + std::to_string(meanB) + ")");
        }
        if (wallMaxR > 3.5f) {
            return RHITestResult::fail("Firefly clamp failed on shadowed wall: maxR=" + std::to_string(wallMaxR));
        }

        // Verify disabled zero-copy pass-through.
        RenderGraph bypassGraph;
        bypassGraph.setName("ScreenSpaceDiffuseGIBypassGraph");
        bypassGraph.addNode("ScreenSpaceGISyntheticProducerPass", "Producer");
        bypassGraph.addNode("ScreenSpaceDiffuseGIPass", "SSGI", {
            {"enabled", false},
            {"preExposedHdr", true},
        });
        bypassGraph.addEdge("Producer.color", "SSGI.sceneColor");
        bypassGraph.addEdge("Producer.depth", "SSGI.depth");
        bypassGraph.addEdge("Producer.normal", "SSGI.normal");
        bypassGraph.addEdge("Producer.diffuseAlbedo", "SSGI.diffuseAlbedo");
        bypassGraph.markOutput("Producer.color");
        bypassGraph.markOutput("SSGI.color");

        RenderGraphExecutor bypassExec;
        bypassExec.bindRenderView(&view);
        if (!bypassExec.compile(context.device, bypassGraph, kSsgiTestWidth, kSsgiTestHeight, log)) {
            return RHITestResult::fail("Disabled bypass compile failed: " + log);
        }
        const auto* prodTex = bypassExec.outputResource("Producer.color");
        const auto* outTex = bypassExec.outputResource("SSGI.color");
        if (!prodTex || !outTex || prodTex->texture != outTex->texture) {
            return RHITestResult::fail("Disabled ScreenSpaceDiffuseGIPass did not zero-copy pass-through color");
        }

        return RHITestResult::pass(
            "8-frame overlapped SRAO+SSGI ran with 0 frame drains, warm bounce meanRGB=(" +
            std::to_string(meanR) + "," + std::to_string(meanG) + "," + std::to_string(meanB) +
            "), firefly clamped (maxR=" + std::to_string(wallMaxR) + "), and zero-copy bypass verified");
    }
};

METALLIC_REGISTER_RHI_TEST(ScreenSpaceDiffuseGIDirectSunAndSkySHTest);
METALLIC_REGISTER_RHI_TEST(ScreenSpaceDiffuseGIBounceAndOverlapTest);

} // namespace
} // namespace metallic::tests
