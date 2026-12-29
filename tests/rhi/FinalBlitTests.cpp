#include "RHITest.h"
#include "harness/Fixtures.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/GPUDrivenRaster.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <unordered_map>

namespace metallic::tests {
namespace {

class FinalBlitTestSource final : public render::RasterPass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        render::RenderPassReflection reflection;
        const bool useViewExtent = properties().value("useViewExtent", false);
        reflection.addTextureOutput("color").texture2D(
            useViewExtent ? context.width : 17, useViewExtent ? context.height : 9).format =
            properties().value("integer", false) ? render::Format::R32Uint : render::Format::RGBA16Sfloat;
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle color = context.outputTexture("color");
        render::RenderingAttachmentDesc attachment{
            .view = color.view(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{0.2f, 0.4f, 0.8f, 0.0f},
        };
        if (auto commandResult = context.commandBuffer().beginRendering(render::RenderingDesc{
            .renderArea = render::Rect{0, 0, context.width(), context.height()},
            .colorAttachments = {&attachment, 1},
        }); !commandResult) { return commandResult; }
        context.commandBuffer().endRendering();
        return {};
    }
};

class SunLensFlareExtentTestSource final : public render::RasterPass {
public:
    render::RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = render::RenderGraphSceneSource::World};
    }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        using namespace render;
        RenderPassReflection reflection;
        reflection.addTextureOutput("color").texture2D(1280, 720).colorWrite().format = Format::RGBA32Sfloat;
        auto& depth = reflection.addTextureOutput("depth").texture2D(853, 480).depthStencilWrite();
        depth.format = Format::D32Sfloat;
        depth.matchOutputExtent = false;
        auto& clouds = reflection.addTextureOutput("cloudTransmittance").texture2D(853, 480).storageWrite();
        clouds.format = Format::R32Sfloat;
        clouds.matchOutputExtent = false;
        reflection.addBufferOutput("rasterInfo").buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead().memoryLocation = MemoryLocation::HostUpload;
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext&) override { return {}; }
};

class SunLensFlareExtentTest final : public RHITest {
public:
    SunLensFlareExtentTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_sun_lens_flare_mixed_extents";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        // Model DLSS Quality's raster and HDR extents independently of SDK availability.
        registerRenderGraphPassType("SunLensFlareExtentTestSource", "Test source",
            [] { return std::make_unique<SunLensFlareExtentTestSource>(); });
        RenderGraph graph;
        graph.addNode("SunLensFlareExtentTestSource", "Source", {{"path", PROJECT_SOURCE_DIR "/Asset/Lumen/CornellBox.metallic_scene.json"}});
        graph.addNode("AutoExposurePass", "AutoExposure");
        graph.addNode("SunLensFlarePass", "SunLensFlare");
        graph.addNode("FinalBlitPass", "FinalBlit");
        const std::pair<const char*, const char*> edges[] = {
            {"Source.color", "AutoExposure.source"}, {"Source.depth", "SunLensFlare.depth"},
            {"Source.rasterInfo", "SunLensFlare.rasterInfo"}, {"Source.cloudTransmittance", "SunLensFlare.cloudTransmittance"},
            {"AutoExposure.color", "SunLensFlare.source"}, {"AutoExposure.exposure", "SunLensFlare.exposure"},
            {"SunLensFlare.color", "FinalBlit.source"},
        };
        for (const auto& [source, destination] : edges) {
            if (!graph.addEdge(source, destination)) { return RHITestResult::fail(std::string("Failed to connect ") + destination); }
        }
        bench::TestDevice device;
        const auto created = bench::createTestDevice(context, {.applicationName = "Solar Flare Extents Test",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); });
        if (!created) {
            return hasError(created, Error::Unsupported) ? RHITestResult::skip(toString(created)) : RHITestResult::fail(toString(created));
        }

        RenderView view;
        view.setRenderResolution(1280, 720);
        RenderGraphExecutor executor;
        executor.bindRenderView(&view);
        std::string log;
        if (!executor.compile(*device, graph, 1577, 887, log)) { return RHITestResult::fail(log); }
        const auto matches = [&](const char* field, uint32_t width, uint32_t height) {
            const auto* output = executor.outputResource(field);
            return output && output->desc.width == width && output->desc.height == height;
        };
        if (!matches("Source.depth", 853, 480) || !matches("Source.cloudTransmittance", 853, 480) ||
            !matches("SunLensFlare.sun", 214, 120) || !matches("SunLensFlare.blur", 214, 120) ||
            !matches("SunLensFlare.color", 1280, 720) || !matches("FinalBlit.color", 1577, 887)) {
            return RHITestResult::fail("Raster occlusion, flare intermediates, HDR composite and presentation must retain their extents");
        }
        return RHITestResult::pass();
    }
};

class FinalBlitGraphTest : public RHITest {
public:
    FinalBlitGraphTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_final_blit_contract";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraph graph;
        const uint32_t finalId = graph.addNode("FinalBlitPass", "FinalBlit")->id;
        std::string log;
        if (!graph.validate(log) || !graph.outputs().empty() ||
            graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("FinalBlit must work without marked outputs: " + log);
        }
        render::RenderGraph roundTrip;
        if (!render::deserializeRenderGraphFromString(render::serializeRenderGraphToString(graph), roundTrip, log) ||
            roundTrip.firstOutputName() != "FinalBlit.color" || !roundTrip.outputs().empty()) {
            return RHITestResult::fail("FinalBlit presentation did not survive serialization: " + log);
        }
        graph.addNode("ClearColorPass", "Source");
        graph.addEdge("Source.color", "FinalBlit.source");
        // No extraOutputs: the executor itself must retain the presentation root.
        bench::TestDevice device;
        const render::Result<> deviceResult = bench::createTestDevice(context, render::DeviceDesc{
            .applicationName = "FinalBlit Test",
            .enableValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true,
        }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!deviceResult) {
            return render::hasError(deviceResult, render::Error::Unsupported)
                ? RHITestResult::skip(toString(deviceResult))
                : RHITestResult::fail(toString(deviceResult));
        }
        render::RenderGraphExecutor executor;
        if (!executor.compile(*device, graph, 63, 37, log) ||
            executor.outputResource("FinalBlit.color") == nullptr ||
            executor.outputResource("Source.color") == nullptr) {
            return RHITestResult::fail("FinalBlit or its producer was culled: " + log);
        }
        const auto* output = executor.outputResource("FinalBlit.color");
        if (!render::hasFlag(output->desc.usage, render::TextureUsageBits::Sampled) ||
            !render::hasFlag(output->desc.usage, render::TextureUsageBits::TransferSource)) {
            return RHITestResult::fail("Automatic presentation lacks display/readback access");
        }
        graph.markOutput("Source.color");
        render::RenderView view;
        executor.bindRenderView(&view);
        for (const auto& extent : std::array<std::array<uint32_t, 2>, 4>{{
                {1920, 1080}, {2560, 1440}, {3840, 2160}, {853, 479}}}) {
            view.setRenderResolution(extent[0], extent[1]);
            if (executor.compiled()) { return RHITestResult::fail("Resolution change must require compilation"); }
            for (const auto& presentation : std::array<std::array<uint32_t, 2>, 2>{{{63, 37}, {91, 53}}}) {
                if (!executor.compile(*device, graph, presentation[0], presentation[1], log)) {
                    return RHITestResult::fail(log);
                }
                const auto& source = executor.outputResource("Source.color")->desc;
                const auto& final = executor.outputResource("FinalBlit.color")->desc;
                if (source.width != extent[0] || source.height != extent[1] ||
                    final.width != presentation[0] || final.height != presentation[1] ||
                    !executor.execute({.graphicsQueue = device->getQueue(render::QueueType::Graphics)}) ||
                    !executor.waitForSubmittedWork()) {
                    return RHITestResult::fail("Fixed render extent / actual FinalBlit extent or dispatch failed");
                }
            }
        }
        view.setAdaptiveResolution(true);
        if (executor.compiled()) { return RHITestResult::fail("Switching to adaptive size requires compilation"); }
        for (const auto& extent : std::array<std::array<uint32_t, 2>, 2>{{{317, 193}, {521, 299}}}) {
            if (!executor.compile(*device, graph, extent[0], extent[1], log)) {
                return RHITestResult::fail(log);
            }
            const auto& source = executor.outputResource("Source.color")->desc;
            const auto& final = executor.outputResource("FinalBlit.color")->desc;
            if (source.width != extent[0] || source.height != extent[1] ||
                final.width != extent[0] || final.height != extent[1] ||
                !executor.execute({.graphicsQueue = device->getQueue(render::QueueType::Graphics)}) ||
                !executor.waitForSubmittedWork()) {
                return RHITestResult::fail("Adaptive render and FinalBlit must follow the actual viewport");
            }
        }
        view.setRenderResolution(1920, 1080);
        if (!executor.compile(*device, graph, 521, 299, log) ||
            executor.outputResource("Source.color")->desc.width != 1920 ||
            executor.outputResource("FinalBlit.color")->desc.width != 521) {
            return RHITestResult::fail("Switching back to fixed resolution must restore independent extents");
        }
        if (graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("Legacy marked output overrides presentation");
        }
        graph.renameNode(finalId, "Present");
        if (graph.firstOutputName() != "Present.color" || !graph.validate(log)) {
            return RHITestResult::fail("Presentation rename broke graph: " + log);
        }
        const uint32_t duplicateId = graph.addNode("FinalBlitPass", "Duplicate")->id;
        if (graph.validate(log) || log.find("multiple presentation") == std::string::npos) {
            return RHITestResult::fail("Ambiguous presentation outputs were accepted");
        }
        graph.removeNode(duplicateId);
        graph.removeNode(finalId);
        if (!graph.validate(log) || graph.firstOutputName() != "Source.color") {
            return RHITestResult::fail("Removing FinalBlit did not restore legacy output");
        }
        return RHITestResult::pass();
    }
};

// The real scene exercises typed presentation alongside legacy resource-table passes.
// Keep this opt-in and bounded; do not substitute the much larger default scene.
class MiniZorahFinalBlitTest final : public RHITest {
public:
    MiniZorahFinalBlitTest() { type = RHITestType::Rendering; name = "minizorah_typed_final_blit_frames"; }
    RHITestResult run(RHITestContext& context) override
    {
        const char* enabled = std::getenv("METALLIC_TEST_MINIZORAH");
        if (!enabled || std::string_view(enabled) != "1") { return RHITestResult::skip("Set METALLIC_TEST_MINIZORAH=1"); }
        render::RenderSampleLoadResult sample;
        std::string log;
        if (!render::loadBuiltInRenderSample("gpu-driven-minizorah-vbuffer", sample, log)) {
            return RHITestResult::fail(log);
        }
        render::RenderGraphPreviewRenderer preview;
        auto result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false);
        if (!result) { return RHITestResult::fail(std::string("Preview initialization: ") + toString(result)); }
        for (uint32_t frame = 0; frame < 12; ++frame) {
            preview.setRecordingWorkerLimit(frame < 6 ? 1 : 4);
            const uint32_t width = frame >= 6 && frame < 10 ? 853 : 640;
            const uint32_t height = frame >= 6 && frame < 10 ? 479 : 360;
            result = preview.render(sample.graph, width, height, "FinalBlit.color");
            if (!result) {
                return RHITestResult::fail("MiniZorah frame " + std::to_string(frame) + ": " + toString(result) + ": " + preview.lastLog());
            }
            const auto& pixels = preview.pixels();
            if (pixels.size() != static_cast<size_t>(width) * height || std::all_of(pixels.begin(), pixels.end(),
                    [&](uint32_t pixel) { return pixel == pixels.front(); })) {
                return RHITestResult::fail("MiniZorah final display is empty or uniform");
            }
        }
        if (!saveRgba8Png(context.outputDirectory / "minizorah_typed_final_blit.png",
                reinterpret_cast<const uint8_t*>(preview.pixels().data()), 640, 360, log)) {
            return RHITestResult::fail(log);
        }
        return RHITestResult::pass("12 MiniZorah frames at fixed 1080P with presentation resize and 1/4 recording workers");
    }
};
METALLIC_REGISTER_RHI_TEST(MiniZorahFinalBlitTest);

class FinalBlitPixelsTest : public RHITest {
public:
    FinalBlitPixelsTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_final_blit_pixels";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::registerRenderGraphPassType("FinalBlitTestSource", "Test source",
            [] { return std::make_unique<FinalBlitTestSource>(); });
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, context.enableValidation);
        if (!result) {
            return RHITestResult::skip("Preview device unavailable: " + std::string(toString(result)));
        }
        render::RenderGraph graph;
        graph.addNode("FinalBlitPass", "FinalBlit");
        result = preview.render(graph, 63, 37);
        if (!result || !isUv(preview)) {
            return RHITestResult::fail("Unconnected FinalBlit did not display UV: " + preview.lastLog());
        }
        std::string log;
        if (!saveRgba8Png(context.outputDirectory / "final_blit_uv.png",
                reinterpret_cast<const uint8_t*>(preview.pixels().data()),
                preview.width(), preview.height(), log)) {
            return RHITestResult::fail(log);
        }

        graph.addNode("FinalBlitTestSource", "Source");
        const uint32_t edgeId = graph.addEdge("Source.color", "FinalBlit.source")->id;
        result = preview.render(graph, 63, 37);
        if (!result || preview.width() != 63 || preview.height() != 37 || !isSolid(preview)) {
            return RHITestResult::fail("Float RT blit/resize/opaque alpha failed: " + preview.lastLog());
        }
        if (!saveRgba8Png(context.outputDirectory / "final_blit_connected.png",
                reinterpret_cast<const uint8_t*>(preview.pixels().data()),
                preview.width(), preview.height(), log)) {
            return RHITestResult::fail(log);
        }
        result = preview.render(graph, 29, 19);
        if (!result || preview.width() != 29 || preview.height() != 19 || !isSolid(preview)) {
            return RHITestResult::fail("Connected FinalBlit viewport resize failed: " + preview.lastLog());
        }
        const uint32_t sourceId = graph.findNode("Source")->id;
        render::RenderView view;
        view.setRenderResolution(53, 31);
        preview.bindRenderView(&view);
        graph.setNodeProperties(sourceId, {{"useViewExtent", true}});
        for (const auto& presentation : std::array<std::array<uint32_t, 2>, 3>{{{29, 19}, {97, 61}, {1, 1}}}) {
            result = preview.render(graph, presentation[0], presentation[1]);
            if (!result || preview.width() != presentation[0] || preview.height() != presentation[1] || !isSolid(preview)) {
                return RHITestResult::fail("Fixed-resolution FinalBlit down/up/single-pixel scaling failed: " + preview.lastLog());
            }
        }
        // Changing a bound view alone must invalidate preview compilation.
        view.setRenderResolution(71, 43);
        result = preview.render(graph, 1, 1);
        if (!result || !isSolid(preview)) { return RHITestResult::fail("Live resolution change failed"); }
        preview.bindRenderView(nullptr);
        graph.setNodeProperties(sourceId, {{"integer", true}});
        result = preview.render(graph, 29, 19);
        if (!result || !isUv(preview)) {
            return RHITestResult::fail("Integer RT did not use UV fallback: " + preview.lastLog());
        }
        graph.removeEdge(edgeId);
        result = preview.render(graph, 29, 19);
        if (!result || !isUv(preview)) {
            return RHITestResult::fail("Disconnect did not restore UV: " + preview.lastLog());
        }
        graph.removeNode(sourceId);
        result = preview.render(graph, 1, 1);
        if (!result || !isUv(preview)) {
            return RHITestResult::fail("Single-pixel UV fallback failed: " + preview.lastLog());
        }
        graph.addNode("TriangleRasterPass", "Triangle");
        graph.addEdge("Triangle.color", "FinalBlit.source");
        constexpr uint32_t kSourceWidth = 17;
        constexpr uint32_t kSourceHeight = 9;
        view.setRenderResolution(kSourceWidth, kSourceHeight);
        preview.bindRenderView(&view);
        if (!preview.render(graph, kSourceWidth, kSourceHeight)) {
            return RHITestResult::fail("Area resize reference render failed: " + preview.lastLog());
        }
        const auto sourcePixels = preview.pixels();
        for (const auto& [width, height] : std::array<std::array<uint32_t, 2>, 3>{{{5, 4}, {5, 13}, {1, 1}}}) {
            if (!preview.render(graph, width, height) ||
                !matchesAreaResize(preview, sourcePixels, kSourceWidth, kSourceHeight)) {
                return RHITestResult::fail("FinalBlit area resize differs from the linear-light reference at " +
                    std::to_string(width) + "x" + std::to_string(height) + ": " + preview.lastLog());
            }
        }
        view.setRenderResolution(1920, 1080);
        result = preview.render(graph, 640, 360);
        if (!result || std::all_of(preview.pixels().begin(), preview.pixels().end(),
                [&](uint32_t pixel) { return pixel == preview.pixels().front(); })) {
            return RHITestResult::fail("Fixed 1080P raster presentation is empty or uniform");
        }
        const auto reference = preview.pixels();
        if (!preview.render(graph, 317, 193) || !preview.render(graph, 640, 360) ||
            preview.pixels() != reference) {
            return RHITestResult::fail("Presentation resize round trip changed the fixed-resolution raster image");
        }
        if (!saveRgba8Png(context.outputDirectory / "final_blit_fixed_1080p.png",
                reinterpret_cast<const uint8_t*>(preview.pixels().data()), 640, 360, log)) {
            return RHITestResult::fail(log);
        }
        view.setAdaptiveResolution(true);
        if (!preview.render(graph, 640, 360)) { return RHITestResult::fail(preview.lastLog()); }
        const auto adaptiveReference = preview.pixels();
        if (adaptiveReference.size() != 640 * 360 ||
            !preview.render(graph, 317, 193) || !preview.render(graph, 640, 360) ||
            preview.pixels() != adaptiveReference) {
            return RHITestResult::fail("Adaptive viewport resize round trip changed the raster image");
        }
        if (!saveRgba8Png(context.outputDirectory / "final_blit_adaptive.png",
                reinterpret_cast<const uint8_t*>(preview.pixels().data()), 640, 360, log)) {
            return RHITestResult::fail(log);
        }
        preview.bindRenderView(nullptr);
        return RHITestResult::pass();
    }

private:
    static bool channelNear(uint32_t pixel, uint32_t shift, float expected)
    {
        return std::abs(static_cast<int>((pixel >> shift) & 255u) -
            static_cast<int>(std::lround(expected * 255.0f))) <= 1;
    }

    static bool matchesAreaResize(const render::RenderGraphPreviewRenderer& preview,
        const std::vector<uint32_t>& source, uint32_t sourceWidth, uint32_t sourceHeight)
    {
        const auto coverage = [](uint32_t pixel, uint32_t sourceSize, uint32_t outputSize) {
            const double scale = double(sourceSize) / outputSize;
            if (sourceSize >= outputSize) {
                return std::array{pixel * scale, (pixel + 1u) * scale};
            }
            const double left = std::clamp((pixel + 0.5) * scale - 0.5, 0.0, double(sourceSize - 1u));
            return std::array{left, left + 1.0};
        };
        const auto overlap = [](uint32_t texel, const std::array<double, 2>& interval) {
            return std::max(0.0, std::min(double(texel + 1u), interval[1]) - std::max(double(texel), interval[0]));
        };
        for (uint32_t y = 0; y < preview.height(); ++y) {
            const auto rows = coverage(y, sourceHeight, preview.height());
            for (uint32_t x = 0; x < preview.width(); ++x) {
                const auto columns = coverage(x, sourceWidth, preview.width());
                std::array<double, 3> linear{};
                for (uint32_t row = 0; row < sourceHeight; ++row) {
                    for (uint32_t column = 0; column < sourceWidth; ++column) {
                        const double weight = overlap(row, rows) * overlap(column, columns);
                        const uint32_t pixel = source[size_t(row) * sourceWidth + column];
                        for (uint32_t channel = 0; channel < linear.size(); ++channel) {
                            const double v = ((pixel >> (8u * channel)) & 255u) / 255.0;
                            linear[channel] += weight * (v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4));
                        }
                    }
                }
                const uint32_t actual = preview.pixels()[size_t(y) * preview.width() + x];
                const double area = (rows[1] - rows[0]) * (columns[1] - columns[0]);
                for (uint32_t channel = 0; channel < linear.size(); ++channel) {
                    const double v = linear[channel] / area;
                    const double encoded = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
                    if (!channelNear(actual, 8u * channel, static_cast<float>(encoded))) { return false; }
                }
                if ((actual >> 24) != 255u) { return false; }
            }
        }
        return true;
    }

    static bool isUv(const render::RenderGraphPreviewRenderer& preview)
    {
        if (preview.pixels().size() != size_t(preview.width()) * preview.height()) {
            return false;
        }
        for (uint32_t y = 0; y < preview.height(); ++y) {
            for (uint32_t x = 0; x < preview.width(); ++x) {
                const uint32_t pixel = preview.pixels()[size_t(y) * preview.width() + x];
                if (!channelNear(pixel, 0, (x + 0.5f) / preview.width()) ||
                    !channelNear(pixel, 8, (y + 0.5f) / preview.height()) ||
                    (pixel & 0xffff0000u) != 0xff000000u) {
                    return false;
                }
            }
        }
        return true;
    }

    static bool isSolid(const render::RenderGraphPreviewRenderer& preview)
    {
        if (preview.pixels().empty()) {
            return false;
        }
        for (uint32_t pixel : preview.pixels()) {
            if (!channelNear(pixel, 0, 0.2f) || !channelNear(pixel, 8, 0.4f) ||
                !channelNear(pixel, 16, 0.8f) || (pixel >> 24) != 255u) {
                return false;
            }
        }
        return true;
    }
};

class FinalBlitPipelinesTest : public RHITest {
    enum class FocusDepth { None, Surface, Strands, StrandsAndTransparency };
    struct ExpectedPresentation {
        ExpectedPresentation(const char* source, bool fixedDisplay = false, bool solarFlare = false,
            bool fixedExposure = false, bool allowAuxiliaryOutputs = false, bool postDisplayNR = false)
            : source(source), fixedDisplay(fixedDisplay), solarFlare(solarFlare),
              fixedExposure(fixedExposure), allowAuxiliaryOutputs(allowAuxiliaryOutputs),
              postDisplayNR(postDisplayNR) {}
        ExpectedPresentation(const char* source, FocusDepth depth, bool allowAuxiliaryOutputs = false, bool postDisplayNR = false)
            : ExpectedPresentation(source, false, false, false, allowAuxiliaryOutputs, postDisplayNR)
        {
            focusDepth = depth;
        }

        std::string_view source;
        bool fixedDisplay;
        bool solarFlare;
        bool fixedExposure;
        bool allowAuxiliaryOutputs;
        bool postDisplayNR;
        FocusDepth focusDepth = FocusDepth::None;
    };

public:
    FinalBlitPipelinesTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_final_blit_pipelines";
    }

    RHITestResult run(RHITestContext&) override
    {
        const std::unordered_map<std::string, ExpectedPresentation> expectedSources{
            {"default.metallic_graph.json", "PathTrace.color"},
            {"hdr_calibration.metallic_graph.json", ""},
            {"material_shader_object.metallic_graph.json", "MaterialScene.color"},
            {"gpu_driven_sponza.metallic_graph.json", "GPUDriven.color"},
            {"gpu_driven_realtime.metallic_graph.json", "DLSSSR.color"},
            {"gpu_driven_tessellation.metallic_graph.json", "DLSSSR.color"},
            {"gpu_driven_zorah_full.metallic_graph.json", "DLSSSR.color"},
            {"gpu_driven_realtime_vsm.metallic_graph.json", "DLSSSR.color"},
            {"gpu_driven_tessellation_vsm.metallic_graph.json", "DLSSSR.color"},
            {"gpu_driven_zorah_full_vsm.metallic_graph.json", "DLSSSR.color"},
            {"gpu_driven_forest.metallic_graph.json", "DLSSSR.color"},
            {"gpu_driven_forest_vsm.metallic_graph.json", "FogComposite.color"},
            {"gpu_driven_minizorah.metallic_graph.json", "GPUDriven.color"},
            {"gpu_driven_minizorah_vbuffer.metallic_graph.json", "MaterialResolve.color"},
            {"gpu_driven_sponza_rtas_visualization.metallic_graph.json", "GPUDriven.color"},
            {"gpu_driven_sponza_streamasset.metallic_graph.json", "GPUDriven.color"},
            {"gpu_driven_terrain_p0_streamasset.metallic_graph.json", "GPUDriven.color"},
            {"gpu_driven_terrain_p1_unified.metallic_graph.json", "GPUDriven.color"},
            {"gpu_driven_terrain_vsm.metallic_graph.json", {"Deferred.color", false, false, true}},
            {"light_grid_debug.metallic_graph.json", "LightGridDebug.color"},
            {"openpbr_lookdev.metallic_graph.json", "PathTrace.color"},
            {"lookdev_shading_compare.metallic_graph.json", "Slider.color"},
            {"lookdev_vbuffer.metallic_graph.json", "Slider.color"},
            {"lookdev_atmosphere.metallic_graph.json", "Slider.color"},
            {"lookdev_abeautiful_game.metallic_graph.json", "Slider.color"},
            {"material_visualization_abeautiful_game.metallic_graph.json", "MaterialViz.color"},
            {"native_strands.metallic_graph.json", "Fiber.color"},
            {"character_metric_lumen_dlss.metallic_graph.json", {"FringeComposite.color", FocusDepth::StrandsAndTransparency, true}},
            {"groom_fur_library.metallic_graph.json", "Fiber.color"},
            {"groom_hair_library.metallic_graph.json", "Fiber.color"},
            {"groom_pathtracing_lss.metallic_graph.json", "PathTrace.color"},
            {"groom_pathtracing_lss_dlss_rr.metallic_graph.json", "DLSSRR.color"},
            {"groom_realtime_strands.metallic_graph.json", {"Resolve.color", FocusDepth::Surface}},
            {"groom_realtime_strands_dlss.metallic_graph.json", {"FringeComposite.color", FocusDepth::StrandsAndTransparency}},
            {"groom_realtime_strands_hwrt_lumen.metallic_graph.json", {"Resolve.color", FocusDepth::Strands, true}},
            {"groom_realtime_strands_lumen.metallic_graph.json", {"Resolve.color", FocusDepth::Strands, true}},
            {"groom_realtime_strands_lumen_dlss.metallic_graph.json", {"FringeComposite.color", FocusDepth::StrandsAndTransparency, true}},
            {"groom_realtime_strands_lumen_dlss_nr.metallic_graph.json", {"FringeComposite.color", FocusDepth::StrandsAndTransparency, true, true}},
            {"shell_fur_blend_lookdev.metallic_graph.json", "FurBlend.color"},
            {"shell_fur_compare_lookdev.metallic_graph.json", "Slider.color"},
            {"shell_fur_deferred_lookdev.metallic_graph.json", "DLSSSR.color"},
            {"shell_fur_vsm_lumen_lookdev.metallic_graph.json", "Slider.color"},
            {"pathtracing_abeautiful_game_openpbr.metallic_graph.json", "PathTrace.color"},
            {"pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json", "DLSSRR.color"},
            {"pathtracing_abeautiful_game_openpbr_dlss_nr.metallic_graph.json", "DLSSRR.color"},
            {"pathtracing_abeautiful_game_openpbr_dlss_sr.metallic_graph.json", "DLSSSR.color"},
            {"pathtracing_meet_mat.metallic_graph.json", "PathTrace.color"},
            {"pathtracing_meet_mat_sharc.metallic_graph.json", "PathTrace.color"},
            {"rtxcr_material_showcase.metallic_graph.json", "PathTrace.color"},
            {"realtime_lighting.metallic_graph.json", "DLSSSR.color"},
            {"realtime_lighting_hwrt_restir.metallic_graph.json", "DLSSSR.color"},
            {"realtime_lighting_vsm.metallic_graph.json", "DLSSSR.color"},
            {"virtual_shadow_map_p1.metallic_graph.json", "Deferred.color"},
            {"virtual_shadow_map_p2.metallic_graph.json", "Deferred.color"},
            {"virtual_shadow_map_p3.metallic_graph.json", "Deferred.color"},
            {"virtual_shadow_map_p4.metallic_graph.json", "Deferred.color"},
            {"virtual_shadow_map_sponza.metallic_graph.json", "Deferred.color"},
            {"virtual_shadow_map_sponza_dlss.metallic_graph.json", "DLSSSR.color"},
            {"rtxdi_meet_mat.metallic_graph.json", "Composite.color"},
            {"cornell_box_path_tracing.metallic_graph.json", {"PathTrace.color", true}},
            {"lumen_cornell_box.metallic_graph.json", {"Temporal.color", true}},
            {"lumen_cornell_box_restir.metallic_graph.json", {"Temporal.color", true}},
            {"cornell_box_compare.metallic_graph.json", {"Slider.color", true}},
            {"sponza_gi_realtime.metallic_graph.json", {"Reflections.color", true}},
            {"sponza_gi_hwrt_restir.metallic_graph.json", {"Temporal.color", true}},
            {"sponza_gi_hwrt_restir_relax_compare.metallic_graph.json", {"Slider.color", true}},
            {"sponza_gi_atmosphere.metallic_graph.json", {"DLSSSR.color", false, true}},
            {"sponza_gi_path_tracing.metallic_graph.json", {"PathTrace.color", true}},
            {"sponza_gi_compare.metallic_graph.json", {"Slider.color", true}},
            {"sponza_volumetric_fog.metallic_graph.json", "FogComposite.color"},
            {"sponza_technology_showcase.metallic_graph.json", {"DLSSSR.color", false, true}},
            {"sponza_technology_showcase_hwrt.metallic_graph.json", {"DLSSSR.color", false, true}},
            {"sponza_technology_showcase_advanced.metallic_graph.json", {"DLSSSR.color", false, true}},
            {"mesh_distance_field_debug.metallic_graph.json", {"MeshDistanceField.color", true}},
            {"global_distance_field.metallic_graph.json", {"GlobalDistanceFieldDebug.color", true}},
            {"global_distance_field_pages.metallic_graph.json", {"GlobalDistanceFieldPagesDebug.color", true}},
            {"global_distance_field_r8.metallic_graph.json", {"GlobalDistanceFieldPagesDebug.color", true}},
            {"global_distance_field_clipmaps.metallic_graph.json", {"GlobalDistanceFieldPagesDebug.color", true}},
            {"lumen_surface_cache.metallic_graph.json", {"SurfaceCache.lighting", true}},
            {"lumen_global_tracing.metallic_graph.json", {"Trace.radiance", true}},
            {"lumen_single_bounce.metallic_graph.json", {"Gather.color", true}},
            {"lumen_large_scene.metallic_graph.json", {"Reflections.color", true}},
            {"lumen_radiance_cache.metallic_graph.json", {"Temporal.color", true}},
            {"lumen_detail_tracing.metallic_graph.json", {"Temporal.color", true}},
        };
        std::string log;
        size_t graphCount = 0;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(PROJECT_SOURCE_DIR "/Pipelines")) {
            const std::string filename = entry.path().filename().string();
            if (!entry.is_regular_file() || !filename.ends_with(".metallic_graph.json")) {
                continue;
            }
            render::RenderGraph graph;
            if (!render::loadRenderGraphFromFile(entry.path(), graph, log) || !graph.validate(log)) {
                return RHITestResult::fail(filename + ": " + log);
            }
            const auto expected = expectedSources.find(filename);
            if (expected == expectedSources.end() || !hasFinalOutput(graph, expected->second)) {
                return RHITestResult::fail(filename + " must present its final color through FinalBlit");
            }
            if (filename == "sponza_gi_compare.metallic_graph.json" &&
                std::none_of(graph.edges().begin(), graph.edges().end(), [](const auto& edge) {
                    return edge.srcPass == "Reflections" && edge.srcField == "color" &&
                        edge.dstPass == "Slider" && edge.dstField == "sourceB";
                })) {
                return RHITestResult::fail(filename + " must present the reflected color on the realtime side");
            }
            ++graphCount;
        }
        if (graphCount != expectedSources.size()) {
            return RHITestResult::fail("Not all expected pipeline assets were checked");
        }
        for (const render::RenderSampleDesc& desc : render::listBuiltInRenderSamples()) {
            // Both local material-validation catalogs clone the VBuffer LookDev
            // template under a per-scene filename. Check the same presentation.
            const auto filename = std::filesystem::path(desc.graphPath).filename().string();
            const bool localLookDev = filename == "LookDev.metallic_graph.json" &&
                (desc.category == "Studio LookDev" || desc.category == "Painter Validation");
            const auto expected = expectedSources.find(localLookDev ? "lookdev_vbuffer.metallic_graph.json" : filename);
            const std::string_view expectedPreview =
                (expected != expectedSources.end() && expected->second.postDisplayNR) ? "DLSSNR.color" : "FinalBlit.color";
            render::RenderSampleLoadResult sample;
            if (!render::loadBuiltInRenderSample(desc.id, sample, log)) {
                const bool missingSuperSponza =
                    desc.id == "sponza-technology-showcase-advanced" &&
                    log.find("Missing manually downloaded Intel SuperSponza") != std::string::npos &&
                    log.find("https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html") != std::string::npos;
                const bool missingOrangeTabby =
                    (desc.id == "groom-orange-tabby" || desc.id == "groom-orange-tabby-neural") &&
                    log.starts_with("Missing Orange Tabby asset: ") &&
                    log.find("python Tools/FetchOrangeTabby.py") != std::string::npos &&
                    (!std::filesystem::exists(PROJECT_SOURCE_DIR "/Asset/Characters/OrangeTabby/OrangeTabby.glb") ||
                     !std::filesystem::exists(PROJECT_SOURCE_DIR "/Asset/Characters/OrangeTabby/BoguShelf.glb") ||
                     !std::filesystem::exists(PROJECT_SOURCE_DIR "/Asset/Characters/OrangeTabby/Groom/CoatDense.mgrm"));
                const bool unbakedGeneratedScene =
                    log.starts_with("Bake ") &&
                    log.find(" to generate ") != std::string::npos &&
                    log.find("Asset/MeshletCache/") != std::string::npos;
                if ((missingSuperSponza || missingOrangeTabby || unbakedGeneratedScene) &&
                    expected != expectedSources.end() && desc.previewOutput == expectedPreview) {
                    continue;
                }
                return RHITestResult::fail(desc.id + ": " + log);
            }
            if (desc.previewOutput != expectedPreview || sample.desc.previewOutput != expectedPreview ||
                expected == expectedSources.end() || !hasFinalOutput(sample.graph, expected->second)) {
                return RHITestResult::fail(desc.id + " bypasses FinalBlit presentation");
            }
        }
        return RHITestResult::pass("All pipeline assets and built-in Samples present through FinalBlit");
    }

private:
    static bool hasFinalOutput(const render::RenderGraph& graph, ExpectedPresentation expected)
    {
        std::string_view sourceOutput = expected.source;
        const auto* exposure = graph.findNode("AutoExposure");
        const auto* grading = graph.findNode("ColorGrading");
        bool physical = false;
        for (const auto& node : graph.nodes()) {
            if (node.type == "ScenePathTracePass" || node.type == "SceneRealtimeLightingPass" ||
                node.type == "VisibilityBufferDeferredPass" ||
                node.type == "SceneRTXDIPass" || node.type == "RTXDICompositePass") {
                physical = true;
                if (!node.properties.value("outputLinear", false)) { return false; }
            }
        }
        const bool needsGrading = physical && !expected.fixedDisplay;
        const bool needsExposure = needsGrading && !expected.fixedExposure;
        if (needsExposure != (exposure != nullptr) || (expected.fixedDisplay && grading != nullptr)) { return false; }
        if (exposure != nullptr) {
            if (exposure->type != "AutoExposurePass") { return false; }
            size_t hdrConnections = 0;
            for (const auto& edge : graph.edges()) {
                if (edge.dstPass == exposure->name && edge.dstField == "source") {
                    if (render::makeRenderGraphFieldName(edge.srcPass, edge.srcField) != sourceOutput) { return false; }
                    ++hdrConnections;
                }
            }
            if (hdrConnections != 1) { return false; }
            sourceOutput = "AutoExposure.color";
        }
        const auto* flare = graph.findNode("SunLensFlare");
        if (expected.solarFlare != (flare != nullptr)) { return false; }
        if (flare) {
            if (flare->type != "SunLensFlarePass") { return false; }
            const std::pair<std::string_view, std::string_view> inputs[] = {
                {sourceOutput, "source"}, {"AutoExposure.exposure", "exposure"}, {"VBuffer.depth", "depth"},
                {"VBuffer.rasterInfo", "rasterInfo"}, {"CloudView.transmittance", "cloudTransmittance"},
            };
            for (const auto& [upstream, input] : inputs) {
                if (std::none_of(graph.edges().begin(), graph.edges().end(), [&](const auto& edge) {
                    return edge.dstPass == flare->name && edge.dstField == input &&
                        render::makeRenderGraphFieldName(edge.srcPass, edge.srcField) == upstream;
                })) { return false; }
            }
            sourceOutput = "SunLensFlare.color";
        }
        const auto* nr = graph.findNode("DLSSNR");
        if (!expected.postDisplayNR && nr != nullptr) {
            if (nr->type != "DLSSNRPass") { return false; }
            size_t colorConnections = 0;
            for (const auto& edge : graph.edges()) {
                if (edge.dstPass == nr->name && edge.dstField == "inputColor") {
                    if (render::makeRenderGraphFieldName(edge.srcPass, edge.srcField) != sourceOutput) { return false; }
                    ++colorConnections;
                }
            }
            if (colorConnections != 1) { return false; }
            sourceOutput = "DLSSNR.color";
        }
        const auto* focus = graph.findNode("DepthOfField");
        if ((expected.focusDepth != FocusDepth::None) != (focus != nullptr)) { return false; }
        if (focus) {
            if (focus->type != "DepthOfFieldPass") { return false; }
            const auto inputMatches = [&](std::string_view field, std::string_view upstream) {
                size_t count = 0;
                for (const auto& edge : graph.edges()) {
                    if (edge.dstPass != focus->name || edge.dstField != field) { continue; }
                    if (render::makeRenderGraphFieldName(edge.srcPass, edge.srcField) != upstream) { return false; }
                    ++count;
                }
                return count == (upstream.empty() ? 0u : 1u);
            };
            if (!inputMatches("source", sourceOutput) || !inputMatches("depth", "VBuffer.depth") ||
                !inputMatches("rasterInfo", "VBuffer.rasterInfo") ||
                !inputMatches("strandDepth", expected.focusDepth == FocusDepth::Surface ? "" : "Strands.strandDepth") ||
                !inputMatches("transparentDepth", expected.focusDepth == FocusDepth::StrandsAndTransparency
                    ? "Deferred.transparentDepth" : "")) { return false; }
            sourceOutput = "DepthOfField.color";
        }
        const render::RenderGraphNode* final = graph.findNode("FinalBlit");
        const std::string_view expectedPrimaryOutput = expected.postDisplayNR ? "DLSSNR.color" : "FinalBlit.color";
        const bool outputsValid = expected.fixedDisplay ||
            (expected.allowAuxiliaryOutputs
                ? (!graph.outputs().empty() &&
                    render::makeRenderGraphFieldName(graph.outputs().front().passName, graph.outputs().front().fieldName) == expectedPrimaryOutput)
                : graph.outputs().empty());
        if (final == nullptr || final->type != "FinalBlitPass" || !outputsValid ||
            graph.firstOutputName() != "FinalBlit.color") {
            return false;
        }
        if (needsGrading) {
            if (!grading || grading->type != "ColorGradingLUTPass" ||
                grading->properties.value("toneCurve", "aces2") != "aces2") { return false; }
            if (std::none_of(graph.edges().begin(), graph.edges().end(), [](const auto& edge) {
                return edge.srcPass == "ColorGrading" && edge.srcField == "lut" &&
                    edge.dstPass == "FinalBlit" && edge.dstField == "lut";
            })) { return false; }
        }
        size_t connections = 0;
        for (const render::RenderGraphEdge& edge : graph.edges()) {
            if (edge.dstPass == final->name && edge.dstField == "source") {
                if (render::makeRenderGraphFieldName(edge.srcPass, edge.srcField) != sourceOutput) {
                    return false;
                }
                ++connections;
            }
        }
        const bool finalConnected = sourceOutput.empty()
            ? (connections == 0 && final->properties.value("calibrationPattern", false))
            : connections == 1;
        if (!finalConnected) { return false; }
        if (expected.postDisplayNR) {
            if (nr == nullptr || nr->type != "DLSSNRPass" || !nr->properties.value("displayReferredInput", false)) {
                return false;
            }
            size_t nrConnections = 0;
            for (const auto& edge : graph.edges()) {
                if (edge.dstPass == nr->name && edge.dstField == "inputColor") {
                    if (render::makeRenderGraphFieldName(edge.srcPass, edge.srcField) != "FinalBlit.color") {
                        return false;
                    }
                    ++nrConnections;
                }
            }
            return nrConnections == 1;
        }
        return true;
    }
};

METALLIC_REGISTER_RHI_TEST(FinalBlitPipelinesTest);
METALLIC_REGISTER_RHI_TEST(FinalBlitGraphTest);
METALLIC_REGISTER_RHI_TEST(FinalBlitPixelsTest);
METALLIC_REGISTER_RHI_TEST(SunLensFlareExtentTest);

} // namespace
} // namespace metallic::tests
