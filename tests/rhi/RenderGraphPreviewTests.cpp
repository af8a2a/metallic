#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "SharedPreviewDevice.h"
#include "Editor/StreamSceneOpen.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/HistoryResources.h"

#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphRealtimeGI.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"

#include <spdlog/spdlog.h>
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/ImportanceSampling.h"
#include "Runtime/Render/ReGIR.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

#include "RenderGraphTestsInternal.h"

namespace metallic::tests::rg_preview_tests {
namespace {

using namespace rg_test_detail;

class RenderGraphPreviewTest : public RHITest {
public:
    RenderGraphPreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_triangle_preview";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraph graph = render::RenderGraph::createDefaultTriangleGraph();
        result = preview.render(graph, 128, 96);
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphPreviewRenderer::render returned ") + toString(result));
        }
        if (countBrightPixels(preview.pixels()) < 128) {
            return RHITestResult::fail("default triangle graph produced too few bright pixels");
        }

        graph.markDirty();
        result = preview.render(graph, 64, 64);
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphPreviewRenderer::render resize returned ") + toString(result));
        }
        if (preview.width() != 64 || preview.height() != 64) {
            return RHITestResult::fail("preview resize did not update output dimensions");
        }
        if (countBrightPixels(preview.pixels()) < 64) {
            return RHITestResult::fail("resized default triangle graph produced too few bright pixels");
        }

        return RHITestResult::pass();
    }
};

class RenderGraphBunnyWireframePreviewTest : public RHITest {
public:
    RenderGraphBunnyWireframePreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_bunny_wireframe_preview";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraph graph = render::RenderGraph::createDefaultBunnyGraph();
        result = preview.render(graph, 256, 256);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("Bunny wireframe preview is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("Bunny wireframe preview render returned ") + toString(result) + ": " + preview.lastLog());
        }

        const uint32_t brightPixels = countBrightPixels(preview.pixels());
        if (brightPixels < 512) {
            return RHITestResult::fail(
                std::string("Bunny wireframe preview produced too few bright pixels: ") +
                std::to_string(brightPixels));
        }

        return RHITestResult::pass();
    }
};

class RenderGraphBunnyCameraSyncTest : public RHITest {
public:
    RenderGraphBunnyCameraSyncTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_bunny_camera_sync";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraph graph = render::RenderGraph::createDefaultBunnyGraph();
        result = preview.render(graph, 256, 256);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("Bunny wireframe preview is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("initial Bunny wireframe preview returned ") + toString(result) + ": " + preview.lastLog());
        }
        if (graph.dirty()) {
            return RHITestResult::fail("preview render did not clear graph dirty state");
        }

        render::RenderGraphNode* bunnyNode = graph.findNode("Bunny");
        if (bunnyNode == nullptr) {
            return RHITestResult::fail("default Bunny graph did not create Bunny node");
        }

        if (!graph.setNodeRuntimeProperty(bunnyNode->id, "camera.fovDegrees", 35.0f) ||
            !graph.setNodeRuntimeProperty(bunnyNode->id, "camera.eye", {-0.0168404f, 0.110154f, 0.34f})) {
            return RHITestResult::fail("runtime camera property update failed");
        }
        if (graph.dirty()) {
            return RHITestResult::fail("runtime camera property update unexpectedly marked graph dirty");
        }
        result = preview.render(graph, 256, 256);
        if (!result) {
            return RHITestResult::fail(
                std::string("camera-synced Bunny preview returned ") + toString(result) + ": " + preview.lastLog());
        }
        const uint32_t brightPixels = countBrightPixels(preview.pixels());
        if (brightPixels < 512) {
            return RHITestResult::fail(
                std::string("camera-synced Bunny preview produced too few bright pixels: ") +
                std::to_string(brightPixels));
        }

        return RHITestResult::pass();
    }
};

class RenderGraphSceneRayQueryVisualizationPreviewTest : public RHITest {
public:
    RenderGraphSceneRayQueryVisualizationPreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_scene_rayquery_visualization_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraphProperties properties{
            {"path", "Asset/StandfordBunny/scene.gltf"},
            {"granularity", "instance"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"reversedZ", true},
                {"eye", {-0.0168404f, 0.110154f, 0.22f}},
                {"center", {-0.0168404f, 0.110154f, -0.00153695f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
        render::RenderGraph graph;
        graph.setName("SceneRayQueryVisualization");
        graph.addNode("SceneRayQueryVisualizationPass", "RayQuery", properties);
        graph.markOutput("RayQuery.color");

        result = preview.render(graph, 256, 256);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("SceneRayQueryVisualizationPass is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("SceneRayQueryVisualizationPass render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        uint32_t visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("RayQuery instance visualization produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }

        properties["granularity"] = "primitive";
        render::RenderGraphNode* node = graph.findNode("RayQuery");
        if (node == nullptr || !graph.setNodeProperties(node->id, properties)) {
            return RHITestResult::fail("failed to switch RayQuery visualization to primitive granularity");
        }

        result = preview.render(graph, 256, 256);
        if (!result) {
            return RHITestResult::fail(
                std::string("RayQuery primitive visualization render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("RayQuery primitive visualization produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }

        std::string resultMessage;
        properties["granularity"] = "cluster-id";
        node = graph.findNode("RayQuery");
        if (node == nullptr || !graph.setNodeProperties(node->id, properties)) {
            return RHITestResult::fail("failed to switch RayQuery visualization to cluster-id granularity");
        }

        result = preview.render(graph, 256, 256);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                resultMessage = std::string("cluster-id visualization unsupported: ") + preview.lastLog() + "; ";
            } else {
                return RHITestResult::fail(
                    std::string("RayQuery cluster-id visualization render returned ") +
                    toString(result) +
                    ": " +
                    preview.lastLog());
            }
        } else {
            visiblePixelCount = countVisiblePixels(preview.pixels());
            if (visiblePixelCount < 512) {
                return RHITestResult::fail(
                    std::string("RayQuery cluster-id visualization produced too few visible pixels: ") +
                    std::to_string(visiblePixelCount));
            }
        }

        std::string outputMessage;
        const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        const std::filesystem::path outputPath =
            context.outputDirectory / "render_graph_scene_rayquery_visualization_preview.png";
        if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), outputMessage)) {
            return RHITestResult::fail(outputMessage);
        }

        return RHITestResult::pass(resultMessage + "wrote " + outputPath.string());
    }
};

class RenderGraphSceneMaterialVisualizationPreviewTest : public RHITest {
public:
    RenderGraphSceneMaterialVisualizationPreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_scene_material_visualization_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderSampleLoadResult sample;
        std::string message;
        if (!render::loadBuiltInRenderSample("material-visualization-abeautiful-game", sample, message)) {
            return RHITestResult::fail(message);
        }

        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        const std::array<const char*, 13> modes{
            "material",
            "baseColor",
            "normal",
            "roughness",
            "metallic",
            "ao",
            "geometryNormal",
            "vertexNormal",
            "normalTexture",
            "tangent",
            "bitangent",
            "nrdNormalRoughness",
            "normalDeviation",
        };
        const std::string graphOutputBefore = sample.graph.firstOutputName();
        const size_t graphOutputCountBefore = sample.graph.outputs().size();
        sample.graph.clearDirty();
        for (const char* mode : modes) {
            render::RenderGraphNode* materialViz = sample.graph.findNode("MaterialViz");
            if (materialViz == nullptr || !materialViz->properties.is_object()) {
                return RHITestResult::fail("material visualization Sample graph is missing MaterialViz properties");
            }
            if (!sample.graph.setNodeRuntimeProperty(materialViz->id, "mode", mode)) {
                return RHITestResult::fail(std::string("failed to set runtime material visualization mode ") + mode);
            }
            if (sample.graph.dirty()) {
                return RHITestResult::fail(std::string("runtime material visualization mode dirtied graph: ") + mode);
            }

            result = preview.render(sample.graph, 160, 160, sample.desc.previewOutput);
            if (sample.graph.firstOutputName() != graphOutputBefore ||
                sample.graph.outputs().size() != graphOutputCountBefore) {
                return RHITestResult::fail("preview output render modified graph outputs");
            }
            if (!result) {
                if (render::hasError(result, render::Error::Unsupported)) {
                    return RHITestResult::skip(
                        std::string("SceneMaterialVisualizationPass is unsupported on this device: ") +
                        preview.lastLog());
                }
                return RHITestResult::fail(
                    std::string("SceneMaterialVisualizationPass render returned ") +
                    toString(result) +
                    " for mode " +
                    mode +
                    ": " +
                    preview.lastLog());
            }

            const std::string modeName(mode);
            const uint32_t visiblePixelCount = countVisiblePixels(preview.pixels());
            if (modeName != "metallic" && visiblePixelCount < 512) {
                return RHITestResult::fail(
                    std::string("material visualization mode produced too few visible pixels: ") +
                    mode +
                    " visible=" +
                    std::to_string(visiblePixelCount));
            }
            if (modeName == "material") {
                const uint32_t distinctColorBins = countDistinctVisibleColorBins(preview.pixels());
                if (distinctColorBins < 4) {
                    return RHITestResult::fail(
                        std::string("material visualization expected multiple material colors, got bins=") +
                        std::to_string(distinctColorBins));
                }
            }

            const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
            const std::filesystem::path outputPath =
                context.outputDirectory /
                (std::string("render_graph_scene_material_visualization_") + mode + ".png");
            if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), message)) {
                return RHITestResult::fail(message);
            }
        }

        return RHITestResult::pass("wrote scene material visualization previews");
    }
};
class RenderGraphScenePathTracePreviewTest : public RHITest {
public:
    RenderGraphScenePathTracePreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_scene_path_trace_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraphProperties properties{
            {"path", "Asset/meet_mat.glb"},
            {"maxDepth", 2},
            {"samples", 1},
            {"accumulate", true},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 50.0f},
                {"znear", 0.001f},
                {"zfar", 10000.0f},
                {"reversedZ", true},
                {"eye", {0.0f, 0.25f, 3.0f}},
                {"center", {0.0f, 0.15f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
        render::RenderGraph graph;
        graph.setName("ScenePathTracePreview");
        graph.addNode("ScenePathTracePass", "PathTrace", properties);
        graph.markOutput("PathTrace.color");

        result = preview.render(graph, 192, 192);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("ScenePathTracePass is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("ScenePathTracePass render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        uint32_t visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("ScenePathTracePass produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }

        result = preview.render(graph, 192, 192);
        if (!result) {
            return RHITestResult::fail(
                std::string("ScenePathTracePass accumulated render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("ScenePathTracePass accumulated frame produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }

        std::string outputMessage;
        const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        const std::filesystem::path outputPath =
            context.outputDirectory / "render_graph_scene_path_trace_preview.png";
        if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), outputMessage)) {
            return RHITestResult::fail(outputMessage);
        }

        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};

class PathTraceCacheReadbackPass final : public render::UnsafePass {
public:
    static constexpr const char* kHistoryName = "PathTrace.accumulation";

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("color").transferRead().format = render::Format::RGBA32Sfloat;
        reflection.addBufferOutput("data").buffer(uint64_t(context.width) * context.height * 32)
            .transferWrite().hostReadback();
        return reflection;
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        if (auto commandResult = (context.outputBuffer("data").buffer())->slice().and_then([&](const auto& bufferSlice) { return context.commandBuffer().copyTextureToBuffer({.texture = context.inputTexture("color").texture(),
            .buffer = bufferSlice, .width = context.width(), .height = context.height()}); }); !commandResult) { return commandResult; }
        const auto current = context.historyResources()->texture(
            kHistoryName, render::HistorySlot::Current);
        if (!current.texture) { return render::makeError(render::Error::InvalidArgument); }
        render::TextureBarrierDesc historyBarrier{.texture = current.texture,
            .oldLayout = render::TextureLayout::General, .newLayout = render::TextureLayout::TransferSource,
            .before = {render::PipelineStageBits::ComputeShader, render::AccessBits::ShaderWrite},
            .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead}};
        auto& commands = context.commandBuffer();
        if (auto result = commands.synchronize({.textures = {&historyBarrier, 1}}); !result) { return result; }
        const uint64_t pixelBytes = uint64_t(context.width()) * context.height() * 16;
        auto destination = context.outputBuffer("data").buffer()->slice({pixelBytes, pixelBytes});
        if (!destination) { return render::makeError(destination.error()); }
        if (auto result = commands.copyTextureToBuffer({.texture = current.texture, .buffer = *destination,
            .width = context.width(), .height = context.height()}); !result) { return result; }
        std::swap(historyBarrier.oldLayout, historyBarrier.newLayout);
        historyBarrier.before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead};
        historyBarrier.after = {render::PipelineStageBits::ComputeShader, render::AccessBits::ShaderRead | render::AccessBits::ShaderWrite};
        if (auto result = commands.synchronize({.textures = {&historyBarrier, 1}}); !result) { return result; }
        return {};
    }
};

RHITestResult runPathTraceCacheStages(RHITestContext& context)
{
    constexpr uint32_t kWidth = 64, kHeight = 48;
    const char* mode = "sharc";
    std::atomic_uint validationErrors{0};
    std::unique_ptr<render::Device> device;
    auto result = render::createDevice({.applicationName = "Path trace cache stages",
        .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true,
        .enableRayTracingAccelerationStructure = true, .enableRayQuery = true,
        .enableClusterAccelerationStructure = true,
        .validationSink = {[](void* target, const render::ValidationMessage& message) noexcept {
            // General loader diagnostics are still logged; count command validation here.
            if ((message.severity == render::ValidationSeverity::Error) &&
                (render::hasFlag(message.type, render::ValidationCategory::Validation | render::ValidationCategory::Performance))) {
                ++*static_cast<std::atomic_uint*>(target);
            }
        }, &validationErrors}, .backendExtensions = metallic::render::vulkan::VulkanDeviceExtensions{.preferUnifiedImageLayouts = false}})
        .transform([&](auto value) { device = std::move(value); });
    if (render::hasError(result, render::Error::Unsupported)) {
        return RHITestResult::skip("cache stages require ray query, CLAS and bindless resources");
    }
    if (!result) { return RHITestResult::fail("cache-stage device creation failed"); }
    const auto outcome = [&]() -> RHITestResult {
        auto* queue = device->getQueue(render::QueueType::Graphics);
        if (!queue) { return RHITestResult::fail("cache-stage graphics queue missing"); }
        render::registerRenderGraphPassType("PathTraceCacheReadbackPass", "Cache-stage pixel consumer",
            [] { return std::make_unique<PathTraceCacheReadbackPass>(); });
        render::RenderGraph graph;
        graph.addNode("ScenePathTracePass", "PathTrace", {
            {"path", "Asset/meet_mat.glb"}, {"bsdf", "standard"}, {"cacheMode", mode},
            {"maxDepth", 2}, {"samples", 1}, {"accumulate", true},
            {"sharc.entriesLog2", 16}, {"sharc.updateStride", 1},
            {"camera", {{"eye", {0.0, 0.25, 3.0}}, {"center", {0.0, 0.15, 0.0}}, {"fovDegrees", 50.0}}},
        });
        graph.addNode("PathTraceCacheReadbackPass", "Readback");
        graph.addEdge("PathTrace.color", "Readback.color");
        graph.markOutput("Readback.data");
        render::RenderWorld world;
        world.setEnvironment({.enabled = false, .visible = false});
        scene::LightingSettings lighting;
        lighting.exposureEV100 = 8;
        environment::WorldEnvironment celestial;
        auto& light = celestial.sun;
        light.enabled = true;
        light.illuminance = 1000;
        light.direction = float3(0.0f, -0.2f, -1.0f);
        world.setWorldEnvironment(celestial);
        if (!world.setLighting(lighting)) { return RHITestResult::fail("cache-stage lighting setup failed"); }
        render::HistoryResourceManager history;
        render::RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        std::string log;
        if (!history.initialize(*device) || !executor.compile(*device, graph, kWidth, kHeight, log)) {
            return RHITestResult::fail(std::string(mode) + " cache graph compile: " + log);
        }
        if (log.find("cache disabled") != std::string::npos) {
            return RHITestResult::fail(std::string(mode) + " test silently disabled its cache: " + log);
        }
        const std::string historyName = PathTraceCacheReadbackPass::kHistoryName;
        const auto hasStage = [&](std::string_view stage) {
            for (const auto& node : executor.executionStats().nodes) {
                if (node.name != "PathTrace") { continue; }
                for (const auto& section : node.sections) {
                    if (section.name == stage) { return true; }
                }
            }
            return false;
        };
        float accumulationCount = 0;
        const auto checkFrame = [&]() -> std::string {
            for (const char* stage : {"SHaRC update", "SHaRC resolve", "SHaRC query"}) {
                if (!hasStage(stage)) { return std::string("cache did not execute stage ") + stage; }
            }
            const auto current = history.texture(historyName, render::HistorySlot::Current);
            if (!current.valid || current.state != render::ResourceState::General) {
                return "accepted cache frame did not publish General history";
            }
            auto* output = executor.outputResource("Readback.data");
            if (!output || !output->buffer) { return "cache readback output missing"; }
            std::array<std::array<float, 4>, kWidth * kHeight * 2> pixels{};
            if (!readHostBuffer(*output->buffer, pixels.data(), sizeof(pixels))) { return "cache readback map failed"; }
            bool visible = false;
            for (uint32_t index = 0; index < kWidth * kHeight; ++index) {
                const auto& pixel = pixels[index];
                if (!std::all_of(pixel.begin(), pixel.end(), [](float value) { return std::isfinite(value); }) ||
                    pixel[3] != 1.0f) { return "cache stages left invalid or unwritten output pixels"; }
                visible = visible || pixel[0] > 0 || pixel[1] > 0 || pixel[2] > 0;
                const auto& accumulated = pixels[kWidth * kHeight + index];
                if (!std::all_of(accumulated.begin(), accumulated.end(), [](float value) { return std::isfinite(value); }) ||
                    accumulated[3] < 1.f || accumulated[3] != pixels[kWidth * kHeight][3]) {
                    return "global path-trace history contains invalid or inconsistent accumulation counts";
                }
            }
            accumulationCount = pixels[kWidth * kHeight][3];
            return visible ? std::string{} : "cache output contains no visible light";
        };
        for (uint32_t frame = 0; frame < 2; ++frame) {
            result = executor.execute({.graphicsQueue = queue, .historyResources = &history, .recordingWorkerLimit = 1,
                .submissionMode = render::FrameSubmissionMode::Joined});
            if (!result) {
                return RHITestResult::fail(std::string(mode) + " cache frame " + std::to_string(frame) + ": " + toString(result));
            }
            if (!executor.waitForSubmittedWork(5'000'000'000ull)) { return RHITestResult::fail("cache frame did not complete"); }
            const auto failure = checkFrame();
            if (!failure.empty()) { return RHITestResult::fail(std::string(mode) + ": " + failure); }
            if (frame == 0 && !hasStage("SHaRC clear")) { return RHITestResult::fail("first cache frame omitted SHaRC clear"); }
        }
        std::unique_ptr<render::CommandPool> pool;
        std::unique_ptr<render::CommandBuffer> commands;
        if (!device->createCommandPool(*queue).transform([&](auto value) { pool = std::move(value); }) ||
            !pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); })) {
            return RHITestResult::fail("cache cancellation command setup failed");
        }
        history.beginFrame(2);
        const auto beforeCurrent = history.texture(historyName, render::HistorySlot::Current).state;
        const auto beforePrevious = history.texture(historyName, render::HistorySlot::Previous).state;
        if (!commands->begin() || !executor.execute(*commands, &history) || !commands->end() || !pool->reset()) {
            return RHITestResult::fail(std::string(mode) + " could not cancel recorded cache stages");
        }
        const auto cancelledCurrent = history.texture(historyName, render::HistorySlot::Current);
        const auto cancelledPrevious = history.texture(historyName, render::HistorySlot::Previous);
        if (cancelledCurrent.valid || cancelledPrevious.valid || cancelledCurrent.state != beforeCurrent ||
            cancelledPrevious.state != beforePrevious) {
            return RHITestResult::fail("cancelled cache frame retained contents or changed accepted history layouts");
        }
        if (!executor.execute({.graphicsQueue = queue, .historyResources = &history, .recordingWorkerLimit = 1,
                .submissionMode = render::FrameSubmissionMode::Joined}) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
            return RHITestResult::fail(std::string(mode) + " cache retry after cancellation failed");
        }
        const auto failure = checkFrame();
        if (!failure.empty()) { return RHITestResult::fail(std::string(mode) + " cancelled retry: " + failure); }
        if (!hasStage("SHaRC clear")) { return RHITestResult::fail("cancelled SHaRC cache was not reset on retry"); }
        if (accumulationCount != 1.f) { return RHITestResult::fail("cancelled history retry retained previous samples"); }
        // Let real streaming settle, then demand uninterrupted accumulation long
        // enough to process delayed CPU telemetry. A stage name alone cannot
        // prove whether the production shader actually reset history.
        uint32_t consecutiveAccumulationFrames = 0;
        for (uint32_t frame = 0; frame < 96 && consecutiveAccumulationFrames < 24; ++frame) {
            const float previousCount = accumulationCount;
            if (!executor.execute({.graphicsQueue = queue, .historyResources = &history, .recordingWorkerLimit = 1,
                    .submissionMode = render::FrameSubmissionMode::Joined}) || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                return RHITestResult::fail("cache accumulation stability frame failed");
            }
            const auto accumulationFailure = checkFrame();
            if (!accumulationFailure.empty()) { return RHITestResult::fail(accumulationFailure); }
            if (accumulationCount == previousCount + 1.f && !hasStage("SHaRC clear")) {
                ++consecutiveAccumulationFrames;
            } else {
                if (accumulationCount != 1.f) { return RHITestResult::fail("cache history did not reset or accumulate exactly once"); }
                consecutiveAccumulationFrames = 0;
            }
        }
        if (consecutiveAccumulationFrames != 24) { return RHITestResult::fail("settled cache history repeatedly reset during CPU feedback"); }
        return RHITestResult::pass(std::string(mode) + ": 64x48, cancel/retry plus 24 consecutive accepted accumulation frames with real history alpha checks");
    }();
    // Include executor and device destruction in validation.
    device.reset();
    if (validationErrors != 0) {
        return RHITestResult::fail(std::string(mode) + " cache lifecycle emitted " +
            std::to_string(validationErrors.load()) + " Vulkan validation errors: " + outcome.message);
    }
    return outcome;
}

class RenderGraphSharcStagesTest final : public RHITest {
public:
    RenderGraphSharcStagesTest() { type = RHITestType::Rendering; name = "render_graph_sharc_stages_history_and_cancel"; }
    RHITestResult run(RHITestContext& context) override { return runPathTraceCacheStages(context); }
};

class GPUDrivenPreviewGeometryDedupPlanTest : public RHITest {
public:
    GPUDrivenPreviewGeometryDedupPlanTest()
    {
        type = RHITestType::Validation;
        name = "gpu_driven_preview_geometry_dedup_plan";
    }

    RHITestResult run(RHITestContext&) override
    {
        scene::RenderPrimitive shared;
        shared.meshIndex = 7;
        shared.primitiveIndex = 3;
        shared.mode = 4;
        shared.vertexCount = 3;
        shared.indexCount = 3;
        shared.triangleCount = 1;
        shared.positions = {
            float3(-1.0f, 0.0f, 0.0f),
            float3(1.0f, 0.0f, 0.0f),
            float3(0.0f, 1.0f, 0.0f),
        };
        shared.indices = {0u, 1u, 2u};
        shared.meshletClusters.resize(1);
        shared.meshletClusters[0].vertexCount = 3;
        shared.meshletClusters[0].triangleCount = 1;
        shared.meshletVertices = {0u, 1u, 2u};
        shared.meshletTriangles = {0u, 1u, 2u};

        scene::RenderPrimitive conflicting = shared;
        conflicting.positions[0].x = -2.0f;
        scene::RenderPrimitive distinct = shared;
        distinct.primitiveIndex = 4;

        const std::array<render::builtin_pass::GPUDrivenPreviewGeometrySource, 4> sources{{
            {.primitive = &shared, .renderPrimitiveIndex = 11u},
            {.primitive = &shared, .renderPrimitiveIndex = 11u},
            {.primitive = &conflicting, .renderPrimitiveIndex = 12u},
            {.primitive = &distinct, .renderPrimitiveIndex = 13u},
        }};
        const render::builtin_pass::GPUDrivenPreviewGeometryDedupPlan plan =
            render::builtin_pass::buildGPUDrivenPreviewGeometryDedupPlan(sources);
        const std::array<uint32_t, 4> expected{0u, 0u, 1u, 2u};
        if (plan.geometryCount != 3u ||
            plan.conflictingPayloadCount != 1u ||
            !std::equal(plan.geometryIndices.begin(), plan.geometryIndices.end(), expected.begin())) {
            return RHITestResult::fail(
                "shared geometry was not deduplicated or conflicting payload fallback was lost");
        }
        return RHITestResult::pass(
            "two instances share one geometry payload; conflicting and distinct keys remain separate");
    }
};

class RenderGraphGPUDrivenStreamAssetTraversalDemandTest : public RHITest {
public:
    RenderGraphGPUDrivenStreamAssetTraversalDemandTest()
    {
        type = RHITestType::Command;
        name = "render_graph_gpu_driven_streamasset_traversal_demand";
    }

    RHITestResult run(RHITestContext& context) override
    {
        constexpr uint32_t kMaxLoadRequests = 8;
        constexpr uint32_t kMaxUnloadRequests = 8;
        constexpr uint32_t kTraversalWorkCapacity = 32;
        constexpr uint32_t kFrameIndex = 7;
        constexpr uint64_t kRequestByteSize =
            sizeof(render::StreamRequestBufferHeader) +
            (static_cast<uint64_t>(kMaxLoadRequests) + kMaxUnloadRequests) * sizeof(uint32_t);

        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic GPUDrivenStreamAsset traversal demand test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        if (!device->capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("DeviceCapabilities::bindlessDescriptorHeap is false");
        }

        render::Queue* queue = device->getQueue(render::QueueType::Compute);
        if (queue == nullptr) {
            queue = device->getQueue(render::QueueType::Graphics);
        }
        if (queue == nullptr) {
            return RHITestResult::skip("traversal demand test device has no compute-capable queue");
        }

        auto createBuffer = [&device](
            const render::BufferDesc& desc,
            const char* label,
            std::unique_ptr<render::Buffer>& outBuffer) -> RHITestResult {
            render::Result<> bufferResult = device->createBuffer(desc).transform([&](auto rhiValue) { outBuffer = std::move(rhiValue); });
            if (!bufferResult || outBuffer == nullptr) {
                return RHITestResult::fail(std::string("createBuffer(") + label + ") returned " + toString(bufferResult));
            }
            return RHITestResult::pass();
        };

        constexpr uint32_t kActiveGroupCapacity = 8;
        const std::array<render::MeshletStreamGPUInstance, 2> instances = [] {
            std::array<render::MeshletStreamGPUInstance, 2> values{};
            for (uint32_t index = 0; index < values.size(); ++index) {
                values[index].primitiveIndex = index;
                values[index].materialIndex = index + 10u;
                values[index].visible = 1;
                values[index].world0[0] = 1.0f;
                values[index].world1[1] = 1.0f;
                values[index].world2[2] = 1.0f;
                values[index].world3[3] = 1.0f;
                values[index].boundsCenterRadius[2] = 5.0f + static_cast<float>(index);
                values[index].boundsCenterRadius[3] = 1.0f;
            }
            return values;
        }();
        const std::array<render::MeshletStreamGPUPrimitive, 2> primitives = {{
            render::MeshletStreamGPUPrimitive{
                .lodLevelOffset = 0,
                .lodLevelCount = 1,
                .pageOffset = 0,
                .pageCount = 2,
                .fallbackPageOffset = 2,
                .fallbackPageCount = 1,
                .groupOffset = 0,
                .groupCount = 3,
                .fallbackGroupOffset = 2,
                .fallbackGroupCount = 1,
                .nodeOffset = 0,
                .nodeCount = 5,
            },
            render::MeshletStreamGPUPrimitive{
                .lodLevelOffset = 1,
                .lodLevelCount = 1,
                .pageOffset = 3,
                .pageCount = 1,
                .fallbackPageOffset = 4,
                .fallbackPageCount = 1,
                .groupOffset = 3,
                .groupCount = 2,
                .fallbackGroupOffset = 4,
                .fallbackGroupCount = 1,
                .nodeOffset = 5,
                .nodeCount = 3,
            },
        }};
        const std::array<render::MeshletStreamGPULODLevel, 2> lodLevels = {{
            render::MeshletStreamGPULODLevel{
                .pageOffset = 0,
                .pageCount = 2,
                .lodLevel = 0,
                .clusterCount = 2,
                .minBoundingSphereRadius = 1.0f,
                .minMaxQuadricError = 0.0f,
            },
            render::MeshletStreamGPULODLevel{
                .pageOffset = 3,
                .pageCount = 1,
                .lodLevel = 0,
                .clusterCount = 1,
                .minBoundingSphereRadius = 1.0f,
                .minMaxQuadricError = 0.0f,
            },
        }};
        constexpr uint32_t kScenePageCount = 6;
        std::array<render::MeshletStreamGPUGroup, 5> groups{};
        const std::array<uint32_t, 5> groupPages{0, 1, 2, 3, 4};
        const std::array<uint32_t, 5> groupPrimitives{0, 0, 0, 1, 1};
        const std::array<uint32_t, 5> groupLods{0, 0, 1, 0, 1};
        const std::array<uint32_t, 5> groupClusterCounts{3, 5, 2, 11, 1};
        for (uint32_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
            groups[groupIndex].primitiveIndex = groupPrimitives[groupIndex];
            groups[groupIndex].pageIndex = groupPages[groupIndex];
            groups[groupIndex].lodLevel = groupLods[groupIndex];
            groups[groupIndex].clusterCount = groupClusterCounts[groupIndex];
            groups[groupIndex].boundsCenterRadius[2] = 5.0f + static_cast<float>(groupPrimitives[groupIndex]);
            groups[groupIndex].boundsCenterRadius[3] = 1.0f;
            groups[groupIndex].maxQuadricError = groupLods[groupIndex] == 0
                ? 1.0f
                : std::numeric_limits<float>::max();
        }
        std::array<render::MeshletStreamGPUNode, 8> nodes{};
        nodes[0].primitiveIndex = 0;
        nodes[0].childOffset = 1;
        nodes[0].childCount = 2;
        nodes[0].lodLevel = render::kMeshletStreamInvalidClusterIndex;
        nodes[0].maxQuadricError = std::numeric_limits<float>::max();
        nodes[1].primitiveIndex = 0;
        nodes[1].childOffset = 3;
        nodes[1].childCount = 2;
        nodes[1].lodLevel = 0;
        nodes[1].maxQuadricError = 1.0f;
        nodes[2].primitiveIndex = 0;
        nodes[2].groupIndex = 2;
        nodes[2].lodLevel = 1;
        nodes[2].maxQuadricError = std::numeric_limits<float>::max();
        nodes[3].primitiveIndex = 0;
        nodes[3].groupIndex = 0;
        nodes[3].lodLevel = 0;
        nodes[3].maxQuadricError = 1.0f;
        nodes[4].primitiveIndex = 0;
        nodes[4].groupIndex = 1;
        nodes[4].lodLevel = 0;
        nodes[4].maxQuadricError = 1.0f;
        nodes[5].primitiveIndex = 1;
        nodes[5].childOffset = 6;
        nodes[5].childCount = 2;
        nodes[5].lodLevel = render::kMeshletStreamInvalidClusterIndex;
        nodes[5].maxQuadricError = std::numeric_limits<float>::max();
        nodes[6].primitiveIndex = 1;
        nodes[6].groupIndex = 3;
        nodes[6].lodLevel = 0;
        nodes[6].maxQuadricError = 1.0f;
        nodes[7].primitiveIndex = 1;
        nodes[7].groupIndex = 4;
        nodes[7].lodLevel = 1;
        nodes[7].maxQuadricError = std::numeric_limits<float>::max();
        for (render::MeshletStreamGPUNode& node : nodes) {
            const uint32_t groupIndex = node.groupIndex;
            node.boundsCenterRadius[2] = groupIndex < groups.size()
                ? groups[groupIndex].boundsCenterRadius[2]
                : 5.5f;
            node.boundsCenterRadius[3] = 1.0f;
        }
        render::MeshletStreamGPUParams params;
        params.culling.viewport[2] = 96.0f;
        params.culling.viewport[3] = 1.0471975512f;
        params.frameIndex = kFrameIndex;
        params.sceneInstanceCount = static_cast<uint32_t>(instances.size());
        params.scenePrimitiveCount = static_cast<uint32_t>(primitives.size());
        params.sceneLodLevelCount = static_cast<uint32_t>(lodLevels.size());
        params.scenePageCount = kScenePageCount;
        params.selectedLodLevel = render::kMeshletStreamNoDebugLODOverride;
        params.flags = render::kMeshletStreamParamEnableGpuLodSelection |
            render::kMeshletStreamParamEnableGpuUnloadRequests;
        params.sceneGroupCount = static_cast<uint32_t>(groups.size());
        params.maxPrimitiveGroupCount = 3;
        params.sceneNodeCount = static_cast<uint32_t>(nodes.size());
        params.traversalWorkerCount = 64;
        params.traversalWorkCapacity = kTraversalWorkCapacity;
        params.activeGroupCount = kActiveGroupCapacity;
        params.maxActiveGroupClusters = 11;
        params.drawTaskCount = kActiveGroupCapacity *
            params.maxActiveGroupClusters *
            render::kMeshletStreamTriangleChunkCount;

        std::array<render::StreamPageTableEntry, kScenePageCount> pageTable{};
        pageTable[0].deviceOffsetAndState = render::packStreamPageTableEntry(
            render::kInvalidStreamDeviceOffsetBytes,
            render::MeshletStreamPageResidencyState::Unloaded);
        pageTable[1].deviceOffsetAndState = render::packStreamPageTableEntry(
            512,
            render::MeshletStreamPageResidencyState::Resident);
        pageTable[1].lastRequestFrame = 3;
        pageTable[2].deviceOffsetAndState = render::packStreamPageTableEntry(
            1536,
            render::MeshletStreamPageResidencyState::LockedFallback);
        pageTable[2].lastRequestFrame = 3;
        pageTable[3].deviceOffsetAndState = render::packStreamPageTableEntry(
            2048,
            render::MeshletStreamPageResidencyState::Resident);
        pageTable[3].lastRequestFrame = 3;
        pageTable[4].deviceOffsetAndState = render::packStreamPageTableEntry(
            4096,
            render::MeshletStreamPageResidencyState::LockedFallback);
        pageTable[4].lastRequestFrame = 3;
        pageTable[5].deviceOffsetAndState = render::packStreamPageTableEntry(
            8192,
            render::MeshletStreamPageResidencyState::Resident);
        pageTable[5].lastRequestFrame = 3;
        const std::array<uint32_t, 5> residentPageIds = {1, 2, 3, 4, 5};

        constexpr uint32_t kPageBufferBytes = 16u * 1024u;
        std::vector<uint32_t> pageWords(kPageBufferBytes / sizeof(uint32_t), 0u);
        static_assert(sizeof(scene::MeshletStreamPayloadHeader) == 112u);
        static_assert(sizeof(scene::MeshletStreamPayloadCluster) == 96u);
        constexpr uint32_t kClusterOffsetBytes =
            sizeof(scene::MeshletStreamPayloadHeader);
        constexpr uint32_t kClusterStrideWords =
            sizeof(scene::MeshletStreamPayloadCluster) / sizeof(uint32_t);
        for (uint32_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
            const uint32_t pageIndex = groups[groupIndex].pageIndex;
            const render::StreamPageTableEntry& entry = pageTable[pageIndex];
            const uint32_t deviceOffsetBytes = render::streamPageTableDeviceOffset(entry);
            if (deviceOffsetBytes == render::kInvalidStreamDeviceOffsetBytes) {
                continue;
            }
            const uint32_t pageWord = deviceOffsetBytes / sizeof(uint32_t);
            const uint32_t payloadBytes =
                kClusterOffsetBytes + groups[groupIndex].clusterCount *
                    sizeof(scene::MeshletStreamPayloadCluster);
            pageWords[pageWord + 2u] = groups[groupIndex].clusterCount;
            pageWords[pageWord + 9u] = kClusterOffsetBytes;
            pageWords[pageWord + 12u] = payloadBytes;
            const uint32_t clusterWord = pageWord + kClusterOffsetBytes / sizeof(uint32_t);
            for (uint32_t clusterIndex = 0; clusterIndex < groups[groupIndex].clusterCount; ++clusterIndex) {
                pageWords[clusterWord + clusterIndex * kClusterStrideWords + 8u] = UINT32_MAX;
            }
        }
        const uint32_t group2ClusterWord =
            render::streamPageTableDeviceOffset(pageTable[groups[2].pageIndex]) /
                sizeof(uint32_t) + kClusterOffsetBytes / sizeof(uint32_t);
        pageWords[group2ClusterWord + 8u] = 0u;
        pageWords[group2ClusterWord + kClusterStrideWords + 8u] = 1u;
        const uint32_t group4ClusterWord =
            render::streamPageTableDeviceOffset(pageTable[groups[4].pageIndex]) /
                sizeof(uint32_t) + kClusterOffsetBytes / sizeof(uint32_t);
        pageWords[group4ClusterWord + 8u] = 3u;
        params.pageBufferBytes = kPageBufferBytes;

        std::vector<uint8_t> requestInit(static_cast<size_t>(kRequestByteSize), 0);
        auto* requestHeader = reinterpret_cast<render::StreamRequestBufferHeader*>(requestInit.data());
        requestHeader->maxLoadRequests = kMaxLoadRequests;
        requestHeader->maxUnloadRequests = kMaxUnloadRequests;
        requestHeader->frameIndex = kFrameIndex;

        std::unique_ptr<render::Buffer> instanceBuffer;
        RHITestResult testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(instances),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "instances",
            instanceBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> primitiveBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(primitives),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "primitives",
            primitiveBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> lodLevelBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(lodLevels),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "lod levels",
            lodLevelBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> groupBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(groups),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "groups",
            groupBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> residentPageBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(residentPageIds),
                .structureStride = sizeof(uint32_t),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "resident pages",
            residentPageBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> pageBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = static_cast<uint64_t>(pageWords.size()) * sizeof(uint32_t),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "stream pages",
            pageBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> nodeBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(nodes),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "hierarchy nodes",
            nodeBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> paramsBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(params),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "params",
            paramsBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> pageTableUploadBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(pageTable),
                .usage = render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "page table upload",
            pageTableUploadBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> requestUploadBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = kRequestByteSize,
                .usage = render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::HostUpload,
            },
            "request upload",
            requestUploadBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> pageTableBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(pageTable),
                .structureStride = sizeof(render::StreamPageTableEntry),
                .usage = render::BufferUsageBits::Storage |
                    render::BufferUsageBits::TransferDestination |
                    render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::Device,
            },
            "page table",
            pageTableBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> requestBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = kRequestByteSize,
                .structureStride = sizeof(uint32_t),
                .usage = render::BufferUsageBits::Storage |
                    render::BufferUsageBits::TransferDestination |
                    render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::Device,
            },
            "request",
            requestBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> activeGroupBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = static_cast<uint64_t>(kActiveGroupCapacity) * sizeof(render::MeshletStreamGPUActiveGroup),
                .structureStride = sizeof(render::MeshletStreamGPUActiveGroup),
                .usage = render::BufferUsageBits::Storage | render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::Device,
            },
            "active groups",
            activeGroupBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> activeHeaderBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(render::MeshletStreamGPUActiveHeader),
                .structureStride = sizeof(render::MeshletStreamGPUActiveHeader),
                .usage = render::BufferUsageBits::Storage | render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::Device,
            },
            "active header",
            activeHeaderBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> drawIndirectBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = render::kMeshletStreamDrawIndirectCommandCount * sizeof(render::MeshletStreamGPUDrawIndirect),
                .structureStride = sizeof(render::MeshletStreamGPUDrawIndirect),
                .usage = render::BufferUsageBits::Storage |
                    render::BufferUsageBits::Indirect |
                    render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::Device,
            },
            "draw indirect",
            drawIndirectBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> traversalHeaderBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(render::MeshletStreamGPUTraversalHeader),
                .structureStride = sizeof(render::MeshletStreamGPUTraversalHeader),
                .usage = render::BufferUsageBits::Storage | render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::Device,
            },
            "traversal header",
            traversalHeaderBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> traversalWorkBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = static_cast<uint64_t>(kTraversalWorkCapacity) *
                    sizeof(render::MeshletStreamGPUTraversalWorkItem),
                .structureStride = sizeof(render::MeshletStreamGPUTraversalWorkItem),
                .usage = render::BufferUsageBits::Storage,
                .memoryLocation = render::MemoryLocation::Device,
            },
            "traversal work",
            traversalWorkBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> activeGroupReadbackBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = activeGroupBuffer->desc().size,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            },
            "active groups readback",
            activeGroupReadbackBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> activeHeaderReadbackBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = activeHeaderBuffer->desc().size,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            },
            "active header readback",
            activeHeaderReadbackBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> drawIndirectReadbackBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = render::kMeshletStreamDrawIndirectCommandCount * sizeof(render::MeshletStreamGPUDrawIndirect),
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            },
            "draw indirect readback",
            drawIndirectReadbackBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> traversalHeaderReadbackBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(render::MeshletStreamGPUTraversalHeader),
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            },
            "traversal header readback",
            traversalHeaderReadbackBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> pageTableReadbackBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = sizeof(pageTable),
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            },
            "page table readback",
            pageTableReadbackBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> requestReadbackBuffer;
        testResult = createBuffer(
            render::BufferDesc{
                .size = kRequestByteSize,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            },
            "request readback",
            requestReadbackBuffer);
        if (!testResult.passed) {
            return testResult;
        }

        result = writeHostBuffer(*instanceBuffer, instances.data(), sizeof(instances));
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(instances) returned ") + toString(result));
        }
        result = writeHostBuffer(*primitiveBuffer, primitives.data(), sizeof(primitives));
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(primitives) returned ") + toString(result));
        }
        result = writeHostBuffer(*lodLevelBuffer, lodLevels.data(), sizeof(lodLevels));
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(lod levels) returned ") + toString(result));
        }
        result = writeHostBuffer(*groupBuffer, groups.data(), sizeof(groups));
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(groups) returned ") + toString(result));
        }
        result = writeHostBuffer(
            *pageBuffer,
            pageWords.data(),
            static_cast<uint64_t>(pageWords.size()) * sizeof(uint32_t));
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(stream pages) returned ") + toString(result));
        }
        result = writeHostBuffer(*nodeBuffer, nodes.data(), sizeof(nodes));
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(hierarchy nodes) returned ") + toString(result));
        }
        result = writeHostBuffer(*paramsBuffer, &params, sizeof(params));
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(params) returned ") + toString(result));
        }
        result = writeHostBuffer(*pageTableUploadBuffer, pageTable.data(), sizeof(pageTable));
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(page table upload) returned ") + toString(result));
        }
        result = writeHostBuffer(*requestUploadBuffer, requestInit.data(), kRequestByteSize);
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(request upload) returned ") + toString(result));
        }
        result = writeHostBuffer(*residentPageBuffer, residentPageIds.data(), sizeof(residentPageIds));
        if (!result) {
            return RHITestResult::fail(std::string("writeHostBuffer(resident pages) returned ") + toString(result));
        }

        std::unique_ptr<render::BindlessHeap> bindlessHeap;
        result = device->createBindlessHeap(render::BindlessHeapDesc{
                .maxSamplers = 0,
                .maxSampledImages = 0,
                .maxBuffers = 15,
            }).transform([&](auto rhiValue) { bindlessHeap = std::move(rhiValue); });
        if (!result || bindlessHeap == nullptr) {
            return RHITestResult::fail(std::string("createBindlessHeap returned ") + toString(result));
        }

        auto allocateStorageBuffer = [&bindlessHeap](
            render::Buffer& buffer,
            const char* label,
            render::BindlessHandle& outHandle) -> RHITestResult {
            render::Result<> bindlessResult = bindlessHeap->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { outHandle = std::move(rhiValue); });
            if (!bindlessResult || !outHandle.valid()) {
                return RHITestResult::fail(std::string("allocateBuffer(") + label + ") returned " + toString(bindlessResult));
            }
            bindlessResult = (buffer).slice().and_then([&](const auto& bufferSlice) { return bindlessHeap->writeStorageBuffer(outHandle, bufferSlice); });
            if (!bindlessResult) {
                return RHITestResult::fail(std::string("writeStorageBuffer(") + label + ") returned " + toString(bindlessResult));
            }
            return RHITestResult::pass();
        };

        render::BindlessHandle instanceHandle;
        testResult = allocateStorageBuffer(*instanceBuffer, "instances", instanceHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle primitiveHandle;
        testResult = allocateStorageBuffer(*primitiveBuffer, "primitives", primitiveHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle lodLevelHandle;
        testResult = allocateStorageBuffer(*lodLevelBuffer, "lod levels", lodLevelHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle groupHandle;
        testResult = allocateStorageBuffer(*groupBuffer, "groups", groupHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle residentPageHandle;
        testResult = allocateStorageBuffer(*residentPageBuffer, "resident pages", residentPageHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle pageHandle;
        testResult = allocateStorageBuffer(*pageBuffer, "stream pages", pageHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle nodeHandle;
        testResult = allocateStorageBuffer(*nodeBuffer, "hierarchy nodes", nodeHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle pageTableHandle;
        testResult = allocateStorageBuffer(*pageTableBuffer, "page table", pageTableHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle paramsHandle;
        testResult = allocateStorageBuffer(*paramsBuffer, "params", paramsHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle requestHandle;
        testResult = allocateStorageBuffer(*requestBuffer, "request", requestHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle activeGroupHandle;
        testResult = allocateStorageBuffer(*activeGroupBuffer, "active groups", activeGroupHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle activeHeaderHandle;
        testResult = allocateStorageBuffer(*activeHeaderBuffer, "active header", activeHeaderHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle drawIndirectHandle;
        testResult = allocateStorageBuffer(*drawIndirectBuffer, "draw indirect", drawIndirectHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle traversalHeaderHandle;
        testResult = allocateStorageBuffer(*traversalHeaderBuffer, "traversal header", traversalHeaderHandle);
        if (!testResult.passed) {
            return testResult;
        }
        render::BindlessHandle traversalWorkHandle;
        testResult = allocateStorageBuffer(*traversalWorkBuffer, "traversal work", traversalWorkHandle);
        if (!testResult.passed) {
            return testResult;
        }

        render::ShaderCompileResult compileResult;
        result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
                .moduleName = "Features/GPUDriven/GPUDrivenStreamAsset",
                .entryPointName = "gpuDrivenStreamAssetTraversalMain",
                .searchPath = kShaderSearchPath,
            }, compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
        if (!result) {
            return RHITestResult::fail(
                std::string("compileSlangShaderToSpirv(traversal) returned ") +
                toString(result) +
                ": " +
                compileResult.diagnostics);
        }
        std::unique_ptr<render::ShaderModule> traversalShader;
        result = device->createShaderModule(render::ShaderModuleDesc{
            .spirv = compileResult.spirv,
        }).transform([&](auto rhiValue) { traversalShader = std::move(rhiValue); });
        if (!result || traversalShader == nullptr) {
            return RHITestResult::fail(std::string("createShaderModule(traversal) returned ") + toString(result));
        }

        std::unique_ptr<render::ComputePipeline> pipeline;
        result = device->createComputePipeline(render::ComputePipelineDesc{
            .computeShader = {traversalShader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(render::MeshletStreamUserPush),
        }).transform([&](auto rhiValue) { pipeline = std::move(rhiValue); });
        if (!result || pipeline == nullptr) {
            return RHITestResult::fail(std::string("createComputePipeline(traversal) returned ") + toString(result));
        }

        render::ShaderCompileResult activeBuildCompileResult;
        result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
                .moduleName = "Features/GPUDriven/GPUDrivenStreamAsset",
                .entryPointName = "gpuDrivenStreamAssetBuildActiveMain",
                .searchPath = kShaderSearchPath,
            }, activeBuildCompileResult.diagnostics).transform([&](auto value) { activeBuildCompileResult = std::move(value); });
        if (!result) {
            return RHITestResult::fail(
                std::string("compileSlangShaderToSpirv(active build) returned ") +
                toString(result) +
                ": " +
                activeBuildCompileResult.diagnostics);
        }
        std::unique_ptr<render::ShaderModule> activeBuildShader;
        result = device->createShaderModule(render::ShaderModuleDesc{
            .spirv = activeBuildCompileResult.spirv,
        }).transform([&](auto rhiValue) { activeBuildShader = std::move(rhiValue); });
        if (!result || activeBuildShader == nullptr) {
            return RHITestResult::fail(std::string("createShaderModule(active build) returned ") + toString(result));
        }

        std::unique_ptr<render::ComputePipeline> activeBuildPipeline;
        result = device->createComputePipeline(render::ComputePipelineDesc{
            .computeShader = {activeBuildShader.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(render::MeshletStreamUserPush),
        }).transform([&](auto rhiValue) { activeBuildPipeline = std::move(rhiValue); });
        if (!result || activeBuildPipeline == nullptr) {
            return RHITestResult::fail(std::string("createComputePipeline(active build) returned ") + toString(result));
        }

        std::unique_ptr<render::CommandPool> commandPool;
        result = device->createCommandPool(*queue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
        if (!result || commandPool == nullptr) {
            return RHITestResult::fail(std::string("createCommandPool returned ") + toString(result));
        }
        std::unique_ptr<render::CommandBuffer> commandBuffer;
        result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { commandBuffer = std::move(rhiValue); });
        if (!result || commandBuffer == nullptr) {
            return RHITestResult::fail(std::string("createCommandBuffer returned ") + toString(result));
        }
        std::unique_ptr<render::Fence> fence;
        result = device->createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
        if (!result || fence == nullptr) {
            return RHITestResult::fail(std::string("createFence returned ") + toString(result));
        }

        result = commandBuffer->begin();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::begin returned ") + toString(result));
        }
        std::array<render::BufferBarrierDesc, 2> uploadBarriers = {{
            render::BufferBarrierDesc{
                .buffer = pageTableBuffer.get(),
                .before = {},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
                .range = {.offset = 0, .size = pageTableBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = requestBuffer.get(),
                .before = {},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
                .range = {.offset = 0, .size = requestBuffer->desc().size},
            },
        }};
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{
            .buffers = uploadBarriers,
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        {
            auto sourceSlice = pageTableUploadBuffer.get()->slice({0, pageTableBuffer->desc().size});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = pageTableBuffer.get()->slice({0, pageTableBuffer->desc().size});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        {
            auto sourceSlice = requestUploadBuffer.get()->slice({0, requestBuffer->desc().size});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = requestBuffer.get()->slice({0, requestBuffer->desc().size});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        std::array<render::BufferBarrierDesc, 2> generalBarriers = {{
            render::BufferBarrierDesc{
                .buffer = pageTableBuffer.get(),
                .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = pageTableBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = requestBuffer.get(),
                .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = requestBuffer->desc().size},
            },
        }};
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{
            .buffers = generalBarriers,
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }

        if (auto commandResult = commandBuffer->bindBindlessHeap(*bindlessHeap); !commandResult) { return RHITestResult::fail(std::string("bindBindlessHeap failed: ") + render::resultToString(commandResult)); }
        render::MeshletStreamUserPush push{
            .pageBuffer = pageHandle.shaderIndex,
            .activeGroupBuffer = activeGroupHandle.shaderIndex,
            .pageTableBuffer = pageTableHandle.shaderIndex,
            .paramsBuffer = paramsHandle.shaderIndex,
            .requestBuffer = requestHandle.shaderIndex,
            .residentPageBuffer = residentPageHandle.shaderIndex,
            .activeHeaderBuffer = activeHeaderHandle.shaderIndex,
            .instanceBuffer = instanceHandle.shaderIndex,
            .primitiveBuffer = primitiveHandle.shaderIndex,
            .lodLevelBuffer = lodLevelHandle.shaderIndex,
            .groupBuffer = groupHandle.shaderIndex,
            .nodeBuffer = nodeHandle.shaderIndex,
            .drawIndirectBuffer = drawIndirectHandle.shaderIndex,
            .traversalHeaderBuffer = traversalHeaderHandle.shaderIndex,
            .traversalWorkBuffer = traversalWorkHandle.shaderIndex,
            .traversalPhase = render::kMeshletStreamTraversalLoadPhase,
        };

        std::array<render::BufferBarrierDesc, 7> activeBuildBarriers = {{
            render::BufferBarrierDesc{
                .buffer = pageTableBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = pageTableBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = requestBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = requestBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = activeGroupBuffer.get(),
                .before = {},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = activeGroupBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = activeHeaderBuffer.get(),
                .before = {},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = activeHeaderBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = drawIndirectBuffer.get(),
                .before = {},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = drawIndirectBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = traversalHeaderBuffer.get(),
                .before = {},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = traversalHeaderBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = traversalWorkBuffer.get(),
                .before = {},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = traversalWorkBuffer->desc().size},
            },
        }};
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{
            .buffers = activeBuildBarriers,
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }

        if (auto commandResult = commandBuffer->bindExecution((activeBuildPipeline)->execution()); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
        push.activeBuildPhase = render::kMeshletStreamActiveBuildResetPhase;
        if (auto commandResult = commandBuffer->pushBindlessData(&push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("pushBindlessData failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->dispatch(1, 1, 1); !commandResult) { return RHITestResult::fail(std::string("dispatch failed: ") + render::resultToString(commandResult)); }

        std::array<render::BufferBarrierDesc, 7> activePhaseBarriers = {{
            render::BufferBarrierDesc{
                .buffer = pageTableBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = pageTableBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = requestBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = requestBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = activeGroupBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = activeGroupBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = activeHeaderBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = activeHeaderBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = drawIndirectBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = drawIndirectBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = traversalHeaderBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = traversalHeaderBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = traversalWorkBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = traversalWorkBuffer->desc().size},
            },
        }};
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{
            .buffers = activePhaseBarriers,
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }

        push.activeBuildPhase = render::kMeshletStreamActiveBuildSeedPhase;
        if (auto commandResult = commandBuffer->pushBindlessData(&push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("pushBindlessData failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->dispatch(1, 1, 1); !commandResult) { return RHITestResult::fail(std::string("dispatch failed: ") + render::resultToString(commandResult)); }

        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{
            .buffers = activePhaseBarriers,
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        push.activeBuildPhase = render::kMeshletStreamActiveBuildRunPhase;
        if (auto commandResult = commandBuffer->pushBindlessData(&push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("pushBindlessData failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->dispatch(1, 1, 1); !commandResult) { return RHITestResult::fail(std::string("dispatch failed: ") + render::resultToString(commandResult)); }

        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{
            .buffers = activePhaseBarriers,
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        push.activeBuildPhase = render::kMeshletStreamActiveBuildFinalizePhase;
        if (auto commandResult = commandBuffer->pushBindlessData(&push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("pushBindlessData failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->dispatch(1, 1, 1); !commandResult) { return RHITestResult::fail(std::string("dispatch failed: ") + render::resultToString(commandResult)); }

        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{
            .buffers = activePhaseBarriers,
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->bindExecution((pipeline)->execution()); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
        push.traversalPhase = render::kMeshletStreamTraversalUnloadPhase;
        push.activeBuildPhase = static_cast<uint32_t>(residentPageIds.size());
        if (auto commandResult = commandBuffer->pushBindlessData(&push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("pushBindlessData failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->dispatch(1, 1, 1); !commandResult) { return RHITestResult::fail(std::string("dispatch failed: ") + render::resultToString(commandResult)); }

        std::array<render::BufferBarrierDesc, 6> readbackBarriers = {{
            render::BufferBarrierDesc{
                .buffer = pageTableBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .range = {.offset = 0, .size = pageTableBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = requestBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .range = {.offset = 0, .size = requestBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = activeGroupBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .range = {.offset = 0, .size = activeGroupBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = activeHeaderBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .range = {.offset = 0, .size = activeHeaderBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = drawIndirectBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .range = {.offset = 0, .size = drawIndirectBuffer->desc().size},
            },
            render::BufferBarrierDesc{
                .buffer = traversalHeaderBuffer.get(),
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .range = {.offset = 0, .size = traversalHeaderBuffer->desc().size},
            },
        }};
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{
            .buffers = readbackBarriers,
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        {
            auto sourceSlice = pageTableBuffer.get()->slice({0, pageTableBuffer->desc().size});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = pageTableReadbackBuffer.get()->slice({0, pageTableBuffer->desc().size});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        {
            auto sourceSlice = requestBuffer.get()->slice({0, requestBuffer->desc().size});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = requestReadbackBuffer.get()->slice({0, requestBuffer->desc().size});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        {
            auto sourceSlice = activeGroupBuffer.get()->slice({0, activeGroupBuffer->desc().size});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = activeGroupReadbackBuffer.get()->slice({0, activeGroupBuffer->desc().size});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        {
            auto sourceSlice = activeHeaderBuffer.get()->slice({0, activeHeaderBuffer->desc().size});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = activeHeaderReadbackBuffer.get()->slice({0, activeHeaderBuffer->desc().size});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        {
            auto sourceSlice = drawIndirectBuffer.get()->slice({0, drawIndirectBuffer->desc().size});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = drawIndirectReadbackBuffer.get()->slice({0, drawIndirectBuffer->desc().size});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        {
            auto sourceSlice = traversalHeaderBuffer.get()->slice({0, traversalHeaderBuffer->desc().size});
            if (!sourceSlice) { return RHITestResult::fail(std::string("source slice failed: ") + render::resultToString(sourceSlice)); }
            auto destinationSlice = traversalHeaderReadbackBuffer.get()->slice({0, traversalHeaderBuffer->desc().size});
            if (!destinationSlice) { return RHITestResult::fail(std::string("destination slice failed: ") + render::resultToString(destinationSlice)); }
            if (auto commandResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return RHITestResult::fail(std::string("copyBuffer failed: ") + render::resultToString(commandResult)); }
        }
        result = commandBuffer->end();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::end returned ") + toString(result));
        }

        render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
        result = queue->submit(render::QueueSubmitDesc{
            .commandBuffers = {commandBuffers, 1},
            .signalFence = fence.get(),
        });
        if (!result) {
            return RHITestResult::fail(std::string("Queue::submit returned ") + toString(result));
        }
        result = fence->wait(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(std::string("Fence::wait returned ") + toString(result));
        }

        std::array<render::StreamPageTableEntry, 6> pageTableResult{};
        if (!readHostBuffer(*pageTableReadbackBuffer, pageTableResult.data(), sizeof(pageTableResult))) {
            return RHITestResult::fail("page table readback buffer did not map");
        }
        std::vector<uint8_t> requestResult(static_cast<size_t>(kRequestByteSize), 0);
        if (!readHostBuffer(*requestReadbackBuffer, requestResult.data(), kRequestByteSize)) {
            return RHITestResult::fail("request readback buffer did not map");
        }
        const auto* actualHeader =
            reinterpret_cast<const render::StreamRequestBufferHeader*>(requestResult.data());
        const auto* actualPageIds = reinterpret_cast<const uint32_t*>(
            requestResult.data() + sizeof(render::StreamRequestBufferHeader));
        if (actualHeader->loadCounter != 1 ||
            actualHeader->unloadCounter != 1 ||
            actualHeader->loadOverflowCounter != 0 ||
            actualHeader->unloadOverflowCounter != 0 ||
            actualHeader->invalidPageCounter != 0 ||
            actualPageIds[0] != 0 ||
            actualPageIds[kMaxLoadRequests] != 5) {
            return RHITestResult::fail("traversal demand shader did not emit expected load/unload requests");
        }
        if (pageTableResult[0].lastRequestFrame != kFrameIndex ||
            pageTableResult[1].lastRequestFrame != kFrameIndex ||
            pageTableResult[2].lastRequestFrame != kFrameIndex ||
            pageTableResult[3].lastRequestFrame != kFrameIndex ||
            pageTableResult[4].lastRequestFrame != kFrameIndex ||
            pageTableResult[5].lastRequestFrame == kFrameIndex) {
            return RHITestResult::fail("traversal demand shader did not mark selected pages conservatively");
        }
        render::MeshletStreamGPUTraversalHeader traversalHeaderResult;
        if (!readHostBuffer(
                *traversalHeaderReadbackBuffer,
                &traversalHeaderResult,
                sizeof(traversalHeaderResult))) {
            return RHITestResult::fail("traversal header readback buffer did not map");
        }
        if (traversalHeaderResult.writeCounter != nodes.size() ||
            traversalHeaderResult.readCounter < traversalHeaderResult.writeCounter ||
            traversalHeaderResult.taskCounter != 0 ||
            traversalHeaderResult.overflowCount != 0 ||
            traversalHeaderResult.frameIndex != kFrameIndex) {
            return RHITestResult::fail("persistent traversal queue did not drain as expected");
        }
        render::MeshletStreamGPUActiveHeader activeHeaderResult;
        if (!readHostBuffer(*activeHeaderReadbackBuffer, &activeHeaderResult, sizeof(activeHeaderResult))) {
            return RHITestResult::fail("active header readback buffer did not map");
        }
        std::array<render::MeshletStreamGPUActiveGroup, kActiveGroupCapacity> activeGroupsResult{};
        if (!readHostBuffer(*activeGroupReadbackBuffer, activeGroupsResult.data(), sizeof(activeGroupsResult))) {
            return RHITestResult::fail("active group readback buffer did not map");
        }
        if (activeHeaderResult.activeGroupCount != 3 ||
            activeHeaderResult.activeGroupCapacity != kActiveGroupCapacity ||
            activeHeaderResult.maxActiveGroupClusters != params.maxActiveGroupClusters ||
            activeHeaderResult.overflowCount != 0 ||
            activeHeaderResult.frameIndex != kFrameIndex) {
            return RHITestResult::fail("active table header was not built as expected");
        }
        render::MeshletStreamGPUDrawIndirect drawIndirectResult;
        if (!readHostBuffer(*drawIndirectReadbackBuffer, &drawIndirectResult, sizeof(drawIndirectResult))) {
            return RHITestResult::fail("draw indirect readback buffer did not map");
        }
        if (drawIndirectResult.groupCountX !=
                activeHeaderResult.activeGroupCount *
                    activeHeaderResult.maxActiveGroupClusters *
                    render::kMeshletStreamTriangleChunkCount ||
            drawIndirectResult.groupCountY != 1 ||
            drawIndirectResult.groupCountZ != 1) {
            return RHITestResult::fail("active table did not generate the expected indirect mesh task command");
        }

        bool foundResidentFinePage0 = false;
        bool foundFallbackPage = false;
        bool foundResidentFinePage = false;
        for (uint32_t index = 0; index < activeHeaderResult.activeGroupCount; ++index) {
            const render::MeshletStreamGPUActiveGroup& group = activeGroupsResult[index];
            if (group.pageIndex == 1 &&
                group.clusterCount == groupClusterCounts[1] &&
                group.materialIndex == instances[0].materialIndex &&
                group.instanceIndex == 0u &&
                group.clusterSelectionMask == 0x1fu &&
                group.flags == render::kMeshletStreamActiveGroupResident) {
                foundResidentFinePage0 = true;
            }
            if (group.pageIndex == 2 &&
                group.clusterCount == groupClusterCounts[2] &&
                group.materialIndex == instances[0].materialIndex &&
                group.instanceIndex == 0u &&
                group.clusterSelectionMask == 0x1u &&
                group.flags == render::kMeshletStreamActiveGroupResident) {
                foundFallbackPage = true;
            }
            if (group.pageIndex == 3 &&
                group.clusterCount == groupClusterCounts[3] &&
                group.materialIndex == instances[1].materialIndex &&
                group.instanceIndex == 1u &&
                group.clusterSelectionMask == 0x7ffu &&
                group.flags == render::kMeshletStreamActiveGroupResident) {
                foundResidentFinePage = true;
            }
        }
        if (!foundResidentFinePage0 || !foundFallbackPage || !foundResidentFinePage) {
            return RHITestResult::fail("active table did not compact group-level fine and fallback selections");
        }

        (void)device->waitIdle();
        return RHITestResult::pass();
    }
};

class RenderGraphRTXDIPreviewTest : public RHITest {
public:
    RenderGraphRTXDIPreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_rtxdi_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, true, true);
        if (!result) {
            return RHITestResult::skip(
                std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderSampleLoadResult sample;
        std::string message;
        if (!render::loadBuiltInRenderSample("rtxdi-sample", sample, message)) {
            return RHITestResult::fail(message);
        }
        preview.setEnvironment(sampleEnvironmentSettings(sample.desc));
        constexpr uint32_t kRelaxFrameCount = 8;
        for (uint32_t frame = 0; frame < kRelaxFrameCount; ++frame) {
            result = preview.render(sample.graph, 256, 256, sample.desc.previewOutput);
            if (!result) {
                if (frame == 0 && render::hasError(result, render::Error::Unsupported)) {
                    return RHITestResult::skip(
                        std::string("RTXDI/RELAX graph is unsupported on this device: ") + preview.lastLog());
                }
                return RHITestResult::fail(
                    std::string("RTXDI/RELAX frame ") +
                    std::to_string(frame) +
                    " returned " +
                    toString(result) +
                    ": " +
                    preview.lastLog());
            }
        }

        const uint32_t visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 128) {
            return RHITestResult::fail(
                std::string("RTXDI/RELAX graph produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }

        const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        const std::filesystem::path outputPath = context.outputDirectory / "render_graph_rtxdi_preview.png";
        if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), message)) {
            return RHITestResult::fail(message);
        }

        result = preview.render(sample.graph, 256, 256, "Confidence.diffuseConfidence");
        if (!result) {
            return RHITestResult::fail(
                std::string("RTXDI diffuse confidence readback returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const auto* confidenceBytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        const size_t confidencePixelCount =
            static_cast<size_t>(preview.width()) * static_cast<size_t>(preview.height());
        uint8_t minimumConfidence = std::numeric_limits<uint8_t>::max();
        uint8_t maximumConfidence = 0;
        for (size_t pixelIndex = 0; pixelIndex < confidencePixelCount; ++pixelIndex) {
            minimumConfidence = std::min(minimumConfidence, confidenceBytes[pixelIndex]);
            maximumConfidence = std::max(maximumConfidence, confidenceBytes[pixelIndex]);
        }
        if (maximumConfidence == 0 || minimumConfidence == maximumConfidence) {
            return RHITestResult::fail(
                "RTXDI diffuse confidence output is empty or constant");
        }
        return RHITestResult::pass("wrote RTXDI RELAX preview");
    }
};

#if defined(METALLIC_HAS_RTXCR) && METALLIC_HAS_RTXCR && \
    defined(METALLIC_HAS_RTXCR_GEOMETRY) && METALLIC_HAS_RTXCR_GEOMETRY && \
    defined(METALLIC_HAS_RTXCR_ASSETS) && METALLIC_HAS_RTXCR_ASSETS
class RenderGraphRTXCRMaterialPreviewTest : public RHITest {
public:
    RenderGraphRTXCRMaterialPreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_rtxcr_material_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderSampleLoadResult sample;
        std::string message;
        if (!render::loadBuiltInRenderSample("rtxcr-material-sample", sample, message)) {
            return RHITestResult::fail(message);
        }

        render::RenderGraphPreviewRenderer preview;
        preview.setEnvironment(sampleEnvironmentSettings(sample.desc));
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(
                std::string("RenderGraphPreviewRenderer::initialize returned ") +
                toString(result));
        }
        result = preview.render(sample.graph, 768, 432, sample.desc.previewOutput);
        if (!result) {
            return RHITestResult::fail(
                std::string("RTXCR material preview returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        // AutoExposure meters the HDRI-dominated frame to middle gray, so the
        // old >120 bright-pixel check no longer matches the sample graph.
        const uint32_t visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 1024) {
            return RHITestResult::fail(
                std::string("RTXCR material preview produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }

        const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        const std::filesystem::path outputPath =
            context.outputDirectory / "render_graph_rtxcr_material_preview.png";
        if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), message)) {
            return RHITestResult::fail(message);
        }
        return RHITestResult::pass("wrote " + outputPath.string());
    }
};
#endif

class RenderGraphOpenPBRPathTracingSamplePreviewTest : public RHITest {
public:
    RenderGraphOpenPBRPathTracingSamplePreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_openpbr_pathtracing_sample_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderSampleLoadResult sample;
        std::string message;
        if (!render::loadBuiltInRenderSample("pathtracing-sample", sample, message)) {
            return RHITestResult::fail(message);
        }

        render::RenderGraphNode* pathTrace = sample.graph.findNode("PathTrace");
        if (pathTrace == nullptr) {
            return RHITestResult::fail("OpenPBR PathTracingSample is missing PathTrace node");
        }
        // User-reported close view whose glass sphere exposes a horizontal band.
        if (!sample.graph.setNodeRuntimeProperty(pathTrace->id, "maxDepth", 12) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "samples", 2) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "accumulate", false) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "camera.eye", {-0.008599f, 0.073623f, 0.058931f}) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "camera.center", {-1.384997f, -0.182991f, 2.025709f})) {
            return RHITestResult::fail("failed to set OpenPBR PathTracingSample preview runtime properties");
        }

        render::RenderGraphPreviewRenderer preview;
        preview.setEnvironment(sampleEnvironmentSettings(sample.desc));
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        result = preview.render(sample.graph, 576, 300, sample.desc.previewOutput);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("OpenPBR PathTracingSample is unsupported on this device: ") +
                    preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("OpenPBR PathTracingSample render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        if (preview.lastLog().find("environment map does not exist") != std::string::npos ||
            preview.lastLog().find("failed to decode environment map") != std::string::npos ||
            preview.lastLog().find("decoded environment map is too large") != std::string::npos) {
            return RHITestResult::fail(
                std::string("OpenPBR PathTracingSample did not load the HDRI environment: ") +
                preview.lastLog());
        }

        const uint32_t visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 64) {
            return RHITestResult::fail(
                std::string("OpenPBR PathTracingSample produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }

        const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        const std::filesystem::path outputPath =
            context.outputDirectory / "render_graph_openpbr_pathtracing_sample_preview.png";
        if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), message)) {
            return RHITestResult::fail(message);
        }

        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};

class RenderGraphOpenPBRPathTracingDebugViewsTest : public RHITest {
public:
    RenderGraphOpenPBRPathTracingDebugViewsTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_openpbr_pathtracing_debug_views";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderSampleLoadResult sample;
        std::string message;
        if (!render::loadBuiltInRenderSample("pathtracing-sample", sample, message)) {
            return RHITestResult::fail(message);
        }

        render::RenderGraphNode* pathTrace = sample.graph.findNode("PathTrace");
        if (pathTrace == nullptr) {
            return RHITestResult::fail("OpenPBR PathTracingSample is missing PathTrace node");
        }
        if (!sample.graph.setNodeRuntimeProperty(pathTrace->id, "maxDepth", 12) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "samples", 2) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "accumulate", false) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "camera.eye", {-0.001590f, 0.072671f, 0.069807f}) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "camera.center", {-2.046089f, 0.350581f, 1.323329f})) {
            return RHITestResult::fail("failed to set OpenPBR debug-view camera properties");
        }

        render::RenderGraphPreviewRenderer preview;
        preview.setEnvironment(sampleEnvironmentSettings(sample.desc));
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }
        // Keep the production exposure and ACES LUT chain: display/data diagnostics
        // must publish their encoding and bypass scene exposure/grading at runtime.

        // Initial readiness publishes fallback geometry. Camera-dependent LOD
        // feedback still refines it over subsequent frames, so one-frame debug
        // captures can otherwise compare different silhouettes and normals.
        if (!sample.graph.setNodeRuntimeProperty(pathTrace->id, "debugView", "geometryNormal")) {
            return RHITestResult::fail("failed to configure OpenPBR geometry warmup");
        }
        std::vector<uint32_t> previousGeometryPixels;
        uint32_t stableGeometryFrames = 0;
        bool geometrySettled = false;
        for (uint32_t frame = 0; frame < 256; ++frame) {
            result = preview.render(sample.graph, 576, 300, sample.desc.previewOutput);
            if (!result) {
                if (render::hasError(result, render::Error::Unsupported)) {
                    return RHITestResult::skip("OpenPBR debug warmup is unsupported: " + preview.lastLog());
                }
                return RHITestResult::fail("OpenPBR debug warmup failed: " + preview.lastLog());
            }
            const auto* streamer = preview.subsystemHost()->get<render::StreamerSubsystem>();
            const bool sceneReady = streamer != nullptr && streamer->sceneReadiness().ready;
            stableGeometryFrames = sceneReady && previousGeometryPixels == preview.pixels()
                ? stableGeometryFrames + 1 : 0;
            previousGeometryPixels = preview.pixels();
            if (frame >= 31 && stableGeometryFrames >= 8) {
                geometrySettled = true;
                break;
            }
        }
        if (!geometrySettled) {
            return RHITestResult::fail("OpenPBR debug geometry did not stabilize within 256 frames");
        }

        struct DebugCase {
            const char* name;
            const char* view;
            const char* enabledFlag;
        };
        const std::array debugFlags{
            "debugDisableNormalMap",
            "debugForceGeometryNormal",
            "debugDisableMaterialTextures",
            "debugDisableDirectLighting",
            "debugUseOpaqueShadows",
            "debugDisableShadows",
            "debugDisableVolumeAttenuation",
            "debugDisableTransmission",
        };
        const std::array cases{
            DebugCase{"final", "final", nullptr},
            DebugCase{"geometry_normal", "geometryNormal", nullptr},
            DebugCase{"shading_normal", "shadingNormal", nullptr},
            DebugCase{"mapped_normal", "mappedNormal", nullptr},
            DebugCase{"tangent", "tangent", nullptr},
            DebugCase{"bitangent", "bitangent", nullptr},
            DebugCase{"tangent_handedness", "tangentHandedness", nullptr},
            DebugCase{"texcoord", "texcoord", nullptr},
            DebugCase{"front_face", "frontFace", nullptr},
            DebugCase{"shading_side", "shadingSide", nullptr},
            DebugCase{"triangle", "triangle", nullptr},
            DebugCase{"base_color", "baseColor", nullptr},
            DebugCase{"normal_texture", "normalTexture", nullptr},
            DebugCase{"shadow_transmittance", "shadowTransmittance", nullptr},
            DebugCase{"mapped_no_normal_map", "mappedNormal", "debugDisableNormalMap"},
            DebugCase{"mapped_force_geometry", "mappedNormal", "debugForceGeometryNormal"},
            DebugCase{"final_no_material_textures", "final", "debugDisableMaterialTextures"},
            DebugCase{"final_no_direct_lighting", "final", "debugDisableDirectLighting"},
            DebugCase{"final_opaque_shadows", "final", "debugUseOpaqueShadows"},
            DebugCase{"final_unoccluded", "final", "debugDisableShadows"},
            DebugCase{"final_no_volume_attenuation", "final", "debugDisableVolumeAttenuation"},
            DebugCase{"final_no_transmission", "final", "debugDisableTransmission"},
            DebugCase{"shadow_opaque", "shadowTransmittance", "debugUseOpaqueShadows"},
            DebugCase{"shadow_unoccluded", "shadowTransmittance", "debugDisableShadows"},
        };

        std::vector<uint32_t> geometryNormalPixels;
        std::vector<uint32_t> shadingNormalPixels;
        std::vector<uint32_t> frontFacePixels;
        std::vector<uint32_t> mappedNoNormalMapPixels;
        std::vector<uint32_t> mappedForceGeometryPixels;
        std::vector<uint32_t> shadowTransmittancePixels;
        std::vector<uint32_t> shadowOpaquePixels;
        std::vector<uint32_t> shadowUnoccludedPixels;
        sample.graph.clearDirty();
        for (const DebugCase& debugCase : cases) {
            for (const char* flag : debugFlags) {
                if (!sample.graph.setNodeRuntimeProperty(pathTrace->id, flag, false)) {
                    return RHITestResult::fail(std::string("failed to clear OpenPBR debug flag ") + flag);
                }
            }
            if (!sample.graph.setNodeRuntimeProperty(pathTrace->id, "debugView", debugCase.view) ||
                (debugCase.enabledFlag != nullptr &&
                 !sample.graph.setNodeRuntimeProperty(pathTrace->id, debugCase.enabledFlag, true))) {
                return RHITestResult::fail(std::string("failed to set OpenPBR debug case ") + debugCase.name);
            }
            if (sample.graph.dirty()) {
                return RHITestResult::fail(std::string("OpenPBR debug case dirtied graph: ") + debugCase.name);
            }

            result = preview.render(sample.graph, 576, 300, sample.desc.previewOutput);
            if (!result) {
                if (render::hasError(result, render::Error::Unsupported)) {
                    return RHITestResult::skip(
                        std::string("OpenPBR debug views are unsupported on this device: ") +
                        preview.lastLog());
                }
                return RHITestResult::fail(
                    std::string("OpenPBR debug case render returned ") +
                    toString(result) +
                    " for " +
                    debugCase.name +
                    ": " +
                    preview.lastLog());
            }
            if (countVisiblePixels(preview.pixels()) < 512) {
                return RHITestResult::fail(
                    std::string("OpenPBR debug case produced too few visible pixels: ") +
                    debugCase.name);
            }

            const std::string caseName(debugCase.name);
            if (caseName == "geometry_normal") {
                geometryNormalPixels = preview.pixels();
            }
            if (caseName == "shading_normal") {
                shadingNormalPixels = preview.pixels();
            }
            if (caseName == "front_face") {
                frontFacePixels = preview.pixels();
            }
            if (caseName == "mapped_no_normal_map") {
                mappedNoNormalMapPixels = preview.pixels();
            }
            if (caseName == "mapped_force_geometry") {
                mappedForceGeometryPixels = preview.pixels();
            }
            if (caseName == "shadow_transmittance") {
                shadowTransmittancePixels = preview.pixels();
            }
            if (caseName == "shadow_opaque") {
                shadowOpaquePixels = preview.pixels();
            }
            if (caseName == "shadow_unoccluded") {
                shadowUnoccludedPixels = preview.pixels();
            }

            const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
            const std::filesystem::path outputPath =
                context.outputDirectory /
                (std::string("render_graph_openpbr_debug_") + debugCase.name + ".png");
            if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), message)) {
                return RHITestResult::fail(message);
            }
        }

        for (const char* flag : debugFlags) {
            if (!sample.graph.setNodeRuntimeProperty(pathTrace->id, flag, false)) {
                return RHITestResult::fail(std::string("failed to clear OpenPBR stability flag ") + flag);
            }
        }
        if (!sample.graph.setNodeRuntimeProperty(pathTrace->id, "accumulate", true) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "debugView", "shadowTransmittance")) {
            return RHITestResult::fail("failed to configure accumulated OpenPBR debug stability check");
        }
        result = preview.render(sample.graph, 576, 300, sample.desc.previewOutput);
        if (!result) {
            return RHITestResult::fail(
                std::string("first accumulated OpenPBR debug render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const std::vector<uint32_t> firstStableDebugPixels = preview.pixels();
        result = preview.render(sample.graph, 576, 300, sample.desc.previewOutput);
        if (!result) {
            return RHITestResult::fail(
                std::string("second accumulated OpenPBR debug render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const uint64_t accumulatedDebugDifference =
            sumAbsoluteRgbDifference(firstStableDebugPixels, preview.pixels());
        if (accumulatedDebugDifference != 0) {
            return RHITestResult::fail(
                "OpenPBR debug view changed while accumulation was enabled: difference=" +
                std::to_string(accumulatedDebugDifference));
        }

        constexpr uint32_t kDebugWidth = 576;
        constexpr uint32_t kDebugHeight = 300;
        const size_t debugPixelCount = static_cast<size_t>(kDebugWidth) * kDebugHeight;
        if (geometryNormalPixels.size() != debugPixelCount ||
            shadingNormalPixels.size() != debugPixelCount ||
            frontFacePixels.size() != debugPixelCount ||
            mappedNoNormalMapPixels.size() != debugPixelCount ||
            mappedForceGeometryPixels.size() != debugPixelCount ||
            shadowTransmittancePixels.size() != debugPixelCount ||
            shadowOpaquePixels.size() != debugPixelCount ||
            shadowUnoccludedPixels.size() != debugPixelCount ||
            firstStableDebugPixels.size() != debugPixelCount ||
            preview.pixels().size() != debugPixelCount) {
            return RHITestResult::fail("OpenPBR captured debug views have unexpected dimensions");
        }

        constexpr uint64_t kNormalDebugDifferenceTolerance = 1024;
        const uint64_t normalBypassDifference =
            sumAbsoluteRgbDifference(shadingNormalPixels, mappedNoNormalMapPixels);
        if (normalBypassDifference > kNormalDebugDifferenceTolerance) {
            return RHITestResult::fail(
                "OpenPBR disable-normal-map view did not match shading normals: difference=" +
                std::to_string(normalBypassDifference));
        }
        const uint64_t geometryOverrideDifference =
            sumAbsoluteRgbDifference(geometryNormalPixels, mappedForceGeometryPixels);
        if (geometryOverrideDifference > kNormalDebugDifferenceTolerance) {
            return RHITestResult::fail(
                "OpenPBR force-geometry-normal view did not match geometry normals: difference=" +
                std::to_string(geometryOverrideDifference));
        }
        if (sumAbsoluteRgbDifference(shadowTransmittancePixels, shadowOpaquePixels) < 1024 ||
            sumAbsoluteRgbDifference(shadowTransmittancePixels, shadowUnoccludedPixels) < 1024) {
            return RHITestResult::fail("OpenPBR shadow debug modes did not produce distinct visibility results");
        }

        std::unordered_set<uint32_t> geometryNormalBins;
        uint32_t surfacePixelCount = 0;
        uint32_t backFacePixelCount = 0;
        for (uint32_t y = 120; y < 240; ++y) {
            for (uint32_t x = 170; x < 300; ++x) {
                const size_t pixelIndex = static_cast<size_t>(y) * kDebugWidth + x;
                const uint32_t frontFacePixel = frontFacePixels[pixelIndex];
                const uint32_t frontFaceR = frontFacePixel & 0xffu;
                const uint32_t frontFaceG = (frontFacePixel >> 8u) & 0xffu;
                const uint32_t frontFaceB = (frontFacePixel >> 16u) & 0xffu;
                const auto nearCode = [](uint32_t actual, uint32_t expected) {
                    return std::abs(int(actual) - int(expected)) <= 1;
                };
                // These authored display code values must be unchanged by the working basis,
                // auto exposure or the ACES output LUT (FP16 storage permits one code value).
                const bool isFrontFace = nearCode(frontFaceR, 26u) && nearCode(frontFaceG, 230u) && nearCode(frontFaceB, 51u);
                const bool isBackFace = nearCode(frontFaceR, 230u) && nearCode(frontFaceG, 26u) && nearCode(frontFaceB, 51u);
                if (!isFrontFace && !isBackFace) {
                    continue;
                }

                ++surfacePixelCount;
                const uint32_t geometryPixel = geometryNormalPixels[pixelIndex];
                const uint32_t r = geometryPixel & 0xffu;
                const uint32_t g = (geometryPixel >> 8u) & 0xffu;
                const uint32_t b = (geometryPixel >> 16u) & 0xffu;
                geometryNormalBins.insert((r >> 4u) | ((g >> 4u) << 4u) | ((b >> 4u) << 8u));

                if (isBackFace) {
                    ++backFacePixelCount;
                }
            }
        }
        if (surfacePixelCount < 1024) {
            return RHITestResult::fail(
                "OpenPBR primary glass sphere debug ROI contains too few surface pixels: pixels=" +
                std::to_string(surfacePixelCount));
        }
        if (geometryNormalBins.size() < 8) {
            return RHITestResult::fail(
                "OpenPBR geometry normals collapsed across the glass sphere: bins=" +
                std::to_string(geometryNormalBins.size()));
        }
        if (backFacePixelCount != 0) {
            return RHITestResult::fail(
                "OpenPBR primary glass sphere contains false back faces: pixels=" +
                std::to_string(backFacePixelCount));
        }

        return RHITestResult::pass("wrote OpenPBR path-tracing debug views");
    }
};

class RenderGraphOpenPBRPathTracingEnvironmentRotationTest : public RHITest {
public:
    RenderGraphOpenPBRPathTracingEnvironmentRotationTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_openpbr_pathtracing_environment_rotation";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::RenderSampleLoadResult sample;
        std::string message;
        if (!render::loadBuiltInRenderSample("pathtracing-sample", sample, message)) {
            return RHITestResult::fail(message);
        }

        render::RenderGraphNode* pathTrace = sample.graph.findNode("PathTrace");
        if (pathTrace == nullptr) {
            return RHITestResult::fail("OpenPBR PathTracingSample is missing PathTrace node");
        }
        if (!sample.graph.setNodeRuntimeProperty(pathTrace->id, "maxDepth", 4) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "samples", 1) ||
            !sample.graph.setNodeRuntimeProperty(pathTrace->id, "accumulate", false)) {
            return RHITestResult::fail("failed to set OpenPBR environment rotation test runtime properties");
        }

        render::RenderGraphPreviewRenderer preview;
        render::EnvironmentSettings environment = sampleEnvironmentSettings(sample.desc);
        environment.rotationDegrees = 0.0f;
        preview.setEnvironment(environment);
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        result = preview.render(sample.graph, 96, 96, sample.desc.previewOutput);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("OpenPBR PathTracingSample is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("initial OpenPBR rotation render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const std::vector<uint32_t> rotation0Pixels = preview.pixels();

        environment.rotationDegrees = 90.0f;
        preview.setEnvironment(environment);
        result = preview.render(sample.graph, 96, 96, sample.desc.previewOutput);
        if (!result) {
            return RHITestResult::fail(
                std::string("rotated OpenPBR environment render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const uint64_t difference = sumAbsoluteRgbDifference(rotation0Pixels, preview.pixels());
        if (difference < 4096) {
            return RHITestResult::fail(
                std::string("environment rotation did not materially affect path tracing output, diff=") +
                std::to_string(difference));
        }

        return RHITestResult::pass(std::string("environment rotation diff=") + std::to_string(difference));
    }
};

class RenderGraphScenePathTraceMaterialTexturesPreviewTest : public RHITest {
public:
    RenderGraphScenePathTraceMaterialTexturesPreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_scene_path_trace_material_textures_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraphProperties properties{
            {"path", PROJECT_SOURCE_DIR "/Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"},
            {"maxDepth", 2},
            {"samples", 1},
            {"accumulate", false},
        };
        render::RenderGraph graph;
        graph.setName("ScenePathTraceMaterialTexturesPreview");
        graph.addNode("ScenePathTracePass", "PathTrace", properties);
        graph.markOutput("PathTrace.color");

        result = preview.render(graph, 128, 128);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("ScenePathTracePass is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("ScenePathTracePass textured material render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        const uint32_t visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("ScenePathTracePass textured material preview produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }

        std::string outputMessage;
        const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        const std::filesystem::path outputPath =
            context.outputDirectory / "render_graph_scene_path_trace_material_textures_preview.png";
        if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), outputMessage)) {
            return RHITestResult::fail(outputMessage);
        }

        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};

class RenderGraphScenePathTraceTransmissionTexturesPreviewTest : public RHITest {
public:
    RenderGraphScenePathTraceTransmissionTexturesPreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_scene_path_trace_transmission_textures_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::filesystem::path scenePath;
        std::string message;
        if (!writeTransmissionTextureScene(context.outputDirectory / "transmission-texture-scene", scenePath, message)) {
            return RHITestResult::fail(message);
        }

        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraphProperties properties{
            {"path", scenePath.string()},
            {"maxDepth", 1},
            {"samples", 1},
            {"accumulate", false},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 45.0f},
                {"znear", 0.001f},
                {"zfar", 10.0f},
                {"eye", {0.0f, 0.0f, 2.0f}},
                {"center", {0.0f, 0.0f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
        render::RenderGraph graph;
        graph.setName("ScenePathTraceTransmissionTexturesPreview");
        graph.addNode("ScenePathTracePass", "PathTrace", properties);
        graph.markOutput("PathTrace.color");

        result = preview.render(graph, 96, 96);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("ScenePathTracePass is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("ScenePathTracePass transmission texture render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        uint32_t redPixelCount = 0;
        for (uint32_t pixel : preview.pixels()) {
            const uint8_t r = static_cast<uint8_t>(pixel & 0xffu);
            const uint8_t g = static_cast<uint8_t>((pixel >> 8u) & 0xffu);
            const uint8_t b = static_cast<uint8_t>((pixel >> 16u) & 0xffu);
            if (r > 48 && r > g + 24 && r > b + 24) {
                ++redPixelCount;
            }
        }
        if (redPixelCount < 1024) {
            return RHITestResult::fail(
                std::string("transmission texture preview expected visible red diffuse pixels, got red=") +
                std::to_string(redPixelCount));
        }

        const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        const std::filesystem::path outputPath =
            context.outputDirectory / "render_graph_scene_path_trace_transmission_textures_preview.png";
        if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), message)) {
            return RHITestResult::fail(message);
        }

        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};

class RenderGraphScenePathTraceAlphaMaskPreviewTest : public RHITest {
public:
    RenderGraphScenePathTraceAlphaMaskPreviewTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_scene_path_trace_alpha_mask_preview";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::filesystem::path scenePath;
        std::string message;
        if (!writeAlphaMaskScene(context.outputDirectory / "alpha-mask-scene", scenePath, message)) {
            return RHITestResult::fail(message);
        }

        render::RenderGraphPreviewRenderer preview;
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, true);
        if (!result) {
            return RHITestResult::skip(std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }

        render::RenderGraphProperties properties{
            {"path", scenePath.string()},
            {"maxDepth", 1},
            {"samples", 1},
            {"accumulate", false},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 45.0f},
                {"znear", 0.001f},
                {"zfar", 10.0f},
                {"eye", {0.0f, 0.0f, 2.0f}},
                {"center", {0.0f, 0.0f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
        render::RenderGraph graph;
        graph.setName("ScenePathTraceAlphaMaskPreview");
        graph.addNode("ScenePathTracePass", "PathTrace", properties);
        graph.markOutput("PathTrace.color");

        result = preview.render(graph, 96, 96);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("ScenePathTracePass is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("ScenePathTracePass alpha mask render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        uint32_t redPixelCount = 0;
        uint32_t bluePixelCount = 0;
        for (uint32_t pixel : preview.pixels()) {
            const uint8_t r = static_cast<uint8_t>(pixel & 0xffu);
            const uint8_t g = static_cast<uint8_t>((pixel >> 8u) & 0xffu);
            const uint8_t b = static_cast<uint8_t>((pixel >> 16u) & 0xffu);
            if (r > 24 && r > g + 24 && r > b + 24) {
                ++redPixelCount;
            }
            if (b > 24 && b > r + 24 && b > g + 24) {
                ++bluePixelCount;
            }
        }
        if (redPixelCount < 1024 || bluePixelCount < 1024) {
            return RHITestResult::fail(
                std::string("alpha mask preview expected red masked pixels and blue revealed pixels, got red=") +
                std::to_string(redPixelCount) +
                " blue=" +
                std::to_string(bluePixelCount));
        }

        const auto* bytes = reinterpret_cast<const uint8_t*>(preview.pixels().data());
        const std::filesystem::path outputPath =
            context.outputDirectory / "render_graph_scene_path_trace_alpha_mask_preview.png";
        if (!saveRgba8Png(outputPath, bytes, preview.width(), preview.height(), message)) {
            return RHITestResult::fail(message);
        }

        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};


METALLIC_REGISTER_RHI_TEST(RenderGraphPreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphBunnyWireframePreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphBunnyCameraSyncTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphSceneRayQueryVisualizationPreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphSceneMaterialVisualizationPreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphScenePathTracePreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphSharcStagesTest);
#if defined(METALLIC_HAS_RTXCR) && METALLIC_HAS_RTXCR && \
    defined(METALLIC_HAS_RTXCR_GEOMETRY) && METALLIC_HAS_RTXCR_GEOMETRY && \
    defined(METALLIC_HAS_RTXCR_ASSETS) && METALLIC_HAS_RTXCR_ASSETS
METALLIC_REGISTER_RHI_TEST(RenderGraphRTXCRMaterialPreviewTest);
#endif
METALLIC_REGISTER_RHI_TEST(GPUDrivenPreviewGeometryDedupPlanTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphGPUDrivenStreamAssetTraversalDemandTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphRTXDIPreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphOpenPBRPathTracingSamplePreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphOpenPBRPathTracingDebugViewsTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphOpenPBRPathTracingEnvironmentRotationTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphScenePathTraceMaterialTexturesPreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphScenePathTraceTransmissionTexturesPreviewTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphScenePathTraceAlphaMaskPreviewTest);

} // namespace
} // namespace metallic::tests::rg_preview_tests
