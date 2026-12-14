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

namespace metallic::tests::rg_stream_render_tests {
namespace {

using namespace rg_test_detail;

class ConfigurableRenderSubsystemProbe final : public render::IRenderSubsystem {
public:
    struct Desc {
        uint32_t value = 0;
    };

    static constexpr render::RenderSubsystemId kSubsystemId = "test.configurable";

    render::Result<> initialize(
        const render::RenderSubsystemInitContext& context,
        std::string&) override
    {
        const Desc* desc = context.host.configuration<ConfigurableRenderSubsystemProbe>();
        observedValue = desc != nullptr ? desc->value : 0;
        return {};
    }

    uint32_t observedValue = 0;
};

class RenderGraphVisibilityBufferPassSmokeTest : public RHITest {
public:
    RenderGraphVisibilityBufferPassSmokeTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_gpu_driven_preview_pass_smoke";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic VisibilityBufferPass Smoke Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableMeshShader = true,
                .enableTaskShader = true,
                .enableTaskShaderSubgroupBallot = true,
                .enableGeometryShader = true,
                .enableSubgroupSizeControl = true,
                .enableComputeFullSubgroups = true,
                .preferredTaskSubgroupSize = 32,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }

        render::RenderGraph graph;
        graph.setName("GPUDrivenPreviewSmoke");
        graph.addNode(
            "VisibilityBufferPass",
            "GPUDriven",
            render::RenderGraphProperties{
                {"path", "Asset/StandfordBunny/scene.gltf"},
                {"mode", "meshlet"},
            });
        graph.markOutput("GPUDriven.color");

        render::RenderGraphExecutor executor;
        std::string log;
        result = executor.compile(*device, graph, 128, 96, log);
        const bool hasRequiredCapabilities =
            device->capabilities().meshShader &&
            device->capabilities().taskShader &&
            device->capabilities().geometryShader &&
            device->capabilities().bindlessDescriptorHeap;
        if (!hasRequiredCapabilities) {
            if (!render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::fail(
                    std::string("expected Unsupported without task/mesh/geometry shader capabilities, got ") +
                    toString(result) +
                    ": " +
                    log);
            }
            return RHITestResult::pass("VisibilityBufferPass reported Unsupported without required capabilities");
        }

        if (!result) {
            return RHITestResult::fail(
                std::string("RenderGraphExecutor::compile returned ") +
                toString(result) +
                ": " +
                log);
        }

        return RHITestResult::pass();
    }
};

class RenderGraphGPUDrivenStreamAssetPassSmokeTest : public RHITest {
public:
    RenderGraphGPUDrivenStreamAssetPassSmokeTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_gpu_driven_streamasset_pass_smoke";
    }

    RHITestResult run(RHITestContext& context) override
    {
        constexpr uint32_t kWidth = 128;
        constexpr uint32_t kHeight = 96;
        constexpr uint64_t kReadbackByteSize = static_cast<uint64_t>(kWidth) * kHeight * 4u;

        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic GPUDrivenStreamAssetPass Smoke Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableMeshShader = true,
                .enableGeometryShader = true,
                .enableRayQuery = true,
                .enableClusterAccelerationStructure = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        render::Queue* graphicsQueue = device->getQueue(render::QueueType::Graphics);
        if (graphicsQueue == nullptr) {
            return RHITestResult::fail("GPUDrivenStreamAssetPass smoke device has no graphics queue");
        }

        const std::filesystem::path streamAssetPath =
            context.outputDirectory / "gpu_driven_streamasset_smoke.meshstream.bin";
        const std::filesystem::path sourcePath =
            std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/StandfordBunny/scene.gltf";
        scene::Scene runtimeScene;
        if (!runtimeScene.load(sourcePath)) {
            return RHITestResult::fail(
                "GPUDrivenStreamAssetPass smoke scene load failed: " +
                runtimeScene.lastLoadResult().error);
        }
        std::string buildReason;
        if (!scene::buildMeshletStreamAssetOffline(
                scene::MeshletStreamAssetOfflineBuildDesc{
                    .sourcePath = sourcePath,
                    .outputPath = streamAssetPath,
                },
                buildReason)) {
            return RHITestResult::fail("buildMeshletStreamAssetOffline failed: " + buildReason);
        }

        render::RenderGraph graph;
        graph.setName("GPUDrivenStreamAssetSmoke");
        graph.addNode(
            "GPUDrivenStreamAssetPass",
            "GPUDriven",
            render::RenderGraphProperties{
                {"path", sourcePath.string()},
                {"streamAssetPath", streamAssetPath.string()},
                {"asyncFeedbackReadback", true},
                {"enableClusterRtx", true},
                {"compactClas", true},
                {"rtasVisualization", true},
                {"rtasGranularity", "cluster-id"},
                {"maxClasBytes", 64ull * 1024ull * 1024ull},
                {"maxClasBuildClusters", 32},
                {"maxBlasClusterReferences", 4096},
                {"maxBlasBytes", 64ull * 1024ull * 1024ull},
                {"maxBlasBuilds", 4},
                {"maxFallbackBlasBytes", 64ull * 1024ull * 1024ull},
                {"maxLockedFallbackPages", 1},
                {"maxResidentPages", 64},
                {"maxPageUploadsPerFrame", 1},
            });
        graph.markOutput("GPUDriven.color");

        render::RenderGraphExecutor executor;
        executor.bindRuntimeScene(&runtimeScene);
        std::string log;
        result = executor.compile(*device, graph, kWidth, kHeight, log);
        const bool hasRequiredCapabilities =
            device->capabilities().meshShader &&
            device->capabilities().bindlessDescriptorHeap &&
            device->capabilities().rayQuery &&
            device->capabilities().clusterAccelerationStructure;
        if (!hasRequiredCapabilities) {
            if (!render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::fail(
                    std::string("expected Unsupported without mesh shader capabilities, got ") +
                    toString(result) +
                    ": " +
                    log);
            }
            return RHITestResult::pass("GPUDrivenStreamAssetPass reported Unsupported without required capabilities");
        }

        if (!result) {
            return RHITestResult::fail(
                std::string("RenderGraphExecutor::compile returned ") +
                toString(result) +
                ": " +
                log);
        }

        constexpr uint32_t kStreamingWarmupFrameCount = 16;
        bool consumedFeedback = false;
        for (uint32_t frame = 0; frame < kStreamingWarmupFrameCount; ++frame) {
            result = executor.execute(render::RenderGraphSubmitDesc{
                .graphicsQueue = graphicsQueue,
            });
            if (!result) {
                return RHITestResult::fail(
                    std::string("RenderGraphExecutor::execute frame ") +
                    std::to_string(frame) +
                    " returned " +
                    toString(result));
            }
            result = executor.waitForSubmittedWork(5'000'000'000ull);
            if (!result) {
                return RHITestResult::fail(
                    std::string("RenderGraphExecutor::waitForSubmittedWork frame ") +
                    std::to_string(frame) +
                    " returned " +
                    toString(result));
            }
            for (const auto& stream : executor.executionStats().streaming) {
                consumedFeedback |= stream.feedbackFrame != UINT64_MAX;
            }
        }
        if (!consumedFeedback) {
            return RHITestResult::fail("GPUDrivenStreamAssetPass did not consume meshlet feedback");
        }

        std::unique_ptr<render::CommandPool> commandPool;
        result = device->createCommandPool(*graphicsQueue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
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

        std::unique_ptr<render::Buffer> readbackBuffer;
        result = device->createBuffer(render::BufferDesc{
                .size = kReadbackByteSize,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            }).transform([&](auto rhiValue) { readbackBuffer = std::move(rhiValue); });
        if (!result || readbackBuffer == nullptr) {
            return RHITestResult::fail(std::string("createBuffer(readback) returned ") + toString(result));
        }

        render::RenderFrameContext readbackFrame;
        render::QueueSubmissionTracker readbackTracker;
        result = readbackTracker.initialize(*device, *graphicsQueue);
        if (result) { result = readbackFrame.begin(kStreamingWarmupFrameCount); }
        if (result) { result = commandBuffer->begin(readbackFrame.submissionContext()); }
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::begin returned ") + toString(result));
        }
        result = executor.execute(*commandBuffer);
        if (!result) {
            return RHITestResult::fail(std::string("RenderGraphExecutor::execute(readback) returned ") + toString(result));
        }

        render::RenderGraphResource* output = executor.outputResource("GPUDriven.color");
        if (output == nullptr || output->texture == nullptr) {
            return RHITestResult::fail("GPUDrivenStreamAssetPass smoke output resource is missing");
        }

        result = executor.transitionOutput(*commandBuffer, "GPUDriven.color", render::ResourceState::TransferSource);
        if (!result) {
            return RHITestResult::fail(std::string("transitionOutput returned ") + toString(result));
        }
        if (auto commandResult = (readbackBuffer.get())->slice().and_then([&](const auto& bufferSlice) { return commandBuffer->copyTextureToBuffer(render::BufferTextureRegion{
            .texture = output->texture,
            .buffer = bufferSlice,
            .width = kWidth,
            .height = kHeight,
            .depth = 1,
            .mipLevel = 0,
            .baseLayer = 0,
        }); }); !commandResult) { return RHITestResult::fail(render::resultToString(commandResult)); }

        result = commandBuffer->end();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::end returned ") + toString(result));
        }

        render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
        result = readbackTracker.submit(render::QueueSubmitDesc{
            .commandBuffers = {commandBuffers, 1},
            .signalFence = fence.get(),
        }, readbackFrame);
        if (!result) {
            return RHITestResult::fail(std::string("Queue::submit returned ") + toString(result));
        }
        result = fence->wait(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(std::string("Fence::wait returned ") + toString(result));
        }

        readbackBuffer->invalidate();
        void* mapped = readbackBuffer->map();
        if (mapped == nullptr) {
            return RHITestResult::fail("readback buffer did not map");
        }

        std::vector<uint8_t> pixels(static_cast<size_t>(kReadbackByteSize));
        std::memcpy(pixels.data(), mapped, pixels.size());
        readbackBuffer->unmap();

        uint32_t nonClearPixelCount = 0;
        for (uint32_t index = 0; index < kWidth * kHeight; ++index) {
            const uint8_t r = pixels[index * 4 + 0];
            const uint8_t g = pixels[index * 4 + 1];
            const uint8_t b = pixels[index * 4 + 2];
            if (r > 24 || g > 24 || b > 24) {
                ++nonClearPixelCount;
            }
        }
        if (nonClearPixelCount == 0) {
            return RHITestResult::fail("GPUDrivenStreamAssetPass smoke produced only clear pixels");
        }

        render::RenderGraph streamedFallbackGraph;
        streamedFallbackGraph.setName("GPUDrivenStreamAssetStreamedFallbackSmoke");
        streamedFallbackGraph.addNode(
            "GPUDrivenStreamAssetPass",
            "GPUDriven",
            render::RenderGraphProperties{
                {"path", sourcePath.string()},
                {"streamAssetPath", streamAssetPath.string()},
                {"maxLockedFallbackPages", 1},
                {"maxResidentPages", 2},
                {"maxPageUploadsPerFrame", 1},
            });
        streamedFallbackGraph.markOutput("GPUDriven.color");
        streamedFallbackGraph.markOutput("GPUDriven.visibility");

        render::RenderGraphExecutor streamedFallbackExecutor;
        streamedFallbackExecutor.bindRuntimeScene(&runtimeScene);
        log.clear();
        result = streamedFallbackExecutor.compile(
            *device,
            streamedFallbackGraph,
            kWidth,
            kHeight,
            log);
        if (!result) {
            return RHITestResult::fail(
                std::string("streamed-fallback RenderGraphExecutor::compile returned ") +
                toString(result) +
                ": " +
                log);
        }
        for (uint32_t frame = 0; frame < kStreamingWarmupFrameCount; ++frame) {
            result = streamedFallbackExecutor.execute(render::RenderGraphSubmitDesc{
                .graphicsQueue = graphicsQueue,
            });
            if (!result) {
                return RHITestResult::fail(
                    std::string("streamed-fallback RenderGraphExecutor::execute frame ") +
                    std::to_string(frame) +
                    " returned " +
                    toString(result));
            }
            result = streamedFallbackExecutor.waitForSubmittedWork(5'000'000'000ull);
            if (!result) {
                return RHITestResult::fail(
                    std::string("streamed-fallback RenderGraphExecutor::waitForSubmittedWork frame ") +
                    std::to_string(frame) +
                    " returned " +
                    toString(result));
            }
        }

        std::unique_ptr<render::CommandBuffer> rasterCommandBuffer;
        result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { rasterCommandBuffer = std::move(rhiValue); });
        if (!result || rasterCommandBuffer == nullptr) {
            return RHITestResult::fail(
                std::string("createCommandBuffer(raster readback) returned ") +
                toString(result));
        }
        std::unique_ptr<render::Fence> rasterFence;
        result = device->createFence(false).transform([&](auto rhiValue) { rasterFence = std::move(rhiValue); });
        if (!result || rasterFence == nullptr) {
            return RHITestResult::fail(
                std::string("createFence(raster readback) returned ") +
                toString(result));
        }
        std::unique_ptr<render::Buffer> rasterColorReadback;
        std::unique_ptr<render::Buffer> rasterVisibilityReadback;
        auto createRasterReadback = [&](std::unique_ptr<render::Buffer>& buffer) {
            return device->createBuffer(render::BufferDesc{
                    .size = kReadbackByteSize,
                    .usage = render::BufferUsageBits::TransferDestination,
                    .memoryLocation = render::MemoryLocation::HostReadback,
                }).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
        };
        result = createRasterReadback(rasterColorReadback);
        if (!result || rasterColorReadback == nullptr) {
            return RHITestResult::fail(
                std::string("createBuffer(raster color readback) returned ") +
                toString(result));
        }
        result = createRasterReadback(rasterVisibilityReadback);
        if (!result || rasterVisibilityReadback == nullptr) {
            return RHITestResult::fail(
                std::string("createBuffer(raster visibility readback) returned ") +
                toString(result));
        }

        result = rasterCommandBuffer->begin();
        if (!result) {
            return RHITestResult::fail(
                std::string("raster readback CommandBuffer::begin returned ") +
                toString(result));
        }
        result = streamedFallbackExecutor.execute(*rasterCommandBuffer);
        if (!result) {
            return RHITestResult::fail(
                std::string("streamed-fallback execute(readback) returned ") +
                toString(result));
        }
        render::RenderGraphResource* rasterColor =
            streamedFallbackExecutor.outputResource("GPUDriven.color");
        render::RenderGraphResource* rasterVisibility =
            streamedFallbackExecutor.outputResource("GPUDriven.visibility");
        if (rasterColor == nullptr || rasterColor->texture == nullptr ||
            rasterVisibility == nullptr || rasterVisibility->texture == nullptr) {
            return RHITestResult::fail(
                "streamed-fallback raster outputs are missing");
        }
        result = streamedFallbackExecutor.transitionOutput(
            *rasterCommandBuffer,
            "GPUDriven.color",
            render::ResourceState::TransferSource);
        if (result) {
            result = streamedFallbackExecutor.transitionOutput(
                *rasterCommandBuffer,
                "GPUDriven.visibility",
                render::ResourceState::TransferSource);
        }
        if (!result) {
            return RHITestResult::fail(
                std::string("transitionOutput(raster readback) returned ") +
                toString(result));
        }
        auto rasterColorReadbackSlice = rasterColorReadback->slice();
        if (!rasterColorReadbackSlice) { return RHITestResult::fail(render::resultToString(rasterColorReadbackSlice)); }
        auto rasterVisibilityReadbackSlice = rasterVisibilityReadback->slice();
        if (!rasterVisibilityReadbackSlice) { return RHITestResult::fail(render::resultToString(rasterVisibilityReadbackSlice)); }
        const render::BufferTextureRegion colorCopy{
            .texture = rasterColor->texture,
            .buffer = *rasterColorReadbackSlice,
            .width = kWidth,
            .height = kHeight,
            .depth = 1,
            .mipLevel = 0,
            .baseLayer = 0,
        };
        render::BufferTextureRegion visibilityCopy = colorCopy;
        visibilityCopy.texture = rasterVisibility->texture;
        visibilityCopy.buffer = *rasterVisibilityReadbackSlice;
        if (auto commandResult = rasterCommandBuffer->copyTextureToBuffer(colorCopy); !commandResult) { return RHITestResult::fail(render::resultToString(commandResult)); }
        if (auto commandResult = rasterCommandBuffer->copyTextureToBuffer(visibilityCopy); !commandResult) { return RHITestResult::fail(render::resultToString(commandResult)); }
        result = rasterCommandBuffer->end();
        if (!result) {
            return RHITestResult::fail(
                std::string("raster readback CommandBuffer::end returned ") +
                toString(result));
        }
        render::CommandBuffer* rasterCommandBuffers[] = {rasterCommandBuffer.get()};
        result = graphicsQueue->submit(render::QueueSubmitDesc{
            .commandBuffers = {rasterCommandBuffers, 1},
            .signalFence = rasterFence.get(),
        });
        if (!result) {
            return RHITestResult::fail(
                std::string("raster readback Queue::submit returned ") +
                toString(result));
        }
        result = rasterFence->wait(5'000'000'000ull);
        if (!result) {
            return RHITestResult::fail(
                std::string("raster readback Fence::wait returned ") +
                toString(result));
        }

        rasterColorReadback->invalidate();
        const auto* rasterColorPixels =
            static_cast<const uint8_t*>(rasterColorReadback->map());
        if (rasterColorPixels == nullptr) {
            return RHITestResult::fail("raster color readback did not map");
        }
        uint32_t rasterColorPixelCount = 0;
        for (uint32_t index = 0; index < kWidth * kHeight; ++index) {
            const uint8_t r = rasterColorPixels[index * 4u + 0u];
            const uint8_t g = rasterColorPixels[index * 4u + 1u];
            const uint8_t b = rasterColorPixels[index * 4u + 2u];
            rasterColorPixelCount += r > 24u || g > 24u || b > 24u ? 1u : 0u;
        }
        rasterColorReadback->unmap();

        rasterVisibilityReadback->invalidate();
        const auto* visibilityIds =
            static_cast<const uint32_t*>(rasterVisibilityReadback->map());
        if (visibilityIds == nullptr) {
            return RHITestResult::fail("raster visibility readback did not map");
        }
        uint32_t rasterVisibilityPixelCount = 0;
        for (uint32_t index = 0; index < kWidth * kHeight; ++index) {
            const uint32_t visibilityId = visibilityIds[index];
            if ((visibilityId >> 7u) != 0u) {
                ++rasterVisibilityPixelCount;
            }
        }
        rasterVisibilityReadback->unmap();
        if (rasterColorPixelCount == 0 || rasterVisibilityPixelCount == 0) {
            return RHITestResult::fail(
                std::string("streamed-fallback raster path produced colorPixels=") +
                std::to_string(rasterColorPixelCount) +
                " visibilityPixels=" +
                std::to_string(rasterVisibilityPixelCount));
        }

        auto captureVisibilityPixelCount = [&](
                                               uint32_t width,
                                               uint32_t height,
                                               uint32_t& pixelCount,
                                               std::string& error) -> bool {
            pixelCount = 0;
            error.clear();
            render::RenderGraphResource* captureOutput =
                streamedFallbackExecutor.outputResource("GPUDriven.visibility");
            if (captureOutput == nullptr ||
                captureOutput->texture == nullptr ||
                captureOutput->desc.width != width ||
                captureOutput->desc.height != height) {
                error = "output dimensions do not match the capture";
                return false;
            }

            std::unique_ptr<render::Buffer> captureReadback;
            result = device->createBuffer(render::BufferDesc{
                    .size = static_cast<uint64_t>(width) * height * sizeof(uint32_t),
                    .usage = render::BufferUsageBits::TransferDestination,
                    .memoryLocation = render::MemoryLocation::HostReadback,
                }).transform([&](auto rhiValue) { captureReadback = std::move(rhiValue); });
            if (!result || captureReadback == nullptr) {
                error = std::string("createBuffer(visibility capture) returned ") +
                    toString(result);
                return false;
            }

            std::unique_ptr<render::CommandBuffer> captureCommandBuffer;
            result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { captureCommandBuffer = std::move(rhiValue); });
            if (!result || captureCommandBuffer == nullptr) {
                error = std::string("createCommandBuffer(visibility capture) returned ") +
                    toString(result);
                return false;
            }
            std::unique_ptr<render::Fence> captureFence;
            result = device->createFence(false).transform([&](auto rhiValue) { captureFence = std::move(rhiValue); });
            if (!result || captureFence == nullptr) {
                error = std::string("createFence(visibility capture) returned ") +
                    toString(result);
                return false;
            }

            result = captureCommandBuffer->begin();
            if (result) {
                result = streamedFallbackExecutor.transitionOutput(
                    *captureCommandBuffer,
                    "GPUDriven.visibility",
                    render::ResourceState::TransferSource);
            }
            if (result) {
                if (auto commandResult = (captureReadback.get())->slice().and_then([&](const auto& bufferSlice) { return captureCommandBuffer->copyTextureToBuffer(render::BufferTextureRegion{
                    .texture = captureOutput->texture,
                    .buffer = bufferSlice,
                    .width = width,
                    .height = height,
                    .depth = 1,
                    .mipLevel = 0,
                    .baseLayer = 0,
                }); }); !commandResult) { error = render::resultToString(commandResult); return false; }
                result = captureCommandBuffer->end();
            }
            if (!result) {
                error = std::string("record visibility capture returned ") + toString(result);
                return false;
            }

            render::CommandBuffer* captureCommandBuffers[] = {captureCommandBuffer.get()};
            result = graphicsQueue->submit(render::QueueSubmitDesc{
                .commandBuffers = {captureCommandBuffers, 1},
                .signalFence = captureFence.get(),
            });
            if (result) {
                result = captureFence->wait(5'000'000'000ull);
            }
            if (!result) {
                error = std::string("submit visibility capture returned ") + toString(result);
                return false;
            }

            captureReadback->invalidate();
            const auto* visibilityPixels =
                static_cast<const uint32_t*>(captureReadback->map());
            if (visibilityPixels == nullptr) {
                error = "visibility capture buffer did not map";
                return false;
            }
            for (uint32_t index = 0; index < width * height; ++index) {
                pixelCount += (visibilityPixels[index] >> 7u) != 0u ? 1u : 0u;
            }
            captureReadback->unmap();
            return true;
        };

        constexpr uint32_t kResizedWidth = 96;
        constexpr uint32_t kResizedHeight = 72;
        log.clear();
        result = streamedFallbackExecutor.compile(
            *device,
            streamedFallbackGraph,
            kResizedWidth,
            kResizedHeight,
            log);
        if (!result) {
            return RHITestResult::fail(
                std::string("resized streamed-fallback compile returned ") +
                toString(result) +
                ": " +
                log);
        }
        for (uint32_t frame = 0; frame < 3 && result; ++frame) {
            result = streamedFallbackExecutor.execute(render::RenderGraphSubmitDesc{
                .graphicsQueue = graphicsQueue,
            });
            if (result) {
                result = streamedFallbackExecutor.waitForSubmittedWork(5'000'000'000ull);
            }
        }
        uint32_t resizedVisibilityPixelCount = 0;
        std::string captureError;
        if (!result ||
            !captureVisibilityPixelCount(
                kResizedWidth,
                kResizedHeight,
                resizedVisibilityPixelCount,
                captureError)) {
            return RHITestResult::fail(
                std::string("resized streamed-fallback capture failed: ") +
                captureError);
        }
        if (resizedVisibilityPixelCount == 0) {
            return RHITestResult::fail("resized stream frame produced no visibility pixels");
        }

        std::vector<scene::SceneEntity> visibleObjects;
        for (const scene::RenderNode& renderNode : runtimeScene.renderNodes()) {
            if (renderNode.visible &&
                std::find(visibleObjects.begin(), visibleObjects.end(), renderNode.object) ==
                    visibleObjects.end()) {
                visibleObjects.push_back(renderNode.object);
            }
        }
        if (visibleObjects.empty()) {
            return RHITestResult::fail("stream visibility sync test found no visible objects");
        }
        const uint64_t transformRevisionBeforeHide = runtimeScene.transformRevision();
        const uint64_t visibilityRevisionBeforeHide = runtimeScene.visibilityRevision();
        for (scene::SceneEntity object : visibleObjects) {
            if (!runtimeScene.setObjectVisible(object, false)) {
                return RHITestResult::fail("stream visibility sync test could not hide an object");
            }
        }
        if (runtimeScene.transformRevision() != transformRevisionBeforeHide ||
            runtimeScene.visibilityRevision() == visibilityRevisionBeforeHide) {
            return RHITestResult::fail(
                "stream visibility sync test did not isolate visibility revision changes");
        }

        result = streamedFallbackExecutor.execute(render::RenderGraphSubmitDesc{
            .graphicsQueue = graphicsQueue,
        });
        if (result) {
            result = streamedFallbackExecutor.waitForSubmittedWork(5'000'000'000ull);
        }
        if (!result) {
            return RHITestResult::fail(
                std::string("hidden stream frame returned ") + toString(result));
        }
        uint32_t hiddenVisibilityPixelCount = 0;
        if (!captureVisibilityPixelCount(
                kResizedWidth,
                kResizedHeight,
                hiddenVisibilityPixelCount,
                captureError)) {
            return RHITestResult::fail(captureError);
        }
        if (hiddenVisibilityPixelCount != 0) {
            return RHITestResult::fail(
                "visibility-only hide left " +
                std::to_string(hiddenVisibilityPixelCount) +
                " raster pixels");
        }

        for (scene::SceneEntity object : visibleObjects) {
            if (!runtimeScene.setObjectVisible(object, true)) {
                return RHITestResult::fail("stream visibility sync test could not restore an object");
            }
        }
        result = streamedFallbackExecutor.execute(render::RenderGraphSubmitDesc{
            .graphicsQueue = graphicsQueue,
        });
        if (result) {
            result = streamedFallbackExecutor.waitForSubmittedWork(5'000'000'000ull);
        }
        if (!result) {
            return RHITestResult::fail(
                std::string("restored stream frame returned ") + toString(result));
        }
        uint32_t restoredVisibilityPixelCount = 0;
        if (!captureVisibilityPixelCount(
                kResizedWidth,
                kResizedHeight,
                restoredVisibilityPixelCount,
                captureError)) {
            return RHITestResult::fail(captureError);
        }
        if (restoredVisibilityPixelCount == 0) {
            return RHITestResult::fail("visibility-only show did not restore raster pixels");
        }

        for (uint32_t frame = 0; frame < 3; ++frame) {
            result = streamedFallbackExecutor.execute(render::RenderGraphSubmitDesc{
                .graphicsQueue = graphicsQueue,
            });
            if (result) {
                result = streamedFallbackExecutor.waitForSubmittedWork(5'000'000'000ull);
            }
            if (!result) {
                return RHITestResult::fail(
                    "post-show stabilization frame " +
                    std::to_string(frame) +
                    " failed");
            }
            uint32_t stableVisibilityPixelCount = 0;
            if (!captureVisibilityPixelCount(
                    kResizedWidth,
                    kResizedHeight,
                    stableVisibilityPixelCount,
                    captureError)) {
                return RHITestResult::fail(
                    "post-show stabilization capture failed: " +
                    captureError);
            }
            if (stableVisibilityPixelCount == 0) {
                return RHITestResult::fail(
                    "post-show stabilization frame " +
                    std::to_string(frame) +
                    " produced no visibility pixels");
            }
        }

        constexpr uint32_t kSecondResizeWidth = 80;
        constexpr uint32_t kSecondResizeHeight = 60;
        log.clear();
        result = streamedFallbackExecutor.compile(
            *device,
            streamedFallbackGraph,
            kSecondResizeWidth,
            kSecondResizeHeight,
            log);
        if (!result) {
            return RHITestResult::fail(
                std::string("post-show resize compile returned ") +
                toString(result) +
                ": " +
                log);
        }
        for (uint32_t frame = 0; frame < 3; ++frame) {
            result = streamedFallbackExecutor.execute(render::RenderGraphSubmitDesc{
                .graphicsQueue = graphicsQueue,
            });
            if (result) {
                result = streamedFallbackExecutor.waitForSubmittedWork(5'000'000'000ull);
            }
            if (!result) {
                return RHITestResult::fail(
                    "post-show resized frame " +
                    std::to_string(frame) +
                    " failed");
            }
            uint32_t postShowResizedPixels = 0;
            if (!captureVisibilityPixelCount(
                    kSecondResizeWidth,
                    kSecondResizeHeight,
                    postShowResizedPixels,
                    captureError)) {
                return RHITestResult::fail(
                    "post-show resize capture failed: " +
                    captureError);
            }
            if (postShowResizedPixels == 0) {
                return RHITestResult::fail(
                    "post-show resized frame " +
                    std::to_string(frame) +
                    " produced no visibility pixels");
            }
        }

        (void)device->waitIdle();
        return RHITestResult::pass();
    }
};

class RenderGraphGPUDrivenComposedStreamRenderTest : public RHITest {
    int rasterMode_ = -1;
public:
    explicit RenderGraphGPUDrivenComposedStreamRenderTest(int rasterMode = -1) : rasterMode_(rasterMode)
    {
        type = RHITestType::Rendering;
        static constexpr const char* names[] = {
            "composed_stream_raster_prepared", "composed_stream_raster_legacy", "composed_stream_raster_plane",
            "composed_stream_raster_cooperative", "composed_stream_raster_work_bins"};
        name = rasterMode < 0 ? "render_graph_gpu_driven_composed_stream_render" : names[rasterMode];
    }

    RHITestResult run(RHITestContext& context) override
    {
        constexpr uint32_t kWidth = 256;
        constexpr uint32_t kHeight = 192;
        constexpr uint32_t kMaxActiveGroups = 64;
        // Reach the finest cut through all dependency levels before asserting
        // that the composed scene contains clusters eligible for software raster.
        constexpr uint32_t kWarmupFrameCount = 128;
        constexpr uint64_t kPixelByteSize =
            static_cast<uint64_t>(kWidth) * kHeight * sizeof(uint32_t);

        const std::filesystem::path sourcePath =
            std::filesystem::path(PROJECT_SOURCE_DIR) /
            "Asset/StandfordBunny/scene.gltf";
        const std::filesystem::path streamAssetPath =
            context.outputDirectory / "gpu_driven_composed_stream.meshstream.bin";
        std::string reason;
        if (!scene::buildMeshletStreamAssetOffline(
                scene::MeshletStreamAssetOfflineBuildDesc{
                    .sourcePath = sourcePath,
                    .outputPath = streamAssetPath,
                },
                reason)) {
            return RHITestResult::fail(
                "composed-stream streamasset build failed: " + reason);
        }

        scene::MeshletStreamAsset streamAsset;
        if (!streamAsset.open(streamAssetPath, reason) ||
            !streamAsset.isCurrentForSource(sourcePath)) {
            return RHITestResult::fail(
                "composed-stream streamasset open failed: " + reason);
        }

        float4x4 leftMount = float4x4::Identity();
        float4x4 rightMount = float4x4::Identity();
        leftMount.SetupByTranslation(float3(-0.14f, 0.0f, 0.0f));
        rightMount.SetupByTranslation(float3(0.14f, 0.0f, 0.0f));
        scene::Scene runtimeScene;
        if (!runtimeScene.compose(
                {
                    scene::SceneSourceDesc{
                        .id = "right",
                        .path = sourcePath,
                        .mountMatrix = rightMount,
                    },
                    scene::SceneSourceDesc{
                        .id = "left",
                        .path = sourcePath,
                        .mountMatrix = leftMount,
                    },
                },
                reason,
                sourcePath)) {
            return RHITestResult::fail(
                "composed-stream scene composition failed: " + reason);
        }
        if (runtimeScene.renderNodes().size() != 2 ||
            streamAsset.instances().size() != 1 ||
            streamAsset.instances()[0].renderNodeIndex != 0 ||
            runtimeScene.renderNodeIndexForSource("right", 0) != 0 ||
            runtimeScene.renderNodeIndexForSource("left", 0) != 1) {
            return RHITestResult::fail(
                "composed-stream fixture no longer has two streamed composition instances");
        }

        uint64_t requestedStreamRecordCapacity = 0;
        for (const scene::MeshletStreamInstanceInfo& instance :
             streamAsset.instances()) {
            if (instance.visible == 0 ||
                instance.primitiveIndex >= streamAsset.primitives().size()) {
                continue;
            }
            requestedStreamRecordCapacity +=
                streamAsset.primitives()[instance.primitiveIndex].groupCount;
        }
        requestedStreamRecordCapacity =
            std::min<uint64_t>(requestedStreamRecordCapacity * 2u, kMaxActiveGroups) *
            streamAsset.maxPageClusters();
        if (requestedStreamRecordCapacity == 0 ||
            !render::visibilityRecordCapacityFitsId(
                requestedStreamRecordCapacity)) {
            return RHITestResult::fail(
                "composed-stream fixture has an invalid stream record capacity");
        }

        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic GPUDriven composed-stream render test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableMeshShader = true,
                .enableTaskShader = true,
                .enableTaskShaderSubgroupBallot = true,
                .enableGeometryShader = true,
                .enableSubgroupSizeControl = true,
                .enableComputeFullSubgroups = true,
                .preferredTaskSubgroupSize = 32,
                .enableAsyncCompute = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(
                std::string("createDevice returned ") + toString(result));
        }
        render::Queue* graphicsQueue = device->getQueue(render::QueueType::Graphics);
        if (graphicsQueue == nullptr) {
            return RHITestResult::fail(
                "composed-stream device has no graphics queue");
        }

        render::RenderGraph graph;
        graph.setName("GPUDrivenComposedStream");
        render::RenderDebugRuntime debugRuntime;
        debug::DebugValue debugJobs = debug::DebugValue::array();
        debug::DebugValue clusterJobs = debug::DebugValue::array();
        graph.addNode(
            "VisibilityBufferPass",
            "GPUDriven",
            render::RenderGraphProperties{
                {"path", sourcePath.string()},
                {"maxLockedFallbackPages", 4},
                {"maxRightPages", 64},
                {"maxPageUploadsPerFrame", 4},
                {"maxActiveGroups", kMaxActiveGroups},
                {"mode", "meshlet"},
                {"autoLod", false}, {"lodLevel", 0},
                {"instanceFrustumCull", false},
                {"instanceHzbCull", false},
                {"meshletFrustumCull", false},
                {"meshletNormalConeCull", false},
                {"camera", {
                    {"projection", "perspective"},
                    {"fovDegrees", 60.0f},
                    {"znear", 0.01f},
                    {"zfar", 100.0f},
                    {"reversedZ", true},
                    {"eye", {-0.0168404f, 0.110154f, 0.55f}},
                    {"center", {-0.0168404f, 0.110154f, 0.0f}},
                    {"up", {0.0f, 1.0f, 0.0f}},
                }},
            });
        if (rasterMode_ >= 0) {
            const auto node = graph.findNode("GPUDriven")->id;
            graph.setNodeRuntimeProperty(node, "softwareRasterPreparedVertices", rasterMode_ == 0 || rasterMode_ == 2);
            graph.setNodeRuntimeProperty(node, "softwareRasterIncrementalDepth", rasterMode_ == 2);
            graph.setNodeRuntimeProperty(node, "softwareRasterCooperativeLoad", rasterMode_ != 1);
            graph.setNodeRuntimeProperty(node, "softwareRasterSharedScreenVertices", false);
            graph.setNodeRuntimeProperty(node, "softwareRasterWorkBins", rasterMode_ == 4);
        }
        graph.markOutput("GPUDriven.color");
        graph.markOutput("GPUDriven.visibility");
        graph.markOutput("GPUDriven.depth");
        graph.markOutput("GPUDriven.rasterInfo");

        render::RenderGraphExecutor executor;
        executor.bindRuntimeScene(&runtimeScene);
        executor.setDebugObserver(&debugRuntime);
        std::string log;
        result = executor.compile(*device, graph, kWidth, kHeight, log);
        const bool hasRequiredCapabilities =
            device->capabilities().meshShader &&
            device->capabilities().taskShader &&
            device->capabilities().geometryShader &&
            device->capabilities().bindlessDescriptorHeap;
        if (!hasRequiredCapabilities) {
            if (!render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::fail(
                    std::string("expected Unsupported without mixed raster capabilities, got ") +
                    toString(result) + ": " + log);
            }
            return RHITestResult::skip(
                "VisibilityBufferPass mixed producer mode requires task/mesh/geometry shaders and bindless descriptors");
        }
        if (!result) {
            return RHITestResult::fail(
                std::string("composed-stream graph compile returned ") +
                toString(result) + ": " + log);
        }

        for (uint32_t frame = 0; frame < kWarmupFrameCount; ++frame) {
            if (frame + 1 == kWarmupFrameCount) {
                debug::DebugValue batches = debug::DebugValue::array();
                for (const char* point : {"AfterTraversal", "AfterEarlyCull", "AfterLateCull", "AfterPass"}) {
                    debug::DebugValue resources = debug::DebugValue::array({{{"id", "streaming.GPUDriven.activeHeader"}, {"count", 1}}});
                    if (std::string_view(point) == "AfterPass") {
                        for (const char* id : {"gpuScene.GPUDriven.geometries", "streaming.GPUDriven.visibleClusters"}) {
                            resources.push_back({{"id", id}, {"count", 1}});
                        }
                    }
                    batches.push_back({{"pass", "GPUDriven"}, {"checkpoint", point}, {"resources", std::move(resources)},
                        {"probes", {{{"id", "streaming.GPUDriven.activeHeader"}, {"name", "active"},
                            {"operation", "minMax"}, {"field", "activeGroupCount"}, {"count", 1}}}}});
                }
                const auto queued = debugRuntime.core().dispatch({{"method", "gpu.probe"}, {"params", {{"batches", batches}}}});
                if (queued["status"] != "ok") { return RHITestResult::fail("Mixed debug capture enqueue: " + queued.dump()); }
                debugJobs = queued["result"]["jobs"];
                if (device->capabilities().shaderBufferInt64Atomics) {
                    debug::DebugValue clusterBatches = debug::DebugValue::array();
                    for (const char* point : {"AfterStreamEarlyBins", "AfterStreamLateBins"}) {
                        clusterBatches.push_back({{"pass", "GPUDriven"}, {"checkpoint", point}, {"resources", {
                            {{"id", "hybrid.GPUDriven.clusters"}, {"count", 16}},
                            {{"id", "hybrid.GPUDriven.arguments"}, {"count", 15}}}}});
                    }
                    const auto clusters = debugRuntime.core().dispatch({{"method", "capture.batch"}, {"params", {{"batches", clusterBatches}}}});
                    if (clusters["status"] != "ok") { return RHITestResult::fail("Cluster capture enqueue: " + clusters.dump()); }
                    clusterJobs = clusters["result"]["jobs"];
                }
            }
            result = executor.execute(render::RenderGraphSubmitDesc{
                .graphicsQueue = graphicsQueue,
                .computeQueue = device->getQueue(render::QueueType::Compute),
            });
            if (result) {
                result = executor.waitForSubmittedWork(5'000'000'000ull);
            }
            if (!result) {
                return RHITestResult::fail(
                    "composed-stream warmup frame " +
                    std::to_string(frame) + " returned " + toString(result));
            }
            if (device->capabilities().independentComputeQueue && executor.executionStats().asyncComputeBranches == 0) {
                return RHITestResult::fail("Stream rendering must fork software raster under the default policy");
            }
            debugRuntime.poll();
        }

        uint64_t debugExecution = UINT64_MAX;
        for (const auto& job : debugJobs) {
            const auto completed = debugRuntime.core().dispatch({{"method", "jobs.get"}, {"params", {{"job", job.at("job")}}}});
            if (completed["status"] != "ok" || completed["result"]["state"] != "Ready") {
                return RHITestResult::fail("Mixed checkpoint capture: " + completed.dump());
            }
            const auto execution = completed["result"]["evidence"]["execution"].get<uint64_t>();
            if (debugExecution != UINT64_MAX && execution != debugExecution) { return RHITestResult::fail("Mixed checkpoints span executions"); }
            debugExecution = execution;
            const auto comparison = debugRuntime.core().dispatch({{"method", "eval"}, {"params", {
                {"job", job.at("job")}, {"expression", "probes.active.min == buffers[\"streaming.GPUDriven.activeHeader\"][0].activeGroupCount"}}}});
            if (comparison["status"] != "ok" || comparison["result"]["value"] != true) {
                return RHITestResult::fail("GPU probe differs from checkpoint readback: " + comparison.dump());
            }
        }
        std::array<uint32_t, 2> softwareClusters{};
        for (size_t jobIndex = 0; jobIndex < clusterJobs.size(); ++jobIndex) {
            const auto job = clusterJobs[jobIndex].at("job");
            std::array<uint32_t, 16> header{};
            for (size_t i = 0; i < header.size(); ++i) {
                const auto value = debugRuntime.core().dispatch({{"method", "eval"}, {"params", {
                    {"job", job}, {"expression", "buffers[\"hybrid.GPUDriven.clusters\"][" + std::to_string(i) + "]"}}}});
                if (value["status"] != "ok") { return RHITestResult::fail("Cluster header capture: " + value.dump()); }
                header[i] = value["result"]["value"].get<uint32_t>();
            }
            uint32_t total = 0;
            for (size_t bin = 0; bin < 5; ++bin) { total += header[bin]; }
            if (header[14] != 0 || total > header[12] || header[12] > header[5]) {
                return RHITestResult::fail("Real cluster bins overflowed their candidate capacity");
            }
            softwareClusters[jobIndex % 2] += header[4];
        }
        if (!clusterJobs.empty() && (softwareClusters[0] + softwareClusters[1] == 0)) {
            return RHITestResult::fail("Stream rendering did not use software cluster bins: " +
                std::to_string(softwareClusters[0]) + "/" + std::to_string(softwareClusters[1]));
        }
        render::RenderSubsystemHost* subsystemHost = executor.subsystemHost();
        render::GPUSceneSubsystem* gpuScene = subsystemHost != nullptr
            ? subsystemHost->get<render::GPUSceneSubsystem>()
            : nullptr;
        if (gpuScene == nullptr) {
            return RHITestResult::fail(
                "composed-stream graph did not publish GPUScene");
        }
        const render::GPUSceneGlobalBufferViews& globalViews =
            gpuScene->globalBufferViews();
        auto* rasterInfo = executor.outputResource("GPUDriven.rasterInfo");
        if (!rasterInfo || !rasterInfo->buffer) {
            return RHITestResult::fail("Stream raster metadata is missing");
        }
        render::VisibilityBufferFrameInfo frameInfo{};
        const void* mappedInfo = rasterInfo->buffer->map();
        if (!mappedInfo) { return RHITestResult::fail("Stream raster metadata map failed"); }
        std::memcpy(&frameInfo, mappedInfo, sizeof(frameInfo));
        rasterInfo->buffer->unmap();
        const auto* streamView = gpuScene->visibilityStream(
            {frameInfo.lightGridViewIndex, frameInfo.lightGridViewGeneration},
            frameInfo.frameIndex, frameInfo.sceneIdentity);
        if (!streamView || !streamView->valid()) {
            return RHITestResult::fail("Stream raster snapshot is missing");
        }
        const auto streamSnapshot = *streamView;
        const uint64_t recordBytes = static_cast<uint64_t>(streamSnapshot.visibleRecordCapacity) *
            sizeof(render::CompactStreamVisibleRecord);
        const uint64_t groupBytes = streamSnapshot.activeGroupBuffer->desc().size;

        const render::GPUSceneInstanceId leftInstance =
            gpuScene->instanceForRenderNode(1);
        const render::GPUSceneInstanceId rightInstance =
            gpuScene->instanceForRenderNode(0);
        if (!leftInstance.valid() || !rightInstance.valid() ||
            leftInstance == rightInstance) {
            return RHITestResult::fail(
                "composed-stream fixture did not map two dense GPUScene instances");
        }

        render::RenderGraphResource* color =
            executor.outputResource("GPUDriven.color");
        render::RenderGraphResource* visibility =
            executor.outputResource("GPUDriven.visibility");
        render::RenderGraphResource* depth =
            executor.outputResource("GPUDriven.depth");
        if (color == nullptr || color->texture == nullptr ||
            visibility == nullptr || visibility->texture == nullptr ||
            depth == nullptr || depth->texture == nullptr ||
            color->desc.format != render::Format::RGBA8Unorm ||
            visibility->desc.format != render::Format::R32Uint ||
            depth->desc.format != render::Format::D32Sfloat) {
            return RHITestResult::fail(
                "composed-stream shared color/visibility/depth surfaces are missing");
        }

        std::unique_ptr<render::CommandPool> commandPool;
        result = device->createCommandPool(*graphicsQueue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
        if (!result || commandPool == nullptr) {
            return RHITestResult::fail(
                std::string("createCommandPool(mixed producer) returned ") +
                toString(result));
        }
        std::unique_ptr<render::CommandBuffer> commandBuffer;
        result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { commandBuffer = std::move(rhiValue); });
        if (!result || commandBuffer == nullptr) {
            return RHITestResult::fail(
                std::string("createCommandBuffer(mixed producer) returned ") +
                toString(result));
        }
        std::unique_ptr<render::Fence> fence;
        result = device->createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
        if (!result || fence == nullptr) {
            return RHITestResult::fail(
                std::string("createFence(mixed producer) returned ") +
                toString(result));
        }

        auto makeReadback = [&](uint64_t size,
                                std::unique_ptr<render::Buffer>& buffer) {
            return device->createBuffer(render::BufferDesc{
                    .size = size,
                    .usage = render::BufferUsageBits::TransferDestination,
                    .memoryLocation = render::MemoryLocation::HostReadback,
                    .queueAccess = render::QueueAccessBits::Graphics,
                }).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
        };
        std::unique_ptr<render::Buffer> colorReadback;
        std::unique_ptr<render::Buffer> visibilityReadback;
        std::unique_ptr<render::Buffer> depthReadback;
        std::unique_ptr<render::Buffer> streamRecordReadback;
        std::unique_ptr<render::Buffer> streamGroupReadback;
        result = makeReadback(kPixelByteSize, colorReadback);
        if (result) {
            result = makeReadback(kPixelByteSize, visibilityReadback);
        }
        if (result) {
            result = makeReadback(kPixelByteSize, depthReadback);
        }
        if (result) {
            result = makeReadback(recordBytes, streamRecordReadback);
        }
        if (result) {
            result = makeReadback(groupBytes, streamGroupReadback);
        }
        if (!result || colorReadback == nullptr ||
            visibilityReadback == nullptr || depthReadback == nullptr ||
            streamRecordReadback == nullptr || streamGroupReadback == nullptr) {
            return RHITestResult::fail(
                std::string("createBuffer(mixed producer readback) returned ") +
                toString(result));
        }

        result = commandBuffer->begin();
        if (result) {
            result = executor.execute(*commandBuffer);
        }
        for (const char* outputName : {
                 "GPUDriven.color",
                 "GPUDriven.visibility",
                 "GPUDriven.depth",
             }) {
            if (result) {
                result = executor.transitionOutput(
                    *commandBuffer,
                    outputName,
                    render::ResourceState::TransferSource);
            }
        }
        if (!result) {
            return RHITestResult::fail(
                std::string("record composed-stream outputs returned ") +
                toString(result));
        }

        auto colorReadbackSlice = colorReadback->slice();
        if (!colorReadbackSlice) { return RHITestResult::fail(render::resultToString(colorReadbackSlice)); }
        auto visibilityReadbackSlice = visibilityReadback->slice();
        if (!visibilityReadbackSlice) { return RHITestResult::fail(render::resultToString(visibilityReadbackSlice)); }
        auto depthReadbackSlice = depthReadback->slice();
        if (!depthReadbackSlice) { return RHITestResult::fail(render::resultToString(depthReadbackSlice)); }
        const render::BufferTextureRegion colorCopy{
            .texture = color->texture,
            .buffer = *colorReadbackSlice,
            .width = kWidth,
            .height = kHeight,
            .depth = 1,
            .mipLevel = 0,
            .baseLayer = 0,
        };
        render::BufferTextureRegion visibilityCopy = colorCopy;
        visibilityCopy.texture = visibility->texture;
        visibilityCopy.buffer = *visibilityReadbackSlice;
        render::BufferTextureRegion depthCopy = colorCopy;
        depthCopy.texture = depth->texture;
        depthCopy.buffer = *depthReadbackSlice;
        if (auto commandResult = commandBuffer->copyTextureToBuffer(colorCopy); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->copyTextureToBuffer(visibilityCopy); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->copyTextureToBuffer(depthCopy); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }

        for (const auto [source, destination] : std::array{
                 std::pair{streamSnapshot.visibleClusterBuffer, streamRecordReadback.get()},
                 std::pair{streamSnapshot.activeGroupBuffer, streamGroupReadback.get()}}) {
            const uint64_t size = destination->desc().size;
            const render::BufferBarrierDesc toCopy{
                .buffer = source,
                .before = {render::PipelineStageBits::AllCommands,
                    render::AccessBits::ShaderRead | render::AccessBits::ShaderWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .range = {.offset = 0, .size = size},
            };
            if (auto copyResult = commandBuffer->synchronize({.buffers = {&toCopy, 1}}); !copyResult) {
                return RHITestResult::fail(render::resultToString(copyResult));
            }
            auto sourceSlice = source->slice({0, size});
            auto destinationSlice = destination->slice({0, size});
            if (!sourceSlice || !destinationSlice) { return RHITestResult::fail("Invalid stream readback slice"); }
            if (auto copyResult = commandBuffer->copyBuffer(*sourceSlice, *destinationSlice); !copyResult) {
                return RHITestResult::fail(render::resultToString(copyResult));
            }
            const render::BufferBarrierDesc toRead{
                .buffer = source,
                .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
                .after = {render::PipelineStageBits::AllCommands,
                    render::AccessBits::ShaderRead | render::AccessBits::ShaderWrite},
                .range = {.offset = 0, .size = size},
            };
            if (auto copyResult = commandBuffer->synchronize({.buffers = {&toRead, 1}}); !copyResult) {
                return RHITestResult::fail(render::resultToString(copyResult));
            }
        }
        result = commandBuffer->end();
        if (!result) {
            return RHITestResult::fail(
                std::string("end composed-stream capture returned ") +
                toString(result));
        }
        render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
        result = graphicsQueue->submit(render::QueueSubmitDesc{
            .commandBuffers = {commandBuffers, 1},
            .signalFence = fence.get(),
        });
        if (result) {
            result = fence->wait(5'000'000'000ull);
        }
        if (!result) {
            return RHITestResult::fail(
                std::string("submit composed-stream capture returned ") +
                toString(result));
        }

        auto copyReadback = [](
                                render::Buffer& buffer,
                                void* destination,
                                uint64_t size) -> bool {
            buffer.invalidate({0, size});
            const void* mapped = buffer.map();
            if (mapped == nullptr) {
                return false;
            }
            std::memcpy(destination, mapped, static_cast<size_t>(size));
            buffer.unmap();
            return true;
        };
        std::vector<uint32_t> colorPixels(kWidth * kHeight);
        std::vector<uint32_t> visibilityPixels(kWidth * kHeight);
        std::vector<float> depthPixels(kWidth * kHeight);
        std::vector<render::CompactStreamVisibleRecord> streamRecords(streamSnapshot.visibleRecordCapacity);
        std::vector<render::MeshletStreamGPUActiveGroup> streamGroups(
            groupBytes / sizeof(render::MeshletStreamGPUActiveGroup));
        if (!copyReadback(
                *colorReadback,
                colorPixels.data(),
                kPixelByteSize) ||
            !copyReadback(
                *visibilityReadback,
                visibilityPixels.data(),
                kPixelByteSize) ||
            !copyReadback(
                *depthReadback,
                depthPixels.data(),
                kPixelByteSize) ||
            !copyReadback(
                *streamRecordReadback, streamRecords.data(), recordBytes) ||
            !copyReadback(*streamGroupReadback, streamGroups.data(), groupBytes)) {
            return RHITestResult::fail(
                "composed-stream capture did not map all shared surfaces and records");
        }

        uint32_t rightPixelCount = 0;
        uint32_t leftPixelCount = 0;
        uint32_t rightMinX = kWidth;
        uint32_t rightMaxX = 0;
        uint32_t leftMinX = kWidth;
        uint32_t leftMaxX = 0;
        std::unordered_set<uint32_t> rightRecordIds;
        std::unordered_set<uint32_t> leftRecordIds;
        for (uint32_t pixelIndex = 0;
             pixelIndex < kWidth * kHeight;
             ++pixelIndex) {
            const uint32_t packedVisibility = visibilityPixels[pixelIndex];
            const uint32_t encodedRecord =
                packedVisibility >> render::kVisibilityTriangleBits;
            if (encodedRecord == 0) {
                continue;
            }
            const uint32_t recordIndex = encodedRecord - 1u;
            const uint32_t x = pixelIndex % kWidth;
            const uint32_t colorPixel = colorPixels[pixelIndex];
            const uint8_t red = static_cast<uint8_t>(colorPixel & 0xffu);
            const uint8_t green =
                static_cast<uint8_t>((colorPixel >> 8u) & 0xffu);
            const uint8_t blue =
                static_cast<uint8_t>((colorPixel >> 16u) & 0xffu);
            if ((!std::isfinite(depthPixels[pixelIndex])) ||
                depthPixels[pixelIndex] <= 0.0f ||
                depthPixels[pixelIndex] > 1.0f ||
                (red <= 8u && green <= 8u && blue <= 8u)) {
                return RHITestResult::fail(
                    "composed-stream visibility does not match the shared depth/debug surfaces");
            }

            if (recordIndex >= streamRecords.size()) {
                return RHITestResult::fail("Visibility ID exceeds stream record capacity");
            }
            const auto record = render::unpackStreamVisibleRecord(streamRecords[recordIndex]);
            if (record.dataIndex >= streamGroups.size()) {
                return RHITestResult::fail("Stream visibility references an invalid active group");
            }
            const auto instanceIndex = streamGroups[record.dataIndex].gpuSceneInstanceIndex;
            if (instanceIndex == rightInstance.index) {
                ++rightPixelCount;
                rightMinX = std::min(rightMinX, x);
                rightMaxX = std::max(rightMaxX, x);
                rightRecordIds.insert(recordIndex);
                continue;
            }
            if (instanceIndex != leftInstance.index) {
                return RHITestResult::fail("Stream visibility lost its composed instance identity");
            }
            ++leftPixelCount;
            leftMinX = std::min(leftMinX, x);
            leftMaxX = std::max(leftMaxX, x);
            leftRecordIds.insert(recordIndex);
        }

        if (rightPixelCount < 32 || leftPixelCount < 32 ||
            rightRecordIds.empty() || leftRecordIds.empty()) {
            return RHITestResult::fail(
                "composed-stream frame did not contain both composed stream instances: right=" +
                std::to_string(rightPixelCount) +
                " stream=" + std::to_string(leftPixelCount));
        }
        if (leftMinX > leftMaxX || rightMinX > rightMaxX ||
            leftMaxX >= rightMinX) {
            return RHITestResult::fail(
                "composed-stream mounted fixtures overlap or lost their composed instance mapping");
        }

        uint32_t unifiedPassNodeCount = 0;
        for (const render::RenderGraphNodeExecutionStat& node :
             executor.executionStats().nodes) {
            unifiedPassNodeCount +=
                node.type == "VisibilityBufferPass" ? 1u : 0u;
        }
        if (unifiedPassNodeCount != 1) {
            return RHITestResult::fail(
                "composed instances were not rasterized by one visibility-buffer graph node");
        }

        const auto* visualizationNode = graph.findNode("GPUDriven");
        if (visualizationNode == nullptr) {
            return RHITestResult::fail("composed-stream visualization node is missing");
        }
        const auto visualizationNodeId = visualizationNode->id;
        const std::array visualizationModes{"triangle", "depth", "coverage", "none"};
        for (size_t configuration = 0; configuration < visualizationModes.size() * 2; ++configuration) {
            const char* mode = visualizationModes[configuration % visualizationModes.size()];
            const bool freezeCullingCamera = configuration >= visualizationModes.size();
            if (!graph.setNodeRuntimeProperty(visualizationNodeId, "visualization", mode) ||
                !graph.setNodeRuntimeProperty(
                    visualizationNodeId, "freezeCullingCamera", freezeCullingCamera) ||
                !graph.setNodeRuntimeProperty(visualizationNodeId, "asyncSoftwareRaster", configuration % 2 == 0) ||
                !executor.syncRuntimeProperties(graph)) {
                return RHITestResult::fail("could not switch composed-stream visualization");
            }
            result = fence->reset();
            if (result) {
                result = commandPool->reset();
            }
            if (result) {
                result = commandBuffer->begin();
            }
            if (result) {
                result = executor.execute(render::RenderGraphSubmitDesc{.graphicsQueue = graphicsQueue,
                    .computeQueue = device->getQueue(render::QueueType::Compute)});
            }
            for (const char* outputName : {
                     "GPUDriven.color", "GPUDriven.visibility", "GPUDriven.depth"}) {
                if (result) {
                    result = executor.transitionOutput(
                        *commandBuffer, outputName, render::ResourceState::TransferSource);
                }
            }
            if (result) {
                if (auto commandResult = commandBuffer->copyTextureToBuffer(colorCopy); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }
                if (auto commandResult = commandBuffer->copyTextureToBuffer(visibilityCopy); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }
                if (auto commandResult = commandBuffer->copyTextureToBuffer(depthCopy); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }
                result = commandBuffer->end();
            }
            if (result) {
                result = graphicsQueue->submit(render::QueueSubmitDesc{
                    .commandBuffers = {commandBuffers, 1},
                    .signalFence = fence.get(),
                });
            }
            if (result) {
                result = fence->wait(5'000'000'000ull);
            }
            if (!result) {
                return RHITestResult::fail(
                    std::string("capture visualization returned ") + toString(result));
            }
            std::vector<uint32_t> displayPixels(kWidth * kHeight);
            std::vector<uint32_t> currentVisibility(kWidth * kHeight);
            std::vector<float> currentDepth(kWidth * kHeight);
            if (!copyReadback(*colorReadback, displayPixels.data(), kPixelByteSize) ||
                !copyReadback(*visibilityReadback, currentVisibility.data(), kPixelByteSize) ||
                !copyReadback(*depthReadback, currentDepth.data(), kPixelByteSize)) {
                return RHITestResult::fail("could not read visualization surfaces");
            }
            if (currentVisibility != visibilityPixels || currentDepth != depthPixels) {
                size_t idDiff = 0, depthDiff = 0, first = currentDepth.size();
                float maxDepthDiff = 0;
                for (size_t i = 0; i < currentDepth.size(); ++i) {
                    idDiff += currentVisibility[i] != visibilityPixels[i];
                    depthDiff += currentDepth[i] != depthPixels[i];
                    maxDepthDiff = std::max(maxDepthDiff, std::abs(currentDepth[i] - depthPixels[i]));
                    if (first == currentDepth.size() && currentVisibility[i] != visibilityPixels[i]) { first = i; }
                }
                return RHITestResult::fail(
                    std::string("visualization changed raw visibility/depth: ") + mode +
                    " ids=" + std::to_string(idDiff) + " depths=" + std::to_string(depthDiff) +
                    " maxDepthDiff=" + std::to_string(maxDepthDiff) +
                    (first < currentDepth.size() ? " first=" + std::to_string(first) + " id=" +
                        std::to_string(currentVisibility[first]) + "/" + std::to_string(visibilityPixels[first]) : ""));
            }
            for (size_t pixelIndex = 0; pixelIndex < displayPixels.size(); ++pixelIndex) {
                if (std::string_view(mode) == "coverage" &&
                    ((displayPixels[pixelIndex] == 0xffffffffu) !=
                     (visibilityPixels[pixelIndex] != 0u))) {
                    return RHITestResult::fail("coverage visualization does not match raw IDs");
                }
                if (std::string_view(mode) == "none" &&
                    displayPixels[pixelIndex] != displayPixels.front()) {
                    return RHITestResult::fail("disabled visualization still draws color");
                }
            }
        }

        (void)device->waitIdle();
        return RHITestResult::pass(
            "software clusters early/late=" + std::to_string(softwareClusters[0]) + "/" + std::to_string(softwareClusters[1]) +
            "; visualization preserves shared visibility/depth; rightPixels=" +
            std::to_string(rightPixelCount) +
            " leftPixels=" + std::to_string(leftPixelCount) +
            " rightRecords=" + std::to_string(rightRecordIds.size()) +
            " leftRecords=" + std::to_string(leftRecordIds.size()));
    }
};

class RenderGraphVisibilityBufferPassRenderTest : public RHITest {
public:
    RenderGraphVisibilityBufferPassRenderTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_gpu_driven_preview_pass_render";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraphPreviewRenderer preview;
        preview.setEnvironment(render::EnvironmentSettings{
            .enabled = true,
            .path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/ABeautifulGame/environment.hdr",
            .intensity = 3.0f,
            .rotationDegrees = 0.0f,
            .visible = true,
        });
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, false);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip("RenderGraphPreviewRenderer is unsupported");
            }
            return RHITestResult::fail(
                std::string("RenderGraphPreviewRenderer::initialize returned ") +
                toString(result));
        }

        render::RenderGraph graph;
        graph.setName("GPUDrivenPreviewRender");
        graph.addNode(
            "VisibilityBufferPass",
            "GPUDriven",
            render::RenderGraphProperties{
                {"path", "Asset/StandfordBunny/scene.gltf"},
                {"mode", "meshlet"},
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
            });
        graph.markOutput("GPUDriven.color");

        result = preview.render(graph, 192, 192);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("VisibilityBufferPass is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("VisibilityBufferPass render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        const uint32_t visiblePixelCount = countVisiblePixels(preview.pixels());
        if (visiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass produced too few visible pixels: ") +
                std::to_string(visiblePixelCount));
        }
        const std::vector<uint32_t> firstFramePixels = preview.pixels();

        result = preview.render(graph, 192, 192);
        if (!result) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass second-frame HZB render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const uint32_t hzbVisiblePixelCount = countVisiblePixels(preview.pixels());
        if (hzbVisiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass second-frame HZB render produced too few visible pixels: ") +
                std::to_string(hzbVisiblePixelCount));
        }
        if (preview.pixels() != firstFramePixels) {
            size_t mismatchCount = 0;
            for (size_t pixelIndex = 0; pixelIndex < firstFramePixels.size(); ++pixelIndex) {
                mismatchCount += preview.pixels()[pixelIndex] != firstFramePixels[pixelIndex] ? 1u : 0u;
            }
            return RHITestResult::fail(
                std::string("VisibilityBufferPass stationary HZB frame changed ") +
                std::to_string(mismatchCount) +
                " pixels");
        }

        render::RenderGraphNode* gpuDrivenNode = graph.findNode("GPUDriven");
        if (gpuDrivenNode == nullptr ||
            !graph.setNodeRuntimeProperty(gpuDrivenNode->id, "camera.fovDegrees", 20.0f)) {
            return RHITestResult::fail("failed to configure the GPUDriven culling test camera");
        }
        result = preview.render(graph, 192, 192);
        if (!result) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass narrow culling-camera render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const std::vector<uint32_t> capturedCullingPixels = preview.pixels();

        if (
            !graph.setNodeRuntimeProperty(gpuDrivenNode->id, "freezeCullingCamera", true)) {
            return RHITestResult::fail("failed to freeze the GPUDriven culling camera");
        }
        result = preview.render(graph, 192, 192);
        if (!result) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass frozen-camera capture render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        if (preview.pixels() != capturedCullingPixels) {
            return RHITestResult::fail(
                "freezing the GPUDriven culling camera changed the captured view");
        }

        const render::RenderGraphProperties oppositeEye =
            render::RenderGraphProperties::array({0.22f, 0.110154f, -0.00153695f});
        if (!graph.setNodeRuntimeProperty(gpuDrivenNode->id, "camera.eye", oppositeEye)) {
            return RHITestResult::fail("failed to move the GPUDriven observation camera");
        }
        result = preview.render(graph, 192, 192);
        if (!result) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass frozen-culling observation render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const uint32_t frozenVisiblePixelCount = countVisiblePixels(preview.pixels());
        if (frozenVisiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass frozen culling produced too few visible pixels: ") +
                std::to_string(frozenVisiblePixelCount));
        }
        const std::vector<uint32_t> frozenObservationPixels = preview.pixels();

        result = preview.render(graph, 192, 192);
        if (!result || preview.pixels() != frozenObservationPixels) {
            return RHITestResult::fail(
                "VisibilityBufferPass frozen culling camera was not stable while observing from another view");
        }

        if (!graph.setNodeRuntimeProperty(gpuDrivenNode->id, "freezeCullingCamera", false)) {
            return RHITestResult::fail("failed to restore live GPUDriven camera culling");
        }
        result = preview.render(graph, 192, 192);
        if (!result) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass restored live-camera render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const uint32_t liveVisiblePixelCount = countVisiblePixels(preview.pixels());
        if (liveVisiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass restored live culling produced too few visible pixels: ") +
                std::to_string(liveVisiblePixelCount));
        }
        size_t cullingCameraMismatchCount = 0;
        for (size_t pixelIndex = 0; pixelIndex < frozenObservationPixels.size(); ++pixelIndex) {
            cullingCameraMismatchCount +=
                preview.pixels()[pixelIndex] != frozenObservationPixels[pixelIndex] ? 1u : 0u;
        }
        if (cullingCameraMismatchCount < 64) {
            return RHITestResult::fail(
                "disabling the frozen culling camera did not restore view-dependent culling");
        }

        const render::RenderGraphProperties originalEye =
            render::RenderGraphProperties::array({-0.0168404f, 0.110154f, 0.22f});
        if (!graph.setNodeRuntimeProperty(gpuDrivenNode->id, "camera.eye", originalEye)) {
            return RHITestResult::fail("failed to restore the GPUDriven observation camera");
        }
        if (!graph.setNodeRuntimeProperty(gpuDrivenNode->id, "camera.fovDegrees", 60.0f)) {
            return RHITestResult::fail("failed to restore the GPUDriven camera FOV");
        }

        result = preview.render(graph, 128, 96);
        if (!result) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass resize-down render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const uint32_t resizedDownVisiblePixelCount = countVisiblePixels(preview.pixels());
        if (resizedDownVisiblePixelCount < 128) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass resize-down render produced too few visible pixels: ") +
                std::to_string(resizedDownVisiblePixelCount));
        }

        result = preview.render(graph, 256, 144);
        if (!result) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass resize-up render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }
        const uint32_t resizedUpVisiblePixelCount = countVisiblePixels(preview.pixels());
        if (resizedUpVisiblePixelCount < 256) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass resize-up render produced too few visible pixels: ") +
                std::to_string(resizedUpVisiblePixelCount));
        }

        render::RenderGraph lodGraph;
        lodGraph.setName("GPUDrivenPreviewLODRender");
        lodGraph.addNode(
            "VisibilityBufferPass",
            "GPUDriven",
            render::RenderGraphProperties{
                {"path", "Asset/StandfordBunny/scene.gltf"},
                {"mode", "lod"},
                {"lodLevel", 0},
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
            });
        lodGraph.markOutput("GPUDriven.color");

        result = preview.render(lodGraph, 192, 192);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("VisibilityBufferPass LOD mode is unsupported on this device: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("VisibilityBufferPass LOD render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }

        const uint32_t lodVisiblePixelCount = countVisiblePixels(preview.pixels());
        if (lodVisiblePixelCount < 512) {
            return RHITestResult::fail(
                std::string("VisibilityBufferPass LOD mode produced too few visible pixels: ") +
                std::to_string(lodVisiblePixelCount));
        }

        return RHITestResult::pass();
    }
};

class RenderGraphGPUDrivenAlphaMaskRenderTest : public RHITest {
public:
    RenderGraphGPUDrivenAlphaMaskRenderTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_gpu_driven_alpha_mask_render";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraphPreviewRenderer preview;
        preview.setEnvironment(render::EnvironmentSettings{
            .enabled = false,
            .intensity = 0.0f,
            .visible = false,
        });
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, false);
        if (!result) {
            return render::hasError(result, render::Error::Unsupported)
                ? RHITestResult::skip("GPUDriven alpha-mask preview is unsupported")
                : RHITestResult::fail(
                      std::string("RenderGraphPreviewRenderer::initialize returned ") +
                      toString(result));
        }

        constexpr uint32_t extent = 128;
        struct Fixture {
            const char* directory;
            bool doubleSided;
            bool rearVisible;
        };
        std::string summary;
        for (const Fixture fixture : {
                 Fixture{"gpu-driven-alpha-mask-scene", true, false},
                 Fixture{"gpu-driven-alpha-mask-rear-blend", true, true},
                 Fixture{"gpu-driven-alpha-mask-single-sided-scene", false, false}}) {
            const auto directory = context.outputDirectory / fixture.directory;
            std::filesystem::path scenePath;
            std::string message;
            if (!writeAlphaMaskScene(directory, scenePath, message, fixture.doubleSided, fixture.rearVisible ? 1.0f : 0.0f)) {
                return RHITestResult::fail(message);
            }

            render::RenderGraph graph;
            graph.setName("GPUDrivenAlphaMaskRender");
            const auto* node = graph.addNode(
                "VisibilityBufferPass",
                "GPUDriven",
                render::RenderGraphProperties{
                    {"path", scenePath.string()},
                    {"visualization", "coverage"},
                    {"instanceHzbCull", false},
                    {"meshletNormalConeCull", false},
                    {"camera", {
                        {"projection", "perspective"},
                        {"fovDegrees", 60.0f},
                        {"znear", 0.01f},
                        {"zfar", 10.0f},
                        {"reversedZ", true},
                        {"eye", {0.0f, 0.0f, 2.0f}},
                        {"center", {0.0f, 0.0f, 0.0f}},
                        {"up", {0.0f, 1.0f, 0.0f}},
                    }},
                });
            graph.markOutput("GPUDriven.color");
            graph.markOutput("GPUDriven.visibility");
            graph.markOutput("GPUDriven.depth");
            for (bool back : {false, true}) {
                const std::string view = back ? "back" : "front";
                const std::string label = std::string(fixture.directory) + "/" + view;
                if (back && !graph.setNodeRuntimeProperty(node->id, "camera.eye",
                        render::RenderGraphProperties::array({0.0f, 0.0f, -2.0f}))) {
                    return RHITestResult::fail("failed to move the GPUDriven camera behind the MASK quad");
                }
                result = preview.render(graph, extent, extent, "GPUDriven.color");
                if (!result) {
                    if (summary.empty() && render::hasError(result, render::Error::Unsupported)) {
                        return RHITestResult::skip("VisibilityBufferPass is unsupported: " + preview.lastLog());
                    }
                    return RHITestResult::fail(label + " render returned " + toString(result) + ": " + preview.lastLog());
                }

                // Verify the published classification as well as the visible winner.
                // Only the untextured, constant-alpha-one BLEND qualifies as opaque.
                auto* host = preview.subsystemHost();
                auto* gpuScene = host ? host->get<render::GPUSceneSubsystem>() : nullptr;
                if (!gpuScene) { return RHITestResult::fail(label + " missing GPUScene"); }
                const auto materials = gpuScene->scene().materials();
                const auto rear = std::find_if(materials.begin(), materials.end(), [](const auto& record) {
                    return record.material.alphaMode == "BLEND";
                });
                const auto expectedBucket = fixture.rearVisible ? render::GPUSceneDrawBucket::OpaqueSingleSided
                                                                : render::GPUSceneDrawBucket::Blend;
                if (rear == materials.end() || rear->bucket != expectedBucket) {
                    return RHITestResult::fail(label + " expected rear bucket " + render::gpuSceneDrawBucketName(expectedBucket) +
                        " got " + (rear == materials.end() ? "missing" : render::gpuSceneDrawBucketName(rear->bucket)));
                }

                // Read the same frame as the white coverage diagnostic. A visibility ID
                // addresses a stream record, not a stable material index. The two planes
                // have distinct reversed-Z depths, so depth identifies the winner.
                constexpr std::array<std::string_view, 2> outputs{"GPUDriven.visibility", "GPUDriven.depth"};
                std::vector<std::vector<std::byte>> bytes;
                std::vector<render::Format> formats;
                result = preview.readbackOutputs(outputs, bytes, &formats);
                if (!result) {
                    return RHITestResult::fail(label + " readback returned " + toString(result) + ": " + preview.lastLog());
                }
                const auto& pixels = preview.pixels();
                if (formats[0] != render::Format::R32Uint || formats[1] != render::Format::D32Sfloat ||
                    pixels.size() != extent * extent || bytes[0].size() != pixels.size() * sizeof(uint32_t) ||
                    bytes[1].size() != pixels.size() * sizeof(float)) {
                    return RHITestResult::fail(label + " unexpected coverage, visibility or depth format/extent");
                }

                // At 60 degrees the unit half-width projects to 64*sqrt(3)/distance
                // pixels. Pixel centers cover 110x110 at z=0 and 106x106 at z=-0.1.
                // The right half of the MASK texture survives (mirrored from behind).
                // A single-sided BLEND with alpha=1 fills only the 53x106 exposed
                // rear pixels. Alpha=0 must leave those holes completely empty.
                constexpr auto deviceDepth = [](float distance) {
                    return (0.01f / distance) * ((10.0f - distance) / (10.0f - 0.01f));
                };
                constexpr float center = extent / 2.0f;
                const float focalPixels = center * std::sqrt(3.0f);
                uint32_t maskCount = 0, blendCount = 0;
                std::vector<uint32_t> winners(pixels.size());
                for (size_t i = 0; i < pixels.size(); ++i) {
                    const size_t x = i % extent, y = i / extent;
                    const float dx = float(x) + 0.5f - center;
                    const float dy = float(y) + 0.5f - center;
                    const float radius = std::max(std::abs(dx), std::abs(dy));
                    const bool expectMask = (!back || fixture.doubleSided) && (back ? dx < 0.0f : dx > 0.0f) &&
                        radius < focalPixels / 2.0f;
                    const bool expectBlend = !back && fixture.rearVisible && !expectMask && radius < focalPixels / 2.1f;
                    uint32_t id;
                    float depth;
                    std::memcpy(&id, bytes[0].data() + i * sizeof(id), sizeof(id));
                    std::memcpy(&depth, bytes[1].data() + i * sizeof(depth), sizeof(depth));
                    const bool mask = std::abs(depth - deviceDepth(2.0f)) < 1e-6f;
                    const bool blend = std::abs(depth - deviceDepth(2.1f)) < 1e-6f;
                    const bool visible = (id >> render::kVisibilityTriangleBits) != 0u;
                    const uint32_t rgb = pixels[i] & 0x00ffffffu;
                    const bool colorMatches = visible ? rgb == 0x00ffffffu : (rgb & 0x00e0e0e0u) == 0u;
                    if (mask != expectMask || blend != expectBlend || visible != (expectMask || expectBlend) ||
                        (!visible && depth != 0.0f) || !colorMatches) {
                        return RHITestResult::fail(label + " winner mismatch x=" + std::to_string(x) +
                            " y=" + std::to_string(y) + " expected=" + (expectMask ? "MASK" : expectBlend ? "BLEND" : "clear") +
                            " depth=" + std::to_string(depth) + " visibility=" + std::to_string(id) + " rgb=" + std::to_string(rgb));
                    }
                    maskCount += mask;
                    blendCount += blend;
                    winners[i] = packRgba8(mask ? 255 : 0, 0, blend ? 255 : 0, 255);
                }
                if (!saveRgba8Png(directory / (view + "-winners.png"),
                        reinterpret_cast<const uint8_t*>(winners.data()), extent, extent, message)) {
                    return RHITestResult::fail(message);
                }
                summary += label + " rearBucket=" + render::gpuSceneDrawBucketName(rear->bucket) +
                    " MASK=" + std::to_string(maskCount) + " BLEND=" + std::to_string(blendCount) +
                    " clear=" + std::to_string(pixels.size() - maskCount - blendCount) + "\n";
            }
        }
        return RHITestResult::pass(summary);
    }
};

class RenderGraphGPUDrivenSponzaVisibilityRenderTest : public RHITest {
public:
    RenderGraphGPUDrivenSponzaVisibilityRenderTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_gpu_driven_sponza_visibility_render";
    }

    RHITestResult run(RHITestContext& context) override
    {
        const std::filesystem::path sponzaPath =
            std::filesystem::path(PROJECT_SOURCE_DIR) /
            "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf";
        if (!std::filesystem::is_regular_file(sponzaPath)) {
            return RHITestResult::skip("SuperSponza glTF is not present");
        }

        render::RenderGraphPreviewRenderer preview;
        render::EnvironmentSettings environment{
            .enabled = true,
            .path = std::filesystem::path(PROJECT_SOURCE_DIR) /
                "Asset/ABeautifulGame/environment.hdr",
            .intensity = 3.0f,
            .rotationDegrees = 0.0f,
            .visible = true,
        };
        preview.setEnvironment(environment);
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, false);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip("RenderGraphPreviewRenderer is unsupported");
            }
            return RHITestResult::fail(
                std::string("RenderGraphPreviewRenderer::initialize returned ") +
                toString(result));
        }

        render::RenderGraph graph;
        graph.setName("GPUDrivenSponzaVisibilityRender");
        graph.addNode(
            "VisibilityBufferPass",
            "GPUDriven",
            render::RenderGraphProperties{
                {"path", "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf"},
                {"materialTextureBudgetMiB", 8192},
                {"visualization", "meshlet"},
                {"instanceFrustumCull", true},
                {"instanceHzbCull", true},
                {"meshletFrustumCull", true},
                {"meshletNormalConeCull", true},
                {"camera", {
                    {"eye", {5.433790f, 5.599402f, 1.739370f}},
                    {"center", {5.630164f, 5.576646f, 1.765344f}},
                    {"up", {0.0f, 1.0f, 0.0f}},
                    {"projection", "perspective"},
                    {"fovDegrees", 60.0f},
                    {"znear", 0.1f},
                    {"zfar", 10000.0f},
                    {"reversedZ", true},
                }},
            });
        graph.markOutput("GPUDriven.color");

        result = preview.render(graph, 256, 256);
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(
                    std::string("SuperSponza visibility rendering is unsupported: ") + preview.lastLog());
            }
            return RHITestResult::fail(
                std::string("SuperSponza visibility render returned ") +
                toString(result) +
                ": " +
                preview.lastLog());
        }


        const std::vector<uint32_t> meshletPixels = preview.pixels();
        if (countVisiblePixels(meshletPixels) < 2048) {
            return RHITestResult::fail("Sponza visibility contains too few covered pixels");
        }
        const auto memory = preview.subsystemHost()->device()->memoryBudget();
        const auto& textures = memory.domains[size_t(render::MemoryBudgetDomain::MaterialTextures)];
        const auto& heap = memory.heaps[memory.primaryDeviceLocalHeap];
        std::ofstream(context.outputDirectory / "SuperSponzaResidentAllocation.json") <<
            nlohmann::json{{"materialAllocationBytes", textures.allocationBytes},
                {"materialPeakAllocationBytes", textures.peakAllocationBytes}, {"materialImages", textures.allocationCount},
                {"localHeapUsageBytes", heap.usageBytes}, {"localHeapBlockBytes", heap.blockBytes},
                {"localHeapAllocationBytes", heap.allocationBytes}, {"coveredPixels", countVisiblePixels(meshletPixels)}}.dump(2) << '\n';
        std::string imageLog;
        if (!saveRgba8Png(context.outputDirectory / "SuperSponzaResident-meshlet.png",
                reinterpret_cast<const uint8_t*>(meshletPixels.data()), 256, 256, imageLog)) {
            return RHITestResult::fail(imageLog);
        }
        result = preview.render(graph, 256, 256);
        if (!result || preview.pixels() != meshletPixels) {
            return RHITestResult::fail("stationary HZB changed meshlet-ID visualization");
        }
        // Lighting is intentionally irrelevant to this pass, even with an
        // invalid environment path; no environment subsystem should activate.
        environment.path = "Asset/does-not-exist.hdr";
        environment.rotationDegrees = 90.0f;
        environment.intensity = 100.0f;
        preview.setEnvironment(environment);
        result = preview.render(graph, 256, 256);
        if (!result || preview.pixels() != meshletPixels ||
            preview.subsystemHost()->get<render::EnvironmentLightingSubsystem>() != nullptr) {
            return RHITestResult::fail("visibility rasterization still depends on environment shading");
        }
        result = preview.render(graph, 256, 256, "GPUDriven.visibility");
        if (!result || preview.pixels().size() != meshletPixels.size()) {
            return RHITestResult::fail("Sponza visibility-ID readback failed");
        }
        const std::vector<uint32_t> visibilityPixels = preview.pixels();
        std::ofstream visibilityFile(context.outputDirectory / "SuperSponzaResident-visibility.bin", std::ios::binary);
        visibilityFile.write(reinterpret_cast<const char*>(visibilityPixels.data()),
            visibilityPixels.size() * sizeof(uint32_t));
        if (!visibilityFile) {
            return RHITestResult::fail("failed to save Sponza visibility-ID readback");
        }
        size_t legacyCoverageMismatch = 0;
        size_t lowRedCoveredPixels = 0;
        for (size_t i = 0; i < visibilityPixels.size(); ++i) {
            // Match GPUDrivenRasterCommon::unpackVisibilityId. Shaded ID colors
            // can have a red channel below 32 even when the visibility is valid.
            const bool covered = (visibilityPixels[i] >> render::kVisibilityTriangleBits) != 0u;
            const bool legacyCovered = (meshletPixels[i] & 0xffu) >= 32u;
            legacyCoverageMismatch += covered != legacyCovered ? 1u : 0u;
            lowRedCoveredPixels += covered && !legacyCovered ? 1u : 0u;
        }
        nlohmann::json comparison{{"pixels", visibilityPixels.size()},
            {"legacyRedCoverageMismatch", legacyCoverageMismatch}, {"lowRedCoveredPixels", lowRedCoveredPixels},
            {"minimumCoveredPixels", 2048}, {"minimumTriangleDifferences", 1024}, {"modes", nlohmann::json::array()}};
        render::RenderGraphNode* node = graph.findNode("GPUDriven");
        if (node == nullptr) {
            return RHITestResult::fail("Sponza visibility node is missing");
        }
        std::string message;
        for (const char* mode : {"meshlet", "triangle", "depth", "coverage", "none"}) {
            if (!graph.setNodeRuntimeProperty(node->id, "visualization", mode)) {
                return RHITestResult::fail("failed to select visibility visualization");
            }
            result = preview.render(graph, 256, 256);
            if (!result) {
                return RHITestResult::fail(std::string("Sponza visualization ") + mode +
                    " returned " + toString(result) + ": " + preview.lastLog());
            }
            const auto& pixels = preview.pixels();
            size_t different = 0;
            size_t covered = 0;
            size_t coverageMismatch = 0;
            for (size_t i = 0; i < pixels.size(); ++i) {
                const bool wasCovered = (visibilityPixels[i] >> render::kVisibilityTriangleBits) != 0u;
                const uint32_t rgb = pixels[i] & 0x00ffffffu;
                covered += wasCovered ? 1u : 0u;
                different += pixels[i] != meshletPixels[i] ? 1u : 0u;
                if (std::string_view(mode) == "coverage" &&
                    ((rgb == 0x00ffffffu) != wasCovered)) {
                    ++coverageMismatch;
                }
                if (std::string_view(mode) == "depth" && wasCovered &&
                    (((rgb >> 8u) & 0xffu) != (rgb & 0xffu) ||
                        ((rgb >> 16u) & 0xffu) != (rgb & 0xffu))) {
                    return RHITestResult::fail("device-depth visualization is not grayscale");
                }
                if (std::string_view(mode) == "none" && pixels[i] != pixels.front()) {
                    return RHITestResult::fail("disabled visualization did not clear the debug output");
                }
            }
            if (covered < 2048 || (std::string_view(mode) == "triangle" && different < 1024)) {
                return RHITestResult::fail("triangle-ID visualization did not distinguish triangles");
            }
            if (!saveRgba8Png(
                    context.outputDirectory / (std::string("visibility_buffer_sponza_") + mode + ".png"),
                    reinterpret_cast<const uint8_t*>(pixels.data()), 256, 256, message)) {
                return RHITestResult::fail(message);
            }
            comparison["modes"].push_back({{"mode", mode}, {"coveredPixels", covered},
                {"differentPixels", different}, {"coverageMismatch", coverageMismatch}});
            std::ofstream(context.outputDirectory / "SuperSponzaResidentVisibilityComparison.json") << comparison.dump(2) << '\n';
            if (coverageMismatch != 0) {
                return RHITestResult::fail("coverage display differs from visibility coverage");
            }
        }
        graph.setNodeRuntimeProperty(node->id, "visualization", "meshlet");
        for (uint32_t frame = 0; frame < 2; ++frame) {
            result = preview.render(graph, 256, 133);
            if (!result || preview.pixels().size() != 256u * 133u ||
                countVisiblePixels(preview.pixels()) < 1024) {
                return RHITestResult::fail("Sponza non-square visibility/HZB regression");
            }
        }
        return RHITestResult::pass("validated unshaded ID/depth/coverage/off visualizations");
    }
};

class RenderGraphStreamedAsyncAccelerationStructureTest : public RHITest {
public:
    RenderGraphStreamedAsyncAccelerationStructureTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_streamed_async_acceleration_structure";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 160, kHeight = 96;
        const auto source = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/StandfordBunny/scene.gltf";
        const auto cache = std::filesystem::absolute(context.outputDirectory / "AsyncRtasBunny.meshstream.bin");
        std::string log;
        if (!scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = cache,
                .meshletOptions = {.maxWorkers = 1}}, log)) {
            return RHITestResult::fail(log);
        }
        RenderSampleLoadResult sample;
        if (!loadBuiltInRenderSample(kDefaultGPUDrivenSampleId, sample, log) ||
            !setRenderSampleScenePath(sample, source.generic_string(), log)) {
            return RHITestResult::fail(log);
        }
        auto& graph = sample.graph;
        auto* visibility = graph.findNode("VBuffer");
        if (!visibility) { return RHITestResult::fail("streamed sample has no visibility producer"); }
        const auto visibilityId = visibility->id;
        auto& props = visibility->properties;
        props["streamAssetPath"] = cache.generic_string();
        props["enableClusterRtx"] = true;
        props["maxResidentPages"] = 64; props["maxResidentBytes"] = 16777216;
        props["maxLockedFallbackPages"] = 64; props["maxActiveGroups"] = 1024;
        props["maxClasBytes"] = 16777216; props["maxClasBuildClusters"] = 2048;
        props["maxBlasBytes"] = 16777216; props["maxFallbackBlasBytes"] = 16777216;
        props["maxGpuPageRequests"] = 1024; props["maxGpuPageUnloadRequests"] = 1024;
        props["maxTraversalWorkers"] = 32; props["maxTraversalWorkItems"] = 2048;
        props["autoLod"] = false; props["lodLevel"] = 0;
        props["instanceFrustumCull"] = false; props["instanceHzbCull"] = false;
        props["meshletFrustumCull"] = false; props["hybridRaster"] = false;
        graph.findNode("Shadows")->properties["sigmaDenoise"] = false;
        for (const char* name : {"DLSSSR", "DLSSNR", "AutoExposure"}) {
            if (auto* node = graph.findNode(name)) { graph.removeNode(node->id); }
        }
        graph.addEdge("Deferred.color", "FinalBlit.source");
        graph.addEdge("VBuffer.accelerationStructure", "Shadows.accelerationStructure");
        graph.markOutput("FinalBlit.color");
        scene::Scene fixture;
        if (!fixture.loadStreamMetadata(source)) { return RHITestResult::fail(fixture.lastLoadResult().error); }
        const auto center = fixture.bounds().center();
        const auto radius = fixture.bounds().radius();
        graph.setViewProperties({{"camera", {{"eye", {center.x, center.y + radius * .3f, center.z + radius * 3}},
            {"center", {center.x, center.y, center.z}}, {"znear", .01}, {"zfar", 100},
            {"fovDegrees", 50}, {"reversedZ", true}}}, {"temporalJitter", false}});
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 2;
        environment::WorldEnvironment celestial;
            auto& sun = celestial.sun;
        sun.enabled = true; sun.illuminance = 10; sun.angularRadius = 0;
        sun.direction = float3(.6f, -1, -.3f);

        RenderGraphPreviewRenderer preview;
        auto result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false);
        if (!result) {
            return hasError(result, Error::Unsupported) ? RHITestResult::skip("streamed RTAS features unavailable") :
                RHITestResult::fail(std::string("preview initialize returned ") + toString(result));
        }
        preview.setEnvironment({.enabled = false});
        preview.setWorldEnvironment(celestial);
        preview.setLighting(lighting);
        preview.setExecutionCaptureEnabled(true);
        for (uint32_t frame = 0; frame < 24; ++frame) {
            result = preview.render(graph, kWidth, kHeight, "FinalBlit.color");
            if (!result) {
                return hasError(result, Error::Unsupported) ? RHITestResult::skip(preview.lastLog()) :
                    RHITestResult::fail("async RTAS render failed: " + preview.lastLog());
            }
        }
        const auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
        if (!streamer || !streamer->sceneReadiness().ready) {
            return RHITestResult::fail("streamed RTAS fixture did not finish fallback publication");
        }
        // Keep timing informational: a small correctness fixture does not
        // establish a production speedup. Both modes use the same warmed graph.
        RenderGraphProperties timings = RenderGraphProperties::array();
        const auto measure = [&](bool preferred) -> Result<> {
            for (uint32_t frame = 0; frame < 32; ++frame) {
                const auto started = std::chrono::steady_clock::now();
                auto measured = preview.render(graph, kWidth, kHeight, "FinalBlit.color");
                const double wallMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - started).count();
                if (!measured) { return measured; }
                const auto& stats = preview.executionStats();
                RenderGraphProperties sampleTiming{{"AsyncComputePreferred", preferred},
                    {"sample", frame}, {"renderAndReadbackWallMilliseconds", wallMs}};
                if (stats.gpuTimingAvailable) {
                    sampleTiming["graphGpuMilliseconds"] = stats.gpuMilliseconds;
                }
                timings.push_back(std::move(sampleTiming));
            }
            return {};
        };
        if (!measure(true)) { return RHITestResult::fail("async RTAS timing frames failed: " + preview.lastLog()); }
        const auto asynchronous = preview.pixels();
        if (asynchronous.empty() || std::count_if(asynchronous.begin(), asynchronous.end(),
                [&](uint32_t pixel) { return pixel != asynchronous.front(); }) < 64) {
            return RHITestResult::fail("async RTAS deferred image contains no useful geometry");
        }
        auto snapshot = preview.executionSnapshot();
        if (!snapshot || !snapshot->success) { return RHITestResult::fail("async RTAS capture is missing"); }
        const RenderGraphExecutionResourceSnapshot* accelerationStructure = nullptr;
        const RenderGraphExecutionPassSnapshot* producer = nullptr;
        for (const auto& resource : snapshot->resources) {
            if (resource.type == RenderGraphResourceType::AccelerationStructure &&
                resource.name == "VBuffer.accelerationStructure") { accelerationStructure = &resource; }
        }
        for (const auto& pass : snapshot->passes) { if (pass.name == "VBuffer") { producer = &pass; } }
        if (!accelerationStructure || !producer || !accelerationStructure->memory.allocationId) {
            return RHITestResult::fail("stream TLAS is missing from first-class graph allocation capture");
        }
        bool buildWrite = false, consumerRead = false, consumerBarrier = false;
        for (const auto& use : producer->uses) {
            buildWrite |= use.resourceId == accelerationStructure->id && use.writes &&
                (uint64_t(use.scope.access) & uint64_t(AccessBits::AccelerationStructureWrite));
        }
        for (const auto& pass : snapshot->passes) {
            if (pass.name != "Shadows" && pass.name != "Deferred") { continue; }
            const bool producerDependency = std::find(pass.predecessors.begin(), pass.predecessors.end(), producer->id) != pass.predecessors.end();
            for (const auto& use : pass.uses) {
                consumerRead |= producerDependency && use.resourceId == accelerationStructure->id && use.reads &&
                    (uint64_t(use.scope.access) & uint64_t(AccessBits::AccelerationStructureRead));
            }
            for (const auto& barrier : pass.barriers) {
                consumerBarrier |= barrier.resourceId == accelerationStructure->id &&
                    (uint64_t(barrier.beforeScope.access) & uint64_t(AccessBits::AccelerationStructureWrite)) &&
                    (uint64_t(barrier.afterScope.access) & uint64_t(AccessBits::AccelerationStructureRead));
            }
        }
        if (!buildWrite || !consumerRead || !consumerBarrier) {
            return RHITestResult::fail("AS build-to-ray-query graph dependency or inferred barrier is missing");
        }
        const auto hasRtasBranch = [&](const RenderGraphExecutionSnapshot& capture) {
            return std::any_of(capture.segments.begin(), capture.segments.end(), [&](const auto& segment) {
                return segment.passId == producer->id && segment.role == RenderGraphSegmentRole::ComputeBranch;
            });
        };
        const bool independentCompute = std::any_of(snapshot->queues.begin(), snapshot->queues.end(),
            [](const auto& queue) { return queue.type == QueueType::Compute; });
        if (independentCompute && !hasRtasBranch(*snapshot)) {
            return RHITestResult::fail("default RTAS preference did not fork the compute build");
        }
        if (!graph.setNodeRuntimeProperty(visibilityId, "AsyncComputePreferred", false)) {
            return RHITestResult::fail("failed to disable async RTAS preference");
        }
        for (uint32_t frame = 0; frame < 24; ++frame) {
            if (!preview.render(graph, kWidth, kHeight, "FinalBlit.color")) {
                return RHITestResult::fail("graphics RTAS fallback render failed: " + preview.lastLog());
            }
        }
        if (!measure(false)) { return RHITestResult::fail("graphics RTAS timing frames failed: " + preview.lastLog()); }
        std::ofstream(context.outputDirectory / "StreamedAsyncRtasTiming.json") <<
            RenderGraphProperties{{"width", kWidth}, {"height", kHeight},
                {"warmupFramesPerMode", 24}, {"measuredScope", "Headless render and readback wall time; optional graph GPU envelope"},
                {"samples", std::move(timings)}}.dump(2) << '\n';
        const auto fallback = preview.executionSnapshot();
        if (!fallback || !fallback->success || hasRtasBranch(*fallback)) {
            return RHITestResult::fail("disabled RTAS preference still forked the compute build");
        }
        if (preview.pixels() != asynchronous) {
            return RHITestResult::fail("async and graphics RTAS builds produced different deferred/shadow output");
        }
        if (!saveRgba8Png(context.outputDirectory / "StreamedAsyncRtas.png",
                reinterpret_cast<const uint8_t*>(asynchronous.data()), kWidth, kHeight, log)) {
            return RHITestResult::fail(log);
        }
        return RHITestResult::pass(independentCompute ?
            "Async stream TLAS, first-class AS edges/barriers and flag-disabled output equality" :
            "Compute queue unavailable: validated AS graph barriers and graphics fallback output equality");
    }
};

class ImportancePdfSizeTest : public RHITest {
public:
    ImportancePdfSizeTest()
    {
        type = RHITestType::Resource;
        name = "importance_pdf_size";
    }

    RHITestResult run(RHITestContext&) override
    {
        const render::ImportancePdfSize lightPdfSize = render::computeImportancePdfTextureSize(257);
        if (lightPdfSize.width != 32 || lightPdfSize.height != 16 || lightPdfSize.mipCount != 6) {
            return RHITestResult::fail("RTXDI local-light PDF sizing does not match a power-of-two rectangle");
        }
        return RHITestResult::pass("validated GPU PDF texture sizing");
    }
};

class ReGIRGridLayoutTest : public RHITest {
public:
    ReGIRGridLayoutTest()
    {
        type = RHITestType::Resource;
        name = "regir_grid_layout";
    }

    RHITestResult run(RHITestContext&) override
    {
        const render::ReGIRGridLayout layout = render::computeReGIRGridLayout(12, 64);
        if (!layout.valid() ||
            layout.cellCount != 1728 ||
            layout.lightSlotCount != 110592 ||
            layout.bufferByteSize !=
                static_cast<uint64_t>(110592 + render::kReGIRHeaderRecordCount) *
                    render::kReGIRRecordByteSize) {
            return RHITestResult::fail("ReGIR grid layout or buffer sizing is incorrect");
        }

        if (render::computeReGIRGridLayout(0, 64).valid() ||
            render::computeReGIRGridLayout(12, 0).valid() ||
            render::computeReGIRGridLayout(UINT32_MAX, UINT32_MAX).valid()) {
            return RHITestResult::fail("invalid ReGIR grid parameters were accepted");
        }
        return RHITestResult::pass("validated ReGIR cell, slot, and buffer layout");
    }
};

class EnvironmentSubsystemAsyncSnapshotTest : public RHITest {
public:
    EnvironmentSubsystemAsyncSnapshotTest()
    {
        type = RHITestType::Rendering;
        name = "environment_subsystem_async_snapshot";
    }

    RHITestResult run(RHITestContext&) override
    {
        registerTestPass();
        render::RenderGraph graph;
        graph.addNode("TestEnvironmentConsumerPass", "EnvironmentConsumerA");
        graph.addNode("TestEnvironmentConsumerPass", "EnvironmentConsumerB");
        if (!graph.markOutput("EnvironmentConsumerA.color") ||
            !graph.markOutput("EnvironmentConsumerB.color")) {
            return RHITestResult::fail("failed to construct the shared environment graph");
        }

        render::RenderGraphPreviewRenderer preview;
        preview.setEnvironment(render::EnvironmentSettings{});
        render::Result<> result = metallic::tests::initializeSharedPreview(preview, false, false);
        if (!result) {
            return RHITestResult::skip(
                std::string("RenderGraphPreviewRenderer::initialize returned ") + toString(result));
        }
        result = preview.render(graph, 16, 16, "EnvironmentConsumerA.color");
        if (!result) {
            return RHITestResult::fail("initial environment render failed: " + preview.lastLog());
        }

        render::EnvironmentLightingSubsystem* subsystem =
            preview.subsystemHost()->get<render::EnvironmentLightingSubsystem>();
        if (subsystem == nullptr ||
            !subsystem->snapshot().valid() ||
            subsystem->snapshot().pdfView == nullptr) {
            return RHITestResult::fail("environment subsystem did not publish its black fallback");
        }
        const render::TextureView* fallbackView = subsystem->snapshot().radianceView;
        const uint64_t fallbackRevision = subsystem->snapshot().resourceRevision;

        result = preview.render(graph, 24, 16, "EnvironmentConsumerA.color");
        if (!result ||
            subsystem->snapshot().radianceView != fallbackView ||
            subsystem->snapshot().resourceRevision != fallbackRevision) {
            return RHITestResult::fail("RenderGraph resize recreated the active environment resource");
        }

        render::EnvironmentSettings environment;
        environment.path = std::filesystem::path(PROJECT_SOURCE_DIR) /
            "Asset/ABeautifulGame/environment.hdr";
        preview.setEnvironment(environment);
        result = preview.render(graph, 24, 16, "EnvironmentConsumerA.color");
        if (!result ||
            subsystem->snapshot().radianceView != fallbackView ||
            subsystem->snapshot().resourceRevision != fallbackRevision) {
            return RHITestResult::fail("environment resource changed before asynchronous decode completed");
        }

        bool switched = false;
        for (uint32_t attempt = 0; attempt < 5000 && !switched; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            result = preview.render(graph, 24, 16, "EnvironmentConsumerA.color");
            if (!result) {
                return RHITestResult::fail("environment switch render failed: " + preview.lastLog());
            }
            const render::EnvironmentLightingSnapshot& snapshot = subsystem->snapshot();
            switched = snapshot.status == render::EnvironmentLightingStatus::Ready &&
                snapshot.mapAvailable &&
                snapshot.pdfView != nullptr &&
                snapshot.resourceRevision > fallbackRevision;
        }
        if (!switched || subsystem->decodeCount() != 1u) {
            return RHITestResult::fail(
                "shared environment did not complete exactly one HDR decode: status=" +
                std::to_string(static_cast<uint32_t>(subsystem->snapshot().status)) +
                " decodeCount=" + std::to_string(subsystem->decodeCount()) +
                " revision=" + std::to_string(subsystem->snapshot().resourceRevision) +
                " error=" + subsystem->snapshot().error);
        }

        const render::TextureView* readyView = subsystem->snapshot().radianceView;
        const uint64_t readyRevision = subsystem->snapshot().resourceRevision;
        environment.path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/does-not-exist.hdr";
        preview.setEnvironment(environment);
        bool degraded = false;
        for (uint32_t attempt = 0; attempt < 100 && !degraded; ++attempt) {
            result = preview.render(graph, 24, 16, "EnvironmentConsumerA.color");
            if (!result) {
                return RHITestResult::fail("degraded environment render failed: " + preview.lastLog());
            }
            const render::EnvironmentLightingSnapshot& snapshot = subsystem->snapshot();
            degraded = snapshot.status == render::EnvironmentLightingStatus::Degraded;
            if (!degraded) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        if (!degraded ||
            subsystem->snapshot().radianceView != readyView ||
            subsystem->snapshot().resourceRevision != readyRevision ||
            subsystem->decodeCount() != 2u) {
            return RHITestResult::fail("failed environment switch did not preserve the last ready snapshot");
        }
        return RHITestResult::pass();
    }
};

class RenderGraphMissingSubsystemDiagnosticTest : public RHITest {
public:
    RenderGraphMissingSubsystemDiagnosticTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_missing_subsystem_diagnostic";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();
        render::RenderGraph graph;
        graph.addNode("TestMissingSubsystemPass", "MissingSubsystemUser");
        if (!graph.markOutput("MissingSubsystemUser.color")) {
            return RHITestResult::fail("failed to construct missing-subsystem graph");
        }

        render::RenderGraphExecutor executor;
        std::string log;
        const render::Result<> result = executor.compile(context.device, graph, 16, 16, log);
        if (result ||
            log.find("MissingSubsystemUser") == std::string::npos ||
            log.find("test.missing-required-subsystem") == std::string::npos) {
            return RHITestResult::fail("missing subsystem diagnostic did not name the pass and subsystem: " + log);
        }
        return RHITestResult::pass();
    }
};

class RenderSubsystemHostLifecycleTest : public RHITest {
public:
    RenderSubsystemHostLifecycleTest()
    {
        type = RHITestType::Resource;
        name = "render_subsystem_host_lifecycle";
    }

    RHITestResult run(RHITestContext& context) override
    {
        struct Probe final : render::IRenderSubsystem {
            Probe(std::string name, std::vector<std::string>& events, bool failBegin = false)
                : name(std::move(name)), events(events), failBegin(failBegin)
            {
            }

            render::Result<> initialize(const render::RenderSubsystemInitContext&, std::string&) override
            {
                events.push_back("init:" + name);
                return {};
            }

            render::Result<> beginFrame(
                const render::RenderSubsystemFrameContext&,
                render::RenderChangeBits&,
                std::string& log) override
            {
                events.push_back("begin:" + name);
                if (failBegin) {
                    log = "probe failure";
                    return render::makeError(render::Error::Failure);
                }
                return {};
            }

            void endFrame(const render::RenderSubsystemFrameContext&) override
            {
                events.push_back("end:" + name);
            }

            void shutdown() override
            {
                events.push_back("shutdown:" + name);
            }

            std::string name;
            std::vector<std::string>& events;
            bool failBegin = false;
        };

        auto registerProbe = [](
                                 render::RenderSubsystemHost& host,
                                 std::string id,
                                 std::vector<std::string> dependencies,
                                 std::vector<std::string>& events,
                                 std::string& log,
                                 bool failBegin = false) {
            const std::string probeName = id;
            return host.registerSubsystem(
                render::RenderSubsystemRegistration{
                    .id = std::move(id),
                    .dependencies = std::move(dependencies),
                    .factory = [probeName, &events, failBegin]() {
                        return std::make_unique<Probe>(probeName, events, failBegin);
                    },
                },
                log);
        };

        std::vector<std::string> events;
        std::string log;
        render::RenderSubsystemHost host;
        if (!registerProbe(host, "test.base", {}, events, log) ||
            !registerProbe(host, "test.consumer", {"test.base"}, events, log)) {
            return RHITestResult::fail(log);
        }
        if (registerProbe(host, "test.base", {}, events, log)) {
            return RHITestResult::fail("duplicate subsystem id was accepted");
        }
        log.clear();
        render::Result<> result = host.initialize(context.device, 3, log);
        if (!result) {
            return RHITestResult::fail(log);
        }
        result = host.activate("test.consumer", log);
        if (!result || events != std::vector<std::string>{"init:test.base", "init:test.consumer"}) {
            return RHITestResult::fail("dependency initialization order is incorrect: " + log);
        }
        result = host.activate("test.consumer", log);
        if (!result || events.size() != 2u) {
            return RHITestResult::fail("active subsystem was not kept warm");
        }

        if (!host.registerSubsystem<ConfigurableRenderSubsystemProbe>(log) ||
            !host.configure<ConfigurableRenderSubsystemProbe>({.value = 42}, log) ||
            !host.activate(ConfigurableRenderSubsystemProbe::kSubsystemId, log)) {
            return RHITestResult::fail("subsystem configuration failed: " + log);
        }
        const ConfigurableRenderSubsystemProbe* configured =
            host.get<ConfigurableRenderSubsystemProbe>();
        if (configured == nullptr || configured->observedValue != 42 ||
            host.configure<ConfigurableRenderSubsystemProbe>({.value = 7}, log)) {
            return RHITestResult::fail("subsystem configuration was not applied before activation");
        }

        render::RenderWorld world;
        host.setWorld(&world);
        render::EnvironmentSettings environment;
        environment.intensity = 2.0f;
        world.setEnvironment(environment);

        std::unique_ptr<render::CommandPool> pool;
        std::unique_ptr<render::CommandBuffer> commands;
        if (!context.device.createCommandPool(context.graphicsQueue).transform([&](auto value) { pool = std::move(value); }) ||
            !pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); }) || !commands->begin()) {
            return RHITestResult::fail("subsystem profiling command setup failed");
        }
        render::CPUProfileRecorder profile;
        result = host.beginFrame(7, 1, nullptr, log, nullptr, &profile);
        if (!result ||
            !render::hasRenderChange(host.lastChanges(), render::RenderChangeBits::Lighting) ||
            !render::hasRenderChange(
                host.lastChanges(),
                render::RenderChangeBits::InvalidateTemporalHistory)) {
            return RHITestResult::fail("world change bits were not aggregated");
        }
        const render::RenderSubsystemId required[] = {"test.consumer"};
        if (!host.recordPreGraph(*commands, nullptr, required, log, &profile) ||
            !host.recordPostGraph(*commands, nullptr, required, log, &profile) || !commands->end()) {
            return RHITestResult::fail("subsystem graph hooks failed: " + log);
        }
        host.endFrame(&profile);

        size_t next = 0;
        const auto checkPhase = [&](std::string_view name, std::initializer_list<std::string_view> hooks) {
            if (next + hooks.size() >= profile.sections.size()) { return false; }
            const size_t parent = next++;
            const auto& phase = profile.sections[parent];
            if (phase.name != name || phase.parent != UINT32_MAX || !phase.cpuOnly || !phase.cpuInterval ||
                phase.cpuInterval->end < phase.cpuInterval->begin) {
                return false;
            }
            for (const auto hook : hooks) {
                const auto& sample = profile.sections[next++];
                if (sample.name != hook || sample.parent != parent || !sample.cpuOnly || !sample.cpuInterval ||
                    sample.cpuInterval->begin < phase.cpuInterval->begin || sample.cpuInterval->end > phase.cpuInterval->end ||
                    sample.cpuInterval->end < sample.cpuInterval->begin) {
                    return false;
                }
            }
            return true;
        };
        if (!checkPhase("Subsystems / Begin frame", {"test.base", "test.consumer", ConfigurableRenderSubsystemProbe::kSubsystemId}) ||
            !checkPhase("Subsystems / Pre-graph", {"test.base", "test.consumer"}) ||
            !checkPhase("Subsystems / Post-graph", {"test.consumer", "test.base"}) ||
            !checkPhase("Subsystems / End frame", {ConfigurableRenderSubsystemProbe::kSubsystemId, "test.consumer", "test.base"}) ||
            next != profile.sections.size()) {
            return RHITestResult::fail("subsystem phase intervals did not preserve hook order and nesting");
        }

        result = host.beginFrame(8, 2, nullptr, log);
        if (!result || host.lastChanges() != render::RenderChangeBits::None) {
            return RHITestResult::fail("world change bits were not consumed exactly once");
        }
        host.endFrame();
        host.shutdown();
        const std::vector<std::string> expectedTail{
            "shutdown:test.consumer",
            "shutdown:test.base",
        };
        if (events.size() < expectedTail.size() ||
            !std::equal(expectedTail.begin(), expectedTail.end(), events.end() - expectedTail.size())) {
            return RHITestResult::fail("subsystems did not shut down in reverse dependency order");
        }

        render::RenderSubsystemHost missingHost;
        if (!registerProbe(missingHost, "test.missing-user", {"test.not-registered"}, events, log)) {
            return RHITestResult::fail(log);
        }
        result = missingHost.initialize(context.device, 1, log);
        if (!result) {
            return RHITestResult::fail(log);
        }
        result = missingHost.activate("test.missing-user", log);
        if (result || log.find("test.not-registered") == std::string::npos) {
            return RHITestResult::fail("missing dependency did not produce a named error");
        }

        render::RenderSubsystemHost cycleHost;
        log.clear();
        registerProbe(cycleHost, "test.cycle-a", {"test.cycle-b"}, events, log);
        registerProbe(cycleHost, "test.cycle-b", {"test.cycle-a"}, events, log);
        result = cycleHost.initialize(context.device, 1, log);
        if (!result) {
            return RHITestResult::fail(log);
        }
        result = cycleHost.activate("test.cycle-a", log);
        if (result || log.find("cycle") == std::string::npos) {
            return RHITestResult::fail("dependency cycle was not detected");
        }

        render::RenderSubsystemHost failingHost;
        log.clear();
        registerProbe(failingHost, "test.failing", {}, events, log, true);
        result = failingHost.initialize(context.device, 1, log);
        if (!result || !failingHost.activate("test.failing", log)) {
            return RHITestResult::fail(log);
        }
        profile.reset();
        next = 0;
        result = failingHost.beginFrame(0, 0, nullptr, log, nullptr, &profile);
        if (result || log.find("test.failing") == std::string::npos) {
            return RHITestResult::fail("hook error did not propagate with subsystem id");
        }
        if (!checkPhase("Subsystems / Begin frame", {"test.failing"}) ||
            !checkPhase("Subsystems / End frame", {"test.failing"}) || next != profile.sections.size() ||
            profile.sections[0].cpuInterval->end > profile.sections[2].cpuInterval->begin) {
            return RHITestResult::fail("failed beginFrame did not close and time its cleanup as a separate phase");
        }
        return RHITestResult::pass();
    }
};

class StreamSceneOpenRoutingTest final : public RHITest {
public:
    StreamSceneOpenRoutingTest() { name = "stream_scene_open_routing"; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        const auto directory = std::filesystem::absolute(context.outputDirectory / "stream-open-routing");
        std::filesystem::create_directories(directory);
        const auto first = directory / "first.gltf";
        const auto second = directory / "second.gltf";
        std::ofstream(first) << "{}";
        std::ofstream(second) << "{}";
        RenderGraph graph;
        const auto id = graph.addNode("VisibilityBufferPass", "VBuffer", {
            {"path", "first.gltf"}, {"streamAssetPath", "custom.meshstream.bin"},
            {"sceneBinding", "asset"}})->id;
        const auto same = editor::streamSceneLoadOptions(graph, first, directory);
        const auto switched = editor::streamSceneLoadOptions(graph, second, directory);
        if (same.streamAssetPath != directory / "custom.meshstream.bin" ||
            switched.streamAssetPath != scene::meshletStreamAssetPathFor(second) ||
            !graph.findNode(id)->runtimeProperties.empty()) {
            return RHITestResult::fail("Stream open planning reused another scene's cache or mutated the live graph");
        }
        if (!editor::applyStreamSceneOpen(graph, second, switched.streamAssetPath)) {
            return RHITestResult::fail("Stream scene switch was not committed");
        }
        const auto& properties = graph.findNode(id)->runtimeProperties;
        if (properties.at("path") != second.generic_string() || properties.at("sceneBinding") != "world" ||
            properties.at("streamAssetPath") != switched.streamAssetPath.generic_string() ||
            editor::streamSceneLoadOptions(graph, second, directory).streamAssetPath != switched.streamAssetPath) {
            return RHITestResult::fail("Source, world binding and cache did not switch together");
        }
        for (const auto* pass : {"VisibilityBufferPass", "ScenePathTracePass", "SceneAccelerationStructurePass"}) {
            RenderGraph unified;
            unified.addNode(pass, "Scene", {});
            if (editor::streamSceneLoadOptions(unified, second, directory).streamAssetPath !=
                scene::meshletStreamAssetPathFor(second)) {
                return RHITestResult::fail("Scene producer did not select the unified streaming cache");
            }
        }
        return RHITestResult::pass();
    }
};
METALLIC_REGISTER_RHI_TEST(StreamSceneOpenRoutingTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphVisibilityBufferPassSmokeTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphGPUDrivenStreamAssetPassSmokeTest);
template<int Mode>
class ComposedStreamRasterVariantTest final : public RenderGraphGPUDrivenComposedStreamRenderTest {
public:
    ComposedStreamRasterVariantTest() : RenderGraphGPUDrivenComposedStreamRenderTest(Mode) {}
};
using MixedProducerPreparedTest = ComposedStreamRasterVariantTest<0>;
using MixedProducerLegacyTest = ComposedStreamRasterVariantTest<1>;
using MixedProducerPlaneTest = ComposedStreamRasterVariantTest<2>;
using MixedProducerCooperativeTest = ComposedStreamRasterVariantTest<3>;
using MixedProducerWorkBinsTest = ComposedStreamRasterVariantTest<4>;
METALLIC_REGISTER_RHI_TEST(MixedProducerPreparedTest);
METALLIC_REGISTER_RHI_TEST(MixedProducerLegacyTest);
METALLIC_REGISTER_RHI_TEST(MixedProducerPlaneTest);
METALLIC_REGISTER_RHI_TEST(MixedProducerCooperativeTest);
METALLIC_REGISTER_RHI_TEST(MixedProducerWorkBinsTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphGPUDrivenComposedStreamRenderTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphVisibilityBufferPassRenderTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphGPUDrivenAlphaMaskRenderTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphGPUDrivenSponzaVisibilityRenderTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphStreamedAsyncAccelerationStructureTest);
METALLIC_REGISTER_RHI_TEST(ImportancePdfSizeTest);
METALLIC_REGISTER_RHI_TEST(ReGIRGridLayoutTest);
METALLIC_REGISTER_RHI_TEST(EnvironmentSubsystemAsyncSnapshotTest);

class RenderGraphVisibilityHZBSecondFrameAliasingTest final : public RHITest {
public:
    RenderGraphVisibilityHZBSecondFrameAliasingTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_visibility_hzb_second_frame_aliasing";
    }

    RHITestResult run(RHITestContext& context) override
    {
        constexpr uint32_t kWidth = 192;
        constexpr uint32_t kHeight = 192;
        constexpr uint64_t kReadbackBytes = uint64_t(kWidth) * kHeight * 4ull;

        const auto makeVisibilityProps = []() -> render::RenderGraphProperties {
            return render::RenderGraphProperties{
                {"path", "Asset/StandfordBunny/scene.gltf"},
                {"mode", "meshlet"},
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
        };

        // 1. Direct RenderGraphPreviewRenderer second-frame HZB check.
        {
            render::RenderGraphPreviewRenderer preview;
            render::Result<> result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, false);
            if (!result) {
                if (render::hasError(result, render::Error::Unsupported)) {
                    return RHITestResult::skip("RenderGraphPreviewRenderer is unsupported");
                }
                return RHITestResult::fail(std::string("initializeSharedPreview returned ") + toString(result));
            }
            render::RenderGraph graph;
            graph.setName("VisibilityHZBPreview");
            graph.addNode("VisibilityBufferPass", "GPUDriven", makeVisibilityProps());
            graph.markOutput("GPUDriven.color");
            for (uint32_t frame = 0; frame < 2u; ++frame) {
                result = preview.render(graph, kWidth, kHeight);
                if (!result) {
                    if (render::hasError(result, render::Error::Unsupported)) {
                        return RHITestResult::skip("VisibilityBufferPass is unsupported: " + preview.lastLog());
                    }
                    return RHITestResult::fail(
                        "Preview frame " + std::to_string(frame) + " returned " + toString(result) + ": " + preview.lastLog());
                }
            }
            if (countVisiblePixels(preview.pixels()) < 512u) {
                return RHITestResult::fail("VisibilityBufferPass preview second-frame HZB produced too few visible pixels");
            }
        }

        // 2. Explicit aliasing OFF vs ON comparison across frame 0, frame 1 (HZB active), and frame 2 (camera motion).
        bench::TestDevice device;
        render::DeviceDesc deviceDesc = render::RenderGraphPreviewRenderer::defaultDeviceDesc(context.enableValidation);
        deviceDesc.applicationName = "Metallic Visibility HZB Aliasing Test";
        deviceDesc.enableAsyncCompute = true;
        render::Result<> result = bench::createTestDevice(context, deviceDesc)
            .transform([&](auto value) { device = std::move(value); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        if (!device->capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("DeviceCapabilities::bindlessDescriptorHeap is false");
        }
        render::Queue* graphicsQueue = device->getQueue(render::QueueType::Graphics);
        render::Queue* computeQueue = device->getQueue(render::QueueType::Compute);
        if (!graphicsQueue) {
            return RHITestResult::fail("Graphics queue unavailable");
        }

        std::unique_ptr<render::Buffer> readbackBuffer;
        result = device->createBuffer(render::BufferDesc{
                .size = kReadbackBytes,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            }).transform([&](auto value) { readbackBuffer = std::move(value); });
        if (!result) { return RHITestResult::fail("createBuffer(readback) failed"); }

        std::unique_ptr<render::CommandPool> pool;
        result = device->createCommandPool(*graphicsQueue)
            .transform([&](auto value) { pool = std::move(value); });
        if (!result) { return RHITestResult::fail("createCommandPool failed"); }

        std::unique_ptr<render::CommandBuffer> cmd;
        result = pool->createCommandBuffer().transform([&](auto value) { cmd = std::move(value); });
        if (!result) { return RHITestResult::fail("createCommandBuffer failed"); }

        render::QueueSubmissionTracker tracker;
        result = tracker.initialize(*device, *graphicsQueue);
        if (!result) { return RHITestResult::fail("QueueSubmissionTracker::initialize failed"); }

        std::array<std::vector<uint32_t>, 3> baselineFrames;
        std::array<std::vector<uint32_t>, 3> aliasedFrames;

        for (bool enableAliasing : {false, true}) {
            render::RenderGraph graph;
            graph.setName(enableAliasing ? "VisibilityHZBAliasingOn" : "VisibilityHZBAliasingOff");
            graph.addNode("VisibilityBufferPass", "GPUDriven", makeVisibilityProps());
            graph.addNode("CopyColorPass", "Copy1");
            graph.addNode("CopyColorPass", "Copy2");
            graph.addNode("CopyColorPass", "Copy3");
            graph.addNode("CopyColorPass", "Copy4");
            graph.addEdge("GPUDriven.color", "Copy1.source");
            graph.addEdge("Copy1.color", "Copy2.source");
            graph.addEdge("Copy2.color", "Copy3.source");
            graph.addEdge("Copy3.color", "Copy4.source");
            graph.markOutput("Copy4.color");

            render::HistoryResourceManager history;
            result = history.initialize(*device);
            if (!result) { return RHITestResult::fail("HistoryResourceManager::initialize failed"); }

            render::RenderGraphExecutor executor;
            render::RenderGraphCompileOptions options{
                .extraOutputs = {"Copy4.color"},
                .enablePreviewOutputAccess = true,
                .enableTextureAliasing = enableAliasing,
                .enableBufferAliasing = enableAliasing,
            };
            std::string log;
            result = executor.compile(*device, graph, kWidth, kHeight, options, log);
            if (!result) {
                if (render::hasError(result, render::Error::Unsupported)) {
                    return RHITestResult::skip(log);
                }
                return RHITestResult::fail(std::string("compile(aliasing=") + (enableAliasing ? "on" : "off") + ") failed: " + log);
            }
            const auto& mem = executor.textureMemoryStats();
            if (mem.aliasingEnabled != enableAliasing || !mem.complete) {
                return RHITestResult::fail("textureMemoryStats mismatch for VisibilityBufferPass aliasing graph");
            }
            if (enableAliasing && mem.aliasedTextureCount == 0u) {
                return RHITestResult::fail("expected transient CopyColorPass textures to alias when enableTextureAliasing=true");
            }

            auto& targetFrames = enableAliasing ? aliasedFrames : baselineFrames;
            for (uint32_t frame = 0; frame < 3u; ++frame) {
                if (frame == 2u) {
                    render::RenderGraphNode* node = graph.findNode("GPUDriven");
                    if (!node || !graph.setNodeRuntimeProperty(node->id, "camera.fovDegrees", 20.0f)) {
                        return RHITestResult::fail("failed to update camera.fovDegrees for frame 2");
                    }
                    executor.syncRuntimeProperties(graph);
                }
                result = executor.execute(render::RenderGraphSubmitDesc{
                    .graphicsQueue = graphicsQueue,
                    .computeQueue = computeQueue,
                    .historyResources = &history,
                });
                if (!result) {
                    return RHITestResult::fail(
                        std::string("execute(aliasing=") + (enableAliasing ? "on" : "off") +
                        ", frame=" + std::to_string(frame) + ") returned " + toString(result));
                }
                result = executor.waitForSubmittedWork(5'000'000'000ull);
                if (!result) { return RHITestResult::fail("waitForSubmittedWork failed"); }

                render::RenderGraphResource* output = executor.outputResource("Copy4.color");
                if (!output || !output->texture) {
                    return RHITestResult::fail("Copy4.color output missing");
                }
                render::RenderFrameContext copyFrame(frame);
                result = copyFrame.begin(frame);
                if (!result) { return RHITestResult::fail("copyFrame.begin failed"); }
                result = pool->reset();
                if (!result) { return RHITestResult::fail("pool->reset failed"); }
                result = cmd->begin(copyFrame.submissionContext());
                if (!result) { return RHITestResult::fail("cmd->begin failed"); }
                result = executor.transitionOutput(*cmd, "Copy4.color", render::ResourceState::TransferSource);
                if (!result) { return RHITestResult::fail("transitionOutput failed"); }
                auto slice = readbackBuffer->slice({0, kReadbackBytes});
                if (!slice) { return RHITestResult::fail("readbackBuffer->slice failed"); }
                result = cmd->copyTextureToBuffer(render::BufferTextureRegion{
                    .texture = output->texture,
                    .buffer = *slice,
                    .width = kWidth,
                    .height = kHeight,
                    .depth = 1,
                    .mipLevel = 0,
                    .baseLayer = 0,
                });
                if (!result) { return RHITestResult::fail("copyTextureToBuffer failed"); }
                result = cmd->end();
                if (!result) { return RHITestResult::fail("cmd->end failed"); }
                render::CommandBuffer* raw = cmd.get();
                result = tracker.submit(render::QueueSubmitDesc{.commandBuffers = {&raw, 1}}, copyFrame);
                if (!result) { return RHITestResult::fail("readback submit failed"); }
                result = copyFrame.wait(5'000'000'000ull);
                if (!result) { return RHITestResult::fail("readback wait failed"); }

                readbackBuffer->invalidate();
                const void* mapped = readbackBuffer->map();
                if (!mapped) { return RHITestResult::fail("readbackBuffer->map failed"); }
                targetFrames[frame].resize(size_t(kWidth) * kHeight);
                std::memcpy(targetFrames[frame].data(), mapped, kReadbackBytes);
                readbackBuffer->unmap();

                const uint32_t visible = countVisiblePixels(targetFrames[frame]);
                if (visible < 512u) {
                    return RHITestResult::fail(
                        std::string("too few visible pixels (") + std::to_string(visible) +
                        ") for aliasing=" + (enableAliasing ? "on" : "off") + " frame=" + std::to_string(frame));
                }
            }
            if (targetFrames[0] != targetFrames[1]) {
                return RHITestResult::fail(
                    std::string("stationary second-frame HZB diverged from frame 0 with aliasing=") +
                    (enableAliasing ? "on" : "off"));
            }
            (void)device->waitIdle();
        }

        for (uint32_t frame = 0; frame < 3u; ++frame) {
            if (baselineFrames[frame] != aliasedFrames[frame]) {
                return RHITestResult::fail("aliasing OFF vs ON pixels differed at frame " + std::to_string(frame));
            }
        }
        return RHITestResult::pass("VisibilityBufferPass second-frame HZB succeeds and matches pixel-for-pixel with aliasing OFF and ON");
    }
};

METALLIC_REGISTER_RHI_TEST(RenderGraphVisibilityHZBSecondFrameAliasingTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphMissingSubsystemDiagnosticTest);
METALLIC_REGISTER_RHI_TEST(RenderSubsystemHostLifecycleTest);

} // namespace
} // namespace metallic::tests::rg_stream_render_tests
