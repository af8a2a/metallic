#include "RHITest.h"
#include "harness/Fixtures.h"

#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/ShaderRegistry.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace metallic::tests {
namespace {

constexpr uint32_t kWidth = 128;
constexpr uint32_t kHeight = 96;
constexpr const char* kTriangleShaderSearchPath = PROJECT_SOURCE_DIR "/Shaders";
constexpr const char* kTriangleShaderModuleName = "Features/Samples/Triangle";
constexpr const char* kTriangleVertexEntryPoint = "triangleVertexMain";
constexpr const char* kTriangleFragmentEntryPoint = "triangleFragmentMain";
constexpr const char* kReversedDepthNearVertexEntryPoint = "reversedDepthNearVertexMain";
constexpr const char* kReversedDepthFarVertexEntryPoint = "reversedDepthFarVertexMain";
constexpr const char* kSolidGreenFragmentEntryPoint = "solidGreenFragmentMain";
constexpr const char* kSolidRedFragmentEntryPoint = "solidRedFragmentMain";
constexpr const char* kMaterialShaderModuleName = "Features/Samples/MaterialShaderObject";
constexpr const char* kMaterialVertexEntryPoint = "materialShaderObjectVertexMain";
constexpr const char* kMaterialFragmentEntryPoint = "materialShaderObjectFragmentMain";
constexpr const char* kMaterialAlternateFragmentEntryPoint = "materialShaderObjectAlternateFragmentMain";

struct MaterialGPUParams {
    float eye[4] = {};
    float center[4] = {};
    float upProjection[4] = {};
    float viewport[4] = {};
    float clipOrtho[4] = {};
};

struct MaterialUserPush {
    uint32_t positionBuffer = 0;
    uint32_t materialIndexBuffer = 0;
    uint32_t materialBuffer = 0;
    uint32_t paramsBuffer = 0;
    uint32_t vertexOffset = 0;
    uint32_t materialVariant = 0;
    uint32_t padding0 = 0;
    uint32_t padding1 = 0;
};

RHITestResult createTriangleShaderModule(
    render::Device& device,
    const char* entryPointName,
    std::unique_ptr<render::ShaderModule>& outShaderModule)
{
    render::ShaderCompileResult compileResult;
    render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
            .moduleName = kTriangleShaderModuleName,
            .entryPointName = entryPointName,
            .searchPath = kTriangleShaderSearchPath,
        }, compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
    if (!result) {
        std::string message = std::string("compileSlangShaderToSpirv(") + entryPointName + ") returned " + toString(result);
        if (!compileResult.diagnostics.empty()) {
            message += ": ";
            message += compileResult.diagnostics;
        }
        return RHITestResult::fail(std::move(message));
    }

    result = device.createShaderModule(render::ShaderModuleDesc{
        .spirv = compileResult.spirv,
    }).transform([&](auto rhiValue) { outShaderModule = std::move(rhiValue); });
    if (!result || outShaderModule == nullptr) {
        return RHITestResult::fail(std::string("createShaderModule returned ") + toString(result));
    }

    return RHITestResult::pass();
}

RHITestResult compileMaterialShader(
    const char* entryPointName,
    render::ShaderCompileResult& outCompileResult)
{
    render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
            .moduleName = kMaterialShaderModuleName,
            .entryPointName = entryPointName,
            .searchPath = kTriangleShaderSearchPath,
        }, outCompileResult.diagnostics).transform([&](auto value) { outCompileResult = std::move(value); });
    if (!result) {
        std::string message = std::string("compileSlangShaderToSpirv(") + entryPointName + ") returned ";
        message += toString(result);
        if (!outCompileResult.diagnostics.empty()) {
            message += ": ";
            message += outCompileResult.diagnostics;
        }
        return RHITestResult::fail(std::move(message));
    }
    return RHITestResult::pass();
}

RHITestResult createUploadStorageBuffer(
    render::Device& device,
    const void* data,
    uint64_t byteSize,
    const char* label,
    std::unique_ptr<render::Buffer>& outBuffer)
{
    render::Result<> result = device.createBuffer(render::BufferDesc{
            .size = byteSize,
            .usage = render::BufferUsageBits::Storage,
            .memoryLocation = render::MemoryLocation::HostUpload,
        }).transform([&](auto rhiValue) { outBuffer = std::move(rhiValue); });
    if (!result || outBuffer == nullptr) {
        return RHITestResult::fail(std::string("createBuffer(") + label + ") returned " + toString(result));
    }

    void* mapped = outBuffer->map();
    if (mapped == nullptr) {
        return RHITestResult::fail(std::string("map(") + label + ") returned null");
    }
    std::memcpy(mapped, data, static_cast<size_t>(byteSize));
    outBuffer->flush({0, byteSize});
    outBuffer->unmap();
    return RHITestResult::pass();
}

class OffscreenTriangleTest : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"graphics.pipeline.triangle.readback"}, bench::Layer::RHI, "core", "core", {"readback.bin"});
    }

    OffscreenTriangleTest()
    {
        type = RHITestType::Rendering;
        name = "offscreen_triangle_readback";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::unique_ptr<render::ShaderModule> vertexShader;
        RHITestResult testResult = createTriangleShaderModule(
            context.device,
            kTriangleVertexEntryPoint,
            vertexShader);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::ShaderModule> fragmentShader;
        testResult = createTriangleShaderModule(
            context.device,
            kTriangleFragmentEntryPoint,
            fragmentShader);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::GraphicsPipeline> pipeline;
        render::Result<> result = context.device.createGraphicsPipeline(render::GraphicsPipelineDesc{
            .vertexShader = {vertexShader.get()},
            .fragmentShader = {fragmentShader.get()},
            .colorFormats = {render::Format::RGBA8Unorm}, .colorAttachmentCount = 1,
            .topology = render::PrimitiveTopology::TriangleList,
        }).transform([&](auto rhiValue) { pipeline = std::move(rhiValue); });
        if (!result || pipeline == nullptr) {
            return RHITestResult::fail(std::string("createGraphicsPipeline returned ") + toString(result));
        }

        std::unique_ptr<render::Texture> colorTexture;
        result = context.device.createTexture(render::TextureDesc{
                .type = render::TextureType::Texture2D,
                .usage = render::TextureUsageBits::ColorAttachment | render::TextureUsageBits::TransferSource,
                .format = render::Format::RGBA8Unorm,
                .width = kWidth,
                .height = kHeight,
                .depth = 1,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = render::MemoryLocation::Device,
            }).transform([&](auto rhiValue) { colorTexture = std::move(rhiValue); });
        if (!result || colorTexture == nullptr) {
            return RHITestResult::fail(std::string("createTexture returned ") + toString(result));
        }

        std::unique_ptr<render::TextureView> colorTextureView;
        result = context.device.createTextureView(*colorTexture,
            render::TextureViewDesc{
                .format = render::Format::RGBA8Unorm,
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            }).transform([&](auto rhiValue) { colorTextureView = std::move(rhiValue); });
        if (!result || colorTextureView == nullptr) {
            return RHITestResult::fail(std::string("createTextureView returned ") + toString(result));
        }

        std::unique_ptr<render::Buffer> readbackBuffer;
        result = context.device.createBuffer(render::BufferDesc{
                .size = static_cast<uint64_t>(kWidth) * static_cast<uint64_t>(kHeight) * 4ull,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            }).transform([&](auto rhiValue) { readbackBuffer = std::move(rhiValue); });
        if (!result || readbackBuffer == nullptr) {
            return RHITestResult::fail(std::string("createBuffer(readback) returned ") + toString(result));
        }

        std::unique_ptr<render::CommandPool> commandPool;
        result = context.device.createCommandPool(context.graphicsQueue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
        if (!result || commandPool == nullptr) {
            return RHITestResult::fail(std::string("createCommandPool returned ") + toString(result));
        }

        std::unique_ptr<render::CommandBuffer> commandBuffer;
        result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { commandBuffer = std::move(rhiValue); });
        if (!result || commandBuffer == nullptr) {
            return RHITestResult::fail(std::string("createCommandBuffer returned ") + toString(result));
        }

        result = commandBuffer->begin();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::begin returned ") + toString(result));
        }

        render::TextureBarrierDesc toColor{
            .texture = colorTexture.get(),
            .oldLayout = render::TextureLayout::Undefined,
            .newLayout = render::TextureLayout::ColorAttachment,
            .before = {},
            .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
        };
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{.textures = {&toColor, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }

        const render::Rect renderArea{
            .x = 0,
            .y = 0,
            .width = kWidth,
            .height = kHeight,
        };
        render::RenderingAttachmentDesc colorAttachment{
            .view = colorTextureView.get(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{0.04f, 0.06f, 0.09f, 1.0f},
        };
        if (auto commandResult = commandBuffer->beginRendering(
            render::RenderingDesc{
                .renderArea = renderArea,
                .colorAttachments = {&colorAttachment, 1},
            }); !commandResult) { return RHITestResult::fail(std::string("beginRendering failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->setViewport(
            render::Viewport{
                .x = 0.0f,
                .y = 0.0f,
                .width = static_cast<float>(kWidth),
                .height = static_cast<float>(kHeight),
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
            }); !commandResult) { return RHITestResult::fail(std::string("setViewport failed: ") + render::resultToString(commandResult)); }
        commandBuffer->setScissor(renderArea);
        if (auto commandResult = commandBuffer->bindExecution((pipeline)->execution()); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->draw(3); !commandResult) { return RHITestResult::fail(std::string("draw failed: ") + render::resultToString(commandResult)); }
        commandBuffer->endRendering();

        render::TextureBarrierDesc toTransfer{
            .texture = colorTexture.get(),
            .oldLayout = render::TextureLayout::ColorAttachment,
            .newLayout = render::TextureLayout::TransferSource,
            .before = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
        };
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{.textures = {&toTransfer, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = (readbackBuffer.get())->slice().and_then([&](const auto& bufferSlice) { return commandBuffer->copyTextureToBuffer(render::BufferTextureRegion{
                .texture = colorTexture.get(),
                .buffer = bufferSlice,
                .width = kWidth,
                .height = kHeight,
                .depth = 1,
                .mipLevel = 0,
                .baseLayer = 0,
            }); }); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }

        result = commandBuffer->end();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::end returned ") + toString(result));
        }

        std::unique_ptr<render::Fence> fence;
        result = context.device.createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
        if (!result || fence == nullptr) {
            return RHITestResult::fail(std::string("createFence returned ") + toString(result));
        }

        render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
        result = context.graphicsQueue.submit(
            render::QueueSubmitDesc{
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

        readbackBuffer->invalidate();
        const void* mapped = readbackBuffer->map();
        if (mapped == nullptr) {
            return RHITestResult::fail("readback buffer did not map");
        }

        std::vector<uint8_t> pixels(static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight) * 4u);
        std::memcpy(pixels.data(), mapped, pixels.size());
        bench::readbackEvidence(context, "readback.bin", std::span<const uint8_t>(pixels));
        readbackBuffer->unmap();

        std::string outputMessage;
        const std::filesystem::path outputPath = context.outputDirectory / "offscreen_triangle_readback.png";
        if (!saveRgba8Png(outputPath, pixels.data(), kWidth, kHeight, outputMessage)) {
            return RHITestResult::fail(outputMessage);
        }

        const auto* bytes = pixels.data();
        uint32_t brightPixelCount = 0;
        for (uint32_t index = 0; index < kWidth * kHeight; ++index) {
            const uint8_t r = bytes[index * 4 + 0];
            const uint8_t g = bytes[index * 4 + 1];
            const uint8_t b = bytes[index * 4 + 2];
            if (r > 120 || g > 120 || b > 120) {
                ++brightPixelCount;
            }
        }

        if (brightPixelCount < 128) {
            return RHITestResult::fail(
                std::string("triangle readback found too few bright pixels: ") +
                std::to_string(brightPixelCount));
        }

        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};

class ReversedZDepthRenderingTest : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"graphics.depth.readback"}, bench::Layer::RHI, "core", "core", {"readback.bin"});
    }

    ReversedZDepthRenderingTest()
    {
        type = RHITestType::Rendering;
        name = "reversed_z_depth_readback";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::unique_ptr<render::ShaderModule> nearVertexShader;
        RHITestResult testResult = createTriangleShaderModule(
            context.device,
            kReversedDepthNearVertexEntryPoint,
            nearVertexShader);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::ShaderModule> farVertexShader;
        testResult = createTriangleShaderModule(
            context.device,
            kReversedDepthFarVertexEntryPoint,
            farVertexShader);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::ShaderModule> greenFragmentShader;
        testResult = createTriangleShaderModule(
            context.device,
            kSolidGreenFragmentEntryPoint,
            greenFragmentShader);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::ShaderModule> redFragmentShader;
        testResult = createTriangleShaderModule(
            context.device,
            kSolidRedFragmentEntryPoint,
            redFragmentShader);
        if (!testResult.passed) {
            return testResult;
        }

        auto createDepthPipeline =
            [&](render::ShaderModule& vertexShader,
                render::ShaderModule& fragmentShader,
                std::unique_ptr<render::GraphicsPipeline>& outPipeline) -> RHITestResult {
            render::Result<> result = context.device.createGraphicsPipeline(render::GraphicsPipelineDesc{
                .vertexShader = {&vertexShader},
                .fragmentShader = {&fragmentShader},
                .colorFormats = {render::Format::RGBA8Unorm}, .colorAttachmentCount = 1,
                .depthStencilFormat = render::Format::D32Sfloat,
                .topology = render::PrimitiveTopology::TriangleList,
                .depthStencil = render::DepthStencilState{
                        .depthTestEnable = true,
                        .depthWriteEnable = true,
                        .depthCompareOp = render::CompareOp::GreaterEqual,
                    },
            }).transform([&](auto rhiValue) { outPipeline = std::move(rhiValue); });
            if (!result || outPipeline == nullptr) {
                return RHITestResult::fail(std::string("createGraphicsPipeline(depth) returned ") + toString(result));
            }
            return RHITestResult::pass();
        };

        std::unique_ptr<render::GraphicsPipeline> nearGreenPipeline;
        testResult = createDepthPipeline(*nearVertexShader, *greenFragmentShader, nearGreenPipeline);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::GraphicsPipeline> farRedPipeline;
        testResult = createDepthPipeline(*farVertexShader, *redFragmentShader, farRedPipeline);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::Texture> colorTexture;
        render::Result<> result = context.device.createTexture(render::TextureDesc{
                .type = render::TextureType::Texture2D,
                .usage = render::TextureUsageBits::ColorAttachment | render::TextureUsageBits::TransferSource,
                .format = render::Format::RGBA8Unorm,
                .width = kWidth,
                .height = kHeight,
                .depth = 1,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = render::MemoryLocation::Device,
            }).transform([&](auto rhiValue) { colorTexture = std::move(rhiValue); });
        if (!result || colorTexture == nullptr) {
            return RHITestResult::fail(std::string("createTexture(color) returned ") + toString(result));
        }

        std::unique_ptr<render::TextureView> colorTextureView;
        result = context.device.createTextureView(*colorTexture,
            render::TextureViewDesc{
                .format = render::Format::RGBA8Unorm,
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            }).transform([&](auto rhiValue) { colorTextureView = std::move(rhiValue); });
        if (!result || colorTextureView == nullptr) {
            return RHITestResult::fail(std::string("createTextureView(color) returned ") + toString(result));
        }

        std::unique_ptr<render::Texture> depthTexture;
        result = context.device.createTexture(render::TextureDesc{
                .type = render::TextureType::Texture2D,
                .usage = render::TextureUsageBits::DepthStencilAttachment,
                .format = render::Format::D32Sfloat,
                .width = kWidth,
                .height = kHeight,
                .depth = 1,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = render::MemoryLocation::Device,
            }).transform([&](auto rhiValue) { depthTexture = std::move(rhiValue); });
        if (!result || depthTexture == nullptr) {
            return RHITestResult::fail(std::string("createTexture(depth) returned ") + toString(result));
        }

        std::unique_ptr<render::TextureView> depthTextureView;
        result = context.device.createTextureView(*depthTexture,
            render::TextureViewDesc{
                .format = render::Format::D32Sfloat,
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            }).transform([&](auto rhiValue) { depthTextureView = std::move(rhiValue); });
        if (!result || depthTextureView == nullptr) {
            return RHITestResult::fail(std::string("createTextureView(depth) returned ") + toString(result));
        }

        std::unique_ptr<render::Buffer> readbackBuffer;
        result = context.device.createBuffer(render::BufferDesc{
                .size = static_cast<uint64_t>(kWidth) * static_cast<uint64_t>(kHeight) * 4ull,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            }).transform([&](auto rhiValue) { readbackBuffer = std::move(rhiValue); });
        if (!result || readbackBuffer == nullptr) {
            return RHITestResult::fail(std::string("createBuffer(readback) returned ") + toString(result));
        }

        std::unique_ptr<render::CommandPool> commandPool;
        result = context.device.createCommandPool(context.graphicsQueue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
        if (!result || commandPool == nullptr) {
            return RHITestResult::fail(std::string("createCommandPool returned ") + toString(result));
        }

        std::unique_ptr<render::CommandBuffer> commandBuffer;
        result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { commandBuffer = std::move(rhiValue); });
        if (!result || commandBuffer == nullptr) {
            return RHITestResult::fail(std::string("createCommandBuffer returned ") + toString(result));
        }

        result = commandBuffer->begin();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::begin returned ") + toString(result));
        }

        render::TextureBarrierDesc renderBarriers[] = {
            render::TextureBarrierDesc{
                .texture = colorTexture.get(),
                .oldLayout = render::TextureLayout::Undefined,
                .newLayout = render::TextureLayout::ColorAttachment,
                .before = {},
                .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            },
            render::TextureBarrierDesc{
                .texture = depthTexture.get(),
                .oldLayout = render::TextureLayout::Undefined,
                .newLayout = render::TextureLayout::DepthStencilAttachment,
                .before = {},
                .after = {render::PipelineStageBits::DepthStencil, render::AccessBits::DepthStencilRead | render::AccessBits::DepthStencilWrite},
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            },
        };
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{
            .textures = {renderBarriers, 2},
        }); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }

        const render::Rect renderArea{
            .x = 0,
            .y = 0,
            .width = kWidth,
            .height = kHeight,
        };
        render::RenderingAttachmentDesc colorAttachment{
            .view = colorTextureView.get(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{0.0f, 0.0f, 0.0f, 1.0f},
        };
        render::RenderingAttachmentDesc depthAttachment{
            .view = depthTextureView.get(),
            .layout = render::TextureLayout::DepthStencilAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearDepth = 0.0f,
        };
        if (auto commandResult = commandBuffer->beginRendering(
            render::RenderingDesc{
                .renderArea = renderArea,
                .colorAttachments = {&colorAttachment, 1},
                .depthStencilAttachment = &depthAttachment,
            }); !commandResult) { return RHITestResult::fail(std::string("beginRendering failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->setViewport(
            render::Viewport{
                .x = 0.0f,
                .y = 0.0f,
                .width = static_cast<float>(kWidth),
                .height = static_cast<float>(kHeight),
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
            }); !commandResult) { return RHITestResult::fail(std::string("setViewport failed: ") + render::resultToString(commandResult)); }
        commandBuffer->setScissor(renderArea);
        if (auto commandResult = commandBuffer->bindExecution((nearGreenPipeline)->execution()); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->draw(3); !commandResult) { return RHITestResult::fail(std::string("draw failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->bindExecution((farRedPipeline)->execution()); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->draw(3); !commandResult) { return RHITestResult::fail(std::string("draw failed: ") + render::resultToString(commandResult)); }
        commandBuffer->endRendering();

        render::TextureBarrierDesc toTransfer{
            .texture = colorTexture.get(),
            .oldLayout = render::TextureLayout::ColorAttachment,
            .newLayout = render::TextureLayout::TransferSource,
            .before = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
        };
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{.textures = {&toTransfer, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = (readbackBuffer.get())->slice().and_then([&](const auto& bufferSlice) { return commandBuffer->copyTextureToBuffer(render::BufferTextureRegion{
                .texture = colorTexture.get(),
                .buffer = bufferSlice,
                .width = kWidth,
                .height = kHeight,
                .depth = 1,
                .mipLevel = 0,
                .baseLayer = 0,
            }); }); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }

        result = commandBuffer->end();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::end returned ") + toString(result));
        }

        std::unique_ptr<render::Fence> fence;
        result = context.device.createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
        if (!result || fence == nullptr) {
            return RHITestResult::fail(std::string("createFence returned ") + toString(result));
        }

        render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
        result = context.graphicsQueue.submit(
            render::QueueSubmitDesc{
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

        readbackBuffer->invalidate();
        const void* mapped = readbackBuffer->map();
        if (mapped == nullptr) {
            return RHITestResult::fail("readback buffer did not map");
        }

        std::vector<uint8_t> pixels(static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight) * 4u);
        std::memcpy(pixels.data(), mapped, pixels.size());
        bench::readbackEvidence(context, "readback.bin", std::span<const uint8_t>(pixels));
        readbackBuffer->unmap();

        const size_t centerIndex =
            (static_cast<size_t>(kHeight / 2) * static_cast<size_t>(kWidth) + static_cast<size_t>(kWidth / 2)) * 4u;
        const uint8_t r = pixels[centerIndex + 0];
        const uint8_t g = pixels[centerIndex + 1];
        const uint8_t b = pixels[centerIndex + 2];
        if (g < 180 || r > 80 || b > 80) {
            return RHITestResult::fail(
                "reversed-z center pixel was not preserved by depth test: rgba=(" +
                std::to_string(r) +
                ", " +
                std::to_string(g) +
                ", " +
                std::to_string(b) +
                ")");
        }

        std::string outputMessage;
        const std::filesystem::path outputPath = context.outputDirectory / "reversed_z_depth_readback.png";
        if (!saveRgba8Png(outputPath, pixels.data(), kWidth, kHeight, outputMessage)) {
            return RHITestResult::fail(outputMessage);
        }

        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};

class ShaderObjectMaterialRenderingTest : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"graphics.shaderObject.materialSwitch.readback"}, bench::Layer::RHI, "binding", "binding", {"readback.bin"});
    }

    ShaderObjectMaterialRenderingTest()
    {
        type = RHITestType::Rendering;
        name = "shader_object_material_readback";
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::TestDevice device;
        render::Result<> result = bench::createTestDevice(context, render::DeviceDesc{
                .applicationName = "Metallic Shader Object Material Test",
                .enableValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .enableShaderObject = true,
            }).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::Unsupported)) {
                return RHITestResult::skip(std::string("createDevice returned ") + toString(result));
            }
            return RHITestResult::fail(std::string("createDevice returned ") + toString(result));
        }
        if (!device->capabilities().shaderObject || !device->capabilities().bindlessDescriptorHeap) {
            return RHITestResult::skip("shaderObject or bindlessDescriptorHeap capability is unavailable");
        }

        render::Queue* graphicsQueue = device->getQueue(render::QueueType::Graphics);
        if (graphicsQueue == nullptr) {
            return RHITestResult::skip("shader object test device has no graphics queue");
        }

        render::ShaderCompileResult vertexCompile;
        RHITestResult testResult = compileMaterialShader(kMaterialVertexEntryPoint, vertexCompile);
        if (!testResult.passed) {
            return testResult;
        }
        render::ShaderCompileResult fragmentCompile;
        testResult = compileMaterialShader(kMaterialFragmentEntryPoint, fragmentCompile);
        if (!testResult.passed) {
            return testResult;
        }
        render::ShaderCompileResult alternateFragmentCompile;
        testResult = compileMaterialShader(kMaterialAlternateFragmentEntryPoint, alternateFragmentCompile);
        if (!testResult.passed) {
            return testResult;
        }

        auto vertexModule = device->createShaderModule({.spirv = vertexCompile.spirv});
        if (!vertexModule) { return RHITestResult::fail("createShaderModule(vertex) failed"); }
        auto fragmentModule = device->createShaderModule({.spirv = fragmentCompile.spirv});
        if (!fragmentModule) { return RHITestResult::fail("createShaderModule(fragment) failed"); }
        auto alternateFragmentModule = device->createShaderModule({.spirv = alternateFragmentCompile.spirv});
        if (!alternateFragmentModule) { return RHITestResult::fail("createShaderModule(alternateFragment) failed"); }

        std::unique_ptr<render::GraphicsShaderObjectProgram> defaultProgram;
        result = render::ShaderRegistry::instance().getGraphicsShaderObjectProgram(*device, render::GraphicsShaderObjectProgramDesc{
                .vertexShader = {vertexModule->get()},
                .fragmentShader = {fragmentModule->get()},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(MaterialUserPush),
            }).transform([&](auto rhiValue) { defaultProgram = std::move(rhiValue); });
        if (!result || defaultProgram == nullptr) {
            return RHITestResult::fail(std::string("createGraphicsShaderObjectProgram(default) returned ") + toString(result));
        }

        std::unique_ptr<render::GraphicsShaderObjectProgram> alternateProgram;
        result = render::ShaderRegistry::instance().getGraphicsShaderObjectProgram(*device, render::GraphicsShaderObjectProgramDesc{
                .vertexShader = {vertexModule->get()},
                .fragmentShader = {alternateFragmentModule->get()},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(MaterialUserPush),
            }).transform([&](auto rhiValue) { alternateProgram = std::move(rhiValue); });
        if (!result || alternateProgram == nullptr) {
            return RHITestResult::fail(std::string("createGraphicsShaderObjectProgram(alternate) returned ") + toString(result));
        }

        // Render with BINARY-created stages, including the native descriptor
        // heap ABI and two independently linked fragment variants.
        for (const bool alternate : {false, true}) {
            auto cached = render::ShaderRegistry::instance().getGraphicsShaderObjectProgram(*device, {
                .vertexShader = {vertexModule->get()},
                .fragmentShader = {alternate ? alternateFragmentModule->get() : fragmentModule->get()},
                .usesBindlessHeap = true,
                .bindlessUserPushDataSize = sizeof(MaterialUserPush)});
            if (!cached || !(*cached)->cacheStats().binaryCacheHit) {
                return RHITestResult::fail("material binary cache recreation failed");
            }
            (alternate ? alternateProgram : defaultProgram) = std::move(*cached);
        }

        constexpr std::array<float, 24> kPositions{
            -0.9f, -0.7f, 0.0f, 1.0f,
            -0.15f, -0.7f, 0.0f, 1.0f,
            -0.52f, 0.7f, 0.0f, 1.0f,
            0.15f, -0.7f, 0.0f, 1.0f,
            0.9f, -0.7f, 0.0f, 1.0f,
            0.52f, 0.7f, 0.0f, 1.0f,
        };
        constexpr std::array<uint32_t, 6> kMaterialIndices{0, 0, 0, 1, 1, 1};
        constexpr std::array<float, 8> kMaterials{
            1.0f, 0.0f, 0.0f, 1.0f,
            0.0f, 0.0f, 1.0f, 1.0f,
        };
        const MaterialGPUParams params{
            .eye = {0.0f, 0.0f, 2.0f, 0.0f},
            .center = {0.0f, 0.0f, 0.0f, 0.0f},
            .upProjection = {0.0f, 1.0f, 0.0f, 0.0f},
            .viewport = {
                static_cast<float>(kWidth) / static_cast<float>(kHeight),
                static_cast<float>(kWidth),
                static_cast<float>(kHeight),
                1.0471975512f,
            },
            .clipOrtho = {0.1f, 10.0f, 2.0f, 0.0f},
        };

        std::unique_ptr<render::Buffer> positionBuffer;
        testResult = createUploadStorageBuffer(
            *device,
            kPositions.data(),
            static_cast<uint64_t>(kPositions.size() * sizeof(float)),
            "positions",
            positionBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> materialIndexBuffer;
        testResult = createUploadStorageBuffer(
            *device,
            kMaterialIndices.data(),
            static_cast<uint64_t>(kMaterialIndices.size() * sizeof(uint32_t)),
            "material indices",
            materialIndexBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> materialBuffer;
        testResult = createUploadStorageBuffer(
            *device,
            kMaterials.data(),
            static_cast<uint64_t>(kMaterials.size() * sizeof(float)),
            "materials",
            materialBuffer);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::Buffer> paramsBuffer;
        testResult = createUploadStorageBuffer(
            *device,
            &params,
            sizeof(params),
            "params",
            paramsBuffer);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::BindlessHeap> bindlessHeap;
        result = device->createBindlessHeap(render::BindlessHeapDesc{.maxBuffers = 4}).transform([&](auto rhiValue) { bindlessHeap = std::move(rhiValue); });
        if (!result || bindlessHeap == nullptr) {
            return RHITestResult::fail(std::string("createBindlessHeap returned ") + toString(result));
        }

        render::BindlessHandle positionHandle;
        render::BindlessHandle materialIndexHandle;
        render::BindlessHandle materialHandle;
        render::BindlessHandle paramsHandle;
        result = bindlessHeap->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { positionHandle = std::move(rhiValue); });
        if (!result) {
            return RHITestResult::fail(std::string("allocateBuffer(position) returned ") + toString(result));
        }
        result = bindlessHeap->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { materialIndexHandle = std::move(rhiValue); });
        if (!result) {
            return RHITestResult::fail(std::string("allocateBuffer(materialIndex) returned ") + toString(result));
        }
        result = bindlessHeap->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { materialHandle = std::move(rhiValue); });
        if (!result) {
            return RHITestResult::fail(std::string("allocateBuffer(material) returned ") + toString(result));
        }
        result = bindlessHeap->allocate(metallic::render::BindlessHandleKind::Buffer).transform([&](auto rhiValue) { paramsHandle = std::move(rhiValue); });
        if (!result) {
            return RHITestResult::fail(std::string("allocateBuffer(params) returned ") + toString(result));
        }

        result = (*positionBuffer).slice().and_then([&](const auto& bufferSlice) { return bindlessHeap->writeStorageBuffer(positionHandle, bufferSlice); });
        if (!result) {
            return RHITestResult::fail(std::string("writeStorageBuffer(position) returned ") + toString(result));
        }
        result = (*materialIndexBuffer).slice().and_then([&](const auto& bufferSlice) { return bindlessHeap->writeStorageBuffer(materialIndexHandle, bufferSlice); });
        if (!result) {
            return RHITestResult::fail(std::string("writeStorageBuffer(materialIndex) returned ") + toString(result));
        }
        result = (*materialBuffer).slice().and_then([&](const auto& bufferSlice) { return bindlessHeap->writeStorageBuffer(materialHandle, bufferSlice); });
        if (!result) {
            return RHITestResult::fail(std::string("writeStorageBuffer(material) returned ") + toString(result));
        }
        result = (*paramsBuffer).slice().and_then([&](const auto& bufferSlice) { return bindlessHeap->writeStorageBuffer(paramsHandle, bufferSlice); });
        if (!result) {
            return RHITestResult::fail(std::string("writeStorageBuffer(params) returned ") + toString(result));
        }

        std::unique_ptr<render::Texture> colorTexture;
        result = device->createTexture(render::TextureDesc{
                .type = render::TextureType::Texture2D,
                .usage = render::TextureUsageBits::ColorAttachment | render::TextureUsageBits::TransferSource,
                .format = render::Format::RGBA8Unorm,
                .width = kWidth,
                .height = kHeight,
                .memoryLocation = render::MemoryLocation::Device,
            }).transform([&](auto rhiValue) { colorTexture = std::move(rhiValue); });
        if (!result || colorTexture == nullptr) {
            return RHITestResult::fail(std::string("createTexture returned ") + toString(result));
        }
        std::unique_ptr<render::TextureView> colorTextureView;
        result = device->createTextureView(*colorTexture,
            render::TextureViewDesc{
                .format = render::Format::RGBA8Unorm,
                .range = {.mipCount = 1, .layerCount = 1},
            }).transform([&](auto rhiValue) { colorTextureView = std::move(rhiValue); });
        if (!result || colorTextureView == nullptr) {
            return RHITestResult::fail(std::string("createTextureView returned ") + toString(result));
        }
        std::unique_ptr<render::Buffer> readbackBuffer;
        result = device->createBuffer(render::BufferDesc{
                .size = static_cast<uint64_t>(kWidth) * static_cast<uint64_t>(kHeight) * 4ull,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            }).transform([&](auto rhiValue) { readbackBuffer = std::move(rhiValue); });
        if (!result || readbackBuffer == nullptr) {
            return RHITestResult::fail(std::string("createBuffer(readback) returned ") + toString(result));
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

        result = commandBuffer->begin();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::begin returned ") + toString(result));
        }

        render::TextureBarrierDesc toColor{
            .texture = colorTexture.get(),
            .oldLayout = render::TextureLayout::Undefined,
            .newLayout = render::TextureLayout::ColorAttachment,
            .before = {},
            .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .range = {.mipCount = 1, .layerCount = 1},
        };
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{.textures = {&toColor, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }

        const render::Rect renderArea{.x = 0, .y = 0, .width = kWidth, .height = kHeight};
        render::RenderingAttachmentDesc colorAttachment{
            .view = colorTextureView.get(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{0.02f, 0.02f, 0.02f, 1.0f},
        };
        if (auto commandResult = commandBuffer->beginRendering(
            render::RenderingDesc{
                .renderArea = renderArea,
                .colorAttachments = {&colorAttachment, 1},
            }); !commandResult) { return RHITestResult::fail(std::string("beginRendering failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->bindBindlessHeap(*bindlessHeap); !commandResult) { return RHITestResult::fail(std::string("bindBindlessHeap failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->bindExecution((defaultProgram)->execution()); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->setViewport(
            render::Viewport{
                .x = 0.0f,
                .y = 0.0f,
                .width = static_cast<float>(kWidth),
                .height = static_cast<float>(kHeight),
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
            }); !commandResult) { return RHITestResult::fail(std::string("setViewport failed: ") + render::resultToString(commandResult)); }
        commandBuffer->setScissor(renderArea);

        MaterialUserPush push{
            .positionBuffer = positionHandle.shaderIndex,
            .materialIndexBuffer = materialIndexHandle.shaderIndex,
            .materialBuffer = materialHandle.shaderIndex,
            .paramsBuffer = paramsHandle.shaderIndex,
            .vertexOffset = 0,
        };
        if (auto commandResult = commandBuffer->pushBindlessData(&push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("pushBindlessData failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->draw(3); !commandResult) { return RHITestResult::fail(std::string("draw failed: ") + render::resultToString(commandResult)); }

        if (auto commandResult = commandBuffer->bindExecution((alternateProgram)->execution()); !commandResult) { return RHITestResult::fail(std::string("bindExecution failed: ") + render::resultToString(commandResult)); }
        push.vertexOffset = 3;
        push.materialVariant = 1;
        if (auto commandResult = commandBuffer->pushBindlessData(&push, sizeof(push)); !commandResult) { return RHITestResult::fail(std::string("pushBindlessData failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = commandBuffer->draw(3); !commandResult) { return RHITestResult::fail(std::string("draw failed: ") + render::resultToString(commandResult)); }
        commandBuffer->endRendering();

        render::TextureBarrierDesc toTransfer{
            .texture = colorTexture.get(),
            .oldLayout = render::TextureLayout::ColorAttachment,
            .newLayout = render::TextureLayout::TransferSource,
            .before = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            .range = {.mipCount = 1, .layerCount = 1},
        };
        if (auto commandResult = commandBuffer->synchronize(render::BarrierDesc{.textures = {&toTransfer, 1}}); !commandResult) { return RHITestResult::fail(std::string("synchronize failed: ") + render::resultToString(commandResult)); }
        if (auto commandResult = (readbackBuffer.get())->slice().and_then([&](const auto& bufferSlice) { return commandBuffer->copyTextureToBuffer(render::BufferTextureRegion{
                .texture = colorTexture.get(),
                .buffer = bufferSlice,
                .width = kWidth,
                .height = kHeight,
                .depth = 1,
            }); }); !commandResult) { return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(commandResult)); }

        result = commandBuffer->end();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::end returned ") + toString(result));
        }

        std::unique_ptr<render::Fence> fence;
        result = device->createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
        if (!result || fence == nullptr) {
            return RHITestResult::fail(std::string("createFence returned ") + toString(result));
        }
        render::CommandBuffer* commandBuffers[] = {commandBuffer.get()};
        result = graphicsQueue->submit(
            render::QueueSubmitDesc{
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

        readbackBuffer->invalidate();
        const void* mapped = readbackBuffer->map();
        if (mapped == nullptr) {
            return RHITestResult::fail("readback buffer did not map");
        }

        std::vector<uint8_t> pixels(static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight) * 4u);
        std::memcpy(pixels.data(), mapped, pixels.size());
        bench::readbackEvidence(context, "readback.bin", std::span<const uint8_t>(pixels));
        readbackBuffer->unmap();

        uint32_t redPixelCount = 0;
        uint32_t cyanPixelCount = 0;
        for (uint32_t index = 0; index < kWidth * kHeight; ++index) {
            const uint8_t r = pixels[index * 4 + 0];
            const uint8_t g = pixels[index * 4 + 1];
            const uint8_t b = pixels[index * 4 + 2];
            if (r > 160 && g < 80 && b < 80) {
                ++redPixelCount;
            }
            if (r < 80 && g > 80 && b > 100) {
                ++cyanPixelCount;
            }
        }

        if (redPixelCount < 64 || cyanPixelCount < 64) {
            return RHITestResult::fail(
                "shader object material readback did not find both material colors: red=" +
                std::to_string(redPixelCount) +
                " cyan=" +
                std::to_string(cyanPixelCount));
        }

        std::string outputMessage;
        const std::filesystem::path outputPath = context.outputDirectory / "shader_object_material_readback.png";
        if (!saveRgba8Png(outputPath, pixels.data(), kWidth, kHeight, outputMessage)) {
            return RHITestResult::fail(outputMessage);
        }

        return RHITestResult::pass(std::string("wrote ") + outputPath.string());
    }
};

class PipelineCachePersistenceTest : public RHITest {
public:
    PipelineCachePersistenceTest()
    {
        type = RHITestType::Rendering;
        name = "pipeline_cache_persistence_and_shader_invalidation";
    }

    RHITestResult run(RHITestContext& context) override
    {
        const std::filesystem::path cachePath =
            context.outputDirectory / "pipeline_cache_persistence.pso";
        std::error_code fileError;
        std::filesystem::remove(cachePath, fileError);
        if (fileError) {
            return RHITestResult::fail(
                "failed to remove previous .pso test file: " + fileError.message());
        }
        const std::string cachePathString = cachePath.string();

        std::unique_ptr<render::ShaderModule> vertexShader;
        RHITestResult testResult = createTriangleShaderModule(
            context.device,
            kTriangleVertexEntryPoint,
            vertexShader);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::ShaderModule> fragmentShader;
        testResult = createTriangleShaderModule(
            context.device,
            kTriangleFragmentEntryPoint,
            fragmentShader);
        if (!testResult.passed) {
            return testResult;
        }
        std::unique_ptr<render::ShaderModule> changedFragmentShader;
        testResult = createTriangleShaderModule(
            context.device,
            kSolidGreenFragmentEntryPoint,
            changedFragmentShader);
        if (!testResult.passed) {
            return testResult;
        }
        if (fragmentShader->contentHash() == 0 ||
            changedFragmentShader->contentHash() == 0 ||
            fragmentShader->contentHash() == changedFragmentShader->contentHash()) {
            return RHITestResult::fail("shader content hashes did not distinguish changed SPIR-V");
        }

        const auto createPipeline = [&](
                                        render::PipelineCache& cache,
                                        render::ShaderModule& fragment,
                                        std::unique_ptr<render::GraphicsPipeline>& outPipeline,
                                        render::RasterizationState rasterization = {}) {
            return context.device.createGraphicsPipeline(render::GraphicsPipelineDesc{
                .vertexShader = {vertexShader.get()},
                .fragmentShader = {&fragment},
                .colorFormats = {render::Format::RGBA8Unorm}, .colorAttachmentCount = 1,
                .topology = render::PrimitiveTopology::TriangleList,
                .rasterization = rasterization,
                .pipelineCache = &cache,
            }).transform([&](auto rhiValue) { outPipeline = std::move(rhiValue); });
        };

        std::unique_ptr<render::PipelineCache> firstCache;
        render::Result<> result = context.device.createPipelineCache(render::PipelineCacheDesc{
                .filePath = cachePathString.c_str(),
                .saveOnDestroy = false,
            }).transform([&](auto rhiValue) { firstCache = std::move(rhiValue); });
        if (!result || firstCache == nullptr) {
            return RHITestResult::fail(
                std::string("createPipelineCache(first) returned ") + toString(result));
        }
        if (firstCache->stats().loadStatus != render::PipelineCacheLoadStatus::NotFound) {
            return RHITestResult::fail("first pipeline cache did not report a cold load");
        }

        std::unique_ptr<render::GraphicsPipeline> firstPipeline;
        result = createPipeline(*firstCache, *fragmentShader, firstPipeline);
        if (!result || firstPipeline == nullptr || firstPipeline->psoHash() == 0) {
            return RHITestResult::fail(
                std::string("createGraphicsPipeline(first) returned ") + toString(result));
        }
        if (firstPipeline->pipelineCacheHit()) {
            return RHITestResult::fail("cold pipeline creation unexpectedly reported a cache hit");
        }
        const uint64_t originalPsoHash = firstPipeline->psoHash();
        result = firstCache->save();
        if (!result || !std::filesystem::exists(cachePath) ||
            std::filesystem::file_size(cachePath) <= 80u) {
            return RHITestResult::fail("pipeline cache did not save a non-empty .pso file");
        }
        firstPipeline.reset();
        firstCache.reset();

        // The old Vulkan backend tag did not identify the Shader Object device
        // contract. Reuse current, valid native data and change only that tag so
        // rejection must happen in the .pso container before native cache load.
        const std::filesystem::path legacyCachePath =
            context.outputDirectory / "pipeline_cache_pre_shader_object.pso";
        std::filesystem::copy_file(
            cachePath, legacyCachePath, std::filesystem::copy_options::overwrite_existing, fileError);
        if (fileError) {
            return RHITestResult::fail(
                "failed to create a legacy .pso test file: " + fileError.message());
        }
        {
            constexpr uint32_t kLegacyVulkanBackendTag = 0x4b56544du;
            // The container begins with an 8-byte magic and a uint32 version.
            constexpr std::streamoff kBackendTagOffset = 8 + sizeof(uint32_t);
            std::fstream legacyStream(legacyCachePath, std::ios::binary | std::ios::in | std::ios::out);
            legacyStream.seekp(kBackendTagOffset);
            legacyStream.write(
                reinterpret_cast<const char*>(&kLegacyVulkanBackendTag), sizeof(kLegacyVulkanBackendTag));
            legacyStream.flush();
            if (!legacyStream) {
                return RHITestResult::fail("failed to set the legacy Vulkan .pso backend tag");
            }
        }
        const std::string legacyCachePathString = legacyCachePath.string();
        std::unique_ptr<render::PipelineCache> legacyCache;
        result = context.device.createPipelineCache(render::PipelineCacheDesc{
                .filePath = legacyCachePathString.c_str(),
                .saveOnDestroy = false,
            }).transform([&](auto rhiValue) { legacyCache = std::move(rhiValue); });
        if (!result || legacyCache == nullptr) {
            return RHITestResult::fail(
                std::string("createPipelineCache(legacy Vulkan backend) returned ") + toString(result));
        }
        const render::PipelineCacheStats legacyStats = legacyCache->stats();
        if (legacyStats.loadStatus != render::PipelineCacheLoadStatus::Incompatible ||
            legacyStats.storedPsoCount != 0 || legacyStats.backendDataSize != 0) {
            return RHITestResult::fail("pre-Shader-Object Vulkan .pso data was not rejected before native cache load");
        }
        legacyCache.reset();

        std::unique_ptr<render::PipelineCache> loadedCache;
        result = context.device.createPipelineCache(render::PipelineCacheDesc{
                .filePath = cachePathString.c_str(),
                .saveOnDestroy = false,
            }).transform([&](auto rhiValue) { loadedCache = std::move(rhiValue); });
        if (!result || loadedCache == nullptr) {
            return RHITestResult::fail(
                std::string("createPipelineCache(loaded) returned ") + toString(result));
        }
        const render::PipelineCacheStats loadedStats = loadedCache->stats();
        if (loadedStats.loadStatus != render::PipelineCacheLoadStatus::Loaded ||
            loadedStats.storedPsoCount != 1) {
            return RHITestResult::fail("saved .pso file did not reload its PSO hash table");
        }

        std::unique_ptr<render::GraphicsPipeline> cachedPipeline;
        result = createPipeline(*loadedCache, *fragmentShader, cachedPipeline);
        if (!result || cachedPipeline == nullptr ||
            !cachedPipeline->pipelineCacheHit() ||
            cachedPipeline->psoHash() != originalPsoHash) {
            return RHITestResult::fail("unchanged shader did not reuse the saved PSO cache entry");
        }

        std::unique_ptr<render::GraphicsPipeline> explicitDefaultPipeline;
        result = createPipeline(
            *loadedCache,
            *fragmentShader,
            explicitDefaultPipeline,
            render::RasterizationState{
                .cullMode = render::CullMode::None,
                .frontFace = render::FrontFace::CounterClockwise,
            });
        if (!result || explicitDefaultPipeline == nullptr ||
            !explicitDefaultPipeline->pipelineCacheHit() ||
            explicitDefaultPipeline->psoHash() != originalPsoHash) {
            return RHITestResult::fail("explicit default rasterization state changed the PSO hash");
        }

        std::unique_ptr<render::GraphicsPipeline> frontCullPipeline;
        result = createPipeline(
            *loadedCache,
            *fragmentShader,
            frontCullPipeline,
            render::RasterizationState{
                .cullMode = render::CullMode::Front,
                .frontFace = render::FrontFace::CounterClockwise,
            });
        if (!result || frontCullPipeline == nullptr || frontCullPipeline->pipelineCacheHit() ||
            frontCullPipeline->psoHash() == originalPsoHash) {
            return RHITestResult::fail("front-face culling did not invalidate the PSO hash");
        }

        std::unique_ptr<render::GraphicsPipeline> backCullPipeline;
        result = createPipeline(
            *loadedCache,
            *fragmentShader,
            backCullPipeline,
            render::RasterizationState{
                .cullMode = render::CullMode::Back,
                .frontFace = render::FrontFace::CounterClockwise,
            });
        if (!result || backCullPipeline == nullptr || backCullPipeline->pipelineCacheHit() ||
            backCullPipeline->psoHash() == originalPsoHash ||
            backCullPipeline->psoHash() == frontCullPipeline->psoHash()) {
            return RHITestResult::fail("back-face culling did not produce a distinct PSO hash");
        }

        std::unique_ptr<render::GraphicsPipeline> clockwisePipeline;
        result = createPipeline(
            *loadedCache,
            *fragmentShader,
            clockwisePipeline,
            render::RasterizationState{
                .cullMode = render::CullMode::Back,
                .frontFace = render::FrontFace::Clockwise,
            });
        if (!result || clockwisePipeline == nullptr || clockwisePipeline->pipelineCacheHit() ||
            clockwisePipeline->psoHash() == backCullPipeline->psoHash()) {
            return RHITestResult::fail("front-face winding did not invalidate the PSO hash");
        }

        std::unique_ptr<render::GraphicsPipeline> changedPipeline;
        result = createPipeline(*loadedCache, *changedFragmentShader, changedPipeline);
        if (!result || changedPipeline == nullptr) {
            return RHITestResult::fail(
                std::string("createGraphicsPipeline(changed shader) returned ") + toString(result));
        }
        if (changedPipeline->pipelineCacheHit() ||
            changedPipeline->psoHash() == originalPsoHash) {
            return RHITestResult::fail("changed shader did not invalidate the PSO hash");
        }

        result = loadedCache->save();
        const render::PipelineCacheStats finalStats = loadedCache->stats();
        if (!result || finalStats.hitCount != 2 || finalStats.missCount != 4 ||
            finalStats.storedPsoCount != 5) {
            return RHITestResult::fail("pipeline cache hit/miss statistics are inconsistent");
        }

        changedPipeline.reset();
        clockwisePipeline.reset();
        backCullPipeline.reset();
        frontCullPipeline.reset();
        explicitDefaultPipeline.reset();
        cachedPipeline.reset();
        loadedCache.reset();
        {
            std::ofstream corruptStream(cachePath, std::ios::binary | std::ios::trunc);
            corruptStream.put('\0');
            if (!corruptStream) {
                return RHITestResult::fail("failed to create a corrupt .pso test file");
            }
        }

        std::unique_ptr<render::PipelineCache> recoveredCache;
        result = context.device.createPipelineCache(render::PipelineCacheDesc{
                .filePath = cachePathString.c_str(),
                .saveOnDestroy = false,
            }).transform([&](auto rhiValue) { recoveredCache = std::move(rhiValue); });
        if (!result || recoveredCache == nullptr ||
            recoveredCache->stats().loadStatus != render::PipelineCacheLoadStatus::Invalid) {
            return RHITestResult::fail("corrupt .pso file did not fall back to an empty cache");
        }
        std::unique_ptr<render::GraphicsPipeline> recoveredPipeline;
        result = createPipeline(*recoveredCache, *fragmentShader, recoveredPipeline);
        if (!result || recoveredPipeline == nullptr || recoveredPipeline->pipelineCacheHit()) {
            return RHITestResult::fail("recovered cache did not rebuild the PSO after corruption");
        }
        result = recoveredCache->save();
        if (!result || std::filesystem::file_size(cachePath) <= 80u) {
            return RHITestResult::fail("recovered cache did not replace the corrupt .pso file");
        }
        recoveredPipeline.reset();
        recoveredCache.reset();

        std::unique_ptr<render::PipelineCache> repairedCache;
        result = context.device.createPipelineCache(render::PipelineCacheDesc{
                .filePath = cachePathString.c_str(),
                .saveOnDestroy = false,
            }).transform([&](auto rhiValue) { repairedCache = std::move(rhiValue); });
        if (!result || repairedCache == nullptr ||
            repairedCache->stats().loadStatus != render::PipelineCacheLoadStatus::Loaded) {
            return RHITestResult::fail("repaired .pso file could not be loaded");
        }
        std::unique_ptr<render::GraphicsPipeline> repairedPipeline;
        result = createPipeline(*repairedCache, *fragmentShader, repairedPipeline);
        if (!result || repairedPipeline == nullptr || !repairedPipeline->pipelineCacheHit()) {
            return RHITestResult::fail("repaired .pso file did not contain the rebuilt PSO hash");
        }

        const std::string invalidPath =
            (context.outputDirectory / "pipeline_cache_invalid.bin").string();
        std::unique_ptr<render::PipelineCache> invalidCache;
        result = context.device.createPipelineCache(render::PipelineCacheDesc{.filePath = invalidPath.c_str()}).transform([&](auto rhiValue) { invalidCache = std::move(rhiValue); });
        if (!render::hasError(result, render::Error::InvalidArgument) || invalidCache != nullptr) {
            return RHITestResult::fail("pipeline cache accepted a file without the .pso extension");
        }

        return RHITestResult::pass(
            "validated raster state hashing, cold miss, warm hit, shader invalidation, legacy device-contract rejection, corruption recovery, and .pso persistence");
    }
};

class ColorBlendStateRenderingTest final : public RHITest {
public:
    ColorBlendStateRenderingTest()
    {
        type = RHITestType::Rendering;
        name = "color_blend_state_rendering";
    }

    RHITestResult run(RHITestContext& context) override
    {
        std::unique_ptr<render::ShaderModule> vertexShader;
        RHITestResult testResult = createTriangleShaderModule(
            context.device,
            kReversedDepthNearVertexEntryPoint,
            vertexShader);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::ShaderModule> redFragmentShader;
        testResult = createTriangleShaderModule(
            context.device,
            kSolidRedFragmentEntryPoint,
            redFragmentShader);
        if (!testResult.passed) {
            return testResult;
        }

        std::unique_ptr<render::ShaderModule> greenFragmentShader;
        testResult = createTriangleShaderModule(
            context.device,
            kSolidGreenFragmentEntryPoint,
            greenFragmentShader);
        if (!testResult.passed) {
            return testResult;
        }

        // Integer attachments must reject blending at pipeline validation.
        render::GraphicsPipelineDesc invalidIntBlendDesc{
            .vertexShader = {vertexShader.get()},
            .fragmentShader = {redFragmentShader.get()},
            .colorFormats = {render::Format::R32Uint},
            .colorAttachmentCount = 1,
            .colorBlend = {.attachments = {render::ColorBlendAttachmentState::alphaBlend()}},
        };
        if (!render::hasError(context.device.createGraphicsPipeline(invalidIntBlendDesc), render::Error::InvalidArgument)) {
            return RHITestResult::fail("integer color format with blendEnable=true was not rejected");
        }

        // Default and blended pipelines must produce distinct PSO hashes.
        std::unique_ptr<render::GraphicsPipeline> defaultPipeline;
        render::Result<> result = context.device.createGraphicsPipeline(render::GraphicsPipelineDesc{
            .vertexShader = {vertexShader.get()},
            .fragmentShader = {redFragmentShader.get()},
            .colorFormats = {render::Format::RGBA8Unorm},
            .colorAttachmentCount = 1,
        }).transform([&](auto rhiValue) { defaultPipeline = std::move(rhiValue); });
        if (!result || defaultPipeline == nullptr) {
            return RHITestResult::fail(std::string("createGraphicsPipeline(default) returned ") + toString(result));
        }

        render::ColorBlendAttachmentState constantHalfBlend{};
        constantHalfBlend.blendEnable = true;
        constantHalfBlend.srcColorBlendFactor = render::BlendFactor::ConstantAlpha;
        constantHalfBlend.dstColorBlendFactor = render::BlendFactor::OneMinusConstantAlpha;
        constantHalfBlend.colorBlendOp = render::BlendOp::Add;
        constantHalfBlend.srcAlphaBlendFactor = render::BlendFactor::One;
        constantHalfBlend.dstAlphaBlendFactor = render::BlendFactor::Zero;
        constantHalfBlend.alphaBlendOp = render::BlendOp::Add;

        std::unique_ptr<render::GraphicsPipeline> constantBlendPipeline;
        result = context.device.createGraphicsPipeline(render::GraphicsPipelineDesc{
            .vertexShader = {vertexShader.get()},
            .fragmentShader = {redFragmentShader.get()},
            .colorFormats = {render::Format::RGBA8Unorm},
            .colorAttachmentCount = 1,
            .colorBlend = {
                .attachments = {constantHalfBlend},
                .blendConstants = {0.0f, 0.0f, 0.0f, 0.5f},
            },
        }).transform([&](auto rhiValue) { constantBlendPipeline = std::move(rhiValue); });
        if (!result || constantBlendPipeline == nullptr) {
            return RHITestResult::fail(std::string("createGraphicsPipeline(constant blend) returned ") + toString(result));
        }

        render::ColorBlendAttachmentState additiveGreenOnly = render::ColorBlendAttachmentState::additive();
        additiveGreenOnly.colorWriteMask = render::ColorWriteMaskBits::G;

        std::unique_ptr<render::GraphicsPipeline> additiveGreenPipeline;
        result = context.device.createGraphicsPipeline(render::GraphicsPipelineDesc{
            .vertexShader = {vertexShader.get()},
            .fragmentShader = {greenFragmentShader.get()},
            .colorFormats = {render::Format::RGBA8Unorm},
            .colorAttachmentCount = 1,
            .colorBlend = {.attachments = {additiveGreenOnly}},
        }).transform([&](auto rhiValue) { additiveGreenPipeline = std::move(rhiValue); });
        if (!result || additiveGreenPipeline == nullptr) {
            return RHITestResult::fail(std::string("createGraphicsPipeline(additive green) returned ") + toString(result));
        }

        if (defaultPipeline->psoHash() == constantBlendPipeline->psoHash() ||
            constantBlendPipeline->psoHash() == additiveGreenPipeline->psoHash() ||
            defaultPipeline->psoHash() == additiveGreenPipeline->psoHash()) {
            return RHITestResult::fail("distinct color blend states produced colliding PSO hashes");
        }

        std::unique_ptr<render::Texture> colorTexture;
        result = context.device.createTexture(render::TextureDesc{
            .type = render::TextureType::Texture2D,
            .usage = render::TextureUsageBits::ColorAttachment | render::TextureUsageBits::TransferSource,
            .format = render::Format::RGBA8Unorm,
            .width = kWidth,
            .height = kHeight,
            .depth = 1,
            .mipCount = 1,
            .layerCount = 1,
            .memoryLocation = render::MemoryLocation::Device,
        }).transform([&](auto rhiValue) { colorTexture = std::move(rhiValue); });
        if (!result || colorTexture == nullptr) {
            return RHITestResult::fail(std::string("createTexture(color) returned ") + toString(result));
        }

        std::unique_ptr<render::TextureView> colorTextureView;
        result = context.device.createTextureView(*colorTexture, render::TextureViewDesc{
            .format = render::Format::RGBA8Unorm,
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
        }).transform([&](auto rhiValue) { colorTextureView = std::move(rhiValue); });
        if (!result || colorTextureView == nullptr) {
            return RHITestResult::fail(std::string("createTextureView(color) returned ") + toString(result));
        }

        std::unique_ptr<render::Buffer> readbackBuffer;
        result = context.device.createBuffer(render::BufferDesc{
            .size = static_cast<uint64_t>(kWidth) * static_cast<uint64_t>(kHeight) * 4ull,
            .usage = render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback,
        }).transform([&](auto rhiValue) { readbackBuffer = std::move(rhiValue); });
        if (!result || readbackBuffer == nullptr) {
            return RHITestResult::fail(std::string("createBuffer(readback) returned ") + toString(result));
        }

        std::unique_ptr<render::CommandPool> commandPool;
        result = context.device.createCommandPool(context.graphicsQueue).transform([&](auto rhiValue) { commandPool = std::move(rhiValue); });
        if (!result || commandPool == nullptr) {
            return RHITestResult::fail(std::string("createCommandPool returned ") + toString(result));
        }

        std::unique_ptr<render::CommandBuffer> commandBuffer;
        result = commandPool->createCommandBuffer().transform([&](auto rhiValue) { commandBuffer = std::move(rhiValue); });
        if (!result || commandBuffer == nullptr) {
            return RHITestResult::fail(std::string("createCommandBuffer returned ") + toString(result));
        }

        result = commandBuffer->begin();
        if (!result) {
            return RHITestResult::fail(std::string("CommandBuffer::begin returned ") + toString(result));
        }

        render::TextureBarrierDesc toRender{
            .texture = colorTexture.get(),
            .oldLayout = render::TextureLayout::Undefined,
            .newLayout = render::TextureLayout::ColorAttachment,
            .before = {},
            .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
        };
        if (auto r = commandBuffer->synchronize(render::BarrierDesc{.textures = {&toRender, 1}}); !r) {
            return RHITestResult::fail(std::string("synchronize(toRender) failed: ") + render::resultToString(r));
        }

        const render::Rect renderArea{.x = 0, .y = 0, .width = kWidth, .height = kHeight};
        render::RenderingAttachmentDesc colorAttachment{
            .view = colorTextureView.get(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{0.0f, 0.0f, 1.0f, 1.0f},
        };
        if (auto r = commandBuffer->beginRendering(render::RenderingDesc{
            .renderArea = renderArea,
            .colorAttachments = {&colorAttachment, 1},
        }); !r) {
            return RHITestResult::fail(std::string("beginRendering failed: ") + render::resultToString(r));
        }
        if (auto r = commandBuffer->setViewport(render::Viewport{
            .x = 0.0f, .y = 0.0f,
            .width = static_cast<float>(kWidth), .height = static_cast<float>(kHeight),
            .minDepth = 0.0f, .maxDepth = 1.0f,
        }); !r) {
            return RHITestResult::fail(std::string("setViewport failed: ") + render::resultToString(r));
        }
        commandBuffer->setScissor(renderArea);
        // Step 1: Blue (0,0,1) blended 50/50 with Red (1,0,0) -> (0.5, 0.0, 0.5, 1.0)
        if (auto r = commandBuffer->bindExecution(constantBlendPipeline->execution()); !r) {
            return RHITestResult::fail(std::string("bindExecution(constantBlend) failed: ") + render::resultToString(r));
        }
        if (auto r = commandBuffer->draw(3); !r) {
            return RHITestResult::fail(std::string("draw(constantBlend) failed: ") + render::resultToString(r));
        }
        // Step 2: Additive green with writeMask=G -> (0.5, 1.0, 0.5, 1.0)
        if (auto r = commandBuffer->bindExecution(additiveGreenPipeline->execution()); !r) {
            return RHITestResult::fail(std::string("bindExecution(additiveGreen) failed: ") + render::resultToString(r));
        }
        if (auto r = commandBuffer->draw(3); !r) {
            return RHITestResult::fail(std::string("draw(additiveGreen) failed: ") + render::resultToString(r));
        }
        commandBuffer->endRendering();

        render::TextureBarrierDesc toTransfer{
            .texture = colorTexture.get(),
            .oldLayout = render::TextureLayout::ColorAttachment,
            .newLayout = render::TextureLayout::TransferSource,
            .before = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorWrite},
            .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
        };
        if (auto r = commandBuffer->synchronize(render::BarrierDesc{.textures = {&toTransfer, 1}}); !r) {
            return RHITestResult::fail(std::string("synchronize(toTransfer) failed: ") + render::resultToString(r));
        }
        auto readbackSlice = readbackBuffer->slice();
        if (!readbackSlice) {
            return RHITestResult::fail(std::string("readbackBuffer->slice failed: ") + render::resultToString(readbackSlice));
        }
        if (auto r = commandBuffer->copyTextureToBuffer(render::BufferTextureRegion{
            .texture = colorTexture.get(),
            .buffer = *readbackSlice,
            .width = kWidth,
            .height = kHeight,
            .depth = 1,
            .mipLevel = 0,
            .baseLayer = 0,
            .layerCount = 1,
        }); !r) {
            return RHITestResult::fail(std::string("copyTextureToBuffer failed: ") + render::resultToString(r));
        }
        if (auto r = commandBuffer->end(); !r) {
            return RHITestResult::fail(std::string("CommandBuffer::end failed: ") + render::resultToString(r));
        }

        std::unique_ptr<render::Fence> fence;
        result = context.device.createFence(false).transform([&](auto rhiValue) { fence = std::move(rhiValue); });
        if (!result || fence == nullptr) {
            return RHITestResult::fail(std::string("createFence failed: ") + toString(result));
        }
        render::CommandBuffer* cmdPtr = commandBuffer.get();
        if (auto r = context.graphicsQueue.submit(render::QueueSubmitDesc{
            .commandBuffers = {&cmdPtr, 1},
            .signalFence = fence.get(),
        }); !r) {
            return RHITestResult::fail(std::string("submit failed: ") + render::resultToString(r));
        }
        if (auto r = fence->wait(); !r) {
            return RHITestResult::fail(std::string("fence->wait failed: ") + render::resultToString(r));
        }

        readbackBuffer->invalidate();
        const auto* pixels = static_cast<const uint8_t*>(readbackBuffer->map());
        if (pixels == nullptr) {
            return RHITestResult::fail("readbackBuffer->map returned nullptr");
        }
        const size_t centerOffset = (static_cast<size_t>(kHeight / 2) * kWidth + (kWidth / 2)) * 4u;
        const uint8_t r = pixels[centerOffset + 0];
        const uint8_t g = pixels[centerOffset + 1];
        const uint8_t b = pixels[centerOffset + 2];
        const uint8_t a = pixels[centerOffset + 3];
        readbackBuffer->unmap();

        const auto nearByte = [](uint8_t value, int target) { return value >= target - 3 && value <= target + 3; };
        if (!nearByte(r, 128) || g < 250 || !nearByte(b, 128) || a < 250) {
            return RHITestResult::fail(
                "unexpected blended pixel RGBA=(" + std::to_string(r) + "," + std::to_string(g) + "," +
                std::to_string(b) + "," + std::to_string(a) + "), expected ~(128,255,128,255)");
        }

        return RHITestResult::pass(
            "validated color blend validation, PSO hashing, constant-alpha blending, additive blending, and color write mask");
    }
};

METALLIC_REGISTER_RHI_TEST(OffscreenTriangleTest);
METALLIC_REGISTER_RHI_TEST(ReversedZDepthRenderingTest);
METALLIC_REGISTER_RHI_TEST(ShaderObjectMaterialRenderingTest);
METALLIC_REGISTER_RHI_TEST(PipelineCachePersistenceTest);
METALLIC_REGISTER_RHI_TEST(ColorBlendStateRenderingTest);

} // namespace
} // namespace metallic::tests
