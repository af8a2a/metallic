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

namespace metallic::tests::rg_test_detail {

render::EnvironmentSettings sampleEnvironmentSettings(const render::RenderSampleDesc& desc)
{
    if (!desc.environment.has_value()) {
        return {};
    }
    const render::RenderSampleEnvironmentDesc& sampleEnvironment = *desc.environment;
    render::EnvironmentSettings environment{
        .enabled = sampleEnvironment.enabled,
        .path = sampleEnvironment.path,
        .intensity = sampleEnvironment.intensity,
        .rotationDegrees = sampleEnvironment.rotationDegrees,
        .visible = sampleEnvironment.visible,
    };
    if (!environment.path.empty() && environment.path.is_relative()) {
        environment.path = std::filesystem::path(PROJECT_SOURCE_DIR) / environment.path;
    }
    return environment;
}

render::Result<> writeHostBuffer(render::Buffer& buffer, const void* data, uint64_t byteSize)
{
    if (byteSize > buffer.desc().size || (byteSize > 0 && data == nullptr)) {
        return render::makeError(render::Error::InvalidArgument);
    }
    void* mapped = buffer.map();
    if (mapped == nullptr) {
        return render::makeError(render::Error::Failure);
    }
    if (byteSize > 0) {
        std::memcpy(mapped, data, static_cast<size_t>(byteSize));
        buffer.flush({0, byteSize});
    }
    buffer.unmap();
    return {};
}

bool readHostBuffer(render::Buffer& buffer, void* outData, uint64_t byteSize)
{
    if (byteSize > buffer.desc().size || (byteSize > 0 && outData == nullptr)) {
        return false;
    }
    buffer.invalidate({0, byteSize});
    void* mapped = buffer.map();
    if (mapped == nullptr) {
        return false;
    }
    if (byteSize > 0) {
        std::memcpy(outData, mapped, static_cast<size_t>(byteSize));
    }
    buffer.unmap();
    return true;
}

uint32_t& testResizeCompileCount()
{
    static uint32_t count = 0;
    return count;
}

// Models a stream owner shared by a pass and submitted frame slots.
std::weak_ptr<render::Buffer> testRetainedSceneBuffer;

TestTextureExtentExecutionState& testTextureExtentExecutionState()
{
    static TestTextureExtentExecutionState state;
    return state;
}

TestShaderReloadState& testShaderReloadState()
{
    static TestShaderReloadState state;
    return state;
}

TestTextureFeedbackState& testTextureFeedbackState()
{
    static TestTextureFeedbackState state;
    return state;
}

namespace passes {

constexpr const char* kBindlessSmokeShaderModuleName = "Features/SmokeTests/BindlessSmoke";
constexpr const char* kBindlessSmokeVertexEntryPoint = "bindlessSmokeVertexMain";
constexpr const char* kBindlessSmokeFragmentEntryPoint = "bindlessSmokeFragmentMain";

render::Result<> createSlangShaderModule(
    render::Device& device,
    const char* moduleName,
    const char* entryPointName,
    std::unique_ptr<render::ShaderModule>& outShaderModule,
    std::string& log)
{
    render::ShaderCompileResult compileResult;
    render::Result<> result = render::compileSlangShaderToSpirv(render::SlangShaderDesc{
            .moduleName = moduleName,
            .entryPointName = entryPointName,
            .searchPath = kShaderSearchPath,
        }, compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
    if (!result) {
        log += std::string("compileSlangShaderToSpirv(") + moduleName + "." + entryPointName + ") returned ";
        log += toString(result);
        if (!compileResult.diagnostics.empty()) {
            log += ": ";
            log += compileResult.diagnostics;
        }
        log += '\n';
        return result;
    }

    return device.createShaderModule(render::ShaderModuleDesc{
        .spirv = compileResult.spirv,
    }).transform([&](auto rhiValue) { outShaderModule = std::move(rhiValue); });
}

class TestInputOutputPass final : public render::RasterPass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addInput("input", "Required input");
        reflection.addOutput("color", "Output color");
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext&) override
    {
        return {};
    }
};

class TestBufferOutputPass final : public render::ComputePass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferOutput("data", "Buffer output")
            .buffer(16)
            .storageReadWrite();
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext&) override
    {
        return {};
    }
};

class TestBufferInputPass final : public render::ComputePass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferInput("data", "Buffer input")
            .buffer(16)
            .shaderRead();
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext&) override
    {
        return {};
    }
};

class TestBindlessSamplePass final : public render::RasterPass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBindlessSampledInput("source", "Source bindless sampled texture");
        reflection.addOutput("color", "Bindless sampled output")
            .format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        if (context.device == nullptr) {
            return render::makeError(render::Error::InvalidArgument);
        }

        render::Result<> result = createSlangShaderModule(
            *context.device,
            kBindlessSmokeShaderModuleName,
            kBindlessSmokeVertexEntryPoint,
            vertexShader_,
            log);
        if (!result) {
            return result;
        }
        result = createSlangShaderModule(
            *context.device,
            kBindlessSmokeShaderModuleName,
            kBindlessSmokeFragmentEntryPoint,
            fragmentShader_,
            log);
        if (!result) {
            return result;
        }

        result = context.device->createGraphicsPipeline(render::GraphicsPipelineDesc{
            .vertexShader = {vertexShader_.get()},
            .fragmentShader = {fragmentShader_.get()},
            .colorFormats = {render::Format::RGBA8Unorm}, .colorAttachmentCount = 1,
            .topology = render::PrimitiveTopology::TriangleList,
            .usesBindlessHeap = true,
        }).transform([&](auto rhiValue) { pipeline_ = std::move(rhiValue); });
        if (!result) {
            log += std::string("createGraphicsPipeline(bindless graph pass) returned ") + toString(result) + '\n';
        }
        return result;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::BindlessHandle* sourceHandle = context.bindlessInput("source");
        render::TextureHandle color = context.outputTexture("color");
        if (sourceHandle == nullptr ||
            sourceHandle->kind != render::BindlessHandleKind::SampledImage ||
            !color.valid() ||
            pipeline_ == nullptr) {
            return render::makeError(render::Error::InvalidArgument);
        }

        const render::Rect renderArea{
            .x = 0,
            .y = 0,
            .width = context.width(),
            .height = context.height(),
        };
        render::RenderingAttachmentDesc attachment{
            .view = color.view(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{0.0f, 0.0f, 0.0f, 1.0f},
        };
        if (auto commandResult = context.commandBuffer().beginRendering(render::RenderingDesc{
            .renderArea = renderArea,
            .colorAttachments = {&attachment, 1},
        }); !commandResult) { return commandResult; }
        if (auto commandResult = context.commandBuffer().setViewport(render::Viewport{
            .x = 0.0f,
            .y = 0.0f,
            .width = static_cast<float>(context.width()),
            .height = static_cast<float>(context.height()),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        }); !commandResult) { return commandResult; }
        context.commandBuffer().setScissor(renderArea);
        if (auto commandResult = context.commandBuffer().bindExecution((pipeline_)->execution()); !commandResult) { return commandResult; }
        if (auto commandResult = context.commandBuffer().pushBindlessData(&sourceHandle->shaderIndex, sizeof(sourceHandle->shaderIndex)); !commandResult) { return commandResult; }
        if (auto commandResult = context.commandBuffer().draw(3); !commandResult) { return commandResult; }
        context.commandBuffer().endRendering();
        return {};
    }

private:
    std::unique_ptr<render::ShaderModule> vertexShader_;
    std::unique_ptr<render::ShaderModule> fragmentShader_;
    std::unique_ptr<render::GraphicsPipeline> pipeline_;
};

class TestResizeCompilePass final : public render::RasterPass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addOutput("color", "Resize output color");
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext&, std::string&) override
    {
        ++testResizeCompileCount();
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext&) override
    {
        return {};
    }
};

class TestRetainedScenePass final : public render::RasterPass {
public:
    bool supportsFrameOverlap() const override { return true; }
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addOutput("color", "Retirement test output");
        return reflection;
    }
    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        if (!testRetainedSceneBuffer.expired()) {
            log = "Previous scene buffer is still retained before replacement allocation";
            return render::makeError(render::Error::OutOfMemory);
        }
        std::unique_ptr<render::Buffer> buffer;
        auto result = context.device->createBuffer(render::BufferDesc{
            .size = 16ull * 1024 * 1024,
            .usage = render::BufferUsageBits::Storage,
            .memoryLocation = render::MemoryLocation::Device,
        }).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
        if (!result) { return result; }
        buffer_ = std::move(buffer);
        testRetainedSceneBuffer = buffer_;
        return {};
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        auto* frame = metallic::render::RenderFrameContext::from(context.commandBuffer());
        if (!frame) { return render::makeError(render::Error::InvalidArgument); }
        frame->retain(buffer_);
        return {};
    }
private:
    std::shared_ptr<render::Buffer> buffer_;
};

class TestTextureExtentProducerPass final : public render::RasterPass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        const render::RenderGraphProperties& passProperties = properties();
        const uint32_t outputWidth = passProperties.is_object()
            ? passProperties.value("outputWidth", 0u)
            : 0u;
        const uint32_t outputHeight = passProperties.is_object()
            ? passProperties.value("outputHeight", 0u)
            : 0u;
        const bool outputRgba16 = passProperties.is_object()
            ? passProperties.value("outputRgba16", false)
            : false;
        const uint32_t outputLayers = passProperties.is_object()
            ? passProperties.value("outputLayers", 1u)
            : 1u;
        const bool output3D = passProperties.is_object()
            ? passProperties.value("output3D", false)
            : false;
        const bool presentationOutput = passProperties.is_object()
            ? passProperties.value("presentationOutput", false)
            : false;

        render::RenderPassReflection reflection;
        render::RenderGraphField& output = reflection.addTextureOutput("color", "Texture extent producer")
            .texture2D(outputWidth, outputHeight)
            .storageReadWrite();
        if (output3D) { output.texture3D(outputWidth, outputHeight, 4u); }
        output.layerCount = outputLayers;
        output.presentationOutput = presentationOutput;
        output.format = outputRgba16 ? render::Format::RGBA16Sfloat : render::Format::RGBA8Unorm;
        if (passProperties.contains("atlasWidth")) {
            reflection.addTextureOutput("atlas", "Independently sized auxiliary atlas")
                .texture2D(passProperties.at("atlasWidth").get<uint32_t>(), passProperties.at("atlasHeight").get<uint32_t>())
                .storageReadWrite().matchOutputExtent = false;
        }
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle color = context.outputTexture("color");
        if (!color.valid()) {
            return render::makeError(render::Error::InvalidArgument);
        }

        TestTextureExtentExecutionState& state = testTextureExtentExecutionState();
        state.producerContextWidth = context.width();
        state.producerContextHeight = context.height();
        state.producerDisplayWidth = context.displayWidth();
        state.producerDisplayHeight = context.displayHeight();
        state.producerOutputWidth = color.desc().width;
        state.producerOutputHeight = color.desc().height;
        state.producerOutputLayers = color.desc().layerCount;
        state.producerViewLayers = color.view() != nullptr ? color.view()->desc().range.layerCount : 0u;
        return {};
    }
};

class TestTextureExtentRelayPass final : public render::RasterPass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        const render::RenderGraphProperties& passProperties = properties();
        const uint32_t outputWidth = passProperties.is_object()
            ? passProperties.value("outputWidth", 0u)
            : 0u;
        const uint32_t outputHeight = passProperties.is_object()
            ? passProperties.value("outputHeight", 0u)
            : 0u;

        render::RenderPassReflection reflection;
        reflection.addTextureInput("input", "Implicit-sized texture extent relay input")
            .storageReadWrite()
            .format = render::Format::RGBA8Unorm;
        reflection.addTextureOutput("color", "Texture extent relay output")
            .texture2D(outputWidth, outputHeight)
            .storageReadWrite()
            .format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle input = context.inputTexture("input");
        const render::TextureHandle color = context.outputTexture("color");
        if (!input.valid() || !color.valid()) {
            return render::makeError(render::Error::InvalidArgument);
        }

        TestTextureExtentExecutionState& state = testTextureExtentExecutionState();
        state.relayContextWidth = context.width();
        state.relayContextHeight = context.height();
        state.relayDisplayWidth = context.displayWidth();
        state.relayDisplayHeight = context.displayHeight();
        state.relayInputWidth = input.desc().width;
        state.relayInputHeight = input.desc().height;
        state.relayOutputWidth = color.desc().width;
        state.relayOutputHeight = color.desc().height;
        return {};
    }
};

class TestTextureExtentConsumerPass final : public render::RasterPass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        const render::RenderGraphProperties& passProperties = properties();
        const uint32_t inputWidth = passProperties.is_object()
            ? passProperties.value("inputWidth", 0u)
            : 0u;
        const uint32_t inputHeight = passProperties.is_object()
            ? passProperties.value("inputHeight", 0u)
            : 0u;
        const uint32_t inputLayers = passProperties.is_object()
            ? passProperties.value("inputLayers", 1u)
            : 1u;

        render::RenderPassReflection reflection;
        render::RenderGraphField& input = reflection.addTextureInput("input", "Explicit-sized texture extent consumer input")
            .texture2D(inputWidth, inputHeight)
            .storageReadWrite();
        input.format = render::Format::RGBA8Unorm;
        input.layerCount = inputLayers;
        if (passProperties.contains("tileSize")) {
            auto& volume = reflection.addTextureOutput("volume").texture3D(0, 0, 4).storageWrite();
            volume.extentSourceInput = "input";
            volume.extentDivisor = passProperties.at("tileSize").get<uint32_t>();
            volume.format = render::Format::RGBA16Sfloat;
        }
        reflection.addTextureOutput("color", "Default-sized texture extent consumer output")
            .storageReadWrite()
            .format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle input = context.inputTexture("input");
        const render::TextureHandle color = context.outputTexture("color");
        if (!input.valid() || !color.valid()) {
            return render::makeError(render::Error::InvalidArgument);
        }

        TestTextureExtentExecutionState& state = testTextureExtentExecutionState();
        state.consumerContextWidth = context.width();
        state.consumerContextHeight = context.height();
        state.consumerDisplayWidth = context.displayWidth();
        state.consumerDisplayHeight = context.displayHeight();
        state.consumerInputWidth = input.desc().width;
        state.consumerInputHeight = input.desc().height;
        state.consumerInputLayers = input.desc().layerCount;
        state.consumerInputViewLayers = input.view() != nullptr ? input.view()->desc().range.layerCount : 0u;
        state.consumerOutputWidth = color.desc().width;
        state.consumerOutputHeight = color.desc().height;
        return {};
    }
};

class TestShaderReloadPass final : public render::RasterPass {
public:
    TestShaderReloadPass()
        : instanceId_(++testShaderReloadState().nextInstanceId)
    {
    }

    ~TestShaderReloadPass() override
    {
        testShaderReloadState().destroyedInstanceIds.push_back(instanceId_);
    }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addOutput("color", "Shader reload output color");
        if (testShaderReloadState().changeReflection) {
            reflection.addOutput("changedContract", "Intentionally changed shader reload contract");
        }
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext&, std::string& log) override
    {
        TestShaderReloadState& state = testShaderReloadState();
        ++state.compileCount;
        if (state.failCompile) {
            log = "intentional shader reload compile failure";
            return render::makeError(render::Error::Failure);
        }
        state.lastSuccessfulCompileInstanceId = instanceId_;
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext&) override
    {
        return {};
    }

private:
    uint32_t instanceId_ = 0;
};

class TestMissingSubsystemPass final : public render::ComputePass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addOutput("color", "Missing-subsystem diagnostic output");
        return reflection;
    }

    std::span<const render::RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            render::RenderSubsystemId{"test.missing-required-subsystem"},
        };
        return required;
    }

    render::Result<> execute(render::RenderGraphExecutionContext&) override
    {
        return {};
    }
};

class TestTextureFeedbackPass final : public render::ComputePass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        if (properties().value("after", false)) {
            reflection.addBufferInput("previous", "Earlier texture feedback consumer").buffer(16).shaderRead();
        }
        reflection.addBufferOutput("token", "Texture feedback consumer ordering").buffer(16).storageReadWrite();
        return reflection;
    }

    render::SceneStreamingRequirements sceneResourcesRequired(const render::RenderGraphCompileContext&) const override
    {
        return {.features = render::SceneResourceFeatureBits::Materials | render::SceneResourceFeatureBits::MaterialTextures,
            .textureFeedback = true};
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        render::ShaderCompileResult shader;
        auto result = render::compileSlangShaderToSpirv({
            .moduleName = "Features/Debug/TextureResidencyProbe", .entryPointName = "main",
            .searchPath = kShaderSearchPath}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
        if (!result) { log = shader.diagnostics; return result; }
        const render::ComputeResourceBindingDesc bindings[]{
            {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, samplingMetadata)},
            {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandMip)},
            {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandHits)}};
        return program_.initialize(*context.device, {
            .spirv = shader.spirv, .pushConstantSize = 16, .bindings = bindings,
            .requiresRayQuery = false, .resourceParameterSize = sizeof(render::TextureFeedbackResourceParameters)}, log);
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const auto* prepared = context.preparedScene();
        if (!prepared || !prepared->ready || !prepared->snapshot || !prepared->snapshot->pathTraceResources ||
            !prepared->textureFeedback.samplingMetadata || !prepared->textureFeedback.demandMip || !prepared->textureFeedback.demandHits ||
            prepared->textureFeedback.samplingMetadata->desc().memoryLocation != render::MemoryLocation::Device ||
            prepared->textureFeedback.demandMip->desc().memoryLocation != render::MemoryLocation::Device ||
            prepared->textureFeedback.demandHits->desc().memoryLocation != render::MemoryLocation::Device) {
            return render::makeError(render::Error::InvalidArgument);
        }
        auto resources = prepared->snapshot->pathTraceResources;
        if (resources->logicalTextureIndices().empty()) { return render::makeError(render::Error::InvalidArgument); }
        auto& state = testTextureFeedbackState();
        if (context.properties().value("after", false)) {
            state.sharedFeedback = state.resources.lock() == resources &&
                state.feedback.samplingMetadata == prepared->textureFeedback.samplingMetadata &&
                state.feedback.demandMip == prepared->textureFeedback.demandMip &&
                state.feedback.demandHits == prepared->textureFeedback.demandHits &&
                state.feedback.textureCount == prepared->textureFeedback.textureCount;
            if (!state.sharedFeedback) { return render::makeError(render::Error::InvalidArgument); }
        } else {
            state.resources = resources;
            state.feedback = prepared->textureFeedback;
        }
        const render::ComputeDispatchBinding bindings[]{
            {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, samplingMetadata), .buffer = prepared->textureFeedback.samplingMetadata},
            {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandMip), .buffer = prepared->textureFeedback.demandMip},
            {.binding = METALLIC_RESOURCE_MEMBER(render::TextureFeedbackResourceParameters, demandHits), .buffer = prepared->textureFeedback.demandHits}};
        const uint32_t push[]{resources->logicalTextureIndices()[0], context.properties().value("wantedMip", 0u), 1u, 0u};
        return program_.dispatch({.commandBuffer = &context.commandBuffer(), .bindings = bindings,
            .pushData = push, .pushDataSize = sizeof(push)});
    }

private:
    render::ComputeProgram program_;
};

class TestEnvironmentConsumerPass final : public render::ComputePass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addOutput("color", "Environment consumer output");
        return reflection;
    }

    std::span<const render::RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            render::EnvironmentLightingSubsystem::kSubsystemId,
        };
        return required;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::EnvironmentLightingSubsystem* environment =
            context.subsystem<render::EnvironmentLightingSubsystem>();
        return environment != nullptr && environment->snapshot().valid()
            ? render::Result<>{}
            : render::makeError(render::Error::InvalidArgument);
    }
};

} // namespace passes

void registerTestPass()
{
    using namespace passes;
    static bool registered = false;
    if (registered) {
        return;
    }
    registered = true;
    render::registerRenderGraphPassType(
        "TestInputOutputPass",
        "Test-only pass with one required input and one output",
        []() { return std::make_unique<TestInputOutputPass>(); });
    render::registerRenderGraphPassType(
        "TestBufferOutputPass",
        "Test-only pass with one buffer output",
        []() { return std::make_unique<TestBufferOutputPass>(); });
    render::registerRenderGraphPassType(
        "TestBufferInputPass",
        "Test-only pass with one buffer input",
        []() { return std::make_unique<TestBufferInputPass>(); });
    render::registerRenderGraphPassType(
        "TestBindlessSamplePass",
        "Test-only pass that samples a RenderGraph input through bindless",
        []() { return std::make_unique<TestBindlessSamplePass>(); });
    render::registerRenderGraphPassType(
        "TestRetainedScenePass", "Test submitted scene owner retirement",
        []() { return std::make_unique<TestRetainedScenePass>(); });
    render::registerRenderGraphPassType(
        "TestResizeCompilePass",
        "Test-only pass that counts RenderGraph compile calls",
        []() { return std::make_unique<TestResizeCompilePass>(); });
    render::registerRenderGraphPassType(
        "TestTextureExtentProducerPass",
        "Test-only pass with a configurable texture output extent",
        []() { return std::make_unique<TestTextureExtentProducerPass>(); });
    render::registerRenderGraphPassType(
        "TestTextureExtentRelayPass",
        "Test-only pass with an implicit input and configurable output extent",
        []() { return std::make_unique<TestTextureExtentRelayPass>(); });
    render::registerRenderGraphPassType(
        "TestTextureExtentConsumerPass",
        "Test-only pass with an explicit-sized texture input and default-sized output",
        []() { return std::make_unique<TestTextureExtentConsumerPass>(); });
    render::registerRenderGraphPassType(
        "TestShaderReloadPass",
        "Test-only pass that validates transactional shader reload",
        []() { return std::make_unique<TestShaderReloadPass>(); });
    render::registerRenderGraphPassType(
        "TestMissingSubsystemPass",
        "Test-only pass with an intentionally missing subsystem",
        []() { return std::make_unique<TestMissingSubsystemPass>(); });
    render::registerRenderGraphPassType(
        "TestTextureFeedbackPass", "Test shared texture feedback and graph epilogue submission",
        []() { return std::make_unique<TestTextureFeedbackPass>(); });
    render::registerRenderGraphPassType(
        "TestEnvironmentConsumerPass",
        "Test-only environment subsystem consumer",
        []() { return std::make_unique<TestEnvironmentConsumerPass>(); });
}

uint32_t countBrightPixels(const std::vector<uint32_t>& pixels)
{
    uint32_t brightPixelCount = 0;
    for (uint32_t pixel : pixels) {
        const uint8_t r = static_cast<uint8_t>(pixel & 0xffu);
        const uint8_t g = static_cast<uint8_t>((pixel >> 8u) & 0xffu);
        const uint8_t b = static_cast<uint8_t>((pixel >> 16u) & 0xffu);
        if (r > 120 || g > 120 || b > 120) {
            ++brightPixelCount;
        }
    }
    return brightPixelCount;
}

uint32_t countVisiblePixels(const std::vector<uint32_t>& pixels)
{
    uint32_t visiblePixelCount = 0;
    for (uint32_t pixel : pixels) {
        const uint8_t r = static_cast<uint8_t>(pixel & 0xffu);
        const uint8_t g = static_cast<uint8_t>((pixel >> 8u) & 0xffu);
        const uint8_t b = static_cast<uint8_t>((pixel >> 16u) & 0xffu);
        if (r > 8 || g > 8 || b > 8) {
            ++visiblePixelCount;
        }
    }
    return visiblePixelCount;
}
uint32_t countDistinctVisibleColorBins(const std::vector<uint32_t>& pixels)
{
    std::unordered_set<uint32_t> bins;
    for (uint32_t pixel : pixels) {
        const uint8_t r = static_cast<uint8_t>(pixel & 0xffu);
        const uint8_t g = static_cast<uint8_t>((pixel >> 8u) & 0xffu);
        const uint8_t b = static_cast<uint8_t>((pixel >> 16u) & 0xffu);
        if (r > 8 || g > 8 || b > 8) {
            bins.insert(
                (static_cast<uint32_t>(r >> 5u) << 6u) |
                (static_cast<uint32_t>(g >> 5u) << 3u) |
                static_cast<uint32_t>(b >> 5u));
        }
    }
    return static_cast<uint32_t>(bins.size());
}

uint64_t sumAbsoluteRgbDifference(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b)
{
    const size_t count = std::min(a.size(), b.size());
    uint64_t totalDifference = 0;
    for (size_t index = 0; index < count; ++index) {
        const uint32_t left = a[index];
        const uint32_t right = b[index];
        for (uint32_t channel = 0; channel < 3; ++channel) {
            const int32_t leftValue = static_cast<int32_t>((left >> (channel * 8u)) & 0xffu);
            const int32_t rightValue = static_cast<int32_t>((right >> (channel * 8u)) & 0xffu);
            totalDifference += static_cast<uint64_t>(std::abs(leftValue - rightValue));
        }
    }
    return totalDifference;
}

uint32_t packRgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    return static_cast<uint32_t>(r) |
        (static_cast<uint32_t>(g) << 8u) |
        (static_cast<uint32_t>(b) << 16u) |
        (static_cast<uint32_t>(a) << 24u);
}

namespace {

template <typename T, size_t N>
bool writeBinaryArray(std::ofstream& stream, const std::array<T, N>& values)
{
    stream.write(
        reinterpret_cast<const char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(T)));
    return stream.good();
}

} // namespace

bool writeAlphaMaskScene(
    const std::filesystem::path& directory,
    std::filesystem::path& outPath,
    std::string& outMessage,
    bool maskedDoubleSided,
    float backBlendAlpha)
{
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) {
        outMessage = "failed to create alpha mask scene directory: " + error.message();
        return false;
    }

    const std::filesystem::path imagePath = directory / "alpha_mask.png";
    std::array<uint32_t, 16> alphaPixels{};
    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            const uint8_t alpha = x < 2 ? 0 : 255;
            alphaPixels[y * 4 + x] = packRgba8(255, 255, 255, alpha);
        }
    }
    const auto* alphaBytes = reinterpret_cast<const uint8_t*>(alphaPixels.data());
    if (!saveRgba8Png(imagePath, alphaBytes, 4, 4, outMessage)) {
        return false;
    }

    const std::filesystem::path binPath = directory / "alpha_mask.bin";
    std::ofstream bin(binPath, std::ios::binary);
    if (!bin) {
        outMessage = "failed to open alpha mask scene binary";
        return false;
    }

    const std::array<float, 12> frontPositions{
        -1.0f, -1.0f, 0.0f,
        1.0f, -1.0f, 0.0f,
        1.0f, 1.0f, 0.0f,
        -1.0f, 1.0f, 0.0f,
    };
    const std::array<float, 12> backPositions{
        -1.0f, -1.0f, -0.1f,
        1.0f, -1.0f, -0.1f,
        1.0f, 1.0f, -0.1f,
        -1.0f, 1.0f, -0.1f,
    };
    const std::array<float, 12> normals{
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const std::array<float, 8> texcoords{
        0.0f, 1.0f,
        1.0f, 1.0f,
        1.0f, 0.0f,
        0.0f, 0.0f,
    };
    const std::array<uint32_t, 6> indices{0, 1, 2, 0, 2, 3};
    if (!writeBinaryArray(bin, frontPositions) ||
        !writeBinaryArray(bin, normals) ||
        !writeBinaryArray(bin, texcoords) ||
        !writeBinaryArray(bin, indices) ||
        !writeBinaryArray(bin, backPositions) ||
        !writeBinaryArray(bin, normals) ||
        !writeBinaryArray(bin, texcoords) ||
        !writeBinaryArray(bin, indices)) {
        outMessage = "failed to write alpha mask scene binary";
        return false;
    }
    bin.close();

    const std::filesystem::path gltfPath = directory / "alpha_mask.gltf";
    std::ofstream gltf(gltfPath);
    if (!gltf) {
        outMessage = "failed to open alpha mask glTF";
        return false;
    }

    gltf << R"json({
  "asset": { "version": "2.0", "generator": "MetallicRHITests" },
  "scene": 0,
  "scenes": [{ "nodes": [0] }],
  "nodes": [{ "mesh": 0, "name": "Alpha Mask Stack" }],
  "buffers": [{ "uri": "alpha_mask.bin", "byteLength": 304 }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 48, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 96, "byteLength": 32, "target": 34962 },
    { "buffer": 0, "byteOffset": 128, "byteLength": 24, "target": 34963 },
    { "buffer": 0, "byteOffset": 152, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 200, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 248, "byteLength": 32, "target": 34962 },
    { "buffer": 0, "byteOffset": 280, "byteLength": 24, "target": 34963 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0] },
    { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
    { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" },
    { "bufferView": 3, "componentType": 5125, "count": 6, "type": "SCALAR" },
    { "bufferView": 4, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, -0.1], "max": [1, 1, -0.1] },
    { "bufferView": 5, "componentType": 5126, "count": 4, "type": "VEC3" },
    { "bufferView": 6, "componentType": 5126, "count": 4, "type": "VEC2" },
    { "bufferView": 7, "componentType": 5125, "count": 6, "type": "SCALAR" }
  ],
  "samplers": [{ "magFilter": 9728, "minFilter": 9728, "wrapS": 10497, "wrapT": 10497 }],
  "images": [{ "uri": "alpha_mask.png", "name": "Alpha Mask" }],
  "textures": [{ "source": 0, "sampler": 0, "name": "Alpha Mask Texture" }],
  "materials": [
    {
      "name": "Masked Red",
      "alphaMode": "MASK",
      "alphaCutoff": 0.5,
      "doubleSided": )json"
         << (maskedDoubleSided ? "true" : "false")
         << R"json(,
      "emissiveFactor": [1.0, 0.0, 0.0],
      "pbrMetallicRoughness": {
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
        "baseColorTexture": { "index": 0 },
        "metallicFactor": 0.0,
        "roughnessFactor": 1.0
      }
    },
    {
      "name": "Blend Blue Downgrade",
      "alphaMode": "BLEND",
      "emissiveFactor": [0.0, 0.0, 1.0],
      "pbrMetallicRoughness": {
        "baseColorFactor": [0.0, 0.0, 1.0, )json"
         << backBlendAlpha
         << R"json(],
        "metallicFactor": 0.0,
        "roughnessFactor": 1.0
      }
    },
    {
      "name": "Blend Downgrade",
      "alphaMode": "BLEND",
      "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 0.5] }
    }
  ],
  "meshes": [
    {
      "name": "Alpha Mask Mesh",
      "primitives": [
        { "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }, "indices": 3, "material": 0 },
        { "attributes": { "POSITION": 4, "NORMAL": 5, "TEXCOORD_0": 6 }, "indices": 7, "material": 1 }
      ]
    }
  ]
})json";
    gltf.close();

    outPath = gltfPath;
    outMessage.clear();
    return true;
}

bool writeTransmissionTextureScene(
    const std::filesystem::path& directory,
    std::filesystem::path& outPath,
    std::string& outMessage)
{
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) {
        outMessage = "failed to create transmission texture scene directory: " + error.message();
        return false;
    }

    const std::array<std::pair<const char*, uint32_t>, 4> textures{
        std::pair<const char*, uint32_t>{"transmission_zero.png", packRgba8(0, 255, 255, 255)},
        std::pair<const char*, uint32_t>{"thickness_half.png", packRgba8(255, 128, 255, 255)},
        std::pair<const char*, uint32_t>{"diffuse_transmission_zero.png", packRgba8(255, 255, 255, 0)},
        std::pair<const char*, uint32_t>{"diffuse_transmission_color.png", packRgba8(64, 128, 255, 255)},
    };
    for (const auto& texture : textures) {
        std::array<uint32_t, 4> pixels{};
        for (uint32_t& pixel : pixels) {
            pixel = texture.second;
        }
        const auto* bytes = reinterpret_cast<const uint8_t*>(pixels.data());
        if (!saveRgba8Png(directory / texture.first, bytes, 2, 2, outMessage)) {
            return false;
        }
    }

    const std::filesystem::path binPath = directory / "transmission_textures.bin";
    std::ofstream bin(binPath, std::ios::binary);
    if (!bin) {
        outMessage = "failed to open transmission texture scene binary";
        return false;
    }

    const std::array<float, 12> positions{
        -1.0f, -1.0f, 0.0f,
        1.0f, -1.0f, 0.0f,
        1.0f, 1.0f, 0.0f,
        -1.0f, 1.0f, 0.0f,
    };
    const std::array<float, 12> normals{
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const std::array<float, 8> texcoords{
        0.0f, 1.0f,
        1.0f, 1.0f,
        1.0f, 0.0f,
        0.0f, 0.0f,
    };
    const std::array<uint32_t, 6> indices{0, 1, 2, 0, 2, 3};
    if (!writeBinaryArray(bin, positions) ||
        !writeBinaryArray(bin, normals) ||
        !writeBinaryArray(bin, texcoords) ||
        !writeBinaryArray(bin, indices)) {
        outMessage = "failed to write transmission texture scene binary";
        return false;
    }
    bin.close();

    const std::filesystem::path gltfPath = directory / "transmission_textures.gltf";
    std::ofstream gltf(gltfPath);
    if (!gltf) {
        outMessage = "failed to open transmission texture glTF";
        return false;
    }

    gltf << R"json({
  "asset": { "version": "2.0", "generator": "MetallicRHITests" },
  "extensionsUsed": [
    "KHR_materials_transmission",
    "KHR_materials_volume",
    "KHR_materials_diffuse_transmission"
  ],
  "scene": 0,
  "scenes": [{ "nodes": [0] }],
  "nodes": [{ "mesh": 0, "name": "Transmission Texture Quad" }],
  "buffers": [{ "uri": "transmission_textures.bin", "byteLength": 152 }],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 48, "byteLength": 48, "target": 34962 },
    { "buffer": 0, "byteOffset": 96, "byteLength": 32, "target": 34962 },
    { "buffer": 0, "byteOffset": 128, "byteLength": 24, "target": 34963 }
  ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0] },
    { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3" },
    { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2" },
    { "bufferView": 3, "componentType": 5125, "count": 6, "type": "SCALAR" }
  ],
  "samplers": [{ "magFilter": 9728, "minFilter": 9728, "wrapS": 10497, "wrapT": 10497 }],
  "images": [
    { "uri": "transmission_zero.png", "name": "Transmission Zero" },
    { "uri": "thickness_half.png", "name": "Thickness Half" },
    { "uri": "diffuse_transmission_zero.png", "name": "Diffuse Transmission Zero" },
    { "uri": "diffuse_transmission_color.png", "name": "Diffuse Transmission Color" }
  ],
  "textures": [
    { "source": 0, "sampler": 0, "name": "Transmission Zero Texture" },
    { "source": 1, "sampler": 0, "name": "Thickness Half Texture" },
    { "source": 2, "sampler": 0, "name": "Diffuse Transmission Zero Texture" },
    { "source": 3, "sampler": 0, "name": "Diffuse Transmission Color Texture" }
  ],
  "materials": [
    {
      "name": "Texture Gated Red",
      "doubleSided": true,
      "pbrMetallicRoughness": {
        "baseColorFactor": [1.0, 0.0, 0.0, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 1.0
      },
      "extensions": {
        "KHR_materials_transmission": {
          "transmissionFactor": 1.0,
          "transmissionTexture": { "index": 0 }
        },
        "KHR_materials_volume": {
          "thicknessFactor": 0.8,
          "attenuationDistance": 4.0,
          "attenuationColor": [0.8, 0.9, 1.0],
          "thicknessTexture": { "index": 1 }
        },
        "KHR_materials_diffuse_transmission": {
          "diffuseTransmissionFactor": 1.0,
          "diffuseTransmissionColor": [1.0, 1.0, 1.0],
          "diffuseTransmissionTexture": { "index": 2 },
          "diffuseTransmissionColorTexture": { "index": 3 }
        }
      }
    }
  ],
  "meshes": [
    {
      "name": "Transmission Texture Mesh",
      "primitives": [
        { "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 }, "indices": 3, "material": 0 }
      ]
    }
  ]
})json";
    gltf.close();

    outPath = gltfPath;
    outMessage.clear();
    return true;
}

} // namespace metallic::tests::rg_test_detail

namespace metallic::tests::rg_core_tests {
namespace {

using namespace rg_test_detail;

class RenderGraphReflectionAPITest : public RHITest {
public:
    RenderGraphReflectionAPITest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_reflection_api";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::RenderPassReflection reflection;
        render::RenderGraphField& texture = reflection.addTextureInput("source", "Texture source")
            .texture2D(32, 16)
            .sampledRead()
            .bindlessSampledImage()
            .setOptional();
        texture.format = render::Format::RGBA8Unorm;

        render::RenderGraphField& buffer = reflection.addBufferOutput("data", "Buffer output")
            .buffer(64, 8)
            .storageReadWrite()
            .bindlessBuffer()
            .hostReadback();

        reflection.addTextureOutput("depth", "Depth output")
            .depthStencilWrite();

        const render::RenderGraphField* foundTexture =
            reflection.findField("source", render::RenderGraphFieldVisibility::Input);
        const render::RenderGraphField* foundBuffer =
            reflection.findField("data", render::RenderGraphFieldVisibility::Output);
        const render::RenderGraphField* foundDepth =
            reflection.findField("depth", render::RenderGraphFieldVisibility::Output);
        if (foundTexture == nullptr || foundBuffer == nullptr || foundDepth == nullptr) {
            return RHITestResult::fail("reflection did not preserve fields");
        }
        if (foundTexture->resourceType != render::RenderGraphResourceType::Texture2D ||
            foundTexture->access != render::RenderGraphResourceAccess::TextureSampleRead ||
            foundTexture->bindlessAccess != render::RenderGraphBindlessAccess::SampledImage ||
            foundTexture->width != 32 ||
            foundTexture->height != 16 ||
            !foundTexture->optional) {
            return RHITestResult::fail("texture field metadata was not preserved");
        }
        if (foundBuffer->resourceType != render::RenderGraphResourceType::Buffer ||
            foundBuffer->access != render::RenderGraphResourceAccess::BufferStorageReadWrite ||
            foundBuffer->bindlessAccess != render::RenderGraphBindlessAccess::Buffer ||
            foundBuffer->size != 64 ||
            foundBuffer->structureStride != 8 ||
            foundBuffer->memoryLocation != render::MemoryLocation::HostReadback) {
            return RHITestResult::fail("buffer field metadata was not preserved");
        }
        if (foundDepth->resourceType != render::RenderGraphResourceType::Texture2D ||
            foundDepth->access != render::RenderGraphResourceAccess::TextureDepthStencilWrite ||
            foundDepth->format != render::Format::D32Sfloat ||
            foundDepth->usage != render::TextureUsageBits::DepthStencilAttachment ||
            foundDepth->state != render::ResourceState::DepthStencilAttachment) {
            return RHITestResult::fail("depth field metadata was not preserved");
        }

        return RHITestResult::pass();
    }
};

class RenderGraphPassKindTest : public RHITest {
public:
    RenderGraphPassKindTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_pass_kind";
    }

    RHITestResult run(RHITestContext&) override
    {
        const std::unique_ptr<render::RenderGraphPass> triangle =
            render::createRenderGraphPass("TriangleRasterPass");
        const std::unique_ptr<render::RenderGraphPass> copy =
            render::createRenderGraphPass("CopyColorPass");
        const std::unique_ptr<render::RenderGraphPass> bufferWrite =
            render::createRenderGraphPass("RenderGraphBufferWritePass");
        const std::unique_ptr<render::RenderGraphPass> pathTrace =
            render::createRenderGraphPass("ScenePathTracePass");
        const std::unique_ptr<render::RenderGraphPass> rtxdi =
            render::createRenderGraphPass("SceneRTXDIPass");
        const std::unique_ptr<render::RenderGraphPass> rtxdiConfidence =
            render::createRenderGraphPass("RTXDIConfidencePass");
        const std::unique_ptr<render::RenderGraphPass> rtxdiComposite =
            render::createRenderGraphPass("RTXDICompositePass");
        const std::unique_ptr<render::RenderGraphPass> materialVisualization =
            render::createRenderGraphPass("SceneMaterialVisualizationPass");
        const std::unique_ptr<render::RenderGraphPass> gpuDrivenPreview =
            render::createRenderGraphPass("VisibilityBufferPass");
        const std::unique_ptr<render::RenderGraphPass> gpuDrivenStreamAsset =
            render::createRenderGraphPass("GPUDrivenStreamAssetPass");
        const std::unique_ptr<render::RenderGraphPass> nrdDenoise =
            render::createRenderGraphPass("NRDDenoisePass");
        const std::unique_ptr<render::RenderGraphPass> streamlineDlssSr =
            render::createRenderGraphPass("StreamlineDLSSSRPass");
        const std::unique_ptr<render::RenderGraphPass> streamlineDlssRr =
            render::createRenderGraphPass("StreamlineDLSSRRPass");

        if (triangle == nullptr ||
            copy == nullptr ||
            bufferWrite == nullptr ||
            pathTrace == nullptr ||
            rtxdi == nullptr ||
            rtxdiConfidence == nullptr ||
            rtxdiComposite == nullptr ||
            materialVisualization == nullptr ||
            gpuDrivenPreview == nullptr ||
            gpuDrivenStreamAsset == nullptr ||
            nrdDenoise == nullptr ||
            streamlineDlssSr == nullptr ||
            streamlineDlssRr == nullptr) {
            return RHITestResult::fail("failed to create built-in render graph passes");
        }
        if (triangle->kind() != render::RenderGraphPassKind::Raster ||
            triangle->queueType() != render::QueueType::Graphics) {
            return RHITestResult::fail("TriangleRasterPass is not classified as Raster/Graphics");
        }
        if (copy->kind() != render::RenderGraphPassKind::Unsafe ||
            copy->queueType() != render::QueueType::Copy) {
            return RHITestResult::fail("CopyColorPass is not classified as Unsafe/Copy");
        }
        if (bufferWrite->kind() != render::RenderGraphPassKind::Compute ||
            bufferWrite->queueType() != render::QueueType::Compute) {
            return RHITestResult::fail("RenderGraphBufferWritePass is not classified as Compute/Compute");
        }
        if (pathTrace->kind() != render::RenderGraphPassKind::Compute ||
            pathTrace->queueType() != render::QueueType::Compute) {
            return RHITestResult::fail("ScenePathTracePass is not classified as Compute/Compute");
        }
        pathTrace->setProperties({{"traversalBackend", "rayPipeline"}, {"bsdf", "openpbr"}, {"cacheMode", "off"}});
        if (pathTrace->kind() != render::RenderGraphPassKind::RayTracing ||
            pathTrace->queueType() != render::QueueType::Compute) {
            return RHITestResult::fail("Experimental ScenePathTracePass must use RayTracing access scopes on a compute-capable queue");
        }
        pathTrace->setProperties({});
        if (rtxdi->kind() != render::RenderGraphPassKind::Compute ||
            rtxdi->queueType() != render::QueueType::Compute) {
            return RHITestResult::fail("SceneRTXDIPass is not classified as Compute/Compute");
        }
        if (rtxdiConfidence->kind() != render::RenderGraphPassKind::Compute ||
            rtxdiConfidence->queueType() != render::QueueType::Compute) {
            return RHITestResult::fail("RTXDIConfidencePass is not classified as Compute/Compute");
        }
        if (rtxdiComposite->kind() != render::RenderGraphPassKind::Compute ||
            rtxdiComposite->queueType() != render::QueueType::Compute) {
            return RHITestResult::fail("RTXDICompositePass is not classified as Compute/Compute");
        }
        if (materialVisualization->kind() != render::RenderGraphPassKind::Compute ||
            materialVisualization->queueType() != render::QueueType::Compute) {
            return RHITestResult::fail("SceneMaterialVisualizationPass is not classified as Compute/Compute");
        }
        if (gpuDrivenPreview->kind() != render::RenderGraphPassKind::Unsafe ||
            gpuDrivenPreview->queueType() != render::QueueType::Graphics) {
            return RHITestResult::fail("VisibilityBufferPass is not classified as Unsafe/Graphics");
        }
        if (gpuDrivenStreamAsset->kind() != render::RenderGraphPassKind::Unsafe ||
            gpuDrivenStreamAsset->queueType() != render::QueueType::Graphics) {
            return RHITestResult::fail("GPUDrivenStreamAssetPass is not classified as Unsafe/Graphics");
        }
        if (nrdDenoise->kind() != render::RenderGraphPassKind::Compute ||
            nrdDenoise->queueType() != render::QueueType::Compute) {
            return RHITestResult::fail("NRDDenoisePass is not classified as Compute/Compute");
        }
        if (streamlineDlssRr->kind() != render::RenderGraphPassKind::Unsafe ||
            streamlineDlssRr->queueType() != render::QueueType::Graphics) {
            return RHITestResult::fail("StreamlineDLSSRRPass is not classified as Unsafe/Graphics");
        }
        if (streamlineDlssSr->kind() != render::RenderGraphPassKind::Unsafe ||
            streamlineDlssSr->queueType() != render::QueueType::Graphics) {
            return RHITestResult::fail("StreamlineDLSSSRPass is not classified as Unsafe/Graphics");
        }

        bool foundTriangle = false;
        bool foundCopy = false;
        bool foundBufferWrite = false;
        bool foundPathTrace = false;
        bool foundRtxdi = false;
        bool foundRtxdiConfidence = false;
        bool foundRtxdiComposite = false;
        bool foundMaterialVisualization = false;
        bool foundGPUDrivenPreview = false;
        bool foundGPUDrivenStreamAsset = false;
        bool foundNrdDenoise = false;
        bool foundStreamlineDlssSr = false;
        bool foundStreamlineDlssRr = false;
        for (const render::RenderGraphPassInfo& passInfo : render::listRenderGraphPassTypes()) {
            if (passInfo.type == "TriangleRasterPass") {
                foundTriangle = passInfo.kind == render::RenderGraphPassKind::Raster &&
                    passInfo.queueType == render::QueueType::Graphics;
            } else if (passInfo.type == "CopyColorPass") {
                foundCopy = passInfo.kind == render::RenderGraphPassKind::Unsafe &&
                    passInfo.queueType == render::QueueType::Copy;
            } else if (passInfo.type == "RenderGraphBufferWritePass") {
                foundBufferWrite = passInfo.kind == render::RenderGraphPassKind::Compute &&
                    passInfo.queueType == render::QueueType::Compute;
            } else if (passInfo.type == "ScenePathTracePass") {
                foundPathTrace = passInfo.kind == render::RenderGraphPassKind::Compute &&
                    passInfo.queueType == render::QueueType::Compute;
            } else if (passInfo.type == "SceneRTXDIPass") {
                foundRtxdi = passInfo.kind == render::RenderGraphPassKind::Compute &&
                    passInfo.queueType == render::QueueType::Compute;
            } else if (passInfo.type == "RTXDIConfidencePass") {
                foundRtxdiConfidence = passInfo.kind == render::RenderGraphPassKind::Compute &&
                    passInfo.queueType == render::QueueType::Compute;
            } else if (passInfo.type == "RTXDICompositePass") {
                foundRtxdiComposite = passInfo.kind == render::RenderGraphPassKind::Compute &&
                    passInfo.queueType == render::QueueType::Compute;
            } else if (passInfo.type == "SceneMaterialVisualizationPass") {
                foundMaterialVisualization = passInfo.kind == render::RenderGraphPassKind::Compute &&
                    passInfo.queueType == render::QueueType::Compute;
            } else if (passInfo.type == "VisibilityBufferPass") {
                foundGPUDrivenPreview = passInfo.kind == render::RenderGraphPassKind::Unsafe &&
                    passInfo.queueType == render::QueueType::Graphics;
            } else if (passInfo.type == "GPUDrivenStreamAssetPass") {
                foundGPUDrivenStreamAsset = passInfo.kind == render::RenderGraphPassKind::Unsafe &&
                    passInfo.queueType == render::QueueType::Graphics;
            } else if (passInfo.type == "NRDDenoisePass") {
                foundNrdDenoise = passInfo.kind == render::RenderGraphPassKind::Compute &&
                    passInfo.queueType == render::QueueType::Compute;
            } else if (passInfo.type == "StreamlineDLSSRRPass") {
                foundStreamlineDlssRr = passInfo.kind == render::RenderGraphPassKind::Unsafe &&
                    passInfo.queueType == render::QueueType::Graphics;
            } else if (passInfo.type == "StreamlineDLSSSRPass") {
                foundStreamlineDlssSr = passInfo.kind == render::RenderGraphPassKind::Unsafe &&
                    passInfo.queueType == render::QueueType::Graphics;
            }
        }
        if (!foundTriangle ||
            !foundCopy ||
            !foundBufferWrite ||
            !foundPathTrace ||
            !foundRtxdi ||
            !foundRtxdiConfidence ||
            !foundRtxdiComposite ||
            !foundMaterialVisualization ||
            !foundGPUDrivenPreview ||
            !foundGPUDrivenStreamAsset ||
            !foundNrdDenoise ||
            !foundStreamlineDlssSr ||
            !foundStreamlineDlssRr) {
            return RHITestResult::fail("RenderGraphPassInfo did not preserve pass kind metadata");
        }

        return RHITestResult::pass();
    }
};

class RenderGraphDLSSRRMotionVectorContractTest : public RHITest {
public:
    RenderGraphDLSSRRMotionVectorContractTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_dlss_rr_motion_vector_contract";
    }

    RHITestResult run(RHITestContext&) override
    {
        std::unique_ptr<render::RenderGraphPass> pathTrace =
            render::createRenderGraphPass("ScenePathTracePass");
        std::unique_ptr<render::RenderGraphPass> streamlineDlssSr =
            render::createRenderGraphPass("StreamlineDLSSSRPass");
        std::unique_ptr<render::RenderGraphPass> streamlineDlssRr =
            render::createRenderGraphPass("StreamlineDLSSRRPass");
        if (pathTrace == nullptr || streamlineDlssSr == nullptr || streamlineDlssRr == nullptr) {
            return RHITestResult::fail("failed to create Streamline DLSS motion-vector passes");
        }

        render::RenderGraphProperties pathTraceProperties = render::RenderGraphProperties::object();
        pathTraceProperties["exportDenoiserGuides"] = true;
        pathTrace->setProperties(std::move(pathTraceProperties));

        const render::RenderGraphCompileContext reflectContext{};
        const render::RenderPassReflection pathTraceReflection = pathTrace->reflect(reflectContext);
        const render::RenderPassReflection streamlineSrReflection = streamlineDlssSr->reflect(reflectContext);
        const render::RenderPassReflection streamlineReflection = streamlineDlssRr->reflect(reflectContext);
        for (const auto* reflection : {&streamlineSrReflection, &streamlineReflection}) {
            for (const auto& field : reflection->fields()) {
                if (field.visibility == render::RenderGraphFieldVisibility::Input &&
                    !render::hasFlag(field.usage, render::TextureUsageBits::Sampled)) {
                    return RHITestResult::fail("NGX inputs must allow sampling and shader-read layouts");
                }
            }
        }
        const render::RenderGraphField* pathTraceMotionVectors = pathTraceReflection.findField(
            "motionVectors",
            render::RenderGraphFieldVisibility::Output);
        const render::RenderGraphField* streamlineMotionVectors = streamlineReflection.findField(
            "motionVectors",
            render::RenderGraphFieldVisibility::Input);
        const render::RenderGraphField* streamlineSrMotionVectors = streamlineSrReflection.findField(
            "motionVectors",
            render::RenderGraphFieldVisibility::Input);
        const render::RenderGraphField* pathTraceDepth = pathTraceReflection.findField(
            "depth",
            render::RenderGraphFieldVisibility::Output);
        const render::RenderGraphField* streamlineSrDepth = streamlineSrReflection.findField(
            "depth",
            render::RenderGraphFieldVisibility::Input);
        if (pathTraceMotionVectors == nullptr ||
            pathTraceMotionVectors->format != render::Format::RG16Sfloat) {
            return RHITestResult::fail(
                "ScenePathTracePass motionVectors output must use RG16Sfloat");
        }
        if (streamlineMotionVectors == nullptr ||
            streamlineMotionVectors->format != render::Format::RG16Sfloat) {
            return RHITestResult::fail(
                "StreamlineDLSSRRPass motionVectors input must use RG16Sfloat");
        }
        if (streamlineSrMotionVectors == nullptr ||
            streamlineSrMotionVectors->format != render::Format::RG16Sfloat) {
            return RHITestResult::fail(
                "StreamlineDLSSSRPass motionVectors input must use RG16Sfloat");
        }
        if (pathTraceDepth == nullptr ||
            pathTraceDepth->format != render::Format::R32Sfloat ||
            streamlineSrDepth == nullptr ||
            streamlineSrDepth->format != render::Format::R32Sfloat ||
            !render::hasFlag(streamlineSrDepth->usage, render::TextureUsageBits::Sampled)) {
            return RHITestResult::fail(
                "ScenePathTracePass and StreamlineDLSSSRPass must share sampled R32Sfloat depth staging data");
        }

        return RHITestResult::pass();
    }
};


bool hasRuntimeSetting(
    const render::RenderGraphPass& pass,
    const std::string& key,
    render::RenderGraphRuntimeSettingType type,
    bool requireHistoryInvalidation = false,
    bool requireGraphRebuild = false)
{
    const std::vector<render::RenderGraphRuntimeSetting> settings = pass.runtimeSettings();
    for (const render::RenderGraphRuntimeSetting& setting : settings) {
        if (setting.key == key &&
            setting.type == type &&
            (!requireHistoryInvalidation || setting.invalidateHistory) &&
            (!requireGraphRebuild || setting.rebuildGraph)) {
            return true;
        }
    }
    return false;
}

bool hasBoolRuntimeSetting(
    const render::RenderGraphPass& pass,
    const std::string& key,
    bool requireHistoryInvalidation = false)
{
    return hasRuntimeSetting(
        pass,
        key,
        render::RenderGraphRuntimeSettingType::Bool,
        requireHistoryInvalidation);
}

class RenderGraphRuntimeSettingsDeclarationTest : public RHITest {
public:
    RenderGraphRuntimeSettingsDeclarationTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_runtime_settings_declarations";
    }

    RHITestResult run(RHITestContext&) override
    {
        const std::unique_ptr<render::RenderGraphPass> pathTrace =
            render::createRenderGraphPass("ScenePathTracePass");
        const std::unique_ptr<render::RenderGraphPass> rtxdi =
            render::createRenderGraphPass("SceneRTXDIPass");
        const std::unique_ptr<render::RenderGraphPass> nrdDenoise =
            render::createRenderGraphPass("NRDDenoisePass");
        const std::unique_ptr<render::RenderGraphPass> materialVisualization =
            render::createRenderGraphPass("SceneMaterialVisualizationPass");
        const std::unique_ptr<render::RenderGraphPass> gpuDrivenPreview =
            render::createRenderGraphPass("VisibilityBufferPass");
        const std::unique_ptr<render::RenderGraphPass> gpuDrivenStreamAsset =
            render::createRenderGraphPass("GPUDrivenStreamAssetPass");
        const std::unique_ptr<render::RenderGraphPass> streamlineDlssSr =
            render::createRenderGraphPass("StreamlineDLSSSRPass");
        const std::unique_ptr<render::RenderGraphPass> streamlineDlssRr =
            render::createRenderGraphPass("StreamlineDLSSRRPass");
        if (pathTrace == nullptr ||
            rtxdi == nullptr ||
            nrdDenoise == nullptr ||
            materialVisualization == nullptr ||
            gpuDrivenPreview == nullptr ||
            gpuDrivenStreamAsset == nullptr ||
            streamlineDlssSr == nullptr ||
            streamlineDlssRr == nullptr) {
            return RHITestResult::fail("failed to create passes for runtime settings declaration test");
        }
        for (const char* type : {"VirtualShadowMapPass", "VirtualShadowMapLightsPass"}) {
            auto pass = render::createRenderGraphPass(type);
            if (!pass) { return RHITestResult::fail(std::string("Missing VSM pass: ") + type); }
            const auto settings = pass->runtimeSettings();
            const auto control = std::find_if(settings.begin(), settings.end(), [](const auto& setting) {
                return setting.key == "benchmarkProjectionStatistics";
            });
            if (control == settings.end() || control->type != render::RenderGraphRuntimeSettingType::Bool ||
                control->defaultValue != false || !control->label.contains("Regressed; Repro Only")) {
                return RHITestResult::fail(std::string(type) + " must label Projection statistics as a default-off reproduction control");
            }
        }
        if (!hasBoolRuntimeSetting(*pathTrace, "flipBitangent")) {
            return RHITestResult::fail("ScenePathTracePass missing Bool runtime setting flipBitangent");
        }
        const auto pathControls = pathTrace->runtimeSettings();
        const render::RenderGraphProperties expectedPathDefaults{
                 {"samples", 1}, {"maxDepth", 12}, {"cacheMode", "sharc"},
                 {"sharc.queryMinDepth", 1}, {"sharc.updateMaxDepth", 12}};
        for (const auto& [key, value] : expectedPathDefaults.items()) {
            const auto setting = std::find_if(pathControls.begin(), pathControls.end(), [&](const auto& control) {
                return control.key == key && control.defaultValue == value;
            });
            if (setting == pathControls.end()) {
                return RHITestResult::fail("Path tracing default budget mismatch: " + key);
            }
        }
        if (!hasRuntimeSetting(
                *pathTrace,
                "debugView",
                render::RenderGraphRuntimeSettingType::Enum,
                true)) {
            return RHITestResult::fail("ScenePathTracePass missing history-invalidating debugView enum");
        }
        for (const char* key : {
                 "debugDisableNormalMap",
                 "debugForceGeometryNormal",
                 "debugDisableMaterialTextures",
                 "debugDisableDirectLighting",
                 "debugUseOpaqueShadows",
                 "debugDisableShadows",
                 "debugDisableVolumeAttenuation",
                 "debugDisableTransmission",
             }) {
            if (!hasBoolRuntimeSetting(*pathTrace, key, true)) {
                return RHITestResult::fail(
                    std::string("ScenePathTracePass missing history-invalidating debug Bool setting ") + key);
            }
        }
        if (!hasBoolRuntimeSetting(*rtxdi, "temporalReuse") ||
            !hasBoolRuntimeSetting(*rtxdi, "spatialReuse") ||
            !hasBoolRuntimeSetting(*rtxdi, "initialVisibility") ||
            !hasBoolRuntimeSetting(*rtxdi, "animateLights")) {
            return RHITestResult::fail("SceneRTXDIPass missing ReSTIR DI Bool runtime settings");
        }
        if (!hasBoolRuntimeSetting(*nrdDenoise, "relaxAntiFirefly")) {
            return RHITestResult::fail("NRDDenoisePass missing RELAX runtime settings");
        }
        if (!hasBoolRuntimeSetting(*nrdDenoise, "relaxConfidenceInputs")) {
            return RHITestResult::fail("NRDDenoisePass missing RELAX confidence setting");
        }
        if (!hasBoolRuntimeSetting(*materialVisualization, "flipBitangent")) {
            return RHITestResult::fail("SceneMaterialVisualizationPass missing Bool runtime setting flipBitangent");
        }
        for (const auto* pass : {pathTrace.get(), materialVisualization.get(), rtxdi.get()}) {
            for (const char* key : {"lodPixelError", "lodBias", "rtOffscreenErrorScale", "rtLodHysteresis"}) {
                const auto controls = pass->runtimeSettings();
                const auto found = std::find_if(controls.begin(), controls.end(), [&](const auto& control) {
                    return control.key == key && control.type == render::RenderGraphRuntimeSettingType::Float &&
                        !control.rebuildGraph && !control.invalidateHistory;
                });
                if (found == controls.end()) {
                    return RHITestResult::fail(std::string("Ray passes must expose runtime-only LOD control ") + key);
                }
            }
        }
        const auto hasRayLODControls = [](const render::RenderGraphPass& pass) {
            const auto controls = pass.runtimeSettings();
            for (const auto& [key, value, minimum, maximum] : {
                     std::tuple{"rtOffscreenErrorScale", 2.0f, 1.0f, 16.0f},
                     std::tuple{"rtLodHysteresis", .2f, 0.0f, .9f}}) {
                const auto found = std::find_if(controls.begin(), controls.end(), [&](const auto& control) {
                    return control.key == key && control.type == render::RenderGraphRuntimeSettingType::Float &&
                        control.defaultValue == value && control.minValue == minimum && control.maxValue == maximum &&
                        !control.rebuildGraph && !control.invalidateHistory;
                });
                if (found == controls.end()) { return false; }
            }
            return true;
        };
        for (const char* name : {"SceneAccelerationStructurePass", "SceneRayQueryVisualizationPass"}) {
            auto pass = render::createRenderGraphPass(name);
            if (!pass || !hasRayLODControls(*pass)) {
                return RHITestResult::fail(std::string(name) + " missing RT LOD controls");
            }
        }
        for (const char* name : {"VisibilityBufferPass", "GPUDrivenStreamAssetPass"}) {
            auto pass = render::createRenderGraphPass(name);
            if (!pass || hasRayLODControls(*pass)) {
                return RHITestResult::fail(std::string(name) + " exposed inactive RT LOD controls");
            }
            pass->setProperties({{"enableClusterRtx", true}});
            if (!hasRayLODControls(*pass)) {
                return RHITestResult::fail(std::string(name) + " did not expose RT LOD controls for its CLAS producer");
            }
        }
        if (!hasRuntimeSetting(*gpuDrivenPreview, "visualization",
                render::RenderGraphRuntimeSettingType::Enum, false, false)) {
            return RHITestResult::fail("VisibilityBufferPass must expose runtime-only visualization");
        }
        const auto visibilitySubsystems = gpuDrivenPreview->requiredSubsystems();
        if (std::find(visibilitySubsystems.begin(), visibilitySubsystems.end(),
                render::EnvironmentLightingSubsystem::kSubsystemId) != visibilitySubsystems.end()) {
            return RHITestResult::fail("VisibilityBufferPass must not require environment lighting");
        }
        if (!hasBoolRuntimeSetting(*gpuDrivenPreview, "instanceFrustumCull") ||
            !hasBoolRuntimeSetting(*gpuDrivenPreview, "instanceHzbCull") ||
            !hasBoolRuntimeSetting(*gpuDrivenPreview, "meshletFrustumCull") ||
            !hasBoolRuntimeSetting(*gpuDrivenPreview, "meshletNormalConeCull") ||
            !hasBoolRuntimeSetting(*gpuDrivenPreview, "freezeCullingCamera")) {
            return RHITestResult::fail("VisibilityBufferPass missing visibility culling runtime settings");
        }
        for (const auto* pass : {gpuDrivenPreview.get(), gpuDrivenStreamAsset.get()}) {
            if (!hasBoolRuntimeSetting(*pass, "autoLod") ||
                !hasRuntimeSetting(*pass, "lodPixelError", render::RenderGraphRuntimeSettingType::Float, false, false) ||
                !hasRuntimeSetting(*pass, "lodBias", render::RenderGraphRuntimeSettingType::Float, false, false) ||
                !hasRuntimeSetting(*pass, "lodLevel", render::RenderGraphRuntimeSettingType::Int, false, false)) {
                return RHITestResult::fail("Visibility and stream asset passes must expose the shared runtime-only LOD controls");
            }
        }
        if (!hasRuntimeSetting(
                *streamlineDlssSr,
                "mode",
                render::RenderGraphRuntimeSettingType::Enum,
                true,
                true)) {
            return RHITestResult::fail(
                "StreamlineDLSSSRPass mode must invalidate history and rebuild the graph");
        }
        if (!hasRuntimeSetting(
                *streamlineDlssRr,
                "mode",
                render::RenderGraphRuntimeSettingType::Enum,
                true,
                true)) {
            return RHITestResult::fail(
                "StreamlineDLSSRRPass mode must invalidate history and rebuild the graph");
        }
        return RHITestResult::pass();
    }
};

class RenderGraphRuntimeRebuildDirtyTest : public RHITest {
public:
    RenderGraphRuntimeRebuildDirtyTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_runtime_rebuild_dirty";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::RenderGraphProperties staticProperties = render::RenderGraphProperties::object();
        staticProperties["mode"] = "Balanced";

        render::RenderGraph graph;
        render::RenderGraphNode* node = graph.addNode(
            "StreamlineDLSSRRPass",
            "DLSSRR",
            std::move(staticProperties));
        if (node == nullptr) {
            return RHITestResult::fail("failed to create Streamline DLSS-RR runtime dirty test node");
        }

        graph.clearDirty();
        if (!graph.setNodeRuntimeProperty(node->id, "camera.fovDegrees", 55.0f)) {
            return RHITestResult::fail("failed to set ordinary DLSS-RR runtime property");
        }
        if (graph.dirty()) {
            return RHITestResult::fail("ordinary DLSS-RR runtime property unexpectedly dirtied graph");
        }

        if (!graph.setNodeRuntimeProperty(node->id, "mode", "Balanced")) {
            return RHITestResult::fail("failed to set same-effective DLSS-RR runtime mode");
        }
        if (graph.dirty()) {
            return RHITestResult::fail("same-effective DLSS-RR runtime mode unexpectedly dirtied graph");
        }

        if (!graph.setNodeRuntimeProperty(node->id, "mode", "Quality")) {
            return RHITestResult::fail("failed to set DLSS-RR runtime mode through single-property API");
        }
        if (!graph.dirty()) {
            return RHITestResult::fail("single-property DLSS-RR mode change did not dirty graph");
        }

        graph.clearDirty();
        if (!graph.setNodeRuntimeProperty(node->id, "mode", "Quality")) {
            return RHITestResult::fail("failed to repeat DLSS-RR runtime mode through single-property API");
        }
        if (graph.dirty()) {
            return RHITestResult::fail("repeating the same DLSS-RR runtime mode dirtied graph");
        }

        render::RenderGraphProperties runtimeProperties = node->runtimeProperties;
        runtimeProperties["mode"] = "Performance";
        if (!graph.setNodeRuntimeProperties(node->id, runtimeProperties)) {
            return RHITestResult::fail("failed to set DLSS-RR runtime mode through bulk API");
        }
        if (!graph.dirty()) {
            return RHITestResult::fail("bulk DLSS-RR mode change did not dirty graph");
        }

        graph.clearDirty();
        if (!graph.setNodeRuntimeProperties(node->id, runtimeProperties)) {
            return RHITestResult::fail("failed to repeat DLSS-RR runtime properties through bulk API");
        }
        if (graph.dirty()) {
            return RHITestResult::fail("repeating same-effective bulk runtime properties dirtied graph");
        }

        runtimeProperties.erase("mode");
        if (!graph.setNodeRuntimeProperties(node->id, std::move(runtimeProperties))) {
            return RHITestResult::fail("failed to remove DLSS-RR runtime mode overlay");
        }
        if (!graph.dirty()) {
            return RHITestResult::fail("removing DLSS-RR mode overlay did not dirty graph");
        }

        graph.clearDirty();
        render::RenderGraphProperties overlayWithoutMode = node->runtimeProperties;
        if (!graph.setNodeRuntimeProperties(node->id, std::move(overlayWithoutMode))) {
            return RHITestResult::fail("failed to repeat DLSS-RR runtime properties without mode overlay");
        }
        if (graph.dirty()) {
            return RHITestResult::fail("same-effective removed DLSS-RR mode overlay dirtied graph");
        }

        return RHITestResult::pass();
    }
};

class RenderGraphSerializationTest : public RHITest {
public:
    RenderGraphSerializationTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_json_roundtrip";
    }

    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraph graph = render::RenderGraph::createDefaultTriangleGraph();
        render::RenderGraphNode* node = graph.findNode("Triangle");
        if (node == nullptr) {
            return RHITestResult::fail("default graph did not create Triangle node");
        }
        graph.setNodePosition(node->id, 123.0f, 456.0f);
        graph.clearDirty();
        if (!graph.setNodeRuntimeProperty(node->id, "runtimeOnlySentinel", 42) ||
            !graph.setNodeRuntimeProperty(node->id, "camera.eye", {1.0f, 2.0f, 3.0f})) {
            return RHITestResult::fail("setNodeRuntimeProperty failed");
        }
        if (graph.dirty()) {
            return RHITestResult::fail("runtime property update unexpectedly marked graph dirty");
        }
        if (!node->runtimeProperties.is_object() ||
            !node->runtimeProperties.contains("camera") ||
            !node->runtimeProperties["camera"].contains("eye")) {
            return RHITestResult::fail("nested runtime property was not stored as an overlay object");
        }

        const std::string json = render::serializeRenderGraphToString(graph);
        if (json.find("runtimeOnlySentinel") != std::string::npos ||
            json.find("runtimeProperties") != std::string::npos) {
            return RHITestResult::fail("runtime properties leaked into serialized graph JSON");
        }
        render::RenderGraph loaded;
        std::string message;
        if (!render::deserializeRenderGraphFromString(json, loaded, message)) {
            return RHITestResult::fail(message);
        }

        if (loaded.nodes().size() != 1 || loaded.edges().size() != 0 || loaded.outputs().size() != 1) {
            return RHITestResult::fail("round-trip changed graph topology");
        }
        const render::RenderGraphNode* loadedNode = loaded.findNode("Triangle");
        if (loadedNode == nullptr ||
            loadedNode->type != "TriangleRasterPass" ||
            loadedNode->uiX != 123.0f ||
            loadedNode->uiY != 456.0f) {
            return RHITestResult::fail("round-trip changed node data");
        }
        if (loaded.firstOutputName() != "Triangle.color") {
            return RHITestResult::fail("round-trip changed marked output");
        }

        if (!loadedNode->runtimeProperties.empty()) {
            return RHITestResult::fail("round-trip restored runtime overlay from JSON");
        }
        if (!graph.setNodeProperties(node->id, node->properties) || !graph.dirty()) {
            return RHITestResult::fail("static property update did not mark graph dirty");
        }

        auto incomplete = nlohmann::json::parse(json);
        incomplete["outputs"] = nlohmann::json::array();
        render::RenderGraph draft;
        if (render::deserializeRenderGraphFromString(incomplete.dump(), draft, message) ||
            !render::deserializeRenderGraphFromString(incomplete.dump(), draft, message,
                render::RenderGraphLoadMode::Draft) ||
            draft.validate(message) || draft.findNode("Triangle") == nullptr) {
            return RHITestResult::fail("a draft without an output must be editable but not executable");
        }
        for (const nlohmann::json& patch : {
                nlohmann::json{{"position", {{"x", 1e100}}}},
                nlohmann::json{{"id", 0x100000001ULL}},
                nlohmann::json{{"properties", nlohmann::json::array()}}}) {
            auto invalid = incomplete;
            invalid["nodes"][0].update(patch);
            if (render::deserializeRenderGraphFromString(invalid.dump(), draft, message,
                    render::RenderGraphLoadMode::Draft) || draft.nodes().front().uiX != 123.0f) {
                return RHITestResult::fail("invalid node data replaced the editable draft");
            }
        }
        incomplete["nodes"].push_back(incomplete["nodes"].front());
        if (render::deserializeRenderGraphFromString(incomplete.dump(), draft, message,
                render::RenderGraphLoadMode::Draft) || draft.nodes().size() != 1) {
            return RHITestResult::fail("duplicate draft node replaced the open document");
        }
        incomplete = nlohmann::json::parse(json);
        incomplete["outputs"] = {"Absent.color"};
        if (render::deserializeRenderGraphFromString(incomplete.dump(), draft, message,
                render::RenderGraphLoadMode::Draft)) {
            return RHITestResult::fail("invalid output reference accepted in a draft");
        }

        const std::string legacyJson = R"json({
            "version": 1,
            "name": "LegacyMissingEdgeIds",
            "nodes": [
                {
                    "id": 1,
                    "name": "PathTrace",
                    "type": "ScenePathTracePass",
                    "properties": {
                        "exportDenoiserGuides": true
                    }
                },
                {
                    "id": 2,
                    "name": "DLSSRR",
                    "type": "StreamlineDLSSRRPass",
                    "properties": {}
                }
            ],
            "edges": [
                {"src": "PathTrace.color", "dst": "DLSSRR.inputColor"},
                {"src": "PathTrace.albedo", "dst": "DLSSRR.albedo"},
                {"src": "PathTrace.specularAlbedo", "dst": "DLSSRR.specularAlbedo"},
                {"src": "PathTrace.normalRoughness", "dst": "DLSSRR.normalRoughness"},
                {"src": "PathTrace.motionVectors", "dst": "DLSSRR.motionVectors"},
                {"src": "PathTrace.linearDepth", "dst": "DLSSRR.linearDepth"},
                {"src": "PathTrace.specularHitDistance", "dst": "DLSSRR.specularHitDistance"}
            ],
            "outputs": [
                "DLSSRR.color"
            ]
        })json";
        render::RenderGraph legacyLoaded;
        if (!render::deserializeRenderGraphFromString(legacyJson, legacyLoaded, message)) {
            return RHITestResult::fail(message);
        }
        std::unordered_set<uint32_t> legacyEdgeIds;
        for (const render::RenderGraphEdge& edge : legacyLoaded.edges()) {
            if (edge.id == 0u || !legacyEdgeIds.insert(edge.id).second) {
                return RHITestResult::fail("legacy graph edges did not receive unique ids");
            }
        }
        if (legacyEdgeIds.size() != 7u) {
            return RHITestResult::fail("legacy graph changed edge count");
        }
        return RHITestResult::pass();
    }
};

class VisibilityBufferPassLegacyGraphTest : public RHITest {
public:
    VisibilityBufferPassLegacyGraphTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_visibility_buffer_pass_legacy_json";
    }

    RHITestResult run(RHITestContext&) override
    {
        const std::string legacyJson = R"json({
            "version": 1,
            "name": "SavedVisibilityGraph",
            "nodes": [{
                "id": 7,
                "name": "GPUDriven",
                "type": "GPUDrivenPreviewPass",
                "position": {"x": 12.0, "y": 34.0},
                "properties": {"mode": "baseColor", "freezeCullingCamera": true}
            }],
            "edges": [],
            "outputs": ["GPUDriven.color", "GPUDriven.visibility", "GPUDriven.depth"]
        })json";
        render::RenderGraph graph;
        std::string message;
        if (!render::deserializeRenderGraphFromString(legacyJson, graph, message)) {
            return RHITestResult::fail(message);
        }
        const render::RenderGraphNode* node = graph.findNode("GPUDriven");
        if (node == nullptr || node->id != 7u ||
            node->type != "VisibilityBufferPass" ||
            node->uiX != 12.0f || node->uiY != 34.0f ||
            node->properties.value("mode", "") != "baseColor" ||
            !node->properties.value("freezeCullingCamera", false) ||
            graph.outputs().size() != 3u ||
            graph.firstOutputName() != "GPUDriven.color") {
            return RHITestResult::fail("legacy visibility graph migration changed node data or output connections");
        }
        const std::string serialized = render::serializeRenderGraphToString(graph);
        if (serialized.find("GPUDrivenPreviewPass") != std::string::npos ||
            serialized.find("VisibilityBufferPass") == std::string::npos) {
            return RHITestResult::fail("migrated visibility graph did not serialize the canonical pass name");
        }
        render::RenderGraph reloaded;
        if (!render::deserializeRenderGraphFromString(serialized, reloaded, message) ||
            reloaded.findNode("GPUDriven") == nullptr ||
            reloaded.findNode("GPUDriven")->type != "VisibilityBufferPass") {
            return RHITestResult::fail("canonical visibility graph did not round-trip: " + message);
        }
        bool foundCanonical = false;
        for (const render::RenderGraphPassInfo& info : render::listRenderGraphPassTypes()) {
            if (info.type == "GPUDrivenPreviewPass") {
                return RHITestResult::fail("legacy visibility pass is still exposed in the editor registry");
            }
            foundCanonical = foundCanonical || info.type == "VisibilityBufferPass";
        }
        if (!foundCanonical || render::createRenderGraphPass("VisibilityBufferPass") == nullptr) {
            return RHITestResult::fail("VisibilityBufferPass is not registered");
        }
        return RHITestResult::pass();
    }
};

class RenderGraphLegacyAcronymPassNamesTest : public RHITest {
public:
    RenderGraphLegacyAcronymPassNamesTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_legacy_acronym_pass_names_json";
    }

    RHITestResult run(RHITestContext&) override
    {
        constexpr std::array aliases{
            std::pair{"SceneRtxdiPass", "SceneRTXDIPass"},
            std::pair{"RtxdiConfidencePass", "RTXDIConfidencePass"},
            std::pair{"RtxdiCompositePass", "RTXDICompositePass"},
            std::pair{"RtxcrMaterialSamplePass", "RTXCRMaterialSamplePass"},
            std::pair{"NrdDenoisePass", "NRDDenoisePass"},
            std::pair{"StreamlineDlssSrPass", "StreamlineDLSSSRPass"},
            std::pair{"StreamlineDlssRrPass", "StreamlineDLSSRRPass"},
            std::pair{"DlssNrPass", "DLSSNRPass"},
        };
        constexpr std::array sampleGraphs{
            "rtxdi_meet_mat.metallic_graph.json",
            "pathtracing_abeautiful_game_openpbr_dlss_sr.metallic_graph.json",
            "pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json",
            "pathtracing_abeautiful_game_openpbr_dlss_nr.metallic_graph.json",
        };
        std::array<bool, aliases.size()> covered{};
        for (size_t sampleIndex = 0; sampleIndex < sampleGraphs.size(); ++sampleIndex) {
            render::RenderGraph canonical;
            std::string message;
            const auto path = std::filesystem::path(PROJECT_SOURCE_DIR) /
                "Pipelines/Samples" / sampleGraphs[sampleIndex];
            if (!render::loadRenderGraphFromFile(path, canonical, message)) {
                return RHITestResult::fail("canonical sample graph did not load: " + message);
            }
            if (sampleIndex == 0) {
                // A node name may contain the old type verbatim. Only its type
                // should migrate; marked outputs still refer to its saved name.
                if (canonical.addNode("RTXCRMaterialSamplePass", "RtxcrMaterialSamplePass",
                        render::RenderGraphProperties{{"view", "chiang"}}, 12.0f, 34.0f) == nullptr ||
                    !canonical.markOutput("RtxcrMaterialSamplePass.color")) {
                    return RHITestResult::fail("failed to add the RTXCR legacy-name fixture");
                }
            }
            nlohmann::json expected = nlohmann::json::parse(render::serializeRenderGraphToString(canonical));
            expected["view"]["savedTypeSentinel"] = "SceneRtxdiPass";
            nlohmann::json legacy = expected;
            for (size_t nodeIndex = 0; nodeIndex < expected["nodes"].size(); ++nodeIndex) {
                auto& node = expected["nodes"][nodeIndex];
                for (size_t aliasIndex = 0; aliasIndex < aliases.size(); ++aliasIndex) {
                    const auto& [oldType, currentType] = aliases[aliasIndex];
                    if (node["type"] != currentType) {
                        continue;
                    }
                    covered[aliasIndex] = true;
                    node["properties"]["savedTypeSentinel"] = {
                        {"type", oldType}, {"values", {1, 2, 3}},
                    };
                    legacy["nodes"][nodeIndex] = node;
                    legacy["nodes"][nodeIndex]["type"] = oldType;
                    break;
                }
            }
            render::RenderGraph migrated;
            if (!render::deserializeRenderGraphFromString(legacy.dump(), migrated, message)) {
                return RHITestResult::fail("legacy acronym pass graph did not load: " + message);
            }
            const std::string serialized = render::serializeRenderGraphToString(migrated);
            if (nlohmann::json::parse(serialized) != expected) {
                return RHITestResult::fail(
                    "legacy pass migration changed graph data beyond the saved node types");
            }
            render::RenderGraph reloaded;
            if (!render::deserializeRenderGraphFromString(serialized, reloaded, message) ||
                nlohmann::json::parse(render::serializeRenderGraphToString(reloaded)) != expected) {
                return RHITestResult::fail("canonical acronym pass graph did not round-trip: " + message);
            }
        }
        if (std::find(covered.begin(), covered.end(), false) != covered.end()) {
            return RHITestResult::fail("legacy graph fixtures did not cover every renamed pass type");
        }
        const auto registeredTypes = render::listRenderGraphPassTypes();
        for (const auto& [oldType, currentType] : aliases) {
            if (std::any_of(registeredTypes.begin(), registeredTypes.end(), [&](const auto& info) {
                    return info.type == oldType;
                }) || render::createRenderGraphPass(oldType) != nullptr) {
                return RHITestResult::fail("legacy acronym pass type is exposed in the editor registry");
            }
            if (render::createRenderGraphPass(currentType) == nullptr) {
                return RHITestResult::fail("canonical acronym pass type is not registered");
            }
        }
        return RHITestResult::pass();
    }
};

class TestPathTraceSample final : public render::RenderSample {
public:
    TestPathTraceSample(std::string id, std::string scenePath, std::string previewOutput) :
        id_(std::move(id)),
        scenePath_(std::move(scenePath)),
        previewOutput_(std::move(previewOutput))
    {
    }

    std::string_view id() const override { return id_; }
    std::string_view name() const override { return "Test Path Trace Sample"; }
    std::string_view category() const override { return "PathTracing"; }
    std::string scenePath() const override { return scenePath_; }
    std::string graphPath() const override
    {
        return "Pipelines/Samples/pathtracing_meet_mat.metallic_graph.json";
    }
    std::vector<std::string> scenePathTargets() const override { return {"PathTrace"}; }
    std::string previewOutput() const override { return previewOutput_; }

private:
    std::string id_;
    std::string scenePath_;
    std::string previewOutput_;
};

class GPUDrivenSceneCatalogTest : public RHITest {
public:
    GPUDrivenSceneCatalogTest()
    {
        type = RHITestType::Validation;
        name = "gpu_driven_scene_catalog";
    }

    RHITestResult run(RHITestContext&) override
    {
        const auto scenes = render::listGPUDrivenSceneSamples();
        if (scenes.size() != 3 || scenes[0].name != "MiniZorah" || scenes[1].name != "ZorahFull" ||
            scenes[2].name != "Forest") {
            return RHITestResult::fail("GPUDriven scene selector must expose MiniZorah, ZorahFull and Forest only");
        }
        for (const auto& scene : scenes) {
            for (const auto& path : {std::filesystem::path(scene.scenePath),
                     std::filesystem::path(PROJECT_SOURCE_DIR) / scene.scenePath}) {
                const char* id = render::gpuDrivenSceneSampleIdForPath(path);
                if (!id || scene.id != id) {
                    return RHITestResult::fail("Relative/absolute File Open path selected the wrong scene preset");
                }
            }
#if defined(_WIN32)
            auto caseVariant = std::filesystem::path(PROJECT_SOURCE_DIR) / "aSSET" /
                std::filesystem::path(scene.scenePath).lexically_relative("Asset");
            const char* caseId = render::gpuDrivenSceneSampleIdForPath(caseVariant);
            if (!caseId || scene.id != caseId) {
                return RHITestResult::fail("Windows scene path matching must ignore filename case");
            }
#endif
            render::RenderSampleLoadResult loaded;
            std::string message;
            if (!render::loadBuiltInRenderSample(scene.id, loaded, message)) {
                return RHITestResult::fail(message);
            }
            const auto* vbuffer = loaded.graph.findNode("VBuffer");
            if (!vbuffer || loaded.desc.loadSceneInEditor ||
                vbuffer->properties.value("path", "") != scene.scenePath ||
                vbuffer->properties.value("autoBuildStreamAsset", true) ||
                !loaded.graph.viewProperties().contains("camera")) {
                return RHITestResult::fail("Scene preset must select metadata streaming, its own source and camera");
            }
            const bool full = scene.id == render::kGPUDrivenZorahFullSampleId;
            const char* expectedStream = full
                ? "Asset/ZorahFull/zorah_textured_public.v1.gltf.meshstream.bin"
                : (scene.id == render::kGPUDrivenForestSampleId
                    ? "Asset/MeshletCache/ForestCook/Forest.meshstream.bin"
                    : "Asset/MeshletCache/MiniZorahCook/MiniZorah.meshstream.bin");
            if (vbuffer->properties.value("maxResidentBytes", uint64_t(0)) !=
                    (full ? 3758096384ull : 536870912ull) ||
                vbuffer->properties.value("maxClasBytes", uint64_t(0)) !=
                    (full ? 2147483648ull : 268435456ull) ||
                vbuffer->properties.value("compactShadingAttributes", false) != full ||
                vbuffer->properties.value("streamAssetPath", "") != expectedStream) {
                return RHITestResult::fail("Scene switch must load the matching cook, attribute layout and budgets");
            }
        }
        if (render::gpuDrivenSceneSampleIdForPath({}) ||
            render::gpuDrivenSceneSampleIdForPath("Asset/Other/zorah_main_public.v2.gltf") ||
            render::gpuDrivenSceneSampleIdForPath("Asset/meet_mat.glb") ||
            render::isGPUDrivenSceneSample("gpu-driven-visibility-buffer")) {
            return RHITestResult::fail("Unsupported scenes and matching basenames must not enter GPUDrivenSample");
        }
        const auto allSamples = render::listBuiltInRenderSamples();
        if (std::none_of(allSamples.begin(), allSamples.end(), [](const auto& sample) {
                return sample.id == render::kGPUDrivenVisibilitySampleId;
            })) {
            return RHITestResult::fail("The generic editor must retain diagnostic samples");
        }
        return RHITestResult::pass();
    }
};

class RenderSampleLoadTest : public RHITest {
public:
    RenderSampleLoadTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_sample_load";
    }

    RHITestResult run(RHITestContext&) override
    {
        render::RenderSampleLoadResult sample;
        std::string message;
        if (!render::loadBuiltInRenderSample("pathtracing-meet-mat", sample, message)) {
            return RHITestResult::fail(message);
        }

        if (sample.desc.id != "pathtracing-meet-mat" ||
            sample.desc.name != "Path Tracing / meet_mat" ||
            sample.desc.category != "PathTracing" ||
            sample.desc.scenePath != "Asset/meet_mat.glb" ||
            sample.desc.graphPath != "Pipelines/Samples/pathtracing_meet_mat.metallic_graph.json" ||
            sample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail("built-in Sample metadata did not load as expected");
        }

        const render::RenderGraphNode* pathTrace = sample.graph.findNode("PathTrace");
        if (pathTrace == nullptr ||
            !pathTrace->properties.is_object() ||
            pathTrace->properties.value("path", "") != sample.desc.scenePath) {
            return RHITestResult::fail("Sample did not apply scene path to target node");
        }

        std::string validationLog;
        if (!sample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (sample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("Sample graph first output changed");
        }

        render::RenderSampleLoadResult pathTracingSample;
        if (!render::loadBuiltInRenderSample("pathtracing-sample", pathTracingSample, message)) {
            return RHITestResult::fail(message);
        }
        if (pathTracingSample.desc.id != "pathtracing-sample" ||
            pathTracingSample.desc.name != "PathTracingSample" ||
            pathTracingSample.desc.category != "PathTracing" ||
            pathTracingSample.desc.scenePath != "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf" ||
            pathTracingSample.desc.graphPath != "Pipelines/Samples/pathtracing_abeautiful_game_openpbr.metallic_graph.json" ||
            !pathTracingSample.desc.environment.has_value() ||
            pathTracingSample.desc.environment->path != "Asset/ABeautifulGame/environment.hdr" ||
            pathTracingSample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail("OpenPBR PathTracingSample metadata did not load as expected");
        }
        const render::RenderGraphNode* openPBRPathTrace = pathTracingSample.graph.findNode("PathTrace");
        if (openPBRPathTrace == nullptr ||
            !openPBRPathTrace->properties.is_object() ||
            openPBRPathTrace->properties.value("path", "") != pathTracingSample.desc.scenePath ||
            openPBRPathTrace->properties.value("bsdf", "") != "openpbr") {
            return RHITestResult::fail("OpenPBR PathTracingSample did not apply pass defaults");
        }
        if (!pathTracingSample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (pathTracingSample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("OpenPBR PathTracingSample graph first output changed");
        }

        render::RenderSampleLoadResult rtxdiSample;
        if (!render::loadBuiltInRenderSample("rtxdi-sample", rtxdiSample, message)) {
            return RHITestResult::fail(message);
        }
        if (rtxdiSample.desc.id != "rtxdi-sample" ||
            rtxdiSample.desc.name != "RTXDI / ReSTIR DI" ||
            rtxdiSample.desc.category != "RTXDI" ||
            rtxdiSample.desc.scenePath != "Asset/meet_mat.glb" ||
            rtxdiSample.desc.graphPath != "Pipelines/Samples/rtxdi_meet_mat.metallic_graph.json" ||
            !rtxdiSample.desc.environment.has_value() ||
            rtxdiSample.desc.environment->path != "Asset/ABeautifulGame/environment.hdr" ||
            rtxdiSample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail("RTXDI Sample metadata did not load as expected");
        }
        const render::RenderGraphNode* rtxdi = rtxdiSample.graph.findNode("RTXDI");
        const render::RenderGraphNode* confidence = rtxdiSample.graph.findNode("Confidence");
        const render::RenderGraphNode* relax = rtxdiSample.graph.findNode("Relax");
        const render::RenderGraphNode* composite = rtxdiSample.graph.findNode("Composite");
        if (rtxdi == nullptr ||
            confidence == nullptr ||
            relax == nullptr ||
            composite == nullptr ||
            rtxdi->type != "SceneRTXDIPass" ||
            confidence->type != "RTXDIConfidencePass" ||
            relax->type != "NRDDenoisePass" ||
            composite->type != "RTXDICompositePass" ||
            !rtxdi->properties.is_object() ||
            rtxdi->properties.value("path", "") != rtxdiSample.desc.scenePath ||
            rtxdi->properties.value("lightCount", 0) != 256 ||
            rtxdi->properties.value("initialSamples", 0) != 8 ||
            rtxdi->properties.value("environmentSamples", 0) != 4 ||
            rtxdi->properties.value("spatialSamples", 0) != 1 ||
            !rtxdi->properties.value("localLightImportanceSampling", false) ||
            !rtxdi->properties.value("environmentImportanceSampling", false) ||
            !rtxdi->properties.value("temporalReuse", false) ||
            !rtxdi->properties.value("spatialReuse", false) ||
            !rtxdi->properties.value("initialVisibility", false) ||
            !confidence->properties.is_object() ||
            confidence->properties.value("gradientFilterPasses", 0) != 4 ||
            confidence->properties.value("gradientSensitivity", 0.0f) != 8.0f ||
            !relax->properties.is_object() ||
            relax->properties.value("denoiser", "") != "RELAX" ||
            !relax->properties.value("relaxConfidenceInputs", false) ||
            !relax->properties.value("relaxAntiFirefly", false)) {
            return RHITestResult::fail("RTXDI Sample did not apply ReSTIR DI and RELAX defaults");
        }
        if (!rtxdiSample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (rtxdiSample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("RTXDI Sample graph first output changed");
        }

        render::RenderSampleLoadResult rtxcrSample;
        if (!render::loadBuiltInRenderSample("rtxcr-material-sample", rtxcrSample, message)) {
            return RHITestResult::fail(message);
        }
        if (rtxcrSample.desc.id != "rtxcr-material-sample" ||
            rtxcrSample.desc.name != "RTXCR Claire Ponytail" ||
            rtxcrSample.desc.category != "RTXCR" ||
            !rtxcrSample.desc.loadSceneInEditor ||
            rtxcrSample.desc.graphPath !=
                "Pipelines/Samples/rtxcr_material_showcase.metallic_graph.json" ||
            rtxcrSample.desc.scenePath.find("ponyTail_15vtx.gltf") == std::string::npos ||
            rtxcrSample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail("RTXCR Sample metadata did not load as expected");
        }
        const render::RenderGraphNode* rtxcr = rtxcrSample.graph.findNode("PathTrace");
        if (rtxcr == nullptr ||
            rtxcr->type != "ScenePathTracePass" ||
            !rtxcr->properties.is_object() ||
            rtxcr->properties.value("samples", 0) != 4 ||
            rtxcr->properties.value("maxDepth", 0) != 4 ||
            rtxcr->properties.value("path", "").find("ponyTail_15vtx.gltf") ==
                std::string::npos) {
            return RHITestResult::fail("RTXCR Sample did not preserve Claire groom defaults");
        }
        if (!rtxcrSample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (rtxcrSample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("RTXCR Sample graph first output changed");
        }

        render::RenderSampleLoadResult dlssSrSample;
        if (!render::loadBuiltInRenderSample("pathtracing-sample-dlss-sr", dlssSrSample, message)) {
            return RHITestResult::fail(message);
        }
        if (dlssSrSample.desc.id != "pathtracing-sample-dlss-sr" ||
            dlssSrSample.desc.name != "PathTracingSample / DLSS-SR" ||
            dlssSrSample.desc.category != "PathTracing" ||
            dlssSrSample.desc.scenePath != "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf" ||
            dlssSrSample.desc.graphPath != "Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_sr.metallic_graph.json" ||
            dlssSrSample.desc.previewOutput != "FinalBlit.color" ||
            !dlssSrSample.desc.requiresStreamline) {
            return RHITestResult::fail("DLSS-SR PathTracingSample metadata did not load as expected");
        }
        const render::RenderGraphNode* dlssSrPathTrace = dlssSrSample.graph.findNode("PathTrace");
        const render::RenderGraphNode* dlssSrPass = dlssSrSample.graph.findNode("DLSSSR");
        if (dlssSrPathTrace == nullptr ||
            dlssSrPass == nullptr ||
            !dlssSrPathTrace->properties.is_object() ||
            dlssSrPathTrace->properties.value("path", "") != dlssSrSample.desc.scenePath ||
            !dlssSrPathTrace->properties.value("exportDenoiserGuides", false) ||
            dlssSrPass->type != "StreamlineDLSSSRPass") {
            return RHITestResult::fail("DLSS-SR PathTracingSample did not apply expected graph defaults");
        }
        if (!dlssSrSample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (dlssSrSample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("DLSS-SR PathTracingSample graph first output changed");
        }

        render::RenderSampleLoadResult dlssRrSample;
        if (!render::loadBuiltInRenderSample("pathtracing-sample-dlss-rr", dlssRrSample, message)) {
            return RHITestResult::fail(message);
        }
        if (dlssRrSample.desc.id != "pathtracing-sample-dlss-rr" ||
            dlssRrSample.desc.name != "PathTracingSample / DLSS-RR" ||
            dlssRrSample.desc.category != "PathTracing" ||
            dlssRrSample.desc.scenePath != "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf" ||
            dlssRrSample.desc.graphPath != "Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json" ||
            dlssRrSample.desc.previewOutput != "FinalBlit.color" ||
            !dlssRrSample.desc.requiresStreamline) {
            return RHITestResult::fail("DLSS-RR PathTracingSample metadata did not load as expected");
        }
        const render::RenderGraphNode* dlssRrPathTrace = dlssRrSample.graph.findNode("PathTrace");
        const render::RenderGraphNode* dlssRrPass = dlssRrSample.graph.findNode("DLSSRR");
        if (dlssRrPathTrace == nullptr ||
            dlssRrPass == nullptr ||
            !dlssRrPathTrace->properties.is_object() ||
            dlssRrPathTrace->properties.value("path", "") != dlssRrSample.desc.scenePath ||
            !dlssRrPathTrace->properties.value("exportDenoiserGuides", false) ||
            dlssRrPass->type != "StreamlineDLSSRRPass") {
            return RHITestResult::fail("DLSS-RR PathTracingSample did not apply expected graph defaults");
        }
        if (!dlssRrSample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (dlssRrSample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("DLSS-RR PathTracingSample graph first output changed");
        }

        render::RenderSampleLoadResult materialSample;
        if (!render::loadBuiltInRenderSample("material-visualization-abeautiful-game", materialSample, message)) {
            return RHITestResult::fail(message);
        }
        if (materialSample.desc.id != "material-visualization-abeautiful-game" ||
            materialSample.desc.name != "Material Visualization / ABeautifulGame" ||
            materialSample.desc.category != "Material" ||
            materialSample.desc.scenePath != "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf" ||
            materialSample.desc.graphPath != "Pipelines/Samples/material_visualization_abeautiful_game.metallic_graph.json" ||
            materialSample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail("material visualization Sample metadata did not load as expected");
        }
        const render::RenderGraphNode* materialViz = materialSample.graph.findNode("MaterialViz");
        if (materialViz == nullptr ||
            !materialViz->properties.is_object() ||
            materialViz->properties.value("path", "") != materialSample.desc.scenePath ||
            materialViz->properties.value("mode", "") != "material") {
            return RHITestResult::fail("material visualization Sample did not apply scene path and defaults");
        }
        if (!materialSample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (materialSample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("material visualization Sample graph first output changed");
        }

        for (const char* id : {"realtime-lighting-vsm", "gpu-driven-vsm",
                "gpu-driven-zorah-full-vsm", "gpu-driven-tessellation-vsm"}) {
            render::RenderSampleLoadResult candidate;
            if (!render::loadBuiltInRenderSample(id, candidate, message) ||
                !candidate.graph.validate(validationLog)) {
                return RHITestResult::fail(message + validationLog);
            }
            const auto* visibility = candidate.graph.findNode("VBuffer");
            const auto* shadows = candidate.graph.findNode("Shadows");
            const bool standardTemplate = std::string_view(id) == "realtime-lighting-vsm";
            if (!visibility || !shadows || shadows->type != "VirtualShadowMapLightsPass" ||
                visibility->properties.value("enableClusterRtx", true) ||
                visibility->properties.value("enableClas", true) ||
                visibility->properties.value("rtTessellation", false) ||
                !visibility->properties.value("initialLoad", false) ||
                !shadows->properties.value("compactOutputs", false) ||
                shadows->properties.value("filter", "") != (standardTemplate ? "smrt" : "pcf") ||
                candidate.graph.firstOutputName() != "FinalBlit.color") {
                return RHITestResult::fail("VSM realtime candidates must use compact shadow outputs with the expected filter");
            }
            if (standardTemplate &&
                (!shadows->properties.value("smrtTemporalEnabled", false) ||
                    shadows->properties.value("smrtTemporalMaxFrames", 0) != 32 ||
                    shadows->properties.value("smrtRayCount", 0) != 2 ||
                    shadows->properties.value("firstClipmapExtent", 0.0) != 1.0 ||
                    shadows->properties.value("clipmapCount", 0) != 6 ||
                    visibility->properties.value("autoLod", true) ||
                    visibility->properties.value("lodLevel", -1) != 0)) {
                return RHITestResult::fail("The realtime VSM template must use reference SMRT and LOD 0 visibility");
            }
            bool visibilityEdge = false;
            bool lightTableEdge = false;
            for (const auto& edge : candidate.graph.edges()) {
                if (edge.srcField == "accelerationStructure" || edge.dstField == "accelerationStructure") {
                    return RHITestResult::fail("VSM realtime candidate retained an acceleration structure edge");
                }
                visibilityEdge |= edge.srcPass == "Shadows" && edge.srcField == "shadows" &&
                    edge.dstPass == "Deferred" && edge.dstField == "virtualShadows";
                lightTableEdge |= edge.srcPass == "Shadows" && edge.srcField == "lights" &&
                    edge.dstPass == "Deferred" && edge.dstField == "virtualShadowLights";
            }
            if (!visibilityEdge || !lightTableEdge) {
                return RHITestResult::fail("VSM candidate must connect linear per-light visibility and its source table");
            }
            for (const auto& node : candidate.graph.nodes()) {
                auto pass = render::createRenderGraphPass(node.type);
                pass->setProperties(node.properties);
                const auto requirements = pass->sceneResourcesRequired({});
                if ((uint32_t(requirements.features) &
                        uint32_t(render::SceneResourceFeatureBits::AccelerationStructure)) != 0) {
                    return RHITestResult::fail("VSM candidate pass unexpectedly requests scene acceleration structures");
                }
            }
            if (std::string_view(id) == "gpu-driven-tessellation-vsm" &&
                (!visibility->properties.value("tessellation", false) ||
                    visibility->properties.value("tessellationMaxFactor", 0) != 8 ||
                    visibility->properties.value("tessellationMaxSplitDepth", 0) != 2 ||
                    shadows->properties.value("tessellationFactor", 0) != 8 ||
                    shadows->properties.value("tessellationSubdivisionDepth", 0) != 2)) {
                return RHITestResult::fail("VSM displacement quality must preserve primary geometry and its independent shadow density");
            }
        }

        render::RenderSampleLoadResult realtimeRT;
        if (!render::loadBuiltInRenderSample("realtime-lighting", realtimeRT, message) ||
            realtimeRT.graph.findNode("Shadows")->type != "RayTracedShadowPass" ||
            !realtimeRT.graph.findNode("VBuffer")->properties.value("enableClusterRtx", false)) {
            return RHITestResult::fail("The existing realtime RT sample must remain available during VSM acceptance");
        }

        render::RenderSampleLoadResult gpuDrivenSample;
        if (!render::loadBuiltInRenderSample(render::kDefaultGPUDrivenSampleId, gpuDrivenSample, message)) {
            return RHITestResult::fail(message);
        }
        if (gpuDrivenSample.desc.id != "gpu-driven-sample" ||
            gpuDrivenSample.desc.name != "GPUDrivenSample" ||
            gpuDrivenSample.desc.category != "GPUDriven" ||
            gpuDrivenSample.desc.scenePath != "Asset/MiniZorah/zorah_main_public.v2.gltf" ||
            gpuDrivenSample.desc.loadSceneInEditor ||
            gpuDrivenSample.desc.graphPath != "Pipelines/Samples/gpu_driven_realtime.metallic_graph.json" ||
            !gpuDrivenSample.desc.environment.has_value() ||
            gpuDrivenSample.desc.previewOutput != "FinalBlit.color" ||
            !gpuDrivenSample.desc.requiresStreamline) {
            return RHITestResult::fail("GPUDrivenSample metadata did not load as expected");
        }
        const render::RenderGraphNode* gpuDriven = gpuDrivenSample.graph.findNode("VBuffer");
        const render::RenderGraphNode* gpuDrivenDeferred = gpuDrivenSample.graph.findNode("Deferred");
        if (gpuDrivenSample.graph.nodes().size() != 8u ||
            gpuDrivenSample.graph.findNode("ColorGrading") == nullptr ||
            gpuDriven == nullptr ||
            gpuDriven->type != "VisibilityBufferPass" ||
            !gpuDriven->properties.is_object() ||
            gpuDriven->properties.value("path", "") != gpuDrivenSample.desc.scenePath ||
            gpuDriven->properties.value("visualization", "") != "none" ||
            gpuDriven->properties.value("autoBuildStreamAsset", true) ||
            gpuDrivenDeferred == nullptr ||
            gpuDrivenDeferred->type != "VisibilityBufferDeferredPass" ||
            gpuDrivenDeferred->properties.value("path", "") != gpuDrivenSample.desc.scenePath ||
            gpuDrivenSample.graph.findNode("Shadows") == nullptr ||
            gpuDrivenSample.graph.findNode("Shadows")->type != "RayTracedShadowPass" ||
            !gpuDrivenSample.graph.findNode("Shadows")->properties.value("sigmaDenoise", false) ||
            !gpuDrivenSample.graph.viewProperties().contains("camera")) {
            return RHITestResult::fail("GPUDrivenSample did not apply pass defaults");
        }
        for (const char* type : {"RayTracedShadowPass", "ScreenSpaceShadowPass"}) {
            auto shadow = render::createRenderGraphPass(type);
            if (shadow == nullptr) { return RHITestResult::fail("Ray-traced shadow node or legacy alias unavailable"); }
            const auto requirements = shadow->sceneResourcesRequired({});
            const auto reflection = shadow->reflect({});
            const auto* acceleration = reflection.findField("accelerationStructure", render::RenderGraphFieldVisibility::Input);
            const auto dependency = shadow->sceneDependency();
            if (requirements.geometry ||
                (uint32_t(requirements.features) & uint32_t(render::SceneResourceFeatureBits::AccelerationStructure)) != 0 ||
                acceleration == nullptr || acceleration->optional ||
                std::find(dependency.inputs.begin(), dependency.inputs.end(), "accelerationStructure") == dependency.inputs.end()) {
                return RHITestResult::fail("Shadows must consume the visibility producer CLAS publication without a separate geometry session");
            }
            const auto controls = shadow->runtimeSettings();
            bool enabledControl = false;
            for (const auto& control : controls) {
                enabledControl |= control.key == "rayTracedShadows";
                if (control.key == "shadowSteps" || control.key == "shadowThickness" ||
                    control.key == "shadowDistance" || control.key == "preserveGeometryShadows") {
                    return RHITestResult::fail("Obsolete screen-space shadow control still exposed");
                }
            }
            if (!enabledControl) { return RHITestResult::fail("Ray-traced shadow enable control missing"); }
        }
        if (!gpuDrivenSample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (gpuDrivenSample.graph.firstOutputName() != "FinalBlit.color" ||
            !gpuDrivenSample.graph.outputs().empty()) {
            return RHITestResult::fail("GPUDrivenSample graph first output changed");
        }
        if (!render::setRenderSampleScenePath(gpuDrivenSample, "Asset/meet_mat.glb", message) ||
            gpuDrivenSample.graph.findNode("VBuffer")->properties.value("path", "") != "Asset/meet_mat.glb" ||
            gpuDrivenSample.graph.findNode("Deferred")->properties.value("path", "") != "Asset/meet_mat.glb") {
            return RHITestResult::fail("GPUDrivenSample scene override did not reach visibility and lighting");
        }
        render::RenderSampleLoadResult gpuDrivenVisibilitySample;
        if (!render::loadBuiltInRenderSample(render::kGPUDrivenVisibilitySampleId, gpuDrivenVisibilitySample, message) ||
            gpuDrivenVisibilitySample.desc.scenePath != "Asset/Sponza/glTF/Sponza.gltf" ||
            gpuDrivenVisibilitySample.desc.requiresStreamline ||
            gpuDrivenVisibilitySample.graph.nodes().size() != 2u ||
            gpuDrivenVisibilitySample.graph.findNode("GPUDriven") == nullptr ||
            gpuDrivenVisibilitySample.graph.findNode("GPUDriven")->type != "VisibilityBufferPass" ||
            !gpuDrivenVisibilitySample.graph.validate(validationLog)) {
            return RHITestResult::fail("GPUDrivenSample visibility diagnostics did not retain their standalone graph");
        }
        bool requiresStreamline = true;
        if (!render::queryBuiltInRenderSampleStreamlineRequirement(
                "gpu-driven-sample",
                requiresStreamline) ||
            !requiresStreamline ||
            !render::queryBuiltInRenderSampleStreamlineRequirement(
                render::kGPUDrivenVisibilitySampleId,
                requiresStreamline) ||
            requiresStreamline ||
            !render::queryBuiltInRenderSampleStreamlineRequirement(
                "pathtracing-sample-dlss-sr",
                requiresStreamline) ||
            !requiresStreamline ||
            !render::queryBuiltInRenderSampleStreamlineRequirement(
                "pathtracing-sample-dlss-rr",
                requiresStreamline) ||
            !requiresStreamline ||
            render::queryBuiltInRenderSampleStreamlineRequirement(
                "unknown-sample",
                requiresStreamline)) {
            return RHITestResult::fail("built-in Sample Streamline requirements are inconsistent");
        }

        render::RenderSampleLoadResult gpuDrivenStreamAssetSample;
        if (!render::loadBuiltInRenderSample("gpu-driven-streamasset", gpuDrivenStreamAssetSample, message)) {
            return RHITestResult::fail(message);
        }
        if (gpuDrivenStreamAssetSample.desc.id != "gpu-driven-streamasset" ||
            gpuDrivenStreamAssetSample.desc.name != "GPUDrivenSample / StreamAsset" ||
            gpuDrivenStreamAssetSample.desc.category != "GPUDriven" ||
            gpuDrivenStreamAssetSample.desc.scenePath != "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf" ||
            gpuDrivenStreamAssetSample.desc.loadSceneInEditor ||
            gpuDrivenStreamAssetSample.desc.graphPath !=
                "Pipelines/Samples/gpu_driven_sponza_streamasset.metallic_graph.json" ||
            gpuDrivenStreamAssetSample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail("GPUDriven StreamAsset sample metadata did not load as expected");
        }
        const render::RenderGraphNode* gpuDrivenStreamAsset =
            gpuDrivenStreamAssetSample.graph.findNode("GPUDriven");
        if (gpuDrivenStreamAsset == nullptr ||
            gpuDrivenStreamAsset->type != "GPUDrivenStreamAssetPass" ||
            !gpuDrivenStreamAsset->properties.is_object() ||
            gpuDrivenStreamAsset->properties.value("path", "") != gpuDrivenStreamAssetSample.desc.scenePath ||
            gpuDrivenStreamAsset->properties.value("autoBuildStreamAsset", true) ||
            !gpuDrivenStreamAsset->properties.value("enableGpuLodSelection", false) ||
            gpuDrivenStreamAsset->properties.value("debugColorMode", "") != "page" ||
            gpuDrivenStreamAsset->properties.value("selectedLodLevel", -1) != 0) {
            return RHITestResult::fail("GPUDriven StreamAsset sample did not preserve streamasset defaults");
        }
        if (!gpuDrivenStreamAssetSample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (gpuDrivenStreamAssetSample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("GPUDriven StreamAsset graph first output changed");
        }
        if (!render::setRenderSampleScenePath(
                gpuDrivenStreamAssetSample,
                "Asset/Zorah/zorah_main_public.v2.gltf",
                message) ||
            gpuDrivenStreamAssetSample.desc.scenePath != "Asset/Zorah/zorah_main_public.v2.gltf" ||
            gpuDrivenStreamAsset->properties.value("path", "") !=
                "Asset/Zorah/zorah_main_public.v2.gltf" ||
            gpuDrivenStreamAssetSample.graph.dirty()) {
            return RHITestResult::fail("GPUDriven StreamAsset scene override failed");
        }

        render::RenderSampleLoadResult gpuDrivenTerrainP0Sample;
        if (!render::loadBuiltInRenderSample("gpu-driven-terrain-p0", gpuDrivenTerrainP0Sample, message)) {
            return RHITestResult::fail(message);
        }
        if (gpuDrivenTerrainP0Sample.desc.id != "gpu-driven-terrain-p0" ||
            gpuDrivenTerrainP0Sample.desc.name != "GPUDrivenSample / Terrain P0" ||
            gpuDrivenTerrainP0Sample.desc.category != "GPUDriven" ||
            gpuDrivenTerrainP0Sample.desc.scenePath !=
                "Asset/MeshletCache/TerrainP0/simple_terrain_height.gltf" ||
            gpuDrivenTerrainP0Sample.desc.loadSceneInEditor ||
            gpuDrivenTerrainP0Sample.desc.graphPath !=
                "Pipelines/Samples/gpu_driven_terrain_p0_streamasset.metallic_graph.json" ||
            gpuDrivenTerrainP0Sample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail("GPUDriven Terrain P0 sample metadata did not load as expected");
        }
        const render::RenderGraphNode* gpuDrivenTerrainP0 =
            gpuDrivenTerrainP0Sample.graph.findNode("GPUDriven");
        if (gpuDrivenTerrainP0 == nullptr ||
            gpuDrivenTerrainP0->type != "GPUDrivenStreamAssetPass" ||
            !gpuDrivenTerrainP0->properties.is_object() ||
            gpuDrivenTerrainP0->properties.value("path", "") != gpuDrivenTerrainP0Sample.desc.scenePath ||
            gpuDrivenTerrainP0->properties.value("streamAssetPath", "") !=
                "Asset/MeshletCache/TerrainP0/simple_terrain_height.gltf.meshstream.bin" ||
            gpuDrivenTerrainP0->properties.value("autoBuildStreamAsset", true) ||
            !gpuDrivenTerrainP0->properties.value("enableGpuLodSelection", false) ||
            gpuDrivenTerrainP0->properties.value("debugColorMode", "") != "lod" ||
            !gpuDrivenTerrainP0->properties.contains("camera") ||
            !gpuDrivenTerrainP0->properties["camera"].is_object()) {
            return RHITestResult::fail("GPUDriven Terrain P0 sample did not preserve terrain defaults");
        }
        if (!gpuDrivenTerrainP0Sample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (gpuDrivenTerrainP0Sample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("GPUDriven Terrain P0 graph first output changed");
        }

        render::RenderSampleLoadResult gpuDrivenTerrainP1Sample;
        if (!render::loadBuiltInRenderSample(
                "gpu-driven-terrain-p1-unified",
                gpuDrivenTerrainP1Sample,
                message)) {
            return RHITestResult::fail(message);
        }
        if (gpuDrivenTerrainP1Sample.desc.id != "gpu-driven-terrain-p1-unified" ||
            gpuDrivenTerrainP1Sample.desc.name != "GPUDrivenSample / Terrain P1 Unified" ||
            gpuDrivenTerrainP1Sample.desc.category != "GPUDriven" ||
            gpuDrivenTerrainP1Sample.desc.scenePath !=
                "Asset/MeshletCache/TerrainP0/simple_terrain_height.gltf" ||
            !gpuDrivenTerrainP1Sample.desc.loadSceneInEditor ||
            gpuDrivenTerrainP1Sample.desc.graphPath !=
                "Pipelines/Samples/gpu_driven_terrain_p1_unified.metallic_graph.json" ||
            gpuDrivenTerrainP1Sample.desc.environment.has_value() ||
            gpuDrivenTerrainP1Sample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail(
                "GPUDriven Terrain P1 unified sample metadata did not load as expected");
        }
        const render::RenderGraphNode* gpuDrivenTerrainP1 =
            gpuDrivenTerrainP1Sample.graph.findNode("GPUDriven");
        if (gpuDrivenTerrainP1 == nullptr ||
            gpuDrivenTerrainP1->type != "VisibilityBufferPass" ||
            !gpuDrivenTerrainP1->properties.is_object() ||
            gpuDrivenTerrainP1->properties.value("path", "") !=
                gpuDrivenTerrainP1Sample.desc.scenePath ||
            gpuDrivenTerrainP1->properties.value("streamAssetPath", "") !=
                "Asset/MeshletCache/TerrainP0/simple_terrain_height.gltf.meshstream.bin" ||
            !gpuDrivenTerrainP1->properties.value("instanceHzbCull", false) ||
            !gpuDrivenTerrainP1->properties.value("meshletFrustumCull", false) ||
            gpuDrivenTerrainP1->properties.value("visualization", "") != "meshlet" ||
            !gpuDrivenTerrainP1->properties.contains("camera") ||
            !gpuDrivenTerrainP1->properties["camera"].is_object()) {
            return RHITestResult::fail(
                "GPUDriven Terrain P1 unified sample did not preserve unified raster defaults");
        }
        if (!gpuDrivenTerrainP1Sample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (gpuDrivenTerrainP1Sample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("GPUDriven Terrain P1 unified graph first output changed");
        }

        render::RenderSampleLoadResult gpuDrivenRtasSample;
        if (!render::loadBuiltInRenderSample("gpu-driven-rtas-visualization", gpuDrivenRtasSample, message)) {
            return RHITestResult::fail(message);
        }
        if (gpuDrivenRtasSample.desc.id != "gpu-driven-rtas-visualization" ||
            gpuDrivenRtasSample.desc.name != "GPUDrivenSample / RTAS Visualization" ||
            gpuDrivenRtasSample.desc.category != "GPUDriven" ||
            gpuDrivenRtasSample.desc.scenePath != "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf" ||
            gpuDrivenRtasSample.desc.loadSceneInEditor ||
            gpuDrivenRtasSample.desc.graphPath !=
                "Pipelines/Samples/gpu_driven_sponza_rtas_visualization.metallic_graph.json" ||
            !gpuDrivenRtasSample.desc.environment.has_value() ||
            gpuDrivenRtasSample.desc.environment->path != "Asset/ABeautifulGame/environment.hdr" ||
            gpuDrivenRtasSample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail("GPUDriven RTAS visualization sample metadata did not load as expected");
        }
        const render::RenderGraphNode* gpuDrivenRtas = gpuDrivenRtasSample.graph.findNode("GPUDriven");
        if (gpuDrivenRtas == nullptr ||
            gpuDrivenRtas->type != "GPUDrivenStreamAssetPass" ||
            !gpuDrivenRtas->properties.is_object() ||
            gpuDrivenRtas->properties.value("path", "") != gpuDrivenRtasSample.desc.scenePath ||
            !gpuDrivenRtas->properties.value("enableClusterRtx", false) ||
            !gpuDrivenRtas->properties.value("rtasVisualization", false) ||
            gpuDrivenRtas->properties.value("rtasGranularity", "") != "cluster-id") {
            return RHITestResult::fail("GPUDriven RTAS visualization sample did not apply defaults");
        }
        if (!gpuDrivenRtasSample.graph.validate(validationLog)) {
            return RHITestResult::fail(validationLog);
        }
        if (gpuDrivenRtasSample.graph.firstOutputName() != "FinalBlit.color") {
            return RHITestResult::fail("GPUDriven RTAS visualization graph first output changed");
        }

        bool listedPathTrace = false;
        bool listedOpenPBRPathTrace = false;
        bool listedDlssSrPathTrace = false;
        bool listedDlssRrPathTrace = false;
        bool listedMaterialVisualization = false;
        bool listedGPUDriven = false;
        bool listedGPUDrivenStreamAsset = false;
        bool listedGPUDrivenTerrainP0 = false;
        bool listedGPUDrivenTerrainP1 = false;
        bool listedGPUDrivenRtasVisualization = false;
        bool listedRtxcr = false;
        for (const render::RenderSampleDesc& desc : render::listBuiltInRenderSamples()) {
            listedPathTrace = listedPathTrace || desc.id == "pathtracing-meet-mat";
            listedOpenPBRPathTrace = listedOpenPBRPathTrace || desc.id == "pathtracing-sample";
            listedDlssSrPathTrace = listedDlssSrPathTrace || desc.id == "pathtracing-sample-dlss-sr";
            listedDlssRrPathTrace = listedDlssRrPathTrace || desc.id == "pathtracing-sample-dlss-rr";
            listedMaterialVisualization = listedMaterialVisualization ||
                desc.id == "material-visualization-abeautiful-game";
            listedGPUDriven = listedGPUDriven || desc.id == "gpu-driven-sample";
            listedGPUDrivenStreamAsset = listedGPUDrivenStreamAsset || desc.id == "gpu-driven-streamasset";
            listedGPUDrivenTerrainP0 = listedGPUDrivenTerrainP0 || desc.id == "gpu-driven-terrain-p0";
            listedGPUDrivenTerrainP1 = listedGPUDrivenTerrainP1 ||
                desc.id == "gpu-driven-terrain-p1-unified";
            listedGPUDrivenRtasVisualization = listedGPUDrivenRtasVisualization ||
                desc.id == "gpu-driven-rtas-visualization";
            listedRtxcr = listedRtxcr || desc.id == "rtxcr-material-sample";
        }
        if (!listedPathTrace ||
            !listedOpenPBRPathTrace ||
            !listedDlssSrPathTrace ||
            !listedDlssRrPathTrace ||
            !listedMaterialVisualization ||
            !listedGPUDriven ||
            !listedGPUDrivenStreamAsset ||
            !listedGPUDrivenTerrainP0 ||
            !listedGPUDrivenTerrainP1 ||
            !listedGPUDrivenRtasVisualization ||
            !listedRtxcr) {
            return RHITestResult::fail("built-in Sample list did not contain expected samples");
        }
        return RHITestResult::pass();
    }
};

class RenderSampleFallbackAndValidationTest : public RHITest {
public:
    RenderSampleFallbackAndValidationTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_sample_fallback_and_validation";
    }

    RHITestResult run(RHITestContext&) override
    {
        const TestPathTraceSample fallback(
            "test-fallback-preview",
            "Asset/StandfordBunny/scene.gltf",
            "");

        render::RenderSampleLoadResult sample;
        std::string message;
        if (!render::loadRenderSample(fallback, sample, message)) {
            return RHITestResult::fail(message);
        }
        if (sample.desc.previewOutput != "FinalBlit.color") {
            return RHITestResult::fail("Sample loader did not fallback to first graph output");
        }
        const render::RenderGraphNode* node = sample.graph.findNode("PathTrace");
        if (node == nullptr || node->properties.value("path", "") != "Asset/StandfordBunny/scene.gltf") {
            return RHITestResult::fail("Sample loader did not override target scene path");
        }

        for (const char* output : {"FinalBlit.color", "PathTrace.color"}) {
            const TestPathTraceSample explicitPreview(
                "test-explicit-preview", "Asset/meet_mat.glb", output);
            if (!render::loadRenderSample(explicitPreview, sample, message) ||
                sample.desc.previewOutput != output || !sample.graph.outputs().empty()) {
                return RHITestResult::fail("Sample loader rejected an unmarked texture preview: " + message);
            }
        }
        for (const char* output : {"Missing.color", "PathTrace.missing", "FinalBlit.source"}) {
            const TestPathTraceSample invalid("test-invalid-preview", "Asset/meet_mat.glb", output);
            if (render::loadRenderSample(invalid, sample, message)) {
                return RHITestResult::fail("Sample loader accepted invalid previewOutput");
            }
            if (message.find("previewOutput") == std::string::npos) {
                return RHITestResult::fail("Sample loader did not report previewOutput failure");
            }
        }
        return RHITestResult::pass();
    }
};
class RenderGraphSceneRealtimeGITest final : public RHITest {
public:
    RenderGraphSceneRealtimeGITest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_scene_realtime_gi";
    }

    RHITestResult run(RHITestContext&) override
    {
        using namespace render;
        const std::filesystem::path root(PROJECT_SOURCE_DIR);
        scene::SceneDocument sponza;
        if (!sponza.loadDeferredMeshlets(root / "Asset/Sponza/SponzaGI.metallic_scene.json", {})) {
            return RHITestResult::fail(sponza.lastLoadResult().error);
        }
        scene::SceneDocument cornell;
        if (!cornell.loadDeferredMeshlets(root / "Asset/Lumen/CornellBox.metallic_scene.json", {})) {
            return RHITestResult::fail(cornell.lastLoadResult().error);
        }
        if (!sponza.realtimeGI() || !cornell.realtimeGI()) {
            return RHITestResult::fail("Sponza and Cornell Box must declare scene realtime GI bakes");
        }
        struct ClipmapScene : scene::Scene {
            explicit ClipmapScene(const scene::RealtimeGISettings& settings)
            {
                realtimeGI_ = settings;
                realtimeGI_->clipmapCount = 4;
            }
        };
        const ClipmapScene clipmapScene(*cornell.realtimeGI());

        RenderWorld world;
        world.setScene(&sponza);
        world.setEnvironment(sponza.environment());
        if (detail::realtimeGISceneIdentity(nullptr, world) != 0 ||
            detail::realtimeGISceneIdentity(&sponza, world) != sponza.resourceIdentity()) {
            return RHITestResult::fail("Baked Sponza must activate scene realtime GI with HDRI lighting off");
        }
        auto hdri = sponza.environment();
        hdri.enabled = true;
        world.setEnvironment(hdri);
        if (detail::realtimeGISceneIdentity(&sponza, world) != 0) {
            return RHITestResult::fail("HDRI lighting must select the direct realtime graph");
        }
        world.setEnvironment(sponza.environment());
        auto atmosphere = sponza.worldEnvironment();
        atmosphere.source = environment::EnvironmentSource::PhysicalAtmosphere;
        if (!world.setWorldEnvironment(atmosphere) || detail::realtimeGISceneIdentity(&sponza, world) != 0) {
            return RHITestResult::fail("Physical atmosphere must select the direct realtime graph");
        }

        const auto hasEdge = [](const RenderGraph& graph, std::string_view source, std::string_view destination) {
            return std::ranges::any_of(graph.edges(), [&](const auto& edge) {
                return makeRenderGraphFieldName(edge.srcPass, edge.srcField) == source &&
                    makeRenderGraphFieldName(edge.dstPass, edge.dstField) == destination;
            });
        };
        const auto assetPath = [&](const char* filename) {
            return std::filesystem::weakly_canonical(root / "Asset/Sponza/SponzaGIBakes" / filename).generic_string();
        };
        RenderSampleLoadResult startup;
        std::string startupLog;
        if (!loadBuiltInRenderSample(kDefaultEditorSampleId, startup, startupLog) ||
            !startup.desc.requiresStreamline || !detail::usesSceneRealtimeGI(startup.graph) ||
            !detail::sceneRealtimeGIAllowsPhysicalAtmosphere(startup.graph) ||
            !hasEdge(startup.graph, "Shadows.shadows", "Deferred.virtualShadows") ||
            !hasEdge(startup.graph, "Temporal.color", "Reflections.sceneColor") ||
            !hasEdge(startup.graph, "Reflections.color", "CloudView.sceneColor") ||
            !hasEdge(startup.graph, "CloudView.color", "DLSSSR.inputColor") ||
            !hasEdge(startup.graph, "Deferred.cameraAerial", "CloudView.cameraAerial") ||
            !hasEdge(startup.graph, "VBuffer.depth", "CloudView.depth") ||
            !hasEdge(startup.graph, "VBuffer.rasterInfo", "CloudView.rasterInfo") ||
            !hasEdge(startup.graph, "Shadows.worldShadowFaces", "CloudView.worldShadowFaces") ||
            !startup.graph.findNode("Deferred")->properties.value("independentViewClouds", false) ||
            !hasEdge(startup.graph, "Deferred.motionVectors", "DLSSSR.motionVectors") ||
            !hasEdge(startup.graph, "Deferred.deviceDepth", "DLSSSR.depth")) {
            return RHITestResult::fail("Editor startup must connect VSM, scene realtime GI and view clouds to DLSS-SR: " + startupLog);
        }
        scene::SceneDocument startupScene;
        if (!startupScene.loadDeferredMeshlets(root / startup.desc.scenePath, {}) || !startupScene.realtimeGI() ||
            startupScene.realtimeGI()->meshCardPaths != sponza.realtimeGI()->meshCardPaths ||
            startupScene.worldEnvironment().source != environment::EnvironmentSource::PhysicalAtmosphere ||
            !startupScene.environment().enabled || !startupScene.lighting().autoExposure.enabled) {
            return RHITestResult::fail("Editor startup scene must enable physical atmosphere and auto exposure with the Sponza GI bakes");
        }
        world.setScene(&startupScene);
        if (detail::realtimeGISceneIdentity(&startupScene, world, true) != startupScene.resourceIdentity() ||
            detail::realtimeGISceneIdentity(nullptr, world, true) != 0) {
            return RHITestResult::fail("The startup graph must keep GI active with the physical Sponza scene");
        }
        const auto hasPresentation = [&](const RenderGraph& graph, std::string_view hdrSource) {
            return hasEdge(graph, hdrSource, "DLSSSR.inputColor") && hasEdge(graph, "DLSSSR.color", "AutoExposure.source") &&
                hasEdge(graph, "DLSSNR.color", "FinalBlit.source") && graph.presentationOutputName() == "FinalBlit.color";
        };

        for (const char* id : {"realtime-lighting", "realtime-lighting-vsm"}) {
            const std::string prefix = std::string(id) + ": ";
            RenderSampleLoadResult sample;
            std::string log;
            if (!loadBuiltInRenderSample(id, sample, log)) { return RHITestResult::fail(prefix + log); }
            if (!detail::usesSceneRealtimeGI(sample.graph)) {
                return RHITestResult::fail(prefix + "missing the scene realtime GI request");
            }
            const std::string authored = serializeRenderGraphToString(sample.graph);
            auto direct = sample.graph;
            detail::RealtimeGIProperties directProperties;
            if (!detail::resolveSceneRealtimeGI(direct, nullptr, directProperties, log) || !direct.validate(log)) {
                return RHITestResult::fail(prefix + log);
            }
            constexpr std::array<const char*, 11> giPasses{"GlobalDistanceFieldPages", "SurfaceCache", "Radiosity",
                "ScreenTrace", "Gather", "Temporal", "Reflections", "ScreenProbePlacement", "RadianceCache", "ShortRangeAO",
                "ReflectionComposite"};
            const auto& directDeferred = direct.findNode("Deferred")->properties;
            if (std::ranges::any_of(giPasses, [&](const char* name) { return direct.findNode(name) != nullptr; }) ||
                directDeferred.value("exportLumenReceivers", true) ||
                directDeferred.value("exportLumenPreviousPosition", true) ||
                directDeferred.value("exportLumenDiffuseAlbedo", true) ||
                direct.findNode("AutoExposure")->properties.value("publishProbeExposure", true) ||
                directDeferred.value("exportLumenSpecular", true) || !hasPresentation(direct, "Deferred.color")) {
                return RHITestResult::fail(prefix + "a scene without GI bakes must keep the direct HDR presentation route");
            }

            auto baked = sample.graph;
            detail::RealtimeGIProperties bakedProperties;
            if (!detail::resolveSceneRealtimeGI(baked, &sponza, bakedProperties, log) || !baked.validate(log)) {
                return RHITestResult::fail(prefix + log);
            }
            const auto& gdf = baked.findNode("GlobalDistanceFieldPages")->properties;
            const auto& cards = baked.findNode("SurfaceCache")->properties;
            const auto& reflections = baked.findNode("Reflections")->properties;
            if (gdf.at("distanceFieldPaths") != RenderGraphProperties::array({assetPath("SponzaOpaque.meshdf")}) ||
                gdf.at("center") != RenderGraphProperties::array({0, 5, 0}) || gdf.at("extent") != 16 ||
                cards.at("meshCardPaths") != RenderGraphProperties::array({assetPath("SponzaOpaque.meshcards")}) ||
                reflections.at("detailDistanceFieldPaths") != RenderGraphProperties::array({assetPath("SponzaOpaqueReflection.meshdf")}) ||
                !reflections.value("detailTracing", false) || !hasEdge(baked, "VBuffer.depth", "Reflections.detailDepth") ||
                !hasEdge(baked, "Deferred.lumenPosition", "Gather.position") ||
                !hasEdge(baked, "Deferred.lumenPreviousPosition", "Temporal.previousPosition") ||
                !hasEdge(baked, "Deferred.lumenSpecular", "Reflections.specular") || !hasPresentation(baked, "ReflectionComposite.color")) {
                return RHITestResult::fail(prefix + "baked Sponza must resolve its assets and connect Lumen before post processing");
            }
            if (!reflections.value("traceOnly", false) ||
                !hasEdge(baked, "Reflections.bilateralReflections", "ReflectionComposite.bilateralReflections") ||
                !hasEdge(baked, "Temporal.color", "ReflectionComposite.sceneColor") ||
                !hasEdge(baked, "Temporal.roughSpecular", "ReflectionComposite.roughSpecular") ||
                !hasEdge(baked, "Deferred.lumenSpecular", "RadianceCache.reflectionSpecular") ||
                !hasEdge(baked, "Deferred.lumenPreviousPosition", "RadianceCache.reflectionPreviousPosition") ||
                !hasEdge(baked, "ScreenTrace.previousDepth", "RadianceCache.reflectionPreviousDepth") ||
                !hasEdge(baked, "ScreenTrace.previousColor", "RadianceCache.reflectionPreviousColor") ||
                std::ranges::any_of(baked.edges(), [](const auto& edge) {
                    return edge.srcPass == "Temporal" && edge.dstPass == "Reflections";
                })) {
                return RHITestResult::fail(prefix + "reflections must finish tracing before joining the diffuse and rough specular results");
            }
            const auto& gather = baked.findNode("Gather")->properties;
            const auto& temporal = baked.findNode("Temporal")->properties;
            if (!gather.value("radianceCache", false) || !gather.value("stochasticInterpolation", false) ||
                !gather.value("probeExposureHistory", false) ||
                !baked.findNode("AutoExposure")->properties.value("publishProbeExposure", false) ||
                gather.value("irradianceFormat", "") != "OCT" || gather.value("maxRayDirections", 0) != 8 ||
                gather.value("fullResolutionJitterWidth", 0.0) != 1.0 || !temporal.value("shortRangeAO", false) ||
                temporal.value("maxFramesAccumulated", 0) != 10 ||
                !hasEdge(baked, "ScreenProbePlacement.probePositions", "RadianceCache.probePositions") ||
                !hasEdge(baked, "ScreenProbePlacement.probePositions", "Gather.probePositions") ||
                !hasEdge(baked, "RadianceCache.cacheRadiance", "Gather.cacheRadiance") ||
                !hasEdge(baked, "VBuffer.depth", "Gather.jitterDepth") ||
                !hasEdge(baked, "Gather.indirectIrradiance", "Temporal.currentIndirectDiffuse") ||
                !hasEdge(baked, "ShortRangeAO.shortRangeAORaw", "Temporal.shortRangeAORaw") ||
                !hasEdge(baked, "Deferred.lumenDiffuseAlbedo", "Temporal.diffuseAlbedo")) {
                return RHITestResult::fail(prefix + "baked GI must bind the shared placement, cache, jitter and AO paths");
            }

            auto withoutDetail = sample.graph;
            detail::RealtimeGIProperties withoutDetailProperties;
            if (!detail::resolveSceneRealtimeGI(withoutDetail, &cornell, withoutDetailProperties, log) || !withoutDetail.validate(log)) {
                return RHITestResult::fail(prefix + log);
            }
            const auto& cornellReflections = withoutDetail.findNode("Reflections")->properties;
            if (withoutDetail.findNode("GlobalDistanceFieldPages")->properties.value("clipmapCount", 1) != 1 ||
                cornellReflections.value("detailTracing", true) || !cornellReflections.at("detailDistanceFieldPaths").empty() ||
                hasEdge(withoutDetail, "VBuffer.depth", "Reflections.detailDepth") || !hasPresentation(withoutDetail, "ReflectionComposite.color") ||
                serializeRenderGraphToString(sample.graph) != authored) {
                return RHITestResult::fail(prefix + "scene routing must preserve the authored graph and allow GI without detail tracing");
            }

            auto withClipmaps = sample.graph;
            detail::RealtimeGIProperties clipmapProperties;
            if (!detail::resolveSceneRealtimeGI(withClipmaps, &clipmapScene, clipmapProperties, log) ||
                withClipmaps.findNode("GlobalDistanceFieldPages")->properties.value("clipmapCount", 1) != 4) {
                return RHITestResult::fail(prefix + "stock graph must use the scene's clipmap count");
            }
            auto fixedVolume = sample.graph;
            const auto* fixedNode = fixedVolume.findNode("GlobalDistanceFieldPages");
            auto fixedProperties = fixedNode->properties;
            fixedProperties["clipmapCount"] = 1;
            detail::RealtimeGIProperties fixedOverrides;
            if (!fixedVolume.setNodeProperties(fixedNode->id, std::move(fixedProperties)) ||
                !detail::resolveSceneRealtimeGI(fixedVolume, &clipmapScene, fixedOverrides, log) ||
                fixedVolume.findNode("GlobalDistanceFieldPages")->properties.value("clipmapCount", 0) != 1) {
                return RHITestResult::fail(prefix + "explicit graph clipmap count must preserve the fixed volume");
            }
        }
        return RHITestResult::pass();
    }
};

class RenderGraphValidationTest : public RHITest {
public:
    RenderGraphValidationTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_validation";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTestPass();

        std::string log;
        render::RenderGraph missingOutput;
        missingOutput.addNode("TriangleRasterPass", "Triangle");
        if (missingOutput.validate(log)) {
            return RHITestResult::fail("graph without outputs validated successfully");
        }

        render::RenderGraph badEndpoint = render::RenderGraph::createDefaultTriangleGraph();
        badEndpoint.addEdge("Triangle.color", "Triangle.missing");
        if (badEndpoint.validate(log)) {
            return RHITestResult::fail("graph with invalid edge endpoint validated successfully");
        }

        render::RenderGraph cyclic;
        cyclic.addNode("TestInputOutputPass", "A");
        cyclic.addNode("TestInputOutputPass", "B");
        cyclic.addEdge("A.color", "B.input");
        cyclic.addEdge("B.color", "A.input");
        cyclic.markOutput("A.color");
        if (cyclic.validate(log)) {
            return RHITestResult::fail("cyclic graph validated successfully");
        }

        render::RenderGraph textureToBuffer;
        textureToBuffer.addNode("TriangleRasterPass", "Triangle");
        textureToBuffer.addNode("TestBufferInputPass", "BufferRead");
        textureToBuffer.addEdge("Triangle.color", "BufferRead.data");
        textureToBuffer.markOutput("Triangle.color");
        if (textureToBuffer.validate(log)) {
            return RHITestResult::fail("texture-to-buffer edge validated successfully");
        }

        render::RenderGraph bufferToTexture;
        bufferToTexture.addNode("TestBufferOutputPass", "BufferWrite");
        bufferToTexture.addNode("TestInputOutputPass", "TextureRead");
        bufferToTexture.addEdge("BufferWrite.data", "TextureRead.input");
        bufferToTexture.markOutput("TextureRead.color");
        if (bufferToTexture.validate(log)) {
            return RHITestResult::fail("buffer-to-texture edge validated successfully");
        }

        render::RenderGraph missingBufferInput;
        missingBufferInput.addNode("RenderGraphBufferCopyPass", "Copy");
        missingBufferInput.markOutput("Copy.data");
        if (missingBufferInput.validate(log)) {
            return RHITestResult::fail("graph with missing required buffer input validated successfully");
        }

        return RHITestResult::pass();
    }
};


METALLIC_REGISTER_RHI_TEST(RenderGraphSerializationTest);
METALLIC_REGISTER_RHI_TEST(VisibilityBufferPassLegacyGraphTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphLegacyAcronymPassNamesTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphReflectionAPITest);
METALLIC_REGISTER_RHI_TEST(RenderGraphPassKindTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphDLSSRRMotionVectorContractTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphRuntimeSettingsDeclarationTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphRuntimeRebuildDirtyTest);
METALLIC_REGISTER_RHI_TEST(RenderSampleLoadTest);
METALLIC_REGISTER_RHI_TEST(GPUDrivenSceneCatalogTest);
METALLIC_REGISTER_RHI_TEST(RenderSampleFallbackAndValidationTest);
METALLIC_REGISTER_RHI_TEST(RenderGraphSceneRealtimeGITest);
METALLIC_REGISTER_RHI_TEST(RenderGraphValidationTest);

} // namespace
} // namespace metallic::tests::rg_core_tests
