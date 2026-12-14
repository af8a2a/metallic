#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanStreamline.h"
#include "Runtime/Render/Material/RayMaterialQueue.h"
#include "Runtime/Render/Profiling/CPUPhaseTrace.h"
#include "Runtime/Render/RenderGraph/RenderGraphInternal.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/SceneLighting.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace metallic::render {

using namespace detail;

namespace {

uint32_t previewReadbackTexelByteSize(Format format)
{
    switch (format) {
    case Format::R8Unorm:
    case Format::R8Snorm:
    case Format::R8Uint:
    case Format::R8Sint:
        return 1;
    case Format::RG8Unorm:
    case Format::RG8Snorm:
    case Format::RG8Uint:
    case Format::RG8Sint:
    case Format::BGRA4Unorm:
    case Format::R16Unorm:
    case Format::R16Snorm:
    case Format::R16Uint:
    case Format::R16Sint:
    case Format::R16Sfloat:
        return 2;
    case Format::BGRA8Unorm:
    case Format::BGRA8sRGB:
    case Format::RGBA8Unorm:
    case Format::RGBA8Snorm:
    case Format::RGBA8sRGB:
    case Format::RGBA8Uint:
    case Format::RGBA8Sint:
    case Format::RG16Unorm:
    case Format::RG16Snorm:
    case Format::RG16Uint:
    case Format::RG16Sint:
    case Format::RG16Sfloat:
    case Format::R32Uint:
    case Format::R32Sint:
    case Format::R32Sfloat:
    case Format::A2B10G10R10UnormPack32:
    case Format::A2R10G10B10UintPack32:
    case Format::B10G11R11UfloatPack32:
    case Format::E5B9G9R9UfloatPack32:
    case Format::D32Sfloat:
        return 4;
    case Format::RGBA16Sfloat:
        return 8;
    case Format::RGBA32Sfloat:
    case Format::RGBA32Uint:
        return 16;
    default:
        return 0;
    }
}

float halfToFloat(uint16_t value)
{
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16u;
    uint32_t exponent = (value >> 10u) & 0x1fu;
    uint32_t mantissa = value & 0x03ffu;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 113u;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1u;
                --exponent;
            }
            mantissa &= 0x03ffu;
            bits = sign | (exponent << 23u) | (mantissa << 13u);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13u);
    } else {
        bits = sign | ((exponent + 112u) << 23u) | (mantissa << 13u);
    }
    return std::bit_cast<float>(bits);
}

uint8_t floatToUnorm8(float value)
{
    if (!(value > 0.0f)) {
        return 0;
    }
    if (value >= 1.0f) {
        return 255;
    }
    return static_cast<uint8_t>(value * 255.0f + 0.5f);
}

bool convertPreviewReadback(
    Format format,
    const void* source,
    size_t pixelCount,
    std::vector<uint32_t>& destination)
{
    if (source == nullptr || destination.size() != pixelCount) {
        return false;
    }
    const uint32_t texelByteSize = previewReadbackTexelByteSize(format);
    if (texelByteSize > 0 && texelByteSize <= 4) {
        std::fill(destination.begin(), destination.end(), 0u);
        std::memcpy(destination.data(), source, pixelCount * texelByteSize);
        return true;
    }
    if (format == Format::RGBA32Uint) {
        const auto* sourceBytes = static_cast<const std::byte*>(source);
        auto* destinationBytes = reinterpret_cast<uint8_t*>(destination.data());
        for (size_t i = 0; i < pixelCount * 4; ++i) {
            uint32_t value;
            std::memcpy(&value, sourceBytes + i * sizeof(uint32_t), sizeof(value));
            destinationBytes[i] = uint8_t(std::min(value,255u));
        }
        return true; // Raw readback retains full integer IDs; preview is diagnostic only.
    }
    if (format == Format::RGBA32Sfloat) {
        const auto* sourceBytes = static_cast<const std::byte*>(source);
        auto* destinationBytes = reinterpret_cast<uint8_t*>(destination.data());
        for (size_t i = 0; i < pixelCount * 4; ++i) {
            float value;
            std::memcpy(&value, sourceBytes + i * sizeof(float), sizeof(float));
            destinationBytes[i] = floatToUnorm8(value);
        }
        return true;
    }
    if (format != Format::RGBA16Sfloat) {
        return false;
    }

    const auto* sourceBytes = static_cast<const uint8_t*>(source);
    auto* destinationBytes = reinterpret_cast<uint8_t*>(destination.data());
    for (size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex) {
        for (size_t component = 0; component < 4; ++component) {
            uint16_t half = 0;
            std::memcpy(
                &half,
                sourceBytes + (pixelIndex * 4u + component) * sizeof(uint16_t),
                sizeof(half));
            destinationBytes[pixelIndex * 4u + component] = floatToUnorm8(halfToFloat(half));
        }
    }
    return true;
}

} // namespace

struct RenderGraphPreviewRenderer::Impl {
    Impl() : executor(subsystemHost, world) {}

    ~Impl()
    {
        if (device != nullptr) {
            (void)device->waitIdle();
        }
        if (commandPool != nullptr) {
            (void)commandPool->reset();
        }
        (void)frameContext.reset();
        (void)submissions.reset();
    }

    std::unique_ptr<Device> ownedDevice;
    Device* device = nullptr;
    Queue* graphicsQueue = nullptr;
    std::unique_ptr<CommandPool> commandPool;
    std::unique_ptr<CommandBuffer> commandBuffer;
    QueueSubmissionTracker submissions;
    RenderFrameContext frameContext;
    std::unique_ptr<Buffer> readbackBuffer;
    RenderSubsystemHost subsystemHost;
    RenderWorld world;
    RenderGraphExecutor executor;
    HistoryResourceManager historyResources;
    std::vector<uint32_t> pixels;
    std::vector<std::byte> rawReadback;
    Format rawFormat = Format::Unknown;
    bool rawReadbackEnabled = false;
    bool enableStreamline = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t readbackWidth = 0;
    uint32_t readbackHeight = 0;
    uint32_t readbackTexelByteSize = 0;
    uint64_t historyFrameIndex = 0;
    uint32_t recordingWorkerLimit = 0;
    std::string lastLog;

    Result<> finishOffscreenFrame()
    {
        if (!enableStreamline) { return {}; }
        // Preview owns no swapchain. Its completed evaluations still need the
        // common plugin's per-frame bookkeeping and tagged-resource retirement.
        auto result = vulkan::notifyStreamlineOffscreenFrame();
        if (!result) { lastLog = resultMessage("Streamline offscreen frame completion", result); }
        return result;
    }

    Result<> ensureReadback(uint32_t newWidth, uint32_t newHeight, uint32_t texelByteSize)
    {
        if (device == nullptr || newWidth == 0 || newHeight == 0 || texelByteSize == 0) {
            return makeError(Error::InvalidArgument);
        }
        const uint32_t allocationTexelByteSize = std::max(texelByteSize, 4u);
        if (readbackBuffer != nullptr &&
            readbackWidth == newWidth &&
            readbackHeight == newHeight &&
            readbackTexelByteSize == allocationTexelByteSize) {
            return {};
        }
        readbackBuffer.reset();
        const uint64_t byteSize =
            static_cast<uint64_t>(newWidth) *
            static_cast<uint64_t>(newHeight) *
            allocationTexelByteSize;
        Result<> result = device->createBuffer(BufferDesc{
                .size = byteSize,
                .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback,
            }).transform([&](auto rhiValue) { readbackBuffer = std::move(rhiValue); });
        if (!result) {
            return result;
        }
        readbackWidth = newWidth;
        readbackHeight = newHeight;
        readbackTexelByteSize = allocationTexelByteSize;
        pixels.resize(static_cast<size_t>(newWidth) * static_cast<size_t>(newHeight));
        return {};
    }
};

RenderGraphPreviewRenderer::RenderGraphPreviewRenderer()
    : impl_(std::make_unique<Impl>())
{
}

RenderGraphPreviewRenderer::~RenderGraphPreviewRenderer() = default;
RenderGraphPreviewRenderer::RenderGraphPreviewRenderer(RenderGraphPreviewRenderer&&) noexcept = default;
RenderGraphPreviewRenderer& RenderGraphPreviewRenderer::operator=(RenderGraphPreviewRenderer&&) noexcept = default;

void RenderGraphPreviewRenderer::setRecordingWorkerLimit(uint32_t limit)
{
    impl_->recordingWorkerLimit = limit;
}

void RenderGraphPreviewRenderer::setEnvironment(EnvironmentSettings environment)
{
    impl_->world.setEnvironment(std::move(environment));
}

bool RenderGraphPreviewRenderer::setLighting(scene::LightingSettings lighting)
{
    return impl_->world.setLighting(std::move(lighting));
}

bool RenderGraphPreviewRenderer::setWorldEnvironment(environment::WorldEnvironment environment)
{
    return impl_->world.setWorldEnvironment(std::move(environment));
}

void RenderGraphPreviewRenderer::setDebugObserver(IRenderDebugObserver* observer)
{
    impl_->executor.setDebugObserver(observer);
}

void RenderGraphPreviewRenderer::bindRuntimeScene(const scene::Scene* scene)
{
    impl_->executor.bindRuntimeScene(scene);
}

void RenderGraphPreviewRenderer::bindRenderView(RenderView* view)
{
    impl_->executor.bindRenderView(view);
}

RenderSubsystemHost* RenderGraphPreviewRenderer::subsystemHost()
{
    return &impl_->subsystemHost;
}

Device* RenderGraphPreviewRenderer::device() const
{
    return impl_->device;
}

const RenderSubsystemHost* RenderGraphPreviewRenderer::subsystemHost() const
{
    return &impl_->subsystemHost;
}

const RenderGraphExecutionStats& RenderGraphPreviewRenderer::executionStats() const
{
    return impl_->executor.executionStats();
}

DeviceDesc RenderGraphPreviewRenderer::defaultDeviceDesc(bool enableValidation, bool enableRayQuery, bool enableAftermath,
    bool enableSynchronizationValidation, ValidationSink validationSink, bool enableStreamline)
{
    return DeviceDesc{
        .applicationName = "Metallic RenderGraph Preview",
        .enableValidation = enableValidation,
        .enableSynchronizationValidation = enableSynchronizationValidation,
        .enableBindlessDescriptorHeap = true,
        .enableShaderObject = true,
        .enableMeshShader = true,
        .enableTaskShader = true,
        .enableTaskShaderSubgroupBallot = true,
        .enableGeometryShader = true,
        .enableSubgroupSizeControl = true,
        .enableComputeFullSubgroups = true,
        .preferredTaskSubgroupSize = 32,
        .enableRayTracingAccelerationStructure = enableRayQuery,
        .enableRayQuery = enableRayQuery,
        .enableRayTracingPipeline = enableRayQuery,
        .enableRayTracingInvocationReorder = enableRayQuery,
        .enableClusterAccelerationStructure = enableRayQuery,
        .validationSink = validationSink,
        .enableAsyncCompute = true,
        .enableStreamline = enableStreamline,
        .enableAftermath = enableAftermath,
    };
}

Result<> RenderGraphPreviewRenderer::initialize(bool enableValidation, bool enableRayQuery, bool enableAftermath,
    bool enableSynchronizationValidation, ValidationSink validationSink, bool enableStreamline)
{
    Result<> result = createDevice(defaultDeviceDesc(enableValidation, enableRayQuery, enableAftermath,
            enableSynchronizationValidation, validationSink, enableStreamline))
        .transform([&](auto rhiValue) {
            impl_->ownedDevice = std::move(rhiValue);
            impl_->device = impl_->ownedDevice.get();
        });
    if (!result) {
        return result;
    }

    return initializeWithDevice(*impl_->device, enableStreamline);
}

Result<> RenderGraphPreviewRenderer::initializeWithDevice(Device& externalDevice, bool enableStreamline)
{
    if (impl_->ownedDevice.get() != &externalDevice) {
        impl_->ownedDevice.reset();
        impl_->device = &externalDevice;
    }

    impl_->enableStreamline = enableStreamline;
    impl_->graphicsQueue = impl_->device->getQueue(QueueType::Graphics);
    if (impl_->graphicsQueue == nullptr) {
        return makeError(Error::Unsupported);
    }

    Result<> result = impl_->device->createCommandPool(*impl_->graphicsQueue).transform([&](auto rhiValue) { impl_->commandPool = std::move(rhiValue); });
    if (!result) {
        return result;
    }
    result = impl_->commandPool->createCommandBuffer().transform([&](auto rhiValue) { impl_->commandBuffer = std::move(rhiValue); });
    if (!result) {
        return result;
    }
    result = impl_->historyResources.initialize(*impl_->device);
    if (!result) {
        return result;
    }
    return impl_->submissions.initialize(*impl_->device, *impl_->graphicsQueue);
}

Result<> RenderGraphPreviewRenderer::render(RenderGraph& graph, uint32_t newWidth, uint32_t newHeight)
{
    return render(graph, newWidth, newHeight, graph.firstOutputName());
}

Result<> RenderGraphPreviewRenderer::render(
    RenderGraph& graph,
    uint32_t newWidth,
    uint32_t newHeight,
    std::string_view outputName, bool readback)
{
    profiling::CPUPhase phase("preview.preflight");
    if (impl_->device == nullptr ||
        impl_->graphicsQueue == nullptr ||
        impl_->commandPool == nullptr ||
        impl_->commandBuffer == nullptr ||
        newWidth == 0 ||
        newHeight == 0) {
        return makeError(Error::InvalidArgument);
    }

    const std::string resolvedOutputName = outputName.empty()
        ? graph.firstOutputName()
        : std::string(outputName);
    if (resolvedOutputName.empty()) {
        impl_->lastLog = "RenderGraph preview output resource is missing";
        return makeError(Error::InvalidArgument);
    }

    phase.next("preview.previousReadbackWait");
    Result<> result = impl_->frameContext.wait();
    if (!result) {
        return result;
    }

    phase.next("preview.compileCheck");
    const bool outputCompiled = impl_->executor.compiled() &&
        impl_->executor.isExportedOutput(resolvedOutputName);
    const bool needsCompile =
        graph.dirty() ||
        !impl_->executor.compiled() ||
        impl_->executor.width() != newWidth ||
        impl_->executor.height() != newHeight ||
        !outputCompiled;
    if (needsCompile) {
        phase.next("preview.compile");
        result = impl_->device->waitIdle();
        if (!result) {
            return result;
        }
        impl_->historyResources.invalidateAll();
        impl_->historyFrameIndex = 0;
        RenderGraphCompileOptions options;
        options.extraOutputs.push_back(resolvedOutputName);
        options.enablePreviewOutputAccess = true;
        const char* aliasing = std::getenv("METALLIC_RENDER_GRAPH_TEXTURE_ALIASING");
        options.enableTextureAliasing = aliasing != nullptr && std::string_view(aliasing) == "1";
        const char* bufferAliasing = std::getenv("METALLIC_RENDER_GRAPH_BUFFER_ALIASING");
        options.enableBufferAliasing = bufferAliasing != nullptr && std::string_view(bufferAliasing) == "1";
        result = impl_->executor.compile(
            *impl_->device,
            graph,
            newWidth,
            newHeight,
            options,
            impl_->lastLog);
        if (!result) {
            return result;
        }
        graph.clearDirty();
    } else {
        phase.next("preview.syncProperties");
        impl_->executor.syncRuntimeProperties(graph);
    }

    phase.next("preview.outputCheck");
    RenderGraphResource* output = impl_->executor.outputResource(resolvedOutputName);
    if (output == nullptr) {
        impl_->lastLog = std::string("RenderGraph preview output resource is missing '") + resolvedOutputName + "'";
        return makeError(Error::InvalidArgument);
    }
    if (output->type != RenderGraphResourceType::Texture2D || output->texture == nullptr ||
        output->desc.type != TextureType::Texture2D || output->desc.layerCount != 1) {
        impl_->lastLog = std::string("RenderGraph preview output is not a Texture2D '") + resolvedOutputName + "'";
        return makeError(Error::InvalidArgument);
    }
    const uint32_t outputWidth = output->desc.width;
    const uint32_t outputHeight = output->desc.height;
    const uint32_t outputTexelByteSize = previewReadbackTexelByteSize(output->desc.format);
    if (outputWidth == 0 || outputHeight == 0 || outputTexelByteSize == 0) {
        impl_->lastLog =
            std::string("RenderGraph preview output has an unsupported readback format '") +
            resolvedOutputName + "'";
        return makeError(Error::Unsupported);
    }

    const auto validateRayMaterialStatus = [&]() -> Result<> {
        for (const auto& node : graph.nodes()) {
            RenderGraphResource* statusRes = impl_->executor.outputResource(node.name + ".rayMaterialQueueStatus");
            if (statusRes == nullptr || statusRes->type != RenderGraphResourceType::Buffer ||
                statusRes->buffer == nullptr) {
                continue;
            }
            RayMaterialQueueFrameStatus status{};
            std::string diagnostic;
            if (const Result<> valid = readAndValidateRayMaterialQueueStatus(*statusRes->buffer, status, diagnostic, true); !valid) {
                spdlog::error("[RenderGraphPreviewRenderer] {}: {}", node.name, diagnostic);
                impl_->lastLog = diagnostic;
                impl_->pixels.clear();
                impl_->rawReadback.clear();
                impl_->rawFormat = Format::Unknown;
                return valid;
            }
        }
        return {};
    };

    if (!readback) {
        ++impl_->historyFrameIndex;
        phase.next("preview.execute");
        result = impl_->executor.execute(RenderGraphSubmitDesc{.graphicsQueue = impl_->graphicsQueue,
            .computeQueue = impl_->device->getQueue(QueueType::Compute), .historyResources = &impl_->historyResources,
            .recordingWorkerLimit = impl_->recordingWorkerLimit});
        phase.next("preview.waitAndCollect");
        if (result) { result = impl_->executor.waitForSubmittedWork(); }
        if (result) { result = impl_->finishOffscreenFrame(); }
        if (result) { result = validateRayMaterialStatus(); }
        phase.next("preview.finish");
        impl_->pixels.clear();
        impl_->rawReadback.clear();
        impl_->rawFormat = Format::Unknown;
        impl_->width = outputWidth;
        impl_->height = outputHeight;
        return result;
    }
    phase.next("preview.readbackSetup");
    result = impl_->ensureReadback(outputWidth, outputHeight, outputTexelByteSize);
    if (!result) {
        return result;
    }

    impl_->pixels.resize(static_cast<size_t>(outputWidth) * outputHeight);
    result = impl_->frameContext.begin(impl_->historyFrameIndex);
    if (!result) {
        return result;
    }
    struct RecordingScope {
        Impl& impl;
        RenderGraph& graph;
        ~RecordingScope()
        {
            if (impl.frameContext.recording()) {
                (void)impl.commandPool->reset();
                impl.frameContext.cancel();
                impl.historyResources.invalidateAll();
                graph.markDirty();
            }
        }
    } recordingScope{*impl_, graph};
    result = impl_->commandPool->reset();
    if (!result) {
        return result;
    }
    result = impl_->commandBuffer->begin(impl_->frameContext.submissionContext());
    if (!result) {
        return result;
    }

    ++impl_->historyFrameIndex;
    phase.next("preview.execute");
    result = impl_->executor.execute(RenderGraphSubmitDesc{.graphicsQueue = impl_->graphicsQueue,
        .computeQueue = impl_->device->getQueue(QueueType::Compute), .historyResources = &impl_->historyResources,
        .recordingWorkerLimit = impl_->recordingWorkerLimit});
    if (!result) {
        return result;
    }

    phase.next("preview.readbackRecord");
    if (impl_->readbackBuffer == nullptr) {
        impl_->lastLog = std::string("RenderGraph preview output resource is missing '") + resolvedOutputName + "'";
        return makeError(Error::InvalidArgument);
    }
    result = impl_->executor.transitionOutput(
        *impl_->commandBuffer,
        resolvedOutputName,
        ResourceState::TransferSource);
    if (!result) {
        return result;
    }
    if (auto commandResult = (impl_->readbackBuffer.get())->slice().and_then([&](const auto& bufferSlice) { return impl_->commandBuffer->copyTextureToBuffer(BufferTextureRegion{
        .texture = output->texture,
        .buffer = bufferSlice,
        .width = outputWidth,
        .height = outputHeight,
        .depth = 1,
        .mipLevel = 0,
        .baseLayer = 0,
    }); }); !commandResult) { return commandResult; }

    result = impl_->commandBuffer->end();
    if (!result) {
        return result;
    }

    CommandBuffer* commandBuffers[] = {impl_->commandBuffer.get()};
    phase.next("preview.readbackSubmit");
    result = impl_->submissions.submit(QueueSubmitDesc{
        .commandBuffers = {commandBuffers, 1},
    }, impl_->frameContext);
    if (!result) {
        return result;
    }
    phase.next("preview.readbackWait");
    result = impl_->frameContext.wait();
    if (!result) {
        return result;
    }
    result = impl_->finishOffscreenFrame();
    if (!result) { return result; }
    result = validateRayMaterialStatus();
    if (!result) { return result; }

    phase.next("preview.readbackConvert");
    impl_->readbackBuffer->invalidate();
    void* mapped = impl_->readbackBuffer->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    const size_t pixelCount = static_cast<size_t>(outputWidth) * static_cast<size_t>(outputHeight);
    const auto* bytes = static_cast<const std::byte*>(mapped);
    if (impl_->rawReadbackEnabled) {
        impl_->rawReadback.assign(bytes, bytes + pixelCount * outputTexelByteSize);
        impl_->rawFormat = output->desc.format;
    }
    if (!convertPreviewReadback(output->desc.format, mapped, pixelCount, impl_->pixels)) {
        impl_->readbackBuffer->unmap();
        impl_->lastLog =
            std::string("RenderGraph preview could not convert output readback '") +
            resolvedOutputName + "'";
        return makeError(Error::Unsupported);
    }
    impl_->readbackBuffer->unmap();

    impl_->width = outputWidth;
    impl_->height = outputHeight;
    return {};
}

Result<> RenderGraphPreviewRenderer::readbackOutput(
    std::string_view outputName,
    std::vector<std::byte>& outBytes,
    Format* outFormat)
{
    std::vector<std::vector<std::byte>> batchBytes;
    std::vector<Format> batchFormats;
    Result<> result = readbackOutputs(
        std::span<const std::string_view>(&outputName, 1),
        batchBytes,
        outFormat != nullptr ? &batchFormats : nullptr);
    if (!result) {
        return result;
    }
    outBytes = std::move(batchBytes[0]);
    if (outFormat != nullptr) {
        *outFormat = batchFormats[0];
    }
    return {};
}

Result<> RenderGraphPreviewRenderer::readbackOutputs(
    std::span<const std::string_view> outputNames,
    std::vector<std::vector<std::byte>>& outBytes,
    std::vector<Format>* outFormats)
{
    outBytes.clear();
    if (outFormats != nullptr) {
        outFormats->clear();
    }
    if (outputNames.empty()) {
        return {};
    }
    if (impl_->device == nullptr ||
        impl_->graphicsQueue == nullptr ||
        impl_->commandPool == nullptr ||
        impl_->commandBuffer == nullptr ||
        !impl_->executor.compiled()) {
        return makeError(Error::InvalidArgument);
    }

    Result<> result = impl_->frameContext.wait();
    if (!result) {
        return result;
    }

    struct Target {
        std::string name;
        RenderGraphResource* resource = nullptr;
        uint64_t offset = 0;
        uint64_t byteSize = 0;
    };
    std::vector<Target> targets;
    targets.reserve(outputNames.size());
    uint64_t totalBytes = 0;
    for (const std::string_view outputName : outputNames) {
        if (outputName.empty()) {
            impl_->lastLog = "RenderGraph preview readback output name is empty";
            return makeError(Error::InvalidArgument);
        }
        std::string name(outputName);
        RenderGraphResource* output = impl_->executor.outputResource(name);
        if (output == nullptr) {
            impl_->lastLog = std::string("RenderGraph preview output resource is missing '") + name + "'";
            return makeError(Error::InvalidArgument);
        }
        if (output->type != RenderGraphResourceType::Texture2D || output->texture == nullptr ||
            output->desc.type != TextureType::Texture2D || output->desc.layerCount != 1) {
            impl_->lastLog = std::string("RenderGraph preview output is not a Texture2D '") + name + "'";
            return makeError(Error::InvalidArgument);
        }
        const uint32_t texelByteSize = previewReadbackTexelByteSize(output->desc.format);
        if (output->desc.width == 0 || output->desc.height == 0 || texelByteSize == 0) {
            impl_->lastLog = std::string("RenderGraph preview output has an unsupported readback format '") + name + "'";
            return makeError(Error::Unsupported);
        }
        totalBytes = (totalBytes + 15u) & ~uint64_t(15u);
        const uint64_t byteSize =
            static_cast<uint64_t>(output->desc.width) *
            static_cast<uint64_t>(output->desc.height) *
            static_cast<uint64_t>(texelByteSize);
        targets.push_back(Target{
            .name = std::move(name),
            .resource = output,
            .offset = totalBytes,
            .byteSize = byteSize,
        });
        totalBytes += byteSize;
    }

    std::unique_ptr<Buffer> staging;
    result = impl_->device->createBuffer(BufferDesc{
            .size = totalBytes,
            .usage = BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::HostReadback,
        }).transform([&](auto rhiValue) { staging = std::move(rhiValue); });
    if (!result) {
        return result;
    }

    result = impl_->frameContext.begin(impl_->historyFrameIndex);
    if (!result) {
        return result;
    }
    struct ReadbackRecordingScope {
        Impl& impl;
        ~ReadbackRecordingScope()
        {
            if (impl.frameContext.recording()) {
                (void)impl.commandPool->reset();
                impl.frameContext.cancel();
            }
        }
    } recordingScope{*impl_};

    result = impl_->commandPool->reset();
    if (!result) {
        return result;
    }
    result = impl_->commandBuffer->begin(impl_->frameContext.submissionContext());
    if (!result) {
        return result;
    }

    for (const Target& target : targets) {
        result = impl_->executor.transitionOutput(
            *impl_->commandBuffer,
            target.name,
            ResourceState::TransferSource);
        if (!result) {
            return result;
        }
        result = staging->slice({target.offset, target.byteSize}).and_then([&](const auto& bufferSlice) {
            return impl_->commandBuffer->copyTextureToBuffer(BufferTextureRegion{
                .texture = target.resource->texture,
                .buffer = bufferSlice,
                .width = target.resource->desc.width,
                .height = target.resource->desc.height,
                .depth = 1,
                .mipLevel = 0,
                .baseLayer = 0,
            });
        });
        if (!result) {
            return result;
        }
    }

    result = impl_->commandBuffer->end();
    if (!result) {
        return result;
    }

    CommandBuffer* commandBuffers[] = {impl_->commandBuffer.get()};
    result = impl_->submissions.submit(QueueSubmitDesc{
        .commandBuffers = {commandBuffers, 1},
    }, impl_->frameContext);
    if (!result) {
        return result;
    }
    result = impl_->frameContext.wait();
    if (!result) {
        return result;
    }

    staging->invalidate();
    void* mapped = staging->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    const auto* base = static_cast<const std::byte*>(mapped);
    outBytes.resize(targets.size());
    if (outFormats != nullptr) {
        outFormats->resize(targets.size());
    }
    for (size_t index = 0; index < targets.size(); ++index) {
        const Target& target = targets[index];
        outBytes[index].assign(base + target.offset, base + target.offset + target.byteSize);
        if (outFormats != nullptr) {
            (*outFormats)[index] = target.resource->desc.format;
        }
    }
    staging->unmap();
    return {};
}
Result<std::vector<RenderGraphExecutionStats>> RenderGraphPreviewRenderer::collectCompletedGpuExecutionStats()
{
    return impl_->executor.collectCompletedGpuExecutionStats();
}

void RenderGraphPreviewRenderer::setExecutionCaptureEnabled(bool enabled)
{
    impl_->executor.setExecutionCaptureEnabled(enabled);
}

std::shared_ptr<const RenderGraphExecutionSnapshot> RenderGraphPreviewRenderer::executionSnapshot() const
{
    return impl_->executor.executionSnapshot();
}

const std::vector<uint32_t>& RenderGraphPreviewRenderer::pixels() const
{
    return impl_->pixels;
}

const std::vector<std::byte>& RenderGraphPreviewRenderer::readbackBytes() const
{
    return impl_->rawReadback;
}

Format RenderGraphPreviewRenderer::readbackFormat() const
{
    return impl_->rawFormat;
}

void RenderGraphPreviewRenderer::setRawReadbackEnabled(bool enabled)
{
    impl_->rawReadbackEnabled = enabled;
    impl_->rawReadback.clear();
    impl_->rawFormat = Format::Unknown;
}

uint32_t RenderGraphPreviewRenderer::width() const
{
    return impl_->width;
}

uint32_t RenderGraphPreviewRenderer::height() const
{
    return impl_->height;
}

const std::string& RenderGraphPreviewRenderer::lastLog() const
{
    return impl_->lastLog;
}

} // namespace metallic::render
