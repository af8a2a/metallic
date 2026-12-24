#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/LightingKernelParameters.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/Core/OpenEXRColor.h"
#include "Runtime/Render/Environment/OpenEXRDecode.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numbers>
#include <span>
#include <utility>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace metallic::render {
namespace {

std::filesystem::path resolvedEnvironmentPath(const std::filesystem::path& path)
{
    if (path.empty() || path.is_absolute()) {
        return path;
    }
    return std::filesystem::path(PROJECT_SOURCE_DIR) / path;
}

struct EnvironmentUploadResources {
    std::unique_ptr<Buffer> radiance;
    std::unique_ptr<Buffer> sphericalHarmonicsPartials;
};

constexpr uint32_t kEnvironmentSHCoefficientCount = 9;
constexpr uint32_t kEnvironmentSHThreadCount = 128;
constexpr uint32_t kEnvironmentSHMaxDispatchWidth = 65535;
constexpr uint64_t kEnvironmentSpecularBytes = 256ull * 128 * 8 * sizeof(std::array<float, 4>);

struct FilteredEnvironmentSpecular {
    std::unique_ptr<Texture> texture;
    std::unique_ptr<TextureView> view;
    SamplerDesc sampler{
        .minFilter = SamplerFilter::Linear,
        .magFilter = SamplerFilter::Linear,
        .mipFilter = SamplerFilter::Nearest,
        .addressU = SamplerAddressMode::Repeat,
        .addressV = SamplerAddressMode::ClampToEdge,
        .addressW = SamplerAddressMode::ClampToEdge,
        .minLod = 0.0f,
        .maxLod = 0.0f,
    };

    Result<> initialize(Device& device, std::string& log)
    {
        const auto native = vulkan::nativeDevice(device);
        VkFormatProperties properties{};
        native.instanceFunctions->vkGetPhysicalDeviceFormatProperties(
            native.physicalDevice, VK_FORMAT_R32G32B32A32_SFLOAT, &properties);
        constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
        if ((properties.optimalTilingFeatures & required) != required) { return {}; }

        auto result = device.createTexture({
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination | TextureUsageBits::TransferSource,
            .format = Format::RGBA32Sfloat,
            .width = 256,
            .height = 128,
            .depth = 1,
            .mipCount = 1,
            .layerCount = 8,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
        }).transform([&](auto value) { texture = std::move(value); });
        if (!result) { log = "Environment filterable specular texture allocation failed"; return result; }
        result = device.createTextureView(*texture, {
            .format = Format::RGBA32Sfloat,
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 8},
        }).transform([&](auto value) { view = std::move(value); });
        if (!result) { log = "Environment filterable specular texture view creation failed"; }
        return result;
    }

    Result<> copyFrom(CommandBuffer& commands, Buffer& source)
    {
        if (texture == nullptr) { return {}; }
        const BufferBarrierDesc sourceToTransfer{
            .buffer = &source,
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        };
        const TextureBarrierDesc textureToTransfer{
            .texture = texture.get(),
            .oldLayout = TextureLayout::Undefined,
            .newLayout = TextureLayout::TransferDestination,
            .before = {},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 8},
        };
        auto result = commands.synchronize({.textures = {&textureToTransfer, 1}, .buffers = {&sourceToTransfer, 1}});
        if (!result) { return result; }
        result = source.slice({0, kEnvironmentSpecularBytes}).and_then([&](const auto& bufferSlice) {
            return commands.copyBufferToTexture({.texture = texture.get(), .buffer = bufferSlice,
                .width = 256, .height = 128, .depth = 1, .mipLevel = 0, .baseLayer = 0, .layerCount = 8});
        });
        if (!result) { return result; }
        const TextureBarrierDesc textureToRead{
            .texture = texture.get(),
            .oldLayout = TextureLayout::TransferDestination,
            .newLayout = TextureLayout::ShaderRead,
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 8},
        };
        return commands.synchronize({.textures = {&textureToRead, 1}});
    }
};

} // namespace

struct EnvironmentLightingSubsystem::DecodedEnvironment {
    uint64_t generation = 0;
    std::vector<float> pixels;
    // Component offsets into pixels, including the unchanged full-resolution base.
    std::vector<size_t> mipOffsets{0};
    uint32_t width = 1;
    uint32_t height = 1;
    bool mapAvailable = false;
    bool placeholder = false;
    std::string error;

    void buildMipChain()
    {
        uint32_t sourceWidth = width, sourceHeight = height;
        while (sourceWidth > 1 || sourceHeight > 1) {
            const uint32_t targetWidth = std::max(sourceWidth / 2, 1u);
            const uint32_t targetHeight = std::max(sourceHeight / 2, 1u);
            const size_t sourceOffset = mipOffsets.back(), targetOffset = pixels.size();
            pixels.resize(targetOffset + size_t(targetWidth) * targetHeight * 4);
            // Integrate the covered spherical area, including fractional source
            // texels for NPOT images. An unweighted box overweights the poles.
            for (uint32_t y = 0; y < targetHeight; ++y) {
                const double y0 = double(y) * sourceHeight / targetHeight;
                const double y1 = double(y + 1) * sourceHeight / targetHeight;
                const uint32_t beginY = static_cast<uint32_t>(std::floor(y0));
                const uint32_t endY = std::min(static_cast<uint32_t>(std::ceil(y1)), sourceHeight);
                std::array<double, 3> latitudeWeights{};
                for (uint32_t sy = beginY; sy < endY; ++sy) {
                    latitudeWeights[sy - beginY] =
                        std::cos(std::numbers::pi * std::max(y0, double(sy)) / sourceHeight) -
                        std::cos(std::numbers::pi * std::min(y1, double(sy + 1)) / sourceHeight);
                }
                for (uint32_t x = 0; x < targetWidth; ++x) {
                    const double x0 = double(x) * sourceWidth / targetWidth;
                    const double x1 = double(x + 1) * sourceWidth / targetWidth;
                    const uint32_t beginX = static_cast<uint32_t>(std::floor(x0));
                    const uint32_t endX = std::min(static_cast<uint32_t>(std::ceil(x1)), sourceWidth);
                    std::array<double, 4> sum{};
                    double weightSum = 0.0;
                    for (uint32_t sy = beginY; sy < endY; ++sy) {
                        for (uint32_t sx = beginX; sx < endX; ++sx) {
                            const double weight = latitudeWeights[sy - beginY] *
                                (std::min(x1, double(sx + 1)) - std::max(x0, double(sx)));
                            const size_t index = sourceOffset + (size_t(sy) * sourceWidth + sx) * 4;
                            for (uint32_t channel = 0; channel < 4; ++channel) {
                                const float value = pixels[index + channel];
                                sum[channel] += (std::isfinite(value) ? std::max(value, 0.0f) : 0.0f) * weight;
                            }
                            weightSum += weight;
                        }
                    }
                    const size_t index = targetOffset + (size_t(y) * targetWidth + x) * 4;
                    for (uint32_t channel = 0; channel < 4; ++channel) {
                        pixels[index + channel] = static_cast<float>(sum[channel] / weightSum);
                    }
                }
            }
            mipOffsets.push_back(targetOffset);
            sourceWidth = targetWidth;
            sourceHeight = targetHeight;
        }
    }
};

struct EnvironmentLightingSubsystem::DecodeJob {
    std::future<DecodedEnvironment> future;
};

struct EnvironmentLightingSubsystem::GPUPrecompute {
    ComputeKernel program;
    Device* device = nullptr;

    Result<> initialize(Device& device, std::string& log)
    {
        ShaderCompileResult compileResult;
        Result<> result = ShaderRegistry::instance().getShader(SlangShaderDesc{
                .moduleName = "Features/Environment/EnvironmentLightingPrecompute",
                .entryPointName = "environmentLightingPrecomputeMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            }, compileResult.diagnostics).transform([&](auto value) { compileResult = std::move(value); });
        if (!result) {
            log = "EnvironmentLightingSubsystem failed to compile GPU SH precompute";
            if (!compileResult.diagnostics.empty()) {
                log += ": ";
                log += compileResult.diagnostics;
            }
            return result;
        }
        this->device = &device;
        return program.initialize(
            device,
            ComputeKernelDesc{
                .spirv = compileResult.spirv,
                .parameters = parameterAbi<EnvironmentLightingPrecomputeParams>(
                    kEnvironmentLightingPrecomputeABI, ParameterTransport::InlinePush),
                .debugName = "EnvironmentLightingPrecompute",
            },
            log);
    }

    Result<> build(
        CommandBuffer& commandBuffer,
        TextureView& radianceView,
        Buffer& partials,
        Buffer& coefficients,
        Buffer& specular,
        uint32_t width,
        uint32_t height,
        bool procedural)
    {
        const uint64_t texelCount = static_cast<uint64_t>(width) * height;
        const uint32_t partialCount = static_cast<uint32_t>(
            (texelCount + kEnvironmentSHThreadCount - 1u) / kEnvironmentSHThreadCount);
        const uint32_t dispatchWidth = std::min(partialCount, kEnvironmentSHMaxDispatchWidth);
        const uint32_t dispatchHeight =
            (partialCount + dispatchWidth - 1u) / dispatchWidth;
        auto registry = metallic::render::ResourceRegistry::forDevice(*device);
        if (!registry) { return makeError(registry.error()); }
        ParameterWriter writer(*device, **registry, metallic::render::RenderFrameContext::from(commandBuffer));
        EnvironmentLightingPrecomputeParams params{
            .radiance = writer.sampledImage(&radianceView),
            .partials = writer.bufferSpan(&partials, 16, 16),
            .coefficients = writer.bufferSpan(&coefficients, 16, 16),
            .specular = writer.bufferSpan(&specular, 16, 16),
        };
        EnvironmentLightingPrecomputePush push{
            .width = width,
            .height = height,
            .partialCount = partialCount,
            .dispatchWidth = dispatchWidth,
            .procedural = procedural ? 1u : 0u,
        };
        auto dispatch = [&](uint32_t x, uint32_t y = 1) -> Result<> {
            params.settings = push;
            auto encoded = writer.encode(params, kEnvironmentLightingPrecomputeABI, ParameterTransport::InlinePush);
            if (!encoded) { return makeError(encoded.error()); }
            return program.dispatch(commandBuffer, *encoded, x, y);
        };
        Result<> result = dispatch(dispatchWidth, dispatchHeight);
        if (!result) {
            return result;
        }
        BufferBarrierDesc partialsBarrier{
            .buffer = &partials,
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .range = {.offset = 0, .size = partials.desc().size},
        };
        if (auto commandResult = commandBuffer.synchronize(BarrierDesc{.buffers = {&partialsBarrier, 1}}); !commandResult) { return commandResult; }
        push.mode = 1;
        result = dispatch(kEnvironmentSHCoefficientCount);
        if (!result) { return result; }
        push.mode = 2;
        return dispatch(256 * 128 * 8 / kEnvironmentSHThreadCount);
    }
};

struct EnvironmentLightingSubsystem::Resources {
    std::unique_ptr<Texture> radiance;
    std::unique_ptr<TextureView> radianceView;
    ImportancePdfTexture pdf;
    std::unique_ptr<Buffer> sphericalHarmonicsBuffer;
    std::unique_ptr<Buffer> prefilteredSpecularBuffer;
    FilteredEnvironmentSpecular filteredSpecular;
    uint32_t width = 1;
    uint32_t height = 1;
    bool mapAvailable = false;
};

struct EnvironmentLightingSubsystem::PhysicalPublication {
    GPUAtmosphereParameters parameters{};
    AtmosphereResourcesGPU atmosphere;
    ImportancePdfTexture pdf;
    std::unique_ptr<Buffer> sphericalHarmonicsBuffer;
    std::unique_ptr<Buffer> prefilteredSpecularBuffer;
    FilteredEnvironmentSpecular filteredSpecular;
    std::unique_ptr<Buffer> partials;
    uint64_t revision = 0;
    uint64_t contentKey = 0;
    uint64_t mediumKey = 0;
    uint64_t mediumContentRevision = 0;
    uint64_t allocationGeneration = 0;
    uint64_t mediumAllocationGeneration = 0;
    uint64_t producerDedupKey = 0;
    uint64_t preparedFrameSerial = 0;
    GPUCompletionPoint completion;
    GPUCompletionPoint mediumCompletion;
    bool committed = false;
    bool cancelled = false;
    bool mediumShared = false;
    uint64_t lastUsedFrame = 0;
};

struct EnvironmentLightingSubsystem::MediumPublication {
    GPUAtmosphereParameters parameters{};
    uint64_t mediumKey = 0;
    uint64_t contentRevision = 0;
    uint64_t allocationGeneration = 0;
    AtmosphereResourcesGPU::SharedMediumHandle medium;
    GPUCompletionPoint completion;
    uint64_t lastUsedFrame = 0;
};

class EnvironmentLightingSubsystem::ShaderReload final : public RenderSubsystemShaderReload {
public:
    ShaderReload(
        EnvironmentLightingSubsystem& owner,
        ImportancePdfCompute pdfCompute,
        std::unique_ptr<GPUPrecompute> gpuPrecompute,
        std::shared_ptr<const AtmospherePrecomputeKernels> atmosphereKernels)
        : owner_(owner)
        , pdfCompute_(std::move(pdfCompute))
        , gpuPrecompute_(std::move(gpuPrecompute))
        , atmosphereKernels_(std::move(atmosphereKernels))
    {
    }

    void commit() noexcept override
    {
        owner_.pdfCompute_ = std::move(pdfCompute_);
        owner_.gpuPrecompute_ = std::move(gpuPrecompute_);
        owner_.requestInitialized_ = false;
        std::scoped_lock lock(owner_.physicalMutex_);
        owner_.atmosphereKernels_ = std::move(atmosphereKernels_);
        if (owner_.host_ != nullptr) {
            for (const auto& publication : owner_.physicalPublications_) { owner_.host_->retire(publication); }
            for (const auto& publication : owner_.pendingFramePublications_) { owner_.host_->retire(publication); }
            for (const auto& medium : owner_.mediumPublications_) {
                owner_.host_->retire(medium.medium.transmittanceOwner);
                owner_.host_->retire(medium.medium.multiScatteringOwner);
            }
        }
        owner_.physicalPublications_.clear();
        owner_.pendingFramePublications_.clear();
        owner_.mediumPublications_.clear();
    }

private:
    EnvironmentLightingSubsystem& owner_;
    ImportancePdfCompute pdfCompute_;
    std::unique_ptr<GPUPrecompute> gpuPrecompute_;
    std::shared_ptr<const AtmospherePrecomputeKernels> atmosphereKernels_;
};

EnvironmentLightingSubsystem::EnvironmentLightingSubsystem() = default;
EnvironmentLightingSubsystem::~EnvironmentLightingSubsystem() = default;

Result<> EnvironmentLightingSubsystem::initialize(
    const RenderSubsystemInitContext& context,
    std::string& log)
{
    device_ = &context.device;
    host_ = &context.host;
    if (const Desc* desc = context.host.configuration<EnvironmentLightingSubsystem>()) {
        desc_ = *desc;
    }
    desc_.maxDecodeJobs = std::max(desc_.maxDecodeJobs, 1u);
    Result<> result = pdfCompute_.initialize(context.device, log);
    if (!result) {
        return result;
    }
    gpuPrecompute_ = std::make_unique<GPUPrecompute>();
    return gpuPrecompute_->initialize(context.device, log);
}

void EnvironmentLightingSubsystem::onWorldChanged(RenderWorld* world)
{
    world_ = world;
    if (world_ == nullptr) {
        requestEnvironment(EnvironmentSettings{}, 0);
        return;
    }
    requestEnvironment(world_->environment(), world_->environmentRevision());
}

void EnvironmentLightingSubsystem::reloadEnvironment()
{
    requestInitialized_ = false;
    if (world_ != nullptr) {
        requestEnvironment(world_->environment(), world_->environmentRevision());
    }
}

void EnvironmentLightingSubsystem::requestEnvironment(
    const EnvironmentSettings& settings,
    uint64_t settingsRevision)
{
    if (requestInitialized_ &&
        requestedSettings_ == settings &&
        requestedSettingsRevision_ == settingsRevision) {
        return;
    }
    if (requestInitialized_ &&
        resolvedEnvironmentPath(requestedSettings_.path) == resolvedEnvironmentPath(settings.path) &&
        requestedSettings_.sourceColorSpace == settings.sourceColorSpace &&
        requestedSettings_.hasExplicitSourceColorSpace() == settings.hasExplicitSourceColorSpace()) {
        requestedSettings_ = settings;
        requestedSettingsRevision_ = settingsRevision;
        refreshSnapshot();
        return;
    }
    requestInitialized_ = true;
    requestedSettings_ = settings;
    requestedSettingsRevision_ = settingsRevision;
    const uint64_t generation = ++requestedGeneration_;
    snapshot_.settings = settings;
    snapshot_.settingsRevision = settingsRevision;
    snapshot_.status = EnvironmentLightingStatus::Loading;
    snapshot_.error.clear();
    pendingDecodePath_.clear();
    pendingDecodeGeneration_ = 0;

    const std::filesystem::path path = resolvedEnvironmentPath(settings.path);
    if (path.empty()) {
        auto decoded = std::make_unique<DecodedEnvironment>();
        decoded->generation = generation;
        decoded->pixels = {0.0f, 0.0f, 0.0f, 1.0f};
        readyDecode_ = std::move(decoded);
        return;
    }

    if (resources_ == nullptr) {
        auto placeholder = std::make_unique<DecodedEnvironment>();
        placeholder->generation = generation;
        placeholder->pixels = {0.0f, 0.0f, 0.0f, 1.0f};
        placeholder->placeholder = true;
        readyDecode_ = std::move(placeholder);
    }

    pendingDecodePath_ = path;
    pendingDecodeGeneration_ = generation;
    if (decodeJobs_.size() < desc_.maxDecodeJobs) {
        startDecodeJob(pendingDecodePath_, pendingDecodeGeneration_);
    }
}

void EnvironmentLightingSubsystem::startDecodeJob(
    const std::filesystem::path& path,
    uint64_t generation)
{
    if (path.empty() || generation == 0 || decodeJobs_.size() >= desc_.maxDecodeJobs) {
        return;
    }
    const std::filesystem::path pathToDecode = path;
    pendingDecodePath_.clear();
    pendingDecodeGeneration_ = 0;
    DecodeJob job;
    const auto sourceColorSpace = requestedSettings_.sourceColorSpace;
    const bool explicitSourceColorSpace = requestedSettings_.hasExplicitSourceColorSpace();
    job.future = std::async(std::launch::async, [pathToDecode, generation, sourceColorSpace, explicitSourceColorSpace]() {
        DecodedEnvironment decoded;
        decoded.generation = generation;
        constexpr uint64_t kMaxEnvironmentFileBytes = 512ull * 1024ull * 1024ull;
        std::error_code sizeError;
        const uint64_t fileSize = std::filesystem::file_size(pathToDecode, sizeError);
        if (sizeError || fileSize == 0 || fileSize > kMaxEnvironmentFileBytes) {
            decoded.error = "Failed to open environment map '" + pathToDecode.string() + "'";
            if (sizeError) {
                decoded.error += ": " + sizeError.message();
            } else if (fileSize == 0) {
                decoded.error += ": file is empty";
            } else {
                decoded.error += ": file exceeds 512 MiB limit";
            }
            return decoded;
        }
        std::ifstream file(pathToDecode, std::ios::binary);
        if (!file) {
            decoded.error = "Failed to open environment map '" + pathToDecode.string() + "'";
            return decoded;
        }
        std::vector<uint8_t> encodedBytes(static_cast<size_t>(fileSize));
        file.read(reinterpret_cast<char*>(encodedBytes.data()), static_cast<std::streamsize>(fileSize));
        if (!file || static_cast<uint64_t>(file.gcount()) != fileSize) {
            decoded.error = "Failed to read environment map '" + pathToDecode.string() + "'";
            return decoded;
        }

        const bool isOpenEXR = metallicIsOpenEXRMagic(encodedBytes.data(), encodedBytes.size());
        bool useEXRMatrix = false;
        color::Matrix exrToWorking = color::kIdentityMatrix;
        if (isOpenEXR) {
#if defined(METALLIC_HAS_OPENEXR_CORE) && METALLIC_HAS_OPENEXR_CORE
            float* exrPixels = nullptr;
            uint32_t exrWidth = 0;
            uint32_t exrHeight = 0;
            MetallicEXRMetadata exrMeta{};
            char exrError[512]{};
            if (!metallicDecodeOpenEXRMemoryWithMetadata(
                    encodedBytes.data(),
                    encodedBytes.size(),
                    &exrPixels,
                    &exrWidth,
                    &exrHeight,
                    &exrMeta,
                    exrError,
                    sizeof(exrError)) ||
                exrPixels == nullptr || exrWidth == 0 || exrHeight == 0) {
                decoded.error = "Failed to decode OpenEXR environment map '" + pathToDecode.string() + "'";
                if (exrError[0] != '\0') {
                    decoded.error += ": ";
                    decoded.error += exrError;
                }
                if (exrPixels != nullptr) { metallicFreeOpenEXRPixels(exrPixels); }
                return decoded;
            }
            std::string colorError;
            const std::optional<ColorSpaceDesc> explicitOverride =
                explicitSourceColorSpace ? std::optional<ColorSpaceDesc>(sourceColorSpace) : std::nullopt;
            if (!color::resolveEXRToWorkingMatrix(
                    exrMeta,
                    explicitOverride,
                    sceneWorkingColorSpace(),
                    exrToWorking,
                    &colorError)) {
                metallicFreeOpenEXRPixels(exrPixels);
                decoded.error = "Invalid OpenEXR color metadata for environment map '" + pathToDecode.string() + "': " + colorError;
                return decoded;
            }
            useEXRMatrix = true;
            const uint64_t componentCount = static_cast<uint64_t>(exrWidth) * exrHeight * 4ull;
            if (componentCount > std::numeric_limits<size_t>::max()) {
                metallicFreeOpenEXRPixels(exrPixels);
                decoded.error = "Decoded environment map is too large: " + pathToDecode.string();
                return decoded;
            }
            decoded.width = exrWidth;
            decoded.height = exrHeight;
            decoded.pixels.assign(exrPixels, exrPixels + static_cast<size_t>(componentCount));
            metallicFreeOpenEXRPixels(exrPixels);
#else
            decoded.error = "OpenEXR environment decoding is unavailable in this build: " + pathToDecode.string();
            return decoded;
#endif
        } else {
            if (encodedBytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
                decoded.error = "Environment map exceeds decoder size limit: " + pathToDecode.string();
                return decoded;
            }
            const int byteCount = static_cast<int>(encodedBytes.size());
            int width = 0;
            int height = 0;
            int channels = 0;
            const bool encodedLDR = explicitSourceColorSpace &&
                !stbi_is_hdr_from_memory(encodedBytes.data(), byteCount);
            const bool highBitDepth = encodedLDR &&
                stbi_is_16_bit_from_memory(encodedBytes.data(), byteCount);
            // loadf applies an implicit gamma 2.2 to LDR. Keep that only for
            // untagged legacy environments; tagged samples decode exactly once below.
            void* pixels = !encodedLDR
                ? static_cast<void*>(stbi_loadf_from_memory(encodedBytes.data(), byteCount, &width, &height, &channels, 4))
                : highBitDepth
                    ? static_cast<void*>(stbi_load_16_from_memory(encodedBytes.data(), byteCount, &width, &height, &channels, 4))
                    : static_cast<void*>(stbi_load_from_memory(encodedBytes.data(), byteCount, &width, &height, &channels, 4));
            if (pixels == nullptr || width <= 0 || height <= 0) {
                decoded.error = "Failed to decode environment map '" + pathToDecode.string() + "'";
                if (const char* reason = stbi_failure_reason()) {
                    decoded.error += ": ";
                    decoded.error += reason;
                }
                if (pixels != nullptr) {
                    stbi_image_free(pixels);
                }
                return decoded;
            }
            const uint64_t componentCount = static_cast<uint64_t>(width) * height * 4ull;
            if (componentCount > std::numeric_limits<size_t>::max()) {
                stbi_image_free(pixels);
                decoded.error = "Decoded environment map is too large: " + pathToDecode.string();
                return decoded;
            }
            decoded.width = static_cast<uint32_t>(width);
            decoded.height = static_cast<uint32_t>(height);
            if (encodedLDR) {
                decoded.pixels.resize(static_cast<size_t>(componentCount));
                for (size_t index = 0; index < decoded.pixels.size(); ++index) {
                    decoded.pixels[index] = highBitDepth
                        ? static_cast<const stbi_us*>(pixels)[index] / 65535.0f
                        : static_cast<const stbi_uc*>(pixels)[index] / 255.0f;
                }
            } else {
                const auto* floatPixels = static_cast<const float*>(pixels);
                decoded.pixels.assign(floatPixels, floatPixels + static_cast<size_t>(componentCount));
            }
            stbi_image_free(pixels);
        }
        for (size_t index = 0; index < decoded.pixels.size(); index += 4) {
            const float r = std::isfinite(decoded.pixels[index]) ? std::max(decoded.pixels[index], 0.0f) : 0.0f;
            const float g = std::isfinite(decoded.pixels[index + 1]) ? std::max(decoded.pixels[index + 1], 0.0f) : 0.0f;
            const float b = std::isfinite(decoded.pixels[index + 2]) ? std::max(decoded.pixels[index + 2], 0.0f) : 0.0f;
            const auto rgb = useEXRMatrix
                ? color::transform(exrToWorking, {r, g, b})
                : color::fromSource({r, g, b}, sourceColorSpace);
            std::copy(rgb.begin(), rgb.end(), decoded.pixels.begin() + index);
            decoded.pixels[index + 3] = 1.0f;
        }
        decoded.buildMipChain();
        decoded.mapAvailable = true;
        return decoded;
    });
    decodeJobs_.push_back(std::move(job));
}

Result<> EnvironmentLightingSubsystem::beginFrame(
    const RenderSubsystemFrameContext&,
    RenderChangeBits& changes,
    std::string& log)
{
    ++frameSerial_;
    if (world_ != nullptr) {
        requestEnvironment(world_->environment(), world_->environmentRevision());
    }
    if (resources_ == nullptr && desc_.initialDecodeTimeoutMilliseconds != 0) {
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(desc_.initialDecodeTimeoutMilliseconds);
        for (auto& job : decodeJobs_) {
            if (job.future.wait_until(deadline) != std::future_status::ready) {
                log = "Initial environment decode timed out before deterministic capture";
                return makeError(Error::Failure);
            }
        }
    }
    pollDecodeJobs(changes);
    refreshSnapshot();
    return {};
}

void EnvironmentLightingSubsystem::pollDecodeJobs(RenderChangeBits& changes)
{
    for (size_t index = 0; index < decodeJobs_.size();) {
        DecodeJob& job = decodeJobs_[index];
        if (job.future.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++index;
            continue;
        }
        DecodedEnvironment decoded = job.future.get();
        decodeJobs_.erase(decodeJobs_.begin() + static_cast<std::ptrdiff_t>(index));
        ++decodeCount_;
        if (decoded.generation != requestedGeneration_) {
            continue;
        }
        if (!decoded.error.empty()) {
            snapshot_.status = EnvironmentLightingStatus::Degraded;
            snapshot_.error = decoded.error;
            if (resources_ == nullptr) {
                decoded.pixels = {0.0f, 0.0f, 0.0f, 1.0f};
                decoded.width = 1;
                decoded.height = 1;
                decoded.mapAvailable = false;
                readyDecode_ = std::make_unique<DecodedEnvironment>(std::move(decoded));
            }
            continue;
        }
        readyDecode_ = std::make_unique<DecodedEnvironment>(std::move(decoded));
        changes |= RenderChangeBits::Lighting | RenderChangeBits::InvalidateTemporalHistory;
    }
    if (pendingDecodeGeneration_ != 0 &&
        pendingDecodeGeneration_ != requestedGeneration_) {
        pendingDecodePath_.clear();
        pendingDecodeGeneration_ = 0;
    }
    if (pendingDecodeGeneration_ != 0 && decodeJobs_.size() < desc_.maxDecodeJobs) {
        startDecodeJob(pendingDecodePath_, pendingDecodeGeneration_);
    }
}

Result<> EnvironmentLightingSubsystem::recordPreGraph(
    const RenderSubsystemFrameContext& context,
    std::string& log)
{
    if (context.commandBuffer == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    CelestialLightingResources celestial;
    auto celestialResult = updateCelestial(context.device, *context.commandBuffer, context.host,
        resolveWorldEnvironment(world_ != nullptr ? world_->scene() : nullptr, world_))
        .transform([&](auto value) { celestial = std::move(value); });
    if (!celestialResult) { return celestialResult; }
    celestialLightsBuffer_ = std::move(celestial.buffer);
    celestialResourceRevision_ = celestial.revision;
    refreshSnapshot();
    if (pendingPublication_ != nullptr && !pendingPublication_->resolved()) {
        log = "Environment publication must be submitted or cancelled before recording again";
        return makeError(Error::InvalidArgument);
    }
    if (readyDecode_ == nullptr) { return {}; }
    const auto decoded = readyDecode_;
    const auto previousResources = resources_;
    const auto previousSnapshot = snapshot_;
    const auto previousRevision = resourceRevision_;
    Result<> result = context.host.deferSubmission(*context.commandBuffer, {},
        [this, decoded, previousResources, previousSnapshot, previousRevision]() {
            resources_ = previousResources;
            resourceRevision_ = previousRevision;
            if (decoded->generation == requestedGeneration_) {
                snapshot_.status = previousSnapshot.status;
                snapshot_.error = previousSnapshot.error;
                // A completed async decode may have replaced this placeholder.
                if (readyDecode_ == nullptr) { readyDecode_ = decoded; }
            }
            refreshSnapshot();
        }).transform([&](auto transaction) { pendingPublication_ = std::move(transaction); });
    if (!result) { return result; }
    result = publishDecoded(context, *decoded, log);
    if (result && readyDecode_ == decoded) { readyDecode_.reset(); }
    return result;
}

Result<std::unique_ptr<RenderSubsystemShaderReload>> EnvironmentLightingSubsystem::prepareShaderReload(
    const RenderSubsystemInitContext& context,
    std::string& log)
{
    std::unique_ptr<RenderSubsystemShaderReload> outReload{};
    outReload.reset();
    if (device_ != &context.device) {
        log = "EnvironmentLightingSubsystem belongs to another Device";
        return makeError(Error::InvalidArgument);
    }

    ImportancePdfCompute nextPdfCompute;
    Result<> result = nextPdfCompute.initialize(context.device, log);
    if (!result) {
        return makeError(result.error());
    }
    auto nextGpuPrecompute = std::make_unique<GPUPrecompute>();
    result = nextGpuPrecompute->initialize(context.device, log);
    if (!result) {
        return makeError(result.error());
    }

    std::shared_ptr<const AtmospherePrecomputeKernels> nextAtmosphereKernels;
    if (atmosphereKernels_) {
        auto prepared = AtmosphereResourcesGPU::prepareKernels(context.device, log);
        if (!prepared) { return makeError(prepared.error()); }
        nextAtmosphereKernels = std::move(*prepared);
    }
    outReload = std::make_unique<ShaderReload>(
        *this,
        std::move(nextPdfCompute),
        std::move(nextGpuPrecompute),
        std::move(nextAtmosphereKernels));
    log = "reloaded environment precompute shaders";
    return outReload;
}

Result<> EnvironmentLightingSubsystem::publishDecoded(
    const RenderSubsystemFrameContext& context,
    const DecodedEnvironment& decoded,
    std::string& log)
{
    if (decoded.generation != requestedGeneration_ ||
        device_ == nullptr ||
        gpuPrecompute_ == nullptr ||
        !pdfCompute_.valid()) {
        return {};
    }
    if (decoded.pixels.empty()) {
        return makeError(Error::InvalidArgument);
    }

    auto next = std::make_shared<Resources>();
    next->width = std::max(decoded.width, 1u);
    next->height = std::max(decoded.height, 1u);
    next->mapAvailable = decoded.mapAvailable;
    const auto mipCount = static_cast<uint32_t>(decoded.mipOffsets.size());

    Result<> result = device_->createTexture(TextureDesc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination | TextureUsageBits::TransferSource,
            .format = Format::RGBA32Sfloat,
            .width = next->width,
            .height = next->height,
            .depth = 1,
            .mipCount = mipCount,
            .layerCount = 1,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
        }).transform([&](auto rhiValue) { next->radiance = std::move(rhiValue); });
    if (!result || next->radiance == nullptr) {
        log = "EnvironmentLightingSubsystem createTexture returned " + std::string(resultToString(result));
        return result ? makeError(Error::Failure) : result;
    }
    result = device_->createTextureView(*next->radiance,
        TextureViewDesc{
            .format = Format::RGBA32Sfloat,
            .range = {.baseMip = 0, .mipCount = mipCount, .baseLayer = 0, .layerCount = 1},
        }).transform([&](auto rhiValue) { next->radianceView = std::move(rhiValue); });
    if (!result || next->radianceView == nullptr) {
        log = "EnvironmentLightingSubsystem createTextureView returned " + std::string(resultToString(result));
        return result ? makeError(Error::Failure) : result;
    }
    constexpr uint64_t kSphericalHarmonicsBytes =
        kEnvironmentSHCoefficientCount * sizeof(std::array<float, 4>);
    result = device_->createBuffer({.size = kEnvironmentSpecularBytes,
        .structureStride = sizeof(std::array<float, 4>), .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute}).transform([&](auto rhiValue) { next->prefilteredSpecularBuffer = std::move(rhiValue); });
    if (!result) { log = "Environment specular prefilter allocation failed"; return result; }
    result = next->filteredSpecular.initialize(*device_, log);
    if (!result) { return result; }
    result = device_->createBuffer(BufferDesc{
            .size = kSphericalHarmonicsBytes,
            .structureStride = sizeof(std::array<float, 4>),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
        }).transform([&](auto rhiValue) { next->sphericalHarmonicsBuffer = std::move(rhiValue); });
    if (!result || next->sphericalHarmonicsBuffer == nullptr) {
        log = "EnvironmentLightingSubsystem failed to create the GPU SH buffer";
        return result ? makeError(Error::Failure) : result;
    }
    result = next->pdf.initialize(
        *device_,
        next->width,
        next->height,
        "EnvironmentLightingSubsystem PDF",
        log);
    if (!result) {
        return result;
    }

    const uint64_t radianceBytes = decoded.pixels.size() * sizeof(float);
    auto staging = std::make_shared<EnvironmentUploadResources>();
    result = device_->createBuffer(BufferDesc{
            .size = radianceBytes,
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics,
        }).transform([&](auto rhiValue) { staging->radiance = std::move(rhiValue); });
    if (!result || staging->radiance == nullptr) {
        log = "EnvironmentLightingSubsystem failed to create the radiance staging buffer";
        return result ? makeError(Error::Failure) : result;
    }
    const uint32_t shWidth = decoded.mapAvailable ? next->width : 256u;
    const uint32_t shHeight = decoded.mapAvailable ? next->height : 128u;
    const uint64_t texelCount = static_cast<uint64_t>(shWidth) * shHeight;
    const uint64_t partialCount =
        (texelCount + kEnvironmentSHThreadCount - 1u) / kEnvironmentSHThreadCount;
    const uint64_t partialBytes = partialCount * kSphericalHarmonicsBytes;
    result = device_->createBuffer(BufferDesc{
            .size = partialBytes,
            .structureStride = sizeof(std::array<float, 4>),
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        }).transform([&](auto rhiValue) { staging->sphericalHarmonicsPartials = std::move(rhiValue); });
    if (!result || staging->sphericalHarmonicsPartials == nullptr) {
        log = "EnvironmentLightingSubsystem failed to create the GPU SH partial buffer";
        return result ? makeError(Error::Failure) : result;
    }
    void* mappedRadiance = staging->radiance->map();
    if (mappedRadiance == nullptr) {
        log = "EnvironmentLightingSubsystem failed to map its radiance staging buffer";
        return makeError(Error::Failure);
    }
    std::memcpy(mappedRadiance, decoded.pixels.data(), static_cast<size_t>(radianceBytes));
    staging->radiance->flush({0, radianceBytes});
    staging->radiance->unmap();

    // Keep every referenced allocation alive even if a later recording step fails.
    context.host.retire(std::static_pointer_cast<void>(staging));
    context.host.retire(std::static_pointer_cast<void>(next));
    TextureBarrierDesc textureToTransfer{
        .texture = next->radiance.get(),
        .oldLayout = TextureLayout::Undefined,
        .newLayout = TextureLayout::TransferDestination,
        .before = {},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .range = {.baseMip = 0, .mipCount = mipCount, .baseLayer = 0, .layerCount = 1},
    };
    std::array precomputeToGeneral{
        BufferBarrierDesc{
            .buffer = next->prefilteredSpecularBuffer.get(),
            .before = {},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        },
        BufferBarrierDesc{
            .buffer = staging->sphericalHarmonicsPartials.get(),
            .before = {},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .range = {.offset = 0, .size = partialBytes},
        },
        BufferBarrierDesc{
            .buffer = next->sphericalHarmonicsBuffer.get(),
            .before = {},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .range = {.offset = 0, .size = kSphericalHarmonicsBytes},
        },
    };
    if (auto commandResult = context.commandBuffer->synchronize(BarrierDesc{
        .buffers = precomputeToGeneral,
    }); !commandResult) { return commandResult; }
    if (auto commandResult = context.commandBuffer->synchronize(BarrierDesc{
        .textures = {&textureToTransfer, 1},
    }); !commandResult) { return commandResult; }

    for (uint32_t mip = 0; mip < mipCount; ++mip) {
        if (auto commandResult = (staging->radiance.get())->slice({decoded.mipOffsets[mip] * sizeof(float)}).and_then([&](const auto& bufferSlice) { return context.commandBuffer->copyBufferToTexture(BufferTextureRegion{
            .texture = next->radiance.get(),
            .buffer = bufferSlice,
            .width = std::max(next->width >> mip, 1u),
            .height = std::max(next->height >> mip, 1u),
            .depth = 1,
            .mipLevel = mip,
        }); }); !commandResult) { return commandResult; }
    }

    TextureBarrierDesc textureToRead{
        .texture = next->radiance.get(),
        .oldLayout = TextureLayout::TransferDestination,
        .newLayout = TextureLayout::ShaderRead,
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
        .range = {.baseMip = 0, .mipCount = mipCount, .baseLayer = 0, .layerCount = 1},
    };
    if (auto commandResult = context.commandBuffer->synchronize(BarrierDesc{
        .textures = {&textureToRead, 1},
    }); !commandResult) { return commandResult; }
    result = pdfCompute_.buildEnvironment(
        *context.commandBuffer,
        *next->radianceView,
        next->pdf);
    if (!result) {
        log = "EnvironmentLightingSubsystem failed to build the environment PDF on the GPU";
        return result;
    }
    result = gpuPrecompute_->build(
        *context.commandBuffer,
        *next->radianceView,
        *staging->sphericalHarmonicsPartials,
        *next->sphericalHarmonicsBuffer,
        *next->prefilteredSpecularBuffer,
        shWidth,
        shHeight,
        !decoded.mapAvailable);
    if (!result) {
        log = "EnvironmentLightingSubsystem failed to integrate environment SH on the GPU: ";
        log += resultToString(result);
        return result;
    }
    result = next->filteredSpecular.copyFrom(*context.commandBuffer, *next->prefilteredSpecularBuffer);
    if (!result) { log = "Environment filterable specular copy failed"; return result; }
    BufferBarrierDesc sphericalHarmonicsToRead{
        .buffer = next->sphericalHarmonicsBuffer.get(),
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
        .range = {.offset = 0, .size = kSphericalHarmonicsBytes},
    };
    if (auto commandResult = context.commandBuffer->synchronize(BarrierDesc{
        .buffers = {&sphericalHarmonicsToRead, 1},
    }); !commandResult) { return commandResult; }
    BufferBarrierDesc specularToRead{
        .buffer = next->prefilteredSpecularBuffer.get(),
        .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
    };
    if (auto commandResult = context.commandBuffer->synchronize({.buffers = {&specularToRead, 1}}); !commandResult) { return commandResult; }
    if (resources_ != nullptr) {
        context.host.retire(std::static_pointer_cast<void>(resources_));
    }
    resources_ = std::move(next);
    ++resourceRevision_;
    snapshot_.status = decoded.placeholder
        ? EnvironmentLightingStatus::Loading
        : (decoded.error.empty()
            ? EnvironmentLightingStatus::Ready
            : EnvironmentLightingStatus::Degraded);
    snapshot_.error = decoded.error;
    refreshSnapshot();
    return {};
}

namespace {

uint64_t hashAtmosphereParameters(const GPUAtmosphereParameters& parameters)
{
    uint64_t contentHash = 14695981039346656037ull;
    for (const auto byte : std::as_bytes(std::span{&parameters, size_t{1}})) {
        contentHash = (contentHash ^ std::to_integer<uint8_t>(byte)) * 1099511628211ull;
    }
    return contentHash | (1ull << 63);
}

uint64_t hashAtmosphereMedium(const GPUAtmosphereParameters& parameters)
{
    struct MediumKeyFields {
        float bottomRadiusKm;
        float topRadiusKm;
        std::array<float, 4> rayleighScaleHeight;
        std::array<float, 4> mieScatteringScaleHeight;
        std::array<float, 4> mieExtinctionAnisotropy;
        std::array<float, 4> ozoneCenter;
        std::array<float, 4> groundOzoneWidth;
    };
    const MediumKeyFields fields{
        .bottomRadiusKm = parameters.observerPlanetBottom[3],
        .topRadiusKm = parameters.observerWorldTop[3],
        .rayleighScaleHeight = parameters.rayleighScaleHeight,
        .mieScatteringScaleHeight = parameters.mieScatteringScaleHeight,
        .mieExtinctionAnisotropy = parameters.mieExtinctionAnisotropy,
        .ozoneCenter = parameters.ozoneCenter,
        .groundOzoneWidth = parameters.groundOzoneWidth,
    };
    uint64_t hash = 14695981039346656037ull;
    for (const auto byte : std::as_bytes(std::span{&fields, size_t{1}})) {
        hash = (hash ^ std::to_integer<uint8_t>(byte)) * 1099511628211ull;
    }
    return hash == 0 ? 1ull : hash;
}

bool sameAtmosphereMedium(const GPUAtmosphereParameters& lhs, const GPUAtmosphereParameters& rhs)
{
    return lhs.observerPlanetBottom[3] == rhs.observerPlanetBottom[3] &&
        lhs.observerWorldTop[3] == rhs.observerWorldTop[3] &&
        lhs.rayleighScaleHeight == rhs.rayleighScaleHeight &&
        lhs.mieScatteringScaleHeight == rhs.mieScatteringScaleHeight &&
        lhs.mieExtinctionAnisotropy == rhs.mieExtinctionAnisotropy &&
        lhs.ozoneCenter == rhs.ozoneCenter &&
        lhs.groundOzoneWidth == rhs.groundOzoneWidth;
}

ExternalResourcePublication makePublishedTexture(
    std::string_view name,
    uint64_t viewId,
    uint64_t contentRevision,
    uint64_t allocationGeneration,
    Texture* texture,
    TextureView* view,
    std::shared_ptr<void> owner,
    const GPUCompletionPoint& completion,
    bool writtenByProducer = false)
{
    ExternalResourcePublication pub{};
    // Stable logical identity keyed only by semantic role and view identity;
    // sun/weather/observer edits advance contentRevision instead of minting new IDs.
    pub.logicalId = makeLogicalResourceId("render.environment", name, viewId, 0);
    pub.version = ResourceVersionId{
        .logicalId = pub.logicalId,
        .version = allocationGeneration,
        .contentRevision = contentRevision,
        .allocationGeneration = allocationGeneration,
    };
    pub.type = RenderGraphResourceType::Texture2D;
    pub.ownership = RenderGraphResourceOwnership::ProviderOwned;
    pub.texture = texture;
    pub.textureView = view;
    pub.owner = std::move(owner);
    pub.initialState = ResourceState::ShaderRead;
    pub.finalState = ResourceState::ShaderRead;
    pub.producerCompletion = completion;
    pub.writtenByProducer = writtenByProducer;
    if (texture != nullptr) {
        const auto mem = texture->memoryInfo();
        pub.backingAllocationId = mem.backingAllocationId != 0 ? mem.backingAllocationId : mem.allocationId;
        pub.sizeBytes = mem.backingSizeBytes != 0 ? mem.backingSizeBytes : mem.sizeBytes;
    }
    return pub;
}

ExternalResourcePublication makePublishedBuffer(
    std::string_view name,
    uint64_t viewId,
    uint64_t contentRevision,
    uint64_t allocationGeneration,
    Buffer* buffer,
    std::shared_ptr<void> owner,
    const GPUCompletionPoint& completion,
    bool needsHostWriteBarrier = false,
    bool writtenByProducer = false)
{
    ExternalResourcePublication pub{};
    pub.logicalId = makeLogicalResourceId("render.environment", name, viewId, 0);
    pub.version = ResourceVersionId{
        .logicalId = pub.logicalId,
        .version = allocationGeneration,
        .contentRevision = contentRevision,
        .allocationGeneration = allocationGeneration,
    };
    pub.type = RenderGraphResourceType::Buffer;
    pub.ownership = RenderGraphResourceOwnership::ProviderOwned;
    pub.buffer = buffer;
    pub.owner = std::move(owner);
    pub.initialState = ResourceState::ShaderRead;
    pub.finalState = ResourceState::ShaderRead;
    pub.producerCompletion = completion;
    pub.needsHostWriteBarrier = needsHostWriteBarrier;
    pub.writtenByProducer = writtenByProducer;
    if (buffer != nullptr) {
        const auto mem = buffer->memoryInfo();
        pub.backingAllocationId = mem.backingAllocationId != 0 ? mem.backingAllocationId : mem.allocationId;
        pub.sizeBytes = mem.backingSizeBytes != 0 ? mem.backingSizeBytes : mem.sizeBytes;
    }
    return pub;
}

} // namespace

std::optional<RenderGraphExternalDomainContract> EnvironmentLightingSubsystem::externalDomainContract() const
{
    return RenderGraphExternalDomainContract{
        .domainName = std::string(kSubsystemId),
        .ownership = RenderGraphResourceOwnership::ProviderOwned,
        .declaredResources = {},
        .hasUndeclaredImplicitAccesses = false,
        .conservativeReason = {},
    };
}

Result<CelestialLightingResources> EnvironmentLightingSubsystem::prepareCelestialResources(
    Device& device,
    RenderSubsystemHost& host,
    const environment::EnvironmentSnapshot& environment,
    GPUCelestialLightRecords& outRecords,
    bool& outNewlyUploaded)
{
    outRecords = buildCelestialLightRecords(environment);
    outNewlyUploaded = false;
    std::scoped_lock lock(celestialMutex_);
    CelestialLightingResources resources;
    auto found = std::find_if(celestialPublications_.begin(), celestialPublications_.end(),
        [&](const auto& publication) {
            return std::memcmp(outRecords.data(), publication.records.data(), sizeof(outRecords)) == 0;
        });
    if (found != celestialPublications_.end()) {
        // Reuse a content-specific revision: graph scene overrides must not reset
        // their accumulation whenever pre-graph recording publishes the world.
        resources = found->resources;
        auto publication = std::move(*found);
        celestialPublications_.erase(found);
        celestialPublications_.push_back(std::move(publication));
    } else {
        std::unique_ptr<Buffer> next;
        auto result = device.createBuffer({.size = sizeof(outRecords),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy})
            .transform([&](auto buffer) { next = std::move(buffer); });
        if (!result) { return makeError(result.error()); }
        if (next == nullptr) { return makeError(Error::Failure); }
        void* mapped = next->map();
        if (mapped == nullptr) { return makeError(Error::Failure); }
        std::memcpy(mapped, outRecords.data(), sizeof(outRecords));
        next->flush({0, sizeof(outRecords)});
        next->unmap();
        resources = {.buffer = std::move(next), .revision = ++nextCelestialResourceRevision_};
        if (celestialPublications_.size() == 8) {
            host.retire(celestialPublications_.front().resources.buffer);
            celestialPublications_.erase(celestialPublications_.begin());
        }
        celestialPublications_.push_back({outRecords, resources});
        outNewlyUploaded = true;
    }
    return resources;
}

Result<CelestialLightingResources> EnvironmentLightingSubsystem::updateCelestial(Device& device,
    CommandBuffer& commands, RenderSubsystemHost& host, const environment::EnvironmentSnapshot& environment)
{
    GPUCelestialLightRecords records{};
    bool newlyUploaded = false;
    auto result = prepareCelestialResources(device, host, environment, records, newlyUploaded);
    if (!result) { return result; }
    if (result->buffer != nullptr) {
        if (auto retained = commands.retainResource(result->buffer); !retained) { return makeError(retained.error()); }
        if (auto* frame = RenderFrameContext::from(commands)) { frame->retain(result->buffer); }
    }
    commands.hostWriteBarrier();
    return result;
}

Result<std::shared_ptr<const EnvironmentResourceSet>> EnvironmentLightingSubsystem::prepareEnvironmentResourceSet(
    Device& device,
    RenderSubsystemHost& host,
    const EnvironmentRequest& request,
    std::optional<RenderGraphProviderProducerWork>& outProducerWork,
    std::string& log)
{
    outProducerWork.reset();
    auto set = std::make_shared<EnvironmentResourceSet>();
    if (request.needCelestial) {
        auto celestialResult = prepareCelestialResources(device, host, request.environment,
            set->celestialRecords, set->celestialNeedsHostBarrier);
        if (!celestialResult) { return makeError(celestialResult.error()); }
        set->celestial = std::move(*celestialResult);
    }

    if (request.environment.source == environment::EnvironmentSource::HDRI) {
        set->lighting = snapshot_;
        set->lighting.retainedResources = resources_;
        if (request.needCelestial && set->celestial.buffer != nullptr) {
            set->lighting.celestialLightsBuffer = set->celestial.buffer.get();
            set->lighting.celestialResourceRevision = set->celestial.revision;
        }
        set->contentKey = resourceRevision_;
        set->logicalId = makeLogicalResourceId("render.environment", "hdri", request.viewId, 0);
        set->version = ResourceVersionId{
            .logicalId = set->logicalId,
            .version = resourceRevision_ + 1,
            .contentRevision = resourceRevision_,
            .allocationGeneration = resourceRevision_ + 1,
        };
        set->cacheHit = true;
        set->producedThisFrame = false;
        if (resources_ != nullptr) {
            set->publications.push_back(makePublishedTexture("hdri.radiance", 0,
                resourceRevision_, resourceRevision_ + 1, resources_->radiance.get(), resources_->radianceView.get(),
                resources_, {}));
            if (resources_->pdf.valid() && resources_->pdf.texture() != nullptr) {
                set->publications.push_back(makePublishedTexture("hdri.pdf", 0,
                    resourceRevision_, resourceRevision_ + 1, resources_->pdf.texture(), resources_->pdf.view(),
                    resources_, {}));
            }
            set->publications.push_back(makePublishedBuffer("hdri.sphericalHarmonics", 0,
                resourceRevision_, resourceRevision_ + 1, resources_->sphericalHarmonicsBuffer.get(),
                resources_, {}));
            set->publications.push_back(makePublishedBuffer("hdri.prefilteredSpecular", 0,
                resourceRevision_, resourceRevision_ + 1, resources_->prefilteredSpecularBuffer.get(),
                resources_, {}));
            if (resources_->filteredSpecular.texture != nullptr) {
                set->publications.push_back(makePublishedTexture("hdri.filteredSpecular", 0,
                    resourceRevision_, resourceRevision_ + 1, resources_->filteredSpecular.texture.get(),
                    resources_->filteredSpecular.view.get(), resources_, {}));
            }
        }
        if (request.needCelestial && set->celestial.buffer != nullptr) {
            set->publications.push_back(makePublishedBuffer("celestialLights", 0,
                set->celestial.revision, set->celestial.revision, set->celestial.buffer.get(),
                set->celestial.buffer, {}, set->celestialNeedsHostBarrier));
        }
        return std::shared_ptr<const EnvironmentResourceSet>(std::move(set));
    }

    if (device_ != &device || gpuPrecompute_ == nullptr || !pdfCompute_.valid() ||
        request.environment.source != environment::EnvironmentSource::PhysicalAtmosphere ||
        !environment::validAtmosphereState(request.environment.atmosphere) ||
        !environment::validCelestialLight(request.environment.celestial[0]) ||
        !environment::validCelestialLight(request.environment.celestial[1]) ||
        !environment::validWeatherState(request.environment.weather) ||
        !std::isfinite(request.environment.elapsedSeconds) ||
        !environment::cloudRegionFitsAtmosphere(request.environment.source, request.environment.atmosphere, request.environment.weather) ||
        !std::all_of(request.observerWorldMetres.begin(), request.observerWorldMetres.end(),
            [](double value) { return std::isfinite(value); })) {
        log = "Invalid physical environment provider request";
        return makeError(Error::InvalidArgument);
    }

    const auto parameters = buildGPUAtmosphereParameters(request.environment, request.observerWorldMetres);
    const uint64_t contentKey = hashAtmosphereParameters(parameters);
    const uint64_t mediumKey = hashAtmosphereMedium(parameters);

    std::shared_ptr<PhysicalPublication> publication;
    bool cacheHit = false;
    bool sameFramePendingHit = false;
    bool mediumShared = false;
    GPUCompletionPoint mediumWaitCompletion;
    uint64_t prerequisiteMediumDedupKey = 0;

    {
        std::scoped_lock lock(physicalMutex_);
        auto& contentRevision = contentRevisionByKey_[contentKey];
        if (contentRevision == 0) { contentRevision = ++nextContentRevision_; }
        auto& mediumContentRevision = mediumContentRevisionByKey_[mediumKey];
        if (mediumContentRevision == 0) { mediumContentRevision = ++nextMediumContentRevision_; }

        auto committedFound = std::find_if(physicalPublications_.begin(), physicalPublications_.end(),
            [&](const auto& candidate) {
                return candidate->committed && !candidate->cancelled &&
                    std::memcmp(&candidate->parameters, &parameters, sizeof(parameters)) == 0;
            });
        if (committedFound != physicalPublications_.end()) {
            publication = *committedFound;
            physicalPublications_.erase(committedFound);
            physicalPublications_.push_back(publication);
            publication->lastUsedFrame = frameSerial_;
            if (publication->mediumShared && !publication->mediumCompletion.valid()) {
                auto mediumIter = std::find_if(mediumPublications_.begin(), mediumPublications_.end(),
                    [&](const MediumPublication& candidate) {
                        return candidate.allocationGeneration == publication->mediumAllocationGeneration &&
                            candidate.completion.valid();
                    });
                if (mediumIter != mediumPublications_.end()) {
                    publication->mediumCompletion = mediumIter->completion;
                }
            }
            cacheHit = true;
            mediumShared = publication->mediumShared;
            ++physicalCacheHitCount_;
        } else {
            auto pendingFound = std::find_if(pendingFramePublications_.begin(), pendingFramePublications_.end(),
                [&](const auto& candidate) {
                    return !candidate->cancelled && candidate->preparedFrameSerial == frameSerial_ &&
                        std::memcmp(&candidate->parameters, &parameters, sizeof(parameters)) == 0;
                });
            if (pendingFound != pendingFramePublications_.end()) {
                publication = *pendingFound;
                publication->lastUsedFrame = frameSerial_;
                cacheHit = true;
                sameFramePendingHit = true;
                mediumShared = publication->mediumShared;
                ++physicalCacheHitCount_;
            } else {
                if (!atmosphereKernels_) {
                    auto prepared = AtmosphereResourcesGPU::prepareKernels(device, log);
                    if (!prepared) { return makeError(prepared.error()); }
                    atmosphereKernels_ = std::move(*prepared);
                }
                publication = std::make_shared<PhysicalPublication>();
                publication->parameters = parameters;
                publication->revision = contentRevision;
                publication->contentKey = contentKey;
                publication->mediumKey = mediumKey;
                publication->mediumContentRevision = mediumContentRevision;
                publication->allocationGeneration = ++nextPhysicalAllocationGeneration_;
                publication->preparedFrameSerial = frameSerial_;
                publication->lastUsedFrame = frameSerial_;
                publication->producerDedupKey = contentKey ^ ((frameSerial_ + 1) * 0x9E3779B97F4A7C15ull);
                if (publication->producerDedupKey == 0) {
                    publication->producerDedupKey = contentKey;
                }

                // Prefer committed cross-frame static medium cache first (retains
                // only the two medium LUT image owners, independent of evicted
                // sky/radiance/SH/specular publications).
                AtmosphereResourcesGPU::SharedMediumHandle committedMediumHandle;
                const AtmosphereResourcesGPU* pendingMediumAtmosphere = nullptr;
                const GPUAtmosphereParameters* expectedMediumParams = nullptr;
                auto mediumIter = std::find_if(mediumPublications_.begin(), mediumPublications_.end(),
                    [&](const MediumPublication& candidate) {
                        return candidate.medium.valid() && sameAtmosphereMedium(candidate.parameters, parameters);
                    });
                if (mediumIter != mediumPublications_.end()) {
                    committedMediumHandle = mediumIter->medium;
                    mediumWaitCompletion = mediumIter->completion;
                    publication->mediumAllocationGeneration = mediumIter->allocationGeneration;
                    publication->mediumCompletion = mediumIter->completion;
                    mediumShared = true;
                    auto promoted = std::move(*mediumIter);
                    promoted.lastUsedFrame = frameSerial_;
                    mediumPublications_.erase(mediumIter);
                    mediumPublications_.push_back(std::move(promoted));
                    ++mediumShareCount_;
                } else {
                    // Check same-frame pending medium producer so multiple views in
                    // the first frame still share Transmittance + MultiScattering.
                    auto pendingMedium = std::find_if(pendingFramePublications_.begin(), pendingFramePublications_.end(),
                        [&](const auto& candidate) {
                            return !candidate->cancelled && candidate->preparedFrameSerial == frameSerial_ &&
                                !candidate->mediumShared && sameAtmosphereMedium(candidate->parameters, parameters);
                        });
                    if (pendingMedium != pendingFramePublications_.end()) {
                        pendingMediumAtmosphere = &(*pendingMedium)->atmosphere;
                        expectedMediumParams = &(*pendingMedium)->parameters;
                        prerequisiteMediumDedupKey = (*pendingMedium)->producerDedupKey;
                        publication->mediumAllocationGeneration = (*pendingMedium)->mediumAllocationGeneration;
                        mediumShared = true;
                        ++mediumShareCount_;
                    } else {
                        publication->mediumAllocationGeneration = ++nextMediumAllocationGeneration_;
                    }
                }

                publication->mediumShared = mediumShared;
                const bool wantsCloudNeuralEnvLut = atmosphereCloudNeuralEnabled(parameters);
                Result<> result = committedMediumHandle.valid()
                    ? publication->atmosphere.initialize(device, log, committedMediumHandle, atmosphereKernels_, wantsCloudNeuralEnvLut)
                    : publication->atmosphere.initialize(device, log, pendingMediumAtmosphere, expectedMediumParams, atmosphereKernels_, wantsCloudNeuralEnvLut);
                if (!result) { return makeError(result.error()); }

                constexpr uint32_t width = AtmosphereResourcesGPU::kRadianceWidth;
                constexpr uint32_t height = AtmosphereResourcesGPU::kRadianceHeight;
                constexpr uint64_t coefficientBytes = kEnvironmentSHCoefficientCount * sizeof(std::array<float, 4>);
                constexpr uint64_t partialBytes = ((uint64_t(width) * height + kEnvironmentSHThreadCount - 1) /
                    kEnvironmentSHThreadCount) * coefficientBytes;
                auto allocate = [&](std::unique_ptr<Buffer>& buffer, uint64_t size) {
                    return device.createBuffer({.size = size, .structureStride = 16,
                        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                        .memoryLocation = MemoryLocation::Device,
                        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy})
                        .transform([&](auto value) { buffer = std::move(value); });
                };
                if (!(result = allocate(publication->sphericalHarmonicsBuffer, coefficientBytes))) { return makeError(result.error()); }
                if (!(result = allocate(publication->prefilteredSpecularBuffer, kEnvironmentSpecularBytes))) { return makeError(result.error()); }
                if (!(result = publication->filteredSpecular.initialize(device, log))) { return makeError(result.error()); }
                if (!(result = allocate(publication->partials, partialBytes))) { return makeError(result.error()); }
                if (!(result = publication->pdf.initialize(device, width, height, "Physical atmosphere PDF", log))) { return makeError(result.error()); }
                pendingFramePublications_.push_back(publication);
            }
        }
    }

    EnvironmentLightingSnapshot resolved = snapshot_;
    resolved.source = environment::EnvironmentSource::PhysicalAtmosphere;
    resolved.settings.enabled = true;
    resolved.settings.path.clear();
    resolved.settings.intensity = 1.0f;
    resolved.settings.rotationDegrees = 0.0f;
    resolved.settings.sourceColorSpace = kACEScg;
    resolved.settings.sourceColorSpaceExplicit = true;
    resolved.status = EnvironmentLightingStatus::Ready;
    resolved.error.clear();
    resolved.radianceView = publication->atmosphere.radianceView();
    resolved.pdfView = publication->pdf.view();
    resolved.sphericalHarmonicsBuffer = publication->sphericalHarmonicsBuffer.get();
    resolved.prefilteredSpecularBuffer = publication->prefilteredSpecularBuffer.get();
    resolved.prefilteredSpecularView = publication->filteredSpecular.view.get();
    resolved.prefilteredSpecularSampler = resolved.prefilteredSpecularView ? &publication->filteredSpecular.sampler : nullptr;
    resolved.atmosphereParametersBuffer = publication->atmosphere.parametersBuffer();
    resolved.transmittanceView = publication->atmosphere.transmittanceView();
    resolved.multiScatteringView = publication->atmosphere.multiScatteringView();
    resolved.skyView = publication->atmosphere.skyView();
    resolved.aerialPerspectiveBuffer = publication->atmosphere.aerialBuffer();
    resolved.cloudShadowView = publication->atmosphere.cloudShadowView();
    resolved.cloudNeuralEnvLutView = publication->atmosphere.cloudNeuralEnvLutView();
    resolved.cloudNeuralProfile = atmosphereCloudNeuralProfile(publication->parameters);
    if (request.needCelestial && set->celestial.buffer != nullptr) {
        resolved.celestialLightsBuffer = set->celestial.buffer.get();
        resolved.celestialResourceRevision = set->celestial.revision;
    }
    resolved.width = AtmosphereResourcesGPU::kRadianceWidth;
    resolved.height = AtmosphereResourcesGPU::kRadianceHeight;
    resolved.resourceRevision = publication->revision;
    resolved.mapAvailable = true;
    resolved.retainedResources = publication;

    set->logicalId = makeLogicalResourceId("render.environment", "physical", request.viewId, 0);
    set->version = ResourceVersionId{
        .logicalId = set->logicalId,
        .version = publication->allocationGeneration,
        .contentRevision = publication->revision,
        .allocationGeneration = publication->allocationGeneration,
    };
    set->contentKey = contentKey;
    set->mediumKey = mediumKey;
    set->cacheHit = cacheHit;
    set->mediumShared = mediumShared;
    set->producedThisFrame = !cacheHit || sameFramePendingHit;
    set->lighting = std::move(resolved);
    set->atmosphereParameters = &publication->parameters;
    set->sunDirectionRadius = publication->parameters.sunDirectionRadius;
    set->producerCompletion = publication->committed ? publication->completion : GPUCompletionPoint{};
    set->producerDedupKey = (!cacheHit || sameFramePendingHit) ? publication->producerDedupKey : 0;

    // Publish logical/physical resource metadata for GraphAccessPlan, cross-frame
    // synchronization, and Viewer inspection. Cover every resource actually sampled
    // by consumers, including PDF, filterable specular texture, and atmosphere parameters.
    const auto& completion = set->producerCompletion;
    const auto mediumHandle = publication->atmosphere.sharedMediumHandle(&publication->parameters);
    const GPUCompletionPoint mediumCompletion = publication->mediumCompletion.valid()
        ? publication->mediumCompletion : completion;
    const bool mediumWrittenHere = !cacheHit && !publication->mediumShared;
    const bool viewWrittenHere = !cacheHit;
    set->publications.push_back(makePublishedTexture("atmosphere.transmittance", 0,
        publication->mediumContentRevision, publication->mediumAllocationGeneration,
        publication->atmosphere.transmittanceTexture(), publication->atmosphere.transmittanceView(),
        mediumHandle.transmittanceOwner ? mediumHandle.transmittanceOwner : std::static_pointer_cast<void>(publication),
        mediumCompletion, mediumWrittenHere));
    set->publications.push_back(makePublishedTexture("atmosphere.multiScattering", 0,
        publication->mediumContentRevision, publication->mediumAllocationGeneration,
        publication->atmosphere.multiScatteringTexture(), publication->atmosphere.multiScatteringView(),
        mediumHandle.multiScatteringOwner ? mediumHandle.multiScatteringOwner : std::static_pointer_cast<void>(publication),
        mediumCompletion, mediumWrittenHere));
    set->publications.push_back(makePublishedTexture("atmosphere.skyView", request.viewId,
        publication->revision, publication->allocationGeneration, publication->atmosphere.skyViewTexture(),
        publication->atmosphere.skyView(), publication, completion, viewWrittenHere));
    set->publications.push_back(makePublishedTexture("atmosphere.radiance", request.viewId,
        publication->revision, publication->allocationGeneration, publication->atmosphere.radianceTexture(),
        publication->atmosphere.radianceView(), publication, completion, viewWrittenHere));
    set->publications.push_back(makePublishedTexture("atmosphere.cloudShadow", request.viewId,
        publication->revision, publication->allocationGeneration, publication->atmosphere.cloudShadowTexture(),
        publication->atmosphere.cloudShadowView(), publication, completion, viewWrittenHere));
    if (publication->atmosphere.cloudNeuralEnvLutTexture() != nullptr &&
        publication->atmosphere.cloudNeuralEnvLutView() != nullptr) {
        set->publications.push_back(makePublishedTexture("atmosphere.cloudNeuralEnvLut", request.viewId,
            publication->revision, publication->allocationGeneration,
            publication->atmosphere.cloudNeuralEnvLutTexture(),
            publication->atmosphere.cloudNeuralEnvLutView(), publication, completion, viewWrittenHere));
    }
    set->publications.push_back(makePublishedBuffer("atmosphere.aerialPerspective", request.viewId,
        publication->revision, publication->allocationGeneration, publication->atmosphere.aerialBuffer(),
        publication, completion, false, viewWrittenHere));
    if (publication->atmosphere.parametersBuffer() != nullptr) {
        set->publications.push_back(makePublishedBuffer("atmosphere.parameters", request.viewId,
            publication->revision, publication->allocationGeneration, publication->atmosphere.parametersBuffer(),
            publication, completion, false, viewWrittenHere));
    }
    if (publication->pdf.valid() && publication->pdf.texture() != nullptr) {
        set->publications.push_back(makePublishedTexture("atmosphere.pdf", request.viewId,
            publication->revision, publication->allocationGeneration, publication->pdf.texture(),
            publication->pdf.view(), publication, completion, viewWrittenHere));
    }
    set->publications.push_back(makePublishedBuffer("atmosphere.sphericalHarmonics", request.viewId,
        publication->revision, publication->allocationGeneration, publication->sphericalHarmonicsBuffer.get(),
        publication, completion, false, viewWrittenHere));
    set->publications.push_back(makePublishedBuffer("atmosphere.prefilteredSpecular", request.viewId,
        publication->revision, publication->allocationGeneration, publication->prefilteredSpecularBuffer.get(),
        publication, completion, false, viewWrittenHere));
    if (publication->filteredSpecular.texture != nullptr) {
        set->publications.push_back(makePublishedTexture("atmosphere.filteredSpecular", request.viewId,
            publication->revision, publication->allocationGeneration, publication->filteredSpecular.texture.get(),
            publication->filteredSpecular.view.get(), publication, completion, viewWrittenHere));
    }
    if (request.needCelestial && set->celestial.buffer != nullptr) {
        set->publications.push_back(makePublishedBuffer("celestialLights", 0,
            set->celestial.revision, set->celestial.revision, set->celestial.buffer.get(),
            set->celestial.buffer, {}, set->celestialNeedsHostBarrier, false));
    }

    if (!cacheHit) {
        RenderGraphProviderProducerWork work;
        work.debugName = "EnvironmentProvider.PhysicalAtmosphere";
        work.providerId = kSubsystemId;
        work.dedupKey = publication->producerDedupKey;
        work.preferredQueue = QueueType::Graphics;
        for (const auto& pub : set->publications) {
            if (pub.writtenByProducer) {
                work.producedResources.push_back(pub.logicalId);
            }
            work.publications.push_back(pub);
        }
        if (mediumWaitCompletion.valid() && mediumWaitCompletion.isSubmitted() && !mediumWaitCompletion.isCancelled()) {
            work.waitCompletions.push_back(mediumWaitCompletion);
        }
        if (prerequisiteMediumDedupKey != 0) {
            work.prerequisiteDedupKeys.push_back(prerequisiteMediumDedupKey);
        }
        const environment::EnvironmentSnapshot envCopy = request.environment;
        const std::array<double, 3> observerCopy = request.observerWorldMetres;
        work.record = [this, publication, envCopy, observerCopy](CommandBuffer& commands, std::string& recordLog) -> Result<> {
            if (auto retained = commands.retainResource(publication); !retained) { return retained; }
            if (auto* frame = RenderFrameContext::from(commands)) {
                frame->retain(publication);
            }
            Result<> result = publication->atmosphere.record(commands, envCopy, observerCopy, recordLog);
            if (!result) { return result; }
            constexpr uint32_t width = AtmosphereResourcesGPU::kRadianceWidth;
            constexpr uint32_t height = AtmosphereResourcesGPU::kRadianceHeight;
            result = pdfCompute_.buildEnvironment(commands, *publication->atmosphere.radianceView(), publication->pdf);
            if (!result) { recordLog = "Physical atmosphere PDF precompute failed"; return result; }
            result = gpuPrecompute_->build(commands, *publication->atmosphere.radianceView(), *publication->partials,
                *publication->sphericalHarmonicsBuffer, *publication->prefilteredSpecularBuffer, width, height, false);
            if (!result) { recordLog = "Physical atmosphere SH/specular precompute failed"; return result; }
            result = publication->filteredSpecular.copyFrom(commands, *publication->prefilteredSpecularBuffer);
            if (!result) { recordLog = "Physical environment filterable specular copy failed"; return result; }
            std::array barriers{
                BufferBarrierDesc{.buffer = publication->sphericalHarmonicsBuffer.get(),
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}},
                BufferBarrierDesc{.buffer = publication->prefilteredSpecularBuffer.get(),
                    .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                    .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}},
            };
            result = commands.synchronize({.buffers = barriers});
            if (!result) { return result; }
            ++physicalProducerCount_;
            return {};
        };
        RenderSubsystemHost* hostPtr = &host;
        work.onAccepted = [this, hostPtr, publication](const GPUCompletionPoint& acceptedCompletion) {
            std::scoped_lock lock(physicalMutex_);
            std::erase(pendingFramePublications_, publication);
            if (publication->cancelled) { return; }
            publication->committed = true;
            publication->completion = acceptedCompletion;
            auto existing = std::find_if(physicalPublications_.begin(), physicalPublications_.end(),
                [&](const auto& candidate) {
                    return candidate == publication ||
                        (candidate->committed && !candidate->cancelled &&
                            std::memcmp(&candidate->parameters, &publication->parameters, sizeof(publication->parameters)) == 0);
                });
            if (existing != physicalPublications_.end()) {
                if (*existing != publication) { hostPtr->retire(*existing); }
                physicalPublications_.erase(existing);
            } else if (physicalPublications_.size() >= 8) {
                hostPtr->retire(physicalPublications_.front());
                physicalPublications_.erase(physicalPublications_.begin());
            }
            physicalPublications_.push_back(publication);

            if (!publication->mediumShared) {
                publication->mediumCompletion = acceptedCompletion;
                auto mediumExisting = std::find_if(mediumPublications_.begin(), mediumPublications_.end(),
                    [&](const MediumPublication& candidate) {
                        return sameAtmosphereMedium(candidate.parameters, publication->parameters);
                    });
                if (mediumExisting != mediumPublications_.end()) {
                    hostPtr->retire(mediumExisting->medium.transmittanceOwner);
                    hostPtr->retire(mediumExisting->medium.multiScatteringOwner);
                    mediumPublications_.erase(mediumExisting);
                } else if (mediumPublications_.size() >= 8) {
                    hostPtr->retire(mediumPublications_.front().medium.transmittanceOwner);
                    hostPtr->retire(mediumPublications_.front().medium.multiScatteringOwner);
                    mediumPublications_.erase(mediumPublications_.begin());
                }
                mediumPublications_.push_back(MediumPublication{
                    .parameters = publication->parameters,
                    .mediumKey = publication->mediumKey,
                    .contentRevision = publication->mediumContentRevision,
                    .allocationGeneration = publication->mediumAllocationGeneration,
                    .medium = publication->atmosphere.sharedMediumHandle(&publication->parameters),
                    .completion = acceptedCompletion,
                    .lastUsedFrame = publication->lastUsedFrame,
                });
            } else if (!publication->mediumCompletion.valid()) {
                auto mediumIter = std::find_if(mediumPublications_.begin(), mediumPublications_.end(),
                    [&](const MediumPublication& candidate) {
                        return candidate.allocationGeneration == publication->mediumAllocationGeneration &&
                            candidate.completion.valid();
                    });
                if (mediumIter != mediumPublications_.end()) {
                    publication->mediumCompletion = mediumIter->completion;
                }
            }
        };
        work.onCancelled = [this, hostPtr, publication]() {
            std::scoped_lock lock(physicalMutex_);
            publication->cancelled = true;
            std::erase(pendingFramePublications_, publication);
            hostPtr->retire(publication);
        };
        outProducerWork = std::move(work);
    }

    return std::shared_ptr<const EnvironmentResourceSet>(std::move(set));
}

Result<std::shared_ptr<const EnvironmentResourceSet>> EnvironmentLightingSubsystem::declareEnvironmentRequest(
    const RenderGraphResourceRequestContext& context,
    RenderGraphResourceRequestBuilder& builder,
    const EnvironmentRequest& request,
    std::string& log)
{
    if (context.device() == nullptr || context.subsystems() == nullptr) {
        log = "EnvironmentLightingSubsystem::declareEnvironmentRequest requires device and subsystem host";
        return makeError(Error::InvalidArgument);
    }
    std::optional<RenderGraphProviderProducerWork> producerWork;
    auto prepared = prepareEnvironmentResourceSet(*context.device(), *context.subsystems(), request, producerWork, log);
    if (!prepared) { return makeError(prepared.error()); }
    const auto& set = *prepared;

    Result<> bindResult = builder.bindResourceSet<EnvironmentResourceSet>(
        set, set->lighting.retainedResources, set->logicalId, set->version);
    if (!bindResult) { return makeError(bindResult.error()); }

    if (auto contract = externalDomainContract()) {
        bindResult = builder.declareExternalDomain(std::move(*contract));
        if (!bindResult) { return makeError(bindResult.error()); }
    }
    for (const auto& publication : set->publications) {
        bindResult = builder.trackPublishedResource(publication, false);
        if (!bindResult) { return makeError(bindResult.error()); }
    }
    if (producerWork.has_value()) {
        const uint64_t dedupKey = producerWork->dedupKey;
        bindResult = builder.registerProducerWork(std::move(*producerWork));
        if (!bindResult) { return makeError(bindResult.error()); }
        bindResult = builder.requireProducer(dedupKey);
        if (!bindResult) { return makeError(bindResult.error()); }
    } else if (set->producerDedupKey != 0) {
        bindResult = builder.requireProducer(set->producerDedupKey);
        if (!bindResult) { return makeError(bindResult.error()); }
    } else if (set->producerCompletion.valid() && set->producerCompletion.isSubmitted() &&
        !set->producerCompletion.isCancelled()) {
        bindResult = builder.addExternalDependency(set->producerCompletion,
            "EnvironmentProvider cached physical atmosphere");
        if (!bindResult) { return makeError(bindResult.error()); }
    }
    return set;
}

Result<EnvironmentLightingSnapshot> EnvironmentLightingSubsystem::resolveRadiance(Device& device,
    CommandBuffer& commands, RenderSubsystemHost& host, const environment::EnvironmentSnapshot& environment,
    const std::array<double, 3>& observerWorldMetres, std::string& log)
{
    if (environment.source == environment::EnvironmentSource::HDRI) { return snapshot_; }
    std::optional<RenderGraphProviderProducerWork> producerWork;
    auto prepared = prepareEnvironmentResourceSet(device, host,
        {.environment = environment, .observerWorldMetres = observerWorldMetres, .viewId = 0, .needCelestial = false},
        producerWork, log);
    if (!prepared) { return makeError(prepared.error()); }
    const auto& set = *prepared;
    if (set->lighting.retainedResources != nullptr) {
        if (auto retained = commands.retainResource(set->lighting.retainedResources); !retained) {
            return makeError(retained.error());
        }
        if (auto* frame = RenderFrameContext::from(commands); frame != nullptr) {
            frame->retain(set->lighting.retainedResources);
        }
    }
    if (producerWork.has_value()) {
        if (set->lighting.retainedResources != nullptr) {
            host.retire(set->lighting.retainedResources);
        }
        auto* frame = RenderFrameContext::from(commands);
        auto onAccepted = std::move(producerWork->onAccepted);
        auto onCancelled = std::move(producerWork->onCancelled);
        Result<> result = host.deferSubmission(commands,
            [onAccepted = std::move(onAccepted), completion = frame ? frame->completion() : GPUCompletionPoint{}]() {
                if (onAccepted) { onAccepted(completion); }
            },
            [onCancelled = std::move(onCancelled)]() {
                if (onCancelled) { onCancelled(); }
            }).transform([](auto) {});
        if (!result) {
            return makeError(result.error());
        }
        for (const auto& wait : producerWork->waitCompletions) {
            if (wait.valid() && wait.isSubmitted() && !wait.isCancelled()) {
                result = addCommandDependency(commands, wait);
                if (!result) { return makeError(result.error()); }
            }
        }
        result = producerWork->record(commands, log);
        if (!result) { return makeError(result.error()); }
    } else if (set->producerCompletion.valid() && set->producerCompletion.isSubmitted() &&
        !set->producerCompletion.isCancelled()) {
        Result<> depResult = addCommandDependency(commands, set->producerCompletion);
        if (!depResult) { return makeError(depResult.error()); }
    }
    return set->lighting;
}

void EnvironmentLightingSubsystem::appendDebugBindings(const RenderSubsystemFrameContext&, std::vector<DebugResourceBinding>& bindings)
{
    const auto addBuffer = [&](const std::string& name, Buffer* buffer, uint64_t revision, const char* layout = "float4", bool irradianceSH = false) {
        if (buffer) {
            bindings.push_back({.id = name, .buffer = buffer, .state = ResourceState::ShaderRead,
                .layout = layout, .allocation = revision});
            if (irradianceSH) { bindings.back().metadata["visualization"] = "sh-irradiance-l2-rgb"; }
        }
    };
    if (resources_) {
        const size_t begin = bindings.size();
        bindings.push_back({.id = "radiance", .texture = resources_->radiance.get(), .state = ResourceState::ShaderRead});
        resources_->pdf.appendDebugBindings(bindings, "pdf");
        addBuffer("sphericalHarmonics", resources_->sphericalHarmonicsBuffer.get(), resourceRevision_, "float4", true);
        addBuffer("prefilteredSpecular", resources_->prefilteredSpecularBuffer.get(), resourceRevision_);
        if (resources_->filteredSpecular.texture) {
            bindings.push_back({.id = "prefilteredSpecularTexture", .texture = resources_->filteredSpecular.texture.get(),
                .state = ResourceState::ShaderRead});
        }
        for (size_t i = begin; i < bindings.size(); ++i) {
            bindings[i].allocation = resourceRevision_;
            bindings[i].metadata["environmentSource"] = "HDRI";
            bindings[i].metadata["placeholder"] = !resources_->mapAvailable;
        }
    }
    addBuffer("celestialLights", celestialLightsBuffer_.get(), celestialResourceRevision_, "raw");
    std::scoped_lock lock(physicalMutex_);
    auto appendPublicationBindings = [&](const std::shared_ptr<PhysicalPublication>& publication) {
        if (!publication || publication->cancelled || publication->lastUsedFrame != frameSerial_) { return; }
        const auto prefix = "atmosphere." + std::to_string(publication->revision) + ".";
        const size_t begin = bindings.size();
        publication->atmosphere.appendDebugBindings(bindings, prefix);
        publication->pdf.appendDebugBindings(bindings, prefix + "pdf");
        addBuffer(prefix + "sphericalHarmonics", publication->sphericalHarmonicsBuffer.get(), publication->revision, "float4", true);
        addBuffer(prefix + "prefilteredSpecular", publication->prefilteredSpecularBuffer.get(), publication->revision);
        if (publication->filteredSpecular.texture) {
            bindings.push_back({.id = prefix + "prefilteredSpecularTexture", .texture = publication->filteredSpecular.texture.get(),
                .state = ResourceState::ShaderRead});
        }
        for (size_t i = begin; i < bindings.size(); ++i) {
            bindings[i].allocation = publication->revision;
            bindings[i].metadata["environmentSource"] = "PhysicalAtmosphere";
            bindings[i].metadata["displayName"] = bindings[i].id.substr(prefix.size()) + " (atmosphere " + std::to_string(publication->revision) + ")";
            bindings[i].metadata["validity"] = "Immutable cached publication; revision identifies its atmosphere and observer parameters";
        }
    };
    for (const auto& publication : physicalPublications_) { appendPublicationBindings(publication); }
    for (const auto& publication : pendingFramePublications_) { appendPublicationBindings(publication); }
}

void EnvironmentLightingSubsystem::refreshSnapshot()
{
    snapshot_.celestialLightsBuffer = celestialLightsBuffer_.get();
    snapshot_.celestialResourceRevision = celestialResourceRevision_;
    snapshot_.settings = requestedSettings_;
    snapshot_.settingsRevision = requestedSettingsRevision_;
    snapshot_.resourceRevision = resourceRevision_;
    if (resources_ == nullptr) {
        snapshot_.radianceView = nullptr;
        snapshot_.pdfView = nullptr;
        snapshot_.sphericalHarmonicsBuffer = nullptr;
        snapshot_.prefilteredSpecularBuffer = nullptr;
        snapshot_.prefilteredSpecularView = nullptr;
        snapshot_.prefilteredSpecularSampler = nullptr;
        snapshot_.width = 1;
        snapshot_.height = 1;
        snapshot_.mapAvailable = false;
        return;
    }
    snapshot_.radianceView = resources_->radianceView.get();
    snapshot_.pdfView = resources_->pdf.valid() ? resources_->pdf.view() : nullptr;
    snapshot_.sphericalHarmonicsBuffer = resources_->sphericalHarmonicsBuffer.get();
    snapshot_.prefilteredSpecularBuffer = resources_->prefilteredSpecularBuffer.get();
    snapshot_.prefilteredSpecularView = resources_->filteredSpecular.view.get();
    snapshot_.prefilteredSpecularSampler = snapshot_.prefilteredSpecularView ? &resources_->filteredSpecular.sampler : nullptr;
    snapshot_.width = resources_->width;
    snapshot_.height = resources_->height;
    snapshot_.mapAvailable = resources_->mapAvailable;
}

void EnvironmentLightingSubsystem::shutdown()
{
    if (pendingPublication_ != nullptr) { pendingPublication_->cancel(); }
    pendingPublication_.reset();
    for (DecodeJob& job : decodeJobs_) {
        if (job.future.valid()) {
            job.future.wait();
        }
    }
    decodeJobs_.clear();
    pendingDecodePath_.clear();
    pendingDecodeGeneration_ = 0;
    readyDecode_.reset();
    resources_.reset();
    physicalPublications_.clear();
    pendingFramePublications_.clear();
    mediumPublications_.clear();
    atmosphereKernels_.reset();
    nextPhysicalAllocationGeneration_ = 0;
    nextMediumAllocationGeneration_ = 0;
    nextContentRevision_ = 0;
    nextMediumContentRevision_ = 0;
    contentRevisionByKey_.clear();
    mediumContentRevisionByKey_.clear();
    physicalProducerCount_ = 0;
    physicalCacheHitCount_ = 0;
    mediumShareCount_ = 0;
    celestialLightsBuffer_.reset();
    celestialPublications_.clear();
    nextCelestialResourceRevision_ = 0;
    celestialResourceRevision_ = 0;
    pdfCompute_.clear();
    gpuPrecompute_.reset();
    snapshot_ = {};
    device_ = nullptr;
    world_ = nullptr;
    requestInitialized_ = false;
}

} // namespace metallic::render
