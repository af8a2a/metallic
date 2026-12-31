#include "Runtime/IO/Utf8Path.h"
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
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numbers>
#include <span>
#include <stop_token>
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
    std::shared_ptr<Buffer> radiance;
    std::unique_ptr<Buffer> sphericalHarmonicsPartials;
};

template<class Fill>
Result<std::shared_ptr<Buffer>> stageEnvironmentRadiance(Device& device, uint32_t width, uint32_t height, Fill fill)
{
    // Write every level directly into one upload. Each mip reads the previous
    // level on the CPU, so this allocation needs cacheable host access.
    size_t components = 0;
    for (uint32_t mip = 0; mip < std::bit_width(std::max(width, height)); ++mip) {
        const size_t texels = size_t(std::max(width >> mip, 1u)) * std::max(height >> mip, 1u);
        if (texels > (std::numeric_limits<size_t>::max() / sizeof(float) - components) / 4) {
            return makeError(Error::InvalidArgument);
        }
        components += texels * 4;
    }
    const size_t bytes = components * sizeof(float);
    auto buffer = device.createBuffer(BufferDesc{
        .size = bytes,
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostCached,
        .queueAccess = QueueAccessBits::Graphics,
    });
    if (!buffer) { return makeError(buffer.error()); }
    void* mapped = (*buffer)->map();
    if (mapped == nullptr) { return makeError(Error::Failure); }
    fill(std::span(static_cast<float*>(mapped), components));
    (*buffer)->flush({0, bytes});
    (*buffer)->unmap();
    return std::shared_ptr<Buffer>(std::move(*buffer));
}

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
    // Retain the immutable upload through cancellation/re-recording and GPU retirement.
    Result<std::shared_ptr<Buffer>> stagedRadiance;
    // Component offsets into the upload, including the unchanged full-resolution base.
    std::vector<size_t> mipOffsets{0};
    uint32_t width = 1;
    uint32_t height = 1;
    EnvironmentDominantPeakInfo dominantPeak{};
    bool mapAvailable = false;
    bool placeholder = false;
    std::string error;

    // §9.3 & §10.2 CPU energy-conserving 22-deg dominant HDRI peak & solar-core RMS angular radius analysis.
    void analyzeDominantPeak(std::span<const float> basePixels)
    {
        dominantPeak = {};
        if (width < 2u || height < 2u || basePixels.size() < size_t(width) * height * 4u) {
            return;
        }
        const double dPhi = (2.0 * std::numbers::pi) / double(width);
        const double dTheta = std::numbers::pi / double(height);
        double lumSolidSum = 0.0;
        double solidSum = 0.0;
        double bestLum = -1.0;
        uint32_t bestX = 0u;
        uint32_t bestY = 0u;

        // Pass 1: spherical mean luminance and peak pixel (matching strandEnvDirToUv equirect convention).
        for (uint32_t y = 0u; y < height; ++y) {
            const double theta = (double(y) + 0.5) * dTheta;
            const double sinTheta = std::max(std::sin(theta), 1e-6);
            const double dOmega = dPhi * dTheta * sinTheta;
            for (uint32_t x = 0u; x < width; ++x) {
                const size_t idx = (size_t(y) * width + x) * 4u;
                const float r = basePixels[idx + 0u];
                const float g = basePixels[idx + 1u];
                const float b = basePixels[idx + 2u];
                const double lum = double(color::luminance({r, g, b}));
                lumSolidSum += lum * dOmega;
                solidSum += dOmega;
                if (lum > bestLum) {
                    bestLum = lum;
                    bestX = x;
                    bestY = y;
                }
            }
        }

        const double meanLum = (solidSum > 1e-8) ? (lumSolidSum / solidSum) : 0.0;
        const double peakCap = std::max(3.5 * meanLum, 1.5);
        dominantPeak.meanLuminance = static_cast<float>(meanLum);
        dominantPeak.peakCap = static_cast<float>(peakCap);

        auto dirForTexel = [&](uint32_t x, uint32_t y) -> std::array<double, 3> {
            const double u = (double(x) + 0.5) / double(width);
            const double v = (double(y) + 0.5) / double(height);
            const double phi = (u - 0.5) * (2.0 * std::numbers::pi);
            const double theta = v * std::numbers::pi;
            const double sinT = std::sin(theta);
            return {sinT * std::cos(phi), std::cos(theta), sinT * std::sin(phi)};
        };

        const auto peakDir = dirForTexel(bestX, bestY);
        if (bestLum <= peakCap) {
            dominantPeak.dominantDir = {
                static_cast<float>(peakDir[0]),
                static_cast<float>(peakDir[1]),
                static_cast<float>(peakDir[2]),
            };
            dominantPeak.sunCoreRmsDeg = 0.75f;
            dominantPeak.hasSunPeak = false;
            return;
        }

        // Pass 2: refine centroid and integrate excess irradiance inside the 22-deg cone (cos >= 0.927).
        double dirSum[3]{0.0, 0.0, 0.0};
        double sunIrr[3]{0.0, 0.0, 0.0};
        double excessWeightSum = 0.0;
        for (uint32_t y = 0u; y < height; ++y) {
            const double theta = (double(y) + 0.5) * dTheta;
            const double sinTheta = std::max(std::sin(theta), 1e-6);
            const double dOmega = dPhi * dTheta * sinTheta;
            for (uint32_t x = 0u; x < width; ++x) {
                const auto d = dirForTexel(x, y);
                const double cosA = d[0] * peakDir[0] + d[1] * peakDir[1] + d[2] * peakDir[2];
                if (cosA < 0.927) { continue; }
                const size_t idx = (size_t(y) * width + x) * 4u;
                const double r = double(basePixels[idx + 0u]);
                const double g = double(basePixels[idx + 1u]);
                const double b = double(basePixels[idx + 2u]);
                const double lum = double(color::luminance({float(r), float(g), float(b)}));
                if (lum <= peakCap) { continue; }
                const double alpha = (lum - peakCap) / std::max(lum, 1e-6);
                const double w = (lum - peakCap) * dOmega;
                sunIrr[0] += alpha * r * dOmega;
                sunIrr[1] += alpha * g * dOmega;
                sunIrr[2] += alpha * b * dOmega;
                dirSum[0] += d[0] * w;
                dirSum[1] += d[1] * w;
                dirSum[2] += d[2] * w;
                excessWeightSum += w;
            }
        }

        double dLen = std::sqrt(dirSum[0] * dirSum[0] + dirSum[1] * dirSum[1] + dirSum[2] * dirSum[2]);
        std::array<double, 3> domDir = peakDir;
        if (dLen > 1e-8) {
            domDir = {dirSum[0] / dLen, dirSum[1] / dLen, dirSum[2] / dLen};
        }

        // Pass 3: flux-weighted RMS angular radius of the bright solar core (lum > max(10*meanLum, 5.0)).
        const double coreThresh = std::max(10.0 * meanLum, 5.0);
        double coreAng2Sum = 0.0, coreWSum = 0.0;
        double allAng2Sum = 0.0, allWSum = 0.0;
        for (uint32_t y = 0u; y < height; ++y) {
            const double theta = (double(y) + 0.5) * dTheta;
            const double sinTheta = std::max(std::sin(theta), 1e-6);
            const double dOmega = dPhi * dTheta * sinTheta;
            for (uint32_t x = 0u; x < width; ++x) {
                const auto d = dirForTexel(x, y);
                const double cosA = std::clamp(d[0] * domDir[0] + d[1] * domDir[1] + d[2] * domDir[2], -1.0, 1.0);
                if (cosA < 0.927) { continue; }
                const size_t idx = (size_t(y) * width + x) * 4u;
                const double lum = double(color::luminance({basePixels[idx + 0u], basePixels[idx + 1u], basePixels[idx + 2u]}));
                if (lum <= peakCap) { continue; }
                const double ang = std::acos(cosA);
                const double w = (lum - peakCap) * dOmega;
                allAng2Sum += w * ang * ang;
                allWSum += w;
                if (lum > coreThresh) {
                    coreAng2Sum += w * ang * ang;
                    coreWSum += w;
                }
            }
        }
        const double rmsRad = (coreWSum > 1e-8)
            ? std::sqrt(coreAng2Sum / coreWSum)
            : ((allWSum > 1e-8) ? std::sqrt(allAng2Sum / allWSum) : 0.01309);
        const float rmsDeg = std::clamp(static_cast<float>(rmsRad * (180.0 / std::numbers::pi)), 0.25f, 15.0f);

        dominantPeak.dominantDir = {
            static_cast<float>(domDir[0]),
            static_cast<float>(domDir[1]),
            static_cast<float>(domDir[2]),
        };
        dominantPeak.sunIrradiance = {
            static_cast<float>(sunIrr[0]),
            static_cast<float>(sunIrr[1]),
            static_cast<float>(sunIrr[2]),
        };
        dominantPeak.sunCoreRmsDeg = rmsDeg;
        dominantPeak.hasSunPeak = (excessWeightSum > 1e-4) &&
            (color::luminance({dominantPeak.sunIrradiance[0], dominantPeak.sunIrradiance[1], dominantPeak.sunIrradiance[2]}) > 0.02f);
    }

    void buildMipChain(std::span<float> pixels)
    {
        uint32_t sourceWidth = width, sourceHeight = height;
        while (sourceWidth > 1 || sourceHeight > 1) {
            const uint32_t targetWidth = std::max(sourceWidth / 2, 1u);
            const uint32_t targetHeight = std::max(sourceHeight / 2, 1u);
            const size_t sourceOffset = mipOffsets.back();
            const size_t targetOffset = sourceOffset + size_t(sourceWidth) * sourceHeight * 4;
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
    std::stop_source stop;
    std::future<DecodedEnvironment> future;
};

struct EnvironmentLightingSubsystem::GPUPrecompute {
    ComputeKernel program;
    Device* device = nullptr;
    ResourceLease linearSamplerLease;
    uint32_t linearSamplerHandle = kEnvironmentPrecomputeInvalidSampler;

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
        linearSamplerLease = {};
        linearSamplerHandle = kEnvironmentPrecomputeInvalidSampler;
        const auto native = vulkan::nativeDevice(device);
        VkFormatProperties properties{};
        native.instanceFunctions->vkGetPhysicalDeviceFormatProperties(
            native.physicalDevice, VK_FORMAT_R32G32B32A32_SFLOAT, &properties);
        constexpr VkFormatFeatureFlags required =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        if ((properties.optimalTilingFeatures & required) == required) {
            auto registry = metallic::render::ResourceRegistry::forDevice(device);
            if (!registry) { return makeError(registry.error()); }
            auto samplerLease = (*registry)->sampler({
                .minFilter = SamplerFilter::Linear,
                .magFilter = SamplerFilter::Linear,
                .mipFilter = SamplerFilter::Linear,
                .addressU = SamplerAddressMode::Repeat,
                .addressV = SamplerAddressMode::ClampToEdge,
                .addressW = SamplerAddressMode::ClampToEdge,
                .minLod = 0.0f,
                .maxLod = 1000.0f,
            });
            if (!samplerLease) { return makeError(samplerLease.error()); }
            linearSamplerLease = std::move(*samplerLease);
            linearSamplerHandle = linearSamplerLease.shaderIndex();
        }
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

    Result<> buildSH(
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
            .mode = 0u,
            .width = width,
            .height = height,
            .partialCount = partialCount,
            .dispatchWidth = dispatchWidth,
            .procedural = procedural ? 1u : 0u,
            .linearSamplerHandle = kEnvironmentPrecomputeInvalidSampler,
            .specularLayerRange = 0u,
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
        push.mode = 1u;
        return dispatch(kEnvironmentSHCoefficientCount);
    }

    Result<> buildSpecular(
        CommandBuffer& commandBuffer,
        TextureView& radianceView,
        Buffer& partials,
        Buffer& coefficients,
        Buffer& specular,
        uint32_t width,
        uint32_t height,
        bool procedural,
        uint32_t startLayer = 0u,
        uint32_t layerCount = 0u)
    {
        auto registry = metallic::render::ResourceRegistry::forDevice(*device);
        if (!registry) { return makeError(registry.error()); }
        ParameterWriter writer(*device, **registry, metallic::render::RenderFrameContext::from(commandBuffer));
        uint32_t samplerHandle = kEnvironmentPrecomputeInvalidSampler;
        if (!procedural && linearSamplerLease.valid()) {
            if (auto useResult = writer.use(linearSamplerLease); !useResult) { return useResult; }
            samplerHandle = linearSamplerHandle;
        }
        EnvironmentLightingPrecomputeParams params{
            .radiance = writer.sampledImage(&radianceView),
            .partials = writer.bufferSpan(&partials, 16, 16),
            .coefficients = writer.bufferSpan(&coefficients, 16, 16),
            .specular = writer.bufferSpan(&specular, 16, 16),
            .settings = EnvironmentLightingPrecomputePush{
                .mode = 2u,
                .width = width,
                .height = height,
                .partialCount = 0u,
                .dispatchWidth = 0u,
                .procedural = procedural ? 1u : 0u,
                .linearSamplerHandle = samplerHandle,
                .specularLayerRange = layerCount == 0u ? 0u : packEnvironmentSpecularLayerRange(startLayer, layerCount),
            },
        };
        auto encoded = writer.encode(params, kEnvironmentLightingPrecomputeABI, ParameterTransport::InlinePush);
        if (!encoded) { return makeError(encoded.error()); }
        const uint32_t activeLayers = layerCount == 0u ? 8u : layerCount;
        return program.dispatch(commandBuffer, *encoded, 256u * 128u * activeLayers / kEnvironmentSHThreadCount, 1u);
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
        if (auto result = buildSH(commandBuffer, radianceView, partials, coefficients, specular, width, height, procedural); !result) {
            return result;
        }
        return buildSpecular(commandBuffer, radianceView, partials, coefficients, specular, width, height, procedural, 0u, 0u);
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
    EnvironmentDominantPeakInfo dominantPeak{};
    bool mapAvailable = false;
};

namespace {

struct AtmosphereWindSnapshot {
    bool activeClouds = false;
    bool voxelCloud = false;
    bool neuralEnabled = false;
    float windSpeed = 0.0f;
    std::array<float, 2> windDirection{0.0f, 0.0f};
    double cloudElapsedSeconds = 0.0;
    std::array<double, 2> voxelOffsetMetres{0.0, 0.0};
    std::array<float, 4> voxelAuthoredXZ{0.0f, 0.0f, 0.0f, 0.0f};
};

} // namespace

struct EnvironmentLightingSubsystem::IblBacking {
    AtmosphereResourcesGPU atmosphere;
    ImportancePdfTexture pdf;
    std::unique_ptr<Buffer> sphericalHarmonicsBuffer;
    std::unique_ptr<Buffer> prefilteredSpecularBuffer;
    FilteredEnvironmentSpecular filteredSpecular;
    std::unique_ptr<Buffer> partials;
    bool hasAerial = true;
};

struct EnvironmentLightingSubsystem::IblPublication {
    std::shared_ptr<IblBacking> backing;
    GPUAtmosphereParameters parameters{};
    AtmosphereWindSnapshot wind{};
    std::array<double, 3> observerWorldMetres{0.0, 0.0, 0.0};
    uint64_t revision = 0;
    uint64_t contentKey = 0;
    uint64_t nonWindKey = 0;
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
    bool hasAerial = true;
    uint64_t lastUsedFrame = 0;
};

struct EnvironmentLightingSubsystem::CloudShadowPublication {
    AtmosphereResourcesGPU::SharedCloudShadowHandle handle;
    GPUAtmosphereParameters parameters{};
    AtmosphereWindSnapshot wind{};
    uint64_t revision = 0;
    uint64_t contentKey = 0;
    uint64_t nonWindKey = 0;
    uint64_t allocationGeneration = 0;
    uint64_t producerDedupKey = 0;
    uint64_t preparedFrameSerial = 0;
    GPUCompletionPoint completion;
    bool committed = false;
    bool cancelled = false;
    uint64_t lastUsedFrame = 0;
};

struct EnvironmentLightingSubsystem::CloudLightingPublication {
    AtmosphereResourcesGPU::SharedCloudLightingHandle handle;
    GPUAtmosphereParameters parameters{};
    AtmosphereWindSnapshot wind{};
    uint64_t nonWindKey = 0;
    uint64_t allocationGeneration = 0;
    uint64_t producerDedupKey = 0;
    uint64_t preparedFrameSerial = 0;
    GPUCompletionPoint completion;
    bool committed = false;
    bool cancelled = false;
    uint64_t lastUsedFrame = 0;
};

struct EnvironmentLightingSubsystem::ParameterBufferSlot {
    std::unique_ptr<Buffer> buffer;
    GPUAtmosphereParameters unpatchedParameters{};
    GPUAtmosphereParameters patchedParameters{};
    uint32_t cloudLightingIndex = UINT32_MAX;
    uint32_t cloudShadowIndex = UINT32_MAX;
    uint64_t preparedFrameSerial = 0;
};

struct EnvironmentLightingSubsystem::ResolvedPhysicalBundle {
    std::shared_ptr<IblPublication> ibl;
    std::shared_ptr<CloudShadowPublication> cloudShadow;
    std::shared_ptr<CloudLightingPublication> cloudLighting;
    std::shared_ptr<ParameterBufferSlot> parameters;
    uint64_t combinedRevision = 0;
    uint64_t combinedAllocationGeneration = 0;
    uint64_t producerDedupKey = 0;
    bool producedThisFrame = false;
    bool iblProducedThisFrame = false;
    bool cloudShadowProducedThisFrame = false;
    bool cloudLightingProducedThisFrame = false;
    bool mediumProducedThisFrame = false;
    bool parametersNeedsHostBarrier = false;
    bool wasCacheHit = false;
};

struct EnvironmentLightingSubsystem::IblCacheEntry {
    std::shared_ptr<IblPublication> ibl;
    std::shared_ptr<ResolvedPhysicalBundle> exactBundle;
};

struct EnvironmentLightingSubsystem::PendingCloudShadowJob {
    uint64_t nonWindKey = 0;
    std::shared_ptr<CloudShadowPublication> target;
    std::shared_ptr<ParameterBufferSlot> frozenParams;
    AtmosphereResourcesGPU::SharedMediumHandle medium;
    std::shared_ptr<CloudLightingPublication> cloudLighting;
    uint32_t nextPhase = 0;
    uint64_t lastScheduledFrame = 0;
    uint64_t activePhaseDedupKey = 0;
    GPUCompletionPoint lastPhaseCompletion;
    bool phaseInFlight = false;
};

struct EnvironmentLightingSubsystem::PendingIblJob {
    uint64_t nonWindKey = 0;
    std::shared_ptr<IblPublication> target;
    std::shared_ptr<CloudShadowPublication> shadow;
    std::shared_ptr<CloudLightingPublication> cloudLighting;
    std::shared_ptr<ParameterBufferSlot> frozenParams;
    AtmosphereResourcesGPU::SharedMediumHandle medium;
    environment::EnvironmentSnapshot envCopy;
    std::array<double, 3> observerCopy{0.0, 0.0, 0.0};
    uint32_t nextPhase = 0;
    uint64_t lastScheduledFrame = 0;
    uint64_t activePhaseDedupKey = 0;
    GPUCompletionPoint lastPhaseCompletion;
    bool phaseInFlight = false;
};

struct EnvironmentLightingSubsystem::PooledCloudShadowBacking {
    AtmosphereResourcesGPU::SharedCloudShadowHandle handle;
    GPUCompletionPoint completion;
    uint64_t retiredFrame = 0;
};

struct EnvironmentLightingSubsystem::PooledIblBacking {
    std::shared_ptr<IblBacking> backing;
    GPUCompletionPoint completion;
    uint64_t retiredFrame = 0;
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
            for (const auto& entry : owner_.iblPublications_) {
                owner_.host_->retire(entry.ibl);
                owner_.host_->retire(entry.exactBundle);
            }
            for (const auto& publication : owner_.pendingIblPublications_) { owner_.host_->retire(publication); }
            for (const auto& shadow : owner_.cloudShadowPublications_) { owner_.host_->retire(shadow); }
            for (const auto& shadow : owner_.pendingCloudShadowPublications_) { owner_.host_->retire(shadow); }
            for (const auto& lighting : owner_.cloudLightingPublications_) { owner_.host_->retire(lighting); }
            for (const auto& lighting : owner_.pendingCloudLightingPublications_) { owner_.host_->retire(lighting); }
            for (const auto& job : owner_.pendingCloudShadowJobs_) { owner_.host_->retire(job); }
            for (const auto& job : owner_.pendingIblJobs_) { owner_.host_->retire(job); }
            for (const auto& pooled : owner_.cloudShadowBackingPool_) { owner_.host_->retire(pooled.handle.owner); }
            for (const auto& pooled : owner_.iblBackingPool_) { owner_.host_->retire(pooled.backing); }
            for (const auto& slot : owner_.parameterBufferPool_) { owner_.host_->retire(slot); }
            for (const auto& bundle : owner_.frameResolvedBundles_) { owner_.host_->retire(bundle); }
            for (const auto& medium : owner_.mediumPublications_) {
                owner_.host_->retire(medium.medium.transmittanceOwner);
                owner_.host_->retire(medium.medium.multiScatteringOwner);
            }
        }
        owner_.iblPublications_.clear();
        owner_.pendingIblPublications_.clear();
        owner_.cloudShadowPublications_.clear();
        owner_.pendingCloudShadowPublications_.clear();
        owner_.cloudLightingPublications_.clear();
        owner_.pendingCloudLightingPublications_.clear();
        owner_.pendingCloudShadowJobs_.clear();
        owner_.pendingIblJobs_.clear();
        owner_.cloudShadowBackingPool_.clear();
        owner_.iblBackingPool_.clear();
        owner_.parameterBufferPool_.clear();
        owner_.frameResolvedBundles_.clear();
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
    for (auto& job : decodeJobs_) { job.stop.request_stop(); }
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
        readyDecode_ = std::move(decoded);
        return;
    }

    if (resources_ == nullptr) {
        auto placeholder = std::make_unique<DecodedEnvironment>();
        placeholder->generation = generation;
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
    // The host initializes the device before onWorldChanged and joins every job at shutdown.
    job.future = std::async(std::launch::async,
        [pathToDecode, generation, sourceColorSpace, explicitSourceColorSpace, device = device_, stop = job.stop.get_token()]() {
        DecodedEnvironment decoded;
        decoded.generation = generation;
        constexpr uint64_t kMaxEnvironmentFileBytes = 512ull * 1024ull * 1024ull;
        std::error_code sizeError;
        const uint64_t fileSize = std::filesystem::file_size(pathToDecode, sizeError);
        if (sizeError || fileSize == 0 || fileSize > kMaxEnvironmentFileBytes) {
            decoded.error = "Failed to open environment map '" + io::pathUtf8(pathToDecode) + "'";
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
            decoded.error = "Failed to open environment map '" + io::pathUtf8(pathToDecode) + "'";
            return decoded;
        }
        std::vector<uint8_t> encodedBytes(static_cast<size_t>(fileSize));
        file.read(reinterpret_cast<char*>(encodedBytes.data()), static_cast<std::streamsize>(fileSize));
        if (!file || static_cast<uint64_t>(file.gcount()) != fileSize) {
            decoded.error = "Failed to read environment map '" + io::pathUtf8(pathToDecode) + "'";
            return decoded;
        }

        if (stop.stop_requested()) { return decoded; }
        const bool isOpenEXR = metallicIsOpenEXRMagic(encodedBytes.data(), encodedBytes.size());
        bool useEXRMatrix = false;
        color::Matrix exrToWorking = color::kIdentityMatrix;
        const auto stagePixels = [&](std::span<const float> radiancePixels) {
            if (stop.stop_requested()) { return; }
            decoded.stagedRadiance = stageEnvironmentRadiance(*device, decoded.width, decoded.height, [&](std::span<float> output) {
                for (size_t index = 0; index < radiancePixels.size(); index += 4) {
                    const float r = std::isfinite(radiancePixels[index]) ? std::max(radiancePixels[index], 0.0f) : 0.0f;
                    const float g = std::isfinite(radiancePixels[index + 1]) ? std::max(radiancePixels[index + 1], 0.0f) : 0.0f;
                    const float b = std::isfinite(radiancePixels[index + 2]) ? std::max(radiancePixels[index + 2], 0.0f) : 0.0f;
                    const auto rgb = useEXRMatrix
                        ? color::transform(exrToWorking, {r, g, b})
                        : color::fromSource({r, g, b}, sourceColorSpace);
                    std::copy(rgb.begin(), rgb.end(), output.begin() + index);
                    output[index + 3] = 1.0f;
                }
                if (!stop.stop_requested()) {
                    decoded.analyzeDominantPeak(output);
                    decoded.buildMipChain(output);
                }
            });
            decoded.mapAvailable = true;
        };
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
                decoded.error = "Failed to decode OpenEXR environment map '" + io::pathUtf8(pathToDecode) + "'";
                if (exrError[0] != '\0') {
                    decoded.error += ": ";
                    decoded.error += exrError;
                }
                if (exrPixels != nullptr) { metallicFreeOpenEXRPixels(exrPixels); }
                return decoded;
            }
            std::unique_ptr<float, decltype(&metallicFreeOpenEXRPixels)> decodedEXR(exrPixels, metallicFreeOpenEXRPixels);
            std::string colorError;
            const std::optional<ColorSpaceDesc> explicitOverride =
                explicitSourceColorSpace ? std::optional<ColorSpaceDesc>(sourceColorSpace) : std::nullopt;
            if (!color::resolveEXRToWorkingMatrix(
                    exrMeta,
                    explicitOverride,
                    sceneWorkingColorSpace(),
                    exrToWorking,
                    &colorError)) {
                decoded.error = "Invalid OpenEXR color metadata for environment map '" + io::pathUtf8(pathToDecode) + "': " + colorError;
                return decoded;
            }
            useEXRMatrix = true;
            const uint64_t componentCount = static_cast<uint64_t>(exrWidth) * exrHeight * 4ull;
            if (componentCount > std::numeric_limits<size_t>::max()) {
                decoded.error = "Decoded environment map is too large: " + io::pathUtf8(pathToDecode);
                return decoded;
            }
            decoded.width = exrWidth;
            decoded.height = exrHeight;
            stagePixels({decodedEXR.get(), static_cast<size_t>(componentCount)});
#else
            decoded.error = "OpenEXR environment decoding is unavailable in this build: " + io::pathUtf8(pathToDecode);
            return decoded;
#endif
        } else {
            if (encodedBytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
                decoded.error = "Environment map exceeds decoder size limit: " + io::pathUtf8(pathToDecode);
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
            std::unique_ptr<void, decltype(&stbi_image_free)> decodedImage(pixels, stbi_image_free);
            if (pixels == nullptr || width <= 0 || height <= 0) {
                decoded.error = "Failed to decode environment map '" + io::pathUtf8(pathToDecode) + "'";
                if (const char* reason = stbi_failure_reason()) {
                    decoded.error += ": ";
                    decoded.error += reason;
                }
                return decoded;
            }
            const uint64_t componentCount = static_cast<uint64_t>(width) * height * 4ull;
            if (componentCount > std::numeric_limits<size_t>::max()) {
                decoded.error = "Decoded environment map is too large: " + io::pathUtf8(pathToDecode);
                return decoded;
            }
            decoded.width = static_cast<uint32_t>(width);
            decoded.height = static_cast<uint32_t>(height);
            if (encodedLDR) {
                std::vector<float> radiancePixels(static_cast<size_t>(componentCount));
                for (size_t index = 0; index < radiancePixels.size(); ++index) {
                    radiancePixels[index] = highBitDepth
                        ? static_cast<const stbi_us*>(pixels)[index] / 65535.0f
                        : static_cast<const stbi_uc*>(pixels)[index] / 255.0f;
                }
                stagePixels(radiancePixels);
            } else {
                stagePixels({static_cast<const float*>(decodedImage.get()), static_cast<size_t>(componentCount)});
            }
        }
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
    auto radiance = decoded.mapAvailable ? decoded.stagedRadiance :
        stageEnvironmentRadiance(*device_, 1, 1, [](std::span<float> output) {
            constexpr std::array black{0.0f, 0.0f, 0.0f, 1.0f};
            std::copy(black.begin(), black.end(), output.begin());
        });
    if (!radiance) {
        log = "EnvironmentLightingSubsystem failed to stage the radiance upload";
        return makeError(radiance.error());
    }

    auto next = std::make_shared<Resources>();
    next->width = std::max(decoded.width, 1u);
    next->height = std::max(decoded.height, 1u);
    next->dominantPeak = decoded.dominantPeak;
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

    auto staging = std::make_shared<EnvironmentUploadResources>();
    staging->radiance = std::move(*radiance);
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

constexpr size_t kPhysicalCacheCapacity = 8;
constexpr size_t kBackingPoolCapacity = 2;
constexpr size_t kParameterRingMaxSlots = 16;
constexpr uint32_t kCloudShadowSlicePhases = 4u;
constexpr uint32_t kIblSlicePhases = 5u;
constexpr double kSmoothWindMaxJumpMetres = 500.0;

uint64_t fnv1aBytes(uint64_t hash, std::span<const std::byte> bytes)
{
    for (const auto byte : bytes) {
        hash = (hash ^ std::to_integer<uint8_t>(byte)) * 1099511628211ull;
    }
    return hash;
}

uint64_t fnv1aFloat(uint64_t hash, float value)
{
    const float normalized = value == 0.0f ? 0.0f : value;
    return fnv1aBytes(hash, std::as_bytes(std::span{&normalized, size_t{1}}));
}

uint64_t fnv1aFloat4(uint64_t hash, const std::array<float, 4>& values)
{
    for (float value : values) { hash = fnv1aFloat(hash, value); }
    return hash;
}

uint64_t fnv1aUInt32(uint64_t hash, uint32_t value)
{
    return fnv1aBytes(hash, std::as_bytes(std::span{&value, size_t{1}}));
}

uint64_t hashAtmosphereParameters(const GPUAtmosphereParameters& parameters)
{
    uint64_t contentHash = 14695981039346656037ull;
    contentHash = fnv1aBytes(contentHash, std::as_bytes(std::span{&parameters, size_t{1}}));
    return contentHash | (1ull << 63);
}

uint64_t hashAtmosphereMedium(const GPUAtmosphereParameters& parameters)
{
    uint64_t hash = 14695981039346656037ull;
    hash = fnv1aFloat(hash, parameters.observerPlanetBottom[3]);
    hash = fnv1aFloat(hash, parameters.observerWorldTop[3]);
    hash = fnv1aFloat4(hash, parameters.rayleighScaleHeight);
    hash = fnv1aFloat4(hash, parameters.mieScatteringScaleHeight);
    hash = fnv1aFloat4(hash, parameters.mieExtinctionAnisotropy);
    hash = fnv1aFloat4(hash, parameters.ozoneCenter);
    hash = fnv1aFloat4(hash, parameters.groundOzoneWidth);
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

AtmosphereWindSnapshot extractWindSnapshot(
    const environment::EnvironmentSnapshot& environment,
    const GPUAtmosphereParameters& parameters)
{
    const auto& weather = environment.weather;
    const bool activeClouds = weather.cloudEnabled && parameters.cloudLayer[2] > 0.0f &&
        parameters.cloudLayer[3] > 0.0f && parameters.cloudOptics[0] > 0.0f;
    const auto windDir = environment::normalizedWeatherWindDirection(weather);
    AtmosphereWindSnapshot snapshot{};
    snapshot.activeClouds = activeClouds;
    snapshot.voxelCloud = weather.voxelCloud.has_value();
    snapshot.neuralEnabled = activeClouds && atmosphereCloudNeuralEnabled(parameters);
    snapshot.windSpeed = weather.windSpeed;
    snapshot.windDirection = {windDir.x, windDir.y};
    snapshot.cloudElapsedSeconds = (activeClouds && weather.windSpeed > 0.0f) ? environment.elapsedSeconds : 0.0;
    snapshot.voxelOffsetMetres = environment.voxelCloudWindOffsetMetres;
    if (weather.voxelCloud) {
        snapshot.voxelAuthoredXZ = {
            weather.voxelCloud->minimumMetres.x,
            weather.voxelCloud->minimumMetres.z,
            weather.voxelCloud->maximumMetres.x,
            weather.voxelCloud->maximumMetres.z,
        };
    }
    return snapshot;
}

// Excludes ONLY wind-driven fields: cloudAdvection.{x,z}, cloudDetailSampling.{z,w}
// (when separate detail mode is active), weatherComposition[3], voxelCloudMinKm.{x,z},
// voxelCloudMaxKm.{x,z}, cloudShadowNearExtensionKm, and patched bindless indices
// settings[3] / cloudShadowMoonAnchor[3].
uint64_t hashNonWindAtmosphereParameters(
    const GPUAtmosphereParameters& p,
    const AtmosphereWindSnapshot& wind)
{
    uint64_t hash = 14695981039346656037ull;
    hash = fnv1aFloat4(hash, p.observerPlanetBottom);
    hash = fnv1aFloat4(hash, p.observerWorldTop);
    hash = fnv1aFloat4(hash, p.rayleighScaleHeight);
    hash = fnv1aFloat4(hash, p.mieScatteringScaleHeight);
    hash = fnv1aFloat4(hash, p.mieExtinctionAnisotropy);
    hash = fnv1aFloat4(hash, p.ozoneCenter);
    hash = fnv1aFloat4(hash, p.groundOzoneWidth);
    hash = fnv1aFloat4(hash, p.sunDirectionRadius);
    hash = fnv1aFloat4(hash, p.sunIrradianceEnabled);
    hash = fnv1aFloat4(hash, p.moonDirectionRadius);
    hash = fnv1aFloat4(hash, p.moonIrradianceEnabled);
    for (size_t i = 0; i < 3; ++i) { hash = fnv1aFloat(hash, p.settings[i]); }
    hash = fnv1aFloat4(hash, p.cloudLayer);
    hash = fnv1aFloat4(hash, p.cloudOptics);
    hash = fnv1aFloat(hash, p.cloudAdvection[1]);
    hash = fnv1aUInt32(hash, std::bit_cast<uint32_t>(p.cloudAdvection[3]));
    hash = fnv1aFloat4(hash, p.cloudShadowCentre);
    hash = fnv1aFloat4(hash, p.cloudShadowBudget);
    for (size_t i = 0; i < 3; ++i) { hash = fnv1aFloat(hash, p.weatherComposition[i]); }
    hash = fnv1aFloat4(hash, p.moonToSun);
    hash = fnv1aFloat4(hash, p.moonPhase);
    for (size_t i = 0; i < 3; ++i) { hash = fnv1aFloat(hash, p.cloudShadowMoonAnchor[i]); }
    hash = fnv1aFloat4(hash, p.cloudShapeTransform);
    hash = fnv1aFloat(hash, p.cloudDetailSampling[0]);
    hash = fnv1aFloat(hash, p.cloudDetailSampling[1]);
    hash = fnv1aFloat(hash, p.cloudDetailSampling[0] == 0.0f ? p.cloudDetailSampling[2] : 0.0f);
    hash = fnv1aFloat(hash, p.voxelCloudMinKm[1]);
    hash = fnv1aFloat(hash, p.voxelCloudMinKm[3]);
    hash = fnv1aFloat(hash, p.voxelCloudMaxKm[1]);
    hash = fnv1aUInt32(hash, std::bit_cast<uint32_t>(p.voxelCloudMaxKm[3]));
    hash = fnv1aUInt32(hash, (wind.activeClouds ? 1u : 0u) | (wind.voxelCloud ? 2u : 0u));
    hash = fnv1aFloat4(hash, wind.voxelAuthoredXZ);
    return hash == 0 ? 1ull : hash;
}

bool sameClearSkyAtmosphereParameters(
    const GPUAtmosphereParameters& a,
    const AtmosphereWindSnapshot& windA,
    const GPUAtmosphereParameters& b,
    const AtmosphereWindSnapshot& windB)
{
    if (windA.activeClouds || windB.activeClouds) { return false; }
    return a.observerPlanetBottom[3] == b.observerPlanetBottom[3] &&
        a.observerWorldTop[3] == b.observerWorldTop[3] &&
        a.rayleighScaleHeight == b.rayleighScaleHeight &&
        a.mieScatteringScaleHeight == b.mieScatteringScaleHeight &&
        a.mieExtinctionAnisotropy == b.mieExtinctionAnisotropy &&
        a.ozoneCenter == b.ozoneCenter &&
        a.groundOzoneWidth == b.groundOzoneWidth &&
        a.sunDirectionRadius == b.sunDirectionRadius &&
        a.sunIrradianceEnabled == b.sunIrradianceEnabled &&
        a.moonDirectionRadius == b.moonDirectionRadius &&
        a.moonIrradianceEnabled == b.moonIrradianceEnabled &&
        a.settings[0] == b.settings[0] && a.settings[1] == b.settings[1] && a.settings[2] == b.settings[2] &&
        a.cloudLayer == b.cloudLayer &&
        a.cloudOptics == b.cloudOptics &&
        a.weatherComposition[0] == b.weatherComposition[0] &&
        a.weatherComposition[1] == b.weatherComposition[1] &&
        a.weatherComposition[2] == b.weatherComposition[2] &&
        a.moonToSun == b.moonToSun &&
        a.moonPhase == b.moonPhase;
}

bool sameNonWindAtmosphereParameters(
    const GPUAtmosphereParameters& a,
    const AtmosphereWindSnapshot& windA,
    const GPUAtmosphereParameters& b,
    const AtmosphereWindSnapshot& windB)
{
    const float warpA = a.cloudDetailSampling[0] == 0.0f ? a.cloudDetailSampling[2] : 0.0f;
    const float warpB = b.cloudDetailSampling[0] == 0.0f ? b.cloudDetailSampling[2] : 0.0f;
    return a.observerPlanetBottom == b.observerPlanetBottom &&
        a.observerWorldTop == b.observerWorldTop &&
        a.rayleighScaleHeight == b.rayleighScaleHeight &&
        a.mieScatteringScaleHeight == b.mieScatteringScaleHeight &&
        a.mieExtinctionAnisotropy == b.mieExtinctionAnisotropy &&
        a.ozoneCenter == b.ozoneCenter &&
        a.groundOzoneWidth == b.groundOzoneWidth &&
        a.sunDirectionRadius == b.sunDirectionRadius &&
        a.sunIrradianceEnabled == b.sunIrradianceEnabled &&
        a.moonDirectionRadius == b.moonDirectionRadius &&
        a.moonIrradianceEnabled == b.moonIrradianceEnabled &&
        a.settings[0] == b.settings[0] && a.settings[1] == b.settings[1] && a.settings[2] == b.settings[2] &&
        a.cloudLayer == b.cloudLayer &&
        a.cloudOptics == b.cloudOptics &&
        a.cloudAdvection[1] == b.cloudAdvection[1] &&
        std::bit_cast<uint32_t>(a.cloudAdvection[3]) == std::bit_cast<uint32_t>(b.cloudAdvection[3]) &&
        a.cloudShadowCentre == b.cloudShadowCentre &&
        a.cloudShadowBudget == b.cloudShadowBudget &&
        a.weatherComposition[0] == b.weatherComposition[0] &&
        a.weatherComposition[1] == b.weatherComposition[1] &&
        a.weatherComposition[2] == b.weatherComposition[2] &&
        a.moonToSun == b.moonToSun &&
        a.moonPhase == b.moonPhase &&
        a.cloudShadowMoonAnchor[0] == b.cloudShadowMoonAnchor[0] &&
        a.cloudShadowMoonAnchor[1] == b.cloudShadowMoonAnchor[1] &&
        a.cloudShadowMoonAnchor[2] == b.cloudShadowMoonAnchor[2] &&
        a.cloudShapeTransform == b.cloudShapeTransform &&
        a.cloudDetailSampling[0] == b.cloudDetailSampling[0] &&
        a.cloudDetailSampling[1] == b.cloudDetailSampling[1] &&
        warpA == warpB &&
        a.voxelCloudMinKm[1] == b.voxelCloudMinKm[1] &&
        a.voxelCloudMinKm[3] == b.voxelCloudMinKm[3] &&
        a.voxelCloudMaxKm[1] == b.voxelCloudMaxKm[1] &&
        std::bit_cast<uint32_t>(a.voxelCloudMaxKm[3]) == std::bit_cast<uint32_t>(b.voxelCloudMaxKm[3]) &&
        windA.activeClouds == windB.activeClouds &&
        windA.voxelCloud == windB.voxelCloud &&
        windA.voxelAuthoredXZ == windB.voxelAuthoredXZ;
}

struct WindDriftEvaluation {
    double driftMetres = 0.0;
    bool discontinuity = false;
};

WindDriftEvaluation evaluateWindDrift(
    const AtmosphereWindSnapshot& published,
    const AtmosphereWindSnapshot& current)
{
    if (!current.activeClouds) { return {}; }
    if (current.voxelCloud) {
        return {
            .driftMetres = std::hypot(
                current.voxelOffsetMetres[0] - published.voxelOffsetMetres[0],
                current.voxelOffsetMetres[1] - published.voxelOffsetMetres[1]),
            .discontinuity = false,
        };
    }
    const bool rewind = current.cloudElapsedSeconds < published.cloudElapsedSeconds;
    const bool dirChanged = current.windDirection != published.windDirection &&
        (current.cloudElapsedSeconds > 0.0 || published.cloudElapsedSeconds > 0.0);
    const double curX = current.cloudElapsedSeconds * double(current.windSpeed) * double(current.windDirection[0]);
    const double curZ = current.cloudElapsedSeconds * double(current.windSpeed) * double(current.windDirection[1]);
    const double pubX = published.cloudElapsedSeconds * double(published.windSpeed) * double(published.windDirection[0]);
    const double pubZ = published.cloudElapsedSeconds * double(published.windSpeed) * double(published.windDirection[1]);
    return {
        .driftMetres = std::hypot(curX - pubX, curZ - pubZ),
        .discontinuity = rewind || dirChanged,
    };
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

size_t EnvironmentLightingSubsystem::committedIblCacheSize() const
{
    std::scoped_lock lock(physicalMutex_);
    return iblPublications_.size();
}

size_t EnvironmentLightingSubsystem::committedCloudShadowCacheSize() const
{
    std::scoped_lock lock(physicalMutex_);
    return cloudShadowPublications_.size();
}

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
    return prepareEnvironmentResourceSetImpl(device, host, request, true, outProducerWork, log);
}

Result<std::shared_ptr<const EnvironmentResourceSet>> EnvironmentLightingSubsystem::prepareEnvironmentResourceSetImpl(
    Device& device,
    RenderSubsystemHost& host,
    const EnvironmentRequest& request,
    bool allowTimeSlicing,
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
    const auto wind = extractWindSnapshot(request.environment, parameters);
    const uint64_t contentKey = hashAtmosphereParameters(parameters);
    const uint64_t mediumKey = hashAtmosphereMedium(parameters);
    const uint64_t nonWindKey = hashNonWindAtmosphereParameters(parameters, wind);
    const double shadowTexelMetres =
        (2000.0 * double(request.environment.weather.cloudShadowExtentKm)) /
        double(AtmosphereResourcesGPU::kCloudShadowSize);
    const double shadowThresholdMetres = wind.voxelCloud
        ? 0.0
        : std::clamp(0.125 * shadowTexelMetres, 4.0, 25.0);
    const double iblThresholdMetres = std::clamp(0.5 * shadowTexelMetres, 25.0, 125.0);

    const auto makeDedupKey = [&](uint64_t seed) -> uint64_t {
        uint64_t key = seed ^ ((++nextProducerDedupNonce_) * 0x9E3779B97F4A7C15ull);
        return key == 0 ? 1ull : key;
    };

    const auto computeCombinedVersion = [](const IblPublication& ibl, const CloudShadowPublication& shadow,
        uint64_t& outRevision, uint64_t& outAllocGen) {
        if (shadow.allocationGeneration > ibl.allocationGeneration) {
            outRevision = shadow.revision;
            outAllocGen = shadow.allocationGeneration;
        } else {
            outRevision = ibl.revision;
            outAllocGen = ibl.allocationGeneration;
        }
    };

    const auto hydrateMediumCompletion = [&](IblPublication& ibl) {
        if (ibl.mediumShared && !ibl.mediumCompletion.valid()) {
            auto mediumIter = std::find_if(mediumPublications_.begin(), mediumPublications_.end(),
                [&](const MediumPublication& candidate) {
                    return candidate.allocationGeneration == ibl.mediumAllocationGeneration &&
                        candidate.completion.valid();
                });
            if (mediumIter != mediumPublications_.end()) {
                ibl.mediumCompletion = mediumIter->completion;
            }
        }
    };

    const auto writeParameterSlot = [&](const GPUAtmosphereParameters& unpatched,
        uint32_t cloudLightingIndex, uint32_t cloudShadowIndex) -> Result<std::shared_ptr<ParameterBufferSlot>> {
        GPUAtmosphereParameters patched = unpatched;
        if (auto patchResult = AtmosphereResourcesGPU::patchCloudParameterResources(
                device, request.environment, patched, cloudLightingIndex, cloudShadowIndex, log);
            !patchResult) {
            return makeError(patchResult.error());
        }
        std::shared_ptr<ParameterBufferSlot> slot;
        for (const auto& candidate : parameterBufferPool_) {
            if (candidate.use_count() == 1 && (frameSerial_ == 0 || candidate->preparedFrameSerial < frameSerial_)) {
                slot = candidate;
                break;
            }
        }
        if (!slot) {
            slot = std::make_shared<ParameterBufferSlot>();
            auto created = device.createBuffer(BufferDesc{
                .size = sizeof(GPUAtmosphereParameters),
                .structureStride = 16,
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
                .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
            }).transform([&](auto value) { slot->buffer = std::move(value); });
            if (!created) { return makeError(created.error()); }
            if (parameterBufferPool_.size() < kParameterRingMaxSlots) {
                parameterBufferPool_.push_back(slot);
            }
        }
        void* mapped = slot->buffer->map();
        if (mapped == nullptr) { return makeError(Error::Failure); }
        std::memcpy(mapped, &patched, sizeof(patched));
        slot->buffer->flush({0, sizeof(patched)});
        slot->buffer->unmap();
        slot->unpatchedParameters = unpatched;
        slot->patchedParameters = patched;
        slot->cloudLightingIndex = cloudLightingIndex;
        slot->cloudShadowIndex = cloudShadowIndex;
        slot->preparedFrameSerial = frameSerial_;
        return slot;
    };

    const auto acquireCloudShadowHandle = [&](bool allowRecycle) -> Result<AtmosphereResourcesGPU::SharedCloudShadowHandle> {
        if (allowRecycle) {
            for (auto it = cloudShadowBackingPool_.begin(); it != cloudShadowBackingPool_.end(); ++it) {
                if (it->handle.valid() && it->handle.owner.use_count() == 1 &&
                    (!it->completion.valid() || it->completion.isComplete()) &&
                    (frameSerial_ == 0 || it->retiredFrame < frameSerial_)) {
                    auto recycled = std::move(it->handle);
                    cloudShadowBackingPool_.erase(it);
                    return recycled;
                }
            }
        }
        return AtmosphereResourcesGPU::createCloudShadow(device, log);
    };

    const auto acquireIblBacking = [&](bool allowRecycle,
        const AtmosphereResourcesGPU::SharedMediumHandle& mediumHandle,
        const AtmosphereResourcesGPU* pendingMediumAtmosphere,
        const GPUAtmosphereParameters* expectedMediumParams,
        const AtmosphereResourcesGPU::SharedCloudLightingHandle& cloudLightingHandle,
        const AtmosphereResourcesGPU::SharedCloudShadowHandle& cloudShadowHandle,
        bool needAerial) -> Result<std::shared_ptr<IblBacking>> {
        if (allowRecycle && mediumHandle.valid()) {
            for (auto it = iblBackingPool_.begin(); it != iblBackingPool_.end(); ++it) {
                if (it->backing && it->backing.use_count() == 1 &&
                    (!it->completion.valid() || it->completion.isComplete()) &&
                    (frameSerial_ == 0 || it->retiredFrame < frameSerial_)) {
                    auto recycled = std::move(it->backing);
                    iblBackingPool_.erase(it);
                    recycled->atmosphere.resetForReuse();
                    recycled->atmosphere.setSharedMedium(mediumHandle);
                    recycled->atmosphere.setSharedCloudLighting(cloudLightingHandle);
                    recycled->atmosphere.setSharedCloudShadow(cloudShadowHandle);
                    if (needAerial && !recycled->atmosphere.hasAerialBuffer()) {
                        if (auto r = recycled->atmosphere.ensureAerialBuffer(log); !r) { return makeError(r.error()); }
                    }
                    recycled->hasAerial = needAerial && recycled->atmosphere.hasAerialBuffer();
                    return recycled;
                }
            }
        }
        auto backing = std::make_shared<IblBacking>();
        AtmosphereResourcesGPU::InitDesc initDesc{
            .sharedMediumPublication = pendingMediumAtmosphere,
            .expectedMediumParameters = expectedMediumParams,
            .sharedMedium = mediumHandle,
            .sharedCloudLighting = cloudLightingHandle,
            .sharedCloudShadow = cloudShadowHandle,
            .preparedKernels = atmosphereKernels_,
            .allocateCloudNeuralEnvLut = false,
            .allocateAerialBuffer = needAerial,
            .allocateParameterBuffer = false,
        };
        if (auto r = backing->atmosphere.initialize(device, initDesc, log); !r) { return makeError(r.error()); }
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
        if (auto r = allocate(backing->sphericalHarmonicsBuffer, coefficientBytes); !r) { return makeError(r.error()); }
        if (auto r = allocate(backing->prefilteredSpecularBuffer, kEnvironmentSpecularBytes); !r) { return makeError(r.error()); }
        if (auto r = backing->filteredSpecular.initialize(device, log); !r) { return makeError(r.error()); }
        if (auto r = allocate(backing->partials, partialBytes); !r) { return makeError(r.error()); }
        if (auto r = backing->pdf.initialize(device, width, height, "Physical atmosphere PDF", log); !r) { return makeError(r.error()); }
        backing->hasAerial = needAerial;
        return backing;
    };

    const auto offerCloudShadowBackingToPool = [this](RenderSubsystemHost* hostPtr,
        const AtmosphereResourcesGPU::SharedCloudShadowHandle& handle,
        const GPUCompletionPoint& completion) {
        if (!handle.valid()) { return; }
        if (cloudShadowBackingPool_.size() >= kBackingPoolCapacity) {
            if (hostPtr != nullptr) { hostPtr->retire(cloudShadowBackingPool_.front().handle.owner); }
            cloudShadowBackingPool_.erase(cloudShadowBackingPool_.begin());
        }
        cloudShadowBackingPool_.push_back(PooledCloudShadowBacking{
            .handle = handle,
            .completion = completion,
            .retiredFrame = frameSerial_,
        });
    };

    const auto offerIblBackingToPool = [this](RenderSubsystemHost* hostPtr,
        const std::shared_ptr<IblBacking>& backing,
        const GPUCompletionPoint& completion) {
        if (!backing) { return; }
        if (iblBackingPool_.size() >= kBackingPoolCapacity) {
            if (hostPtr != nullptr) { hostPtr->retire(iblBackingPool_.front().backing); }
            iblBackingPool_.erase(iblBackingPool_.begin());
        }
        iblBackingPool_.push_back(PooledIblBacking{
            .backing = backing,
            .completion = completion,
            .retiredFrame = frameSerial_,
        });
    };

    const auto populateSetFromBundle = [&](const std::shared_ptr<ResolvedPhysicalBundle>& bundle,
        bool sameFrameRepeat, bool cacheHit) {
        const auto& ibl = *bundle->ibl;
        const auto& shadow = *bundle->cloudShadow;
        const auto& backing = *ibl.backing;
        const auto& paramSlot = *bundle->parameters;
        const auto& cl = bundle->cloudLighting;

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
        resolved.radianceView = backing.atmosphere.radianceView();
        resolved.pdfView = backing.pdf.view();
        resolved.sphericalHarmonicsBuffer = backing.sphericalHarmonicsBuffer.get();
        resolved.prefilteredSpecularBuffer = backing.prefilteredSpecularBuffer.get();
        resolved.prefilteredSpecularView = backing.filteredSpecular.view.get();
        resolved.prefilteredSpecularSampler = resolved.prefilteredSpecularView ? &backing.filteredSpecular.sampler : nullptr;
        resolved.atmosphereParametersBuffer = paramSlot.buffer.get();
        resolved.transmittanceView = backing.atmosphere.transmittanceView();
        resolved.multiScatteringView = backing.atmosphere.multiScatteringView();
        resolved.skyView = backing.atmosphere.skyView();
        resolved.aerialPerspectiveBuffer = backing.atmosphere.aerialBuffer();
        resolved.aerialPerspectiveVolumeView = backing.atmosphere.aerialVolumeView();
        resolved.cloudShadowView = shadow.handle.view;
        resolved.cloudNeuralEnvLutView = (cl && cl->handle.hasNeuralEnvLut)
            ? cl->handle.cloudNeuralEnvLutView : backing.atmosphere.cloudNeuralEnvLutView();
        resolved.cloudNeuralProfile = atmosphereCloudNeuralProfile(paramSlot.patchedParameters);
        if (request.needCelestial && set->celestial.buffer != nullptr) {
            resolved.celestialLightsBuffer = set->celestial.buffer.get();
            resolved.celestialResourceRevision = set->celestial.revision;
        }
        resolved.width = AtmosphereResourcesGPU::kRadianceWidth;
        resolved.height = AtmosphereResourcesGPU::kRadianceHeight;
        resolved.resourceRevision = bundle->combinedRevision;
        resolved.mapAvailable = true;
        resolved.retainedResources = bundle;

        set->logicalId = makeLogicalResourceId("render.environment", "physical", request.viewId, 0);
        set->version = ResourceVersionId{
            .logicalId = set->logicalId,
            .version = bundle->combinedAllocationGeneration,
            .contentRevision = bundle->combinedRevision,
            .allocationGeneration = bundle->combinedAllocationGeneration,
        };
        set->contentKey = contentKey;
        set->mediumKey = mediumKey;
        set->cacheHit = cacheHit;
        set->mediumShared = ibl.mediumShared;
        set->producedThisFrame = bundle->producedThisFrame;
        set->parametersNeedsHostBarrier = bundle->parametersNeedsHostBarrier;
        set->lighting = std::move(resolved);
        set->atmosphereParameters = &paramSlot.patchedParameters;
        set->sunDirectionRadius = paramSlot.patchedParameters.sunDirectionRadius;
        const GPUCompletionPoint iblCompletion = ibl.committed ? ibl.completion : GPUCompletionPoint{};
        const GPUCompletionPoint shadowCompletion = shadow.committed ? shadow.completion : GPUCompletionPoint{};
        const GPUCompletionPoint clCompletion = (cl && cl->committed) ? cl->completion : GPUCompletionPoint{};
        set->producerCompletion = (shadow.allocationGeneration > ibl.allocationGeneration && shadowCompletion.valid())
            ? shadowCompletion
            : (iblCompletion.valid() ? iblCompletion : shadowCompletion);
        set->producerDedupKey = bundle->producedThisFrame ? bundle->producerDedupKey : 0;

        const auto mediumHandle = backing.atmosphere.sharedMediumHandle(&ibl.parameters);
        const GPUCompletionPoint mediumCompletion = ibl.mediumCompletion.valid()
            ? ibl.mediumCompletion : iblCompletion;
        const bool mediumWrittenHere = bundle->mediumProducedThisFrame && !sameFrameRepeat;
        const bool iblWrittenHere = bundle->iblProducedThisFrame && !sameFrameRepeat;
        const bool shadowWrittenHere = bundle->cloudShadowProducedThisFrame && !sameFrameRepeat;
        const bool clWrittenHere = bundle->cloudLightingProducedThisFrame && !sameFrameRepeat;

        set->publications.push_back(makePublishedTexture("atmosphere.transmittance", 0,
            ibl.mediumContentRevision, ibl.mediumAllocationGeneration,
            backing.atmosphere.transmittanceTexture(), backing.atmosphere.transmittanceView(),
            mediumHandle.transmittanceOwner ? mediumHandle.transmittanceOwner : std::static_pointer_cast<void>(bundle),
            mediumCompletion, mediumWrittenHere));
        set->publications.push_back(makePublishedTexture("atmosphere.multiScattering", 0,
            ibl.mediumContentRevision, ibl.mediumAllocationGeneration,
            backing.atmosphere.multiScatteringTexture(), backing.atmosphere.multiScatteringView(),
            mediumHandle.multiScatteringOwner ? mediumHandle.multiScatteringOwner : std::static_pointer_cast<void>(bundle),
            mediumCompletion, mediumWrittenHere));
        set->publications.push_back(makePublishedTexture("atmosphere.skyView", request.viewId,
            ibl.revision, ibl.allocationGeneration, backing.atmosphere.skyViewTexture(),
            backing.atmosphere.skyView(), bundle, iblCompletion, iblWrittenHere));
        set->publications.push_back(makePublishedTexture("atmosphere.radiance", request.viewId,
            ibl.revision, ibl.allocationGeneration, backing.atmosphere.radianceTexture(),
            backing.atmosphere.radianceView(), bundle, iblCompletion, iblWrittenHere));
        set->publications.push_back(makePublishedTexture("atmosphere.cloudShadow", request.viewId,
            shadow.revision, shadow.allocationGeneration, shadow.handle.texture,
            shadow.handle.view, bundle->cloudShadow, shadowCompletion, shadowWrittenHere));
        if (cl && cl->handle.hasNeuralEnvLut && cl->handle.cloudNeuralEnvLutTexture != nullptr &&
            cl->handle.cloudNeuralEnvLutView != nullptr) {
            set->publications.push_back(makePublishedTexture("atmosphere.cloudNeuralEnvLut", request.viewId,
                ibl.revision, cl->allocationGeneration, cl->handle.cloudNeuralEnvLutTexture,
                cl->handle.cloudNeuralEnvLutView, cl->handle.cloudNeuralEnvLutOwner, clCompletion, clWrittenHere));
        }
        if (backing.atmosphere.aerialBuffer() != nullptr) {
            set->publications.push_back(makePublishedBuffer("atmosphere.aerialPerspective", request.viewId,
                ibl.revision, ibl.allocationGeneration, backing.atmosphere.aerialBuffer(),
                bundle, iblCompletion, false, iblWrittenHere));
        }
        if (backing.atmosphere.aerialVolumeTexture() != nullptr && backing.atmosphere.aerialVolumeView() != nullptr) {
            set->publications.push_back(makePublishedTexture("atmosphere.aerialVolume", request.viewId,
                ibl.revision, ibl.allocationGeneration, backing.atmosphere.aerialVolumeTexture(),
                backing.atmosphere.aerialVolumeView(), bundle, iblCompletion, iblWrittenHere));
        }
        set->publications.push_back(makePublishedBuffer("atmosphere.parameters", request.viewId,
            bundle->combinedRevision, bundle->combinedAllocationGeneration, paramSlot.buffer.get(),
            bundle->parameters, {}, bundle->parametersNeedsHostBarrier, false));
        if (backing.pdf.valid() && backing.pdf.texture() != nullptr) {
            set->publications.push_back(makePublishedTexture("atmosphere.pdf", request.viewId,
                ibl.revision, ibl.allocationGeneration, backing.pdf.texture(),
                backing.pdf.view(), bundle, iblCompletion, iblWrittenHere));
        }
        set->publications.push_back(makePublishedBuffer("atmosphere.sphericalHarmonics", request.viewId,
            ibl.revision, ibl.allocationGeneration, backing.sphericalHarmonicsBuffer.get(),
            bundle, iblCompletion, false, iblWrittenHere));
        set->publications.push_back(makePublishedBuffer("atmosphere.prefilteredSpecular", request.viewId,
            ibl.revision, ibl.allocationGeneration, backing.prefilteredSpecularBuffer.get(),
            bundle, iblCompletion, false, iblWrittenHere));
        if (backing.filteredSpecular.texture != nullptr) {
            set->publications.push_back(makePublishedTexture("atmosphere.filteredSpecular", request.viewId,
                ibl.revision, ibl.allocationGeneration, backing.filteredSpecular.texture.get(),
                backing.filteredSpecular.view.get(), bundle, iblCompletion, iblWrittenHere));
        }
        if (request.needCelestial && set->celestial.buffer != nullptr) {
            set->publications.push_back(makePublishedBuffer("celestialLights", 0,
                set->celestial.revision, set->celestial.revision, set->celestial.buffer.get(),
                set->celestial.buffer, {}, set->celestialNeedsHostBarrier, false));
        }
    };

    RenderSubsystemHost* hostPtr = &host;
    std::scoped_lock lock(physicalMutex_);

    if (frameResolvedBundleSerial_ != frameSerial_) {
        frameResolvedBundles_.clear();
        frameResolvedBundleSerial_ = frameSerial_;
    }
    // Prune abandoned slicing jobs if their nonWindKey disappeared for many frames.
    std::erase_if(pendingCloudShadowJobs_, [&](const std::shared_ptr<PendingCloudShadowJob>& job) {
        if (!job || (frameSerial_ > job->lastScheduledFrame + 16)) {
            if (job) { host.retire(job); }
            return true;
        }
        return false;
    });
    std::erase_if(pendingIblJobs_, [&](const std::shared_ptr<PendingIblJob>& job) {
        if (!job || (frameSerial_ > job->lastScheduledFrame + 16)) {
            if (job) { host.retire(job); }
            return true;
        }
        return false;
    });

    auto& contentRevision = contentRevisionByKey_[contentKey];
    if (contentRevision == 0) { contentRevision = ++nextContentRevision_; }
    auto& mediumContentRevision = mediumContentRevisionByKey_[mediumKey];
    if (mediumContentRevision == 0) { mediumContentRevision = ++nextMediumContentRevision_; }

    // -------------------------------------------------------------------------
    // Step 1: Same-frame exact reuse (e.g., Deferred + VolumetricCloudViewPass)
    // -------------------------------------------------------------------------
    for (const auto& bundle : frameResolvedBundles_) {
        if (!bundle || !bundle->ibl || !bundle->cloudShadow || !bundle->parameters) { continue; }
        if (bundle->ibl->cancelled || bundle->cloudShadow->cancelled) { continue; }
        if (std::memcmp(&bundle->parameters->unpatchedParameters, &parameters, sizeof(parameters)) != 0) { continue; }
        if (request.needAerialBuffer && !bundle->ibl->hasAerial) {
            if (!bundle->ibl->committed && bundle->ibl->preparedFrameSerial == frameSerial_) {
                if (auto r = bundle->ibl->backing->atmosphere.ensureAerialBuffer(log); !r) {
                    return makeError(r.error());
                }
                bundle->ibl->hasAerial = true;
                bundle->ibl->backing->hasAerial = true;
            } else {
                continue;
            }
        }
        bundle->ibl->lastUsedFrame = frameSerial_;
        bundle->cloudShadow->lastUsedFrame = frameSerial_;
        ++physicalCacheHitCount_;
        populateSetFromBundle(bundle, true, true);
        return std::shared_ptr<const EnvironmentResourceSet>(std::move(set));
    }

    // -------------------------------------------------------------------------
    // Step 2: Cross-frame exact-match fast path (zero buffer writes, exact
    //         retainedResources pointer reuse for static frames / repeated).
    // -------------------------------------------------------------------------
    auto exactIblIt = std::find_if(iblPublications_.begin(), iblPublications_.end(),
        [&](const IblCacheEntry& entry) {
            return entry.ibl && entry.ibl->committed && !entry.ibl->cancelled &&
                entry.exactBundle && entry.exactBundle->cloudShadow &&
                entry.exactBundle->cloudShadow->committed && !entry.exactBundle->cloudShadow->cancelled &&
                (!request.needAerialBuffer || entry.ibl->hasAerial) &&
                std::memcmp(&entry.ibl->parameters, &parameters, sizeof(parameters)) == 0 &&
                std::memcmp(&entry.exactBundle->cloudShadow->parameters, &parameters, sizeof(parameters)) == 0;
        });
    if (exactIblIt != iblPublications_.end()) {
        IblCacheEntry entry = std::move(*exactIblIt);
        iblPublications_.erase(exactIblIt);
        iblPublications_.push_back(entry);
        entry.ibl->lastUsedFrame = frameSerial_;
        entry.exactBundle->cloudShadow->lastUsedFrame = frameSerial_;
        if (entry.exactBundle->cloudLighting) { entry.exactBundle->cloudLighting->lastUsedFrame = frameSerial_; }
        hydrateMediumCompletion(*entry.ibl);
        // Touch LRU for matching shadow & cloud lighting entries too.
        auto shadowIt = std::find(cloudShadowPublications_.begin(), cloudShadowPublications_.end(),
            entry.exactBundle->cloudShadow);
        if (shadowIt != cloudShadowPublications_.end()) {
            auto s = std::move(*shadowIt);
            cloudShadowPublications_.erase(shadowIt);
            cloudShadowPublications_.push_back(std::move(s));
        }
        if (entry.exactBundle->cloudLighting) {
            auto clIt = std::find(cloudLightingPublications_.begin(), cloudLightingPublications_.end(),
                entry.exactBundle->cloudLighting);
            if (clIt != cloudLightingPublications_.end()) {
                auto cl = std::move(*clIt);
                cloudLightingPublications_.erase(clIt);
                cloudLightingPublications_.push_back(std::move(cl));
            }
        }
        ++physicalCacheHitCount_;
        auto exactBundle = entry.exactBundle;
        exactBundle->producedThisFrame = false;
        exactBundle->iblProducedThisFrame = false;
        exactBundle->cloudShadowProducedThisFrame = false;
        exactBundle->cloudLightingProducedThisFrame = false;
        exactBundle->mediumProducedThisFrame = false;
        exactBundle->parametersNeedsHostBarrier = false;
        exactBundle->wasCacheHit = true;
        frameResolvedBundles_.push_back(exactBundle);
        populateSetFromBundle(exactBundle, false, true);
        return std::shared_ptr<const EnvironmentResourceSet>(std::move(set));
    }

    // -------------------------------------------------------------------------
    // Step 2b: Clear-sky observer position hysteresis (opt-in via
    //          observerHysteresisMetres > 0). On a ~6,360 km planet, moving tens
    //          of metres horizontally leaves clear-sky SkyView/IBL/Aerial LUTs
    //          visually indistinguishable while updating the live parameter slot.
    // -------------------------------------------------------------------------
    if (allowTimeSlicing && !wind.activeClouds &&
        request.observerHysteresisMetres > 0.0 && std::isfinite(request.observerHysteresisMetres)) {
        const double maxHorizontalOr3D = request.observerHysteresisMetres;
        const double maxVertical = std::min(request.observerHysteresisMetres, 25.0);
        auto clearSkyIt = std::find_if(iblPublications_.begin(), iblPublications_.end(),
            [&](const IblCacheEntry& entry) {
                if (!entry.ibl || !entry.ibl->committed || entry.ibl->cancelled ||
                    !entry.exactBundle || !entry.exactBundle->cloudShadow ||
                    !entry.exactBundle->cloudShadow->committed || entry.exactBundle->cloudShadow->cancelled) {
                    return false;
                }
                if (request.needAerialBuffer && !entry.ibl->hasAerial) { return false; }
                if (!sameClearSkyAtmosphereParameters(entry.ibl->parameters, entry.ibl->wind, parameters, wind)) {
                    return false;
                }
                const double dx = request.observerWorldMetres[0] - entry.ibl->observerWorldMetres[0];
                const double dy = request.observerWorldMetres[1] - entry.ibl->observerWorldMetres[1];
                const double dz = request.observerWorldMetres[2] - entry.ibl->observerWorldMetres[2];
                return std::abs(dy) < maxVertical &&
                    (dx * dx + dy * dy + dz * dz) < (maxHorizontalOr3D * maxHorizontalOr3D);
            });
        if (clearSkyIt != iblPublications_.end()) {
            IblCacheEntry entry = std::move(*clearSkyIt);
            iblPublications_.erase(clearSkyIt);
            iblPublications_.push_back(entry);
            auto committedIbl = entry.ibl;
            auto committedShadow = entry.exactBundle->cloudShadow;
            committedIbl->lastUsedFrame = frameSerial_;
            committedShadow->lastUsedFrame = frameSerial_;
            hydrateMediumCompletion(*committedIbl);
            auto shadowIt = std::find(cloudShadowPublications_.begin(), cloudShadowPublications_.end(), committedShadow);
            if (shadowIt != cloudShadowPublications_.end()) {
                auto s = std::move(*shadowIt);
                cloudShadowPublications_.erase(shadowIt);
                cloudShadowPublications_.push_back(std::move(s));
            }
            auto slotResult = writeParameterSlot(parameters, UINT32_MAX, committedShadow->handle.shaderIndex);
            if (!slotResult) { return makeError(slotResult.error()); }
            auto bundle = std::make_shared<ResolvedPhysicalBundle>();
            bundle->ibl = committedIbl;
            bundle->cloudShadow = committedShadow;
            bundle->parameters = std::move(*slotResult);
            computeCombinedVersion(*committedIbl, *committedShadow,
                bundle->combinedRevision, bundle->combinedAllocationGeneration);
            bundle->producedThisFrame = false;
            bundle->iblProducedThisFrame = false;
            bundle->cloudShadowProducedThisFrame = false;
            bundle->cloudLightingProducedThisFrame = false;
            bundle->mediumProducedThisFrame = false;
            bundle->parametersNeedsHostBarrier = true;
            bundle->wasCacheHit = true;
            frameResolvedBundles_.push_back(bundle);
            ++physicalCacheHitCount_;
            populateSetFromBundle(bundle, false, true);
            return std::shared_ptr<const EnvironmentResourceSet>(std::move(set));
        }
    }

    // Helper lambdas for committing superseded wind publications.
    const auto commitCloudShadow = [this, offerCloudShadowBackingToPool](RenderSubsystemHost* hostCallbackPtr,
        const std::shared_ptr<CloudShadowPublication>& shadowPub,
        const GPUCompletionPoint& acceptedCompletion) {
        std::erase(pendingCloudShadowPublications_, shadowPub);
        if (shadowPub->cancelled) { return; }
        shadowPub->committed = true;
        shadowPub->completion = acceptedCompletion;
        auto sameNonWind = std::find_if(cloudShadowPublications_.begin(), cloudShadowPublications_.end(),
            [&](const auto& candidate) {
                return candidate == shadowPub ||
                    (candidate->committed && !candidate->cancelled &&
                        sameNonWindAtmosphereParameters(candidate->parameters, candidate->wind,
                            shadowPub->parameters, shadowPub->wind));
            });
        if (sameNonWind != cloudShadowPublications_.end()) {
            if (*sameNonWind != shadowPub) {
                if (shadowPub->wind.activeClouds) {
                    offerCloudShadowBackingToPool(hostCallbackPtr, (*sameNonWind)->handle, (*sameNonWind)->completion);
                }
                hostCallbackPtr->retire(*sameNonWind);
            }
            cloudShadowPublications_.erase(sameNonWind);
        } else if (cloudShadowPublications_.size() >= kPhysicalCacheCapacity) {
            hostCallbackPtr->retire(cloudShadowPublications_.front());
            cloudShadowPublications_.erase(cloudShadowPublications_.begin());
        }
        cloudShadowPublications_.push_back(shadowPub);
    };

    const auto commitIbl = [this, offerIblBackingToPool](RenderSubsystemHost* hostCallbackPtr,
        const std::shared_ptr<IblPublication>& iblPub,
        const std::shared_ptr<ResolvedPhysicalBundle>& exactBundle,
        const GPUCompletionPoint& acceptedCompletion) {
        std::erase(pendingIblPublications_, iblPub);
        if (iblPub->cancelled) { return; }
        iblPub->committed = true;
        iblPub->completion = acceptedCompletion;
        auto sameNonWind = std::find_if(iblPublications_.begin(), iblPublications_.end(),
            [&](const IblCacheEntry& candidate) {
                return candidate.ibl == iblPub ||
                    (candidate.ibl && candidate.ibl->committed && !candidate.ibl->cancelled &&
                        sameNonWindAtmosphereParameters(candidate.ibl->parameters, candidate.ibl->wind,
                            iblPub->parameters, iblPub->wind));
            });
        if (sameNonWind != iblPublications_.end()) {
            if (sameNonWind->ibl != iblPub) {
                if (iblPub->wind.activeClouds) {
                    offerIblBackingToPool(hostCallbackPtr, sameNonWind->ibl->backing, sameNonWind->ibl->completion);
                }
                hostCallbackPtr->retire(sameNonWind->exactBundle);
                hostCallbackPtr->retire(sameNonWind->ibl);
            }
            iblPublications_.erase(sameNonWind);
        } else if (iblPublications_.size() >= kPhysicalCacheCapacity) {
            hostCallbackPtr->retire(iblPublications_.front().exactBundle);
            hostCallbackPtr->retire(iblPublications_.front().ibl);
            iblPublications_.erase(iblPublications_.begin());
        }
        iblPublications_.push_back(IblCacheEntry{.ibl = iblPub, .exactBundle = exactBundle});
    };

    // -------------------------------------------------------------------------
    // Step 3: Non-wind match -> Tier 1 (0 GPU), Tier 2 (CloudShadow 4-phase or
    //         sync), Tier 3 (IBL 5-phase), or fallthrough to full sync rebuild.
    // -------------------------------------------------------------------------
    if (wind.activeClouds) {
        auto iblIt = std::find_if(iblPublications_.begin(), iblPublications_.end(),
            [&](const IblCacheEntry& entry) {
                return entry.ibl && entry.ibl->committed && !entry.ibl->cancelled &&
                    (!request.needAerialBuffer || entry.ibl->hasAerial) &&
                    sameNonWindAtmosphereParameters(entry.ibl->parameters, entry.ibl->wind, parameters, wind);
            });
        auto shadowIt = std::find_if(cloudShadowPublications_.begin(), cloudShadowPublications_.end(),
            [&](const std::shared_ptr<CloudShadowPublication>& candidate) {
                return candidate && candidate->committed && !candidate->cancelled &&
                    sameNonWindAtmosphereParameters(candidate->parameters, candidate->wind, parameters, wind);
            });
        auto clIt = std::find_if(cloudLightingPublications_.begin(), cloudLightingPublications_.end(),
            [&](const std::shared_ptr<CloudLightingPublication>& candidate) {
                return candidate && candidate->committed && !candidate->cancelled &&
                    sameNonWindAtmosphereParameters(candidate->parameters, candidate->wind, parameters, wind);
            });

        if (iblIt != iblPublications_.end() && shadowIt != cloudShadowPublications_.end() &&
            clIt != cloudLightingPublications_.end()) {
            IblCacheEntry iblEntry = std::move(*iblIt);
            iblPublications_.erase(iblIt);
            iblPublications_.push_back(iblEntry);
            auto committedIbl = iblEntry.ibl;

            auto committedShadow = std::move(*shadowIt);
            cloudShadowPublications_.erase(shadowIt);
            cloudShadowPublications_.push_back(committedShadow);

            auto committedCl = std::move(*clIt);
            cloudLightingPublications_.erase(clIt);
            cloudLightingPublications_.push_back(committedCl);

            committedIbl->lastUsedFrame = frameSerial_;
            committedShadow->lastUsedFrame = frameSerial_;
            committedCl->lastUsedFrame = frameSerial_;
            hydrateMediumCompletion(*committedIbl);

            const auto shadowEval = evaluateWindDrift(committedShadow->wind, wind);
            const auto iblEval = evaluateWindDrift(committedIbl->wind, wind);
            const bool shadowWithin = !shadowEval.discontinuity &&
                (wind.voxelCloud ? (shadowEval.driftMetres == 0.0) : (shadowEval.driftMetres < shadowThresholdMetres));
            const bool iblWithin = !iblEval.discontinuity && (iblEval.driftMetres < iblThresholdMetres);
            const bool smoothWindEligible = allowTimeSlicing && !wind.voxelCloud &&
                !shadowEval.discontinuity && !iblEval.discontinuity &&
                shadowEval.driftMetres < kSmoothWindMaxJumpMetres &&
                iblEval.driftMetres < kSmoothWindMaxJumpMetres;

            auto shadowJobIt = std::find_if(pendingCloudShadowJobs_.begin(), pendingCloudShadowJobs_.end(),
                [&](const auto& job) { return job && job->nonWindKey == nonWindKey; });
            auto iblJobIt = std::find_if(pendingIblJobs_.begin(), pendingIblJobs_.end(),
                [&](const auto& job) { return job && job->nonWindKey == nonWindKey; });

            // Abort stale/invalidated slicing jobs if wind jumped, rewound, or switched to sync resolveRadiance.
            if (!smoothWindEligible) {
                if (shadowJobIt != pendingCloudShadowJobs_.end()) {
                    host.retire(*shadowJobIt);
                    pendingCloudShadowJobs_.erase(shadowJobIt);
                    shadowJobIt = pendingCloudShadowJobs_.end();
                }
                if (iblJobIt != pendingIblJobs_.end()) {
                    host.retire(*iblJobIt);
                    pendingIblJobs_.erase(iblJobIt);
                    iblJobIt = pendingIblJobs_.end();
                }
            } else {
                if (shadowJobIt != pendingCloudShadowJobs_.end() &&
                    (*shadowJobIt)->phaseInFlight && (*shadowJobIt)->lastScheduledFrame != frameSerial_) {
                    host.retire(*shadowJobIt);
                    pendingCloudShadowJobs_.erase(shadowJobIt);
                    shadowJobIt = pendingCloudShadowJobs_.end();
                }
                if (iblJobIt != pendingIblJobs_.end() &&
                    (*iblJobIt)->phaseInFlight && (*iblJobIt)->lastScheduledFrame != frameSerial_) {
                    host.retire(*iblJobIt);
                    pendingIblJobs_.erase(iblJobIt);
                    iblJobIt = pendingIblJobs_.end();
                }
            }

            // Helper to build a live Tier 1 bundle serving committed (or newly promoted) IBL + CloudShadow.
            const auto makeServedBundle = [&](
                const std::shared_ptr<IblPublication>& servedIbl,
                const std::shared_ptr<CloudShadowPublication>& servedShadow,
                bool producedThisFrame,
                bool iblProduced,
                bool shadowProduced,
                uint64_t dedupKey,
                bool wasCacheHit) -> Result<std::shared_ptr<ResolvedPhysicalBundle>> {
                auto slotResult = writeParameterSlot(parameters,
                    committedCl->handle.cloudLightingShaderIndex, servedShadow->handle.shaderIndex);
                if (!slotResult) { return makeError(slotResult.error()); }
                auto bundle = std::make_shared<ResolvedPhysicalBundle>();
                bundle->ibl = servedIbl;
                bundle->cloudShadow = servedShadow;
                bundle->cloudLighting = committedCl;
                bundle->parameters = std::move(*slotResult);
                computeCombinedVersion(*servedIbl, *servedShadow,
                    bundle->combinedRevision, bundle->combinedAllocationGeneration);
                bundle->producerDedupKey = dedupKey;
                bundle->producedThisFrame = producedThisFrame;
                bundle->iblProducedThisFrame = iblProduced;
                bundle->cloudShadowProducedThisFrame = shadowProduced;
                bundle->parametersNeedsHostBarrier = true;
                bundle->wasCacheHit = wasCacheHit;
                return bundle;
            };

            const auto scheduleCloudShadowSlice = [&](const std::shared_ptr<PendingCloudShadowJob>& job)
                -> Result<std::shared_ptr<const EnvironmentResourceSet>> {
                const uint32_t phase = job->nextPhase;
                const bool finalPhase = (phase + 1u == kCloudShadowSlicePhases);
                const uint32_t rowsPerPhase = AtmosphereResourcesGPU::kCloudShadowSize / kCloudShadowSlicePhases;
                const uint32_t rowOffset = phase * rowsPerPhase;
                const uint64_t dedupKey = makeDedupKey(nonWindKey ^ (uint64_t(phase + 1u) << 56));
                job->phaseInFlight = true;
                job->lastScheduledFrame = frameSerial_;
                job->activePhaseDedupKey = dedupKey;

                auto bundleResult = makeServedBundle(
                    committedIbl,
                    finalPhase ? job->target : committedShadow,
                    finalPhase,
                    false,
                    finalPhase,
                    finalPhase ? dedupKey : 0ull,
                    !finalPhase);
                if (!bundleResult) { return makeError(bundleResult.error()); }
                auto bundle = std::move(*bundleResult);
                frameResolvedBundles_.push_back(bundle);
                populateSetFromBundle(bundle, false, !finalPhase);
                if (!finalPhase) {
                    ++physicalCacheHitCount_;
                    ++windParameterHitCount_;
                }

                RenderGraphProviderProducerWork work;
                work.debugName = finalPhase ? "EnvironmentProvider.CloudShadow" : "EnvironmentProvider.CloudShadowSlice";
                work.providerId = kSubsystemId;
                work.dedupKey = dedupKey;
                work.preferredQueue = QueueType::Graphics;
                if (finalPhase) {
                    for (const auto& pub : set->publications) {
                        if (pub.writtenByProducer) {
                            work.producedResources.push_back(pub.logicalId);
                            work.publications.push_back(pub);
                        }
                    }
                }
                const GPUCompletionPoint waitComp = phase == 0u ? committedIbl->mediumCompletion : job->lastPhaseCompletion;
                if (waitComp.valid() && waitComp.isSubmitted() && !waitComp.isCancelled()) {
                    work.waitCompletions.push_back(waitComp);
                }
                const auto kernelsCopy = atmosphereKernels_;
                work.record = [this, job, kernelsCopy, phase, rowOffset, rowsPerPhase, finalPhase](
                    CommandBuffer& commands, std::string& recordLog) -> Result<> {
                    if (auto r = commands.retainResource(job->target); !r) { return r; }
                    if (auto r = commands.retainResource(job->frozenParams); !r) { return r; }
                    if (auto* frame = RenderFrameContext::from(commands)) {
                        frame->retain(job->target);
                        frame->retain(job->frozenParams);
                    }
                    if (phase == 0u) { commands.hostWriteBarrier(); }
                    auto result = AtmosphereResourcesGPU::recordCloudShadow(
                        commands, *kernelsCopy, job->medium, job->target->handle,
                        *job->frozenParams->buffer, rowOffset, rowsPerPhase, phase > 0u, recordLog);
                    if (!result) { return result; }
                    if (finalPhase) {
                        ++cloudShadowProducerCount_;
                        ++physicalProducerCount_;
                    }
                    return {};
                };
                work.onAccepted = [this, hostPtr, job, finalPhase, commitCloudShadow](
                    const GPUCompletionPoint& acceptedCompletion) {
                    std::scoped_lock acceptLock(physicalMutex_);
                    if (job->target->cancelled) { return; }
                    job->lastPhaseCompletion = acceptedCompletion;
                    job->phaseInFlight = false;
                    ++job->nextPhase;
                    if (finalPhase) {
                        commitCloudShadow(hostPtr, job->target, acceptedCompletion);
                        std::erase(pendingCloudShadowJobs_, job);
                    }
                };
                work.onCancelled = [this, hostPtr, job, bundle]() {
                    std::scoped_lock cancelLock(physicalMutex_);
                    job->target->cancelled = true;
                    job->phaseInFlight = false;
                    std::erase(pendingCloudShadowJobs_, job);
                    std::erase(frameResolvedBundles_, bundle);
                    hostPtr->retire(job->target);
                    hostPtr->retire(job->frozenParams);
                };
                outProducerWork = std::move(work);
                return std::shared_ptr<const EnvironmentResourceSet>(std::move(set));
            };

            const auto scheduleIblSlice = [&](const std::shared_ptr<PendingIblJob>& job)
                -> Result<std::shared_ptr<const EnvironmentResourceSet>> {
                const uint32_t phase = job->nextPhase;
                const bool finalPhase = (phase + 1u == kIblSlicePhases);
                const uint64_t dedupKey = makeDedupKey(nonWindKey ^ (uint64_t(phase + 16u) << 56));
                job->phaseInFlight = true;
                job->lastScheduledFrame = frameSerial_;
                job->activePhaseDedupKey = dedupKey;

                auto bundleResult = makeServedBundle(
                    finalPhase ? job->target : committedIbl,
                    committedShadow,
                    finalPhase,
                    finalPhase,
                    false,
                    finalPhase ? dedupKey : 0ull,
                    !finalPhase);
                if (!bundleResult) { return makeError(bundleResult.error()); }
                auto bundle = std::move(*bundleResult);
                frameResolvedBundles_.push_back(bundle);
                populateSetFromBundle(bundle, false, !finalPhase);
                if (!finalPhase) {
                    ++physicalCacheHitCount_;
                    ++windParameterHitCount_;
                }

                RenderGraphProviderProducerWork work;
                work.debugName = finalPhase ? "EnvironmentProvider.PhysicalIBL" : "EnvironmentProvider.IblSlice";
                work.providerId = kSubsystemId;
                work.dedupKey = dedupKey;
                work.preferredQueue = QueueType::Graphics;
                if (finalPhase) {
                    for (const auto& pub : set->publications) {
                        if (pub.writtenByProducer) {
                            work.producedResources.push_back(pub.logicalId);
                            work.publications.push_back(pub);
                        }
                    }
                }
                if (phase == 0u) {
                    for (const auto& waitComp : {committedIbl->mediumCompletion, committedCl->completion, committedShadow->completion}) {
                        if (waitComp.valid() && waitComp.isSubmitted() && !waitComp.isCancelled()) {
                            work.waitCompletions.push_back(waitComp);
                        }
                    }
                } else if (job->lastPhaseCompletion.valid() && job->lastPhaseCompletion.isSubmitted() &&
                    !job->lastPhaseCompletion.isCancelled()) {
                    work.waitCompletions.push_back(job->lastPhaseCompletion);
                }
                work.record = [this, job, phase, finalPhase](CommandBuffer& commands, std::string& recordLog) -> Result<> {
                    if (auto r = commands.retainResource(job->target); !r) { return r; }
                    if (auto r = commands.retainResource(job->shadow); !r) { return r; }
                    if (auto r = commands.retainResource(job->cloudLighting); !r) { return r; }
                    if (auto r = commands.retainResource(job->frozenParams); !r) { return r; }
                    if (auto* frame = RenderFrameContext::from(commands)) {
                        frame->retain(job->target);
                        frame->retain(job->shadow);
                        frame->retain(job->cloudLighting);
                        frame->retain(job->frozenParams);
                    }
                    auto& backing = *job->target->backing;
                    constexpr uint32_t width = AtmosphereResourcesGPU::kRadianceWidth;
                    constexpr uint32_t height = AtmosphereResourcesGPU::kRadianceHeight;
                    if (phase == 0u) {
                        AtmosphereResourcesGPU::RecordOptions recOpts{
                            .externalParametersBuffer = job->frozenParams->buffer.get(),
                            .prebuiltPatchedParameters = &job->frozenParams->patchedParameters,
                            .skipMedium = true,
                            .skipCloudLighting = true,
                            .skipCloudShadow = true,
                            .skipAerial = !job->target->hasAerial,
                            .needHostWriteBarrier = true,
                            .allowRerecord = true,
                        };
                        auto r = backing.atmosphere.record(commands, job->envCopy, job->observerCopy, recordLog, recOpts);
                        if (!r) { return r; }
                        r = pdfCompute_.buildEnvironment(commands, *backing.atmosphere.radianceView(), backing.pdf);
                        if (!r) { recordLog = "Physical atmosphere PDF precompute failed"; return r; }
                        r = gpuPrecompute_->buildSH(commands, *backing.atmosphere.radianceView(), *backing.partials,
                            *backing.sphericalHarmonicsBuffer, *backing.prefilteredSpecularBuffer, width, height, false);
                        if (!r) { recordLog = "Physical atmosphere SH precompute failed"; return r; }
                        BufferBarrierDesc shBarrier{
                            .buffer = backing.sphericalHarmonicsBuffer.get(),
                            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                        };
                        return commands.synchronize({.buffers = {&shBarrier, 1}});
                    }
                    const uint32_t startLayer = (phase - 1u) * 2u;
                    auto r = gpuPrecompute_->buildSpecular(commands, *backing.atmosphere.radianceView(), *backing.partials,
                        *backing.sphericalHarmonicsBuffer, *backing.prefilteredSpecularBuffer,
                        width, height, false, startLayer, 2u);
                    if (!r) { recordLog = "Physical atmosphere GGX precompute slice failed"; return r; }
                    if (finalPhase) {
                        r = backing.filteredSpecular.copyFrom(commands, *backing.prefilteredSpecularBuffer);
                        if (!r) { recordLog = "Physical environment filterable specular copy failed"; return r; }
                        BufferBarrierDesc specBarrier{
                            .buffer = backing.prefilteredSpecularBuffer.get(),
                            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                        };
                        r = commands.synchronize({.buffers = {&specBarrier, 1}});
                        if (!r) { return r; }
                        ++iblProducerCount_;
                        ++physicalProducerCount_;
                    }
                    return {};
                };
                work.onAccepted = [this, hostPtr, job, finalPhase, commitIbl](
                    const GPUCompletionPoint& acceptedCompletion) {
                    std::scoped_lock acceptLock(physicalMutex_);
                    if (job->target->cancelled) { return; }
                    job->lastPhaseCompletion = acceptedCompletion;
                    job->phaseInFlight = false;
                    ++job->nextPhase;
                    if (finalPhase) {
                        commitIbl(hostPtr, job->target, nullptr, acceptedCompletion);
                        std::erase(pendingIblJobs_, job);
                    }
                };
                work.onCancelled = [this, hostPtr, job, bundle]() {
                    std::scoped_lock cancelLock(physicalMutex_);
                    job->target->cancelled = true;
                    job->phaseInFlight = false;
                    std::erase(pendingIblJobs_, job);
                    std::erase(frameResolvedBundles_, bundle);
                    hostPtr->retire(job->target);
                    hostPtr->retire(job->frozenParams);
                };
                outProducerWork = std::move(work);
                return std::shared_ptr<const EnvironmentResourceSet>(std::move(set));
            };

            // 3A: Continue an active 4-phase CloudShadow slice job.
            if (shadowJobIt != pendingCloudShadowJobs_.end()) {
                return scheduleCloudShadowSlice(*shadowJobIt);
            }
            // 3B: Continue an active 5-phase IBL slice job.
            if (iblJobIt != pendingIblJobs_.end()) {
                return scheduleIblSlice(*iblJobIt);
            }
            // 3C: Tier 1 — both CloudShadow and IBL within hysteresis! ZERO GPU work!
            if (shadowWithin && iblWithin) {
                auto bundleResult = makeServedBundle(committedIbl, committedShadow, false, false, false, 0ull, true);
                if (!bundleResult) { return makeError(bundleResult.error()); }
                auto bundle = std::move(*bundleResult);
                frameResolvedBundles_.push_back(bundle);
                ++physicalCacheHitCount_;
                ++windParameterHitCount_;
                populateSetFromBundle(bundle, false, true);
                return std::shared_ptr<const EnvironmentResourceSet>(std::move(set));
            }
            // 3D: Smooth-wind 4-phase CloudShadow start (prioritized before IBL so SkyView reads fresh shadow).
            if (!shadowWithin && smoothWindEligible) {
                if (!atmosphereKernels_) {
                    auto prepared = AtmosphereResourcesGPU::prepareKernels(device, log);
                    if (!prepared) { return makeError(prepared.error()); }
                    atmosphereKernels_ = std::move(*prepared);
                }
                auto handleResult = acquireCloudShadowHandle(true);
                if (!handleResult) { return makeError(handleResult.error()); }
                auto target = std::make_shared<CloudShadowPublication>();
                target->handle = std::move(*handleResult);
                target->parameters = parameters;
                target->wind = wind;
                target->revision = contentRevision;
                target->contentKey = contentKey;
                target->nonWindKey = nonWindKey;
                target->allocationGeneration = ++nextPhysicalAllocationGeneration_;
                target->preparedFrameSerial = frameSerial_;
                target->lastUsedFrame = frameSerial_;
                auto frozenResult = writeParameterSlot(parameters,
                    committedCl->handle.cloudLightingShaderIndex, target->handle.shaderIndex);
                if (!frozenResult) { return makeError(frozenResult.error()); }
                auto job = std::make_shared<PendingCloudShadowJob>();
                job->nonWindKey = nonWindKey;
                job->target = std::move(target);
                job->frozenParams = std::move(*frozenResult);
                job->medium = committedIbl->backing->atmosphere.sharedMediumHandle(&committedIbl->parameters);
                job->cloudLighting = committedCl;
                pendingCloudShadowJobs_.push_back(job);
                return scheduleCloudShadowSlice(job);
            }
            // 3E: Smooth-wind 5-phase IBL start (CloudShadow is already fresh!).
            if (shadowWithin && !iblWithin && smoothWindEligible) {
                if (!atmosphereKernels_) {
                    auto prepared = AtmosphereResourcesGPU::prepareKernels(device, log);
                    if (!prepared) { return makeError(prepared.error()); }
                    atmosphereKernels_ = std::move(*prepared);
                }
                const auto mediumHandle = committedIbl->backing->atmosphere.sharedMediumHandle(&committedIbl->parameters);
                const bool targetAerial = request.needAerialBuffer || committedIbl->hasAerial;
                auto backingResult = acquireIblBacking(true, mediumHandle, nullptr, nullptr,
                    committedCl->handle, committedShadow->handle, targetAerial);
                if (!backingResult) { return makeError(backingResult.error()); }
                auto target = std::make_shared<IblPublication>();
                target->backing = std::move(*backingResult);
                target->parameters = parameters;
                target->wind = wind;
                target->revision = contentRevision;
                target->contentKey = contentKey;
                target->nonWindKey = nonWindKey;
                target->mediumKey = mediumKey;
                target->mediumContentRevision = committedIbl->mediumContentRevision;
                target->allocationGeneration = ++nextPhysicalAllocationGeneration_;
                target->mediumAllocationGeneration = committedIbl->mediumAllocationGeneration;
                target->mediumCompletion = committedIbl->mediumCompletion;
                target->mediumShared = true;
                target->hasAerial = targetAerial;
                target->preparedFrameSerial = frameSerial_;
                target->lastUsedFrame = frameSerial_;
                auto frozenResult = writeParameterSlot(parameters,
                    committedCl->handle.cloudLightingShaderIndex, committedShadow->handle.shaderIndex);
                if (!frozenResult) { return makeError(frozenResult.error()); }
                auto job = std::make_shared<PendingIblJob>();
                job->nonWindKey = nonWindKey;
                job->target = std::move(target);
                job->shadow = committedShadow;
                job->cloudLighting = committedCl;
                job->frozenParams = std::move(*frozenResult);
                job->medium = mediumHandle;
                job->envCopy = request.environment;
                job->observerCopy = request.observerWorldMetres;
                pendingIblJobs_.push_back(job);
                return scheduleIblSlice(job);
            }
            // 3F: Synchronous CloudShadow-only rebuild (e.g. voxel cloud move or sync resolveRadiance within IBL threshold).
            if (!shadowWithin && iblWithin) {
                if (!atmosphereKernels_) {
                    auto prepared = AtmosphereResourcesGPU::prepareKernels(device, log);
                    if (!prepared) { return makeError(prepared.error()); }
                    atmosphereKernels_ = std::move(*prepared);
                }
                auto handleResult = acquireCloudShadowHandle(true);
                if (!handleResult) { return makeError(handleResult.error()); }
                auto newShadow = std::make_shared<CloudShadowPublication>();
                newShadow->handle = std::move(*handleResult);
                newShadow->parameters = parameters;
                newShadow->wind = wind;
                newShadow->revision = contentRevision;
                newShadow->contentKey = contentKey;
                newShadow->nonWindKey = nonWindKey;
                newShadow->allocationGeneration = ++nextPhysicalAllocationGeneration_;
                newShadow->preparedFrameSerial = frameSerial_;
                newShadow->lastUsedFrame = frameSerial_;
                newShadow->producerDedupKey = makeDedupKey(contentKey ^ 0x5A5A5A5Aull);
                pendingCloudShadowPublications_.push_back(newShadow);

                auto bundleResult = makeServedBundle(committedIbl, newShadow, true, false, true,
                    newShadow->producerDedupKey, false);
                if (!bundleResult) {
                    std::erase(pendingCloudShadowPublications_, newShadow);
                    return makeError(bundleResult.error());
                }
                auto bundle = std::move(*bundleResult);
                frameResolvedBundles_.push_back(bundle);
                populateSetFromBundle(bundle, false, false);

                RenderGraphProviderProducerWork work;
                work.debugName = "EnvironmentProvider.CloudShadow";
                work.providerId = kSubsystemId;
                work.dedupKey = newShadow->producerDedupKey;
                work.preferredQueue = QueueType::Graphics;
                for (const auto& pub : set->publications) {
                    if (pub.writtenByProducer) {
                        work.producedResources.push_back(pub.logicalId);
                        work.publications.push_back(pub);
                    }
                }
                if (committedIbl->mediumCompletion.valid() && committedIbl->mediumCompletion.isSubmitted() &&
                    !committedIbl->mediumCompletion.isCancelled()) {
                    work.waitCompletions.push_back(committedIbl->mediumCompletion);
                }
                const auto kernelsCopy = atmosphereKernels_;
                const auto mediumHandle = committedIbl->backing->atmosphere.sharedMediumHandle(&committedIbl->parameters);
                work.record = [this, bundle, kernelsCopy, mediumHandle](
                    CommandBuffer& commands, std::string& recordLog) -> Result<> {
                    if (auto r = commands.retainResource(bundle); !r) { return r; }
                    if (auto* frame = RenderFrameContext::from(commands)) { frame->retain(bundle); }
                    commands.hostWriteBarrier();
                    auto r = AtmosphereResourcesGPU::recordCloudShadow(
                        commands, *kernelsCopy, mediumHandle, bundle->cloudShadow->handle,
                        *bundle->parameters->buffer, 0u, 0u, false, recordLog);
                    if (!r) { return r; }
                    ++cloudShadowProducerCount_;
                    ++physicalProducerCount_;
                    return {};
                };
                work.onAccepted = [this, hostPtr, newShadow, commitCloudShadow](
                    const GPUCompletionPoint& acceptedCompletion) {
                    std::scoped_lock acceptLock(physicalMutex_);
                    commitCloudShadow(hostPtr, newShadow, acceptedCompletion);
                };
                work.onCancelled = [this, hostPtr, newShadow, bundle]() {
                    std::scoped_lock cancelLock(physicalMutex_);
                    newShadow->cancelled = true;
                    std::erase(pendingCloudShadowPublications_, newShadow);
                    std::erase(frameResolvedBundles_, bundle);
                    hostPtr->retire(newShadow);
                };
                outProducerWork = std::move(work);
                return std::shared_ptr<const EnvironmentResourceSet>(std::move(set));
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 4: Synchronous Full Rebuild (cold start, non-wind edit, post-eviction,
    //         large wind jump >= 500 m, wind rewind/dir change, or aerial upgrade).
    // -------------------------------------------------------------------------
    if (!atmosphereKernels_) {
        auto prepared = AtmosphereResourcesGPU::prepareKernels(device, log);
        if (!prepared) { return makeError(prepared.error()); }
        atmosphereKernels_ = std::move(*prepared);
    }

    const bool hasPriorSameNonWind = wind.activeClouds &&
        std::any_of(iblPublications_.begin(), iblPublications_.end(), [&](const IblCacheEntry& entry) {
            return entry.ibl && entry.ibl->committed && !entry.ibl->cancelled &&
                sameNonWindAtmosphereParameters(entry.ibl->parameters, entry.ibl->wind, parameters, wind);
        });

    // 4a. Resolve static medium (committed or same-frame pending).
    bool mediumShared = false;
    GPUCompletionPoint mediumWaitCompletion;
    uint64_t prerequisiteMediumDedupKey = 0;
    uint64_t mediumAllocationGeneration = 0;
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
        mediumAllocationGeneration = mediumIter->allocationGeneration;
        mediumShared = true;
        auto promoted = std::move(*mediumIter);
        promoted.lastUsedFrame = frameSerial_;
        mediumPublications_.erase(mediumIter);
        mediumPublications_.push_back(std::move(promoted));
        ++mediumShareCount_;
    } else {
        auto pendingMedium = std::find_if(pendingIblPublications_.begin(), pendingIblPublications_.end(),
            [&](const std::shared_ptr<IblPublication>& candidate) {
                return candidate && !candidate->cancelled && candidate->preparedFrameSerial == frameSerial_ &&
                    !candidate->mediumShared && sameAtmosphereMedium(candidate->parameters, parameters);
            });
        if (pendingMedium != pendingIblPublications_.end()) {
            pendingMediumAtmosphere = &(*pendingMedium)->backing->atmosphere;
            expectedMediumParams = &(*pendingMedium)->parameters;
            prerequisiteMediumDedupKey = (*pendingMedium)->producerDedupKey;
            mediumAllocationGeneration = (*pendingMedium)->mediumAllocationGeneration;
            mediumShared = true;
            ++mediumShareCount_;
        } else {
            mediumAllocationGeneration = ++nextMediumAllocationGeneration_;
        }
    }

    // 4b. Resolve Tier 0b wind-invariant CloudLightingLut + CloudNeuralEnvironmentLut.
    std::shared_ptr<CloudLightingPublication> cloudLightingPub;
    bool cloudLightingShared = false;
    GPUCompletionPoint cloudLightingWaitCompletion;
    uint64_t prerequisiteClDedupKey = 0;
    if (wind.activeClouds) {
        auto clCommitted = std::find_if(cloudLightingPublications_.begin(), cloudLightingPublications_.end(),
            [&](const std::shared_ptr<CloudLightingPublication>& candidate) {
                return candidate && candidate->committed && !candidate->cancelled &&
                    sameNonWindAtmosphereParameters(candidate->parameters, candidate->wind, parameters, wind);
            });
        if (clCommitted != cloudLightingPublications_.end()) {
            cloudLightingPub = std::move(*clCommitted);
            cloudLightingPublications_.erase(clCommitted);
            cloudLightingPublications_.push_back(cloudLightingPub);
            cloudLightingPub->lastUsedFrame = frameSerial_;
            cloudLightingWaitCompletion = cloudLightingPub->completion;
            cloudLightingShared = true;
        } else {
            auto clPending = std::find_if(pendingCloudLightingPublications_.begin(), pendingCloudLightingPublications_.end(),
                [&](const std::shared_ptr<CloudLightingPublication>& candidate) {
                    return candidate && !candidate->cancelled && candidate->preparedFrameSerial == frameSerial_ &&
                        sameNonWindAtmosphereParameters(candidate->parameters, candidate->wind, parameters, wind);
                });
            if (clPending != pendingCloudLightingPublications_.end()) {
                cloudLightingPub = *clPending;
                prerequisiteClDedupKey = cloudLightingPub->producerDedupKey;
                cloudLightingShared = true;
            } else {
                auto handleResult = AtmosphereResourcesGPU::createCloudLighting(device, wind.neuralEnabled, log);
                if (!handleResult) { return makeError(handleResult.error()); }
                cloudLightingPub = std::make_shared<CloudLightingPublication>();
                cloudLightingPub->handle = std::move(*handleResult);
                cloudLightingPub->parameters = parameters;
                cloudLightingPub->wind = wind;
                cloudLightingPub->nonWindKey = nonWindKey;
                cloudLightingPub->allocationGeneration = ++nextPhysicalAllocationGeneration_;
                cloudLightingPub->preparedFrameSerial = frameSerial_;
                cloudLightingPub->lastUsedFrame = frameSerial_;
            }
        }
    }

    // 4c. Acquire CloudShadow & IBL backings.
    auto shadowHandleResult = acquireCloudShadowHandle(hasPriorSameNonWind);
    if (!shadowHandleResult) { return makeError(shadowHandleResult.error()); }
    auto newShadow = std::make_shared<CloudShadowPublication>();
    newShadow->handle = std::move(*shadowHandleResult);
    newShadow->parameters = parameters;
    newShadow->wind = wind;
    newShadow->revision = contentRevision;
    newShadow->contentKey = contentKey;
    newShadow->nonWindKey = nonWindKey;

    auto iblBackingResult = acquireIblBacking(hasPriorSameNonWind, committedMediumHandle,
        pendingMediumAtmosphere, expectedMediumParams,
        cloudLightingPub ? cloudLightingPub->handle : AtmosphereResourcesGPU::SharedCloudLightingHandle{},
        newShadow->handle, request.needAerialBuffer);
    if (!iblBackingResult) { return makeError(iblBackingResult.error()); }

    const uint64_t allocGen = ++nextPhysicalAllocationGeneration_;
    const uint64_t dedupKey = makeDedupKey(contentKey);

    newShadow->allocationGeneration = allocGen;
    newShadow->preparedFrameSerial = frameSerial_;
    newShadow->lastUsedFrame = frameSerial_;
    newShadow->producerDedupKey = dedupKey;

    auto newIbl = std::make_shared<IblPublication>();
    newIbl->backing = std::move(*iblBackingResult);
    newIbl->parameters = parameters;
    newIbl->wind = wind;
    newIbl->observerWorldMetres = request.observerWorldMetres;
    newIbl->revision = contentRevision;
    newIbl->contentKey = contentKey;
    newIbl->nonWindKey = nonWindKey;
    newIbl->mediumKey = mediumKey;
    newIbl->mediumContentRevision = mediumContentRevision;
    newIbl->allocationGeneration = allocGen;
    newIbl->mediumAllocationGeneration = mediumAllocationGeneration;
    newIbl->mediumCompletion = mediumWaitCompletion;
    newIbl->mediumShared = mediumShared;
    newIbl->hasAerial = request.needAerialBuffer;
    newIbl->preparedFrameSerial = frameSerial_;
    newIbl->lastUsedFrame = frameSerial_;
    newIbl->producerDedupKey = dedupKey;

    if (cloudLightingPub && !cloudLightingShared) {
        cloudLightingPub->allocationGeneration = allocGen;
        cloudLightingPub->producerDedupKey = dedupKey;
    }

    auto paramSlotResult = writeParameterSlot(parameters,
        cloudLightingPub ? cloudLightingPub->handle.cloudLightingShaderIndex : UINT32_MAX,
        newShadow->handle.shaderIndex);
    if (!paramSlotResult) { return makeError(paramSlotResult.error()); }

    auto bundle = std::make_shared<ResolvedPhysicalBundle>();
    bundle->ibl = newIbl;
    bundle->cloudShadow = newShadow;
    bundle->cloudLighting = cloudLightingPub;
    bundle->parameters = std::move(*paramSlotResult);
    bundle->combinedRevision = contentRevision;
    bundle->combinedAllocationGeneration = allocGen;
    bundle->producerDedupKey = dedupKey;
    bundle->producedThisFrame = true;
    bundle->iblProducedThisFrame = true;
    bundle->cloudShadowProducedThisFrame = true;
    bundle->cloudLightingProducedThisFrame = cloudLightingPub && !cloudLightingShared;
    bundle->mediumProducedThisFrame = !mediumShared;
    bundle->parametersNeedsHostBarrier = true;
    bundle->wasCacheHit = false;

    pendingIblPublications_.push_back(newIbl);
    pendingCloudShadowPublications_.push_back(newShadow);
    if (cloudLightingPub && !cloudLightingShared) {
        pendingCloudLightingPublications_.push_back(cloudLightingPub);
    }
    frameResolvedBundles_.push_back(bundle);

    populateSetFromBundle(bundle, false, false);

    RenderGraphProviderProducerWork work;
    work.debugName = "EnvironmentProvider.PhysicalAtmosphere";
    work.providerId = kSubsystemId;
    work.dedupKey = dedupKey;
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
    if (cloudLightingWaitCompletion.valid() && cloudLightingWaitCompletion.isSubmitted() &&
        !cloudLightingWaitCompletion.isCancelled()) {
        work.waitCompletions.push_back(cloudLightingWaitCompletion);
    }
    if (prerequisiteMediumDedupKey != 0) {
        work.prerequisiteDedupKeys.push_back(prerequisiteMediumDedupKey);
    }
    if (prerequisiteClDedupKey != 0 && prerequisiteClDedupKey != prerequisiteMediumDedupKey) {
        work.prerequisiteDedupKeys.push_back(prerequisiteClDedupKey);
    }
    const environment::EnvironmentSnapshot envCopy = request.environment;
    const std::array<double, 3> observerCopy = request.observerWorldMetres;
    work.record = [this, bundle, envCopy, observerCopy, mediumShared, cloudLightingShared](
        CommandBuffer& commands, std::string& recordLog) -> Result<> {
        if (auto retained = commands.retainResource(bundle); !retained) { return retained; }
        if (auto* frame = RenderFrameContext::from(commands)) {
            frame->retain(bundle);
        }
        auto& backing = *bundle->ibl->backing;
        AtmosphereResourcesGPU::RecordOptions recOpts{
            .externalParametersBuffer = bundle->parameters->buffer.get(),
            .prebuiltPatchedParameters = &bundle->parameters->patchedParameters,
            .skipMedium = mediumShared,
            .skipCloudLighting = cloudLightingShared,
            .skipCloudShadow = false,
            .skipAerial = !bundle->ibl->hasAerial,
            .needHostWriteBarrier = true,
            .allowRerecord = true,
        };
        Result<> result = backing.atmosphere.record(commands, envCopy, observerCopy, recordLog, recOpts);
        if (!result) { return result; }
        constexpr uint32_t width = AtmosphereResourcesGPU::kRadianceWidth;
        constexpr uint32_t height = AtmosphereResourcesGPU::kRadianceHeight;
        result = pdfCompute_.buildEnvironment(commands, *backing.atmosphere.radianceView(), backing.pdf);
        if (!result) { recordLog = "Physical atmosphere PDF precompute failed"; return result; }
        result = gpuPrecompute_->build(commands, *backing.atmosphere.radianceView(), *backing.partials,
            *backing.sphericalHarmonicsBuffer, *backing.prefilteredSpecularBuffer, width, height, false);
        if (!result) { recordLog = "Physical atmosphere SH/specular precompute failed"; return result; }
        result = backing.filteredSpecular.copyFrom(commands, *backing.prefilteredSpecularBuffer);
        if (!result) { recordLog = "Physical environment filterable specular copy failed"; return result; }
        std::array barriers{
            BufferBarrierDesc{.buffer = backing.sphericalHarmonicsBuffer.get(),
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}},
            BufferBarrierDesc{.buffer = backing.prefilteredSpecularBuffer.get(),
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}},
        };
        result = commands.synchronize({.buffers = barriers});
        if (!result) { return result; }
        ++physicalProducerCount_;
        ++iblProducerCount_;
        ++cloudShadowProducerCount_;
        return {};
    };
    work.onAccepted = [this, hostPtr, bundle, newIbl, newShadow, cloudLightingPub, cloudLightingShared,
        commitIbl, commitCloudShadow](const GPUCompletionPoint& acceptedCompletion) {
        std::scoped_lock acceptLock(physicalMutex_);
        if (newIbl->cancelled) { return; }
        commitIbl(hostPtr, newIbl, bundle, acceptedCompletion);
        commitCloudShadow(hostPtr, newShadow, acceptedCompletion);

        if (cloudLightingPub && !cloudLightingShared) {
            std::erase(pendingCloudLightingPublications_, cloudLightingPub);
            if (!cloudLightingPub->cancelled) {
                cloudLightingPub->committed = true;
                cloudLightingPub->completion = acceptedCompletion;
                auto clExisting = std::find_if(cloudLightingPublications_.begin(), cloudLightingPublications_.end(),
                    [&](const auto& candidate) {
                        return candidate == cloudLightingPub ||
                            sameNonWindAtmosphereParameters(candidate->parameters, candidate->wind,
                                cloudLightingPub->parameters, cloudLightingPub->wind);
                    });
                if (clExisting != cloudLightingPublications_.end()) {
                    if (*clExisting != cloudLightingPub) { hostPtr->retire(*clExisting); }
                    cloudLightingPublications_.erase(clExisting);
                } else if (cloudLightingPublications_.size() >= kPhysicalCacheCapacity) {
                    hostPtr->retire(cloudLightingPublications_.front());
                    cloudLightingPublications_.erase(cloudLightingPublications_.begin());
                }
                cloudLightingPublications_.push_back(cloudLightingPub);
            }
        }

        if (!newIbl->mediumShared) {
            newIbl->mediumCompletion = acceptedCompletion;
            auto mediumExisting = std::find_if(mediumPublications_.begin(), mediumPublications_.end(),
                [&](const MediumPublication& candidate) {
                    return sameAtmosphereMedium(candidate.parameters, newIbl->parameters);
                });
            if (mediumExisting != mediumPublications_.end()) {
                hostPtr->retire(mediumExisting->medium.transmittanceOwner);
                hostPtr->retire(mediumExisting->medium.multiScatteringOwner);
                mediumPublications_.erase(mediumExisting);
            } else if (mediumPublications_.size() >= kPhysicalCacheCapacity) {
                hostPtr->retire(mediumPublications_.front().medium.transmittanceOwner);
                hostPtr->retire(mediumPublications_.front().medium.multiScatteringOwner);
                mediumPublications_.erase(mediumPublications_.begin());
            }
            mediumPublications_.push_back(MediumPublication{
                .parameters = newIbl->parameters,
                .mediumKey = newIbl->mediumKey,
                .contentRevision = newIbl->mediumContentRevision,
                .allocationGeneration = newIbl->mediumAllocationGeneration,
                .medium = newIbl->backing->atmosphere.sharedMediumHandle(&newIbl->parameters),
                .completion = acceptedCompletion,
                .lastUsedFrame = newIbl->lastUsedFrame,
            });
        } else if (!newIbl->mediumCompletion.valid()) {
            auto mediumIt = std::find_if(mediumPublications_.begin(), mediumPublications_.end(),
                [&](const MediumPublication& candidate) {
                    return candidate.allocationGeneration == newIbl->mediumAllocationGeneration &&
                        candidate.completion.valid();
                });
            if (mediumIt != mediumPublications_.end()) {
                newIbl->mediumCompletion = mediumIt->completion;
            }
        }
    };
    work.onCancelled = [this, hostPtr, bundle, newIbl, newShadow, cloudLightingPub, cloudLightingShared]() {
        std::scoped_lock cancelLock(physicalMutex_);
        newIbl->cancelled = true;
        newShadow->cancelled = true;
        std::erase(pendingIblPublications_, newIbl);
        std::erase(pendingCloudShadowPublications_, newShadow);
        if (cloudLightingPub && !cloudLightingShared) {
            cloudLightingPub->cancelled = true;
            std::erase(pendingCloudLightingPublications_, cloudLightingPub);
            hostPtr->retire(cloudLightingPub);
        }
        std::erase(frameResolvedBundles_, bundle);
        hostPtr->retire(bundle);
    };
    outProducerWork = std::move(work);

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
        if (set->producedThisFrame) {
            bindResult = builder.requireProducer(dedupKey);
            if (!bindResult) { return makeError(bindResult.error()); }
        }
    } else if (set->producerDedupKey != 0) {
        bindResult = builder.requireProducer(set->producerDedupKey);
        if (!bindResult) { return makeError(bindResult.error()); }
    }
    for (const auto& publication : set->publications) {
        if (!publication.writtenByProducer && publication.producerCompletion.valid() &&
            publication.producerCompletion.isSubmitted() && !publication.producerCompletion.isCancelled()) {
            bindResult = builder.addExternalDependency(publication.producerCompletion,
                "EnvironmentProvider cached physical atmosphere");
            if (!bindResult) { return makeError(bindResult.error()); }
        }
    }
    return set;
}

Result<EnvironmentLightingSnapshot> EnvironmentLightingSubsystem::resolveRadiance(Device& device,
    CommandBuffer& commands, RenderSubsystemHost& host, const environment::EnvironmentSnapshot& environment,
    const std::array<double, 3>& observerWorldMetres, std::string& log)
{
    if (environment.source == environment::EnvironmentSource::HDRI) { return snapshot_; }
    std::optional<RenderGraphProviderProducerWork> producerWork;
    auto prepared = prepareEnvironmentResourceSetImpl(device, host,
        {.environment = environment, .observerWorldMetres = observerWorldMetres, .viewId = 0, .needCelestial = false},
        false, producerWork, log);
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
    } else {
        if (set->parametersNeedsHostBarrier) {
            commands.hostWriteBarrier();
        }
        for (const auto& publication : set->publications) {
            if (publication.producerCompletion.valid() && publication.producerCompletion.isSubmitted() &&
                !publication.producerCompletion.isCancelled()) {
                Result<> depResult = addCommandDependency(commands, publication.producerCompletion);
                if (!depResult) { return makeError(depResult.error()); }
            }
        }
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
    auto appendPublicationBindings = [&](const std::shared_ptr<IblPublication>& publication) {
        if (!publication || publication->cancelled || !publication->backing || publication->lastUsedFrame != frameSerial_) { return; }
        const auto& backing = *publication->backing;
        const auto prefix = "atmosphere." + std::to_string(publication->revision) + ".";
        const size_t begin = bindings.size();
        backing.atmosphere.appendDebugBindings(bindings, prefix);
        backing.pdf.appendDebugBindings(bindings, prefix + "pdf");
        addBuffer(prefix + "sphericalHarmonics", backing.sphericalHarmonicsBuffer.get(), publication->revision, "float4", true);
        addBuffer(prefix + "prefilteredSpecular", backing.prefilteredSpecularBuffer.get(), publication->revision);
        if (backing.filteredSpecular.texture) {
            bindings.push_back({.id = prefix + "prefilteredSpecularTexture", .texture = backing.filteredSpecular.texture.get(),
                .state = ResourceState::ShaderRead});
        }
        for (size_t i = begin; i < bindings.size(); ++i) {
            bindings[i].allocation = publication->revision;
            bindings[i].metadata["environmentSource"] = "PhysicalAtmosphere";
            bindings[i].metadata["displayName"] = bindings[i].id.substr(prefix.size()) + " (atmosphere " + std::to_string(publication->revision) + ")";
            bindings[i].metadata["validity"] = "Immutable cached publication; revision identifies its atmosphere and observer parameters";
        }
    };
    for (const auto& entry : iblPublications_) { appendPublicationBindings(entry.ibl); }
    for (const auto& publication : pendingIblPublications_) { appendPublicationBindings(publication); }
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
        snapshot_.dominantPeak = {};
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
    snapshot_.dominantPeak = resources_->dominantPeak;
    snapshot_.mapAvailable = resources_->mapAvailable;
}

void EnvironmentLightingSubsystem::shutdown()
{
    if (pendingPublication_ != nullptr) { pendingPublication_->cancel(); }
    pendingPublication_.reset();
    for (auto& job : decodeJobs_) { job.stop.request_stop(); }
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
    iblPublications_.clear();
    pendingIblPublications_.clear();
    cloudShadowPublications_.clear();
    pendingCloudShadowPublications_.clear();
    cloudLightingPublications_.clear();
    pendingCloudLightingPublications_.clear();
    pendingCloudShadowJobs_.clear();
    pendingIblJobs_.clear();
    cloudShadowBackingPool_.clear();
    iblBackingPool_.clear();
    parameterBufferPool_.clear();
    frameResolvedBundles_.clear();
    frameResolvedBundleSerial_ = 0;
    mediumPublications_.clear();
    atmosphereKernels_.reset();
    nextPhysicalAllocationGeneration_ = 0;
    nextMediumAllocationGeneration_ = 0;
    nextContentRevision_ = 0;
    nextMediumContentRevision_ = 0;
    nextProducerDedupNonce_ = 0;
    contentRevisionByKey_.clear();
    mediumContentRevisionByKey_.clear();
    physicalProducerCount_ = 0;
    physicalCacheHitCount_ = 0;
    mediumShareCount_ = 0;
    cloudShadowProducerCount_ = 0;
    iblProducerCount_ = 0;
    windParameterHitCount_ = 0;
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
