#include "TestComputeProgram.h"
#include "TestResourceParameters.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Material/MaterialExecutable.h"
#include "Runtime/Render/Material/SceneMaterialData.h"
#include "Runtime/Render/Core/SlangCompiler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace metallic::tests {
namespace {
namespace openpbr_closure_tests {
using namespace render;
using Float4 = std::array<float, 4>;
struct OpenPBRProbeParams
{
    GPUBufferSpan parameters, output;
    ShaderSampledImage texture;
    ShaderBuffer counters;
    uint32_t lightCount;
};
static_assert(sizeof(OpenPBRProbeParams) == 36 && offsetof(OpenPBRProbeParams, lightCount) == 32);
constexpr uint64_t kOpenPBRProbeABI = 0x4f504252434c0001ull;

static constexpr uint16_t kLut0[] = {
#include "../../External/openpbr-bsdf/impl/data/openpbr_ideal_dielectric_energy_complement_data.h"
};
static constexpr uint16_t kLut1[] = {
#include "../../External/openpbr-bsdf/impl/data/openpbr_ideal_dielectric_avg_energy_complement_data.h"
};
static constexpr uint16_t kLut2[] = {
#include "../../External/openpbr-bsdf/impl/data/openpbr_ideal_dielectric_reflection_ratio_data.h"
};
static constexpr uint16_t kLut3[] = {
#include "../../External/openpbr-bsdf/impl/data/openpbr_opaque_dielectric_energy_complement_data.h"
};
static constexpr uint16_t kLut4[] = {
#include "../../External/openpbr-bsdf/impl/data/openpbr_opaque_dielectric_avg_energy_complement_data.h"
};
static constexpr uint16_t kLut5[] = {
#include "../../External/openpbr-bsdf/impl/data/openpbr_ideal_metal_energy_complement_data.h"
};
static constexpr uint16_t kLut6[] = {
#include "../../External/openpbr-bsdf/impl/data/openpbr_ideal_metal_avg_energy_complement_data.h"
};

static constexpr Float4 kLtc[] = {
#define vec3(x, y, z) Float4{x, y, z, 0}
#include "../../External/openpbr-bsdf/impl/data/openpbr_ltc_data.h"
#undef vec3
};

void require(bool value, const std::string& message)
{
    if (!value) { throw std::runtime_error(message); }
}
template<typename T>
void require(const Result<T>& value, const std::string& message)
{
    require(bool(value), message);
}

void runOpenPBRTerrainLayers(RHITestContext& context, Device& device, ResourceRegistry& registry,
    Buffer& output, Buffer& counters)
{
    const std::array<Float4, 32> texels{{
        {0.15f, 0.25f, 0.05f, 0.05f}, {0, 0, 0, 0}, {0.6f, 0.2f, 0.2f, 1}, {0, 0, 0, 1},
        {0.3f, 0.8f, 0.7f, 0.7f}, {0.7f, 0.3f, 0.45f, 0.6f}, {0.5f, 0.6f, 0.9f, 0.5f}, {0.8f, 0.4f, 0.15f, 0.4f},
        {0.65f, 0.5f, 0.7f, 0.12f}, {0.5f, 0.9f, 0.8f, 0.67f}, {0.2f, 0.5f, 0.9f, 0.39f}, {0.5f, 0.2f, 0.0f, 0.9f},
        {0.12f, 0.8f, 0.02f, 0.3f}, {0.67f, 0.8f, 0.02f, 0.3f}, {0.39f, 0.8f, 0.02f, 0.3f}, {0.9f, 0.8f, 0.02f, 0.3f},
        {0.2f, 0.4f, 0.1f, 0.3f}, {0, 0, 0.5f, 0}, {}, {},
        {0.1f, 0.7f, 0.3f, 1}, {0.6f, 0.25f, 0.8f, 1}, {0.18f, 0.62f, 0.3f, 1}, {0.4f, 0.2f, 0.8f, 1},
        {0.5f, 0.8f, 0.9f, 0.44f}, {0.5f, 0.2f, 0.9f, 0.58f}, {0.9f, 0.5f, 0.8f, 0.79f}, {0.1f, 0.5f, 0.8f, 0.23f},
        {0.44f, 0, 0, 1}, {0.58f, 0, 0, 1}, {0.79f, 0, 0, 1}, {0.23f, 0, 0, 1},
    }};
    auto upload = device.createBuffer({.size = sizeof(texels), .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload});
    require(upload, "Terrain layer probe upload allocation failed");
    auto* mappedUpload = (*upload)->map();
    require(mappedUpload != nullptr, "Terrain layer probe upload mapping failed");
    std::memcpy(mappedUpload, texels.data(), sizeof(texels));
    (*upload)->flush();
    (*upload)->unmap();
    std::array<TerrainLayerMaterialData, 8> bindings{};
    constexpr std::array kFirstWeightTextures{0u, 1u, 2u, 3u, 3u, 0u, 1u, 1u};
    constexpr std::array kSecondWeightTextures{16u, 1u, 17u};
    for (uint32_t lane = 0; lane < bindings.size(); ++lane) {
        auto& record = bindings[lane];
        const bool threeLayers = lane == 2 || lane == 3;
        const bool paired = lane >= 5;
        const auto slots = threeLayers ? std::array{2u, 0u, 1u, 3u, 6u, 4u, 7u, 5u}
                                       : std::array{3u, 2u, 0u, 1u, 6u, 4u, 7u, 5u};
        record.weightMaps[0].textureIndex = kFirstWeightTextures[lane];
        if (paired) { record.weightMaps[1].textureIndex = kSecondWeightTextures[lane - 5u]; }
        record.settings[0] = paired ? 8u : threeLayers ? 3u : 4u;
        record.settings[1] = paired ? 6u : 2u;
        record.settings[2] = paired ? 2u : 1u;
        std::copy(slots.begin(), slots.end(), record.weightSlots);
        for (uint32_t i = 0; i < kMaxTerrainMaterialLayers; ++i) {
            auto& layer = record.layers[i];
            const uint32_t textureBase = i < 4 ? 4 + i : 16 + i;
            layer.baseColor.textureIndex = textureBase;
            layer.baseColor.transform0[3] = i == 1 ? 1.0f : 0.0f;
            layer.normal.textureIndex = textureBase + 4;
            layer.normal.transform0[3] = i == 3 ? 2.0f : 0.0f;
            layer.roughness.textureIndex = textureBase + 8;
            if (lane == 5 && i == 6) {
                record.settings[3] |= 1u << (kTerrainPackedRoughnessShift + i);
                layer.roughness = layer.normal;
            }
        }
    }
    auto layers = device.createBuffer({.size = sizeof(bindings), .usage = BufferUsageBits::Storage,
        .memoryLocation = MemoryLocation::HostUpload});
    require(layers, "Terrain layer probe binding allocation failed");
    auto* mappedLayers = (*layers)->map();
    require(mappedLayers != nullptr, "Terrain layer probe binding mapping failed");
    std::memcpy(mappedLayers, bindings.data(), sizeof(bindings));
    (*layers)->flush();
    (*layers)->unmap();
    auto texture = device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
        .format = Format::RGBA32Sfloat, .width = 4, .height = 8});
    require(texture, "Terrain layer probe texture allocation failed");
    auto view = device.createTextureView(**texture, {.format = Format::RGBA32Sfloat});
    require(view, "Terrain layer probe texture view failed");

    std::string log;
    auto shader = compileSlangShaderToSpirv({.moduleName = "OpenPBRClosureProbe",
        .entryPointName = "openPBRTerrainLayersProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, log);
    require(shader, "OpenPBR terrain layer probe compile failed: " + log);
    ComputeKernel kernel;
    require(kernel.initialize(device, {.spirv = shader->spirv,
        .parameters = parameterAbi<OpenPBRProbeParams>(kOpenPBRProbeABI, ParameterTransport::InlinePush)}, log), log);
    bench::GPUCommands gpu(*device.getQueue(QueueType::Graphics));
    require(gpu.initialize(device), "Terrain layer probe commands failed");
    const TextureBarrierDesc before{.texture = texture->get(), .oldLayout = TextureLayout::Undefined,
        .newLayout = TextureLayout::TransferDestination, .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
    require(gpu.commands->synchronize({.textures = {&before, 1}}), "Terrain layer upload barrier failed");
    require((*upload)->slice().and_then([&](const auto& slice) {
        return gpu.commands->copyBufferToTexture({.texture = texture->get(), .buffer = slice, .width = 4, .height = 8});
    }), "Terrain layer texture upload failed");
    const TextureBarrierDesc after{.texture = texture->get(), .oldLayout = TextureLayout::TransferDestination,
        .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
    require(gpu.commands->synchronize({.textures = {&after, 1}}), "Terrain layer texture read barrier failed");
    ParameterWriter writer(device, registry);
    OpenPBRProbeParams params{writer.bufferSpan<Float4>(layers->get()), writer.bufferSpan<Float4>(&output),
        writer.sampledImageHandle(view->get()), writer.buffer(&counters), 0};
    auto encoded = writer.encode(params, kOpenPBRProbeABI, ParameterTransport::InlinePush);
    require(encoded, "Terrain layer probe parameter encode failed");
    require(kernel.dispatch(*gpu.commands, *encoded, 1), "Terrain layer probe dispatch failed");
    require(gpu.submitAndWait(), "Terrain layer probe GPU execution failed");

    output.invalidate();
    const auto* mapped = static_cast<const Float4*>(output.map());
    require(mapped != nullptr, "Terrain layer probe output mapping failed");
    std::array<Float4, 16> results;
    std::copy_n(mapped, results.size(), results.begin());
    output.unmap();
    const std::array<std::array<float, 8>, 8> expectedWeights{{
        {0.1f, 0.1f, 0.3f, 0.5f}, {0, 0, 1, 0}, {0.2f, 0.6f, 0.2f, 0}, {0, 0, 1, 0}, {1, 0, 0, 0},
        {0.05f / 1.5f, 0.05f / 1.5f, 0.15f / 1.5f, 0.25f / 1.5f, 0.1f / 1.5f, 0.2f / 1.5f, 0.3f / 1.5f, 0.4f / 1.5f},
        {0, 0, 0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 1, 0, 0, 0},
    }};
    const std::array<color::RGB, 8> normals{{
        {0.6f, 0, 0.8f}, {0, 0.8f, 0.6f}, {-0.6f, 0, 0.8f}, {0, -0.6f, 0.8f},
        {0, 0.6f, 0.8f}, {0, -0.6f, 0.8f}, {0.8f, 0, 0.6f}, {-0.8f, 0, 0.6f},
    }};
    float maxError = 0;
    for (size_t lane = 0; lane < expectedWeights.size(); ++lane) {
        Float4 baseRoughness{};
        Float4 normal{0, 0, 0, 1};
        for (size_t i = 0; i < normals.size(); ++i) {
            const float weight = expectedWeights[lane][i];
            const size_t textureBase = i < 4 ? 4 + i : 16 + i;
            auto albedo = color::RGB{texels[textureBase][0], texels[textureBase][1], texels[textureBase][2]};
            if (i != 1) {
                for (float& channel : albedo) { channel = color::decodeSRGB(channel); }
            }
            albedo = color::fromLinearRec709(albedo);
            for (size_t channel = 0; channel < 3; ++channel) {
                baseRoughness[channel] += weight * albedo[channel];
                normal[channel] += weight * normals[i][channel];
            }
            baseRoughness[3] += weight * texels[textureBase + 8][0];
        }
        const auto length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        for (size_t channel = 0; channel < 3; ++channel) { normal[channel] /= length; }
        for (size_t channel = 0; channel < 4; ++channel) {
            const auto colorError = std::abs(results[lane * 2][channel] - baseRoughness[channel]);
            const auto normalError = std::abs(results[lane * 2 + 1][channel] - normal[channel]);
            require(colorError <= 2e-6f && normalError <= 2e-6f,
                "Terrain layer blend differs at case " + std::to_string(lane) + " channel " + std::to_string(channel));
            maxError = std::max({maxError, colorError, normalError});
        }
    }
    std::ofstream report(context.outputDirectory / "OpenPBRTerrainLayers.txt");
    report << "cases=8 legacy=5 paired=3 eightLayer=1 secondMapOnly=1 zeroDefault=3 maxError=" << maxError << '\n';
}

void runOpenPBRColorSlots(RHITestContext& context, Device& device, ResourceRegistry& registry,
    Buffer& parameters, Buffer& output, Buffer& counters, TextureView& view)
{
    std::string log;
    auto shader = compileSlangShaderToSpirv({.moduleName = "OpenPBRClosureProbe",
        .entryPointName = "openPBRColorSlotProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
        {.enableDiskCache = false}, log);
    require(shader, "OpenPBR color-slot probe compile failed: " + log);
    ComputeKernel kernel;
    require(kernel.initialize(device, {.spirv = shader->spirv,
        .parameters = parameterAbi<OpenPBRProbeParams>(kOpenPBRProbeABI, ParameterTransport::InlinePush)}, log), log);
    std::array<uint32_t, 5> counts{};
    auto* countUpload = counters.map();
    require(countUpload != nullptr, "Color-slot counters mapping failed");
    std::memcpy(countUpload, counts.data(), sizeof(counts));
    counters.flush(); counters.unmap();
    bench::GPUCommands gpu(*device.getQueue(QueueType::Graphics));
    require(gpu.initialize(device), "Color-slot commands failed");
    ParameterWriter writer(device, registry);
    OpenPBRProbeParams params{writer.bufferSpan<Float4>(&parameters), writer.bufferSpan<Float4>(&output),
        writer.sampledImageHandle(&view), writer.buffer(&counters), 0};
    auto encoded = writer.encode(params, kOpenPBRProbeABI, ParameterTransport::InlinePush);
    require(encoded, "Color-slot parameter encode failed");
    require(kernel.dispatch(*gpu.commands, *encoded, 1), "Color-slot dispatch failed");
    require(gpu.submitAndWait(), "Color-slot GPU dispatch failed");
    output.invalidate(); counters.invalidate();
    const auto* countData = counters.map();
    require(countData != nullptr, "Color-slot counter readback failed");
    std::memcpy(counts.data(), countData, sizeof(counts)); counters.unmap();
    require(counts == std::array<uint32_t, 5>{0, 64 * 7, 96, 0, 0},
        "Color-slot presence/debug override changed provider request or sample counts");
    const auto* mapped = static_cast<const Float4*>(output.map());
    require(mapped != nullptr, "Color-slot output mapping failed");
    const std::vector<Float4> data(mapped, mapped + 64 * 4);
    output.unmap();
    bench::readbackEvidence(context, "OpenPBR-color-slots.bin", std::span<const Float4>(data));
    std::ofstream report(context.outputDirectory / "OpenPBRColorSlots.txt");
    const std::array<color::RGB, 3> factors{{{0.8f, 0.6f, 0.4f}, {2.3f, -0.1f, 0.7f}, {0.2f, 0.7f, 0.9f}}};
    const color::RGB texel{1, 0.5f, 0.25f};
    float maxError = 0;
    for (uint32_t lane = 0; lane < 64; ++lane) {
        const uint32_t mask = lane & 7u;
        const bool linear = (lane & 8u) != 0;
        const bool disabled = (lane & 16u) != 0;
        const bool unlit = (lane & 32u) != 0;
        std::array<color::RGB, 3> expected = factors;
        for (uint32_t slot = 0; slot < 3; ++slot) {
            if ((mask & (1u << slot)) != 0 && !disabled) {
                auto sourceFactor = color::toLinearRec709(factors[slot]);
                for (uint32_t c = 0; c < 3; ++c) {
                    sourceFactor[c] *= linear ? texel[c] : color::decodeSRGB(texel[c]);
                }
                expected[slot] = color::fromLinearRec709(sourceFactor);
            }
            for (float& channel : expected[slot]) {
                channel = slot == 1 ? std::max(channel, 0.f) : std::clamp(channel, 0.f, 1.f);
            }
        }
        if (unlit) { expected[1] = expected[0]; }
        const uint32_t base = lane * 4;
        for (uint32_t slot = 0; slot < 4; ++slot) {
            for (float value : data[base + slot]) { require(std::isfinite(value), "Non-finite color-slot output"); }
        }
        for (uint32_t slot = 0; slot < 3; ++slot) {
            for (uint32_t c = 0; c < 3; ++c) {
                const float actual = data[base + slot][c];
                maxError = std::max(maxError, std::abs(actual - expected[slot][c]));
                require(std::abs(actual - expected[slot][c]) <= 2e-6f,
                    "Color-slot working-space mismatch at lane " + std::to_string(lane) + " slot " + std::to_string(slot));
                // Untouched factors must survive exactly, not a color-space
                // round trip. Emission additionally normalizes its radiance.
                if (slot != 1 && (disabled || (mask & (1u << slot)) == 0)) {
                    require(actual == expected[slot][c], "Absent/disabled color slot changed working-space factor");
                }
            }
        }
        const float expectedOpacity = 0.37f * (((mask & 1u) != 0 && !disabled) ? 0.25f : 1.f);
        require(data[base][3] == expectedOpacity, "Color-slot modulation changed sampled/fallback opacity");
        require(data[base + 1][3] == (unlit ? 0.f : 1.f) &&
            data[base + 2][3] == (unlit ? 0.f : 0.63f), "Color-slot modulation changed unlit weights");
        require(data[base + 3] == Float4{0, 0, 1, 123}, "Color-slot modulation changed geometry basis or sampling seed");
    }
    report << "cases=64 masks=8 transfers=srgb,linear debugDisable=0,1 unlit=0,1 materialTextureCount=0"
        << " textureRequests=" << counts[1] << " textureLoads=" << counts[2] << " maxError=" << maxError << '\n';
}

void runOpenPBRTextureGuard(RHITestContext& context, Device& device, ResourceRegistry& registry,
    Buffer& parameters, Buffer& output, Buffer& counters, TextureView& view)
{
    std::string log;
    auto shader = compileSlangShaderToSpirv({.moduleName = "OpenPBRClosureProbe",
        .entryPointName = "openPBRTextureGuardProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
        {.enableDiskCache = false}, log);
    require(shader, "OpenPBR texture-guard probe compile failed: " + log);
    ComputeKernel kernel;
    require(kernel.initialize(device, {.spirv = shader->spirv,
        .parameters = parameterAbi<OpenPBRProbeParams>(kOpenPBRProbeABI, ParameterTransport::InlinePush)}, log), log);
    std::ofstream report(context.outputDirectory / "OpenPBRTextureGuard.txt");
    const std::array<color::RGB, 3> factors{{{0.8f, 0.6f, 0.4f}, {2.3f, -0.1f, 0.7f}, {0.2f, 0.7f, 0.9f}}};
    for (uint32_t textureCount : {0u, 1u, 2u}) {
        std::array<uint32_t, 5> counts{};
        auto* countUpload = counters.map();
        require(countUpload != nullptr, "Texture-guard counter mapping failed");
        std::memcpy(countUpload, counts.data(), sizeof(counts)); counters.flush(); counters.unmap();
        bench::GPUCommands gpu(*device.getQueue(QueueType::Graphics));
        require(gpu.initialize(device), "Texture-guard commands failed");
        ParameterWriter writer(device, registry);
        OpenPBRProbeParams params{writer.bufferSpan<Float4>(&parameters), writer.bufferSpan<Float4>(&output),
            writer.sampledImageHandle(&view), writer.buffer(&counters), textureCount};
        auto encoded = writer.encode(params, kOpenPBRProbeABI, ParameterTransport::InlinePush);
        require(encoded, "Texture-guard parameters failed");
        require(kernel.dispatch(*gpu.commands, *encoded, 1), "Texture-guard dispatch failed");
        require(gpu.submitAndWait(), "Texture-guard GPU execution failed");
        output.invalidate(); counters.invalidate();
        const auto* countData = counters.map();
        require(countData != nullptr, "Texture-guard counter readback failed");
        std::memcpy(counts.data(), countData, sizeof(counts)); counters.unmap();
        const bool textures = textureCount > 1;
        require(counts == (textures ? std::array<uint32_t, 5>{0, 32 * 8, 32 * 4, 0, 0}
                                   : std::array<uint32_t, 5>{}),
            "Texture guard did not skip requests or changed bound-slot sampling; count=" + std::to_string(textureCount));
        const auto* mapped = static_cast<const Float4*>(output.map());
        require(mapped != nullptr, "Texture-guard output mapping failed");
        const std::vector<Float4> data(mapped, mapped + 32 * 7); output.unmap();
        bench::readbackEvidence(context, "OpenPBR-texture-guard-" + std::to_string(textureCount) + ".bin", std::span<const Float4>(data));
        float maxError = 0;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const bool normalEnabled = (lane & 1u) != 0;
            const bool forceGeometry = (lane & 2u) != 0;
            const bool faceForward = (lane & 4u) != 0;
            const bool disabled = (lane & 8u) != 0;
            const bool unlit = (lane & 16u) != 0;
            const uint32_t base = lane * 7;
            std::array<color::RGB, 3> expected = factors;
            for (uint32_t slot = 0; slot < 3; ++slot) {
                if (textures && !disabled) {
                    auto sourceFactor = color::toLinearRec709(factors[slot]);
                    sourceFactor[1] *= 0.5f; sourceFactor[2] *= 0.25f;
                    expected[slot] = color::fromLinearRec709(sourceFactor);
                }
                for (auto& value : expected[slot]) { value = slot == 1 ? std::max(value, 0.f) : std::clamp(value, 0.f, 1.f); }
            }
            if (unlit) { expected[1] = expected[0]; }
            for (uint32_t slot = 0; slot < 7; ++slot) {
                for (float value : data[base + slot]) { require(std::isfinite(value), "Non-finite texture-guard output"); }
            }
            for (uint32_t slot = 0; slot < 3; ++slot) {
                for (uint32_t c = 0; c < 3; ++c) {
                    const float error = std::abs(data[base + slot][c] - expected[slot][c]);
                    maxError = std::max(maxError, error);
                    require(error <= 2e-6f, "Texture-guard color mismatch at lane " + std::to_string(lane));
                    if (slot != 1 && (!textures || disabled)) {
                        require(data[base + slot][c] == expected[slot][c], "Texture guard altered working-space factor");
                    }
                }
            }
            require(data[base][3] == 0.37f * (textures && !disabled ? 0.25f : 1.f), "Texture guard changed opacity");
            require(data[base + 1][3] == (unlit ? 0.f : 1.f) && data[base + 2][3] == (unlit ? 0.f : 0.63f),
                "Texture guard changed unlit weights");
            require(data[base + 4] == Float4{0, 0.35f, unlit ? 0.f : 0.4f, 1}, "Texture guard changed scalar factors");
            Float4 normal{0, 0, 1, 123};
            if (textures && normalEnabled && !disabled) { normal = {0, -1 / std::sqrt(5.f), 2 / std::sqrt(5.f), 123}; }
            if (forceGeometry) { normal = {0, 0.6f, 0.8f, 123}; }
            if (faceForward) { for (uint32_t c = 0; c < 3; ++c) { normal[c] = -normal[c]; } }
            for (uint32_t c = 0; c < 4; ++c) {
                require(std::abs(data[base + 3][c] - normal[c]) <= 2e-6f,
                    "Texture guard changed normal/face-forward/seed at lane " + std::to_string(lane));
            }
            if (forceGeometry) {
                require(std::abs(data[base + 5][0]) <= 2e-6f && std::abs(data[base + 5][1]) <= 2e-6f &&
                    std::abs(data[base + 5][2] - 1.f) <= 2e-6f && std::abs(data[base + 5][3] - 1.f) <= 2e-6f,
                    "Texture guard skipped geometry-normal TBN repair");
            }
            require(data[base + 6][0] == 0 && data[base + 6][1] == 0 && data[base + 6][2] == 1,
                "Lazy scene surface context resolved a footprint, or eager control did not");
        }
        report << "materialTextureCount=" << textureCount << " cases=32 normalScale=0,1 occlusionStrength=0"
            << " forceGeometry=0,1 faceForward=0,1 debugDisable=0,1 unlit=0,1 textureRequests=" << counts[1]
            << " textureLoads=" << counts[2] << " maxError=" << maxError << '\n';
    }
}

RHITestResult runSurfaceLighting(RHITestContext& context, Device& device,
    Buffer& parameters, Buffer& output, Buffer& counters, TextureView& view)
{
    // Handles embedded in constants must belong to ComputeProgram's heap.
    auto registry = ResourceRegistry::forDevice(device);
    require(registry, "Shared lighting registry failed");
    std::filesystem::create_directories(context.outputDirectory);
    std::ofstream report(context.outputDirectory / "SurfaceLighting.txt");
    const auto writeCounts = [&] {
        auto* mapped = counters.map();
        require(mapped != nullptr, "Counters mapping failed");
        std::memset(mapped, 0, 8 * sizeof(uint32_t)); counters.flush(); counters.unmap();
    };
    uint32_t pipelineCount = 0;
    for (auto model : {SurfaceMaterialImplementation::OpenPBR, SurfaceMaterialImplementation::DebugLambert,
            SurfaceMaterialImplementation::DebugMirror}) {
        const auto request = specializeSurfaceMaterialProgram({.module = "SurfaceLightingProbe",
            .entry = "surfaceLightingProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, model);
        const std::string label = request.defines.back().second;
        ShaderRequestView source(request);
        const ComputeResourceBindingDesc counterBinding{.binding = METALLIC_RESOURCE_MEMBER(BatchBarrierProbeResources, output), .kind = ComputeResourceBindingKind::StorageBuffer};
        const ResourceComputeKernelDesc layout{.pushConstantSize = sizeof(OpenPBRProbeParams), .bindings = {&counterBinding, 1},
            .requiresRayQuery = false, .resourceParameterSize = sizeof(BatchBarrierProbeResources)};
        ComputeProgram program, alias;
        std::shared_ptr<const MaterialExecutableArtifact> artifact, cached;
        const auto before = materialProgramCacheStats();
        std::string log;
        auto compiled = compileMaterialExecutable(device, source.desc(), layout, program, artifact, log,
            {.parameterABI = kOpenPBRProbeABI});
        require(compiled, "Lighting compile: " + log);
        auto reused = compileMaterialExecutable(device, source.desc(), layout, alias, cached, log,
            {.parameterABI = kOpenPBRProbeABI});
        require(reused, "Lighting cache: " + log);
        require(cached == artifact && cached->programKey == artifact->programKey &&
            materialProgramCacheStats().hits == before.hits + 1 &&
            materialProgramCacheStats().pipelineBuilds == before.pipelineBuilds + 1,
            "Same static ProgramKey created multiple pipelines");
        ++pipelineCount;
        std::array<uint32_t, 8> oneLightCounts{};
        std::vector<Float4> oneLightImage;
        for (uint32_t lights : {1u, 8u}) {
            writeCounts();
            bench::GPUCommands gpu(*device.getQueue(QueueType::Graphics));
            require(gpu.initialize(device), "Lighting commands failed");
            ParameterWriter writer(device, **registry);
            OpenPBRProbeParams params{writer.bufferSpan<Float4>(&parameters), writer.bufferSpan<Float4>(&output),
                writer.sampledImageHandle(&view), writer.buffer(&counters), lights};
            // Keep registered handles and parameter attachments alive through completion.
            auto encoded = writer.encode(params, kOpenPBRProbeABI, ParameterTransport::InlinePush);
            require(encoded, "Lighting resource encoding failed");
            const ComputeDispatchBinding binding{.binding = METALLIC_RESOURCE_MEMBER(BatchBarrierProbeResources, output), .buffer = &counters};
            require(program.dispatch({.commandBuffer = gpu.commands.get(), .bindings = {&binding, 1}, .pushData = &params,
                .pushDataSize = sizeof(params), .groupCountX = 24, .groupCountY = 16}), "Lighting dispatch failed");
            require(gpu.submitAndWait(), "Lighting completion failed");
            output.invalidate(); counters.invalidate();
            std::array<uint32_t, 8> counts{};
            auto* countData = counters.map();
            require(countData != nullptr, "Lighting counter readback failed");
            std::memcpy(counts.data(), countData, sizeof(counts)); counters.unmap();
            const auto* mapped = static_cast<const Float4*>(output.map());
            require(mapped != nullptr, "Lighting image mapping failed");
            std::vector<Float4> data(mapped, mapped + 192 * 128 * 3);
            output.unmap();
            std::vector<Float4> pixels(192 * 128);
            std::vector<uint8_t> display(192 * 128 * 4);
            uint32_t validSamples = 0;
            double energy = 0;
            for (uint32_t pixel = 0; pixel < pixels.size(); ++pixel) {
                pixels[pixel] = data[pixel * 3];
                for (uint32_t slot = 0; slot < 3; ++slot) {
                    for (float value : data[pixel * 3 + slot]) { require(std::isfinite(value), "Non-finite generic lighting result"); }
                }
                for (uint32_t c = 0; c < 3; ++c) {
                    require(pixels[pixel][c] >= 0, "Negative lighting output");
                    energy += pixels[pixel][c];
                    const float linear = std::clamp(pixels[pixel][c], 0.0f, 1.0f);
                    display[pixel * 4 + c] = uint8_t(std::lround(255 * (linear <= 0.0031308f ? linear * 12.92f :
                        1.055f * std::pow(linear, 1 / 2.4f) - 0.055f)));
                }
                display[pixel * 4 + 3] = 255;
                const auto& normalPdf = data[pixel * 3 + 1];
                const auto& directionFlags = data[pixel * 3 + 2];
                if (normalPdf[3] <= 0) { continue; }
                ++validSamples;
                if (model == SurfaceMaterialImplementation::DebugMirror) {
                    require(normalPdf[3] == 1 && directionFlags[3] == 17, "Mirror sample is not a discrete reflection");
                    const float sx = (float(pixel % 192) + 0.5f) / 192 * 2 - 1;
                    const float sy = (float(pixel / 192) + 0.5f) / 128 * 2 - 1;
                    std::array<float, 3> incoming{sx * 0.75f * 1.5f, -sy * 0.75f - 0.12f, -1};
                    const float length = std::sqrt(incoming[0] * incoming[0] + incoming[1] * incoming[1] + 1);
                    float projection = 0;
                    for (uint32_t c = 0; c < 3; ++c) { incoming[c] /= length; projection += incoming[c] * normalPdf[c]; }
                    for (uint32_t c = 0; c < 3; ++c) {
                        require(std::abs(directionFlags[c] - (incoming[c] - 2 * projection * normalPdf[c])) < 2e-5f,
                            "Mirror does not reflect about its prepared normal");
                    }
                }
            }
            report << label << " lights=" << lights << " generation=" << artifact->generation << " counts=";
            for (auto count : counts) { report << count << ','; }
            report << " energy=" << energy << " validSamples=" << validSamples << '\n';
            require(energy > 100 && validSamples > 1000 && counts[0] == counts[3] && counts[4] == counts[3] * lights &&
                counts[6] == counts[3], "Missing rendering or repeated material evaluation in generic lighting");
            if (model != SurfaceMaterialImplementation::DebugMirror) {
                require(counts[5] > 0 && counts[5] <= counts[4], "Direct lighting skipped or repeated visibility");
            }
            if (lights == 1) { oneLightCounts = counts; oneLightImage = pixels; }
            else {
                require(counts[0] == oneLightCounts[0] && counts[1] == oneLightCounts[1] && counts[2] == oneLightCounts[2],
                    "Increasing lights re-evaluated material resources");
                if (model == SurfaceMaterialImplementation::DebugMirror) {
                    require(counts[5] == 0 && counts[7] > 1000 && pixels == oneLightImage,
                        "Delta mirror was incorrectly lit by continuous direct-light eval");
                }
            }
            const std::string stem = label + "-" + std::to_string(lights);
            std::ofstream hdr(context.outputDirectory / (stem + ".rgba32f"), std::ios::binary);
            hdr.write(reinterpret_cast<const char*>(pixels.data()), pixels.size() * sizeof(Float4));
            require(saveRgba8Png(context.outputDirectory / (stem + ".png"), display.data(), 192, 128, log), log);
        }
    }
    require(pipelineCount == 3, "Expected one executable per concrete Program, not per instance");
    return RHITestResult::pass("Three CPU-specialized Surface Programs share shadeSurface/direct-light/path continuation; cache hits reuse pipelines");
}

RHITestResult runNativeOpenPBR(RHITestContext &context, Device &device, ResourceRegistry &registry, Buffer &parameters,
                               Buffer &output)
{
    constexpr uint32_t lanes = 32768;
    // Performance must use device-local LUTs and output, not PCIe-backed
    // HostUpload/HostReadback memory. Upload/readback stay outside timestamps.
    std::unique_ptr<Buffer> deviceParameters, deviceOutput;
    require(device
                .createBuffer({.size = parameters.desc().size,
                               .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                               .memoryLocation = MemoryLocation::Device})
                .transform([&](auto value) { deviceParameters = std::move(value); }),
            "Device LUT allocation failed");
    require(device
                .createBuffer({.size = output.desc().size,
                               .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
                               .memoryLocation = MemoryLocation::Device})
                .transform([&](auto value) { deviceOutput = std::move(value); }),
            "Device output allocation failed");
    {
        bench::GPUCommands upload(*device.getQueue(QueueType::Graphics));
        require(upload.initialize(device), "LUT upload commands failed");
        auto source = parameters.slice(), destination = deviceParameters->slice();
        require(source, "LUT source slice failed");
        require(destination, "LUT destination slice failed");
        require(upload.commands->copyBuffer(*source, *destination), "LUT copy failed");
        const MemoryBarrierDesc ready{.before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                                      .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
        require(upload.commands->synchronize({.memory = {&ready, 1}}), "LUT visibility failed");
        require(upload.submitAndWait(), "LUT upload failed");
    }
    const auto saveArtifact = [&](const std::string &name, std::span<const std::byte> bytes) {
        std::filesystem::create_directories(context.outputDirectory);
        std::ofstream file(context.outputDirectory / name, std::ios::binary);
        file.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
        require(bool(file), "Cannot save native OpenPBR evidence: " + name);
    };
    std::array<ComputeKernel, 2> kernels;
    std::filesystem::create_directories(context.outputDirectory);
    for (uint32_t side = 0; side < 2; ++side) {
        const SlangMacroDefine define{"METALLIC_OPENPBR_REFERENCE", side == 0 ? "1" : "0"};
        std::string log;
        auto shader = compileSlangShaderToSpirv({.moduleName = "OpenPBRNativeProbe",
                                                 .entryPointName = "openPBRNativeProbeMain",
                                                 .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders",
                                                 .macroDefines = {&define, 1}},
                                                {.enableDiskCache = false}, log);
        require(shader, "Native differential compile: " + log);
        saveArtifact(side == 0 ? "Vendor.spv" : "Native.spv", std::as_bytes(std::span<const uint32_t>(shader->spirv)));
        require(kernels[side].initialize(
                    device,
                    {.spirv = shader->spirv,
                     .parameters = parameterAbi<OpenPBRProbeParams>(kOpenPBRProbeABI, ParameterTransport::InlinePush)},
                    log),
                log);
    }
    require(device.capabilities().timestampQueries, "Differential timing requires timestamp queries");
    std::unique_ptr<TimestampQueryPool> timestamps;
    require(device.createTimestampQueryPool(*device.getQueue(QueueType::Graphics), {.queryCount = 2})
                .transform([&](auto value) { timestamps = std::move(value); }),
            "Timestamp allocation failed");
    std::array<std::vector<Float4>, 2> results;
    std::ofstream timing(context.outputDirectory / "OpenPBRNativeTiming.csv");
    timing << "mode,block,side,warmup,validation,dispatches,gpu_ms\n";
    std::ofstream report(context.outputDirectory / "OpenPBRNative.txt");
    for (uint32_t mode : {0u, 1u}) {
        // Alternating AB/BA, two warmups per variant. Each process remains one
        // independent observation; dispatches are not independent experiments.
        for (uint32_t block = 0; block < 10; ++block) {
            for (uint32_t order = 0; order < 2; ++order) {
                uint32_t side = order ^ (block & 1);
                require(timestamps->reset(0, 2), "Timestamp reset failed");
                bench::GPUCommands gpu(*device.getQueue(QueueType::Graphics));
                require(gpu.initialize(device), "Native commands failed");
                ParameterWriter writer(device, registry);
                OpenPBRProbeParams params{};
                params.parameters = writer.bufferSpan<Float4>(deviceParameters.get());
                params.output = writer.bufferSpan<Float4>(deviceOutput.get());
                params.lightCount = mode;
                auto encoded = writer.encode(params, kOpenPBRProbeABI, ParameterTransport::InlinePush);
                require(encoded, "Native parameters failed");
                require(gpu.commands->writeTimestamp(*timestamps, 0, PipelineStageBits::AllCommands),
                        "Timestamp begin failed");
                const MemoryBarrierDesc dependency{
                    .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}};
                for (uint32_t repeat = 0; repeat < 8; ++repeat) {
                    if (repeat != 0) {
                        require(gpu.commands->synchronize({.memory = {&dependency, 1}}), "Native WAW barrier failed");
                    }
                    require(kernels[side].dispatch(*gpu.commands, *encoded, lanes / 64), "Native dispatch failed");
                }
                require(gpu.commands->writeTimestamp(*timestamps, 1, PipelineStageBits::AllCommands),
                        "Timestamp end failed");
                if (block == 9) {
                    const MemoryBarrierDesc ready{.before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                                  .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                    require(gpu.commands->synchronize({.memory = {&ready, 1}}), "Readback visibility failed");
                    auto source = deviceOutput->slice(), destination = output.slice();
                    require(source, "Output source failed");
                    require(destination, "Readback destination failed");
                    require(gpu.commands->copyBuffer(*source, *destination), "Native readback copy failed");
                }
                require(gpu.submitAndWait(), "Native completion failed");
                std::array<TimestampQueryResult, 2> times;
                require(timestamps->readResults(0, times), "Timestamp read failed");
                require(times[0].available && times[1].available, "Unavailable timestamp");
                timing << mode << ',' << block << ',' << side << ',' << (block < 2) << ',' << context.enableValidation
                       << ",8," << timestamps->durationMilliseconds(times[0].value, times[1].value) / 8.0 << '\n';
                if (block == 9) {
                    output.invalidate();
                    const auto *data = static_cast<const Float4 *>(output.map());
                    require(data != nullptr, "Native readback failed");
                    results[side].assign(data, data + lanes * 8);
                    output.unmap();
                    saveArtifact(std::string(side == 0 ? "Vendor" : "Native") + "-" + std::to_string(mode) + ".bin",
                                 std::as_bytes(std::span<const Float4>(results[side])));
                }
            }
        }
        double maxScaledError = 0;
        uint32_t validSamples = 0, eventMask = 0;
        for (uint32_t i = 0; i < lanes * 8; ++i) {
            for (uint32_t c = 0; c < 4; ++c) {
                float a = results[0][i][c], b = results[1][i][c];
                require(std::isfinite(a) && std::isfinite(b), "Non-finite differential output at " + std::to_string(i));
                double error = std::abs(double(a) - b) / std::max(1.0, std::abs(double(a)));
                maxScaledError = std::max(maxScaledError, error);
                require(error <= 2e-4, "Native/vendor mismatch at " + std::to_string(i) + ": " + std::to_string(error));
            }
            if (i % 8 == 2) {
                require(results[0][i][3] == results[1][i][3], "Sample event mismatch");
                eventMask |= uint32_t(results[0][i][3]);
                validSamples += results[0][i][3] != 0;
            }
        }
        require(validSamples > 1000 && eventMask == 15, "Insufficient scattering event coverage");
        report << "mode=" << mode << " lanes=" << lanes << " variants=16 maxScaledError=" << maxScaledError
               << " validSamples=" << validSamples << " eventMask=" << eventMask << '\n';
    }
    return RHITestResult::pass(
        "Native Slang versus unchanged Adobe: 32768 cases, 16 material families, Eval/PDF/Sample/emission/volume");
}

class OpenPBRClosureTest : public RHITest
{
public:
    explicit OpenPBRClosureTest(bool lighting = false, bool native = false) : lighting_(lighting), native_(native)
    {
        name = native ? "material_openpbr_native_equivalence" : lighting ? "material_surface_lighting_framework" : "material_closure_openpbr_stages";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            std::string log;
            // This retained legacy preview entry has a separate resource ABI;
            // it shares Closure preparation but is not the production VBuffer.
            auto legacy = compileSlangShaderToSpirv({.moduleName = "Features/VisibilityBuffer/VisibilityBufferShading",
                .entryPointName = "visibilityBufferShadeMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, log);
            require(legacy, "Legacy visibility closure compile failed: " + log);
            std::atomic_uint validationErrors{0};
            bench::TestDevice device;
            require(bench::createTestDevice(context, {.applicationName = "OpenPBR closure stages",
                .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true,
                .validationSink = {[](void* target, const ValidationMessage& message) noexcept {
                    if ((message.severity == render::ValidationSeverity::Error) &&
                        (render::hasFlag(message.type, render::ValidationCategory::Validation))) {
                        ++*static_cast<std::atomic_uint*>(target);
                    }
                }, &validationErrors}}).transform([&](auto value) { device = std::move(value); }), "Device failed");
            ResourceRegistry registry;
            require(registry.initialize(*device), "Registry failed");
            const std::array<Float4, 2> factors{{{0.8f, 0.6f, 0.4f, 0.01f}, {0.4f, 0.7f, 0.9f, 0.02f}}};
            const std::array<Float4, 4> texels{{{1, 0.5f, 0.25f, 1}, {0.25f, 1, 0.5f, 1},
                {0.5f, 0.25f, 1, 1}, {1, 1, 1, 1}}};
            std::vector<Float4> parameterData(factors.begin(), factors.end());
            const auto appendLut = [&](const auto& values) {
                for (const auto value : values) { parameterData.push_back({float(value) * (1.0f / 65535.0f), 0, 0, 0}); }
            };
            appendLut(kLut0); appendLut(kLut1); appendLut(kLut2); appendLut(kLut3);
            appendLut(kLut4); appendLut(kLut5); appendLut(kLut6);
            require(parameterData.size() == 69666, "Vendor LUT dimensions changed");
            if (native_) { parameterData.insert(parameterData.end(), std::begin(kLtc), std::end(kLtc)); }
            std::unique_ptr<Buffer> parameters, upload, output, counters;
            const auto makeBuffer = [&](size_t bytes, MemoryLocation location, BufferUsageBits usage, auto& target) {
                require(device->createBuffer({.size = bytes, .usage = usage, .memoryLocation = location})
                    .transform([&](auto value) { target = std::move(value); }), "Buffer allocation failed");
            };
            makeBuffer(parameterData.size() * sizeof(Float4), MemoryLocation::HostUpload, BufferUsageBits::Storage | BufferUsageBits::TransferSource, parameters);
            makeBuffer(sizeof(texels), MemoryLocation::HostUpload, BufferUsageBits::TransferSource, upload);
            makeBuffer((native_ ? 32768 * 8 : lighting_ ? 192 * 128 * 3 : 1024 * 8) * sizeof(Float4), MemoryLocation::HostReadback, BufferUsageBits::Storage | BufferUsageBits::TransferDestination, output);
            makeBuffer(8 * sizeof(uint32_t), MemoryLocation::HostReadback, BufferUsageBits::Storage, counters);
            const auto write = [](Buffer& buffer, const void* data, size_t size) {
                auto* mapped = buffer.map();
                require(mapped != nullptr, "Upload mapping failed");
                std::memcpy(mapped, data, size); buffer.flush(); buffer.unmap();
            };
            write(*parameters, parameterData.data(), parameterData.size() * sizeof(Float4));
            write(*upload, texels.data(), sizeof(texels));
            std::unique_ptr<Texture> texture;
            std::unique_ptr<TextureView> view;
            require(device->createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
                .format = Format::RGBA32Sfloat, .width = 2, .height = 2})
                .transform([&](auto value) { texture = std::move(value); }), "Texture allocation failed");
            require(device->createTextureView(*texture, {.format = Format::RGBA32Sfloat})
                .transform([&](auto value) { view = std::move(value); }), "Texture view failed");
            {
                bench::GPUCommands gpu(*device->getQueue(QueueType::Graphics));
                require(gpu.initialize(*device), "Upload commands failed");
                const TextureBarrierDesc before{.texture = texture.get(), .oldLayout = TextureLayout::Undefined,
                    .newLayout = TextureLayout::TransferDestination, .before = {},
                    .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
                require(gpu.commands->synchronize({.textures = {&before, 1}}), "Upload barrier failed");
                require(upload->slice().and_then([&](const auto& slice) {
                    return gpu.commands->copyBufferToTexture({.texture = texture.get(), .buffer = slice, .width = 2, .height = 2});
                }), "Texture copy failed");
                const TextureBarrierDesc after{.texture = texture.get(), .oldLayout = TextureLayout::TransferDestination,
                    .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
                require(gpu.commands->synchronize({.textures = {&after, 1}}), "Read barrier failed");
                require(gpu.submitAndWait(), "Texture upload failed");
            }
            if (native_) {
                auto result = runNativeOpenPBR(context, *device, registry, *parameters, *output);
                require(validationErrors == 0, "Native OpenPBR validation errors");
                return result;
            }
            if (lighting_) {
                auto result = runSurfaceLighting(context, *device, *parameters, *output, *counters, *view);
                require(validationErrors == 0, "Lighting Vulkan validation errors");
                return result;
            }
            std::string shaderLog;
            auto shader = compileSlangShaderToSpirv({.moduleName = "OpenPBRClosureProbe",
                .entryPointName = "openPBRClosureProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
                {.enableDiskCache = false}, shaderLog);
            require(shader, "OpenPBR compile failed: " + shaderLog);
            ComputeKernel kernel;
            require(kernel.initialize(*device, {.spirv = shader->spirv,
                .parameters = parameterAbi<OpenPBRProbeParams>(kOpenPBRProbeABI, ParameterTransport::InlinePush)}, log), log);
            std::filesystem::create_directories(context.outputDirectory);
            std::ofstream report(context.outputDirectory / "OpenPBRClosureStages.txt");
            for (uint32_t lightCount : {1u, 8u}) {
                std::array<uint32_t, 5> counts{};
                write(*counters, counts.data(), sizeof(counts));
                bench::GPUCommands gpu(*device->getQueue(QueueType::Graphics));
                require(gpu.initialize(*device), "Dispatch commands failed");
                ParameterWriter writer(*device, registry);
                OpenPBRProbeParams params{writer.bufferSpan<Float4>(parameters.get()), writer.bufferSpan<Float4>(output.get()),
                    writer.sampledImageHandle(view.get()), writer.buffer(counters.get()), lightCount};
                auto encoded = writer.encode(params, kOpenPBRProbeABI, ParameterTransport::InlinePush);
                require(encoded, "Parameter encode failed");
                require(kernel.dispatch(*gpu.commands, *encoded, 16), "Dispatch failed");
                require(gpu.submitAndWait(), "GPU dispatch failed");
                output->invalidate(); counters->invalidate();
                const auto* countData = counters->map();
                require(countData != nullptr, "Counter readback failed");
                std::memcpy(counts.data(), countData, sizeof(counts)); counters->unmap();
                const std::array<uint32_t, 5> expectedCounts{1024, 8192, 2048, 1024, lightCount * 1024};
                require(counts == expectedCounts, "Material/texture reads grew with lighting or repeated preparation");
                const auto* mapped = static_cast<const Float4*>(output->map());
                require(mapped != nullptr, "Output mapping failed");
                std::vector<Float4> data(mapped, mapped + 1024 * 8);
                output->unmap();
                bench::readbackEvidence(context, "OpenPBR-" + std::to_string(lightCount) + "-lights.bin", std::span<const Float4>(data));
                uint32_t events = 0, invalid = 0, entering = 0, exiting = 0;
                float maxError = 0;
                for (uint32_t lane = 0; lane < 1024; ++lane) {
                    const auto base = lane * 8;
                    const auto variant = lane / 128;
                    for (uint32_t slot = 0; slot < 8; ++slot) {
                        for (float value : data[base + slot]) { require(std::isfinite(value), "Non-finite OpenPBR output"); }
                    }
                    for (uint32_t slot : {0u, 1u, 4u}) {
                        for (uint32_t c = 0; c < 3; ++c) { maxError = std::max(maxError, data[base + slot][c]); }
                    }
                    require(maxError <= 3e-4f, "OpenPBR native eval/sample/emission or f/pdf conversion differs: " + std::to_string(maxError));
                    require(data[base][3] == 0 && data[base + 5][3] == 0, "Unsupported Importance or material flags are nonzero");
                    const auto flags = uint32_t(data[base + 4][3]);
                    events |= flags;
                    invalid += data[base + 1][3] == 0;
                    require(data[base + 1][3] == data[base + 7][3], "Sample densities differ");
                    const float eta = data[base + 3][3];
                    if (flags & 2) {
                        const float expectedEta = variant == 6 ? 1.5f / 1.1f : 1.1f / 1.5f;
                        require(std::abs(eta - expectedEta) < 1e-5f, "Transmission eta is not eta_i / eta_t");
                        entering += variant != 6; exiting += variant == 6;
                    } else { require(eta == 1, "Reflection or failed sample eta differs from one"); }
                    // Probe parameters are already working RGB; texture flags
                    // declare linear Rec.709. Modulation occurs in that source basis.
                    auto sourceFactor = color::toLinearRec709({factors[lane & 1][0], factors[lane & 1][1], factors[lane & 1][2]});
                    for (uint32_t c = 0; c < 3; ++c) { sourceFactor[c] *= texels[lane & 3][c]; }
                    const auto workingBase = color::fromLinearRec709(sourceFactor);
                    for (uint32_t c = 0; c < 3; ++c) {
                        const float expectedBase = variant == 7 ? 0 : std::clamp(workingBase[c], 0.f, 1.f);
                        require(std::abs(data[base + 2][c] - expectedBase) < 1e-6f, "Program parameter/texture mapping differs");
                    }
                    require(std::abs(data[base + 3][0]) < 1e-6f &&
                        std::abs(data[base + 3][1] + 1 / std::sqrt(5.0f)) < 1e-6f &&
                        std::abs(data[base + 3][2] - 2 / std::sqrt(5.0f)) < 1e-6f, "Authored TBN or normal map changed");
                }
                report << "lights=" << lightCount << " parameterLoads=" << counts[0] << " textureRequests=" << counts[1]
                    << " textureLoads=" << counts[2] << " primaryPrepare=" << counts[3] << " directEval=" << counts[4]
                    << " maxError=" << maxError << " eventMask=" << events << " invalid=" << invalid
                    << " entering=" << entering << " exiting=" << exiting << '\n';
                // The current vendor implements even smooth glass as finite
                // GGX and emits Glossy, never Specular/delta. Do not claim delta
                // transport coverage from the 0.001-roughness material.
                require(events == 15 && invalid > 0 && entering > 0 && exiting > 0,
                    "Probe did not exercise reflection/transmission/diffuse/glossy/invalid and both IOR sides; mask=" +
                    std::to_string(events) + " invalid=" + std::to_string(invalid) + " entering=" +
                    std::to_string(entering) + " exiting=" + std::to_string(exiting));
            }
            runOpenPBRColorSlots(context, *device, registry, *parameters, *output, *counters, *view);
            runOpenPBRTextureGuard(context, *device, registry, *parameters, *output, *counters, *view);
            runOpenPBRTerrainLayers(context, *device, registry, *output, *counters);
            require(validationErrors == 0, "Vulkan validation errors");
            return RHITestResult::pass("Shared production OpenPBR program; 1/8 lights, vendor equivalence, 64 color-slot, 96 texture-guard and 5 terrain blend cases");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
private:
    bool lighting_;
    bool native_;
};
METALLIC_REGISTER_RHI_TEST(OpenPBRClosureTest);
class NativeOpenPBRTest final : public OpenPBRClosureTest
{
public:
    NativeOpenPBRTest() : OpenPBRClosureTest(false, true) {}
};
METALLIC_REGISTER_RHI_TEST(NativeOpenPBRTest);
class SurfaceLightingTest final : public OpenPBRClosureTest
{
public:
    SurfaceLightingTest() : OpenPBRClosureTest(true) {}
};
METALLIC_REGISTER_RHI_TEST(SurfaceLightingTest);
} // namespace openpbr_closure_tests
} // namespace
} // namespace metallic::tests
