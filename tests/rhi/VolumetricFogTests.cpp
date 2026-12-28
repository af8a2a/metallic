#include "RHITest.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "harness/Fixtures.h"
#include "harness/ValidationRecorder.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Environment/VolumetricFogParameters.h"
#include "Runtime/Render/Environment/LocalFogVolumePacking.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenHeightFog.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/ClusterLightGrid.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshCards.h"
#include "Runtime/Scene/MeshDistanceField.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace metallic::tests {
namespace {
using namespace render;

constexpr uint32_t kWidth = 128, kHeight = 96, kTile = 16, kX = 8, kY = 6, kZ = 64;
constexpr double kNearCm = 5.0, kMaxCm = 6000.0, kDistribution = 32.0, kExtinction = 0.45 / 1000.0 * 0.5;
constexpr double kFirstCm = kNearCm + 9.5;
const double kO = (kMaxCm - kFirstCm * std::exp2(kZ / kDistribution)) / (kMaxCm - kFirstCm);
const double kB = (1.0 - kO) / kFirstCm;

template<typename T>
T checked(Result<T> result, std::string_view label)
{
    if (!result) { throw std::runtime_error(std::string(label) + ": " + resultToString(result)); }
    if constexpr (!std::is_void_v<T>) { return std::move(*result); }
}

struct FogTestImage {
    std::unique_ptr<Texture> texture;
    std::unique_ptr<TextureView> view;
    ResourceState state = ResourceState::Undefined;

    void transition(CommandBuffer& commands, ResourceState next)
    {
        const TextureBarrierDesc barrier{.texture = texture.get(),
            .oldLayout = textureLayoutForResourceState(state), .newLayout = textureLayoutForResourceState(next),
            .before = resourceSyncScope(state, PipelineStageBits::ComputeShader),
            .after = resourceSyncScope(next, PipelineStageBits::ComputeShader)};
        checked(commands.synchronize({.textures = {&barrier, 1}}), "transition fog test image");
        state = next;
    }
};

// Independent homogeneous Beer solution from the front boundary to each slice
// center. The oblique camera ray is longer than its axial view depth.
double transmittanceAt(int x, int y, int z)
{
    const double ndcX = 2.0 * (x + 0.5) / kX - 1.0;
    const double ndcY = (1.0 - 2.0 * (y + 0.5) / kY) * kHeight / kWidth;
    const double sliceCm = (std::exp2((z + 0.5) / kDistribution) - kO) / kB;
    return std::exp(-kExtinction * (sliceCm - kFirstCm) * std::sqrt(1 + ndcX * ndcX + ndcY * ndcY));
}

double compositeReference(int x, int y, double planeCm)
{
    const double cx = std::min(x + 0.5, double(kWidth - (kTile / 2 + 1))) / kTile - 0.5;
    const double cy = std::min(y + 0.5, double(kHeight - (kTile / 2 + 1))) / kTile - 0.5;
    const double cz = std::log2(planeCm * kB + kO) * kDistribution - 0.5;
    const int x0 = int(std::floor(cx)), y0 = int(std::floor(cy)), z0 = int(std::floor(cz));
    double value = 0;
    for (int dz = 0; dz <= 1; ++dz) {
        for (int dy = 0; dy <= 1; ++dy) {
            for (int dx = 0; dx <= 1; ++dx) {
                value += transmittanceAt(std::clamp(x0 + dx, 0, int(kX - 1)),
                    std::clamp(y0 + dy, 0, int(kY - 1)), std::clamp(z0 + dz, 0, int(kZ - 1))) *
                    (dx ? cx - x0 : 1 - (cx - x0)) * (dy ? cy - y0 : 1 - (cy - y0)) *
                    (dz ? cz - z0 : 1 - (cz - z0));
            }
        }
    }
    return value;
}

float decodeHalf(uint16_t value)
{
    const int exponent = (value >> 10) & 31;
    const int mantissa = value & 1023;
    if (exponent == 31) { return std::numeric_limits<float>::infinity(); }
    const float magnitude = exponent == 0 ? std::ldexp(float(mantissa), -24) :
        std::ldexp(float(1024 + mantissa), exponent - 25);
    return (value & 0x8000u) ? -magnitude : magnitude;
}

class VolumetricFogTransportTest final : public RHITest
{
public:
    VolumetricFogTransportTest()
    {
        name = "volumetric_fog_homogeneous_transport";
        type = RHITestType::Rendering;
    }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"environment.volumetric_fog.transport"}, bench::Layer::Core,
            "binding", "binding", {"transmittance.json"});
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::ValidationRecorder validation;
        try {
            auto created = bench::createTestDevice(context, {.applicationName = "Volumetric fog homogeneous transport",
                .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true, .validationSink = validation.sink()});
            if (hasError(created, Error::Unsupported)) { return RHITestResult::skip("Requires bindless Vulkan compute"); }
            auto device = checked(std::move(created), "create device");
            auto registry = checked(ResourceRegistry::forDevice(*device), "resource registry");
            std::array<ComputeKernel, 4> kernels;
            const std::array entries{"materialSetup", "lightScattering", "finalIntegration", "compositeFog"};
            for (size_t i = 0; i < entries.size(); ++i) {
                std::string log;
                auto compiled = ShaderRegistry::instance().getComputeKernel(*device, {
                    .moduleName = "Features/Environment/VolumetricFog", .entryPointName = entries[i],
                    .searchPath = PROJECT_SOURCE_DIR "/Shaders"}, {.parameters = parameterAbi<VolumetricFogParams>(kVolumetricFogABI),
                    .debugName = entries[i]}, kernels[i], log);
                if (!compiled) { return RHITestResult::fail(std::string(entries[i]) + ": " + log + " " + resultToString(compiled)); }
            }
            const auto makeImage = [&](Format format, bool volume, TextureUsageBits usage) {
                FogTestImage image;
                image.texture = checked(device->createTexture({.type = volume ? TextureType::Texture3D : TextureType::Texture2D,
                    .usage = usage, .format = format, .width = volume ? kX : kWidth, .height = volume ? kY : kHeight,
                    .depth = volume ? kZ : 1}), "create fog image");
                image.view = checked(device->createTextureView(*image.texture, {.format = format}), "create fog view");
                return image;
            };
            const auto volumeUsage = TextureUsageBits::Sampled | TextureUsageBits::Storage;
            auto material = makeImage(Format::RGBA16Sfloat, true, volumeUsage);
            auto scattering = makeImage(Format::RGBA16Sfloat, true, volumeUsage | TextureUsageBits::TransferSource);
            auto integrated = makeImage(Format::RGBA16Sfloat, true, volumeUsage | TextureUsageBits::TransferSource);
            auto depth = makeImage(Format::R32Sfloat, false, TextureUsageBits::Sampled | TextureUsageBits::TransferDestination);
            auto source = makeImage(Format::RGBA32Sfloat, false, TextureUsageBits::Sampled | TextureUsageBits::TransferDestination);
            auto output = makeImage(Format::RGBA32Sfloat, false, TextureUsageBits::Storage | TextureUsageBits::TransferSource);
            const auto giUsage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination;
            auto giAmbient = makeImage(Format::RGBA16Sfloat, true, giUsage);
            auto giDirectional = makeImage(Format::RGBA16Sfloat, true, giUsage);
            constexpr std::array<float, 3> ambient{2.0f, 1.0f, 0.5f}, directional{1.25f, -0.75f, 0.5f};
            constexpr std::array<float, 2> phaseG{-0.7f, 0.7f};
            constexpr uint64_t planeBytes = kWidth * kHeight * 4 * sizeof(float);
            constexpr uint64_t volumeBytes = kX * kY * kZ * 4 * sizeof(uint16_t);
            constexpr uint64_t sliceBytes = volumeBytes / kZ;
            const std::array<float, 3> planes{10.0f, 20.0f, 40.0f};
            const uint64_t giOffset = planes.size() * planeBytes + volumeBytes;
            auto readback = checked(device->createBuffer({.size = giOffset + phaseG.size() * sliceBytes,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}), "readback");
            ParameterWriter writer(*device, *registry);
            VolumetricFogParams p{};
            p.current.center[2] = -1.0f;
            p.current.upProjection[1] = 1.0f;
            p.current.viewport[0] = float(kWidth) / kHeight;
            p.current.viewport[1] = float(kWidth);
            p.current.viewport[2] = float(kHeight);
            p.current.viewport[3] = 2.0f * std::atan(float(kHeight) / kWidth); // 90 degree horizontal FOV
            p.current.clipOrtho[0] = float(kNearCm / 100.0);
            p.current.clipOrtho[1] = 1000.0f;
            p.previous = p.current;
            p.gridZ = {float(kB), float(kO), float(kDistribution), 0};
            p.grid = {kX, kY, kZ, kTile};
            p.fogLayer0[0] = 0.45f / 1000.0f;
            p.albedoExtinction[3] = 1.0f;
            p.lightDirectionPhase[2] = -1.0f;
            p.distances[1] = 1.0e8f;
            p.materialOut = writer.storageImageHandle(material.view.get());
            p.scatteringOut = writer.storageImageHandle(scattering.view.get());
            p.integratedOut = writer.storageImageHandle(integrated.view.get());
            p.colorOut = writer.storageImageHandle(output.view.get());
            p.material = writer.sampledImageHandle(material.view.get());
            p.scattering = writer.sampledImageHandle(scattering.view.get());
            p.integrated = writer.sampledImageHandle(integrated.view.get());
            p.depth = writer.sampledImageHandle(depth.view.get());
            p.sceneColor = writer.sampledImageHandle(source.view.get());
            p.sampler = writer.samplerHandle({});
            auto unlit = checked(writer.encode(p, kVolumetricFogABI), "encode unlit parameters");
            p.albedoExtinction = {1.0f, 0.5f, 0.0f, 1.0f};
            p.lightColorIntensity = {4.0f * std::numbers::pi_v<float>, 4.0f * std::numbers::pi_v<float>,
                4.0f * std::numbers::pi_v<float>, 1.0f};
            auto lit = checked(writer.encode(p, kVolumetricFogABI), "encode lit parameters");
            bench::GPUCommands gpu(*device->getQueue(QueueType::Graphics));
            checked(gpu.initialize(*device), "begin");
            auto& commands = *gpu.commands;
            const auto recordVolume = [&](const EncodedParameters& params) {
                material.transition(commands, ResourceState::General);
                checked(kernels[0].dispatch(commands, params, 2, 2, 16), "material");
                material.transition(commands, ResourceState::ShaderRead);
                scattering.transition(commands, ResourceState::General);
                checked(kernels[1].dispatch(commands, params, 2, 2, 16), "scattering");
                scattering.transition(commands, ResourceState::ShaderRead);
                integrated.transition(commands, ResourceState::General);
                checked(kernels[2].dispatch(commands, params, 1, 1, 1), "integration");
            };
            recordVolume(unlit);
            integrated.transition(commands, ResourceState::ShaderRead);
            source.transition(commands, ResourceState::TransferDestination);
            checked(commands.clearColorTexture(*source.texture, TextureLayout::TransferDestination, {1, 1, 1, 1}), "clear source");
            source.transition(commands, ResourceState::ShaderRead);
            for (size_t i = 0; i < planes.size(); ++i) {
                const float nearZ = p.current.clipOrtho[0], farZ = p.current.clipOrtho[1];
                const float deviceZ = nearZ * (farZ - planes[i]) / (planes[i] * (farZ - nearZ));
                depth.transition(commands, ResourceState::TransferDestination);
                checked(commands.clearColorTexture(*depth.texture, TextureLayout::TransferDestination, {deviceZ, 0, 0, 0}), "clear plane depth");
                depth.transition(commands, ResourceState::ShaderRead);
                output.transition(commands, ResourceState::General);
                checked(kernels[3].dispatch(commands, unlit, kWidth / 8, kHeight / 8, 1), "composite");
                output.transition(commands, ResourceState::TransferSource);
                checked(commands.copyTextureToBuffer({.texture = output.texture.get(),
                    .buffer = checked(readback->slice({i * planeBytes, planeBytes}), "plane range"), .width = kWidth,
                    .height = kHeight}), "read plane");
            }
            recordVolume(lit);
            integrated.transition(commands, ResourceState::TransferSource);
            checked(commands.copyTextureToBuffer({.texture = integrated.texture.get(),
                .buffer = checked(readback->slice({planes.size() * planeBytes, volumeBytes}), "volume range"),
                .width = kX, .height = kY, .depth = kZ}), "read integrated volume");
            const auto clearSH = [&](FogTestImage& image, const std::array<float, 3>& rgb) {
                image.transition(commands, ResourceState::TransferDestination);
                checked(commands.clearColorTexture(*image.texture, TextureLayout::TransferDestination,
                    {rgb[0], rgb[1], rgb[2], 0}), "initialize Lumen coefficients");
                image.transition(commands, ResourceState::ShaderRead);
            };
            clearSH(giAmbient, ambient);
            clearSH(giDirectional, directional);
            p.lightColorIntensity = {};
            p.indirectLight.ambient = writer.sampledImageHandle(giAmbient.view.get());
            p.indirectLight.directional = writer.sampledImageHandle(giDirectional.view.get());
            p.indirectLight.gridZ = {0.01f, 1.0f, 4.0f, float(kZ)};
            p.indirectLight.textureDepth = float(kZ);
            for (size_t i = 0; i < phaseG.size(); ++i) {
                p.lightDirectionPhase[3] = phaseG[i];
                const auto params = checked(writer.encode(p, kVolumetricFogABI), "encode directional fog GI");
                scattering.transition(commands, ResourceState::General);
                checked(kernels[1].dispatch(commands, params, 2, 2, 1), "fog GI scattering");
                scattering.transition(commands, ResourceState::TransferSource);
                checked(commands.copyTextureToBuffer({.texture = scattering.texture.get(),
                    .buffer = checked(readback->slice({giOffset + i * sliceBytes, sliceBytes}), "GI slice range"),
                    .width = kX, .height = kY, .depth = 1}), "read directional scattering slice");
            }
            const BufferBarrierDesc host{.buffer = readback.get(), .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}};
            checked(commands.synchronize({.buffers = {&host, 1}}), "make readback visible");
            checked(gpu.submitAndWait(), "submit");
            readback->invalidate();
            const auto* pixels = static_cast<const float*>(readback->map());
            if (!pixels) { return RHITestResult::fail("Could not map fog readback"); }
            bench::Json observations = bench::Json::array();
            double maxError = 0;
            const auto compare = [&](double actual, double expected) {
                maxError = std::isfinite(actual) ? std::max(maxError, std::abs(actual - expected)) :
                    std::numeric_limits<double>::infinity();
            };
            constexpr std::array<std::array<int, 2>, 3> samples{{{64, 48}, {30, 24}, {6, 8}}};
            for (size_t i = 0; i < planes.size(); ++i) {
                for (const auto& [x, y] : samples) {
                    const float* pixel = pixels + 4 * (i * kWidth * kHeight + y * kWidth + x);
                    const double expected = compositeReference(x, y, planes[i] * 100.0);
                    for (int c = 0; c < 3; ++c) { compare(pixel[c], expected); }
                    compare(pixel[3], 1.0);
                    observations.push_back({{"planeMeters", planes[i]}, {"x", x}, {"y", y},
                        {"transmittance", pixel[0]}, {"reference", expected}});
                }
            }
            const auto* volume = reinterpret_cast<const uint16_t*>(pixels + planes.size() * kWidth * kHeight * 4);
            for (int z = 0; z < int(kZ); ++z) {
                for (int y = 0; y < int(kY); ++y) {
                    for (int x = 0; x < int(kX); ++x) {
                        const uint16_t* voxel = volume + 4 * ((z * kY + y) * kX + x);
                        const double t = transmittanceAt(x, y, z);
                        compare(decodeHalf(voxel[0]), 1.0 - t);
                        compare(decodeHalf(voxel[1]), 0.5 * (1.0 - t));
                        compare(decodeHalf(voxel[2]), 0.0);
                        compare(decodeHalf(voxel[3]), t);
                    }
                }
            }
            // Camera looks down Metallic -Z (UE +X). The encoded first-order
            // coefficients multiply UE Y, Z, X, equal here to ray.x, ray.y, -ray.z.
            double maxPhaseError = 0;
            const double luminance = color::luminance(ambient);
            const auto* gi = volume + volumeBytes / sizeof(uint16_t);
            for (size_t i = 0; i < phaseG.size(); ++i) {
                for (uint32_t y = 0; y < kY; ++y) {
                    for (uint32_t x = 0; x < kX; ++x) {
                        const double dx = 2.0 * (x + 0.5) / kX - 1.0;
                        const double dy = (1.0 - 2.0 * (y + 0.5) / kY) * kHeight / kWidth;
                        const double moment = (directional[0] * dx + directional[1] * dy + directional[2]) /
                            std::sqrt(1.0 + dx * dx + dy * dy);
                        const auto* voxel = gi + 4 * ((i * kY + y) * kX + x);
                        for (size_t c = 0; c < ambient.size(); ++c) {
                            const double expected = p.albedoExtinction[c] * std::max(0.0,
                                ambient[c] + phaseG[i] * moment * ambient[c] / (luminance + 0.00001));
                            const double actual = decodeHalf(voxel[c]) / kExtinction;
                            maxPhaseError = std::max(maxPhaseError, std::abs(actual - expected));
                        }
                    }
                }
            }
            readback->unmap();
            if (maxPhaseError > 0.003) {
                return RHITestResult::fail("Fog GI rotated HG SH mismatch, max error " + std::to_string(maxPhaseError));
            }
            std::ofstream(context.outputDirectory / "transmittance.json") << observations.dump(2);
            if (context.evidence) { context.evidence->json("transmittance.json", observations); }
            if (validation.failed() || maxError > 0.0015) {
                return RHITestResult::fail("Fog volume/scene-color transport max absolute error " + std::to_string(maxError) +
                    ", validation errors " + std::to_string(validation.failed()));
            }
            return RHITestResult::pass("Three depth planes and 3,072 lit froxels match homogeneous transport, max error " +
                std::to_string(maxError) + "; 96 signed-phase SH samples, max error " + std::to_string(maxPhaseError));
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VolumetricFogTransportTest);

class LocalFogVolumePackingTest final : public RHITest
{
public:
    LocalFogVolumePackingTest()
    {
        name = "local_fog_volume_view_packing";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext&) override
    {
        std::vector<environment::LocalFogVolume> volumes(37);
        for (size_t i = 0; i < volumes.size(); ++i) { volumes[i].centerMeters[0] = float(i); }
        volumes[0].sortPriority = -127;
        volumes[34].sortPriority = 127;
        volumes[35].enabled = false;
        volumes[36].radialExtinction = volumes[36].heightExtinction = 0.0f;
        volumes[34].rotationDegrees = {90, 90, 90};
        auto packed = packLocalFogVolumes(volumes, {});
        if (packed.size() != 32) { return RHITestResult::fail("Expected 32 local spheres"); }
        for (size_t i = 0; i < 32; ++i) {
            const float x = std::bit_cast<float>(packed[i][0][0]) * 0.01f;
            if (x != (i == 31 ? 34 : 31 - i)) { return RHITestResult::fail("Incorrect priority/distance cap"); }
        }
        // Applying X,Y,Z quarter turns maps local +X to world -Z, +Y to
        // +Y and +Z to +X. In the packed Z-up basis these rows are (0,-1,0)
        // and (1,0,0), whose cross gives the shader's third row.
        const auto& rot = packed.back()[1];
        const std::array<double, 6> rows{decodeHalf(uint16_t(rot[0])), decodeHalf(uint16_t(rot[0] >> 16)),
            decodeHalf(uint16_t(rot[1])), decodeHalf(uint16_t(rot[1] >> 16)),
            decodeHalf(uint16_t(rot[2])), decodeHalf(uint16_t(rot[2] >> 16))};
        constexpr std::array<double, 6> expected{0, -1, 0, 1, 0, 0};
        for (size_t i = 0; i < rows.size(); ++i) {
            if (std::abs(rows[i] - expected[i]) > 0.00001) { return RHITestResult::fail("Incorrect packed XYZ rotation"); }
        }
        return RHITestResult::pass("Verified per-view sorting/cap, empty volumes and inverse basis packing");
    }
};

METALLIC_REGISTER_RHI_TEST(LocalFogVolumePackingTest);

class VolumetricFogToggleTest final : public RHITest
{
public:
    VolumetricFogToggleTest()
    {
        name = "volumetric_fog_graph_toggle";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto& caps = context.device.capabilities();
            if (!caps.meshShader || !caps.taskShader || !caps.geometryShader || !caps.bindlessDescriptorHeap) {
                return RHITestResult::skip("The Cornell visibility-buffer graph requires --rhi-realtime");
            }
            scene::SceneDocument document;
            const auto path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/CornellBox.metallic_scene.json";
            if (!document.load(path)) { return RHITestResult::fail("Load Cornell box: " + document.documentWarning() + document.lastLoadResult().error); }
            RenderWorld world;
            world.setScene(&document);
            auto environment = document.worldEnvironment();
            environment.volumetricFog.enabled = true;
            environment.volumetricFog.density = 0.45f;
            environment.volumetricFog.emissive = float3(1.0f, 0.25f, 0.0f);
            RenderGraph graph;
            graph.addNode("VisibilityBufferPass", "VBuffer", {{"initialLoad", true}, {"enableClusterRtx", false}});
            graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"outputLinear", true}});
            graph.addNode("VolumetricFogPass", "Fog", {{"localFogVolumes", true}, {"localFogStartDistanceMeters", 0.1},
                {"conservativeDepth", false}, {"jitter", false}});
            graph.addNode("VolumetricFogCompositePass", "Composite");
            for (auto field : {"visibility", "rasterInfo", "domain", "depth"}) {
                graph.addEdge(std::string("VBuffer.") + field, std::string("Deferred.") + field);
            }
            graph.addEdge("VBuffer.depth", "Fog.depth");
            graph.addEdge("VBuffer.rasterInfo", "Fog.rasterInfo");
            graph.addEdge("Deferred.color", "Composite.sceneColor");
            graph.addEdge("VBuffer.depth", "Composite.depth");
            graph.addEdge("Fog.integrated", "Composite.integrated");
            graph.addEdge("Fog.view", "Composite.view");
            const std::array outputs{"Deferred.color", "Composite.color", "Fog.integrated", "Fog.localFogTiles"};
            for (auto name : outputs) { graph.markOutput(name); }
            constexpr uint32_t width = 289, height = 65;
            constexpr uint64_t imageBytes = width * height * 16, volumeBytes = 19 * 5 * 64 * 8, tileBytes = 3 * 33;
            const std::array<uint64_t, 4> sizes{imageBytes, imageBytes, volumeBytes, tileBytes};
            auto readback = checked(context.device.createBuffer({.size = 2 * imageBytes + volumeBytes + tileBytes,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}), "allocate readback");
            RenderView view;
            view.setRenderResolution(width, height);
            view.setCamera({.eye = {0, 1, 5}, .center = {0, 1, 4}, .orthoHeight = 2.0f, .orthographic = true});
            RenderGraphExecutor executor;
            executor.bindRenderView(&view);
            executor.bindRenderWorld(&world);
            std::string log;
            const auto errors = context.validationMessageCount ? context.validationMessageCount->load() : 0;
            if (!executor.compile(context.device, graph, width, height, log)) { return RHITestResult::fail(log); }
            std::vector<std::byte> baseline;
            double clearSunScattering = 0.0;
            for (int frame = 0; frame < 6; ++frame) {
                const bool enabled = frame != 3;
                const bool hasSphere = frame == 1;
                environment.volumetricFog.enabled = enabled;
                environment.volumetricFog.localVolumes.clear();
                if (frame >= 4) {
                    environment.source = environment::EnvironmentSource::PhysicalAtmosphere;
                    environment.sun.enabled = true;
                    environment.sun.direction = {0, -1, 0};
                    environment.volumetricFog.emissive = {};
                    environment.volumetricFog.skyLightVolumetricScatteringIntensity = 0;
                    environment.weather.cloudEnabled = frame == 5;
                    environment.weather.cloudCoverage = 1.0f;
                    environment.weather.cloudDensity = 0.75f;
                    environment.weather.noiseSeed = 27;
                }
                if (hasSphere) {
                    // Pixel x=128 separates the first two tiles; the last tile has only 33 pixels.
                    environment.volumetricFog.localVolumes.push_back({.centerMeters = {-0.508f, 1, 0}, .radiusMeters = 1,
                        .heightFalloff = 1, .emissive = {1, 0.25f, 0}});
                }
                if (!world.setWorldEnvironment(environment)) { return RHITestResult::fail("Toggle failed"); }
                checked(executor.execute({.graphicsQueue = &context.graphicsQueue}), "execute fog graph");
                checked(executor.waitForSubmittedWork(), "wait for fog graph");
                bench::GPUCommands capture(context.graphicsQueue);
                checked(capture.initialize(context.device), "begin fog capture");
                uint64_t offset = 0;
                for (size_t i = 0; i < outputs.size(); ++i) {
                    auto& resource = *executor.outputResource(outputs[i]);
                    checked(executor.transitionOutput(*capture.commands, outputs[i], ResourceState::TransferSource), "prepare graph readback");
                    checked(capture.commands->copyTextureToBuffer({.texture = resource.texture,
                        .buffer = checked(readback->slice({offset, sizes[i]}), "readback range"),
                        .width = resource.desc.width, .height = resource.desc.height, .depth = resource.desc.depth,
                        .layerCount = resource.desc.layerCount}), "read graph output");
                    offset += sizes[i];
                }
                const BufferBarrierDesc host{.buffer = readback.get(), .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::Host, AccessBits::HostRead}};
                checked(capture.commands->synchronize({.buffers = {&host, 1}}), "publish readback");
                checked(capture.submitAndWait(), "submit fog capture");
                readback->invalidate();
                const auto* bytes = static_cast<const std::byte*>(readback->map());
                if (!bytes) { return RHITestResult::fail("Cannot map fog graph readback"); }
                const bool sameColor = std::memcmp(bytes, bytes + imageBytes, imageBytes) == 0;
                const uint16_t* volume = reinterpret_cast<const uint16_t*>(bytes + 2 * imageBytes);
                const auto* integrated = bytes + 2 * imageBytes;
                const auto* tiles = reinterpret_cast<const uint8_t*>(integrated + volumeBytes);
                const bool tilesMatch = hasSphere ? tiles[0] == 1 && tiles[1] == 1 && tiles[2] == 0 && tiles[3] == 0 && tiles[4] == 0 :
                    std::all_of(tiles, tiles + tileBytes, [](uint8_t value) { return value == 0; });
                if (!frame) { baseline.assign(integrated, integrated + volumeBytes); }
                const bool sameMedium = std::memcmp(integrated, baseline.data(), volumeBytes) == 0;
                constexpr std::array<uint16_t, 4> identity{0, 0, 0, 0x3c00};
                size_t mediumCount = 0;
                double redScattering = 0.0;
                for (size_t i = 0; i < volumeBytes / 8; ++i) {
                    mediumCount += !std::equal(identity.begin(), identity.end(), volume + 4 * i);
                    if (frame >= 4) { redScattering += decodeHalf(volume[4 * i]); }
                }
                readback->unmap();
                if (frame == 4) { clearSunScattering = redScattering; }
                if (frame == 5 && !(redScattering > 0.0 && redScattering < clearSunScattering)) {
                    return RHITestResult::fail("Cloud shadows did not attenuate physical sunlight in the fog volume");
                }
                if (!tilesMatch || (frame == 1 && sameMedium) || (frame == 2 && !sameMedium)) {
                    return RHITestResult::fail("Unexpected tile culling or stale local fog history on frame " + std::to_string(frame));
                }
                if (enabled == sameColor || (mediumCount != 0) != enabled) {
                    return RHITestResult::fail("Fog toggle color/volume mismatch, enabled=" + std::to_string(enabled) +
                        " equalColor=" + std::to_string(sameColor) + " nonIdentityVoxels=" + std::to_string(mediumCount));
                }
            }
            if (context.validationMessageCount && context.validationMessageCount->load() != errors) {
                return RHITestResult::fail("Vulkan validation reported a fog graph error");
            }
            return RHITestResult::pass("Verified tile boundary, empty tile lists, exact local history removal and disabled HDR passthrough");
        } catch (const std::exception& e) { return RHITestResult::fail(e.what()); }
    }
};

METALLIC_REGISTER_RHI_TEST(VolumetricFogToggleTest);

std::filesystem::path writeDirectionalShadowStabilityScene(const std::filesystem::path& directory)
{
    std::filesystem::create_directories(directory);
    // Two opaque double-sided quads:
    // 1) Back sunlit wall at z = -13.93 m (sits at depthSlice ~24.25 for near=0.05m, far=60m, slices=64,
    //    so without depth clamping 3 of 4 stratified taps in slice 24 start behind the wall and self-shadow).
    // 2) Overhead shadow caster at y = 5.5 m (strictly above the 40-deg perspective frustum up to z=-13.93 m),
    //    spanning x in [-25, 0.72] and z in [-13.5, 2.0], casting a sharp directional shadow across the left
    //    half and splitting froxel column x=4 to produce fractional 4-tap stratified shadow visibility.
    constexpr std::array<float, 36> vertices{
        // Back wall (z = -13.93)
        -30.0f, -20.0f, -13.93f,   30.0f, -20.0f, -13.93f,   30.0f,  20.0f, -13.93f,
        -30.0f, -20.0f, -13.93f,   30.0f,  20.0f, -13.93f,  -30.0f,  20.0f, -13.93f,
        // Overhead ridge blocker (y = 5.5, x in [-25.0, 0.72], z in [-13.5, 2.0])
        -25.0f,   5.5f, -13.5f,     0.72f,  5.5f, -13.5f,     0.72f,  5.5f,   2.0f,
        -25.0f,   5.5f, -13.5f,     0.72f,  5.5f,   2.0f,   -25.0f,   5.5f,   2.0f,
    };
    std::ofstream binary(directory / "fog_shadow_scene.bin", std::ios::binary);
    binary.write(reinterpret_cast<const char*>(vertices.data()), sizeof(vertices));
    std::ofstream gltf(directory / "fog_shadow_scene.gltf");
    gltf << R"json({
        "asset":{"version":"2.0"},
        "scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "materials":[{"doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.8,0.8,0.8,1],"roughnessFactor":0.9,"metallicFactor":0.0}}],
        "buffers":[{"uri":"fog_shadow_scene.bin","byteLength":144}],
        "bufferViews":[{"buffer":0,"byteLength":144}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":12,"type":"VEC3",
            "min":[-30.0,-20.0,-13.93],"max":[30.0,20.0,2.0]}]
    })json";
    const auto path = directory / "fog_shadow_scene.metallic_scene.json";
    std::ofstream document(path);
    document << R"json({"version":4,"nodes":[],"sources":[{"id":"fog_shadow_scene","path":"fog_shadow_scene.gltf"}],
        "world":{"environment":{"enabled":false,"visible":false,"sun":{"enabled":false},"moon":{"enabled":false}},
            "lighting":{"autoExposure":{"enabled":false},"exposureEV100":0,"lights":[]}}})json";
    if (!binary || !gltf || !document) { throw std::runtime_error("Could not write directional fog shadow test scene"); }
    return path;
}

class VolumetricFogDirectionalShadowStabilityTest final : public RHITest
{
public:
    VolumetricFogDirectionalShadowStabilityTest()
    {
        name = "volumetric_fog_directional_shadow_stability";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            bench::ValidationRecorder validation;
            auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
                context.enableValidation, true, false, context.enableValidation, validation.sink()));
            if (hasError(created, Error::Unsupported)) {
                return RHITestResult::skip("Ray-query Vulkan device is unavailable");
            }
            if (!created) {
                return RHITestResult::fail("Failed to create ray-query device for VolumetricFogDirectionalShadowStabilityTest");
            }
            std::unique_ptr<Device> device = std::move(*created);
            const auto& caps = device->capabilities();
            if (!caps.meshShader || !caps.taskShader || !caps.geometryShader || !caps.bindlessDescriptorHeap ||
                !caps.rayQuery || !caps.rayTracingAccelerationStructure) {
                return RHITestResult::skip("Volumetric fog ray-traced shadow test requires mesh/task/bindless, rayQuery, and RTAS");
            }
            Queue* graphicsQueue = device->getQueue(QueueType::Graphics);
            if (!graphicsQueue) {
                return RHITestResult::fail("Missing graphics queue on ray-query device");
            }

            const auto directory = context.outputDirectory / "fog-directional-shadow-stability";
            scene::SceneDocument document;
            if (!document.load(writeDirectionalShadowStabilityScene(directory))) {
                return RHITestResult::fail(document.documentWarning() + document.lastLoadResult().error);
            }

            RenderWorld world;
            world.setScene(&document);
            auto env = document.worldEnvironment();
            env.source = environment::EnvironmentSource::PhysicalAtmosphere;
            env.sun.enabled = true;
            // Light travels down and toward -Z, so shadow rays shoot toward (0, +0.5, +0.8660254).
            env.sun.direction = {0.0f, -0.5f, -0.8660254f};
            env.moon.enabled = false;
            env.volumetricFog.enabled = true;
            env.volumetricFog.density = 0.45f;
            env.volumetricFog.heightFalloff = 0.0f;
            env.volumetricFog.scatteringDistribution = 0.25f;
            env.volumetricFog.directionalScatteringIntensity = 1.0f;
            env.volumetricFog.skyLightVolumetricScatteringIntensity = 0.0f;
            env.volumetricFog.startDistanceMeters = 0.0f;
            env.volumetricFog.distanceMeters = 60.0f;
            if (!world.setWorldEnvironment(env)) {
                return RHITestResult::fail("Failed to configure volumetric fog shadow test environment");
            }

            constexpr uint32_t width = kWidth, height = kHeight;
            RenderView view;
            view.setRenderResolution(width, height);
            view.setTemporalJitter(false);
            if (!view.setCamera({.eye = {0.0f, 0.0f, 0.0f}, .center = {0.0f, 0.0f, -1.0f}, .up = {0.0f, 1.0f, 0.0f},
                    .fovDegrees = 40.0f, .nearPlane = 0.05f, .farPlane = 100.0f, .orthographic = false})) {
                return RHITestResult::fail("Failed to configure volumetric fog shadow test camera");
            }

            RenderGraph graph;
            graph.addNode("VisibilityBufferPass", "VBuffer", {
                {"initialLoad", true}, {"enableClusterRtx", true}, {"autoLod", false},
                {"instanceFrustumCull", false}, {"instanceHzbCull", false},
                {"meshletFrustumCull", false}, {"meshletNormalConeCull", false},
                {"visualization", "none"}});
            graph.addNode("VolumetricFogPass", "Fog", {
                {"gridPixelSize", 16}, {"gridSizeZ", 64},
                {"rayTracedShadows", true}, {"conservativeDepth", true},
                {"temporalReprojection", true}, {"jitter", true}, {"localFogVolumes", false}});
            graph.addEdge("VBuffer.depth", "Fog.depth");
            graph.addEdge("VBuffer.rasterInfo", "Fog.rasterInfo");
            graph.addEdge("VBuffer.accelerationStructure", "Fog.accelerationStructure");
            graph.markOutput("Fog.shadow");
            graph.markOutput("Fog.integrated");

            RenderGraphExecutor executor;
            executor.bindRenderWorld(&world);
            executor.bindRenderView(&view);
            std::string log;
            if (!executor.compile(*device, graph, width, height, log)) {
                return RHITestResult::fail("Compile directional fog shadow graph: " + log);
            }

            const auto& shadowDesc = executor.outputResource("Fog.shadow")->desc;
            const auto& integratedDesc = executor.outputResource("Fog.integrated")->desc;
            if (shadowDesc.width != kX || shadowDesc.height != kY || shadowDesc.depth != kZ ||
                integratedDesc.width != kX || integratedDesc.height != kY || integratedDesc.depth != kZ) {
                return RHITestResult::fail("Unexpected directional fog shadow volume extents");
            }
            constexpr uint32_t voxelCount = kX * kY * kZ;
            constexpr uint64_t shadowBytes = uint64_t(voxelCount) * sizeof(uint16_t);
            constexpr uint64_t integratedBytes = uint64_t(voxelCount) * 4u * sizeof(uint16_t);
            auto readback = checked(device->createBuffer({.size = shadowBytes + integratedBytes,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}),
                "directional fog shadow readback");

            std::vector<uint16_t> firstShadowBits;
            std::vector<float> prevIntegrated;
            double maxShadowFrameDelta = 0.0;
            uint32_t differingShadowVoxels = 0u;
            double maxSteadyIntegratedRelDelta = 0.0;
            uint32_t shadowedCount = 0u;
            uint32_t fractionalCount = 0u;
            float minSunlitWallSliceShadow = 1.0f;
            uint32_t sunlitWallSliceCount = 0u;
            double shadowedIntegratedLuma = 0.0;
            double sunlitIntegratedLuma = 0.0;
            uint32_t shadowedIntegratedCount = 0u;
            uint32_t sunlitIntegratedCount = 0u;

            constexpr int kFrames = 6;
            for (int frame = 0; frame < kFrames; ++frame) {
                checked(executor.execute({.graphicsQueue = graphicsQueue}), "execute directional fog shadow frame");
                const auto& blockers = executor.executionStats().overlapBlockingPasses;
                if (std::ranges::find(blockers, "Fog") != blockers.end()) {
                    return RHITestResult::fail("VolumetricFogPass unexpectedly blocked frame overlap");
                }
                checked(executor.waitForSubmittedWork(), "wait directional fog shadow frame");

                bench::GPUCommands copy(*graphicsQueue);
                checked(copy.initialize(*device), "begin directional fog shadow copy");
                const auto copyVolume = [&](const char* name, uint64_t offset, uint64_t bytes) {
                    const auto& res = *executor.outputResource(name);
                    checked(executor.transitionOutput(*copy.commands, name, ResourceState::TransferSource), "transition fog volume");
                    checked(copy.commands->copyTextureToBuffer({.texture = res.texture,
                        .buffer = checked(readback->slice({offset, bytes}), "fog volume slice"),
                        .width = res.desc.width, .height = res.desc.height, .depth = res.desc.depth}), "copy fog volume");
                };
                copyVolume("Fog.shadow", 0, shadowBytes);
                copyVolume("Fog.integrated", shadowBytes, integratedBytes);
                const BufferBarrierDesc host{.buffer = readback.get(),
                    .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::Host, AccessBits::HostRead}};
                checked(copy.commands->synchronize({.buffers = {&host, 1}}), "publish fog shadow readback");
                checked(copy.submitAndWait(), "submit fog shadow readback");
                readback->invalidate();

                const auto* bytes = static_cast<const std::byte*>(readback->map());
                if (!bytes) { return RHITestResult::fail("Cannot map directional fog shadow readback"); }
                const auto* shadowBits = reinterpret_cast<const uint16_t*>(bytes);
                const auto* integratedBits = reinterpret_cast<const uint16_t*>(bytes + shadowBytes);

                if (frame == 0) {
                    firstShadowBits.assign(shadowBits, shadowBits + voxelCount);
                    for (uint32_t z = 0; z < kZ; ++z) {
                        for (uint32_t y = 0; y < kY; ++y) {
                            for (uint32_t x = 0; x < kX; ++x) {
                                const float s = decodeHalf(shadowBits[(z * kY + y) * kX + x]);
                                if (!std::isfinite(s) || s < 0.0f || s > 1.0f) {
                                    readback->unmap();
                                    return RHITestResult::fail("Non-finite or out-of-range Fog.shadow value: " + std::to_string(s));
                                }
                                if (z >= 16u && z <= 24u) {
                                    if (s <= 0.01f) { ++shadowedCount; }
                                    else if (s >= 0.1f && s <= 0.9f) { ++fractionalCount; }
                                }
                                // Surface-intersecting slice z=24 on the sunlit right half (x >= 6, center rows):
                                // must stay fully lit (1.0) via depth constraint with zero underground self-shadowing.
                                if (z == 24u && x >= 6u && y >= 1u && y <= 4u) {
                                    minSunlitWallSliceShadow = std::min(minSunlitWallSliceShadow, s);
                                    ++sunlitWallSliceCount;
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < voxelCount; ++i) {
                        if (shadowBits[i] != firstShadowBits[i]) {
                            ++differingShadowVoxels;
                            maxShadowFrameDelta = std::max(maxShadowFrameDelta,
                                std::abs(double(decodeHalf(shadowBits[i])) - double(decodeHalf(firstShadowBits[i]))));
                        }
                    }
                }

                std::vector<float> curIntegrated(size_t(voxelCount) * 4u);
                for (size_t i = 0; i < curIntegrated.size(); ++i) {
                    const float v = decodeHalf(integratedBits[i]);
                    if (!std::isfinite(v)) {
                        readback->unmap();
                        return RHITestResult::fail("Non-finite Fog.integrated value on frame " + std::to_string(frame));
                    }
                    curIntegrated[i] = v;
                }
                if (frame >= 2) {
                    // Check interior froxels (excluding the volumeUVMax 1-texel right/bottom border clamp)
                    // against relative FP16 precision tolerance.
                    for (uint32_t z = 0; z < kZ; ++z) {
                        for (uint32_t y = 0; y + 1u < kY; ++y) {
                            for (uint32_t x = 0; x + 1u < kX; ++x) {
                                const size_t base = size_t((z * kY + y) * kX + x) * 4u;
                                for (size_t c = 0; c < 4u; ++c) {
                                    const double cur = curIntegrated[base + c];
                                    const double prev = prevIntegrated[base + c];
                                    const double rel = std::abs(cur - prev) / std::max(1.0, std::abs(cur));
                                    maxSteadyIntegratedRelDelta = std::max(maxSteadyIntegratedRelDelta, rel);
                                }
                            }
                        }
                    }
                }
                if (frame == kFrames - 1) {
                    for (uint32_t y = 1u; y <= 4u; ++y) {
                        for (uint32_t x = 1u; x <= 2u; ++x) {
                            const size_t base = size_t((24u * kY + y) * kX + x) * 4u;
                            shadowedIntegratedLuma += curIntegrated[base] + curIntegrated[base + 1] + curIntegrated[base + 2];
                            ++shadowedIntegratedCount;
                        }
                        for (uint32_t x = 5u; x <= 6u; ++x) {
                            const size_t base = size_t((24u * kY + y) * kX + x) * 4u;
                            sunlitIntegratedLuma += curIntegrated[base] + curIntegrated[base + 1] + curIntegrated[base + 2];
                            ++sunlitIntegratedCount;
                        }
                    }
                }
                prevIntegrated = std::move(curIntegrated);
                readback->unmap();
            }

            if (validation.failed()) {
                return RHITestResult::fail("Directional fog shadow Vulkan validation failed: " + validation.snapshot().dump());
            }
            if (differingShadowVoxels != 0u || maxShadowFrameDelta != 0.0) {
                return RHITestResult::fail("Static camera Fog.shadow drifted across frames: differingVoxels=" +
                    std::to_string(differingShadowVoxels) + " maxDelta=" + std::to_string(maxShadowFrameDelta));
            }
            if (shadowedCount < 16u) {
                return RHITestResult::fail("Directional blocker failed to shadow fog froxels: shadowedCount=" +
                    std::to_string(shadowedCount));
            }
            if (fractionalCount == 0u) {
                return RHITestResult::fail("4-tap stratified directionalShadow produced no fractional boundary visibility");
            }
            if (sunlitWallSliceCount == 0u || minSunlitWallSliceShadow < 0.999f) {
                return RHITestResult::fail("Depth constraint failed on sunlit wall-intersecting slice z=24 (underground self-shadowing): minShadow=" +
                    std::to_string(minSunlitWallSliceShadow) + " samples=" + std::to_string(sunlitWallSliceCount));
            }
            if (maxSteadyIntegratedRelDelta > 2.5e-3) {
                return RHITestResult::fail("Static camera Fog.integrated oscillated across steady-state frames: maxRelDelta=" +
                    std::to_string(maxSteadyIntegratedRelDelta));
            }
            const double meanShadowedLuma = shadowedIntegratedLuma / std::max(1u, shadowedIntegratedCount);
            const double meanSunlitLuma = sunlitIntegratedLuma / std::max(1u, sunlitIntegratedCount);
            if (!(meanSunlitLuma > meanShadowedLuma * 1.15 && meanSunlitLuma > 1.0)) {
                return RHITestResult::fail("Integrated fog failed to separate sunlit vs shadowed halves: sunlit=" +
                    std::to_string(meanSunlitLuma) + " shadowed=" + std::to_string(meanShadowedLuma));
            }

            return RHITestResult::pass("Static 6-frame Fog.shadow bit-exact zero jitter (0/" +
                std::to_string(voxelCount * (kFrames - 1)) + " diffs), shadowed=" + std::to_string(shadowedCount) +
                ", fractionalEdge=" + std::to_string(fractionalCount) + ", sunlitWallSliceMin=" +
                std::to_string(minSunlitWallSliceShadow) + ", steadyIntegratedMaxRelDelta=" +
                std::to_string(maxSteadyIntegratedRelDelta) + ", integratedSunlit/Shadowed=" +
                std::to_string(meanSunlitLuma) + "/" + std::to_string(meanShadowedLuma));
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VolumetricFogDirectionalShadowStabilityTest);

class FogOverlapDepthProducerPass final : public UnsafePass
{
public:
    bool supportsFrameOverlap() const override { return true; }
    RenderGraphSceneDependency sceneDependency() const override
    {
        return {.source = RenderGraphSceneSource::World, .recompileOnTransform = false,
            .materialParameters = MaterialParameterUpdate::PerFrame};
    }
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{GPUSceneSubsystem::kSubsystemId};
        return required;
    }

    ~FogOverlapDepthProducerPass() override
    {
        if (gpuScene_ != nullptr && view_.valid()) {
            gpuScene_->destroyView(view_);
        }
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        auto& depth = reflection.addTextureOutput("depth", "Synthetic reversed-Z depth")
            .depthStencilWrite().transient(RenderGraphInitialization::Clear);
        depth.format = Format::D32Sfloat;
        auto& color = reflection.addTextureOutput("color", "Synthetic linear HDR scene color")
            .transferWrite().transient(RenderGraphInitialization::FullOverwrite);
        color.format = Format::RGBA32Sfloat;
        auto& rasterInfo = reflection.addBufferOutput("rasterInfo", "Synthetic raster camera metadata")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo)).shaderRead();
        rasterInfo.memoryLocation = MemoryLocation::HostUpload;
        return reflection;
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
        if (gpuScene == nullptr) {
            log = "FogOverlapDepthProducerPass requires GPUSceneSubsystem";
            return makeError(Error::InvalidArgument);
        }
        if (gpuScene_ != nullptr && view_.valid()) {
            gpuScene_->destroyView(view_);
            view_ = {};
        }
        gpuScene_ = gpuScene;
        const uint32_t requestedFrameSlotCount = std::max(gpuScene_->frameSlotCount(), 1u);
        auto created = gpuScene_->createView(GPUSceneViewDesc{
            .frameSlotCount = requestedFrameSlotCount,
        }, log);
        if (!created) { return makeError(created.error()); }
        view_ = *created;
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto* gpuScene = context.subsystem<GPUSceneSubsystem>();
        const auto* view = context.viewConstants();
        const auto* scene = context.runtimeScene();
        if (gpuScene == nullptr || !view_.valid() || view == nullptr || scene == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        auto& commands = context.commandBuffer();
        const auto depth = context.outputTexture("depth");
        const auto color = context.outputTexture("color");
        const auto rasterInfo = context.outputBuffer("rasterInfo");
        const float nearZ = view->current.clipOrtho[0];
        const float farZ = view->current.clipOrtho[1];
        constexpr float kPlaneMeters = 40.0f;
        const float deviceZ = nearZ * (farZ - kPlaneMeters) / (kPlaneMeters * (farZ - nearZ));
        RenderingAttachmentDesc depthAttachment{
            .view = depth.view(),
            .layout = TextureLayout::DepthStencilAttachment,
            .loadOp = LoadOp::Clear,
            .storeOp = StoreOp::Store,
            .clearDepth = deviceZ,
        };
        if (auto r = commands.beginRendering({
                .renderArea = {.x = 0, .y = 0, .width = context.width(), .height = context.height()},
                .depthStencilAttachment = &depthAttachment,
            }); !r) {
            return r;
        }
        commands.endRendering();
        if (auto r = commands.clearColorTexture(*color.texture(), TextureLayout::TransferDestination, {1.0f, 1.0f, 1.0f, 1.0f}); !r) {
            return r;
        }
        const uint32_t frameSlot = gpuScene->currentFrameSlot();
        if (!gpuScene->prepareView(view_, frameSlot)) {
            spdlog::error("[FogOverlapDepthProducerPass] prepareView failed for frameSlot={}", frameSlot);
            return makeError(Error::InvalidArgument);
        }
        ClusterLightGridDesc gridDesc{
            .width = context.width(),
            .height = context.height(),
            .eye = float3(view->current.eye[0], view->current.eye[1], view->current.eye[2]),
            .center = float3(view->current.center[0], view->current.center[1], view->current.center[2]),
            .up = float3(view->current.upProjection[0], view->current.upProjection[1], view->current.upProjection[2]),
            .aspect = view->current.viewport[0],
            .fovRadians = view->current.viewport[3],
            .zNear = nearZ,
            .zFar = farZ,
            .orthoHeight = view->current.upProjection[3] > 0.5f ? view->current.clipOrtho[2] : 0.0f,
        };
        std::string log;
        if (auto r = gpuScene->recordLightGrid(commands, view_, frameSlot, gridDesc, log); !r) {
            spdlog::error("[FogOverlapDepthProducerPass] recordLightGrid failed: {}", log);
            return r;
        }
        VisibilityBufferFrameInfo info{};
        std::copy_n(view->current.eye, 4, info.eye);
        std::copy_n(view->current.center, 4, info.center);
        std::copy_n(view->current.upProjection, 4, info.upProjection);
        std::copy_n(view->current.viewport, 4, info.viewport);
        std::copy_n(view->current.clipOrtho, 4, info.clipOrtho);
        info.width = context.width();
        info.height = context.height();
        info.frameIndex = context.frameIndex();
        info.sceneIdentity = scene->resourceIdentity();
        info.lightGridViewIndex = view_.index;
        info.lightGridViewGeneration = view_.generation;
        info.lightGridFrameSlot = frameSlot;
        void* mapped = rasterInfo.buffer()->map();
        if (mapped == nullptr) { return makeError(Error::Failure); }
        std::memcpy(mapped, &info, sizeof(info));
        rasterInfo.buffer()->flush({0, sizeof(info)});
        rasterInfo.buffer()->unmap();
        return {};
    }

private:
    GPUSceneSubsystem* gpuScene_ = nullptr;
    GPUSceneViewId view_{};
};

class VolumetricFogFrameOverlapTest final : public RHITest
{
public:
    VolumetricFogFrameOverlapTest()
    {
        name = "volumetric_fog_frame_overlap";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            // 1. Direct pass contract checks for VolumetricFogPass, VolumetricFogCompositePass, and RayTracedShadowPass.
            {
                auto fogPass = builtin_pass::createVolumetricFogPass();
                auto compPass = builtin_pass::createVolumetricFogCompositePass();
                auto shadowPass = builtin_pass::createScreenSpaceShadowPass();
                if (!fogPass || !fogPass->supportsFrameOverlap() || fogPass->supportsExternalFrameOverlap()) {
                    return RHITestResult::fail("VolumetricFogPass must support self-submitting frame overlap and reject external overlap");
                }
                if (!compPass || !compPass->supportsFrameOverlap() || !compPass->supportsExternalFrameOverlap()) {
                    return RHITestResult::fail("VolumetricFogCompositePass must support frame overlap");
                }
                if (!shadowPass) {
                    return RHITestResult::fail("Failed to create RayTracedShadowPass");
                }
                shadowPass->setProperties({{"sigmaDenoise", false}});
                if (!shadowPass->supportsFrameOverlap()) {
                    return RHITestResult::fail("RayTracedShadowPass with sigmaDenoise=false must support frame overlap");
                }
                shadowPass->setProperties({{"sigmaDenoise", true}});
                const bool expectedDenoiseOverlap = !METALLIC_HAS_NRD;
                if (shadowPass->supportsFrameOverlap() != expectedDenoiseOverlap) {
                    return RHITestResult::fail("RayTracedShadowPass with sigmaDenoise=true returned unexpected supportsFrameOverlap()");
                }
            }

            // 2. Self-submitting multi-frame overlap execution with Vulkan synchronization validation.
            bench::ValidationRecorder validation;
            auto created = bench::createTestDevice(context, {
                .applicationName = "Volumetric fog multi-frame overlap",
                .enableValidation = context.enableValidation,
                .enableSynchronizationValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .validationSink = validation.sink(),
            });
            if (hasError(created, Error::Unsupported)) {
                return RHITestResult::skip("Requires bindless Vulkan compute for fog overlap test");
            }
            auto device = checked(std::move(created), "create fog overlap device");
            Queue* graphicsQueue = device->getQueue(QueueType::Graphics);
            if (!graphicsQueue) { return RHITestResult::fail("Missing graphics queue"); }

            static const bool registered = registerRenderGraphPassType(
                "FogOverlapDepthProducerPass", "Synthetic depth/color/light-grid producer for fog overlap test",
                [] { return std::make_unique<FogOverlapDepthProducerPass>(); });
            if (!registered) { return RHITestResult::fail("Failed to register FogOverlapDepthProducerPass"); }

            const auto directory = context.outputDirectory / "fog-frame-overlap";
            scene::SceneDocument document;
            if (!document.load(writeDirectionalShadowStabilityScene(directory))) {
                return RHITestResult::fail(document.documentWarning() + document.lastLoadResult().error);
            }

            RenderWorld world;
            world.setScene(&document);
            auto env = document.worldEnvironment();
            env.source = environment::EnvironmentSource::PhysicalAtmosphere;
            env.sun.enabled = true;
            env.sun.direction = {0.2f, -0.7f, -0.685565f};
            env.moon.enabled = false;
            env.volumetricFog.enabled = true;
            env.volumetricFog.density = 0.45f;
            env.volumetricFog.heightFalloff = 0.0f;
            env.volumetricFog.scatteringDistribution = 0.25f;
            env.volumetricFog.directionalScatteringIntensity = 1.0f;
            env.volumetricFog.skyLightVolumetricScatteringIntensity = 0.0f;
            env.volumetricFog.distanceMeters = 60.0f;
            env.volumetricFog.localVolumes.push_back({
                .centerMeters = {0.5f, 0.0f, -20.0f}, .radiusMeters = 8.0f,
                .heightFalloff = 1.0f, .albedo = {0.9f, 0.7f, 0.5f}, .emissive = {0.5f, 0.25f, 0.1f},
            });
            if (!world.setWorldEnvironment(env)) {
                return RHITestResult::fail("Failed to configure fog overlap environment");
            }

            const auto runSequence = [&](bool overlapFrames, std::vector<float>& outColor,
                std::vector<uint16_t>& outIntegrated, std::string& failure) -> bool {
                RenderView view;
                view.setRenderResolution(kWidth, kHeight);
                view.setTemporalJitter(false);
                if (!view.setCamera({.eye = {0.0f, 0.0f, 0.0f}, .center = {0.0f, 0.0f, -1.0f}, .up = {0.0f, 1.0f, 0.0f},
                        .fovDegrees = 55.0f, .nearPlane = 0.05f, .farPlane = 100.0f, .orthographic = false})) {
                    failure = "Failed to initialize fog overlap camera";
                    return false;
                }

                RenderGraph graph;
                graph.addNode("FogOverlapDepthProducerPass", "Producer");
                graph.addNode("VolumetricFogPass", "Fog", {
                    {"gridPixelSize", 16}, {"gridSizeZ", 64},
                    {"rayTracedShadows", false}, {"conservativeDepth", true},
                    {"temporalReprojection", true}, {"jitter", true}, {"localFogVolumes", true}});
                graph.addNode("VolumetricFogCompositePass", "FogComposite");
                graph.addEdge("Producer.depth", "Fog.depth");
                graph.addEdge("Producer.rasterInfo", "Fog.rasterInfo");
                graph.addEdge("Producer.color", "FogComposite.sceneColor");
                graph.addEdge("Producer.depth", "FogComposite.depth");
                graph.addEdge("Fog.integrated", "FogComposite.integrated");
                graph.addEdge("Fog.view", "FogComposite.view");
                graph.markOutput("FogComposite.color");
                graph.markOutput("Fog.integrated");

                RenderGraphExecutor executor;
                executor.bindRenderWorld(&world);
                executor.bindRenderView(&view);
                std::string log;
                if (!executor.compile(*device, graph, kWidth, kHeight, log)) {
                    failure = "Compile fog overlap graph: " + log;
                    return false;
                }

                HistoryResourceManager sharedHistory;
                if (!sharedHistory.initialize(*device)) {
                    failure = "Failed to initialize shared history for fog overlap test";
                    return false;
                }

                constexpr int kFrames = 6;
                for (int frame = 0; frame < kFrames; ++frame) {
                    const float shiftX = 0.35f * float(frame);
                    if (!view.setCamera({.eye = {shiftX, 0.0f, 0.0f}, .center = {shiftX, 0.0f, -1.0f},
                            .up = {0.0f, 1.0f, 0.0f}, .fovDegrees = 55.0f, .nearPlane = 0.05f, .farPlane = 100.0f,
                            .orthographic = false})) {
                        failure = "Failed to update moving camera for fog overlap test";
                        return false;
                    }
                    checked(executor.execute({.graphicsQueue = graphicsQueue, .historyResources = &sharedHistory}),
                        "execute fog overlap frame");
                    const auto& stats = executor.executionStats();
                    if (!stats.overlapBlockingPasses.empty()) {
                        failure = "Fog graph reported overlapBlockingPasses on frame " + std::to_string(frame) +
                            ": first=" + stats.overlapBlockingPasses.front();
                        return false;
                    }
                    if (frame >= 1 && stats.drainReasonMask != 0u) {
                        failure = "Fog graph drained prior frame on frame " + std::to_string(frame) +
                            " with drainReasonMask=" + std::to_string(stats.drainReasonMask);
                        return false;
                    }
                    if (frame >= 1 && std::any_of(stats.preparation.begin(), stats.preparation.end(),
                            [](const auto& sec) { return sec.name == "Prior frame drain"; })) {
                        failure = "Fog graph emitted Prior frame drain preparation section on frame " + std::to_string(frame);
                        return false;
                    }
                    if (!overlapFrames) {
                        checked(executor.waitForSubmittedWork(), "serial wait fog frame");
                    }
                }
                checked(executor.waitForSubmittedWork(), "final wait fog overlap frames");

                constexpr uint64_t colorBytes = uint64_t(kWidth) * kHeight * 4u * sizeof(float);
                constexpr uint64_t volumeBytes = uint64_t(kX) * kY * kZ * 4u * sizeof(uint16_t);
                auto readback = checked(device->createBuffer({.size = colorBytes + volumeBytes,
                    .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}),
                    "fog overlap readback");
                bench::GPUCommands copy(*graphicsQueue);
                checked(copy.initialize(*device), "init fog overlap copy");
                const auto copyRes = [&](const char* name, uint64_t offset, uint64_t bytes) {
                    const auto& res = *executor.outputResource(name);
                    checked(executor.transitionOutput(*copy.commands, name, ResourceState::TransferSource), "transition fog overlap output");
                    checked(copy.commands->copyTextureToBuffer({.texture = res.texture,
                        .buffer = checked(readback->slice({offset, bytes}), "fog overlap slice"),
                        .width = res.desc.width, .height = res.desc.height, .depth = res.desc.depth}), "copy fog overlap output");
                };
                copyRes("FogComposite.color", 0, colorBytes);
                copyRes("Fog.integrated", colorBytes, volumeBytes);
                const BufferBarrierDesc host{.buffer = readback.get(),
                    .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::Host, AccessBits::HostRead}};
                checked(copy.commands->synchronize({.buffers = {&host, 1}}), "publish fog overlap readback");
                checked(copy.submitAndWait(), "submit fog overlap readback");
                readback->invalidate();
                const auto* bytes = static_cast<const std::byte*>(readback->map());
                if (!bytes) { failure = "Failed to map fog overlap readback"; return false; }
                const auto* colorPtr = reinterpret_cast<const float*>(bytes);
                const auto* volPtr = reinterpret_cast<const uint16_t*>(bytes + colorBytes);
                outColor.assign(colorPtr, colorPtr + size_t(kWidth) * kHeight * 4u);
                outIntegrated.assign(volPtr, volPtr + size_t(kX) * kY * kZ * 4u);
                readback->unmap();
                return true;
            };

            std::vector<float> serialColor, overlapColor;
            std::vector<uint16_t> serialIntegrated, overlapIntegrated;
            std::string failure;
            if (!runSequence(false, serialColor, serialIntegrated, failure) ||
                !runSequence(true, overlapColor, overlapIntegrated, failure)) {
                return RHITestResult::fail(failure);
            }
            if (serialIntegrated != overlapIntegrated) {
                return RHITestResult::fail("Overlapped Fog.integrated diverged from serial reference");
            }
            double maxColorDiff = 0.0;
            for (size_t i = 0; i < serialColor.size(); ++i) {
                if (!std::isfinite(overlapColor[i])) {
                    return RHITestResult::fail("Non-finite overlapped FogComposite.color sample");
                }
                maxColorDiff = std::max(maxColorDiff, std::abs(double(overlapColor[i]) - double(serialColor[i])));
            }
            if (maxColorDiff > 1.0e-5) {
                return RHITestResult::fail("Overlapped FogComposite.color diverged from serial reference: maxDiff=" +
                    std::to_string(maxColorDiff));
            }
            if (validation.failed()) {
                return RHITestResult::fail("Fog overlap Vulkan/sync validation failed: " + validation.snapshot().dump());
            }

            return RHITestResult::pass("6 back-to-back moving frames overlapped with drainReasonMask=0, overlapBlockingPasses=[], "
                "bit-exact Fog.integrated, FogComposite.color maxDiff=" + std::to_string(maxColorDiff) +
                ", and zero Vulkan sync validation errors");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VolumetricFogFrameOverlapTest);

std::array<float, 4> evaluateLumenHeightFogReference(
    const builtin_pass::ShaderLumenHeightFogParams& fog,
    const std::array<float, 3>& rayOriginMeters,
    const std::array<float, 3>& rayDir,
    float hitDistanceMeters,
    bool isHit)
{
    if (fog.albedoAndFlags[3] <= 0.0f || (fog.layer0[0] <= 0.0f && fog.layer1[0] <= 0.0f)) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    const double fogDistCm = isHit ? std::max(double(hitDistanceMeters) * 100.0, 0.0) : 1e13;
    const double startDistCm = std::max(double(fog.layer0[3]), 0.0);
    if (fogDistCm <= startDistCm) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    const double lenSq = double(rayDir[0]) * rayDir[0] + double(rayDir[1]) * rayDir[1] + double(rayDir[2]) * rayDir[2];
    const double invLen = lenSq > 1e-12 ? 1.0 / std::sqrt(lenSq) : 0.0;
    const std::array<double, 3> dir = lenSq > 1e-12
        ? std::array<double, 3>{rayDir[0] * invLen, rayDir[1] * invLen, rayDir[2] * invLen}
        : std::array<double, 3>{0.0, 1.0, 0.0};
    const double originYCm = double(rayOriginMeters[1]) * 100.0 + dir[1] * startDistCm;
    const double rayLenCm = fogDistCm - startDistCm;
    const double rayDirYCm = dir[1] * rayLenCm;
    const double ln2 = std::numbers::ln2;
    const auto layerShared = [&](const std::array<float, 4>& layer) {
        if (layer[0] <= 0.0f) { return 0.0; }
        const double originPower = std::clamp(-double(layer[1]) * (originYCm - double(layer[2])), -125.0, 126.0);
        const double originTerms = double(layer[0]) * std::exp2(originPower);
        const double falloff = std::clamp(double(layer[1]) * rayDirYCm, -127.0, 1e20);
        if (std::abs(falloff) > 0.01) {
            return originTerms * ((1.0 - std::exp2(-falloff)) / falloff);
        }
        return originTerms * (ln2 - 0.5 * ln2 * ln2 * falloff);
    };
    const double lineIntegral = (layerShared(fog.layer0) + layerShared(fog.layer1)) * rayLenCm;
    const double transmittance = lineIntegral >= 80.0 ? 0.0 : std::clamp(std::exp2(-std::max(lineIntegral, 0.0)), 0.0, 1.0);
    std::array<double, 3> inscatterColor{fog.emissive[0], fog.emissive[1], fog.emissive[2]};
    if (fog.lightDirection[3] > 0.0f) {
        const double cosTheta = -(dir[0] * fog.lightDirection[0] + dir[1] * fog.lightDirection[1] + dir[2] * fog.lightDirection[2]);
        const double g = fog.layer1[3];
        const double denom = std::max(1.0 + g * g + 2.0 * g * cosTheta, 1e-6);
        const double phase = (1.0 - g * g) / (4.0 * std::numbers::pi * denom * std::sqrt(denom));
        for (size_t c = 0; c < 3; ++c) {
            inscatterColor[c] += double(fog.lightColor[c]) * fog.lightDirection[3] * phase * fog.albedoAndFlags[c];
        }
    }
    return {
        float(inscatterColor[0] * (1.0 - transmittance)),
        float(inscatterColor[1] * (1.0 - transmittance)),
        float(inscatterColor[2] * (1.0 - transmittance)),
        float(transmittance),
    };
}

class LumenReflectionHeightFogAndDiagnosticTest final : public RHITest
{
public:
    LumenReflectionHeightFogAndDiagnosticTest()
    {
        name = "lumen_reflection_height_fog_and_dedicated_rays";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            // Verify CPU packing fast-path and parameter conversion first.
            {
                environment::EnvironmentSnapshot snap{};
                snap.volumetricFog.enabled = false;
                snap.volumetricFog.density = 0.45f;
                if (builtin_pass::packLumenHeightFogParams(snap, true) != builtin_pass::ShaderLumenHeightFogParams{}) {
                    return RHITestResult::fail("Disabled scene fog must pack to zero fast-path params");
                }
                snap.volumetricFog.enabled = true;
                if (builtin_pass::packLumenHeightFogParams(snap, false) != builtin_pass::ShaderLumenHeightFogParams{}) {
                    return RHITestResult::fail("heightFog=false must pack to zero fast-path params");
                }
                snap.volumetricFog.density = 0.0f;
                snap.volumetricFog.secondDensity = 0.0f;
                if (builtin_pass::packLumenHeightFogParams(snap, true) != builtin_pass::ShaderLumenHeightFogParams{}) {
                    return RHITestResult::fail("Zero-density fog must pack to zero fast-path params");
                }
            }

            const auto& caps = context.device.capabilities();
            if (!caps.meshShader || !caps.taskShader || !caps.geometryShader || !caps.bindlessDescriptorHeap) {
                return RHITestResult::skip("Lumen reflection height fog test requires --rhi-realtime");
            }

            scene::SceneDocument document;
            const auto path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/CornellBox.metallic_scene.json";
            if (!document.load(path)) {
                return RHITestResult::fail("Load Cornell box: " + document.documentWarning() + document.lastLoadResult().error);
            }
            const auto& gi = document.realtimeGI();
            if (!gi || gi->distanceFieldPaths.empty() || gi->meshCardPaths.empty()) {
                return RHITestResult::fail("CornellBox is missing realtime GI distance fields or mesh cards");
            }

            // Material 0 (Floor, Ceiling, BackWall): mirror -> hits on Floor/Ceiling and open-front misses on BackWall.
            // Materials 1 & 2 (LeftWall, RightWall): remain matte rough (1.0) -> gray base in dedicatedReflectionRays,
            //   with modest emissive so SurfaceCache cards provide bright direct hit radiance even without sun.
            // Material 3 (ShortBlock, TallBlock): roughness 0.35 -> partial fade (0.5) at maxRoughness 0.4, also emissive.
            if (document.materials().size() < 4) {
                return RHITestResult::fail("Unexpected CornellBox material count");
            }
            {
                auto mirror = document.materials()[0];
                mirror.roughnessFactor = 0.0f;
                mirror.metallicFactor = 0.8f;
                mirror.specularFactor = 1.0f;
                if (!document.setMaterialProperties(0, mirror)) {
                    return RHITestResult::fail("Failed to update CornellBox mirror material");
                }
                auto leftWall = document.materials()[1];
                leftWall.emissiveFactor = float3(2.0f, 0.3f, 0.2f);
                if (!document.setMaterialProperties(1, leftWall)) {
                    return RHITestResult::fail("Failed to update CornellBox left wall material");
                }
                auto rightWall = document.materials()[2];
                rightWall.emissiveFactor = float3(0.2f, 2.0f, 0.3f);
                if (!document.setMaterialProperties(2, rightWall)) {
                    return RHITestResult::fail("Failed to update CornellBox right wall material");
                }
                auto partialFade = document.materials()[3];
                partialFade.roughnessFactor = 0.35f;
                partialFade.metallicFactor = 0.8f;
                partialFade.specularFactor = 1.0f;
                partialFade.emissiveFactor = float3(0.8f, 0.8f, 1.2f);
                if (!document.setMaterialProperties(3, partialFade)) {
                    return RHITestResult::fail("Failed to update CornellBox partial-fade material");
                }
            }

            RenderWorld world;
            world.setScene(&document);
            world.setEnvironment({.enabled = false, .visible = false});

            const auto toJsonPaths = [](const auto& paths) {
                auto array = RenderGraphProperties::array();
                for (const auto& entry : paths) { array.push_back(entry.generic_string()); }
                return array;
            };

            constexpr float kMaxTraceDistance = 2.5f;
            constexpr float kMaxRoughness = 0.4f;
            constexpr float kMaxRayIntensity = 40.0f;

            RenderGraph graph;
            const auto edge = [&](std::string_view from, std::string_view src, std::string_view to, std::string_view dst) {
                return graph.addEdge(makeRenderGraphFieldName(from, src), makeRenderGraphFieldName(to, dst));
            };
            if (!graph.addNode("VisibilityBufferPass", "VBuffer", {{"initialLoad", true}, {"enableClusterRtx", false}}) ||
                !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"materialBinning", false}, {"outputLinear", true},
                    {"exportLumenReceivers", true}, {"exportLumenSpecular", true}}) ||
                !graph.addNode("GlobalDistanceFieldPagesPass", "GDF", {{"distanceFieldPaths", toJsonPaths(gi->distanceFieldPaths)},
                    {"center", {0.0, 1.0, 0.0}}, {"extent", 1.8}, {"resolution", 112}, {"maxPhysicalPages", 1728},
                    {"quantized", true}, {"buildObjectGrid", true}, {"persistentPages", true}}) ||
                !graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {{"meshCardPaths", toJsonPaths(gi->meshCardPaths)},
                    {"atlasSize", 512}, {"tileResolution", 32}, {"persistentCards", true}})) {
                return RHITestResult::fail("Failed to create CornellBox Lumen graph nodes");
            }
            for (const auto* field : {"visibility", "rasterInfo", "domain", "depth"}) {
                if (!edge("VBuffer", field, "Deferred", field)) {
                    return RHITestResult::fail("Failed to wire VBuffer -> Deferred");
                }
            }

            const auto addReflectionNode = [&](const char* name, RenderGraphProperties props, bool wireSceneColor) {
                props["maxTraceDistance"] = kMaxTraceDistance;
                props["maxRoughness"] = kMaxRoughness;
                props["maxRayIntensity"] = kMaxRayIntensity;
                if (!graph.addNode("LumenReflectionPass", name, std::move(props))) { return false; }
                for (const auto* field : {"pageTable", "pageAtlas", "coarseMip", "domain", "objectGrid", "objectGridScene"}) {
                    if (!edge("GDF", field, name, field)) { return false; }
                }
                constexpr std::array surfaceBindings{std::pair{"cards", "cards"}, std::pair{"scene", "cardScene"},
                    std::pair{"depth", "cardDepth"}, std::pair{"lighting", "cardLighting"}};
                for (const auto& [src, dst] : surfaceBindings) {
                    if (!edge("SurfaceCache", src, name, dst)) { return false; }
                }
                if (!edge("Deferred", "lumenPosition", name, "position") ||
                    !edge("Deferred", "lumenNormal", name, "normal") ||
                    !edge("Deferred", "lumenSpecular", name, "specular")) {
                    return false;
                }
                if (wireSceneColor && !edge("Deferred", "color", name, "sceneColor")) { return false; }
                return true;
            };

            if (!addReflectionNode("ReflectionsNoFog", {{"heightFog", false}, {"traceOnly", true}}, false) ||
                !addReflectionNode("ReflectionsFog", {{"heightFog", true}, {"exportDedicatedReflectionRays", true}}, true) ||
                !addReflectionNode("ReflectionsClassified", {{"heightFog", true}, {"classifiedTracing", true},
                    {"traceOnly", true}, {"exportDedicatedReflectionRays", true}}, false) ||
                !addReflectionNode("ReflectionsHalfRes", {{"heightFog", true}, {"classifiedTracing", true},
                    {"downsampleFactor", 2}, {"traceOnly", true}, {"exportDedicatedReflectionRays", true}}, false)) {
                return RHITestResult::fail("Failed to wire LumenReflectionPass test nodes");
            }

            constexpr uint32_t width = 128, height = 96;
            constexpr size_t pixelCount = size_t(width) * height;
            constexpr uint64_t rgba32Bytes = pixelCount * 16;
            constexpr uint64_t rgba16Bytes = pixelCount * 8;
            constexpr uint64_t rgba8Bytes = pixelCount * 4;
            const std::array outputs{
                "Deferred.lumenPosition",
                "Deferred.lumenSpecular",
                "ReflectionsNoFog.reflections",
                "ReflectionsNoFog.trace",
                "ReflectionsNoFog.rayData",
                "ReflectionsFog.reflections",
                "ReflectionsFog.dedicatedReflectionRays",
                "ReflectionsClassified.reflections",
                "ReflectionsClassified.dedicatedReflectionRays",
                "ReflectionsHalfRes.dedicatedReflectionRays",
                "ReflectionsFog.temporalState",
            };
            const std::array<uint64_t, outputs.size()> sizes{
                rgba32Bytes, rgba16Bytes, rgba16Bytes, rgba32Bytes, rgba16Bytes,
                rgba16Bytes, rgba8Bytes, rgba16Bytes, rgba8Bytes, rgba8Bytes,
                rgba8Bytes,
            };
            uint64_t totalReadbackBytes = 0;
            for (size_t i = 0; i < outputs.size(); ++i) {
                graph.markOutput(outputs[i]);
                totalReadbackBytes += sizes[i];
            }

            auto readback = checked(context.device.createBuffer({.size = totalReadbackBytes,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}),
                "allocate reflection fog readback");

            RenderView view;
            view.setRenderResolution(width, height);
            if (!view.setCamera({.eye = {0.0f, 1.0f, 3.2f}, .center = {0.0f, 1.0f, 0.0f}, .up = {0.0f, 1.0f, 0.0f},
                    .fovDegrees = 62.0f, .nearPlane = 0.05f, .farPlane = 50.0f, .orthographic = false})) {
                return RHITestResult::fail("Failed to configure CornellBox camera");
            }

            RenderGraphExecutor executor;
            executor.bindRenderView(&view);
            executor.bindRenderWorld(&world);
            std::string log;
            const auto errors = context.validationMessageCount ? context.validationMessageCount->load() : 0;
            if (!executor.compile(context.device, graph, width, height, log)) {
                return RHITestResult::fail("Compile reflection fog graph: " + log);
            }

            const auto executeAndReadback = [&]() -> std::vector<std::byte> {
                checked(executor.execute({.graphicsQueue = &context.graphicsQueue}), "execute reflection fog graph");
                checked(executor.waitForSubmittedWork(), "wait for reflection fog graph");
                bench::GPUCommands capture(context.graphicsQueue);
                checked(capture.initialize(context.device), "begin reflection fog capture");
                uint64_t offset = 0;
                for (size_t i = 0; i < outputs.size(); ++i) {
                    auto& resource = *executor.outputResource(outputs[i]);
                    checked(executor.transitionOutput(*capture.commands, outputs[i], ResourceState::TransferSource),
                        "transition reflection output");
                    checked(capture.commands->copyTextureToBuffer({.texture = resource.texture,
                        .buffer = checked(readback->slice({offset, sizes[i]}), "reflection readback slice"),
                        .width = resource.desc.width, .height = resource.desc.height, .depth = resource.desc.depth,
                        .layerCount = resource.desc.layerCount}), "copy reflection output");
                    offset += sizes[i];
                }
                const BufferBarrierDesc host{.buffer = readback.get(),
                    .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::Host, AccessBits::HostRead}};
                checked(capture.commands->synchronize({.buffers = {&host, 1}}), "publish reflection readback");
                checked(capture.submitAndWait(), "submit reflection readback");
                readback->invalidate();
                const auto* mapped = static_cast<const std::byte*>(readback->map());
                if (!mapped) { throw std::runtime_error("Could not map reflection readback buffer"); }
                std::vector<std::byte> bytes(mapped, mapped + totalReadbackBytes);
                readback->unmap();
                return bytes;
            };

            const auto outputOffset = [&](size_t index) {
                uint64_t offset = 0;
                for (size_t i = 0; i < index; ++i) { offset += sizes[i]; }
                return offset;
            };
            const auto readF4 = [](const std::byte* base, size_t pixel) {
                std::array<float, 4> value{};
                std::memcpy(value.data(), base + pixel * 16, 16);
                return value;
            };
            const auto readH4 = [](const std::byte* base, size_t pixel) {
                std::array<uint16_t, 4> raw{};
                std::memcpy(raw.data(), base + pixel * 8, 8);
                return std::array<float, 4>{decodeHalf(raw[0]), decodeHalf(raw[1]), decodeHalf(raw[2]), decodeHalf(raw[3])};
            };
            const auto readU8x4 = [](const std::byte* base, size_t pixel) {
                std::array<uint8_t, 4> value{};
                std::memcpy(value.data(), base + pixel * 4, 4);
                return value;
            };
            const auto readH2 = [](const std::byte* base, size_t pixel) {
                std::array<uint16_t, 2> raw{};
                std::memcpy(raw.data(), base + pixel * 4, 4);
                return std::array<float, 2>{decodeHalf(raw[0]), decodeHalf(raw[1])};
            };

            auto environment = document.worldEnvironment();
            environment.sun.enabled = false;
            environment.moon.enabled = false;
            environment.volumetricFog.enabled = false;

            uint32_t hitPixelsChecked = 0, missPixelsChecked = 0, directionalMissPixels = 0;
            uint32_t skyPixels = 0, grayPixels = 0, mirrorRedPixels = 0, fadePixels = 0;
            double maxFogError = 0.0;

            for (int frame = 0; frame < 3; ++frame) {
                if (frame == 0) {
                    environment.volumetricFog.enabled = false;
                    environment.sun.enabled = false;
                } else if (frame == 1) {
                    environment.volumetricFog.enabled = true;
                    environment.volumetricFog.density = 0.80f;
                    environment.volumetricFog.heightFalloff = 0.2f;
                    environment.volumetricFog.heightMeters = 0.0f;
                    environment.volumetricFog.secondDensity = 0.0f;
                    environment.volumetricFog.emissive = float3(1.0f, 0.25f, 0.0f);
                    environment.volumetricFog.albedo = float3(1.0f, 1.0f, 1.0f);
                    environment.volumetricFog.extinctionScale = 1.0f;
                    environment.volumetricFog.startDistanceMeters = 0.0f;
                    environment.sun.enabled = false;
                } else {
                    environment.volumetricFog.enabled = true;
                    environment.volumetricFog.density = 0.20f;
                    environment.volumetricFog.heightFalloff = 0.10f;
                    environment.volumetricFog.heightMeters = 0.0f;
                    environment.volumetricFog.secondDensity = 0.40f;
                    environment.volumetricFog.secondHeightFalloff = 0.15f;
                    environment.volumetricFog.secondHeightOffsetMeters = 1.0f;
                    environment.volumetricFog.emissive = float3(0.0f, 0.0f, 0.0f);
                    environment.volumetricFog.albedo = float3(1.0f, 0.9f, 0.7f);
                    environment.volumetricFog.scatteringDistribution = 0.5f;
                    environment.volumetricFog.directionalScatteringIntensity = 1.0f;
                    environment.sun.enabled = true;
                    environment.sun.direction = float3(0.0f, -0.3f, -0.9539392f);
                    environment.sun.color = float3(1.0f, 0.95f, 0.85f);
                    environment.sun.illuminance = 10.0f;
                }

                if (!world.setWorldEnvironment(environment)) {
                    return RHITestResult::fail("Failed to update world environment on frame " + std::to_string(frame));
                }
                const auto bytes = executeAndReadback();
                const auto* posBytes = bytes.data() + outputOffset(0);
                const auto* specBytes = bytes.data() + outputOffset(1);
                const auto* noFogReflBytes = bytes.data() + outputOffset(2);
                const auto* traceBytes = bytes.data() + outputOffset(3);
                const auto* rayBytes = bytes.data() + outputOffset(4);
                const auto* fogReflBytes = bytes.data() + outputOffset(5);
                const auto* fusedDiagBytes = bytes.data() + outputOffset(6);
                const auto* classifiedReflBytes = bytes.data() + outputOffset(7);
                const auto* classifiedDiagBytes = bytes.data() + outputOffset(8);
                const auto* halfResDiagBytes = bytes.data() + outputOffset(9);

                if (std::memcmp(fogReflBytes, classifiedReflBytes, rgba16Bytes) != 0) {
                    return RHITestResult::fail("Classified and fused reflections diverged on frame " + std::to_string(frame));
                }
                if (std::memcmp(fusedDiagBytes, classifiedDiagBytes, rgba8Bytes) != 0 ||
                    std::memcmp(fusedDiagBytes, halfResDiagBytes, rgba8Bytes) != 0) {
                    return RHITestResult::fail("dedicatedReflectionRays differed between fused, classified, and half-res modes");
                }

                if (frame == 0) {
                    if (std::memcmp(noFogReflBytes, fogReflBytes, rgba16Bytes) != 0) {
                        return RHITestResult::fail("Disabled fog did not preserve bit-identical reflection radiance");
                    }

                    // Validate dedicatedReflectionRays classification across every pixel.
                    for (size_t pixel = 0; pixel < pixelCount; ++pixel) {
                        const auto pos = readF4(posBytes, pixel);
                        const auto spec = readH4(specBytes, pixel);
                        const auto diag = readU8x4(fusedDiagBytes, pixel);
                        if (diag[3] != 255u) {
                            return RHITestResult::fail("dedicatedReflectionRays alpha must be opaque 255");
                        }
                        if (pos[3] <= 0.0f) {
                            if (diag[0] != 0u || diag[1] != 0u || diag[2] != 0u) {
                                return RHITestResult::fail("Sky pixel in dedicatedReflectionRays was not black");
                            }
                            ++skyPixels;
                            continue;
                        }
                        const bool hasSpec = spec[0] > 0.0f || spec[1] > 0.0f || spec[2] > 0.0f;
                        const float fade = std::clamp((kMaxRoughness - spec[3]) * 10.0f, 0.0f, 1.0f);
                        if (!hasSpec || fade <= 0.0f) {
                            if (diag[0] != diag[1] || diag[1] != diag[2] || diag[0] < 14u) {
                                return RHITestResult::fail("Non-reflection geometry pixel in dedicatedReflectionRays was not lit gray");
                            }
                            ++grayPixels;
                        } else if (spec[3] < 0.01f) {
                            if (diag[0] < 250u || diag[1] != 0u || diag[2] != 0u) {
                                return RHITestResult::fail("Mirror pixel in dedicatedReflectionRays was not full red");
                            }
                            ++mirrorRedPixels;
                        } else if (fade > 0.1f && fade < 0.9f) {
                            if (!(diag[0] > diag[1] && diag[1] == diag[2] && diag[1] > 0u)) {
                                return RHITestResult::fail("Partial-fade pixel in dedicatedReflectionRays did not blend red over gray");
                            }
                            ++fadePixels;
                        }
                    }
                    if (skyPixels < 32u || grayPixels < 32u || mirrorRedPixels < 32u || fadePixels < 32u) {
                        return RHITestResult::fail("Insufficient dedicatedReflectionRays pixel coverage: sky=" +
                            std::to_string(skyPixels) + " gray=" + std::to_string(grayPixels) +
                            " mirror=" + std::to_string(mirrorRedPixels) + " fade=" + std::to_string(fadePixels));
                    }
                    continue;
                }

                const auto snapshot = resolveWorldEnvironment(&document, &world);
                const auto packedFog = builtin_pass::packLumenHeightFogParams(snapshot, true);
                if (packedFog.albedoAndFlags[3] <= 0.0f) {
                    return RHITestResult::fail("Expected active height fog params on frame " + std::to_string(frame));
                }

                if (std::memcmp(noFogReflBytes, fogReflBytes, rgba16Bytes) == 0) {
                    return RHITestResult::fail("Active scene fog did not alter reflection radiance on frame " +
                        std::to_string(frame));
                }

                for (size_t pixel = 0; pixel < pixelCount; ++pixel) {
                    const auto rayData = readH4(rayBytes, pixel);
                    if (rayData[3] <= 0.0f) { continue; }
                    const auto pos = readF4(posBytes, pixel);
                    const auto trace = readF4(traceBytes, pixel);
                    const auto noFog = readH4(noFogReflBytes, pixel);
                    const auto fogged = readH4(fogReflBytes, pixel);
                    if (std::lround(trace[3]) == 4) { continue; } // kCacheSceneMismatch
                    const bool isHit = std::lround(trace[1]) == 2; // kGlobalDistanceFieldHit
                    if (!isHit && (noFog[0] != 0.0f || noFog[1] != 0.0f || noFog[2] != 0.0f)) {
                        return RHITestResult::fail("heightFog=false leaked non-zero miss radiance on frame " +
                            std::to_string(frame));
                    }

                    const auto fogRef = evaluateLumenHeightFogReference(packedFog, {pos[0], pos[1], pos[2]},
                        {rayData[0], rayData[1], rayData[2]}, trace[0], isHit);
                    std::array<float, 3> expected{
                        noFog[0] * fogRef[3] + fogRef[0],
                        noFog[1] * fogRef[3] + fogRef[1],
                        noFog[2] * fogRef[3] + fogRef[2],
                    };
                    const float maxExpected = std::max({expected[0], expected[1], expected[2]});
                    if (maxExpected > kMaxRayIntensity) {
                        const float scale = kMaxRayIntensity / maxExpected;
                        for (float& c : expected) { c *= scale; }
                    }
                    for (size_t c = 0; c < 3; ++c) {
                        const double err = std::abs(double(fogged[c]) - double(expected[c]));
                        maxFogError = std::isfinite(fogged[c]) ? std::max(maxFogError, err) : std::numeric_limits<double>::infinity();
                        const double tol = std::max(0.02, 0.02 * std::abs(double(expected[c])));
                        if (!(err <= tol)) {
                            return RHITestResult::fail("Height fog reflection mismatch on frame " + std::to_string(frame) +
                                " pixel " + std::to_string(pixel) + " ch " + std::to_string(c) +
                                " got " + std::to_string(fogged[c]) + " expected " + std::to_string(expected[c]) +
                                " isHit=" + std::to_string(isHit));
                        }
                    }

                    if (frame == 1) {
                        const float noFogMax = std::max({noFog[0], noFog[1], noFog[2]});
                        if (isHit && fogRef[3] < 0.99f && noFogMax > 0.05f) { ++hitPixelsChecked; }
                        if (!isHit) {
                            const auto shortDistRef = evaluateLumenHeightFogReference(packedFog, {pos[0], pos[1], pos[2]},
                                {rayData[0], rayData[1], rayData[2]}, kMaxTraceDistance, true);
                            if (fogged[0] > 0.5f && shortDistRef[0] < 0.15f) { ++missPixelsChecked; }
                        }
                    } else if (frame == 2 && !isHit && fogged[0] > 0.1f) {
                        ++directionalMissPixels;
                    }
                }
            }

            if (hitPixelsChecked < 32u || missPixelsChecked < 32u || directionalMissPixels < 32u) {
                return RHITestResult::fail("Insufficient height fog reflection coverage: hits=" +
                    std::to_string(hitPixelsChecked) + " farMisses=" + std::to_string(missPixelsChecked) +
                    " sunMisses=" + std::to_string(directionalMissPixels));
            }

            // Regression: rotating the sun while heightFog + volumetricFog are active must preserve
            // reflection temporal history, smoothly accelerate convergence via globalLightingFastUpdate,
            // recover back to higher frame counts once static, and still reset when fog medium changes.
            const auto measureGlossyTemporalFrames = [&](const std::vector<std::byte>& bytes,
                float& avgFrames, float& maxFrames, uint32_t& glossyCount) {
                const auto* posBytes = bytes.data() + outputOffset(0);
                const auto* specBytes = bytes.data() + outputOffset(1);
                const auto* stateBytes = bytes.data() + outputOffset(10);
                double sum = 0.0;
                maxFrames = 0.0f;
                glossyCount = 0;
                for (size_t pixel = 0; pixel < pixelCount; ++pixel) {
                    const auto pos = readF4(posBytes, pixel);
                    const auto spec = readH4(specBytes, pixel);
                    if (pos[3] <= 0.0f) { continue; }
                    const bool hasSpec = spec[0] > 0.0f || spec[1] > 0.0f || spec[2] > 0.0f;
                    const float fade = std::clamp((kMaxRoughness - spec[3]) * 10.0f, 0.0f, 1.0f);
                    if (!hasSpec || fade <= 0.1f || spec[3] < 0.05f) { continue; }
                    const auto state = readH2(stateBytes, pixel);
                    sum += state[0];
                    maxFrames = std::max(maxFrames, state[0]);
                    ++glossyCount;
                }
                avgFrames = glossyCount > 0 ? float(sum / double(glossyCount)) : 0.0f;
            };

            std::vector<std::byte> convergedBytes;
            for (int i = 0; i < 10; ++i) {
                convergedBytes = executeAndReadback();
            }
            float convergedAvg = 0.0f, convergedMax = 0.0f;
            uint32_t glossyCount = 0;
            measureGlossyTemporalFrames(convergedBytes, convergedAvg, convergedMax, glossyCount);
            if (glossyCount < 32u || !(convergedMax >= 6.0f)) {
                return RHITestResult::fail("ReflectionsFog failed to accumulate glossy history before sun rotation: count=" +
                    std::to_string(glossyCount) + " maxFrames=" + std::to_string(convergedMax));
            }

            environment.sun.direction = float3(0.08f, -0.32f, -0.9440339f);
            if (!world.setWorldEnvironment(environment)) {
                return RHITestResult::fail("Failed to rotate sun during heightFog reflection test");
            }
            const auto rotatedBytes = executeAndReadback();
            float rotatedAvg = 0.0f, rotatedMax = 0.0f;
            measureGlossyTemporalFrames(rotatedBytes, rotatedAvg, rotatedMax, glossyCount);
            if (!(rotatedAvg >= 1.5f) || !(rotatedMax <= 4.5f)) {
                return RHITestResult::fail("ReflectionsFog with heightFog failed to preserve & accelerate history on sun rotation: avg=" +
                    std::to_string(rotatedAvg) + " max=" + std::to_string(rotatedMax));
            }

            std::vector<std::byte> recoveredBytes;
            for (int i = 0; i < 14; ++i) {
                recoveredBytes = executeAndReadback();
            }
            float recoveredAvg = 0.0f, recoveredMax = 0.0f;
            measureGlossyTemporalFrames(recoveredBytes, recoveredAvg, recoveredMax, glossyCount);
            if (!(recoveredMax >= 6.0f)) {
                return RHITestResult::fail("ReflectionsFog did not recover accumulation count after sun stopped rotating: max=" +
                    std::to_string(recoveredMax));
            }

            environment.volumetricFog.density = 0.35f;
            if (!world.setWorldEnvironment(environment)) {
                return RHITestResult::fail("Failed to edit volumetricFog density during reflection test");
            }
            const auto fogMediumEditBytes = executeAndReadback();
            float mediumEditAvg = 0.0f, mediumEditMax = 0.0f;
            measureGlossyTemporalFrames(fogMediumEditBytes, mediumEditAvg, mediumEditMax, glossyCount);
            if (mediumEditMax != 0.0f) {
                return RHITestResult::fail("ReflectionsFog retained stale history after volumetricFog medium density edit: max=" +
                    std::to_string(mediumEditMax));
            }

            if (context.validationMessageCount && context.validationMessageCount->load() != errors) {
                return RHITestResult::fail("Vulkan validation reported an error during Lumen reflection fog/diagnostic test");
            }
            return RHITestResult::pass("Verified reflection analytical height fog (hits=" + std::to_string(hitPixelsChecked) +
                ", 1e13f misses=" + std::to_string(missPixelsChecked) + ", sun misses=" + std::to_string(directionalMissPixels) +
                ", maxErr=" + std::to_string(maxFogError) + ") and dedicatedReflectionRays (sky=" + std::to_string(skyPixels) +
                ", gray=" + std::to_string(grayPixels) + ", mirror=" + std::to_string(mirrorRedPixels) +
                ", fade=" + std::to_string(fadePixels) + ") across fused/classified/half-res modes");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(LumenReflectionHeightFogAndDiagnosticTest);

class LumenReflectionHWRTTest final : public RHITest
{
public:
    LumenReflectionHWRTTest()
    {
        name = "lumen_reflection_hwrt";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            bench::ValidationRecorder validation;
            auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
                context.enableValidation, true, false, context.enableValidation, validation.sink()));
            if (hasError(created, Error::Unsupported)) {
                return RHITestResult::skip("Ray-query Vulkan device is unavailable");
            }
            if (!created) {
                return RHITestResult::fail("Failed to create ray-query device for LumenReflectionHWRTTest");
            }
            std::unique_ptr<Device> device = std::move(*created);
            const auto caps = device->capabilities();
            if (!caps.meshShader || !caps.taskShader || !caps.geometryShader || !caps.bindlessDescriptorHeap ||
                !caps.rayQuery || !caps.rayTracingAccelerationStructure || !caps.clusterAccelerationStructure) {
                return RHITestResult::skip("Lumen reflection HWRT requires mesh/task/bindless, rayQuery, RTAS, and CLAS");
            }
            Queue* graphicsQueue = device->getQueue(QueueType::Graphics);
            Queue* computeQueue = device->getQueue(QueueType::Compute);
            if (!graphicsQueue) {
                return RHITestResult::fail("Missing graphics queue on ray-query device");
            }
            const bool hasAsyncQueue = computeQueue && !computeQueue->sameQueue(*graphicsQueue);

            scene::SceneDocument document;
            const auto path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/Lumen/CornellBox.metallic_scene.json";
            if (!document.load(path)) {
                return RHITestResult::fail("Load Cornell box: " + document.documentWarning() + document.lastLoadResult().error);
            }
            const auto& gi = document.realtimeGI();
            if (!gi || gi->meshCardPaths.empty()) {
                return RHITestResult::fail("CornellBox is missing realtime GI meshCardPaths");
            }
            if (document.materials().size() < 4) {
                return RHITestResult::fail("Unexpected CornellBox material count");
            }

            // Material 0 (Floor, Ceiling, BackWall): mirror -> Floor/Ceiling hit walls, BackWall misses out open front.
            // Materials 1 & 2 (LeftWall, RightWall): matte rough (1.0) + bright opposing Red/Green emissive.
            // Material 3 (ShortBlock, TallBlock): roughness 0.35 (partial fade 0.5 at maxRoughness 0.4), zero emissive so
            //   flattening ShortBlock into a 2cm dark wall cleanly occludes LeftWall reflections on Frame 2.
            {
                auto mirror = document.materials()[0];
                mirror.roughnessFactor = 0.0f;
                mirror.metallicFactor = 0.8f;
                mirror.specularFactor = 1.0f;
                if (!document.setMaterialProperties(0, mirror)) {
                    return RHITestResult::fail("Failed to configure CornellBox mirror material");
                }
                auto leftWall = document.materials()[1];
                leftWall.emissiveFactor = float3(2.5f, 0.25f, 0.15f);
                if (!document.setMaterialProperties(1, leftWall)) {
                    return RHITestResult::fail("Failed to configure CornellBox red left wall material");
                }
                auto rightWall = document.materials()[2];
                rightWall.emissiveFactor = float3(0.05f, 2.5f, 0.15f);
                if (!document.setMaterialProperties(2, rightWall)) {
                    return RHITestResult::fail("Failed to configure CornellBox green right wall material");
                }
                auto blocks = document.materials()[3];
                blocks.roughnessFactor = 0.35f;
                blocks.metallicFactor = 0.8f;
                blocks.specularFactor = 1.0f;
                blocks.emissiveFactor = float3(0.0f, 0.0f, 0.0f);
                if (!document.setMaterialProperties(3, blocks)) {
                    return RHITestResult::fail("Failed to configure CornellBox block material");
                }
            }

            scene::SceneEntity shortBlock = scene::kNullSceneEntity;
            for (const auto& node : document.renderNodes()) {
                if (node.materialIndex == 3 && node.worldMatrix.a[12] < 0.0f) {
                    shortBlock = node.object;
                    break;
                }
            }
            if (shortBlock == scene::kNullSceneEntity) {
                return RHITestResult::fail("Could not locate CornellBox Short Block entity for thin-blocker test");
            }

            const auto toJsonPaths = [](const auto& paths) {
                auto array = RenderGraphProperties::array();
                for (const auto& entry : paths) { array.push_back(entry.generic_string()); }
                return array;
            };

            constexpr uint32_t width = 128u, height = 96u;
            constexpr size_t pixelCount = size_t(width) * height;
            constexpr float kMaxTraceDistance = 2.5f;
            constexpr float kMaxRoughness = 0.4f;
            constexpr float kMaxRayIntensity = 40.0f;

            RenderWorld world;
            world.setScene(&document);
            world.setEnvironment({.enabled = false, .visible = false});

            RenderView view;
            view.setRenderResolution(width, height);
            if (!view.setCamera({.eye = {0.0f, 1.0f, 3.2f}, .center = {0.0f, 1.0f, 0.0f}, .up = {0.0f, 1.0f, 0.0f},
                    .fovDegrees = 62.0f, .nearPlane = 0.05f, .farPlane = 50.0f, .orthographic = false})) {
                return RHITestResult::fail("Failed to configure HWRT CornellBox camera");
            }

            const auto buildBaseHwrtGraph = [&](RenderGraph& g) -> bool {
                const auto edge = [&](std::string_view from, std::string_view src, std::string_view to, std::string_view dst) {
                    return g.addEdge(makeRenderGraphFieldName(from, src), makeRenderGraphFieldName(to, dst));
                };
                if (!g.addNode("VisibilityBufferPass", "VBuffer", {{"visualization", "none"},
                        {"enableClusterRtx", true}, {"initialLoad", true}}) ||
                    !g.addNode("VisibilityBufferDeferredPass", "Deferred", {{"materialBinning", false},
                        {"outputLinear", true}, {"exportLumenReceivers", true}, {"exportLumenSpecular", true}}) ||
                    !g.addNode("LumenSurfaceCachePass", "SurfaceCache", {{"meshCardPaths", toJsonPaths(gi->meshCardPaths)},
                        {"atlasSize", 512}, {"tileResolution", 32}, {"shadowedLighting", true},
                        {"hardwareSunShadows", true}, {"hardwarePunctualShadows", true}, {"hardwareRectShadows", true},
                        {"objectCardRanges", true}, {"persistentCards", false}})) {
                    return false;
                }
                for (const auto* field : {"visibility", "rasterInfo", "domain", "depth"}) {
                    if (!edge("VBuffer", field, "Deferred", field)) { return false; }
                }
                return edge("VBuffer", "accelerationStructure", "SurfaceCache", "accelerationStructure");
            };

            const auto addHwrtReflectionNode = [&](RenderGraph& g, const char* name, RenderGraphProperties props,
                bool wireSceneColor) -> bool {
                const auto edge = [&](std::string_view from, std::string_view src, std::string_view to, std::string_view dst) {
                    return g.addEdge(makeRenderGraphFieldName(from, src), makeRenderGraphFieldName(to, dst));
                };
                props["hardwareRayTracing"] = true;
                props["maxTraceDistance"] = kMaxTraceDistance;
                props["maxRoughness"] = kMaxRoughness;
                props["maxRayIntensity"] = kMaxRayIntensity;
                if (!g.addNode("LumenReflectionPass", name, std::move(props))) { return false; }
                if (!edge("VBuffer", "accelerationStructure", name, "accelerationStructure")) { return false; }
                constexpr std::array surfaceBindings{std::pair{"cards", "cards"}, std::pair{"scene", "cardScene"},
                    std::pair{"depth", "cardDepth"}, std::pair{"lighting", "cardLighting"}};
                for (const auto& [src, dst] : surfaceBindings) {
                    if (!edge("SurfaceCache", src, name, dst)) { return false; }
                }
                if (!edge("Deferred", "lumenPosition", name, "position") ||
                    !edge("Deferred", "lumenNormal", name, "normal") ||
                    !edge("Deferred", "lumenSpecular", name, "specular")) {
                    return false;
                }
                if (wireSceneColor && !edge("Deferred", "color", name, "sceneColor")) { return false; }
                return true;
            };

            // Verify explicit mutual exclusion: hardwareRayTracing + detailTracing must fail compile cleanly.
            {
                RenderGraph invalidGraph;
                if (!buildBaseHwrtGraph(invalidGraph) ||
                    !addHwrtReflectionNode(invalidGraph, "InvalidReflections",
                        {{"detailTracing", true}, {"traceOnly", true},
                            {"detailDistanceFieldPaths", toJsonPaths(gi->distanceFieldPaths)}}, false)) {
                    return RHITestResult::fail("Failed to construct detailTracing mutual-exclusion check graph");
                }
                invalidGraph.markOutput("InvalidReflections.bilateralReflections");
                RenderGraphExecutor invalidExec;
                invalidExec.bindRenderView(&view);
                invalidExec.bindRenderWorld(&world);
                std::string rejectLog;
                if (invalidExec.compile(*device, invalidGraph, width, height, rejectLog)) {
                    return RHITestResult::fail("LumenReflectionPass unexpectedly accepted hardwareRayTracing=true with detailTracing=true");
                }
            }

            // Build pure-HWRT zero-GDF/zero-MeshSDF reflection test graph covering fused, classified full-res,
            // and half-res + traceOnly + asyncCompute modes.
            RenderGraph graph;
            if (!buildBaseHwrtGraph(graph) ||
                !addHwrtReflectionNode(graph, "ReflectionsHwrtNoFog", {{"heightFog", false}, {"traceOnly", true}}, false) ||
                !addHwrtReflectionNode(graph, "ReflectionsHwrtFused",
                    {{"heightFog", true}, {"exportDedicatedReflectionRays", true}}, true) ||
                !addHwrtReflectionNode(graph, "ReflectionsHwrtClassified",
                    {{"heightFog", true}, {"classifiedTracing", true}, {"traceOnly", true},
                        {"exportDedicatedReflectionRays", true}}, false) ||
                !addHwrtReflectionNode(graph, "ReflectionsHwrtHalfAsync",
                    {{"heightFog", true}, {"classifiedTracing", true}, {"downsampleFactor", 2},
                        {"traceOnly", true}, {"asyncCompute", hasAsyncQueue},
                        {"exportDedicatedReflectionRays", true}}, false)) {
                return RHITestResult::fail("Failed to build zero-GDF HWRT reflection graph");
            }
            if (graph.findNode("GlobalDistanceFieldPages") != nullptr) {
                return RHITestResult::fail("Pure-HWRT reflection test graph must not contain GlobalDistanceFieldPages");
            }

            constexpr uint64_t rgba32Bytes = pixelCount * 16;
            constexpr uint64_t rgba16Bytes = pixelCount * 8;
            constexpr uint64_t rgba8Bytes = pixelCount * 4;
            const std::array outputs{
                "Deferred.lumenPosition",
                "Deferred.lumenSpecular",
                "ReflectionsHwrtNoFog.reflections",
                "ReflectionsHwrtNoFog.trace",
                "ReflectionsHwrtNoFog.rayData",
                "ReflectionsHwrtFused.reflections",
                "ReflectionsHwrtFused.dedicatedReflectionRays",
                "ReflectionsHwrtClassified.reflections",
                "ReflectionsHwrtClassified.dedicatedReflectionRays",
                "ReflectionsHwrtHalfAsync.bilateralReflections",
                "ReflectionsHwrtHalfAsync.dedicatedReflectionRays",
                "ReflectionsHwrtFused.color",
            };
            const std::array<uint64_t, outputs.size()> sizes{
                rgba32Bytes, rgba16Bytes, rgba16Bytes, rgba32Bytes, rgba16Bytes,
                rgba16Bytes, rgba8Bytes, rgba16Bytes, rgba8Bytes, rgba16Bytes, rgba8Bytes, rgba32Bytes,
            };
            uint64_t totalReadbackBytes = 0;
            for (size_t i = 0; i < outputs.size(); ++i) {
                graph.markOutput(outputs[i]);
                totalReadbackBytes += sizes[i];
            }

            auto readback = checked(device->createBuffer({.size = totalReadbackBytes,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}),
                "allocate HWRT reflection readback");

            RenderGraphExecutor executor;
            executor.bindRenderView(&view);
            executor.bindRenderWorld(&world);
            std::string log;
            if (!executor.compile(*device, graph, width, height, log)) {
                return RHITestResult::fail("Compile HWRT reflection graph: " + log);
            }

            const RenderGraphSubmitDesc submit{
                .graphicsQueue = graphicsQueue,
                .computeQueue = hasAsyncQueue ? computeQueue : nullptr,
                .recordingWorkerLimit = 1,
            };

            const auto executeAndReadback = [&]() -> std::vector<std::byte> {
                checked(executor.execute(submit), "execute HWRT reflection graph");
                checked(executor.waitForSubmittedWork(), "wait for HWRT reflection graph");
                bench::GPUCommands capture(*graphicsQueue);
                checked(capture.initialize(*device), "begin HWRT reflection capture");
                uint64_t offset = 0;
                for (size_t i = 0; i < outputs.size(); ++i) {
                    auto& resource = *executor.outputResource(outputs[i]);
                    checked(executor.transitionOutput(*capture.commands, outputs[i], ResourceState::TransferSource),
                        "transition HWRT reflection output");
                    checked(capture.commands->copyTextureToBuffer({.texture = resource.texture,
                        .buffer = checked(readback->slice({offset, sizes[i]}), "HWRT reflection readback slice"),
                        .width = resource.desc.width, .height = resource.desc.height, .depth = resource.desc.depth,
                        .layerCount = resource.desc.layerCount}), "copy HWRT reflection output");
                    offset += sizes[i];
                }
                const BufferBarrierDesc host{.buffer = readback.get(),
                    .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                    .after = {PipelineStageBits::Host, AccessBits::HostRead}};
                checked(capture.commands->synchronize({.buffers = {&host, 1}}), "publish HWRT reflection readback");
                checked(capture.submitAndWait(), "submit HWRT reflection readback");
                readback->invalidate();
                const auto* mapped = static_cast<const std::byte*>(readback->map());
                if (!mapped) { throw std::runtime_error("Could not map HWRT reflection readback buffer"); }
                std::vector<std::byte> bytes(mapped, mapped + totalReadbackBytes);
                readback->unmap();
                return bytes;
            };

            const auto outputOffset = [&](size_t index) {
                uint64_t offset = 0;
                for (size_t i = 0; i < index; ++i) { offset += sizes[i]; }
                return offset;
            };
            const auto readF4 = [](const std::byte* base, size_t pixel) {
                std::array<float, 4> value{};
                std::memcpy(value.data(), base + pixel * 16, 16);
                return value;
            };
            const auto readH4 = [](const std::byte* base, size_t pixel) {
                std::array<uint16_t, 4> raw{};
                std::memcpy(raw.data(), base + pixel * 8, 8);
                return std::array<float, 4>{decodeHalf(raw[0]), decodeHalf(raw[1]), decodeHalf(raw[2]), decodeHalf(raw[3])};
            };
            const auto readU8x4 = [](const std::byte* base, size_t pixel) {
                std::array<uint8_t, 4> value{};
                std::memcpy(value.data(), base + pixel * 4, 4);
                return value;
            };
            const auto verifyFiniteImages = [&](const std::vector<std::byte>& bytes, const char* label) -> std::string {
                for (size_t idx : {size_t(2), size_t(5), size_t(7), size_t(9)}) {
                    const auto* base = bytes.data() + outputOffset(idx);
                    for (size_t p = 0; p < pixelCount; ++p) {
                        const auto v = readH4(base, p);
                        for (float c : v) {
                            if (!std::isfinite(c)) {
                                return std::string(label) + ": non-finite FP16 reflection pixel in " + outputs[idx];
                            }
                        }
                    }
                }
                const auto* colorBase = bytes.data() + outputOffset(11);
                for (size_t p = 0; p < pixelCount; ++p) {
                    const auto v = readF4(colorBase, p);
                    for (float c : v) {
                        if (!std::isfinite(c)) {
                            return std::string(label) + ": non-finite composite color pixel";
                        }
                    }
                }
                return {};
            };

            auto environment = document.worldEnvironment();
            environment.sun.enabled = false;
            environment.moon.enabled = false;
            environment.volumetricFog.enabled = false;
            if (!world.setWorldEnvironment(environment)) {
                return RHITestResult::fail("Failed to initialize HWRT test environment");
            }

            // Frame 0: unoccluded mirror reflection + fused/classified/half-async parity + dedicatedReflectionRays.
            const auto frame0 = executeAndReadback();
            if (auto err = verifyFiniteImages(frame0, "Frame 0"); !err.empty()) { return RHITestResult::fail(err); }
            if (hasAsyncQueue && executor.executionStats().asyncComputeBranches == 0u) {
                return RHITestResult::fail("ReflectionsHwrtHalfAsync asyncCompute=true did not execute on the async compute queue");
            }
            {
                const auto* posBytes = frame0.data() + outputOffset(0);
                const auto* specBytes = frame0.data() + outputOffset(1);
                const auto* noFogRefl = frame0.data() + outputOffset(2);
                const auto* traceBytes = frame0.data() + outputOffset(3);
                const auto* fusedRefl = frame0.data() + outputOffset(5);
                const auto* fusedDiag = frame0.data() + outputOffset(6);
                const auto* classRefl = frame0.data() + outputOffset(7);
                const auto* classDiag = frame0.data() + outputOffset(8);
                const auto* halfAsyncBilateral = frame0.data() + outputOffset(9);
                const auto* halfAsyncDiag = frame0.data() + outputOffset(10);

                if (std::memcmp(fusedRefl, classRefl, rgba16Bytes) != 0) {
                    return RHITestResult::fail("Frame 0: HWRT fused and classified reflections diverged");
                }
                if (std::memcmp(noFogRefl, fusedRefl, rgba16Bytes) != 0) {
                    return RHITestResult::fail("Frame 0: disabled fog altered HWRT reflection radiance");
                }
                if (std::memcmp(fusedDiag, classDiag, rgba8Bytes) != 0 ||
                    std::memcmp(fusedDiag, halfAsyncDiag, rgba8Bytes) != 0) {
                    return RHITestResult::fail("Frame 0: HWRT dedicatedReflectionRays differed across fused/classified/half-async modes");
                }

                uint32_t skyPixels = 0, grayPixels = 0, mirrorRedPixels = 0, fadePixels = 0;
                std::vector<size_t> leftWallMirrorPixels;
                std::vector<size_t> rightWallMirrorPixels;
                double openLeftRedSum = 0.0, openRightGreenSum = 0.0, halfAsyncLeftRedSum = 0.0;
                for (size_t p = 0; p < pixelCount; ++p) {
                    const auto pos = readF4(posBytes, p);
                    const auto spec = readH4(specBytes, p);
                    const auto diag = readU8x4(fusedDiag, p);
                    if (diag[3] != 255u) {
                        return RHITestResult::fail("HWRT dedicatedReflectionRays alpha must be 255");
                    }
                    if (pos[3] <= 0.0f) {
                        if (diag[0] != 0u || diag[1] != 0u || diag[2] != 0u) {
                            return RHITestResult::fail("HWRT dedicatedReflectionRays sky pixel was not black");
                        }
                        ++skyPixels;
                        continue;
                    }
                    const bool hasSpec = spec[0] > 0.0f || spec[1] > 0.0f || spec[2] > 0.0f;
                    const float fade = std::clamp((kMaxRoughness - spec[3]) * 10.0f, 0.0f, 1.0f);
                    if (!hasSpec || fade <= 0.0f) {
                        if (diag[0] != diag[1] || diag[1] != diag[2] || diag[0] < 14u) {
                            return RHITestResult::fail("HWRT dedicatedReflectionRays rough surface was not lit gray");
                        }
                        ++grayPixels;
                    } else if (spec[3] < 0.01f) {
                        if (diag[0] < 250u || diag[1] != 0u || diag[2] != 0u) {
                            return RHITestResult::fail("HWRT dedicatedReflectionRays mirror pixel was not full red");
                        }
                        ++mirrorRedPixels;
                    } else if (fade > 0.1f && fade < 0.9f) {
                        if (!(diag[0] > diag[1] && diag[1] == diag[2] && diag[1] > 0u)) {
                            return RHITestResult::fail("HWRT dedicatedReflectionRays partial-fade pixel did not blend red over gray");
                        }
                        ++fadePixels;
                    }

                    if ((pos[1] < 0.02f || pos[1] > 1.98f) && spec[3] < 0.01f) {
                        const auto trace = readF4(traceBytes, p);
                        const auto refl = readH4(fusedRefl, p);
                        if (std::lround(trace[1]) == 10) { // kReflectionHardwareHit
                            if (pos[0] > -0.92f && refl[0] > 0.8f && refl[0] > refl[1] * 2.0f && refl[0] > refl[2] * 2.0f) {
                                leftWallMirrorPixels.push_back(p);
                                openLeftRedSum += refl[0];
                                halfAsyncLeftRedSum += readH4(halfAsyncBilateral, p)[0];
                            } else if (pos[0] < 0.92f && refl[1] > 0.8f && refl[1] > refl[0] * 2.0f && refl[1] > refl[2] * 2.0f) {
                                rightWallMirrorPixels.push_back(p);
                                openRightGreenSum += refl[1];
                            }
                        }
                    }
                }
                if (skyPixels < 32u || grayPixels < 32u || mirrorRedPixels < 32u || fadePixels < 32u) {
                    return RHITestResult::fail("Insufficient HWRT dedicatedReflectionRays coverage: sky=" +
                        std::to_string(skyPixels) + " gray=" + std::to_string(grayPixels) +
                        " mirror=" + std::to_string(mirrorRedPixels) + " fade=" + std::to_string(fadePixels));
                }
                if (leftWallMirrorPixels.size() < 32u || rightWallMirrorPixels.size() < 32u) {
                    return RHITestResult::fail("Insufficient HWRT mirror reflections off Left/Right walls: left=" +
                        std::to_string(leftWallMirrorPixels.size()) + " right=" + std::to_string(rightWallMirrorPixels.size()));
                }
                const double openLeftRed = openLeftRedSum / double(leftWallMirrorPixels.size());
                const double openRightGreen = openRightGreenSum / double(rightWallMirrorPixels.size());
                const double halfAsyncLeftRed = halfAsyncLeftRedSum / double(leftWallMirrorPixels.size());
                if (!(halfAsyncLeftRed > 0.5)) {
                    return RHITestResult::fail("Half-res async HWRT reflection lost Left Wall mirror radiance: " +
                        std::to_string(halfAsyncLeftRed));
                }

                // Frame 1: UT-03 analytical exponential height fog on HWRT hits and 1e13f misses.
                environment.volumetricFog.enabled = true;
                environment.volumetricFog.density = 0.80f;
                environment.volumetricFog.heightFalloff = 0.2f;
                environment.volumetricFog.heightMeters = 0.0f;
                environment.volumetricFog.secondDensity = 0.0f;
                environment.volumetricFog.emissive = float3(1.0f, 0.25f, 0.0f);
                environment.volumetricFog.albedo = float3(1.0f, 1.0f, 1.0f);
                environment.volumetricFog.extinctionScale = 1.0f;
                environment.volumetricFog.startDistanceMeters = 0.0f;
                if (!world.setWorldEnvironment(environment)) {
                    return RHITestResult::fail("Failed to enable height fog on HWRT Frame 1");
                }
                const auto frame1 = executeAndReadback();
                if (auto err = verifyFiniteImages(frame1, "Frame 1"); !err.empty()) { return RHITestResult::fail(err); }
                uint32_t hwrtHitFogPixels = 0, hwrtFarMissFogPixels = 0;
                double maxFogErr = 0.0;
                {
                    const auto* f1Pos = frame1.data() + outputOffset(0);
                    const auto* f1NoFog = frame1.data() + outputOffset(2);
                    const auto* f1Trace = frame1.data() + outputOffset(3);
                    const auto* f1Ray = frame1.data() + outputOffset(4);
                    const auto* f1Fog = frame1.data() + outputOffset(5);
                    const auto* f1Class = frame1.data() + outputOffset(7);
                    if (std::memcmp(f1Fog, f1Class, rgba16Bytes) != 0) {
                        return RHITestResult::fail("Frame 1: HWRT fused and classified fogged reflections diverged");
                    }
                    if (std::memcmp(f1NoFog, f1Fog, rgba16Bytes) == 0) {
                        return RHITestResult::fail("Frame 1: active height fog did not alter HWRT reflection radiance");
                    }
                    const auto packedFog = builtin_pass::packLumenHeightFogParams(
                        resolveWorldEnvironment(&document, &world), true);
                    for (size_t p = 0; p < pixelCount; ++p) {
                        const auto rayData = readH4(f1Ray, p);
                        if (rayData[3] <= 0.0f) { continue; }
                        const auto pos = readF4(f1Pos, p);
                        const auto trace = readF4(f1Trace, p);
                        const auto noFog = readH4(f1NoFog, p);
                        const auto fogged = readH4(f1Fog, p);
                        const bool isHit = std::lround(trace[1]) == 10; // kReflectionHardwareHit
                        if (!isHit && (noFog[0] != 0.0f || noFog[1] != 0.0f || noFog[2] != 0.0f)) {
                            return RHITestResult::fail("Frame 1: HWRT heightFog=false leaked non-zero miss radiance");
                        }
                        const auto fogRef = evaluateLumenHeightFogReference(packedFog, {pos[0], pos[1], pos[2]},
                            {rayData[0], rayData[1], rayData[2]}, trace[0], isHit);
                        std::array<float, 3> expected{
                            noFog[0] * fogRef[3] + fogRef[0],
                            noFog[1] * fogRef[3] + fogRef[1],
                            noFog[2] * fogRef[3] + fogRef[2],
                        };
                        const float maxExp = std::max({expected[0], expected[1], expected[2]});
                        if (maxExp > kMaxRayIntensity) {
                            const float s = kMaxRayIntensity / maxExp;
                            for (float& c : expected) { c *= s; }
                        }
                        for (size_t c = 0; c < 3; ++c) {
                            const double err = std::abs(double(fogged[c]) - double(expected[c]));
                            maxFogErr = std::max(maxFogErr, err);
                            const double tol = std::max(0.02, 0.02 * std::abs(double(expected[c])));
                            if (!(err <= tol)) {
                                return RHITestResult::fail("Frame 1: HWRT height fog mismatch pixel " + std::to_string(p) +
                                    " ch " + std::to_string(c) + " got " + std::to_string(fogged[c]) +
                                    " expected " + std::to_string(expected[c]) + " isHit=" + std::to_string(isHit));
                            }
                        }
                        const float noFogMax = std::max({noFog[0], noFog[1], noFog[2]});
                        if (isHit && fogRef[3] < 0.99f && noFogMax > 0.05f) { ++hwrtHitFogPixels; }
                        if (!isHit) {
                            const auto shortRef = evaluateLumenHeightFogReference(packedFog, {pos[0], pos[1], pos[2]},
                                {rayData[0], rayData[1], rayData[2]}, kMaxTraceDistance, true);
                            if (fogged[0] > 0.5f && shortRef[0] < 0.15f) { ++hwrtFarMissFogPixels; }
                        }
                    }
                    if (hwrtHitFogPixels < 32u || hwrtFarMissFogPixels < 32u) {
                        return RHITestResult::fail("Insufficient HWRT height fog coverage: hits=" +
                            std::to_string(hwrtHitFogPixels) + " farMisses=" + std::to_string(hwrtFarMissFogPixels));
                    }
                }

                // Frame 2: disable fog and slide ShortBlock flattened to a 2cm dark wall 3cm in front of LeftWall
                // (x = -0.96, thickness 2cm << GDF voxel size) to prove triangle-accurate HWRT thin-blocker occlusion.
                environment.volumetricFog.enabled = false;
                if (!world.setWorldEnvironment(environment)) {
                    return RHITestResult::fail("Failed to disable fog for HWRT thin-blocker frame");
                }
                float4x4 blockerMatrix = float4x4::Identity();
                blockerMatrix.a[0] = 0.01f / 0.29f;
                blockerMatrix.a[5] = 0.995f / 0.28f;
                blockerMatrix.a[10] = 0.95f / 0.27f;
                blockerMatrix.a[12] = -0.96f;
                blockerMatrix.a[13] = 1.0f;
                blockerMatrix.a[14] = 0.0f;
                if (!document.setObjectWorldMatrix(shortBlock, blockerMatrix)) {
                    return RHITestResult::fail("Failed to move thin 2cm blocker in front of Left Wall");
                }
                const auto frame2 = executeAndReadback();
                if (auto err = verifyFiniteImages(frame2, "Frame 2"); !err.empty()) { return RHITestResult::fail(err); }
                double blockedLeftRed = 0.0, blockedRightGreen = 0.0;
                {
                    const auto* f2Pos = frame2.data() + outputOffset(0);
                    const auto* f2Fused = frame2.data() + outputOffset(5);
                    const auto* f2Class = frame2.data() + outputOffset(7);
                    if (std::memcmp(f2Fused, f2Class, rgba16Bytes) != 0) {
                        return RHITestResult::fail("Frame 2: HWRT fused and classified thin-blocker reflections diverged");
                    }
                    double leftSum = 0.0, rightSum = 0.0;
                    uint32_t leftCount = 0, rightCount = 0;
                    for (size_t p : leftWallMirrorPixels) {
                        const auto pos = readF4(f2Pos, p);
                        if (pos[3] > 0.0f && (pos[1] < 0.02f || pos[1] > 1.98f)) {
                            leftSum += readH4(f2Fused, p)[0];
                            ++leftCount;
                        }
                    }
                    for (size_t p : rightWallMirrorPixels) {
                        const auto pos = readF4(f2Pos, p);
                        if (pos[3] > 0.0f && (pos[1] < 0.02f || pos[1] > 1.98f)) {
                            rightSum += readH4(f2Fused, p)[1];
                            ++rightCount;
                        }
                    }
                    if (leftCount < 32u || rightCount < 32u) {
                        return RHITestResult::fail("Thin-blocker frame lost Floor/Ceiling visibility: left=" +
                            std::to_string(leftCount) + " right=" + std::to_string(rightCount));
                    }
                    blockedLeftRed = leftSum / double(leftCount);
                    blockedRightGreen = rightSum / double(rightCount);
                    if (!(blockedLeftRed < openLeftRed * 0.25) || !(blockedRightGreen > openRightGreen * 0.70)) {
                        return RHITestResult::fail("2cm HWRT thin blocker failed selective occlusion: leftRed " +
                            std::to_string(openLeftRed) + " -> " + std::to_string(blockedLeftRed) +
                            ", rightGreen " + std::to_string(openRightGreen) + " -> " + std::to_string(blockedRightGreen));
                    }
                }

                // Frame 3: enable procedural skylight and verify HWRT miss sky evaluation.
                world.setEnvironment({.enabled = true, .intensity = 2.0f, .visible = true});
                const auto frame3 = executeAndReadback();
                if (auto err = verifyFiniteImages(frame3, "Frame 3"); !err.empty()) { return RHITestResult::fail(err); }
                uint32_t skyMissPixels = 0;
                {
                    const auto* f3Trace = frame3.data() + outputOffset(3);
                    const auto* f3Ray = frame3.data() + outputOffset(4);
                    const auto* f3Fused = frame3.data() + outputOffset(5);
                    const auto* f3Class = frame3.data() + outputOffset(7);
                    if (std::memcmp(f3Fused, f3Class, rgba16Bytes) != 0) {
                        return RHITestResult::fail("Frame 3: HWRT fused and classified sky reflections diverged");
                    }
                    for (size_t p = 0; p < pixelCount; ++p) {
                        if (readH4(f3Ray, p)[3] <= 0.0f) { continue; }
                        if (std::lround(readF4(f3Trace, p)[1]) == 1) { // kGlobalDistanceFieldMiss
                            const auto refl = readH4(f3Fused, p);
                            if (refl[0] + refl[1] + refl[2] > 0.3f) { ++skyMissPixels; }
                        }
                    }
                    if (skyMissPixels < 32u) {
                        return RHITestResult::fail("Frame 3: HWRT miss rays did not evaluate LumenSky (skyMissPixels=" +
                            std::to_string(skyMissPixels) + ")");
                    }
                }

                if (validation.failed()) {
                    return RHITestResult::fail("LumenReflectionHWRTTest Vulkan validation: " + validation.snapshot().dump());
                }
                return RHITestResult::pass("Verified zero-GDF HWRT reflections across fused/classified/half-async modes (leftRed " +
                    std::to_string(openLeftRed) + " -> " + std::to_string(blockedLeftRed) + " behind 2cm blocker, rightGreen " +
                    std::to_string(openRightGreen) + " -> " + std::to_string(blockedRightGreen) + ", fogHits=" +
                    std::to_string(hwrtHitFogPixels) + ", fog1e13Misses=" + std::to_string(hwrtFarMissFogPixels) +
                    ", maxFogErr=" + std::to_string(maxFogErr) + ", skyMisses=" + std::to_string(skyMissPixels) +
                    ", asyncBranches=" + std::to_string(executor.executionStats().asyncComputeBranches) + ")");
            }
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(LumenReflectionHWRTTest);

template<typename PixelFn>
std::vector<uint8_t> buildRgba32Tga(uint32_t width, uint32_t height, PixelFn&& pixelFn)
{
    std::vector<uint8_t> bytes(18u + size_t(width) * height * 4u, 0u);
    bytes[2] = 2u; // Uncompressed true-color
    bytes[12] = static_cast<uint8_t>(width & 0xffu);
    bytes[13] = static_cast<uint8_t>((width >> 8u) & 0xffu);
    bytes[14] = static_cast<uint8_t>(height & 0xffu);
    bytes[15] = static_cast<uint8_t>((height >> 8u) & 0xffu);
    bytes[16] = 32u;   // 32-bit BGRA
    bytes[17] = 0x28u; // Top-left origin + 8 alpha bits
    size_t dst = 18u;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const auto rgba = pixelFn(x, y);
            bytes[dst + 0u] = rgba[2];
            bytes[dst + 1u] = rgba[1];
            bytes[dst + 2u] = rgba[0];
            bytes[dst + 3u] = rgba[3];
            dst += 4u;
        }
    }
    return bytes;
}

bool writeAnalyticBoxCardsForReflectionTest(const std::filesystem::path& path, const scene::Scene& document,
    int32_t meshIndex, std::string& log)
{
    scene::MeshDistanceFieldGeometry geometry;
    if (!scene::getMeshDistanceFieldGeometry(document, meshIndex, geometry, log)) { return false; }
    std::array<float, 3> minimum = geometry.positions.front();
    std::array<float, 3> maximum = minimum;
    for (const auto& position : geometry.positions) {
        for (size_t axis = 0; axis < minimum.size(); ++axis) {
            minimum[axis] = std::min(minimum[axis], position[axis]);
            maximum[axis] = std::max(maximum[axis], position[axis]);
        }
    }
    std::array<float, 3> center{}, halfExtent{};
    for (size_t axis = 0; axis < center.size(); ++axis) {
        center[axis] = (minimum[axis] + maximum[axis]) * 0.5f;
        halfExtent[axis] = (maximum[axis] - minimum[axis]) * 0.5f;
    }

    scene::MeshCards field;
    field.sourceFingerprint = geometry.fingerprint;
    field.sourceMeshIndex = meshIndex;
    for (uint32_t direction = 0; direction < 6u; ++direction) {
        const uint32_t axis = direction / 2u;
        const uint32_t x = axis == 0u ? 1u : 0u;
        const uint32_t y = axis == 2u ? 1u : 2u;
        const float sign = (direction % 2u == 0u) ? -1.0f : 1.0f;
        scene::MeshCardBuildRecord card{};
        card.origin = center;
        card.origin[axis] += sign * 0.9f * halfExtent[axis];
        card.axisX[x] = 1.0f;
        card.axisY[y] = 1.0f;
        card.axisZ[axis] = sign;
        card.extent = {halfExtent[x], halfExtent[y], 0.2f * halfExtent[axis]};
        card.axisAlignedDirectionIndex = direction;
        field.cards.push_back(card);
    }
    return scene::saveMeshCards(path, field, log);
}

class LumenReflectionHWRTHitLightingAndAlphaMaskTest final : public RHITest {
public:
    LumenReflectionHWRTHitLightingAndAlphaMaskTest()
    {
        name = "lumen_reflection_hwrt_hit_lighting_and_alpha_mask";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            bench::ValidationRecorder validation;
            auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
                context.enableValidation, true, false, context.enableValidation, validation.sink()));
            if (hasError(created, Error::Unsupported)) {
                return RHITestResult::skip("Ray-query Vulkan device is unavailable");
            }
            if (!created) {
                return RHITestResult::fail("Failed to create ray-query device for Phase 3 HWRT reflection test");
            }
            std::unique_ptr<Device> device = std::move(*created);
            const auto caps = device->capabilities();
            if (!caps.meshShader || !caps.taskShader || !caps.geometryShader || !caps.bindlessDescriptorHeap ||
                !caps.rayQuery || !caps.rayTracingAccelerationStructure || !caps.clusterAccelerationStructure) {
                return RHITestResult::skip("Phase 3 HWRT reflections require mesh/task/bindless, rayQuery, RTAS, and CLAS");
            }
            Queue* graphicsQueue = device->getQueue(QueueType::Graphics);
            if (!graphicsQueue) {
                return RHITestResult::fail("Missing graphics queue on ray-query device");
            }

            constexpr uint32_t width = 320u, height = 160u;
            constexpr size_t pixelCount = size_t(width) * height;
            constexpr float kMaxTraceDistance = 12.0f;
            constexpr float kMaxRoughness = 0.4f;
            constexpr float kMaxRayIntensity = 40.0f;
            constexpr float kHitLightingThreshold = 0.2f;

            // 1. Property validation & sceneResourcesRequired contract checks.
            {
                const RenderGraphCompileContext compileCtx{
                    .device = device.get(),
                    .graphicsQueue = graphicsQueue,
                    .width = width,
                    .height = height,
                };
                const auto expectCompileReject = [&](RenderGraphProperties props, std::string_view expectedSubstr,
                    std::string_view label) -> std::string {
                    auto pass = builtin_pass::createLumenReflectionPass();
                    pass->setProperties(std::move(props));
                    std::string rejectLog;
                    if (pass->compile(compileCtx, rejectLog)) {
                        return std::string(label) + ": LumenReflectionPass unexpectedly compiled";
                    }
                    if (!expectedSubstr.empty() && rejectLog.find(expectedSubstr) == std::string::npos) {
                        return std::string(label) + ": unexpected compile error log: " + rejectLog;
                    }
                    return {};
                };
                if (auto err = expectCompileReject({{"hardwareRayTracing", false}, {"hardwareAlphaTest", true}},
                        "require hardwareRayTracing", "hardwareAlphaTest without HWRT"); !err.empty()) {
                    return RHITestResult::fail(err);
                }
                if (auto err = expectCompileReject({{"hardwareRayTracing", false}, {"hitLighting", true}},
                        "require hardwareRayTracing", "hitLighting without HWRT"); !err.empty()) {
                    return RHITestResult::fail(err);
                }
                if (auto err = expectCompileReject({{"hardwareRayTracing", true}, {"hitLighting", true},
                        {"hitLightingRoughnessThreshold", 1.5f}},
                        "hitLightingRoughnessThreshold", "out-of-range hitLightingRoughnessThreshold"); !err.empty()) {
                    return RHITestResult::fail(err);
                }
                if (auto err = expectCompileReject({{"hardwareRayTracing", true}, {"hardwareAlphaTest", 1}},
                        "must be a boolean", "non-boolean hardwareAlphaTest"); !err.empty()) {
                    return RHITestResult::fail(err);
                }

                auto pass = builtin_pass::createLumenReflectionPass();
                pass->setProperties({{"hardwareRayTracing", true}});
                if (pass->sceneResourcesRequired(compileCtx).features != SceneResourceFeatureBits::None) {
                    return RHITestResult::fail("Phase 2 HWRT reflections must not request MaterialTextures when alphaTest/hitLighting are off");
                }
                pass->setProperties({{"hardwareRayTracing", true}, {"hardwareAlphaTest", true}});
                const auto expectedMatFeatures = SceneResourceFeatureBits::Materials | SceneResourceFeatureBits::MaterialTextures;
                if (pass->sceneResourcesRequired(compileCtx).features != expectedMatFeatures) {
                    return RHITestResult::fail("Phase 3 HWRT reflections with hardwareAlphaTest=true must request Materials|MaterialTextures");
                }
                pass->setProperties({{"hardwareRayTracing", true}, {"hitLighting", true}});
                if (pass->sceneResourcesRequired(compileCtx).features != expectedMatFeatures) {
                    return RHITestResult::fail("Phase 3 HWRT reflections with hitLighting=true must request Materials|MaterialTextures");
                }
            }

            // 2. Build self-contained inline glTF + TGA textures + partial .meshcards fixture:
            //    - Mesh 0: Mirror floor (roughness=0.02 < 0.2), x in [-2.3, 0.4]
            //    - Mesh 1: Green baked target wall (BAKED .meshcards), x in [-5.4, -0.8], z in [-2.2, -2.0]
            //    - Mesh 2: Alpha-masked cutout quad (alphaMode=MASK, alphaCutoff=0.5, z=-0.4, x in [-3.8, -0.6]):
            //              left half (x in [-3.8, -2.2]) alpha=0 (hole), right half (x in [-2.2, -0.6]) alpha=255 (solid)
            //    - Mesh 3: High-frequency red/blue striped wall (BAKED 16x16 .meshcards), x in [-0.7, 2.9], z in [-2.2, -2.0]
            //    - Mesh 4: Unbaked yellow emissive wall (NO .meshcards -> !bValidSurfaceCache), x in [3.1, 5.8], z in [-2.2, -2.0]
            //    - Mesh 5: Rougher floor (roughness=0.30 >= 0.2), x in [0.4, 2.3]
            const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() /
                ("metallic_lumen_refl_phase3_" +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            struct CleanupGuard {
                std::filesystem::path dir;
                ~CleanupGuard() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
            } cleanup{tmpDir};
            std::filesystem::create_directories(tmpDir);

            const auto writeBytes = [](const std::filesystem::path& p, const void* data, size_t len) {
                std::ofstream f(p, std::ios::binary | std::ios::trunc);
                if (!f.is_open()) { return false; }
                f.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
                return f.good();
            };

            const auto cutoutTga = buildRgba32Tga(64u, 64u, [](uint32_t x, uint32_t) -> std::array<uint8_t, 4> {
                const uint8_t alpha = (x < 32u) ? 0u : 255u;
                return {12u, 12u, 180u, alpha};
            });
            // 16 red/blue cycles across 256px width -> 1 full cycle per texel in a 16x16 SurfaceCache card
            // (averages to uniform purple in SurfaceCache, while Hit-Lighting Lite resolves crisp red/blue stripes).
            const auto stripesTga = buildRgba32Tga(256u, 64u, [](uint32_t x, uint32_t) -> std::array<uint8_t, 4> {
                const bool red = ((x / 8u) % 2u) == 0u;
                return red ? std::array<uint8_t, 4>{255u, 0u, 0u, 255u}
                           : std::array<uint8_t, 4>{0u, 0u, 255u, 255u};
            });

            std::vector<uint8_t> bin;
            auto bufferViews = nlohmann::json::array();
            auto accessors = nlohmann::json::array();
            auto meshes = nlohmann::json::array();
            auto nodes = nlohmann::json::array();

            const auto appendMesh = [&](const char* meshName,
                const std::vector<std::array<float, 3>>& positions,
                const std::vector<std::array<float, 3>>& normals,
                const std::vector<std::array<float, 2>>& uvs,
                const std::vector<uint32_t>& indices,
                uint32_t materialIndex) {
                const auto pushData = [&](const void* ptr, size_t byteLen, uint32_t target) -> uint32_t {
                    const uint32_t viewIdx = static_cast<uint32_t>(bufferViews.size());
                    const size_t offset = bin.size();
                    bin.resize(offset + byteLen);
                    std::memcpy(bin.data() + offset, ptr, byteLen);
                    bufferViews.push_back({{"buffer", 0}, {"byteOffset", offset}, {"byteLength", byteLen}, {"target", target}});
                    return viewIdx;
                };
                std::array<float, 3> pMin = positions.front();
                std::array<float, 3> pMax = positions.front();
                for (const auto& p : positions) {
                    for (size_t a = 0; a < 3; ++a) {
                        pMin[a] = std::min(pMin[a], p[a]);
                        pMax[a] = std::max(pMax[a], p[a]);
                    }
                }
                const uint32_t posView = pushData(positions.data(), positions.size() * 12u, 34962u);
                const uint32_t nrmView = pushData(normals.data(), normals.size() * 12u, 34962u);
                const uint32_t uvView = pushData(uvs.data(), uvs.size() * 8u, 34962u);
                const uint32_t idxView = pushData(indices.data(), indices.size() * 4u, 34963u);

                const uint32_t posAcc = static_cast<uint32_t>(accessors.size());
                accessors.push_back({{"bufferView", posView}, {"componentType", 5126}, {"count", positions.size()},
                    {"type", "VEC3"}, {"min", {pMin[0], pMin[1], pMin[2]}}, {"max", {pMax[0], pMax[1], pMax[2]}}});
                const uint32_t nrmAcc = static_cast<uint32_t>(accessors.size());
                accessors.push_back({{"bufferView", nrmView}, {"componentType", 5126}, {"count", normals.size()}, {"type", "VEC3"}});
                const uint32_t uvAcc = static_cast<uint32_t>(accessors.size());
                accessors.push_back({{"bufferView", uvView}, {"componentType", 5126}, {"count", uvs.size()}, {"type", "VEC2"}});
                const uint32_t idxAcc = static_cast<uint32_t>(accessors.size());
                accessors.push_back({{"bufferView", idxView}, {"componentType", 5125}, {"count", indices.size()}, {"type", "SCALAR"}});

                const uint32_t meshIdx = static_cast<uint32_t>(meshes.size());
                meshes.push_back({{"name", meshName}, {"primitives", {{
                    {"attributes", {{"POSITION", posAcc}, {"NORMAL", nrmAcc}, {"TEXCOORD_0", uvAcc}}},
                    {"indices", idxAcc},
                    {"material", materialIndex},
                }}}});
                nodes.push_back({{"name", meshName}, {"mesh", meshIdx}});
            };

            const auto appendBox = [&](const char* meshName, float x0, float x1, float y0, float y1, float z0, float z1,
                uint32_t materialIndex) {
                std::vector<std::array<float, 3>> pos, nrm;
                std::vector<std::array<float, 2>> uv;
                std::vector<uint32_t> idx;
                const auto pushQuad = [&](std::array<float, 3> v0, std::array<float, 3> v1, std::array<float, 3> v2,
                    std::array<float, 3> v3, std::array<float, 3> normal) {
                    const uint32_t base = static_cast<uint32_t>(pos.size());
                    pos.insert(pos.end(), {v0, v1, v2, v3});
                    nrm.insert(nrm.end(), {normal, normal, normal, normal});
                    uv.insert(uv.end(), {{0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}});
                    idx.insert(idx.end(), {base, base + 1u, base + 2u, base, base + 2u, base + 3u});
                };
                pushQuad({x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}, {0.0f, 0.0f, 1.0f});  // +Z
                pushQuad({x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, {0.0f, 0.0f, -1.0f}); // -Z
                pushQuad({x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, {1.0f, 0.0f, 0.0f});  // +X
                pushQuad({x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}, {-1.0f, 0.0f, 0.0f}); // -X
                pushQuad({x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0}, {0.0f, 1.0f, 0.0f});  // +Y
                pushQuad({x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}, {0.0f, -1.0f, 0.0f}); // -Y
                appendMesh(meshName, pos, nrm, uv, idx, materialIndex);
            };

            const auto appendFrontQuad = [&](const char* meshName, float x0, float x1, float y0, float y1, float z,
                uint32_t materialIndex) {
                const std::vector<std::array<float, 3>> pos{{x0, y0, z}, {x1, y0, z}, {x1, y1, z}, {x0, y1, z}};
                const std::vector<std::array<float, 3>> nrm(4u, {0.0f, 0.0f, 1.0f});
                const std::vector<std::array<float, 2>> uv{{0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}};
                const std::vector<uint32_t> idx{0u, 1u, 2u, 0u, 2u, 3u};
                appendMesh(meshName, pos, nrm, uv, idx, materialIndex);
            };

            appendBox("MirrorFloor", -2.3f, 0.4f, -0.1f, 0.0f, 0.0f, 1.2f, 0u);          // Mesh 0
            appendBox("GreenBakedWall", -5.4f, -0.8f, 0.0f, 3.0f, -2.2f, -2.0f, 2u);     // Mesh 1 (baked)
            appendFrontQuad("AlphaCutoutQuad", -3.8f, -0.6f, 0.05f, 2.0f, -0.4f, 3u);    // Mesh 2 (alpha-mask)
            appendBox("StripedBakedWall", -0.7f, 2.9f, 0.0f, 3.0f, -2.2f, -2.0f, 4u);    // Mesh 3 (baked)
            appendBox("UnbakedEmissiveBox", 3.1f, 5.8f, 0.0f, 3.0f, -2.2f, -2.0f, 5u);   // Mesh 4 (unbaked)
            appendBox("RougherFloor", 0.4f, 2.3f, -0.1f, 0.0f, 0.0f, 1.2f, 1u);          // Mesh 5

            const nlohmann::json gltf{
                {"asset", {{"version", "2.0"}}},
                {"extensionsUsed", {"KHR_materials_emissive_strength"}},
                {"scene", 0},
                {"scenes", {{{"nodes", {0, 1, 2, 3, 4, 5}}}}},
                {"nodes", nodes},
                {"meshes", meshes},
                {"buffers", {{{"uri", "scene.bin"}, {"byteLength", bin.size()}}}},
                {"bufferViews", bufferViews},
                {"accessors", accessors},
                {"images", {
                    {{"name", "CutoutMask"}, {"uri", "cutout.tga"}},
                    {{"name", "StripeEmissive"}, {"uri", "stripes.tga"}},
                }},
                {"textures", {{{"source", 0}}, {{"source", 1}}}},
                {"materials", {
                    {
                        {"name", "MirrorFloor"},
                        {"pbrMetallicRoughness", {{"baseColorFactor", {1.0, 1.0, 1.0, 1.0}},
                            {"metallicFactor", 1.0}, {"roughnessFactor", 0.02}}},
                    },
                    {
                        {"name", "RougherFloor"},
                        {"pbrMetallicRoughness", {{"baseColorFactor", {1.0, 1.0, 1.0, 1.0}},
                            {"metallicFactor", 1.0}, {"roughnessFactor", 0.30}}},
                    },
                    {
                        {"name", "GreenWall"},
                        {"pbrMetallicRoughness", {{"baseColorFactor", {0.0, 0.0, 0.0, 1.0}},
                            {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
                        {"emissiveFactor", {0.02, 1.0, 0.02}},
                        {"extensions", {{"KHR_materials_emissive_strength", {{"emissiveStrength", 3.0}}}}},
                    },
                    {
                        {"name", "CutoutOccluder"},
                        {"pbrMetallicRoughness", {{"baseColorFactor", {0.05, 0.05, 0.3, 1.0}},
                            {"baseColorTexture", {{"index", 0}}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
                        {"alphaMode", "MASK"},
                        {"alphaCutoff", 0.5},
                        {"doubleSided", true},
                    },
                    {
                        {"name", "StripedWall"},
                        {"pbrMetallicRoughness", {{"baseColorFactor", {0.0, 0.0, 0.0, 1.0}},
                            {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
                        {"emissiveFactor", {1.0, 1.0, 1.0}},
                        {"emissiveTexture", {{"index", 1}}},
                        {"extensions", {{"KHR_materials_emissive_strength", {{"emissiveStrength", 3.0}}}}},
                    },
                    {
                        {"name", "UnbakedEmissive"},
                        {"pbrMetallicRoughness", {{"baseColorFactor", {0.1, 0.1, 0.1, 1.0}},
                            {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
                        {"emissiveFactor", {1.0, 0.85, 0.02}},
                        {"extensions", {{"KHR_materials_emissive_strength", {{"emissiveStrength", 3.0}}}}},
                    },
                }},
            };

            const std::filesystem::path gltfPath = tmpDir / "phase3_reflections.gltf";
            const std::string gltfText = gltf.dump();
            if (!writeBytes(tmpDir / "cutout.tga", cutoutTga.data(), cutoutTga.size()) ||
                !writeBytes(tmpDir / "stripes.tga", stripesTga.data(), stripesTga.size()) ||
                !writeBytes(tmpDir / "scene.bin", bin.data(), bin.size()) ||
                !writeBytes(gltfPath, gltfText.data(), gltfText.size())) {
                return RHITestResult::fail("Failed to write temporary Phase 3 reflection glTF fixture");
            }

            scene::SceneDocument document;
            if (!document.load(gltfPath)) {
                return RHITestResult::fail("Failed to load Phase 3 reflection glTF fixture: " + document.lastLoadResult().error);
            }

            const std::filesystem::path greenCardsPath = tmpDir / "green_wall.meshcards";
            const std::filesystem::path stripedCardsPath = tmpDir / "striped_wall.meshcards";
            std::string cardLog;
            if (!writeAnalyticBoxCardsForReflectionTest(greenCardsPath, document, 1, cardLog) ||
                !writeAnalyticBoxCardsForReflectionTest(stripedCardsPath, document, 3, cardLog)) {
                return RHITestResult::fail("Failed to write analytic .meshcards for Phase 3 fixture: " + cardLog);
            }

            RenderWorld world;
            world.setScene(&document);
            world.setEnvironment({.enabled = false, .visible = false});
            auto env = document.worldEnvironment();
            env.sun.enabled = false;
            env.moon.enabled = false;
            env.volumetricFog.enabled = false;
            if (!world.setWorldEnvironment(env)) {
                return RHITestResult::fail("Failed to initialize Phase 3 reflection test environment");
            }

            RenderView view;
            view.setRenderResolution(width, height);
            if (!view.setCamera({.eye = {0.0f, 1.0f, 3.2f}, .center = {0.0f, 0.35f, 0.0f}, .up = {0.0f, 1.0f, 0.0f},
                    .fovDegrees = 50.0f, .nearPlane = 0.05f, .farPlane = 50.0f, .orthographic = false})) {
                return RHITestResult::fail("Failed to configure Phase 3 reflection camera");
            }

            RenderGraph graph;
            const auto edge = [&](std::string_view from, std::string_view src, std::string_view to, std::string_view dst) {
                return graph.addEdge(makeRenderGraphFieldName(from, src), makeRenderGraphFieldName(to, dst));
            };
            const auto cardPathsJson = RenderGraphProperties::array({
                greenCardsPath.generic_string(),
                stripedCardsPath.generic_string(),
            });
            if (!graph.addNode("VisibilityBufferPass", "VBuffer", {{"visualization", "none"},
                    {"enableClusterRtx", true}, {"initialLoad", true}}) ||
                !graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"materialBinning", false},
                    {"outputLinear", true}, {"exportLumenReceivers", true}, {"exportLumenSpecular", true}}) ||
                !graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {{"meshCardPaths", cardPathsJson},
                    {"atlasSize", 256}, {"tileResolution", 16}, {"shadowedLighting", true},
                    {"hardwareSunShadows", true}, {"hardwarePunctualShadows", true}, {"hardwareRectShadows", true},
                    {"objectCardRanges", true}, {"persistentCards", false}})) {
                return RHITestResult::fail("Failed to construct Phase 3 base render graph");
            }
            for (const auto* field : {"visibility", "rasterInfo", "domain", "depth"}) {
                if (!edge("VBuffer", field, "Deferred", field)) {
                    return RHITestResult::fail("Failed to wire VBuffer -> Deferred");
                }
            }
            if (!edge("VBuffer", "accelerationStructure", "SurfaceCache", "accelerationStructure")) {
                return RHITestResult::fail("Failed to wire VBuffer TLAS -> SurfaceCache");
            }

            const auto addReflNode = [&](const char* nodeName, RenderGraphProperties props) -> bool {
                props["hardwareRayTracing"] = true;
                props["heightFog"] = false;
                props["traceOnly"] = true;
                props["maxTraceDistance"] = kMaxTraceDistance;
                props["maxRoughness"] = kMaxRoughness;
                props["maxRayIntensity"] = kMaxRayIntensity;
                if (!graph.addNode("LumenReflectionPass", nodeName, std::move(props))) { return false; }
                if (!edge("VBuffer", "accelerationStructure", nodeName, "accelerationStructure")) { return false; }
                constexpr std::array surfaceBindings{std::pair{"cards", "cards"}, std::pair{"scene", "cardScene"},
                    std::pair{"depth", "cardDepth"}, std::pair{"lighting", "cardLighting"}};
                for (const auto& [src, dst] : surfaceBindings) {
                    if (!edge("SurfaceCache", src, nodeName, dst)) { return false; }
                }
                return edge("Deferred", "lumenPosition", nodeName, "position") &&
                    edge("Deferred", "lumenNormal", nodeName, "normal") &&
                    edge("Deferred", "lumenSpecular", nodeName, "specular");
            };

            if (!addReflNode("ReflectionsTierA", {}) ||
                !addReflNode("ReflectionsAlphaOnly", {{"hardwareAlphaTest", true}, {"hitLighting", false}}) ||
                !addReflNode("ReflectionsPhase3Fused", {{"hardwareAlphaTest", true}, {"hitLighting", true},
                    {"hitLightingRoughnessThreshold", kHitLightingThreshold}}) ||
                !addReflNode("ReflectionsPhase3Classified", {{"hardwareAlphaTest", true}, {"hitLighting", true},
                    {"hitLightingRoughnessThreshold", kHitLightingThreshold}, {"classifiedTracing", true}})) {
                return RHITestResult::fail("Failed to add Phase 3 LumenReflectionPass nodes");
            }

            constexpr uint64_t rgba32Bytes = pixelCount * 16u;
            constexpr uint64_t rgba16Bytes = pixelCount * 8u;
            const std::array outputs{
                "Deferred.lumenPosition",
                "Deferred.lumenSpecular",
                "ReflectionsTierA.reflections",
                "ReflectionsTierA.trace",
                "ReflectionsAlphaOnly.reflections",
                "ReflectionsAlphaOnly.trace",
                "ReflectionsPhase3Fused.reflections",
                "ReflectionsPhase3Fused.trace",
                "ReflectionsPhase3Classified.reflections",
                "ReflectionsPhase3Classified.trace",
                "ReflectionsPhase3Fused.bilateralReflections",
                "ReflectionsPhase3Classified.bilateralReflections",
            };
            const std::array<uint64_t, outputs.size()> sizes{
                rgba32Bytes, rgba16Bytes,
                rgba16Bytes, rgba32Bytes,
                rgba16Bytes, rgba32Bytes,
                rgba16Bytes, rgba32Bytes,
                rgba16Bytes, rgba32Bytes,
                rgba16Bytes, rgba16Bytes,
            };
            uint64_t totalReadbackBytes = 0;
            for (size_t i = 0; i < outputs.size(); ++i) {
                graph.markOutput(outputs[i]);
                totalReadbackBytes += sizes[i];
            }

            auto readback = checked(device->createBuffer({.size = totalReadbackBytes,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback}),
                "allocate Phase 3 reflection readback");

            RenderGraphExecutor executor;
            executor.bindRenderView(&view);
            executor.bindRenderWorld(&world);
            std::string compileLog;
            if (!executor.compile(*device, graph, width, height, compileLog)) {
                return RHITestResult::fail("Compile Phase 3 reflection graph: " + compileLog);
            }

            checked(executor.execute({.graphicsQueue = graphicsQueue, .recordingWorkerLimit = 1}),
                "execute Phase 3 reflection graph");
            checked(executor.waitForSubmittedWork(), "wait for Phase 3 reflection graph");

            bench::GPUCommands capture(*graphicsQueue);
            checked(capture.initialize(*device), "begin Phase 3 reflection capture");
            uint64_t copyOffset = 0;
            for (size_t i = 0; i < outputs.size(); ++i) {
                auto& resource = *executor.outputResource(outputs[i]);
                checked(executor.transitionOutput(*capture.commands, outputs[i], ResourceState::TransferSource),
                    "transition Phase 3 reflection output");
                checked(capture.commands->copyTextureToBuffer({.texture = resource.texture,
                    .buffer = checked(readback->slice({copyOffset, sizes[i]}), "Phase 3 readback slice"),
                    .width = resource.desc.width, .height = resource.desc.height, .depth = resource.desc.depth,
                    .layerCount = resource.desc.layerCount}), "copy Phase 3 reflection output");
                copyOffset += sizes[i];
            }
            const BufferBarrierDesc host{.buffer = readback.get(),
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}};
            checked(capture.commands->synchronize({.buffers = {&host, 1}}), "publish Phase 3 readback");
            checked(capture.submitAndWait(), "submit Phase 3 readback");

            readback->invalidate();
            const auto* mapped = static_cast<const std::byte*>(readback->map());
            if (!mapped) { return RHITestResult::fail("Could not map Phase 3 reflection readback"); }
            std::vector<std::byte> bytes(mapped, mapped + totalReadbackBytes);
            readback->unmap();

            const auto outputPtr = [&](size_t index) -> const std::byte* {
                uint64_t off = 0;
                for (size_t i = 0; i < index; ++i) { off += sizes[i]; }
                return bytes.data() + off;
            };
            const auto readF4 = [](const std::byte* base, size_t p) {
                std::array<float, 4> v{};
                std::memcpy(v.data(), base + p * 16u, 16u);
                return v;
            };
            const auto readH4 = [](const std::byte* base, size_t p) {
                std::array<uint16_t, 4> raw{};
                std::memcpy(raw.data(), base + p * 8u, 8u);
                return std::array<float, 4>{decodeHalf(raw[0]), decodeHalf(raw[1]), decodeHalf(raw[2]), decodeHalf(raw[3])};
            };

            // Verify finite outputs across all reflection and trace buffers.
            for (size_t idx : {size_t(2), size_t(4), size_t(6), size_t(8), size_t(10), size_t(11)}) {
                const auto* base = outputPtr(idx);
                for (size_t p = 0; p < pixelCount; ++p) {
                    for (float c : readH4(base, p)) {
                        if (!std::isfinite(c)) {
                            return RHITestResult::fail(std::string("Non-finite FP16 pixel in ") + outputs[idx]);
                        }
                    }
                }
            }
            for (size_t idx : {size_t(3), size_t(5), size_t(7), size_t(9)}) {
                const auto* base = outputPtr(idx);
                for (size_t p = 0; p < pixelCount; ++p) {
                    for (float c : readF4(base, p)) {
                        if (!std::isfinite(c)) {
                            return RHITestResult::fail(std::string("Non-finite FP32 trace pixel in ") + outputs[idx]);
                        }
                    }
                }
            }

            const auto* posBytes = outputPtr(0);
            const auto* specBytes = outputPtr(1);
            const auto* tierARefl = outputPtr(2);
            const auto* tierATrace = outputPtr(3);
            const auto* alphaRefl = outputPtr(4);
            const auto* alphaTrace = outputPtr(5);
            const auto* p3FusedRefl = outputPtr(6);
            const auto* p3FusedTrace = outputPtr(7);
            const auto* p3ClassRefl = outputPtr(8);
            const auto* p3ClassTrace = outputPtr(9);
            const auto* p3FusedBilat = outputPtr(10);
            const auto* p3ClassBilat = outputPtr(11);

            if (std::memcmp(p3FusedRefl, p3ClassRefl, rgba16Bytes) != 0 ||
                std::memcmp(p3FusedTrace, p3ClassTrace, rgba32Bytes) != 0 ||
                std::memcmp(p3FusedBilat, p3ClassBilat, rgba16Bytes) != 0) {
                return RHITestResult::fail("Phase 3 HWRT fused and classified reflections diverged");
            }

            // Zone accumulators.
            uint32_t holeCount = 0, solidCount = 0, stripeCount = 0, roughBakedCount = 0, unbakedCount = 0;
            double holeTierAG = 0.0, holeTierAT = 0.0;
            double holeAlphaG = 0.0, holeAlphaR = 0.0, holeAlphaT = 0.0;
            uint32_t holeAlphaCacheHits = 0, holeP3HitLightHits = 0;
            double holeP3G = 0.0, holeP3T = 0.0;

            double solidAlphaG = 0.0, solidAlphaT = 0.0, solidP3G = 0.0, solidP3T = 0.0;

            uint32_t stripeTierACacheHits = 0, stripeP3HitLightHits = 0;
            uint32_t stripeP3PureRed = 0, stripeP3PureBlue = 0;
            double stripeTierAContrastSum = 0.0, stripeP3ContrastSum = 0.0;

            uint32_t roughBakedP3CacheHits = 0, roughBakedP3HitLightCount = 0;
            double roughBakedMaxDiff = 0.0;

            uint32_t unbakedAlphaUncovered = 0, unbakedP3HitLightHits = 0;
            double unbakedTierASum = 0.0, unbakedAlphaSum = 0.0;
            double unbakedP3R = 0.0, unbakedP3G = 0.0, unbakedP3B = 0.0;

            for (size_t p = 0; p < pixelCount; ++p) {
                const auto pos = readF4(posBytes, p);
                if (pos[3] <= 0.0f || std::abs(pos[1]) > 0.02f || pos[2] < 0.40f || pos[2] > 0.85f) {
                    continue;
                }
                const auto spec = readH4(specBytes, p);
                const float roughness = spec[3];
                const auto tA = readF4(tierATrace, p);
                const auto rA = readH4(tierARefl, p);
                const auto tAlpha = readF4(alphaTrace, p);
                const auto rAlpha = readH4(alphaRefl, p);
                const auto tP3 = readF4(p3FusedTrace, p);
                const auto rP3 = readH4(p3FusedRefl, p);

                if (roughness < 0.05f && pos[0] >= -2.10f && pos[0] <= -1.85f) {
                    // Zone 1A: Alpha-mask transparent hole -> Green baked target wall behind quad.
                    ++holeCount;
                    holeTierAG += rA[1];
                    holeTierAT += tA[0];
                    holeAlphaG += rAlpha[1];
                    holeAlphaR += rAlpha[0];
                    holeAlphaT += tAlpha[0];
                    if (std::lround(tAlpha[1]) == 10 && std::lround(tAlpha[3]) == 3) { ++holeAlphaCacheHits; }
                    holeP3G += rP3[1];
                    holeP3T += tP3[0];
                    if (std::lround(tP3[1]) == 10 && std::lround(tP3[3]) == 5) { ++holeP3HitLightHits; }
                } else if (roughness < 0.05f && pos[0] >= -1.25f && pos[0] <= -0.75f) {
                    // Zone 1B: Alpha-mask solid half -> blocked by cutout quad at z = -0.4.
                    ++solidCount;
                    solidAlphaG += rAlpha[1];
                    solidAlphaT += tAlpha[0];
                    solidP3G += rP3[1];
                    solidP3T += tP3[0];
                } else if (roughness < 0.05f && pos[0] >= -0.25f && pos[0] <= 0.30f) {
                    // Zone 2: Mirror reflecting high-frequency red/blue striped baked wall.
                    if (std::lround(tA[1]) == 10 && std::lround(tP3[1]) == 10) {
                        ++stripeCount;
                        if (std::lround(tA[3]) == 3) { ++stripeTierACacheHits; }
                        if (std::lround(tP3[3]) == 5) { ++stripeP3HitLightHits; }
                        stripeTierAContrastSum += std::abs(double(rA[0]) - double(rA[2])) /
                            std::max(double(rA[0]) + double(rA[2]), 1e-4);
                        stripeP3ContrastSum += std::abs(double(rP3[0]) - double(rP3[2])) /
                            std::max(double(rP3[0]) + double(rP3[2]), 1e-4);
                        if (rP3[0] > 1.0f && rP3[0] > rP3[2] * 3.0f) { ++stripeP3PureRed; }
                        if (rP3[2] > 1.0f && rP3[2] > rP3[0] * 3.0f) { ++stripeP3PureBlue; }
                    }
                } else if (roughness >= 0.25f && pos[0] >= 0.60f && pos[0] <= 1.05f) {
                    // Zone 3: Rougher surface (>= threshold 0.2) hitting baked striped wall stays on SurfaceCache.
                    if (std::lround(tA[1]) == 10 && std::lround(tA[3]) == 3) {
                        ++roughBakedCount;
                        if (std::lround(tP3[1]) == 10 && std::lround(tP3[3]) == 3) { ++roughBakedP3CacheHits; }
                        if (std::lround(tP3[3]) == 5) { ++roughBakedP3HitLightCount; }
                        for (size_t c = 0; c < 3; ++c) {
                            roughBakedMaxDiff = std::max(roughBakedMaxDiff, std::abs(double(rP3[c]) - double(rA[c])));
                        }
                    }
                } else if (roughness >= 0.25f && pos[0] >= 1.65f && pos[0] <= 2.10f) {
                    // Zone 4: Rougher surface hitting unbaked emissive box falls back to Hit-Lighting Lite.
                    if (std::lround(tA[1]) == 10 && std::lround(tA[3]) == 2) {
                        ++unbakedCount;
                        unbakedTierASum += double(rA[0]) + double(rA[1]) + double(rA[2]);
                        unbakedAlphaSum += double(rAlpha[0]) + double(rAlpha[1]) + double(rAlpha[2]);
                        if (std::lround(tAlpha[1]) == 10 && std::lround(tAlpha[3]) == 2) { ++unbakedAlphaUncovered; }
                        if (std::lround(tP3[1]) == 10 && std::lround(tP3[3]) == 5) { ++unbakedP3HitLightHits; }
                        unbakedP3R += rP3[0];
                        unbakedP3G += rP3[1];
                        unbakedP3B += rP3[2];
                    }
                }
            }

            if (holeCount < 32u || solidCount < 32u || stripeCount < 64u ||
                roughBakedCount < 64u || unbakedCount < 32u) {
                return RHITestResult::fail("Insufficient Phase 3 zone coverage: hole=" + std::to_string(holeCount) +
                    " solid=" + std::to_string(solidCount) + " stripe=" + std::to_string(stripeCount) +
                    " roughBaked=" + std::to_string(roughBakedCount) + " unbaked=" + std::to_string(unbakedCount));
            }

            // Validate Zone 1A/1B: Alpha-masked cutout hole passes through while solid half blocks.
            const double meanHoleTierAG = holeTierAG / double(holeCount);
            const double meanHoleTierAT = holeTierAT / double(holeCount);
            const double meanHoleAlphaG = holeAlphaG / double(holeCount);
            const double meanHoleAlphaR = holeAlphaR / double(holeCount);
            const double meanHoleAlphaT = holeAlphaT / double(holeCount);
            const double meanHoleP3G = holeP3G / double(holeCount);
            const double meanHoleP3T = holeP3T / double(holeCount);
            const double meanSolidAlphaG = solidAlphaG / double(solidCount);
            const double meanSolidAlphaT = solidAlphaT / double(solidCount);
            const double meanSolidP3G = solidP3G / double(solidCount);
            const double meanSolidP3T = solidP3T / double(solidCount);
            if (!(meanHoleTierAT < 1.95 && meanHoleTierAG < 0.25)) {
                return RHITestResult::fail("Tier A unexpectedly bypassed alpha-masked cutout hole: hitT=" +
                    std::to_string(meanHoleTierAT) + " green=" + std::to_string(meanHoleTierAG));
            }
            if (!(meanHoleAlphaT > 2.35 && meanHoleAlphaG > 1.5 && meanHoleAlphaG > meanHoleAlphaR * 1.5 &&
                    holeAlphaCacheHits == holeCount)) {
                return RHITestResult::fail("hardwareAlphaTest=true failed to pass through transparent cutout hole: hitT=" +
                    std::to_string(meanHoleAlphaT) + " green=" + std::to_string(meanHoleAlphaG) +
                    " cacheHits=" + std::to_string(holeAlphaCacheHits) + "/" + std::to_string(holeCount));
            }
            if (!(meanHoleP3T > 2.35 && meanHoleP3G > 1.5 && holeP3HitLightHits == holeCount)) {
                return RHITestResult::fail("Phase 3 alpha+hitLighting failed through cutout hole: hitT=" +
                    std::to_string(meanHoleP3T) + " green=" + std::to_string(meanHoleP3G) +
                    " hitLightHits=" + std::to_string(holeP3HitLightHits) + "/" + std::to_string(holeCount));
            }
            if (!(meanSolidAlphaT < 1.95 && meanSolidAlphaG < 0.25 && meanSolidP3T < 1.95 && meanSolidP3G < 0.25)) {
                return RHITestResult::fail("Alpha-masked solid half failed to block reflection rays: alphaHitT=" +
                    std::to_string(meanSolidAlphaT) + " alphaG=" + std::to_string(meanSolidAlphaG) +
                    " p3HitT=" + std::to_string(meanSolidP3T) + " p3G=" + std::to_string(meanSolidP3G));
            }

            // Validate Zone 2: Mirror (< threshold 0.2) resolves crisp high-frequency textured Hit-Lighting Lite.
            const double meanTierAContrast = stripeTierAContrastSum / double(stripeCount);
            const double meanP3Contrast = stripeP3ContrastSum / double(stripeCount);
            if (stripeTierACacheHits != stripeCount || stripeP3HitLightHits != stripeCount ||
                stripeP3PureRed < 16u || stripeP3PureBlue < 16u || !(meanP3Contrast > meanTierAContrast + 0.30)) {
                return RHITestResult::fail("Mirror Hit-Lighting Lite failed high-frequency stripe resolution: tierACache=" +
                    std::to_string(stripeTierACacheHits) + "/" + std::to_string(stripeCount) +
                    " p3HitLight=" + std::to_string(stripeP3HitLightHits) + "/" + std::to_string(stripeCount) +
                    " pureRed=" + std::to_string(stripeP3PureRed) + " pureBlue=" + std::to_string(stripeP3PureBlue) +
                    " contrast " + std::to_string(meanTierAContrast) + " -> " + std::to_string(meanP3Contrast));
            }

            // Validate Zone 3: Rougher surface (>= threshold 0.2) on baked wall stays strictly on SurfaceCache.
            if (roughBakedP3CacheHits != roughBakedCount || roughBakedP3HitLightCount != 0u || !(roughBakedMaxDiff <= 0.02)) {
                return RHITestResult::fail("Rougher surface (>= threshold) did not stay on SurfaceCache path: cacheHits=" +
                    std::to_string(roughBakedP3CacheHits) + "/" + std::to_string(roughBakedCount) +
                    " unexpectedHitLight=" + std::to_string(roughBakedP3HitLightCount) +
                    " maxDiff=" + std::to_string(roughBakedMaxDiff));
            }

            // Validate Zone 4: Unbaked emissive box (!bValidSurfaceCache) falls back to Hit-Lighting Lite.
            const double meanUnbakedTierA = unbakedTierASum / double(unbakedCount);
            const double meanUnbakedAlpha = unbakedAlphaSum / double(unbakedCount);
            const double meanUnbakedP3R = unbakedP3R / double(unbakedCount);
            const double meanUnbakedP3G = unbakedP3G / double(unbakedCount);
            const double meanUnbakedP3B = unbakedP3B / double(unbakedCount);
            if (!(meanUnbakedTierA < 0.05 && meanUnbakedAlpha < 0.05 && unbakedAlphaUncovered == unbakedCount)) {
                return RHITestResult::fail("Unbaked box unexpectedly emitted radiance without hitLighting: tierA=" +
                    std::to_string(meanUnbakedTierA) + " alphaOnly=" + std::to_string(meanUnbakedAlpha));
            }
            if (unbakedP3HitLightHits != unbakedCount ||
                !(meanUnbakedP3R > 1.2 && meanUnbakedP3G > 1.0 && meanUnbakedP3B < 0.5)) {
                return RHITestResult::fail("Unbaked emissive box failed Hit-Lighting Lite fallback: hitLight=" +
                    std::to_string(unbakedP3HitLightHits) + "/" + std::to_string(unbakedCount) +
                    " rgb=(" + std::to_string(meanUnbakedP3R) + "," + std::to_string(meanUnbakedP3G) + "," +
                    std::to_string(meanUnbakedP3B) + ")");
            }

            if (validation.failed()) {
                return RHITestResult::fail("Phase 3 HWRT reflection Vulkan validation: " + validation.snapshot().dump());
            }

            return RHITestResult::pass("Verified Phase 3 HWRT reflection alpha-mask + Hit-Lighting Lite (hole hitT " +
                std::to_string(meanHoleTierAT) + "->" + std::to_string(meanHoleAlphaT) + " green " +
                std::to_string(meanHoleTierAG) + "->" + std::to_string(meanHoleAlphaG) +
                ", solid hitT=" + std::to_string(meanSolidP3T) + ", stripeContrast " +
                std::to_string(meanTierAContrast) + "->" + std::to_string(meanP3Contrast) +
                " red=" + std::to_string(stripeP3PureRed) + " blue=" + std::to_string(stripeP3PureBlue) +
                ", roughSurfaceCache=" + std::to_string(roughBakedP3CacheHits) + "/" + std::to_string(roughBakedCount) +
                ", unbakedFallbackRGB=(" + std::to_string(meanUnbakedP3R) + "," + std::to_string(meanUnbakedP3G) + "," +
                std::to_string(meanUnbakedP3B) + "))");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(LumenReflectionHWRTHitLightingAndAlphaMaskTest);
} // namespace
} // namespace metallic::tests
