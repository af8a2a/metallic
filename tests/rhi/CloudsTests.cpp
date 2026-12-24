#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"

#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>

namespace metallic::tests {
namespace {

using CloudReadback = std::array<std::array<float, 4>, 74>;
struct alignas(16) CloudsProbeParams {
    render::AtmospherePrecomputeParams resources;
    render::GPUBufferSpan inputAerial;
    render::ShaderSampledImage radiance;
};
constexpr uint64_t kCloudsProbeABI = 0x434c4f5544500002ull;
static_assert(sizeof(CloudsProbeParams) == 96 && offsetof(CloudsProbeParams, radiance) == 92);

render::Result<> cloudProbe(render::Device& device, render::ComputeKernel& kernel,
    const environment::WorldEnvironment& world, double elapsed, CloudReadback& values, std::string& log,
    std::unique_ptr<render::AtmosphereResourcesGPU>& publication,
    const render::AtmosphereResourcesGPU* sharedMedium = nullptr,
    std::array<double, 3> observerWorldMetres = {0.0, 2.0, 0.0})
{
    using namespace render;
    publication = std::make_unique<AtmosphereResourcesGPU>();
    auto result = publication->initialize(device, log, sharedMedium);
    if (!result) { return result; }
    std::unique_ptr<Buffer> output;
    result = device.createBuffer(BufferDesc{.size = sizeof(values), .structureStride = 16,
        .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute})
        .transform([&](auto value) { output = std::move(value); });
    if (!result) { return result; }
    bench::GPUCommands gpu(*device.getQueue(QueueType::Graphics));
    if (!(result = gpu.initialize(device))) { return result; }
    if (!(result = publication->record(*gpu.commands, world.snapshot(1, 1, 1, 1, 1, elapsed), observerWorldMetres, log))) { return result; }
    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return makeError(registry.error()); }
    ParameterWriter writer(device, **registry, nullptr);
    CloudsProbeParams probe{};
    probe.resources.parameters = writer.bufferSpan(publication->parametersBuffer(), 16, 16);
    probe.resources.transmittance = writer.sampledImage(publication->transmittanceView());
    probe.resources.multiScattering = writer.sampledImage(publication->multiScatteringView());
    probe.resources.skyView = writer.sampledImage(publication->skyView());
    probe.resources.sourceMip = writer.sampledImage(publication->cloudShadowView());
    probe.resources.aerial = writer.bufferSpan(output.get(), 16, 16);
    probe.inputAerial = writer.bufferSpan(publication->aerialBuffer(), 16, 16);
    probe.radiance = writer.sampledImage(publication->radianceView());
    auto encoded = writer.encode(probe, kCloudsProbeABI, ParameterTransport::InlinePush);
    if (!encoded) { return makeError(encoded.error()); }
    if (!(result = kernel.dispatch(*gpu.commands, *encoded, 1))) { return result; }
    BufferBarrierDesc barrier{.buffer = output.get(),
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::Host, AccessBits::HostRead}, .range = {.offset = 0, .size = sizeof(values)}};
    if (!(result = gpu.commands->synchronize(BarrierDesc{.buffers = {&barrier, 1}}))) { return result; }
    if (!(result = gpu.submitAndWait())) { return result; }
    output->invalidate();
    const void* mapped = output->map();
    if (mapped == nullptr) { return makeError(Error::Failure); }
    std::memcpy(values.data(), mapped, sizeof(values));
    output->unmap();
    for (const auto& value : values) {
        for (float channel : value) {
            if (!std::isfinite(channel)) { log = "Nonfinite cloud probe output"; return makeError(Error::Failure); }
        }
        if (value[3] != 1.0f) { log = "Cloud probe output ABI mismatch"; return makeError(Error::Failure); }
    }
    return {};
}

template<size_t Count>
bool saveCloudProbe(RHITestContext& context, const std::string& label, const std::array<std::array<float, 4>, Count>& values)
{
    std::ofstream output(context.outputDirectory / (label + ".tsv"));
    output << "probe\tx\ty\tz\tw\n" << std::setprecision(10);
    for (size_t index = 0; index < values.size(); ++index) {
        output << index;
        for (float value : values[index]) { output << '\t' << value; }
        output << '\n';
    }
    if (context.evidence) {
        bench::Json observations = bench::Json::array();
        for (const auto& value : values) { observations.push_back(value); }
        context.evidence->json(label + ".json", observations);
    }
    return bool(output);
}

bool cloudClose(const std::array<float, 4>& a, const std::array<float, 4>& b,
    float relative = 1e-5f, float absolute = 1e-6f)
{
    for (uint32_t channel = 0; channel < 3; ++channel) {
        if (std::abs(a[channel] - b[channel]) > absolute + relative * std::max(std::abs(a[channel]), std::abs(b[channel]))) { return false; }
    }
    return true;
}

bool cloudBoundedT(const std::array<float, 4>& value)
{
    return value[0] >= 0.0f && value[1] >= 0.0f && value[2] >= 0.0f &&
        value[0] <= 1.00001f && value[1] <= 1.00001f && value[2] <= 1.00001f;
}

class CloudTransportTest final : public RHITest {
public:
    CloudTransportTest() { name = "cloud_transport_weather_shadow_domains"; type = RHITestType::Rendering; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"environment.clouds.zero", "environment.clouds.wind", "environment.clouds.sky.aerial.direct",
            "environment.clouds.shadow.map", "environment.clouds.static.medium.reuse"}, bench::Layer::Core,
            "binding", "binding", {"cloud-clear.tsv", "cloud-dense.tsv", "cloud-wind.tsv", "cloud-night.tsv"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        std::unique_ptr<Device> device;
        auto result = createDevice({.applicationName = "Cloud transport numerical probes",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); });
        if (!result) { return RHITestResult::fail("Cloud device setup: " + std::string(toString(result))); }
        ComputeKernel kernel;
        std::string log;
        result = ShaderRegistry::instance().getComputeKernel(*device,
            SlangShaderDesc{.moduleName = "CloudsProbe", .entryPointName = "cloudsProbeMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
            ComputeKernelDesc{.parameters = parameterAbi<CloudsProbeParams>(kCloudsProbeABI, ParameterTransport::InlinePush),
                .debugName = "Cloud medium numerical probe"}, kernel, log);
        if (!result) { return RHITestResult::fail("Cloud shader setup: " + log); }
        environment::WorldEnvironment world;
        world.source = environment::EnvironmentSource::PhysicalAtmosphere;
        world.sun.enabled = true;
        world.sun.direction = {0.0f, -1.0f, 0.0f};
        world.moon.enabled = true; // Below the secondary budget threshold: analytic fallback.
        std::unique_ptr<AtmosphereResourcesGPU> clear, dense, repeated, zero, wind, seed, night, terrain, orbit;
        CloudReadback clearValues, denseValues, repeatValues, zeroValues, windValues, seedValues, nightValues, terrainValues, orbitValues;
        auto probe = [&](const char* label, double elapsed, CloudReadback& values,
            std::unique_ptr<AtmosphereResourcesGPU>& publication, const AtmosphereResourcesGPU* medium,
            std::array<double, 3> observerWorldMetres = {0.0, 2.0, 0.0}) {
            auto probeResult = cloudProbe(*device, kernel, world, elapsed, values, log, publication, medium, observerWorldMetres);
            return probeResult && saveCloudProbe(context, label, values);
        };
        if (!probe("cloud-clear", 120.0, clearValues, clear, nullptr)) { return RHITestResult::fail(log); }
        const float expectedT = std::exp(-1.0f);
        const float opacity = 1.0f - expectedT;
        double depthNumerator = 0.0, depthDenominator = 0.0;
        for (int step = 0; step < 5; ++step) {
            const double weight = std::exp(-0.2 * step);
            depthNumerator += (150.0 + 100.0 * step) * weight;
            depthDenominator += weight;
        }
        if (!cloudClose(clearValues[47], {opacity, 2 * opacity, 4 * opacity, 1}) ||
            !cloudClose(clearValues[48], {expectedT, float(depthNumerator / depthDenominator), float(depthDenominator), 1})) {
            return RHITestResult::fail("Cloud view integral disagrees with homogeneous Beer transport or depth weighting");
        }
        // UE's dual HG at forward, side and back scattering, followed by the
        // single-slab solution S/E * (1 - exp(-500 E)) for each order.
        if (!cloudClose(clearValues[51], {1.59879106f, 0.35303592f, 0.12879999f, 1}) ||
            !cloudClose(clearValues[52], {0.04849193f, 0.07398207f, 0.07857030f, 1}) ||
            !cloudClose(clearValues[53], {0.03010217f, 0.07067192f, 0.07797447f, 1}) ||
            !cloudClose(clearValues[21], {1, 1, 1, 1}, 0.0f, 0.003f) ||
            !cloudClose(clearValues[54], {0.61947815f, 0.57806758f, 0.28811405f, 1}) ||
            !cloudClose(clearValues[55], {expectedT, 350.0f, 1, 1})) {
            return RHITestResult::fail("Default cloud phase, scattering octaves or zero-order view attenuation disagrees with UE");
        }
        const auto disabledLater = buildGPUAtmosphereParameters(world.snapshot(1, 1, 1, 1, 1, 10000.0), {0.0, 2.0, 0.0});
        if (clear->parameters().cloudAdvection != disabledLater.cloudAdvection ||
            clear->parameters().weatherComposition != disabledLater.weatherComposition) {
            return RHITestResult::fail("Disabled clouds created a time-dependent GPU publication");
        }
        world.weather.cloudEnabled = true;
        world.weather.cloudCoverage = 1.0f;
        world.weather.cloudDensity = 0.75f;
        world.weather.noiseSeed = 27;
        world.weather.windSpeed = 30.0f;
        if (!probe("cloud-dense", 0.0, denseValues, dense, clear.get())) { return RHITestResult::fail(log); }
        const float shadowT = denseValues[59][0];
        if (!(shadowT > 0.0f && shadowT < 0.9999f) ||
            !cloudClose(denseValues[59], {shadowT, std::pow(shadowT, 0.25f), std::pow(shadowT, 0.015625f), 1})) {
            return RHITestResult::fail("Cloud self-shadow extinction disagrees across the three scattering orders");
        }
        const auto& split = denseValues[71];
        if (!cloudClose(denseValues[69], denseValues[70], 1e-5f, 1e-5f) ||
            !(split[0] > 0.0f && split[1] < 1.0f && split[1] > denseValues[70][0] && split[2] == 0.0f)) {
            return RHITestResult::fail("The first two self-shadow segments and the far optical depth did not reconstruct the full integral");
        }
        if (dense->transmittanceView() != clear->transmittanceView() || dense->multiScatteringView() != clear->multiScatteringView() ||
            !cloudClose(denseValues[27], clearValues[27], 0.0f, 0.0f) || !cloudClose(denseValues[28], clearValues[28], 0.0f, 0.0f)) {
            return RHITestResult::fail("Dynamic clouds rebuilt or altered the static medium LUTs");
        }
        clear.reset(); // Shared image owners must survive publication eviction.
        if (!probe("cloud-repeat", 0.0, repeatValues, repeated, dense.get())) { return RHITestResult::fail(log); }
        if (denseValues != repeatValues) { return RHITestResult::fail("Same seed/time cloud publication is not deterministic"); }
        // Offline evaluation of the UE 5.7.4 instance with its Windows cooked mip zero
        // and linear wrap filtering. Allow for fixed-function interpolation precision.
        if (!cloudClose(denseValues[49], {0.14059f, 0.10986f, 0.0f, 1.0f}, 0.0f, 0.004f) ||
            std::abs(denseValues[50][0] - denseValues[49][0] * 0.5f) > 0.0001f || denseValues[50][1] != 0.0f) {
            return RHITestResult::fail("UE texture-driven cloud shape or camera-distance fade differs from the reference");
        }
        if (denseValues[64][0] <= 0.0f || denseValues[64][1] > 1e-5f || denseValues[64][2] > 1e-5f) {
            return RHITestResult::fail("Cloud placement and vertical noise period failed to transform the complete material sample");
        }
        const auto& pixel = denseValues[72];
        if (pixel[0] > 1e-8f || std::abs(pixel[1] - pixel[2]) > 0.0005f ||
            !(pixel[2] > 0.90f && pixel[2] < 0.98f)) {
            return RHITestResult::fail("Cloud pixel integration disagrees with point extinction or four independently clamped taps");
        }
        const auto& body = denseValues[66];
        if (denseValues[73] != std::array{0.0f, 0.0f, 9.091f, 1.0f}) {
            return RHITestResult::fail("Changing the fine warp period moved a coarse-only cloud or changed its sampling footprint");
        }
        const auto& detail = denseValues[67];
        if (denseValues[68] != std::array{128.0f, 128.0f, 8.0f, 1.0f}) {
            return RHITestResult::fail("Cloud detail volume did not expose its full 128-texel mip chain");
        }
        if (body[0] != 0.0f || body[1] != 0.0f || body[2] <= 0.0f ||
            detail[0] <= 0.0f || detail[1] == 0.0f || detail[2] <= 0.0f) {
            return RHITestResult::fail("Cloud billow scale or footprint failed to vary erosion within a fixed body");
        }
        if (denseValues[26][0] != 1.0f || denseValues[26][1] != sizeof(GPUAtmosphereParameters) || denseValues[26][2] != 0.75f ||
            denseValues[30][0] != 48.0f || denseValues[30][1] != 0.0f || denseValues[30][2] != 1.0f ||
            denseValues[2][0] <= 0.0f || denseValues[2][1] <= 0.0f || denseValues[2][2] <= 0.0f || denseValues[3][2] != 0.0f) {
            return RHITestResult::fail("Atmosphere ABI or dominant Sun cloud-shadow budget mismatch");
        }
        if (!cloudClose(denseValues[61], {1, 1, 1, 1}) || !cloudClose(denseValues[63], {0, 0, 0, 1}) ||
            !cloudClose(denseValues[60], {1, std::exp(-0.5f * denseValues[2][2]), std::exp(-denseValues[2][2]), 1}, 0.002f, 0.0002f)) {
            return RHITestResult::fail("Cloud shadow front, partial optical depth or saturated column disagrees with the UE receiver");
        }
        if (!(denseValues[0][0] < 0.9f) || std::abs(denseValues[0][0] - denseValues[1][0]) > 0.035f ||
            !(denseValues[4][0] < 0.9f * denseValues[5][0]) || !cloudClose(denseValues[6], denseValues[7])) {
            return RHITestResult::fail("Cloud layer failed to attenuate ground sunlight, map disagrees, or above-cloud sunlight is attenuated");
        }
        for (uint32_t index : {9u, 11u, 13u, 23u, 25u, 33u, 35u}) {
            if (!cloudBoundedT(denseValues[index])) { return RHITestResult::fail("Cloud camera transmittance outside [0,1]"); }
        }
        if (!(denseValues[11][0] < denseValues[9][0]) || denseValues[10][0] <= 0.0f ||
            !cloudClose(denseValues[12], denseValues[10], 0.25f, 1.0f) ||
            !cloudClose(denseValues[13], denseValues[11], 0.0f, 0.05f) ||
            !cloudClose(denseValues[32], denseValues[34]) || !cloudClose(denseValues[33], denseValues[35])) {
            return RHITestResult::fail("Cloud aerial lookup, distance attenuation, or offset primary origin disagrees with segment integration");
        }
        if (std::abs(denseValues[17][0] - denseValues[17][1]) > 1e-6f ||
            std::abs(denseValues[18][0] - denseValues[18][1]) > 1e-6f || denseValues[18][0] != 1.0f ||
            !cloudClose(denseValues[22], denseValues[24]) || !cloudClose(denseValues[23], denseValues[25]) ||
            denseValues[31][0] != 1.0f || denseValues[31][1] != 1.0f) {
            return RHITestResult::fail("Cloud shadow fallback or zero-density identity failed");
        }
        if (!(denseValues[36][0] < 0.9f * denseValues[37][0]) ||
            std::abs(denseValues[38][0] - denseValues[38][1]) > 1e-6f) {
            return RHITestResult::fail("Unmapped secondary daylight Moon failed analytic cloud receiver attenuation");
        }
        if (std::abs(denseValues[19][0] - denseValues[19][1]) > 0.003f ||
            !cloudClose(denseValues[16], denseValues[14], 0.1f, 10.0f) ||
            !cloudClose(denseValues[15], {denseValues[14][0] + denseValues[29][0],
                denseValues[14][1] + denseValues[29][1], denseValues[14][2] + denseValues[29][2], 1.0f}, 1e-5f, 0.01f)) {
            return RHITestResult::fail("Cloud wind wrap or disk-free environment capture policy failed");
        }
        world.weather.cloudDensity = 0.0f;
        if (!probe("cloud-zero", 120.0, zeroValues, zero, dense.get())) { return RHITestResult::fail(log); }
        for (uint32_t index : {0u, 4u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 27u, 28u, 29u}) {
            if (!cloudClose(zeroValues[index], clearValues[index], 0.0f, 0.0f)) {
                return RHITestResult::fail("Zero cloud density changed clear sky/camera/direct/capture domain at probe " + std::to_string(index));
            }
        }
        world.weather.cloudDensity = 0.75f;
        if (!probe("cloud-wind", 120.0, windValues, wind, dense.get())) { return RHITestResult::fail(log); }
        if (std::abs(windValues[20][0] - denseValues[20][0]) < 1e-5f ||
            std::abs(windValues[20][1] - denseValues[20][1]) <
                1e-3f * std::max(windValues[20][1], denseValues[20][1]) ||
            cloudClose(windValues[14], denseValues[14], 1e-5f, 0.001f) || windValues[39][0] <= 0.0f) {
            return RHITestResult::fail("Real-time wind did not change cloud density, receiver shadow and captured sky while astronomy is paused");
        }
        world.weather.noiseSeed = 28;
        if (!probe("cloud-seed", 120.0, seedValues, seed, dense.get())) { return RHITestResult::fail(log); }
        if (std::abs(seedValues[20][0] - windValues[20][0]) < 1e-5f) { return RHITestResult::fail("Cloud noise seed did not affect density field"); }
        // Distant sky samples the gas only. Wind and seed moved the clouds above,
        // while the gas and celestial sources feeding the ambient calculation stayed fixed.
        if (seedValues[56] != denseValues[56]) { return RHITestResult::fail("Cloud density fed back into distant sky lighting"); }
        world.sun.enabled = false;
        world.moon.enabled = true;
        world.moon.direction = {0.0f, -1.0f, 0.0f};
        world.weather.precipitation = 1.0f;
        if (!probe("cloud-night", 120.0, nightValues, night, dense.get())) { return RHITestResult::fail(log); }
        // Independent vertical integration through the default atmosphere: sample
        // heights 0.5 + i * (100 - 0.5) / 15 km, Beer attenuation times solar TOA.
        if (!cloudClose(denseValues[57], {1.34274438f, 1.51916888f, 1.29876151f, 1})) {
            return RHITestResult::fail("Cloud sunlight disagrees with the UE ground-level transmittance integral");
        }
        for (uint32_t channel = 0; channel < 3; ++channel) {
            if (!(denseValues[56][channel] > nightValues[56][channel] && nightValues[56][channel] > 0.0f) ||
                nightValues[57][channel] != 0.0f || nightValues[58][channel] <= 0.0f ||
                nightValues[58][channel] > night->parameters().moonIrradianceEnabled[channel]) {
                return RHITestResult::fail("Cloud distant sky or ground illuminance omitted the Moon or leaked disabled sunlight");
            }
        }
        if (nightValues[30][0] != 0.0f || nightValues[30][1] != 48.0f || nightValues[30][2] != 2.0f ||
            nightValues[2][2] != 0.0f || nightValues[3][2] <= 0.0f ||
            nightValues[26][2] != 1.125f || !(nightValues[20][1] < seedValues[20][1]) ||
            !(nightValues[36][0] < 0.9f * nightValues[37][0]) ||
            std::abs(nightValues[38][0] - nightValues[38][2]) > 0.001f) {
            return RHITestResult::fail("Dominant Moon map or Moon receiver attenuation failed");
        }
        world.sun.enabled = true;
        world.sun.direction = {-0.8660254f, -0.5f, 0.0f};
        world.moon.enabled = false;
        world.weather.cloudCoverage = 0.9f;
        // At this column the UE weather pattern has a lower fill than the old
        // noise field. Target moderate slant transmittance for the FP32 probe.
        world.weather.cloudDensity = 0.25f;
        world.weather.precipitation = 0.0f;
        world.weather.windSpeed = 0.0f;
        if (!probe("cloud-elevated-terrain", 120.0, terrainValues, terrain, dense.get())) { return RHITestResult::fail(log); }
        if (terrainValues[40][0] > 0.05f || terrainValues[40][1] < 0.005f ||
            terrainValues[40][2] <= 0.0f || terrainValues[40][2] >= 1.0f) {
            return RHITestResult::fail("300 m terrain cloud-shadow ray projection missed parallax or disagreed with analytic source columns");
        }
        // For this thin forward-lit layer, the exact source-facing cloud
        // radiance exceeds FP16. Check the 32F sky and capture preserve it.
        // The solar elevation is 30 degrees: the nearest sky nodes differ by
        // <2.8 degrees, versus the narrower HG lobe width (1-g)/sqrt(g) ~=12.8 degrees.
        // A 10% bound includes that angular interpolation and finite LUT noise.
        if (terrainValues[46][0] <= 65504.0f || terrainValues[14][0] <= 65504.0f || terrainValues[16][0] <= 65504.0f ||
            !cloudClose(terrainValues[14], terrainValues[46], 0.1f, 1.0f) ||
            !cloudClose(terrainValues[16], terrainValues[14], 0.02f, 1.0f)) {
            return RHITestResult::fail("32F sky/capture clipped physically valid weak-cloud forward radiance or disagreed with exact direction integration");
        }
        if (!probe("cloud-orbital-downward", 120.0, orbitValues, orbit, dense.get(), {0.0, 150000.0, 0.0})) {
            return RHITestResult::fail(log);
        }
        const std::array<float, 4> expectedOrbitalT{orbitValues[44][0] * orbitValues[43][0],
            orbitValues[44][1] * orbitValues[43][0], orbitValues[44][2] * orbitValues[43][0], 1.0f};
        if (!cloudBoundedT(orbitValues[42]) || !cloudBoundedT(orbitValues[44]) || orbitValues[41][0] <= 0.0f ||
            orbitValues[43][0] <= 0.0f || orbitValues[43][0] >= 0.99f ||
            orbitValues[42][0] >= orbitValues[44][0] || !cloudClose(orbitValues[42], expectedOrbitalT, 0.05f, 0.001f)) {
            return RHITestResult::fail("150 km downward cloud ray missed thin shell or disagreed with independent cloud/gas extinction composition");
        }
        for (bool highLayer : {false, true}) {
            world.sun.direction = highLayer ? float3(0.0f, -1.0f, 0.0f) : float3(-1.0f, -0.02f, 0.0f);
            world.weather.cloudBaseAltitudeKm = highLayer ? 34.0f : 1.5f;
            world.weather.cloudTopAltitudeKm = highLayer ? 40.0f : 4.0f;
            std::unique_ptr<AtmosphereResourcesGPU> extended;
            CloudReadback extendedValues;
            if (!probe(highLayer ? "cloud-shadow-high-layer" : "cloud-shadow-grazing", 0.0, extendedValues, extended, dense.get())) {
                return RHITestResult::fail(log);
            }
            if (extended->parameters().cloudShadowNearExtensionKm[0] <= 0.0f || extendedValues[62][0] != 1.0f ||
                !cloudBoundedT(extendedValues[62])) {
                return RHITestResult::fail("The extended cloud shadow projection did not cover a tall or grazing cloud column");
            }
            if (extendedValues[65] != std::array{0.0f, 1.0f, 0.0f, 1.0f}) {
                return RHITestResult::fail("Cloud shadow projection accepted a receiver beyond the near or original far plane");
            }
        }
        const auto stable = buildGPUAtmosphereParameters(world.snapshot(), {0.0, 2.0, 0.0});
        const auto subGrid = buildGPUAtmosphereParameters(world.snapshot(), {100.0, 2.0, 0.0});
        const auto moved = buildGPUAtmosphereParameters(world.snapshot(), {20000.0, 2.0, 0.0});
        if (stable.cloudShadowCentre != subGrid.cloudShadowCentre || stable.cloudShadowCentre == moved.cloudShadowCentre) {
            return RHITestResult::fail("Cloud shadow anchor drifted within its snapped cell or failed to follow the camera");
        }
        world.weather.humidity = 0.75f;
        AtmosphereResourcesGPU incompatible;
        if (!incompatible.initialize(*device, log, dense.get())) { return RHITestResult::fail(log); }
        bench::GPUCommands gpu(*device->getQueue(QueueType::Graphics));
        if (!gpu.initialize(*device)) { return RHITestResult::fail("Medium mismatch command setup failed"); }
        if (incompatible.record(*gpu.commands, world.snapshot(), {0.0, 2.0, 0.0}, log)) {
            return RHITestResult::fail("Weather-modified effective aerosol reused incompatible static LUTs");
        }
        world.weather.humidity = 0.0f;
        world.weather.cloudTopAltitudeKm = 101.0f;
        if (incompatible.record(*gpu.commands, world.snapshot(), {0.0, 2.0, 0.0}, log)) {
            return RHITestResult::fail("Active cloud shell outside atmosphere was accepted with inconsistent transport domains");
        }
        return RHITestResult::pass("Verified cloud transport, solar/lunar shadow columns, terrain parallax, orbital rays, snapped anchors and atlas coverage for tall and grazing cloud paths");
    }
};
METALLIC_REGISTER_RHI_TEST(CloudTransportTest);

using CloudIBLReadback = std::array<std::array<float, 4>, 14>;
struct alignas(16) CloudIBLProbeParams {
    render::ShaderSampledImage radiance;
    render::ShaderSampledImage pdf;
    render::GPUBufferSpan harmonics;
    render::GPUBufferSpan specular;
    render::GPUBufferSpan output;
    uint32_t reserved = 0;
};
constexpr uint64_t kCloudIBLProbeABI = 0x434c4f5544490001ull;
static_assert(sizeof(CloudIBLProbeParams) == 48 && offsetof(CloudIBLProbeParams, output) == 32);

struct CloudProviderRecording {
    render::Device& device;
    render::RenderWorld world;
    render::RenderSubsystemHost host;
    render::RenderFrameContext frame;
    render::QueueSubmissionTracker tracker;
    std::unique_ptr<render::CommandPool> pool;
    std::unique_ptr<render::CommandBuffer> commands;
    uint64_t frameIndex = 0;

    explicit CloudProviderRecording(render::Device& device) : device(device) {}
    ~CloudProviderRecording()
    {
        if (frame.completion().isSubmitted()) { (void)frame.wait(); }
        host.endFrame();
        frame.cancel();
        if (pool) { (void)pool->reset(); }
        (void)frame.reset();
        host.shutdown();
    }
    render::Result<> initialize(std::string& log)
    {
        using namespace render;
        if (!host.registerSubsystem<EnvironmentLightingSubsystem>(log)) { return makeError(Error::Failure); }
        auto result = host.initialize(device, 1, log);
        if (!result) { return result; }
        world.setEnvironment({.enabled = true});
        host.setWorld(&world);
        if (!(result = host.activate(EnvironmentLightingSubsystem::kSubsystemId, log))) { return result; }
        auto& queue = *device.getQueue(QueueType::Graphics);
        if (!(result = tracker.initialize(device, queue))) { return result; }
        result = device.createCommandPool(queue).transform([&](auto value) { pool = std::move(value); });
        return result ? pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); }) : result;
    }
    render::Result<> begin(std::string& log)
    {
        auto result = frame.begin(frameIndex++);
        if (result) { result = pool->reset(); }
        if (result) { result = commands->begin(frame.submissionContext()); }
        if (result) { result = host.beginFrame(frame.frameIndex(), 0, nullptr, log, &frame); }
        const std::array required{render::EnvironmentLightingSubsystem::kSubsystemId};
        return result ? host.recordPreGraph(*commands, nullptr, required, log) : result;
    }
    render::Result<> submit()
    {
        auto result = commands->end();
        host.endFrame();
        render::CommandBuffer* buffers[]{commands.get()};
        if (result) { result = tracker.submit({.commandBuffers = buffers}, frame); }
        return result ? frame.wait(30'000'000'000ull) : result;
    }
};

class VoxelCloudWindTest final : public RHITest {
public:
    VoxelCloudWindTest() { name = "voxel_cloud_wind_and_dynamic_shadows"; type = RHITestType::Rendering; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"environment.clouds.wind", "environment.clouds.shadow.map",
            "environment.clouds.voxel.self.shadow"}, bench::Layer::Core, "binding", "binding",
            {"voxel-wind-initial.tsv", "voxel-wind-moving.tsv", "voxel-wind-stopped.tsv"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr size_t width = 32;
        using Grid = std::array<std::array<float, 4>, width * width>;
        std::unique_ptr<Device> device;
        auto result = createDevice({.applicationName = "Local cloud wind and shadows",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); });
        if (!result) { return RHITestResult::fail("Cloud wind device setup: " + std::string(toString(result))); }
        std::string log;
        ComputeKernel kernel;
        result = ShaderRegistry::instance().getComputeKernel(*device,
            SlangShaderDesc{.moduleName = "CloudsProbe", .entryPointName = "voxelCloudWindProbeMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
            ComputeKernelDesc{.parameters = parameterAbi<CloudsProbeParams>(kCloudsProbeABI, ParameterTransport::InlinePush),
                .debugName = "Local cloud wind probe"}, kernel, log);
        if (!result) { return RHITestResult::fail(log); }
        std::unique_ptr<Buffer> output;
        result = device->createBuffer({.size = sizeof(Grid), .structureStride = 16,
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute})
            .transform([&](auto value) { output = std::move(value); });
        if (!result) { return RHITestResult::fail("Cloud wind readback allocation failed"); }
        CloudProviderRecording recording(*device);
        if (!recording.initialize(log)) { return RHITestResult::fail(log); }
        auto registry = ResourceRegistry::forDevice(*device);
        if (!registry) { return RHITestResult::fail("Cloud wind registry unavailable"); }
        auto capture = [&](Grid& grid) {
            if (!recording.begin(log)) { return false; }
            auto publication = recording.host.get<EnvironmentLightingSubsystem>()->resolveRadiance(*device, *recording.commands,
                recording.host, recording.world.environmentSnapshot(), {0.0, 2.0, 0.0}, log);
            if (!publication || !publication->cloudShadowView || !publication->atmosphereParametersBuffer) { return false; }
            ParameterWriter writer(*device, **registry, &recording.frame);
            CloudsProbeParams probe{};
            probe.resources.parameters = writer.bufferSpan(publication->atmosphereParametersBuffer, 16, 16);
            probe.resources.sourceMip = writer.sampledImage(publication->cloudShadowView);
            probe.resources.aerial = writer.bufferSpan(output.get(), 16, 16);
            auto encoded = writer.encode(probe, kCloudsProbeABI, ParameterTransport::InlinePush);
            if (!encoded || !kernel.dispatch(*recording.commands, *encoded, width / 8, width / 8)) { return false; }
            BufferBarrierDesc barrier{.buffer = output.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}, .range = {.offset = 0, .size = sizeof(Grid)}};
            if (!recording.commands->synchronize({.buffers = {&barrier, 1}}) || !recording.submit()) { return false; }
            output->invalidate();
            const void* mapped = output->map();
            if (!mapped) { return false; }
            std::memcpy(grid.data(), mapped, sizeof(grid));
            output->unmap();
            return std::ranges::all_of(grid, [](const auto& pixel) { return cloudBoundedT(pixel) && pixel[3] == 1.0f; });
        };
        environment::WorldEnvironment world;
        world.source = environment::EnvironmentSource::PhysicalAtmosphere;
        world.time.paused = true;
        world.sun.enabled = true;
        world.sun.direction = {0.0f, -1.0f, 0.0f};
        auto& weather = world.weather;
        weather.cloudEnabled = true;
        weather.cloudCoverage = 1.0f;
        weather.cloudShadowExtentKm = 4.0f;
        weather.cloudDetailWorldSizeKm = 0.4f;
        weather.voxelCloud = environment::VoxelCloudBounds{{-1200, 1550, -1200}, {400, 2650, 400}};
        weather.windDirection = {3.0f, 4.0f};
        Grid initial, calm, moving, stopped;
        if (!recording.world.setWorldEnvironment(world) || !capture(initial)) { return RHITestResult::fail("Initial cloud: " + log); }
        recording.world.advanceWorldEnvironment(12.0);
        if (!capture(calm) || calm != initial) { return RHITestResult::fail("Zero wind changed voxel cloud or shadows: " + log); }
        weather.windSpeed = 25.0f;
        recording.world.setWorldEnvironment(world);
        recording.world.advanceWorldEnvironment(50.0); // 750 m east and 1000 m north.
        if (!capture(moving)) { return RHITestResult::fail("Advected cloud: " + log); }
        weather.windSpeed = 0.0f;
        recording.world.setWorldEnvironment(world);
        recording.world.advanceWorldEnvironment(40.0);
        if (!capture(stopped)) { return RHITestResult::fail("Stopped cloud: " + log); }
        if (!saveCloudProbe(context, "voxel-wind-initial", initial) || !saveCloudProbe(context, "voxel-wind-moving", moving) ||
            !saveCloudProbe(context, "voxel-wind-stopped", stopped)) { return RHITestResult::fail("Could not write wind evidence"); }
        if (stopped != moving) { return RHITestResult::fail("Stopping the wind moved or changed the cloud or its shadows"); }
        std::array<float, 3> clearAfter{}, shadedAfter{}, alignedError{};
        bool partiallyLitInterior = false;
        for (size_t z = 0; z < width; ++z) {
            for (size_t x = 0; x < width; ++x) {
                const auto& voxel = moving[z * width + x];
                partiallyLitInterior |= voxel[2] < 0.95f && voxel[2] > voxel[1] + 0.05f;
                for (size_t c = 0; c < 3; ++c) {
                    const float before = initial[z * width + x][c];
                    const float after = moving[z * width + x][c];
                    clearAfter[c] = std::max(clearAfter[c], after - before);
                    shadedAfter[c] = std::max(shadedAfter[c], before - after);
                    const float expected = x >= 6 && z >= 8 ? initial[(z - 8) * width + x - 6][c] : 1.0f;
                    alignedError[c] = std::max(alignedError[c], std::abs(after - expected));
                }
            }
        }
        if (!partiallyLitInterior) {
            return RHITestResult::fail("No interior receiver showed a shorter attenuated sunlight path than the ground below");
        }
        for (size_t c = 0; c < 3; ++c) {
            if (clearAfter[c] < 0.2f || shadedAfter[c] < 0.2f || alignedError[c] > 0.015f) {
                return RHITestResult::fail("Incorrect wind translation in " + std::string(std::array{"cloud column", "ground atlas", "self-shadow"}[c]) +
                    ": clearing=" + std::to_string(clearAfter[c]) + ", darkening=" + std::to_string(shadedAfter[c]) +
                    ", max aligned error=" + std::to_string(alignedError[c]));
            }
        }
        return RHITestResult::pass("Measured the same 750 m east / 1000 m north displacement in the cloud column, ground atlas and cloud self-shadow, with stationary zero-wind and stopped states");
    }
};
METALLIC_REGISTER_RHI_TEST(VoxelCloudWindTest);

class CloudIBLPublicationTest final : public RHITest {
public:
    CloudIBLPublicationTest() { name = "cloud_provider_capture_sh_specular_pdf"; type = RHITestType::Resource; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"environment.clouds.capture", "environment.clouds.irradiance.sh",
            "environment.clouds.specular", "environment.clouds.importance.pdf", "environment.clouds.publication"},
            bench::Layer::Core, "binding", "binding", {"cloud-ibl-clear.tsv", "cloud-ibl-dense.tsv", "cloud-ibl-wind.tsv"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        std::unique_ptr<Device> device;
        auto result = createDevice({.applicationName = "Cloud environment IBL publication",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); });
        if (!result) { return RHITestResult::fail("Cloud IBL device setup: " + std::string(toString(result))); }
        ComputeKernel kernel;
        std::string log;
        result = ShaderRegistry::instance().getComputeKernel(*device,
            SlangShaderDesc{.moduleName = "CloudIBLProbe", .entryPointName = "cloudIBLProbeMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
            ComputeKernelDesc{.parameters = parameterAbi<CloudIBLProbeParams>(kCloudIBLProbeABI, ParameterTransport::InlinePush),
                .debugName = "Cloud IBL publication probe"}, kernel, log);
        if (!result) { return RHITestResult::fail(log); }
        std::unique_ptr<Buffer> output;
        result = device->createBuffer({.size = sizeof(CloudIBLReadback), .structureStride = 16,
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute})
            .transform([&](auto value) { output = std::move(value); });
        if (!result) { return RHITestResult::fail("Cloud IBL readback allocation failed"); }
        CloudProviderRecording recording(*device);
        if (!recording.initialize(log)) { return RHITestResult::fail(log); }
        environment::WorldEnvironment world;
        world.source = environment::EnvironmentSource::PhysicalAtmosphere;
        world.sun.enabled = true;
        world.sun.direction = {0.0f, -1.0f, 0.0f};
        const auto authoredSun = world.sun;
        EnvironmentLightingSnapshot clear, dense, wind, repeated;
        CloudIBLReadback clearValues, denseValues, windValues, repeatedValues;
        auto readPublication = [&](const char* label, double elapsed, EnvironmentLightingSnapshot& publication, CloudIBLReadback& values) {
            if (!recording.begin(log)) { return false; }
            auto resolved = recording.host.get<EnvironmentLightingSubsystem>()->resolveRadiance(*device, *recording.commands,
                recording.host, world.snapshot(1, 1, 1, 1, 1, elapsed), {0.0, 2.0, 0.0}, log);
            if (!resolved) { return false; }
            publication = std::move(*resolved);
            if (!publication.valid() || !publication.prefilteredSpecularBuffer || !publication.cloudShadowView) { return false; }
            auto registry = ResourceRegistry::forDevice(*device);
            if (!registry) { return false; }
            ParameterWriter writer(*device, **registry, &recording.frame);
            CloudIBLProbeParams probe{};
            probe.radiance = writer.sampledImage(publication.radianceView);
            probe.pdf = writer.sampledImage(publication.pdfView);
            probe.harmonics = writer.bufferSpan(publication.sphericalHarmonicsBuffer, 16, 16);
            probe.specular = writer.bufferSpan(publication.prefilteredSpecularBuffer, 16, 16);
            probe.output = writer.bufferSpan(output.get(), 16, 16);
            auto encoded = writer.encode(probe, kCloudIBLProbeABI, ParameterTransport::InlinePush);
            if (!encoded || !kernel.dispatch(*recording.commands, *encoded, 1)) { return false; }
            BufferBarrierDesc barrier{.buffer = output.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}, .range = {.offset = 0, .size = sizeof(values)}};
            if (!recording.commands->synchronize({.buffers = {&barrier, 1}}) || !recording.submit()) { return false; }
            output->invalidate();
            const void* mapped = output->map();
            if (!mapped) { return false; }
            std::memcpy(values.data(), mapped, sizeof(values));
            output->unmap();
            for (const auto& value : values) {
                for (float channel : value) { if (!std::isfinite(channel)) { return false; } }
                if (value[3] != 1.0f) { return false; }
            }
            return saveCloudProbe(context, label, values);
        };
        if (!readPublication("cloud-ibl-clear", 0.0, clear, clearValues)) { return RHITestResult::fail("Clear IBL publication: " + log); }
        world.weather.cloudEnabled = true;
        world.weather.cloudCoverage = 1.0f;
        world.weather.cloudDensity = 0.75f;
        world.weather.windSpeed = 30.0f;
        world.weather.noiseSeed = 27;
        if (!readPublication("cloud-ibl-dense", 0.0, dense, denseValues) ||
            !readPublication("cloud-ibl-wind", 120.0, wind, windValues) ||
            !readPublication("cloud-ibl-repeat", 120.0, repeated, repeatedValues)) { return RHITestResult::fail("Cloud IBL publication: " + log); }
        auto changedResources = [](const EnvironmentLightingSnapshot& a, const EnvironmentLightingSnapshot& b) {
            return a.resourceRevision != b.resourceRevision && a.radianceView != b.radianceView && a.pdfView != b.pdfView &&
                a.sphericalHarmonicsBuffer != b.sphericalHarmonicsBuffer && a.prefilteredSpecularBuffer != b.prefilteredSpecularBuffer &&
                a.cloudShadowView != b.cloudShadowView && a.transmittanceView == b.transmittanceView && a.multiScatteringView == b.multiScatteringView;
        };
        if (!changedResources(clear, dense) || !changedResources(dense, wind) ||
            repeated.retainedResources != wind.retainedResources || repeated.resourceRevision != wind.resourceRevision ||
            repeatedValues != windValues || !(world.sun == authoredSun)) {
            return RHITestResult::fail("Cloud IBL invalidation, static LUT sharing, publication reuse, or authored Sun immutability failed");
        }
        for (uint32_t domain : {0u, 1u, 2u, 3u, 12u}) {
            if (cloudClose(clearValues[domain], denseValues[domain], 1e-5f, 1e-6f) ||
                cloudClose(denseValues[domain], windValues[domain], 1e-5f, 1e-6f)) {
                return RHITestResult::fail("Cloud coverage/wind left capture, sharp/rough IBL, irradiance SH or PDF stale at domain " + std::to_string(domain));
            }
        }
        for (const auto* values : {&clearValues, &denseValues, &windValues}) {
            if ((*values)[0][0] <= 0.0f || (*values)[1][0] <= 0.0f || (*values)[2][0] <= 0.0f ||
                (*values)[12][0] <= 0.0f || (*values)[13][0] <= 0.0f ||
                !cloudClose((*values)[1], (*values)[0], 0.15f, 1.0f)) {
                return RHITestResult::fail("Cloud capture/specular/PDF is empty or sharp convolution disagrees with captured sky");
            }
            const float shMeanFactor = 11.1366559937f; // 4*pi * Y00 * cosine convolution(pi).
            const std::array<float, 4> expectedSH{(*values)[0][0] * shMeanFactor, (*values)[0][1] * shMeanFactor,
                (*values)[0][2] * shMeanFactor, 1.0f};
            if (!cloudClose((*values)[3], expectedSH, 0.15f, 1.0f)) {
                return RHITestResult::fail("Cosine-convolved SH coefficient 0 disagrees with independent solid-angle capture quadrature");
            }
        }
        const bench::Json evidence{{"clearRevision", clear.resourceRevision}, {"denseRevision", dense.resourceRevision},
            {"windRevision", wind.resourceRevision}, {"staticMediumShared", true}, {"authoredSunUnchanged", true},
            {"domainsChanged", {"disk-free capture", "irradiance SH", "sharp/rough specular", "importance PDF"}}};
        if (context.evidence) { context.evidence->json("cloud-ibl-publication.json", evidence); }
        else { bench::writeJson(context.outputDirectory / "cloud-ibl-publication.json", evidence); }
        return RHITestResult::pass("Submitted provider publications rebuild disk-free capture, SH, sharp/rough GGX and PDF for coverage/wind; same medium shared, identical content reused, intrinsic Sun preserved");
    }
};
METALLIC_REGISTER_RHI_TEST(CloudIBLPublicationTest);

class CloudNeuralSkyViewIBLParityTest final : public RHITest {
public:
    CloudNeuralSkyViewIBLParityTest() { name = "cloud_provider_neural_skyview_ibl_parity"; type = RHITestType::Resource; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"environment.clouds.neural.skyview", "environment.clouds.neural.ibl",
            "environment.clouds.static.medium.reuse"}, bench::Layer::Core, "binding", "binding",
            {"cloud-neural-ibl-analytical.tsv", "cloud-neural-ibl-balanced.tsv", "cloud-neural-ibl-perf.tsv"});
    }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        std::unique_ptr<Device> device;
        auto result = createDevice({.applicationName = "Cloud neural SkyView and IBL parity",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); });
        if (!result) { return RHITestResult::fail("Neural SkyView device setup: " + std::string(toString(result))); }
        ComputeKernel kernel;
        std::string log;
        result = ShaderRegistry::instance().getComputeKernel(*device,
            SlangShaderDesc{.moduleName = "CloudIBLProbe", .entryPointName = "cloudIBLProbeMain",
                .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
            ComputeKernelDesc{.parameters = parameterAbi<CloudIBLProbeParams>(kCloudIBLProbeABI, ParameterTransport::InlinePush),
                .debugName = "Cloud neural IBL publication probe"}, kernel, log);
        if (!result) { return RHITestResult::fail(log); }
        std::unique_ptr<Buffer> output;
        result = device->createBuffer({.size = sizeof(CloudIBLReadback), .structureStride = 16,
            .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostReadback,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute})
            .transform([&](auto value) { output = std::move(value); });
        if (!result) { return RHITestResult::fail("Neural SkyView readback allocation failed"); }
        CloudProviderRecording recording(*device);
        if (!recording.initialize(log)) { return RHITestResult::fail(log); }

        // Sunset/twilight geometry: Sun at -1.15 deg below horizon is occluded at 500 m
        // (Analytical CloudLightingLut) while still illuminating clouds at 2..5 km altitude.
        environment::WorldEnvironment world;
        world.source = environment::EnvironmentSource::PhysicalAtmosphere;
        world.sun.enabled = true;
        const float sunLen = std::hypot(1.0f, 0.02f);
        world.sun.direction = {-1.0f / sunLen, 0.02f / sunLen, 0.0f};
        world.moon.enabled = false;
        world.weather.cloudEnabled = true;
        world.weather.cloudCoverage = 0.85f;
        world.weather.cloudDensity = 0.75f;
        world.weather.cloudBaseAltitudeKm = 2.0f;
        world.weather.cloudTopAltitudeKm = 5.0f;
        world.weather.noiseSeed = 27;

        EnvironmentLightingSnapshot analytical, neuralBalanced, neuralRepeated, neuralPerf;
        CloudIBLReadback analyticalValues, neuralBalancedValues, neuralRepeatedValues, neuralPerfValues;
        auto readPublication = [&](const char* label, EnvironmentLightingSnapshot& publication, CloudIBLReadback& values) {
            if (!recording.begin(log)) { return false; }
            auto resolved = recording.host.get<EnvironmentLightingSubsystem>()->resolveRadiance(*device, *recording.commands,
                recording.host, world.snapshot(1, 1, 1, 1, 1, 0.0), {0.0, 2.0, 0.0}, log);
            if (!resolved) { return false; }
            publication = std::move(*resolved);
            if (!publication.valid() || !publication.prefilteredSpecularBuffer || !publication.cloudShadowView ||
                !publication.skyView) { return false; }
            auto registry = ResourceRegistry::forDevice(*device);
            if (!registry) { return false; }
            ParameterWriter writer(*device, **registry, &recording.frame);
            CloudIBLProbeParams probe{};
            probe.radiance = writer.sampledImage(publication.radianceView);
            probe.pdf = writer.sampledImage(publication.pdfView);
            probe.harmonics = writer.bufferSpan(publication.sphericalHarmonicsBuffer, 16, 16);
            probe.specular = writer.bufferSpan(publication.prefilteredSpecularBuffer, 16, 16);
            probe.output = writer.bufferSpan(output.get(), 16, 16);
            auto encoded = writer.encode(probe, kCloudIBLProbeABI, ParameterTransport::InlinePush);
            if (!encoded || !kernel.dispatch(*recording.commands, *encoded, 1)) { return false; }
            BufferBarrierDesc barrier{.buffer = output.get(), .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}, .range = {.offset = 0, .size = sizeof(values)}};
            if (!recording.commands->synchronize({.buffers = {&barrier, 1}}) || !recording.submit()) { return false; }
            output->invalidate();
            const void* mapped = output->map();
            if (!mapped) { return false; }
            std::memcpy(values.data(), mapped, sizeof(values));
            output->unmap();
            for (const auto& value : values) {
                for (float channel : value) { if (!std::isfinite(channel)) { return false; } }
                if (value[3] != 1.0f) { return false; }
            }
            return saveCloudProbe(context, label, values);
        };

        world.weather.cloudShadingModel = environment::CloudShadingModel::Analytical;
        if (!readPublication("cloud-neural-ibl-analytical", analytical, analyticalValues)) {
            return RHITestResult::fail("Analytical sunset IBL publication failed: " + log);
        }
        if (analytical.cloudNeuralEnvLutView != nullptr) {
            return RHITestResult::fail("Analytical publication unexpectedly allocated cloudNeuralEnvLutView");
        }

        world.weather.cloudShadingModel = environment::CloudShadingModel::Neural;
        world.weather.cloudNeuralProfile = 1u; // Balanced (2x32)
        if (!readPublication("cloud-neural-ibl-balanced", neuralBalanced, neuralBalancedValues) ||
            !readPublication("cloud-neural-ibl-balanced-repeat", neuralRepeated, neuralRepeatedValues)) {
            return RHITestResult::fail("Neural Balanced SkyView/IBL publication failed: " + log);
        }
        if (neuralBalanced.cloudNeuralEnvLutView == nullptr) {
            return RHITestResult::fail("Neural publication did not expose cloudNeuralEnvLutView");
        }
        if (neuralBalanced.resourceRevision == analytical.resourceRevision ||
            neuralBalanced.skyView == analytical.skyView ||
            neuralBalanced.radianceView == analytical.radianceView ||
            neuralBalanced.sphericalHarmonicsBuffer == analytical.sphericalHarmonicsBuffer ||
            neuralBalanced.prefilteredSpecularBuffer == analytical.prefilteredSpecularBuffer ||
            neuralBalanced.pdfView == analytical.pdfView) {
            return RHITestResult::fail("Enabling Neural cloud shading did not invalidate SkyView/IBL publication");
        }
        if (neuralBalanced.transmittanceView != analytical.transmittanceView ||
            neuralBalanced.multiScatteringView != analytical.multiScatteringView) {
            return RHITestResult::fail("Neural cloud shading rebuilt static Transmittance/MultiScattering medium LUTs instead of sharing them");
        }
        if (neuralRepeated.retainedResources != neuralBalanced.retainedResources ||
            neuralRepeated.resourceRevision != neuralBalanced.resourceRevision ||
            neuralRepeated.cloudNeuralEnvLutView != neuralBalanced.cloudNeuralEnvLutView ||
            neuralRepeatedValues != neuralBalancedValues) {
            return RHITestResult::fail("Identical Neural cloud state did not hit the cached publication");
        }

        world.weather.cloudNeuralProfile = 0u; // Performance (2x16)
        if (!readPublication("cloud-neural-ibl-perf", neuralPerf, neuralPerfValues)) {
            return RHITestResult::fail("Neural Performance SkyView/IBL publication failed: " + log);
        }
        if (neuralPerf.cloudNeuralEnvLutView == nullptr ||
            neuralPerf.resourceRevision == neuralBalanced.resourceRevision ||
            neuralPerf.transmittanceView != analytical.transmittanceView ||
            neuralPerf.multiScatteringView != analytical.multiScatteringView) {
            return RHITestResult::fail("Switching cloudNeuralProfile failed cache invalidation or static medium LUT sharing");
        }

        const auto rgbSum = [](const std::array<float, 4>& v) { return v[0] + v[1] + v[2]; };
        for (const auto* values : {&neuralBalancedValues, &neuralPerfValues}) {
            if (rgbSum((*values)[0]) <= 0.0f || rgbSum((*values)[1]) <= 0.0f || rgbSum((*values)[2]) <= 0.0f ||
                rgbSum((*values)[3]) <= 0.0f || (*values)[12][0] <= 0.0f || (*values)[13][0] <= 0.0f ||
                !cloudClose((*values)[1], (*values)[0], 0.15f, 1.0f)) {
                return RHITestResult::fail("Neural SkyView/IBL capture, GGX specular, SH or PDF is empty or inconsistent");
            }
            const float shMeanFactor = 11.1366559937f;
            const std::array<float, 4> expectedSH{(*values)[0][0] * shMeanFactor, (*values)[0][1] * shMeanFactor,
                (*values)[0][2] * shMeanFactor, 1.0f};
            if (!cloudClose((*values)[3], expectedSH, 0.15f, 1.0f)) {
                return RHITestResult::fail("Neural SkyView cosine-convolved SH DC disagrees with captured sky quadrature");
            }
        }

        const float analyticalCaptureSum = rgbSum(analyticalValues[0]);
        const float neuralCaptureSum = rgbSum(neuralBalancedValues[0]);
        const float analyticalSHSum = rgbSum(analyticalValues[3]);
        const float neuralSHSum = rgbSum(neuralBalancedValues[3]);
        const float analyticalSpecSum = rgbSum(analyticalValues[1]);
        const float neuralSpecSum = rgbSum(neuralBalancedValues[1]);
        if (!(neuralCaptureSum > analyticalCaptureSum * 1.15f) ||
            !(neuralSHSum > analyticalSHSum * 1.15f) ||
            !(neuralSpecSum > analyticalSpecSum * 1.15f)) {
            return RHITestResult::fail("Neural twilight SkyView/IBL did not produce distinctly brighter sunlit clouds than Analytical 500 m sun (capture " +
                std::to_string(neuralCaptureSum) + " vs " + std::to_string(analyticalCaptureSum) +
                ", SH " + std::to_string(neuralSHSum) + " vs " + std::to_string(analyticalSHSum) +
                ", spec " + std::to_string(neuralSpecSum) + " vs " + std::to_string(analyticalSpecSum) + ")");
        }

        const bench::Json evidence{
            {"analyticalRevision", analytical.resourceRevision},
            {"neuralBalancedRevision", neuralBalanced.resourceRevision},
            {"neuralPerfRevision", neuralPerf.resourceRevision},
            {"staticMediumShared", true},
            {"analyticalCaptureSum", analyticalCaptureSum},
            {"neuralCaptureSum", neuralCaptureSum},
            {"analyticalSHSum", analyticalSHSum},
            {"neuralSHSum", neuralSHSum},
            {"analyticalSpecularSum", analyticalSpecSum},
            {"neuralSpecularSum", neuralSpecSum},
        };
        if (context.evidence) { context.evidence->json("cloud-neural-skyview-ibl-parity.json", evidence); }
        else { bench::writeJson(context.outputDirectory / "cloud-neural-skyview-ibl-parity.json", evidence); }
        return RHITestResult::pass("Verified EVNCS SkyView/EnvironmentCapture/L2 SH/GGX specular/PDF parity, shared static medium LUTs, profile cache keys, and twilight sunlit cloud brightness");
    }
};
METALLIC_REGISTER_RHI_TEST(CloudNeuralSkyViewIBLParityTest);

class CloudWindHysteresisSyncTest final : public RHITest {
public:
    CloudWindHysteresisSyncTest()
    {
        name = "cloud_provider_wind_hysteresis_and_large_jump";
        type = RHITestType::Resource;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        std::unique_ptr<Device> device;
        auto result = createDevice({.applicationName = "Cloud wind hysteresis sync readback",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true})
            .transform([&](auto value) { device = std::move(value); });
        if (!result) { return RHITestResult::fail("Cloud wind hysteresis device setup: " + std::string(toString(result))); }
        std::string log;
        CloudProviderRecording recording(*device);
        if (!recording.initialize(log)) { return RHITestResult::fail(log); }
        std::unique_ptr<Buffer> paramReadback;
        if (!device->createBuffer({.size = sizeof(GPUAtmosphereParameters), .structureStride = 16,
                .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback})
                .transform([&](auto b) { paramReadback = std::move(b); })) {
            return RHITestResult::fail("Param readback alloc failed");
        }

        environment::WorldEnvironment world;
        world.source = environment::EnvironmentSource::PhysicalAtmosphere;
        world.sun.enabled = true;
        world.sun.direction = {0.0f, -1.0f, 0.0f};
        world.weather.cloudEnabled = true;
        world.weather.cloudCoverage = 0.75f;
        world.weather.cloudDensity = 0.75f;
        world.weather.cloudShadowExtentKm = 32.0f; // 25 m shadow threshold, 125 m IBL threshold
        world.weather.windSpeed = 30.0f;
        world.weather.noiseSeed = 27;

        auto resolveAndReadParams = [&](double elapsed, EnvironmentLightingSnapshot& snap, GPUAtmosphereParameters& gpuParams) {
            if (!recording.begin(log)) { return false; }
            auto resolved = recording.host.get<EnvironmentLightingSubsystem>()->resolveRadiance(
                *device, *recording.commands, recording.host,
                world.snapshot(1, 1, 1, 1, 1, elapsed), {0.0, 2.0, 0.0}, log);
            if (!resolved || !resolved->atmosphereParametersBuffer) { return false; }
            snap = std::move(*resolved);
            BufferBarrierDesc before{.buffer = snap.atmosphereParametersBuffer,
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                .range = {.offset = 0, .size = sizeof(GPUAtmosphereParameters)}};
            auto src = snap.atmosphereParametersBuffer->slice({0, sizeof(GPUAtmosphereParameters)});
            auto dst = paramReadback->slice({0, sizeof(GPUAtmosphereParameters)});
            if (!recording.commands->synchronize({.buffers = {&before, 1}}) || !src || !dst ||
                !recording.commands->copyBuffer(*src, *dst)) {
                return false;
            }
            BufferBarrierDesc after{.buffer = paramReadback.get(),
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead},
                .range = {.offset = 0, .size = sizeof(GPUAtmosphereParameters)}};
            if (!recording.commands->synchronize({.buffers = {&after, 1}}) || !recording.submit()) {
                return false;
            }
            paramReadback->invalidate();
            const void* mapped = paramReadback->map();
            if (!mapped) { return false; }
            std::memcpy(&gpuParams, mapped, sizeof(gpuParams));
            paramReadback->unmap();
            return true;
        };

        auto* envSub = recording.host.get<EnvironmentLightingSubsystem>();
        EnvironmentLightingSnapshot t0, tSub, tShadow, tJump;
        GPUAtmosphereParameters p0{}, pSub{}, pShadow{}, pJump{};
        if (!resolveAndReadParams(0.0, t0, p0)) { return RHITestResult::fail("t=0 failed: " + log); }
        const uint64_t producersAfter0 = envSub->physicalProducerCount();

        // t = 0.5 s -> 15 m drift (< 25 m): Tier 1 hit (0 GPU precompute), live cloudAdvection updated!
        if (!resolveAndReadParams(0.5, tSub, pSub)) { return RHITestResult::fail("t=0.5 failed: " + log); }
        const auto expectedSub = buildGPUAtmosphereParameters(world.snapshot(1, 1, 1, 1, 1, 0.5), {0.0, 2.0, 0.0});
        if (envSub->physicalProducerCount() != producersAfter0 ||
            tSub.resourceRevision != t0.resourceRevision ||
            tSub.cloudShadowView != t0.cloudShadowView ||
            tSub.radianceView != t0.radianceView ||
            std::abs(pSub.cloudAdvection[0] - expectedSub.cloudAdvection[0]) > 1e-6f) {
            return RHITestResult::fail("Sub-threshold sync resolveRadiance rebuilt GPU LUTs or failed to update live cloudAdvection");
        }

        // t = 1.5 s -> 45 m drift (>= 25 m shadow, < 125 m IBL): CloudShadow-only sync rebuild!
        const uint64_t iblBeforeShadow = envSub->iblProducerCount();
        if (!resolveAndReadParams(1.5, tShadow, pShadow)) { return RHITestResult::fail("t=1.5 failed: " + log); }
        if (tShadow.cloudShadowView == t0.cloudShadowView ||
            tShadow.radianceView != t0.radianceView ||
            tShadow.sphericalHarmonicsBuffer != t0.sphericalHarmonicsBuffer ||
            tShadow.resourceRevision == t0.resourceRevision ||
            envSub->iblProducerCount() != iblBeforeShadow) {
            return RHITestResult::fail("Mid-threshold sync resolveRadiance failed CloudShadow-only update or unexpectedly rebuilt IBL");
        }

        // t = 25.0 s -> 750 m jump (>= 500 m): full synchronous 1-frame rebuild with distinct immutable resources!
        if (!resolveAndReadParams(25.0, tJump, pJump)) { return RHITestResult::fail("t=25.0 failed: " + log); }
        if (tJump.cloudShadowView == tShadow.cloudShadowView ||
            tJump.radianceView == t0.radianceView ||
            tJump.sphericalHarmonicsBuffer == t0.sphericalHarmonicsBuffer ||
            tJump.prefilteredSpecularBuffer == t0.prefilteredSpecularBuffer ||
            tJump.resourceRevision == tShadow.resourceRevision ||
            tJump.transmittanceView != t0.transmittanceView ||
            tJump.multiScatteringView != t0.multiScatteringView) {
            return RHITestResult::fail("Large jump sync resolveRadiance failed full distinct rebuild or lost static medium sharing");
        }
        return RHITestResult::pass("Verified synchronous resolveRadiance Tier 1 live parameter update, CloudShadow-only mid-drift rebuild, and full distinct large-jump rebuild");
    }
};
METALLIC_REGISTER_RHI_TEST(CloudWindHysteresisSyncTest);

} // namespace
} // namespace metallic::tests
