#include "TestResourceParameters.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/SceneLightResources.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Scene/IESProfile.h"
#include "Runtime/Scene/SceneDocument.h"
#include "stb/stb_image_write.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>

namespace metallic::tests {
namespace {

constexpr size_t kPhotometricProbeRecords = 19;

class PhotometricProbePass final : public render::UnsafePass {
public:
    std::span<const render::RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array ids{render::EnvironmentLightingSubsystem::kSubsystemId};
        return ids;
    }
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferOutput("data").buffer(kPhotometricProbeRecords * 16, 16).storageReadWrite();
        return reflection;
    }
    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        device_ = context.device;
        render::ShaderCompileResult shader;
        auto result = render::compileSlangShaderToSpirv({.moduleName = "PhotometricProbe",
            .entryPointName = "photometricProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
        if (!result) { log = shader.diagnostics; return result; }
        const render::ComputeResourceBindingDesc bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::PhotometricProbeResources, output), .kind = render::ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::PhotometricProbeResources, irradiance), .kind = render::ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::PhotometricProbeResources, lights), .kind = render::ComputeResourceBindingKind::StorageBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::PhotometricProbeResources, celestialLights), .kind = render::ComputeResourceBindingKind::StorageBuffer}};
        return program_.initialize(*device_, {
            .spirv = shader.spirv,
            .bindings = {bindings, 4},
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(metallic::tests::PhotometricProbeResources),
        }, log);
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        auto result = lights_.update(*device_, context.commandBuffer(), *context.subsystems(),
            nullptr, context.world()->lighting());
        if (!result) { return result; }
        const auto& environment = context.subsystem<render::EnvironmentLightingSubsystem>()->snapshot();
        const render::ComputeDispatchBinding bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::PhotometricProbeResources, output), .buffer = context.outputBuffer("data").buffer()},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::PhotometricProbeResources, irradiance), .buffer = environment.sphericalHarmonicsBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::PhotometricProbeResources, lights), .buffer = lights_.buffer()},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::PhotometricProbeResources, celestialLights), .buffer = environment.celestialLightsBuffer}};
        return program_.dispatch({.commandBuffer = &context.commandBuffer(), .bindings = {bindings, 4}});
    }
private:
    render::Device* device_ = nullptr;
    render::ComputeProgram program_;
    render::SceneLightResources lights_;
};

class PhotometricGPUTest final : public RHITest {
public:
    PhotometricGPUTest() { type = RHITestType::Rendering; name = "photometric_gpu_units_falloff_sh"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::unique_ptr<render::Device> device;
        auto deviceResult = render::createDevice({.applicationName = "GPU photometry",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (render::hasError(deviceResult, render::Error::Unsupported)) {
            return RHITestResult::skip("requires bindless descriptors");
        }
        if (!deviceResult) { return RHITestResult::fail("GPU photometry device creation failed"); }
        auto* queue = device->getQueue(render::QueueType::Graphics);
        const auto hdrPath = std::filesystem::absolute(context.outputDirectory / "constant-photometric.hdr");
        std::filesystem::create_directories(context.outputDirectory);
        std::vector<float> pixels(64 * 32 * 3, 2.0f);
        if (!stbi_write_hdr(hdrPath.string().c_str(), 64, 32, 3, pixels.data())) {
            return RHITestResult::fail("cannot create constant HDR fixture");
        }
        render::RenderWorld world;
        world.setEnvironment({.enabled = true, .path = hdrPath});
        scene::LightingSettings lighting;
        lighting.exposureEV100 = 2.0f;
        for (const char* type : {"point", "spot"}) {
            scene::PunctualLight light;
            light.properties.type = type;
            light.properties.intensity = 100.0;
            light.position = float3(0.0f);
            light.direction = float3(0.0f, 0.0f, 1.0f);
            lighting.lights.push_back(light);
        }
        const auto iesPath = context.outputDirectory / "asymmetric-profile.ies";
        {
            std::ofstream ies(iesPath);
            ies << "IESNA:LM-63-2002\n[TEST] Metallic asymmetric profile\n[TESTLAB] Metallic\n"
                "[ISSUEDATE] 2026-01-01\n[MANUFAC] Metallic\nTILT=NONE\n"
                "1 -1 2 4 5 1 2 0 0 0\n1 1 10\n"
                "0 30 70 90\n0 90 180 270 360\n"
                "100 80 40 0\n100 20 0 0\n100 60 20 0\n100 10 5 0\n100 80 40 0\n";
            if (!ies) { return RHITestResult::fail("cannot write IES fixture"); }
        }
        std::string iesError;
        const auto profile = scene::loadIESProfile(iesPath, iesError);
        if (!profile) { return RHITestResult::fail(iesError); }
        constexpr double pi = 3.14159265358979323846;
        for (const char* type : {"point", "spot"}) {
            scene::PunctualLight light;
            light.properties.type = type;
            light.properties.intensity = 100.0;
            light.properties.innerConeAngle = 35.0 * pi / 180.0;
            light.properties.outerConeAngle = 45.0 * pi / 180.0;
            light.position = float3(0.0f);
            light.direction = float3(0.0f, 0.0f, 1.0f);
            light.iesProfile = profile;
            light.useIESIntensity = light.properties.type == "spot";
            lighting.lights.push_back(std::move(light));
        }
        environment::WorldEnvironment celestial;
        celestial.sun.enabled = true;
        celestial.sun.illuminance = 100.0f;
        celestial.sun.direction = float3(0.0f, 0.0f, 1.0f);
        world.setWorldEnvironment(celestial);
        if (!world.setLighting(lighting)) { return RHITestResult::fail("invalid fixture lighting"); }
        render::registerRenderGraphPassType("PhotometricProbePass", "GPU photometry test",
            [] { return std::make_unique<PhotometricProbePass>(); });
        render::RenderGraph graph;
        graph.addNode("PhotometricProbePass", "Probe");
        graph.markOutput("Probe.data");
        render::RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        std::string log;
        auto result = executor.compile(*device, graph, 1, 1, log);
        if (!result) { return RHITestResult::fail(log); }
        std::array<float, kPhotometricProbeRecords * 4> reference{};
        for (int iteration = 0; iteration < 4; ++iteration) {
            if (iteration == 1) {
                lighting.lights[0].properties.intensityUnit = scene::LightUnit::Lumens;
                lighting.lights[0].properties.intensity = 400.0 * 3.14159265358979323846;
                lighting.lights[1].properties.intensityUnit = scene::LightUnit::EV100;
                lighting.lights[1].properties.intensity = std::log2(100.0);
                world.setLighting(lighting);
            } else if (iteration == 2) {
                lighting.lights[0].properties.intensity *= 2.0;
                lighting.lights[2].iesRollDegrees = 90.0f;
                world.setLighting(lighting);
            } else if (iteration == 3) {
                lighting.lights[2].iesProfile.reset();
                world.setLighting(lighting);
            }
            bool ready = false;
            for (int attempt = 0; attempt < 200; ++attempt) {
                result = executor.execute({.graphicsQueue = queue});
                if (!result) { return RHITestResult::fail(std::string("probe execution failed: ") + toString(result)); }
                result = executor.waitForSubmittedWork(10'000'000'000ull);
                if (!result) { return RHITestResult::fail("probe wait failed"); }
                const auto& snapshot = executor.subsystemHost()->get<render::EnvironmentLightingSubsystem>()->snapshot();
                ready = snapshot.mapAvailable && snapshot.status == render::EnvironmentLightingStatus::Ready;
                if (ready) { break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            if (!ready) {
                return RHITestResult::fail("constant HDR did not finish GPU publication: " +
                    executor.subsystemHost()->get<render::EnvironmentLightingSubsystem>()->snapshot().error);
            }
            auto* buffer = executor.outputResource("Probe.data")->buffer;
            buffer->invalidate();
            void* mapped = buffer->map();
            if (mapped == nullptr) { return RHITestResult::fail("probe readback failed"); }
            std::array<float, kPhotometricProbeRecords * 4> values;
            std::memcpy(values.data(), mapped, sizeof(values));
            buffer->unmap();
            if (iteration == 0) {
                reference = values;
                const std::array<float, 6> expected{100, 25, 100, 100, 100, 0};
                for (size_t i = 0; i < expected.size(); ++i) {
                    if (std::abs(values[4 * i] - expected[i]) > 0.001f) {
                        return RHITestResult::fail("GPU inverse-square/celestial/spot mismatch at " + std::to_string(i));
                    }
                }
                if (values[3] != 0.25f) { return RHITestResult::fail("GPU exposure metadata mismatch"); }
                for (size_t i = 6; i < 12; ++i) {
                    for (size_t c = 0; c < 3; ++c) {
                        if (std::abs(values[i * 4 + c] - 6.2831853f) > 0.012f) {
                            return RHITestResult::fail("GPU irradiance SH must evaluate to pi * radiance in every direction");
                        }
                    }
                }
            } else if (iteration == 1) {
                for (size_t i = 0; i < values.size(); ++i) {
                    if (std::abs(values[i] - reference[i]) > 0.001f) {
                        return RHITestResult::fail("unit conversion changed GPU lighting");
                    }
                }
            } else if (std::abs(values[0] - 200.0f) > 0.001f) {
                return RHITestResult::fail("light edit did not update GPU snapshot");
            }
            const std::array expectedIES = iteration < 2 ? std::array{80.0f, 20.0f, 35.0f, 0.0f, 45.0f, 160.0f, 0.0f}
                : iteration == 2 ? std::array{20.0f, 60.0f, 25.0f, 0.0f, 50.0f, 160.0f, 0.0f}
                : std::array{100.0f, 100.0f, 100.0f, 100.0f, 100.0f, 160.0f, 0.0f};
            for (size_t i = 0; i < expectedIES.size(); ++i) {
                const float actual = values[(12 + i) * 4];
                if (!std::isfinite(actual) || std::abs(actual - expectedIES[i]) > 0.002f) {
                    return RHITestResult::fail("GPU IES mismatch at iteration " + std::to_string(iteration) +
                        ", probe " + std::to_string(i) + ", actual=" + std::to_string(actual));
                }
            }
        }
        // A constant environment cannot detect coefficient order/sign mistakes.
        // Project a positive analytic l<=2 field and compare its irradiance in
        // all six axis directions after the actual lat-long GPU precompute.
        for (uint32_t y = 0; y < 32; ++y) {
            for (uint32_t x = 0; x < 64; ++x) {
                const double theta = (y + 0.5) * pi / 32.0;
                const double phi = ((x + 0.5) / 64.0 - 0.5) * 2.0 * pi;
                const double dx = std::cos(phi) * std::sin(theta);
                const double dy = std::cos(theta);
                const double dz = std::sin(phi) * std::sin(theta);
                const size_t offset = (y * 64 + x) * 3;
                pixels[offset] = static_cast<float>(2.0 + 0.7 * dx);
                pixels[offset + 1] = static_cast<float>(1.0 + 0.4 * dy);
                pixels[offset + 2] = static_cast<float>(0.5 + 0.25 * (3.0 * dz * dz - 1.0));
            }
        }
        const auto directionalPath = std::filesystem::absolute(context.outputDirectory / "directional-photometric.hdr");
        if (!stbi_write_hdr(directionalPath.string().c_str(), 64, 32, 3, pixels.data())) {
            return RHITestResult::fail("cannot create directional HDR fixture");
        }
        world.setEnvironment({.enabled = true, .path = directionalPath});
        bool directionalReady = false;
        for (int attempt = 0; attempt < 200; ++attempt) {
            result = executor.execute({.graphicsQueue = queue});
            if (!result || !executor.waitForSubmittedWork(5'000'000'000ull)) {
                return RHITestResult::fail("directional SH probe execution failed");
            }
            const auto& snapshot = executor.subsystemHost()->get<render::EnvironmentLightingSubsystem>()->snapshot();
            directionalReady = snapshot.mapAvailable && snapshot.status == render::EnvironmentLightingStatus::Ready &&
                snapshot.settings.path == directionalPath;
            if (directionalReady) { break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!directionalReady) { return RHITestResult::fail("directional HDR did not finish GPU publication"); }
        auto* directionalBuffer = executor.outputResource("Probe.data")->buffer;
        directionalBuffer->invalidate();
        void* directionalMapped = directionalBuffer->map();
        if (directionalMapped == nullptr) { return RHITestResult::fail("directional SH readback failed"); }
        std::array<float, kPhotometricProbeRecords * 4> directionalValues;
        std::memcpy(directionalValues.data(), directionalMapped, sizeof(directionalValues));
        directionalBuffer->unmap();
        const std::array<std::array<double, 3>, 6> normals{{{1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1}}};
        for (size_t i = 0; i < normals.size(); ++i) {
            const auto& n = normals[i];
            const std::array expected{2.0 * pi + 0.7 * (2.0 * pi / 3.0) * n[0],
                pi + 0.4 * (2.0 * pi / 3.0) * n[1],
                0.5 * pi + 0.25 * (pi / 4.0) * (3.0 * n[2] * n[2] - 1.0)};
            const auto workingExpected = render::color::fromLinearRec709({
                static_cast<float>(expected[0]), static_cast<float>(expected[1]), static_cast<float>(expected[2])});
            for (size_t c = 0; c < 3; ++c) {
                // Includes RGBE fixture quantization and 64x32 texel quadrature.
                if (!std::isfinite(directionalValues[(6 + i) * 4 + c]) ||
                    std::abs(directionalValues[(6 + i) * 4 + c] - workingExpected[c]) > 0.04) {
                    return RHITestResult::fail("directional irradiance SH basis or cosine normalization changed: actual=" +
                        std::to_string(directionalValues[(6 + i) * 4 + c]) + ", expected=" + std::to_string(workingExpected[c]));
                }
            }
        }
        return RHITestResult::pass("GPU: light units, spot cutoff, asymmetric IES interpolation, file intensity, live profile rotation and removal, exposure and irradiance SH");
    }
};

// Both graph instances start with the coarse roots, even when no pages
// are pending on frame zero. Ask for the finest cut on this small fixture
// and wait with the sun off. Every edit below is checked on its first frame.
RHITestResult preparePhotometricScene(render::RenderGraphPreviewRenderer& preview,
    render::RenderGraph& graph, bool legacy, std::ostream& trace)
{
    render::RenderGraphProperties properties = {{"path", "Asset/meet_mat.glb"},
        {"camera", {{"eye", {0.0, 0.25, 3.0}}, {"center", {0.0, 0.15, 0.0}}}},
        {"lodPixelError", 0.05f}, {"lodBias", -4.0f}, {"rtLodHysteresis", 0.0f}, {"rtOffscreenErrorScale", 1.0f}};
    if (legacy) { properties["outputLinear"] = true; }
    if (!graph.addNode("SceneRealtimeLightingPass", "Lighting", properties) ||
        !graph.addNode("AutoExposurePass", "Exposure") ||
        !graph.addNode("FinalBlitPass", "Display") ||
        !graph.addEdge("Lighting.color", "Exposure.source") ||
        !graph.addEdge("Exposure.color", "Display.source") ||
        !graph.markOutput("Display.color")) {
        return RHITestResult::fail("Could not construct photometric lighting graph");
    }
    for (uint32_t frame = 0; frame < 64; ++frame) {
        if (!preview.render(graph, 64, 64)) { return RHITestResult::fail(preview.lastLog()); }
        const auto& stats = preview.executionStats();
        for (const auto& stream : stats.streaming) {
            if (stream.passName != "Lighting") { continue; }
            trace << (legacy ? "legacy" : "default") << " execution=" << stats.executionId <<
                " resident=" << stream.residentPages << "/" << stream.totalPages <<
                " pending=" << stream.pendingPages << " clas=" << stream.clasResidentPages <<
                " pendingTextureBytes=" << stream.texturePendingBytes << '\n';
            if (stream.totalPages && stream.residentPages == stream.totalPages && !stream.pendingPages &&
                !stream.texturePendingBytes && (!stream.clasEnabled || stream.clasResidentPages == stream.totalPages)) {
                return RHITestResult::pass();
            }
        }
    }
    return RHITestResult::fail("Photometric fixture did not reach full residency within 64 frames");
}

class RealtimeLightingRenderTest final : public RHITest {
public:
    RealtimeLightingRenderTest() { type = RHITestType::Rendering; name = "photometric_realtime_render"; }
    RHITestResult run(RHITestContext& context) override
    {
        render::RenderGraphPreviewRenderer preview;
        auto result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, true);
        if (render::hasError(result, render::Error::Unsupported)) { return RHITestResult::skip("requires ray query"); }
        if (!result) { return RHITestResult::fail("preview initialization failed"); }
        preview.setEnvironment({.enabled = false});
        std::ofstream trace(context.outputDirectory / "physical-realtime-residency.txt");
        if (!trace) { return RHITestResult::fail("Cannot open photometric residency report"); }
        scene::LightingSettings settings;
        settings.autoExposure.enabled = false;
        settings.exposureEV100 = 0;
        environment::WorldEnvironment celestial;
        celestial.sun.enabled = false;
        celestial.sun.illuminance = 1000;
        celestial.sun.direction = float3(0.0f, -0.2f, -1.0f);
        if (!preview.setWorldEnvironment(celestial) || !preview.setLighting(settings)) {
            return RHITestResult::fail("Could not initialize the unlit reference");
        }

        render::RenderGraph graph;
        auto prepared = preparePhotometricScene(preview, graph, false, trace);
        if (!prepared.passed) { return prepared; }
        const auto dark = preview.pixels();
        celestial.sun.enabled = true;
        settings.exposureEV100 = 8;
        if (!preview.setWorldEnvironment(celestial) || !preview.setLighting(settings)) {
            return RHITestResult::fail("Could not enable the 1000 lux sun");
        }
        result = preview.render(graph, 64, 64);
        if (!result) { return RHITestResult::fail(preview.lastLog()); }
        const auto lit = preview.pixels();
        if (lit == dark) { return RHITestResult::fail("Sun did not affect real-time material shading"); }
        const auto equivalent = static_cast<float>(scene::lightIntensitySI(
            "directional", scene::LightUnit::EV100, std::log2(400.0)));
        if (equivalent != celestial.sun.illuminance) {
            return RHITestResult::fail("Equivalent EV100 did not convert to 1000 lux");
        }
        celestial.sun.illuminance = equivalent;
        // An identical world override is a no-op. Reapply the lighting to
        // exercise the render path, as for any other photometric edit.
        if (preview.setWorldEnvironment(celestial) || !preview.setLighting(settings)) {
            return RHITestResult::fail("Equivalent EV100 changed the sun or lighting was rejected");
        }
        result = preview.render(graph, 64, 64);
        if (!result || preview.pixels() != lit) {
            return RHITestResult::fail("equivalent lux/EV units changed real-time shading");
        }
        celestial.sun.enabled = false;
        settings.exposureEV100 = 0;
        if (!preview.setWorldEnvironment(celestial) || !preview.setLighting(settings)) {
            return RHITestResult::fail("Could not remove the sun");
        }
        result = preview.render(graph, 64, 64);
        if (!result || preview.pixels() != dark) { return RHITestResult::fail("deleted light persisted in GPU lighting"); }
        std::string message;
        if (!saveRgba8Png(context.outputDirectory / "physical-realtime.png",
                reinterpret_cast<const uint8_t*>(lit.data()), 64, 64, message)) {
            return RHITestResult::fail(message);
        }
        render::RenderGraph hdrGraph;
        prepared = preparePhotometricScene(preview, hdrGraph, true, trace);
        trace.close();
        if (!trace) { return RHITestResult::fail("Cannot write photometric residency report"); }
        if (!prepared.passed) { return prepared; }
        if (preview.pixels() != dark) { return RHITestResult::fail("Legacy graph changed the unlit reference"); }
        celestial.sun.enabled = true;
        settings.exposureEV100 = 8;
        if (!preview.setWorldEnvironment(celestial) || !preview.setLighting(settings)) {
            return RHITestResult::fail("Could not restore the sun in the legacy graph");
        }
        result = preview.render(hdrGraph, 64, 64);
        if (!result || preview.pixels() != lit) {
            return RHITestResult::fail("Legacy outputLinear property changed the fixed linear-HDR chain: " + preview.lastLog());
        }
        settings.autoExposure.enabled = true;
        if (!preview.setLighting(settings)) { return RHITestResult::fail("Could not enable automatic exposure"); }
        result = preview.render(hdrGraph, 64, 64);
        if (!result) { return RHITestResult::fail(preview.lastLog()); }
        const auto automatic = preview.pixels();
        double subjectBrightness = 0.0;
        size_t subjectPixels = 0;
        for (uint32_t pixel : automatic) {
            const uint32_t value = pixel & 255u;
            if (value > 0) { subjectBrightness += value; ++subjectPixels; }
        }
        if (subjectPixels == 0 || subjectBrightness / subjectPixels > 190.0 ||
            subjectBrightness / subjectPixels < 40.0) {
            return RHITestResult::fail("black background dominated metering and lost subject detail");
        }
        celestial.sun.illuminance *= 1024;
        if (!preview.setWorldEnvironment(celestial) || !preview.setLighting(settings) ||
            !hdrGraph.setNodeRuntimeProperty(hdrGraph.findNode("Exposure")->id, "resetSerial", 1)) {
            return RHITestResult::fail("Could not reset exposure after the ten-stop increase");
        }
        result = preview.render(hdrGraph, 64, 64);
        if (!result) { return RHITestResult::fail(preview.lastLog()); }
        double error = 0.0;
        for (size_t i = 0; i < automatic.size(); ++i) {
            for (uint32_t shift : {0u, 8u, 16u}) {
                error += std::abs(int((automatic[i] >> shift) & 255u) -
                    int((preview.pixels()[i] >> shift) & 255u));
            }
        }
        if (error / (automatic.size() * 3) > 8.0) {
            return RHITestResult::fail("automatic exposure did not compensate a 10-stop physical light increase");
        }
        if (!saveRgba8Png(context.outputDirectory / "auto-exposure-realtime.png",
                reinterpret_cast<const uint8_t*>(preview.pixels().data()), 64, 64, message)) {
            return RHITestResult::fail(message);
        }
        return RHITestResult::pass("physical lighting and HDR/manual equivalence; automatic 10-stop compensation");
    }
};

class RectLightRenderTest final : public RHITest {
public:
    RectLightRenderTest() { type = RHITestType::Rendering; name = "rect_light_ltc_realtime_render"; }
    RHITestResult run(RHITestContext& context) override
    {
        const auto root = std::filesystem::absolute(context.outputDirectory / "rect-light-ltc");
        std::filesystem::create_directories(root);
        const auto path = root / "Receivers.gltf";
        const std::array<float, 36> vertices{
            -2,-2,0, 0,-2,0, 0,2,0, -2,-2,0, 0,2,0, -2,2,0,
             0,-2,0, 2,-2,0, 2,2,0,  0,-2,0, 2,2,0,  0,2,0};
        {
            std::ofstream buffer(root / "Receivers.bin", std::ios::binary);
            buffer.write(reinterpret_cast<const char*>(vertices.data()), sizeof(vertices));
            std::ofstream gltf(path);
            gltf << R"({
                "asset":{"version":"2.0"},
                "buffers":[{"uri":"Receivers.bin","byteLength":144}],
                "bufferViews":[{"buffer":0,"byteLength":144,"target":34962}],
                "accessors":[
                    {"bufferView":0,"componentType":5126,"count":6,"type":"VEC3","min":[-2,-2,0],"max":[0,2,0]},
                    {"bufferView":0,"byteOffset":72,"componentType":5126,"count":6,"type":"VEC3","min":[0,-2,0],"max":[2,2,0]}],
                "materials":[
                    {"pbrMetallicRoughness":{"baseColorFactor":[0.7,0.7,0.7,1],"metallicFactor":0,"roughnessFactor":0.7}},
                    {"pbrMetallicRoughness":{"baseColorFactor":[0.8,0.8,0.8,1],"metallicFactor":1,"roughnessFactor":0.15}}],
                "meshes":[{"primitives":[
                    {"attributes":{"POSITION":0},"material":0},{"attributes":{"POSITION":1},"material":1}]}],
                "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0
            })";
            if (!buffer || !gltf) { return RHITestResult::fail("Rect Light fixture write failed"); }
        }
        scene::SceneDocument document;
        if (!document.load(path)) { return RHITestResult::fail(document.lastLoadResult().error); }
        render::RenderGraphPreviewRenderer preview;
        const auto supported = metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false);
        if (render::hasError(supported, render::Error::Unsupported)) { return RHITestResult::skip("requires ray query"); }
        if (!supported) { return RHITestResult::fail("Rect Light preview initialization failed"); }
        preview.bindRuntimeScene(&document);
        preview.setEnvironment({.enabled = false});
        preview.setRawReadbackEnabled(true);
        render::RenderGraph graph;
        const nlohmann::json properties{{"path", path.string()}, {"outputLinear", true}, {"bsdf", "openpbr"},
            {"camera", {{"eye", {0, 0, 4}}, {"center", {0, 0, 0}}, {"fovDegrees", 45}}}};
        graph.addNode("SceneRealtimeLightingPass", "RayQuery", properties);
        graph.addNode("VisibilityBufferPass", "VBuffer", properties);
        graph.addNode("VisibilityBufferDeferredPass", "Deferred", properties);
        graph.addEdge("VBuffer.visibility", "Deferred.visibility");
        graph.addEdge("VBuffer.depth", "Deferred.depth");
        graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo");
        graph.addEdge("VBuffer.domain", "Deferred.domain");
        graph.markOutput("RayQuery.color");
        graph.markOutput("Deferred.color");

        constexpr uint32_t kSize = 129;
        scene::LightingSettings settings;
        auto& light = settings.rectLights.emplace_back();
        light.position = float3(0, 0, 2);
        light.direction = float3(0, 0, -1);
        light.luminance = 2.0f;
        light.width = 2.0f;
        light.height = 0.6f;
        auto& point = settings.lights.emplace_back();
        point.position = float3(-0.5f, 0.0f, 1.5f);
        point.properties.intensity = 0.2;
        point.properties.range = 6.0;
        for (const char* output : {"RayQuery.color", "Deferred.color"}) {
            light.enabled = true;
            light.width = 2.0f;
            light.direction = float3(0, 0, -1);
            light.range = 0.0f;
            point.enabled = false;
            if (!preview.setLighting(settings)) { return RHITestResult::fail("Rect Light settings rejected"); }
            const auto capture = [&]() {
                return preview.render(graph, kSize, kSize, output) &&
                    preview.readbackFormat() == render::Format::RGBA32Sfloat &&
                    preview.readbackBytes().size() == kSize * kSize * 4 * sizeof(float);
            };
            if (!capture()) { return RHITestResult::fail(preview.lastLog()); }
            const auto lit = preview.readbackBytes();
            std::vector<float> pixels(lit.size() / sizeof(float));
            std::memcpy(pixels.data(), lit.data(), lit.size());
            const auto red = [&](uint32_t x, uint32_t y) { return pixels[(y * kSize + x) * 4]; };
            if (!std::all_of(pixels.begin(), pixels.end(), [](float value) { return std::isfinite(value); }) ||
                red(42, 64) < 0.03f || red(75, 64) < 0.3f || red(75, 32) >= red(75, 64) * 0.5f) {
                return RHITestResult::fail(std::string(output) + " missing Lambert/GGX light or horizontal highlight");
            }
            std::string log;
            if (!saveRgba8Png(root / (std::string(output) + ".png"),
                reinterpret_cast<const uint8_t*>(preview.pixels().data()), kSize, kSize, log)) {
                return RHITestResult::fail(log);
            }
            point.enabled = true;
            if (!preview.setLighting(settings) || !capture() || lit == preview.readbackBytes()) {
                return RHITestResult::fail(std::string(output) + " missing point contribution with Rect Light active");
            }
            const auto mixed = preview.readbackBytes();
            light.width = 0.2f;
            if (!preview.setLighting(settings) || !capture() || mixed == preview.readbackBytes()) {
                return RHITestResult::fail(std::string(output) + " width edit did not reach shading " + preview.lastLog());
            }
            light.direction = float3(0, 0, 1);
            if (!preview.setLighting(settings) || !capture()) { return RHITestResult::fail(preview.lastLog()); }
            const auto back = preview.readbackBytes();
            light.direction = float3(0, 0, -1);
            light.range = 1.0f;
            if (!preview.setLighting(settings) || !capture() || back != preview.readbackBytes()) {
                return RHITestResult::fail(std::string(output) + " Rect Light extends beyond its range");
            }
            light.enabled = false;
            if (!preview.setLighting(settings) || !capture() || back != preview.readbackBytes() || back == mixed) {
                return RHITestResult::fail(std::string(output) + " back side and disabled light disagree");
            }
        }
        return RHITestResult::pass("LTC and punctual grid lighting with live Rect Light edits in ray-query and raster deferred shading");
    }
};

METALLIC_REGISTER_RHI_TEST(PhotometricGPUTest);
METALLIC_REGISTER_RHI_TEST(RealtimeLightingRenderTest);
METALLIC_REGISTER_RHI_TEST(RectLightRenderTest);
} // namespace
} // namespace metallic::tests
