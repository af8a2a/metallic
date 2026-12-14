#include "TestResourceParameters.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "TestComputeProgram.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"
#include "stb/stb_image_write.h"
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <thread>

namespace metallic::tests {
namespace {
namespace environment_prefilter_tests {
constexpr uint32_t kWidth = 256, kHeight = 128, kLayers = 8;
constexpr uint32_t kTexels = kWidth * kHeight * kLayers;
constexpr uint32_t kSamplingCasesPerLayer = 256;
constexpr uint32_t kSamplingCases = kSamplingCasesPerLayer * kLayers;

class EnvironmentPrefilterFieldProbe final : public render::ComputePass {
public:
    std::span<const render::RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array ids{render::EnvironmentLightingSubsystem::kSubsystemId};
        return ids;
    }
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferOutput("field").buffer((kTexels + 2ull) * 16, 16).storageReadWrite();
        return reflection;
    }
    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        render::ShaderCompileResult shader;
        auto result = render::compileSlangShaderToSpirv({.moduleName = "EnvironmentPrefilterFieldProbe",
            .entryPointName = "environmentPrefilterFieldProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, shader.diagnostics).transform([&](auto value) { shader = std::move(value); });
        if (!result) { log = shader.diagnostics; return result; }
        const render::ComputeResourceBindingDesc bindings[] = {{.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::EnvironmentPrefilterFieldProbeResources, output)}, {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::EnvironmentPrefilterFieldProbeResources, coefficients)},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::EnvironmentPrefilterFieldProbeResources, environment), .kind = render::ComputeResourceBindingKind::SampledImage}};
        return program_.initialize(*context.device, {
            .spirv = shader.spirv,
            .bindings = {bindings, 3},
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(metallic::tests::EnvironmentPrefilterFieldProbeResources),
        }, log);
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const auto& environment = context.subsystem<render::EnvironmentLightingSubsystem>()->snapshot();
        auto* source = environment.radianceView;
        const render::ComputeDispatchBinding bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::EnvironmentPrefilterFieldProbeResources, output), .buffer = context.outputBuffer("field").buffer()},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::EnvironmentPrefilterFieldProbeResources, coefficients), .buffer = environment.prefilteredSpecularBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(metallic::tests::EnvironmentPrefilterFieldProbeResources, environment), .textureViews = {&source, 1}}};
        return program_.dispatch({
            .commandBuffer = &context.commandBuffer(),
            .bindings = {bindings, 3},
            .groupCountX = (kTexels + 2 + 63) / 64,
        });
    }
private:
    render::ComputeProgram program_;
};

class EnvironmentPrefilterSamplingProbe final : public render::ComputePass {
public:
    std::span<const render::RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array ids{render::EnvironmentLightingSubsystem::kSubsystemId};
        return ids;
    }
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferOutput("samples").buffer((kTexels + uint64_t(kSamplingCases) * 4) * 16, 16).storageReadWrite();
        return reflection;
    }
    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        auto shader = render::compileSlangShaderToSpirv({.moduleName = "EnvironmentPrefilterSamplingProbe",
            .entryPointName = "environmentPrefilterSamplingProbeMain", .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, log);
        if (!shader) { return render::makeError(shader.error()); }
        const render::ComputeResourceBindingDesc bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(EnvironmentPrefilterSamplingProbeResources, output)},
            {.binding = METALLIC_RESOURCE_MEMBER(EnvironmentPrefilterSamplingProbeResources, coefficients)},
            {.binding = METALLIC_RESOURCE_MEMBER(EnvironmentPrefilterSamplingProbeResources, prefilter), .kind = render::ComputeResourceBindingKind::SampledImage},
            {.binding = METALLIC_RESOURCE_MEMBER(EnvironmentPrefilterSamplingProbeResources, sampler), .kind = render::ComputeResourceBindingKind::Sampler}};
        return program_.initialize(*context.device, {.spirv = shader->spirv, .bindings = bindings,
            .requiresRayQuery = false, .resourceParameterSize = sizeof(EnvironmentPrefilterSamplingProbeResources)}, log);
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const auto& environment = context.subsystem<render::EnvironmentLightingSubsystem>()->snapshot();
        // An unavailable filtered publication is an explicit test skip after
        // source loading completes, not an attempt to bind a null descriptor.
        if (environment.prefilteredSpecularView == nullptr || environment.prefilteredSpecularSampler == nullptr) { return {}; }
        auto* view = environment.prefilteredSpecularView;
        const render::ComputeDispatchBinding bindings[] = {
            {.binding = METALLIC_RESOURCE_MEMBER(EnvironmentPrefilterSamplingProbeResources, output), .buffer = context.outputBuffer("samples").buffer()},
            {.binding = METALLIC_RESOURCE_MEMBER(EnvironmentPrefilterSamplingProbeResources, coefficients), .buffer = environment.prefilteredSpecularBuffer},
            {.binding = METALLIC_RESOURCE_MEMBER(EnvironmentPrefilterSamplingProbeResources, prefilter), .textureViews = {&view, 1}},
            {.binding = METALLIC_RESOURCE_MEMBER(EnvironmentPrefilterSamplingProbeResources, sampler), .sampler = environment.prefilteredSpecularSampler}};
        return program_.dispatch({.commandBuffer = &context.commandBuffer(), .bindings = bindings,
            .groupCountX = (kTexels + kSamplingCases + 63) / 64});
    }
private:
    render::ComputeProgram program_;
};

// These two probes use one static HDR each. Wait on the initial CPU
// decode, then read back the first publication of the requested map.
RHITestResult runPrefilterProbe(render::RenderGraphExecutor& executor, render::Device& device,
    render::RenderGraph& graph, const std::filesystem::path& path)
{
    std::string log;
    if (!executor.subsystemHost()->configure<render::EnvironmentLightingSubsystem>(
            {.initialDecodeTimeoutMilliseconds = 10000}, log) || !executor.compile(device, graph, 1, 1, log)) {
        return RHITestResult::fail("Compile prefilter probe for " + path.string() + ": " + log);
    }
    const auto submitted = executor.execute({.graphicsQueue = device.getQueue(render::QueueType::Graphics)});
    if (!submitted) { return RHITestResult::fail("Execute prefilter probe for " + path.string() + ": " + resultToString(submitted)); }
    const auto done = executor.waitForSubmittedWork();
    if (!done) { return RHITestResult::fail("Wait for prefilter probe " + path.string() + ": " + resultToString(done)); }
    const auto& snapshot = executor.subsystemHost()->get<render::EnvironmentLightingSubsystem>()->snapshot();
    if (!snapshot.mapAvailable || snapshot.status != render::EnvironmentLightingStatus::Ready ||
        snapshot.settings.path != path) {
        return RHITestResult::fail("Cannot publish requested prefilter input " + path.string() + ": " + snapshot.error);
    }
    return RHITestResult::pass();
}

class EnvironmentPrefilterTextureSamplingTest final : public RHITest {
public:
    EnvironmentPrefilterTextureSamplingTest() { type = RHITestType::Rendering; name = "environment_prefilter_texture_sampling"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::filesystem::create_directories(context.outputDirectory);
        const auto path = std::filesystem::absolute(context.outputDirectory / "PrefilterSampling.hdr");
        std::vector<float> source(uint64_t(kWidth) * kHeight * 3);
        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                const size_t pixel = (uint64_t(y) * kWidth + x) * 3;
                source[pixel] = 0.5f + float(x) / kWidth * 16.0f;
                source[pixel + 1] = 0.25f + float(y) / kHeight * 8.0f;
                source[pixel + 2] = ((x / 7 + y / 5) & 1u) != 0u ? 32.0f : 0.125f;
            }
        }
        for (const auto xy : {std::array<uint32_t, 2>{0, 0}, {kWidth - 1, kHeight - 1}, {kWidth / 2, kHeight / 2}}) {
            const size_t pixel = (uint64_t(xy[1]) * kWidth + xy[0]) * 3;
            source[pixel] = 32768.0f;
            source[pixel + 1] = 8192.0f;
            source[pixel + 2] = 2048.0f;
        }
        if (!stbi_write_hdr(path.string().c_str(), kWidth, kHeight, 3, source.data())) {
            return RHITestResult::fail("Write prefilter sampling HDR fixture");
        }
        auto created = bench::createTestDevice(context, {.applicationName = "Environment texture sampling regression",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true});
        if (render::hasError(created, render::Error::Unsupported)) { return RHITestResult::skip("Requires native bindless resources"); }
        if (!created) { return RHITestResult::fail("Create prefilter sampling device"); }
        auto device = std::move(*created);
        const uint32_t precisionBits = render::vulkan::nativeDevice(*device).properties->core.limits.subTexelPrecisionBits;
        const double fractionStep = std::ldexp(1.0, -static_cast<int>(precisionBits));
        render::registerRenderGraphPassType("EnvironmentPrefilterSamplingProbe", "Prefilter texture sampling",
            [] { return std::make_unique<EnvironmentPrefilterSamplingProbe>(); });
        render::RenderWorld world;
        world.setEnvironment({.enabled = true, .path = path});
        render::RenderGraph graph;
        if (!graph.addNode("EnvironmentPrefilterSamplingProbe", "Probe") || !graph.markOutput("Probe.samples")) {
            return RHITestResult::fail("Cannot construct prefilter sampling graph");
        }
        render::RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        const auto probe = runPrefilterProbe(executor, *device, graph, path);
        if (!probe.passed) { return probe; }
        const auto& environment = executor.subsystemHost()->get<render::EnvironmentLightingSubsystem>()->snapshot();
        if (environment.prefilteredSpecularView == nullptr || environment.prefilteredSpecularSampler == nullptr) {
            return RHITestResult::skip("Device has no RGBA32F linearly filtered environment publication; buffer path remains active");
        }
        auto* buffer = executor.outputResource("Probe.samples")->buffer;
        buffer->invalidate();
        const auto* values = static_cast<const std::array<float, 4>*>(buffer->map());
        if (values == nullptr) { return RHITestResult::fail("Prefilter sampling readback"); }
        uint32_t rawMismatches = 0, centerMismatches = 0, nonfiniteTexels = 0;
        float maximumRadiance = 0.0f;
        for (uint32_t texel = 0; texel < kTexels; ++texel) {
            rawMismatches += values[texel][0] != 0.0f;
            centerMismatches += values[texel][1] != 0.0f;
            nonfiniteTexels += values[texel][2] != 0.0f;
            maximumRadiance = std::max(maximumRadiance, values[texel][3]);
        }
        struct LayerStatistics {
            double maximumError = 0;
            double squaredError = 0;
            double maximumBoundRatio = 0;
            uint32_t failures = 0;
        };
        std::array<LayerStatistics, kLayers> statistics{};
        double maximumContrast = 0;
        uint32_t samplingFailures = 0;
        std::ofstream report(context.outputDirectory / "PrefilterTextureSampling.txt");
        report << std::setprecision(10) << "subTexelPrecisionBits=" << precisionBits
            << " texels=" << kTexels << " samples=" << kSamplingCases
            << " rawBitMismatches=" << rawMismatches << " centerBitMismatches=" << centerMismatches
            << " nonfiniteTexels=" << nonfiniteTexels << " maximumRadiance=" << maximumRadiance << '\n';
        for (uint32_t sample = 0; sample < kSamplingCases; ++sample) {
            const uint32_t base = kTexels + sample * 4;
            const auto& actual = values[base];
            const auto& expected = values[base + 1];
            const auto& contrast = values[base + 2];
            const auto& coordinates = values[base + 3];
            auto& layer = statistics[sample / kSamplingCasesPerLayer];
            bool valid = true;
            for (uint32_t channel = 0; channel < 3; ++channel) {
                if (!std::isfinite(actual[channel]) || !std::isfinite(expected[channel]) ||
                    !std::isfinite(contrast[channel]) || contrast[channel] < 0.0f) {
                    valid = false;
                    continue;
                }
                const double error = std::abs(double(actual[channel]) - expected[channel]);
                // Each bilinear axis can quantize by at most one advertised
                // fractional step. Its derivative is bounded by the local
                // four-tap range; add FP32 arithmetic error independently.
                const double rounding = 16.0 * std::numeric_limits<float>::epsilon() *
                    (std::max(std::abs(double(actual[channel])), std::abs(double(expected[channel]))) + contrast[channel] + 1.0);
                const double bound = 2.0 * fractionStep * contrast[channel] + rounding;
                valid &= error <= bound;
                maximumContrast = std::max(maximumContrast, double(contrast[channel]));
                layer.maximumError = std::max(layer.maximumError, error);
                layer.squaredError += error * error;
                layer.maximumBoundRatio = std::max(layer.maximumBoundRatio, error / bound);
            }
            if (!valid) {
                ++layer.failures;
                if (samplingFailures++ < 12) {
                    report << "failure sample=" << sample << " uv=" << coordinates[0] << ',' << coordinates[1]
                        << " layer=" << coordinates[2] << " actual=" << actual[0] << ',' << actual[1] << ',' << actual[2]
                        << " expected=" << expected[0] << ',' << expected[1] << ',' << expected[2]
                        << " contrast=" << contrast[0] << ',' << contrast[1] << ',' << contrast[2] << '\n';
                }
            }
        }
        buffer->unmap();
        for (uint32_t index = 0; index < kLayers; ++index) {
            const auto& layer = statistics[index];
            const double rmse = std::sqrt(layer.squaredError / (kSamplingCasesPerLayer * 3));
            report << "layer=" << index << " maxAbs=" << layer.maximumError << " rgbRmse=" << rmse
                << " maxBoundRatio=" << layer.maximumBoundRatio << " failures=" << layer.failures << '\n';
            spdlog::info("[Prefilter sampling] layer={} maxAbs={} rgbRmse={} maxBoundRatio={} failures={}",
                index, layer.maximumError, rmse, layer.maximumBoundRatio, layer.failures);
        }
        report << "maximumContrast=" << maximumContrast << " samplingFailures=" << samplingFailures << '\n';
        report.close();
        if (!report) { return RHITestResult::fail("Write prefilter sampling summary"); }
        if (rawMismatches != 0 || centerMismatches != 0 || nonfiniteTexels != 0) {
            return RHITestResult::fail("Filtered environment must preserve every FP32 texel and texel-center sample exactly");
        }
        if (maximumRadiance <= 64.0f || maximumContrast <= 1.0) {
            return RHITestResult::fail("Prefilter sampling fixture must exercise nonconstant HDR data");
        }
        if (samplingFailures != 0) { return RHITestResult::fail("Environment hardware filtering exceeds device subtexel precision bound"); }
        return RHITestResult::pass("RGBA32F storage and texel centers are bit-exact; all eight layers, seam, poles and HDR subtexel samples match buffer reference within device filtering precision");
    }
};

class EnvironmentPrefilterImpulseTest final : public RHITest {
public:
    EnvironmentPrefilterImpulseTest() { type = RHITestType::Rendering; name = "environment_prefilter_hdr_impulse"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::filesystem::create_directories(context.outputDirectory);
        bench::TestDevice device;
        auto result = bench::createTestDevice(context, {.applicationName = "HDR prefilter regression",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (render::hasError(result, render::Error::Unsupported)) { return RHITestResult::skip("Requires native bindless resources"); }
        if (!result) { return RHITestResult::fail("Create prefilter device"); }
        render::registerRenderGraphPassType("EnvironmentPrefilterFieldProbe", "HDR prefilter field",
            [] { return std::make_unique<EnvironmentPrefilterFieldProbe>(); });
        std::string failure;
        for (uint32_t fixture = 0; fixture < 3; ++fixture) {
            const uint32_t width = fixture == 1 ? 35u : 1024u, height = fixture == 1 ? 17u : 512u;
            const uint32_t brightX = fixture == 1 ? 0u : width / 2, brightY = fixture == 1 ? 0u : height / 2;
            constexpr float bright = 32768.0f;
            auto path = std::filesystem::absolute(context.outputDirectory / (fixture == 0 ? "Needle.hdr" : "Pole.hdr"));
            if (fixture < 2) {
                std::vector<float> pixels(uint64_t(width) * height * 3, 1.0f);
                for (uint32_t channel = 0; channel < 3; ++channel) { pixels[(brightY * width + brightX) * 3 + channel] = bright; }
                if (!stbi_write_hdr(path.string().c_str(), width, height, 3, pixels.data())) { return RHITestResult::fail("Write HDR fixture"); }
            } else { path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/ABeautifulGame/environment.hdr"; }
            render::RenderWorld world;
            world.setEnvironment({.enabled = true, .path = path});
            render::RenderGraph graph;
            if (!graph.addNode("EnvironmentPrefilterFieldProbe", "Probe") || !graph.markOutput("Probe.field")) {
                return RHITestResult::fail("Cannot construct prefilter field graph");
            }
            render::RenderGraphExecutor executor;
            executor.bindRenderWorld(&world);
            const auto probe = runPrefilterProbe(executor, *device, graph, path);
            if (!probe.passed) { return probe; }
            auto* buffer = executor.outputResource("Probe.field")->buffer;
            buffer->invalidate();
            const auto* pixels = static_cast<const std::array<float, 4>*>(buffer->map());
            if (pixels == nullptr) { return RHITestResult::fail("Prefilter readback"); }
            const char* name = fixture == 0 ? "Needle" : fixture == 1 ? "Pole" : "Forest";
            std::ofstream output(context.outputDirectory / (std::string(name) + ".f32"), std::ios::binary);
            output.write(reinterpret_cast<const char*>(pixels), (kTexels + 2ull) * 16);
            output.close();
            if (!output) {
                buffer->unmap();
                return RHITestResult::fail("Write " + std::string(name) + ".f32");
            }
            for (uint32_t texel = 0; texel < kTexels; ++texel) {
                for (uint32_t channel = 0; channel < 3; ++channel) {
                    if (!std::isfinite(pixels[texel][channel]) || pixels[texel][channel] < 0.0f) {
                        failure = "Prefilter must produce finite nonnegative radiance";
                    }
                }
            }
            if (fixture < 2) {
                constexpr double pi = std::numbers::pi;
                const double solidAngle = (2.0 * pi / width) *
                    (std::cos(double(brightY) * pi / height) - std::cos(double(brightY + 1) * pi / height));
                const double power = (bright - 1.0) * solidAngle;
                const double mean = 1.0 + power / (4.0 * pi);
                spdlog::info("[Prefilter] {} source mean={} expected={} mipLevels={}", name, pixels[kTexels][0], mean, pixels[kTexels][3]);
                if (std::abs(pixels[kTexels][0] - mean) > mean * 0.002) { failure = "Source mip chain must preserve spherical radiance energy"; }
                // The mirror/background source must retain the original HDR peak.
                if (pixels[kTexels + 1][fixture] != bright) { failure = "Base HDR radiance must remain unchanged"; }
                if (fixture == 0) {
                    for (uint32_t layer = 3; layer < kLayers; ++layer) {
                        const double roughness = double(layer) / (kLayers - 1);
                        const double a2 = std::pow(roughness, 4);
                        double weight = 0.0;
                        for (uint32_t sample = 0; sample < 16384; ++sample) {
                            const double nl = (sample + 0.5) / 16384.0;
                            const double denominator = (nl + 1.0) * 0.5 * (a2 - 1.0) + 1.0;
                            weight += 0.5 * a2 / (denominator * denominator) * nl / 16384.0;
                        }
                        // Upper bound of the normalized GGX kernel convolved with one texel.
                        const double expectedPeak = 1.0 + power / (4.0 * pi * a2 * weight);
                        float maximum = 0;
                        for (uint32_t pixel = 0; pixel < kWidth * kHeight; ++pixel) {
                            maximum = std::max(maximum, pixels[layer * kWidth * kHeight + pixel][0]);
                        }
                        spdlog::info("[Prefilter] {} roughness={} peak={} analyticBound={}", name, roughness, maximum, expectedPeak);
                        // Allow finite-sample error on the emitter's contribution,
                        // excluding the unit background from the relative tolerance.
                        if (maximum > 1.0 + (expectedPeak - 1.0) * 1.2 + 0.01) {
                            failure = "HDR impulse creates spurious GGX reflection peaks";
                        }
                    }
                }
            }
            buffer->unmap();
        }
        return failure.empty() ? RHITestResult::pass("HDR impulse peak bound, NPOT polar mip energy and forest field readback")
            : RHITestResult::fail(failure);
    }
};

class EnvironmentLDRColorSpaceTest final : public RHITest {
public:
    EnvironmentLDRColorSpaceTest() { type = RHITestType::Rendering; name = "environment_ldr_source_color_space"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::filesystem::create_directories(context.outputDirectory);
        const auto path = std::filesystem::absolute(context.outputDirectory / "TaggedEnvironment.png");
        constexpr std::array<uint8_t, 3> encoded{128, 64, 192};
        std::vector<uint8_t> image(16 * 8 * 3);
        for (size_t index = 0; index < image.size(); index += 3) {
            std::copy(encoded.begin(), encoded.end(), image.begin() + index);
        }
        if (!stbi_write_png(path.string().c_str(), 16, 8, 3, image.data(), 16 * 3)) {
            return RHITestResult::fail("Write LDR environment fixture");
        }
        bench::TestDevice device;
        auto result = bench::createTestDevice(context, {.applicationName = "LDR environment color regression",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true}).transform([&](auto value) { device = std::move(value); });
        if (render::hasError(result, render::Error::Unsupported)) { return RHITestResult::skip("Requires native bindless resources"); }
        if (!result) { return RHITestResult::fail("Create environment color device"); }
        render::registerRenderGraphPassType("EnvironmentPrefilterFieldProbe", "HDR prefilter field",
            [] { return std::make_unique<EnvironmentPrefilterFieldProbe>(); });
        render::RenderWorld world;
        render::RenderGraph graph;
        graph.addNode("EnvironmentPrefilterFieldProbe", "Probe");
        graph.markOutput("Probe.field");
        render::RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        std::string log;
        if (!executor.compile(*device, graph, 1, 1, log)) { return RHITestResult::fail(log); }
        uint64_t previousRevision = 0;
        for (uint32_t fixture = 0; fixture < 4; ++fixture) {
            scene::EnvironmentSettings settings{.enabled = true, .path = path};
            if (fixture == 1) { settings.sourceColorSpaceExplicit = true; }
            if (fixture == 2) { settings.sourceColorSpace = render::ksRGB; }
            if (fixture == 3) { settings.sourceColorSpace = render::kACEScg; }
            world.setEnvironment(settings);
            bool ready = false;
            for (uint32_t frame = 0; frame < 200 && !ready; ++frame) {
                if (!executor.execute({.graphicsQueue = device->getQueue(render::QueueType::Graphics)}) ||
                    !executor.waitForSubmittedWork()) { return RHITestResult::fail("Environment color dispatch"); }
                const auto& snapshot = executor.subsystemHost()->get<render::EnvironmentLightingSubsystem>()->snapshot();
                ready = snapshot.mapAvailable && snapshot.status == render::EnvironmentLightingStatus::Ready &&
                    snapshot.resourceRevision > previousRevision;
                if (ready) { previousRevision = snapshot.resourceRevision; }
                else { std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
            }
            if (!ready) { return RHITestResult::fail("Changing the LDR source tag did not publish a new environment"); }
            render::color::RGB source{encoded[0] / 255.0f, encoded[1] / 255.0f, encoded[2] / 255.0f};
            if (fixture == 0) {
                for (float& component : source) { component = std::pow(component, 2.2f); }
            }
            const auto expected = render::color::fromSource(source, settings.sourceColorSpace);
            auto* buffer = executor.outputResource("Probe.field")->buffer;
            buffer->invalidate();
            const auto* pixels = static_cast<const std::array<float, 4>*>(buffer->map());
            if (pixels == nullptr) { return RHITestResult::fail("Environment color readback"); }
            bool valid = true;
            for (uint32_t channel = 0; channel < 3; ++channel) {
                valid &= std::isfinite(pixels[kTexels][channel]) && std::abs(pixels[kTexels][channel] - expected[channel]) < 0.0001f;
            }
            buffer->unmap();
            if (!valid) { return RHITestResult::fail("LDR environment transfer and gamut must be applied once before mip filtering"); }
        }
        return RHITestResult::pass("Legacy LDR remains compatible; explicit linear/sRGB/AP1 tags decode once and reload independently");
    }
};

class EnvironmentPrefilterCaptureViewTest final : public RHITest {
public:
    EnvironmentPrefilterCaptureViewTest() { type = RHITestType::Rendering; name = "environment_prefilter_capture_view"; }
    RHITestResult run(RHITestContext& context) override
    {
        render::RenderSampleLoadResult sample;
        std::string log;
        if (!render::loadBuiltInRenderSample("realtime-lighting", sample, log)) { return RHITestResult::fail(log); }
        // The camera recovered from LookDev_2026_09_11_12_23_50.ngfx-capture.
        auto view = sample.graph.viewProperties();
        view["camera"] = {{"eye", {-0.8574517965, 1.6639534235, 1.8709540367}},
            {"center", {0.6719443798, 2.1819956303, -1.814501524}}, {"up", {0, 1, 0}},
            {"fovDegrees", 45}, {"znear", 0.0016666661}, {"zfar", 166.6666107}, {"reversedZ", true}};
        view["temporalJitter"] = false;
        sample.graph.setViewProperties(view);
        auto* sr = sample.graph.findNode("DLSSSR");
        auto* nr = sample.graph.findNode("DLSSNR");
        if (sr == nullptr || nr == nullptr) { return RHITestResult::fail("Missing realtime sample reconstruction nodes"); }
        const auto srId = sr->id, nrId = nr->id;
        if (!sample.graph.removeNode(srId) || !sample.graph.removeNode(nrId) ||
            !sample.graph.addEdge("Deferred.color", "AutoExposure.source") ||
            !sample.graph.addEdge("AutoExposure.color", "FinalBlit.source")) {
            return RHITestResult::fail("Cannot connect the capture graph without SR and NR");
        }
        sample.graph.findNode("AutoExposure")->properties["adaptationDeltaSeconds"] = 1.0f / 60.0f;
        scene::SceneDocument scene;
        if (!scene.load(std::filesystem::path(PROJECT_SOURCE_DIR) / sample.desc.scenePath)) { return RHITestResult::fail(scene.lastLoadResult().error); }
        render::RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&scene);
        const auto path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/ABeautifulGame/environment.hdr";
        if (!preview.subsystemHost()->configure<render::EnvironmentLightingSubsystem>(
                {.initialDecodeTimeoutMilliseconds = 10000}, log)) { return RHITestResult::fail(log); }
        auto result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, true);
        if (render::hasError(result, render::Error::Unsupported)) { return RHITestResult::skip("Requires raster mesh shaders and ray queries"); }
        if (!result) { return RHITestResult::fail("Initialize capture view"); }
        preview.setEnvironment({.enabled = true, .path = path});
        // Keep all 32 frames, but discard exposure history accumulated
        // while the VBuffer was still refining the fallback geometry.
        constexpr uint32_t kResetFrame = 8;
        const auto exposure = sample.graph.findNode("AutoExposure")->id;
        uint64_t revision = 0, geometry = 0;
        for (uint32_t frame = 0; frame < 32; ++frame) {
            if (frame == kResetFrame && !sample.graph.setNodeRuntimeProperty(exposure, "resetSerial", 1)) {
                return RHITestResult::fail("Cannot reset capture exposure");
            }
            if (!preview.render(sample.graph, 1198, 438)) { return RHITestResult::fail(preview.lastLog()); }
            const auto& env = preview.subsystemHost()->get<render::EnvironmentLightingSubsystem>()->snapshot();
            if (!env.mapAvailable || env.status != render::EnvironmentLightingStatus::Ready ||
                env.settings.path != path || (frame && env.resourceRevision != revision)) {
                return RHITestResult::fail("Capture environment unavailable or changed at frame " +
                    std::to_string(frame) + " " + path.string() + ": " + env.error);
            }
            revision = env.resourceRevision;
            const auto& streams = preview.executionStats().streaming;
            const auto raster = std::ranges::find_if(streams, [](const auto& stream) { return stream.passName == "VBuffer"; });
            if (raster == streams.end()) { return RHITestResult::fail("Missing VBuffer streaming statistics"); }
            if (frame >= kResetFrame && (raster->geometryPublicationRevision != geometry ||
                raster->pendingPages || raster->texturePendingBytes)) {
                return RHITestResult::fail("Capture geometry changed after exposure reset at frame " + std::to_string(frame));
            }
            geometry = raster->geometryPublicationRevision;
        }
        if (!saveRgba8Png(context.outputDirectory / "CaptureView.png", reinterpret_cast<const uint8_t*>(preview.pixels().data()),
                preview.width(), preview.height(), log)) { return RHITestResult::fail(log); }
        return RHITestResult::pass("Captured camera renders through deferred lighting without SR or NR");
    }
};

METALLIC_REGISTER_RHI_TEST(EnvironmentPrefilterImpulseTest);
METALLIC_REGISTER_RHI_TEST(EnvironmentPrefilterTextureSamplingTest);
METALLIC_REGISTER_RHI_TEST(EnvironmentLDRColorSpaceTest);
METALLIC_REGISTER_RHI_TEST(EnvironmentPrefilterCaptureViewTest);
} // namespace environment_prefilter_tests
} // namespace
} // namespace metallic::tests
