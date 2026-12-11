#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numbers>
#include <vector>

namespace metallic::tests {
namespace {

render::color::RGB sampleBoxMeanRgb(const std::vector<std::byte>& bytes, uint32_t size, int cx, int cy, int radius)
{
    double sum[3]{0.0, 0.0, 0.0};
    uint32_t count = 0;
    for (int dy = -radius; dy <= radius; ++dy) {
        const int y = std::clamp(cy + dy, 0, static_cast<int>(size) - 1);
        for (int dx = -radius; dx <= radius; ++dx) {
            const int x = std::clamp(cx + dx, 0, static_cast<int>(size) - 1);
            std::array<float, 4> pixel{};
            std::memcpy(pixel.data(), bytes.data() + (static_cast<size_t>(y) * size + static_cast<size_t>(x)) * 16, 16);
            for (int c = 0; c < 3; ++c) { sum[c] += pixel[c]; }
            ++count;
        }
    }
    const double inv = count > 0 ? 1.0 / static_cast<double>(count) : 0.0;
    return {static_cast<float>(sum[0] * inv), static_cast<float>(sum[1] * inv), static_cast<float>(sum[2] * inv)};
}

class StudioLookDevTest final : public RHITest
{
public:
    StudioLookDevTest() { name = "studio_lookdev"; type = RHITestType::Rendering; }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        auto samples = listBuiltInRenderSamples();
        std::erase_if(samples, [](const auto& sample) { return sample.category != "Studio LookDev"; });
        if (samples.empty()) { return RHITestResult::skip("Generate White Studio 02 with BuildStudioLookDev.py"); }
        const auto root = std::filesystem::path(PROJECT_SOURCE_DIR) / "build/MaterialValidation/WhiteStudio02";
        std::ifstream input(root / "ChartMeasurements.json");
        if (!input) { return RHITestResult::fail("Missing ChartMeasurements.json"); }
        const auto measurements = nlohmann::json::parse(input);
        const auto& calibration = measurements.at("calibration");
        const float expectedEv100 = calibration.at("exposureEV100").get<float>();
        const float exposureWhiteNits = calibration.at("exposureWhiteNits").get<float>();
        const float expectedIntensity = calibration.at("hdriIntensity").get<float>();
        const float expectedRotation = calibration.at("hdriRotationDegrees").get<float>();
        const auto frontIrradianceRec709 = calibration.at("calibratedFrontIrradianceRGB").get<color::RGB>();
        const color::RGB frontIrradianceWorking = color::fromLinearRec709(frontIrradianceRec709);

        nlohmann::json report = {
            {"loadedScenes", 0},
            {"validation", context.enableValidation},
            {"calibration", calibration},
            {"captures", nlohmann::json::array()},
        };
        std::string log;
        const auto hasSample = [&](std::string_view id) {
            return std::any_of(samples.begin(), samples.end(), [&](const auto& s) { return s.id == id; });
        };
        // Validate every studio scene's calibrated environment and manual exposure contract.
        for (const auto& sample : samples) {
            scene::SceneDocument document;
            if (!document.load(sample.scenePath) || !document.documentWarning().empty() ||
                document.environment().path.filename() != "white_studio_02_4k.exr" ||
                !document.environment().hasExplicitSourceColorSpace() ||
                document.lighting().autoExposure.enabled ||
                std::abs(document.lighting().exposureEV100 - expectedEv100) > 1e-3f ||
                std::abs(document.environment().intensity - expectedIntensity) > expectedIntensity * 1e-3f ||
                std::abs(document.environment().rotationDegrees - expectedRotation) > 1e-3f) {
                return RHITestResult::fail(sample.id + ": calibrated studio contract failed " + document.documentWarning());
            }
            report["loadedScenes"] = report["loadedScenes"].get<int>() + 1;
        }

        std::vector<std::string> targets{"studio-white-stage", "studio-white-overview", "studio-white-chart"};
        if (hasSample("studio-white-M03_CoatedPaint-textured")) {
            targets.emplace_back("studio-white-M03_CoatedPaint-textured");
        }
        const auto& layout = measurements.at("chartSceneLayout");
        const float chartCameraZ = layout.at("cameraEye")[2].get<float>();
        const float chartFovDeg = layout.at("fovDegrees").get<float>();
        const float gridOriginX = layout.at("gridOriginX").get<float>();
        const float gridOriginY = layout.at("gridOriginY").get<float>();
        const float gridStepX = layout.at("gridStepX").get<float>();
        const float gridStepY = layout.at("gridStepY").get<float>();
        const float litOffsetY = layout.at("litOffsetY").get<float>();
        const float refOffsetY = layout.at("refOffsetY").get<float>();

        scene::SceneDocument document;
        constexpr uint32_t size = 640;
        for (const std::string& id : targets) {
            RenderSampleLoadResult sample;
            if (!loadBuiltInRenderSample(id, sample, log) || !document.load(sample.desc.scenePath)) {
                return RHITestResult::fail(log);
            }
            // Each preset owns its camera; a persistent preview's live view overrides graph defaults.
            RenderGraphPreviewRenderer preview;
            if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>({.initialDecodeTimeoutMilliseconds = 10000}, log) ||
                !metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)) {
                return RHITestResult::fail("Preview initialization failed: " + log);
            }
            preview.setRawReadbackEnabled(true);
            preview.bindRuntimeScene(&document);
            preview.setEnvironment(document.environment());
            preview.setLighting(document.lighting());
            const int frames = (id == "studio-white-chart" || id == "studio-white-stage") ? 32 : 16;
            for (const char* output : {"Reference.color", "Deferred.color", "FinalBlit.color"}) {
                for (int frame = 0; frame < frames; ++frame) {
                    if (!preview.render(sample.graph, size, size, output) ||
                        preview.lastLog().find("error material") != std::string::npos) {
                        return RHITestResult::fail(preview.lastLog());
                    }
                    const auto& env = preview.subsystemHost()->get<EnvironmentLightingSubsystem>()->snapshot();
                    if (env.status != EnvironmentLightingStatus::Ready || !env.mapAvailable || env.width != 4096 || env.height != 2048) {
                        return RHITestResult::fail("4K studio HDRI was not ready: " + env.error);
                    }
                }
                const std::string stem = id + "-" + output;
                if (!saveRgba8Png(context.outputDirectory / (stem + ".png"),
                    reinterpret_cast<const uint8_t*>(preview.pixels().data()), size, size, log)) {
                    return RHITestResult::fail(log);
                }
                nlohmann::json result = {{"scene", id}, {"output", output}};
                if (std::string_view(output) != "FinalBlit.color") {
                    if (preview.readbackFormat() != Format::RGBA32Sfloat) { return RHITestResult::fail("Expected linear float32"); }
                    float maximum = 0.0f;
                    const auto& bytes = preview.readbackBytes();
                    for (size_t offset = 0; offset < bytes.size(); offset += sizeof(float)) {
                        float value = 0.0f;
                        std::memcpy(&value, bytes.data() + offset, sizeof(value));
                        if (!std::isfinite(value)) { return RHITestResult::fail(stem + ": nonfinite output"); }
                        if ((offset / 4) % 4 != 3) { maximum = std::max(maximum, value); }
                    }
                    if (maximum <= 0.0f) { return RHITestResult::fail(stem + ": black output"); }
                    result["maximum"] = maximum;
                    std::ofstream raw(context.outputDirectory / (stem + ".rgba32f"), std::ios::binary);
                    raw.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                    if (id == "studio-white-chart") {
                        const bool isPathTrace = std::string_view(output) == "Reference.color";
                        const float extent = chartCameraZ * std::tan(chartFovDeg * 0.5f * std::numbers::pi_v<float> / 180.0f);
                        float refMaxError = 0.0f;
                        float litMaxError = 0.0f;
                        double neutralExrSqError = 0.0;
                        double neutralWbSum[3]{0.0, 0.0, 0.0};
                        float litNeutral5Luma = 0.0f;
                        for (int i = 0; i < 24; ++i) {
                            const float x = gridOriginX + static_cast<float>(i % 6) * gridStepX;
                            const float yBase = gridOriginY - static_cast<float>(i / 6) * gridStepY;
                            const int px = static_cast<int>((0.5f + x / (2.0f * extent)) * static_cast<float>(size));
                            const int pyRef = static_cast<int>((0.5f - (yBase + refOffsetY) / (2.0f * extent)) * static_cast<float>(size));
                            const int pyLit = static_cast<int>((0.5f - (yBase + litOffsetY) / (2.0f * extent)) * static_cast<float>(size));

                            // 1. Verify unlit EXR reference swatch matches exact measured float median * 2^EV100.
                            const color::RGB refExpectedRec709 = measurements["patches"][i]["medianLinearRec709"].get<color::RGB>();
                            const color::RGB refExpectedWorking = color::fromLinearRec709(refExpectedRec709);
                            const color::RGB refActualWorking = sampleBoxMeanRgb(bytes, size, px, pyRef, 1);
                            for (int c = 0; c < 3; ++c) {
                                const float exposedActual = refActualWorking[c] / exposureWhiteNits;
                                refMaxError = std::max(refMaxError, std::abs(exposedActual - refExpectedWorking[c]));
                            }

                            // 2. Verify lit physical Macbeth patch matches calibrated HDRI Lambertian transport.
                            const color::RGB albedoRec709 = measurements["patches"][i]["macbethReflectanceLinearRec709"].get<color::RGB>();
                            const color::RGB albedoWorking = color::fromLinearRec709(albedoRec709);
                            const color::RGB litActualWorking = sampleBoxMeanRgb(bytes, size, px, pyLit, 5);
                            color::RGB litExposedWorking{};
                            for (int c = 0; c < 3; ++c) {
                                litExposedWorking[c] = litActualWorking[c] / exposureWhiteNits;
                                const float expectedWorking =
                                    albedoWorking[c] * (frontIrradianceWorking[c] / (std::numbers::pi_v<float> * exposureWhiteNits));
                                litMaxError = std::max(litMaxError, std::abs(litExposedWorking[c] - expectedWorking));
                            }
                            const color::RGB litExposedRec709 = color::toLinearRec709(litExposedWorking);
                            const float litLuma = 0.2126f * litExposedRec709[0] + 0.7152f * litExposedRec709[1] + 0.0722f * litExposedRec709[2];
                            if (i == 21) { litNeutral5Luma = litLuma; }
                            if (i >= 18) {
                                const float exrLuma = measurements["patches"][i]["luminance"].get<float>();
                                const double diff = static_cast<double>(litLuma - exrLuma);
                                neutralExrSqError += diff * diff;
                            }
                            if (i >= 18 && i < 22) {
                                const double denom = std::max(static_cast<double>(litExposedRec709[1]), 1e-6);
                                neutralWbSum[0] += litExposedRec709[0] / denom;
                                neutralWbSum[1] += 1.0;
                                neutralWbSum[2] += litExposedRec709[2] / denom;
                            }
                        }
                        const float neutralExrRms = static_cast<float>(std::sqrt(neutralExrSqError / 6.0));
                        const std::array<float, 3> neutralWb{
                            static_cast<float>(neutralWbSum[0] / 4.0),
                            1.0f,
                            static_cast<float>(neutralWbSum[2] / 4.0),
                        };
                        result["refPatchMaxExposedError"] = refMaxError;
                        result["litPatchMaxExposedError"] = litMaxError;
                        result["litNeutral5ExposedLuma"] = litNeutral5Luma;
                        result["litVsExrNeutralLumaRMS"] = neutralExrRms;
                        result["litNeutralWhiteBalance"] = neutralWb;
                        if (refMaxError > 0.002f) {
                            return RHITestResult::fail(stem + ": EXR reference swatch mismatch " + std::to_string(refMaxError));
                        }
                        const float litTolerance = isPathTrace ? 0.025f : 0.06f;
                        if (litMaxError > litTolerance) {
                            return RHITestResult::fail(stem + ": calibrated lit Macbeth mismatch " + std::to_string(litMaxError));
                        }
                        const float neutral5Target = measurements["patches"][21]["macbethLuminance"].get<float>();
                        const float neutral5Tolerance = isPathTrace ? 0.01f : 0.025f;
                        if (std::abs(litNeutral5Luma - neutral5Target) > neutral5Tolerance) {
                            return RHITestResult::fail(stem + ": calibrated Neutral 5 luminance mismatch " + std::to_string(litNeutral5Luma));
                        }
                        if (std::abs(neutralWb[0] - 1.0f) > 0.03f || std::abs(neutralWb[2] - 1.0f) > 0.03f) {
                            return RHITestResult::fail(stem + ": calibrated D65 white balance drift");
                        }
                    }
                }
                report["captures"].push_back(std::move(result));
                std::ofstream(context.outputDirectory / "StudioLookDev.json") << report.dump(2);
            }
        }
        return RHITestResult::pass(
            "Calibrated studio LookDev scenes verified: 4K HDRI @ EV100=9.0, 24 EXR reference swatches & 24 lit Macbeth patches within calibration bounds");
    }
};
METALLIC_REGISTER_RHI_TEST(StudioLookDevTest);

} // namespace
} // namespace metallic::tests
