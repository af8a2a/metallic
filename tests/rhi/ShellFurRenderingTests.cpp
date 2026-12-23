#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "stb/stb_image_write.h"

#include "Runtime/Render/Core/ShellFurParameters.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/ShellFurSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace metallic::tests {
namespace {
using namespace render;

class ShellFurSmoothNormalAndSceneDocumentTest final : public RHITest {
public:
    ShellFurSmoothNormalAndSceneDocumentTest()
    {
        name = "shell_fur_smooth_normal_and_scene_document";
        type = RHITestType::Resource;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& msg) {
                if (!ok) { throw std::runtime_error(msg); }
            };

            // 1. Verify position-welded smooth normals across a split-vertex hard-edge corner (3 orthogonal faces sharing (1,1,1)).
            std::vector<float3> positions{
                // +X face
                {1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {1, 0, 1},
                // +Y face
                {0, 1, 0}, {0, 1, 1}, {1, 1, 1}, {1, 1, 0},
                // +Z face
                {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
            };
            std::vector<float3> splitNormals{
                {1, 0, 0}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0},
                {0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0},
                {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1},
            };
            std::vector<uint32_t> indices{
                0, 1, 2, 0, 2, 3,
                4, 5, 6, 4, 6, 7,
                8, 9, 10, 8, 10, 11,
            };

            const auto smooth = ShellFurSubsystem::computePositionWeldedSmoothNormals(positions, splitNormals, indices);
            require(smooth.size() == positions.size(), "Unexpected smooth normal count");
            // Vertices 2, 6, 10 all sit at (1,1,1) on three separate hard faces; they must share identical diagonal normal.
            const float3 nA = smooth[2];
            const float3 nB = smooth[6];
            const float3 nC = smooth[10];
            const float invSqrt3 = 1.0f / std::sqrt(3.0f);
            auto nearVec = [](float3 a, float3 b) {
                return std::abs(a.x - b.x) < 1e-3f && std::abs(a.y - b.y) < 1e-3f && std::abs(a.z - b.z) < 1e-3f;
            };
            require(nearVec(nA, nB) && nearVec(nA, nC), "Split corner vertices did not weld to identical extrusion normal");
            require(nearVec(nA, float3(invSqrt3, invSqrt3, invSqrt3)), "Welded corner normal did not equal diagonal (1,1,1)/sqrt(3)");

            // 2. Verify SceneDocument world.shellFurs serialization round-trip on a temp copy.
            const auto tempDir = context.outputDirectory / "shell_fur_doc_test";
            std::filesystem::create_directories(tempDir);
            const auto savedPath = tempDir / "shell_fur_roundtrip.metallic_scene.json";
            const std::filesystem::path srcScene =
                PROJECT_SOURCE_DIR "/Asset/LookDev/OpenPbrDefault/OpenPbrDefault.metallic_scene.json";
            std::filesystem::copy_file(srcScene, savedPath, std::filesystem::copy_options::overwrite_existing);

            // Rewrite relative source path so the temp copy resolves OpenPbrDefault.gltf cleanly.
            {
                std::string raw;
                std::ifstream ifs(savedPath);
                raw.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
                nlohmann::json j = nlohmann::json::parse(raw);
                j["source"] = (std::filesystem::path(PROJECT_SOURCE_DIR) /
                               "Asset/LookDev/OpenPbrDefault/OpenPbrDefault.gltf").generic_string();
                j["world"]["environment"]["path"] = (std::filesystem::path(PROJECT_SOURCE_DIR) /
                                                     "Asset/LookDev/WhiteStudio02/white_studio_02_4k.exr").generic_string();
                std::ofstream ofs(savedPath);
                ofs << j.dump(2);
            }

            scene::SceneDocument doc;
            require(doc.load(savedPath), "Failed to load temp OpenPbrDefault scene document");
            require(!doc.renderNodes().empty(), "Expected renderNodes in OpenPbrDefault");

            scene::ShellFurInstance fur;
            fur.id = 42u;
            fur.name = "HeroCoat";
            fur.attachedRenderNode = 0;
            fur.renderMode = scene::ShellFurRenderMode::ForwardAlphaBlend;
            fur.shadingModel = scene::ShellFurShadingModel::KajiyaKayFuzz;
            fur.shellCount = 32u;
            fur.furLength = 0.075f;
            fur.strandDensity = 180.0f;
            fur.clumpStrength = 0.55f;
            fur.rootColor = float3(0.11f, 0.08f, 0.05f);
            fur.tipColor = float3(0.72f, 0.58f, 0.42f);
            fur.microParallaxSteps = 3.0f;
            fur.lengthDensityMap = "textures/coat_length_density.png";
            fur.combFlowMap = "textures/coat_comb_flow.png";
            fur.colorTintMap = "textures/coat_tiger_albedo.png";
            fur.colorMapStrength = 0.85f;
            fur.windDirection = float3(0.8f, 0.2f, -0.5f);
            fur.windTurbulence = 0.72f;
            fur.stiffness = 34.0f;
            fur.damping = 7.5f;
            fur.inertiaScale = 1.4f;
            fur.maxDisplacement = 0.92f;
            fur.enableFins = false;
            fur.finGrazingThreshold = 0.36f;
            fur.finOpacity = 0.95f;
            fur.lodFullScreenPixels = 20.0f;
            fur.lodCullScreenPixels = 0.65f;
            fur.enableProxySimplification = true;
            fur.proxyTargetTriangles = 12000u;
            fur.proxyMaxError = 0.02f;
            fur.guardHairStrength = 0.68f;
            fur.guardHairDensityRatio = 0.36f;
            fur.guardHairTipBoost = 0.48f;
            fur.uvFilterStrength = 0.85f;
            require(doc.setShellFurInstance(fur), "setShellFurInstance failed");

            std::string saveMsg;
            require(doc.save(saveMsg), "SceneDocument::save failed: " + saveMsg);

            scene::SceneDocument reloaded;
            require(reloaded.load(savedPath), "Reloaded SceneDocument failed");
            require(reloaded.shellFurInstances().size() == 1u, "Reloaded shellFurInstances count mismatch");
            const auto& rf = reloaded.shellFurInstances()[0];
            require(rf.id == fur.id && rf.name == fur.name && rf.shellCount == fur.shellCount &&
                    rf.renderMode == fur.renderMode && rf.shadingModel == fur.shadingModel &&
                    std::abs(rf.furLength - fur.furLength) < 1e-5f &&
                    std::abs(rf.microParallaxSteps - fur.microParallaxSteps) < 1e-5f &&
                    std::abs(rf.colorMapStrength - fur.colorMapStrength) < 1e-5f &&
                    std::abs(rf.windTurbulence - fur.windTurbulence) < 1e-5f &&
                    std::abs(rf.stiffness - fur.stiffness) < 1e-5f &&
                    std::abs(rf.damping - fur.damping) < 1e-5f &&
                    std::abs(rf.inertiaScale - fur.inertiaScale) < 1e-5f &&
                    std::abs(rf.maxDisplacement - fur.maxDisplacement) < 1e-5f &&
                    rf.enableFins == fur.enableFins &&
                    std::abs(rf.finGrazingThreshold - fur.finGrazingThreshold) < 1e-5f &&
                    std::abs(rf.finOpacity - fur.finOpacity) < 1e-5f &&
                    std::abs(rf.lodFullScreenPixels - fur.lodFullScreenPixels) < 1e-5f &&
                    std::abs(rf.lodCullScreenPixels - fur.lodCullScreenPixels) < 1e-5f &&
                    rf.enableProxySimplification == fur.enableProxySimplification &&
                    rf.proxyTargetTriangles == fur.proxyTargetTriangles &&
                    std::abs(rf.proxyMaxError - fur.proxyMaxError) < 1e-5f &&
                    std::abs(rf.guardHairStrength - fur.guardHairStrength) < 1e-5f &&
                    std::abs(rf.guardHairDensityRatio - fur.guardHairDensityRatio) < 1e-5f &&
                    std::abs(rf.guardHairTipBoost - fur.guardHairTipBoost) < 1e-5f &&
                    std::abs(rf.uvFilterStrength - fur.uvFilterStrength) < 1e-5f &&
                    rf.lengthDensityMap.generic_string().ends_with("textures/coat_length_density.png") &&
                    rf.combFlowMap.generic_string().ends_with("textures/coat_comb_flow.png") &&
                    rf.colorTintMap.generic_string().ends_with("textures/coat_tiger_albedo.png"),
                    "Reloaded ShellFurInstance fields or M1/M2 properties did not match authored values");

            return RHITestResult::pass("validated position-welded smooth extrusion normals and SceneDocument shellFurs round-trip");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

class ShellFurDeferredAndBlendRenderingTest final : public RHITest {
public:
    ShellFurDeferredAndBlendRenderingTest()
    {
        name = "shell_fur_deferred_and_blend_rendering";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& msg) {
                if (!ok) { throw std::runtime_error(msg); }
            };

            constexpr uint32_t kWidth = 640;
            constexpr uint32_t kHeight = 480;

            auto renderSampleAndVerify = [&](const char* sampleId, const char* pngName, bool allowStreamline,
                                             double& outMeanLuma, std::vector<uint8_t>& outRgba) {
                std::string log;
                RenderSampleLoadResult sample;
                const bool loadedSample = loadBuiltInRenderSample(sampleId, sample, log);
                require(loadedSample, std::string("Load sample ") + sampleId + ": " + log);

                scene::SceneDocument doc;
                require(doc.load(sample.desc.scenePath), "Failed to load scene: " + sample.desc.scenePath);

                RenderGraphPreviewRenderer preview;
                const bool configuredEnv = preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                    {.initialDecodeTimeoutMilliseconds = 15000}, log);
                require(configuredEnv, log);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, allowStreamline, false)),
                        std::string("Initialize preview for ") + sampleId);
                preview.setRawReadbackEnabled(true);
                preview.bindRuntimeScene(&doc);
                preview.setEnvironment(doc.environment());
                preview.setWorldEnvironment(doc.worldEnvironment());
                preview.setLighting(doc.lighting());

                // Render 4 frames so subsystem uploads, auto-exposure, and temporal convergence settle cleanly.
                for (int f = 0; f < 4; ++f) {
                    const bool rendered = bool(preview.render(sample.graph, kWidth, kHeight, sample.desc.previewOutput));
                    require(rendered, std::string(sampleId) + " render failed: " + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                }

                const auto& rawBytes = preview.readbackBytes();
                require(rawBytes.size() == size_t(kWidth) * kHeight * 4u,
                        std::string(sampleId) + " unexpected RGBA8 readback size: " + std::to_string(rawBytes.size()));
                const auto* bytes = reinterpret_cast<const uint8_t*>(rawBytes.data());
                const size_t byteCount = rawBytes.size();

                const auto* furSub = preview.subsystemHost()->get<ShellFurSubsystem>();
                require(furSub != nullptr && furSub->snapshot().valid(),
                        std::string(sampleId) + " ShellFurSubsystem snapshot invalid");
                require(furSub->snapshot().clusterCount > 0u && furSub->snapshot().instanceCount > 0u,
                        std::string(sampleId) + " ShellFurSubsystem produced zero clusters/instances");

                double lumaSum = 0.0;
                size_t nonBlack = 0u;
                for (size_t i = 0; i < byteCount; i += 4u) {
                    const double l = (0.2126 * bytes[i + 0] + 0.7152 * bytes[i + 1] + 0.0722 * bytes[i + 2]) / 255.0;
                    lumaSum += l;
                    if (bytes[i + 0] > 4 || bytes[i + 1] > 4 || bytes[i + 2] > 4) {
                        ++nonBlack;
                    }
                }
                outMeanLuma = lumaSum / double(kWidth * kHeight);
                require(nonBlack > (size_t(kWidth) * kHeight) / 4u,
                        std::string(sampleId) + " output image appears mostly black");
                require(outMeanLuma > 0.03 && outMeanLuma < 0.98,
                        std::string(sampleId) + " output mean luma out of plausible range: " + std::to_string(outMeanLuma));

                outRgba.assign(bytes, bytes + byteCount);
                const auto pngPath = context.outputDirectory / pngName;
                require(stbi_write_png(pngPath.string().c_str(), int(kWidth), int(kHeight), 4, bytes, int(kWidth * 4)) != 0,
                        "Failed to write " + pngPath.string());
            };

            // 1. Render Deferred Stochastic Cutout Shell-Fur
            double deferredLuma = 0.0;
            std::vector<uint8_t> deferredRgba;
            renderSampleAndVerify("shell-fur-deferred-lookdev", "shell_fur_deferred_lookdev.png", false, deferredLuma, deferredRgba);

            // 2. Render Hardware Alpha-Blended Shell-Fur (using RHI ColorBlendState)
            double blendLuma = 0.0;
            std::vector<uint8_t> blendRgba;
            renderSampleAndVerify("shell-fur-blend-lookdev", "shell_fur_blend_lookdev.png", false, blendLuma, blendRgba);

            // 3. Render Side-by-Side Comparison
            double compareLuma = 0.0;
            std::vector<uint8_t> compareRgba;
            renderSampleAndVerify("shell-fur-compare-lookdev", "shell_fur_compare_lookdev.png", false, compareLuma, compareRgba);

            // 4. Verify Deferred vs Alpha-Blend produce coherent brightness (same scene & shading parameters).
            require(std::abs(deferredLuma - blendLuma) < 0.25,
                    "Deferred and Alpha-Blend Shell-Fur mean luminance diverged unexpectedly: deferred=" +
                    std::to_string(deferredLuma) + ", blend=" + std::to_string(blendLuma));

            return RHITestResult::pass(
                "rendered Deferred Stochastic (luma=" + std::to_string(deferredLuma) +
                "), Hardware Alpha-Blend (luma=" + std::to_string(blendLuma) +
                "), and Compare LookDev Shell-Fur captures cleanly");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

class ShellFurTexturedVSMLumenRenderingTest final : public RHITest {
public:
    ShellFurTexturedVSMLumenRenderingTest()
    {
        name = "shell_fur_textured_vsm_lumen_rendering";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& msg) {
                if (!ok) { throw std::runtime_error(msg); }
            };

            constexpr uint32_t kWidth = 640;
            constexpr uint32_t kHeight = 480;
            constexpr uint32_t kTexSize = 256;

            // 1. Generate synthetic Bindless fur maps (Length/Density + Bald Mask, Comb/Flow, Tiger-Stripe Color Tint).
            const auto mapDir = context.outputDirectory / "shell_fur_m1_maps";
            std::filesystem::create_directories(mapDir);
            const auto lengthMapPath = mapDir / "m1_length_density.png";
            const auto combMapPath = mapDir / "m1_comb_flow.png";
            const auto colorMapPath = mapDir / "m1_color_tiger.png";

            std::vector<uint8_t> lengthRgba(size_t(kTexSize) * kTexSize * 4u);
            std::vector<uint8_t> combRgba(size_t(kTexSize) * kTexSize * 4u);
            std::vector<uint8_t> colorRgba(size_t(kTexSize) * kTexSize * 4u);

            auto toU8 = [](float v) -> uint8_t {
                return static_cast<uint8_t>(std::clamp(std::lround(v * 255.0f), 0l, 255l));
            };

            for (uint32_t y = 0; y < kTexSize; ++y) {
                const float v = (float(y) + 0.5f) / float(kTexSize);
                for (uint32_t x = 0; x < kTexSize; ++x) {
                    const float u = (float(x) + 0.5f) / float(kTexSize);
                    const size_t idx = (size_t(y) * kTexSize + x) * 4u;

                    // Length/Density map: smooth wave in length (R), high density (G), subtle curl (B), bald band (A=0).
                    const float lenVal = 0.45f + 0.55f * (0.5f + 0.5f * std::sin(u * 12.56637f + v * 6.28318f));
                    const float denVal = 0.80f + 0.20f * (0.5f + 0.5f * std::cos(v * 18.84956f));
                    const float curlVal = 0.55f + 0.35f * std::sin(u * 18.84956f);
                    const float baldDist = std::abs(v - 0.50f);
                    const float maskVal = baldDist < 0.055f ? 0.0f : (baldDist < 0.08f ? (baldDist - 0.055f) / 0.025f : 1.0f);
                    lengthRgba[idx + 0] = toU8(lenVal);
                    lengthRgba[idx + 1] = toU8(denVal);
                    lengthRgba[idx + 2] = toU8(curlVal);
                    lengthRgba[idx + 3] = toU8(maskVal);

                    // Comb/Flow map: swirling diagonal tangent flow (RG), strong comb (B), medium gravity compliance (A).
                    const float angle = 0.65f + 0.85f * std::sin(u * 6.28318f) * std::cos(v * 6.28318f);
                    const float fx = std::cos(angle) * 0.5f + 0.5f;
                    const float fy = std::sin(angle) * 0.5f + 0.5f;
                    combRgba[idx + 0] = toU8(fx);
                    combRgba[idx + 1] = toU8(fy);
                    combRgba[idx + 2] = toU8(0.92f);
                    combRgba[idx + 3] = toU8(0.65f);

                    // Tiger-stripe color tint map (sRGB): seamless periodic golden-amber base with dark espresso wavy stripes.
                    const float stripePhase = u * 6.0f * 6.2831853f + 1.35f * std::sin(v * 3.0f * 6.2831853f);
                    const float stripeWave = std::sin(stripePhase);
                    const float darkMask = std::clamp((stripeWave - 0.35f) / 0.25f, 0.0f, 1.0f);
                    const float r = std::lerp(0.92f, 0.10f, darkMask);
                    const float g = std::lerp(0.56f, 0.06f, darkMask);
                    const float b = std::lerp(0.18f, 0.04f, darkMask);
                    colorRgba[idx + 0] = toU8(r);
                    colorRgba[idx + 1] = toU8(g);
                    colorRgba[idx + 2] = toU8(b);
                    colorRgba[idx + 3] = 255u;
                }
            }

            require(stbi_write_png(lengthMapPath.string().c_str(), int(kTexSize), int(kTexSize), 4,
                                   lengthRgba.data(), int(kTexSize * 4u)) != 0,
                    "Failed to write " + lengthMapPath.string());
            require(stbi_write_png(combMapPath.string().c_str(), int(kTexSize), int(kTexSize), 4,
                                   combRgba.data(), int(kTexSize * 4u)) != 0,
                    "Failed to write " + combMapPath.string());
            require(stbi_write_png(colorMapPath.string().c_str(), int(kTexSize), int(kTexSize), 4,
                                   colorRgba.data(), int(kTexSize * 4u)) != 0,
                    "Failed to write " + colorMapPath.string());

            auto renderM1Variant = [&](bool attachTextures, bool enableWorldShadows, float lumenGiIntensity,
                                       const char* pngName, std::vector<uint8_t>& outRgba,
                                       size_t& outTextureCount, double& outMeanLuma,
                                       bool castFurShadows = true, float guardHairStrength = 0.55f,
                                       float uvFilterStrength = 1.0f) {
                std::string log;
                RenderSampleLoadResult sample;
                require(loadBuiltInRenderSample("shell-fur-vsm-lumen-lookdev", sample, log),
                        "Load shell-fur-vsm-lumen-lookdev failed: " + log);

                scene::SceneDocument doc;
                require(doc.load(sample.desc.scenePath), "Failed to load scene: " + sample.desc.scenePath);
                auto worldEnv = doc.worldEnvironment();
                worldEnv.sun.castShadowsOnAtmosphere = enableWorldShadows;
                doc.setWorldEnvironment(worldEnv);

                for (const char* litNodeName : {"FurLit", "FurBlend"}) {
                    auto* node = sample.graph.findNode(litNodeName);
                    require(node != nullptr, std::string("Missing graph node ") + litNodeName);
                    node->properties["lumenGiIntensity"] = lumenGiIntensity;
                }
                if (auto* sh = sample.graph.findNode("Shadows")) {
                    sh->properties["castFurShadows"] = castFurShadows;
                    sh->properties["furShadowShellCount"] = 4;
                    sh->properties["furShadowDensity"] = 1.35f;
                }

                if (attachTextures) {
                    // Author a scene-level ShellFurInstance driving all 3 Bindless maps and disable pass overrides.
                    scene::ShellFurInstance fur;
                    fur.id = 1u;
                    fur.name = "TigerLookDevCoat";
                    fur.attachedRenderNode = 0;
                    fur.shadingModel = scene::ShellFurShadingModel::RTXCRFarField;
                    fur.shellCount = 28u;
                    fur.furLength = 0.058f;
                    fur.strandDensity = 260.0f;
                    fur.strandRadius = 0.58f;
                    fur.clumpScale = 32.0f;
                    fur.clumpStrength = 0.25f;
                    fur.combStrength = 0.55f;
                    fur.rootColor = float3(0.22f, 0.14f, 0.08f);
                    fur.tipColor = float3(0.76f, 0.58f, 0.40f);
                    fur.aoRoot = 0.34f;
                    fur.selfShadowDensity = 1.8f;
                    fur.backscatterStrength = 0.65f;
                    fur.microParallaxSteps = 2.0f;
                    fur.lengthDensityMap = lengthMapPath;
                    fur.combFlowMap = combMapPath;
                    fur.colorTintMap = colorMapPath;
                    fur.colorMapStrength = 1.0f;
                    fur.guardHairStrength = guardHairStrength;
                    fur.guardHairDensityRatio = 0.42f;
                    fur.guardHairTipBoost = 0.35f;
                    fur.uvFilterStrength = uvFilterStrength;
                    require(doc.setShellFurInstance(fur), "setShellFurInstance failed for M1 test");

                    for (const char* nodeName : {"FurVis", "FurBlend"}) {
                        auto* node = sample.graph.findNode(nodeName);
                        require(node != nullptr, std::string("Missing graph node ") + nodeName);
                        node->properties["overrideParameters"] = false;
                        node->properties["autoAttachPrimaryMesh"] = false;
                    }
                }

                RenderGraphPreviewRenderer preview;
                require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                            {.initialDecodeTimeoutMilliseconds = 15000}, log),
                        log);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                        "Initialize preview for shell-fur-vsm-lumen-lookdev failed");
                preview.setRawReadbackEnabled(true);
                preview.bindRuntimeScene(&doc);
                preview.setEnvironment(doc.environment());
                preview.setWorldEnvironment(doc.worldEnvironment());
                preview.setLighting(doc.lighting());

                for (int f = 0; f < 4; ++f) {
                    require(bool(preview.render(sample.graph, kWidth, kHeight, sample.desc.previewOutput)),
                            std::string("M1 render failed: ") + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                }

                const auto* furSub = preview.subsystemHost()->get<ShellFurSubsystem>();
                require(furSub != nullptr && furSub->snapshot().valid(),
                        "ShellFurSubsystem snapshot invalid in M1 test");
                outTextureCount = furSub->snapshot().textureViews.size();

                const auto& rawBytes = preview.readbackBytes();
                require(rawBytes.size() == size_t(kWidth) * kHeight * 4u,
                        "Unexpected RGBA8 readback size in M1 test");
                const auto* bytes = reinterpret_cast<const uint8_t*>(rawBytes.data());
                outRgba.assign(bytes, bytes + rawBytes.size());

                double lumaSum = 0.0;
                for (size_t i = 0; i < rawBytes.size(); i += 4u) {
                    lumaSum += (0.2126 * bytes[i + 0] + 0.7152 * bytes[i + 1] + 0.0722 * bytes[i + 2]) / 255.0;
                }
                outMeanLuma = lumaSum / double(kWidth * kHeight);
                require(outMeanLuma > 0.03 && outMeanLuma < 0.98,
                        "M1 output luma out of plausible range: " + std::to_string(outMeanLuma));

                if (pngName != nullptr) {
                    const auto pngPath = context.outputDirectory / pngName;
                    require(stbi_write_png(pngPath.string().c_str(), int(kWidth), int(kHeight), 4,
                                           bytes, int(kWidth * 4u)) != 0,
                            "Failed to write " + pngPath.string());
                }
            };

            auto computeMeanAbsRgbDiff = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
                double diffSum = 0.0;
                const size_t n = std::min(a.size(), b.size());
                size_t pixels = 0;
                for (size_t i = 0; i + 3 < n; i += 4u) {
                    diffSum += (std::abs(int(a[i + 0]) - int(b[i + 0])) +
                                std::abs(int(a[i + 1]) - int(b[i + 1])) +
                                std::abs(int(a[i + 2]) - int(b[i + 2]))) / (3.0 * 255.0);
                    ++pixels;
                }
                return pixels > 0 ? diffSum / double(pixels) : 0.0;
            };

            // A. Full M1: 3 Bindless maps + World VSM shadows + Lumen Translucency Volume GI (Deferred vs Alpha-Blend).
            std::vector<uint8_t> texturedShadowedRgba;
            size_t texCountTextured = 0;
            double lumaTextured = 0.0;
            renderM1Variant(true, true, 1.0f, "shell_fur_m1_vsm_lumen_compare.png",
                            texturedShadowedRgba, texCountTextured, lumaTextured);
            require(texCountTextured == 3u,
                    "Expected 3 Bindless fur textures uploaded, got " + std::to_string(texCountTextured));

            // B. Untextured VSM + Lumen baseline to confirm Bindless maps meaningfully alter rendered output.
            std::vector<uint8_t> untexturedShadowedRgba;
            size_t texCountUntextured = 0;
            double lumaUntextured = 0.0;
            renderM1Variant(false, true, 1.0f, "shell_fur_m1_untextured_vsm_lumen.png",
                            untexturedShadowedRgba, texCountUntextured, lumaUntextured);
            require(texCountUntextured == 0u,
                    "Expected 0 Bindless fur textures in untextured baseline, got " + std::to_string(texCountUntextured));

            const double mapDiff = computeMeanAbsRgbDiff(texturedShadowedRgba, untexturedShadowedRgba);
            require(mapDiff > 0.015,
                    "Bindless fur texture maps did not visibly change rendered fur (meanAbsDiff=" +
                    std::to_string(mapDiff) + ")");

            // C. Textured without World VSM publication (castShadowsOnAtmosphere=false) to prove VSM cast shadows hit fur.
            std::vector<uint8_t> texturedNoWorldVsmRgba;
            size_t texCountNoVsm = 0;
            double lumaNoVsm = 0.0;
            renderM1Variant(true, false, 1.0f, nullptr,
                            texturedNoWorldVsmRgba, texCountNoVsm, lumaNoVsm);
            require(texCountNoVsm == 3u, "Expected 3 Bindless fur textures in no-VSM variant");
            const double vsmDiff = computeMeanAbsRgbDiff(texturedShadowedRgba, texturedNoWorldVsmRgba);
            int maxVsmChanDiff = 0;
            size_t vsmChangedPixels = 0;
            for (size_t i = 0; i + 3 < texturedShadowedRgba.size(); i += 4u) {
                const int d = std::max({
                    std::abs(int(texturedShadowedRgba[i + 0]) - int(texturedNoWorldVsmRgba[i + 0])),
                    std::abs(int(texturedShadowedRgba[i + 1]) - int(texturedNoWorldVsmRgba[i + 1])),
                    std::abs(int(texturedShadowedRgba[i + 2]) - int(texturedNoWorldVsmRgba[i + 2]))});
                maxVsmChanDiff = std::max(maxVsmChanDiff, d);
                if (d >= 8) { ++vsmChangedPixels; }
            }
            require(maxVsmChanDiff >= 20 && vsmChangedPixels >= 200u,
                    "World VSM shadow faces did not visibly shadow occluded fur (meanAbsDiff=" +
                    std::to_string(vsmDiff) + ", maxChanDiff=" + std::to_string(maxVsmChanDiff) +
                    ", pixelsChangedOver8=" + std::to_string(vsmChangedPixels) + ")");

            // D. Lumen Translucency Volume GI intensity=0 vs 1.0 to confirm Lumen GI drives indirect fur radiance.
            std::vector<uint8_t> texturedNoLumenGiRgba;
            size_t texCountNoLumen = 0;
            double lumaNoLumen = 0.0;
            renderM1Variant(true, true, 0.0f, nullptr,
                            texturedNoLumenGiRgba, texCountNoLumen, lumaNoLumen);
            const double lumenDiff = computeMeanAbsRgbDiff(texturedShadowedRgba, texturedNoLumenGiRgba);
            require(lumenDiff > 0.005,
                    "LumenTranslucencyVolume GI did not meaningfully affect fur indirect lighting (meanAbsDiff=" +
                    std::to_string(lumenDiff) + ")");

            // E. World VSM fuzzy Shell-Fur silhouette shadow casting (castFurShadows=true vs false)
            //    and dual-frequency Undercoat + Guard Hair (guardHairStrength=0.55 vs 0.0).
            std::vector<uint8_t> noFurVsmShadowRgba;
            size_t texCountNoFurVsm = 0;
            double lumaNoFurVsm = 0.0;
            renderM1Variant(true, true, 1.0f, nullptr,
                            noFurVsmShadowRgba, texCountNoFurVsm, lumaNoFurVsm,
                            false, 0.55f, 1.0f);
            int maxFurShadowDarken = 0;
            size_t furShadowDarkenedPx = 0;
            for (size_t i = 0; i + 3 < texturedShadowedRgba.size(); i += 4u) {
                const int dR = int(noFurVsmShadowRgba[i + 0]) - int(texturedShadowedRgba[i + 0]);
                const int dG = int(noFurVsmShadowRgba[i + 1]) - int(texturedShadowedRgba[i + 1]);
                const int dB = int(noFurVsmShadowRgba[i + 2]) - int(texturedShadowedRgba[i + 2]);
                const int darken = std::max({dR, dG, dB});
                maxFurShadowDarken = std::max(maxFurShadowDarken, darken);
                if (darken >= 6) { ++furShadowDarkenedPx; }
            }
            require(maxFurShadowDarken >= 10 && furShadowDarkenedPx >= 120u,
                    "World VSM fuzzy Shell-Fur silhouette shadow caster did not visibly darken shadowed pixels (maxDarken=" +
                    std::to_string(maxFurShadowDarken) + ", darkenedPx=" + std::to_string(furShadowDarkenedPx) + ")");

            std::vector<uint8_t> singleFreqRgba;
            size_t texCountSingleFreq = 0;
            double lumaSingleFreq = 0.0;
            renderM1Variant(true, true, 1.0f, nullptr,
                            singleFreqRgba, texCountSingleFreq, lumaSingleFreq,
                            true, 0.0f, 1.0f);
            const double guardDiff = computeMeanAbsRgbDiff(texturedShadowedRgba, singleFreqRgba);
            require(guardDiff > 0.0005,
                    "Dual-frequency Undercoat+Guard Hair did not visibly differentiate fur shading (guardDiff=" +
                    std::to_string(guardDiff) + ")");

            return RHITestResult::pass(
                "validated Shell-Fur M1 Bindless maps (3 textures, mapDiff=" + std::to_string(mapDiff) +
                "), World VSM shadows (maxDiff=" + std::to_string(maxVsmChanDiff) +
                ", shadowedPixels=" + std::to_string(vsmChangedPixels) +
                "), VSM fuzzy fur caster (maxDarken=" + std::to_string(maxFurShadowDarken) +
                ", darkenedPx=" + std::to_string(furShadowDarkenedPx) +
                "), GuardHair(diff=" + std::to_string(guardDiff) +
                "), and Lumen Translucency GI (lumenDiff=" + std::to_string(lumenDiff) +
                ", luma=" + std::to_string(lumaTextured) + ")");
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

class ShellFurM2LodFinsDynamicsAndPerfTest final : public RHITest {
public:
    ShellFurM2LodFinsDynamicsAndPerfTest()
    {
        name = "shell_fur_m2_lod_fins_dynamics_and_perf";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& msg) {
                if (!ok) { throw std::runtime_error(msg); }
            };

            auto setCameraDistance = [](RenderGraph& graph, float eyeZ) {
                if (auto* vb = graph.findNode("VBuffer")) {
                    vb->properties["camera"]["eye"] = nlohmann::json::array({0.0f, 1.05f, eyeZ});
                    vb->properties["camera"]["center"] = nlohmann::json::array({-0.04f, 1.02f, -0.05f});
                }
            };

            auto extractPassGpuMs = [](const RenderGraphExecutionStats& stats, const char* passName) -> double {
                for (const auto& node : stats.nodes) {
                    if (node.name == passName && node.gpuTimingAvailable) {
                        return node.gpuMilliseconds;
                    }
                }
                return -1.0;
            };

            auto computeDiffStats = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                                       int& outMaxDiff, size_t& outChangedOver8) {
                double diffSum = 0.0;
                outMaxDiff = 0;
                outChangedOver8 = 0;
                const size_t n = std::min(a.size(), b.size());
                size_t pixels = 0;
                for (size_t i = 0; i + 3 < n; i += 4u) {
                    const int dr = std::abs(int(a[i + 0]) - int(b[i + 0]));
                    const int dg = std::abs(int(a[i + 1]) - int(b[i + 1]));
                    const int db = std::abs(int(a[i + 2]) - int(b[i + 2]));
                    const int d = std::max({dr, dg, db});
                    outMaxDiff = std::max(outMaxDiff, d);
                    if (d >= 8) { ++outChangedOver8; }
                    diffSum += (dr + dg + db) / (3.0 * 255.0);
                    ++pixels;
                }
                return pixels > 0 ? diffSum / double(pixels) : 0.0;
            };

            // ================================================================
            // Part A: Grazing-Angle Silhouette Fins (Fins ON vs OFF vs FinsOnly)
            // ================================================================
            constexpr uint32_t kFinW = 640;
            constexpr uint32_t kFinH = 480;
            auto renderFinsVariant = [&](bool enableFins, const char* debugView, const char* pngName,
                                         std::vector<uint8_t>& outRgba, ShellFurGPUStats& outStats) {
                std::string log;
                RenderSampleLoadResult sample;
                require(loadBuiltInRenderSample("shell-fur-compare-lookdev", sample, log),
                        "Load shell-fur-compare-lookdev failed: " + log);
                setCameraDistance(sample.graph, 2.65f);
                for (const char* name : {"FurVis", "FurBlend"}) {
                    auto* node = sample.graph.findNode(name);
                    require(node != nullptr, std::string("Missing node ") + name);
                    node->properties["furLength"] = 0.068f;
                    node->properties["shellCount"] = 28;
                    node->properties["enableFins"] = enableFins;
                    node->properties["finGrazingThreshold"] = 0.45f;
                    node->properties["finOpacity"] = 0.90f;
                    node->properties["debugView"] = debugView;
                }
                if (auto* fv = sample.graph.findNode("FurVis")) {
                    fv->properties["collectGpuStats"] = true;
                }
                if (auto* fl = sample.graph.findNode("FurLit")) {
                    fl->properties["debugView"] = (std::string(debugView) == "finsOnly") ? "shaded" : debugView;
                }

                scene::SceneDocument doc;
                require(doc.load(sample.desc.scenePath), "Failed to load scene: " + sample.desc.scenePath);

                RenderGraphPreviewRenderer preview;
                require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                            {.initialDecodeTimeoutMilliseconds = 15000}, log), log);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                        "Initialize preview for M2 Fins test failed");
                preview.setRawReadbackEnabled(true);
                preview.bindRuntimeScene(&doc);
                preview.setEnvironment(doc.environment());
                preview.setWorldEnvironment(doc.worldEnvironment());
                preview.setLighting(doc.lighting());

                for (int f = 0; f < 4; ++f) {
                    require(bool(preview.render(sample.graph, kFinW, kFinH, sample.desc.previewOutput)),
                            std::string("M2 Fins render failed: ") + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                }
                if (auto* dev = preview.device()) {
                    require(bool(dev->waitIdle()), "Device waitIdle failed");
                }

                const auto* furSub = preview.subsystemHost()->get<ShellFurSubsystem>();
                require(furSub != nullptr && furSub->snapshot().valid(), "ShellFurSubsystem invalid");
                require(furSub->snapshot().finClusterCount > 0u && furSub->snapshot().finEdgeCount > 0u,
                        "ShellFurSubsystem did not build deduplicated fin edges/clusters");
                outStats = furSub->readLastGpuStats();

                const auto& rawBytes = preview.readbackBytes();
                require(rawBytes.size() == size_t(kFinW) * kFinH * 4u, "Unexpected Fins RGBA8 readback size");
                const auto* bytes = reinterpret_cast<const uint8_t*>(rawBytes.data());
                outRgba.assign(bytes, bytes + rawBytes.size());

                if (pngName != nullptr) {
                    const auto pngPath = context.outputDirectory / pngName;
                    require(stbi_write_png(pngPath.string().c_str(), int(kFinW), int(kFinH), 4,
                                           bytes, int(kFinW * 4u)) != 0,
                            "Failed to write " + pngPath.string());
                }
            };

            std::vector<uint8_t> finsOnRgba, finsOffRgba, finsOnlyRgba;
            ShellFurGPUStats finsOnStats{}, finsOffStats{}, finsOnlyStats{};
            renderFinsVariant(true, "shaded", "shell_fur_m2_fins_on.png", finsOnRgba, finsOnStats);
            renderFinsVariant(false, "shaded", "shell_fur_m2_fins_off.png", finsOffRgba, finsOffStats);
            renderFinsVariant(true, "finsOnly", "shell_fur_m2_fins_only.png", finsOnlyRgba, finsOnlyStats);

            require(finsOnStats.emittedFinEdges > 100u,
                    "Expected grazing Silhouette Fins to emit >100 active edges, got " +
                    std::to_string(finsOnStats.emittedFinEdges));
            require(finsOffStats.emittedFinEdges == 0u,
                    "Expected 0 fin edges when enableFins=false, got " + std::to_string(finsOffStats.emittedFinEdges));

            int maxFinDiff = 0;
            size_t finChangedPixels = 0;
            const double finMeanDiff = computeDiffStats(finsOnRgba, finsOffRgba, maxFinDiff, finChangedPixels);
            require(maxFinDiff >= 25 && finChangedPixels >= 200u,
                    "Silhouette Fins did not visibly enhance grazing contours (meanDiff=" +
                    std::to_string(finMeanDiff) + ", maxDiff=" + std::to_string(maxFinDiff) +
                    ", changedPixels=" + std::to_string(finChangedPixels) + ")");

            // ================================================================
            // Part B: Screen-Space Adaptive Shell LOD + 1280x720 GPU Pass Timings
            // ================================================================
            constexpr uint32_t kBenchW = 1280;
            constexpr uint32_t kBenchH = 720;
            struct LodPerfSample {
                ShellFurGPUStats stats{};
                double furVisMs = -1.0;
                double furLitMs = -1.0;
                double furBlendMs = -1.0;
            };
            auto benchmarkAtDistance = [&](float eyeZ, const char* pngName) -> LodPerfSample {
                std::string log;
                RenderSampleLoadResult sample;
                require(loadBuiltInRenderSample("shell-fur-compare-lookdev", sample, log),
                        "Load shell-fur-compare-lookdev for LOD benchmark failed: " + log);
                setCameraDistance(sample.graph, eyeZ);
                for (const char* name : {"FurVis", "FurBlend"}) {
                    auto* node = sample.graph.findNode(name);
                    require(node != nullptr, std::string("Missing node ") + name);
                    node->properties["shellCount"] = 32;
                    node->properties["furLength"] = 0.060f;
                    node->properties["enableAdaptiveLod"] = true;
                    node->properties["lodFullScreenPixels"] = 20.0f;
                    node->properties["lodCullScreenPixels"] = 0.45f;
                    node->properties["enableFins"] = true;
                }
                sample.graph.findNode("FurVis")->properties["collectGpuStats"] = true;

                scene::SceneDocument doc;
                require(doc.load(sample.desc.scenePath), "Failed to load scene for LOD benchmark");

                RenderGraphPreviewRenderer preview;
                require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                            {.initialDecodeTimeoutMilliseconds = 15000}, log), log);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                        "Initialize preview for LOD benchmark failed");
                preview.setRawReadbackEnabled(pngName != nullptr);
                preview.bindRuntimeScene(&doc);
                preview.setEnvironment(doc.environment());
                preview.setWorldEnvironment(doc.worldEnvironment());
                preview.setLighting(doc.lighting());

                // Warm up shaders & caches, then collect steady-state GPU timings across 5 frames.
                for (int f = 0; f < 6; ++f) {
                    require(bool(preview.render(sample.graph, kBenchW, kBenchH, sample.desc.previewOutput)),
                            std::string("M2 LOD benchmark render failed: ") + preview.lastLog());
                }
                if (auto* dev = preview.device()) {
                    require(bool(dev->waitIdle()), "Device waitIdle failed");
                }

                LodPerfSample out{};
                const auto* furSub = preview.subsystemHost()->get<ShellFurSubsystem>();
                require(furSub != nullptr && furSub->snapshot().valid(), "ShellFurSubsystem invalid in LOD benchmark");
                out.stats = furSub->readLastGpuStats();

                auto completed = preview.collectCompletedGpuExecutionStats();
                if (completed && !completed->empty()) {
                    const auto& lastStats = completed->back();
                    out.furVisMs = extractPassGpuMs(lastStats, "FurVis");
                    out.furLitMs = extractPassGpuMs(lastStats, "FurLit");
                    out.furBlendMs = extractPassGpuMs(lastStats, "FurBlend");
                } else {
                    const auto& lastStats = preview.executionStats();
                    out.furVisMs = extractPassGpuMs(lastStats, "FurVis");
                    out.furLitMs = extractPassGpuMs(lastStats, "FurLit");
                    out.furBlendMs = extractPassGpuMs(lastStats, "FurBlend");
                }

                if (pngName != nullptr) {
                    const auto& rawBytes = preview.readbackBytes();
                    require(rawBytes.size() == size_t(kBenchW) * kBenchH * 4u, "Unexpected LOD capture size");
                    const auto pngPath = context.outputDirectory / pngName;
                    require(stbi_write_png(pngPath.string().c_str(), int(kBenchW), int(kBenchH), 4,
                                           reinterpret_cast<const uint8_t*>(rawBytes.data()), int(kBenchW * 4u)) != 0,
                            "Failed to write " + pngPath.string());
                }
                return out;
            };

            const LodPerfSample nearPerf = benchmarkAtDistance(2.55f, nullptr);
            const LodPerfSample midPerf = benchmarkAtDistance(6.50f, nullptr);
            const LodPerfSample farPerf = benchmarkAtDistance(16.0f, "shell_fur_m2_lod_far.png");

            require(nearPerf.stats.emittedShellMeshGroups > midPerf.stats.emittedShellMeshGroups &&
                    midPerf.stats.emittedShellMeshGroups > farPerf.stats.emittedShellMeshGroups &&
                    farPerf.stats.emittedShellMeshGroups > 0u,
                    "Adaptive LOD did not monotonically reduce emitted shell mesh groups with distance: near=" +
                    std::to_string(nearPerf.stats.emittedShellMeshGroups) + ", mid=" +
                    std::to_string(midPerf.stats.emittedShellMeshGroups) + ", far=" +
                    std::to_string(farPerf.stats.emittedShellMeshGroups));
            require(double(farPerf.stats.emittedShellMeshGroups) < double(nearPerf.stats.emittedShellMeshGroups) * 0.65,
                    "Adaptive LOD far reduction was too small (<35% savings)");

            // ================================================================
            // Part C: Wind + Damped-Spring Inertial Lag Physics & Settling
            // ================================================================
            {
                std::string log;
                RenderSampleLoadResult sample;
                require(loadBuiltInRenderSample("shell-fur-compare-lookdev", sample, log),
                        "Load shell-fur-compare-lookdev for dynamics test failed: " + log);
                for (const char* name : {"FurVis", "FurBlend"}) {
                    auto* node = sample.graph.findNode(name);
                    require(node != nullptr, std::string("Missing node ") + name);
                    node->properties["overrideParameters"] = false;
                    node->properties["autoAttachPrimaryMesh"] = false;
                }

                scene::SceneDocument doc;
                require(doc.load(sample.desc.scenePath), "Failed to load scene for dynamics test");

                scene::ShellFurInstance fur;
                fur.id = 1u;
                fur.name = "DynamicWindCoat";
                fur.attachedRenderNode = 0;
                fur.shellCount = 28u;
                fur.furLength = 0.068f;
                fur.strandDensity = 240.0f;
                fur.combStrength = 0.30f;
                fur.windDirection = float3(1.0f, 0.12f, 0.15f);
                fur.windStrength = 0.035f;
                fur.windFrequency = 2.4f;
                fur.windTurbulence = 0.75f;
                fur.stiffness = 22.0f;
                fur.damping = 5.5f;
                fur.inertiaScale = 1.6f;
                fur.maxDisplacement = 0.90f;
                fur.enableFins = true;
                require(doc.setShellFurInstance(fur), "setShellFurInstance failed for dynamics test");

                RenderGraphPreviewRenderer preview;
                require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                            {.initialDecodeTimeoutMilliseconds = 15000}, log), log);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                        "Initialize preview for dynamics test failed");
                preview.setRawReadbackEnabled(true);
                preview.bindRuntimeScene(&doc);
                preview.setEnvironment(doc.environment());
                preview.setWorldEnvironment(doc.worldEnvironment());
                preview.setLighting(doc.lighting());

                std::vector<float4x4> baseTransforms;
                baseTransforms.reserve(doc.renderNodes().size());
                for (const auto& rn : doc.renderNodes()) {
                    baseTransforms.push_back(rn.worldMatrix);
                }
                auto setAllNodesOffsetX = [&](float dx) {
                    for (size_t ni = 0; ni < baseTransforms.size(); ++ni) {
                        float4x4 m = baseTransforms[ni];
                        m.a03 += dx;
                        require(doc.setRenderNodeWorldTransform(int32_t(ni), m), "setRenderNodeWorldTransform failed");
                    }
                };

                // Phase 1: Accelerate Shaderball in +X under wind -> fur bends visibly with inertial lag + wind.
                float peakLagMag = 0.0f;
                std::vector<uint8_t> peakRgba;
                for (int f = 0; f < 8; ++f) {
                    if (f >= 2) {
                        const float dx = 0.032f * float(f - 1) * float(f - 1) * 0.25f;
                        setAllNodesOffsetX(dx);
                    }
                    require(bool(preview.render(sample.graph, kFinW, kFinH, sample.desc.previewOutput)),
                            std::string("Dynamics accel render failed: ") + preview.lastLog());
                    const auto* furSub = preview.subsystemHost()->get<ShellFurSubsystem>();
                    const auto* dyn = furSub != nullptr ? furSub->dynamicsState(1u) : nullptr;
                    require(dyn != nullptr && dyn->initialized, "Dynamics state not initialized");
                    const float mag = std::sqrt(
                        dyn->springOffset.x * dyn->springOffset.x +
                        dyn->springOffset.y * dyn->springOffset.y +
                        dyn->springOffset.z * dyn->springOffset.z);
                    if (mag > peakLagMag) {
                        peakLagMag = mag;
                        const auto& rawBytes = preview.readbackBytes();
                        peakRgba.assign(reinterpret_cast<const uint8_t*>(rawBytes.data()),
                                        reinterpret_cast<const uint8_t*>(rawBytes.data()) + rawBytes.size());
                    }
                }
                require(peakLagMag > 0.008f,
                        "Expected strong spring lag/wind displacement (>0.008m), got " + std::to_string(peakLagMag));

                // Save peak wind + inertial deflection capture for visual inspection.
                if (!peakRgba.empty()) {
                    const auto pngPath = context.outputDirectory / "shell_fur_m2_wind_inertia.png";
                    require(stbi_write_png(pngPath.string().c_str(), int(kFinW), int(kFinH), 4,
                                           peakRgba.data(), int(kFinW * 4u)) != 0,
                            "Failed to write " + pngPath.string());
                }

                // Phase 2: Stop motion and zero wind -> damped spring settles cleanly after braking impulse.
                fur.windStrength = 0.0f;
                require(doc.setShellFurInstance(fur), "Failed to zero wind for damping settle check");
                float brakePeakMag = peakLagMag;
                float settledMag = peakLagMag;
                for (int f = 0; f < 36; ++f) {
                    require(bool(preview.render(sample.graph, kFinW, kFinH, sample.desc.previewOutput)),
                            std::string("Dynamics settle render failed: ") + preview.lastLog());
                    const auto* furSub = preview.subsystemHost()->get<ShellFurSubsystem>();
                    const auto* dyn = furSub != nullptr ? furSub->dynamicsState(1u) : nullptr;
                    require(dyn != nullptr && dyn->initialized, "Dynamics state lost during settle");
                    const float mag = std::sqrt(
                        dyn->springOffset.x * dyn->springOffset.x +
                        dyn->springOffset.y * dyn->springOffset.y +
                        dyn->springOffset.z * dyn->springOffset.z);
                    if (f < 4) { brakePeakMag = std::max(brakePeakMag, mag); }
                    settledMag = mag;
                }
                require(settledMag < brakePeakMag * 0.35f,
                        "Damped spring did not settle cleanly after stopping (peak=" +
                        std::to_string(brakePeakMag) + ", settled=" + std::to_string(settledMag) + ")");
            }

            std::string summary =
                "validated Shell-Fur M2: Fins(edges=" + std::to_string(finsOnStats.emittedFinEdges) +
                ", maxDiff=" + std::to_string(maxFinDiff) + ", changedPx=" + std::to_string(finChangedPixels) +
                "), AdaptiveLOD(meshGroups near=" + std::to_string(nearPerf.stats.emittedShellMeshGroups) +
                " -> mid=" + std::to_string(midPerf.stats.emittedShellMeshGroups) +
                " -> far=" + std::to_string(farPerf.stats.emittedShellMeshGroups) +
                "), 720p GPU ms Near(Vis=" + std::to_string(nearPerf.furVisMs) +
                ", Lit=" + std::to_string(nearPerf.furLitMs) +
                ", Blend=" + std::to_string(nearPerf.furBlendMs) +
                ") Far(Vis=" + std::to_string(farPerf.furVisMs) +
                ", Lit=" + std::to_string(farPerf.furLitMs) +
                ", Blend=" + std::to_string(farPerf.furBlendMs) + ")";
            spdlog::info("[ShellFurM2] {}", summary);
            return RHITestResult::pass(summary);
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

class ShellFurM25CullingProxyBenchmarkTest final : public RHITest {
public:
    ShellFurM25CullingProxyBenchmarkTest()
    {
        name = "shell_fur_m25_culling_proxy_benchmark";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        if (const char* enabled = std::getenv("METALLIC_RUN_BENCHMARKS");
            enabled == nullptr || std::string_view(enabled) != "1") {
            return RHITestResult::skip("Manual benchmark: set METALLIC_RUN_BENCHMARKS=1");
        }
        try {
            auto require = [](bool ok, const std::string& msg) {
                if (!ok) { throw std::runtime_error(msg); }
            };

            struct PerfResult {
                uint32_t sourceTris = 0;
                uint32_t proxyTris = 0;
                uint32_t clusterCount = 0;
                uint32_t finClusterCount = 0;
                ShellFurGPUStats stats{};
                double furVisMs = -1.0;
                double furLitMs = -1.0;
                double furBlendMs = -1.0;
                double meanLuma = 0.0;
                std::vector<uint8_t> rgba;
            };

            auto extractPassGpuMs = [](const RenderGraphExecutionStats& stats, const char* passName) -> double {
                for (const auto& node : stats.nodes) {
                    if (node.name == passName && node.gpuTimingAvailable) {
                        return node.gpuMilliseconds;
                    }
                }
                return -1.0;
            };

            auto robustGpuMs = [](std::vector<double> vals) -> double {
                vals.erase(std::remove_if(vals.begin(), vals.end(), [](double v) { return v < 0.0; }), vals.end());
                if (vals.empty()) { return -1.0; }
                std::sort(vals.begin(), vals.end());
                // Use 25th-percentile sample (2nd-lowest of 6+) to reject transient OS/WDDM preemption spikes.
                return vals[vals.size() / 4u];
            };

            auto runConfig = [&](uint32_t width, uint32_t height,
                                 bool enableProxy, uint32_t proxyTris,
                                 bool enableNormalCone, bool enableHzb,
                                 const char* pngName) -> PerfResult {
                std::string log;
                RenderSampleLoadResult sample;
                require(loadBuiltInRenderSample("shell-fur-compare-lookdev", sample, log),
                        "Load shell-fur-compare-lookdev failed: " + log);
                if (auto* vb = sample.graph.findNode("VBuffer")) {
                    vb->properties["camera"]["eye"] = nlohmann::json::array({0.0f, 1.05f, 2.55f});
                    vb->properties["camera"]["center"] = nlohmann::json::array({-0.04f, 1.02f, -0.05f});
                }
                for (const char* name : {"FurVis", "FurBlend"}) {
                    auto* node = sample.graph.findNode(name);
                    require(node != nullptr, std::string("Missing node ") + name);
                    node->properties["shellCount"] = 32;
                    node->properties["furLength"] = 0.060f;
                    node->properties["enableAdaptiveLod"] = true;
                    node->properties["lodFullScreenPixels"] = 20.0f;
                    node->properties["enableFins"] = true;
                    node->properties["enableProxySimplification"] = enableProxy;
                    node->properties["proxyTargetTriangles"] = int(proxyTris);
                    node->properties["proxyMaxError"] = 0.015f;
                    node->properties["enableNormalConeCull"] = enableNormalCone;
                    node->properties["enableHzbCull"] = enableHzb;
                    node->properties["useIndirectPreCull"] = (enableProxy || enableNormalCone || enableHzb);
                }
                // Collect GPU stats on FurVis on the last frame only? Keeping collectGpuStats=false during timed frames
                // avoids extra readback transfer barriers skewing GPU timing, then run 1 final frame with collectGpuStats=true!
                sample.graph.findNode("FurVis")->properties["collectGpuStats"] = false;

                scene::SceneDocument doc;
                require(doc.load(sample.desc.scenePath), "Failed to load scene: " + sample.desc.scenePath);

                RenderGraphPreviewRenderer preview;
                require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                            {.initialDecodeTimeoutMilliseconds = 15000}, log), log);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                        "Initialize preview for M2.5 benchmark failed");
                preview.setRawReadbackEnabled(pngName != nullptr);
                preview.bindRuntimeScene(&doc);
                preview.setEnvironment(doc.environment());
                preview.setWorldEnvironment(doc.worldEnvironment());
                preview.setLighting(doc.lighting());

                // 4 warm-up frames (builds HZB history & settles VRAM/boost clocks) + 6 steady-state timed frames.
                std::vector<double> visSamples, litSamples, blendSamples;
                for (int f = 0; f < 10; ++f) {
                    require(bool(preview.render(sample.graph, width, height, sample.desc.previewOutput)),
                            std::string("M2.5 benchmark render failed: ") + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                    if (f >= 4) {
                        if (auto completed = preview.collectCompletedGpuExecutionStats(); completed) {
                            for (const auto& st : *completed) {
                                visSamples.push_back(extractPassGpuMs(st, "FurVis"));
                                litSamples.push_back(extractPassGpuMs(st, "FurLit"));
                                blendSamples.push_back(extractPassGpuMs(st, "FurBlend"));
                            }
                        }
                    }
                }
                if (auto* dev = preview.device()) {
                    require(bool(dev->waitIdle()), "Device waitIdle failed");
                }
                if (auto completed = preview.collectCompletedGpuExecutionStats(); completed) {
                    for (const auto& st : *completed) {
                        visSamples.push_back(extractPassGpuMs(st, "FurVis"));
                        litSamples.push_back(extractPassGpuMs(st, "FurLit"));
                        blendSamples.push_back(extractPassGpuMs(st, "FurBlend"));
                    }
                }

                PerfResult out{};
                out.furVisMs = robustGpuMs(visSamples);
                out.furLitMs = robustGpuMs(litSamples);
                out.furBlendMs = robustGpuMs(blendSamples);
                if (out.furVisMs < 0.0) {
                    const auto& st = preview.executionStats();
                    out.furVisMs = extractPassGpuMs(st, "FurVis");
                    out.furLitMs = extractPassGpuMs(st, "FurLit");
                    out.furBlendMs = extractPassGpuMs(st, "FurBlend");
                }

                if (pngName != nullptr) {
                    const auto& rawBytes = preview.readbackBytes();
                    require(rawBytes.size() == size_t(width) * height * 4u, "Unexpected M2.5 capture size");
                    const auto* bytes = reinterpret_cast<const uint8_t*>(rawBytes.data());
                    out.rgba.assign(bytes, bytes + rawBytes.size());
                    double lumaSum = 0.0;
                    for (size_t i = 0; i < rawBytes.size(); i += 4u) {
                        lumaSum += (0.2126 * bytes[i + 0] + 0.7152 * bytes[i + 1] + 0.0722 * bytes[i + 2]) / 255.0;
                    }
                    out.meanLuma = lumaSum / double(width * height);
                    const auto pngPath = context.outputDirectory / pngName;
                    require(stbi_write_png(pngPath.string().c_str(), int(width), int(height), 4,
                                           bytes, int(width * 4u)) != 0,
                            "Failed to write " + pngPath.string());
                }

                // Run 2 diagnostic frames with collectGpuStats=true: frame 1 rebuilds HZB after graph recompile,
                // frame 2 reads both Normal-Cone and Previous-Frame HZB culling counters cleanly.
                sample.graph.findNode("FurVis")->properties["collectGpuStats"] = true;
                sample.graph.markDirty();
                for (int sf = 0; sf < 2; ++sf) {
                    require(bool(preview.render(sample.graph, width, height, sample.desc.previewOutput)),
                            std::string("M2.5 stats frame failed: ") + preview.lastLog());
                }
                if (auto* dev = preview.device()) {
                    require(bool(dev->waitIdle()), "Device waitIdle failed");
                }

                const auto* furSub = preview.subsystemHost()->get<ShellFurSubsystem>();
                require(furSub != nullptr && furSub->snapshot().valid(), "ShellFurSubsystem invalid");
                out.sourceTris = furSub->snapshot().sourceTriangleCount;
                out.proxyTris = furSub->snapshot().proxyTriangleCount;
                out.clusterCount = furSub->snapshot().clusterCount;
                out.finClusterCount = furSub->snapshot().finClusterCount;
                out.stats = furSub->readLastGpuStats();
                return out;
            };

            // 720p (1280x720) Before vs Culling-Only vs Full M2.5 Optimization
            const PerfResult base720 = runConfig(1280, 720, false, 16000, false, false, "shell_fur_m25_baseline_720p.png");
            const PerfResult cull720 = runConfig(1280, 720, false, 16000, true, true, nullptr);
            const PerfResult opt720  = runConfig(1280, 720, true, 16000, true, true, "shell_fur_m25_optimized_720p.png");

            // 1440p (2560x1440) Before vs Full M2.5 Optimization
            const PerfResult base1440 = runConfig(2560, 1440, false, 16000, false, false, nullptr);
            const PerfResult opt1440  = runConfig(2560, 1440, true, 16000, true, true, nullptr);

            auto logPerf = [](const char* tag, const PerfResult& r) {
                spdlog::info(
                    "[ShellFurM25-Diag] {}: tris {}->{}, clusters={}, finClusters={}, emittedMG={}, "
                    "frustLodCull={}, ncCull={}, hzbCull={}, finCull={}, emittedFins={}, "
                    "gpuMs(Vis={:.3f}, Lit={:.3f}, Blend={:.3f}), luma={:.4f}",
                    tag, r.sourceTris, r.proxyTris, r.clusterCount, r.finClusterCount,
                    r.stats.emittedShellMeshGroups, r.stats.frustumLodCulledClusters,
                    r.stats.normalConeCulledClusters, r.stats.hzbCulledClusters,
                    r.stats.culledFinClusters, r.stats.emittedFinEdges,
                    r.furVisMs, r.furLitMs, r.furBlendMs, r.meanLuma);
            };
            logPerf("Base720 ", base720);
            logPerf("Cull720 ", cull720);
            logPerf("Opt720  ", opt720);
            logPerf("Base1440", base1440);
            logPerf("Opt1440 ", opt1440);

            // Verify high-density base-mesh proxy simplification reduced triangles cleanly.
            require(base720.sourceTris > 50000u && base720.proxyTris == base720.sourceTris,
                    "Expected baseline to keep full source mesh triangles");
            require(opt720.proxyTris <= 18000u && opt720.proxyTris < base720.sourceTris / 4u,
                    "Proxy simplification did not reduce 88K mesh to <=18K triangles: got " +
                    std::to_string(opt720.proxyTris));

            // Verify Normal-Cone Backface Culling & Current-Frame OpaqueDepth HZB Occlusion Culling actively reject clusters on GPU.
            require(cull720.stats.normalConeCulledClusters > 50u,
                    "Expected Normal-Cone culling to reject >50 back-facing clusters, got " +
                    std::to_string(cull720.stats.normalConeCulledClusters));
            require(cull720.stats.hzbCulledClusters >= 15u,
                    "Expected Current-Frame HZB culling to reject >=15 fully occluded clusters, got " +
                    std::to_string(cull720.stats.hzbCulledClusters));
            require(opt720.stats.normalConeCulledClusters > 10u,
                    "Expected Normal-Cone culling active on proxy meshlets");
            require(opt720.stats.emittedShellMeshGroups < base720.stats.emittedShellMeshGroups / 4u,
                    "Expected >4x reduction in emitted shell mesh groups: base=" +
                    std::to_string(base720.stats.emittedShellMeshGroups) + ", opt=" +
                    std::to_string(opt720.stats.emittedShellMeshGroups));

            // Verify visual parity between 88K uncull baseline and 16K proxy + Normal-Cone + HZB optimized render.
            double diffSum = 0.0;
            size_t pixels = 0;
            for (size_t i = 0; i + 3 < std::min(base720.rgba.size(), opt720.rgba.size()); i += 4u) {
                diffSum += (std::abs(int(base720.rgba[i + 0]) - int(opt720.rgba[i + 0])) +
                            std::abs(int(base720.rgba[i + 1]) - int(opt720.rgba[i + 1])) +
                            std::abs(int(base720.rgba[i + 2]) - int(opt720.rgba[i + 2]))) / (3.0 * 255.0);
                ++pixels;
            }
            const double visualDiff = pixels > 0 ? diffSum / double(pixels) : 1.0;
            require(std::abs(base720.meanLuma - opt720.meanLuma) < 0.03,
                    "Optimized render luminance drifted from baseline: base=" +
                    std::to_string(base720.meanLuma) + ", opt=" + std::to_string(opt720.meanLuma));
            require(visualDiff < 0.05,
                    "Optimized render diverged visually from baseline (meanAbsRgbDiff=" +
                    std::to_string(visualDiff) + ")");

            // Verify real GPU speedup on both 720p and 1440p (when GPU timestamps are available).
            const double baseDef720 = base720.furVisMs + std::max(base720.furLitMs, 0.0);
            const double cullDef720 = cull720.furVisMs + std::max(cull720.furLitMs, 0.0);
            const double optDef720  = opt720.furVisMs  + std::max(opt720.furLitMs, 0.0);
            const double baseDef1440 = base1440.furVisMs + std::max(base1440.furLitMs, 0.0);
            const double optDef1440  = opt1440.furVisMs  + std::max(opt1440.furLitMs, 0.0);

            require(cull720.stats.emittedShellMeshGroups < (base720.stats.emittedShellMeshGroups * 80u) / 100u,
                    "Expected >=20% mesh-group reduction from Normal-Cone + HZB culling alone: base=" +
                    std::to_string(base720.stats.emittedShellMeshGroups) + ", cull=" +
                    std::to_string(cull720.stats.emittedShellMeshGroups));
            if (base720.furVisMs > 0.0 && opt720.furVisMs > 0.0) {
                require(cull720.furVisMs < base720.furVisMs,
                        "Expected Normal-Cone + Prev-HZB culling alone to speed up 720p FurVis: base=" +
                        std::to_string(base720.furVisMs) + "ms, cull=" + std::to_string(cull720.furVisMs) + "ms");
                require(opt720.furVisMs < base720.furVisMs * 0.75,
                        "Expected >=25% FurVis GPU speedup at 720p from proxy+culling: base=" +
                        std::to_string(base720.furVisMs) + "ms, opt=" + std::to_string(opt720.furVisMs) + "ms");
                require(opt720.furVisMs < 3.0,
                        "Expected optimized 720p FurVis under 3.0ms (down from 11.35ms M2 baseline), got " +
                        std::to_string(opt720.furVisMs) + "ms");
                require(opt720.furBlendMs < base720.furBlendMs * 0.80 && opt720.furBlendMs < 5.5,
                        "Expected >=20% Blend GPU speedup at 720p and <5.5ms: base=" +
                        std::to_string(base720.furBlendMs) + "ms, opt=" + std::to_string(opt720.furBlendMs) + "ms");
            }
            if (base1440.furVisMs > 0.0 && opt1440.furVisMs > 0.0) {
                require(opt1440.furVisMs < base1440.furVisMs * 0.85 && opt1440.furVisMs < 7.5,
                        "Expected >=15% FurVis GPU speedup at 1440p and <7.5ms: base=" +
                        std::to_string(base1440.furVisMs) + "ms, opt=" + std::to_string(opt1440.furVisMs) + "ms");
                require(opt1440.furBlendMs < base1440.furBlendMs * 0.88,
                        "Expected >=12% Blend GPU speedup at 1440p: base=" +
                        std::to_string(base1440.furBlendMs) + "ms, opt=" + std::to_string(opt1440.furBlendMs) + "ms");
            }

            std::string summary =
                "M2.5 Perf Benchmark: Proxy(" + std::to_string(base720.sourceTris) + "->" + std::to_string(opt720.proxyTris) +
                " tris, clusters " + std::to_string(base720.clusterCount) + "->" + std::to_string(opt720.clusterCount) +
                "), Cull88K(NC=" + std::to_string(cull720.stats.normalConeCulledClusters) +
                ", HZB=" + std::to_string(cull720.stats.hzbCulledClusters) +
                ", FinCull=" + std::to_string(cull720.stats.culledFinClusters) +
                "), Opt16K(NC=" + std::to_string(opt720.stats.normalConeCulledClusters) +
                ", HZB=" + std::to_string(opt720.stats.hzbCulledClusters) +
                ", meshGroups " + std::to_string(base720.stats.emittedShellMeshGroups) + "->" +
                std::to_string(opt720.stats.emittedShellMeshGroups) +
                ", visualDiff=" + std::to_string(visualDiff) +
                "), 720p ms Base(Vis=" + std::to_string(base720.furVisMs) + ", Lit=" + std::to_string(base720.furLitMs) +
                ", Blend=" + std::to_string(base720.furBlendMs) +
                ") CullOnly(Vis=" + std::to_string(cull720.furVisMs) + ", Lit=" + std::to_string(cull720.furLitMs) +
                ", Blend=" + std::to_string(cull720.furBlendMs) +
                ") FullOpt(Vis=" + std::to_string(opt720.furVisMs) + ", Lit=" + std::to_string(opt720.furLitMs) +
                ", Blend=" + std::to_string(opt720.furBlendMs) +
                "), 1440p ms Base(Vis=" + std::to_string(base1440.furVisMs) + ", Lit=" + std::to_string(base1440.furLitMs) +
                ", Blend=" + std::to_string(base1440.furBlendMs) +
                ") FullOpt(Vis=" + std::to_string(opt1440.furVisMs) + ", Lit=" + std::to_string(opt1440.furLitMs) +
                ", Blend=" + std::to_string(opt1440.furBlendMs) + ")";
            spdlog::info("[ShellFurM25] {}", summary);
            return RHITestResult::pass(summary);
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

class ShellFurProxyIndirectAndDeferredRegressionTest final : public RHITest {
public:
    ShellFurProxyIndirectAndDeferredRegressionTest()
    {
        name = "shell_fur_proxy_indirect_and_deferred_regression";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto require = [](bool ok, const std::string& msg) {
                if (!ok) { throw std::runtime_error(msg); }
            };

            constexpr uint32_t kWidth = 640;
            constexpr uint32_t kHeight = 480;

            struct RunOutput {
                uint32_t sourceTris = 0;
                uint32_t proxyTris = 0;
                float proxyBiasLocal = 0.0f;
                ShellFurGPUStats gpuStats{};
                ShellFurOverdrawStats deferredOverdraw{};
                ShellFurOverdrawStats blendOverdraw{};
                double leftMeanLuma = 0.0;
                double rightMeanLuma = 0.0;
                std::vector<uint8_t> rgba;
            };

            auto runVariant = [&](bool enableProxy, float proxyMaxError, bool useIndirect,
                                  bool hybridCoreBlend, const char* debugView, bool collectOverdraw) -> RunOutput {
                std::string log;
                RenderSampleLoadResult sample;
                require(loadBuiltInRenderSample("shell-fur-compare-lookdev", sample, log),
                        "Load shell-fur-compare-lookdev failed: " + log);
                if (auto* vb = sample.graph.findNode("VBuffer")) {
                    vb->properties["camera"]["eye"] = nlohmann::json::array({0.0f, 1.05f, 2.55f});
                    vb->properties["camera"]["center"] = nlohmann::json::array({-0.04f, 1.02f, -0.05f});
                }
                for (const char* nodeName : {"FurVis", "FurBlend"}) {
                    auto* node = sample.graph.findNode(nodeName);
                    require(node != nullptr, std::string("Missing graph node ") + nodeName);
                    node->properties["shellCount"] = 28;
                    node->properties["furLength"] = 0.060f;
                    node->properties["enableAdaptiveLod"] = true;
                    node->properties["enableFins"] = true;
                    node->properties["enableProxySimplification"] = enableProxy;
                    node->properties["proxyTargetTriangles"] = 16000;
                    node->properties["proxyMaxError"] = proxyMaxError;
                    node->properties["enableNormalConeCull"] = true;
                    node->properties["enableHzbCull"] = true;
                    node->properties["useIndirectPreCull"] = useIndirect;
                    node->properties["collectOverdrawStats"] = collectOverdraw;
                    node->properties["debugView"] = debugView;
                }
                if (auto* fb = sample.graph.findNode("FurBlend")) {
                    fb->properties["hybridCoreBlend"] = hybridCoreBlend;
                }
                if (auto* fv = sample.graph.findNode("FurVis")) {
                    fv->properties["collectGpuStats"] = true;
                }
                if (auto* fl = sample.graph.findNode("FurLit")) {
                    fl->properties["debugView"] = debugView;
                }

                scene::SceneDocument doc;
                require(doc.load(sample.desc.scenePath), "Failed to load scene: " + sample.desc.scenePath);

                RenderGraphPreviewRenderer preview;
                require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                            {.initialDecodeTimeoutMilliseconds = 15000}, log), log);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                        "Initialize preview failed for proxy/indirect/deferred regression");
                preview.setRawReadbackEnabled(true);
                preview.bindRuntimeScene(&doc);
                preview.setEnvironment(doc.environment());
                preview.setWorldEnvironment(doc.worldEnvironment());
                preview.setLighting(doc.lighting());

                for (int f = 0; f < 4; ++f) {
                    require(bool(preview.render(sample.graph, kWidth, kHeight, sample.desc.previewOutput)),
                            std::string("Render failed: ") + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                }
                if (auto* dev = preview.device()) {
                    require(bool(dev->waitIdle()), "Device waitIdle failed");
                }

                const auto* furSub = preview.subsystemHost()->get<ShellFurSubsystem>();
                require(furSub != nullptr && furSub->snapshot().valid(), "ShellFurSubsystem snapshot invalid");

                RunOutput out{};
                out.sourceTris = furSub->snapshot().sourceTriangleCount;
                out.proxyTris = furSub->snapshot().proxyTriangleCount;
                out.proxyBiasLocal = furSub->proxyBiasLocal(1u);
                out.gpuStats = furSub->readLastGpuStats();
                out.deferredOverdraw = furSub->lastDeferredOverdrawStats();
                out.blendOverdraw = furSub->lastBlendOverdrawStats();

                const auto& rawBytes = preview.readbackBytes();
                require(rawBytes.size() == size_t(kWidth) * kHeight * 4u, "Unexpected RGBA8 readback size");
                const auto* bytes = reinterpret_cast<const uint8_t*>(rawBytes.data());
                out.rgba.assign(bytes, bytes + rawBytes.size());

                double leftSum = 0.0;
                double rightSum = 0.0;
                const uint32_t halfW = kWidth / 2u;
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = 0; x < kWidth; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        const double l = (0.2126 * bytes[i + 0] + 0.7152 * bytes[i + 1] + 0.0722 * bytes[i + 2]) / 255.0;
                        if (x < halfW) { leftSum += l; }
                        else { rightSum += l; }
                    }
                }
                const double halfPixels = double(halfW) * double(kHeight);
                out.leftMeanLuma = leftSum / halfPixels;
                out.rightMeanLuma = rightSum / halfPixels;
                return out;
            };

            auto halfMeanAbsDiff = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, bool rightHalf) {
                const uint32_t halfW = kWidth / 2u;
                const uint32_t xBegin = rightHalf ? halfW : 0u;
                const uint32_t xEnd = rightHalf ? kWidth : halfW;
                double sum = 0.0;
                size_t count = 0u;
                for (uint32_t y = 0; y < kHeight; ++y) {
                    for (uint32_t x = xBegin; x < xEnd; ++x) {
                        const size_t i = (size_t(y) * kWidth + x) * 4u;
                        sum += (std::abs(int(a[i + 0]) - int(b[i + 0])) +
                                std::abs(int(a[i + 1]) - int(b[i + 1])) +
                                std::abs(int(a[i + 2]) - int(b[i + 2]))) / (3.0 * 255.0);
                        ++count;
                    }
                }
                return count > 0u ? sum / double(count) : 1.0;
            };

            // 1. Full-res Indirect vs 16K Biased Proxy (Hybrid Core+Tip vs Pure Indirect vs Direct Task->Mesh)
            const RunOutput fullIndirect    = runVariant(false, 0.015f, true,  true,  "shaded", false);
            const RunOutput proxyHybrid     = runVariant(true,  0.015f, true,  true,  "shaded", true);
            const RunOutput proxyPureInd    = runVariant(true,  0.015f, true,  false, "shaded", true);
            const RunOutput proxyDirect     = runVariant(true,  0.015f, false, false, "shaded", false);
            const RunOutput overdrawHeat    = runVariant(true,  0.015f, true,  true,  "overdraw", true);

            // A. Verify Proxy anti-penetration normal bias contract & visual parity vs full-res.
            require(fullIndirect.proxyTris == fullIndirect.sourceTris && fullIndirect.proxyBiasLocal == 0.0f,
                    "Expected zero proxyBiasLocal when proxy simplification is disabled, got " +
                    std::to_string(fullIndirect.proxyBiasLocal));
            require(proxyHybrid.proxyTris <= 18000u && proxyHybrid.proxyTris < fullIndirect.sourceTris / 4u,
                    "Expected 16K proxy simplification to reduce triangles >4x");
            require(proxyHybrid.proxyBiasLocal > 1e-5f && proxyHybrid.proxyBiasLocal <= 0.060f * 0.15f + 1e-6f,
                    "Expected positive bounded proxyBiasLocal on simplified proxy, got " +
                    std::to_string(proxyHybrid.proxyBiasLocal));

            const double proxyDiffDeferred = halfMeanAbsDiff(fullIndirect.rgba, proxyHybrid.rgba, false);
            const double proxyDiffBlend    = halfMeanAbsDiff(fullIndirect.rgba, proxyHybrid.rgba, true);
            require(proxyDiffDeferred < 0.04 && proxyDiffBlend < 0.04,
                    "Biased 16K proxy diverged from full-res reference: deferredDiff=" +
                    std::to_string(proxyDiffDeferred) + ", blendDiff=" + std::to_string(proxyDiffBlend));

            // B. Verify Compute Pre-Cull + Indirect Mesh Draw parity vs Direct Task->Mesh AND Hybrid Core+Tip parity vs Pure Blend.
            require(proxyPureInd.gpuStats.emittedShellMeshGroups > 0u,
                    "Indirect Pre-Cull emitted zero shell mesh groups");
            require(proxyPureInd.gpuStats.normalConeCulledClusters > 10u,
                    "Indirect Pre-Cull did not cull back-facing normal-cone clusters");
            const double indirectDiffDeferred = halfMeanAbsDiff(proxyPureInd.rgba, proxyDirect.rgba, false);
            const double indirectDiffBlend    = halfMeanAbsDiff(proxyPureInd.rgba, proxyDirect.rgba, true);
            require(indirectDiffDeferred < 0.03 && indirectDiffBlend < 0.03,
                    "Indirect Pre-Cull diverged from Direct Task->Mesh: deferredDiff=" +
                    std::to_string(indirectDiffDeferred) + ", blendDiff=" + std::to_string(indirectDiffBlend));
            const double hybridVsPureBlendDiff = halfMeanAbsDiff(proxyHybrid.rgba, proxyPureInd.rgba, true);
            require(hybridVsPureBlendDiff < 0.03,
                    "Hybrid Deferred-Core + Alpha-Tip diverged from Pure Alpha-Blend: diff=" +
                    std::to_string(hybridVsPureBlendDiff));

            // C. Verify Overdraw histogram readback, Hybrid Core+Tip overdraw reduction, and Deferred Early-Z reduction.
            require(proxyHybrid.deferredOverdraw.valid && proxyHybrid.deferredOverdraw.coveredPixels > 10000u &&
                    proxyHybrid.deferredOverdraw.averageOverdraw > 1.0 &&
                    proxyHybrid.deferredOverdraw.maxOverdraw >= proxyHybrid.deferredOverdraw.p99Overdraw &&
                    proxyHybrid.deferredOverdraw.p99Overdraw >= proxyHybrid.deferredOverdraw.p50Overdraw,
                    "Invalid Deferred Overdraw stats on Indirect path");
            require(proxyHybrid.blendOverdraw.valid && proxyHybrid.blendOverdraw.coveredPixels > 10000u &&
                    proxyHybrid.blendOverdraw.averageOverdraw > 1.0 &&
                    proxyHybrid.blendOverdraw.maxOverdraw >= proxyHybrid.blendOverdraw.p99Overdraw &&
                    proxyHybrid.blendOverdraw.p99Overdraw >= proxyHybrid.blendOverdraw.p50Overdraw,
                    "Invalid Hybrid Blend Overdraw stats on Indirect path");
            require(proxyPureInd.blendOverdraw.valid &&
                    proxyHybrid.blendOverdraw.averageOverdraw < proxyPureInd.blendOverdraw.averageOverdraw,
                    "Expected Hybrid Deferred-Core + Alpha-Tip overdraw (" +
                    std::to_string(proxyHybrid.blendOverdraw.averageOverdraw) +
                    ") < Pure Alpha-Blend overdraw (" +
                    std::to_string(proxyPureInd.blendOverdraw.averageOverdraw) + ")");
            require(proxyPureInd.deferredOverdraw.averageOverdraw < proxyPureInd.blendOverdraw.averageOverdraw,
                    "Expected Deferred outer-to-inner Early-Z overdraw (" +
                    std::to_string(proxyPureInd.deferredOverdraw.averageOverdraw) +
                    ") < Pure Blend overdraw (" + std::to_string(proxyPureInd.blendOverdraw.averageOverdraw) + ")");
            require(overdrawHeat.leftMeanLuma > 0.02 && overdrawHeat.rightMeanLuma > 0.02,
                    "Overdraw heatmap debugView rendered black on Deferred or Blend half");

            // D. Verify SS-FurBounce (half-res RGBA16F mip pyramid + screen-space color bounce & contact AO):
            //    raw RGBA32Sfloat HDR zero-NaN/Inf contract, active ON vs OFF delta, and Hybrid vs Pure parity.
            struct SsBounceOutput {
                std::vector<float> rgba32f;
                uint32_t nonFiniteCount = 0u;
                uint32_t negativeCount = 0u;
                float maxRgb = 0.0f;
            };
            auto runSsBounceVariant = [&](bool ssBounceEnabled, bool hybridCoreBlend) -> SsBounceOutput {
                std::string log;
                RenderSampleLoadResult sample;
                require(loadBuiltInRenderSample("shell-fur-blend-lookdev", sample, log),
                        "Load shell-fur-blend-lookdev failed: " + log);
                if (auto* vb = sample.graph.findNode("VBuffer")) {
                    vb->properties["camera"]["eye"] = nlohmann::json::array({0.0f, 1.05f, 2.55f});
                    vb->properties["camera"]["center"] = nlohmann::json::array({-0.04f, 1.02f, -0.05f});
                }
                if (auto* fb = sample.graph.findNode("FurBlend")) {
                    fb->properties["shellCount"] = 24;
                    fb->properties["furLength"] = 0.055f;
                    fb->properties["enableAdaptiveLod"] = true;
                    fb->properties["enableFins"] = true;
                    fb->properties["enableProxySimplification"] = true;
                    fb->properties["proxyTargetTriangles"] = 16000;
                    fb->properties["useIndirectPreCull"] = true;
                    fb->properties["hybridCoreBlend"] = hybridCoreBlend;
                    fb->properties["ssBounceEnabled"] = ssBounceEnabled;
                    fb->properties["ssBounceStrength"] = 1.0f;
                    fb->properties["ssContactAoStrength"] = 0.45f;
                    fb->properties["ssBounceRadius"] = 0.45f;
                }
                scene::SceneDocument doc;
                require(doc.load(sample.desc.scenePath), "Failed to load scene: " + sample.desc.scenePath);

                RenderGraphPreviewRenderer preview;
                require(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                            {.initialDecodeTimeoutMilliseconds = 15000}, log), log);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, false, false)),
                        "Initialize preview failed for SS-FurBounce regression");
                preview.setRawReadbackEnabled(true);
                preview.bindRuntimeScene(&doc);
                preview.setEnvironment(doc.environment());
                preview.setWorldEnvironment(doc.worldEnvironment());
                preview.setLighting(doc.lighting());

                for (int f = 0; f < 2; ++f) {
                    require(bool(preview.render(sample.graph, kWidth, kHeight, "FurBlend.color")),
                            std::string("SS-FurBounce render failed: ") + preview.lastLog());
                    require(preview.lastLog().find("error[E") == std::string::npos, preview.lastLog());
                }
                if (auto* dev = preview.device()) {
                    require(bool(dev->waitIdle()), "Device waitIdle failed");
                }
                require(preview.readbackFormat() == Format::RGBA32Sfloat,
                        "Expected RGBA32Sfloat HDR readback from FurBlend.color");
                const auto& raw = preview.readbackBytes();
                const size_t expectedFloats = size_t(kWidth) * kHeight * 4u;
                require(raw.size() == expectedFloats * sizeof(float), "Unexpected RGBA32Sfloat readback byte size");

                SsBounceOutput out{};
                out.rgba32f.resize(expectedFloats);
                std::memcpy(out.rgba32f.data(), raw.data(), raw.size());
                for (size_t i = 0; i < expectedFloats; i += 4u) {
                    for (size_t c = 0; c < 3u; ++c) {
                        const float v = out.rgba32f[i + c];
                        if (!std::isfinite(v)) {
                            ++out.nonFiniteCount;
                        } else {
                            if (v < -1e-5f) { ++out.negativeCount; }
                            out.maxRgb = std::max(out.maxRgb, v);
                        }
                    }
                }
                return out;
            };

            const SsBounceOutput ssOffHybrid  = runSsBounceVariant(false, true);
            const SsBounceOutput ssOnHybrid   = runSsBounceVariant(true,  true);
            const SsBounceOutput ssOnPure     = runSsBounceVariant(true,  false);

            require(ssOffHybrid.nonFiniteCount == 0u && ssOffHybrid.negativeCount == 0u,
                    "SS-FurBounce OFF produced non-finite or negative HDR pixels");
            require(ssOnHybrid.nonFiniteCount == 0u && ssOnHybrid.negativeCount == 0u,
                    "SS-FurBounce ON (Hybrid) produced non-finite or negative HDR pixels: nonFinite=" +
                    std::to_string(ssOnHybrid.nonFiniteCount) + ", negative=" + std::to_string(ssOnHybrid.negativeCount));
            require(ssOnPure.nonFiniteCount == 0u && ssOnPure.negativeCount == 0u,
                    "SS-FurBounce ON (Pure Blend) produced non-finite or negative HDR pixels: nonFinite=" +
                    std::to_string(ssOnPure.nonFiniteCount) + ", negative=" + std::to_string(ssOnPure.negativeCount));
            require(ssOnHybrid.maxRgb < 500.0f && ssOnPure.maxRgb < 500.0f,
                    "SS-FurBounce HDR radiance exceeded conservative upper bound: maxHybrid=" +
                    std::to_string(ssOnHybrid.maxRgb) + ", maxPure=" + std::to_string(ssOnPure.maxRgb));

            uint32_t ssBounceChangedPx = 0u;
            double ssBounceMeanAbsDiff = 0.0;
            double ssHybridVsPureDiff = 0.0;
            const size_t pixelCount = size_t(kWidth) * kHeight;
            for (size_t p = 0; p < pixelCount; ++p) {
                const size_t i = p * 4u;
                const double dOnOff = (std::abs(double(ssOnHybrid.rgba32f[i + 0]) - double(ssOffHybrid.rgba32f[i + 0])) +
                                       std::abs(double(ssOnHybrid.rgba32f[i + 1]) - double(ssOffHybrid.rgba32f[i + 1])) +
                                       std::abs(double(ssOnHybrid.rgba32f[i + 2]) - double(ssOffHybrid.rgba32f[i + 2]))) / 3.0;
                if (dOnOff > 0.002) { ++ssBounceChangedPx; }
                ssBounceMeanAbsDiff += dOnOff;
                ssHybridVsPureDiff += (std::abs(double(ssOnHybrid.rgba32f[i + 0]) - double(ssOnPure.rgba32f[i + 0])) +
                                       std::abs(double(ssOnHybrid.rgba32f[i + 1]) - double(ssOnPure.rgba32f[i + 1])) +
                                       std::abs(double(ssOnHybrid.rgba32f[i + 2]) - double(ssOnPure.rgba32f[i + 2]))) / 3.0;
            }
            ssBounceMeanAbsDiff /= double(pixelCount);
            ssHybridVsPureDiff /= double(pixelCount);
            require(ssBounceChangedPx > 1500u && ssBounceMeanAbsDiff > 1e-4 && ssBounceMeanAbsDiff < 0.25,
                    "Expected bounded active SS-FurBounce ON vs OFF delta: changedPx=" +
                    std::to_string(ssBounceChangedPx) + ", meanAbsDiff=" + std::to_string(ssBounceMeanAbsDiff));
            require(ssHybridVsPureDiff < 0.04,
                    "SS-FurBounce Hybrid Core+Tip diverged from Pure Blend: meanAbsDiff=" +
                    std::to_string(ssHybridVsPureDiff));

            std::string summary =
                "validated ProxyBias(" + std::to_string(proxyHybrid.proxyBiasLocal * 1000.0f) +
                "mm, fullVsProxyDiff def=" + std::to_string(proxyDiffDeferred) +
                "/blend=" + std::to_string(proxyDiffBlend) +
                "), IndirectVsDirect(def=" + std::to_string(indirectDiffDeferred) +
                "/blend=" + std::to_string(indirectDiffBlend) +
                ", emittedMG=" + std::to_string(proxyPureInd.gpuStats.emittedShellMeshGroups) +
                ", ncCull=" + std::to_string(proxyPureInd.gpuStats.normalConeCulledClusters) +
                "), HybridCoreTip(diff=" + std::to_string(hybridVsPureBlendDiff) +
                ", odAvg=" + std::to_string(proxyHybrid.blendOverdraw.averageOverdraw) +
                " < pureBlend=" + std::to_string(proxyPureInd.blendOverdraw.averageOverdraw) +
                ", deferred=" + std::to_string(proxyPureInd.deferredOverdraw.averageOverdraw) +
                "), SSFurBounce(zeroNaN=true, changedPx=" + std::to_string(ssBounceChangedPx) +
                ", onOffDiff=" + std::to_string(ssBounceMeanAbsDiff) +
                ", hybridVsPure=" + std::to_string(ssHybridVsPureDiff) + ")";
            spdlog::info("[ShellFurRegression] {}", summary);
            return RHITestResult::pass(summary);
        } catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(ShellFurSmoothNormalAndSceneDocumentTest);
METALLIC_REGISTER_RHI_TEST(ShellFurDeferredAndBlendRenderingTest);
METALLIC_REGISTER_RHI_TEST(ShellFurTexturedVSMLumenRenderingTest);
METALLIC_REGISTER_RHI_TEST(ShellFurM2LodFinsDynamicsAndPerfTest);
METALLIC_REGISTER_RHI_TEST(ShellFurM25CullingProxyBenchmarkTest);
METALLIC_REGISTER_RHI_TEST(ShellFurProxyIndirectAndDeferredRegressionTest);

} // namespace
} // namespace metallic::tests
